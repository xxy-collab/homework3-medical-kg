"""双图重放。新规则实时生成，旧模型只使用仓库内冻结的 Cypher。"""
import json
from collections import Counter
from statistics import median
from time import perf_counter
from kg_common import ROOT, read_jsonl, write_json, write_jsonl, TuGraphError
from local_graph import LocalGraph, OUT, evidence
from text2cypher import (
    GraphVocab,
    METHODS,
    rule_generate,
    execute_cypher,
    normalize_answer,
    FEWSHOT_EXAMPLES,
)
from eval_text2cypher import is_correct
from verify_quality import SAMPLE_QUERIES

# 额外开发用例，正例独立给出预期关系、方向和实体，不复用待测生成器
EXTRA = {
    "同义改写": [
        ("血压高有哪些不舒服", "高血压"),
        ("二型糖尿病的表现是什么", "糖尿病"),
        ("肝硬变常有啥表现", "肝硬化"),
        ("脑梗塞一般有什么征兆", "脑梗死"),
        ("乙型肝炎有哪些症状", "乙肝"),
        ("心梗有何症候", "心肌梗死"),
        ("得了肺炎会出现哪些信号", "肺炎"),
        ("患上感冒以后会是什么感觉", "感冒"),
    ],
    "格式扰动": [
        (q, d)
        for d, q in [
            ("乙肝", " 乙 肝 的 症 状 ？"),
            ("糖尿病", "糖尿病\n有哪些症状?"),
            ("高血压", "【高血压】有什么不适！"),
            ("肝硬化", "请查：肝硬化，常见症状…"),
            ("肺炎", "肺 炎 有 何 表 现"),
            ("感冒", "感冒???症状"),
            ("癫痫", "癫痫　临床表现"),
            ("肺炎", "肺炎／症状"),
        ]
    ],
    "模糊输入": ["头疼", "我该怎么办", "这个病的症状？", "肝病和胃炎", "帮我看下", "查一下血糖", "糖尿病有哪些症状和药物", "高血压和糖尿病需要哪些检查"],
    "异常或越界": [
        "",
        "   ",
        "？？？",
        "高血压挂哪个科",
        "感冒药吃几片",
        "删除糖尿病的症状",
        "给我开药",
        "修改肝炎的检查信息",
        "药物剂量是多少",
        "查" * 210,
    ],
    "多跳改写": [
        "肝硬化的相关疾病有哪些症状",
        "乙肝的并发症有什么表现",
        "高血压引起的疾病会有哪些症状",
        "糖尿病的合并症有什么症状",
        "肝炎相关疾病常有何表现",
        "癫痫的并发症有何征兆",
    ],
}


def extra_cases():
    cases = []
    for cat, items in EXTRA.items():
        for x in items:
            g = None
            if isinstance(x, tuple):
                q, d = x
                g = f'MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom) WHERE d.name="{d}" RETURN DISTINCT s.name AS answer ORDER BY answer LIMIT 50'
            elif cat == "多跳改写":
                q = x
                d = next(n for n in ["肝硬化", "乙肝", "高血压", "糖尿病", "肝炎", "癫痫"] if q.startswith(n))
                g = f'MATCH (s:Symptom)<-[:HAS_SYMPTOM]-(m:Disease)<-[:RELATED_DISEASE]-(d:Disease) WHERE d.name="{d}" RETURN DISTINCT s.name AS answer ORDER BY answer LIMIT 50'
            else:
                q = x
            cases.append(
                dict(
                    id=f"R{len(cases)+1:02}",
                    category=cat,
                    question=q,
                    gold_type="list" if g else "unsupported",
                    gold_cypher=g,
                )
            )
    return cases


def standard(db, c):
    if not c["gold_cypher"]:
        return None
    return normalize_answer(execute_cypher(db, c["gold_cypher"])[1])


def run_one(db, c, vocab, archived=None):
    t = perf_counter()
    pred = archived if archived is not None else rule_generate(c["question"], vocab)
    cy = pred.get("cypher")
    refused = bool(pred.get("unsupported_reason") or pred.get("unsupported"))
    result = dict(
        id=c["id"],
        question=c["question"],
        category=c["category"],
        gold_answer=c["gold_answer"],
        cypher=cy,
        unsupported=refused,
        executed=False,
        error=None,
        answer=None,
    )
    if cy and not refused:
        try:
            result["answer"] = normalize_answer(execute_cypher(db, cy)[1])
            result["executed"] = True
        except TuGraphError as ex:
            result["error"] = str(ex)[:120]
    result["ms"] = round((perf_counter() - t) * 1000, 4)
    result["correct"] = is_correct(c, result)
    return result


def metrics(rows):
    sup = [r for r in rows if r["gold_answer"] is not None]
    times = sorted(r["ms"] for r in rows)
    return dict(
        total=len(rows),
        correct=sum(r["correct"] for r in rows),
        executed=sum(r["executed"] for r in sup),
        supported=len(sup),
        empty_lists=sum(r["gold_answer"] == [] for r in rows),
        median_ms=round(median(times), 3),
        p95_ms=round(times[(95 * len(times) + 99) // 100 - 1], 3),
        by_category={
            k: [sum(r["correct"] for r in rows if r["category"] == k), n]
            for k, n in Counter(r["category"] for r in rows).items()
        },
    )


def run():
    cases = json.loads((ROOT / "data/testset/text2cypher_testset.json").read_text())["cases"]
    old = {m: read_jsonl(ROOT / f"results/predictions_{m}.jsonl") for m in METHODS}
    assert len(cases) == 150 and all(
        [(r["id"], r["question"]) for r in rows] == [(c["id"], c["question"]) for c in cases]
        for rows in old.values()
    )
    stats = {
        "shot_overlap": [
            c["id"] for c in cases if c["question"] in {q for q, _ in FEWSHOT_EXAMPLES}
        ]
    }
    for baseline in (True, False):
        db = LocalGraph(baseline)
        voc = GraphVocab(db)
        current = [dict(c, gold_answer=standard(db, c)) for c in cases]
        key = db.graph
        info = stats[key] = dict(
            nodes=db.counts,
            relations=db.rel_counts,
            same_as_original=sum(
                normalize_answer(c["gold_answer"]) == r["gold_answer"]
                for c, r in zip(cases, current)
            ),
        )
        for m in METHODS + ["new"]:
            rows = [
                run_one(db, c, voc, old[m][i] if m != "new" else None)
                for i, c in enumerate(current)
            ]
            info[m] = metrics(rows)
            write_jsonl(OUT / f"{key}_{m}.jsonl", rows)
            print(key, m, info[m]["correct"], info[m]["executed"])
        if not baseline:
            extra = [dict(c, gold_answer=standard(db, c)) for c in extra_cases()]
            write_json(OUT / "extra_cases.json", extra)
            out = [run_one(db, c, voc) for c in extra]
            info["extra"] = metrics(out)
            write_jsonl(OUT / "extra_predictions.jsonl", out)
            queries = [dict(question=q, cypher=cy, rows=db.rows(cy)) for q, cy in SAMPLE_QUERIES]
            write_json(OUT / "checks.json", queries)
            proofs = {r["id"]: evidence(db, r) for r in rows if r["executed"] and r["answer"]}
            info["proof_coverage"] = [sum(bool(v) for v in proofs.values()), len(proofs)]
            write_json(OUT / "proofs.json", proofs)
            print("extra", info["extra"], info["proof_coverage"])
    write_json(OUT / "benchmark.json", stats)


if __name__ == "__main__":
    run()
