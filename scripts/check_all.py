"""不重跑推理。检查实验表、推理轨迹、证据和聚合数据的一致性。"""
import json
from kg_common import read_jsonl, ROOT
from local_graph import OUT, LocalGraph
from text2cypher import METHODS, execute_cypher, normalize_answer
from eval_text2cypher import is_correct
from benchmark import standard


def data(p):
    return json.loads(p.read_text())


def run():
    info = data(OUT / "graph.json")
    clean = data(OUT / "clean.json")
    print("01  清洗与建图")
    print(f"原始 {clean['raw']}　短文本 {clean['short']}　去重 {clean['duplicate']}　保留 {clean['kept']}")
    assert clean["raw"] == clean["short"] + clean["duplicate"] + clean["kept"]
    print(f"{info['nodes']} 个节点，{info['edges']} 条关系，{info['sources']} 条证据")
    db = LocalGraph()
    assert db.counts == info["types"] and db.rel_counts == info["relations"]
    for group in (db.counts, db.rel_counts):
        print("  ".join(k + " " + str(n) for k, n in group.items()))
    assert all(
        db.rows(c["cypher"]) == c["rows"]
        for c in data(OUT / "checks.json")
        if "evidence" not in c["cypher"]
    )
    for q in data(OUT / "checks.json"):
        assert db.rows(q["cypher"])
    print("02  标准查询与证据")
    print("7 项标准查询有返回值。语料示例按 qa_id 回查。")
    ev = next(e for e in db.edges if e["head"] == "糖尿病" and e["tail"] == "多饮")
    print(ev["head"], ev["relation"], ev["tail"], ev["qa_id"], "支持对话", ev["support"])
    print(ev["evidence"])
    print("03  原始记录核对")
    strict = data(OUT / "historical_strict.json")
    for mode in METHODS:
        preds = read_jsonl(ROOT / f"results/predictions_{mode}.jsonl")
        assert len(preds) == 150 and len({r["id"] for r in preds}) == 150
        n = sum(r["correct"] for r in preds)
        assert n == data(ROOT / f"results/text2cypher_summary_{mode}.json")["correct"]
        print(mode, n, "/ 150　严格复算", strict[mode]["strict"], "/ 150")
    print("04  本地回归与补充测试")
    main = data(ROOT / "data/testset/text2cypher_testset.json")["cases"]
    extra = data(OUT / "extra_cases.json")
    assert not ({c["question"] for c in main} & {c["question"] for c in extra})
    for cases, filename in [(main, "V2_new"), (extra, "extra_predictions")]:
        rows = read_jsonl(OUT / (filename + ".jsonl"))
        for c, r in zip(cases, rows, strict=True):
            assert c["question"] == r["question"] and r["gold_answer"] == standard(db, c)
            assert r["correct"] == is_correct(dict(c, gold_answer=r["gold_answer"]), r)
        print(filename, sum(r["correct"] for r in rows), "/", len(rows))
    for filename in ["fresh_" + m for m in METHODS[1:]] + ["binding"]:
        rows = read_jsonl(OUT / (filename + ".jsonl"))
        if not rows:
            print(filename, "未复测")
            continue
        for r, c in zip(rows, extra, strict=True):
            assert r["question"] == c["question"] and r["correct"] == is_correct(c, r)
            if r["executed"]:
                observed = execute_cypher(db, r["cypher"])[1]
                assert normalize_answer(observed) == normalize_answer(r["answer"]), r["id"]
        n = sum(r["correct"] for r in rows)
        assert data(OUT / (filename + ".json"))["correct"] == n
        print(filename, n, "/", len(rows))
    print("记录核对通过。以上为本地验证，不反映云端实时状态。")


if __name__ == "__main__":
    run()
