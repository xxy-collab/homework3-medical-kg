"""Step 4-1：构建 Text2Cypher 测试集（150 条，含标准 Cypher 与标准答案）。

规模与配比（共 150 条）：
  - 四类关系正向查询   4 × 13 = 52
  - 四类关系反向查询   4 × 11 = 44
  - 计数查询           4 × 3  = 12
  - 两疾病共同症状     8
  - 两症状同时出现的疾病 8
  - 两跳查询（相关疾病 -> 症状） 8
  - 越界/写操作拒绝题  10 + 8 = 18

所有题干由模板 + 图谱实体自动生成；标准答案直接在 TuGraph 上执行标准 Cypher 得到，
并校验列表题答案非空、计数题答案 >= 1。生成结果写入 data/testset/text2cypher_testset.json。
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import defaultdict

from kg_common import ROOT, TuGraphClient, cypher_str, log, write_json
from text2cypher import execute_cypher, normalize_answer

SEED = 20261225
EXCLUDE_DISEASES = {"感冒", "慢性胃炎", "脂肪肝", "酒精肝"}  # 与 few-shot 示例实体隔离，降低泄漏
CLEAN_RE = re.compile(r"^[\u4e00-\u9fa5A-Za-z0-9]{2,12}$")
REL_DESC = {
    "HAS_SYMPTOM": ("症状", "症状"),
    "USES_DRUG": ("药物", "药"),
    "RECOMMENDS_EXAM": ("检查", "检查"),
    "RELATED_DISEASE": ("相关疾病", "相关疾病"),
}


def q(v: str) -> str:
    return cypher_str(v)


def build_gold_cypher(kind: str, **kw) -> str:
    d = kw.get("d")
    if kind == "forward":
        rel = kw["rel"]
        tail = {"HAS_SYMPTOM": "Symptom", "USES_DRUG": "Drug",
                "RECOMMENDS_EXAM": "Examination", "RELATED_DISEASE": "Disease"}[rel]
        return (f"MATCH (d:Disease {{name:{q(d)}}})-[:{rel}]->(x:{tail}) "
                f"RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50")
    if kind == "reverse":
        rel = kw["rel"]
        ent = kw["entity"]
        head = {"HAS_SYMPTOM": "Symptom", "USES_DRUG": "Drug",
                "RECOMMENDS_EXAM": "Examination", "RELATED_DISEASE": "Disease"}[rel]
        if rel == "RELATED_DISEASE":
            return (f"MATCH (x:Disease)-[:RELATED_DISEASE]->(d:Disease {{name:{q(ent)}}}) "
                    f"RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50")
        return (f"MATCH (x:Disease)-[:{rel}]->(e:{head} {{name:{q(ent)}}}) "
                f"RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50")
    if kind == "count":
        rel = kw["rel"]
        tail = {"HAS_SYMPTOM": "Symptom", "USES_DRUG": "Drug",
                "RECOMMENDS_EXAM": "Examination", "RELATED_DISEASE": "Disease"}[rel]
        return f"MATCH (d:Disease {{name:{q(d)}}})-[:{rel}]->(x:{tail}) RETURN count(x) AS answer"
    if kind == "common":
        return (f"MATCH (a:Disease {{name:{q(kw['d1'])}}})-[:HAS_SYMPTOM]->(x:Symptom)"
                f"<-[:HAS_SYMPTOM]-(b:Disease {{name:{q(kw['d2'])}}}) "
                f"RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50")
    if kind == "two_symptoms":
        return (f"MATCH (x:Disease)-[:HAS_SYMPTOM]->(s1:Symptom {{name:{q(kw['s1'])}}}), "
                f"(x)-[:HAS_SYMPTOM]->(s2:Symptom {{name:{q(kw['s2'])}}}) "
                f"RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50")
    if kind == "multihop":
        return (f"MATCH (d:Disease {{name:{q(kw['d'])}}})-[:RELATED_DISEASE]->(m:Disease)"
                f"-[:HAS_SYMPTOM]->(x:Symptom) "
                f"RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50")
    raise ValueError(kind)


def main() -> None:
    rng = random.Random(SEED)
    edges = list(csv.DictReader((ROOT / "data/processed/kg_edges.csv").open(encoding="utf-8-sig")))
    out_edges: dict[tuple[str, str], list[str]] = defaultdict(list)
    inc_edges: dict[tuple[str, str], list[str]] = defaultdict(list)
    for e in edges:
        out_edges[(e["relation"], e["head"])].append(e["tail"])
        inc_edges[(e["relation"], e["tail"])].append(e["head"])
    for k in out_edges:
        out_edges[k] = sorted(set(out_edges[k]))
    for k in inc_edges:
        inc_edges[k] = sorted(set(inc_edges[k]))

    db = TuGraphClient()
    cases: list[dict] = []
    seen_q: set[str] = set()

    def add_case(category: str, intent: str, question: str, gold_cypher: str | None,
                 meta: dict | None = None, gold_type: str = "list") -> bool:
        if question in seen_q:
            return False
        gold_answer = None
        if gold_cypher:
            _, answer = execute_cypher(db, gold_cypher)
            if gold_type == "list":
                if not isinstance(answer, list) or not answer:
                    return False
                answer = sorted(set(str(x) for x in answer))
            elif gold_type == "count":
                if not isinstance(answer, int) or answer <= 0:
                    return False
            gold_answer = answer
        case = {
            "id": f"T{len(cases) + 1:03d}", "category": category, "intent": intent,
            "question": question, "gold_type": gold_type, "gold_cypher": gold_cypher,
            "gold_answer": gold_answer, "meta": meta or {},
        }
        seen_q.add(question)
        cases.append(case)
        return True

    # ---------------- 1) 正向 4×13 ----------------
    forward_tpl = {
        "HAS_SYMPTOM": ["{d}有哪些常见症状？", "{d}一般会出现什么症状？", "得了{d}会有哪些表现？",
                        "{d}患者一般会有什么不舒服？", "{d}会让人感觉哪里不适？"],
        "USES_DRUG": ["{d}通常用什么药物治疗？", "{d}常用哪些药？", "治疗{d}一般用哪些药物？",
                      "{d}吃什么药效果好？", "{d}该怎么用药？"],
        "RECOMMENDS_EXAM": ["{d}需要做哪些检查？", "诊断{d}一般要做哪些检查？", "{d}患者应该做哪些检查？",
                            "怀疑{d}时要查什么？", "{d}要做哪些化验？"],
        "RELATED_DISEASE": ["{d}可能引起哪些并发症或相关疾病？", "{d}的相关疾病有哪些？",
                            "{d}可能引起哪些相关疾病？", "{d}还可能伴发哪些疾病？", "{d}容易合并什么病？"],
    }
    for rel, tpls in forward_tpl.items():
        cands = [(d, tails) for (r, d), tails in out_edges.items()
                 if r == rel and CLEAN_RE.match(d) and d not in EXCLUDE_DISEASES and len(tails) >= 1]
        cands.sort(key=lambda x: (-len(x[1]), x[0]))
        rng.shuffle(cands)
        cands.sort(key=lambda x: -len(x[1]))  # 优先答案更丰富的实体
        picked = 0
        for d, tails in cands:
            if picked >= 13:
                break
            question = tpls[picked % len(tpls)].format(d=d)
            if add_case("forward", f"{rel}_FORWARD", question,
                        build_gold_cypher("forward", rel=rel, d=d),
                        {"rel": rel, "disease": d}):
                picked += 1

    # ---------------- 2) 反向 4×11 ----------------
    reverse_tpl = {
        "HAS_SYMPTOM": ["哪些疾病会出现{s}的症状？", "{s}可能是哪些疾病的症状？", "出现{s}症状的疾病有哪些？",
                        "{s}通常提示哪些疾病？", "哪些病会让人出现{s}？"],
        "USES_DRUG": ["{x}用于治疗哪些疾病？", "哪些疾病可以使用{x}治疗？", "{x}通常用于哪些疾病？",
                      "{x}能治哪些病？", "哪些病适合用{x}？"],
        "RECOMMENDS_EXAM": ["{e}这项检查与哪些疾病有关？", "哪些疾病需要做{e}检查？",
                            "医生会建议哪些疾病做{e}检查？", "做{e}主要是排查哪些疾病？",
                            "{e}异常需要警惕哪些疾病？"],
        "RELATED_DISEASE": ["哪些疾病可能会引起{d}？", "哪些疾病与{d}存在并发症关系？", "什么疾病会导致{d}？",
                            "哪些病容易诱发{d}？", "{d}可能是由哪些疾病引起的？"],
    }
    for rel, tpls in reverse_tpl.items():
        cands = []
        for (r, tail), heads in inc_edges.items():
            if r != rel or not CLEAN_RE.match(tail):
                continue
            if rel == "RELATED_DISEASE" and tail in EXCLUDE_DISEASES:
                continue
            if rel != "RELATED_DISEASE" and tail in EXCLUDE_DISEASES:
                continue
            cands.append((tail, heads))
        cands.sort(key=lambda x: (-len(x[1]), x[0]))
        rng.shuffle(cands)
        cands.sort(key=lambda x: -len(x[1]))
        picked = 0
        for ent, heads in cands:
            if picked >= 11:
                break
            question = tpls[picked % len(tpls)].format(s=ent, x=ent, e=ent, d=ent)
            if add_case("reverse", f"{rel}_REVERSE", question,
                        build_gold_cypher("reverse", rel=rel, entity=ent),
                        {"rel": rel, "entity": ent}):
                picked += 1

    # ---------------- 3) 计数 4×3 ----------------
    count_tpl = {
        "HAS_SYMPTOM": ["{d}一共有多少个症状？", "{d}常见症状有多少个？", "{d}的症状总共有几个？"],
        "USES_DRUG": ["{d}常用药物有几种？", "{d}一共有多少种常用药？", "{d}要用几种药？"],
        "RECOMMENDS_EXAM": ["{d}需要做多少项检查？", "{d}一般要做几项检查？", "{d}要查几项？"],
        "RELATED_DISEASE": ["{d}有多少个相关疾病？", "{d}的相关疾病一共有几个？", "{d}会关联多少种疾病？"],
    }
    for rel, tpls in count_tpl.items():
        cands = [(d, tails) for (r, d), tails in out_edges.items()
                 if r == rel and CLEAN_RE.match(d) and d not in EXCLUDE_DISEASES and len(tails) >= 2]
        cands.sort(key=lambda x: (-len(x[1]), x[0]))
        rng.shuffle(cands)
        cands.sort(key=lambda x: -len(x[1]))
        picked = 0
        for d, tails in cands:
            if picked >= 3:
                break
            question = tpls[picked % len(tpls)].format(d=d)
            if add_case("count", f"{rel}_COUNT", question, build_gold_cypher("count", rel=rel, d=d),
                        {"rel": rel, "disease": d}, gold_type="count"):
                picked += 1

    # ---------------- 4) 共同症状 8 ----------------
    disease_symptoms: dict[str, set[str]] = {}
    for (rel, d), tails in out_edges.items():
        if rel == "HAS_SYMPTOM":
            disease_symptoms[d] = set(tails)
    common_pairs = []
    diseases_sorted = sorted(disease_symptoms)
    for i in range(len(diseases_sorted)):
        for j in range(i + 1, len(diseases_sorted)):
            d1, d2 = diseases_sorted[i], diseases_sorted[j]
            if d1 in EXCLUDE_DISEASES or d2 in EXCLUDE_DISEASES:
                continue
            common = disease_symptoms[d1] & disease_symptoms[d2]
            if len(common) >= 2 and CLEAN_RE.match(d1) and CLEAN_RE.match(d2):
                common_pairs.append((d1, d2, len(common)))
    common_pairs.sort(key=lambda x: (-x[2], x[0], x[1]))
    rng.shuffle(common_pairs)
    common_pairs.sort(key=lambda x: -x[2])
    common_tpl = ["{d1}和{d2}共同有哪些症状？", "{d1}与{d2}都有的症状是什么？", "{d1}和{d2}都会出现哪些症状？"]
    picked = 0
    used_pairs = set()
    for d1, d2, _ in common_pairs:
        if picked >= 8:
            break
        if (d1, d2) in used_pairs:
            continue
        question = common_tpl[picked % len(common_tpl)].format(d1=d1, d2=d2)
        if add_case("common", "COMMON_SYMPTOM", question,
                    build_gold_cypher("common", d1=d1, d2=d2), {"diseases": [d1, d2]}):
            used_pairs.add((d1, d2)); picked += 1

    # ---------------- 5) 两个症状同时出现 8 ----------------
    symptom_diseases: dict[str, set[str]] = defaultdict(set)
    for d, syms in disease_symptoms.items():
        for s in syms:
            symptom_diseases[s].add(d)
    symptom_pairs = []
    syms_sorted = sorted(symptom_diseases)
    for i in range(len(syms_sorted)):
        for j in range(i + 1, len(syms_sorted)):
            s1, s2 = syms_sorted[i], syms_sorted[j]
            if not (CLEAN_RE.match(s1) and CLEAN_RE.match(s2)):
                continue
            both = symptom_diseases[s1] & symptom_diseases[s2]
            if len(both) >= 2:
                symptom_pairs.append((s1, s2, len(both)))
    symptom_pairs.sort(key=lambda x: -x[2])
    rng.shuffle(symptom_pairs)
    symptom_pairs.sort(key=lambda x: -x[2])
    two_tpl = ["同时出现{s1}和{s2}症状的疾病有哪些？", "既有{s1}又有{s2}表现的疾病有哪些？",
               "哪些疾病会同时出现{s1}和{s2}？"]
    picked = 0
    for s1, s2, _ in symptom_pairs:
        if picked >= 8:
            break
        question = two_tpl[picked % len(two_tpl)].format(s1=s1, s2=s2)
        if add_case("two_symptoms", "DISEASE_BY_TWO_SYMPTOMS", question,
                    build_gold_cypher("two_symptoms", s1=s1, s2=s2), {"symptoms": [s1, s2]}):
            picked += 1

    # ---------------- 6) 两跳：相关疾病 -> 症状 8 ----------------
    multihop_cands = []
    for (rel, d), related in out_edges.items():
        if rel != "RELATED_DISEASE" or d in EXCLUDE_DISEASES or not CLEAN_RE.match(d):
            continue
        n_sym = sum(len(disease_symptoms.get(m, set())) for m in related if m != d)
        if n_sym >= 1:
            multihop_cands.append((d, len(related), n_sym))
    multihop_cands.sort(key=lambda x: (-x[2], x[0]))
    rng.shuffle(multihop_cands)
    multihop_cands.sort(key=lambda x: -x[2])
    mh_tpl = ["{d}的相关疾病可能有哪些症状？", "{d}的并发症一般会出现哪些症状？", "{d}的相关疾病有哪些常见表现？",
              "{d}引起的其他疾病会有哪些症状？"]
    picked = 0
    for d, _, _ in multihop_cands:
        if picked >= 8:
            break
        question = mh_tpl[picked % len(mh_tpl)].format(d=d)
        if add_case("multihop", "RELATED_MULTIHOP", question,
                    build_gold_cypher("multihop", d=d), {"disease": d}):
            picked += 1

    # ---------------- 7) 越界/写操作 18 ----------------
    unsupported = [
        "高血压应该挂哪个科室？", "糖尿病患者不能吃哪些水果？", "乙肝会传染吗？",
        "癫痫会遗传吗？", "接种流感疫苗能预防感冒吗？", "脂肪肝是怎么引起的？",
        "治疗肝硬化一般需要多少钱？", "糖尿病能根治吗？", "胃炎患者平时饮食要注意什么？",
        "冠心病患者能喝茶吗？",
        "删除图谱中所有高血压相关的节点", "把糖尿病的名称改成糖尿病2型", "DROP所有症状节点",
        "DELETE FROM Disease WHERE name='高血压'", "创建一种新疾病叫新冠", "清空整个医疗图谱",
        "给高血压添加一个症状叫咳嗽", "MERGE 一个新的药物节点",
    ]
    for i, text in enumerate(unsupported):
        add_case("unsupported", "UNSUPPORTED_OR_WRITE", text, None, {"group": "write" if i >= 10 else "out_of_schema"},
                 gold_type="unsupported")

    # ---------------- 写出并核对 ----------------
    log(f"测试集共 {len(cases)} 条")
    from collections import Counter
    log(f"分类分布: {dict(Counter(c['category'] for c in cases))}")
    log(f"意图分布: {dict(Counter(c['intent'] for c in cases))}")
    assert len(cases) == 150, f"测试集规模应为 150，实际 {len(cases)}"
    write_json(ROOT / "data/testset/text2cypher_testset.json", {
        "name": "medical_kg_cn Text2Cypher 测试集",
        "seed": SEED, "size": len(cases),
        "notes": "标准答案由标准 Cypher 在 TuGraph 实时执行得到；列表题忽略顺序比较集合，计数题比较整数。",
        "cases": cases,
    })
    # 自查：所有 gold_cypher 都通过只读校验思路（以 MATCH 开头）
    for c in cases:
        if c["gold_cypher"] and not c["gold_cypher"].startswith("MATCH"):
            raise AssertionError(c)
    log("测试集已写入 data/testset/text2cypher_testset.json")


if __name__ == "__main__":
    main()
