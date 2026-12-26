"""Step 2-5：图谱验证与质量评估（标准 Cypher 验证 + 六维质量评分）。

验证内容：
  1. 节点/边数量与本地融合结果逐类一致；
  2. 无重复节点、无重复边；
  3. Schema：4 类点 + 4 类边，端点类型符合约束；
  4. 关键属性完整（name / qa_id / evidence / scope / method / support）；
  5. 可溯源：qa_id 存在于对话语料，evidence 是原文子串；
  6. 6 条标准 Cypher 业务查询均能返回结果。

六维质量分：
  S 结构完整性 0.15 | C 证据完备 0.15 | N 实体规范 0.20
  R 关系有效 0.25（30 条分层随机边人工核验精确率）
  T 可溯源 0.15 | V 覆盖度 0.10（有关系的疾病节点占比）
  Q = 0.15S + 0.15C + 0.20N + 0.25R + 0.15T + 0.10V
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict

from kg_common import (ROOT, NameNormalizer, TuGraphClient, cypher_str, load_lexicon,
                       log, read_jsonl, write_json)

REL_DOMAIN = {
    "HAS_SYMPTOM": ("Disease", "Symptom"),
    "USES_DRUG": ("Disease", "Drug"),
    "RECOMMENDS_EXAM": ("Disease", "Examination"),
    "RELATED_DISEASE": ("Disease", "Disease"),
}
NODE_LABELS = ["Disease", "Symptom", "Drug", "Examination"]

SAMPLE_QUERIES = [
    ("高血压有哪些症状？", "MATCH (d:Disease {name:'高血压'})-[:HAS_SYMPTOM]->(s:Symptom) RETURN s.name ORDER BY s.name LIMIT 50"),
    ("哪些疾病会出现头晕？", "MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom {name:'头晕'}) RETURN d.name ORDER BY d.name LIMIT 50"),
    ("糖尿病常用药物？", "MATCH (d:Disease {name:'糖尿病'})-[:USES_DRUG]->(x:Drug) RETURN x.name ORDER BY x.name LIMIT 50"),
    ("乙肝需要做哪些检查？", "MATCH (d:Disease {name:'乙肝'})-[:RECOMMENDS_EXAM]->(e:Examination) RETURN e.name ORDER BY e.name LIMIT 50"),
    ("高血压的相关疾病/并发症？", "MATCH (d:Disease {name:'高血压'})-[:RELATED_DISEASE]->(m:Disease) RETURN m.name ORDER BY m.name LIMIT 50"),
    ("乙肝→症状（带证据溯源）", "MATCH (d:Disease {name:'乙肝'})-[r:HAS_SYMPTOM]->(s:Symptom) RETURN s.name, r.qa_id, r.evidence LIMIT 5"),
    ("节点/关系总量", "MATCH (n) RETURN count(n)"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default="")
    parser.add_argument("--out", default="results/graph_quality.json", help="质量报告输出路径（相对项目根目录）")
    args = parser.parse_args()
    db = TuGraphClient(graph=args.graph or None)
    graph = args.graph or db.graph
    log(f"验证图：{graph} @ {db.url}")

    # ---------- 本地融合结果（期望值） ----------
    with (ROOT / "data/processed/kg_nodes.csv").open(encoding="utf-8-sig") as f:
        expected_nodes = list(csv.DictReader(f))
    with (ROOT / "data/processed/kg_edges.csv").open(encoding="utf-8-sig") as f:
        expected_edges = list(csv.DictReader(f))
    exp_nodes_by_type = Counter(n["type"] for n in expected_nodes)
    exp_edges_by_rel = Counter(e["relation"] for e in expected_edges)

    # ---------- 从数据库读回 ----------
    db_nodes = []
    for label in NODE_LABELS:
        rows = db.rows(f"MATCH (n:{label}) RETURN n.name, n.mention_count", graph)
        for name, cnt in rows:
            db_nodes.append({"type": label, "name": name, "mention_count": cnt})
    edge_rows = db.rows(
        "MATCH (a)-[r]->(b) RETURN a.name, type(r), b.name, r.qa_id, r.evidence, r.scope, r.method, r.support", graph
    )
    db_edges = [{"head": r[0], "relation": r[1], "tail": r[2], "qa_id": r[3], "evidence": r[4],
                 "scope": r[5], "method": r[6], "support": r[7]} for r in edge_rows]
    got_nodes_by_type = Counter(n["type"] for n in db_nodes)
    got_edges_by_rel = Counter(e["relation"] for e in db_edges)
    node_names = [n["name"] for n in db_nodes]
    edge_keys = [(e["head"], e["relation"], e["tail"]) for e in db_edges]
    dup_nodes = len(node_names) - len(set(node_names))
    dup_edges = len(edge_keys) - len(set(edge_keys))

    checks = {
        "node_counts_match": dict(got_nodes_by_type) == dict(exp_nodes_by_type),
        "edge_counts_match": dict(got_edges_by_rel) == dict(exp_edges_by_rel),
        "node_count_total": len(db_nodes), "edge_count_total": len(db_edges),
        "nodes_by_type": dict(got_nodes_by_type), "edges_by_relation": dict(got_edges_by_rel),
        "duplicate_nodes": dup_nodes, "duplicate_edges": dup_edges,
        "nodes_match_local": got_nodes_by_type == exp_nodes_by_type and len(db_nodes) == len(expected_nodes),
        "edges_match_local": got_edges_by_rel == exp_edges_by_rel and len(db_edges) == len(expected_edges),
    }

    # ---------- Schema / 端点约束 ----------
    schema_violations = []
    for e in db_edges:
        if e["relation"] not in REL_DOMAIN:
            schema_violations.append(("unknown_relation", e))
            continue
        src, dst = REL_DOMAIN[e["relation"]]
        if e["head"] not in {n["name"] for n in db_nodes if n["type"] == src} or \
           e["tail"] not in {n["name"] for n in db_nodes if n["type"] == dst}:
            schema_violations.append(("endpoint_type", e))
    edge_labels_db = set(db.edge_labels(graph))
    vertex_labels_db = set(db.vertex_labels(graph))
    checks["schema_labels_ok"] = {"Disease", "Symptom", "Drug", "Examination"} <= vertex_labels_db and \
                                 set(REL_DOMAIN) <= edge_labels_db
    checks["schema_violations"] = len(schema_violations)

    # ---------- 属性完整性 ----------
    prop_missing = {"name": 0, "qa_id": 0, "evidence": 0, "scope": 0, "method": 0, "support": 0}
    prop_missing["name"] = sum(1 for n in db_nodes if not n["name"])
    for e in db_edges:
        for key in ("qa_id", "evidence", "scope", "method", "support"):
            if e[key] in (None, "", 0):
                prop_missing[key] += 1
    checks["property_missing"] = prop_missing
    checks["mention_count_missing"] = sum(1 for n in db_nodes if not n["mention_count"])

    # ---------- 可溯源 ----------
    dialogues = {r["qa_id"]: (r["ask"] + r["answer"]) for r in read_jsonl(ROOT / "data/processed/dialogues.jsonl")}
    trace_ok = 0
    bad_trace = []
    for e in db_edges:
        src = dialogues.get(e["qa_id"])
        ev = re.sub(r"\s+", "", str(e["evidence"] or ""))
        if src and ev and ev in re.sub(r"\s+", "", src):
            trace_ok += 1
        else:
            bad_trace.append({"head": e["head"], "relation": e["relation"], "tail": e["tail"],
                              "qa_id": e["qa_id"], "evidence": e["evidence"]})
    trace_rate = trace_ok / max(1, len(db_edges))
    checks["traceable_edges"] = trace_ok
    checks["traceability_rate"] = round(trace_rate, 4)
    checks["bad_trace_examples"] = bad_trace[:5]

    # ---------- 六维质量分 ----------
    evidence_ok = sum(1 for e in db_edges if len(str(e["evidence"] or "").strip()) >= 8)
    C = evidence_ok / max(1, len(db_edges))
    S = 1.0 if (checks["schema_labels_ok"] and not schema_violations and not prop_missing["name"]) else 0.0
    normalizer = NameNormalizer(load_lexicon())
    lexicon = load_lexicon()
    alias_surfaces = set()
    canonical_surfaces = set()
    for typ, entries in lexicon["types"].items():
        for canonical, aliases in entries.items():
            canonical_surfaces.add(canonical)
            for a in aliases:
                if a != canonical:
                    alias_surfaces.add(a)
    norm_ok = 0
    for n in db_nodes:
        name = n["name"]
        clean = bool(name) and not re.search(r"[\s，。！？、；：,.!?;:]", name) and len(name) <= 16
        is_alias = name in alias_surfaces and name not in canonical_surfaces
        if clean and not is_alias:
            norm_ok += 1
    N = norm_ok / max(1, len(db_nodes))
    T = trace_rate
    degree = Counter()
    for e in db_edges:
        degree[e["head"]] += 1
        degree[e["tail"]] += 1
    disease_nodes = [n["name"] for n in db_nodes if n["type"] == "Disease"]
    covered_diseases = sum(1 for d in disease_nodes if degree[d] > 0)
    V = covered_diseases / max(1, len(disease_nodes))
    sample_path = ROOT / "data/annotations/relation_sample_30.json"
    if sample_path.exists():
        sample = json.loads(sample_path.read_text(encoding="utf-8"))
        R = sample["correct"] / sample["total"]
        r_detail = {"sample_size": sample["total"], "correct": sample["correct"], "precision": R}
    else:
        R, r_detail = 0.0, {"sample_size": 0, "note": "缺少人工核验样本"}
    Q = round(0.15 * S + 0.15 * C + 0.20 * N + 0.25 * R + 0.15 * T + 0.10 * V, 4)

    # ---------- 标准 Cypher 查询验证 ----------
    query_results = []
    for question, cypher in SAMPLE_QUERIES:
        rows = db.rows(cypher, graph)
        ok = bool(rows) if "count(n)" not in cypher else bool(rows and rows[0][0] == len(db_nodes))
        query_results.append({"question": question, "cypher": cypher, "rows": rows[:5],
                              "row_count": len(rows), "ok": ok})
    checks["sample_queries_ok"] = sum(1 for q in query_results if q["ok"])
    checks["sample_queries_total"] = len(query_results)

    quality = {
        "S_structure": round(S, 4), "C_evidence": round(C, 4), "N_normalization": round(N, 4),
        "R_relation_validity": round(R, 4), "T_traceability": round(T, 4), "V_coverage": round(V, 4),
        "weights": {"S": 0.15, "C": 0.15, "N": 0.20, "R": 0.25, "T": 0.15, "V": 0.10},
        "Q_total": Q, "R_detail": r_detail,
        "coverage_detail": {"disease_nodes": len(disease_nodes), "diseases_with_relations": covered_diseases},
    }
    checks["corpus_coverage"] = {
        "dialogues": len(dialogues),
        "dialogues_with_relation": len({e["qa_id"] for e in db_edges}),
    }
    all_pass = (checks["nodes_match_local"] and checks["edges_match_local"] and dup_nodes == 0
                and dup_edges == 0 and checks["schema_labels_ok"] and not schema_violations
                and checks["sample_queries_ok"] == checks["sample_queries_total"])
    result = {"graph": graph, "all_checks_pass": all_pass, "checks": checks,
              "quality": quality, "sample_queries": query_results}
    write_json(ROOT / args.out, result)

    log("=" * 58)
    log(f"图 {graph}：节点 {len(db_nodes)}，关系 {len(db_edges)}")
    log(f"数量与本地融合一致：节点 {checks['nodes_match_local']}，关系 {checks['edges_match_local']}")
    log(f"重复节点 {dup_nodes}，重复边 {dup_edges}，Schema 违规 {len(schema_violations)}")
    log(f"标准 Cypher 查询通过：{checks['sample_queries_ok']}/{checks['sample_queries_total']}")
    log(f"六维质量：S={S:.3f} C={C:.3f} N={N:.3f} R={R:.3f} T={T:.3f} V={V:.3f}")
    log(f"综合质量分 Q = {Q}")
    log(f"语料覆盖：{checks['corpus_coverage']['dialogues_with_relation']}/{checks['corpus_coverage']['dialogues']} 条对话产生了关系")
    log(f"全部自动检查：{'通过' if all_pass else '存在未通过项'}")


if __name__ == "__main__":
    main()
