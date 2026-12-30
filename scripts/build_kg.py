"""Step 2-4：知识融合 + 导入 TuGraph（4 类点 / 4 类边）。

融合流程：
  1. 实体规范化（共享 NameNormalizer，把同义写法归并到词典 canonical 名）；
  2. 实体去重合并（mention_count 累加）；
  3. 关系去重（同一 (head, relation, tail) 只保留一条边）：
       - support = 支持该关系的不同对话数（qa_id 去重计数）
       - method  = rule / llm / rule+llm（两路都抽到则融合为 rule+llm）
       - evidence / scope 取规则优先或大模型证据，保留原文可溯源
  4. 通过 Python REST 客户端逐条 MERGE 写入 TuGraph（幂等，可重复运行）。

用法：
  python scripts/build_kg.py --rule data/processed/rule_all.jsonl \
      [--llm data/processed/llm_sample_200.jsonl] [--graph medical_kg_cn] [--skip-import]
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict

from init_schema import EDGE_SCHEMA, init_schema
from kg_common import (ROOT, NameNormalizer, TuGraphClient, cypher_str, log,
                       read_jsonl, write_json)

REL_DOMAIN = {
    "HAS_SYMPTOM": ("Disease", "Symptom"),
    "USES_DRUG": ("Disease", "Drug"),
    "RECOMMENDS_EXAM": ("Disease", "Examination"),
    "RELATED_DISEASE": ("Disease", "Disease"),
}


def fuse(rule_rows: list[dict], llm_rows: list[dict], normalizer: NameNormalizer, strict_llm: bool = False):
    nodes: dict[tuple[str, str], dict] = {}
    skipped_relations: list[tuple] = []
    edge_acc: dict[tuple[str, str, str], dict] = defaultdict(
        lambda: {"qa_ids": set(), "methods": set(), "evidence": "", "evidence_qa": "", "scope": "general"})

    def add_node(name: str, typ: str, mentions: int = 1, strict: bool = False) -> tuple[str, str] | None:
        if typ not in {"Disease", "Symptom", "Drug", "Examination"}:
            return None
        name, typ = normalizer.normalize(name, typ)
        if not name or typ not in {"Disease", "Symptom", "Drug", "Examination"}:
            return None
        if strict and name not in normalizer.term_map:
            # 严格模式：大模型产物中不在医学词典里的实体一律不进入图谱（抑制开放抽取噪声）
            return None
        key = (typ, name)
        nodes.setdefault(key, {"mentions": 0, "qa_ids": set()})
        nodes[key]["mentions"] += max(0, int(mentions or 1))
        return key

    for row in rule_rows:
        qa_id = row["qa_id"]
        for e in row.get("entities", []):
            key = add_node(e["name"], e["type"], e.get("mentions", 1))
            if key:
                nodes[key]["qa_ids"].add(qa_id)
        for r in row.get("relations", []):
            rel = r["relation"]
            if rel not in REL_DOMAIN:
                continue
            h = add_node(r["head"], REL_DOMAIN[rel][0], 0)
            t = add_node(r["tail"], REL_DOMAIN[rel][1], 0)
            if not h or not t or h[1] == t[1]:
                continue
            if h[0] != REL_DOMAIN[rel][0] or t[0] != REL_DOMAIN[rel][1]:
                skipped_relations.append((r["head"], rel, r["tail"]))
                continue
            acc = edge_acc[(h[1], rel, t[1])]
            acc["qa_ids"].add(qa_id)
            acc["methods"].add("rule")
            if not acc["evidence"] and r.get("evidence"):
                acc["evidence"] = r["evidence"]
                acc["evidence_qa"] = qa_id
                acc["scope"] = r.get("scope", "general")

    for row in llm_rows:
        if not row.get("parse_ok") and not row.get("entities") and not row.get("relations"):
            continue
        qa_id = row["qa_id"]
        for e in row.get("entities", []):
            key = add_node(e["name"], e["type"], 1, strict=strict_llm)
            if key:
                nodes[key]["qa_ids"].add(qa_id)
        for r in row.get("relations", []):
            rel = r["relation"]
            if rel not in REL_DOMAIN:
                continue
            h = add_node(r["head"], REL_DOMAIN[rel][0], 0, strict=strict_llm)
            t = add_node(r["tail"], REL_DOMAIN[rel][1], 0, strict=strict_llm)
            if not h or not t or h[1] == t[1]:
                continue
            if h[0] != REL_DOMAIN[rel][0] or t[0] != REL_DOMAIN[rel][1]:
                skipped_relations.append((r["head"], rel, r["tail"]))
                continue
            acc = edge_acc[(h[1], rel, t[1])]
            acc["qa_ids"].add(qa_id)
            acc["methods"].add("llm")
            if not acc["evidence"] and r.get("evidence"):
                acc["evidence"] = r["evidence"]
                acc["evidence_qa"] = qa_id
                acc["scope"] = r.get("scope", "general")
            # 两路都抽到时，若规则证据缺失/过短，可用模型证据补全
            if len(acc["evidence"]) < 6 and len(r.get("evidence", "")) >= 6:
                acc["evidence"] = r["evidence"]

    edges = []
    for (head, rel, tail), acc in sorted(edge_acc.items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        methods = [m for m in ("rule", "llm") if m in acc["methods"]]
        edges.append({
            "head": head, "head_type": REL_DOMAIN[rel][0], "relation": rel,
            "tail": tail, "tail_type": REL_DOMAIN[rel][1],
            "qa_id": acc["evidence_qa"] or sorted(acc["qa_ids"])[0],
            "evidence": acc["evidence"][:160],
            "scope": acc["scope"],
            "method": "+".join(methods),
            "support": len(acc["qa_ids"]),
        })
    node_rows = [{"type": typ, "name": name, "mention_count": info["mentions"]}
                 for (typ, name), info in sorted(nodes.items())]
    # 只保留真正被边引用的节点 + 所有实体节点（孤立节点也保留，便于统计覆盖）
    if skipped_relations:
        log(f"警告：因实体类型与关系定义冲突跳过 {len(skipped_relations)} 条关系，例如 {skipped_relations[:3]}")
    return node_rows, edges


def export_csv(nodes: list[dict], edges: list[dict]) -> None:
    proc = ROOT / "data" / "processed"
    with (proc / "kg_nodes.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["type", "name", "mention_count"])
        w.writeheader(); w.writerows(nodes)
    with (proc / "kg_edges.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["head", "head_type", "relation", "tail", "tail_type",
                                          "qa_id", "evidence", "scope", "method", "support"])
        w.writeheader(); w.writerows(edges)


def import_graph(db: TuGraphClient, graph: str, nodes: list[dict], edges: list[dict],
                 max_edges: int = 0) -> None:
    log(f"导入节点 {len(nodes)} 个 ...")
    for i, n in enumerate(nodes, 1):
        stmt = (f"MERGE (n:{n['type']} {{name:{cypher_str(n['name'])}}}) "
                f"SET n.mention_count = {int(n['mention_count'])}")
        db.rows(stmt, graph)
        if i % 100 == 0:
            log(f"  节点 {i}/{len(nodes)}")
    target_edges = edges[:max_edges] if max_edges else edges
    log(f"导入关系 {len(target_edges)} 条 ...")
    for i, e in enumerate(target_edges, 1):
        stmt = (
            f"MATCH (a:{e['head_type']} {{name:{cypher_str(e['head'])}}}), "
            f"(b:{e['tail_type']} {{name:{cypher_str(e['tail'])}}}) "
            f"MERGE (a)-[r:{e['relation']}]->(b) "
            f"SET r.qa_id = {cypher_str(e['qa_id'])}, r.evidence = {cypher_str(e['evidence'])}, "
            f"r.scope = {cypher_str(e['scope'])}, r.method = {cypher_str(e['method'])}, "
            f"r.support = {int(e['support'])}"
        )
        if "source_refs" in e:
            stmt += f", r.source_refs = {cypher_str(e['source_refs'])}"
        db.rows(stmt, graph)
        if i % 500 == 0:
            log(f"  关系 {i}/{len(target_edges)}")
    log("导入完成")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rule", default=str(ROOT / "data/processed/rule_all.jsonl"))
    parser.add_argument("--llm", default="", help="大模型抽取结果（可选）；留空则只导入规则结果")
    parser.add_argument("--graph", default="")
    parser.add_argument("--skip-import", action="store_true")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--max-edges", type=int, default=0)
    parser.add_argument("--stats-out", default="results/graph_stats.json", help="统计输出（相对项目根目录）")
    parser.add_argument("--llm-strict", action="store_true",
                        help="严格融合：大模型只补充词典内规范实体构成的新边，丢弃词典外实体/边")
    args = parser.parse_args()

    rule_rows = read_jsonl(args.rule)
    llm_rows = read_jsonl(args.llm) if args.llm else []
    normalizer = NameNormalizer()
    nodes, edges = fuse(rule_rows, llm_rows, normalizer, strict_llm=args.llm_strict)
    export_csv(nodes, edges)

    node_by_type = Counter(n["type"] for n in nodes)
    edge_by_rel = Counter(e["relation"] for e in edges)
    edge_by_method = Counter(e["method"] for e in edges)
    stats = {
        "rule_dialogues": len(rule_rows), "llm_dialogues": len(llm_rows), "llm_strict": bool(args.llm_strict),
        "nodes": len(nodes), "edges": len(edges),
        "nodes_by_type": dict(node_by_type), "edges_by_relation": dict(edge_by_rel),
        "edges_by_method": dict(edge_by_method),
        "avg_support": round(sum(e["support"] for e in edges) / max(1, len(edges)), 3),
    }
    log(f"融合完成：节点 {len(nodes)} 个 {dict(node_by_type)}；关系 {len(edges)} 条 {dict(edge_by_rel)}")
    log(f"关系来源分布：{dict(edge_by_method)}")
    write_json(ROOT / args.stats_out, stats)
    if args.skip_import:
        log("--skip-import：跳过入库")
        return
    db = TuGraphClient(graph=args.graph or None)
    graph = args.graph or db.graph
    init_schema(db, graph, reset=args.reset)
    import_graph(db, graph, nodes, edges, max_edges=args.max_edges)
    log("数据库内计数核对：")
    for label in ("Disease", "Symptom", "Drug", "Examination"):
        cnt = db.scalar(f"MATCH (n:{label}) RETURN count(n)", graph)
        log(f"  {label}: {cnt}")
    for rel in EDGE_SCHEMA:
        cnt = db.scalar(f"MATCH ()-[r:{rel}]->() RETURN count(r)", graph)
        log(f"  {rel}: {cnt}")


if __name__ == "__main__":
    main()
