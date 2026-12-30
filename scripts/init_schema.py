"""Step 1/2：TuGraph 图 Schema 初始化（4 类点 + 4 类边）。

点标签：Disease / Symptom / Drug / Examination，主键均为 name（唯一、非空），
        附带可选属性 mention_count(INT64) 与 description(STRING)。
边标签（有向）：
        HAS_SYMPTOM      Disease -> Symptom
        USES_DRUG        Disease -> Drug
        RECOMMENDS_EXAM  Disease -> Examination
        RELATED_DISEASE  Disease -> Disease
边属性：qa_id、evidence、scope、method、support（均 optional，MERGE 时写入）。

用法：python scripts/init_schema.py [--graph medical_kg_cn] [--reset]
"""
from __future__ import annotations

import argparse
import json

from kg_common import ROOT, TuGraphClient, cypher_str, log, write_json

VERTEX_LABELS = ["Disease", "Symptom", "Drug", "Examination"]
EDGE_SCHEMA = {
    "HAS_SYMPTOM": ["Disease", "Symptom"],
    "USES_DRUG": ["Disease", "Drug"],
    "RECOMMENDS_EXAM": ["Disease", "Examination"],
    "RELATED_DISEASE": ["Disease", "Disease"],
}
EDGE_PROPS = [("qa_id", "STRING"), ("evidence", "STRING"), ("scope", "STRING"),
              ("method", "STRING"), ("support", "INT64")]


def ensure_vertex_label(db: TuGraphClient, label: str, graph: str) -> bool:
    if label in db.vertex_labels(graph):
        return False
    db.rows(
        f"CALL db.createVertexLabel('{label}', 'name', "
        "'name', 'STRING', false, 'mention_count', 'INT64', true, 'description', 'STRING', true)",
        graph,
    )
    return True


def ensure_edge_label(db: TuGraphClient, label: str, graph: str, *, source_refs: bool = False) -> bool:
    if label in db.edge_labels(graph):
        return False
    src, dst = EDGE_SCHEMA[label]
    constraints = json.dumps([[src, dst]], ensure_ascii=False)
    fields = "".join(f", '{name}', '{typ}', true" for name, typ in EDGE_PROPS)
    if source_refs:
        fields += ", 'source_refs', 'STRING', true"
    stmt = f"CALL db.createEdgeLabel('{label}', {cypher_str(constraints)}{fields})"
    db.rows(stmt, graph)
    return True


def init_schema(db: TuGraphClient, graph: str, reset: bool = False, *, source_refs: bool = False) -> dict:
    if reset and db.graph_exists(graph):
        db.delete_graph(graph)
        log(f"已删除旧图 {graph}")
    created_graph = False
    if not db.graph_exists(graph):
        db.create_graph(graph, "Medical KG built from Chinese medical dialogues")
        created_graph = True
        log(f"已创建空图 {graph}")
    created_v, created_e = [], []
    for label in VERTEX_LABELS:
        if ensure_vertex_label(db, label, graph):
            created_v.append(label)
    for label in EDGE_SCHEMA:
        if ensure_edge_label(db, label, graph, source_refs=source_refs):
            created_e.append(label)
    # 读回真实 Schema，确认建表成功
    schema = {label: json.loads(db.rows(f"CALL db.getVertexSchema('{label}')", graph)[0][0])
              for label in VERTEX_LABELS}
    eschema = {label: json.loads(db.rows(f"CALL db.getEdgeSchema('{label}')", graph)[0][0])
               for label in EDGE_SCHEMA}
    log(f"Schema 就绪：图={graph}，新建点标签={created_v or '无'}，新建边标签={created_e or '无'}")
    return {"graph": graph, "created_graph": created_graph, "created_vertex_labels": created_v,
            "created_edge_labels": created_e, "vertex_schema": schema, "edge_schema": eschema}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", default="")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    db = TuGraphClient(graph=args.graph or None)
    info = init_schema(db, args.graph or db.graph, reset=args.reset)
    write_json(ROOT / "results" / "schema.json", info)
    for label, s in info["edge_schema"].items():
        props = ", ".join(f"{p['name']}:{p['type']}" for p in s["properties"])
        log(f"  {label}: {s['constraints'][0][0]} -> {s['constraints'][0][1]}  [{props}]")


if __name__ == "__main__":
    main()
