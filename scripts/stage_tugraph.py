"""V2 迁移。默认仅本地预检。--verify 只读，--create-new 只创建不存在的图。"""
import argparse
from collections import defaultdict
from datetime import datetime
from getpass import getpass
import hashlib
import json
import logging
import re
from urllib.parse import urlparse

from neo4j import GraphDatabase
from kg_common import TuGraphClient, cypher_str, env, load_env, read_jsonl, write_json
from local_graph import OUT, LocalGraph
from init_schema import init_schema, EDGE_SCHEMA
from build_kg import import_graph
from verify_quality import SAMPLE_QUERIES


def prepare(source):
    """只将代表片段和所有来源位置写入图，保留完整的本地证据表。"""
    refs = defaultdict(list)
    for s in read_jsonl(OUT / "sources.jsonl"):
        key = s["head"], s["relation"], s["tail"]
        if not (re.fullmatch(r"[a-zA-Z0-9_-]+", s["qa_id"]) and s["field"] in ("ask", "answer")
                and 0 <= s["start"] < s["end"] and s["end"] - s["start"] == len(s["evidence"])):
            raise ValueError("来源格式错误")
        refs[key].append(s)
    nodes = {(x["type"], x["name"]) for x in source.nodes}
    if len(nodes) != len(source.nodes):
        raise ValueError("重复节点")
    for e in source.edges:
        k = e["head"], e["relation"], e["tail"]
        if [e["head_type"], e["tail_type"]] != EDGE_SCHEMA[e["relation"]] or any(
            (e[t + "_type"], e[t]) not in nodes for t in ("head", "tail")
        ):
            raise ValueError("端点不匹配")
        group = refs.pop(k)
        if (len(group) != int(e["support"]) or len({s["qa_id"] for s in group}) != len(group)
                or not any(s["qa_id"] == e["qa_id"] and s["evidence"] == e["evidence"] for s in group)):
            raise ValueError("代表证据或来源计数不匹配")
        e["source_refs"] = ",".join(
            f"{s['qa_id']}:{s['field']}:{s['start']}:{s['end']}" for s in group
        )
    if refs:
        raise ValueError("存在未关联的证据")


def readback(run, source):
    """逐项比较，保留重复项。仅输出汇总和查询，不输出原文。"""
    node_rows, edge_rows = [], []
    for label in source.counts:
        rows = run(f"MATCH (n:{label}) RETURN n.name, n.mention_count")
        node_rows.extend((label, *r) for r in rows)
    for label, (start, end) in EDGE_SCHEMA.items():
        rows = run(
            f"MATCH (a:{start})-[r:{label}]->(b:{end}) RETURN a.name, b.name, "
            "r.qa_id, r.evidence, r.scope, r.method, r.support, r.source_refs"
        )
        edge_rows.extend((label, *r) for r in rows)
    expected_nodes = [(n["type"], n["name"], int(n["mention_count"])) for n in source.nodes]
    expected_edges = [
        (e["relation"], e["head"], e["tail"], e["qa_id"], e["evidence"], e["scope"],
         e["method"], int(e["support"]), e["source_refs"]) for e in source.edges
    ]
    nodes = run("MATCH (n) RETURN count(n)")[0][0]
    edges = run("MATCH ()-[r]->() RETURN count(r)")[0][0]
    matches = (nodes == len(expected_nodes) and edges == len(expected_edges)
               and sorted(node_rows) == sorted(expected_nodes)
               and sorted(edge_rows) == sorted(expected_edges))
    checks = []
    for name, cy in SAMPLE_QUERIES:
        if "evidence" in cy:
            cy = cy.replace("LIMIT 5", "ORDER BY s.name LIMIT 5")
        remote = run(cy)
        checks.append(dict(name=name, cypher=cy, matches=remote == source.rows(cy), n=len(remote)))
    return dict(nodes=nodes, edges=edges, source_refs=sum(len(row[-1].split(",")) for row in edge_rows),
                all_fields_match=matches, checks=checks,
                passed=matches and all(c["matches"] for c in checks))


def replay(run, source):
    results = {}
    for file in ("V2_new", "extra_predictions"):
        rows = [r for r in read_jsonl(OUT / (file + ".jsonl")) if r["executed"]]
        failed = []
        for r in rows:
            q = r["cypher"]
            local = source.rows(q)  # 本地只读白名单先行
            if sorted(local) != sorted(run(q)):
                failed.append(r["id"])
        results[file] = dict(queries=len(rows), matched=len(rows)-len(failed), failed=failed)
    return results


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--create-new", metavar="GRAPH", help="只允许新图，拒绝写入已有图")
    mode.add_argument("--verify", metavar="GRAPH", help="只读比对指定图")
    p.add_argument("--ask-password", action="store_true", help="交互输入密码，不保存")
    args = p.parse_args()
    source = LocalGraph()
    prepare(source)
    print("本地预检", source.counts, source.rel_counts, "来源", sum(int(e["support"]) for e in source.edges))
    g = args.create_new or args.verify
    if not g:
        print("仅本地验证，未连接服务器。")
        return
    if not re.fullmatch(r"medical_kg_cn|medical_kg_v2_[A-Za-z0-9_]{1,32}", g):
        p.error("仅支持课程目标图 medical_kg_cn 或以 medical_kg_v2_ 开头的独立图")
    load_env()
    password = getpass("TuGraph password: ") if args.ask_password else env("TUGRAPH_PASSWORD")
    db = TuGraphClient(graph=g, password=password, timeout=20, retries=1)
    exists = db.graph_exists(g)
    print("REST 认证成功，目标图", g, "已存在" if exists else "不存在")
    if args.create_new:
        if exists:
            p.error("同名图已存在，停止写入。可用 --verify 进行只读复核。")
        db.rows(f'CALL dbms.graph.createGraph({cypher_str(g)}, "Medical KG V2", 1)', "default")
        if not db.graph_exists(g) or db.vertex_labels(g) or db.edge_labels(g):
            raise RuntimeError("无法确认新图为空，已停止")
        init_schema(db, g, source_refs=True)
        import_graph(db, g, source.nodes, source.edges)
    elif not exists:
        p.error("找不到目标图")
    report = dict(graph=g, version="V2", counts=source.counts, relations=source.rel_counts,
                  sha256={fn: hashlib.sha256((OUT / fn).read_bytes()).hexdigest()
                          for fn in ("nodes.csv", "edges.csv", "sources.jsonl")})
    report["rest"] = readback(db.rows, source)
    print("REST 全量比对", report["rest"]["all_fields_match"])
    bolt_url = env("TUGRAPH_BOLT_URL") or f"bolt://{urlparse(db.url).hostname}:7687"
    with GraphDatabase.driver(bolt_url, auth=(db.user, password), connection_timeout=10) as driver:
        with driver.session(database=g) as session:
            def run(q):
                return [list(record) for record in session.run(q)]
            report["bolt"] = readback(run, source)
            print("Bolt 全量比对", report["bolt"]["all_fields_match"])
            report["bolt_replay"] = replay(run, source)
    report["checked_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    report["passed"] = (report["rest"]["passed"] and report["bolt"]["passed"]
                        and all(not x["failed"] for x in report["bolt_replay"].values()))
    write_json(OUT / f"{g}_verify.json", report)
    print("只读重放", report["bolt_replay"])
    if not report["passed"]:
        raise SystemExit("读回结果不一致，请核对验证记录。")
    print("全部核对通过。")


if __name__ == "__main__":
    logging.getLogger("neo4j").setLevel(logging.ERROR)
    main()
