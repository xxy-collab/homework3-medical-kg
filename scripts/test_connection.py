"""Step 1：环境自检 —— 登录远端 TuGraph、验证 REST 与 Bolt 两种 Python 客户端连接。

运行：
  python scripts/test_connection.py [--out results/connection_test.json]
输出：终端摘要 + 连接记录 JSON（不含任何凭据）。默认写入 results/connection_test.json，
      可用 --out 写到其他位置，避免覆盖历史记录。
"""
from __future__ import annotations

import argparse
import time

from kg_common import ROOT, TuGraphClient, env, load_env, log, write_json

NODE_LABELS = ["Disease", "Symptom", "Drug", "Examination"]
REL_LABELS = ["HAS_SYMPTOM", "USES_DRUG", "RECOMMENDS_EXAM", "RELATED_DISEASE"]


def main() -> None:
    ap = argparse.ArgumentParser(description="TuGraph REST 与 Bolt 连接自检")
    ap.add_argument("--out", default="results/connection_test.json",
                    help="连接记录输出路径，相对于项目根目录")
    args = ap.parse_args()
    load_env()
    url = env("TUGRAPH_URL", "http://127.0.0.1:7070")
    graph = env("TUGRAPH_GRAPH", "medical_kg_cn")
    user = env("TUGRAPH_USER", "admin")
    log("=" * 62)
    log(" TuGraph 连接自检（远端阿里云实例）")
    log("=" * 62)
    log("连接配置由本地环境提供")

    t0 = time.perf_counter()
    db = TuGraphClient()
    login_ms = round((time.perf_counter() - t0) * 1000, 1)
    log(f"[1] REST 登录成功（{login_ms} ms）")

    t0 = time.perf_counter()
    graphs = db.list_graphs()
    elapsed = round((time.perf_counter() - t0) * 1000, 1)
    log(f"[2] 图列表查询完成（{elapsed} ms）：{', '.join(graphs) if graphs else '无'}")

    t0 = time.perf_counter()
    ret = db.scalar("RETURN 1 AS connected", "default")
    log(f"[3] REST 查询 RETURN 1 = {ret}（{round((time.perf_counter() - t0) * 1000, 1)} ms）")

    stats = {"nodes": {}, "relations": {}}
    exists = graph in graphs
    total_n = total_e = 0
    if exists:
        for label in NODE_LABELS:
            n = db.scalar(f"MATCH (n:{label}) RETURN count(n)", graph)
            stats["nodes"][label] = n; total_n += n or 0
        for label in REL_LABELS:
            n = db.scalar(f"MATCH ()-[r:{label}]->() RETURN count(r)", graph)
            stats["relations"][label] = n; total_e += n or 0
        stats.update(total_nodes=total_n, total_edges=total_e)
        log(f"[4] 目标图 {graph} 存在：节点 {total_n}，关系 {total_e}")
        for label in NODE_LABELS:
            log(f"      {label:<12} {stats['nodes'][label]}")
        for label in REL_LABELS:
            log(f"      {label:<16} {stats['relations'][label]}")
    else:
        log(f"[4] 目标图 {graph} 尚未创建（先运行 scripts/init_schema.py）")

    bolt_ok, bolt_msg, bolt_nodes, bolt_edges = False, "", None, None
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(
            url.replace("http://", "bolt://").replace(":7070", ":7687"),
            auth=(user, env("TUGRAPH_PASSWORD")), connection_timeout=10,
        )
        with driver.session(database=graph if exists else "default") as session:
            rec = session.run("RETURN 1 AS connected").single()
            bolt_ok = bool(rec and rec["connected"] == 1)
            if exists:
                bolt_nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
                bolt_edges = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        driver.close()
        bolt_msg = "Bolt 7687 连接成功，RETURN 1 校验通过"
        log(f"[5] {bolt_msg}")
        if exists and bolt_nodes is not None:
            same = (bolt_nodes, bolt_edges) == (total_n, total_e)
            log(f"      Bolt 读回 {graph}：节点 {bolt_nodes}，关系 {bolt_edges}（与 REST 一致：{same}）")
    except Exception as exc:  # noqa: BLE001
        bolt_msg = f"Bolt 连接不可用（不影响 REST 实验）：{type(exc).__name__}: {str(exc)[:80]}"
        log(f"[5] {bolt_msg}")

    ok = login_ms >= 0 and ret == 1 and exists
    log(f"结论：{'TuGraph 与本地 Python 客户端连接正常' if ok else '连接或目标图状态异常'}")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, {
        "rest_login_ok": True, "login_ms": login_ms,
        "target_graph": graph, "graph_exists": exists, "rest_return_1": ret,
        "graph_stats": stats, "bolt_ok": bolt_ok, "bolt_message": bolt_msg,
        "bolt_nodes": bolt_nodes, "bolt_edges": bolt_edges,
        "bolt_matches_rest": (bolt_nodes, bolt_edges) == (total_n, total_e) if exists else None,
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


if __name__ == "__main__":
    main()
