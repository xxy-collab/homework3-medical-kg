"""Step 1：环境自检 —— 登录远端 TuGraph、验证 REST 与 Bolt 两种 Python 客户端连接。

运行：
  python scripts/test_connection.py
输出：终端摘要 + results/connection_test.json（不含任何凭据）
"""
from __future__ import annotations

import os
import time

from kg_common import ROOT, TuGraphClient, env, load_env, log, write_json

NODE_LABELS = ["Disease", "Symptom", "Drug", "Examination"]
REL_LABELS = ["HAS_SYMPTOM", "USES_DRUG", "RECOMMENDS_EXAM", "RELATED_DISEASE"]


def mask(secret: str) -> str:
    return "***" if not secret else ("*" * max(3, len(secret) - 2) + secret[-2:])


def main() -> None:
    load_env()
    url = env("TUGRAPH_URL", "http://127.0.0.1:7070")
    graph = env("TUGRAPH_GRAPH", "medical_kg_cn")
    user = env("TUGRAPH_USER", "admin")
    log("=" * 62)
    log(" TuGraph 连接自检（远端阿里云实例）")
    log("=" * 62)
    log(f"服务地址 : {url}")
    log(f"登录账号 : {user} / {mask(env('TUGRAPH_PASSWORD'))}（密码来自 .env，本脚本不打印明文）")

    t0 = time.perf_counter()
    db = TuGraphClient()
    login_ms = round((time.perf_counter() - t0) * 1000, 1)
    log(f"[1] REST 登录成功（{login_ms} ms），JWT 已获取（长度 {len(db.jwt or '')}，不落盘）")

    t0 = time.perf_counter()
    graphs = db.list_graphs()
    elapsed = round((time.perf_counter() - t0) * 1000, 1)
    log(f"[2] 图列表（{elapsed} ms）：{', '.join(graphs)}")

    t0 = time.perf_counter()
    ret = db.scalar("RETURN 1 AS connected", "default")
    log(f"[3] REST 查询 RETURN 1 = {ret}（{round((time.perf_counter() - t0) * 1000, 1)} ms）")

    stats = {"nodes": {}, "relations": {}}
    exists = graph in graphs
    if exists:
        total_n = total_e = 0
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

    bolt_ok, bolt_msg = False, ""
    try:
        from neo4j import GraphDatabase
        driver = GraphDatabase.driver(
            url.replace("http://", "bolt://").replace(":7070", ":7687"),
            auth=(user, env("TUGRAPH_PASSWORD")), connection_timeout=10,
        )
        with driver.session(database=graph if exists else "default") as session:
            rec = session.run("RETURN 1 AS connected").single()
            bolt_ok = bool(rec and rec["connected"] == 1)
        driver.close()
        bolt_msg = "Bolt 7687 连接成功，RETURN 1 校验通过"
        log(f"[5] {bolt_msg}")
    except Exception as exc:  # noqa: BLE001
        bolt_msg = f"Bolt 连接不可用（不影响 REST 实验）：{type(exc).__name__}: {str(exc)[:80]}"
        log(f"[5] {bolt_msg}")

    ok = login_ms >= 0 and ret == 1 and exists
    log(f"结论：{'TuGraph 与本地 Python 客户端连接正常' if ok else '连接或目标图状态异常'}")
    write_json(ROOT / "results" / "connection_test.json", {
        "url": url, "user": user, "password_masked": mask(env("TUGRAPH_PASSWORD")),
        "rest_login_ok": True, "login_ms": login_ms, "graphs": graphs,
        "target_graph": graph, "graph_exists": exists, "rest_return_1": ret,
        "graph_stats": stats, "bolt_ok": bolt_ok, "bolt_message": bolt_msg,
        "checked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })


if __name__ == "__main__":
    main()
