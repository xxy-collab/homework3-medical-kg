"""图谱构建：用 / 不用大模型 的对比汇总（截图 10 与 README 表格）。

读取：
  results/graph_stats_rule100.json         同一 100 条对话，仅规则（--skip-import）
  results/graph_stats_llm100_only.json     同一 100 条对话，仅大模型（--skip-import）
  results/graph_stats_rule100_llm100.json         同一 100 条对话，规则+大模型 朴素融合（--skip-import）
  results/graph_stats_rule100_llm100_strict.json  同一 100 条对话，规则+大模型 严格融合（--llm-strict）
  results/graph_stats.json                 全量 7241 条规则图
  results/graph_quality.json               全量规则图质量
  results/graph_stats_llm.json             全量规则图 + 100 条大模型抽取 融合图（远端第二个图）
  results/graph_quality_llm.json           该融合图质量
用法：python scripts/compare_graphs.py
"""
from __future__ import annotations

import json

from kg_common import ROOT

RES = ROOT / "results"


def load(name):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def main():
    r100 = load("graph_stats_rule100.json")
    l100 = load("graph_stats_llm100_only.json")
    b100 = load("graph_stats_rule100_llm100.json")
    s100 = load("graph_stats_rule100_llm100_strict.json")
    g_main = load("graph_stats.json")
    q_main = load("graph_quality.json")
    g_mix = load("graph_stats_llm.json")
    q_mix = load("graph_quality_llm.json")

    print("=" * 78)
    print("图谱构建：用 / 不用大模型 对比")
    print("=" * 78)
    print("A. 相同 100 条对话上的局部融合（本地计算，入库前）")
    print(f"  {'方法':<26}{'节点':>8}{'关系':>8}{'关系来源(method)':>30}")
    for label, s in [("仅规则（不用大模型）", r100), ("仅大模型（用大模型）", l100),
                     ("规则 + 大模型（朴素融合）", b100), ("规则 + 大模型（严格融合）", s100)]:
        if s:
            print(f"  {label:<26}{s['nodes']:>8}{s['edges']:>8}    {s.get('edges_by_method')}")
    if r100 and l100 and b100 and s100:
        shared = r100["edges"] + l100["edges"] - b100["edges"]
        print(f"  两路抽到同一 (head,relation,tail) 的关系：{shared} 条；大模型独有边：{l100['edges'] - shared} 条")
        print(f"  严格融合只保留其中端点均在词典内的新增边：{s100['edges'] - r100['edges']} 条"
              f"（节点 {r100['nodes']} → {s100['nodes']}，关系 {r100['edges']} → {s100['edges']}）")
    if g_main and q_main:
        q = q_main["quality"]
        print("\nB. TuGraph 远端：全量规则图 vs 规则+大模型融合图")
        print(f"  {'图':<28}{'节点':>7}{'关系':>7}{'S':>7}{'C':>7}{'N':>7}{'R':>7}{'T':>7}{'V':>7}{'Q':>8}")
        print(f"  {'medical_kg_cn (仅规则)':<26}{g_main['nodes']:>8}{g_main['edges']:>8}"
              f"{q['S_structure']:>8.3f}{q['C_evidence']:>8.3f}{q['N_normalization']:>8.3f}"
              f"{q['R_relation_validity']:>8.3f}{q['T_traceability']:>8.3f}{q['V_coverage']:>8.3f}{q['Q_total']:>9.4f}")
        if g_mix and q_mix:
            q2 = q_mix["quality"]
            print(f"  {'medical_kg_cn_llm (规则+大模型)':<24}{g_mix['nodes']:>8}{g_mix['edges']:>8}"
                  f"{q2['S_structure']:>8.3f}{q2['C_evidence']:>8.3f}{q2['N_normalization']:>8.3f}"
                  f"{q2['R_relation_validity']:>8.3f}{q2['T_traceability']:>8.3f}{q2['V_coverage']:>8.3f}{q2['Q_total']:>9.4f}")
            m = g_mix.get("edges_by_method", {})
            print(f"  融合图关系来源：{m}；相对仅规则图 节点 +{g_mix['nodes'] - g_main['nodes']}，"
                  f"关系 +{g_mix['edges'] - g_main['edges']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
