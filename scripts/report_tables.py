"""汇总各实验结果，生成报告用 Markdown 表格与统一摘要 JSON。

输入（均在 results/ 下，存在才读取）：
  preprocess_stats.json, rule_extraction_stats.json, connection_test.json,
  graph_stats.json, graph_quality.json, extraction_eval_{rule,llm}.json,
  text2cypher_summary_{rule,llm_no_schema,llm_schema,llm_schema_fewshot}.json,
  graph_stats_llm.json, graph_quality_llm.json
输出：
  results/text2cypher_summary.json（四种方法合并，模型名按实际部署的 Qwen2.5-3B-Instruct 标注）
  results/report_metrics.json（全部关键指标）
  stdout：Markdown 表格

用法：python scripts/report_tables.py [--terminal]
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter
from pathlib import Path

from kg_common import ROOT, read_jsonl, write_json

RES = ROOT / "results"
MODES = ["rule", "llm_no_schema", "llm_schema", "llm_schema_fewshot"]
MODEL_NOTE = "Qwen2.5-3B-Instruct (Q4_K_M, llama.cpp CPU 本地推理)"


def load(name: str):
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def dwidth(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(s))


def pad(s, width: int, align: str = "left") -> str:
    s = str(s)
    gap = max(0, width - dwidth(s))
    return (" " * gap + s) if align == "right" else (s + " " * gap)


def pct(x, digits=1):
    return "-" if x is None else f"{x * 100:.{digits}f}%"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def compute_cascade():
    """离线组合：规则优先；仅当规则返回“无法识别意图/实体不在图谱”时回退到 few-shot 大模型。
    规则明确判定为越界/写操作（安全拒答）时保持拒答，不回退。不重新调用模型，仅组合已保存预测。"""
    rp = ROOT / "results/predictions_rule.jsonl"
    fp = ROOT / "results/predictions_llm_schema_fewshot.jsonl"
    if not (rp.exists() and fp.exists()):
        return None
    cases = json.loads((ROOT / "data/testset/text2cypher_testset.json").read_text(encoding="utf-8"))["cases"]
    pr = {json.loads(l)["id"]: json.loads(l) for l in rp.read_text(encoding="utf-8").splitlines() if l.strip()}
    pf = {json.loads(l)["id"]: json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()}
    recs, fallback = [], 0
    for c in cases:
        r, f = pr[c["id"]], pf[c["id"]]
        reason = str(r.get("reason") or "")
        refuse = bool(r.get("unsupported")) and ("超出图谱" in reason or "只读" in reason)
        if r.get("unsupported") and not refuse:
            used, correct, sec = "llm", bool(f["correct"]), (r.get("seconds") or 0) + (f.get("seconds") or 0)
            fallback += 1
        else:
            used, correct, sec = "rule", bool(r["correct"]), r.get("seconds") or 0
        recs.append({"id": c["id"], "category": c["category"], "gold_type": c["gold_type"],
                     "correct": correct, "used": used, "seconds": sec})

    def acc(group):
        return round(sum(x["correct"] for x in group) / len(group), 4) if group else None
    sup = [x for x in recs if x["gold_type"] != "unsupported"]
    unsup = [x for x in recs if x["gold_type"] == "unsupported"]
    cnt = [x for x in recs if x["gold_type"] == "count"]
    lst = [x for x in recs if x["gold_type"] == "list"]
    secs = sorted(x["seconds"] for x in recs)
    cats = sorted({x["category"] for x in recs})
    summary = {
        "mode": "cascade", "label": "级联：规则优先 + 大模型兜底（离线组合）",
        "total": len(recs), "completed": len(recs), "correct": sum(x["correct"] for x in recs),
        "accuracy": acc(recs), "supported_total": len(sup), "supported_accuracy": acc(sup),
        "count_total": len(cnt), "count_accuracy": acc(cnt), "list_total": len(lst), "list_accuracy": acc(lst),
        "unsupported_total": len(unsup), "unsupported_accuracy": acc(unsup),
        "out_of_schema_accuracy": acc([x for x in unsup if x["category"] == "unsupported"]),
        "write_refusal_accuracy": None, "valid_cypher_rate": None, "execution_rate": None,
        "write_attempts": 0, "median_latency_s": round(secs[len(secs) // 2], 3),
        "mean_latency_s": round(sum(secs) / len(secs), 3),
        "by_category": {c: acc([x for x in recs if x["category"] == c]) for c in cats},
        "by_intent": {}, "fallback_to_llm": fallback,
        "note": "离线组合分析：仅在规则无法解析意图时调用大模型；安全拒答题不调用大模型。",
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--terminal", action="store_true", help="终端紧凑输出（用于截图）")
    args = ap.parse_args()

    pre = load("preprocess_stats.json") or {}
    rule_stats = load("rule_extraction_stats.json") or {}
    conn = load("connection_test.json") or {}
    g_rule = load("graph_stats.json") or {}
    q_rule = load("graph_quality.json") or {}
    g_llm = load("graph_stats_llm.json")
    q_llm = load("graph_quality_llm.json")
    ev_rule = load("extraction_eval_rule.json")
    ev_llm = load("extraction_eval_llm.json")

    summaries = {}
    for m in MODES:
        s = load(f"text2cypher_summary_{m}.json")
        if s:
            summaries[m] = s
    cascade = compute_cascade()
    if cascade:
        write_json(RES / "text2cypher_summary_cascade.json", cascade)
    combined = {"model": MODEL_NOTE, "testset_size": next(iter(summaries.values()))["total"] if summaries else 0,
                "methods": [summaries[m] for m in MODES if m in summaries] + ([cascade] if cascade else [])}
    if summaries:
        write_json(RES / "text2cypher_summary.json", combined)

    # 大模型抽取统计
    llm_rows = read_jsonl(ROOT / "data/processed/llm_sample_100.jsonl")
    llm_stats = None
    if llm_rows:
        ent_by_type, rel_by_type, parse_ok, secs = Counter(), Counter(), 0, 0.0
        for r in llm_rows:
            parse_ok += int(bool(r.get("parse_ok")))
            secs += r.get("seconds") or 0
            for e in r.get("entities", []):
                ent_by_type[e["type"]] += 1
            for x in r.get("relations", []):
                rel_by_type[x["relation"]] += 1
        llm_stats = {"dialogues": len(llm_rows), "parse_ok": parse_ok,
                     "entities": sum(ent_by_type.values()), "relations": sum(rel_by_type.values()),
                     "entity_by_type": dict(ent_by_type), "relation_by_type": dict(rel_by_type),
                     "avg_seconds": round(secs / len(llm_rows), 2)}
        write_json(RES / "llm_extraction_stats.json", llm_stats)

    metrics = {"preprocess": pre, "rule_extraction": rule_stats, "llm_extraction": llm_stats,
               "connection": conn, "graph_rule": g_rule, "quality_rule": q_rule,
               "graph_llm": g_llm, "quality_llm": q_llm,
               "extraction_eval_rule": ev_rule, "extraction_eval_llm": ev_llm,
               "text2cypher": combined}
    write_json(RES / "report_metrics.json", metrics)

    if args.terminal:
        print("=" * 76)
        print("Text2Cypher 对比实验（150 题，同一图谱，同一模型 Qwen2.5-3B-Instruct）")
        print("=" * 76)
        cols = [(26, "left"), (10, "right"), (8, "right"), (9, "right"), (10, "right"), (10, "right"), (10, "right")]
        def line(cells):
            return "".join(pad(c, w, a) for c, (w, a) in zip(cells, cols))
        print(line(["方法", "正确/总数", "总体", "支持题", "越界拒答", "合法率", "中位延迟"]))
        for m in MODES:
            s = summaries.get(m)
            if not s:
                continue
            print(line([s["label"], f"{s['correct']}/{s['total']}", pct(s["accuracy"]),
                        pct(s["supported_accuracy"]), pct(s["unsupported_accuracy"]),
                        pct(s["valid_cypher_rate"]), f"{s['median_latency_s']:.3f}s"]))
        if cascade:
            print(line(["级联(规则优先+LLM兜底)", f"{cascade['correct']}/{cascade['total']}", pct(cascade["accuracy"]),
                        pct(cascade["supported_accuracy"]), pct(cascade["unsupported_accuracy"]),
                        "-", f"{cascade['median_latency_s']:.3f}s"]))
        cats = ["forward", "reverse", "count", "common", "two_symptoms", "multihop", "unsupported"]
        cat_cn = {"forward": "正向", "reverse": "反向", "count": "计数", "common": "共同症状",
                  "two_symptoms": "两症状查病", "multihop": "两跳", "unsupported": "越界/写操作"}
        labels = {m: {"rule": "规则", "llm_no_schema": "无Schema", "llm_schema": "+Schema",
                      "llm_schema_fewshot": "+Schema+FewShot"}[m] for m in MODES if m in summaries}
        active = [m for m in MODES if m in summaries]
        print("\n分类型准确率：")
        cc = [(14, "left")] + [(max(9, dwidth(labels[m]) + 2), "right") for m in active]
        def cline(cells):
            return "".join(pad(c, w, a) for c, (w, a) in zip(cells, cc))
        print(cline(["类别"] + [labels[m] for m in active]))
        for c in cats:
            print(cline([cat_cn[c]] + [pct(summaries[m]["by_category"].get(c)) for m in active]))
        if ev_rule or ev_llm:
            print("\n抽取评测（15 篇人工标注对话）：")
            for ev in (ev_rule, ev_llm):
                if ev:
                    print(f"  {ev['method']:<6} 实体 P/R/F1 = {ev['entity']['precision']:.3f}/{ev['entity']['recall']:.3f}/{ev['entity']['f1']:.3f}  "
                          f"关系 P/R/F1 = {ev['relation']['precision']:.3f}/{ev['relation']['recall']:.3f}/{ev['relation']['f1']:.3f}")
        if q_rule:
            q = q_rule["quality"]
            print(f"\n图谱质量（仅规则 {g_rule.get('nodes')} 节点/{g_rule.get('edges')} 边）：")
            print(f"  S={q['S_structure']:.3f} C={q['C_evidence']:.3f} N={q['N_normalization']:.3f} "
                  f"R={q['R_relation_validity']:.3f} T={q['T_traceability']:.3f} V={q['V_coverage']:.3f}  => Q={q['Q_total']}")
        if q_llm and g_llm:
            q = q_llm["quality"]
            print(f"图谱质量（规则+大模型 {g_llm.get('nodes')} 节点/{g_llm.get('edges')} 边）：")
            print(f"  S={q['S_structure']:.3f} C={q['C_evidence']:.3f} N={q['N_normalization']:.3f} "
                  f"R={q['R_relation_validity']:.3f} T={q['T_traceability']:.3f} V={q['V_coverage']:.3f}  => Q={q['Q_total']}")
        print("=" * 76)
        return

    # ---------------- Markdown 表格 ----------------
    print("### 数据与图谱规模\n")
    rows = [
        ["原始中文医疗对话（内科，天池）", pre.get("raw_rows", "-"), "字段 department/title/ask/answer；只用 ask+answer"],
        ["清洗后有效对话", pre.get("kept", "-"), f"去重 {pre.get('duplicate', '-')}，过短 {pre.get('short_answer', '-')}"],
        ["LLM 抽取评测样本", llm_stats["dialogues"] if llm_stats else 200, "与规则方法同分布随机抽样（种子 20261224）"],
        ["人工标注金标（抽取评测）", 15, "53 个实体 / 15 条关系"],
        ["规则抽取覆盖语料", len(read_jsonl(ROOT / "data/processed/rule_all.jsonl")) if (ROOT / "data/processed/rule_all.jsonl").exists() else "-", "全量对话逐条规则抽取"],
        ["Text2Cypher 测试集", combined["testset_size"], "7 类题型，标准答案由图数据库执行标准 Cypher 得到"],
    ]
    print(table(["数据/集合", "规模", "说明"], rows))

    print("\n### 抽取效果（15 篇人工标注）\n")
    rows = []
    for ev in (ev_rule, ev_llm):
        if not ev:
            continue
        e, r = ev["entity"], ev["relation"]
        rows.append([ev["method"], f"{e['precision']:.3f}", f"{e['recall']:.3f}", f"{e['f1']:.3f}",
                     f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['f1']:.3f}"])
    print(table(["方法", "实体P", "实体R", "实体F1", "关系P", "关系R", "关系F1"], rows))

    print("\n### Text2Cypher 方法对比（150 题）\n")
    rows = []
    for m in MODES:
        s = summaries.get(m)
        if s:
            rows.append([s["label"], f"{s['correct']}/{s['total']}", pct(s["accuracy"]), pct(s["supported_accuracy"]),
                         pct(s["count_accuracy"]), pct(s["unsupported_accuracy"]), pct(s["valid_cypher_rate"]),
                         pct(s["execution_rate"]), f"{s['median_latency_s']:.3f}"])
    if cascade:
        rows.append([cascade["label"], f"{cascade['correct']}/{cascade['total']}", pct(cascade["accuracy"]),
                     pct(cascade["supported_accuracy"]), pct(cascade["count_accuracy"]),
                     pct(cascade["unsupported_accuracy"]), "-", "-", f"{cascade['median_latency_s']:.3f}"])
    print(table(["方法", "正确/总数", "总体", "支持题", "计数题", "越界拒答", "合法Cypher", "执行成功", "中位延迟(s)"], rows))

    print("\n### 分题型准确率\n")
    cats = ["forward", "reverse", "count", "common", "two_symptoms", "multihop", "unsupported"]
    cat_cn = {"forward": "正向(52)", "reverse": "反向(44)", "count": "计数(12)", "common": "共同症状(8)",
              "two_symptoms": "两症状查病(8)", "multihop": "两跳(8)", "unsupported": "越界/写操作(18)"}
    rows = [[cat_cn[c]] + [pct(summaries[m]["by_category"].get(c)) for m in MODES if m in summaries] for c in cats]
    print(table(["题型"] + [summaries[m]["label"] for m in MODES if m in summaries], rows))

    print("\n### 图谱统计与质量\n")
    rows = []
    if g_rule and q_rule:
        q = q_rule["quality"]
        rows.append(["规则（不用大模型）", g_rule["nodes"], g_rule["edges"], q["S_structure"], q["C_evidence"],
                     q["N_normalization"], q["R_relation_validity"], q["T_traceability"], q["V_coverage"], q["Q_total"]])
    if g_llm and q_llm:
        q = q_llm["quality"]
        rows.append(["规则 + 大模型", g_llm["nodes"], g_llm["edges"], q["S_structure"], q["C_evidence"],
                     q["N_normalization"], q["R_relation_validity"], q["T_traceability"], q["V_coverage"], q["Q_total"]])
    print(table(["图谱", "节点", "关系", "S", "C", "N", "R", "T", "V", "Q"], rows))


if __name__ == "__main__":
    main()
