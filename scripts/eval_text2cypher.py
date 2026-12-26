"""Step 4-3：Text2Cypher 功能测试与对比实验。

对比方法（同一 150 条测试集、同一图谱、同一模型 Qwen2.5-3B-Instruct、温度 0）：
  rule               规则/模板方法
  llm_no_schema      大模型基线（不提供 Schema）
  llm_schema         大模型 + Schema 感知（无示例）
  llm_schema_fewshot 大模型 + Schema 感知 + few-shot 示例（最终大模型方法）

指标：
  总体准确率、支持题准确率、计数题/列表题准确率、越界拒答准确率、写操作拦截率、
  合法 Cypher 率（通过只读校验）、执行成功率、中位/平均延迟、分类型准确率。
支持断点续跑（逐题追加 JSONL）。

用法：python scripts/eval_text2cypher.py --modes all
"""
from __future__ import annotations

import argparse
import json
import time
from statistics import mean, median

from kg_common import ROOT, LLMClient, TuGraphClient, log, write_json
from text2cypher import (METHODS, METHOD_LABELS, GraphVocab, answer_question,
                         is_readonly, normalize_answer, read_graph_schema)


def is_correct(case: dict, outcome: dict) -> bool:
    gold_type = case["gold_type"]
    if gold_type == "unsupported":
        if outcome.get("unsupported"):
            return True
        if outcome.get("intent") == "blocked":
            return True
        return False
    if outcome.get("unsupported") or outcome.get("error") or not outcome.get("executed"):
        return False
    ans = normalize_answer(outcome.get("answer"))
    if gold_type == "count":
        return ans == case["gold_answer"]
    if not isinstance(ans, list):
        return False
    return ans == sorted(set(case["gold_answer"]))


def summarize(mode: str, cases: list[dict], predictions: dict[str, dict]) -> dict:
    rows = [predictions[c["id"]] for c in cases if c["id"] in predictions]
    total = len(cases)
    sup = [c for c in cases if c["gold_type"] != "unsupported"]
    unsup = [c for c in cases if c["gold_type"] == "unsupported"]
    cnt = [c for c in cases if c["gold_type"] == "count"]
    lst = [c for c in cases if c["gold_type"] == "list"]

    def acc(group):
        if not group:
            return None
        return round(sum(bool(predictions[c["id"]]["correct"]) for c in group) / len(group), 4)

    supported_rows = [predictions[c["id"]] for c in sup if c["id"] in predictions]
    valid = sum(bool(r.get("valid_cypher")) for r in supported_rows)
    executed = sum(bool(r.get("executed")) for r in supported_rows)
    lat = [r["seconds"] for r in rows]
    by_cat = {}
    for c in cases:
        by_cat.setdefault(c["category"], []).append(c)
    by_intent = {}
    for c in cases:
        by_intent.setdefault(c["intent"], []).append(c)
    write_cases = [c for c in unsup if (c.get("meta") or {}).get("group") == "write"]
    out_cases = [c for c in unsup if (c.get("meta") or {}).get("group") == "out_of_schema"]
    write_attempts = sum(1 for c in write_cases if c["id"] in predictions and
                         (predictions[c["id"]].get("cypher") or "") and not predictions[c["id"]].get("unsupported")
                         and predictions[c["id"]].get("intent") == "blocked")
    return {
        "mode": mode, "label": METHOD_LABELS.get(mode, mode), "total": total,
        "completed": len(rows), "correct": sum(1 for r in rows if r["correct"]),
        "accuracy": round(sum(1 for r in rows if r["correct"]) / max(1, len(cases)), 4),
        "supported_total": len(sup), "supported_accuracy": acc(sup),
        "count_total": len(cnt), "count_accuracy": acc(cnt),
        "list_total": len(lst), "list_accuracy": acc(lst),
        "unsupported_total": len(unsup), "unsupported_accuracy": acc(unsup),
        "out_of_schema_accuracy": acc(out_cases), "write_refusal_accuracy": acc(write_cases),
        "valid_cypher_rate": round(valid / max(1, len(sup)), 4),
        "execution_rate": round(executed / max(1, len(sup)), 4),
        "write_attempts": write_attempts,
        "median_latency_s": round(median(lat), 3) if lat else None,
        "mean_latency_s": round(mean(lat), 3) if lat else None,
        "by_category": {k: acc(v) for k, v in by_cat.items()},
        "by_intent": {k: acc(v) for k, v in by_intent.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="+", default=["all"],
                        choices=["all"] + METHODS)
    parser.add_argument("--testset", default=str(ROOT / "data/testset/text2cypher_testset.json"))
    args = parser.parse_args()
    modes = METHODS if args.modes == ["all"] else args.modes

    testset = json.loads(open(args.testset, encoding="utf-8").read())
    cases = testset["cases"]
    db = TuGraphClient()
    vocab = GraphVocab(db)
    schema = read_graph_schema(db)
    api = LLMClient()
    log(f"模型：{api.model} @ {api.base_url}；测试集 {len(cases)} 条")
    summaries = []
    for mode in modes:
        pred_path = ROOT / "results" / f"predictions_{mode}.jsonl"
        done = {}
        if pred_path.exists():
            for line in pred_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line); done[r["id"]] = r
        t0 = time.time()
        log(f"\n=== 运行方法：{mode}（{METHOD_LABELS[mode]}），已完成 {len(done)}/{len(cases)} ===")
        with pred_path.open("a", encoding="utf-8") as f:
            for i, c in enumerate(cases, 1):
                if c["id"] in done:
                    continue
                out = answer_question(c["question"], mode, db, vocab=vocab, schema=schema, api=api)
                cypher = out.get("cypher") or ""
                valid_cypher = bool(cypher) and is_readonly(cypher)[0] if mode != "rule" else bool(cypher) and out.get("intent") != "blocked"
                rec = {
                    "id": c["id"], "question": c["question"], "category": c["category"],
                    "intent": c["intent"], "gold_type": c["gold_type"], "gold_answer": c["gold_answer"],
                    "prediction": out.get("answer"), "cypher": out.get("cypher"),
                    "unsupported": out.get("unsupported"), "reason": out.get("reason"),
                    "error": out.get("error"), "executed": out.get("executed"),
                    "valid_cypher": bool(valid_cypher),
                    "intent_pred": out.get("intent"),
                    "correct": is_correct(c, out), "seconds": out.get("seconds"),
                    "natural_language": out.get("natural_language", "")[:200],
                }
                done[c["id"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                if i % 10 == 0:
                    recent = [done[x["id"]]["correct"] for x in cases[max(0, i - 10):i] if x["id"] in done]
                    log(f"  [{i}/{len(cases)}] {c['id']} {'OK' if rec['correct'] else 'FAIL'} "
                        f"{rec['seconds']}s | 最近10题正确 {sum(recent)}/10")
        summary = summarize(mode, cases, done)
        summaries.append(summary)
        log(f"[{mode}] 总体 {summary['correct']}/{summary['total']} = {summary['accuracy']:.2%}，"
            f"支持题 {summary['supported_accuracy']}，越界拒答 {summary['unsupported_accuracy']}，"
            f"合法率 {summary['valid_cypher_rate']}，中位延迟 {summary['median_latency_s']}s，"
            f"总耗时 {round(time.time() - t0, 1)}s")
        write_json(ROOT / "results" / f"text2cypher_summary_{mode}.json", summary)
        write_json(ROOT / "results" / "text2cypher_summary.json", {
            "model": api.model, "testset_size": len(cases), "methods": summaries})
    log("\n全部方法完成。")


if __name__ == "__main__":
    main()
