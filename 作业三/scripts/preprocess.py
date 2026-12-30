"""Step 2-1：医疗问答 CSV 预处理。

原始数据：Chinese Medical Dialogue Dataset（阿里云天池）内科样例，
字段为 department, title, ask, answer。本实验只把 ask + answer 当作医患对话文本，
department / title 不参与任何三元组构造（不使用结构化元数据建图）。

输出：
  data/processed/dialogues.jsonl     清洗后的全量问答（qa_id, ask, answer）
  data/processed/sample_200.jsonl    固定随机种子抽取的 200 条实验样本（规则 vs 大模型对比用）
  results/preprocess_stats.json      预处理统计
"""
from __future__ import annotations

import csv
import random
import re
from pathlib import Path

from kg_common import ROOT, log, norm_text, write_json, write_jsonl

RAW = ROOT / "data" / "raw" / "chinese_medical_dialogue_neike_sample.csv"
OUT_DIR = ROOT / "data" / "processed"
SEED = 20261224
SAMPLE_N = 200


def main() -> None:
    rows: list[dict] = []
    stats = {"raw_rows": 0, "empty_rows": 0, "short_answer": 0, "duplicate": 0}
    seen: set[str] = set()
    with RAW.open(encoding="gb18030", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader, start=2):
            stats["raw_rows"] += 1
            ask = re.sub(r"\s+", "", norm_text(row.get("ask")))
            answer = re.sub(r"\s+", "", norm_text(row.get("answer")))
            if not ask or not answer:
                stats["empty_rows"] += 1
                continue
            if len(answer) < 20 or len(ask) < 4:
                stats["short_answer"] += 1
                continue
            key = ask + "||" + answer
            if key in seen:
                stats["duplicate"] += 1
                continue
            seen.add(key)
            rows.append({
                "qa_id": f"neike_{idx - 1:05d}",
                "ask": ask,
                "answer": answer,
                "ask_len": len(ask),
                "answer_len": len(answer),
            })
    write_jsonl(OUT_DIR / "dialogues.jsonl", rows)

    rng = random.Random(SEED)
    sample = rng.sample(rows, min(SAMPLE_N, len(rows)))
    for i, row in enumerate(sample, start=1):
        row["sample_id"] = f"S{i:03d}"
    write_jsonl(OUT_DIR / "sample_200.jsonl", sample)

    avg_ask = sum(r["ask_len"] for r in rows) / len(rows)
    avg_ans = sum(r["answer_len"] for r in rows) / len(rows)
    summary = {
        **stats,
        "kept": len(rows),
        "sample_size": len(sample),
        "seed": SEED,
        "avg_ask_len": round(avg_ask, 1),
        "avg_answer_len": round(avg_ans, 1),
        "source": "Chinese Medical Dialogue Dataset (Tianchi, 内科样例 7644 条)",
        "used_fields_for_graph": ["ask", "answer"],
        "unused_metadata_fields": ["department", "title"],
    }
    write_json(ROOT / "results" / "preprocess_stats.json", summary)
    log(f"预处理完成：原始 {stats['raw_rows']} 条 → 保留 {len(rows)} 条；抽样 {len(sample)} 条")
    log(f"平均提问长度 {avg_ask:.1f} 字，平均回答长度 {avg_ans:.1f} 字")


if __name__ == "__main__":
    main()
