"""从逐题记录严格复算。保留历史原件，区分拒答和生成错误。"""
from collections import Counter
import json
from kg_common import ROOT, read_jsonl, write_jsonl, write_json
from local_graph import OUT
from text2cypher import METHODS, FEWSHOT_EXAMPLES
from eval_text2cypher import is_correct


def run():
    old = json.loads((ROOT / "data/testset/text2cypher_testset.json").read_text())["cases"]
    extra = json.loads((OUT / "extra_cases.json").read_text())
    shots = {q for q, _ in FEWSHOT_EXAMPLES}
    results = {}
    for m in METHODS:
        history = read_jsonl(ROOT / f"results/predictions_{m}.jsonl")
        out = []
        for case, r in zip(old, history, strict=True):
            assert case["id"] == r["id"] and case["question"] == r["question"]
            out.append(
                {
                    **r,
                    "original_correct": r["correct"],
                    "correct": is_correct(case, dict(r, answer=r["prediction"])),
                    "overlap": case["question"] in shots,
                }
            )
        write_jsonl(OUT / f"strict_{m}.jsonl", out)
        results[m] = dict(
            original=sum(r["original_correct"] for r in out),
            strict=sum(r["correct"] for r in out),
            changed=[r["id"] for r in out if r["correct"] != r["original_correct"]],
            strict_unseen_text=sum(r["correct"] for r in out if not r["overlap"]),
            explicit_refusal=sum(r["correct"] for r in out if r["gold_type"] == "unsupported"),
            executed=sum(r["executed"] for r in out if r["gold_type"] != "unsupported"),
        )
        path = OUT / f"fresh_{m}.jsonl"
        if not path.exists():
            continue
        rows = read_jsonl(path)
        for c, r in zip(extra, rows, strict=True):
            assert c["id"] == r["id"]
            r["correct"] = is_correct(c, r)
        summary = json.loads(path.with_suffix(".json").read_text())
        summary["correct"] = sum(r["correct"] for r in rows)
        for k in summary["by_category"]:
            summary["by_category"][k][0] = sum(r["correct"] for r in rows if r["category"] == k)
        write_jsonl(path, rows)
        write_json(path.with_suffix(".json"), summary)
    write_json(OUT / "historical_strict.json", results)
    print(results)


if __name__ == "__main__":
    run()
