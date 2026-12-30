"""补充集上的本地 CPU 推理。原模型文件不进入仓库，原始问答不会传到云端。"""
import argparse
import hashlib
import json
from statistics import median

from kg_common import ROOT, read_jsonl, write_json
from local_graph import LocalGraph, OUT
from text2cypher import answer_question, METHODS, FEWSHOT_EXAMPLES
from eval_text2cypher import is_correct


class Offline:
    def __init__(self, path):
        import llama_cpp

        with open(path, "rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d"
            ):
                raise ValueError("模型文件不完整或版本不符")
        self.model = llama_cpp.Llama(
            model_path=str(path),
            n_threads=4,
            n_ctx=3072,
            n_gpu_layers=0,
            n_batch=256,
            seed=2026,
            verbose=False,
        )
        self.calls = 0
        self.last = ""

    def chat(self, messages, max_tokens=128, **kwargs):
        self.calls += 1
        prompt = (
            "".join(
                "<|im_start|>" + m["role"] + "\n" + m["content"] + "<|im_end|>\n" for m in messages
            )
            + "<|im_start|>assistant\n"
        )
        result = self.model(
            prompt, max_tokens=min(128, max_tokens), temperature=0, stop=["<|im_end|>"]
        )
        self.last = result["choices"][0]["text"]
        return self.last


def run():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=ROOT / "models/qwen3b.gguf")
    p.add_argument("--mode", choices=METHODS[1:], default="llm_schema_fewshot")
    args = p.parse_args()
    api = Offline(args.model)
    db = LocalGraph()
    cases = json.loads((OUT / "extra_cases.json").read_text())
    assert not {q for q, _ in FEWSHOT_EXAMPLES}.intersection(c["question"] for c in cases)
    dest = OUT / f"fresh_{args.mode}.jsonl"
    records = read_jsonl(dest) if dest.exists() else []
    assert [x["question"] for x in records] == [c["question"] for c in cases[: len(records)]]
    for c in cases[len(records) :]:
        q = c["question"]
        api.last = ""
        before = api.calls
        if not q.strip() or len(q) > 200:
            result = dict(unsupported=True, reason="空白或长度超过200", seconds=0, executed=False)
        else:
            result = answer_question(q, args.mode, db, schema=db.schema(), api=api)
        rec = {
            k: result.get(k)
            for k in ("cypher", "unsupported", "answer", "error", "seconds", "executed", "reason")
        }
        rec.update(
            id=c["id"],
            category=c["category"],
            question=q,
            generated=before != api.calls,
            raw=api.last,
            correct=is_correct(c, result),
        )
        records.append(rec)
        with dest.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(c["id"], rec["correct"], rec["seconds"], flush=True)
    for r, c in zip(records, cases, strict=True):
        r["correct"] = is_correct(c, r)
    from kg_common import write_jsonl

    write_jsonl(dest, records)
    stats = dict(
        method=args.mode,
        model="Qwen2.5-3B-Instruct Q4_K_M",
        total=len(cases),
        generated=sum(r["generated"] for r in records),
        correct=sum(r["correct"] for r in records),
        median_generated_seconds=median(r["seconds"] for r in records if r["generated"]),
        by_category={
            k: [
                sum(r["correct"] for r in records if r["category"] == k),
                sum(r["category"] == k for r in records),
            ]
            for k in dict.fromkeys(r["category"] for r in records)
        },
    )
    write_json(OUT / f"fresh_{args.mode}.json", stats)
    print(stats)


if __name__ == "__main__":
    run()
