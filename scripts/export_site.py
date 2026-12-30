"""只导出展示需要的图结构、问答记录和指标。网页不打包原始对话、证据句、服务器地址或凭据。"""
import json
import re
from kg_common import ROOT, read_jsonl
from local_graph import records, OUT
from text2cypher import METHODS


def run():
    def data(path):
        return json.loads(path.read_text())

    nodes = records(OUT / "nodes.csv")
    edges = records(OUT / "edges.csv")
    assert len(set(n["name"] for n in nodes)) == len(nodes)

    def slim(r, archive=False):
        return dict(
            cy=r["cypher"],
            a=r["prediction" if archive else "answer"],
            ok=r["correct"],
            state="已拒答" if r["unsupported"] else "执行成功" if r["executed"] else "未执行成功",
        )

    old = {m: read_jsonl(OUT / f"strict_{m}.jsonl") for m in METHODS}
    test = read_jsonl(OUT / "V2_new.jsonl")
    payload = dict(
        nodes=[[n["name"], n["type"], int(n["mention_count"])] for n in nodes],
        edges=[[e["head"], e["tail"], e["relation"], int(e["support"]), e["qa_id"]] for e in edges],
        stats=data(OUT / "graph.json"),
        clean=data(OUT / "clean.json"),
        review=data(OUT / "review.json"),
        summary=data(OUT / "benchmark.json"),
        history=[],
        qa=[],
        extra=[],
    )
    for m in METHODS:
        stats = data(ROOT / f"results/text2cypher_summary_{m}.json")
        strict = data(OUT / "historical_strict.json")[m]
        payload["history"].append(
            dict(
                correct=strict["strict"],
                execution_rate=stats["execution_rate"],
                median_latency_s=stats["median_latency_s"],
            )
        )
    for i, r in enumerate(test):
        assert all(group[i]["question"] == r["question"] for group in old.values())
        payload["qa"].append(
            dict(
                id=r["id"],
                q=r["question"],
                cat=r["category"],
                current=slim(r),
                archive=[slim(old[m][i], True) for m in METHODS],
                gold=old["rule"][i]["gold_answer"],
            )
        )
    payload["extra"] = [
        dict(id=x["id"], q=x["question"][:38], cat=x["category"], ok=x["correct"])
        for x in read_jsonl(OUT / "extra_predictions.jsonl")
    ]
    if (
        all((OUT / f"fresh_{m}.json").exists() for m in METHODS[1:])
        and (OUT / "binding.json").exists()
    ):
        payload["experiments"] = [data(OUT / f"fresh_{m}.json") for m in METHODS[1:]]
        payload["binding"] = data(OUT / "binding.json")
        rows = read_jsonl(OUT / "binding.jsonl")
        for item, r in zip(payload["extra"], rows, strict=True):
            assert item["id"] == r["id"]
            item.update(
                cy=r["cypher"], before=r["before"], bound=r["correct"], changed=r["changed"]
            )
    js = "const DATA=" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n"
    assert not re.search(r"https?://|\b1[3-9]\d{9}\b|password|api_key", js, re.I)
    (ROOT / "docs/site/data.js").write_text(js, encoding="utf8")


if __name__ == "__main__":
    run()
