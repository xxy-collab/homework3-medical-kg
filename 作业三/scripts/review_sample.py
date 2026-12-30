"""重建已做过 AI 文本复核的 64 条样本并检查身份。本脚本不产生新标签。"""
import random
from collections import Counter
from local_graph import records, OUT, ROOT
from kg_common import write_json


def sample():
    rng = random.Random(20261231)
    samples = []
    for version, f in [("V1", ROOT / "data/processed/kg_edges.csv"), ("V2", OUT / "edges.csv")]:
        edges = records(f)
        for r in sorted(set(e["relation"] for e in edges)):
            for x in rng.sample([e for e in edges if e["relation"] == r], 8):
                samples.append(dict(version=version, **x))
    rng.shuffle(samples)
    return samples


if __name__ == "__main__":
    labels = records(ROOT / "data/annotations/ai_review_64.csv")
    checked = Counter()
    totals = Counter()
    assert len(labels) == 64
    for item, label in zip(sample(), labels):
        assert all(item[k] == label[k] for k in item), "图已变化，不得复用旧评语"
        checked[item["version"]] += int(label["supported"])
        totals[item["version"]] += 1
    write_json(
        OUT / "review.json",
        dict(supported=checked, total=totals, seed=20261231, reviewer="AI（仅作语句支持度检查）"),
    )
    print(checked)
