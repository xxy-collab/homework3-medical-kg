"""补查每题路径。只对两版规则的固定语法做指纹比较，不能判任意 Cypher 等价。"""
import re
import json
from kg_common import ROOT, read_jsonl, write_json
from local_graph import OUT


def shape(cy):
    if not cy:
        return None
    body, ret = re.split(r"\bRETURN\b", cy, maxsplit=1)
    rels = re.findall(r"(<-|-)[\[]:([A-Z_]+)\](->|-)", body)
    props = sorted(re.findall(r':(\w+)\s*\{name:\s*["\x27]([^"\x27]+)', body))
    return [rels, props, "count(" in ret.lower()]


def run():
    cases = json.loads((ROOT / "data/testset/text2cypher_testset.json").read_text())["cases"]
    out = {}
    for ver in ["V1", "V2"]:
        for m in ["rule", "new"]:
            rows = read_jsonl(OUT / f"{ver}_{m}.jsonl")
            check = [(c, r) for c, r in zip(cases, rows, strict=True) if c["gold_cypher"]]
            mismatches = [
                r["id"] for c, r in check if shape(c["gold_cypher"]) != shape(r["cypher"])
            ]
            lucky = [r["id"] for c, r in check if r["correct"] and r["id"] in mismatches]
            out[ver + "_" + m] = dict(
                total=len(check),
                matched=len(check) - len(mismatches),
                mismatch=mismatches,
                same_answer_different_path=lucky,
                nonempty_lists=sum(
                    isinstance(r["gold_answer"], list) and bool(r["gold_answer"]) for _, r in check
                ),
            )
    write_json(OUT / "paths.json", out)
    print(out)


if __name__ == "__main__":
    run()
