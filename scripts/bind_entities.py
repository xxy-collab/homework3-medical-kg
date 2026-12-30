"""在固定 few-shot 输出上只替换有明确字典命中的 name 字面量，重新执行并逐题比较。"""
import json
import re
from kg_common import cypher_str, norm_name, read_jsonl, write_json, write_jsonl
from local_graph import LocalGraph, OUT
from text2cypher import GraphVocab
from benchmark import run_one, metrics

NAME = re.compile(
    r"""(:\s*(Disease|Symptom|Examination|Drug)\s*\{\s*name\s*:\s*)(['"])([^'"{}]+)\3"""
)


def bind(cypher, vocab):
    def resolve(m):
        value = norm_name(m[4])
        target = vocab.term_map.get(value)
        if target and target[0] == m[2] and target[1] != m[4]:
            return m[1] + cypher_str(target[1])
        return m[0]

    return NAME.sub(resolve, cypher) if cypher else None


def run():
    cases = json.loads((OUT / "extra_cases.json").read_text())
    original = read_jsonl(OUT / "fresh_llm_schema_fewshot.jsonl")
    assert len(original) == len(cases)
    db = LocalGraph()
    vocab = GraphVocab(db)
    result = []
    for c, a in zip(cases, original):
        assert c["id"] == a["id"] and c["question"] == a["question"]
        new = bind(a["cypher"], vocab)
        row = run_one(db, c, vocab, dict(a, cypher=new))
        row.update(before=a["cypher"], changed=new != a["cypher"], before_correct=a["correct"])
        result.append(row)
    write_jsonl(OUT / "binding.jsonl", result)
    stats = metrics(result)
    stats["fixed"] = [r["id"] for r in result if r["correct"] and not r["before_correct"]]
    stats["regressed"] = [r["id"] for r in result if not r["correct"] and r["before_correct"]]
    write_json(OUT / "binding.json", stats)
    print(stats)


if __name__ == "__main__":
    run()
