"""Step 2-3：实体/关系抽取效果评估（与 15 条人工参考标注对比）。

评测口径：
  - 实体级（同一对话内 (type, name) 去重后集合比较），micro P/R/F1，同时给出分类型指标；
  - 关系级（(head, relation, tail) 三元组集合比较），micro P/R/F1，同时给出分关系指标；
  - 预测结果先经过共享的实体规范化（NameNormalizer，与知识融合阶段一致）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kg_common import ROOT, NameNormalizer, log, read_jsonl, write_json


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "tp": tp, "fp": fp, "fn": fn}


def load_preds(path: Path, normalizer: NameNormalizer) -> dict[str, dict]:
    out = {}
    for row in read_jsonl(path):
        ents = set()
        for e in row.get("entities", []):
            name, typ = normalizer.normalize(e["name"], e["type"])
            if typ in {"Disease", "Symptom", "Drug", "Examination"} and name:
                ents.add((typ, name))
        rels = set()
        for r in row.get("relations", []):
            h, ht = normalizer.normalize(r["head"], r.get("head_type"))
            t, tt = normalizer.normalize(r["tail"], r.get("tail_type"))
            rel = r["relation"]
            if rel in {"HAS_SYMPTOM", "USES_DRUG", "RECOMMENDS_EXAM", "RELATED_DISEASE"} and h and t and h != t:
                rels.add((h, rel, t))
        out[row["qa_id"]] = {"entities": ents, "relations": rels}
    return out


def evaluate(gold: list[dict], preds: dict[str, dict], name: str) -> dict:
    ent_tp = ent_fp = ent_fn = 0
    rel_tp = rel_fp = rel_fn = 0
    type_stats = {t: [0, 0, 0] for t in ("Disease", "Symptom", "Drug", "Examination")}
    rel_stats = {r: [0, 0, 0] for r in ("HAS_SYMPTOM", "USES_DRUG", "RECOMMENDS_EXAM", "RELATED_DISEASE")}
    errors = []
    for g in gold:
        p = preds.get(g["qa_id"], {"entities": set(), "relations": set()})
        ge = {(e["type"], e["name"]) for e in g["entities"]}
        pe = p["entities"]
        tp, fp, fn = len(ge & pe), len(pe - ge), len(ge - pe)
        ent_tp += tp; ent_fp += fp; ent_fn += fn
        for typ in type_stats:
            gset = {x for x in ge if x[0] == typ}
            pset = {x for x in pe if x[0] == typ}
            type_stats[typ][0] += len(gset & pset)
            type_stats[typ][1] += len(pset - gset)
            type_stats[typ][2] += len(gset - pset)
        gr = {(x["head"], x["relation"], x["tail"]) for x in g["relations"]}
        pr = p["relations"]
        rtp, rfp, rfn = len(gr & pr), len(pr - gr), len(gr - pr)
        rel_tp += rtp; rel_fp += rfp; rel_fn += rfn
        for rel in rel_stats:
            gset = {x for x in gr if x[1] == rel}
            pset = {x for x in pr if x[1] == rel}
            rel_stats[rel][0] += len(gset & pset)
            rel_stats[rel][1] += len(pset - gset)
            rel_stats[rel][2] += len(gset - pset)
        if ge != pe or gr != pr:
            errors.append({
                "sample_id": g["sample_id"], "qa_id": g["qa_id"],
                "entity_missing": sorted([list(x) for x in ge - pe]),
                "entity_extra": sorted([list(x) for x in pe - ge]),
                "relation_missing": sorted([list(x) for x in gr - pr]),
                "relation_extra": sorted([list(x) for x in pr - gr]),
            })
    result = {
        "method": name,
        "dialogues": len(gold),
        "entity": prf(ent_tp, ent_fp, ent_fn),
        "relation": prf(rel_tp, rel_fp, rel_fn),
        "entity_by_type": {t: prf(*v) for t, v in type_stats.items()},
        "relation_by_type": {r: prf(*v) for r, v in rel_stats.items()},
        "errors": errors,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", default=str(ROOT / "data/annotations/gold_15.jsonl"))
    parser.add_argument("--preds", nargs="+", required=True,
                        help="name=path 形式，如 rule=data/processed/rule_sample.jsonl")
    parser.add_argument("--out", default=str(ROOT / "results/extraction_eval.json"))
    args = parser.parse_args()

    gold = read_jsonl(args.gold)
    normalizer = NameNormalizer()
    all_results = []
    for item in args.preds:
        name, path = item.split("=", 1)
        preds = load_preds(Path(path), normalizer)
        res = evaluate(gold, preds, name)
        all_results.append(res)
        write_json(ROOT / "results" / f"extraction_eval_{name}.json", res)
        log(f"[{name}] 实体 P={res['entity']['precision']:.3f} R={res['entity']['recall']:.3f} "
            f"F1={res['entity']['f1']:.3f} | 关系 P={res['relation']['precision']:.3f} "
            f"R={res['relation']['recall']:.3f} F1={res['relation']['f1']:.3f}")
    write_json(args.out, {"gold_size": len(gold), "methods": all_results})


if __name__ == "__main__":
    main()
