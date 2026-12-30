"""Step 2-2A：基于词典与句式规则的实体/关系抽取（不调用大模型）。

- 实体：最长匹配优先的词典匹配（NFKC 归一 + 别名归并）；
- 关系：只在医生回答的句子内，依据共现 + 线索词 + 否定词窗口抽取；
- 每条关系保留 qa_id 与原文证据句，供溯源与质量评估。

用法：
  python scripts/extract_rule.py --input data/processed/sample_200.jsonl --output data/processed/rule_sample.jsonl
  python scripts/extract_rule.py --input data/processed/dialogues.jsonl --output data/processed/rule_all.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from kg_common import (ROOT, load_lexicon, log, norm_name, norm_text, read_jsonl,
                       split_sentences, write_json, write_jsonl)

TYPE_PRIORITY = {"Symptom": 0, "Disease": 1, "Drug": 2, "Examination": 3}
RELATION_CUES = {
    "HAS_SYMPTOM": ["症状", "表现", "出现", "伴有", "伴随", "导致", "引起", "会有", "可伴有", "常有",
                    "多见", "感觉", "感到", "主诉", "不适", "发生"],
    "USES_DRUG": ["服用", "口服", "吃药", "用药", "药物", "治疗", "可用", "可以用", "建议用", "首选",
                  "注射", "输液", "打针", "吃", "应用", "加用"],
    "RECOMMENDS_EXAM": ["检查", "化验", "检测", "复查", "筛查", "查", "测定", "监测", "做"],
    "RELATED_DISEASE": ["并发", "导致", "引起", "发展为", "演变为", "继发", "合并", "相关", "诱发", "伴发"],
}
NEG_BEFORE = ["不能", "不要", "不可以", "禁用", "忌用", "避免", "少吃", "别吃", "不宜", "慎用",
              "没有", "不会", "不是", "无需", "不用", "不需要", "没必要", "无", "未", "不", "没"]
NEG_MAX = 6
CASE_SPECIFIC_CUES = ["建议", "最好", "需要", "应该", "可以", "可考虑", "注意", "平时", "定期"]


class LexiconMatcher:
    def __init__(self, lexicon: dict | None = None):
        lexicon = lexicon or load_lexicon()
        self.term_map: dict[str, tuple[str, str]] = {}
        for typ in sorted(lexicon["types"], key=lambda t: TYPE_PRIORITY.get(t, 9)):
            for canonical, aliases in lexicon["types"][typ].items():
                for surface in [canonical] + list(aliases):
                    s = norm_name(surface)
                    if s and s not in self.term_map:
                        self.term_map[s] = (typ, canonical)
        self.max_len = max(len(s) for s in self.term_map)

    def find(self, text: str) -> list[dict]:
        text = norm_text(text)
        out: list[dict] = []
        i = 0
        n = len(text)
        while i < n:
            found = None
            for length in range(min(self.max_len, n - i), 0, -1):
                surface = text[i:i + length]
                if surface in self.term_map:
                    found = (i, i + length, surface)
                    break
            if found:
                start, end, surface = found
                typ, canonical = self.term_map[surface]
                out.append({"start": start, "end": end, "surface": surface,
                            "type": typ, "name": canonical})
                i = end
            else:
                i += 1
        return out


def _negated(text: str, start: int, window: int = NEG_MAX) -> bool:
    left = text[max(0, start - window):start]
    return any(neg in left for neg in NEG_BEFORE)


def _scope(sentence: str) -> str:
    return "case_specific" if any(cue in sentence for cue in CASE_SPECIFIC_CUES) else "general"


def _evidence(sentence: str, limit: int = 160) -> str:
    sentence = sentence.strip()
    return sentence if len(sentence) <= limit else sentence[:limit]


INTERROGATIVE_MARKERS = ("？", "?", "吗", "呢", "能否", "能不能", "可不可以", "是不是", "如何", "怎么", "怎样", "什么", "哪些", "多少", "几个")


def _relation_sentences(qa: dict) -> list[str]:
    """关系证据句：医生回答全部句子 + 患者提问中的非疑问陈述句（自述症状/病史）。"""
    sents = list(split_sentences(qa["answer"]))
    for sent in split_sentences(qa["ask"]):
        if not any(mark in sent for mark in INTERROGATIVE_MARKERS):
            sents.append(sent)
    return sents


def extract_relations(qa_id: str, sentences: list[str], matcher: LexiconMatcher) -> tuple[list[tuple], list[dict]]:
    """从句子里抽取四类关系，返回 (relation_keys, relation_dicts)。"""
    relations: list[dict] = []
    seen: set[tuple] = set()

    def add(head: str, ht: str, rel: str, tail: str, tt: str, sentence: str) -> None:
        if head == tail:
            return
        key = (head, rel, tail)
        if key in seen:
            return
        seen.add(key)
        relations.append({
            "head": head, "head_type": ht, "relation": rel, "tail": tail, "tail_type": tt,
            "qa_id": qa_id, "evidence": _evidence(sentence), "scope": _scope(sentence),
        })

    for sentence in sentences:
        matches = matcher.find(sentence)
        if not matches:
            continue
        diseases = [m for m in matches if m["type"] == "Disease"]
        symptoms = [m for m in matches if m["type"] == "Symptom"]
        drugs = [m for m in matches if m["type"] == "Drug"]
        exams = [m for m in matches if m["type"] == "Examination"]

        # 1) 疾病 -> 症状
        if diseases and symptoms and any(cue in sentence for cue in RELATION_CUES["HAS_SYMPTOM"]):
            for d in diseases:
                for s in symptoms:
                    if not _negated(sentence, s["start"]):
                        add(d["name"], "Disease", "HAS_SYMPTOM", s["name"], "Symptom", sentence)

        # 2) 疾病 -> 药物
        if diseases and drugs and any(cue in sentence for cue in RELATION_CUES["USES_DRUG"]):
            for d in diseases:
                for m in drugs:
                    if not _negated(sentence, m["start"]):
                        add(d["name"], "Disease", "USES_DRUG", m["name"], "Drug", sentence)

        # 3) 疾病 -> 检查
        if diseases and exams and any(cue in sentence for cue in RELATION_CUES["RECOMMENDS_EXAM"]):
            for d in diseases:
                for e in exams:
                    if not _negated(sentence, e["start"]):
                        add(d["name"], "Disease", "RECOMMENDS_EXAM", e["name"], "Examination", sentence)

        # 4) 疾病 -> 疾病（并发症/相关疾病）
        if len(diseases) >= 2:
            trigger = None
            for i, cur in enumerate(diseases):
                if i == 0:
                    continue
                prev = diseases[i - 1]
                between = sentence[prev["end"]:cur["start"]]
                if any(cue in between for cue in RELATION_CUES["RELATED_DISEASE"]):
                    if "由" in between and any(cue in sentence[cur["end"]:] for cue in ("引起", "导致", "所致")):
                        add(cur["name"], "Disease", "RELATED_DISEASE", prev["name"], "Disease", sentence)
                        trigger = cur
                    else:
                        add(prev["name"], "Disease", "RELATED_DISEASE", cur["name"], "Disease", sentence)
                        trigger = prev
                elif trigger is not None and between.strip("、和及或以及与,， ") == "":
                    add(trigger["name"], "Disease", "RELATED_DISEASE", cur["name"], "Disease", sentence)
                else:
                    trigger = None
    return list(seen), relations


def extract_dialogue(qa: dict, matcher: LexiconMatcher) -> dict:
    text = f"{qa['ask']}。{qa['answer']}"
    entities: dict[tuple[str, str], dict] = {}
    for m in matcher.find(text):
        key = (m["type"], m["name"])
        if key not in entities:
            entities[key] = {"name": m["name"], "type": m["type"], "mentions": 0}
        entities[key]["mentions"] += 1
    _, relations = extract_relations(qa["qa_id"], _relation_sentences(qa), matcher)
    return {
        "qa_id": qa["qa_id"],
        "entities": sorted(entities.values(), key=lambda e: (e["type"], e["name"])),
        "relations": relations,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(ROOT / "data/processed/sample_200.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "data/processed/rule_sample.jsonl"))
    args = parser.parse_args()

    matcher = LexiconMatcher()
    dialogues = read_jsonl(args.input)
    outputs = [extract_dialogue(qa, matcher) for qa in dialogues]
    write_jsonl(args.output, outputs)

    n_ent = sum(len(r["entities"]) for r in outputs)
    n_rel = sum(len(r["relations"]) for r in outputs)
    by_type: dict[str, int] = {}
    by_rel: dict[str, int] = {}
    for r in outputs:
        for e in r["entities"]:
            by_type[e["type"]] = by_type.get(e["type"], 0) + 1
        for rel in r["relations"]:
            by_rel[rel["relation"]] = by_rel.get(rel["relation"], 0) + 1
    log(f"规则抽取完成：{len(dialogues)} 条对话 → 实体 {n_ent}（去重后），关系 {n_rel}（去重后）")
    log(f"  实体分布: {by_type}")
    log(f"  关系分布: {by_rel}")
    if args.output.endswith("rule_sample.jsonl"):
        write_json(ROOT / "results" / "rule_extraction_stats.json", {
            "dialogues": len(dialogues), "entities": n_ent, "relations": n_rel,
            "entity_by_type": by_type, "relation_by_type": by_rel,
        })


if __name__ == "__main__":
    main()
