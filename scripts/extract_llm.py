"""Step 2-2B：基于大模型的实体/关系联合抽取。

输入：data/processed/sample_200.jsonl（与规则方法使用完全相同的 200 条对话）
输出：data/processed/llm_sample_200.jsonl（逐条追加，可断点续跑）

模型接口：OpenAI 兼容 Chat Completions（.env 中 LLM_BASE_URL / LLM_MODEL）。
  - 本地实验：llama-server + Qwen2.5-3B-Instruct（或 1.5B）
  - 课程推荐：DashScope 通义千问 Qwen Plus（只需改 .env）

后处理（Python 校验，不让模型直接写库）：
  - 类型/关系名白名单归一；
  - 关系的 head/tail 必须能在实体列表中找到且类型匹配；
  - 实体必须能在原文中找到（防止幻觉）；
  - evidence 尽量逐字命中原文，否则回溯到含首尾实体的句子；
  - 同一 (head, relation, tail) 去重。
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from kg_common import (ROOT, LLMClient, NameNormalizer, extract_json, log, norm_name,
                       norm_text, read_jsonl, split_sentences, write_json, write_jsonl)

_NORMALIZER: NameNormalizer | None = None


def get_normalizer() -> NameNormalizer:
    """词典规范化器：把大模型抽出的别名归并到 canonical，并用词典类型纠正模型标错的实体类型。"""
    global _NORMALIZER
    if _NORMALIZER is None:
        _NORMALIZER = NameNormalizer()
    return _NORMALIZER

SYSTEM_PROMPT = (
    "你是中文医学知识图谱抽取助手。只输出一个紧凑的单行JSON对象：不要Markdown、不要解释、不要换行缩进。\n"
    "实体类型：Disease(疾病)、Symptom(症状)、Drug(药品或药物类别)、Examination(检查项目)。\n"
    "关系类型（有向）："
    "HAS_SYMPTOM: Disease->Symptom；"
    "USES_DRUG: Disease->Drug；"
    "RECOMMENDS_EXAM: Disease->Examination；"
    "RELATED_DISEASE: Disease->Disease（A引起/并发/导致B则A指向B）。\n"
    "要求：1.只抽原文明确出现的实体，名称用2-8字规范简称，同一实体只列一次；"
    "2.关系的head/tail必须是entities里同名的实体且类型匹配；"
    "3.关系必须有明确语义线索，仅共现不建关系，否定表述(不能吃、不用查)不建关系；"
    "4.没有合适关系时relations为空数组；"
    "5.evidence逐字摘录原文支持句(不超过30字)；"
    "6.scope取general(普遍医学结论)或case_specific(针对该患者的建议)。\n"
    '输出格式：{"entities":[{"name":"","type":""}],"relations":[{"head":"","relation":"","tail":"","evidence":"","scope":""}]}'
)

FEW_SHOT_INPUT = (
    "患者：我爸爸高血压五年了，最近总是头晕，医生让吃氨氯地平，还查了肝功能。\n"
    "医生：高血压患者出现头晕要规律服用氨氯地平控制血压，并定期复查肝功能。"
)
FEW_SHOT_OUTPUT = (
    '{"entities":[{"name":"高血压","type":"Disease"},{"name":"头晕","type":"Symptom"},'
    '{"name":"氨氯地平","type":"Drug"},{"name":"肝功能","type":"Examination"}],'
    '"relations":[{"head":"高血压","relation":"HAS_SYMPTOM","tail":"头晕","evidence":"高血压患者出现头晕","scope":"general"},'
    '{"head":"高血压","relation":"USES_DRUG","tail":"氨氯地平","evidence":"规律服用氨氯地平控制血压","scope":"case_specific"},'
    '{"head":"高血压","relation":"RECOMMENDS_EXAM","tail":"肝功能","evidence":"定期复查肝功能","scope":"case_specific"}]}'
)

ENTITY_TYPES = {"Disease", "Symptom", "Drug", "Examination"}
RELATION_TYPES = {"HAS_SYMPTOM", "USES_DRUG", "RECOMMENDS_EXAM", "RELATED_DISEASE"}
RELATION_ALIASES = {
    "HAS_SYMPTOMS": "HAS_SYMPTOM", "HAS_SYMPTOM": "HAS_SYMPTOM", "SYMPTOM": "HAS_SYMPTOM",
    "USES_DRUGS": "USES_DRUG", "USES_DRUG": "USES_DRUG", "USE_DRUG": "USES_DRUG",
    "RECOMMENDS_EXAMS": "RECOMMENDS_EXAM", "RECOMMENDS_EXAM": "RECOMMENDS_EXAM",
    "NEEDS_EXAM": "RECOMMENDS_EXAM", "RECOMMEND_EXAM": "RECOMMENDS_EXAM",
    "RELATED_DISEASES": "RELATED_DISEASE", "RELATED_DISEASE": "RELATED_DISEASE",
    "COMPLICATION": "RELATED_DISEASE", "CAUSES": "RELATED_DISEASE",
}
TYPE_ALIASES = {
    "disease": "Disease", "疾病": "Disease", "病": "Disease",
    "symptom": "Symptom", "症状": "Symptom", "体征": "Symptom",
    "drug": "Drug", "medicine": "Drug", "药品": "Drug", "药物": "Drug", "药": "Drug",
    "examination": "Examination", "exam": "Examination", "检查": "Examination", "检查项目": "Examination",
}
ROLE_TYPES = {
    "HAS_SYMPTOM": ("Disease", "Symptom"),
    "USES_DRUG": ("Disease", "Drug"),
    "RECOMMENDS_EXAM": ("Disease", "Examination"),
    "RELATED_DISEASE": ("Disease", "Disease"),
}
STOP_NAMES = {"无", "没有", "未", "不详", "不清楚", "未知", "患者", "医生", "疾病", "症状", "药物", "检查", "治疗", "医院"}


def build_user_prompt(qa: dict) -> str:
    ask = qa["ask"][:180]
    answer = qa["answer"][:650]
    return (f"示例输入：{FEW_SHOT_INPUT}\n示例输出：{FEW_SHOT_OUTPUT}\n"
            f"请抽取：\n患者：{ask}\n医生：{answer}\n输出：")


def _salvage(text: str) -> dict:
    """截断/非法 JSON 的兜底：用正则捞取完整对象。"""
    entities, relations = [], []
    for m in re.finditer(r'\{\s*"name"\s*:\s*"([^"]{1,20})"\s*,\s*"type"\s*:\s*"([^"]{1,20})"\s*\}', text):
        entities.append({"name": m.group(1), "type": m.group(2)})
    rel_pat = re.compile(
        r'\{\s*"head"\s*:\s*"([^"]{1,20})"\s*,\s*"relation"\s*:\s*"([^"]{1,30})"\s*,\s*"tail"\s*:\s*"([^"]{1,20})"'
        r'(?:\s*,\s*"evidence"\s*:\s*"([^"]{0,80})")?(?:\s*,\s*"scope"\s*:\s*"([^"]{0,30})")?\s*\}'
    )
    for m in rel_pat.finditer(text):
        relations.append({"head": m.group(1), "relation": m.group(2), "tail": m.group(3),
                          "evidence": m.group(4) or "", "scope": m.group(5) or "general"})
    return {"entities": entities, "relations": relations}


def validate_extraction(raw_text: str, qa: dict) -> tuple[list[dict], list[dict], bool]:
    """校验并规范化模型输出，返回 (entities, relations, parse_ok)。"""
    try:
        data = extract_json(raw_text)
        parse_ok = True
    except Exception:
        data = _salvage(raw_text)
        parse_ok = False
    if isinstance(data, list):
        data = {"entities": data, "relations": []}
    if not isinstance(data, dict):
        return [], [], False

    dialogue = f"{qa['ask']}。{qa['answer']}"
    compact_dialogue = dialogue.replace(" ", "")
    normalizer = get_normalizer()
    entities: dict[tuple[str, str], dict] = {}
    for item in data.get("entities") or []:
        if not isinstance(item, dict):
            continue
        typ = TYPE_ALIASES.get(str(item.get("type", "")).strip().lower(), str(item.get("type", "")).strip())
        if typ not in ENTITY_TYPES:
            continue
        surface = norm_name(item.get("name", ""))
        if not (1 <= len(surface) <= 16) or surface in STOP_NAMES:
            continue
        if surface not in compact_dialogue:   # 防幻觉：必须是原文出现过的字符串
            continue
        # 词典校准：同义写法归并到 canonical；若词典明确属于另一类型，以词典类型为准
        name, lex_type = normalizer.normalize(surface, typ)
        if lex_type not in ENTITY_TYPES:
            continue
        typ = lex_type
        entities[(typ, name)] = {"name": name, "type": typ, "surface": surface}

    name_to_types: dict[str, set[str]] = {}
    for typ, name in entities:
        name_to_types.setdefault(name, set()).add(typ)

    relations: dict[tuple[str, str, str], dict] = {}
    for item in data.get("relations") or []:
        if not isinstance(item, dict):
            continue
        rel = str(item.get("relation", "")).strip().upper()
        rel = RELATION_ALIASES.get(rel, rel)
        if rel not in RELATION_TYPES:
            continue
        raw_head = norm_name(item.get("head", ""))
        raw_tail = norm_name(item.get("tail", ""))
        if not raw_head or not raw_tail or raw_head in STOP_NAMES or raw_tail in STOP_NAMES:
            continue
        head_type, tail_type = ROLE_TYPES[rel]
        # 词典约束：端点归并到 canonical；若词典类型与关系定义域/值域冲突，整条关系丢弃（记入 stats 由调用方统计）
        head, head_lex = normalizer.normalize(raw_head, head_type)
        tail, tail_lex = normalizer.normalize(raw_tail, tail_type)
        if head_lex != head_type or tail_lex != tail_type:
            continue
        if not head or not tail or head == tail:
            continue
        # 关系端点必须在实体列表中；若模型漏列但原文出现（canonical 或原写法），按关系约束补全
        if head_type not in name_to_types.get(head, set()):
            if (head in compact_dialogue or raw_head in compact_dialogue) and len(head) <= 16:
                entities[(head_type, head)] = {"name": head, "type": head_type, "surface": raw_head}
                name_to_types.setdefault(head, set()).add(head_type)
            else:
                continue
        if tail_type not in name_to_types.get(tail, set()):
            if (tail in compact_dialogue or raw_tail in compact_dialogue) and len(tail) <= 16:
                entities[(tail_type, tail)] = {"name": tail, "type": tail_type, "surface": raw_tail}
                name_to_types.setdefault(tail, set()).add(tail_type)
            else:
                continue

        evidence = norm_text(item.get("evidence", ""))
        verbatim = bool(evidence) and evidence.replace(" ", "") in compact_dialogue
        if not verbatim:
            # 回溯：找同时包含 head 与 tail 的句子
            fallback = ""
            for sent in split_sentences(qa["answer"]) + split_sentences(qa["ask"]):
                if head in sent and tail in sent:
                    fallback = sent
                    break
            evidence = (fallback or evidence)[:160]
        scope_raw = str(item.get("scope", "")).strip().lower()
        scope = "case_specific" if ("case" in scope_raw or "specific" in scope_raw or "具体" in scope_raw) else "general"
        key = (head, rel, tail)
        if key not in relations:
            relations[key] = {
                "head": head, "head_type": head_type, "relation": rel, "tail": tail, "tail_type": tail_type,
                "qa_id": qa["qa_id"], "evidence": evidence[:160], "scope": scope,
                "evidence_verbatim": verbatim,
            }
    return (sorted(entities.values(), key=lambda e: (e["type"], e["name"])),
            list(relations.values()), parse_ok)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(ROOT / "data/processed/sample_200.jsonl"))
    parser.add_argument("--output", default=str(ROOT / "data/processed/llm_sample_100.jsonl"))
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 条（0=全部）")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=520)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--model-url", default="")
    parser.add_argument("--model", default="")
    args = parser.parse_args()

    out_path = Path(args.output)
    if args.overwrite and out_path.exists():
        out_path.unlink()
    done = {r["qa_id"] for r in read_jsonl(out_path)}
    dialogues = read_jsonl(args.input)
    todo = [qa for qa in dialogues if qa["qa_id"] not in done][args.start:]
    if args.limit:
        todo = todo[:args.limit]

    api = LLMClient(base_url=args.model_url or None, model=args.model or None)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok_count = 0
    t_all = time.time()
    with out_path.open("a", encoding="utf-8") as f:
        for i, qa in enumerate(todo, start=1):
            t0 = time.time()
            record = {"qa_id": qa["qa_id"], "sample_id": qa.get("sample_id"), "parse_ok": False,
                      "entities": [], "relations": [], "error": ""}
            try:
                raw = api.chat(
                    [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": build_user_prompt(qa)}],
                    max_tokens=args.max_tokens, response_format={"type": "json_object"},
                )
                ents, rels, parse_ok = validate_extraction(raw, qa)
                record.update(entities=ents, relations=rels, parse_ok=parse_ok,
                              raw_chars=len(raw), raw_head=raw[:160])
                ok_count += int(parse_ok)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            record["seconds"] = round(time.time() - t0, 2)
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == 1:
                log(f"[{i}/{len(todo)}] {qa.get('sample_id')} entities={len(record['entities'])} "
                    f"relations={len(record['relations'])} {record['seconds']}s "
                    f"(累计 {round(time.time() - t_all, 1)}s)")
    log(f"LLM 抽取完成：本次处理 {len(todo)} 条，JSON 合法 {ok_count} 条，总耗时 {round(time.time() - t_all, 1)}s")
    log(f"模型统计: {api.stats}")


if __name__ == "__main__":
    main()
