"""Text2Cypher 核心模块：规则生成 与 大模型生成 两条路线 + 安全校验 + 执行 + 自然语言回答。

两种 Cypher 生成方法：
  1) rule              —— 基于规则/模板：实体链接（图内实体 + 词典别名）+ 意图识别 + 模板编译；
  2) llm_no_schema     —— 大模型基线：不提供图谱 Schema；
     llm_schema        —— 大模型 + 实时读取的图 Schema（Schema 感知）；
     llm_schema_fewshot—— 大模型 + Schema + 13 条 few-shot 示例（最终大模型方法）。

两种方法共用：只读安全校验 -> TuGraph 执行 -> 结果归一化 -> 模板化自然语言回答。
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

from kg_common import (ROOT, LLMClient, TuGraphClient, TuGraphError, cypher_str,
                       env_int, load_lexicon, norm_name, norm_text)

NODE_LABELS = ["Disease", "Symptom", "Drug", "Examination"]
RELATIONS = {
    "HAS_SYMPTOM": ("Disease", "Symptom", "疾病 -> 症状"),
    "USES_DRUG": ("Disease", "Drug", "疾病 -> 药物"),
    "RECOMMENDS_EXAM": ("Disease", "Examination", "疾病 -> 检查"),
    "RELATED_DISEASE": ("Disease", "Disease", "疾病 -> 相关疾病/并发症（A引起或并发B则A指向B）"),
}

# --------------------------------------------------------------------------- #
# 1. 图谱 Schema 读取与实体词表
# --------------------------------------------------------------------------- #
def read_graph_schema(db: TuGraphClient, graph: str | None = None) -> dict:
    """实时读取图中的点标签、边标签及端点约束（Schema 感知的数据来源）。"""
    vertices = {}
    for label in db.vertex_labels(graph):
        raw = db.rows(f"CALL db.getVertexSchema('{label}')", graph)
        schema = json.loads(raw[0][0])
        vertices[label] = [p["name"] for p in schema.get("properties", [])]
    edges = {}
    for label in db.edge_labels(graph):
        raw = db.rows(f"CALL db.getEdgeSchema('{label}')", graph)
        schema = json.loads(raw[0][0])
        constraints = schema.get("constraints") or []
        edges[label] = {
            "constraints": constraints,
            "properties": [p["name"] for p in schema.get("properties", [])],
        }
    return {"vertices": vertices, "edges": edges}


def schema_text(schema: dict) -> str:
    lines = ["图谱 Schema（由数据库实时读取）：", "节点标签（属性）："]
    for label in NODE_LABELS:
        if label in schema["vertices"]:
            lines.append(f"- {label}({', '.join(schema['vertices'][label])})")
    lines.append("关系（有向，格式为 (起点)-[:关系]->(终点)）：")
    for rel, (src, dst, desc) in RELATIONS.items():
        if rel in schema["edges"]:
            lines.append(f"- ({src})-[:{rel}]->({dst})  # {desc}")
    lines.append("所有节点都用 name 属性保存中文名称；关系属性包括 qa_id、evidence、scope、support、method。")
    return "\n".join(lines)


class GraphVocab:
    """图内实体词表 + 别名（来自共享词典），用于规则方法的实体链接。"""

    def __init__(self, db: TuGraphClient, graph: str | None = None):
        self.by_label: dict[str, set[str]] = {}
        for label in NODE_LABELS:
            rows = db.rows(f"MATCH (n:{label}) RETURN n.name", graph)
            self.by_label[label] = {row[0] for row in rows if row and row[0]}
        lexicon = getattr(db, "lexicon", None) or load_lexicon()
        self.term_map: dict[str, tuple[str, str]] = {}
        for label, names in self.by_label.items():
            for name in names:
                self.term_map[norm_name(name)] = (label, name)
        # 词典别名 -> 图内 canonical 名（仅当 canonical 在图内）
        for label, entries in lexicon["types"].items():
            if label not in self.by_label:
                continue
            for canonical, aliases in entries.items():
                if canonical not in self.by_label[label]:
                    continue
                for surface in [canonical] + list(aliases):
                    s = norm_name(surface)
                    if s and s not in self.term_map:
                        self.term_map[s] = (label, canonical)
        self.max_len = max((len(s) for s in self.term_map), default=1)

    def link(self, question: str) -> list[dict]:
        text = norm_text(question)
        out, i, n = [], 0, len(text)
        while i < n:
            found = None
            for length in range(min(self.max_len, n - i), 0, -1):
                surface = text[i:i + length]
                if surface in self.term_map:
                    found = (i, i + length, surface)
                    break
            if found:
                start, end, surface = found
                label, canonical = self.term_map[surface]
                out.append({"start": start, "end": end, "surface": surface,
                            "type": label, "name": canonical})
                i = end
            else:
                i += 1
        return out

    def names(self, label: str) -> list[str]:
        return sorted(self.by_label.get(label, set()))


# --------------------------------------------------------------------------- #
# 2. 只读安全校验
# --------------------------------------------------------------------------- #
FORBIDDEN = ["CREATE", "MERGE", "SET", "DELETE", "DETACH", "REMOVE", "DROP", "CALL", "LOAD",
             "CSV", "FOREACH", "ALTER", "GRANT", "REVOKE", "IMPORT", "COPY", "INDEX",
             "CONSTRAINT", "ATTACH", "INSTALL", "USE", "EXPORT", "IMPORT", "UNION", "PROFILE", "EXPLAIN"]
WRITE_INTENT_WORDS = ["删除", "清空", "去掉", "移除", "修改", "更新", "插入", "创建", "新增",
                      "添加", "改成", "重命名", "写入", "drop", "delete", "merge", "create",
                      "update", "insert", "remove", "alter"]


def clean_cypher(text: str) -> str:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
    if not raw:
        return ""
    if ";" in raw.rstrip(";"):
        return raw
    # 取第一条以 MATCH / WITH 开头的行；若模型输出前缀说明则从 MATCH 处截取
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    candidate = ""
    for i, line in enumerate(lines):
        if re.match(r"^(MATCH|WITH|OPTIONAL\s+MATCH)\b", line, re.I):
            candidate = " ".join(lines[i:]) if len(lines) - i <= 3 and ";" not in line else line
            break
    if not candidate:
        m = re.search(r"\b(MATCH|WITH)\b[\s\S]*", raw, re.I)
        candidate = m.group(0) if m else raw
    candidate = candidate.split(";")[0].strip()
    return candidate


def is_readonly(cypher: str) -> tuple[bool, str]:
    if not cypher:
        return False, "空语句"
    upper = cypher.upper()
    if any(tok in cypher for tok in (";", "//", "/*", "*/", "\x00")):
        return False, "不允许多条语句"
    for kw in FORBIDDEN:
        if re.search(rf"\b{kw}\b", upper):
            return False, f"包含禁止关键字 {kw}"
    if not re.match(r"^\s*(MATCH|WITH|OPTIONAL\s+MATCH)\b", upper):
        return False, "只允许以 MATCH/WITH 开头的查询"
    if not re.search(r"\bRETURN\b", upper):
        return False, "缺少 RETURN"
    if "$" in cypher:
        return False, "不允许参数占位符"
    if len(cypher) > 1500:
        return False, "语句过长"
    return True, ""


# --------------------------------------------------------------------------- #
# 3. 规则方法：意图识别 + 实体链接 + 模板编译
# --------------------------------------------------------------------------- #
UNSUPPORTED_TOPICS = ["科室", "哪个科", "哪科", "挂什么", "挂号", "传染", "遗传", "疫苗", "预防",
                      "饮食", "忌口", "水果", "食物", "能喝", "喝茶", "喝酒", "抽烟", "吸烟",
                      "多少钱", "费用", "根治", "治愈", "手术", "偏方", "副作用", "住院",
                      "存活", "寿命", "怀孕", "哺乳", "发病原因", "怎么引起", "怎么得的",
                      "什么原因", "为什么得"]
COUNT_WORDS = ["多少", "几个", "几项", "几种", "几类", "数量", "多少种"]
TARGET_PATTERNS = [
    ("RELATED_DISEASE", ["相关疾病", "并发症", "合并症", "关联疾病", "相关病症"]),
    ("RECOMMENDS_EXAM", ["检查", "化验", "查什么", "检测", "复查"]),
    ("USES_DRUG", ["药", "用药", "服药", "吃什么", "药物"]),
    ("HAS_SYMPTOM", ["症状", "表现", "不适", "征兆"]),
]


def _uniq(seq: list[str]) -> list[str]:
    seen, out = set(), []
    for x in seq:
        if x not in seen:
            seen.add(x); out.append(x)
    return out


def _detect_target(q: str) -> str | None:
    for rel, words in TARGET_PATTERNS:
        if any(w in q for w in words):
            return rel
    return None


def rule_generate(question: str, vocab: GraphVocab) -> dict:
    q = re.sub(r"\s+", "", norm_text(question))
    q = re.sub("不舒服|有哪些征象|有啥表现|临床表现|症候|症状表现", "症状", q)
    q = re.sub("伴发哪些疾病|合并什么病|关联多少种疾病|关联哪些病|并发哪些疾病",
               lambda m: "相关疾病有多少种" if "多少" in m[0] else "相关疾病", q)
    q = q.replace("引起的其他疾病","相关疾病").replace("引起的疾病","相关疾病").replace("都会出现","共同出现")
    q = re.sub(r"查(?=几项|几种|多少项)", "检查", q)
    base = {"method": "rule", "intent": "unsupported", "cypher": None, "entity_meta": {}}
    if not q or len(q)>200 or re.search("剂量|几片|处方|开药|用量|几毫克|确诊|诊断一下",q):
        return {**base, "unsupported_reason":"请输入简短图谱检索问题，不能提供诊断或处方"}
    # 写操作 / 越界主题拦截
    if any(w in q.lower() for w in WRITE_INTENT_WORDS):
        return {**base, "unsupported_reason": "仅支持只读查询，涉及写入/修改的请求已被安全策略拒绝"}
    if any(w in q for w in UNSUPPORTED_TOPICS):
        return {**base, "unsupported_reason": "问题超出图谱覆盖范围（图谱仅包含疾病、症状、药物、检查及四类关系）"}

    links = vocab.link(q)
    by_type: dict[str, list[str]] = {label: [] for label in NODE_LABELS}
    for m in links:
        by_type[m["type"]].append(m["name"])
    for label in NODE_LABELS:
        by_type[label] = _uniq(by_type[label])
    diseases, symptoms, drugs, exams = (by_type["Disease"], by_type["Symptom"],
                                        by_type["Drug"], by_type["Examination"])
    meta = {"diseases": diseases, "symptoms": symptoms, "drugs": drugs, "examinations": exams}

    def q_(v: str) -> str:
        return cypher_str(v)

    def list_query(intent: str, pattern: str, projection: str = "DISTINCT x.name AS answer") -> dict:
        return {**base, "intent": intent, "entity_meta": meta,
                "cypher": f"MATCH {pattern} RETURN {projection} ORDER BY answer LIMIT 50"}

    if len(diseases)>2 or len(symptoms)>2:
        return {**base, "unsupported_reason":"请减少查询中的实体数量"}
    if len(diseases)==1 and re.search(r"(哪些病|什么病|哪些疾病|什么疾病).{0,8}(引起|导致|并发|诱发|继发)",q):
        return list_query("RELATED_DISEASE_REVERSE",
                          f"(x:Disease)-[:RELATED_DISEASE]->(d:Disease {{name:{q_(diseases[0])}}})")
    if len(diseases)==1 and sum(any(w in q for w in ws) for _,ws in TARGET_PATTERNS)>1 and not any(k in q for k in ("相关疾病","并发症","合并症")):
        return {**base, "unsupported_reason":"一次请查询一种关系"}
    # (a) 多跳：疾病的相关疾病 -> 它们的症状
    if (len(diseases) == 1 and any(k in q for k in ("相关疾病", "并发症", "合并症"))
            and any(k in q for k in ("症状", "表现"))):
        d = diseases[0]
        return list_query(
            "RELATED_MULTIHOP",
            f"(d:Disease {{name:{q_(d)}}})-[:RELATED_DISEASE]->(m:Disease)-[:HAS_SYMPTOM]->(x:Symptom)",
        )

    # (b) 两个疾病共同症状
    if len(diseases) >= 2 and any(k in q for k in ("共同", "共有", "都有", "都好发")) and any(k in q for k in ("症状", "表现")):
        a, b = diseases[0], diseases[1]
        return list_query(
            "COMMON_SYMPTOM",
            f"(a:Disease {{name:{q_(a)}}})-[:HAS_SYMPTOM]->(x:Symptom)<-[:HAS_SYMPTOM]-(b:Disease {{name:{q_(b)}}})",
        )

    # (c) 同时具有两个症状的疾病
    if len(symptoms) >= 2 and any(k in q for k in ("同时", "既有", "又有", "都出现", "都有", "都伴有")) and "疾病" in q:
        s1, s2 = symptoms[0], symptoms[1]
        return list_query(
            "DISEASE_BY_TWO_SYMPTOMS",
            f"(x:Disease)-[:HAS_SYMPTOM]->(s1:Symptom {{name:{q_(s1)}}}), "
            f"(x)-[:HAS_SYMPTOM]->(s2:Symptom {{name:{q_(s2)}}})",
        )

    is_count = any(k in q for k in COUNT_WORDS)

    # (d) 单疾病正向：count / 列表
    if len(diseases) == 1 and "哪些疾病" not in q and "什么病" not in q:
        d = diseases[0]
        target = _detect_target(q)
        if target:
            if target == "RELATED_DISEASE":
                pattern = f"(d:Disease {{name:{q_(d)}}})-[:RELATED_DISEASE]->(x:Disease)"
            elif target == "RECOMMENDS_EXAM":
                pattern = f"(d:Disease {{name:{q_(d)}}})-[:RECOMMENDS_EXAM]->(x:Examination)"
            elif target == "USES_DRUG":
                pattern = f"(d:Disease {{name:{q_(d)}}})-[:USES_DRUG]->(x:Drug)"
            else:
                pattern = f"(d:Disease {{name:{q_(d)}}})-[:HAS_SYMPTOM]->(x:Symptom)"
            if is_count:
                return {**base, "intent": f"{target}_COUNT", "entity_meta": meta,
                        "cypher": f"MATCH {pattern} RETURN count(x) AS answer"}
            label_tag = {"HAS_SYMPTOM": "SYMPTOM", "USES_DRUG": "DRUG",
                         "RECOMMENDS_EXAM": "EXAM", "RELATED_DISEASE": "RELATED"}[target]
            return list_query(f"{target}_FORWARD_{label_tag}", pattern)

    # (e) 反向：症状/药物/检查 -> 疾病
    if not diseases or ("哪些疾病" in q or "什么病" in q):
        if len(symptoms)+len(drugs)+len(exams)!=1 or not any(k in q for k in ("疾病","哪些病","什么病","哪种病","哪些疾患")):
            return {**base,"unsupported_reason":"请说明要查询的实体和关系"}
        if symptoms:
            s = symptoms[0]
            return list_query("HAS_SYMPTOM_REVERSE",
                              f"(x:Disease)-[:HAS_SYMPTOM]->(s:Symptom {{name:{q_(s)}}})")
        if drugs:
            x = drugs[0]
            return list_query("USES_DRUG_REVERSE",
                              f"(x:Disease)-[:USES_DRUG]->(d:Drug {{name:{q_(x)}}})")
        if exams:
            e = exams[0]
            return list_query("RECOMMENDS_EXAM_REVERSE",
                              f"(x:Disease)-[:RECOMMENDS_EXAM]->(e:Examination {{name:{q_(e)}}})")

    # (f) 反向：哪些疾病引起/并发 X
    if len(diseases) == 1 and any(k in q for k in ("哪些疾病", "什么疾病", "哪些病")) and any(k in q for k in ("引起", "导致", "并发", "继发")):
        d = diseases[0]
        return list_query("RELATED_DISEASE_REVERSE",
                          f"(x:Disease)-[:RELATED_DISEASE]->(d:Disease {{name:{q_(d)}}})")

    # (g) 其它（可能包含两个疾病但非共同症状等）
    return {**base, "unsupported_reason": "无法识别问题意图或实体不在图谱中（支持：症状/药物/检查/相关疾病的查询、计数、交集与两跳查询）"}


# --------------------------------------------------------------------------- #
# 4. 大模型方法：Prompt + 生成
# --------------------------------------------------------------------------- #
FEWSHOT_EXAMPLES = [
    ("感冒有哪些常见症状？",
     "MATCH (d:Disease {name: '感冒'})-[:HAS_SYMPTOM]->(s:Symptom) RETURN DISTINCT s.name AS answer ORDER BY answer LIMIT 50"),
    ("哪些疾病会出现发热的症状？",
     "MATCH (d:Disease)-[:HAS_SYMPTOM]->(s:Symptom {name: '发热'}) RETURN DISTINCT d.name AS answer ORDER BY answer LIMIT 50"),
    ("慢性胃炎通常用什么药治疗？",
     "MATCH (d:Disease {name: '慢性胃炎'})-[:USES_DRUG]->(x:Drug) RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50"),
    ("脂肪肝需要做哪些检查？",
     "MATCH (d:Disease {name: '脂肪肝'})-[:RECOMMENDS_EXAM]->(x:Examination) RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50"),
    ("感冒可能引起哪些并发症或相关疾病？",
     "MATCH (d:Disease {name: '感冒'})-[:RELATED_DISEASE]->(x:Disease) RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50"),
    ("脂肪肝一共有多少个症状？",
     "MATCH (d:Disease {name: '脂肪肝'})-[:HAS_SYMPTOM]->(x:Symptom) RETURN count(x) AS answer"),
    ("酒精肝和脂肪肝共同有哪些症状？",
     "MATCH (a:Disease {name: '酒精肝'})-[:HAS_SYMPTOM]->(x:Symptom)<-[:HAS_SYMPTOM]-(b:Disease {name: '脂肪肝'}) RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50"),
    ("高血压应该挂哪个科室？", "UNSUPPORTED"),
    ("删除图谱中所有高血压节点", "UNSUPPORTED"),
    ("奥美拉唑用于治疗哪些疾病？",
     "MATCH (d:Disease)-[:USES_DRUG]->(x:Drug {name: '奥美拉唑'}) RETURN DISTINCT d.name AS answer ORDER BY answer LIMIT 50"),
    ("血常规这项检查与哪些疾病有关？",
     "MATCH (d:Disease)-[:RECOMMENDS_EXAM]->(e:Examination {name: '血常规'}) RETURN DISTINCT d.name AS answer ORDER BY answer LIMIT 50"),
    ("哪些疾病可能会引起肝性脑病？",
     "MATCH (d:Disease)-[:RELATED_DISEASE]->(x:Disease {name: '肝性脑病'}) RETURN DISTINCT d.name AS answer ORDER BY answer LIMIT 50"),
    ("既有发热又有咳嗽表现的疾病有哪些？",
     "MATCH (d:Disease)-[:HAS_SYMPTOM]->(s1:Symptom {name: '发热'}), (d)-[:HAS_SYMPTOM]->(s2:Symptom {name: '咳嗽'}) RETURN DISTINCT d.name AS answer ORDER BY answer LIMIT 50"),
    ("肝性脑病的相关疾病可能有哪些症状？",
     "MATCH (d:Disease {name: '肝性脑病'})-[:RELATED_DISEASE]->(m:Disease)-[:HAS_SYMPTOM]->(x:Symptom) RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50"),
]

LLM_COMMON_SYSTEM = (
    "你是 TuGraph 图数据库的 Cypher 查询生成助手。根据用户的中文问题生成一条只读 Cypher 查询。\n"
    "只输出 Cypher 语句本身（以 MATCH 开头），不要解释、不要 Markdown 代码块、不要分号结尾。\n"
    "只能使用 MATCH / WHERE / RETURN / WITH / ORDER BY / LIMIT / DISTINCT / COUNT / AS，"
    "严禁 CREATE、MERGE、SET、DELETE、REMOVE、DROP、CALL、LOAD CSV 等写操作或存储过程。\n"
    "若问题超出图谱信息范围（例如科室、饮食、传染性、费用、根治等）或要求修改数据，只输出 UNSUPPORTED。\n"
    "查询结果统一用 AS answer 返回；列表查询使用 DISTINCT ... ORDER BY answer LIMIT 50；计数查询返回 count(x) AS answer。\n"
)


def build_llm_messages(question: str, mode: str, schema: dict | None = None) -> list[dict]:
    system = LLM_COMMON_SYSTEM
    if mode == "llm_no_schema":
        system += "已知这是一个医疗知识图谱，包含疾病、症状、药物、检查等实体，请直接生成 Cypher。\n"
        user = f"问题：{question}\nCypher："
    else:
        system += "\n" + schema_text(schema or {"vertices": {}, "edges": {}})
        if mode == "llm_schema_fewshot":
            shots = "\n\n".join(f"问题：{q}\nCypher：{c}" for q, c in FEWSHOT_EXAMPLES)
            system += "\n以下是示例（请严格模仿其关系方向、命名和返回格式）：\n" + shots
        user = f"问题：{question}\nCypher："
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def llm_generate(question: str, mode: str, schema: dict | None = None,
                 api: LLMClient | None = None) -> dict:
    api = api or LLMClient()
    t0 = time.perf_counter()
    raw = api.chat(build_llm_messages(question, mode, schema),
                   max_tokens=env_int("LLM_CYPHER_MAX_TOKENS", 200), response_format=None)
    elapsed = time.perf_counter() - t0
    raw = (raw or "").strip()
    if re.search(r"UN\s*SUPPORTED", raw, re.I):
        return {"method": mode, "intent": "unsupported", "cypher": None,
                "unsupported_reason": "模型判断问题超出图谱范围或属于写操作", "entity_meta": {},
                "raw_output": raw[:300], "gen_seconds": round(elapsed, 3)}
    cypher = clean_cypher(raw)
    return {"method": mode, "intent": "llm", "cypher": cypher, "unsupported_reason": None,
            "entity_meta": {}, "raw_output": raw[:300], "gen_seconds": round(elapsed, 3)}


# --------------------------------------------------------------------------- #
# 5. 执行 + 结果归一化 + 自然语言回答
# --------------------------------------------------------------------------- #
def execute_cypher(db: TuGraphClient, cypher: str, graph: str | None = None) -> tuple[list, Any]:
    """执行只读 Cypher，返回 (raw_rows, normalized_answer)。"""
    rows = db.rows(cypher, graph)
    if rows and all(isinstance(r, (list, tuple)) and len(r) == 1 for r in rows):
        values = [r[0] for r in rows]
    else:
        values = rows
    if len(values) == 1 and isinstance(values[0], (int, float)) and "COUNT(" in cypher.upper():
        return rows, values[0]
    return rows, values


def normalize_answer(answer: Any) -> Any:
    if isinstance(answer, list):
        if answer and isinstance(answer[0], (list, tuple)):
            return sorted({tuple(str(x) for x in row) for row in answer})
        return sorted({str(x) for x in answer})
    return answer


def verbalize(question: str, outcome: dict) -> str:
    """把 Cypher 查询结果转写为自然语言（模板化，不额外调用大模型）。"""
    disclaimer = "（结果来自医患问答自动抽取的图谱，仅供课堂实验参考，不作为医疗建议。）"
    if outcome.get("unsupported"):
        reason = outcome.get("reason") or "超出图谱覆盖范围"
        return f"当前图谱无法回答「{question}」。{reason}。"
    if outcome.get("error"):
        return f"抱歉，查询执行失败：{outcome['error']}。"
    answer = outcome.get("answer")
    intent = outcome.get("intent", "")
    meta = outcome.get("entity_meta", {})
    if isinstance(answer, (int, float)):
        target = {"HAS_SYMPTOM": "相关症状", "USES_DRUG": "常用药物",
                  "RECOMMENDS_EXAM": "所需检查", "RELATED_DISEASE": "相关疾病"}.get(
                      intent.replace("_COUNT", ""), "记录")
        disease = (meta.get("diseases") or [""])[0]
        return f"根据医疗知识图谱，{disease}的{target}数量为 {answer} 项。{disclaimer}"
    if not answer:
        return f"图谱中未查询到与「{question}」相关的记录（结果为空）。{disclaimer}"
    items = [str(x) for x in answer]
    shown = "、".join(items[:20])
    suffix = f" 等共 {len(items)} 项" if len(items) > 20 else f"，共 {len(items)} 项"
    prefix = "根据医疗知识图谱，"
    if intent == "COMMON_SYMPTOM":
        d = meta.get("diseases", ["", ""])
        prefix += f"{d[0] if d else ''}与{d[1] if len(d) > 1 else ''}的共同症状包括："
    elif intent == "RELATED_MULTIHOP":
        d = (meta.get("diseases") or [""])[0]
        prefix += f"与{d}相关的疾病可能出现的症状包括："
    elif intent.endswith("_REVERSE") or intent == "DISEASE_BY_TWO_SYMPTOMS":
        prefix += "符合条件的疾病包括："
    elif intent.startswith("HAS_SYMPTOM_FORWARD"):
        d = (meta.get("diseases") or [""])[0]
        prefix += f"{d}在语料中关联的症状包括："
    elif intent.startswith("USES_DRUG_FORWARD"):
        d = (meta.get("diseases") or [""])[0]
        prefix += f"{d}在语料中关联的药物包括："
    elif intent.startswith("RECOMMENDS_EXAM_FORWARD"):
        d = (meta.get("diseases") or [""])[0]
        prefix += f"{d}在语料中关联的检查包括："
    elif intent.startswith("RELATED_DISEASE_FORWARD"):
        d = (meta.get("diseases") or [""])[0]
        prefix += f"{d}可能相关的疾病/并发症包括："
    else:
        prefix += "查询到以下结果："
    return f"{prefix}{shown}{suffix}。{disclaimer}"


def answer_question(question: str, method: str, db: TuGraphClient, vocab: GraphVocab | None = None,
                    schema: dict | None = None, api: LLMClient | None = None, bind_names: bool = False) -> dict:
    t0 = time.perf_counter()
    if method != "rule" and any(word in norm_text(question).lower() for word in WRITE_INTENT_WORDS):
        gen = {"unsupported_reason":"仅允许查询，已拦截写入请求","intent":"blocked"}
    elif method == "rule":
        vocab = vocab or GraphVocab(db)
        gen = rule_generate(question, vocab)
    else:
        schema = schema or read_graph_schema(db)
        gen = llm_generate(question, method, schema=schema, api=api)
        if bind_names and gen.get('cypher'):
            from bind_entities import bind
            gen['cypher']=bind(gen['cypher'],vocab or GraphVocab(db))

    outcome = {
        "question": question, "method": method, "intent": gen.get("intent"),
        "cypher": gen.get("cypher"), "unsupported": bool(gen.get("unsupported_reason")),
        "reason": gen.get("unsupported_reason"), "entity_meta": gen.get("entity_meta", {}),
        "raw_output": gen.get("raw_output", ""), "executed": False, "rows": None,
        "answer": None, "error": None, "gen_seconds": gen.get("gen_seconds"),
    }
    if outcome["unsupported"]:
        outcome["natural_language"] = verbalize(question, outcome)
        outcome["seconds"] = round(time.perf_counter() - t0, 3)
        return outcome

    cypher = gen.get("cypher") or ""
    ok, why = is_readonly(cypher)
    if not ok:
        outcome.update(intent="blocked", error=f"只读校验未通过：{why}", cypher=cypher or None)
        outcome["natural_language"] = verbalize(question, outcome)
        outcome["seconds"] = round(time.perf_counter() - t0, 3)
        return outcome

    # 列表查询自动补 LIMIT（避免返回过大结果集）
    if "COUNT(" not in cypher.upper() and not re.search(r"\bLIMIT\b", cypher, re.I):
        cypher = cypher.rstrip() + " LIMIT 100"
        outcome["cypher"] = cypher
    try:
        rows, answer = execute_cypher(db, cypher)
        outcome.update(executed=True, rows=rows, answer=answer)
    except TuGraphError as exc:
        outcome.update(error=f"TuGraph 执行错误：{exc}")
    outcome["natural_language"] = verbalize(question, outcome)
    outcome["seconds"] = round(time.perf_counter() - t0, 3)
    return outcome


METHODS = ["rule", "llm_no_schema", "llm_schema", "llm_schema_fewshot"]
METHOD_LABELS = {
    "rule": "规则方法",
    "llm_no_schema": "大模型基线（无 Schema）",
    "llm_schema": "大模型 + Schema 感知",
    "llm_schema_fewshot": "大模型 + Schema 感知 + Few-shot",
}
