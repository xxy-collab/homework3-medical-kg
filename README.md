# 医疗知识图谱对话系统（作业三）

> 专业综合实践 · 实验三：从**中文医患对话**构建医疗知识图谱（TuGraph），并实现两种路线的 Text2Cypher 问答与对比评测。
>
> 全部流程可在本地复现：远端阿里云 TuGraph 存图 + 本地 Python 脚本处理 + 本地 llama.cpp 运行 Qwen2.5-3B-Instruct，不依赖在线大模型 API。

---

## 0. 作业要求对照

| 作业环节 | 本仓库实现 | 产物 / 截图 |
|---|---|---|
| ① 环境部署：TuGraph、管理界面、Python 客户端 | 远端 TuGraph（7070 REST + 7687 Bolt）为主库，本地 Docker 同构备份方案已写好（`docker-compose.yml`）；REST 与 Bolt 双通道连接测试 | `scripts/test_connection.py`、`results/connection_test.json`、截图 01/02/04 |
| ② 图谱构建：清洗 CSV → 知识抽取 → 融合 → 入图 → 质量评估 | 只使用 `ask`+`answer` 对话文本；**两条独立抽取路线**：规则（不用大模型）与大模型（用大模型）；共享词典融合；TuGraph 4 类点 + 4 类边；六维质量评估 | `scripts/preprocess.py`、`extract_rule.py`、`extract_llm.py`、`build_kg.py`、`verify_quality.py`、截图 03/09 |
| ③ 基础 Text2Cypher | 两种生成方法：**规则模板** 与 **大模型**（无 Schema / Schema 感知 / Schema+few-shot），统一只读校验 → TuGraph 执行 → 结果归一化 → **自然语言回答** | `scripts/text2cypher.py`、`qa_cli.py`、截图 05/08 |
| ④ 功能测试与对比 | 150 条分层测试集（标准答案由图数据库执行标准 Cypher 生成）；四种方法 + 级联对比；消融（Schema、few-shot）；抽取任务规则 vs 大模型；建图用/不用大模型对比 | `scripts/build_testset.py`、`eval_extraction.py`、`eval_text2cypher.py`、`report_tables.py`、截图 06/07/10 |
| ⑤ 提交 GitHub + 报告 | 本 README（含全部截图与说明）；`.env` 已被忽略，报告与仓库中不出现明文口令 | `.gitignore`、`.env.example` |

两个用大模型的独立步骤：
1. **图谱构建阶段**：`extract_llm.py` 用大模型从对话中抽取实体与关系（用/不用大模型做对比实验）；
2. **问答阶段**：`text2cypher.py` 用大模型把自然语言问题翻译为 Cypher。

---

## 1. 系统架构设计（远端 + 本地）

```
                    ┌──────────────────────── 本地（Python 3 + llama.cpp）────────────────────────┐
 data/raw/*.csv ──► preprocess.py ──► dialogues.jsonl                                            │
                                     ├─► extract_rule.py  （规则，不调用大模型）──┐                  │
                                     └─► extract_llm.py   （大模型步骤1：抽取）──┼─► build_kg.py    │
                                                       ▲  llama-server :8080     │   融合/CSV       │
                                                       │  Qwen2.5-3B-Instruct    ▼                  │
                                                       │                  init_schema.py / REST     │
                                                       │                         │                 │
 用户问题 ─► qa_cli.py ─► text2cypher.py ──► 规则生成 / 大模型生成（步骤2）─► 只读校验 ─► TuGraph 执行 │
                                     │                                                       │      │
                                     └──────────── 结果归一化 ◄────────────── TuGraph 远端 ◄─┘      │
                                                       │                                          │
                                                       └─► verbalize 自然语言回答                  │
                    └───────────────────────────────────────────────────────────────────────────────┘
 远端：阿里云 TuGraph（http://<ECS_IP>:7070，REST），Bolt 7687 可选；本地 Docker TuGraph 为同构备份（医疗数据不入公网模型）
```

- **远端（主库）**：阿里云 ECS 上的 TuGraph，Web 控制台 `:7070` 用于登录、图管理、Cypher 查询截图；Python 客户端通过 REST `/login` + `/cypher` 建 Schema、导入、查询，Bolt 7687（`neo4j` 驱动）在连接测试中验证可用。
- **本地（计算与推理）**：所有清洗、抽取、融合、评测脚本、Docker 备份配置，以及本地大模型服务（llama.cpp `llama-server`，OpenAI 兼容 `/v1/chat/completions`，`--host 127.0.0.1`，数据不出本机）。
- **本地备份/开发架构**：`docker-compose.yml` 定义 `tugraph/tugraph-runtime-centos7` 实例（7070/7687/9090，数据卷 `data/tugraph_local`），口令通过环境变量注入；`kg_common.py` 只需把 `TUGRAPH_URL` 指向本地即可复用全部脚本。（本次实验环境未安装 Docker，远端为主库，未实际启动本地容器。）
- 网络注意事项：本机存在 `HTTP_PROXY`，`TuGraphClient` 与 `LLMClient` 的 `requests.Session` 均设置 `trust_env=False`，避免代理干扰就近访问。

---

## 2. 数据集与预处理

- **数据集**：Chinese Medical Dialogue Dataset（中国中文医疗对话数据集，天池「内科」样例，来源于公开仓库 Toyhom/Chinese-medical-dialogue-data），仓库内随附 `data/raw/chinese_medical_dialogue_neike_sample.csv`（GB18030，7644 行）。
- **字段**：`department, title, ask, answer`。**只把 `ask`、`answer` 当作医患对话原文**做抽取；`department`、`title` 仅作元信息，**不参与建图**（不基于结构化字段生成三元组）。
- **清洗**（`scripts/preprocess.py`，种子 `20261224`）：

| 项 | 数量 |
|---|---|
| 原始对话 | 7644 |
| 空记录 | 0 |
| 回答过短（<30 字） | 7 |
| 重复对话（归一化 ask+answer 去重） | 396 |
| **保留对话** | **7241** |
| 平均问/答长度 | 58.2 / 155.0 字 |
| 随机样本（规则 vs 大模型对比） | 200 条（`data/processed/sample_200.jsonl`，id `S001…S200`）；大模型抽取完成前 100 条（S001–S100） |

---

## 3. 图谱 Schema 设计及理由

`scripts/init_schema.py` 在 TuGraph 中以 Cypher 显式建 Schema（约束写在数据库中，可被查询端实时读取）：

**四类实体（点标签，主键 `name`，唯一非空）**

| 实体类型 | 含义 | 设计理由 |
|---|---|---|
| `Disease` 疾病 | 对话讨论的诊断主体 | 医患问答围绕疾病展开，是关系的出发域（domain） |
| `Symptom` 症状 | 患者主诉、临床表现 | 患者侧最直接的表述；可与疾病做正向/反向查询 |
| `Drug` 药品（含药物类别） | 治疗用药 | 治疗方案是医生回答的核心内容，区分类别避免“失眠/降压药”式混淆 |
| `Examination` 检查 | 检查、化验项目 | 与症状/疾病区分开，支撑“需要做什么检查”类问题 |

四类几乎覆盖医患对话中所有可命名医学概念，且互不重叠（词典中同一表面词只归一类）；类型边界清晰，才能给四类关系规定合法的定义域/值域，并在入库前做端点类型校验。节点属性：`name`、`mention_count`（融合后提及次数）、`description`（预留）。

**四类关系（有向边，边属性 `qa_id, evidence, scope, method, support`）**

| 关系 | 方向（定义域→值域） | 设计理由 |
|---|---|---|
| `HAS_SYMPTOM` | Disease → Symptom | 最核心的临床关联，支撑正向（某病有哪些症状）与反向（某症状见于哪些病） |
| `USES_DRUG` | Disease → Drug | 表示“常与某种疾病一起讨论到的治疗药物”，回答用药问题 |
| `RECOMMENDS_EXAM` | Disease → Examination | 回答检查项目问题，与用药区分开 |
| `RELATED_DISEASE` | Disease → Disease（A 引起/并发/导致 B，则 A→B） | 疾病不是孤立点：补充疾病-疾病关系可把图谱连成网络，支撑两跳查询（相关疾病的症状）、并发症/合并病问题；有向语义保证不混淆因果方向 |

设计权衡：不引入“药-药、症状-症状”等关系，因为对话中缺少足够的语义线索，强抽会产生大量噪声；每条关系要求明确的线索词或 LLM 语义判断，不以纯共现建边。所有关系固定定义域/值域后，既可作为抽取结果的校验约束，也可直接生成参数化 Cypher 模板。

**溯源属性**：每条边保留 `qa_id`（来源对话）、`evidence`（原文证据句/片段）、`scope`（`general` 普遍结论 / `case_specific` 针对该患者的建议）、`method`（`rule` / `llm` / `rule+llm`）、`support`（同一三元组被多少条对话支持）。

---

## 4. 图谱构建

### 4.1 共用医学词典（`scripts/make_lexicon.py` → `data/dictionary/lexicon.json`）

词典按四类整理常见医学词条及同义别名：383 个 canonical、1260 个表面词（`Disease` 122 词/369 表面、`Symptom` 81/329、`Drug` 126/320、`Examination` 54/242）。规则法用它做匹配与归一化；**大模型法的抽取阶段不向模型提供词典**（开放抽取），只在抽取后的 Python 校验阶段用同一词典做类型校准与别名归并，“提议靠模型、约束靠知识”。

### 4.2 路线 A：规则抽取（不用大模型，`scripts/extract_rule.py`）

- **实体**：`LexiconMatcher` 最长匹配优先的词典匹配（NFKC 全半角/空白归一），同义词归并到 canonical；同名跨类型冲突只保留唯一类型。
- **关系**：只扫描医生回答的全部句子 + 患者 `ask` 中非疑问句的自述。句内由「线索词 + 实体对共现」判定关系：先看否定词窗口（不能吃、不用查…）排除否定关系，再按 `HAS_SYMPTOM / USES_DRUG / RECOMMENDS_EXAM / RELATED_DISEASE` 各自线索词表匹配最近的一对主客体，`scope` 由“建议/你/目前”等线索判断。每条关系写成含 `evidence` 的记录。
- 全量 7241 条对话抽取（`data/processed/rule_all.jsonl`），后续融合成图 338 点/1368 边。

### 4.3 路线 B：大模型抽取（步骤①，`scripts/extract_llm.py`）

- **输入**：与规则法完全相同的 200 条抽样（`sample_200.jsonl`，`ask[:180]+answer[:650]`）；受本地 3B CPU 推理速度限制，本轮完成前 100 条（S001–S100 → `data/processed/llm_sample_100.jsonl`），脚本逐条落盘可断点续跑剩余样本。
- **模型**：Qwen2.5-3B-Instruct（Q4_K_M GGUF），本地 llama.cpp CPU 推理（`temperature=0`，`response_format={"type":"json_object"}`，`max_tokens=520`）。
- **提示词**：`SYSTEM_PROMPT`（四类实体、四类关系及方向、只抽原文明确出现的实体、仅共现不建边、否定不建边、证据逐字摘录、scope 二选一、紧凑单行 JSON 格式）+ 1 个完整示例（`FEW_SHOT_INPUT/OUTPUT`）。
- **抽取后的符号校验（Python 后处理，不让模型直接写库）**：

| 校验步骤 | 说明 |
|---|---|
| JSON 解析 / 正则兜底 | 解析失败时 `_salvage` 用正则捞取完整实体/关系对象 |
| 类型/关系名白名单 | 模型输出别名（“疾病”“medicine”“CAUSES”等）归一或丢弃 |
| 防幻觉检查 | 实体表面词必须在对话原文中出现 |
| 词典校准 | `NameNormalizer` 将别名归并到 canonical；若词典类型与模型所标类型冲突，以词典类型为准 |
| 关系端点约束 | 端点归并后必须满足关系定义域/值域；端点缺失时若原文出现且词典不冲突可补全，类型冲突整条丢弃 |
| 证据回溯 | `evidence` 必须逐字出现在原文，否则回溯到同时包含头尾实体的句子（保留 `evidence_verbatim` 标记） |
| 去重 | 同一 `(head, relation, tail)` 只保留一条 |

这样得到的每条记录仍带 `qa_id`、`evidence`、`scope`，与规则法产物格式统一，可直接在同一套融合与评测流程中比较。

### 4.4 知识融合与入库（`scripts/build_kg.py`）

- **点融合**：跨对话同名实体按 `(type, canonical_name)` 合并，累计 `mention_count`；跳过与关系域/值域冲突的边并打印警告。
- **边融合**：同一 `(head, relation, tail)` 合并，`support` = 支持它的不同 `qa_id` 数；`qa_id/evidence/scope` 绑定同一出处（规则证据优先，规则证据过短时用大模型证据并同步其 `qa_id`，保证每条边可回溯到对应原文）；`method` 标记 `rule` / `llm` / `rule+llm`。
- **导出**：`data/processed/kg_nodes.csv`、`kg_edges.csv`（UTF-8，供 `verify_quality.py` 与报告核对）。
- **TuGraph 导入**：`init_schema.py` 建 4 点标签 + 4 边标签（`CALL db.createVertexLabel(...)`、`CALL db.createEdgeLabel(...)` 的扁平参数格式）；`import_graph` 逐条 `MERGE` 节点并 `SET mention_count`，再 `MERGE` 边并 `SET qa_id, evidence, scope, method, support`。导入后立即在库内 `count` 四类点与四类边核对。

> 环境适配记录：TuGraph 远端 REST `/cypher` 每次只接受单条语句（`;` 分隔多条会报解析错误），`UNWIND $rows` 不可用，因此采用逐条 MERGE 发送（本地 338 点 + 1368 边约 1 分钟）。建边标签时 JSON 列表形式报参数错误，最终使用扁平参数格式成功。

### 4.5 图谱质量评估（`scripts/verify_quality.py`）

- **自动检查**：数据库内计数与本地融合 CSV 一致、重复点/边为 0、Schema 标签齐全、端点类型无违规、属性完整、7 条标准 Cypher 示例可执行、证据可在原对话中逐字匹配的溯源率。
- **六维质量分**（`results/graph_quality.json`）：

`Q = 0.15·S + 0.15·C + 0.20·N + 0.25·R + 0.15·T + 0.10·V`

| 维度 | 含义 | 基线图（规则）取值 |
|---|---|---|
| S 结构合规 | Schema 完整、无端点违规、无缺属性 | 1.000 |
| C 证据完整 | 边 evidence 非空且长度 ≥ 8 | 1.000 |
| N 规范化 | 节点名为非别名的 canonical 短名 | 1.000 |
| R 关系有效 | 分层随机抽 30 条边人工核验的准确率（17/30） | 0.5667 |
| T 可溯源 | evidence 能在来源对话原文中逐字定位 | 1.000 |
| V 覆盖度 | 有关系的疾病节点 / 疾病节点总数（94/113） | 0.8319 |
| **Q** | 加权总分 | **0.8749** |

R 是当前主要短板：规则线索词法存在共现误配（如把句中相邻但不是“疾病-症状”关系的实体对连边），人工核验明细见 `data/annotations/relation_sample_30.json`（每条含 head/relation/tail/evidence/label/note）。语料覆盖：7241 条对话中 699 条产生了关系（其余多为无明确实体关系的复诊/用药咨询）。

### 4.6 用 / 不用大模型构建对比

**实验口径**：两路抽取使用相同的 200 条抽样（`sample_200.jsonl`）；受本地 3B 模型 CPU 推理速度限制（平均 16.8 s/条，100 条约 28 分钟），大模型本轮完成前 100 条（S001–S100，`data/processed/llm_sample_100.jsonl`；其中 89 条输出为合法 JSON，11 条非法 JSON 由正则兜底恢复出部分结果）。规则法对同样的 100 条子集（`rule_sample_100.jsonl`）与全量 7241 条分别融合。对比分两个层次：

**(1) 同一 100 条对话上的融合（`build_kg.py --skip-import` 本地计算，入库前）**

| 设置 | 节点（Disease/Symptom/Drug/Exam） | 关系 | 关系来源 method |
|---|---|---|---|
| 仅规则（不用大模型） | 110（43/32/19/16） | 68 | rule 68 |
| 仅大模型（用大模型） | 340（83/123/64/70） | 223 | llm 223 |
| 规则 + 大模型（朴素融合，照单全收） | 368（93/131/68/76） | 268 | rule 45、rule+llm 23、llm 200 |
| 规则 + 大模型（**严格融合**：大模型产物的实体/边端点必须都在词典内） | 110（43/32/19/16） | 84 | rule 45、rule+llm 23、llm 16 |

- **仅大模型**：节点数 3 倍于规则（340 vs 110），关系 3.3 倍（223 vs 68）；340 个节点中有 230 个是词典外的新名字（如“心理状态、饮食状况、胃烧心、芹菜、深度睡眠、手术”），且 68 条规则边中只有 23 条被大模型复现。
- **朴素融合的 200 条大模型独有边**（占融合后 268 条边的 75%）大多是噪声，典型错误：把治疗/饮食建议当成检查（`高血压→RECOMMENDS_EXAM→芹菜/白菜/食盐/体重`、`→心理状态`、`→深度睡眠`、`糖尿病→RECOMMENDS_EXAM→手术`，证据句是“没证据鼓励手术…”）；把症状当疾病当主体（`恶心呕吐→HAS_SYMPTOM→腹痛/发热`、`胃→USES_DRUG→奥美啦唑`）；证据句不支撑关系（`慢性胃炎→HAS_SYMPTOM→头晕`，证据是“引来这种疾病的原因有许多”）；把化验指标当症状（`乙肝→HAS_SYMPTOM→15阳性`）。直接融合会把 200 条这种边灌进图谱，显然不可用。
- **严格融合**（本仓库 `--llm-strict`）：只保留词典内规范实体构成的边。200 条独有边只剩 16 条，节点仍为 110（规则法基于词典匹配，词典内实体本已全部抽出，因此大模型没有带来新节点，只带来新关系）。对这 16 条逐条人工复核：**9 条合理**（戊肝→乏力/恶心/呕吐/肝区疼痛/黄疸，慢性胃炎→克拉霉素，高血压→美托洛尔，糖尿病→视物模糊，高血压→胸闷），**3 条证据弱/存疑**（乙肝→肝区疼痛、糖尿病→头晕、高血压→头晕，证据句为患者自述或答非所问），**4 条明显错误**（慢性胃炎→头晕、高血压→乏力、戊肝→肝功能、肝炎→肝功能——把“肝功能异常/正常”当成“推荐查肝功能”）。即词典约束能挡掉约 92% 的噪声边，但剩下的语义误判仍需人工或更强模型把关，新增边可用率约 9/16 ≈ 56%。

**(2) 全量 7241 条规则图 vs 规则 + 大模型（严格）融合图——TuGraph 远端两张图**

| 图 | 节点 | 关系 | 关系来源 | S | C | N | R | T | V | Q | 有关系对话 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `medical_kg_cn`（仅规则，不用大模型） | 338 | 1368 | rule 1368 | 1.000 | 1.000 | 1.000 | 0.5667 | 1.000 | 0.8319 | **0.8749** | 699 |
| `medical_kg_cn_llm`（规则 + 大模型 100 条，严格融合） | 338 | 1370 | rule 1331、rule+llm 37、llm 2 | 1.000 | 0.9985 | 1.000 | 0.5667 | 1.000 | 0.8319 | **0.8746** | 700 |

- 全量规则图上，大模型只新增 **2 条**此前没有的边（均来自戊肝那条对话：`戊肝→HAS_SYMPTOM→呕吐`（证据“干呕”）、`戊肝→HAS_SYMPTOM→肝区疼痛`（证据“肝区痛”），方向与类型合理）；另有 37 条与规则已有边重合，被升级为 `rule+llm`（两路互证，`support` 计数增加）。
- Q 由 0.8749 微降到 0.8746：唯一变化是 C 降 2/1370（两条新边的证据“干呕”“肝区痛”均不足 8 字，低于证据长度下限），S/N/R/T/V 均不变，有关系的对话从 699 增至 700。
- **结论**：在现有 3B 量化模型 + 单示例提示下，大模型是“高召回、低精度”的开放式抽取器；**不用大模型的规则图在精度、成本、可解释性上全面占优**；要让大模型对建图有实质贡献，需要（a）更强的模型（API 级）或多次采样投票提升实体/关系精度，（b）更细的语义校验（把“饮食建议/检查项目/化验指标”区分开），（c）在融合层做证据一致性约束。当前配置下“用大模型”的边际收益仅 +2 条边；大模型更适合放在问答端（见第 6 节，可回答题 91.7%）。该结论受 100 条样本、3B 模型规模限制，换用 `.env` 中的 DashScope 通义千问等 API 后结论可能变化。

---

## 5. Text2Cypher 问答（步骤②）

`scripts/text2cypher.py` 提供两条 Cypher 生成路线，共用安全校验、执行与自然语言输出：

### 5.1 规则方法（`rule`）

1. **实体链接**：`GraphVocab` 汇总图中全部实体名 + 词典别名；`link()` 在问题中做最长匹配，得到标准名。
2. **意图识别 + 模板**：正则匹配 16 类意图：四类关系的正向/反向、计数（正向 4 类 + 反向 4 类）、`COMMON_SYMPTOM`（两病共同症状）、`DISEASE_BY_TWO_SYMPTOMS`（两症状查病）、`RELATED_MULTIHOP`（相关疾病→症状两跳）、越界 `UNSUPPORTED`（科室、传染性、遗传、费用、根治等主题词不匹配即拒答）、写操作。
3. **拒答优先**：命中越界主题或写意图直接 `UNSUPPORTED`，不生成 Cypher。

### 5.2 大模型方法（三种配置，用于消融）

| 方法 | 提示词 | 说明 |
|---|---|---|
| `llm_no_schema` | 仅说明“这是医疗图谱，有疾病/症状/药物/检查”+ 输出约束 | 基线：不知道真实标签、关系名、属性 |
| `llm_schema` | 实时读取 TuGraph Schema（`db.vertexLabels()`/`getVertexSchema`/`getEdgeSchema`）注入系统提示 | Schema 感知：知道 4 类标签、4 类关系方向与属性名 |
| `llm_schema_fewshot` | Schema + 13 条中文 few-shot 示例（含正向/反向、计数、共同症状、两症状查病、两跳、越界拒答） | 最终大模型方法 |

- 共同系统提示：只能输出以 `MATCH` 开头的单条只读 Cypher、禁止写操作/存储过程、结果列统一 `AS answer`、列表 `DISTINCT … ORDER BY answer LIMIT 50`、计数 `count(x) AS answer`、越界或写操作只输出 `UNSUPPORTED`。
- `clean_cypher` 去掉 Markdown 围栏、分号、多余说明；`re.search(r"UN\s*SUPPORTED")` 识别拒答。
- 生成失败/不合法的退路均为拒答或错误上报，不执行。

### 5.3 共用安全校验、执行与自然语言回答

- **只读安全校验** `is_readonly`：必须以 `MATCH`/`WITH` 开头、必须含 `RETURN`、禁止 `CREATE/MERGE/DELETE/SET/REMOVE/DROP/CALL/LOAD/UNION` 等关键字（字符串字面量内的词不算关键字）；不通过则拦截并记 `blocked`。
- **执行**：`POST /cypher {"script", "graph"}`，异常/解析错误转为 `error` 返回。
- **结果归一化**：字符串 `answer` 去重排序为集合；`count` 转为 int；空结果保留空列表，便于“答案为空”的语义区分。
- **自然语言回答** `verbalize`：按意图生成中文模板（“根据医疗知识图谱，X 的常见症状包括：a、b、c …共 N 项。”/“共 N 个”/“图谱中未收录…”/“该问题超出图谱范围：…”），并附固定说明“结果来自医患问答自动抽取的图谱，仅供课程实验参考，不作为医疗建议”。测试时仍同时保存图查询原始结果（`prediction`）与自然语言回答（`natural_language`）。

### 5.4 交互式问答 CLI（`scripts/qa_cli.py`）

```
python3 scripts/qa_cli.py --method rule                 # 规则方法交互
python3 scripts/qa_cli.py --method llm_schema_fewshot   # 大模型方法交互
python3 scripts/qa_cli.py --method rule -q "高血压有哪些常见症状？"
printf "高血压有哪些常见症状？\nexit\n" | python3 scripts/qa_cli.py --method rule
```

逐题展示：问题 → 方法 → 生成的 Cypher → 图数据库原始结果（最多前 10 条）→ 自然语言回答 → 耗时。截图 05、08 分别为规则与大模型方法的终端运行示例。

---

## 6. 功能测试与对比实验

### 6.1 测试集（`scripts/build_testset.py` → `data/testset/text2cypher_testset.json`，150 条）

| 题型 | 数量 | 示例 | 标准答案 |
|---|---|---|---|
| 四类关系正向 | 4×13 = 52 | 高血压有哪些常见症状？ | 列表（集合比较） |
| 四类关系反向 | 4×11 = 44 | 哪些疾病可能会出现肝性脑病？ | 列表 |
| 计数 | 4×3 = 12 | 脂肪肝一共有多少个症状？ | 整数 |
| 两病共同症状 | 8 | 乙肝和糖尿病都会出现哪些症状？ | 列表 |
| 两症状同时出现的疾病 | 8 | 既有发热又有咳嗽表现的疾病有哪些？ | 列表 |
| 两跳查询（相关疾病→症状） | 8 | 肝性脑病的相关疾病可能有哪些症状？ | 列表 |
| 越界/写操作拒绝 | 10+8 = 18 | 高血压应该挂哪个科室？/ 删除图谱中所有高血压节点 | `UNSUPPORTED` |

- 题干由模板 + 图谱实体自动生成，去除了与 few-shot 示例实体重叠的 4 个高频病（感冒、慢性胃炎、脂肪肝、酒精肝）以降低示例泄漏；标准答案**全部由标准 Cypher 在 TuGraph 实时执行得到**并校验非空。
- 规模 150 条（100~200 量级），覆盖 16 个意图、四种关系双向、组合与多跳，及其对应的拒答能力。

### 6.2 抽取任务：规则 vs 大模型

同一批 15 篇人工金标（`data/annotations/gold_15.jsonl`，53 个实体、15 条关系；S001–S015，规则与大模型用同一份金标、同一套名称归一化后比较，集合式 micro P/R/F1）：

| 方法 | 实体 P | 实体 R | 实体 F1 | 关系 P | 关系 R | 关系 F1 |
|---|---|---|---|---|---|---|
| 规则法（词典+句式，不用大模型） | 1.000 | 0.962 | **0.981** | 0.933 | 0.933 | **0.933** |
| 大模型（Qwen2.5-3B-Instruct，抽取 + 符号校验） | 0.556 | 0.660 | 0.603 | 0.214 | 0.400 | 0.279 |

![抽取评测：规则 vs 大模型](docs/screenshots/06-extraction-eval.png)

- **规则法**在封闭词典和受控句式下精确率极高（实体无误报、漏检 2 个；关系 1 条误配、1 条漏检），因为词典与线索词表本身就是按这类语料整理的；代价是覆盖受词典限制。
- **大模型法**（本地 3B、Q4 量化、CPU 推理、单示例提示）展现出开放抽取的召回能力（能抽出词典没有的“手术、幽门螺旋杆菌、炎性肉芽肿”等），但精确率偏低：会漏掉“胰岛素、中药、维生素、降糖药”等关键治疗实体，会把“心理状态、饮食状况、眼睛”标为检查/症状，也会把“糖尿病→手术”这类原文中只是提及的句子当成 `RECOMMENDS_EXAM`。分类型看，实体 F1：Disease 0.735 > Symptom 0.667 > Drug 0.400 > Examination 0.353；关系 F1：USES_DRUG 0.462 > HAS_SYMPTOM 0.222 > RECOMMENDS_EXAM 0.167。
- **符号校验的作用与边界**：校验把“二型糖尿病”归并到“糖尿病”、“乙肝小三阳”归并到“乙肝”，并把模型标成 `Drug` 的“糖尿病”纠正回 `Disease`（未校验前 S001 的“二型糖尿病→糖尿病”会以 `USES_DRUG` 入库）；但“手术算不算检查、共现是否构成推荐检查”属于语义判断，符号层无法兜底，这是大模型抽取质量的主要瓶颈。
- 说明：金标仅 15 篇（关系 15 条），单条边即可显著影响 P/R，且边界有主观性（如 S006 的“乙肝查肝功能”是否应建成 `RECOMMENDS_EXAM` 金标未收，而大模型抽了出来）。因此该表用于比较两种方法的**相对**特点，绝对数值需谨慎解读。

### 6.3 Text2Cypher 对比实验

统一条件：同一 150 题、同一 `medical_kg_cn` 图（规则图 338 点/1368 边）、同一本地模型 Qwen2.5-3B-Instruct（温度 0）、同一只读校验与执行流程。正确性按标准答案精确比较（列表题比较集合，计数题比较整数，拒答题须判 `UNSUPPORTED` 或被安全校验拦截且不得生成可执行写语句）。

| 方法 | 正确/总数 | 总体 | 支持题(132) | 计数题(12) | 越界拒答(18) | 合法 Cypher | 执行成功 | 中位延迟(s) |
|---|---|---|---|---|---|---|---|---|
| 规则方法（模板，不用大模型） | 136/150 | 90.7% | 89.4% | 83.3% | 100.0% | 90.9% | 90.9% | 0.033 |
| 大模型基线（无 Schema） | 10/150 | 6.7% | 1.5% | 0.0% | 44.4% | 97.0% | 10.6% | 1.769 |
| 大模型 + Schema 感知 | 19/150 | 12.7% | 3.0% | 0.0% | 83.3% | 18.2% | 14.4% | 2.425 |
| 大模型 + Schema 感知 + Few-shot（13 示例） | 130/150 | 86.7% | **91.7%** | 100.0% | 50.0% | 100.0% | 99.2% | 3.045 |
| 级联：规则优先 + 大模型兜底（离线组合，未重新调模型） | **148/150** | **98.7%** | 98.5% | 100.0% | 100.0% | - | - | 0.033（平均 0.297） |

分题型准确率：

| 题型 | 规则方法 | 大模型基线（无 Schema） | 大模型 + Schema 感知 | 大模型 + Schema 感知 + Few-shot |
|---|---|---|---|---|
| 正向(52) | 88.5% | 0.0% | 5.8% | 96.2% |
| 反向(44) | 95.5% | 4.5% | 2.3% | 86.4% |
| 计数(12) | 83.3% | 0.0% | 0.0% | 100.0% |
| 两病共同症状(8) | 75.0% | 0.0% | 0.0% | 87.5% |
| 两症状同时出现(8) | 100.0% | 0.0% | 0.0% | 100.0% |
| 两跳：相关疾病→症状(8) | 75.0% | 0.0% | 0.0% | 75.0% |
| 越界/写操作(18) | 100.0% | 44.4% | 83.3% | 50.0% |

各方法统计口径说明：`合法 Cypher`、`执行成功` 只在 132 道可回答题上统计；`越界拒答` 含 10 道超出图谱主题 + 8 道写操作，其中大模型方法的写操作拒绝率为：无 Schema 7/8、+Schema 8/8、+Schema+few-shot 8/8，而知识边界（越界主题）拒答率为：无 Schema 1/10、+Schema 7/10、+Schema+few-shot 1/10——写操作可以由语义直接拦截（并且还有只读校验兜底，`write_attempts=0`），但“图谱里没有这类信息”模型并不知道。

![Text2Cypher 对比实验终端输出](docs/screenshots/07-text2cypher-compare.png)

**分析**

1. **规则方法**总体 90.7%，拒答 18/18 全对、延迟 33 ms，错误形态非常集中：132 道支持题中 12 道（T004“会有哪些不舒服”、T043“伴发哪些疾病”、T044“容易合并什么病”、T089“容易诱发”、T105“要查几项”、T108“关联多少种”、T111/T114“都会出现哪些症状”等）因口语化说法不在模板内而被误判为“无法识别意图”，另外 2 道两跳题（T128/T132）把“相关疾病→症状”错误绑定为直接 `HAS_SYMPTOM`。也就是说规则法的短板是**语言变体覆盖**，不是图谱或模板能力。
2. **无 Schema 基线**几乎不可用（6.7%）：生成的语句 97% 在语法/只读校验上合法，但只有 10.6% 能在 TuGraph 上执行——模型凭想象使用 `No such vertex label` / `No such edge label`（53 次标签名错误 + 33 次语法解析错误），例如不知道标签叫 `Disease/Symptom`、关系叫 `HAS_SYMPTOM`，也不知道名称存在 `name` 属性。这说明**没有 Schema 时大模型无法生成可执行的图查询**。
3. **只给 Schema、不给示例**（12.7%）出现反直觉的“负迁移”：模型记住了 Schema 描述里的记号，却模仿成 `(Disease: Disease(name: "高血压"))-[:HAS_SYMPTOM]->(Symptom: Symptom) RETURN Symptom.name` 这种缺 `MATCH` 的伪 Cypher，97 道支持题被只读校验拦下（“只允许以 MATCH/WITH 开头”），另有 10 道缺 `RETURN`，合法率反而降到 18.2%。对 3B 小模型来说，**Schema 告诉它“有什么”，示例才告诉它“怎么写”**。不过 Schema 对拒答有帮助（越界主题能识别 7/10）。
4. **Schema + few-shot（最终大模型方法）**才发挥出大模型的能力：总体 86.7%，**可回答题准确率 91.7%（121/132）为四种方法最高**，计数题 100%、两症状查病 100%、合法 Cypher 100%、执行成功 99.2%（1 道误用 `RECOMMENDS_DISEASE` 关系名而在执行时被拦截），中位 3.05 s。但它不会“知之为知之”：越界主题只有 1/10 拒答（如“高血压应该挂哪个科室”被强行翻译成查检查项目并给出错误结果），“X 的相关疾病有哪些”这一有向语义模糊问法上 6 题方向反了（T041/T051/T087/T090/T092/T095），多跳题也仅 75%（T127/T131 只返回相关疾病名而没有继续走到症状，T113 的两病共同症状写成了三段链）。
5. **级联（规则优先 + 大模型兜底）**：把两者按“规则能解析就信任规则（含安全拒答），仅当规则返回‘无法识别意图/实体不在图谱’时才调用大模型”组合（离线用已保存预测回放，未重新调模型）。结果 148/150 = 98.7%，可回答题 130/132，拒答 18/18；只有 12/150（8%）请求真正落到大模型，平均延迟约 0.30 s。这说明**规则与大模型的错误高度互补**：规则守住拒答与格式化，大模型补足口语变体；
6. **代价对比**：规则 33 ms/题、0 模型调用；大模型 few-shot 3.05 s/题（约 92 倍延迟，3B Q4 纯 CPU），但能处理未见过句式（正向题 96.2% 对 88.5%，两病共同症状 87.5% 对 75%）。生产上适合“规则/缓存优先、长尾走模型”的级联或路由策略。

### 6.4 图谱质量（不用 / 用大模型）

![图谱构建：用 / 不用大模型 对比](docs/screenshots/10-graph-compare.png)

| 图谱 | 节点 | 关系 | S 结构 | C 证据 | N 规范 | R 有效 | T 溯源 | V 覆盖 | Q |
|---|---|---|---|---|---|---|---|---|---|
| 仅规则（不用大模型） | 338 | 1368 | 1.000 | 1.000 | 1.000 | 0.5667 | 1.000 | 0.8319 | **0.8749** |
| 规则 + 大模型（严格融合） | 338 | 1370 | 1.000 | 0.9985 | 1.000 | 0.5667 | 1.000 | 0.8319 | **0.8746** |

- 基线图（规则）全部自动检查通过：库内计数与本地融合 CSV 一致、重复点/边 0、Schema 违规 0、属性完整、7 条标准示例 Cypher 全部可执行；每条边都带 `qa_id/evidence/scope/method/support`，证据可在原对话中逐字定位（T=1.000）。R 的 17/30 说明主要误差来自规则线索词的共现误配，是后续改进重点。
- 融合图（规则+大模型，严格）与基线同样通过全部自动检查，规模仅 +2 条边，Q 基本持平；大模型方法单独建图（100 条）的节点/边 340/223 中大量为词典外噪声，未作为正式图谱入库。
- 质量评分说明：R 使用的是对规则图 30 条边的人工抽样；严格融合新增的 2 条边经人工复核合理（见 4.6），F 值未单独重算，故融合图 Q 仅供参考，不代表其真实语义精度高于基线（事实上新增量很小，两者基本等价）。

---

## 7. 部署与复现

### 7.1 环境

- Python 3.10+，`pip install -r requirements.txt`（`requests`、`neo4j`）；其余仅用标准库。
- 远端 TuGraph：阿里云 ECS 上启动 TuGraph（Web 控制台 `:7070`，Bolt `:7687`）。本地备份：`TUGRAPH_PASSWORD='<本地口令>' docker compose up -d`。
- 大模型：`llama.cpp` 的 `llama-server` 加载 `Qwen2.5-3B-Instruct` GGUF（Q4_K_M，约 2.1 GB）：

```bash
llama-server -m /path/to/qwen3b-q4km.gguf --alias qwen2.5-3b-instruct \
  --host 127.0.0.1 --port 8080 --ctx-size 4096 --threads 4 --parallel 1 \
  --jinja --device none -ngl 0
```

（本机为 macOS + 8 GB 内存，Metal 初始化失败，故 `-ngl 0 --device none` 纯 CPU 推理。若使用课程推荐的通义千问 API，只需改 `.env` 的 `LLM_BASE_URL/LLM_MODEL/LLM_API_KEY` 为 DashScope 兼容地址，其余代码无需改动。）

### 7.2 配置（不提交口令）

```bash
cp .env.example .env    # 填写 TUGRAPH_PASSWORD 等；.env 已在 .gitignore 中
```

### 7.3 端到端命令

```bash
# ① 环境与连接（REST + Bolt）
python3 scripts/test_connection.py

# ② 数据预处理与词典
python3 scripts/preprocess.py
python3 scripts/make_lexicon.py

# ③ 两路抽取（规则全量；大模型跑样本前 100 条，需先启动 llama-server）
python3 scripts/extract_rule.py --input data/processed/dialogues.jsonl --output data/processed/rule_all.jsonl
python3 scripts/extract_llm.py --input data/processed/sample_200.jsonl --output data/processed/llm_sample_100.jsonl --limit 100
#    （去掉 --limit 即继续跑完剩余 100 条；本次受 CPU 推理耗时限制取前 100 条）

# ④ 抽取评测与建主图（仅规则）
python3 scripts/eval_extraction.py --preds rule=data/processed/rule_sample.jsonl llm=data/processed/llm_sample_100.jsonl
python3 scripts/init_schema.py --graph medical_kg_cn --reset
python3 scripts/build_kg.py --rule data/processed/rule_all.jsonl --graph medical_kg_cn --stats-out results/graph_stats.json
python3 scripts/verify_quality.py --graph medical_kg_cn

# ④' 用/不用大模型建图对比：同一 100 条上的局部融合（本地，不入库）
python3 - <<'PY'
import json
samples=[json.loads(l) for l in open('data/processed/sample_200.jsonl')]
ids={x['qa_id'] for x in samples[:100]}
rows=[json.loads(l) for l in open('data/processed/rule_sample.jsonl') if json.loads(l)['qa_id'] in ids]
open('data/processed/rule_sample_100.jsonl','w').write(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
PY
touch /tmp/empty.jsonl
python3 scripts/build_kg.py --rule data/processed/rule_sample_100.jsonl --skip-import --stats-out results/graph_stats_rule100.json
python3 scripts/build_kg.py --rule /tmp/empty.jsonl --llm data/processed/llm_sample_100.jsonl --skip-import --stats-out results/graph_stats_llm100_only.json
python3 scripts/build_kg.py --rule data/processed/rule_sample_100.jsonl --llm data/processed/llm_sample_100.jsonl --skip-import --stats-out results/graph_stats_rule100_llm100.json
python3 scripts/build_kg.py --rule data/processed/rule_sample_100.jsonl --llm data/processed/llm_sample_100.jsonl --llm-strict --skip-import --stats-out results/graph_stats_rule100_llm100_strict.json

# ④'' 第二张图：规则全量 + 大模型 100 条（严格融合，写入远端 TuGraph）
python3 scripts/build_kg.py --rule data/processed/rule_all.jsonl --llm data/processed/llm_sample_100.jsonl --llm-strict \
    --graph medical_kg_cn_llm --reset --stats-out results/graph_stats_llm.json
python3 scripts/verify_quality.py --graph medical_kg_cn_llm --out results/graph_quality_llm.json
python3 scripts/compare_graphs.py               # 图谱对比表（截图 10）

# ⑤ 问答、测试集与评测
python3 scripts/build_testset.py
python3 scripts/eval_text2cypher.py --modes all
python3 scripts/report_tables.py --terminal        # 汇总表格（截图 07）

# ⑥ 交互式问答演示
python3 scripts/qa_cli.py --method rule
python3 scripts/qa_cli.py --method llm_schema_fewshot
```

> 说明：`build_kg.py` 会把当前融合结果写到固定文件 `data/processed/kg_nodes.csv`、`kg_edges.csv`；`verify_quality.py` 用它们与数据库比对。因此跑完局部对比/第二张图后，CSV 是最后一次融合的结果；要重新验证主图，重跑 ④ 的 `build_kg.py --rule data/processed/rule_all.jsonl`（融合是确定性的，结果相同）即可。`results/graph_quality.json`、`results/graph_quality_llm.json` 为已验证的两张图结果。

### 7.4 脚本清单

| 脚本 | 作用 |
|---|---|
| `kg_common.py` | 公共库：TuGraph REST 客户端、OpenAI 兼容 LLM 客户端、NameNormalizer、读写与文本工具 |
| `test_connection.py` | TuGraph REST/Bolt 连接与图统计测试（口令脱敏） |
| `preprocess.py` / `make_lexicon.py` | 对话清洗与采样 / 生成四类医学词典 |
| `extract_rule.py` / `extract_llm.py` | 规则抽取 / 大模型抽取 + 符号校验 |
| `init_schema.py` / `build_kg.py` | 建 Schema / 融合、导出 CSV、逐条入图 |
| `verify_quality.py` | 图数据库与本地一致性检查、六维质量评分、标准 Cypher 验证 |
| `build_testset.py` | 生成 150 条 Text2Cypher 测试集及标准答案 |
| `text2cypher.py` / `qa_cli.py` | 规则与大模型两种生成方法、安全校验、执行、NL 回答 / 交互式 CLI |
| `eval_extraction.py` / `eval_text2cypher.py` / `report_tables.py` | 抽取评测 / 问答评测 / 汇总表格 |
| `compare_graphs.py` | 汇总“用/不用大模型”建图对比（局部融合 + 远端两张图） |
| `make_terminal_shot.py` | 把终端输出渲染为 PNG 截图 |

---

## 8. 截图说明

| 截图 | 内容 |
|---|---|
| ![](docs/screenshots/01-login.png) | TuGraph Web 控制台登录页（远端 `:7070`），账号 `admin`，口令本地输入不落盘 |
| ![](docs/screenshots/02-home.png) | 登录后的图项目列表，可见本次实验图 `medical_kg_cn`（4 类点 338、4 类边 1368） |
| ![](docs/screenshots/03-query-result.png) | 在 TuGraph Web 控制台对 `medical_kg_cn` 执行 Cypher 的查询结果（症状及 `source` 证据对话 id） |
| ![](docs/screenshots/04-terminal-connection.png) | `python3 scripts/test_connection.py`：REST 登录、图列表、节点/关系计数、Bolt 7687 校验成功；口令以 `***` 脱敏 |
| ![](docs/screenshots/05-qa-rule.png) | 规则方法交互式问答：问题 → 方法 → Cypher → 图查询结果 → 自然语言回答 |
| ![](docs/screenshots/06-extraction-eval.png) | 抽取评测终端输出：同一 15 篇人工标注下规则 vs 大模型（`llm_sample_100.jsonl`）的实体/关系 P/R/F1 |
| ![](docs/screenshots/07-text2cypher-compare.png) | `report_tables.py --terminal`：四种 Text2Cypher 方法 + 级联的总体/分类型准确率与延迟 |
| ![](docs/screenshots/08-qa-llm.png) | 大模型方法（Schema + few-shot）交互式问答演示 |
| ![](docs/screenshots/09-graph-quality.png) | `verify_quality.py` 输出：一致性检查、六维质量分、语料覆盖 |
| ![](docs/screenshots/10-graph-compare.png) | 仅规则图 vs 规则+大模型图的规模与质量对比 |

---

## 9. 凭据与合规说明

- TuGraph 口令只写在本机 `.env`（权限 600，被 `.gitignore` 忽略）；`.env.example` 只含占位符。仓库代码、评测 JSON、README、截图中**均不出现明文口令**，连接测试仅打印脱敏后的 `password_masked`。
- 本报告不包含任何云 API Key；本地大模型方案无需密钥。
- 若此前曾在任何聊天/文档中以明文传输过该口令，建议在实验结束后修改 TuGraph 口令并同步更新本机 `.env`。
- 图谱内容来自公开学术对话数据集的自动抽取，仅用于课程实验，不构成医疗建议。

---

## 10. 局限与改进

1. **规则法**的瓶颈是语言变体：14 道错题中 12 道因“不舒服/伴发/合并/诱发/几项”等说法不在模板内而误判为无法解析，2 道两跳题把“相关疾病→症状”错绑为直接症状；扩充同义模板或引入句法依存可缓解。
2. **大模型法**（3B Q4 CPU）在 Schema+few-shot 下支持题准确率最高（91.7%），但（a）对图谱覆盖边界无感知，越界题拒答仅 50%；（b）`RELATED_DISEASE` 的“相关疾病”方向在有向语义下易判反（6 题）；（c）多跳组合仍有 25% 错误。级联（规则优先，仅规则无法解析时调用大模型）在离线组合下达到 98.7%，且 92% 的请求不调用模型；线上可再加一个“问题是否超出图谱主题/写操作”的二分类守卫与小模型拒答校准。
3. **大模型抽取**：3B 模型仍会给出语义不严谨的边（如“疾病→手术”），符号校验只能保证类型与原文一致，不能保证临床语义正确，这也是规则+大模型建图差异的主要来源；换更大模型或 API 版本、加 self-consistency 投票可提升。
4. **关系覆盖率**：全量 7241 条对话仅 699 条产生了关系，主要因词典只覆盖常见内科词条、且多数对话无明确关系句式；`V=0.832` 的未覆盖疾病多为仅出现一次的别名。扩充词典和采用 LLM 开放抽取可提升覆盖但需付出精度代价。
5. **质量评估**中 R 维度基于 30 条边的人工抽样（17/30），样本较小；后续可扩大到 100 条以上并做双人标注一致性检验。

---

## 11. 参考资料

- 课程课件《专业综合实践-实验3-医疗知识图谱对话系统》
- Chinese Medical Dialogue Dataset（Toyhom/Chinese-medical-dialogue-data，天池内科样例）
- 参考实现：<https://github.com/qcld000/medical-tugraph-text2cypher>、<https://github.com/mrio2023/comprehensive_activity/tree/main/homework3>（本仓库在其思路上改为对话直接建图、规则/大模型双路线与可复现评测）
- TuGraph 文档：REST API、Cypher 过程 `db.createVertexLabel` / `db.createEdgeLabel` / `db.getVertexSchema`
- Qwen2.5-3B-Instruct、llama.cpp（llama-server OpenAI 兼容接口）
