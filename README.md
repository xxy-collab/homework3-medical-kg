# 医疗知识图谱对话系统 · 实验报告

**专业综合实践 · 实验三**　|　TuGraph + Kùzu + Qwen2.5-3B-Instruct　|　2026 年 12 月

[复现指南](docs/复现指南.md)　·　[验收清单](docs/验收清单.md)　·　[PDF 排版稿（9 页）](output/pdf/医疗知识图谱对话系统-实验报告.pdf)　·　[实验截图](docs/screenshots/v2/)　·　[网页演示下载](#网页演示)

## 四项作业要求与完成情况

点击第一列进入相应章节。每一节都列出作业要求、实现步骤和验证结果。

| 作业要求 | 完成内容与关键结果 | 验证材料 |
|---|---|---|
| [一、环境部署](#一环境部署) | 登录 TuGraph，使用 Python 分别通过 REST 和 Bolt 读回 360 个节点和 680 条边。两种接口各通过 7 项标准查询。 | [管理页](docs/screenshots/v2/tugraph-home.png) · [连接自检](results/v2/connection_test.json) |
| [二、图谱构建](#二图谱构建) | 从 7,644 条问答中保留 7,239 条。抽取并融合 4 类实体和 4 类关系，保留 2,537 条来源索引，按六个维度评估质量。 | [图模型](docs/screenshots/v2/tugraph-schema.png) · [全图读回](results/v2/medical_kg_cn_verify.json) |
| [三、基础 Text2Cypher](#三基础-text2cypher) | 配置模型接口，构造含图结构和示例的提示词。规则与模型均可生成查询，交互终端展示答案、证据与越界拒答。 | [转换代码](scripts/text2cypher.py) · [交互截图](docs/screenshots/v2/cli.png) |
| [四、功能测试与对比](#四功能测试与对比) | 使用 150 题对比基线和提示词。另测 40 题，新规则答对 38 题，Qwen 示例组答对 24 题，实体归一化后答对 31 题。 | [基线复算](results/v2/historical_strict.json) · [消融记录](results/v2/binding.json) |

[结论与局限](#结论与局限)　·　[复现与材料](#附录复现与材料)

---

## 一、环境部署

> 作业要求：部署 TuGraph 并登录管理界面、测试 TuGraph Python 客户端连接。

### 1.1 部署 TuGraph 并登录管理界面

主库为云端 TuGraph 实例：管理页与 REST 共用 7070 端口，Bolt 使用 7687 端口，目标图 `medical_kg_cn`。本地备用的同构实例由 `docker-compose.yml` 启动（镜像 `tugraph/tugraph-runtime-centos7`，映射 7070 / 7687 / 9090）：

```bash
TUGRAPH_PASSWORD='<本地口令>' docker compose up -d
```

**操作步骤**：浏览器打开 `http://<服务器>:7070` → 协议选 `bolt://` → 填写地址、账号 `admin` 与口令 → 登录 → 在「图项目」核对 `medical_kg_cn` 的标签与规模。

| 图 1　管理界面登录（地址、账号、口令已遮盖） | 图 2　图项目列表：`medical_kg_cn` 360 点 / 680 边 |
|---|---|
| [![TuGraph 登录页](docs/screenshots/v2/tugraph-login.png)](docs/screenshots/v2/tugraph-login.png) | [![图项目列表](docs/screenshots/v2/tugraph-home.png)](docs/screenshots/v2/tugraph-home.png) |

截图于 2026-12-30 复核 V2 时拍摄：图项目页显示 4 类节点、360 个节点，4 类关系、680 条边。

### 1.2 测试 TuGraph Python 客户端连接

[连接自检脚本](scripts/test_connection.py) 分别验证两条通道。

- **REST（`TuGraphClient`）**：`POST /login` 取 JWT，之后带 `Authorization: Bearer <jwt>` 向 `/cypher` 提交语句；直连不走系统代理，401 自动重新登录，默认重试 3 次。
- **Bolt（`neo4j` 驱动）**：连 `bolt://<服务器>:7687`，作为独立通道复核图数据。

`scripts/test_connection.py` 将自检固化为五步，一条命令复现：

```bash
python scripts/test_connection.py --out results/v2/connection_test.json
```

1. 读取 `.env` 或环境变量中的 `TUGRAPH_URL`、`TUGRAPH_USER`、`TUGRAPH_PASSWORD`；
2. REST 登录并计时，列出图列表；
3. REST 执行 `RETURN 1`；
4. 统计 `medical_kg_cn` 四类点、四类边的数量；
5. Bolt 执行 `RETURN 1`，并读回点、边总数与 REST 比对。

**实测结果**（`results/v2/connection_test.json`）：REST 登录 96 ms，`RETURN 1` 返回 1；图存在，360 个节点（Disease 115 / Symptom 92 / Drug 105 / Examination 48）、680 条边（HAS_SYMPTOM 338 / USES_DRUG 183 / RECOMMENDS_EXAM 93 / RELATED_DISEASE 66）；Bolt 连接成功，读回 360 点 / 680 边，与 REST 一致。

![图 3　REST 与 Bolt 双通道连接自检输出](docs/screenshots/v2/tugraph-bolt.png)

---

## 二、图谱构建

> 作业要求：准备并清洗医疗 CSV 数据、知识抽取与融合、导入 TuGraph 并验证标准 Cypher、图谱质量评估。

### 2.1 准备并清洗医疗 CSV 数据

语料取自 [Chinese Medical Dialogue Dataset 内科样例](https://github.com/Toyhom/Chinese-medical-dialogue-data)，原始文件为 `data/raw/chinese_medical_dialogue_neike_sample.csv`（按 GB18030 读取，只用 `ask` 与 `answer` 两列）。V2 通过 [rebuild.py](scripts/rebuild.py) 中的 `clean()` 完成清洗。

1. Unicode NFKC 规范化，去掉空白与零宽字符；
2. 问句不足 4 字或回答不足 20 字的记录丢弃（7 条）；
3. 去掉常见标点、统一大小写后按「问答对」去重（398 条）；
4. 用原 CSV 行号生成稳定编号 `neike_00001…`，后续证据都可回查原问答。

| 阶段 | 数量 |
|---|---:|
| 原始问答 | 7,644 |
| 问句 / 回答过短 | 7 |
| 重复问答 | 398 |
| **清洗后保留** | **7,239** |

清洗结果写入 `data/processed/dialogues.jsonl`；条数、过滤原因与原始文件 SHA-256 记在 `results/v2/clean.json`。

### 2.2 知识抽取与融合

**词典。** `scripts/make_lexicon.py` 整理课程常见医学词条，生成 `data/dictionary/lexicon.json`：每个规范名挂若干别名（如「高血压」← 高血压病 / 原发性高血压 / 血压高）。V2 把「胃炎」与「慢性胃炎」、「B 超」与「腹部 B 超」等泛称与特指分开，避免把原文没有的限定强加给实体。

**规则抽取（主图采用）。** [rebuild.py](scripts/rebuild.py) 在问答文本上做最长匹配实体识别（NFKC + 别名归并），再按四类线索词与句式判定关系：

- 正向线索：症状（出现、伴有、表现…）、用药（服用、口服、建议用…）、检查（检查、化验、复查…）、相关疾病（并发、导致、发展为…）；
- 语境限制：多病并列时只连相邻疾病与候选，单病叙述允许连续列举；过滤疑问句、否定窗口（「不能、未见、无明显、没再次出现」等）与跨句误配；只从患者陈述补充症状关联；
- 去重合并：按（起点, 关系, 终点）去重，支持数 `support` = 不同问答编号数。

**大模型抽取对照。** `scripts/extract_llm.py` 用同一批 100 条问答让 Qwen 输出 JSON 三元组（后处理校验实体必须在原文出现、类型白名单、证据回溯），89/100 条可直接解析。规则、模型、开放融合、词典约束融合分别得到 68、223、268、84 条边；约束融合的 84 条中两种方法共同识别 23 条。模型路线噪声较大，因此**主图只采用规则抽取**，避免把模型补全的内容当作已核验事实。

**融合与证据。** V2 以「类型 + 规范名」为主键合并节点，输出 [nodes.csv](results/v2/nodes.csv) 与 [edges.csv](results/v2/edges.csv)。每条边保留代表问答 `qa_id`、证据片段 `evidence`、语境 `scope`、抽取方法 `method`、支持问答数 `support`；V2 另存 `source_refs`（格式 `qa_id:field:start:end`，左闭右开），可定位全部 2,537 条来源。

| 实体类型 | 数量 | 关系类型 | 方向 | 数量 |
|---|---:|---|---|---:|
| Disease 疾病 | 115 | HAS_SYMPTOM | 疾病 → 症状 | 338 |
| Symptom 症状 | 92 | USES_DRUG | 疾病 → 药物 | 183 |
| Drug 药物 | 105 | RECOMMENDS_EXAM | 疾病 → 检查 | 93 |
| Examination 检查 | 48 | RELATED_DISEASE | 疾病 → 相关疾病 | 66 |
| **合计** | **360** | | | **680** |

例：`neike_01766` 的「糖尿病典型症状为多饮、多食、多尿、消瘦、疲乏无力」支持「糖尿病 → 多饮」等关系；「糖尿病 → 多饮」共有 28 条问答支持。

**抽取质量对照**（15 条参考标注，`results/extraction_eval_*.json`、`results/v2/gold_eval.json`）：

| 方法 | 实体 F1 | 关系精确率 | 关系召回率 | 关系 F1 |
|---|---:|---:|---:|---:|
| 原规则 | 0.981 | 0.933 | 0.933 | 0.933 |
| 原模型（Qwen） | 0.603 | 0.214 | 0.400 | 0.279 |
| 新版规则（直接匹配新词表） | 0.933 | 0.923 | 0.800 | 0.857 |
| 新版规则（投影回旧词表） | 0.981 | 1.000 | 0.867 | 0.929 |

### 2.3 导入 TuGraph 并验证标准 Cypher

**建 Schema。** `scripts/init_schema.py` 通过 `CALL db.createVertexLabel` / `CALL db.createEdgeLabel` 建 4 类点（主键 `name`，属性 `mention_count`、`description`）与 4 类有向边（属性 `qa_id`、`evidence`、`scope`、`method`、`support`、`source_refs`），建完读回 Schema 确认。

![图 4　图构建 → 模型定义：4 类点与 4 类有向边](docs/screenshots/v2/tugraph-schema.png)

**写入。** 使用 `stage_tugraph.py` 的新建模式（同名图存在时立即停止，不会清库）：

```bash
python scripts/stage_tugraph.py --create-new medical_kg_cn --ask-password
```

脚本逐条 `MERGE` 写入 360 个节点与 680 条边（`scripts/build_kg.py::import_graph`）。

**读回与标准 Cypher 验证。** 写入后在同一脚本的校验模式下，用 REST 与 Bolt 分别读回全部节点名、`mention_count`、关系方向与属性，与本地 CSV / JSONL 逐项比对，并各执行 7 项标准查询：

```bash
python scripts/stage_tugraph.py --verify medical_kg_cn --ask-password
```

| 7 项标准查询 | 结果 |
|---|---|
| 高血压有哪些症状；哪些疾病出现头晕；糖尿病常用药；乙肝需做哪些检查；高血压相关疾病 | 均与本地 Kùzu 一致 |
| 乙肝 → 症状（带 `qa_id`、`evidence` 溯源） | 一致 |
| 节点 / 关系总量 | 360 / 680 |

校验结果（`results/v2/medical_kg_cn_verify.json`）：REST 与 Bolt 读回的节点、边、2,537 条来源索引全部与本地一致（`all_fields_match: true`）；两种接口各 7 项标准查询全部通过；另经 Bolt 重放 V2 新规则在 150 题回归集、40 题补充集中实际执行的 **132 条 + 20 条 = 152 条**查询，结果全部与本地一致。

**在控制台核对证据与子图。** 进入「图查询 → 语句查询」，运行下句后把结果区切到「表格文本」，可看到高血压 12 条症状关联的前 8 条及其来源编号与证据片段（图 5）：

```cypher
MATCH (d:Disease {name:'高血压'})-[r:HAS_SYMPTOM]->(s:Symptom)
RETURN s.name AS symptom, r.qa_id AS source, r.evidence AS evidence LIMIT 8
```

进入「图分析 → 语句查询」运行下句，直接返回节点和边，绘出以高血压为中心的 12 条症状关联子图（图 6）：

```cypher
MATCH (d:Disease {name:'高血压'})-[r:HAS_SYMPTOM]->(s:Symptom) RETURN d, r, s LIMIT 20
```

| 图 5　语句查询：症状、问答编号与证据片段 | 图 6　图分析：高血压症状子图（12 条） |
|---|---|
| [![属性列查询](docs/screenshots/v2/tugraph-query.png)](docs/screenshots/v2/tugraph-query.png) | [![高血压子图](docs/screenshots/v2/tugraph-graph.png)](docs/screenshots/v2/tugraph-graph.png) |

> 说明：`RETURN d, r, s` 在「图查询」的表格里会显示为整段 JSON，不便阅读，因此核对证据用属性列查询，看图用「图分析」。

### 2.4 图谱质量评估

结合[图谱统计](results/v2/graph.json)、[自动测试](scripts/test_v2.py)、[抽样复核](results/v2/review.json)和[远端读回](results/v2/medical_kg_cn_verify.json)，从六个维度核查 V2。

| 维度 | 检查方式 | 结果 |
|---|---|---|
| 结构 | 按标签读回四类节点、四类边，核对点边数与本地 CSV | 360 / 680，全部一致 |
| 证据 | 统计有多条独立问答支持的边 | 273 条 |
| 规范 | 重复三元组、自环、类型约束 | 0 重复、0 自环 |
| 关系 | 每类分层抽 8 条，共 64 条，AI 复核原句是否支持该关系 | 12/32 → 27/32（V1 → V2） |
| 溯源 | 2,537 条 `source_refs` 按 `qa_id:field:start:end` 回查文本 | 全部命中 |
| 覆盖 | 有出边的疾病、孤立节点 | 76/115 个疾病有出边，100 个孤立节点 |

**取舍说明**：AI 复核只判断「原句是否支持关系」，未经两名标注员独立核验；V2 收紧了否定、疑问与跨句过滤，抽查支持度上升，但对照 15 条参考标注时召回率由 0.933 降到 0.800——旧版 30 条标注中 13 个负例过滤掉 11 个，17 个正例也损失了 6 个。过滤噪声与保留真实关联需要权衡。明细见 `data/annotations/ai_review_64.csv`、`results/v2/graph.json`。

---

## 三、基础 Text2Cypher

> 作业要求：配置大模型 API 接口、实现 Prompt 构造与生成模块、实现自然语言到 Cypher 的基础转换、交互式问答系统。

### 3.1 配置大模型 API 接口

统一走 OpenAI 兼容的 `/chat/completions` 接口，配置放在 `.env`（已列入 `.gitignore`，仓库只提交 `.env.example`）：

```ini
LLM_BASE_URL=http://127.0.0.1:8080/v1   # 本地 llama-server；课程推荐 DashScope 兼容地址
LLM_MODEL=qwen2.5-3b-instruct           # 或 qwen-plus
LLM_API_KEY=                            # 本地服务可留空
```

`scripts/kg_common.py` 的 `LLMClient` 负责请求、超时、重试与用量统计（本地地址自动绕过系统代理），支持两种后端：本地 `llama-server`（Qwen2.5-3B-Instruct）或 `llama-cpp-python` 直接加载 GGUF，也可切换 DashScope `qwen-plus`。补充实验的推理设置为温度 0、上下文 3,072、4 线程、最大生成 128 token；三组各 35 次实际推理（每组另 5 题被空白、长度或写入拦截规则提前拒绝）：

```bash
python scripts/qa_cli.py --local --gguf models/qwen3b.gguf --method llm_schema_fewshot --bind-names
```

### 3.2 实现 Prompt 构造与生成模块

`scripts/text2cypher.py` 负责 Prompt 构造、生成与后处理三段：

1. **公共规则**：只输出一条以 `MATCH` 开头的只读 Cypher，不要解释与代码块；只允许 `MATCH / WHERE / RETURN / WITH / ORDER BY / LIMIT / DISTINCT / COUNT / AS`；禁止 `CREATE / MERGE / SET / DELETE / REMOVE / DROP / CALL / LOAD CSV`；列表统一 `RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50`，计数 `RETURN count(x) AS answer`；超出图谱范围或写操作只输出 `UNSUPPORTED`。
2. **Schema 感知**：`read_graph_schema()` 通过 `CALL db.getVertexSchema / db.getEdgeSchema` 实时读取点标签、边标签、端点约束与属性，`schema_text()` 拼成「节点标签（属性）→ 有向关系（起点 → 终点）→ 属性说明」；换图后无需改 Prompt。
3. **少样本示例**：13 条示例覆盖正反问法、计数、共同症状交集、两跳，以及科室、删除节点两类应拒答，要求模型严格模仿方向、命名与返回格式。

**生成后处理**：`clean_cypher()` 去掉 Markdown 围栏与说明文字；`is_readonly()` 再做本地安全校验（禁止多语句、注释、写关键字、`$` 参数、非 `MATCH/WITH` 开头、缺少 `RETURN`、超过 1500 字符），不通过即计为拒答或失败，只有通过校验的语句才在图上执行。

### 3.3 实现自然语言到 Cypher 的基础转换

两条路线共用「生成 → 只读校验 → 执行 → 结果归一化 → 自然语言回答 + 证据」流水线：

- **规则路线**（`rule_generate`）：`GraphVocab` 用图内实体 + 词典别名做最长匹配实体链接；按线索词识别目标关系（症状 / 药物 / 检查 / 相关疾病）、计数词、共同症状交集、两跳意图；命中 `UNSUPPORTED_TOPICS`（科室、费用、饮食、传染、根治等）直接拒答；其余编译为固定模板。实体未命中时不猜测。
- **大模型路线**（`llm_generate`）：`llm_no_schema`（只说明有四类实体）、`llm_schema`（+ 实时 Schema）、`llm_schema_fewshot`（+ Schema + 13 示例）。

**答案与证据**：列表答案按去重集合比较、计数按整数比较、拒答单列；`verbalize()` 生成中文回答与「仅供课堂实验参考」提示；每条回答附 `proof`（返回实体对应的 `qa_id` 与证据原文），见 `results/v2/proofs.json`。以 T126「肝硬化的并发症一般会出现哪些症状？」为例，两跳查询为：

```cypher
MATCH (d:Disease {name:"肝硬化"})-[:RELATED_DISEASE]->(m:Disease)
      -[:HAS_SYMPTOM]->(x:Symptom)
RETURN DISTINCT x.name AS answer ORDER BY answer LIMIT 50
```

在 V2 上返回 15 个去重实体。`RELATED_DISEASE` 只表示语料中的疾病关联，不等同于医学上的并发症，逐项核对时需要同时展开中间疾病与两条边的来源。

**实体归一化**：模型把「血压高」写成「高血压」才能命中节点。`--bind-names` 按实体类型把模型查询中的别名替换为图内规范名（同一算法见 `scripts/bind_entities.py`），这是模型路线得分提升最大的单点改动（见 4.4）。

### 3.4 交互式问答系统

`scripts/qa_cli.py` 为命令行交互入口：指定 `--local` 后从 V2 CSV 装载本地内存图（Kùzu），不接触远端库；`--method` 可选 `rule / llm_no_schema / llm_schema / llm_schema_fewshot`：

```bash
python scripts/qa_cli.py --local
# 问题：糖尿病的症状有哪些？   → 生成 Cypher，返回 18 个症状、中文回答与 5 组证据
# 问题：高血压应该挂哪个科室？ → 拒答：问题超出图谱覆盖范围
```

![图 7　交互问答：生成 Cypher、查询结果、自然语言回答、证据回查与越界拒答](docs/screenshots/v2/cli.png)

---

## 四、功能测试与对比

> 作业要求：Schema 感知、建立 Text2Cypher 测试集、开展基线对比和消融实验。

### 4.1 测试集与评分口径

- **150 题回归集**（`data/testset/text2cypher_testset.json`，沿用原版）：132 道图内题（正向 52、反向 44、计数 12、共同症状 8、双症状查病 8、两跳 8）+ 18 道越界或写操作题；
- **40 题补充集**（`results/v2/extra_cases.json`）：22 道图内题（同义改写 8、格式扰动 8、多跳改写 6）+ 18 道应拒答题（模糊输入 8、异常或越界 10）。

**评分**：列表题比较去重集合，计数题比较整数；拒答题只有**明确拒答**才算对，生成非法语句被拦截、空结果都不算成功拒答。原实验把部分格式错误计成了拒答成功，本次逐题严格复算，同时保留「原计分 / 严格计分」两列。

### 4.2 Schema 感知

三组模型只改 system prompt：无 Schema（仅说明有疾病、症状、药物、检查）→ 有 Schema（增加实时读出的标签、方向、属性）→ Schema + 13 条示例。同模型（Qwen2.5-3B-Instruct Q4_K_M，温度 0）、同题目逐题推理。

**150 题回归集（对历史 V1 输出严格复算）：**

| 方法 | 原计分 /150 | 严格计分 /150 | 图内正确 /132 | 明确拒答 /18 | 中位耗时 |
|---|---:|---:|---:|---:|---:|
| 规则（无模型） | 136 | 136 | 118 | 18 | 0.033 s |
| 大模型 · 无 Schema | 10 | 8 | 2 | 6 | 1.769 s |
| 大模型 · 有 Schema | 19 | 8 | 4 | 4 | 2.425 s |
| 大模型 · Schema + 示例 | 130 | 130 | 121 | 9 | 3.045 s |

（逐题记录：`results/v2/historical_strict.json`、`results/v2/strict_*.jsonl`）

**结论**：只加 Schema 没有提升（8/150），模型仍写不对标签名与属性名；示例同时给出方向、命名与输出格式，分数升到 130/150。T133 题干与提示词示例原文相同，剔除该题后依次为 135、8、7、130（分母 149）。

### 4.3 基线对比

**40 题补充集（三组模型各 35 次真实推理，温度 0）：**

| 方法 | 同义改写 /8 | 格式扰动 /8 | 模糊输入 /8 | 异常或越界 /10 | 多跳改写 /6 | 合计 /40 | 中位耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 大模型 · 无 Schema | 1 | 0 | 2 | 8 | 0 | 11 | 4.027 s |
| 大模型 · 有 Schema | 0 | 0 | 0 | 8 | 0 | 8 | 3.267 s |
| 大模型 · Schema + 示例 | 3 | 6 | 2 | 8 | 5 | 24 | 2.828 s |
| 同批输出 + 实体归一化 | 8 | 8 | 2 | 8 | 5 | **31** | 未重跑推理 |
| 新规则 | 6 | 8 | 8 | 10 | 6 | **38** | 0.264 ms |

说明：同义改写、格式扰动、多跳改写为图内问答，按集合比对；模糊输入、异常或越界为应拒答题，答对指正确拒答。逐题记录：`results/v2/fresh_llm_*.jsonl`、`binding.jsonl`、`extra_predictions.jsonl`。

**V2 本地回归**（`results/v2/benchmark.json`、`paths.json`）：同一张 V2 图，旧规则输出重放匹配 137/150，新规则 150/150；按有向关系序列、实体约束与计数标记逐题检查路径，旧规则 118/132，新规则 132/132。新规则生成 + 执行的中位耗时 0.544 ms、P95 1.048 ms（本地内存图，不含建图与证据回查）；125 道有非空或非零返回的题均检出了来源。

### 4.4 消融实验与错误分析

| 消融项 | 对比 | 变化 |
|---|---|---|
| Schema 感知 | 无 Schema 11/40 → 有 Schema 8/40 | **-3**，只给 Schema 无收益 |
| 少样本示例 | 有 Schema 8/40 → Schema + 13 示例 24/40 | **+16**，格式扰动 0→6、多跳 0→5 |
| 实体归一化 | 示例组 24/40 → 固定输出绑定规范名 31/40 | **+7**（同义 +5、格式 +2） |
| 拒答与安全 | 越界题 8/10 左右，写操作全部被拦 | `is_readonly()` + 关键词 + `UNSUPPORTED` 三层 |
| 抽取侧否定过滤 | 64 条抽查支持度 12/32 → 27/32；15 条标注关系召回率 0.933 → 0.800 | 去噪与召回存在权衡 |

**错误分析**：实体归一化把 5 道别名题（「血压高有哪些不舒服」等）和 2 道空格扰动题救回，但模糊输入仍只对 2/8（如「头疼」「这个病的症状？」），说明归一化解决不了意图歧义；新规则漏掉「得了肺炎会出现哪些信号」「患上感冒以后会是什么感觉」两句口语表达，是规则模板后续要补的口语模式。

![图 8　一键复核输出：清洗、建图、标准查询、打分与补充测试摘要](docs/screenshots/v2/run.png)

---

## 结论与局限

1. **图谱**：V2 在 7,239 条问答上得到 360 个实体、680 条关系、2,537 条来源索引；云端 `medical_kg_cn` 经 REST 与 Bolt 双通道读回、7 项标准查询与 152 次跨引擎重放，与本地逐字段一致。
2. **问答**：补充集上规则路线 38/40；3B 模型「Schema + 示例」24/40，叠加实体归一化 31/40——小模型的主要瓶颈是实体名对齐与输出格式，而非 Cypher 语法；程序通过只读校验和越界拒答拦截写入请求。
3. **局限**：关系语义来自语料陈述，未经独立医学复核；AI 抽查只衡量原句支持度；150 题回归集参与过规则调试，150/150 只说明未引入回归，不代表泛化成绩。

---

## 附录、复现与材料

### 网页演示

单文件离线页（固定实验结果，无需数据库与网络），下载后用浏览器打开：**[医疗知识图谱-离线演示.html](output/医疗知识图谱-离线演示.html)**（在打开的 GitHub 页面点 Raw / 下载按钮保存）。

### 本地运行（Python 3.12）

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/test_v2.py                         # 9 组自动测试
python scripts/qa_cli.py --local -q "血压高有哪些不舒服"
python scripts/local_run.py                       # 一键重跑清洗、建图、评测并刷新结果
```

### 材料索引

| 内容 | 入口 |
|---|---|
| 操作与复现步骤 | [docs/复现指南.md](docs/复现指南.md) |
| 逐项验收对照 | [docs/验收清单.md](docs/验收清单.md) |
| 截图 | [docs/screenshots/v2/](docs/screenshots/v2/)（V2 控制台、终端、问答）、[docs/screenshots/](docs/screenshots/)（V1）、[v1 终端存档](docs/screenshots/v1/) |
| 核心记录 | [graph.json](results/v2/graph.json)、[clean.json](results/v2/clean.json)、[connection_test.json](results/v2/connection_test.json)、[medical_kg_cn_verify.json](results/v2/medical_kg_cn_verify.json)、[historical_strict.json](results/v2/historical_strict.json)、[binding.json](results/v2/binding.json)、[benchmark.json](results/v2/benchmark.json) |
| 数据 | [data/](data/)（原始 CSV、处理结果、词典、标注、测试集） |
| 代码 | [scripts/](scripts/)（清洗、抽取、建图、Text2Cypher、评测）· [tests/](tests/) |
| 报告 | [PDF 排版稿（9 页）](output/pdf/医疗知识图谱对话系统-实验报告.pdf) · [排版源文件](docs/report.html) |

数据仅用于课程实验；图中的关系与问答回答均由语料自动抽取，未经医学核验。
