# 医疗知识图谱对话系统

专业综合实践 · 作业三　|　TuGraph 云端验证版

**[阅读 Markdown 实验报告](实验报告.md)**　·　[查看 PDF](output/pdf/医疗知识图谱对话系统-实验报告.pdf)　·　[复现指南](docs/复现指南.md)　·　[实验截图](docs/screenshots/v2/)

从 7,239 条清洗后的内科问答构建图谱，将中文问题转换成 Cypher，并用问答编号、原文片段和字符位置追溯关系。数据仅供课程实验。

![医疗知识图谱系统概览](docs/screenshots/v2/overview.png)

## 查看演示

下载后双击 [医疗知识图谱-离线演示.html](output/医疗知识图谱-离线演示.html)。六个页面使用本地数据，浏览时无需登录数据库。GitHub 中的 HTML 文件需先下载再打开。

1. 在实体检索中搜索“糖尿病”，打开关联图，查看关系的支持次数和来源编号。
2. 在问答回放中选择 T126，核对两跳查询，再切换到方法对比查看同题历史结果。
3. 打开实验评测，区分 150 题回归集与 40 题补充集的结果。

## 核查结果

| 检查项 | 实验记录 |
|---|---|
| 360 个节点、680 条关系、2,537 条支持记录 | [图统计](results/v2/graph.json) · [节点](results/v2/nodes.csv) · [关系](results/v2/edges.csv) · [全部来源](results/v2/sources.jsonl) |
| REST 与 Bolt 各通过 7 项检查，152 次重放结果一致 | [连接记录](results/v2/connection_test.json) · [全图读回](results/v2/medical_kg_cn_verify.json) |
| 补充集规则 38/40，Qwen 示例组经实体归一化后 31/40 | [逐题记录](results/v2/extra_predictions.jsonl) · [模型对照](results/v2/binding.json) |

## 本地运行

在本目录执行以下命令。直接体验问答只需要 Python 依赖和已保存的 V2 图谱数据。

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/test_v2.py
python scripts/qa_cli.py --local -q "血压高有哪些不舒服"
~~~

从原始数据重建请运行 `python scripts/local_run.py`。完整步骤见[复现指南](docs/复现指南.md)。可选模型权重需单独下载，远端凭据只在需要连接自己的 TuGraph 实例时配置。

[数据及标注](data/) · [源码](scripts/) · [测试](tests/) · [实验输出](results/) · [验收清单](docs/验收清单.md) · [PDF 排版源文件](docs/report.html)
