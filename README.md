# 专业综合实践 · 作业三

## 医疗知识图谱对话系统

**[阅读 Markdown 实验报告](作业三/实验报告.md)**　·　[查看 9 页 PDF](作业三/output/pdf/医疗知识图谱对话系统-实验报告.pdf)　·　[下载本次完整作业 ZIP](https://github.com/xxy-collab/homework3-medical-kg/raw/refs/heads/main/homework3-medical-kg-v2.zip)

本次提交的源码、数据、截图和报告集中在 **[作业三](作业三/)** 文件夹。图谱从 7,239 条内科问答中提取了 360 个节点、680 条有向关系，保留 2,537 条来源记录。使用 TuGraph 的 REST 与 Bolt 接口分别读回全图，另有 152 次查询的结果与本地一致。

[![系统概览](作业三/docs/screenshots/v2/overview.png)](作业三/实验报告.md)

### 快速查看

| 想查看的内容 | 入口 |
|---|---|
| 云端图谱、关系模型和查询截图 | [TuGraph 管理页](作业三/docs/screenshots/v2/tugraph-home.png) · [模型定义](作业三/docs/screenshots/v2/tugraph-schema.png) · [症状子图](作业三/docs/screenshots/v2/tugraph-graph.png) · [完整截图](作业三/docs/screenshots/) |
| 导入是否完整 | [全图读回结果](作业三/results/v2/medical_kg_cn_verify.json) · [REST 与 Bolt 自检](作业三/results/v2/connection_test.json) |
| 可视化交互 | [下载单文件离线演示](https://github.com/xxy-collab/homework3-medical-kg/raw/refs/heads/main/%E4%BD%9C%E4%B8%9A%E4%B8%89/output/%E5%8C%BB%E7%96%97%E7%9F%A5%E8%AF%86%E5%9B%BE%E8%B0%B1-%E7%A6%BB%E7%BA%BF%E6%BC%94%E7%A4%BA.html)，保存后用浏览器打开 |
| 代码和实验数据 | [源码](作业三/scripts/) · [数据](作业三/data/) · [逐题结果](作业三/results/v2/) · [复现步骤](作业三/docs/复现指南.md) |

演示使用固定实验结果，不需要数据库账号。自由提问和复现实验请在 `作业三/` 目录内按指南操作。全部内容仅用于课程实验。

根目录原有的代码及数据对应 [V1 历史实验](https://github.com/xxy-collab/homework3-medical-kg/tree/042380ef3743995b6e297cfeb70551cffa04f5b4)，保留供版本对照。
