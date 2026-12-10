# 来源清单

以下文件最初于 2026-12-06 从本地 `paper-daily` 复制，之后更新了部分路径示例、Zotero 默认目录和溯源元数据保存方式。来源路径以 vault 根目录为基准；当前文件位于本资料包的 `sources/paper-daily/`。2026-12-10 已重新核对当前文件的 SHA-256 和字节数，见 [source-manifest.json](source-manifest.json)；其中 `modifiedFromSource` 标明与本地来源文件存在差异的条目。

| 来源相对路径 | 快照 | 用途 |
| --- | --- | --- |
| `.agents/skills/zotero-data-fetcher/SKILL.md` | [SKILL.md](sources/paper-daily/.agents/skills/zotero-data-fetcher/SKILL.md) | 单篇语料定位、缓存同步及交付约定 |
| `.agents/skills/zotero-data-fetcher/scripts/sync_zotero_mineru.py` | [同步脚本](sources/paper-daily/.agents/skills/zotero-data-fetcher/scripts/sync_zotero_mineru.py) | 定位附件、复制材料、保存来源信息 |
| `.agents/skills/zotero-data-fetcher/scripts/run_zotero_direct_read.py` | [单篇包装入口](sources/paper-daily/.agents/skills/zotero-data-fetcher/scripts/run_zotero_direct_read.py) | 归档 fetcher 输出并生成 writer handoff |
| `.agents/skills/zotero-analytical-writer/SKILL.md` | [SKILL.md](sources/paper-daily/.agents/skills/zotero-analytical-writer/SKILL.md) | 精读写作、证据引用及终检要求 |
| `.agents/skills/zotero-analytical-writer/scripts/run_writer_handoff.py` | [草稿包装入口](sources/paper-daily/.agents/skills/zotero-analytical-writer/scripts/run_writer_handoff.py) | 消费 handoff，抽取章节并生成草稿骨架 |
| `.agents/skills/zotero-collection-manager/SKILL.md` | [SKILL.md](sources/paper-daily/.agents/skills/zotero-collection-manager/SKILL.md) | 批量队列、逐篇断点、失败记录和调度 |
| `.agents/mcp/mineru_mcp_server.py` | [MinerU 桥接源码](sources/paper-daily/.agents/mcp/mineru_mcp_server.py) | 缓存缺失时的可选 PDF 解析依赖 |
| `11-模板/论文精读模板.md` | [论文精读模板](sources/paper-daily/11-模板/论文精读模板.md) | frontmatter、研究方法、原文引用和个人判断结构 |

## 整理时参考、未复制的上下文

`.agents/skills/research-workflow-orchestrator/SKILL.md` 用于确认整体流程中“广泛发现—人工筛选—Zotero 入库—核心论文精读—研究记忆—实验—写作”的顺序。本资料包聚焦已有 Zotero 条目的精读，不包含这些上游和下游模块的可运行实现。

## 本次新增说明

本目录的 `README.md`、`workflow.md`、`SOURCES.md`、`source-manifest.json` 及 两套示例目录中的 `README.md` 是本次整理新增的说明文件。它们用于解释源码快照和后续演示安排，不属于原始 skill 或脚本。

没有复制 Zotero 数据库、个人运行日志、批注或 API 凭据。与本参考包 `sources/` 中的代码快照分开，`examples-local-wiki-link/` 另行保存两篇完整论文目录副本，包括各自原有的 PDF、MinerU 解析文件、图表、元数据及代码/数据；仅两份精读笔记的图片引用转换为标准 Markdown 图片语法。
