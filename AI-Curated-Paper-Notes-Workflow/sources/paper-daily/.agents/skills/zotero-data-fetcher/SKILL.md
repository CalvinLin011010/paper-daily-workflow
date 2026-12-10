---
name: zotero-data-fetcher
description: 从 Zotero 条目、附件 key、PDF storage key 或论文标题定位论文，优先复用 llm-for-zotero 的 MinerU 解析缓存并同步到 paper-daily 稳定论文目录；缓存缺失时可回退到本仓库 MinerU MCP/API；目录规则为 paper-daily/<分类>/<年份_会议简称_论文名>/metadata，精读 Markdown 文件命名交给 zotero-analytical-writer；补齐 year/venue 后会安全清理同一 Zotero 条目的旧 unknown-year/unknown-venue 重复目录。用于任何“精读 Zotero 中某篇论文”“同步 Zotero MinerU 缓存”“从 Zotero PDF 生成精读语料”的请求。
---

# Zotero Data Fetcher

## 职责边界

只做定位、同步和原始语料交付。不要翻译、总结或写精读笔记；这些交给 `zotero-analytical-writer`。

物理目录保持稳定的 `<年份_会议简称_论文名>`。不要为了区分模型论文、综述、基准或数据集论文而在 fetcher 阶段加入方法名、综述、基准等说明；这些只体现在 writer 生成的精读 Markdown 文件名中。

## 输入

接受以下任一标识：

- Zotero 父条目 key，例如 `LYAEBCHR`
- Zotero PDF 附件 key / storage key，例如 `YZGEI95F`
- Zotero 附件 internal itemID，例如 `5423`
- 论文标题片段，例如 `Generate What You Prefer`
- 本地 PDF 所在 Zotero storage 目录线索，例如 `<ZOTERO_DIR>\storage\<ATTACHMENT_KEY>`

## 标准流程

如果论文已经在 Zotero 中，推荐使用更友好的单命令入口：

```powershell
py -3 .agents/skills/zotero-data-fetcher/scripts/run_zotero_direct_read.py "<identifier>" --json
```

如果希望自动继续生成笔记草稿，可用：

```powershell
py -3 .agents/skills/zotero-data-fetcher/scripts/run_zotero_direct_read.py "<identifier>" --continue-to-writer --json
```

它会：

- 直接调用 `sync_zotero_mineru.py`
- 把 fetcher 结果归档到 `.agents/runtime/zotero-workflow/direct-read/runs/<timestamp>/`
- 生成可直接交给 `zotero-analytical-writer` 的 writer handoff
- 在启用 `--continue-to-writer` 时继续调用 writer 包装入口，落一份中文精读草稿

在完整工作流里，fetcher 位于：

```text
paper list -> zotero-paper-intake -> zotero-import-bridge -> zotero-data-fetcher -> zotero-analytical-writer
```

调用同步脚本：

```powershell
py -3 .agents/skills/zotero-data-fetcher/scripts/sync_zotero_mineru.py "<identifier>" --json
```

脚本会读取 Zotero 数据库，匹配 llm-for-zotero MinerU 缓存，并将下列固定路径同步到 paperDir：

- `<paperDir>\metadata\mineru\full.md`
- `<paperDir>\metadata\mineru\manifest.json`
- `<paperDir>\metadata\mineru\images\*`
- `<paperDir>\metadata\zotero_source.json`
- `<paperDir>\<原始PDF文件>`

也就是说，writer 应始终从这些固定路径读取，而不是依赖临时运行输出。

同步目标目录为：

```text
paper-daily\<主分类>\<年份_会议简称_论文名>\
```

## 年份与会议补全

- 若 Zotero 已有明确年份和 venue，直接使用并缩写 venue。
- 若 Zotero venue 是完整会议名，例如 `Proceedings of the 32nd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1`，目录名必须缩写为 `KDD`。
- 若年份、会议缺失，或 venue 只有 `arXiv` / preprint 信息，但用户要求正式发表信息，必须先联网检索 Google Scholar、Semantic Scholar、DBLP、ACM DL、OpenReview 或 arXiv 页面补齐，再同步。
- 检索到信息后用参数覆盖；若 Zotero 父条目标题被截断，也可用 `--title` 只覆盖 paper-daily 侧的标题与目录名：

```powershell
py -3 .agents/skills/zotero-data-fetcher/scripts/sync_zotero_mineru.py "<identifier>" --title "<完整标题>" --year 2026 --venue-short KDD --json
```

- 若检索后仍无法确认正式 venue，使用 `arXiv` 或 `unknown-venue`，但要在最终回复里说明。

补齐信息后重跑 fetcher 时，不要手工移动目录；让脚本创建 canonical 目录并执行“重复目录安全清理”。

## 重复目录安全清理

当先用缺省信息创建了 `unknown-year` / `unknown-venue` 目录，后续又通过 `--year` / `--venue-short` 补齐为 canonical 目录时，同步脚本默认尝试清理旧目录。

清理只允许在以下条件同时满足时执行：

- 旧目录位于同一主分类目录下，且目录名包含 `unknown-year` 或 `unknown-venue`。
- 旧目录和新目录的 `metadata\zotero_source.json` 指向同一个 `parentItemKey`、`attachmentKey` 或 `attachmentId`。
- 旧目录顶层只有 fetcher 生成的 `metadata\` 和 PDF。
- 旧目录中没有手写精读 Markdown 或其他未知顶层文件。

脚本会把清理结果写入新目录的 `metadata\zotero_source.json` 的 `cleanup` 字段。若需要保留旧目录人工比对，传入：

```powershell
py -3 .agents/skills/zotero-data-fetcher/scripts/sync_zotero_mineru.py "<identifier>" --no-cleanup-stale-dirs --json
```

如果 `cleanup` 中出现 `skipped`，最终回复必须说明旧目录路径和跳过原因。

## 缓存缺失

如果脚本报告没有 llm-for-zotero MinerU 缓存：

- 稳妥路径：提示用户先在 Zotero 的 llm-for-zotero 插件中对该 PDF 执行 MinerU 解析，然后重跑同步。
- 自动兜底路径：若用户同意或任务要求自动完成，使用：

```powershell
py -3 .agents/skills/zotero-data-fetcher/scripts/sync_zotero_mineru.py "<identifier>" --fallback-mineru --json
```

`--fallback-mineru` 会调用本仓库 `.agents/mcp/mineru_mcp_server.py`，要求 `MINERU_API_TOKEN` 已在当前进程可见。

## llm-for-zotero 缓存映射

llm-for-zotero 的 MinerU 缓存目录名通常是 Zotero PDF 附件的 internal `itemID`，不是 storage key。例如：

```json
{
  "attachmentId": 5423,
  "attachmentKey": "YZGEI95F",
  "parentItemKey": "LYAEBCHR"
}
```

不要把解析结果移动回 Zotero `storage\*`。Zotero 管原始附件，paper-daily 管精读材料，两者通过 `metadata\zotero_source.json` 对齐。

## 输出交付给 Writer

将同步脚本返回的 JSON 作为 `Raw_Data_Buffer` 入口，至少包含：

- `paperDir`
- `metadataDir`
- `mineru.full_md`
- `mineru.image_count`
- `pdfPath`
- `parentItemKey`
- `attachmentKey`
- `attachmentId`
- `title`
- `year`
- `venue`
- `venueShort`
- `doi`
- `authors`
- `zoteroCollections`
- `primaryCategory`
- `cleanup`

Writer 必须优先读取 `mineru.full_md`，再补充 Zotero 批注、`.zotero-ft-cache` 或 PDF 页码。

## 错误处理

- 数据库 locked：若 `_llm_source.json` 足以匹配则继续；否则提示关闭 Zotero 后重试。
- 找不到缓存且未允许 fallback：停止并说明需要先在 Zotero 插件解析，或使用 `--fallback-mineru`。
- 多条标题匹配：列出候选 title / parentItemKey / attachmentKey，让用户选择。
