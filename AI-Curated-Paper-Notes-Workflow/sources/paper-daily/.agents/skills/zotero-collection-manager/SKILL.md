---
name: zotero-collection-manager
description: 批量处理 Zotero collection 下的论文，按条目 key/附件 key 调用 zotero-data-fetcher 同步 llm-for-zotero MinerU 缓存到 paper-daily/<分类>/<年份_会议简称_论文名>/metadata，再调用 zotero-analytical-writer 按论文类型命名并写入精读 Markdown；支持断点续传、失败记录、分类去重、补齐 venue/year 后安全清理旧 unknown 重复目录和索引刷新。用于“批量精读某个 Zotero 分类/collection/文件夹”的请求。
---

# Zotero Collection Manager

## 职责边界

负责批量队列、断点和调度；不要直接解析 PDF 或写长篇分析。单篇语料同步交给 `zotero-data-fetcher`，精读写作交给 `zotero-analytical-writer`。

## 分类策略

物理目录只使用一个稳定主分类，默认取 Zotero collection path 的叶子节点。例如：

```text
2.2 方向：时间序列分析 -> 3.3.2 推荐 -> 序列推荐
```

物理目录使用：

```text
paper-daily\序列推荐\<年份_会议简称_论文名>\
```

不要在批处理阶段为物理目录加入方法名、综述、基准等说明；这些信息只体现在 `zotero-analytical-writer` 生成的精读 Markdown 文件名中。

完整多层 collection path 写入 `metadata\zotero_source.json` 和笔记 frontmatter 的 `zotero_collections`。如果一篇论文属于多个 collection，不复制多份文件；只保留一个 canonical paperDir，用 tags/frontmatter/dataview 表达多分类。

若 Zotero 缺少年份或正式 venue，或 venue 只有 arXiv/preprint 信息，批量执行前先联网检索补齐。可用 Google Scholar、Semantic Scholar、DBLP、ACM DL、OpenReview 或 arXiv。补齐失败时允许使用 `unknown-year` / `unknown-venue`，但日志必须记录。

## 批量流程

1. 定位 Zotero collection：
   - 读取 Zotero 数据目录中的 `zotero.sqlite`（默认位于当前用户主目录下的 `Zotero` 文件夹；也可通过 `--zotero-dir` 指定）。
   - 获取 collection 的完整路径、叶子名称、条目 parent item key。
   - 若数据库 locked，提示关闭 Zotero 后重试；批量任务不要在 locked 状态下硬跑。

2. 读取断点日志：

```text
paper-daily\<主分类>\_ProcessLog_进度记录.md
```

日志行格式：

```markdown
- [x] 2026-06-23 04:00 | success | parentKey=XXXX | attachmentKey=YYYY | paperDir=... | note=...
- [ ] 2026-06-23 04:00 | failed:no_mineru_cache | parentKey=XXXX | attachmentKey=YYYY | Title
```

3. 过滤待处理队列：
   - 跳过 `success`。
   - 默认跳过 `skipped`。
   - 对 `failed:*` 只有在用户明确要求重试时重跑。

4. 对每篇论文串行执行：
   - 调用 `zotero-data-fetcher`：

```powershell
py -3 .agents/skills/zotero-data-fetcher/scripts/sync_zotero_mineru.py "<parentItemKey-or-attachmentKey>" --json
```

   - 如果 fetcher 返回 `unknown-year` 或 `unknown-venue`，先尝试联网补齐；补齐后重跑 fetcher，例如：

```powershell
py -3 .agents/skills/zotero-data-fetcher/scripts/sync_zotero_mineru.py "<key>" --year 2026 --venue-short KDD --json
```

   - 补齐重跑后检查 fetcher JSON 的 `cleanup` 字段。若旧 unknown 目录被 `deleted`，把路径写入日志；若 `skipped`，在最终简报中说明路径和原因。
   - 如果缺少 llm-for-zotero MinerU 缓存，默认记为 `failed:no_mineru_cache`，并提示用户在 Zotero 插件中先解析；若用户允许自动解析，则加 `--fallback-mineru`。
   - 调用 `zotero-analytical-writer`，传入 fetcher JSON；writer 负责按论文类型生成精读 Markdown 文件名。
   - 每处理完一篇立即追加日志，不等批次结束；日志中记录 `paperDir`、最终 Markdown 文件名和 cleanup 结果。

5. 新增笔记后刷新根索引：
   - `文献索引.md`
   - `研究主题索引.md`
   - `研究方法索引.md`
   - `字段补全检查.md`

## 失败分级

- `failed:no_pdf`：Zotero 条目没有可用 PDF。
- `failed:no_mineru_cache`：llm-for-zotero 尚未解析，且未启用 fallback。
- `failed:mineru_api`：fallback MinerU API 失败。
- `failed:writer_validation`：笔记写入后校验未通过。
- `failed:ambiguous_match`：标题匹配多个候选，需要用户选择 key。
- `warning:cleanup_skipped`：canonical 目录已创建，但旧 unknown 目录因安全条件不足未删除。

## 输出简报

批量结束后输出：

- collection 名称和 canonical 主分类。
- 总条目数、跳过数、成功数、失败数。
- 每个失败条目的 parent key、attachment key、原因、下一步建议。
- 新增/更新的 paperDir 列表。
- 被安全删除的旧 unknown 目录，以及未删除的重复目录和跳过原因。
