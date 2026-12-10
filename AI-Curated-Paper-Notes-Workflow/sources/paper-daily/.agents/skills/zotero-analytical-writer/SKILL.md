---
name: zotero-analytical-writer
description: 接收 zotero-data-fetcher 同步出的 paperDir、metadata/mineru/full.md、zotero_source.json 和 PDF，基于原文证据生成中文论文精读笔记；按论文工作类型命名精读 Markdown 文件，严格使用当前 Obsidian 模板、Zotero 链接、图片/公式证据和 frontmatter 字段校验。用于 Zotero 论文精读写作阶段。
---

# Zotero Analytical Writer

## 输入契约

如果你已经拿到了 `writerHandoff`，推荐使用单命令包装入口：

```powershell
py -3 .agents/skills/zotero-analytical-writer/scripts/run_writer_handoff.py --handoff-file handoff.json --json
```

这个入口会：

- 消费 `writerHandoff`
- 在 `paperDir` 下生成一份可继续完善的中文精读草稿
- 把 writer 运行结果归档到 `.agents/runtime/zotero-workflow/writer/runs/<timestamp>/`

在完整工作流里，writer 位于：

```text
paper list -> zotero-paper-intake -> zotero-import-bridge -> zotero-data-fetcher -> zotero-analytical-writer
```

必须从 `zotero-data-fetcher` 的 JSON 开始，至少读取：

- `paperDir`
- `mineru.full_md`
- `pdfPath`
- `metadataDir`
- `title`
- `year`
- `venue`
- `doi`
- `authors`
- `parentItemKey`
- `attachmentKey`
- `zoteroCollections`
- `primaryCategory`
- `cleanup`

优先读取：

```text
<paperDir>\metadata\mineru\full.md
<paperDir>\metadata\mineru\manifest.json
<paperDir>\metadata\zotero_source.json
```

## 写入位置

笔记写入：

```text
<paperDir>\<精读笔记文件名>.md
```

原始 PDF 保持在 `<paperDir>\`，MinerU 产物保持在 `<paperDir>\metadata\mineru\`。不要把 `full.md` 当作最终笔记，也不要覆盖 Zotero 插件缓存。

## 精读笔记文件命名

只修改精读 Markdown 文件名，不修改 `zotero-data-fetcher` 已创建的物理目录名。物理目录继续保持稳定的 `<年份_会议简称_论文名>`，避免大规模移动目录和修复链接。

若 fetcher 因补齐 `year` / `venueShort` 创建了新的 canonical 目录，并在 JSON 的 `cleanup` 字段中记录了旧 `unknown-year` / `unknown-venue` 目录删除结果，writer 只使用当前 `paperDir` 写笔记。writer 不自行删除目录；如果 `cleanup` 有 `skipped`，最终回复提示用户该旧目录需要人工检查。

生成 `<精读笔记文件名>` 时使用 `year`、`venueShort` 和论文标题：

- 模型优化、模型设计、算法/框架/方法论文：`年份_会议简称_方法名_论文名.md`。
- 综述、survey、review、overview：`年份_会议简称_综述_论文名.md`。
- benchmark / benchmark suite：`年份_会议简称_基准_论文名.md`。
- dataset / corpus / 数据集论文：`年份_会议简称_数据集_论文名.md`。
- 纯理论或基础生成建模等方法论论文：`年份_会议简称_理论_论文名.md`，但如果标题已有明确方法名，可按方法论文处理。
- 实证分析、诊断分析、position、经验研究：`年份_会议简称_实证_论文名.md` 或 `年份_会议简称_分析_论文名.md`。
- 无法可靠判断类型时：`年份_会议简称_论文名.md`，不要硬编方法名。

方法名优先级：

1. 用户在任务中明确给出的模型/方法名。
2. 论文标题冒号前的名称，例如 `ScoreRec: ...`、`HyperGOOD: ...`。
3. 标题开头的高置信 acronym / camelCase / 含数字名称，例如 `InfoDCL ...`、`negMIX ...`。
4. 原文摘要或 introduction 中的 “we propose/present/introduce X”。

若方法名只是通用词，如 `Flow Matching`、`Energy-based`、`Graph Neural Network`，不要当成专属方法名；应改用 `理论`、`分析` 或保持无说明版本。文件名需用 `_` 分隔前缀字段，并清除 Windows 不允许的字符 `< > : " / \ | ? *`。

若 `<paperDir>` 内已有旧命名笔记，例如 `<论文名>.md` 或 `年份_会议简称_论文名.md`：

- 新文件名不存在时，优先把旧笔记重命名为新文件名后继续更新，避免同一论文出现两份精读笔记。
- 新旧文件名都存在时，更新新文件名对应的笔记，并在最终回复提示用户检查旧文件是否为重复版本。
- 文件名过长时，保留 `年份_会议简称_{说明}` 前缀，并将论文名截断到可读的短标题。

## Frontmatter

使用 `./11-模板/论文精读模板.md` 的字段，并补充 Zotero/MinerU 溯源字段：

```yaml
zotero_key: "<parentItemKey>"
attachment_key: "<attachmentKey>"
doi: "<doi>"
source: "<venue>"
venue_short: "<venueShort>"
year: "<year>"
category: "<primaryCategory>"
zotero_collections:
  - "<full collection path>"
mineru_full_md: "metadata/mineru/full.md"
status: "analyzed"
```

若 `year` 为 `unknown-year`、`venue_short` 为 `unknown-venue`，或 Zotero 只有 arXiv/preprint 信息但论文可能已经正式发表，必须先联网检索 Google Scholar、Semantic Scholar、DBLP、ACM DL、OpenReview 或 arXiv 页面补齐。补齐后应重跑 fetcher 并使用 `--year` / `--venue-short`，不要在 writer 阶段手工制造不一致目录。

概括字段必须中文、短句、经过提炼，不能复制摘要：

- `theme`：核心研究问题。
- `study_area`：研究对象/样本范围；推荐系统论文可写任务域和数据范围。
- `data_source`：数据集/平台/时间跨度，不写作者单位。
- `methodology`：具体模型、框架或识别策略。
- `core_variable`：关键变量、指标、交互矩阵、损失项等。
- `key_finding`：最重要结论。
- `relevance`：对用户研究的具体启发。

## 证据优先写法

1. 每个关键方法判断都要能回到 `full.md` 的章节、图表或公式。
2. 每个主要实验结论必须包含原文依据，优先写为：

```markdown
- **原文依据**：...[PDF 第 X 页](zotero://open-pdf/library/items/<attachmentKey>?page=X)
```

3. 若 MinerU `full.md` 图片路径为 `images/...`，在最终笔记中优先改成 Obsidian 可解析的相对/附件引用；必要时保留 PDF 页嵌入：

```markdown
![[论文PDF文件名.pdf#page=3|800]]
```

4. 不要把作者邮箱、单位地址、版权声明、基金号、ACM 页眉页脚写入分析正文。

## 精读结构

按模板组织，但可根据论文内容增删：

1. 基本信息
2. 一句话摘要
3. 摘要重构
4. 研究对象
5. 研究方法
6. 核心公式/机制
7. 数据来源
8. 实验设计与结果
9. 研究结论
10. 我的判断
11. 可追问问题

对于 ML/推荐系统论文，重点补充：

- task setting：序列推荐、协同过滤、多模态推荐等。
- input/output：用户历史、item 序列、implicit feedback、side information。
- model pipeline：模块、训练目标、采样/推理流程。
- datasets/metrics/baselines：必须从实验章节提取。
- ablation：只写原文有证据的消融。

## 公式处理

- 只保留可读、上下文明确的公式。
- 如果 MinerU 公式明显乱码、只剩孤立符号或短残片，不要强行解释。
- 若公式无效，删除对应的“公式拆解/符号含义”子块。
- 复杂公式可以标注“需回 PDF 核对”，但不能凭空补全。

## 终检

保存前检查：

1. frontmatter YAML 可解析，字符串含冒号时加引号。
2. `zotero://select/library/items/<parentItemKey>` 和 `zotero://open-pdf/library/items/<attachmentKey>` 有效。
3. `mineru_full_md` 指向存在的文件。
4. 所有 `$` / `$$` 成对闭合。
5. 没有大段英文原文堆叠；引用只保留必要短句。
6. 新增笔记后刷新根目录索引：
   - `文献索引.md`
   - `研究主题索引.md`
   - `研究方法索引.md`
   - `字段补全检查.md`

