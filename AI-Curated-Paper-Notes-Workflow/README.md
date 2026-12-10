# 自动化论文精读工作流：本地参考资料

这里整理了我在 `paper-daily` 中使用的论文精读 skills、语料同步脚本和笔记模板，供社区讨论及后续演示参考。整理日期为 2026-12-06，配套建议见 [issue 草稿](../issues/2026-12-06-issues.md)。

这份资料展示的是工作流设计及其现有脚本实现。`sources/` 按来源文件的相对路径组织，部分文件已调整默认路径和溯源元数据保存方式，具体见来源清单。它们仍带有 vault 目录约定，不能把整个目录当作已经配置好的独立安装包。

## 从哪里开始读

- [工作流说明](workflow.md)：单篇处理、批量调度、精读笔记和原文证据之间的关系。
- [来源清单](SOURCES.md)：复制内容、用途及来源路径。
- [机器可读清单](source-manifest.json)：每份快照的相对路径、字节数和 SHA-256。
- [完整本地目录示例](examples-local-wiki-link/README.md)：保留 PDF、MinerU 解析结果、元数据、Zotero 链接及原有代码/数据文件，精读笔记的图片采用 Markdown 引用。
- [GitHub 网页阅读示例](examples-pdf-web-link/README.md)：单独提供标准 Markdown 笔记和图片，页码引用指向公开 PDF。

## 三个核心 skill 的分工

| 阶段 | 资料 | 职责 |
| --- | --- | --- |
| 批量调度 | [zotero-collection-manager](sources/paper-daily/.agents/skills/zotero-collection-manager/SKILL.md) | 读取 collection、维护逐篇进度、跳过已完成条目、记录失败并调度单篇流程 |
| 语料准备 | [zotero-data-fetcher](sources/paper-daily/.agents/skills/zotero-data-fetcher/SKILL.md) | 定位条目和 PDF，优先复用 llm-for-zotero 的 MinerU 缓存，将 PDF、解析材料和来源信息同步到稳定目录 |
| 内容精读 | [zotero-analytical-writer](sources/paper-daily/.agents/skills/zotero-analytical-writer/SKILL.md) | 要求 agent 基于原文写精读笔记，补充图表、公式和主要结论的依据，并按模板检查输出 |

论文已有 Zotero 条目时，可以从单篇语料准备开始；处理整个 collection 时，由 collection manager 调用相同的单篇流程。论文发现和入库发生在这之前，本资料包没有收录检索、intake 和 import bridge 的实现。

## 现有脚本做到了哪一步

技能指令和 Python 包装脚本的能力需要分别理解：

| 文件或约定 | 当前内容 | 使用时需要继续完成的工作 |
| --- | --- | --- |
| `sync_zotero_mineru.py` | 从 Zotero 数据库或缓存来源信息定位附件，复制已有 MinerU 产物，写入 `zotero_source.json`；可按条件清理同一条目的旧 unknown 目录 | 确认元数据、解析内容和 PDF 是否齐全；精读与语义核对由后续步骤完成 |
| `run_zotero_direct_read.py` | 调用同步脚本、归档运行结果、构造 `writerHandoff`；可继续调用 writer 包装入口 | `--continue-to-writer` 只代表继续生成草稿 |
| `run_writer_handoff.py` | 根据少数固定英文章节标题抽取文本并生成笔记骨架，输出 `status: drafted` | agent 仍需理解论文、重写中文分析、逐项补充依据，检查图表和公式，再完成终检 |
| writer 的 `SKILL.md` | 规定完整精读应遵守的写作、证据和终检要求；示例 frontmatter 为 `status: analyzed` | 指令本身不证明某份笔记已经执行了这些检查，也不等于已经人工审阅 |
| collection manager 的 `SKILL.md` | 规定串行调度、逐篇记录进度、失败分类和索引刷新 | 此快照没有独立的 collection manager 批处理脚本；这些步骤需要 agent 按 skill 执行 |

包装脚本没有调用语言模型，也没有实现逐条断言的自动事实校验。writer 指令要求关键结论回到章节、图表、公式或 PDF 页码，但当前脚本没有自动建立覆盖所有结论的精确映射。`manifest.json`、layout/model JSON 等资料是否存在，取决于实际解析缓存。

索引刷新也是 skill 中的执行要求，三个包装/同步脚本并不负责更新根目录索引。

## 单篇论文的本地目录约定

```text
paper-daily/
  <主分类>/
    <年份_会议简称_论文名>/
      <原始论文>.pdf                 # 找到源 PDF 时同步
      <精读笔记文件名>.md            # writer 生成；草稿仍需继续精读
      metadata/
        zotero_source.json           # Zotero 标识、元数据、来源和同步信息
        mineru/
          full.md                    # 全文解析材料，不是最终精读笔记
          images/                    # 缓存中已有的图片
          manifest.json              # 若缓存提供
          ...                        # 缓存中已有的 layout/model 等文件
```

物理目录采用一个稳定主分类，完整 Zotero collection 路径写入元数据。笔记文件名可按方法、综述、基准、数据集、理论或实证等工作类型区分，目录名保持稳定。包装脚本的命名规则比 writer skill 的要求简单，最终文件名仍应按 skill 检查。

来源记录连接 Zotero 父条目、PDF 附件、解析材料和本地目录。`zotero://` 链接依赖读者自己的 Zotero 环境；Obsidian 的 `![[...]]` 引用也依赖对应应用。对外展示时，可另配标准 Markdown 相对链接和图片引用，以及可公开访问的论文标识。

## 阅读源码时的环境说明

- 本地脚本使用 Python，核心同步和包装脚本采用标准库。原文中的 `py -3 ...` 是 Windows 启动方式。
- 脚本通过自身位置推导 vault 根目录，默认 Zotero 目录为当前用户主目录下的 `Zotero`，也可通过 `--zotero-dir` 指定。在本资料包里直接执行，推导结果将指向快照目录，不能据此复现原 vault 的环境。
- 语料同步依赖本地 Zotero 数据库、可定位的 PDF 附件和 llm-for-zotero 的 MinerU 缓存；缓存缺失时默认停止。
- 可选的 MinerU fallback 使用随包保留的 MCP/API 桥接源码，需要网络及当前进程中的 `MINERU_API_TOKEN`。资料包没有包含令牌或环境配置。
- `--year`、`--venue` 等参数用于接收补齐后的元数据；联网查询年份和正式发表 venue 是 skill 对 agent 的要求，同步脚本不会自行搜索这些网站。
- 同步脚本包含受条件限制的旧 unknown 目录清理；writer 包装脚本会写入笔记，已有目标文件也可能被覆盖。这些源码适合先阅读，后续演示应使用单独的样例 vault 和测试条目。

本次没有执行同步、解析、写笔记或批处理，也没有复制 Zotero 数据库、个人运行日志、批注或 API 凭据。examples-local-wiki-link/ 下的论文目录是完整源目录副本。

## 哪些内容属于后续社区建议

配套 issue 建议在上述原文、解析材料和精读笔记的基础上，让社区用户继续补充勘误、追问和复现记录，并以稳定的大类配合可管理的细分标签组织论文。这些是本次讨论的改进方向；当前快照没有实现社区投稿、多人审阅、标签治理或复现结果管理系统。

examples-local-wiki-link 目录保存两篇完整本地笔记目录副本，examples-pdf-web-link 目录保存适合 GitHub 网页阅读的笔记与图片。后续可另行制作流程演示，展示“生成草稿—核对原文—修改笔记—补充实验”的过程，并分别标明机器草稿、agent 精读结果和人工审阅状态。
