---
title: "SOAR: Supervision from Observation for Agentic Reinforcement Learning"
aliases:
  - "SOAR"
  - "从环境观察中学习的智能体强化学习"
tags:
  - literature-note
  - reading-note
  - agentic-rl
  - observation-supervision
  - credit-assignment
  - grpo
  - tool-use
  - entropy
created: "2026-09-21"
updated: "2026-09-21"
source: "ACL 2026"
venue_short: "ACL"
author: "Meng Li; Lei Li; Xiting Wang; Yi Yuan; Zheng Wei; Jiang Bian; Zang Li; Maria Liakata; Viviane P. Moreira; Jiajun Zhang; David Jurgens"
year: "2026"
theme: "把环境 observation token 从被屏蔽的上下文变成由前一动作置信度加权的强化学习监督"
study_area: "数学推理、知识多跳问答与深度搜索中的多轮工具调用智能体"
data_source: "10K ToolStar 推理训练样本、1.1K 深度搜索训练样本及 13 个评测基准"
methodology: "SOAR：按前序 action 的相对负熵给 observation token 分配辅助 advantage，并与 GRPO 的 outcome advantage 联合优化"
core_variable: "action/observation token、相对动作熵、observation-aligned advantage、轨迹奖励"
key_finding: "在 Qwen2.5/Qwen3 多种规模与三类任务上，SOAR 相比 GRPO 提升总体表现并减少工具调用错误"
relevance: "为长程 Agent 的 observation credit、工具结果建模和动作-后果关联提供轻量的 advantage 层改造"
quality_score: "8.6/10"
paper_type: "method"
zotero_key: "38MKIWGA"
attachment_key: "SGRCBBZP"
zotero_item_key: "38MKIWGA"
pdf_key: "SGRCBBZP"
attachment_id: "7309"
doi: "10.18653/v1/2026.acl-long.1624"
url: "https://aclanthology.org/2026.acl-long.1624/"
category: "Agentic RL"
zotero_collections:
  - "3.4 方向：LLM -> 3.4.1 Agentic RL -> Agentic RL"
mineru_full_md: "metadata/mineru/full.md"
local_attachment: "Li 等 - 2026 - SOAR supervision from observation for agentic reinforcement learning.pdf"
status: "analyzed"
---
# SOAR：从环境观察中学习的智能体强化学习

> [!warning] ⚠️ 证据边界
> 本笔记基于 Zotero 附件 `SGRCBBZP`、23 页 PDF 和 MinerU `metadata/mineru/full.md` 完成。论文正式来源为 ACL 2026，DOI 为 `10.18653/v1/2026.acl-long.1624`。Zotero 元数据把作者 Jiang Bian 解析成了 “Brucebian”，本文按 PDF 首页的 “Jiang Bian” 记录。

## 基本信息

| 项目      | 内容                                                                                           |
| --------- | ---------------------------------------------------------------------------------------------- |
| 方法简称  | SOAR（Supervision from Observation for Agentic Reinforcement Learning）                        |
|           |                                                                                                |
| 作者      | Meng Li 等 11 人；中国人民大学高瓴人工智能学院、腾讯                                           |
| 年份/来源 | 2026，ACL 2026                                                                                 |
| DOI       | [10.18653/v1/2026.acl-long.1624](https://doi.org/10.18653/v1/2026.acl-long.1624)                |
| Zotero    | [条目](zotero://select/library/items/38MKIWGA) / [PDF](zotero://open-pdf/library/items/SGRCBBZP) |
| 本地材料  | [[Li 等 - 2026 - SOAR supervision from observation for agentic reinforcement learning.pdf      |
| 代码/模型 | 本笔记只记录论文公开材料；论文正文未给出可核验的代码仓库地址                                   |

## 一句话摘要

> SOAR 不再把环境返回的 observation token 当作完全不参与更新的上下文，而是根据产生该 observation 的前一个 action 的相对负熵，给 observation 分配正的辅助 advantage，再与 GRPO 的终局奖励 advantage 一起更新策略，使模型不仅学“哪些动作成功”，也学“动作之后环境通常会怎样回应”。

# 摘要重构

## 论文要解决什么

智能体强化学习的轨迹通常是 `思考 -> 工具动作 -> 环境观察 -> 下一轮思考`。标准 GRPO/PPO 类实现只对策略生成的 token 计算 advantage，环境生成的 observation token 被 mask 掉，等价于告诉模型：**可以利用这段反馈做下一步推理，但不用为预测这段反馈负责**。在搜索和代码执行任务中，observation 往往占据一半以上 token，这造成大量交互信息没有进入训练信号。

### SOAR 的答案

1. 用终局 reward 继续训练思考和 action token，保持任务成功目标。
2. 用前一个 action 的 token entropy 衡量动作置信度。
3. 对每个 observation token 给予与 `sigmoid(-相对动作熵)` 成正比的辅助 advantage。
4. 只对相对确定的动作后面的 observation 强监督，避免把随机探索产生的噪声反馈全部放大。

### 论文报告的结果

- 覆盖数学推理、知识推理、深度搜索三类任务、13 个 benchmark。
- 在 Qwen2.5-3B/7B 和 Qwen3-8B/14B 上，SOAR 的总体分数持续高于 GRPO。
- 论文摘要报告的最大提升为：一般推理任务最高 7.0%，深度研究任务最高 16.9%。这些是相对同一基线的绝对分数差，具体应以表 1、表 2 为准。[PDF p.1](zotero://open-pdf/library/items/SGRCBBZP?page=1)

## 研究背景与动机

### 标准 Agentic RL 的信息流

一个完整轨迹可以写成：

```text
x -> thought t(1) -> action a(1) -> observation o(1)
  -> thought t(2) -> action a(2) -> observation o(2) -> ... -> reward r
```

`t` 和 `a` 是策略模型采样的 token；`o` 是外部 Python 执行器、检索器或搜索引擎返回的 token。传统 outcome-only RL 只根据轨迹最后是否答对来广播信用，且通常用指示函数把 `o` 的 advantage 置零。

### 论文的诊断发现

论文在 Qwen2.5-3B-Instruct 的 RL 训练轨迹上同时测量 action 与 observation 的熵，得到三个现象：

1. action entropy 随训练下降：模型越来越确定地选择工具动作。
2. observation entropy 反而上升：模型并没有同步学会预测工具会返回什么。
3. 在 HotpotQA、Bamboogle 等搜索密集任务中，observation token 超过轨迹 token 的 50%，但标准目标对它们不给更新。

这说明“动作变得确定”与“动作后果被内化”是两件事。模型可能学到某种动作更容易带来高终局分数，却没有形成稳定的动作-环境转移模型。[PDF pp.3-4](zotero://open-pdf/library/items/SGRCBBZP?page=3)

### 动机中的关键判断

论文把 observation 看成一种**由动作诱发的经验反馈**。但是所有 observation 并不一样：低置信度、随意试出的动作产生的结果更可能是偶然或低质量反馈。因此 SOAR 不是给所有 observation 同样的奖励，而是用前一动作的低熵作为“这条反馈值得学习多少”的门控。

## 研究问题

### 核心问题

> 在不增加人工逐步标注、不过度依赖外部过程奖励模型的情况下，如何把环境反馈纳入 token-level Agentic RL 的信用分配，让策略学习动作的后果而不只是学习最终答案？

### 可检验假设

| 假设                                  | SOAR 的操作化                                  | 论文证据     |
| ------------------------------------- | ---------------------------------------------- | ------------ |
| H1：observation 中有可利用监督        | 给 observation token 非零 advantage 后性能上升 | 主结果、消融 |
| H2：动作置信度应调节 observation 权重 | 相对熵加 sigmoid 权重优于统一权重              | 表 3         |
| H3：熵应在轨迹内相对归一化            | relative entropy 优于 absolute entropy         | 表 3         |
| H4：观察监督改善环境建模              | observation likelihood 上升、工具错误下降      | 图 4         |

## 方法概述

### 核心直觉

把一次工具调用想成模型向环境提出一个预测：

> “我认为现在应该调用这个工具、使用这个参数；如果我很确定，那么环境返回的结果就是一条高价值的训练反馈。”

标准 GRPO 只奖励“最后答对的完整轨迹”。SOAR 额外奖励模型**正确地吸收了工具反馈**。这里的“正确”不是人工判断 observation 内容，而是用前一动作的策略熵估计这条反馈的可信度。

### 图 1：从被动上下文到主动监督

![SOAR f01-motivation](fig/f01-motivation.jpg)

> 图 1 展示了一个搜索例子：第一次查询太宽，环境返回无效结果；模型根据观察改写查询，第二次观察给出正确事实。SOAR 的目标是让这类“动作之后应该预期到什么反馈”的关联进入参数更新，而不是只在最终答案正确时得到一次稀疏信号。[PDF p.1](zotero://open-pdf/library/items/SGRCBBZP?page=1)

### 图 2：标准 GRPO 与 SOAR 的差异

![SOAR f02-framework](fig/f02-framework.jpg)

| token 类型     | 标准 GRPO                    | SOAR                                                       |
| -------------- | ---------------------------- | ---------------------------------------------------------- |
| thought/action | 由终局 reward 产生 advantage | 仍由终局 reward 产生 advantage                             |
| observation    | advantage=0，不更新          | 由前序 action 的相对负熵产生辅助 advantage                 |
| 归一化范围     | 只在策略 token 上归一化      | 因为所有 token 都可能有 advantage，改为全轨迹 token 归一化 |

## 方法细节

### 1. 轨迹与标准 GRPO

给定问题 $x$，策略生成 $n$ 轮交互轨迹：

$$
y=\{(t^{(k)},a^{(k)},o^{(k)})\}_{k=0}^{n},
$$

其中 $t^{(k)}$ 是思考，$a^{(k)}$ 是工具调用或最终答案，$o^{(k)}$ 是环境对动作的返回。把整条轨迹展平后，第 $j$ 个 token 为 $y_j$。

对同一输入采样 $N$ 条轨迹、得到终局奖励 $R_i$，标准 GRPO 的相对 advantage 为：

$$
\hat A_{i,j}=\frac{R_i-\operatorname{mean}(R)}{\operatorname{std}(R)}\,\mathbb I(y_{i,j}),
$$

$$
\mathbb I(y_{i,j})=\mathbf 1\left\{y_{i,j}\notin\bigcup_k o_i^{(k)}\right\}.
$$

也就是说，只有策略自己生成的 token 参与更新，环境 observation token 被指示函数屏蔽。[PDF pp.2-3](zotero://open-pdf/library/items/SGRCBBZP?page=2)

### 2. 用 entropy 诊断“模型是否知道自己在做什么”

单 token 的策略熵为：

$$
\mathcal E(y_j)=-\sum_v\pi_\theta(v\mid x,y_{<j})\log\pi_\theta(v\mid x,y_{<j}).
$$

一个 action 的熵取其 token 平均值：

$$
\mathcal E(a^{(k)})=\frac{1}{|a^{(k)}|}\sum_{y_j\in a^{(k)}}\mathcal E(y_j).
$$

observation 熵同理，在 observation span 上平均。论文的诊断图显示 action entropy 下降，而 observation entropy 上升；SOAR 把这个错位直接变成训练信号。[PDF p.4](zotero://open-pdf/library/items/SGRCBBZP?page=4)

### 图 3：为什么要用相对动作熵

![SOAR f03-action-entropy](fig/f03-action-entropy.jpg)

![SOAR f03-token-proportion](fig/f03-token-proportion.jpg)

![SOAR f03-entropy-correlation](fig/f03-entropy-correlation.jpg)

三幅图分别说明：动作和观察熵的训练趋势不同；搜索任务中 observation 占比很高；不同任务的熵尺度不同且 action/observation entropy 有正相关。因此不能直接拿跨任务的绝对 entropy 当统一权重。[PDF p.4](zotero://open-pdf/library/items/SGRCBBZP?page=4)

### 3. 相对 action entropy

对同一条轨迹内的所有交互轮次做标准化：

$$
\Delta\mathcal E(a_i^{(k)})=
\frac{\mathcal E(a_i^{(k)})-\operatorname{mean}_{s}(\mathcal E(a_i^{(s)}))}
{\operatorname{std}_{s}(\mathcal E(a_i^{(s)}))}.
$$

- $\Delta\mathcal E<0$：该动作相对本轨迹更低熵、更确定。
- $\Delta\mathcal E>0$：该动作相对本轨迹更高熵、更不确定。
- 只做轨迹内标准化，是因为不同任务的绝对 entropy 范围不同。

### 4. observation-aligned advantage

SOAR 把终局 advantage 与观察辅助 advantage 相加：

$$
\begin{aligned}
\widetilde A_{i,j}={}&
\underbrace{\frac{R_i-\operatorname{mean}(R)}{\operatorname{std}(R)}\mathbb I(y_{i,j})}_{\text{outcome-based}}\\
&+\underbrace{\lambda\sum_{k=1}^{n_i}
\operatorname{sg}\left[\sigma\left(-\Delta\mathcal E(a_i^{(k)})\right)\right]
\mathbf 1\{y_{i,j}\in o_i^{(k)}\}}_{\text{observation-aligned}}.
\end{aligned}
$$

其中：

- $\lambda$ 控制 observation 监督强度，论文所有实验设为 $0.2$。
- $\sigma(z)=1/(1+e^{-z})$ 把相对负熵压到有限范围。
- `sg` 是 stop-gradient：熵只决定 advantage 的数值，不让策略通过熵门控本身获得额外梯度路径。
- observation 只与其前一个 action 对齐，避免把一条反馈错误归因给更早的动作。

直白地说：**越确定的动作，后面环境返回的 observation 越值得模型学；越犹豫的动作，反馈权重越小。**

### 5. SOAR 的 clipped objective

令

$$
\rho_{i,j}=\frac{\pi_\theta(y_{i,j}\mid x,y_{i,<j})}
{\pi_{\mathrm{old}}(y_{i,j}\mid x,y_{i,<j})},
$$

SOAR 使用：

$$
\mathcal L_{\mathrm{SOAR}}=\frac1N\sum_i\left[
\frac1{|y_i|}\sum_j\min\left(
\rho_{i,j}\widetilde A_{i,j},
\operatorname{clip}(\rho_{i,j},1-\epsilon,1+\epsilon)\widetilde A_{i,j}
\right)-\beta D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{old}})\right].
$$

因为 observation 现在也有非零 advantage，归一化分母改成整条轨迹的 token 数。论文训练配置设 $\beta=0$，即不额外加 KL penalty 以鼓励探索。[PDF p.5](zotero://open-pdf/library/items/SGRCBBZP?page=5)

### 6. 训练流程

1. 对每个输入采样一组 on-policy 轨迹。
2. 用终局答案 F1 和格式规则计算 trajectory reward。
3. 对策略 token 使用 GRPO outcome advantage。
4. 计算每个 action 的 token entropy，并在同一轨迹内做 relative normalization。
5. 把前序 action 的 $\sigma(-\Delta\mathcal E)$ 赋给对应 observation span。
6. 将两类 advantage 相加，更新策略。
7. 用 Python/search 返回的 observation 重新参与下一轮推理。

## 实验设置

### 任务与数据

| 领域     | 训练数据                                                   | 评测基准                             | 主要工具/反馈                          |
| -------- | ---------------------------------------------------------- | ------------------------------------ | -------------------------------------- |
| 数学推理 | ToolStar 10K 中 5K 数学样本                                | AIME24、AIME25、MATH500、GSM8K、MATH | Python executor；答案 F1 与格式奖励    |
| 知识推理 | ToolStar 10K 中 5K QA 样本                                 | HotpotQA、2Wiki、MuSiQue、Bamboogle  | 本地 dense retriever；多跳问答 F1      |
| 深度搜索 | 1.1K hard search：SimpleDeepResearcher 871 + WebSailor 200 | GAIA、WebWalkerQA、SealQA、FRAMES    | Serper 搜索、网页抓取与摘要、LLM judge |

论文声称“3 个领域、13 个 benchmark”，但表 1 的数学 5 个加知识 4 个、表 2 的深度搜索 4 个，按数据集名称计数为 13 个；这里按数据集名称记录，不把汇总口径当成核心结论。

### 基座模型与基线

- 数学/知识推理：Qwen2.5-3B-Instruct、Qwen2.5-7B-Instruct。
- 深度搜索：Qwen3-8B、Qwen3-14B。
- 直接回答：DA。
- 工具增强：TIR、RAG、ReAct、Search-o1。
- RL 基线：GRPO；附录额外测试 REINFORCE++ 和 ARPO。

### 训练配置

| 配置                | 推理/知识任务      | 深度搜索                      |
| ------------------- | ------------------ | ----------------------------- |
| RL epoch            | 2                  | 5                             |
| batch size          | 128                | 128                           |
| rollout 数          | 每题 16 条         | 8B 每题 16 条；14B 每题 12 条 |
| learning rate       | $1\times10^{-6}$ | $1\times10^{-6}$            |
| max prompt length   | 1536               | 2000                          |
| max response length | 4096               | 10000                         |
| $\lambda$         | 0.2                | 0.2                           |
| $\beta$           | 0                  | 0                             |
| 硬件                | 8 张 NVIDIA H20    | 8 张 NVIDIA H20               |

训练前先用 ToolStar-54K 做 SFT：3 epochs、学习率 $7\times10^{-6}$、batch 128、warmup ratio 0.1、weight decay 0.1。RL 使用 verl，推理使用 vLLM；temperature 0.6，top-p 0.95，repetition penalty 1.1。[PDF pp.18-20](zotero://open-pdf/library/items/SGRCBBZP?page=18)

### 评价方式

- QA 数据集报告 F1。
- 其他任务从 `\box{}` 中抽取答案，使用 Qwen3-30B-A3B-Instruct-2507 作为 judge。
- Python 工具最多调用 5 次，搜索工具最多调用 10 次；单样本总时限 1500 秒。
- 深度搜索训练时先搜索，再抓取网页并摘要，摘要结果作为 observation 返回给 agent。

## 实验结果

### 主结果 1：数学与知识推理

![SOAR t01-reasoning](fig/t01-reasoning.jpg)

| 模型/方法         | Math AVG | Knowledge AVG | Overall |
| ----------------- | -------: | ------------: | ------: |
| Qwen2.5-3B + GRPO |     51.7 |          51.4 |    51.6 |
| Qwen2.5-3B + SOAR |     56.4 |          54.0 |    55.2 |
| Qwen2.5-7B + GRPO |     62.1 |          53.2 |    57.7 |
| Qwen2.5-7B + SOAR |     66.4 |          55.7 |    61.1 |

论文报告：

- 3B：Overall 从 51.6 提升到 55.2，绝对提升 3.6 个百分点；数学平均提升 4.7。
- 7B：Overall 从 57.7 提升到 61.1，绝对提升 3.4 个百分点；数学平均提升 4.3。
- 7B 在 9/10 个数学/知识 benchmark 上排名第一，但收益并非所有任务都一致：MuSiQue 从 31.6 降到 30.5，Bamboogle 从 74.8 到 74.9 基本不变。

**我的判断**：SOAR 对数学、代码执行和 GAIA 的收益更明显，对已经较强的知识检索任务收益不稳定。这符合方法机制：代码输出和搜索返回结果是直接的环境反馈，容易形成动作-后果学习；但知识 QA 的最终 F1 还受检索覆盖与答案抽取影响。

### 主结果 2：深度搜索

![SOAR t02-deep-search](fig/t02-deep-search.jpg)

| 模型/方法             | Overall |
| --------------------- | ------: |
| Qwen3-8B + ReAct      |    22.2 |
| Qwen3-8B + Search-o1  |    27.1 |
| Qwen3-8B + GRPO       |    37.4 |
| Qwen3-8B + SOAR       |    41.2 |
| Qwen3-14B + Search-o1 |    33.7 |
| Qwen3-14B + GRPO      |    37.9 |
| Qwen3-14B + SOAR      |    44.3 |

论文的关键比较：

- Qwen3-8B：SOAR 相比 GRPO 提升 3.8 个百分点。
- Qwen3-14B：SOAR 相比 GRPO 提升 6.4 个百分点，即论文所称的 16.9% 相对提升。
- FRAMES 是收益最大的深搜数据集：8B 从 46.6 到 53.6，14B 从 46.6 到 61.6。
- GAIA Lv.3 在 SOAR 下下降 8.3 个百分点，但该子集只有 12 个样本；论文将其归因于一个案例，不应据此推断整体失效。[PDF pp.7-8](zotero://open-pdf/library/items/SGRCBBZP?page=7)

### 消融：三个机制都需要

![SOAR f04-tool-errors](fig/f04-tool-errors.jpg)

| 变体                                              | Math AVG | Know. AVG | Overall |
| ------------------------------------------------- | -------: | --------: | ------: |
| SOAR                                              |     56.4 |      54.0 |    55.2 |
| 去掉 relative entropy                             |     54.9 |      52.2 |    53.5 |
| 去掉 entropy weight                               |     53.3 |      52.5 |    52.9 |
| 去掉 observation-aligned advantage（退化为 GRPO） |     52.5 |      51.4 |    52.0 |

论文解释：

1. 用 absolute entropy 代替 relative entropy 会造成跨任务尺度不平衡。
2. 给所有 observation 统一权重会把无信息或噪声反馈与高价值反馈等同对待。
3. 完全去掉 observation-aligned advantage 的退化最严重，说明收益并非只来自某个 entropy 正则，而是来自“让 observation token 真正参与更新”。

### 工具行为与训练动力学

![SOAR f04-error-rate](fig/f04-error-rate.jpg)

Python 调用编译错误率下降：AIME24 下降 18.8%，MATH500 下降 48.1%，MATH 下降 83.3%。这类指标比最终答案更接近 SOAR 的机制目标：模型更少生成语法错误、参数错误或无效的代码调用。

![SOAR f04-observation-probability](fig/f04-observation-probability.jpg)

SOAR 训练后，模型对实际环境 observation 的 likelihood 上升幅度高于 GRPO。论文把它解释为更强的 environment awareness，但要注意：likelihood 上升表示更能预测观测 token，不自动等价于预测到正确的因果后果。

![SOAR f04-reward-curve](fig/f04-reward-curve.jpg)

奖励曲线中 SOAR 整体高于 GRPO，支持“observation supervision 提高训练效率”的说法，但曲线没有给出跨 seed 置信区间，仍属于相关性证据。[PDF p.8](zotero://open-pdf/library/items/SGRCBBZP?page=8)

### Test-time scaling

![SOAR f05-math-scaling](fig/f05-math-scaling.jpg)
![SOAR f05-knowledge-scaling](fig/f05-knowledge-scaling.jpg)
![SOAR f05-deep-search-scaling](fig/f05-deep-search-scaling.jpg)

数学任务使用每题 32 次采样，报告 pass@1/3/5；知识推理和深度搜索因成本高，每题采样 4 次。SOAR 在大多数采样预算下仍优于 GRPO，说明收益不只是“单次采样偶然命中”。但这仍然不是严格的计算效率结论，因为不同方法的每次工具调用成本、轨迹长度和总 token 没有统一折算。[PDF pp.8-9](zotero://open-pdf/library/items/SGRCBBZP?page=8)

### Judge 鲁棒性

![SOAR t04-judge-robustness](fig/t04-judge-robustness.jpg)

用 Qwen3-30B-A3B、Claude-4.5-Sonnet、Gemini-2.5-Flash、GPT-5.2 重新判断同一批预测，最大单 benchmark 偏差为 1.0 个百分点，平均最大偏差 0.2。这个实验缓解了“结果完全由某一个 judge 造成”的担忧，但不能替代人工审计，也不能证明 judge 对开放式搜索答案没有系统偏差。[PDF p.16](zotero://open-pdf/library/items/SGRCBBZP?page=16)

### 对其他 RL 优化器的泛化

![SOAR t05-rl-generalization](fig/t05-rl-generalization.jpg)

| 方法               | Math AVG | Know. AVG | Overall |
| ------------------ | -------: | --------: | ------: |
| ARPO               |     54.0 |      49.0 |    51.5 |
| ARPO + SOAR        |     55.0 |      49.6 |    52.3 |
| Reinforce++        |     52.0 |      48.4 |    50.2 |
| Reinforce++ + SOAR |     55.4 |      50.3 |    52.9 |

这说明 SOAR 的接口位于 advantage 估计层，理论上可接到多个 critic-free optimizer；但表 5 的结果存在训练中后期 gradient explosion，部分基线使用了不完整训练步数，不能把它解读成对所有 RL 算法都稳定。[PDF p.17](zotero://open-pdf/library/items/SGRCBBZP?page=17)

## 案例分析

### MATH：推理与代码执行一致

![SOAR f14-math-case](fig/f14-math-case.jpg)

GRPO 模型在推理中写对了舍入逻辑，却在 Python 代码里把“最接近一万”错误写成“最接近十万”，发现错误后也没有真正修正。SOAR 模型的代码和推理保持一致并答对。

**可支持的结论**：SOAR 可能帮助模型把 observation 中的执行错误作为下轮 action 的约束。

**不能过度推出的结论**：单个案例不能证明所有代码错误都会被修复，也不能区分是 observation 监督还是更好的终局筛选带来的改善。[PDF p.21](zotero://open-pdf/library/items/SGRCBBZP?page=21)

### FRAMES：减少“用代码打印记忆”而不是搜索

![SOAR f15-frames-case](fig/f15-frames-case.jpg)

GRPO 模型通过 Python 直接打印内部记忆，绕过所要求的搜索，最后答错；SOAR 模型实际调用搜索并提取相关信息。

**我的解释**：SOAR 可能让模型更重视搜索 observation 的后续价值，从而减少“看似完成任务、实际没有获取证据”的工具捷径。[PDF p.22](zotero://open-pdf/library/items/SGRCBBZP?page=22)

### Bamboogle：检索正确但抽取错误的修复

![SOAR f16-bamboogle-case](fig/f16-bamboogle-case.jpg)

两种模型都搜到了正确节目，但 GRPO 错误抽取主持人；SOAR 正确识别 2016 年所需的主持人。该案例更具体地展示了 observation 不只是“有没有搜到”，还包括“如何读取和利用返回结果”。[PDF p.23](zotero://open-pdf/library/items/SGRCBBZP?page=23)

## 论文贡献的准确定位

### 真正新增的东西

1. **观察 token 的显式 advantage**：把原本完全 mask 的环境反馈纳入策略优化。
2. **熵调制的 observation credit**：用前一动作的相对置信度决定反馈权重，而不是统一广播。
3. **不需要人工过程标签**：方法只使用已有终局 reward 和在线环境观察。
4. **模块化接口**：主要修改 advantage 计算，可接在 GRPO、REINFORCE++、ARPO 等优化器上。

### 它没有解决的事情

- 没有证明 observation-aligned advantage 是真实因果 credit。
- 没有消除终局 reward、答案 F1 或 judge 的偏差。
- 没有显式建模环境状态、子目标、不可逆动作或恢复路径。
- 没有证明总训练 FLOPs、显存或 wall-clock 一定降低。
- 没有在真正代码库修改、浏览器自动化、跨会话研究等更长程任务上验证。

## 方法优势

### 优势 1：监督信号密度更高

observation 通常比最终答案长，且直接包含执行结果、搜索结果和错误信息。把它们纳入更新可以提高每次 rollout 的有效 token 利用率。

### 优势 2：不需要额外 reward model

论文的主方法不训练一个逐步 judge；只计算已有 policy logits 的 entropy。因此新增计算主要是 token-level reduction，而不是新的模型前向网络。

### 优势 3：与任务反馈自然对齐

工具调用之后的 observation 是动作造成的即时反馈，比事后把终局 reward 平均广播到整条轨迹更接近真实交互结构。

## 局限与风险

### 1. “低熵动作的 observation 更可靠”只是启发式

低熵代表策略确定，不代表动作正确。模型可能非常自信地调用错误工具；此时 SOAR 反而会给错误结果更高 observation 权重。论文没有报告“动作置信度 × 动作正确性”的校准分析。

### 2. 观察 token 的 likelihood 不是环境模型的充分指标

模型可能通过记忆搜索模板、常见错误文本或格式模式提高 observation likelihood，却没有真正学会工具结果与任务状态的关系。需要加入反事实工具调用、状态转移预测和 unseen tool 检验。

### 3. reward 仍是终局驱动

SOAR 只是把终局 reward 与 observation advantage 相加；如果终局 F1 或 judge 评分错误，错误的轨迹仍可能塑造 observation 预测。它降低了信用稀疏，不等于解决 reward misspecification。

### 4. 归一化会掩盖跨任务尺度信息

relative entropy 有助于稳定，但把每条轨迹内部都标准化后，绝对不确定性被抹掉。一个“所有动作都很不确定”的轨迹，可能仍然产生和“所有动作都很确定”的轨迹相近的权重形状。

### 5. 长 action 的长度效应

论文用 action span 的 token entropy 平均值，避免了直接求和的长度偏差；但 observation advantage 仍按 token 复制。长 observation 会获得更多总梯度质量，是否需要按 span 归一化没有专门消融。

### 6. 实验报告的统计边界

主结果较完整，但错误率、训练动力学、test-time scaling、表 3 消融及表 5 泛化分析缺少统一的多 seed 统计。GAIA Lv.3 的 12 样本也说明小子集会放大单例差异。

### 7. 计算成本尚未闭环

论文称 entropy 计算额外开销很小，但没有完整报告 rollout token、训练吞吐、总 GPU 小时、峰值显存与每个方法的总 wall-clock。SOAR 不增加 rollout 数，不代表端到端成本不增加。

## 与相关路线的对比

| 路线              | 监督位置              | 是否需要逐步标签    | 对 observation 的处理      | 主要风险                             |
| ----------------- | --------------------- | ------------------- | -------------------------- | ------------------------------------ |
| Outcome-only GRPO | 终局/轨迹             | 否                  | mask 为 0 advantage        | 信用稀疏，学不到动作后果             |
| 手工过程奖励      | step/状态             | 通常需要            | 直接评分每步               | 标注昂贵、规则可被钻空子             |
| 外部 PRM          | step/trajectory       | 由 judge 或人工提供 | 由 reward model 打分       | judge 偏差、分布外误判               |
| SOAR              | token-level advantage | 不需要人工逐步标签  | 由前序 action entropy 加权 | 低熵不等于正确，仍受终局 reward 影响 |
| ReAct             | prompt/轨迹格式       | 不一定训练          | observation 用作上下文     | 没有直接的 policy credit 分配        |

SOAR 的位置是**在现有 Agentic RL 优化器内部增加 observation credit**，不是重新设计工具环境、检索器或状态表示。因此它适合当作训练栈中的一个轻量模块，而不是完整的长程 Agent 方案。

## 复现与后续研究建议

### 最小复现路径

1. 先在数学 Python executor 上复现 Qwen2.5-3B 的 GRPO/SOAR，避免先处理搜索和 judge。
2. 保存每次 rollout 的 thought、action、observation、action entropy、observation span 和最终 reward。
3. 固定 3 个以上随机种子，比较标准 GRPO、统一 observation 权重、absolute entropy、relative entropy、SOAR。
4. 同时记录最终分数、Python 编译错误率、工具调用次数、observation token 占比和轨迹长度。
5. 再迁移到搜索任务，单独测试“检索失败”“搜索结果噪声”“摘要遗漏”三类 observation。

### 必做诊断

- 低 entropy action 的正确率是否真的更高。
- observation advantage 与后续 answer improvement 的相关性和校准曲线。
- 成功轨迹中的错误 action 是否被错误强化。
- 长 observation 是否因 token 数量获得不成比例的梯度。
- 去掉 stop-gradient、改变 $\lambda$、改变 relative entropy 归一化范围后的稳定性。
- 以反事实方式替换 observation，检查模型是否真正利用动作-后果关系，而不是只学 observation 格式。

### 可发展的方向

1. **置信度-正确性联合门控**：把 action entropy 与 verifier confidence、工具参数合法性、历史成功率一起用于 observation 权重。
2. **状态/子目标感知 credit**：在 observation token 之外识别状态变化、子目标完成和不可逆错误，避免每个返回 token 获得同样信用。
3. **反事实 observation 训练**：对同一 action 生成或采样不同环境反馈，训练模型区分“预期结果”和“异常结果”。
4. **跨工具统一标度**：分别校准 Python、搜索、浏览器和数据库工具的 observation entropy，避免某种工具的 token 分布主导更新。
5. **总成本评估**：把 rollout token、策略更新、额外 entropy reduction、峰值显存和 GPU 小时放在同一张成本表中。

## 我的综合评价

| 维度               |             分数 | 判断                                                                                                                                    |
| ------------------ | ---------------: | --------------------------------------------------------------------------------------------------------------------------------------- |
| 创新性             |           8.8/10 | 将 observation token 显式纳入 Agentic RL credit，问题切得准，机制很简洁                                                                 |
| 技术质量           |           8.5/10 | 公式、归一化和消融完整；但核心置信度假设仍是启发式                                                                                      |
| 实验充分性         |           8.4/10 | 三类任务、多个模型和多种 benchmark；部分关键诊断缺少多 seed 与成本统计                                                                  |
| 写作质量           |           8.5/10 | 主线清楚、图表有效，个别百分比和数据集计数口径需谨慎                                                                                    |
| 实用性             |           8.8/10 | 可直接接到 GRPO 类训练框架，适合工具调用和长轨迹场景                                                                                    |
| **综合评分** | **8.6/10** | **值得作为 observation credit / action-consequence learning 的重要基线，但不能把 observation advantage 当成已证明的因果过程奖励** |

### 最重要的启示

> 对长程 Agent 来说，环境返回的文本不是“模型读完就丢”的上下文，而是由动作诱发的经验。把它纳入训练的关键不在于盲目奖励所有 observation，而在于判断哪些动作足够确定、哪些反馈值得被内化。

### 需要继续追问的问题

1. 如果模型高置信地做了错误动作，SOAR 是否会更快固化错误策略？
2. observation token 的正 advantage 会不会鼓励模型生成更容易预测、但信息量更低的工具结果？
3. 在不可逆操作和长程代码修改中，单步 entropy 是否足以定位真正的关键 action？
4. 如果 reward judge 与 observation summarizer 目标冲突，哪一类监督会主导训练？
5. SOAR 与 step-level verifier、轨迹图 credit、经验回放和上下文压缩如何组合？

## 研究结论

- **主要发现 1**：在数学与知识推理上，Qwen2.5-3B 的 Overall 从 GRPO 的 51.6 提升到 SOAR 的 55.2，Qwen2.5-7B 从 57.7 提升到 61.1；收益主要来自数学和工具执行相关任务。[PDF p.6](zotero://open-pdf/library/items/SGRCBBZP?page=6)
- **主要发现 2**：在深度搜索上，Qwen3-8B 的 Overall 从 37.4 提升到 41.2，Qwen3-14B 从 37.9 提升到 44.3；但 GAIA Lv.3 的小样本单例差异需要单独解释。[PDF p.7](zotero://open-pdf/library/items/SGRCBBZP?page=7)
- **主要发现 3**：去掉 observation-aligned advantage 的结果最差，说明收益来自 observation 参与策略更新，而不仅仅是熵正则或某个归一化技巧。[PDF p.8](zotero://open-pdf/library/items/SGRCBBZP?page=8)
- **主要发现 4**：SOAR 减少 Python 工具调用错误，提高 observation likelihood，并在不同采样预算下保持优势；这些结果支持环境建模改善，但还没有证明其为因果机制。[PDF pp.8-9](zotero://open-pdf/library/items/SGRCBBZP?page=8)

## 我的笔记

- SOAR 最适合被记成“observation-aware advantage”，而不是“新的 reward model”。
- 核心设计是 `relative action entropy -> observation weight -> advantage`，不要把它简化成“给 observation 加固定奖励”。
- 对用户的 Agentic RL 研究，最值得复用的是 observation/action 边界、前序 action 对齐、relative entropy 归一化和工具错误率诊断。
- 复现实验时必须把最终分数与 observation likelihood、工具错误、轨迹长度、GPU 成本一起记录，否则无法判断是能力提升还是行为捷径变化。

## 相关论文与路线

- [[Agentic RL/2023_ICLR_ReAct synergizing reasoning and acting in language models/ReAct_精读笔记|ReAct]]：SOAR 训练的是 ReAct 轨迹中 observation 的信用，而不是重新定义 thought/action/observation 格式。
- [[Agentic RL/2025_arXiv_Agentic reinforcement learning with implicit step rewards/iStar_精读笔记|iStar]]：同样关注长程 Agent 的逐步信用，但 iStar 从轨迹偏好学习隐式 step reward，SOAR 直接用环境 observation 与前序 action entropy 构造辅助 advantage；两者可作为互补基线。

## 图片与来源

- [[fig/index.md|SOAR 图片索引]]：所有嵌入图片均为论文目录内短文件名，不直接引用 `metadata/mineru/images/<长 hash>`。
- 关键原始材料：[[metadata/mineru/full.md|MinerU 全文]]、[[metadata/mineru/manifest.json|MinerU manifest]]、[[metadata/zotero_source.json|Zotero 溯源]]。
- 论文图表按“机制、诊断、主结果、消融、案例”选择嵌入；提示词图未全部嵌入正文，以避免笔记被复现细节淹没。

> [!tip] 💡 关键启示
> SOAR 的核心不是让模型“多看 observation”，而是让模型为自己确信的工具动作所产生的环境反馈承担可学习的 token-level credit。

> [!warning] ⚠️ 使用边界
> 低熵只表示模型更确定，不表示动作更正确；在复现或扩展时必须单独验证置信度校准、错误动作纠正和总计算成本。

> [!success] 推荐指数
> ⭐⭐⭐⭐⭐ 值得精读和复现。它是一个接口清楚、改动轻量、与当前 Agentic RL 训练框架兼容的 observation credit 基线，但应与 verifier 质量、状态建模和成本审计一起使用。
