---
title: "SimpleTIR: End-to-End Reinforcement Learning for Multi-Turn Tool-Integrated Reasoning"
short_title: "SimpleTIR"
aliases:
  - "SimpleTIR"
  - "SimpleTIR 端到端多轮工具强化学习"
paper_id: "arXiv:2509.02479"
doi: "10.48550/arXiv.2509.02479"
year: "2025"
venue: "arXiv"
source: "arXiv"
authors: "Zhenghai Xue; Longtao Zheng; Qian Liu; Yingru Li; Xiaosen Zheng; Zejun Ma; Bo An"
zotero_item_key: "537VFDKZ"
pdf_key: "NEGH7VBV"
zotero_key: "537VFDKZ"
attachment_key: "NEGH7VBV"
mineru_full_md: "metadata/mineru/full.md"
theme: "稳定从基座模型训练多轮工具集成推理"
study_area: "Qwen2.5-7B与32B数学代码工具推理"
data_source: "Math3-5与DeepScaleR训练集及六个数学基准"
methodology: "GRPO反馈掩码与void-turn整轨迹过滤"
core_variable: "低概率token、void turn、梯度范数与准确率"
key_finding: "过滤含空转轮次的轨迹可稳定Zero-RL并显著提分"
relevance: "揭示环境反馈漂移并给出低成本轨迹质量门控"
quality_score: "8.4/10"
tags:
  - "literature-note"
  - "reading-note"
  - "论文精读"
  - "Agentic-RL"
  - "Tool-Integrated-Reasoning"
  - "Multi-Turn-RL"
  - "Zero-RL"
  - "GRPO"
  - "Trajectory-Filtering"
  - "credit-assignment"
  - "Training-Stability"
  - "long-horizon-RL"
created: "2026-07-23"
updated: "2026-07-23"
status: "analyzed"
---

# SimpleTIR: End-to-End Reinforcement Learning for Multi-Turn Tool-Integrated Reasoning

> Zotero 条目：[537VFDKZ](zotero://select/library/items/537VFDKZ)。PDF：[NEGH7VBV](zotero://open-pdf/library/items/NEGH7VBV?page=1)。本地材料：[[Xue 等 - 2025 - SimpleTIR end-to-end reinforcement learning for multi-turn tool-integrated reasoning.pdf|本地 PDF]] / [[Agentic RL/2025_arXiv_SimpleTIR end-to-end reinforcement learning for multi-turn tool-integrated reasoning/metadata/mineru/full|MinerU 全文]] / [[Agentic RL/2025_arXiv_SimpleTIR end-to-end reinforcement learning for multi-turn tool-integrated reasoning/metadata/zotero_source.json|Zotero 同步元数据]]。

> [!warning] 版本与证据边界
> 当前可靠信息只支持 **arXiv:2509.02479v2（2025-09-03）**，不能写成正式会议或期刊论文。论文的实证范围是数学题、Python 解释器、最多 10 轮交互；它证明了特定 TIR 设置下的训练稳定性，尚未证明开放网络、软件工程或跨会话长程 Agent 上同样有效。

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 方法 | SimpleTIR |
| 作者 | Zhenghai Xue, Longtao Zheng, Qian Liu, Yingru Li, Xiaosen Zheng, Zejun Ma, Bo An |
| 机构 | Nanyang Technological University；TikTok Singapore |
| 来源 | arXiv:2509.02479v2, 2025 |
| DOI | [10.48550/arXiv.2509.02479](https://doi.org/10.48550/arXiv.2509.02479) |
| 代码 | [ltzheng/SimpleTIR](https://github.com/ltzheng/SimpleTIR/tree/main) |
| 模型 | [SimpleTIR collection](https://huggingface.co/collections/ZhenghaiXue/simpletir-686ce09ae6e1db33b375f03d) |
| 基座模型 | 未对齐的 Qwen2.5-7B 与 Qwen2.5-32B |
| 工具环境 | Sandbox Fusion 异步 Python 解释器 |
| 训练框架 | VeRL + Search-R1 |

## 一句话摘要

> SimpleTIR 发现多轮工具反馈会把后续生成推离预训练分布，使低概率 token 逐轮累积并引发梯度爆炸；它把“既没有完整代码块、也没有最终答案”的 void turn 当作异常代理，整条过滤含此类轮次的轨迹，在不做 SFT 冷启动的条件下将 Qwen2.5-7B 的 AIME24 提升到 50.5。

## 摘要重构

这篇论文首先不是在问“怎样设计更复杂的工具奖励”，而是在问一个更基础的问题：**为什么把已经能稳定工作的单轮 RLVR 直接扩展成多轮 Python 交互后，训练会突然崩溃？** 作者的诊断链条是：工具输出来自外部解释器，其格式与内容可能偏离基座模型熟悉的分布；虽然这些环境 token 已经从 loss 中 mask 掉，但它们仍作为下一轮条件输入，因而改变模型自己的生成分布。低概率 token 在后续轮次不断增多，旧策略分母极小时 importance ratio 会被放大，最终表现为梯度范数尖峰、无意义输出和性能坍塌。[PDF p.4-6](zotero://open-pdf/library/items/NEGH7VBV?page=4)

SimpleTIR 的处理非常克制：不估计每个 token 是否“坏”，也不尝试给每轮学习一个新 reward。它只检查每条 rollout 是否出现 void turn。如果任何一轮没有形成完整代码块，也没有形成最终答案，就把整条轨迹从策略更新中排除。这样一方面切断异常低概率序列产生的大梯度，另一方面避免最终失败的统一负 advantage 回头惩罚前面本来正确的多轮行为。[PDF p.6](zotero://open-pdf/library/items/NEGH7VBV?page=6)

论文的贡献因此有两层。机制层面，它明确指出“mask 环境反馈 token”不等于消除环境反馈造成的分布漂移；算法层面，它给出一个几乎不增加计算成本的轨迹质量门。真正值得重视的不是 void-turn 规则本身，而是这套思路：**在进入策略梯度前，先用环境可验证的结构事件识别已经失去学习价值的轨迹。**

## 研究问题与动机

### 核心问题

1. 为什么单轮 TIR 可以平稳训练，而朴素多轮 TIR 会出现性能下降和梯度爆炸？
2. 只对工具反馈 token 做 loss mask，为什么仍不能阻止训练崩溃？
3. 能否不用 SFT 冷启动、不训练额外 critic，也不引入昂贵过程奖励，就稳定端到端多轮 TIR？
4. Zero RL 是否能在稳定后保留预训练阶段已有的多样化推理行为？

### 论文拒绝的捷径

- **依赖 SFT 冷启动**：能提升格式服从与稳定性，但会把模型锁进示范数据中的推理模式，削弱 Zero RL 的行为涌现空间。
- **只过滤最低概率 token**：阈值难调，而且 token 级删除没有解决终局负奖励误伤早期正确轮次的问题。
- **只过滤最高 importance ratio token**：仍然是局部数值标准，实验中没有消除梯度爆炸。
- **遇到 void turn 仅停止生成**：节省后续 rollout，却仍让失败轨迹进入 loss，错误信用仍会反传。

![SimpleTIR fig01](fig/fig01.jpg)

> **图 1a：AIME24 训练准确率。** 从同一 Qwen2.5-7B base 出发，SimpleTIR 持续提升到约 47%-50%，朴素多轮训练在中期后坍塌到接近 0；虚线是无 TIR 的 DAPO 参考。该图证明提升不是“多轮交互自然带来”，而依赖稳定训练机制。[PDF p.2](zotero://open-pdf/library/items/NEGH7VBV?page=2)

![SimpleTIR fig02](fig/fig02.jpg)

> **图 1b：与上图对应的梯度范数。** SimpleTIR 的梯度大部分时间接近低位，朴素多轮训练则随训练步数不断抬升并出现约 35 的尖峰；性能坍塌与梯度异常在时间上对应。[PDF p.2](zotero://open-pdf/library/items/NEGH7VBV?page=2)

## 交互与训练范式

### 1. 多轮 TIR 轨迹

论文把一次完整交互写成：

$$
o=(q,l_0,f_0,\ldots,l_{K-1},f_{K-1}),
$$

其中 $q$ 是题目，$l_k$ 是模型在第 $k$ 轮生成的整段响应，$f_k$ 是代码解释器返回的工具反馈。高层 MDP 的状态 $S_k$ 是当前轮之前的完整历史，高层动作 $L_k$ 是整段响应；低层 MDP 则把响应内部的单个 token $a_t$ 当作动作。所有中间低层奖励为 0，轨迹结束后才得到终局奖励 $R(o)$，并设 $\gamma_H=\gamma_L=1$。[PDF p.3](zotero://open-pdf/library/items/NEGH7VBV?page=3)

这个形式化揭示了一个关键错配：环境推进发生在“轮”级别，而优化器更新发生在“token”级别；终局成败又被广播给整条轨迹。因此，越靠后的异常轮次越容易把前面有价值的响应一起拖入负更新。

### 2. 一轮交互怎样结束

模型收到题目与历史交互后，可以继续文本推理，也可以输出完整 Python 代码块。工程实现规定：

1. 每个生成代码块前都向模型提供 `final_answer` 函数，使简单题可以在单轮代码中直接返回答案。
2. 一旦形成完整代码块，立即停止当前轮生成，防止模型自己伪造工具输出。
3. 代码交给 Sandbox Fusion 执行，真实返回值以 `Code Execution Result:` 前缀加入下一轮输入。
4. 模型调用 `final_answer(...)` 或输出规定的最终答案格式时结束轨迹；否则继续下一轮，直至达到最大轮数或长度。

作者对 base model 不使用 chat template，原因是额外特殊 token 本身也可能是分布外输入。这些细节不是附属工程技巧：它们共同保证“工具输出一定来自环境”“轮次边界可解析”“void turn 可被可靠检测”。[PDF p.7](zotero://open-pdf/library/items/NEGH7VBV?page=7)

### 3. 终局奖励与组内 advantage

对同一题目采样 $G$ 条轨迹后，论文采用 GRPO 的组内相对 advantage：

$$
\hat A_i=
\frac{r_i-\operatorname{mean}(\{r_j\}_{j=1}^{G})}
{F_{\mathrm{norm}}(\{r_j\}_{j=1}^{G})},
$$

其中 $r_i$ 是高层 MDP 的终局奖励，$F_{\mathrm{norm}}$ 是论文记号中的组归一化项。方法正文没有引入 learned value function，也没有给每一轮独立 reward；因此 SimpleTIR 仍属于 **critic-free、轨迹终局回报、组内相对优势** 的路线。[PDF p.3](zotero://open-pdf/library/items/NEGH7VBV?page=3)

> [!important] 奖励证据边界
> 论文围绕可验证数学答案讨论终局结果奖励，并把失败轨迹描述为负样本；它没有报告过程奖励模型、独立 turn reward 或人工步骤标注。附录虽列出 `GAE λ=1.0` 与 `PPO epochs=4`，但方法公式仍是 GRPO 组内 advantage，不能据此推断训练了 PPO critic。

### 4. 工具反馈 token mask

策略只负责生成 $l_k$，不负责产生 $f_k$。论文用二值 mask $m_{i,t}$ 区分 agent token 与环境反馈 token：前者为 1，后者为 0。完整目标为：

$$
\mathcal{J}_{\mathrm{TIR}}(\theta)
=\mathbb{E}_{\substack{q\sim q_0,\\
\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid q)}}
\left[
\frac{1}{G}\sum_{i=1}^{G}
\frac{1}{\sum_t m_{i,t}}
\sum_{t=1}^{|o_i|}m_{i,t}L_{\mathrm{CLIP}}(\theta,i,t)
\right].
$$

PPO clipped surrogate 是：

$$
L_{\mathrm{CLIP}}(\theta,i,t)
=\min\left(
\rho_{i,t}(\theta)\hat A_i,
\operatorname{clip}(\rho_{i,t}(\theta),1-\varepsilon,1+\varepsilon)\hat A_i
\right),
$$

$$
\rho_{i,t}(\theta)=
\frac{\pi_\theta(o_{i,t}\mid o_{i,<t})}
{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid o_{i,<t})}.
$$

这里必须区分两种 mask：**feedback mask** 只排除环境 token；**SimpleTIR 的 trajectory filtering** 则在发现 void turn 后排除整条轨迹。前者保证优化对象正确，后者才处理多轮分布漂移与错误信用。[PDF p.3-4](zotero://open-pdf/library/items/NEGH7VBV?page=3)

## 失稳机制细读

### 1. 环境 token 不反传，仍会污染条件分布

工具输出虽不参与 loss，却会成为下一轮上下文。解释器可能返回模型预训练中少见的长数值、报错栈、格式片段或异常字符；策略在这些条件下采样时更随机，更容易选中自身概率很低的 token。模型自己的低概率输出又进入后续历史，分布漂移因此逐轮自增强。[PDF p.4](zotero://open-pdf/library/items/NEGH7VBV?page=4)

![SimpleTIR fig03](fig/fig03.jpg)

> **图 3：四轮轨迹的 token 概率。** 第一轮模型 token 概率较高；早期工具反馈引入低概率区段后，第二、三轮模型自身生成也逐渐出现低概率 token；第四轮响应完全坍塌。该图直接支持“环境反馈通过条件分布间接影响后续 agent token”的机制，而不是把问题误归因为环境 token 自身被训练。[PDF p.5](zotero://open-pdf/library/items/NEGH7VBV?page=5)

### 2. 为什么低概率 token 会放大梯度

论文 Proposition 3.1 给出相对于 pre-softmax logits $\boldsymbol z_t$ 的梯度范数：

$$
\left\|\nabla_{\boldsymbol z_t}\mathcal{J}_{\mathrm{TIR}}\right\|_2
=\frac{m_{i,t}}{\sum_jm_{i,j}}
\rho_{i,t}(\theta)g_{i,t}|\hat A_i|
\sqrt{1-2P(c)+\sum_{j\in\mathcal A}P(j)^2}.
$$

- **importance ratio 无上界的一侧**：当 $\hat A_i<0$ 时，PPO clipping 对相应更新方向并不能给 $\rho_{i,t}$ 一个有限上界。旧策略给采样 token $c$ 的概率极小时，分母很小，策略稍有变化就会产生巨大 ratio。
- **概率相关项维持大梯度**：当 $P(c)$ 很低时，$1-2P(c)$ 接近 1；如果整体分布又很尖，碰撞概率 $\sum_jP(j)^2$ 仍较大，根号项不会自然缩小。
- **长轨迹归一化不能根治**：前面的 $1/\sum_jm_{i,j}$ 只按有效 token 数做平均，无法保证抵消某个极端 token 的 importance ratio。

需要保持边界：命题分析的是 softmax logits 梯度，它是完整参数梯度的一部分；它解释了一个强相关机制，但不是对所有参数梯度爆炸的充分必要定理。[PDF p.5-6](zotero://open-pdf/library/items/NEGH7VBV?page=5)

### 3. 终局负奖励造成错误信用

低概率 token 更集中在后期，而 $\hat A_i$ 被整条轨迹共享。若最后一轮坍塌导致答案错误，前面正确的代码、验证和分解步骤也接受同样负 advantage。这会让策略学到一个错误捷径：少交互、早结束比继续多轮探索更安全。论文所说的 credit assignment 问题正是这种 **轨迹级结果与轮次级贡献不匹配**，并不是它已经解决了一般意义上的细粒度步骤归因。[PDF p.6](zotero://open-pdf/library/items/NEGH7VBV?page=6)

## SimpleTIR 方法

### Void turn 的操作定义

一轮 LLM 响应若同时满足以下两个条件，就被标为 void turn：

- 没有完整、可执行的代码块；
- 没有最终答案。

典型症状包括代码被截断、重复文本、无意义片段，或过早采样到 EOS。这个定义刻意使用可确定解析的结构事件，而不是给 token probability、perplexity 或 importance ratio 设连续阈值。

![SimpleTIR fig04](fig/fig04.jpg)

> **图 3：SimpleTIR 总体流程。** Agent 与解释器多轮交互后，轨迹先经过结构校验；含 incomplete code/void turn 的轨迹停止并丢弃，只有有效轨迹进入 RL 更新。它证明 SimpleTIR 是 rollout 后、反向传播前的质量门，而不是新的工具执行器或 reward model。[PDF p.6](zotero://open-pdf/library/items/NEGH7VBV?page=6)

### 算法步骤

1. 从训练题目分布采样问题 $q$，由旧策略对每题生成 16 条候选轨迹。
2. 每一轮生成推理文本和可选代码；检测到完整代码块后立即停止本轮生成。
3. 在 Sandbox Fusion 中执行代码，将真实结果加上固定前缀并接回下一轮上下文。
4. 若模型给出最终答案，计算终局结果奖励；否则继续到最大交互轮数或长度。
5. 扫描每条轨迹的所有轮次；任一轮既无完整代码块又无最终答案，就标记为 void turn。
6. 含 void turn 的整条轨迹不进入 policy loss；其余轨迹按 GRPO 组内 advantage 与 feedback token mask 更新。
7. 重复 rollout 与更新；当平均响应长度进入平台期后，将最大长度从 16K 扩到 24K，并把最大交互轮数从 5 扩到 10。

### 它究竟解决了什么

- **数值稳定性**：把最容易含极低概率 token 的异常轨迹挡在反向传播之外。
- **粗粒度信用纠偏**：避免后期明显坍塌让整条轨迹承担负更新。
- **格式自举**：不需要先用 SFT 教会模型完整工具轨迹，规则本身就能淘汰严重失格样本。
- **低集成成本**：只依赖现有 parser 已经需要识别的代码块和最终答案边界，不训练额外模型。

它没有解决：有效轨迹内部不同轮次的精确归因、失败但有价值轨迹的利用、连续工具状态的价值估计，以及不可解析任务中的异常定义。

## 实验设计

### 训练数据与模型

| 项目 | 设置 |
| --- | --- |
| 训练数据 | SimpleRL 的 Math3-5；DeepScaleR 训练集 |
| 基座 | 未对齐 Qwen2.5-7B、Qwen2.5-32B |
| 范式 | 无 SFT 冷启动的 Zero RL |
| 工具 | Sandbox Fusion 异步 Python 解释器 |
| 框架 | VeRL + Search-R1 |
| 终局任务 | 可验证数学答案 |

### 关键超参数

![SimpleTIR fig08](fig/fig08.jpg)

> **图 4：附录 Table 6a 的完整训练超参数。** 图中同时给出 rollout、多轮长度与 PPO/GRPO 更新设置，是复现实验时最直接的配置核对表。[PDF p.22](zotero://open-pdf/library/items/NEGH7VBV?page=22)

| 超参数 | 数值 | 解释 |
| --- | ---: | --- |
| 初始最大响应长度 | 16,384 | 平台期后扩到 24K |
| 初始最大交互轮数 | 5 | 后续扩到 10 |
| rollout temperature | 1.0 | 保持候选多样性 |
| train batch size | 512 | 正文也称 rollout batch size 512 |
| sampling batch size | 1,280 | 每次采样的响应规模 |
| 每题 rollout 数 | 16 | 用于组内相对 advantage |
| PPO clip low/high | 0.2 / 0.28 | 非对称 clip 范围 |
| entropy coefficient | 0 | 不加显式熵奖励 |
| discount $\gamma$ | 1.0 | 不折扣终局回报 |
| GAE $\lambda$ | 1.0 | 附录报告值；正文未引入 critic |
| KL coefficient $\beta$ | 0 | 不对 reference policy 加 KL |
| PPO epochs | 4 | 每批样本复用四轮 |
| actor learning rate | $10^{-6}$ | 小学习率 |
| gradient clipping | 1 | 全局梯度裁剪 |
| mini update size | 128 | 正文单独报告 |

### 评测

评测覆盖 MATH500、AIME24、AIME25、Olympiad、AMC23 和 HMMT Feb 2025。温度设为 1，报告 average@32 以降低采样方差。[PDF p.8](zotero://open-pdf/library/items/NEGH7VBV?page=8)

基线分为三组：

- **非 TIR Zero RL**：SimpleRL-Zoo、DAPO，用来衡量工具交互相对纯文本推理的价值。
- **冷启动或专用数学模型上的 TIR RL**：ReTool、ToRL、Effective TIR、ARPO。它们的起点含 Math/Instruction specialization，不能只按最终分数归因算法优劣。
- **base model 上的 Zero RL + TIR**：ZeroTIR，是与 SimpleTIR 训练范式最接近的对照。

## 主实验结果

![SimpleTIR fig05](fig/fig05.jpg)

> **图 5：Table 1 主结果。** SimpleTIR-7B 在六个已报告数学基准上均超过同为 base-model Zero-TIR 的 ZeroTIR-7B；SimpleTIR-32B 也显著超过 ZeroTIR-32B。ReTool-32B 在 AIME24/25 仍更强，说明冷启动和数学专用起点的优势没有被完全消除。[PDF p.7](zotero://open-pdf/library/items/NEGH7VBV?page=7)

### Qwen2.5-7B 路线

| 方法               | 起点        | TIR   | Zero RL |   AIME24 |   AIME25 |  MATH500 | Olympiad |    AMC23 |   HMMT25 |
| ---------------- | --------- | ----- | ------- | -------: | -------: | -------: | -------: | -------: | -------: |
| Qwen2.5-7B       | Base      | 否     | 未训练     |      3.2 |      1.1 |     51.9 |     15.4 |     21.7 |      0.0 |
| Qwen2.5-7B-TIR   | Base      | 是     | 未训练     |      1.7 |      0.6 |     18.0 |      6.2 |     10.8 |      1.9 |
| SimpleRL-Zoo-7B  | Base      | 否     | 是       |     15.6 |      未报告 |     78.2 |     40.4 |     62.5 |      未报告 |
| ToRL-7B          | Math-Inst | 是     | 否       |     40.2 |     27.9 |     82.2 |     49.9 |     75.0 |      未报告 |
| Effective TIR-7B | Math      | 是     | 否       |     42.3 |     29.2 |     86.4 |      未报告 |     74.2 |      未报告 |
| ARPO-7B          | Inst      | 是     | 否       |     30.0 |     30.0 |     78.8 |      未报告 |      未报告 |      未报告 |
| ZeroTIR-7B       | Base      | 是     | 是       |     39.6 |     25.0 |     80.2 |      未报告 |      未报告 |     22.5 |
| **SimpleTIR-7B** | **Base**  | **是** | **是**   | **50.5** | **30.9** | **88.4** | **54.8** | **79.1** | **29.7** |
|                  |           |       |         |          |          |          |          |          |          |

与最可比的 ZeroTIR-7B 相比，SimpleTIR 在 AIME24、AIME25、MATH500 和 HMMT25 分别提升 **10.9、5.9、8.2、7.2 个百分点**。它也超过 ToRL-7B 的全部五个共同报告指标，但 ToRL 从 Math-Inst 模型起步，二者训练数据、初始化与配方不同，不能把差值全归因于 void-turn filtering。

### Qwen2.5-32B 路线

| 方法 | 起点 | TIR | Zero RL | AIME24 | AIME25 | MATH500 | Olympiad | AMC23 | HMMT25 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-32B | Base | 否 | 未训练 | 4.2 | 1.6 | 43.1 | 17.8 | 28.0 | 0.2 |
| Qwen2.5-32B-TIR | Base | 是 | 未训练 | 7.1 | 5.0 | 37.0 | 16.9 | 20.0 | 5.2 |
| DAPO | Base | 否 | 是 | 50.0 | 未报告 | 未报告 | 未报告 | 未报告 | 未报告 |
| ReTool | Math-Inst | 是 | 否 | 67.0 | 49.3 | 未报告 | 未报告 | 未报告 | 未报告 |
| ZeroTIR-32B | Base | 是 | 是 | 48.0 | 27.0 | 87.8 | 未报告 | 未报告 | 20.0 |
| **SimpleTIR-32B** | **Base** | **是** | **是** | **59.9** | **49.2** | **92.9** | **63.7** | **91.6** | **34.6** |

SimpleTIR-32B 相对 ZeroTIR-32B 在 AIME24、AIME25、MATH500、HMMT25 分别提升 **11.9、22.2、5.1、14.6 个百分点**。但 ReTool-32B 的 AIME24 为 67.0，高于 SimpleTIR 的 59.9；AIME25 为 49.3，几乎与 49.2 持平。论文因此支持“Zero RL base 起点的强结果”，不支持“全面超过所有冷启动方法”。

> [!note] 关于摘要中的 22.1 -> 50.5
> 论文摘要和 Figure 1 将 22.1 称为同起点的 text-only/DAPO baseline，而 Table 1 没有列出对应的 DAPO-7B 行。这个数字可用于复述论文主张，但进行可复核表格比较时，应优先使用 Table 1 中完整报告的 ZeroTIR、ToRL 等结果，不能把 22.1 与原始 Qwen2.5-7B 的 3.2 混为一谈。

## 消融与训练分析

![SimpleTIR fig06](fig/fig06.jpg)

> **图 6：Table 2 消融。** Void-turn 整轨迹过滤在 AIME24 上达到 50.5，远高于 naive multi-turn 的 20.8、低概率过滤的 23.3、高 ratio 过滤的 26.3，以及“仅停止但不过滤”的 26.1。该表同时验证数值异常过滤不够，是否让失败轨迹进入 loss 才是关键。[PDF p.9](zotero://open-pdf/library/items/NEGH7VBV?page=9)

| 方法 | AIME24 | MATH500 | 相对 SimpleTIR 的含义 |
| --- | ---: | ---: | --- |
| **SimpleTIR-7B** | **50.5** | **88.4** | Void-turn 整轨迹过滤 |
| Naive Multi-Turn | 20.8 | 73.1 | 直接多轮 RLVR 会失稳 |
| Low Prob Filtering | 23.3 | 72.8 | token 概率阈值不能稳住训练 |
| High Ratio Filtering | 26.3 | 75.0 | importance ratio 阈值仍不足 |
| Stop Generation w/o Filtering | 26.1 | 77.3 | 只停止 rollout，错误信用仍进入 loss |

因为四个消融方法训练不稳定，作者报告的是 **1000 个梯度步内最高分**，不是统一最终 checkpoint。这使对比对消融方法更宽松，却也意味着表格不能反映训练末期的坍塌严重程度。

### 交互轮数扩展

Figure 5 比较最大 1、5、10 轮。响应长度和 MATH500 随允许轮数增加而上升，AIME24 则没有清晰受益；最大 10 轮的 run 是在 200 步时从最大 5 轮 checkpoint 恢复，而不是完全独立从头训练。因此可得出的结论是 **某些任务受益于更多工具反馈**，不是“轮数越多越好”。[PDF p.8-9](zotero://open-pdf/library/items/NEGH7VBV?page=8)

### Zero RL 行为多样性

![SimpleTIR fig07](fig/fig07.jpg)

> **图 7：三类涌现推理模式。** Cross Validation 用独立代码路径交叉验证，Progressive Reasoning 逐步求解子问题，Error Correction 在错误反馈后修正代码。图展示行为类型，频率结论还需结合 Table 3。[PDF p.10](zotero://open-pdf/library/items/NEGH7VBV?page=10)

| 模型 | Progressive Reasoning | Cross Verification | Error Correction |
| --- | ---: | ---: | ---: |
| ReTool | 18.9% | 82.4% | 25.8% |
| SimpleTIR-32B | **46.5%** | **86.0%** | **38.0%** |

作者只统计了最终答案正确的响应，并用 Claude-3.7-Sonnet 按提示模板自动分类；同一响应可包含多个模式，所以各列之和可超过 100%。结果支持 SimpleTIR 在 progressive reasoning 与 error correction 上更频繁，但不能直接推出这些行为导致了更高准确率，也不能排除分类器偏差。[PDF p.9-10](zotero://open-pdf/library/items/NEGH7VBV?page=9)

## 主要发现与原文证据

- **主要发现 1：多轮失稳来自工具反馈引发的条件分布漂移，而不是仅仅因为环境 token 被计入 loss。**
- **原文引用 1**：[PDF p.4](zotero://open-pdf/library/items/NEGH7VBV?page=4)

> “Because this feedback originates from an external interpreter, it can deviate significantly from the LLM's learned data distribution. Conditioned on such out-of-distribution (OOD) input, the model's subsequent generations can drift away from pretrained patterns, becoming highly stochastic and assigning unnaturally low probabilities to selected tokens.”

- **主要发现 2：SimpleTIR 的核心更新规则是整条过滤含 void turn 的轨迹。**
- **原文引用 2**：[PDF p.6](zotero://open-pdf/library/items/NEGH7VBV?page=6)

> “We then mask the policy loss for the entire trajectory, removing it from the batch before the GRPO update.”

- **主要发现 3：论文报告 Qwen2.5-7B 从 text-only baseline 的 22.1 提升到 AIME24 50.5。**
- **原文引用 3**：[PDF p.1](zotero://open-pdf/library/items/NEGH7VBV?page=1)

> “Extensive experiments show that SimpleTIR achieves state-of-the-art performance on challenging math reasoning benchmarks, notably elevating the AIME24 score from a text-only baseline of 22.1 to 50.5 when starting from the Qwen2.5-7B base model.”

- **主要发现 4：按低概率或高 ratio 做局部过滤，实验上都没有解决梯度爆炸。**
- **原文引用 4**：[PDF p.9](zotero://open-pdf/library/items/NEGH7VBV?page=9)

> “As shown in Fig. 5 (Bottom), these two filtering approach cannot resolve the issue of gradient explosion, exhibiting unstable curves of training scores.”

- **主要发现 5：在正确答案子集上，SimpleTIR-32B 比 ReTool 更常出现渐进推理和错误修正。**
- **原文引用 5**：[PDF p.10](zotero://open-pdf/library/items/NEGH7VBV?page=10)

> “Meanwhile, SimpleTIR-32B exhibits more instances of progressive reasoning and error correction. This illustrates the advantage of Zero RL, which preserves more diversity in reasoning patterns.”

## 与相关路线的有边界比较

| 路线 | 优化/归因单位 | 奖励与额外模型 | 与 SimpleTIR 的核心差异 | 可否直接比结果 |
| --- | --- | --- | --- | --- |
| DeepSeek-R1 / R1-Zero | 单轮长推理序列 | 可验证终局奖励；Zero RL | 建立 base model 直接 RL 的范式，但不处理外部工具反馈逐轮回灌造成的 OOD 漂移 | 否，任务与交互形式不同 |
| ToRL | 多轮工具轨迹，轨迹级奖励广播 | TIR RL 配方；Math-Inst 起点 | 强调扩展 tool-integrated RL；SimpleTIR 强调 base-model Zero RL 的稳定性门控 | Table 1 可看分数，但初始化不同 |
| Agent Lightning | 单次 LLM invocation/transition | credit assignment 模块；框架可接 PPO/GRPO | 重点是任意 Agent 的 trace 标准化与训练/运行解耦；SimpleTIR 是紧耦合数学 TIR 训练算法 | 否，系统目标与任务不同 |
| GTPO | turn-level reward 与 discounted return | 代码相似度自监督 reward shaping，无需 critic | 利用失败轨迹的部分正确代码，给有效轮次更细信用；SimpleTIR 直接丢弃含 void turn 的整条轨迹 | 否，GTPO 用 Instruct/cold-start 设置 |
| Turn-PPO | 整个 turn 是 action；turn-level GAE 与 clipping | learned critic/value head | 通过 critic 区分不同轮次难度并在响应级 clip；SimpleTIR critic-free，仍共享轨迹 advantage | 否，Turn-PPO 主测 WebShop/Sokoban |

### 与 DeepSeek-R1 的关系

SimpleTIR 继承的是 R1-Zero 的核心信念：base model 可以仅靠可验证结果奖励涌现推理，而不必先用 SFT 固定思维链。但一旦把外部工具输出接回上下文，训练分布出现新变量；SimpleTIR 解决的是 **Zero RL 从封闭文本推理走向闭环交互时的稳定性缺口**，不是替代 R1 的 reasoning RL 配方。[PDF p.10](zotero://open-pdf/library/items/NEGH7VBV?page=10)

### 与 ToRL 的关系

ToRL 和 Effective TIR 已证明在数学专用或 instruction-tuned 起点上做 TIR RL 可以取得高分。SimpleTIR 的新增点是从 unaligned Qwen2.5 base 直接训练，并解释 naive multi-turn 为何崩溃。Table 1 中 SimpleTIR-7B 高于 ToRL-7B，但两者起点不同，因此最稳妥的结论是：SimpleTIR 的 base-model Zero RL 路线具有竞争力，而不是单独的过滤规则已经全面优于 ToRL 配方。[PDF p.7,11](zotero://open-pdf/library/items/NEGH7VBV?page=7)

### 与 Agent Lightning 的关系

Agent Lightning 把任意 Agent 的一次 LLM 调用抽成 transition，并把 credit assignment 做成可替换模块；其价值是让 LangChain、AutoGen 等既有 runtime 不必重写进 RL 框架。SimpleTIR 则把完整 TIR 轨迹拼成统一 policy 序列，通过 feedback mask 和整轨迹过滤训练。前者解决 **训练接口与组件归因**，后者解决 **特定多轮 Python TIR 的异常轨迹稳定性**。一个合理组合是由 Agent Lightning 收集标准 transition，再把 SimpleTIR 式结构异常作为进入 credit module 前的质量信号；论文没有验证这种组合。

### 与 GTPO 的关系

GTPO 认为轨迹级统一 reward 太粗，给每轮分配规则奖励，用 discounted return 形成 turn advantage，并用失败/成功轨迹累积代码的 embedding 相似度给失败样本部分奖励。SimpleTIR 采取相反的保守策略：它不尝试从明显异常轨迹中提取信用，而是先删除。二者理论上互补：**先用 void-turn 过滤不可学习轨迹，再在剩余有效轨迹上做 GTPO 的 turn-level credit**；但这只是研究建议，不是现有实验结论。

### 与 Turn-PPO 的关系

Turn-PPO 把整轮响应作为高层 action，用 critic 在轮边界估值，以 GAE 计算 turn advantage，并在整个响应的 likelihood ratio 上做 clipping。它直接处理“不同轮贡献不同”，代价是训练 value model 且超参数更敏感。SimpleTIR 无 critic、接入便宜，但只在 void/non-void 层面纠正极端错误信用。两者可以形成从粗到细的层次：先过滤明显坏轨迹，再用 turn critic 处理有效轨迹内部的贡献差异；同样需要新实验验证。

## 局限性

### 论文明确承认

1. Void turn 是数学 TIR 中低概率 token 的代理，不能直接迁移到没有代码块或明确最终答案的任务。
2. 最大交互只有 10 轮，复杂 Agent 任务可能需要远更多步骤。
3. 训练依赖高并发代码 sandbox，解释器吞吐和可靠性直接限制 rollout。
4. 完全异步的 rollout 与 reward 计算仍未解决，未来还涉及内存管理、效率和信用分配。[PDF p.11](zotero://open-pdf/library/items/NEGH7VBV?page=11)

### 进一步判断

- **过滤会损失失败数据**：有些失败轨迹前半段包含稀有但正确的工具策略，整条丢弃提高稳定性，也降低了负样本利用率。
- **规则依赖 parser**：代码 fence、`final_answer` 和 `\boxed{}` 的解析错误会直接改变训练样本集合。论文未报告 false positive/false negative。
- **有效 batch 会动态缩水**：过滤发生在 rollout 后，坏轨迹已消耗 sandbox 和推理预算；若某批 void rate 很高，实际更新样本数可能下降。论文未系统报告过滤比例和吞吐变化。
- **工具反馈类型单一**：Python 输出相对确定且可验证；搜索结果、网页 DOM、数据库状态或多 Agent 消息的 OOD 结构更复杂。
- **行为多样性证据有限**：自动分类只看正确轨迹，且没有人工一致性审计，不能把频率差异当作因果机制。
- **主结果并非全同设置对照**：Table 1 混合 base、Math、Math-Inst 和 Inst 起点；最可信的是同为 base + Zero RL 的 ZeroTIR 对比。

## 复现要点

### 数据与模型

- 使用原始、未对齐的 Qwen2.5 base 权重，不能误换成 Instruct 或 Math 版本。
- 训练题来自 Math3-5 与 DeepScaleR；要记录去重、答案 parser 和各数据集混合比例，论文正文未完整展开这些处理。
- 每题 16 条 rollout，temperature 1；若组内全对或全错，advantage 的归一化处理必须与代码保持一致。

### 交互协议

- 不套 chat template；工具输出统一前缀为 `Code Execution Result:`。
- Python 必须是完整脚本并显式 `print()` 中间结果。
- 检测到完整代码块就停止模型生成，然后只追加 sandbox 的真实输出。
- 明确定义完整代码块、最终答案、EOS、超时、sandbox error 各自如何判定。
- `final_answer(...)` 与 `\boxed{...}` 都应被 parser 识别，否则会制造伪 void turn。

### 训练与日志

- 同时记录 AIME/MATH 验证分、gradient norm、min token probability、max importance ratio、平均长度、平均轮数、代码使用率和 void rate。
- 保留 naive multi-turn、low-prob filtering、high-ratio filtering、stop-only 四个消融，才能区分“停止节省计算”和“过滤纠正 loss”。
- 对过滤前后分别统计有效轨迹数与组内 reward 方差；否则无法判断提升来自更干净梯度还是有效 batch 组成变化。
- 复现 5 -> 10 轮扩展时，应注明 10 轮 run 从 200 步的 5 轮 checkpoint 恢复，不应当作独立从零训练。
- 评测温度 1、average@32；不能拿 pass@1 或 greedy 结果与 Table 1 直接比较。

## 对长程 Agentic RL 的启发

### 1. 环境 observation 是训练分布的一部分

Agentic RL 不应只设计 action space 和 reward。工具输出、错误栈、网页文本、日志、其他 Agent 消息都会成为后续 policy 的条件输入。即使这些 token 全部 mask，格式漂移仍会改变模型自己的动作分布。长程环境设计需要同时报告 observation schema、序列化规则、截断和异常规范化。

### 2. 先做可审计质量门，再做复杂信用分配

SimpleTIR 表明，一个高精度、低成本的结构事件可能比连续 token 阈值更有用。对更一般的 Agent，可寻找相似的原子失败信号：工具调用 JSON 不可解析、状态无变化、验证器未运行、文件未生成、重复执行同一失败动作。前提是这些规则必须能审计，并报告误杀率。

### 3. 过滤不能替代失败轨迹建模

10 轮以内的数学 TIR 可以承受整轨迹丢弃；数十到数百步任务的 rollout 昂贵，直接删除会浪费大量有效前缀。自然扩展是把 SimpleTIR 的异常检测与 GTPO/Turn-PPO/GraphGPO 类局部归因结合：异常点之后截断或降权，异常点之前的可验证进展继续学习。

### 4. 长程扩展首先受系统吞吐约束

从 5 轮扩到 10 轮已经需要 16K -> 24K 响应和高并发 sandbox。真正长程任务会同时放大上下文、环境延迟、rollout staleness、GPU 空转和内存压力。论文把 fully asynchronous rollout/reward computation 列为开放问题，这说明算法稳定只是必要条件，训练系统仍是主要瓶颈。

### 5. “更多轮”不是目标，“有效状态推进”才是

MATH500 随轮数增加而改善，AIME24 没有同样趋势。应评估每次工具调用是否降低不确定性、验证假设或推进状态，而不是把平均轮数或响应长度当作能力指标。对长程 Agent，更合适的指标包括有效工具调用率、错误恢复率、状态推进率、失败前有效前缀长度和单位成功的环境成本。

## 我的判断

### 最有启发的点

SimpleTIR 最有价值的不是“发现一个坏格式就删掉”，而是指出一个容易被忽略的事实：**环境反馈不参与梯度，不代表环境反馈不会伤害梯度。** 它通过改变后续 policy condition，把 OOD 风险传导到真正参与 loss 的 agent token。这个诊断对搜索、代码、GUI 和多 Agent 环境都值得优先检查。

### 方法优势

- 定义简单、可实现、几乎不增加模型计算。
- 与 GRPO/PPO 主体算法正交，容易加入已有 TIR pipeline。
- 同时处理异常大梯度与终局负奖励误伤前缀两个问题。
- 在 7B、32B 和多个数学基准上结果一致，消融方向完整。
- 不依赖 SFT，保留更大的行为探索空间。

### 方法弱点

- Void turn 是任务格式特定启发式，不是一般异常轨迹理论。
- 整轨迹过滤过于粗糙，无法利用失败轨迹中的正确前缀。
- 尚无开放式多工具、多环境、超 10 轮实验。
- 缺少过滤率、误判率、端到端吞吐与多随机种子方差报告。
- 行为多样性分析依赖单一外部 LLM 分类器。

### 综合评分

| 维度 | 分数 | 理由 |
| --- | ---: | --- |
| 创新性 | 8.2/10 | 用 void turn 连接 OOD 反馈、低概率 token 与整轨迹过滤，简单但抓住关键机制 |
| 技术质量 | 8.5/10 | 给出 logit 梯度分析、清晰 objective 和针对性消融；通用性理论仍有限 |
| 实验充分性 | 8.1/10 | 两种规模、六个数学基准和多组消融；缺多域、多种子与成本报告 |
| 可复现性 | 8.6/10 | 代码、模型、提示、完整超参数和 parser 逻辑较清晰 |
| 长程相关性 | 8.4/10 | 机制高度相关，但实证 horizon 仅 10 轮且环境单一 |
| **总体** | **8.4/10** | 是多轮 TIR 稳定训练的重要诊断与基线，应作为复杂信用分配方法前的质量门 |

> [!tip] 核心启示
> 多轮 Agent RL 的第一步不是立刻设计更复杂的 advantage，而是先证明进入反向传播的轨迹仍处于可学习分布，并用可审计的环境事件挡住已经坍塌的样本。
