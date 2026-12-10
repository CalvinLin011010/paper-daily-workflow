# SimpleTIR: End-to-End Reinforcement Learning for Multi-Turn Tool-Integrated Reasoning

Zhenghai Xue<sup>1\*</sup>, Longtao Zheng<sup>1\*</sup>, Qian Liu<sup>2†</sup>, Yingru Li<sup>2</sup>, Xiaosen Zheng<sup>2</sup>, Zejun Ma<sup>2</sup>, Bo An<sup>1</sup>

1Nanyang Technological University, Singapore 2TikTok, Singapore

Large Language Models (LLMs) can significantly improve their reasoning capabilities by interacting with external tools, a paradigm known as Tool-Integrated Reasoning (TIR). However, extending TIR to multi-turn scenarios using Reinforcement Learning (RL) is often hindered by training instability and performance collapse. We identify that such instability is primarily caused by a distributional drift from external tool feedback, leading to the generation of low-probability tokens. This issue compounds over successive turns, causing catastrophic gradient norm explosions that derail the training process. To address this challenge, we introduce SimpleTIR, a plug-and-play algorithm that stabilizes multi-turn TIR training. Its core strategy is to identify and filter out trajectories containing “void turns”, i.e., turns that yield neither a code block nor a final answer. By removing these problematic trajectories from the policy update, SimpleTIR efectively blocks the harmful, high-magnitude gradients, thus stabilizing the learning dynamics. Extensive experiments show that SimpleTIR achieves state-of-the-art performance on challenging math reasoning benchmarks, notably elevating the AIME24 score from a text-only baseline of 22.1 to 50.5 when starting from the Qwen2.5-7B base model. Furthermore, by avoiding the constraints of supervised fine-tuning, SimpleTIR encourages the model to discover diverse and sophisticated reasoning patterns, such as self-correction and cross-validation.

1 <sub>Date</sub>: Sep 2, 2025 <sub>Correspondence</sub>: Qian Liu (qian.liu@tiktok.com) <sub>Code</sub>: Github Repo <sub>Model</sub>: HuggingFace

## 1. Introduction

Training Large Language Models (LLMs) for <sub>multi-turn</sub> Tool-Integrated Reasoning (TIR) represents a promising frontier in Reinforcement Learning (RL). In this paradigm, LLMs iteratively reason, generate code, execute it, and utilize the output for informed reasoning in the subsequent turns. TIR addresses LLMs’ inherent limitations such as poor computational accuracy and knowledge cutofs. For example, by using a Python interpreter or a search engine, LLMs can perform precise mathematical computations or retrieve current information. Despite its clear potential, training LLMs for multi-turn TIR remains highly challenging due to frequent instability and gradient explosion issues (Wang et al., 2025, Mai et al., 2025, Baronio et al., 2025, Moonshot AI, 2025). One common solution is to “cold start” the model with Supervised Fine-Tuning (SFT) to enhance stability (Feng et al., 2025). However, this approach can constrain the model’s discovery of novel reasoning strategies, undermining a core benefit of Zero RL training: emergent problem-solving and diverse reasoning behaviors.

In this paper, we identify a core factor contributing to this training instability: the emergence and accumulation of extremely low-probability tokens. When external tool feedback is used as model input in multi-turn TIR, such input may deviate from the model’s pretrained data distribution. Although the tool feedback itself is masked when computing the policy loss (Jin et al., 2025, Mai et al., 2025), the model’s subsequent generations inherit this distributional shift, leading to increased stochasticity. Consequently, the model is more likely to sample low-probability tokens. This issue is compounded in the multi-turn loop, as these low-probability tokens are fed back as input, exacerbating the distributional shift in subsequent turns. We make theoretical analysis of the gradient norm on softmax logits, which is part of the total gradient regarding to model parameters, and find two dominating terms with negative correlations to token probabilities. This explains the gradient explosion issues observed in prior work.

Figure 1: Starting from Qwen2.5-7B base model, The training dynamics of SimpleTIR are highly stable, and it clearly outperforms the baseline method without TIR (DAPO). The gradient norm remains well-behaved with almost no spikes. In contrast, Naive Multi-turn Training not only sufers from unstable dynamics and catastrophic gradient norm explosions, but also fails to match the performance of the baseline without TIR.

Building on this analysis, we propose SimpleTIR, an efective trajectory filtering algorithm that stabilizes multi-turn TIR training. We observe that the accumulation of low-probability tokens and high generation stochasticity frequently results in what we define as a void turn: an LLM response that contains neither a complete code block nor a final answer. Typical examples include partial code, repetitive text, or incomplete responses caused by the premature sampling of an end-of-sequence (<sub>eos</sub>) token. The core strategy of SimpleTIR is to filter out trajectories containing void turns. By excluding these trajectories from the policy loss computation, SimpleTIR blocks the harmful, high-magnitude gradients associated with the problematic low-probability sequences, directly addressing the gradient explosion issue. This filtering approach is also general and plug-and-play, requiring minimal modifications to be integrated into existing training frameworks for improved stability and performance with almost no extra cost.

To demonstrate the efectiveness of SimpleTIR, we conduct comprehensive experiments on challenging mathematical reasoning tasks. When applied to the Qwen2.5-7B base model, SimpleTIR achieves stateof-the-art performance in multi-turn TIR, improving the AIME24 score from a text-only baseline of 22.1 to 50.5. Our ablation studies confirm that filtering trajectories with void turns is the crucial component for stabilizing training, overcoming the instability that plagues naive multi-turn approaches and enabling significant performance gains. Finally, we highlight a key advantage of our Zero RL approach. In contrast to methods that rely on a “cold-start” SFT phase, SimpleTIR encourages the model to discover novel and diverse reasoning patterns, such as cross-validation, progressive reasoning, and self-correction.

## 2. Preliminaries

End-to-end training of multi-turn Tool-Integrated Reasoning (TIR) agents with Reinforcement Learning (RL) is challenging due to its compositional structure. We therefore model the process as a <sub>Hierarchical</sub> <sub>Markov</sub> <sub>Decision</sub> <sub>Process</sub> (Hauskrecht et al., 1998), which separates decision-making into two levels: a high-level policy governing the sequence of conversational turns and a low-level policy for generating tokens within each turn.

## 2.1. Hierarchical MDP Formulation for Multi-Turn TIR

A full interaction trajectory is a sequence $o = ( q , l _ { 0 } , f _ { 0 } , \ldots , l _ { K - 1 } , f _ { K - 1 } )$ , where $l _ { k }$ is the model’s generated response at turn <sub>??</sub> and $f _ { k }$ is the subsequent tool feedback.

<sup>The</sup> high-level MDP<sup>,</sup> $\boldsymbol { \mathcal { M } } _ { H } = \langle \boldsymbol { S } _ { H } , \boldsymbol { \mathcal { A } } _ { H } , T _ { H } , R _ { H } , \boldsymbol { \gamma } _ { H } \rangle$ , operates at the turn level to govern the overall strategy.

<sup>•</sup> State $( S _ { k } ) \colon S _ { k } = \left( q , l _ { 0 } , f _ { 0 } , \ldots , l _ { k - 1 } , f _ { k - 1 } \right)$ . This represents the complete conversation history before the current turn.

<sup>•</sup> Action $( L _ { k } )$ : An option, or high-level sub-policy, that generates the entire response $l _ { k }$ for the current turn.

<sup>•</sup> Transition $( T _ { H } ) \colon S _ { k + 1 } = S _ { k } \circ \left( l _ { k } , f _ { k } \right)$ , where the state evolves by appending the generated response and its corresponding tool feedback.

<sup>•</sup> Reward $( R _ { H } ) \colon R ( o )$ , a terminal reward assigned to the final trajectory based on its overall success.

<sup>The</sup> low-level MDP<sup>,</sup> $\mathcal { M } _ { L } = \langle S _ { L } , \mathcal { A } _ { L } , T _ { L } , R _ { L } , \gamma _ { L } \rangle$ , operates at the token level to execute the chosen high-level action (Li et al., 2024).

<sup>•</sup> State $( s _ { t } ) \colon s _ { t } = S _ { k } \circ \left( a _ { 1 } , \ldots , a _ { t - 1 } \right)$ . This is the sequence of tokens generated so far within the current turn <sub>??</sub>.

<sup>•</sup> Action $( a _ { t } ) \colon a _ { t } \in { \mathcal { A } }$ , a single token selected from the model’s vocabulary.

<sup>•</sup> Transition $( T _ { L } ) \colon s _ { t + 1 } = s _ { t } \circ a _ { t } .$ , where the state evolves by deterministically appending the selected token.

<sup>•</sup> Reward $( R _ { L } ) \colon R _ { L } = 0$ . The low-level policy receives no intrinsic reward, as its only goal is to complete the high-level action.

In this framework, <sub>∘</sub> denotes concatenation, and we set the discount factor $\gamma = \gamma _ { H } = \gamma _ { L } = 1$ . We train a single, unified policy $\pi _ { \boldsymbol { \theta } } \big ( \boldsymbol { a } _ { t } | \boldsymbol { s } _ { t } \big )$ to implicitly solve this two-level problem.

## 2.2. Joint Policy Optimization and Feedback Masking

The unified policy $\pi _ { \theta }$ is trained using Group Relative Policy Optimization (GRPO) (DeepSeek-AI Team, 2025). GRPO circumvents the need for a learned value function (Li et al., 2024) by calculating the advantage based on the relative performance within a group of $G$ trajectories sampled from the same prompt. The advantage for trajectory $o _ { i }$ is $\begin{array} { r } { \hat { A } _ { i } = \frac { r _ { i } - \mathrm { m e a n } \left( \{ r _ { j } \} _ { j = 1 } ^ { G } \right) } { F _ { \mathrm { n o r m } } \left( \{ r _ { j } \} _ { j = 1 } ^ { G } \right) } } \end{array}$ , where $r _ { i }$ is the terminal reward from the high-level MDP.

A critical adaptation is required for the TIR setting. The policy is only responsible for generating response tokens $\left( l _ { k } \right)$ , not the environment-provided feedback tokens $( f _ { k } )$ . To ensure correct credit assignment, we employ <sub>feedback</sub> <sub>token</sub> <sub>masking</sub> (Jin et al., 2025, Mai et al., 2025). The loss is accumulated only over the timesteps corresponding to the agent’s actions, efectively excluding feedback tokens from the gradient computation.

This leads to our final training objective, ${ \mathcal { I } } _ { \mathrm { T I R } } ( \theta )$

$$
\mathcal{J}_{\mathrm{TIR}}(\theta) = \mathbb{E}_{\substack{q\sim q_{0},\\ \{o_{i}\}_{i = 1}^{G}\sim \pi_{\theta_{\mathrm{old}}}(\cdot |q)}}\left[\frac{1}{G}\sum_{i = 1}^{G}\frac{1}{\sum_{t}m_{i,t}}\sum_{t = 1}^{|o_{i}|}m_{i,t}\cdot L_{\mathrm{CLIP}}(\theta ,i,t)\right],\tag{1}
$$

where $m _ { i , t }$ is a binary mask that is <sub>1</sub> if the token at step <sub>??</sub> belongs to any response $l _ { k }$ and <sub>0</sub> otherwise. The term $L _ { \mathrm { C L I P } }$ is the standard clipped surrogate objective from PPO (Schulman et al., 2017, Wang et al., 2019):

$$
L _ {\mathrm{CLIP}} (\theta , i, t) = \min \left(\rho_ {i, t} (\theta) \hat {A} _ {i}, \mathrm{clip} (\rho_ {i, t} (\theta), 1 - \varepsilon , 1 + \varepsilon) \hat {A} _ {i}\right),\tag{2}
$$

with the importance sampling ratio $\begin{array} { r } { \rho _ { i , t } ( { \boldsymbol { \theta } } ) = \frac { \pi _ { \boldsymbol { \theta } } \left( o _ { i , t } | o _ { i , < t } \right) } { \pi _ { \boldsymbol { \theta } _ { \mathrm { o l d } } } \left( o _ { i , t } | o _ { i , < t } \right) } } \end{array}$

## 3. Methodology

We first diagnose a core source of instability in multi-turn TIR: the emergence of low-probability tokens. We demonstrate how these tokens drive gradient explosions and create a credit assignment dilemma during Zero-RL training. Building on this analysis, we introduce S impleT I R, a simple yet efective trajectory filtering method that stabilizes training while encouraging the model to develop sophisticated, multi-turn reasoning strategies.

## 3.1. The Emergence of Low-Probability Tokens in Multi-Turn TIR

The instability of multi-turn TIR training is a known challenge (Wang et al., 2025, Mai et al., 2025). To isolate the cause, we contrast it with a minimal, single-turn TIR setting where the model produces exactly one response containing reasoning and an optional code block. As shown in Fig. 2, the single-turn baseline trains smoothly and achieves reasonable performance, whereas the multi-turn equivalent sufers from performance collapse and recurring gradient spikes.

The key diference lies in the feedback loop. In multi-turn TIR, the tool feedback $f _ { k }$ from turn <sub>??</sub> is concatenated into the prompt for turn <sub>?? + 1</sub>. Because this feedback originates from an external interpreter, it can deviate significantly from the LLM’s learned data distribution. Conditioned on such out-of-distribution (OOD) input, the model’s subsequent generations can drift away from pretrained patterns, becoming highly stochastic and assigning unnaturally low probabilities to selected tokens.

We verify this phenomenon with a case study in Fig. 3. The tool feedback in the early turns contains tokens with extremely low probabilities, confirming their OOD nature. While masking the loss on these feedback tokens is a known practice (Jin et al., 2025, Mai et al., 2025), it is insuficient. The distributional drift it induces contaminates subsequent model generations. As seen in Fig. 3, while token probabilities in Turn 1 are high, low-probability segments emerge in the model’s own text in Turns 2 and 3. This compounding drift culminates in a collapsed, nonsensical response with extremely low token probabilities in Turn 4.

## 3.2. How Low-Probability Tokens Compromise Zero-RL Training

Having established the emergence of low-probability tokens, we now analyze their two primary detrimental efects on Zero-RL training: gradient explosion and misaligned credit assignment.

Figure 2: Training statistics comparing naive single-turn and multi-turn TIR. Single-turn training proceeds smoothly and achieves higher performance, while multi-turn training is unstable.
Figure 3: Visualization of token probabilities in a multi-turn TIR trajectory. The y-axis is log-scaled. Distributional drift from tool feedback in early turns leads to a collapse in token probabilities in later turns.

<sub>Gradient</sub> <sub>Explosion.</sub> A primary failure mode in multi-turn TIR is the explosion of gradient norms (Fig. 2). To formalize this, we analyze the policy gradient with respect to the pre-softmax logits <sub>??</sub> (Li, 2025).

Proposition 3.1. Consider a token ?? at timestep ?? of a trajectory $o _ { i }$ . The L2 norm of the policy gradient with respect to the logits $z _ { t }$ is:

$$
\| \nabla_ {\boldsymbol {z} _ {t}} \mathcal {J} _ {T I R} \| _ {2} = \frac {m _ {i , t}}{\sum_ {j} m _ {i , j}} \cdot \rho_ {i, t} (\theta) \cdot g _ {i, t} \cdot | \hat {A} _ {i} | \cdot \sqrt {1 - 2 P (c) + \sum_ {j \in \mathcal {A}} P (j) ^ {2}},\tag{3}
$$

where $m _ { i , t }$ is the feedback mask, $\rho _ { i , t } ( \boldsymbol { \theta } )$ is the importance ratio, $| \hat { A } _ { i } |$ is the absolute advantage, ?? is the policy’s probability distribution $\pi _ { \boldsymbol { \theta } } \big ( \cdot | o _ { i , < t } \big )$ , and $g _ { i , t }$ is a gating function active when the PPO update is not clipped.

Proposition 3.1 reveals that the gradient norm is highly sensitive to two factors that are exacerbated by low-probability tokens:

<sup>•</sup> Unclipped Importance Ratio: <sup>The</sup> <sup>ratio</sup> $\begin{array} { r } { \rho _ { i , t } ( \theta ) = \frac { \pi _ { \theta } \left( o _ { i , t } | o _ { i , < t } \right) } { \pi _ { \theta _ { \mathrm { o l d } } } \left( o _ { i , t } | o _ { i , < t } \right) } } \end{array}$ is a primary source of gradient spikes. For a negatively-rewarded trajectory $( \hat { A } _ { i } < 0 )$ , this ratio is unbounded from above. If token <sub>??</sub> was generated with a very low probability by the old policy, $\pi _ { \theta _ { \mathrm { o l d } } } ( c | \cdot )$ is minute. Even a small update to $\pi _ { \boldsymbol { \theta } } ( c | \cdot )$ can cause $\rho _ { i , t } ( \boldsymbol { \theta } )$ to explode, leading to the gradient spikes observed in training.

Figure 4: An overview of <sup>S</sup> <sup>imp</sup> <sup>leT</sup> <sup>IR</sup>. During the policy update, <sup>S</sup> <sup>im p</sup> <sup>l eT</sup> <sup>IR</sup> identifies and filters out entire Emergent Multi-Turn Reasoning Patternstrajectories that contain a void turn—an LLM response that fails to produce either a complete code block or a final answer.

• <sub>Sustained</sub> <sub>High</sub> <sub>Gradient</sub> <sub>Norm:</sub> The probability-dependent term, $\begin{array} { r } { \sqrt { 1 - 2 P ( c ) + \sum _ { j } P ( j ) ^ { 2 } } } \end{array}$ <sup>ction</sup> <sup>Loop</sup>, can sustain <sub>Code 1 Code 2 Code 1</sub>large gradients. When the policy assigns a low probability to the sampled token $c , 1 - 2 P ( c )$ nears its <sub>solve\_a() solve\_b() solve\_step1() buggy\_func()</sub>maximum of 1. If the policy is otherwise confident (i.e., the distribution is sharp), the collision probability $\textstyle \sum _ { j } P ( j ) ^ { 2 }$ <sub>Result 1</sub>remains large, preventing the gradient norm from diminishing and thus contributing to unstable training (Li, 2025).

Result 2<sub>Misaligned</sub> <sub>Credit</sub> <sub>Assignment.</sub> Beyond gradient instability, low-probability tokens introduce a severe Validated Results <sub>Code 3</sub> credit assignment problem. As seen in Fig. 3, these tokens are more prevalent in later turns. With a sparse, <sub>solve\_step3()</sub>terminal reward, a trajectory that fails in its final turns receives a single negative reward for the entire sequence. This signal does not distinguish between correct, high-probability reasoning in early turns and the faulty, low-probability tokens that caused the eventual failure. This dynamic unfairly penalizes valid multi-turn behavior, causing the policy to collapse toward safer, single-turn generations.

## 3.3. SimpleTIR: Stabilizing Training by Filtering Void Turns

Given that low-probability tokens are the root cause, simple heuristics like masking high-perplexity trajectories or clipping the importance ratio may seem appealing. While efective in some contexts (Zheng et al., 2025a, Zhang et al., 2025), we show in Fig. 5 (bottom) that these methods fail to resolve instability in multi-turn TIR, as their thresholds are dificult to tune and they do not solve the credit assignment problem.

A more robust filtering criterion is needed. We observe that the collapsed Turn 4 in Fig. 3 follows a turn that produced neither a tool call nor a final answer. Intuitively, such a turn makes no progress in the reasoning process. We define these as <sub>void</sub> <sub>turns</sub>. A void turn is often a symptom of distributional drift, where high generation stochasticity leads to a premature end-of-sequence token. Because void turns are rare in successful trajectories but indicative of abnormal ones, they serve as a powerful heuristic for identifying problematic trajectories.

This insight leads to the S impleT I R algorithm, illustrated in Fig. 4. The procedure is simple: for each sampled trajectory, we inspect its turns. If any turn contains neither a complete code block nor a final answer, it is labeled a void turn. We then <sub>mask</sub> <sub>the</sub> <sub>policy</sub> <sub>loss</sub> <sub>for</sub> <sub>the</sub> <sub>entire</sub> <sub>trajectory</sub>, removing it from the batch before the GRPO update. This single step simultaneously prevents the large gradients from low-probability tokens from backpropagating and corrects misaligned credit assignment by ensuring successful early turns are not penalized for a later collapse. S impleT I R’s filtering approach is agnostic to the specific RL algorithm used and is orthogonal to other recent improvements in RL for LLM reasoning (Zheng et al., 2025a, Yao

Table 1: Performance comparison on various math benchmarks. Check and cross marks in the “TIR” column refers to whether the method involves TIR during training and evaluation. Slash, check, and cross marks in the “Zero RL” column refers to whether the model is untrained, trained with the Zero RL setting, or trained with other settings. The “From” column indicates the type of We fill the scores with - if they are not provided in respective reports.

<table><tr><td>Model</td><td>TIR</td><td>Zero RL</td><td>From</td><td>AIME24</td><td>AIME25</td><td>MATH500</td><td>Olympiad</td><td>AMC23</td><td>Hmmt 25</td></tr><tr><td colspan="10">Models based on Qwen2.5-7B</td></tr><tr><td>Qwen2.5-7B</td><td>✕</td><td>/</td><td>Base</td><td>3.2</td><td>1.1</td><td>51.9</td><td>15.4</td><td>21.7</td><td>0.0</td></tr><tr><td>Qwen2.5-7B-TIR</td><td>√</td><td>/</td><td>Base</td><td>1.7</td><td>0.6</td><td>18.0</td><td>6.2</td><td>10.8</td><td>1.9</td></tr><tr><td>SimpleRL-Zoo-7B</td><td>✕</td><td>√</td><td>Base</td><td>15.6</td><td>-</td><td>78.2</td><td>40.4</td><td>62.5</td><td>-</td></tr><tr><td>ToRL-7B</td><td>√</td><td>✕</td><td>Math-Inst</td><td>40.2</td><td>27.9</td><td>82.2</td><td>49.9</td><td>75.0</td><td>-</td></tr><tr><td>Effective TIR-7B</td><td>√</td><td>✕</td><td>Math</td><td>42.3</td><td>29.2</td><td>86.4</td><td>-</td><td>74.2</td><td>-</td></tr><tr><td>ARPO-7B</td><td>√</td><td>✕</td><td>Inst</td><td>30.0</td><td>30.0</td><td>78.8</td><td>-</td><td>-</td><td>-</td></tr><tr><td>ZeroTIR-7B</td><td>√</td><td>√</td><td>Base</td><td>39.6</td><td>25.0</td><td>80.2</td><td>-</td><td>-</td><td>22.5</td></tr><tr><td>SimpleTIR-7B</td><td>√</td><td>√</td><td>Base</td><td>50.5</td><td>30.9</td><td>88.4</td><td>54.8</td><td>79.1</td><td>29.7</td></tr><tr><td colspan="10">Models based on Qwen2.5-32B</td></tr><tr><td>Qwen2.5-32B</td><td>✕</td><td>/</td><td>Base</td><td>4.2</td><td>1.6</td><td>43.1</td><td>17.8</td><td>28.0</td><td>0.2</td></tr><tr><td>Qwen2.5-32B-TIR</td><td>√</td><td>/</td><td>Base</td><td>7.1</td><td>5.0</td><td>37.0</td><td>16.9</td><td>20.0</td><td>5.2</td></tr><tr><td>DAPO</td><td>✕</td><td>√</td><td>Base</td><td>50.0</td><td>-</td><td>-</td><td>-</td><td>-</td><td></td></tr><tr><td>ReTool</td><td>√</td><td>✕</td><td>Math-Inst</td><td>67.0</td><td>49.3</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>ZeroTIR-32B</td><td>√</td><td>√</td><td>Base</td><td>48</td><td>27</td><td>87.8</td><td>-</td><td>-</td><td>20.0</td></tr><tr><td>SimpleTIR-32B</td><td>√</td><td>√</td><td>Base</td><td>59.9</td><td>49.2</td><td>92.9</td><td>63.7</td><td>91.6</td><td>34.6</td></tr></table>

et al., 2025, Chen et al., 2025).

## 3.4. Implementation Details

To further enhance training stability and eficiency, we adopt several key practices. First, to avoid out-ofdistribution special tokens when using base models, we do not use chat templates. Instead, we prepend tool outputs with a simple prefix, “Code Execution Result:”. Second, to provide a shortcut for simple tasks and improve sample eficiency, we prepend every LLM-generated code block with a ‘final\_answer‘ function, allowing the model to terminate and answer within a single turn if possible. Finally, to prevent the model from hallucinating tool outputs, we strictly stop LLM generation after a complete code block is formed and always append the true, external tool feedback before the next turn begins.

## 4. Experiments

## 4.1. Setup

<sub>Training</sub> We prepare our training code with the VeRL (Sheng et al., 2024) and Search-R1 (Jin et al., 2025) framework. We use Sandbox Fusion as an asynchronous code interpreter. The training datasets are Math3-5 from SimpleRL (Zeng et al., 2025) and Deepscaler (Luo et al., 2025). SimpleTIR follows the Zero RL setting and uses the unaligned Qwen-2.5 series as the base models, including Qwen-2.5-7B and Qwen-2.5-32B. During training, the rollout batch size is set to 512, and the mini update size is set to 128. The maximum response length is initially set to 16K, with a maximum of five turns of code execution. When the average <sub>Evaluation</sub> Our evaluation is conducted on Math500 (Hendrycks et al., 2021), AIME24, AIME25, AMC23, and Hmmt Feb 25, using a temperature of 1 and reporting average@32 scores to reduce variance, following Yu et al. (2025). For comparison, we consider three categories of baselines. The first is non-TIR Zero RL, where we use SimpleRL-Zoo (Zeng et al., 2025) and DAPO (Yu et al., 2025) as representative baselines. The performance gap between these methods and SimpleTIR highlights the advantage of incorporating TIR in mathematical reasoning. The second category is TIR RL from cold-start or specialized models, which includes ReTool (Feng et al., 2025), collecting cold-start datasets for supervised finetuning on Qwen2.5-Math-32B Instruct, ARPO (Dong et al., 2025), finetuning Qwen2.5-7B-Instruct, as well as ToRL (Li et al., 2025b) and Efective CIR (Bai et al., 2025), both applying RL to the Qwen2.5-Math series. The final category is Zero RL with TIR, where, to the best of our knowledge, Zero-TIR (Mai et al., 2025) is the only method that strictly follows the Zero RL paradigm by training TIR models directly from base models. starting from unaligned base models when training TIR models.

Figure 5: Top: Training curves for SimpleTIR with diferent maximum number of turns. SimpleTIR with maximum 10 turns is resumed at 200 steps from SimpleTIR with maximum 5 turns. SimpleTIR clearly benefits from scaling interaction turns from 1 to 5. Bottom: The training curves for ablation studies in the first 320 steps. Trajectory filtering with high importance ratios or low probability tokens cannot resolve the challenge of training instability, while SimpleTIR sufers less from low probability tokens and gradient explosion.

response length plateaus, we increase the maximum response length to 24K and the largest number of turns to 10. Other training hyperparameters are in Appendix C.2.

## 4.2. Training Results

The training results are listed in Tab. 1. SimpleTIR demonstrates significant performance improvement over base models and outperform all baselines of Zero RL, either with or without TIR. SimpleTIR can also outperform baselines starting from Qwen2.5-Math-7B series, such as ToRL and Efective TIR. Comparing with methods not following Zero RL, it is shown that cold start significantly boosts performance, with ReTool-32B obtaining the highest scores on AIME24 and AIME25. The advantage of Zero RL over cold start lies in the diversity of reasoning patterns, as discussed in Sec. 4.4.

Table 2: Results of ablation studies. Considering the unstable training of ablated methods, we report the highest scores within 1000 gradient steps. “Naive Multi-Turn” directly applies RLVR in multi-turn TIR. “Low Prob” and “High Ratio” filtering refers to masking the policy loss on tokens with lowest probabilities or highest importance ratio.

<table><tr><td></td><td>SimpleTIR-7B</td><td>Naive Multi-Turn</td><td>Low Prob Filtering</td><td>High Ratio Filtering</td><td>Stop Generation w/o Filtering</td></tr><tr><td>AIME24</td><td>50.5</td><td>20.8</td><td>23.3</td><td>26.3</td><td>26.1</td></tr><tr><td>Math500</td><td>88.4</td><td>73.1</td><td>72.8</td><td>75.0</td><td>77.3</td></tr></table>

Table 3: Comparison of reasoning pattern frequencies in ReTool and SimpleTIR-32B responses. The summation of frequencies may exceed 100% as there may be more than one reasoning patterns in one response.

<table><tr><td></td><td>Progressive Reasoning (%)</td><td>Cross Verification (%)</td><td>Error Correction (%)</td></tr><tr><td>ReTool</td><td>18.9</td><td>82.4</td><td>25.8</td></tr><tr><td>SimpleTIR-32B</td><td>46.5</td><td>86.0</td><td>38.0</td></tr></table>

## 4.3. Training Curves and Ablation Studies

We show the training curve of SimpleTIR with 1, 5, and 10 turns of generation in Fig. 5 (Top). In all these settings, SimpleTIR exhibits constant and smooth increases of the average response length and performance scores. The average number of turns first arises quickly then remains constant for multi-turn SimpleTIR. We also observe that the response length and the Math500 score scales with more turns, while the AIME24 score does not benefit clearly. This indicates that diferent tasks require distinct reasoning patterns. Some may be solvable with few steps of reasoning, but others will take a number of external feedback before reaching the correct answer.

We also conduct ablation studies to demonstrate the efectiveness of trajectory filtering in SimpleTIR. We first investigate two alternative filtering criteria: high importance ratio and low token probabilities, as specified in the first paragraph of Sec. 3.3. As shown in Fig. 5 (Bottom), these two filtering approach cannot resolve the issue of gradient explosion, exhibiting unstable curves of training scores. SimpleTIR features a more stable curve of gradient norm, thanks to the mild token probability distributions. This demonstrates the efectiveness of void turn filtering in stabilizing multi-turn TIR training. We then consider an ablation method where LLM generation is terminated on void turns but resulting trajectories are not filtered when computing policy loss. According to the validation results in Tab. 2, this method is also inferior to SimpleTIR. This can be attributed to misaligned credit assignment since trajectories containing void turns can hardly obtain positive outcome. SimpleTIR handles such issue by masking the loss of whole responses containing void turns.

Figure 6: Demonstration of three reasoning patterns observed in responses generated by SimpleTIR.

Pattern 3: Error Correction Loop

## 4.4. Emergence of Diverse Reasoning Behaviors

Thanks to the framework of Zero RL training, SimpleTIR automatically reinforces useful reasoning patterns obtained in the pretraining phase, rather than sticking to predefined patterns in the SFT dataset. In Appendix B.2, we show SimpleTIR responses with diverse multi-turn reasoning behaviors. They are mostly combinations of the three main reasoning patterns illustrated in Figure 6, namely Cross Validation, Progressive Reasoning, and Error Correction.

We also use Claude-3.7-Sonnet to identify and count the frequency of reasoning patterns in responses generated by ReTool and SimpleTIR-32B. The responses are filtered so that they all lead to the correct final answer. Both models demonstrate a strong tendency to conduct multiple rounds of cross verification. Meanwhile, SimpleTIR-32B exhibits more instances of progressive reasoning and error correction. This illustrates the advantage of Zero RL, which preserves more diversity in reasoning patterns.

## 5. Related Work

## 5.1. Zero RL for LLM Reasoning

DeepSeek-R1 (DeepSeek-AI Team, 2025) first shows that starting from an unaligned base model, large-scale RL training with outcome reward can unlock emergent chain-of-thought reasoning ability. Such paradigm is later referred to as Zero RL. SimpleRL (Zeng et al., 2025) provides a reproducible cookbook to run Zero RL on various open-source base models. Open-Reasoner-Zero (Hu et al., 2025) proposes that vanilla PPO with GAE (<sub>?? = 1, ?? = 1</sub>) without KL regularization is suficient to scale up Zero RL training. DAPO (Yu et al., 2025) introduce several training details that makes Zero RL training stable and eficient, such as raising the high clip ratio of PPO and GRPO and filtering tasks with 0 or 100% solve rate. Dr. GRPO (Liu et al., 2025b) proposes to remove the length normalization term. SimpleTIR also follows the Zero RL pipeline and is orthogonal to training algorithms for Zero RL without TIR.

## 5.2. RL for Tool Integrated Reasoning

Several recent works focus on applying RL to improving the tool use ability of LLMs. Search-R1 (Jin et al., 2025) and R1-Search (Song et al., 2025) focus on question-answering tasks, utilizing the search tool. For mathematical reasoning tasks, python interpreter can be a useful tool to conduct numerical calculations or enumerations. ReTool (Feng et al., 2025) employs a cold-start SFT phase before RL. ToRL (Li et al., 2025b) and Efective CIR (Bai et al., 2025) explore training recipes on math-specialized bases. These pipelines often rely on domain data, instruction tuning, or other supervision that introduce bias and complexity; in contrast, Zero RL is more general yet notoriously unstable in multi-turn settings. Our work directly addresses this stability gap under Zero RL by filtering trajectories with void turns. ZeroTIR (Mai et al., 2025) is also explicitly framed in the Zero RL setting. It proposes several stabilizing techniques that are orthogonal to our approach. There is also a theoretical explanation (Lin and Xu, 2025) on why TIR is more efective than text-only reasoning. SimpleTIR serves as a good empirical evidence of their claim.

We leave related work on stabilizing RL training in Appendix A.

## 6. Conclusion

In this work, we introduce SimpleTIR, an RL framework designed to stabilize and enhance multi-turn TIR under the Zero RL setting. By addressing the key challenge of harmful negative samples via filtering out trajectories with void turns, our method achieves stable training dynamics and improves reasoning performance across a variety of mathematical benchmarks. Beyond state-of-the-art results starting from the Qwen2.5-7B model, SimpleTIR also encourages the emergence of diverse reasoning patterns. These results highlight the potential of end-to-end multi-turn TIR RL, without relying on cold-start human data, as a pathway to scalable and reliable multi-turn reasoning in future LLM agent development.

<sub>Limitations</sub> <sub>and</sub> <sub>Future</sub> <sub>Work</sub> While efective, our method has several limitations. First, we use void turns as an indicator of low-probability tokens in multi-turn TIR. However, this indicator may not be directly applicable to tasks beyond multi-turn TIR. Second, we currently restrict the maximum number of turns to 10 for mathematical reasoning, though more interactions may be required for complex multi-turn agent tasks. Third, our training relies on a highly parallel sandbox for code execution. Therefore, the development of a faster and more reliable sandbox is an important direction for future work. Finally, achieving fully asynchronous rollout and reward calculation remains an open challenge. These limitations raise additional concerns around rollout eficiency, memory management, and credit assignment, which we leave for future exploration.

<sub>Acknowledgement</sub> We thank Lang Feng and Jiacheng Xu for helpful discussions.

## References

Fei Bai, Yingqian Min, Beichen Zhang, Zhipeng Chen, Wayne Xin Zhao, Lei Fang, Zheng Liu, Zhongyuan Wang, and Ji-Rong Wen. Towards Efective Code-Integrated Reasoning. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2505.24480</sub>, 2025.

Carlo Baronio, Pietro Marsella, Ben Pan, and Silas Alberti. Multi-Turn RL Training for CUDA Kernel Generation. https://cognition.ai/blog/kevin-32b, 2025.

Aili Chen, Aonian Li, Bangwei Gong, Binyang Jiang, Bo Fei, Bo Yang, Boji Shan, Changqing Yu, Chao Wang, Cheng Zhu, et al. MiniMax-M1: Scaling Test-Time Compute Eficiently with Lightning Attention. <sub>arXiv</sub> preprint arXiv:2506.13585<sup>,</sup> <sup>2025.</sup>

Ganqu Cui, Yuchen Zhang, Jiacheng Chen, Lifan Yuan, Zhi Wang, Yuxin Zuo, Haozhan Li, Yuchen Fan, Huayu Chen, Weize Chen, et al. The Entropy Mechanism of Reinforcement Learning for Reasoning Language <sup>Models.</sup> arXiv preprint arXiv:2505.22617<sup>,</sup> <sup>2025.</sup>

DeepSeek-AI Team. DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning. arXiv preprint arXiv:2501.12948<sup>,</sup> <sup>2025.</sup>

Guanting Dong, Hangyu Mao, Kai Ma, Licheng Bao, Yifei Chen, Zhongyuan Wang, Zhongxia Chen, Jiazhen Du, Huiyang Wang, Fuzheng Zhang, Guorui Zhou, Yutao Zhu, Ji-Rong Wen, and Zhicheng Dou. Agentic reinforced policy optimization. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2507.19849</sub>, 2025.

Jiazhan Feng, Shijue Huang, Xingwei Qu, Ge Zhang, Yujia Qin, Baoquan Zhong, Chengquan Jiang, Jinxin Chi, and Wanjun Zhong. ReTool: Reinforcement Learning for Strategic Tool Use in LLMs. <sub>arXiv</sub> <sub>preprint</sub> arXiv:2504.11536<sup>,</sup> <sup>2025.</sup>

Milos Hauskrecht, Nicolas Meuleau, Leslie Pack Kaelbling, Thomas L. Dean, and Craig Boutilier. Hierarchical solution of markov decision processes using macro-actions. In <sub>UAI</sub>, 1998.

Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring Mathematical Problem Solving With the MATH Dataset. In <sub>NeurIPS</sub> <sub>Datasets</sub> <sub>and</sub> Benchmarks<sup>,</sup> <sup>2021.</sup>

Jingcheng Hu, Yinmin Zhang, Qi Han, Daxin Jiang, Xiangyu Zhang, and Heung-Yeung Shum. Open-Reasoner Zero: An Open Source Approach to Scaling Up Reinforcement Learning on the Base Model. <sub>arXiv</sub> <sub>preprint</sub> arXiv:2503.24290<sup>,</sup> <sup>2025.</sup>

Bowen Jin, Hansi Zeng, Zhenrui Yue, Dong Wang, Hamed Zamani, and Jiawei Han. Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2503.09516</sub>, 2025.

Qingbin Li, Rongkun Xue, Jie Wang, Ming Zhou, Zhi Li, Xiaofeng Ji, Yongqi Wang, Miao Liu, Zheming Yang, Minghui Qiu, et al. CURE: Critical-Token-Guided Re-concatenation for Entropy-collapse Prevention. <sub>arXiv</sub> preprint arXiv:2508.11016<sup>,</sup> <sup>2025a.</sup>

Xuefeng Li, Haoyang Zou, and Pengfei Liu. ToRL: Scaling Tool-Integrated RL. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2503.23383</sub>, 2025b.

Yingru Li. Logit Dynamics in Softmax Policy Gradient Methods. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2506.12912</sub>, 2025.

Ziniu Li, Tian Xu, Yushun Zhang, Zhihang Lin, Yang Yu, Ruoyu Sun, and Zhi-Quan Luo. ReMax: A Simple, Efective, and Eficient Reinforcement Learning Method for Aligning Large Language Models. In <sub>ICML</sub>, 2024.

Heng Lin and Zhongwen Xu. Understanding Tool-Integrated Reasoning. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2508.19201</sub>, 2025.

Mingjie Liu, Shizhe Diao, Ximing Lu, Jian Hu, Xin Dong, Yejin Choi, Jan Kautz, and Yi Dong. Prorl: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models. <sub>arXiv</sub> preprint arXiv:2505.24864<sup>,</sup> <sup>2025a.</sup>

Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. Understanding R1-Zero-like Training: A Critical Perspective. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2503.20783</sub>, 2025b.

Michael Luo, Sijun Tan, Justin Wong, Xiaoxiang Shi, William Y. Tang, Manan Roongta, Colin Cai, Jefrey Luo, Li Erran Li, Raluca Ada Popa, and Ion Stoica. DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL, 2025. Notion Blog.

Xinji Mai, Haotian Xu, Xing W, Weinong Wang, Yingying Zhang, and Wenqiang Zhang. Agent RL Scaling Law: Agent RL with Spontaneous Code Execution for Mathematical Problem Solving. <sub>arXiv</sub> <sub>preprint</sub> arXiv:2505.07773<sup>,</sup> <sup>2025.</sup>

Moonshot AI. Kimi-Researcher: End-to-End RL Training for Emerging Agentic Capabilities. <sub>https://</sub> moonshotai.github.io/Kimi-Researcher/<sup>,</sup> <sup>June</sup> <sup>2025.</sup>

John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal Policy Optimization <sup>Algorithms.</sup> arXiv preprint arXiv:1707.06347<sup>,</sup> <sup>2017.</sup>

Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. HybridFlow: A Flexible and Eficient RLHF Framework. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2409.19256</sub>, 2024.

Vaishnavi Shrivastava, Ahmed Awadallah, Vidhisha Balachandran, Shivam Garg, Harkirat Behl, and Dimitris Papailiopoulos. Sample More to Think Less: Group Filtered Policy Optimization for Concise Reasoning. arXiv preprint arXiv:2508.09726<sup>,</sup> <sup>2025.</sup>

Huatong Song, Jinhao Jiang, Yingqian Min, Jie Chen, Zhipeng Chen, Wayne Xin Zhao, Lei Fang, and Ji-Rong Wen. R1-Searcher: Incentivizing the Search Capability in LLMs via Reinforcement Learning. <sub>arXiv</sub> <sub>preprint</sub> arXiv:2503.05592<sup>,</sup> <sup>2025.</sup>

Qing Wang, Yingru Li, Jiechao Xiong, and Tong Zhang. Divergence-augmented policy optimization. <sub>Advances</sub> in Neural Information Processing Systems<sup>,</sup> <sup>32,</sup> <sup>2019.</sup>

Zihan Wang, Kangrui Wang, Qineng Wang, Pingyue Zhang, Linjie Li, Zhengyuan Yang, Xing Jin, Kefan Yu, Minh Nhat Nguyen, Licheng Liu, et al. RAGEN: Understanding Self-evolution in LLM Agents via Multi-turn <sup>Reinforcement</sup> <sup>Learning.</sup> arXiv preprint arXiv:2504.20073<sup>,</sup> <sup>2025.</sup>

Feng Yao, Liyuan Liu, Dinghuai Zhang, Chengyu Dong, and Jianfeng Gao. Your Eficient RL Framework Secretly Brings You Of-Policy RL Training. <sub>Feng</sub> <sub>Yao’s</sub> <sub>Notion</sub>, 2025.

Qiying Yu, Zheng Zhang, Ruofei Zhu, et al. DAPO: An Open-Source LLM Reinforcement Learning System at <sup>Scale.</sup> arXiv preprint arXiv:2503.14476<sup>,</sup> <sup>2025.</sup>

Weihao Zeng, Yuzhen Huang, Qian Liu, Wei Liu, Keqing He, Zejun Ma, and Junxian He. SimpleRL-Zoo: Investigating and Taming Zero Reinforcement Learning for Open Base Models in the Wild. <sub>arXiv</sub> <sub>preprint</sub> arXiv:2503.18892<sup>,</sup> <sup>2025.</sup>

Yifan Zhang, Xingyu Lu, Xiao Hu, Chaoyou Fu, Bin Wen, Tianke Zhang, Changyi Liu, Kaiyu Jiang, Kaibing Chen, Kaiyu Tang, Haojie Ding, Jiankang Chen, Fan Yang, Zhang Zhang, Tingting Gao, and Liang Wang. R1-Reward: Training Multimodal Reward Model Through Stable Reinforcement Learning. <sub>arXiv</sub> <sub>preprint</sub> arXiv:2505.02835<sup>,</sup> <sup>2025.</sup>

Yuzhong Zhao, Yue Liu, Junpeng Liu, Jingye Chen, Xun Wu, Yaru Hao, Tengchao Lv, Shaohan Huang, Lei Cui, Qixiang Ye, et al. Geometric-Mean Policy Optimization. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2507.20673</sub>, 2025.

Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, Kai Dang, Yuqiong Liu, Rui Men, An Yang, Jingren Zhou, and Junyang Lin. Group Sequence Policy Optimization. <sub>arXiv</sub> <sub>preprint</sub> arXiv:2507.18071<sup>,</sup> <sup>2025a.</sup>

Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, Kai Dang, Yuqiong Liu, Rui Men, An Yang, et al. Group Sequence Policy Optimization. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2507.18071</sub>, 2025b.

Xinyu Zhu, Mengzhou Xia, Zhepei Wei, Wei-Lin Chen, Danqi Chen, and Yu Meng. The Surprising Efectiveness of Negative Reinforcement in LLM Reasoning. <sub>arXiv</sub> <sub>preprint</sub> <sub>arXiv:2506.01347</sub>, 2025.

## A. Extended Related Work

## A.1. Stabilizing RL Training

Training instability is a significant challenge when applying RL to LLMs, often manifesting as entropy collapse and gradient norm explosions. Entropy-based methods explicitly maintain policy entropy or encourage re-generation at pivotal tokens to delay distributional narrowing (Cui et al., 2025, Li et al., 2025a, Liu et al., 2025a). Recent methods control the importance sampling ratio to reduce gradient variance and brittle updates by reweighting or constraining likelihood ratios, e.g., from token-level IS to sequence-level objectives and clipping (Yao et al., 2025, Chen et al., 2025, Zhao et al., 2025, Zheng et al., 2025b). Data and trajectory filtering stabilizes training by discarding uninformative or harmful samples, e.g., multi-sample-then-filter schemes (Shrivastava et al., 2025). From the perspective of the learning signal itself, negative-only gradient updates have been shown to improve stability and generalization without sacrificing exploration, and more generally to focus updates on low-probability/high-entropy branching tokens (Zhu et al., 2025). SimpleTIR departs from the above methods by targeting the root cause specific to TIR, i.e., distribution shift induced by external tool outputs compounded by multi-turn error accumulation. It is also orthogonal to entropy regularization, IS ratio control, and negative-gradient schemes.

## B. Example Responses

## B.1. Incomplete Response

We present representative failure cases that contain void turns, i.e., turns that produce neither a complete, executable code block nor a boxed final answer. These examples serve a diagnostic role: they illustrate how OOD tool feedback and compounding errors precipitate collapsed generations and gradient spikes during Zero RL. Tab. 4 shows a typical trajectory in which a void turn disrupts subsequent decoding and leads to corrupted outputs, motivating our trajectory filtering rule.

## B.2. Response with Emergent Reasoning Behaviors

We provide qualitative rollouts that demonstrate the diverse multi-turn behaviors SimpleTIR elicits without instruction-level biases. Tab 5 illustrates progressive reasoning with code improvement. Taken together with the quantitative pattern analysis in the main text, these cases substantiate our claim that Zero RL with TIR encourages richer strategies than cold-start SFT.

## C. Experiments

## C.1. Prompt for Multi-turn TIR Generation

We include the exact prompt template used to generate multi-turn TIR trajectories in Tab. 6b. The design emphasizes: (1) selective use of Python wrapped in triple backticks as complete scripts (with imports); (2) explicit printing of intermediate quantities so that execution feedback can guide later turns; and (3) a standardized answer channel (<sub>final\_answer(...)</sub> or \boxed{...}) that cleanly terminates trajectories when a solution is reached. These choices stabilize interaction with the interpreter, reduce format variance, and make it easy to detect valid tool calls versus void turns.

Table 4: An example from SimpleTIR-7B on AIME24 dataset. Responses generated in diferent turns are separated with a vertical line. Response Part-II contains a void turn, where no complete code blocks nor boxed answers are generated. Both in and after the void turn, the model generates corrupted responses.

<table><tr><td>Example #1 from AIME24 Dataset</td></tr><tr><td>Question:Eight circles of radius 34 are sequentially tangent, and two of the circles are tangent to AB and BC of triangle ABC, respectively. 2024 circles of radius 1 can be arranged in the same manner. The inradius of triangle ABC can be expressed as  $\frac{m}{n}$ , where m and n are relatively prime positive integers. Find  $m + n$ .</td></tr><tr><td>Labeled Answer:197</td></tr><tr><td>Model Output by SimpleTIR-7B (Part-I)</td></tr><tr><td>To solve this problem, we need to determine the inradius of triangle ABC given the arrangement of circles. Here is the step-by-step reasoning:**Understand the Geometry:**- We have eight circles of radius 34 that are tangent to each other sequentially, with two of them being tangent to the sides AB and BC of triangle ABC. - Additionally, 2024 circles of radius 1 can fit in the same manner.**Determine the Distance Between Centers of the Larger Circles:**- The centers of the eight tangent circles of radius 34 will form a chain where each circle is tangent to the next, meaning the distance between the centers of two consecutive circles is  $34 + 34 = 68$ . - Since there are 8 circles, the total distance from the center of the first circle to the center of the last circle would be  $68 \times (8 - 1) = 68 \times 7 = 476$ . However, we need to consider that the first circle is tangent to AB and the last circle is tangent to BC. This distance of 476 actually represents the length of the tangent chain along the line connecting the points of tangency on AB and BC.**Relate to Triangle ABC:**- If we look at the centers of these circles, they form a line parallel to BC and AB, and the distance between this line and either AB or BC is equal to the radius of the circles (34 for the larger circles, 1 for the smaller circles).**Calculate the Lengths:**- For the larger circles (radius 34):- The total distance connecting the points of tangency on AB and BC is effectively the distance between the parallel line formed by the centers of these circles and the line BC or AB, which is  $8 \times 34 = 272$  (since there are 8 circles, and each has a radius of 34, the total vertical distance covered would be the diameter of 7 circles if we think about it in terms of centers plus radius). However, since they are tangent to each other sequentially, the distance between the lines AB and BC (parallel to the line connecting the centers) should be  $34 + 34 \times (8 - 1) = 34 + 34 \times 7 = 34 \times 8 = 272$ .- For the smaller circles (radius 1):- Similarly, if we can fit 2024 circles of radius 1, the total vertical distance from the line of tangency on AB to the line of tangency on BC would be  $2024 \times 1 = 2024$ .**Inradius Relationship:**- The inradius r of triangle ABC is the radius of the inscribed circle. To find this, we need to understand how the heights and lengths of the triangle are affected by these tangent circles.- Let&#x27;s denote the length of AB = c, BC = a, and CA = b. The height from A to BC can be considered by looking at how the circles stack up vertically.- For the larger circles:- If two circles are tangent to AB and BC, the length along AB and BC would create a configuration where if you think about the points of tangency, the distance covered by the centers vertically for 8 circles should match up with the triangle height minus twice the radius (since the circles are also on the boundary of the triangle).</td></tr></table>

## C.2. Hyperparameters

We show the training hyperparameters of SimpleTIR in Tab. 6a. Below we explain the rationale behind the hyperparameters. We cap the initial max response length at 16,384 tokens to accommodate complete code blocks and verbose execution traces without premature truncation. Initial max interaction turns = 5 bounds episode length and compute while still allowing the model to plan, execute, and verify within a ......Some Response Omitted...... Given this, distance between sides should follow proportionally: Distance apart: smaller = 2024×1 Total height <sub>ℎ</sub> of the triangle 8×34 should include this detailed intermediary: Let’s re-evaluate and verify it step-by-step via coding:

```txt
Model Output by SimpleTIR-7B (Part-II)
```

```python
import sympy as sp
# Define the radius of larger and smaller circles
R_large = 34
R_small = 1
num_large_circles = 8
num_small_circles = 2024
# Total vertical distance covered by the larger circles' centers from base to the point of tangency
distance_large_centers = num_large_circles * (2 * R_large)
# How many points can fit in this same height but smaller the vertical line can stack:
distance_small_centers = num_small_circles * (2 * R_small)
# Height from tangency to the actual top parallel line keeping them tangent:
height_large = distance_large_centers # actually includes the tangency start:
height_small = distance_small_centers
# Deriving the total height by proportionality:
R_ratio = R_small / R_large
num_ratio = num_small_circles / num_large_circles
HR_length = (num_large_circles * 2 * R_large) # covering space.
H_effective = HR_length
# This total covers height only parallelly: from base and top distance:
h_total = HR_length
inradius = height_large / (num_ratio + 1)
inradius = sp.Rational(h_total / (num_ratio + 1))
print(f"calculated inradius: {inradius}")
```

Code execution result: calculated inradius: 4822752356869193/2251799813685248

This calculation seems overly complex; let’s simplify using simpler, geometric visualization and relationships: Simplified Geometric Relationship:

\*\*Large Circle Tangent Arrangement:\*\*

\- We have 8 circles of radius <sub>34</sub>, and 2 of these circles are tangent to <sub>????</sub> and <sub>????</sub>. The efective vertical distance taken by these circles, considering their arrangement repeating pattern of centers, is given by:

$$
8 \cdot (2 \cdot 3 4) = 8 \cdot 6 8
$$

\*\*Small Circle Arrangement:\*\*

\- For smaller circles of radius <sub>1</sub>, such that <sub>2024</sub> circles fit similarly: - The vertical distance arrangement for <sub>2024</sub> circles would be:

$$
2 0 2 4 \cdot 2 \cdot 1 = 2 0 2 4 \cdot 2 = 4 0 4 8
$$

......Some Response Omitted......

We repeat arranging parallel: Consider:

each pair arrangement, verifying circles top-height Even scan: If each arrangement euclidean , height method involving polygons: solved for ratio translating through unique noting: Combining parameters: This par; valid:

\(\frac{m}{n}\] sum ratio sorts in idlegate ration 1} . However, i’ sequential seek refining this calculation more consistently: iterating setup considered overall expression precise: Now we solve ensuring configurations understandable suggest circle distributions proportionally: If):

\- \( \( each step repeated configurations: compute \(largest Thus: We need to find side cognize area further on: triangle holds hold altitude relation contractive step:

single trajectory. We set rollout temperature = 1.0 to preserve diversity in candidate solutions and rely on selection/credit assignment rather than explicit entropy bonuses to drive exploration. Each update uses a sampling batch size of 1,280 responses with n = 16 rollouts per prompt, which yields broad coverage of tool-use strategies per input while keeping variance manageable.

We use standard PPO with clip ratio $= 0 . 2 / 0 . 2 8$ (low/high) to constrain policy updates; the slightly looser upper bound avoids over-penalizing advantageous moves identified by execution feedback. PPO epochs = 4 provide suficient reuse of samples without overfitting to batch noise. The train batch size = 512 balances gradient estimate quality and memory use. A small actor learning rate = 1e-6 and gradient clipping = 1 (global-norm) prevent instability from long-context backprop and occasional high-magnitude advantages produced by sparse rewards. We treat each dialogue as an undiscounted episodic task with $\gamma = 1 . 0 $ . We also set entropy coeficient = 0 and KL coeficient = 0. Exploration is instead induced by temperature and multi-rollout sampling.

## C.3. Prompt for Extracting Reasoning Patterns

To analyze behaviors systematically, in Tab. 7 we provide the prompt used to label reasoning behaviors in trajectories . It first enforces minimal bookkeeping (e.g., number of code blocks, whether any execution equals the final answer), then queries four patterns: decomposed sub-solves (with non-final execution), induction, self-verification, and bug-fixing via additional code. The constrained output format improves label consistency and allows fair frequency comparisons across methods.

Table 5: An example from SimpleTIR-7B on AIME24 dataset. It demonstrates the behavior of progressive reasoning and code improvement. Responses generated in diferent turns are separated with a vertical line.

Question: Let <sub>????????</sub> be a tetrahedron such that $A B = C D = { \sqrt { 4 1 } } , A C = B D = { \sqrt { 8 0 } } ,$ and $B C = A D = { \sqrt { 8 9 } }$ . There exists a point <sub>??</sub> inside the tetrahedron such that the distances from <sub>??</sub> to each of the faces of the tetrahedron are all equal. This distance can be written in the form $\frac { m { \sqrt { n } } } { p }$ , where $m , n ,$ and $p$ are positive integers, <sub>??</sub> and $p$ are relatively prime, and <sub>??</sub> is not divisible by the square of any prime. Find $m + n + p .$ Labeled Answer: 104

Model Output by SimpleTIR-7B (Part-I)

To solve the given problem, we need to find the distance from point <sub>??</sub> (which is the incenter of the tetrahedron <sub>????????</sub>) to each of the faces of the tetrahedron, given that the distances are all equal. This distance is the radius <sub>??</sub> of the inscribed sphere of the tetrahedron.

First, we need to determine the volume <sub>??</sub> of the tetrahedron and the surface area <sub>??</sub>. The formula for the radius <sub>??</sub> of the inscribed sphere is given by:

$$
r = \frac {3 V}{S}
$$

\### Step 1: Calculate the Volume <sub>??</sub> of the Tetrahedron

We can use the Cayley-Menger determinant to find the volume of the tetrahedron. The Cayley-Menger determinant for a tetrahedron with edge lengths $a , b , c , d , e , f$ (where $a = A B , b = A C , c = A D , d = B C , e = B D , f = C D )$ is given by:

$$
2 8 8 V ^ {2} = \left| \begin{array}{c c c c c} 0 & 1 & 1 & 1 & 1 \\ 1 & 0 & a ^ {2} & b ^ {2} & c ^ {2} \\ 1 & a ^ {2} & 0 & d ^ {2} & e ^ {2} \\ 1 & b ^ {2} & d ^ {2} & 0 & f ^ {2} \\ 1 & c ^ {2} & e ^ {2} & f ^ {2} & 0 \end{array} \right|
$$

Substituting $a = { \sqrt { 4 1 } } , b = { \sqrt { 8 0 } } , c = { \sqrt { 8 9 } } , d = { \sqrt { 8 9 } } , e = { \sqrt { 8 0 } } , f = { \sqrt { 4 1 } } ;$

$$
2 8 8 V ^ {2} = \left| \begin{array}{c c c c c} 0 & 1 & 1 & 1 & 1 \\ 1 & 0 & 4 1 & 8 0 & 8 9 \\ 1 & 4 1 & 0 & 8 9 & 8 0 \\ 1 & 8 0 & 8 9 & 0 & 4 1 \\ 1 & 8 9 & 8 0 & 4 1 & 0 \end{array} \right|
$$

We can calculate the determinant of the matrix:

```python
import sympy as sp

# Define the matrix
matrix = sp.Matrix([ [0, 1, 1, 1, 1], [1, 0, 41, 80, 89], [1, 41, 0, 89, 80], [1, 80, 89, 0, 41], [1, 89, 80, 41, 0]])

# Calculate the determinant
det = matrix.det()

# Volume squared
V_squared = det / 288

# Volume
V = sp.sqrt(V_squared)

print(f"Volume V: {V}")
```

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Model Output by SimpleTIR-7B (Part-II)

### Step 2: Calculate the Surface Area S of the Tetrahedron
The surface area S is the sum of the areas of the four triangular faces. We can find the area of each triangle using Heron's formula.
For triangle ABC:
- AB = $\sqrt{41}$ - AC = $\sqrt{80}$ - BC = $\sqrt{89}$
The semi-perimeter s is:
    $s = \frac{\sqrt{41} + \sqrt{80} + \sqrt{89}}{2}$
Using Heron's formula:
    $Area = \sqrt{s(s - AB)(s - AC)(s - BC)}$
We need to find the areas of triangles ABD, ACD, and BCD similarly. Let's calculate these areas step by step using Python.

import sympy as sp

# Define the edge lengths
AB = sp.sqrt(41)
AC = sp.sqrt(80)
AD = sp.sqrt(89)
BC = sp.sqrt(89)
BD = sp.sqrt(80)
CD = sp.sqrt(41)

# Function to compute the area of a triangle using Heron's formula
def triangle_area(a, b, c):
    s = (a + b + c) / 2
    area = sp.sqrt(s * (s - a) * (s - b) * (s - c))
    return area

# Calculate the areas of the triangular faces
area_ABC = triangle_area(AB, AC, BC)
area_ABD = triangle_area(AB, AD, BD)
area_ACD = triangle_area(AC, AD, CD)
area_BCD = triangle_area(BC, BD, CD)

# Total surface area
S = area_ABC + area_ABD + area_ACD + area_BCD

print(f"Area of triangle ABC: {area_ABC}")
print(f"Area of triangle ABD: {area_ABD}")
print(f"Area of triangle ACD: {area_ACD}")
print(f"Area of triangle BCD: {area_BCD}")
print(f"Total surface area S: {S}")

Code Execution Result: Area of triangle ABC: sqrt(-sqrt(41)/2 + 2sqrt(5) + sqrt(89)/2)sqrt(sqrt(41)/2 + 2sqrt(5) + sqrt(89)/2)sqrt(-2sqrt(5) + sqrt(41)/2 + sqrt(89)/2)sqrt(-sqrt(89)/2 + sqrt(41)/2 + 2sqrt(5)) Area of triangle ABD: sqrt(-sqrt(41)/2 + 2sqrt(5) + sqrt(89)/2)
...This content has been truncated to stay below 512 characters...
)/2 + sqrt(89)/2)sqrt(-sqrt(89)/2 + sqrt(41)/2 + 2sqrt(5)) Total surface area S: 4sqrt(-sqrt(41)/2 + 2sqrt(5) + sqrt(89)/2)sqrt(sqrt(41)/2 + 2sqrt(5) + sqrt(89)/2)sqrt(-2sqrt(5) + sqrt(41)/2 + sqrt(89)/2)sqrt(-sqrt(89)/2 + sqrt(41)/2 + 2sqrt(5))

It appears the individual areas calculated by Heron's formula are quite complicated and expressed in a form needing simplification to find the total surface area S. Let's simplify the expressions to make the calculations clearer and ensure we obtain a numerical value for the surface area S. We can use simplify to get more manageable expressions and then compute the numerical value. Let's also calculate $r = \frac{3V}{S}$ step by step to simplify finding the equal distances. We know the volume $V = \frac{160}{3}$.
</div>

```txt
Model Output by SimpleTIR-7B (Part-III)
```

We will now simplify our approach and focus on calculating these areas numerically to find <sub>??</sub>. Afterward, we will compute <sub>??</sub> and ensure the result is in the required form $\frac { m { \sqrt { n } } } { p }$ . Let’s simplify our strategy and calculate this accurately in Python.

```python
import sympy as sp
# Define symbolic variables
sqrt_41 = sp.sqrt(41)
sqrt_80 = sp.sqrt(80)
sqrt_89 = sp.sqrt(89)

# Function to compute area using Heron's formula
def area_heron(a, b, c):
    s = (a + b + c) / 2
    area = sp.sqrt(s * (s - a) * (s - b) * (s - c))
    return sp.simplify(area)

# Calculate areas of the triangles
area_ABC = area_heron(sqrt_41, sqrt_80, sqrt_89)
area_ABD = area_heron(sqrt_41, sqrt_89, sqrt_80)
area_ACD = area_heron(sqrt_80, sqrt_89, sqrt_41)
area_BCD = area_heron(sqrt_89, sqrt_80, sqrt_41)

# Total surface area
S = area_ABC + area_ABD + area_ACD + area_BCD
# Volume
V = sp.Rational(160, 3)
# Radius of the inscribed sphere
r = 3 * V / S
# Simplify r
r_simplified = sp.simplify(r)
print("Radius r:", r_simplified)
```

Code Execution Result: Radius r: 20\*sqrt(21)/63

The radius <sub>??</sub> of the inscribed sphere is $\frac { 2 0 { \sqrt { 2 1 } } } { 6 3 }$

This is in the form $\frac { m { \sqrt { n } } } { p }$ , where $m = 2 0 , n = 2 1$ , and $p = 6 3$ . Here, <sub>??</sub> and $p$ are relatively prime, and <sub>??</sub> is not divisible by the square of any prime.

$$
m + n + p:
$$

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
$m + n + p = 20 + 21 + 63$
</div>

Let’s calculate this:

```python
import sympy as sp
# Values
m = 20
n = 21
p = 63
# Sum
result = m + n + p
print(result)
```

Code Execution Result: 104

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
The value of $m + n + p$ is 104.
</div>

This completes the solution. The distance from point <sub>??</sub> to each of the faces of the tetrahedron is $\frac { 2 0 { \sqrt { 2 1 } } } { 6 3 }$ , and the final answer is 104 <sup>.</sup>

Table 6: Key hyperparameters (left) and the prompt for generating multi-turn TIR responses (right).

(a) Key Hyperparameters

<table><tr><td>Hyperparameter</td><td>Value</td></tr><tr><td>Initial max response length</td><td>16384</td></tr><tr><td>Rollout Temperature</td><td>1</td></tr><tr><td>Initial max interaction turns</td><td>5</td></tr><tr><td>Train batch size</td><td>512</td></tr><tr><td>Sampling batch size</td><td>1280</td></tr><tr><td>Rollouts per prompt (n)</td><td>16</td></tr><tr><td>PPO clip ratio (low / high)</td><td>0.2 / 0.28</td></tr><tr><td>Entropy coefficient</td><td>0</td></tr><tr><td>Discount factor γ</td><td>1.0</td></tr><tr><td>GAE λ</td><td>1.0</td></tr><tr><td>KL coefficient (β)</td><td>0</td></tr><tr><td>PPO epochs</td><td>4</td></tr><tr><td>Actor learning rate</td><td>1e-6</td></tr><tr><td>Gradient Clipping</td><td>1</td></tr></table>

(b) The Prompt for Generating Multi-turn TIR Responses
```txt
Solve the following problem step by step. You now have the ability to selectively write executable Python code to enhance your reasoning process. The Python code will be executed by an external sandbox, and the output (after "Code execution result: ") is returned to aid your reasoning and help you arrive at the final answer. The Python code should be complete scripts, including necessary imports.

Code Format:
Each code snippet is wrapped between ``'. You need to use print() to output intermediate results.

Answer Format:
You can use the final_answer() function in the code to return your final answer. For example, to answer the User Question: What is the result of the 5 + 3 + 1294.678?, you can write:

answer = 5 + 3 + 1294.678
final_answer(answer)
```

## Table 7: The prompt that instructs Claude-3.7-Sonnet to extract reasoning patterns from the TIR trajectories.

```txt
I have a reasoning process of an LLM. The LLM can write code and get code execution result. According to the following reasoning process, please first answer the following questions:
1. Is the code execution result or interpreter output equal to the final answer?
2. How many code blocks are there in the reasoning process?
3. If there are several code blocks, are the code execution results all the same?

Format:
1. xxx
2. xxx
3. xxx

Please then determine whether the following reasoning process contains following four reasoning patterns:
1. Include at least two code blocks, each solving unique sub-questions. **Important: in such case, the code execution result or interpreter output should not be equal to the final answer**
2. Use induction, from special case to general conclusions
3. Use code or text to do self-verification
4. Write another code block when the previous code has some bugs

Format:
Reasoning Pattern 1: Yes/No
Reasoning Pattern 2: Yes/No
Reasoning Pattern 3: Yes/No
Reasoning Pattern 4: Yes/No

Please do not output any other words.

Reasoning process:
```