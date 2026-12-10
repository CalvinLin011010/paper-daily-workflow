# SOAR 源码核对快照

- 上游仓库：<https://github.com/Mimasss2/SOAR>
- 核对的上游提交：`fbc153344a4c80c6f55f034ed898d1ebd2c6ecf5`（`master`）
- 范围：`SOAR/` 中的 8 个源码文件，覆盖 rollout、action 熵估计、GRPO advantage、策略损失、训练入口与配置。保留上游相对路径，方便对照引用。除训练脚本的示例 API key 字符串替换为 `<redacted>` 外，其余 7 个文件与上游提交逐字节一致。
- 这是用于方法核对的源码摘录，不是完整可运行仓库；未复制数据集、模型权重、工具服务的环境变量文件或 Git 元数据。

关键入口：

- [rollout 与 action 熵估计](SOAR/rl/verl/verl/workers/rollout/vllm_rollout/vllm_rollout_with_tools.py)
- [GRPO advantage 与训练顺序](SOAR/rl/verl/verl/trainer/ppo/ray_trainer.py)
- [已知序列的 logprob 前向计算](SOAR/rl/verl/verl/workers/actor/dp_actor.py)
- [策略损失](SOAR/rl/verl/verl/trainer/ppo/core_algos.py)
- [示例训练参数](SOAR/rl/scripts/3B_wiki_soar.sh)

## 代码核对结论

1. SOAR 只有被训练的策略模型，没有逐 token 打分的独立教师。示例脚本设置 GRPO、每题 `ROLLOUT_N=16` 和 observation 辅助权重 `0.2`。这不是 SDAR 方案中的 privileged teacher。
2. rollout 使用 vLLM 自回归生成，遇到工具调用后读取本次生成返回的候选 token logprob（配置 `logprobs=10`），估计 action 熵，并执行工具取得 observation。完整 rollout 收集后，把同一轨迹内各 action 的熵标准化，令较低熵 action 后的 observation 获得较高的辅助权重。
3. 代码里的 action 熵是近似代理量：`_calc_entropy` 对各 action token 的前若干候选项累加 `-p log p`，再除以 `log(vocab_size)`；没有对所有词表项求和，也没有按 action token 数除以长度。不能直接等同于论文所写的“每 token 全词表熵再取 action 平均”。
4. rollout 后，actor 对已知的 `prompt + response` 做因果前向；同一次批量前向可算出各位置 logits，再经 log-softmax 取对应已发生 token 的 logprob。训练所用的策略损失把终局 GRPO advantage 放在模型生成 token，把 action 熵导出的辅助 advantage 放在环境 observation token。后者是训练模型预测已观察到的环境文本，并非生成 observation。
