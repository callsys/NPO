# BPO-v2：逐 token 平方残差

Last updated: 11/30/2026.

对应 Zotero 研究笔记《BPO-v2 · mismatch 修正 PMD 的逐 token 平方残差与完整梯度》。
在 [trainer anchor（R01，BPO-mismatch）](npo_trainer_anchor.md) 的基础上，只改变残差的聚合方式：
**每个 token 先平方自己的残差，再求和**。可与 [R02 双锚点](npo_dual_anchor.md) 的 `npo_anchor_mix < 1` 组合。

```yaml
actor_rollout_ref:
  actor:
    policy_loss:
      loss_mode: npo
      npo_anchor: trainer          # 必需；sampler anchor 会在配置校验时被拒绝
      npo_scope: token    # 默认 sequence，已有实验行为不变
```

## 目标与梯度

记实际 sampler 为 `mu`，本轮更新前的 trainer 为 `pi0`，长期 reference 为 `r`，当前 trainer 为 `pi`，
`K(p) = KL_topk_tail(mu || p)`。对回答 `i` 的每个有效 token `t`：

```text
h_it = log pi(y_it) - log pi0(y_it) + K(pi)_it - K(pi0)_it
b_it = log pi0(y_it) - log r(y_it) + K(pi0)_it - K(r)_it        # 仅 alpha < 1
f_it = h_it + (1 - alpha) * b_it

sequence（BPO-mismatch）: L = sum_i (eta*A_i - sum_t f_it)^2 / (2*eta) / N
token   （BPO-v2）      : L = sum_i sum_t (eta*A_i - f_it)^2 / (2*eta) / N
```

`N` 与原实现相同：`token-mean` 为全局有效 response token 数，`seq-mean-token-sum` 为全局有效回答数；
没有逐回答的 `1/T`。`A_i` 仍是回答级 GRPO/RLOO advantage，广播到该回答的所有有效 token。

实现直接对平方残差做 autograd（`pi0/r/mu/A` 全部冻结），梯度为

```text
grad L = -sum_i sum_t [A_i - f_it / eta] * grad h_it / N
grad h_it = grad log pi(y_it) - sum_v mu(v) grad log pi(v)      # sampler-centered score
```

即笔记第 12.3 节：权重里的 log-ratio 与两项 KL 只取当前位置。sequence 模式下同一条回答的所有 token
共用 `A_i - sum_k f_ik / eta`。与 `origin/bpo-v2` 分支的 detached-advantage PG＋SC surrogate 不同，
这里保留本分支“可微 KL 残差”的写法，所以 loss 数值就是平方目标本身，无需单独的 objective 指标。

## 与 sequence 模式的关系

在完整词表、固定 sampler、`phi=1` 的精确条件下（证明见笔记第 9、14 节）：

- 两种模式的 **population 梯度相同**，目标只差与参数无关的常数 `eta/2 * E[(T-1) * A^2]`；
- 单条样本梯度不同：sequence 多出 `k != t` 的交叉项 `f_ik * centered_score_it / eta`，其期望为零；
- 初始化 `pi = pi0` 时每个 `h_it = 0`，`alpha = 1` 下两者都退化为 SC-PG；
- v2 的最小值一般不为零（回答级奖励标签留下方差常数），PMD 解处是驻点而不是零残差。

这些等式在 top-k＋尾桶近似、组内均值 baseline（奖励项带 `(G-1)/G`）和有限 batch 下不自动成立；
v2 是否更稳定或奖励更高只能由训练实验回答。组合 `alpha < 1` 时沿用 R02 文档中关于
sampler-value surrogate 的边界说明。

## 监控

token 模式保留回答级 `actor/npo_H_mean`、`actor/npo_H_squared_mean`（`sum_t h_it`，便于与 sequence 实验对比）
和 `actor/npo_advantage_abs_mean`，并新增按全局有效 token 平均的
`actor/npo_token_{H_mean,H_squared_mean,residual_mean,residual_squared_mean,effective_advantage_abs_mean,feedback_abs_mean,advantage_sign_flipfrac}`；
`alpha < 1` 时再加 `actor/npo_token_{B_mean,B_squared_mean,reference_feedback_abs_mean}` 与回答级 `npo_B_*`。
回答级 `actor/npo_residual_*`、`npo_effective_advantage_abs_mean` 等只在 sequence 模式输出。
`actor/pg_loss` 在两种模式下常数项不同，不能直接比较数值。

## 入口

```bash
# BPO-v2（trainer anchor，token 残差，alpha=1）
bash integrations/azure/recipes/qwen3_4b_dapo/train_4node_npo_v2.sh --dry-run

# 同一入口的对照：只切回 sequence 即 BPO-mismatch
NPO_SCOPE=sequence bash integrations/azure/recipes/qwen3_4b_dapo/train_4node_npo_v2.sh --dry-run

# v2 + 长期 reference
NPO_ANCHOR_MIX=0.5 bash integrations/azure/recipes/qwen3_4b_dapo/train_4node_npo_v2.sh --dry-run
```

anchor/reference 的冻结生命周期、logits hook、worker 接线与 sequence 模式完全相同，没有改动。

## 代码与测试

- [核心 loss](../../verl/trainer/ppo/core_algos.py)：`compute_policy_loss_npo` 的 `scope == "token"` 分支。
- [配置](../../verl/workers/config/actor.py) 与 [校验](../../verl/utils/config.py)：`npo_scope`。
- [数学测试](../../tests/trainer/ppo/test_npo_v2_on_cpu.py)：独立 categorical oracle 的 loss/梯度、
  逐 token 局部性、初始化、穷举二步树上的 population 梯度相等与常数差、PMD 解驻点、
  microbatch 可加性、padding、配置校验。
- [FSDP/两进程 SP 接线](../../tests/workers/test_npo_residual_wiring_on_cpu.py) 与
  [recipe 配置](../../tests/integrations/azure/test_qwen3_dapo_npo_residual_recipe_on_cpu.py) 新增 token 参数化。

以上均为 CPU 验证；尚未运行 GPU 训练。
