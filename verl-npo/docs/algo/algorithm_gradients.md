# 主要算法版本的梯度对比

Last updated: 12/01/2026.

本页把统一入口 `train_algo.sh` 的六个算法版本写成同一种形式，便于逐项核对实现。
每条公式都有对应的 CPU 测试（[`test_algorithm_gradients_on_cpu.py`](../../tests/trainer/ppo/test_algorithm_gradients_on_cpu.py)）：
测试按本页表格写出权重，再与训练实际调用的 loss 函数的 autograd 梯度比较。

## 记号

| 记号 | 含义 | 是否求导 |
| --- | --- | --- |
| `mu` | 实际产生 rollout 的 sampler（vLLM 处理后的概率） | 冻结 |
| `pi` | 当前 trainer | 求导 |
| `pi0` | 本轮 rollout 第一次更新前的 trainer，每轮 rollout 缓存一次 | 冻结 |
| `r` | 长期 reference，始终是原始 `model.path` 的权重 | 冻结 |
| `A_i` | 回答 `i` 的 GRPO advantage：`R_i - 组内均值`，**不除 std**，广播到该回答所有 token | 冻结 |
| `eta`、`alpha` | `eta` 固定为 1（代码中没有这个参数）、`npo_anchor_mix`（局部锚点权重） | 常数 |
| `N` | 全局 optimizer minibatch 的有效 response token 数（`token-mean`） | — |
| `H` | 该前缀记录的 sampler top-k（默认 128）token 集合；其余为 tail | — |

**centered score**。在下面“数值边界”所列条件之内，六个版本反向传播的是同一个量：

```text
u~_it = grad log pi(y_it) - sum_v mu~_it(v) * grad log pi(v)
mu~(v) = mu(v)             , v 在 H 内
mu~(v) = rho * pi(v)       , v 在 tail；rho = (1 - mu(H)) / (1 - pi(H))
```

即 head 用记录的 sampler 概率，tail 用 trainer 的 tail 按 sampler 的 tail 质量缩放。对 logits 的导数是
`onehot(y_it) - mu~_it`。完整记录（`H` 为全词表）时 `mu~ = mu`，这就是精确的 sampler-centered score。
SC 的 centering 项与 BPO 的 top-k＋尾桶 KL 给出**同一个** `mu~`：
`grad KL_bucket(mu || pi) = -sum_v mu~(v) grad log pi(v)`，因为
`mu_tail * grad log pi_tail = rho * sum_tail pi(v) grad log pi(v)`。

**数值边界（两条路径并非无条件相同）**。上面的等式是精确算术下的结论，实现上有三处差别：

- SC 路径（`score_centering_correction`）用 FP32，并把 `1 - mu(H)` 和 `1 - pi(H)` 都截到不小于 `1e-6` 再算 `rho`；
  BPO 路径（`_kl_chunk`）用 FP64，tail 质量直接由 tail logits 的 `logsumexp` 得到，没有下限。
- 因此当 **trainer 的 tail 质量小于 `1e-6` 而 sampler 的 tail 质量不小**时，SC 的 `rho` 被低估，tail 上的 centering
  几乎消失，两条路径的梯度出现实质差别。例：`z = [0, -1, -20]`、`mu = [0.65, 0.25, 0.10]`、`H = {0, 1}`、采样 token 0，
  BPO 的 logits 梯度是 `[-0.35, 0.25, 0.10]`，SC 是 `[-0.277, 0.277, 0.00015]`
  （`test_sc_and_npo_scores_diverge_when_the_trainer_tail_is_below_the_floor`）。
- 两边 tail 质量都小于 `1e-6` 时 `rho` 被截成 1，但 tail 项本身的量级不超过 `1e-6`，差别可忽略。

所以“更新前 trainer 锚点的 BPO 等于 SC”只在这个边界之内成立；越界的 token 上，SC 与 BPO 的差别不全来自残差反馈。
真实训练中越界 token 的比例没有测量过（日志里的 `actor/sc_sampler_tail_mass`、`actor/npo_train_tail_mass` 只是均值）。

**centered log-ratio**（BPO 的反馈；`K(p) = KL_bucket(mu || p)`）：

```text
h_it = log pi(y_it) - log q(y_it) + K(pi)_it - K(q)_it        # q 为局部锚点：mu 或 pi0；K(mu) = 0
b_it = log q(y_it) - log r(y_it) + K(q)_it - K(r)_it          # 局部锚点相对 reference，完全冻结
grad h_it = u~_it ,  grad b_it = 0
```

## 梯度对比

所有版本都是 `grad L = -(1/N) * sum_i sum_t W_it * u~_it`（TIS + SC 额外给 score 加权），差别只在权重：

| 版本 | `train_algo.sh` | 权重 `W_it` | 反馈范围 | 更新前（`pi = pi0`）的梯度 |
| --- | --- | --- | --- | --- |
| SC | `sc` | `A_i` | 无 | SC |
| TIS + SC | `tis-sc` | `A_i`，score 换成加权形式（见下） | 无 | 加权 SC |
| BPO（含 mismatch） | `bpo-sampler` | `A_i - (1/eta) * sum_k [log pi/mu + K(pi)]_ik` | 整条回答共享 | SC 减去 mismatch 反馈，一般不等于 SC |
| BPO（解决 mismatch） | `bpo-trainer` | `A_i - (1/eta) * sum_k [log pi/pi0 + K(pi) - K(pi0)]_ik` | 整条回答共享 | 数值边界内等于 SC |
| BPO-v2（解决 mismatch） | `bpo-v2` | `A_i - (1/eta) * [log pi/pi0 + K(pi) - K(pi0)]_it` | 只取当前 token | 数值边界内等于 SC |
| BPO-v2（带 alpha） | `bpo-v2-alpha` | `A_i - (1/eta) * [h_it + (1 - alpha) * b_it]`，`q = pi0` | 只取当前 token | SC 减去 `(1-alpha)/eta * b_it` |

说明：

- `bpo-sampler → bpo-trainer` 只把局部锚点从 `mu` 换成 `pi0`；`bpo-trainer → bpo-v2` 只把 `sum_k` 换成当前 `t`；
  `bpo-v2 → bpo-v2-alpha` 只在方括号里加 `(1 - alpha) * b_it`。`alpha = 1` 时最后一行退化为上一行。
- “更新前等于 SC”指同一个 minibatch、同一份 logits 下 `h_it = 0`；实际训练中 anchor forward 与训练 forward
  的 batching 不同，会有小的数值差。
- `bpo-trainer` 与 `bpo-v2` 在精确 population 条件下期望梯度相同，单条样本梯度相差交叉项
  `(1/eta) * sum_{k != t} h_ik * u~_it`（期望为零）。推导见 [BPO-v2](npo_v2.md)。

## 各版本的 loss 与实现位置

下面的 loss 都除以 `N`，`sg` 为 stop-gradient，求和遍历有效 response token。

### SC

```text
L = -(1/N) * sum_it A_i * [ log pi(y_it) - sum_{v in H} sg(mu(v) - rho * pi(v)) * log pi(v) ]
grad L = -(1/N) * sum_it A_i * u~_it
```

`rho * pi(v)` 一项使 tail 的 centering 落在 `mu~` 上：`sum_H pi grad log pi = -sum_tail pi grad log pi`。
配置：`loss_mode=bypass_mode`、`loss_type=reinforce`、`score_centering=true`、`rollout_is=null`。
代码：`score_centering_correction`（[score_centering.py](../../verl/trainer/ppo/score_centering.py)）产生 centering 项，
`compute_policy_loss_reinforce`（[core_algos.py](../../verl/trainer/ppo/core_algos.py)）计算
`-A * log_prob + A * sc_correction`。没有 PPO clipping。

### TIS + SC

```text
w(x) = min(x, c),  c = rollout_is_threshold = 2
w_it = sg( w(pi(y_it) / mu(y_it)) )                       # 采样 token，用记录的 mu(y)
L = -(1/N) * sum_it A_i * [ w_it * log pi(y_it) - sum_{v in H} sg(mu(v) * w(pi(v)/mu(v)) - a * pi(v)) * log pi(v) ]
a = rho * w(1 / rho)
grad L = -(1/N) * sum_it A_i * [ w_it * grad log pi(y_it) - sum_v mu~(v) * w(pi(v)/mu~(v)) * grad log pi(v) ]
```

即把 SC 里的 score 换成 `w * grad log pi` 再按 `mu~` 中心化；tail 上 `pi / mu~ = 1 / rho` 是常数。
`w` 每个 minibatch 用当前 `pi` 重新计算并 detach，不做 batch 归一化。
实现细节：采样 token 的 `log(pi/mu)` 先截到 `[-20, 20]` 再取指数（`rollout_corr_helper.py` 的 `SAFETY_BOUND`），
centering 项里 head 的 `w` 没有这一步；只有比值小于 `e^-20` 时两者才不同。`c → 无穷` 时不是 SC，而是
未截断的 IS 加权；`rollout_is=null` 才是 SC。
配置：在 SC 的基础上 `rollout_is=token`、`rollout_is_threshold=2.0`。
代码：`compute_rollout_correction_and_rejection_mask`（[rollout_corr_helper.py](../../verl/trainer/ppo/rollout_corr_helper.py)）
给出 `w_it`，`score_centering_weight_fn` 把同一个 `w` 用到 centering 项。

### BPO（含 mismatch）：sampler 锚点，整条回答共享反馈

```text
S_i = sum_t [ log pi(y_it) - log mu(y_it) + K(pi)_it ]
L = (1/N) * sum_i (eta * A_i - S_i)^2 / (2 * eta)
grad L = -(1/N) * sum_i (A_i - S_i / eta) * sum_t u~_it
```

`pi0 != mu` 时 `S_i` 在更新前就不为零，这就是 mismatch 带来的初始反馈。
配置：`loss_mode=npo`、`npo_anchor=sampler`、`npo_scope=sequence`、`npo_anchor_mix=1`。
代码：`compute_policy_loss_npo`；KL 与采样 token logprob 由 `npo_topk_tail_kl`
（[npo.py](../../verl/trainer/ppo/npo.py)）用同一个 normalizer 计算。说明见 [BPO residual](npo.md)。

### BPO（解决 mismatch）：trainer 锚点，整条回答共享反馈

```text
S_i = sum_t [ log pi(y_it) - log pi0(y_it) + K(pi)_it - K(pi0)_it ]
L = (1/N) * sum_i (eta * A_i - S_i)^2 / (2 * eta)
grad L = -(1/N) * sum_i (A_i - S_i / eta) * sum_t u~_it
```

centering 分布仍是 `mu`，只有锚点换成 `pi0`。`log pi0(y)` 与 `K(pi0)` 在每轮 rollout 的第一次更新前
用一次 no-grad forward 缓存（`_compute_npo_anchor`）。
配置：在上一版基础上 `npo_anchor=trainer`。说明见 [trainer anchor](npo_trainer_anchor.md)。

### BPO-v2（解决 mismatch）：trainer 锚点，逐 token 反馈

```text
h_it = log pi(y_it) - log pi0(y_it) + K(pi)_it - K(pi0)_it
L = (1/N) * sum_i sum_t (eta * A_i - h_it)^2 / (2 * eta)
grad L = -(1/N) * sum_i sum_t (A_i - h_it / eta) * u~_it
```

配置：在上一版基础上 `npo_scope=token`。代码：`compute_policy_loss_npo` 的
`scope == "token"` 分支。说明见 [BPO-v2](npo_v2.md)。

### BPO-v2（带 alpha）：再加长期 reference

```text
b_it = log pi0(y_it) - log r(y_it) + K(pi0)_it - K(r)_it
L = (1/N) * sum_i sum_t (eta * A_i - h_it - (1 - alpha) * b_it)^2 / (2 * eta)
grad L = -(1/N) * sum_i sum_t (A_i - [h_it + (1 - alpha) * b_it] / eta) * u~_it
```

`b_it` 不求导，但乘在 centered score 前面，所以它改变梯度；这不同于在 loss 外加 `KL(pi || r)` 惩罚。
局部 PMD 解为 `pi* ∝ pi0^alpha * r^(1-alpha) * exp(eta * A_mu)`。`log r(y)` 与 `K(r)` 由独立的冻结
reference worker 每轮 rollout 缓存一次（`_compute_ref_log_prob`）。
配置：在上一版基础上 `npo_anchor_mix=0.5`（`NPO_ANCHOR_MIX` 可调）。说明见 [双锚点](npo_dual_anchor.md)。

## 各版本共用的设置

`train_algo.sh` 对所有版本固定：GRPO advantage 不除 std、`token-mean`、无 KL loss、无 entropy、
`rollout.n=16`、256 prompt × 16 回答/step、512 回答/minibatch、8 次更新/step、LR `1e-6`、
sampler `temperature=1, top_p=1, top_k=-1`、记录 top-128。因此两次运行之间的差别就是上表的权重。
`grpo` 预设（PPO clipping，不属于上表）只作为基线保留。

## 检查清单

审阅某个版本时可以对照：

1. `train_algo.sh <algo> --dry-run` 解析出的 `policy_loss` 与 `rollout_correction` 是否与上面的“配置”一致。
   注意旧的 SC / TIS + SC recipe 用 `norm_adv_by_std_in_grpo=true`，统一入口用 `false`：
   旧 SC 结果不能当作新入口的对照，需要重跑
   （[`test_qwen3_dapo_algo_recipe_on_cpu.py`](../../tests/integrations/azure/test_qwen3_dapo_algo_recipe_on_cpu.py)）。
2. 权重 `W_it` 是否与表格一致（`test_algorithm_gradients_on_cpu.py` 的 `test_sc_row`、`test_tis_sc_row`、`test_npo_rows`）。
3. trainer 锚点两个版本在更新前是否退化为 SC，sampler 锚点是否不退化
   （`test_trainer_anchor_rows_reduce_to_sc_before_the_first_update`）。
4. 训练日志：SC 系列看 `actor/sc_*`，TIS 另有 `rollout_is_*`；BPO 系列看 `actor/npo_H_*`，
   v2 另有 `actor/npo_token_*`，带 alpha 另有 `actor/npo_*B_*` 与 `actor/npo_ref_kl`。

以上都是 CPU 上的数学与配置核对，不代表训练效果。
