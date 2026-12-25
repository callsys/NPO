# 双锚点 Generalized BPO（R02）

Last updated: 11/10/2026.

本实现对应用户提供的 `NPO_分享资料/notes/R02_Generalized_NPO_Dual_Anchor.html`，
并参考 `review/两种修正_核对说明.md`。它在 [BPO residual](npo.md) 的回答级平方残差内
加入长期 reference 的中心化 log-ratio。默认实验入口**单独验证 R02，沿用 sampler anchor**。
[Trainer anchor（R01）](npo_trainer_anchor.md) 可显式启用，组合版的目标与原 R02 有区别，见下文。

## 目标与梯度

记实际采样分布为 `mu`，本轮冻结的局部锚点为 `q`，长期冻结 reference 为 `r`，当前 trainer 为 `pi`。
`C_mu[f](y) = f(y) - E_mu[f]`。完整词表下：

```text
H_i = sum_valid_t C_mu[log(pi/q)](y_t)
B_i = sum_valid_t C_mu[log(q/r)](y_t)
delta_i = eta * A_i - H_i - (1 - alpha) * B_i
L = sum_i delta_i^2 / (2 * eta) / N
N = 全局 optimizer minibatch 中的有效 response token 数
```

默认 `q = mu`、`alpha = 0.5`、`eta = 1`；`A = reward - group_mean` 使用 GRPO，**不除标准差**。
整条回答先求和再平方，token-mean 只决定外层的 `N`；没有按回答长度缩放 `H` 或 `B`。
`seq-mean-token-sum` 也可用，此时 `N` 为有效回答数。

只对当前 `pi` 求梯度，`mu/q/r/A` 全部冻结：

```text
grad L = -sum_i [A_i - (H_i + (1-alpha)*B_i)/eta] * grad H_i / N
```

因此，虽然 `B` 不求导，它仍然改变 centered score 前的系数。
这与在 loss 外加 `kl_loss_coef * KL(pi || r)` 不同；实现仍禁止额外 reference KL penalty。
R02 笔记用 `delta^2/2`，本实现沿用现有 BPO 的 `delta^2/(2*eta)`，保持基线可比。
固定 eta 时两者相差整体 eta 倍；默认 eta=1 时相同。扫描 eta 时需区分目标变化与梯度幅度变化。

原 R02 在 `mu = pi_old`、使用该策略的 value/advantage 等条件下，局部解析策略为：

```text
pi_star(a|s) proportional to pi_old(a|s)^alpha * r(a|s)^(1-alpha) * exp(eta*A_old(s,a))
```

当前 GRPO 回答级优势是已有实验的估计方式，不把上述 population 条件视为对实际训练效果的保证。

## Top-k＋尾部的实际计算

所有 KL 使用**同一份 rollout 记录的 mu top-k IDs、概率及一个聚合尾部**，不会改用 reference 自己的 top-k。
令 `K(p) = KL_topk_tail(mu || p)`：

| 局部锚点 | H 的每 token 增量 | B 的每 token 增量 |
| --- | --- | --- |
| sampler（默认） | `log pi(y) - log mu(y) + K(pi)` | `log mu(y) - log r(y) - K(r)` |
| trainer（R01＋R02） | `log pi(y) - log pi_old(y) + K(pi) - K(pi_old)` | `log pi_old(y) - log r(y) + K(pi_old) - K(r)` |

三种 forward 都复用同一个 `npo_topk_tail_kl`：采样 token logprob 与 KL 共用词表 normalizer，
response-sized 张量及残差使用 FP64；完整词表 workspace 至少使用 FP32。
若记录概率有小量舍入误差，sampler 的采样 token logprob 与 head 使用同一个归一化修正。
尾部的计算及数值容差沿用原 BPO 实现。

这是固定 head＋聚合 tail 分区上的 KL。仅在所有正概率 sampler token 单独保留时，才是完整词表 KL。
一般情况下，未保留 tail 内部的条件 KL，故 `H/B` 也含相应近似误差；两项的误差可能相消或叠加。
损失仍使用实际采样 token 的 logprob，而不是把采样 token 替换成 tail 类别。
增加 `NPO_TOPK` 可减少该近似，代价是采样数据量与计算量增加。

## 冻结和数据生命周期

1. vLLM 记录实际 sampler 的采样 token logprob、top-k 概率及覆盖信息。
2. 默认 sampler anchor 不做 trainer-old forward。可选 trainer anchor 先缓存 R01 的冻结统计量。
3. `npo_anchor_mix < 1` 时，即使独立 KL reward/loss 均关闭，也创建独立的 reference worker。
   它从原始 `actor_rollout_ref.model.path` 加载，与标准 reference 使用同一初始模型。
4. 在优势计算和 optimizer 更新之前，reference 做一次 no-grad forward。
   在 sampler 的 head 上计算 `K(r)` 并读取真实采样 token 的 `log r(y)`，缓存为
   `npo_ref_kl`、`npo_ref_log_probs`。这些 FP64 统计量保留完整 prediction-row 布局。
5. TransferQueue 将同一份缓存提供给本轮所有 minibatch/epoch。loss 在统一的 response mask 下提取有效 token，
   Ulysses SP 先 gather 全部 token，再计算回答级平方残差。reference 没有梯度。
6. 下一批 rollout 的前缀和 sampler 分区变化，因此重算统计量；**reference 权重始终不更新**。
   actor 的 checkpoint 恢复和向 rollout 同步权重不会更新 reference。

相对原版 sampler BPO，R02 多一份冻结模型和每 rollout 一次 reference forward；R01＋R02 多两次 forward。
新增 BPO 专用缓存为两个 FP64 标量/token，标准 reference 接口还保留 `ref_log_prob` 等输出；
不缓存完整词表或 reference top-k。
默认 reference 参数启用 CPU offload；forward 的瞬时显存峰值和吞吐仍需 GPU 实测。

恢复实验时必须保留原始 `model.path`（及其原始 revision/内容），通过正常 trainer checkpoint 恢复 actor。
如果把 `model.path` 改成训练中的 checkpoint，reference 也会被重新锚定，目标随之改变。
当前不支持独立 reference 路径；新入口默认 `trainer.resume_mode=disable`，避免误续跑其他实验。

## 配置与实验入口

代码全局默认 `npo_anchor_mix=1.0`，已有 BPO/R01 配置行为保持不变；R02 recipe 覆盖为 0.5。

```bash
# 检查 4 节点 × 8 卡的 R02 配置（不提交训练）
bash integrations/azure/recipes/qwen3_4b_dapo/train_4node_npo_dual_anchor.sh --dry-run

# R02：sampler anchor，沿用已有 GRPO 无 std 基线
NPO_ANCHOR_MIX=0.5 \
  bash integrations/azure/recipes/qwen3_4b_dapo/train_4node_npo_dual_anchor.sh

# 显式组合 R01＋R02
NPO_ANCHOR=trainer NPO_ANCHOR_MIX=0.5 \
  bash integrations/azure/recipes/qwen3_4b_dapo/train_npo_dual_anchor.sh --dry-run

# alpha=1 对照：不分配 reference，不做 reference forward
NPO_ANCHOR_MIX=1 \
  bash integrations/azure/recipes/qwen3_4b_dapo/train_4node_npo_dual_anchor.sh --dry-run
```

支持 `0 <= npo_anchor_mix <= 1`、同步 v1 FSDP/FSDP2、全参数训练。LoRA、异步 trainer、reference 静态 padding、
融合 logits 路径会明确报错，避免错误地冻结 reference 或丢失 logits。其他 BPO 限制沿用原实现。
最后追加的 Hydra overrides 优先；通用入口可通过 `NNODES` 等现有环境变量调整硬件配置。
四节点入口保持训练 batch、rollout 数量、优化器、长度与原 BPO 基线一致。

`alpha=1` 恢复原版 BPO 或 R01，且忽略 reference 缓存；`alpha=0` 使残差中的局部锚点代数抵消，
得到相对长期 reference 的中心化 log-ratio。如果局部锚点和 reference 分布完全相同，则 `B=0`，结果与 alpha 无关。
默认 sampler 路径仍可能有 sampler/trainer mismatch 导致的初始 `H`；**R02 本身不保证首个 minibatch 的 H=0**。

组合版的外层采样、优势估计与 centering 仍使用 `mu`，局部锚点则是 FSDP 的 `pi_old`。
它对应新的 sampler-value surrogate，不能直接沿用 `A_old` 的原 R02 同解证明。
R01 使相同 trainer logits 下 `H=0`；当 `B != 0` 时，R02 已有 reference 反馈，初始梯度也不必等于纯 SC。

## 监控和 review 入口

保留 `actor/npo_H_*`，新增 `actor/npo_B_mean`、`actor/npo_B_squared_mean`、
`actor/npo_reference_feedback_abs_mean`；`actor/npo_feedback_abs_mean` 统计完整的
`|H + (1-alpha)*B|/eta`，`npo_effective_advantage_abs_mean` 与 sign-flip 指标也使用完整残差。
`actor/npo_ref_kl` 是 reference forward 上按有效 token 平均的 `K(r)`，不是额外 loss。

- [核心 loss](../../verl/trainer/ppo/core_algos.py)：`compute_policy_loss_npo`。
- [精确 normalizer 与 frozen logits hook](../../verl/trainer/ppo/npo.py)。
- [reference 分配判断](../../verl/trainer/ppo/utils.py) 与 [worker 初始化](../../verl/workers/engine_workers.py)。
- [训练生命周期](../../verl/trainer/ppo/v1/trainer_base.py)：`_compute_ref_log_prob`。
- [loss 数据接线](../../verl/workers/utils/losses.py) 与 [配置校验](../../verl/utils/config.py)。
- [R02 数学和生命周期测试](../../tests/trainer/ppo/test_npo_dual_anchor_on_cpu.py)。
- [FSDP/两进程 SP 测试](../../tests/workers/test_npo_residual_wiring_on_cpu.py)。
- [实际 recipe 配置测试](../../tests/integrations/azure/test_qwen3_dapo_npo_residual_recipe_on_cpu.py)。

CPU 验证覆盖独立 categorical oracle 的 loss/梯度、几何混合锚点解析解、alpha 边界、冻结梯度、
不等长度/空回答 mask、reference 缓存生命周期、checkpoint 隔离、真实两进程 Gloo SP 及 Hydra recipe。
这些不替代 GPU 端到端训练；此分支尚未提交新实验，也没有 reward 曲线可以用于判断稳定性改善。

本次所选回归共 276 通过、1 跳过；Ruff、格式、Python 编译、脚本语法、配置生成、license、docstring、
device API 和 DataProto 检查通过。全仓文档日期检查仍因原有 `docs/algo/prompt_mean.md` 缺少日期而失败；
测试目录检查沿用现有 Azure 测试所需的 `integrations` allow-dir。

在仓库根目录可复跑以下测试（`PATH/PYTHONPATH` 同时供配置测试中的 Python 子进程使用）：

```bash
PATH="$PWD/.venv-prompt-mean/bin:$PATH" \
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OMP_NUM_THREADS=1 \
.venv-prompt-mean/bin/python -m pytest -p pytest_asyncio.plugin -q \
  tests/trainer/ppo/test_bpo_on_cpu.py \
  tests/trainer/ppo/test_npo_residual_on_cpu.py \
  tests/trainer/ppo/test_npo_trainer_anchor_on_cpu.py \
  tests/trainer/ppo/test_npo_dual_anchor_on_cpu.py \
  tests/workers/test_npo_residual_wiring_on_cpu.py \
  tests/integrations/azure/test_qwen3_dapo_bpo_recipe_on_cpu.py \
  tests/integrations/azure/test_qwen3_dapo_npo_residual_recipe_on_cpu.py \
  tests/trainer/ppo/test_score_centering_on_cpu.py \
  tests/trainer/ppo/test_score_centering_config_on_cpu.py \
  tests/workers/test_score_centering_wiring_on_cpu.py \
  tests/workers/config/test_actor_config_on_cpu.py \
  tests/utils/test_config_on_cpu.py
```
