# Qwen3-0.6B Countdown Asynchronous RL Benchmark (`exp/countdown-async-noise-staleness`)

本目录提供一个**干净、参数无歧义**的异步 RL 评测环境，用于对比 `sc / tis-sc / bpo-trainer / bpo-v2 / rb-bpo-v2 / ema-bpo-v2 / bpo-v3-*` 在真实异步 + 权重噪声 + 大 staleness 下的表现，并内置 **Online 4-Domain NLL Eval**（训练中途实时输出 $\Delta\mathrm{NLL}$ / $\Delta\mathrm{NLL}^*$ / $\tau^*$ / Entropy）。

## 统一参数规范（全部以 `policy_update` = 1 次 `optimizer.step()` 为单位）

| 环境变量 | 默认值 | 含义 | 对应物理强度 |
|---|---:|---|---|
| `TOTAL_POLICY_UPDATES` | `1920` | 全程总参数更新次数 | 与原同步 `480 x 4` 完全对齐 |
| `PROMPTS_PER_UPDATE` | `16` | 每次更新的 prompt 数（×8 = 128 条轨迹） | 单步批大小 |
| `WEIGHT_SYNC_EVERY_UPDATES` | `16` | 每隔多少次 policy update 向独立 rollout 同步一次权重 | **Staleness 强度旋钮**（越大越过时） |
| `ASYNC_WARMUP_CYCLES` | `2` | 异步队列预填充的 sync cycle 数 | **Async 并发深度旋钮**（越大队列越深、批内 staleness 混合度越高） |
| `MAX_STALENESS_CYCLES` | `8` | 允许进入训练的最大 off-policy 年龄（单位：sync cycle） | 防止丢弃过时样本 |
| `SAMPLER_NOISE_SCALE` | `0.05` | 注入独立 rollout 权重的固定相对高斯噪声 | **Noise 强度旋钮**（validation 自动切干净权重） |
| `EMA_UPDATE_EVERY_UPDATES` | `1` | 每隔多少次 policy update 更新一次 `bpo-v3` EMA 锚点 | 默认 `1`（配 `NPO_BETA=0.99`，与 $0.96^{1/4}$ 等价且 Nesterov/SNR 单步位移精确） |
| `EVAL_EVERY_UPDATES` | `128` | 每隔多少次 policy update 触发验证集 Acc + **Online NLL Eval** | 全程共 15 个实时评测点 |
| `ONLINE_NLL_DOCS` | `40` | Online NLL 每域文档数（×4 域 = 160 篇，与 `ood_nll.py` 同语料） | 单次评测仅需 ~3–5 秒 |
| `OPTIMIZER` | `SGD` | `SGD`（`lr=1e-2`）或 `AdamW`（`lr=1e-6`） | 支持同优化器或生产优化器对照 |

## 推荐 3 档难度预设

- **标准档（Medium）**：`WEIGHT_SYNC_EVERY_UPDATES=16 ASYNC_WARMUP_CYCLES=2 SAMPLER_NOISE_SCALE=0.05`
- **高难档（Hard）**：`WEIGHT_SYNC_EVERY_UPDATES=32 ASYNC_WARMUP_CYCLES=3 SAMPLER_NOISE_SCALE=0.05`
- **极限档（Extreme）**：`WEIGHT_SYNC_EVERY_UPDATES=64 ASYNC_WARMUP_CYCLES=3 SAMPLER_NOISE_SCALE=0.08`

## Dry-Run 示例

```bash
WEIGHT_SYNC_EVERY_UPDATES=32 ASYNC_WARMUP_CYCLES=3 SAMPLER_NOISE_SCALE=0.05 \
  bash integrations/azure/recipes/qwen3_06b_countdown_async/train_async.sh npo --dry-run
```
