# NPO: method, configuration names, and where the code is

This page maps the paper to the library. It does not re-derive the method; see the paper for that.
Paths are relative to `verl-npo/`.

## Symbols and configuration names

All policy-loss options live under `actor_rollout_ref.actor.policy_loss.*`. The job files set them through
environment variables read by the recipe `integrations/azure/recipes/qwen3_4b_dapo/train_algo.sh`.

| Paper | Configuration key | Job variable | Value in the paper's NPO runs |
|---|---|---|---|
| NPO loss | `loss_mode=npo`, `npo_scope=token_rb`, `npo_anchor=trainer` | `ALGO=npo` | — |
| Memory decay β | `npo_beta` | `NPO_BETA` | 0.99 |
| Lookahead α | `npo_alpha` | `NPO_ALPHA` | 0.90 |
| Weight of a per-cycle local anchor relative to the Nesterov anchor (0 in NPO: Nesterov anchor only) | `npo_anchor_mix` | `NPO_ANCHOR_MIX` | 0.0 |
| Anchor update period | `npo_ema_update_every` | `EMA_UPDATE_EVERY_UPDATES` | 1 (every optimizer update) |
| Top-K of the behavior distribution stored per token | `rollout.topk_log_probs` | `SAMPLER_TOPK` | 128 |

`npo_anchor_mix` is not a hyperparameter of NPO. It is the weight of a second, local anchor (the trainer
weights at the start of a synchronization cycle); the Nesterov anchor gets weight `1 - npo_anchor_mix`. NPO
uses 0, i.e. the Nesterov anchor alone.
The KL weight is fixed at 1; there is no such parameter.

`ALGO=npo` resolves to:

```
actor_rollout_ref.actor.policy_loss.loss_mode=npo
actor_rollout_ref.actor.policy_loss.npo_kl_chunk_size=256
actor_rollout_ref.actor.policy_loss.npo_anchor=trainer
actor_rollout_ref.actor.policy_loss.npo_scope=token_rb
actor_rollout_ref.actor.policy_loss.npo_anchor_mix=0.0
actor_rollout_ref.actor.policy_loss.npo_beta=0.99
actor_rollout_ref.actor.policy_loss.npo_alpha=0.90
actor_rollout_ref.actor.use_fused_kernels=false
actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
actor_rollout_ref.rollout.topk_log_probs=128
algorithm.rollout_correction.bypass_mode=true
algorithm.rollout_correction.loss_type=npo
algorithm.rollout_correction.score_centering=false
algorithm.norm_adv_by_std_in_grpo=false          (shared default of all presets except bpo-paper)
actor_rollout_ref.actor.loss_agg_mode=token-mean  (shared default of all presets)
```

The defaults of the preset are the paper's values (β = 0.99, α = 0.90). The preset also emits the
`rollout_correction` settings on the actor side and `rollout.calculate_log_probs=true`, which the configuration
check requires. `python3 tools/show_config.py experiments/<group>/<method>` prints the complete list of
overrides of a run.

## The anchor

`verl/workers/engine_workers.py`, `ActorRolloutRefWorker.update_actor`.

The anchor φ is held in the `ref` worker's parameters. Two states are kept:

```
m ← β·m + (1−β)·θ          slow average, stored in FP32 in self._npo_nesterov_slow
φ ← α·θ + (1−α)·m          anchor, written to the ref parameters (cast to the ref dtype)
```

`m` is initialised from the ref parameters (the initial policy) on the first update. The update runs after
each optimizer step. With `npo_alpha=0` and `npo_beta=β` the anchor is a plain moving average.

The trainer computes the anchor's log-probabilities and KL terms once per rollout batch, before the
minibatch loop (`PPOTrainer._compute_ref_log_prob` in `verl/trainer/ppo/v1/trainer_base.py`).

## The loss

`verl/trainer/ppo/core_algos.py`, `compute_policy_loss_npo`; its docstring states the objective
and the aggregation. The variance term over the behavior distribution is computed in
`verl/trainer/ppo/npo.py`. Inputs are assembled in `verl/workers/utils/losses.py`, `ppo_loss`.

- The advantage is the group-centred reward (`compute_grpo_outcome_advantage`), not divided by the group
  standard deviation.
- The behavior distribution is the one recorded at generation time (`bypass_mode=true`): the sampler's
  top-128 tokens plus one tail bucket.
- Aggregation is `token-mean`: the sum of the per-token losses divided by the number of valid tokens.

## Compared methods

All presets are in `integrations/azure/recipes/qwen3_4b_dapo/train_algo.sh`.

| Paper name | `ALGO` | Loss function | Configuration |
|---|---|---|---|
| GRPO | `grpo` | `compute_policy_loss_vanilla` | clip 0.2; old log-probs recomputed by the trainer |
| GRPO† | `grpo-no-recompute` | same | old log-probs from the rollout sampler (`bypass_mode=true`) |
| GSPO | `gspo` | `compute_policy_loss_gspo` | clip 3e-4 / 4e-4; old log-probs recomputed by the trainer |
| GSPO† | `gspo` + `EXTRA_OVERRIDES` | same | `bypass_mode=true` added through `EXTRA_OVERRIDES` in the job file |
| SC | `sc` | `bypass_mode` loss, `score_centering=true` | REINFORCE with score centering, no importance weights |
| TIS-SC | `tis-sc` | same, `rollout_is=token` | truncated token importance weights, threshold 2.0 |
| BPO | `bpo-paper` | `compute_policy_loss_bpo` | ε = 0.1, weight cap 3.0, advantage divided by the group standard deviation |
| NPO | `npo` | `compute_policy_loss_npo` | β = 0.99, α = 0.90 |

All methods use mean-centred group advantages and `token-mean` aggregation; only BPO additionally divides the
advantage by the group standard deviation.

## Evaluation

- Task score: `PPOTrainer._validate` in `verl/trainer/ppo/v1/trainer_base.py`; 8 samples per validation
  prompt at temperature 1.0 (2 samples in `agentic_2b`). "Pass@1" is the mean over samples; "Best@8" is
  computed by `bootstrap_metric` in `verl/trainer/ppo/metric_utils.py`.
- General-text perplexity: `ActorRolloutRefWorker.eval_online_ood_nll` in
  `verl/workers/engine_workers.py`, corpus built by
  `integrations/azure/recipes/qwen3_06b_countdown/ood_nll.py` (9 domains). The paper reports
  ΔPPL = exp(NLL at the selected step) − exp(NLL at step 0).
- Training rollouts use weights quantised to simulate FP4 (`SAMPLER_WEIGHT_QUANT=fp4`, group size 128,
  `verl/workers/rollout/sampler_mismatch.py`); the trainer keeps full-precision weights, and validation
  rollouts are generated with the unquantised trainer weights
  (`verl/trainer/ppo/v1/trainer_separate_async.py`, `on_validate_begin`).
