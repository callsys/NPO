# NPO: method, configuration names, and where the code is

This page maps the paper to the library. It does not re-derive the method; see the paper for that.
Paths are relative to `verl-npo/`.

## Symbols and configuration names

All policy-loss options live under `actor_rollout_ref.actor.policy_loss.*`. The settings files of the
experiments set them through variables read by `examples/npo_trainer/train.sh`.

| Paper | Configuration key | Settings variable | Value in the main experiments |
|---|---|---|---|
| NPO loss | `loss_mode=npo` | `ALGO=npo` | — |
| Memory decay β | `npo_beta` | `NPO_BETA` | 0.99 |
| Lookahead α | `npo_alpha` | `NPO_ALPHA` | 0.90 |
| Top-K of the behavior distribution stored per token | `rollout.topk_log_probs` | — | 128 |

The anchor is updated after every optimizer step.

The ablation runs (`experiments/ablation_2b`) use β ∈ {0.96, 0.99, 0.999} and α ∈ {0.50, 0.90, 0.99}.
The KL weight is fixed at 1; there is no such parameter.

`train.sh npo` adds to the shared configuration:

```
actor_rollout_ref.actor.policy_loss.loss_mode=npo
actor_rollout_ref.actor.policy_loss.npo_beta=$NPO_BETA
actor_rollout_ref.actor.policy_loss.npo_alpha=$NPO_ALPHA
actor_rollout_ref.actor.use_fused_kernels=false
actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
actor_rollout_ref.rollout.topk_log_probs=128
algorithm.rollout_correction.bypass_mode=true
algorithm.rollout_correction.loss_type=npo
algorithm.rollout_correction.score_centering=false
```

It also emits the `rollout_correction` settings on the actor side, which the configuration check requires.
The shared configuration sets `algorithm.norm_adv_by_std_in_grpo=false` (only `bpo-paper` overrides it),
`actor_rollout_ref.actor.loss_agg_mode=token-mean` and `rollout.calculate_log_probs=true`. `python3 tools/show_config.py experiments/<group>/<method>`, run from the repository root, prints the complete list of
overrides of a run.

## The anchor

`verl/trainer/ppo/npo.py`, `update_anchor`, called by `ActorRolloutRefWorker.update_actor`
(`verl/workers/engine_workers.py`) after each optimizer step.

The anchor φ is held in the `ref` worker's parameters. Two states are kept:

```
m ← β·m + (1−β)·θ          slow average, stored in FP32
φ ← α·θ + (1−α)·m          anchor, written to the ref parameters (cast to the ref dtype)
```

`m` is initialised from the ref parameters (the initial policy) on the first update.

The trainer computes the anchor's log-probabilities and KL terms once per rollout batch, before the
minibatch loop (`PPOTrainer._compute_ref_log_prob` in `verl/trainer/ppo/v1/trainer_base.py`).

> **Numerical precision note (BF16):** If you run NPO with BF16 forward weights, 1 optimizer step per anchor capture, a very small learning rate (e.g., `lr ≤ 2e-6`), and high lookahead (`α = 0.90`), `‖θ − φ‖` can fall far below 1 BF16 ULP (`~1.56e-4`), causing `Var/2` to be dominated by BF16 quantization noise. See [`KNOWN_ISSUES_BF16_NOISE.md`](KNOWN_ISSUES_BF16_NOISE.md) for diagnosis, reproduction, and mitigations.

## The loss

`verl/trainer/ppo/core_algos.py`, `compute_policy_loss_npo`; its docstring states the objective
and the aggregation. The variance term over the behavior distribution is computed in
`verl/trainer/ppo/npo.py`. Inputs are assembled in `verl/workers/utils/losses.py`, `ppo_loss`.

- The advantage is the group-centred reward (`compute_grpo_outcome_advantage`), not divided by the group
  standard deviation.
- The behavior distribution is the one recorded at generation time (`bypass_mode=true`): the sampler's
  top-128 tokens plus one tail bucket.
- Aggregation is `token-mean`: the sum of the per-token losses divided by the number of valid tokens.
- Logged quantities: `actor/npo_B_*` and `actor/npo_token_B_*` are statistics of the offset to the anchor
  h (per response and per token), `actor/npo_token_rb_var_mean` is the variance term, and
  `actor/npo_ref_kl` is the KL from the behavior distribution to the anchor. The logs in `experiments/`
  additionally contain `actor/npo_H_*` and `actor/npo_token_H_*`, which were always 0 and are no longer
  written.

## Compared methods

All methods are selected by the first argument of `examples/npo_trainer/train.sh`.

| Paper name | `ALGO` | Loss function | Configuration |
|---|---|---|---|
| GRPO | `grpo` | `compute_policy_loss_vanilla` | clip 0.2; old log-probs recomputed by the trainer |
| GRPO† | `grpo-no-recompute` | same | old log-probs from the rollout sampler (`bypass_mode=true`) |
| GSPO | `gspo` | `compute_policy_loss_gspo` | clip 3e-4 / 4e-4; old log-probs recomputed by the trainer |
| GSPO† | `gspo` + `EXTRA_OVERRIDES` | same | `bypass_mode=true` added through `EXTRA_OVERRIDES` in the settings file |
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
- General-text perplexity: `verl/utils/general_nll.py` (`val/ood_nll_raw`), evaluated on the live actor
  with every validation; corpus built by `examples/npo_trainer/general_corpus.py` (9 domains). The paper
  reports ΔPPL = exp(NLL at the selected step) − exp(NLL at step 0). The logs in `experiments/` contain
  further diagnostics of this evaluation (temperature-calibrated NLL, entropy) that the paper does not use
  and that are no longer computed.
- Training rollouts use weights quantised to simulate FP4 (`SAMPLER_WEIGHT_QUANT=fp4`, group size 128,
  `verl/workers/rollout/sampler_quantization.py`); the trainer keeps full-precision weights, and validation
  rollouts are generated with the unquantised trainer weights
  (`verl/trainer/ppo/v1/trainer_separate_async.py`, `on_validate_begin`).

## Changes to verl's own files

`verl-npo/` contains every file of verl at commit `b17218ba`; a diff against it only adds files and changes
the files below. New files: `verl/trainer/ppo/npo.py`, `verl/workers/rollout/sampler_quantization.py`,
`verl/utils/general_nll.py`, `examples/npo_trainer/`, seven test files, `THIRD_PARTY_NOTICES.md`.

| Purpose | Files |
|---|---|
| The NPO and BPO losses and their settings | `verl/trainer/ppo/core_algos.py`, `verl/workers/utils/losses.py`, `verl/workers/config/actor.py`, `verl/trainer/config/actor/actor.yaml`, `verl/trainer/config/algorithm.py`, `verl/utils/config.py` |
| The anchor: a worker that holds policy and anchor, the anchor forward before the updates, the anchor update | `verl/trainer/ppo/utils.py`, `verl/trainer/ppo/v1/trainer_base.py`, `verl/trainer/ppo/v1/trainer_separate_async.py`, `verl/workers/engine_workers.py`, `verl/workers/engine/fsdp/transformer_impl.py` |
| FP4 rollout weights; validation with the trainer's weights while training rollouts pause | `verl/workers/config/rollout.py`, `verl/trainer/config/rollout/rollout.yaml`, `verl/workers/engine_workers.py`, `verl/checkpoint_engine/base.py`, `verl/checkpoint_engine/nccl_checkpoint_engine.py`, `verl/trainer/ppo/v1/trainer_separate_async.py`, `verl/workers/rollout/vllm_rollout/vllm_async_server.py` |
| Chunked generation of training responses across weight versions; order of prompts in the replay buffer; fixed seeds of validation samples | `verl/workers/rollout/llm_server.py`, `verl/trainer/ppo/v1/replay_buffer.py`, `verl/trainer/ppo/v1/trainer_base.py`, `verl/trainer/ppo/v1/agent_loop_tq.py`, `verl/experimental/agent_loop/agent_loop.py`, `verl/experimental/agent_loop/single_turn_agent_loop.py` |
| General-text perplexity at every validation | `verl/trainer/ppo/v1/trainer_base.py`, `verl/workers/engine_workers.py` |
| Running Qwen3.5 / Qwen3.6 with FSDP2, sequence parallelism and transformers 5: model initialisation on non-source ranks, packing of position ids, causal convolution, snapshot of the old policy for the methods that recompute old log-probabilities | `verl/workers/engine/fsdp/transformer_impl.py`, `verl/utils/fsdp_utils.py`, `verl/utils/tensordict_utils.py`, `verl/utils/seqlen_balancing.py`, `verl/models/transformers/qwen3_5.py`, `verl/experimental/separation/engine_workers.py` |
| Reference configurations regenerated from the above | `verl/trainer/config/_generated_ppo_*.yaml` |

The last-but-one group is not specific to NPO; the experiments could not run without it, and it applies to
all compared methods alike.
