# Bellman Policy Optimization (practical loss)

Last updated: 11/10/2026.

The practical BPO implementation, launch script and tests are included in this
repository. This mode has CPU validation; GPU deployment results for the separate
response-level residual mode are documented on the page linked below.

For the response-level squared-residual implementation with top-k + tail KL, see
[BPO residual](npo.md). The `bpo` mode described below remains the practical baseline.

This implementation follows Eqs. (14)–(15) of
[Bellman Policy Optimization, arXiv:2609.15987v1](https://arxiv.org/abs/2609.15987v1).
It implements the paper's practical token loss, including smoothing, a weight
cap and the advantage-dependent mask. It does not implement the full squared
trajectory residual in Eqs. (18)–(19), exact score centering, or the trainer-anchor
and dual-anchor research variants.

For a sampled token, let `mu` be its actual rollout probability and `pi` its
current trainer probability. With a frozen response-level GRPO advantage `A`:

```text
omega = (1 + bpo_epsilon - mu) / (1 + bpo_epsilon - pi)
M = 0 if A > 0 and omega > 1 + clip_ratio_high
    0 if A < 0 and omega < 1 - clip_ratio_low
    1 otherwise
token_loss = -A * M * stop_gradient(min(omega, bpo_weight_cap)) * log(pi)
```

The mask uses **uncapped** `omega`. `omega` is a complementary-probability ratio,
not the importance ratio `pi / mu`. Only `log(pi)` receives gradients. With
`token-mean`, all valid response tokens remain in the denominator, including
tokens with `M=0` or `A=0`. Padding is excluded before probability arithmetic;
low-precision inputs use FP32 for the weights and loss.

Defaults are `bpo_epsilon=0.1`, `bpo_weight_cap=3.0` and the actor's existing
`clip_ratio_low=clip_ratio_high=0.2`. Smoothing and the cap must be finite and
strictly positive. The practical loss has no PMD `eta` parameter.

**Enable through the existing Qwen3/DAPO experiment path**

Run from the repository root in the prepared training environment:

```bash
bash integrations/azure/recipes/qwen3_4b_dapo/train_4node_token_mean_bpo.sh --dry-run
# On a prepared, idle 4-node / 32-GPU allocation:
bash integrations/azure/recipes/qwen3_4b_dapo/train_4node_token_mean_bpo.sh
```

The script uses the existing Azure launcher and GPU lifecycle supervisor. It
does not allocate machines or start Ray. It creates a new experiment name with
`token-mean-bpo` and retains Qwen3-4B-Instruct-2507, DAPO English, 256 × 16
responses, eight optimizer updates per rollout, 2,000 training steps, FSDP2/SP=2
and the existing logging/checkpoint behavior. KL and entropy penalties are off.
It does not request the sampler's top-k probability heads.

Set `BPO_EPSILON` and `BPO_WEIGHT_CAP` to change the two BPO parameters, or append
Hydra overrides. Use a new experiment name when changing algorithms; the base
recipe's `resume_mode=auto` otherwise resumes an existing matching output path.

**Configuration and sampler provenance**

The recipe sets both mirrors of rollout correction:

```yaml
algorithm:
  rollout_correction:
    bypass_mode: true
    loss_type: bpo
    rollout_is: null
    rollout_rs: null
    rollout_is_batch_normalize: false
    score_centering: false
actor_rollout_ref:
  actor:
    loss_agg_mode: token-mean
    policy_loss:
      loss_mode: bpo
      bpo_epsilon: 0.1
      bpo_weight_cap: 3.0
      rollout_correction:
        bypass_mode: true
        loss_type: bpo
        rollout_is: null
        rollout_rs: null
        rollout_is_batch_normalize: false
        score_centering: false
  rollout:
    calculate_log_probs: true
    logprobs_mode: processed_logprobs
```

The trainer uses `algorithm.rollout_correction.bypass_mode` to copy
`rollout_log_probs` into `old_log_probs`; it skips old-trainer recomputation. The
actor reads `policy_loss.rollout_correction`. Both must select BPO. The legacy
trainer rewrites `loss_mode` to `bypass_mode`; that dispatcher also supports
`loss_type=bpo`. The Python preset is `RolloutCorrectionConfig.bypass_bpo()`.

Training rollouts must be stochastic. For vLLM, processed log probabilities are
required so that temperature and sampling filters are reflected in `mu`. The
provided recipe uses temperature 1, top-p 1 and top-k -1. Additional IS, rejection
sampling and SC are rejected rather than silently mixing algorithms.

**Metrics and verification**

- `actor/bpo_weight_mean`: mean uncapped `omega` over valid response tokens.
- `actor/bpo_capped_weight_mean`: mean capped weight before applying `M`.
- `actor/bpo_capfrac`: fraction of valid tokens whose weight exceeds the cap.
- `actor/pg_clipfrac`: fraction removed by the sign-dependent BPO mask.
- `actor/pg_clipfrac_lower`: fraction removed by the negative-advantage mask.
- `actor/ppo_kl`: existing sampled `log(mu) - log(pi)` diagnostic, not full KL.

These diagnostics follow the existing policy-loss metric aggregation convention;
the actual loss uses the global minibatch denominator and DP scaling.

CPU coverage includes an independent smoothed binary-objective gradient oracle,
mask-before-cap behavior, stop-gradient boundaries, padding/extreme probabilities,
mixed precision, microbatch/DP normalization, legacy/v1 sampler provenance,
unpadded worker loss and Hydra composition of the actual Azure recipe:

```bash
python -m pytest -q tests/trainer/ppo/test_bpo_on_cpu.py \
  tests/integrations/azure/test_qwen3_dapo_bpo_recipe_on_cpu.py
```

This local implementation has not yet been validated by a GPU training run.

Local verification on 2026-11-09: 152 tests passed across BPO, SC, rollout
correction, actor configuration, loss aggregation and Azure recipe tests; one
existing SC test was skipped because vLLM is not installed. Ruff, shell syntax,
compilation, recipe dry-run and all four generated-config comparisons passed.
The system environment's unrelated pytest plugins were disabled with
`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`; `-p pytest_asyncio.plugin` was explicitly
enabled for existing async SC tests. The repository-wide documentation date
check still reports a pre-existing missing `Last updated` in
`docs/algo/prompt_mean.md`; the new BPO page passes that requirement.
