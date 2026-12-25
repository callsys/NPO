# BPO trajectory residual with top-k + tail KL

Last updated: 11/10/2026.

The BPO implementation, launch scripts and tests are included in this repository.
This page describes the response-level residual implementation and its CPU tests,
with GPU deployment validation recorded below.

For code permalinks, W&B runs, reward/diagnostic curves, raw metrics, and the
platform interruption timeline, see the
BPO implementation and experiment analysis report (2026-11-10) (not included in this repository).

For the subsequent large-eta control on the same 64 A100 40GB allocation, see
BPO eta=10,000 experiment (not included in this repository).

`policy_loss.loss_mode=npo` retains the response-level squared residual
from the supplied BPO derivation. The conditional KL uses the actual sampler's
recorded top-k tokens and one aggregate tail category. This is a precisely defined
approximation to full-vocabulary BPO, not the practical complementary-weight loss
registered as `bpo`. The default anchor is `sampler`. The opt-in
[R01 trainer anchor](npo_trainer_anchor.md) uses `policy_loss.npo_anchor=trainer`;
the objective and provenance below describe the sampler default.
[R02 dual anchor](npo_dual_anchor.md) adds a long-term frozen reference inside the
residual with `policy_loss.npo_anchor_mix < 1`; existing configurations default to 1.

## Objective and gradient

For frozen sampler `mu`, current policy `pi`, and a frozen response-level advantage
`A_i`, define the head `H_t` from the sampler (never from current-policy top-k):

```text
mu_tail = 1 - sum_H mu_v
pi_tail = sum_{v outside H} pi_v
K_t = sum_H mu_v * (log(mu_v) - log(pi_v))
      + mu_tail * (log(mu_tail) - log(pi_tail))
H_i = sum_{valid response t} [log(pi(y_t)) - log(mu(y_t)) + K_t]
L_i = (eta * A_i - H_i)^2 / (2 * eta)
N = total valid response tokens in the global optimizer minibatch
L = sum_i L_i / N                         # default: loss_agg_mode=token-mean
```

The prompt weight is `phi(x)=1`. First sum the **whole response**, then square;
there is no per-token square or length normalization inside `H_i`. Autograd produces
`-(A_i - H_i/eta) * grad(H_i)` for each `L_i`, then divides the summed gradients by
`N`. Both current sampled logprobs and current KL stay
in the graph; sampler probabilities and advantages are frozen. There is no
practical-BPO weight cap, sign mask, PPO clip, IS, rejection sampling, additional
SC correction, independent reference KL, or entropy penalty.

The outer normalization is independent of the response-level residual. `token-mean`
is equivalent to distributing `L_i / T_i` over each response's `T_i` valid tokens
and applying ordinary token mean; the implementation sums one scalar per response
and supplies the global token denominator directly. It does **not** broadcast
`L_i` unchanged to every token, which would add a response-length weight.
`loss_agg_mode=seq-mean-token-sum` remains available to recover `sum_i L_i / B`,
where `B` is the valid response count. For a fixed batch the token-normalized loss
and gradient are `B/N` times this response mean. Since average response length can
vary between batches, this is not a fixed learning-rate conversion over training.

When the head contains every positive sampler category, `K_t` is full KL and
`grad(H_i)` is the exact sampler-centered score. Otherwise the discarded term is
`mu_tail * KL(mu(.|tail) || pi(.|tail))`. The residual's forward value and gradient
both change with this approximation. In particular its increments need not have
zero expectation under the true sampler, so the full BPO optimum theorem and exact
SC identities do not automatically apply. Small recorded tail mass alone does not
bound the omitted KL or gradient. Compare recording budgets and, on tractable
examples, full distributions; do not claim exact BPO from a fixed top-k budget.

The sampled-token denominator always uses its actual recorded rollout logprob,
including when that token is outside the head. It is not replaced by a tail proxy.
A complete-support receipt never renormalizes the **current** policy onto that
support. For truncated samplers, the code still computes the stated full-current-
policy partition; it does not assert the common-support PMD theorem.

## Probability provenance and numerical behavior

- Reuses SC's `rollout_topk_ids`, `rollout_topk_log_probs` and optional
  `rollout_support_complete` payload, aligned to the logits predicting each token.
  Bypass mode copies `rollout_log_probs` into `old_log_probs`; no old-trainer forward
  substitutes for the sampler. vLLM `processed_logprobs` is required.
- Extends the distillation module's head-plus-tail KL computation with a log-space
  variant. Student tail log mass is `logsumexp(tail logits) - logsumexp(all logits)`.
  It is never computed by subtracting an almost-unit FP32 head mass from one, and
  no epsilon floor clips its gradient. A tail smaller than FP32 precision around
  one remains representable in log space.
- Sampled-token, head and tail logprobs share one row normalizer in the BPO logits
  hook. The loss uses this sampled logprob, avoiding differences from a separately
  rounded BF16 sampled-logprob kernel. Row logits are max-shifted before reduction.
- The full-vocabulary workspace is at least FP32, retaining FP64 inputs for tests.
  Checkpointed token chunks bound retained intermediates; backward recomputes them.
  Small head reductions, KL values and trajectory residuals use FP64. This does not
  recover precision absent from model logits or the sampler's FP32 wire format.
- Sampler head mass is accumulated in FP64. A complete-support receipt (or a full
  vocabulary head) requires mass within `1e-5` of one. Such heads are normalized;
  incomplete heads exceeding one only within the same tolerance are also normalized
  with zero residual tail. The **same** log normalizer is subtracted from the sampled
  sampler logprob. Larger inconsistencies and duplicate/out-of-range IDs fail.
  The renormalized-row fraction is logged. Unknown tail mass below wire precision
  cannot be recovered; do not interpret a rounded zero tail as a coverage proof.
- Zero sampler categories contribute zero without `0 * -inf`. An empty vocabulary
  tail has a separate path to avoid undefined logsumexp backward. Nonfinite values
  on valid response tokens fail instead of silently training with corrupted residuals.
- Ulysses gathers the differentiable per-token KL **before** the response sum and
  square. Alignment-padding heads are replaced with valid dummy distributions and
  removed on gather. Sampled-logprob backward does not overwrite shared logits.
- The FSDP engine counts valid tokens and responses across the entire DP minibatch
  before microbatch splitting. The loss uses the global token count in `token-mean`
  mode; response diagnostics always use the global response count. Synthetic
  all-masked responses contribute neither numerator nor denominator. All-padding
  batches return zero loss and gradients. Normalized contributions sum across
  microbatches, with the standard DP scaling applied before backward.

## Qwen3/DAPO recipe

From the repository root in the prepared environment:

```bash
bash integrations/azure/recipes/qwen3_4b_dapo/train_4node_npo_residual.sh --dry-run
# On a prepared, idle 4-node / 32-GPU allocation:
bash integrations/azure/recipes/qwen3_4b_dapo/train_4node_npo_residual.sh
```

The wrapper preserves the existing Qwen3-4B-Instruct-2507 data, rollout budget,
checkpoint/logging, Azure launcher and GPU lifecycle supervisor. It uses 256
prompts x 16 responses, 512 responses per optimizer minibatch, eight updates per
rollout, one epoch, and 2,000 rollout steps. Sampler records stay frozen during
those updates; the residual is recomputed at every actor forward.

The recipe uses GRPO advantage `A_i = R_i - group_mean`, with
`algorithm.adv_estimator=grpo` and `algorithm.norm_adv_by_std_in_grpo=false`.
It subtracts the group reward mean without dividing by the group standard deviation.
This explicitly differs from the std-normalized advantage in the
archived experiments (not included in this repository).
The recipe keeps constant AdamW LR `1e-6`, sampling temperature/top-p `1`, sampling
top-k `-1`, data/rollout seed `42`, the 32-GPU actor/rollout settings, and the
2,000-step budget of the SC/KL experiments. The older 32-GPU GRPO run used 400 steps.

BPO-specific defaults are `phi=1`, `NPO_TOPK=128` (matching SC's
recording budget), `NPO_KL_CHUNK_SIZE=256`, and `loss_agg_mode=token-mean`.
Recording 128 head probabilities does not truncate sampling; use `NPO_TOPK=256`
or larger for a separate KL-approximation comparison. The outer token normalization
matches the archived baselines, while BPO retains its response-level square and
residual feedback; matching the denominator does not make the objectives identical.
`eta` is fixed at 1; the implementation has no such parameter.
The residual target uses group-mean-centered rewards on their original scale;
there is no per-prompt standard-deviation rescaling.

Supported integration: v1 trainer, FSDP/FSDP2, vLLM, single-turn sampler payload,
non-fused logits path, no static `pad_to_length`. `rollout.n >= 2` is required for
the provided group advantage estimators. The runtime verifies constant advantage
within each response. RLOO and GRPO with std normalization remain available
through explicit overrides for separate ablations; they are not the recipe default.

Both correction mirrors must use `loss_type=npo`, `bypass_mode=true`,
`rollout_is=null`, `rollout_rs=null`, `rollout_is_batch_normalize=false`, and
`score_centering=false`. `score_centering=false` disables the separate SC surrogate;
the residual already differentiates its KL to produce the centering term.

For 64 A100 40GB GPUs, use `train_8node_a10040_npo_residual.sh`. It shares
`train_npo_residual.sh` with the 32-GPU entry, preserving the objective, advantage
normalization, global batches, learning rate, and 2,000-step budget. Actor SP=1
and token budget=24,576; rollout TP=2, 64 sequences per replica, memory utilization
0.75, and 16 agent workers. Deferred gradient synchronization remains **disabled**
to leave memory for the differentiable KL graph. See the
64-GPU deployment record (not included in this repository).
On 2026-11-10 (Asia/Shanghai), this configuration completed its first 4,096-response
step and eight optimizer updates with finite loss/KL/gradients and no OOM. Sampled
whole-device peak through the first-step verification window was 33.19 GiB.

An optional 32-GPU throughput candidate, `train_4node_npo_residual_perf.sh`,
reuses this objective with the settings from the 64 x A100 40GB GRPO trial:
actor SP=1, token budget 24,576, deferred FSDP gradient synchronization, rollout
TP=2, 64 sequences per replica, memory utilization 0.75, and 16 agent workers.
It preserves the global batches and BPO parameters. This candidate has configuration
validation only; BPO GPU memory and throughput remain to be measured. The GRPO
benchmark's measured speedup does not establish a BPO speedup. See the
recipe comparison (not included in this repository).

## Diagnostics and verification

- `actor/pg_loss`: response residual sum divided by global valid tokens by default.
- `actor/npo_H_mean`, `npo_H_squared_mean`: accumulated centered log-ratio approximation.
- `actor/npo_residual_mean`, `npo_residual_squared_mean`: reward-fitting residual.
- `actor/npo_advantage_abs_mean`, `npo_feedback_abs_mean`,
  `npo_effective_advantage_abs_mean`: reward versus residual feedback scales.
- `actor/npo_advantage_sign_flipfrac`: responses whose effective advantage changed sign.
- `actor/npo_kl`, `npo_sampler_tail_mass`, `npo_train_tail_mass`: token-weighted KL and tail masses.
- `actor/npo_sampler_mass_renormalized`: fraction requiring sampler-head roundoff normalization.

The `npo_H_*`, `npo_residual_*`, advantage/feedback and sign-flip diagnostics remain
response means in either aggregation mode. KL and tail diagnostics remain token
means. Changing the loss denominator does not rescale these diagnostic quantities.

CPU tests compare values and gradients with independent dense categorical oracles,
the full centered-score formula, and the analytic PMD optimum. They cover tiny tails,
zero probabilities, padding, malformed inputs, detached quantities, response/microbatch
normalization, both FSDP output layouts, actual two-rank Gloo SP gather/backward, and
Hydra composition of the launch script.
On 2026-11-10, the five BPO residual, practical BPO, FSDP wiring and recipe test
files passed all 109 tests locally. SC, loss-aggregation and prompt-mean regression
checks passed another 115 tests; one existing SC test was skipped because vLLM
is not installed locally. The launch scripts' `--dry-run` checks also succeed.

On 2026-11-09, the residual recipe was deployed to the previously idle
`verl-a100-4node-04` allocation (4 nodes / 32 A100 80GB GPUs). The target image
passed 110 checks, including vLLM top-k extraction, and FP64/FP32/BF16 GPU
value/gradient comparisons. Its first complete step produced 4,096 responses and
eight optimizer updates without OOM or nonfinite BPO metrics; the second rollout
started successfully. First-step loss was `0.000635923`, token-mean KL
`0.000592958`, gradient norm `0.402523`, and actor-update time `307.68 s` within
an `880.05 s` training step. These checks establish initial execution, not
long-run convergence or a tuned eta. The deployment snapshot, exact configuration,
and first-step report are recorded in the
experiment archive (not included in this repository).

The recipe tests compose the real default and override configurations, check shared
settings (including GRPO and token-mean) against the archived SC-only JSON, with
the explicit exception that advantage std normalization is disabled,
and run a BPO backward check. Value/gradient oracles cover both token and response
normalization with unequal lengths, microbatch/DP splitting, and zero valid tokens.

Ruff, compilation, docstrings, device API, DataProto and changed-file license
checks pass. Repository-wide checks still flag the existing `prompt_mean.md`
missing update date and the existing `tests/integrations` directory (also used by
these recipe tests); the structure check passes when that directory is explicitly
allowed.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -p pytest_asyncio.plugin -q \
  tests/trainer/ppo/test_npo_residual_on_cpu.py \
  tests/workers/test_npo_residual_wiring_on_cpu.py \
  tests/integrations/azure/test_qwen3_dapo_npo_residual_recipe_on_cpu.py \
  tests/trainer/ppo/test_bpo_on_cpu.py \
  tests/integrations/azure/test_qwen3_dapo_bpo_recipe_on_cpu.py
```
