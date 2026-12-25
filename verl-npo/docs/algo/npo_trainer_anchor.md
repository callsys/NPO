# BPO trainer anchor (R01)

Last updated: 11/10/2026.

This opt-in variant implements the supplied `R01_NPO_Trainer_Anchor.html`,
sections 6.1, 8, 15 and 16, on top of the existing
[BPO residual](npo.md). Select
`actor_rollout_ref.actor.policy_loss.npo_anchor=trainer`.
The default remains `sampler` for reproducibility of existing experiments.
[R02 dual anchor](npo_dual_anchor.md) can be enabled separately or combined with R01
using `policy_loss.npo_anchor_mix < 1`; it changes the residual feedback coefficient.
[BPO-v2](npo_v2.md) (`policy_loss.npo_scope=token`) squares each token's residual instead.

## Objective

For each rollout, freeze the actual sampler `mu`, the pre-update FSDP trainer
`pi_old`, and the GRPO advantage `A = reward - group_mean` (no std normalization).
With the same fixed sampler head plus one aggregate tail category in both KLs:

```text
K(pi) = KL_topk_tail(mu || pi)
H_i = sum_valid_t [(log pi(y_t) - log pi_old(y_t)) + (K(pi)_t - K(pi_old)_t)]
L = sum_i (eta * A_i - H_i)^2 / (2 * eta) / N
N = total valid response tokens in the global optimizer minibatch
```

This is the KL-difference form of R01. In the full-vocabulary limit its increment is
`log(pi/pi_old)(y) - E_mu[log(pi/pi_old)]`. The gradient is
`-(A_i - H_i/eta) * grad(H_i) / N`, where `grad(H_i)` is the sampler-centered score.
Only the current trainer is differentiated. The response is still summed **before**
squaring; token-mean only changes the outer normalization. The existing
`seq-mean-token-sum` option still gives a response mean.

Replacing the KL with `KL(pi_old || pi)` would instead center the gradient under
`pi_old`, which is not the R01 objective when data comes from `mu`. Likewise,
changing only the sampled denominator leaves an initialization offset `K(pi_old)`.
Both terms must change together.

## Data and implementation

1. Rollout records actual sampled logprobs and sampler top-k IDs/probabilities.
   `old_log_probs` retains its existing sampler meaning in bypass mode.
2. Before any optimizer update, the v1 trainer makes one extra no-grad FSDP pass
   over the entire rollout. It uses the actor temperature, actor token budget,
   same sampled-token normalizer and the same BPO top-k/tail logits hook.
3. The hook evaluates `pi_old` **on the sampler's recorded head IDs** and sums the
   remaining vocabulary into its tail. It does not choose a new trainer top-k.
   An independently selected head would change the centering approximation.
4. Store `npo_anchor_log_probs` and `npo_anchor_kl` in TransferQueue, both FP64 and
   in full prediction-row layout. Two scalars per position are sufficient for the
   KL-difference objective; storing another `[tokens, K]` distribution or a copy
   of the model is unnecessary. The existing sampler top-k payload stays frozen.
5. Every microbatch reads the same frozen cache. Current logprobs and KL retain
   gradients, Ulysses gathers them before the response sum, and the loss subtracts
   old/current terms before summing. The next rollout refreshes the cache.

Relevant code:

- [`_compute_npo_anchor`](../../verl/trainer/ppo/v1/trainer_base.py): rollout lifecycle and cache validation.
- [`TrainingWorker.infer_batch`](../../verl/workers/engine_workers.py): enables the logits hook during no-loss inference.
- [`npo.py`](../../verl/trainer/ppo/npo.py): shared logits hook and frozen statistics.
- [`ppo_loss`](../../verl/workers/utils/losses.py): prediction-row/response alignment.
- [`compute_policy_loss_npo`](../../verl/trainer/ppo/core_algos.py): complete trajectory residual.

The extra cost is one forward over the rollout and two FP64 cached scalars per
full input position (16 bytes/position, before transport overhead). No extra
backward or frozen model replica is required. Existing cache/offload and
checkpointed KL chunking still apply. A first step on 64 A100 80GB GPUs measured
45.53 seconds for the anchor forward and 465.00 seconds overall; see the
experiment record (not included in this repository).
40GB GPU memory overhead has not yet been measured for this variant.

## Initialization properties and limits

With identical old/current logits, sampled logprobs and KL cancel **exactly**,
even with an incomplete top-k partition. Consequently, before the first optimizer
step of each rollout, `H=0` and the gradient equals the SC gradient using this same
partition. If `A=0`, each response has zero loss and zero gradient at initialization.
The anchor stays fixed thereafter: later optimizer minibatches generally have
nonzero `H`. Resetting the anchor every minibatch would remove the intended
within-rollout residual feedback.

These are algebraic properties, not a guarantee of bitwise identical independent
GPU forwards. Dropout, stochastic routing, changed microbatch shapes, kernels or
rounding can introduce differences even before an optimizer step. Nonzero module
and functional attention dropout are rejected at worker initialization. The capture
uses the actor's batching budget, but a full-rollout inference and the first
optimizer minibatch can still pack sequences differently. GPU validation must
measure the first minibatch's `H`; the rollout-average diagnostic includes later
updates and is not expected to be zero.

The sampler centering remains a top-k-plus-tail approximation. At full support,
the exact R01 identities apply under its stated theoretical assumptions. With an
aggregate tail, the implementation centers tail **mass log-ratios**, omitting
changes in the conditional tail distribution. Initialization cancellation does
not prove that this approximated objective equals full-vocabulary R01. Nor does
it prove that reward collapse, entropy growth or later sign flips are eliminated.
It removes the initial sampler/trainer offset from the residual coefficient;
shared parameters, finite group advantages and subsequent residual feedback remain.

Supported here: synchronous v1 FSDP/FSDP2, vLLM sampler payload, non-fused logits,
zero dropout, and the existing BPO residual restrictions. Async modes are rejected
because a single pre-update anchor for a mixed-version rollout needs a separately
defined lifecycle. This is the per-rollout trainer anchor, not a long-term reference.

## Review and launch

The 64 x A100 40GB wrapper preserves the existing hardware/batch/optimizer settings,
GRPO without std division, token-mean, top-k 128, and KL chunk size 256. It defaults
to `eta=1`, uses a distinct experiment name and starts from the initial model.
It does not replace a currently running experiment automatically.

```bash
bash integrations/azure/recipes/qwen3_4b_dapo/train_8node_a10040_npo_trainer_anchor.sh --dry-run
# After review, on the intended prepared allocation:
bash integrations/azure/recipes/qwen3_4b_dapo/train_8node_a10040_npo_trainer_anchor.sh
```

The 64 x A100 80GB wrapper is
`integrations/azure/recipes/qwen3_4b_dapo/train_8node_npo_trainer_anchor.sh`.
It uses actor SP=2/token budget 24,576 and rollout TP=1/max sequences 64/memory
fraction 0.65, matching the existing 80GB GRPO rollout profile. BPO retains
non-fused logits and per-microbatch gradient synchronization for memory headroom.

For another hardware wrapper, append the explicit override
`actor_rollout_ref.actor.policy_loss.npo_anchor=trainer`. Keep optimizer,
rollout budget, outer normalization and sampler top-k fixed when comparing
sampler anchor against trainer anchor.

Existing `actor/npo_H_*`, residual, feedback and sign-flip metrics now describe
`H` relative to the selected anchor. `actor/npo_kl` still means `K(pi)` relative
to the sampler. New `actor/npo_anchor_kl` is token-mean `K(pi_old)` measured over
valid responses once per rollout. The extra forward appears in `timing_s/old_log_prob`.

## Verification

CPU tests cover independent dense and head/tail centered-log-ratio value/gradient
oracles; exact initialization cancellation in FP64, FP32 and BF16; equality to
SC at initialization; zero-advantage initialization; the analytic full-support
trainer-PMD solution; recovery of original BPO without mismatch; detached anchor,
sampler and advantage; unequal lengths, padding and microbatch aggregation;
rollout cache refresh; both FSDP output layouts; and two-rank Gloo sequence-parallel
capture and backward. Recipe tests compose the actual new shell wrapper with Hydra
and check settings against the baseline. The 64 x A100 80GB run on 2026-11-10
completed its first rollout, anchor capture and eight optimizer updates with
finite metrics and no OOM. Its initial reward was 0.3799. The step-level sign-flip
fraction was 25.9%; this aggregates all eight updates and does not establish
first-minibatch cancellation or that later reward collapse is prevented.

Local validation on 2026-11-10: the six BPO implementation/wiring/recipe test files
passed **143 tests**; SC, prompt-mean and worker inference regressions passed
**111 tests**, with one existing vLLM-dependent test skipped. Ruff, compilation,
shell syntax, changed-file licenses, docstrings, device API and DataProto checks
passed. Generated trainer configs were refreshed. The repository-wide documentation
date check still reports the pre-existing missing date in `docs/algo/prompt_mean.md`;
the test layout check passes with the existing `tests/integrations` directory allowed.

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv-prompt-mean/bin/python -m pytest -p pytest_asyncio.plugin -q \
  tests/trainer/ppo/test_npo_trainer_anchor_on_cpu.py \
  tests/trainer/ppo/test_npo_residual_on_cpu.py \
  tests/workers/test_npo_residual_wiring_on_cpu.py \
  tests/integrations/azure/test_qwen3_dapo_npo_residual_recipe_on_cpu.py
```
