# Nesterov Policy Optimization (NPO)

Last updated: 12/26/2026.

Nesterov Policy Optimization is a policy loss for off-policy RL post-training: asynchronous rollouts,
stale or low-precision rollout weights, and long responses that span several versions of the policy.
It replaces the clipped importance ratio of PPO by a mirror-descent step towards a slowly moving
anchor policy, and it uses the sampler's recorded token probabilities instead of importance weights.

## Method

For a response token $a$ sampled from the rollout policy $\mu$, with current policy $\pi_\theta$,
anchor $\pi_\phi$ and advantage $A$ of the response:

$$
h = \log\frac{\pi_\theta(a)}{\pi_\phi(a)} + \mathrm{KL}(\mu\,\|\,\pi_\theta) - \mathrm{KL}(\mu\,\|\,\pi_\phi),
\qquad
L_{\mathrm{NPO}} = \operatorname{mean}_{\text{tokens}}\Big[-A\,h + \tfrac12 \operatorname{Var}_{v\sim\mu}\big[\log\tfrac{\pi_\theta(v)}{\pi_\phi(v)}\big]\Big].
$$

- $h$ is the log-ratio of the policy to the anchor, centred under the sampler: its expectation over
  $a\sim\mu$ does not depend on the advantage estimate, which removes the drift that a mismatch between
  $\mu$ and $\pi_\theta$ adds to a plain policy gradient.
- The variance term is the regularizer. It keeps the policy close to the anchor on the tokens the
  sampler can produce, and it is zero when the policy equals the anchor.
- The KL terms and the variance are evaluated on the sampler's top-$k$ tokens plus one bucket for the
  rest of the vocabulary (`rollout.topk_log_probs`, as for [score centering](score_centering.md)).

The anchor $\pi_\phi$ is computed from a slow FP32 average $m$ of the policy shards (kept on CPU)
and evaluated through the actor's own forward pass by temporarily swapping its weights. After every
finite optimizer step of the policy $\theta$:

$$
m \leftarrow \beta\,m + (1-\beta)\,\theta, \qquad \phi \leftarrow \alpha\,\theta + (1-\alpha)\,m .
$$

$m$ is a slow average of the policy and the anchor looks ahead from it towards the current policy, as
in Nesterov's accelerated gradient. `npo_beta` ($\beta$, default `0.99`) sets the memory of the
average, `npo_alpha` ($\alpha$, default `0.9`) the weight of the current policy.

## Usage

Add these overrides to a V1 `separate_async` (or `sync`) FSDP launch:

```bash
actor_rollout_ref.actor.policy_loss.loss_mode=npo \
actor_rollout_ref.actor.policy_loss.npo_beta=0.99 \
actor_rollout_ref.actor.policy_loss.npo_alpha=0.9 \
algorithm.rollout_correction.bypass_mode=True \
actor_rollout_ref.rollout.calculate_log_probs=True \
actor_rollout_ref.rollout.topk_log_probs=128 \
actor_rollout_ref.model.use_fused_kernels=False \
actor_rollout_ref.actor.loss_agg_mode=token-mean
```

Requirements, checked at start-up:

- V1 trainer with `trainer_mode` `sync` or `separate_async`, `actor.strategy=fsdp2` with
  `fsdp_config.reshard_after_forward=True`, full fine-tuning.
- vLLM or SGLang rollout with `topk_log_probs > 0`; the trainer needs the logits, so no fused kernels.
- `ppo_epochs=1`, one optimizer mini-batch per step (`train_batch_size == ppo_mini_batch_size * parameter_sync_step`),
  `entropy_coeff=0`, `calculate_entropy=False`, no KL loss and no KL in the reward: the variance term is the
  regularizer.

NPO needs no importance weights, no clipping range and no recomputation of old log-probabilities.

### Cost

No second model is instantiated on GPU. Each trainer rank holds only its FSDP shard of the FP32 slow
average $m$ on CPU (an update of $m$ is below BF16 resolution), and temporarily swaps the actor's
local shards to $\phi$ during the anchor's no-grad forward before restoring $\theta$.

### Metrics

| Metric | Meaning |
| --- | --- |
| `actor/npo_var` | The variance term per token: distance of the policy from the anchor under the sampler |
| `actor/npo_kl` | $\mathrm{KL}(\mu\,\|\,\pi_\theta)$ per token: distance of the policy from the sampler |
| `actor/npo_anchor_kl` | $\mathrm{KL}(\mu\,\|\,\pi_\phi)$ per token |
| `actor/npo_log_ratio`, `actor/npo_log_ratio_abs` | $\log(\pi_\theta/\pi_\phi)$ of the sampled tokens |

## General-text perplexity

RL post-training can improve the training reward while degrading the model on everything else.
`trainer.general_nll` reports, with every validation, the perplexity of the trainer's current weights
on a fixed corpus of general text:

| Metric | Meaning |
| --- | --- |
| `val-aux/general_nll` | Mean over domains of the mean over documents of the per-token NLL |
| `val-aux/general_ppl` | Its exponential |
| `val-aux/general_nll_delta` | Difference to the first evaluation of the run (the initial model with `val_before_train=True`) |

```bash
actor_rollout_ref.model.use_fused_kernels=False \
trainer.general_nll.enable=True \
trainer.general_nll.corpus_file=$PWD/examples/npo_trainer/general_corpus.py
```

It works with every policy loss (V1 trainer, FSDP engines), so that NPO and the baselines are
measured the same way. verl stores no corpus: `corpus_file` is a Python file with a `build_corpus`
function. `examples/npo_trainer/general_corpus.py` downloads a single ~1.5 MB Parquet file from
[`callsys/npo-general-ppl`](https://huggingface.co/datasets/callsys/npo-general-ppl) at a pinned
revision (701 documents across nine domains: 61 Wikipedia + 80 each for educational web, general
web, books, scientific, biomedical, news, code and non-math chat) and tokenizes it with the trained
model's tokenizer. Pre-fetch it once into a Hugging Face cache (`HF_HOME`) shared by the trainer
nodes:

```bash
python3 examples/npo_trainer/general_corpus.py
```

## Recipe: math reasoning

`examples/npo_trainer/run_qwen3_6_35b_a3b_npo.sh` trains `Qwen/Qwen3.6-35B-A3B` on DAPO-Math
([variants](../data/dapo_math_variants.md)) and validates on AIME 2024–2026
([variants](../data/aime_variants.md)) with the V1 [`separate_async`](../advance/v1_async_trainer.md)
trainer: two FSDP2 trainer nodes and two standalone vLLM rollout nodes of 8 GPUs each. The
asynchronous settings are verl's defaults (`parameter_sync_step=4`, `watermark_batches=2`,
`max_outstanding_batches=4`, `max_off_policy_threshold=8`).

The rollout servers sample from weights rounded to FP4 (`rollout.quantization.simulate=fp4`): the
trainer quantizes and dequantizes every weight sync (E2M1 values, one scale per 128 weights) and
sends the result in the training dtype, so the sampler differs from the trainer's policy the way a
4-bit weight-only rollout does, on any GPU. Validation samples from the same servers, i.e. it scores
the FP4 copy of the policy; `val-aux/general_nll` is measured on the trainer's own weights.

`METHOD` selects the algorithm; model, data, batch (16 prompts × 8 responses per optimizer step),
optimizer, advantage (group-centred), length (3,200 optimizer steps, validated every 160) and hardware
layout are shared:

| `METHOD` | Algorithm |
| --- | --- |
| `npo` | NPO |
| `grpo` | PPO clipping, old log-probabilities recomputed by the trainer |
| `sc` | REINFORCE with [score centering](score_centering.md) |
| `sc_tis` | Score centering with token-level truncated importance sampling |
| `grpo_sc_kl` | PPO clipping with score centering and a KL penalty to the initial model (`KL_LOSS_COEF`) |

```bash
METHOD=npo bash examples/npo_trainer/run_qwen3_6_35b_a3b_npo.sh
```

`ROLLOUT_QUANT_SIMULATE=null` runs the same comparison with a full-precision rollout.

### Results

To be added: AIME 2024–2026 score and `val-aux/general_nll_delta` of the five methods.

## Citation

```bibtex
@article{zhao2026nesterov,
  title={Nesterov Policy Optimization},
  author={Zhao, Yuzhong and Jiang, Lingjie and Jia, Yilin and Wu, Xun and Cheng, Daixuan and Lv, Tengchao and Peng, Zhiliang and Huang, Shaohan and Dong, Li and Cui, Lei and Wei, Furu},
  year={2026}
}
```
