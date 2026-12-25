# Prompt-mean aggregation

This fork adds `actor_rollout_ref.actor.loss_agg_mode=prompt-mean`, matching the
reduction in an earlier internal implementation. For the prompts in **one
optimizer minibatch**, it computes

\[
L = \frac{1}{P}\sum_{p=1}^{P}
    \frac{\sum_{j,t} m_{pjt}\,\ell_{pjt}}{\max(1,\sum_{j,t} m_{pjt})}.
\]

Here `m` is the final binary response mask and `ell` is the existing clipped PPO
token loss (including rollout importance weights, if configured). Prompt tokens,
padding and masked tool/rejected tokens do not enter the denominator. A prompt
whose responses are all masked remains in `P` and contributes zero, as in
the earlier implementation. Zero-advantage prompts also stay in the denominator.

Every prompt has equal total weight; within a prompt, longer answers contribute
more tokens. This differs from both global `token-mean` and
`seq-mean-token-mean`, which gives each response equal weight.

## Enable

```text
trainer.use_v1=true
trainer.v1.trainer_mode=sync
actor_rollout_ref.actor.strategy=fsdp2
actor_rollout_ref.actor.policy_loss.loss_mode=vanilla
actor_rollout_ref.actor.loss_agg_mode=prompt-mean
actor_rollout_ref.actor.shuffle=false
```

The Azure Qwen3-4B DAPO recipe already uses these settings. AdamW settings, reward
and advantage normalization, clipping, KL/entropy coefficients, rollout sampling
and the training budget are independent of this aggregation change.

## Complete groups and distributed updates

The normal v1 length balancer can scatter one prompt's responses over several
optimizer minibatches. Immediately before actor training, the prompt-mean helper
groups rows by `uid`, shuffles **prompt groups** using `data_loader_seed +
global_steps`, and forms complete optimizer minibatches. It then balances
sequence workloads across DP ranks **within each minibatch**. Worker row
shuffling must remain disabled; multiple PPO epochs repeat that group order.

For the current recipe, each update contains 32 prompts × 16 responses = 512
responses. A 256-prompt rollout still produces 8 optimizer updates; 400 rollouts
still produce 3,200 updates.

Each response carries a scalar `prompt_mean_weights` equal to
`1 / (prompts_per_minibatch * valid_tokens_in_its_complete_prompt_group)`.
Weights are stored by TransferQueue key after advantage/rejection-mask processing
and before rank dispatch. Microbatch splitting, repacking and sequence
parallelism retain the row weights. The reducer multiplies local contributions
by DP size to compensate for FSDP's mean gradient reduction. It never normalizes
by a microbatch's token count or its local prompt count.

The diagnostic `actor/entropy` is also prompt-averaged over the complete rollout
batch, using the masks available before rollout-correction processing. If an
entropy bonus or KL loss is enabled, the corresponding training loss uses the
same final prompt weights as the policy loss. Other PPO diagnostics retain their
existing definitions.

## Scope and implementation

The supported path is synchronous v1 FSDP/FSDP2 with vanilla PPO loss and exactly
`rollout.n` response rows per prompt. Failed/incomplete groups, padding rows,
partial prompt minibatches and multiple output rows per response are rejected.
Async trainers, Megatron, other policy-loss modes and distillation are not
enabled for this mode. This keeps unsupported paths from silently changing the
objective. GRPO advantage centering and standard-deviation normalization remain
unchanged.

Most implementation lives in `verl/trainer/ppo/prompt_mean.py`. Small explicit
hooks add config validation, actor minibatch preparation, the row-weight field
and the aggregation branch. There is no monkey patch or replacement of PPO's
clipping implementation. Existing aggregation modes keep their original path.

## Validation

```bash
python -m pytest -q tests/trainer/ppo/test_prompt_mean_on_cpu.py
python -m pytest -q tests/trainer/ppo/test_loss_aggregation_on_cpu.py
python -m pytest -q tests/integrations/azure/test_qwen3_dapo_recipe_on_cpu.py
```

Tests compare values and gradients with the literal grouped formula, including
unequal response lengths, masks, zero-advantage and fully masked groups, PPO
clipping and importance weights. They exercise nested TensorDict row slicing,
the native PPO loss, TransferQueue metadata ordering, the 4,096-response budget,
and a real two-process CPU/Gloo gradient reduction. GPU FSDP/SP training and
throughput require a separate training smoke run.
