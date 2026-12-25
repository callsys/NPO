"""Prompt-equal loss weights and complete-group minibatches for the v1 trainer.

Each prompt contributes the mean loss over all valid tokens in all its responses.
Weights are computed on the controller, after reward/rollout masking and before
DP dispatch or microbatch packing. No per-microbatch denominator is recomputed.
"""

import random
from collections import defaultdict

import torch


def validate_prompt_mean_config(config):
    """Reject paths that do not preserve this module's batching contract."""
    actor = config.actor_rollout_ref.actor
    if actor.loss_agg_mode != "prompt-mean":
        return
    if not config.trainer.use_v1 or config.trainer.v1.trainer_mode != "sync":
        raise ValueError("prompt-mean currently requires the synchronous v1 trainer")
    if actor.strategy not in ("fsdp", "fsdp2"):
        raise ValueError("prompt-mean currently supports the FSDP/FSDP2 engine")
    if actor.shuffle:
        raise ValueError("prompt-mean requires actor.shuffle=false; prompt groups are shuffled on the controller")
    if actor.policy_loss.loss_mode != "vanilla":
        raise ValueError("prompt-mean currently requires policy_loss.loss_mode=vanilla")
    if (config.get("distillation") or {}).get("enabled", False):
        raise ValueError("prompt-mean does not support distillation")


def make_prompt_mean_weights(uids, token_counts, *, normalization_num_prompts=None):
    """Normalize by each complete group's token count, optionally for one minibatch."""
    totals = defaultdict(float)
    for uid, count in zip(uids, token_counts, strict=True):
        totals[uid] += count
    num_prompts = len(totals) if normalization_num_prompts is None else normalization_num_prompts
    if not num_prompts:
        raise ValueError("prompt-mean requires at least one prompt")
    return torch.tensor([1.0 / (num_prompts * max(totals[uid], 1)) for uid in uids], dtype=torch.float32)


def plan_prompt_mean_batch(
    uids, token_counts, sequence_lengths, *, responses_per_prompt, prompts_per_minibatch, dp_size, seed
):
    """Return rank-major row order and per-row weights in the ORIGINAL row order.

    A rank receives its rows for minibatch 0, then minibatch 1, etc. With worker
    shuffling disabled, corresponding slices on all ranks form complete prompt
    groups. Responses within a group may span ranks and microbatches.

    Fully masked prompts remain in the prompt denominator and contribute zero,
    matching the earlier implementation. Missing/extra responses and partial minibatches are errors;
    silently treating a partial group as a complete prompt would change the loss.
    """
    from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions

    if min(responses_per_prompt, prompts_per_minibatch, dp_size) < 1:
        raise ValueError("prompt-mean batch sizes and DP size must be positive")
    if not uids or len(uids) != len(token_counts) or len(uids) != len(sequence_lengths):
        raise ValueError("prompt-mean requires aligned, nonempty prompt IDs and token counts")
    counts = torch.as_tensor(token_counts, dtype=torch.float64, device="cpu")
    if counts.ndim != 1 or not torch.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("prompt-mean requires finite nonnegative token counts")
    lengths = torch.as_tensor(sequence_lengths, dtype=torch.int64, device="cpu")
    if lengths.ndim != 1 or (lengths < counts).any() or (lengths <= 0).any():
        raise ValueError("prompt-mean requires sequence lengths covering the valid response tokens")

    groups = defaultdict(list)
    for row, uid in enumerate(uids):
        groups[uid].append(row)
    if any(len(rows) != responses_per_prompt for rows in groups.values()):
        raise ValueError(
            "prompt-mean requires exactly rollout.n response rows per prompt; "
            "incomplete groups and multiple output rows per response are unsupported"
        )
    if len(groups) % prompts_per_minibatch:
        raise ValueError("prompt-mean requires complete prompt minibatches; no padding or partial minibatches")
    minibatch_size = prompts_per_minibatch * responses_per_prompt
    if minibatch_size % dp_size:
        raise ValueError("prompt-mean response minibatch size must divide evenly across DP ranks")

    # Sorting IDs makes the group shuffle independent of the earlier length balancing.
    prompt_ids = sorted(groups)
    random.Random(seed).shuffle(prompt_ids)
    rank_rows = [[] for _ in range(dp_size)]
    weights = make_prompt_mean_weights(uids, counts.tolist(), normalization_num_prompts=prompts_per_minibatch)
    for offset in range(0, len(prompt_ids), prompts_per_minibatch):
        rows = []
        for uid in prompt_ids[offset : offset + prompts_per_minibatch]:
            group_rows = groups[uid]
            rows.extend(group_rows)
        partitions = get_seqlen_balanced_partitions(
            calculate_workload(lengths[rows]).tolist(), k_partitions=dp_size, equal_size=True
        )
        for rank, partition in enumerate(partitions):
            rank_rows[rank].extend(rows[i] for i in partition)
    return [row for rank in rank_rows for row in rank], weights


def prepare_prompt_mean_batch(batch, config, dp_size, *, step):
    """Attach weights to TransferQueue rows, then reorder just the actor update."""
    import transfer_queue as tq
    from tensordict import TensorDict

    validate_prompt_mean_config(config)
    if any(tag.get("is_padding", False) for tag in batch.tags):
        raise ValueError("prompt-mean requires complete prompt groups; padded rollout batches are unsupported")
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["uid", "response_mask"])
    masks = data["response_mask"].unbind()
    if any(not ((mask == 0) | (mask == 1)).all() for mask in masks):
        raise ValueError("prompt-mean expects binary response masks")
    actor = config.actor_rollout_ref.actor
    order, weights = plan_prompt_mean_batch(
        list(data["uid"]),
        [mask.sum().item() for mask in masks],
        [tag["seq_len"] for tag in batch.tags],
        responses_per_prompt=config.actor_rollout_ref.rollout.n,
        prompts_per_minibatch=actor.ppo_mini_batch_size,
        dp_size=dp_size,
        seed=actor.data_loader_seed + step,
    )
    tq.kv_batch_put(
        keys=batch.keys,
        partition_id=batch.partition_id,
        fields=TensorDict({"prompt_mean_weights": weights}, batch_size=[len(batch)]),
    )
    # Earlier puts can leave an explicit selection that excludes this new field.
    if batch.fields is not None and "prompt_mean_weights" not in batch.fields:
        batch.fields = [*batch.fields, "prompt_mean_weights"]
    batch.reorder(order)
    return batch


def prompt_mean_loss(loss_mat, loss_mask, weights, dp_size):
    """Sum pre-normalized row losses; compensate for the engine's DP mean."""
    if weights is None:
        raise ValueError("prompt-mean requires weights prepared on complete prompt groups by the v1 controller")
    if weights.shape != loss_mat.shape[:1]:
        raise ValueError("prompt-mean weights must contain one scalar per response row")
    # Accumulate low-precision model losses in FP32, retaining FP64 for gradient tests.
    dtype = torch.promote_types(loss_mat.dtype, torch.float32)
    row_sums = (loss_mat.to(dtype) * loss_mask).sum(dim=-1)
    return (row_sums * weights.to(device=loss_mat.device, dtype=dtype)).sum() * dp_size
