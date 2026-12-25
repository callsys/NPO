#!/usr/bin/env bash
# R01 trainer-anchor BPO on 64 A100 80GB GPUs.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

export NNODES=8
export NGPUS_PER_NODE=8
export ACTOR_SP=${ACTOR_SP:-2}
export ACTOR_TOKEN_BUDGET=${ACTOR_TOKEN_BUDGET:-24576}
export ROLLOUT_TP=${ROLLOUT_TP:-1}
export ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-64}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.65}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-8node-a10080-bpo-trainer-anchor-no-std-$(date -u +%Y%m%d-%H%M%SZ)}

# Match the 80GB GRPO rollout profile. BPO retains per-microbatch gradient
# synchronization to leave memory for its non-fused logits and KL computation.
exec bash "$recipe_dir/train_npo_residual.sh" "${dry_run[@]}" \
    actor_rollout_ref.actor.policy_loss.npo_anchor=trainer \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.agent.num_workers=16 \
    trainer.resume_mode=disable \
    "$@"
