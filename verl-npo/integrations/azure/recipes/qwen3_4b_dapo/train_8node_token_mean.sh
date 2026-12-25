#!/usr/bin/env bash
# 64 A100 80GB GPUs: synchronous token-mean GRPO with larger local token batches.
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
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-8node-token-mean-$(date -u +%Y%m%d-%H%M%SZ)}

exec bash "$recipe_dir/train.sh" "${dry_run[@]}" \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.agent.num_workers=16 \
    actor_rollout_ref.rollout.disable_log_stats=false \
    "$@"
