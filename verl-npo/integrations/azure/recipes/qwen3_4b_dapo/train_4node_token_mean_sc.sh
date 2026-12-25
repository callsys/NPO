#!/usr/bin/env bash
# 32 A100 80GB GPUs: GRPO advantages, token-mean REINFORCE, Token-TIS + score centering.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

export NNODES=4
export NGPUS_PER_NODE=8
export ACTOR_SP=${ACTOR_SP:-2}
export ACTOR_TOKEN_BUDGET=${ACTOR_TOKEN_BUDGET:-12288}
export ROLLOUT_TP=${ROLLOUT_TP:-2}
export ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-32}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.6}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-4node-token-mean-sc-$(date -u +%Y%m%d-%H%M%SZ)}

# Native score centering requires bypass REINFORCE: this intentionally replaces
# PPO clipping. Keep the algorithm and actor correction settings identical.
# topk_log_probs records the sampler head; it does not truncate top_k=-1 sampling.
exec bash "$recipe_dir/train.sh" "${dry_run[@]}" \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.use_fused_kernels=false \
    actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation=false \
    algorithm.rollout_correction.bypass_mode=true \
    algorithm.rollout_correction.loss_type=reinforce \
    algorithm.rollout_correction.rollout_is=token \
    algorithm.rollout_correction.rollout_is_threshold=2.0 \
    algorithm.rollout_correction.rollout_is_batch_normalize=false \
    algorithm.rollout_correction.rollout_rs=null \
    algorithm.rollout_correction.rollout_rs_threshold=null \
    algorithm.rollout_correction.score_centering=true \
    actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=true \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=reinforce \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=token \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold=2.0 \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=true \
    actor_rollout_ref.rollout.topk_log_probs=128 \
    actor_rollout_ref.rollout.disable_log_stats=false \
    "$@"
