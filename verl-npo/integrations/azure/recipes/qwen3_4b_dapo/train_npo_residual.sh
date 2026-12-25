#!/usr/bin/env bash
# BPO response-level squared residual; KL on sampler top-k + one tail category.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

export NNODES=${NNODES:-4}
export NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-${NNODES}node-bpo-residual-$(date -u +%Y%m%d-%H%M%SZ)}

# GRPO advantages subtract the group mean without dividing by group std.
# phi=1. Sum each response before
# squaring, then divide the sum of response losses by the global valid token count.
exec bash "$recipe_dir/train.sh" "${dry_run[@]}" \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=false \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.loss_scale_factor=null \
    actor_rollout_ref.actor.use_fused_kernels=false \
    actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation=false \
    actor_rollout_ref.actor.policy_loss.loss_mode=npo \
    actor_rollout_ref.actor.policy_loss.npo_kl_chunk_size="${NPO_KL_CHUNK_SIZE:-256}" \
    algorithm.rollout_correction.bypass_mode=true \
    algorithm.rollout_correction.loss_type=npo \
    algorithm.rollout_correction.rollout_is=null \
    algorithm.rollout_correction.rollout_rs=null \
    algorithm.rollout_correction.rollout_is_batch_normalize=false \
    algorithm.rollout_correction.score_centering=false \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=true \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=npo \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=null \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs=null \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize=false \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=false \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    actor_rollout_ref.rollout.logprobs_mode=processed_logprobs \
    actor_rollout_ref.rollout.topk_log_probs="${NPO_TOPK:-128}" \
    actor_rollout_ref.rollout.disable_log_stats=false \
    "$@"
