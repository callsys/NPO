#!/usr/bin/env bash
# Practical BPO (paper Eqs. 14-15), with the existing Qwen3/DAPO experiment budget.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

export NNODES=4
export NGPUS_PER_NODE=8
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-4node-token-mean-bpo-$(date -u +%Y%m%d-%H%M%SZ)}

# Both mirrors are needed: the v1 trainer selects the sampler log-probability
# path from algorithm.*, while the actor chooses its loss from policy_loss.*.
exec bash "$recipe_dir/train.sh" "${dry_run[@]}" \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.policy_loss.loss_mode=bpo \
    actor_rollout_ref.actor.policy_loss.bpo_epsilon="${BPO_EPSILON:-0.1}" \
    actor_rollout_ref.actor.policy_loss.bpo_weight_cap="${BPO_WEIGHT_CAP:-3.0}" \
    algorithm.rollout_correction.bypass_mode=true \
    algorithm.rollout_correction.loss_type=bpo \
    algorithm.rollout_correction.rollout_is=null \
    algorithm.rollout_correction.rollout_rs=null \
    algorithm.rollout_correction.rollout_is_batch_normalize=false \
    algorithm.rollout_correction.score_centering=false \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=true \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=bpo \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=null \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_rs=null \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize=false \
    +actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=false \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    actor_rollout_ref.rollout.logprobs_mode=processed_logprobs \
    actor_rollout_ref.rollout.topk_log_probs=0 \
    actor_rollout_ref.rollout.disable_log_stats=false \
    "$@"
