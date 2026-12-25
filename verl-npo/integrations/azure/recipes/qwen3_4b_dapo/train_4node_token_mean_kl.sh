#!/usr/bin/env bash
# Original GRPO/PPO token-mean baseline plus KL to the frozen initial model.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

export NNODES=4
export NGPUS_PER_NODE=8
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-4node-token-mean-kl-$(date -u +%Y%m%d-%H%M%SZ)}

# Native v1 creates a frozen reference policy from MODEL_PATH when use_kl_loss
# is enabled. Keep its sequence parallelism and forward budget aligned with the
# actor. FSDP2's forward-only reference uses native CPU parameter offload.
exec bash "$recipe_dir/train.sh" "${dry_run[@]}" \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef="${KL_LOSS_COEF:-0.001}" \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.ref.fsdp_config.ulysses_sequence_parallel_size="${ACTOR_SP:-2}" \
    actor_rollout_ref.rollout.disable_log_stats=false \
    "$@"
