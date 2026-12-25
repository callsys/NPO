#!/usr/bin/env bash
# SC-only ablation of train_4node_token_mean_sc.sh: no importance-sampling weights.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-4node-token-mean-sc-only-$(date -u +%Y%m%d-%H%M%SZ)}
# null disables IS entirely; a threshold of 1 would still apply IS weighting.
exec bash "$recipe_dir/train_4node_token_mean_sc.sh" "${dry_run[@]}" \
    algorithm.rollout_correction.rollout_is=null \
    actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=null \
    "$@"
