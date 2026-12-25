#!/usr/bin/env bash
# R01 trainer-anchor ablation with the existing 64 x A100 40GB BPO settings.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-8node-a10040-bpo-trainer-anchor-$(date -u +%Y%m%d-%H%M%SZ)}
# Anchor choice is the ablation variable.
exec bash "$recipe_dir/train_8node_a10040_npo_residual.sh" "${dry_run[@]}" \
    actor_rollout_ref.actor.policy_loss.npo_anchor=trainer \
    trainer.resume_mode=disable \
    "$@"
