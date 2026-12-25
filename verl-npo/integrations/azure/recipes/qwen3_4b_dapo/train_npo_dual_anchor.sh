#!/usr/bin/env bash
# R02: sampler anchor plus a frozen long-term reference inside the BPO residual.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi
export NNODES=${NNODES:-4}
export NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-${NNODES}node-bpo-dual-anchor-$(date -u +%Y%m%d-%H%M%SZ)}
exec bash "$recipe_dir/train_npo_residual.sh" "${dry_run[@]}" \
    actor_rollout_ref.actor.policy_loss.npo_anchor="${NPO_ANCHOR:-sampler}" \
    actor_rollout_ref.actor.policy_loss.npo_anchor_mix="${NPO_ANCHOR_MIX:-0.5}" \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    trainer.resume_mode=disable \
    "$@"
