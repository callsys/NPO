#!/usr/bin/env bash
# BPO-v2: trainer anchor, each token squares its OWN residual (sum of squares).
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi
export NNODES=${NNODES:-4}
export NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-${NNODES}node-bpo-v2-$(date -u +%Y%m%d-%H%M%SZ)}
# NPO_SCOPE=sequence reproduces BPO-mismatch (R01) with otherwise
# identical settings. NPO_ANCHOR_MIX<1 adds the frozen long-term reference (R02).
exec bash "$recipe_dir/train_npo_residual.sh" "${dry_run[@]}" \
    actor_rollout_ref.actor.policy_loss.npo_anchor=trainer \
    actor_rollout_ref.actor.policy_loss.npo_scope="${NPO_SCOPE:-token}" \
    actor_rollout_ref.actor.policy_loss.npo_anchor_mix="${NPO_ANCHOR_MIX:-1.0}" \
    actor_rollout_ref.ref.fsdp_config.param_offload=true \
    trainer.resume_mode=disable \
    "$@"
