#!/usr/bin/env bash
# 64 A100 40GB GPUs: measured token-mean GRPO recipe.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

export NNODES=8
export NGPUS_PER_NODE=8
export ACTOR_SP=${ACTOR_SP:-1}
export ACTOR_TOKEN_BUDGET=${ACTOR_TOKEN_BUDGET:-24576}
export ROLLOUT_TP=${ROLLOUT_TP:-2}
export ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-64}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.75}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-8node-a10040-token-mean-$(date -u +%Y%m%d-%H%M%SZ)}

# Defer gradient synchronization until the final microbatch. The selected
# three-step 40GB trial completed without OOM or KV preemption; sampled peak
# whole-device memory was 34.14 GiB. Keep free_cache_engine=true in train.sh.
# TP=1 trials also need an appropriate concurrency/cache budget; use benchmark_a10040.sh.
exec bash "$recipe_dir/train.sh" "${dry_run[@]}" \
    actor_rollout_ref.actor.loss_agg_mode=token-mean \
    actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.agent.num_workers=16 \
    actor_rollout_ref.rollout.disable_log_stats=false \
    "$@"
