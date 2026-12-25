#!/usr/bin/env bash
# One bounded, independent 64 x A100 40GB trial. Never retries or resumes training.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
profile=${1:?Usage: benchmark_a10040.sh PROFILE [--dry-run] [Hydra overrides]}
shift

export ACTOR_SP=2 ROLLOUT_TP=2 ROLLOUT_MAX_NUM_SEQS=32 ROLLOUT_GPU_MEM_UTIL=0.55
export ACTOR_TOKEN_BUDGET=24576
no_sync=true
log_prob_budget=32768
prefill_budget=8192
case "$profile" in
    baseline)
        export ACTOR_TOKEN_BUDGET=12288
        no_sync=false
        log_prob_budget=12288
        prefill_budget=4096
        ;;
    trainer) ;;
    trainer-sp1) export ACTOR_SP=1 ;;
    tp2-seq64-mem75) export ROLLOUT_MAX_NUM_SEQS=64 ROLLOUT_GPU_MEM_UTIL=0.75 ;;
    tp2-seq64-mem75-sp1) export ROLLOUT_MAX_NUM_SEQS=64 ROLLOUT_GPU_MEM_UTIL=0.75 ACTOR_SP=1 ;;
    tp1) export ROLLOUT_TP=1 ;;
    tp1-mem75) export ROLLOUT_TP=1 ROLLOUT_GPU_MEM_UTIL=0.75 ;;
    tp1-mem75-sp1) export ROLLOUT_TP=1 ROLLOUT_GPU_MEM_UTIL=0.75 ACTOR_SP=1 ;;
    tp1-sp1) export ROLLOUT_TP=1 ACTOR_SP=1 ;;
    tp1-prefill16k) export ROLLOUT_TP=1; prefill_budget=16384 ;;
    *) echo "Unknown benchmark profile: $profile" >&2; exit 2 ;;
esac
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-bench-qwen3-4b-a10040-${profile}-$(date -u +%Y%m%d-%H%M%SZ)}
dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

# Preserve the recipe's 256 x 16 rollout batch, 512-response optimizer minibatch,
# and 16K response cap. Only shorten trial duration and omit checkpoint/eval I/O.
exec bash "$recipe_dir/train_8node_a10040_token_mean.sh" "${dry_run[@]}" \
    actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation="$no_sync" \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$log_prob_budget" \
    actor_rollout_ref.rollout.max_num_batched_tokens="$prefill_budget" \
    trainer.total_training_steps="${BENCHMARK_STEPS:-3}" \
    trainer.resume_mode=disable \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.val_before_train=false \
    data.seed=42 \
    actor_rollout_ref.rollout.seed=42 \
    "$@"
