#!/usr/bin/env bash
# Qwen3-0.6B on Countdown: the Score Centering paper's small setting (arXiv:2609.20807, section B.1),
# with the same algorithm presets as ../qwen3_4b_dapo/train_algo.sh.
#
#   bash train_algo.sh <grpo|sc|tis-sc|bpo-sampler|bpo-trainer|bpo-v2|bpo-v2-alpha> [--dry-run] [overrides...]
#
# Paper setting: 64 prompts x 8 completions = 512 sequences and ONE optimizer step per batch,
# SGD with a fixed learning rate of 1e-2, prompt + completion capped at 512 tokens, rewards in
# {-1, +1} centered per prompt, chat prompt with thinking disabled, top-128 sampler logprobs.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
algo=${1:-}
[[ -n "$algo" ]] || { echo "usage: train_algo.sh <algo> [--dry-run] [overrides...]" >&2; exit 2; }
shift
dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

export NNODES=${NNODES:-1}
export NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
export ACTOR_SP=${ACTOR_SP:-1} ROLLOUT_TP=${ROLLOUT_TP:-1} MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-256}
export MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-0.6B}
export DATA_DIR=${DATA_DIR:-$HOME/data/countdown}
export TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/train.parquet} VAL_FILE=${VAL_FILE:-$DATA_DIR/eval.parquet}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-0.6b-countdown-${algo}-$(date -u +%Y%m%d-%H%M%SZ)}
export MAX_RESPONSE_LENGTH=${SEQ_LEN:-512}
# The paper takes ONE optimizer step per batch. UPDATES_PER_STEP splits the same 512 sequences into
# that many minibatches; the trainer-anchor BPO presets only have feedback from the second update on.
updates=${UPDATES_PER_STEP:-1}
case "$updates" in
    1|2|4|8) ;;
    *) echo "UPDATES_PER_STEP must be 1, 2, 4 or 8" >&2; exit 2 ;;
esac
echo "Countdown: 64 prompts x 8 = 512 sequences and $updates optimizer update(s) per step (overrides the 4B banner below)" >&2

exec bash "$recipe_dir/../qwen3_4b_dapo/train_algo.sh" "$algo" ${dry_run[@]+"${dry_run[@]}"} \
    data.train_batch_size=64 \
    data.gen_batch_size=64 \
    data.val_batch_size=64 \
    +data.apply_chat_template_kwargs.enable_thinking=false \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.max_model_len="$MAX_RESPONSE_LENGTH" \
    actor_rollout_ref.rollout.val_kwargs.n=8 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    "actor_rollout_ref.actor.ppo_mini_batch_size=$((64 / updates))" \
    "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra,hf_model]" \
    actor_rollout_ref.actor.optim.optimizer=SGD \
    "actor_rollout_ref.actor.optim.lr=${ACTOR_LR:-1e-2}" \
    actor_rollout_ref.actor.optim.weight_decay=0 \
    "actor_rollout_ref.actor.grad_clip=${GRAD_CLIP:-1e9}" \
    trainer.val_before_train=true \
    "reward.custom_reward_function.path=$recipe_dir/countdown.py" \
    reward.custom_reward_function.name=compute_score \
    "$@"
