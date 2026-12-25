#!/usr/bin/env bash
# Single trainer on the head, using a fresh Ray cluster owned by this batch job.
set -euo pipefail
export GPU_IDLE_FALLBACK=0
export ACTOR_SP=${ACTOR_SP:-1}
export ACTOR_TOKEN_BUDGET=${ACTOR_TOKEN_BUDGET:-24576}
export ROLLOUT_TP=${ROLLOUT_TP:-1}
export ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-64}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.75}
resume=disable
if [[ -n "${RESUME_RUN:-}" ]]; then resume=auto; fi
printf "TRAIN_CONFIG algo=%s steps=%s save_every=%s validation_every=%s nodes=%s sampler_sync_every=%s sampler_noise=%s\n" \
  "$ALGO" "$TOTAL_STEPS" "$SAVE_FREQ" "$TEST_FREQ" "$NNODES" "${SAMPLER_SYNC_EVERY:-1}" "${SAMPLER_NOISE_SCALE:-0}"
# The algorithm is selected ONLY by ALGO: train_algo.sh holds every algorithm override,
# this file holds the hardware profile and the run length shared by all algorithms.
read -r -a extra <<<"${EXTRA_OVERRIDES:-}"
if [[ "${TASK:-dapo}" == countdown-async ]]; then
  export VAL_FILE="$DATA_DIR/eval.parquet"
  exec bash "integrations/azure/recipes/qwen3_06b_countdown_async/train_async.sh" "$ALGO" "$@" \
    actor_rollout_ref.rollout.agent.num_workers=16 actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    "trainer.resume_mode=$resume" ${extra[@]+"${extra[@]}"}
fi
if [[ "${TASK:-dapo}" == dapo-aime-async ]]; then
  export VAL_FILE="$DATA_DIR/eval.parquet"
  exec bash "integrations/azure/recipes/qwen3_06b_countdown_async/train_async.sh" "$ALGO" "$@" "reward.custom_reward_function.path=$PWD/dapo_aime_reward.py" \
    actor_rollout_ref.rollout.agent.num_workers=16 actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    "trainer.resume_mode=$resume" ${extra[@]+"${extra[@]}"}
fi
if [[ "${TASK:-dapo}" == agentic-async ]]; then
  export VAL_FILE="$DATA_DIR/eval.parquet"
  exec bash "integrations/azure/recipes/qwen3_35b_agentic_async/train_agentic_async.sh" "$ALGO" "$@" \
    actor_rollout_ref.rollout.agent.num_workers=16 "actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}" \
    "trainer.resume_mode=$resume" ${extra[@]+"${extra[@]}"}
fi
recipe=qwen3_4b_dapo
if [[ "${TASK:-dapo}" == countdown ]]; then
  recipe=qwen3_06b_countdown
  export VAL_FILE="$DATA_DIR/eval.parquet"
fi
exec bash "integrations/azure/recipes/$recipe/train_algo.sh" "$ALGO" "$@" \
  actor_rollout_ref.rollout.agent.num_workers=16 actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
  "trainer.total_training_steps=$TOTAL_STEPS" "trainer.resume_mode=$resume" ${extra[@]+"${extra[@]}"}
