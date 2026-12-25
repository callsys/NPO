#!/usr/bin/env bash
# Qwen3-4B-Instruct-2507 | DAPO English | synchronous GRPO | A100 80GB
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$repo_dir"

dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

PYTHON=${PYTHON:-python3}
NNODES=${NNODES:-4}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
ACTOR_SP=${ACTOR_SP:-2}
ROLLOUT_TP=${ROLLOUT_TP:-2}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-2048}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
ACTOR_TOKEN_BUDGET=${ACTOR_TOKEN_BUDGET:-12288}
DATA_DIR=${DATA_DIR:-/mnt/yourstorageaccount/USER/data/dapo_math_17k_en_verl}
TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/train.parquet}
VAL_FILE=${VAL_FILE:-$DATA_DIR/aime2024.parquet}
mounted_model=/mnt/USER/reason/checkpoints/Qwen3-4B-Instruct-2507
if [[ -z "${MODEL_PATH:-}" ]]; then
    if [[ -d "$mounted_model" ]]; then
        MODEL_PATH=$mounted_model
    else
        MODEL_PATH=Qwen/Qwen3-4B-Instruct-2507
    fi
fi
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-${NNODES}node-16k-$(date -u +%Y%m%d-%H%M%SZ)}

for value in "$NNODES" "$NGPUS_PER_NODE" "$ACTOR_SP" "$ROLLOUT_TP" "$MAX_PROMPT_LENGTH" "$MAX_RESPONSE_LENGTH" "$ACTOR_TOKEN_BUDGET"; do
    if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
        echo "Node, GPU, parallelism and token limits must be positive integers" >&2
        exit 2
    fi
done
world_size=$((NNODES * NGPUS_PER_NODE))
max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
if (( world_size % ACTOR_SP || world_size % ROLLOUT_TP || 8 % ACTOR_SP || 8 % ROLLOUT_TP )); then
    echo "Parallelism must divide the GPU count and Qwen3-4B's 8 KV heads" >&2
    exit 2
fi
if (( 512 % (world_size / ACTOR_SP) || ACTOR_TOKEN_BUDGET * ACTOR_SP < max_model_len )); then
    echo "512 responses must divide across actor DP ranks; token budget × SP must fit a full sequence" >&2
    exit 2
fi
if (( ${#dry_run[@]} == 0 )); then
    for path in "$TRAIN_FILE" "$VAL_FILE"; do
        [[ -f "$path" ]] || { echo "Missing $path; run prepare_data.py first" >&2; exit 2; }
    done
fi

export PYTHONPATH="$repo_dir${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export VERL_USE_UV=0
printf '%s\n' \
    "Recipe: 256 prompts × 16 responses = 4096 responses/rollout step" \
    "Minibatch: 32 prompts × 16 = 512 responses; 8 optimizer updates/step; ppo_epochs=1" \
    "Budget: 2000 rollout/training steps = 16000 optimizer updates" \
    "Model: $MODEL_PATH; response limit: $MAX_RESPONSE_LENGTH; nodes: $NNODES × $NGPUS_PER_NODE GPUs" >&2

launcher=("$PYTHON" -m integrations.azure.launch --experiment "$EXPERIMENT_NAME"
    --ray-address "${RAY_ADDRESS:-auto}" --base-config ppo_trainer)
if [[ -n "${AZURE_PROFILE:-}" ]]; then
    launcher+=(--profile "$AZURE_PROFILE")
fi


# Native v1 multiplies ppo_mini_batch_size by rollout.n. Do NOT set this to 512.
exec "${launcher[@]}" "${dry_run[@]}" -- \
    trainer.use_v1=true \
    trainer.v1.trainer_mode=sync \
    trainer.v1.sampler.sync_refill_failed_groups=false \
    trainer.nnodes="$NNODES" \
    trainer.n_gpus_per_node="$NGPUS_PER_NODE" \
    trainer.total_training_steps=2000 \
    trainer.total_epochs=2000 \
    trainer.save_freq="${SAVE_FREQ:-10}" \
    trainer.test_freq="${TEST_FREQ:-20}" \
    trainer.val_before_train=false \
    trainer.resume_mode=auto \
    data.train_files="$TRAIN_FILE" \
    data.val_files="$VAL_FILE" \
    data.train_batch_size=256 \
    data.gen_batch_size=256 \
    data.val_batch_size=32 \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.filter_overlong_prompts=true \
    data.truncation=error \
    data.seed=42 \
    algorithm.adv_estimator=grpo \
    algorithm.norm_adv_by_std_in_grpo=true \
    algorithm.filter_groups.enable=false \
    algorithm.use_kl_in_reward=false \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.strategy=fsdp2 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_epochs=1 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$ACTOR_TOKEN_BUDGET" \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size="$ACTOR_SP" \
    actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size="$ACTOR_SP" \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size="$ACTOR_SP" \
    actor_rollout_ref.ref.fsdp_config.ulysses_sequence_parallel_size="$ACTOR_SP" \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR:-1e-6}" \
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0 \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.loss_agg_mode=prompt-mean \
    actor_rollout_ref.actor.shuffle=false \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.do_sample=true \
    actor_rollout_ref.rollout.temperature="${TEMPERATURE:-1.0}" \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size="$ROLLOUT_TP" \
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL:-0.6}" \
    actor_rollout_ref.rollout.max_model_len="$max_model_len" \
    actor_rollout_ref.rollout.max_num_seqs="${ROLLOUT_MAX_NUM_SEQS:-32}" \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.enable_chunked_prefill=true \
    actor_rollout_ref.rollout.free_cache_engine=true \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$ACTOR_TOKEN_BUDGET" \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=false \
    reward.reward_manager.name=naive \
    ray_kwargs.ray_init.runtime_env.py_executable=null \
    "$@"
