#!/usr/bin/env bash
# Clean, unified asynchronous RL benchmark on Qwen3-0.6B + Countdown.
#
# All step/frequency parameters are expressed in ONE unambiguous unit:
#   - 1 policy update = 1 optimizer.step() on PROMPTS_PER_UPDATE prompts (x 8 completions)
#   - 1 sync cycle    = WEIGHT_SYNC_EVERY_UPDATES policy updates
#
# Knobs (all tunable via environment variables):
#   ALGO                      Algorithm preset (sc, tis-sc, bpo-trainer, bpo-v2, rb-bpo-v2,
#                             ema-bpo-v2, bpo-v3, bpo-v3-spectral, bpo-v3-ada,
#                             bpo-v3-snr, bpo-v3-decoupled, grpo)
#   TOTAL_POLICY_UPDATES      Total optimizer.step() updates across the run (default: 1920)
#   PROMPTS_PER_UPDATE        Prompts per optimizer.step() (default: 16; x8 = 128 trajectories)
#   WEIGHT_SYNC_EVERY_UPDATES Policy updates between rollout weight syncs (default: 16; staleness knob)
#   ASYNC_WARMUP_CYCLES       Number of sync-cycles pre-filled in async rollout queue (default: 2; async depth)
#   MAX_STALENESS_CYCLES      Max allowed off-policy age in sync cycles before drop (default: 8)
#   SAMPLER_NOISE_SCALE       Fixed relative Gaussian weight noise on rollout replicas (default: 0.05)
#   EMA_UPDATE_EVERY_UPDATES  Policy updates between EMA ref updates (default: 1; exact per-update EMA/Nesterov/SNR)
#   NPO_BETA             EMA decay per EMA update (default: 0.99 when EMA_UPDATE_EVERY_UPDATES=1, since 0.99^4~=0.96)
#   EVAL_EVERY_UPDATES        Policy updates between online val Acc + 4-domain NLL evals (default: 128)
#   ONLINE_NLL_DOCS           Docs per domain (x4 domains) for online NLL eval (default: 40 -> 160 docs)
#   OPTIMIZER                 SGD (default, lr=1e-2) or AdamW (lr=1e-6)
#   TRAINER_GPUS / ROLLOUT_GPUS  Dedicated GPU split (default: 8 trainer + 8 standalone rollout on 2x8 A100)
set -euo pipefail

recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
countdown_dir="$recipe_dir/../qwen3_06b_countdown"
dapo_dir="$recipe_dir/../qwen3_4b_dapo"

algo=${1:-}
[[ -n "$algo" ]] || { echo "usage: train_async.sh <algo> [--dry-run] [extra hydra overrides...]" >&2; exit 2; }
shift
dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

# ---- 1. Unified, unambiguous policy-update-based parameters ----
TOTAL_POLICY_UPDATES=${TOTAL_POLICY_UPDATES:-1920}
PROMPTS_PER_UPDATE=${PROMPTS_PER_UPDATE:-16}
WEIGHT_SYNC_EVERY_UPDATES=${WEIGHT_SYNC_EVERY_UPDATES:-16}
ASYNC_WARMUP_CYCLES=${ASYNC_WARMUP_CYCLES:-2}
MAX_STALENESS_CYCLES=${MAX_STALENESS_CYCLES:-8}
SAMPLER_NOISE_SCALE=${SAMPLER_NOISE_SCALE:-0.05}
SAMPLER_NOISE_SEED=${SAMPLER_NOISE_SEED:-0}
SAMPLER_WEIGHT_FP8=${SAMPLER_WEIGHT_FP8:-false}
SAMPLER_WEIGHT_QUANT=${SAMPLER_WEIGHT_QUANT:-none}
SAMPLER_WEIGHT_QUANT_GROUP_SIZE=${SAMPLER_WEIGHT_QUANT_GROUP_SIZE:-128}
ENABLE_THINKING=${ENABLE_THINKING:-false}
ASYNC_PARTIAL_CHUNK_TOKENS=${ASYNC_PARTIAL_CHUNK_TOKENS:-0}
ASYNC_PARTIAL_PAUSE_SECONDS=${ASYNC_PARTIAL_PAUSE_SECONDS:-0.0}
EMA_UPDATE_EVERY_UPDATES=${EMA_UPDATE_EVERY_UPDATES:-1}
export NPO_BETA=${NPO_BETA:-0.99}
EVAL_EVERY_UPDATES=${EVAL_EVERY_UPDATES:-128}
SAVE_EVERY_UPDATES=${SAVE_EVERY_UPDATES:-0}
ONLINE_NLL_ENABLE=${ONLINE_NLL_ENABLE:-true}
ONLINE_NLL_DOCS=${ONLINE_NLL_DOCS:-40}
ONLINE_NLL_MAX_TOKENS=${ONLINE_NLL_MAX_TOKENS:-512}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-64}

OPTIMIZER=${OPTIMIZER:-SGD}
if [[ "$OPTIMIZER" == "SGD" ]]; then
    ACTOR_LR=${ACTOR_LR:-1e-2}
    WEIGHT_DECAY=${WEIGHT_DECAY:-0}
    GRAD_CLIP=${GRAD_CLIP:-1e9}
else
    ACTOR_LR=${ACTOR_LR:-1e-6}
    WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
    GRAD_CLIP=${GRAD_CLIP:-1.0}
fi

# Dedicated hardware split: 1 node (8 GPUs) trainer + 1 node (8 GPUs) standalone async rollout.
TRAINER_NNODES=${TRAINER_NNODES:-1}
TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:-8}
ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:-8}

# Convert unified policy-update counts into verl v1 separate_async cycle counts.
if (( TOTAL_POLICY_UPDATES % WEIGHT_SYNC_EVERY_UPDATES != 0 )); then
    echo "TOTAL_POLICY_UPDATES ($TOTAL_POLICY_UPDATES) must be divisible by WEIGHT_SYNC_EVERY_UPDATES ($WEIGHT_SYNC_EVERY_UPDATES)" >&2
    exit 2
fi
TOTAL_SYNC_CYCLES=$((TOTAL_POLICY_UPDATES / WEIGHT_SYNC_EVERY_UPDATES))
TRAIN_BATCH_PROMPTS=$((PROMPTS_PER_UPDATE * WEIGHT_SYNC_EVERY_UPDATES))
EVAL_EVERY_CYCLES=$((EVAL_EVERY_UPDATES > 0 ? (EVAL_EVERY_UPDATES + WEIGHT_SYNC_EVERY_UPDATES - 1) / WEIGHT_SYNC_EVERY_UPDATES : -1))
SAVE_EVERY_CYCLES=$((SAVE_EVERY_UPDATES > 0 ? (SAVE_EVERY_UPDATES + WEIGHT_SYNC_EVERY_UPDATES - 1) / WEIGHT_SYNC_EVERY_UPDATES : -1))

export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-256}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-${SEQ_LEN:-512}}

echo "=== Qwen3-0.6B Countdown ASYNC Benchmark ($algo) ===" >&2
echo "  total_policy_updates=$TOTAL_POLICY_UPDATES ($TOTAL_SYNC_CYCLES sync cycles x $WEIGHT_SYNC_EVERY_UPDATES updates/cycle)" >&2
echo "  prompts_per_update=$PROMPTS_PER_UPDATE (x8=128 trajs) | async_warmup=$ASYNC_WARMUP_CYCLES cycles | max_staleness=$MAX_STALENESS_CYCLES cycles" >&2
echo "  sampler_noise=$SAMPLER_NOISE_SCALE fp8=$SAMPLER_WEIGHT_FP8 quant=$SAMPLER_WEIGHT_QUANT(g=$SAMPLER_WEIGHT_QUANT_GROUP_SIZE) thinking=$ENABLE_THINKING max_resp=$MAX_RESPONSE_LENGTH | ema_every=$EMA_UPDATE_EVERY_UPDATES updates (decay=$NPO_BETA) | eval_every=$EVAL_EVERY_UPDATES updates ($EVAL_EVERY_CYCLES cycles) | online_nll=$ONLINE_NLL_ENABLE (${ONLINE_NLL_DOCS}x9 docs, max_tok=$ONLINE_NLL_MAX_TOKENS) | val_bsz=$VAL_BATCH_SIZE" >&2
echo "  optimizer=$OPTIMIZER lr=$ACTOR_LR | trainer=${TRAINER_NNODES}x${TRAINER_GPUS_PER_NODE} | rollout=${ROLLOUT_NNODES}x${ROLLOUT_GPUS_PER_NODE}" >&2

export NNODES=$TRAINER_NNODES
export NGPUS_PER_NODE=$TRAINER_GPUS_PER_NODE
export ACTOR_SP=${ACTOR_SP:-1}
export ROLLOUT_TP=${ROLLOUT_TP:-1}
export MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3-0.6B}
export DATA_DIR=${DATA_DIR:-$HOME/data/countdown}
export TRAIN_FILE=${TRAIN_FILE:-$DATA_DIR/train.parquet}
export VAL_FILE=${VAL_FILE:-$DATA_DIR/eval.parquet}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-0.6b-countdown-async-${algo}-$(date -u +%Y%m%d-%H%M%SZ)}
export SAMPLER_NOISE_SCALE SAMPLER_NOISE_SEED

# Auto-enable hybrid sharding (fsdp_size=8) on multi-node small-model runs unless overridden,
# avoiding cross-node FSDP2 AllGather overhead on short sequences.
if [[ -z "${ACTOR_FSDP_SIZE:-}" ]]; then
    if (( TRAINER_NNODES > 1 )) && [[ "${RUNTIME_PROFILE:-default}" != "qwen4" ]] && [[ "${MODEL_BLOB_DIR:-$MODEL_PATH}" != *"35B"* ]]; then
        ACTOR_FSDP_SIZE=8
    else
        ACTOR_FSDP_SIZE=-1
    fi
fi
REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-$([[ "${MODEL_BLOB_DIR:-$MODEL_PATH}" == *"35B"* ]] && (( TRAINER_NNODES < 2 )) && echo true || echo false)}

exec bash "$dapo_dir/train_algo.sh" "$algo" ${dry_run[@]+"${dry_run[@]}"} \
    trainer.use_v1=True \
    trainer.v1.trainer_mode=separate_async \
    trainer.v1.separate_async.hybrid_rollout.enable_switch=False \
    actor_rollout_ref.hybrid_engine=False \
    "trainer.v1.separate_async.parameter_sync_step=${WEIGHT_SYNC_EVERY_UPDATES}" \
    "trainer.v1.separate_async.num_warmup_batches=${ASYNC_WARMUP_CYCLES}" \
    "trainer.v1.sampler.max_off_policy_threshold=${MAX_STALENESS_CYCLES}" \
    trainer.v1.sampler.max_off_policy_strategy=drop \
    transfer_queue.enable=True \
    "trainer.total_training_steps=${TOTAL_SYNC_CYCLES}" \
    "trainer.test_freq=${EVAL_EVERY_CYCLES}" \
    "trainer.save_freq=${SAVE_EVERY_CYCLES}" \
    trainer.val_before_train=True \
    "+trainer.online_ood_nll.enable=${ONLINE_NLL_ENABLE}" \
    "+trainer.online_ood_nll.docs_per_domain=${ONLINE_NLL_DOCS}" \
    "+trainer.online_ood_nll.max_tokens=${ONLINE_NLL_MAX_TOKENS}" \
    "data.train_batch_size=${TRAIN_BATCH_PROMPTS}" \
    "data.max_prompt_length=${MAX_PROMPT_LENGTH}" \
    "data.max_response_length=${MAX_RESPONSE_LENGTH}" \
    data.gen_batch_size=1 \
    "data.val_batch_size=${VAL_BATCH_SIZE}" \
    "+data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING}" \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.mode=async \
    "actor_rollout_ref.rollout.nnodes=${ROLLOUT_NNODES}" \
    "actor_rollout_ref.rollout.n_gpus_per_node=${ROLLOUT_GPUS_PER_NODE}" \
    "actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-64}" \
    "actor_rollout_ref.rollout.ray_actor_max_concurrency=${ROLLOUT_RAY_MAX_CONCURRENCY:-16384}" \
    actor_rollout_ref.rollout.scheduling_policy=priority \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    "actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))" \
    actor_rollout_ref.rollout.val_kwargs.n=8 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    "actor_rollout_ref.rollout.sampler_weight_noise_scale=${SAMPLER_NOISE_SCALE}" \
    "actor_rollout_ref.rollout.sampler_weight_noise_seed=${SAMPLER_NOISE_SEED}" \
    "actor_rollout_ref.rollout.sampler_weight_fp8=${SAMPLER_WEIGHT_FP8}" \
    "actor_rollout_ref.rollout.sampler_weight_quant=${SAMPLER_WEIGHT_QUANT}" \
    "actor_rollout_ref.rollout.sampler_weight_quant_group_size=${SAMPLER_WEIGHT_QUANT_GROUP_SIZE}" \
    "actor_rollout_ref.rollout.async_partial_chunk_tokens=${ASYNC_PARTIAL_CHUNK_TOKENS}" \
    "actor_rollout_ref.rollout.async_partial_pause_seconds=${ASYNC_PARTIAL_PAUSE_SECONDS}" \
    actor_rollout_ref.rollout.sampler_sync_every=1 \
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PROMPTS_PER_UPDATE}" \
    "actor_rollout_ref.actor.fsdp_config.fsdp_size=${ACTOR_FSDP_SIZE}" \
    "actor_rollout_ref.ref.fsdp_config.fsdp_size=${ACTOR_FSDP_SIZE}" \
    "actor_rollout_ref.ref.fsdp_config.param_offload=${REF_PARAM_OFFLOAD}" \
    "actor_rollout_ref.actor.policy_loss.npo_ema_update_every=${EMA_UPDATE_EVERY_UPDATES}" \
    "actor_rollout_ref.actor.optim.optimizer=${OPTIMIZER}" \
    "actor_rollout_ref.actor.optim.lr=${ACTOR_LR}" \
    "actor_rollout_ref.actor.optim.weight_decay=${WEIGHT_DECAY}" \
    "actor_rollout_ref.actor.grad_clip=${GRAD_CLIP}" \
    "reward.custom_reward_function.path=$countdown_dir/countdown.py" \
    reward.custom_reward_function.name=compute_score \
    "$@"
