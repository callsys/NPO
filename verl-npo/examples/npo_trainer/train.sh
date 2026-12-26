#!/usr/bin/env bash
# NPO and the compared methods, asynchronous training with separate trainer and rollout nodes.
#
#   bash examples/npo_trainer/train.sh <algo> [--dry-run] [hydra overrides...]
#
#   npo                NPO: mirror-descent objective with a Nesterov anchor
#   grpo               PPO clipping; old log-probabilities recomputed by the trainer
#   grpo-no-recompute  as grpo, old log-probabilities taken from the rollout sampler
#   gspo               sequence-level importance ratio with tight clipping
#   sc                 REINFORCE with score centering
#   tis-sc             score centering with truncated token importance weights
#   bpo-paper          Bellman Policy Optimization
#
# All methods share the model, data, batch, optimizer, group-centred advantage, token-mean
# reduction and hardware layout. A method differs from grpo by its block at the end; a later
# override of a key replaces an earlier one (gspo and bpo-paper replace shared values this way).
# EXTRA_OVERRIDES follows the method, and the overrides given as arguments come last.
#
# One policy update is one optimizer step on PROMPTS_PER_UPDATE prompts x 8 responses. The
# rollout servers receive new weights every WEIGHT_SYNC_EVERY_UPDATES updates (one cycle), and
# hold a copy quantised to FP4. Every setting of an experiment is read from the environment and
# must be set (EXTRA_OVERRIDES and WORKER_ENV may be empty): a settings file defines all of them,
# so that nothing is inherited from another experiment's settings in the same shell. Run it on the
# head node of a Ray cluster that has TRAINER_NNODES x TRAINER_GPUS_PER_NODE GPUs for training and
# ROLLOUT_NNODES x ROLLOUT_GPUS_PER_NODE GPUs for the rollout servers; see README.md here.
#
# OUTPUT_DIR (default outputs/<experiment name>) receives metrics.jsonl, one record per cycle, and
# checkpoints/ when SAVE_EVERY_UPDATES > 0. It must be on a file system shared by all nodes: Ray
# may place the trainer process on any of them. A run is not resumed from its checkpoints.
#
# Paths and the experiment name are passed on literally. They must not contain a backslash, a
# dollar sign or a line break, and must not be "???" (see `literal` below); spaces and other
# characters are fine.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../.." && pwd)"
cd "$repo"

usage="usage: train.sh <npo|grpo|grpo-no-recompute|gspo|sc|tis-sc|bpo-paper> [--dry-run] [overrides...]"
algo=${1:-}
[[ -n "$algo" ]] || { echo "$usage" >&2; exit 2; }
shift
dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

# ---- task: countdown-async | dapo-aime-async | agentic-async
TASK=${TASK:?}
case "$TASK" in
    countdown-async|dapo-aime-async|agentic-async) ;;
    *) echo "TASK must be countdown-async, dapo-aime-async or agentic-async" >&2; exit 2 ;;
esac
# Set, possibly empty.
: "${EXTRA_OVERRIDES?EXTRA_OVERRIDES is not set (it may be empty)}"

# A path or a name as a Hydra string value: quoted, so that Hydra does not read "=", "," or "[" in
# it as syntax or "true" as a Boolean. Only values that passed `literal` are given to it.
hydra_str() {
    printf '"%s"' "${1//\"/\\\"}"
}
# Refuse a value that would not arrive as it is written: Hydra and OmegaConf rewrite backslashes,
# OmegaConf reads "${...}" as a reference to another setting and "???" as a missing value, and Ray
# expands "$NAME" in the environment of its workers. Called in this shell, so that a refusal
# stops the script.
literal() {
    local name
    for name; do
        : "${!name:?$name is not set}"
        if [[ "${!name}" == *[\\\$]* || "${!name}" == *[$'\n\r']* || "${!name}" == "???" ]]; then
            echo "$name must not contain a backslash, a dollar sign or a line break, and must not be ???: ${!name}" >&2
            exit 2
        fi
    done
}

# ---- schedule
TOTAL_POLICY_UPDATES=${TOTAL_POLICY_UPDATES:?}
PROMPTS_PER_UPDATE=${PROMPTS_PER_UPDATE:?}
WEIGHT_SYNC_EVERY_UPDATES=${WEIGHT_SYNC_EVERY_UPDATES:?}
ASYNC_WARMUP_CYCLES=${ASYNC_WARMUP_CYCLES:?}
MAX_STALENESS_CYCLES=${MAX_STALENESS_CYCLES:?}
EVAL_EVERY_UPDATES=${EVAL_EVERY_UPDATES:?}
SAVE_EVERY_UPDATES=${SAVE_EVERY_UPDATES:?}
if (( TOTAL_POLICY_UPDATES % WEIGHT_SYNC_EVERY_UPDATES != 0 )); then
    echo "TOTAL_POLICY_UPDATES must be divisible by WEIGHT_SYNC_EVERY_UPDATES" >&2
    exit 2
fi
cycles=$((TOTAL_POLICY_UPDATES / WEIGHT_SYNC_EVERY_UPDATES))
prompts_per_cycle=$((PROMPTS_PER_UPDATE * WEIGHT_SYNC_EVERY_UPDATES))
eval_every_cycles=$(( (EVAL_EVERY_UPDATES + WEIGHT_SYNC_EVERY_UPDATES - 1) / WEIGHT_SYNC_EVERY_UPDATES ))
save_every_cycles=$((SAVE_EVERY_UPDATES > 0 ? (SAVE_EVERY_UPDATES + WEIGHT_SYNC_EVERY_UPDATES - 1) / WEIGHT_SYNC_EVERY_UPDATES : -1))

# ---- model, data, hardware
MODEL_PATH=${MODEL_PATH:?}
DATA_DIR=${DATA_DIR:?}
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:?}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:?}
ENABLE_THINKING=${ENABLE_THINKING:?}
TRAINER_NNODES=${TRAINER_NNODES:?}
TRAINER_GPUS_PER_NODE=${TRAINER_GPUS_PER_NODE:?}
ROLLOUT_NNODES=${ROLLOUT_NNODES:?}
ROLLOUT_GPUS_PER_NODE=${ROLLOUT_GPUS_PER_NODE:?}
ACTOR_SP=${ACTOR_SP:?}
ROLLOUT_TP=${ROLLOUT_TP:?}
ACTOR_TOKEN_BUDGET=${ACTOR_TOKEN_BUDGET:?}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-$algo-$TASK-$(date -u +%Y%m%d-%H%M%SZ)}
OUTPUT_DIR=${OUTPUT_DIR:-$repo/outputs/$EXPERIMENT_NAME}
# examples/npo_trainer holds the agentic package (agent loop, environments) imported by the workers.
worker_path="$here:$repo${PYTHONPATH:+:$PYTHONPATH}"
literal here MODEL_PATH DATA_DIR EXPERIMENT_NAME OUTPUT_DIR worker_path
max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
world_size=$((TRAINER_NNODES * TRAINER_GPUS_PER_NODE))
if (( world_size % ACTOR_SP || world_size % ROLLOUT_TP || ACTOR_TOKEN_BUDGET * ACTOR_SP < max_model_len )); then
    echo "Parallelism must divide the trainer GPU count; token budget x SP must fit a full sequence" >&2
    exit 2
fi

shared=(
    trainer.use_v1=True
    trainer.v1.trainer_mode=separate_async
    trainer.v1.separate_async.hybrid_rollout.enable_switch=False
    "trainer.v1.separate_async.parameter_sync_step=$WEIGHT_SYNC_EVERY_UPDATES"
    "trainer.v1.separate_async.num_warmup_batches=$ASYNC_WARMUP_CYCLES"
    trainer.v1.sampler.sync_refill_failed_groups=false
    "trainer.v1.sampler.max_off_policy_threshold=$MAX_STALENESS_CYCLES"
    trainer.v1.sampler.max_off_policy_strategy=drop
    transfer_queue.enable=True
    "trainer.nnodes=$TRAINER_NNODES"
    "trainer.n_gpus_per_node=$TRAINER_GPUS_PER_NODE"
    "trainer.total_training_steps=$cycles"
    trainer.total_epochs=2000
    "trainer.save_freq=$save_every_cycles"
    "trainer.test_freq=$eval_every_cycles"
    trainer.val_before_train=True
    trainer.resume_mode=disable
    trainer.project_name=npo
    "trainer.experiment_name=$(hydra_str "$EXPERIMENT_NAME")"
    "trainer.logger=[console,file]"
    "trainer.default_local_dir=$(hydra_str "$OUTPUT_DIR/checkpoints")"
    # General-text perplexity, evaluated with every validation.
    +trainer.general_nll.enable=true
    "+trainer.general_nll.corpus_file=$(hydra_str "$here/general_corpus.py")"
    "+trainer.general_nll.docs_per_domain=${ONLINE_NLL_DOCS:?}"
    "+trainer.general_nll.max_tokens=${ONLINE_NLL_MAX_TOKENS:?}"
    "data.train_files=$(hydra_str "$DATA_DIR/train.parquet")"
    "data.val_files=$(hydra_str "$DATA_DIR/eval.parquet")"
    "data.train_batch_size=$prompts_per_cycle"
    data.gen_batch_size=1
    "data.val_batch_size=${VAL_BATCH_SIZE:?}"
    "data.max_prompt_length=$MAX_PROMPT_LENGTH"
    "data.max_response_length=$MAX_RESPONSE_LENGTH"
    data.filter_overlong_prompts=true
    data.truncation=error
    data.seed=42
    "+data.apply_chat_template_kwargs.enable_thinking=$ENABLE_THINKING"
    algorithm.adv_estimator=grpo
    algorithm.norm_adv_by_std_in_grpo=false
    algorithm.filter_groups.enable=false
    algorithm.use_kl_in_reward=false
    actor_rollout_ref.hybrid_engine=False
    "actor_rollout_ref.model.path=$(hydra_str "$MODEL_PATH")"
    actor_rollout_ref.model.use_remove_padding=true
    actor_rollout_ref.model.enable_gradient_checkpointing=true
    actor_rollout_ref.actor.strategy=fsdp2
    "actor_rollout_ref.actor.ppo_mini_batch_size=$PROMPTS_PER_UPDATE"
    actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=true
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$ACTOR_TOKEN_BUDGET"
    "actor_rollout_ref.actor.ulysses_sequence_parallel_size=$ACTOR_SP"
    "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=$ACTOR_SP"
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1
    actor_rollout_ref.actor.fsdp_config.param_offload=false
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false
    "actor_rollout_ref.actor.optim.optimizer=${OPTIMIZER:?}"
    "actor_rollout_ref.actor.optim.lr=${ACTOR_LR:?}"
    actor_rollout_ref.actor.optim.weight_decay=0.01
    actor_rollout_ref.actor.optim.lr_scheduler_type=constant
    actor_rollout_ref.actor.optim.lr_warmup_steps=0
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0
    actor_rollout_ref.actor.grad_clip=1.0
    actor_rollout_ref.actor.use_kl_loss=false
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    actor_rollout_ref.actor.loss_scale_factor=null
    actor_rollout_ref.actor.shuffle=false
    actor_rollout_ref.actor.clip_ratio_low=0.2
    actor_rollout_ref.actor.clip_ratio_high=0.2
    "actor_rollout_ref.ref.ulysses_sequence_parallel_size=$ACTOR_SP"
    "actor_rollout_ref.ref.fsdp_config.ulysses_sequence_parallel_size=$ACTOR_SP"
    actor_rollout_ref.ref.fsdp_config.fsdp_size=-1
    actor_rollout_ref.ref.fsdp_config.param_offload=false
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.mode=async
    "actor_rollout_ref.rollout.nnodes=$ROLLOUT_NNODES"
    "actor_rollout_ref.rollout.n_gpus_per_node=$ROLLOUT_GPUS_PER_NODE"
    actor_rollout_ref.rollout.n=8
    actor_rollout_ref.rollout.do_sample=true
    actor_rollout_ref.rollout.temperature=1.0
    actor_rollout_ref.rollout.top_p=1.0
    actor_rollout_ref.rollout.top_k=-1
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL:?}"
    "actor_rollout_ref.rollout.max_model_len=$max_model_len"
    "actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:?}"
    "actor_rollout_ref.rollout.max_num_batched_tokens=${ROLLOUT_MAX_NUM_BATCHED_TOKENS:?}"
    actor_rollout_ref.rollout.enable_chunked_prefill=true
    actor_rollout_ref.rollout.free_cache_engine=true
    actor_rollout_ref.rollout.disable_log_stats=false
    actor_rollout_ref.rollout.calculate_log_probs=true
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=$ACTOR_TOKEN_BUDGET"
    actor_rollout_ref.rollout.agent.num_workers=16
    actor_rollout_ref.rollout.ray_actor_max_concurrency=16384
    actor_rollout_ref.rollout.scheduling_policy=priority
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl
    # One trainer rank sends the weights: only that rank holds the FP4 copy.
    +actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.multi_sender=false
    # The rollout servers sample from weights quantised to FP4 (W4A16, per group of 128);
    # the trainer and validation use the full-precision weights.
    "actor_rollout_ref.rollout.sampler_weight_quant=${SAMPLER_WEIGHT_QUANT:?}"
    "actor_rollout_ref.rollout.sampler_weight_quant_group_size=${SAMPLER_WEIGHT_QUANT_GROUP_SIZE:?}"
    # A training response longer than this many tokens is generated in chunks of this size. A
    # further chunk waits for a later version of the weights (within the warm-up window), so that
    # one response can span several versions of the policy.
    "actor_rollout_ref.rollout.async_partial_chunk_tokens=${ASYNC_PARTIAL_CHUNK_TOKENS:?}"
    "actor_rollout_ref.rollout.val_kwargs.n=${VAL_N:?}"
    actor_rollout_ref.rollout.val_kwargs.do_sample=true
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0
    actor_rollout_ref.rollout.val_kwargs.top_k=-1
    reward.reward_manager.name=naive
    # Connect to the running cluster; the workers on the other nodes need the same module path and
    # the path of the metrics file (the trainer process runs on a worker).
    "+ray_kwargs.ray_init.address=${RAY_ADDRESS:-auto}"
    ray_kwargs.ray_init.runtime_env.py_executable=null
    "+ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$(hydra_str "$worker_path")"
    "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH=$(hydra_str "$OUTPUT_DIR/metrics.jsonl")"
    # No third-party verl plugins, as in the experiments.
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_PLUGINS=none
)
# Process settings of the experiment (e.g. NCCL time-outs), for the trainer and for every worker.
for name in ${WORKER_ENV:-}; do
    : "${!name:?$name is listed in WORKER_ENV but not set}"
    literal "$name"
    shared+=("+ray_kwargs.ray_init.runtime_env.env_vars.$name=$(hydra_str "${!name}")")
    export "${name?}"
done

case "$TASK" in
    countdown-async)
        task=("reward.custom_reward_function.path=$(hydra_str "$here/countdown.py")"
            reward.custom_reward_function.name=compute_score)
        ;;
    dapo-aime-async)
        literal MATH_REWARD_FILE
        task=("reward.custom_reward_function.path=$(hydra_str "${MATH_REWARD_FILE:?}")"
            reward.custom_reward_function.name=compute_score)
        ;;
    agentic-async)
        task=(actor_rollout_ref.rollout.agent.default_agent_loop=gigpo_multi_env
            "actor_rollout_ref.rollout.agent.agent_loop_config_path=$(hydra_str "$here/agentic/agent_loop_config.yaml")"
            actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=ignore_strippable)
        # The agent loop runs in Ray workers on every node and reads these from its environment.
        for name in AGENTIC_ALFWORLD_MAX_STEPS AGENTIC_SOKOBAN_MAX_STEPS AGENTIC_WEBSHOP_MAX_STEPS \
            AGENTIC_MAX_TOKENS_PER_TURN AGENTIC_SOKOBAN_DIM AGENTIC_SOKOBAN_BOXES AGENTIC_WEBSHOP_SUBSET \
            ALFWORLD_DATA WEBSHOP_DATA_DIR; do
            literal "$name"
            task+=("+ray_kwargs.ray_init.runtime_env.env_vars.$name=$(hydra_str "${!name}")")
        done
        ;;
esac

# ---- method
# Both mirrors are required: the trainer selects the sampler-logprob path from
# algorithm.rollout_correction, the actor selects its loss from policy_loss.
correction() { # loss_type rollout_is score_centering [rollout_is_threshold]
    local key
    for key in algorithm.rollout_correction +actor_rollout_ref.actor.policy_loss.rollout_correction; do
        method+=(
            "$key.bypass_mode=true"
            "$key.loss_type=$1"
            "$key.rollout_is=$2"
            "$key.rollout_is_threshold=${4:-2.0}"
            "$key.rollout_is_batch_normalize=false"
            "$key.rollout_rs=null"
            "$key.rollout_rs_threshold=null"
            "$key.score_centering=$3"
        )
    done
}
# Full logits in the trainer and the sampler's top-128 token probabilities, for SC and NPO.
sampler_head=(
    actor_rollout_ref.actor.use_fused_kernels=false
    actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
    actor_rollout_ref.rollout.topk_log_probs=128
)
method=()
case "$algo" in
    grpo) ;;
    grpo-no-recompute)
        method=(algorithm.rollout_correction.bypass_mode=true
            actor_rollout_ref.rollout.logprobs_mode=processed_logprobs)
        ;;
    gspo)
        method=(actor_rollout_ref.actor.policy_loss.loss_mode=gspo
            actor_rollout_ref.actor.clip_ratio_low=3e-4
            actor_rollout_ref.actor.clip_ratio_high=4e-4
            actor_rollout_ref.actor.clip_ratio_c=10.0)
        ;;
    bpo-paper)
        # arXiv:2609.15987, Eqs. 14-15, with the advantage divided by the group standard deviation.
        method=(algorithm.norm_adv_by_std_in_grpo=true
            actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
            actor_rollout_ref.actor.policy_loss.loss_mode=bpo
            actor_rollout_ref.actor.policy_loss.bpo_epsilon=0.1
            actor_rollout_ref.actor.policy_loss.bpo_weight_cap=3.0)
        correction bpo null false
        ;;
    sc)
        method=("${sampler_head[@]}" actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode)
        correction reinforce null true
        ;;
    tis-sc)
        method=("${sampler_head[@]}" actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode)
        correction reinforce token true "${TIS_THRESHOLD:?}"
        ;;
    npo)
        method=("${sampler_head[@]}"
            actor_rollout_ref.actor.policy_loss.loss_mode=npo
            "actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA:?}"
            "actor_rollout_ref.actor.policy_loss.npo_alpha=${NPO_ALPHA:?}")
        correction npo null false
        ;;
    *) echo "unknown algorithm: $algo" >&2; echo "$usage" >&2; exit 2 ;;
esac

export PYTHONPATH="$worker_path" TOKENIZERS_PARALLELISM=false VERL_USE_UV=0 VERL_USE_EXTERNAL_PLUGINS=none
export VERL_FILE_LOGGER_PATH="$OUTPUT_DIR/metrics.jsonl"
echo "TRAIN_CONFIG algo=$algo task=$TASK updates=$TOTAL_POLICY_UPDATES ($cycles cycles x $WEIGHT_SYNC_EVERY_UPDATES)" \
    "prompts_per_update=$PROMPTS_PER_UPDATE trainer=${TRAINER_NNODES}x$TRAINER_GPUS_PER_NODE" \
    "rollout=${ROLLOUT_NNODES}x$ROLLOUT_GPUS_PER_NODE output=$OUTPUT_DIR" >&2
# EXTRA_OVERRIDES is a list of Hydra overrides separated by white space (no quoting inside it);
# overrides with other characters can be given as arguments of this script.
read -r -a extra <<<"$EXTRA_OVERRIDES"
overrides=("${shared[@]}" "${task[@]}" ${method[@]+"${method[@]}"} ${extra[@]+"${extra[@]}"} "$@")
if (( ${#dry_run[@]} )); then
    printf '%s\n' "${overrides[@]}"
    exit 0
fi
mkdir -p "$OUTPUT_DIR"
exec python3 -m verl.trainer.main_ppo "${overrides[@]}"
