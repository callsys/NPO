#!/usr/bin/env bash
# Build a self-contained AMLT work directory for the clean Qwen3-0.6B Countdown ASYNC benchmark.
#
# All step/frequency knobs are in ONE unambiguous unit: policy updates (= 1 optimizer.step()).
#
#   bash amlt/rl/train/prepare_async.sh <algo> [output-dir]
#   WEIGHT_SYNC_EVERY_UPDATES=32 ASYNC_WARMUP_CYCLES=3 SAMPLER_NOISE_SCALE=0.05 \
#     bash amlt/rl/train/prepare_async.sh npo [output-dir]
#
# Uses the unique approved ConMon P0 Singularity image:
#   YOUR_REGISTRY.azurecr.io/YOUR_NAMESPACE/nvpt_2602_v9:safe
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"

algo=${1:-}
[[ -n "$algo" ]] || { echo "usage: prepare_async.sh <algo> [output-dir]" >&2; exit 2; }
rev=$(git -C "$repo" rev-parse --verify "${REV:-HEAD}^{commit}")

TRAINER_NNODES=${TRAINER_NNODES:-1}
ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
TOTAL_NNODES=$((TRAINER_NNODES + ROLLOUT_NNODES))
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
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
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-512}
COUNTDOWN_DATASET_SIZE=${COUNTDOWN_DATASET_SIZE:-60000}
COUNTDOWN_EVAL_SIZE=${COUNTDOWN_EVAL_SIZE:-64}
COUNTDOWN_NUM_OPERANDS=${COUNTDOWN_NUM_OPERANDS:-4}
COUNTDOWN_MAX_NUMBER=${COUNTDOWN_MAX_NUMBER:-100}
COUNTDOWN_MAX_TARGET=${COUNTDOWN_MAX_TARGET:-1000}
ASYNC_PARTIAL_CHUNK_TOKENS=${ASYNC_PARTIAL_CHUNK_TOKENS:-0}
ASYNC_PARTIAL_PAUSE_SECONDS=${ASYNC_PARTIAL_PAUSE_SECONDS:-0.0}
EMA_UPDATE_EVERY_UPDATES=${EMA_UPDATE_EVERY_UPDATES:-1}
NPO_BETA=${NPO_BETA:-0.99}
EVAL_EVERY_UPDATES=${EVAL_EVERY_UPDATES:-128}
ONLINE_NLL_DOCS=${ONLINE_NLL_DOCS:-40}
ONLINE_NLL_MAX_TOKENS=${ONLINE_NLL_MAX_TOKENS:-512}
VAL_BATCH_SIZE=${VAL_BATCH_SIZE:-64}
OPTIMIZER=${OPTIMIZER:-SGD}
ACTOR_LR=${ACTOR_LR:-}
NPO_ANCHOR_MIX=${NPO_ANCHOR_MIX:-0.0}
MODEL_BLOB_DIR=${MODEL_BLOB_DIR:-Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca}
RUNTIME_PROFILE=${RUNTIME_PROFILE:-default}
ACTOR_SP=${ACTOR_SP:-1}
ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-64}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.75}
ACTOR_TOKEN_BUDGET=${ACTOR_TOKEN_BUDGET:-24576}
EXTRA_OVERRIDES=${EXTRA_OVERRIDES:-}

if (( TOTAL_POLICY_UPDATES % WEIGHT_SYNC_EVERY_UPDATES != 0 )); then
    echo "TOTAL_POLICY_UPDATES ($TOTAL_POLICY_UPDATES) must be divisible by WEIGHT_SYNC_EVERY_UPDATES ($WEIGHT_SYNC_EVERY_UPDATES)" >&2
    exit 2
fi
TOTAL_SYNC_CYCLES=$((TOTAL_POLICY_UPDATES / WEIGHT_SYNC_EVERY_UPDATES))

out=${2:-"$PWD/amlt-async-${algo}-${rev:0:8}-${TRAINER_NNODES}t${ROLLOUT_NNODES}r-sync${WEIGHT_SYNC_EVERY_UPDATES}-w${ASYNC_WARMUP_CYCLES}-n${SAMPLER_NOISE_SCALE}"}
[[ "$out" == /* ]] || out="$PWD/$out"
[[ ! -e "$out" ]] || { echo "Output exists; choose a new directory: $out" >&2; exit 2; }

sources=(
    LICENSE Notice.txt README.md pyproject.toml setup.py verl integrations/__init__.py
    integrations/azure/__init__.py integrations/azure/artifacts.py integrations/azure/checkpoint.py
    integrations/azure/launch.py integrations/azure/settings.py integrations/azure/storage.py
    integrations/azure/profile.yaml
    integrations/azure/recipes/qwen3_4b_dapo/prepare_data.py
    integrations/azure/recipes/qwen3_4b_dapo/train.sh
    integrations/azure/recipes/qwen3_4b_dapo/train_algo.sh
    integrations/azure/recipes/qwen3_06b_countdown/countdown.py
    integrations/azure/recipes/qwen3_06b_countdown/ood_kl.py
    integrations/azure/recipes/qwen3_06b_countdown/ood_nll.py
    integrations/azure/recipes/qwen3_06b_countdown/online_nll.py
    integrations/azure/recipes/qwen3_06b_countdown/train_algo.sh
    integrations/azure/recipes/qwen3_06b_countdown_async/train_async.sh
    integrations/azure/recipes/qwen3_06b_countdown_async/README.md
)

if [[ -n "$(git -C "$repo" status --porcelain -- "${sources[@]}" amlt/rl)" ]] ||
    ! git -C "$repo" diff --quiet "$rev" -- "${sources[@]}" amlt/rl; then
    echo "Commit the training sources and amlt/rl/train first; they differ from $rev" >&2
    exit 2
fi

mkdir -p "$out"
cp -R "$here/code" "$out/code"

cat > "$out/job.yaml" <<YAML
description: Qwen3-0.6B Countdown ASYNC RL ($algo, ${TRAINER_NNODES}T+${ROLLOUT_NNODES}R, sync=${WEIGHT_SYNC_EVERY_UPDATES}, warmup=${ASYNC_WARMUP_CYCLES}, noise=${SAMPLER_NOISE_SCALE}), ${TOTAL_NNODES} x ${NGPUS_PER_NODE} A100 80GB
target:
  service: sing
  name: YOUR_CLUSTER
  resource_group: YOUR_RESOURCE_GROUP
  workspace_name: YOUR_WORKSPACE
  workspace_resource_group: YOUR_RESOURCE_GROUP
  workspace_subscription_id: YOUR_SUBSCRIPTION_ID
environment:
  registry: YOUR_REGISTRY.azurecr.io
  image: YOUR_NAMESPACE/nvpt_2602_v9:safe
  env:
    ALGO: "${algo}"
    TASK: "countdown-async"
    NPO_ANCHOR_MIX: "${NPO_ANCHOR_MIX}"
    TIS_THRESHOLD: "2.0"
    TOTAL_POLICY_UPDATES: "${TOTAL_POLICY_UPDATES}"
    PROMPTS_PER_UPDATE: "${PROMPTS_PER_UPDATE}"
    WEIGHT_SYNC_EVERY_UPDATES: "${WEIGHT_SYNC_EVERY_UPDATES}"
    ASYNC_WARMUP_CYCLES: "${ASYNC_WARMUP_CYCLES}"
    MAX_STALENESS_CYCLES: "${MAX_STALENESS_CYCLES}"
    SAMPLER_NOISE_SCALE: "${SAMPLER_NOISE_SCALE}"
    SAMPLER_NOISE_SEED: "${SAMPLER_NOISE_SEED}"
    SAMPLER_WEIGHT_FP8: "${SAMPLER_WEIGHT_FP8}"
    SAMPLER_WEIGHT_QUANT: "${SAMPLER_WEIGHT_QUANT}"
    SAMPLER_WEIGHT_QUANT_GROUP_SIZE: "${SAMPLER_WEIGHT_QUANT_GROUP_SIZE}"
    ENABLE_THINKING: "${ENABLE_THINKING}"
    MAX_RESPONSE_LENGTH: "${MAX_RESPONSE_LENGTH}"
    COUNTDOWN_DATASET_SIZE: "${COUNTDOWN_DATASET_SIZE}"
    COUNTDOWN_EVAL_SIZE: "${COUNTDOWN_EVAL_SIZE}"
    COUNTDOWN_NUM_OPERANDS: "${COUNTDOWN_NUM_OPERANDS}"
    COUNTDOWN_MAX_NUMBER: "${COUNTDOWN_MAX_NUMBER}"
    COUNTDOWN_MAX_TARGET: "${COUNTDOWN_MAX_TARGET}"
    ASYNC_PARTIAL_CHUNK_TOKENS: "${ASYNC_PARTIAL_CHUNK_TOKENS}"
    ASYNC_PARTIAL_PAUSE_SECONDS: "${ASYNC_PARTIAL_PAUSE_SECONDS}"
    EMA_UPDATE_EVERY_UPDATES: "${EMA_UPDATE_EVERY_UPDATES}"
    NPO_BETA: "${NPO_BETA}"
    EVAL_EVERY_UPDATES: "${EVAL_EVERY_UPDATES}"
    ONLINE_NLL_ENABLE: "true"
    ONLINE_NLL_DOCS: "${ONLINE_NLL_DOCS}"
    ONLINE_NLL_MAX_TOKENS: "${ONLINE_NLL_MAX_TOKENS}"
    VAL_BATCH_SIZE: "${VAL_BATCH_SIZE}"
    OPTIMIZER: "${OPTIMIZER}"
    ACTOR_LR: "${ACTOR_LR}"
    RUNTIME_PROFILE: "${RUNTIME_PROFILE}"
    ACTOR_SP: "${ACTOR_SP}"
    ROLLOUT_TP: "${ROLLOUT_TP}"
    ROLLOUT_MAX_NUM_SEQS: "${ROLLOUT_MAX_NUM_SEQS}"
    ROLLOUT_GPU_MEM_UTIL: "${ROLLOUT_GPU_MEM_UTIL}"
    ACTOR_TOKEN_BUDGET: "${ACTOR_TOKEN_BUDGET}"
    TRAINER_NNODES: "${TRAINER_NNODES}"
    TRAINER_GPUS_PER_NODE: "${NGPUS_PER_NODE}"
    ROLLOUT_NNODES: "${ROLLOUT_NNODES}"
    ROLLOUT_GPUS_PER_NODE: "${NGPUS_PER_NODE}"
    NNODES: "${TOTAL_NNODES}"
    NGPUS_PER_NODE: "${NGPUS_PER_NODE}"
    TOTAL_STEPS: "${TOTAL_SYNC_CYCLES}"
    SAVE_FREQ: "-1"
    TEST_FREQ: "-1"
    EXTRA_OVERRIDES: "${EXTRA_OVERRIDES}"
    MODEL_BLOB_DIR: "${MODEL_BLOB_DIR}"
    DATA_BLOB_DIR: "generated:seed=0"
    VERL_AZURE_AUTH: azcopy
    AZCOPY_AUTO_LOGIN_TYPE: MSI
    WANDB_MODE: disabled
    RESUME_RUN: ""
    RESUME_STEP: ""
code:
  local_dir: ./code
jobs:
  - name: rl-countdown-async
    sku: ${TOTAL_NNODES}x80G8-A100-IB-NvLink
    sla_tier: Standard
    identity: managed
    process_count_per_node: 1
    mpi: false
    submit_args:
      env:
        SHARED_MEMORY_PERCENT: "0.5"
        _AZUREML_SINGULARITY_JOB_UAI: /subscriptions/YOUR_SUBSCRIPTION_ID/resourcegroups/YOUR_RESOURCE_GROUP/providers/Microsoft.ManagedIdentity/userAssignedIdentities/YOUR_IDENTITY
    command:
      - bash batch-node.sh
YAML

git -C "$repo" -c core.autocrlf=false -c core.eol=lf archive --format=tar.gz --output="$out/code/verl-src.tar.gz" "$rev" -- "${sources[@]}"
printf '%s\n' "$rev" > "$out/code/SOURCE_REVISION"
bash "$here/../check_image.sh" "$out/job.yaml"
echo "Prepared $out (algo=$algo, task=countdown-async, nodes=${TRAINER_NNODES}T+${ROLLOUT_NNODES}R=${TOTAL_NNODES}, updates=$TOTAL_POLICY_UPDATES, sync=$WEIGHT_SYNC_EVERY_UPDATES, warmup=$ASYNC_WARMUP_CYCLES, noise=$SAMPLER_NOISE_SCALE, source=$rev)"
