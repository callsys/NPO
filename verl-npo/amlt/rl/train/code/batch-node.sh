#!/usr/bin/env bash
# AMLT executes this same foreground command once per node.
set -euo pipefail
export BATCH_CODE
BATCH_CODE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONUNBUFFERED=1 GPU_IDLE_FALLBACK=0 VERL_USE_UV=0 VERL_USE_EXTERNAL_PLUGINS=none
export UV_PYTHON_INSTALL_DIR=/scratch/verl-rl/python UV_CACHE_DIR=/scratch/verl-rl/uv-cache UV_NO_CONFIG=1 UV_HTTP_TIMEOUT=120
repo=/scratch/verl-rl/src
mkdir -p "$repo"
cd "$repo"
export PATH="$repo/tools:$repo/.venv/bin:$PATH" PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
unset CUDA_DEVICE_MAX_CONNECTIONS
# AzCopy's MSI login fails with "multiple user assigned identities" unless one is named.
# Use the identity selected in job.yaml; Ray workers and the Blob uploader inherit it.
export AZCOPY_MSI_CLIENT_ID=${AZCOPY_MSI_CLIENT_ID:-${AZURE_CLIENT_ID:?select an identity with _AZUREML_SINGULARITY_JOB_UAI in job.yaml}}
export MODEL_PATH=/scratch/verl-rl/model DATA_DIR=/scratch/verl-rl/data AZURE_PROFILE="$BATCH_CODE/profile.yaml"
# Reject accidental use of the wrong allocation before building the environment.
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits |
  awk -F, -v n="$NGPUS_PER_NODE" '/A100/ && $2+0 >= 78000 {ok++} END {exit !(NR == n && ok == n)}'
tar -xzf "$BATCH_CODE/verl-src.tar.gz" -C "$repo"
bash "$BATCH_CODE/install.sh"
python -c 'import torch, vllm, ray, flash_attn, verl.trainer.main_ppo; assert torch.cuda.is_available()'
mkdir -p "$MODEL_PATH" "$DATA_DIR"
case "${TASK:-dapo}" in
  dapo)
    azcopy copy "${MODEL_BLOB_DIR%/}/*" "$MODEL_PATH/" --recursive --exclude-path='.git' --output-level=essential
    for file in train.parquet aime2024.parquet; do
      azcopy copy "${DATA_BLOB_DIR%/}/$file" "$DATA_DIR/$file" --output-level=essential
      test -s "$DATA_DIR/$file"
    done
    ;;
  countdown|countdown-async|dapo-aime-async)
    # MODEL_BLOB_DIR is "<hub repo>@<revision>" and DATA_BLOB_DIR is "generated:seed=<n>": the
    # weights come from the Hugging Face Hub at a pinned revision, the problems from a seeded generator.
    # Stagger + retry across multi-node jobs to avoid anonymous HF Hub burst disconnects.
    python - "$MODEL_BLOB_DIR" "$MODEL_PATH" <<'PY'
import random, sys, time
from huggingface_hub import snapshot_download
repo, revision = sys.argv[1].split("@")
time.sleep(random.uniform(0.0, 5.0))
for attempt in range(1, 7):
    try:
        snapshot_download(repo, revision=revision, local_dir=sys.argv[2], max_workers=4)
        break
    except Exception as exc:
        if attempt == 6:
            raise
        wait = min(30.0, (2 ** attempt) + random.uniform(0.0, 3.0))
        print(f"snapshot_download attempt {attempt} failed ({exc!r}); retrying in {wait:.1f}s", flush=True)
        time.sleep(wait)
PY
    if [[ "$TASK" == dapo-aime-async ]]; then
      cp "$BATCH_CODE"/data/{train,eval}.parquet "$DATA_DIR/"
      cp "$BATCH_CODE/math_reward.py" "$repo/dapo_aime_reward.py"
    else
      python integrations/azure/recipes/qwen3_06b_countdown/countdown.py \
        --output-dir "$DATA_DIR" --seed "${DATA_BLOB_DIR#generated:seed=}" \
        --dataset-size "${COUNTDOWN_DATASET_SIZE:-60000}" \
        --eval-size "${COUNTDOWN_EVAL_SIZE:-64}" \
        --num-operands "${COUNTDOWN_NUM_OPERANDS:-4}" \
        --max-number "${COUNTDOWN_MAX_NUMBER:-100}" \
        --max-target "${COUNTDOWN_MAX_TARGET:-1000}"
    fi
    test -s "$DATA_DIR/train.parquet" && test -s "$DATA_DIR/eval.parquet"
    # The multi-domain NLL corpus shards are needed during/after training; fetch with retry + jitter.
    python - <<'PY'
import random, sys, time
sys.path.insert(0, "integrations/azure/recipes/qwen3_06b_countdown")
import ood_nll
time.sleep(random.uniform(0.0, 5.0))
for attempt in range(1, 7):
    try:
        ood_nll.prefetch_corpus_files()
        break
    except Exception as exc:
        if attempt == 6:
            raise
        wait = min(30.0, (2 ** attempt) + random.uniform(0.0, 3.0))
        print(f"prefetch_corpus_files attempt {attempt} failed ({exc!r}); retrying in {wait:.1f}s", flush=True)
        time.sleep(wait)
PY
    ;;
  agentic-async)
    # Download pinned HF model revision with stagger + retry
    python - "$MODEL_BLOB_DIR" "$MODEL_PATH" <<'PY'
import random, sys, time
from huggingface_hub import snapshot_download
repo, revision = sys.argv[1].split("@")
time.sleep(random.uniform(0.0, 5.0))
for attempt in range(1, 7):
    try:
        snapshot_download(repo, revision=revision, local_dir=sys.argv[2], max_workers=4)
        break
    except Exception as exc:
        if attempt == 6:
            raise
        wait = min(30.0, (2 ** attempt) + random.uniform(0.0, 3.0))
        print(f"snapshot_download attempt {attempt} failed ({exc!r}); retrying in {wait:.1f}s", flush=True)
        time.sleep(wait)
PY
    export ALFWORLD_DATA=${ALFWORLD_DATA:-/scratch/verl-rl/alfworld_data}
    export WEBSHOP_DATA_DIR=${WEBSHOP_DATA_DIR:-/scratch/verl-rl/webshop_data}
    mkdir -p "$ALFWORLD_DATA" "$WEBSHOP_DATA_DIR"
    # Download ALFWorld PDDL/TextWorld game files if alfworld is in AGENTIC_ENVS
    if [[ ",${AGENTIC_ENVS:-alfworld,sokoban,webshop}," == *",alfworld,"* ]]; then
      if [[ ! -d "$ALFWORLD_DATA/json_2.1.1/train" || ! -f "$ALFWORLD_DATA/logic/alfred.pddl" ]]; then
        for attempt in 1 2 3 4; do
          if timeout 240 env ALFWORLD_DATA="$ALFWORLD_DATA" alfworld-download -f; then
            break
          fi
          [[ "$attempt" -lt 4 ]] || { echo "alfworld-download failed after 4 attempts" >&2; exit 1; }
          sleep $((attempt * 5))
        done
      fi
    fi
    # Download WebShop subset JSON files & build balanced multi-env train/eval parquet
    python -m integrations.azure.recipes.qwen3_35b_agentic_async.prepare_data \
      --output-dir "$DATA_DIR" \
      --envs "${AGENTIC_ENVS:-alfworld,sokoban,webshop}" \
      --train-size "${AGENTIC_TRAIN_SIZE:-60000}" \
      --eval-per-env "${AGENTIC_EVAL_PER_ENV:-128}" \
      ${AGENTIC_EVAL_ALFWORLD:+--eval-alfworld "$AGENTIC_EVAL_ALFWORLD"} \
      ${AGENTIC_EVAL_SOKOBAN:+--eval-sokoban "$AGENTIC_EVAL_SOKOBAN"} \
      ${AGENTIC_EVAL_WEBSHOP:+--eval-webshop "$AGENTIC_EVAL_WEBSHOP"} \
      --seed "${DATA_BLOB_DIR#generated:seed=}" \
      --alfworld-data-dir "$ALFWORLD_DATA" \
      --webshop-data-dir "$WEBSHOP_DATA_DIR" \
      --webshop-subset "${AGENTIC_WEBSHOP_SUBSET:-10k}" \
      --alfworld-max-steps "${AGENTIC_ALFWORLD_MAX_STEPS:-50}" \
      --sokoban-max-steps "${AGENTIC_SOKOBAN_MAX_STEPS:-15}" \
      --webshop-max-steps "${AGENTIC_WEBSHOP_MAX_STEPS:-15}" \
      --sokoban-dim "${AGENTIC_SOKOBAN_DIM:-6}" \
      --sokoban-boxes "${AGENTIC_SOKOBAN_BOXES:-2}"
    test -s "$DATA_DIR/train.parquet" && test -s "$DATA_DIR/eval.parquet"
    # Prefetch 9-domain OOD NLL corpus shards
    python - <<'PY'
import random, sys, time
sys.path.insert(0, "integrations/azure/recipes/qwen3_06b_countdown")
import ood_nll
time.sleep(random.uniform(0.0, 5.0))
for attempt in range(1, 7):
    try:
        ood_nll.prefetch_corpus_files()
        break
    except Exception as exc:
        if attempt == 6:
            raise
        wait = min(30.0, (2 ** attempt) + random.uniform(0.0, 3.0))
        print(f"prefetch_corpus_files attempt {attempt} failed ({exc!r}); retrying in {wait:.1f}s", flush=True)
        time.sleep(wait)
PY
    ;;
  *) echo "TASK must be dapo, countdown, countdown-async, or agentic-async" >&2; exit 2 ;;
esac
test -s "$MODEL_PATH/config.json"
exec python -u "$BATCH_CODE/cluster.py"
