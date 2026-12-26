#!/usr/bin/env bash
# Prepare the model, the task data and the general-text corpus of an experiment.
#
#   MODEL_PATH=... DATA_DIR=... bash prepare.sh <settings file>
#   e.g. from the root of the NPO repository:
#   bash verl-npo/examples/npo_trainer/prepare.sh experiments/countdown_35b/npo/settings.env
#
# Writes $MODEL_PATH (the pinned Hugging Face snapshot) and $DATA_DIR/{train,eval}.parquet, on a file
# system that every node of the cluster can read. The general-text corpus goes to the Hugging Face
# cache (HF_HOME), which the trainer nodes must share as well.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../.." && pwd)"
settings=$(realpath -- "${1:?usage: prepare.sh <settings file>}")
cd "$repo"
export PYTHONPATH="$here:$repo${PYTHONPATH:+:$PYTHONPATH}"
source "$here/clear_settings.sh"
set -a
source "$settings"
set +a
MODEL_PATH=${MODEL_PATH:?}
DATA_DIR=${DATA_DIR:?}
mkdir -p "$MODEL_PATH" "$DATA_DIR"

# MODEL is "<hub repo>@<revision>".
python3 - "${MODEL:?}" "$MODEL_PATH" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, revision = sys.argv[1].split("@")
snapshot_download(repo, revision=revision, local_dir=sys.argv[2], max_workers=4)
PY
test -s "$MODEL_PATH/config.json"

case "${TASK:?}" in
  countdown-async)
    python3 "$here/countdown.py" \
      --output-dir "$DATA_DIR" --seed "${DATA_SEED:?}" \
      --dataset-size "${COUNTDOWN_DATASET_SIZE:?}" \
      --eval-size "${COUNTDOWN_EVAL_SIZE:?}" \
      --num-operands "${COUNTDOWN_NUM_OPERANDS:?}" \
      --max-number "${COUNTDOWN_MAX_NUMBER:?}" \
      --max-target "${COUNTDOWN_MAX_TARGET:?}"
    ;;
  dapo-aime-async)
    # The training and evaluation problems are distributed with the experiments.
    cp "${AIME_DATA_DIR:?}"/{train,eval}.parquet "$DATA_DIR/"
    ;;
  agentic-async)
    export ALFWORLD_DATA=${ALFWORLD_DATA:?} WEBSHOP_DATA_DIR=${WEBSHOP_DATA_DIR:?}
    mkdir -p "$ALFWORLD_DATA" "$WEBSHOP_DATA_DIR"
    if [[ ! -d "$ALFWORLD_DATA/json_2.1.1/train" || ! -f "$ALFWORLD_DATA/logic/alfred.pddl" ]]; then
      alfworld-download -f
    fi
    # Downloads the WebShop files and builds the train/eval problems of the three environments.
    python3 -m agentic.prepare_data \
      --output-dir "$DATA_DIR" \
      --envs "${AGENTIC_ENVS:?}" \
      --train-size "${AGENTIC_TRAIN_SIZE:?}" \
      --eval-per-env "${AGENTIC_EVAL_PER_ENV:?}" \
      ${AGENTIC_EVAL_ALFWORLD:+--eval-alfworld "$AGENTIC_EVAL_ALFWORLD"} \
      ${AGENTIC_EVAL_SOKOBAN:+--eval-sokoban "$AGENTIC_EVAL_SOKOBAN"} \
      ${AGENTIC_EVAL_WEBSHOP:+--eval-webshop "$AGENTIC_EVAL_WEBSHOP"} \
      --seed "${DATA_SEED:?}" \
      --alfworld-data-dir "$ALFWORLD_DATA" \
      --webshop-data-dir "$WEBSHOP_DATA_DIR" \
      --webshop-subset "${AGENTIC_WEBSHOP_SUBSET:?}" \
      --alfworld-max-steps "${AGENTIC_ALFWORLD_MAX_STEPS:?}" \
      --sokoban-max-steps "${AGENTIC_SOKOBAN_MAX_STEPS:?}" \
      --webshop-max-steps "${AGENTIC_WEBSHOP_MAX_STEPS:?}" \
      --sokoban-dim "${AGENTIC_SOKOBAN_DIM:?}" \
      --sokoban-boxes "${AGENTIC_SOKOBAN_BOXES:?}"
    ;;
  *) echo "TASK must be countdown-async, dapo-aime-async or agentic-async" >&2; exit 2 ;;
esac
test -s "$DATA_DIR/train.parquet"
test -s "$DATA_DIR/eval.parquet"

# The general-text corpus of the perplexity evaluation, into the Hugging Face cache.
python3 -c 'import general_corpus; general_corpus.prefetch_corpus_files()'
