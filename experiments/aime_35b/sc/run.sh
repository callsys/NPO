#!/usr/bin/env bash
# Run this experiment on the head node of a Ray cluster; see README.md, section "Reproducing a run".
#   MODEL_PATH=... DATA_DIR=... bash run.sh [--dry-run]
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
set -a
source "$here/settings.env"
set +a
export MATH_REWARD_FILE="$here/../math_reward.py"
exec bash "$here/../../../verl-npo/examples/npo_trainer/train.sh" "$ALGO" "$@"
