#!/usr/bin/env bash
# R02 with the existing 4 x 8 A100 baseline settings.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export NNODES=4
export NGPUS_PER_NODE=8
exec bash "$recipe_dir/train_npo_dual_anchor.sh" "$@"
