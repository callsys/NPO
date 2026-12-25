#!/usr/bin/env bash
# BPO response-level squared residual on 4 x 8 GPUs.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export NNODES=4
export NGPUS_PER_NODE=8
exec bash "$recipe_dir/train_npo_residual.sh" "$@"
