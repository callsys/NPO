#!/usr/bin/env bash
# Build the job directory of this run from verl-npo/ and print the submit command. Nothing is submitted.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$here/../../../tools/prepare_job.py" "$here" "${1:?usage: launch.sh <output-dir>}"
