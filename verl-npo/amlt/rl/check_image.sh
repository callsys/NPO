#!/usr/bin/env bash
# Fail unless every given AMLT YAML uses only approved base images (parsed as YAML, not as text).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
(($#)) || { echo "usage: check_image.sh <amlt-yaml> [...]" >&2; exit 2; }
# The check needs PyYAML. Without it the check fails closed instead of falling back to text matching.
for python in "${CHECK_IMAGE_PYTHON:-}" "$here/../../.venv/bin/python" python3; do
    if [[ -n "$python" ]] && "$python" -c 'import yaml' 2>/dev/null; then
        exec "$python" "$here/check_image.py" "$@"
    fi
done
echo "check_image.sh needs a Python with PyYAML; set CHECK_IMAGE_PYTHON" >&2
exit 1
