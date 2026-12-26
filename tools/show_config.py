#!/usr/bin/env python3
"""Print the training command of one paper run without starting anything.

    python3 tools/show_config.py experiments/<group>/<method>

Runs the run's `run.sh --dry-run` (i.e. `verl-npo/examples/npo_trainer/train.sh <algo> --dry-run` with
the run's `settings.env`) and prints every Hydra override it would pass to `verl.trainer.main_ppo`.
Needs `bash`.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def overrides(run):
    library = os.path.join(ROOT, "verl-npo")
    environment = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "TMPDIR")}
    environment.update(MODEL_PATH="/path/to/model", DATA_DIR="/path/to/data", OUTPUT_DIR="/path/to/output",
                       ALFWORLD_DATA="/path/to/alfworld", WEBSHOP_DATA_DIR="/path/to/webshop",
                       EXPERIMENT_NAME="dry-run")
    result = subprocess.run(["bash", os.path.join(run, "run.sh"), "--dry-run"], env=environment,
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or f"run.sh exited with {result.returncode}")
    print(result.stderr.strip(), file=sys.stderr)
    return [line.replace(library, "<verl-npo>").replace(ROOT, "<repo>") for line in result.stdout.splitlines()]


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    for line in overrides(os.path.abspath(sys.argv[1])):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
