#!/usr/bin/env python3
"""Print the training command of one paper run without starting anything.

    python3 tools/show_config.py experiments/<group>/<method>

Runs `verl-npo/integrations/azure/recipes/train.sh <algo> --dry-run` with the environment of the run's
job.yaml and prints every Hydra override it would pass to the trainer. Needs `bash` and `pyyaml`.
"""
import json
import os
import subprocess
import sys
import tempfile

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAPTURE = "#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n"


def overrides(run):
    library = os.path.join(ROOT, "verl-npo")
    recipe = os.path.join(library, "integrations", "azure", "recipes", "train.sh")
    env = yaml.safe_load(open(os.path.join(run, "job.yaml")))["environment"]["env"]
    env.update(json.load(open(os.path.join(run, "run.json"))).get("unified_env") or {})
    with tempfile.TemporaryDirectory() as work:
        capture = os.path.join(work, "capture.sh")
        open(capture, "w").write(CAPTURE)
        os.chmod(capture, 0o755)
        environment = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG", "TMPDIR")}
        environment.update({k: str(v) for k, v in env.items()})
        environment.update(PYTHON=capture, MODEL_PATH="/path/to/model", DATA_DIR="/path/to/data",
                           MATH_REWARD_FILE="/path/to/math_reward.py", EXPERIMENT_NAME="dry-run")
        result = subprocess.run(["bash", recipe, environment["ALGO"], "--dry-run"], cwd=library,
                                env=environment, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(result.stderr.strip() or f"train.sh exited with {result.returncode}")
    print(result.stderr.strip(), file=sys.stderr)
    return [line.replace(library, "<verl-npo>") for line in result.stdout.splitlines()]


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    for line in overrides(os.path.abspath(sys.argv[1])):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
