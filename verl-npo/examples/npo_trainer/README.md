# NPO and the compared methods

Asynchronous RL post-training with a trainer on one set of nodes and vLLM rollout servers on another
(verl's v1 `separate_async` trainer, FSDP2). The rollout servers sample from an FP4-quantised copy of the
weights that is refreshed once per cycle; validation uses the trainer's weights.

| File | Content |
|---|---|
| `train.sh` | The training command: `train.sh <npo\|grpo\|grpo-no-recompute\|gspo\|sc\|tis-sc\|bpo-paper>`. Reads every setting of an experiment from the environment; `--dry-run` prints the Hydra overrides. |
| `prepare.sh` | Downloads the pinned model snapshot, builds the task data, fetches the perplexity corpus. |
| `install.sh` | Creates the Python environment the experiments used. |
| `countdown.py` | Countdown: seeded problem generator and scorer. |
| `agentic/` | ALFWorld, Sokoban and WebShop: environments, prompts, data preparation and the multi-turn agent loop. |
| `general_corpus.py` | The nine-domain general-text corpus of the perplexity evaluation (`trainer.general_nll`). |

The settings of the paper's 32 runs are in `experiments/<group>/<run>/settings.env` of the repository that
contains this directory, each with a `run.sh`. A minimal run on a Ray cluster:

```bash
set -a; source <settings.env>; set +a
export MODEL_PATH=/data/model DATA_DIR=/data/task
bash examples/npo_trainer/prepare.sh
bash examples/npo_trainer/train.sh "$ALGO"
```

`TRAINER_NNODES` x `TRAINER_GPUS_PER_NODE` GPUs train and `ROLLOUT_NNODES` x `ROLLOUT_GPUS_PER_NODE` GPUs
generate; the cluster needs both. Metrics are written to `outputs/<experiment name>/metrics.jsonl`.
The agentic task also needs `ALFWORLD_DATA` and `WEBSHOP_DATA_DIR`, the AIME task `AIME_DATA_DIR` (for
`prepare.sh`) and `MATH_REWARD_FILE` (for `train.sh`).
