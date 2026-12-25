# Experiments

32 runs in five groups. Each run has a directory `experiments/<group>/<method>/`:

| File | Content |
|---|---|
| `job.yaml` | The job file of the run. The settings that differ between runs are in its `environment.env` block; the settings shared by all runs are in `verl-npo/integrations/azure/recipes/train.sh`. Cluster, storage, registry and identity are placeholders (`YOUR_...`). |
| `launch.sh` | Builds the job directory from `verl-npo/`. Submits nothing. |
| `run.json` | Experiment name, container image, names of the training runs and of the log sets. |
| `logs/` | stdout/stderr of every node, for every attempt the platform kept (`std_log_process_<node>.txt`, `retry_001/...`). |
| `metrics/<training run>/` | `metrics.jsonl` written by the head node of each attempt, the list of stored files with modification times (`blobs.json`), the committed checkpoints (`checkpoints.json`), and `config/run-identity.json`. |

`experiments/manifest.json` lists all runs. `experiments/paper_tables/` holds the paper's result tables
(LaTeX) that `tools/verify_tables.py` compares against. `experiments/aime_35b/data/` and
`experiments/aime_35b/math_reward.py` are the training/evaluation data and the scorer that are packaged with
every AIME job.

Private information about the infrastructure (accounts, subscriptions, clusters, storage, registry, user
names, IP addresses, platform job ids) was removed from job files, logs and metric files; IP addresses and
ids are replaced consistently, so lines that refer to the same node still do. Some variables in the records
were renamed to the names used in this repository, and an unused setting was removed from the configuration
records (one line of each configuration dump in the logs, one key of each `run-identity.json`); the file sizes
listed in `blobs.json` are those of the files in this repository. The training and evaluation results are
unchanged.

The experiments were run with a development version of the library that also contained earlier variants
of the method and stress-test options. After the runs, the library was reduced to the code path the
experiments used. The logs therefore mention things that no longer exist:

- options that selected the path now hard-wired: `npo_anchor=trainer`, `npo_scope=token_rb`,
  `npo_anchor_mix=0.0`, `async_partial_pause_seconds=-1`;
- a value that is now left at its default: `npo_kl_chunk_size=256`;
- options that were switched off in every run: `sampler_sync_every=1`, `sampler_weight_noise_scale=0.0`,
  `sampler_weight_fp8=false`, and the alternative anchor updates;
- a default that every run overrode: `loss_agg_mode=prompt-mean` appears first in the override lists of the
  logs and is replaced by `token-mean` later in the same list;
- the script names `train_algo.sh`, `train_async.sh`, `train_agentic_async.sh` (now one file,
  `integrations/azure/recipes/train.sh`) and the directory `amlt/rl/train/code` (now `launcher/`).

The corresponding environment variables were dropped from the job files. `python3 tools/show_config.py
experiments/<group>/<method>` prints the configuration this repository starts for a run; apart from the
options above it is the configuration recorded in the run's logs.

## From job file to training command

1. `amlt run job.yaml` uploads `code/` and starts `bash batch-node.sh` on every node.
2. `verl-npo/launcher/batch-node.sh` unpacks `verl-src.tar.gz`, runs `install.sh` (Python environment),
   downloads the model (`MODEL_BLOB_DIR=<hf repo>@<revision>`), prepares the task data and the perplexity
   corpus, then runs `cluster.py`.
3. `verl-npo/launcher/cluster.py` forms the Ray cluster across nodes, handles checkpoints and resume, and
   runs `integrations/azure/recipes/train.sh $ALGO` on the head node.
4. `train.sh` turns the environment of the job file into Hydra overrides (the settings shared by all
   methods, the task selected by `TASK`, and the method selected by its first argument) and starts
   `python -m integrations.azure.launch ... -- <overrides>`, i.e. verl's `main_ppo` with the v1
   `separate_async` trainer.

`python3 tools/show_config.py experiments/<group>/<method>` runs step 4 in dry-run mode and prints the full
list of overrides without starting anything.

To run outside Azure ML, steps 1–3 have to be replaced by your own cluster setup; step 4 needs the
environment variables of the job file (plus `unified_env` of `run.json`, where present), `MODEL_PATH`,
`DATA_DIR` with `train.parquet` and `eval.parquet`, for `TASK=dapo-aime-async` also `MATH_REWARD_FILE`
(the path of `experiments/aime_35b/math_reward.py`), and a Ray cluster.

## Settings shared by the 35B groups

Model `Qwen/Qwen3.6-35B-A3B@345d467b117d1fd5eda9b879a5988de9ae5f47a7`; 4 nodes × 8 A100-80G (2 trainer nodes,
2 rollout nodes); vLLM rollout with tensor-parallel 2; rollout weights quantised to simulate FP4 (group 128);
thinking enabled; AdamW, lr 2e-6, constant schedule, weight decay 0.01, gradient clip 1.0; 16 prompts × 8
samples per policy update; rollout weights synchronised every 32 updates; evaluation every 160 updates
(= 5 synchronisation cycles); max staleness 16 cycles, 6 warm-up cycles; temperature 1.0; max response
length 4096; perplexity corpus 80 documents per domain, 512 tokens each; `data.seed=42`.

## Groups

### `countdown_35b` — Countdown with 5 operands

3200 policy updates (100 cycles). Data generated on the node: 60000 problems with seed 0, numbers ≤ 100,
target ≤ 1000; the first 256 are the evaluation set and the remaining 59744 the training set. Evaluation: 8
samples per problem.

| Run | `ALGO` | Method-specific settings | Resumable |
|---|---|---|---|
| `grpo` | `grpo` | — | no |
| `grpo-norecomp` | `grpo-no-recompute` | — | yes |
| `gspo` | `gspo` | — | no |
| `sc` | `sc` | — | no |
| `tis-sc` | `tis-sc` | `TIS_THRESHOLD=2.0` | no |
| `bpo` | `bpo-paper` | — | no |
| `npo` | `npo` | `NPO_BETA=0.99`, `NPO_ALPHA=0.90` | no |

### `aime_35b` — DAPO-Math-17k training, AIME 2024/2025/2026 evaluation

1600 policy updates (50 cycles). Training set 17175 problems, evaluation 30 problems per AIME year (packaged
files, see `experiments/aime_35b/data/manifest.json`). Max prompt length 2048. All runs resumable
(`AML_AUTO_RESUME=1`, checkpoint every 5 cycles).

| Run | `ALGO` | Method-specific settings |
|---|---|---|
| `grpo` | `grpo` | — |
| `grpo-norecomp` | `grpo-no-recompute` | — |
| `gspo` | `gspo` | — |
| `gspo-norecomp` | `gspo` | `EXTRA_OVERRIDES`: `algorithm.rollout_correction.bypass_mode=true actor_rollout_ref.rollout.calculate_log_probs=true actor_rollout_ref.rollout.logprobs_mode=processed_logprobs` |
| `sc` | `sc` | — |
| `tis-sc` | `tis-sc` | — |
| `bpo` | `bpo-paper` | — |
| `npo` | `npo` | β 0.99, α 0.90; `EXTRA_OVERRIDES`: `actor_rollout_ref.actor.ppo_max_token_len_per_gpu=5120 actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192` (memory headroom for the anchor model) |

### `agentic_35b` — ALFWorld + Sokoban + WebShop

3200 policy updates (100 cycles). 60000 training tasks interleaved over the three environments; 64
evaluation tasks per environment, 8 samples each; max steps ALFWorld 15, Sokoban 15, WebShop 10; 512 tokens
per turn; max prompt length 1024.

| Run | `ALGO` | Method-specific settings | Resumable |
|---|---|---|---|
| `grpo` | `grpo` | — | no |
| `gspo` | `gspo` | — | no |
| `sc` | `sc` | — | yes |
| `tis-sc` | `tis-sc` | — | yes |
| `bpo` | `bpo-paper` | — | no |
| `npo` | `npo` | β 0.99, α 0.90; `EXTRA_OVERRIDES`: `actor_rollout_ref.actor.ppo_max_token_len_per_gpu=5120 actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=8192` | no |

### `ablation_2b` — anchor ablation on Countdown

Model `Qwen/Qwen3.5-2B@15852e8c16360a2fea060d615a32b45270f8a8fc`; 1 node × 8 A100-80G (4 trainer GPUs, 4
rollout GPUs); lr 5e-6; 1600 policy updates (50 cycles); max response length 2048; 128 evaluation problems
(59872 training problems); perplexity corpus 40 documents per domain. All five runs share
`EXTRA_OVERRIDES`: `actor_rollout_ref.ref.fsdp_config.model_dtype=fp32` and all seeds set to 42. Resumable.

| Run | β (`NPO_BETA`) | α (`NPO_ALPHA`) |
|---|---|---|
| `npo-b0.99-a0.90` | 0.99 | 0.90 |
| `npo-b0.96-a0.90` | 0.96 | 0.90 |
| `npo-b0.999-a0.90` | 0.999 | 0.90 |
| `npo-b0.99-a0.50` | 0.99 | 0.50 |
| `npo-b0.99-a0.99` | 0.99 | 0.99 |

### `agentic_2b` — ALFWorld + Sokoban + WebShop with the 2B model (appendix)

Model Qwen3.5-2B; 2 nodes × 8 A100-80G (1 trainer node, 1 rollout node); thinking disabled; lr 2e-6; 640
policy updates (40 cycles of 16 updates); evaluation every 32 updates; max response length 16384; evaluation
tasks ALFWorld 128, Sokoban 128, WebShop 256, 2 samples each (`VAL_N=2`); max steps ALFWorld 50, Sokoban 15,
WebShop 15. No run is resumable.

| Run | `ALGO` | Method-specific settings |
|---|---|---|
| `grpo`, `gspo`, `sc`, `tis-sc`, `bpo` | `grpo`, `gspo`, `sc`, `tis-sc`, `bpo-paper` | — |
| `npo` | `npo` | β 0.99, α 0.90 |

These six jobs get one extra environment variable when the job is built,
`ROLLOUT_MAX_NUM_BATCHED_TOKENS=32768` (`unified_env` in `run.json`); the launcher's default is 16384.

## Attempts, retries and resumed runs

Jobs ran on preemptible capacity. Two mechanisms existed:

- **Not resumable** (`SAVE_FREQ=-1`): a preempted job was restarted by the platform from step 0 as a new
  training run. `logs/` then has the first attempt at the top level and the completed attempt under
  `retry_001/`, and `metrics/` has two training-run directories. The paper numbers come from the completed
  attempt.
- **Resumable** (`AML_AUTO_RESUME=1`, `SAVE_FREQ=5`): a checkpoint is committed every 5 cycles; a restarted
  job continues from the last committed checkpoint under the same training-run name
  (`<algo>-<task>-aml-<id>`). Steps after the last committed checkpoint are trained again by the next
  attempt. `tools/lineage.py` reconstructs which attempt produced each step of the final model, and
  `tools/verify_tables.py` reads only those steps. The platform did not keep the stdout of every attempt;
  the per-attempt `metrics.jsonl` files are complete.

## Reading the results

`python3 tools/verify_tables.py` recomputes the result tables. A table row is the evaluation with the highest
task score of a run; the "Base Model" row is the mean of the step-0 evaluations of the runs in the table;
ΔPPL is `exp(NLL at that step) − exp(NLL at step 0)` of the same run.

## Container images and environment

The jobs ran in internal container images that are not distributed. The node scripts need an image with
CUDA 13 drivers and `curl`, and they check what the paper runs had: A100-80G GPUs in the requested number
(`batch-node.sh`) and host names `node-<i>` (`cluster.py`); adapt these checks for other hardware. The Python environment is created on the node by `install.sh` with `uv pip install` from the
package list in that script, followed by `pip install --no-deps -e .`. The exact package set of every
attempt can be read from the install output at the beginning of its log.
