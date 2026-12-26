<div align=center>

# Nesterov Policy Optimization

</div>

This is the official implementation of the paper ***Nesterov Policy Optimization*** (NPO). The repository
contains the training code, the evaluation code, the settings of every experiment in the paper, and the raw
training and evaluation logs of those experiments.

<div align=center>
<img src="assets/npo_teaser.png" width="100%">
</div>

**Left:** unanchored RL drifts into high-perplexity regions and misses the high-reward optimum, while a frozen
anchor limits task progress. NPO tethers updates to a moving Nesterov anchor. **Right:** training trajectories
on Countdown (smoothed for display): NPO climbs to high Pass@1 while staying close to the base model's
perplexity; every baseline peaks early and then degrades.

## 1. Contents

- [2. Introduction](#2-introduction)
- [3. Repository layout](#3-repository-layout)
- [4. Code usage](#4-code-usage)
- [5. Experiments and logs](#5-experiments-and-logs)
- [6. Acknowledgment](#6-acknowledgment)
- [7. Citation](#7-citation)

## 2. Introduction

Reinforcement learning with verifiable rewards improves the reasoning ability of large language models, but
realistic off-policy training (asynchronous rollouts, policy staleness, and a mismatch between the training
and the inference model) exposes a sharp trade-off between advancing *task-specific capability* and
preserving *general capability*, measured by perplexity on general text. In this regime, widely used
algorithms such as GRPO and Score Centering variants become unstable: task accuracy collapses while
general-text perplexity drifts.

NPO is an off-policy RL algorithm derived from Policy Mirror Descent with a Nesterov-updated anchor policy.
The anchor combines a slow average of the learner's parameters, which damps short-term drift, with a
lookahead term, which keeps it close to the current policy:

```
m ← β·m + (1 − β)·θ        slow average of the learner θ
φ ← α·θ + (1 − α)·m        anchor policy
```

The learner is regularized toward `φ` with a ratio-free mirror-descent objective, so no importance ratio
against stale rollouts is needed. NPO has two hyperparameters, `β = 0.99` and `α = 0.90` in all main
experiments.

Main results with Qwen3.6-35B-A3B under asynchronous training with FP4-quantized rollouts (best evaluation
of each run; ΔPPL is the change of general-text perplexity relative to the base model):

| Method | Countdown Pass@1 | ΔPPL | AIME 24–26 mean Pass@1 | ΔPPL | Agentic RL mean success | ΔPPL |
|---|---|---|---|---|---|---|
| Base model | 2.76 | 0.00 | 1.81 | 0.00 | 14.90 | 0.00 |
| GSPO | 68.16 | −0.02 | 37.78 | −0.04 | 38.28 | −0.02 |
| TIS-SC | 52.29 | +0.12 | 48.33 | +0.65 | 48.76 | +0.10 |
| BPO | 35.45 | +0.31 | 17.50 | +0.45 | 63.15 | +0.68 |
| **NPO** | **83.98** | −0.04 | **51.67** | −0.05 | **85.81** | +0.04 |

All rows, including GRPO, SC and the ablations, can be recomputed from the logs in this repository
(section 5).

## 3. Repository layout

| Path | Content |
|---|---|
| [`verl-npo/`](verl-npo) | The training library: [verl](https://github.com/verl-project/verl) plus NPO, BPO and what the experiments need. GRPO, GSPO, SC and TIS-SC are verl's. |
| [`experiments/`](experiments) | One directory per paper run (32 runs in 5 groups): settings, run script, logs of every attempt the platform kept, metric files of every attempt. |
| [`tools/`](tools) | Print the training command of a run, recompute the paper tables from the logs. |
| [`docs/`](docs) | [`NPO.md`](docs/NPO.md): where the method lives in the code and how it is configured. [`EXPERIMENTS.md`](docs/EXPERIMENTS.md): settings of every experiment and the layout of the logs. |

## 4. Code usage

### 4.1 Where NPO is

`verl-npo/` is [verl](https://github.com/verl-project/verl) at commit `b17218ba` plus the changes needed
for the paper. Every file of that commit is present; 27 files are added and 30 files of verl are modified
(about 1,300 lines added and 220 replaced). The additions are:

| Part | File |
|---|---|
| NPO loss | `verl-npo/verl/trainer/ppo/core_algos.py`, `compute_policy_loss_npo` |
| Variance regularizer over the behavior distribution (top-128 tokens plus one tail bucket), and the Nesterov anchor update | `verl-npo/verl/trainer/ppo/npo.py` (`npo_topk_tail_kl`, `update_anchor`) |
| BPO loss (GRPO, GSPO and score centering are verl's own) | `verl-npo/verl/trainer/ppo/core_algos.py`, `compute_policy_loss_bpo` |
| FP4 quantisation of the rollout weights | `verl-npo/verl/workers/rollout/sampler_quantization.py` |
| General-text perplexity evaluation | `verl-npo/verl/utils/general_nll.py` |
| Training command of every method and task (`npo`, `grpo`, `grpo-no-recompute`, `gspo`, `sc`, `tis-sc`, `bpo-paper`), data preparation, and the tasks (Countdown; ALFWorld, Sokoban and WebShop) | `verl-npo/examples/npo_trainer/` |

The configuration names follow the paper: the loss is `npo`, `β` is `npo_beta` and `α` is `npo_alpha`.
[`docs/NPO.md`](docs/NPO.md) has the full mapping and lists the changes to verl's own files.

### 4.2 Installation

Python 3.12 and CUDA GPUs are required. The environment used for the experiments is created by
[`verl-npo/examples/npo_trainer/install.sh`](verl-npo/examples/npo_trainer/install.sh) (torch 2.11.0,
vllm 0.24.0, transformers 5.10.4, ray 2.60.0, flash-attn 2.8.3, and the ALFWorld and WebShop packages of
the agentic task). Run it on every node, in a clone at the same path:

```bash
cd verl-npo
bash examples/npo_trainer/install.sh     # creates .venv with uv and installs verl in editable mode
source .venv/bin/activate
cd ..                                    # the commands of the next sections are run from the repository root
```

### 4.3 Using NPO in a verl configuration

The method-specific overrides of NPO, i.e. what `train.sh npo` adds to the configuration shared by all
methods, are:

```
actor_rollout_ref.actor.policy_loss.loss_mode=npo
actor_rollout_ref.actor.policy_loss.npo_beta=0.99        # β
actor_rollout_ref.actor.policy_loss.npo_alpha=0.90       # α
actor_rollout_ref.actor.use_fused_kernels=false
actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
actor_rollout_ref.rollout.topk_log_probs=128
algorithm.rollout_correction.bypass_mode=true
algorithm.rollout_correction.loss_type=npo
algorithm.rollout_correction.score_centering=false
+actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=true
+actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=npo
+actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=false
```

This list is not a complete configuration. NPO also needs verl's v1 trainer with the FSDP engine, a
reference worker for the anchor, a rollout engine that records the top-K log-probabilities, group-centred
advantages and `token-mean` aggregation; `verl-npo/examples/npo_trainer/train.sh` sets all of this up. To see
the complete training command of any paper run, including model, data, batch sizes and the
asynchronous-rollout settings, without starting anything (from the repository root):

```bash
python3 tools/show_config.py experiments/countdown_35b/npo
```

### 4.4 Reproducing a paper run

Every run directory has the settings of the run (`settings.env`) and a `run.sh`. A run needs a Ray cluster:
the 35B runs used 4 nodes × 8 A100-80G (2 trainer nodes, 2 rollout nodes), the 2B runs 1–2 nodes; the
numbers are in the `hardware layout` block of `settings.env`. No particular cloud or scheduler is assumed.
The commands below are run from the repository root.

The model, the task data, the Hugging Face cache and the output directory must be on a file system that
all nodes share, at the same path: Ray may place the trainer process on any node.

```bash
export MODEL_PATH=/shared/model DATA_DIR=/shared/countdown OUTPUT_DIR=/shared/out/countdown-npo
export HF_HOME=/shared/hf

# every node, in the environment of section 4.2
ray start --head --port=6379 --num-gpus=8          # node 0
ray start --address=NODE0:6379 --num-gpus=8        # the other nodes; NODE0 is the address of node 0

# once: model snapshot, task data, general-text corpus
bash verl-npo/examples/npo_trainer/prepare.sh experiments/countdown_35b/npo/settings.env

# on node 0
bash experiments/countdown_35b/npo/run.sh          # add --dry-run to print the configuration only
```

`run.sh` writes `$OUTPUT_DIR/metrics.jsonl` (one record per cycle: training statistics, validation score and
`val/ood_nll_raw`). It takes every setting of the experiment from `settings.env`, whatever the shell has
exported before; the paths above and Hydra overrides given as arguments of `run.sh` are the user's.
The paths and `EXPERIMENT_NAME` may contain spaces, but no backslash, dollar sign or line break.
The AIME runs additionally need `AIME_DATA_DIR=$PWD/experiments/aime_35b/data` for `prepare.sh`; the
agentic runs need `ALFWORLD_DATA` and `WEBSHOP_DATA_DIR` (shared directories) for `prepare.sh` and `run.sh`.

Each method has its own settings file in every group; to run a method, start from that method's directory
rather than editing `ALGO` in another method's file, because some runs carry method-specific
`EXTRA_OVERRIDES`. The NPO hyperparameters are `NPO_BETA` (β) and `NPO_ALPHA` (α).

**Differences to the archived runs.** The paper's runs were launched on a managed cluster by a job wrapper
that is not part of this repository. The loss, the anchor, the sampling and the evaluation are the code the
runs executed; these parts of the execution differ:

- No checkpoints and no resume. Sixteen archived runs saved a checkpoint every 5 cycles, and five of them
  were continued from a checkpoint after a preemption (`python3 tools/lineage.py`). `settings.env` has
  `SAVE_EVERY_UPDATES=0`; a positive value saves verl's own checkpoints, which `run.sh` does not resume.
- No upload of logs, rollout dumps and validation dumps; only `metrics.jsonl` is written.
- A new run does not write a few diagnostics that the archived logs contain (`docs/EXPERIMENTS.md`).

Since training is asynchronous, the samples that enter an update depend on timing; a rerun reproduces the
method and its settings, not the archived trajectories sample by sample. This has not been run end to end
on GPUs since the wrapper was removed.

### 4.5 Recomputing the paper tables from the logs

```bash
python3 tools/verify_tables.py     # recomputes every row of the five result tables from experiments/*/{logs,metrics}
python3 tools/lineage.py           # for runs resumed after preemption: which attempt produced which step
```

`verify_tables.py` needs only the Python standard library. It compares the recomputed values with the LaTeX
tables in `experiments/paper_tables/` and reports 37 of 37 rows reproduced (32 runs plus the five base-model rows).

## 5. Experiments and logs

| Group | Paper table | Model | Task | Runs |
|---|---|---|---|---|
| `countdown_35b` | Countdown | Qwen3.6-35B-A3B | Countdown, 5 operands | GRPO, GRPO†, GSPO, SC, TIS-SC, BPO, NPO |
| `aime_35b` | AIME 24–26 | Qwen3.6-35B-A3B | DAPO-Math-17k → AIME 2024/25/26 | GRPO, GRPO†, GSPO, GSPO†, SC, TIS-SC, BPO, NPO |
| `agentic_35b` | Agentic RL | Qwen3.6-35B-A3B | ALFWorld + Sokoban + WebShop | GRPO, GSPO, SC, TIS-SC, BPO, NPO |
| `ablation_2b` | Ablation | Qwen3.5-2B | Countdown, 5 operands | NPO with five (β, α) settings |
| `agentic_2b` | Agentic RL, 2B (appendix) | Qwen3.5-2B | ALFWorld + Sokoban + WebShop | GRPO, GSPO, SC, TIS-SC, BPO, NPO |

† = old log-probabilities taken from the rollout sampler instead of being recomputed by the trainer.

Each `experiments/<group>/<method>/` contains `settings.env` (the settings of the run), `run.sh`, `run.json`,
`logs/` (stdout and stderr of every node, for every attempt whose logs the platform kept) and `metrics/` (the
metric files written during training, for every attempt).

We removed private information about the experimental infrastructure (accounts, clusters, storage, IP
addresses) from the logs, renamed some variables to the names used in this repository, and
removed an unused setting from the configuration records. The training and evaluation results in the logs are
unchanged. The library was reduced to what the paper's experiments use after they had been run, so the logs
mention options and script names that no longer exist; [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) lists them.

## 6. Acknowledgment

The training library is built on [verl](https://github.com/verl-project/verl). We thank its authors and
contributors. `verl-npo/` is distributed under the Apache License 2.0 ([`verl-npo/LICENSE`](verl-npo/LICENSE));
third-party notices are in [`verl-npo/THIRD_PARTY_NOTICES.md`](verl-npo/THIRD_PARTY_NOTICES.md).

## 7. Citation

```
@article{zhao2026nesterov,
  title={Nesterov Policy Optimization},
  author={Zhao, Yuzhong and Jiang, Lingjie and Jia, Yilin and Wu, Xun and Cheng, Daixuan and Lv, Tengchao and Peng, Zhiliang and Huang, Shaohan and Dong, Li and Cui, Lei and Wei, Furu},
  year={2026}
}
```
