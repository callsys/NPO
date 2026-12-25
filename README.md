<div align=center>

# Nesterov Policy Optimization

</div>

This is the official implementation of the paper ***Nesterov Policy Optimization*** (NPO). The repository
contains the training code, the evaluation code, the job files of every experiment in the paper, and the raw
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
| [`verl-npo/`](verl-npo) | The training library, a fork of [verl](https://github.com/verl-project/verl), with NPO and all compared methods (GRPO, GSPO, SC, TIS-SC, BPO). |
| [`experiments/`](experiments) | One directory per paper run (32 runs in 5 groups): job file, launch script, logs of every attempt the platform kept, metric files of every attempt. |
| [`tools/`](tools) | Build the job of a run, print its training command, recompute the paper tables from the logs. |
| [`docs/`](docs) | [`NPO.md`](docs/NPO.md): where the method lives in the code and how it is configured. [`EXPERIMENTS.md`](docs/EXPERIMENTS.md): settings of every experiment and the layout of the logs. |

## 4. Code usage

### 4.1 Where NPO is

| Part | File |
|---|---|
| NPO loss | `verl-npo/verl/trainer/ppo/core_algos.py`, `compute_policy_loss_npo` |
| Variance regularizer over the behavior distribution (top-128 tokens plus one tail bucket) | `verl-npo/verl/trainer/ppo/npo.py` |
| Nesterov anchor update | `verl-npo/verl/workers/engine_workers.py`, `ActorRolloutRefWorker.update_actor` |
| Asynchronous trainer | `verl-npo/verl/trainer/ppo/v1/trainer_separate_async.py` |
| Compared methods: BPO loss; GRPO, GSPO and score centering are verl's | `verl-npo/verl/trainer/ppo/core_algos.py`, `compute_policy_loss_bpo`, `compute_policy_loss_vanilla`, `compute_policy_loss_gspo`; `verl-npo/verl/trainer/ppo/score_centering.py` |
| FP4 quantisation of the rollout weights | `verl-npo/verl/workers/rollout/sampler_quantization.py` |
| Training command of every method and task (`npo`, `grpo`, `grpo-no-recompute`, `gspo`, `sc`, `tis-sc`, `bpo-paper`) | `verl-npo/integrations/azure/recipes/train.sh` |
| Tasks: Countdown generator and scorer; ALFWorld, Sokoban and WebShop agent loop | `verl-npo/integrations/azure/recipes/countdown/`, `verl-npo/integrations/azure/recipes/agentic/` |
| General-text perplexity evaluation | `verl-npo/integrations/azure/recipes/general_nll/` |
| Job entry: environment, data, Ray cluster, checkpoints and resume | `verl-npo/launcher/` |

The configuration names follow the paper: the loss is `npo`, `β` is `npo_beta` and `α` is `npo_alpha`.
[`docs/NPO.md`](docs/NPO.md) has the full mapping.

### 4.2 Installation

Python 3.12 and CUDA GPUs are required. The environment used for the experiments is created by
[`verl-npo/launcher/install.sh`](verl-npo/launcher/install.sh) (torch 2.11.0,
vllm 0.24.0, transformers 5.10.4, ray 2.60.0, flash-attn 2.8.3):

```bash
cd verl-npo
bash launcher/install.sh     # creates .venv with uv and installs verl in editable mode
source .venv/bin/activate
```

### 4.3 Using NPO in a verl configuration

The method-specific overrides of NPO, i.e. what `train.sh npo` adds to the configuration shared by all
methods, are:

```
actor_rollout_ref.actor.policy_loss.loss_mode=npo
actor_rollout_ref.actor.policy_loss.npo_beta=0.99        # β
actor_rollout_ref.actor.policy_loss.npo_alpha=0.90     # α
actor_rollout_ref.actor.policy_loss.npo_ema_update_every=1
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
advantages and `token-mean` aggregation; `verl-npo/integrations/azure/recipes/train.sh` sets all of this up. To see the complete training command of any
paper run, including model, data, batch sizes and the asynchronous-rollout settings, without starting
anything:

```bash
pip install pyyaml
python3 tools/show_config.py experiments/countdown_35b/npo
```

### 4.4 Reproducing a paper run

Every run directory has a `launch.sh` that builds a self-contained job directory. It does not submit
anything.

```bash
experiments/countdown_35b/npo/launch.sh /tmp/npo-countdown
ls /tmp/npo-countdown        # job.yaml  code/{verl-src.tar.gz, batch-node.sh, cluster.py, install.sh, profile.yaml}
```

The experiments were run on Azure ML with [`amlt`](https://pypi.org/project/amlt/) on A100-80G nodes
(4 nodes × 8 GPUs for the 35B runs, 1–2 nodes for the 2B runs). Cluster, storage account, container registry
and image are replaced by placeholders (`YOUR_CLUSTER`, `yourstorageaccount`, `YOUR_REGISTRY`, ...) in
`job.yaml` and `code/profile.yaml`; fill them in and submit with `amlt run job.yaml <name>`.

On other infrastructure, the entry point on each node is `bash batch-node.sh`, which installs the
environment, downloads the model from the Hugging Face Hub, prepares the task data, starts a Ray cluster
across the nodes and runs `integrations/azure/recipes/train.sh` on the head node. [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) describes
this chain step by step so that it can be ported to another scheduler.

Each method has its own job file in every group; to run a method, start from that method's directory
rather than editing `ALGO` in another method's job file, because some job files carry method-specific
`EXTRA_OVERRIDES`. The NPO hyperparameters are the environment variables `NPO_BETA` (β) and `NPO_ALPHA` (α)
of the job file.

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

Each `experiments/<group>/<method>/` contains `job.yaml` (the settings of the run), `launch.sh`, `run.json`,
`logs/` (stdout and stderr of every node, for every attempt whose logs the platform kept) and `metrics/` (the
metric files written during training, for every attempt).

We removed private information about the experimental infrastructure (accounts, clusters, storage, IP
addresses) from the job files and logs, renamed some variables to the names used in this repository, and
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
