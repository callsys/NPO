# Nesterov Policy Optimization (NPO)

End-to-end asynchronous off-policy RL recipes for **Nesterov Policy Optimization (NPO)** and its baselines (`grpo`, `sc`, `sc_tis`, `grpo_sc_kl`) on `Qwen/Qwen3.6-35B-A3B` with DAPO-Math / AIME 2024–2026.

See the full documentation in [docs/algo/npo.md](../../docs/algo/npo.md).

## Quick Start

1. Pre-fetch the general-text perplexity corpus into your shared Hugging Face cache (`HF_HOME`):

```bash
python3 examples/npo_trainer/general_corpus.py
```

2. Launch training (`METHOD`: `npo` | `grpo` | `sc` | `sc_tis` | `grpo_sc_kl`):

```bash
METHOD=npo bash examples/npo_trainer/run_qwen3_6_35b_a3b_npo.sh
```

Set `ROLLOUT_QUANT_SIMULATE=null` to run with full-precision rollouts instead of simulated FP4 weights.
