#!/usr/bin/env bash
# Build a self-contained AMLT work directory for one algorithm.
#
#   bash amlt/rl/train/prepare.sh <algo> [output-dir]
#   SMOKE=1 bash amlt/rl/train/prepare.sh <algo> [output-dir]   # 2 nodes, 32 prompts, one update
#   TASK=countdown bash amlt/rl/train/prepare.sh <algo> [output-dir]
#       Qwen3-0.6B on Countdown, 2 nodes, 64 prompts x 8, one update per step (STEPS, default 300)
#   TASK=countdown MISMATCH=noise bash amlt/rl/train/prepare.sh <algo>   # noisy sampler weights (NOISE_SCALE)
#   TASK=countdown MISMATCH=stale bash amlt/rl/train/prepare.sh <algo>   # sampler refreshed every SYNC_EVERY steps
#   TASK=countdown MISMATCH=noise-stale bash amlt/rl/train/prepare.sh <algo> # both noisy and stale sampler
#   UPDATES=4 splits each Countdown batch into 4 optimizer updates (default 1, as in the paper).
#
# The directory holds job.yaml, code/ and a source snapshot of a COMMITTED revision
# (REV, default HEAD), so the submitted code is reproducible from Git.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"

algo=${1:-}
case "$algo" in
    grpo|sc|tis-sc|bpo-sampler|bpo-trainer|bpo-v2|bpo-v2-alpha|rb-bpo-v2|rb-bpo-v2-alpha|rb-bpo-v2-fisher|rb-bpo-v2-rkl|rb-bpo-v2-fkl|rb-bpo-v2-js|rb-bpo-v2-chi2|he-bpo-v2|soft-he-rb-bpo-v2|ada-rb-bpo-v2|pi0-fisher-rb-bpo-v2|combo-rb-bpo-v2|ema-bpo-v2|bpo-v3|bpo-v3-snr|bpo-v3-spectral|bpo-v3-decoupled|bpo-v3-ada|probl2-bpo|pmd-mean|rebel|tb-vargrad|klpo|dro-ref|kl-cov|sapo) ;;
    *) echo "usage: prepare.sh <algo> [output-dir]" >&2; exit 2 ;;
esac
rev=$(git -C "$repo" rev-parse --verify "${REV:-HEAD}^{commit}")
smoke=${SMOKE:-0}
task=${TASK:-dapo}
mismatch=${MISMATCH:-none}
sync_every=1 noise_scale=0 test_freq=${TEST_FREQ:-25} updates=${UPDATES:-1}
[[ "$updates" =~ ^[1248]$ ]] || { echo "UPDATES (optimizer updates per step) must be 1, 2, 4 or 8" >&2; exit 2; }
# Stress presets after the Score Centering paper. Measured on 2 x 8 A100 with one update per step:
# 9-13 s per step, so noise (the paper's 300 steps) takes about 1 hour and stale (10 refresh periods)
# about 2.5-3 hours. With UPDATES > 1 the stale period is 64 / UPDATES steps, i.e. the paper's 64
# optimizer updates between refreshes.
case "$mismatch" in
    none) steps=${STEPS:-300} ;;
    noise) steps=${STEPS:-300} noise_scale=${NOISE_SCALE:-0.05} ;;
    stale) sync_every=${SYNC_EVERY:-$((updates == 1 ? 65 : 64 / updates))} ;;
    noise-stale)
        noise_scale=${NOISE_SCALE:-0.05}
        sync_every=${SYNC_EVERY:-$((updates == 1 ? 65 : 64 / updates))}
        ;;
    *) echo "MISMATCH must be none, noise, stale or noise-stale" >&2; exit 2 ;;
esac
if [[ ("$mismatch" == stale || "$mismatch" == noise-stale) && "$sync_every" =~ ^[1-9][0-9]*$ ]]; then
    steps=${STEPS:-$(((updates == 1 ? 10 : 30) * sync_every))}
    # Checkpoints on refresh boundaries: a resumed run refreshes the sampler exactly where the original would.
    save_freq=${SAVE_FREQ:-$(((updates == 1 ? 2 : 3) * sync_every))}
fi
steps=${steps:-${STEPS:-0}}
# Ten checkpoints by default: each one gets a multi-domain NLL evaluation after training.
save_freq=${save_freq:-${SAVE_FREQ:-$((steps >= 10 ? steps / 10 : steps))}}
suffix=""
if [[ "$smoke" == 1 ]]; then suffix="-smoke"; fi
case "$task" in
    dapo) [[ "$mismatch" == none && "$updates" == 1 ]] || { echo "MISMATCH and UPDATES are for TASK=countdown" >&2; exit 2; } ;;
    countdown)
        [[ "$smoke" != 1 && "$steps" =~ ^[1-9][0-9]*$ ]] || { echo "TASK=countdown takes STEPS=<n>, not SMOKE" >&2; exit 2; }
        [[ "$save_freq" =~ ^[1-9][0-9]*$ && "$test_freq" =~ ^[1-9][0-9]*$ && "$sync_every" =~ ^[1-9][0-9]*$ && "$noise_scale" =~ ^[0-9]*\.?[0-9]+$ ]] ||
            { echo "SAVE_FREQ, TEST_FREQ and SYNC_EVERY are positive integers, NOISE_SCALE a non-negative decimal" >&2; exit 2; }
        suffix="-countdown"
        if [[ "$updates" != 1 ]]; then suffix+="-u$updates"; fi
        if [[ "$mismatch" == noise ]]; then suffix+="-noise$noise_scale"; fi
        if [[ "$mismatch" == stale ]]; then suffix+="-stale$sync_every"; fi
        if [[ "$mismatch" == noise-stale ]]; then suffix+="-noise${noise_scale}-stale${sync_every}"; fi
        ;;
    *) echo "TASK must be dapo or countdown" >&2; exit 2 ;;
esac
out=${2:-"$PWD/amlt-rl-$algo-${rev:0:8}$suffix"}
[[ "$out" == /* ]] || out="$PWD/$out"   # git archive below runs inside the repository
[[ ! -e "$out" ]] || { echo "Output exists; choose a new directory: $out" >&2; exit 2; }

# Everything shipped to the nodes: the training package, the Azure launcher and this job's files.
sources=(
    LICENSE Notice.txt README.md pyproject.toml setup.py verl integrations/__init__.py
    integrations/azure/__init__.py integrations/azure/artifacts.py integrations/azure/checkpoint.py
    integrations/azure/launch.py integrations/azure/settings.py integrations/azure/storage.py
    integrations/azure/profile.yaml
    integrations/azure/recipes/qwen3_4b_dapo/prepare_data.py
    integrations/azure/recipes/qwen3_4b_dapo/train.sh
    integrations/azure/recipes/qwen3_4b_dapo/train_algo.sh
    integrations/azure/recipes/qwen3_06b_countdown/countdown.py
    integrations/azure/recipes/qwen3_06b_countdown/ood_kl.py
    integrations/azure/recipes/qwen3_06b_countdown/ood_nll.py
    integrations/azure/recipes/qwen3_06b_countdown/online_nll.py
    integrations/azure/recipes/qwen3_06b_countdown/train_algo.sh
    integrations/azure/recipes/qwen3_06b_countdown_async/train_async.sh
    integrations/azure/recipes/qwen3_06b_countdown_async/README.md
)
# The snapshot comes from REV, while job.yaml and code/ are copied from the working tree.
# Refuse a mismatch so that the submitted job is described by one commit.
if [[ -n "$(git -C "$repo" status --porcelain -- "${sources[@]}" amlt/rl)" ]] ||
    ! git -C "$repo" diff --quiet "$rev" -- "${sources[@]}" amlt/rl; then
    echo "Commit the training sources and amlt/rl/train first; they differ from $rev" >&2
    exit 2
fi

mkdir -p "$out"
cp -R "$here/code" "$out/code"
sed "s/__ALGO__/$algo/" "$here/job.yaml" > "$out/job.yaml"
if [[ "$smoke" == 1 ]]; then
    # Same code path as the full job (multi-node Ray, one complete rollout/update/checkpoint step)
    # on 2 x 8 GPUs with 32 prompts x 16 responses = one 512-response optimizer update.
    sed -i.bak \
        -e 's/NNODES: "4"/NNODES: "2"/' \
        -e 's/sku: 4x80G8-A100-IB-NvLink/sku: 2x80G8-A100-IB-NvLink/' \
        -e 's/name: rl-dapo-4node/name: rl-dapo-smoke/' \
        -e 's/EXTRA_OVERRIDES: ""/EXTRA_OVERRIDES: "data.train_batch_size=32 data.gen_batch_size=32"/' \
        "$out/job.yaml"
    rm "$out/job.yaml.bak"
    grep -q 'NNODES: "2"' "$out/job.yaml" && grep -q 'sku: 2x80G8' "$out/job.yaml" &&
        grep -q 'data.train_batch_size=32' "$out/job.yaml" || { echo "job.yaml template changed; smoke edit failed" >&2; exit 1; }
fi
if [[ "$task" == countdown ]]; then
    # The paper's small setting on 2 x 8 GPUs. Held-out accuracy every TEST_FREQ steps.
    sed -i.bak \
        -e 's/TASK: "dapo"/TASK: "countdown"/' \
        -e 's/NNODES: "4"/NNODES: "2"/' \
        -e 's/sku: 4x80G8-A100-IB-NvLink/sku: 2x80G8-A100-IB-NvLink/' \
        -e 's/name: rl-dapo-4node/name: rl-countdown/' \
        -e "s/TOTAL_STEPS: \"1\"/TOTAL_STEPS: \"$steps\"/" \
        -e "s/SAVE_FREQ: \"1\"/SAVE_FREQ: \"$save_freq\"/" \
        -e "s/TEST_FREQ: \"-1\"/TEST_FREQ: \"$test_freq\"/" \
        -e "s/UPDATES_PER_STEP: \"1\"/UPDATES_PER_STEP: \"$updates\"/" \
        -e "s/SAMPLER_SYNC_EVERY: \"1\"/SAMPLER_SYNC_EVERY: \"$sync_every\"/" \
        -e "s/SAMPLER_NOISE_SCALE: \"0\"/SAMPLER_NOISE_SCALE: \"$noise_scale\"/" \
        -e 's|MODEL_BLOB_DIR: .*|MODEL_BLOB_DIR: Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca|' \
        -e 's|DATA_BLOB_DIR: .*|DATA_BLOB_DIR: "generated:seed=0"|' \
        -e 's/^description: .*/description: Qwen3-0.6B Countdown RL (ALGO selects the algorithm), 2 x 8 A100 80GB/' \
        "$out/job.yaml"
    rm "$out/job.yaml.bak"
    # The OOD KL scorer runs on node-0 after training and reads the exported weights of every
    # checkpoint from local disk, so none of them may be pruned (about 4 GB per checkpoint).
    sed -i.bak 's/^keep_local_checkpoints: .*/keep_local_checkpoints: 1000/' "$out/code/profile.yaml"
    rm "$out/code/profile.yaml.bak"
    grep -q '^keep_local_checkpoints: 1000$' "$out/code/profile.yaml" || { echo "profile.yaml changed; countdown edit failed" >&2; exit 1; }
    grep -q 'TASK: "countdown"' "$out/job.yaml" && grep -q 'sku: 2x80G8' "$out/job.yaml" &&
        grep -q "TOTAL_STEPS: \"$steps\"" "$out/job.yaml" && grep -q "SAVE_FREQ: \"$save_freq\"" "$out/job.yaml" && grep -q 'MODEL_BLOB_DIR: Qwen/Qwen3-0.6B@' "$out/job.yaml" &&
        grep -q "SAMPLER_SYNC_EVERY: \"$sync_every\"" "$out/job.yaml" && grep -q "UPDATES_PER_STEP: \"$updates\"" "$out/job.yaml" &&
        grep -q "SAMPLER_NOISE_SCALE: \"$noise_scale\"" "$out/job.yaml" && grep -q "TEST_FREQ: \"$test_freq\"" "$out/job.yaml" &&
        grep -q 'name: rl-countdown' "$out/job.yaml" || { echo "job.yaml template changed; countdown edit failed" >&2; exit 1; }
fi
bash "$here/../check_image.sh" "$out/job.yaml"
git -C "$repo" -c core.autocrlf=false -c core.eol=lf archive --format=tar.gz -o "$out/code/verl-src.tar.gz" "$rev" -- "${sources[@]}"
printf '%s\n' "$rev" > "$out/code/SOURCE_REVISION"
echo "Prepared $out (algo=$algo, task=$task, mismatch=$mismatch, source=$rev)"
