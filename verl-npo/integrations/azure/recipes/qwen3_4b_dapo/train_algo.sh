#!/usr/bin/env bash
# One entry for the methods compared in the paper.
#
#   bash train_algo.sh <algo> [--dry-run] [hydra overrides...]
#
#   npo                NPO: mirror-descent objective with a Nesterov anchor
#   grpo               PPO clipping; old log-probabilities recomputed by the trainer
#   grpo-no-recompute  as grpo, old log-probabilities taken from the rollout sampler
#   gspo               sequence-level importance ratio with tight clipping
#   sc                 REINFORCE with score centering
#   tis-sc             score centering with truncated token importance weights
#   bpo-paper          Bellman Policy Optimization
#
# Every method shares the model, data, batch, optimizer, GRPO advantage WITHOUT
# std normalization, token-mean reduction and hardware settings, so the override
# list below is the complete difference between two runs.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage="usage: train_algo.sh <npo|grpo|grpo-no-recompute|gspo|sc|tis-sc|bpo-paper> [--dry-run] [overrides...]"
algo=${1:-}
[[ -n "$algo" ]] || { echo "$usage" >&2; exit 2; }
shift
dry_run=()
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=(--dry-run)
    shift
fi

export NNODES=${NNODES:-4}
export NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
export EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3-4b-instruct2507-dapo-en-${NNODES}node-${algo}-$(date -u +%Y%m%d-%H%M%SZ)}

common=(
    algorithm.adv_estimator=grpo
    algorithm.norm_adv_by_std_in_grpo=false
    actor_rollout_ref.actor.loss_agg_mode=token-mean
    actor_rollout_ref.actor.loss_scale_factor=null
    actor_rollout_ref.rollout.disable_log_stats=false
    # Stress-test sampling conditions apply to every algorithm, including vanilla GRPO.
    # The sync interval counts rollout/training steps, each of which can contain multiple updates.
    "actor_rollout_ref.rollout.sampler_sync_every=${SAMPLER_SYNC_EVERY:-1}"
    "actor_rollout_ref.rollout.sampler_weight_noise_scale=${SAMPLER_NOISE_SCALE:-0}"
    "actor_rollout_ref.rollout.sampler_weight_noise_seed=${SAMPLER_NOISE_SEED:-0}"
    "actor_rollout_ref.rollout.sampler_weight_fp8=${SAMPLER_WEIGHT_FP8:-false}"
    "actor_rollout_ref.rollout.sampler_weight_quant=${SAMPLER_WEIGHT_QUANT:-none}"
    "actor_rollout_ref.rollout.sampler_weight_quant_group_size=${SAMPLER_WEIGHT_QUANT_GROUP_SIZE:-128}"
)

# Both mirrors are required: the v1 trainer selects the sampler-logprob path from
# algorithm.rollout_correction, the actor selects its loss from policy_loss.
correction() { # loss_type rollout_is score_centering
    local key
    for key in algorithm.rollout_correction +actor_rollout_ref.actor.policy_loss.rollout_correction; do
        printf '%s\n' \
            "$key.bypass_mode=true" \
            "$key.loss_type=$1" \
            "$key.rollout_is=$2" \
            "$key.rollout_is_threshold=${TIS_THRESHOLD:-2.0}" \
            "$key.rollout_is_batch_normalize=false" \
            "$key.rollout_rs=null" \
            "$key.rollout_rs_threshold=null" \
            "$key.score_centering=$3"
    done
}

# Full logits are needed by the SC and BPO hooks; record the actual sampler head.
logits_hook=(
    actor_rollout_ref.actor.use_fused_kernels=false
    actor_rollout_ref.rollout.calculate_log_probs=true
    actor_rollout_ref.rollout.logprobs_mode=processed_logprobs
    "actor_rollout_ref.rollout.topk_log_probs=${SAMPLER_TOPK:-128}"
)

score_centering() { # rollout_is
    printf '%s\n' "${logits_hook[@]}" actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode
    correction reinforce "$1" true
}

npo() { # anchor scope alpha
    printf '%s\n' "${logits_hook[@]}" \
        actor_rollout_ref.actor.policy_loss.loss_mode=npo \
        "actor_rollout_ref.actor.policy_loss.npo_kl_chunk_size=${NPO_KL_CHUNK_SIZE:-256}" \
        "actor_rollout_ref.actor.policy_loss.npo_anchor=$1" \
        "actor_rollout_ref.actor.policy_loss.npo_scope=$2" \
        "actor_rollout_ref.actor.policy_loss.npo_anchor_mix=$3"
    correction npo null false
}

case "$algo" in
    grpo) specific="" ;;
    grpo-no-recompute)
        # Same clipped GRPO loss and advantages; only the old-policy source changes.
        specific=$(printf '%s\n' algorithm.rollout_correction.bypass_mode=true \
            actor_rollout_ref.rollout.calculate_log_probs=true \
            actor_rollout_ref.rollout.logprobs_mode=processed_logprobs)
        ;;
    gspo)
        # Vanilla GSPO (arXiv:2507.18071): sequence-level geometric-mean importance ratio with tight clipping.
        # Matches verl's official GSPO recipe and our GRPO baseline: trainer recomputes old_log_prob from the
        # cycle-start anchor pi_0 (no bypass_mode), so s_i(theta) = (pi_theta / pi_0)^(1/|y|).
        specific=$(printf '%s\n' \
            actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
            "actor_rollout_ref.actor.clip_ratio_low=${GSPO_CLIP_LOW:-3e-4}" \
            "actor_rollout_ref.actor.clip_ratio_high=${GSPO_CLIP_HIGH:-4e-4}" \
            actor_rollout_ref.actor.clip_ratio_c=10.0)
        ;;
    bpo-paper)
        # Practical Bellman Policy Optimization (arXiv:2609.15987v1, Section 3.2, Eqs. 14-15):
        # linearized + binary-KL + smoothed complementary-probability weight omega = (1+eps-mu)/(1+eps-pi),
        # uncapped sign mask M, weight cap C, and paper Step 2 group std normalization of advantages.
        specific=$(printf '%s\n' \
            algorithm.norm_adv_by_std_in_grpo=true \
            actor_rollout_ref.rollout.calculate_log_probs=true \
            actor_rollout_ref.rollout.logprobs_mode=processed_logprobs \
            actor_rollout_ref.actor.policy_loss.loss_mode=bpo \
            "actor_rollout_ref.actor.policy_loss.bpo_epsilon=${BPO_EPSILON:-0.1}" \
            "actor_rollout_ref.actor.policy_loss.bpo_weight_cap=${BPO_WEIGHT_CAP:-3.0}" \
            "actor_rollout_ref.actor.clip_ratio_low=${BPO_CLIP_LOW:-0.2}" \
            "actor_rollout_ref.actor.clip_ratio_high=${BPO_CLIP_HIGH:-0.2}")
        specific+=$'\n'$(correction bpo null false)
        ;;
    sc) specific=$(score_centering null) ;;
    tis-sc) specific=$(score_centering token) ;;
    npo)
        specific=$(npo trainer token_rb "${NPO_ANCHOR_MIX:-0.0}")
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA:-0.99}"
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_alpha=${NPO_ALPHA:-0.90}"
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    *) echo "unknown algorithm: $algo" >&2; echo "$usage" >&2; exit 2 ;;
esac
overrides=("${common[@]}")
while IFS= read -r line; do
    [[ -n "$line" ]] && overrides+=("$line")
done <<<"$specific"

exec bash "$recipe_dir/train.sh" ${dry_run[@]+"${dry_run[@]}"} "${overrides[@]}" "$@"
