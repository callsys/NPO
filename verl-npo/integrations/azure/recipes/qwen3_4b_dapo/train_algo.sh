#!/usr/bin/env bash
# One entry for the main algorithm versions on Qwen3-4B / DAPO English.
#
#   bash train_algo.sh <algo> [--dry-run] [hydra overrides...]
#
#   algo          sampler anchor / feedback            docs/algo/algorithm_gradients.md
#   grpo          PPO clipping baseline                 (reference only)
#   sc            score centering, no IS                section SC
#   tis-sc        token TIS (cap TIS_THRESHOLD) + SC    section TIS + SC
#   bpo-sampler   BPO residual, sampler anchor          BPO (with mismatch)
#   bpo-trainer   BPO residual, pre-update trainer      BPO (mismatch solved)
#   bpo-v2        trainer anchor, per-token residual    BPO-v2 (mismatch solved)
#   bpo-v2-alpha  bpo-v2 + long-term reference          BPO-v2 with alpha
#
# Every algorithm shares the model, data, batch, optimizer, GRPO advantage WITHOUT
# std normalization, token-mean reduction and hardware settings, so the override
# list below is the complete difference between two runs.
set -euo pipefail
recipe_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

usage="usage: train_algo.sh <npo|grpo|gspo|sc|tis-sc|bpo-paper|bpo-sampler|bpo-trainer|bpo-v2|bpo-v2-alpha|rb-bpo-v2|rb-bpo-v2-alpha|rb-bpo-v2-fisher|rb-bpo-v2-rkl|rb-bpo-v2-fkl|rb-bpo-v2-js|rb-bpo-v2-chi2|he-bpo-v2|soft-he-rb-bpo-v2|ada-rb-bpo-v2|pi0-fisher-rb-bpo-v2|combo-rb-bpo-v2|ema-bpo-v2|probl2-bpo|pmd-mean|rebel|tb-vargrad|klpo|dro-ref|kl-cov|sapo> [--dry-run] [overrides...]"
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
    gmpo)
        # Official geo_mean recipe: sign-dependent token log-ratio clipping before sequence reduction.
        specific=$(printf '%s\n' actor_rollout_ref.actor.policy_loss.loss_mode=geo_mean \
            actor_rollout_ref.actor.clip_ratio_low=0.4 actor_rollout_ref.actor.clip_ratio_high=0.4)
        ;;
    dppo)
        # Divergence PPO (Binary-TV), using the official TV threshold and detached TIS cap.
        specific=$(printf '%s\n' actor_rollout_ref.actor.policy_loss.loss_mode=dppo_tv \
            actor_rollout_ref.actor.clip_ratio_low=0.15 actor_rollout_ref.actor.clip_ratio_high=0.15 \
            actor_rollout_ref.actor.clip_ratio_c=10000 \
            actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm \
            "actor_rollout_ref.actor.loss_scale_factor=${MAX_RESPONSE_LENGTH:-4096}")
        ;;
    dapo)
        # Filter on unshaped rewards. DAPO has no dual clip: 1e9 exceeds the implemented ratio cap exp(20).
        specific=$(printf '%s\n' algorithm.filter_groups.enable=true algorithm.filter_groups.metric=reward \
            algorithm.norm_adv_by_std_in_grpo=true actor_rollout_ref.actor.clip_ratio_low=0.2 \
            actor_rollout_ref.actor.clip_ratio_high=0.28 actor_rollout_ref.actor.clip_ratio_c=1e9 \
            "+algorithm.dapo_overlong_buffer=$(( ${MAX_RESPONSE_LENGTH:-4096} / 8 ))")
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
    bpo-sampler) specific=$(npo sampler sequence 1.0) ;;
    bpo-trainer) specific=$(npo trainer sequence 1.0) ;;
    bpo-v2) specific=$(npo trainer token 1.0) ;;
    bpo-v2-alpha)
        # The frozen long-term reference is loaded from the ORIGINAL model.path.
        specific=$(npo trainer token "${NPO_ANCHOR_MIX:-0.5}")
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    rb-bpo-v2) specific=$(npo trainer token_rb 1.0) ;;
    rb-bpo-v2-alpha)
        specific=$(npo trainer token_rb "${NPO_ANCHOR_MIX:-0.5}")
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    rb-bpo-v2-fisher)
        # Fisher-aligned dual anchor: alpha*Var_mu(log(pi/pi0)) + (1-alpha)*Var_{pi_ref}(log(pi/pi_ref)).
        specific=$(npo trainer token_rb_fisher "${NPO_ANCHOR_MIX:-0.5}")
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    rb-bpo-v2-rkl)
        # Exact reverse-KL Bregman regularizer D_KL(pi || pi_0) + SC-PG first-order term.
        specific=$(npo trainer token_rb_rkl 1.0)
        ;;
    rb-bpo-v2-fkl)
        # Mode-covering Forward KL D_KL(pi_0 || pi) + SC-PG first-order term (arXiv:2509.07430).
        specific=$(npo trainer token_rb_fkl 1.0)
        ;;
    rb-bpo-v2-js)
        # Jensen-Shannon divergence 4*JS(pi || pi_0)/2 + SC-PG first-order term (arXiv:2509.07430).
        specific=$(npo trainer token_rb_js 1.0)
        ;;
    rb-bpo-v2-chi2)
        # Chi-square f-divergence chi^2(pi || pi_0)/2 + SC-PG first-order term (arXiv:2605.06977).
        specific=$(npo trainer token_rb_chi2 1.0)
        ;;
    he-bpo-v2)
        # Beyond 80/20 Rule: gate reward drive to top-20% high-entropy tokens, keep Var_mu lock everywhere.
        specific=$(npo trainer token_rb_he 1.0)
        ;;
    soft-he-rb-bpo-v2)
        # Mean-normalized smooth entropy weighting (E[w_t]=1) + Var_mu lock; no pi_ref anchor.
        specific=$(npo trainer token_rb_soft_he 1.0)
        ;;
    ada-rb-bpo-v2)
        # Mismatch-adaptive trust region: tighten quadratic Var_mu by (1 + KL(mu || pi_0)); no pi_ref anchor.
        specific=$(npo trainer token_rb_ada 1.0)
        ;;
    pi0-fisher-rb-bpo-v2)
        # Clean local-anchor Fisher curvature: Var_{pi_0}(log(pi/pi_0)) instead of noisy Var_mu; no pi_ref anchor.
        specific=$(npo trainer token_rb_pi0_fisher 1.0)
        ;;
    combo-rb-bpo-v2)
        # Ref-free combination: smooth entropy gating + mismatch-adaptive trust region + clean pi_0 Fisher curvature.
        specific=$(npo trainer token_rb_combo 1.0)
        ;;
    ema-bpo-v2)
        # Polyak EMA moving-average anchor (beta=0.96) replacing frozen pi_ref in RB-BPO-v2-alpha.
        specific=$(npo trainer token_rb "${NPO_ANCHOR_MIX:-0.5}")
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA:-0.96}"
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    ema|bpo-v3)
        # Single-anchor Polyak EMA BPO-v3 (alpha=0, beta=0.96): pure EMA anchor, single ref parameter set.
        specific=$(npo trainer token_rb "${NPO_ANCHOR_MIX:-0.0}")
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA:-0.96}"
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    hpo|bpo-v3-holt)
        # HPO / BPO-v3-Holt: critically-damped Holt second-order EMA anchor (zero ramp lag, no spike feedthrough).
        specific=$(npo trainer token_rb "${NPO_ANCHOR_MIX:-0.0}")
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA:-0.96}"
        specific+=$'\n'actor_rollout_ref.actor.policy_loss.npo_ema_holt=true
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_ema_holt_damping=${NPO_EMA_HOLT_DAMPING:-0.95}"
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    npo)
        specific=$(npo trainer token_rb "${NPO_ANCHOR_MIX:-0.0}")
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA:-0.99}"
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_alpha=${NPO_ALPHA:-0.90}"
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    bpo-v3-snr)
        # BPO-v3 + Adam-SNR adaptive EMA: scale per-param EMA rate by m^2/(v+eps) from Adam optimizer state.
        specific=$(npo trainer token_rb "${NPO_ANCHOR_MIX:-0.0}")
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA:-0.96}"
        specific+=$'\n'actor_rollout_ref.actor.policy_loss.npo_ema_snr_scale=2.0
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    bpo-v3-spectral|bpo-v3-spec)
        # BPO-v3 + Muon-inspired spectral high-pass EMA: cubic matrix polynomial filters small singular values.
        specific=$(npo trainer token_rb "${NPO_ANCHOR_MIX:-0.0}")
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA:-0.96}"
        specific+=$'\n'actor_rollout_ref.actor.policy_loss.npo_ema_spectral_k=0.5
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    bpo-v3-decoupled)
        # BPO-v3 + AdamW-style decoupled pull toward EMA ref (immune to Adam sqrt(v) dilution).
        specific=$(npo trainer token_rb "${NPO_ANCHOR_MIX:-0.0}")
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA:-0.96}"
        specific+=$'\n'actor_rollout_ref.actor.policy_loss.npo_decoupled_pull=0.05
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    bpo-v3-ada)
        # BPO-v3 + Mismatch-adaptive trust region (1 + KL(mu || pi_0)) + Nesterov-EMA.
        specific=$(npo trainer token_rb_ada "${NPO_ANCHOR_MIX:-0.0}")
        specific+=$'\n'"actor_rollout_ref.actor.policy_loss.npo_beta=${NPO_BETA:-0.96}"
        specific+=$'\n'actor_rollout_ref.actor.policy_loss.npo_alpha=0.5
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    kl-cov)
        # Entropy Mechanism (arXiv:2505.22617): apply KL penalty to top-covariance tokens.
        specific=$(printf '%s\n' \
            actor_rollout_ref.actor.policy_loss.loss_mode=kl_cov \
            actor_rollout_ref.actor.policy_loss.kl_cov_ratio=0.002 \
            actor_rollout_ref.actor.policy_loss.ppo_kl_coef=1.0)
        ;;
    sapo)
        # SAPO (arXiv:2511.20347): soft adaptive sigmoid gating replacing hard PPO clipping.
        specific=$(printf '%s\n' \
            actor_rollout_ref.actor.policy_loss.loss_mode=sapo \
            actor_rollout_ref.actor.tau_pos=1.0 \
            actor_rollout_ref.actor.tau_neg=1.05)
        ;;
    probl2-bpo)
        # GBMPO (arXiv:2602.04380) probability-space L2 Bregman divergence + SC-PG first-order term.
        specific=$(npo trainer token_probl2 1.0)
        ;;
    pmd-mean)
        # Kimi k1.5 / PMD-mean (arXiv:2501.12599, arXiv:2602.05933): implicit mixed KL + chi^2 regularization.
        specific=$(npo trainer pmd_mean 1.0)
        ;;
    rebel)
        # REBEL (Gao et al., 2024): pairwise relative reward regression within prompt groups.
        specific=$(npo trainer rebel 1.0)
        ;;
    tb-vargrad)
        # Trajectory Balance (VarGrad / TBA-style) anchored at frozen pi_ref, no vocab centering.
        specific=$(npo trainer tb_vargrad 0.0)
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    tba|tba-prime)
        # TBA / TBA' (Trajectory Balance with Asynchrony, arXiv:2503.18929v2, Sec 6 & App D Eq. 16):
        # VarGrad TB gradient with group-centered sequence log(pi_theta / pi_ref), CISPO-style IS clipping [0, 8]
        # against pi_gen (via bypass_mode), and periodic reference-policy hard reset every rho=50 steps.
        specific=$(printf '%s\n' \
            actor_rollout_ref.rollout.calculate_log_probs=true \
            actor_rollout_ref.rollout.logprobs_mode=processed_logprobs \
            actor_rollout_ref.actor.policy_loss.loss_mode=tba \
            "actor_rollout_ref.actor.policy_loss.tba_beta=${TBA_BETA:-0.005}" \
            "actor_rollout_ref.actor.policy_loss.tba_is_clip_low=${TBA_IS_CLIP_LOW:-0.0}" \
            "actor_rollout_ref.actor.policy_loss.tba_is_clip_high=${TBA_IS_CLIP_HIGH:-8.0}" \
            "actor_rollout_ref.actor.policy_loss.tba_ref_reset_every=${TBA_REF_RESET_EVERY:-50}" \
            actor_rollout_ref.ref.fsdp_config.param_offload=true)
        specific+=$'\n'$(correction ppo_clip null false)
        ;;
    tba-no-is)
        # Pure VarGrad Trajectory Balance (arXiv:2503.18929v2, Eq. 5/7) without IS weighting, with periodic ref reset.
        specific=$(printf '%s\n' \
            actor_rollout_ref.rollout.calculate_log_probs=true \
            actor_rollout_ref.rollout.logprobs_mode=processed_logprobs \
            actor_rollout_ref.actor.policy_loss.loss_mode=tba \
            "actor_rollout_ref.actor.policy_loss.tba_beta=${TBA_BETA:-0.005}" \
            actor_rollout_ref.actor.policy_loss.tba_is_clip_low=0.0 \
            actor_rollout_ref.actor.policy_loss.tba_is_clip_high=0.0 \
            "actor_rollout_ref.actor.policy_loss.tba_ref_reset_every=${TBA_REF_RESET_EVERY:-50}" \
            actor_rollout_ref.ref.fsdp_config.param_offload=true)
        specific+=$'\n'$(correction ppo_clip null false)
        ;;
    klpo)
        # KLPO (arXiv:2610.08963): trajectory-level least squares anchored at sampler mu, no vocab centering.
        specific=$(npo sampler klpo 1.0)
        ;;
    dro-ref)
        # Token-level quadratic log-ratio regression to pi_ref without vocab centering.
        specific=$(npo trainer dro_ref 0.0)
        specific+=$'\n'actor_rollout_ref.ref.fsdp_config.param_offload=true
        ;;
    *) echo "unknown algorithm: $algo" >&2; echo "$usage" >&2; exit 2 ;;
esac
overrides=("${common[@]}")
while IFS= read -r line; do
    [[ -n "$line" ]] && overrides+=("$line")
done <<<"$specific"

exec bash "$recipe_dir/train.sh" ${dry_run[@]+"${dry_run[@]}"} "${overrides[@]}" "$@"
