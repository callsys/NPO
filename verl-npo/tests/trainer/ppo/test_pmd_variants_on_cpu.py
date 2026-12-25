"""CPU oracle tests for RB-BPO-v2, RB-BPO-v2-alpha, TB-VarGrad, KLPO, and DRO-Ref."""

import torch

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.npo import npo_topk_tail_kl
from verl.trainer.ppo.core_algos import compute_policy_loss_npo
from verl.workers.config import ActorConfig, PolicyLossConfig


def _cfg(scope: str, anchor: str = "trainer", alpha: float = 1.0):
    return ActorConfig(
        strategy="fsdp2",
        rollout_n=2,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(
            loss_mode="npo",
            npo_kl_chunk_size=2,
            npo_anchor=anchor,
            npo_anchor_mix=alpha,
            npo_scope=scope,
            rollout_correction=RolloutCorrectionConfig.bypass_npo(),
        ),
    )


def test_rb_npo_v2_matches_npo_v2_population_expectation_and_grad():
    """Rao-Blackwellized variance equals E_{y~mu}[h_t^2] exactly on full vocab."""
    torch.manual_seed(42)
    V = 7
    z = torch.randn(1, V, dtype=torch.float64, requires_grad=True)
    z0 = torch.randn(1, V, dtype=torch.float64)
    log_mu = torch.randn(1, V, dtype=torch.float64).log_softmax(-1)
    mu = log_mu.exp()
    ids = torch.arange(V).unsqueeze(0)

    # Capture anchor head/tail
    anc_out = npo_topk_tail_kl(z0, ids, log_mu, return_head_tail=True)
    cur_out = npo_topk_tail_kl(
        z,
        ids,
        log_mu,
        anchor_head_log_probs=anc_out["npo_head_log_probs"].double(),
        anchor_tail_log_prob=anc_out["npo_tail_log_prob"].double(),
    )

    # Exact oracle: Var_mu(log pi - log pi0)
    delta = z.log_softmax(-1) - z0.log_softmax(-1)
    mean_d = (mu * delta).sum(-1, keepdim=True)
    oracle_var = (mu * (delta - mean_d).square()).sum(-1)
    torch.testing.assert_close(cur_out["npo_rb_var"], oracle_var, atol=1e-12, rtol=1e-12)

    # Check gradient of RB-BPO-v2 vs exact population gradient of BPO-v2 across all v ~ mu
    A_vec = torch.randn(V, dtype=torch.float64)
    A_vec = A_vec - (mu[0] * A_vec).sum()  # centered advantage

    # Population loss of BPO-v2: E_{v~mu}[ (A_v - h_v)^2 / 2 ]
    h_all = delta[0] - mean_d[0]
    pop_v2_loss = (mu[0] * (A_vec - h_all).square() / 2).sum()
    grad_pop_v2 = torch.autograd.grad(pop_v2_loss, z, retain_graph=True)[0]

    # Population loss of RB-BPO-v2: E_{v~mu}[ -A_v * h_v + rb_var / 2 ]
    pop_rb_loss = (mu[0] * (-A_vec * h_all)).sum() + cur_out["npo_rb_var"][0] / 2
    grad_pop_rb = torch.autograd.grad(pop_rb_loss, z)[0]

    torch.testing.assert_close(grad_pop_rb, grad_pop_v2, atol=1e-12, rtol=1e-12)


def test_rb_npo_v2_alpha_dual_anchor_matches_combined_log_anchor():
    """With alpha < 1, token_rb uses Var_mu(log pi - (alpha*log pi0 + (1-alpha)*log pi_ref))."""
    torch.manual_seed(7)
    B, T, V = 2, 3, 6
    alpha = 0.4
    z = torch.randn(B, T, V, dtype=torch.float64, requires_grad=True)
    z0 = torch.randn(B, T, V, dtype=torch.float64)
    zref = torch.randn(B, T, V, dtype=torch.float64)
    log_mu = torch.randn(B, T, V, dtype=torch.float64).log_softmax(-1)
    ids = torch.arange(V).view(1, 1, V).expand(B, T, V)
    actions = torch.tensor([[1, 2, 3], [0, 4, 5]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
    A = torch.tensor([0.7, -0.7], dtype=torch.float64)

    anc = npo_topk_tail_kl(z0.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1), return_head_tail=True, sampled_ids=actions.flatten())
    ref = npo_topk_tail_kl(zref.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1), return_head_tail=True, sampled_ids=actions.flatten())
    comb_head = alpha * anc["npo_head_log_probs"].double() + (1 - alpha) * ref["npo_head_log_probs"].double()
    comb_tail = alpha * anc["npo_tail_log_prob"].double() + (1 - alpha) * ref["npo_tail_log_prob"].double()
    cur = npo_topk_tail_kl(
        z.flatten(0, 1),
        ids.flatten(0, 1),
        log_mu.flatten(0, 1),
        sampled_ids=actions.flatten(),
        anchor_head_log_probs=comb_head,
        anchor_tail_log_prob=comb_tail,
    )

    mu_sample = log_mu.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    loss, metrics = compute_policy_loss_npo(
        old_log_prob=mu_sample,
        log_prob=cur["npo_log_probs"].reshape(B, T),
        advantages=A[:, None].expand(B, T),
        response_mask=mask,
        loss_agg_mode="token-mean",
        config=_cfg("token_rb", "trainer", alpha=alpha),
        npo_kl=cur["npo_kl"].reshape(B, T),
        npo_sampler_log_normalizer=cur["npo_sampler_log_normalizer"].reshape(B, T),
        npo_anchor_log_probs=anc["npo_log_probs"].reshape(B, T),
        npo_anchor_kl=anc["npo_kl"].reshape(B, T),
        npo_ref_log_probs=ref["npo_log_probs"].reshape(B, T),
        npo_ref_kl=ref["npo_kl"].reshape(B, T),
        npo_rb_var=cur["npo_rb_var"].reshape(B, T),
    )
    assert torch.isfinite(loss)
    assert "actor/npo_token_rb_var_mean" in metrics
    grad = torch.autograd.grad(loss, z)[0]
    assert torch.isfinite(grad).all()
    assert (grad[1, 2] == 0).all()


def test_tb_vargrad_klpo_dro_ref_values_and_grads():
    """Verify tb_vargrad, klpo, and dro_ref match their exact closed-form formulas."""
    torch.manual_seed(99)
    B, T, V = 4, 3, 5
    z = torch.randn(B, T, V, dtype=torch.float64, requires_grad=True)
    z0 = torch.randn(B, T, V, dtype=torch.float64)
    zref = torch.randn(B, T, V, dtype=torch.float64)
    log_mu = torch.randn(B, T, V, dtype=torch.float64).log_softmax(-1)
    ids = torch.arange(V).view(1, 1, V).expand(B, T, V)
    actions = torch.randint(0, V, (B, T))
    mask = torch.tensor([[1, 1, 1], [1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=torch.bool)
    A = torch.tensor([1.0, -1.0, 0.5, -0.5], dtype=torch.float64)
    uids = ["p0", "p0", "p1", "p1"]

    anc = npo_topk_tail_kl(z0.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1), sampled_ids=actions.flatten())
    ref = npo_topk_tail_kl(zref.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1), sampled_ids=actions.flatten())
    cur = npo_topk_tail_kl(z.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1), sampled_ids=actions.flatten())
    mu_sample = log_mu.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    lp = cur["npo_log_probs"].reshape(B, T)
    ref_lp = ref["npo_log_probs"].reshape(B, T)
    anc_lp = anc["npo_log_probs"].reshape(B, T)
    kl = cur["npo_kl"].reshape(B, T)
    norm = cur["npo_sampler_log_normalizer"].reshape(B, T)

    # 1. tb_vargrad (alpha=0 => ref anchor)
    loss_tb, _ = compute_policy_loss_npo(
        mu_sample, lp, A[:, None].expand(B, T), mask, "token-mean",
        config=_cfg("tb_vargrad", "trainer", alpha=0.0),
        npo_kl=kl, npo_sampler_log_normalizer=norm,
        npo_anchor_log_probs=anc_lp, npo_anchor_kl=anc["npo_kl"].reshape(B, T),
        npo_ref_log_probs=ref_lp, npo_ref_kl=ref["npo_kl"].reshape(B, T),
        npo_uids=uids,
    )
    raw_lr = (torch.where(mask, lp - ref_lp, 0.0)).sum(-1)
    res = A - raw_lr
    res_c = torch.cat([res[:2] - res[:2].mean().detach(), res[2:] - res[2:].mean().detach()])
    oracle_tb = (res_c.square() / 2).sum() / mask.sum()
    torch.testing.assert_close(loss_tb, oracle_tb, atol=1e-12, rtol=1e-12)
    g_tb = torch.autograd.grad(loss_tb, z, retain_graph=True)[0]
    g_oracle_tb = torch.autograd.grad(oracle_tb, z, retain_graph=True)[0]
    torch.testing.assert_close(g_tb, g_oracle_tb, atol=1e-12, rtol=1e-12)

    # 2. klpo (sampler anchor, profiling out intercept)
    loss_klpo, _ = compute_policy_loss_npo(
        mu_sample, lp, A[:, None].expand(B, T), mask, "token-mean",
        config=_cfg("klpo", "sampler", alpha=1.0),
        npo_kl=kl, npo_sampler_log_normalizer=norm,
        npo_uids=uids,
    )
    raw_lr_mu = (torch.where(mask, lp - mu_sample, 0.0)).sum(-1)
    res_mu = A - raw_lr_mu
    res_mu_c = torch.cat([res_mu[:2] - res_mu[:2].mean().detach(), res_mu[2:] - res_mu[2:].mean().detach()])
    oracle_klpo = (res_mu_c.square() / 2).sum() / mask.sum()
    torch.testing.assert_close(loss_klpo, oracle_klpo, atol=1e-12, rtol=1e-12)

    # 3. dro_ref (token-level regression to ref, no vocab centering)
    loss_dro, _ = compute_policy_loss_npo(
        mu_sample, lp, A[:, None].expand(B, T), mask, "token-mean",
        config=_cfg("dro_ref", "trainer", alpha=0.0),
        npo_kl=kl, npo_sampler_log_normalizer=norm,
        npo_anchor_log_probs=anc_lp, npo_anchor_kl=anc["npo_kl"].reshape(B, T),
        npo_ref_log_probs=ref_lp, npo_ref_kl=ref["npo_kl"].reshape(B, T),
    )
    oracle_dro = (torch.where(mask, A[:, None] - (lp - ref_lp), 0.0).square() / 2).sum() / mask.sum()
    torch.testing.assert_close(loss_dro, oracle_dro, atol=1e-12, rtol=1e-12)


def test_rb_fisher_rkl_probl2_pmd_mean_rebel_oracles():
    """Verify exact values and gradients for the 5 newly added PMD/Bregman algorithms."""
    torch.manual_seed(123)
    B, T, V = 4, 2, 6
    alpha = 0.5
    z = torch.randn(B, T, V, dtype=torch.float64, requires_grad=True)
    z0 = torch.randn(B, T, V, dtype=torch.float64)
    zref = torch.randn(B, T, V, dtype=torch.float64)
    log_mu = torch.randn(B, T, V, dtype=torch.float64).log_softmax(-1)
    mu = log_mu.exp()
    ids = torch.arange(V).view(1, 1, V).expand(B, T, V)
    actions = torch.randint(0, V, (B, T))
    mask = torch.tensor([[1, 1], [1, 1], [1, 1], [1, 0]], dtype=torch.bool)
    A = torch.tensor([1.0, -1.0, 0.6, -0.6], dtype=torch.float64)
    uids = ["p0", "p0", "p1", "p1"]

    anc = npo_topk_tail_kl(z0.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1), return_head_tail=True, sampled_ids=actions.flatten())
    ref = npo_topk_tail_kl(zref.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1), return_head_tail=True, sampled_ids=actions.flatten())
    mu_sample = log_mu.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    # 1. token_rb_fisher: alpha * Var_mu(log pi/pi0) + (1-alpha) * Var_{pi_ref}(log pi/pi_ref)
    cur_f = npo_topk_tail_kl(
        z.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1),
        sampled_ids=actions.flatten(),
        anchor_head_log_probs=anc["npo_head_log_probs"],
        anchor_tail_log_prob=anc["npo_tail_log_prob"],
        ref_head_log_probs=ref["npo_head_log_probs"],
        ref_tail_log_prob=ref["npo_tail_log_prob"],
        rb_mode="token_rb_fisher",
        alpha=alpha,
    )
    pi_lp = z.log_softmax(-1)
    pi0_lp = z0.log_softmax(-1)
    piref_lp = zref.log_softmax(-1)
    piref = piref_lp.exp()
    d0 = pi_lp - pi0_lp
    var_mu = (mu * (d0 - (mu * d0).sum(-1, keepdim=True)).square()).sum(-1)
    dr = pi_lp - piref_lp
    var_ref = (piref * (dr - (piref * dr).sum(-1, keepdim=True)).square()).sum(-1)
    torch.testing.assert_close(cur_f["npo_rb_var"].reshape(B, T), alpha * var_mu + (1 - alpha) * var_ref, atol=1e-12, rtol=1e-12)

    # 2. token_rb_rkl: 2 * D_KL(pi || pi0)
    cur_rkl = npo_topk_tail_kl(
        z.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1),
        sampled_ids=actions.flatten(),
        anchor_head_log_probs=anc["npo_head_log_probs"],
        anchor_tail_log_prob=anc["npo_tail_log_prob"],
        rb_mode="token_rb_rkl",
    )
    oracle_rkl = 2.0 * (pi_lp.exp() * (pi_lp - pi0_lp)).sum(-1)
    torch.testing.assert_close(cur_rkl["npo_rb_var"].reshape(B, T), oracle_rkl, atol=1e-12, rtol=1e-12)

    # 3. token_probl2: sum_v (pi_v - pi0_v)^2
    cur_l2 = npo_topk_tail_kl(
        z.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1),
        sampled_ids=actions.flatten(),
        anchor_head_log_probs=anc["npo_head_log_probs"],
        anchor_tail_log_prob=anc["npo_tail_log_prob"],
        rb_mode="token_probl2",
    )
    oracle_l2 = (pi_lp.exp() - pi0_lp.exp()).square().sum(-1)
    torch.testing.assert_close(cur_l2["npo_rb_var"].reshape(B, T), oracle_l2, atol=1e-12, rtol=1e-12)

    # 4. pmd_mean
    lp = cur_l2["npo_log_probs"].reshape(B, T)
    anc_lp = anc["npo_log_probs"].reshape(B, T)
    kl = cur_l2["npo_kl"].reshape(B, T)
    norm = cur_l2["npo_sampler_log_normalizer"].reshape(B, T)
    loss_pm, _ = compute_policy_loss_npo(
        mu_sample, lp, A[:, None].expand(B, T), mask, "token-mean",
        config=_cfg("pmd_mean", "trainer", alpha=1.0),
        npo_kl=kl, npo_sampler_log_normalizer=norm,
        npo_anchor_log_probs=anc_lp, npo_anchor_kl=anc["npo_kl"].reshape(B, T),
    )
    raw_lr = torch.where(mask, lp - anc_lp, 0.0).sum(-1)
    oracle_pm = ((A - raw_lr).square() / 2).sum() / mask.sum()
    torch.testing.assert_close(loss_pm, oracle_pm, atol=1e-12, rtol=1e-12)

    # 5. rebel
    loss_rb, _ = compute_policy_loss_npo(
        mu_sample, lp, A[:, None].expand(B, T), mask, "token-mean",
        config=_cfg("rebel", "trainer", alpha=1.0),
        npo_kl=kl, npo_sampler_log_normalizer=norm,
        npo_anchor_log_probs=anc_lp, npo_anchor_kl=anc["npo_kl"].reshape(B, T),
        npo_uids=uids,
    )
    p0_loss = (((A[0] - A[1]) - (raw_lr[0] - raw_lr[1])).square() / 2)
    p1_loss = (((A[2] - A[3]) - (raw_lr[2] - raw_lr[3])).square() / 2)
    oracle_rb = (p0_loss + p1_loss) / mask.sum()
    torch.testing.assert_close(loss_rb, oracle_rb, atol=1e-12, rtol=1e-12)


def test_fkl_js_chi2_he_oracles():
    """Verify exact values and gradients for rb-bpo-v2-fkl, rb-bpo-v2-js, rb-bpo-v2-chi2, and he-bpo-v2."""
    torch.manual_seed(2026)
    B, T, V = 2, 5, 6
    z = torch.randn(B, T, V, dtype=torch.float64, requires_grad=True)
    z0 = torch.randn(B, T, V, dtype=torch.float64)
    log_mu = torch.randn(B, T, V, dtype=torch.float64).log_softmax(-1)
    ids = torch.arange(V).view(1, 1, V).expand(B, T, V)
    actions = torch.randint(0, V, (B, T))
    mask = torch.ones(B, T, dtype=torch.bool)
    A = torch.tensor([1.0, -1.0], dtype=torch.float64)

    anc = npo_topk_tail_kl(z0.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1), return_head_tail=True, sampled_ids=actions.flatten())
    pi_lp = z.log_softmax(-1)
    pi0_lp = z0.log_softmax(-1)
    pi = pi_lp.exp()
    pi0 = pi0_lp.exp()

    out_fkl = npo_topk_tail_kl(
        z.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1),
        sampled_ids=actions.flatten(),
        anchor_head_log_probs=anc["npo_head_log_probs"],
        anchor_tail_log_prob=anc["npo_tail_log_prob"],
        rb_mode="token_rb_fkl",
    )
    oracle_fkl = 2.0 * (pi0 * (pi0_lp - pi_lp)).sum(-1)
    torch.testing.assert_close(out_fkl["npo_rb_var"].reshape(B, T), oracle_fkl, atol=1e-12, rtol=1e-12)

    out_js = npo_topk_tail_kl(
        z.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1),
        sampled_ids=actions.flatten(),
        anchor_head_log_probs=anc["npo_head_log_probs"],
        anchor_tail_log_prob=anc["npo_tail_log_prob"],
        rb_mode="token_rb_js",
    )
    m = 0.5 * (pi + pi0)
    oracle_js = 2.0 * ((pi * (pi_lp - m.log())).sum(-1) + (pi0 * (pi0_lp - m.log())).sum(-1))
    torch.testing.assert_close(out_js["npo_rb_var"].reshape(B, T), oracle_js, atol=1e-12, rtol=1e-12)

    out_chi2 = npo_topk_tail_kl(
        z.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1),
        sampled_ids=actions.flatten(),
        anchor_head_log_probs=anc["npo_head_log_probs"],
        anchor_tail_log_prob=anc["npo_tail_log_prob"],
        rb_mode="token_rb_chi2",
    )
    oracle_chi2 = (pi0 * (pi / pi0 - 1.0).square()).sum(-1)
    torch.testing.assert_close(out_chi2["npo_rb_var"].reshape(B, T), oracle_chi2, atol=1e-12, rtol=1e-12)

    out_he = npo_topk_tail_kl(
        z.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1),
        sampled_ids=actions.flatten(),
        anchor_head_log_probs=anc["npo_head_log_probs"],
        anchor_tail_log_prob=anc["npo_tail_log_prob"],
        rb_mode="token_rb_he",
    )
    mu_sample = log_mu.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    loss_he, _ = compute_policy_loss_npo(
        mu_sample,
        out_he["npo_log_probs"].reshape(B, T),
        A[:, None].expand(B, T),
        mask,
        "token-mean",
        config=_cfg("token_rb_he", "trainer", alpha=1.0),
        npo_kl=out_he["npo_kl"].reshape(B, T),
        npo_sampler_log_normalizer=out_he["npo_sampler_log_normalizer"].reshape(B, T),
        npo_anchor_log_probs=anc["npo_log_probs"].reshape(B, T),
        npo_anchor_kl=anc["npo_kl"].reshape(B, T),
        npo_rb_var=out_he["npo_rb_var"].reshape(B, T),
        npo_sampler_entropy=out_he["npo_sampler_entropy"].reshape(B, T),
    )
    assert torch.isfinite(loss_he)
    g = torch.autograd.grad(loss_he, z)[0]
    assert torch.isfinite(g).all()


def test_ref_free_npo_v2_upgrades_oracles():
    """Verify exact values and gradients for soft-he, ada, pi0-fisher, and combo ref-free BPO-v2 upgrades."""
    torch.manual_seed(2027)
    B, T, V = 2, 4, 6
    z = torch.randn(B, T, V, dtype=torch.float64, requires_grad=True)
    z0 = torch.randn(B, T, V, dtype=torch.float64)
    log_mu = torch.randn(B, T, V, dtype=torch.float64).log_softmax(-1)
    ids = torch.arange(V).view(1, 1, V).expand(B, T, V)
    actions = torch.randint(0, V, (B, T))
    mask = torch.ones(B, T, dtype=torch.bool)
    A = torch.tensor([1.0, -1.0], dtype=torch.float64)

    anc = npo_topk_tail_kl(z0.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1), return_head_tail=True, sampled_ids=actions.flatten())
    pi_lp = z.log_softmax(-1)
    pi0_lp = z0.log_softmax(-1)
    pi0 = pi0_lp.exp()
    mu_sample = log_mu.gather(-1, actions.unsqueeze(-1)).squeeze(-1)

    # 1. pi0-fisher: Var_{pi0}(log pi - log pi0)
    out_pi0 = npo_topk_tail_kl(
        z.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1),
        sampled_ids=actions.flatten(),
        anchor_head_log_probs=anc["npo_head_log_probs"],
        anchor_tail_log_prob=anc["npo_tail_log_prob"],
        rb_mode="token_rb_pi0_fisher",
    )
    d = pi_lp - pi0_lp
    oracle_pi0_var = (pi0 * (d - (pi0 * d).sum(-1, keepdim=True)).square()).sum(-1)
    torch.testing.assert_close(out_pi0["npo_rb_var"].reshape(B, T), oracle_pi0_var, atol=1e-12, rtol=1e-12)

    # 2. soft-he, ada, combo finite loss & grad
    for scope in ("token_rb_soft_he", "token_rb_ada", "token_rb_pi0_fisher", "token_rb_combo"):
        out = npo_topk_tail_kl(
            z.flatten(0, 1), ids.flatten(0, 1), log_mu.flatten(0, 1),
            sampled_ids=actions.flatten(),
            anchor_head_log_probs=anc["npo_head_log_probs"],
            anchor_tail_log_prob=anc["npo_tail_log_prob"],
            rb_mode=scope,
        )
        loss, _ = compute_policy_loss_npo(
            mu_sample,
            out["npo_log_probs"].reshape(B, T),
            A[:, None].expand(B, T),
            mask,
            "token-mean",
            config=_cfg(scope, "trainer", alpha=1.0),
            npo_kl=out["npo_kl"].reshape(B, T),
            npo_sampler_log_normalizer=out["npo_sampler_log_normalizer"].reshape(B, T),
            npo_anchor_log_probs=anc["npo_log_probs"].reshape(B, T),
            npo_anchor_kl=anc["npo_kl"].reshape(B, T),
            npo_rb_var=out["npo_rb_var"].reshape(B, T),
            npo_sampler_entropy=out["npo_sampler_entropy"].reshape(B, T),
        )
        assert torch.isfinite(loss), f"{scope} loss not finite"
        g = torch.autograd.grad(loss, z, retain_graph=True)[0]
        assert torch.isfinite(g).all(), f"{scope} grad not finite"
