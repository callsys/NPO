"""CPU unit tests for TBA / TBA' (Trajectory Balance with Asynchrony, arXiv:2503.18929v2)."""

from types import SimpleNamespace

import pytest
import torch

from verl.trainer.ppo.core_algos import compute_policy_loss_tba
from verl.trainer.ppo.utils import need_reference_policy
from verl.workers.config.actor import PolicyLossConfig


def _tba_cfg(beta=0.005, clip_low=0.0, clip_high=8.0, reset_every=50):
    policy_loss = {
        "loss_mode": "tba",
        "tba_beta": beta,
        "tba_is_clip_low": clip_low,
        "tba_is_clip_high": clip_high,
        "tba_ref_reset_every": reset_every,
    }
    return SimpleNamespace(
        policy_loss=policy_loss,
        global_batch_info={},
    )


def test_tba_exact_gradient_matches_paper_eq16():
    """Verify TBA' surrogate loss gradient matches Eq. 16 of arXiv:2503.18929v2 exactly."""
    torch.manual_seed(42)
    B, T = 4, 5
    beta = 0.005
    clip_low, clip_high = 0.0, 8.0

    # Two prompt groups of size 2 each
    uids = ["p0", "p0", "p1", "p1"]
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 0],
            [1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1],
            [1, 1, 0, 0, 0],
        ],
        dtype=torch.bool,
    )
    old_lp = torch.randn(B, T, dtype=torch.float64) - 2.0  # log pi_gen
    ref_lp = torch.randn(B, T, dtype=torch.float64) - 2.0  # log pi_ref
    log_prob = (old_lp + 0.8 * torch.randn(B, T, dtype=torch.float64)).detach().requires_grad_(True)
    # Force one token ratio > 8 to test CISPO upper clipping
    with torch.no_grad():
        log_prob.data[0, 0] = old_lp[0, 0] + 3.0  # exp(3.0) ≈ 20.08 > 8.0

    # Dr. GRPO advantages: r^(j) - r_bar per group, broadcast across tokens
    r = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
    adv_seq = torch.tensor([r[0] - 0.5, r[1] - 0.5, r[2] - 0.5, r[3] - 0.5], dtype=torch.float64)
    advantages = adv_seq.unsqueeze(-1).expand(B, T)

    loss, metrics = compute_policy_loss_tba(
        old_log_prob=old_lp,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=mask,
        loss_agg_mode="token-mean",
        config=_tba_cfg(beta=beta, clip_low=clip_low, clip_high=clip_high),
        ref_log_prob=ref_lp,
        npo_uids=uids,
    )
    (grad,) = torch.autograd.grad(loss, log_prob)

    # Closed-form oracle for Eq. 16 under token-mean normalization:
    # dL / d(log pi_theta(y_t^(j))) = - sg( min(lambda_t, 8) * (A^(j) - beta * (log Lambda^(j) - mean_g log Lambda)) ) / N_tokens
    with torch.no_grad():
        seq_log_lambda = torch.where(mask, log_prob - ref_lp, 0.0).sum(dim=-1)
        centered = torch.cat(
            [
                seq_log_lambda[:2] - seq_log_lambda[:2].mean(),
                seq_log_lambda[2:] - seq_log_lambda[2:].mean(),
            ]
        )
        eff_adv = advantages - beta * centered.unsqueeze(-1)
        lam = torch.exp(torch.clamp(log_prob - old_lp, -20.0, 20.0))
        w = torch.clamp(lam, clip_low, clip_high)
        oracle_grad = torch.where(mask, -(w * eff_adv) / mask.sum().double(), 0.0)

    torch.testing.assert_close(grad, oracle_grad, atol=1e-12, rtol=1e-12)
    assert metrics["actor/pg_clipfrac"] > 0.0


def test_tba_no_is_matches_pure_tb_eq5_gradient():
    """When tba_is_clip_high == 0, TBA reduces to pure VarGrad TB (Eq. 5 / Eq. 7, scaled by beta/2)."""
    torch.manual_seed(7)
    B, T = 4, 4
    beta = 0.02
    uids = ["q0", "q0", "q1", "q1"]
    mask = torch.ones(B, T, dtype=torch.bool)
    old_lp = torch.randn(B, T, dtype=torch.float64) - 1.5
    ref_lp = torch.randn(B, T, dtype=torch.float64) - 1.5
    log_prob = torch.randn(B, T, dtype=torch.float64, requires_grad=True)
    r = torch.tensor([1.0, 0.0, 0.5, 0.5], dtype=torch.float64)
    adv = torch.tensor([0.5, -0.5, 0.0, 0.0], dtype=torch.float64).unsqueeze(-1).expand(B, T)

    loss_tba, metrics = compute_policy_loss_tba(
        old_log_prob=old_lp,
        log_prob=log_prob,
        advantages=adv,
        response_mask=mask,
        loss_agg_mode="token-mean",
        config=_tba_cfg(beta=beta, clip_low=0.0, clip_high=0.0),
        ref_log_prob=ref_lp,
        npo_uids=uids,
    )
    (grad_tba,) = torch.autograd.grad(loss_tba, log_prob)

    # Eq. 5 VarGrad TB loss: L_TB = mean_{i,j} (sg(log Z_hat) + log pi_theta - log pi_ref - r / beta)^2
    # Rescaled by beta / (2 * mean_seq_len) to match token-mean normalization of Eq. 12:
    seq_lp = log_prob.sum(dim=-1)
    seq_ref = ref_lp.sum(dim=-1)
    raw = seq_ref - seq_lp + r / beta
    log_z_hat = torch.cat([raw[:2].mean().expand(2), raw[2:].mean().expand(2)]).detach()
    l_tb = (log_z_hat + seq_lp - seq_ref - r / beta).square().sum() * (beta / (2.0 * mask.sum().double()))
    (grad_eq5,) = torch.autograd.grad(l_tb, log_prob)

    torch.testing.assert_close(grad_tba, grad_eq5, atol=1e-12, rtol=1e-12)
    assert metrics["actor/pg_clipfrac"] == 0.0
    assert pytest.approx(metrics["actor/tba_is_weight_mean"], abs=1e-6) == 1.0


def test_tba_config_validation_and_need_reference_policy():
    """Validate PolicyLossConfig TBA parameters and need_reference_policy()."""
    cfg = PolicyLossConfig(loss_mode="tba", tba_beta=0.005, tba_is_clip_low=0.0, tba_is_clip_high=8.0, tba_ref_reset_every=50)
    assert cfg.tba_beta == 0.005
    assert cfg.tba_ref_reset_every == 50

    with pytest.raises(ValueError):
        PolicyLossConfig(loss_mode="tba", tba_beta=-0.01)
    with pytest.raises(ValueError):
        PolicyLossConfig(loss_mode="tba", tba_is_clip_low=2.0, tba_is_clip_high=1.0)
    with pytest.raises(ValueError):
        PolicyLossConfig(loss_mode="tba", tba_ref_reset_every=-1)

    dummy_cfg_beta_pos = SimpleNamespace(
        algorithm={"use_kl_in_reward": False},
        actor_rollout_ref=SimpleNamespace(
            actor=SimpleNamespace(
                use_kl_loss=False,
                get=lambda k, d=None: {"loss_mode": "tba", "tba_beta": 0.005} if k == "policy_loss" else d,
            )
        ),
    )
    assert need_reference_policy(dummy_cfg_beta_pos) is True

    dummy_cfg_beta_zero = SimpleNamespace(
        algorithm={"use_kl_in_reward": False},
        actor_rollout_ref=SimpleNamespace(
            actor=SimpleNamespace(
                use_kl_loss=False,
                get=lambda k, d=None: {"loss_mode": "tba", "tba_beta": 0.0} if k == "policy_loss" else d,
            )
        ),
    )
    assert need_reference_policy(dummy_cfg_beta_zero) is False
