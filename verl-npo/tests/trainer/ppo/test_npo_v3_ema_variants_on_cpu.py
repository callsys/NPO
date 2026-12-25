import math
import torch
import pytest

from verl.workers.config.actor import PolicyLossConfig


def test_npo_v3_policy_loss_config_validation():
    cfg = PolicyLossConfig(
        loss_mode="npo",
        npo_anchor="trainer",
        npo_anchor_mix=0.0,
        npo_scope="token_rb",
        npo_beta=0.96,
        npo_alpha=0.5,
        npo_ema_snr_scale=2.0,
        npo_ema_spectral_k=0.5,
        npo_decoupled_pull=0.05,
    )
    assert cfg.npo_alpha == 0.5
    assert cfg.npo_ema_snr_scale == 2.0
    assert cfg.npo_ema_spectral_k == 0.5
    assert cfg.npo_decoupled_pull == 0.05

    with pytest.raises(ValueError):
        PolicyLossConfig(npo_alpha=1.0)
    with pytest.raises(ValueError):
        PolicyLossConfig(npo_ema_snr_scale=-0.1)
    with pytest.raises(ValueError):
        PolicyLossConfig(npo_ema_spectral_k=-0.1)
    with pytest.raises(ValueError):
        PolicyLossConfig(npo_decoupled_pull=1.0)


def test_nesterov_ema_two_half_steps_match_exact_dual_anchor_mix():
    """Verify the zero-memory in-place split update equals alpha*theta_k + (1-alpha)*ema_k exactly."""
    torch.manual_seed(0)
    beta = 0.96
    alpha_n = 0.5

    theta = torch.randn(16, 16, dtype=torch.float64)
    ema = theta.clone()
    psi = theta.clone()  # single ref buffer

    for step in range(40):
        # Half-step 1 before actor update (theta is theta_k)
        psi.mul_(beta).add_(theta, alpha=-alpha_n * beta)

        # Simulate actor update theta_k -> theta_{k+1}
        theta = theta + 0.02 * torch.randn_like(theta) + 0.005

        # Half-step 2 after actor update (theta is theta_{k+1})
        psi.add_(theta, alpha=1.0 - beta + alpha_n * beta)

        # Reference dual-anchor sequence
        ema = beta * ema + (1.0 - beta) * theta
        expected_psi = alpha_n * theta + (1.0 - alpha_n) * ema

        assert torch.allclose(psi, expected_psi, atol=1e-12, rtol=1e-12), f"Mismatch at step {step}"


def test_spectral_high_pass_suppresses_small_singular_values():
    """Verify cubic spectral polynomial preserves dominant rank-1 signal while attenuating small singular values."""
    torch.manual_seed(42)
    m, n = 32, 64
    u1 = torch.randn(m, 1)
    u1 /= u1.norm()
    v1 = torch.randn(n, 1)
    v1 /= v1.norm()
    # Rank-1 signal (sigma_1 = 10) + isotropic small noise (sigma_i ~ 1)
    signal = 10.0 * (u1 @ v1.T)
    noise = 0.2 * torch.randn(m, n)
    delta = signal + noise

    frob = delta.norm()
    u = delta / frob
    cubic = (u @ u.T) @ u
    c_norm = cubic.norm().clamp_min(1e-12)
    hp = 0.5 * delta + 0.5 * (frob / c_norm) * cubic

    # Alignment with dominant rank-1 signal should strictly increase after spectral high-pass
    cos_raw = (delta * signal).sum() / (delta.norm() * signal.norm())
    cos_hp = (hp * signal).sum() / (hp.norm() * signal.norm())
    assert cos_hp > cos_raw + 0.02
    assert torch.isfinite(hp).all()


def test_displacement_snr_adaptive_ema_tracks_coherent_faster_than_noise():
    """Verify optimizer-agnostic displacement SNR gives higher EMA rate to coherent drift than oscillating noise."""
    beta = 0.96
    base_rate = 1.0 - beta
    snr_scale = 2.0
    b1, b2 = 0.9, 0.99

    # Coordinate 0: coherent constant drift (+0.01 per step); Coordinate 1: zero-mean alternating noise (+/- 0.01)
    m = torch.zeros(2, dtype=torch.float32)
    v = torch.zeros(2, dtype=torch.float32)
    ref = torch.zeros(2, dtype=torch.float32)
    theta = torch.zeros(2, dtype=torch.float32)

    for step in range(1, 31):
        pre = theta.clone()
        sign = 1.0 if step % 2 == 0 else -1.0
        theta = theta + torch.tensor([0.01, 0.01 * sign])
        disp = theta - pre
        m.mul_(b1).add_(disp, alpha=1.0 - b1)
        v.mul_(b2).addcmul_(disp, disp, value=1.0 - b2)
        m_hat = m / (1.0 - b1**step)
        v_hat = v / (1.0 - b2**step)
        snr = (m_hat * m_hat) / (v_hat + 1e-12)
        rate = (base_rate * snr_scale * snr).clamp(min=0.1 * base_rate, max=min(0.5, 4.0 * base_rate))
        ref.add_((theta - ref) * rate)

    # Coherent coordinate should hit 2*base_rate (SNR ~ 1), while oscillating coordinate should drop to 0.1*base_rate
    assert math.isclose(float(rate[0]), 2.0 * base_rate, rel_tol=1e-3)
    assert math.isclose(float(rate[1]), 0.1 * base_rate, rel_tol=1e-3)
    assert float(rate[0] / rate[1]) > 15.0
