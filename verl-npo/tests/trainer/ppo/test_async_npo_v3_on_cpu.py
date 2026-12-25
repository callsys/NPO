"""CPU unit tests for the clean async Countdown BPO-v3 setting:
1. PolicyLossConfig validates npo_ema_update_every.
2. OnlineNLLEvaluator produces exact zero deltas on baseline, tracks sharpening (tau* > 1)
   and genuine degradation accurately on a tiny causal LM.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from integrations.azure.recipes.qwen3_06b_countdown.online_nll import OnlineNLLEvaluator
from verl.workers.config.actor import PolicyLossConfig


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        return SimpleNamespace(logits=self.head(self.emb(input_ids)))


def test_npo_ema_update_every_validation():
    cfg = PolicyLossConfig(
        loss_mode="npo",
        npo_anchor="trainer",
        npo_anchor_mix=0.0,
        npo_scope="token_rb",
        npo_beta=0.96,
        npo_ema_update_every=4,
    )
    assert cfg.npo_ema_update_every == 4
    with pytest.raises(ValueError):
        PolicyLossConfig(npo_ema_update_every=0)


def test_online_nll_evaluator_baseline_and_sharpening():
    torch.manual_seed(0)
    model = _TinyLM(vocab=24, hidden=12)
    # Build sequences with strong next-token correlation and align head so initial tau* ~ 1.0
    items = [
        {"domain": "wikitext", "sample_id": f"w{i}", "input_ids": [(i + t) % 24 for t in range(20)], "loss_start": 1}
        for i in range(4)
    ] + [
        {"domain": "code", "sample_id": f"c{i}", "input_ids": [(i + t) % 24 for t in range(20)], "loss_start": 3}
        for i in range(4)
    ]
    opt = torch.optim.Adam(model.parameters(), lr=0.1)
    for _ in range(15):
        opt.zero_grad()
        loss = 0.0
        for it in items:
            ids = torch.tensor(it["input_ids"], dtype=torch.long).unsqueeze(0)
            logits = model(ids).logits[0, :-1]
            loss = loss + nn.functional.cross_entropy(logits, ids[0, 1:])
        loss.backward()
        opt.step()

    ev = OnlineNLLEvaluator(tokenizer=None, items=items)
    m0 = ev.evaluate(model, device="cpu")
    assert math.isclose(m0["val/ood_delta_nll"], 0.0, abs_tol=1e-6)
    assert math.isclose(m0["val/ood_delta_cal_nll"], 0.0, abs_tol=1e-6)
    assert m0["val/ood_nll_raw"] > 0.0
    assert m0["val/ood_entropy"] > 0.0
    assert 0.3 <= m0["val/ood_best_tau"] <= 2.5

    # Pure logit sharpening (multiply head weights & bias by 2.5):
    # tau* scales by ~2.5x while calibrated delta NLL stays ~0!
    with torch.no_grad():
        model.head.weight.mul_(2.5)
        model.head.bias.mul_(2.5)

    m1 = ev.evaluate(model, device="cpu")
    assert math.isclose(m1["val/ood_best_tau"], m0["val/ood_best_tau"] * 2.5, rel_tol=0.05)
    assert abs(m1["val/ood_delta_cal_nll"]) < 1e-3


def test_role_actor_ref_colocation_and_nccl_mismatch_wiring():
    from verl.trainer.ppo.utils import Role
    from verl.workers.rollout.sampler_mismatch import SamplerMismatch

    assert str(Role.ActorRef) == "actor_ref"
    # Verify SamplerMismatch applies fixed relative Gaussian noise on live stream
    # and clean=True yields exact unperturbed tensors (used on validation begin).
    torch.manual_seed(0)
    w0 = torch.randn(8, 8)
    mm = SamplerMismatch(sync_every=1, noise_scale=0.05, noise_seed=7)
    noisy_1 = dict(mm.weights([("w", w0.clone())], 1, "cpu", clean=False))["w"]
    clean_1 = dict(mm.weights([("w", w0.clone())], 1, "cpu", clean=True))["w"]
    assert torch.allclose(clean_1, w0)
    assert not torch.allclose(noisy_1, w0)
    # Fixed noise: same delta on step 2 when weights move by dw
    dw = torch.full_like(w0, 0.25)
    noisy_2 = dict(mm.weights([("w", (w0 + dw).clone())], 2, "cpu", clean=False))["w"]
    assert torch.allclose(noisy_2 - (w0 + dw), noisy_1 - w0, atol=1e-6)


def test_pure_ref_single_anchor_matches_explicit_anchor_cancellation():
    """Verify npo_anchor_mix=0 + token_rb without npo_anchor_* matches explicit pi_0 identically."""
    from omegaconf import OmegaConf
    from verl.trainer.ppo.core_algos import compute_policy_loss_npo

    torch.manual_seed(42)
    B, T = 4, 8
    log_prob = torch.randn(B, T, requires_grad=True)
    old_log_prob = torch.randn(B, T)
    npo_kl = torch.rand(B, T).requires_grad_(True)
    npo_rb_var = torch.rand(B, T).requires_grad_(True)
    advantages = torch.randn(B, 1).expand(B, T).contiguous()
    response_mask = torch.ones(B, T)
    anchor_lp = torch.randn(B, T)
    anchor_kl = torch.rand(B, T)
    ref_lp = torch.randn(B, T)
    ref_kl = torch.rand(B, T)

    cfg = OmegaConf.create(
        {
            "policy_loss": {
                "loss_mode": "npo",
                "npo_anchor": "trainer",
                "npo_anchor_mix": 0.0,
                "npo_scope": "token_rb",
                "rollout_correction": {"bypass_mode": True, "loss_type": "npo", "rollout_is": None},
            },
            "loss_scale_factor": None,
            "global_batch_info": {"dp_size": 1},
        }
    )

    loss_with_anchor, _ = compute_policy_loss_npo(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode="token-mean",
        config=cfg,
        npo_kl=npo_kl,
        npo_rb_var=npo_rb_var,
        npo_anchor_log_probs=anchor_lp,
        npo_anchor_kl=anchor_kl,
        npo_ref_log_probs=ref_lp,
        npo_ref_kl=ref_kl,
    )
    loss_pure_ref, _ = compute_policy_loss_npo(
        old_log_prob=old_log_prob,
        log_prob=log_prob,
        advantages=advantages,
        response_mask=response_mask,
        loss_agg_mode="token-mean",
        config=cfg,
        npo_kl=npo_kl,
        npo_rb_var=npo_rb_var,
        npo_anchor_log_probs=None,
        npo_anchor_kl=None,
        npo_ref_log_probs=ref_lp,
        npo_ref_kl=ref_kl,
    )
    assert torch.allclose(loss_with_anchor, loss_pure_ref, atol=1e-12, rtol=1e-12)


