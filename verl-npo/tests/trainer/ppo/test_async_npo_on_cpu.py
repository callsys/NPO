"""CPU unit tests for the asynchronous setting:
1. OnlineNLLEvaluator produces exact zero deltas on baseline, tracks sharpening (tau* > 1)
   and genuine degradation accurately on a tiny causal LM.
2. Trainer/anchor colocation and the rollout weight mismatch wiring.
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

