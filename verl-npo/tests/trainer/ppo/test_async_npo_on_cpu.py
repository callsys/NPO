"""CPU unit tests for the asynchronous setting:
1. OnlineNLLEvaluator produces exact zero deltas on baseline, tracks sharpening (tau* > 1)
   and genuine degradation accurately on a tiny causal LM.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from integrations.azure.recipes.general_nll.online_nll import OnlineNLLEvaluator
from verl.workers.config.actor import PolicyLossConfig


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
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


def test_actor_and_anchor_share_one_worker_role():
    from verl.trainer.ppo.utils import Role

    assert str(Role.ActorRef) == "actor_ref"


def test_rollout_weights_are_quantised_to_fp4_and_validation_gets_the_trainer_weights():
    from verl.workers.config import RolloutConfig
    from verl.workers.rollout.sampler_quantization import SamplerQuantization, quantize_fp4

    torch.manual_seed(0)
    weights = {
        "layers.0.q_proj.weight": torch.randn(6, 300),
        "embed_tokens.weight": torch.randn(9, 16),
        "layers.0.norm.weight": torch.randn(16),
        "step": torch.tensor([3]),
    }
    quantization = SamplerQuantization("fp4", 128)
    sent = dict(quantization.weights(weights.items(), 1))
    # Embeddings, normalisation and integer tensors are passed through untouched.
    for name in ("embed_tokens.weight", "layers.0.norm.weight", "step"):
        assert sent[name] is weights[name]
    w, q = weights["layers.0.q_proj.weight"], sent["layers.0.q_proj.weight"]
    assert q.shape == w.shape and q.dtype == w.dtype and not torch.equal(q, w)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    for start in range(0, 300, 128):  # groups of 128 along the last dimension; the last group has 44 weights
        group, original = q[:, start : start + 128], w[:, start : start + 128]
        scale = original.abs().amax(-1, keepdim=True) / 6
        codes = (group / scale).abs()
        nearest = levels[(codes[..., None] - levels).abs().argmin(-1)]
        torch.testing.assert_close(codes, nearest, atol=1e-5, rtol=0)
        # Each weight is rounded to the nearest representable level of its group.
        expected = levels[((original / scale).abs()[..., None] - levels).abs().argmin(-1)] * original.sign() * scale
        torch.testing.assert_close(group, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(q, quantize_fp4("layers.0.q_proj.weight", w, 128))
    # The trainer's tensors are never modified, and validation receives them unchanged.
    clean = dict(quantization.weights(weights.items(), 1, clean=True))
    assert all(clean[name] is weights[name] for name in weights)
    assert dict(quantization.weights(weights.items(), None))["layers.0.q_proj.weight"] is w  # repeats the last kind
    off = SamplerQuantization()
    assert not off.enabled and dict(off.weights(weights.items(), 1))["layers.0.q_proj.weight"] is w
    with pytest.raises(ValueError):
        SamplerQuantization("int4")
    with pytest.raises(ValueError):
        RolloutConfig(name="hf", sampler_weight_quant="fp4")
