"""The general-text NLL evaluation and the FP4 quantisation of the rollout weights."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from verl.utils.general_nll import GeneralNLLEvaluator
from verl.workers.config.actor import PolicyLossConfig


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache: bool = False):
        return SimpleNamespace(logits=self.head(self.emb(input_ids)))


def test_general_nll_is_the_mean_over_domains_of_document_means():
    torch.manual_seed(0)
    model = _TinyLM(vocab=24, hidden=12)
    items = [
        {"domain": "wikitext", "sample_id": f"w{i}", "input_ids": [(i + t) % 24 for t in range(20)], "loss_start": 1}
        for i in range(4)
    ] + [
        {"domain": "code", "sample_id": f"c{i}", "input_ids": [(3 * i + t) % 24 for t in range(9 + i)], "loss_start": 3}
        for i in range(3)
    ]

    def oracle():
        by_domain = {}
        for it in items:
            ids = torch.tensor(it["input_ids"])
            logits = model(ids[None]).logits[0]
            start = it["loss_start"] - 1  # the first scored target is the token at position loss_start
            nll = nn.functional.cross_entropy(logits[start:-1], ids[start + 1 :])
            by_domain.setdefault(it["domain"], []).append(nll.item())
        return sum(sum(v) / len(v) for v in by_domain.values()) / len(by_domain)

    evaluator = GeneralNLLEvaluator(tokenizer=None, items=items)
    first = evaluator.evaluate(model, device="cpu")
    assert math.isclose(first["val/ood_nll_raw"], oracle(), abs_tol=1e-5)
    assert first["val/ood_delta_nll"] == 0.0 and first["val/ood_num_domains"] == 2.0
    assert first["val/ood_num_tokens"] == 4 * 19 + sum(9 + i - 3 for i in range(3))
    assert math.isclose(first["val/ood_ppl_raw"], math.exp(first["val/ood_nll_raw"]), rel_tol=1e-3)
    assert model.training  # the mode of the module is restored

    with torch.no_grad():
        model.head.weight.add_(0.3 * torch.randn_like(model.head.weight))
    second = evaluator.evaluate(model, device="cpu")
    assert math.isclose(second["val/ood_nll_raw"], oracle(), abs_tol=1e-5)
    # The difference is to the first evaluation of the run.
    assert math.isclose(second["val/ood_delta_nll"], second["val/ood_nll_raw"] - first["val/ood_nll_raw"], abs_tol=2e-6)


@pytest.mark.parametrize("loss_mode,use_kl_loss", [("npo", False), ("vanilla", False), ("vanilla", True)])
def test_only_npo_puts_the_anchor_into_the_actor_worker(loss_mode, use_kl_loss):
    """NPO: one worker holds policy and anchor. A KL reference of another method keeps verl's own worker."""
    from pathlib import Path

    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra

    from verl.trainer.ppo.utils import Role
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    GlobalHydra.instance().clear()
    config_dir = Path(__file__).resolve().parents[3] / "verl/trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                f"actor_rollout_ref.actor.policy_loss.loss_mode={loss_mode}",
                f"actor_rollout_ref.actor.use_kl_loss={use_kl_loss}",
            ],
        )
    # Separate trainer and rollout nodes, as in trainer_mode=separate_async without hybrid replicas.
    trainer = SimpleNamespace(config=config, _enable_hybrid_replicas=False)
    with patch("verl.trainer.ppo.v1.trainer_base.ResourcePoolManager"), patch("verl.trainer.ppo.v1.trainer_base.ray"):
        PPOTrainer._init_resource_pool_mgr(trainer)
    assert str(Role.ActorRef) == "actor_ref"
    assert (Role.ActorRef in trainer.role_worker_mapping) == (loss_mode == "npo")
    assert (Role.Actor in trainer.role_worker_mapping) == (loss_mode != "npo")
    assert (Role.RefPolicy in trainer.role_worker_mapping) == use_kl_loss


def _manager_calls(quant, total, test_freq):
    """Calls of the rollout checkpoint manager per step, through the hooks in the order of fit()."""
    from omegaconf import OmegaConf

    from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync as Trainer

    calls = []

    class Manager:
        def update_weights(self, global_steps, clean=False):
            calls.append(f"{'clean' if clean else 'sampler'}({global_steps})")
            return {}

        def wait_for_weight_update(self):
            calls.append("wait")

        def set_train_paused_replicas(self, paused):
            calls.append("pause" if paused else "resume")

    trainer = SimpleNamespace(
        config=OmegaConf.create({"actor_rollout_ref": {"rollout": {"sampler_weight_quant": quant}}}),
        hybrid_rollout_config=SimpleNamespace(enable_switch=False),
        prev_step_profile=False,
        standalone_checkpoint_manager=Manager(),
        total_training_steps=total,
        timing_raw={},
        current_mode=None,
    )
    trainer._rollout_weights_quantized = lambda: Trainer._rollout_weights_quantized(trainer)
    steps = {}
    for step in range(1, total + 1):
        trainer.global_steps = step
        calls.clear()
        Trainer.on_step_end(trainer)
        if test_freq > 0 and (step >= total or step % test_freq == 0):  # the condition of fit()
            Trainer.on_validate_begin(trainer)
            calls.append("validate")
            Trainer.on_validate_end(trainer)
        steps[step] = list(calls)
    return steps


def test_weights_on_the_rollout_servers_around_a_validation():
    """FP4 copy after every step; trainer weights for a validation, with training rollouts paused.

    The copy of step k is published before the validation of step k, so that training rollouts can
    sample from it until the pause. After the last step nothing samples for training any more.
    """
    steps = _manager_calls("fp4", total=6, test_freq=2)
    for step in (1, 3, 5):
        assert steps[step] == [f"sampler({step})"]
    for step in (2, 4):
        assert steps[step] == [
            f"sampler({step})", "wait", "pause", f"clean({step})", "wait", "validate", f"sampler({step})", "wait",
            "resume",
        ]
    assert steps[6] == ["wait", "pause", "clean(6)", "wait", "validate", "resume"]
    # the last step is validated also when it is not a multiple of the frequency
    assert _manager_calls("fp4", total=5, test_freq=2)[5] == ["wait", "pause", "clean(5)", "wait", "validate", "resume"]
    assert _manager_calls("fp4", total=1, test_freq=1)[1] == ["wait", "pause", "clean(1)", "wait", "validate", "resume"]
    # no validation: the last step publishes nothing
    assert _manager_calls("fp4", total=2, test_freq=-1) == {1: ["sampler(1)"], 2: []}
    # without quantisation the servers already hold the trainer weights (verl's own schedule)
    assert _manager_calls("none", total=2, test_freq=1) == {
        1: ["sampler(1)", "wait", "pause", "validate", "resume"],
        2: ["sampler(2)", "wait", "pause", "validate", "resume"],
    }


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
