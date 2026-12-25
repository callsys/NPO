# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""R02 independent categorical oracles, boundaries and reference lifecycle."""

from dataclasses import replace
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from tests.trainer.ppo.test_npo_residual_on_cpu import actor_config, residual_training_config
from tests.trainer.ppo.test_npo_trainer_anchor_on_cpu import centered_increment, statistics
from verl.trainer.ppo.core_algos import compute_policy_loss_npo
from verl.trainer.ppo.utils import need_reference_policy
from verl.utils.config import _validate_bpo_npo_config
from verl.workers.config import PolicyLossConfig


def dual_config(alpha=0.37, anchor="sampler", mode="token-mean"):
    cfg = actor_config(mode)
    return replace(cfg, policy_loss=replace(cfg.policy_loss, npo_anchor_mix=alpha, npo_anchor=anchor))


def run_dual(z, old, ref, mu, actions, mask, advantage, k, cfg):
    current, anchor, reference = [statistics(p, mu, actions, k) for p in (z, old, ref)]
    shape = actions.shape
    return compute_policy_loss_npo(
        mu.gather(-1, actions[..., None]).squeeze(-1),
        current["npo_log_probs"].reshape(shape),
        advantage[:, None].expand(shape),
        mask,
        loss_agg_mode=cfg.loss_agg_mode,
        config=cfg,
        npo_kl=current["npo_kl"].reshape(shape),
        npo_sampler_log_normalizer=current["npo_sampler_log_normalizer"].reshape(shape),
        npo_anchor_log_probs=anchor["npo_log_probs"].reshape(shape),
        npo_anchor_kl=anchor["npo_kl"].reshape(shape),
        npo_ref_log_probs=reference["npo_log_probs"].reshape(shape),
        npo_ref_kl=reference["npo_kl"].reshape(shape),
    )


@pytest.mark.parametrize("anchor", ["sampler", "trainer"])
@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum"])
def test_r02_value_and_gradient_match_independent_centered_ratios(anchor, k, mode):
    torch.manual_seed(411)
    z = torch.randn(3, 4, 7, dtype=torch.float64, requires_grad=True)
    old, ref = [torch.randn_like(z, requires_grad=True) for _ in range(2)]
    mu = torch.randn_like(z).log_softmax(-1).requires_grad_()
    actions = torch.tensor([[6, 0, 4, 3], [1, 5, 2, 0], [0, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    advantage = torch.tensor([0.8, -0.5, 0.0], dtype=torch.float64, requires_grad=True)
    cfg = dual_config(anchor=anchor, mode=mode)
    loss, metrics = run_dual(z, old, ref, mu, actions, mask, advantage, k, cfg)
    local = mu.detach() if anchor == "sampler" else old.detach()
    h = (centered_increment(z, local, mu.detach(), actions, k) * mask).sum(-1)
    b = (centered_increment(local, ref.detach(), mu.detach(), actions, k) * mask).sum(-1)
    delta = advantage.detach() - h - 0.63 * b
    denom = mask.sum() if mode == "token-mean" else 2
    oracle = delta[:2].square().sum() / 2 / denom
    torch.testing.assert_close(loss, oracle, atol=1e-12, rtol=1e-12)
    actual, *frozen = torch.autograd.grad(loss, (z, old, ref, mu, advantage), allow_unused=True)
    assert all(grad is None for grad in frozen)
    torch.testing.assert_close(actual, torch.autograd.grad(oracle, z)[0], atol=1e-12, rtol=1e-12)
    assert metrics["actor/npo_B_mean"] == pytest.approx(b[:2].mean().item())
    assert metrics["actor/npo_reference_feedback_abs_mean"] == pytest.approx((0.63 * b[:2].abs()).mean().item())


@pytest.mark.parametrize("alpha", [0.0, 0.37, 1.0])
def test_generalized_geometric_anchor_solution_has_zero_residual(alpha):
    mu = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    ref = torch.tensor([0.6, 0.1, 0.3], dtype=torch.float64)
    reward = torch.tensor([-1.0, 0.4, 1.0], dtype=torch.float64)
    advantage = reward - (mu * reward).sum()
    z = (alpha * mu.log() + (1 - alpha) * ref.log() + advantage).requires_grad_()
    expand = lambda value: value[None, None].expand(3, 1, 3)
    loss, _ = run_dual(
        expand(z),
        expand(mu.log()),
        expand(ref.log()),
        expand(mu.log()),
        torch.arange(3)[:, None],
        torch.ones(3, 1),
        advantage,
        3,
        dual_config(alpha=alpha),
    )
    assert loss.item() < 1e-28
    assert torch.autograd.grad(loss, z)[0].abs().max() < 1e-13


@pytest.mark.parametrize("anchor", ["sampler", "trainer"])
def test_alpha_one_ignores_reference_and_equal_local_reference_removes_alpha(anchor):
    torch.manual_seed(73)
    z = torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True)
    mu = torch.randn_like(z).log_softmax(-1)
    old = mu if anchor == "sampler" else torch.randn_like(z)
    actions = torch.tensor([[4, 0, 1], [3, 1, 2]])
    mask, advantage = torch.ones(2, 3), torch.tensor([0.7, -0.7])
    cfg = dual_config(alpha=1, anchor=anchor)
    base, _ = run_dual(z, old, torch.randn_like(z), mu, actions, mask, advantage, 3, cfg)
    equal, _ = run_dual(z, old, old, mu, actions, mask, advantage, 3, dual_config(anchor=anchor))
    torch.testing.assert_close(base, equal, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(base, z)[0], torch.autograd.grad(equal, z)[0])
    # alpha=1 must not require, inspect or differentiate the reference cache.
    lp = torch.tensor([[-0.2]], requires_grad=True)
    kwargs = dict(
        old_log_prob=lp.detach(),
        log_prob=lp,
        advantages=torch.ones_like(lp),
        response_mask=torch.ones_like(lp),
        config=dual_config(alpha=1),
        npo_kl=lp * 0,
    )
    baseline, _ = compute_policy_loss_npo(**kwargs)
    ignored, _ = compute_policy_loss_npo(**kwargs, npo_ref_log_probs=torch.tensor(float("nan")))
    torch.testing.assert_close(baseline, ignored, atol=0, rtol=0)


@pytest.mark.parametrize("missing", ["npo_ref_log_probs", "npo_ref_kl"])
def test_reference_required_and_padding_masked_before_arithmetic(missing):
    lp = torch.tensor([[-0.2, float("nan")]], requires_grad=True)
    kl = torch.tensor([[0.1, float("nan")]], requires_grad=True)
    kwargs = dict(
        old_log_prob=lp.detach(),
        log_prob=lp,
        advantages=torch.ones_like(lp),
        response_mask=torch.tensor([[1, 0]]),
        config=dual_config(),
        npo_kl=kl,
        npo_ref_log_probs=lp.detach(),
        npo_ref_kl=kl.detach(),
    )
    loss, _ = compute_policy_loss_npo(**kwargs)
    assert torch.isfinite(torch.autograd.grad(loss, lp)[0]).all()
    with pytest.raises(ValueError, match="requires matching"):
        compute_policy_loss_npo(**{**kwargs, missing: None})
    with pytest.raises(ValueError, match="nonfinite"):
        compute_policy_loss_npo(**{**kwargs, missing: torch.full_like(lp, float("nan"))})
    zero, _ = compute_policy_loss_npo(**{**kwargs, "response_mask": torch.zeros_like(lp)})
    assert zero.item() == 0


def training_config(alpha=0.37):
    cfg = residual_training_config()
    for key, value in {
        "actor_rollout_ref.actor.policy_loss.npo_anchor_mix": alpha,
        "actor_rollout_ref.actor.use_kl_loss": False,
        "actor_rollout_ref.ref.strategy": "fsdp2",
        "actor_rollout_ref.rollout.temperature": 1.0,
    }.items():
        OmegaConf.update(cfg, key, value, force_add=True)
    return cfg


@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
def test_reference_allocation_is_required_only_for_nonzero_reference_weight(alpha):
    cfg = training_config(alpha)
    _validate_bpo_npo_config(cfg)
    assert need_reference_policy(cfg) == (alpha < 1)


@pytest.mark.parametrize("alpha", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_alpha_rejected_at_config_boundaries(alpha):
    with pytest.raises(ValueError, match="npo_anchor_mix"):
        PolicyLossConfig(loss_mode="npo", npo_anchor_mix=alpha)
    with pytest.raises(ValueError, match="npo_anchor_mix"):
        _validate_bpo_npo_config(training_config(alpha))


@pytest.mark.parametrize(
    "key,value",
    [
        ("trainer.v1.trainer_mode", "colocate_async"),
        ("actor_rollout_ref.actor.policy_loss.loss_mode", "vanilla"),
        ("actor_rollout_ref.model.lora.rank", 16),
        ("actor_rollout_ref.model.lora_rank", 16),
        ("actor_rollout_ref.model.lora_adapter_path", "/adapter"),
        ("actor_rollout_ref.ref.strategy", "megatron"),
        ("actor_rollout_ref.ref.use_fused_kernels", True),
        ("actor_rollout_ref.ref.fsdp_config.pad_to_length", True),
    ],
)
def test_dual_anchor_rejects_unsupported_paths(key, value):
    cfg = training_config()
    OmegaConf.update(cfg, key, value, force_add=True)
    with pytest.raises(ValueError):
        _validate_bpo_npo_config(cfg)


def test_reference_forward_caches_fp64_once_and_restores_metadata(monkeypatch):
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer, tq

    def nested(values, dtype=torch.float64):
        return torch.nested.as_nested_tensor([torch.tensor(values, dtype=dtype)], layout=torch.jagged)

    stored = TensorDict({"response_mask": nested([1, 1])}, batch_size=[1])
    batch = tq.KVBatchMeta(keys=["sample"], tags=[{"seq_len": 4}], partition_id="train")
    batch.extra_info["temperature"] = 42
    original_meta = dict(batch.extra_info)
    trainer = SimpleNamespace(config=training_config(), ref_in_actor=False)
    trainer._compute_ref_log_prob = MethodType(PPOTrainer._compute_ref_log_prob, trainer)

    def forward(meta):
        assert meta.extra_info["npo_capture_reference"] and meta.extra_info["npo"]
        assert not meta.extra_info["compute_loss"] and not meta.extra_info["calculate_entropy"]
        assert meta.extra_info["temperature"] == 1
        stored["npo_ref_log_probs"] = nested([-1, -2, -3, -4])
        stored["npo_ref_kl"] = nested([0.1, 0.2, 0.3, 0.4])
        return meta

    trainer.ref_policy_wg = SimpleNamespace(compute_ref_log_prob=Mock(side_effect=forward))
    monkeypatch.setattr(tq, "kv_batch_get", lambda **kw: stored.select(*kw["select_fields"]).clone())
    monkeypatch.setattr(tq, "kv_batch_put", lambda **kw: stored.update(kw["fields"]))
    metrics = {}
    for step in (1, 2):
        assert trainer._compute_ref_log_prob(batch, metrics) is batch
        assert trainer.ref_policy_wg.compute_ref_log_prob.call_count == step
        assert stored["npo_ref_log_probs"].values().numel() == 4
        torch.testing.assert_close(stored["ref_log_prob"].values(), torch.tensor([-2.0, -3.0], dtype=torch.float64))
        assert metrics["actor/npo_ref_kl"] == pytest.approx(0.25)
        assert batch.extra_info == original_meta
    trainer.ref_policy_wg.compute_ref_log_prob.side_effect = RuntimeError("reference failed")
    with pytest.raises(RuntimeError, match="reference failed"):
        trainer._compute_ref_log_prob(batch, {})
    assert batch.extra_info == original_meta


@pytest.mark.parametrize("alpha", [0.37, 1.0])
def test_reference_worker_installs_capture_hook_and_is_not_loaded_from_actor_checkpoint(monkeypatch, alpha):
    from verl.trainer.ppo.npo import npo_ppo_loss
    from verl.workers import engine_workers
    from verl.workers.config import FSDPActorConfig

    cfg = OmegaConf.create(
        {
            "model": {"path": "/frozen-initial-model", "use_remove_padding": True},
            "actor": {"ppo_mini_batch_size": 2, "policy_loss": {"loss_mode": "npo", "npo_anchor_mix": alpha}},
            "ref": {"log_prob_use_dynamic_bsz": True, "log_prob_max_token_len_per_gpu": 128},
        }
    )
    actor_cfg = dual_config(alpha=alpha)
    model_cfg = OmegaConf.create(dict(cfg.model))
    ref_cfg = FSDPActorConfig(rollout_n=2, use_dynamic_bsz=True)

    def convert(value):
        if value is cfg.model:
            return model_cfg
        return ref_cfg if value is cfg.ref else actor_cfg

    monkeypatch.setattr(engine_workers, "omega_conf_to_dataclass", convert)
    monkeypatch.setattr(engine_workers, "TrainingWorkerConfig", SimpleNamespace)
    monkeypatch.setattr(engine_workers, "aggressive_empty_cache", lambda **kw: None)

    class Reference:
        def __init__(self, config):
            self.config = config
            self.loss_fn = None
            self.load_checkpoint = Mock()

        def reset(self):
            assert self.config.model_config.path == "/frozen-initial-model"
            assert self.config.engine_config.infer_max_token_len_per_gpu == 128

        def set_loss_fn(self, fn):
            self.loss_fn = fn

        def get_dispatch_collect(self):
            return {}

    worker = SimpleNamespace(config=cfg, role="ref", ref_worker_cls=Reference, set_dispatch_collect=lambda **kw: None)
    engine_workers.ActorRolloutRefWorker.init_model(worker)
    if alpha < 1:
        assert worker.ref.loss_fn.func is npo_ppo_loss
        assert worker.ref.loss_fn.keywords["config"] is actor_cfg
    else:
        assert worker.ref.loss_fn is None
    worker.role = "actor_rollout_ref"
    worker.actor = SimpleNamespace(load_checkpoint=Mock())
    engine_workers.ActorRolloutRefWorker.load_checkpoint(worker, "/actor-step-10")
    worker.actor.load_checkpoint.assert_called_once_with("/actor-step-10", None, False)
    worker.ref.load_checkpoint.assert_not_called()


def test_rounded_sampler_normalizer_is_shared_by_h_and_b():
    from verl.trainer.ppo.npo import npo_topk_tail_kl

    mu = torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.float64)
    recorded = mu.log() + 2e-6  # A provider mass excess within the accepted tolerance.
    z = torch.tensor([[0.1, -0.3, 0.5]], dtype=torch.float64, requires_grad=True)
    ref = torch.tensor([[-0.4, 0.7, 0.2]], dtype=torch.float64)
    ids, sampled = torch.arange(3)[None], torch.tensor([1])
    current, frozen = [npo_topk_tail_kl(p, ids, recorded, sampled_ids=sampled) for p in (z, ref)]
    loss, _ = compute_policy_loss_npo(
        recorded[:, 1:2],
        current["npo_log_probs"][:, None],
        torch.ones(1, 1),
        torch.ones(1, 1),
        config=dual_config(),
        npo_kl=current["npo_kl"][:, None],
        npo_sampler_log_normalizer=current["npo_sampler_log_normalizer"][:, None],
        npo_ref_log_probs=frozen["npo_log_probs"][:, None],
        npo_ref_kl=frozen["npo_kl"][:, None],
    )
    # Full support: log-normalizers cancel, giving centered logits directly.
    ratio = z - mu.log()
    h = ratio[:, 1] - (mu * ratio).sum(-1)
    fixed = mu.log() - ref
    b = fixed[:, 1] - (mu * fixed).sum(-1)
    oracle = (1.0 - h - 0.63 * b).square().sum() / 2
    torch.testing.assert_close(loss, oracle, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(torch.autograd.grad(loss, z)[0], torch.autograd.grad(oracle, z)[0])


def test_dual_anchor_microbatch_loss_gradient_and_metrics_use_global_counts():
    torch.manual_seed(710)
    z = torch.randn(3, 4, 5, dtype=torch.float64, requires_grad=True)
    mu = torch.randn_like(z).log_softmax(-1)
    ref = torch.randn_like(z)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]])
    actions = torch.tensor([[1, 2, 3, 4], [3, 1, 0, 0], [4, 0, 0, 0]])
    advantage = torch.tensor([0.3, 0.4, -0.7])
    cfg = replace(dual_config(), global_batch_info={"dp_size": 1, "global_batch_size": 3, "batch_num_tokens": 7})
    whole, metrics = run_dual(z, mu, ref, mu, actions, mask, advantage, 3, cfg)
    parts, part_metrics = [], []
    for subset in (slice(0, 1), slice(1, 3)):
        loss, partial_metrics = run_dual(
            z[subset], mu[subset], ref[subset], mu[subset], actions[subset], mask[subset], advantage[subset], 3, cfg
        )
        parts.append(loss)
        part_metrics.append(partial_metrics)
    torch.testing.assert_close(sum(parts), whole)
    torch.testing.assert_close(torch.autograd.grad(sum(parts), z)[0], torch.autograd.grad(whole, z)[0])
    for key in metrics:
        assert sum(part[key] for part in part_metrics) == pytest.approx(metrics[key], abs=1e-12)
