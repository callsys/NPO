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
"""R01 trainer-anchor values, gradients, initialization and frozen rollout cache."""

from dataclasses import replace
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from tests.trainer.ppo.test_npo_residual_on_cpu import actor_config, residual_training_config
from verl.trainer.ppo.npo import npo_topk_tail_kl, validate_npo_anchor_model
from verl.trainer.ppo.core_algos import compute_policy_loss_npo
from verl.utils.config import _validate_bpo_npo_config
from verl.workers.config import PolicyLossConfig


def anchor_config(mode="token-mean"):
    config = actor_config(mode)
    return replace(config, policy_loss=replace(config.policy_loss, npo_anchor="trainer"))


def statistics(z, log_mu, actions, k):
    ids = log_mu.topk(k, -1).indices
    return npo_topk_tail_kl(
        z.flatten(0, 1),
        ids.flatten(0, 1),
        log_mu.gather(-1, ids).flatten(0, 1),
        sampled_ids=actions.flatten(),
        chunk_size=2,
    )


def run_loss(z, old_z, log_mu, actions, mask, advantage, k, mode="token-mean", config=None):
    current = statistics(z, log_mu, actions, k)
    old = statistics(old_z, log_mu, actions, k)
    shape = actions.shape
    return compute_policy_loss_npo(
        log_mu.gather(-1, actions[..., None]).squeeze(-1),
        current["npo_log_probs"].reshape(shape),
        advantage[:, None].expand(shape),
        mask,
        loss_agg_mode=mode,
        config=config or anchor_config(mode=mode),
        npo_kl=current["npo_kl"].reshape(shape),
        npo_sampler_log_normalizer=current["npo_sampler_log_normalizer"].reshape(shape),
        npo_anchor_log_probs=old["npo_log_probs"].reshape(shape),
        npo_anchor_kl=old["npo_kl"].reshape(shape),
    )


def centered_increment(z, old, log_mu, actions, k):
    # Independent categorical oracle: form the log-ratio first, then take its
    # expectation under mu. A tail category is a ratio of total tail masses.
    lp, lp0 = z.log_softmax(-1), old.log_softmax(-1)
    ids = log_mu.topk(k, -1).indices
    ratio = lp - lp0
    mean = (log_mu.gather(-1, ids).exp() * ratio.gather(-1, ids)).sum(-1)
    if k < z.shape[-1]:
        outside = torch.ones_like(z, dtype=torch.bool).scatter(-1, ids, False)
        tail = (log_mu.exp() * outside).sum(-1)
        tail_ratio = lp.masked_fill(~outside, -torch.inf).logsumexp(-1)
        tail_ratio = tail_ratio - lp0.masked_fill(~outside, -torch.inf).logsumexp(-1)
        mean = mean + tail * tail_ratio
    return ratio.gather(-1, actions[..., None]).squeeze(-1) - mean


@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum"])
def test_r01_matches_independent_centered_ratio_oracle(k, mode):
    torch.manual_seed(73)
    z = torch.randn(3, 4, 7, dtype=torch.float64, requires_grad=True)
    old = torch.randn_like(z, requires_grad=True)
    mu = torch.randn_like(z).log_softmax(-1).requires_grad_()
    actions = torch.tensor([[6, 0, 4, 3], [1, 5, 2, 0], [0, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    advantage = torch.tensor([0.8, -0.5, 0.0], dtype=torch.float64, requires_grad=True)
    loss, _ = run_loss(z, old, mu, actions, mask, advantage, k, mode)
    h = (centered_increment(z, old.detach(), mu.detach(), actions, k) * mask).sum(-1)
    oracle = ((advantage.detach() - h)[:2].square() / 2).sum() / (mask.sum() if mode == "token-mean" else 2)
    torch.testing.assert_close(loss, oracle, atol=1e-12, rtol=1e-12)
    actual, old_grad, mu_grad, advantage_grad = torch.autograd.grad(loss, (z, old, mu, advantage), allow_unused=True)
    torch.testing.assert_close(actual, torch.autograd.grad(oracle, z)[0], atol=1e-12, rtol=1e-12)
    assert old_grad is None and mu_grad is None and advantage_grad is None


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [2, 7])
@pytest.mark.parametrize("zero_advantage", [False, True])
def test_initial_h_is_exactly_zero_despite_sampler_mismatch(dtype, k, zero_advantage):
    torch.manual_seed(74)
    z = torch.randn(2, 4, 7, dtype=dtype, requires_grad=True)
    mu = torch.randn(2, 4, 7, dtype=torch.float64).log_softmax(-1)
    actions = torch.tensor([[6, 0, 3, 2], [4, 1, 5, 6]])
    mask = torch.ones_like(actions, dtype=torch.bool)
    advantage = torch.tensor([0.0, 0.0] if zero_advantage else [0.7, -0.3])
    loss, metrics = run_loss(z, z.detach(), mu, actions, mask, advantage, k)
    assert metrics["actor/npo_H_squared_mean"] == 0
    assert metrics["actor/npo_feedback_abs_mean"] == 0
    grad = torch.autograd.grad(loss, z)[0]
    if zero_advantage:
        assert loss.item() == 0 and grad.count_nonzero() == 0
    else:
        out = statistics(z, mu, actions, k)
        h_sc = (out["npo_log_probs"] + out["npo_kl"]).reshape(actions.shape).sum(-1)
        sc = -(advantage * h_sc).sum() / mask.sum()
        torch.testing.assert_close(grad, torch.autograd.grad(sc, z)[0], atol=0, rtol=0)


def test_no_mismatch_recovers_original_npo():
    torch.manual_seed(75)
    old = torch.randn(2, 3, 7, dtype=torch.float64)
    z = torch.randn_like(old, requires_grad=True)
    mu = old.log_softmax(-1)
    actions = torch.tensor([[0, 1, 2], [3, 4, 5]])
    mask, advantage = torch.ones_like(actions), torch.tensor([0.5, -0.8])
    for k in (3, 7):
        actual, _ = run_loss(z, old, mu, actions, mask, advantage, k)
        original, _ = run_loss(z, old, mu, actions, mask, advantage, k, config=actor_config())
        torch.testing.assert_close(actual, original, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(
            torch.autograd.grad(actual, z, retain_graph=True)[0],
            torch.autograd.grad(original, z, retain_graph=True)[0],
            atol=1e-12,
            rtol=1e-12,
        )


def test_trainer_anchor_pmd_solution_has_zero_residual():
    # Exact one-step population with mu != pi_old; value uses mu, anchor uses pi_old.
    mu = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    pi0 = torch.tensor([0.6, 0.3, 0.1], dtype=torch.float64)
    rewards = torch.tensor([-1.0, 0.4, 1.0], dtype=torch.float64)
    advantage = rewards - (mu * rewards).sum()
    old = pi0.log().expand(3, 1, 3)
    z = (pi0.log() + advantage).expand(3, 1, 3).clone().requires_grad_()
    loss, _ = run_loss(z, old, mu.log().expand_as(z), torch.arange(3)[:, None], torch.ones(3, 1), advantage, 3)
    assert loss.item() < 1e-28
    assert torch.autograd.grad(loss, z)[0].abs().max() < 1e-13


def test_frozen_anchor_microbatch_additivity_and_post_update_feedback():
    torch.manual_seed(76)
    old = torch.randn(2, 3, 5, dtype=torch.float64)
    z = (old + 0.2 * torch.randn_like(old)).requires_grad_()
    mu = torch.randn_like(old).log_softmax(-1)
    actions, mask = torch.tensor([[0, 3, 4], [4, 1, 2]]), torch.tensor([[1, 1, 1], [1, 0, 0]])
    advantage = torch.tensor([0.5, -0.25])
    config = anchor_config()
    config.global_batch_info.update(dp_size=1, global_batch_size=2, batch_num_tokens=4)
    whole, metrics = run_loss(z, old, mu, actions, mask, advantage, 2, config=config)
    assert metrics["actor/npo_H_squared_mean"] > 0
    parts = [
        run_loss(
            z[i : i + 1],
            old[i : i + 1],
            mu[i : i + 1],
            actions[i : i + 1],
            mask[i : i + 1],
            advantage[i : i + 1],
            2,
            config=config,
        )[0]
        for i in range(2)
    ]
    torch.testing.assert_close(sum(parts), whole)
    torch.testing.assert_close(
        torch.autograd.grad(sum(parts), z, retain_graph=True)[0], torch.autograd.grad(whole, z)[0]
    )


@pytest.mark.parametrize("missing", ["npo_anchor_log_probs", "npo_anchor_kl"])
def test_missing_or_nonfinite_cache_fails_but_masked_padding_is_safe(missing):
    lp = torch.tensor([[-0.2, float("nan")]], requires_grad=True)
    kl = torch.tensor([[0.1, float("nan")]], requires_grad=True)
    kwargs = dict(
        old_log_prob=lp.detach(),
        log_prob=lp,
        advantages=torch.ones_like(lp),
        response_mask=torch.tensor([[1, 0]]),
        config=anchor_config(),
        npo_kl=kl,
        npo_anchor_log_probs=lp.detach(),
        npo_anchor_kl=kl.detach(),
    )
    loss, metrics = compute_policy_loss_npo(**kwargs)
    assert metrics["actor/npo_H_mean"] == 0
    assert torch.isfinite(torch.autograd.grad(loss, lp)[0]).all()
    with pytest.raises(ValueError, match="requires matching"):
        compute_policy_loss_npo(**{**kwargs, missing: None})
    with pytest.raises(ValueError, match="nonfinite"):
        compute_policy_loss_npo(**{**kwargs, missing: torch.full_like(lp, float("nan"))})
    zero_loss, _ = compute_policy_loss_npo(**{**kwargs, "response_mask": torch.zeros_like(lp)})
    assert zero_loss.item() == 0


@pytest.mark.parametrize("mode", ["colocate_async", "separate_async"])
def test_anchor_rejects_async_lifecycle(mode):
    config = residual_training_config()
    OmegaConf.update(config, "actor_rollout_ref.actor.policy_loss.npo_anchor", "trainer", force_add=True)
    _validate_bpo_npo_config(config)
    OmegaConf.update(config, "trainer.v1.trainer_mode", mode, force_add=True)
    with pytest.raises(ValueError, match="trainer_mode=sync"):
        _validate_bpo_npo_config(config)


def test_anchor_config_and_dropout_guards():
    with pytest.raises(ValueError, match="npo_anchor"):
        PolicyLossConfig(npo_anchor="typo")
    with pytest.raises(ValueError, match="loss_mode"):
        PolicyLossConfig(npo_anchor="trainer")
    validate_npo_anchor_model(torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Dropout(0)))
    with pytest.raises(ValueError, match="zero dropout"):
        validate_npo_anchor_model(torch.nn.Dropout(0.1))
    module = torch.nn.Linear(2, 3)
    module.attention_dropout = 0.1
    with pytest.raises(ValueError, match="attention_dropout"):
        validate_npo_anchor_model(module)


def test_v1_anchor_is_captured_once_per_rollout_preserving_sampler_and_fp64(monkeypatch):
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer, tq

    def nested(values):
        return torch.nested.as_nested_tensor([torch.tensor(values, dtype=torch.float64)], layout=torch.jagged)

    stored = TensorDict({"rollout_log_probs": nested([-9.0, -8.0]), "response_mask": nested([1, 1])}, batch_size=[1])
    batch = tq.KVBatchMeta(keys=["sample"], tags=[{"seq_len": 4}], partition_id="train")
    batch.extra_info["temperature"] = 42  # Temporary inference metadata must be restored.
    original_meta = dict(batch.extra_info)
    config = residual_training_config()
    OmegaConf.update(config, "actor_rollout_ref.actor.policy_loss.npo_anchor", "trainer", force_add=True)
    OmegaConf.update(config, "actor_rollout_ref.actor.ppo_max_token_len_per_gpu", 24576, force_add=True)
    OmegaConf.update(config, "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu", 1, force_add=True)
    OmegaConf.update(config, "actor_rollout_ref.rollout.temperature", 1.0, force_add=True)
    trainer = SimpleNamespace(config=config)
    trainer._compute_npo_anchor = MethodType(PPOTrainer._compute_npo_anchor, trainer)
    trainer._compute_old_log_prob = MethodType(PPOTrainer._compute_old_log_prob, trainer)
    calls = []

    def forward(meta):
        assert meta.extra_info["npo_capture_anchor"] and meta.extra_info["npo"]
        assert not meta.extra_info["compute_loss"] and not meta.extra_info["calculate_entropy"]
        assert meta.extra_info["max_token_len_per_gpu"] == 24576 and meta.extra_info["temperature"] == 1
        calls.append(len(calls))
        stored["npo_anchor_log_probs"] = nested([-1, -2 - len(calls), -3, -4])
        stored["npo_anchor_kl"] = nested([0.1, 0.2, 0.3, 0.4])
        return meta

    trainer.actor_rollout_wg = SimpleNamespace(compute_log_prob=Mock(side_effect=forward))
    monkeypatch.setattr(tq, "kv_batch_get", lambda **kw: stored.select(*kw["select_fields"]).clone())
    monkeypatch.setattr(tq, "kv_batch_put", lambda **kw: stored.update(kw["fields"]))
    for step in (1, 2):
        metrics = {}
        assert trainer._compute_old_log_prob(batch, metrics) is batch
        assert trainer.actor_rollout_wg.compute_log_prob.call_count == step
        torch.testing.assert_close(stored["old_log_probs"].values(), stored["rollout_log_probs"].values())
        assert stored["npo_anchor_log_probs"].values()[1] == -2 - step
        assert metrics["actor/npo_anchor_kl"] == pytest.approx(0.25)
        assert batch.extra_info == original_meta
    trainer.actor_rollout_wg.compute_log_prob.side_effect = RuntimeError("forward failed")
    with pytest.raises(RuntimeError, match="forward failed"):
        trainer._compute_old_log_prob(batch, {})
    assert batch.extra_info == original_meta
