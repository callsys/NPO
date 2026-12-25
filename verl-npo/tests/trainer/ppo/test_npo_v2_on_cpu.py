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
"""BPO-v2: token-local squared residuals against independent oracles and an exhaustive tree."""

from dataclasses import replace

import pytest
import torch
from omegaconf import OmegaConf

from tests.trainer.ppo.test_npo_dual_anchor_on_cpu import run_dual
from tests.trainer.ppo.test_npo_residual_on_cpu import actor_config, residual_training_config
from tests.trainer.ppo.test_npo_trainer_anchor_on_cpu import centered_increment
from verl.utils.config import _validate_bpo_npo_config
from verl.workers.config import PolicyLossConfig


def v2_config(alpha=1.0, mode="token-mean", scope="token"):
    cfg = actor_config(mode)
    policy = replace(cfg.policy_loss, npo_anchor="trainer", npo_anchor_mix=alpha, npo_scope=scope)
    return replace(cfg, policy_loss=policy)


def example(seed=511):
    torch.manual_seed(seed)
    z = torch.randn(3, 4, 7, dtype=torch.float64, requires_grad=True)
    old, ref = [torch.randn_like(z, requires_grad=True) for _ in range(2)]
    mu = torch.randn_like(z).log_softmax(-1).requires_grad_()
    actions = torch.tensor([[6, 0, 4, 3], [1, 5, 2, 0], [0, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    advantage = torch.tensor([0.8, -0.5, 0.0], dtype=torch.float64, requires_grad=True)
    return z, old, ref, mu, actions, mask, advantage


@pytest.mark.parametrize("alpha", [1.0, 0.37, 0.0])
@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum"])
def test_v2_value_and_gradient_match_independent_token_oracle(alpha, k, mode):
    z, old, ref, mu, actions, mask, advantage = example()
    loss, metrics = run_dual(z, old, ref, mu, actions, mask, advantage, k, v2_config(alpha, mode=mode))
    h = centered_increment(z, old.detach(), mu.detach(), actions, k)
    b = centered_increment(old.detach(), ref.detach(), mu.detach(), actions, k)
    feedback = h + (1 - alpha) * b
    # Square FIRST, then sum over valid tokens; one global denominator.
    delta = (advantage.detach()[:, None] - feedback) * mask
    denom = mask.sum() if mode == "token-mean" else 2
    oracle = delta.square().sum() / 2 / denom
    torch.testing.assert_close(loss, oracle, atol=1e-12, rtol=1e-12)
    actual, *frozen = torch.autograd.grad(loss, (z, old, ref, mu, advantage), allow_unused=True)
    assert all(grad is None for grad in frozen)
    torch.testing.assert_close(actual, torch.autograd.grad(oracle, z)[0], atol=1e-12, rtol=1e-12)
    if k == 7:
        # Full vocabulary: -(A - feedback_t) * (onehot(y_t) - mu), each token with its OWN feedback.
        weight = (advantage.detach()[:, None] - feedback.detach()) * mask / denom
        score = torch.nn.functional.one_hot(actions, 7) - mu.detach().exp()
        torch.testing.assert_close(actual, -weight[..., None] * score, atol=1e-12, rtol=1e-12)
    assert metrics["actor/npo_token_H_mean"] == pytest.approx(h[mask].mean().item())
    assert metrics["actor/npo_token_residual_squared_mean"] == pytest.approx(delta[mask].square().mean().item())
    assert metrics["actor/npo_H_mean"] == pytest.approx((h * mask).sum(-1)[:2].mean().item())
    assert ("actor/npo_token_B_mean" in metrics) == (alpha < 1)
    assert "actor/npo_residual_mean" not in metrics


@pytest.mark.parametrize("k", [2, 7])
def test_v2_initial_feedback_is_zero_per_token_and_matches_sequence_scope(k):
    z, _, ref, mu, actions, mask, advantage = example()
    old = z.detach().clone()
    grads = []
    for scope in ("token", "sequence"):
        loss, metrics = run_dual(z, old, ref, mu, actions, mask, advantage, k, v2_config(scope=scope))
        grads.append(torch.autograd.grad(loss, z)[0])
        assert metrics["actor/npo_H_squared_mean"] == 0
    assert metrics["actor/npo_H_mean"] == 0
    # With zero feedback both scopes are the same score-centered policy gradient.
    torch.testing.assert_close(grads[0], grads[1], atol=1e-13, rtol=1e-13)
    assert grads[0].abs().max() > 1e-3


def test_v2_feedback_is_local_to_its_token():
    z, old, ref, mu, actions, mask, advantage = example()
    cfg = v2_config()
    base = torch.autograd.grad(run_dual(z, old, ref, mu, actions, mask, advantage, 7, cfg)[0], z)[0]
    moved = old.detach().clone()
    moved[0, 2] += torch.randn(7, dtype=torch.float64)
    # Changing one token's frozen anchor changes only that token's weight in v2 ...
    local = torch.autograd.grad(run_dual(z, moved, ref, mu, actions, mask, advantage, 7, cfg)[0], z)[0]
    changed = (local - base).abs().amax(-1) > 1e-9
    assert changed.nonzero().tolist() == [[0, 2]]
    # ... and every token weight of the same response in the sequence scope.
    cfg = v2_config(scope="sequence")
    base = torch.autograd.grad(run_dual(z, old, ref, mu, actions, mask, advantage, 7, cfg)[0], z)[0]
    shared = torch.autograd.grad(run_dual(z, moved, ref, mu, actions, mask, advantage, 7, cfg)[0], z)[0]
    changed = (shared - base).abs().amax(-1) > 1e-9
    assert changed.nonzero().tolist() == [[0, 0], [0, 1], [0, 2], [0, 3]]


def tree(seed=17):
    """Every trajectory of a two-step, three-token tree; token 0 at step one ends the response."""
    torch.manual_seed(seed)
    actions = torch.tensor([[0, 0]] + [[a, c] for a in (1, 2) for c in range(3)])
    mask = torch.tensor([[1, 0]] + [[1, 1]] * 6, dtype=torch.bool)
    # Prefix index: 0 is the prompt, 1 + a follows first token a. Row 1 is never visited.
    prefix = torch.stack([torch.zeros(7, dtype=torch.long), 1 + actions[:, 0]], -1)
    mu, pi0, ref = [torch.randn(4, 3, dtype=torch.float64).log_softmax(-1) for _ in range(3)]
    reward = torch.randn(7, dtype=torch.float64)
    first = mu[0].gather(0, actions[:, 0])
    second = mu[prefix[:, 1]].gather(-1, actions[:, 1:]).squeeze(-1)
    prob = (first + torch.where(mask[:, 1], second, 0.0)).exp()
    assert prob.sum().item() == pytest.approx(1.0)
    features = torch.randn(4, 3, 5, dtype=torch.float64)
    return actions, mask, prefix, mu, pi0, ref, reward, prob, features


def population(logits, cfg, data, weights=None):
    """Exact expectation over mu's trajectories of the per-trajectory loss."""
    actions, mask, prefix, mu, pi0, ref, reward, prob, _ = data
    advantage = reward - (prob * reward).sum()
    losses = [
        run_dual(
            logits[prefix[i : i + 1]],
            pi0[prefix[i : i + 1]],
            ref[prefix[i : i + 1]],
            mu[prefix[i : i + 1]],
            actions[i : i + 1],
            mask[i : i + 1],
            advantage[i : i + 1],
            3,
            cfg,
        )[0]
        for i in range(7)
    ]
    losses = torch.stack(losses)
    return (losses * (prob if weights is None else weights)).sum(), losses, advantage


@pytest.mark.parametrize("alpha", [1.0, 0.4])
def test_v2_and_sequence_scope_share_the_exact_population_gradient(alpha):
    data = tree()
    theta = torch.randn(5, dtype=torch.float64, requires_grad=True)
    logits = data[-1] @ theta  # shared parameters across every prefix
    token, token_each, advantage = population(logits, v2_config(alpha, "seq-mean-token-sum"), data)
    sequence, sequence_each, _ = population(logits, v2_config(alpha, "seq-mean-token-sum", "sequence"), data)
    grad_token = torch.autograd.grad(token, theta, retain_graph=True)[0]
    grad_sequence = torch.autograd.grad(sequence, theta, retain_graph=True)[0]
    assert grad_token.abs().max() > 1e-3
    torch.testing.assert_close(grad_token, grad_sequence, atol=1e-12, rtol=1e-12)
    # The objectives differ only by the parameter-free 1/2 * E[(T-1) * A^2].
    lengths, prob = data[1].sum(-1), data[-2]
    constant = 0.5 * (prob * (lengths - 1) * advantage.square()).sum()
    torch.testing.assert_close(token - sequence, constant, atol=1e-12, rtol=1e-12)
    # A single trajectory keeps its cross-token terms: equal only for length one.
    single = [
        torch.autograd.grad(each[i], theta, retain_graph=True)[0]
        for each in (token_each, sequence_each)
        for i in (0, 3)
    ]
    torch.testing.assert_close(single[0], single[2], atol=1e-13, rtol=1e-13)
    assert (single[1] - single[3]).abs().max() > 1e-3


@pytest.mark.parametrize("alpha", [1.0, 0.4])
def test_v2_local_pmd_solution_is_stationary_with_response_level_rewards(alpha):
    data = tree()
    actions, mask, prefix, mu, pi0, ref, reward, prob, _ = data
    # Exact token advantages under mu: Q(prompt, a) is the expected reward after a.
    q_second = torch.stack([reward[1:4], reward[4:7]])
    q_first = torch.cat([reward[:1], (mu[2:].exp() * q_second).sum(-1)])
    token_advantage = torch.zeros(4, 3, dtype=torch.float64)
    token_advantage[0] = q_first - (mu[0].exp() * q_first).sum()
    token_advantage[2:] = q_second - (mu[2:].exp() * q_second).sum(-1, keepdim=True)
    solution = alpha * pi0 + (1 - alpha) * ref + token_advantage
    logits = solution.clone().requires_grad_()
    token, _, _ = population(logits, v2_config(alpha, "seq-mean-token-sum"), data)
    # Response labels leave a parameter-free variance term, so the minimum is not zero ...
    assert token.item() > 1e-3
    assert torch.autograd.grad(token, logits)[0].abs().max() < 1e-13
    # ... while the summed residual vanishes on every trajectory at the same policy.
    sequence, _, _ = population(logits, v2_config(alpha, "seq-mean-token-sum", "sequence"), data)
    assert sequence.item() < 1e-28
    perturbed = (solution + 0.1 * torch.randn_like(solution)).requires_grad_()
    assert population(perturbed, v2_config(alpha, "seq-mean-token-sum"), data)[0] > token


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum"])
@pytest.mark.parametrize("alpha", [1.0, 0.37])
def test_v2_microbatch_loss_gradient_and_metrics_use_global_counts(mode, alpha):
    torch.manual_seed(710)
    z = torch.randn(3, 4, 5, dtype=torch.float64, requires_grad=True)
    old, ref = torch.randn_like(z), torch.randn_like(z)
    mu = torch.randn_like(z).log_softmax(-1)
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [1, 0, 0, 0]])
    actions = torch.tensor([[1, 2, 3, 4], [3, 1, 0, 0], [4, 0, 0, 0]])
    advantage = torch.tensor([0.3, 0.4, -0.7])
    info = {"dp_size": 1, "global_batch_size": 3, "batch_num_tokens": 7}
    cfg = replace(v2_config(alpha, mode=mode), global_batch_info=info)
    whole, metrics = run_dual(z, old, ref, mu, actions, mask, advantage, 3, cfg)
    parts, part_metrics = [], []
    for subset in (slice(0, 1), slice(1, 3)):
        loss, partial_metrics = run_dual(
            z[subset], old[subset], ref[subset], mu[subset], actions[subset], mask[subset], advantage[subset], 3, cfg
        )
        parts.append(loss)
        part_metrics.append(partial_metrics)
    torch.testing.assert_close(sum(parts), whole)
    torch.testing.assert_close(torch.autograd.grad(sum(parts), z)[0], torch.autograd.grad(whole, z)[0])
    for key in metrics:
        assert sum(part[key] for part in part_metrics) == pytest.approx(metrics[key], abs=1e-12)


def test_v2_masks_padding_before_arithmetic():
    z, old, ref, mu, actions, mask, advantage = example()
    cfg = v2_config(0.37)
    loss, _ = run_dual(z, old, ref, mu, actions, mask, advantage, 3, cfg)
    grad = torch.autograd.grad(loss, z)[0]
    assert grad[~mask].abs().max() == 0
    dirty_old, dirty_ref = old.detach().clone(), ref.detach().clone()
    dirty_old[~mask] = 1e30
    dirty_ref[~mask] = -1e30
    dirty, _ = run_dual(z, dirty_old, dirty_ref, mu, actions, mask, advantage, 3, cfg)
    torch.testing.assert_close(dirty, loss, atol=0, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(dirty, z)[0], grad, atol=0, rtol=0)


def test_v2_scope_guards():
    correction = actor_config().policy_loss.rollout_correction
    with pytest.raises(ValueError, match="npo_scope"):
        PolicyLossConfig(loss_mode="npo", npo_scope="response", rollout_correction=correction)
    with pytest.raises(ValueError, match="npo_anchor='trainer'"):
        PolicyLossConfig(loss_mode="npo", npo_scope="token", rollout_correction=correction)
    with pytest.raises(ValueError, match="loss_mode='npo'"):
        PolicyLossConfig(npo_scope="token")

    config = residual_training_config()
    OmegaConf.update(config, "actor_rollout_ref.actor.policy_loss.npo_scope", "token")
    with pytest.raises(ValueError, match="npo_anchor='trainer'"):
        _validate_bpo_npo_config(config)
    OmegaConf.update(config, "actor_rollout_ref.actor.policy_loss.npo_anchor", "trainer")
    _validate_bpo_npo_config(config)
    OmegaConf.update(config, "actor_rollout_ref.actor.policy_loss.npo_scope", "prefix")
    with pytest.raises(ValueError, match="npo_scope"):
        _validate_bpo_npo_config(config)
