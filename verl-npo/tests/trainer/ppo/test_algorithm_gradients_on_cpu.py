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
"""Check the production losses against the gradient table of docs/algo/algorithm_gradients.md.

Every algorithm's logits gradient is ``-(1/N) * W_it * (onehot(y_it) - mu~_it)`` (TIS + SC
additionally weights the score). Each test below writes ``W`` exactly as the document's table
does and compares it with autograd through the function that training actually calls.
"""

from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

from tests.trainer.ppo.test_npo_dual_anchor_on_cpu import run_dual
from tests.trainer.ppo.test_npo_residual_on_cpu import actor_config
from tests.trainer.ppo.test_npo_trainer_anchor_on_cpu import centered_increment
from verl.trainer.config import RolloutCorrectionConfig
from verl.trainer.ppo.core_algos import compute_policy_loss_bypass_mode
from verl.trainer.ppo.score_centering import score_centering_correction, score_centering_weight_fn
from verl.workers.config import ActorConfig, PolicyLossConfig

ALPHA, VOCAB = 0.4, 7


def batch(seed=2026):
    torch.manual_seed(seed)
    z = torch.randn(3, 4, VOCAB, dtype=torch.float64, requires_grad=True)
    old, ref = z.detach() + 0.3 * torch.randn_like(z), torch.randn_like(z)
    mu = (z.detach() + 0.5 * torch.randn_like(z)).log_softmax(-1)
    actions = torch.tensor([[6, 0, 4, 3], [1, 5, 2, 0], [0, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    advantage = torch.tensor([0.8, -0.5, 0.0], dtype=torch.float64)
    return z, old, ref, mu, actions, mask, advantage


def sampler_tilde(z, log_mu, k):
    """mu~: the recorded head exactly; the tail is the trainer's tail rescaled to the sampler's tail mass."""
    pi, mu = z.detach().softmax(-1), log_mu.exp()
    head = torch.zeros_like(pi, dtype=torch.bool).scatter(-1, log_mu.topk(k, -1).indices, True)
    if k == VOCAB:
        return mu, head
    rho = (1 - (mu * head).sum(-1, keepdim=True)) / (1 - (pi * head).sum(-1, keepdim=True))
    return torch.where(head, mu, rho * pi), head


def table_gradient(weight, z, log_mu, actions, mask, k):
    """-(1/N) * W_it * (onehot(y_it) - mu~_it), with N the number of valid response tokens."""
    centered = F.one_hot(actions, VOCAB) - sampler_tilde(z, log_mu, k)[0]
    return -(weight * mask / mask.sum())[..., None] * centered


def npo_gradient(z, old, ref, mu, actions, mask, advantage, k, anchor, scope, alpha):
    cfg = actor_config()
    cfg = replace(
        cfg, policy_loss=replace(cfg.policy_loss, npo_anchor=anchor, npo_scope=scope, npo_anchor_mix=alpha)
    )
    loss, _ = run_dual(z, old, ref, mu, actions, mask, advantage, k, cfg)
    return torch.autograd.grad(loss, z)[0]


def score_centering_gradient(z, mu, actions, mask, advantage, k, rollout_is):
    correction = (
        RolloutCorrectionConfig.bypass_pg_sc()
        if rollout_is is None
        else RolloutCorrectionConfig.bypass_pg_token_tis_sc(threshold=2.0)
    )
    cfg = ActorConfig(
        strategy="fsdp2",
        rollout_n=2,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(loss_mode="bypass_mode", rollout_correction=correction),
    )
    log_pi = z.log_softmax(-1)
    ids = mu.topk(k, -1).indices
    term, _, _ = score_centering_correction(
        log_pi.gather(-1, ids).flatten(0, 1),
        mu.gather(-1, ids).flatten(0, 1),
        score_centering_weight_fn(rollout_is, 2.0),
    )
    loss, _ = compute_policy_loss_bypass_mode(
        mu.gather(-1, actions[..., None]).squeeze(-1),
        log_pi.gather(-1, actions[..., None]).squeeze(-1),
        advantage[:, None].expand(actions.shape),
        mask,
        "token-mean",
        cfg,
        sc_correction=term.reshape(actions.shape),
    )
    return torch.autograd.grad(loss, z)[0]


@pytest.mark.parametrize("k", [3, VOCAB])
def test_sc_row(k):
    z, _, _, mu, actions, mask, advantage = batch()
    actual = score_centering_gradient(z, mu, actions, mask, advantage, k, None)
    # W_it = A_i
    expected = table_gradient(advantage[:, None].expand(actions.shape), z, mu, actions, mask, k)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)  # production SC runs in FP32


@pytest.mark.parametrize("k", [3, VOCAB])
def test_tis_sc_row(k):
    z, _, _, mu, actions, mask, advantage = batch()
    actual = score_centering_gradient(z, mu, actions, mask, advantage, k, "token")
    log_pi = z.log_softmax(-1)
    pi = log_pi.detach().exp()
    tilde, head = sampler_tilde(z, mu, k)
    # w = min(pi / mu~, 2), detached. On the tail pi / mu~ is the constant 1 / rho.
    w = (pi / tilde).clamp(max=2.0)
    sampled = lambda value: value.gather(-1, actions[..., None]).squeeze(-1)
    w_sampled = (sampled(pi) / sampled(mu.exp())).clamp(max=2.0)  # the sampled token uses its recorded mu
    # -(A_i / N) * [w(y) * grad log pi(y) - sum_v mu~(v) * w(v) * grad log pi(v)]
    surrogate = w_sampled * sampled(log_pi) - (tilde * w * log_pi).sum(-1)
    oracle = -(advantage[:, None] * surrogate * mask).sum() / mask.sum()
    expected = torch.autograd.grad(oracle, z)[0]
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    assert (w < 2.0).any() and (w == 2.0).any() and head.any()


@pytest.mark.parametrize("k", [3, VOCAB])
@pytest.mark.parametrize(
    "anchor,scope,alpha",
    [
        ("sampler", "sequence", 1.0),  # BPO (with mismatch)
        ("trainer", "sequence", 1.0),  # BPO (mismatch solved)
        ("trainer", "token", 1.0),  # BPO-v2 (mismatch solved)
        ("trainer", "token", ALPHA),  # BPO-v2 with alpha
        ("trainer", "sequence", ALPHA),  # documented combination of R01 + R02
    ],
)
def test_npo_rows(k, anchor, scope, alpha):
    z, old, ref, mu, actions, mask, advantage = batch()
    actual = npo_gradient(z, old, ref, mu, actions, mask, advantage, k, anchor, scope, alpha)
    local = mu if anchor == "sampler" else old
    # h_it = C_mu[log(pi / q)](y_it), b_it = C_mu[log(q / r)](y_it); q is the local anchor.
    h = centered_increment(z.detach(), local, mu, actions, k) * mask
    b = centered_increment(local, ref, mu, actions, k) * mask
    feedback = h + (1 - alpha) * b
    if scope == "sequence":
        feedback = feedback.sum(-1, keepdim=True).expand_as(h)  # one shared sum_k per response
    # W_it = A_i - feedback
    weight = advantage[:, None] - feedback
    expected = table_gradient(weight, z, mu, actions, mask, k)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("k", [3, VOCAB])
def test_trainer_anchor_rows_reduce_to_sc_before_the_first_update(k):
    z, _, ref, mu, actions, mask, advantage = batch()
    sc = score_centering_gradient(z, mu, actions, mask, advantage, k, None)
    for scope in ("sequence", "token"):
        bpo = npo_gradient(z, z.detach().clone(), ref, mu, actions, mask, advantage, k, "trainer", scope, 1.0)
        torch.testing.assert_close(bpo, sc.double(), atol=2e-6, rtol=2e-6)
    # The sampler anchor keeps the initial sampler/trainer mismatch as feedback.
    sampler = npo_gradient(z, z.detach().clone(), ref, mu, actions, mask, advantage, k, "sampler", "sequence", 1.0)
    assert (sampler - sc).abs().max() > 1e-3


def test_sc_and_npo_scores_diverge_when_the_trainer_tail_is_below_the_floor():
    # The documented numerical boundary: SC floors both tail masses at 1e-6, BPO does not.
    z = torch.tensor([[[0.0, -1.0, -20.0]]], dtype=torch.float64, requires_grad=True)
    mu = torch.tensor([[[0.65, 0.25, 0.10]]], dtype=torch.float64).log()
    actions, mask, advantage = torch.tensor([[0]]), torch.ones(1, 1, dtype=torch.bool), torch.ones(1)
    assert z.detach().softmax(-1)[0, 0, 2] < 1e-6
    exact = torch.tensor([[[-0.35, 0.25, 0.10]]], dtype=torch.float64)  # -(onehot(0) - mu), one tail token
    # Trainer anchor at pi = pi0: zero feedback, so this is BPO's centered score alone.
    bpo = npo_gradient(z, z.detach().clone(), z.detach(), mu, actions, mask, advantage, 2, "trainer", "token", 1.0)
    torch.testing.assert_close(bpo, exact, atol=1e-12, rtol=1e-12)
    sc = score_centering_gradient(z, mu, actions, mask, advantage, 2, None).double()
    assert (sc - exact).abs().max() > 0.09
    assert sc[0, 0, 2].abs() < 1e-3  # the sampler's tail mass 0.1 is no longer centered
