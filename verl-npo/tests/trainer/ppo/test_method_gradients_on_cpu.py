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
"""Logits gradients of the compared methods, against closed forms.

SC and NPO at the anchor have the gradient ``-(1/N) * A_i * (onehot(y_it) - mu~_it)``, where mu~ is
the sampler distribution on its recorded head and the trainer's tail rescaled to the sampler's tail
mass. TIS-SC additionally weights the score by the truncated importance ratio. Each test compares
the closed form with autograd through the function that training calls.
"""

import pytest
import torch
import torch.nn.functional as F

from verl.trainer.config import RolloutCorrectionConfig
from verl.trainer.ppo.core_algos import compute_policy_loss_bypass_mode, compute_policy_loss_npo
from verl.trainer.ppo.npo import npo_topk_tail_kl
from verl.trainer.ppo.score_centering import score_centering_correction, score_centering_weight_fn
from verl.workers.config import ActorConfig, PolicyLossConfig

VOCAB = 7


def batch(seed=2026):
    torch.manual_seed(seed)
    z = torch.randn(3, 4, VOCAB, dtype=torch.float64, requires_grad=True)
    mu = (z.detach() + 0.5 * torch.randn_like(z)).log_softmax(-1)
    actions = torch.tensor([[6, 0, 4, 3], [1, 5, 2, 0], [0, 0, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    advantage = torch.tensor([0.8, -0.5, 0.0], dtype=torch.float64)
    return z, mu, actions, mask, advantage


def sampler_tilde(z, log_mu, k):
    """mu~: the recorded head exactly; the tail is the trainer's tail rescaled to the sampler's tail mass."""
    pi, mu = z.detach().softmax(-1), log_mu.exp()
    head = torch.zeros_like(pi, dtype=torch.bool).scatter(-1, log_mu.topk(k, -1).indices, True)
    if k == VOCAB:
        return mu, head
    rho = (1 - (mu * head).sum(-1, keepdim=True)) / (1 - (pi * head).sum(-1, keepdim=True))
    return torch.where(head, mu, rho * pi), head


def centered_score_gradient(weight, z, log_mu, actions, mask, k):
    """-(1/N) * W_it * (onehot(y_it) - mu~_it), with N the number of valid response tokens."""
    centered = F.one_hot(actions, VOCAB) - sampler_tilde(z, log_mu, k)[0]
    return -(weight * mask / mask.sum())[..., None] * centered


def actor_config(loss_mode, correction):
    return ActorConfig(
        strategy="fsdp2",
        rollout_n=2,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(loss_mode=loss_mode, rollout_correction=correction),
    )


def score_centering_gradient(z, mu, actions, mask, advantage, k, rollout_is):
    correction = (
        RolloutCorrectionConfig.bypass_pg_sc()
        if rollout_is is None
        else RolloutCorrectionConfig.bypass_pg_token_tis_sc(threshold=2.0)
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
        actor_config("bypass_mode", correction),
        sc_correction=term.reshape(actions.shape),
    )
    return torch.autograd.grad(loss, z)[0]


def npo_gradient(z, anchor_z, mu, actions, mask, advantage, k):
    """Gradient of the NPO loss with the anchor statistics captured from ``anchor_z``."""
    ids = mu.topk(k, -1).indices.flatten(0, 1)
    head = mu.gather(-1, mu.topk(k, -1).indices).flatten(0, 1)
    kwargs = dict(sampled_ids=actions.flatten())
    with torch.no_grad():
        anchor = npo_topk_tail_kl(anchor_z.flatten(0, 1), ids, head, return_head_tail=True, **kwargs)
    out = npo_topk_tail_kl(
        z.flatten(0, 1),
        ids,
        head,
        anchor_head_log_probs=anchor["npo_head_log_probs"],
        anchor_tail_log_prob=anchor["npo_tail_log_prob"],
        **kwargs,
    )
    shape = actions.shape
    loss, _ = compute_policy_loss_npo(
        mu.gather(-1, actions[..., None]).squeeze(-1),
        out["npo_log_probs"].reshape(shape),
        advantage[:, None].expand(shape),
        mask,
        "token-mean",
        actor_config("npo", RolloutCorrectionConfig(bypass_mode=True, loss_type="npo", rollout_is=None, rollout_rs=None)),
        npo_kl=out["npo_kl"].reshape(shape),
        npo_sampler_log_normalizer=out["npo_sampler_log_normalizer"].reshape(shape),
        npo_ref_log_probs=anchor["npo_log_probs"].reshape(shape),
        npo_ref_kl=anchor["npo_kl"].reshape(shape),
        npo_rb_var=out["npo_rb_var"].reshape(shape),
    )
    return torch.autograd.grad(loss, z)[0]


@pytest.mark.parametrize("k", [3, VOCAB])
def test_score_centering(k):
    z, mu, actions, mask, advantage = batch()
    actual = score_centering_gradient(z, mu, actions, mask, advantage, k, None)
    expected = centered_score_gradient(advantage[:, None].expand(actions.shape), z, mu, actions, mask, k)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)  # production SC runs in FP32


@pytest.mark.parametrize("k", [3, VOCAB])
def test_truncated_importance_weights_with_score_centering(k):
    z, mu, actions, mask, advantage = batch()
    actual = score_centering_gradient(z, mu, actions, mask, advantage, k, "token")
    log_pi = z.log_softmax(-1)
    pi = log_pi.detach().exp()
    tilde, head = sampler_tilde(z, mu, k)
    # w = min(pi / mu~, 2), detached. On the tail pi / mu~ is the constant 1 / rho.
    w = (pi / tilde).clamp(max=2.0)

    def sampled(value):
        return value.gather(-1, actions[..., None]).squeeze(-1)

    w_sampled = (sampled(pi) / sampled(mu.exp())).clamp(max=2.0)  # the sampled token uses its recorded mu
    # -(A_i / N) * [w(y) * grad log pi(y) - sum_v mu~(v) * w(v) * grad log pi(v)]
    surrogate = w_sampled * sampled(log_pi) - (tilde * w * log_pi).sum(-1)
    oracle = -(advantage[:, None] * surrogate * mask).sum() / mask.sum()
    expected = torch.autograd.grad(oracle, z)[0]
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    assert (w < 2.0).any() and (w == 2.0).any() and head.any()


@pytest.mark.parametrize("k", [3, VOCAB])
def test_npo_at_the_anchor_is_the_centered_policy_gradient(k):
    """With the policy equal to the anchor the offset and the variance have no gradient."""
    z, mu, actions, mask, advantage = batch()
    actual = npo_gradient(z, z.detach().clone(), mu, actions, mask, advantage, k)
    expected = centered_score_gradient(advantage[:, None].expand(actions.shape), z, mu, actions, mask, k)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    # It coincides with score centering there, up to the precision of the SC path.
    sc = score_centering_gradient(z, mu, actions, mask, advantage, k, None)
    torch.testing.assert_close(actual, sc.double(), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("k", [3, VOCAB])
def test_npo_away_from_the_anchor_adds_the_gradient_of_the_variance(k):
    z, mu, actions, mask, advantage = batch()
    torch.manual_seed(7)
    anchor_z = z.detach() + 0.4 * torch.randn_like(z)
    actual = npo_gradient(z, anchor_z, mu, actions, mask, advantage, k)
    # Var_mu~(d) / 2 with d = log pi - log anchor on the head tokens and the tail bucket.
    ids = mu.topk(k, -1).indices
    outside = torch.ones(z.shape, dtype=torch.bool).scatter(-1, ids, False)
    q = mu.exp().gather(-1, ids)

    def partition(logits):
        p = logits.softmax(-1)
        head = p.gather(-1, ids)
        return head if k == VOCAB else torch.cat([head, (p * outside).sum(-1, keepdim=True)], -1)

    if k < VOCAB:
        q = torch.cat([q, 1 - q.sum(-1, keepdim=True)], -1)
    d = partition(z).log() - partition(anchor_z).log()
    variance = (q * (d - (q * d).sum(-1, keepdim=True)).square()).sum(-1)
    regulariser = torch.autograd.grad((variance / 2 * mask).sum() / mask.sum(), z)[0]
    expected = centered_score_gradient(advantage[:, None].expand(actions.shape), z, mu, actions, mask, k) + regulariser
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    assert regulariser.abs().max() > 1e-3


def test_sc_and_npo_scores_differ_when_the_trainer_tail_is_below_the_floor():
    # SC floors both tail masses at 1e-6, NPO computes the tail in log space.
    z = torch.tensor([[[0.0, -1.0, -20.0]]], dtype=torch.float64, requires_grad=True)
    mu = torch.tensor([[[0.65, 0.25, 0.10]]], dtype=torch.float64).log()
    actions, mask, advantage = torch.tensor([[0]]), torch.ones(1, 1, dtype=torch.bool), torch.ones(1)
    assert z.detach().softmax(-1)[0, 0, 2] < 1e-6
    exact = torch.tensor([[[-0.35, 0.25, 0.10]]], dtype=torch.float64)  # -(onehot(0) - mu), one tail token
    npo = npo_gradient(z, z.detach().clone(), mu, actions, mask, advantage, 2)
    torch.testing.assert_close(npo, exact, atol=1e-12, rtol=1e-12)
    sc = score_centering_gradient(z, mu, actions, mask, advantage, 2, None).double()
    assert (sc - exact).abs().max() > 0.09
    assert sc[0, 0, 2].abs() < 1e-3  # the sampler's tail mass 0.1 is no longer centered
