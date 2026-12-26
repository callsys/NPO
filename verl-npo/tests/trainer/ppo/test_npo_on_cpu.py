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
"""Independent value/gradient oracles for the NPO loss and its statistics."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.core_algos import compute_policy_loss_npo
from verl.trainer.ppo.npo import npo_ppo_loss, npo_topk_tail_kl
from verl.trainer.ppo.score_centering import pad_rollout_topk
from verl.utils import tensordict_utils as tu
from verl.workers.config import ActorConfig, PolicyLossConfig
from verl.workers.utils.padding import left_right_2_no_padding


def actor_config(loss_agg_mode="token-mean"):
    return ActorConfig(
        strategy="fsdp2",
        rollout_n=2,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode=loss_agg_mode,
        policy_loss=PolicyLossConfig(
            loss_mode="npo",
            rollout_correction=RolloutCorrectionConfig(bypass_mode=True, loss_type="npo", rollout_is=None, rollout_rs=None),
        ),
    )


def partition(z, mu, ids):
    """Dense probabilities of the policy and the sampler on the head tokens plus one tail bucket."""
    pi = z.softmax(-1)
    outside = torch.ones_like(pi, dtype=torch.bool).scatter(-1, ids, False)
    p = pi.gather(-1, ids)
    q = mu.gather(-1, ids)
    if ids.shape[-1] < z.shape[-1]:
        p = torch.cat([p, (pi * outside).sum(-1, keepdim=True)], -1)
        q = torch.cat([q, (mu * outside).sum(-1, keepdim=True)], -1)
    return p, q


def coarse_oracle(z, mu, ids):
    """Independent partition from dense probabilities; used only on moderate FP64 logits."""
    p, q = partition(z, mu, ids)
    return torch.distributions.kl_divergence(
        torch.distributions.Categorical(probs=q), torch.distributions.Categorical(probs=p)
    )


def variance_oracle(z, anchor_z, mu, ids):
    """Var over the sampler partition of log pi - log anchor."""
    p, q = partition(z, mu, ids)
    anchor, _ = partition(anchor_z, mu, ids)
    d = p.log() - anchor.log()
    return (q * (d - (q * d).sum(-1, keepdim=True)).square()).sum(-1)


def loss_inputs(seed=9, dtype=torch.float64):
    torch.manual_seed(seed)
    lp = torch.randn(4, 5, dtype=dtype, requires_grad=True)
    kl = torch.rand(4, 5, dtype=dtype).requires_grad_()
    rb = torch.rand(4, 5, dtype=dtype).requires_grad_()
    ref_lp = torch.randn(4, 5, dtype=torch.float64)
    ref_kl = torch.rand(4, 5, dtype=torch.float64)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    A = torch.tensor([1.0, -1.0, 0.4, 0.0], dtype=dtype)[:, None].expand_as(lp)
    return lp, kl, rb, ref_lp, ref_kl, mask, A


def npo_loss(lp, kl, rb, ref_lp, ref_kl, mask, A, config=None, **kwargs):
    return compute_policy_loss_npo(
        lp.detach(),
        lp,
        A,
        mask,
        config=config or actor_config(kwargs.get("loss_agg_mode", "token-mean")),
        npo_kl=kl,
        npo_ref_log_probs=ref_lp,
        npo_ref_kl=ref_kl,
        npo_rb_var=rb,
        **kwargs,
    )


@pytest.mark.parametrize("k", [1, 4, 9])
@pytest.mark.parametrize("chunk_size", [1, 4])
def test_kl_matches_independent_categorical_value_and_gradient(k, chunk_size):
    torch.manual_seed(12)
    z = torch.randn(7, 9, dtype=torch.float64, requires_grad=True)
    log_mu = torch.randn_like(z).log_softmax(-1).requires_grad_()
    ids = log_mu.topk(k, -1).indices
    output = npo_topk_tail_kl(z, ids, log_mu.gather(-1, ids), chunk_size=chunk_size)
    oracle = coarse_oracle(z, log_mu.detach().exp(), ids)
    torch.testing.assert_close(output["npo_kl"], oracle, atol=1e-12, rtol=1e-12)
    weight = torch.linspace(-1, 2, 7, dtype=torch.float64)
    actual_grad, mu_grad = torch.autograd.grad((output["npo_kl"] * weight).sum(), (z, log_mu), allow_unused=True)
    expected_grad = torch.autograd.grad((oracle * weight).sum(), z)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)
    assert mu_grad is None


@pytest.mark.parametrize("k", [1, 4, 9])
@pytest.mark.parametrize("chunk_size", [1, 4])
def test_variance_matches_independent_partition_value_and_gradient(k, chunk_size):
    torch.manual_seed(14)
    z = torch.randn(7, 9, dtype=torch.float64, requires_grad=True)
    anchor_z = torch.randn(7, 9, dtype=torch.float64)
    log_mu = torch.randn_like(z).log_softmax(-1)
    ids = log_mu.topk(k, -1).indices
    head = log_mu.gather(-1, ids)
    with torch.no_grad():
        anchor = npo_topk_tail_kl(anchor_z, ids, head, chunk_size=chunk_size, return_head_tail=True)
    assert "npo_rb_var" not in anchor
    torch.testing.assert_close(anchor["npo_kl"], coarse_oracle(anchor_z, log_mu.exp(), ids), atol=1e-12, rtol=1e-12)
    output = npo_topk_tail_kl(
        z,
        ids,
        head,
        chunk_size=chunk_size,
        anchor_head_log_probs=anchor["npo_head_log_probs"],
        anchor_tail_log_prob=anchor["npo_tail_log_prob"],
    )
    oracle = variance_oracle(z, anchor_z, log_mu.exp(), ids)
    torch.testing.assert_close(output["npo_rb_var"], oracle, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(output["npo_kl"], coarse_oracle(z, log_mu.exp(), ids), atol=1e-12, rtol=1e-12)
    weight = torch.linspace(-1, 2, 7, dtype=torch.float64)
    actual = torch.autograd.grad((output["npo_rb_var"] * weight).sum(), z)[0]
    expected = torch.autograd.grad((oracle * weight).sum(), z)[0]
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    # The variance vanishes exactly when the policy is the anchor.
    same = npo_topk_tail_kl(
        anchor_z,
        ids,
        head,
        anchor_head_log_probs=anchor["npo_head_log_probs"],
        anchor_tail_log_prob=anchor["npo_tail_log_prob"],
    )
    assert same["npo_rb_var"].abs().max() < 1e-24


def test_loss_matches_oracle_and_gradient():
    lp, kl, rb, ref_lp, ref_kl, mask, A = loss_inputs()
    loss, metrics = npo_loss(lp, kl, rb, ref_lp, ref_kl, mask, A)
    h = lp - ref_lp + kl - ref_kl
    denominator = mask.sum()
    oracle = ((-A * h + rb / 2) * mask).sum() / denominator
    torch.testing.assert_close(loss, oracle, atol=1e-12, rtol=1e-12)
    actual = torch.autograd.grad(loss, (lp, kl, rb), retain_graph=True)
    expected = torch.autograd.grad(oracle, (lp, kl, rb))
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual[0], -A * mask / denominator, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(actual[2], mask.double() / denominator / 2, atol=1e-12, rtol=1e-12)
    # Response-level diagnostics do not shrink when the loss uses the token mean.
    offset = (h.detach() * mask).sum(-1)[:3]
    tokens = h.detach()[mask]
    assert metrics["actor/npo_B_mean"] == pytest.approx(offset.mean().item())
    assert metrics["actor/npo_B_squared_mean"] == pytest.approx(offset.square().mean().item())
    assert metrics["actor/npo_token_B_mean"] == pytest.approx(tokens.mean().item())
    assert metrics["actor/npo_token_B_squared_mean"] == pytest.approx(tokens.square().mean().item())
    assert metrics["actor/npo_token_feedback_abs_mean"] == pytest.approx(tokens.abs().mean().item())
    assert metrics["actor/npo_token_rb_var_mean"] == pytest.approx(rb.detach()[mask].mean().item())
    assert metrics["actor/npo_advantage_abs_mean"] == pytest.approx(0.8)


def test_policy_equal_to_anchor_gives_the_policy_gradient():
    """At theta = phi the offset and the variance vanish, leaving -A * grad log pi."""
    torch.manual_seed(8)
    mu = torch.randn(2, 3, 7, dtype=torch.float64).softmax(-1)
    actions = torch.tensor([[0, 1, 2], [3, 4, 5]])
    z = torch.randn_like(mu).requires_grad_()
    ids = torch.arange(7).expand(6, 7)
    kwargs = dict(sampled_ids=actions.flatten())
    with torch.no_grad():
        anchor = npo_topk_tail_kl(z.reshape(6, 7), ids, mu.log().reshape(6, 7), return_head_tail=True, **kwargs)
    out = npo_topk_tail_kl(
        z.reshape(6, 7),
        ids,
        mu.log().reshape(6, 7),
        anchor_head_log_probs=anchor["npo_head_log_probs"],
        anchor_tail_log_prob=anchor["npo_tail_log_prob"],
        **kwargs,
    )
    lp = out["npo_log_probs"].reshape(2, 3)
    A = torch.tensor([[1.0], [-0.5]], dtype=torch.float64).expand(2, 3)
    loss, metrics = compute_policy_loss_npo(
        lp.detach(),
        lp,
        A,
        torch.ones_like(lp),
        config=actor_config(),
        npo_kl=out["npo_kl"].reshape(2, 3),
        npo_ref_log_probs=anchor["npo_log_probs"].reshape(2, 3),
        npo_ref_kl=anchor["npo_kl"].reshape(2, 3),
        npo_rb_var=out["npo_rb_var"].reshape(2, 3),
    )
    assert abs(loss.item()) < 1e-14 and abs(metrics["actor/npo_B_mean"]) < 1e-14
    pi = z.softmax(-1)
    # d/dz of -A * (log pi(a) + KL(mu || pi)) = -A * (onehot(a) - mu); the variance has zero gradient here.
    expected = -A[:, :, None] * (torch.nn.functional.one_hot(actions, 7) - mu) / 6
    torch.testing.assert_close(torch.autograd.grad(loss, z)[0], expected, atol=1e-12, rtol=1e-12)
    assert pi.requires_grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_tiny_student_tail_is_not_floored_or_lost_to_subtraction(dtype):
    z = torch.tensor([[40.0, 0.0, -1.0]], dtype=dtype, requires_grad=True)
    log_mu = torch.tensor([[0.6]], dtype=torch.float64).log()
    ids = torch.tensor([[0]])
    out = npo_topk_tail_kl(z, ids, log_mu)
    # exp(log-softmax(head)) rounds to exactly 1 in FP32, but the real tail is nonzero.
    assert z.float().softmax(-1)[0, 0] == 1
    assert 0 < out["npo_train_tail_mass"].item() < 1e-16
    oracle_z = z.detach().double().requires_grad_()
    # The probability-domain oracle loses the tiny complement too; build its tail explicitly.
    lp = oracle_z.log_softmax(-1)
    expected = 0.6 * (torch.tensor(0.6).double().log() - lp[:, 0]) + 0.4 * (
        torch.tensor(0.4).double().log() - lp[:, 1:].logsumexp(-1)
    )
    torch.testing.assert_close(out["npo_kl"], expected, atol=2e-6, rtol=2e-6)
    actual_grad = torch.autograd.grad(out["npo_kl"].sum(), z)[0]
    expected_grad = torch.autograd.grad(expected.sum(), oracle_z)[0]
    torch.testing.assert_close(actual_grad.float(), expected_grad.float(), atol=2e-3, rtol=5e-3)


def test_complete_sampler_support_does_not_renormalize_current_policy():
    z = torch.tensor([[1.0, 0.1, 2.0, -0.5]], dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([[0, 1]])
    recorded = torch.tensor([[0.7, 0.3]], dtype=torch.float64).log() + 1e-7
    out = npo_topk_tail_kl(z, ids, recorded, torch.tensor([True]))
    lp = z.log_softmax(-1)
    expected = (torch.tensor([0.7, 0.3]) * (torch.tensor([0.7, 0.3]).log() - lp[0, :2])).sum()
    torch.testing.assert_close(out["npo_kl"][0], expected, atol=1e-7, rtol=1e-7)
    assert out["npo_sampler_tail_mass"].item() == 0
    torch.testing.assert_close(
        out["npo_sampler_log_normalizer"], torch.tensor([1e-7], dtype=torch.float64), atol=1e-15, rtol=1e-8
    )
    assert out["npo_train_tail_mass"].item() > 0.5


def test_sampler_zero_probability_categories_and_empty_input():
    z = torch.tensor([[0.0, -2.0, 1.0]], dtype=torch.float64, requires_grad=True)
    out = npo_topk_tail_kl(z, torch.tensor([[0, 1, 2]]), torch.tensor([[0.0, -torch.inf, -torch.inf]]))
    torch.testing.assert_close(out["npo_kl"], -z.log_softmax(-1)[:, 0])
    assert torch.isfinite(torch.autograd.grad(out["npo_kl"].sum(), z)[0]).all()
    empty = npo_topk_tail_kl(z[:0], torch.empty(0, 2, dtype=torch.long), torch.empty(0, 2))
    assert empty["npo_kl"].numel() == 0


@pytest.mark.parametrize("bad", ["duplicates", "mass", "coverage", "nan", "id", "anchor_shape", "half_anchor"])
def test_malformed_sampler_heads_fail(bad):
    ids = torch.tensor([[0, 1]])
    log_mu = torch.tensor([[0.6, 0.3]]).log()
    complete = torch.tensor([False])
    kwargs = {}
    if bad == "duplicates":
        ids[0, 1] = 0
    if bad == "mass":
        log_mu = torch.tensor([[0.8, 0.8]]).log()
    if bad == "coverage":
        complete[0] = True
    if bad == "nan":
        log_mu[0, 0] = torch.nan
    if bad == "id":
        ids[0, 0] = 4
    if bad == "anchor_shape":
        kwargs = dict(anchor_head_log_probs=torch.zeros(1, 3), anchor_tail_log_prob=torch.zeros(1))
    if bad == "half_anchor":
        kwargs = dict(anchor_head_log_probs=torch.zeros(1, 2))
    with pytest.raises(ValueError):
        npo_topk_tail_kl(torch.zeros(1, 3), ids, log_mu, complete, **kwargs)


def test_padding_is_sanitized_before_loss_arithmetic():
    lp = torch.full((2, 3), torch.nan, requires_grad=True)
    kl = torch.full_like(lp, torch.inf, requires_grad=True)
    rb = torch.full_like(lp, torch.nan, requires_grad=True)
    loss, metrics = npo_loss(lp, kl, rb, lp.detach().double(), kl.detach().double(), torch.zeros_like(lp), lp.detach())
    loss.backward()
    assert loss.item() == 0
    assert not torch.count_nonzero(lp.grad) and not torch.count_nonzero(kl.grad) and not torch.count_nonzero(rb.grad)
    assert all(v == 0 for v in metrics.values())


def test_loss_and_metrics_are_invariant_to_microbatch_and_data_parallel_split():
    mode = "token-mean"
    lp, kl, rb, ref_lp, ref_kl, mask, A = loss_inputs()
    config = actor_config(loss_agg_mode=mode)
    config.global_batch_info.update(dp_size=1, global_batch_size=3, batch_num_tokens=10)
    full, full_metrics = npo_loss(lp, kl, rb, ref_lp, ref_kl, mask, A, config=config, loss_agg_mode=mode)
    parts, part_metrics = [], []
    for i in range(4):
        local = actor_config(loss_agg_mode=mode)
        local.global_batch_info.update(dp_size=2, global_batch_size=3, batch_num_tokens=10)
        row = slice(i, i + 1)
        loss, metrics = npo_loss(
            lp[row], kl[row], rb[row], ref_lp[row], ref_kl[row], mask[row], A[row], config=local, loss_agg_mode=mode
        )
        parts.append(loss / 2)
        part_metrics.append(metrics)
    torch.testing.assert_close(sum(parts), full)
    torch.testing.assert_close(torch.autograd.grad(sum(parts), lp)[0], torch.autograd.grad(full, lp)[0])
    for key in full_metrics:
        assert sum(m[key] / 2 for m in part_metrics) == pytest.approx(full_metrics[key])


def test_token_mean_requires_global_tokens_for_data_parallel():
    config = actor_config()
    config.global_batch_info.update(dp_size=2, global_batch_size=3)
    lp, kl, rb, ref_lp, ref_kl, mask, A = loss_inputs()
    with pytest.raises(ValueError, match="batch_num_tokens"):
        npo_loss(lp, kl, rb, ref_lp, ref_kl, mask, A, config=config)


@pytest.mark.parametrize(
    "bad",
    [
        "detached_kl",
        "detached_variance",
        "missing_variance",
        "missing_anchor",
        "token_advantage",
        "token_average_inside_response",
        "response_average",
        "nonfinite",
        "importance_weights",
    ],
)
def test_loss_rejects_silent_algorithm_changes(bad):
    lp, kl, rb, ref_lp, ref_kl, mask, A = loss_inputs()
    A = A.clone()
    kwargs = {}
    if bad == "detached_kl":
        kl = kl.detach()
    if bad == "detached_variance":
        rb = rb.detach()
    if bad == "missing_variance":
        rb = None
    if bad == "missing_anchor":
        ref_kl = None
    if bad == "token_advantage":
        A[0, 0] = 2
    if bad == "token_average_inside_response":
        kwargs["loss_agg_mode"] = "seq-mean-token-mean"
    if bad == "response_average":
        kwargs["loss_agg_mode"] = "seq-mean-token-sum"
    if bad == "nonfinite":
        A[0, 0] = torch.nan
    if bad == "importance_weights":
        kwargs["rollout_is_weights"] = torch.ones_like(lp)
    with pytest.raises(ValueError):
        npo_loss(lp, kl, rb, ref_lp, ref_kl, mask, A, **kwargs)


def test_nested_worker_path_preserves_head_and_sample_alignment():
    torch.manual_seed(21)
    prompts = torch.tensor([[0, 1, 2], [3, 4, 5]])
    responses = torch.tensor([[6, 7, 0], [1, 2, 3]])
    attention = torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    mask = attention[:, 3:]
    lengths, prompt_lengths = [4, 6], [2, 3]
    mu_rows = [torch.randn(n, 9, dtype=torch.float64).log_softmax(-1) for n in lengths]
    logits_rows = [torch.randn(n, 9, dtype=torch.float64, requires_grad=True) for n in lengths]
    anchor_rows = [torch.randn(n, 9, dtype=torch.float64) for n in lengths]
    ids_rows, head_rows, old = [], [], []
    for i, prompt in enumerate(prompt_lengths):
        count = int(mask[i].sum())
        mu = mu_rows[i][prompt - 1 : prompt - 1 + count]
        heads = mu.topk(3, -1)
        ids, logs = pad_rollout_topk(heads.indices, heads.values, prompt)
        # pad_rollout_topk's wire format is FP32, as in actual rollout.
        ids_rows.append(ids)
        head_rows.append(logs)
        old.append(torch.nn.functional.pad(mu.gather(-1, responses[i, :count, None]).squeeze(-1), (0, 3 - count)))
    A = torch.tensor([[1.0, 1.0, 0.0], [-0.4, -0.4, -0.4]])
    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], -1),
            "attention_mask": attention,
            "response_mask": mask,
            "position_ids": (attention.cumsum(-1) - 1).clamp_min(0),
            "old_log_probs": torch.stack(old),
            "advantages": A,
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(mask.sum()), global_batch_size=2)
    data = left_right_2_no_padding(data)
    data["rollout_topk_ids"] = torch.nested.as_nested_tensor(ids_rows, layout=torch.jagged)
    data["rollout_topk_log_probs"] = torch.nested.as_nested_tensor(head_rows, layout=torch.jagged)
    offsets = data["input_ids"].offsets()

    def nested(output):
        return {k: torch.nested.nested_tensor_from_jagged(v.squeeze(0), offsets) for k, v in output.items()}

    # The anchor forward precedes the updates and stores its statistics with the batch.
    tu.assign_non_tensor(data, npo_capture_reference=True)
    with torch.no_grad():
        captured = npo_ppo_loss(actor_config(), data=data, student_logits=torch.cat(anchor_rows)[None])
    assert sorted(captured) == [
        "npo_ref_head_log_probs",
        "npo_ref_kl",
        "npo_ref_log_probs",
        "npo_ref_tail_log_prob",
    ]
    data.pop("npo_capture_reference")
    data.update(nested(captured))

    z = torch.cat(logits_rows)
    output = npo_ppo_loss(actor_config(), data=data, student_logits=z[None])
    labels = data["input_ids"].values().roll(-1)
    output["log_probs"] = z.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)[None]
    loss, metrics = npo_ppo_loss(actor_config(), model_output=nested(output), data=data)
    # Independent reference, working per response directly from its logits and recorded head.
    total = 0
    for i, prompt in enumerate(prompt_lengths):
        count = int(mask[i].sum())
        rows = slice(prompt - 1, prompt - 1 + count)
        ids = ids_rows[i][rows].long()
        q_head = head_rows[i][rows].double().exp()
        outside = torch.ones(count, 9, dtype=torch.bool).scatter(-1, ids, False)
        q = torch.cat([q_head, 1 - q_head.sum(-1, keepdim=True)], -1)
        stats = []
        for logits in (logits_rows[i][rows], anchor_rows[i][rows]):
            pi = logits.softmax(-1)
            p = torch.cat([pi.gather(-1, ids), (pi * outside).sum(-1, keepdim=True)], -1)
            kl = (q * (q.log() - p.log())).sum(-1)
            lp = logits.log_softmax(-1).gather(-1, responses[i, :count, None]).squeeze(-1)
            stats.append((p.log(), kl, lp))
        (log_p, kl, lp), (log_anchor, anchor_kl, anchor_lp) = stats
        d = log_p - log_anchor
        variance = (q * (d - (q * d).sum(-1, keepdim=True)).square()).sum(-1)
        total = total + (-A[i, 0].double() * (lp - anchor_lp + kl - anchor_kl) + variance / 2).sum()
    oracle = total / mask.sum()
    torch.testing.assert_close(loss, oracle, atol=1e-10, rtol=1e-10)
    actual = torch.autograd.grad(loss, logits_rows, retain_graph=True)
    expected = torch.autograd.grad(oracle, logits_rows)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, atol=1e-10, rtol=1e-10)
    assert "actor/npo_sampler_tail_mass" in metrics


def test_training_forward_requires_the_anchor_statistics():
    data = TensorDict({"input_ids": torch.nested.as_nested_tensor([torch.arange(3)], layout=torch.jagged)}, [1])
    data["rollout_topk_ids"] = torch.nested.as_nested_tensor([torch.zeros(3, 2, dtype=torch.int32)], layout=torch.jagged)
    data["rollout_topk_log_probs"] = torch.nested.as_nested_tensor([torch.zeros(3, 2)], layout=torch.jagged)
    with pytest.raises(RuntimeError, match="anchor"):
        npo_ppo_loss(actor_config(), data=data, student_logits=torch.zeros(1, 3, 5))
    tu.assign_non_tensor(data, npo_capture_reference=True)
    with pytest.raises(RuntimeError, match="no-grad"):
        npo_ppo_loss(actor_config(), data=data, student_logits=torch.zeros(1, 3, 5))


def test_v1_bypass_uses_sampler_logprob_without_old_trainer_forward():
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    mu = torch.tensor([[-1.2, -0.4]])
    trainer = SimpleNamespace(config=OmegaConf.create({"algorithm": {"rollout_correction": {"bypass_mode": True}}}))
    batch = SimpleNamespace(keys=["one"], partition_id="test")
    with (
        patch(
            "verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get",
            return_value=TensorDict({"rollout_log_probs": mu}, batch_size=[1]),
        ),
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put") as put,
    ):
        PPOTrainer._compute_old_log_prob(trainer, batch, {})
    torch.testing.assert_close(put.call_args.kwargs["fields"]["old_log_probs"], mu)


def npo_training_config():
    correction = {"bypass_mode": True, "loss_type": "npo", "rollout_is": None, "rollout_rs": None}
    return OmegaConf.create(
        {
            "algorithm": {"rollout_correction": correction, "adv_estimator": "grpo"},
            "actor_rollout_ref": {
                "actor": {
                    "strategy": "fsdp2",
                    "loss_agg_mode": "token-mean",
                    "policy_loss": {"loss_mode": "npo", "rollout_correction": correction},
                },
                "ref": {"strategy": "fsdp2"},
                "rollout": {
                    "name": "vllm",
                    "n": 2,
                    "topk_log_probs": 128,
                    "calculate_log_probs": True,
                    "logprobs_mode": "processed_logprobs",
                },
            },
            "trainer": {"use_v1": True},
        }
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("actor_rollout_ref.actor.use_fused_kernels", True),
        ("actor_rollout_ref.actor.fsdp_config.pad_to_length", True),
        ("actor_rollout_ref.actor.loss_agg_mode", "seq-mean-token-mean"),
        ("actor_rollout_ref.actor.loss_scale_factor", 16384),
        ("actor_rollout_ref.actor.use_kl_loss", True),
        ("actor_rollout_ref.actor.entropy_coeff", 0.01),
        ("actor_rollout_ref.actor.strategy", "megatron"),
        ("actor_rollout_ref.actor.policy_loss.loss_mode", "bypass_mode"),
        ("actor_rollout_ref.ref.strategy", "megatron"),
        ("actor_rollout_ref.ref.use_fused_kernels", True),
        ("actor_rollout_ref.ref.fsdp_config.pad_to_length", True),
        ("actor_rollout_ref.model.use_fused_kernels", True),
        ("actor_rollout_ref.model.lora.rank", 8),
        ("actor_rollout_ref.rollout.topk_log_probs", 0),
        ("actor_rollout_ref.rollout.calculate_log_probs", False),
        ("actor_rollout_ref.rollout.logprobs_mode", "raw_logprobs"),
        ("actor_rollout_ref.rollout.n", 1),
        ("actor_rollout_ref.rollout.temperature", 0),
        ("algorithm.use_kl_in_reward", True),
        ("algorithm.adv_estimator", "gae"),
        ("algorithm.rollout_correction.rollout_is", "token"),
        ("algorithm.rollout_correction.score_centering", True),
        ("algorithm.rollout_correction.loss_type", "bpo"),
        ("trainer.use_v1", False),
        ("trainer.v1.trainer_mode", "colocate_async"),
        ("distillation.enabled", True),
    ],
)
def test_config_rejects_unsupported_or_mismatched_paths(key, value):
    from verl.utils.config import _validate_bpo_npo_config

    config = npo_training_config()
    _validate_bpo_npo_config(config)
    OmegaConf.update(config, key, value, force_add=True)
    with pytest.raises(ValueError):
        _validate_bpo_npo_config(config)


def test_npo_needs_the_anchor_worker():
    from verl.trainer.ppo.utils import need_reference_policy

    config = OmegaConf.create(
        {
            "algorithm": {"use_kl_in_reward": False},
            "actor_rollout_ref": {"actor": {"use_kl_loss": False, "policy_loss": {"loss_mode": "npo"}}},
        }
    )
    assert need_reference_policy(config)
    config.actor_rollout_ref.actor.policy_loss.loss_mode = "vanilla"
    assert not need_reference_policy(config)


def test_coarse_kl_error_equals_the_discarded_tail_conditional_kl():
    torch.manual_seed(29)
    log_mu = torch.randn(6, 11, dtype=torch.float64).log_softmax(-1)
    z = torch.randn_like(log_mu)
    mu = log_mu.exp()
    ids = log_mu.topk(4, -1).indices
    out = npo_topk_tail_kl(z, ids, log_mu.gather(-1, ids))
    lp = z.log_softmax(-1)
    full = (mu * (log_mu - lp)).sum(-1)
    outside = torch.ones_like(mu, dtype=torch.bool).scatter(-1, ids, False)
    tail_mu = (mu * outside).sum(-1)
    tail_pi = (lp.exp() * outside).sum(-1)
    omitted = (mu * outside * (log_mu - tail_mu.log()[:, None] - lp + tail_pi.log()[:, None])).sum(-1)
    torch.testing.assert_close(full - out["npo_kl"], omitted, atol=1e-12, rtol=1e-12)
    assert (omitted >= 0).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_shared_normalizer_preserves_full_vocab_offset_with_large_logit_offset(dtype):
    z = torch.tensor([[1024.0, 1026.0, 1028.0]], dtype=dtype, requires_grad=True)
    q = torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.float64)
    ids = torch.tensor([[0, 1, 2]])
    out = npo_topk_tail_kl(z, ids, q.log(), sampled_ids=torch.tensor([1]))
    h = out["npo_log_probs"] - q[:, 1].log() + out["npo_kl"]
    # Full centering cancels the shared log normalizer algebraically, even when
    # the vocabulary softmax itself was computed in FP32.
    oracle = z[:, 1].double() - (q * z.double()).sum(-1) - q[:, 1].log() + (q * q.log()).sum(-1)
    torch.testing.assert_close(h, oracle, atol=2e-12, rtol=2e-12)
    expected = torch.tensor([[-0.2, 0.7, -0.5]], dtype=dtype)
    torch.testing.assert_close(torch.autograd.grad(h.sum(), z)[0], expected)


@pytest.mark.parametrize("beta,alpha", [(0.99, 0.90), (0.96, 0.90), (0.999, 0.90), (0.99, 0.50), (0.99, 0.99)])
@pytest.mark.parametrize("anchor_dtype", [torch.float32, torch.bfloat16])
def test_anchor_update_matches_the_recursion(beta, alpha, anchor_dtype):
    from verl.trainer.ppo.npo import update_anchor

    torch.manual_seed(31)
    policy = torch.nn.Linear(5, 3).to(torch.bfloat16)
    anchor = torch.nn.Linear(5, 3).to(anchor_dtype)
    with torch.no_grad():
        for p, q in zip(policy.parameters(), anchor.parameters(), strict=True):
            q.copy_(p.to(anchor_dtype))
    # FP64 recursion on the FP32 values the update sees.
    slow_oracle = [p.detach().double().clone() for p in anchor.parameters()]
    slow = {}
    for _ in range(20):
        with torch.no_grad():
            for p in policy.parameters():
                p.add_((torch.randn(p.shape) * 0.1).to(p.dtype))
        update_anchor(policy, anchor, slow, beta, alpha)
        for i, (theta, phi) in enumerate(zip(policy.parameters(), anchor.parameters(), strict=True)):
            value = theta.detach().float().double()
            slow_oracle[i] = beta * slow_oracle[i] + (1 - beta) * value
            expected = alpha * value + (1 - alpha) * slow_oracle[i]
            # The slow average is kept in FP32; the anchor is stored in its own dtype.
            tolerance = 1e-5 if anchor_dtype == torch.float32 else 2e-2
            torch.testing.assert_close(phi.detach().double(), expected, atol=tolerance, rtol=0)
    assert sorted(slow) == ["bias", "weight"] and all(v.dtype == torch.float32 for v in slow.values())


@pytest.mark.parametrize("anchor", [torch.nn.Linear(5, 4), torch.nn.Linear(5, 3, bias=False), torch.nn.Linear(1, 3)])
def test_anchor_update_requires_the_parameters_of_the_policy(anchor):
    from verl.trainer.ppo.npo import update_anchor

    policy = torch.nn.Linear(5, 3)
    before = [p.detach().clone() for p in anchor.parameters()]
    slow = {}
    with pytest.raises(ValueError, match="same names and shapes"):
        update_anchor(policy, anchor, slow, 0.99, 0.9)
    # Nothing was changed before the check failed, not even a broadcastable weight.
    assert not slow and all(torch.equal(a, b) for a, b in zip(before, anchor.parameters(), strict=True))


def test_policy_loss_config_validates_the_anchor_settings():
    config = PolicyLossConfig(loss_mode="npo", npo_beta=0.96, npo_alpha=0.50)
    assert (config.npo_beta, config.npo_alpha) == (0.96, 0.50)
    for bad in (
        {"npo_beta": 1.0},
        {"npo_alpha": 1.0},
        {"npo_beta": -0.1},
        {"npo_alpha": float("nan")},
        {"npo_beta": 0.0},
        {"npo_alpha": 0.0},
    ):
        with pytest.raises(ValueError):
            PolicyLossConfig(**bad)


@pytest.mark.parametrize("kind", ["module", "functional"])
def test_dropout_is_rejected(kind):
    from verl.trainer.ppo.npo import validate_npo_anchor_model

    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.0))
    model[0].attention_dropout = 0.0
    validate_npo_anchor_model(model)
    if kind == "module":
        model[1].p = 0.1
    else:
        model[0].attention_dropout = 0.1
    with pytest.raises(ValueError, match="zero dropout"):
        validate_npo_anchor_model(model)
