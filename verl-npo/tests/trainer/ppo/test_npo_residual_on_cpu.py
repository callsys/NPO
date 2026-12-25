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
"""Independent value/gradient oracles for the BPO trajectory residual."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.npo import npo_ppo_loss, npo_topk_tail_kl
from verl.trainer.ppo.core_algos import compute_policy_loss_npo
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
            npo_kl_chunk_size=2,
            rollout_correction=RolloutCorrectionConfig.bypass_npo(),
        ),
    )


def coarse_oracle(z, mu, ids):
    """Independent partition from dense probabilities; used only on moderate FP64 logits."""
    pi = z.softmax(-1)
    outside = torch.ones_like(pi, dtype=torch.bool).scatter(-1, ids, False)
    p = pi.gather(-1, ids)
    q = mu.gather(-1, ids)
    if ids.shape[-1] < z.shape[-1]:
        p = torch.cat([p, (pi * outside).sum(-1, keepdim=True)], -1)
        q = torch.cat([q, (mu * outside).sum(-1, keepdim=True)], -1)
    return torch.distributions.kl_divergence(
        torch.distributions.Categorical(probs=q), torch.distributions.Categorical(probs=p)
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


@pytest.mark.parametrize("k", [3, 9])
@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum"])
def test_whole_response_residual_matches_oracle_and_centered_gradient(k, mode):
    torch.manual_seed(13)
    z = torch.randn(3, 4, 9, dtype=torch.float64, requires_grad=True)
    log_mu = torch.randn_like(z).log_softmax(-1)
    ids = log_mu.topk(k, -1).indices
    actions = torch.tensor([[2, 0, 3, 4], [4, 7, 1, 0], [1, 2, 3, 4]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool)
    A = torch.tensor([1.3, -0.5, 0.0], dtype=torch.float64)
    mu_sample = log_mu.gather(-1, actions.unsqueeze(-1)).squeeze(-1).requires_grad_()
    lp = z.log_softmax(-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    output = npo_topk_tail_kl(z.flatten(0, 1), ids.flatten(0, 1), log_mu.gather(-1, ids).flatten(0, 1))
    loss, _ = compute_policy_loss_npo(
        mu_sample,
        lp,
        A[:, None].expand_as(lp),
        mask,
        loss_agg_mode=mode,
        config=actor_config(mode),
        npo_kl=output["npo_kl"].reshape(3, 4),
        npo_sampler_log_normalizer=output["npo_sampler_log_normalizer"].reshape(3, 4),
    )
    kl = coarse_oracle(z, log_mu.exp(), ids)
    h = ((lp - mu_sample.detach() + kl) * mask).sum(-1)
    denominator = mask.sum() if mode == "token-mean" else 2
    oracle = ((A - h)[:2].square() / 2).sum() / denominator
    torch.testing.assert_close(loss, oracle, atol=1e-12, rtol=1e-12)
    actual = torch.autograd.grad(loss, z, retain_graph=True)[0]
    expected = torch.autograd.grad(oracle, z, retain_graph=True)[0]
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    # The detached effective-advantage surrogate must give the same gradient.
    surrogate = -((A - h.detach()) * h)[:2].sum() / denominator
    torch.testing.assert_close(actual, torch.autograd.grad(surrogate, z)[0], atol=1e-12, rtol=1e-12)
    assert mu_sample.grad is None
    if k == 9:
        centered = torch.nn.functional.one_hot(actions, 9) - log_mu.exp()
        analytic = -(A - h.detach())[:, None, None] * mask[:, :, None] * centered / denominator
        torch.testing.assert_close(actual, analytic, atol=1e-12, rtol=1e-12)


def test_full_vocab_on_policy_equals_sc_and_zero_advantage_still_has_feedback_off_policy():
    torch.manual_seed(8)
    mu = torch.randn(2, 3, 7, dtype=torch.float64).softmax(-1)
    actions = torch.tensor([[0, 1, 2], [3, 4, 5]])
    for on_policy in (True, False):
        z = (mu.log() if on_policy else torch.randn_like(mu)).requires_grad_()
        ids = torch.arange(7).expand(6, 7)
        out = npo_topk_tail_kl(z.reshape(6, 7), ids, mu.log().reshape(6, 7))
        lp = z.log_softmax(-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        old = mu.log().gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        A = torch.ones_like(lp) if on_policy else torch.zeros_like(lp)
        loss, _ = compute_policy_loss_npo(
            old, lp, A, torch.ones_like(lp), config=actor_config(), npo_kl=out["npo_kl"].reshape(2, 3)
        )
        grad = torch.autograd.grad(loss, z)[0]
        if on_policy:
            expected = -(torch.nn.functional.one_hot(actions, 7) - mu) / 6
            torch.testing.assert_close(grad, expected, atol=1e-12, rtol=1e-12)
        else:
            assert grad.abs().max() > 0.01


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


@pytest.mark.parametrize("bad", ["duplicates", "mass", "coverage", "nan", "id"])
def test_malformed_sampler_heads_fail(bad):
    ids = torch.tensor([[0, 1]])
    log_mu = torch.tensor([[0.6, 0.3]]).log()
    complete = torch.tensor([False])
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
    with pytest.raises(ValueError):
        npo_topk_tail_kl(torch.zeros(1, 3), ids, log_mu, complete)


def test_padding_is_sanitized_before_residual_arithmetic():
    lp = torch.full((2, 3), torch.nan, requires_grad=True)
    kl = torch.full_like(lp, torch.inf, requires_grad=True)
    loss, metrics = compute_policy_loss_npo(
        lp.detach(), lp, lp.detach(), torch.zeros_like(lp), config=actor_config(), npo_kl=kl
    )
    loss.backward()
    assert loss.item() == 0 and not torch.count_nonzero(lp.grad) and not torch.count_nonzero(kl.grad)
    assert all(v == 0 for v in metrics.values())


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-sum"])
def test_loss_and_response_metrics_are_invariant_to_microbatch_and_data_parallel_split(mode):
    torch.manual_seed(9)
    lp = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
    old = torch.randn_like(lp)
    kl = torch.randn_like(lp, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.bool)
    A = torch.tensor([1.0, -1.0, 0.4, 0.0])[:, None].expand_as(lp)
    config = actor_config(loss_agg_mode=mode)
    config.global_batch_info.update(dp_size=1, global_batch_size=3, batch_num_tokens=10)
    full, full_metrics = compute_policy_loss_npo(
        old, lp, A, mask, loss_agg_mode=mode, config=config, npo_kl=kl
    )
    parts, part_metrics = [], []
    for i in range(4):
        local = actor_config(loss_agg_mode=mode)
        local.global_batch_info.update(dp_size=2, global_batch_size=3, batch_num_tokens=10)
        loss, metrics = compute_policy_loss_npo(
            old[i : i + 1],
            lp[i : i + 1],
            A[i : i + 1],
            mask[i : i + 1],
            loss_agg_mode=mode,
            config=local,
            npo_kl=kl[i : i + 1],
        )
        parts.append(loss / 2)
        part_metrics.append(metrics)
    torch.testing.assert_close(sum(parts), full)
    torch.testing.assert_close(torch.autograd.grad(sum(parts), lp)[0], torch.autograd.grad(full, lp)[0])
    for key in full_metrics:
        assert sum(m[key] / 2 for m in part_metrics) == pytest.approx(full_metrics[key])
    # Response-level diagnostics must not shrink when the loss uses token mean.
    h = ((lp.detach() - old + kl.detach()) * mask).sum(-1)
    assert full_metrics["actor/npo_H_mean"] == pytest.approx(h[:3].mean().item())
    assert full_metrics["actor/npo_residual_squared_mean"] == pytest.approx(
        ((A[:, 0] - h)[:3].square()).mean().item()
    )


def test_token_mean_requires_global_tokens_for_data_parallel():
    config = actor_config()
    config.global_batch_info.update(dp_size=2, global_batch_size=3)
    lp = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    with pytest.raises(ValueError, match="batch_num_tokens"):
        compute_policy_loss_npo(
            lp.detach(), lp, torch.ones_like(lp), torch.ones_like(lp), config=config, npo_kl=lp.square()
        )


@pytest.mark.parametrize(
    "bad", ["detached_kl", "token_advantage", "token_average_inside_response", "nonfinite", "importance_weights"]
)
def test_loss_rejects_silent_algorithm_changes(bad):
    lp = torch.tensor([[-1.0, -2.0]], requires_grad=True)
    kl = lp.square() * 0.1
    A = torch.ones_like(lp)
    kwargs = {}
    if bad == "detached_kl":
        kl = kl.detach()
    if bad == "token_advantage":
        A[0, 0] = 2
    if bad == "token_average_inside_response":
        kwargs["loss_agg_mode"] = "seq-mean-token-mean"
    if bad == "nonfinite":
        A[0, 0] = torch.nan
    if bad == "importance_weights":
        kwargs["rollout_is_weights"] = torch.ones_like(lp)
    with pytest.raises(ValueError):
        compute_policy_loss_npo(
            lp.detach(), lp, A, torch.ones_like(lp), config=actor_config(), npo_kl=kl, **kwargs
        )


def test_nested_worker_path_preserves_head_and_sample_alignment():
    torch.manual_seed(21)
    prompts = torch.tensor([[0, 1, 2], [3, 4, 5]])
    responses = torch.tensor([[6, 7, 0], [1, 2, 3]])
    attention = torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    mask = attention[:, 3:]
    lengths, prompt_lengths = [4, 6], [2, 3]
    mu_rows = [torch.randn(n, 9, dtype=torch.float64).log_softmax(-1) for n in lengths]
    logits_rows = [torch.randn(n, 9, dtype=torch.float64, requires_grad=True) for n in lengths]
    ids_rows, head_rows, old = [], [], []
    for i, (n, prompt) in enumerate(zip(lengths, prompt_lengths, strict=True)):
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
    z = torch.cat(logits_rows)
    output = npo_ppo_loss(actor_config(), data=data, student_logits=z[None])
    labels = data["input_ids"].values().roll(-1)
    output["log_probs"] = z.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)[None]
    offsets = data["input_ids"].offsets()
    output = {k: torch.nested.nested_tensor_from_jagged(v.squeeze(0), offsets) for k, v in output.items()}
    loss, metrics = npo_ppo_loss(actor_config(), model_output=output, data=data)
    # Independent reference, working per response directly from its logits and recorded head.
    per_response = []
    for i, prompt in enumerate(prompt_lengths):
        count = int(mask[i].sum())
        z_i = logits_rows[i][prompt - 1 : prompt - 1 + count]
        ids = ids_rows[i][prompt - 1 : prompt - 1 + count].long()
        q_head = head_rows[i][prompt - 1 : prompt - 1 + count].double().exp()
        pi = z_i.softmax(-1)
        outside = torch.ones_like(pi, dtype=torch.bool).scatter(-1, ids, False)
        q = torch.cat([q_head, 1 - q_head.sum(-1, keepdim=True)], -1)
        p = torch.cat([pi.gather(-1, ids), (pi * outside).sum(-1, keepdim=True)], -1)
        kl = (q * (q.log() - p.log())).sum(-1)
        lp = z_i.log_softmax(-1).gather(-1, responses[i, :count, None]).squeeze(-1)
        H = (lp - old[i][:count] + kl).sum()
        per_response.append((A[i, 0].double() - H).square() / 2)
    oracle = torch.stack(per_response).sum() / mask.sum()
    torch.testing.assert_close(loss, oracle, atol=1e-10, rtol=1e-10)
    actual = torch.autograd.grad(loss, logits_rows, retain_graph=True)
    expected = torch.autograd.grad(oracle, logits_rows)
    for a, e in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, e, atol=1e-10, rtol=1e-10)
    assert "actor/npo_sampler_tail_mass" in metrics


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


def residual_training_config():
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
        ("distillation.enabled", True),
    ],
)
def test_residual_config_rejects_unsupported_or_mismatched_paths(key, value):
    from verl.utils.config import _validate_bpo_npo_config

    config = residual_training_config()
    _validate_bpo_npo_config(config)
    OmegaConf.update(config, key, value, force_add=True)
    with pytest.raises(ValueError):
        _validate_bpo_npo_config(config)


def test_full_vocab_pmd_solution_has_zero_residual_and_gradient():
    mu = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    reward = torch.tensor([-1.0, 0.4, 1.0], dtype=torch.float64)
    advantage = reward - (mu * reward).sum()
    z = (mu.log() + advantage).requires_grad_()
    ids = torch.arange(3)[None].expand(3, 3)
    out = npo_topk_tail_kl(z[None].expand(3, 3), ids, mu.log()[None].expand(3, 3))
    lp = z.log_softmax(-1)[:, None]
    loss, _ = compute_policy_loss_npo(
        mu.log()[:, None],
        lp,
        advantage[:, None],
        torch.ones_like(lp),
        config=actor_config(),
        npo_kl=out["npo_kl"][:, None],
    )
    assert loss.item() < 1e-28
    assert torch.autograd.grad(loss, z)[0].abs().max() < 1e-13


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
def test_shared_normalizer_preserves_full_vocab_residual_with_large_logit_offset(dtype):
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
