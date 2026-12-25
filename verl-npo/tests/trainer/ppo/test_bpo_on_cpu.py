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
"""Practical BPO: independent gradient oracle, masking, numerics and config contract."""

import math

import pytest
import torch
from omegaconf import OmegaConf

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.core_algos import compute_policy_loss_bpo, compute_policy_loss_bypass_mode, get_policy_loss_fn
from verl.utils.config import _validate_bpo_npo_config
from verl.workers.config import ActorConfig, PolicyLossConfig


def actor_config(epsilon=0.1, cap=3.0, **kwargs):
    return ActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(
            loss_mode="bpo",
            bpo_epsilon=epsilon,
            bpo_weight_cap=cap,
            rollout_correction=RolloutCorrectionConfig.bypass_bpo(),
        ),
        **kwargs,
    )


@pytest.mark.parametrize("cap", [1.1, 3.0])
def test_mask_uses_uncapped_complementary_ratio_and_original_token_denominator(cap):
    current = torch.tensor([[0.9, 0.1, 0.9, 0.6, 0.7, 0.5]], dtype=torch.float64).log().requires_grad_()
    sampler = torch.tensor([[0.5, 0.9, 0.1, 0.4, 0.7, 0.5]], dtype=torch.float64).log().requires_grad_()
    advantage = torch.tensor([[2.0, -2.0, -1.0, -1.0, 1.0, 7.0]], requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    loss, metrics = compute_policy_loss_bpo(sampler, current, advantage, mask, config=actor_config(cap=cap))
    # omega = [3, .2, 5, 1.4, 1, 1]. Mask the first two, cap the next two.
    coefficient = torch.tensor([[0.0, 0.0, min(5.0, cap), min(1.4, cap), -1.0, 0.0]]) / 5
    expected = (coefficient * current).sum()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(current.grad, coefficient.to(current.dtype))
    assert sampler.grad is None and advantage.grad is None
    assert metrics["actor/pg_clipfrac"] == pytest.approx(2 / 5)
    assert metrics["actor/pg_clipfrac_lower"] == pytest.approx(1 / 5)


def test_unmasked_gradient_matches_integrated_smoothed_binary_objective():
    torch.manual_seed(4)
    logits = torch.randn(4, 7, dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([0, 2, 4, 6])
    lp = logits.log_softmax(-1)[torch.arange(4), ids][None, :]
    mu = torch.tensor([[0.2, 0.8, 0.4, 0.6]], dtype=torch.float64)
    A = torch.tensor([[1.0, -2.0, 0.7, -0.3]], dtype=torch.float64)
    epsilon = 0.1
    config = actor_config(epsilon=epsilon, cap=100, clip_ratio_low=1.0, clip_ratio_high=20.0)
    loss, _ = compute_policy_loss_bpo(mu.log(), lp, A, torch.ones_like(A), config=config)
    actual = torch.autograd.grad(loss, logits, retain_graph=True)[0]
    # Integrate omega d(log p) independently. With a=1+epsilon, its primitive
    # is (a-mu)/a * log[p/(a-p)]. At epsilon=0 this is log p + binary KL(mu||p), up to a constant.
    a = 1 + epsilon
    primitive = (a - mu) / a * (lp - (a - lp.exp()).log())
    oracle = torch.autograd.grad(-(A * primitive).mean(), logits)[0]
    torch.testing.assert_close(actual, oracle, atol=1e-12, rtol=1e-12)


def test_on_policy_weight_is_one_and_gradient_is_reinforce():
    lp = torch.tensor([[-0.1, -3.0, -20.0]], requires_grad=True)
    A = torch.tensor([[1.0, -2.0, 0.0]])
    loss, metrics = compute_policy_loss_bpo(lp.detach(), lp, A, torch.ones_like(A), config=actor_config())
    loss.backward()
    torch.testing.assert_close(lp.grad, -A / 3)
    assert metrics["actor/bpo_weight_mean"] == 1
    assert metrics["actor/pg_clipfrac"] == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_padding_and_near_deterministic_probabilities_are_finite(dtype):
    lp = torch.tensor([[0.0, -1e-7, -1000.0, float("nan"), float("inf")]], dtype=dtype, requires_grad=True)
    old = torch.tensor([[-1000.0, 0.0, -1e-7, float("nan"), -float("inf")]], dtype=dtype)
    A = torch.tensor([[-1.0, 1.0, 1.0, float("nan"), float("inf")]], dtype=dtype)
    mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.bool)
    loss, metrics = compute_policy_loss_bpo(old, lp, A, mask, config=actor_config())
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(lp.grad).all()
    assert all(math.isfinite(value) for value in metrics.values())
    assert torch.count_nonzero(lp.grad[~mask]) == 0


@pytest.mark.parametrize("mode", ["token-mean", "seq-mean-token-mean", "seq-mean-token-sum", "token-sum"])
def test_fully_padded_microbatch_has_zero_loss_and_gradients(mode):
    lp = torch.full((2, 3), float("nan"), requires_grad=True)
    loss, metrics = compute_policy_loss_bpo(
        lp.detach(), lp, torch.full_like(lp, float("inf")), torch.zeros_like(lp), mode, actor_config()
    )
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(lp.grad) == 0
    assert all(value == 0 for value in metrics.values())


def test_microbatch_and_data_parallel_gradient_normalization():
    lp = torch.tensor([[-0.1, -0.3, -1.0], [-4.0, -0.4, -5.0], [-2.0, -6.0, -0.2]], requires_grad=True)
    mu = torch.full_like(lp, -1.0)
    A = torch.tensor([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [-2.0, -2.0, -2.0]])
    mask = torch.tensor([[1, 1, 1], [1, 0, 0], [1, 1, 0]], dtype=torch.bool)
    loss, _ = compute_policy_loss_bpo(mu, lp, A, mask, config=actor_config())
    expected_grad = torch.autograd.grad(loss, lp)[0]
    config = actor_config()
    config.global_batch_info.update(dp_size=2, batch_num_tokens=int(mask.sum()), global_batch_size=3)
    pieces = [
        compute_policy_loss_bpo(mu[i : i + 1], lp[i : i + 1], A[i : i + 1], mask[i : i + 1], config=config)[0]
        for i in range(3)
    ]
    # The first rank has two microbatches and the second one; DDP averages the two rank sums.
    distributed_loss = sum(pieces) / 2
    torch.testing.assert_close(distributed_loss, loss)
    torch.testing.assert_close(torch.autograd.grad(distributed_loss, lp)[0], expected_grad)


def test_bypass_dispatch_preserves_bpo_and_rejects_extra_corrections():
    lp = torch.tensor([[-0.3, -0.7]], requires_grad=True)
    args = (lp.detach() - 0.2, lp, torch.ones_like(lp), torch.ones_like(lp))
    config = actor_config()
    assert get_policy_loss_fn("bpo") is compute_policy_loss_bpo
    direct, _ = compute_policy_loss_bpo(*args, config=config)
    bypass, _ = compute_policy_loss_bypass_mode(*args, config=config)
    torch.testing.assert_close(direct, bypass)
    with pytest.raises(ValueError, match="IS weights"):
        compute_policy_loss_bypass_mode(*args, config=config, rollout_is_weights=torch.ones_like(lp))
    with pytest.raises(ValueError, match="score-centering"):
        compute_policy_loss_bypass_mode(*args, config=config, sc_correction=torch.zeros_like(lp))


@pytest.mark.parametrize("field", ["bpo_epsilon", "bpo_weight_cap"])
@pytest.mark.parametrize("value", [0, -0.1, float("nan"), float("inf")])
def test_invalid_bpo_numerical_parameters(field, value):
    with pytest.raises(ValueError, match=field):
        PolicyLossConfig(**{field: value})


@pytest.mark.parametrize(
    "change",
    [
        {"bypass_mode": False},
        {"rollout_is": "token"},
        {"rollout_rs": "token_k1"},
        {"rollout_is_batch_normalize": True},
        {"score_centering": True},
    ],
)
def test_bpo_rejects_incompatible_correction_configs(change):
    with pytest.raises(ValueError, match="BPO"):
        RolloutCorrectionConfig(**{**dict(RolloutCorrectionConfig.bypass_bpo()), **change})


def training_config():
    correction = dict(RolloutCorrectionConfig.bypass_bpo())
    return OmegaConf.create(
        {
            "algorithm": {"rollout_correction": correction},
            "actor_rollout_ref": {
                "actor": {"policy_loss": {"loss_mode": "bpo", "rollout_correction": correction}},
                "rollout": {
                    "calculate_log_probs": True,
                    "name": "vllm",
                    "logprobs_mode": "processed_logprobs",
                    "temperature": 1.0,
                    "do_sample": True,
                },
            },
        }
    )


@pytest.mark.parametrize(
    "path,value",
    [
        ("algorithm.rollout_correction.bypass_mode", False),
        ("algorithm.rollout_correction.loss_type", "ppo_clip"),
        ("actor_rollout_ref.actor.policy_loss.loss_mode", "vanilla"),
        ("actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type", "reinforce"),
        ("actor_rollout_ref.rollout.calculate_log_probs", False),
        ("actor_rollout_ref.rollout.logprobs_mode", "raw_logprobs"),
        ("actor_rollout_ref.rollout.temperature", 0),
        ("actor_rollout_ref.rollout.do_sample", False),
    ],
)
def test_config_validation_catches_wrong_sampler_or_loss_path(path, value):
    config = training_config()
    _validate_bpo_npo_config(config)
    OmegaConf.update(config, path, value)
    with pytest.raises(ValueError, match="BPO"):
        _validate_bpo_npo_config(config)


def test_legacy_bypass_replaces_old_trainer_probs_and_keeps_bpo_dispatch():
    from verl import DataProto
    from verl.trainer.ppo.rollout_corr_helper import apply_bypass_mode

    mu = torch.tensor([[-2.0, -0.5]])
    batch = DataProto.from_dict({"rollout_log_probs": mu, "old_log_probs": torch.full_like(mu, -5.0)})
    policy = OmegaConf.create({"loss_mode": "bpo"})
    correction = OmegaConf.create(dict(RolloutCorrectionConfig.bypass_bpo()))
    apply_bypass_mode(batch, correction, policy)
    torch.testing.assert_close(batch.batch["old_log_probs"], mu)
    assert policy.loss_mode == "bypass_mode" and policy.rollout_correction.loss_type == "bpo"


def test_v1_bypass_and_worker_loss_use_sampler_probs_with_unpadding():
    from types import SimpleNamespace
    from unittest.mock import patch

    from tensordict import TensorDict

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer
    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.losses import ppo_loss
    from verl.workers.utils.padding import left_right_2_no_padding

    mu = torch.tensor([[-2.0, -0.5, 0.0], [-1.0, -4.0, -0.2]])
    meta = SimpleNamespace(keys=["one", "two"], partition_id="test")
    trainer = SimpleNamespace(config=training_config())
    with (
        patch(
            "verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get",
            return_value=TensorDict({"rollout_log_probs": mu}, batch_size=[2]),
        ) as get,
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put") as put,
    ):
        assert PPOTrainer._compute_old_log_prob(trainer, meta, {}) is meta
    assert get.call_args.kwargs["select_fields"] == ["rollout_log_probs"]
    old = put.call_args.kwargs["fields"]["old_log_probs"]
    torch.testing.assert_close(old, mu)

    prompts = torch.tensor([[0, 5, 6], [7, 8, 9]])
    responses = torch.tensor([[11, 12, 0], [13, 14, 15]])
    attention = torch.tensor([[0, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]])
    mask = attention[:, 3:]
    A = torch.tensor([[1.0, 1.0, 0.0], [-1.0, -1.0, -1.0]])
    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "input_ids": torch.cat([prompts, responses], dim=1),
            "attention_mask": attention,
            "response_mask": mask,
            "position_ids": (attention.cumsum(-1) - 1).clamp_min(0),
            "old_log_probs": old,
            "advantages": A,
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(mask.sum()), global_batch_size=2)
    data = left_right_2_no_padding(data)
    rows = [
        torch.tensor([-9.0, -0.5, -2.0, -9.0], requires_grad=True),
        torch.tensor([-9.0, -9.0, -0.3, -3.0, -0.1, -9.0], requires_grad=True),
    ]
    model_output = {"log_probs": torch.nested.as_nested_tensor(rows, layout=torch.jagged)}
    loss, metrics = ppo_loss(actor_config(), model_output, data)
    padded = torch.stack([torch.nn.functional.pad(rows[0][1:3], (0, 1)), rows[1][2:5]])
    reference, _ = compute_policy_loss_bpo(mu, padded, A, mask, config=actor_config())
    torch.testing.assert_close(loss, reference)
    for actual, expected in zip(
        torch.autograd.grad(loss, rows, retain_graph=True), torch.autograd.grad(reference, rows), strict=True
    ):
        torch.testing.assert_close(actual, expected)
    assert "actor/bpo_weight_mean" in metrics
