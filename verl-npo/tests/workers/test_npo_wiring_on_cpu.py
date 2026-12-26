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
"""CPU FSDP output-hook and real two-rank Gloo sequence-parallel checks."""

from datetime import timedelta
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from tensordict import TensorDict

from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.npo import npo_ppo_loss
from verl.trainer.ppo.score_centering import pad_rollout_topk
from verl.utils import tensordict_utils as tu
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.ulysses import set_ulysses_sequence_parallel_group, slice_input_tensor
from verl.workers.config import ActorConfig, PolicyLossConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead
from verl.workers.utils.padding import left_right_2_no_padding


def config():
    return ActorConfig(
        strategy="fsdp2",
        rollout_n=2,
        ppo_micro_batch_size_per_gpu=1,
        loss_agg_mode="token-mean",
        policy_loss=PolicyLossConfig(
            loss_mode="npo",
            rollout_correction=RolloutCorrectionConfig(bypass_mode=True, loss_type="npo", rollout_is=None, rollout_rs=None),
        ),
    )


def cpu_logprobs(logits, labels, inplace_backward):
    assert not inplace_backward
    return logits.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)


def make_batch():
    # Seven rows force SP alignment padding on two ranks; the response spans both.
    torch.manual_seed(38)
    prompt = torch.tensor([[1, 2]])
    response = torch.tensor([[3, 4, 5, 6, 7]])
    input_ids = torch.cat([prompt, response], -1)
    log_mu = torch.randn(5, 9, dtype=torch.float64).log_softmax(-1)
    head = log_mu.topk(3, -1)
    ids, logs = pad_rollout_topk(head.indices, head.values, 2)
    old = log_mu.gather(-1, response[0, :, None]).squeeze(-1)[None]
    data = TensorDict(
        {
            "prompts": prompt,
            "responses": response,
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "position_ids": torch.arange(7)[None],
            "response_mask": torch.ones_like(response),
            "old_log_probs": old,
            "advantages": torch.ones_like(old),
        },
        batch_size=[1],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=5, global_batch_size=1, npo_num_responses=1)
    data = left_right_2_no_padding(data)
    data["rollout_topk_ids"] = torch.nested.as_nested_tensor([ids], layout=torch.jagged)
    data["rollout_topk_log_probs"] = torch.nested.as_nested_tensor([logs], layout=torch.jagged)
    tu.assign_non_tensor(data, use_remove_padding=True, pad_mode=DatasetPadMode.NO_PADDING, npo=True)
    hidden = torch.randn(7, 4, dtype=torch.float64)
    weight = torch.randn(4, 9, dtype=torch.float64, requires_grad=True)
    return data, hidden, weight


def reference(data, hidden, weight, anchor_weight):
    # Dense per-response probability partition, independent from the production hook.
    ids = data["rollout_topk_ids"].values()[1:6].long()
    mu_head = data["rollout_topk_log_probs"].values()[1:6].double().exp()
    mu = torch.cat([mu_head, 1 - mu_head.sum(-1, keepdim=True)], -1)
    outside = torch.ones(5, 9, dtype=torch.bool).scatter(-1, ids, False)
    stats = []
    for w in (weight, anchor_weight):
        z = (hidden @ w)[1:6]
        pi = z.softmax(-1)
        p = torch.cat([pi.gather(-1, ids), (pi * outside).sum(-1, keepdim=True)], -1)
        kl = (mu * (mu.log() - p.log())).sum(-1)
        lp = z.log_softmax(-1).gather(-1, data["responses"][0, :, None]).squeeze(-1)
        stats.append((p.log(), kl, lp))
    (log_p, kl, lp), (log_anchor, anchor_kl, anchor_lp) = stats
    d = log_p - log_anchor
    variance = (mu * (d - (mu * d).sum(-1, keepdim=True)).square()).sum(-1)
    # The advantage of the batch is 1.
    return (-(lp - anchor_lp + kl - anchor_kl) + variance / 2).sum() / 5


ANCHOR_KEYS = ("npo_ref_log_probs", "npo_ref_kl", "npo_ref_head_log_probs", "npo_ref_tail_log_prob")


def capture_anchor(engine, data, args, hidden, weight):
    cfg = config()
    tu.assign_non_tensor(data, npo_capture_reference=True)
    with torch.no_grad():
        output = engine.prepare_model_outputs(
            SimpleNamespace(logits=(hidden @ weight)[None]),
            args,
            data,
            partial(npo_ppo_loss, config=cfg),
        )
        loss, metrics = npo_ppo_loss(cfg, model_output=output, data=data)
        assert loss.item() == 0 and metrics == {}
    data.pop("npo_capture_reference")
    for key in ANCHOR_KEYS:
        assert output[key].dtype == torch.float64 and not output[key].requires_grad
        data[key] = output[key]


@pytest.mark.parametrize("remove_padding", [True, False])
def test_fsdp_output_hook_and_backward_match_dense_reference(remove_padding):
    data, hidden, weight = make_batch()
    tu.assign_non_tensor(data, use_remove_padding=remove_padding)
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    labels = data["input_ids"].values().roll(-1)
    args = {
        "input_ids_rmpad_rolled": labels,
        "temperature_rmpad": torch.ones(7),
        "pad_size": 0,
        "temperature": torch.ones(1),
    }
    anchor_weight = weight.detach() + 0.3 * torch.randn_like(weight)
    with patch("verl.workers.engine.fsdp.transformer_impl.logprobs_from_logits", side_effect=cpu_logprobs):
        capture_anchor(engine, data, args, hidden, anchor_weight)
        output = engine.prepare_model_outputs(
            SimpleNamespace(logits=(hidden @ weight)[None]),
            args,
            data,
            partial(npo_ppo_loss, config=config()),
        )
    loss, metrics = npo_ppo_loss(config(), model_output=output, data=data)
    assert "actor/npo_token_B_mean" in metrics and "actor/npo_token_rb_var_mean" in metrics
    oracle = reference(data, hidden, weight, anchor_weight)
    torch.testing.assert_close(loss, oracle, atol=1e-10, rtol=1e-10)
    torch.testing.assert_close(
        torch.autograd.grad(loss, weight, retain_graph=True)[0],
        torch.autograd.grad(oracle, weight)[0],
        atol=1e-10,
        rtol=1e-10,
    )


def _sp_worker(rank, init_file):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + init_file, rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    set_ulysses_sequence_parallel_group(dist.group.WORLD)
    try:
        data, hidden, weight = make_batch()
        local_hidden = slice_input_tensor(hidden, dim=0)
        labels = slice_input_tensor(data["input_ids"].values().roll(-1), dim=0)
        engine = object.__new__(FSDPEngineWithLMHead)
        engine.use_ulysses_sp = True
        args = {"input_ids_rmpad_rolled": labels, "temperature_rmpad": torch.ones(4), "pad_size": 1}
        anchor_weight = weight.detach() + 0.3 * torch.randn_like(weight)
        with patch("verl.workers.engine.fsdp.transformer_impl.logprobs_from_logits", side_effect=cpu_logprobs):
            capture_anchor(engine, data, args, local_hidden, anchor_weight)
            output = engine.prepare_model_outputs(
                SimpleNamespace(logits=(local_hidden @ weight)[None]),
                args,
                data,
                partial(npo_ppo_loss, config=config()),
            )
        loss, _ = npo_ppo_loss(config(), model_output=output, data=data)
        oracle = reference(data, hidden, weight, anchor_weight)
        torch.testing.assert_close(loss, oracle, atol=1e-10, rtol=1e-10)
        actual = torch.autograd.grad(loss, weight, retain_graph=True)[0]
        # FSDP averages parameter gradients across the SP ranks. The engine's
        # gather backward scales each local token contribution by SP size.
        dist.all_reduce(actual)
        actual /= 2
        expected = torch.autograd.grad(oracle, weight)[0]
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    finally:
        set_ulysses_sequence_parallel_group(None)
        dist.destroy_process_group()


def test_two_rank_sequence_parallel_matches_dense_reference(tmp_path):
    mp.spawn(_sp_worker, args=(str(tmp_path / "gloo_init"),), nprocs=2, join=True)


def test_static_padding_rejected_before_forward():
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.pad_to_length = True
    data = TensorDict({}, batch_size=[])
    tu.assign_non_tensor(data, npo=True)
    with pytest.raises(RuntimeError, match="pad_to_length"):
        engine.prepare_model_inputs(data)


@pytest.mark.parametrize("all_padding", [False, True])
def test_global_token_and_response_counts_are_computed_before_microbatch_split(all_padding):
    from verl.workers.engine.fsdp.transformer_impl import FSDPEngine

    engine = SimpleNamespace(
        ulysses_sequence_parallel_size=1, get_data_parallel_group=lambda: None, get_data_parallel_size=lambda: 2
    )
    masks = torch.tensor([[1, 1, 1], [1, 0, 0], [0, 0, 0]])
    if all_padding:
        masks.zero_()
    data = TensorDict({"loss_mask": masks}, batch_size=[3])
    tu.assign_non_tensor(data, npo=True, global_batch_size=6)
    with (
        patch("verl.workers.engine.fsdp.transformer_impl.get_device_id", return_value="cpu"),
        patch("torch.distributed.all_reduce", side_effect=lambda t, **kw: t.mul_(2)),
        patch("verl.workers.engine.fsdp.transformer_impl.prepare_micro_batches", return_value=([], None)) as prepare,
        patch("verl.workers.engine.fsdp.transformer_impl.postprocess_batch_func", return_value=[]),
    ):
        FSDPEngine.forward_backward_batch(engine, data, None)
    assert tu.get_non_tensor_data(data=prepare.call_args.kwargs["data"], key="npo_num_responses", default=None) == (
        1 if all_padding else 4
    )
    assert tu.get_non_tensor_data(data=prepare.call_args.kwargs["data"], key="batch_num_tokens", default=None) == (
        0 if all_padding else 8
    )


def test_all_padding_worker_metrics_and_gradients_are_zero():
    data, hidden, weight = make_batch()
    data["response_mask"].zero_()
    tu.assign_non_tensor(data, batch_num_tokens=0, npo_num_responses=1)
    z = hidden @ weight
    offsets = data["input_ids"].offsets()
    tu.assign_non_tensor(data, npo_capture_reference=True)
    with torch.no_grad():
        anchor = npo_ppo_loss(config(), data=data, student_logits=(z + 1)[None])
    data.pop("npo_capture_reference")
    for key, value in anchor.items():
        data[key] = torch.nested.nested_tensor_from_jagged(value.squeeze(0), offsets)
    raw = npo_ppo_loss(config(), data=data, student_logits=z[None])
    labels = data["input_ids"].values().roll(-1)
    raw["log_probs"] = z.log_softmax(-1).gather(-1, labels[:, None]).squeeze(-1)[None]
    output = {
        key: torch.nested.nested_tensor_from_jagged(value.squeeze(0), data["input_ids"].offsets())
        for key, value in raw.items()
    }
    loss, metrics = npo_ppo_loss(config(), model_output=output, data=data)
    loss.backward()
    assert loss.item() == 0 and torch.count_nonzero(weight.grad) == 0
    for metric in metrics.values():
        assert float(metric.aggregate()) == 0


@pytest.mark.parametrize("capture", [None, "reference"])
def test_training_worker_keeps_logits_hook_for_anchor_inference_only(capture):
    from contextlib import nullcontext

    from verl.workers.engine_workers import TrainingWorker

    data, hidden, weight = make_batch()
    data.pop("advantages")  # The anchor precedes advantage estimation.
    tu.assign_non_tensor(data, compute_loss=False, **({f"npo_capture_{capture}": True} if capture else {}))
    observed = {}
    engine = object.__new__(FSDPEngineWithLMHead)
    engine.use_ulysses_sp = False
    labels = data["input_ids"].values().roll(-1)
    args = {"input_ids_rmpad_rolled": labels, "temperature_rmpad": torch.ones(7), "pad_size": 0}

    def infer(batch, loss_function=None):
        observed["hook"] = loss_function
        if capture:
            assert loss_function is not None
            with (
                torch.no_grad(),
                patch("verl.workers.engine.fsdp.transformer_impl.logprobs_from_logits", side_effect=cpu_logprobs),
            ):
                output = engine.prepare_model_outputs(
                    SimpleNamespace(logits=(hidden @ weight)[None]), args, batch, loss_function
                )
                loss, metrics = loss_function(model_output=output, data=batch)
                assert loss.item() == 0 and metrics == {}
                assert all(key in output for key in ANCHOR_KEYS)
        return {}

    worker = SimpleNamespace(
        model_config={},
        engine_config=SimpleNamespace(
            use_dynamic_bsz=True,
            infer_max_token_len_per_gpu=32768,
            infer_micro_batch_size_per_gpu=1,
            use_fused_kernels=False,
        ),
        loss_fn=partial(npo_ppo_loss, config=config()),
        engine=SimpleNamespace(
            eval_mode=lambda **kw: nullcontext(), infer_batch=infer, is_mp_src_rank_with_outputs=lambda: False
        ),
    )
    assert TrainingWorker.infer_batch(worker, data) is None
    assert observed["hook"] is (worker.loss_fn if capture else None)
