"""Compare prompt-mean values/gradients with a direct grouped objective on CPU."""

from collections import Counter
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss_vanilla
from verl.trainer.ppo.prompt_mean import (
    plan_prompt_mean_batch,
    prepare_prompt_mean_batch,
    validate_prompt_mean_config,
)
from verl.utils import tensordict_utils as tu
from verl.workers.config import ActorConfig
from verl.workers.utils.losses import ppo_loss


def _config():
    return OmegaConf.create(
        {
            "trainer": {"use_v1": True, "v1": {"trainer_mode": "sync"}},
            "actor_rollout_ref": {
                "actor": {
                    "loss_agg_mode": "prompt-mean",
                    "strategy": "fsdp2",
                    "shuffle": False,
                    "policy_loss": {"loss_mode": "vanilla"},
                    "ppo_mini_batch_size": 2,
                    "data_loader_seed": 42,
                },
                "rollout": {"n": 2},
            },
        }
    )


def _plan(uids, mask, dp_size=1, prompts=2, responses=2):
    return plan_prompt_mean_batch(
        uids,
        mask.sum(-1).tolist(),
        [mask.shape[1] + 1] * len(uids),
        responses_per_prompt=responses,
        prompts_per_minibatch=prompts,
        dp_size=dp_size,
        seed=7,
    )


def _oracle(losses, mask, uids):
    """Independent literal definition: token mean within each prompt, then prompt mean."""
    means = []
    for uid in sorted(set(uids)):
        rows = [i for i, value in enumerate(uids) if value == uid]
        means.append((losses[rows] * mask[rows]).sum() / mask[rows].sum().clamp(min=1))
    return torch.stack(means).mean()


def test_prompt_mean_differs_from_token_and_sequence_mean():
    uids = ["a", "a", "b", "b"]
    mask = torch.tensor([[1, 0, 0, 0], [1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]])
    losses = torch.tensor([[1.0, 99, 99, 99], [3, 3, 3, 99], [5, 5, 99, 99], [9, 9, 9, 9]])
    _, weights = _plan(uids, mask)
    result = agg_loss(losses, mask, "prompt-mean", prompt_mean_weights=weights)
    assert result.item() == pytest.approx(((1 + 9) / 4 + (10 + 36) / 6) / 2)
    assert result != agg_loss(losses, mask, "token-mean")
    assert result != agg_loss(losses, mask, "seq-mean-token-mean")


@pytest.mark.parametrize("dp_size", [1, 2, 4, 16, 32])
def test_full_recipe_keeps_32_complete_prompts_per_optimizer_step(dp_size):
    # Deliberately scramble rows as the existing inference load balancer does.
    generator = torch.Generator().manual_seed(123)
    permutation = torch.randperm(4096, generator=generator).tolist()
    uids = [f"p{i // 16:04d}" for i in permutation]
    counts = [i % 16384 + 1 for i in permutation]
    order, weights = plan_prompt_mean_batch(
        uids,
        counts,
        [n + 10 for n in counts],
        responses_per_prompt=16,
        prompts_per_minibatch=32,
        dp_size=dp_size,
        seed=42,
    )
    assert sorted(order) == list(range(4096))
    seen = set()
    local_batch, local_mini = 4096 // dp_size, 512 // dp_size
    for step in range(8):
        rows = [
            i
            for rank in range(dp_size)
            for i in order[rank * local_batch + step * local_mini : rank * local_batch + (step + 1) * local_mini]
        ]
        groups = Counter(uids[i] for i in rows)
        assert len(groups) == 32 and set(groups.values()) == {16}
        assert not seen.intersection(groups)
        seen.update(groups)
        for uid in groups:
            group_rows = [i for i in rows if uids[i] == uid]
            assert sum(weights[i].item() * counts[i] for i in group_rows) == pytest.approx(1 / 32)
    assert len(seen) == 256


@pytest.mark.parametrize("dp_size", [1, 2, 4])
@pytest.mark.parametrize("micro_size", [1, 2, 4])
def test_clipped_ppo_gradients_match_grouped_objective(dp_size, micro_size):
    uids = ["a", "b", "a", "b", "c", "d", "c", "d"]
    mask = torch.tensor(
        [[1, 0, 0, 0], [1, 1, 1, 1], [1, 1, 1, 0], [1, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]]
    )
    order, weights = _plan(uids, mask, dp_size=dp_size, prompts=4)
    old = torch.full((8, 4), -2.0, dtype=torch.float64)
    offsets = torch.tensor([-0.5, 0.05, 0.6, 1.5], dtype=torch.float64).repeat(8, 1)
    logp = (old + offsets).requires_grad_()
    advantages = torch.tensor([1.0, -1, -0.5, 0.7, 0, 1, 0, -1], dtype=torch.float64)[:, None].expand_as(old)
    is_weights = torch.linspace(0.5, 1.5, 32, dtype=torch.float64).reshape(8, 4)
    ratio = (logp - old).exp()
    surrogate = torch.maximum(-advantages * ratio, -advantages * ratio.clamp(0.8, 1.2))
    surrogate = torch.where(advantages < 0, torch.minimum(surrogate, -3 * advantages), surrogate)
    expected = _oracle(surrogate * is_weights, mask, uids)
    (expected_gradient,) = torch.autograd.grad(expected, logp)

    actual = 0
    local_size = len(uids) // dp_size
    for rank in range(dp_size):
        rank_rows = order[rank * local_size : (rank + 1) * local_size]
        # Reverse each rank's rows to emulate dynamic microbatch repacking.
        rank_rows = rank_rows[::-1]
        for offset in range(0, local_size, micro_size):
            rows = rank_rows[offset : offset + micro_size]
            config = ActorConfig(strategy="fsdp2", use_dynamic_bsz=True, loss_agg_mode="prompt-mean", rollout_n=2)
            config.global_batch_info.update(dp_size=dp_size, prompt_mean_weights=weights[rows])
            loss, _ = compute_policy_loss_vanilla(
                old[rows],
                logp[rows],
                advantages[rows],
                mask[rows],
                "prompt-mean",
                config,
                rollout_is_weights=is_weights[rows],
            )
            actual = actual + loss / dp_size
    (actual_gradient,) = torch.autograd.grad(actual, logp)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_gradient, expected_gradient)


@pytest.mark.parametrize("packing_sp", [0, 1, 2])
def test_native_ppo_loss_forwards_row_weights_through_nested_microbatches(packing_sp):
    uids = ["a", "a", "b", "b"]
    lengths = [1, 3, 2, 4]
    masks = [torch.ones(n, dtype=torch.int64) for n in lengths]
    masks[2][1] = 0  # tool/rejected token
    padded_mask = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True)
    _, weights = _plan(uids, padded_mask)
    parameter = torch.tensor(0.12, requires_grad=True)
    config = ActorConfig(strategy="fsdp2", use_dynamic_bsz=True, loss_agg_mode="prompt-mean", rollout_n=2)
    data = TensorDict(
        {
            "prompts": torch.nested.as_nested_tensor(
                [torch.ones(1, dtype=torch.int64) for _ in uids], layout=torch.jagged
            ),
            "responses": torch.nested.as_nested_tensor(
                [torch.ones(n, dtype=torch.int64) for n in lengths], layout=torch.jagged
            ),
            "response_mask": torch.nested.as_nested_tensor(masks, layout=torch.jagged),
            "old_log_probs": torch.nested.as_nested_tensor(
                [torch.full((n,), -2.0) for n in lengths], layout=torch.jagged
            ),
            "advantages": torch.nested.as_nested_tensor(
                [torch.full((n,), float(i + 1)) for i, n in enumerate(lengths)], layout=torch.jagged
            ),
            "prompt_mean_weights": weights,
            "input_ids": torch.nested.as_nested_tensor(
                [torch.ones(n + 1, dtype=torch.int64) for n in lengths], layout=torch.jagged
            ),
        },
        batch_size=[4],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=int(padded_mask.sum()), global_batch_size=4)
    if packing_sp:
        from verl.workers.engine.utils import prepare_micro_batches

        tu.assign_non_tensor(data, use_dynamic_bsz=True, max_token_len_per_gpu=6 // packing_sp, sp_size=packing_sp)
        microbatches, _ = prepare_micro_batches(data)
    else:
        microbatches = tu.make_iterator(data, mini_batch_size=1, epochs=1, seed=7, dataloader_kwargs={"shuffle": True})
    loss = 0
    for micro in microbatches:
        n = micro["responses"].values().numel()
        # One prompt token: response logprobs occupy the first n shifted positions.
        outputs = {"log_probs": parameter.expand(n + len(micro)) - 2}
        partial_loss, metrics = ppo_loss(config, outputs, micro)
        loss = loss + partial_loss
        assert metrics["actor/pg_loss"].aggregate() == pytest.approx(partial_loss.item())
    response_losses = -(torch.arange(1.0, 5)[:, None].expand(4, 4)) * parameter.exp()
    expected = _oracle(response_losses, padded_mask, uids)
    torch.testing.assert_close(loss, expected)
    (actual_grad,) = torch.autograd.grad(loss, parameter, retain_graph=True)
    (expected_grad,) = torch.autograd.grad(expected, parameter)
    torch.testing.assert_close(actual_grad, expected_grad)


def test_controller_persists_weights_by_key_before_reordering(monkeypatch):
    import transfer_queue as tq

    keys = ["a_0_0", "b_0_0", "a_1_0", "b_1_0"]
    masks = [torch.ones(n, dtype=torch.int64) for n in [1, 2, 3, 4]]
    data = TensorDict(
        {"uid": ["a", "b", "a", "b"], "response_mask": torch.nested.as_nested_tensor(masks, layout=torch.jagged)},
        batch_size=[4],
    )
    batch = tq.KVBatchMeta(
        keys=keys.copy(),
        tags=[{"seq_len": n + 1} for n in [1, 2, 3, 4]],
        partition_id="train",
        fields=["uid", "response_mask"],
    )
    stored = {}
    monkeypatch.setattr(tq, "kv_batch_get", lambda **kwargs: data)

    def put(*, keys, partition_id, fields):
        stored.update(zip(keys, fields["prompt_mean_weights"].tolist(), strict=True))

    monkeypatch.setattr(tq, "kv_batch_put", put)
    result = prepare_prompt_mean_batch(batch, _config(), 2, step=1)
    assert sorted(result.keys) == sorted(keys)
    assert result.fields == ["uid", "response_mask", "prompt_mean_weights"]
    assert stored == pytest.approx({"a_0_0": 1 / 8, "a_1_0": 1 / 8, "b_0_0": 1 / 12, "b_1_0": 1 / 12})


@pytest.mark.parametrize(
    "override, message",
    [
        ("trainer.use_v1=false", "synchronous v1"),
        ("trainer.v1.trainer_mode=colocate_async", "synchronous v1"),
        ("actor_rollout_ref.actor.strategy=megatron", "FSDP"),
        ("actor_rollout_ref.actor.shuffle=true", "shuffle=false"),
        ("actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode", "vanilla"),
        ("distillation.enabled=true", "distillation"),
    ],
)
def test_unsupported_configs_fail_early(override, message):
    config = OmegaConf.merge(_config(), OmegaConf.from_dotlist([override]))
    with pytest.raises(ValueError, match=message):
        validate_prompt_mean_config(config)


def test_partial_groups_and_missing_weights_are_not_silently_normalized():
    with pytest.raises(ValueError, match="exactly rollout.n"):
        _plan(["a", "a", "b"], torch.ones(3, 2))
    with pytest.raises(ValueError, match="complete prompt minibatches"):
        _plan(["a", "a", "b", "b", "c", "c"], torch.ones(6, 2))
    with pytest.raises(ValueError, match="weights prepared"):
        agg_loss(torch.ones(2, 3), torch.ones(2, 3), "prompt-mean")


def test_native_trainer_prepares_actor_weights_and_prompt_entropy(monkeypatch):
    import transfer_queue as tq

    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    config = _config()
    config.algorithm = {}
    config.actor_rollout_ref.actor.update(
        {
            "calculate_entropy": False,
            "entropy_coeff": 0.0,
            "ppo_epochs": 1,
            "loss_scale_factor": None,
        }
    )
    config.actor_rollout_ref.rollout.update({"temperature": 1.0, "calculate_log_probs": False})
    lengths = [1, 2, 3, 4]
    masks = [torch.ones(n, dtype=torch.int64) for n in lengths]
    source = TensorDict(
        {
            "uid": ["a", "b", "a", "b"],
            "response_mask": torch.nested.as_nested_tensor(masks, layout=torch.jagged),
            "log_probs": torch.nested.as_nested_tensor(
                [torch.full((n + 1,), -2.0) for n in lengths], layout=torch.jagged
            ),
            "entropy": torch.nested.as_nested_tensor(
                [torch.full((n + 1,), float(i + 1)) for i, n in enumerate(lengths)], layout=torch.jagged
            ),
        },
        batch_size=[4],
    )
    batch = tq.KVBatchMeta(
        keys=["a_0_0", "b_0_0", "a_1_0", "b_1_0"], tags=[{"seq_len": n + 1} for n in lengths], partition_id="train"
    )
    stored = {}
    monkeypatch.setattr(tq, "kv_batch_get", lambda **kwargs: source.select(*kwargs["select_fields"]).clone())

    def put(*, keys, partition_id, fields):
        stored.update(fields)
        return batch

    monkeypatch.setattr(tq, "kv_batch_put", put)
    dispatched = []

    def update_actor(metadata):
        dispatched.append(metadata.keys.copy())
        assert "prompt_mean_weights" in stored
        return {"metrics": {"mfu": 0.0}}

    trainer = SimpleNamespace(
        config=config,
        global_steps=1,
        actor_rollout_wg=SimpleNamespace(
            _dispatch_info={"actor": [0, 0, 1, 1]},  # two DP ranks, two SP ranks each
            compute_log_prob=lambda metadata: metadata,
            update_actor=update_actor,
        ),
    )
    metrics = {}
    PPOTrainer._compute_old_log_prob(trainer, batch, metrics)
    assert metrics["actor/entropy"] == pytest.approx(((1 + 3 * 3) / 4 + (2 * 2 + 4 * 4) / 6) / 2)
    PPOTrainer._update_actor(trainer, batch, metrics)
    assert len(dispatched) == 1
    assert batch.extra_info["mini_batch_size"] == 4
    assert not batch.extra_info["dataloader_kwargs"]["shuffle"]
    torch.testing.assert_close(stored["prompt_mean_weights"], torch.tensor([1 / 8, 1 / 12, 1 / 8, 1 / 12]))


def _gloo_worker(rank, rendezvous, output):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        uids = ["a", "a", "b", "b"]
        mask = torch.tensor([[1.0, 0, 0, 0], [1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 1]])
        order, weights = _plan(uids, mask, dp_size=2)
        model = torch.nn.parallel.DistributedDataParallel(torch.nn.Linear(1, 1, bias=False))
        with torch.no_grad():
            model.module.weight.fill_(0.25)
        features = torch.arange(1.0, 17).reshape(4, 4)
        for row in order[rank * 2 : (rank + 1) * 2]:
            values = model(features[row].reshape(4, 1)).reshape(1, 4)
            agg_loss(
                values.square(),
                mask[row : row + 1],
                "prompt-mean",
                dp_size=2,
                prompt_mean_weights=weights[row : row + 1],
            ).backward()
        if rank == 0:
            torch.save(model.module.weight.grad, output)
    finally:
        dist.destroy_process_group()


def test_two_process_dp_gradient_matches_full_prompt_objective(tmp_path):
    rendezvous = f"file://{tmp_path / 'gloo-rendezvous'}"
    output = str(tmp_path / "gradient.pt")
    mp.spawn(_gloo_worker, args=(rendezvous, output), nprocs=2, join=True)
    mask = torch.tensor([[1.0, 0, 0, 0], [1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 1, 1]])
    parameter = torch.tensor(0.25, requires_grad=True)
    loss = _oracle((parameter * torch.arange(1.0, 17).reshape(4, 4)).square(), mask, ["a", "a", "b", "b"])
    loss.backward()
    torch.testing.assert_close(torch.load(output, weights_only=True).squeeze(), parameter.grad)
