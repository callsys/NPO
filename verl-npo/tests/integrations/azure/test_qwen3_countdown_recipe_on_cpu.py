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
"""The Qwen3-0.6B / Countdown recipe: problems, reward and the resolved paper setting."""

import importlib.util
import subprocess
import sys

import pytest

from integrations.azure.recipes.qwen3_06b_countdown import countdown
from tests.integrations.azure.test_qwen3_dapo_algo_recipe_on_cpu import EXPECTED, RECIPES, resolve
from verl.trainer.ppo.utils import need_reference_policy
from verl.utils.config import omega_conf_to_dataclass, validate_config

RECIPE = "../qwen3_06b_countdown/train_algo.sh"


def test_problems_are_seeded_and_solvable():
    first, again = countdown.rows(200, seed=0), countdown.rows(200, seed=0)
    assert first == again and first != countdown.rows(200, seed=1)
    for row in first:
        info = row["extra_info"]
        assert len(info["numbers"]) == 4 and all(1 <= n <= 100 for n in info["numbers"]) and 1 <= info["target"] <= 1000
        answer = f"<think>x</think><answer>{row['reward_model']['ground_truth']}</answer>"
        assert countdown.compute_score("countdown", answer, None, info) == {"score": 1.0, "acc": True}
        assert [m["role"] for m in row["prompt"]] == ["system", "user"]
        assert (
            str(info["numbers"]) in row["prompt"][1]["content"] and str(info["target"]) in row["prompt"][1]["content"]
        )


@pytest.mark.parametrize(
    "answer,correct",
    [
        ("<answer>(3 + 4) * (5 - 2)</answer>", True),
        ("<answer>1</answer><answer> (3 + 4) * (5 - 2) </answer>", True),  # the last answer counts
        ("<answer>21</answer>", False),  # the bare target does not use the numbers
        ("<answer>(3 + 4) * (5 - 2) + 2 - 2</answer>", False),  # a number used twice
        ("<answer>(3 + 4) * 3</answer>", False),  # numbers not all used
        ("<answer>3 ** 4 // 5 - 2</answer>", False),
        ("<answer>__import__('os')</answer>", False),
        ("<answer>(3 + 4 * (5 - 2</answer>", False),
        ("(3 + 4) * (5 - 2)", False),
        ("", False),
    ],
)
def test_reward_rule(answer, correct):
    result = countdown.compute_score("countdown", answer, None, {"numbers": [3, 4, 5, 2], "target": 21})
    assert result == {"score": 1.0 if correct else -1.0, "acc": correct}


def test_reward_rejects_decimal_concatenation_and_division_by_zero():
    assert countdown.compute_score("countdown", "<answer>1.2 * 5 + 4</answer>", None, {"numbers": [1, 2, 5, 4], "target": 10}) == {
        "score": -1.0,
        "acc": False,
    }
    assert countdown.compute_score("countdown", "<answer>1 / (2 - 2) + 5 + 4</answer>", None, {"numbers": [1, 2, 2, 5, 4], "target": 10}) == {
        "score": -1.0,
        "acc": False,
    }


def test_data_files(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    script = RECIPES.parent / "qwen3_06b_countdown/countdown.py"
    subprocess.run([sys.executable, str(script), "--output-dir", str(tmp_path), "--dataset-size", "300"], check=True)
    train, held_out = pq.read_table(tmp_path / "train.parquet"), pq.read_table(tmp_path / "eval.parquet")
    assert (train.num_rows, held_out.num_rows) == (236, 64)
    prompts = lambda table: {row["prompt"][1]["content"] for row in table.to_pylist()}
    assert train.to_pylist()[0] == countdown.rows(300)[64] and not prompts(train) & prompts(held_out)


@pytest.mark.parametrize("algo", list(EXPECTED))
def test_preset_resolves_to_the_paper_setting(tmp_path, algo):
    loss_mode, _, _, _, anchor, scope, alpha = EXPECTED[algo]
    config = resolve(tmp_path, RECIPE, algo, "--dry-run")
    validate_config(config, use_reference_policy=need_reference_policy(config), use_critic=False)
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    rollout = config.actor_rollout_ref.rollout
    # The algorithm is the same preset as on DAPO.
    assert actor.policy_loss.loss_mode == loss_mode
    assert (actor.policy_loss.npo_anchor, actor.policy_loss.npo_scope, actor.policy_loss.npo_anchor_mix) == (
        anchor,
        scope,
        alpha,
    )
    assert config.algorithm.adv_estimator == "grpo" and not config.algorithm.norm_adv_by_std_in_grpo
    assert actor.loss_agg_mode == "token-mean"
    # 64 prompts x 8 completions, one SGD step of 1e-2 per batch, 512 tokens in total.
    assert (config.data.train_batch_size, rollout.n, actor.ppo_mini_batch_size, actor.ppo_epochs) == (64, 8, 64, 1)
    assert (actor.optim.optimizer, actor.optim.lr, actor.optim.weight_decay) == ("SGD", 1e-2, 0)
    assert actor.optim.lr_scheduler_type == "constant" and actor.grad_clip >= 1e9
    assert rollout.max_model_len == 512 and config.data.max_response_length == 512
    assert config.data.apply_chat_template_kwargs == {"enable_thinking": False}
    assert rollout.temperature == 1 and rollout.top_p == 1 and rollout.top_k == -1
    assert config.reward.custom_reward_function.path.endswith("qwen3_06b_countdown/countdown.py")
    assert config.reward.custom_reward_function.name == "compute_score"
    assert config.trainer.val_before_train  # the step-0 held-out accuracy of the clean policy


@pytest.mark.parametrize("algo", list(EXPECTED))
def test_sampler_mismatch_is_off_by_default_and_set_by_environment(tmp_path, algo):
    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()
    rollout = resolve(tmp_path / "off", RECIPE, algo, "--dry-run").actor_rollout_ref.rollout
    assert (rollout.sampler_sync_every, rollout.sampler_weight_noise_scale) == (1, 0)
    rollout = resolve(
        tmp_path / "on",
        RECIPE,
        algo,
        "--dry-run",
        SAMPLER_SYNC_EVERY="65",
        SAMPLER_NOISE_SCALE="0.05",
        SAMPLER_NOISE_SEED="7",
    ).actor_rollout_ref.rollout
    assert (rollout.sampler_sync_every, rollout.sampler_weight_noise_scale, rollout.sampler_weight_noise_seed) == (
        65,
        0.05,
        7,
    )
    assert omega_conf_to_dataclass(rollout).sampler_sync_every == 65


@pytest.mark.parametrize("algo", list(EXPECTED))
@pytest.mark.parametrize("sync,noise", [("1", "0.05"), ("16", "0")], ids=["noise", "stale"])
def test_all_algorithms_share_the_u4_stress_conditions(tmp_path, algo, sync, noise):
    config = resolve(
        tmp_path,
        RECIPE,
        algo,
        "--dry-run",
        UPDATES_PER_STEP="4",
        SAMPLER_SYNC_EVERY=sync,
        SAMPLER_NOISE_SCALE=noise,
        SAMPLER_NOISE_SEED="0",
    )
    rollout, actor = config.actor_rollout_ref.rollout, config.actor_rollout_ref.actor
    assert (rollout.sampler_sync_every, rollout.sampler_weight_noise_scale, rollout.sampler_weight_noise_seed) == (
        int(sync),
        float(noise),
        0,
    )
    assert (config.data.train_batch_size, rollout.n, actor.ppo_mini_batch_size) == (64, 8, 16)
    assert (actor.optim.optimizer, actor.optim.lr) == ("SGD", 1e-2)
    assert actor.policy_loss.loss_mode == EXPECTED[algo][0]
    if algo == "grpo":
        assert not (config.algorithm.rollout_correction or {}).get("bypass_mode", False)


def test_grpo_sampler_trailing_overrides_take_precedence(tmp_path):
    rollout = resolve(
        tmp_path,
        RECIPE,
        "grpo",
        "--dry-run",
        "actor_rollout_ref.rollout.sampler_sync_every=3",
        "actor_rollout_ref.rollout.sampler_weight_noise_scale=0.02",
        "actor_rollout_ref.rollout.sampler_weight_noise_seed=9",
        SAMPLER_SYNC_EVERY="16",
        SAMPLER_NOISE_SCALE="0.05",
        SAMPLER_NOISE_SEED="7",
    ).actor_rollout_ref.rollout
    assert (rollout.sampler_sync_every, rollout.sampler_weight_noise_scale, rollout.sampler_weight_noise_seed) == (
        3,
        0.02,
        9,
    )


@pytest.mark.parametrize("updates,prompts", [("1", 64), ("4", 16), ("8", 8)])
def test_updates_per_step_splits_the_same_batch(tmp_path, updates, prompts):
    config = resolve(tmp_path, RECIPE, "bpo-v2", "--dry-run", UPDATES_PER_STEP=updates)
    actor = config.actor_rollout_ref.actor
    assert (config.data.train_batch_size, actor.ppo_mini_batch_size, actor.ppo_epochs) == (64, prompts, 1)
    # Full HF weights are exported with every checkpoint for the OOD KL evaluation.
    assert list(actor.checkpoint.save_contents) == ["model", "optimizer", "extra", "hf_model"]


def test_updates_per_step_must_divide_the_batch(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as error:
        resolve(tmp_path, RECIPE, "bpo-v2", "--dry-run", UPDATES_PER_STEP="3")
    assert "UPDATES_PER_STEP" in error.value.stderr


def load_ood_kl():
    spec = importlib.util.spec_from_file_location("countdown_ood_kl", RECIPES.parent / "qwen3_06b_countdown/ood_kl.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ood_kl_matches_the_definition_and_aggregates_per_trajectory(tmp_path):
    import torch

    ood_kl = load_ood_kl()
    torch.manual_seed(0)
    reference, policy = torch.randn(5, 11, dtype=torch.float64), torch.randn(5, 11, dtype=torch.float64)
    values = ood_kl.token_kl(reference, policy)
    p, r = policy.softmax(-1), reference.softmax(-1)
    torch.testing.assert_close(values["kl_policy_to_ref"].double(), (p * (p / r).log()).sum(-1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(values["kl_ref_to_policy"].double(), (r * (r / p).log()).sum(-1), atol=1e-5, rtol=1e-5)
    assert ood_kl.token_kl(reference, reference)["kl_policy_to_ref"].abs().max() < 1e-6
    rows = [
        {"num_response_tokens": 1, "kl_policy_to_ref": 0.4, "kl_ref_to_policy": 0.2},
        {"num_response_tokens": 3, "kl_policy_to_ref": 0.0, "kl_ref_to_policy": 0.6},
    ]
    result = ood_kl.aggregate(rows)
    assert (result["num_trajectories"], result["num_response_tokens"]) == (2, 4)
    assert result["kl_policy_to_ref"] == pytest.approx(0.2) and result["kl_ref_to_policy"] == pytest.approx(0.4)
    assert result["kl_policy_to_ref_token_mean"] == pytest.approx(0.1)
    # Incomplete HF exports fail closed instead of being silently dropped.
    for step, complete in ((20, True), (5, True), (9, False)):
        directory = tmp_path / f"global_step_{step}/actor/huggingface"
        directory.mkdir(parents=True)
        (directory / "config.json").write_text("{}")
        if complete:
            (directory / "model-00001-of-00001.safetensors").write_bytes(b"x")
    with pytest.raises(ValueError, match="Incomplete or missing HF export.*\\[9\\]"):
        ood_kl.checkpoint_dirs(tmp_path)
    (tmp_path / "global_step_9/actor/huggingface/model-00001-of-00001.safetensors").write_bytes(b"x")
    assert list(ood_kl.checkpoint_dirs(tmp_path, expected_steps=[5, 9, 20])) == [5, 9, 20]
    with pytest.raises(ValueError, match="Missing expected checkpoint steps.*\\[30\\]"):
        ood_kl.checkpoint_dirs(tmp_path, expected_steps=[5, 9, 20, 30])
