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
"""Resolve every preset of the unified train_algo.sh entry against the native config contract."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from integrations.azure.launch import make_overlay, validate_training_config
from integrations.azure.settings import load_profile, settings_for_run
from verl.trainer.config.algorithm import RolloutCorrectionConfig
from verl.trainer.ppo.utils import need_reference_policy
from verl.utils.config import omega_conf_to_dataclass, validate_config

RECIPES = Path(__file__).resolve().parents[3] / "integrations/azure/recipes/qwen3_4b_dapo"
REPO = RECIPES.parents[3]

# algo -> (loss_mode, loss_type, rollout_is, score_centering, anchor, scope, alpha)
EXPECTED = {
    "grpo": ("vanilla", None, None, False, "sampler", "sequence", 1.0),
    "sc": ("bypass_mode", "reinforce", None, True, "sampler", "sequence", 1.0),
    "tis-sc": ("bypass_mode", "reinforce", "token", True, "sampler", "sequence", 1.0),
    "bpo-sampler": ("npo", "npo", None, False, "sampler", "sequence", 1.0),
    "bpo-trainer": ("npo", "npo", None, False, "trainer", "sequence", 1.0),
    "bpo-v2": ("npo", "npo", None, False, "trainer", "token", 1.0),
    "bpo-v2-alpha": ("npo", "npo", None, False, "trainer", "token", 0.5),
}
ALGORITHM_ENV = ("NPO_ANCHOR_MIX", "NPO_ANCHOR", "NPO_TOPK", "NPO_KL_CHUNK_SIZE", "NPO_SCOPE")


def resolve(tmp_path, script, *arguments, **extra_env):
    capture = tmp_path / "capture-python"
    # Capture argv without a platform-specific Python shebang (also works in Git Bash).
    capture.write_text('#!/usr/bin/env bash\nprintf "%s\\0" "$@"\n', newline="\n")
    capture.chmod(0o755)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in (
            *ALGORITHM_ENV,
            "TIS_THRESHOLD",
            "SAMPLER_TOPK",
            "SAMPLER_SYNC_EVERY",
            "SAMPLER_NOISE_SCALE",
            "SAMPLER_NOISE_SEED",
        )
    }
    env.update(
        PYTHON=capture.as_posix(),
        MODEL_PATH="Qwen/Qwen3-4B-Instruct-2507",
        EXPERIMENT_NAME="recipe-algo-test",
        NNODES="4",
        NGPUS_PER_NODE="8",
        ACTOR_SP="1",
        ACTOR_TOKEN_BUDGET="24576",
        ROLLOUT_TP="1",
        MAX_PROMPT_LENGTH="2048",
        **extra_env,
    )
    result = subprocess.run(
        [shutil.which("bash") or "bash", (RECIPES / script).as_posix(), *arguments],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    argv = result.stdout.split("\0")[:-1]
    profile = load_profile()
    profile["local_root"] = str(tmp_path / "runs")
    settings = settings_for_run(profile, "recipe-algo-test")
    overlay = make_overlay(settings, profile, "recipe-algo-test", "ppo_trainer")
    overlay["hydra"] = {"searchpath": [f"file://{REPO / 'verl/trainer/config'}"]}
    return validate_training_config(overlay, argv[argv.index("--") + 1 :], settings)


@pytest.mark.parametrize("algo", list(EXPECTED))
def test_preset_resolves_to_its_documented_algorithm(tmp_path, algo):
    loss_mode, loss_type, rollout_is, centering, anchor, scope, alpha = EXPECTED[algo]
    config = resolve(tmp_path, "train_algo.sh", algo, "--dry-run")
    validate_config(config, use_reference_policy=need_reference_policy(config), use_critic=False)
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    policy, rollout = actor.policy_loss, config.actor_rollout_ref.rollout
    assert policy.loss_mode == loss_mode
    assert (policy.npo_anchor, policy.npo_scope, policy.npo_anchor_mix) == (anchor, scope, alpha)
    assert need_reference_policy(config) == (alpha < 1)
    if loss_type is None:
        assert not (config.algorithm.rollout_correction or {}).get("bypass_mode", False)
    else:
        for correction in (config.algorithm.rollout_correction, policy.rollout_correction):
            assert correction["bypass_mode"] and correction["loss_type"] == loss_type
            assert correction["rollout_is"] == rollout_is and correction["rollout_is_threshold"] == 2.0
            assert correction["score_centering"] == centering
            assert correction["rollout_rs"] is None and not correction["rollout_is_batch_normalize"]
        assert rollout.topk_log_probs == 128 and rollout.logprobs_mode == "processed_logprobs"
        assert not actor.use_fused_kernels
    # Shared by every algorithm: the comparison only varies the override list above.
    assert config.algorithm.adv_estimator == "grpo" and not config.algorithm.norm_adv_by_std_in_grpo
    assert actor.loss_agg_mode == "token-mean" and actor.loss_scale_factor is None
    assert not actor.use_kl_loss and not config.algorithm.use_kl_in_reward and actor.entropy_coeff == 0
    assert rollout.calculate_log_probs and rollout.temperature == 1 and rollout.top_p == 1 and rollout.top_k == -1
    assert config.data.train_batch_size * rollout.n == 4096 and actor.ppo_mini_batch_size * rollout.n == 512
    assert actor.optim.lr == 1e-6 and actor.ppo_epochs == 1
    assert config.trainer.nnodes == 4 and config.trainer.n_gpus_per_node == 8


@pytest.mark.parametrize(
    "algo,legacy,env",
    [
        ("sc", "train_4node_token_mean_sc_only.sh", {}),
        ("tis-sc", "train_4node_token_mean_sc.sh", {}),
        ("bpo-sampler", "train_npo_residual.sh", {}),
        ("bpo-trainer", "train_npo_dual_anchor.sh", {"NPO_ANCHOR": "trainer", "NPO_ANCHOR_MIX": "1.0"}),
        ("bpo-v2", "train_npo_v2.sh", {}),
        ("bpo-v2-alpha", "train_npo_v2.sh", {"NPO_ANCHOR_MIX": "0.5"}),
    ],
)
def test_preset_selects_the_same_policy_loss_as_the_legacy_recipe(tmp_path, algo, legacy, env):
    (tmp_path / "new").mkdir()
    (tmp_path / "old").mkdir()
    new = resolve(tmp_path / "new", "train_algo.sh", algo, "--dry-run")
    old = resolve(tmp_path / "old", legacy, "--dry-run", **env)

    # Compare after filling defaults: the unified entry spells every correction field out.
    def normalized(config):
        policy = dict(vars(omega_conf_to_dataclass(config.actor_rollout_ref.actor).policy_loss))
        mirrors = (policy.pop("rollout_correction"), config.algorithm.rollout_correction)
        return policy, [RolloutCorrectionConfig(**dict(mirror)) for mirror in mirrors]

    assert normalized(new) == normalized(old)
    # Only the loss and the correction are compared. The advantage is NOT the same for the
    # legacy score-centering recipes: they normalize by the group std, the unified entry does not,
    # so their archived results are a different experiment.
    assert not new.algorithm.norm_adv_by_std_in_grpo
    assert old.algorithm.norm_adv_by_std_in_grpo == (algo in ("sc", "tis-sc"))


def test_environment_knobs_and_trailing_overrides_take_effect(tmp_path):
    config = resolve(
        tmp_path,
        "train_algo.sh",
        "bpo-v2-alpha",
        "--dry-run",
        "trainer.total_training_steps=3",
        NPO_ANCHOR_MIX="0.2",
        SAMPLER_TOPK="64",
    )
    policy = config.actor_rollout_ref.actor.policy_loss
    assert policy.npo_anchor_mix == 0.2
    assert config.actor_rollout_ref.rollout.topk_log_probs == 64 and config.trainer.total_training_steps == 3


def test_unknown_algorithm_is_rejected(tmp_path):
    with pytest.raises(subprocess.CalledProcessError) as error:
        resolve(tmp_path, "train_algo.sh", "bpo-v3", "--dry-run")
    assert "unknown algorithm" in error.value.stderr
