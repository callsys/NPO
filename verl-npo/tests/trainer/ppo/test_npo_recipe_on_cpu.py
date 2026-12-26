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
"""The training command of every method and task, examples/npo_trainer/train.sh."""

import os
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from verl.trainer.ppo.utils import need_reference_policy
from verl.utils.config import validate_config

REPO = Path(__file__).resolve().parents[3]
RECIPE = REPO / "examples/npo_trainer/train.sh"
ALGORITHMS = ["npo", "grpo", "grpo-no-recompute", "gspo", "sc", "tis-sc", "bpo-paper"]
# The settings of the paper's NPO run on Countdown.
SETTINGS = {
    "TASK": "countdown-async",
    "NPO_ALPHA": "0.90",
    "NPO_BETA": "0.99",
    "TIS_THRESHOLD": "2.0",
    "TOTAL_POLICY_UPDATES": "3200",
    "PROMPTS_PER_UPDATE": "16",
    "WEIGHT_SYNC_EVERY_UPDATES": "32",
    "ASYNC_WARMUP_CYCLES": "6",
    "MAX_STALENESS_CYCLES": "16",
    "SAMPLER_WEIGHT_QUANT": "fp4",
    "SAMPLER_WEIGHT_QUANT_GROUP_SIZE": "128",
    "ENABLE_THINKING": "true",
    "MAX_RESPONSE_LENGTH": "4096",
    "ASYNC_PARTIAL_CHUNK_TOKENS": "512",
    "EVAL_EVERY_UPDATES": "160",
    "ONLINE_NLL_DOCS": "80",
    "ONLINE_NLL_MAX_TOKENS": "512",
    "VAL_BATCH_SIZE": "64",
    "OPTIMIZER": "AdamW",
    "ACTOR_LR": "2e-6",
    "ACTOR_SP": "2",
    "ROLLOUT_TP": "2",
    "ROLLOUT_MAX_NUM_SEQS": "128",
    "ROLLOUT_GPU_MEM_UTIL": "0.75",
    "ACTOR_TOKEN_BUDGET": "8192",
    "TRAINER_NNODES": "2",
    "TRAINER_GPUS_PER_NODE": "8",
    "ROLLOUT_NNODES": "2",
    "ROLLOUT_GPUS_PER_NODE": "8",
    "MODEL_PATH": "/path/to/model",
    "DATA_DIR": "/path/to/data",
    "MATH_REWARD_FILE": "/path/to/math_reward.py",
    "EXPERIMENT_NAME": "unit-test",
    "OUTPUT_DIR": "/path/to/output",
}
# Additional settings of the agentic task (experiments/agentic_35b).
AGENTIC = {
    "AGENTIC_ALFWORLD_MAX_STEPS": "15",
    "AGENTIC_SOKOBAN_MAX_STEPS": "15",
    "AGENTIC_WEBSHOP_MAX_STEPS": "10",
    "AGENTIC_MAX_TOKENS_PER_TURN": "512",
    "AGENTIC_SOKOBAN_DIM": "6",
    "AGENTIC_SOKOBAN_BOXES": "2",
    "AGENTIC_WEBSHOP_SUBSET": "10k",
    "ALFWORLD_DATA": "/path/to/alfworld",
    "WEBSHOP_DATA_DIR": "/path/to/webshop",
}


def overrides(tmp_path, algo, **changes):
    """The Hydra overrides the recipe passes to the trainer."""
    env = {"PATH": os.environ["PATH"], **SETTINGS, **changes}
    result = subprocess.run(["bash", str(RECIPE), algo, "--dry-run"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def effective(lines):
    return {key.lstrip("+"): value for key, _, value in (line.partition("=") for line in lines)}


def composed(lines):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(REPO / "verl/trainer/config"), version_base=None):
        return compose(config_name="ppo_trainer", overrides=lines)


@pytest.mark.parametrize("algo", ALGORITHMS)
@pytest.mark.parametrize("task", ["countdown-async", "dapo-aime-async", "agentic-async"])
def test_every_preset_composes_and_passes_validation(tmp_path, algo, task):
    lines = overrides(tmp_path, algo, TASK=task, **(AGENTIC if task == "agentic-async" else {}))
    config = composed(lines)
    env_vars = config.ray_kwargs.ray_init.runtime_env.env_vars
    assert env_vars.VERL_FILE_LOGGER_PATH == "/path/to/output/metrics.jsonl"
    assert ("AGENTIC_SOKOBAN_DIM" in env_vars) == (task == "agentic-async")
    validate_config(config, need_reference_policy(config), False)
    assert need_reference_policy(config) == (algo == "npo")
    assert config.trainer.v1.trainer_mode == "separate_async"
    assert config.actor_rollout_ref.actor.loss_agg_mode == "token-mean"
    assert config.actor_rollout_ref.rollout.sampler_weight_quant == "fp4"
    assert config.actor_rollout_ref.rollout.async_partial_chunk_tokens == 512
    assert config.trainer.total_training_steps == 100 and config.data.train_batch_size == 512
    assert config.trainer.general_nll.enable and config.trainer.general_nll.corpus_file.endswith("general_corpus.py")
    assert list(config.trainer.logger) == ["console", "file"] and config.trainer.save_freq == -1
    assert config.algorithm.norm_adv_by_std_in_grpo == (algo == "bpo-paper")


def test_methods_differ_only_in_their_own_block(tmp_path):
    base = effective(overrides(tmp_path, "grpo"))
    assert "actor_rollout_ref.actor.policy_loss.loss_mode" not in base
    assert "algorithm.rollout_correction.bypass_mode" not in base  # old log-probs recomputed by the trainer

    def difference(algo):
        other = effective(overrides(tmp_path, algo))
        assert all(other[key] == value for key, value in base.items() if key not in other or other[key] == value)
        return {key: value for key, value in other.items() if base.get(key) != value}

    assert difference("grpo-no-recompute") == {
        "algorithm.rollout_correction.bypass_mode": "true",
        "actor_rollout_ref.rollout.logprobs_mode": "processed_logprobs",
    }
    assert difference("gspo") == {
        "actor_rollout_ref.actor.policy_loss.loss_mode": "gspo",
        "actor_rollout_ref.actor.clip_ratio_low": "3e-4",
        "actor_rollout_ref.actor.clip_ratio_high": "4e-4",
        "actor_rollout_ref.actor.clip_ratio_c": "10.0",
    }
    correction = {
        "bypass_mode": "true",
        "rollout_is": "null",
        "rollout_is_threshold": "2.0",
        "rollout_is_batch_normalize": "false",
        "rollout_rs": "null",
        "rollout_rs_threshold": "null",
    }

    def mirrored(**values):  # the trainer and the actor read the same correction settings
        return {
            f"{prefix}.{key}": value
            for prefix in ("algorithm.rollout_correction", "actor_rollout_ref.actor.policy_loss.rollout_correction")
            for key, value in {**correction, **values}.items()
        }

    head = {
        "actor_rollout_ref.actor.use_fused_kernels": "false",
        "actor_rollout_ref.rollout.logprobs_mode": "processed_logprobs",
        "actor_rollout_ref.rollout.topk_log_probs": "128",
    }
    assert difference("sc") == {
        **head,
        "actor_rollout_ref.actor.policy_loss.loss_mode": "bypass_mode",
        **mirrored(loss_type="reinforce", score_centering="true"),
    }
    assert difference("tis-sc") == {
        **head,
        "actor_rollout_ref.actor.policy_loss.loss_mode": "bypass_mode",
        **mirrored(loss_type="reinforce", score_centering="true", rollout_is="token"),
    }
    assert difference("bpo-paper") == {
        "algorithm.norm_adv_by_std_in_grpo": "true",
        "actor_rollout_ref.rollout.logprobs_mode": "processed_logprobs",
        "actor_rollout_ref.actor.policy_loss.loss_mode": "bpo",
        "actor_rollout_ref.actor.policy_loss.bpo_epsilon": "0.1",
        "actor_rollout_ref.actor.policy_loss.bpo_weight_cap": "3.0",
        **mirrored(loss_type="bpo", score_centering="false"),
    }
    assert difference("npo") == {
        **head,
        "actor_rollout_ref.actor.policy_loss.loss_mode": "npo",
        "actor_rollout_ref.actor.policy_loss.npo_beta": "0.99",
        "actor_rollout_ref.actor.policy_loss.npo_alpha": "0.90",
        **mirrored(loss_type="npo", score_centering="false"),
    }


def test_recipe_rejects_unknown_methods_tasks_and_inconsistent_schedules(tmp_path):
    for algo, changes in (
        ("bpo", {}),
        ("npo", {"TASK": "gsm8k"}),
        ("npo", {"TOTAL_POLICY_UPDATES": "3201"}),
        ("npo", {"ACTOR_TOKEN_BUDGET": "1024"}),
    ):
        env = {"PATH": os.environ["PATH"], **SETTINGS, **changes}
        result = subprocess.run(["bash", str(RECIPE), algo, "--dry-run"], env=env, capture_output=True, text=True)
        assert result.returncode == 2, (algo, changes, result.stderr)
    # No silent default for a setting of the experiment: a missing one stops the launch, for the
    # shared settings and for the settings of a method alike.
    for algo, missing in (
        ("npo", "ACTOR_LR"),
        ("npo", "NPO_BETA"),
        ("npo", "NPO_ALPHA"),
        ("tis-sc", "TIS_THRESHOLD"),
        ("grpo", "SAMPLER_WEIGHT_QUANT"),
        ("grpo", "AGENTIC_WEBSHOP_MAX_STEPS"),
    ):
        env = {"PATH": os.environ["PATH"], **SETTINGS, **AGENTIC}
        if missing.startswith("AGENTIC_"):
            env["TASK"] = "agentic-async"
        del env[missing]
        result = subprocess.run(["bash", str(RECIPE), algo, "--dry-run"], env=env, capture_output=True, text=True)
        assert result.returncode != 0 and missing in result.stderr, (algo, missing)


def test_data_files_are_fixed_by_the_data_directory(tmp_path):
    lines = effective(overrides(tmp_path, "npo", TRAIN_FILE="/other/train.parquet", VAL_FILE="/other/eval.parquet"))
    assert lines["data.train_files"] == "/path/to/data/train.parquet"
    assert lines["data.val_files"] == "/path/to/data/eval.parquet"


def test_only_tis_sc_reads_the_truncation_threshold(tmp_path):
    key = "algorithm.rollout_correction.rollout_is_threshold"
    assert effective(overrides(tmp_path, "tis-sc", TIS_THRESHOLD="3.0"))[key] == "3.0"
    for algo in ("sc", "npo", "bpo-paper"):
        assert effective(overrides(tmp_path, algo, TIS_THRESHOLD="3.0"))[key] == "2.0"
