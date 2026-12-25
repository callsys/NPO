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
"""The training recipe (integrations/azure/recipes/train.sh) and the job coordinator (launcher/cluster.py)."""

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra

from integrations.azure.storage import BlobNotFound
from verl.trainer.ppo.utils import need_reference_policy
from verl.utils.config import validate_config

REPO = Path(__file__).resolve().parents[3]
RECIPE = REPO / "integrations/azure/recipes/train.sh"
ALGORITHMS = ["npo", "grpo", "grpo-no-recompute", "gspo", "sc", "tis-sc", "bpo-paper"]
# The environment of experiments/countdown_35b/npo/job.yaml that the recipe reads.
SETTINGS = {
    "TASK": "countdown-async",
    "NPO_ALPHA": "0.90",
    "NPO_BETA": "0.99",
    "EMA_UPDATE_EVERY_UPDATES": "1",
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
}


def overrides(tmp_path, algo, **changes):
    """The Hydra overrides the recipe passes to the trainer."""
    capture = tmp_path / "capture.sh"
    capture.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n")
    capture.chmod(0o755)
    env = {"PATH": os.environ["PATH"], **SETTINGS, **changes, "PYTHON": str(capture)}
    result = subprocess.run(["bash", str(RECIPE), algo, "--dry-run"], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()
    return lines[lines.index("--") + 1 :]


def effective(lines):
    return {key.lstrip("+"): value for key, _, value in (line.partition("=") for line in lines)}


def composed(lines):
    GlobalHydra.instance().clear()
    with initialize_config_dir(config_dir=str(REPO / "verl/trainer/config"), version_base=None):
        return compose(config_name="ppo_trainer", overrides=lines)


@pytest.mark.parametrize("algo", ALGORITHMS)
@pytest.mark.parametrize("task", ["countdown-async", "dapo-aime-async", "agentic-async"])
def test_every_preset_composes_and_passes_validation(tmp_path, algo, task):
    lines = overrides(tmp_path, algo, TASK=task)
    config = composed(lines)
    validate_config(config, need_reference_policy(config), False)
    assert need_reference_policy(config) == (algo == "npo")
    assert config.trainer.v1.trainer_mode == "separate_async"
    assert config.actor_rollout_ref.actor.loss_agg_mode == "token-mean"
    assert config.actor_rollout_ref.rollout.sampler_weight_quant == "fp4"
    assert config.actor_rollout_ref.rollout.async_partial_chunk_tokens == 512
    assert config.trainer.total_training_steps == 100 and config.data.train_batch_size == 512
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

    def mirrored(**values):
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
        "actor_rollout_ref.actor.policy_loss.npo_ema_update_every": "1",
        **mirrored(loss_type="npo", score_centering="false"),
    }


def test_recipe_rejects_unknown_methods_tasks_and_inconsistent_schedules(tmp_path):
    for algo, changes in (
        ("bpo", {}),
        ("npo", {"TASK": "gsm8k"}),
        ("npo", {"TOTAL_POLICY_UPDATES": "3201"}),
        ("npo", {"ACTOR_TOKEN_BUDGET": "1024"}),
    ):
        env = {"PATH": os.environ["PATH"], **SETTINGS, **changes, "PYTHON": "true"}
        result = subprocess.run(["bash", str(RECIPE), algo, "--dry-run"], env=env, capture_output=True, text=True)
        assert result.returncode == 2, (algo, changes, result.stderr)
    # No silent default for a setting of the experiment: a missing one stops the launch, for the
    # shared settings and for the settings of a method alike.
    for algo, missing in (
        ("npo", "ACTOR_LR"),
        ("npo", "NPO_BETA"),
        ("npo", "NPO_ALPHA"),
        ("npo", "EMA_UPDATE_EVERY_UPDATES"),
        ("tis-sc", "TIS_THRESHOLD"),
        ("grpo", "SAMPLER_WEIGHT_QUANT"),
    ):
        env = {"PATH": os.environ["PATH"], **SETTINGS, "PYTHON": "true"}
        del env[missing]
        result = subprocess.run(["bash", str(RECIPE), algo, "--dry-run"], env=env, capture_output=True, text=True)
        assert result.returncode != 0 and missing in result.stderr, (algo, missing)


def test_data_files_are_fixed_by_the_data_directory(tmp_path):
    lines = effective(overrides(tmp_path, "npo", TRAIN_FILE="/other/train.parquet", VAL_FILE="/other/eval.parquet"))
    assert lines["data.train_files"] == "/path/to/data/train.parquet"
    assert lines["data.val_files"] == "/path/to/data/eval.parquet"


def load_cluster():
    spec = importlib.util.spec_from_file_location("launcher_cluster", REPO / "launcher/cluster.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "env,message",
    [
        ({"ALGO": "bpo", "TASK": "countdown-async"}, "ALGO must be one of"),
        ({"ALGO": "sc", "TASK": "countdown"}, "TASK must be one of"),
        (
            {
                "ALGO": "npo",
                "TASK": "countdown-async",
                "RESUME_RUN": "sc-countdown-async-20261201-000000Z-0a1b2c3d",
                "RESUME_STEP": "10",
            },
            "not trained",
        ),
        ({"ALGO": "npo", "TASK": "countdown-async", "RESUME_RUN": "npo-countdown-async-x"}, "together"),
    ],
)
def test_cluster_rejects_unknown_settings_and_cross_method_resume(monkeypatch, env, message):
    cluster = load_cluster()
    for key, value in {"NNODES": "4", "NGPUS_PER_NODE": "8", "TOTAL_STEPS": "20", "SAVE_FREQ": "10", **env}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(cluster.socket, "gethostname", lambda: "node-1")
    monkeypatch.setattr(cluster.socket, "gethostbyname", lambda name: "127.0.0.1")
    monkeypatch.setattr(cluster, "TCPStore", lambda *a, **k: pytest.fail("rendezvous must not start"))
    with pytest.raises(ValueError, match=message):
        cluster.main()


class FakeBlob:
    """In-memory stand-in for the run's Blob prefix."""

    def __init__(self, objects=None):
        self.objects = dict(objects or {})

    def put_json(self, key, value):
        self.objects[key] = json.loads(json.dumps(value))

    def get_json(self, key):
        if key not in self.objects:
            raise BlobNotFound(key)
        return self.objects[key]


def test_resume_is_bound_to_the_settings_that_define_the_experiment(monkeypatch, tmp_path, capsys):
    cluster = load_cluster()
    (tmp_path / "SOURCE_REVISION").write_text("aaaa\n")
    settings = {**SETTINGS, "ALGO": "npo", "EXTRA_OVERRIDES": "", "MODEL_BLOB_DIR": "repo@rev", "NNODES": "4"}
    for key, value in {**settings, "BATCH_CODE": str(tmp_path)}.items():
        monkeypatch.setenv(key, value)
    blob = FakeBlob()
    cluster.bind_identity(blob, "")
    recorded = blob.objects[cluster.IDENTITY_KEY]
    assert recorded["ALGO"] == "npo" and recorded["NPO_BETA"] == "0.99" and recorded["source_revision"] == "aaaa"
    # Run length and frequencies are not part of the identity: an unchanged resume passes.
    for key in ("TOTAL_POLICY_UPDATES", "TOTAL_STEPS", "EVAL_EVERY_UPDATES", "SAVE_FREQ"):
        monkeypatch.setenv(key, "400")
    cluster.bind_identity(blob, "npo-countdown-async-x")
    # Same method and run name, but the objective, its inputs or the layout change.
    changes = {
        "NPO_BETA": "0.96",
        "NPO_ALPHA": "0.5",
        "ACTOR_LR": "5e-6",
        "ASYNC_PARTIAL_CHUNK_TOKENS": "256",
        "SAMPLER_WEIGHT_QUANT": "none",
        "EXTRA_OVERRIDES": "data.seed=7",
        "MODEL_BLOB_DIR": "repo@other",
        "NNODES": "8",
    }
    for key, value in changes.items():
        monkeypatch.setenv(key, value)
        with pytest.raises(ValueError, match=f"Resume would change the experiment.*{key}"):
            cluster.bind_identity(blob, "npo-countdown-async-x")
        monkeypatch.setenv(key, settings[key])
    assert blob.objects[cluster.IDENTITY_KEY] == recorded  # a refused resume never rewrites the record
    # A different source revision is reported, not refused.
    (tmp_path / "SOURCE_REVISION").write_text("bbbb\n")
    capsys.readouterr()
    cluster.bind_identity(blob, "npo-countdown-async-x")
    assert "RESUME_SOURCE_CHANGED aaaa -> bbbb" in capsys.readouterr().out
    # A run without a record cannot be verified.
    with pytest.raises(RuntimeError, match="cannot be verified"):
        cluster.bind_identity(FakeBlob(), "npo-countdown-async-x")
    # The first job of an automatically resumed run creates the record.
    fresh = FakeBlob()
    cluster.bind_identity(fresh, "npo-countdown-async-x", create_if_missing=True)
    assert fresh.objects[cluster.IDENTITY_KEY]["ALGO"] == "npo"


def test_identity_covers_every_setting_the_recipe_reads():
    cluster = load_cluster()
    # Run length and frequencies, and paths and names that differ between a run and its resume.
    not_identity = {
        "TOTAL_POLICY_UPDATES", "EVAL_EVERY_UPDATES", "SAVE_EVERY_UPDATES", "MODEL_PATH", "DATA_DIR",
        "MATH_REWARD_FILE", "EXPERIMENT_NAME", "RESUME_RUN", "PYTHON", "RAY_ADDRESS", "AZURE_PROFILE",
    }
    assert "TRAIN_FILE" not in RECIPE.read_text() and "VAL_FILE" not in RECIPE.read_text()
    read = set(re.findall(r"${([A-Z][A-Z0-9_]*):[-?]", RECIPE.read_text()))
    assert read - not_identity <= set(cluster.IDENTITY_ENV), sorted(read - not_identity - set(cluster.IDENTITY_ENV))
    assert "ALGO" in cluster.IDENTITY_ENV
