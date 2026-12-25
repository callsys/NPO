"""Resolve the SC recipe against native Hydra and score-centering validation."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from integrations.azure.launch import make_overlay, validate_training_config
from integrations.azure.settings import load_profile, settings_for_run
from verl.utils.config import _validate_score_centering_config

REPO = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("recipe", "expected_is"),
    [("train_4node_token_mean_sc.sh", "token"), ("train_4node_token_mean_sc_only.sh", None)],
)
def test_score_centering_recipe_matches_native_contract(tmp_path, recipe, expected_is):
    arguments = tmp_path / "arguments.json"
    capture = tmp_path / "capture-python"
    capture.write_text(
        f"#!{sys.executable}\nimport json,sys\nfrom pathlib import Path\n"
        f"Path({str(arguments)!r}).write_text(json.dumps(sys.argv[1:]))\n"
    )
    capture.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON": str(capture),
        "MODEL_PATH": "Qwen/Qwen3-4B-Instruct-2507",
        "EXPERIMENT_NAME": "recipe-sc-test",
        "ACTOR_SP": "2",
        "ACTOR_TOKEN_BUDGET": "12288",
        "ROLLOUT_TP": "2",
        "MAX_PROMPT_LENGTH": "2048",
    }
    script = REPO / "integrations/azure/recipes/qwen3_4b_dapo" / recipe
    subprocess.run(["bash", str(script), "--dry-run"], env=env, check=True, capture_output=True, text=True)
    argv = json.loads(arguments.read_text())
    overrides = argv[argv.index("--") + 1 :]
    profile = load_profile()
    profile["local_root"] = str(tmp_path / "runs")
    settings = settings_for_run(profile, "recipe-sc-test")
    overlay = make_overlay(settings, profile, "recipe-sc-test", "ppo_trainer")
    overlay["hydra"] = {"searchpath": [f"file://{REPO / 'verl/trainer/config'}"]}
    config = validate_training_config(overlay, overrides, settings)
    _validate_score_centering_config(config)
    actor = config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    correction = config.algorithm.rollout_correction
    assert correction.score_centering and correction.bypass_mode
    assert correction.loss_type == "reinforce"
    assert correction.rollout_is == expected_is and correction.rollout_is_threshold == 2.0
    assert actor.policy_loss.rollout_correction.rollout_is == expected_is
    assert actor.policy_loss.rollout_correction.score_centering
    assert actor.policy_loss.rollout_correction.loss_type == "reinforce"
    assert not correction.rollout_is_batch_normalize and correction.rollout_rs is None
    assert actor.policy_loss.loss_mode == "bypass_mode"
    assert actor.loss_agg_mode == "token-mean"
    assert not actor.use_fused_kernels
    assert rollout.topk_log_probs == 128 and rollout.calculate_log_probs
    assert rollout.top_k == -1 and rollout.top_p == 1 and rollout.temperature == 1
    assert config.algorithm.adv_estimator == "grpo" and config.algorithm.norm_adv_by_std_in_grpo
    assert config.trainer.nnodes == 4 and config.trainer.n_gpus_per_node == 8
    assert config.data.train_batch_size * rollout.n == 4096
    assert actor.ppo_mini_batch_size * rollout.n == 512 and actor.ppo_epochs == 1
    assert config.trainer.total_training_steps == 2000
