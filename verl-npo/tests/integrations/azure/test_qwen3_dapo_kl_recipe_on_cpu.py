"""Check that KL changes the original GRPO baseline without selecting SC/bypass."""

import json
import os
import subprocess
import sys
from pathlib import Path

from integrations.azure.launch import make_overlay, validate_training_config
from integrations.azure.settings import load_profile, settings_for_run

REPO = Path(__file__).resolve().parents[3]


def test_kl_recipe_resolves_reference_and_preserves_grpo(tmp_path):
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
        "EXPERIMENT_NAME": "recipe-kl-test",
        "ACTOR_SP": "2",
        "ACTOR_TOKEN_BUDGET": "12288",
        "ROLLOUT_TP": "2",
        "MAX_PROMPT_LENGTH": "2048",
        "KL_LOSS_COEF": "0.001",
    }
    script = REPO / "integrations/azure/recipes/qwen3_4b_dapo/train_4node_token_mean_kl.sh"
    subprocess.run(["bash", str(script), "--dry-run"], env=env, check=True, capture_output=True)
    argv = json.loads(arguments.read_text())
    profile = load_profile()
    profile["local_root"] = str(tmp_path / "runs")
    settings = settings_for_run(profile, "recipe-kl-test")
    overlay = make_overlay(settings, profile, "recipe-kl-test", "ppo_trainer")
    overlay["hydra"] = {"searchpath": [f"file://{REPO / 'verl/trainer/config'}"]}
    config = validate_training_config(overlay, argv[argv.index("--") + 1 :], settings)
    actor, ref = config.actor_rollout_ref.actor, config.actor_rollout_ref.ref
    correction = config.algorithm.rollout_correction
    assert actor.use_kl_loss and actor.kl_loss_coef == 0.001 and actor.kl_loss_type == "low_var_kl"
    assert not config.algorithm.use_kl_in_reward
    assert actor.policy_loss.loss_mode == "vanilla" and actor.loss_agg_mode == "token-mean"
    assert actor.clip_ratio_low == actor.clip_ratio_high == 0.2
    assert not correction.score_centering and not correction.bypass_mode
    assert correction.rollout_is is None
    assert ref.fsdp_config.forward_only and ref.strategy == "fsdp2"
    assert ref.ulysses_sequence_parallel_size == ref.fsdp_config.ulysses_sequence_parallel_size == 2
    assert ref.log_prob_use_dynamic_bsz and ref.log_prob_max_token_len_per_gpu == 12288
    assert config.algorithm.adv_estimator == "grpo" and config.algorithm.norm_adv_by_std_in_grpo
    assert config.data.train_batch_size * config.actor_rollout_ref.rollout.n == 4096
    assert actor.ppo_mini_batch_size * config.actor_rollout_ref.rollout.n == 512
    assert actor.ppo_epochs == 1 and config.trainer.total_training_steps == 2000
    assert config.trainer.nnodes == 4 and config.trainer.n_gpus_per_node == 8
