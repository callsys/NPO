"""Check the requested training budget against actual shell and Hydra configuration."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from integrations.azure.launch import make_overlay, validate_training_config
from integrations.azure.recipes.qwen3_4b_dapo.prepare_data import convert_rows
from integrations.azure.settings import load_profile, settings_for_run

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "integrations/azure/recipes/qwen3_4b_dapo/train.sh"


@pytest.mark.parametrize("nodes,tuned", [(4, None), (8, None), (8, "80gb"), (8, "40gb")])
def test_shell_recipe_resolves_requested_update_budget(tmp_path, nodes, tuned):
    capture = tmp_path / "capture-python"
    arguments = tmp_path / "arguments.json"
    capture.write_text(
        f"#!{sys.executable}\nimport json,sys\nfrom pathlib import Path\n"
        f"Path({str(arguments)!r}).write_text(json.dumps(sys.argv[1:]))\n"
    )
    capture.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON": str(capture),
        "NNODES": str(nodes),
        "NGPUS_PER_NODE": "8",
        "ACTOR_SP": "2",
        "ROLLOUT_TP": "2",
        "ACTOR_TOKEN_BUDGET": "12288",
        "MAX_PROMPT_LENGTH": "2048",
        "MODEL_PATH": "Qwen/Qwen3-4B-Instruct-2507",
        "EXPERIMENT_NAME": "recipe-test",
    }
    script = SCRIPT
    if tuned:
        script = SCRIPT.with_name(
            "train_8node_a10040_token_mean.sh" if tuned == "40gb" else "train_8node_token_mean.sh"
        )
        for key in ["ACTOR_SP", "ROLLOUT_TP", "ACTOR_TOKEN_BUDGET", "ROLLOUT_MAX_NUM_SEQS", "ROLLOUT_GPU_MEM_UTIL"]:
            env.pop(key, None)
    subprocess.run(["bash", str(script), "--dry-run"], env=env, check=True, capture_output=True, text=True)
    argv = json.loads(arguments.read_text())
    assert argv[:2] == ["-m", "integrations.azure.launch"]
    overrides = argv[argv.index("--") + 1 :]
    profile = load_profile()
    profile["local_root"] = str(tmp_path / "runs")
    settings = settings_for_run(profile, "recipe-test")
    overlay = make_overlay(settings, profile, "recipe-test", "ppo_trainer")
    overlay["hydra"] = {"searchpath": [f"file://{REPO / 'verl/trainer/config'}"]}
    config = validate_training_config(overlay, overrides, settings)
    actor = config.actor_rollout_ref.actor
    rollout = config.actor_rollout_ref.rollout
    responses = config.data.train_batch_size * rollout.n
    minibatch_responses = actor.ppo_mini_batch_size * rollout.n
    updates_per_step = responses // minibatch_responses * actor.ppo_epochs
    assert responses == 4096
    assert minibatch_responses == 512
    assert updates_per_step == 8
    assert updates_per_step * config.trainer.total_training_steps == 16000
    assert config.data.gen_batch_size == config.data.train_batch_size == 256
    assert config.trainer.v1.trainer_mode == "sync"
    assert not config.algorithm.filter_groups.enable
    assert not config.trainer.v1.sampler.sync_refill_failed_groups
    assert config.trainer.nnodes == nodes
    assert config.data.max_response_length == rollout.response_length == 16384
    assert rollout.max_model_len == config.data.max_prompt_length + config.data.max_response_length
    assert actor.ppo_max_token_len_per_gpu * actor.fsdp_config.ulysses_sequence_parallel_size >= rollout.max_model_len
    assert minibatch_responses % (nodes * 8 // actor.fsdp_config.ulysses_sequence_parallel_size) == 0
    assert config.actor_rollout_ref.model.path == "Qwen/Qwen3-4B-Instruct-2507"
    assert actor.optim.lr_scheduler_type == "constant"
    assert actor.loss_agg_mode == ("token-mean" if tuned else "prompt-mean")
    if tuned == "80gb":
        assert actor.ppo_max_token_len_per_gpu == 24576
        assert actor.fsdp_config.use_no_sync_for_gradient_accumulation
        assert rollout.tensor_model_parallel_size == 1
        assert rollout.max_num_seqs == 64
        assert rollout.gpu_memory_utilization == 0.65
        assert rollout.log_prob_max_token_len_per_gpu == 32768
        assert rollout.max_num_batched_tokens == 16384
        assert rollout.agent.num_workers == 16
        assert not rollout.disable_log_stats
    elif tuned == "40gb":
        assert actor.fsdp_config.ulysses_sequence_parallel_size == 1
        assert actor.ppo_max_token_len_per_gpu == 24576
        assert actor.fsdp_config.use_no_sync_for_gradient_accumulation
        assert rollout.tensor_model_parallel_size == 2
        assert rollout.max_num_seqs == 64
        assert rollout.gpu_memory_utilization == 0.75
        assert rollout.log_prob_max_token_len_per_gpu == 32768
        assert rollout.max_num_batched_tokens == 8192
        assert rollout.agent.num_workers == 16
        assert not rollout.disable_log_stats
    assert not actor.shuffle
    assert config.trainer.checkpoint_callback_class.endswith("AzureCheckpointCallback")


def test_recipe_rejects_token_budget_smaller_than_one_sequence():
    env = {
        **os.environ,
        "ACTOR_SP": "1",
        "ACTOR_TOKEN_BUDGET": "8192",
        "NNODES": "4",
        "NGPUS_PER_NODE": "8",
        "ROLLOUT_TP": "2",
        "MAX_PROMPT_LENGTH": "2048",
    }
    result = subprocess.run(["bash", str(SCRIPT), "--dry-run"], env=env, capture_output=True, text=True)
    assert result.returncode == 2
    assert "fit a full sequence" in result.stderr


def test_dapo_conversion_uses_matching_original_prompt_and_answer():
    original = [{"role": "user", "content": "Compute 1+1. End with Answer: ..."}]
    row = {
        "source_prompt": original,
        "prompt": "TRL reformatted question",
        "solution": "\\boxed{2}",
        "reward_model": {"ground_truth": "2"},
        "extra_info": {"index": "question-1"},
    }
    converted = convert_rows([row, row], use_source_prompt=True)
    assert len(converted) == 1
    assert converted[0]["prompt"] == original
    assert converted[0]["reward_model"]["ground_truth"] == "2"
    assert converted[0]["data_source"] == "math_dapo"
    conflicting = {**row, "reward_model": {"ground_truth": "3"}}
    with pytest.raises(ValueError, match="conflicting"):
        convert_rows([row, conflicting], use_source_prompt=True)


def test_validation_conversion_deduplicates_original_aime_rows():
    row = {"prompt": [{"role": "user", "content": "AIME question"}], "reward_model": {"ground_truth": "42"}}
    assert len(convert_rows([row] * 32, use_source_prompt=False)) == 1
