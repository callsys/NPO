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
"""Compose the actual BPO launch script and validate the trainer/actor contract."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from integrations.azure.launch import make_overlay, validate_training_config
from integrations.azure.settings import load_profile, settings_for_run
from verl.trainer.ppo.core_algos import get_policy_loss_fn
from verl.utils.config import omega_conf_to_dataclass, validate_config

REPO = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("epsilon,cap", [("0.1", "3.0"), ("0.2", "2.5")])
def test_bpo_recipe_resolves_sampler_probs_without_changing_training_budget(tmp_path, epsilon, cap):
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
        "EXPERIMENT_NAME": "recipe-bpo-test",
        "ACTOR_SP": "2",
        "ACTOR_TOKEN_BUDGET": "12288",
        "ROLLOUT_TP": "2",
        "MAX_PROMPT_LENGTH": "2048",
        "BPO_EPSILON": epsilon,
        "BPO_WEIGHT_CAP": cap,
    }
    script = REPO / "integrations/azure/recipes/qwen3_4b_dapo/train_4node_token_mean_bpo.sh"
    subprocess.run(["bash", str(script), "--dry-run"], env=env, check=True, capture_output=True)
    argv = json.loads(arguments.read_text())
    assert "gpu_lifecycle.py" not in " ".join(argv)  # Dry-run must not stop GPU loads or launch training.
    profile = load_profile()
    profile["local_root"] = str(tmp_path / "runs")
    settings = settings_for_run(profile, "recipe-bpo-test")
    overlay = make_overlay(settings, profile, "recipe-bpo-test", "ppo_trainer")
    overlay["hydra"] = {"searchpath": [f"file://{REPO / 'verl/trainer/config'}"]}
    config = validate_training_config(overlay, argv[argv.index("--") + 1 :], settings)
    validate_config(config, use_reference_policy=False, use_critic=False)
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)
    policy = actor.policy_loss
    assert policy.loss_mode == "bpo" and actor.loss_agg_mode == "token-mean"
    assert policy.bpo_epsilon == float(epsilon) and policy.bpo_weight_cap == float(cap)
    for correction in (config.algorithm.rollout_correction, policy.rollout_correction):
        assert correction["bypass_mode"] and correction["loss_type"] == "bpo"
        assert correction["rollout_is"] is None and correction["rollout_rs"] is None
        assert not correction["score_centering"] and not correction["rollout_is_batch_normalize"]
    # Hydra instantiates the actor-side mirror as a plain dict; exercise that runtime form.
    lp = torch.tensor([[-0.3, -0.7]], requires_grad=True)
    loss, _ = get_policy_loss_fn(policy.loss_mode)(
        lp.detach(), lp, torch.ones_like(lp), torch.ones_like(lp), config=actor
    )
    loss.backward()
    torch.testing.assert_close(lp.grad, torch.full_like(lp, -0.5))
    assert config.actor_rollout_ref.rollout.calculate_log_probs
    assert config.actor_rollout_ref.rollout.logprobs_mode == "processed_logprobs"
    assert config.actor_rollout_ref.rollout.topk_log_probs == 0
    assert not actor.use_kl_loss and not config.algorithm.use_kl_in_reward
    assert actor.entropy_coeff == 0 and actor.clip_ratio_low == actor.clip_ratio_high == 0.2
    assert config.algorithm.adv_estimator == "grpo" and config.algorithm.norm_adv_by_std_in_grpo
    assert config.data.train_batch_size * config.actor_rollout_ref.rollout.n == 4096
    assert actor.ppo_mini_batch_size * config.actor_rollout_ref.rollout.n == 512
    assert actor.ppo_epochs == 1 and config.trainer.total_training_steps == 2000
    assert config.trainer.use_v1 and config.trainer.nnodes == 4 and config.trainer.n_gpus_per_node == 8
