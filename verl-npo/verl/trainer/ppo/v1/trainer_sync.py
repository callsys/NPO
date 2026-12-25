# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import logging
import os

from verl.trainer.ppo.v1.trainer_base import PPOTrainer, register_trainer
from verl.utils.debug import marked_timer

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@register_trainer("sync")
class PPOTrainerSync(PPOTrainer):
    """Synchronous PPO trainer
    1. Trainer and rollout are colocated
    2. Partial rollout is disabled
    """

    def on_init_end(self):
        # update weights after loading checkpoint
        self.checkpoint_manager.update_weights(self.global_steps)

    def on_step_end(self):
        every = self.config.actor_rollout_ref.rollout.get("sampler_sync_every", 1)
        if every > 1:
            # Optimizer steps the sampler was behind the trainer for THIS step's rollout.
            self._pending_sync_metrics = {"rollout/sampler_steps_behind": (self.global_steps - 1) % every}
        with marked_timer("update_weights", self.timing_raw, color="red"):
            # wake up all replicas to update weights
            self.checkpoint_manager.update_weights(self.global_steps)

    def _sampler_mismatch(self) -> bool:
        rollout = self.config.actor_rollout_ref.rollout
        quant_mode = str(rollout.get("sampler_weight_quant", "none") or "none").strip().lower()
        return (
            rollout.get("sampler_sync_every", 1) > 1
            or rollout.get("sampler_weight_noise_scale", 0.0) > 0
            or bool(rollout.get("sampler_weight_fp8", False))
            or quant_mode != "none"
        )

    def on_validate_begin(self):
        # Validation measures the policy, not the deliberately mismatched sampler.
        if self._sampler_mismatch():
            self.checkpoint_manager.sleep_replicas()
            self.checkpoint_manager.update_weights(self.global_steps, clean=True)

    def on_validate_end(self):
        if self._sampler_mismatch():
            self.checkpoint_manager.sleep_replicas()
            self.checkpoint_manager.update_weights(self.global_steps)

    def on_sample_end(self):
        # sleep all replicas to discard weights and kv cache
        self.checkpoint_manager.sleep_replicas()
        if self.curr_step_profile:
            self._stop_rollout_profiling()
