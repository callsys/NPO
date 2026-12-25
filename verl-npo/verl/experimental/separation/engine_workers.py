# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright 2025 Meituan Ltd. and/or its affiliates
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
from typing import Callable, Optional

from omegaconf import DictConfig

from verl.single_controller.base.decorator import Dispatch, register
from verl.utils.device import (
    get_device_name,
)
from verl.workers.engine_workers import ActorRolloutRefWorker, DistillationConfig

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

device_name = get_device_name()

__all__ = ["DetachActorWorker"]


class DetachActorWorker(ActorRolloutRefWorker):
    """
    A worker class that extends ActorRolloutRefWorker to support detaching and restoring the actor model.

    This worker facilitates saving the model state to CPU and restoring it, enabling efficient
    resource management and checkpointing in distributed training. It currently supports
    FSDP, FSDP2, VeOmni, and Megatron strategies.
    """

    def __init__(
        self, config: DictConfig, role: str, distillation_config: Optional[DistillationConfig] = None, **kwargs
    ):
        """
        Initialize the DetachActorWorker.

        Args:
            config: Configuration dictionary.
            role: The role of the worker (e.g., 'actor', 'rollout', 'ref').
            distillation_config: Optional distillation configuration for OPD support.
            **kwargs: Additional arguments passed to ActorRolloutRefWorker.
        """
        ActorRolloutRefWorker.__init__(self, config, role, distillation_config=distillation_config, **kwargs)
        self._strategy_handlers = None

    def _get_strategy_handlers(self):
        """
        Get the strategy-specific handlers for saving and restoring the model.

        Returns:
            tuple: A tuple containing (save_handler, restore_handler).

        Raises:
            NotImplementedError: If the strategy is not supported.
        """
        if self._strategy_handlers is not None:
            return self._strategy_handlers

        strategy = self.config.actor.strategy

        # NOTE: FSDP1 shards parameters as plain (flat) tensors, while FSDP2 shards them as
        # DTensors, so the two need different save/restore utilities.
        #
        # VeOmni internally uses FSDP2 for data parallelism (VeOmniEngine inherits from
        # FSDPEngine and sets data_parallel_mode="fsdp2"), so its model parameters are DTensors
        # that are compatible with FSDP2's sharded save/load utilities.
        #
        # CAVEAT: When param_offload=True, parameters may reside on CPU at the time of
        # save/restore. The current sharded save/load helpers assume parameters are on GPU.
        # Callers should ensure the model is loaded back to GPU before calling
        # save_model_to_cpu / restore_model_from_cpu in offload scenarios.
        if strategy == "fsdp":
            from verl.utils.fsdp_utils import (
                fsdp1_sharded_load_from_cpu,
                fsdp1_sharded_save_to_cpu,
            )

            self._strategy_handlers = (fsdp1_sharded_save_to_cpu, fsdp1_sharded_load_from_cpu)
        elif strategy in ["fsdp2", "veomni"]:
            from verl.utils.fsdp_utils import (
                fsdp2_sharded_load_from_cpu,
                fsdp2_sharded_save_to_cpu,
            )

            self._strategy_handlers = (fsdp2_sharded_save_to_cpu, fsdp2_sharded_load_from_cpu)
        elif strategy == "megatron":
            from verl.utils.megatron_utils import (
                copy_megatron_model_to_cpu,
                restore_megatron_model_from_cpu,
            )

            self._strategy_handlers = (copy_megatron_model_to_cpu, restore_megatron_model_from_cpu)
        elif strategy == "torchtitan":
            # TorchTitan also shards with FSDP2 (DTensor parameters), but its engine.module is the
            # list of model parts, so apply the FSDP2 helpers to each part.
            from verl.utils.fsdp_utils import (
                fsdp2_sharded_load_from_cpu,
                fsdp2_sharded_save_to_cpu,
            )

            def save_model_parts(model_parts):
                return [fsdp2_sharded_save_to_cpu(part) for part in model_parts]

            def restore_model_parts(model_parts, saved):
                for part, (cpu_sharded_state, global_spec) in zip(model_parts, saved, strict=True):
                    fsdp2_sharded_load_from_cpu(part, cpu_sharded_state, global_spec)

            self._strategy_handlers = (save_model_parts, restore_model_parts)
        else:
            raise NotImplementedError(f"Unsupported strategy: {strategy}")

        return self._strategy_handlers

    @property
    def copy_handler(self) -> Callable:
        """Get the copy handler for the strategy."""
        return self._get_strategy_handlers()[0]

    @property
    def restore_handler(self) -> Callable:
        """Get the restore handler for the strategy."""
        return self._get_strategy_handlers()[1]

    def _fsdp2_can_store_on_gpu(self) -> bool:
        """Store FSDP2 sharded snapshot on GPU when param_offload is off and ample free VRAM exists.

        Uses all_reduce(MIN) across ranks so every FSDP2 rank makes the same GPU-vs-CPU decision.
        """
        if self.config.actor.strategy not in ("fsdp2", "veomni"):
            return False
        if bool(self.config.actor.fsdp_config.get("param_offload", False)):
            return False
        try:
            import torch
            import torch.distributed as dist

            if not torch.cuda.is_available():
                return False
            shard_bytes = sum(
                (p._local_tensor if hasattr(p, "_local_tensor") else p).numel() * p.element_size()
                for p in self.actor.engine.module.parameters()
            )
            driver_free, _ = torch.cuda.mem_get_info()
            # Include PyTorch caching allocator free pool so step 2+ does not falsely fall back to CPU.
            free_bytes = driver_free + max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
            # Require at least 2x shard_bytes + 8 GB headroom so keeping the snapshot on GPU never risks OOM.
            local_ok = 1 if free_bytes > (2 * shard_bytes + 8 * (1024**3)) else 0
            if dist.is_initialized():
                flag = torch.tensor([local_ok], dtype=torch.int32, device=torch.cuda.current_device())
                dist.all_reduce(flag, op=dist.ReduceOp.MIN)
                return bool(flag.item())
            return bool(local_ok)
        except Exception:
            return False

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_model_to_cpu(self, n):
        """
        Save the current model state (on GPU HBM when FSDP2 has ample free VRAM, else CPU memory).

        For FSDP/FSDP2/VeOmni strategies, this uses the strategy's sharded save helper, which
        expects model parameters to be on GPU. If param_offload is enabled, ensure the model
        has been reloaded to GPU before calling this method.

        Args:
            n: Identifier/Key for the saved model state.
        """
        if not hasattr(self, "cpu_saved_models"):
            self.cpu_saved_models = {}

        strategy = self.config.actor.strategy
        if strategy in ("fsdp2", "veomni") and n in self.cpu_saved_models:
            # Reuse the already-allocated snapshot buffer in-place (zero reallocation across cycles).
            from verl.utils.fsdp_utils import fsdp2_sharded_copy_to_saved

            sharded_state, global_spec = self.cpu_saved_models[n]
            fsdp2_sharded_copy_to_saved(self.actor.engine.module, sharded_state, global_spec)
            return

        if self._fsdp2_can_store_on_gpu():
            from verl.utils.fsdp_utils import fsdp2_sharded_save_to_device

            self.cpu_saved_models[n] = fsdp2_sharded_save_to_device(self.actor.engine.module, target_device=None)
        else:
            self.cpu_saved_models[n] = self.copy_handler(self.actor.engine.module)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def restore_model_from_cpu(self, n):
        """
        Restore the model state from the saved snapshot (GPU HBM or CPU memory).

        For FSDP2/VeOmni strategies, the saved state is a tuple of
        (sharded_state, global_spec) produced by fsdp2_sharded_save_to_cpu / fsdp2_sharded_save_to_device.
        For FSDP1 and Megatron, the saved state is passed directly to the restore handler.

        Args:
            n: Identifier/Key for the saved model state to restore.
        """
        if n in self.cpu_saved_models:
            strategy = self.config.actor.strategy

            if strategy in ["fsdp2", "veomni"]:
                sharded_state, global_spec = self.cpu_saved_models[n]
                self.restore_handler(self.actor.engine.module, sharded_state, global_spec)
            else:
                self.restore_handler(self.actor.engine.module, self.cpu_saved_models[n])

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def swap_model_with_saved(self, n):
        """In-place swap between current model parameters and saved snapshot ``n``.

        Avoids allocating a second temporary snapshot when toggling between current weights
        and the cycle-start anchor pi_0 across parameter_sync_step mini-batches.
        """
        if n not in getattr(self, "cpu_saved_models", {}):
            raise KeyError(f"Saved model snapshot {n!r} not found.")
        strategy = self.config.actor.strategy
        if strategy in ["fsdp2", "veomni"]:
            from verl.utils.fsdp_utils import fsdp2_sharded_swap_with_saved

            sharded_state, global_spec = self.cpu_saved_models[n]
            fsdp2_sharded_swap_with_saved(self.actor.engine.module, sharded_state, global_spec)
        else:
            tmp_key = ("__swap_tmp__", n)
            self.cpu_saved_models[tmp_key] = self.copy_handler(self.actor.engine.module)
            self.restore_handler(self.actor.engine.module, self.cpu_saved_models[n])
            self.cpu_saved_models[n] = self.cpu_saved_models.pop(tmp_key)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def clear_cpu_model(self, n):
        """
        Clear the saved model state from CPU memory.

        Args:
            n: Identifier/Key for the saved model state to remove.
        """
        if n in self.cpu_saved_models:
            del self.cpu_saved_models[n]
