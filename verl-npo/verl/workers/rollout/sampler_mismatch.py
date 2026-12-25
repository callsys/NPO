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
"""Deliberate sampler/trainer mismatch for stress tests: a stale and/or noisy sampler.

Both follow the Score Centering paper (arXiv:2609.20807, section 5 and its train_rl.py):

- staleness: the sampler receives the trainer weights only when the number of completed
  optimizer steps is a multiple of ``sync_every``; in between it keeps the last snapshot.
- weight noise: a fixed relative Gaussian perturbation ``scale * eps * w0`` (``w0`` are the
  weights at the first sync), drawn once per run and added to every snapshot.

Only the copy that is sent to the sampler is changed. The trainer's parameters are never
modified, and ``clean=True`` sends the current trainer weights untouched (used for validation,
which measures the policy and not the sampler). A resumed run starts from a fresh snapshot.
"""

import zlib
from collections.abc import Iterable, Iterator

import torch


class SamplerMismatch:
    def __init__(
        self,
        sync_every: int = 1,
        noise_scale: float = 0.0,
        noise_seed: int = 0,
        weight_fp8: bool = False,
        weight_quant: str = "none",
        weight_quant_group_size: int = 128,
    ):
        if sync_every < 1 or noise_scale < 0:
            raise ValueError("sampler_sync_every must be >= 1 and sampler_weight_noise_scale >= 0")
        quant = (weight_quant or "none").strip().lower()
        if quant == "none" and weight_fp8:
            quant = "fp8"
        if quant not in ("none", "fp8", "fp4", "int4"):
            raise ValueError(f"Unsupported sampler_weight_quant={weight_quant!r}; expected none|fp8|fp4|int4")
        if int(weight_quant_group_size) < 1:
            raise ValueError(f"sampler_weight_quant_group_size must be >= 1; got {weight_quant_group_size}")
        self.sync_every = sync_every
        self.noise_scale = noise_scale
        self.noise_seed = noise_seed
        self.weight_fp8 = quant == "fp8"
        self.weight_quant = quant
        self.weight_quant_group_size = int(weight_quant_group_size)
        self._snapshot: dict[str, torch.Tensor] | None = None  # what the sampler currently holds
        self._last_clean = False
        self._deltas: dict[str, torch.Tensor] = {}

    @property
    def enabled(self) -> bool:
        return self.sync_every > 1 or self.noise_scale > 0 or self.weight_quant != "none"

    def refreshes(self, global_steps: int | None) -> bool:
        """Whether a sync after ``global_steps`` optimizer steps hands the sampler new weights."""
        if self.sync_every == 1 or self._snapshot is None:
            return True
        return global_steps is not None and global_steps % self.sync_every == 0

    @staticmethod
    def _should_skip_quant(name: str, weight: torch.Tensor) -> bool:
        if weight.ndim < 2 or not weight.is_floating_point():
            return True
        lower = name.lower()
        return (
            any(
                skip in lower
                for skip in (
                    "embed",
                    "lm_head",
                    "norm",
                    "conv1d",
                    "a_log",
                    "dt_bias",
                    "shared_expert_gate",
                    ".mlp.gate.",
                    "in_proj_ba",
                    "in_proj_a",
                    "in_proj_b",
                )
            )
            or lower.endswith(".gate.weight")
        )

    @classmethod
    def _quantize_fp8_roundtrip(cls, name: str, weight: torch.Tensor) -> torch.Tensor:
        """Simulate realistic per-row FP8 E4M3FN rollout weight quantization mismatch."""
        if cls._should_skip_quant(name, weight):
            return weight
        fp8_max = 448.0  # torch.finfo(torch.float8_e4m3fn).max
        w_f32 = weight.detach().float()
        if not torch.isfinite(w_f32).all():
            return weight
        amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / fp8_max
        q = (w_f32 / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        return (q.float() * scale).to(weight.dtype)

    @classmethod
    def _quantize_fp4_roundtrip(cls, name: str, weight: torch.Tensor, group_size: int = 128) -> torch.Tensor:
        """Simulate W4A16 per-group symmetric FP4 E2M1 (NVFP4/MXFP4) rollout weight quantization.

        E2M1 representable magnitudes: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} with max=6.0.
        Uses exact midpoints {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0} via torch.bucketize for
        fast, vectorized, zero-dependency execution on any GPU (including A100 SM80).
        """
        if cls._should_skip_quant(name, weight):
            return weight
        w_f32 = weight.detach().float()
        if not torch.isfinite(w_f32).all():
            return weight
        orig_shape = w_f32.shape
        last_dim = orig_shape[-1]
        g = max(1, min(int(group_size), last_dim))
        pad = (g - (last_dim % g)) % g
        if pad:
            w_f32 = torch.nn.functional.pad(w_f32, (0, pad))
        grouped = w_f32.reshape(*orig_shape[:-1], -1, g)
        amax = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / 6.0
        norm = grouped / scale
        sign = torch.sign(norm)
        abs_v = norm.abs().clamp(max=6.0)
        # Fast exact nearest-level E2M1 quantization on GPU/CPU
        boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=w_f32.device, dtype=torch.float32)
        levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w_f32.device, dtype=torch.float32)
        idx = torch.bucketize(abs_v, boundaries)
        q = sign * levels[idx]
        deq = (q * scale).reshape(*orig_shape[:-1], last_dim + pad)
        if pad:
            deq = deq[..., :last_dim].contiguous()
        return deq.to(weight.dtype).contiguous()

    @classmethod
    def _quantize_int4_roundtrip(cls, name: str, weight: torch.Tensor, group_size: int = 128) -> torch.Tensor:
        """Simulate W4A16 per-group symmetric INT4 (levels [-7, 7]) rollout weight quantization."""
        if cls._should_skip_quant(name, weight):
            return weight
        w_f32 = weight.detach().float()
        if not torch.isfinite(w_f32).all():
            return weight
        orig_shape = w_f32.shape
        last_dim = orig_shape[-1]
        g = max(1, min(int(group_size), last_dim))
        pad = (g - (last_dim % g)) % g
        if pad:
            w_f32 = torch.nn.functional.pad(w_f32, (0, pad))
        grouped = w_f32.reshape(*orig_shape[:-1], -1, g)
        amax = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / 7.0
        q = torch.round(grouped / scale).clamp(-7.0, 7.0)
        deq = (q * scale).reshape(*orig_shape[:-1], last_dim + pad)
        if pad:
            deq = deq[..., :last_dim].contiguous()
        return deq.to(weight.dtype).contiguous()

    def _quantize_weight(self, name: str, weight: torch.Tensor) -> torch.Tensor:
        if self.weight_quant == "fp8":
            return self._quantize_fp8_roundtrip(name, weight)
        if self.weight_quant == "fp4":
            return self._quantize_fp4_roundtrip(name, weight, group_size=self.weight_quant_group_size)
        if self.weight_quant == "int4":
            return self._quantize_int4_roundtrip(name, weight, group_size=self.weight_quant_group_size)
        return weight

    def _delta(self, name: str, weight: torch.Tensor) -> torch.Tensor:
        if name not in self._deltas:
            # Seeded deterministically by tensor name; generate on weight.device (GPU when available)
            # to avoid multi-second single-threaded CPU RNG stalls on 35B+ models, then cache in
            # pinned host memory (when CUDA is active) for fast DMA H2D transfers on subsequent syncs.
            seed = zlib.crc32(f"{self.noise_seed}:{name}".encode())
            generator = torch.Generator(device=weight.device).manual_seed(seed)
            eps = torch.randn(weight.shape, generator=generator, dtype=torch.float32, device=weight.device)
            delta = (self.noise_scale * eps * weight.detach().float()).to(weight.dtype)
            cpu_delta = delta.to("cpu", non_blocking=False)
            if weight.is_cuda:
                try:
                    cpu_delta = cpu_delta.pin_memory()
                except RuntimeError:
                    pass
            self._deltas[name] = cpu_delta
            return delta
        return self._deltas[name].to(weight.device, non_blocking=True)

    def weights(
        self, fresh: Iterable[tuple[str, torch.Tensor]], global_steps: int | None, device=None, clean: bool = False
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """The weights to send to the sampler. ``fresh`` is consumed only when they are needed."""
        if global_steps is None:
            clean = self._last_clean  # a re-send without a step (after a sleep) repeats the last kind
        self._last_clean = clean
        if clean or not self.enabled:
            yield from fresh
            return
        if not self.refreshes(global_steps):
            for name, weight in self._snapshot.items():
                yield name, weight.to(device) if device is not None else weight
            return
        snapshot = {}
        for name, weight in fresh:
            delta = (
                self._delta(name, weight)
                if (self.noise_scale > 0 and weight.is_floating_point())
                else None
            )
            if self.weight_quant != "none":
                weight = self._quantize_weight(name, weight)
            if delta is not None:
                weight = weight + delta  # out of place: never the trainer's storage
            if self.sync_every > 1:
                snapshot[name] = weight.detach().to("cpu", copy=True)
            yield name, weight
        if self.sync_every > 1:
            self._snapshot = snapshot
