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
"""Quantised rollout weights: the sampler generates with an FP4 copy of the trainer's weights.

Only the copy that is sent to the rollout servers is changed. The trainer's parameters are never
modified, and ``clean=True`` sends the current trainer weights untouched (used for validation,
which measures the policy and not the sampler).
"""

from collections.abc import Iterable, Iterator

import torch

# Parameters that stay in full precision: embeddings, output head, normalisation, gates and the
# small projections of the recurrent blocks.
_UNQUANTISED = (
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


def _skip(name: str, weight: torch.Tensor) -> bool:
    if weight.ndim < 2 or not weight.is_floating_point():
        return True
    lower = name.lower()
    return any(part in lower for part in _UNQUANTISED) or lower.endswith(".gate.weight")


def quantize_fp4(name: str, weight: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """W4A16 symmetric FP4 (E2M1) quantisation with one scale per group of ``group_size`` weights.

    E2M1 magnitudes are {0, 0.5, 1, 1.5, 2, 3, 4, 6}; each group along the last dimension is scaled
    so that its largest magnitude maps to 6, rounded to the nearest level, and scaled back.
    """
    if _skip(name, weight):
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
    boundaries = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], device=w_f32.device, dtype=torch.float32)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=w_f32.device, dtype=torch.float32)
    idx = torch.bucketize(abs_v, boundaries)
    q = sign * levels[idx]
    deq = (q * scale).reshape(*orig_shape[:-1], last_dim + pad)
    if pad:
        deq = deq[..., :last_dim].contiguous()
    return deq.to(weight.dtype).contiguous()


class SamplerQuantization:
    def __init__(self, mode: str = "none", group_size: int = 128):
        mode = (mode or "none").strip().lower()
        if mode not in ("none", "fp4"):
            raise ValueError(f"Unsupported sampler_weight_quant={mode!r}; expected none|fp4")
        if int(group_size) < 1:
            raise ValueError(f"sampler_weight_quant_group_size must be >= 1; got {group_size}")
        self.enabled = mode == "fp4"
        self.group_size = int(group_size)
        self._last_clean = False

    def weights(
        self, fresh: Iterable[tuple[str, torch.Tensor]], global_steps: int | None, clean: bool = False
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """The weights to send to the rollout servers."""
        if global_steps is None:
            clean = self._last_clean  # a re-send without a step (after a sleep) repeats the last kind
        self._last_clean = clean
        if clean or not self.enabled:
            yield from fresh
            return
        for name, weight in fresh:
            yield name, quantize_fp4(name, weight, self.group_size)
