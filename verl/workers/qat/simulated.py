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
"""Simulated low-precision rollout: quantize-dequantize the weights sent to the rollout engine.

``rollout.quantization.simulate=fp4`` rounds every weight sync to FP4 values on the trainer and sends
them in the training dtype. The rollout engine runs its ordinary kernels on weights that take FP4
values (W4A16), so this needs no low-precision kernel and runs on any GPU and any training engine
with a rollout weight quantizer. It reproduces the sampling distribution of an FP4 rollout, not its
speed or memory. The trainer's own parameters are never modified.
"""

from collections.abc import Iterable, Iterator

import torch

# Kept in full precision: embeddings, output head, normalisation, MoE routers and gates, and the
# small projections of linear-attention blocks.
_UNQUANTIZED = (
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
_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # E2M1 magnitudes


def _skip(name: str, weight: torch.Tensor) -> bool:
    if weight.ndim < 2 or not weight.is_floating_point():
        return True
    lower = name.lower()
    return any(part in lower for part in _UNQUANTIZED) or lower.endswith(".gate.weight")


def fake_quantize_fp4(name: str, weight: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Round a weight to symmetric FP4 (E2M1) with one scale per group, and return it in its own dtype.

    Each group of ``group_size`` weights along the last dimension is scaled so that its largest
    magnitude maps to 6, rounded to the nearest E2M1 level and scaled back.

    Args:
        name: Parameter name; decides whether the weight is quantized at all.
        weight: The weight, any shape. Vectors, integer tensors and the layers listed above pass through.
        group_size: Weights per scale.

    Returns:
        A tensor of the shape and dtype of ``weight``.
    """
    if _skip(name, weight):
        return weight
    values = weight.detach().float()
    if not torch.isfinite(values).all():
        return weight
    shape = values.shape
    group = max(1, min(int(group_size), shape[-1]))
    pad = (-shape[-1]) % group
    if pad:
        values = torch.nn.functional.pad(values, (0, pad))
    grouped = values.reshape(*shape[:-1], -1, group)
    scale = grouped.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 6.0
    scaled = grouped / scale
    boundaries = torch.tensor(_BOUNDARIES, device=values.device, dtype=torch.float32)
    levels = torch.tensor(_LEVELS, device=values.device, dtype=torch.float32)
    rounded = torch.sign(scaled) * levels[torch.bucketize(scaled.abs().clamp(max=6.0), boundaries)]
    out = (rounded * scale).reshape(*shape[:-1], shape[-1] + pad)
    if pad:
        out = out[..., : shape[-1]]
    return out.to(weight.dtype).contiguous()


class SimulatedFP4WeightQuantizer:
    """Rollout weight quantizer for ``rollout.quantization.simulate=fp4``.

    Args:
        group_size: Weights per scale (``rollout.quantization.simulate_group_size``).
    """

    def __init__(self, group_size: int = 128):
        if int(group_size) < 1:
            raise ValueError(f"rollout.quantization.simulate_group_size must be positive, got {group_size}")
        self.group_size = int(group_size)

    def __call__(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        for name, weight in weights:
            yield name, fake_quantize_fp4(name, weight, self.group_size)
