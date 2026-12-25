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
"""The deliberate sampler mismatch: which weights the sampler receives after each optimizer step."""

import pytest
import torch

from verl.workers.config import RolloutConfig
from verl.workers.rollout.sampler_mismatch import SamplerMismatch


class Trainer:
    """Weights that move by 1 per optimizer step; records whether the export was consumed."""

    def __init__(self):
        self.weights = {"a.weight": torch.arange(6.0).reshape(2, 3) + 1, "b.ids": torch.tensor([1, 2])}
        self.exports = 0

    def step(self):
        self.weights["a.weight"] = self.weights["a.weight"] + 1

    def export(self):
        self.exports += 1
        yield from self.weights.items()


def sync(mismatch, trainer, step, **kwargs):
    return dict(mismatch.weights(trainer.export(), step, **kwargs))


def test_default_passes_the_trainer_weights_through():
    trainer, mismatch = Trainer(), SamplerMismatch()
    assert not mismatch.enabled
    for step in range(3):
        sent = sync(mismatch, trainer, step)
        assert sent["a.weight"] is trainer.weights["a.weight"] and sent["b.ids"] is trainer.weights["b.ids"]
        trainer.step()


def test_stale_sampler_refreshes_every_k_steps_like_the_paper():
    # Paper: `if step % (staleness + 1) == 0: refresh` before 0-indexed step `step`,
    # i.e. after `step` completed optimizer steps. sync_every = staleness + 1.
    trainer, mismatch = Trainer(), SamplerMismatch(sync_every=4)
    initial = trainer.weights["a.weight"].clone()
    behind = []
    for completed in range(10):  # the sync that follows `completed` optimizer steps
        sent = sync(mismatch, trainer, completed)
        behind.append(int((trainer.weights["a.weight"] - sent["a.weight"]).mean()))
        trainer.step()
    assert behind == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
    # The trainer is never touched and the snapshot does not alias it.
    torch.testing.assert_close(trainer.weights["a.weight"], initial + 10)
    assert trainer.exports == 3  # fresh weights are only exported on a refresh


def test_weight_noise_is_fixed_relative_and_leaves_the_trainer_alone():
    trainer, mismatch = Trainer(), SamplerMismatch(noise_scale=0.05, noise_seed=3)
    w0 = trainer.weights["a.weight"].clone()
    first = sync(mismatch, trainer, 0)
    delta = first["a.weight"] - w0
    assert first["b.ids"] is trainer.weights["b.ids"]  # integer buffers are not perturbed
    torch.testing.assert_close(trainer.weights["a.weight"], w0)
    # scale * eps * w0 with eps ~ N(0, 1): relative to the initial weight, reproducible by seed and name.
    again = sync(SamplerMismatch(noise_scale=0.05, noise_seed=3), Trainer(), 0)["a.weight"] - w0
    other = sync(SamplerMismatch(noise_scale=0.05, noise_seed=4), Trainer(), 0)["a.weight"] - w0
    torch.testing.assert_close(delta, again)
    assert not torch.allclose(delta, other) and (delta / w0).abs().max() < 0.05 * 6
    torch.testing.assert_close(
        sync(SamplerMismatch(noise_scale=0.1, noise_seed=3), Trainer(), 0)["a.weight"] - w0, 2 * delta
    )
    # The same delta is added to every later snapshot: sampler = trainer + delta.
    for step in range(1, 4):
        trainer.step()
        torch.testing.assert_close(sync(mismatch, trainer, step)["a.weight"], trainer.weights["a.weight"] + delta)


def test_noise_statistics():
    weight = torch.full((400, 400), 2.0)
    sent = dict(SamplerMismatch(noise_scale=0.02).weights([("w", weight)], 0))["w"]
    relative = (sent - weight) / weight
    assert abs(relative.mean()) < 1e-3 and abs(relative.std() - 0.02) < 1e-3


def test_validation_gets_clean_weights_and_training_gets_the_mismatch_back():
    trainer, mismatch = Trainer(), SamplerMismatch(sync_every=4, noise_scale=0.05)
    noisy0 = sync(mismatch, trainer, 0)["a.weight"].clone()
    trainer.step()
    stale = sync(mismatch, trainer, 1)["a.weight"]
    torch.testing.assert_close(stale, noisy0)
    clean = sync(mismatch, trainer, 1, clean=True)
    assert clean["a.weight"] is trainer.weights["a.weight"]
    # A re-send without a step number (the engine slept during validation) stays clean ...
    assert sync(mismatch, trainer, None)["a.weight"] is trainer.weights["a.weight"]
    # ... and the sync after validation restores exactly the stale, noisy snapshot.
    torch.testing.assert_close(sync(mismatch, trainer, 1)["a.weight"], noisy0)
    torch.testing.assert_close(sync(mismatch, trainer, None)["a.weight"], noisy0)


def test_invalid_settings_are_rejected():
    for kwargs in ({"sync_every": 0}, {"noise_scale": -0.1}):
        with pytest.raises(ValueError):
            SamplerMismatch(**kwargs)
    with pytest.raises(ValueError, match="sampler_sync_every"):
        RolloutConfig(name="vllm", sampler_sync_every=0)
    with pytest.raises(ValueError, match="vLLM"):
        RolloutConfig(name="sglang", sampler_weight_noise_scale=0.01)
    assert RolloutConfig(name="vllm", sampler_sync_every=65, sampler_weight_noise_scale=0.05).sampler_sync_every == 65
