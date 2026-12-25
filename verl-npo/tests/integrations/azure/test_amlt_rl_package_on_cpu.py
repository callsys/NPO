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
"""The unified AMLT training and evaluation packages under amlt/rl."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from integrations.azure.launch import make_overlay, validate_training_config
from integrations.azure.settings import load_profile, settings_for_run

REPO = Path(__file__).resolve().parents[3]
SOURCES = [
    "LICENSE",
    "Notice.txt",
    "README.md",
    "pyproject.toml",
    "setup.py",
    "verl",
    "integrations/__init__.py",
    "integrations/azure",
    "amlt/rl",
]


def git(cwd, *args):
    command = ["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args]
    return subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture(scope="module")
def committed_repo(tmp_path_factory):
    """A committed copy of the working tree, because prepare.sh only packages committed sources."""
    root = tmp_path_factory.mktemp("repo")
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "experiments", "watchdog")
    for name in SOURCES:
        source, target = REPO / name, root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=ignore)
        else:
            shutil.copy2(source, target)
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "snapshot")
    return root


@pytest.mark.parametrize("algo", ["sc", "tis-sc", "bpo-sampler", "bpo-trainer", "bpo-v2", "bpo-v2-alpha"])
def test_training_package_is_self_contained_and_selects_the_algorithm(committed_repo, tmp_path, algo):
    out = tmp_path / "job"
    subprocess.run(
        ["bash", str(committed_repo / "amlt/rl/train/prepare.sh"), algo, str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    job = (out / "job.yaml").read_text()
    assert f'ALGO: "{algo}"' in job and 'NNODES: "4"' in job and "sku: 4x80G8-A100-IB-NvLink" in job
    assert "registry: YOUR_REGISTRY.azurecr.io\n" in job
    assert "image: YOUR_NAMESPACE/nvpt_2602_v9:safe\n" in job
    assert (out / "code/SOURCE_REVISION").read_text().strip() == git(committed_repo, "rev-parse", "HEAD")
    # Run the node's trainer command from the shipped snapshot only, as a node would.
    source = tmp_path / "src"
    source.mkdir()
    with tarfile.open(out / "code/verl-src.tar.gz") as archive:
        archive.extractall(source, filter="data")
    captured = tmp_path / "arguments.json"
    capture = tmp_path / "capture-python"
    capture.write_text(
        f"#!{sys.executable}\nimport json,sys\nfrom pathlib import Path\n"
        f"Path({str(captured)!r}).write_text(json.dumps(sys.argv[1:]))\n"
    )
    capture.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NPO_", "RESUME_", "TIS_"))}
    env.update(
        ALGO=algo,
        TOTAL_STEPS="7",
        EXTRA_OVERRIDES="data.train_batch_size=32 data.gen_batch_size=32",
        SAVE_FREQ="1",
        TEST_FREQ="-1",
        NNODES="4",
        NGPUS_PER_NODE="8",
        PYTHON=str(capture),
        MODEL_PATH="Qwen/Qwen3-4B-Instruct-2507",
        EXPERIMENT_NAME="package-test",
    )
    subprocess.run(
        ["bash", str(out / "code/train.sh"), "--dry-run"], cwd=source, env=env, check=True, capture_output=True
    )
    argv = json.loads(captured.read_text())
    profile = load_profile()
    profile["local_root"] = str(tmp_path / "runs")
    settings = settings_for_run(profile, "package-test")
    overlay = make_overlay(settings, profile, "package-test", "ppo_trainer")
    overlay["hydra"] = {"searchpath": [f"file://{source / 'verl/trainer/config'}"]}
    config = validate_training_config(overlay, argv[argv.index("--") + 1 :], settings)
    policy = config.actor_rollout_ref.actor.policy_loss
    assert config.trainer.total_training_steps == 7 and config.trainer.resume_mode == "disable"
    assert config.trainer.save_freq == 1 and config.trainer.test_freq == -1
    assert config.data.train_batch_size == 32 and config.data.gen_batch_size == 32
    assert config.actor_rollout_ref.actor.ulysses_sequence_parallel_size == 1
    assert config.actor_rollout_ref.actor.ppo_max_token_len_per_gpu == 24576
    assert (policy.loss_mode == "npo") == algo.startswith("bpo")
    assert (policy.npo_scope == "token") == algo.startswith("bpo-v2")
    assert policy.npo_anchor_mix == (0.5 if algo == "bpo-v2-alpha" else 1.0)
    assert not config.algorithm.norm_adv_by_std_in_grpo


def test_training_package_requires_committed_sources_and_a_known_algorithm(committed_repo, tmp_path):
    script = str(committed_repo / "amlt/rl/train/prepare.sh")
    unknown = subprocess.run(["bash", script, "ppo", str(tmp_path / "a")], capture_output=True, text=True)
    assert unknown.returncode == 2 and "usage" in unknown.stderr
    recipe = committed_repo / "integrations/azure/recipes/qwen3_4b_dapo/train_algo.sh"
    original = recipe.read_text()
    recipe.write_text(original + "# local edit\n")
    try:
        dirty = subprocess.run(["bash", script, "sc", str(tmp_path / "b")], capture_output=True, text=True)
    finally:
        recipe.write_text(original)
    assert dirty.returncode == 2 and "Commit" in dirty.stderr and not (tmp_path / "b").exists()


def test_countdown_package(committed_repo, tmp_path):
    script = str(committed_repo / "amlt/rl/train/prepare.sh")
    out = tmp_path / "countdown"
    env = {**os.environ, "TASK": "countdown", "STEPS": "120"}
    subprocess.run(["bash", script, "tis-sc", str(out)], env=env, check=True)
    job = (out / "job.yaml").read_text()
    assert 'TASK: "countdown"' in job and 'ALGO: "tis-sc"' in job and "name: rl-countdown" in job
    assert 'NNODES: "2"' in job and "sku: 2x80G8-A100-IB-NvLink" in job
    assert 'TOTAL_STEPS: "120"' in job and 'SAVE_FREQ: "12"' in job and 'TEST_FREQ: "25"' in job
    assert "MODEL_BLOB_DIR: Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca" in job
    assert 'DATA_BLOB_DIR: "generated:seed=0"' in job and "USER" not in job
    with tarfile.open(out / "code/verl-src.tar.gz") as archive:
        names = set(archive.getnames())
    assert {
        "integrations/azure/recipes/qwen3_06b_countdown/countdown.py",
        "integrations/azure/recipes/qwen3_06b_countdown/ood_kl.py",
        "integrations/azure/recipes/qwen3_06b_countdown/ood_nll.py",
        "integrations/azure/recipes/qwen3_06b_countdown/train_algo.sh",
    } <= names
    assert 'SAMPLER_SYNC_EVERY: "1"' in job and 'SAMPLER_NOISE_SCALE: "0"' in job  # no mismatch by default
    # Every checkpoint stays on node-0 for the OOD KL scorer; the DAPO profile still prunes.
    assert "keep_local_checkpoints: 1000\n" in (out / "code/profile.yaml").read_text()
    assert "keep_local_checkpoints: 2\n" in (committed_repo / "amlt/rl/train/code/profile.yaml").read_text()
    bad_settings = (
        {"TASK": "countdown", "SMOKE": "1"},
        {"TASK": "countdown", "STEPS": "0"},
        {"TASK": "gsm8k"},
        {"MISMATCH": "stale"},  # the presets belong to the Countdown setting
        {"TASK": "countdown", "MISMATCH": "quant"},
        {"TASK": "countdown", "MISMATCH": "stale", "SYNC_EVERY": "0"},
        {"TASK": "countdown", "MISMATCH": "noise", "NOISE_SCALE": "-1"},
        {"TASK": "countdown", "UPDATES": "3"},
        {"UPDATES": "4"},
    )
    for bad in bad_settings:
        result = subprocess.run(
            ["bash", script, "sc", str(tmp_path / "bad")], env={**os.environ, **bad}, capture_output=True, text=True
        )
        assert result.returncode == 2 and not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "env,sync_every,noise,steps,suffix",
    [
        ({"MISMATCH": "stale"}, "65", "0", "650", "-countdown-stale65"),
        ({"MISMATCH": "noise"}, "1", "0.05", "300", "-countdown-noise0.05"),
        # With 4 updates per step the sampler is refreshed every 16 steps = 64 optimizer updates.
        ({"MISMATCH": "stale", "UPDATES": "4", "SAVE_FREQ": "32"}, "16", "0", "480", "-countdown-u4-stale16"),
        (
            {"MISMATCH": "stale", "SYNC_EVERY": "33", "STEPS": "99", "TEST_FREQ": "11"},
            "33",
            "0",
            "99",
            "-countdown-stale33",
        ),
        ({"MISMATCH": "noise", "NOISE_SCALE": "0.02", "UPDATES": "4"}, "1", "0.02", "300", "-countdown-u4-noise0.02"),
        ({"MISMATCH": "noise-stale", "UPDATES": "4"}, "16", "0.05", "480", "-countdown-u4-noise0.05-stale16"),
    ],
)
def test_countdown_mismatch_presets(committed_repo, tmp_path, env, sync_every, noise, steps, suffix):
    script = str(committed_repo / "amlt/rl/train/prepare.sh")
    subprocess.run(["bash", script, "bpo-v2"], env={**os.environ, "TASK": "countdown", **env}, check=True, cwd=tmp_path)
    (out,) = tmp_path.glob("amlt-rl-bpo-v2-*")
    assert out.name.endswith(suffix)
    job = (out / "job.yaml").read_text()
    assert f'SAMPLER_SYNC_EVERY: "{sync_every}"' in job and f'SAMPLER_NOISE_SCALE: "{noise}"' in job
    assert f'TOTAL_STEPS: "{steps}"' in job and f'TEST_FREQ: "{env.get("TEST_FREQ", "25")}"' in job
    # Stale and noise-stale runs checkpoint on refresh boundaries; the others keep ten checkpoints.
    updates = int(env.get("UPDATES", "1"))
    save_every = (2 if updates == 1 else 3) * int(sync_every) if env["MISMATCH"] in ("stale", "noise-stale") else int(steps) // 10
    save_every = int(env.get("SAVE_FREQ", save_every))
    assert f'SAVE_FREQ: "{save_every}"' in job
    assert f'UPDATES_PER_STEP: "{env.get("UPDATES", "1")}"' in job


def test_smoke_package_and_image_allowlist(committed_repo, tmp_path):
    script = str(committed_repo / "amlt/rl/train/prepare.sh")
    out = tmp_path / "smoke"
    subprocess.run(["bash", script, "bpo-v2", str(out)], env={**os.environ, "SMOKE": "1"}, check=True)
    job = (out / "job.yaml").read_text()
    assert 'NNODES: "2"' in job and "sku: 2x80G8-A100-IB-NvLink" in job and "name: rl-dapo-smoke" in job
    assert 'EXTRA_OVERRIDES: "data.train_batch_size=32 data.gen_batch_size=32"' in job
    assert 'TOTAL_STEPS: "1"' in job and "workspace_resource_group: YOUR_RESOURCE_GROUP" in job
    # AzCopy needs one named identity: job.yaml selects it and the node entry forwards its client ID.
    assert "_AZUREML_SINGULARITY_JOB_UAI: /subscriptions/" in job
    node = (out / "code/batch-node.sh").read_text()
    assert "AZCOPY_MSI_CLIENT_ID=${AZCOPY_MSI_CLIENT_ID:-${AZURE_CLIENT_ID:?" in node
    assert node.index("AZCOPY_MSI_CLIENT_ID=") < node.index("azcopy copy")
    check = str(REPO / "amlt/rl/check_image.sh")
    assert subprocess.run(["bash", check, str(out / "job.yaml")]).returncode == 0
    approved = (
        "registry: YOUR_REGISTRY.azurecr.io\n  image: YOUR_NAMESPACE/nvpt_2602_v9:safe"
    )
    assert approved in job
    hidden = "description: |\n  " + approved + "\nenvironment: {registry: docker.io, image: unapproved:latest}\n"
    bad_cases = {
        "tag": job.replace("nvpt_2602_v9:safe", "nvpt_2602_v9:latest"),
        "registry": job.replace("registry: YOUR_REGISTRY.azurecr.io", "registry: x.io"),
        "retired-image": job.replace(approved, "registry: mcr.microsoft.com\n  image: aifx/acpt/stable-ubuntu2204-cu126-py310-torch28x:biweekly.202611.1"),
        # Approved text in a description must not satisfy the check; the real image is a flow mapping.
        "flow-mapping": hidden,
        # A later duplicate key would win in YAML.
        "duplicate-key": job.replace(approved, approved + "\n  image: unapproved:latest"),
        # A nested environment could carry another image.
        "nested": job + "    environment:\n      registry: docker.io\n      image: unapproved:latest\n",
        "missing": "jobs: []\n",
        "not-yaml": "environment: [unclosed\n",
    }
    for name, text in bad_cases.items():
        bad = tmp_path / f"bad-{name}.yaml"
        bad.write_text(text)
        rejected = subprocess.run(["bash", check, str(bad)], capture_output=True, text=True)
        assert rejected.returncode == 1 and "not approved" in rejected.stderr, name
    assert subprocess.run(["bash", check], capture_output=True).returncode == 2
    # Without PyYAML the check fails closed rather than matching text.
    no_yaml = tmp_path / "python-without-yaml"
    no_yaml.write_text("#!/bin/sh\nexit 1\n")
    no_yaml.chmod(0o755)
    env = {"PATH": f"{tmp_path}:/usr/bin:/bin", "CHECK_IMAGE_PYTHON": str(no_yaml)}
    (tmp_path / "python3").symlink_to(no_yaml)
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    for name in ("check_image.sh", "check_image.py"):
        shutil.copy2(REPO / "amlt/rl" / name, isolated / name)
    closed = subprocess.run(
        ["bash", str(isolated / "check_image.sh"), str(out / "job.yaml")], env=env, capture_output=True
    )
    assert closed.returncode == 1 and b"PyYAML" in closed.stderr


def test_relative_output_directory_is_resolved_against_the_caller(committed_repo, tmp_path):
    script = str(committed_repo / "amlt/rl/train/prepare.sh")
    subprocess.run(["bash", script, "sc", "relative-job"], cwd=tmp_path, check=True, capture_output=True)
    assert (tmp_path / "relative-job/code/verl-src.tar.gz").stat().st_size > 0


def load_cluster():
    spec = importlib.util.spec_from_file_location("amlt_rl_cluster", REPO / "amlt/rl/train/code/cluster.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "env,message",
    [
        ({"ALGO": "bpo"}, "ALGO must be one of"),
        ({"ALGO": "bpo-v2", "RESUME_RUN": "sc-dapo-20261201-000000Z-0a1b2c3d", "RESUME_STEP": "10"}, "not trained"),
        ({"ALGO": "sc", "TASK": "gsm8k"}, "TASK must be one of"),
        (
            {"ALGO": "sc", "TASK": "countdown", "RESUME_RUN": "sc-dapo-20261201-000000Z-0a1b2c3d", "RESUME_STEP": "10"},
            "not trained",
        ),
        (
            {
                "ALGO": "sc",
                "TASK": "countdown",
                "RESUME_RUN": "sc-countdown-20261201-000000Z-0a1b2c3d",
                "RESUME_STEP": "10",
                "SAMPLER_NOISE_SCALE": "0.05",
            },
            "SAMPLER_NOISE_SCALE",
        ),
        (
            {
                "ALGO": "sc",
                "TASK": "countdown",
                "RESUME_RUN": "sc-countdown-20261201-000000Z-0a1b2c3d",
                "RESUME_STEP": "10",
                "SAMPLER_SYNC_EVERY": "16",
            },
            "multiple of SAMPLER_SYNC_EVERY",
        ),
    ],
)
def test_cluster_rejects_unknown_algorithm_and_cross_algorithm_resume(monkeypatch, env, message):
    cluster = load_cluster()
    for key, value in {"NNODES": "4", "NGPUS_PER_NODE": "8", "TOTAL_STEPS": "20", "SAVE_FREQ": "10", **env}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(cluster.socket, "gethostname", lambda: "node-1")
    monkeypatch.setattr(cluster.socket, "gethostbyname", lambda name: "127.0.0.1")
    monkeypatch.setattr(cluster, "TCPStore", lambda *a, **k: pytest.fail("rendezvous must not start"))
    with pytest.raises(ValueError, match=message):
        cluster.main()


class FakeBlob:
    """In-memory stand-in for the run's Blob prefix."""

    def __init__(self, objects=None):
        self.objects = dict(objects or {})

    def put_json(self, key, value):
        self.objects[key] = json.loads(json.dumps(value))

    def get_json(self, key):
        return self.objects[key]


def test_resume_is_bound_to_the_settings_that_define_the_experiment(monkeypatch, tmp_path, capsys):
    cluster = load_cluster()
    (tmp_path / "SOURCE_REVISION").write_text("aaaa\n")
    settings = {
        "ALGO": "bpo-v2",
        "NPO_ANCHOR_MIX": "0.5",
        "TIS_THRESHOLD": "2.0",
        "EXTRA_OVERRIDES": "",
        "MODEL_BLOB_DIR": "https://a/model",
        "DATA_BLOB_DIR": "https://a/data",
        "NNODES": "4",
        "NGPUS_PER_NODE": "8",
        "BATCH_CODE": str(tmp_path),
    }
    for key, value in settings.items():
        monkeypatch.setenv(key, value)
    blob = FakeBlob()
    cluster.bind_identity(blob, "")
    recorded = blob.objects[cluster.IDENTITY_KEY]
    assert recorded["ALGO"] == "bpo-v2" and recorded["source_revision"] == "aaaa"
    # Run length is not part of the identity: an unchanged resume passes.
    monkeypatch.setenv("TOTAL_STEPS", "400")
    cluster.bind_identity(blob, "bpo-v2-dapo-x")
    # Same ALGO and run name, but the effective objective or its inputs change.
    changes = {
        "EXTRA_OVERRIDES": "actor_rollout_ref.actor.policy_loss.npo_scope=sequence",
        "NPO_ANCHOR_MIX": "0.2",
        "MODEL_BLOB_DIR": "https://a/other-model",
        "NNODES": "8",
    }
    for key, value in changes.items():
        monkeypatch.setenv(key, value)
        with pytest.raises(ValueError, match=f"Resume would change the experiment.*{key}"):
            cluster.bind_identity(blob, "bpo-v2-dapo-x")
        monkeypatch.setenv(key, settings[key])
    assert blob.objects[cluster.IDENTITY_KEY] == recorded  # a refused resume never rewrites the record
    # A different source revision is reported, not refused.
    (tmp_path / "SOURCE_REVISION").write_text("bbbb\n")
    capsys.readouterr()
    cluster.bind_identity(blob, "bpo-v2-dapo-x")
    assert "RESUME_SOURCE_CHANGED aaaa -> bbbb" in capsys.readouterr().out
    # A run without a record cannot be verified.
    with pytest.raises(RuntimeError, match="cannot be verified"):
        cluster.bind_identity(FakeBlob(), "bpo-v2-dapo-x")




def test_exports_written_on_another_node_are_fetched_before_scoring(tmp_path):
    cluster = load_cluster()
    export = "actor/huggingface"
    local, remote = tmp_path / "global_step_20", tmp_path / "global_step_40"
    (local / export).mkdir(parents=True)
    (local / export / "config.json").write_text("{}")
    (local / export / "model.safetensors").write_bytes(b"weights")
    remote.mkdir()
    (tmp_path / "latest_checkpointed_iteration.txt").write_text("40")
    parts = [
        {"node_id": "a", "prefix": "checkpoints/global_step_40/g/nodes/a", "files": {"actor/model_rank_8.pt": {}}},
        {"node_id": "b", "prefix": "checkpoints/global_step_40/g/nodes/b", "files": {f"{export}/config.json": {}}},
    ]

    class Blob:
        downloads = []

        def get_json(self, key):
            assert key == "checkpoints/global_step_40/COMMITTED.json"
            return {"parts": parts}

        def download_directory(self, prefix, destination):
            self.downloads.append(prefix)
            (destination / "config.json").write_text("{}")
            (destination / "model.safetensors").write_bytes(b"weights")

    blob = Blob()
    cluster.fetch_exports(blob, tmp_path, expected_steps=[20, 40])
    assert blob.downloads == [f"checkpoints/global_step_40/g/nodes/b/{export}"]
    cluster.fetch_exports(blob, tmp_path, expected_steps=[20, 40])  # everything is local now
    assert len(blob.downloads) == 1

    # Missing export in COMMITTED.json must fail closed instead of being skipped.
    missing_dir = tmp_path / "global_step_60"
    missing_dir.mkdir()

    class MissingBlob:
        def get_json(self, key):
            return {"parts": [{"node_id": "a", "prefix": "p", "files": {"actor/model_rank_0.pt": {}}}]}

    with pytest.raises(RuntimeError, match="No node exported"):
        cluster.fetch_exports(MissingBlob(), tmp_path, expected_steps=[20, 40, 60])
