"""Exercise actual Ray node dispatch with a local stand-in for the AzCopy binary."""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import ray
from omegaconf import OmegaConf
from ray.cluster_utils import Cluster
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from integrations.azure.artifacts import on_cluster, prepare_node, sync_node
from integrations.azure.checkpoint import (
    AzureCheckpointCallback,
    restore,
    retry_pending_checkpoints,
    retry_pending_on_node,
)
from integrations.azure.settings import Settings
from integrations.azure.storage import BlobStore, atomic_json


def test_two_ray_nodes_publish_and_restore(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    executable = bin_dir / "azcopy"
    executable.write_text("""#!/usr/bin/env python3
import os, shutil, sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

if (Path(os.environ["FAKE_BLOB_ROOT"]) / "outage").exists():
    print("HTTP 503 ServerBusy: " + sys.argv[3], file=sys.stderr)
    sys.exit(1)

def local(value):
    if value.startswith("https://"):
        return Path(os.environ["FAKE_BLOB_ROOT"]) / unquote(urlsplit(value).path).lstrip("/")
    return Path(value)

source, destination = local(sys.argv[2]), local(sys.argv[3])
if source.is_dir():
    shutil.copytree(source, destination, dirs_exist_ok=True)
else:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
""")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("FAKE_BLOB_ROOT", str(tmp_path / "blob"))
    monkeypatch.setenv("AZURE_STORAGE_SAS_TOKEN", "sig=cpu-test")
    monkeypatch.setenv("RAY_ENABLE_UV_RUN_RUNTIME_ENV", "0")
    settings = Settings(
        account="testaccount",
        container="data",
        blob_path="test/run",
        run_dir=str(tmp_path / "run"),
        auth="sas",
        transfer_attempts=1,
        transfer_timeout=30,
    )
    runtime_env = {
        "env_vars": {
            "PATH": os.environ["PATH"],
            "FAKE_BLOB_ROOT": os.environ["FAKE_BLOB_ROOT"],
            "AZURE_STORAGE_SAS_TOKEN": "sig=cpu-test",
            "PYTHONPATH": str(Path(__file__).resolve().parents[3]),
        }
    }
    cluster = Cluster()
    try:
        cluster.add_node(num_cpus=1, num_gpus=0, object_store_memory=80 * 1024**2, include_dashboard=False)
        cluster.add_node(num_cpus=1, num_gpus=0, object_store_memory=80 * 1024**2, include_dashboard=False)
        ray.init(
            address=cluster.address,
            log_to_driver=False,
            runtime_env=runtime_env,
        )

        @ray.remote(num_cpus=0)
        class Worker:
            pass

        nodes = [node["NodeID"] for node in ray.nodes() if node["Alive"]]
        assert len(nodes) == 2
        workers = [
            Worker.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node, soft=False)).remote()
            for node in nodes
        ]
        on_cluster(prepare_node, settings)
        checkpoint_dir = Path(settings.run_dir) / "checkpoints/global_step_10"
        (checkpoint_dir / "actor").mkdir(parents=True)
        (checkpoint_dir / "actor/model.pt").write_bytes(b"complete-weights")
        (checkpoint_dir / "data.pt").write_bytes(b"dataloader")
        config = OmegaConf.create(
            {
                "azure": settings.as_dict(),
                "trainer": {"use_v1": True, "default_local_dir": str(checkpoint_dir.parent), "default_hdfs_dir": None},
                "actor_rollout_ref": {"actor": {"checkpoint": {"async_save": False}}},
            }
        )
        callback = AzureCheckpointCallback(config)
        trainer = SimpleNamespace(actor_rollout_wg=SimpleNamespace(workers=workers), use_critic=False)
        outage = tmp_path / "blob/outage"
        outage.parent.mkdir()
        outage.touch()
        # A transfer failure must not escape the callback or publish a partial checkpoint.
        callback.on_save(trainer, 10, str(checkpoint_dir))
        pending = Path(settings.run_dir) / ".azure/pending-checkpoints/global_step_10.json"
        assert pending.exists()
        assert (checkpoint_dir / "data.pt").exists()
        assert not list((tmp_path / "blob").rglob("COMMITTED.json"))
        outage.unlink()
        for worker in workers:
            ray.kill(worker)
        # Finalization can drain the persisted queue after training actors are gone.
        assert all(on_cluster(retry_pending_on_node, settings))
        assert not pending.exists()
        manifest = BlobStore(settings).get_json("checkpoints/global_step_10/COMMITTED.json")
        assert {part["node_id"] for part in manifest["parts"]} == set(nodes)

        (Path(settings.run_dir) / "logs/train.log").write_text("hello\n")
        synced = on_cluster(sync_node, settings, "sig=cpu-test")
        assert {item["node_id"] for item in synced} == set(nodes)
        restored = restore(replace(settings, run_dir=str(tmp_path / "resumed")))
        assert (restored / "actor/model.pt").read_bytes() == b"complete-weights"
        assert (restored / "data.pt").read_bytes() == b"dataloader"

        # A new Ray cluster reuses this experiment's disks but not its node IDs.
        root = Path(settings.run_dir)
        queue = root / ".azure/pending-checkpoints"
        old_path = root / "checkpoints/global_step_20"
        old_path.mkdir()
        (old_path / "data.pt").write_bytes(b"old-cluster-checkpoint")
        atomic_json(queue / "global_step_20.json", {"step": 20, "nodes": nodes})
        ray.shutdown()
        cluster.shutdown()
        cluster = Cluster()
        cluster.add_node(num_cpus=1, num_gpus=0, object_store_memory=80 * 1024**2, include_dashboard=False)
        cluster.add_node(num_cpus=1, num_gpus=0, object_store_memory=80 * 1024**2, include_dashboard=False)
        ray.init(address=cluster.address, log_to_driver=False, runtime_env=runtime_env)
        new_nodes = [node["NodeID"] for node in ray.nodes() if node["Alive"]]
        assert len(new_nodes) == 2 and not set(nodes).intersection(new_nodes)
        # The second record has current IDs, but its source directory was lost.
        # Its typed error must survive RayTaskError serialization from the workers.
        atomic_json(queue / "global_step_30.json", {"step": 30, "nodes": new_nodes})
        current = root / "checkpoints/global_step_40"
        current.mkdir()
        (current / "data.pt").write_bytes(b"new-cluster-checkpoint")
        atomic_json(queue / "global_step_40.json", {"step": 40, "nodes": new_nodes})
        assert not retry_pending_checkpoints(settings)  # two archived failures remain visible
        assert not list(queue.glob("*.json"))
        failures = [json.loads(path.read_text()) for path in (root / ".azure/failed-checkpoints").glob("*.json")]
        assert {record["record"]["step"] for record in failures} == {20, 30}
        assert all(record["phase"] == "upload" for record in failures)
        latest = BlobStore(settings).get_json("checkpoints/latest.json")
        assert latest["step"] == 40
        assert (old_path / "data.pt").read_bytes() == b"old-cluster-checkpoint"
        assert not list((tmp_path / "blob/data/test/run/checkpoints/global_step_20").glob("COMMITTED.json"))
        assert not list((tmp_path / "blob/data/test/run/checkpoints/global_step_30").glob("COMMITTED.json"))
        assert not retry_pending_checkpoints(settings)
        assert BlobStore(settings).get_json("checkpoints/latest.json") == latest
        restored = restore(replace(settings, run_dir=str(tmp_path / "resumed-after-restart")))
        assert (restored / "data.pt").read_bytes() == b"new-cluster-checkpoint"
    finally:
        ray.shutdown()
        cluster.shutdown()
