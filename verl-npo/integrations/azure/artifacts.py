"""Snapshot live local files before sending them to Blob Storage."""

import os
import shutil
import tempfile
from pathlib import Path

from .settings import Settings
from .storage import BlobStore, safe_component

ARTIFACT_DIRS = ("logs", "metrics", "trajectories", "validation", "wandb", "config")


def prepare_node(settings_dict):
    settings = Settings(**settings_dict)
    root = Path(settings.run_dir)
    for name in (*ARTIFACT_DIRS, "checkpoints", ".azure"):
        (root / name).mkdir(parents=True, exist_ok=True)


def snapshot_file(source, destination):
    """Copy the observed prefix, excluding an incomplete final JSONL record."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as reader, destination.open("wb") as writer:
        remaining = os.fstat(reader.fileno()).st_size
        while remaining:
            chunk = reader.read(min(remaining, 8 * 1024 * 1024))
            if not chunk:
                break
            writer.write(chunk)
            remaining -= len(chunk)
    if source.suffix == ".jsonl":
        with destination.open("r+b") as stream:
            end = stream.seek(0, os.SEEK_END)
            while end:
                start = max(0, end - 65536)
                stream.seek(start)
                chunk = stream.read(end - start)
                newline = chunk.rfind(b"\n")
                if newline >= 0:
                    stream.truncate(start + newline + 1)
                    break
                end = start
            else:
                stream.truncate(0)
    shutil.copystat(source, destination)


def sync_node(settings_dict, node_id, token):
    settings = Settings(**settings_dict)
    root = Path(settings.run_dir)
    if not root.exists():
        return {"node_id": node_id, "files": 0}
    private = root / ".azure"
    private.mkdir(parents=True, exist_ok=True)
    copied = 0
    with tempfile.TemporaryDirectory(prefix="snapshot-", dir=private) as temporary:
        snapshot = Path(temporary)
        for name in ARTIFACT_DIRS:
            folder = root / name
            if not folder.is_dir() or folder.is_symlink():
                continue
            for source in folder.rglob("*"):
                if source.is_symlink() or not source.is_file():
                    continue
                destination = snapshot / source.relative_to(root)
                try:
                    snapshot_file(source, destination)
                    copied += 1
                except FileNotFoundError:
                    # W&B may rotate a file while the snapshot is being collected.
                    destination.unlink(missing_ok=True)
                    continue
        if copied:
            BlobStore(settings, token=token).sync_directory(snapshot, f"artifacts/nodes/{safe_component(node_id)}")
    return {"node_id": node_id, "files": copied}


def on_cluster(function, settings, token=None, *, wait_for_all=False):
    """Run once on every live node, including a driver-only CPU node."""
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    refs = []
    for node in ray.nodes():
        if not node["Alive"]:
            continue
        args = (settings.as_dict(),) if token is None else (settings.as_dict(), node["NodeID"], token)
        refs.append(
            ray.remote(num_cpus=0, max_retries=0)(function)
            .options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False))
            .remote(*args)
        )
    if wait_for_all:
        return ray.get(refs)
    return ray.get(refs, timeout=(settings.transfer_timeout + 70) * settings.transfer_attempts + 120)
