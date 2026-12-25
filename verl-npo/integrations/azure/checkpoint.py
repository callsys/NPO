"""Publish complete distributed checkpoints through verl's v1 callback interface."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from .settings import Settings, load_profile, settings_for_run
from .storage import BlobNotFound, BlobStore, TransferError, atomic_json, redact, safe_component, warn_failure

UPLOADED = ".azure-uploaded.json"


class UnrecoverableCheckpointError(TransferError):
    """The recorded checkpoint cannot be uploaded by retrying the same inputs."""


class CheckpointNodesUnavailable(UnrecoverableCheckpointError):
    """Original Ray node identities no longer exist in the live cluster."""


class CheckpointFilesMissing(UnrecoverableCheckpointError):
    """A completed checkpoint's local source directory/files have disappeared."""


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(directory):
    files = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Checkpoint symlinks are unsupported: {path.name}")
        if path.is_file() and path.name != UPLOADED:
            files[path.relative_to(directory).as_posix()] = {"size": path.stat().st_size, "sha256": file_digest(path)}
    return files


def upload_node(settings_dict, checkpoint_dir, generation, node_id, token):
    settings = Settings(**settings_dict)
    path = Path(checkpoint_dir)
    try:
        files = inventory(path)
    except FileNotFoundError as exc:
        raise CheckpointFilesMissing(f"Checkpoint files disappeared on node {node_id}: {path}") from exc
    if not files:
        raise CheckpointFilesMissing(f"Checkpoint files missing on node {node_id}: {path}")
    prefix = f"checkpoints/{path.name}/{safe_component(generation)}/nodes/{safe_component(node_id)}"
    BlobStore(settings, token=token).upload_directory(path, prefix)
    return {"node_id": node_id, "prefix": prefix, "files": files}


def mark_and_prune(settings_dict, checkpoint_dir, manifest):
    settings = Settings(**settings_dict)
    current = Path(checkpoint_dir)
    root = Path(settings.run_dir).resolve() / "checkpoints"
    if current.resolve().parent != root or current.name != f"global_step_{manifest['step']}":
        raise ValueError("Refusing checkpoint cleanup outside this experiment")
    atomic_json(current / UPLOADED, {"step": manifest["step"], "generation": manifest["generation"]})
    completed = sorted(
        (
            p
            for p in root.iterdir()
            if re.fullmatch(r"global_step_[0-9]+", p.name) and not p.is_symlink() and (p / UPLOADED).is_file()
        ),
        key=lambda p: int(p.name.removeprefix("global_step_")),
        reverse=True,
    )
    for old in completed[settings.keep_local_checkpoints :]:
        if old != current:
            shutil.rmtree(old)


def validate_parts(parts):
    merged = {}
    for part in parts:
        for name, metadata in part["files"].items():
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name:
                raise ValueError("Invalid checkpoint manifest path")
            if name in merged and merged[name] != metadata:
                raise ValueError(f"Different nodes wrote conflicting checkpoint file: {name}")
            merged[name] = metadata
    if not merged:
        raise ValueError("Checkpoint manifest contains no files")
    return merged


def _worker_node_id(_worker):
    import ray

    return ray.get_runtime_context().get_node_id()


class AzureCheckpointCallback:
    """Implements CheckpointCallback.on_save without importing GPU libraries in the uploader."""

    def __init__(self, config=None):
        from omegaconf import OmegaConf

        self.settings = Settings(**OmegaConf.to_container(config.azure, resolve=True))
        self.config = config
        if not config.trainer.use_v1:
            raise ValueError("Azure checkpoint callbacks require trainer.use_v1=true")
        expected = Path(self.settings.run_dir).resolve() / "checkpoints"
        if Path(config.trainer.default_local_dir).resolve() != expected:
            raise ValueError("trainer.default_local_dir must equal azure.run_dir/checkpoints")
        if config.trainer.get("default_hdfs_dir"):
            raise ValueError("Use default_hdfs_dir=null with Azure checkpoint uploads")
        for key in ("max_actor_ckpt_to_keep", "max_critic_ckpt_to_keep", "remove_previous_ckpt_in_save"):
            if config.trainer.get(key):
                raise ValueError(f"Disable trainer.{key}; Azure manages retention after successful uploads")
        for key in ("actor_rollout_ref.actor.checkpoint.async_save", "critic.checkpoint.async_save"):
            if OmegaConf.select(config, key, default=False):
                raise ValueError("Azure uploads require checkpoint.async_save=false (async training is supported)")

    @staticmethod
    def _nodes(trainer):
        import ray

        groups = [trainer.actor_rollout_wg]
        if trainer.use_critic:
            groups.append(trainer.critic_wg)
        workers = [worker for group in groups for worker in group.workers]
        node_ids = ray.get([worker.__ray_call__.remote(_worker_node_id) for worker in workers])
        nodes = dict(zip(node_ids, workers, strict=True))
        # The driver contributes data.pt and TransferQueue state, even on a separate CPU node.
        nodes[ray.get_runtime_context().get_node_id()] = None
        return nodes

    @staticmethod
    def _on_nodes(nodes, function, args):
        import ray
        from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

        alive = {node["NodeID"] for node in ray.nodes() if node["Alive"]}
        missing = set(nodes) - alive
        if missing:
            raise CheckpointNodesUnavailable(f"Checkpoint nodes are unavailable: {sorted(missing)}")
        refs = []
        for node_id in nodes:
            # Independent tasks also work after training actors have exited.
            refs.append(
                ray.remote(num_cpus=0, max_retries=0)(function)
                .options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=node_id, soft=False))
                .remote(*args(node_id))
            )
        results, errors = [], []
        for ref in refs:
            try:
                results.append(ray.get(ref))
            except Exception as exc:
                errors.append(exc)
        # Drain all dispatched uploads before another attempt or cleanup can start.
        if errors:
            # RayTaskError.as_instanceof_cause preserves the user's exception type.
            # A missing shard is terminal even if another node also hit a network error.
            for error in errors:
                if isinstance(error, UnrecoverableCheckpointError):
                    raise error
            alive = {node["NodeID"] for node in ray.nodes() if node["Alive"]}
            missing = set(nodes) - alive
            if missing:
                raise CheckpointNodesUnavailable(f"Checkpoint nodes disappeared during upload: {sorted(missing)}")
            raise errors[0]
        return results

    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        if async_save:
            raise ValueError("Cannot publish a checkpoint while asynchronous writes are in flight")
        path = Path(checkpoint_dir).resolve()
        if path != Path(self.settings.run_dir).resolve() / "checkpoints" / f"global_step_{global_step}":
            raise ValueError("Unexpected checkpoint path")
        nodes = set(self._nodes(trainer))
        record = {"step": global_step}
        if queue_state := kwargs.get('queue_state'):
            nodes.update(queue_state['queue_nodes'])
            record.update(queue_files=queue_state['queue_files'], queue_units=queue_state['queue_units'])
        record['nodes'] = sorted(nodes)
        queue = Path(self.settings.run_dir) / ".azure" / "pending-checkpoints"
        # Only the native completed-save callback may enqueue a checkpoint.
        atomic_json(queue / f"global_step_{global_step}.json", record)
        # The launcher drains this durable queue outside the training process.


def _has_quarantined_checkpoints(settings):
    return any((Path(settings.run_dir) / ".azure" / "failed-checkpoints").glob("*.json"))


def quarantine_checkpoint(settings, record_path, error, phase):
    """Archive the original record and diagnosis before removing it from the active queue."""
    destination = (
        Path(settings.run_dir) / ".azure" / "failed-checkpoints" / f"{record_path.stem}.{uuid.uuid4().hex}.json"
    )
    atomic_json(
        destination,
        {
            "version": 1,
            "failed_at": datetime.now(timezone.utc).isoformat(),
            "phase": phase,
            "record_name": record_path.name,
            "record": json.loads(record_path.read_text()),
            "error_type": type(error).__name__,
            "error": redact(error),
        },
    )
    record_path.unlink()
    warn_failure(
        settings,
        f"{record_path.stem} quarantined at {destination}; remaining local files retained; "
        "continuing with later checkpoints",
        error,
    )


def retry_pending_checkpoints(settings, dispatch=None):
    """Retry in step order; quarantine terminal failures without blocking later steps.

    False means pending OR quarantined records remain, not that no progress was made.
    Quarantined records are never automatically re-enqueued or published.
    """
    queue = Path(settings.run_dir) / ".azure" / "pending-checkpoints"
    if not queue.exists():
        return not _has_quarantined_checkpoints(settings)
    dispatch = dispatch or AzureCheckpointCallback._on_nodes
    with (queue / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True  # Another node may see the same shared filesystem.
        records = sorted(queue.glob("global_step_*.json"), key=lambda p: int(p.stem.removeprefix("global_step_")))
        pending = False
        for record_path in records:
            record = {}
            phase = "upload"
            try:
                record = json.loads(record_path.read_text())
                step, nodes = record["step"], record["nodes"]
                if not isinstance(step, int) or step < 0 or not nodes or record_path.stem != f"global_step_{step}":
                    raise ValueError("Invalid pending checkpoint record")
                path = Path(settings.run_dir).resolve() / "checkpoints" / f"global_step_{step}"
                generation = uuid.uuid4().hex
                store = BlobStore(settings)
                token = store.authorization()
                parts = dispatch(
                    nodes,
                    upload_node,
                    lambda node, path=path, generation=generation, token=token: (
                        settings.as_dict(),
                        str(path),
                        generation,
                        node,
                        token,
                    ),
                )
                files = validate_parts(parts)
                manifest = {"version": 1, "step": step, "generation": generation, "parts": parts}
                if 'queue_units' in record:
                    from .async_resume import validate_training_files
                    from .queue_checkpoint import require_files

                    try:
                        validate_training_files(files)
                        require_files(files, record['queue_units'])
                        for name in record['queue_files']:
                            if name not in files or files[name]['size'] <= 0:
                                raise ValueError(f'Missing TransferQueue shard {name}')
                    except ValueError as exc:
                        raise CheckpointFilesMissing(str(exc)) from exc
                    manifest['queue_units'] = record['queue_units']
                # Each attempt has a new prefix; partial attempts cannot become restorable.
                phase = "publish"
                store.put_json(f"checkpoints/global_step_{step}/COMMITTED.json", manifest)
                latest_step = 0
                if "queue_units" in record:
                    try:
                        latest_step = int(store.get_json("checkpoints/latest.json")["step"])
                    except BlobNotFound:
                        pass
                if step >= latest_step:
                    store.put_json("checkpoints/latest.json", {"version": 1, "step": step, "generation": generation})
                phase = "cleanup"
                dispatch(
                    nodes,
                    mark_and_prune,
                    lambda _node, path=path, manifest=manifest: (settings.as_dict(), str(path), manifest),
                )
                record_path.unlink()
                print(f"[azure] checkpoint step {step} committed from {len(parts)} nodes", flush=True)
            except UnrecoverableCheckpointError as exc:
                try:
                    quarantine_checkpoint(settings, record_path, exc, phase)
                except Exception as archive_error:
                    # Preserve the active record if its diagnostic could not be archived.
                    warn_failure(
                        settings, f"Could not quarantine {record_path.stem}; upload remains pending", archive_error
                    )
                    return False
            except Exception as exc:
                warn_failure(
                    settings, f"{record_path.stem} upload pending; local files retained; training may continue", exc
                )
                if "queue_units" in record:
                    pending = True
                    continue
                return False
    return not pending and not _has_quarantined_checkpoints(settings)


def retry_pending_on_node(settings_dict):
    """Find the trainer's queue on its original node after the training process exits."""
    settings = Settings(**settings_dict)
    try:
        return retry_pending_checkpoints(settings)
    except Exception as exc:
        warn_failure(settings, "Could not retry pending checkpoints; local files retained", exc)
        return False


def restore(settings, step="latest", store=None, *, manifest=None, validate=False):
    """Download a committed checkpoint onto this node before starting or resuming Ray."""
    store = store or BlobStore(settings)
    latest = store.get_json("checkpoints/latest.json") if step == "latest" else None
    number = int(latest["step"] if latest else step)
    if number < 0:
        raise ValueError("Checkpoint step must be nonnegative")
    relative = f"checkpoints/global_step_{number}"
    if manifest is None:
        manifest = store.get_json(f"{relative}/COMMITTED.json")
    if manifest.get("version") != 1 or manifest["step"] != number:
        raise ValueError("Invalid checkpoint commit manifest")
    if latest and manifest["generation"] != latest["generation"]:
        raise ValueError("Latest checkpoint changed during restore; retry")
    safe_component(manifest["generation"])
    expected = validate_parts(manifest["parts"])
    root = Path(settings.run_dir) / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"global_step_{number}"
    if target.exists():
        raise FileExistsError(f"Restore target already exists: {target}")
    with tempfile.TemporaryDirectory(prefix=".restore-", dir=root) as temporary:
        merged = Path(temporary) / "merged"
        merged.mkdir()
        for part in manifest["parts"]:
            node = safe_component(part["node_id"])
            prefix = f"{relative}/{manifest['generation']}/nodes/{node}"
            if part["prefix"] != prefix:
                raise ValueError("Checkpoint part points outside its committed generation")
            downloaded = Path(temporary) / node
            downloaded.mkdir()
            store.download_directory(prefix, downloaded)
            actual = inventory(downloaded)
            if actual != part["files"]:
                raise ValueError(f"Checkpoint integrity check failed for node {node}")
            for name in actual:
                destination = merged / name
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(downloaded / name), destination)
            shutil.rmtree(downloaded)
        if inventory(merged) != expected:
            raise ValueError("Restored checkpoint is incomplete")
        if validate:
            from .queue_checkpoint import validate_queue

            validate_queue(merged, number, manifest.get('queue_units'))
        atomic_json(merged / UPLOADED, {"step": number, "generation": manifest["generation"]})
        merged.rename(target)
    tracker = root / "latest_checkpointed_iteration.txt"
    temporary = tracker.with_suffix(f".tmp.{os.getpid()}")
    temporary.write_text(str(number))
    temporary.replace(tracker)
    return target


def main():
    parser = argparse.ArgumentParser(description="Restore a committed Azure checkpoint on this node")
    parser.add_argument("--profile")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--step", default="latest")
    parser.add_argument(
        "--retry-uploads", action="store_true", help="Retry pending uploads on the existing Ray cluster"
    )
    parser.add_argument("--ray-address", default="auto")
    args = parser.parse_args()
    settings = settings_for_run(load_profile(args.profile), args.experiment)
    if args.retry_uploads:
        import ray

        from .artifacts import on_cluster

        ray.init(address=args.ray_address)
        try:
            complete = all(on_cluster(retry_pending_on_node, settings))
        finally:
            ray.shutdown()
        raise SystemExit(0 if complete else 1)
    print(restore(settings, args.step))


if __name__ == "__main__":
    main()
