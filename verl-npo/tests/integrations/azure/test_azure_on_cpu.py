"""Exercise Azure durability and snapshots using a local Blob transport."""

import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from integrations.azure import artifacts, checkpoint, launch, storage
from integrations.azure.launch import make_overlay, validate_training_config
from integrations.azure.settings import Settings, load_profile, settings_for_run


@pytest.fixture
def settings(tmp_path):
    return Settings(
        account="testaccount",
        container="data",
        blob_path="experiments/test",
        run_dir=str(tmp_path / "run"),
        auth="sas",
        transfer_attempts=1,
    )


class LocalStore:
    """Model Blob object writes and directory transfers without network access."""

    def __init__(self, root):
        self.root = root
        self.writes = []

    def authorization(self):
        return "sig=unit-test"

    def put_json(self, relative, value):
        self.writes.append(relative)
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def get_json(self, relative):
        return json.loads((self.root / relative).read_text())

    def upload_directory(self, source, relative):
        shutil.copytree(source, self.root / relative, dirs_exist_ok=True)

    def download_directory(self, relative, destination):
        shutil.copytree(self.root / relative, destination, dirs_exist_ok=True)


def seed_checkpoint(settings, store, tmp_path, step=10):
    parts = []
    for rank in range(2):
        source = tmp_path / f"source-{rank}"
        (source / "actor").mkdir(parents=True)
        (source / "actor" / f"model_world_size_2_rank_{rank}.pt").write_bytes(f"weights-{rank}".encode())
        (source / "actor" / "config.json").write_text('{"model":"test"}')
        if rank == 0:
            (source / "data.pt").write_bytes(b"dataloader-state")
        prefix = f"checkpoints/global_step_{step}/attempt1/nodes/node{rank}"
        store.upload_directory(source, prefix)
        parts.append({"node_id": f"node{rank}", "prefix": prefix, "files": checkpoint.inventory(source)})
    manifest = {"version": 1, "step": step, "generation": "attempt1", "parts": parts}
    store.put_json(f"checkpoints/global_step_{step}/COMMITTED.json", manifest)
    store.put_json("checkpoints/latest.json", {"version": 1, "step": step, "generation": "attempt1"})
    return manifest


def test_restore_merges_all_nodes_and_writes_tracker_last(settings, tmp_path):
    store = LocalStore(tmp_path / "blob")
    seed_checkpoint(settings, store, tmp_path)
    path = checkpoint.restore(settings, store=store)
    assert (path / "actor/model_world_size_2_rank_0.pt").read_bytes() == b"weights-0"
    assert (path / "actor/model_world_size_2_rank_1.pt").read_bytes() == b"weights-1"
    assert (path / "data.pt").read_bytes() == b"dataloader-state"
    assert (path.parent / "latest_checkpointed_iteration.txt").read_text() == "10"
    assert (path / checkpoint.UPLOADED).is_file()


@pytest.mark.parametrize("corruption", ["missing", "changed", "extra"])
def test_restore_never_publishes_partial_checkpoint(settings, tmp_path, corruption):
    store = LocalStore(tmp_path / "blob")
    manifest = seed_checkpoint(settings, store, tmp_path)
    source = store.root / manifest["parts"][1]["prefix"]
    file = source / "actor/model_world_size_2_rank_1.pt"
    if corruption == "missing":
        file.unlink()
    elif corruption == "changed":
        file.write_bytes(b"corrupt")
    else:
        (source / "unexpected.pt").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="integrity"):
        checkpoint.restore(settings, store=store)
    assert not (Path(settings.run_dir) / "checkpoints/global_step_10").exists()
    assert not (Path(settings.run_dir) / "checkpoints/latest_checkpointed_iteration.txt").exists()


def test_incomplete_upload_is_not_restorable(settings, tmp_path):
    store = LocalStore(tmp_path / "blob")
    manifest = seed_checkpoint(settings, store, tmp_path)
    (store.root / "checkpoints/global_step_10/COMMITTED.json").unlink()
    assert (store.root / manifest["parts"][0]["prefix"]).exists()
    with pytest.raises(FileNotFoundError):
        checkpoint.restore(settings, 10, store=store)


def test_restore_detects_cross_node_collision_and_traversal(settings, tmp_path):
    store = LocalStore(tmp_path / "blob")
    manifest = seed_checkpoint(settings, store, tmp_path)
    manifest["parts"][1]["files"]["actor/config.json"]["sha256"] = "different"
    with pytest.raises(ValueError, match="conflicting"):
        checkpoint.validate_parts(manifest["parts"])
    manifest["parts"][0]["files"]["../../outside"] = {"size": 1, "sha256": "x"}
    with pytest.raises(ValueError, match="Invalid"):
        checkpoint.validate_parts(manifest["parts"])


def callback_config(settings):
    return OmegaConf.create(
        {
            "azure": settings.as_dict(),
            "trainer": {
                "use_v1": True,
                "default_local_dir": str(Path(settings.run_dir) / "checkpoints"),
                "default_hdfs_dir": None,
                "max_actor_ckpt_to_keep": None,
                "max_critic_ckpt_to_keep": None,
            },
            "actor_rollout_ref": {"actor": {"checkpoint": {"async_save": False}}},
            "critic": {"checkpoint": {"async_save": False}},
        }
    )


@pytest.mark.parametrize("fail_upload", [True, False])
def test_commit_and_cleanup_only_follow_all_node_uploads(settings, tmp_path, monkeypatch, fail_upload):
    store = LocalStore(tmp_path / "blob")
    callback = checkpoint.AzureCheckpointCallback(callback_config(settings))
    monkeypatch.setattr(checkpoint, "BlobStore", lambda *a, **k: store)
    monkeypatch.setattr(callback, "_nodes", lambda trainer: {"node0": None, "node1": object()})
    events = []

    def execute(nodes, function, args):
        if function is checkpoint.upload_node:
            assert len(nodes) == 2
            events.append("upload")
            if fail_upload:
                raise storage.TransferError("worker upload failed")
            return [
                {"node_id": "node0", "prefix": "part0", "files": {"data.pt": {"size": 1, "sha256": "a"}}},
                {"node_id": "node1", "prefix": "part1", "files": {"actor/rank1": {"size": 2, "sha256": "b"}}},
            ]
        assert store.writes == ["checkpoints/global_step_10/COMMITTED.json", "checkpoints/latest.json"]
        events.append("cleanup")
        return []

    monkeypatch.setattr(callback, "_on_nodes", execute)
    path = Path(settings.run_dir) / "checkpoints/global_step_10"
    path.mkdir(parents=True)
    (path / "data.pt").write_bytes(b"complete-local-checkpoint")
    callback.on_save(None, 10, str(path))
    pending = Path(settings.run_dir) / ".azure/pending-checkpoints/global_step_10.json"
    if fail_upload:
        assert not store.writes
        assert events == ["upload"]
        assert pending.exists()
        assert (path / "data.pt").read_bytes() == b"complete-local-checkpoint"
    else:
        assert events == ["upload", "cleanup"]
        assert not pending.exists()


def test_failed_checkpoint_is_retried_before_next_save(settings, tmp_path, monkeypatch):
    settings = replace(settings, keep_local_checkpoints=1)
    store = LocalStore(tmp_path / "blob")
    callback = checkpoint.AzureCheckpointCallback(callback_config(settings))
    monkeypatch.setattr(checkpoint, "BlobStore", lambda *a, **k: store)
    monkeypatch.setattr(callback, "_nodes", lambda trainer: {"node0": None})
    fail = True

    def dispatch(nodes, function, args):
        if function is checkpoint.upload_node and fail:
            raise storage.TransferError("temporary network outage")
        return [function(*args(node)) for node in nodes]

    monkeypatch.setattr(callback, "_on_nodes", dispatch)
    root = Path(settings.run_dir) / "checkpoints"
    first = root / "global_step_10"
    first.mkdir(parents=True)
    (first / "data.pt").write_bytes(b"step-10")
    callback.on_save(None, 10, str(first))
    assert first.exists() and not store.writes
    fail = False
    second = root / "global_step_20"
    second.mkdir()
    (second / "data.pt").write_bytes(b"step-20")
    callback.on_save(None, 20, str(second))
    assert store.writes == [
        "checkpoints/global_step_10/COMMITTED.json",
        "checkpoints/latest.json",
        "checkpoints/global_step_20/COMMITTED.json",
        "checkpoints/latest.json",
    ]
    assert store.get_json("checkpoints/latest.json")["step"] == 20
    assert not first.exists() and second.exists()
    assert not list((Path(settings.run_dir) / ".azure/pending-checkpoints").glob("*.json"))


def enqueue_checkpoint(settings, step, nodes, *, create_files=True):
    root = Path(settings.run_dir)
    path = root / "checkpoints" / f"global_step_{step}"
    if create_files:
        path.mkdir(parents=True)
        (path / "data.pt").write_bytes(f"step-{step}".encode())
    storage.atomic_json(
        root / ".azure/pending-checkpoints" / f"global_step_{step}.json", {"step": step, "nodes": nodes}
    )
    return path


@pytest.mark.parametrize("failure", ["old-node", "missing-files"])
def test_permanent_failure_is_quarantined_and_new_run_keeps_uploading(settings, tmp_path, monkeypatch, failure):
    store = LocalStore(tmp_path / "blob")
    monkeypatch.setattr(checkpoint, "BlobStore", lambda *a, **k: store)
    nodes = ["old-node"] if failure == "old-node" else ["new-node"]
    old_path = enqueue_checkpoint(settings, 10, nodes, create_files=failure == "old-node")
    enqueue_checkpoint(settings, 20, ["new-node"])
    attempts = []

    def dispatch(nodes, function, args):
        attempts.append((tuple(nodes), function))
        if nodes == ["old-node"]:
            raise checkpoint.CheckpointNodesUnavailable("Original Ray node disappeared")
        return [function(*args(node)) for node in nodes]

    # False still reports an unresolved archived checkpoint; it must not prevent progress.
    assert not checkpoint.retry_pending_checkpoints(settings, dispatch=dispatch)
    queue = Path(settings.run_dir) / ".azure/pending-checkpoints"
    assert not list(queue.glob("*.json"))
    failed = list((queue.parent / "failed-checkpoints").glob("*.json"))
    assert len(failed) == 1
    record = json.loads(failed[0].read_text())
    assert record["record"] == {"step": 10, "nodes": nodes}
    assert record["phase"] == "upload" and record["failed_at"]
    assert not (store.root / "checkpoints/global_step_10/COMMITTED.json").exists()
    latest = store.get_json("checkpoints/latest.json")
    assert latest["step"] == 20
    if failure == "old-node":
        assert (old_path / "data.pt").read_bytes() == b"step-10"
        assert not (old_path / checkpoint.UPLOADED).exists()

    # Repeated final retries never replay the archived step or roll latest backwards.
    previous_attempts = attempts.copy()
    assert not checkpoint.retry_pending_checkpoints(settings, dispatch=dispatch)
    assert attempts == previous_attempts
    assert store.get_json("checkpoints/latest.json") == latest

    callback = checkpoint.AzureCheckpointCallback(callback_config(settings))
    monkeypatch.setattr(callback, "_nodes", lambda trainer: {"new-node": None})
    monkeypatch.setattr(callback, "_on_nodes", dispatch)
    path = Path(settings.run_dir) / "checkpoints/global_step_30"
    path.mkdir()
    (path / "data.pt").write_bytes(b"step-30")
    callback.on_save(None, 30, path)
    assert store.get_json("checkpoints/latest.json")["step"] == 30
    assert failed[0].exists()


def test_transient_outage_stops_pass_without_quarantining(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "BlobStore", lambda *a, **k: LocalStore(tmp_path / "blob"))
    enqueue_checkpoint(settings, 10, ["node0"])
    enqueue_checkpoint(settings, 20, ["node0"])
    attempts = []

    def dispatch(nodes, function, args):
        attempts.append(args(nodes[0])[1])
        raise storage.TransferError("HTTP 503")

    assert not checkpoint.retry_pending_checkpoints(settings, dispatch=dispatch)
    assert len(attempts) == 1 and attempts[0].endswith("global_step_10")
    root = Path(settings.run_dir) / ".azure"
    assert len(list((root / "pending-checkpoints").glob("*.json"))) == 2
    assert not (root / "failed-checkpoints").exists()


def test_quarantine_write_failure_preserves_pending_record(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoint, "BlobStore", lambda *a, **k: LocalStore(tmp_path / "blob"))
    enqueue_checkpoint(settings, 10, ["node0"], create_files=False)
    enqueue_checkpoint(settings, 20, ["node0"])

    def fail_archive(*args):
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint, "atomic_json", fail_archive)
    dispatch = lambda nodes, function, args: [function(*args(node)) for node in nodes]
    assert not checkpoint.retry_pending_checkpoints(settings, dispatch=dispatch)
    assert len(list((Path(settings.run_dir) / ".azure/pending-checkpoints").glob("*.json"))) == 2


def test_quarantine_keeps_sanitized_diagnostic_and_original_record(settings, monkeypatch):
    enqueue_checkpoint(settings, 10, ["old-node"])
    record_path = Path(settings.run_dir) / ".azure/pending-checkpoints/global_step_10.json"
    monkeypatch.setenv("ADDFBLOB_API_KEY", "private-api-key")
    checkpoint.quarantine_checkpoint(
        settings,
        record_path,
        checkpoint.CheckpointFilesMissing("missing source; sig=private-sas&sv=1 private-api-key"),
        "upload",
    )
    archive = next((record_path.parent.parent / "failed-checkpoints").glob("*.json"))
    text = archive.read_text()
    assert "private-api-key" not in text and "private-sas" not in text
    assert "missing source" in text and json.loads(text)["record"]["step"] == 10
    # Historical failures stay visible to the manual retry command even if no active queue exists.
    shutil.rmtree(record_path.parent)
    assert not checkpoint.retry_pending_checkpoints(settings)


def test_node_loss_during_cleanup_does_not_block_later_checkpoint(settings, tmp_path, monkeypatch):
    store = LocalStore(tmp_path / "blob")
    monkeypatch.setattr(checkpoint, "BlobStore", lambda *a, **k: store)
    enqueue_checkpoint(settings, 10, ["old-node"])
    enqueue_checkpoint(settings, 20, ["new-node"])

    def dispatch(nodes, function, args):
        if nodes == ["old-node"] and function is checkpoint.mark_and_prune:
            raise checkpoint.CheckpointNodesUnavailable("node exited after commit")
        return [function(*args(node)) for node in nodes]

    assert not checkpoint.retry_pending_checkpoints(settings, dispatch=dispatch)
    failed = next((Path(settings.run_dir) / ".azure/failed-checkpoints").glob("*.json"))
    assert json.loads(failed.read_text())["phase"] == "cleanup"
    assert store.get_json("checkpoints/global_step_10/COMMITTED.json")["step"] == 10
    assert store.get_json("checkpoints/latest.json")["step"] == 20


@pytest.mark.parametrize("failure_stage", ["commit", "latest", "cleanup"])
def test_pending_record_survives_publish_or_cleanup_failure(settings, tmp_path, monkeypatch, failure_stage):
    store = LocalStore(tmp_path / "blob")
    callback = checkpoint.AzureCheckpointCallback(callback_config(settings))
    monkeypatch.setattr(checkpoint, "BlobStore", lambda *a, **k: store)
    monkeypatch.setattr(callback, "_nodes", lambda trainer: {"node0": None})
    fail = True
    original_put = store.put_json

    def put(relative, value):
        if fail and (
            (failure_stage == "commit" and "COMMITTED" in relative)
            or (failure_stage == "latest" and "latest" in relative)
        ):
            raise storage.TransferError("temporary manifest failure")
        original_put(relative, value)

    def dispatch(nodes, function, args):
        if fail and failure_stage == "cleanup" and function is checkpoint.mark_and_prune:
            raise OSError("temporary cleanup failure")
        return [function(*args(node)) for node in nodes]

    monkeypatch.setattr(store, "put_json", put)
    monkeypatch.setattr(callback, "_on_nodes", dispatch)
    path = Path(settings.run_dir) / "checkpoints/global_step_10"
    path.mkdir(parents=True)
    (path / "data.pt").write_bytes(b"saved")
    callback.on_save(None, 10, str(path))
    pending = Path(settings.run_dir) / ".azure/pending-checkpoints/global_step_10.json"
    assert pending.exists() and path.exists()
    fail = False
    # Retry uses the on-disk queue, without the original callback/actors.
    assert checkpoint.retry_pending_checkpoints(settings, dispatch=dispatch)
    assert not pending.exists()
    assert (path / checkpoint.UPLOADED).exists()


def test_async_save_rejected_before_publication(settings):
    config = callback_config(settings)
    callback = checkpoint.AzureCheckpointCallback(config)
    with pytest.raises(ValueError, match="in flight"):
        callback.on_save(None, 10, "irrelevant", async_save=True)
    config.actor_rollout_ref.actor.checkpoint.async_save = True
    with pytest.raises(ValueError, match="async_save=false"):
        checkpoint.AzureCheckpointCallback(config)


def test_prune_preserves_incomplete_checkpoints(settings):
    root = Path(settings.run_dir) / "checkpoints"
    for step in (1, 2, 3, 4):
        path = root / f"global_step_{step}"
        path.mkdir(parents=True)
        if step != 2:
            (path / checkpoint.UPLOADED).write_text("{}")
    checkpoint.mark_and_prune(settings.as_dict(), str(root / "global_step_4"), {"step": 4, "generation": "g"})
    assert not (root / "global_step_1").exists()
    assert all((root / f"global_step_{n}").exists() for n in (2, 3, 4))


def test_live_artifacts_are_snapshotted_and_partial_jsonl_is_trimmed(settings, monkeypatch):
    artifacts.prepare_node(settings.as_dict())
    root = Path(settings.run_dir)
    log = root / "logs/train.log"
    trajectory = root / "trajectories/10.jsonl"
    log.write_text("before\n")
    trajectory.write_text('{"id":1}\n{"id":')
    (root / "checkpoints/secret-shard.pt").write_bytes(b"not-an-artifact")

    def sync(snapshot, relative):
        log.write_text("after\n")
        assert (snapshot / "logs/train.log").read_text() == "before\n"
        assert (snapshot / "trajectories/10.jsonl").read_text() == '{"id":1}\n'
        assert not (snapshot / "checkpoints").exists()
        assert relative == "artifacts/nodes/node0"

    monkeypatch.setattr(artifacts, "BlobStore", lambda *a, **k: SimpleNamespace(sync_directory=sync))
    assert artifacts.sync_node(settings.as_dict(), "node0", "sig=test")["files"] == 2
    assert not list((root / ".azure").glob("snapshot-*"))


def test_transfer_failure_does_not_expose_sas(settings, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_SAS_TOKEN", "sv=1&sig=private-secret")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(
            returncode=1,
            stdout='{"JobID":"job-123","ErrorCode":"ServerBusy"}',
            stderr="HTTP 503 for https://test/blob?sv=1&sig=private-secret",
        )

    monkeypatch.setattr(storage.subprocess, "run", run)
    with pytest.raises(storage.TransferError) as error:
        storage.BlobStore(settings).upload_directory("/local", "checkpoint")
    assert "private-secret" not in str(error.value)
    assert "HTTP 503" in str(error.value)
    diagnostic_path = Path(settings.run_dir) / "logs/azure-transfers.jsonl"
    record = json.loads(diagnostic_path.read_text())
    assert "job-123" in record["stdout"] and "ServerBusy" in record["stdout"]
    assert "exit 1" in record["message"]
    assert "private-secret" not in diagnostic_path.read_text()
    assert "--put-md5" in calls[0]
    assert "--as-subdir=false" in calls[0]
    assert "--check-length=true" in calls[0]


def test_timed_out_output_is_retained_and_retry_can_succeed(settings, monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_SAS_TOKEN", "sig=private%2Bsignature")
    monkeypatch.setattr(storage.time, "sleep", lambda seconds: None)
    attempts = []

    def run(command, **kwargs):
        attempts.append(command)
        if len(attempts) == 1:
            raise storage.subprocess.TimeoutExpired(
                command, 1, output=b"JobID: job-timeout", stderr=b"network timeout; sig=private%2Bsignature"
            )
        return SimpleNamespace(returncode=0, stdout="done", stderr="")

    monkeypatch.setattr(storage.subprocess, "run", run)
    storage.BlobStore(replace(settings, transfer_attempts=2)).upload_directory("/local", "checkpoint")
    assert len(attempts) == 2
    contents = (Path(settings.run_dir) / "logs/azure-transfers.jsonl").read_text()
    assert "job-timeout" in contents and "network timeout" in contents and "attempt 1/2" in contents
    assert "private" not in contents


def test_addfblob_failure_keeps_diagnostics_without_key(settings, monkeypatch):
    monkeypatch.setenv("ADDFBLOB_API_KEY", "private-api-key")
    monkeypatch.setattr(
        storage.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            returncode=1, stdout="request-id: request-123", stderr="HTTP 403; rejected private-api-key"
        ),
    )
    with pytest.raises(storage.TransferError, match="HTTP 403") as error:
        storage.BlobStore(replace(settings, auth="addfblob")).authorization()
    assert "private-api-key" not in str(error.value)
    contents = (Path(settings.run_dir) / "logs/azure-transfers.jsonl").read_text()
    assert "request-123" in contents and "private-api-key" not in contents


def test_diagnostic_write_failure_does_not_hide_transfer_error(settings, monkeypatch):
    original_open = Path.open

    def open_path(path, *args, **kwargs):
        if path.name == "azure-transfers.jsonl":
            raise OSError("disk full")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_path)
    message = storage.diagnostic(settings, "azcopy exit 1", stderr="HTTP 503")
    assert "azcopy exit 1" in message and "HTTP 503" in message and "could not write diagnostics" in message


def test_node_upload_failure_drains_other_inflight_uploads(monkeypatch):
    import ray

    nodes = ["ab" * 28, "cd" * 28]

    class Task:
        def options(self, scheduling_strategy):
            self.node = scheduling_strategy.node_id
            return self

        def remote(self, *args):
            return self.node

    monkeypatch.setattr(ray, "nodes", lambda: [{"NodeID": node, "Alive": True} for node in nodes])
    monkeypatch.setattr(ray, "remote", lambda **kwargs: lambda function: Task())
    completed = []

    def get(ref):
        completed.append(ref)
        if ref == nodes[0]:
            raise storage.TransferError("first upload failed")
        return "uploaded"

    monkeypatch.setattr(ray, "get", get)
    with pytest.raises(storage.TransferError):
        checkpoint.AzureCheckpointCallback._on_nodes(nodes, lambda: None, lambda node: ())
    assert completed == nodes


@pytest.mark.parametrize("missing_during_upload", [True, False])
def test_node_dispatch_classifies_permanent_failure_after_draining(monkeypatch, missing_during_upload):
    import ray

    nodes = ["ab" * 28, "cd" * 28]
    completed = []

    class Task:
        def options(self, scheduling_strategy):
            self.node = scheduling_strategy.node_id
            return self

        def remote(self, *args):
            return self.node

    monkeypatch.setattr(ray, "remote", lambda **kwargs: lambda function: Task())
    monkeypatch.setattr(
        ray,
        "nodes",
        lambda: [
            {"NodeID": node, "Alive": not (missing_during_upload and completed and node == nodes[0])} for node in nodes
        ],
    )

    def get(ref):
        completed.append(ref)
        if ref == nodes[0]:
            raise storage.TransferError("transient network failure")
        if not missing_during_upload:
            raise checkpoint.CheckpointFilesMissing("local shard is gone")
        return "uploaded"

    monkeypatch.setattr(ray, "get", get)
    error = checkpoint.CheckpointNodesUnavailable if missing_during_upload else checkpoint.CheckpointFilesMissing
    with pytest.raises(error):
        checkpoint.AzureCheckpointCallback._on_nodes(nodes, lambda: None, lambda node: ())
    assert completed == nodes


def test_old_node_id_is_terminal_before_dispatch(monkeypatch):
    import ray

    monkeypatch.setattr(ray, "nodes", lambda: [{"NodeID": "new-node", "Alive": True}])
    with pytest.raises(checkpoint.CheckpointNodesUnavailable, match="old-node"):
        checkpoint.AzureCheckpointCallback._on_nodes(["old-node"], lambda: None, lambda node: ())


def test_token_refresh_and_directory_download_hash_validation(settings, monkeypatch):
    monkeypatch.setenv("ADDFBLOB_API_KEY", "private-api-key")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "addfblob":
            return SimpleNamespace(returncode=0, stdout="message\n?sv=1&sig=private-token\n")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(storage.subprocess, "run", run)
    store = storage.BlobStore(replace(settings, auth="addfblob"))
    store.download_directory("checkpoints/part", "/destination")
    store.upload_directory("/local", "checkpoints/part")
    assert [cmd[0] for cmd in calls] == ["addfblob", "azcopy", "addfblob", "azcopy"]
    assert "--check-md5=FailIfDifferentOrMissing" in calls[1]


def test_wandb_identity_isolates_experiments_from_amlt_job_env(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_RUN_ID", "amlt-job-wide-id")
    monkeypatch.delenv("VERL_WANDB_RUN_ID", raising=False)
    profile = load_profile()
    profile["local_root"] = str(tmp_path)

    def environment(experiment):
        settings = settings_for_run(profile, experiment)
        return make_overlay(settings, profile, experiment, "ppo_trainer")["ray_kwargs"]["ray_init"]["runtime_env"][
            "env_vars"
        ]

    first, second = environment("benchmark-a"), environment("benchmark-b")
    assert first["WANDB_RUN_ID"] != second["WANDB_RUN_ID"]
    assert first["WANDB_RUN_ID"] != "amlt-job-wide-id"
    assert environment("benchmark-a")["WANDB_RUN_ID"] == first["WANDB_RUN_ID"]
    assert first["WANDB_NAME"] == "benchmark-a"
    assert first["WANDB_RESUME"] == "allow"
    monkeypatch.setenv("VERL_WANDB_RUN_ID", "legacy-production-run")
    assert environment("production")["WANDB_RUN_ID"] == "legacy-production-run"


@pytest.mark.parametrize("base", ["ppo_trainer", "ppo_megatron_trainer"])
def test_hydra_overlay_composes_with_native_configs(tmp_path, base):
    profile = load_profile()
    profile["local_root"] = str(tmp_path / "runs")
    settings = settings_for_run(profile, "unit-test")
    overlay = make_overlay(settings, profile, "unit-test", base)
    repo = Path(__file__).resolve().parents[3]
    overlay["hydra"] = {"searchpath": [f"file://{repo / 'verl/trainer/config'}"]}
    (tmp_path / "azure.yaml").write_text(yaml.safe_dump(overlay))
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        config = compose(config_name="azure", overrides=["trainer.v1.trainer_mode=colocate_async"])
    assert config.trainer.project_name == os.environ.get("WANDB_PROJECT", profile["wandb"]["project"])
    assert config.trainer.save_freq == profile["save_freq"]
    assert config.trainer.v1.trainer_mode == "colocate_async"
    assert checkpoint.AzureCheckpointCallback(config).settings == settings
    assert "WANDB_API_KEY" not in config.ray_kwargs.ray_init.runtime_env.env_vars


def test_node_discovery_includes_actor_critic_and_driver(settings, monkeypatch):
    import ray

    class Worker:
        def __init__(self, node):
            self.node = node
            self.__ray_call__ = SimpleNamespace(remote=lambda function: self.node)

    actor = [Worker("actor0"), Worker("actor0"), Worker("actor1")]
    critic = [Worker("critic0")]
    monkeypatch.setattr(ray, "get", lambda refs: refs)
    monkeypatch.setattr(ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "driver"))
    trainer = SimpleNamespace(
        actor_rollout_wg=SimpleNamespace(workers=actor), critic_wg=SimpleNamespace(workers=critic), use_critic=True
    )
    nodes = checkpoint.AzureCheckpointCallback._nodes(trainer)
    assert set(nodes) == {"actor0", "actor1", "critic0", "driver"}
    assert nodes["driver"] is None


@pytest.mark.parametrize(
    "override",
    [
        "trainer.use_v1=false",
        "trainer.checkpoint_callback_class=null",
        "actor_rollout_ref.actor.checkpoint.async_save=true",
        "trainer.rollout_data_dir=/elsewhere",
    ],
)
def test_launcher_rejects_bypassed_integration(tmp_path, override):
    profile = load_profile()
    profile["local_root"] = str(tmp_path)
    settings = settings_for_run(profile, "unit-test")
    overlay = make_overlay(settings, profile, "unit-test", "ppo_trainer")
    repo = Path(__file__).resolve().parents[3]
    overlay["hydra"] = {"searchpath": [f"file://{repo / 'verl/trainer/config'}"]}
    with pytest.raises(ValueError):
        validate_training_config(overlay, [override], settings)


@pytest.mark.parametrize(
    "training_status,upload_fails,expected", [(0, True, 0), (7, True, 7), (7, False, 7), (0, False, 0)]
)
@pytest.mark.parametrize("preflight_fails", [True, False])
def test_launcher_final_upload_and_training_exit_status(
    tmp_path, monkeypatch, training_status, upload_fails, expected, preflight_fails
):
    import ray

    profile = load_profile()
    profile["local_root"] = str(tmp_path / "runs")
    profile_path = tmp_path / "profile.yaml"
    profile_path.write_text(yaml.safe_dump(profile))
    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(launch.sys, "argv", ["launch", "--profile", str(profile_path), "--experiment", "unit-test"])
    monkeypatch.setattr(ray, "init", lambda **kwargs: SimpleNamespace(address_info={"address": "127.0.0.1:6379"}))
    monkeypatch.setattr(ray, "shutdown", lambda: None)
    authorizations = []

    def authorize():
        authorizations.append(True)
        if preflight_fails and len(authorizations) == 1:
            raise storage.TransferError("temporary token service outage")
        return "sig=test"

    monkeypatch.setattr(launch, "BlobStore", lambda *a, **k: SimpleNamespace(authorization=authorize))
    final_uploads = []

    def cluster_call(function, *args):
        if function is checkpoint.retry_pending_on_node:
            final_uploads.append("checkpoints")
            return [not upload_fails]
        if function is artifacts.sync_node:
            final_uploads.append("artifacts")
            if upload_fails:
                raise storage.TransferError("simulated upload failure")
        return []

    monkeypatch.setattr(launch, "on_cluster", cluster_call)

    class Process:
        def __init__(self, *args, **kwargs):
            self.stdout = ["training output\n"]
            self.pid = 123456789

        def wait(self, **kwargs):
            return training_status

        def poll(self):
            return training_status

    monkeypatch.setattr(launch.subprocess, "Popen", Process)
    assert launch.main() == expected
    assert final_uploads == ["checkpoints", "artifacts"]
    assert (tmp_path / "runs/unit-test/logs/train.log").read_text() == "training output\n"
