"""One coordinator per node of a job. Only node-0 runs the trainer."""

import os
import re
import socket
import subprocess
import sys
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from torch.distributed import TCPStore

from integrations.azure.settings import load_profile, settings_for_run
from integrations.azure.storage import BlobNotFound, BlobStore

ALGORITHMS = {"npo", "grpo", "grpo-no-recompute", "gspo", "sc", "tis-sc", "bpo-paper"}
TASKS = {"countdown-async", "dapo-aime-async", "agentic-async"}
# Everything that defines WHAT is trained. A resumed job must keep all of it; run length,
# checkpoint and validation frequency may change. The source revision is recorded but may differ.
IDENTITY_ENV = (
    "ALGO", "TASK", "NPO_BETA", "NPO_ALPHA", "EMA_UPDATE_EVERY_UPDATES", "TIS_THRESHOLD",
    "PROMPTS_PER_UPDATE", "WEIGHT_SYNC_EVERY_UPDATES", "ASYNC_WARMUP_CYCLES", "MAX_STALENESS_CYCLES",
    "ASYNC_PARTIAL_CHUNK_TOKENS", "SAMPLER_WEIGHT_QUANT", "SAMPLER_WEIGHT_QUANT_GROUP_SIZE",
    "OPTIMIZER", "ACTOR_LR", "ENABLE_THINKING", "MAX_PROMPT_LENGTH", "MAX_RESPONSE_LENGTH",
    "MODEL_BLOB_DIR", "DATA_BLOB_DIR", "EXTRA_OVERRIDES",
    "COUNTDOWN_DATASET_SIZE", "COUNTDOWN_EVAL_SIZE", "COUNTDOWN_NUM_OPERANDS", "COUNTDOWN_MAX_NUMBER",
    "COUNTDOWN_MAX_TARGET",
    "AGENTIC_ENVS", "AGENTIC_TRAIN_SIZE", "AGENTIC_EVAL_PER_ENV", "AGENTIC_EVAL_ALFWORLD", "AGENTIC_EVAL_SOKOBAN",
    "AGENTIC_EVAL_WEBSHOP", "AGENTIC_ALFWORLD_MAX_STEPS", "AGENTIC_SOKOBAN_MAX_STEPS", "AGENTIC_WEBSHOP_MAX_STEPS",
    "AGENTIC_MAX_TOKENS_PER_TURN", "AGENTIC_SOKOBAN_DIM", "AGENTIC_SOKOBAN_BOXES", "AGENTIC_WEBSHOP_SUBSET", "VAL_N",
    "ONLINE_NLL_DOCS", "ONLINE_NLL_MAX_TOKENS", "VAL_BATCH_SIZE",
    "NNODES", "NGPUS_PER_NODE", "TRAINER_NNODES", "TRAINER_GPUS_PER_NODE", "ROLLOUT_NNODES", "ROLLOUT_GPUS_PER_NODE",
    "ACTOR_SP", "ROLLOUT_TP", "ACTOR_TOKEN_BUDGET", "ROLLOUT_MAX_NUM_SEQS", "ROLLOUT_MAX_NUM_BATCHED_TOKENS",
    "ROLLOUT_GPU_MEM_UTIL",
)
IDENTITY_KEY = "config/run-identity.json"


def run_identity():
    """Return the settings a resumed job has to share with the run it continues."""
    revision = Path(os.environ["BATCH_CODE"], "SOURCE_REVISION")
    identity = {name: os.environ.get(name, "") for name in IDENTITY_ENV}
    identity["source_revision"] = revision.read_text().strip() if revision.is_file() else ""
    return identity


def bind_identity(blob, resume, *, create_if_missing=False):
    """Record the identity of a new run, or refuse a resume that changes it."""
    current = run_identity()
    if not resume:
        blob.put_json(IDENTITY_KEY, current)
        return
    try:
        recorded = blob.get_json(IDENTITY_KEY)
    except BlobNotFound:
        if not create_if_missing:
            raise RuntimeError(f"{resume} has no {IDENTITY_KEY}; its settings cannot be verified") from None
        blob.put_json(IDENTITY_KEY, current)
        return
    except Exception as error:
        raise RuntimeError(f"{resume} has no readable {IDENTITY_KEY}; its settings cannot be verified") from error
    changed = sorted(name for name in IDENTITY_ENV if recorded.get(name, "") != current[name])
    if changed:
        details = ", ".join(f"{name}: {recorded.get(name)!r} -> {current[name]!r}" for name in changed)
        raise ValueError(f"Resume would change the experiment ({details}); start a new run instead")
    if recorded.get("source_revision") != current["source_revision"]:
        print(f"RESUME_SOURCE_CHANGED {recorded.get('source_revision')} -> {current['source_revision']}", flush=True)


def check_cluster(address, nodes, gpus):
    import ray

    ray.init(address=address, logging_level="ERROR")
    try:
        until = time.monotonic() + 180
        while time.monotonic() < until:
            live = [n for n in ray.nodes() if n["Alive"]]
            if len(live) == nodes and all(n["Resources"].get("GPU") == gpus for n in live):
                print(f"CLUSTER_READY nodes={nodes} gpus={nodes * gpus}", flush=True)
                return
            time.sleep(2)
        raise RuntimeError(f"Expected {nodes} live Ray nodes with {gpus} GPUs each")
    finally:
        ray.shutdown()


def train(address, nodes, gpus, blob, target):
    check_cluster(address, nodes, gpus)
    rc = subprocess.run(["bash", "integrations/azure/recipes/train.sh", os.environ["ALGO"]]).returncode
    if rc:
        return rc if rc > 0 else 128 - rc
    save_freq = int(os.environ.get("SAVE_FREQ", "0"))
    if save_freq < 1:
        print(f"TRAINING_COMPLETE step={target} checkpoint_saving=disabled", flush=True)
        return 0
    # The launcher can finish with an upload warning. A successful job
    # must leave a durable checkpoint at the requested final step.
    from integrations.azure.async_resume import candidate

    manifest = candidate(blob, target)
    print(f"CHECKPOINT_COMMITTED step={target} generation={manifest['generation']}", flush=True)
    return 0


def resume_modes(resume):
    """(automatic resume of a retried job, resume of a named run at a given step)."""
    manual = bool(resume)
    if manual:
        # Workers must consume the same per-rank state that the coordinator validates.
        os.environ["AML_AUTO_RESUME"] = "1"
    return os.environ.get("AML_AUTO_RESUME") == "1" and not resume, manual


def preflight(store, rank, nodes, probe):
    """Publish each node's Blob setup outcome before anyone enters restore or Ray startup."""
    try:
        blob = probe()
    except BaseException:
        store.set(f"preflight/{rank}", "failed")
        raise
    store.set(f"preflight/{rank}", "ok")
    for i in range(nodes):
        if store.get(f"preflight/{i}") != b"ok":
            raise RuntimeError(f"node-{i} failed Blob preflight")
    return blob


def main():
    nodes = int(os.environ["NNODES"])
    gpus = int(os.environ["NGPUS_PER_NODE"])
    target = int(os.environ["TOTAL_STEPS"])
    host = socket.gethostname().split(".")[0]
    match = re.fullmatch(r"node-(\d+)", host)
    if not match or int(match[1]) >= nodes:
        raise ValueError(f"Expected AMLT host node-0..node-{nodes - 1}, got {host}")
    rank = int(match[1])
    algo = os.environ["ALGO"]
    if algo not in ALGORITHMS:
        raise ValueError(f"ALGO must be one of {sorted(ALGORITHMS)}, got {algo!r}")
    task = os.environ.get("TASK")
    if task not in TASKS:
        raise ValueError(f"TASK must be one of {sorted(TASKS)}, got {task!r}")
    head = socket.gethostbyname("node-0")
    address = f"{head}:6379"
    resume = os.environ.get("RESUME_RUN", "")
    step = os.environ.get("RESUME_STEP", "")
    if bool(resume) != bool(step) or (step and not (0 < int(step) < target)):
        raise ValueError("Set RESUME_RUN and a positive RESUME_STEP below TOTAL_STEPS together")
    # A cheap early check on the name; bind_identity compares the actual settings below.
    if resume and not resume.startswith(f"{algo}-{task}-"):
        raise ValueError(f"RESUME_RUN {resume!r} was not trained with ALGO={algo} TASK={task}")
    save_freq = int(os.environ["SAVE_FREQ"])
    if target < 1:
        raise ValueError("TOTAL_STEPS must be positive")
    # Rendezvous on an allocation-local port. Workers remain alive throughout
    # generation/training/final uploads, independent of the duration of a run.
    store = TCPStore(head, 29501, nodes, rank == 0, timedelta(hours=1))
    auto, manual = resume_modes(resume)
    if auto:
        from integrations.azure.async_resume import run_name

        if save_freq <= 0 or int(os.environ.get("SAVE_EVERY_UPDATES", 0)) != save_freq * int(os.environ["WEIGHT_SYNC_EVERY_UPDATES"]):
            raise ValueError("Set matching cycle and optimizer-update checkpoint intervals")
        stable = run_name(algo, task)
    if rank == 0:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
        store.set("experiment", stable if auto else resume or f"{algo}-{task}-{stamp}-{uuid.uuid4().hex[:8]}")
        if auto or manual:
            store.set("attempt", uuid.uuid4().hex)
    experiment = store.get("experiment").decode()
    os.environ.update(EXPERIMENT_NAME=experiment, RAY_ADDRESS=address)
    profile = os.environ["AZURE_PROFILE"]

    def probe():
        settings = load_profile(profile)
        if auto or manual:
            # A retry may reuse a machine with incomplete local shards.
            local_root = os.environ.get("VERL_AZURE_LOCAL_ROOT", settings["local_root"])
            os.environ["VERL_AZURE_LOCAL_ROOT"] = str(Path(local_root) / store.get("attempt").decode())
        blob = BlobStore(settings_for_run(settings, experiment))
        print(f"BATCH_RUN node={rank} experiment={experiment} blob={blob.url('', '')}", flush=True)
        key = f"config/preflight/{socket.gethostname()}.json"
        value = {"host": host, "nonce": uuid.uuid4().hex}
        blob.put_json(key, value)
        if blob.get_json(key) != value:
            raise RuntimeError("Blob write/read probe mismatch")
        return blob

    ray_started = False
    try:
        try:
            blob = preflight(store, rank, nodes, probe)
            if auto or manual:
                from integrations.azure.async_resume import restore_all_nodes

                step = str(restore_all_nodes(
                    blob, store, rank, nodes, target,
                    lambda has_checkpoint: bind_identity(blob, experiment, create_if_missing=not has_checkpoint),
                    save_freq=save_freq, exact_step=int(step) if manual else None,
                ))
                if step != "0":
                    resume = experiment
                    os.environ.update(RESUME_RUN=resume, RESUME_STEP=step)
                mode = "AUTO_RESUME" if auto else "MANUAL_RESUME"
                print(f"{mode} run={experiment} committed_step={step} target={target}", flush=True)
            elif rank == 0:
                bind_identity(blob, resume)
            ray_args = ["ray", "start", f"--num-gpus={gpus}", "--disable-usage-stats"]
            if rank == 0:
                subprocess.run(ray_args + ["--head", f"--node-ip-address={head}", "--port=6379"], check=True)
                store.set("head_started", "ok")
            else:
                if store.get("head_started") != b"ok":
                    raise RuntimeError("Head setup failed")
                subprocess.run(ray_args + [f"--address={address}"], check=True)
            ray_started = True
        except BaseException:
            store.set(f"node/{rank}", "failed")
            if rank == 0:
                store.set("head_started", "failed")
            raise
        store.set(f"node/{rank}", "ok")
        if rank == 0:
            try:
                for i in range(nodes):
                    if store.get(f"node/{i}") != b"ok":
                        raise RuntimeError(f"node-{i} failed during setup")
                rc = train(address, nodes, gpus, blob, target)
            except BaseException:
                store.set("result", "1")
                raise
            store.set("result", str(rc))
            # Keep the store alive until all workers have read the trainer exit code.
            if nodes > 1:
                store.wait([f"ack/{i}" for i in range(1, nodes)], timedelta(minutes=2))
        else:
            worker_timeout = int(os.environ.get("CLUSTER_WORKER_TIMEOUT_S", "0") or 0)
            deadline = time.monotonic() + worker_timeout if worker_timeout > 0 else None
            while not store.check(["result"]):
                if deadline is not None and time.monotonic() > deadline:
                    raise TimeoutError(f"Worker node-{rank} timed out waiting for head result after {worker_timeout}s")
                time.sleep(2)
            rc = int(store.get("result"))
            store.set(f"ack/{rank}", "ok")
        return rc
    finally:
        if ray_started:
            subprocess.run(["ray", "stop"], check=False)


if __name__ == "__main__":
    sys.exit(main())
