"""One coordinator per AMLT node. Only node-0 runs the RL driver."""

import json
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

ALGORITHMS = {
    "gmpo",
    "dapo",
    "dppo",
    "grpo-no-recompute",
    "grpo",
    "gspo",
    "sc",
    "tis-sc",
    "bpo-paper",
    "bpo-sampler",
    "bpo-trainer",
    "bpo-v2",
    "bpo-v2-alpha",
    "rb-bpo-v2",
    "rb-bpo-v2-alpha",
    "rb-bpo-v2-fisher",
    "rb-bpo-v2-rkl",
    "rb-bpo-v2-fkl",
    "rb-bpo-v2-js",
    "rb-bpo-v2-chi2",
    "he-bpo-v2",
    "soft-he-rb-bpo-v2",
    "ada-rb-bpo-v2",
    "pi0-fisher-rb-bpo-v2",
    "combo-rb-bpo-v2",
    "ema-bpo-v2",
    "ema",
    "bpo-v3",
    "hpo",
    "bpo-v3-holt",
    "npo",
    "bpo-v3-snr",
    "bpo-v3-spectral",
    "bpo-v3-spec",
    "bpo-v3-decoupled",
    "bpo-v3-ada",
    "probl2-bpo",
    "pmd-mean",
    "rebel",
    "tb-vargrad",
    "tba",
    "tba-prime",
    "tba-no-is",
    "klpo",
    "dro-ref",
    "kl-cov",
    "sapo",
}
# Everything that defines WHAT is trained. A resume must keep all of it; run length,
# save and validation frequency may change. The source revision is recorded but may differ.
TASKS = {"dapo", "countdown", "countdown-async", "agentic-async", "dapo-aime-async"}
IDENTITY_ENV = (
    "ALGO",
    "TASK",
    "NPO_ANCHOR_MIX",
    "TIS_THRESHOLD",
    "SAMPLER_SYNC_EVERY",
    "SAMPLER_NOISE_SCALE",
    "SAMPLER_NOISE_SEED",
    "SAMPLER_WEIGHT_FP8",
    "SAMPLER_WEIGHT_QUANT",
    "SAMPLER_WEIGHT_QUANT_GROUP_SIZE",
    "ENABLE_THINKING",
    "MAX_PROMPT_LENGTH",
    "MAX_RESPONSE_LENGTH",
    "AGENTIC_ENVS",
    "AGENTIC_TRAIN_SIZE",
    "AGENTIC_EVAL_PER_ENV",
    "AGENTIC_ALFWORLD_MAX_STEPS",
    "AGENTIC_SOKOBAN_MAX_STEPS",
    "AGENTIC_WEBSHOP_MAX_STEPS",
    "AGENTIC_MAX_TOKENS_PER_TURN",
    "AGENTIC_SOKOBAN_DIM",
    "AGENTIC_SOKOBAN_BOXES",
    "AGENTIC_WEBSHOP_SUBSET",
    "COUNTDOWN_DATASET_SIZE",
    "COUNTDOWN_EVAL_SIZE",
    "COUNTDOWN_NUM_OPERANDS",
    "COUNTDOWN_MAX_NUMBER",
    "COUNTDOWN_MAX_TARGET",
    "ASYNC_PARTIAL_CHUNK_TOKENS",
    "ASYNC_PARTIAL_PAUSE_SECONDS",
    "UPDATES_PER_STEP",
    "TOTAL_POLICY_UPDATES",
    "PROMPTS_PER_UPDATE",
    "WEIGHT_SYNC_EVERY_UPDATES",
    "ASYNC_WARMUP_CYCLES",
    "MAX_STALENESS_CYCLES",
    "EMA_UPDATE_EVERY_UPDATES",
    "NPO_BETA",
    "EVAL_EVERY_UPDATES",
    "OPTIMIZER",
    "ACTOR_LR",
    "EXTRA_OVERRIDES",
    "MODEL_BLOB_DIR",
    "DATA_BLOB_DIR",
    "NNODES",
    "TRAINER_NNODES",
    "ROLLOUT_NNODES",
    "NGPUS_PER_NODE",
)
ASYNC_IDENTITY_ENV = (
    "NPO_ALPHA", "ONLINE_NLL_ENABLE", "ONLINE_NLL_DOCS", "ONLINE_NLL_MAX_TOKENS",
    "TRAINER_GPUS_PER_NODE", "ROLLOUT_GPUS_PER_NODE", "ACTOR_SP", "ACTOR_FSDP_SIZE", "ROLLOUT_TP",
    "ACTOR_TOKEN_BUDGET", "REF_TOKEN_BUDGET", "RUNTIME_PROFILE", "ROLLOUT_MAX_NUM_SEQS",
    "ROLLOUT_GPU_MEM_UTIL", "VAL_BATCH_SIZE", "WEIGHT_DECAY", "GRAD_CLIP",
)
IDENTITY_KEY = "config/run-identity.json"
EARLIER_NAMES = {"BPO_ALPHA": "NPO_ANCHOR_MIX", "BPO_EMA_DECAY": "NPO_BETA", "BPO_EMA_NESTEROV": "NPO_ALPHA",
                 "BPO_RESIDUAL_SCOPE": "NPO_SCOPE"}


def run_identity():
    """Return the settings a resumed job has to share with the run it continues."""
    revision = Path(os.environ["BATCH_CODE"], "SOURCE_REVISION")
    identity = {name: os.environ.get(name, "") for name in IDENTITY_ENV}
    if identity["TASK"].endswith("-async"):
        names = set(ASYNC_IDENTITY_ENV) | {k for k in os.environ if k.startswith("ONLINE_NLL_")}
        identity.update({name: os.environ.get(name, "") for name in names})
        identity["identity_version"] = 2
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
    for earlier, name in EARLIER_NAMES.items():
        if earlier in recorded and name not in recorded:
            recorded[name] = recorded.pop(earlier)
    names = set(IDENTITY_ENV)
    if current.get("identity_version") == 2:
        extra = (set(current) | set(recorded)) - names - {"identity_version", "source_revision"}
        if "identity_version" not in recorded:
            missing = sorted(extra - recorded.keys())
            print(f"RESUME_LEGACY_IDENTITY unrecorded={','.join(missing)}", flush=True)
            extra &= recorded.keys()
        names.update(extra)
    changed = sorted(name for name in names if recorded.get(name, "") != current.get(name, ""))
    if changed:
        details = ", ".join(f"{name}: {recorded.get(name)!r} -> {current.get(name)!r}" for name in changed)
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
    rc = subprocess.run(["bash", str(Path(os.environ["BATCH_CODE"]) / "train.sh")]).returncode
    if rc:
        return rc if rc > 0 else 128 - rc
    save_freq = int(os.environ.get("SAVE_FREQ", "0"))
    if save_freq < 1:
        print(f"TRAINING_COMPLETE step={target} checkpoint_saving=disabled", flush=True)
        return 0
    # The native launcher can finish with an upload warning. A successful batch
    # must leave a durable checkpoint at the requested final step.
    if os.environ.get("AML_AUTO_RESUME") == "1" and os.environ.get("TASK", "").endswith("-async"):
        from integrations.azure.async_resume import candidate

        manifest = candidate(blob, target)
        print(f"CHECKPOINT_COMMITTED step={target} generation={manifest['generation']}", flush=True)
        return 0
    latest = blob.get_json("checkpoints/latest.json")
    manifest = blob.get_json(f"checkpoints/global_step_{target}/COMMITTED.json")
    if not (
        latest["step"] == manifest["step"] == target
        and latest["generation"] == manifest["generation"]
        and manifest["parts"]
    ):
        raise RuntimeError(f"Final step {target} checkpoint was not committed")
    print(f"CHECKPOINT_COMMITTED step={target} generation={latest['generation']}", flush=True)
    if os.environ.get("TASK") == "countdown":
        score_ood_nll(blob, target=target, save_freq=save_freq if save_freq > 0 else None)
    return 0


def _has_complete_export(export_dir):
    """Return True iff an HF export directory has config.json and all required safetensors shards."""
    if not (export_dir / "config.json").is_file():
        return False
    index_file = export_dir / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            weight_map = json.loads(index_file.read_text()).get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return False
            return all((export_dir / shard).is_file() and (export_dir / shard).stat().st_size > 0 for shard in set(weight_map.values()))
        except Exception:
            return False
    return any(p.is_file() and p.stat().st_size > 0 for p in export_dir.glob("*.safetensors"))


def _expected_checkpoint_steps(target, save_freq):
    """Steps at which training saves checkpoints (every save_freq and always at target)."""
    steps = list(range(save_freq, target + 1, save_freq))
    if not steps or steps[-1] != target:
        steps.append(target)
    return steps


def score_ood_nll(blob, target=None, save_freq=None):
    """Score every checkpoint kept on this node with the 4-domain general-corpus NLL metric and publish one JSON."""
    run_dir = Path(blob.settings.run_dir)
    output = run_dir / "metrics" / "ood_nll.json"
    scorer = Path("integrations/azure/recipes/qwen3_06b_countdown/ood_nll.py").resolve()
    expected_steps = (
        _expected_checkpoint_steps(target, save_freq)
        if target is not None and save_freq is not None and save_freq > 0
        else None
    )
    fetch_exports(blob, run_dir / "checkpoints", expected_steps=expected_steps)
    time.sleep(15)  # the trainer's GPU processes have just exited
    arguments = ["--reference", os.environ["MODEL_PATH"], "--checkpoints", str(run_dir / "checkpoints")]
    if expected_steps is not None:
        arguments.extend(["--expected-steps", ",".join(str(s) for s in expected_steps)])
    subprocess.run([sys.executable, str(scorer), *arguments, "--output", str(output)], check=True)
    result = json.loads(output.read_text())
    if expected_steps is not None:
        scored_steps = sorted(int(s) for s in result.get("steps", {}))
        if scored_steps != expected_steps:
            raise RuntimeError(f"OOD NLL scored steps {scored_steps} != expected {expected_steps}")
    blob.put_json("ood_nll.json", result)
    print(f"OOD_NLL_SAVED steps={','.join(result['steps'])} blob={blob.url('ood_nll.json', '')}", flush=True)


def score_ood_kl(blob, target=None, save_freq=None):
    """Score every checkpoint kept on this node against the initial model and publish one JSON."""
    run_dir = Path(blob.settings.run_dir)
    output = run_dir / "metrics" / "ood_kl.json"
    scorer = Path("integrations/azure/recipes/qwen3_06b_countdown/ood_kl.py").resolve()
    expected_steps = (
        _expected_checkpoint_steps(target, save_freq)
        if target is not None and save_freq is not None and save_freq > 0
        else None
    )
    fetch_exports(blob, run_dir / "checkpoints", expected_steps=expected_steps)
    time.sleep(15)  # the trainer's GPU processes have just exited
    arguments = ["--reference", os.environ["MODEL_PATH"], "--checkpoints", str(run_dir / "checkpoints")]
    if expected_steps is not None:
        arguments.extend(["--expected-steps", ",".join(str(s) for s in expected_steps)])
    subprocess.run([sys.executable, str(scorer), *arguments, "--output", str(output)], check=True)
    result = json.loads(output.read_text())
    if expected_steps is not None:
        scored_steps = sorted(int(s) for s in result.get("steps", {}))
        if scored_steps != expected_steps:
            raise RuntimeError(f"OOD KL scored steps {scored_steps} != expected {expected_steps}")
    blob.put_json("ood_kl.json", result)
    print(f"OOD_KL_SAVED steps={','.join(result['steps'])} blob={blob.url('ood_kl.json', '')}", flush=True)


def fetch_exports(blob, root, expected_steps=None):
    """Download the HF exports that rank 0 wrote on another node; Ray decides where rank 0 runs."""
    export = "actor/huggingface"
    root = Path(root)
    directories = [d for d in sorted(root.glob("global_step_*")) if re.fullmatch(r"global_step_\d+", d.name)]
    by_step = {int(d.name.removeprefix("global_step_")): d for d in directories}
    if expected_steps is not None:
        for step in expected_steps:
            if step not in by_step:
                step_dir = root / f"global_step_{step}"
                step_dir.mkdir(parents=True, exist_ok=True)
                by_step[step] = step_dir
    for step, directory in sorted(by_step.items()):
        export_dir = directory / export
        if _has_complete_export(export_dir):
            continue
        manifest = blob.get_json(f"checkpoints/{directory.name}/COMMITTED.json")
        fetched = False
        for part in manifest["parts"]:
            if f"{export}/config.json" in part["files"]:
                export_dir.mkdir(parents=True, exist_ok=True)
                blob.download_directory(f"{part['prefix']}/{export}", export_dir)
                print(f"OOD_KL_FETCHED {directory.name} from node {part['node_id']}", flush=True)
                fetched = True
                break
        if not fetched:
            raise RuntimeError(f"No node exported {export}/config.json in COMMITTED.json for {directory.name}")
        if not _has_complete_export(export_dir):
            raise RuntimeError(f"Downloaded HF export for {directory.name} is incomplete")


def resume_modes(task, resume):
    manual = bool(resume) and task.endswith("-async")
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
    task = os.environ.setdefault("TASK", "dapo")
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
    if resume:
        noise_scale = float(os.environ.get("SAMPLER_NOISE_SCALE", "0") or 0)
        sync_every = int(os.environ.get("SAMPLER_SYNC_EVERY", "1") or 1)
        if noise_scale > 0:
            raise ValueError(
                "Resume is not supported when SAMPLER_NOISE_SCALE > 0 because sampler weight noise "
                "is anchored to the initial weights and is not persisted in checkpoints."
            )
        if sync_every > 1 and int(step) % sync_every != 0:
            raise ValueError(
                f"Resume with SAMPLER_SYNC_EVERY={sync_every} requires RESUME_STEP ({step}) "
                "to be a multiple of SAMPLER_SYNC_EVERY so the stale sampler refresh aligns."
            )
    save_freq = int(os.environ["SAVE_FREQ"])
    if target < 1:
        raise ValueError("TOTAL_STEPS must be positive")
    if task not in ("countdown-async", "agentic-async", "dapo-aime-async") and save_freq < 1:
        raise ValueError("SAVE_FREQ must be positive")
    # Rendezvous on an allocation-local port. Workers remain alive throughout
    # generation/training/final uploads, independent of the duration of a run.
    store = TCPStore(head, 29501, nodes, rank == 0, timedelta(hours=1))
    auto, manual_async = resume_modes(task, resume)
    if auto:
        from integrations.azure.async_resume import run_name

        if save_freq <= 0 or int(os.environ.get("SAVE_EVERY_UPDATES", 0)) != save_freq * int(os.environ["WEIGHT_SYNC_EVERY_UPDATES"]):
            raise ValueError("Set matching cycle and optimizer-update checkpoint intervals")
        if float(os.environ.get("SAMPLER_NOISE_SCALE", 0)) or int(os.environ.get("SAMPLER_SYNC_EVERY", 1)) != 1:
            raise ValueError("Automatic resume requires an unperturbed sampler with per-cycle synchronization")
        stable = run_name(algo, task)
    if rank == 0:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
        store.set("experiment", stable if auto else resume or f"{algo}-{task}-{stamp}-{uuid.uuid4().hex[:8]}")
        if auto or manual_async:
            store.set("attempt", uuid.uuid4().hex)
    experiment = store.get("experiment").decode()
    os.environ.update(EXPERIMENT_NAME=experiment, RAY_ADDRESS=address)
    profile = os.environ["AZURE_PROFILE"]

    def probe():
        settings = load_profile(profile)
        if auto or manual_async:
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
            if auto or manual_async:
                from integrations.azure.async_resume import restore_all_nodes

                step = str(restore_all_nodes(
                    blob, store, rank, nodes, target,
                    lambda has_checkpoint: bind_identity(blob, experiment, create_if_missing=not has_checkpoint),
                    save_freq=save_freq, exact_step=int(step) if manual_async else None,
                ))
                if step != "0":
                    resume = experiment
                    os.environ.update(RESUME_RUN=resume, RESUME_STEP=step)
                mode = "AUTO_RESUME" if auto else "MANUAL_RESUME"
                print(f"{mode} run={experiment} committed_step={step} target={target}", flush=True)
            elif rank == 0:
                bind_identity(blob, resume)
            if resume and not (auto or manual_async):
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "integrations.azure.checkpoint",
                        "--profile",
                        profile,
                        "--experiment",
                        experiment,
                        "--step",
                        step,
                    ],
                    check=True,
                )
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
