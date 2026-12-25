"""Launch native verl with opt-in Azure callbacks and periodic artifact uploads."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .artifacts import on_cluster, prepare_node, sync_node
from .checkpoint import retry_pending_on_node
from .settings import load_profile, settings_for_run
from .storage import BlobStore, warn_failure


def make_overlay(settings, profile, experiment, base_config):
    wandb = profile["wandb"]
    root = Path(settings.run_dir)
    mode = os.environ.get("WANDB_MODE", wandb.get("mode", "online"))
    public_env = {
        "WANDB_ENTITY": os.environ.get("WANDB_ENTITY", wandb["entity"]),
        "WANDB_PROJECT": os.environ.get("WANDB_PROJECT", wandb["project"]),
        "WANDB_MODE": mode,
        "WANDB_DIR": str(root / "wandb"),
        "VERL_FILE_LOGGER_PATH": str(root / "metrics" / "metrics.jsonl"),
        "PYTHONPATH": str(Path(__file__).resolve().parents[2]) + os.pathsep + os.environ.get("PYTHONPATH", ""),
    }
    # AMLT sets a job-wide WANDB_RUN_ID in Ray daemon environments. Override it
    # explicitly so independent experiments on a reused allocation stay separate.
    if os.environ.get("AML_AUTO_RESUME") == "1":
        public_env["AML_AUTO_RESUME"] = "1"
    identity = f"{public_env['WANDB_ENTITY']}/{public_env['WANDB_PROJECT']}/{experiment}"
    public_env.update(
        WANDB_RUN_ID=os.environ.get("VERL_WANDB_RUN_ID") or hashlib.sha256(identity.encode()).hexdigest()[:16],
        WANDB_NAME=experiment,
        WANDB_RESUME="allow",
    )
    return {
        "defaults": [base_config, "_self_"],
        "azure": settings.as_dict(),
        "trainer": {
            "use_v1": True,
            "project_name": public_env["WANDB_PROJECT"],
            "experiment_name": experiment,
            "logger": ["console", "file"] + ([] if mode == "disabled" else ["wandb"]),
            "default_local_dir": str(root / "checkpoints"),
            "default_hdfs_dir": None,
            "rollout_data_dir": str(root / "trajectories"),
            "validation_data_dir": str(root / "validation"),
            "checkpoint_callback_class": "integrations.azure.checkpoint.AzureCheckpointCallback",
            "save_freq": int(profile.get("save_freq", 10)),
            "max_actor_ckpt_to_keep": None,
            "max_critic_ckpt_to_keep": None,
        },
        "actor_rollout_ref": {"actor": {"checkpoint": {"async_save": False}}},
        "critic": {"checkpoint": {"async_save": False}},
        "ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": public_env}}},
    }


def validate_training_config(overlay, overrides, settings):
    import yaml
    from hydra import compose, initialize_config_dir

    from .checkpoint import AzureCheckpointCallback

    with tempfile.TemporaryDirectory(prefix="verl-azure-config-") as temporary:
        Path(temporary, "azure_run.yaml").write_text(yaml.safe_dump(overlay, sort_keys=False))
        with initialize_config_dir(config_dir=temporary, version_base=None):
            config = compose(config_name="azure_run", overrides=overrides)
    expected = "integrations.azure.checkpoint.AzureCheckpointCallback"
    if config.trainer.checkpoint_callback_class != expected:
        raise ValueError("The Azure launcher requires its checkpoint callback")
    if AzureCheckpointCallback(config).settings != settings:
        raise ValueError("Configure Azure settings through the profile and launcher, not Hydra overrides")
    for key, directory in (("rollout_data_dir", "trajectories"), ("validation_data_dir", "validation")):
        if config.trainer[key] != str(Path(settings.run_dir) / directory):
            raise ValueError(f"trainer.{key} must stay inside the Azure artifact directories")
    return config


def main():
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--base-config", default="ppo_trainer")
    parser.add_argument("--ray-address", default=os.environ.get("RAY_ADDRESS", "auto"))
    parser.add_argument("--dry-run", action="store_true", help="Print the non-secret overlay without starting Ray")
    parser.add_argument("overrides", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    overrides = args.overrides[1:] if args.overrides[:1] == ["--"] else args.overrides
    profile = load_profile(args.profile)
    settings = settings_for_run(profile, args.experiment)
    overlay = make_overlay(settings, profile, args.experiment, args.base_config)
    repo = Path(__file__).resolve().parents[2]
    overlay["hydra"] = {
        "searchpath": [f"file://{repo / 'verl/trainer/config'}"],
        "run": {"dir": str(Path(settings.run_dir) / "config" / "hydra")},
    }
    validate_training_config(overlay, overrides, settings)
    if args.dry_run:
        print(yaml.safe_dump(overlay, sort_keys=False))
        return 0

    import ray

    interval = int(profile.get("sync_interval", 1800))
    if interval < 1:
        raise ValueError("sync_interval must be positive")
    store = BlobStore(settings)
    root = Path(settings.run_dir)
    prepare_node(settings.as_dict())
    try:
        store.authorization()
    except Exception as exc:
        warn_failure(settings, "Blob authentication unavailable; starting training with local outputs", exc)
    os.environ.update(overlay["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"])
    # Existing multi-node Ray daemons must be started with the user's W&B credentials.
    context = ray.init(
        address=args.ray_address,
        log_to_driver=True,
        runtime_env={"env_vars": overlay["ray_kwargs"]["ray_init"]["runtime_env"]["env_vars"]},
    )
    try:
        on_cluster(prepare_node, settings)
        overlay["ray_kwargs"]["ray_init"]["address"] = context.address_info["address"]
        config_dir = root / "config"
        (config_dir / "azure_run.yaml").write_text(yaml.safe_dump(overlay, sort_keys=False))
        command = [
            sys.executable,
            "-u",
            "-m",
            "verl.trainer.main_ppo",
            f"--config-path={config_dir}",
            "--config-name=azure_run",
            *overrides,
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
        stop = threading.Event()
        sync_errors = []

        def synchronize():
            results = on_cluster(sync_node, settings, store.authorization())
            print(f"[azure] artifacts uploaded: {json.dumps(results)}", flush=True)

        def background_sync():
            while not stop.wait(interval):
                try:
                    synchronize()
                except Exception as exc:
                    sync_errors.append(type(exc).__name__)
                    warn_failure(settings, "Artifact upload failed; retrying next interval", exc)

        def upload_checkpoints():
            while not stop.wait(10):
                try:
                    on_cluster(retry_pending_on_node, settings, wait_for_all=True)
                except Exception as exc:
                    warn_failure(settings, "Checkpoint uploader will retry", exc)

        uploader = threading.Thread(target=upload_checkpoints, name="azure-checkpoints")
        uploader.start()
        thread = threading.Thread(target=background_sync, name="azure-artifacts")
        thread.start()
        process = None
        final_sync_error = None
        previous_handlers = {}
        try:
            with (root / "logs" / "train.log").open("a", buffering=1) as log:
                process = subprocess.Popen(
                    command,
                    cwd=repo,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    start_new_session=True,
                )

                def forward_signal(signum, _frame):
                    if process.poll() is None:
                        os.killpg(process.pid, signum)

                for signum in (signal.SIGINT, signal.SIGTERM):
                    previous_handlers[signum] = signal.signal(signum, forward_signal)
                for line in process.stdout:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log.write(line)
                result = process.wait()
        finally:
            if process is not None and process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            stop.set()
            uploader.join()
            thread.join()
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
            # Also runs on training failure or a handled termination signal.
            try:
                if not all(on_cluster(retry_pending_on_node, settings, wait_for_all=True)):
                    print(
                        "[azure] WARNING: checkpoint uploads remain pending or quarantined; local files retained",
                        flush=True,
                    )
            except Exception as exc:
                warn_failure(settings, "Final checkpoint retry failed; local files retained", exc)
            try:
                synchronize()
            except Exception as exc:
                final_sync_error = exc
                warn_failure(settings, "Final artifact upload failed; local files retained", exc)
        if sync_errors and final_sync_error is None:
            print(f"[azure] {len(sync_errors)} periodic uploads failed; final upload succeeded", flush=True)
        if result:
            return result if result >= 0 else 128 - result
        return 0
    finally:
        ray.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
