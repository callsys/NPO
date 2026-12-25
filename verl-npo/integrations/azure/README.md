# Azure integration for verl

This integration follows the Azure workflow of an earlier internal implementation, `scripts/setup_blob.sh`, and `scripts/autosync_blob.sh`.

The Azure storage integration uses the native v1 `trainer.checkpoint_callback_class` hook and standard logging paths without changing worker checkpoint formats or using global monkey patches. Enable it through the launcher; ordinary verl commands keep their existing behavior. The bundled Qwen3-4B recipe additionally opts into this fork's [prompt-mean aggregation](../../docs/algo/prompt_mean.md), implemented in a separate helper with small explicit training-code hooks.

Run this integration from a repository checkout; the profile, shell scripts, and AMLT includes live alongside the Python modules.

## Defaults

Edit `profile.yaml` to change these settings:

| Setting | Default |
| --- | --- |
| W&B entity / project | `YOUR_WANDB_ENTITY` / `YOUR_PROJECT` |
| Local experiment directory | `/root/exp/<experiment>` |
| Blob experiment directory | `https://yourstorageaccount.blob.core.windows.net/data/USER/exp/verl/<experiment>` |
| Checkpoint frequency | Every 10 training steps |
| Retained local checkpoints | Latest 2 successfully uploaded checkpoints |
| Logs / trajectory sync | Every 1,800 seconds and once on exit |
| Blob credential provider | The existing `addfblob` token service |

Use a unique experiment name for each run. A single launcher owns each experiment prefix. A resume of the same experiment should start after its previous launcher has stopped.

The launcher explicitly sets W&B run identity in the Ray runtime environment. AMLT can inject a job-wide `WANDB_RUN_ID` into Ray daemons; inheriting it would mix independent experiments on a reused allocation. By default, entity/project/experiment determine a stable run ID, with `resume=allow`. To continue an existing W&B run created before this behavior, set `VERL_WANDB_RUN_ID` to its original run ID before launching. Leave that override unset for independent benchmarks or new experiments.

## Prepare every node

The Azure AMLT job variants referred to below are not included in this repository. They include the existing A100 job settings and add the three mounts below plus `setup.sh`.

| Account / container | Mount |
| --- | --- |
| `yourstorageaccount/data` | `/mnt/yourstorageaccount` |
| `YOUR_RESOURCE_GROUP/YOUR_CONTAINER` | `/mnt/YOUR_RESOURCE_GROUP/YOUR_CONTAINER` |
| `yourstorageaccount/USER` | `/mnt/USER` |

`setup.sh` installs `addftool` and AzCopy if missing, checks the mounts, and uses `addfblob mount` for a missing mount. It installs `blobfuse2` on Ubuntu when needed. Run it as root inside the training image. Existing AMLT mounts are reused.

The local checkout has a ready-to-source `credentials.env` containing your `WANDB_API_KEY` and `ADDFBLOB_API_KEY` from the reference branch, plus the W&B entity/project settings. This machine-local file is ignored by Git; on a fresh checkout, copy your existing file or fill in [`credentials.env.example`](credentials.env.example). Source it **on every node before starting Ray**, so W&B and AzCopy credentials are available in worker processes. Credentials are not added to Hydra configs or checkpoint manifests.

Alternatively, after sourcing the file, set `VERL_AZURE_AUTH=sas` with `AZURE_STORAGE_SAS_TOKEN`, or `VERL_AZURE_AUTH=azcopy` for AzCopy login / managed identity authentication. Missing mounts still require the addfblob credential or an AMLT-provided mount.

```bash
cd /scratch/amlt_code  # Repository root in newly submitted jobs.
source integrations/azure/credentials.env
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
bash integrations/azure/setup.sh
```

Before training, stop the existing GPU load loop on **each** node. The bundled Qwen3-4B `train.sh` does this automatically and starts the load again after a failed/interrupted training run, without restarting training. When using the generic launcher directly, stop the load manually:

```bash
sudo kill "$(cat /tmp/verl-gpu-loop.pid)"
```

Use the same repository path and Python environment on every node. The integration connects to a dedicated Ray cluster; it does not stop or replace a running Ray cluster. Start the head on node 0, and join the workers using the head's reachable IP:

```bash
# Node 0
ray start --head --port=6379 --num-gpus=8

# Each worker; set HEAD_IP to node 0's reachable IP.
ray start --address="$HEAD_IP:6379" --num-gpus=8
```

## Launch training

Run the launcher once on the head node. Append your native verl Hydra overrides after `--`. Model/data paths and algorithm parameters remain your training recipe's responsibility. The the earlier implementation JSON data format is not automatically converted to verl datasets.

```bash
python -m integrations.azure.launch \
  --experiment qwen3-azure-run \
  --ray-address auto \
  --base-config ppo_trainer \
  -- \
  trainer.nnodes=4 \
  actor_rollout_ref.model.path=/mnt/USER/reason/checkpoints/Qwen3-4B-Instruct-2507 \
  data.train_files="$TRAIN_PARQUET" \
  data.val_files="$VAL_PARQUET"
```

Choose `--base-config ppo_megatron_trainer` for the native Megatron recipe. Other training overrides can be appended normally. For a single-node run without an existing cluster, use `--ray-address local`. To validate the configuration without starting Ray or accessing Blob Storage, add `--dry-run`.

The supported trainer modes are v1 `sync`, `colocate_async`, and `separate_async`. Legacy v0 and the separate `experimental/fully_async_policy` entry point do not invoke this callback. The launcher rejects settings that bypass the callback or move its outputs elsewhere.

W&B uses native verl tracking. Logs are also saved to `logs/train.log`; scalar metrics go to `metrics/metrics.jsonl`. Native rollout JSONL goes to `trajectories/`, and validation JSONL to `validation/`. These are the samples exposed by verl's generation logger, not an additional per-token debugging trace.

## Upload and retention behavior

Each checkpoint first finishes writing to local disks. The callback queries every actor/critic worker's node and includes the trainer driver's node, then records the completed step in a persistent local upload queue and uploads one local shard directory per node. Upload attempts use unique Blob prefixes. A `COMMITTED.json` manifest is written only after every node succeeds and matching filenames have matching content. `latest.json` is updated afterwards. Upload failures emit warnings and let training continue; retryable failures keep the queue entry, while the terminal failures described below are archived. Remaining local checkpoint files are preserved. Native checkpoint write failures and invalid configuration still raise normally.

Pending checkpoints are retried in step order at the next save and once when the training process exits, before the final artifact sync. A network/credential/other retryable error stops that pass so it does not repeat the same outage for every pending step. Two known terminal failures instead **quarantine that record and continue with later steps in the same pass**: an original Ray node ID is no longer alive (including a cluster restart), or a node's completed checkpoint directory is missing/empty or a file disappears while inventorying it. Node tasks are drained before moving on; a terminal failure takes precedence over another node's simultaneous network error. No node-ID remapping or partial-checkpoint publication is attempted.

Quarantine writes `<local experiment>/.azure/failed-checkpoints/global_step_<N>.<id>.json` with the original record, failure time, sanitized error and phase (`upload`, `publish`, or `cleanup`), then removes the active queue entry. If archiving fails, the active entry remains for a later attempt. A failure during `cleanup` means remote publication already succeeded; the record describes unresolved local cleanup, not necessarily a lost remote checkpoint. Quarantine never deletes remaining local files. Archived records are not automatically retried, so they cannot later replace `latest.json` with an older step. New checkpoints continue uploading even while archived failures remain.

Final retries use independent tasks on the original Ray nodes and work even after training actors exit. The launcher checks every live node for the trainer's queue, which may be on a different node from the launcher. Each transfer keeps the configured retry count and timeout; an attempted upload can still delay a save boundary.

Checkpoint uploads are synchronous at the save boundary. They add upload/hash time to checkpoint saves. Asynchronous **training** is supported, while `checkpoint.async_save` must be false so the callback can observe finished files. This is deliberately separate from the periodic artifact uploader.

After the remote commit, local cleanup retains the configured number of uploaded checkpoints. Incomplete or failed uploads are never selected for cleanup; a prolonged outage therefore increases local disk usage. Native `max_actor_ckpt_to_keep` / `max_critic_ckpt_to_keep` are disabled so they cannot remove files before upload. Remote checkpoints are retained; the integration does not delete Blob objects.

Logs, metrics, rollout/validation JSONL, W&B files, and the generated config are snapshotted from every live Ray node. AzCopy uploads those stable snapshots, so an actively appended log does not invalidate a transfer. Incomplete final JSONL records are deferred until the next snapshot. Snapshot directories and AzCopy's private logs are excluded from uploaded artifacts. A final upload is attempted after normal exit, a training error, or a handled SIGINT/SIGTERM. A hard node loss or SIGKILL cannot run finalization; the previous successful snapshot remains available. Upload failures, including final sync failures, do not change the training process's exit status. An unavailable Blob credential service at launch also emits a warning and allows local training to start.

Failed AzCopy attempts retain their exit code or timeout, attempt number, and sanitized stdout/stderr in `<local experiment>/logs/azure-transfers.jsonl` on the node that attempted the transfer. Console warnings include a short output excerpt. SAS signatures and known API keys are redacted; the full sanitized output remains in the JSONL file and is included in later artifact uploads. Raw AzCopy job logs/plans stay under `.azure/azcopy/` on that node.

After training stops, you can retry remaining checkpoints manually while the **same Ray cluster and node disks** are still available:

```bash
python -m integrations.azure.checkpoint --experiment qwen3-azure-run --retry-uploads --ray-address auto
```

This command returns nonzero if pending **or quarantined** records remain, even when it successfully uploads newer steps. It still processes active records; the nonzero status keeps historical failures visible instead of reporting that every checkpoint was saved. Run it from the same checkout/environment with credentials loaded. It discovers pending queues across live nodes. After a Ray restart, reachable queues containing old node IDs are quarantined and no longer block a resumed run's new checkpoints. A queue on a lost/inaccessible disk cannot be discovered automatically. Restoring already committed checkpoints remains independent of those original IDs.

Inspect the archived record and `logs/azure-transfers.jsonl` for the step, original nodes and failure phase. Quarantine does not prove that the underlying disks were destroyed: after a Ray restart they may still contain usable files. Any manual recovery must first verify all original shards; archived records are not safe to replay simply by editing node IDs. Do not copy old records back into the active queue after publishing newer steps; use a separate experiment prefix for a verified backfill so it cannot overwrite the current run's `latest.json`.

Blob layout:

```text
<experiment>/
  artifacts/nodes/<ray-node-id>/{logs,metrics,trajectories,validation,wandb,config}/...
  checkpoints/latest.json
  checkpoints/global_step_10/COMMITTED.json
  checkpoints/global_step_10/<attempt-id>/nodes/<ray-node-id>/{actor,critic,data.pt,...}
```

## Restore

On **every training node**, before resuming, restore a committed step from the same experiment prefix:

```bash
python -m integrations.azure.checkpoint --experiment qwen3-azure-run --step latest
# Or specify --step 10.
```

Restore downloads all committed node parts, validates the manifest and SHA-256 hashes, merges identical shared files, then atomically publishes the local checkpoint and updates `latest_checkpointed_iteration.txt`. Existing destination checkpoint directories are preserved and cause an error rather than being overwritten. A failed restore leaves no published partial checkpoint.

Each node currently downloads the full merged checkpoint; reserve disk space accordingly. This supports changed node identities, but model/optimizer compatibility and world-size changes remain subject to the backend's native resume rules. Start the launcher with the same experiment name and native `trainer.resume_mode=auto` (the default), or point native resume settings to the restored local checkpoint.

## Validation

Offline tests cover retryable versus quarantined failures, continued uploads after quarantine, commit ordering, retention, multi-part restoration, corrupted/missing shards, filename collisions, credential redaction, live log snapshots, and native PPO/Megatron configuration composition. A two-node CPU Ray test exercises actual dispatch, a full cluster restart with new node IDs, missing-directory errors transported from Ray tasks, continued publication of a later checkpoint, and restore using a local stand-in for the AzCopy binary:

```bash
python -m pytest -q tests/integrations/azure
```

The transport and CPU tests do not establish training compatibility for a particular model/image. A real Azure upload and a small training/save/resume run are still required before relying on this setup for a long experiment.
