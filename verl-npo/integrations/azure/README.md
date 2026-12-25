# Storage, checkpoints and the tasks of the experiments

Paths in the table are relative to `verl-npo/integrations/azure/`.

| Path | Content |
|---|---|
| `recipes/train.sh` | The training command: settings shared by all methods, the task, and the method. |
| `recipes/countdown/` | Countdown problem generator and scorer. |
| `recipes/agentic/` | ALFWorld, Sokoban and WebShop environments, prompts, data preparation and the multi-turn agent loop. |
| `recipes/general_nll/` | General-text corpus and the perplexity evaluation that runs with every validation. |
| `launch.py` | Starts verl's `main_ppo` with the run's output directories and uploads logs and metrics while it runs. |
| `checkpoint.py`, `storage.py`, `artifacts.py`, `settings.py` | Upload of checkpoints and artifacts to Azure Blob storage, and restore. |
| `async_resume.py`, `async_worker_state.py`, `queue_checkpoint.py` | Resume of an asynchronous run: choice of a complete checkpoint, per-rank state of the anchor, state of the rollout queue. |
| `profile.yaml` | Storage account, container and local directories. Contains placeholders. |

## Outputs of a run

`launch.py` writes everything below `<local_root>/<experiment>/` on each node and uploads it to
`https://<account>.blob.core.windows.net/<container>/<prefix>/<experiment>/`:

```text
<experiment>/
  artifacts/nodes/<ray-node-id>/{logs,metrics,trajectories,validation,config}/...
  checkpoints/latest.json
  checkpoints/global_step_<N>/COMMITTED.json
  checkpoints/global_step_<N>/<attempt-id>/nodes/<ray-node-id>/{actor,data.pt,...}
  config/run-identity.json
```

Scalar metrics go to `metrics/metrics.jsonl`; the files under `experiments/*/*/metrics/` of this repository
are these files. `config/run-identity.json` records the settings that define the experiment
(`verl-npo/launcher/cluster.py`, `IDENTITY_ENV`); a resumed job must have the same values.

A checkpoint is committed after every node has uploaded its part and the hashes have been verified
(`COMMITTED.json`), and `latest.json` is written after that. Restore downloads all parts of a committed
step, validates them, and publishes the local checkpoint atomically.

## Authentication

`profile.yaml` selects `auth: azcopy`: AzCopy with the managed identity of the job
(`AZCOPY_AUTO_LOGIN_TYPE=MSI` in the job files). `VERL_AZURE_AUTH=sas` with `AZURE_STORAGE_SAS_TOKEN` is the
alternative. No credential is stored in this repository.

## Tests

```bash
python -m pytest -q tests/integrations/azure
```

The tests run on CPU without network access. They cover the upload and restore logic with a fake
store, the training command of every method and task, the resume check, and the Countdown scorer. They do
not start a training run.
