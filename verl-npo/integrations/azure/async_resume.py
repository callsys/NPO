"""Choose one durable checkpoint for all nodes of an AML allocation."""
import hashlib
import json
import os
import re
import shutil

from integrations.azure.checkpoint import restore, validate_parts
from integrations.azure.queue_checkpoint import require_files
from integrations.azure.storage import BlobNotFound


def run_name(algo, task):
    # AML supplies this ID on all retries. Independent submissions get separate IDs.
    run_id = os.environ.get('AZUREML_RUN_ID')
    if not run_id:
        raise ValueError('Automatic AML resume requires AZUREML_RUN_ID')
    return f'{algo}-{task}-aml-{hashlib.sha256(run_id.encode()).hexdigest()[:24]}'


def latest_pointer(blob, target):
    try:
        latest = blob.get_json('checkpoints/latest.json')
    except BlobNotFound:
        return None
    step = latest['step']
    if type(step) is not int or not 1 <= step <= target or latest['version'] != 1:
        raise ValueError('Invalid latest checkpoint for this run')
    return latest


def validate_training_files(files):
    if 'data.pt' not in files or files['data.pt']['size'] <= 0:
        raise ValueError('Checkpoint lacks asynchronous data state')
    sizes = {int(m[1]) for name in files if (m := re.fullmatch(r'actor/model_world_size_(\d+)_rank_\d+\.pt', name))}
    if len(sizes) != 1 or not 0 < (size := sizes.pop()) <= 1024:
        raise ValueError('Invalid actor shard topology')
    nodes = os.environ.get('TRAINER_NNODES')
    gpus = os.environ.get('TRAINER_GPUS_PER_NODE') or os.environ.get('NGPUS_PER_NODE')
    if nodes and gpus and size != int(nodes) * int(gpus):
        raise ValueError(f'Checkpoint actor world size {size} differs from trainer topology {nodes}x{gpus}')
    for rank in range(size):
        required = [f'actor/{kind}_world_size_{size}_rank_{rank}.pt' for kind in ('model', 'optim', 'extra_state')]
        required.append(f'actor/async_state_rank_{rank}.pt')
        for name in required:
            if name not in files or files[name]['size'] <= 0:
                raise ValueError(f'Checkpoint lacks {name}')


def candidate(blob, step):
    manifest = blob.get_json(f'checkpoints/global_step_{step}/COMMITTED.json')
    if manifest['version'] != 1 or manifest['step'] != step:
        raise ValueError('Checkpoint step or version mismatch')
    files = validate_parts(manifest['parts'])
    validate_training_files(files)
    require_files(files, manifest.get('queue_units'))
    return manifest


def restore_all_nodes(blob, rendezvous, rank, nodes, target, bind, *, save_freq=1, exact_step=None):
    """Restore the newest scheduled commit, or only the user-specified step on a manual resume."""
    invalid = (ValueError, TypeError, KeyError, AttributeError)
    key = 'restore/plan'
    if rank == 0:
        try:
            if exact_step is None:
                # COMMITTED is written before latest. Probe scheduled saves including the final
                # cycle, even when the publication of latest did not finish. Also honor
                # a pointed-to step from a previous save interval.
                steps = {*range(save_freq, target + 1, save_freq), target}
                try:
                    pointer = latest_pointer(blob, target)
                    required = pointer is not None
                    if pointer is not None:
                        steps.add(pointer['step'])
                except invalid as exc:
                    print(f'AUTO_RESUME_REJECTED latest reason={exc}', flush=True)
                    required = True
            else:
                steps, required = {exact_step}, True
            rendezvous.set(key, json.dumps([sorted(steps, reverse=True), required]))
        except BaseException:
            rendezvous.set(key, 'failed')
            raise
    plan = rendezvous.get(key).decode()
    if plan == 'failed':
        raise RuntimeError('Head could not discover checkpoints')
    steps, required = json.loads(plan)
    bound = False
    for step in steps:
        key = f'restore/{step}'
        if rank == 0:
            try:
                manifest = candidate(blob, step)
            except BlobNotFound:
                rendezvous.set(key, 'missing')
            except invalid as exc:
                print(f'AUTO_RESUME_REJECTED step={step} reason={exc}', flush=True)
                rendezvous.set(key, 'invalid')
            except BaseException:
                rendezvous.set(key, 'failed')
                raise
            else:
                try:
                    if not bound:
                        bind(True)
                        bound = True
                    rendezvous.set(key, json.dumps(manifest))
                except BaseException:
                    rendezvous.set(key, 'failed')
                    raise
        raw = rendezvous.get(key).decode()
        if raw == 'missing':
            continue
        required = True
        if raw == 'invalid':
            continue
        if raw == 'failed':
            raise RuntimeError(f'Could not verify run identity or read checkpoint metadata at step {step}')
        path = None
        try:
            path = restore(blob.settings, step, blob, manifest=json.loads(raw), validate=True)
            status = 'ok'
        except (BlobNotFound, *invalid) as exc:
            print(f'AUTO_RESUME_REJECTED step={step} node={rank} reason={exc}', flush=True)
            status = 'invalid'
        except BaseException:
            rendezvous.set(f'{key}/node/{rank}', 'failed')
            raise
        rendezvous.set(f'{key}/node/{rank}', status)
        votes = [rendezvous.get(f'{key}/node/{i}') for i in range(nodes)]
        if b'failed' in votes:
            raise RuntimeError(f'Another node could not restore checkpoint {step}')
        if b'invalid' not in votes:
            return step
        if path is not None:
            # This target was created by this attempt in its node-local scratch directory.
            (path.parent / 'latest_checkpointed_iteration.txt').unlink()
            shutil.rmtree(path)
    if required:
        raise RuntimeError('No complete checkpoint remains in this run')
    if rank == 0:
        try:
            bind(False)
            rendezvous.set('restore/new', 'ok')
        except BaseException:
            rendezvous.set('restore/new', 'failed')
            raise
    if rendezvous.get('restore/new') != b'ok':
        raise RuntimeError('Head could not bind the experiment identity')
    return 0
