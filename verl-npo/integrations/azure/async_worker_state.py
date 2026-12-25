"""Per-rank state used by the AML asynchronous math and agentic jobs."""
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor


def local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def reference_params(worker):
    policy = worker.config.actor.get('policy_loss') or {}
    if worker.ref is not None and float(policy.get('npo_beta', 0)) > 0:
        return dict(worker.ref.engine.module.named_parameters())
    return {}


def sidecar_path(directory):
    return Path(directory) / f'async_state_rank_{torch.distributed.get_rank()}.pt'


def save(worker, directory):
    params = reference_params(worker)
    slow = getattr(worker, '_npo_nesterov_slow', {})
    evaluator = getattr(worker, '_online_nll_evaluator', None)
    # Write local shards only. Reconstruct distributed tensors on the new device mesh on load.
    state = dict(version=1, world_size=torch.distributed.get_world_size(),
                 calls=getattr(worker, '_npo_ema_call_count', 0),
                 baseline=evaluator.baseline if evaluator else getattr(worker, '_restored_nll_baseline', None),
                 ref={k: local(v.detach()).cpu() for k,v in params.items()},
                 slow={k: local(v.detach()).cpu() for k,v in slow.items()})
    torch.save(state, sidecar_path(directory))


@torch.no_grad()
def load(worker, directory):
    state = torch.load(sidecar_path(directory), weights_only=True, map_location='cpu', mmap=True)
    params = reference_params(worker)
    if (state['version'] != 1 or state['world_size'] != torch.distributed.get_world_size()
            or params.keys() != state['ref'].keys() or (state['slow'] and state['slow'].keys() != params.keys())):
        raise ValueError('Checkpoint reference parameters or training topology do not match')
    worker._npo_ema_call_count = state['calls']
    worker._restored_nll_baseline = state['baseline']
    for key, param in params.items():
        target = local(param.detach())
        saved = state['ref'][key]
        if target.shape != saved.shape or target.dtype != saved.dtype:
            raise ValueError(f'Checkpoint reference shard differs for {key}')
        target.copy_(saved)
    if state['slow']:
        worker._npo_nesterov_slow = {}
        for key, saved in state['slow'].items():
            value = torch.empty_like(params[key], dtype=saved.dtype)
            if local(value).shape != saved.shape:
                raise ValueError(f'Checkpoint Nesterov shard differs for {key}')
            local(value).copy_(saved)
            worker._npo_nesterov_slow[key] = value
