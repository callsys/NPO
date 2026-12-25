"""Save TransferQueue 0.1.11 SimpleStorage snapshots on AML node-local disks."""

import json
from pathlib import Path


REGISTRY = "transfer_queue/simple_storage/storage_unit_info.json"
CONTROLLER = "transfer_queue/controller_state.pkl"
METADATA = "transfer_queue/metadata.json"


def prepare_node(checkpoint_dir):
    # The native writer creates the same tree on the driver. Its remote actors
    # open their assigned files directly, on their host's filesystem.
    (Path(checkpoint_dir) / "transfer_queue.tmp" / "simple_storage").mkdir(parents=True, exist_ok=True)


def finish_node(checkpoint_dir):
    root = Path(checkpoint_dir)
    staging = root / "transfer_queue.tmp"
    if staging.exists():
        staging.rename(root / "transfer_queue")
    # The driver has already renamed its directory in tq.save_checkpoint().
    return any(p.is_file() for p in (root / "transfer_queue").rglob("*"))


def require_files(files, count=None):
    for key in (METADATA, CONTROLLER, REGISTRY):
        if key not in files or files[key]['size'] <= 0:
            raise ValueError(f"Missing TransferQueue checkpoint file {key}")
    units = [k for k in files if k.startswith('transfer_queue/simple_storage/su_') and k.endswith('.pkl')]
    if not units or (count is not None and len(units) != count):
        raise ValueError(f"Incomplete TransferQueue inventory: {len(units)} storage units, expected {count}")


def queue_files(root, step, count=None):
    root = Path(root)
    try:
        metadata = json.loads((root / METADATA).read_text())
        entries = json.loads((root / REGISTRY).read_text())
    except FileNotFoundError as exc:
        raise ValueError(f"Missing TransferQueue metadata for step {step}") from exc
    if metadata['storage_saved'] is not True or metadata['user_metadata']['global_steps'] != step:
        raise ValueError(f"TransferQueue metadata does not describe step {step}")
    if not isinstance(entries, list) or not entries or (count is not None and len(entries) != count):
        raise ValueError(f"Invalid TransferQueue storage registry for step {step}")
    positions = set()
    identifiers = set()
    names = {METADATA, CONTROLLER, REGISTRY}
    for entry in entries:
        pos, uid = entry['position'], entry['storage_unit_id']
        if (type(pos) is not int or pos not in range(len(entries)) or pos in positions
                or not isinstance(uid, str) or not uid or '/' in uid or '\\' in uid or uid in identifiers):
            raise ValueError("Invalid TransferQueue storage unit identity")
        positions.add(pos)
        identifiers.add(uid)
        names.add(f"transfer_queue/simple_storage/su_{pos}_{uid}.pkl")
    return names


def validate_queue(root, step, count=None):
    for name in queue_files(root, step, count):
        path = Path(root) / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing TransferQueue checkpoint file {name}")


def save_distributed_queue(callback, checkpoint_dir, step, config):
    import ray
    import transfer_queue as tq

    if config.backend.storage_backend != "SimpleStorage":
        raise ValueError("The distributed AML queue checkpoint requires SimpleStorage")
    nodes = [node['NodeID'] for node in ray.nodes() if node['Alive']]
    if config.backend.SimpleStorage.get("ssd_offload", {}).get("enabled", False):
        raise ValueError("AML automatic resume requires in-memory SimpleStorage")

    def args(_node):
        return (str(checkpoint_dir),)

    callback._on_nodes(nodes, prepare_node, args)
    tq.save_checkpoint(str(Path(checkpoint_dir) / 'transfer_queue'), metadata={'global_steps': step})
    contains_queue = callback._on_nodes(nodes, finish_node, args)
    count = int(config.backend.SimpleStorage.num_data_storage_units)
    required = queue_files(checkpoint_dir, step, count)
    return {'queue_units': count, 'queue_files': sorted(required),
            'queue_nodes': [node for node, present in zip(nodes, contains_queue, strict=True) if present]}
