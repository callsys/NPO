"""OOD KL of trained checkpoints against the initial model, on frozen reference trajectories.

Same definition as the Qwen3-4B frozen-trajectory scorer (auto-eval ``trajectory_kl``): the
reference model answers each out-of-distribution prompt once with greedy decoding; the reference
and each checkpoint are then run on those fixed token sequences in FP32, and
``KL(policy || reference)`` over the full vocabulary at temperature 1 is averaged over the response
tokens of each prompt and then over prompts. No text is generated from the checkpoints.

    python ood_kl.py --reference <hf dir> --checkpoints <run>/checkpoints --output ood_kl.json

The prompts are the first ``--num-prompts`` IFEval instructions (google/IFEval at a pinned revision).
"""

import argparse
import json
import math
import re
from pathlib import Path

import torch

PROMPT_REPO, PROMPT_REVISION = "google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84"
PROMPT_FILE = "ifeval_input_data.jsonl"
METRICS = ("kl_policy_to_ref", "kl_ref_to_policy")


def token_kl(reference_logits, policy_logits):
    """Per-position KL in both directions from two ``[T, V]`` logit tensors (nats, FP32)."""
    reference = reference_logits.float().log_softmax(-1)
    policy = policy_logits.float().log_softmax(-1)
    difference = reference - policy
    return {
        "kl_policy_to_ref": (policy.exp() * -difference).sum(-1).clamp_min(0),
        "kl_ref_to_policy": (reference.exp() * difference).sum(-1).clamp_min(0),
    }


def aggregate(rows):
    """``rows``: one dict per trajectory with ``num_response_tokens`` and the mean of each metric."""
    tokens = sum(row["num_response_tokens"] for row in rows)
    result = {"num_trajectories": len(rows), "num_response_tokens": tokens}
    for name in METRICS:
        # Primary: mean within each trajectory, then across trajectories.
        result[name] = math.fsum(row[name] for row in rows) / len(rows)
        result[f"{name}_token_mean"] = math.fsum(row[name] * row["num_response_tokens"] for row in rows) / tokens
    return result


def _has_complete_hf_weights(path: Path) -> bool:
    """Verify that an exported HF directory has config.json and all declared weight shards."""
    if not (path / "config.json").is_file():
        return False
    index_file = path / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            index = json.loads(index_file.read_text())
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                return False
            shards = set(weight_map.values())
            return all((path / shard).is_file() and (path / shard).stat().st_size > 0 for shard in shards)
        except Exception:
            return False
    return any(p.is_file() and p.stat().st_size > 0 for p in path.glob("*.safetensors"))


def checkpoint_dirs(root, expected_steps=None):
    """``{step: <root>/global_step_<step>/actor/huggingface}`` for every exported checkpoint.

    If ``expected_steps`` is given (or if any ``global_step_<N>`` directory under ``root`` is
    missing complete HF weights), raise ``ValueError`` instead of silently dropping checkpoints.
    """
    root_path = Path(root)
    found = {}
    incomplete = []
    for step_dir in sorted(root_path.glob("global_step_*")):
        match = re.fullmatch(r"global_step_(\d+)", step_dir.name)
        if not match or not step_dir.is_dir():
            continue
        step = int(match[1])
        hf_dir = step_dir / "actor" / "huggingface"
        if _has_complete_hf_weights(hf_dir):
            found[step] = hf_dir
        else:
            incomplete.append(step)
    if incomplete:
        raise ValueError(f"Incomplete or missing HF export for checkpoint steps: {sorted(incomplete)}")
    if expected_steps is not None:
        expected = sorted(int(s) for s in expected_steps)
        missing = sorted(set(expected) - set(found))
        if missing:
            raise ValueError(f"Missing expected checkpoint steps for OOD KL: {missing}")
    return dict(sorted(found.items()))


def load_prompts(count):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(PROMPT_REPO, PROMPT_FILE, repo_type="dataset", revision=PROMPT_REVISION)
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len(rows) < count:
        raise ValueError(f"Only {len(rows)} prompts are available")
    return [(str(row["key"]), row["prompt"]) for row in rows[:count]]


def load_model(path, device):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to(device).eval()


@torch.inference_mode()
def reference_trajectories(model, tokenizer, prompts, max_new_tokens, device):
    """Greedy reference answers as token IDs; the chat prompt disables thinking as in training."""
    trajectories = []
    for key, prompt in prompts:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True, enable_thinking=False, tokenize=True
        )
        ids = ids["input_ids"] if isinstance(ids, dict) or hasattr(ids, "keys") else ids
        inputs = torch.tensor([list(ids)], device=device)
        output = model.generate(
            inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=max_new_tokens, do_sample=False
        )
        response = output[0, inputs.shape[1] :].tolist()
        if not response:
            raise ValueError(f"The reference produced no tokens for prompt {key}")
        trajectories.append(
            {
                "sample_id": key,
                "prompt_token_ids": inputs[0].tolist(),
                "response_token_ids": response,
                "truncated": response[-1] not in set(_eos_ids(model, tokenizer)),
            }
        )
    return trajectories


def _eos_ids(model, tokenizer):
    eos = model.generation_config.eos_token_id
    eos = [] if eos is None else eos if isinstance(eos, list) else [eos]
    return [*eos, tokenizer.eos_token_id]


@torch.inference_mode()
def response_logits(model, trajectory, device):
    """Logits that predict each response token, given the frozen prompt and reference prefix."""
    prompt, response = trajectory["prompt_token_ids"], trajectory["response_token_ids"]
    tokens = torch.tensor([prompt + response[:-1]], device=device)
    return model(input_ids=tokens).logits[0, len(prompt) - 1 :]


def score(reference, policy, trajectories, device):
    rows = []
    for trajectory in trajectories:
        values = token_kl(response_logits(reference, trajectory, device), response_logits(policy, trajectory, device))
        if values["kl_policy_to_ref"].shape[0] != len(trajectory["response_token_ids"]):
            raise ValueError("Response token count mismatch")
        rows.append(
            {
                "num_response_tokens": len(trajectory["response_token_ids"]),
                **{name: value.double().mean().item() for name, value in values.items()},
            }
        )
    return aggregate(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, help="HF directory of the initial model")
    parser.add_argument("--checkpoints", required=True, help="Directory holding global_step_<N>/actor/huggingface")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--expected-steps",
        default="",
        help="Optional comma-separated list of expected checkpoint step numbers; fail if any are missing",
    )
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer

    expected_steps = [int(s) for s in args.expected_steps.split(",") if s.strip()] if args.expected_steps else None
    checkpoints = checkpoint_dirs(args.checkpoints, expected_steps=expected_steps)
    if not checkpoints:
        raise SystemExit(f"No exported HF checkpoint under {args.checkpoints}")
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(args.reference)
    reference = load_model(args.reference, args.device)
    trajectories = reference_trajectories(
        reference, tokenizer, load_prompts(args.num_prompts), args.max_new_tokens, args.device
    )
    result = {
        "metric": "KL(policy || reference) on frozen reference greedy trajectories, nats per response token",
        "aggregation": "mean within each trajectory, then mean across trajectories",
        "dtype": "float32",
        "prompts": {"repo": PROMPT_REPO, "revision": PROMPT_REVISION, "count": len(trajectories)},
        "max_new_tokens": args.max_new_tokens,
        "num_truncated": sum(t["truncated"] for t in trajectories),
        "steps": {},
    }
    for step, path in checkpoints.items():
        policy = load_model(path, args.device)
        result["steps"][str(step)] = values = score(reference, policy, trajectories, args.device)
        del policy
        print(
            f"OOD_KL step={step} kl={values['kl_policy_to_ref']:.6f} prompts={values['num_trajectories']}", flush=True
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
