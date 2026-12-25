# Copyright 2025 Bytedance Ltd. and/or its affiliates
"""Generate balanced multi-environment (ALFWorld, Sokoban, WebShop) train/eval parquet datasets."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Any

import pandas as pd

from integrations.azure.recipes.qwen3_35b_agentic_async.envs import (
    download_webshop_data,
    get_shared_webshop_catalog,
    list_alfworld_gamefiles,
)


def _make_record(
    *,
    env_name: str,
    split: str,
    index: int,
    task_seed: int,
    max_steps: int,
    gamefile: str | None = None,
    sokoban_dim: int = 6,
    sokoban_boxes: int = 2,
) -> dict[str, Any]:
    extra_info: dict[str, Any] = {
        "env_name": env_name,
        "split": split,
        "task_seed": int(task_seed),
        "max_steps": int(max_steps),
        "index": int(index),
    }
    if env_name == "alfworld" and gamefile is not None:
        extra_info["gamefile"] = gamefile
    elif env_name == "sokoban":
        extra_info["dim"] = int(sokoban_dim)
        extra_info["num_boxes"] = int(sokoban_boxes)

    # Placeholder prompt (actual initial observation is generated deterministically in AgentLoop
    # from extra_info so all rollout.n=8 siblings share the exact same environment instance).
    return {
        "data_source": env_name,
        "agent_name": "gigpo_multi_env",
        "prompt": [{"role": "user", "content": f"[{env_name}:{split}:{task_seed}]"}],
        "ability": "agentic",
        "reward_model": {"style": "rule", "ground_truth": ""},
        "extra_info": extra_info,
    }


def generate_datasets(
    output_dir: str | Path,
    *,
    envs: list[str],
    train_size: int = 60000,
    eval_per_env: int = 128,
    eval_alfworld: int | None = None,
    eval_sokoban: int | None = None,
    eval_webshop: int | None = None,
    seed: int = 0,
    alfworld_data_dir: str | None = None,
    webshop_data_dir: str | None = None,
    webshop_subset: str = "10k",
    alfworld_max_steps: int = 50,
    sokoban_max_steps: int = 15,
    webshop_max_steps: int = 15,
    sokoban_dim: int = 6,
    sokoban_boxes: int = 2,
) -> tuple[Path, Path]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Prepare environment pools
    alf_train_files: list[str] = []
    alf_eval_files: list[str] = []
    if "alfworld" in envs:
        alf_train_files = list_alfworld_gamefiles(split="train", data_dir=alfworld_data_dir)
        try:
            alf_eval_files = list_alfworld_gamefiles(split="valid_unseen", data_dir=alfworld_data_dir)
        except FileNotFoundError:
            alf_eval_files = list_alfworld_gamefiles(split="valid_seen", data_dir=alfworld_data_dir)

    ws_train_idxs: list[int] = []
    ws_eval_idxs: list[int] = []
    if "webshop" in envs:
        ws_dir = webshop_data_dir or os.environ.get("WEBSHOP_DATA_DIR", "/scratch/verl-rl/webshop_data")
        download_webshop_data(ws_dir, subset=webshop_subset)
        catalog = get_shared_webshop_catalog(ws_dir, subset=webshop_subset)
        n_goals = len(catalog.goals)
        if n_goals < 2:
            raise RuntimeError(f"WebShop catalog has too few goals ({n_goals})")
        n_eval_pool = min(500, max(1, n_goals // 5))
        ws_eval_idxs = list(range(n_eval_pool))
        ws_train_idxs = list(range(n_eval_pool, n_goals))

    # Build balanced training dataset (interleaved/shuffled across environments)
    train_records: list[dict[str, Any]] = []
    for i in range(train_size):
        env_name = envs[i % len(envs)]
        if env_name == "alfworld":
            gf = alf_train_files[rng.randrange(len(alf_train_files))]
            train_records.append(
                _make_record(
                    env_name="alfworld",
                    split="train",
                    index=i,
                    task_seed=i,
                    max_steps=alfworld_max_steps,
                    gamefile=gf,
                )
            )
        elif env_name == "sokoban":
            # Train seeds in [0, 2^20)
            s_seed = rng.randrange(0, 1 << 20)
            train_records.append(
                _make_record(
                    env_name="sokoban",
                    split="train",
                    index=i,
                    task_seed=s_seed,
                    max_steps=sokoban_max_steps,
                    sokoban_dim=sokoban_dim,
                    sokoban_boxes=sokoban_boxes,
                )
            )
        elif env_name == "webshop":
            g_idx = ws_train_idxs[rng.randrange(len(ws_train_idxs))]
            train_records.append(
                _make_record(
                    env_name="webshop",
                    split="train",
                    index=i,
                    task_seed=g_idx,
                    max_steps=webshop_max_steps,
                )
            )
        else:
            raise ValueError(f"Unknown env: {env_name!r}")

    rng.shuffle(train_records)
    for idx, rec in enumerate(train_records):
        rec["extra_info"]["index"] = idx

    # Build held-out eval dataset: per-env overrides allow exact GiGPO alignment
    # (ALFWorld=128, Sokoban=128, WebShop=256 => 512 total eval tasks).
    per_env_counts = {
        "alfworld": eval_alfworld if eval_alfworld is not None else eval_per_env,
        "sokoban": eval_sokoban if eval_sokoban is not None else eval_per_env,
        "webshop": eval_webshop if eval_webshop is not None else eval_per_env,
    }
    eval_records: list[dict[str, Any]] = []
    eval_idx = 0
    for env_name in envs:
        n_eval = int(per_env_counts.get(env_name, eval_per_env))
        for j in range(n_eval):
            if env_name == "alfworld":
                gf = alf_eval_files[j % len(alf_eval_files)]
                eval_records.append(
                    _make_record(
                        env_name="alfworld",
                        split="valid_unseen",
                        index=eval_idx,
                        task_seed=j,
                        max_steps=alfworld_max_steps,
                        gamefile=gf,
                    )
                )
            elif env_name == "sokoban":
                # Disjoint eval seeds starting at 10_000_000
                eval_records.append(
                    _make_record(
                        env_name="sokoban",
                        split="eval",
                        index=eval_idx,
                        task_seed=10_000_000 + j,
                        max_steps=sokoban_max_steps,
                        sokoban_dim=sokoban_dim,
                        sokoban_boxes=sokoban_boxes,
                    )
                )
            elif env_name == "webshop":
                g_idx = ws_eval_idxs[j % len(ws_eval_idxs)]
                eval_records.append(
                    _make_record(
                        env_name="webshop",
                        split="eval",
                        index=eval_idx,
                        task_seed=g_idx,
                        max_steps=webshop_max_steps,
                    )
                )
            eval_idx += 1

    train_path = out_path / "train.parquet"
    eval_path = out_path / "eval.parquet"
    pd.DataFrame(train_records).to_parquet(train_path, index=False)
    pd.DataFrame(eval_records).to_parquet(eval_path, index=False)
    counts_str = ", ".join(f"{e}={per_env_counts.get(e, eval_per_env)}" for e in envs)
    print(
        f"Generated agentic multi-env datasets in {out_path}: "
        f"envs={envs}, train={len(train_records)}, eval={len(eval_records)} ({counts_str})",
        flush=True,
    )
    return train_path, eval_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare multi-env agentic RL parquet datasets.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--envs", default="alfworld,sokoban,webshop")
    parser.add_argument("--train-size", type=int, default=60000)
    parser.add_argument("--eval-per-env", type=int, default=128)
    parser.add_argument("--eval-alfworld", type=int, default=None)
    parser.add_argument("--eval-sokoban", type=int, default=None)
    parser.add_argument("--eval-webshop", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--alfworld-data-dir", default=os.environ.get("ALFWORLD_DATA", "/scratch/verl-rl/alfworld_data"))
    parser.add_argument("--webshop-data-dir", default=os.environ.get("WEBSHOP_DATA_DIR", "/scratch/verl-rl/webshop_data"))
    parser.add_argument("--webshop-subset", default=os.environ.get("AGENTIC_WEBSHOP_SUBSET", "10k"))
    parser.add_argument("--alfworld-max-steps", type=int, default=int(os.environ.get("AGENTIC_ALFWORLD_MAX_STEPS", "50")))
    parser.add_argument("--sokoban-max-steps", type=int, default=int(os.environ.get("AGENTIC_SOKOBAN_MAX_STEPS", "15")))
    parser.add_argument("--webshop-max-steps", type=int, default=int(os.environ.get("AGENTIC_WEBSHOP_MAX_STEPS", "15")))
    parser.add_argument("--sokoban-dim", type=int, default=int(os.environ.get("AGENTIC_SOKOBAN_DIM", "6")))
    parser.add_argument("--sokoban-boxes", type=int, default=int(os.environ.get("AGENTIC_SOKOBAN_BOXES", "2")))
    args = parser.parse_args()

    envs = [e.strip().lower() for e in args.envs.split(",") if e.strip()]
    generate_datasets(
        args.output_dir,
        envs=envs,
        train_size=args.train_size,
        eval_per_env=args.eval_per_env,
        eval_alfworld=args.eval_alfworld,
        eval_sokoban=args.eval_sokoban,
        eval_webshop=args.eval_webshop,
        seed=args.seed,
        alfworld_data_dir=args.alfworld_data_dir,
        webshop_data_dir=args.webshop_data_dir,
        webshop_subset=args.webshop_subset,
        alfworld_max_steps=args.alfworld_max_steps,
        sokoban_max_steps=args.sokoban_max_steps,
        webshop_max_steps=args.webshop_max_steps,
        sokoban_dim=args.sokoban_dim,
        sokoban_boxes=args.sokoban_boxes,
    )


if __name__ == "__main__":
    main()
