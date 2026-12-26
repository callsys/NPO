# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team. Adapted for verl async agentic RL.
"""Single-episode ALFWorld text environment wrapper for async AgentLoop workers.

Uses the official `alfworld` + `textworld` package (`AlfredTWEnv`) when installed,
loading a single specific gamefile per episode so that all `rollout.n=8` sibling
sessions for the same prompt play the exact same ALFWorld game deterministically.
"""

from __future__ import annotations

import glob
import os
import threading
from pathlib import Path
from typing import Any

_ALFWORLD_LOCK = threading.Lock()
# TextWorld's PDDL grammar parser (`textworld.envs.pddl.logic._PARSER`) is a
# non-thread-safe module-level TatSu singleton; serialize `reset()` per process.
_TEXTWORLD_PARSE_LOCK = threading.Lock()
_GAMEFILE_CACHE: dict[tuple[str, str], list[str]] = {}


def _resolve_alfworld_data_dir(data_dir: str | Path | None = None) -> Path:
    if data_dir:
        return Path(data_dir)
    env_dir = os.environ.get("ALFWORLD_DATA")
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "alfworld"


def list_alfworld_gamefiles(split: str = "train", data_dir: str | Path | None = None) -> list[str]:
    """Return sorted list of ALFWorld `.tw-pddl` game files for `train`, `valid_seen`, or `valid_unseen`."""
    root = _resolve_alfworld_data_dir(data_dir)
    key = (str(root.resolve()), split)
    with _ALFWORLD_LOCK:
        cached = _GAMEFILE_CACHE.get(key)
        if cached is not None:
            return cached
        split_dir = root / "json_2.1.1" / split
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"ALFWorld split directory not found: {split_dir}. "
                "Run `alfworld-download -f` (or set ALFWORLD_DATA) before launching."
            )
        files = sorted(glob.glob(str(split_dir / "**" / "game.tw-pddl"), recursive=True))
        if not files:
            raise FileNotFoundError(f"No game.tw-pddl files found under {split_dir}")
        _GAMEFILE_CACHE[key] = files
        return files


class ALFWorldTextEnv:
    """Single-episode TextWorld ALFWorld environment pinned to one gamefile."""

    def __init__(self, max_steps: int = 30, data_dir: str | Path | None = None) -> None:
        self.max_steps = max_steps
        self.data_dir = _resolve_alfworld_data_dir(data_dir)
        self._env = None
        self._admissible: list[str] = []
        self._steps: int = 0
        self._gamefile: str = ""

    def reset(self, gamefile: str) -> tuple[str, dict[str, Any]]:
        import textworld
        import textworld.gym
        from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos

        self.close()
        self._gamefile = gamefile
        self._steps = 0

        domain_path = str(self.data_dir / "logic" / "alfred.pddl")
        grammar_path = str(self.data_dir / "logic" / "alfred.twl2")
        if not os.path.isfile(domain_path) or not os.path.isfile(grammar_path):
            raise FileNotFoundError(
                f"ALFWorld logic files missing in {self.data_dir / 'logic'}. "
                "Run `alfworld-download -f` first."
            )

        request_infos = textworld.EnvInfos(
            won=True,
            admissible_commands=True,
            extras=["gamefile"],
        )
        wrappers = [
            AlfredDemangler(shuffle=False),
            AlfredInfos,
        ]
        with _TEXTWORLD_PARSE_LOCK:
            # Register a 1-game TextWorld gym env for this specific gamefile
            env_id = textworld.gym.register_games(
                [gamefile],
                request_infos,
                batch_size=1,
                asynchronous=False,
                max_episode_steps=self.max_steps,
                wrappers=wrappers,
            )
            self._env = textworld.gym.make(env_id)
            obs_list, infos = self._env.reset()
        obs = obs_list[0] if isinstance(obs_list, (list, tuple)) else str(obs_list)
        adm = infos.get("admissible_commands", [[]])
        self._admissible = list(adm[0]) if adm and isinstance(adm[0], (list, tuple)) else list(adm)
        return obs, {
            "admissible_commands": self._admissible,
            "won": False,
            "gamefile": gamefile,
        }

    def step(self, action: str) -> tuple[str, float, bool, dict[str, Any]]:
        assert self._env is not None, "Call reset() before step()"
        self._steps += 1
        with _TEXTWORLD_PARSE_LOCK:
            obs_list, _scores, dones, infos = self._env.step([action])
        obs = obs_list[0] if isinstance(obs_list, (list, tuple)) else str(obs_list)
        done = bool(dones[0]) if isinstance(dones, (list, tuple)) else bool(dones)
        won_raw = infos.get("won", [False])
        won = bool(won_raw[0]) if isinstance(won_raw, (list, tuple)) else bool(won_raw)
        adm = infos.get("admissible_commands", [[]])
        self._admissible = list(adm[0]) if adm and isinstance(adm[0], (list, tuple)) else list(adm)
        if self._steps >= self.max_steps:
            done = True
        reward = 1.0 if won else 0.0
        return obs, reward, done, {
            "admissible_commands": self._admissible,
            "won": won,
            "gamefile": self._gamefile,
        }

    def close(self) -> None:
        if self._env is not None:
            with _TEXTWORLD_PARSE_LOCK:
                try:
                    self._env.close()
                except Exception:
                    pass
                self._env = None
