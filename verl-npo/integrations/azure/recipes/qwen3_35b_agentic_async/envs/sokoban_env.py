# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team. Adapted for pure-Python3.12 async RL.
"""Lightweight, zero-external-gym-dependency Sokoban text environment.

Matches verl-agent's GiGPO SokobanEnv semantics:
- Grid symbols: '#' (wall), '_' (floor), 'O' (target), '√' (box on target),
  'X' (box), 'P' (player), 'S' (player on target).
- Actions: 0=invalid/still, 1=up, 2=down, 3=left, 4=right.
- Room generation via reverse-playing from solved state (guaranteed solvable,
  deterministic per seed).
- Episode reward: +1.0 on win (all boxes on targets), 0.0 otherwise.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

# Cell encodings matching verl-agent / gym-sokoban
WALL = 0
FLOOR = 1
TARGET = 2
BOX_ON_TARGET = 3
BOX = 4
PLAYER = 5
PLAYER_ON_TARGET = 6

GRID_LOOKUP = {
    WALL: " # ",
    FLOOR: " _ ",
    TARGET: " O ",
    BOX_ON_TARGET: " √ ",
    BOX: " X ",
    PLAYER: " P ",
    PLAYER_ON_TARGET: " S ",
}

# Action IDs matching verl-agent SokobanEnv (1..4)
ACTION_DELTAS = {
    1: (-1, 0),  # up
    2: (1, 0),   # down
    3: (0, -1),  # left
    4: (0, 1),   # right
}


def _generate_room(
    rng: random.Random,
    dim: tuple[int, int] = (6, 6),
    num_boxes: int = 2,
    num_pull_steps: int = 25,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a guaranteed-solvable Sokoban room via reverse-playing.

    Returns:
        room_fixed: (H, W) array with WALL(0), FLOOR(1), TARGET(2).
        room_state: (H, W) array with WALL(0), FLOOR(1), TARGET(2),
            BOX_ON_TARGET(3), BOX(4), PLAYER(5).
    """
    h, w = dim
    if h < 5 or w < 5:
        raise ValueError(f"Sokoban room dim must be at least (5, 5), got {dim}")

    for _attempt in range(64):
        room_fixed = np.zeros((h, w), dtype=np.int32)
        # Carve an interior open area with a few optional internal walls
        room_fixed[1 : h - 1, 1 : w - 1] = FLOOR

        # Randomly place 0..2 interior wall blocks while keeping connectivity
        interior_cells = [(r, c) for r in range(1, h - 1) for c in range(1, w - 1)]
        num_extra_walls = rng.randint(0, max(0, (h - 2) * (w - 2) // 6))
        candidates = list(interior_cells)
        rng.shuffle(candidates)
        placed_walls = 0
        for r, c in candidates:
            if placed_walls >= num_extra_walls:
                break
            room_fixed[r, c] = WALL
            if _is_connected(room_fixed) and np.sum(room_fixed == FLOOR) >= num_boxes + 3:
                placed_walls += 1
            else:
                room_fixed[r, c] = FLOOR

        floor_cells = [(r, c) for r in range(1, h - 1) for c in range(1, w - 1) if room_fixed[r, c] == FLOOR]
        if len(floor_cells) < num_boxes + 2:
            continue

        # Place targets & boxes (starting from solved state) + player
        chosen = rng.sample(floor_cells, num_boxes + 1)
        targets = chosen[:num_boxes]
        player_pos = chosen[num_boxes]

        for r, c in targets:
            room_fixed[r, c] = TARGET

        boxes = set(targets)
        # Reverse play: pull boxes away from targets so every state is solvable
        dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        moved_boxes = 0
        for _ in range(num_pull_steps):
            pr, pc = player_pos
            # Collect possible reverse moves: either walk or pull an adjacent box
            pull_moves = []
            walk_moves = []
            for dr, dc in dirs:
                nr, nc = pr + dr, pc + dc
                if room_fixed[nr, nc] == WALL or (nr, nc) in boxes:
                    continue
                walk_moves.append((nr, nc))
                # Can we pull a box sitting behind the player at (pr - dr, pc - dc)?
                br, bc = pr - dr, pc - dc
                if (br, bc) in boxes:
                    pull_moves.append(((nr, nc), (br, bc), (pr, pc)))

            if pull_moves and rng.random() < 0.7:
                new_p, old_b, new_b = rng.choice(pull_moves)
                boxes.remove(old_b)
                boxes.add(new_b)
                player_pos = new_p
                moved_boxes += 1
            elif walk_moves:
                player_pos = rng.choice(walk_moves)
            else:
                break

        # Reject trivially solved initial boards
        if boxes == set(targets) or moved_boxes == 0:
            continue

        # Add 1-2 random player steps so player isn't always glued to a box
        for _ in range(rng.randint(0, 2)):
            pr, pc = player_pos
            neighbors = [
                (pr + dr, pc + dc)
                for dr, dc in dirs
                if room_fixed[pr + dr, pc + dc] != WALL and (pr + dr, pc + dc) not in boxes
            ]
            if not neighbors:
                break
            player_pos = rng.choice(neighbors)

        room_state = room_fixed.copy()
        for br, bc in boxes:
            room_state[br, bc] = BOX_ON_TARGET if room_fixed[br, bc] == TARGET else BOX
        room_state[player_pos[0], player_pos[1]] = PLAYER
        return room_fixed, room_state

    raise RuntimeError(f"Failed to generate a solvable Sokoban room for dim={dim}, num_boxes={num_boxes}")


def _is_connected(room_fixed: np.ndarray) -> bool:
    floors = np.argwhere(room_fixed != WALL)
    if len(floors) == 0:
        return False
    start = tuple(int(x) for x in floors[0])
    visited = {start}
    stack = [start]
    h, w = room_fixed.shape
    while stack:
        r, c = stack.pop()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and room_fixed[nr, nc] != WALL and (nr, nc) not in visited:
                visited.add((nr, nc))
                stack.append((nr, nc))
    return len(visited) == len(floors)


@dataclass
class SokobanTextEnv:
    """Single-instance text-mode Sokoban environment."""

    dim_room: tuple[int, int] = (6, 6)
    num_boxes: int = 2
    max_steps: int = 15
    num_pull_steps: int = 25

    def __post_init__(self) -> None:
        self.room_fixed: np.ndarray | None = None
        self.room_state: np.ndarray | None = None
        self.player_pos: tuple[int, int] = (1, 1)
        self.steps: int = 0
        self.boxes_on_target: int = 0

    def reset(self, seed: int) -> tuple[str, dict]:
        rng = random.Random(int(seed))
        self.room_fixed, self.room_state = _generate_room(
            rng,
            dim=self.dim_room,
            num_boxes=self.num_boxes,
            num_pull_steps=self.num_pull_steps,
        )
        pos = np.argwhere(self.room_state == PLAYER)[0]
        self.player_pos = (int(pos[0]), int(pos[1]))
        self.steps = 0
        self.boxes_on_target = int(np.sum(self.room_state == BOX_ON_TARGET))
        return self.render_text(), {"won": False, "boxes_on_target": self.boxes_on_target}

    def step(self, action: int) -> tuple[str, float, bool, dict]:
        assert self.room_fixed is not None and self.room_state is not None
        self.steps += 1
        effective = False
        if action in ACTION_DELTAS:
            dr, dc = ACTION_DELTAS[action]
            pr, pc = self.player_pos
            nr, nc = pr + dr, pc + dc
            target_cell = int(self.room_state[nr, nc])
            if target_cell in (FLOOR, TARGET):
                self.room_state[pr, pc] = self.room_fixed[pr, pc]
                self.room_state[nr, nc] = PLAYER
                self.player_pos = (nr, nc)
                effective = True
            elif target_cell in (BOX, BOX_ON_TARGET):
                br, bc = nr + dr, nc + dc
                behind_cell = int(self.room_state[br, bc])
                if behind_cell in (FLOOR, TARGET):
                    self.room_state[br, bc] = BOX_ON_TARGET if self.room_fixed[br, bc] == TARGET else BOX
                    self.room_state[pr, pc] = self.room_fixed[pr, pc]
                    self.room_state[nr, nc] = PLAYER
                    self.player_pos = (nr, nc)
                    effective = True

        self.boxes_on_target = int(np.sum(self.room_state == BOX_ON_TARGET))
        won = self.boxes_on_target == self.num_boxes
        done = won or (self.steps >= self.max_steps)
        reward = 1.0 if won else 0.0
        return (
            self.render_text(),
            reward,
            done,
            {"won": won, "action_is_effective": effective, "boxes_on_target": self.boxes_on_target},
        )

    def render_text(self) -> str:
        assert self.room_fixed is not None and self.room_state is not None
        display = np.where((self.room_state == PLAYER) & (self.room_fixed == TARGET), PLAYER_ON_TARGET, self.room_state)
        rows = ["".join(GRID_LOOKUP[int(cell)] for cell in row).rstrip() for row in display]
        return "\n".join(rows)
