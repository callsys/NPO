# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team. Adapted for verl async agentic RL.
"""GiGPO multi-environment (ALFWorld, Sokoban, WebShop) prompt templates & action projections."""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Prompt Templates (aligned with verl-agent / GiGPO text-mode prompts)
# ---------------------------------------------------------------------------

ALFWORLD_SYSTEM_PROMPT = (
    "You are an expert agent operating in the ALFRED Embodied Environment.\n"
    "At each turn, you receive your current observation and the list of admissible actions.\n"
    "You should reason step-by-step about the current situation, then choose ONE admissible action "
    "and present it inside <action>...</action> tags (for example: <action>go to desk 1</action>)."
)

SOKOBAN_SYSTEM_PROMPT = (
    "You are an expert agent operating in the Sokoban environment.\n\n"
    "# Symbols and Their Meaning\n"
    "- Walls (`#`): Block movement. You cannot move through or push boxes into walls.\n"
    "- Floor (`_`): Open spaces where you can walk and move boxes.\n"
    "- Targets (`O`): Spots where boxes need to go.\n"
    "- Boxes (`X`): Boxes you need to push onto targets.\n"
    "- Player (`P`): You!\n"
    "- Box on Target (`√`): A box already on a target.\n"
    "- Player on Target (`S`): You standing on a target.\n\n"
    "# Goal & Rules\n"
    "Push all boxes (`X`) onto the target spots (`O`). You can only push boxes, never pull them. "
    "Avoid pushing boxes into corners or dead ends.\n"
    "Your admissible actions are [\"up\", \"down\", \"left\", \"right\"].\n"
    "At each turn, reason step-by-step and output ONE action inside <action>...</action> tags "
    "(for example: <action>up</action>)."
)

WEBSHOP_SYSTEM_PROMPT = (
    "You are an expert autonomous agent operating in the WebShop e-commerce environment.\n"
    "At each turn, you receive the current page observation and the list of admissible actions.\n"
    "Admissible actions have the format `search[your query]` (when a search bar is available) "
    "or `click[button/option text]`.\n"
    "Reason step-by-step about which action best advances the shopping goal, then output ONE "
    "action inside <action>...</action> tags (for example: <action>search[red running shoes]</action> "
    "or <action>click[buy now]</action>)."
)


def format_alfworld_turn(
    observation: str,
    admissible_actions: list[str],
    step: int,
    max_steps: int,
    *,
    is_initial: bool = False,
) -> str:
    filtered = [a for a in admissible_actions if a != "help"]
    actions_str = ", ".join(f"'{a}'" for a in filtered)
    header = "Initial observation" if is_initial else f"Step {step}/{max_steps} observation"
    return (
        f"{header}:\n{observation}\n\n"
        f"Admissible actions: [{actions_str}]\n\n"
        "Choose one admissible action inside <action>...</action> tags."
    )


def format_sokoban_turn(
    observation: str,
    step: int,
    max_steps: int,
    *,
    is_initial: bool = False,
) -> str:
    header = "Initial grid" if is_initial else f"Step {step}/{max_steps} grid"
    return (
        f"{header}:\n{observation}\n"
        'Admissible actions: ["up", "down", "left", "right"]\n'
        "Choose one action inside <action>...</action> tags."
    )


def format_webshop_turn(
    task_description: str,
    observation: str,
    available_actions: dict,
    step: int,
    max_steps: int,
    *,
    is_initial: bool = False,
) -> str:
    avail_list: list[str] = []
    if available_actions.get("has_search_bar", False):
        avail_list.append("search[<your query>]")
    for clickable in available_actions.get("clickables", []):
        avail_list.append(f"click[{clickable}]")
    avail_str = ", ".join(f"'{a}'" for a in avail_list)
    if is_initial:
        return (
            f"Shopping task: {task_description}\n\n"
            f"Current page observation:\n{observation}\n\n"
            f"Admissible actions: [{avail_str}]\n\n"
            "Choose one action inside <action>...</action> tags."
        )
    return (
        f"Step {step}/{max_steps} page observation:\n{observation}\n\n"
        f"Admissible actions: [{avail_str}]\n\n"
        "Choose one action inside <action>...</action> tags."
    )


# ---------------------------------------------------------------------------
# Action Projections (strip reasoning / extract last <action>...</action>)
# ---------------------------------------------------------------------------

_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.IGNORECASE | re.DOTALL)
_THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def _extract_action_tag(text: str) -> tuple[str | None, bool]:
    """Extract the final <action>...</action> payload (after </think> if present).

    Works identically whether Qwen3.6 thinking mode (`<think>...</think>`) is
    enabled or disabled, without penalizing the chat-template-injected `<think>`
    opening tag that sits in the prompt prefix.
    """
    search_region = text
    think_matches = list(_THINK_CLOSE_RE.finditer(text))
    if think_matches:
        search_region = text[think_matches[-1].end() :]
    matches = list(_ACTION_RE.finditer(search_region))
    if not matches:
        # Fallback: search whole response in case model placed <action> without </think>
        matches = list(_ACTION_RE.finditer(text))
    if not matches:
        return None, False
    extracted = matches[-1].group(1).strip()
    if not extracted:
        return None, False
    return extracted, True


def project_alfworld_action(response_text: str, admissible_actions: list[str] | None = None) -> tuple[str, bool]:
    """Extract an ALFWorld command from model output."""
    extracted, found = _extract_action_tag(response_text)
    if not found or extracted is None:
        return response_text.strip()[-30:].lower(), False
    cmd = extracted.lower().strip()
    # Strip accidental surrounding quotes from template listing `'go to desk 1'`
    if len(cmd) >= 2 and cmd[0] == cmd[-1] and cmd[0] in ("'", '"'):
        cmd = cmd[1:-1].strip()
    if admissible_actions:
        lower_map = {a.lower(): a for a in admissible_actions}
        if cmd in lower_map:
            return lower_map[cmd], True
    return cmd, True


SOKOBAN_ACTION_MAP = {
    "up": 1,
    "down": 2,
    "left": 3,
    "right": 4,
    "still": 0,
}


def project_sokoban_action(response_text: str) -> tuple[int, bool]:
    """Extract a Sokoban discrete action id (1=Up, 2=Down, 3=Left, 4=Right, 0=Invalid)."""
    extracted, found = _extract_action_tag(response_text)
    if not found or extracted is None:
        return 0, False
    cmd = extracted.lower().strip()
    if len(cmd) >= 2 and cmd[0] == cmd[-1] and cmd[0] in ("'", '"'):
        cmd = cmd[1:-1].strip()
    if cmd in SOKOBAN_ACTION_MAP:
        act = SOKOBAN_ACTION_MAP[cmd]
        return act, act != 0
    for name, act_id in SOKOBAN_ACTION_MAP.items():
        if name != "still" and name in cmd:
            return act_id, True
    return 0, False


def project_webshop_action(response_text: str) -> tuple[str, bool]:
    """Extract a WebShop action (`search[...]` or `click[...]`) from model output."""
    extracted, found = _extract_action_tag(response_text)
    if not found or extracted is None:
        return response_text.strip()[-30:].lower(), False
    cmd = extracted.strip()
    if len(cmd) >= 2 and cmd[0] == cmd[-1] and cmd[0] in ("'", '"'):
        cmd = cmd[1:-1].strip()
    cmd_lower = cmd.lower()
    if cmd_lower.startswith("search[") or cmd_lower.startswith("click["):
        return cmd_lower, True
    return cmd_lower, False
