# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Adapted for multi-environment (ALFWorld, Sokoban, WebShop) async agentic RL.
"""Multi-turn async AgentLoop for GiGPO environments (ALFWorld, Sokoban, WebShop).

Supports ALL verl-sc RL algorithms seamlessly in `separate_async` mode:
- GRPO, GSPO, BPO-paper, SC, TIS+SC, NPO and all BPO-v2/v3 variants.
- Aligns per-token `response_mask` (1 for assistant tokens, 0 for env/boundary tokens),
  `response_logprobs`, AND sampler top-k heads (`response_topk_ids`, `response_topk_log_probs`,
  `response_support_complete`) across multi-turn Continuous Token merges so that Score
  Centering and BPO-residual work identically to single-turn Countdown.
- Routes each dataset sample to its environment (`alfworld`, `sokoban`, `webshop`) via
  `extra_info["env_name"]` so a single async training run simultaneously trains on all
  three environments with per-environment validation metrics (`val-core/alfworld/...`,
  `val-core/sokoban/...`, `val-core/webshop/...`).
"""

from __future__ import annotations

import logging
import math
import os
from typing import Any
from uuid import uuid4

import numpy as np

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.utils.profiler import simple_timer
from verl.utils.rollout_trace import rollout_trace_op
from verl.workers.rollout.replica import TokenOutput

from integrations.azure.recipes.qwen3_35b_agentic_async.envs import (
    ALFWorldTextEnv,
    SokobanTextEnv,
    WebShopTextEnv,
    get_shared_webshop_catalog,
    list_alfworld_gamefiles,
)
from integrations.azure.recipes.qwen3_35b_agentic_async.prompts import (
    ALFWORLD_SYSTEM_PROMPT,
    SOKOBAN_SYSTEM_PROMPT,
    WEBSHOP_SYSTEM_PROMPT,
    format_alfworld_turn,
    format_sokoban_turn,
    format_webshop_turn,
    project_alfworld_action,
    project_sokoban_action,
    project_webshop_action,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _make_dummy_topk_rows(num_rows: int, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uniform dummy top-k rows for masked-out (response_mask == 0) env/boundary tokens."""
    if num_rows <= 0:
        return (
            np.empty((0, k), dtype=np.int32),
            np.empty((0, k), dtype=np.float32),
            np.empty((0,), dtype=np.bool_),
        )
    ids = np.broadcast_to(np.arange(k, dtype=np.int32), (num_rows, k)).copy()
    log_probs = np.full((num_rows, k), -math.log(k), dtype=np.float32)
    complete = np.ones((num_rows,), dtype=np.bool_)
    return ids, log_probs, complete


def align_topk_metadata(
    merge_result: Any,
    topk_ids: np.ndarray | None,
    topk_log_probs: np.ndarray | None,
    support_complete: np.ndarray | None,
    *,
    assistant_topk_ids: np.ndarray | None = None,
    assistant_topk_log_probs: np.ndarray | None = None,
    assistant_support_complete: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Apply Continuous Token `MergeResult` edits to per-response-token top-k arrays.

    Mirrors `ContinuousTokenBuilder.align_response_metadata` so that `len(topk_ids)`
    always equals `len(response_mask)`. Masked-out boundary/context tokens receive
    valid uniform dummy distributions (strictly unique token IDs, unit mass) so
    BPO/SC logits processors never fail validation on masked rows.
    """
    if topk_ids is None and assistant_topk_ids is None:
        return None, None, None

    k = int(assistant_topk_ids.shape[-1]) if assistant_topk_ids is not None else int(topk_ids.shape[-1])
    if topk_ids is None:
        cur_ids = np.empty((0, k), dtype=np.int32)
        cur_lp = np.empty((0, k), dtype=np.float32)
        cur_comp = np.empty((0,), dtype=np.bool_)
    else:
        cur_ids = topk_ids
        cur_lp = topk_log_probs
        cur_comp = support_complete

    removed = int(getattr(merge_result, "removed_prefix_token_count", 0) or 0)
    if removed:
        cur_ids = cur_ids[:-removed]
        cur_lp = cur_lp[:-removed]
        cur_comp = cur_comp[:-removed]

    parts_ids = [cur_ids]
    parts_lp = [cur_lp]
    parts_comp = [cur_comp]

    inserted = len(getattr(merge_result, "inserted_token_ids", []) or [])
    if inserted:
        d_ids, d_lp, d_comp = _make_dummy_topk_rows(inserted, k)
        parts_ids.append(d_ids)
        parts_lp.append(d_lp)
        parts_comp.append(d_comp)

    appended = int(getattr(merge_result, "appended_token_count", 0) or 0)
    kind = getattr(merge_result, "kind", "context")
    if kind == "assistant":
        if appended:
            if assistant_topk_ids is None or assistant_topk_log_probs is None:
                raise ValueError("assistant_topk_ids/log_probs required for assistant merge when topk is active")
            a_ids = np.asarray(assistant_topk_ids, dtype=np.int32)
            a_lp = np.asarray(assistant_topk_log_probs, dtype=np.float32)
            if len(a_ids) != appended:
                raise ValueError(
                    f"assistant_topk_ids length ({len(a_ids)}) != appended_token_count ({appended})"
                )
            if assistant_support_complete is None:
                a_comp = np.zeros((appended,), dtype=np.bool_)
            else:
                a_comp = np.asarray(assistant_support_complete, dtype=np.bool_)
            parts_ids.append(a_ids)
            parts_lp.append(a_lp)
            parts_comp.append(a_comp)
    elif kind == "context":
        if appended:
            d_ids, d_lp, d_comp = _make_dummy_topk_rows(appended, k)
            parts_ids.append(d_ids)
            parts_lp.append(d_lp)
            parts_comp.append(d_comp)
    else:
        raise ValueError(f"Unknown Continuous Token merge kind: {kind!r}")

    return (
        np.concatenate(parts_ids, axis=0),
        np.concatenate(parts_lp, axis=0),
        np.concatenate(parts_comp, axis=0),
    )


@register("gigpo_multi_env")
class GiGPOMultiEnvAgentLoop(AgentLoopBase):
    """Multi-turn async agent loop hosting ALFWorld, Sokoban, and WebShop."""

    merges_context_messages = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.prompt_length = int(self.rollout_config.prompt_length)
        self.response_length = int(self.rollout_config.response_length)
        self.max_total_len = self.prompt_length + self.response_length

        # Per-environment hyperparameters (configurable via env vars or rollout.multi_turn)
        self.alfworld_max_steps = int(os.environ.get("AGENTIC_ALFWORLD_MAX_STEPS", "15"))
        self.sokoban_max_steps = int(os.environ.get("AGENTIC_SOKOBAN_MAX_STEPS", "15"))
        self.webshop_max_steps = int(os.environ.get("AGENTIC_WEBSHOP_MAX_STEPS", "10"))
        self.max_tokens_per_turn = int(os.environ.get("AGENTIC_MAX_TOKENS_PER_TURN", "512"))
        self.sokoban_dim = int(os.environ.get("AGENTIC_SOKOBAN_DIM", "6"))
        self.sokoban_boxes = int(os.environ.get("AGENTIC_SOKOBAN_BOXES", "2"))
        self.webshop_subset = os.environ.get("AGENTIC_WEBSHOP_SUBSET", "10k")
        self.webshop_data_dir = os.environ.get("WEBSHOP_DATA_DIR", "/scratch/verl-rl/webshop_data")
        self.alfworld_data_dir = os.environ.get("ALFWORLD_DATA", "/scratch/verl-rl/alfworld_data")

    def _create_env_and_initial_messages(
        self, extra_info: dict[str, Any]
    ) -> tuple[str, Any, list[dict[str, str]], dict[str, Any], int]:
        """Instantiate the requested environment and build the initial [system, user] messages."""
        env_name = str(extra_info["env_name"]).lower()
        split = str(extra_info.get("split", "train"))

        if env_name == "alfworld":
            max_steps = int(extra_info.get("max_steps", self.alfworld_max_steps))
            gamefile = extra_info.get("gamefile")
            if not gamefile:
                gamefiles = list_alfworld_gamefiles(split=split, data_dir=self.alfworld_data_dir)
                game_idx = int(extra_info.get("task_seed", 0)) % len(gamefiles)
                gamefile = gamefiles[game_idx]
            env = ALFWorldTextEnv(max_steps=max_steps, data_dir=self.alfworld_data_dir)
            obs, info = env.reset(gamefile)
            user_msg = format_alfworld_turn(
                obs, info["admissible_commands"], step=0, max_steps=max_steps, is_initial=True
            )
            messages = [
                {"role": "system", "content": ALFWORLD_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            return env_name, env, messages, info, max_steps

        if env_name == "sokoban":
            max_steps = int(extra_info.get("max_steps", self.sokoban_max_steps))
            dim = int(extra_info.get("dim", self.sokoban_dim))
            num_boxes = int(extra_info.get("num_boxes", self.sokoban_boxes))
            seed = int(extra_info.get("task_seed", 0))
            env = SokobanTextEnv(dim_room=(dim, dim), num_boxes=num_boxes, max_steps=max_steps)
            obs, info = env.reset(seed=seed)
            user_msg = format_sokoban_turn(obs, step=0, max_steps=max_steps, is_initial=True)
            messages = [
                {"role": "system", "content": SOKOBAN_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            return env_name, env, messages, info, max_steps

        if env_name == "webshop":
            max_steps = int(extra_info.get("max_steps", self.webshop_max_steps))
            catalog = get_shared_webshop_catalog(self.webshop_data_dir, subset=self.webshop_subset)
            goal_idx = int(extra_info.get("task_seed", 0))
            env = WebShopTextEnv(catalog=catalog, max_steps=max_steps)
            obs, info = env.reset(goal_idx=goal_idx)
            user_msg = format_webshop_turn(
                info["task_description"],
                obs,
                info["available_actions"],
                step=0,
                max_steps=max_steps,
                is_initial=True,
            )
            messages = [
                {"role": "system", "content": WEBSHOP_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ]
            return env_name, env, messages, info, max_steps

        raise ValueError(f"Unsupported env_name: {env_name!r}; expected one of 'alfworld', 'sokoban', 'webshop'")

    def _step_env(
        self,
        env_name: str,
        env: Any,
        assistant_text: str,
        prev_info: dict[str, Any],
        step: int,
        max_steps: int,
    ) -> tuple[str, float, bool, dict[str, Any], bool]:
        """Project model text to an env action, step the env, and format next user message."""
        if env_name == "alfworld":
            action, valid = project_alfworld_action(assistant_text, prev_info.get("admissible_commands"))
            obs, reward, done, info = env.step(action)
            next_msg = format_alfworld_turn(
                obs, info["admissible_commands"], step=step, max_steps=max_steps, is_initial=False
            )
            return next_msg, float(reward), bool(done), info, bool(valid)

        if env_name == "sokoban":
            action, valid = project_sokoban_action(assistant_text)
            obs, reward, done, info = env.step(action)
            next_msg = format_sokoban_turn(obs, step=step, max_steps=max_steps, is_initial=False)
            return next_msg, float(reward), bool(done), info, bool(valid)

        if env_name == "webshop":
            action, valid = project_webshop_action(assistant_text)
            obs, reward, done, info = env.step(action)
            next_msg = format_webshop_turn(
                info["task_description"],
                obs,
                info["available_actions"],
                step=step,
                max_steps=max_steps,
                is_initial=False,
            )
            return next_msg, float(reward), bool(done), info, bool(valid)

        raise ValueError(f"Unsupported env_name: {env_name!r}")

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput:
        priority = int(priority)
        extra_info = dict(kwargs.get("extra_info") or {})
        is_validate = bool(kwargs.get("validate", False))

        # 1. Create and reset environment in executor (avoid blocking asyncio loop)
        env_name, env, messages, env_info, max_steps = await self.loop.run_in_executor(
            None, lambda: self._create_env_and_initial_messages(extra_info)
        )

        metrics: dict[str, Any] = {}
        request_id = f"det-{priority}" if getattr(self.rollout_config, "full_determinism", False) else uuid4().hex

        try:
            # 2. Build initial prompt tokens via Continuous Token builder
            runtime_token_ids = await self.ct_build_initial_tokens(messages)
            initial_prompt_len = len(runtime_token_ids)

            response_mask: list[int] = []
            response_logprobs: list[float] | None = None
            topk_ids: np.ndarray | None = None
            topk_log_probs: np.ndarray | None = None
            support_complete: np.ndarray | None = None
            extra_fields: dict[str, Any] = {}

            assistant_turns = 0
            user_turns = 0
            valid_actions = 0
            won = False
            task_score = 0.0
            final_reward = 0.0

            # 3. Multi-turn interaction loop
            for step_idx in range(1, max_steps + 1):
                remaining_resp = self.response_length - len(response_mask)
                remaining_ctx = self.max_total_len - len(runtime_token_ids)
                turn_budget = min(self.max_tokens_per_turn, remaining_resp, remaining_ctx)
                if turn_budget <= 0:
                    break

                turn_params = dict(sampling_params)
                turn_params["max_tokens"] = turn_budget
                # For deterministic stochastic validation across algorithms, derive per-turn seed
                if "seed" in turn_params and turn_params["seed"] is not None:
                    turn_params["seed"] = int(turn_params["seed"]) + step_idx * 10007

                with simple_timer("generate_sequences", metrics):
                    gen_out: TokenOutput = await self.server_manager.generate(
                        request_id=f"{request_id}-t{step_idx}",
                        prompt_ids=runtime_token_ids,
                        sampling_params=turn_params,
                        priority=priority,
                        validate=is_validate,
                        submit_seq=kwargs.get("submit_seq", None),
                        prompt_global_steps=kwargs.get("global_steps", None),
                    )

                if metrics.get("num_preempted") is None:
                    metrics["num_preempted"] = gen_out.num_preempted if gen_out.num_preempted is not None else -1
                else:
                    metrics["num_preempted"] += gen_out.num_preempted if gen_out.num_preempted is not None else 0

                # Track min/max model weight version across all turns for async staleness control
                if not extra_fields:
                    for k_ef, v_ef in gen_out.extra_fields.items():
                        if k_ef not in ("response_topk_ids", "response_topk_log_probs", "response_support_complete"):
                            extra_fields[k_ef] = v_ef
                else:
                    if gen_out.extra_fields.get("max_global_steps") is not None:
                        extra_fields["max_global_steps"] = gen_out.extra_fields["max_global_steps"]
                    if (
                        extra_fields.get("min_global_steps") is None
                        and gen_out.extra_fields.get("min_global_steps") is not None
                    ):
                        extra_fields["min_global_steps"] = gen_out.extra_fields["min_global_steps"]

                assistant_turns += 1
                gen_token_ids = list(gen_out.token_ids)
                gen_logprobs = list(gen_out.log_probs) if gen_out.log_probs else None
                if gen_logprobs is not None and response_logprobs is None:
                    response_logprobs = [0.0] * len(response_mask)

                merge_res, response_mask, response_logprobs = await self.ct_merge_assistant_token(
                    runtime_token_ids,
                    gen_token_ids,
                    response_mask,
                    response_logprobs,
                    assistant_logprobs=gen_logprobs,
                )
                runtime_token_ids = merge_res.token_ids

                # Align top-k sampler heads if present (for SC / TIS+SC / NPO / BPO)
                a_topk_ids = gen_out.extra_fields.get("response_topk_ids")
                a_topk_lp = gen_out.extra_fields.get("response_topk_log_probs")
                a_topk_comp = gen_out.extra_fields.get("response_support_complete")
                if a_topk_ids is not None or topk_ids is not None:
                    topk_ids, topk_log_probs, support_complete = align_topk_metadata(
                        merge_res,
                        topk_ids,
                        topk_log_probs,
                        support_complete,
                        assistant_topk_ids=a_topk_ids,
                        assistant_topk_log_probs=a_topk_lp,
                        assistant_support_complete=a_topk_comp,
                    )

                # Decode assistant turn and step the environment
                assistant_text = self.tokenizer.decode(gen_token_ids, skip_special_tokens=True)
                with simple_timer("tool_calls", metrics):
                    next_user_msg, step_reward, done, env_info, action_valid = await self.loop.run_in_executor(
                        None,
                        lambda txt=assistant_text, info=env_info, st=step_idx: self._step_env(
                            env_name, env, txt, info, st, max_steps
                        ),
                    )
                if action_valid:
                    valid_actions += 1
                won = bool(env_info.get("won", False))
                task_score = float(env_info.get("task_score", 1.0 if won else 0.0))
                final_reward = 1.0 if won else 0.0

                if done or len(response_mask) >= self.response_length or step_idx >= max_steps:
                    break

                # Append assistant + environment feedback messages and merge via Continuous Token
                prev_messages = list(messages)
                messages.append({"role": "assistant", "content": assistant_text})
                messages.append({"role": "user", "content": next_user_msg})

                ctx_merge, new_mask, new_lp = await self.ct_merge_context_msg(
                    prev_messages,
                    messages,
                    runtime_token_ids,
                    response_mask,
                    response_logprobs,
                )
                if len(new_mask) >= self.response_length or len(ctx_merge.token_ids) >= self.max_total_len:
                    break

                runtime_token_ids = ctx_merge.token_ids
                response_mask = new_mask
                response_logprobs = new_lp
                user_turns += 1

                if topk_ids is not None:
                    topk_ids, topk_log_probs, support_complete = align_topk_metadata(
                        ctx_merge,
                        topk_ids,
                        topk_log_probs,
                        support_complete,
                    )
        finally:
            if hasattr(env, "close"):
                try:
                    await self.loop.run_in_executor(None, env.close)
                except Exception:
                    pass

        # 4. Slice final prompt / response and attach reward + diagnostics
        if response_mask:
            resp_len = min(len(response_mask), self.response_length)
            prompt_ids = runtime_token_ids[: len(runtime_token_ids) - len(response_mask)]
            response_ids = runtime_token_ids[len(runtime_token_ids) - len(response_mask) :][:resp_len]
            response_mask = response_mask[:resp_len]
            if response_logprobs is not None:
                response_logprobs = response_logprobs[:resp_len]
            if topk_ids is not None:
                extra_fields["allow_multiturn_topk"] = True
                extra_fields["response_topk_ids"] = topk_ids[:resp_len]
                extra_fields["response_topk_log_probs"] = topk_log_probs[:resp_len]
                extra_fields["response_support_complete"] = support_complete[:resp_len]
        else:
            prompt_ids = runtime_token_ids[:initial_prompt_len]
            response_ids = [self.tokenizer.eos_token_id or 0]
            response_mask = [0]
            if response_logprobs is not None:
                response_logprobs = [0.0]

        valid_ratio = (valid_actions / assistant_turns) if assistant_turns > 0 else 0.0
        extra_fields["reward_extra_info"] = {
            "acc": 1.0 if won else 0.0,
            "task_score": task_score,
            "valid_action_ratio": valid_ratio,
            "env_steps": float(assistant_turns),
        }
        extra_fields.setdefault("turn_scores", [])
        extra_fields.setdefault("tool_rewards", [])

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=response_logprobs,
            reward_score=final_reward,
            num_turns=user_turns + assistant_turns + 1,
            metrics=metrics,
            extra_fields=extra_fields,
        )
