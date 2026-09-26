"""
anytool_agent/module/task_manager/rewards/tau2_process_reward_calculator.py
Tau-2 process reward calculator.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# -*- coding: utf-8 -*-

















import ast
import json
import os
import re
import zlib
from copy import deepcopy
from typing import Dict, List, Optional, Set, Tuple

from loguru import logger

from anytool_agent.client.env_client import EnvClient
from anytool_agent.module.agent_flow.reward_calculator import GraderResult, RewardCalculator
from anytool_agent.schema.task import Task
from anytool_agent.schema.trajectory import Trajectory

from . import grader_manager


# ─────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

TAU2_API_HIT_REWARD = 1.0
TAU2_EXECUTION_ERROR_PENALTY = -1.0
TAU2_WRITE_FIRST_ERROR_PENALTY = -0.3
TAU2_FORMAT_PENALTY = -2.0
TAU2_REPETITION_PENALTY = -2.0

WRITE_FUNC_NAMES = frozenset({
    # retail
    "exchange_delivered_order_items",
    "return_delivered_order_items",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "cancel_pending_order",
    # airline
    "book_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "cancel_reservation",
    "send_certificate",
    # common
    "transfer_to_human_agents",
})


TAU2_KNOWN_TOOL_NAMES = frozenset({
    "calculate", "cancel_pending_order", "exchange_delivered_order_items",
    "find_user_id_by_name_zip", "find_user_id_by_email", "get_order_details",
    "get_product_details", "get_item_details", "get_user_details",
    "list_all_product_types", "modify_pending_order_address",
    "modify_pending_order_items", "modify_pending_order_payment",
    "modify_user_address", "return_delivered_order_items",
    "transfer_to_human_agents",
    "book_reservation", "cancel_reservation", "get_reservation_details",
    "list_all_airports", "search_direct_flight", "search_onestop_flight",
    "send_certificate", "update_reservation_baggages",
    "update_reservation_flights", "update_reservation_passengers",
    "get_flight_status",
    "done",
})


def _is_write_func(fn_name: str) -> bool:
    return fn_name in WRITE_FUNC_NAMES


@grader_manager.reg("tau2_process")
class Tau2ProcessRewardCalculator(RewardCalculator):










    def __init__(
        self,
        task: Task,
        ngram_n: int = 3,
        ngram_threshold: float = 0.1,
        repetition_penalty: float = TAU2_REPETITION_PENALTY,
        format_penalty: float = TAU2_FORMAT_PENALTY,
    ):
        super().__init__(task)

        self.ngram_n = ngram_n
        self.ngram_threshold = ngram_threshold
        self.repetition_penalty = float(repetition_penalty)
        self.format_penalty = float(format_penalty)

        self.gt_calls: List[Tuple[str, Dict]] = []
        self._unmatched_gt: List[Tuple[str, Dict]] = []
        self.gt_functions: Set[str] = set()

        if task.ground_truth:
            self._load_gt_from_ground_truth(task.ground_truth)

        self._called_functions: Dict[str, int] = {}
        self._error_functions: Set[str] = set()

        self._step_api_rewards: List[float] = []
        self._step_rep_rewards: List[float] = []
        self._step_fmt_rewards: List[float] = []
        self._step_hit_gt_funcs: List[List[str]] = []

        self._history_actions: List[str] = []

        self._write_first_error_count = 0

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def _load_gt_from_ground_truth(self, ground_truth) -> None:






        if not ground_truth:
            return

        if isinstance(ground_truth, str):
            try:
                data = json.loads(ground_truth)
            except (json.JSONDecodeError, TypeError) as e:
                logger.debug(f"[Tau2Process] Could not parse ground_truth as JSON: {e}")
                return
        elif isinstance(ground_truth, list):
            data = ground_truth
        else:
            logger.debug(f"[Tau2Process] ground_truth is {type(ground_truth)}, skip")
            return

        if not isinstance(data, list):
            return

        for item in data:
            if not isinstance(item, dict):
                continue
            name = item.get("name", "")
            if not name:
                continue
            args = item.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    args = {}
            if not isinstance(args, dict):
                args = {}
            self.gt_calls.append((name, args))
            self.gt_functions.add(name)

        self._unmatched_gt = deepcopy(self.gt_calls)
        if self.gt_functions:
            logger.info(
                f"[Tau2Process] Loaded GT for task {getattr(self.task, 'task_id', '?')}: "
                f"{len(self.gt_calls)} calls, funcs={self.gt_functions}"
            )

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def _parse_tool_calls(self, action_content: str) -> List[Tuple[str, Dict]]:










        calls: List[Tuple[str, Dict]] = []
        if not action_content or not isinstance(action_content, str):
            return calls

        # Strip thinking blocks (both <thinking> and native think tokens)
        text = action_content
        text = re.sub(r'<thinking>.*?</thinking>', '', text, flags=re.DOTALL)
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)  # also strip <think> variant
        # Native Qwen3 think token (chr 151667) blocks are already handled by <thinking> regex above
        text = re.sub(r'/no_think\b', '', text)
        text = text.strip()

        # 1) Try direct JSON parse (single tool call)
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "name" in data:
                args = data.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (json.JSONDecodeError, TypeError):
                        args = {}
                if not isinstance(args, dict):
                    args = {}
                calls.append((data["name"], args))
                return calls
            if isinstance(data, list):
                for d in data:
                    if isinstance(d, dict) and "name" in d:
                        args = d.get("arguments", {})
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except (json.JSONDecodeError, TypeError):
                                args = {}
                        if not isinstance(args, dict):
                            args = {}
                        calls.append((d["name"], args))
                if calls:
                    return calls
        except (json.JSONDecodeError, TypeError):
            pass

        # 2) Functional call pattern: func_name(arg='val', arg2=val2)
        #    "passengers (Anya and Raj)" / "order (#W123)" / "50 (including tax)"
        func_pattern = r'(\w+)\s*\(([^)]*)\)'
        for match in re.finditer(func_pattern, text):
            fn_name = match.group(1).strip()
            if fn_name not in TAU2_KNOWN_TOOL_NAMES:
                continue
            if fn_name in ("done",):
                calls.append((fn_name, {}))
                continue
            args_str = match.group(2).strip()
            args = self._parse_functional_args(args_str)
            calls.append((fn_name, args))

        return calls

    def _parse_functional_args(self, args_str: str) -> Dict:
        """Parse keyword arguments from a functional call string."""
        if not args_str:
            return {}
        args: Dict[str, object] = {}
        # Simple split on commas (not robust for nested commas, but sufficient for GT matching)
        for part in args_str.split(","):
            part = part.strip()
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            k = k.strip()
            v = v.strip().strip("\"'")
            try:
                args[k] = json.loads(v) if v else ""
            except (json.JSONDecodeError, ValueError):
                args[k] = v
        return args

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def _check_execution_error(self, observation: str) -> bool:
        """Check if observation indicates a tool execution error.

        CRITICAL: τ² observations are str(Message) like:
          "{'role': 'user', 'content': 'tool: {json_result}'}"
          "{'role': 'user', 'content': 'user: hello I need help'}"
        Tool results have content starting with "tool:", user messages with
        "user:". We must extract the content field and ONLY flag tool-result
        errors, NOT user-simulator conversation (which may contain "not found"
        or "cannot" in natural speech).
        """
        if not observation:
            return False
        # Extract the actual content from the str(dict) observation
        content = observation
        # τ² wraps content in str(Message) -> "{'role': ..., 'content': '...'}"
        # Try to extract the content value
        import ast as _ast
        try:
            # observation may be str(dict); eval to get the dict, then extract content
            parsed = _ast.literal_eval(observation)
            if isinstance(parsed, dict) and "content" in parsed:
                content = str(parsed["content"])
        except (ValueError, SyntaxError):
            # fallback: regex extract
            m = re.search(r"'content':\s*'(.+?)(?:'\s*}\s*$)", observation, re.DOTALL)
            if m:
                content = m.group(1)
            # else: use raw observation string

        # Only check tool results (content prefixed with "tool:")
        if not content.startswith("tool:"):
            return False
        obs_lower = content.lower()
        # τ² tool errors typically contain "Error:" or similar
        error_patterns = [
            "error:",
            "exception",
            "traceback",
            "valueerror",
            "typeerror",
            "keyerror",
            "attributeerror",
        ]
        return any(p in obs_lower for p in error_patterns)

    def _check_repetition(self, action_content: str) -> bool:






        if not action_content or len(self._history_actions) < 1:
            return False

        # Parse current action's tool calls
        cur_calls = self._parse_tool_calls(action_content)
        if not cur_calls:
            # Plain text response: check for repeated text via n-gram
            def _ngrams(text: str, n: int) -> Set[Tuple]:
                tokens = text.split()
                if len(tokens) < n:
                    return set()
                return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}

            cur_ngrams = _ngrams(action_content, self.ngram_n)
            if not cur_ngrams:
                return False

            for prev in self._history_actions[-3:]:
                # Only compare against previous plain-text (non-tool) actions
                prev_calls = self._parse_tool_calls(prev)
                if prev_calls:
                    continue
                prev_ngrams = _ngrams(prev, self.ngram_n)
                if not prev_ngrams:
                    continue
                overlap = len(cur_ngrams & prev_ngrams)
                if prev_ngrams and overlap / len(prev_ngrams) >= self.ngram_threshold:
                    return True
            return False

        # Tool call: check if same (fn_name, args) was called before
        cur_set = set()
        for fn, args in cur_calls:
            args_key = json.dumps(args, sort_keys=True, ensure_ascii=False)
            cur_set.add((fn, args_key))

        if len(self._history_actions) >= 1:
            prev = self._history_actions[-1]
            prev_calls = self._parse_tool_calls(prev)
            for fn, args in prev_calls:
                args_key = json.dumps(args, sort_keys=True, ensure_ascii=False)
                if (fn, args_key) in cur_set:
                    return True
        return False

    def _has_valid_tool_call(self, action_content: str) -> bool:

        calls = self._parse_tool_calls(action_content)
        return len(calls) > 0

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def _args_match(self, agent_args: Dict, gt_args: Dict) -> bool:




        if not gt_args:
            return True
        for k, gt_val in gt_args.items():
            av = agent_args.get(k, object())
            if av is object():
                return False
            try:
                if not self._values_equal(av, gt_val):
                    return False
            except Exception:
                return False
        return True

    def _values_equal(self, av, gt_val) -> bool:

        if isinstance(gt_val, bool):
            return bool(av) == gt_val
        if isinstance(gt_val, (int, float)):
            try:
                return float(av) == float(gt_val)
            except (TypeError, ValueError):
                return str(av) == str(gt_val)
        if isinstance(gt_val, str):
            if isinstance(av, str):
                return av == gt_val
            return str(av) == str(gt_val)
        if isinstance(gt_val, (list, dict)):
            return json.dumps(av, sort_keys=True, ensure_ascii=False) == \
                   json.dumps(gt_val, sort_keys=True, ensure_ascii=False)
        return str(av) == str(gt_val)

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def calculate_step_reward(
        self, action_content: str, observation: str = ""
    ) -> Dict[str, float]:









        is_error = self._check_execution_error(observation)
        tool_calls = self._parse_tool_calls(action_content)
        tool_names = [fn for fn, _ in tool_calls]

        api_reward = 0.0
        hit_gt_funcs: List[str] = []

        if is_error:
            if tool_names:
                is_write_first = any(
                    _is_write_func(fn) and fn not in self._error_functions
                    for fn in tool_names
                )
            else:
                is_write_first = False

            if is_write_first:
                api_reward = TAU2_WRITE_FIRST_ERROR_PENALTY
                self._write_first_error_count += 1
            else:
                api_reward = TAU2_EXECUTION_ERROR_PENALTY

            for fn in tool_names:
                self._error_functions.add(fn)
                # [v13τ] Exec error escalation for τ²: -1.0, -1.3, -1.6, -2.0
                # Skip escalation for write-first errors (already lightly penalized at -0.3)
                call_count = self._called_functions.get(fn, 0) + 1
                if call_count > 1 and not is_write_first:
                    error_factor = min(call_count - 1, 3)
                    api_reward = max(-1.0 - (error_factor * 0.3), -2.0)
                self._called_functions[fn] = call_count

        elif tool_calls:
            step_reward = 0.0
            for fn_name, fn_args in tool_calls:
                hit_idx = -1
                for i, (gt_fn, gt_args) in enumerate(self._unmatched_gt):
                    if fn_name == gt_fn and self._args_match(fn_args, gt_args):
                        hit_idx = i
                        break
                if hit_idx >= 0:
                    step_reward = max(step_reward, TAU2_API_HIT_REWARD)
                    hit_gt_funcs.append(fn_name)
                    self._unmatched_gt.pop(hit_idx)
                self._called_functions[fn_name] = self._called_functions.get(fn_name, 0) + 1
            api_reward = step_reward

        rep_penalty = 0.0
        if self._check_repetition(action_content):
            rep_penalty = self.repetition_penalty

        fmt_penalty = 0.0
        looks_like_tool = (
            "{" in action_content and "}" in action_content
            and ("name" in action_content.lower() or "arguments" in action_content.lower())
        )
        if looks_like_tool and not self._has_valid_tool_call(action_content):
            fmt_penalty = self.format_penalty

        total = api_reward + rep_penalty + fmt_penalty

        self._step_api_rewards.append(api_reward)
        self._step_rep_rewards.append(rep_penalty)
        self._step_fmt_rewards.append(fmt_penalty)
        self._step_hit_gt_funcs.append(hit_gt_funcs)
        self._history_actions.append(action_content)

        logger.debug(
            f"[Tau2Process] step={len(self._step_api_rewards)}: "
            f"tools={tool_names}, error={is_error}, hit_gt={hit_gt_funcs}, "
            f"api={api_reward:.2f}, rep={rep_penalty:.2f}, fmt={fmt_penalty:.2f}"
        )

        return {
            "api_reward": api_reward,
            "repetition_penalty": rep_penalty,
            "format_penalty": fmt_penalty,
            "total_score": total,
        }

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def calculate_reward(self, trajectory: Trajectory, env: EnvClient, instance_id: str) -> GraderResult:




        try:
            score = env.evaluate(instance_id, params={"sparse": True})
            score = float(score or 0.0)
        except Exception as e:
            logger.error(f"[Tau2Process] env.evaluate failed for {instance_id}: {e}")
            score = 0.0

        return {
            "score": score,
            "reason": "τ²-bench env reward (terminal)",
            "step_api_rewards": list(self._step_api_rewards),
            "step_repetition_rewards": list(self._step_rep_rewards),
            "step_format_rewards": list(self._step_fmt_rewards),
            "metadata": {
                "hit_gt_apis": [list(h) for h in self._step_hit_gt_funcs],
                "unmatched_gt_remaining": len(self._unmatched_gt),
                "gt_call_count": len(self.gt_calls),
            },
        }
