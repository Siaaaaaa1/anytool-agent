"""
anytool_agent/module/task_manager/rewards/bfcl_reward_calculator.py
BFCL process reward calculator.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import ast
import json
import os
import re
import zlib
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from loguru import logger

from anytool_agent.client.env_client import EnvClient
from anytool_agent.module.agent_flow.reward_calculator import GraderResult, RewardCalculator
from anytool_agent.schema.task import Task
from anytool_agent.schema.trajectory import Trajectory

from . import grader_manager


# ─────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

BFCL_API_HIT_REWARD = 1.0
BFCL_EXECUTION_ERROR_PENALTY = -1.0
BFCL_WRITE_FIRST_ERROR_PENALTY = -0.3
BFCL_FORMAT_PENALTY = -2.0
BFCL_REPETITION_PENALTY = -2.0

WRITE_FUNC_PREFIXES = (
    "mv", "mkdir", "rm", "rmdir", "echo", "cp", "touch",  # filesystem
    "post_tweet", "comment", "retweet", "mention", "follow",  # twitter
    "send_message", "delete_message",  # message
    "create_ticket", "close_ticket", "resolve_ticket", "edit_ticket",  # ticket
    "place_order", "cancel_order", "fund_account", "make_transaction",  # trading
    "book_flight", "cancel_booking", "purchase_insurance",  # travel
    "lockDoors", "startEngine", "setHeadlights", "setCruiseControl",  # vehicle
    "activateParkingBrake", "fillFuelTank", "set_navigation",
)

READ_FUNC_PREFIXES = (
    "ls", "cat", "grep", "find", "diff", "wc", "tail", "sort", "du", "pwd",  # fs read
    "get_", "check_", "display", "list_", "search_",  # general read
    "posting_get_login_status", "trading_get_login_status",
    "ticket_get_login_status", "travel_get_login_status",
    "message_get_login_status", "message_login",
    "authenticate_twitter", "authenticate_travel", "trading_login", "ticket_login",
    "verify_traveler",
)


def _is_write_func(fn_name: str) -> bool:
    return any(fn_name.startswith(p) for p in WRITE_FUNC_PREFIXES)


def _is_read_func(fn_name: str) -> bool:
    return any(fn_name.startswith(p) for p in READ_FUNC_PREFIXES)


# ─────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

def _parse_gt_call(call_str: str) -> Optional[Tuple[str, Dict]]:








    if not call_str:
        return None
    call_str = call_str.strip()
    if not call_str:
        return None

    try:
        node = ast.parse(call_str, mode="eval").body
    except SyntaxError:
        fn = call_str.split("(")[0].strip()
        return (fn, {}) if fn else None

    if not isinstance(node, ast.Call):
        fn = call_str.split("(")[0].strip()
        return (fn, {}) if fn else None

    fn_name: Optional[str] = None
    f = node.func
    if isinstance(f, ast.Name):
        fn_name = f.id
    elif isinstance(f, ast.Attribute):
        fn_name = f.attr
    if not fn_name:
        fn = call_str.split("(")[0].strip()
        return (fn, {}) if fn else None

    args: Dict[str, object] = {}
    for i, a in enumerate(node.args):
        try:
            args[f"_pos{i}"] = ast.literal_eval(a)
        except Exception:
            args[f"_pos{i}"] = ast.unparse(a) if hasattr(ast, "unparse") else None
    for kw in node.keywords:
        if kw.arg is None:
            continue
        try:
            args[kw.arg] = ast.literal_eval(kw.value)
        except Exception:
            args[kw.arg] = ast.unparse(kw.value) if hasattr(ast, "unparse") else None
    return (fn_name, args)


# ─────────────────────────────────────────────────────────────────
# Grader
# ─────────────────────────────────────────────────────────────────

@grader_manager.reg("bfcl_process")
class BFCLProcessRewardCalculator(RewardCalculator):










    def __init__(
        self,
        task: Task,
        ngram_n: int = 3,
        ngram_threshold: float = 0.1,
        repetition_penalty: float = BFCL_REPETITION_PENALTY,
        format_penalty: float = BFCL_FORMAT_PENALTY,
    ):
        super().__init__(task)

        self.ngram_n = ngram_n
        self.ngram_threshold = ngram_threshold
        self.repetition_penalty = float(repetition_penalty)
        self.format_penalty = float(format_penalty)

        self.gt_functions: Set[str] = set()
        self.gt_by_turn: List[List[str]] = []

        # gt_calls_by_turn[t] = [(fn_name, args_dict), ...] for turn t
        self.gt_calls_by_turn: List[List[Tuple[str, Dict]]] = []
        self._current_turn: int = 0
        self._unmatched_gt_per_turn: List[List[Tuple[str, Dict]]] = []

        if task.ground_truth:
            self._load_gt_from_ground_truth_str(task.ground_truth)

        if not self.gt_functions:
            self._load_gt_from_possible_answer(task.task_id)

        self._unmatched_gt_per_turn = deepcopy(self.gt_calls_by_turn)

        self._called_functions: Dict[str, int] = {}  # func_name → call count
        self._error_functions: Set[str] = set()

        self._step_api_rewards: List[float] = []
        self._step_rep_rewards: List[float] = []
        self._step_fmt_rewards: List[float] = []
        self._step_hit_gt_funcs: List[List[str]] = []

        self._history_actions: List[str] = []

        self._write_first_error_count = 0

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def _load_gt_from_possible_answer(self, task_id: str):













        if not task_id:
            return

        answer_path = os.getenv("BFCL_ANSWER_PATH")
        if not answer_path or not Path(answer_path).exists():
            logger.warning(
                f"[BFCLProcess] BFCL_ANSWER_PATH not set or not found: {answer_path}"
            )
            return

        parts = task_id.rsplit("_", 1)
        category = parts[0] if len(parts) == 2 and parts[1].isdigit() else task_id

        for version in ["BFCL_v4", "BFCL_v3"]:
            answer_file = Path(answer_path) / f"{version}_{category}.json"
            if not answer_file.exists():
                continue
            try:
                with open(answer_file, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        data = json.loads(line)
                        if data.get("id") == task_id:
                            gt_turns = data.get("ground_truth", [])
                            self.gt_by_turn = gt_turns
                            for turn in gt_turns:
                                calls_this_turn: List[Tuple[str, Dict]] = []
                                for call_str in turn:
                                    fn_name = call_str.split("(")[0].strip()
                                    if fn_name:
                                        self.gt_functions.add(fn_name)
                                    parsed = _parse_gt_call(call_str)
                                    if parsed is not None:
                                        calls_this_turn.append(parsed)
                                self.gt_calls_by_turn.append(calls_this_turn)
                            logger.info(
                                f"[BFCLProcess] {task_id}: loaded {len(self.gt_functions)} GT functions, "
                                f"{sum(len(c) for c in self.gt_calls_by_turn)} parsed GT calls "
                                f"across {len(self.gt_calls_by_turn)} turns"
                            )
                            return
            except Exception as e:
                logger.warning(f"[BFCLProcess] Failed to load GT from {answer_file}: {e}")
                continue

        if not self.gt_functions:
            logger.warning(
                f"[BFCLProcess] {task_id}: GT not found in any possible_answer file"
            )

    def _load_gt_from_ground_truth_str(self, ground_truth: str):









        if not ground_truth:
            return
        try:
            data = json.loads(ground_truth)
            if isinstance(data, list):
                for turn in data:
                    if isinstance(turn, list):
                        self.gt_by_turn.append(turn)
                        calls_this_turn: List[Tuple[str, Dict]] = []
                        for call_str in turn:
                            fn_name = str(call_str).split("(")[0].strip()
                            if fn_name:
                                self.gt_functions.add(fn_name)
                            parsed = _parse_gt_call(str(call_str))
                            if parsed is not None:
                                calls_this_turn.append(parsed)
                        self.gt_calls_by_turn.append(calls_this_turn)
            if self.gt_functions:
                logger.info(
                    f"[BFCLProcess] Loaded GT from ground_truth field: {self.gt_functions}"
                )
        except (json.JSONDecodeError, TypeError) as e:
            logger.debug(f"[BFCLProcess] Could not parse ground_truth as JSON: {e}")

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def _parse_tool_calls(self, action_content: str) -> List[Tuple[str, Dict]]:
        """Extract (fn_name, args_dict) list from tool-call blocks."""
        calls: List[Tuple[str, Dict]] = []
        block_pattern = r'<tool_call>\s*(.*?)\s*</tool_call>'
        for match in re.finditer(block_pattern, action_content, re.DOTALL):
            block = match.group(1).strip()
            idx = 0
            while idx < len(block):
                while idx < len(block) and block[idx] in ' \t\n\r,':
                    idx += 1
                if idx >= len(block):
                    break
                try:
                    data, end = json.JSONDecoder().raw_decode(block, idx)
                    idx = end
                except json.JSONDecodeError:
                    break
                if not isinstance(data, dict):
                    continue
                fn_name = data.get("name", "")
                if fn_name:
                    raw_args = data.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            raw_args = json.loads(raw_args)
                        except (json.JSONDecodeError, TypeError):
                            raw_args = {}
                    if not isinstance(raw_args, dict):
                        raw_args = {}
                    calls.append((fn_name, raw_args))
        return calls

    def _parse_tool_call_names(self, action_content: str) -> List[str]:
        """Back-compat wrapper: return only function names."""
        return [fn for fn, _ in self._parse_tool_calls(action_content)]

    def _has_valid_tool_call(self, action_content: str) -> bool:

        block_pattern = r'<tool_call>\s*(.*?)\s*</tool_call>'
        for match in re.finditer(block_pattern, action_content, re.DOTALL):
            block = match.group(1).strip()
            idx = 0
            while idx < len(block):
                while idx < len(block) and block[idx] in ' \t\n\r,':
                    idx += 1
                if idx >= len(block):
                    break
                try:
                    data, end = json.JSONDecoder().raw_decode(block, idx)
                    idx = end
                except json.JSONDecodeError:
                    break
                if isinstance(data, dict) and "name" in data and "arguments" in data:
                    return True
        return False

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def _check_execution_error(self, observation: str) -> bool:

        if not observation:
            return False

        content_to_check = observation
        tr_match = re.search(r'<tool_response>\s*(.*?)\s*</tool_response>', observation, re.DOTALL)
        if tr_match:
            content_to_check = tr_match.group(1)

        try:
            if content_to_check.strip().startswith(("{", "[")):
                data = json.loads(content_to_check)
                if isinstance(data, dict) and "error" in data:
                    return True
        except json.JSONDecodeError:
            pass

        error_patterns = [
            r'"error":', r'Error during execution:', r'Error:.*No such',
            r'missing \d+ required positional argument',
            r'name .* is not defined',
            r'Permission denied',
        ]
        for pat in error_patterns:
            if re.search(pat, content_to_check, re.IGNORECASE):
                return True

        return False

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def _check_repetition(self, action_content: str) -> bool:

        if not action_content or len(action_content) < 50:
            return False
        tokens = action_content.split()
        if len(tokens) < self.ngram_n:
            return False
        ngrams = [tuple(tokens[i:i + self.ngram_n]) for i in range(len(tokens) - self.ngram_n + 1)]
        total = len(ngrams)
        if total == 0:
            return False
        unique = len(set(ngrams))
        diversity = unique / total
        return diversity < self.ngram_threshold

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def _args_match(self, agent_args: Dict, gt_args: Dict) -> bool:










        if not gt_args:
            return True
        for k, gt_val in gt_args.items():
            if k.startswith("_pos"):
                if not any(self._values_equal(av, gt_val) for av in agent_args.values()):
                    return False
                continue
            if isinstance(gt_val, str) and "$PREV_RESULT" in gt_val:
                continue
            av = agent_args.get(k, object())  # sentinel for missing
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
            return str(av) == gt_val
        if isinstance(gt_val, (list, dict)):
            return json.dumps(av, sort_keys=True, ensure_ascii=False) == \
                   json.dumps(gt_val, sort_keys=True, ensure_ascii=False)
        return str(av) == str(gt_val)

    def _is_new_turn_observation(self, observation: str) -> bool:







        if not observation:
            return False
        stripped = observation.lstrip()
        if stripped.startswith("<tool_response>"):
            return False
        if stripped.startswith("[CONVERSATION_COMPLETED]") or stripped.startswith("[ERROR]"):
            return False
        return True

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
                api_reward = BFCL_WRITE_FIRST_ERROR_PENALTY
                self._write_first_error_count += 1
            else:
                api_reward = BFCL_EXECUTION_ERROR_PENALTY

            for fn in tool_names:
                self._error_functions.add(fn)
                # [v13] Exec error escalation: -1.0, -1.5, -2.0, -2.5
                # Skip escalation for write-first errors (already lightly penalized at -0.3)
                call_count = self._called_functions.get(fn, 0) + 1
                if call_count > 1 and not is_write_first:
                    error_factor = min(call_count - 1, 3)
                    api_reward = max(-1.0 - (error_factor * 0.5), -2.5)
                self._called_functions[fn] = call_count

        elif tool_calls:
            cur_turn = (min(self._current_turn, len(self._unmatched_gt_per_turn) - 1)
                        if self._unmatched_gt_per_turn else -1)
            unmatched = (self._unmatched_gt_per_turn[cur_turn]
                         if 0 <= cur_turn < len(self._unmatched_gt_per_turn) else [])
            step_reward = 0.0
            for fn_name, fn_args in tool_calls:
                hit_idx = -1
                for i, (gt_fn, gt_args) in enumerate(unmatched):
                    if fn_name == gt_fn and self._args_match(fn_args, gt_args):
                        hit_idx = i
                        break
                if hit_idx >= 0:
                    step_reward = max(step_reward, BFCL_API_HIT_REWARD)
                    hit_gt_funcs.append(fn_name)
                    unmatched.pop(hit_idx)
                self._called_functions[fn_name] = self._called_functions.get(fn_name, 0) + 1
            api_reward = step_reward

        rep_penalty = 0.0
        if self._check_repetition(action_content):
            rep_penalty = self.repetition_penalty

        fmt_penalty = 0.0
        if "<tool_call>" in action_content and not self._has_valid_tool_call(action_content):
            fmt_penalty = self.format_penalty

        total = api_reward + rep_penalty + fmt_penalty

        self._step_api_rewards.append(api_reward)
        self._step_rep_rewards.append(rep_penalty)
        self._step_fmt_rewards.append(fmt_penalty)
        self._step_hit_gt_funcs.append(hit_gt_funcs)
        self._history_actions.append(action_content)

        if self._is_new_turn_observation(observation):
            self._current_turn += 1

        logger.debug(
            f"[BFCLProcess] step={len(self._step_api_rewards)}: "
            f"tools={tool_names}, error={is_error}, hit_gt={hit_gt_funcs}, "
            f"api={api_reward:.2f}, rep={rep_penalty:.2f}, fmt={fmt_penalty:.2f}, "
            f"turn={self._current_turn}"
        )

        return {
            "api_reward": api_reward,
            "repetition_penalty": rep_penalty,
            "format_penalty": fmt_penalty,
            "total_score": total,
        }

    def get_step_reward_lists(self) -> Dict[str, List[float]]:

        return {
            "step_api_rewards": list(self._step_api_rewards),
            "step_repetition_rewards": list(self._step_rep_rewards),
            "step_format_rewards": list(self._step_fmt_rewards),
        }

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def calculate_reward(
        self, trajectory: Trajectory, env: EnvClient, instance_id: str
    ) -> GraderResult:






        outcome_score = env.evaluate(instance_id, params={"sparse": True})
        outcome_score = float(outcome_score) if outcome_score is not None else 0.0

        hit_gt_union: Set[str] = set()
        for step_hits in self._step_hit_gt_funcs:
            hit_gt_union.update(step_hits)

        n = len(self._step_api_rewards)
        logger.info(
            f"[BFCLProcess] {getattr(self.task, 'task_id', '?')}: "
            f"outcome={outcome_score:.3f}, steps={n}, "
            f"gt_functions={self.gt_functions}, hit={hit_gt_union}"
        )

        return {
            "score": outcome_score,
            "reason": f"BFCL eval accuracy={outcome_score:.3f}, "
                      f"steps={n}, gt_hit={hit_gt_union}",
            "step_api_rewards": list(self._step_api_rewards),
            "step_repetition_rewards": list(self._step_rep_rewards),
            "step_format_rewards": list(self._step_fmt_rewards),
            "metadata": {
                "n_steps": n,
                "gt_functions_all": sorted(self.gt_functions),
                "hit_gt_functions": sorted(hit_gt_union),
                "hit_gt_apis": sorted(hit_gt_union),
                "gt_apis_all": sorted(self.gt_functions),
                "step_hit_gt_apis": [list(h) for h in self._step_hit_gt_funcs],
                "gt_calls_by_turn_len": [len(c) for c in self.gt_calls_by_turn],
                "turns_seen": self._current_turn,
            },
        }
