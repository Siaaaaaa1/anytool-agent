"""
anytool_agent/module/task_manager/strategies/bfcl/__init__.py
Module: __init__.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
import os
import random
import re as _re
import sys
import time
import threading
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

from loguru import logger
from omegaconf import DictConfig, OmegaConf

from anytool_agent.module.task_manager.base import LlmClient
from anytool_agent.module.task_manager.strategies import TaskExploreStrategy
from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.schema.trajectory import Trajectory
from anytool_agent.module.env_manager.env_worker import EnvWorker, TrajExpConfig
from anytool_agent.module.task_manager.agent_flow import ModifiedAgentFlow
from anytool_agent.module.task_manager.rewards.env_grader import EnvGrader
from anytool_agent.client.llm_client import DashScopeClient

from .prompts import (
    SINGLE_CLASS_WEIGHTS,
    SINGLE_CLASS_WEIGHTS_BROAD,
    MULTI_CLASS_COMBINATIONS,
    TRAVEL_FOCUS_SINGLE_WEIGHTS,
    TRAVEL_FOCUS_MULTI_COMBINATIONS,
    GFS_FOCUS_SINGLE_WEIGHTS,
    GFS_FOCUS_MULTI_COMBINATIONS,
    VEHICLE_FOCUS_SINGLE_WEIGHTS,
    VEHICLE_FOCUS_MULTI_COMBINATIONS,
    MATH_FOCUS_SINGLE_WEIGHTS,
    MATH_FOCUS_MULTI_COMBINATIONS,
    TWITTER_FOCUS_SINGLE_WEIGHTS,
    TWITTER_FOCUS_MULTI_COMBINATIONS,
    MESSAGE_FOCUS_SINGLE_WEIGHTS,
    MESSAGE_FOCUS_MULTI_COMBINATIONS,
    TICKET_FOCUS_SINGLE_WEIGHTS,
    TICKET_FOCUS_MULTI_COMBINATIONS,
    build_generator_prompt,
    build_official_bfcl_few_shot_block,
    build_rewriter_prompt,
    build_variant_prompt_section,
    parse_generator_response,
    parse_rewriter_response,
    sample_target_turns,
    sample_variant_type,
    VARIANT_TYPES,
)
from .gt_extractor import extract_bfcl_gt_from_history
from .few_shot_loader import BFCLFewShotLoader
from .config_generator import (
    sample_initial_config,
    refine_config_with_llm,
    sample_harvested_config,
)


def _ensure_bfcl_eval_path() -> Optional[str]:
    """
    Ensure bfcl_eval is importable in the current process.

    BFCL env service runs in a separate process/conda env and sets PYTHONPATH
    there, but TaskRunner also imports bfcl_eval for generated-GT replay
    validation. Add the local Gorilla checkout explicitly here.
    """
    candidates = [
        Path(__file__).resolve().parents[5]
        / "env_service"
        / "environments"
        / "bfcl"
        / "gorilla-main"
        / "berkeley-function-call-leaderboard",
    ]
    if os.environ.get("GORILLA_PATH"):
        candidates.append(Path(os.environ["GORILLA_PATH"]))
    for path in candidates:
        if path.exists() and (path / "bfcl_eval").exists():
            path_str = str(path)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            return path_str
    return None


def _resolve_prev_result(call_str: str, prev_results: List[str]) -> str:
    """Replace $PREV_RESULT placeholders in a function call string with actual values.

    Handles both quoted ($PREV_RESULT inside quotes) and unquoted patterns.
    prev_results: ordered list of string results from prior calls in the same replay.

    Smart matching: infers desired key from the parameter name containing $PREV_RESULT,
    then searches ALL prior results (newest first) for a result that contains that key.
    Falls back to most recent non-error result.
    """
    if "$PREV_RESULT" not in call_str and "$COMPUTE(" not in call_str:
        return call_str

    KNOWN_KEYS = ("booking_id", "order_id", "ticket_id", "zipcode",
                  "airport_code", "id", "result")
    NUMERIC_KEYS = ("price", "cost", "amount", "balance", "exchange_rate",
                    "travel_cost", "insurance_cost", "current_price",
                    "stock_price", "new_balance", "rate")

    import re as _re

    _STATUS_WORDS = ("successfully", "has been", "updated", "created", "deleted",
                     "removed", "closed", "resolved", "sent", "posted", "added",
                     "completed", "failed", "error", "not found", "invalid")

    def _is_status_sentence(v) -> bool:

        if not isinstance(v, str):
            return False
        s = v.strip()
        if " " not in s:
            return False
        low = s.lower()
        return any(w in low for w in _STATUS_WORDS)

    def _lookup_numeric(key):

        for r in reversed(prev_results):
            if not r or "Error during execution" in r:
                continue
            try:
                parsed = json.loads(r)
            except (json.JSONDecodeError, TypeError):
                continue
            if isinstance(parsed, dict) and key in parsed:
                v = parsed[key]
                try:
                    return float(v)
                except (ValueError, TypeError):
                    return None
        return None

    def _safe_arith(expr: str):

        if not _re.fullmatch(r'[\d\s.+\-*/()]+', expr):
            return None
        try:
            val = eval(expr, {"__builtins__": {}}, {})
            return float(val)
        except Exception:
            return None

    if "$COMPUTE(" in call_str:
        def _compute_repl(m):
            expr = m.group(1)
            def _pr_repl(mm):
                v = _lookup_numeric(mm.group(1))
                return repr(v) if v is not None else "None"
            expr_resolved = _re.sub(r'\$PREV_RESULT\.(\w+)', _pr_repl, expr)
            val = _safe_arith(expr_resolved)
            if val is None:
                return m.group(0)
            return str(int(val)) if val == int(val) else str(val)
        call_str = _re.sub(r'\$COMPUTE\(([^)]*)\)', _compute_repl, call_str)
        if "$PREV_RESULT" not in call_str:
            return call_str

    # Infer desired key from parameter name: e.g. booking_id='$PREV_RESULT' → 'booking_id'
    import re as _re
    desired_key = None
    m_explicit = _re.search(r'\$PREV_RESULT\.(\w+)', call_str)
    if m_explicit:
        desired_key = m_explicit.group(1)
    else:
        m_param = _re.search(r'(\w+)\s*=\s*[\'"]?\$PREV_RESULT[\'"]?', call_str)
        if m_param:
            param_name = m_param.group(1)
            if param_name in KNOWN_KEYS or param_name in NUMERIC_KEYS:
                desired_key = param_name

    def _extract_value(result_str: str, key: str = None) -> str | None:
        """Try to extract `key` from result_str, or best scalar value."""
        if not result_str or "Error during execution" in result_str:
            return None
        try:
            parsed = json.loads(result_str)
            if isinstance(parsed, dict):
                if key and key in parsed:
                    return str(parsed[key])
                for k in KNOWN_KEYS:
                    if k in parsed:
                        return str(parsed[k])
                for k in NUMERIC_KEYS:
                    if k in parsed:
                        return str(parsed[k])
                vals = [v for v in parsed.values()
                        if isinstance(v, (str, int, float)) and v != ""
                        and not _is_status_sentence(v)]
                if vals:
                    return str(vals[0])
            elif isinstance(parsed, (str, int, float)):
                if _is_status_sentence(parsed):
                    return None
                return str(parsed)
        except (json.JSONDecodeError, TypeError):
            stripped = result_str.strip("'\"")
            return None if _is_status_sentence(stripped) else stripped
        return None

    # Search newest-first for a result that has the desired key
    replacement = None
    if desired_key:
        for r in reversed(prev_results):
            if not r or "Error during execution" in r:
                continue
            try:
                parsed = json.loads(r)
                if isinstance(parsed, dict) and desired_key in parsed:
                    cand = str(parsed[desired_key])
                    if _is_status_sentence(cand):
                        continue
                    replacement = cand
                    break
            except (json.JSONDecodeError, TypeError):
                pass

    # Fallback: newest non-error result
    if replacement is None:
        for r in reversed(prev_results):
            val = _extract_value(r, desired_key)
            if val is not None:
                replacement = val
                break

    if replacement is None:
        return call_str

    # Determine if replacement should be treated as a numeric literal.
    # booking_id is a string type in TravelAPI (even though its value looks numeric).
    # order_id/ticket_id are int types in TradingBot/TicketAPI.
    STRING_ID_PARAMS = ("booking_id", "card_id", "access_token", "insurance_id",
                        "transaction_id", "receiver_id")
    is_numeric = False
    param_is_string_type = (desired_key in STRING_ID_PARAMS) if desired_key else False
    if desired_key in NUMERIC_KEYS:
        is_numeric = True
    elif not param_is_string_type:
        try:
            int(replacement)
            is_numeric = True
        except (ValueError, TypeError):
            try:
                float(replacement)
                is_numeric = True
            except (ValueError, TypeError):
                pass

    def _replacer(m):
        q_open, q_close = m.group(1), m.group(2)
        if is_numeric:
            return replacement
        elif q_open:
            return f"{q_open}{replacement}{q_close or q_open}"
        else:
            return repr(replacement)

    call_str = _re.sub(r"(['\"])?\$PREV_RESULT(?:\.\w+)?(['\"])?", _replacer, call_str)
    return call_str


def _normalize_py_literals(call_str: str) -> str:





    if not call_str or not isinstance(call_str, str):
        return call_str

    parts = []
    buf = []
    in_str = False
    quote = ""
    esc = False
    for ch in call_str:
        if in_str:
            buf.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                in_str = False
                parts.append(("str", "".join(buf))); buf = []
        else:
            if ch in ("'", '"'):
                if buf:
                    parts.append(("code", "".join(buf))); buf = []
                buf.append(ch); in_str = True; quote = ch
            else:
                buf.append(ch)
    if buf:
        parts.append(("str" if in_str else "code", "".join(buf)))

    def _fix(seg):
        seg = _re.sub(r'(?<=[=\[\(,\s])false(?=[\s,\)\]\}]|$)', 'False', seg)
        seg = _re.sub(r'(?<=[=\[\(,\s])true(?=[\s,\)\]\}]|$)', 'True', seg)
        seg = _re.sub(r'(?<=[=\[\(,\s])null(?=[\s,\)\]\}]|$)', 'None', seg)
        return seg

    return "".join(_fix(s) if kind == "code" else s for kind, s in parts)


def _normalize_etc_literals(expected_tool_calls):

    if not expected_tool_calls:
        return expected_tool_calls
    out = []
    for turn in expected_tool_calls:
        if isinstance(turn, list):
            out.append([_normalize_py_literals(c) if isinstance(c, str) else c for c in turn])
        else:
            out.append(turn)
    return out


def _resolve_expected_tool_calls(
    expected_tool_calls: List[List[str]],
    initial_config: dict,
    involved_classes: List[str],
    task_id: str,
) -> Tuple[bool, str, List[List[str]]]:
    """Resolve $PREV_RESULT placeholders in expected_tool_calls by sequential replay.

    Returns (ok, reason, resolved_gt_turns).
    If replay fails, returns (False, reason, []).
    """
    if not expected_tool_calls:
        return False, "empty_expected_tool_calls", []

    has_prev_result = any(
        "$PREV_RESULT" in c for turn in expected_tool_calls for c in turn
    )
    if not has_prev_result:
        # No placeholders — validate by direct replay
        return True, "no_placeholders", expected_tool_calls

    try:
        import copy as _copy
        _ensure_bfcl_eval_path()
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
            execute_multi_turn_func_call,
        )
    except Exception as exc:
        return False, f"import_error={exc}", []

    # Sequential replay: execute call by call, resolving $PREV_RESULT as we go
    resolved_turns: List[List[str]] = []
    all_results: List[str] = []

    # We need to build the environment once and execute calls one by one.
    # execute_multi_turn_func_call handles instance caching via globals(),
    # so we call it per-call with a consistent model_name+test_entry_id.
    replay_tag = f"{task_id}_resolve_{uuid.uuid4().hex[:8]}"
    import copy as _copy

    for turn_idx, turn_calls in enumerate(expected_tool_calls):
        resolved_turn = []
        for call_str in turn_calls:
            resolved_call = _resolve_prev_result(call_str, all_results)
            resolved_turn.append(resolved_call)

            # Execute this single call
            try:
                results, _ = execute_multi_turn_func_call(
                    func_call_list=[resolved_call],
                    initial_config=_copy.deepcopy(initial_config),
                    involved_classes=involved_classes,
                    model_name=replay_tag,
                    test_entry_id=task_id,
                    long_context=False,
                    is_evaL_run=True,
                )
                result_str = results[0] if results else ""
            except Exception as exc:
                result_str = f"Error during execution: {exc}"

            all_results.append(result_str)

        resolved_turns.append(resolved_turn)

    # Check for errors in execution
    errors = [r for r in all_results if "Error during execution" in r]
    # Also catch GT chain failures: book_flight/place_order returned false status,
    # causing downstream calls to use invalid IDs like 'False'
    chain_failures = [
        r for r in all_results
        if any(kw in str(r) for kw in (
            '"booking_status": false', '"booking_status":false',
            '"cancel_status": false', '"cancel_status":false',
            "Booking not found", "Balance is less than budget limit",
        ))
    ]
    if errors or chain_failures:
        all_errs = errors + chain_failures
        return False, f"resolve_errors={[str(e)[:120] for e in all_errs[:2]]}", []

    _STATUS_RE = _re.compile(
        r"\b\w*id\s*=\s*['\"][^'\"]*\b(?:has been|successfully|updated|created|"
        r"deleted|removed|closed|resolved|posted)\b[^'\"]*['\"]",
        _re.IGNORECASE,
    )
    for turn in resolved_turns:
        for c in turn:
            if _STATUS_RE.search(c):
                return False, f"status_sentence_as_id={c[:120]}", []

    return True, "ok", resolved_turns


# ─────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

BFCL_EXPLORE_SYSTEM_PROMPT = """# Role and Mission

You are an **Intelligent API Agent** with strong analytical capabilities.
Your mission is to **solve specific multi-turn tasks** using the provided function tools.

---

## Task Context

You are operating in a simulated environment with the following characteristics:
- File system operations (navigate, read, write, search, compare files)
- API services (messaging, social media, trading, travel booking, etc.)
- All data and state changes are tracked in the simulated environment

---

## Core Principles

1. **Read the available tools carefully** — they are provided in the system prompt via <tools> tags
2. **Call functions step by step** — analyze the result before making the next call
3. **Complete all turns** — each user message starts a new interaction turn; respond to each one
4. **Handle errors gracefully** — if a function fails, try an alternative approach

---

## Output Format

For each function call, use this format:
<tool_call>
{"name": "function_name", "arguments": {"param1": "value1", "param2": "value2"}}
</tool_call>

You can make multiple function calls per turn if needed.

---

## Important Notes

- Always use the exact function names and parameter names as shown in <tools>
- The state from previous turns persists — what you did in turn 0 affects turn 1
- If you need to navigate to a directory first, do so before operating on files

---

## Current Assignment

The user's multi-turn instructions for this sandbox episode are given verbatim below. Complete every turn using the tools.

[USER_QUESTION]
"""


class BFCLExploreStrategy(TaskExploreStrategy):







    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def __init__(
        self,
        tokenizer,
        config: DictConfig,
        llm_client: Optional[LlmClient] = None,
        **kwargs,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.config = config

        if llm_client is not None:
            self.llm_client = llm_client
        else:
            model_name = config.get("task_manager", {}).get("llm_client", "qwen3-max")
            self.llm_client = DashScopeClient(model_name=model_name)

        gen_output_dir = os.environ.get("GEN_OUTPUT_DIR", ".")
        self.generated_tasks_path = os.environ.get("BFCL_GEN_DATA_PATH") or os.path.join(
            gen_output_dir, "bfcl_generated_tasks.jsonl"
        )

        self.api_knowledge = {}
        if os.environ.get("BFCL_BROAD_COVERAGE", "0") == "1":
            self.active_apps = set(SINGLE_CLASS_WEIGHTS_BROAD.keys())
        else:
            self.active_apps = set(SINGLE_CLASS_WEIGHTS.keys())

        self._gorilla_path = self._find_gorilla_path()
        self._func_docs_cache: Dict[str, List[Dict]] = {}  # class_name → func_docs

        self._write_lock = threading.Lock()
        self._single_counter = 0
        self._multi_counter = 0
        self._single_lock = threading.Lock()
        self._multi_lock = threading.Lock()

        # Variant few-shot loader (lazy, only used in e2e mode)
        self._few_shot_loader: Optional[BFCLFewShotLoader] = None

    def _find_gorilla_path(self) -> Optional[str]:

        path = _ensure_bfcl_eval_path()
        if path:
            logger.info(f"[BFCL] Using gorilla path: {path}")
            return path
        logger.warning("[BFCL] gorilla path not found, function docs unavailable")
        return None

    def _load_func_docs(self, class_names: List[str]) -> List[Dict]:

        if not self._gorilla_path:
            return []

        func_doc_dir = os.path.join(
            self._gorilla_path, "bfcl_eval", "data", "multi_turn_func_doc"
        )
        if not os.path.exists(func_doc_dir):
            logger.warning(f"[BFCL] func_doc_dir not found: {func_doc_dir}")
            return []

        # mapping: class name → file name
        CLASS_FILE_MAP = {
            "GorillaFileSystem": "gorilla_file_system.json",
            "VehicleControlAPI": "vehicle_control.json",
            "TradingBot": "trading_bot.json",
            "TravelAPI": "travel_booking.json",
            "MessageAPI": "message_api.json",
            "TwitterAPI": "posting_api.json",
            "TicketAPI": "ticket_api.json",
            "MathAPI": "math_api.json",
        }

        all_docs = []
        for cls in class_names:
            if cls in self._func_docs_cache:
                all_docs.extend(self._func_docs_cache[cls])
                continue
            fname = CLASS_FILE_MAP.get(cls)
            if not fname:
                continue
            fpath = os.path.join(func_doc_dir, fname)
            if not os.path.exists(fpath):
                continue
            docs = []
            with open(fpath, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        docs.append(json.loads(line))
            self._func_docs_cache[cls] = docs
            all_docs.extend(docs)

        return all_docs

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def sample_single_class(self) -> str:








        if os.environ.get("BFCL_FOCUS_TRAVEL", "0") == "1":
            W = TRAVEL_FOCUS_SINGLE_WEIGHTS
        elif os.environ.get("BFCL_FOCUS_GFS", "0") == "1":
            W = GFS_FOCUS_SINGLE_WEIGHTS
        elif os.environ.get("BFCL_FOCUS_VEHICLE", "0") == "1":
            W = VEHICLE_FOCUS_SINGLE_WEIGHTS
        elif os.environ.get("BFCL_FOCUS_MATH", "0") == "1":
            W = MATH_FOCUS_SINGLE_WEIGHTS
        elif os.environ.get("BFCL_FOCUS_TWITTER", "0") == "1":
            W = TWITTER_FOCUS_SINGLE_WEIGHTS
        elif os.environ.get("BFCL_FOCUS_MESSAGE", "0") == "1":
            W = MESSAGE_FOCUS_SINGLE_WEIGHTS
        elif os.environ.get("BFCL_FOCUS_TICKET", "0") == "1":
            W = TICKET_FOCUS_SINGLE_WEIGHTS
        elif os.environ.get("BFCL_BROAD_COVERAGE", "0") == "1":
            broad_frac = float(os.environ.get("BFCL_BROAD_SINGLE_FRAC", "0.25"))
            if random.random() < broad_frac:
                W = SINGLE_CLASS_WEIGHTS_BROAD
            else:
                W = SINGLE_CLASS_WEIGHTS
        else:
            W = SINGLE_CLASS_WEIGHTS
        classes = list(W.keys())
        weights = [W[c] for c in classes]
        return random.choices(classes, weights=weights, k=1)[0]

    def sample_multi_class_combination(self) -> List[str]:

        if os.environ.get("BFCL_FOCUS_TRAVEL", "0") == "1":
            combos_weights = TRAVEL_FOCUS_MULTI_COMBINATIONS
        elif os.environ.get("BFCL_FOCUS_GFS", "0") == "1":
            combos_weights = GFS_FOCUS_MULTI_COMBINATIONS
        elif os.environ.get("BFCL_FOCUS_VEHICLE", "0") == "1":
            combos_weights = VEHICLE_FOCUS_MULTI_COMBINATIONS
        elif os.environ.get("BFCL_FOCUS_MATH", "0") == "1":
            combos_weights = MATH_FOCUS_MULTI_COMBINATIONS
        elif os.environ.get("BFCL_FOCUS_TWITTER", "0") == "1":
            combos_weights = TWITTER_FOCUS_MULTI_COMBINATIONS
        elif os.environ.get("BFCL_FOCUS_MESSAGE", "0") == "1":
            combos_weights = MESSAGE_FOCUS_MULTI_COMBINATIONS
        elif os.environ.get("BFCL_FOCUS_TICKET", "0") == "1":
            combos_weights = TICKET_FOCUS_MULTI_COMBINATIONS
        else:
            combos_weights = MULTI_CLASS_COMBINATIONS
        combos = [c for c, _ in combos_weights]
        weights = [w for _, w in combos_weights]
        return random.choices(combos, weights=weights, k=1)[0]

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _subsample_func_docs(func_docs: List[Dict]) -> List[Dict]:

        if len(func_docs) <= 20:
            return func_docs
        k = max(20, int(len(func_docs) * random.uniform(0.6, 0.8)))
        return random.sample(func_docs, k)

    def _generate_task_for_classes(
        self, class_names: List[str], task_type: str, idx: int,
        target_turns: Optional[int] = None,
        variant_type: Optional[str] = None,
    ) -> List[Task]:









        func_docs = self._load_func_docs(class_names)
        if not func_docs:
            logger.warning(f"[BFCL] No function docs for {class_names}")
            return []

        if target_turns is None:
            target_turns = sample_target_turns()

        variant_mode = os.environ.get("BFCL_VARIANT_MODE", "posthoc").strip().lower()

        if variant_mode == "e2e":
            return self._generate_task_e2e(
                class_names, task_type, idx, target_turns, variant_type
            )

        # ── posthoc mode (original behavior, unchanged) ─────────────
        max_gen_retries = int(os.environ.get("BFCL_GEN_DRYRUN_RETRIES", "3"))
        for attempt in range(max_gen_retries):
            sampled_docs = self._subsample_func_docs(func_docs)
            task_data = self._call_llm_generate(
                class_names, sampled_docs, task_type, idx,
                target_turns=target_turns,
            )
            if task_data is None:
                continue

            expected_calls = task_data.get("expected_tool_calls")
            if expected_calls and isinstance(expected_calls, list):
                flat_calls = [c for turn in expected_calls for c in turn if isinstance(c, str)]
                if flat_calls:
                    ok, reason, resolved_gt = self._dry_run_expected_calls(
                        flat_calls,
                        task_data.get("initial_config", {}),
                        task_data.get("involved_classes", class_names),
                        tag=f"dryrun_{task_type}_{idx}_att{attempt}",
                        expected_tool_calls_by_turn=expected_calls,
                    )
                    if ok:
                        if resolved_gt:
                            task_data["expected_tool_calls"] = resolved_gt
                        logger.info(
                            f"[BFCL Gen] Attempt {attempt+1}/{max_gen_retries}: "
                            f"dry-run PASSED for {class_names}"
                        )
                    else:
                        logger.warning(
                            f"[BFCL Gen] Attempt {attempt+1}/{max_gen_retries}: "
                            f"dry-run FAILED for {class_names}: {reason}"
                        )
                        continue
            else:
                logger.debug(
                    f"[BFCL Gen] No expected_tool_calls in response, skipping dry-run"
                )

            base_tasks = self._finalize_generated_task(task_data, class_names, task_type, idx)

            # Generate miss_func / miss_param / long_context variants
            if os.environ.get("BFCL_GEN_VARIANTS", "1").strip() in ("1", "true", "yes"):
                variants = self._generate_variants(task_data, class_names, task_type, idx)
                base_tasks.extend(variants)

            return base_tasks

        logger.warning(
            f"[BFCL Gen] All {max_gen_retries} attempts failed for {class_names}"
        )
        return []

    # ─────────────────────────────────────────────────────────────────
    # E2E variant-aware generation
    # ─────────────────────────────────────────────────────────────────

    def _official_bfcl_data_paths(self) -> Tuple[Optional[str], Optional[str]]:




        env_data = (os.environ.get("BFCL_DATA_PATH") or "").strip()
        env_split = (os.environ.get("BFCL_SPLID_ID_PATH") or "").strip()
        if env_data and os.path.exists(env_data):
            return env_data, (env_split if env_split and os.path.exists(env_split) else None)
        if not self._gorilla_path:
            return None, None
        bfcl_data_dir = os.path.join(
            os.path.dirname(os.path.dirname(self._gorilla_path)), "bfcl_data",
        )
        processed_path = os.path.join(
            bfcl_data_dir,
            "multi_turn_base_multi_turn_miss_func_multi_turn_miss_param_multi_turn_long_context_processed.jsonl",
        )
        split_ids_path = os.path.join(
            bfcl_data_dir,
            "multi_turn_base_multi_turn_miss_func_multi_turn_miss_param_multi_turn_long_context_split_ids.json",
        )
        if not os.path.exists(processed_path):
            return None, None
        return processed_path, (split_ids_path if os.path.exists(split_ids_path) else None)

    def _get_few_shot_loader(self) -> Optional[BFCLFewShotLoader]:
        """Lazy-init the variant few-shot loader."""
        if self._few_shot_loader is not None:
            return self._few_shot_loader
        if not self._gorilla_path:
            return None
        bfcl_data_dir = os.path.join(
            os.path.dirname(os.path.dirname(self._gorilla_path)),
            "bfcl_data",
        )
        processed_path = os.path.join(
            bfcl_data_dir,
            "multi_turn_base_multi_turn_miss_func_multi_turn_miss_param_multi_turn_long_context_processed.jsonl",
        )
        split_ids_path = os.path.join(
            bfcl_data_dir,
            "multi_turn_base_multi_turn_miss_func_multi_turn_miss_param_multi_turn_long_context_split_ids.json",
        )
        possible_answer_dir = os.path.join(
            self._gorilla_path, "bfcl_eval", "data", "possible_answer"
        )
        if not os.path.exists(processed_path):
            logger.warning(f"[BFCL e2e] Processed JSONL not found: {processed_path}")
            return None
        self._few_shot_loader = BFCLFewShotLoader(
            processed_path, split_ids_path, possible_answer_dir
        )
        return self._few_shot_loader

    def _generate_task_e2e(
        self,
        class_names: List[str],
        task_type: str,
        idx: int,
        target_turns: int,
        variant_type: Optional[str] = None,
    ) -> List[Task]:
        """E2E variant-aware generation: LLM directly produces the target variant.

        When BFCL_PROGRAMMATIC_CONFIG=1 (v13 HardGen), uses config_generator to
        pre-generate initial_config instead of letting LLM imagine it. LLM then
        designs query + GT on this fixed config.
        """
        if variant_type is None:
            variant_type = sample_variant_type()

        func_docs = self._load_func_docs(class_names)
        if not func_docs:
            return []

        effective_turns = target_turns
        if variant_type in ("miss_func", "miss_param"):
            effective_turns = target_turns + 1

        fixed_config = None
        config_source = os.environ.get("BFCL_CONFIG_SOURCE", "procedural").strip().lower()
        use_programmatic = os.environ.get("BFCL_PROGRAMMATIC_CONFIG", "0").strip() in ("1", "true", "yes")
        difficulty = os.environ.get("BFCL_CONFIG_DIFFICULTY", "hard")
        import random as _rng_mod
        _rng = _rng_mod.Random(f"{task_type}_{idx}_{time.time()}")

        if config_source == "harvest":
            jsonl_path, split_path = self._official_bfcl_data_paths()
            if jsonl_path:
                fixed_config = sample_harvested_config(
                    class_names, _rng, jsonl_path,
                    split_ids_path=split_path,
                    perturb=os.environ.get("BFCL_HARVEST_PERTURB", "1").strip() in ("1", "true", "yes"),
                    difficulty=difficulty,
                )
                if fixed_config:
                    logger.info(
                        f"[BFCL e2e HardGen] harvested config for {class_names}: "
                        f"{sum(1 for cls in fixed_config if fixed_config[cls])} classes seeded"
                    )
            else:
                logger.warning(
                    "[BFCL e2e HardGen] BFCL_CONFIG_SOURCE=harvest but no official config file was found; falling back to procedural generation"
                )
                fixed_config = sample_initial_config(class_names, _rng, difficulty)
        elif use_programmatic:
            fixed_config = sample_initial_config(class_names, _rng, difficulty)
            if fixed_config:
                logger.info(
                    f"[BFCL e2e HardGen] procedural config for {class_names}: "
                    f"{sum(1 for cls in fixed_config if fixed_config[cls])} classes generated"
                )

        if fixed_config and os.environ.get("BFCL_CONFIG_LLM_REFINE", "0").strip() in ("1", "true", "yes"):
            fixed_config = refine_config_with_llm(fixed_config, self.llm_client)

        max_gen_retries = int(os.environ.get("BFCL_GEN_DRYRUN_RETRIES", "3"))
        for attempt in range(max_gen_retries):
            sampled_docs = self._subsample_func_docs(func_docs)
            task_data = self._call_llm_generate(
                class_names, sampled_docs, task_type, idx,
                target_turns=effective_turns,
                variant_type=variant_type,
                fixed_config=fixed_config,
            )
            if task_data is None:
                logger.warning(
                    f"[BFCL e2e] Attempt {attempt+1}/{max_gen_retries}: "
                    f"LLM returned None for {variant_type} ({class_names})"
                )
                continue

            # Deterministic repair of high-frequency dry-run failures (esp. TravelAPI
            # invalid/asymmetric routes + invented airport codes + $PREV_RESULT[i]).
            # Snaps routes to valid ones and rewrites the question city names to match,
            # so the GT stays self-consistent. No-op on already-valid / non-Travel tasks.
            if os.environ.get("BFCL_ROUTE_REPAIR", "1").strip() in ("1", "true", "yes"):
                try:
                    from .route_repair import repair_task as _repair_task
                    task_data, _rnotes = _repair_task(task_data)
                    if _rnotes:
                        logger.info(
                            f"[BFCL repair] {variant_type} ({class_names}): {_rnotes}"
                        )
                except Exception as _re_exc:
                    logger.warning(f"[BFCL repair] skipped due to {_re_exc}")

            if variant_type == "miss_param":
                etc = task_data.get("expected_tool_calls", [])
                empty_turns = [i for i, gt in enumerate(etc) if not gt]
                logger.info(
                    f"[BFCL e2e] miss_param debug: "
                    f"turns={len(etc)}, empty_turns={empty_turns}, "
                    f"questions={len(task_data.get('question', []))}"
                )

            if not self._validate_variant_structure(task_data, variant_type):
                logger.warning(
                    f"[BFCL e2e] Attempt {attempt+1}/{max_gen_retries}: "
                    f"variant structure invalid for {variant_type} ({class_names})"
                )
                continue

            ok, reason, resolved_gt = self._dry_run_variant(
                task_data, class_names, variant_type, idx, attempt
            )
            if not ok:
                logger.warning(
                    f"[BFCL e2e] Attempt {attempt+1}/{max_gen_retries}: "
                    f"dry-run FAILED for {variant_type} ({class_names}): {reason}"
                )
                continue
            if resolved_gt:
                task_data["expected_tool_calls"] = resolved_gt

            logger.info(
                f"[BFCL e2e] Attempt {attempt+1}: dry-run PASSED for "
                f"{variant_type} ({class_names})"
            )

            qualified_type = (
                f"{task_type}_{variant_type}" if variant_type != "base" else task_type
            )
            return self._finalize_generated_task(
                task_data, class_names, qualified_type, idx,
                variant_type=variant_type,
            )

        logger.warning(
            f"[BFCL e2e] All {max_gen_retries} attempts failed for "
            f"{variant_type} ({class_names})"
        )
        return []

    @classmethod
    def _validate_variant_structure(cls, task_data: Dict[str, Any], variant_type: str) -> bool:
        """Validate that LLM output conforms to variant structural constraints."""
        etc = task_data.get("expected_tool_calls", [])
        questions = task_data.get("question", [])

        if variant_type == "base":
            for i, turn_gt in enumerate(etc):
                if not turn_gt:
                    return False
            return True

        if variant_type == "miss_func":
            missed = task_data.get("missed_function", {})
            if not missed:
                return False
            empty_turns = [i for i, gt in enumerate(etc) if not gt]
            if len(empty_turns) != 1:
                return False
            empty_idx = empty_turns[0]
            if empty_idx == 0 or empty_idx >= len(etc) - 1:
                return False
            if str(empty_idx) not in missed and empty_idx not in missed:
                return False
            if questions and (empty_idx < len(questions)) and questions[empty_idx]:
                return False
            return True

        if variant_type == "miss_param":
            empty_turns = [i for i, gt in enumerate(etc) if not gt]
            if len(empty_turns) != 1:
                return False
            empty_idx = empty_turns[0]
            if empty_idx == 0 or empty_idx >= len(etc) - 1:
                return False
            if empty_idx + 1 < len(etc) and not etc[empty_idx + 1]:
                return False
            if questions and empty_idx < len(questions) and questions[empty_idx]:
                vague_text = ""
                q = questions[empty_idx]
                if isinstance(q, list) and q and isinstance(q[0], dict):
                    vague_text = q[0].get("content", "").lower()
                elif isinstance(q, str):
                    vague_text = q.lower()
                if vague_text and cls._has_inferrable_reference(vague_text):
                    logger.warning(
                        f"[BFCL e2e] miss_param vague turn has inferrable "
                        f"reference, rejecting: {vague_text[:80]}"
                    )
                    return False
            return True

        if variant_type == "long_context":
            if not task_data.get("long_context"):
                return False
            for turn_gt in etc:
                if not turn_gt:
                    return False
            return True

        return False

    _INFERRABLE_PATTERNS = [
        "we just", "i just",
        "just reviewed", "just created", "just added", "just checked",
        "just looked", "just opened", "just viewed",
        "mentioned earlier", "mentioned before",
        "discussed earlier", "working with earlier",
        "its current price", "at market price",
    ]

    @classmethod
    def _has_inferrable_reference(cls, text: str) -> bool:
        """Check if a vague turn contains patterns that let the agent guess."""
        for pat in cls._INFERRABLE_PATTERNS:
            if pat in text:
                return True
        return False

    def _dry_run_variant(
        self,
        task_data: Dict[str, Any],
        class_names: List[str],
        variant_type: str,
        idx: int,
        attempt: int,
    ) -> Tuple[bool, str, Optional[List[List[str]]]]:
        """Dry-run validation for variant tasks, skipping empty GT turns."""
        etc = task_data.get("expected_tool_calls", [])

        non_empty_turns = [t for t in etc if t]
        flat_calls = [c for turn in non_empty_turns for c in turn if isinstance(c, str)]
        if not flat_calls:
            return False, "no_executable_calls", None

        if os.environ.get("BFCL_DEBUG_GT", "0") == "1" and "TravelAPI" in str(class_names):
            _cfg = task_data.get("initial_config", {}).get("TravelAPI", {})
            _cards = list((_cfg.get("credit_card_list") or {}).keys())
            logger.warning(f"[DEBUG_GT {class_names}] cards={_cards} tok={_cfg.get('access_token')} "
                           f"budget={_cfg.get('budget_limit')} ALLCALLS={flat_calls}")

        has_prev = any("$PREV_RESULT" in c for c in flat_calls)

        if has_prev:
            ok, reason, resolved = _resolve_expected_tool_calls(
                non_empty_turns,
                task_data.get("initial_config", {}),
                task_data.get("involved_classes", class_names),
                f"dryrun_e2e_{variant_type}_{idx}_att{attempt}",
            )
            if ok and resolved:
                full_resolved = []
                ri = 0
                for turn in etc:
                    if turn:
                        full_resolved.append(resolved[ri] if ri < len(resolved) else turn)
                        ri += 1
                    else:
                        full_resolved.append([])
                return ok, reason, full_resolved
            return ok, reason, None

        return self._dry_run_expected_calls(
            flat_calls,
            task_data.get("initial_config", {}),
            task_data.get("involved_classes", class_names),
            tag=f"dryrun_e2e_{variant_type}_{idx}_att{attempt}",
            expected_tool_calls_by_turn=non_empty_turns,
        )

    def _call_llm_generate(
        self,
        class_names: List[str],
        func_docs: List[Dict],
        task_type: str,
        idx: int,
        target_turns: Optional[int] = None,
        variant_type: str = "base",
        fixed_config: Optional[Dict] = None,
    ) -> Optional[Dict]:










        prompt = build_generator_prompt(
            class_names, func_docs, target_turns=target_turns,
            variant_type=variant_type,
            fixed_config=fixed_config,
        )

        # Official base few-shot (posthoc mode or base variant)
        few_k = int(os.environ.get("BFCL_GEN_OFFICIAL_FEWSHOT", "0") or 0)
        if few_k > 0:
            data_path = (os.environ.get("BFCL_DATA_PATH") or "").strip()
            if data_path:
                block = build_official_bfcl_few_shot_block(
                    data_path, class_names, few_k, random
                )
                if block:
                    prompt = (
                        prompt
                        + "\n\n---\n## Benchmark references (mixed: schema anchor + cross-combo structure; "
                        "same JSON schema as your output — see anti-copying rules in the block)\n"
                        + block
                    )
            else:
                logger.warning(
                    "[BFCL few-shot] BFCL_GEN_OFFICIAL_FEWSHOT>0 but BFCL_DATA_PATH is unset/empty"
                )

        # Variant-specific few-shot (e2e mode only)
        if variant_type != "base":
            loader = self._get_few_shot_loader()
            if loader:
                variant_few_k = int(os.environ.get("BFCL_VARIANT_FEWSHOT_K", "2") or 2)
                block = loader.format_few_shot_block(
                    variant_type, k=variant_few_k, rng=random
                )
                if block:
                    prompt = prompt + "\n\n---\n" + block

        try:
            # Step 1: Generate skeleton (initial_config + expected_tool_calls + rough questions)
            messages = [
                {"role": "system", "content": "You are a benchmark scenario designer. Output only valid JSON."},
                {"role": "user", "content": prompt},
            ]
            response = self.llm_client.chat(messages)
            if not response:
                return None
            task_data = parse_generator_response(response)
            if task_data is None:
                return None

            if task_data.get("expected_tool_calls"):
                task_data["expected_tool_calls"] = _normalize_etc_literals(
                    task_data["expected_tool_calls"]
                )

            if fixed_config is not None:
                task_data["initial_config"] = fixed_config
                logger.debug("[BFCL Gen] FIXED-CONFIG: overwriting LLM-produced initial_config")

            # Step 2: Rewrite questions (skip for miss_func/miss_param — structure is critical)
            skip_rewrite = variant_type in ("miss_func", "miss_param")
            two_step = os.environ.get("BFCL_TWO_STEP_GEN", "1").strip().lower() in ("1", "true", "yes")
            if two_step and not skip_rewrite and task_data.get("question"):
                num_turns = len(task_data["question"])
                rewriter_prompt = build_rewriter_prompt(task_data)
                rewrite_messages = [
                    {"role": "system", "content": "You rewrite benchmark questions into natural language. Output only valid JSON."},
                    {"role": "user", "content": rewriter_prompt},
                ]
                try:
                    rewrite_response = self.llm_client.chat(rewrite_messages)
                    rewritten = parse_rewriter_response(rewrite_response, num_turns)
                    if rewritten:
                        task_data["question"] = rewritten
                        logger.debug(f"[BFCL Gen] Step 2 rewrite succeeded for {class_names}")
                    else:
                        logger.warning(f"[BFCL Gen] Step 2 rewrite failed, using original questions")
                except Exception as e:
                    logger.warning(f"[BFCL Gen] Step 2 rewrite error: {e}, using original questions")

            return task_data
        except Exception as e:
            logger.error(f"[BFCL Gen] LLM call failed for {class_names}: {e}")
            return None

    # ─────────────────────────────────────────────────────────────────
    # miss_func / miss_param variant generation
    # ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _generate_miss_func_variant(task_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Create a miss_func variant from a base task.

        Picks a mid-sequence turn whose GT uses a function, moves that function
        to holdout_function[turn_idx], inserts an empty question turn at that position,
        and shifts subsequent turns +1.
        """
        import copy as _copy
        etc = task_data.get("expected_tool_calls", [])
        questions = task_data.get("question", [])
        if len(etc) < 3 or len(questions) < 3:
            return None

        # Find candidate turns (not first, not last) that have actual GT calls
        candidates = [
            i for i in range(1, len(etc) - 1)
            if etc[i] and any("$PREV_RESULT" not in c for c in etc[i])
        ]
        if not candidates:
            return None

        pick = random.choice(candidates)
        gt_calls = etc[pick]
        # Extract the function name from the first non-$PREV_RESULT call
        held_func_name = None
        for call_str in gt_calls:
            if "$PREV_RESULT" not in call_str:
                m = __import__("re").match(r'(\w+)\(', call_str)
                if m:
                    held_func_name = m.group(1)
                    break
        if not held_func_name:
            return None

        # Find the function definition to put in holdout
        all_funcs = task_data.get("function", [])
        held_func_def = None
        remaining_funcs = []
        for fn in all_funcs:
            if fn.get("name") == held_func_name and held_func_def is None:
                held_func_def = fn
            else:
                remaining_funcs.append(fn)
        if held_func_def is None:
            return None

        variant = _copy.deepcopy(task_data)
        # Remove held function from the function list
        variant["function"] = remaining_funcs
        # Add holdout_function entry: the function is unlocked at the empty turn
        variant["holdout_function"] = {str(pick): [held_func_def]}
        # Insert empty question turn at position `pick`, shift existing turn to pick+1
        variant["question"].insert(pick, [])
        # Insert empty GT at position `pick`
        variant["expected_tool_calls"].insert(pick, [])

        return variant

    @staticmethod
    def _generate_miss_param_variant(task_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Create a miss_param variant from a base task.

        Picks a turn whose question mentions a specific parameter value,
        replaces it with a vague version, and adds a supplementary turn
        with the missing information. GT is shifted accordingly.
        """
        import copy as _copy
        import re as _re

        etc = task_data.get("expected_tool_calls", [])
        questions = task_data.get("question", [])
        if len(etc) < 3 or len(questions) < 3:
            return None

        # Find candidate turns (not first) whose question has extractable specifics
        candidates = []
        for i in range(1, len(questions)):
            q_text = ""
            if questions[i] and isinstance(questions[i], list) and questions[i]:
                q_text = questions[i][0].get("content", "")
            if not q_text:
                continue
            # Look for specific values: filenames, numbers, quoted strings
            has_specifics = bool(
                _re.search(r"'[^']{2,}'", q_text)
                or _re.search(r'"[^"]{2,}"', q_text)
                or _re.search(r'\b\d+\.?\d*\b', q_text)
            )
            if has_specifics and etc[i]:
                candidates.append(i)

        if not candidates:
            return None

        pick = random.choice(candidates)
        orig_question = questions[pick][0]["content"]

        # Create vague version: remove specific values
        vague = _re.sub(r"'[^']{2,}'", "the relevant item", orig_question)
        vague = _re.sub(r'"[^"]{2,}"', "the relevant item", vague)
        vague = _re.sub(r'\$?\d+\.?\d*', "the appropriate amount", vague)
        if vague == orig_question:
            return None

        # Build supplementary turn with the missing specifics
        supplement = f"The specific details are: {orig_question}"

        variant = _copy.deepcopy(task_data)
        # Replace the picked turn with the vague version
        variant["question"][pick] = [{"role": "user", "content": vague}]
        # Insert supplementary turn after the vague turn
        variant["question"].insert(pick + 1, [{"role": "user", "content": supplement}])
        # GT: vague turn has empty GT, supplement turn gets original GT
        original_gt = variant["expected_tool_calls"][pick]
        variant["expected_tool_calls"][pick] = []
        variant["expected_tool_calls"].insert(pick + 1, original_gt)

        return variant

    def _generate_variants(
        self,
        task_data: Dict[str, Any],
        class_names: List[str],
        task_type: str,
        idx: int,
    ) -> List[Task]:
        """Generate miss_func, miss_param, and long_context variants from a base task."""
        import copy as _copy
        tasks = []
        ts = int(time.time())

        # miss_func variant (30% probability)
        if random.random() < 0.30:
            mf = self._generate_miss_func_variant(task_data)
            if mf:
                mf_tasks = self._finalize_generated_task(
                    mf, class_names, f"{task_type}_miss_func", idx
                )
                tasks.extend(mf_tasks)
                logger.info(f"[BFCL Gen] Created miss_func variant for {class_names}")

        # miss_param variant (30% probability)
        if random.random() < 0.30:
            mp = self._generate_miss_param_variant(task_data)
            if mp:
                mp_tasks = self._finalize_generated_task(
                    mp, class_names, f"{task_type}_miss_param", idx
                )
                tasks.extend(mp_tasks)
                logger.info(f"[BFCL Gen] Created miss_param variant for {class_names}")

        # long_context variant (20% probability) — same task, flagged for long_context eval
        if random.random() < 0.20:
            lc = _copy.deepcopy(task_data)
            lc["long_context"] = True
            lc_tasks = self._finalize_generated_task(
                lc, class_names, f"{task_type}_long_context", idx
            )
            tasks.extend(lc_tasks)
            logger.info(f"[BFCL Gen] Created long_context variant for {class_names}")

        return tasks

    def _dry_run_expected_calls(
        self,
        flat_calls: List[str],
        initial_config: Dict,
        involved_classes: List[str],
        tag: str = "dryrun",
        expected_tool_calls_by_turn: Optional[List[List[str]]] = None,
    ) -> Tuple[bool, str, Optional[List[List[str]]]]:
        """Validate expected_tool_calls via sandbox execution.

        Returns (ok, reason, resolved_gt_or_none).
        When $PREV_RESULT placeholders are resolved, the third element contains
        the resolved GT with hardcoded values (no more $PREV_RESULT).
        """
        if not flat_calls:
            return False, "empty_calls", None
        if not isinstance(initial_config, dict) or not involved_classes:
            return False, "missing_initial_config_or_involved_classes", None

        has_prev = any("$PREV_RESULT" in c for c in flat_calls)

        # Full sequential replay when per-turn structure is available
        if has_prev and expected_tool_calls_by_turn:
            ok, reason, resolved = _resolve_expected_tool_calls(
                expected_tool_calls_by_turn,
                initial_config,
                involved_classes,
                tag,
            )
            return ok, reason, (resolved if ok else None)

        # Fallback: skip $PREV_RESULT calls, verify the rest
        verifiable = [c for c in flat_calls if "$PREV_RESULT" not in c]
        skipped = len(flat_calls) - len(verifiable)
        if skipped:
            logger.debug(
                f"[BFCL DryRun] Skipping {skipped}/{len(flat_calls)} calls "
                f"containing $PREV_RESULT (no per-turn structure available)"
            )
        if not verifiable:
            return True, "all_dynamic_deps_skipped", None

        try:
            import copy as _copy
            _ensure_bfcl_eval_path()
            from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
                execute_multi_turn_func_call,
            )

            execution_results, _ = execute_multi_turn_func_call(
                func_call_list=verifiable,
                initial_config=_copy.deepcopy(initial_config),
                involved_classes=involved_classes,
                model_name=f"{tag}_{uuid.uuid4().hex[:8]}",
                test_entry_id=tag,
                long_context=False,
                is_evaL_run=True,
            )
        except Exception as exc:
            return False, f"dryrun_exception={exc}", None

        errors = [
            str(r)
            for r in execution_results
            if "Error during execution" in str(r)
            or (isinstance(r, (dict, str)) and '"error"' in str(r))
            or (isinstance(r, (dict, str)) and "'error'" in str(r))
        ]
        if errors:
            return False, f"dryrun_errors={errors[:2]}", None
        return True, "ok", None

    def _finalize_generated_task(
        self,
        task_data: Dict,
        class_names: List[str],
        task_type: str,
        idx: int,
        variant_type: Optional[str] = None,
    ) -> List[Task]:

        try:
            if not task_data.get("excluded_function"):
                task_data["excluded_function"] = []

            task_data = self._populate_function_field(task_data)
            if "function" not in task_data:
                logger.warning("[BFCL] Failed to populate function field")
                return []

            task_id = f"bfcl_gen_{task_type}_{idx}_{int(time.time())}"
            task_data["id"] = task_id

            if variant_type is not None:
                task_data["variant"] = variant_type

            self._save_generated_task(task_data)

            task = Task(
                task_id=task_id,
                env_type="bfcl",
                open_query=False,
                evaluator="bfcl_process",
            )
            if task.metadata is None:
                task.metadata = {}
            task.metadata["domain_type"] = task_type
            task.metadata["involved_classes"] = class_names
            task.metadata["data_id"] = task_id
            if variant_type is not None:
                task.metadata["variant_type"] = variant_type

            logger.info(
                f"[BFCL] Generated task: {task_id} ({class_names}) "
                f"variant={variant_type or 'n/a'}"
            )
            return [task]

        except Exception as e:
            logger.error(f"[BFCL] Task finalization failed for {class_names}: {e}")
            return []

    def _add_distractor_funcs(self, func_docs: List[Dict], involved: List[str], n: int) -> List[Dict]:






        ALL_CLASSES = [
            "GorillaFileSystem", "VehicleControlAPI", "TradingBot", "TravelAPI",
            "MessageAPI", "TwitterAPI", "TicketAPI", "MathAPI",
        ]
        involved_set = set(involved)
        existing_names = {f.get("name") for f in func_docs}
        other_classes = [c for c in ALL_CLASSES if c not in involved_set]
        random.shuffle(other_classes)
        pool: List[Dict] = []
        for c in other_classes:
            for d in self._load_func_docs([c]):
                if d.get("name") not in existing_names:
                    pool.append(d)
        random.shuffle(pool)
        distractors = pool[:n]
        if distractors:
            merged = list(func_docs) + distractors
            random.shuffle(merged)
            logger.debug(f"[BFCL] +{len(distractors)} distractor funcs (pool {len(func_docs)}→{len(merged)})")
            return merged
        return func_docs

    def _populate_function_field(self, task_data: Dict) -> Dict:







        involved = task_data.get("involved_classes", [])
        if not involved:
            return task_data

        func_docs = self._load_func_docs(involved)
        if func_docs:
            n_distractor = int(os.environ.get("BFCL_DISTRACTOR_FUNCS", "0") or "0")
            if n_distractor > 0:
                func_docs = self._add_distractor_funcs(func_docs, involved, n_distractor)
            task_data["function"] = func_docs
            task_data.setdefault("holdout_function", {})
            return task_data

        if not self._gorilla_path:
            return task_data
        import sys
        if self._gorilla_path not in sys.path:
            sys.path.insert(0, self._gorilla_path)
        original_id = task_data.get("id", "")
        task_data["id"] = "multi_turn_" + original_id
        try:
            for k in list(sys.modules.keys()):
                if k.startswith("bfcl_eval") and "utils" in k:
                    pass
            from bfcl_eval.utils import populate_test_cases_with_predefined_functions
            result = populate_test_cases_with_predefined_functions([task_data])
            task_data = result[0] if result else task_data
        except Exception as e:
            logger.warning(f"[BFCL] populate_test_cases fallback failed: {e}")
        finally:
            task_data["id"] = original_id
        return task_data

    def _save_generated_task(self, task_data: Dict):

        with self._write_lock:
            os.makedirs(os.path.dirname(self.generated_tasks_path) or ".", exist_ok=True)
            with open(self.generated_tasks_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(task_data, ensure_ascii=False) + "\n")

    def _update_generated_task_gt(self, task_id: str, gt_turns: List[List[str]]):





        with self._write_lock:
            if not os.path.exists(self.generated_tasks_path):
                return
            updated = []
            found = False
            try:
                with open(self.generated_tasks_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        entry = json.loads(line)
                        if entry.get("id") == task_id:
                            entry["extracted_ground_truth"] = gt_turns
                            found = True
                        updated.append(entry)
                if found:
                    tmp_path = f"{self.generated_tasks_path}.{uuid.uuid4().hex}.tmp"
                    with open(tmp_path, "w", encoding="utf-8") as f:
                        for entry in updated:
                            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    os.replace(tmp_path, self.generated_tasks_path)
                    logger.debug(f"[BFCL] Updated extracted_ground_truth for {task_id}")
            except Exception as e:
                logger.warning(f"[BFCL] Failed to update GT for {task_id}: {e}")
                if "tmp_path" in locals() and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

    def generate_single_class_task(self, class_name: str, task: Task = None) -> List[Task]:

        with self._single_lock:
            self._single_counter += 1
            idx = self._single_counter
        return self._generate_task_for_classes([class_name], "single", idx)

    def generate_multi_class_task(self, class_names: List[str], task: Task = None) -> List[Task]:

        with self._multi_lock:
            self._multi_counter += 1
            idx = self._multi_counter
        return self._generate_task_for_classes(class_names, "multi", idx)

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def _get_next_sandbox_id(self) -> str:
        return f"bfcl_explore_{uuid.uuid4().hex[:8]}"

    def explore(self, task: Task, data_id: str, rollout_id: str) -> List[Trajectory]:






        if task.metadata is None:
            task.metadata = {}

        if not task.metadata.get("env_sandbox_id"):
            task.metadata["env_sandbox_id"] = self._get_next_sandbox_id()

        primary_model = self.config.get("task_manager", {}).get("llm_client", "qwen3-max")
        thread_idx = task.metadata.get("thread_index", 0) if task.metadata else 0

        _cascade = os.environ.get("BFCL_EXPLORE_CASCADE", "full").strip()
        if _cascade == "minimal":
            candidate_models = [primary_model, "qwen-plus"]
        elif _cascade and _cascade != "full":
            candidate_models = [primary_model] + [m.strip() for m in _cascade.split(",") if m.strip()]
        else:
            candidate_models = [primary_model, "qwen3-max", "qwen-plus"]
        seen = set()
        candidate_models = [m for m in candidate_models if not (m in seen or seen.add(m))]

        max_steps = int(
            OmegaConf.select(
                self.config, "task_manager.strategy_args.max_explore_step", default=30
            )
        )
        explore_max_model_len = int(
            OmegaConf.select(
                self.config,
                "task_manager.explore_max_model_len",
                default=OmegaConf.select(
                    self.config,
                    "task_manager.strategy_args.explore_max_model_len",
                    default=24576,
                ),
            )
        )
        max_threads = max(100, int(thread_idx) + 1)

        best_trajectory = None
        best_score = -1.0

        for model_idx, model_name in enumerate(candidate_models):
            explore_temp = self.config.get("strategy_args", {}).get(
                "exploration_llm_temperature", 0.7 if model_idx == 0 else 0.5
            )
            sampling_params = {
                "temperature": explore_temp,
                "model": model_name,
            }

            env_worker = EnvWorker(
                task=task,
                config=self.config,
                thread_index=thread_idx,
                tokenizer=self.tokenizer,
            )
            reward_calculator = EnvGrader(task=task)
            llm_chat_fn = self._get_llm_chat_fn(self.llm_client, sampling_params)

            agent_flow = ModifiedAgentFlow(
                reward_calculator=reward_calculator,
                llm_chat_fn=llm_chat_fn,
                tokenizer=self.tokenizer,
                config=self.config,
                enable_context_generator=False,
                explore_max_seq_length=explore_max_model_len,
            )
            agent_flow._reward_calculator = reward_calculator
            agent_flow.max_steps = max_steps

            try:
                trajectory = env_worker.execute(
                    data_id=data_id,
                    rollout_id=f"{rollout_id}_{model_name}",
                    traj_exp_config=TrajExpConfig(add_exp=False),
                    agent_flow=agent_flow,
                    tmux={"step": [0] * max_threads, "token": [0] * max_threads},
                    stop=[False] * max_threads,
                    system_prompt=BFCL_EXPLORE_SYSTEM_PROMPT,
                )

                if hasattr(env_worker, "env") and env_worker.env:
                    try:
                        env_worker.env.close()
                    except Exception:
                        pass

                if trajectory and trajectory.reward:
                    score = trajectory.reward.outcome
                    logger.info(
                        f"[BFCL Explore] {data_id} model={model_name}: score={score:.3f}"
                    )
                    if score >= 0.9:
                        if str(task.task_id).startswith("bfcl_gen_"):
                            self._patch_generated_task_reward(task, trajectory)
                        return [trajectory]
                    if score > best_score:
                        best_score = score
                        best_trajectory = trajectory
                else:
                    logger.warning(
                        f"[BFCL Explore] {data_id} model={model_name}: no trajectory or reward"
                    )

            except Exception as e:
                logger.error(f"[BFCL Explore] {data_id} model={model_name} error: {e}")
                if hasattr(env_worker, "env") and env_worker.env:
                    try:
                        env_worker.env.close()
                    except Exception:
                        pass
                continue

            if model_idx < len(candidate_models) - 1:
                logger.info(
                    f"[BFCL Explore] {data_id}: {model_name} score={best_score:.3f} < 0.9, "
                    f"trying next model..."
                )

        if best_trajectory and str(task.task_id).startswith("bfcl_gen_"):
            self._patch_generated_task_reward(task, best_trajectory)
        return [best_trajectory] if best_trajectory else []

    def _patch_generated_task_reward(self, task: Task, trajectory: Trajectory) -> None:
        """
        Generated BFCL tasks use expected_tool_calls (from generation prompt)
        as the authoritative GT, NOT the teacher's exploration trajectory.

        This method resolves $PREV_RESULT placeholders by sequential replay,
        then validates the resolved GT and writes it as extracted_ground_truth.
        """
        if trajectory is None or not getattr(trajectory, "reward", None):
            return

        entry = self._load_generated_task_entry(task.task_id)
        if not entry:
            return

        expected_tc = entry.get("expected_tool_calls", [])
        if not expected_tc:
            logger.debug(
                f"[BFCL Explore] no expected_tool_calls for {task.task_id}, "
                f"falling back to teacher extraction"
            )
            # Fallback: extract from teacher history (legacy behavior for tasks without expected_tool_calls)
            history = self._extract_conversation_history(trajectory)
            if not history:
                return
            gt_turns = extract_bfcl_gt_from_history(history)
            if gt_turns:
                replay_ok, replay_reason = self._validate_generated_gt_replay(task.task_id, gt_turns)
                if replay_ok:
                    trajectory.reward.outcome = 1.0
                    trajectory.reward.success_rate = 1.0
                    trajectory.reward.description = (
                        "Generated BFCL task: teacher-extracted GT replay OK (fallback)."
                    )
                    self._update_generated_task_gt(task.task_id, gt_turns)
            return

        initial_config = entry.get("initial_config", {})
        involved_classes = entry.get("involved_classes", [])

        # Resolve $PREV_RESULT placeholders via sequential replay
        resolve_ok, resolve_reason, resolved_gt = _resolve_expected_tool_calls(
            expected_tc, initial_config, involved_classes, task.task_id
        )

        if not resolve_ok:
            # Resolution failed — try direct replay without placeholders
            logger.debug(
                f"[BFCL Explore] $PREV_RESULT resolution failed for {task.task_id}: "
                f"{resolve_reason}, trying replay of static calls only"
            )
            return

        # When resolve succeeded (sequential execution had no errors), the resolved
        # GT is already validated.  A second replay in a fresh env would generate
        # different dynamic IDs (booking_id, order_id, …), causing false negatives.
        # Only do the extra replay for tasks without $PREV_RESULT (resolve_reason
        # == "no_placeholders") where the GT is fully deterministic.
        if resolve_reason == "no_placeholders":
            replay_ok, replay_reason = self._validate_generated_gt_replay(
                task.task_id, resolved_gt
            )
        else:
            replay_ok, replay_reason = True, "trusted_resolve"

        if replay_ok:
            trajectory.reward.outcome = 1.0
            trajectory.reward.success_rate = 1.0
            trajectory.reward.description = (
                "Generated BFCL task: expected_tool_calls resolved and replay OK."
            )
            self._update_generated_task_gt(task.task_id, resolved_gt)
            logger.info(
                f"[BFCL Explore] {task.task_id}: GT from expected_tool_calls, "
                f"resolve={resolve_reason}, replay={replay_reason}"
            )
        else:
            logger.debug(
                f"[BFCL Explore] provisional score not granted for {task.task_id}: "
                f"resolve={resolve_reason}, replay={replay_reason}"
            )

    def _load_generated_task_entry(self, task_id: str) -> Optional[Dict[str, Any]]:
        if not os.path.exists(self.generated_tasks_path):
            return None
        with self._write_lock:
            try:
                with open(self.generated_tasks_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        entry = json.loads(line)
                        if entry.get("id") == task_id:
                            return entry
            except Exception as exc:
                logger.warning(f"[BFCL Validate] failed to read generated task {task_id}: {exc}")
        return None

    def _validate_generated_gt_replay(self, task_id: str, gt_turns: List[List[str]]) -> Tuple[bool, str]:
        """
        Hard executability check for generated BFCL data.
        Replays extracted GT in a fresh BFCL simulated environment. Any execution
        error means this generated task is not safe to keep for training.
        """
        if not gt_turns:
            return False, "empty_gt"
        entry = self._load_generated_task_entry(task_id)
        if not entry:
            return False, "generated_entry_not_found"

        initial_config = entry.get("initial_config")
        involved_classes = entry.get("involved_classes") or []
        if not isinstance(initial_config, dict) or not involved_classes:
            return False, "missing_initial_config_or_involved_classes"

        flat_calls = [call for turn in gt_turns for call in turn]
        if not flat_calls:
            return False, "empty_flat_calls"

        try:
            import copy as _copy
            _ensure_bfcl_eval_path()
            from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
                execute_multi_turn_func_call,
            )

            execution_results, _ = execute_multi_turn_func_call(
                func_call_list=flat_calls,
                initial_config=_copy.deepcopy(initial_config),
                involved_classes=involved_classes,
                model_name=f"{task_id}_gt_replay_{uuid.uuid4().hex[:8]}",
                test_entry_id=task_id,
                long_context=("long_context" in task_id or "composite" in task_id),
                is_evaL_run=True,
            )
        except Exception as exc:
            return False, f"replay_exception={exc}"

        errors = [
            str(r)
            for r in execution_results
            if "Error during execution" in str(r)
            or (isinstance(r, (dict, str)) and '"error"' in str(r))
            or (isinstance(r, (dict, str)) and "'error'" in str(r))
        ]
        if errors:
            return False, f"execution_errors={errors[:2]}"
        return True, "ok"

    def _get_llm_chat_fn(self, client, sampling_params: Dict):

        from anytool_agent.client.llm_infra_retry import make_rotating_llm_chat_fn

        base_fn = make_rotating_llm_chat_fn(
            client,
            sampling_params,
            empty_content="I could not generate a valid response.",
        )

        def chat_fn(messages, **kwargs):
            merged_params = {**sampling_params, **kwargs}
            request_id = merged_params.pop("request_id", None)
            custom_sampling_params = merged_params.pop("custom_sampling_params", None)
            if custom_sampling_params:
                merged_params.update(custom_sampling_params)
            return base_fn(
                messages,
                custom_sampling_params=merged_params,
                request_id=request_id,
            )

        return chat_fn

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def summarize(self, task: Task, trajectory: Trajectory) -> List[TaskObjective]:
        """
        For generated BFCL tasks, use expected_tool_calls (with $PREV_RESULT resolved)
        as the GT. For official BFCL tasks, extract from teacher trajectory.
        """
        if not trajectory or not trajectory.steps:
            return []

        try:
            gt_turns = None

            # Generated tasks: prefer expected_tool_calls
            if str(task.task_id).startswith("bfcl_gen_"):
                entry = self._load_generated_task_entry(task.task_id)
                expected_tc = entry.get("expected_tool_calls", []) if entry else []

                if expected_tc:
                    initial_config = entry.get("initial_config", {})
                    involved_classes = entry.get("involved_classes", [])
                    resolve_ok, resolve_reason, resolved_gt = _resolve_expected_tool_calls(
                        expected_tc, initial_config, involved_classes, task.task_id
                    )
                    if resolve_ok and resolved_gt:
                        if resolve_reason == "no_placeholders":
                            replay_ok, replay_reason = self._validate_generated_gt_replay(
                                task.task_id, resolved_gt
                            )
                        else:
                            replay_ok, replay_reason = True, "trusted_resolve"
                        if replay_ok:
                            gt_turns = resolved_gt
                        else:
                            logger.warning(
                                f"[BFCL Summarize] {task.task_id}: resolved GT replay failed: "
                                f"{replay_reason}"
                            )
                    else:
                        logger.warning(
                            f"[BFCL Summarize] {task.task_id}: $PREV_RESULT resolution failed: "
                            f"{resolve_reason}"
                        )

            # Fallback / official tasks: extract from teacher trajectory
            if gt_turns is None:
                conversation_history = self._extract_conversation_history(trajectory)
                gt_turns = extract_bfcl_gt_from_history(conversation_history)

            if not gt_turns:
                logger.warning(f"[BFCL Summarize] {task.task_id}: no GT extracted")
                return []

            if str(task.task_id).startswith("bfcl_gen_"):
                replay_ok, replay_reason = self._validate_generated_gt_replay(task.task_id, gt_turns)
                if not replay_ok:
                    logger.warning(
                        f"[BFCL Summarize] {task.task_id}: GT replay failed: {replay_reason}"
                    )
                    return []

            gt_str = json.dumps(gt_turns, ensure_ascii=False)

            if str(task.task_id).startswith("bfcl_gen_"):
                self._update_generated_task_gt(task.task_id, gt_turns)

            new_task = Task(
                task_id=task.task_id,
                env_type="bfcl",
                open_query=False,
                evaluator="bfcl_process",
                query=task.query,
            )
            new_task.metadata = dict(task.metadata or {})
            new_task.metadata["generation_type"] = "evolved"
            new_task.metadata["source_data_id"] = task.metadata.get("data_id") if task.metadata else None

            task_obj = TaskObjective(
                task=new_task,
                confidence=1.0,
                reward=None,
            )
            task_obj.ground_truth = gt_str

            logger.info(
                f"[BFCL Summarize] {task.task_id}: {len(gt_turns)} turns of GT"
            )
            return [task_obj]

        except Exception as e:
            logger.error(f"[BFCL Summarize] Error for {task.task_id}: {e}")
            return []

    def _extract_conversation_history(self, trajectory) -> List[Dict]:







        if trajectory is None:
            return []
        steps = getattr(trajectory, "steps", None)
        if steps:
            return list(steps)
        if hasattr(trajectory, "full_context") and trajectory.full_context:
            try:
                return [{"role": c.role, "content": c.content_for_future}
                        for c in trajectory.full_context]
            except Exception:
                pass
        return []

    # ─────────────────────────────────────────────────────────────────
    # ─────────────────────────────────────────────────────────────────

    def generate_intra_task(self, class_name: str, task: Task = None) -> List[Task]:

        return self.generate_single_class_task(class_name, task)

    def generate_cross_task(self, class_names: List[str], task: Task = None) -> List[Task]:

        return self.generate_multi_class_task(class_names, task)

    def sample_intra_app(self) -> str:

        return self.sample_single_class()

    def sample_cross_combination(self) -> List[str]:

        return self.sample_multi_class_combination()

