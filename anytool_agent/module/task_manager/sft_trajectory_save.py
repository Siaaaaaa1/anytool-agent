"""
anytool_agent/module/task_manager/sft_trajectory_save.py
SFT trajectory saving utilities.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import json
import os
import re
import threading
from typing import Dict, List, Optional, Set, Tuple

from loguru import logger

from anytool_agent.schema.trajectory import Trajectory

_IO_LOCK = threading.Lock()
_DONE_KEYS: Optional[Set[Tuple]] = None
_DEFAULT_GEN_OUTPUT = "./data/output/filter_logs"
_DISTILL_FILENAME = "sft_distill_trajectories.jsonl"

_HINT_RE = re.compile(
    r'\n\n\[Hint: The following is a reference solution for this task\.'
    r' Use it as a guide, but verify each step is correct\.\]\n.*',
    re.DOTALL,
)

# WS6: strip a <think>...</think> block (used to align distilled SFT messages with
# RL rollout history behavior — historical assistant turns carry no think).
_THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)


def _thinking_distill_enabled() -> bool:
    return os.environ.get("SFT_DISTILL_THINKING", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _keep_all_think_enabled() -> bool:
    return os.environ.get("SFT_KEEP_ALL_THINK", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def sft_distill_trajectories_path() -> str:
    out_dir = os.environ.get("GEN_OUTPUT_DIR", _DEFAULT_GEN_OUTPUT)
    return os.path.join(out_dir, _DISTILL_FILENAME)


DistillKey = Tuple


def distill_record_key(
    *,
    task_id: str = "",
    query: str = "",
    data_id: str = "",
) -> DistillKey:

    did = (data_id or "").strip()
    if did:
        return ("did", did)
    return ("tq", str(task_id), str(query or "").strip())


def distill_objective_key(obj) -> DistillKey:
    task = obj.task
    meta = task.metadata or {}
    return distill_record_key(
        task_id=str(task.task_id),
        query=str(getattr(task, "query", "") or ""),
        data_id=str(meta.get("data_id") or ""),
    )


def _load_done_keys_from_disk(path: str) -> Set[DistillKey]:
    keys: Set[DistillKey] = set()
    if not os.path.exists(path):
        return keys
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                keys.add(
                    distill_record_key(
                        task_id=d.get("task_id", ""),
                        query=d.get("query", ""),
                        data_id=d.get("data_id", ""),
                    )
                )
            except Exception:
                pass
    return keys


def init_distill_done_keys_cache() -> Set[DistillKey]:

    global _DONE_KEYS
    with _IO_LOCK:
        _DONE_KEYS = _load_done_keys_from_disk(sft_distill_trajectories_path())
    return _DONE_KEYS


def get_distill_done_keys() -> Set[DistillKey]:
    global _DONE_KEYS
    if _DONE_KEYS is None:
        return init_distill_done_keys_cache()
    return _DONE_KEYS


def _strip_explore_hint(content: str) -> str:
    """Remove [Hint: ...] + GT call sequence injected during explore/filter."""
    return _HINT_RE.sub('', content).strip()


def _trajectory_to_messages(traj: Trajectory) -> List[Dict[str, str]]:
    steps = getattr(traj, "steps", None)
    if not steps:
        steps = getattr(traj, "messages", None) or getattr(traj, "trajectory", None)
    if not steps:
        full_context = getattr(traj, "full_context", None)
        to_role_content = getattr(traj, "to_role_content", None)
        if full_context and callable(to_role_content):
            try:
                steps = to_role_content(full_context)
            except Exception:
                steps = None
    if not steps:
        return []
    # Trim trailing non-assistant messages (tau2 trajectories end with user simulator ###STOP###)
    # SFT format requires the trajectory to end with assistant role
    last_asst_idx = -1
    for i, s in enumerate(steps):
        r = s.get("role", "") if isinstance(s, dict) else getattr(s, "role", "")
        if r == "assistant":
            last_asst_idx = i
    if last_asst_idx >= 0 and last_asst_idx < len(steps) - 1:
        steps = steps[:last_asst_idx + 1]
    messages: List[Dict[str, str]] = []
    first_user_seen = False
    for step in steps:
        if isinstance(step, dict):
            role = step.get("role", "")
            content = step.get("content", "")
        else:
            role = getattr(step, "role", "")
            content = getattr(step, "content", "")
        if role not in ("system", "user", "assistant"):
            continue
        content_str = str(content).strip() if content else ""
        if not content_str:
            continue
        if role == "user" and not first_user_seen:
            first_user_seen = True
            content_str = _strip_explore_hint(content_str)
        messages.append({"role": role, "content": content_str})
    while messages and messages[-1]["role"] != "assistant":
        messages.pop()

    #
    #
    if _keep_all_think_enabled():
        return messages
    if _thinking_distill_enabled() and messages:
        last_assistant_idx = max(
            (i for i, m in enumerate(messages) if m["role"] == "assistant"),
            default=-1,
        )
        for i, m in enumerate(messages):
            if m["role"] == "assistant" and i != last_assistant_idx:
                m["content"] = _THINK_RE.sub("", m["content"]).strip()
    return messages


def append_distill_sft_trajectory(
    *,
    task_id: str,
    query: str,
    outcome_score: float,
    trajectory: Trajectory,
    data_id: str = "",
) -> None:

    messages = _trajectory_to_messages(trajectory)
    if len(messages) < 3 or messages[-1]["role"] != "assistant":
        logger.warning(
            f"[SFT-Distill] skip task_id={task_id}: trajectory too short or "
            f"does not end with assistant ({len(messages)} msgs)"
        )
        return

    path = sft_distill_trajectories_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    key = distill_record_key(task_id=task_id, query=query, data_id=data_id)
    record = {
        "task_id": task_id,
        "data_id": data_id or "",
        "query": query or "",
        "outcome_score": float(outcome_score),
        "messages": messages,
    }
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _IO_LOCK:
        done = get_distill_done_keys()
        if key in done:
            logger.debug(
                f"[SFT-Distill] skip duplicate task_id={task_id} "
                f"data_id={data_id or '-'} (already in {path})"
            )
            return
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
        done.add(key)
    logger.debug(
        f"[SFT-Distill] saved task_id={task_id} turns={len(messages)} "
        f"score={outcome_score:.3f} -> {path}"
    )
