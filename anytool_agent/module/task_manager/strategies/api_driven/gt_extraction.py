"""
anytool_agent/module/task_manager/strategies/api_driven/gt_extraction.py
Module: gt_extraction.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import copy
from collections import Counter
from typing import Dict, List, Optional
from loguru import logger

from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.schema.trajectory import Trajectory
from .utils.gt_extractor import extract_ground_truth_from_trajectory
from .utils.prompt_critical_diff import get_critical_diff_prompt, parse_critical_diff_response


def extract_task_ground_truth(task: Task, trajectory: Trajectory, llm_client) -> TaskObjective:











    if not trajectory or not trajectory.steps:
        logger.warning("Cannot extract ground truth from empty trajectory")
        return None

    new_task = copy.deepcopy(task)

    q = getattr(task, "query", None)
    extracted_gt = extract_ground_truth_from_trajectory(
        trajectory, llm_client, user_query=q if isinstance(q, str) else None
    )

    if not extracted_gt:
        logger.warning("Failed to extract ground truth from trajectory")
        return None

    task_objective = TaskObjective(
        task=new_task,
        confidence=1.0,
        reward=None
    )

    task_objective.ground_truth = extracted_gt

    logger.info(f"Successfully extracted ground truth for task {task.task_id}")
    return task_objective


def extract_independent_ground_truth(task: Task, trajectory: Trajectory, llm_client) -> TaskObjective:











    if not trajectory or not trajectory.steps:
        return None

    q = getattr(task, "query", None)
    extracted_gt = extract_ground_truth_from_trajectory(
        trajectory, llm_client, user_query=q if isinstance(q, str) else None
    )

    if not extracted_gt:
        return None

    result_task = copy.deepcopy(task)

    task_obj = TaskObjective(
        task=result_task,
        confidence=0.9,
        reward=None
    )

    task_obj.ground_truth = extracted_gt

    return task_obj


def _merge_critical_diffs(results: List[Dict], threshold: int) -> Optional[Dict]:
    """Merge multiple LLM critical-diff annotations by majority vote.

    A table is kept in critical_changes only if it appears in >= threshold results.
    Within each table, individual records are kept if they appear in >= threshold results.
    answer and task_must_complete use majority vote.
    """
    if not results:
        return None

    n = len(results)

    # Majority vote for answer
    answer_votes = Counter()
    for r in results:
        ans = r.get("answer")
        answer_votes[str(ans)] += 1
    best_answer_str = answer_votes.most_common(1)[0][0]
    best_answer = None
    for r in results:
        if str(r.get("answer")) == best_answer_str:
            best_answer = r.get("answer")
            break

    # Majority vote for task_must_complete
    tmc_true = sum(1 for r in results if r.get("task_must_complete", True))
    task_must_complete = tmc_true >= threshold

    # Merge critical_changes by table frequency
    table_counts: Dict[str, int] = Counter()
    table_specs: Dict[str, List[Dict]] = {}
    for r in results:
        for table_name, spec in r.get("critical_changes", {}).items():
            table_counts[table_name] += 1
            table_specs.setdefault(table_name, []).append(spec)

    merged_changes: Dict[str, Dict] = {}
    for table_name, count in table_counts.items():
        if count < threshold:
            continue
        specs = table_specs[table_name]
        # Use the change_type from majority
        ct_votes = Counter(s.get("change_type", "added") for s in specs)
        change_type = ct_votes.most_common(1)[0][0]
        # Collect all match_fields across samples, keep those appearing >= threshold
        field_counts: Counter = Counter()
        for s in specs:
            for f in s.get("match_fields", []):
                field_counts[f] += 1
        match_fields = [f for f, c in field_counts.items() if c >= threshold]
        if not match_fields:
            match_fields = [f for f, c in field_counts.most_common(5)]

        # Merge match_values: serialize each record, keep those appearing >= threshold
        record_counts: Counter = Counter()
        record_map: Dict[str, Dict] = {}
        for s in specs:
            for rec in s.get("match_values", []):
                filtered = {k: v for k, v in rec.items() if k in match_fields}
                key = str(sorted(filtered.items()))
                record_counts[key] += 1
                record_map[key] = filtered
        match_values = [record_map[k] for k, c in record_counts.items() if c >= threshold]
        if not match_values:
            match_values = [record_map[k] for k, _ in record_counts.most_common(3)]

        merged_changes[table_name] = {
            "change_type": change_type,
            "count": len(match_values),
            "match_fields": match_fields,
            "match_values": match_values,
        }

    # Merge side_effects by frequency
    se_counts: Counter = Counter()
    for r in results:
        for se in r.get("side_effects", []):
            se_counts[se] += 1
    side_effects = [se for se, c in se_counts.items() if c >= threshold]

    reasoning_parts = [r.get("reasoning", "") for r in results if r.get("reasoning")]
    reasoning = reasoning_parts[0] if reasoning_parts else ""

    return {
        "critical_changes": merged_changes,
        "side_effects": side_effects,
        "answer": best_answer,
        "task_must_complete": task_must_complete,
        "reasoning": f"[SC merged from {n} samples] {reasoning}",
    }


def extract_critical_diff(
    user_query: str,
    db_diff: Dict,
    llm_client,
    trajectory_summary: Optional[str] = None,
    self_consistency_n: int = 1,
    temperature: float = 0.3,
) -> Optional[Dict]:






















    if not db_diff or not isinstance(db_diff, dict):
        return None

    if "error" in db_diff:
        logger.warning(f"[critical_diff] db_diff has error: {db_diff.get('error')}")
        return None

    import os as _os
    if _os.environ.get("AE_CRITICAL_DIFF_MODE", "gt_truth").lower() == "gt_truth":
        try:
            from .gt_truth_critical_diff import build_critical_diff_from_truth
            _gt_result = build_critical_diff_from_truth(user_query, db_diff)
            if _gt_result is not None:
                return _gt_result
        except Exception as _e:
            logger.warning(f"[critical_diff] gt_truth mode failed ({_e}); fall back to LLM")

    db_changes = db_diff.get("db_changes") or {}
    if not db_changes:
        logger.info("[critical_diff] empty db_changes, skip annotation")
        # Detect if query describes a write/action task despite no DB changes — mark as vacuous.
        _action_verbs = (
            "delete", "remove", "send", "add", "create", "update", "mark", "move",
            "archive", "like", "cancel", "pay", "record", "post", "edit", "rename",
            "share", "upload", "download", "logout", "log out", "clear", "set",
        )
        query_lower = (user_query or "").lower()
        is_action_query = any(v in query_lower for v in _action_verbs)
        return {
            "critical_changes": {},
            "side_effects": [],
            "answer": db_diff.get("answer"),
            "task_must_complete": True,
            "reasoning": "no DB changes detected",
            "is_vacuous_gt": is_action_query,  # True = action query but no DB changes (broken GT)
        }

    diff_payload = {
        "db_changes": db_changes,
        "answer": db_diff.get("answer"),
        "task_completed": db_diff.get("task_completed", False),
    }

    system_prompt, user_prompt = get_critical_diff_prompt(
        user_query=user_query or "",
        db_diff=diff_payload,
        trajectory_summary=trajectory_summary,
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    def _single_call(temp=None):
        kwargs = {}
        if temp is not None:
            kwargs["temperature"] = temp
        try:
            resp = llm_client.chat(messages=messages, **kwargs)
        except Exception as e:
            logger.error(f"[critical_diff] LLM call failed: {e}")
            return None
        if hasattr(resp, "content"):
            text = resp.content
        elif isinstance(resp, str):
            text = resp
        else:
            text = str(resp)
        return parse_critical_diff_response(text)

    if self_consistency_n <= 1:
        parsed = _single_call()
        if not parsed:
            logger.warning("[critical_diff] failed to parse LLM response")
            return None
        if parsed.get("answer") is None and db_diff.get("answer") is not None:
            parsed["answer"] = db_diff.get("answer")
        return parsed

    # Self-consistency: multiple samples, merge by majority vote
    all_results = []
    for i in range(self_consistency_n):
        parsed = _single_call(temp=temperature)
        if parsed:
            all_results.append(parsed)
    if not all_results:
        logger.warning("[critical_diff] all SC samples failed to parse")
        return None
    if len(all_results) == 1:
        result = all_results[0]
        if result.get("answer") is None and db_diff.get("answer") is not None:
            result["answer"] = db_diff.get("answer")
        return result

    threshold = len(all_results) // 2 + 1
    merged = _merge_critical_diffs(all_results, threshold=threshold)
    if merged and merged.get("answer") is None and db_diff.get("answer") is not None:
        merged["answer"] = db_diff.get("answer")
    return merged