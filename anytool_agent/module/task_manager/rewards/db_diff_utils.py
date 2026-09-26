"""
anytool_agent/module/task_manager/rewards/db_diff_utils.py
Database diff utilities for AppWorld ground truth extraction.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import os
import re
import json
import unicodedata
from typing import Any, Dict, List, Optional, Set


def _tolerance_enabled() -> bool:
    return os.environ.get("AE_CRITICAL_DIFF_TOLERANCE", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _normalize_text(text: str) -> str:
    """Normalize text for comparison: lowercase, strip whitespace, normalize unicode."""
    if not isinstance(text, str):
        return str(text)
    text = unicodedata.normalize("NFC", text)
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text


def _values_match(expected: Any, actual: Any, tolerance: Optional[float] = None) -> bool:
    """Compare two field values with type-aware normalization.

    When ``tolerance`` is set and both values are numeric, match if the absolute
    difference is within tolerance (mirrors gold evaluator ``tolerance=1.0`` on
    money fields). Otherwise exact (float) / normalized-string comparison.
    """
    if expected is None and actual is None:
        return True
    if expected is None or actual is None:
        return False

    if isinstance(expected, bool) and isinstance(actual, bool):
        return expected == actual
    if isinstance(expected, bool) or isinstance(actual, bool):
        return str(expected).lower() == str(actual).lower()

    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if tolerance is not None:
            return abs(float(expected) - float(actual)) <= tolerance
        if isinstance(expected, float) or isinstance(actual, float):
            return abs(float(expected) - float(actual)) < 1e-6
        return expected == actual

    if isinstance(expected, str) and isinstance(actual, str):
        return _normalize_text(expected) == _normalize_text(actual)

    if isinstance(expected, str):
        try:
            return _normalize_text(expected) == _normalize_text(str(actual))
        except Exception:
            return False

    if isinstance(actual, str):
        try:
            return _normalize_text(str(expected)) == _normalize_text(actual)
        except Exception:
            return False

    return expected == actual


def _record_matches(
    expected_fields: Dict[str, Any],
    actual_record: Dict[str, Any],
    match_fields: List[str],
    tolerant_fields: Optional[Dict[str, float]] = None,
) -> bool:
    """Check if an actual record matches expected values on all match_fields."""
    tolerant_fields = tolerant_fields or {}
    for field in match_fields:
        if field not in expected_fields:
            continue
        if field not in actual_record:
            return False
        tol = tolerant_fields.get(field)
        if not _values_match(expected_fields[field], actual_record[field], tolerance=tol):
            return False
    return True


def _find_matching_record(
    expected_fields: Dict[str, Any],
    actual_records: List[Dict[str, Any]],
    match_fields: List[str],
    used_indices: Set[int],
    tolerant_fields: Optional[Dict[str, float]] = None,
) -> Optional[int]:
    """Find an unused actual record that matches expected values. Returns index or None."""
    for i, actual in enumerate(actual_records):
        if i in used_indices:
            continue
        if _record_matches(expected_fields, actual, match_fields, tolerant_fields):
            return i
    return None


def _actual_table_is_empty(actual_table: Any) -> bool:
    """A table entry counts as "no change" if all three lists are empty."""
    if not isinstance(actual_table, dict):
        return True
    for k in ("added", "updated", "removed"):
        if actual_table.get(k):
            return False
    return True


def compare_critical_diff(
    gt_diff: Dict[str, Any],
    actual_diff: Dict[str, Any],
    strict_table_set: bool = True,
    strict_record_count: bool = True,
    lenient_gates: bool = True,
    complete_gate_factor: float = 0.5,
    answer_gate_factor: float = 0.5,
) -> float:
    """Compare actual DB diff against annotated critical changes.

    Returns a partial match score in [0.0, 1.0].

    Gate behaviour (controls the "did the agent finish / answer right" checks):
      - ``lenient_gates=False`` (legacy): a failed ``task_must_complete`` or
        ``answer`` gate hard-zeros the score, even if every critical DB change
        was reproduced. This systematically mislabels "DB correct but didn't
        call complete_task / minor answer drift" trajectories as 0 → kills the
        learning signal (empirically a major source of high gt_never_hit).
      - ``lenient_gates=True`` (default): the DB table-match score is computed
        first, then a *multiplicative* penalty is applied for each unmet gate
        (``complete_gate_factor`` / ``answer_gate_factor``). A trajectory that
        reproduced all critical DB changes but skipped complete_task now scores
        ``1.0 * complete_gate_factor`` instead of 0.0, preserving the gradient.

    Args:
        gt_diff: Pre-annotated critical changes from LLM annotation.
            Expected keys: "critical_changes", "side_effects", "answer",
            "task_must_complete".
        actual_diff: Actual DB diff from the weak model's execution.
            Expected keys: "db_changes", "answer", "task_completed".
        strict_table_set: If True, every actually-changed table must appear
            in either ``critical_changes`` keys or ``side_effects``.
            Auto-downgraded to False when ``side_effects`` is missing/empty
            (56%+ of LLM-annotated tasks lack side_effects).
        strict_record_count: If True, each critical table must have *at least*
            ``expected_count`` records of the annotated change_type.
        lenient_gates: If True, soften the complete_task / answer hard gates
            into multiplicative penalties (see above).
        complete_gate_factor: Score multiplier when task_must_complete is set
            but the agent didn't call complete_task (only used when lenient).
        answer_gate_factor: Score multiplier when the annotated answer does not
            match the actual answer (only used when lenient).

    Returns:
        float in [0.0, 1.0]: partial match score.
    """
    if not gt_diff or not actual_diff:
        return 0.0

    critical_changes = gt_diff.get("critical_changes", {})
    side_effects = gt_diff.get("side_effects", []) or []
    actual_db_changes = actual_diff.get("db_changes", {})

    # Track unmet soft gates as multiplicative penalties (lenient mode).
    gate_factor = 1.0

    # Completion / answer gates. In lenient mode these become multiplicative
    # penalties instead of hard zeros, so a DB-correct trajectory keeps signal.
    if gt_diff.get("task_must_complete", True):
        if not actual_diff.get("task_completed", False):
            if lenient_gates:
                gate_factor *= complete_gate_factor
            else:
                return 0.0

    gt_answer = gt_diff.get("answer")
    if gt_answer is not None and gt_answer != "<<NOT_GIVEN>>":
        actual_answer = actual_diff.get("answer")
        if not _values_match(gt_answer, actual_answer):
            if lenient_gates:
                gate_factor *= answer_gate_factor
            else:
                return 0.0

    # Table-set precision check: any actually-changed table must be in
    # critical_changes or side_effects.  When side_effects is empty we
    # cannot distinguish legitimate side-effect tables from spurious ones,
    # so skip the gate entirely (auto-downgrade).
    if strict_table_set and side_effects:
        allowed_tables = set(critical_changes.keys()) | set(side_effects)
        for table_name, table_data in actual_db_changes.items():
            if table_name in allowed_tables:
                continue
            if _actual_table_is_empty(table_data):
                continue
            # A spurious side-effect on an untracked table is a genuine error;
            # keep it hard-zero (not softened) — this is "did wrong extra work",
            # distinct from the completion/answer gates above.
            return 0.0

    if not critical_changes:
        return 1.0 * gate_factor

    # Partial match: count how many critical tables are fully satisfied.
    total_tables = len(critical_changes)
    matched_tables = 0

    for table_name, spec in critical_changes.items():
        if not isinstance(spec, dict):
            matched_tables += 1  # no spec = trivially satisfied
            continue

        change_type = spec.get("change_type", "added")
        match_fields = spec.get("match_fields", [])
        match_values = spec.get("match_values", [])
        expected_count = spec.get("count", len(match_values))
        tolerant_fields = spec.get("tolerant_fields") if _tolerance_enabled() else None

        actual_table = actual_db_changes.get(table_name, {})
        if not isinstance(actual_table, dict):
            actual_table = {}

        actual_records = actual_table.get(change_type, [])

        # Record count check: at least expected_count records must exist.
        if strict_record_count and expected_count is not None:
            if len(actual_records) < expected_count:
                continue  # too few records — this table not matched
        else:
            if expected_count and len(actual_records) < expected_count:
                continue

        # Negative bound on this critical table (mirrors gold ``len(updated)==0``
        # / ``len(removed)==0`` asserts in 65% of evaluators): a spurious op on a
        # critical table is over-acting and should hard-zero. BUT the gt_truth
        # annotator keeps only ONE change_type per table (it ``break``s after the
        # first non-empty op), so a task that legitimately both adds AND updates
        # the same table would only annotate one op. To avoid false-zeroing such
        # tasks, only treat an op as spurious when it is NOT itself annotated as a
        # critical change anywhere (i.e. the op is not the change_type of THIS
        # table and that table+op pair is not separately tracked). Conservative:
        # only fire on ``removed`` when not expected (deletes are the clear
        # over-action signal; spurious added/updated may be benign co-effects).
        # Only under AE_CRITICAL_DIFF_TOLERANCE; default behavior unchanged.
        if _tolerance_enabled() and change_type != "removed":
            if actual_table.get("removed"):
                return 0.0

        if not match_fields or not match_values:
            matched_tables += 1
            continue

        used_indices: Set[int] = set()
        all_matched = True
        for expected in match_values:
            idx = _find_matching_record(
                expected, actual_records, match_fields, used_indices,
                tolerant_fields=tolerant_fields,
            )
            if idx is None:
                all_matched = False
                break
            used_indices.add(idx)

        if all_matched:
            matched_tables += 1

    return (matched_tables / total_tables) * gate_factor


def answer_matches(gt_answer: Any, actual_answer: Any) -> bool:
    """Check if actual answer matches expected answer."""
    if gt_answer is None:
        return True
    return _values_match(gt_answer, actual_answer)
