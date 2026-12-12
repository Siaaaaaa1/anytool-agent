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

    if not isinstance(text, str):
        return str(text)
    text = unicodedata.normalize("NFC", text)
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text

def _values_match(expected: Any, actual: Any, tolerance: Optional[float] = None) -> bool:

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

    for i, actual in enumerate(actual_records):
        if i in used_indices:
            continue
        if _record_matches(expected_fields, actual, match_fields, tolerant_fields):
            return i
    return None

def _actual_table_is_empty(actual_table: Any) -> bool:

    if not isinstance(actual_table, dict):
        return True
    for k in ("added", "updated", "removed"):
        if actual_table.get(k):
            return False
    return True

def _binary_outcome_enabled() -> bool:

    return os.environ.get("AE_CRITICAL_DIFF_BINARY", "").strip().lower() in (
        "1", "true", "yes", "on")

def _finalize_outcome(score: float) -> float:

    if _binary_outcome_enabled():
        return 1.0 if score >= 1.0 else 0.0
    return score

def compare_critical_diff(
    gt_diff: Dict[str, Any],
    actual_diff: Dict[str, Any],
    strict_table_set: bool = True,
    strict_record_count: bool = True,
    lenient_gates: bool = True,
    complete_gate_factor: float = 0.5,
    answer_gate_factor: float = 0.5,
) -> float:

    if not gt_diff or not actual_diff:
        return _finalize_outcome(0.0)

    if gt_diff.get("schema"):
        from anytool.outcomes import SCHEMA, matches
        return float(gt_diff["schema"] == SCHEMA and matches(gt_diff, actual_diff))

    critical_changes = gt_diff.get("critical_changes", {})
    side_effects = gt_diff.get("side_effects", []) or []
    actual_db_changes = actual_diff.get("db_changes", {})

    gate_factor = 1.0

    if gt_diff.get("task_must_complete", True):
        if not actual_diff.get("task_completed", False):
            if lenient_gates:
                gate_factor *= complete_gate_factor
            else:
                return _finalize_outcome(0.0)

    gt_answer = gt_diff.get("answer")
    if gt_answer is not None and gt_answer != "<<NOT_GIVEN>>":
        actual_answer = actual_diff.get("answer")
        if not _values_match(gt_answer, actual_answer):
            if lenient_gates:
                gate_factor *= answer_gate_factor
            else:
                return _finalize_outcome(0.0)

    if strict_table_set and side_effects:
        allowed_tables = set(critical_changes.keys()) | set(side_effects)
        for table_name, table_data in actual_db_changes.items():
            if table_name in allowed_tables:
                continue
            if _actual_table_is_empty(table_data):
                continue

            return _finalize_outcome(0.0)

    if not critical_changes:
        return _finalize_outcome(1.0 * gate_factor)

    total_tables = len(critical_changes)
    matched_tables = 0

    for table_name, spec in critical_changes.items():
        if not isinstance(spec, dict):
            matched_tables += 1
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

        if strict_record_count and expected_count is not None:
            if len(actual_records) < expected_count:
                continue
        else:
            if expected_count and len(actual_records) < expected_count:
                continue

        if _tolerance_enabled() and change_type != "removed":
            if actual_table.get("removed"):
                return _finalize_outcome(0.0)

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

    score = (matched_tables / total_tables) * gate_factor

    return _finalize_outcome(score)

def answer_matches(gt_answer: Any, actual_answer: Any) -> bool:

    if gt_answer is None:
        return True
    return _values_match(gt_answer, actual_answer)
