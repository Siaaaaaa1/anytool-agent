"""
anytool_agent/module/task_manager/strategies/api_driven/gt_truth_critical_diff.py
Ground truth critical diff analysis.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import os
import re
from typing import Any, Dict, Optional

_SEMANTIC_DATE = re.compile(r"^(due|start|end|scheduled|deadline|reminder)_date$", re.I)
_MONEY_FIELD = re.compile(
    r"(^|_)(amount|balance|price|total|cost|paid|subtotal|fee|venmo_balance)$", re.I
)
_MONEY_TOLERANCE = 1.0


def _tolerance_enabled() -> bool:
    return os.environ.get("AE_CRITICAL_DIFF_TOLERANCE", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _money_tolerant_fields(clean_recs) -> Dict[str, float]:





    out: Dict[str, float] = {}
    for rec in clean_recs:
        if not isinstance(rec, dict):
            continue
        for k, v in rec.items():
            if k in out:
                continue
            if _MONEY_FIELD.search(k) and isinstance(v, float):
                out[k] = _MONEY_TOLERANCE
    return out
_NONDET_NAME = re.compile(
    r"(^|_)(id|ids|token|code|expiry|expir|hash|session|otp|uuid)$"
    r"|verification|password_reset|_at$|timestamp|created|updated"
    r"|(^|_)(date|time)$",
    re.I,
)

_ACTION_VERBS = (
    "delete", "remove", "send", "add", "create", "update", "mark", "move",
    "archive", "like", "cancel", "pay", "record", "post", "edit", "rename",
    "share", "upload", "download", "logout", "log out", "clear", "set",
)


def _is_deterministic_field(k: str, v: Any) -> bool:

    if _SEMANTIC_DATE.search(k):
        pass
    elif _NONDET_NAME.search(k):
        return False
    if isinstance(v, (dict, list)):
        return False
    if isinstance(v, str) and len(v) > 200:
        return False
    return True


def build_critical_diff_from_truth(
    user_query: str,
    db_diff: Dict[str, Any],
) -> Optional[Dict[str, Any]]:





    if not db_diff or not isinstance(db_diff, dict) or "error" in db_diff:
        return None

    db_changes = db_diff.get("db_changes") or {}
    if not db_changes:
        q = (user_query or "").lower()
        is_action = any(v in q for v in _ACTION_VERBS)
        return {
            "critical_changes": {},
            "side_effects": [],
            "answer": db_diff.get("answer"),
            "task_must_complete": True,
            "reasoning": "no DB changes detected (gt_truth)",
            "is_vacuous_gt": is_action,
        }

    all_tables = [
        tb for tb, ch in db_changes.items()
        if any(ch.get(op) for op in ("added", "updated", "removed"))
    ]
    new_cc: Dict[str, Any] = {}
    for tb in all_tables:
        ch = db_changes[tb]
        for op in ("added", "updated", "removed"):
            recs = ch.get(op, [])
            if not recs:
                continue
            clean_recs = []
            det_fields = set()
            for r in recs:
                if not isinstance(r, dict):
                    continue
                cr = {k: v for k, v in r.items() if _is_deterministic_field(k, v)}
                clean_recs.append(cr)
                det_fields |= set(cr.keys())
            det_fields = sorted(det_fields)
            if det_fields:
                new_cc[tb] = {
                    "change_type": op,
                    "count": len(recs),
                    "match_fields": det_fields,
                    "match_values": clean_recs,
                }
                if _tolerance_enabled():
                    tf = _money_tolerant_fields(clean_recs)
                    if tf:
                        new_cc[tb]["tolerant_fields"] = tf
            else:
                new_cc[tb] = {"change_type": op, "count": len(recs),
                              "match_fields": [], "match_values": []}
            break

    return {
        "critical_changes": new_cc,
        "side_effects": sorted(all_tables),
        "answer": db_diff.get("answer"),
        "task_must_complete": True,
        "reasoning": f"[gt_truth] real GT tables={all_tables}, match_fields excl id/time/token",
    }
