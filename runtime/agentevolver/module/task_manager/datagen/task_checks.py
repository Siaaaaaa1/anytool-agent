from __future__ import annotations

import ast
import importlib.util
import os
import re
import sys
import threading
from typing import Any, Dict, List, Optional

from .api_catalog import ApiCatalog, get_catalog
from .grounding import check_grounding

_DIFF_UTILS = os.path.join(os.path.dirname(__file__), "..", "rewards", "db_diff_utils.py")
_TRUTH_DIFF = os.path.join(
    os.path.dirname(__file__), "..", "strategies", "api_driven", "gt_truth_critical_diff.py"
)

_LOAD_LOCK = threading.Lock()

def _load_module(name: str, path: str):

    with _LOAD_LOCK:
        if name in sys.modules:
            return sys.modules[name]
        spec = importlib.util.spec_from_file_location(name, os.path.abspath(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[name] = mod
        return mod

def compare_critical_diff(*args, **kwargs) -> float:
    return _load_module("_datagen_db_diff_utils", _DIFF_UTILS).compare_critical_diff(*args, **kwargs)

def build_critical_diff_from_truth(query: str, db_diff: dict) -> Optional[dict]:
    return _load_module("_datagen_truth_diff", _TRUTH_DIFF).build_critical_diff_from_truth(query, db_diff)

def strict_score(gt_diff: dict, actual: dict) -> float:
    return compare_critical_diff(
        gt_diff, actual, strict_table_set=True, strict_record_count=True, lenient_gates=False,
    )

NOOP_DIFF = {"db_changes": {}, "answer": None, "task_completed": True}

def _norm(s: Any) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().lower()

_DIGITS = re.compile(r"\d+")

def _digit_tokens(s: str) -> set:

    return {(d.lstrip("0") or "0") for d in _DIGITS.findall(s or "")}

_PATH_PREFIXES = ("apis.", "~/", "/", "./", "../")

def program_literals(program: str) -> List[str]:
    try:
        tree = ast.parse(program or "")
    except SyntaxError:
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value.strip()
            if len(v) >= 3 and not v.startswith(_PATH_PREFIXES):
                out.append(v)
        elif isinstance(node, ast.JoinedStr):
            parts = [p.value for p in node.values if isinstance(p, ast.Constant) and isinstance(p.value, str)]
            text = "".join(parts).strip()

            if len(text) >= 6 and not text.startswith(_PATH_PREFIXES):
                out.append(text)
    return out

def hidden_literals(query: str, program: str, gt_diff: Optional[dict]) -> List[str]:

    written = set()
    for spec in ((gt_diff or {}).get("critical_changes") or {}).values():
        if not isinstance(spec, dict) or spec.get("change_type") == "removed":
            continue
        fields = set(spec.get("match_fields") or [])
        for rec in spec.get("match_values") or []:
            if isinstance(rec, dict):
                for k, v in rec.items():
                    if k in fields and isinstance(v, str) and len(v.strip()) >= 3:
                        written.add(_norm(v))
    q = _norm(query)
    q_digits = _digit_tokens(q)
    hidden = []
    for lit in program_literals(program):
        n = _norm(lit)
        if not n or n in q:
            continue

        nk = _digit_tokens(n)

        if len(n) <= 12 and nk and nk <= q_digits:
            continue
        if n in written or any(n in w for w in written if len(n) >= 6):
            hidden.append(lit)
    return sorted(set(hidden))

def program_features(program: str, catalog: ApiCatalog) -> Dict[str, Any]:
    calls = catalog.calls_in(program)
    biz = [(a, n) for a, n in calls if a not in ("supervisor", "api_docs")]
    return {
        "n_calls": len(calls),
        "n_unique_apis": len(set(calls)),
        "n_biz_apis": len(set(biz)),
        "apps": sorted(catalog.apps_in(program)),
        "n_apps": len(catalog.apps_in(program)),
        "n_write_calls": len(catalog.write_calls(program)),
        "has_loop": bool(re.search(r"^\s*(for|while)\b", program or "", re.M)),
        "n_lines": len([l for l in (program or "").splitlines() if l.strip() and not l.strip().startswith("#")]),
    }

def check_task(
    query: str,
    sandbox_id: str,
    program: str,
    gt_diff: Optional[dict],
    replay: Optional[dict],
    catalog: Optional[ApiCatalog] = None,
    check_entities: bool = True,
    hidden_literal_rejects: bool = True,
) -> Dict[str, Any]:
    catalog = catalog or get_catalog()
    reasons: List[str] = []
    out: Dict[str, Any] = {}

    if not program or not program.strip():
        reasons.append("no_reference_program")
    else:
        try:
            ast.parse(program)
        except SyntaxError:
            reasons.append("program_syntax_error")
        unknown = catalog.unknown_calls(program)
        out["unknown_apis"] = unknown
        if unknown:
            reasons.append("program_unknown_api")
        out.update(program_features(program, catalog))

    if replay is None:
        reasons.append("not_replayed")
    else:
        if replay.get("exception"):
            reasons.append("replay_exception")
        elif not replay.get("exec_ok"):
            reasons.append("replay_execution_error")
        if not replay.get("task_completed"):
            reasons.append("replay_not_completed")

    gt_diff = gt_diff or {}
    out["has_evaluator"] = bool(gt_diff)
    cc = gt_diff.get("critical_changes") or {}
    out["evaluator_empty"] = not cc and gt_diff.get("answer") is None
    if not gt_diff:
        reasons.append("no_evaluator")
    elif out["evaluator_empty"]:
        reasons.append("evaluator_vacuous")
    if gt_diff and replay is not None and not replay.get("exception"):
        s = strict_score(gt_diff, replay)
        out["self_consistency"] = s
        if s < 1.0:
            reasons.append("reference_fails_own_evaluator")
        n = strict_score(gt_diff, NOOP_DIFF)
        out["noop_score"] = n
        if n > 0.0:
            reasons.append("evaluator_accepts_noop")

    hl = hidden_literals(query, program, gt_diff)
    out["hidden_literals"] = hl
    if hl:

        if hidden_literal_rejects:
            reasons.append("hidden_literal_requirement")
        else:
            out["hidden_literal_warning"] = True

    if check_entities and sandbox_id:
        g = check_grounding(query, sandbox_id, program=program, critical_gt_diff=gt_diff,
                            task_apps=out.get("apps"))
        out["entities_missing"] = g.missing
        out["entities_checked"] = g.checked
        if g.missing:
            reasons.append("entity_missing")

    out["reasons"] = reasons
    out["keep"] = not reasons
    return out
