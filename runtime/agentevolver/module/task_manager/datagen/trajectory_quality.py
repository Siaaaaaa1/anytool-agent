from __future__ import annotations

import ast
import re
from collections import Counter
from typing import Any, Dict, List, Optional

from .api_catalog import ApiCatalog, get_catalog

_CODE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)
_ID_KEY_RE = re.compile(r"""["'](\w+_id)["']\s*:""")
_PAGE_LIMIT_RE = re.compile(r"page_limit\s*=\s*(\d+)")
_MISSING_RE = re.compile(
    r"does not exist|doesn't exist|not available in your account|['\"]exists['\"]\s*:\s*(?:False|false)"
    r"|\bNo [\w' -]{2,40} (?:found|exists?)\b|\bFound 0\b|\bnot found\b",
    re.I,
)
_DESTRUCTIVE_PREFIX = ("delete_", "remove_", "deny_", "cancel_", "unfollow", "subscribe_", "reset_password")

_INSTRUCTION_BOILERPLATE = "If initial search yields no results"

_ZERO_RESULT_RE = re.compile(
    r"\bFound 0\b|\bfound 0\b|\breturned 0\b"
    r"|\bTotal(?:\s+\w+){0,4}[:=]\s*0\b|\bno (?:results?|matches)\b"
    r"|\b0 (?:results?|matches|notes?|items?|logs?|entries|folders?|files?|songs?|directories)\b",
    re.I,
)
_WRITE_CALL_RE = re.compile(
    r"apis\.(\w+)\.(create|update|append|add|set|mark|move|copy|delete|remove|"
    r"rename|send|post|like|unlike|pin|unpin|archive|star|play|pause|follow|"
    r"unfollow|approve|deny|cancel|book|transfer|pay|subscribe|unsubscribe)\w*\(",
    re.I,
)
_SUBMITS_ANSWER_RE = re.compile(
    r"""complete_task\s*\(\s*(?:status\s*=\s*['"]\w+['"]\s*,\s*)?answer\s*=""", re.I,
)

_CONTENT_KWARGS = {"content", "body", "text", "note", "message", "comment", "description"}

def _empty_content_calls(code: str) -> List[str]:

    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return []
    last: Dict[str, Any] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    last[t.id] = node.value
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):

            last.pop(node.target.id, None)

    def is_empty(v) -> bool:
        if isinstance(v, ast.Constant):
            return isinstance(v.value, str) and not v.value.strip()
        if isinstance(v, ast.List):
            return not v.elts
        if isinstance(v, ast.Dict):
            return not v.keys
        return False

    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute)
                and isinstance(f.value.value, ast.Name) and f.value.value.id == "apis"):
            continue
        app, api = f.value.attr, f.attr
        if app in ("supervisor", "api_docs"):
            continue
        if not _WRITE_CALL_RE.search(f"apis.{app}.{api}("):
            continue
        for kw in node.keywords:
            if not kw.arg or kw.arg.lower() not in _CONTENT_KWARGS:
                continue
            if is_empty(kw.value):
                out.append(f"{app}.{api}({kw.arg}=empty)")
            elif isinstance(kw.value, ast.Name) and is_empty(last.get(kw.value.id)):
                out.append(f"{app}.{api}({kw.arg}={kw.value.id}<-'')")
    return out

def _code_blocks(text: str) -> List[str]:
    return [c for c in _CODE_RE.findall(text or "")]

def appworld_blocks(messages: List[Dict[str, Any]]) -> List[str]:
    blocks = []
    for m in messages:
        if m.get("role") == "assistant":
            blocks.extend(_code_blocks(m.get("content") or ""))
    return blocks

def check_appworld_trajectory(
    messages: List[Dict[str, Any]], catalog: Optional[ApiCatalog] = None
) -> Dict[str, Any]:
    catalog = catalog or get_catalog()
    reasons: List[str] = []
    unknown = set()
    n_env_errors = 0
    pagination_stops = []
    destructive_after_missing = []
    missing_seen = None
    steps = 0
    malformed = False
    last_completed = False

    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        steps += 1
        blocks = _code_blocks(m.get("content") or "")
        code = "\n".join(blocks)
        if len(blocks) != 1 or not code.strip() or m["content"].count("```") != 2:
            malformed = True
        last_completed = False
        try:
            tree = ast.parse(code)
            last_completed = any(
                isinstance(node, ast.Call) and ast.unparse(node.func) == "apis.supervisor.complete_task"
                for node in ast.walk(tree)
            )
        except (SyntaxError, ValueError):
            malformed = True
        unknown.update(catalog.unknown_calls(code))
        obs = ""
        if i + 1 < len(messages) and messages[i + 1].get("role") in ("user", "tool"):
            obs = messages[i + 1].get("content") or ""
        if "No API named" in obs or "Traceback (most recent call last)" in obs:
            n_env_errors += 1

        calls = catalog.calls_in(code)
        if missing_seen is not None:
            for a, n in calls:
                spec = catalog.get(a, n)
                if spec is not None and spec.is_write and n.startswith(_DESTRUCTIVE_PREFIX):
                    destructive_after_missing.append(f"{a}.{n}")

        paged = [(a, n) for a, n in calls if (catalog.get(a, n) or None) and catalog.get(a, n).is_paginated]
        if paged and "page_index" not in code and not re.search(r"^\s*(for|while)\b", code, re.M):
            ids = Counter(_ID_KEY_RE.findall(obs))
            if ids:
                limit_m = _PAGE_LIMIT_RE.search(code)
                spec = catalog.get(*paged[0])
                limit = int(limit_m.group(1)) if limit_m else (spec.default_page_limit or 5)
                if ids.most_common(1)[0][1] == limit:
                    pagination_stops.append(f"{paged[0][0]}.{paged[0][1]}")

        is_doc_lookup = "apis.api_docs." in code
        clean_obs = "\n".join(
            l for l in obs.splitlines()
            if not re.search(r"No APIs? (named|with name)|Traceback|Exception:|\"description\":", l)
        )
        if missing_seen is None and not is_doc_lookup and _MISSING_RE.search(clean_obs):
            missing_seen = i

    all_code = "\n".join(appworld_blocks(messages))

    _obs_msgs = [m for m in messages if m.get("role") in ("user", "tool")]
    all_obs = "\n".join(
        m.get("content") or "" for m in _obs_msgs[1:]
        if _INSTRUCTION_BOILERPLATE not in (m.get("content") or ""))
    empty_calls = _empty_content_calls(all_code)
    if empty_calls:
        vacuous = "writes_empty_content"
    elif _ZERO_RESULT_RE.search(all_obs):

        vacuous = ("" if _SUBMITS_ANSWER_RE.search(all_code)
                   else "vacuous_action_after_empty_result"
                   if _WRITE_CALL_RE.search(all_code)
                   else "vacuous_no_action_after_empty_result")
    else:
        vacuous = ""
    if malformed:
        reasons.append("malformed_action")
    if unknown:
        reasons.append("unknown_api_call")
    if vacuous:
        reasons.append(vacuous)
    if pagination_stops:
        reasons.append("incomplete_pagination")
    if destructive_after_missing:
        reasons.append("destructive_after_missing_data")
    if messages and messages[-1].get("role") != "assistant":
        reasons.append("ends_without_assistant")
    elif not last_completed:
        reasons.append("no_complete_task")
    return {
        "keep": not reasons,
        "reasons": reasons,
        "unknown_apis": sorted(unknown),
        "n_env_errors": n_env_errors,
        "pagination_stops": pagination_stops,
        "destructive_after_missing": destructive_after_missing,
        "n_assistant_steps": steps,
        "vacuous": vacuous,
        "empty_content_calls": empty_calls,
    }
