from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set

from .initial_state import VisibleState, load_visible_state

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_QUOTE_RE = re.compile(r"(?:'|\u2018)([^'\u2019]{2,80})(?:'|\u2019)(?!\w)|(?:\"|\u201c)([^\"\u201d]{2,80})(?:\"|\u201d)")
_CAP_SEQ_RE = re.compile(r"\b([A-Z][a-zA-Z0-9&'\-]+(?:\s+(?:of|the|and|&|for|a)?\s*[A-Z][a-zA-Z0-9&'\-]+){1,3})\b")
_CREATION_CUE_RE = re.compile(
    r"(titled|named|called|entitled|saying|that says|reads|with (?:the )?(?:note|message|title|"
    r"description|text|comment|subject|body|caption|label|tag|content)|tagged|rename(?:d)? (?:it )?to|"
    r"change (?:it|my name|the name|the title) to|set (?:it|the \w+) to)\s*[:\-]?\s*$",
    re.I,
)
_APP_WORDS = {
    "Venmo", "Spotify", "Gmail", "Splitwise", "Todoist", "Amazon", "Simple Note", "SimpleNote",
    "File System", "Phone", "Premium", "Prime",
}
_STOP_CAPS = {
    "I", "My", "The", "A", "An", "Please", "Can", "Could", "Would", "Also", "Then", "If", "When",
    "For", "From", "To", "In", "On", "At", "Of", "And", "Or", "But", "Send", "Create", "Delete",
    "Add", "Remove", "Find", "Show", "Tell", "Check", "Make", "Update", "Move", "Like", "Play",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August", "September",
    "October", "November", "December", "Jan", "Feb", "Mar", "Apr", "Jun", "Jul", "Aug", "Sep",
    "Sept", "Oct", "Nov", "Dec",
}

@dataclass
class GroundingResult:
    ok: bool
    missing: List[str] = field(default_factory=list)
    checked: List[str] = field(default_factory=list)
    exempt: List[str] = field(default_factory=list)

def _written_values(critical_gt_diff: Optional[dict]) -> Set[str]:
    out: Set[str] = set()
    cc = (critical_gt_diff or {}).get("critical_changes") or {}
    for spec in cc.values():
        if not isinstance(spec, dict) or spec.get("change_type") == "removed":
            continue
        for rec in spec.get("match_values") or []:
            if isinstance(rec, dict):
                for v in rec.values():
                    if isinstance(v, str) and v.strip():
                        out.add(v.strip().lower())
    return out

def literal_app_scopes(program: str) -> Dict[str, Set[str]]:

    scopes: Dict[str, Set[str]] = {}
    try:
        tree = ast.parse(program or "")
    except SyntaxError:
        return scopes
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute)
                and isinstance(f.value.value, ast.Name) and f.value.value.id == "apis"):
            continue
        app = f.value.attr
        args = list(node.args) + [kw.value for kw in node.keywords]
        for a in args:
            if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.strip():
                scopes.setdefault(a.value.strip().lower(), set()).add(app)
    return scopes

def _after_creation_cue(query: str, start: int) -> bool:
    return bool(_CREATION_CUE_RE.search(query[max(0, start - 60):start]))

def _is_written(handle: str, written: Set[str]) -> bool:
    h = handle.strip().lower()
    if h in written or any(h in w for w in written):
        return True
    toks = h.split()
    return len(toks) > 1 and all(any(t == w or t in w.split() for w in written) for t in toks)

def extract_handles(query: str) -> List[tuple]:

    out = []
    for m in _EMAIL_RE.finditer(query):
        out.append(("email", m.group(0), m.start()))
    quoted_spans = []
    for m in _QUOTE_RE.finditer(query):
        text = (m.group(1) or m.group(2) or "").strip()
        if text and not _EMAIL_RE.fullmatch(text):
            out.append(("quoted", text, m.start()))
            quoted_spans.append((m.start(), m.end()))
    for m in _CAP_SEQ_RE.finditer(query):
        if any(s <= m.start() < e for s, e in quoted_spans):
            continue
        words = m.group(1).split()
        while words and words[0] in _STOP_CAPS:
            words = words[1:]
        text = " ".join(words)
        if len(words) < 2 or text in _APP_WORDS or any(w in _APP_WORDS for w in words):
            continue
        out.append(("name", text, m.start()))
    return out

def check_grounding(
    query: str,
    sandbox_id: str,
    program: str = "",
    critical_gt_diff: Optional[dict] = None,
    task_apps: Optional[Iterable[str]] = None,
    state: Optional[VisibleState] = None,
) -> GroundingResult:
    state = state or load_visible_state(sandbox_id)
    written = _written_values(critical_gt_diff)
    scopes = literal_app_scopes(program)
    apps = sorted(set(task_apps or [])) or None
    res = GroundingResult(ok=True)
    for kind, text, start in extract_handles(query or ""):
        low = text.lower()
        if _is_written(text, written) or (kind != "email" and _after_creation_cue(query, start)):
            res.exempt.append(text)
            continue
        res.checked.append(text)
        if kind == "email":
            found = low in state.emails or state.contains(low)
        else:
            scope = scopes.get(low) or apps
            found = state.contains(low, scope) or (kind == "name" and state.has_person(text))
        if not found:
            res.missing.append(text)
    res.ok = not res.missing
    return res
