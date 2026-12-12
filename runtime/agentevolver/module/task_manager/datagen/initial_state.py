from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Set

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
DEFAULT_DATA_DIR = os.path.join(os.environ.get("APPWORLD_ROOT",
    os.path.join(_REPO_ROOT, "env_service", "environments", "appworld")), "data")

APPS = [
    "amazon", "file_system", "gmail", "phone", "simple_note",
    "splitwise", "spotify", "todoist", "venmo",
]

_PUBLIC_TABLES = {
    ("amazon", "products"), ("amazon", "sellers"),
    ("spotify", "songs"), ("spotify", "albums"), ("spotify", "artists"),
}
_OWNER_COLUMNS = ("user_id", "sender_id", "receiver_id", "payer_id", "assignee_id")

_CHILD_LINKS = {
    ("todoist", "sections"): ("project_id", "projects"),
    ("todoist", "sub_tasks"): ("task_id", "tasks"),
    ("spotify", "playlist_songs"): ("playlist_id", "playlists"),
    ("amazon", "order_items"): ("order_id", "orders"),
    ("splitwise", "expense_shares"): ("expense_id", "expenses"),
}
_SKIP_TEXT_COLUMNS = {"record_hash", "password", "created_at", "updated_at"}

def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()

@dataclass
class VisibleState:
    task_id: str
    supervisor: Dict[str, str]
    user_ids: Dict[str, int] = field(default_factory=dict)

    text: Dict[str, str] = field(default_factory=dict)

    person_names: Set[str] = field(default_factory=set)
    person_tokens: Set[str] = field(default_factory=set)
    emails: Set[str] = field(default_factory=set)

    @property
    def all_text(self) -> str:
        return "\n".join(self.text.values())

    def contains(self, needle: str, apps: Optional[Iterable[str]] = None) -> bool:
        n = _norm(needle)
        if not n:
            return True
        hay = [self.text.get(a, "") for a in apps] if apps else [self.all_text]
        return any(n in h for h in hay)

    def has_person(self, name: str) -> bool:
        n = _norm(name)
        if n in self.person_names:
            return True
        toks = n.split()
        return bool(toks) and all(t in self.person_tokens for t in toks)

def _load_app_db(data_dir: str, task_id: str, app: str) -> Optional[sqlite3.Connection]:
    base = os.path.join(data_dir, "base_dbs", f"{app}.db")
    if not os.path.exists(base):
        return None
    src = sqlite3.connect(f"file:{base}?mode=ro", uri=True)
    mem = sqlite3.connect(":memory:")
    src.backup(mem)
    src.close()
    diff = os.path.join(data_dir, "tasks", task_id, "dbs", f"{app}.jsonl")
    if os.path.exists(diff) and os.path.getsize(diff) > 0:
        with open(diff, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sql, params, many = json.loads(line)
                if many:
                    mem.executemany(sql, params)
                else:
                    mem.execute(sql, params)
    mem.row_factory = sqlite3.Row
    return mem

def _tables(con: sqlite3.Connection) -> List[str]:
    return [
        r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' "
            "AND name NOT LIKE '%fts%' AND name != 'sqlite_sequence'"
        )
    ]

def _columns(con: sqlite3.Connection, table: str) -> List[str]:
    return [r[1] for r in con.execute(f"PRAGMA table_info({table})")]

def _row_text(row: sqlite3.Row, cols: List[str]) -> str:
    parts = []
    for c in cols:
        if c in _SKIP_TEXT_COLUMNS or c.endswith("_id") or c == "id":
            continue
        v = row[c]
        if v is None or isinstance(v, (int, float)) and not isinstance(v, bool):
            continue
        parts.append(str(v))
    return " | ".join(parts)

def _supervisor(data_dir: str, task_id: str) -> Dict[str, str]:
    with open(os.path.join(data_dir, "tasks", task_id, "specs.json"), encoding="utf-8") as f:
        return json.load(f).get("supervisor", {})

_STATE_LOCKS: Dict[str, "threading.Lock"] = {}
_STATE_LOCKS_GUARD = threading.Lock()

def load_visible_state(task_id: str, data_dir: str = DEFAULT_DATA_DIR) -> VisibleState:

    with _STATE_LOCKS_GUARD:
        lock = _STATE_LOCKS.setdefault(task_id, threading.Lock())
    with lock:
        return _load_visible_state(task_id, data_dir)

@lru_cache(maxsize=256)
def _load_visible_state(task_id: str, data_dir: str = DEFAULT_DATA_DIR) -> VisibleState:
    sup = _supervisor(data_dir, task_id)
    state = VisibleState(task_id=task_id, supervisor=sup)
    email = (sup.get("email") or "").lower()
    phone = str(sup.get("phone_number") or "")
    state.emails.add(email)
    for key in ("first_name", "last_name"):
        if sup.get(key):
            state.person_tokens.add(_norm(sup[key]))

    for app in APPS:
        con = _load_app_db(data_dir, task_id, app)
        if con is None:
            continue
        ucols = _columns(con, "users")
        uid = None
        if "email" in ucols and email:
            r = con.execute("SELECT id FROM users WHERE lower(email)=?", (email,)).fetchone()
            uid = r[0] if r else None
        if uid is None and "phone_number" in ucols and phone:
            r = con.execute("SELECT id FROM users WHERE phone_number=?", (phone,)).fetchone()
            uid = r[0] if r else None
        if uid is None:
            con.close()
            continue
        state.user_ids[app] = uid

        texts: List[str] = []
        owned_ids: Dict[str, Set[int]] = {}
        counterpart_ids: Set[int] = set()
        for table in _tables(con):
            if table == "users":
                continue
            cols = _columns(con, table)
            if (app, table) in _PUBLIC_TABLES:
                rows = con.execute(f"SELECT * FROM {table}").fetchall()
            else:
                owner = [c for c in _OWNER_COLUMNS if c in cols]
                if not owner:
                    continue
                where = " OR ".join(f"{c}=?" for c in owner)
                rows = con.execute(f"SELECT * FROM {table} WHERE {where}", [uid] * len(owner)).fetchall()
                for r in rows:
                    for c in owner:
                        if r[c] is not None and r[c] != uid:
                            counterpart_ids.add(r[c])
            owned_ids[table] = {r["id"] for r in rows if "id" in cols}
            texts.extend(_row_text(r, cols) for r in rows)

        for (a, child), (fk, parent) in _CHILD_LINKS.items():
            if a != app or parent not in owned_ids or not owned_ids[parent]:
                continue
            cols = _columns(con, child)
            ids = sorted(owned_ids[parent])
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                q = f"SELECT * FROM {child} WHERE {fk} IN ({','.join('?' * len(chunk))})"
                texts.extend(_row_text(r, cols) for r in con.execute(q, chunk))

        if app == "phone":

            for kind in ("text", "voice"):
                q = (
                    f"SELECT g.message, g.sender_id, g.receiver_id FROM global_{kind}_messages g "
                    f"JOIN user_{kind}_messages u ON u.global_{kind}_message_id = g.id "
                    f"WHERE u.user_id = ?"
                )
                for msg, s, r in con.execute(q, (uid,)):
                    texts.append(str(msg))
                    counterpart_ids.update(x for x in (s, r) if x is not None and x != uid)
            for r in con.execute("SELECT first_name, last_name, email FROM contacts WHERE user_id=?", (uid,)):
                full = _norm(f"{r[0] or ''} {r[1] or ''}")
                state.person_names.add(full)
                state.person_tokens.update(full.split())
                if r[2]:
                    state.emails.add(str(r[2]).lower())
        if app == "gmail":
            for (ids_json, names_s, names_r, emails_s, emails_r) in con.execute(
                "SELECT email_ids, sender_names, recipient_names, sender_email_addresses, "
                "recipient_email_addresses FROM user_email_threads WHERE user_id=?", (uid,)
            ):
                for blob in (names_s, names_r):
                    for n in json.loads(blob or "[]"):
                        state.person_names.add(_norm(n))
                        state.person_tokens.update(_norm(n).split())
                for blob in (emails_s, emails_r):
                    state.emails.update(str(e).lower() for e in json.loads(blob or "[]"))
                ids = json.loads(ids_json or "[]")
                if ids:
                    q = f"SELECT subject, body FROM emails WHERE id IN ({','.join('?' * len(ids))})"
                    texts.extend(f"{s} | {b}" for s, b in con.execute(q, ids))

        if counterpart_ids:
            cols = [c for c in ("first_name", "last_name", "email") if c in ucols]
            ids = sorted(counterpart_ids)
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                q = f"SELECT {', '.join(cols)} FROM users WHERE id IN ({','.join('?' * len(chunk))})"
                for r in con.execute(q, chunk):
                    full = _norm(f"{r['first_name'] or ''} {r['last_name'] or ''}")
                    state.person_names.add(full)
                    state.person_tokens.update(full.split())
                    if "email" in cols and r["email"]:
                        state.emails.add(str(r["email"]).lower())
        state.text[app] = _norm("\n".join(texts))
        con.close()
    return state
