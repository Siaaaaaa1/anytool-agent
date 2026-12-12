"""Outcome contracts for the curated AppWorld tasks.

Only per-row digests and route names leave the checker. The ordinary snapshot
still feeds the generator and the original paper reward.
"""
from __future__ import annotations

import hashlib
import json
import re

SCHEMA = "appworld-curated-v1"
OPERATIONS = ("added", "updated", "removed")


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)


def _digest(value):
    return hashlib.sha256(_encode(value).encode()).hexdigest()


def _canonical_row(table, operation, record, position):
    row = dict(record)
    if operation == "added":
        row.pop("id", None)
        if table == "spotify.PlaylistSong":
            row["position"] = position
            row.pop("added_at", None)
        if table in {"spotify.PlaylistLike", "spotify.SongLike"}:
            row.pop("liked_at", None)
        if table == "venmo.Notification" and row.get("type") in {
            "payment_request_received", "received_money",
        }:
            # The business rows and recipients are checked separately. New
            # request IDs can differ when the same transfers run in another order.
            row["data"] = {
                k: v for k, v in row["data"].items() if k not in {"payment_request_id", "transaction_id"}
            }
    if table == "venmo.PaymentRequest":
        for field in ("denied_at", "approved_at"):
            if field in row:
                row[field] = row[field] is not None
    if table == "phone.Alarm" and isinstance(row.get("repeat_days"), list):
        row["repeat_days"] = sorted(row["repeat_days"])
    if table == "file_system.File" and row.get("tilde_path") == "~/documents/friends_backup.txt":
        # JSON whitespace and key ordering do not change a contact backup.
        try:
            row["content"] = json.loads(row["content"])
        except (KeyError, TypeError, ValueError):
            pass
    return row


def fingerprints(changes):
    """Compare multisets, retaining identities for edits and deletions."""
    output = {}
    for table, operations in changes.items():
        for op in OPERATIONS:
            records = operations.get(op, [])
            if not records:
                continue
            if table == "spotify.PlaylistSong" and op == "added":
                records = sorted(records, key=lambda r: r["id"])
            hashes = sorted(
                _digest(_canonical_row(table, op, row, i)) for i, row in enumerate(records)
            )
            output.setdefault(table, {})[op] = hashes
    return output


def snapshot_changes(models, skip_fields):
    """Serialize both views from the same model pair. Let snapshot failures propagate."""
    changes = {}
    private = {}
    for table in sorted(models.changed_model_names()):
        operations = models.changed_records(table)
        changes[table] = {}
        private[table] = {}
        for op, records in zip(OPERATIONS, operations, strict=True):
            full = []
            public = []
            for record in records:
                row = {}
                for key, value in record.__dict__.items():
                    if key.startswith("_") or (key in skip_fields and key not in {"id", "content", "file_content"}):
                        continue
                    try:
                        json.dumps(value)
                    except (TypeError, ValueError):
                        value = str(value)
                    row[key] = value
                full.append(row)
                public.append({k: v for k, v in row.items() if k not in skip_fields})
            private[table][op] = full
            changes[table][op] = public
    return changes, fingerprints(private)


def _path(value):
    return re.sub(r"^/home/[^/]+/", "~/", str(value or ""))


def request_evidence(requests):
    """Record read routes and backup ordering without retaining tokens or payloads."""
    reads = set()
    files = {}
    verified = set()
    unsafe = False
    deletions = 0
    for call in requests:
        method, url = call["method"].lower(), call["url"]
        data = call.get("data") or {}
        if method == "get":
            reads.add(re.sub(r"/[0-9]+(?=/|$)", "/{}", url))
        if method == "post" and url == "/file_system/file":
            path = _path(data.get("file_path"))
            files[path] = "contacts"
            verified.discard(path)
        if method == "get" and re.fullmatch(r"/splitwise/expenses/\d+/file", url):
            path = _path(data.get("download_to_file_path"))
            files[path] = url
            verified.discard(path)
        if method == "get" and url == "/file_system/file":
            path = _path(data.get("file_path"))
            if path in files:
                verified.add(path)
        if method == "delete" and url.startswith("/phone/contacts/"):
            deletions += 1
            unsafe |= "~/documents/friends_backup.txt" not in verified
        if method == "delete" and re.fullmatch(r"/splitwise/expenses/\d+/file", url):
            deletions += 1
            unsafe |= not any(files[path] == url for path in verified)
    return {"reads": sorted(reads), "backup_before_delete": bool(deletions) and not unsafe}


def matches(expected, actual):
    """All conditions are mandatory, including for read-only and mixed tasks."""
    if actual.get("error") or actual.get("task_completed") is not True:
        return False
    changes = expected.get("critical_changes")
    if not isinstance(changes, dict) or changes != actual.get("verified_state"):
        return False
    if expected.get("backup_before_delete") and actual.get("backup_before_delete") is not True:
        return False
    target = expected.get("answer")
    if target is None:
        return bool(changes)
    answer = actual.get("answer")
    if type(answer) not in (float, int) or answer != target:
        return False
    # At least one supporting read in each required group. This rejects a
    # constant guess without prescribing a particular Python implementation.
    groups = expected.get("read_groups")
    routes = set(actual.get("reads") or [])
    return bool(groups) and all(routes.intersection(group) for group in groups)
