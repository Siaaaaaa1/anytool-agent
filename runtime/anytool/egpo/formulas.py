"""Deterministic action scores for AppWorld interactions."""

from typing import Sequence

READ_API_PREFIXES = ("show_", "list_", "search_", "get_", "read_", "find_")


def reference_call_credit(api: str) -> float:
    """Base credit for a matched reference call, before repeat and scarcity weights."""
    if api == "apis.supervisor.complete_task":
        return 0.0
    if api.startswith("apis.api_docs."):
        return 0.5
    name = api.rsplit(".", 1)[-1]
    # Login retrieves a session token. Receipt downloads write files in AppWorld.
    if name.startswith(READ_API_PREFIXES) or name in {"login", "file_exists", "directory_exists"}:
        return 0.8
    return 1.0


def terminal_action_credit(outcome: float, step_count: int) -> float:
    if outcome == 1.0:
        return 1.0
    return -1.5 if step_count <= 5 else -1.0


def update_degenerate_run(history: list, calls: Sequence[str]) -> bool:
    sequence = history + (list(calls) or [None])
    history[:] = sequence[-2:]
    return any(a == b == c for a, b, c in zip(sequence, sequence[1:], sequence[2:]))
