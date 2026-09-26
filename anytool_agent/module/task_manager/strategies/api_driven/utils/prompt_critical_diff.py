"""
anytool_agent/module/task_manager/strategies/api_driven/utils/prompt_critical_diff.py
Prompt critical diff analysis utilities.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
import re
from typing import Optional, Tuple


CRITICAL_DIFF_SYSTEM_PROMPT = """# ROLE
You are an **AppWorld Task Evaluator**. You annotate which database changes
are *required* by a user task vs which are incidental side effects.

The annotation drives a deterministic binary (0/1) grader at training time:
- A future agent's run is graded 1.0 only if it reproduces the **critical**
  changes you mark; **side-effect** tables are ignored.
- Be conservative on "critical": if a change isn't directly demanded by the
  user's instruction, prefer marking it as a side effect.

# WHAT COUNTS AS A SIDE EFFECT
- Notifications auto-fired by the platform (e.g. `venmo.Notification`)
- Cart / address / wishlist intermediates that aren't the final goal
- File/directory housekeeping that isn't the user's explicit deliverable
- Any record whose creation is a byproduct of an unrelated API call
- Read flags / view counts / login timestamps

# WHAT COUNTS AS A CRITICAL CHANGE
- The exact records the user asked to create / update / delete
- Records carrying the values the user specified (amounts, recipients,
  dates, descriptions, etc.)
- The supervisor task answer, when the user asked a question

# FIELD-LEVEL GUIDANCE
For each critical record, list **all semantic fields** whose values are
dictated by the user intent or by the surrounding context the user
referenced. Be GENEROUS, not minimal — every field that is "wrong if
different" must appear in match_fields.

Include:
- Direct user-specified values (amounts, recipients, descriptions, dates,
  notes, message bodies, etc.)
- Foreign-key fields that identify "who/what" the action targets
  (receiver_id, product_id, address_id, payment_card_id, user_id, ...)
- Boolean/enum modifiers the user implied (private vs public, gift-wrap,
  read vs unread, ordered_quantity, payment_card vs ...)
- Quantities, prices, taxes, discounts that follow from the user request

Exclude ONLY:
- System auto-fields: `id`, `created_at`, `updated_at`, `record_hash`,
  `model_hash_id`, `password`
- Content/body fields: `content`, `file_content`, `receipt_file_content` —
  these are too long for exact matching and vary across valid solutions.
  For file operations, match on `path`, `name`, `user_id` instead.
  For notes, match on `title`, `user_id`, `pinned` instead.
- Truly opaque platform-internal fields the user could not possibly
  control (e.g. internal status codes that vary across equivalent runs)

Rule of thumb: a future agent that gets every match_field right must have
done EXACTLY what the user asked. If a different value on a field would
still satisfy the user, you may omit it; otherwise include it.

For typical AppWorld records, expect 4-7 match_fields per critical table,
not 1-2. Under-annotation makes the grader too lenient.

# OUTPUT FORMAT
Respond with a single JSON object inside a ```json``` fence:

```json
{
  "critical_changes": {
    "<app.Table>": {
      "change_type": "added" | "updated" | "removed",
      "count": <int, expected number of records of this change_type>,
      "match_fields": ["<field1>", "<field2>", ...],
      "match_values": [
        {"<field1>": <value>, "<field2>": <value>, ...},
        ...
      ]
    },
    ...
  },
  "side_effects": ["<app.Table>", ...],
  "answer": <null | string | number | bool>,
  "task_must_complete": <true | false>,
  "reasoning": "<one sentence: why these are the critical changes>"
}
```

# RULES
- `match_values` length MUST equal `count`.
- For `change_type: "added"`, `match_values` describes records the agent must add.
- For `change_type: "removed"`, `match_values` describes records the agent must delete.
- For `change_type: "updated"`, `match_values` describes the post-update field values.
- Use `null` for `answer` unless the user task asks for a value.
- Set `task_must_complete: true` when the user expects an explicit
  `complete_task(status='success')` call (almost always true).
- **`side_effects` must be EXHAUSTIVE**: list EVERY table that appears in
  the DB diff but is not a critical change. The grader uses
  `critical_changes ∪ side_effects` as the set of allowed-to-change tables
  — any actually-changed table not in this union will cause a failure.
  When in doubt, add the table to `side_effects` rather than omit it.

# EXAMPLE

User task: "Send a payment request of $25 to my roommate Bob with the note 'lunch'."

DB diff:
- venmo.PaymentRequest: added=[{receiver_id: 42, amount: 25.0, description: "lunch", private: false}]
- venmo.Notification: added=[{user_id: 42, type: "payment_request", read: false}]
- supervisor.Task: status="success", answer=null

Output:
```json
{
  "critical_changes": {
    "venmo.PaymentRequest": {
      "change_type": "added",
      "count": 1,
      "match_fields": ["sender_id", "receiver_id", "amount", "description", "private"],
      "match_values": [
        {"sender_id": 7, "receiver_id": 42, "amount": 25.0, "description": "lunch", "private": false}
      ]
    }
  },
  "side_effects": ["venmo.Notification"],
  "answer": null,
  "task_must_complete": true,
  "reasoning": "User asked to create one payment request with specific sender/recipient/amount/description/privacy; the notification is auto-fired by the platform and listed as a side effect so the grader does not penalise it."
}
```
"""


def _smart_truncate_diff(db_diff: dict, max_chars: int = 30000) -> str:
    """Serialize db_diff with intelligent truncation.

    Prioritizes added/removed records over updated ones, and truncates
    per-table when the total exceeds max_chars.
    """
    full_str = json.dumps(db_diff, indent=2, ensure_ascii=False, default=str)
    if len(full_str) <= max_chars:
        return full_str

    db_changes = db_diff.get("db_changes", {})
    overhead = json.dumps({k: v for k, v in db_diff.items() if k != "db_changes"},
                          indent=2, ensure_ascii=False, default=str)
    budget = max_chars - len(overhead) - 500

    priority_order = ["added", "removed", "updated"]
    truncated_changes = {}
    used = 0

    for table_name in sorted(db_changes.keys()):
        table_data = db_changes[table_name]
        if not isinstance(table_data, dict):
            continue

        table_result = {}
        for change_type in priority_order:
            records = table_data.get(change_type, [])
            if not records:
                table_result[change_type] = []
                continue

            kept = []
            for rec in records:
                rec_str = json.dumps(rec, ensure_ascii=False, default=str)
                if used + len(rec_str) + 100 > budget:
                    remaining = len(records) - len(kept)
                    if remaining > 0:
                        kept.append({"_truncated": f"{remaining} more {change_type} records omitted"})
                    break
                kept.append(rec)
                used += len(rec_str) + 50
            table_result[change_type] = kept

        truncated_changes[table_name] = table_result

    result = {k: v for k, v in db_diff.items() if k != "db_changes"}
    result["db_changes"] = truncated_changes
    final = json.dumps(result, indent=2, ensure_ascii=False, default=str)
    if len(final) > max_chars:
        final = final[:max_chars] + "\n  ...truncated]"
    return final


def get_critical_diff_prompt(
    user_query: str,
    db_diff: dict,
    trajectory_summary: Optional[str] = None,
) -> Tuple[str, str]:
    """Build (system, user) prompts for critical-change annotation."""

    db_diff_str = _smart_truncate_diff(db_diff, max_chars=30000)

    traj_block = ""
    if trajectory_summary and trajectory_summary.strip():
        snippet = trajectory_summary.strip()
        if len(snippet) > 5000:
            snippet = snippet[:5000] + "\n... (truncated)"
        traj_block = (
            "\n# Strong-model API call summary (for context only — do not copy IDs from here)\n"
            f"```\n{snippet}\n```\n"
        )

    user_prompt = f"""# USER TASK
```
{user_query.strip()}
```

# DATABASE DIFF (initial → after strong-model execution)
```json
{db_diff_str}
```
{traj_block}
# Instructions
Identify the *critical* changes that a future agent MUST reproduce, and the
*side effects* that should be ignored. Output a single JSON object as
specified in the system prompt.
"""

    return CRITICAL_DIFF_SYSTEM_PROMPT, user_prompt


def parse_critical_diff_response(response: str) -> Optional[dict]:
    """Extract the JSON object from the LLM response. Returns None on failure."""
    if not response:
        return None

    fence_match = re.search(r"```json\s*(.*?)\s*```", response, re.DOTALL | re.IGNORECASE)
    candidate = fence_match.group(1) if fence_match else response

    try:
        result = json.loads(candidate)
    except json.JSONDecodeError:
        brace_match = re.search(r"\{.*\}", candidate, re.DOTALL)
        if not brace_match:
            return None
        try:
            result = json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            return None

    if not isinstance(result, dict):
        return None
    if "critical_changes" not in result:
        return None
    if not isinstance(result.get("critical_changes"), dict):
        return None

    result.setdefault("side_effects", [])
    result.setdefault("answer", None)
    result.setdefault("task_must_complete", True)

    for table, spec in list(result["critical_changes"].items()):
        if not isinstance(spec, dict):
            del result["critical_changes"][table]
            continue
        spec.setdefault("change_type", "added")
        spec.setdefault("match_fields", [])
        spec.setdefault("match_values", [])
        spec.setdefault("count", len(spec.get("match_values") or []))

    return result
