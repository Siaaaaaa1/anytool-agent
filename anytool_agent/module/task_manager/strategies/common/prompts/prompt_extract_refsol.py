"""
anytool_agent/module/task_manager/strategies/common/prompts/prompt_extract_refsol.py
Module: prompt_extract_refsol.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
from typing import Optional, Sequence, Tuple

from anytool_agent.module.task_manager.env_profiles import EnvProfile
from anytool_agent.schema.task import TaskObjective
from anytool_agent.schema.trajectory import Trajectory
from .prompt_summarize import _get_action_observation_pair


AGENT_SUMMARIZE_SYSTEM_PROMPT = """# ROLE
You are an **AppWorld Reference Solution Expert**.
You read a **successful** agent execution trace and output **one** self-contained Python script in the `action_sequence` field: only real `apis.<app>.<method>(...)` calls (as in the trace), plus `profile` / `passwords` setup and `apis.supervisor.complete_task(...)`.

---

# HARD RULES (same spirit as exploration-time GT extraction)

1. **Start** with exactly once:
   - `profile = apis.supervisor.show_profile()`
   - `passwords = {a['account_name']: a['password'] for a in apis.supervisor.show_account_passwords()}`
2. **Logins** use `username=profile['email']` or `profile['phone_number']` as appropriate, and `password=passwords['<app>']` — **never** literal emails or passwords.
3. **No observation leaks**: do **not** paste emails, names, order/thread/payment/transaction IDs, or prices from observations as string/int literals unless that exact text is **verbatim in the USER TASK** block in the user message.
4. **IDs** must come from variables (API return values, list indexing, parsing) — not magic numbers copied from one run.
5. **`complete_task(answer=...)`** must use a **variable** or **f-string of variables**, not a bare literal answer string/number (unless the task truly needs no answer — then omit `answer` or use only `status='success'` per trace).
6. **API fidelity**: only APIs and patterns that appear in the trace; no invented helpers or non-AppWorld APIs.
7. **End** with `apis.supervisor.complete_task(...)`.

---

# BAD EXAMPLES — DO NOT OUTPUT CODE LIKE THIS

- `apis.gmail.login(username="user@example.invalid", password="example-password")`
- `apis.amazon.show_order(order_id=267, ...)`  # literal id from observation
- `apis.gmail.show_thread(email_thread_id=18833, ...)`  # literal id from observation
- `apis.supervisor.complete_task(status="success", answer="yes")`  when yes/no should come from computed variables

---

# OUTPUT FORMAT
Output **exactly one** block:

<task>
{
  "confidence": 0.9,
  "action_sequence": "# step0\\nprofile = ...\\n..."
}
</task>

The `action_sequence` value is a **JSON string** (escape newlines as `\\n` inside the JSON string if needed).

---

# GOOD EXAMPLE (AppWorld-style)

<task>
{
  "confidence": 0.9,
  "action_sequence": "# step0\\nprofile = apis.supervisor.show_profile()\\npasswords = {p['account_name']: p['password'] for p in apis.supervisor.show_account_passwords()}\\ngtok = apis.gmail.login(username=profile['email'], password=passwords['gmail'])['access_token']\\nthreads = apis.gmail.show_inbox_threads(access_token=gtok, query='order confirmation')\\nlatest = max(threads, key=lambda t: t['updated_at'])\\nthread_id = latest['email_thread_id']\\n# step1: use thread_id from API result, not a literal\\napis.gmail.show_thread(access_token=gtok, email_thread_id=thread_id)\\napis.supervisor.complete_task(status='success')"
}
</task>
"""


def get_task_summarize_prompt(
    trajectories: Sequence[Trajectory],
    old_objectives: Sequence[TaskObjective],
    profile: EnvProfile | None,
) -> tuple[str, str]:
    traj_text = ""
    idx = 0
    for traj in trajectories:
        pairs = _get_action_observation_pair(traj)
        traj_text += f"## Record {idx}\n"
        traj_text += "### History\n"
        for step_idx, history in enumerate(pairs):
            traj_text += f""">>> STEP {step_idx} <<<
<|ACTION|>
{history[0]}
<|END|>

<|OBSERVATION|>
{history[1]}
<|END|>
"""
        assert traj.reward is not None
        traj_text += f"### Reward: {traj.reward.outcome}\n{traj.reward.description}\n"
        idx += 1

    user_task_block = ""
    user_query: Optional[str] = None
    if old_objectives:
        first = old_objectives[0]
        if getattr(first, "task", None) is not None:
            q = getattr(first.task, "query", None)
            if isinstance(q, str) and q.strip():
                user_query = q.strip()

    if user_query:
        user_task_block = (
            "\n# USER TASK (AUTHORITATIVE — MUST SATISFY)\n\n"
            "The following is the **exact user instruction**. Your `action_sequence` MUST implement this intent "
            "(branches, time ranges, answers). The history below is assistant/tool steps only; opening user turns may be missing.\n\n"
            "```\n"
            + user_query
            + "\n```\n\n"
        )

    pref = (
        profile.get_task_preference_instruction()
        if profile is not None
        else "Follow the hard rules in the system prompt."
    )

    user_prompt = (
        "Please analyze the following successful interaction and produce **one** reference Python script "
        "in the specified `<task>` JSON format.\n"
        + user_task_block
        + "# Agent Execution History\n\n"
        + traj_text
        + "\n# Task / environment preferences\n\n"
        + pref
        + "\n\n# Now Start\n\n"
        "Extract the minimal successful path as `action_sequence`: same APIs as the trace, no observation literals, "
        "profile+passwords setup, end with `apis.supervisor.complete_task(...)`."
    )

    return AGENT_SUMMARIZE_SYSTEM_PROMPT, user_prompt


def parse_tasks_from_response(response: str) -> str | None:

    gts: list[str] = []
    try:
        import re

        task_matches = re.findall(r"<task>(.*?)</task>", response, re.DOTALL)

        for task_content in task_matches:
            t = json.loads(task_content)

            if (
                "confidence" not in t
                or "action_sequence" not in t
            ):
                continue
            ground_truth = t["action_sequence"]
            gts.append(ground_truth)

    except Exception as e:
        print(f"Error parsing tasks: {e}")

    if len(gts) != 0:
        return gts[0]
    else:
        return None
