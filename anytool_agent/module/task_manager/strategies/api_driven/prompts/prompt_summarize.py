"""
anytool_agent/module/task_manager/strategies/api_driven/prompts/prompt_summarize.py
Module: prompt_summarize.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
from typing import Optional, Sequence, Tuple
import re
from anytool_agent.module.task_manager.env_profiles import EnvProfile
from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.schema.trajectory import Trajectory

# ===========================================

AGENT_SUMMARIZE_SYSTEM_PROMPT = """# ROLE
You are a **Reverse Engineering Expert for API Interactions**.
Your job is to analyze an agent's code execution trace and precisely reconstruct the **User Intent** that would necessitate *exactly* these API calls and logic.
**IMPORTANT**: Your reconstructed task should result in observable state changes that can be verified by an evaluation system, similar to AppWorld's verification logic which checks for model changes and database record modifications.

---

# OBJECTIVES
1. **Trace-to-Intent Mapping**: The generated `query` must be solvable **strictly** using the logic shown in the `action_sequence`.
2. **Logic Consistency**:
   - If the code filters by "price < 20", the query MUST include "under $20".
   - If the code loops until a specific song is found, the query MUST imply "find X".
   - If the code *only* checks a value but doesn't change it, the query CANNOT be "change X".
3. **Verifiable State Changes**: The generated task should result in clear, measurable changes in the system state that can be validated (like AppWorld verifies database record modifications).
4. **Natural Abstraction**: While the logic must be exact, the *referencing* must be human (use attributes, not IDs).
5. **Goal-Oriented Query (Critical)**: The reconstructed query must describe WHAT the user wants, not HOW to achieve it. Even though you are reading the code trace, the output query must sound like a real person stating a goal — not a person describing API call steps.
   -  BAD: "Retrieve my profile details using my phone number to sign up for Simple Note, then search voice messages for Support Team conversations."
     (This translates the API call sequence into English steps.)
   -  GOOD: "Sign me up for Simple Note and check if Support Team has left me any recent voicemails."
     (This states the goal. The steps are implicit.)
   -  BAD: "First get my account info, then find notes containing my name, then delete them."
     (Explicit step enumeration — real users don't talk like this.)
   -  GOOD: "Remove any of my Simple Note entries that contain my personal contact information."
     (Natural goal statement.)

---

# CRITICAL RULES (STRICT ADHERENCE REQUIRED)

## 1. Natural Referencing (No IDs)
- **NEVER** use database IDs, UUIDs, or internal codes in the `query`.
- **USE** descriptive attributes found in the logic (e.g., "the cheapest one", "emails from Mom", "my amazon cart").
- **Example**:
  - Code: `if item['id'] == 'B08X': buy()` -> Query: "Buy the item I was looking at" (Too vague) -> "Buy the specific item ID B08X" (BANNED) -> **Correct**: "Buy the specific item I selected" or describe its attributes if visible in context.

## 2. Scope & Capability Match
- The query must NOT ask for more than what was performed.
- **Example**:
  - History: Agent searches for "stapler" and adds the *first one* to cart.
  -  Query: "Buy the best rated stapler." (The agent didn't sort by rating).
  -  Query: "Search for a stapler and buy the first one you see."

## 3. Criteria Over Constants
- Users give **constraints**; the Agent finds the **values**.
- **Example**:
  - History: `msgs = list_messages(); target = [m for m in msgs if m['sender'] == 'Boss']`
  -  Query: "Read the message with ID 999."
  -  Query: "Read the last message from my Boss."

## 4. Verifiable Actions
- Ensure the task results in **observable state changes** that can be verified:
  - Database record creation/update/deletion (e.g., new playlist created, payment request sent, email replied to)
  - Property changes in existing records (e.g., music player cursor position, task status changed)
  - Countable modifications (e.g., items moved from one list to another, notifications sent)
- **Example**:
  -  Good: "Move all items with rating above 4 from my wishlist to cart" (creates verifiable changes: items in different lists)
  -  Poor: "Just browse my wishlist" (no verifiable state change occurs)

## 5. No Spoilers / Information Asymmetry
- Do NOT include the *result* of a query in the *question*.
- **Example**:
  - History: Agent checks weather -> Returns "Rainy".
  -  Query: "Confirm that it is rainy."
  -  Query: "Check the weather."

## 6. API Fidelity & Completeness (Code Construction)
- **The code must match the actual APIs used in the provided trace.** Do not invent new methods or properties.
- **Do not hallucinate helper functions that don't exist.** Use raw Python logic (loops, list comprehensions) and the raw API calls visible in the trace.
- **Include every single API call required (login, search, filter, iterate, action).** Do not skip setup steps, pagination, or authentication calls if they were present in the trace.

---

# OUTPUT FORMAT
For each identified task, output exactly one block in this format:

<task>
{
  "query": "[A natural user request that strictly matches the API logic AND results in verifiable state changes]",
  "confidence": [0.0 - 1.0],
  "action_sequence": "[The COMPLETE, EXECUTABLE sequence of Python API calls derived from the history. The code must match the actual APIs used in the provided trace. Include every single API call required (login, search, filter, iterate, action) without hallucinating helper functions.]"
}
</task>

---

# GOOD EXAMPLES (Logic <-> Query Match with Verifiable Changes)

<task>
{
  "query": "Make me a Spotify playlist called 'My Most Played Album Songs' containing only the most-played song from each album in my library.",
  "confidence": 0.85,
  "action_sequence": "# step0: Login and setup\\nprofile = apis.supervisor.show_profile()\\npasswords = {p['account_name']: p['password'] for p in apis.supervisor.show_account_passwords()}\\ntoken = apis.spotify.login(username=profile['email'], password=passwords['spotify'])['access_token']\\n\\n# step1: Get all albums (paginated)\\nalbums = [item for i in range(10) for item in apis.spotify.show_album_library(page_index=i, access_token=token)]\\n\\n# step2: Create target playlist\\nnew_playlist = apis.spotify.create_playlist(access_token=token, title='My Most Played Album Songs')\\n\\n# step3: Process albums and find best songs\\nfor album in albums:\\n    songs = apis.spotify.show_album(album_id=album['album_id'])['songs']\\n    # Find song with max play_count\\n    best_song = max(songs, key=lambda s: apis.spotify.show_song(song_id=s['id'])['play_count'])\\n    apis.spotify.add_song_to_playlist(access_token=token, playlist_id=new_playlist['playlist_id'], song_id=best_song['id'])\\n\\napis.supervisor.complete_task(status='success')"
}
</task>

<task>
{
  "query": "Send a $50 payment request to my friend John on Venmo.",
  "confidence": 1.0,
  "action_sequence": "# step0: Get friend list and find John\\nfriends = apis.venmo.list_friends()\\njohn = next(f for f in friends if f['name'] == 'John')\\n\\n# step1: Send payment request\\nrequest = apis.venmo.request_money(user_id=john['id'], amount=50.0, description='Dinner expense')\\n\\napis.supervisor.complete_task(status='success')"
}
</task>

<task>
{
  "query": "How much have I paid in phone bills on Venmo this year?",
  "confidence": 1.0,
  "action_sequence": "# step0\\ntransactions = apis.venmo.list_transactions(year=2023)\\n# step1\\n[logic filtering note='phone bill' and summing amounts]..."
}
</task>

<task>
{
  "query": "Create a Gmail filter that marks emails from my boss as important.",
  "confidence": 0.9,
  "action_sequence": "# step0: Login and find boss email\\nprofile = apis.supervisor.show_profile()\\nboss_email = apis.contacts.search_contacts(query='boss')['email']\\n\\n# step1: Create filter\\nfilter_id = apis.gmail.create_filter(sender=boss_email, importance='high')\\n\\napis.supervisor.complete_task(status='success')"
}
</task>

<task>
{
  "query": "Find the cheapest insect repellent that arrives within 5 days.",
  "confidence": 1.0,
  "action_sequence": "# step0\\nitems = apis.amazon.search('insect repellent')\\n# step1\\n[logic filtering delivery_days<=5]\\n# step2\\n[logic sorting by price]"
}
</task>
"""


def _get_action_observation_pair(traj: Trajectory) -> list[tuple[str, str]]:



    res = []
    for idx, step in enumerate(traj.steps):
        role = step.get("role", "unknown")
        if role == "assistant" and idx + 1 < len(traj.steps):
            next_step = traj.steps[idx + 1]
            next_role = next_step.get("role", "unknown")
            
            if next_role in ["tool", "user"]:
                raw_content = next_step.get("content", "")
                if len(raw_content) > 800:
                    observation = raw_content[:800] + "...[truncated]"
                else:
                    observation = raw_content
                res.append((step.get("content", ""), observation))
            else:
                continue
    return res


def get_task_summarize_prompt(
    trajectories: Sequence[Trajectory],
    old_objectives: str,
    profile: EnvProfile | None,
) -> tuple[str, str]:



    x = ""
    idx = 0
    for traj in trajectories:
        pairs = _get_action_observation_pair(traj)
        x += f"## Record {idx}\n"
        x += f"### History\n"
        for step_idx, history in enumerate(pairs):
            x+=f""">>> STEP {step_idx} <<<
<|ACTION|>
{history[0]}
<|END|>

<|OBSERVATION|>
{history[1]}
<|END|>
"""
        if traj.reward is not None:
            outcome = getattr(traj.reward, 'outcome', 'N/A')
            desc = getattr(traj.reward, 'description', '')
            x += f"### Reward: {outcome}\n{desc}\n"
        idx += 1

    user_prompt = f"""Please analyze the following agent interaction sequence and reconstruct the user task.

# Actual Interaction History
{x}

# Task Requirements
{profile.get_task_preference_instruction() if profile is not None else "Please follow the instructions to generate tasks."}

# AppWorld Validation Logic (CRITICAL)
Based on real AppWorld tasks, the generated query should correspond to a task that would produce verifiable state changes detectable by an evaluation system. Common validation patterns include:
1. **State Change Validation**: Creating/updating/deleting records in specific models (e.g., payment requests, playlist additions, file operations)
2. **Attribute Validation**: Checking if created/modified records meet specific criteria (e.g., amount, genre, follower count)
3. **Answer Validation**: Simply confirming the correctness of a calculated answer
4. **Model Change Tracking**: Verifying which specific model types were modified during execution

# Constraints for Task Abstraction (STRICT)
1. **Grounded in Action**: The generated query must be solvable **using ONLY the API calls and logic shown above**. Do not hallucinate requirements that the code didn't actually check (e.g., don't say "red shoes" if the code only searched "shoes").
2. **Natural Descriptions**: Use relative terms (e.g., "my last email", "the cheapest option") derived from the code's sorting/filtering logic.
3. **No Database IDs**: Do NOT include specific IDs like `thread_123` or `product_B00X`.
4. **No Spoilers**: Do not put the answer/result in the question.
5. **Verifiable Outcomes**: The query should lead to actions that produce detectable, verifiable state changes similar to AppWorld validation patterns.
6. **API Coverage**: The query should imply the need for the specific APIs used (e.g., if `apis.spotify` and `apis.gmail` were both used, the query should likely involve both).

# Now Start

Identify the user intent that strictly aligns with this execution path. The generated task should produce outcomes that could be validated by a system similar to AppWorld. Output in the specified XML/JSON format.
"""
    return AGENT_SUMMARIZE_SYSTEM_PROMPT, user_prompt


def parse_tasks_from_response(seed_task: Task, response: str) -> list[TaskObjective]:



    tasks: list[TaskObjective] = []
    try:
        task_matches = re.findall(r"<task>(.*?)</task>", response, re.DOTALL)

        if not task_matches:
            task_matches = re.findall(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", response, re.DOTALL)

        for task_content in task_matches:
            try:
                clean_content = task_content.replace("```json", "").replace("```", "").strip()
                t = json.loads(clean_content)
            except json.JSONDecodeError:
                continue

            if (
                "query" not in t
                or "action_sequence" not in t
            ):
                continue
            
            current_task = seed_task.copy()
            current_task.query = t["query"]
            current_task.open_query = True
            
            conf = t.get("confidence", 1.0)
            try:
                conf = float(conf)
            except:
                conf = 1.0

            x = TaskObjective(
                task=current_task,
                confidence=conf,
                reward=None,
            )
            x.ground_truth = t["action_sequence"]
            tasks.append(x)

    except Exception as e:
        print(f"Error parsing tasks: {e}")

    return tasks