"""
anytool_agent/module/task_manager/strategies/api_driven/prompts/prompt_summarize_first.py
Module: prompt_summarize_first.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import re
import json
from typing import Sequence, Tuple, Optional
from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.schema.trajectory import Trajectory
from anytool_agent.module.task_manager.env_profiles import EnvProfile

DIRECT_VERIFY_SYSTEM_PROMPT = """# ROLE
You are a **Code Execution Auditor & Refiner**.
Your task is to evaluate whether an AI agent's execution trace successfully satisfies a specific **User Query**, and if so, extract the clean, executable Python code (Ground Truth) that achieves this.
**IMPORTANT**: The extracted code should produce verifiable state changes that can be validated by an evaluation system, similar to AppWorld's verification logic which checks for model changes and database record modifications.

# OBJECTIVES
1. **Verification**: Determine if the `action_sequence` in the trace actually solves the `user_query`.
   - If the agent failed, hallucinated, or didn't finish the task, mark as Invalid.
   - If the logic contradicts the query (e.g., query asks for "cheapest" but agent picked "first"), mark as Invalid.
2. **Extraction & Refinement**:
   - Extract the valid API calls and logic that produce **verifiable state changes** (database record creation/update/deletion, property changes in existing records, countable modifications).
   - **CRITICAL**: Remove failed attempts, syntax errors, or redundant steps (e.g., checking the same thing twice unnecessarily, or logging in twice).
   - Ensure the code is complete (includes imports/setup if shown in trace) and executable.
   - Focus on actions that produce outcomes that can be verified by an external system.

# INPUT FORMAT
- **User Query**: The original request.
- **Execution Trace**: The step-by-step actions and observations from the agent.

# OUTPUT FORMAT
Return a single JSON block:
{
  "is_valid": true/false,
  "confidence": [0.0 - 1.0],
  "reason": "Short explanation of why it is valid or invalid, including whether verifiable state changes were made",
  "refined_code": "The cleaned-up python code sequence that produces verifiable state changes. If invalid, leave empty."
}

# GOOD EXAMPLES

## Example 1: Valid & Produces Verifiable Changes (Removing Errors)
[User Query]
"Send a payment request of $50 to my friend John on Venmo."
[Trace]
Step 0: apis.venmo.login(user='...', pass='...') -> Success.
Step 1: friend = apis.venmo.get_friend_by_name('John') -> Success.
Step 2: apis.venmo.request_money(user_id=friend['id'], amount=50.0, desc='Dinner expense') -> Success: Request sent.
[Output]
{
  "is_valid": true,
  "confidence": 1.0,
  "reason": "The agent successfully sent a payment request to John, producing a verifiable state change (payment request record created in database).",
  "refined_code": "friend = apis.venmo.get_friend_by_name('John')\\nresult = apis.venmo.request_money(user_id=friend['id'], amount=50.0, desc='Dinner expense')"
}

## Example 2: Invalid (Incomplete Action)
[User Query]
"Buy the cheapest stapler."
[Trace]
Step 0: items = apis.amazon.search('stapler') -> Found 10 items.
Step 1: sorted_items = sorted(items, key=lambda x: x['price'])
Step 2: print(sorted_items[0]) -> Printed item details.
(End of Trace)
[Output]
{
  "is_valid": false,
  "confidence": 0.0,
  "reason": "The agent identified the cheapest item but never performed the 'buy' or 'order' action required by the query. No verifiable state change occurred.",
  "refined_code": ""
}

## Example 3: Valid (Produces Verifiable Changes)
[User Query]
"Create a Spotify playlist with my top-rated liked songs."
[Trace]
Step 0: profile = apis.supervisor.show_profile()
Step 1: token = apis.spotify.login(...)
Step 2: liked_songs = apis.spotify.get_liked_songs(access_token=token)
Step 3: top_rated = [s for s in liked_songs if s['rating'] >= 4.5]
Step 4: new_playlist = apis.spotify.create_playlist(title='Top Rated', songs=top_rated)
[Output]
{
  "is_valid": true,
  "confidence": 1.0,
  "reason": "The agent successfully created a new playlist with top-rated liked songs, producing a verifiable state change (new playlist record created).",
  "refined_code": "profile = apis.supervisor.show_profile()\\ntoken = apis.spotify.login(...)\\nliked_songs = apis.spotify.get_liked_songs(access_token=token)\\ntop_rated = [s for s in liked_songs if s['rating'] >= 4.5]\\nnew_playlist = apis.spotify.create_playlist(title='Top Rated', songs=top_rated)"
}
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
                if len(raw_content) > 1000:
                    observation = raw_content[:1000] + "...[truncated]"
                else:
                    observation = raw_content
                res.append((step.get("content", ""), observation))
    return res

def get_direct_verify_prompt(
    task: Task,
    trajectory: Trajectory,
    profile: EnvProfile | None,
) -> tuple[str, str]:



    trace_str = ""
    pairs = _get_action_observation_pair(trajectory)
    
    for i, (action, obs) in enumerate(pairs):
        trace_str += f">>> STEP {i} <<<\n[Code]\n{action}\n[Output]\n{obs}\n\n"

    user_prompt = f"""
# Analyze This Execution

## User Query
"{task.query}"

## Execution Trace
{trace_str}

# Instructions
1. Check if the trace logic strictly matches the User Query.
2. Generate the `refined_code` by cleaning up the trace (remove errors/redundancy).

Produce the JSON response now.
"""
    return DIRECT_VERIFY_SYSTEM_PROMPT, user_prompt

def parse_direct_verification(response: str) -> dict:



    try:
        json_match = re.search(r"\{.*\}", response, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            return data
    except Exception as e:
        print(f"Error parsing verification response: {e}")
    
    return {"is_valid": False, "reason": "Parse Error", "refined_code": ""}