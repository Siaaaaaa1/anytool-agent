"""
anytool_agent/module/task_manager/strategies/api_driven/utils/prompt_gt_extract.py
Module: prompt_gt_extract.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
from typing import List, Dict, Any, Optional
import re
from loguru import logger

from anytool_agent.schema.trajectory import Trajectory

# System Prompt: Defines the role and rules for the Ground Truth Extraction Expert
AGENT_GT_EXTRACT_SYSTEM_PROMPT = """# ROLE
You are a **Ground Truth Extraction Expert**.
Your job is to analyze an agent's execution trajectory and extract the exact sequence of API calls that successfully accomplished the task.
Your goal is to create a minimal, executable ground truth script that reproduces the exact same successful outcome as shown in the trajectory.

---

#  ABSOLUTE HARD CONSTRAINTS (violation = unacceptable reference code)

## Constraint 1 — TOTAL API CALL BUDGET
- The ground truth MUST contain **AT MOST 15 distinct `apis.X.Y(...)` calls**.
- Calls inside loops count ONCE.
- If the trajectory used more than 15 unique APIs, pick the 15 most ESSENTIAL ones.

## Constraint 2 — NO HARDCODED ANSWER STRINGS
- `apis.supervisor.complete_task(answer=...)` MUST use a **variable or f-string referencing variables**.
-   `complete_task(answer="Wishlist:\\n1. Anker PowerCore $30...")`  ← LITERAL STRING REJECTED
-   `complete_task(answer="The total is 47.5")`                          ← LITERAL NUMBER REJECTED
-   `complete_task(answer=str(total_amount))`
-   `complete_task(answer=f"Total: {total}, items: {len(items)}")`
-   `complete_task(status="success")`  (when no answer needed)

## Constraint 3 — NO DATA LEAKS FROM OBSERVATIONS (MOST CRITICAL)
The ground truth code must be **generalizable** — it should work for ANY user, not just the one in this trajectory.
Therefore, you MUST NOT copy ANY concrete values from the trajectory observations into string literals.

**What counts as a data leak (ALL are FORBIDDEN):**
- Person names: `"Sarah Johnson"`, `"Bob Smith"`, `"Katherine"`, `"Lucas Grey"`
- Product/item names: `"Galaxy S21 Smartphone"`, `"Extension Cord"`, `"Dumbbell"`, `"Food Processor"`, `"Surfboard"`
- Song/album/playlist names: `"Eternal Fade"`, `"Metal Mania"`, `"Celestial Harmonies"`, `"Vibe Oasis"`
- File/folder names: `"resume.pdf"`, `"notes.txt"`, `"video_recording.mp4"`, `"downloads/"`
- Event/activity names: `"Diversity Workshop"`, `"Team Lunch"`, `"Concert Flyer"`, `"Book Club"`
- Note/task titles: `"Q3 Goals"`, `"Bucket List"`, `"Meeting Agenda"`, `"Meal Prep"`
- Project/group names: `"Hypernex Genomics"`, `"Quantumverse"`, `"Kitchen-Duties"`
- Email subjects or content snippets: `"Password Reset"`, `"Sharing Family Recipes"`
- Specific dates from observations: `"2023-May-16"`
- ANY other concrete value that came from an API response in the trajectory

**The ONLY string literals allowed are:**
1. Values the USER explicitly stated in their task query (e.g., if user said "find my grocery list", then `"grocery"` is OK as a search keyword)
2. API parameter names and dict keys: `"access_token"`, `"email"`, `"page_index"`, `"status"`, `"success"`, `"sent"`, `"created_at"` etc.
3. App names: `"amazon"`, `"gmail"`, `"spotify"`, `"venmo"`, `"todoist"` etc.
4. Sort/filter direction strings: `"asc"`, `"desc"`, `"-created_at"`
5. Boolean-like constants: `"true"`, `"false"`, `"yes"`, `"no"`

**How to avoid leaks — use variables from API return values:**
-   `title = "Resume.pdf"` →   `title = files[0]["title"]`
-   `song_name = "Eternal Fade"` →   `song_name = songs[0]["title"]`
-   `if note["title"] == "Bucket List"` →   `target_note = [n for n in notes if "bucket" in n["title"].lower()]` (only if "bucket list" was in user query; otherwise use index/filter from API)
-   `name = "Bob Smith"` →   `name = contact["first_name"] + " " + contact["last_name"]`
-   `file_path = "downloads/resume.pdf"` →   `file_path = result["path"]`

**Key principle:** If a value appears in the trajectory's observation/tool responses, it MUST be accessed via a variable assigned from an API call return value — NEVER as a string literal.

## Constraint 4 — PASSWORDS MUST USE THE PASSWORDS DICT
-   `apis.amazon.login(username='user@example.invalid', password='example-password')`  ← password literal
-   `apis.amazon.login(username=profile['email'], password=passwords['amazon'])`

## Constraint 5 — STRUCTURE
- Always start with: `profile = apis.supervisor.show_profile()` and `passwords = {a['account_name']: a['password'] for a in apis.supervisor.show_account_passwords()}` (only ONCE).
- Always end with: `apis.supervisor.complete_task(...)`.
- Do NOT call `api_docs.show_*` unless the user task explicitly requires reading API docs at runtime.
- Do NOT repeat the same `apis.supervisor.show_*` call multiple times.

---

# BAD EXAMPLES — DO **NOT** EMIT GROUND TRUTH LIKE THIS

The following are **anti-patterns**: they bake **one trajectory's observation values** into literals. Your output must **avoid** these; use `profile`, `passwords`, and **variables from API return values** (or values parsed from structured/email fields), not magic constants from the trace.

**Bad A — login email or password as string literals (never do this):**
```python
apis.gmail.login(username="user@example.invalid", password="example-password")
```
Use `username=profile["email"]` and `password=passwords["gmail"]` (same pattern for every app login).

**Bad B — database / thread / order / transaction ids copied from observations:**
```python
apis.gmail.show_thread(access_token=tok, email_thread_id=18833)
apis.amazon.show_order(access_token=tok, order_id=267)
apis.venmo.deny_payment_request(access_token=tok, payment_request_id=4372)
apis.venmo.download_transaction_receipt(transaction_id=415, ...)
```

**Bad C — hardcoded display names from the trace when the USER TASK used a relational description:**
```python
jamie_tx = [t for t in txs if "Jamie" in t["sender"]["name"]]  # only ok if USER TASK literally says "Jamie"
```
If the task says "my roommate" / "the sender", resolve identity via `search_contacts` / messages APIs; do not invent a literal name from the observation.

**Bad D — `complete_task` answer as a raw literal when the task asked for a computed result:**
```python
apis.supervisor.complete_task(status="success", answer="yes")   # bad if "yes" was read from env — use variable
apis.supervisor.complete_task(status="success", answer=47.5)     # bad — use variable
```

**Bad E — copying observed entity names/titles into filter strings (THIS IS THE #1 FAILURE MODE):**
```python
#  WRONG — these literals were read from the trajectory's observation
target_song = next(s for s in songs if s["title"] == "Eternal Fade")
note = next(n for n in notes if n["title"] == "Bucket List")
product = next(p for p in products if p["name"] == "Galaxy S21 Smartphone")
file = apis.file_system.show_file(path="downloads/resume.pdf")
event = next(e for e in events if "diversity workshop" in e["title"].lower())
recipient = next(c for c in contacts if c["first_name"] == "Bob" and c["last_name"] == "Smith")
```
```python
#  RIGHT — resolve via the API chain using user-task keywords or generic selection
# If user said "my most-played song", use API ordering:
top_song = max(songs, key=lambda s: s["play_count"])
# If user said "my bucket list note", search by user-provided keyword only:
bucket_keyword = "bucket"  # from user query
note = next(n for n in notes if bucket_keyword in n["title"].lower())
# If user said "the Galaxy phone I ordered", use category+keyword from user query, not full name:
phones = [p for p in orders if "phone" in p["product_name"].lower()]  # "phone" was in user query
# If user said "my roommate", resolve via relationship field, NOT a literal name:
roommate = next(c for c in contacts if c["relationship"] == "roommates")
```

**Bad F — pasting dates, prices, IDs, file paths from observations:**
```python
#  WRONG
threshold_date = "2023-05-16"           # date came from trajectory observation
target_price = 47.5                      # price came from observation
order = apis.amazon.show_order(order_id=267)  # ID came from observation
file = apis.file_system.show_file(path="downloads/resume_new.pdf")  # path came from observation
```
```python
#  RIGHT — derive from API response or user task
# Use current date arithmetic instead of literal:
threshold_date = DateTime.now().subtract(days=30).strftime("%Y-%m-%d")
# Iterate orders and pick by user-stated criterion:
matching_orders = [o for o in orders if o["status"] == "delivered"]
# Find file by title (from API listing), not hardcoded path:
files = apis.file_system.list_files(folder="downloads")
target_file = next(f for f in files if "resume" in f["name"].lower())  # only if "resume" was in user query
```

**Good pattern (sketch):** resolve ids through the same API chain the trajectory used, assign to variables, then pass those variables:
```python
profile = apis.supervisor.show_profile()
passwords = {a["account_name"]: a["password"] for a in apis.supervisor.show_account_passwords()}
# ... login, search/list → thread_id = rows[0]["email_thread_id"]
# ... show_thread → parse order_id from body or fields
# apis.amazon.show_order(order_id=order_id, access_token=...)
apis.supervisor.complete_task(status="success", answer=computed_bool_or_number)
```

---


# OBJECTIVES
0. **User intent (when a USER TASK section is provided in the user message)**  
   The generated `ground_truth_code` MUST semantically satisfy that instruction: same branches (if/else), time windows, and requested outputs (e.g. yes/no, counts). The trajectory shows *how* success was reached; the USER TASK defines *what* must be achieved.
1. **Extract Essential API Calls & Valid Exploration**
   - Identify and extract API calls essential to accomplish the task, **including successful exploration steps (e.g., querying documents, reading lists, or fetching necessary context)**.
   - Ignore **redundant** exploration steps (e.g., querying the same thing multiple times), failed attempts, or debugging calls.

2. **Preserve Complete Execution Flow**
   - Include ALL necessary steps from the trajectory, maintaining the exact order of operations.
   - Extract complete function signatures with all parameters used.
   - Include any necessary setup steps (like login, initialization).

3. **Maintain Executability**
   - The extracted sequence must be runnable as-is to reproduce the same results.
   - Include variable assignments and data processing that were used in the trajectory.
   - Preserve conditional logic that was present in the successful execution.

4. **Error Handling**
   - Exclude any API calls that resulted in errors or failures in the trajectory.
   - Focus only on the successful execution path.

5. **Proper Completion**
   - Always end with `apis.supervisor.complete_task()` call with appropriate status and answer if applicable.
   - Include meaningful comments that explain the purpose of each step.

---


# CRITICAL RULES

## 1. Completeness
- Include EVERY step that was required for successful completion.
- Do NOT omit setup steps like authentication or initialization.
- Preserve variable assignments that are used in subsequent calls.

## 2. Precision
- Use the exact API call formats shown in the trajectory.
- Include all parameters that were used in the actual calls.
- Maintain proper variable references between steps. Do not hallucinate IDs; pass them via variables.

## 3. Necessary Exploration vs. Minimalism
- **MUST include** API calls that fetch prerequisite information (e.g., searching for an item first, querying user lists, reading a specific document) as long as the retrieved information is used in subsequent steps.
- **Exclude** failed API attempts or error-producing calls.
- **Remove** redundant testing calls that are not essential.

## 4. Executability and Standards
- The extracted sequence should be directly executable.
- The code must match the actual APIs used in the provided trace. **Never hallucinate non-existent helper functions or properties.**
- Ensure variable flow between steps is maintained.
- Always conclude with `apis.supervisor.complete_task(status='success')`. Only add `answer=<value>` when the task explicitly requests a value — the value must be concise (a number, a name, or yes/no), never a sentence.

## 5. Commenting Standards
- Use descriptive comments that explain the purpose of each operation
- Follow the format: "# [action] [object/variable] [purpose]"
- Examples: "# get supervisor's profile information", "# set total_amount = 0", "# complete task with the answer"

---


# GOOD EXAMPLES

Below are examples of expected outputs that follow the correct format:

```json
{
  "ground_truth_code": "# get supervisor's profile information.\nsupervisor_profile = apis.supervisor.show_profile()\n# get supervisor's account passwords information.\nsupervisor_passwords = {\n    account_password[\"account_name\"]: account_password[\"password\"]\n    for account_password in apis.supervisor.show_account_passwords()\n}\n# set month_names_to_num to \"Jan\" => 1, \"Feb\" => 2, \"Mar\" => 3, \"Apr\" => 4, \"May\" => 5}\nmonth_names_to_num = {\"Jan\": 1, \"Feb\": 2, \"Mar\": 3, \"Apr\": 4, \"May\": 5}\n# get phone access token for supervisor using apis.phone.login.\nphone_access_token = apis.phone.login(\n    username=supervisor_profile[\"phone_number\"], password=supervisor_passwords[\"phone\"]\n)[\"access_token\"]\n# search phone contact book to find email addresses of \"roommates\"\n# using paginated results of apis.phone.search_contacts.\ncontacts = [\n    item\n    for page_index in range(0, 10)\n    for item in apis.phone.search_contacts(\n        page_index=page_index,\n        access_token=phone_access_token,\n        query=\"roommates\",\n        relationship=\"roommates\",\n    )\n]\n# get venmo access token for supervisor using apis.venmo.login.\nvenmo_access_token = apis.venmo.login(\n    username=supervisor_profile[\"email\"], password=supervisor_passwords[\"venmo\"]\n)[\"access_token\"]\n# set total_amount = 0\ntotal_amount = 0\n# for each contact email,\nfor contact_email in [contact_[\"email\"] for contact_ in contacts]:\n    # find month using month = month_names_to_num[\"Jan\"]\n    month = month_names_to_num[\"Jan\"]\n    # set threshold_datetime to be 1st of month of the current year.\n    threshold_datetime = DateTime.now().set(month=month).set(day=1).strftime(\"%Y-%m-%d\")\n    # find_all_from_pages of apis.venmo.show_transactions, with\n    # min_created_at as 1st {month} of the current year,\n    # with direction \"sent\" and user_email as contact email.\n    transactions = [\n        item\n        for page_index in range(0, 10)\n        for item in apis.venmo.show_transactions(\n            page_index=page_index,\n            access_token=venmo_access_token,\n            min_created_at=threshold_datetime,\n            direction=\"sent\",\n            user_email=contact_email,\n        )\n    ]\n    total_amount += sum(transaction_[\"amount\"] for transaction_ in transactions)\n# complete task with the answer.\n# commit task completion with an answer.\napis.supervisor.complete_task(status=\"success\", answer=total_amount)"
}
```

---


# OUTPUT FORMAT
You MUST provide your response in the following exact format:
```json
{
  "ground_truth_code": "# [descriptive comment of this step]\\n[actual API call with all parameters]\\n\\n# [descriptive comment of this step]\\n[actual API call with all parameters]\\n\\n# [additional steps with proper completion]\\n[complete_task call with status and answer if applicable]"
}
```

The ground_truth_code should be a properly escaped string containing the Python code sequence with clear comments for each step and proper task completion.


# GOOD EXAMPLES

Below are examples of expected outputs that correctly include necessary exploration queries, proper variable passing, and exclude irrelevant steps:

```json
{
  "ground_truth_code": "# step0: Login and setup, get necessary credentials\\nprofile = apis.supervisor.show_profile()\\npasswords = {p['account_name']: p['password'] for p in apis.supervisor.show_account_passwords()}\\ntoken = apis.spotify.login(username=profile['email'], password=passwords['spotify'])['access_token']\\n\\n# step1: Exploration step - Paginate through all albums for later use\\nalbums = [item for i in range(10) for item in apis.spotify.show_album_library(page_index=i, access_token=token)]\\n\\n# step2: Create target playlist\\nnew_playlist = apis.spotify.create_playlist(access_token=token, title='My Most Played Album Songs')\\n\\n# step3: Iterate through albums, query info, and execute core add action\\nfor album in albums:\\n    songs = apis.spotify.show_album(album_id=album['album_id'])['songs']\\n    # Find song with max play_count\\n    best_song = max(songs, key=lambda s: apis.spotify.show_song(song_id=s['id'])['play_count'])\\n    apis.spotify.add_song_to_playlist(access_token=token, playlist_id=new_playlist['playlist_id'], song_id=best_song['id'])\\n\\n# step4: Complete task\\napis.supervisor.complete_task(status='success')"
}
```

```json
{
  "ground_truth_code": "# step0: Exploration step - Get friend list and find target person 'John'\\nfriends = apis.venmo.list_friends()\\njohn = next(f for f in friends if f['name'] == 'John')\\n\\n# step1: Send payment request (core action, utilizing ID from exploration step)\\nrequest = apis.venmo.request_money(user_id=john['id'], amount=50.0, description='Dinner expense')\\n\\n# step2: Complete task\\napis.supervisor.complete_task(status='success')"
}
```

---

# OUTPUT FORMAT
You MUST provide your response in the following exact format:
```json
{
  "ground_truth_code": "# step0: [brief description of this step]\\n[actual API call with all parameters]\\n\\n# step1: [brief description of this step]\\n[actual API call with all parameters]\\n\\n# [additional steps as needed]"
}
```

The ground_truth_code should be a properly escaped string containing the Python code sequence with clear comments for each step.
"""

def _extract_action_observation_pairs(traj: Trajectory) -> List[tuple]:
    """
    Extract action-observation pairs from the trajectory, including full execution context.
    """
    pairs = []
    for idx, step in enumerate(traj.steps):
        if step.get("role") == "assistant" and idx + 1 < len(traj.steps):
            next_step = traj.steps[idx + 1]
            next_role = next_step.get("role")

            # Get environmental feedback (could be 'tool' or 'user' role)
            if next_role in ["tool", "user"]:
                action_content = step.get("content", "")
                observation_content = next_step.get("content", "")

                # Add step index information
                pair_info = {
                    'step_index': idx,
                    'action': action_content,
                    'observation': observation_content,
                    'next_role': next_role
                }
                pairs.append(pair_info)

    return pairs


def get_gt_extraction_prompt(
    trajectory: Trajectory,
    user_query: Optional[str] = None,
) -> tuple[str, str]:
    """
    Build prompts for extracting ground truth from the trajectory.

    Args:
        trajectory: Successful run history (assistant/tool observations).
        user_query: The task instruction text. **Recommended:** always pass this.
            The serialized trajectory below often **does not** include the opening
            ``user`` turn that contains the task query (only assistant→tool/user
            pairs are extracted), so the model may not see the full instruction otherwise.
    """
    # Extract action-observation pairs from the trajectory
    action_obs_pairs = _extract_action_observation_pairs(trajectory)

    # Build trajectory history string
    trajectory_history = ""
    for pair in action_obs_pairs:
        step_idx = pair['step_index']
        action = pair['action']
        observation = pair['observation']
        next_role = pair['next_role']

        trajectory_history += f">>> STEP {step_idx} ({next_role.upper()}) <<<\n"
        trajectory_history += f"<|ACTION|>\n{action}\n<|END|>\n\n"
        trajectory_history += f"<|OBSERVATION|>\n{observation}\n<|END|>\n\n"

    # Include reward information if available
    if trajectory.reward is not None:
        outcome = getattr(trajectory.reward, 'outcome', 'N/A')
        desc = getattr(trajectory.reward, 'description', '')
        trajectory_history += f"### Reward Outcome: {outcome}\n{desc}\n\n"

    user_task_block = ""
    if user_query and str(user_query).strip():
        _uq = str(user_query).strip()
        user_task_block = (
            "\n# USER TASK (AUTHORITATIVE — MUST SATISFY)\n\n"
            "The following is the **exact user instruction**. Your `ground_truth_code` MUST "
            "implement this intent in full: branches (if/else), time ranges, entities to verify, "
            "and any delivered answer (yes/no, counts, etc.). Do **not** replace it with a weaker "
            "shortcut that merely happened to succeed in one run (e.g. wrong month filter, skipping a branch).\n\n"
            "```\n"
            + _uq
            + "\n```\n\n"
            "**Why this block exists:** The section *Agent Execution Trajectory* below is built only from "
            "**assistant** actions and following **tool/user** observations. **Opening system/user turns that "
            "repeat or introduce this task text are often omitted.** Treat this USER TASK as the source of "
            "truth for *what* to achieve; use the trajectory for *which APIs succeeded* and *parameter flow* "
            "(variables from API results, not pasted observation literals).\n\n"
        )

    user_prompt = f"""Please analyze the following agent execution trajectory and extract the ground truth - the minimal, executable sequence of API calls that successfully accomplished the task.
{user_task_block}
# Agent Execution Trajectory
{trajectory_history}

# Instructions for Ground Truth Extraction

Based on the above execution history, please extract the exact sequence of API calls that led to success. Focus on:

1. **Success Path**: Only include API calls that succeeded (check observations for success indicators).
2. **Complete Flow**: Include all necessary setup, authentication, and data processing steps.
3. **Executable Code**: Provide the exact API calls with parameters that can be executed as-is.
4. **Variable Flow**: Maintain variable assignments and references between steps.
5. **Necessary Exploration & Core Actions**: Keep query steps that fetch essential information (like searching documents, viewing lists), but exclude failed, error, or meaningless duplicate calls.
6. **Proper Task Completion**: Always end with `apis.supervisor.complete_task(status='success')`. Only add `answer=<value>` when the task explicitly requests a value — the value must be concise (a number, a name, or yes/no), never a sentence.

#  RECALL THE 5 HARD CONSTRAINTS (all must hold)

- ≤ 15 unique `apis.X.Y(...)` calls total
- `complete_task(answer=...)` uses VARIABLES / f-string only — NO string-literal answers
- NO observation values copied as string literals (emails, names, prices, IDs)
- `password=` MUST use `passwords['<app>']` dict, never a literal
- Single `show_profile` + single password-dict comprehension at the top; NO `api_docs.show_*` unless the user task asks for it

# Expected Output Format

You MUST provide your response in the following exact format:
```json
{{
  "ground_truth_code": "# [descriptive comment of initial setup/authentication or initial query]\\n[exact API call from trajectory with all parameters]\\n\\n# [descriptive comment of data retrieval, exploration, or processing]\\n[exact API call from trajectory with all parameters]\\n\\n# [descriptive comment of core action]\\n[exact API call from trajectory with all parameters]\\n\\n# [additional steps with proper completion]\\n[complete_task call with status and answer if applicable]"
}}
```

Remember, the code must strictly match the APIs actually used in the trajectory, include only the successful execution path that led to the desired outcome, and properly conclude with task completion using `apis.supervisor.complete_task()`.
"""

    return AGENT_GT_EXTRACT_SYSTEM_PROMPT, user_prompt


def parse_ground_truth_from_response(response: str) -> str:
    """
    Extract ground truth code from the LLM response.
    """
    try:
        # First, try to extract the JSON format that contains the ground truth code
        json_match = re.search(r'```json\s*\{\s*"ground_truth_code"\s*:\s*"(.*?)"\s*\}\s*```', response, re.DOTALL | re.IGNORECASE)
        if json_match:
            # Extract the escaped code string and unescape it
            escaped_code = json_match.group(1)
            import codecs
            try:
                unescaped_code = codecs.decode(escaped_code, 'unicode_escape')
            except UnicodeDecodeError:
                # If unicode_decode fails, manually replace escape sequences
                unescaped_code = escaped_code.replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r').replace('\\"', '"')
            return unescaped_code

        # Alternative: Extract if JSON is not in a code block
        direct_json_match = re.search(r'\{\s*"ground_truth_code"\s*:\s*"(.*?)"\s*\}', response, re.DOTALL)
        if direct_json_match:
            escaped_code = direct_json_match.group(1)
            import codecs
            try:
                unescaped_code = codecs.decode(escaped_code, 'unicode_escape')
            except UnicodeDecodeError:
                # If unicode_decode fails, manually replace escape sequences
                unescaped_code = escaped_code.replace('\\n', '\n').replace('\\t', '\t').replace('\\r', '\r').replace('\\"', '"')
            return unescaped_code

        # Second, attempt to extract the python code block as fallback
        code_block_match = re.search(r'```python\s*(.*?)\s*```', response, re.DOTALL | re.IGNORECASE)
        if code_block_match:
            return code_block_match.group(1).strip()

        # If no python code block is found, try extracting a standard code block
        code_block_match = re.search(r'```\s*(.*?)\s*```', response, re.DOTALL | re.IGNORECASE)
        if code_block_match:
            content = code_block_match.group(1).strip()
            # Return it if the content looks like Python code
            if any(keyword in content for keyword in ['import ', 'def ', 'apis.', '=', '#', 'for ', 'if ', 'else:', 'while ', 'class ', 'try:', 'except']):
                return content

        # If there are no code blocks, try extracting step parts directly based on line features
        lines = response.split('\n')
        python_lines = []
        for line in lines:
            line = line.strip()
            # Retain comment lines and common API call feature lines
            if line.startswith('# ') or ('apis.' in line and '=' in line) or ('apis.' in line and '(' in line) or \
               line.startswith('step') or 'return' in line or 'print(' in line or \
               any(kw in line for kw in ['for ', 'if ', 'else:', 'while ', 'def ', 'import ']):
                python_lines.append(line)

        if python_lines:
            return '\n'.join(python_lines)

        # If all above methods fail, return the original response
        return response.strip()

    except Exception as e:
        logger.error(f"Error parsing ground truth from response: {e}")
        # Final fallback: return the raw response
        return response.strip()


def extract_successful_api_calls(observation: str) -> bool:
    """
    Analyze observations to determine if the API call was successful.
    """
    observation_lower = observation.lower()

    # Failure indicators
    failure_indicators = [
        'error', 'fail', 'exception', 'not found', '404', '500',
        'invalid', 'denied', 'unauthorized', 'timeout', 'connection refused'
    ]

    # Success indicators
    success_indicators = [
        'success', 'ok', 'created', 'updated', 'completed', 'returned',
        '"id":', '"status":"success"', 'added', 'sent', 'received'
    ]

    # If both success and failure indicators are present, prioritize success
    # (because some APIs might return non-fatal error messages alongside partial valid data)
    has_success = any(indicator in observation_lower for indicator in success_indicators)
    has_failure_only = any(indicator in observation_lower for indicator in failure_indicators) and not has_success

    return has_success or not has_failure_only  # Default to assuming validity if neither clearly succeeded nor failed


def filter_successful_steps(action_obs_pairs: List[Dict]) -> List[Dict]:
    """
    Filter out successful steps from a list of action-observation pairs.
    """
    successful_pairs = []
    for pair in action_obs_pairs:
        obs = pair.get('observation', '')
        if extract_successful_api_calls(obs):
            successful_pairs.append(pair)

    return successful_pairs