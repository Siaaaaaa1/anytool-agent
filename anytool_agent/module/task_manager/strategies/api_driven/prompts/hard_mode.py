"""
anytool_agent/module/task_manager/strategies/api_driven/prompts/hard_mode.py
Hard mode prompt templates for API-driven exploration.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from anytool_agent.module.task_manager.strategies.api_driven.prompts.cross_domain import get_cross_schema

HARD_MODE_SELECTOR_PROMPT = """
You are an expert API Judge for **Hard Cross-App Automation** (write-back / bidirectional sync / multi-target branching).
Your task is to evaluate {CANDIDATE_COUNT} groups of cross-app API combinations spanning {APP_COUNT} apps, and select the ONE group that enables a COMPLEX write-back or bidirectional workflow.

### Apps Involved Context
{APPS_INFO_STR}

### Candidate API Groups
{CANDIDATE_GROUPS_STR}

### AppWorld Database Schema Overview
Use the following exact schema to determine `required_tables` for the Data-First generator.
 STRICT CONSTRAINT: Do NOT hallucinate or guess table names. You MUST strictly select from the entities listed below:

{DB_SCHEMA_OVERVIEW}

### HARD MODE: Required Task Types (choose exactly one of the three types below)

**Type G — Write-Back Flow (MANDATORY PRIORITY)**
Read state/comments from App A → modify App B based on it → WRITE BACK to App A (comment/status update).
Signal: App A has read+write APIs (e.g., get_comments + add_comment), App B has modify APIs.
Examples:
- "Read todoist task comments → incorporate feedback in spotify playlist → leave final comment on todoist + mark complete"
- "Read todoist task assignments → look up person in phone contacts → reassign todoist task + leave thank-you comment"
- "Read venmo payment history → check phone for birthday → send venmo + log to simple_note"
Best when: App A has both read AND write APIs (comments, status, labels), enabling the write-back.

**Type H — Bidirectional Sync**
App A delete/modify → App B read to judge → App A move/update based on App B's data.
Signal: both apps have read+write; data flows BOTH directions in one task.
Examples:
- "Delete completed todoist tasks → read simple_note schedule → move todoist inbox tasks to Today project (judged by schedule)"
- "Reset venmo friends to match phone contacts → befriend/unfriend on venmo (read phone → write venmo → verify venmo)"
Best when: task requires reading App B to DECIDE what to write to App A, then writing App A.

**Type I — Multi-Target Conditional Branch**
Read App A → based on content/condition, write to App B OR App C (different apps for different items).
Signal: App A is a data source (file/email/note), App B and C are alternative write targets.
Examples:
- "Read file_system CSV of debts → if person has venmo account, send venmo payment; else create splitwise expense + attach receipt"
- "Read phone messages → if sender in contacts, accept splitwise invitation; else delete message"
Best when: App A yields a SET of items, each routed to different apps based on a condition.

### Selection Rules (HARD CONSTRAINTS)
1. **MUST select Type G, H, or I** — NOT Type B (simple read→write without write-back).
2. **MUST require both apps to complete** — removing either app makes task impossible.
3. **MUST include a write-back or conditional action** — pure read→write (Type B) is FORBIDDEN.
4. Prefer groups where App A has comment/status/update APIs (enables write-back).
5. If no group supports Type G/H/I, select the one CLOSEST to write-back (with most read+write APIs).
6. **MUST identify required_tables** — for EACH app, list the DB tables (from schema above) that the generator must reference to ground the query in REAL data (prevents fabricated names). MAX 4 tables per app.

### Output Format (JSON Only)
```json
{{
    "selected_group_index": 1,
    "selected_apis": {{
        "app_1_name": ["api_1", "api_2"],
        "app_2_name": ["api_3"]
    }},
    "required_tables": {{
        "app_1_name": ["table_1"],
        "app_2_name": ["table_2"]
    }},
    "suggested_task_type": "G|H|I",
    "reasoning": "Explain the write-back / bidirectional / branching flow. Which app is read, which is modified, where is the write-back?"
}}
```
Select the best group now. Output JSON only.
"""

HARD_MODE_GENERATOR_PROMPT = """
You are an expert task designer for **Hard Cross-App Automation** in AppWorld.

### Task Type: {TASK_TYPE}

### Selected APIs
{SELECTED_APIS_STR}

### Apps Schema
{DB_SCHEMA_OVERVIEW}

### Real DB Data (Data-First — MANDATORY)
️ **CRITICAL RULE (Data-First)**: Before writing the query, scan the REAL DB data below.
You MUST reference ONLY entities that CONFIRMED EXIST in this data:
- Use the actual expense names, task titles, playlist names, contact names, note titles shown in the DB.
- NEVER fabricate names like "Dinner at Sushi Palace" or "April Rent" if they don't appear below.
- A fabricated name → agent can't find it → task fails → query is useless.

**Correct (data-first)**:
 "I see Splitwise expense 'Groceries 2023-04-15' with comments → write a write-back query on THAT expense"
 "I see Todoist task 'Review Q2 Report' → reference THAT task by its real title"
 "I see a SimpleNote 'Budget Notes' → use that real note title"

**WRONG (fabricated, breaks GT)**:
 "Check the comments on my Splitwise expense 'Dinner at Sushi Palace'" (no such expense in DB)
 "Open my Todoist task 'Revise Proposal Draft'" (no such task in DB)
 "Send payment to Alex" (if no Alex in contacts)

{DB_CONTENT}

### Design Requirements (HARD CONSTRAINTS)
Generate a NATURAL user query that:
1. **Requires the {TASK_TYPE} pattern** — see definitions below.
2. **Both apps are necessary** — removing either makes the task impossible.
3. **Includes a write-back or conditional action** — the user must require updating App A after reading/modifying App B.
4. **Is specific and grounded** — reference concrete data (comments, playlists, contacts, expenses) that EXISTS in the DB above.
5. **Avoid generic verbs** — use specific verbs like "reassign", "incorporate feedback", "leave a comment", "mark complete", "reassign based on", "record payment", "accept/delete based on".

### Task Type Definitions
- **Type G (Write-Back)**: Read App A state/comments → modify App B → WRITE BACK to App A (comment/status). User must explicitly ask to "leave a comment" / "mark complete" / "reassign" / "update" on App A after modifying App B.
- **Type H (Bidirectional Sync)**: App A delete/modify → App B read to judge → App A move/update. User must ask to delete/move items in App A based on App B's data.
- **Type I (Multi-Target Branch)**: Read App A → if condition, write App B, else write App C. User must explicitly state the condition ("if... otherwise...").

### Example Queries (for inspiration, DO NOT copy verbatim)
- Type G: "Read the comments on my Todoist task about the roadtrip playlist. Incorporate my roommates' suggestions into the Spotify playlist, then leave a comment 'Done!' and mark the task complete."
- Type H: "Every night I delete completed tasks from my Todoist 'Today' project, then move incomplete tasks from Inbox based on my SimpleNote work schedule. Do this for me."
- Type I: "I have a list of debts in owe_list.csv. For each person, if they have a Venmo account, send money privately; otherwise create a Splitwise expense with the PDF receipt attached."

### Output Format (JSON Only)
```json
{{
    "user_query": "<natural user query, 30-80 words, grounded in schema>",
    "task_type": "{TASK_TYPE}",
    "data_flow": "app_A → app_B → app_A (write-back)",
    "required_apis_summary": "todoist.get_task_comments + spotify.modify_playlist + todoist.add_comment + todoist.update_task"
}}
```
Generate ONE query now. Output JSON only.
"""


def get_hard_selector_prompt(candidate_count, app_count, apps_info_str, candidate_groups_str, db_schema_overview):

    return HARD_MODE_SELECTOR_PROMPT.format(
        CANDIDATE_COUNT=candidate_count,
        APP_COUNT=app_count,
        APPS_INFO_STR=apps_info_str,
        CANDIDATE_GROUPS_STR=candidate_groups_str,
        DB_SCHEMA_OVERVIEW=db_schema_overview,
    )


def get_hard_generator_prompt(task_type, selected_apis_str, db_schema_overview, db_content=""):

    return HARD_MODE_GENERATOR_PROMPT.format(
        TASK_TYPE=task_type,
        SELECTED_APIS_STR=selected_apis_str,
        DB_SCHEMA_OVERVIEW=db_schema_overview,
        DB_CONTENT=db_content or "(No DB data available — use generalized wording in queries; do not use specific names)",
    )
