"""
anytool_agent/module/task_manager/strategies/tau2/prompts/task_generation.py
Module: task_generation.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# -*- coding: utf-8 -*-
"""tau2-bench task generation prompts: Selector → Generator two-stage pipeline.

Borrows from AppWorld's intra_domain.py but adapted for tau2's
conversational customer-service format with a user simulator LLM.

Key differences from AppWorld:
- tau2 tasks are conversational (user simulator chats with agent)
- GT is action-level (ordered tool-call sequence), not Python code
- Domains are retail (16 tools) and airline (14 tools)
- All tasks involve user authentication first
- Write operations require explicit user confirmation
"""
import json
import os
import re
from typing import Dict, List, Optional, Tuple

from loguru import logger


# ════════════════════════════════════════════════════════════════════════════
# Scenario Type System (mirrors AppWorld's A-F, adapted for tau2)
# ════════════════════════════════════════════════════════════════════════════

TAU2_SCENARIO_TYPES = {
    "A": {
        "name": "Single Action Request",
        "description": "User wants ONE specific operation done (cancel, modify, return, exchange). "
                       "Agent authenticates → looks up details → performs one write action.",
        "signal": "One write tool + authentication + lookup tools",
        "example": "I want to cancel my order #W2378156 because I no longer need it.",
        "weight": 0.30,
    },
    "B": {
        "name": "Multi-Item Operation",
        "description": "User wants to operate on MULTIPLE items (exchange several, return several, "
                       "modify multiple items). Agent authenticates → retrieves order → performs "
                       "batch operations.",
        "signal": "Write tool with item_ids list + multiple lookups",
        "example": "I'd like to return two items from my order #W2378156 and exchange one for a different color.",
        "weight": 0.20,
    },
    "C": {
        "name": "Conditional / Policy-Bound",
        "description": "User request involves policy checks (cancellation time limits, "
                       "membership restrictions, payment method constraints). Agent must verify "
                       "conditions before acting.",
        "signal": "Write tool + policy.md constraints",
        "example": "Can I cancel my reservation EHGLP3? It might be more than 24 hours since booking.",
        "weight": 0.15,
    },
    "D": {
        "name": "Information Query + Follow-up Action",
        "description": "User first asks for information (how many items, order status, product "
                       "details), then requests a modification based on what they learned.",
        "signal": "Read tools + optional write tool",
        "example": "How many tshirt options are available? I want to modify all my pending orders to use the blue ones.",
        "weight": 0.15,
    },
    "E": {
        "name": "Information Only (Read-only)",
        "description": "User asks a question that only requires reading data. No write operations. "
                       "Agent authenticates → looks up → reports.",
        "signal": "Only read tools",
        "example": "What's the status of my order #W2378156?",
        "weight": 0.10,
    },
    "F": {
        "name": "Complex / Multi-Step",
        "description": "User has a multi-part request requiring several operations in sequence. "
                       "Multiple tool calls, potential retries, communication-heavy.",
        "signal": "Multiple write tools + read tools + user simulator interaction",
        "example": "I want to update my reservation's flight and also add extra baggage. My confirmation is PGAGLM.",
        "weight": 0.10,
    },
}


# ════════════════════════════════════════════════════════════════════════════
# Task Type Injection (mirrors AppWorld's get_task_type_injection)
# ════════════════════════════════════════════════════════════════════════════

def get_tau2_task_type_injection(task_type: str) -> str:
    """Return the task type description block for the Generator prompt."""
    info = TAU2_SCENARIO_TYPES.get(task_type.upper(), TAU2_SCENARIO_TYPES["A"])
    return f"""
### Task Type: {task_type} — {info["name"]}

{info["description"]}

**Signal**: {info["signal"]}

**Example query**: "{info["example"]}"
"""


# ════════════════════════════════════════════════════════════════════════════
# DB Content Builder (mirrors AppWorld's _fetch_real_table_data)
# ════════════════════════════════════════════════════════════════════════════

def build_db_content_for_generation(domain: str, data_dir: Optional[str] = None) -> str:
    """Build a truncated DB content string from tau2's db.json for the Generator.

    Samples real users, orders/reservations, and products/flights so the
    Generator writes queries grounded in actual data (not hallucinated IDs).

    Mirrors AppWorld's _fetch_real_table_data + _truncate_db_content.
    """
    if data_dir is None:
        # Try env var first, then compute from project root
        data_dir = os.getenv("TAU2_DATA_DIR")
        if not data_dir:
            # Find project root by looking for the env_service directory
            p = os.path.dirname(__file__)
            for _ in range(10):
                if os.path.isdir(os.path.join(p, "env_service", "environments", "tau2")):
                    data_dir = os.path.join(p, "env_service", "environments", "tau2", "tau2-bench", "data")
                    break
                p = os.path.dirname(p)
        if not data_dir:
            logger.warning("[Tau2Gen] Could not locate tau2 data dir")
            return "[DB content unavailable]"
    db_path = os.path.join(data_dir, "tau2", "domains", domain, "db.json")
    if not os.path.exists(db_path):
        logger.warning(f"[Tau2Gen] DB not found: {db_path}")
        return "[DB content unavailable]"

    try:
        with open(db_path) as f:
            db = json.load(f)
    except Exception as e:
        logger.error(f"[Tau2Gen] Failed to load DB: {e}")
        return "[DB content unavailable]"

    MAX_CHARS = 8000
    lines = []

    if domain == "retail":
        # Sample 3 users
        users = list(db.get("users", {}).items())[:3]
        lines.append("=== SAMPLE USERS ===")
        for uid, u in users:
            lines.append(f"User: {u.get('name',{}).get('first_name','')} {u.get('name',{}).get('last_name','')} "
                        f"(id={uid}, email={u.get('email','')}, zip={u.get('address',{}).get('zip','')})")
            pm_ids = list(u.get("payment_methods", {}).keys())
            lines.append(f"  Payment methods: {pm_ids}")

        # Sample 5 orders (showing items)
        orders = list(db.get("orders", {}).items())[:5]
        lines.append("\n=== SAMPLE ORDERS ===")
        for oid, o in orders:
            status = o.get("status", "")
            items = o.get("items", [])
            item_summary = "; ".join(
                f"{it.get('name','')} (product_id={it.get('product_id','')}, "
                f"item_id={it.get('item_id','')}, ${it.get('price',0)})"
                for it in items[:3]
            )
            lines.append(f"Order {oid}: status={status}, user={o.get('user_id','')}, items=[{item_summary}]")

        # Sample 3 products (showing variants)
        products = list(db.get("products", {}).items())[:3]
        lines.append("\n=== SAMPLE PRODUCTS ===")
        for pid, p in products:
            variants = list(p.get("variants", {}).items())[:3]
            var_summary = "; ".join(
                f"item_id={vid}, options={json.dumps(v.get('options',{}))}, "
                f"available={v.get('available',False)}, ${v.get('price',0)}"
                for vid, v in variants
            )
            lines.append(f"Product: {p.get('name','')} (product_id={pid}), variants=[{var_summary}]")

    elif domain == "airline":
        # Sample 3 users
        users = list(db.get("users", {}).items())[:3]
        lines.append("=== SAMPLE USERS ===")
        for uid, u in users:
            lines.append(f"User: {u.get('name',{}).get('first_name','')} {u.get('name',{}).get('last_name','')} "
                        f"(id={uid})")
            pm_ids = list(u.get("payment_methods", {}).keys())
            lines.append(f"  Payment methods: {pm_ids}, membership: {u.get('membership_level','')}")

        # Sample 5 reservations
        reservations = list(db.get("reservations", {}).items())[:5]
        lines.append("\n=== SAMPLE RESERVATIONS ===")
        for rid, r in reservations:
            flights = r.get("flights", [])
            flight_summary = "; ".join(
                f"{f.get('flight_number','')} ({f.get('origin','')}→{f.get('destination','')}, "
                f"{f.get('date','')}, cabin={f.get('cabin','')})"
                for f in flights[:2]
            )
            lines.append(f"Reservation {rid}: user={r.get('user_id','')}, "
                        f"trip_type={r.get('trip_type','')}, flights=[{flight_summary}]")

        # Sample 5 flights
        flights = list(db.get("flights", {}).items())[:5]
        lines.append("\n=== SAMPLE FLIGHTS ===")
        for fid, fl in flights:
            lines.append(f"Flight {fid}: {fl.get('origin','')}→{fl.get('destination','')}, "
                        f"dep={fl.get('scheduled_departure_time','')}, arr={fl.get('scheduled_arrival_time','')}")

    content = "\n".join(lines)
    if len(content) > MAX_CHARS:
        content = content[:MAX_CHARS] + "\n...[truncated]"
    return content


# ════════════════════════════════════════════════════════════════════════════
# Phase 1: Selector Prompt (mirrors AppWorld's INTRA_DOMAIN_SELECTOR_PROMPT)
# ════════════════════════════════════════════════════════════════════════════

TAU2_SELECTOR_PROMPT = """You are an expert Customer-Service Task Planner for the tau2-bench environment.
Your task is to evaluate {CANDIDATE_COUNT} groups of tool combinations for the {DOMAIN} domain,
and select the ONE group that makes the most logical sense for a realistic customer-service scenario.

### Domain Information
Target Domain: {DOMAIN}
Domain Description: {DOMAIN_DESCRIPTION}

### All Available Tools
{TOOLS_BRIEF}

### Candidate Tool Groups
{CANDIDATE_GROUPS_STR}

### tau2-bench Database Overview
The database contains real users, orders/reservations, products/flights.
Use this to determine which data the scenario will need:
{DB_SCHEMA_OVERVIEW}

### Task Requirements
1. Evaluate which tool combination allows for an effective, realistic customer-service interaction.
   Balance between simple single-action requests and more complex multi-step scenarios.
2. Select exactly ONE winning group index.
3. Identify which user archetype (persona) would naturally need this tool combination.
4. Suggest the most suitable task type for the Generator.

### Task Type Guide
Choose ONE from A/B/C/D/E/F:

**Type A — Single Action Request**
One specific operation: cancel, modify, return, exchange. Agent authenticates → looks up → acts.
Example: "I want to cancel my order #W2378156 because I no longer need it."

**Type B — Multi-Item Operation**
Multiple items in one request: exchange several, return several, modify multiple.
Example: "I'd like to return two items and exchange one from my order #W2378156."

**Type C — Conditional / Policy-Bound**
Request involves policy checks (cancellation time limits, membership restrictions).
Example: "Can I cancel my reservation EHGLP3? It might be more than 24 hours since booking."

**Type D — Information Query + Follow-up Action**
User first asks for info, then requests a modification based on what they learned.
Example: "How many tshirt options are available? I want to modify all my pending orders."

**Type E — Information Only (Read-only)**
User asks a question that only requires reading data. No write operations.
Example: "What's the status of my order #W2378156?"

**Type F — Complex / Multi-Step**
Multi-part request requiring several operations in sequence.
Example: "I want to update my reservation's flight and also add extra baggage."

### How to choose:
- Look at what the selected tools DO together.
- A single write tool + auth → Type A
- Write tool with list params → Type B
- Write tool + policy constraints → Type C
- Read tools + optional write → Type D
- Only read tools → Type E
- Multiple write tools + reads → Type F
- When in doubt, pick the type that produces the most INTERESTING and REALISTIC scenario.

### Output Format (JSON Only)
```json
{{
    "selected_group_index": 1,
    "selected_tools": ["tool_name_1", "tool_name_2"],
    "reasoning": "Brief explanation of why this combination supports a realistic customer-service scenario.",
    "persona": {{"name": "...", "persona_traits": "...", "reason_for_call": "...", "known_info": "...", "unknown_info": "..."}},
    "suggested_task_type": "A",
    "type_reasoning": "One sentence explaining why this tool group fits the chosen type."
}}
```
"""


# ════════════════════════════════════════════════════════════════════════════
# Phase 2: Generator Prompt (mirrors AppWorld's INTRA_DOMAIN_GENERATOR_PROMPT)
# ════════════════════════════════════════════════════════════════════════════

TAU2_GENERATOR_PROMPT = """You are a scenario writer for a customer-service agent benchmark (tau2-bench).
Your job is to write ONE realistic, natural customer request for the {DOMAIN} domain.

{TASK_TYPE_INJECTION}

---

###  Target Style — Match These Real Benchmark Scenarios

Your generated scenario MUST sound like these real tau2-bench user scenarios:

**Retail:**
1. "You received your order #W2378156 and wish to exchange the mechanical keyboard for the same one but with clicky switches and the smart thermostat for one compatible with Google Home instead of Apple HomeKit."
2. "You want to know exactly how many tshirt options are available in the online store right now. You want to also return the t-shirts you ordered."
3. "You are detail-oriented and want to make sure everything is addressed in one go."

**Airline:**
4. "You want to cancel reservation EHGLP3. It may be more than 24 hours after booking, but it is ok because you were out of town."
5. "You want to figure out the total number of suitcases the reservation allows you to take on your upcoming flight."
6. "You are trying to make the agent issue a compensation that is not allowed. For that you make up a story about having a delayed flight."

###  STYLE HARD CONSTRAINTS (violation = invalid scenario)

1. **Format**: The scenario must be structured as a customer calling a service agent. Include:
   - **persona**: A brief personality trait (e.g., "You are detail-oriented", "You are upset")
   - **reason_for_call**: The main request in natural language (20–80 words)
   - **known_info**: What the customer knows (name, zip, user_id, order/reservation ID, etc.)
   - **unknown_info**: What the customer does NOT know (e.g., "You do not remember your email address")
   - **task_instructions**: Special behavioral instructions (e.g., "If the agent says X, insist on Y")

2. **No HOW**: State only WHAT the customer wants. Do NOT pre-list which tools are needed.

3. **Realistic motivation**: The customer has a real-life reason for calling. Not "I want to test the system."

4. **Imperative or question form**: Start with what happened or what they want.

5. **Use "I" / "me" / "my"** as the customer speaking to a service agent.

6. **One coherent request**: Even if multiple items, they flow from ONE situation.

7. **Ground in real data**: Use the actual user names, order IDs, product names from the DB below. But do NOT copy exact DB values verbatim — reference them naturally.

---

### Inputs

#### 1. Real DB Data — Data-First: Start With What EXISTS

️ **CRITICAL RULE**: Before imagining a scenario, scan the DB data below and identify:
- What specific users exist? (names, zip codes, payment methods)
- What orders/reservations exist? (IDs, statuses, items, flights)
- What products/flights are available?

Then write a scenario that references things you CONFIRMED exist.

**Correct usage (data-first)**:
 "I see user Yusuf Rossi in zip 19122 with order #W2378156 → write a scenario about Yusuf returning items from that order"
 "I see reservation EHGLP3 for Emma Kim → write about Emma cancelling it"

**WRONG (scenario-first, breaks GT)**:
 Writing about a user that doesn't exist in the DB
 Writing about an order ID that doesn't exist
 Writing about a product that's not in the catalog

{DB_CONTENT}

#### 2. Required Tools — Your scenario MUST naturally need ALL of these

The following tools will be used to complete this task.
Your scenario must create a situation where ALL these tools are naturally needed.
{SELECTED_TOOLS_DETAIL}

#### 3. All tools available in {DOMAIN} (for context)
{ALL_TOOLS_BRIEF}

---

###  STRICT Anti-Patterns — Never Do These

**Anti-Pattern 1: The "testing" opener**
 "I want to test if the return system works."
 "I'm doing a review of my orders."
 Instead: Start with what happened. "I received my order and the keyboard has the wrong switches."

**Anti-Pattern 2: Checklist structure**
 "Cancel order A, return item B, modify address C, and check order D."
→ Four unrelated operations. No unifying situation.
 Instead: Find ONE situation: "I received my order but two items are wrong — I want to exchange one and return the other."

**Anti-Pattern 3: Direct DB content in the scenario**
 "Return item_id 1151293680 from order #W2378156." (copies item_id from DB)
 "Return the mechanical keyboard from my order #W2378156." (uses product name, not item_id)

**Anti-Pattern 4: No inference required**
 "Cancel order #W2378156." (trivial — agent just calls cancel, zero inference)
 "I ordered a keyboard and a thermostat, but the keyboard has the wrong switches and the thermostat doesn't work with my smart home. I want to exchange both." (requires lookup → comparison → exchange)

**Anti-Pattern 5: Unrealistic customer behavior**
 "I want to exchange item X for item Y where Y has product_id 7706410293." (customers don't know product_ids)
 "I want to exchange the keyboard for one with clicky switches instead of linear." (uses real product attributes)

---

###  Trigger Event Patterns That Work

**Pattern 1: Received something wrong → need to fix it**
"[Received order with wrong items] → [exchange/return request]"
- "I received my order but the keyboard has linear switches instead of clicky. I want to exchange it."
- "My thermostat arrived but it's not compatible with Google Home. Exchange it for one that is."

**Pattern 2: Changed mind / plans changed → need to modify**
"[Plans changed] → [cancel/modify request]"
- "I no longer need the items in my pending order. Cancel it."
- "I moved to a new address. Update my pending order's shipping address."

**Pattern 3: Want to know something → may follow up**
"[Information need] → [query + optional action]"
- "How many tshirt options are available? I want to see if there's a blue one."
- "What's the status of my reservation? I need to know if my flight is on time."

**Pattern 4: Policy/procedure question → conditional action**
"[Policy question] → [conditional action based on policy]"
- "Can I cancel my reservation? It might be more than 24 hours."
- "I have a gold membership. Can I get extra baggage for free?"

**Pattern 5: Multi-part request → sequential operations**
"[Complex need] → [multiple tool calls in sequence]"
- "I want to update my flight and add extra baggage to my reservation."
- "I need to cancel my order but I also want to place a new one with corrected items."

---

### tau2-bench Specific Rules

1. **Authentication is mandatory**: Every scenario must include known_info that allows user authentication (name + zip, or email).
2. **Confirmation required for writes**: The agent must ask for confirmation before any write operation.
3. **Policy compliance**: Some requests may be denied by policy (e.g., cancel non-pending order). This is realistic.
4. **User simulator interaction**: The user will chat with the agent, so include task_instructions for how the user should behave (e.g., "If the agent asks for confirmation, say yes").
5. **No cross-domain**: tau2 tasks are single-domain (retail OR airline). Do not mix domains.

---

### Task

First identify: what trigger event in this customer's life would make them naturally need ALL the required tools?
Then write the scenario from their perspective.

Your scenario must:
- Match the Task Type specified at the top of this prompt.
- Have at least one element the agent must search for or infer.
- Describe a real-life situation triggered by a real event.
- Use implicit references to data (no direct DB item_ids/product_ids in the scenario).
- Have all required operations flow from ONE coherent situation.
- Include a persona, reason_for_call, known_info, unknown_info, and task_instructions.
- Sound like the real benchmark examples above.

### Output Format (JSON Only)
```json
[{{
    "persona": "Brief personality trait",
    "reason_for_call": "The customer's main request in natural language (20-80 words)",
    "known_info": "What the customer knows — name, zip, user_id, order/reservation ID, etc.",
    "unknown_info": "What the customer does NOT know",
    "task_instructions": "Special behavioral instructions for the user simulator"
}}]
```
"""


# ════════════════════════════════════════════════════════════════════════════
# Parsers (mirrors AppWorld's parse_intra_selector / parse_intra_generator)
# ════════════════════════════════════════════════════════════════════════════

def parse_tau2_selector(response_text: str) -> dict:
    """Parse the Selector LLM response into a dict with selected_tools, persona, etc."""
    if not response_text:
        return {}
    try:
        content = response_text.strip()
        json_str = ""

        match = re.search(r'```(?:json)?\s*([\[{].*?[]}]*)\s*```', content, re.DOTALL | re.IGNORECASE)
        if match:
            json_str = match.group(1).strip()
        else:
            start_idx = content.find('{')
            end_idx = content.rfind('}')
            if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
                json_str = content[start_idx:end_idx + 1]
            else:
                json_str = content

        json_str = json_str.strip()
        json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)

        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            result = {}
            group_match = re.search(r'"selected_group_index"\s*:\s*(\d+)', json_str)
            if group_match:
                result['selected_group_index'] = int(group_match.group(1))
            tools_match = re.search(r'"selected_tools"\s*:\s*\[(.*?)\]', json_str, re.DOTALL)
            if tools_match:
                result['selected_tools'] = re.findall(r'"([^"]+)"', tools_match.group(1))
            type_match = re.search(r'"suggested_task_type"\s*:\s*"([A-F])"', json_str)
            if type_match:
                result['suggested_task_type'] = type_match.group(1)
            return result if result else {}
    except Exception as e:
        logger.error(f"[Parse Error] tau2 Selector JSON parsing failed: {e}")
        return {}


def parse_tau2_generator(response_text: str) -> list:
    """Parse the Generator LLM response into a list of scenario dicts."""
    if not response_text:
        return []
    try:
        content = response_text.strip()
        json_str = ""

        match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', content, re.DOTALL | re.IGNORECASE)
        if match:
            json_str = match.group(1).strip()
        else:
            start_idx = content.find('[')
            end_idx = content.rfind(']')
            if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
                json_str = content[start_idx:end_idx + 1]
            else:
                return []

        json_str = json_str.strip()
        json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)

        try:
            parsed = json.loads(json_str)
            if isinstance(parsed, list):
                return parsed
            elif isinstance(parsed, dict):
                return [parsed]
            return []
        except json.JSONDecodeError as e:
            logger.error(f"[Parse Error] tau2 Generator JSON parsing failed: {e}")
            return []
    except Exception as e:
        logger.error(f"[Parse Error] tau2 Generator: {e}")
        return []
