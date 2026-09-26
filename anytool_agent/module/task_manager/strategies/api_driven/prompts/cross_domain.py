"""
anytool_agent/module/task_manager/strategies/api_driven/prompts/cross_domain.py
Module: cross_domain.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
import re
from loguru import logger

APP_SCHEMA_MAP = {
    "amazon": "## amazon (E-Commerce)\n- `Product`: Items available for purchase (contains price, rating, description, delivery_days).\n- `CartEntry`: Items currently in the user's shopping cart.\n- `Order`, `OrderItem`: History of completed purchases and specific items within those orders.\n- `Address`: User's delivery addresses (Home, Work, etc.).\n- `PaymentCard`: Credit/Debit cards linked to the account.\n- `PrimeSubscription`: Details about Amazon Prime membership.\n- `ProductReview`, `ProductReturn`: User reviews and return records for products.\n- `WishListEntry`: Items saved for later.",
    "venmo": "## venmo (Peer-to-Peer Payments)\n- `User`: Venmo account profiles, including current `venmo_balance`.\n- `Transaction`: Completed money transfers between users (contains amount, description, privacy status).\n- `PaymentRequest`: Pending requests for money (contains amount, description, status).\n- `Friendship`: Social connections/friends list on Venmo.\n- `Notification`: Alerts for received money or new requests.\n- `PaymentCard`: Linked bank cards for funding transactions.",
    "gmail": "## gmail (Email Services)\n- `Email`: Individual email messages (contains sender, recipient, subject, body content, date).\n- `UserEmailThread`: User's view of an email thread (contains read/unread status, starred, labels).\n- `Draft`: Unsent emails currently being composed.\n- `Attachment`: Files attached to specific emails.",
    "phone": "## phone (Device Native Apps)\n- `Contact`: Address book (contains names, phone numbers, emails, physical addresses, relationships like 'manager' or 'coworker').\n- `Alarm`: Configured device alarms (contains time, repeat_days, label, enabled status).\n- `GlobalTextMessage`, `UserTextMessage`: SMS text message history.\n- `GlobalVoiceMessage`, `UserVoiceMessage`: Voicemail history.",
    "todoist": "## todoist (Task Management)\n- `Task`, `SubTask`: To-do items (contains title, description, due_date, priority, is_completed).\n- `Project`, `Section`: Organization folders for tasks (e.g., 'Inbox', 'Grocery Shopping').\n- `Label`, `TaskLabelLink`: Tags applied to specific tasks.\n- `TaskComment`: Notes or discussions attached to a task.\n- `ProjectCollaboratorLink`: Users sharing a specific project.",
    "splitwise": "## splitwise (Shared Expenses)\n- `Group`, `GroupMember`: Groups of users sharing costs (e.g., 'Roommates', 'Trip to Japan').\n- `Expense`, `ExpenseShare`: Shared bills and how the cost is divided among members.\n- `Payment`: Settlements (records of users paying back their debts).\n- `ExpenseComment`: Chat and notes attached to a shared bill.",
    "spotify": "## spotify (Music Streaming)\n- `Song`, `Album`, `Artist`: Core music catalog entities (contains play_count, genre, duration).\n- `Playlist`, `PlaylistSong`: User-created playlists and the songs within them.\n- `MusicPlayer`: Current playback state (contains queue, is_playing, volume).\n- `SongLike`, `PlaylistLike`: User's saved/liked music.",
    "file_system": "## file_system (Local Storage)\n- `File`: Local files on the user's device (contains path, file_name, text/binary content).\n- `Directory`: Folders on the local device.",
    "simple_note": "## simple_note (Note Taking)\n- `Note`: Text notes (contains title, content, tags, pinned status). Often contains structured lists.",
    "supervisor": "## supervisor (Global/System Settings)\n- `AccountPassword`: The user's login passwords for all the apps mentioned above.\n- `Supervisor`, `Address`, `PaymentCard`: The user's primary identity, global addresses, and default bank cards."
}

def get_cross_schema(app_names: list) -> str:

    schemas = []
    for app in app_names:
        if app in APP_SCHEMA_MAP:
            schemas.append(APP_SCHEMA_MAP[app])
    return "\n\n".join(schemas)


CROSS_DOMAIN_SELECTOR_PROMPT = """
You are an expert API Judge for Cross-App Automation.
Your task is to evaluate {CANDIDATE_COUNT} groups of cross-app API combinations spanning {APP_COUNT} apps, and select the ONE group that makes the most logical sense for a complex, natural cross-domain workflow.

### Apps Involved Context
{APPS_INFO_STR}

### Candidate API Groups
{CANDIDATE_GROUPS_STR}

### AppWorld Database Schema Overview
Use the following exact schema to accurately determine the `required_tables`.
 STRICT CONSTRAINT: Do NOT hallucinate or guess table names. You MUST strictly select from the entities listed below:

{DB_SCHEMA_OVERVIEW}

### Task Requirements
1. Evaluate which API combination represents the most realistic cross-app workflow balancing simple operations and complex multi-step flows. Prioritize groups where the apps are GENUINELY CONNECTED — information or actions in one app cause something to happen in another.
2. Select exactly ONE winning group index.
3. Identify which underlying Database Tables (Table Names) in EACH app would realistically need to be queried.
 STRICT LIMIT: You MUST select a MAXIMUM of 4 tables per App. Prioritize the most crucial tables.

### Task Type Guide
After selecting the API group, suggest the most suitable task type for the Generator.
For cross-app tasks, Type B is most natural, but all types are valid.
Choose ONE from A/B/C/D/E:

**Type A — Batch Operation**
The combined APIs perform the same action on every element of a collection that spans apps.
Signal: one app provides the list/collection, another app receives the repeated action.
Example: "Send money on Venmo to everyone in my phone contacts who is also a Venmo user."
Example: "Buy a gift on Amazon for each person who RSVPed yes in my Gmail."
Best when: one app is a data source of a SET, another app performs a write for EACH member.

**Type B — Cross-Source Integration** (most common for cross-app)
Information flows from App A to App B. Data read in one app drives an action in another.
Signal: clear read→write directionality across apps. Removing either app makes the task impossible.
Sub-patterns:
- Email/message received → alarm set / playlist created / order placed / payment sent
- Note/file contents → email sent / splitwise expense created / spotify playlist made
- Spotify data → file exported / email sent
- Phone message → venmo payment / amazon order
Example: "I received the meeting schedule via email. Set phone alarms for each meeting."
Example: "My partner texted me a shopping list. Order everything on Amazon."
Best when: one app contains information the user received/stored, another app acts on it.

**Type C — Conditional Logic**
The cross-app flow includes an explicit decision point based on a check in one app.
Signal: one app checks a condition (existence, state, amount), another app takes a conditional action.
Example: "If a Splitwise invite came via phone text and the sender is in my contacts, accept it."
Example: "Some job application drafts in Gmail are for people who already replied. Delete those drafts."
Best when: cross-app APIs include a status-check in one app that gates an action in another.

**Type D — Computation & Query**
The cross-app task requires reading data from one or more apps and computing a result.
Signal: the interesting challenge is aggregating or comparing data across apps.
Example: "How much did I spend total from my Wells Fargo card based on email confirmations?"
Example: "Check my Venmo transactions and verify they match what my roommate texted me."
Best when: APIs are read-heavy across apps and the output is a computed value or verification.

**Type E — Iterative Search** (rare for cross-app)
Repeat an action across apps until a stop condition is met.
Best when: there is a genuine sequential navigation pattern that spans two apps.

**Type F — Question Answering** (read-only across apps, answer returned)
The task reads data from multiple apps, aggregates or compares it, and reports a factual answer.
Signal: all APIs across apps are read/search type; no write action is needed in any app.
Example: "How much did I spend total based on email confirmations?"
Example: "How much did my manager pay for the others at the dinner, based on Venmo feed?"
Best when: the cross-app challenge is purely aggregating or verifying data, and the answer goes directly to complete_task(answer=...).

### How to choose your suggested_task_type:
- Cross-app tasks are USUALLY Type B — ask yourself: "what flows from App A to App B?"
- If the flow is "App A gives a SET, App B acts on EACH member" → Type A
- If the flow is "App A has info, App B acts on it" → Type B
- If the flow is "App A checks a condition, App B acts based on result" → Type C
- If the flow is "read from multiple apps, compute a result with a follow-up write" → Type D
- If the flow is "read from multiple apps, report a single factual answer" → Type F
- Default to Type B if unsure — it is the most natural cross-app pattern.

### Output Format (JSON Only)
Output valid JSON only.
```json
{{
    "selected_group_index": 1,
    "selected_apis": {{
        "app_1_name": ["api_1", "api_2"],
        "app_2_name": ["api_3"]
    }},
    "reasoning": "Detailed explanation of the cross-app logical flow.",
    "required_tables": {{
        "app_1_name": ["table_1"],
        "app_2_name": ["table_2"]
    }},
    "suggested_task_type": "B",
    "type_reasoning": "One sentence explaining why this API group fits the chosen type."
}}
```
"""

def parse_cross_selector(response_text: str) -> dict:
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
                json_str = content[start_idx:end_idx+1]
            else:
                start_idx = content.find('[')
                end_idx = content.rfind(']')
                if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
                    json_str = content[start_idx:end_idx+1]
                else:
                    json_str = content

        json_str = json_str.strip()

        try:
            return json.loads(json_str)
        except json.JSONDecodeError:

            json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)

            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                result = {}

                group_match = re.search(r'"selected_group_index"\s*:\s*(\d+)', json_str)
                if group_match:
                    result['selected_group_index'] = int(group_match.group(1))

                reasoning_match = re.search(r'"reasoning"\s*:\s*"([^"]*)"', json_str)
                if reasoning_match:
                    result['reasoning'] = reasoning_match.group(1)

                return result if result else {}

    except json.JSONDecodeError as e:
        logger.error(f"[Parse Error] Cross Selector JSON parsing failed: {e}\nRaw: {response_text}")
        return {}
    except Exception as e:
        logger.error(f"[Parse Error] Cross Selector: {e}")
        return {}


CROSS_DOMAIN_GENERATOR_PROMPT = """
You are a scenario writer for a personal assistant benchmark.
Your job is to write ONE realistic, natural user request that spans multiple apps: {APPS_NAMES}.

{TASK_TYPE_INJECTION}
{GOLD_FEW_SHOT}
---

###  Target Style — Match These Real Cross-App Test Queries

Your generated query MUST sound like these real user requests (concise, natural, single-trigger):

1. "I have drafted my resignation email on Gmail. Attach ~/documents/work/resignation.pdf and schedule it to my manager Monday at 9 am."
2. "Leslie has asked me to email them our vacation pictures. They are in my file system. Check their phone message for details and do as said."
3. "Valerie booked a flight for me. She sent the bill over email. Send her the owed amount on Venmo with note 'For the flight. Thank you!'."
4. "I received the weekly meeting schedule from my manager via email. Add a phone alarm 15 minutes before each meeting."
5. "My workout partner sent songs over email. Make a Spotify playlist titled 'New Workout' with those songs."
6. "Add the prefix 'YYYY-MM-DD_' to all files in ~/downloads/ based on creation dates, then move files not from this year to ~/trash/."
7. "Buy the cheapest face shield on amazon that arrives within 4 days. Transfer the minimum needed money from venmo to a card first."
8. "Befriend on Venmo anyone I have sent or received money from this month and unfriend everyone else."

###  STYLE HARD CONSTRAINTS (violation = invalid query)

1. **Length**: Target **25–55 words** for cross-app tasks. NEVER exceed 90 words.
2. **No HOW**: State only WHAT and the trigger event. Do NOT pre-list which APIs or apps to use.
3. **No "audit/review/security check" openers**: Real triggers are concrete events ("I bought X", "She sent me Y", "My manager asked Z").
4. **One coherent trigger event**: ONE real-life situation drives all cross-app actions. Not "do A, also do B".
5. **Use natural app names** when the user would naturally mention them ("on Venmo", "in my file system", "via Gmail"). Don't say "the venmo app".
6. **NO CONDITIONAL LOGIC** (unless you are writing a **Type C** task): For all other types, never write "If X then Y, otherwise Z" or "if I have X" or "unless X". The task outcome must be deterministic. Reference things you CONFIRMED exist in the DB data below. Type C tasks are the only exception — a single clear if/else branch is intentional and required.

---

### Inputs

#### 1. Real User Data — Data-First: Start With What EXISTS, Then Write the Query

️ **NEW RULE (Data-First)**: Before imagining a scenario, scan the DB data below and identify:
- What specific entities exist across apps? (emails, payments, contacts, playlists, orders)
- What cross-app relationships can be observed? (email from a contact → trigger Venmo payment)
- What counts or states can be confirmed? (unread emails, pending payments, recent orders)

Then write a query that references things you CONFIRMED exist. This prevents broken GT.

**Correct usage (data-first)**:
 "I see there is a Gmail thread and a Venmo contact → write a cross-app query using both"
 "I see there are recent Venmo transactions → a scenario about settling up after an event works"
 "I see there are Amazon orders and Gmail → write a cross-app order-tracking query"

**WRONG (scenario-first, breaks GT)**:
 Writing "send a Venmo request to everyone in my contacts" when DB shows 0 contacts
 Writing "reply to the Gmail message about my order" when DB shows 0 emails
 Writing "pay $X from the text message" when DB shows no such message

{DB_CONTENT}

#### 2. Required Capabilities — Your query MUST naturally need ALL of these across apps
The following capabilities across apps will be used to complete this task.
Your generated query must create ONE coherent life situation where ALL of
these capabilities are genuinely needed — not just some of them, and not as
disconnected operations patched together.
{ANCHOR_API_DETAILS}

#### 3. All capabilities available per app (for context)
{ALL_APIS_BRIEF}

---

### The Core Challenge: The Cross-App Connection Must Be INEVITABLE

Cross-app tasks are NOT "two separate single-app tasks glued together."
They work because information or actions in one app CAUSE something to happen in another.

**The Key Test**: If you removed one app from the scenario, would the task still make complete sense?
- If YES → the apps aren't truly connected. Try again.
- If NO → the connection is genuine. 

**Natural Cross-App Information Flows:**
- Email received → alarm set / playlist created / order placed / payment sent / file saved
- Phone message received → Venmo payment / Amazon order / Splitwise expense
- Note contents → Spotify playlist / Gmail email / Venmo requests
- File in filesystem → email attachment / Simple Note import
- Spotify data → CSV file / email to someone
- Amazon order → Splitwise expense / Venmo request
- Venmo transaction → Splitwise record / phone notification

---

###  STRICT Anti-Patterns for Cross-App Tasks

**Anti-Pattern 1: Two unrelated tasks forced together**
 "Verify my account with the code from my email, fix the pending Venmo request, and like the crafting transaction."
→ Three operations, no logical connection between them.
 "I'm doing a security audit. Reset my Gmail password and delete my Amazon payment card."
→ "Security audit" is a fake justification. Real users have specific triggers.
 "I think my account was compromised — there's a suspicious login in my email. Reset the password immediately and remove the old payment card from Amazon to prevent unauthorized charges."

**Anti-Pattern 2: Apps mentioned but not truly needed together**
 "Update my Spotify playlist and also check my Gmail."
→ These don't depend on each other.
 "My workout partner sent me their favorite songs over email. Create a Spotify playlist from their recommendations."
→ Email content directly drives Spotify action.

**Anti-Pattern 3: The "I'm doing a X audit" framing**
 "I'm doing a financial audit. Show my Splitwise balances and attach a receipt."
 "I'm setting up a secure backup. Log into my file system and verify my notes account."
 "I need to submit expense reports this week. Pull up my group balances and attach the receipt I have for that payment I made in May."
 "I'm borrowing a colleague's laptop briefly. Verify my account, make the change I need, then log out."

**Anti-Pattern 4: Checklist of cross-app operations**
 "Update my address on Amazon, Venmo $50 to my friend, and forward that email to my sister."
→ Three disconnected tasks. No single event requires all three.
 "I just moved to a new apartment. Update my delivery address, pay back the friend who helped me move, and forward my new address details to my sister."
→ One event (moving) drives all three naturally.

---

###  Real Benchmark Examples — Study the Cross-App Logic

Each example has a clear information flow. Notice HOW the apps connect:

FLOW: Phone message (read request) → File System (find files) → Email (send)
"Lindsey has asked me to email them our vacation pictures. They are in my file system. Check their phone message for details and do as said."

FLOW: Amazon (order info) → Splitwise (split costs)
"I ordered a few t-shirts on amazon yesterday. Ones in navy blue are for me, ones in yellow are for Andrew, and the rest are for Robin. Add an expense in our splitwise group for the total cost shared among the three of us as per our respective shares."

FLOW: Email (read schedule) → Phone (set alarms)
"I received the weekly work meeting schedule from my manager via email. Add an alarm to my phone for every meeting 15 minutes before the scheduled time. The alarms should repeat weekly, labeled as per meeting name, with 15 minutes of snooze."

FLOW: Spotify (change password) → Phone (share with family)
"I share my spotify premium account with my siblings. I am having trouble logging in. Change its password and share it with them via phone text message."

FLOW: Email (find mistake in draft) → File System (find correct file) → Email (fix and send)
"My manager has asked for my headshot picture over email, to which I have drafted a response. But I have mistakenly attached my resume instead. Please fix it and send the email. The headshot is in my file system."

FLOW: Venmo (transactions this month) → Phone (contacts as filter)
"Befriend on Venmo anyone I have sent or received money from this month and unfriend everyone else."

FLOW: Email (bill received) → Venmo (send payment)
"Valerie booked a flight for me. They have sent me my part of the bill recently over email. Send them the owed amount on venmo with a description note, 'For the flight. Thank you!'."

---

### Task

First identify: what is the information flow between {APPS_NAMES} in this scenario?
What does the user receive/have in App A that makes an action in App B necessary?

Then write Bob's request from that situation.

Your query must match the Task Type specified at the top of this prompt.
It must also:
- Have a clear, inevitable cross-app information flow
- Have at least one element the agent must search for or infer across apps
- Describe ONE coherent life situation triggered by a real event
- Use implicit data references (no direct DB quotes)
- Make the cross-app connection feel unavoidable — not artificially constructed
- **Require at least one lookup-then-act pattern**: the agent must first retrieve data from one app (list/search/show), then use that result to perform a write operation in the same or another app. Pure single-step writes without lookup are too simple.
- **Prefer "all" or "each" scope over single items**: e.g., "forward all unread emails from X to Y" is better than "forward that email", because iteration over multiple items tests real agent capability and creates natural complexity through pagination and looping.
- **Stay within 25–55 words**. NEVER over 90 words.
- Sound like the 8 Target Style examples above — concise, real-event-triggered, direct.

### Output Format (JSON Only)
```json
[
    {{
        "user_query": "Bob's natural language request — one trigger event, clear cross-app information flow, all capabilities needed",
        "logic_pattern": "One short phrase: e.g., 'Email-triggered alarm setup', 'Shared purchase expense splitting', 'File-to-email handoff', 'Message-triggered payment'"
    }}
]
```
"""

def parse_cross_generator(response_text: str) -> list:
    if not response_text:
        return []
    try:
        content = response_text.strip()
        json_str = ""

        match_list = re.search(r'```(?:json)?\s*([\[{].*?[]}]*)\s*```', content, re.DOTALL | re.IGNORECASE)
        match_dict = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', content, re.DOTALL | re.IGNORECASE)

        if match_list:
            json_str = match_list.group(1)
        elif match_dict:
            json_str = f"[{match_dict.group(1)}]"
        else:
            start_idx = content.find('[')
            end_idx = content.rfind(']')
            if start_idx != -1 and end_idx != -1 and start_idx < end_idx:
                json_str = content[start_idx:end_idx+1]
            else:
                start_idx_dict = content.find('{')
                end_idx_dict = content.rfind('}')
                if start_idx_dict != -1 and end_idx_dict != -1 and start_idx_dict < end_idx_dict:
                    json_str = f"[{content[start_idx_dict:end_idx_dict+1]}]"
                else:
                    obj_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', content)
                    if obj_match:
                        json_str = f"[{obj_match.group(0)}]"
                    else:
                        json_str = content

        json_str = json_str.strip()

        try:
            parsed = json.loads(json_str)
            return parsed if isinstance(parsed, list) else [parsed]
        except json.JSONDecodeError:

            json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)

            try:
                parsed = json.loads(json_str)
                return parsed if isinstance(parsed, list) else [parsed]
            except json.JSONDecodeError:
                result = []

                json_objects = re.findall(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', content)
                for obj_str in json_objects:
                    try:
                        obj = json.loads(obj_str)
                        if isinstance(obj, dict) and "user_query" in obj:
                            result.append(obj)
                    except:
                        continue

                return result if result else []

    except json.JSONDecodeError as e:
        logger.error(f"[Parse Error] Cross Generator JSON parsing failed: {e}\nRaw: {response_text}")
        return []
    except Exception as e:
        logger.error(f"[Parse Error] Cross Generator: {e}")
        return []