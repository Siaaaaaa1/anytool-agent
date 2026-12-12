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
🚫 STRICT CONSTRAINT: Do NOT hallucinate or guess table names. You MUST strictly select from the entities listed below:

{DB_SCHEMA_OVERVIEW}

### Task Requirements
1. Evaluate which API combination represents the most realistic cross-app workflow balancing simple operations and complex multi-step flows. Prioritize groups where the apps are GENUINELY CONNECTED — information or actions in one app cause something to happen in another.
2. Select exactly ONE winning group index.
3. Identify which underlying Database Tables (Table Names) in EACH app would realistically need to be queried.
🚫 STRICT LIMIT: You MUST select a MAXIMUM of 4 tables per App. Prioritize the most crucial tables.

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

### Inputs

#### 1. This account

Read both apps first. The request needs one app because something there causes the action in the other. If one app has no mail, no note, or no payment, do not write a request that depends on it. A person, file, note, or past event may be named only when that string is in the account.

{DB_CONTENT}

#### 2. Capabilities you may draw on
The request needs both apps, because one holds the information and the other is where the assistant acts. It does not need every capability listed. Use the ones that belong to that handoff. Leave the rest for another request.
{ANCHOR_API_DETAILS}

#### 3. All capabilities available per app (for context)
{ALL_APIS_BRIEF}

---

### How to write the request

You are writing what this account's owner would say. One app holds the information, the other is where the assistant has to act. If you deleted either app, the request would no longer make sense.

Why this shape: people do not assign two chores and call it one task. They say what arrived or what they already keep, and what should happen because of it. Names, files, and note titles are copied from the account above. A phrase they want written into Venmo or an email can be new, and it goes in quotes for that reason.

Do this, in order:
1. Read the account data for {APPS_NAMES}. Find a record or a set in one app that gives the assistant something to use in the other.
2. Write one request. Say both apps in ordinary words. Point at the set by relationship or time when the job applies to all of them.
3. Do not reuse names from the example. Copy any specific name from this account only.

Example account, not this user:
simple note has a note of what each coworker owes from last night's dinner.
venmo shows some of those coworkers already paid.
phone has a message from Lindsey asking for the vacation pictures, which are in the file system.

Example request:
"I went to dinner with some coworkers yesterday and paid the whole bill. I noted each person's share in Simple Note. Some have already paid me on Venmo. Request the rest, with the note \"Work Dinner\"."

Example request:
"Lindsey asked me over phone text to email them our vacation pictures. They are in my file system. Read the message and send what they asked for."

Why these work: the note and the text message are the source, Venmo and email are the action, and the quoted note is wording to send, not a database key. "Coworkers" and "Lindsey" are people in that example account.

Now write for the real account above.

### Output Format (JSON Only)
```json
[
    {{
        "user_query": "the owner's request, in their voice",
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
