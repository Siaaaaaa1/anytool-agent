"""
anytool_agent/module/task_manager/strategies/api_driven/prompts/intra_domain.py
Module: intra_domain.py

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

def get_intra_schema(app_names: list) -> str:

    schemas = []
    for app in app_names:
        if app in APP_SCHEMA_MAP:
            schemas.append(APP_SCHEMA_MAP[app])
    return "\n\n".join(schemas)


TASK_TYPE_MODULES = {
    "A": """
### Your Task Type: A — Batch Operation
You must write a query where the user asks to perform an action on ALL elements
in a set that satisfy some condition. The key is operating on a COLLECTION, not a single item.

Real benchmark examples of this type:
- "Like all the songs and albums in my Spotify library that I have not liked yet."
- "Befriend on Venmo anyone I have sent or received money from this month and unfriend everyone else."
- "Label all email threads involving any of my coworkers as 'work' and involving friends as 'personal'."
- "Send $100 to each of my coworkers privately on Venmo with a note 'Thank you for the hard work!'"
- "Buy the top-rated gaming console controller for each of my siblings, delivered to their homes with gift wrapping."
- "Delete all my archived Gmail threads that are from before this calendar month."
- "Follow artists of all the songs and albums I have ever liked on Spotify."

Writing rules for Type A:
- The query MUST refer to a COLLECTION ("all my", "each of my", "anyone who", "for every X that Y")
- The condition for inclusion must be inferrable from context ("this month", "not yet liked", "my coworkers", "over 4.2 rating")
- The same action is applied to every element that meets the condition
- DO NOT name individual items from the DB — refer to the set by relationship, time, or status
- The trigger should be a natural life reason (settling up, maintenance, preparing for an event)
- Numbers and thresholds (ratings, amounts, counts) are user-defined standards — you CAN state them explicitly

Anti-patterns to avoid:
 "Delete the Movie Recommendations note." (single item, not a batch)
 "Send money to Sarah." (single person, not a collection)
 "Send money to everyone who helped me move last weekend."
 "Remove all songs from my playlist that I haven't listened to this year."
""",

    "B": """
### Your Task Type: B — Cross-Source Integration
You must write a query where information FLOWS from one source to another.
Something is READ from source A, and the result drives an action in target B.
The data dependency between the two must be clear and inevitable.

Real benchmark examples of this type:
- "I received the weekly meeting schedule from my manager via email. Add an alarm to my phone for every meeting 15 minutes before."
- "My workout partner sent me some songs over email. Make a new Spotify playlist titled 'New Workout' with those songs."
- "I jotted down some songs in Simple Note recently. Make a playlist titled 'Random Songs' out of it."
- "Extract expense info from my coworkers' emails and save it to reimbursements.csv in my file system."
- "Backup a list of songs from all my Spotify playlists into a CSV file and email it to my husband."
- "Lindsey has asked me to email them our vacation pictures. They are in my file system. Check their phone message for details and do as said."
- "My manager has asked for my headshot picture over email. I have drafted a response but mistakenly attached my resume. Fix it and send. The headshot is in my file system."

Writing rules for Type B:
- The information flow must be EXPLICIT in the story: something was received/stored somewhere, now act on it elsewhere
- Source and destination must be clearly different (different app, different format, different person)
- The user should NOT need to specify the exact data content — the agent reads and transfers it
- The trigger is usually an external event: someone sent me something, I received something, I saved something earlier
- The cross-source connection must feel INEVITABLE — removing either source or destination makes the task impossible
- Common flows: email→alarm, email→playlist, note→order, file→email, spotify→file, phone message→venmo

Anti-patterns to avoid:
 "Check my email and also update my Spotify." (no information flow between them)
 "Forward the hiking email and reset my password." (two unrelated operations)
 "Someone emailed me a list of songs. Create a Spotify playlist from it."
 "My schedule is in my notes. Set phone alarms for each item."
""",

    "C": """
### Your Task Type: C — Conditional Logic
You must write a query that contains an explicit decision point.
The agent must CHECK a condition first, then decide what action to take based on the result.
There must be at least ONE clear if/else branch in the task.

Real benchmark examples of this type:
- "If their number is in my phone contact book, accept the Splitwise invite; otherwise delete those messages."
- "Some of the job application emails have already been replied to, so the auto-reminder draft is not needed. Delete those drafts."
- "Attach resume.pdf to each draft. If it's already attached, update it. Then send the emails."
- "I want to buy one Apple Watch. I'm not sure whether to gift wrap via Amazon or buy wrapper separately. Do whatever is cheaper."
- "Skip the roommates who have already paid me for the Amazon subscription."
- "The last t-shirt I bought is too small. Buy a replacement in the next larger size. If available in white, prefer it; otherwise go with the same color."
- "I am seeking artist recommendations from coworkers via email and friends via phone messages. Follow all recommended artists on Spotify."

Writing rules for Type C:
- There must be ONE clear condition that splits behavior into two paths (if X then A, else B)
- The condition arises NATURALLY from the life situation — not artificially inserted
- The user should NOT know the answer to the condition — they are asking the agent to check
- Common natural conditions:
  * Already done vs not yet ("skip ones who already paid", "if already attached, update")
  * Available vs not available ("if available in white, prefer it")
  * Cheaper vs more expensive ("do whichever is cheaper")
  * In contact book vs not ("if their number is in my contacts")
  * Already replied vs not ("skip ones who have already replied")
- DO NOT make the condition overly complex — one clean decision point is enough

Anti-patterns to avoid:
 "Delete all my notes." (no condition, just a batch operation)
 "Send money to Sarah if she exists." (too trivial, not a real life condition)
 "I sent reminder drafts to employers last week. Some have now replied — delete the drafts for those."
 "Move items from my cart to wishlist if they are under 4.0 rating."
""",

    "D": """
### Your Task Type: D — Computation & Query
You must write a query where the user wants a CALCULATED RESULT, AGGREGATED STATISTIC, or RANKED LIST.
The agent must look up, aggregate, count, compare, or rank — then report back or use the result to act.

Real benchmark examples of this type:
- "How much did I spend on Amazon in this calendar year?"
- "How many priority-1 unread email threads are in my Gmail inbox?"
- "Give me 6 comma-separated artist names with the most songs in my Spotify playlists. If the same song is in multiple playlists, count it once."
- "What is my longest practiced-good-posture habit streak, in number of days, as per my Simple Note logs?"
- "How much money have I sent to others on Venmo this month so far?"
- "Songs of which genre have I liked the most in my Spotify song library?"
- "How much does my Amazon cart and wishlist cost in total, ignoring tax and delivery fees?"
- "How many days of Spotify premium subscription do I still have left?"
- "Tell me the card name I used for my last Spotify premium membership payment."

Writing rules for Type D:
- The query should ask for a SPECIFIC number, name, date, or ranked list — not a vague summary
- Time boundaries are natural and very common: "this month", "this year", "since I made the account", "last calendar month"
- The scope must be implicit but inferrable: "my playlists", "my library", "my inbox", "my orders"
- It is OK to ask for a calculation that drives a subsequent action:
  * "Each friend owes me $15 less than requested. Delete and remake with corrected amounts."
  * "My roommate forgot the 5% rent increase. Reject and send corrected amount."
- Output format can be specified: "comma-separated", "in DD-MM format", "rounded to nearest number"
- DO NOT ask for something requiring zero computation ("show me my balance" = not Type D)
- DO NOT ask for a full list dump — ask for a statistic, ranking, or filtered result

Anti-patterns to avoid:
 "Show me all my Amazon orders." (listing, not computation)
 "What is in my Spotify queue?" (retrieval, not aggregation)
 "How much have I spent on Amazon orders delivered to my work address this quarter?"
 "Which of my Venmo friends have I sent the most money to this year?"
""",

    "E": """
### Your Task Type: E — Iterative Search
You must write a query where the user wants the agent to REPEAT an action
until a specific stop condition is met. The agent loops, checking at each step.

Real benchmark examples of this type:
- "Keep going to the previous song on Spotify until you reach a song I have already liked."
- "Keep going to the next song on Spotify until you reach a song by Luna Starlight."
- "Keep going to the previous song on Spotify until you reach a song by Silent Thunder."

Writing rules for Type E:
- The repeating action must be clearly defined (navigate, scroll, iterate)
- The stop condition must be checkable at each step (liked status, artist name, date, label)
- This type is RARE — only use it when the APIs genuinely support sequential navigation
- The most natural home for Type E is Spotify queue navigation
- DO NOT force this type onto APIs that don't involve sequences or ordered collections

Anti-patterns to avoid:
 "Keep checking my email until I find one from my manager." (not a natural iteration)
 "Keep buying items until my budget runs out." (not a standard agent loop)
 "Keep skipping songs until you find one I haven't heard this week."
""",

    "F": """
### Your Task Type: F — Question Answering (read-only with answer)
You must write a query where the user is ASKING for a specific factual answer:
a number, a name, a date, a yes/no, a short list. The agent reads/aggregates data
and reports back via `complete_task(answer=...)`.

This is one of the most common real-user task types. The query MUST be phrased
as a direct question or "Tell me / Give me / Name" request.

Real benchmark examples of this type:
- "How many activities are completed in my bucket list as per my SimpleNote note?"
- "How much have I paid in prime membership since I made the amazon account?"
- "Tell me the card name I used for my last amazon prime membership payment."
- "How long is my longest Spotify playlist, in minutes, rounded to the nearest number?"
- "Who is the most followed artist I follow on Spotify?"
- "What is the title of the most-liked song in my Spotify playlists."
- "How many priority-1 unread email threads are in my Gmail inbox?"
- "How much money have I sent to others on venmo this month so far?"
- "Have I returned any office desk on amazon in this month? Say yes or no."
- "By when should everything from my yesterday's amazon order arrive? Tell me the date in DD-MM format."

Writing rules for Type F:
- Start with a question word: "How many", "How much", "How long", "What", "Who", "When", "Which", "Tell me", "Name", "Give me", "Have I"
- The expected answer is ONE concrete value: a number, a name, a date, a short list, or yes/no
- Time scope is often implicit but inferrable: "this month", "this year", "since I made the account", "yesterday"
- Output format may be specified: "rounded to the nearest", "comma-separated", "in DD-MM format", "say yes or no"
- The agent must compute/aggregate, NOT just dump a raw list
- Length: 8–25 words is ideal. Keep it natural.

Anti-patterns to avoid:
 "Show me my orders." (just a dump, no aggregation)
 "What's in my cart?" (retrieval, not computation)
 "How much would my Amazon cart cost in total, ignoring tax and delivery fees?"
 "Which 3 artists do I have the most liked songs from on Spotify?"
"""
}

def get_task_type_injection(task_type: str) -> str:

    return TASK_TYPE_MODULES.get(task_type.upper(), TASK_TYPE_MODULES["A"])


INTRA_DOMAIN_SELECTOR_PROMPT = """
You are an expert API Judge for Single-App Automation.
Your task is to evaluate {CANDIDATE_COUNT} groups of API combinations for a specific App, and select the ONE group that makes the most logical sense for a complex, realistic daily automation task.

### App Information
Target App: {APP_NAME}
App Description: {ALL_APPS_DESC}

### All Available APIs Overview
{TARGET_APP_API_DESCS}

### Candidate API Groups
{CANDIDATE_GROUPS_STR}

### AppWorld Database Schema Overview
Use the following exact schema to accurately determine the `required_tables`.
 STRICT CONSTRAINT: Do NOT hallucinate or guess table names. You MUST strictly select from the entities listed below:

{DB_SCHEMA_OVERVIEW}

### Task Requirements
1. Evaluate which API combination allows for effective single-app operations, balancing between simple CRUD operations and more complex operations (e.g., bulk actions, aggregations, deep filtering, or time-bound queries) based on realistic user needs.
2. Select exactly ONE winning group index.
3. Identify which underlying Database Tables (Table Names) would realistically need to be queried to provide context or parameters for this API combination.
 STRICT LIMIT: You MUST select a MAXIMUM of 4 tables per App. Prioritize the most crucial tables.

### Task Type Guide
After selecting the API group, suggest the most suitable task type for the Generator.
Choose ONE from A/B/C/D/E based on what this API combination naturally supports:

**Type A — Batch Operation**
The APIs can naturally operate on a COLLECTION of items at once.
Signal: APIs involve listing/searching + performing write operations on multiple results.
Example query shape: "Do X for all Y that satisfy Z."
Best when: selected APIs include a list/search API paired with a write API that applies to many items.

**Type B — Cross-Source Integration**
The APIs have a clear READ→WRITE directionality where data from one feeds into another.
Signal: one API reads/extracts data, another API consumes that data to create/update something.
Example query shape: "I received/saved X somewhere. Use it to do Y."
Best when: the selected APIs span two different data domains with an obvious dependency.
Note: For intra-app tasks, this can mean reading one entity and writing to a different entity in the same app.

**Type C — Conditional Logic**
The APIs include a status-check that determines which action to take.
Signal: one API checks existence/state, another performs the conditional action.
Example query shape: "If X is already done/exists/available, do A; otherwise do B."
Best when: selected APIs include both a read/check API and multiple possible write APIs.

**Type D — Computation & Query**
The APIs are primarily read/search/aggregate with no required write target, OR
a calculation must be performed before a write can happen.
Signal: APIs are mostly show_*/search_* type, or the task naturally produces a number/ranking.
Example query shape: "How much/many/which... ?" or "Calculate X, then do Y with the result."
Best when: selected APIs are read-heavy and the interesting challenge is the aggregation logic.

**Type E — Iterative Search** (use sparingly)
The APIs support sequential navigation with a checkable stop condition.
Signal: APIs include next/previous navigation paired with a status-check API.
Example query shape: "Keep doing X until Y condition is met."
Best when: APIs involve ordered sequences (music queue, email pagination).

**Type F — Question Answering** (read-only, answer returned)
The APIs are all read/search type and the task ends by reporting a factual answer.
Signal: no write API in the group; the natural output is a single number, name, date, or yes/no.
Example query shape: "How many X...?", "What is the Y...?", "Tell me...", "Have I...?"
Best when: selected APIs are purely show_*/search_* and the interesting challenge is the aggregation or lookup logic, not any state change.

### How to choose your suggested_task_type:
- Look at the shape of the selected APIs. What do they DO together?
- A list API + write API applied to results → Type A
- A read API whose output feeds a create/update API → Type B
- A check API + conditional write API → Type C
- Mostly read/aggregate APIs with a follow-up write → Type D
- Navigation API + stop-condition check API → Type E
- All read APIs, output is a direct factual answer → Type F
- When in doubt between multiple types, pick the one that produces the most INTERESTING and REALISTIC query for a real user.

### Output Format (JSON Only)
```json
{{
    "selected_group_index": 1,
    "selected_apis": ["api_name_1", "api_name_2"],
    "reasoning": "Brief explanation of why this combination supports advanced/complex tasks.",
    "required_tables": ["table_name_1", "table_name_2"],
    "suggested_task_type": "A",
    "type_reasoning": "One sentence explaining why this API group fits the chosen type."
}}
```
"""

def parse_intra_selector(response_text: str) -> dict:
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
        logger.error(f"[Parse Error] Intra Selector JSON parsing failed: {e}\nRaw: {response_text}")
        return {}
    except Exception as e:
        logger.error(f"[Parse Error] Intra Selector: {e}")
        return {}


INTRA_DOMAIN_GENERATOR_PROMPT = """
You are a scenario writer for a personal assistant benchmark.
Your job is to write ONE realistic, natural user request for the {APP_NAME} app.

{TASK_TYPE_INJECTION}
{GOLD_FEW_SHOT}
---

###  Target Style — Match These Real Test Queries

Your generated query MUST sound like these real user requests (concise, imperative, no filler):

1. "Send $73 to Troy via Venmo. You may need to make me an account first, if I do not have one."
2. "Buy me a t-shirt for Jeremy from Amazon in their favorite color (see phone text message)."
3. "Like all the songs from the artists I follow on Spotify."
4. "Tell me the card name I used for my last amazon prime membership payment?"
5. "How much have I paid in prime membership since I made the amazon account?"
6. "Set my weekday wake up alarm snooze to 5 minutes."
7. "Delete all my Gmail drafts that have empty subject and body."
8. "How many activities are completed in my bucket list as per my SimpleNote note?"
9. "Make me an amazon account with monthly prime membership."
10. "Mark everything in my Gmail inbox and outbox before the last calendar month as read."

###  STYLE HARD CONSTRAINTS (violation = invalid query)

1. **Length**: Target **15–35 words** by default. NEVER exceed 70 words. Short single-step requests (5–15 words) are also good. If a LENGTH rule is given in the style-override section above, that rule takes precedence.
2. **No HOW**: State only WHAT the user wants. Do NOT pre-list which APIs are needed, do NOT explain the steps the agent should take.
3. **No "audit/review/cleanup" openers**: These are fake motivations. Real users say what happened ("I bought X", "My manager sent Y") or what they want ("Send X", "How many Y").
4. **Imperative or question form**: Start with a verb ("Send...", "Buy...", "Make...", "Place..."), or a question word ("How many...", "What is...", "Tell me...", "Who...").
5. **Use "I" / "me" / "my"** as if writing to a personal assistant.
6. **No checklist structure** ("Do X, then Y, then Z, and Z"): one coherent request.
7. **NO CONDITIONAL LOGIC** (unless you are writing a **Type C** task): For all other types, never write "If X then Y, otherwise Z" or "if I have X" or "if there is X". The task outcome must be deterministic regardless of what data exists. Use concrete references to things we KNOW exist in the DB data shown above. Type C tasks are the only exception where a single clear if/else branch is intentional.

---

### Inputs

#### 1. Real User Data — Data-First: Start With What EXISTS, Then Write the Query

️ **NEW RULE (Data-First)**: Before imagining a scenario, scan the DB data below and identify:
- What specific entities exist? (playlists, orders, contacts, messages, etc.)
- What actions have already happened? (payments made, songs added, emails received)
- What counts or states can be observed? (number of items, unread status, amounts)

Then write a query that references things you CONFIRMED exist. This prevents "delete notifications" when there are no notifications.

**Correct usage (data-first)**:
 "I see there are 3 Amazon orders from this month → write a query about this month's orders"
 "I see there are songs in the queue → write a query operating on the queue"
 "I see there are multiple playlists → write a query about modifying playlists"

**WRONG (scenario-first, breaks GT)**:
 Writing "delete my oldest messages" when the DB shows 0 messages
 Writing "send a reminder to all my contacts" when the DB shows 0 contacts
 Writing "mark all unread notifications as read" when DB shows 0 notifications

Numbers and thresholds in the query should come from USER'S STANDARDS, not copied from DB:
 "at least 4.2 rating" (user's own standard)
 "within $30" (user's budget)
 "over 4 reviews" (user's threshold)
 "the item with rating 4.3" (copied from a specific DB row)

{DB_CONTENT}

#### 2. Required Capabilities — Your query MUST naturally need ALL of these
The following capabilities will be used to complete this task.
Your generated query must create a situation where ALL of these capabilities
are naturally needed — not just one of them, and not as disconnected operations.
If multiple capabilities are listed, find ONE coherent life situation that requires all of them.
{ANCHOR_API_DETAILS}

#### 3. All capabilities available in {APP_NAME} (for context)
{ALL_APIS_BRIEF}

---

### The Core Rule: Write the Situation, Not the Steps

The query must describe what the user WANTS based on something that HAPPENED in their life.
The personal assistant figures out the steps. The user just states the situation or outcome.

**The Key Question**: "What event or situation in Bob's life would make him NATURALLY need these capabilities?"

Find the real-world trigger event first, then write the query from Bob's perspective.

---

###  STRICT Anti-Patterns — Never Do These

**Anti-Pattern 1: The "I'm doing a X audit/review/cleanup" opener**
These are fake motivations. Real users have specific triggers.
 "I'm doing a privacy audit on my account. Please find my most recently liked playlist."
 "I'm conducting a workspace audit. Show my account details and rename my section."
 "I'm doing a financial review for the spring. Show me my group balances."
 Instead: Start with something that HAPPENED. "My subscription renews soon and I want to check..."
 Instead: "We just finished the trip and I need to settle up..."
 Instead: "My manager updated the meeting schedule and I need to..."

**Anti-Pattern 2: Checklist structure**
 "Please mark all my notifications as read, remove the like from that transaction, and show me the profile status for the person who sent me money."
→ Three unrelated operations. No unifying situation.
 Instead: Find ONE situation that naturally requires all three:
"I've been inactive on Venmo for a week. Catch me up — clear the notification noise, fix that accidental like I left on a recent transaction, and let me know if the person who just sent me money is someone I'm connected with."

**Anti-Pattern 3: Direct DB content in the query**
 "Remove the subtask about preparing the gear." (describes subtask content directly)
 "Delete the Health Supplements payment request for $88." (copies DB amount and name)
 "Update the Crafternoon transaction." (copies DB transaction name)
 "Since we're renting equipment now, the prep work subtask is no longer needed — remove it."
 "There's a payment request I received recently that I don't recognize. Please deny it."
 "I attended a craft event last weekend and paid through Venmo. Add a thank-you comment to that transaction."

**Anti-Pattern 4: No inference required**
 "Delete the Movie Recommendations note." (agent just searches exact title, zero inference)
 "Mark the weekend hike email thread as spam." (subject spelled out, zero search needed)
 "I've finished watching everything on my list. Clean up the relevant note."
 "I'm getting too much noise from a contact who keeps emailing me about outdoor plans. Mark that thread as spam."

---

###  Trigger Event Patterns That Work

Use one of these structural patterns to find your scenario:

**Pattern 1: Something happened externally → I need to respond**
"[External event] → [action requiring the capabilities]"
- "I received the weekly meeting schedule from my manager via email. Add an alarm for each meeting."
- "Valerie booked a flight for me and sent me my part of the bill. Send them the owed amount on Venmo."
- "My roommate asked me to return something I ordered for them. Check my messages and do as instructed."

**Pattern 2: I did something → now I need to handle the consequences**
"[Past action I took] → [follow-up requiring the capabilities]"
- "I sent out job application emails last week. Reply with a gentle reminder to everyone who hasn't responded in 48 hours."
- "I made Venmo payment requests to some friends yesterday. I made a calculation error — delete and remake with corrected amounts."
- "I ordered t-shirts on Amazon yesterday. Split the cost with the relevant people on Splitwise."

**Pattern 3: I have a recurring system → update it**
"[System/log I maintain] → [update it with new data]"
- "I keep a monthly log of total expenses I made on Amazon in a SimpleNote note. Update it with this month's entry."
- "I maintain my habit tracking logs in Simple Note. Add today's entry, same as yesterday except I had good posture today."
- "I keep a log of all my liked songs in Simple Note. Add release month information for the ones that are missing it."

**Pattern 4: Preparing for something → set it up**
"[Upcoming event/change] → [setup actions needed]"
- "I'm going on a bigger trip than planned. Update the quantity of hiking gear in my cart — I'll need more now."
- "My weekly standup time changed. Update my phone alarm as per my manager's email, 5 minutes before the meeting."
- "I'm throwing a party for my friends this Saturday. Buy backpacks on Amazon with at least 4.5 rating for each invitee."

---

###  Real Benchmark Examples — Study the Trigger Events

Notice each example has a clear real-world trigger, uses implicit references, and requires the agent to figure something out:

"I liked that last t-shirt I bought on amazon. Place a new order for the same in navy blue and black, one each. Make sure to get the size as per that order, and have them delivered home."
→ Trigger: liked a past purchase. Agent must: find last t-shirt order, extract size, place new order.

"My roommates and I went for a dinner yesterday. I paid for the taxi back and forth (total $60) and Nancy paid for everyone's food (total $128). Both are to be shared equally. Make necessary payment requests with a note 'For Taxi', and a payment to Nancy with a note 'For Food', on venmo."
→ Trigger: shared dinner happened. Agent must: identify roommates, calculate shares, send requests.

"I sent out many job application emails this week. I had scheduled an auto-reminder for each to be sent after 1 week. Some have already replied so the reminder is not needed. Please delete those drafts."
→ Trigger: some applicants replied. Agent must: cross-reference sent emails with replies, delete matching drafts.

"Like all the songs and albums in my Spotify song and album library, respectively, that I have not liked yet."
→ Trigger: maintenance task. Agent must: check liked status for each item, act only on unliked ones.

"I keep a monthly log of total expenses I made on Amazon in a SimpleNote note. Update it with this month's entry."
→ Trigger: monthly routine. Agent must: find the note, calculate this month's Amazon total, append entry.

"Move all food processors from my amazon cart to wish list."
→ Trigger: changed plans. Agent must: find food processors specifically in cart, move them.

---

### Task

First identify: what trigger event in Bob's life would make him naturally need ALL the required capabilities listed above?
Then write his request from that situation.

Your query must match the Task Type specified at the top of this prompt.
It must also:
- Have at least one element the agent must search for or infer
- Describe a life situation triggered by a real event, not an "audit" or "review"
- Use implicit references to data (no direct DB quotes)
- Have all required operations flow from ONE coherent situation
- **Stay within 15–35 words** (occasionally 5–15 for short single-step actions). NEVER over 60 words.
- Sound like the 10 Target Style examples above — concise, real, direct.
- **Require at least one lookup-then-act pattern**: the agent must first retrieve data (list/search/show), then use that result to perform a write operation. Pure single-step write tasks without lookup are too simple.
- **Prefer "all" or "each" scope over single items**: e.g., "like all songs I haven't liked yet" is better than "like song X", because it requires iteration and tests real agent capability.

### Output Format (JSON Only)
```json
[
    {{
        "user_query": "Bob's natural language request — triggered by a real event, situation-driven, all capabilities naturally needed"
    }}
]
```
"""

def parse_intra_generator(response_text: str) -> list:
    if not response_text:
        return []
    try:
        content = response_text.strip()
        json_str = ""

        match = re.search(r'```(?:json)?\s*([\[{].*?[]}]*)\s*```', content, re.DOTALL | re.IGNORECASE)

        if match:
            json_str = match.group(1).strip()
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
                        return []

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
        logger.error(f"[Parse Error] Intra Generator JSON parsing failed: {e}\nRaw: {response_text}")
        return []
    except Exception as e:
        logger.error(f"[Parse Error] Intra Generator: {e}")
        return []