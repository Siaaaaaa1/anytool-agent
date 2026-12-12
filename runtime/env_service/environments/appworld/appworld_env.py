# -*- coding: utf-8 -*-

from typing import Any, Dict, List
import logging
import re
import json
from copy import deepcopy

from fastapi.encoders import ENCODERS_BY_TYPE
from jinja2 import Template

from appworld import AppWorld
from appworld.evaluator import evaluate_task
from appworld import load_task_ids
from appworld.collections.models import ModelCollection, ModelCollectionPair
from appworld.apps.model_lib import get_db_home_path
from appworld.task import Task as AppWorldTask

from anytool.outcomes import request_evidence, snapshot_changes
from env_service.base import BaseEnv
from env_service.registry import Registry
from env_service.trajectory import StateMessage, ActionMessage, ToolCall

_logger = logging.getLogger(__name__)

ENCODERS_BY_TYPE[type(...)] = lambda _: None
try:
    from openai._types import NotGiven, NotGivenType  # type: ignore

    ENCODERS_BY_TYPE[NotGiven] = lambda _: None
    ENCODERS_BY_TYPE[NotGivenType] = lambda _: None
except ImportError:
    pass

Env_prompt = """
Tools:
appworld

Arguments:
code

Examples:
"arguments": "{\"code\": \"print(apis.api_docs.show_app_descriptions())\"}",
                "name": "appworld"

Descriptions:

"""

SUPER_API_PROMPT = """

Here are three key APIs that you need to know to get more information

# To get a list of apps that are available to you.
print(apis.api_docs.show_app_descriptions())

# To get the list of apis under any app listed above, e.g. supervisor
print(apis.api_docs.show_api_descriptions(app_name='supervisor'))

# To get the specification of a particular api, e.g. supervisor app's
# show_account_passwords
print(apis.api_docs.show_api_doc(app_name='supervisor',
api_name='show_account_passwords'))

Each code execution will produce an output that you can use in
subsequent calls. Using these APIs, you can now generate code, that
the environment will execute, to solve the task.
"""

full_code_regex = r"```python\n(.*?)```"
partial_code_regex = r".*```python\n(.*)"

PROMPT_TEMPLATE = """
USER:
I am your supervisor and you are a super intelligent AI Assistant
whose job is to achieve my day-to-day tasks completely autonomously.

To do this, you will need to interact with app/s (e.g., spotify,
venmo etc) using their associated APIs on my behalf. For this you
will undertake a *multi-step conversation* using a python REPL
environment. That is, you will write the python code and the
environment will execute it and show you the result, based on
which, you will write python code for the next step and so on,
until you've achieved the goal. This environment will let you
interact with app/s using their associated APIs on my behalf.

Here are three key APIs that you need to know to get more
information

# To get a list of apps that are available to you.

```python
print(apis.api_docs.show_app_descriptions())
```

# To get the list of apis under any app listed above, e.g. spotify

```python
print(apis.api_docs.show_api_descriptions(app_name='spotify'))
```

# To get the specification of a particular api, e.g.
# spotify app's login api

```python
print(apis.api_docs.show_api_doc(app_name='spotify', api_name='login'))
```

Each code execution will produce an output that you can use
in subsequent calls.
Using these APIs, you can now generate code, that I will
execute, to solve the task.
Let's start with the task

My name is: {{ main_user.first_name }}
{{ main_user.last_name }}.
My personal email is {{ main_user.email }} and phone number
is {{ main_user.phone_number }}.
Task: Accept all pending Venmo payment requests from my friends.

ASSISTANT:
I'll retrieve the supervisor's account credentials and keep them in the session.
I'll need Phone to identify friends and Venmo to review their requests.

Code:
```python
passwords = apis.supervisor.show_account_passwords()
pw_dict = {p["account_name"]: p["password"] for p in passwords}
print("Credentials loaded.")
```


USER:
Output:
```
Credentials loaded.
```


ASSISTANT:
I'll sign in to Phone with the supervisor's phone number and the
Phone password from the credential list, then save the token.

Code:
```python
phone_result = apis.phone.login(
    username='{{ main_user.phone_number }}',
    password=pw_dict["phone"])
phone_token = phone_result["access_token"]
print("Signed in to phone.")
```


USER:
Output:
```
Signed in to phone.
```


ASSISTANT:
I'll collect all contacts tagged as friends and keep their email
addresses to match against the pending requests.

Code:
```python
def fetch_all(fetch):
    items = []
    page_index = 0
    while True:
        page = fetch(page_index)
        items.extend(page)
        if len(page) < 20:
            return items
        page_index += 1

friends = fetch_all(lambda i: apis.phone.search_contacts(
    access_token=phone_token, relationship="friend", page_index=i, page_limit=20))
friend_emails = {c["email"] for c in friends}
print(f"Found {len(friend_emails)} friends:")
for c in friends:
    print(f"  {c['first_name']} {c['last_name']}: {c['email']}")
```


USER:
Output:
```
Found 3 friends:
  Alice Smith: alice@example.com
  Bob Jones: bob@example.com
  Carol Lee: carol@example.com
```


ASSISTANT:
I have 3 friends' emails from the Phone app. Now I need to
cross-reference with Venmo. I'll login to Venmo (which uses
email as username, unlike Phone), then fetch pending payment
requests and accept only those from my friends.

Code:
```python
venmo_result = apis.venmo.login(
    username='{{ main_user.email }}',
    password=pw_dict["venmo"])
venmo_token = venmo_result["access_token"]
pending = fetch_all(lambda i: apis.venmo.show_received_payment_requests(
    access_token=venmo_token, status="pending", page_index=i, page_limit=20))
print(f"Found {len(pending)} pending requests:")
for req in pending:
    print(f"  From {req['sender']['email']}: ${req['amount']} - {req['description']}")
```


USER:
Output:
```
Found 4 pending requests:
  From alice@example.com: $25.0 - Lunch last Tuesday
  From bob@example.com: $50.0 - Concert tickets
  From dave@example.com: $15.0 - Coffee
  From carol@example.com: $30.0 - Birthday gift split
```


ASSISTANT:
I see 4 pending requests, but only 3 are from my friends
(Alice, Bob, Carol). Dave is not in my friends list, so I
should skip his request. Let me approve only the ones from
friends.

Code:
```python
accepted = 0
for req in pending:
    if req["sender"]["email"] in friend_emails:
        result = apis.venmo.approve_payment_request(
            payment_request_id=req["payment_request_id"],
            access_token=venmo_token)
        print(f"Accepted: {req['sender']['email']} ${req['amount']} - {result['message']}")
        accepted += 1
    else:
        print(f"Skipped (not a friend): {req['sender']['email']}")
print(f"Done: accepted {accepted} of {len(pending)} requests")
```


USER:
Output:
```
Accepted: alice@example.com $25.0 - Payment request approved.
Accepted: bob@example.com $50.0 - Payment request approved.
Skipped (not a friend): dave@example.com
Accepted: carol@example.com $30.0 - Payment request approved.
Done: accepted 3 of 4 requests
```


ASSISTANT:
All 3 pending requests from friends have been accepted.
Dave's request was correctly skipped since he is not a friend.
This is an action-only task with no value to return, so I call
complete_task without the answer argument.

Code:
```python
apis.supervisor.complete_task()
```


USER:
Output:
Marked the active task complete.


----------------------------------------------

USER:
The available apps are:
```
{{ app_descriptions }}
```

**Key instructions**:
(1) Make sure to end code blocks with ``` followed by a newline(\\n).

(2) Remember you can use the variables in your code in subsequent
code blocks.

(3) Remember that the email addresses, access tokens and variables
in the example above are not valid anymore.

(4) You can use the "supervisor" app to get information about my accounts
and use the "phone" app to get information about friends and family.
Note: phone.login uses your phone_number as username, while other
apps like venmo, spotify use your email as username.

(5) Write small chunks of code and only one chunk of code in every step.
Make sure everything is working correctly before making
any irreversible change.

(6) When looking for specific items, prefer search/find APIs over
listing all items and paging through them. Use filters and search
parameters whenever available. If pagination is necessary, make
sure to consider all pages.

(7) Prioritize task completion over information gathering.
Avoid repeating the same operation. When you encounter an error,
diagnose the cause and adapt your approach.

(8) A successful API response (e.g. "Payment approved",
"Playlist created") only confirms that single operation succeeded.
It does NOT mean the overall task is done. Before calling
complete_task, re-read the original task instruction and verify
every sub-goal has been addressed. For tasks involving multiple
items (e.g. "accept all requests", "for each song"), make sure
you have processed ALL of them, not just the first one.

(8b) TIME / DATES: This environment runs on a SIMULATED clock, so
the real wall-clock `datetime.now()` is WRONG and will silently
return the wrong "today". To reason about "today", "yesterday",
"last week", "this month", etc., use AppWorld's clock:
```python
from appworld.common.datetime import DateTime, pendulum
now = DateTime.now()                       # simulated current time
start = DateTime.now().start_of("day")     # midnight today
last_week = DateTime.now().subtract(days=7)
ts = pendulum.parse(item["created_at"])    # parse an API timestamp
```
Compare parsed timestamps against these windows to filter a
collection by time.

(9) Once you have completed the task:
- If the task asked for information (how many, what is, which, show me,
  tell me, check, verify), you MUST return the answer:
  apis.supervisor.complete_task(answer=<answer>)
  The answer must be concise (a number, a name, a list, or yes/no).
  e.g. `complete_task(answer=3)` for "How many songs are in my queue?"
  e.g. `complete_task(answer="Alice, Bob")` for "Who are my friends?"
- For action tasks (create, delete, update, send, move, etc.), call:
  apis.supervisor.complete_task()

USER:
Using these APIs, now generate code to solve the actual task:

My name is: {{ main_user.first_name }} {{ main_user.last_name }}.
My personal email is {{ main_user.email }}
and phone number is {{ main_user.phone_number }}.

"""

@Registry.register("appworld")
class AppworldEnv(BaseEnv):
    def __init__(
        self,
        task_id: str = None,
        instance_id: str = None,
        params: Dict = None,
    ):
        self.task_id = task_id
        self.instance_id = instance_id
        self.world = None
        self.params = params or {}

    def get_init_state(self, params: Dict = None):
        params = params or {}
        self.world = AppWorld(
            task_id=self.task_id,
            experiment_name=self.instance_id,
        )

        self.tools_info = Env_prompt + SUPER_API_PROMPT

        self.query = self._get_query(params)
        return {
            "state": [
                {"role": "system", "content": self.query},
                {"role": "user", "content": self.world.task.instruction},
            ],
            "info": {"instance_id": self.instance_id, "task_id": self.task_id},
        }

    def _get_query(self, params) -> str:
        if (
            "prompt" in params
            and isinstance(params["prompt"], bool)
            and not params["prompt"]
        ):
            use_template = False
        else:
            use_template = True

        template = Template(PROMPT_TEMPLATE)

        app_descriptions = json.dumps(
            [
                {"name": k, "description": v}
                for (k, v) in self.world.task.app_descriptions.items()
            ],
            indent=1,
        )
        template_params = {
            "main_user": self.world.task.supervisor,
            "app_descriptions": app_descriptions,
        }
        output_str = template.render(template_params)

        if not use_template:
            return output_str.split("USER:")[-1]

        return output_str

    def step(self, action: Dict, params: Dict = None):
        params = params or {}
        action_msg = ActionMessage(**action)

        state_message = self.transition(action_msg)

        is_terminated = self.world.task_completed()

        reward = self.evaluate(params) if is_terminated else 0.0

        return {
            "state": [
                state_message.simple_dict,
            ],
            "reward": reward,
            "is_terminated": is_terminated,
            "info": {},
        }

    def evaluate(self, messages: Dict = None, params: Dict = None) -> float:
        messages = messages or {}
        params = params or {}
        sparse = (
            "sparse" in params
            and isinstance(params["sparse"], bool)
            and params["sparse"]
        )

        tracker = evaluate_task(
            task_id=self.task_id,
            experiment_name=self.instance_id,
            suppress_errors=True,
            save_report=False,
        )
        num_passes = len(tracker.passes)
        num_failures = len(tracker.failures)
        if sparse:
            return float(num_failures == 0)
        total = num_passes + num_failures
        if total == 0:
            return 0.0
        return num_passes / total

    def get_info(self,messages: Dict[str, Any] = None,
        params: Dict[str, Any] = None,):
        return self.tools_info

    def fetch_db_data(self, app_tables: dict) -> dict:

        if not self.world:
            return {}

        app_tables_repr = repr(app_tables)

        code = f"""
import json as _json
import random as _rnd

_app_tables = {app_tables_repr}

# ---------- helpers ----------
_q_chars = "abcdefghijklmnopqrstuvwxyz0123456789"

def _random_query(min_len=2, max_len=4):
    n = _rnd.randint(min_len, max_len)
    return "".join(_rnd.choice(_q_chars) for _ in range(n))

def _shuffled_query_list(base_seq, n_random=8):
    # Shuffle fixed keywords and inject random short queries so each fetch varies.
    out = list(base_seq)
    for _ in range(n_random):
        out.append(_random_query(2, 5))
    _rnd.shuffle(out)
    return out

def _shuffled_page_indices(max_pages):
    pages = list(range(max_pages))
    _rnd.shuffle(pages)
    return pages

def _paginate(fn, **kw):
    rows = []
    for _pg in range(10):
        try:
            _d = fn(page_index=_pg, page_limit=20, **kw)
            if not _d:
                break
            rows.extend(_d if isinstance(_d, list) else [_d])
            if len(rows) >= 50:
                break
        except Exception:
            break
    return rows[:50]

def _wrap(v):
    if v is None:
        return []
    return v if isinstance(v, list) else [v]

# The username each app's login expects is NOT the same everywhere. The tool
# manual documents phone.login(username=...) as "Your account phone_number",
# while every other app takes the account email. Passing the email to phone
# produced an empty token, so all six phone tables came back with 0 rows on
# 99/99 (Contact) and 28/28 (Alarm) generation calls of the 2026-09-30 probes,
# while the expert -- which looks the phone number up first -- succeeded on the
# same sandboxes. Measured on task 82e2fac_1: login with phone_number returns
# 14 contacts and 7 alarms; login with email returns nothing.
def _login_username(app_name, profile):
    p = profile or {{}}
    if app_name == "phone":
        return p.get("phone_number") or p.get("email") or ""
    return p.get("email") or ""


def _try_login(app_name, profile, pw_dict):
    try:
        r = getattr(apis, app_name).login(
            username=_login_username(app_name, profile),
            password=pw_dict.get(app_name, ""))
        return (r or {{}}).get("access_token", "")
    except Exception:
        return ""

# show_tasks REQUIRES project_id (the manual marks it required and documents 0
# as the Inbox), so calling it with only a token raised 422 and the caller's
# bare except turned that into []: todoist.Task came back empty on 34/34
# generation calls while todoist.Project returned rows on 19/19 in those same
# calls. Iterating the projects is what the expert does (show_tasks(project_id=254)).
def _todoist_projects(tok):
    ids = [0]
    try:
        for pg in range(5):
            raw = apis.todoist.show_projects(access_token=tok, page_index=pg, page_limit=20)
            if not raw:
                break
            for pr in (raw if isinstance(raw, list) else [raw]):
                if isinstance(pr, dict) and pr.get("project_id") is not None:
                    pid = pr["project_id"]
                    if pid not in ids:
                        ids.append(pid)
            if len(ids) >= 25:
                break
    except Exception:
        pass
    return ids[:25]


def _todoist_all_tasks(tok):
    tasks = []
    seen = set()
    for pid in _todoist_projects(tok):
        try:
            raw = apis.todoist.show_tasks(access_token=tok, project_id=pid)
        except Exception:
            continue
        if not isinstance(raw, dict):
            continue
        groups = [(None, raw.get("no_section_tasks") or [])]
        for sec in (raw.get("sections") or []):
            if isinstance(sec, dict):
                groups.append((sec.get("section_id"), sec.get("tasks") or []))
        for sec_id, group in groups:
            for t in group:
                if not isinstance(t, dict):
                    continue
                tid = t.get("task_id")
                if tid is None or tid in seen:
                    continue
                seen.add(tid)
                row = dict(t)
                row.setdefault("project_id", pid)
                if sec_id is not None:
                    row.setdefault("section_id", sec_id)
                tasks.append(row)
        if len(tasks) >= 50:
            break
    return tasks[:50]


# show_profile needs the person to look up. Measured on 82e2fac_1:
#   show_profile(access_token=tok)                 -> 422 "Account for this email does not exist"
#   show_profile(access_token=tok, email=<own>)    -> the profile
#   show_profile(access_token=tok, user_email=...) -> 422 (not a parameter of this API,
#                                                       despite what the expert sometimes passes)
# venmo.User was therefore 0 rows on 184/184 generation calls.
def _venmo_own_profile(tok, email):
    try:
        r = apis.venmo.show_profile(access_token=tok, email=email)
        return [r] if isinstance(r, dict) else _wrap(r)
    except Exception:
        return []

def _dedupe_by_key(rows, key):
    seen, out = set(), []
    for r in rows:
        if not isinstance(r, dict):
            continue
        rid = r.get(key)
        if rid is None or rid in seen:
            continue
        seen.add(rid)
        out.append(r)
    return out

def _amazon_products_sample(_tok):
    # No list-all API; empty query often returns nothing. Broad multi-query + dedupe.
    accum = []
    _queries = _shuffled_query_list((
        "a", "e", "i", "o", "u", "the", "and", "book", "music", "phone", "game", "home",
        "cable", "lamp", "desk", "chair", "bag", "shoe", "watch", "gift", "toy", "tool",
        "food", "care", "sport", "art", "light", "usb", "case", "cord", "kit", "set",
        "1", "2", "3", "pro", "max", "mini", "plus", "new", "best", "top", "sale",
    ), n_random=10)
    for q in _queries:
        if len(_dedupe_by_key(accum, "product_id")) >= 50:
            break
        try:
            for pg in range(5):
                d = apis.amazon.search_products(query=q, page_index=pg, page_limit=20)
                if not d:
                    break
                accum.extend(d if isinstance(d, list) else [d])
                if len(_dedupe_by_key(accum, "product_id")) >= 50:
                    break
        except Exception:
            continue
    return _dedupe_by_key(accum, "product_id")[:50]

def _spotify_songs_sample(tok):
    # Prefer user's library (paginated, real rows); backfill with multi-query search.
    accum = []
    try:
        for pg in _shuffled_page_indices(10):
            d = apis.spotify.show_song_library(access_token=tok, page_index=pg, page_limit=20)
            if not d:
                continue
            accum.extend(d if isinstance(d, list) else [d])
            if len(_dedupe_by_key(accum, "song_id")) >= 50:
                break
    except Exception:
        pass
    if len(_dedupe_by_key(accum, "song_id")) < 12:
        _sq = _shuffled_query_list((
            "a", "e", "love", "the", "rock", "pop", "jazz", "one", "night", "blue", "red",
            "sun", "moon", "star", "heart", "dream", "time", "world", "day", "rain", "fire",
            "gold", "city", "road", "home", "life", "free", "wild", "baby", "song", "beat",
        ), n_random=10)
        for q in _sq:
            if len(_dedupe_by_key(accum, "song_id")) >= 50:
                break
            try:
                for pg in range(3):
                    d = apis.spotify.search_songs(query=q, page_index=pg, page_limit=20)
                    if not d:
                        break
                    accum.extend(d if isinstance(d, list) else [d])
                    if len(_dedupe_by_key(accum, "song_id")) >= 50:
                        break
            except Exception:
                continue
    return _dedupe_by_key(accum, "song_id")[:50]

def _spotify_albums_sample(tok):
    accum = []
    try:
        for pg in _shuffled_page_indices(10):
            d = apis.spotify.show_album_library(access_token=tok, page_index=pg, page_limit=20)
            if not d:
                continue
            accum.extend(d if isinstance(d, list) else [d])
            if len(_dedupe_by_key(accum, "album_id")) >= 50:
                break
    except Exception:
        pass
    if len(_dedupe_by_key(accum, "album_id")) < 12:
        _aq = _shuffled_query_list((
            "a", "e", "live", "best", "classic", "gold", "red", "blue", "summer", "winter",
            "love", "night", "day", "star", "rock", "soul", "mix", "vol", "hits", "deluxe",
        ), n_random=8)
        for q in _aq:
            if len(_dedupe_by_key(accum, "album_id")) >= 50:
                break
            try:
                for pg in range(3):
                    d = apis.spotify.search_albums(query=q, page_index=pg, page_limit=20)
                    if not d:
                        break
                    accum.extend(d if isinstance(d, list) else [d])
                    if len(_dedupe_by_key(accum, "album_id")) >= 50:
                        break
            except Exception:
                continue
    # album rows use album_id per API schema
    return _dedupe_by_key(accum, "album_id")[:50]

def _phone_contacts_sample(tok):
    accum = []
    for q in _shuffled_query_list(("", " ", "a", "e", "i", "o", "u", "m", "s", "j", "the", "and", "son", "lee", "kim"), n_random=6):
        if len(_dedupe_by_key(accum, "contact_id")) >= 50:
            break
        try:
            for pg in range(5):
                d = apis.phone.search_contacts(access_token=tok, query=q, page_index=pg, page_limit=20)
                if not d:
                    break
                accum.extend(d if isinstance(d, list) else [d])
                if len(_dedupe_by_key(accum, "contact_id")) >= 50:
                    break
        except Exception:
            continue
    return _dedupe_by_key(accum, "contact_id")[:50]

def _simple_note_notes_sample(tok):
    accum = []
    for q in _shuffled_query_list(("", " ", "a", "e", "todo", "list", "idea", "note", "meeting", "work", "home"), n_random=6):
        if len(_dedupe_by_key(accum, "note_id")) >= 50:
            break
        try:
            for pg in range(5):
                d = apis.simple_note.search_notes(access_token=tok, query=q, page_index=pg, page_limit=20)
                if not d:
                    break
                accum.extend(d if isinstance(d, list) else [d])
                if len(_dedupe_by_key(accum, "note_id")) >= 50:
                    break
        except Exception:
            continue
    return _dedupe_by_key(accum, "note_id")[:50]

# Second-level entities: these were hard-coded to [] ("requires task_id, skip"),
# but the ids of their parents are already fetched a few lines below, so they
# cost a couple of extra calls rather than a new traversal. Leaving them empty
# is not neutral: the selector is told these tables exist (APP_SCHEMA_MAP lists
# SubTask/TaskComment/Section/ExpenseComment), so it asks for them, the generator
# sees an empty table, and writes a request whose premise cannot hold. On the
# 2026-09-30 probes todoist.TaskComment was requested 21 times and came back
# empty 21 times, todoist.Section 6/6, splitwise.ExpenseComment 7/7.
# Measured cost on task 82e2fac_1: 7 sections, 21 sub-tasks, 12 comments,
# 7 expense comments, all in well under a second once the parent ids are known.
def _child_rows(app, tok, ids, api_name, id_kw, limit_ids=12, cap=50):
    # ids is the parent-id list; each call returns that parent's children.
    fn = getattr(getattr(apis, app), api_name)
    rows = []
    for pid in ids[:limit_ids]:
        if pid is None:
            continue
        try:
            r = fn(access_token=tok, **{{id_kw: pid}})
        except Exception:
            continue
        for x in (r if isinstance(r, list) else ([r] if isinstance(r, dict) else [])):
            if isinstance(x, dict):
                rows.append(x)
        if len(rows) >= cap:
            break
    return rows[:cap]


def _todoist_sections(tok):
    rows = []
    for pid in _todoist_projects(tok)[:12]:
        try:
            r = apis.todoist.show_sections(access_token=tok, project_id=pid)
        except Exception:
            continue
        for x in (r if isinstance(r, list) else []):
            if isinstance(x, dict):
                x = dict(x)
                x.setdefault("project_id", pid)
                rows.append(x)
        if len(rows) >= 50:
            break
    return rows[:50]


def _todoist_task_ids(tok):
    ids = []
    for pid in _todoist_projects(tok)[:25]:
        try:
            r = apis.todoist.show_tasks(access_token=tok, project_id=pid)
        except Exception:
            continue
        if not isinstance(r, dict):
            continue
        for t in (r.get("no_section_tasks") or []):
            if isinstance(t, dict) and t.get("task_id") is not None:
                ids.append(t["task_id"])
        for sec in (r.get("sections") or []):
            if isinstance(sec, dict):
                for t in (sec.get("tasks") or []):
                    if isinstance(t, dict) and t.get("task_id") is not None:
                        ids.append(t["task_id"])
        if len(ids) >= 12:
            break
    return ids[:12]


def _todoist_sub_tasks(tok):
    return _child_rows("todoist", tok, _todoist_task_ids(tok), "show_sub_tasks", "task_id")


def _todoist_task_comments(tok):
    return _child_rows("todoist", tok, _todoist_task_ids(tok), "show_task_comments", "task_id")


def _splitwise_expense_comments(tok):
    eids = []
    for pg in range(3):
        try:
            r = apis.splitwise.show_no_group_expenses(access_token=tok, page_index=pg, page_limit=20)
        except Exception:
            break
        if not r:
            break
        for e in (r if isinstance(r, list) else []):
            if isinstance(e, dict) and e.get("expense_id") is not None:
                eids.append(e["expense_id"])
        if len(eids) >= 12:
            break
    return _child_rows("splitwise", tok, eids, "show_expense_comments", "expense_id")


# ---------- table → fetch logic (verified against AppWorld API docs) ----------
_TABLE_FETCHERS = {{
    # amazon
    ("amazon",     "Order"):             lambda t: _paginate(apis.amazon.show_orders,                access_token=t),
    ("amazon",     "Product"):           lambda t: _amazon_products_sample(t),
    ("amazon",     "CartEntry"):         lambda t: _wrap(apis.amazon.show_cart(access_token=t)),
    ("amazon",     "Address"):           lambda t: _wrap(apis.amazon.show_addresses(access_token=t)),
    ("amazon",     "PaymentCard"):       lambda t: _wrap(apis.amazon.show_payment_cards(access_token=t)),
    ("amazon",     "PrimeSubscription"): lambda t: _paginate(apis.amazon.show_prime_subscriptions,   access_token=t),
    ("amazon",     "WishListEntry"):     lambda t: _wrap(apis.amazon.show_wish_list(access_token=t)),
    ("amazon",     "OrderItem"):         lambda t: _paginate(apis.amazon.show_orders,                access_token=t),
    # venmo
    ("venmo",      "Transaction"):       lambda t: _paginate(apis.venmo.show_transactions,           access_token=t),
    ("venmo",      "PaymentRequest"):    lambda t: _paginate(apis.venmo.show_received_payment_requests, access_token=t),
    ("venmo",      "User"):              lambda t: _venmo_own_profile(t, _email),
    ("venmo",      "Friendship"):        lambda t: _paginate(apis.venmo.search_friends,              access_token=t),
    ("venmo",      "Notification"):      lambda t: _paginate(apis.venmo.show_notifications,          access_token=t),
    ("venmo",      "PaymentCard"):       lambda t: _wrap(apis.venmo.show_payment_cards(access_token=t)),
    # gmail  (threads are the top-level email objects in AppWorld's gmail model)
    ("gmail",      "Email"):             lambda t: _paginate(apis.gmail.show_inbox_threads,          access_token=t),
    ("gmail",      "UserEmailThread"):   lambda t: _paginate(apis.gmail.show_inbox_threads,          access_token=t),
    ("gmail",      "Draft"):             lambda t: _paginate(apis.gmail.show_drafts,                 access_token=t),
    ("gmail",      "Attachment"):        lambda t: [],   # no list API (only download/upload by id)
    # phone
    ("phone",      "Contact"):           lambda t: _phone_contacts_sample(t),
    ("phone",      "Alarm"):             lambda t: _paginate(apis.phone.show_alarms,                 access_token=t),
    ("phone",      "GlobalTextMessage"): lambda t: _paginate(apis.phone.search_text_messages,        access_token=t),
    ("phone",      "UserTextMessage"):   lambda t: _paginate(apis.phone.search_text_messages,        access_token=t),
    ("phone",      "GlobalVoiceMessage"):lambda t: _paginate(apis.phone.search_voice_messages,       access_token=t),
    ("phone",      "UserVoiceMessage"):  lambda t: _paginate(apis.phone.search_voice_messages,       access_token=t),
    # todoist  (show_tasks has no page_index — returns nested structure)
    ("todoist",    "Task"):              lambda t: _todoist_all_tasks(t),
    ("todoist",    "Project"):           lambda t: _paginate(apis.todoist.show_projects,             access_token=t),
    ("todoist",    "Label"):             lambda t: _paginate(apis.todoist.search_labels,             access_token=t),
    ("todoist",    "Section"):           lambda t: _todoist_sections(t),
    ("todoist",    "SubTask"):           lambda t: _todoist_sub_tasks(t),
    ("todoist",    "TaskComment"):       lambda t: _todoist_task_comments(t),
    ("todoist",    "ProjectCollaboratorLink"): lambda t: [],   # no list API (only remove_collaborator)
    ("todoist",    "TaskLabelLink"):     lambda t: [],   # no list API (labels are on the task row)
    # splitwise
    ("splitwise",  "Group"):             lambda t: _paginate(apis.splitwise.show_groups,             access_token=t),
    ("splitwise",  "Expense"):           lambda t: _paginate(apis.splitwise.show_no_group_expenses,  access_token=t),
    ("splitwise",  "Payment"):           lambda t: _paginate(apis.splitwise.show_no_group_payments,  access_token=t),
    ("splitwise",  "ExpenseShare"):      lambda t: _paginate(apis.splitwise.show_no_group_expenses,  access_token=t),
    ("splitwise",  "GroupMember"):       lambda t: _paginate(apis.splitwise.show_groups,             access_token=t),
    ("splitwise",  "ExpenseComment"):    lambda t: _splitwise_expense_comments(t),
    # spotify  (library APIs need token; search_* used as backfill with broad queries)
    ("spotify",    "Song"):              lambda t: _spotify_songs_sample(t),
    ("spotify",    "Playlist"):          lambda t: _paginate(apis.spotify.show_playlist_library,     access_token=t),
    ("spotify",    "Artist"):            lambda t: _paginate(apis.spotify.show_following_artists,    access_token=t),
    ("spotify",    "Album"):             lambda t: _spotify_albums_sample(t),
    ("spotify",    "SongLike"):          lambda t: _paginate(apis.spotify.show_liked_songs,          access_token=t),
    ("spotify",    "PlaylistLike"):      lambda t: _paginate(apis.spotify.show_liked_playlists,      access_token=t),
    ("spotify",    "MusicPlayer"):       lambda t: _wrap(apis.spotify.show_current_song(access_token=t)),
    ("spotify",    "PlaylistSong"):      lambda t: _paginate(apis.spotify.show_playlist_library,     access_token=t),
    # file_system  (show_directory lists contents; recursive=True captures all files)
    ("file_system","File"):              lambda t: _wrap(apis.file_system.show_directory(access_token=t, directory_path="/", recursive=True)),
    ("file_system","Directory"):         lambda t: _wrap(apis.file_system.show_directory(access_token=t, directory_path="/")),
    # simple_note
    ("simple_note","Note"):              lambda t: _simple_note_notes_sample(t),
    # supervisor  (no access_token required)
    ("supervisor", "AccountPassword"):   lambda t: _wrap(apis.supervisor.show_account_passwords()),
    ("supervisor", "Supervisor"):        lambda t: _wrap(apis.supervisor.show_profile()),
    ("supervisor", "Address"):           lambda t: _wrap(apis.supervisor.show_addresses()),
    ("supervisor", "PaymentCard"):       lambda t: _wrap(apis.supervisor.show_payment_cards()),
}}

# ---------- main fetch loop ----------
_result = {{}}
try:
    _passwords = apis.supervisor.show_account_passwords()
    _pw = {{p["account_name"]: p["password"] for p in (_passwords or [])}}
    _profile = apis.supervisor.show_profile()
    _email = (_profile or {{}}).get("email", "")
except Exception:
    _pw = {{}}
    _email = ""

_token_cache = {{}}
for _app, _tables in _app_tables.items():
    _result[_app] = {{}}
    for _tbl in _tables:
        _key = (_app, _tbl)
        if _key not in _TABLE_FETCHERS:
            continue
        # get or cache the app token
        if _app not in _token_cache:
            _token_cache[_app] = _try_login(_app, _profile, _pw) if _app not in ("supervisor",) else ""
        _tok = _token_cache[_app]
        try:
            _rows = _TABLE_FETCHERS[_key](_tok)
            _result[_app][_tbl] = _rows
        except Exception:
            _result[_app][_tbl] = []

print("<FETCH_RESULT>" + _json.dumps(_result, ensure_ascii=False, default=str) + "</FETCH_RESULT>")
"""

        try:
            raw_output = self.world.execute(code)
        except Exception:
            return {}

        import json as _json
        import re as _re
        m = _re.search(r"<FETCH_RESULT>(.*?)</FETCH_RESULT>", raw_output, _re.DOTALL)
        if not m:
            return {}
        try:
            return _json.loads(m.group(1))
        except Exception:
            return {}

    def snapshot_db_diff(self) -> dict:

        import os as _os
        from appworld import path_store

        try:
            task = AppWorldTask.load(task_id=self.task_id)
        except Exception as e:
            return {"error": f"Failed to load task: {e}", "db_changes": {}}

        models_start_db_home_path = task.model_collection.from_db_home_path
        models_start = task.model_collection

        output_directory = _os.path.join(
            path_store.experiment_outputs, self.instance_id
        )
        models_end_db_home_path_in_memory = get_db_home_path(
            storage_type="memory", type="task_output", task_id=self.task_id
        )
        models_end_db_home_path_on_disk = _os.path.join(
            output_directory, "tasks", self.task_id, "dbs"
        )

        try:
            models_end = ModelCollection.load(
                to_db_home_path=models_end_db_home_path_in_memory,
                from_db_home_path=models_end_db_home_path_on_disk,
                load_apps=task.allowed_apps,
            )
        except Exception as e:
            return {"error": f"Failed to load end state: {e}", "db_changes": {}}

        models = ModelCollectionPair(
            start_db_home_path=models_start_db_home_path,
            start_model_collection=models_start,
            end_db_home_path=models_end_db_home_path_in_memory,
            end_model_collection=models_end,
        )

        skip_fields = {
            "id", "record_hash", "created_at", "updated_at",
            "model_hash_id", "password",
            "content", "file_content", "receipt_file_content",
        }

        try:
            db_changes, verified_state = snapshot_changes(models, skip_fields)
            evidence = request_evidence(self.world.requester.requests)
        except Exception as exc:
            return {"error": f"Failed to snapshot task changes: {exc}", "db_changes": {}}

        answer = None
        try:
            active_tasks = models.end.supervisor.Task.all()
            if active_tasks:
                raw_ans = active_tasks[0].answer
                try:
                    answer = json.loads(raw_ans) if raw_ans else None
                except (json.JSONDecodeError, TypeError):
                    answer = raw_ans
        except Exception as e:
            _logger.warning(f"[snapshot_db_diff] answer extraction failed: {e}")

        task_completed = False
        try:
            active_tasks = models.end.supervisor.Task.all()
            if active_tasks:
                task_completed = active_tasks[0].status == "success"
        except Exception as e:
            _logger.warning(f"[snapshot_db_diff] task_completed extraction failed: {e}")

        return {
            "db_changes": db_changes,
            "verified_state": verified_state,
            **evidence,
            "answer": answer,
            "task_completed": task_completed,
            "task_id": self.task_id,
            "instance_id": self.instance_id,
        }

    def compute_db_diff(self) -> dict:

        return self.snapshot_db_diff()

    def close(self):
        if self.world:
            self.world.close()
            from env_service.storage_archive import archive_closed_world
            archive_closed_world(self.instance_id)

    def transition(
        self,
        action_msg: ActionMessage,
    ) -> StateMessage:

        new_tool_calls: List[ToolCall] = []

        if len(action_msg.tool_calls) == 0:
            code, _ = self.extract_code_and_fix_content(action_msg.content)
            if len(code) > 0:
                tool_call_raw_result = self.appworld_excute(action=code)
                new_tool_call = ToolCall(
                    id="",
                    index=0,
                    name="appworld",
                    arguments=code,
                    type="tool",
                    result=tool_call_raw_result,
                )
                new_tool_calls.append(new_tool_call)

        for tool_call in action_msg.tool_calls:
            new_tool_call = deepcopy(tool_call)
            tool_name = deepcopy(tool_call.name)

            if tool_name != "appworld":
                new_tool_call.result = f"""
                tools not found in the existing tool list,
                please check the tool name of {tool_name}
                """

            else:
                args = json.loads(tool_call.arguments)["code"]

                try:
                    tool_call_raw_result = self.appworld_excute(action=args)

                    new_tool_call.result = tool_call_raw_result

                except Exception as e:
                    current_observation = (
                        f"tool call error of {tool_name}, "
                        f"whose description is "
                        f"{self.get_tool_info(tool_name=tool_name)}. "
                        f"Error is " + str(e)
                    )
                    new_tool_call.result = current_observation

            new_tool_calls.append(new_tool_call)

        if new_tool_calls:
            merged_result = "\n".join(
                str(tc.result) if tc.result is not None else ""
                for tc in new_tool_calls
            )
        else:
            merged_result = ""
        return StateMessage(content=merged_result)

    def extract_code_and_fix_content(
        self,
        text: str,
        ignore_multiple_calls=True,
    ) -> tuple[str, str]:
        original_text = text
        output_code = ""
        match_end = 0
        for re_match in re.finditer(
            full_code_regex,
            original_text,
            flags=re.DOTALL,
        ):
            code = re_match.group(1).strip()
            if ignore_multiple_calls:
                text = original_text[: re_match.end()]
                return code, text
            output_code += code + "\n"
            match_end = re_match.end()
        partial_match = re.match(
            partial_code_regex,
            original_text[match_end:],
            flags=re.DOTALL,
        )
        if partial_match:
            output_code += partial_match.group(1).strip()
            if not text.endswith("\n"):
                text = text + "\n"
            text = text + "```"
        if len(output_code) == 0:
            return "", text
        else:
            return output_code, text

    def text_to_messages(self, input_str: str) -> list[dict]:
        messages_json = []
        last_start = 0
        for m in re.finditer(
            "(USER|ASSISTANT|SYSTEM):\n",
            input_str,
            flags=re.IGNORECASE,
        ):
            last_end = m.span()[0]
            if len(messages_json) == 0:
                if last_end != 0:
                    raise ValueError(
                        f"Start of the prompt has no assigned "
                        f"role: {input_str[:last_end]}",
                    )
            else:
                messages_json[-1]["content"] = input_str[last_start:last_end]
            role = m.group(1).lower()
            messages_json.append({"role": role, "content": None})
            last_start = m.span()[1]
        messages_json[-1]["content"] = input_str[last_start:]
        return messages_json

    def appworld_excute(self, action: str):
        observation = None

        if isinstance(action, str):
            output = self.world.execute(action)
            observation = "Output:\n```\n" + output + "```\n\n"
        else:
            raise ValueError(
                "must be a string and contains 'python'",
            )

        return observation

    @staticmethod
    def get_query_list(split: str = "train"):
        return load_task_ids(split)
