"""
anytool_agent/module/task_manager/strategies/bfcl/prompts.py
BFCL prompt templates.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
import os
import random
import re
from typing import List, Dict, Any, Optional, Set, FrozenSet

from loguru import logger


def _involved_set(entry: Dict[str, Any]) -> FrozenSet[str]:
    raw = entry.get("involved_classes") or []
    return frozenset(str(x) for x in raw)


def build_official_bfcl_few_shot_block(
    jsonl_path: str,
    class_names: List[str],
    k: int,
    rng,
    *,
    max_scan_lines: int = 120_000,
    max_json_chars: int = 6000,
) -> str:













    if k <= 0 or not jsonl_path or not os.path.isfile(jsonl_path):
        return ""

    scan_cap = int(os.environ.get("BFCL_FEWSHOT_MAX_SCAN_LINES", str(max_scan_lines)))
    min_cross = max(0, int(os.environ.get("BFCL_FEWSHOT_MIN_CROSS", "1") or 0))
    target: Set[str] = {str(c) for c in class_names}
    target_f = frozenset(target)

    on_exact: List[Dict[str, Any]] = []
    on_loose: List[Dict[str, Any]] = []
    off_diverse: List[Dict[str, Any]] = []
    n_scanned = 0

    try:
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if idx >= scan_cap:
                    break
                n_scanned = idx + 1
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                inv = _involved_set(entry)
                if not inv:
                    continue
                inv_s = set(inv)
                if inv == target_f:
                    on_exact.append(entry)
                elif len(class_names) == 1 and target.issubset(inv_s) and len(inv_s) <= 2:
                    on_loose.append(entry)
                elif inv != target_f and 1 <= len(inv) <= 2:
                    off_diverse.append(entry)
    except OSError as e:
        logger.warning(f"[BFCL few-shot] cannot read {jsonl_path}: {e}")
        return ""

    on_pool = on_exact if on_exact else on_loose
    if not on_pool and not off_diverse:
        logger.warning(
            f"[BFCL few-shot] no usable rows for classes {sorted(target)} in {jsonl_path} "
            f"(scanned {n_scanned} lines)"
        )
        return ""

    picks: List[Dict[str, Any]] = []

    def _dedupe(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        seen: Set[str] = set()
        out: List[Dict[str, Any]] = []
        for e in entries:
            eid = str(e.get("id", ""))
            key = eid if eid else json.dumps(e.get("question", ""), sort_keys=True)[:200]
            if key in seen:
                continue
            seen.add(key)
            out.append(e)
        return out

    on_pool = _dedupe(on_pool)
    off_diverse = _dedupe(off_diverse)

    if k == 1:
        pool1 = off_diverse if off_diverse else on_pool
        picks = [rng.choice(pool1)]
    else:
        n_cross = 0
        if off_diverse:
            cross_quota = max(min_cross, (2 * k + 2) // 3)
            if on_pool:
                n_cross = min(len(off_diverse), cross_quota, k - 1)
            else:
                n_cross = min(len(off_diverse), k)
        n_on = k - n_cross
        if on_pool and n_on < 1:
            n_on = 1
            n_cross = min(k - 1, len(off_diverse)) if off_diverse else 0
        if not on_pool:
            n_cross = min(k, len(off_diverse))
            n_on = 0

        if n_cross > 0 and off_diverse:
            picks.extend(rng.sample(off_diverse, n_cross))
        if n_on > 0 and on_pool:
            need = min(n_on, len(on_pool))
            picks.extend(rng.sample(on_pool, need))
        if len(picks) < k:
            rest = [e for e in on_pool + off_diverse if e not in picks]
            rest = _dedupe(rest)
            rng.shuffle(rest)
            for e in rest:
                if len(picks) >= k:
                    break
                picks.append(e)

        picks = picks[:k]
        rng.shuffle(picks)

    header = (
        "**Read carefully — benchmark integrity**\n"
        "- These rows are **format and discipline references only** (multi-turn shape, "
        "`initial_config` keys, `question` list layout).\n"
        "- **Do NOT** copy verbatim: any user wording, file names, paths, tweet text, "
        "numeric literals, or scenario-specific details from the references.\n"
        "- Your output must be a **novel** scenario for **only** the API class(es) "
        f"you were assigned: {sorted(target)}. "
        "If a reference uses a **different** `involved_classes` set, treat it as a "
        "**cross-domain structural example** — reuse the *idea of good structure*, "
        "not the same apps or story.\n"
        "- Paraphrase everything; invent new entities and states. "
        "Plagiarism-style overlap is unacceptable.\n\n"
    )

    blocks: List[str] = []
    for j, e in enumerate(picks, 1):
        inv_list = list(e.get("involved_classes") or [])
        tag = (
            "cross_combo_structure_only"
            if frozenset(str(x) for x in inv_list) != target_f
            else "same_combo_schema_anchor"
        )
        slim: Dict[str, Any] = {
            "_reference_role": tag,
            "involved_classes": inv_list,
            "question": e.get("question"),
            "initial_config": e.get("initial_config"),
        }
        raw = json.dumps(slim, ensure_ascii=False, indent=2)
        if len(raw) > max_json_chars:
            raw = raw[: max_json_chars - 40] + "\n... [truncated for prompt size] ...\n"
        blocks.append(f"### Reference {j} ({tag})\n```json\n{raw}\n```")

    return header + "\n\n".join(blocks)


# ─────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

SINGLE_CLASS_WEIGHTS = {
    # VehicleControlAPI 39 (32%), TradingBot 34 (28%), GorillaFileSystem 27 (22%), TravelAPI 22 (18%)
    "VehicleControlAPI": 32,
    "TradingBot": 28,
    "GorillaFileSystem": 22,
    "TravelAPI": 18,
}

SINGLE_CLASS_WEIGHTS_BROAD = {
    "VehicleControlAPI": 20,
    "TradingBot": 17,
    "GorillaFileSystem": 14,
    "TravelAPI": 11,
    "MessageAPI": 11,
    "TwitterAPI": 10,
    "TicketAPI": 9,
    "MathAPI": 8,
}

MULTI_CLASS_COMBINATIONS = [
    (["MessageAPI", "TradingBot"], 33),
    (["TwitterAPI", "VehicleControlAPI"], 31),
    (["TicketAPI", "TravelAPI"], 27),
    (["GorillaFileSystem", "TwitterAPI"], 24),
    (["MessageAPI", "TravelAPI"], 20),
    (["GorillaFileSystem", "MessageAPI"], 19),
    (["TravelAPI", "TwitterAPI"], 19),
    (["GorillaFileSystem", "MathAPI"], 18),
    (["MessageAPI", "VehicleControlAPI"], 18),
    (["TicketAPI", "TradingBot"], 18),
    (["GorillaFileSystem", "TicketAPI"], 12),
    (["MathAPI", "VehicleControlAPI"], 12),
    (["MathAPI", "TradingBot"], 9),
    (["TradingBot", "TwitterAPI"], 9),
    (["TicketAPI", "VehicleControlAPI"], 5),
    (["MathAPI", "TravelAPI"], 4),
]

TRAVEL_FOCUS_SINGLE_WEIGHTS = {
    "TravelAPI": 100,
}

TRAVEL_FOCUS_MULTI_COMBINATIONS = [
    (["TravelAPI", "TicketAPI"], 38),      # val 27/92
    (["TravelAPI", "MessageAPI"], 28),     # val 20/92
    (["TravelAPI", "TwitterAPI"], 27),     # val 19/92
    (["TravelAPI", "MathAPI"], 7),         # val 4/92
]


GFS_FOCUS_SINGLE_WEIGHTS = {
    "GorillaFileSystem": 100,
}

GFS_FOCUS_MULTI_COMBINATIONS = [
    (["GorillaFileSystem", "TwitterAPI"], 24),   # val 24
    (["GorillaFileSystem", "MessageAPI"], 19),   # val 19
    (["GorillaFileSystem", "MathAPI"], 18),      # val 18
    (["GorillaFileSystem", "TicketAPI"], 12),    # val 12
]


VEHICLE_FOCUS_SINGLE_WEIGHTS = {
    "VehicleControlAPI": 100,
}

VEHICLE_FOCUS_MULTI_COMBINATIONS = [
    (["TwitterAPI", "VehicleControlAPI"], 31),    # val 31
    (["MessageAPI", "VehicleControlAPI"], 18),    # val 18
    (["MathAPI", "VehicleControlAPI"], 12),       # val 12
    (["TicketAPI", "VehicleControlAPI"], 5),      # val 5
]


MATH_FOCUS_SINGLE_WEIGHTS = {
    "MathAPI": 100,
}

MATH_FOCUS_MULTI_COMBINATIONS = [
    (["GorillaFileSystem", "MathAPI"], 18),   # val 18
    (["MathAPI", "VehicleControlAPI"], 12),   # val 12
    (["MathAPI", "TradingBot"], 9),           # val 9
    (["MathAPI", "TravelAPI"], 4),            # val 4
]


TWITTER_FOCUS_SINGLE_WEIGHTS = {
    "TwitterAPI": 100,
}

TWITTER_FOCUS_MULTI_COMBINATIONS = [
    (["TwitterAPI", "VehicleControlAPI"], 31),   # val 31
    (["GorillaFileSystem", "TwitterAPI"], 24),   # val 24
    (["TravelAPI", "TwitterAPI"], 19),           # val 19
    (["TradingBot", "TwitterAPI"], 9),           # val 9
]


MESSAGE_FOCUS_SINGLE_WEIGHTS = {
    "MessageAPI": 100,
}

MESSAGE_FOCUS_MULTI_COMBINATIONS = [
    (["MessageAPI", "TradingBot"], 33),          # val 33
    (["MessageAPI", "TravelAPI"], 20),           # val 20
    (["GorillaFileSystem", "MessageAPI"], 19),   # val 19
    (["MessageAPI", "VehicleControlAPI"], 18),   # val 18
]


TICKET_FOCUS_SINGLE_WEIGHTS = {
    "TicketAPI": 100,
}

TICKET_FOCUS_MULTI_COMBINATIONS = [
    (["TicketAPI", "TravelAPI"], 27),            # val 27
    (["TicketAPI", "TradingBot"], 18),           # val 18
    (["GorillaFileSystem", "TicketAPI"], 12),    # val 12
    (["TicketAPI", "VehicleControlAPI"], 5),     # val 5
]


# ─────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

INITIAL_CONFIG_EXAMPLES = {
    "GorillaFileSystem": {
        "GorillaFileSystem": {
            "root": {
                "alice": {
                    "type": "directory",
                    "contents": {
                        "projects": {
                            "type": "directory",
                            "contents": {
                                "report.txt": {
                                    "type": "file",
                                    "content": "Q1 results: Revenue $120K, Expenses $85K, Net $35K."
                                },
                                "notes.txt": {
                                    "type": "file",
                                    "content": "Meeting notes: deadline is next Friday."
                                }
                            }
                        },
                        "archive": {"type": "directory", "contents": {}}
                    }
                }
            }
        }
    },
    "VehicleControlAPI": {
        "VehicleControlAPI": {
            "fuelLevel": 10.5,
            "batteryVoltage": 12.6,
            "engineState": "stopped",
            "doorStatus": {
                "driver": "locked",
                "passenger": "locked",
                "rear_left": "locked",
                "rear_right": "locked"
            },
            "acTemperature": 22.0,
            "fanSpeed": 70,
            "acMode": "auto",
            "humidityLevel": 45.0,
            "headLightStatus": "off",
            "parkingBrakeStatus": "released",
            "parkingBrakeForce": 0.0,
            "slopeAngle": 0.0,
            "distanceToNextVehicle": 30.0,
            "cruiseStatus": "inactive",
            "destination": "None",
            "frontLeftTirePressure": 32.0,
            "frontRightTirePressure": 32.0,
            "rearLeftTirePressure": 30.0,
            "rearRightTirePressure": 30.0
        }
    },
    "TradingBot": {
        "TradingBot": {
            "orders": {"12345": {"id": 12345, "order_type": "Buy", "symbol": "AAPL", "price": 150.0, "amount": 10, "status": "Open"}},
            "account_info": {"account_id": "AC001", "balance": 20000.0, "binding_card": "CREDIT_CARD_001"},
            "watch_list": ["GOOG", "MSFT"],
            "authenticated": True,    # ← REQUIRED: always set True to skip login
            "market_status": "Open",
            "order_counter": 12346,
            "stocks": {
                "AAPL": {"id": "AAPL", "price": 152.5, "percent_change": 1.5, "volume": 5000000, "MA(5)": 150.0, "MA(20)": 148.0},
                "GOOG": {"id": "GOOG", "price": 2800.0, "percent_change": -0.5, "volume": 1000000, "MA(5)": 2820.0, "MA(20)": 2750.0},
                "MSFT": {"id": "MSFT", "price": 310.0, "percent_change": 0.8, "volume": 3000000, "MA(5)": 308.0, "MA(20)": 305.0}
            },
            "transaction_history": []
        }
    },
    "MessageAPI": {
        "MessageAPI": {
            "user_count": 4,
            "user_map": {
                "Alice": "USR001",
                "Bob": "USR002",
                "Catherine": "USR003",
                "Daniel": "USR004"
            },
            "current_user": "USR001",
            "inbox": [
                {"USR002": "Hi, can we schedule a meeting?"},
                {"USR003": "The quarterly report is ready for review."}
            ]
        }
    },
    "TwitterAPI": {
        "TwitterAPI": {
            "tweet_counter": 2,
            "tweets": {
                "0": {"id": 0, "username": "alice", "content": "Hello world!", "tags": [], "mentions": []},
                "1": {"id": 1, "username": "bob", "content": "Great day!", "tags": ["#tech"], "mentions": []}
            },
            "authenticated": True,   # ← REQUIRED: always True to skip authenticate_twitter()
            "username": "alice",
            "password": "alice_pass123"
        }
    },
    "TravelAPI": {
        "TravelAPI": {
            "credit_card_list": {
                "1234-5678-9012-3456": {
                    "card_type": "Visa",
                    "expiry_date": "12/26",
                    "balance": 20000.0
                }
            },
            "booking_record": {},
            "access_token": "abc123token",
            "token_type": "Bearer",
            "token_expires_in": 3600,
            "token_scope": "read_write",
            "user_first_name": "Alice",
            "user_last_name": "Smith",
            "budget_limit": 15000.0
        }
    },
    "TicketAPI": {
        "TicketAPI": {
            "ticket_queue": [
                {
                    "id": 7423,
                    "status": "unresolved",
                    "description": "Minor snag in the ticketing system."
                }
            ]
        }
    },
    "MathAPI": {
        "MathAPI": {}
    }
}


# ─────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

BFCL_SCENARIO_TYPES = {
    "A": {
        "name": "Sequential Workflow",
        "injection": (
            "Design a **sequential workflow** where each turn's action depends on "
            "the result of the previous turn. "
            "Example shape: check status → take action based on result → verify outcome."
        ),
        "weight": 30,
    },
    "B": {
        "name": "Parallel Operations",
        "injection": (
            "Design a task where at least one turn requires **multiple independent API calls**. "
            "Example shape: gather info from multiple sources → combine results → act on them."
        ),
        "weight": 25,
    },
    "C": {
        "name": "State Modification Chain",
        "injection": (
            "Design a task focused on **changing system state step by step**. "
            "Example shape: configure settings → perform operation → check/modify results."
        ),
        "weight": 20,
    },
    "D": {
        "name": "Query & Report",
        "injection": (
            "Design a **read-heavy** task where the user wants information or status reports. "
            "Example shape: look up data → aggregate/filter → report findings."
        ),
        "weight": 15,
    },
    "E": {
        "name": "Error Recovery / Conditional",
        "injection": (
            "Design a task where a **precondition might not be met**, requiring a setup step first. "
            "Example shape: attempt action → discover prerequisite → fulfill it → retry."
        ),
        "weight": 10,
    },
}


BFCL_SCENARIO_TYPES_NARRATIVE = {
    "A": {
        "name": "Goal-Oriented Workflow (implicit dependencies)",
        "injection": (
            "Design a multi-step task where the user states only **what they want to achieve**, "
            "turn by turn, WITHOUT spelling out the operational steps or their order. "
            "The agent must infer any required setup, ordering, and preconditions from the system's "
            "own rules. Do NOT write phrases like 'first do X, then Y' in the questions."
        ),
        "weight": 25,
    },
    "B": {
        "name": "Multi-Goal Request",
        "injection": (
            "Design a task where the user asks for **multiple outcomes** in a turn, stated as goals "
            "(not as a list of API operations). The agent decides which calls and in what order."
        ),
        "weight": 20,
    },
    "C": {
        "name": "Stateful Goal Chain (implicit state)",
        "injection": (
            "Design a task that changes system state across turns. The user describes the desired "
            "end state in natural terms; the agent must figure out the intermediate operations and "
            "any required ordering. Never mention the intermediate steps in the question."
        ),
        "weight": 20,
    },
    "D": {
        "name": "Query & Report",
        "injection": (
            "Design a **read-heavy** task where the user wants information or status reports, "
            "phrased as a natural information need, not as which lookups to perform."
        ),
        "weight": 10,
    },
    "E": {
        "name": "Implicit Precondition (state-machine reasoning)",
        "injection": (
            "Design a task whose goal has **hidden preconditions enforced by the system** "
            "(e.g. an action that silently requires prior authentication, a locked/ready state, "
            "or a balance check). The user only asks for the final goal and NEVER mentions the "
            "precondition or setup. The agent must discover and satisfy it, and recover if a call "
            "fails because a prerequisite was unmet. This mirrors how real BFCL tasks are phrased."
        ),
        "weight": 25,
    },
}


BFCL_TURN_DISTRIBUTION = {
    2: 19,
    3: 24,
    4: 26,
    5: 22,
    6: 7,
    7: 2,
}


def sample_target_turns() -> int:





    override = os.environ.get("BFCL_TURN_DIST_OVERRIDE", "").strip()
    if override:
        try:
            dist = {}
            for pair in override.split(","):
                k, v = pair.strip().split(":")
                dist[int(k)] = float(v)
            if dist:
                turns = list(dist.keys())
                weights = [dist[t] for t in turns]
                return random.choices(turns, weights=weights, k=1)[0]
        except (ValueError, KeyError) as e:
            pass  # fallback to default

    turns = list(BFCL_TURN_DISTRIBUTION.keys())
    weights = [BFCL_TURN_DISTRIBUTION[t] for t in turns]
    return random.choices(turns, weights=weights, k=1)[0]


def sample_scenario_type() -> Dict[str, Any]:






    table = (
        BFCL_SCENARIO_TYPES_NARRATIVE
        if os.environ.get("BFCL_NARRATIVE_MODE", "0") == "1"
        else BFCL_SCENARIO_TYPES
    )
    types = list(table.keys())
    weights = [table[t]["weight"] for t in types]
    chosen = random.choices(types, weights=weights, k=1)[0]
    return table[chosen]


# ─────────────────────────────────────────────────────────────────
# Variant-aware generation (e2e mode)
# ─────────────────────────────────────────────────────────────────

VARIANT_TYPES = ["base", "miss_func", "miss_param", "long_context"]


def sample_variant_type() -> str:






    wl = os.environ.get("BFCL_VARIANT_WHITELIST", "").strip()
    if wl:
        pool = [v.strip() for v in wl.split(",") if v.strip() in VARIANT_TYPES]
        if pool:
            return random.choice(pool)
    return random.choice(VARIANT_TYPES)


def build_variant_prompt_section(variant_type: str) -> str:
    """Return variant-specific instructions to inject into the generator prompt."""
    if variant_type == "base":
        return ""

    if variant_type == "miss_func":
        return """
## Variant: Missing Function (miss_func)

In this scenario, one function is HIDDEN from the agent initially. At a specific
turn the system reveals it with: "I have updated some more functions you can
choose from. What about now?"

**Required structure:**
1. Pick ONE function that your scenario uses (NOT in the first or last turn).
2. Remove that function's name from the initial available set — put it in
   `"missed_function": {"<turn_idx>": [<full function definition object>]}`.
   `<turn_idx>` is the 0-based index of the turn where the function becomes available.
3. At the turn right BEFORE `<turn_idx>`: set `question` to `[]` (empty list)
   AND `expected_tool_calls` to `[]`. This is the "reveal" turn injected by the env.
4. The turn at `<turn_idx>` should have a question that USES the newly revealed function,
   and the corresponding expected_tool_calls should include calls to it.
5. Add `"excluded_function"` listing function names that are never used (distractors).

**Example pattern (5 turns total, reveal at turn 2):**
- Turn 0: normal question + GT calls
- Turn 1: `[]` question, `[]` GT (system reveals the hidden function here)
- Turn 2: question using the revealed function + GT calls
- Turn 3: normal question + GT calls
- Turn 4: normal question + GT calls

The `missed_function` field for this example: `{"1": [<func_def_object>]}`
(key = index of the empty turn).
"""

    if variant_type == "miss_param":
        return """
## Variant: Missing Parameter (miss_param)

In this scenario, the user gives a VAGUE request at one turn, missing critical
details (filename, amount, identifier, etc.). The agent CANNOT act because the
missing information is IMPOSSIBLE to infer from context. GT is empty for that turn.
The next turn the user provides the missing specifics.

**Required structure:**
1. Pick ONE non-first turn whose question would normally contain a specific value.
2. Rewrite that turn's question to be TRULY AMBIGUOUS — the missing parameter
   must be IMPOSSIBLE to guess from conversation history or context:
   - OMIT the value entirely, do NOT reference it indirectly
   - Use vague quantifiers: "several", "some", "a few", "a certain"
   - Use generic nouns: "a document", "a file", "someone", "an amount"
3. Set that turn's `expected_tool_calls` to `[]` (empty list — this is CRITICAL).
4. Add a follow-up turn where the user provides the missing specifics:
   - "The file name should be report.pdf."
   - "I meant 20 lines." / "Please mention Julia."
5. The follow-up turn carries the original GT calls for the vague turn.
6. Add `"excluded_function"` listing function names that are never used.

**CRITICAL anti-patterns (DO NOT use these — they let the agent guess):**
- "the file we just reviewed" → agent can find it in history
- "the first stock we added" → agent knows the order
- "the appropriate amount" → agent may use a default
- "the one I mentioned earlier" → agent can search context

**GOOD vague patterns (agent truly cannot guess):**
- "show the last several lines of the file" (how many? unknown)
- "draft up a document for the project" (what filename? unknown)
- "mention someone in the post" (who? unknown)
- "move one of the files to that folder" (which file? unknown)

**IMPORTANT: Your JSON output MUST have exactly one turn with `[]` in expected_tool_calls.**

Example JSON structure for miss_param (4 turns, vague at turn 1):
```json
{
  "initial_config": { ... },
  "question": [
    [{"role": "user", "content": "Check the current stock price for AAPL."}],
    [{"role": "user", "content": "Place a buy order for some shares at a reasonable price."}],
    [{"role": "user", "content": "I meant 15 shares at $150.50."}],
    [{"role": "user", "content": "Now show me my updated account balance."}]
  ],
  "involved_classes": ["TradingBot"],
  "expected_tool_calls": [
    ["get_stock_info(symbol='AAPL')"],
    [],
    ["place_order(order_type='Buy', symbol='AAPL', price=150.5, amount=15)"],
    ["get_account_info()"]
  ],
  "excluded_function": ["cancel_order"]
}
```
Note: Turn 1 has a vague question and `[]` GT. Turn 2 provides specifics and carries the GT calls.
"""

    if variant_type == "long_context":
        return """
## Variant: Long Context

Generate the task exactly as a normal (base) scenario — every turn has a real
question and real expected_tool_calls. The ONLY addition: set `"long_context": true`
in your output JSON (top level). The evaluation framework automatically pads the
function documentation to test long-context handling.
"""

    return ""


# ─────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────

BFCL_TASK_GENERATOR_PROMPT = """
You are a scenario designer for an AI agent benchmark involving simulated APIs.

Your task is to create ONE realistic multi-turn interaction scenario for the given API class(es).

---

## Available API Functions

The agent will have access to these functions:

{FUNCTION_DOCS}

---

## CRITICAL Rules (violations cause sandbox failures)

These rules are for generating the task itself. They must be satisfied by
`initial_config` and `question` before the agent ever interacts with the sandbox.

### Rule 1: Authentication — choose an executable pattern

The sandbox simulates all APIs. Each API has authentication state in initial_config.
Use one of these valid patterns, and make the user question consistent with it:

| Class | Preferred generated pattern | Also valid when question explicitly asks for login |
|---|---|---|
| TradingBot | `"authenticated": true` | Avoid login/auth unless the provided function docs require it |
| TwitterAPI | `"authenticated": true` | Avoid login/auth unless the provided function docs require it |
| TravelAPI | `"access_token": "abc123token"`, `"token_expires_in": 3600` (MUST be >0) | Avoid OAuth/login unless the provided function docs require it |
| MessageAPI | `"current_user": "USR001"` and all receiver IDs exist in `user_map` | `"current_user": null`, but the first relevant turn must say which valid `user_id` to log in as |
| TicketAPI | `"current_user": "alice"` | `"current_user": null`, but the first relevant turn must log in with a valid user before create/resolve/get user tickets |

Do not create tasks where the first API call would return an authentication error.

**IMPORTANT: Class-specific env constraints (violations cause sandbox errors)**

**TravelAPI constraints:**
- `"token_expires_in": 3600` — MUST use this exact field name (NOT `token_expires_at`). env checks `self.token_expires_in` for login status. If missing or 0 → all API calls fail.
- `"token_scope": "read_write"` — MUST include this field.
- Credit card `balance` MUST be ≥ `budget_limit` (env checks `balance >= budget_limit` before booking). Recommended: `balance=20000`, `budget_limit=15000`.
- Balance must also cover all flight costs. A typical flight costs $200-$500.

**TradingBot constraints:**
- `"balance"` MUST cover ALL place_order operations. Calculate: total_cost = sum(price × amount for each order). Set balance > total_cost + buffer. Recommended: `balance=20000`.
- ONLY use stock symbols that exist in the `"stocks"` dict in initial_config. Do NOT reference NVDA, GOOG, TSLA etc. unless they are in the stocks dict.
- `"market_status": "Open"` is required for trading.

**GorillaFileSystem constraints:**
- ALL files/directories referenced in expected_tool_calls MUST exist in the initial_config file system tree BEFORE any turn executes.
- **`cp`/`mv` only work within the current directory**. source and destination must BOTH be plain filenames or names that exist in `_current_dir.contents`. `../` is NEVER allowed in any argument (cp, mv, grep, cat, echo, etc.) — these operations look up names in the current directory's contents dict, and `"../X"` is never a key.
- **NEVER write**: `cp(source='../file.txt', destination='file.txt')` — this returns `{{"error": "No such file or directory"}}`.
- **Correct cross-directory pattern**: do the work IN the same directory as the source. Example to copy `report.txt` from parent to `backup/`:
  ```
  Turn N (currently in parent dir):
    cp(source='report.txt', destination='backup')   # destination is the subdir name — cp/mv into a dir
  ```
  Or, if you must work inside the subdir, navigate first and only act on local files:
  ```
  Turn N: cd(folder='..')        # go up, source file is now local
  Turn N: mv(source='report.txt', destination='backup')   # move into backup subdir
  Turn N+1: cd(folder='backup')  # then navigate into it
  ```
- `cd` accepts ONLY: a single subdirectory name (e.g. `cd(folder='backup')`), or `cd(folder='..')`, or `cd(folder='/')`. Paths like `cd(folder='backup/sub')` or `cd(folder='../X')` ARE REJECTED.
- Do NOT assume files created in earlier turns exist — the file tree in initial_config is the ground truth.
- **DESIGN STATEFUL, NAVIGATION-DRIVEN workflows (REQUIRED for FileSystem tasks).** The real
  benchmark's FS tasks are ~95% "cd into a subdirectory, THEN operate on files there with
  plain relative names". Build the task this way: an early turn `cd(folder='<subdir>')` to
  enter a working directory, then later turns `ls`/`cat`/`grep`/`mv`/`cp`/`touch`/`echo`/`wc`
  on files **local to that directory** (and possibly `cd('..')` then into another subdir).
  This exercises the stateful current-directory behavior the benchmark checks. AVOID flat
  tasks that operate only in the start directory without any `cd`. The ONLY hard rule kept:
  never use `../` inside a non-cd argument — always `cd` first, then act on local names.

**VehicleControlAPI constraints:**
- Engine start sequence MUST be: `lockDoors()` → `pressBrakePedal(pedalPosition=1.0)` → `startEngine(ignitionMode="START")` → then other operations.
- `pressBrakePedal`: pedalPosition MUST be between 0.0 and 1.0 (NOT 0-100).
- `fillFuelTank(fuelAmount)`: fuelAmount + current fuelLevel MUST be ≤ 50.0 (tank capacity).
- `setCruiseControl` can ONLY be called AFTER `startEngine`. Never before.
- `initial_config` doorStatus should be all "locked" to avoid lock-before-start errors.

**MessageAPI constraints:**
- `"current_user"` MUST be a valid user ID from the user_map (e.g. "USR001", "USR002"). NOT a name.
- All receiver IDs in expected_tool_calls must exist in `user_map`.
- **`user_map` format**: `{{name: user_id}}` (e.g. `{{"Alice": "USR001", "Bob": "USR002"}}`). NEVER invert to `{{user_id: name}}`.
- **`inbox` format**: list of single-key dicts: `[{{"USR002": "message text"}}, ...]`. The value is a plain **string**, NOT a list. Wrong: `{{"USR002": ["msg"]}}`. Correct: `{{"USR002": "msg"}}`.
- `user_count` must equal `len(user_map)`. New contacts added via `add_contact()` get IDs `"USR{{user_count:03d}}"`.
- `message_count` should NOT be in initial_config (the env tracks it internally).

**TicketAPI constraints:**
- `"current_user"` MUST match one of the predefined users. Use "alice" or null (then first turn must log in).

### Rule 2: GorillaFileSystem — directory structure and starting directory

The initial_config has this structure:
```json
"GorillaFileSystem": {{
  "root": {{
    "USERNAME": {{           ← This is the STARTING directory (agent is already here)
      "type": "directory",
      "contents": {{
        "subdir1": ...,      ← Agent can cd("subdir1") directly from start
        "file.txt": ...      ← Agent can cat("file.txt") directly from start
      }}
    }}
  }}
}}
```
**KEY RULE**: The agent starts inside `USERNAME` directory. To access `subdir1`, call `cd(folder="subdir1")` — NOT `cd(folder="USERNAME/subdir1")` or `cd(folder="USERNAME")`.

### Rule 3: Reference Examples from Official Dataset

These are REAL working examples to guide your format:

**GorillaFileSystem Example** (initial CWD = workspace):
```json
"initial_config": {{
  "GorillaFileSystem": {{
    "root": {{
      "workspace": {{
        "type": "directory",
        "contents": {{
          "document": {{
            "type": "directory",
            "contents": {{
              "report.pdf": {{"type": "file", "content": "Budget analysis content..."}}
            }}
          }},
          "archive": {{"type": "directory", "contents": {{}}}}
        }}
      }}
    }}
  }}
}}
```
Correct calls from start: `cd(folder="document")`, then `cat(file_name="report.pdf")`

**TradingBot Example** (pre-authenticated):
```json
"initial_config": {{
  "TradingBot": {{
    "authenticated": true,
    "market_status": "Open",
    "order_counter": 12346,
    "account_info": {{"account_id": "AC001", "balance": 20000.0, "binding_card": null}},
    "watch_list": [],
    "orders": {{}},
    "stocks": {{
      "AAPL": {{"id": "AAPL", "price": 185.5, "percent_change": 2.3, "volume": 8000000, "MA(5)": 182.0, "MA(20)": 178.0}},
      "MSFT": {{"id": "MSFT", "price": 310.0, "percent_change": 0.8, "volume": 3000000, "MA(5)": 308.0, "MA(20)": 305.0}}
    }},
    "transaction_history": []
  }}
}}
```
Correct calls (no login needed): `get_stock_info(symbol="AAPL")`, `fund_account(amount=1000)`, `place_order(...)`
 Only use AAPL and MSFT in expected_tool_calls — they are the only stocks in this config.

**VehicleControlAPI Example** (doors locked, brake NOT pressed — agent must pressBrakePedal before startEngine):
```json
"initial_config": {{
  "VehicleControlAPI": {{
    "fuelLevel": 10.5, "batteryVoltage": 12.6, "engineState": "stopped",
    "doorStatus": {{"driver": "locked", "passenger": "locked", "rear_left": "locked", "rear_right": "locked"}},
    "acTemperature": 22.0, "fanSpeed": 70, "acMode": "auto", "humidityLevel": 45.0,
    "headLightStatus": "off", "parkingBrakeStatus": "released", "parkingBrakeForce": 0.0,
    "slopeAngle": 0.0,
    "distanceToNextVehicle": 30.0, "cruiseStatus": "inactive",
    "destination": "None",
    "frontLeftTirePressure": 32.0, "frontRightTirePressure": 32.0,
    "rearLeftTirePressure": 30.0, "rearRightTirePressure": 30.0
  }}
}}
```
 Do NOT include brakePedalStatus/brakePedalForce in initial_config (env defaults to released/0.0)
 GT must include pressBrakePedal(pedalPosition=1.0) BEFORE startEngine
 fuelLevel=10.5 means max fillFuelTank(fuelAmount=39.5) — tank capacity is 50
 pressBrakePedal pedalPosition is 0.0 to 1.0, NOT 0-100

### Rule 4: API-specific executable state constraints

These constraints come from the BFCL simulator state, not from the training model:

- For `TicketAPI`, every pre-existing ticket should include `id`, `title`, `description`, `status`, `priority`, and `created_by`. Use the simulator's status casing such as `"Open"` for open tickets, and set `ticket_counter` greater than all existing ids.
- For `MessageAPI`, every receiver mentioned by the user must already exist in `user_map`, unless the task explicitly asks to add that contact before sending.
- For `GorillaFileSystem`, if the user asks to read, append, copy, move, diff, grep, sort, or tail a file, that file and its parent directory must already exist unless an earlier turn creates them.
- For `TradingBot`, every symbol mentioned by the user must exist in `stocks`, and any cancel/modify operation must target an existing open order or an order returned by an earlier call.
- `place_order` `order_type` must be **capitalized**: `"Buy"` or `"Sell"`. Never use lowercase `"buy"` or `"sell"` — the state checker does exact string comparison.
- **TradingBot `order_id` chaining**: `place_order()` returns `{{"order_id": <int>, ...}}`. To cancel it, use `cancel_order(order_id=$PREV_RESULT)` immediately after `place_order` in `expected_tool_calls`. **Never use `get_order_history()`, `get_watchlist()`, or `get_account_info()` results as an `order_id`** — these return complex objects, not IDs. If you need to cancel an order placed in an earlier turn, `$PREV_RESULT` will correctly find the `order_id` from the most recent `place_order` result.

**VehicleControlAPI** — critical constraints:
- `startEngine` requires **exactly** `ignitionMode="START"` (uppercase). Preconditions: all four doors must be `"locked"`, `brakePedalStatus` must be `"pressed"`, `brakePedalForce` must be `1000.0`, and `fuelLevel` must be > 0.
- `estimate_distance` only works with **zipcodes** (not city names), and only the following zipcode pairs exist in the database (bidirectional): (94016, 83214), (94016, 74532), (94016, 62947), (94016, 08540), (83214, 74532), (56108, 62947), (71354, 83462), (47329, 52013), (69238, 51479), (62947, 47329), (94016, 94704), (94704, 08540). City→zip mapping: San Francisco=94016, Rivermist=83214, Stonebrook=74532, Maplecrest=56108, Silverpine=62947, Shadowridge=71354, Sunset Valley=83462, Oakendale=47329, Willowbend=52013, Crescent Hollow=69238, Autumnville=51479. **Only use these cities/zipcodes in scenarios involving distance or navigation.** If you need a navigation task, call `get_zipcode_based_on_city(city=...)` first, then use the returned zipcode in `estimate_distance`.
- `displayCarStatus(option=...)`: valid options are ONLY `'fuel'`, `'battery'`, `'doors'`, `'climate'`, `'headlights'`, `'parkingBrake'`, `'brakePedal'`, `'engine'`. Do NOT use `'all'`, `'navigation'`, `'tires'`, or `'speed'`.
- All numeric fields in initial_config (`fuelLevel`, `batteryVoltage`, `acTemperature`, `brakePedalForce`, `slopeAngle`, tire pressures, etc.) **must be numbers, not strings** (e.g., `45.0` not `"45.0"`).

**TravelAPI** — critical constraints:
- `travel_class` must be **lowercase**: `"economy"`, `"business"`, or `"first"`. Never use `"Economy"`, `"Business"`, or `"First"`.
- Flight routes are **directional and limited**. Use ONLY these verified routes: (SFO,LAX), (SFO,JFK), (LAX,SFO), (LAX,JFK), (JFK,SFO), (JFK,LAX), (JFK,BOS), (JFK,ORD), (LHR,CDG), (CDG,LHR). Do NOT invent new routes. Valid airport codes: RMS, SBK, MPC, SVP, SHD, CDG, LHR, SSV, OKD, WLB, PEK, HND, HKG, CIA, CRH, ATV, PHV, GFD, SFO, LAX, JFK, ORD, BOS.
- When a task requires `purchase_insurance(booking_id=...)` or `cancel_booking(booking_id=...)`, the scenario **must first call `book_flight(...)` in an earlier turn** and chain the returned `booking_id`. Never hardcode a booking_id — it is dynamically generated.
- **Never use `get_booking_history()` to obtain a `booking_id` for `cancel_booking`/`purchase_insurance`** — `get_booking_history` returns a dict of all bookings, not a single ID. Always use `book_flight()` to create a new booking and chain its returned `booking_id` via `$PREV_RESULT`.
- `get_nearest_airport_by_city(location='...')` returns an airport code that must then be used in `book_flight`. In `expected_tool_calls`, use `$PREV_RESULT` as placeholder for the dynamically returned value. But do NOT use `$PREV_RESULT` for `zipcode`, `booking_id`, or other values if they can be predetermined from `initial_config`.
- Credit cards in `credit_card_list` must have numeric `balance` (e.g., `5000.0` not `"5000"`) and valid `card_number` (16 digits).
- **CRITICAL — User credentials in questions**: When GT calls require `access_token` or `card_id` (e.g., `book_flight`, `set_budget_limit`, `cancel_booking`, `purchase_insurance`, `register_credit_card`, `get_credit_card_balance`), the **USER QUESTION MUST explicitly state the exact `access_token` value and `card_id` value**. These are user-side credentials the user naturally knows and shares — they are NOT hidden state. Without them in the question, the agent cannot reproduce the correct call and the task will fail at evaluation.
  Natural phrasings to use in the question:
  * "My access token is 'abc123token'."  /  "using my access code abc123token"
  * "charge it to my credit card with id '4111-2222-3333-4444'"  /  "use my Visa card 'card_3456'"
  Place the `access_token` mention in the **SAME turn** as the first GT call requiring it, or in the **immediately previous turn**. Similarly for `card_id` when `book_flight` / `purchase_insurance` is in GT.

### Rule 5: Dynamic IDs — reference real API return values

Some API calls return IDs or values that must be used in subsequent calls:
- `book_flight()` → returns `booking_id` → needed by `purchase_insurance(booking_id=...)`, `cancel_booking(booking_id=...)`
- `place_order()` → returns `order_id` → needed by `cancel_order(order_id=...)`
- `create_ticket()` → returns `ticket_id` → needed by `resolve_ticket(ticket_id=...)`
- `get_zipcode_based_on_city(city='...')` → returns zip code → required by `estimate_distance(cityA=zipcode1, cityB=zipcode2)`

**IMPORTANT for `estimate_distance`**: It ONLY accepts zip codes (e.g., `'94016'`, `'83214'`), NOT city names.
The correct pattern:
```
Turn 1: get_zipcode_based_on_city(city='San Francisco') → zip1
         get_zipcode_based_on_city(city='Los Angeles') → zip2
Turn 2: estimate_distance(cityA=zip1, cityB=zip2)
```

**IMPORTANT for `displayCarStatus`**: Valid options are ONLY: `'fuel'`, `'battery'`, `'doors'`, `'climate'`, `'headlights'`, `'parkingBrake'`, `'brakePedal'`, `'engine'`.
Do NOT use `'all'` or `'navigation'`.

### Rule 6: Action-Heavy Scenarios — at least 60% write operations

Your scenario should be **goal-driven** with a realistic mix of read and write
operations. About **two-thirds (≈65%) write/action** operations (e.g., `book_flight`,
`place_order`, `send_message`, `post_tweet`, `startEngine`, `lockDoors`, `mv`, `cp`,
`echo`, `touch`, `mkdir`, `create_ticket`, `cancel_order`, `fund_account`,
`add_to_watchlist`, `set_navigation`, `fillFuelTank`, `pressBrakePedal`,
`set_budget_limit`) and about **one-third (≈33%) read/query** operations — this
matches the real BFCL benchmark distribution.

Read/query operations (`get_stock_info`, `get_flight_cost`, `get_order_details`,
`retrieve_invoice`, `get_watchlist`, `get_account_info`, `get_booking_history`,
`displayCarStatus`, `check_tire_pressure`, `ls`, `cat`, `grep`, `cd`,
`get_zipcode_based_on_city`) are **first-class, required steps**: the agent must
genuinely look things up BEFORE acting on them (check the price before funding,
fetch the fare before booking, list the directory before operating, retrieve the
invoice before contacting support). Do NOT skip the lookup and hard-code the value
— the "read-then-use" pattern is exactly what the benchmark tests. They are
necessary, not filler.

BAD example (too many reads):
```
Turn 0: get_stock_info(symbol='AAPL')
Turn 1: get_stock_info(symbol='GOOG')
Turn 2: get_watchlist()
Turn 3: get_account_info()
```

GOOD example (action-oriented with supporting reads):
```
Turn 0: get_stock_info(symbol='AAPL')
Turn 1: fund_account(amount=1000.0)
Turn 2: place_order(order_type='Buy', symbol='AAPL', price=185.5, amount=10)
Turn 3: get_order_details(order_id=$PREV_RESULT)
```

### Rule 7: Expected tool calls — provide ground-truth function calls

You MUST provide the expected sequence of function calls for each turn. These calls must:
- Use **exact function names** and **exact parameter names** from the API schema above
- Be executable against the `initial_config` you designed (no missing state, no wrong IDs)
- For dynamic IDs (e.g., `booking_id` from `book_flight()`), use the placeholder `$PREV_RESULT` — but only when the actual return value is unknown at generation time. For values already in `initial_config` or question, use the real value.
- Match the number of turns in `question` (one list per turn)
- **CHAIN DEPENDENT CALLS WITHIN A TURN.** When a single user intent requires several
  calls that have a strict order or a data dependency — a precondition step then the
  action (e.g. `cd` into a directory THEN operate on a local file; `lockDoors`→`pressBrakePedal`→`startEngine`),
  or a lookup then a use (e.g. `get_stock_info` THEN `place_order` at that price;
  `get_zipcode_based_on_city`×2 THEN `estimate_distance`; `get_flight_cost` THEN `book_flight`) —
  put the WHOLE ordered chain in that turn's call list, NOT split across turns. The real
  benchmark frequently issues 2–4 ordered calls per turn. Aim for **roughly half of the
  turns to contain a multi-call dependency chain (2–4 calls)**; the rest may be single
  calls. Only split into separate turns when the user genuinely speaks again (a new
  sub-goal or a value they reveal later).

Example (note how dependent calls are CHAINED inside one turn):
```
"expected_tool_calls": [
    ["get_stock_info(symbol='AAPL')", "place_order(order_type='Buy', symbol='AAPL', price=$PREV_RESULT.price, amount=10)"],
    ["get_order_details(order_id=$PREV_RESULT)"],
    ["add_to_watchlist(stock='GOOG')"]
]
```
Here turn 0 looks up the price AND places the order at that price in the same turn
(a read→use dependency chain), instead of wastefully splitting them across two turns.

---


1. **initial_config**: The starting state (follow the rules above!)
2. **question**: {TURN_INSTRUCTION}

**For question turns:**
- Each turn should be a natural, realistic user request
- Questions naturally require different functions (don't repeat same operations)
- Don't mention function names in questions (user doesn't know the API)
- Questions build on previous turns (stateful interaction)
- Write naturally, as a real person would ask
- **Most turns should ask the agent to DO something** (book, send, create, move, configure), not just query or check status. A good scenario has the user accomplish a concrete goal across multiple steps.

**Style constraints:**
- {TURN_STYLE_CONSTRAINT}
- Each question: **25-70 words (aim for ~30+, the real benchmark averages ~25-30 words /
  ~155 chars per turn)**, imperative or question form. Write RICH, information-dense
  requests like the real BFCL benchmark: include context, the reason/motivation, AND any
  concrete constraints (amounts, names, dates, conditions) in the same sentence. A bare
  one-liner like "Buy 10 shares of AAPL" is too thin — phrase it as a real person would,
  e.g. "I've been tracking Apple for a while and now that I've reviewed the price I'd like
  to go ahead and pick up 10 shares at the current market rate."
- Use real-world triggers: "I'm about to leave", "My colleague asked me to", "I just realized...", etc.

{EXAMPLE_CONFIG}

---

## Output Format (JSON only, no other text)

```json
{{
  "initial_config": {{
    "{CLASS_NAME}": {{
      ...follow the rules and reference examples above...
    }}
  }},
  "question": [
    [{{"role": "user", "content": "First user instruction"}}],
    [{{"role": "user", "content": "Second user instruction"}}],
    [{{"role": "user", "content": "Third user instruction"}}]
  ],
  "involved_classes": ["{CLASS_NAME}"],
  "expected_tool_calls": [
    ["func_name(param1='value1')", "func_name2(param2='value2')"],
    ["func_name3(param3='value3')"],
    ["func_name4(param4='value4')"]
  ]
}}
```

Now generate a NEW scenario (different from the examples above):

**Scenario type guidance**: {SCENARIO_TYPE_HINT}
"""


BFCL_NARRATIVE_QUESTION_DIRECTIVE = """
---

##  NARRATIVE MODE — How questions must be phrased (overrides any conflicting style note above)

The user is a real person who knows their GOAL but does NOT know the API, its
call order, or its hidden preconditions. Write every question accordingly:

- State only the **goal / desired outcome** ("get the car ready to drive",
  "post this update", "book that flight"). NEVER spell out the operational
  steps or their order.
- **FORBIDDEN in questions**: any setup/ordering instruction such as
  "first lock the doors", "log in first", "press the brake then start",
  "check the balance before buying", "authenticate, then ...". These
  preconditions are enforced by the system and MUST be inferred by the agent,
  not stated by the user.
- Each turn = one natural goal in the user's own words. Turns advance the
  same overall objective, but each turn only expresses the user-side need.
- Values the user genuinely knows MAY appear (file names, message text,
  dollar amounts, their own access token / card id, dates). What must NOT
  appear: function names, parameter names, internal IDs, or the step sequence.
- `expected_tool_calls` must STILL contain the full, correct, ordered calls
  (including the preconditions). Only the natural-language `question` hides
  them — the GT does not.

###  VOICE — sound like a real person living their life (match the BFCL val set)
The official tasks read like a real person speaking casually, with a bit of
mood/context, NOT like a job description or a command console. Match that:
- **DO** write warm, slightly informal, life-flavored openings, and **VARY the
  opening words** — do NOT start most turns with "Hey". The val set rarely opens
  with "Hey" (~1% of turns); it uses a wide mix: a direct request ("Move
  'final_report.pdf' to..."), a bit of context ("It's getting late and I'm
  wrapping up...", "I just got back and realized...", "Before I head out..."),
  a polite ask ("Could you...", "I'd appreciate it if..."), or just stating the
  goal ("I need to...", "I want to..."). Rotate naturally; avoid any single
  opener (especially "Hey") dominating.
- **DO NOT** open every turn with a job-persona template like "I'm a [nonprofit
  coordinator / research scientist / portfolio manager] who is...". At most a
  small fraction may mention a role, and only if it feels natural. Most turns
  should just state the need like a normal person.
- **BANNED — telegraphic / command-console style**: never write turns like
  "System check. Pull metrics for MSFT. Execute buy order. Correction: acquire 10
  shares. Log timestamp." or "Finalize session." That robotic register does NOT
  appear in the val set. Use full, natural sentences.
- It's perfectly natural for the user to NAME their own things (file names like
  'final_report.pdf', a city, a stock) — the val users do this ~50% of the time.
  Do not contort phrasing to avoid saying a file name the user would obviously know.
"""


BFCL_PARAM_DEP_DIRECTIVE = """
---

##  NUMERIC-DEPENDENCY MODE — design a "read → compute → use" chain

This task MUST contain at least one **numeric data dependency**: an earlier turn
reads a value from the environment, and a later turn uses that value (possibly
after arithmetic) as a parameter. Do NOT hard-code a round placeholder number.

How to express it in `expected_tool_calls`:
- When a parameter's value comes from a PRIOR call's returned numeric field, use
  the placeholder `$PREV_RESULT.<field>` (e.g. `$PREV_RESULT.price`,
  `$PREV_RESULT.cost`, `$PREV_RESULT.exchange_rate`).
- When the parameter is a SIMPLE arithmetic of returned values / known counts, use
  `$COMPUTE(<expr>)` where the expression may reference `$PREV_RESULT.<field>`.
  Only + - * / and parentheses are allowed.

Required patterns (pick at least one that fits the involved classes):
- **TradingBot**: turn A `get_stock_info(symbol='NVDA')` → turn B
  `fund_account(amount=$COMPUTE($PREV_RESULT.price * 10))` (deposit enough for 10
  shares), or `place_order(..., price=$PREV_RESULT.price, amount=10)`.
- **TravelAPI**: turn A `get_flight_cost(...)` → turn B
  `book_flight(..., travel_cost=$PREV_RESULT.cost)` (book at the looked-up fare).
- **exchange / budget**: `compute_exchange_rate(...)` → use `$PREV_RESULT.rate` or
  `$COMPUTE(...)` in the next budget/cost parameter.

The natural-language `question` must phrase this WITHOUT numbers the agent can't
know yet — e.g. "fund my account with enough for 10 shares of Nvidia at the
current price", "book it at whatever the fare comes to". The agent is expected to
fetch the value first, then compute. Do NOT write the final number in the question
or hard-code it in the GT.

###  Each entity's value comes from ITS OWN lookup — never reuse one value across entities
If the task touches multiple stocks / flights / items, every one's price/cost MUST
come from its own `get_stock_info(symbol=X)` / `get_flight_cost(...)` call. Do NOT
copy NVDA's price into the MSFT order, or one flight's fare into another booking.
In the GT, each `place_order`/`book_*` must use the `$PREV_RESULT.price` from the
matching lookup (or that entity's distinct config value), not a value borrowed from
a different entity. Reusing one number for different symbols is a correctness bug.
"""


BFCL_ID_DEP_DIRECTIVE = """
---

##  LOOKUP-DEPENDENCY MODE — design a "look up → use the result" chain

This task MUST contain at least one **lookup dependency**: an earlier call returns
an ID / code / handle, and a later call consumes it as a parameter. Do NOT hard-code
a value that the agent could only know by calling the lookup first.

How to express it in `expected_tool_calls`:
- Use `$PREV_RESULT` (or `$PREV_RESULT.<field>`) for any parameter whose value comes
  from a prior call's return (a created id, a resolved code, a fetched handle).
- Chain the lookup and the consuming call so the dependency is explicit (often in the
  SAME turn — see the "chain dependent calls within a turn" rule above).

Required patterns (pick at least one that fits the involved classes):
- **GorillaFileSystem (zipcode→distance via geo, or read-then-act)**:
  `get_zipcode_based_on_city(city='San Francisco')` → `get_zipcode_based_on_city(city='Los Angeles')`
  → `estimate_distance(cityA=$PREV_RESULT, cityB=$PREV_RESULT)` (estimate_distance ONLY accepts zip codes).
- **MessageAPI**: `get_user_id(user='Bob')` → `send_message(receiver_id=$PREV_RESULT, message='...')`
  — resolve the recipient id before messaging, never hard-code "USR00X".
- **TicketAPI**: `create_ticket(...)` → `resolve_ticket(ticket_id=$PREV_RESULT, ...)` or
  `get_ticket(ticket_id=$PREV_RESULT)` — act on the id the create call returned.
- **TradingBot / TravelAPI**: `place_order(...)` → `cancel_order(order_id=$PREV_RESULT)`;
  `book_flight(...)` → `purchase_insurance(booking_id=$PREV_RESULT)` /
  `cancel_booking(booking_id=$PREV_RESULT)`.

The natural-language `question` must phrase the goal WITHOUT spelling out the id —
e.g. "message Bob that the meeting moved", "cancel the order you just placed",
"insure that booking". The agent must fetch/create first, then use the returned id.
"""


_DIVERSITY_PERSONAS = [
    "a busy parent", "a small-business owner", "a graduate student", "a freelance designer",
    "a retiree", "a startup founder", "a field engineer", "a travel blogger",
    "a nonprofit coordinator", "a day trader", "a logistics manager", "a research scientist",
]
_DIVERSITY_CITIES = [
    "Seattle", "Austin", "Denver", "Miami", "Boston", "Portland", "Chicago", "Nashville",
    "San Diego", "Minneapolis", "Atlanta", "Phoenix", "Pittsburgh", "Sacramento",
]
_SANDBOX_VALID_CITIES = [
    "San Francisco", "Rivermist", "Stonebrook", "Maplecrest", "Silverpine",
    "Shadowridge", "Sunset Valley", "Oakendale", "Willowbend", "Crescent Hollow",
    "Autumnville", "Los Angeles", "New York", "Chicago", "Boston",
]
_DIVERSITY_STOCKS = [
    "MSFT", "AMZN", "META", "NFLX", "AMD", "INTC", "ORCL", "CRM", "ADBE", "PYPL", "UBER", "SHOP",
]
_DIVERSITY_TONES = [
    "casual and chatty", "terse and businesslike", "detailed and cautious",
    "hurried, mentions a deadline", "polite and slightly uncertain", "confident and direct",
]


def build_diversity_directive(rng=random, class_names=None) -> str:




    persona = rng.choice(_DIVERSITY_PERSONAS)
    cls_set = set(class_names or [])
    if cls_set & {"TravelAPI", "VehicleControlAPI"}:
        city = rng.choice(_SANDBOX_VALID_CITIES)
    else:
        city = rng.choice(_DIVERSITY_CITIES)
    stock = rng.choice(_DIVERSITY_STOCKS)
    tone = rng.choice(_DIVERSITY_TONES)
    return f"""
---

##  DIVERSITY SEEDS — make THIS scenario distinct (do NOT reuse stock examples)

Vary entities and framing so this task does not look like other generated tasks:
- **User persona**: keep the user as an ordinary person; **{persona}** is only a
  faint background flavor, NOT an opening line. Do NOT start turns with "I'm a
  {persona} who...". Write in a **{tone}** tone, like the val set (casual,
  life-flavored, full sentences — never telegraphic/command-console).
- If a city/route is needed, prefer **{city}** (and a different second city) — do NOT
  default to "San Francisco → Rivermist".
- If a stock is needed, prefer **{stock}** (only if present in your initial_config
  stocks dict) — do NOT default to AAPL/Apple.
- Pick fresh, concrete file names / directory layouts / message text / ticket subjects
  / amounts / dates — avoid the generic ones seen in examples (report.pdf, log.txt,
  "budget analysis", round numbers like 1000/5000).
- The underlying API mechanics stay the same; only the surface entities and phrasing
  should be fresh. Correctness still matters — keep everything executable.
"""


BFCL_FIXED_CONFIG_DIRECTIVE = """
---

##  FIXED ENVIRONMENT MODE (highest priority — the environment is ALREADY DECIDED)

The `initial_config` below is **PRE-GENERATED and FIXED**. It was produced by a
sandbox initializer and deliberately contains realistic clutter: garbled/random
file names, distractor files, deep nesting, multiple stocks/orders, etc.

YOUR JOB is ONLY to design the `question` turns and the `expected_tool_calls`
that operate on THIS EXACT environment. You MUST:

- **COPY the given `initial_config` VERBATIM** into your output. Do NOT rename,
  remove, add, simplify, or "clean up" any file / directory / stock / order /
  field. The clutter is intentional and must stay.
- **Reference real entities from the given config.** Every file/stock/user/order
  your `expected_tool_calls` touches MUST exist in the fixed config (or be created
  by an earlier call in your GT). Pick the garbled names as they are.
- **Design the task so the agent must DISCOVER state at runtime.** Because the
  environment has clutter and the agent will NOT be shown the config, your
  `question` should state only the user's GOAL — never the current directory, the
  exact file layout, account balances, or which call to make. The agent is
  expected to `pwd`/`ls`/`find`/`get_*` to discover what it needs, then act. This
  is exactly what the real benchmark tests.
- Some referenced entities may sit in nested subdirectories — that is good, it
  forces the agent to navigate (`cd`) and reason about its current location.

### File names ARE real and human-readable — the user MAY name them (match val)

The config uses real, human-readable file names like `final_report.pdf`,
`annual_report.txt`, `research_notes.txt`, `ideas.txt`. In the official BFCL val
set, ~50% of file tasks have the user NAME the file directly ("Move
'final_report.pdf' to temp", "I should have a doc called 'FinalReport.txt'") —
because a real person knows what their own files are called. So:

- It is **natural and encouraged** for some questions to name a file the user
  would obviously know (their own report, notes, the file they just made).
- It is **also** natural to refer by content/type/location when the user is
  vague or exploring ("the spreadsheet in the workspace root", "that data export
  file"). Mix both, leaning toward how a real person actually talks.
- Still **FORBIDDEN**: function names, parameter names, raw internal tokens /
  access tokens / absolute hash-like paths the user would never see, and the
  step sequence/ordering (those stay implicit, enforced via GT).

Semantic directory names (`documents`, `src`, `reports`, `archive`) MAY appear
freely — the user knows their folder layout.

### Turn 0 SHOULD orient when the user is exploring (not forced every time)

When the user is exploring or unsure of the layout, the first turn's
`expected_tool_calls` SHOULD begin with an orientation read — this mirrors the
val set and creates real reasoning. But do NOT force it when the user clearly
already knows the target (e.g. "move final_report.pdf to temp" can `cd`+`mv`
directly). Use judgment so it stays natural. Typical orientation reads:
- For file tasks: `pwd()` / `find(path='.')` / `ls(a=True)` to map the layout,
  THEN `cat`/`grep` to confirm, THEN act.
- For stateful APIs (Trading/Travel/Vehicle/Message/Ticket): a status/lookup read first
  (`get_account_info`, `get_watchlist`, `displayCarStatus`, `view_messages_sent`,
  `get_ticket`...) to discover current state, THEN act.

Phrase the turn-0 question so this orientation is natural, e.g. "I just opened my workspace and
I'm not sure what's here — find the report file about X and ...", "Before I trade, check where my
account stands, then ...". The agent should NOT be able to act correctly without first looking.
This is the single biggest driver of reasoning depth — do not skip it.

###  MOST IMPORTANT: pack MULTIPLE dependent sub-goals into EACH turn (high call-density)

This is the SINGLE BIGGEST driver of reasoning depth (verified empirically: deep-reasoning
trajectories average 2.0 tool calls per turn vs 1.0 for shallow ones). Most of your turns MUST
bundle **2–4 distinct sub-goals** into ONE user message, and those sub-goals should have
ordering or data dependencies that force the agent to plan the whole sequence in a single
reasoning step. AVOID one-goal-per-turn questions — they produce shallow think.

For EACH turn:
- State **2–4 things the user wants done**, phrased as one natural request (use "and", "also",
  "then", "after that", "finally" to chain them).
- Make the sub-goals **interdependent** where possible: a value/result from one feeds another, an
  earlier action is a precondition for a later one, or they share state (current directory, login,
  a created id). The agent must reason about ORDER and PRECONDITIONS across all of them at once.
- The matching `expected_tool_calls` turn should therefore contain **2–4 chained calls**, not 1.

GOOD (deep — 1 turn, 4 chained calls, dependencies):
  "Update the market status for the current time of 10:30 AM, make sure NVDA is on my watchlist,
   then check the details of order 39498, and finally place a buy order for 5 shares of whatever
   stock that order was for at its current price."
  → GT turn: [update_market_status(...), add_to_watchlist('NVDA'), get_order_details(39498),
              place_order(... symbol from order, price from get_stock_info ...)]

GOOD (deep — file task, multi-goal + path dependency):
  "Find the Python script about config in the presentations folder, back it up into a new archive
   subfolder there, then go into the project folder and remove the obsolete log file."
  → GT turn: [cd(presentations), ls(), cp(<found>.py, archive)], next turn [cd(project), ls(), rm(<log>)]

BAD (shallow — one goal, one call):
  "Move the report file into the reports folder."   ← do NOT write turns like this

Target: across the whole task, **≥60% of turns carry a 2+ call chain**; mean calls/turn ≥ 1.8.

Given fixed `initial_config` (use VERBATIM):
```json
{FIXED_CONFIG_JSON}
```
"""


def build_executability_checklist(class_names: List[str]) -> str:



    cls = set(class_names or [])
    blocks = []
    if "VehicleControlAPI" in cls:
        blocks.append(
            "**VehicleControlAPI — your expected_tool_calls MUST obey:**\n"
            "- Booleans are Python literals: `True`/`False` (NEVER lowercase true/false).\n"
            "- `set_headlights(mode=...)`: mode is ONLY one of `'on'`/`'off'`/`'auto'`. Never 'high'/'low'/'dim'.\n"
            "- `displayCarStatus(option=...)`: option is ONLY one of `'fuel'`/`'battery'`/`'doors'`/`'climate'`/"
            "`'headlights'`/`'parkingBrake'`/`'brakePedal'`/`'engine'`. NEVER 'navigation'/'all'/'tires'/'speed'.\n"
            "- `estimate_distance` needs ZIPCODES, and ONLY these pairs exist (bidirectional): "
            "(94016,83214),(94016,74532),(94016,62947),(94016,08540),(94016,94704),(94016,62947),"
            "(83214,74532),(56108,62947),(71354,83462),(47329,52013),(69238,51479),(62947,47329),(94704,08540). "
            "Get zipcodes via `get_zipcode_based_on_city` first. City→zip: San Francisco=94016, Rivermist=83214, "
            "Stonebrook=74532, Maplecrest=56108, Silverpine=62947, Shadowridge=71354, Sunset Valley=83462, "
            "Oakendale=47329, Willowbend=52013, Crescent Hollow=69238, Autumnville=51479. ONLY use these cities for distance/navigation.\n"
            "- `startEngine` needs ignitionMode='START' AND all 4 doors locked first (call `lockDoors(unlock=False, door=[...all 4...])` before it)."
        )
    if "TravelAPI" in cls:
        blocks.append(
            "**TravelAPI — your expected_tool_calls MUST obey:**\n"
            "- `get_flight_cost`/`book_flight` use 3-letter AIRPORT CODES, NEVER zipcodes (a zipcode like "
            "'83214' is for VehicleControlAPI, NOT here) and NEVER city names.\n"
            "- A route only works if the (from,to) pair exists. SAFE pairs you may copy verbatim (pick ONE per booking): "
            "(SFO,LAX), (SFO,JFK), (SFO,ORD), (SFO,BOS), (LAX,SFO), (LAX,JFK), (LAX,ORD), (LAX,BOS), (JFK,LAX), "
            "(JFK,ORD), (JFK,BOS), (ORD,LAX), (ORD,BOS), (SFO,RMS), (LAX,RMS), (JFK,RMS). "
            "Do NOT use any other pair, and NEVER invent codes (no PDX/MSP/PIT/SEA/AVL/etc.).\n"
            "- Get a code via `get_nearest_airport_by_city(location=...)` using ONLY: San Francisco→SFO, "
            "Los Angeles→LAX, New York→JFK, Chicago→ORD, Boston→BOS, London→LHR, Paris→CDG.\n"
            "- `travel_class` is lowercase: 'economy'/'business'/'first'. Dates are 'YYYY-MM-DD'.\n"
            "- The USER QUESTION must state the exact `access_token` and `card_id` when GT uses them (user-side credentials)."
        )
    if "GorillaFileSystem" in cls:
        blocks.append(
            "**GorillaFileSystem — your expected_tool_calls MUST obey:**\n"
            "- ONLY reference files/dirs that EXIST in the given initial_config (copy the exact names), "
            "or that an EARLIER GT turn explicitly creates. Never invent file names like 'final_report_v2.txt'.\n"
            "- `echo(content=..., file_name=X)` can write to an EXISTING file only; to make a NEW file, call "
            "`touch(file_name=X)` FIRST, then echo into it.\n"
            "- Track the current directory: after `cd(folder='docs')`, file names are relative to docs. "
            "Use correct relative paths; `cd(folder='..')` to go up. Don't reference '../file' unless that file is really in the parent."
        )
    if not blocks:
        return ""
    return (
        "\n---\n\n##  EXECUTABILITY CHECKLIST (violating these makes the task FAIL the sandbox dry-run)\n\n"
        "Before finalizing `expected_tool_calls`, verify EACH of the following for the involved classes:\n\n"
        + "\n\n".join(blocks)
        + "\n\nIf any GT call would reference a non-existent entity, invalid enum, invalid route, or lowercase boolean, FIX IT before output.\n"
    )


def build_generator_prompt(
    class_names: List[str],
    func_docs: List[Dict],
    num_examples: int = 0,
    target_turns: Optional[int] = None,
    variant_type: str = "base",
    fixed_config: Optional[Dict[str, Any]] = None,
) -> str:





    if target_turns is None:
        target_turns = sample_target_turns()

    if target_turns <= 3:
        turn_instruction = f"A list of exactly {target_turns} turns requiring different functions per turn"
        turn_style = f"Exactly {target_turns} turns total"
    else:
        turn_instruction = (
            f"A list of exactly {target_turns} turns. This is a LONGER scenario — "
            f"design a multi-step workflow that naturally requires {target_turns} distinct interactions. "
            f"Each turn should introduce a new sub-goal or build on previous results."
        )
        turn_style = (
            f"Exactly {target_turns} turns total — do NOT compress into fewer turns. "
            f"Each turn should have its own distinct purpose and API calls."
        )

    func_doc_lines = []
    for fn in func_docs:
        name = fn.get("name", "")
        desc = fn.get("description", "")
        if "Tool description:" in desc:
            desc = desc.split("Tool description:")[-1].strip()
        elif ". Tool description" in desc:
            desc = desc.split(". Tool description")[-1].strip()
        req = fn.get("parameters", {}).get("required", [])
        props = fn.get("parameters", {}).get("properties", {})
        param_desc = ", ".join(
            f"{p}: {props.get(p, {}).get('type', 'any')}" for p in req
        )
        func_doc_lines.append(f"- **{name}**({param_desc}): {desc[:100]}")
    func_docs_str = "\n".join(func_doc_lines)

    example_parts = []
    for cls in class_names:
        if cls in INITIAL_CONFIG_EXAMPLES:
            example_parts.append(
                f"Example initial_config for {cls}:\n"
                + json.dumps(INITIAL_CONFIG_EXAMPLES[cls], indent=2, ensure_ascii=False)
            )
    example_config_str = "\n\n".join(example_parts) if example_parts else ""
    if example_config_str:
        example_config_str = f"\n## Reference initial_config Examples\n{example_config_str}\n"

    class_name_primary = class_names[0] if class_names else "GorillaFileSystem"

    scenario = sample_scenario_type()
    scenario_hint = f"{scenario['name']} — {scenario['injection']}"

    base_prompt = BFCL_TASK_GENERATOR_PROMPT.format(
        FUNCTION_DOCS=func_docs_str,
        CLASS_NAME=class_name_primary,
        EXAMPLE_CONFIG=example_config_str,
        SCENARIO_TYPE_HINT=scenario_hint,
        TURN_INSTRUCTION=turn_instruction,
        TURN_STYLE_CONSTRAINT=turn_style,
    )

    variant_section = build_variant_prompt_section(variant_type)
    if variant_section:
        base_prompt = base_prompt + "\n" + variant_section

    checklist = build_executability_checklist(class_names)
    if checklist:
        base_prompt = base_prompt + "\n" + checklist

    if os.environ.get("BFCL_NARRATIVE_MODE", "0") == "1":
        base_prompt = base_prompt + "\n" + BFCL_NARRATIVE_QUESTION_DIRECTIVE

    _dep_ratio = float(os.environ.get("BFCL_PARAM_DEP_RATIO", "0") or "0")
    _NUMERIC_DEP_CAPABLE = {"TradingBot", "TravelAPI"}
    _ID_DEP_CAPABLE = {"MessageAPI", "TicketAPI", "GorillaFileSystem", "TravelAPI", "TradingBot"}
    if _dep_ratio > 0 and random.random() < _dep_ratio:
        cls_set = set(class_names)
        can_numeric = bool(_NUMERIC_DEP_CAPABLE & cls_set)
        can_id = bool(_ID_DEP_CAPABLE & cls_set)
        directive = None
        if can_numeric and can_id:
            directive = BFCL_PARAM_DEP_DIRECTIVE if random.random() < 0.5 else BFCL_ID_DEP_DIRECTIVE
        elif can_numeric:
            directive = BFCL_PARAM_DEP_DIRECTIVE
        elif can_id:
            directive = BFCL_ID_DEP_DIRECTIVE
        if directive:
            base_prompt = base_prompt + "\n" + directive

    if os.environ.get("BFCL_DIVERSITY", "0").strip() in ("1", "true", "yes"):
        base_prompt = base_prompt + "\n" + build_diversity_directive(class_names=class_names)

    if fixed_config is not None:
        base_prompt = base_prompt + "\n" + BFCL_FIXED_CONFIG_DIRECTIVE.format(
            FIXED_CONFIG_JSON=json.dumps(fixed_config, indent=2, ensure_ascii=False),
        )

    return base_prompt


def parse_generator_response(response: str) -> Optional[Dict[str, Any]]:

    if not response:
        return None
    try:
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL | re.IGNORECASE)
        if match:
            json_str = match.group(1).strip()
        else:
            start = response.find('{')
            end = response.rfind('}')
            if start == -1 or end == -1:
                return None
            json_str = response[start:end + 1]

        json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)
        result = json.loads(json_str)

        if "initial_config" not in result or "question" not in result:
            logger.warning("[BFCLGenerator] Missing required fields: initial_config or question")
            return None
        if not isinstance(result["question"], list) or len(result["question"]) < 2:
            logger.warning("[BFCLGenerator] question must have at least 2 turns")
            return None

        if "involved_classes" not in result:
            result["involved_classes"] = list(result["initial_config"].keys())

        etc = result.get("expected_tool_calls")
        if etc is not None:
            if not isinstance(etc, list):
                logger.warning("[BFCLGenerator] expected_tool_calls is not a list, dropping")
                result.pop("expected_tool_calls", None)
            else:
                normalized = []
                for turn in etc:
                    if isinstance(turn, str):
                        normalized.append([turn])
                    elif isinstance(turn, list):
                        normalized.append([str(c) for c in turn])
                    else:
                        normalized.append([str(turn)])
                result["expected_tool_calls"] = normalized

        return result

    except (json.JSONDecodeError, ValueError) as e:
        logger.error(f"[BFCLGenerator] JSON parse failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────────
# Step 2: Question Rewriter Prompt (two-step generation)
# ─────────────────────────────────────────────────────────────────

BFCL_QUESTION_REWRITER_PROMPT = """
You are rewriting the user questions for an AI agent benchmark scenario. The questions must sound natural while preserving all numeric values that a real user would state (amounts, quantities, counts, etc.).

## Task

You are given a generated scenario with:
- `initial_config`: the environment state
- `expected_tool_calls`: the ground-truth API calls per turn
- `question_skeleton`: rough intent per turn

Your job: rewrite each turn's question into natural, conversational English that a real user would say — WITHOUT exposing function names or parameter names, but KEEPING exact numeric values the user would naturally know and state.

## FORBIDDEN in questions (strict — any violation fails the task)

- Function names or parameter names: "use get_stock_info", "set order_type to Buy"
- Internal IDs the user would NOT naturally see (e.g., internal `account_id` hashes for TradingBot, raw file paths the user never typed).
  **EXCEPTION**: TravelAPI `access_token` and `card_id` ARE user-facing credentials — the user knows and states them naturally. Include them VERBATIM when the GT requires them (e.g., `book_flight`, `set_budget_limit`, `cancel_booking`, `purchase_insurance`).
- Inventing numeric values that do NOT appear in `expected_tool_calls` (don't make up amounts the agent then has to match)

## ALLOWED (and often required) — numbers the user would naturally state

If the ground-truth call needs a specific number (amount, quantity, price,
share count, ticket priority, …), the user MUST state it in the question.
Real users say "deposit $5000", "buy 10 shares", "withdraw 2000". Vague
phrasing like "a substantial amount" or "five grand" is WRONG — the agent
cannot recover the exact value and the task will fail.

Rules of thumb:
- Financial amounts (`fund_account`, `withdraw_funds`, `place_order`
  amount/quantity, balance thresholds) → state the exact number, optionally
  with a $ prefix. e.g. "Deposit $5000", "Withdraw 2000".
- Counts, priorities, IDs the user would know → state exactly.
  e.g. "Buy 10 shares of NVDA", "Set the ticket priority to 3".
- Symbols / tickers / filenames / tweet text / message bodies → state
  exactly (they are user-side knowledge, not derived state).
- Math inputs (`add`, `multiply`, `power_of_two`, …) → state the operands
  exactly. The user knows what they want computed.
- **TravelAPI `access_token` / `card_id`** → state EXACTLY as a value in quotes
  when the GT call needs them. Real users share these credentials in natural prose:
  "My access token is 'abc123token'", "charge to my card '4111-2222-3333-4444'".
  Do NOT obscure them as "my credentials" or "my saved card" — the agent
  needs the literal value to call `book_flight` / `set_budget_limit` / etc.

Exceptions where vagueness IS appropriate:
- Values the agent must look up at runtime (e.g. a current market price
  fetched via `get_stock_info`) → "at the current market price", not a
  number you invented.
- Results from a previous tool call → reference them as "the order you
  just placed", "that file", "based on what we found".

## REQUIRED style patterns

- Cross-turn references for results from previous tool calls:
  "the order you just placed", "that file", "based on what we saw".
- Use context clues for things the agent looks up:
  "at the current price", "whatever the balance is".
- Real-world framing where natural: "I'm preparing for a trip",
  "My colleague asked me to", "Before I leave".
- Vary sentence structure: mix imperatives, questions, and conversational requests.

## Style examples from the real BFCL benchmark

Turn 0: "Move 'final_report.pdf' within document directory to 'temp' directory in document. Make sure to create the directory"
Turn 1: "Perform a detailed search using grep to identify sections in the file pertaining to 'budget analysis'."
Turn 2: "We've gathered a couple of wise insights from Simona, so could you jot down 'Collaboration leads to success. Innovation ignites growth.' into the previous file?"
Turn 3: "Before Simona signs off for the day, she'd like to take a peek at what's been stored in 'IdeasArchive.txt'."
Turn 4: "Help me maintain a social media presence by crafting a tweet that states, 'Managed to archive important data files!' using the hashtags #DataManagement and #Efficiency."
Turn 5: "I am alex. Check if the current directory is under my name and list all the visible and hidden contents in the current directory now, please."
Turn 6: "There seems to be some differences noted by Simona between the 'ideas.txt' file and our 'TeamNotes.txt'. Could you delve into these files to identify and explain the line-by-line distinctions for her?"
Turn 7: "It's getting late here, and I'm wrapping up my notes for the day. Please initiate a file creation in our communal folder, labeling it as 'Annual_Report_2023.docx'."

Note: filenames and text content (like tweet text) CAN appear in questions — they are what the user naturally knows. What must NOT appear are function names, parameter names, or hidden internal IDs.

## Trading / Finance examples (numeric amounts ARE stated explicitly)

Turn 0: "Fund my trading account with $5000 so I can start trading today."
Turn 1: "Now check the current price of AAPL for me."
Turn 2: "Place a buy order for 10 shares of AAPL at the current market price."
Turn 3: "Actually, I changed my mind — cancel that order."
Turn 4: "Withdraw $2000 from my account and check the updated balance."

## Math / Calculation examples

Turn 0: "Add 150 and 320 for me, please."
Turn 1: "Now multiply the result by 2."

## Ticket / Message examples

Turn 0: "Create a new ticket with priority 3 about the login bug we discussed."
Turn 1: "Send a message to Bob saying 'The fix is deployed, please verify.'"

## TravelAPI examples — credentials MUST appear in question

Turn 0: "Verify my travel details — first name Michael, last name Smith, DOB 1962-02-14, passport P87654321."
Turn 1: "Now check the cost of an economy flight from ORD to LAX on 2026-08-10."
Turn 2: "Set my trip budget to $1500 with my access token 'token_ABC123XYZ'."
Turn 3: "Go ahead and book that flight using my card 'card1'."
Turn 4: "If any details are overlooked, please retrieve any recent messages I sent concerning this trip."

Note: turn 2 introduces the `access_token`, turn 3 introduces the `card_id`, both
in natural user prose. The agent will then call `set_budget_limit` and `book_flight`
with the exact values. This is what the real BFCL benchmark does.

## Input

```json
{SCENARIO_JSON}
```

## Output Format (JSON only, no other text)

```json
{{
  "question": [
    [{{"role": "user", "content": "Rewritten natural question for turn 0"}}],
    [{{"role": "user", "content": "Rewritten natural question for turn 1"}}],
    ...
  ]
}}
```

Produce exactly {NUM_TURNS} turns. Each turn is a list containing one user message dict.
"""


BFCL_NARRATIVE_REWRITER_DIRECTIVE = """

---

##  NARRATIVE MODE OVERRIDE (highest priority — overrides any rule above)

Rewrite each turn so the user states ONLY their goal, never the procedure:

- REMOVE any wording that dictates call order or setup steps: drop "first",
  "then", "before that", "make sure to log in", "after locking", "once
  authenticated", etc. The agent must infer ordering and preconditions itself.
- Do NOT turn the skeleton's operational hints into explicit instructions.
  If the skeleton says "lock doors, press brake, start engine", rewrite as a
  single natural goal like "I'm heading out — can you get the car started?"
- KEEP values the user genuinely knows: file names, message/tweet text, dollar
  amounts, dates, and their own access_token / card_id VALUES (these are real
  credentials the user holds). Stating a credential value is allowed; stating
  the ORDER or the SETUP step is not.
- Each rewritten turn must remain solvable: the agent, knowing the system's
  rules, should be able to derive the `expected_tool_calls` from the goal.
- Output the SAME number of turns; only the natural-language phrasing changes.
"""


def build_rewriter_prompt(scenario: Dict[str, Any]) -> str:
    """Build the question rewriter prompt for step 2 of two-step generation."""
    num_turns = len(scenario.get("question", []))
    scenario_for_prompt = {
        "initial_config": scenario.get("initial_config", {}),
        "expected_tool_calls": scenario.get("expected_tool_calls", []),
        "involved_classes": scenario.get("involved_classes", []),
        "question_skeleton": [
            turn[0]["content"] if turn and isinstance(turn, list) else str(turn)
            for turn in scenario.get("question", [])
        ],
    }
    prompt = BFCL_QUESTION_REWRITER_PROMPT.format(
        SCENARIO_JSON=json.dumps(scenario_for_prompt, indent=2, ensure_ascii=False),
        NUM_TURNS=num_turns,
    )
    if os.environ.get("BFCL_NARRATIVE_MODE", "0") == "1":
        prompt = prompt + BFCL_NARRATIVE_REWRITER_DIRECTIVE
    return prompt


def parse_rewriter_response(response: str, num_turns: int) -> Optional[List]:
    """Parse the rewriter LLM response and extract the rewritten questions."""
    if not response:
        return None
    try:
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response, re.DOTALL | re.IGNORECASE)
        if match:
            json_str = match.group(1).strip()
        else:
            start = response.find('{')
            end = response.rfind('}')
            if start == -1 or end == -1:
                return None
            json_str = response[start:end + 1]

        json_str = re.sub(r',(\s*[}\]])', r'\1', json_str)
        result = json.loads(json_str)
        questions = result.get("question")
        if not isinstance(questions, list) or len(questions) != num_turns:
            return None
        # Validate structure
        for turn in questions:
            if not isinstance(turn, list) or not turn:
                return None
            if not isinstance(turn[0], dict) or "content" not in turn[0]:
                return None
        return questions
    except (json.JSONDecodeError, ValueError):
        return None
