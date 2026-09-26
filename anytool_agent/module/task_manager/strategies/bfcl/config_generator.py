"""
anytool_agent/module/task_manager/strategies/bfcl/config_generator.py
BFCL configuration generator.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import json
import os
import string
from typing import Any, Dict, List, Optional

from loguru import logger

# ──────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────
DIFFICULTY_PRESETS = {
    "easy": {
        "fs_garbled_ratio": 0.0,
        "fs_max_depth": 2,
        "fs_distractor_files": 1,
        "trading_n_stocks": 3,
        "trading_distractor_orders": 0,
    },
    "hard": {
        "fs_garbled_ratio": 0.7,
        "fs_max_depth": 3,
        "fs_distractor_files": 3,
        "trading_n_stocks": 10,
        "trading_distractor_orders": 2,
    },
}

_FS_DIR_POOL = [
    "documents", "code", "data", "project", "src", "reports",
    "processed", "docs", "tests", "raw", "logs", "config", "backup",
    "presentations", "archive", "assets",
]

_FS_EXT_POOL = ["py", "md", "txt", "json", "csv"]

# research_notes/ideas/experiment_log/Q4_summary/proposal/...)。
_FS_REAL_STEM_POOL = [
    "report", "final_report", "annual_report", "summary", "Q4_summary",
    "notes", "research_notes", "meeting_notes", "draft", "proposal",
    "ideas", "goals", "budget", "analysis", "experiment_log", "log",
    "readme", "index", "overview", "plan", "review", "data", "results",
    "monthly_summary", "project_plan", "todo", "changelog", "config",
]

_FS_CONTENT_TEMPLATES = {
    "py": "class {Cap}Manager:\n    def __init__(self):\n        self.id = '{tok}'\n        # Sample content for testing purposes.",
    "md": "# {Cap} Document\n\n## Overview\nThis is a sample overview for {tok}.\n\n## Details\nCreated for testing.",
    "txt": "Project: Project{Up}\nAuthor: Jane Smith\nRef: {tok}\n\nSample content for testing purposes.",
    "json": "{{\n  \"data\": {{\n    \"id\": \"{tok}\",\n    \"type\": \"product\"\n  }}\n}}",
    "csv": "Document: Report\nDate: 2025-06-10\nRef: {tok}\n\nSample content for testing purposes.",
}


def _garbled_name(rng, length: int = 5) -> str:

    return "".join(rng.choice(string.ascii_lowercase) for _ in range(length))


def _make_file_node(rng, garbled: bool) -> tuple[str, Dict[str, Any]]:







    ext = rng.choice(_FS_EXT_POOL)
    stem = rng.choice(_FS_REAL_STEM_POOL)
    name = f"{stem}.{ext}"
    tok = _garbled_name(rng, 4)
    template = _FS_CONTENT_TEMPLATES[ext]
    content = template.format(
        Cap=stem[:1].upper() + stem[1:],
        Up=stem.upper()[:4],
        tok=tok,
    )
    return name, {"type": "file", "content": content}


def _build_fs_tree(
    rng,
    depth: int,
    max_depth: int,
    garbled_ratio: float,
    distractor_files: int,
) -> Dict[str, Any]:


    contents: Dict[str, Any] = {}

    n_files = 1 + distractor_files
    for _ in range(n_files):
        name, node = _make_file_node(rng, False)
        tries = 0
        while name in contents and tries < 10:
            name, node = _make_file_node(rng, False)
            tries += 1
        contents[name] = node

    if depth < max_depth:
        n_subdirs = rng.randint(1, 2)
        chosen_dirs = rng.sample(_FS_DIR_POOL, min(n_subdirs, len(_FS_DIR_POOL)))
        for dname in chosen_dirs:
            sub_contents = _build_fs_tree(
                rng, depth + 1, max_depth, garbled_ratio, distractor_files
            )
            contents[dname] = {"type": "directory", "contents": sub_contents}

    return contents


def _gen_gorilla_file_system(rng, preset: Dict[str, Any]) -> Dict[str, Any]:

    contents = _build_fs_tree(
        rng,
        depth=1,
        max_depth=preset["fs_max_depth"],
        garbled_ratio=preset["fs_garbled_ratio"],
        distractor_files=preset["fs_distractor_files"],
    )
    return {
        "root": {
            "workspace": {
                "type": "directory",
                "contents": contents,
            }
        }
    }


_STOCK_REAL = ["AAPL", "GOOG", "TSLA", "MSFT", "NVDA", "AMZN", "META", "NFLX", "AMD", "INTC"]
_STOCK_FAKE = ["ALPH", "OMEG", "QUAS", "ZENT", "VRTX", "NOVA", "HELX", "AXIS"]


def _gen_trading_bot(rng, preset: Dict[str, Any]) -> Dict[str, Any]:

    n_stocks = preset["trading_n_stocks"]
    pool = _STOCK_REAL + _STOCK_FAKE
    symbols = rng.sample(pool, min(n_stocks, len(pool)))
    stocks = {}
    for sym in symbols:
        price = round(rng.uniform(50, 1500), 2)
        stocks[sym] = {
            "price": price,
            "percent_change": round(rng.uniform(-2, 2), 2),
            "volume": round(rng.uniform(0.5, 5.0), 3),
            "MA(5)": round(price * rng.uniform(0.98, 1.02), 2),
            "MA(20)": round(price * rng.uniform(0.95, 1.05), 2),
        }

    balance = round(rng.uniform(8000, 50000), 2)

    orders: Dict[str, Any] = {}
    order_counter = rng.randint(12000, 13000)
    for _ in range(preset["trading_distractor_orders"]):
        oid = str(order_counter)
        sym = rng.choice(symbols)
        orders[oid] = {
            "symbol": sym,
            "price": stocks[sym]["price"],
            "num_shares": rng.randint(1, 50),
            "status": rng.choice(["Completed", "Open", "Cancelled"]),
        }
        order_counter += 1

    return {
        "orders": orders,
        "account_info": {
            "account_id": rng.randint(10000, 99999),
            "balance": balance,
            "binding_card": rng.randint(10**15, 10**16 - 1),
        },
        "authenticated": True,
        "market_status": rng.choice(["Open", "Closed"]),
        "order_counter": order_counter,
        "stocks": stocks,
        "watch_list": rng.sample(symbols, min(2, len(symbols))),
        "transaction_history": [],
    }


# ──────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────
_NAMES = [
    "Sarah", "Joseph", "Richard", "Ava", "David", "William", "Harper", "Emma",
    "Thomas", "John", "Olivia", "James", "Isabella", "Michael", "Charlotte",
    "Sophia", "Charles", "Mia", "Robert", "Amelia", "Benjamin", "Ella",
]
_INBOX_TEMPLATES = [
    "Hi {n}, do you have a minute to discuss something?",
    "Hey {n}, I've completed the task you assigned.",
    "Hi {n}, I've updated the shared document.",
    "Hello {n}, I've sent you the updated report.",
    "Hey {n}, the meeting has been rescheduled.",
    "Hi {n}, could you review the document I shared?",
    "Hello {n}, do you have time for a quick meeting?",
    "Hey {n}, how are you doing?",
    "Hi {n}, just checking in.",
    "Hello {n}, I need your input on this.",
]


def _gen_message_api(rng, preset: Dict[str, Any]) -> Dict[str, Any]:

    n_users = rng.randint(5, 9)
    names = rng.sample(_NAMES, n_users)
    user_map = {name: f"USR{i+1:03d}" for i, name in enumerate(names)}
    uids = list(user_map.values())

    n_msgs = rng.randint(8, 18)
    inbox = []
    for _ in range(n_msgs):
        uid = rng.choice(uids)
        recv_name = rng.choice(names)
        tmpl = rng.choice(_INBOX_TEMPLATES)
        inbox.append({uid: tmpl.format(n=recv_name)})

    return {
        "user_count": n_users,
        "user_map": user_map,
        "inbox": inbox,
        "message_count": n_msgs,
        "current_user": rng.choice(uids),
    }


# ──────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────
_TWEET_CONTENTS = [
    "Just finished analyzing the reports!", "Budget analysis insights coming soon!",
    "Stay tuned for more updates!", "Great progress on the project today.",
    "Excited about the new release.", "Working on something interesting.",
    "Team collaboration at its best.", "Learning new things every day.",
]
_TWEET_TAGS = ["#analysis", "#reports", "#budget", "#insights", "#tech", "#updates",
               "#project", "#team", "#growth", "#data"]
_USERNAMES = ["analyst_pro", "data_wizard", "tech_guru", "code_master", "info_hub",
              "daily_dev", "the_planner", "quant_lead"]


def _gen_twitter_api(rng, preset: Dict[str, Any]) -> Dict[str, Any]:

    n_tweets = rng.randint(2, 5)
    username = rng.choice(_USERNAMES)
    tweets = {}
    for i in range(n_tweets):
        tweets[str(i)] = {
            "id": i,
            "username": username,
            "content": rng.choice(_TWEET_CONTENTS),
            "tags": rng.sample(_TWEET_TAGS, rng.randint(0, 2)),
            "mentions": [],
        }
    return {
        "tweet_counter": n_tweets,
        "tweets": tweets,
        "comments": {},
        "retweets": {},
        "following_list": rng.sample(_USERNAMES, rng.randint(1, 3)),
        "username": username,
        "password": "".join(rng.choice(string.ascii_letters + string.digits + "#$@") for _ in range(10)),
        "authenticated": True,
    }


# ──────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────
_TICKET_TITLES = [
    "Login bug on dashboard", "Slow page load on reports", "Email notifications failing",
    "Export to PDF broken", "Search returns no results", "Mobile layout misaligned",
    "Payment gateway timeout", "Data sync delayed",
]
_TICKET_STATUSES = ["Open", "Resolved", "Closed", "In Progress"]


def _gen_ticket_api(rng, preset: Dict[str, Any]) -> Dict[str, Any]:

    n_tickets = rng.randint(1, 4)
    counter = rng.randint(7000, 8000)
    queue = []
    for _ in range(n_tickets):
        tid = counter
        counter += 1
        queue.append({
            "id": tid,
            "title": rng.choice(_TICKET_TITLES),
            "description": "Reported by user, needs investigation.",
            "status": rng.choice(_TICKET_STATUSES),
            "priority": rng.randint(1, 5),
            "created_by": rng.choice(["alice", "bob", "carol", "dave"]),
        })
    return {
        "ticket_queue": queue,
        "ticket_counter": counter,
        "current_user": rng.choice(["alice", None]),
    }


# ──────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────
_AIRPORTS = ["SFO", "LAX", "JFK", "ORD", "BOS", "LHR", "CDG", "SHD", "CRH"]


def _gen_travel_api(rng, preset: Dict[str, Any]) -> Dict[str, Any]:

    card_id = f"card_{rng.randint(1000, 9999)}"
    card_num = "-".join("".join(rng.choice(string.digits) for _ in range(4)) for _ in range(4))
    first = rng.choice(["Benjamin", "Sophia", "Michael", "Olivia", "James"])
    last = rng.choice(["Johnson", "Smith", "Davis", "Brown", "Wilson"])

    booking_record = {}
    if rng.random() < 0.6:
        bid = str(rng.randint(1000000, 9999999))
        fr, to = rng.sample(_AIRPORTS, 2)
        booking_record[bid] = {
            "card_id": card_id,
            "travel_date": "2024-07-06",
            "travel_from": fr,
            "travel_to": to,
            "travel_class": rng.choice(["economy", "business", "first"]),
            "travel_cost": round(rng.uniform(150, 800), 1),
            "transaction_id": str(rng.randint(10000000, 99999999)),
        }

    return {
        "random_seed": rng.randint(100000, 999999),
        "credit_card_list": {
            card_id: {
                "card_number": card_num,
                "expiry_date": f"{rng.randint(1,12):02d}/{rng.randint(2026,2029)}",
                "card_type": rng.choice(["Visa", "Mastercard", "Amex"]),
                "cvv": rng.randint(100, 999),
                "cardholder_name": f"{first} {last}",
                "balance": round(rng.uniform(5000, 40000), 2),
            }
        },
        "booking_record": booking_record,
        "access_token": f"token{rng.randint(100000, 999999)}",
        "token_type": "Bearer",
        "token_expires_in": rng.choice([3600, 7200, 14400]),
        "token_scope": rng.choice(["read", "write", "read_write"]),
        "user_first_name": first,
        "user_last_name": last,
        "budget_limit": round(rng.uniform(10000, 20000), 1),
    }


# ──────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────
def _gen_vehicle_control(rng, preset: Dict[str, Any]) -> Dict[str, Any]:

    fuel = round(rng.uniform(5.0, 45.0), 1)
    doors = {d: rng.choice(["locked", "unlocked"]) for d in
             ["driver", "passenger", "rear_left", "rear_right"]}
    return {
        "fuelLevel": fuel,
        "batteryVoltage": round(rng.uniform(11.5, 13.0), 1),
        "engineState": "stopped",
        "doorStatus": doors,
        "acTemperature": round(rng.uniform(18.0, 28.0), 1),
        "fanSpeed": rng.randint(0, 100),
        "acMode": rng.choice(["auto", "cool", "heat", "defrost"]),
        "humidityLevel": round(rng.uniform(30.0, 60.0), 1),
        "headLightStatus": rng.choice(["on", "off"]),
        "parkingBrakeStatus": rng.choice(["engaged", "released"]),
        "parkingBrakeForce": round(rng.uniform(0.0, 500.0), 1),
        "slopeAngle": round(rng.uniform(0.0, 20.0), 1),
        "distanceToNextVehicle": round(rng.uniform(10.0, 80.0), 1),
        "cruiseStatus": "inactive",
        "destination": "None",
        "frontLeftTirePressure": round(rng.uniform(28.0, 35.0), 1),
        "frontRightTirePressure": round(rng.uniform(28.0, 35.0), 1),
        "rearLeftTirePressure": round(rng.uniform(28.0, 35.0), 1),
        "rearRightTirePressure": round(rng.uniform(28.0, 35.0), 1),
    }


# ──────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────
def _gen_math_api(rng, preset: Dict[str, Any]) -> Dict[str, Any]:

    return {}


_GENERATORS = {
    "GorillaFileSystem": _gen_gorilla_file_system,
    "TradingBot": _gen_trading_bot,
    "MessageAPI": _gen_message_api,
    "TwitterAPI": _gen_twitter_api,
    "TicketAPI": _gen_ticket_api,
    "TravelAPI": _gen_travel_api,
    "VehicleControlAPI": _gen_vehicle_control,
    "MathAPI": _gen_math_api,
}


def sample_initial_config(
    class_names: List[str],
    rng,
    difficulty: str = "hard",
) -> Dict[str, Any]:











    preset = DIFFICULTY_PRESETS.get(difficulty, DIFFICULTY_PRESETS["hard"])
    config: Dict[str, Any] = {}
    for cls in class_names:
        gen = _GENERATORS.get(cls)
        if gen is None:
            logger.warning(f"[ConfigGen] No procedural generator implemented for {cls} ; skipping (LLM will fill it)")
            continue
        config[cls] = gen(rng, preset)
    return config


# ──────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────

_OFFICIAL_POOL_CACHE: Dict[str, Dict[str, List[dict]]] = {}

_PERTURB_PRESERVE_KEYS = frozenset({
    "type", "contents", "status", "engineState", "acMode",
    "headLightStatus", "parkingBrakeStatus", "cruiseStatus",
    "doorStatus", "driver", "passenger", "rear_left", "rear_right",
    "authenticated", "market_status", "order_type", "travel_mode",
    "traffic_conditions", "token_type", "token_scope",
})


def load_official_config_pool(
    jsonl_path: str,
    split_ids_path: Optional[str] = None,
) -> Dict[str, List[dict]]:








    cache_key = f"{jsonl_path}|{split_ids_path or ''}"
    if cache_key in _OFFICIAL_POOL_CACHE:
        return _OFFICIAL_POOL_CACHE[cache_key]

    train_ids: Optional[set] = None
    if split_ids_path and os.path.exists(split_ids_path):
        try:
            with open(split_ids_path, "r", encoding="utf-8") as f:
                split = json.load(f)
            train_ids = set(split.get("train", []))
        except Exception as exc:
            logger.warning(f"[Harvest] Failed to read split_ids ({exc}); not filtering training data")

    pool: Dict[str, List[dict]] = {}
    if not os.path.exists(jsonl_path):
        logger.warning(f"[Harvest] Official config file does not exist: {jsonl_path}")
        _OFFICIAL_POOL_CACHE[cache_key] = pool
        return pool

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if train_ids is not None and row.get("id") not in train_ids:
                continue
            ic = row.get("initial_config") or {}
            for cls, st in ic.items():
                if st is None:
                    continue
                pool.setdefault(cls, []).append(st)

    logger.info(
        f"[Harvest] Official config pool: "
        + ", ".join(f"{k}={len(v)}" for k, v in sorted(pool.items()))
    )
    _OFFICIAL_POOL_CACHE[cache_key] = pool
    return pool


def _looks_garblable(s: str) -> bool:







    if not s or len(s) > 40 or " " in s:
        return False
    if "." in s and "/" not in s and not s.startswith("."):
        stem, _, ext = s.rpartition(".")
        if stem and ext and ext.isalnum() and len(ext) <= 5 and any(c.isalpha() for c in ext):
            return True
    return False


def _garble_fs_tree(node: Any, rng) -> Any:










    if not isinstance(node, dict):
        return node
    new = {}
    for k, v in node.items():
        if k == "contents" and isinstance(v, dict):
            renamed = {}
            used = set()
            for name, child in v.items():
                if "." in name and not name.startswith("."):
                    _, _, ext = name.rpartition(".")
                    stem = rng.choice(_FS_REAL_STEM_POOL)
                    tries = 0
                    while f"{stem}.{ext}" in used and tries < 8:
                        stem = rng.choice(_FS_REAL_STEM_POOL); tries += 1
                    new_name = f"{stem}.{ext}"
                else:
                    new_name = rng.choice(_FS_DIR_POOL)
                    tries = 0
                    while new_name in used and tries < 8:
                        new_name = rng.choice(_FS_DIR_POOL); tries += 1
                used.add(new_name)
                renamed[new_name] = _garble_fs_tree(child, rng)
            new[k] = renamed
        else:
            new[k] = _garble_fs_tree(v, rng) if isinstance(v, dict) else v
    return new


def _perturb_value(key: Optional[str], val: Any, rng) -> Any:


    if key in _PERTURB_PRESERVE_KEYS:
        return val
    if isinstance(val, bool):
        return val
    if isinstance(val, dict):
        return {k: _perturb_value(k, v, rng) for k, v in val.items()}
    if isinstance(val, list):
        return [_perturb_value(None, v, rng) for v in val]
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if key and any(t in key.lower() for t in ("id", "count", "counter", "card")):
            return val
        factor = 1.0 + rng.uniform(-0.20, 0.20)
        new = val * factor
        return int(round(new)) if isinstance(val, int) else round(new, 2)
    if isinstance(val, str):
        if _looks_garblable(val) and "." in val:
            _, _, ext = val.rpartition(".")
            return f"{rng.choice(_FS_REAL_STEM_POOL)}.{ext}"
        return val
    return val


def _perturb_config(cls: str, cfg: dict, rng) -> dict:



    if not cfg:
        return cfg
    import copy as _copy
    work = _copy.deepcopy(cfg)
    if cls == "GorillaFileSystem":
        work = _garble_fs_tree(work, rng)
    perturbed = _perturb_value(None, work, rng)
    return perturbed


def sample_harvested_config(
    class_names: List[str],
    rng,
    jsonl_path: str,
    *,
    split_ids_path: Optional[str] = None,
    perturb: bool = True,
    difficulty: str = "hard",
) -> Dict[str, Any]:



    pool = load_official_config_pool(jsonl_path, split_ids_path)
    config: Dict[str, Any] = {}
    for cls in class_names:
        candidates = pool.get(cls)
        if candidates:
            base = rng.choice(candidates)
            config[cls] = _perturb_config(cls, base, rng) if perturb else base
        else:
            fallback = sample_initial_config([cls], rng, difficulty)
            if cls in fallback:
                config[cls] = fallback[cls]
                logger.info(f"[Harvest] {cls} official pool is empty; falling back to procedural generation")
    return config


# ──────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────
_REFINE_PROMPT = """You are refining a programmatically-generated sandbox initial_config for a tool-use benchmark. The STRUCTURE (file names, directory nesting, number of stocks/orders/distractor entities, numeric ranges) is FIXED and must NOT be simplified — it is intentionally complex to test the agent.

Your ONLY job: make the CONTENT self-consistent and realistic WITHOUT removing complexity:
- File `content` strings: make them plausible for their filename/extension (a .py file looks like code, a .json file is valid JSON), but keep them short. Do NOT rename files or remove distractor files.
- Numeric fields (prices, balances): keep them in the given ranges; only fix obvious inconsistencies (e.g. ensure balance can cover at least a couple of trades). Do NOT round to clean numbers.
- Do NOT add explanatory keys, do NOT remove any directory/file/stock/order, do NOT change any name.

Return ONLY the corrected initial_config as valid JSON, same top-level keys.

Input initial_config:
```json
{CONFIG_JSON}
```
"""


def refine_config_with_llm(
    config: Dict[str, Any],
    llm_client,
    *,
    timeout_retries: int = 2,
) -> Dict[str, Any]:




    try:
        prompt = _REFINE_PROMPT.format(
            CONFIG_JSON=json.dumps(config, indent=2, ensure_ascii=False)
        )
        messages = [
            {"role": "system", "content": "You refine benchmark configs. Output only valid JSON."},
            {"role": "user", "content": prompt},
        ]
        resp = llm_client.chat(messages)
        if not resp:
            return config
        import re
        m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", resp, re.DOTALL)
        raw = m.group(1) if m else resp[resp.find("{"): resp.rfind("}") + 1]
        refined = json.loads(raw)
        if set(refined.keys()) != set(config.keys()):
            logger.warning("[ConfigGen] LLM refinement changed a top-level key; falling back to procedural config")
            return config
        for cls in config:
            if cls == "GorillaFileSystem":
                if _count_fs_nodes(refined.get(cls, {})) < _count_fs_nodes(config[cls]) * 0.8:
                    logger.warning("[ConfigGen] LLM refinement removed an FS node; falling back")
                    return config
        return refined
    except Exception as e:
        logger.warning(f"[ConfigGen] LLM refinement failed ({e}); falling back to procedural config")
        return config


def _count_fs_nodes(fs_config: Dict[str, Any]) -> int:

    def _count(contents: Dict[str, Any]) -> int:
        n = 0
        for _, node in contents.items():
            n += 1
            if isinstance(node, dict) and node.get("type") == "directory":
                n += _count(node.get("contents", {}))
        return n
    root = fs_config.get("root", {})
    if not root:
        return 0
    first = list(root.values())[0]
    return _count(first.get("contents", {})) if isinstance(first, dict) else 0
