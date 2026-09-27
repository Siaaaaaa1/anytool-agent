"""
env_service/environments/bfcl/bfcl_dataprocess.py
BFCL data processing utilities.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
import random
import os
import sys
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional
import urllib.request

# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────

_BFCL_EVAL_AVAILABLE = False
_GORILLA_PATH = None

def _try_import_bfcl_eval():
    global _BFCL_EVAL_AVAILABLE, _GORILLA_PATH

    try:
        from bfcl_eval.utils import populate_test_cases_with_predefined_functions
        _BFCL_EVAL_AVAILABLE = True
        print("[bfcl_eval] Using installed package")
        return
    except ImportError:
        pass

    gorilla_path = os.environ.get("GORILLA_PATH")
    if not gorilla_path:
        script_dir = Path(__file__).parent
        for candidate in ["gorilla-main/berkeley-function-call-leaderboard",
                           "gorilla/berkeley-function-call-leaderboard"]:
            candidate_path = script_dir / candidate
            if candidate_path.exists():
                gorilla_path = str(candidate_path)
                break

    if gorilla_path and Path(gorilla_path).exists():
        # Remove CWD (empty string) from sys.path temporarily to avoid
        # the local bfcl_eval/ directory shadowing the package
        cwd_entries = [p for p in sys.path if p in ("", ".")]
        for c in cwd_entries:
            sys.path.remove(c)
        if gorilla_path in sys.path:
            sys.path.remove(gorilla_path)
        sys.path.insert(0, gorilla_path)
        sys.path.extend(cwd_entries)
        # Clear any stale bfcl_eval module cache
        for key in list(sys.modules.keys()):
            if "bfcl_eval" in key:
                del sys.modules[key]
        try:
            from bfcl_eval.utils import populate_test_cases_with_predefined_functions
            _BFCL_EVAL_AVAILABLE = True
            _GORILLA_PATH = gorilla_path
            print(f"[bfcl_eval] Using path injection: {gorilla_path}")
            return
        except ImportError as e:
            print(f"[bfcl_eval] Path injection failed: {e}")

    print("[bfcl_eval] Not available, will use built-in schemas")

_try_import_bfcl_eval()


# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────

HF_BASE = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"

HF_DATA_URLS = {
    "multi_turn_base": f"{HF_BASE}/BFCL_v3_multi_turn_base.json",
    "multi_turn_miss_func": f"{HF_BASE}/BFCL_v3_multi_turn_miss_func.json",
    "multi_turn_miss_param": f"{HF_BASE}/BFCL_v3_multi_turn_miss_param.json",
    "multi_turn_long_context": f"{HF_BASE}/BFCL_v3_multi_turn_long_context.json",
}

HF_ANSWER_URLS = {
    "multi_turn_base": f"{HF_BASE}/possible_answer/BFCL_v3_multi_turn_base.json",
    "multi_turn_miss_func": f"{HF_BASE}/possible_answer/BFCL_v3_multi_turn_miss_func.json",
    "multi_turn_miss_param": f"{HF_BASE}/possible_answer/BFCL_v3_multi_turn_miss_param.json",
    "multi_turn_long_context": f"{HF_BASE}/possible_answer/BFCL_v3_multi_turn_long_context.json",
}


# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────

GORILLA_FILE_SYSTEM_FUNCTIONS = [
    {"name": "ls", "description": "List directory contents.", "parameters": {"type": "dict", "properties": {"a": {"type": "boolean", "description": "Show hidden files.", "default": False}}, "required": []}},
    {"name": "cd", "description": "Change working directory.", "parameters": {"type": "dict", "properties": {"folder": {"type": "string", "description": "Target folder."}}, "required": ["folder"]}},
    {"name": "mkdir", "description": "Create directory.", "parameters": {"type": "dict", "properties": {"dir_name": {"type": "string"}}, "required": ["dir_name"]}},
    {"name": "mv", "description": "Move file/directory.", "parameters": {"type": "dict", "properties": {"source": {"type": "string"}, "destination": {"type": "string"}}, "required": ["source", "destination"]}},
    {"name": "cp", "description": "Copy file.", "parameters": {"type": "dict", "properties": {"source": {"type": "string"}, "destination": {"type": "string"}}, "required": ["source", "destination"]}},
    {"name": "rm", "description": "Remove file.", "parameters": {"type": "dict", "properties": {"file_name": {"type": "string"}}, "required": ["file_name"]}},
    {"name": "rmdir", "description": "Remove directory.", "parameters": {"type": "dict", "properties": {"dir_name": {"type": "string"}}, "required": ["dir_name"]}},
    {"name": "touch", "description": "Create empty file.", "parameters": {"type": "dict", "properties": {"file_name": {"type": "string"}}, "required": ["file_name"]}},
    {"name": "echo", "description": "Write text to file.", "parameters": {"type": "dict", "properties": {"content": {"type": "string"}, "file_name": {"type": "string"}}, "required": ["content", "file_name"]}},
    {"name": "cat", "description": "Display file contents.", "parameters": {"type": "dict", "properties": {"file_name": {"type": "string"}}, "required": ["file_name"]}},
    {"name": "tail", "description": "Show last N lines.", "parameters": {"type": "dict", "properties": {"file_name": {"type": "string"}, "lines": {"type": "integer", "default": 10}}, "required": ["file_name"]}},
    {"name": "grep", "description": "Search pattern in file.", "parameters": {"type": "dict", "properties": {"file_name": {"type": "string"}, "pattern": {"type": "string"}}, "required": ["file_name", "pattern"]}},
    {"name": "sort", "description": "Sort file lines.", "parameters": {"type": "dict", "properties": {"file_name": {"type": "string"}}, "required": ["file_name"]}},
    {"name": "diff", "description": "Show file differences.", "parameters": {"type": "dict", "properties": {"file_name1": {"type": "string"}, "file_name2": {"type": "string"}}, "required": ["file_name1", "file_name2"]}},
    {"name": "wc", "description": "Count lines/words/chars.", "parameters": {"type": "dict", "properties": {"file_name": {"type": "string"}, "mode": {"type": "string", "default": "l"}}, "required": ["file_name"]}},
    {"name": "find", "description": "Find files by name.", "parameters": {"type": "dict", "properties": {"path": {"type": "string", "default": "."}, "name": {"type": "string"}}, "required": ["name"]}},
    {"name": "du", "description": "Disk usage.", "parameters": {"type": "dict", "properties": {"human_readable": {"type": "boolean", "default": False}}, "required": []}},
    {"name": "pwd", "description": "Print working directory.", "parameters": {"type": "dict", "properties": {}, "required": []}},
]

TWITTER_API_FUNCTIONS = [
    {"name": "authenticate_twitter", "description": "Authenticate to Twitter.", "parameters": {"type": "dict", "properties": {"username": {"type": "string"}, "password": {"type": "string"}}, "required": ["username", "password"]}},
    {"name": "post_tweet", "description": "Post a tweet.", "parameters": {"type": "dict", "properties": {"content": {"type": "string"}, "tags": {"type": "array", "items": {"type": "string"}, "default": []}, "mentions": {"type": "array", "items": {"type": "string"}, "default": []}}, "required": ["content"]}},
    {"name": "retweet", "description": "Retweet a tweet.", "parameters": {"type": "dict", "properties": {"tweet_id": {"type": "integer"}}, "required": ["tweet_id"]}},
    {"name": "comment", "description": "Comment on tweet.", "parameters": {"type": "dict", "properties": {"tweet_id": {"type": "integer"}, "comment_content": {"type": "string"}}, "required": ["tweet_id", "comment_content"]}},
    {"name": "mention", "description": "Mention users in tweet.", "parameters": {"type": "dict", "properties": {"tweet_id": {"type": "integer"}, "mentioned_usernames": {"type": "array", "items": {"type": "string"}}}, "required": ["tweet_id", "mentioned_usernames"]}},
    {"name": "get_user_id", "description": "Get user ID.", "parameters": {"type": "dict", "properties": {"user": {"type": "string"}}, "required": ["user"]}},
    {"name": "follow_user", "description": "Follow a user.", "parameters": {"type": "dict", "properties": {"username_to_follow": {"type": "string"}}, "required": ["username_to_follow"]}},
    {"name": "list_all_following", "description": "List following.", "parameters": {"type": "dict", "properties": {}, "required": []}},
    {"name": "search_tweets", "description": "Search tweets by keyword.", "parameters": {"type": "dict", "properties": {"keyword": {"type": "string"}}, "required": ["keyword"]}},
]

MESSAGE_API_FUNCTIONS = [
    {"name": "message_login", "description": "Login to messaging.", "parameters": {"type": "dict", "properties": {"user_id": {"type": "string"}}, "required": ["user_id"]}},
    {"name": "send_message", "description": "Send message.", "parameters": {"type": "dict", "properties": {"receiver_id": {"type": "string"}, "message": {"type": "string"}}, "required": ["receiver_id", "message"]}},
    {"name": "view_messages_sent", "description": "View sent messages.", "parameters": {"type": "dict", "properties": {}, "required": []}},
    {"name": "get_user_id", "description": "Get user ID.", "parameters": {"type": "dict", "properties": {"user": {"type": "string"}}, "required": ["user"]}},
    {"name": "delete_message", "description": "Delete messages.", "parameters": {"type": "dict", "properties": {"receiver_id": {"type": "string"}}, "required": ["receiver_id"]}},
]

TICKET_API_FUNCTIONS = [
    {"name": "ticket_login", "description": "Login to ticketing.", "parameters": {"type": "dict", "properties": {"username": {"type": "string"}, "password": {"type": "string"}}, "required": ["username", "password"]}},
    {"name": "create_ticket", "description": "Create support ticket.", "parameters": {"type": "dict", "properties": {"title": {"type": "string"}, "description": {"type": "string"}, "priority": {"type": "integer", "default": 3}}, "required": ["title", "description"]}},
    {"name": "get_ticket", "description": "Get ticket by ID.", "parameters": {"type": "dict", "properties": {"ticket_id": {"type": "integer"}}, "required": ["ticket_id"]}},
    {"name": "close_ticket", "description": "Close ticket.", "parameters": {"type": "dict", "properties": {"ticket_id": {"type": "integer"}}, "required": ["ticket_id"]}},
    {"name": "resolve_ticket", "description": "Resolve ticket.", "parameters": {"type": "dict", "properties": {"ticket_id": {"type": "integer"}, "resolution": {"type": "string"}}, "required": ["ticket_id", "resolution"]}},
    {"name": "edit_ticket", "description": "Edit ticket fields.", "parameters": {"type": "dict", "properties": {"ticket_id": {"type": "integer"}, "updates": {"type": "dict"}}, "required": ["ticket_id", "updates"]}},
]

TRADING_BOT_FUNCTIONS = [
    {"name": "get_stock_info", "description": "Get stock info.", "parameters": {"type": "dict", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}},
    {"name": "get_available_stocks", "description": "List available stocks.", "parameters": {"type": "dict", "properties": {"sector": {"type": "string"}}, "required": []}},
    {"name": "place_order", "description": "Place buy/sell order.", "parameters": {"type": "dict", "properties": {"order_type": {"type": "string"}, "symbol": {"type": "string"}, "price": {"type": "number"}, "amount": {"type": "integer"}}, "required": ["order_type", "symbol", "price", "amount"]}},
    {"name": "cancel_order", "description": "Cancel order.", "parameters": {"type": "dict", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]}},
    {"name": "get_order_details", "description": "Get order details.", "parameters": {"type": "dict", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]}},
    {"name": "get_account_info", "description": "Get account info.", "parameters": {"type": "dict", "properties": {}, "required": []}},
    {"name": "fund_account", "description": "Add funds.", "parameters": {"type": "dict", "properties": {"amount": {"type": "number"}}, "required": ["amount"]}},
    {"name": "make_transaction", "description": "Record transaction.", "parameters": {"type": "dict", "properties": {"account_id": {"type": "integer"}, "xact_type": {"type": "string"}, "amount": {"type": "number"}}, "required": ["account_id", "xact_type", "amount"]}},
    {"name": "get_watchlist", "description": "Get watchlist.", "parameters": {"type": "dict", "properties": {}, "required": []}},
    {"name": "add_to_watchlist", "description": "Add to watchlist.", "parameters": {"type": "dict", "properties": {"stock": {"type": "string"}}, "required": ["stock"]}},
    {"name": "remove_stock_from_watchlist", "description": "Remove from watchlist.", "parameters": {"type": "dict", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}},
    {"name": "get_credit_card_balance", "description": "Get card balance.", "parameters": {"type": "dict", "properties": {"access_token": {"type": "string"}, "card_id": {"type": "integer"}}, "required": ["access_token", "card_id"]}},
    {"name": "trading_logout", "description": "Logout.", "parameters": {"type": "dict", "properties": {}, "required": []}},
    {"name": "update_market_status", "description": "Update market status.", "parameters": {"type": "dict", "properties": {"current_time_str": {"type": "string"}}, "required": ["current_time_str"]}},
]

TRAVEL_API_FUNCTIONS = [
    {"name": "authenticate_travel", "description": "Authenticate to travel API.", "parameters": {"type": "dict", "properties": {"client_id": {"type": "string"}, "client_secret": {"type": "string"}, "refresh_token": {"type": "string"}, "grant_type": {"type": "string", "default": "refresh_token"}, "user_first_name": {"type": "string"}, "user_last_name": {"type": "string"}}, "required": ["client_id", "client_secret", "refresh_token", "grant_type", "user_first_name", "user_last_name"]}},
    {"name": "get_flight_cost", "description": "Get flight cost.", "parameters": {"type": "dict", "properties": {"travel_from": {"type": "string"}, "travel_to": {"type": "string"}, "travel_date": {"type": "string"}, "travel_class": {"type": "string"}}, "required": ["travel_from", "travel_to", "travel_date", "travel_class"]}},
    {"name": "book_flight", "description": "Book flight.", "parameters": {"type": "dict", "properties": {"access_token": {"type": "string"}, "card_id": {"type": "string"}, "travel_date": {"type": "string"}, "travel_from": {"type": "string"}, "travel_to": {"type": "string"}, "travel_class": {"type": "string"}, "travel_cost": {"type": "number"}}, "required": ["access_token", "card_id", "travel_date", "travel_from", "travel_to", "travel_class", "travel_cost"]}},
    {"name": "cancel_booking", "description": "Cancel booking.", "parameters": {"type": "dict", "properties": {"access_token": {"type": "string"}, "booking_id": {"type": "string"}}, "required": ["access_token", "booking_id"]}},
    {"name": "get_nearest_airport_by_city", "description": "Get nearest airport.", "parameters": {"type": "dict", "properties": {"location": {"type": "string"}}, "required": ["location"]}},
    {"name": "list_all_airports", "description": "List airports.", "parameters": {"type": "dict", "properties": {}, "required": []}},
    {"name": "verify_traveler_information", "description": "Verify traveler info.", "parameters": {"type": "dict", "properties": {"first_name": {"type": "string"}, "last_name": {"type": "string"}, "date_of_birth": {"type": "string"}, "passport_number": {"type": "string"}}, "required": ["first_name", "last_name", "date_of_birth", "passport_number"]}},
    {"name": "purchase_insurance", "description": "Purchase insurance.", "parameters": {"type": "dict", "properties": {"access_token": {"type": "string"}, "booking_id": {"type": "string"}, "insurance_type": {"type": "string"}, "insurance_cost": {"type": "number"}, "card_id": {"type": "string"}}, "required": ["access_token", "booking_id", "insurance_type", "insurance_cost", "card_id"]}},
    {"name": "retrieve_invoice", "description": "Retrieve invoice.", "parameters": {"type": "dict", "properties": {"access_token": {"type": "string"}, "booking_id": {"type": "string"}}, "required": ["access_token", "booking_id"]}},
    {"name": "contact_customer_support", "description": "Contact support.", "parameters": {"type": "dict", "properties": {"booking_id": {"type": "string"}, "message": {"type": "string"}}, "required": ["booking_id", "message"]}},
    {"name": "estimate_distance", "description": "Estimate distance.", "parameters": {"type": "dict", "properties": {"cityA": {"type": "string"}, "cityB": {"type": "string"}}, "required": ["cityA", "cityB"]}},
]

VEHICLE_CONTROL_API_FUNCTIONS = [
    {"name": "startEngine", "description": "Start/stop engine.", "parameters": {"type": "dict", "properties": {"ignitionMode": {"type": "string"}}, "required": ["ignitionMode"]}},
    {"name": "lockDoors", "description": "Lock/unlock doors.", "parameters": {"type": "dict", "properties": {"unlock": {"type": "boolean"}, "door": {"type": "array", "items": {"type": "string"}}}, "required": ["unlock", "door"]}},
    {"name": "setHeadlights", "description": "Set headlights.", "parameters": {"type": "dict", "properties": {"mode": {"type": "string"}}, "required": ["mode"]}},
    {"name": "set_navigation", "description": "Set navigation.", "parameters": {"type": "dict", "properties": {"destination": {"type": "string"}}, "required": ["destination"]}},
    {"name": "setCruiseControl", "description": "Set cruise control.", "parameters": {"type": "dict", "properties": {"activate": {"type": "boolean"}, "speed": {"type": "number"}, "distanceToNextVehicle": {"type": "number"}}, "required": ["activate", "speed", "distanceToNextVehicle"]}},
    {"name": "pressBrakePedal", "description": "Press brake pedal.", "parameters": {"type": "dict", "properties": {"pedalPosition": {"type": "number"}}, "required": ["pedalPosition"]}},
    {"name": "activateParkingBrake", "description": "Activate parking brake.", "parameters": {"type": "dict", "properties": {"mode": {"type": "string"}}, "required": ["mode"]}},
    {"name": "displayCarStatus", "description": "Display car status.", "parameters": {"type": "dict", "properties": {"option": {"type": "string"}}, "required": ["option"]}},
    {"name": "check_tire_pressure", "description": "Check tire pressure.", "parameters": {"type": "dict", "properties": {}, "required": []}},
    {"name": "fillFuelTank", "description": "Fill fuel tank.", "parameters": {"type": "dict", "properties": {"fuelAmount": {"type": "number"}}, "required": ["fuelAmount"]}},
    {"name": "get_outside_temperature_from_google", "description": "Get outside temp.", "parameters": {"type": "dict", "properties": {}, "required": []}},
    {"name": "get_current_time", "description": "Get current time.", "parameters": {"type": "dict", "properties": {}, "required": []}},
    {"name": "estimate_drive_feasibility_by_mileage", "description": "Check drive feasibility.", "parameters": {"type": "dict", "properties": {"distance": {"type": "number"}}, "required": ["distance"]}},
    {"name": "gallon_to_liter", "description": "Gallons to liters.", "parameters": {"type": "dict", "properties": {"gallon": {"type": "number"}}, "required": ["gallon"]}},
    {"name": "liter_to_gallon", "description": "Liters to gallons.", "parameters": {"type": "dict", "properties": {"liter": {"type": "number"}}, "required": ["liter"]}},
]

MATH_API_FUNCTIONS = [
    {"name": "logarithm", "description": "Calculate log.", "parameters": {"type": "dict", "properties": {"value": {"type": "number"}, "base": {"type": "number"}, "precision": {"type": "integer", "default": 2}}, "required": ["value", "base", "precision"]}},
    {"name": "mean", "description": "Calculate mean.", "parameters": {"type": "dict", "properties": {"numbers": {"type": "array", "items": {"type": "number"}}}, "required": ["numbers"]}},
    {"name": "standard_deviation", "description": "Calculate std dev.", "parameters": {"type": "dict", "properties": {"numbers": {"type": "array", "items": {"type": "number"}}}, "required": ["numbers"]}},
    {"name": "compute_exchange_rate", "description": "Compute exchange rate.", "parameters": {"type": "dict", "properties": {"base_currency": {"type": "string"}, "target_currency": {"type": "string"}, "value": {"type": "number"}}, "required": ["base_currency", "target_currency", "value"]}},
]

BUILTIN_CLASS_FUNCTIONS: Dict[str, List[Dict]] = {
    "GorillaFileSystem": GORILLA_FILE_SYSTEM_FUNCTIONS,
    "TwitterAPI": TWITTER_API_FUNCTIONS,
    "MessageAPI": MESSAGE_API_FUNCTIONS,
    "TicketAPI": TICKET_API_FUNCTIONS,
    "TradingBot": TRADING_BOT_FUNCTIONS,
    "TravelAPI": TRAVEL_API_FUNCTIONS,
    "VehicleControlAPI": VEHICLE_CONTROL_API_FUNCTIONS,
    "MathAPI": MATH_API_FUNCTIONS,
}


# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────

def download_file(url: str, dest_path: str) -> bool:
    if os.path.exists(dest_path):
        print(f"  [skip] {os.path.basename(dest_path)}")
        return True
    print(f"  [download] {url}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        with open(dest_path, "wb") as f:
            f.write(data)
        print(f"  [ok] {os.path.basename(dest_path)}")
        return True
    except Exception as e:
        print(f"  [error] {e}")
        return False


def load_jsonl(path: str) -> List[Dict]:
    result = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                result.append(json.loads(line))
    return result


def get_functions_builtin(involved_classes: List[str]) -> List[Dict]:
    functions = []
    for cls in involved_classes:
        if cls in BUILTIN_CLASS_FUNCTIONS:
            functions.extend(BUILTIN_CLASS_FUNCTIONS[cls])
        else:
            print(f"  [warn] unknown class (builtin): {cls}")
    return functions


def preprocess_entries_official(entries: List[Dict]) -> List[Dict]:
    """Use bfcl_eval's populate_test_cases_with_predefined_functions."""
    from bfcl_eval.utils import populate_test_cases_with_predefined_functions
    return populate_test_cases_with_predefined_functions(entries)


def preprocess_entries_builtin(entries: List[Dict]) -> List[Dict]:
    """Fallback: use built-in schemas."""
    processed = []
    for entry in entries:
        new_entry = dict(entry)
        new_entry["function"] = get_functions_builtin(entry.get("involved_classes", []))
        if "holdout_function" not in new_entry:
            new_entry["holdout_function"] = {}
        processed.append(new_entry)
    return processed


def preprocess_entries(entries: List[Dict]) -> List[Dict]:
    if _BFCL_EVAL_AVAILABLE:
        return preprocess_entries_official(entries)
    else:
        return preprocess_entries_builtin(entries)


# ─────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────

def bfcl_task_preprocess(
    test_categories: Optional[List[str]] = None,
    train_ratio: float = 0.8,
    random_seed: int = 42,
    output_dir: str = "",
    enable_shuffle: bool = False,
) -> Dict:
    if test_categories is None:
        test_categories = ["multi_turn_base"]

    script_dir = Path(__file__).parent
    bfcl_data_dir = script_dir / "bfcl_data"
    answer_dir = script_dir / "bfcl_eval" / "possible_answer"
    bfcl_data_dir.mkdir(parents=True, exist_ok=True)
    answer_dir.mkdir(parents=True, exist_ok=True)

    random.seed(random_seed)
    all_processed = []

    for category in test_categories:
        print(f"\n[{category}]")

        # ── Try gorilla repo first, then HuggingFace ──
        raw_path = None

        # Gorilla v4 data
        if _GORILLA_PATH:
            gorilla_data = Path(_GORILLA_PATH) / "bfcl_eval" / "data" / f"BFCL_v4_{category}.json"
            if gorilla_data.exists():
                raw_path = gorilla_data
                print(f"  Using gorilla v4 data: {gorilla_data.name}")

        # Local cache (previously downloaded)
        if raw_path is None:
            cached = bfcl_data_dir / f"BFCL_v4_{category}.json"
            if cached.exists():
                raw_path = cached
                print(f"  Using cached v4 data: {cached.name}")

        # HuggingFace v3 data
        if raw_path is None:
            hf_path = bfcl_data_dir / f"BFCL_v3_{category}_raw.json"
            if category in HF_DATA_URLS:
                ok = download_file(HF_DATA_URLS[category], str(hf_path))
                if ok:
                    raw_path = hf_path

        if raw_path is None:
            print(f"  [error] Cannot find data for {category}")
            continue

        entries = load_jsonl(str(raw_path))
        print(f"  Loaded {len(entries)} raw entries")

        processed = preprocess_entries(entries)
        fn_count = len(processed[0]["function"]) if processed else 0
        print(f"  Processed: {len(processed)} entries, ~{fn_count} functions/entry")
        all_processed.extend(processed)

        # ── Copy possible_answer ──
        ans_dst_v4 = answer_dir / f"BFCL_v4_{category}.json"
        if not ans_dst_v4.exists():
            if _GORILLA_PATH:
                ans_src = Path(_GORILLA_PATH) / "bfcl_eval" / "data" / "possible_answer" / f"BFCL_v4_{category}.json"
                if ans_src.exists():
                    shutil.copy2(str(ans_src), str(ans_dst_v4))
                    print(f"  Copied possible_answer from gorilla: {ans_dst_v4.name}")
            if not ans_dst_v4.exists() and category in HF_ANSWER_URLS:
                ans_dst_v3 = answer_dir / f"BFCL_v3_{category}.json"
                ok = download_file(HF_ANSWER_URLS[category], str(ans_dst_v3))
                if ok and not ans_dst_v4.exists():
                    shutil.copy2(str(ans_dst_v3), str(ans_dst_v4))

    if not all_processed:
        print("[error] No data processed")
        return {"train": [], "val": []}

    print(f"\nTotal: {len(all_processed)} entries")

    # Stratified split: maintain category proportions in train/val
    from collections import defaultdict
    by_category = defaultdict(list)
    for entry in all_processed:
        cat = entry["id"].rsplit("_", 1)[0]
        by_category[cat].append(entry)

    train_cases, val_cases = [], []
    for cat in sorted(by_category.keys()):
        entries = by_category[cat]
        if enable_shuffle:
            random.shuffle(entries)
        n_train = int(len(entries) * train_ratio)
        train_cases.extend(entries[:n_train])
        val_cases.extend(entries[n_train:])
        print(f"  {cat}: {n_train} train / {len(entries) - n_train} val")

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        categories_str = "_".join(test_categories)

        full_jsonl = out_path / f"{categories_str}_processed.jsonl"
        with open(full_jsonl, "w", encoding="utf-8") as f:
            for case in all_processed:
                f.write(json.dumps(case, ensure_ascii=False) + "\n")
        print(f"[saved] {full_jsonl.name} ({full_jsonl.stat().st_size//1024} KB)")

        # Official multi-turn instances are evaluation-only (paper Appendix B.3).
        # train/val stay empty here; synthesized tasks fill them at runtime.
        official_ids = [c["id"] for c in all_processed]
        split_ids = {
            "train": [],
            "val": [],
            "eval": official_ids,
        }
        split_path = out_path / f"{categories_str}_split_ids.json"
        with open(split_path, "w", encoding="utf-8") as f:
            json.dump(split_ids, f, ensure_ascii=False, indent=2)
        print(
            f"[saved] {split_path.name} "
            f"(eval={len(split_ids['eval'])}, train/val left for synthesized tasks)"
        )

    return {"train": train_cases, "val": val_cases}


if __name__ == "__main__":
    script_dir = Path(__file__).parent
    categories = [
        c.strip()
        for c in os.environ.get(
            "BFCL_CATEGORY_LIST",
            "multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context",
        ).split(",")
        if c.strip()
    ]
    train_ratio = float(os.environ.get("BFCL_TRAIN_RATIO", "0.8"))

    print("=== BFCL Data Preprocessing ===")
    print(f"bfcl_eval available: {_BFCL_EVAL_AVAILABLE}")
    print(f"categories: {categories}")
    print(f"train_ratio: {train_ratio}")
    print()

    result = bfcl_task_preprocess(
        test_categories=categories,
        train_ratio=train_ratio,
        output_dir=str(script_dir / "bfcl_data"),
    )

    print("\n=== Done ===")
    if result["train"]:
        s = result["train"][0]
        print(f"Sample: {s['id']} | classes={s['involved_classes']} | functions={len(s['function'])} | turns={len(s['question'])}")
        if s.get("excluded_function"):
            print(f"  excluded_function: {s['excluded_function']}")
