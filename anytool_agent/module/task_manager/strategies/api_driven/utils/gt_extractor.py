"""
anytool_agent/module/task_manager/strategies/api_driven/utils/gt_extractor.py
Module: gt_extractor.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import ast
import re
from typing import List, Dict, Any, Tuple, Optional
from loguru import logger

from anytool_agent.schema.trajectory import Trajectory
from .prompt_gt_extract import get_gt_extraction_prompt, parse_ground_truth_from_response


# =============================================================================
# =============================================================================

_LITERAL_WHITELIST_KEYWORDS = {
    "success", "failure", "true", "false", "yes", "no", "ok",
    "roommates", "roommate", "coworkers", "coworker", "manager", "friends",
    "friend", "family", "siblings", "siblings", "parents", "spouse",
    "husband", "wife", "partner", "children", "son", "daughter",
    "father", "mother", "brother", "sister", "parent", "sibling",
    "today", "yesterday", "tomorrow", "this", "last", "next",
    "morning", "afternoon", "evening", "night", "noon",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "weekend", "weekday", "weekly", "monthly", "yearly", "daily",
    "for", "from", "to", "of", "in", "on", "at", "the", "and", "or",
    "with", "without", "by", "as", "is", "are", "was", "were",
    "email", "name", "id", "title", "amount", "status", "answer", "type",
    "username", "password", "query", "filter", "sort", "asc", "desc",
    "content", "message", "subject", "sender", "recipient", "rating",
    "duration", "quantity", "rating", "description", "address", "country",
    "access_token", "access", "token",
    "page_index", "page_limit", "page",
    "account_name", "account",
    "phone_number", "phone", "number",
    "email_thread_id", "thread", "threads", "inbox", "outbox",
    "product_id", "product", "products",
    "group_id", "group", "groups",
    "note_id", "notes",
    "song_id", "song", "songs",
    "album_id", "album", "albums",
    "playlist_id", "playlist", "playlists",
    "transaction_id", "transaction", "transactions",
    "notifications_count", "notifications", "notification",
    "order_items", "orders", "order",
    "cart_items", "cart", "items", "item",
    "payment_card_id", "payment", "card", "cards",
    "draft_id", "drafts", "draft",
    "venmo_balance", "balance",
    "project_id", "project", "projects",
    "address_id", "addresses",
    "label_id", "label", "labels",
    "expense_id", "expense", "expenses",
    "section", "sections", "no_section_tasks", "tasks", "task",
    "reviews", "review", "reviewed",
    "first_name", "last_name", "full_name", "first", "full",
    "total_cost", "total", "cost",
    "exists", "pending", "completed", "deleted", "archived", "cancelled",
    "received", "returned", "verified", "enabled", "active", "closed",
    "unread", "read", "starred",
    "amazon", "gmail", "spotify", "venmo", "splitwise", "todoist",
    "phone", "simple_note", "simple", "note", "file_system", "system", "supervisor",
    "participants", "artists", "artist", "emails", "recipients",
    "sender", "receiver", "comment", "comments",
    "created_at", "sent_at", "received_at", "downloaded_at", "liked_at",
    "friends_since", "start_date", "end_date", "release_date", "date",
    "created", "updated", "updated_at", "expires", "expiry",
    "expiry_year", "expiry_month", "expiry_date",
    "year", "month", "day", "hour", "minute", "second",
    "since", "until", "before", "after",
    "follower_count", "play_count", "count", "size", "length", "limit",
    "ordered_quantity", "paid_amount", "index", "offset",
    "payment_request_id", "contact_id", "voice_message_id", "seller_id",
    "question_id", "premium_subscription_id", "deliverer_id",
    "request_id", "category_id", "conversation_id", "attachment_id",
    "subscriber_id", "follower_id", "following_id", "recipient_id",
    "sender_id", "user_id", "buyer_id", "store_id", "wishlist_id",
    "contact", "contacts", "subscriber", "follower", "following",
    "buyer", "seller", "deliverer", "owner", "creator",
    "received_money", "sent_money", "money",
    "owner_name", "display_name", "store_name",
    "song_ids", "album_ids", "playlist_ids", "product_ids",
    "unscheduled_drafts", "scheduled", "unscheduled",
    "premium", "subscription", "voice", "wishlist", "wish",
    "category", "categories", "attachment", "attachments",
    "conversation", "conversations",
    "price", "discount", "shipping", "subtotal", "tax",
    "min", "max", "average", "sum", "mean",
}

_ALLOWED_SUPERVISOR_CALLS = {
    "show_profile", "show_account_passwords", "complete_task",
    "show_active_addresses", "show_active_payment_cards",
}


def _extract_string_literals(code: str) -> List[str]:

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    literals = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            v = node.value.strip()
            if len(v) > 3:
                literals.append(v)
    return literals


def _extract_observation_values(trajectory: Trajectory, max_chars: int = 50000) -> str:

    parts = []
    total = 0
    for step in trajectory.steps:
        if step.get("role") in ("user", "tool"):
            c = step.get("content", "") or ""
            parts.append(c.lower())
            total += len(c)
            if total > max_chars:
                break
    return " ".join(parts)


def validate_ground_truth(gt_code: str, trajectory: Trajectory) -> Tuple[bool, str]:






    if not gt_code or not gt_code.strip():
        return False, "empty_gt"

    try:
        tree = ast.parse(gt_code)
    except SyntaxError as e:
        return False, f"syntax_error: {e}"

    api_calls = re.findall(r"apis\.\w+\.\w+", gt_code)
    if len(api_calls) > 15:
        return False, f"too_many_api_calls: {len(api_calls)} > 15"

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            try:
                func_str = ast.unparse(node.func) if hasattr(ast, "unparse") else ""
            except Exception:
                func_str = ""
            if "complete_task" not in func_str:
                continue
            for kw in node.keywords:
                if kw.arg != "answer":
                    continue
                if isinstance(kw.value, ast.Constant):
                    if isinstance(kw.value.value, str) and len(kw.value.value) > 0:
                        return False, f"answer_is_string_literal: {kw.value.value[:60]!r}"
                    if isinstance(kw.value.value, (int, float)):
                        return False, f"answer_is_numeric_literal: {kw.value.value}"

    for m in re.finditer(r"password\s*=\s*['\"]([^'\"]+)['\"]", gt_code):
        val = m.group(1)
        if val and not val.startswith("{") and "password" not in val.lower():
            return False, f"password_literal: {val[:30]!r}"

    obs_text = _extract_observation_values(trajectory)
    literals = _extract_string_literals(gt_code)
    leaked = []
    for lit in literals:
        lit_low = lit.lower().strip()
        if len(lit_low) <= 5:
            continue
        if lit_low.startswith(("apis.", "http", "/", "~/", "step")):
            continue
        if lit_low in _LITERAL_WHITELIST_KEYWORDS:
            continue
        lit_words = re.findall(r"[a-z]+", lit_low)
        if lit_words and all(w in _LITERAL_WHITELIST_KEYWORDS for w in lit_words):
            continue
        if re.fullmatch(r"[\d\.\-\:\s]+", lit_low):
            continue
        if lit_low in obs_text:
            leaked.append(lit_low[:40])
    if len(leaked) >= 5:
        return False, f"too_many_obs_leaks ({len(leaked)}): {leaked[:5]}"

    sup_call_counter = {}
    for m in re.finditer(r"apis\.supervisor\.(\w+)", gt_code):
        fn = m.group(1)
        sup_call_counter[fn] = sup_call_counter.get(fn, 0) + 1
    for fn in ("show_profile", "show_account_passwords"):
        if sup_call_counter.get(fn, 0) > 1:
            return False, f"duplicate_supervisor_call: {fn} x{sup_call_counter[fn]}"

    return True, "ok"


# =============================================================================
# =============================================================================

def extract_ground_truth_from_trajectory(
    trajectory: Trajectory,
    llm_client,
    max_validator_retries: int = 1,
    user_query: Optional[str] = None,
) -> str:












    if not trajectory or not trajectory.steps:
        logger.warning("Empty trajectory provided for ground truth extraction")
        return ""

    system_prompt, user_prompt = get_gt_extraction_prompt(trajectory, user_query=user_query)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    try:
        response = llm_client.chat(messages=messages)
    except Exception as e:
        logger.error(f"[GT extract] LLM call failed: {e}")
        return ""

    if hasattr(response, "content"):
        response_content = response.content
    elif isinstance(response, str):
        response_content = response
    else:
        response_content = str(response)

    gt = parse_ground_truth_from_response(response_content)
    if not gt:
        logger.warning("[GT extract] Parse failed")
        return ""

    is_valid, reason = validate_ground_truth(gt, trajectory)
    if is_valid:
        return gt
    logger.warning(f"[GT extract]  Rejected: {reason}")
    return ""


def extract_minimal_ground_truth(
    trajectory: Trajectory,
    llm_client,
    filter_successful: bool = True,
    user_query: Optional[str] = None,
) -> str:











    if not trajectory or not trajectory.steps:
        return ""

    return extract_ground_truth_from_trajectory(trajectory, llm_client, user_query=user_query)
