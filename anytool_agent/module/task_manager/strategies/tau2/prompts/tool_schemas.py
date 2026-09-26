"""
anytool_agent/module/task_manager/strategies/tau2/prompts/tool_schemas.py
Module: tool_schemas.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# -*- coding: utf-8 -*-
"""tau2-bench tool schemas for prompt injection.

Provides structured tool documentation (name, params, description) for the
retail and airline domains, used by the Selector and Generator prompts.

Mirrors AppWorld's _get_enhanced_context which provides API docs to the LLM.
"""
from typing import Dict, List, Tuple


# ════════════════════════════════════════════════════════════════════════════
# Retail Tools (16 tools)
# ════════════════════════════════════════════════════════════════════════════

RETAIL_TOOLS = {
    "calculate": {
        "params": ["expression"],
        "type": "generic",
        "description": "Calculate the result of a mathematical expression. "
                       "Args: expression (str): math expression like '2 + 2'.",
    },
    "cancel_pending_order": {
        "params": ["order_id", "reason"],
        "type": "write",
        "description": "Cancel a pending order. If already processed/delivered, cannot cancel. "
                       "Agent must explain and get user confirmation. "
                       "Args: order_id (str): like '#W0000000'. reason (str): 'no longer needed' or 'ordered by mistake'.",
    },
    "exchange_delivered_order_items": {
        "params": ["order_id", "item_ids", "new_item_ids", "payment_method_id"],
        "type": "write",
        "description": "Exchange items in a delivered order to new items of the same product type. "
                       "Args: order_id, item_ids (list), new_item_ids (list), payment_method_id.",
    },
    "find_user_id_by_name_zip": {
        "params": ["first_name", "last_name", "zip"],
        "type": "read",
        "description": "Find user id by first name, last name, and zip code. "
                       "Args: first_name, last_name, zip.",
    },
    "find_user_id_by_email": {
        "params": ["email"],
        "type": "read",
        "description": "Find user id by email. Args: email (str).",
    },
    "get_order_details": {
        "params": ["order_id"],
        "type": "read",
        "description": "Get the status and details of an order. Args: order_id (str): like '#W0000000'.",
    },
    "get_product_details": {
        "params": ["product_id"],
        "type": "read",
        "description": "Get the inventory details of a product. Args: product_id (str).",
    },
    "get_item_details": {
        "params": ["item_id"],
        "type": "read",
        "description": "Get the inventory details of an item. Args: item_id (str).",
    },
    "get_user_details": {
        "params": ["user_id"],
        "type": "read",
        "description": "Get the details of a user, including their orders. Args: user_id (str).",
    },
    "list_all_product_types": {
        "params": [],
        "type": "read",
        "description": "List the name and product id of all product types. No args.",
    },
    "modify_pending_order_address": {
        "params": ["order_id", "address1", "address2", "city", "state", "country", "zip"],
        "type": "write",
        "description": "Modify the shipping address of a pending order. "
                       "Agent must explain and get user confirmation. "
                       "Args: order_id, address1, address2, city, state, country, zip.",
    },
    "modify_pending_order_items": {
        "params": ["order_id", "item_ids", "new_item_ids", "payment_method_id"],
        "type": "write",
        "description": "Modify items in a pending order to new items of the same product type. "
                       "Can only be called once per order. Agent must explain and get confirmation. "
                       "Args: order_id, item_ids (list), new_item_ids (list), payment_method_id.",
    },
    "modify_pending_order_payment": {
        "params": ["order_id", "payment_method_id"],
        "type": "write",
        "description": "Modify the payment method of a pending order. "
                       "Agent must explain and get user confirmation. "
                       "Args: order_id, payment_method_id.",
    },
    "modify_user_address": {
        "params": ["user_id", "address1", "address2", "city", "state", "country", "zip"],
        "type": "write",
        "description": "Modify the default address of a user. "
                       "Agent must explain and get user confirmation. "
                       "Args: user_id, address1, address2, city, state, country, zip.",
    },
    "return_delivered_order_items": {
        "params": ["order_id", "item_ids", "payment_method_id"],
        "type": "write",
        "description": "Return some items of a delivered order. "
                       "Args: order_id, item_ids (list), payment_method_id.",
    },
    "transfer_to_human_agents": {
        "params": ["summary"],
        "type": "generic",
        "description": "Transfer the user to a human agent, with a summary. Args: summary (str).",
    },
}

# ════════════════════════════════════════════════════════════════════════════
# Airline Tools (14 tools)
# ════════════════════════════════════════════════════════════════════════════

AIRLINE_TOOLS = {
    "book_reservation": {
        "params": ["user_id", "origin", "destination", "flight_type", "cabin", "flights",
                   "passengers", "payment_methods", "total_baggages", "nonfree_baggages", "insurance"],
        "type": "write",
        "description": "Book a flight reservation. Collects user_id, trip type, origin, destination, "
                       "cabin class, flights, passengers, payment methods, baggage, insurance. "
                       "Agent must explain details and get user confirmation.",
    },
    "calculate": {
        "params": ["expression"],
        "type": "generic",
        "description": "Calculate the result of a mathematical expression. Args: expression (str).",
    },
    "cancel_reservation": {
        "params": ["reservation_id"],
        "type": "write",
        "description": "Cancel the whole reservation. Only allowed within 24 hours of booking. "
                       "Args: reservation_id (str).",
    },
    "get_reservation_details": {
        "params": ["reservation_id"],
        "type": "read",
        "description": "Get the details of a reservation. Args: reservation_id (str).",
    },
    "get_user_details": {
        "params": ["user_id"],
        "type": "read",
        "description": "Get the details of a user, including their reservations. Args: user_id (str).",
    },
    "list_all_airports": {
        "params": [],
        "type": "read",
        "description": "Returns a list of all available airports. No args.",
    },
    "search_direct_flight": {
        "params": ["origin", "destination", "date"],
        "type": "read",
        "description": "Search for direct flights between two cities on a specific date. "
                       "Args: origin, destination, date.",
    },
    "search_onestop_flight": {
        "params": ["origin", "destination", "date"],
        "type": "read",
        "description": "Search for one-stop flights between two cities on a specific date. "
                       "Args: origin, destination, date.",
    },
    "send_certificate": {
        "params": ["user_id", "amount"],
        "type": "write",
        "description": "Send a travel certificate to a user. Only for compensation/escalation. "
                       "Args: user_id, amount (int).",
    },
    "transfer_to_human_agents": {
        "params": ["summary"],
        "type": "generic",
        "description": "Transfer the user to a human agent, with a summary. Args: summary (str).",
    },
    "update_reservation_baggages": {
        "params": ["reservation_id", "total_baggages", "nonfree_baggages", "payment_id"],
        "type": "write",
        "description": "Update the baggage information of a reservation. "
                       "Agent must explain and get confirmation. "
                       "Args: reservation_id, total_baggages, nonfree_baggages, payment_id.",
    },
    "update_reservation_flights": {
        "params": ["reservation_id", "cabin", "flights", "payment_id"],
        "type": "write",
        "description": "Update the flight information of a reservation. "
                       "Agent must explain and get confirmation. "
                       "Args: reservation_id, cabin, flights, payment_id.",
    },
    "update_reservation_passengers": {
        "params": ["reservation_id", "passengers"],
        "type": "write",
        "description": "Update the passenger information of a reservation. "
                       "Agent must explain and get confirmation. "
                       "Args: reservation_id, passengers.",
    },
    "get_flight_status": {
        "params": ["flight_number", "date"],
        "type": "read",
        "description": "Get the status of a flight. Args: flight_number, date.",
    },
}


def get_domain_tools(domain: str) -> Dict:
    """Return the tools dict for the given domain."""
    if domain.lower() == "retail":
        return RETAIL_TOOLS
    elif domain.lower() == "airline":
        return AIRLINE_TOOLS
    return {}


def get_tools_brief(domain: str) -> str:
    """Return a brief overview of all tools in the domain for prompt injection."""
    tools = get_domain_tools(domain)
    lines = []
    for name, info in tools.items():
        params_str = ", ".join(info["params"]) if info["params"] else "(no params)"
        lines.append(f"- **{name}** ({info['type']}): {params_str} — {info['description'][:120]}")
    return "\n".join(lines)


def get_tools_detail(domain: str, selected_tools: List[str]) -> str:
    """Return detailed documentation for selected tools for prompt injection."""
    tools = get_domain_tools(domain)
    lines = []
    for name in selected_tools:
        info = tools.get(name)
        if not info:
            lines.append(f"- {name}: [tool not found in schema]")
            continue
        params_str = ", ".join(info["params"]) if info["params"] else "(no params)"
        lines.append(f"- **{name}** ({info['type']}): params=[{params_str}]")
        lines.append(f"  {info['description']}")
    return "\n".join(lines)


def get_domain_description(domain: str) -> str:
    """Return domain description for prompt injection."""
    if domain.lower() == "retail":
        return (
            "Online retail customer-service domain. Customers call to manage orders "
            "(cancel, modify, return, exchange delivered items), modify addresses, "
            "and get product/order/user information. 16 tools available."
        )
    elif domain.lower() == "airline":
        return (
            "Airline customer-service domain. Customers call to book, modify, or cancel "
            "flight reservations, handle baggage updates, passenger info changes, and "
            "compensation certificates. 14 tools available."
        )
    return ""


def get_db_schema_overview(domain: str) -> str:
    """Return a DB schema overview for prompt injection."""
    if domain.lower() == "retail":
        return (
            "Database tables:\n"
            "- users (500): user_id, name, email, address, payment_methods, orders\n"
            "- orders (1000): order_id, user_id, address, items, status (pending/processed/delivered/cancelled), "
            "payment_history\n"
            "- products (50): product_id, name, variants (each with item_id, options, available, price)"
        )
    elif domain.lower() == "airline":
        return (
            "Database tables:\n"
            "- users (500): user_id, name, email, address, payment_methods, membership_level (regular/silver/gold), "
            "reservations\n"
            "- reservations (2000): reservation_id, user_id, trip_type, flights, passengers, payment_methods, "
            "baggages, insurance\n"
            "- flights (300): flight_number, origin, destination, scheduled times, available seats & prices per cabin"
        )
    return ""
