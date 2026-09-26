"""
anytool_agent/module/task_manager/prelude_profiles/tau2.py
Module: tau2.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# -*- coding: utf-8 -*-
"""τ²-bench prelude profile for data generation.

Mirrors the structure of appworld.py / bfcl.py prelude profiles.
Used by ApiDrivenExploreStrategy to build the system prompt for exploration.
"""
import copy
from anytool_agent.module.task_manager.env_profiles import EnvEntity, EnvEntityOpt, TaskPreference, EnvProfile


retail = EnvEntity(
    name="Retail",
    description="Online retail customer-service domain (orders, products, returns, exchanges).",
    attrs={
        "Users": "Customer accounts, addresses, and payment methods.",
        "Orders": "Pending and delivered orders with items and status.",
        "Products": "Catalog items, variants, and inventory.",
    },
    opts=[
        EnvEntityOpt("find_user", "Locate user by email or name+zip."),
        EnvEntityOpt("get_order_details", "Inspect an order's items and status."),
        EnvEntityOpt("get_product_details", "Get product info and variants."),
        EnvEntityOpt("exchange_or_return", "Exchange or return delivered items."),
        EnvEntityOpt("modify_pending_order", "Change address, items, or payment on pending orders."),
        EnvEntityOpt("cancel_pending_order", "Cancel a pending order."),
        EnvEntityOpt("transfer_to_human", "Escalate to a human agent."),
    ],
)

airline = EnvEntity(
    name="Airline",
    description="Airline customer-service domain (flights, reservations, baggage, certificates).",
    attrs={
        "Users": "Passenger profiles and details.",
        "Flights": "Flight inventory, schedules, and status.",
        "Reservations": "Bookings, passenger manifests, and baggage info.",
    },
    opts=[
        EnvEntityOpt("search_flights", "Search direct or one-stop flights."),
        EnvEntityOpt("book_reservation", "Create a new reservation."),
        EnvEntityOpt("get_reservation_details", "Inspect a reservation."),
        EnvEntityOpt("update_reservation", "Update flights, baggage, or passengers."),
        EnvEntityOpt("cancel_reservation", "Cancel a reservation when policy allows."),
        EnvEntityOpt("send_certificate", "Issue travel certificates."),
        EnvEntityOpt("transfer_to_human", "Escalate to a human agent."),
    ],
)

env_profile = EnvProfile(
    name="Tau2Customer",
    background="A customer interacting with a service agent over chat; goals involve retail orders or airline reservations.",
    task=TaskPreference(num_entities=1, num_opts=3, relation_difficulty=2),
)
env_profile.reg_entities([retail, airline])

user_profile_wo_rubric = copy.deepcopy(env_profile)
