"""
anytool_agent/module/task_manager/strategies/tau2/prompts/__init__.py
Package initialization for anytool_agent/module/task_manager/strategies/tau2/prompts.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# -*- coding: utf-8 -*-
"""tau2-bench data generation prompts.

Provides Selector→Generator two-stage prompt templates for generating
synthetic customer-service scenarios, mirroring AppWorld's intra_domain.py
architecture but adapted for tau2's conversational tool-call format.
"""
from .task_generation import (
    TAU2_SELECTOR_PROMPT,
    TAU2_GENERATOR_PROMPT,
    TAU2_SCENARIO_TYPES,
    parse_tau2_selector,
    parse_tau2_generator,
    get_tau2_task_type_injection,
    build_db_content_for_generation,
)
from .tool_schemas import (
    RETAIL_TOOLS,
    AIRLINE_TOOLS,
    get_domain_tools,
    get_tools_brief,
    get_tools_detail,
    get_domain_description,
    get_db_schema_overview,
)

__all__ = [
    "TAU2_SELECTOR_PROMPT",
    "TAU2_GENERATOR_PROMPT",
    "TAU2_SCENARIO_TYPES",
    "parse_tau2_selector",
    "parse_tau2_generator",
    "get_tau2_task_type_injection",
    "build_db_content_for_generation",
    "RETAIL_TOOLS",
    "AIRLINE_TOOLS",
    "get_domain_tools",
    "get_tools_brief",
    "get_tools_detail",
    "get_domain_description",
    "get_db_schema_overview",
]
