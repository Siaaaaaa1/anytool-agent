"""
anytool_agent/module/task_manager/strategies/api_driven/prompts/__init__.py
Package initialization for anytool_agent/module/task_manager/strategies/api_driven/prompts.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from .intra_domain import (
    INTRA_DOMAIN_SELECTOR_PROMPT,
    parse_intra_selector,
    INTRA_DOMAIN_GENERATOR_PROMPT,
    parse_intra_generator,
    get_intra_schema,
    get_task_type_injection,
)

from .cross_domain import (
    CROSS_DOMAIN_SELECTOR_PROMPT,
    parse_cross_selector,
    CROSS_DOMAIN_GENERATOR_PROMPT,
    parse_cross_generator,
    get_cross_schema
)

from .prompt_explore import get_agent_interaction_system_prompt

from .prompt_summarize import (
    get_task_summarize_prompt,
    parse_tasks_from_response
)

from ..utils.prompt_gt_extract import (
    get_gt_extraction_prompt,
    parse_ground_truth_from_response,
    extract_successful_api_calls,
    filter_successful_steps
)