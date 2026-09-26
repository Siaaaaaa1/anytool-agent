"""
anytool_agent/module/task_manager/_aw_directives.py
AppWorld directive utilities for system prompts.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

APPWORLD_THINK_DIRECTIVE = (
    "\n\n## Reasoning requirement (per-step intention)\n"
    "Before EACH Python code block, write a first-person intention inside "
    "<thinking>...</thinking>. State what this step does and why, and where each key "
    "argument comes from (user-provided / a value quoted from a specific previous API "
    "response / computed — show the logic).\n"
    "Rules:\n"
    "- The API you mention in thinking MUST match the API in the code block. Do NOT explore "
    "alternative paths in thinking — commit to the action you will take.\n"
    "- After </thinking>, give the ```python code block."
)
