"""
anytool_agent/module/task_manager/strategies/bfcl/gt_extractor.py
Ground truth extractor for BFCL tasks.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import re
import json
from typing import List, Optional

from loguru import logger


def _tool_call_to_str(tool_call: dict) -> Optional[str]:






    fn = tool_call.get("function", {})
    name = fn.get("name", "")
    if not name:
        return None

    arguments = fn.get("arguments", {})
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            arguments = {}

    args_str = ", ".join(f"{k}={repr(v)}" for k, v in arguments.items())
    return f"{name}({args_str})"


def _parse_tool_calls_from_content(content: str) -> List[str]:







    calls = []
    block_pattern = r'<tool_call>\s*(.*?)\s*</tool_call>'
    for match in re.finditer(block_pattern, content, re.DOTALL):
        block = match.group(1).strip()
        idx = 0
        while idx < len(block):
            while idx < len(block) and block[idx] in ' \t\n\r,':
                idx += 1
            if idx >= len(block):
                break
            try:
                data, end = json.JSONDecoder().raw_decode(block, idx)
                idx = end
            except json.JSONDecodeError:
                break
            if not isinstance(data, dict):
                continue
            name = data.get("name", "")
            arguments = data.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    arguments = {}
            if name:
                args_str = ", ".join(f"{k}={repr(v)}" for k, v in arguments.items())
                calls.append(f"{name}({args_str})")
    return calls


def _is_tool_response_message(msg: dict) -> bool:

    content = msg.get("content", "")
    if not isinstance(content, str):
        return False
    stripped = content.strip()
    return (
        stripped.startswith("<tool_response>")
        or stripped == "[CONVERSATION_COMPLETED]"
        or stripped.startswith("[ERROR]")
    )


def extract_bfcl_gt_from_history(conversation_history: List[dict]) -> List[List[str]]:
















    gt_turns = []
    current_turn_calls = []
    past_first_user = False

    for msg in conversation_history:
        role = msg.get("role", "")
        content = msg.get("content", "") or ""

        if role == "system":
            continue

        if role == "user":
            if _is_tool_response_message(msg):
                continue
            if not past_first_user:
                past_first_user = True
            else:
                if current_turn_calls:
                    gt_turns.append(current_turn_calls)
                current_turn_calls = []

        elif role == "assistant":
            tool_calls = msg.get("tool_calls", [])
            for tc in tool_calls:
                call_str = _tool_call_to_str(tc)
                if call_str:
                    current_turn_calls.append(call_str)

            if not tool_calls and content:
                calls_from_content = _parse_tool_calls_from_content(content)
                current_turn_calls.extend(calls_from_content)

    if current_turn_calls:
        gt_turns.append(current_turn_calls)

    return gt_turns


def extract_bfcl_gt_from_trajectory(trajectory) -> List[List[str]]:









    if not trajectory or not trajectory.steps:
        logger.warning("[BFCLGTExtractor] Empty trajectory, cannot extract GT")
        return []

    history = []
    for step in trajectory.steps:
        if hasattr(step, "observation") and step.observation:
            obs = step.observation
            if isinstance(obs, str):
                history.append({"role": "user", "content": obs})
            elif isinstance(obs, dict):
                history.append(obs)

        if hasattr(step, "action") and step.action:
            action = step.action
            if isinstance(action, str):
                history.append({"role": "assistant", "content": action})
            elif isinstance(action, dict):
                history.append(action)

    if not history:
        logger.warning("[BFCLGTExtractor] Could not reconstruct history from trajectory steps")
        return []

    gt = extract_bfcl_gt_from_history(history)
    logger.info(f"[BFCLGTExtractor] Extracted {len(gt)} turns of GT")
    return gt
