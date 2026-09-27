"""
env_service/environments/bfcl/bfcl_env.py
BFCL environment implementation.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

# -*- coding: utf-8 -*-
"""
This file is part of https://github.com/ShishirPatil/gorilla

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at
    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

# environments/bfcl_env.py
import json, os, sys, copy
from pathlib import Path
from typing import Any, Dict, List
import re
import uuid

_BFCL_ENV_DIR = Path(__file__).resolve().parent
_GORILLA_BFCL_PATH = _BFCL_ENV_DIR / "gorilla-main" / "berkeley-function-call-leaderboard"
if _GORILLA_BFCL_PATH.exists() and str(_GORILLA_BFCL_PATH) not in sys.path:
    sys.path.insert(0, str(_GORILLA_BFCL_PATH))

from env_service.base import BaseEnv
from env_service.registry import Registry
from env_service.trajectory import StateMessage, ActionMessage, ToolCall


from env_service.environments.bfcl.env_handler import EnvHandler

os.environ.setdefault("BFCL_DATA_PATH", "./bfcl_data/multiturn_data.jsonl")
os.environ.setdefault("BFCL_ANSWER_PATH", "./bfcl_eval/possible_answer")

__all__ = ["BfclEnv"]


def parse_assistant_content_to_tool_calls(msg: Dict[str, Any]) -> Dict[str, Any]:










    content = msg.get("content", "") or ""
    if not isinstance(content, str):
        content = str(content)

    tool_calls = []
    remaining_content = content
    call_id_counter = 1

    block_pattern = r'<tool_call>\s*(.*?)\s*</tool_call>'
    matches = list(re.finditer(block_pattern, content, re.DOTALL))

    #   {"name": "...", "arguments": {...}}
    #   </tool_call>
    if not matches and '<tool_call>' not in content:
        return {
            "role": "assistant",
            "content": content.strip(),
            "tool_calls": []
        }

    first_tag_pos = content.find('<tool_call>')
    if first_tag_pos == -1:
        return {
            "role": "assistant",
            "content": content.strip(),
            "tool_calls": []
        }

    tool_region = content[first_tag_pos:]
    tool_text = re.sub(r'</?tool_call>', '', tool_region)

    idx = 0
    decoder = json.JSONDecoder()
    while idx < len(tool_text):
        while idx < len(tool_text) and tool_text[idx] in ' \t\n\r,':
            idx += 1
        if idx >= len(tool_text):
            break
        try:
            data, end = decoder.raw_decode(tool_text, idx)
            idx = end
        except json.JSONDecodeError:
            idx += 1
            continue

        if not isinstance(data, dict):
            continue
        if "name" not in data or "arguments" not in data:
            continue

        func_name = data["name"]
        tool_call = {
            "id": f"{func_name}_{call_id_counter}",
            "type": "function",
            "function": {
                "name": data["name"],
                "arguments": data["arguments"]
            }
        }
        tool_calls.append(tool_call)
        call_id_counter += 1

    cleaned_content = content[:first_tag_pos].strip()
    cleaned_content = re.sub(r'\n\s*\n', '\n\n', cleaned_content).strip()

    result = {
        "role": "assistant",
        "content": cleaned_content,
        "tool_calls": tool_calls
    }

    return result

def _trim_tool_description(desc: str) -> str:
    """Trim verbose BFCL tool description prefix, keep only the actual tool description."""
    if "Tool description:" in desc:
        return desc.split("Tool description:")[-1].strip()
    return desc


def _compact_tool_json(tool: dict) -> str:
    """Serialize a tool definition keeping name, description, parameters, AND response schema."""
    desc = tool.get("description", "")
    # Keep the full description including "This tool belongs to..." class context
    compact = {
        "name": tool.get("name", ""),
        "description": desc,
        "parameters": tool.get("parameters", {}),
    }
    # Restore response schema (EnvTuning keeps it; model needs to know return format)
    if "response" in tool:
        compact["response"] = tool["response"]
    return json.dumps(compact, ensure_ascii=False, separators=(',', ':'))


def _format_new_tools_notice(new_tools: list) -> str:
    """Format a notice for newly available tools (for miss_func holdout turns)."""
    if not new_tools:
        return ""
    lines = ["\n# New Tools Available\n"]
    lines.append("The following additional functions are now available:")
    lines.append("<tools>")
    for tool in new_tools:
        lines.append(_compact_tool_json(tool))
    lines.append("</tools>")
    return "\n".join(lines)


def tools_schema_to_qwen_prompt(tools_schema):
    if not tools_schema:
        return ""

    lines = []
    # Persona + task description (aligned with EnvTuning / official BFCL)
    lines.append("You are an expert in composing functions. You are given a question and a set of possible functions. Based on the question, you will need to make one or more function/tool calls to achieve the purpose.\n")

    # Think format: defer to AE_THINK_DIRECTIVE (AppWorld-style — one source of truth at system tail).
    # Do NOT duplicate a conflicting tag example here (old `<think>` backticks caused ~47% wrong tags).
    lines.append(
        "Before each action, you must reason in a <thinking>...</thinking> block "
        "(see Reasoning requirement at the end of this message if present), then act.\n"
    )

    # Action protocol with clear tool_call format
    lines.append("After the <thinking>...</thinking> block, you will perform one of the following actions:\n")
    lines.append("1.  **If tool calls are necessary:** For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags.")
    lines.append("    Example of a function call:")
    lines.append("    <tool_call>")
    lines.append('    {"name": <function-name>, "arguments": <args-json-object>}')
    lines.append("    </tool_call>\n")
    lines.append("2.  **If no tool calls are necessary or possible:** Directly provide a user-facing response in plain text. This applies if none of the functions can be used, or if the given question lacks the parameters required by the function.\n")

    # Multi-turn behavior (EnvTuning key difference #4: clear termination)
    lines.append("At each turn, you should try your best to complete the tasks requested by the user within the current turn. Continue to output functions to call until you have fulfilled the user's request to the best of your ability. Once you have no more functions to call, the system will consider the current turn complete and proceed to the next turn or task.\n")

    # Tool list with full schema including response
    lines.append("Here is a list of functions in JSON format that you can invoke.")
    lines.append("[" + ", ".join(_compact_tool_json(tool) for tool in tools_schema) + "]")

    return "\n".join(lines)

def tool_message_to_qwen_text(tool_messages):











    if isinstance(tool_messages, dict):
        tool_messages = [tool_messages]

    if not tool_messages:
        return ""

    tool_entries = []
    for msg in tool_messages:
        if msg.get("role") != "tool":
            raise ValueError("All messages must have role 'tool'")

        content = msg.get("content", "")

        if not isinstance(content, str):
            try:
                content = json.dumps(content, ensure_ascii=False)
            except Exception:
                content = str(content)

        tool_entries.append(f'<tool_response>\n{content}\n</tool_response>')

    inner_text = "\n".join(tool_entries) + "\n"

    # Continuation hint: tells the model when it's done.
    # Use <thinking> to match system prompt and AE_THINK_DIRECTIVE (plain text, not suppressed by /no_think).
    inner_text += (
        "If you believe you have already fulfilled the user's request, please first outline "
        "your thought process in a <thinking></thinking> pair, and then give a brief plain-text summary of the "
        "result. Otherwise, you should continue to call until fulfilling user's request."
    )

    return inner_text

@Registry.register("bfcl")
class BfclEnv(BaseEnv):


    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    def __init__(
        self,
        task_id: str | None = None,
        instance_id: str | None = None,
        params: Dict[str, Any] | None = None,
    ):
        self.task_id, self.instance_id = task_id, instance_id
        self.params: Dict[str, Any] = params or {}

        self.data_path = self.params.get("data_path", os.getenv("BFCL_DATA_PATH"))
        self.answer_path = self.params.get("answer_path", os.getenv("BFCL_ANSWER_PATH"))
        self.model_name = self.params.get("model_name", "env_handler")

        # runtime
        self.test_entry: Dict[str, Any] | None = None
        self.original_test_entry: Dict[str, Any] | None = None
        self.env_handler: EnvHandler | None = None
        self.conversation_history: list[Dict[str, Any]] = []
        self.current_turn = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.tools_info = ""
        self._last_tool_names: set = set()

    # ------------------------------------------------------------------ #
    # initial_config → human-readable context
    # ------------------------------------------------------------------ #
    @staticmethod
    def _render_fs_tree(node: Dict, prefix: str = "", is_last: bool = True) -> str:
        """Render a GorillaFileSystem node as an ASCII directory tree."""
        lines = []
        contents = node.get("contents", {})
        items = list(contents.items())
        for i, (name, child) in enumerate(items):
            last = i == len(items) - 1
            connector = "└── " if last else "├── "
            if child.get("type") == "directory":
                lines.append(f"{prefix}{connector}{name}/")
                ext = "    " if last else "│   "
                lines.append(BfclEnv._render_fs_tree(child, prefix + ext, last))
            else:
                lines.append(f"{prefix}{connector}{name}")
        return "\n".join(l for l in lines if l)

    @staticmethod
    def _initial_config_to_context(
        initial_config: Dict[str, Any],
        involved_classes: List[str],
    ) -> str:
        """Convert initial_config into a concise, human-readable context block."""
        if not initial_config:
            return ""
        sections: List[str] = []

        for cls in involved_classes:
            cfg = initial_config.get(cls)
            if not cfg:
                continue

            if cls == "GorillaFileSystem":
                root = cfg.get("root", {})
                root_names = list(root.keys())
                cwd = root_names[0] if root_names else "/"
                tree = BfclEnv._render_fs_tree({"contents": root})
                sections.append(
                    f"[GorillaFileSystem]\n"
                    f"Current working directory: {cwd}/\n"
                    f"File system:\n{tree}"
                )

            elif cls == "TradingBot":
                acct = cfg.get("account_info", {})
                balance = acct.get("balance", "N/A")
                auth = cfg.get("authenticated", False)
                market = cfg.get("market_status", "unknown")
                stocks = cfg.get("stocks", {})
                stock_summary = ", ".join(
                    f"{sym} (${info.get('price', '?')})"
                    for sym, info in list(stocks.items())[:6]
                )
                orders = cfg.get("orders", {})
                order_ids = [k for k in orders if k != "order_type"]
                watchlist = cfg.get("watchlist", [])
                parts = [
                    f"[TradingBot]",
                    f"Account balance: ${balance}",
                    f"Authenticated: {auth}, Market: {market}",
                ]
                if stock_summary:
                    parts.append(f"Available stocks: {stock_summary}")
                if order_ids:
                    parts.append(f"Existing orders: {', '.join(order_ids[:5])}")
                if watchlist:
                    parts.append(f"Watchlist: {', '.join(str(w) for w in watchlist[:5])}")
                sections.append("\n".join(parts))

            elif cls == "TravelAPI":
                loc = cfg.get("current_location", "unknown")
                cards = cfg.get("credit_card_list", {})
                booked = cfg.get("booking_record", {})
                token = cfg.get("access_token", "")
                budget = cfg.get("budget_limit", "")
                first_name = cfg.get("user_first_name", "")
                last_name = cfg.get("user_last_name", "")
                parts = [f"[TravelAPI]"]
                if first_name or last_name:
                    parts.append(f"Traveler: {first_name} {last_name}".strip())
                if token:
                    parts.append(f"Access token: {token}")
                parts.append(f"Current location: {loc}")
                if budget:
                    parts.append(f"Budget limit: ${budget}")
                if cards:
                    card_ids = list(cards.keys())
                    parts.append(f"Credit cards: {', '.join(card_ids)}")
                if booked:
                    parts.append(f"Existing bookings: {len(booked)}")
                sections.append("\n".join(parts))

            elif cls == "MessageAPI":
                user = cfg.get("current_user", "unknown")
                inbox = cfg.get("inbox", [])
                parts = [
                    f"[MessageAPI]",
                    f"Current user: {user}",
                    f"Inbox messages: {len(inbox)}",
                ]
                sections.append("\n".join(parts))

            elif cls == "VehicleControlAPI":
                fuel = cfg.get("fuelLevel", "?")
                engine = cfg.get("engineState", "unknown")
                doors = cfg.get("doorStatus", {})
                door_summary = ", ".join(
                    f"{k}: {v}" for k, v in doors.items()
                ) if doors else "unknown"
                parts = [
                    f"[VehicleControlAPI]",
                    f"Fuel level: {fuel} gallons",
                    f"Engine: {engine}",
                    f"Doors: {door_summary}",
                ]
                brake = cfg.get("parkingBrakeStatus")
                if brake:
                    parts.append(f"Parking brake: {brake}")
                sections.append("\n".join(parts))

            elif cls == "TwitterAPI":
                username = cfg.get("username", "unknown")
                tweets = cfg.get("tweets", {})
                parts = [
                    f"[TwitterAPI]",
                    f"Logged in as: @{username}",
                    f"Existing tweets: {len(tweets)}",
                ]
                sections.append("\n".join(parts))

            elif cls == "TicketAPI":
                queue = cfg.get("ticket_queue", [])
                parts = [
                    f"[TicketAPI]",
                    f"Tickets in queue: {len(queue)}",
                ]
                if queue:
                    statuses = {}
                    for t in queue:
                        s = t.get("status", "unknown")
                        statuses[s] = statuses.get(s, 0) + 1
                    parts.append(
                        "Status breakdown: "
                        + ", ".join(f"{k}: {v}" for k, v in statuses.items())
                    )
                sections.append("\n".join(parts))

            elif cls == "MathAPI":
                pass

        if not sections:
            return ""
        return "# Current Environment State\n\n" + "\n\n".join(sections)

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #
    def get_init_state(self, params: Dict[str, Any] | None = None) -> Dict[str, Any]:

        self.test_entry = self._load_test_case(self.data_path, self.task_id)

        if "missed_function" in self.test_entry and "holdout_function" not in self.test_entry:
            self.test_entry["holdout_function"] = self.test_entry["missed_function"]
        if "holdout_function" not in self.test_entry:
            self.test_entry["holdout_function"] = {}

        self.original_test_entry = copy.deepcopy(self.test_entry)

        self.env_handler = EnvHandler(
            model_name=self.model_name, answer_path=Path(self.answer_path)
        )

        self.conversation_history = self.test_entry.get("question", [[]])[0].copy()
        self.current_turn = 0
        all_tools = self.test_entry.get("function", [])
        excluded = set(self.test_entry.get("excluded_function", []))
        tools = [t for t in all_tools if t.get("name") not in excluded]

        self._last_tool_names = {t.get("name", "") for t in tools}

        self.tools_info = "Available tools:\n" + "\n".join(
            f"- {t.get('name') or t.get('function', {}).get('name', 'unknown')}" for t in tools
        )

        first_query = (
            self.conversation_history[0]["content"] if self.conversation_history else ""
        )

        # add system prompt: czy-0709
        # from bfcl_eval.constants.default_prompts import DEFAULT_SYSTEM_PROMPT
        # from bfcl_eval.model_handler.utils import func_doc_language_specific_pre_processing
        # system_prompt_template = DEFAULT_SYSTEM_PROMPT
        # functions = self.original_test_entry["function"]
        # test_category = self.test_entry["id"].rsplit("_", 1)[0]
        # function_docs = func_doc_language_specific_pre_processing(functions, test_category)
        # system_prompt = system_prompt_template.format(functions=function_docs)
        tool_prompt = tools_schema_to_qwen_prompt(tools)

        # Optionally inject initial_config context (for SFT distill / teacher)
        system_content = tool_prompt
        if os.environ.get("BFCL_INCLUDE_CONTEXT", "").strip().lower() in ("1", "true", "yes"):
            ctx = self._initial_config_to_context(
                self.test_entry.get("initial_config", {}),
                self.test_entry.get("involved_classes", []),
            )
            if ctx:
                system_content = tool_prompt + "\n\n" + ctx

        return {
            "state": [
                {"role": "system", "content": system_content},
                {"role": "user", "content": first_query}
                ],
            "info": {
                "instance_id": self.instance_id,
                "task_id": self.task_id,
                "test_id": self.test_entry.get("id", "unknown"),
                "tools_count": len(tools),
                "questions_count": len(self.original_test_entry.get("question", [])),
            },
        }

    def step(
        self, action: Dict[str, Any], params: Dict[str, Any] | None = None
    ) -> Dict[str, Any]:
        # action: {'content': '<think>\n\n</think>\n\n', 'role': 'assistant', 'tool_calls': [{'id': 'chatcmpl-tool-xxx', 'function': {'arguments': '{..}', 'name': '...'}, 'type': 'function'},{...}]
        ### change by czy0712
        # action_msg = ActionMessage(**action)
        cur_turn=self.current_turn
        state_msg = self.transition(action, params=params or {}) # change by czy0712
        # state_msg: role=<Role.USER: 'user'> content='' reasoning_content='' tool_calls=[ToolCall(...)] timestamp='2025-xxx' metadata={} tool_call_id=''
        terminated = self._is_terminated(state_msg.simple_dict["content"]) # change by czy0721
        # if new query is ready to be sent but single_turn is True
        if cur_turn!=self.current_turn and (self.params.get('is_open_query',False)==True):
            # terminate the trajectory
            terminated=True
        reward = self.evaluate(params={"sparse": True}) if terminated else 0.0
        # print('state_msg.simple_dict',state_msg.simple_dict)
        return {
            "state": [state_msg.simple_dict],
            "reward": reward,
            "is_terminated": terminated,
            "info": {},
        }

    def transition(
        self, assistant_entry: Dict[str, Any], params: Dict[str, Any]
    ) -> StateMessage:

        # change by czy0712
        # action_msg: ActionMessage -> assistant_entry: Dict[str, Any]

        # assistant_entry: Dict[str, Any] = {
        #     "role": "assistant",
        #     "content": action_msg.content or "",
        # }
        # if action_msg.tool_calls:
        #     assistant_entry["tool_calls"] = [
        #         {
        #             "id": tc.id or f"call_{tc.index}",
        #             "type": "function",
        #             "function": {"name": tc.name, "arguments": tc.arguments},
        #         }
        #         for tc in action_msg.tool_calls
        #     ]

        # content to toolcalls
        assistant_entry = parse_assistant_content_to_tool_calls(assistant_entry)

        self.conversation_history.append(assistant_entry) ### change by czy0712

        if self.env_handler is None or self.original_test_entry is None:
            raise RuntimeError(
                "EnvHandler not initialised – call get_init_state() first."
            )
        env_resp = self.env_handler.interact(
            self.conversation_history, self.original_test_entry
        )
        # print('env_resp in bfcl_env.py', env_resp)

        new_tool_calls: list[ToolCall] = []
        next_msg_content = ""
        
        for idx, msg in enumerate(env_resp.get("messages", [])):
            self.conversation_history.append(msg)
            if msg["role"] == "tool":
                next_msg_content += tool_message_to_qwen_text(msg)
            elif msg["role"] == "user":
                user_content = msg.get("content", "")
                updated_tools = env_resp.get("tools")
                if updated_tools:
                    current_names = {t.get("function", t).get("name", "") for t in updated_tools}
                    new_names = current_names - self._last_tool_names
                    if new_names:
                        new_tools = [t for t in updated_tools if t.get("function", t).get("name", "") in new_names]
                        raw_new = [t.get("function", t) for t in new_tools]
                        user_content = _format_new_tools_notice(raw_new) + "\n\n" + user_content
                        self._last_tool_names = current_names
                next_msg_content = user_content
                self.current_turn += 1
            elif msg["role"] == "env":
                # two situations:
                # 1. [{"role": "env", "content": "[CONVERSATION_COMPLETED]"}]
                # 2. [{"role": "env", "content": f"[ERROR] {error_message}"}]
                next_msg_content = msg.get("content", "")
        
        return (
            StateMessage(role="user",content=next_msg_content)
             ###### changed by czy0718, without tool_role, trajectory.steps cannot be converted by tool_execution_results
        )

    def evaluate(
        self,
        messages: Dict[str, Any] | None = None,
        params: Dict[str, Any] | None = None,
    ):

        if self.env_handler is None:
            raise RuntimeError("EnvHandler not initialised – cannot evaluate.")

        test_id = self.test_entry.get("id", "unknown")
        sparse = (params or {}).get("sparse", False)

        if str(test_id).startswith("bfcl_gen_"):
            completed = self._is_terminated(
                self.conversation_history[-1]["content"] if self.conversation_history else ""
            )

            extracted_gt = self.original_test_entry.get("extracted_ground_truth")
            if not extracted_gt:
                extracted_gt = self.original_test_entry.get("expected_tool_calls")
            if extracted_gt:
                try:
                    result = self._evaluate_gen_per_turn(
                        test_id, extracted_gt, completed, sparse
                    )
                    return result
                except Exception as e:
                    print(f"[BfclEnv] per-turn evaluate failed for {test_id}: {e}")
                    import traceback; traceback.print_exc()

            accuracy = 0.0
            if sparse:
                return accuracy
            return {
                "valid": False,
                "accuracy": accuracy,
                "total_count": self.current_turn,
                "correct_count": 0,
                "test_category": "bfcl_gen_strict_no_gt_or_failed_state_check",
                "test_id": test_id,
                "completed": completed,
                "has_extracted_ground_truth": bool(extracted_gt),
            }

        conv_result = {
            "test_id": test_id,
            "messages": self.conversation_history,
            "turn_count": self.current_turn,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "completed": self._is_terminated(self.conversation_history[-1]["content"]),
            "original_test_entry": self.original_test_entry,
        }
        result = self.env_handler.evaluate(conv_result)
        return result.get("accuracy", 0.0) if sparse else result

    def get_info(
        self,
        messages: Dict[str, Any] | None = None,
        params: Dict[str, Any] | None = None,
    ) -> str:
        return self.tools_info

    def close(self):  # Ray actor cleanup hook
        self.conversation_history.clear()

    # ------------------------------------------------------------------ #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _tool_calls_to_call_strings(tool_calls: list) -> list:
        """Convert a list of OpenAI-style tool_calls to Python call strings.

        e.g., [{"function": {"name": "f", "arguments": {"x": 1}}}] -> ["f(x=1)"]
        """
        out = []
        for tc in tool_calls or []:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = fn.get("name", "")
            arguments = fn.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    arguments = {}
            if not name:
                continue
            args_str = ", ".join(f"{k}={repr(v)}" for k, v in (arguments or {}).items())
            out.append(f"{name}({args_str})")
        return out

    def _split_model_calls_by_turn(self, num_turns: int) -> list:
        """Split conversation_history into per-turn model call lists.

        Returns: list of length num_turns, each item is a list of call strings
                 executed by the model in that turn.

        Turn boundaries: a new turn starts when we see a `user` message that is
        NOT a `<tool_response>` and has non-empty content. The system message
        (index 0) is skipped.
        """
        turns: list[list[str]] = [[] for _ in range(num_turns)]
        cur_turn = -1
        for msg in self.conversation_history:
            role = msg.get("role", "")
            content = msg.get("content", "") or ""
            if role == "system":
                continue
            if role == "user":
                # Tool responses live as user-role <tool_response>... in our env; ignore
                if isinstance(content, str) and content.lstrip().startswith("<tool_response>"):
                    continue
                # A non-tool-response user message marks a new turn
                cur_turn += 1
                if cur_turn >= num_turns:
                    # Defensive: more user messages than expected turns — clip
                    cur_turn = num_turns - 1
                continue
            if role == "assistant" and 0 <= cur_turn < num_turns:
                tcs = msg.get("tool_calls", [])
                if not tcs:
                    parsed = parse_assistant_content_to_tool_calls(msg)
                    tcs = parsed.get("tool_calls", [])
                turns[cur_turn].extend(self._tool_calls_to_call_strings(tcs))
        return turns

    def _evaluate_gen_per_turn(
        self, test_id: str, extracted_gt: list, completed: bool, sparse: bool
    ):
        """Per-turn evaluation aligned with official multi_turn_checker.

        For each turn:
          1. Execute that turn's model calls (instances persist across turns
             via the same model_name, mimicking official behavior).
          2. Execute that turn's GT calls (with _ground_truth suffix).
          3. state_checker(model_instances, gt_instances) — fail-fast.
        """
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
            execute_multi_turn_func_call,
        )
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
            state_checker,
        )

        ic = self.original_test_entry.get("initial_config", {})
        inv = self.original_test_entry.get("involved_classes", [])
        long_ctx = "long_context" in test_id or "composite" in test_id

        eval_uid = uuid.uuid4().hex[:8]
        model_name = f"{test_id}_model_{eval_uid}"
        gt_model_name = f"{test_id}_gt_{eval_uid}"

        model_calls_per_turn = self._split_model_calls_by_turn(len(extracted_gt))
        gt_results_accumulator: list = []

        def _cleanup_globals():
            mn_eval = model_name + "_eval"
            gt_eval = gt_model_name + "_eval"
            to_del = [k for k in globals() if k.startswith(mn_eval) or k.startswith(gt_eval)]
            for k in to_del:
                globals().pop(k, None)

        try:
            return self._run_per_turn_checks(
                extracted_gt, model_calls_per_turn,
                ic, inv, long_ctx, model_name, gt_model_name,
                gt_results_accumulator,
                test_id, completed, sparse,
            )
        finally:
            _cleanup_globals()

    def _run_per_turn_checks(
        self, extracted_gt, model_calls_per_turn,
        ic, inv, long_ctx, model_name, gt_model_name,
        gt_results_accumulator,
        test_id, completed, sparse,
    ):
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
            execute_multi_turn_func_call,
        )
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
            state_checker,
        )

        for turn_idx, turn_gt_calls in enumerate(extracted_gt):
            turn_model_calls = model_calls_per_turn[turn_idx] if turn_idx < len(model_calls_per_turn) else []

            # 1. Execute model calls for this turn
            model_results, model_instances = execute_multi_turn_func_call(
                func_call_list=turn_model_calls,
                initial_config=copy.deepcopy(ic),
                involved_classes=inv,
                model_name=model_name,
                test_entry_id=test_id,
                long_context=long_ctx,
                is_evaL_run=True,
            )

            # 2. Execute GT calls for this turn (resolve $PREV_RESULT if needed)
            if any("$PREV_RESULT" in c for c in turn_gt_calls):
                turn_gt_results = []
                for call_str in turn_gt_calls:
                    resolved = self._resolve_prev_result_in_call(
                        call_str, gt_results_accumulator
                    )
                    one_result, gt_instances = execute_multi_turn_func_call(
                        func_call_list=[resolved],
                        initial_config=copy.deepcopy(ic),
                        involved_classes=inv,
                        model_name=gt_model_name,
                        test_entry_id=test_id,
                        long_context=long_ctx,
                        is_evaL_run=True,
                    )
                    gt_results_accumulator.append(one_result[0] if one_result else "")
            else:
                turn_gt_results, gt_instances = execute_multi_turn_func_call(
                    func_call_list=turn_gt_calls,
                    initial_config=copy.deepcopy(ic),
                    involved_classes=inv,
                    model_name=gt_model_name,
                    test_entry_id=test_id,
                    long_context=long_ctx,
                    is_evaL_run=True,
                )
                gt_results_accumulator.extend(turn_gt_results)

            # 3. If GT for this turn is non-empty but model made no calls, fail.
            if turn_gt_calls and not turn_model_calls:
                if sparse:
                    return 0.0
                return {
                    "valid": False,
                    "accuracy": 0.0,
                    "total_count": len(extracted_gt),
                    "correct_count": turn_idx,
                    "test_category": "bfcl_gen_per_turn_empty_model",
                    "test_id": test_id,
                    "completed": completed,
                    "failed_turn": turn_idx,
                }

            # 4. Skip checks for empty-GT turns (irrelevance turns)
            if not turn_gt_calls:
                continue

            # 5. state_checker — must match after every turn
            state_check_result = state_checker(model_instances, gt_instances)
            if not state_check_result.get("valid", False):
                if sparse:
                    return 0.0
                return {
                    "valid": False,
                    "accuracy": 0.0,
                    "total_count": len(extracted_gt),
                    "correct_count": turn_idx,
                    "test_category": "bfcl_gen_per_turn_state_mismatch",
                    "test_id": test_id,
                    "completed": completed,
                    "failed_turn": turn_idx,
                    "details": state_check_result.get("details"),
                }

        if sparse:
            return 1.0
        return {
            "valid": True,
            "accuracy": 1.0,
            "total_count": len(extracted_gt),
            "correct_count": len(extracted_gt),
            "test_category": "bfcl_gen_per_turn_check",
            "test_id": test_id,
            "completed": completed,
        }

    @staticmethod
    def _resolve_prev_result_in_call(call_str: str, prev_results: list) -> str:
        """Replace $PREV_RESULT in a call string with values from prior results."""
        if "$PREV_RESULT" not in call_str:
            return call_str
        import re, json as _j
        KNOWN_KEYS = ("booking_id", "order_id", "ticket_id", "zipcode",
                      "airport_code", "id", "result")
        _STATUS_WORDS = ("successfully", "has been", "updated", "created", "deleted",
                         "removed", "closed", "resolved", "sent", "posted", "added",
                         "completed", "failed", "not found", "invalid")

        def _is_status(v):
            if not isinstance(v, str):
                return False
            s = v.strip()
            return (" " in s) and any(w in s.lower() for w in _STATUS_WORDS)

        desired_key = None
        m_param = re.search(r'(\w+)\s*=\s*[\'"]?\$PREV_RESULT[\'"]?', call_str)
        if m_param and m_param.group(1) in KNOWN_KEYS:
            desired_key = m_param.group(1)

        replacement = None
        if desired_key:
            for r in reversed(prev_results):
                if not r or "Error" in r:
                    continue
                try:
                    parsed = _j.loads(r)
                    if isinstance(parsed, dict) and desired_key in parsed:
                        cand = str(parsed[desired_key])
                        if _is_status(cand):
                            continue
                        replacement = cand
                        break
                except Exception:
                    pass
        if replacement is None:
            for r in reversed(prev_results):
                if not r or "Error" in r:
                    continue
                try:
                    parsed = _j.loads(r)
                    if isinstance(parsed, dict):
                        for k in KNOWN_KEYS:
                            if k in parsed and not _is_status(str(parsed[k])):
                                replacement = str(parsed[k])
                                break
                    elif isinstance(parsed, (str, int, float)):
                        if not _is_status(str(parsed)):
                            replacement = str(parsed)
                except Exception:
                    cand = r.strip("'\"")
                    replacement = None if _is_status(cand) else cand
                if replacement:
                    break
        if replacement is None:
            return call_str
        is_numeric = False
        try:
            int(replacement); is_numeric = True
        except (ValueError, TypeError):
            try:
                float(replacement); is_numeric = True
            except (ValueError, TypeError):
                pass
        def _repl(m):
            q_open, q_close = m.group(1), m.group(2)
            if is_numeric:
                return replacement
            elif q_open:
                return f"{q_open}{replacement}{q_close or q_open}"
            return repr(replacement)
        return re.sub(r"(['\"])?\$PREV_RESULT(['\"])?", _repl, call_str)

    def _execute_gt_with_resolve(self, gt_turns, initial_config, involved_classes,
                                 test_id, long_context):
        """Execute GT calls sequentially, resolving $PREV_RESULT placeholders.

        Returns (execution_results, instances) — same interface as
        execute_multi_turn_func_call but handles dynamic IDs correctly.
        """
        from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils import (
            execute_multi_turn_func_call,
        )
        import copy as _copy
        import uuid as _uuid
        replay_tag = f"{test_id}_gt_resolve_{_uuid.uuid4().hex[:6]}"
        all_results = []
        instances = {}
        for turn_calls in gt_turns:
            for call_str in turn_calls:
                resolved = self._resolve_prev_result_in_call(call_str, all_results)
                results, instances = execute_multi_turn_func_call(
                    func_call_list=[resolved],
                    initial_config=_copy.deepcopy(initial_config),
                    involved_classes=involved_classes,
                    model_name=replay_tag,
                    test_entry_id=test_id,
                    long_context=long_context,
                    is_evaL_run=True,
                )
                all_results.append(results[0] if results else "")
        return all_results, instances

    def _is_terminated(self, env_content) -> bool:
        # return self.original_test_entry is not None and self.current_turn >= len(
        #     self.original_test_entry.get("question", [])
        # ) 
        # changed by czy0721, since current_turn is 0-based index
        return env_content == "[CONVERSATION_COMPLETED]" or (isinstance(env_content, str) and env_content.startswith("[ERROR]"))

    @staticmethod
    def _load_test_case(data_path: str, test_id: str | None) -> Dict[str, Any]:






        if test_id is None:
            raise ValueError("task_id is required")

        if str(test_id).startswith("bfcl_gen_"):
            gen_path = os.getenv("BFCL_GEN_DATA_PATH")
            if gen_path and Path(gen_path).exists():
                with open(gen_path, "r", encoding="utf-8") as f:
                    for line in f:
                        data = json.loads(line)
                        if data.get("id") == test_id:
                            return data
            raise ValueError(
                f"Generated task '{test_id}' not found in BFCL_GEN_DATA_PATH={gen_path}"
            )

        if not Path(data_path).exists():
            raise FileNotFoundError(f"BFCL data file '{data_path}' not found")

        with open(data_path, "r", encoding="utf-8") as f:
            if str(test_id).isdigit():
                idx = int(test_id)
                for line_no, line in enumerate(f):
                    if line_no == idx:
                        return json.loads(line)
                raise ValueError(f"Test case index {idx} not found in {data_path}")
            else:
                for line in f:
                    data = json.loads(line)
                    if data.get("id") == test_id:
                        return data
                raise ValueError(f"Test case id '{test_id}' not found in {data_path}")

    @staticmethod
    def get_query_list(split: str = "train", params={"category": ["multi_turn_base"]}):
        """
        Get query list from preprocessed dataset.
        
        Returns official task IDs from split_ids.json.
        When BFCL_GEN_DATA_PATH is set, also includes generated task IDs
        (all generated tasks are treated as train split).

        Args:
            split: Dataset split, 'train' or 'val'
        
        Returns:
            List of task IDs
        """
        path = os.getenv("BFCL_SPLID_ID_PATH")
        with open(path, "r", encoding="utf-8") as f:
            split_map = json.load(f)

        # Official instances live under "eval" and are not mixed into train/val.
        if split in ("eval", "test", "official"):
            return list(split_map.get("eval") or split_map.get("test") or [])

        gen_ids: List[str] = []
        gen_path = os.getenv("BFCL_GEN_DATA_PATH")
        if gen_path and Path(gen_path).exists():
            try:
                with open(gen_path, "r", encoding="utf-8") as f:
                    gen_ids = [json.loads(l)["id"] for l in f if l.strip()]
            except Exception:
                gen_ids = []

        # Hold out the tail as the synthetic validation set used for checkpoint
        # selection. Official queries are not used here.
        n_val = max(1, len(gen_ids) // 10) if len(gen_ids) >= 10 else 0
        if split == "val":
            return gen_ids[-n_val:] if n_val else []
        if split == "train":
            return gen_ids[:-n_val] if n_val else gen_ids
        return list(split_map.get(split, []))

