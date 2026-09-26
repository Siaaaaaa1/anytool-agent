"""
env_service/environments/tau2/tau2_env.py
Tau-2 environment implementation.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

# -*- coding: utf-8 -*-
"""τ²-bench (tau2-bench) adapter for env_service.

Isolated from AppWorld / BFCL. Vendors upstream under ``tau2-bench/`` and
exposes ``Tau2Env`` so ``python -m env_service.env_service --env tau2`` works.

Task IDs are encoded as ``{domain}__{local_id}`` (e.g. ``retail__0``).
Full ``reset`` / ``step`` requires a user-simulator LLM (LiteLLM); ``get_query_list``
and tool listing work offline.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from env_service.base import BaseEnv
from env_service.registry import Registry
from env_service.trajectory import ActionMessage, StateMessage

_ENV_DIR = Path(__file__).resolve().parent
_TAU2_ROOT = _ENV_DIR / "tau2-bench"
_TAU2_SRC = _TAU2_ROOT / "src"
_TAU2_DATA = _TAU2_ROOT / "data"

if _TAU2_SRC.exists() and str(_TAU2_SRC) not in sys.path:
    sys.path.insert(0, str(_TAU2_SRC))

os.environ.setdefault("TAU2_DATA_DIR", str(_TAU2_DATA))

# Domains exposed by this adapter (text half-duplex; not voice).
SUPPORTED_DOMAINS = ("retail", "airline", "mock")
DEFAULT_DOMAINS = ("retail", "airline")

# Map our env_service splits → tau2 split_tasks.json keys.
_SPLIT_ALIAS = {
    "train": "train",
    "val": "test",
    "test": "test",
    "test_normal": "test",
    "dev": "test",
    "base": "base",
}


def _ensure_tau2_imports():
    """Lazy-import tau2 so module import fails softly if deps missing."""
    from tau2.domains.airline.environment import (  # noqa: WPS433
        get_environment as airline_get_environment,
        get_tasks as airline_get_tasks,
    )
    from tau2.domains.mock.environment import (  # noqa: WPS433
        get_environment as mock_get_environment,
        get_tasks as mock_get_tasks,
    )
    from tau2.domains.retail.environment import (  # noqa: WPS433
        get_environment as retail_get_environment,
        get_tasks as retail_get_tasks,
    )

    return {
        "retail": (retail_get_environment, retail_get_tasks),
        "airline": (airline_get_environment, airline_get_tasks),
        "mock": (mock_get_environment, mock_get_tasks),
    }


def parse_task_id(task_id: str) -> Tuple[str, str]:
    """Parse ``retail__0`` → (``retail``, ``0``)."""
    if task_id is None:
        raise ValueError("task_id is required")
    tid = str(task_id).strip()
    if "__" in tid:
        domain, local = tid.split("__", 1)
    elif ":" in tid:
        domain, local = tid.split(":", 1)
    elif "/" in tid:
        domain, local = tid.split("/", 1)
    else:
        raise ValueError(
            f"Invalid tau2 task_id {tid!r}; expected '{{domain}}__{{id}}' "
            f"(domains={SUPPORTED_DOMAINS})",
        )
    domain = domain.strip().lower()
    local = local.strip()
    if domain not in SUPPORTED_DOMAINS:
        raise ValueError(
            f"Unsupported tau2 domain {domain!r}; supported={SUPPORTED_DOMAINS}",
        )
    if not local:
        raise ValueError(f"Empty local task id in {tid!r}")
    return domain, local


def make_task_id(domain: str, local_id: Any) -> str:
    return f"{domain}__{local_id}"


def _tools_to_prompt(tools: List[Any], policy: str) -> str:
    lines = [
        "You are a customer-service agent. Follow the domain policy and use tools when needed.",
        "",
        "## Domain policy",
        policy.strip(),
        "",
        "## Available tools",
        "",
    ]
    for tool in tools:
        name = getattr(tool, "name", None) or str(tool)
        schema = getattr(tool, "openai_schema", None)
        if isinstance(schema, dict) and "function" in schema:
            func = schema["function"]
            desc = func.get("description", "")
            params = func.get("parameters", {})
            props = params.get("properties", {})
            required = params.get("required", [])
            lines.append(f"### {name}")
            lines.append(desc)
            if props:
                lines.append("Parameters:")
                for pname, pinfo in props.items():
                    req_marker = " (required)" if pname in required else ""
                    ptype = pinfo.get("type", "any")
                    pdesc = pinfo.get("description", "")
                    lines.append(f"  - {pname} ({ptype}){req_marker}: {pdesc}")
            lines.append("")
        else:
            desc = getattr(tool, "_get_description", lambda: "")() or ""
            lines.append(f"- {name}: {desc}")
    lines.extend(
        [
            "## Response format",
            "Respond with either:",
            '1) a tool call JSON: {"name": "<tool_name>", "arguments": {<param_name>: <value>}}',
            "2) plain text to the user",
            "Call done() when the task is finished.",
        ]
    )
    return "\n".join(lines)


def _action_to_tau2_string(action: Dict[str, Any]) -> str:
    """Convert env_service action dict → AgentGymEnv action string."""
    if not isinstance(action, dict):
        return str(action)

    tool_calls = action.get("tool_calls") or []
    if tool_calls:
        payloads = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            name = tc.get("name") or (tc.get("function") or {}).get("name")
            raw_args = tc.get("arguments")
            if raw_args is None:
                raw_args = (tc.get("function") or {}).get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                except json.JSONDecodeError:
                    args = {"_raw": raw_args}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            if name:
                payloads.append({"name": name, "arguments": args})
        if payloads:
            # τ² upstream parse_action_string accepts a single ToolCall JSON.
            # When the model emits multiple parallel tool_calls in one step, we
            # serialise them as functional calls joined by "; " so the upstream
            # parser processes each one in turn. For a single call, keep the
            # JSON form (the canonical τ² format).
            if len(payloads) == 1:
                return json.dumps(payloads[0], ensure_ascii=False)
            # Multiple calls: use functional format (upstream handles this too)
            parts = []
            for p in payloads:
                args_str = ", ".join(f"{k}={v!r}" for k, v in p["arguments"].items())
                parts.append(f"{p['name']}({args_str})")
            return "; ".join(parts)

    content = action.get("content")
    if content is None:
        return ""
    return str(content)


def _resolve_domains(params: Optional[Dict] = None) -> Tuple[str, ...]:
    params = params or {}
    raw = params.get("domains") or params.get("domain") or os.getenv("TAU2_DOMAINS")
    if not raw:
        return DEFAULT_DOMAINS
    if isinstance(raw, str):
        parts = [
            x.strip().lower()
            for x in raw.replace(";", ",").split(",")
            if x.strip()
        ]
    elif isinstance(raw, (list, tuple)):
        parts = [str(x).strip().lower() for x in raw]
    else:
        parts = list(DEFAULT_DOMAINS)
    out = tuple(d for d in parts if d in SUPPORTED_DOMAINS)
    return out or DEFAULT_DOMAINS


@Registry.register("tau2")
class Tau2Env(BaseEnv):
    """env_service wrapper around τ²-bench AgentGymEnv (retail / airline / mock)."""

    def __init__(
        self,
        task_id: str = None,
        instance_id: str = None,
        params: Dict = None,
    ):
        self.task_id = task_id
        self.instance_id = instance_id
        self.params: Dict[str, Any] = params or {}
        self.domain: Optional[str] = None
        self.local_task_id: Optional[str] = None
        self.gym_env = None
        self.tools_info: str = ""
        self._last_reward: float = 0.0
        self._last_info: Dict[str, Any] = {}
        self._terminated: bool = False

        if self.task_id:
            self.domain, self.local_task_id = parse_task_id(self.task_id)

    def _user_llm_config(self) -> Tuple[Optional[str], Dict[str, Any]]:
        p = self.params or {}
        user_llm = (
            p.get("user_llm")
            or os.getenv("TAU2_USER_LLM")
            or os.getenv("LLM_MODEL")
            or None
        )
        args: Dict[str, Any] = {}
        if p.get("user_llm_args"):
            args.update(dict(p["user_llm_args"]))
        temp = p.get("user_temperature", os.getenv("TAU2_USER_TEMPERATURE"))
        if temp is not None and "temperature" not in args:
            args["temperature"] = float(temp)
        return user_llm, args

    def _build_gym(self):
        from tau2.gym.gym_agent import AgentGymEnv  # noqa: WPS433

        if not self.domain or self.local_task_id is None:
            self.domain, self.local_task_id = parse_task_id(self.task_id)

        max_steps = int(self.params.get("max_steps", os.getenv("TAU2_MAX_STEPS", "100")))
        solo_mode = bool(self.params.get("solo_mode", False))
        user_llm, user_llm_args = self._user_llm_config()
        kwargs: Dict[str, Any] = {
            "domain": self.domain,
            "task_id": str(self.local_task_id),
            "max_steps": max_steps,
            "solo_mode": solo_mode,
        }
        if user_llm:
            kwargs["user_llm"] = user_llm
        if user_llm_args:
            kwargs["user_llm_args"] = user_llm_args
        return AgentGymEnv(**kwargs)

    def _load_tools_and_policy(self) -> Tuple[List[Any], str]:
        loaders = _ensure_tau2_imports()
        get_env, _ = loaders[self.domain]
        env = get_env()
        return list(env.get_tools()), env.get_policy()

    def get_init_state(self, params: Dict = None) -> Dict[str, Any]:
        if params:
            self.params.update(params)
        if not self.task_id:
            raise ValueError("task_id is required for Tau2Env.get_init_state")
        self.domain, self.local_task_id = parse_task_id(self.task_id)

        tools, policy = self._load_tools_and_policy()
        self.tools_info = _tools_to_prompt(tools, policy)

        dry = bool(
            self.params.get("dry_init")
            or os.getenv("TAU2_DRY_INIT", "").strip().lower() in ("1", "true", "yes")
        )
        observation = ""
        info: Dict[str, Any] = {
            "instance_id": self.instance_id,
            "task_id": self.task_id,
            "domain": self.domain,
            "local_task_id": self.local_task_id,
            "tools_count": len(tools),
            "dry_init": dry,
        }

        if dry:
            loaders = _ensure_tau2_imports()
            _, get_tasks = loaders[self.domain]
            tasks = get_tasks("base")
            task = next(
                (t for t in tasks if str(t.id) == str(self.local_task_id)),
                None,
            )
            user_text = ""
            if task is not None:
                us = task.user_scenario
                instr = getattr(us, "instructions", None) if us is not None else None
                if instr is not None:
                    user_text = (
                        getattr(instr, "reason_for_call", None)
                        or getattr(instr, "task_instructions", None)
                        or str(instr)
                    )
            observation = user_text or f"[dry_init] tau2 task {self.task_id}"
            self._terminated = False
            self._last_reward = 0.0
        else:
            self.gym_env = self._build_gym()
            observation, gym_info = self.gym_env.reset()
            info["gym"] = {
                "has_tools": "tools" in (gym_info or {}),
                "has_policy": "policy" in (gym_info or {}),
            }
            self._terminated = False
            self._last_reward = 0.0
            self._last_info = gym_info or {}

        return {
            "state": [
                {"role": "system", "content": self.tools_info},
                {
                    "role": "user",
                    "content": observation
                    if isinstance(observation, str)
                    else str(observation),
                },
            ],
            "info": info,
        }

    def step(self, action: Dict, params: Dict = None) -> Dict[str, Any]:
        if params:
            self.params.update(params)
        if self.gym_env is None:
            if self.params.get("dry_init") or os.getenv("TAU2_DRY_INIT", "").lower() in (
                "1",
                "true",
                "yes",
            ):
                return {
                    "state": [{"role": "user", "content": "[dry_init] step skipped"}],
                    "reward": 0.0,
                    "is_terminated": True,
                    "info": {"dry_init": True},
                }
            raise RuntimeError("Tau2Env.step called before get_init_state / gym reset")

        action_payload = action if isinstance(action, dict) else {"content": action}
        action_str = _action_to_tau2_string(action_payload)
        if not action_str and isinstance(action, dict):
            try:
                msg = ActionMessage(**action)
                if msg.tool_calls:
                    action_str = _action_to_tau2_string(
                        {
                            "content": msg.content,
                            "tool_calls": [tc.simple_dict for tc in msg.tool_calls],
                        }
                    )
                else:
                    action_str = msg.content or ""
            except Exception:
                pass

        obs, reward, terminated, truncated, info = self.gym_env.step(action_str)
        self._last_reward = float(reward or 0.0)
        self._terminated = bool(terminated or truncated)
        self._last_info = info or {}

        state_message = StateMessage(
            content=obs if isinstance(obs, str) else str(obs),
            tool_calls=[],
        )
        return {
            "state": [state_message.simple_dict],
            "reward": self._last_reward if self._terminated else 0.0,
            "is_terminated": self._terminated,
            "info": {
                "truncated": truncated,
                "reward_so_far": self._last_reward,
            },
        }

    def evaluate(self, messages: Dict = None, params: Dict = None) -> float:
        """Return τ² simulation reward.

        τ² gives a terminal reward only (0 until the simulation ends). When the
        ``sparse`` flag is set (used by the ``env`` grader in anytool_agent), the
        reward is binarised to {0, 1}; otherwise the raw continuous reward in
        [0, 1] is returned.
        """
        messages = messages or {}
        params = params or {}
        sparse = bool(params.get("sparse", False))

        if self.gym_env is None:
            return 0.0

        # Always refresh reward from gym so evaluate() reflects latest state.
        try:
            reward, _reward_info = self.gym_env._get_reward()  # noqa: SLF001
            self._last_reward = float(reward or 0.0)
        except Exception:
            pass

        score = float(self._last_reward)
        if sparse:
            return 1.0 if score >= 1.0 else 0.0
        return score

    def get_info(self, messages: Dict[str, Any] = None, params: Dict[str, Any] = None):
        _ = messages, params
        return self.tools_info

    def fetch_db_data(self, app_tables: dict) -> dict:
        """τ² reward is computed via evaluate_simulation, not DB-diff.

        Provided as a no-op so the generic RemoteEnv ray actor (which hard-codes
        fetch_db_data/compute_db_diff) does not AttributeError on tau2 instances.
        """
        return {}

    def compute_db_diff(self) -> dict:
        """No-op; τ² does not expose a DB-diff interface."""
        return {}

    def close(self):
        if self.gym_env is not None:
            try:
                close = getattr(self.gym_env, "close", None)
                if callable(close):
                    close()
            except Exception:
                pass
            self.gym_env = None

    @staticmethod
    def get_query_list(split: str = "train", params: Dict[str, Any] = None):
        """Return task ids for the requested split across selected domains."""
        params = params or {}
        domains = _resolve_domains(params)
        alias = _SPLIT_ALIAS.get((split or "base").strip().lower(), split or "base")
        loaders = _ensure_tau2_imports()
        out: List[str] = []
        for domain in domains:
            _get_env, get_tasks = loaders[domain]
            try:
                tasks = get_tasks(alias)
            except ValueError:
                tasks = get_tasks("base") if domain == "mock" else []
            for task in tasks:
                out.append(make_task_id(domain, task.id))
        return out
