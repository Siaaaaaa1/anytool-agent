"""
anytool_agent/client/llm_infra_retry.py
LLM infrastructure retry utilities.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import copy
import os
import time
from typing import Any, Callable, Optional, Sequence

from loguru import logger

from anytool_agent.client.llm_client import DashScopeClient, LlmException, LlmRateLimitException


def model_streak_switch_thresh() -> int:
    try:
        return max(1, int(os.environ.get("MODEL_429_SWITCH_THRESH", "3")))
    except ValueError:
        return 3


def infra_max_retries() -> int:
    for key in (
        "LLM_INFRA_MAX_RETRIES",
        "DASHSCOPE_LLM_MAX_RETRIES",
        "RERUN_LLM_CALL_RETRIES",
        "FILTER_INFRA_RETRIES",
        "RERUN_INFRA_ROLLOUT_RETRIES",
    ):
        raw = os.environ.get(key, "").strip()
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
    return 1000


def dedupe_models(models: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for m in models:
        s = str(m).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def default_model_chain(primary: str) -> list[str]:
    chain_env = os.environ.get("LLM_INFRA_MODEL_CHAIN", "").strip()
    if chain_env:
        extras = [x.strip() for x in chain_env.split(",") if x.strip()]
        return dedupe_models([primary, *extras])
    fallback = os.environ.get(
        "LLM_INFRA_FALLBACK_MODELS",
        "qwen3-max,qwen3.7-plus,qwen3-235b-a22b-instruct-2507",
    )
    extras = [x.strip() for x in fallback.split(",") if x.strip()]
    return dedupe_models([primary, *extras])


def _is_hard_llm_fail(exc: LlmException) -> bool:
    err = str(exc)
    return "model_not_found" in err or "inappropriate" in err


def chat_with_model_rotation(
    client: DashScopeClient,
    messages: list,
    *,
    primary_model: str,
    model_candidates: Optional[Sequence[str]] = None,
    base_params: Optional[dict] = None,
    on_success: Optional[Callable[[str], None]] = None,
) -> str:
    """Call client.chat with model rotation. Returns content or \"\" after global cap."""
    models = dedupe_models(list(model_candidates) if model_candidates else default_model_chain(primary_model))
    if not models:
        models = [primary_model]

    streak_thresh = model_streak_switch_thresh()
    max_total = infra_max_retries()
    base = dict(base_params or {})

    model_idx = 0
    streak = 0
    total_fails = 0

    while total_fails < max_total:
        model = models[model_idx % len(models)]
        params = dict(base)
        params["model"] = model
        msgs = copy.deepcopy(messages)

        try:
            res = client.chat(messages=msgs, **params)
            text = ""
            if res is not None:
                if hasattr(res, "content"):
                    text = str(res.content or "")
                elif isinstance(res, dict):
                    text = str(res.get("content") or "")
                else:
                    text = str(res)
            if text.strip():
                streak = 0
                if on_success:
                    on_success(model)
                return text.strip()
            total_fails += 1
            streak += 1
            logger.warning(
                f"[InfraRetry] empty model={model!r} "
                f"streak={streak}/{streak_thresh} total={total_fails}/{max_total}"
            )
        except LlmRateLimitException as e:
            # llm_client already saw MODEL_429_SWITCH_THRESH consecutive 429s — switch now.
            total_fails += 1
            prev = model
            model_idx += 1
            streak = 0
            nxt = models[model_idx % len(models)]
            logger.warning(
                f"[InfraRetry] 429 model={prev!r} {e} total={total_fails}/{max_total}"
            )
            if len(models) > 1:
                logger.info(
                    f"[InfraRetry] switch {prev!r} → {nxt!r} "
                    f"after LlmRateLimitException"
                )
            time.sleep(min(2 ** min(total_fails, 8), 30))
            continue
        except LlmException as e:
            if _is_hard_llm_fail(e):
                raise
            total_fails += 1
            streak += 1
            logger.warning(
                f"[InfraRetry] LlmException model={model!r}: {e} "
                f"streak={streak}/{streak_thresh} total={total_fails}/{max_total}"
            )
        except Exception as e:
            total_fails += 1
            streak += 1
            logger.warning(
                f"[InfraRetry] {type(e).__name__} model={model!r}: {e} "
                f"streak={streak}/{streak_thresh} total={total_fails}/{max_total}"
            )

        if streak >= streak_thresh:
            prev = model
            model_idx += 1
            streak = 0
            nxt = models[model_idx % len(models)]
            logger.info(
                f"[InfraRetry] switch {prev!r} → {nxt!r} "
                f"after {streak_thresh} consecutive infra fails"
            )

        time.sleep(min(2 ** min(total_fails, 8), 30))

    logger.error(f"[InfraRetry] exhausted {max_total} total infra failures across models")
    return ""


def make_rotating_llm_chat_fn(
    client: DashScopeClient,
    sampling_params: Optional[dict] = None,
    *,
    empty_content: str = "",
    on_success: Optional[Callable[[str], None]] = None,
) -> Callable[..., dict[str, str]]:
    """Return AgentFlow-compatible llm_chat closure with 3-streak / 1000-total policy."""

    def llm_chat(
        messages: list,
        custom_sampling_params: Optional[dict] = None,
        request_id: Optional[str] = None,
        **kwargs: Any,
    ) -> dict[str, str]:
        params: dict[str, Any] = {}
        if sampling_params:
            params.update(sampling_params)
        if custom_sampling_params:
            params.update(custom_sampling_params)
        params.update(kwargs)
        primary = str(params.get("model") or getattr(client, "model_name", "qwen3-max"))

        content = chat_with_model_rotation(
            client,
            messages,
            primary_model=primary,
            base_params=params,
            on_success=on_success,
        )
        if content:
            return {"role": "assistant", "content": content}
        return {"role": "assistant", "content": empty_content}

    return llm_chat
