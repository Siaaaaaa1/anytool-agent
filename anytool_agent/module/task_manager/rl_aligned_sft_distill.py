"""
anytool_agent/module/task_manager/rl_aligned_sft_distill.py
RL-aligned SFT distillation for trajectory data.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, List, Optional

from loguru import logger
from omegaconf import DictConfig, OmegaConf

from anytool_agent.module.agent_flow.agent_flow import AgentFlow
from anytool_agent.module.env_manager.env_worker import EnvWorker, TrajExpConfig
from anytool_agent.module.task_manager.rewards import grader_manager
import anytool_agent.module.task_manager.rewards.integrated_reward
import anytool_agent.module.task_manager.rewards.integrated_reward_gt  # noqa: F401
import anytool_agent.module.task_manager.rewards.bfcl_reward_calculator  # noqa: F401
import anytool_agent.module.task_manager.rewards.bfcl_integrated_reward_gt  # noqa: F401
from anytool_agent.module.task_manager.sft_trajectory_save import (
    append_distill_sft_trajectory,
    distill_objective_key,
    init_distill_done_keys_cache,
)
from anytool_agent.client.llm_client import LlmRateLimitException
from anytool_agent.client.llm_infra_retry import (
    infra_max_retries,
    model_streak_switch_thresh,
)
from anytool_agent.module.task_manager.strategies import TaskExploreStrategy
from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.schema.trajectory import Trajectory

_DISTILL_SCORE_FLOOR = 0.85

# ---------------------------------------------------------------------------
#
#
#
#
# ---------------------------------------------------------------------------
_SFT_DIRECTIVE_THINK: bool = os.environ.get(
    "SFT_DIRECTIVE_THINK", ""
).strip().lower() in ("1", "true", "yes")

from anytool_agent.module.task_manager._aw_directives import APPWORLD_THINK_DIRECTIVE as _APPWORLD_THINK_DIRECTIVE


def _inject_aw_directive(messages: list) -> list:


    if not messages:
        return messages
    out = [dict(m) for m in messages]
    directive = _APPWORLD_THINK_DIRECTIVE
    for m in out:
        if m.get("role") == "system":
            base = str(m.get("content", ""))
            if "Reasoning requirement" not in base:
                m["content"] = base + directive
            return out
    out.insert(0, {"role": "system", "content": directive.strip()})
    return out

# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
def _pattern_distill_enabled() -> bool:
    v = os.environ.get("ENABLE_PATTERN_DISTILL", "").strip().lower()
    return v in ("1", "true", "yes", "on")

_PATTERN_SCORE_FLOOR = float(os.environ.get("PATTERN_DISTILL_FLOOR", "0.5"))


def _resolve_traj_messages(traj) -> list:

    msgs = getattr(traj, "messages", None) or getattr(traj, "trajectory", None)
    if not msgs:
        steps = getattr(traj, "steps", None)
        if steps is not None:
            msgs = steps
    if not msgs:
        full_context = getattr(traj, "full_context", None)
        to_role_content = getattr(traj, "to_role_content", None)
        if full_context and callable(to_role_content):
            try:
                msgs = to_role_content(full_context)
            except Exception:
                msgs = None
    return list(msgs or [])


def _traj_messages_text(traj) -> tuple[str, str]:

    msgs = _resolve_traj_messages(traj)
    asst, obs = [], []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        content = str(m.get("content", "") or m.get("observation", "") or m.get("action", ""))
        if role == "assistant":
            asst.append(content)
        else:
            obs.append(content)
    return "\n".join(asst), "\n".join(obs)


def _has_natural_robust_pattern(traj) -> tuple[bool, str]:


    import re as _re
    full_a, full_o = _traj_messages_text(traj)
    if ("Execution failed" in full_o or "status code is 422" in full_o):
        tail = full_o[len(full_o) * 2 // 3:]
        if "Execution failed" not in tail and "status code is 422" not in tail:
            return True, "recover"
    if (_re.search(r"while\s+(True|\w+)", full_a) and
            _re.search(r"page_index\s*=\s*\w+", full_a) and
            _re.search(r"(if\s+not\s+\w+|len\(\w+\)\s*==\s*0).*?break", full_a, _re.S)):
        return True, "paging"
    if any(int(x) >= 3 for x in _re.findall(r"page_index\s*=\s*(\d+)", full_a)):
        return True, "deep_iter"
    return False, ""


def is_sft_distill_enabled() -> bool:
    v = os.environ.get("ENABLE_SFT_DISTILL", "").strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    flag_path = os.path.join(os.environ.get("GEN_OUTPUT_DIR", ""), ".enable_sft_distill")
    return os.path.exists(flag_path)


def _resolve_llm_client(strategy: TaskExploreStrategy) -> Any:
    for attr in ("explore_client", "llm_client"):
        client = getattr(strategy, attr, None)
        if client is not None:
            return client
    return strategy.llm_client_explore


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
import threading as _threading

_EMPTY_STREAK: dict = {}
_EMPTY_STREAK_LOCK = _threading.Lock()


def _empty_demote_threshold() -> int:
    try:
        return max(1, int(os.environ.get("SFT_DISTILL_EMPTY_DEMOTE_THRESHOLD", "5")))
    except ValueError:
        return 5


def _model_chain() -> List[str]:
    chain_env = os.environ.get("SFT_DISTILL_MODEL_CHAIN", "").strip()
    if chain_env:
        chain = [m.strip() for m in chain_env.split(",") if m.strip()]
    else:
        chain = [os.environ.get("SFT_DISTILL_MODEL", "qwen3-max")]
    seen = set()
    out = []
    for m in chain:
        if m not in seen:
            seen.add(m)
            out.append(m)
    return out


def _live_model_chain() -> List[str]:

    chain = _model_chain()
    threshold = _empty_demote_threshold()
    with _EMPTY_STREAK_LOCK:
        demoted = {m for m in chain if _EMPTY_STREAK.get(m, 0) >= threshold}
    if not demoted:
        return chain
    healthy = [m for m in chain if m not in demoted]
    tail = [m for m in chain if m in demoted]
    return healthy + tail


def _note_empty(model: str) -> None:

    threshold = _empty_demote_threshold()
    with _EMPTY_STREAK_LOCK:
        _EMPTY_STREAK[model] = _EMPTY_STREAK.get(model, 0) + 1
        streak = _EMPTY_STREAK[model]
    if streak == threshold:
        logger.warning(
            f"[SFT-Distill] ️ teacher model {model!r} returned empty {streak} times consecutively, "
            f"temporarily deprioritized to the end of the queue (still usable; priority restores after a non-empty result)"
        )


def _note_nonempty(model: str) -> None:

    with _EMPTY_STREAK_LOCK:
        if _EMPTY_STREAK.get(model, 0):
            _EMPTY_STREAK[model] = 0


_INFRA_PLACEHOLDER_MARKERS = (
    "error generating response",
    "i apologize, but i encountered an error",
    "i could not generate a valid response",
    "i could not generate",
)


def _is_infra_placeholder_text(text: str) -> bool:

    t = (text or "").strip().lower()
    if not t:
        return True
    return any(m in t for m in _INFRA_PLACEHOLDER_MARKERS)


def _traj_is_empty(traj) -> bool:

    if traj is None:
        return True
    asst_text, _ = _traj_messages_text(traj)
    return _is_infra_placeholder_text(asst_text)


def _is_vacuous_appworld_traj(traj) -> bool:








    if traj is None or not getattr(traj, "reward", None):
        return False
    meta = getattr(traj.reward, "metadata", None) or {}
    n_steps = int(meta.get("n_steps", 0) or 0)
    visited = int(meta.get("visited_api_count", 0) or 0)
    called_complete = bool(meta.get("called_complete_task", False))

    if n_steps > 0 or visited > 0:
        if called_complete and n_steps == 0 and visited == 0:
            return True
        return False

    real_api_steps = 0
    real_assistant_steps = 0
    for step in getattr(traj, "steps", []) or []:
        if not isinstance(step, dict) or step.get("role") != "assistant":
            continue
        real_assistant_steps += 1
        c = str(step.get("content", ""))
        if "apis." in c or "apis [" in c:
            real_api_steps += 1
    if real_api_steps > 0:
        return False
    if real_assistant_steps > 0:
        return True
    return True


def _default_sampling_params(config: DictConfig, *, model: Optional[str] = None) -> dict:
    out_len = int(
        OmegaConf.select(config, "actor_rollout_ref.rollout.response_length", default=8192) or 8192
    )
    model = model or os.environ.get("SFT_DISTILL_MODEL", "qwen3-max")
    temp = float(os.environ.get("SFT_DISTILL_TEMPERATURE", "0.3"))
    top_p = float(os.environ.get("SFT_DISTILL_TOP_P", "0.9"))
    return {
        "model": model,
        "temperature": temp,
        "top_p": top_p,
        "max_tokens": out_len,
    }


def _normalize_evaluator(task: Task, config: DictConfig) -> str:
    raw = getattr(task, "evaluator", None)
    if getattr(task, "env_type", None) == "bfcl" and (
        raw is None or str(raw).strip() == "" or raw == "synthetic"
    ):
        sg = OmegaConf.select(
            config, "task_manager.grader.synthetic_grader", default="bfcl_process"
        )
        return str(sg) if sg else "bfcl_process"

    metadata = getattr(task, "metadata", None) or {}
    is_synthetic = bool(
        metadata.get("generation_label")
        or metadata.get("phase") in ("intra", "cross")
        or str(metadata.get("data_id", "")).startswith("gen_")
    )
    if is_synthetic:
        sg = OmegaConf.select(
            config, "task_manager.grader.synthetic_grader", default="api_process_llm_judge"
        )
        return str(sg) if sg else "api_process_llm_judge"

    ev = getattr(task, "evaluator", None) or "env"
    if ev in (None, "", "synthetic"):
        sg = OmegaConf.select(
            config, "task_manager.grader.synthetic_grader", default="llm-binary-gt-custom"
        )
        return str(sg) if sg else "llm-binary-gt-custom"
    return ev


def _distill_one_objective(
    obj: TaskObjective,
    *,
    config: DictConfig,
    tokenizer: Any,
    get_llm_chat_fn: Callable[..., Callable],
    llm_client: Any,
    sampling_params: dict,
    min_outcome: float,
    max_attempts: int = 2,
) -> tuple[bool, str]:
    task = copy.deepcopy(obj.task)
    if not getattr(task, "query", None) or not str(task.query).strip():
        return False, "empty_query"

    task.evaluator = _normalize_evaluator(task, config)

    try:
        calc_kwargs = {"task": task}
        reward_calculator = grader_manager.get_calculator(task.evaluator, **calc_kwargs)
    except Exception as e:
        logger.warning(f"[SFT-Distill] skip task_id={task.task_id}: grader {task.evaluator!r} -> {e}")
        return False, "grader_init"

    thread_idx = (task.metadata or {}).get("thread_index", 0)
    max_threads = max(100, int(thread_idx) + 1)
    data_id = (task.metadata or {}).get("data_id", task.task_id)

    best_traj: Optional[Trajectory] = None
    best_score: float = -1.0
    last_reason = "no_attempt"
    total_infra_fails = 0
    streak_thresh = model_streak_switch_thresh()
    max_infra = infra_max_retries()

    model_chain = _live_model_chain()
    for model_idx, cur_model in enumerate(model_chain):
        if total_infra_fails >= max_infra:
            return False, "infra_exhausted"
        model_returned_empty = True
        model_infra_only = True
        model_streak = 0

        for attempt in range(1, max_attempts + 1):
            if total_infra_fails >= max_infra:
                last_reason = "infra_exhausted"
                break
            attempt_sampling = dict(sampling_params)
            attempt_sampling["model"] = cur_model
            if attempt > 1:
                base_temp = float(attempt_sampling.get("temperature", 0.3))
                attempt_sampling["temperature"] = min(1.0, base_temp + 0.2)

            llm_chat_fn = get_llm_chat_fn(llm_client, sampling_params=attempt_sampling)

            if _SFT_DIRECTIVE_THINK:
                _orig_chat_fn = llm_chat_fn
                def _directive_chat_fn(_messages, _fn=_orig_chat_fn, **_kw):
                    return _fn(_inject_aw_directive(_messages), **_kw)
                llm_chat_fn = _directive_chat_fn

            agent_flow = AgentFlow(
                reward_calculator=reward_calculator,
                llm_chat_fn=llm_chat_fn,
                tokenizer=tokenizer,
                config=config,
            )
            agent_flow._reward_calculator = reward_calculator

            env_worker = EnvWorker(
                task=task,
                config=config,
                thread_index=int(thread_idx),
                tokenizer=tokenizer,
            )

            try:
                traj: Trajectory = env_worker.execute(
                    data_id=str(data_id),
                    rollout_id=f"sft_distill_m{model_idx}_a{attempt}",
                    traj_exp_config=TrajExpConfig(add_exp=False),
                    agent_flow=agent_flow,
                    tmux={"step": [0] * max_threads, "token": [0] * max_threads},
                    stop=[False] * max_threads,
                    system_prompt=None,
                )
            except LlmRateLimitException as e:
                total_infra_fails += 1
                model_streak += 1
                last_reason = "rate_limit_retry"
                logger.warning(
                    f"[SFT-Distill] 429 model={cur_model!r} task={task.task_id} "
                    f"streak={model_streak}/{streak_thresh} total={total_infra_fails}/{max_infra}: {e}"
                )
                if model_streak >= streak_thresh:
                    break
                time.sleep(min(2 ** min(model_streak, 8), 30))
                continue
            except Exception as e:
                logger.warning(f"[SFT-Distill] execute failed task_id={task.task_id} model={cur_model} attempt={attempt}: {e}")
                last_reason = "execute_error"
                continue

            if _traj_is_empty(traj):
                total_infra_fails += 1
                model_streak += 1
                last_reason = "infra_empty_rollout"
                logger.warning(
                    f"[SFT-Distill] infra empty model={cur_model!r} task={task.task_id} "
                    f"streak={model_streak}/{streak_thresh} total={total_infra_fails}/{max_infra}"
                )
                if model_streak >= streak_thresh:
                    break
                time.sleep(min(2 ** min(model_streak, 8), 30))
                continue
            model_returned_empty = False
            model_infra_only = False
            model_streak = 0

            if not traj or not getattr(traj, "reward", None):
                last_reason = "no_reward"
                continue

            score = float(traj.reward.outcome)
            if score > best_score:
                best_score = score
                best_traj = traj

            if score >= min_outcome:
                break

        if model_returned_empty and not model_infra_only:
            _note_empty(cur_model)
            if model_idx < len(model_chain) - 1:
                continue
            break
        if model_returned_empty and model_infra_only:
            if model_idx < len(model_chain) - 1:
                continue
            break
        _note_nonempty(cur_model)
        break

    if best_traj is None or best_score < min_outcome:
        if (_pattern_distill_enabled() and best_traj is not None
                and best_score >= _PATTERN_SCORE_FLOOR):
            has_pat, pat_name = _has_natural_robust_pattern(best_traj)
            if has_pat:
                if _is_vacuous_appworld_traj(best_traj):
                    return False, f"vacuous_zero_api_{best_score:.3f}"
                append_distill_sft_trajectory(
                    task_id=task.task_id,
                    data_id=str(data_id) if data_id else "",
                    query=(task.query or "").strip(),
                    outcome_score=best_score,
                    trajectory=best_traj,
                )
                return True, f"ok_pattern_{pat_name}_{best_score:.3f}"
        return False, f"low_score_{best_score:.3f}" if best_score >= 0 else last_reason

    if _is_vacuous_appworld_traj(best_traj):
        return False, f"vacuous_zero_api_{best_score:.3f}"

    append_distill_sft_trajectory(
        task_id=task.task_id,
        data_id=str(data_id) if data_id else "",
        query=(task.query or "").strip(),
        outcome_score=best_score,
        trajectory=best_traj,
    )
    return True, f"ok_{best_score:.3f}"


def run_rl_aligned_distill_rollouts(
    objectives: List[TaskObjective],
    *,
    config: DictConfig,
    tokenizer: Any,
    exploration_strategy: TaskExploreStrategy,
    min_outcome: Optional[float] = None,
    num_threads: Optional[int] = None,
    max_attempts: Optional[int] = None,
) -> dict:







    if not objectives:
        return {"ok": 0, "skipped": 0, "errors": 0}

    if min_outcome is None:
        min_outcome = float(os.environ.get("SFT_DISTILL_MIN_OUTCOME", str(_DISTILL_SCORE_FLOOR)))
    min_outcome = float(min_outcome)
    num_threads = num_threads if num_threads is not None else int(
        os.environ.get("SFT_DISTILL_THREADS", "4")
    )
    num_threads = max(1, num_threads)
    max_attempts = max_attempts if max_attempts is not None else int(
        os.environ.get("SFT_DISTILL_MAX_ATTEMPTS", "2")
    )
    max_attempts = max(1, max_attempts)

    llm_client = _resolve_llm_client(exploration_strategy)
    sampling_params = _default_sampling_params(config)
    get_llm_chat_fn = exploration_strategy._get_llm_chat_fn

    stats = {"ok": 0, "skipped": 0, "errors": 0, "resume_skipped": 0}

    done_keys = init_distill_done_keys_cache()
    pending: List[TaskObjective] = []
    for obj in objectives:
        if distill_objective_key(obj) in done_keys:
            stats["resume_skipped"] += 1
            continue
        pending.append(obj)
    if stats["resume_skipped"]:
        logger.info(
            f" [SFT-Distill] resume skipped {stats['resume_skipped']} already distilled tasks "
            f"(by data_id / task_id+query)"
        )
    if not pending:
        logger.info(" [SFT-Distill] All tasks already have SFT data; skipping distillation.")
        return stats

    # Auto-enable initial_config context for BFCL tasks so the teacher can see
    # filesystem structure, account state, etc. — without this, teacher scores 0%.
    any_bfcl = any(
        getattr(getattr(obj, "task", None), "env_type", None) == "bfcl"
        for obj in objectives
    )
    prev_ctx = os.environ.get("BFCL_INCLUDE_CONTEXT")
    if any_bfcl:
        os.environ["BFCL_INCLUDE_CONTEXT"] = "1"

    logger.info(
        f" [SFT-Distill] Starting RL-aligned distillation: n={len(pending)} "
        f"(total={len(objectives)}, resume_skip={stats['resume_skipped']}), "
        f"min_outcome={min_outcome}, threads={num_threads}, "
        f"max_attempts={max_attempts}, model_chain={_model_chain()}"
    )

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futs = {
            pool.submit(
                _distill_one_objective,
                obj,
                config=config,
                tokenizer=tokenizer,
                get_llm_chat_fn=get_llm_chat_fn,
                llm_client=llm_client,
                sampling_params=sampling_params,
                min_outcome=min_outcome,
                max_attempts=max_attempts,
            ): obj
            for obj in pending
        }
        for fut in as_completed(futs):
            obj = futs[fut]
            try:
                ok, reason = fut.result()
                if ok:
                    stats["ok"] += 1
                else:
                    stats["skipped"] += 1
                logger.info(
                    f" [SFT-Distill] task={getattr(getattr(obj, 'task', None), 'task_id', '?')} "
                    f"data_id={getattr(getattr(obj, 'task', None), 'metadata', {}) and getattr(getattr(obj, 'task', None).metadata, 'get', lambda *a: None)('data_id') or '?'} "
                    f"ok={ok} reason={reason}"
                )
            except Exception as e:
                stats["errors"] += 1
                logger.warning(f"[SFT-Distill] worker exception task={getattr(getattr(obj, 'task', None), 'task_id', '?')}: {e}")

    logger.info(
        f" [SFT-Distill] Complete: saved={stats['ok']}, skipped={stats['skipped']}, "
        f"errors={stats['errors']}, resume_skipped={stats['resume_skipped']}"
    )

    # Restore BFCL_INCLUDE_CONTEXT to its original state
    if any_bfcl:
        if prev_ctx is None:
            os.environ.pop("BFCL_INCLUDE_CONTEXT", None)
        else:
            os.environ["BFCL_INCLUDE_CONTEXT"] = prev_ctx

    return stats
