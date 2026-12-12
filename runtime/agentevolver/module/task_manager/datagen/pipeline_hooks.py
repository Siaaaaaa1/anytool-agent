from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from loguru import logger

from . import settings
from .grounding import check_grounding
from .task_checks import build_critical_diff_from_truth, check_task, strict_score

def _task_apps(metadata: Dict[str, Any]):
    apps = metadata.get("target_apps") or []
    if metadata.get("target_app"):
        apps = list(apps) + [metadata["target_app"]]
    return [a for a in apps if a]

def pre_explore(task) -> Tuple[bool, Dict[str, Any]]:
    if not settings.gate("AE_DATAGEN_GROUNDING"):
        return True, {}
    meta = task.metadata or {}
    sandbox = meta.get("env_sandbox_id") or task.task_id
    try:
        g = check_grounding(task.query or "", sandbox, task_apps=_task_apps(meta) or None)
    except Exception as e:
        logger.warning(f"[datagen] grounding check failed for {sandbox}: {e}")
        return False, {"grounding_error": str(e)}
    info = {"entities_checked": g.checked, "entities_missing": g.missing}
    return g.ok, info

def validate_task(task, trajectory, program: str, env_url: str) -> Tuple[bool, Optional[dict], Dict[str, Any]]:

    meta = task.metadata or {}
    sandbox = meta.get("env_sandbox_id") or task.task_id
    info: Dict[str, Any] = {}
    if not settings.gate("AE_DATAGEN_REPLAY"):
        return True, None, info

    from .replay import replay_via_env_service
    replay = replay_via_env_service(env_url, sandbox, program)
    info["replay"] = {k: replay.get(k) for k in ("exec_ok", "task_completed", "answer", "exception")}

    teacher_diff = getattr(trajectory, "_db_diff", None)
    teacher_usable = bool(teacher_diff) and not teacher_diff.get("error") and (
        bool(teacher_diff.get("db_changes")) or teacher_diff.get("answer") is not None)
    use_teacher = settings.teacher_evaluator() and teacher_usable
    info["evaluator_source"] = "teacher" if use_teacher else (
        "replay" if not replay.get("exception") else "none")
    if use_teacher:
        cgd = build_critical_diff_from_truth(task.query or "", teacher_diff)
    else:
        cgd = build_critical_diff_from_truth(task.query or "", replay) if not replay.get("exception") else None

    verdict = check_task(
        query=task.query or "", sandbox_id=sandbox, program=program, gt_diff=cgd, replay=replay,
        check_entities=settings.gate("AE_DATAGEN_GROUNDING"),
        hidden_literal_rejects=settings.hidden_literal_rejects(),
    )
    info["task_gate"] = verdict["reasons"]
    reasons = list(verdict["reasons"])

    if use_teacher:

        info["reference_reproduces_teacher"] = verdict.get("self_consistency")
    elif cgd and teacher_usable:
        s = strict_score(cgd, teacher_diff)
        info["teacher_vs_reference"] = s
        if s < 1.0:
            reasons.append("teacher_end_state_differs_from_reference")

    if not reasons and settings.gate("AE_DATAGEN_LLM_TASK_VERIFY"):
        from .llm_verify import verify_task
        try:
            v = verify_task(task.query or "", program, replay, model=settings.verify_model())
            info["task_verify"] = {k: v[k] for k in ("solvable", "unambiguous", "faithful", "score", "reason", "model")}
            if not (v["solvable"] and v["unambiguous"] and v["faithful"]) or v["score"] < 0.85:
                reasons.append("llm_task_verify_failed")
        except Exception as e:
            info["task_verify_error"] = str(e)
            reasons.append("llm_task_verify_error")

    info["reasons"] = reasons
    return not reasons, cgd, info
