import os

def _flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")

def enabled() -> bool:
    return _flag("AE_DATAGEN")

def gate(name: str) -> bool:
    return enabled() and _flag(name)

def s_judge_min() -> float:
    return float(os.environ.get("AE_DATAGEN_S_JUDGE_MIN", "0.85"))

def teacher_evaluator() -> bool:

    return _flag("AE_DATAGEN_TEACHER_EVALUATOR")

def hidden_literal_rejects() -> bool:

    return _flag("AE_DATAGEN_HIDDEN_LITERAL_REJECT", "0")

def minimal_ref_rejects() -> bool:

    return _flag("AE_DATAGEN_MINIMAL_REF", "0")

def verify_model() -> str:
    return os.environ.get("AE_DATAGEN_VERIFY_MODEL", "qwen3-max")

def gt_max_api_calls() -> int:
    return int(os.environ.get("AE_GT_MAX_API_CALLS", "40"))
