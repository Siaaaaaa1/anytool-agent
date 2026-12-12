from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SANDBOX = REPO / "data" / "generated" / "sandbox"

RUN_ROOT = (
    Path(os.environ["AE_DATAGEN_RUN_ROOT"])
    if os.environ.get("AE_DATAGEN_RUN_ROOT")
    else REPO / "data" / "generated" / "run"
)
APPWORLD_ROOT = Path(os.environ.get("APPWORLD_ROOT", SANDBOX / "appworld")).expanduser().resolve()


def apply_quality_env(out_dir: Path, model: str = "qwen3-max") -> None:

    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["AE_DATAGEN"] = "1"
    os.environ["AE_DATAGEN_GROUNDING"] = "1"
    os.environ["AE_DATAGEN_REPLAY"] = "1"
    os.environ["AE_DATAGEN_LLM_TASK_VERIFY"] = "1"
    os.environ["AE_DATAGEN_TRAJ_GATE"] = "1"
    os.environ["AE_DATAGEN_S_JUDGE"] = "1"
    os.environ["AE_DATAGEN_VERIFY_MODEL"] = model

    os.environ.setdefault("AE_DATAGEN_TEACHER_EVALUATOR", "1")
    os.environ.setdefault("AE_DATAGEN_HIDDEN_LITERAL_REJECT", "0")
    os.environ["GEN_OUTPUT_DIR"] = str(out_dir)
    os.environ["APPWORLD_ROOT"] = str(APPWORLD_ROOT)
    os.environ["AE_DATAGEN_MINIMAL_REF"] = "1"
