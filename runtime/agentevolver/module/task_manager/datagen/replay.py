from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from typing import Any, Dict, Iterable, List, Optional

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, *[".."] * 4))
WORKER = os.path.join(_HERE, "appworld_replay_worker.py")
DEFAULT_REPLAY_ROOT = os.environ.get(
    "AE_DATAGEN_REPLAY_ROOT",
    "/dev/shm/datagen_appworld_root" if os.path.isdir("/dev/shm")
    else os.path.join(_REPO_ROOT, "outputs", "datagen", "appworld_root"),
)
_ERROR_MARKERS = ("Traceback (most recent call last)", "Execution failed", "No API named")

def ensure_replay_root(root: str = DEFAULT_REPLAY_ROOT, copy_data: bool = False) -> str:

    import shutil
    data_src = os.path.join(os.environ.get("APPWORLD_ROOT",
        os.path.join(_REPO_ROOT, "env_service", "environments", "appworld")), "data")
    os.makedirs(os.path.join(root, "experiments", "outputs"), exist_ok=True)
    link = os.path.join(root, "data")
    if not os.path.exists(link):
        if copy_data:
            shutil.copytree(data_src, link, symlinks=False)
        else:
            os.symlink(data_src, link)
    return root

def replay_local_batch(
    jobs: Iterable[Dict[str, Any]],
    out_path: str,
    workers: int = 16,
    root: str = DEFAULT_REPLAY_ROOT,
    python_executable: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:

    ensure_replay_root(root, copy_data=root.startswith("/dev/shm"))
    jobs = list(jobs)
    jobs_path = out_path + ".jobs.jsonl"
    with open(jobs_path, "w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    interpreter = python_executable or os.environ.get("APPWORLD_PYTHON") or sys.executable
    cmd = [interpreter, WORKER, "--root", root, "--jobs", jobs_path,
           "--out", out_path, "--workers", str(workers)]
    subprocess.run(cmd, check=True)
    return load_results(out_path)

def load_results(out_path: str) -> Dict[str, Dict[str, Any]]:
    res: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    res[d["job_id"]] = d
    return res

def replay_via_env_service(env_url: str, sandbox_id: str, code: str) -> Dict[str, Any]:
    from agentevolver.client.env_client import EnvClient

    env = EnvClient(base_url=env_url)
    instance_id = f"replay_{uuid.uuid4().hex[:12]}"
    out: Dict[str, Any] = {"task_id": sandbox_id, "exec_ok": False, "errors": []}
    try:
        env.create_instance(env_type="appworld", task_id=sandbox_id, instance_id=instance_id,
                            params={"is_open_query": False})
        step = env.step(instance_id, action={"role": "assistant", "content": f"```python\n{code}\n```"})
        text = json.dumps(step.get("state", step), ensure_ascii=False, default=str)
        out["outputs_tail"] = [text[-2000:]]
        if any(m in text for m in _ERROR_MARKERS):
            out["errors"].append({"block": 0, "output": text[-1200:]})
        diff = env.compute_db_diff(instance_id) or {}
        if diff.get("error"):
            out["exception"] = str(diff.get("error"))
        out.update({k: diff.get(k) for k in ("db_changes", "answer", "task_completed")})
        out["exec_ok"] = not out["errors"] and not out.get("exception")
    except Exception as e:
        out["exception"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            env.release_instance(instance_id)
        except Exception:
            pass
    return out
