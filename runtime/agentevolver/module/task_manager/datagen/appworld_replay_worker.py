from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import sys
import traceback
import uuid

if __package__ in (None, ""):
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from anytool.outcomes import request_evidence, snapshot_changes

_SKIP_FIELDS = {
    "id", "record_hash", "created_at", "updated_at", "model_hash_id", "password",
    "content", "file_content", "receipt_file_content",
}
_ERROR_MARKERS = ("Traceback (most recent call last)", "Execution failed", "No API named")

def _snapshot(task_id: str, experiment_name: str) -> dict:
    from appworld import path_store
    from appworld.apps.model_lib import get_db_home_path
    from appworld.collections.models import ModelCollection, ModelCollectionPair
    from appworld.task import Task as AppWorldTask

    task = AppWorldTask.load(task_id=task_id)
    end_mem = get_db_home_path(storage_type="memory", type="task_output", task_id=task_id)
    end_disk = os.path.join(path_store.experiment_outputs, experiment_name, "tasks", task_id, "dbs")
    models_end = ModelCollection.load(
        to_db_home_path=end_mem, from_db_home_path=end_disk, load_apps=task.allowed_apps,
    )
    models = ModelCollectionPair(
        start_db_home_path=task.model_collection.from_db_home_path,
        start_model_collection=task.model_collection,
        end_db_home_path=end_mem,
        end_model_collection=models_end,
    )

    db_changes, verified_state = snapshot_changes(models, _SKIP_FIELDS)
    answer, completed = None, False
    tasks = models.end.supervisor.Task.all()
    if tasks:
        raw = tasks[0].answer
        try:
            answer = json.loads(raw) if raw else None
        except (json.JSONDecodeError, TypeError):
            answer = raw
        completed = tasks[0].status == "success"
    return {
        "db_changes": db_changes,
        "verified_state": verified_state,
        "answer": answer,
        "task_completed": completed,
    }

_PAGINATED = None

def _paginated_apis() -> set:

    global _PAGINATED
    if _PAGINATED is None:
        docs_dir = os.path.join(os.environ["APPWORLD_ROOT"], "data", "api_docs", "standard")
        _PAGINATED = set()
        for fname in os.listdir(docs_dir):
            if fname.endswith(".json"):
                with open(os.path.join(docs_dir, fname), encoding="utf-8") as f:
                    for name, spec in json.load(f).items():
                        params = [p.get("name") for p in spec.get("parameters") or []]
                        if "page_index" in params and str(spec.get("method", "")).upper() == "GET":
                            _PAGINATED.add((fname[:-5], name))
    return _PAGINATED

def _pagination_probes(code: str) -> list:

    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    probes = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if not (isinstance(f, ast.Attribute) and isinstance(f.value, ast.Attribute)
                and isinstance(f.value.value, ast.Name) and f.value.value.id == "apis"):
            continue
        key = (f.value.attr, f.attr)
        if key not in _paginated_apis() or any(k.arg == "page_index" for k in node.keywords):
            continue
        call = ast.Call(func=f, args=node.args,
                        keywords=list(node.keywords) + [ast.keyword(arg="page_index", value=ast.Constant(1))])
        src = ast.unparse(call)

        q = next((k.value for k in node.keywords if k.arg == "query"), None)
        soft = q is not None and not (isinstance(q, ast.Constant) and not str(q.value).strip())
        probes.append((f"{key[0]}.{key[1]}", f"print('__PROBE__', len({src}))", soft))
    return probes

def run_job(job: dict) -> dict:
    from appworld import AppWorld, path_store

    task_id = job["task_id"]
    blocks = job.get("code_blocks")
    if blocks is None:
        blocks = [job.get("code") or ""]
    experiment = f"replay_{uuid.uuid4().hex[:12]}"
    out = {"job_id": job.get("job_id"), "task_id": task_id, "exec_ok": False, "errors": []}
    world = None
    try:
        world = AppWorld(task_id=task_id, experiment_name=experiment)
        outputs = []
        missed_pages = []
        for i, code in enumerate(blocks):
            if world.task_completed():
                break
            res = world.execute(code)
            outputs.append(res[-2000:])
            if any(m in res for m in _ERROR_MARKERS):
                out["errors"].append({"block": i, "output": res[-1200:]})
            elif job.get("probe_pagination"):
                for api, probe, soft in _pagination_probes(code):
                    pres = world.execute(probe)
                    if "__PROBE__" in pres:
                        try:
                            n = int(pres.split("__PROBE__", 1)[1].split()[0])
                        except (ValueError, IndexError):
                            continue
                        if n > 0:
                            missed_pages.append({"block": i, "api": api, "page1_items": n, "soft": soft})
        if job.get("probe_pagination"):
            out["missed_pages"] = [m for m in missed_pages if not m["soft"]]
            out["missed_pages_soft"] = [m for m in missed_pages if m["soft"]]
        out["outputs_tail"] = outputs[-3:]
        out.update(request_evidence(world.requester.requests))
        world.close()
        world = None
        out.update(_snapshot(task_id, experiment))
        out["exec_ok"] = not out["errors"]
    except Exception as e:
        out["exception"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-1500:]
    finally:
        if world is not None:
            try:
                world.close()
            except Exception:
                pass
        try:
            shutil.rmtree(os.path.join(path_store.experiment_outputs, experiment), ignore_errors=True)
        except Exception:
            pass
    return out

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="APPWORLD_ROOT (must contain data/)")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    os.environ["APPWORLD_ROOT"] = args.root

    with open(args.jobs, encoding="utf-8") as f:
        jobs = [json.loads(l) for l in f if l.strip()]
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            for l in f:
                try:
                    done.add(json.loads(l)["job_id"])
                except Exception:
                    pass
    todo = [j for j in jobs if j.get("job_id") not in done]
    print(f"[replay] jobs={len(jobs)} done={len(done)} todo={len(todo)} workers={args.workers}",
          file=sys.stderr, flush=True)
    ctx = mp.get_context("spawn")
    with open(args.out, "a", encoding="utf-8") as fout, ctx.Pool(args.workers, maxtasksperchild=200) as pool:
        for n, res in enumerate(pool.imap_unordered(run_job, todo, chunksize=1), 1):
            fout.write(json.dumps(res, ensure_ascii=False, default=str) + "\n")
            fout.flush()
            if n % 50 == 0:
                print(f"[replay] {n}/{len(todo)}", file=sys.stderr, flush=True)

if __name__ == "__main__":
    main()
