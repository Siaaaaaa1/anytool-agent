from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from agentevolver.module.task_manager._aw_directives import with_action_directive  # noqa: E402
from scripts.datagen import targets as T  # noqa: E402
from scripts.datagen.env import apply_quality_env  # noqa: E402

_HEADROOM = 1.15


def _aw_strata() -> list:

    labels = json.loads(T.AW_LABELS.read_text())
    counts: dict = {}
    for r in labels:
        key = tuple(sorted(a for a in r["NeededApps"] if a not in T.AW_NONBIZ))
        counts[key] = counts.get(key, 0) + 1
    return sorted(((k, n) for k, n in counts.items() if k), key=lambda kv: -kv[1])


class _Mix:
    def __init__(self, n: int) -> None:
        self.lock = threading.Lock()
        self.have: dict = {}
        targets = T.appworld_targets()
        self.need = {f"c:{app}": weight * n * _HEADROOM for app, weight in targets["apps"].items()}
        self.need["shape:multi"] = targets["multi"] * n * _HEADROOM
        self.need["shape:single"] = (1 - targets["multi"]) * n * _HEADROOM

    @staticmethod
    def keys(feats: dict) -> list:
        return [*(f"c:{app}" for app in feats["apps"]), "shape:multi" if feats["multi"] else "shape:single"]

    def add(self, feats: dict) -> None:
        if feats.get("apps") and feats["apps"] & T.AW_EXCLUDED_APPS:
            return
        with self.lock:
            for k in self.keys(feats):
                self.have[k] = self.have.get(k, 0) + 1

    def gap(self, key: str) -> float:
        need = self.need.get(key, 0.0)
        if need <= 0:
            return 0.0
        return max(0.0, need - self.have.get(key, 0)) / need

    def ready(self) -> bool:
        return all(self.gap(k) == 0.0 for k in self.need)

    def summary(self) -> str:
        open_ = sorted(((self.gap(k), k) for k in self.need if self.gap(k) > 0), reverse=True)
        return "ready" if not open_ else " ".join(f"{k}={g:.2f}" for g, k in open_[:6])


_MIX: _Mix | None = None


def _stratum_weight(apps: tuple, base: float) -> float:
    shape = "shape:multi" if len(apps) > 1 else "shape:single"
    g = sum(_MIX.gap(f"c:{a}") for a in apps) / len(apps)
    return 0.05 * base + base * (g + _MIX.gap(shape))


def _load_mix(sft_path: Path, n: int) -> _Mix:
    mix = _Mix(n)
    if sft_path.exists():
        with sft_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    mix.add(T.aw_sft_features(json.loads(line)))
    return mix


# Workers share a single writer. Count existing records only once when resuming.
_FILE_LOCK = threading.RLock()
_COUNTS: dict[Path, int] = {}


def _count(path: Path) -> int:
    with _FILE_LOCK:
        if path not in _COUNTS:
            if path.exists():
                with path.open("rb") as stream:
                    _COUNTS[path] = sum(1 for line in stream if line.strip())
            else:
                _COUNTS[path] = 0
        return _COUNTS[path]


def _norm_query(s) -> str:

    return re.sub(r"\W+", " ", str(s or "").lower()).strip()


_CLAIMED: set = set()
_CLAIM_LOCK = threading.Lock()


def _load_claimed(sft_path: Path) -> None:
    if not sft_path.exists():
        return
    with sft_path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                _CLAIMED.add(_norm_query(json.loads(line)["query"]))


def _claim(key: str) -> bool:
    if not key:
        return False
    with _CLAIM_LOCK:
        if key in _CLAIMED:
            return False
        _CLAIMED.add(key)
        return True


def _release(key: str) -> None:
    with _CLAIM_LOCK:
        _CLAIMED.discard(key)


def _append(path: Path, row: dict, limit: int) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
    with _FILE_LOCK:
        if _count(path) >= limit:
            return False
        with path.open("a", encoding="utf-8") as f:
            f.write(line)
        _COUNTS[path] += 1
    return True


def _config(env_url: str, env_type: str, model: str, expert: str):
    from omegaconf import OmegaConf

    return OmegaConf.create(
        {
            "task_manager": {
                "llm_client": expert,
                "strategy_args": {},
                "explore_fallback_models": [expert],
            },
            "strategy_args": {},
            "data": {"max_prompt_length": 4096, "max_response_length": 20480},
            "env_service": {"env_type": env_type, "env_url": env_url},
            "exploration_llm_temperature": 0.5,
            "max_explore_step": 30,
            "explore_max_model_len": 32768,
            "max_explore_threads": 8,
            "actor_rollout_ref": {
                "rollout": {
                    "context_template": "linear",
                    "response_length": 8192,
                    "max_model_len": 32768,
                    "max_env_len": 8192,
                    "sparse": False,
                    "debug_llm_io": False,
                    "use_qwen3": True,
                    "multi_turn": {"max_steps": 30},
                }
            },
            "debug_log": False,
            "exp_manager": {"experience_template": "", "reme": {}},
        }
    )


def _tokenizer(model):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(model), local_files_only=True)


def _messages(traj):
    from agentevolver.module.task_manager.sft_trajectory_save import _trajectory_to_messages

    return _trajectory_to_messages(traj)


_NO_THINK = "\n/no_think"


def training_sft_messages(messages: list, query: str, env: str = "appworld") -> list:

    if not messages:
        return messages
    out = []
    replaced = False
    question = (query or "").strip()
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "system" and env == "appworld":
            content = with_action_directive(content)
        elif role == "user" and not replaced and content.lstrip().startswith("# Role"):
            content = question or content
            replaced = True
        out.append({"role": role, "content": content})
    if replaced:
        for message in out:
            if message["role"] == "user":
                if not message["content"].endswith("/no_think"):
                    message["content"] = message["content"] + _NO_THINK
                break
    return out


_BIZ_CALL_RE = re.compile(r"apis\.(\w+)\.(\w+)\(")
_AW_NONBIZ_APPS = {"supervisor", "api_docs"}

_OUTCOME_FLOOR = {"appworld": 0.95}


def _aw_code(messages: list) -> str:
    out = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        out += re.findall(r"```python\n(.*?)```", m.get("content") or "", re.S)
    return "\n".join(out)


def _depth_ok(env: str, messages: list) -> tuple[bool, dict]:

    if env == "appworld":
        code = _aw_code(messages)
        biz = [c for c in _BIZ_CALL_RE.findall(code) if c[0] not in _AW_NONBIZ_APPS]
        n_biz, n_uniq = len(biz), len(set(biz))
        has_loop = bool(re.search(r"^\s*(for|while)\b", code, re.M))

        ok = n_biz > 0
        return ok, {"n_biz_calls": n_biz, "n_unique_apis": n_uniq, "has_loop": has_loop}

    raise ValueError(f"Unknown environment: {env}")


def _screen_demo(env: str, traj) -> tuple[bool, dict, list]:
    from agentevolver.module.task_manager.datagen.trajectory_quality import check_appworld_trajectory

    messages = _messages(traj)
    gate = check_appworld_trajectory(messages)
    if not gate["keep"] or not messages:
        return False, {"traj_gate": gate["reasons"]}, messages
    depth_ok, depth = _depth_ok(env, messages)
    if not depth_ok:
        return False, {"too_thin": depth}, messages
    if any(tag in m["content"] for m in messages for tag in ("<|im_start|>", "<|im_end|>")):
        return False, {"reserved_token": True}, messages
    if _HAN.search(json.dumps(messages, ensure_ascii=False)):
        return False, {"non_english": True}, messages

    floor = _OUTCOME_FLOOR[env]
    outcome = float(getattr(getattr(traj, "reward", None), "outcome", 0) or 0)
    if not floor <= outcome <= 1.0:
        return False, dict(outcome_score=outcome, low_outcome=True), messages
    return True, depth, messages


def run_appworld(args, out: Path) -> None:
    from agentevolver.client.llm_client import DashScopeClient
    from agentevolver.module.task_manager.strategies.api_driven import ApiDrivenExploreStrategy
    from scripts.datagen.env import APPWORLD_ROOT

    train_path = APPWORLD_ROOT / "data/datasets/train.txt"
    train = {x.split(":", 1)[0].strip() for x in train_path.read_text().splitlines() if x.strip()}
    labels = json.loads(T.AW_LABELS.read_text())
    if {entry["TaskID"] for entry in labels} != train:
        raise ValueError("Synthesis labels must cover only official training tasks")
    client = DashScopeClient(model_name=args.model, temperature=0.7, max_tokens=8192)
    strategy = ApiDrivenExploreStrategy(
        tokenizer=_tokenizer(args.base_model),
        config=_config(args.env_url, "appworld", args.model, args.expert),
        llm_client=client,
        api_knowledge_path=str(T.CATALOG / "appworld_tool_manual.json"),
        task_labels_path=str(T.AW_LABELS),
        gold_tasks_dir=str(APPWORLD_ROOT / "data" / "tasks"),
        gold_train_ids_path=str(APPWORLD_ROOT / "data" / "datasets" / "train.txt"),
        enable_critical_diff=True,
    )
    if not strategy.api_knowledge or set(strategy.sandbox_ids_pool) != train:
        raise ValueError("Check the AppWorld catalog and the service training split")
    sft_path, rl_path = out / "sft.jsonl", out / "rl.jsonl"
    global _MIX
    _MIX = _load_mix(sft_path, args.sft_target)
    strata = _aw_strata()
    single = [(apps, n) for apps, n in strata if len(apps) == 1]
    cross = [
        (apps, n) for apps, n in strata if 2 <= len(apps) <= 4 and strategy._get_valid_app_chain(list(apps))
    ]
    complex_chains = [
        (apps, n) for apps, n in strata if len(apps) >= 4 and strategy._get_valid_app_chain(list(apps))
    ]
    if not complex_chains:
        complex_chains = [
            (apps, 1)
            for apps in itertools.combinations(sorted(strategy.active_apps), 4)
            if strategy._get_valid_app_chain(list(apps))
        ]
    strategies = [("single", single), ("cross", cross), ("complex", complex_chains)]
    available = [(kind, choices) for kind, choices in strategies if choices]
    if not available:
        raise ValueError("No AppWorld API combinations can be sampled")

    def make_tasks():
        kind, choices = random.choice(available)
        weights = [_stratum_weight(apps, n) for apps, n in choices]
        apps = random.choices([apps for apps, _ in choices], weights=weights, k=1)[0]
        if kind == "single":
            return strategy.generate_intra_task(apps[0])
        return strategy.generate_cross_task(list(apps), require_dependency_chain=kind == "complex")

    _drive("appworld", strategy, make_tasks, sft_path, rl_path, args)


def _drive(env: str, strategy, make_tasks, sft_path: Path, rl_path: Path, args) -> None:

    stop = threading.Event()
    rounds = {"n": 0}
    gate = threading.Lock()
    _load_claimed(sft_path)

    _load_claimed(rl_path)
    print(f"[{env}] {len(_CLAIMED)} queries already kept; mix gap [{_MIX.summary()}]", flush=True)

    def job(slot: int) -> None:
        while not stop.is_set():
            with gate:
                if _count(sft_path) >= args.sft_target and _count(rl_path) >= args.rl_target:
                    stop.set()
                    return
                rounds["n"] += 1
                n = rounds["n"]
                if n > args.max_rounds:
                    stop.set()
                    return
            try:
                tasks = make_tasks() or []
            except Exception as exc:
                print(f"[{env}] generate failed slot={slot}: {exc}", flush=True)
                continue
            for task in tasks:
                if stop.is_set():
                    return
                if task.metadata is None:
                    task.metadata = {}
                task.metadata["thread_index"] = slot
                _finish_one(env, strategy, task, sft_path, rl_path, args)
            print(
                f"[{env}] sft={_count(sft_path)}/{args.sft_target} "
                f"rl={_count(rl_path)}/{args.rl_target} rounds={n} workers={args.workers} "
                f"mix_gap[{_MIX.summary()}]",
                flush=True,
            )

    print(f"[{env}] starting {args.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(job, i) for i in range(args.workers)]
        for fut in futs:
            fut.result()


_AW_LOW_VALUE_RE = re.compile(
    r"\bshow me\b|\bfirst page\b|\bper page\b|\bpage_limit\b|"
    r"\bwhat time is it\b",
    re.I,
)


def _finish_one(env: str, strategy, task, sft_path: Path, rl_path: Path, args) -> None:
    data_id = (task.metadata or {}).get("data_id") or task.task_id
    if _HAN.search(task.query or "") or _AW_LOW_VALUE_RE.search(task.query or ""):
        return
    key = _norm_query(task.query)
    if not _claim(key):
        print(f"[{env}] duplicate query skipped {data_id}", flush=True)
        return
    kept = False
    try:
        kept = _run_expert(env, strategy, task, data_id, sft_path, rl_path, args)
    finally:
        if not kept:
            _release(key)


def _run_expert(env: str, strategy, task, data_id, sft_path: Path, rl_path: Path, args) -> bool:
    try:
        trajs = strategy.explore(task, data_id, f"paper_{data_id}")
    except Exception as exc:
        print(f"[{env}] explore failed {data_id}: {exc}", flush=True)
        traceback.print_exc()
        return False
    if not trajs:
        print(f"[{env}] no expert trajectory {data_id}", flush=True)
        return False
    from agentevolver.module.task_manager.datagen import settings as datagen
    from agentevolver.module.task_manager.datagen.llm_verify import verify_trajectory

    traj = trajs[0]
    # Both exports require an eligible demonstration. Reject cheap failures before
    # paying for reference extraction, replay or an independent trajectory review.
    ok, reason, messages = _screen_demo(env, traj)
    if not ok:
        print(f"[{env}] rejected {data_id}: {reason}", flush=True)
        return False
    reference = ""
    rl_row = None
    rl_ok = False
    # Once the reference pool is complete, skip extraction and extra sandbox calls.
    objectives = strategy.summarize(task, traj) if _count(rl_path) < args.rl_target else []
    if objectives:
        item = objectives[0]
        metadata = item.task.metadata or {}
        reference = item.ground_truth or ""
        replay = (metadata.get("datagen") or {}).get("replay", {})
        rl_ok = bool(
            metadata.get("datagen_rl_ok")
            and replay.get("exec_ok")
            and replay.get("task_completed")
            and reference
            and metadata.get("critical_gt_diff")
        )
        rl_row = dict(
            task_id=item.task.task_id,
            query=item.task.query,
            ground_truth=reference,
            metadata={name: metadata.get(name) for name in ("env_sandbox_id", "critical_gt_diff")},
        )

    verdict = verify_trajectory(
        task.query or "",
        reference if isinstance(reference, str) else json.dumps(reference),
        messages,
        model=datagen.verify_model(),
    )
    if not datagen.s_judge_min() <= verdict["s_judge"] <= 1:
        print(f"[{env}] trajectory rejected {data_id}", flush=True)
        return False
    kept = False
    if _count(sft_path) < args.sft_target:
        row = {
            "env": env,
            "task_id": task.task_id,
            "data_id": data_id,
            "query": task.query,
            "s_judge": verdict.get("s_judge"),
            "outcome_score": float(getattr(getattr(traj, "reward", None), "outcome", 0) or 0),
            "messages": training_sft_messages(messages, task.query or "", env),
        }
        if _append(sft_path, row, args.sft_target):
            kept = True
            _MIX.add(T.aw_sft_features(row))

    if (
        rl_ok
        and rl_row
        and not _HAN.search(json.dumps(rl_row, ensure_ascii=False))
        and _count(rl_path) < args.rl_target
    ):
        rl_row["s_judge"] = verdict.get("s_judge")
        kept = _append(rl_path, rl_row, args.rl_target) or kept
    if not kept:
        return False
    print(
        f"[{env}] kept {data_id} s_judge={verdict.get('s_judge')} sft={_count(sft_path)} rl={_count(rl_path)}",
        flush=True,
    )
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate English AppWorld SFT and RL records.")
    ap.add_argument("--base-model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--sft-target", type=int, default=2000)
    ap.add_argument("--rl-target", type=int, default=60)
    ap.add_argument("--max-rounds", type=int, default=20000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--model", default="qwen3-max")
    ap.add_argument("--expert", default="qwen3-max")
    ap.add_argument("--expert-fallback", default="qwen3-max")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--env-url", default="http://127.0.0.1:8095")
    args = ap.parse_args()
    if not (args.base_model / "config.json").is_file():
        ap.error("--base-model must contain config.json")
    if not T.AW_LABELS.is_file():
        ap.error("Use train.py --regenerate to install the training catalog")
    if not os.environ.get("DASHSCOPE_API_KEY"):
        ap.error("Set DASHSCOPE_API_KEY in the environment")
    if min(args.sft_target, args.rl_target, args.workers, args.max_rounds) < 1:
        ap.error("Dataset targets, worker count, and round limit must be positive")
    random.seed(args.seed)
    out = args.output.resolve()
    apply_quality_env(out, args.model)
    os.environ.update(
        AE_FEWSHOT_GOLD="0",
        AE_THINK_DIRECTIVE="appworld_default",
        AE_EXPLORE_MODEL=args.expert,
        AE_EXPLORE_MAX_TOKENS="8192",
        AE_EXPLORE_FALLBACK_MODEL=args.expert_fallback,
        AE_DATAGEN_SPLIT_JUDGE="1",
        AE_GEN_PROFILE="compositional",
        AE_DATAGEN_S_JUDGE_MIN="0.85",
        SFT_KEEP_ALL_THINK="1",
    )
    run_appworld(args, out)
    if _count(out / "sft.jsonl") < args.sft_target or _count(out / "rl.jsonl") < args.rl_target:
        raise SystemExit(
            "Synthesis stopped before reaching both targets. Re-run with the same output to continue."
        )


if __name__ == "__main__":
    main()
