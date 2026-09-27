"""
anytool_agent/module/task_manager/task_manager.py
Central task manager orchestrating exploration and reward computation.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import hashlib
import json
import os
import random
import time
import threading
from typing import Optional, Sequence, TypedDict, Unpack, List, Any, Iterable

from loguru import logger
from omegaconf import DictConfig
import requests
import numpy as np
from torch.utils.data import IterableDataset, Dataset
from tqdm import tqdm

from anytool_agent.client.env_client import EnvClient
from anytool_agent.module.agent_flow.agent_flow import AgentFlow
from anytool_agent.module.task_manager import adapter
from anytool_agent.module.task_manager.adapter import OnflyRlDataset, to_rl_dataset
from anytool_agent.module.task_manager.data_mixture import MixtureStrategy
from anytool_agent.module.task_manager.filters.llm_filter import LlmFilter
from anytool_agent.module.task_manager.strategies import TaskExploreStrategy
from anytool_agent.module.task_manager.filters.filters import TaskPostFilter
from anytool_agent.module.task_manager.rl_aligned_sft_distill import (
    is_sft_distill_enabled,
    run_rl_aligned_distill_rollouts,
)

from anytool_agent.module.task_manager.base import LlmClient, TaskObjectiveRetrieval
from anytool_agent.module.task_manager.strategies.random import LlmRandomSamplingExploreStrategy
from anytool_agent.module.task_manager.strategies.api_driven import ApiDrivenExploreStrategy

from anytool_agent.module.task_manager.env_profiles import EnvProfile
from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.schema.trajectory import Trajectory
from verl.utils.dataset.rl_dataset import RLHFDataset

io_lock = threading.Lock()


def _solvability_gate_enabled() -> bool:
    """WS1: explore-phase solvability/unambiguity gate (default OFF)."""
    return os.environ.get("AE_SOLVABILITY_GATE", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _uniqueness_replay_enabled() -> bool:
    """WS1: extra teacher replay to confirm Type F/D answer uniqueness (default OFF)."""
    return os.environ.get("AE_UNIQUENESS_REPLAY", "").strip().lower() in (
        "1", "true", "yes", "on",
    )


def _answers_equal(a: Any, b: Any) -> bool:
    """Loose answer equality for uniqueness check (numeric tol + normalized str)."""
    try:
        from anytool_agent.module.task_manager.rewards.db_diff_utils import _values_match
        return _values_match(a, b)
    except Exception:
        return str(a).strip().lower() == str(b).strip().lower()


LEVEL_WEIGHTS = {
    "Very High": 3.0,
    "High": 2.5,
    "Medium": 2.0,
    "Low": 1.5,
    "Very Low": 1.0,
}


def get_weighted_api_sample(api_dict: dict, k: int = 5) -> list:
    apis = list(api_dict.values())
    if len(apis) <= k:
        return apis
    weights = []
    for api in apis:
        assessment = api.get("generality_assessment", {})
        level = assessment.get("generality_level", "Unknown")
        weights.append(LEVEL_WEIGHTS.get(level, 1.0))
    weights_arr = np.array(weights)
    probs = weights_arr / weights_arr.sum()
    chosen_indices = np.random.choice(len(apis), size=k, replace=False, p=probs)
    return [apis[i] for i in chosen_indices]


class TaskManagerProps(TypedDict):
    num_explore_threads: int
    n: int


class RewardProps(TypedDict):
    original_grader: str
    synthetic_grader: str


def get_exploration_strategy(
    name: str, strategy_args, *, tokenizer, config, llm_client, env_profile,
) -> TaskExploreStrategy:
    logger.info(f"loading exploration strategy {name}")
    if name == "random":
        return LlmRandomSamplingExploreStrategy(
            tokenizer=tokenizer, config=config, env_profile=env_profile, **strategy_args,
        )
    elif name == "api_driven":
        return ApiDrivenExploreStrategy(
            tokenizer=tokenizer, config=config, llm_client=llm_client,
            env_profile=env_profile, **strategy_args,
        )
    elif name == "bfcl":
        from anytool_agent.module.task_manager.strategies.bfcl import BFCLExploreStrategy
        return BFCLExploreStrategy(
            tokenizer=tokenizer, config=config, llm_client=llm_client, **strategy_args,
        )
    elif name == "tau2":
        from anytool_agent.module.task_manager.strategies.tau2 import Tau2ExploreStrategy
        return Tau2ExploreStrategy(
            tokenizer=tokenizer, config=config, llm_client=llm_client,
            env_profile=env_profile, **strategy_args,
        )
    else:
        raise NotImplementedError(f"exploration strategy {name} not implemented")


# =============================================================================
# ApiDrivenPipeline
# =============================================================================

class ApiDrivenPipeline:


    def __init__(self, manager, tasks, show_progress=False, resume_file=None):
        self.manager = manager
        self.tasks = tasks
        self.show_progress = show_progress
        self.mem_lock = threading.Lock()

        self.strategy_args = manager._config.task_manager.get('strategy_args', {})
        self.exploration_strategy_args = manager._config.task_manager.get('exploration_strategy_args', {})
        self.target_intra_count, self.target_cross_count = self._resolve_target_counts()

        gen_output_dir = os.environ.get("GEN_OUTPUT_DIR")
        if gen_output_dir:
            self.resume_file = os.path.join(gen_output_dir, "generated_tasks")
        else:
            self.resume_file = resume_file or '.generate_task_api'

        self._init_paths()

        self.api_knowledge = getattr(self.manager._exploration_strategy, 'api_knowledge', {})
        self.active_apps_set = getattr(
            self.manager._exploration_strategy, 'active_apps',
            set(self.api_knowledge.keys()),
        )

    def _init_paths(self):
        self.intermediate_tasks_path = f"{self.resume_file}.intermediate_tasks.jsonl"
        self.filtered_tasks_path = f"{self.resume_file}.filtered_tasks.jsonl"
        self.rejected_by_pre_filter_path = f"{self.resume_file}.rejected_by_pre_filter.jsonl"
        self.explored_tasks_path = f"{self.resume_file}.explored_tasks.jsonl"
        self.explored_high_quality_tasks_path = f"{self.resume_file}.explored_high_quality_tasks.jsonl"
        self.explored_low_quality_tasks_path = f"{self.resume_file}.explored_low_quality_tasks.jsonl"
        self.rejected_by_eval_path = f"{self.resume_file}.rejected_by_eval.jsonl"
        self.post_filtered_tasks_path = f"{self.resume_file}.post_filtered_tasks.jsonl"
        self.post_rejected_tasks_path = f"{self.resume_file}.post_rejected_tasks.jsonl"

    def _load_intermediate_tasks(self, path: str) -> List[Task]:

        tasks_list = []
        if not os.path.exists(path):
            return tasks_list

        with open(path, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    logger.error(f"[load_intermediate_tasks] JSON decode failed at {path}:{line_no}: {e}")
                    raise
                try:
                    task = Task.parse_obj(data)
                    if task.metadata is None:
                        task.metadata = {}
                    tasks_list.append(task)
                except Exception as e:
                    logger.error(f"[load_intermediate_tasks] Task parse failed at {path}:{line_no}: {e}")
                    raise

        return tasks_list

    def _load_task_objectives(self, path: str) -> List[TaskObjective]:
        objs = []
        if not os.path.exists(path):
            return objs

        seen_data_ids: set = set()
        dup_count = 0
        with open(path, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = TaskObjective.parse_obj(json.loads(line))
                    did = obj.task.metadata.get("data_id") if obj.task.metadata else None
                    if did:
                        if did in seen_data_ids:
                            dup_count += 1
                            continue
                        seen_data_ids.add(did)
                    objs.append(obj)
                except Exception as e:
                    logger.error(f"[load_task_objectives] Failed at {path}:{line_no}: {e}")
                    raise
        if dup_count:
            logger.warning(f"[load_task_objectives] {path}: Skipping {dup_count}  duplicate data_id entries")
        return objs

    def _load_rejected_eval(self) -> List[dict]:
        rejected = []
        if not os.path.exists(self.rejected_by_eval_path):
            return rejected
        with open(self.rejected_by_eval_path, 'r', encoding='utf-8') as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rejected.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.error(f"[load_rejected_eval] line {line_no}: {e}")
                    raise
        return rejected

    def _thread_safe_append(self, path: str, items: List[Any]):
        if not items:
            return
        with io_lock:
            try:
                with open(path, 'a', encoding='utf-8') as f:
                    for item in items:
                        obj = item.dict() if hasattr(item, 'dict') else item
                        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            except Exception as e:
                logger.error(f"[thread_safe_append] Failed to write to {path}: {e}")
                raise

    def _is_intra(self, metadata: dict) -> bool:
        if not metadata:
            return False
        return metadata.get("domain_type") == "intra" or "gen_intra" in metadata.get("data_id", "")

    def _is_cross(self, metadata: dict) -> bool:
        if not metadata:
            return False
        return metadata.get("domain_type") == "cross" or "gen_cross" in metadata.get("data_id", "")

    def _worker_generate_intra(self, idx: int, app_name: str, seed_task: Task) -> List[Task]:
        try:
            base_task = copy.deepcopy(seed_task)
            if base_task.metadata is None:
                base_task.metadata = {}
            base_task.metadata['thread_index'] = idx % self.manager._num_exploration_threads

            tasks = self.manager._exploration_strategy.generate_intra_task(app_name, task=base_task)
            if not tasks:
                return []

            for sub_idx, current_task in enumerate(tasks):
                current_task.metadata["data_id"] = f"gen_intra_{idx}_{int(time.time())}_{sub_idx}"
                current_task.metadata["domain_type"] = "intra"
                if 'thread_index' not in current_task.metadata:
                    current_task.metadata['thread_index'] = idx % self.manager._num_exploration_threads
            return tasks
        except Exception as e:
            import traceback
            logger.error(f"[Worker Generate Intra] Error: {e}\n{traceback.format_exc()}")
            return []

    def _worker_generate_cross(self, idx, target_apps, seed_task) -> List[Task]:
        try:
            base_task = copy.deepcopy(seed_task)
            if base_task.metadata is None:
                base_task.metadata = {}
            base_task.metadata['thread_index'] = idx % self.manager._num_exploration_threads

            tasks = self.manager._exploration_strategy.generate_cross_task(target_apps, task=base_task)
            if not tasks:
                return []

            for sub_idx, current_task in enumerate(tasks):
                current_task.metadata["data_id"] = f"gen_cross_{idx}_{int(time.time())}_{sub_idx}"
                current_task.metadata["domain_type"] = "cross"
                if 'thread_index' not in current_task.metadata:
                    current_task.metadata['thread_index'] = idx % self.manager._num_exploration_threads
            return tasks
        except Exception as e:
            logger.error(f"[Worker Generate Cross] Error: {e}")
            return []

    def _worker_explore(self, task: Task) -> Optional[TaskObjective]:





        try:
            original_thread_idx = task.metadata.get('thread_index') if task.metadata else None
            data_id = task.metadata.get("data_id", f"unknown_{random.randint(0, 1000)}")
            logger.info(f" [Explore-Worker] Starting exploration for task {data_id}")

            trajectories = self.manager._exploration_strategy.explore(task, data_id, data_id)

            if not trajectories or not trajectories[0].reward:
                logger.warning(f"️ [Explore-Worker] Task {data_id} exploration failed or reward is None")
                self._record_failed_task(task, reward_val=0.0, reason="Execution failed or reward is None")
                return None

            traj = trajectories[0]
            reward_val = traj.reward.outcome

            if task.metadata is None:
                task.metadata = {}
            task.metadata["trajectory_reward_score"] = reward_val

            # Comment out old logic, always preserve original query
            # task.metadata["use_preserved_query_for_gt"] = (reward_val >= 0.85)
            task.metadata["use_preserved_query_for_gt"] = True  # Always preserve original query
            evolved_results = self.manager._exploration_strategy.summarize(task, traj)

            if not evolved_results:
                logger.warning(
                    f"️ [Explore-Worker] Task {data_id} score={reward_val:.3f} but summarize empty"
                )
                self._record_failed_task(task, reward_val=reward_val, reason="Summarization returned empty")
                return None

            _hq_thr = float(os.environ.get("AE_HQ_THRESHOLD", "0.85"))
            for result in evolved_results:
                if result.task.metadata is None:
                    result.task.metadata = {}
                if original_thread_idx is not None:
                    result.task.metadata['thread_index'] = original_thread_idx
                result.task.metadata["original_reward_score"] = reward_val
                result.task.metadata["score_category"] = (
                    "high_quality" if reward_val >= _hq_thr else "low_quality_optimized"
                )

            if reward_val >= _hq_thr:
                # Fix Q3: discard vacuous write-intent tasks (no usable RL reward signal)
                first_result = evolved_results[0]
                meta = first_result.task.metadata or {}
                diff = meta.get("critical_gt_diff", {})

                # ===== WS1: Solvability / unambiguity gate (AE_SOLVABILITY_GATE=1) =====
                # Mirrors gold task generators' `yield Fail()` solvability + uniqueness
                # guards. Reuses the critical_gt_diff already annotated during explore
                # (zero extra cost). When the gate env is unset, fall through to the
                # original narrow vacuous-write discard below (byte-for-byte legacy).
                if _solvability_gate_enabled():
                    gate_reason = self._solvability_gate_reason(first_result, diff, data_id)
                    if gate_reason:
                        logger.warning(
                            f"️ [Solvability-Gate] Task {data_id} REJECTED: {gate_reason}"
                        )
                        self._record_gate_reject(data_id, gate_reason)
                        self._thread_safe_append(self.explored_low_quality_tasks_path, evolved_results)
                        return None
                    logger.info(f" [Explore-Worker] Task {data_id} HIGH QUALITY (score {reward_val:.3f})")
                    self._thread_safe_append(self.explored_high_quality_tasks_path, evolved_results)
                    return evolved_results[0]

                if diff.get("is_vacuous_gt") and not diff.get("answer"):
                    query_lower = (first_result.task.query or "").lower()
                    write_verbs = (
                        "delete", "remove", "send", "create", "add", "update",
                        "mark", "move", "like ", "unlike", "approve", "deny",
                        "pay ", "clear", "set ", "rename", "archive", "unarchive",
                        "follow", "unfollow", "subscribe", "unsubscribe",
                        "upload", "download", "log out", "logout", "post",
                    )
                    has_write_intent = any(v in query_lower for v in write_verbs)
                    if has_write_intent:
                        logger.warning(
                            f"️ [Explore-Worker] Task {data_id} discarded: "
                            f"vacuous_gt + write_intent (no RL signal)"
                        )
                        self._thread_safe_append(self.explored_low_quality_tasks_path, evolved_results)
                        return None

                logger.info(f" [Explore-Worker] Task {data_id} HIGH QUALITY (score {reward_val:.3f})")
                self._thread_safe_append(self.explored_high_quality_tasks_path, evolved_results)
                return evolved_results[0]
            else:
                logger.info(f" [Explore-Worker] Task {data_id} LOW QUALITY (score {reward_val:.3f})")
                self._thread_safe_append(self.explored_low_quality_tasks_path, evolved_results)
                return None

        except Exception as e:
            logger.error(f" [Explore Worker] Error processing task: {e}")
            import traceback
            logger.exception(traceback.format_exc())
            raise

    def _solvability_gate_reason(self, result, diff: dict, data_id: str) -> Optional[str]:
        """WS1 gate: return a rejection reason string, or None to keep the task.

        Rejects exactly the buckets that yield NO usable RL signal, mirroring the
        gold task generators' `yield Fail()` solvability/uniqueness guards:
          (1) zero-signal:  critical_changes empty AND answer empty   → no gradient.
          (2) ambiguous F/D: read/answer task whose answer is NOT unique across
              an independent teacher replay (only when AE_UNIQUENESS_REPLAY=1).
        """
        diff = diff or {}
        meta = result.task.metadata or {}
        no_db = not diff.get("critical_changes")
        ans = diff.get("answer")
        no_ans = ans is None or ans == "" or ans == "<<NOT_GIVEN>>"

        # (1) Zero judge signal — covers BOTH effect-less writes and read-only
        # tasks that forgot an answer. This is the full ~13% bucket.
        if no_db and no_ans:
            return "zero_db_zero_ans"

        # (2) Answer-uniqueness confirmation for read/answer types (F/D).
        # db_diff is legitimately empty here, so `answer` is the only signal —
        # confirm it is deterministic via one independent replay.
        if no_db and not no_ans and _uniqueness_replay_enabled():
            task_type = str(meta.get("task_type", "")).upper()
            if task_type in ("F", "D"):
                replay_ans = self._replay_answer(result.task, data_id)
                if replay_ans is not None and not _answers_equal(ans, replay_ans):
                    return f"ambiguous_answer(gt={ans!r},replay={replay_ans!r})"
        return None

    def _replay_answer(self, task, data_id: str):
        """Run ONE extra teacher rollout (higher temp) and return its answer, or None.

        Used only for Type F/D uniqueness confirmation. Best-effort: any failure
        returns None (treated as "could not disprove uniqueness" → keep task).
        """
        try:
            replay_task = copy.deepcopy(task)
            if replay_task.metadata is None:
                replay_task.metadata = {}
            # mark so explore() re-annotates a fresh critical_gt_diff on the copy
            replay_task.metadata.pop("critical_gt_diff", None)
            trajs = self.manager._exploration_strategy.explore(
                replay_task, f"{data_id}__uniq", f"{data_id}__uniq"
            )
            if not trajs:
                return None
            rdiff = (replay_task.metadata or {}).get("critical_gt_diff", {}) or {}
            return rdiff.get("answer")
        except Exception as e:
            logger.warning(f"[Solvability-Gate] uniqueness replay failed for {data_id}: {e}")
            return None

    def _record_gate_reject(self, data_id: str, reason: str) -> None:
        """Append a per-reason counter line for the solvability gate (telemetry)."""
        try:
            path = f"{self.resume_file}.solvability_gate_rejects.jsonl"
            with io_lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"data_id": data_id, "reason": reason},
                                       ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _record_failed_task(self, task: Task, reward_val: float, reason: str) -> None:
        failed_task_obj = task.copy() if hasattr(task, 'copy') else copy.deepcopy(task)
        for field, default in [
            ('ground_truth', getattr(task, 'ground_truth', '')),
            ('raw_trajectory', getattr(task, 'raw_trajectory', None)),
            ('origin_ground_truth', getattr(task, 'origin_ground_truth', None)),
            ('origin_query', getattr(task, 'origin_query', getattr(task, 'query', ''))),
            ('metrics', getattr(task, 'metrics', {})),
        ]:
            if not hasattr(failed_task_obj, field):
                setattr(failed_task_obj, field, default)

        if not hasattr(failed_task_obj, 'evaluator') or getattr(task, 'evaluator', 'env') == 'env':
            failed_task_obj.evaluator = 'synthetic'
        else:
            failed_task_obj.evaluator = getattr(task, 'evaluator', 'synthetic')

        reject_info = {
            "task": failed_task_obj.dict() if hasattr(failed_task_obj, 'dict') else failed_task_obj.__dict__,
            "reward": reward_val,
            "reason": reason,
        }
        self._thread_safe_append(self.rejected_by_eval_path, [reject_info])

    def _run_post_filter_on_new_high_quality(
        self,
        new_high_quality_objs: List[TaskObjective],
        processed_post_ids: set,
        CHUNK_SIZE: int = 50,
    ) -> List[TaskObjective]:






        pending = [
            obj for obj in new_high_quality_objs
            if obj.task.metadata and obj.task.metadata.get("data_id") not in processed_post_ids
        ]
        if not pending:
            return []

        logger.info(f" [PostFilter] new high-quality tasks this round: {len(pending)} ; starting post-filtering...")
        survivors_all = []

        for i in range(0, len(pending), CHUNK_SIZE):
            chunk = pending[i: i + CHUNK_SIZE]
            chunk_survivors = self.manager._apply_filters_with_report(
                chunk, self.manager._post_filter, "Post-Filter"
            )
            chunk_survivor_ids = {
                s.task.metadata.get("data_id") for s in chunk_survivors if s.task.metadata
            }
            chunk_rejected = [
                t for t in chunk
                if t.task.metadata and t.task.metadata.get("data_id") not in chunk_survivor_ids
            ]

            self._thread_safe_append(self.post_filtered_tasks_path, chunk_survivors)
            if chunk_rejected:
                reject_infos = [
                    {
                        "task": t.dict() if hasattr(t, 'dict') else t.__dict__,
                        "reason": "Failed LLM Post-Filter",
                    }
                    for t in chunk_rejected
                ]
                self._thread_safe_append(self.post_rejected_tasks_path, reject_infos)

            for obj in chunk:
                if obj.task.metadata:
                    processed_post_ids.add(obj.task.metadata.get("data_id"))

            survivors_all.extend(chunk_survivors)
            logger.info(
                f" [PostFilter] chunk {i//CHUNK_SIZE + 1}: "
                f"input {len(chunk)}, passed {len(chunk_survivors)}, "
                f"rejected {len(chunk_rejected)}"
            )

        return survivors_all

    def _resolve_target_counts(self) -> tuple:
        """Accepted-task budget. Explicit targets win. If both are 0, use task_manager.n.

        A zero/zero budget used to satisfy the stop condition immediately, so
        `run_data_synthesis.sh` exited without generating anything.
        """
        intra = int(self.exploration_strategy_args.get("target_intra_count", 0) or 0)
        cross = int(self.exploration_strategy_args.get("target_cross_count", 0) or 0)
        if intra <= 0 and cross <= 0:
            budget = int(getattr(self.manager, "_n", 0) or 0)
            if budget > 0:
                cross = max(1, budget // 3)
                intra = max(0, budget - cross)
                logger.info(
                    f"[Pipeline] target counts are 0; using task_manager.n={budget} "
                    f"as the accepted-task budget (intra={intra}, cross={cross})."
                )
        return intra, cross

    def run(self) -> List[TaskObjective]:
        logger.info("=== Starting API-Driven Pipeline (Resume Enabled) ===")
        if self.target_intra_count <= 0 and self.target_cross_count <= 0:
            logger.info("[Pipeline] synthesis budget is 0; not generating tasks.")
            return []

        logger.info("=== Phase 0: Processing Pre-existing High-Quality Tasks ===")

        legacy_explored_objs = self._load_task_objectives(self.explored_tasks_path)
        high_quality_objs = self._load_task_objectives(self.explored_high_quality_tasks_path)
        low_quality_objs = self._load_task_objectives(self.explored_low_quality_tasks_path)

        all_high_quality_objs = []
        for obj in legacy_explored_objs:
            score = obj.task.metadata.get("original_reward_score", 0) if obj.task.metadata else 0
            if score >= 0.9:
                all_high_quality_objs.append(obj)
            else:
                logger.info(
                    f" [PostFilter-Skip] Legacy task "
                    f"{obj.task.metadata.get('data_id', 'unknown')} skipped (score: {score:.3f})"
                )
        all_high_quality_objs.extend(high_quality_objs)

        for obj in low_quality_objs:
            score = obj.task.metadata.get("original_reward_score", 0) if obj.task.metadata else 0
            logger.info(
                f" [PostFilter-Skip] Low-quality task "
                f"{obj.task.metadata.get('data_id', 'unknown')} skipped (score: {score:.3f})"
            )

        post_filtered_objs = self._load_task_objectives(self.post_filtered_tasks_path)

        rejected_post_ids: set = set()
        if os.path.exists(self.post_rejected_tasks_path):
            with open(self.post_rejected_tasks_path, 'r', encoding='utf-8') as f:
                for line_no, line in enumerate(f, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        task_id = data.get("task", {}).get("metadata", {}).get("data_id")
                        if task_id:
                            rejected_post_ids.add(task_id)
                    except json.JSONDecodeError as e:
                        logger.error(f"[post_rejected] line {line_no}: {e}")
                        raise

        _sft_traj_path = os.path.join(
            os.environ.get("GEN_OUTPUT_DIR", "."), "sft_distill_trajectories.jsonl"
        )
        _sft_saved_task_ids: set = set()
        if os.path.exists(_sft_traj_path):
            with open(_sft_traj_path, 'r', encoding='utf-8') as _f:
                for _line in _f:
                    _line = _line.strip()
                    if _line:
                        try:
                            _d = json.loads(_line)
                            if _d.get("task_id"):
                                _sft_saved_task_ids.add(_d["task_id"])
                        except Exception:
                            pass
        _n_post_filtered = len(post_filtered_objs)
        _n_sft_saved = len(_sft_saved_task_ids)
        if _n_post_filtered > 0 or _n_sft_saved > 0:
            logger.info(
                f" [SFT-Check] sft_distill_trajectories.jsonl={_n_sft_saved}  entries (written by ENABLE_SFT_DISTILL distillation), "
                f"post_filtered_tasks={_n_post_filtered} entries"
            )

        _all_post_filtered_task_ids = {t.task.task_id for t in post_filtered_objs}
        _all_post_filtered_data_ids = {
            t.task.metadata.get("data_id") for t in post_filtered_objs if t.task.metadata
        }
        processed_post_ids: set = (
            _all_post_filtered_task_ids
            | _all_post_filtered_data_ids
            | rejected_post_ids
        )

        pending_post = [
            t for t in all_high_quality_objs
            if t.task.metadata and t.task.metadata.get("data_id") not in processed_post_ids
        ]

        if pending_post:
            logger.info(f" {len(pending_post)}  historical high-scoring tasks pending post-filtering (including supplemental SFT trajectories)...")
            new_survivors = self._run_post_filter_on_new_high_quality(
                pending_post, processed_post_ids
            )
            post_filtered_objs.extend(new_survivors)
        else:
            logger.info(" All historical high-scoring tasks have completed post-filtering.")

        post_filtered_objs = self._load_task_objectives(self.post_filtered_tasks_path)

        intra_count = sum(1 for t in post_filtered_objs if self._is_intra(t.task.metadata))
        cross_count = sum(1 for t in post_filtered_objs if self._is_cross(t.task.metadata))
        logger.info(
            f" Phase0  post-statistics: [Intra] {intra_count}/{self.target_intra_count} "
            f"| [Cross] {cross_count}/{self.target_cross_count}"
        )

        if intra_count >= self.target_intra_count and cross_count >= self.target_cross_count:
            logger.info(" Target count reached; skipping exploration generation.")
            return self._save_final(post_filtered_objs)

        valid_apps = [
            app for app in sorted(self.active_apps_set)
            if self.api_knowledge.get(app, {}).get("apis")
        ]
        if not valid_apps:
            if self.active_apps_set:
                valid_apps = sorted(self.active_apps_set)
                logger.info(f"[Pipeline] api_knowledge  is empty; BFCL mode uses active_apps_set: {valid_apps}")
            else:
                return []

        MAX_SUPP_LOOPS = 3

        for loop_idx in range(MAX_SUPP_LOOPS):
            legacy_explored_objs = self._load_task_objectives(self.explored_tasks_path)
            high_quality_objs    = self._load_task_objectives(self.explored_high_quality_tasks_path)
            low_quality_objs     = self._load_task_objectives(self.explored_low_quality_tasks_path)
            post_filtered_objs   = self._load_task_objectives(self.post_filtered_tasks_path)

            intra_count = sum(1 for t in post_filtered_objs if self._is_intra(t.task.metadata))
            cross_count = sum(1 for t in post_filtered_objs if self._is_cross(t.task.metadata))

            rejected_eval    = self._load_rejected_eval()
            generated_tasks  = self._load_intermediate_tasks(self.intermediate_tasks_path)

            processed_eval_ids = (
                {
                    t.task.metadata.get("data_id")
                    for t in legacy_explored_objs + high_quality_objs + low_quality_objs
                    if t.task.metadata
                }
                | {
                    t.get("task", {}).get("metadata", {}).get("data_id")
                    for t in rejected_eval
                }
            )

            pending_explore = [
                t for t in generated_tasks
                if t.metadata and t.metadata.get("data_id") not in processed_eval_ids
            ]

            intra_pending = sum(1 for t in pending_explore if self._is_intra(t.metadata))
            cross_pending = sum(1 for t in pending_explore if self._is_cross(t.metadata))

            intra_deficit = max(0, self.target_intra_count - intra_count)
            cross_deficit  = max(0, self.target_cross_count  - cross_count)

            logger.info(f"--- Pipeline Round {loop_idx+1}/{MAX_SUPP_LOOPS} ---")
            logger.info(
                f" [Intra] post={intra_count}/{self.target_intra_count}, pending={intra_pending} "
                f"| [Cross] post={cross_count}/{self.target_cross_count}, pending={cross_pending}"
            )

            if intra_count >= self.target_intra_count and cross_count >= self.target_cross_count:
                logger.info(" Target met; exiting the exploration-replenishment loop.")
                break

            if intra_deficit > 0 or cross_deficit > 0:
                buffer_factor = float(os.environ.get("AE_BUFFER_FACTOR", "2.0"))
                intra_to_generate     = int(intra_deficit * buffer_factor)
                cross_to_generate     = int(cross_deficit * buffer_factor)
                effective_intra_needed = max(0, intra_to_generate - intra_pending)
                effective_cross_needed = max(0, cross_to_generate  - cross_pending)

                logger.info(
                    f" Generate: Intra {effective_intra_needed}  entries, Cross {effective_cross_needed} entries"
                )

                if effective_intra_needed > 0 or effective_cross_needed > 0:
                    with ThreadPoolExecutor(max_workers=self.manager._num_exploration_threads) as pool:
                        futures = []
                        for i in range(effective_intra_needed):
                            app = self.manager._exploration_strategy.sample_intra_app()
                            seed = self.tasks[i % len(self.tasks)]
                            futures.append(
                                pool.submit(self._worker_generate_intra, loop_idx * 10000 + i, app, seed)
                            )
                        for i in range(effective_cross_needed):
                            target_apps = self.manager._exploration_strategy.sample_cross_combination()
                            seed = self.tasks[i % len(self.tasks)]
                            futures.append(
                                pool.submit(self._worker_generate_cross, loop_idx * 10000 + i, target_apps, seed)
                            )

                        target_success_count = effective_intra_needed + effective_cross_needed
                        with tqdm(total=target_success_count, desc=f"R{loop_idx+1} Generation") as pbar:
                            for f in as_completed(futures):
                                res = f.result()
                                if res:
                                    self._thread_safe_append(self.intermediate_tasks_path, res)
                                    pending_explore.extend(res)
                                    pbar.update(1)
            else:
                logger.info("⏩ Pending queue is sufficient; skipping generation.")

            if pending_explore:
                logger.info(f" Environment exploration: {len(pending_explore)} tasks")

                new_high_quality_objs: List[TaskObjective] = []
                new_hq_lock = threading.Lock()

                def _explore_and_collect(task: Task) -> None:
                    result = self._worker_explore(task)
                    if result is not None:
                        with new_hq_lock:
                            new_high_quality_objs.append(result)

                with ThreadPoolExecutor(max_workers=self.manager._num_exploration_threads) as pool:
                    futures = [pool.submit(_explore_and_collect, t) for t in pending_explore]
                    for _ in tqdm(
                        as_completed(futures),
                        total=len(futures),
                        desc=f"R{loop_idx+1} Explore",
                    ):
                        pass

                if new_high_quality_objs:
                    logger.info(
                        f" [PostFilter] explore produced {len(new_high_quality_objs)}  high-quality tasks; "
                        f"starting immediate post-filtering..."
                    )
                    new_survivors = self._run_post_filter_on_new_high_quality(
                        new_high_quality_objs, processed_post_ids
                    )
                    logger.info(
                        f" [PostFilter] post-filtering complete this round: "
                        f"input {len(new_high_quality_objs)}, passed {len(new_survivors)}, "
                        f"rejected {len(new_high_quality_objs) - len(new_survivors)}"
                    )

                    new_intra = sum(1 for t in new_survivors if self._is_intra(t.task.metadata))
                    new_cross = sum(1 for t in new_survivors if self._is_cross(t.task.metadata))
                    intra_count += new_intra
                    cross_count += new_cross
                    logger.info(
                        f" new survivors this round: Intra +{new_intra} → {intra_count}/{self.target_intra_count} "
                        f"| Cross +{new_cross} → {cross_count}/{self.target_cross_count}"
                    )
                else:
                    logger.warning(f"️ [PostFilter] explore produced no high-quality tasks this round.")
            else:
                logger.info("⏩ No tasks pending exploration; skipping the explore stage.")

            if intra_count >= self.target_intra_count and cross_count >= self.target_cross_count:
                logger.info(" Target met after post-filtering this round; exiting replenishment early.")
                break

        post_filtered_final = self._load_task_objectives(self.post_filtered_tasks_path)
        intra_final = sum(1 for t in post_filtered_final if self._is_intra(t.task.metadata))
        cross_final = sum(1 for t in post_filtered_final if self._is_cross(t.task.metadata))
        logger.info(
            f" Pipeline complete. Final survivor count: {len(post_filtered_final)} "
            f"(Intra: {intra_final}/{self.target_intra_count}, "
            f"Cross: {cross_final}/{self.target_cross_count})"
        )
        return self._save_final(post_filtered_final)

    def _save_final(self, final_survivors: List[TaskObjective]) -> List[TaskObjective]:
        seen_data_ids: set = set()
        deduped: List[TaskObjective] = []
        for obj in final_survivors:
            did = obj.task.metadata.get("data_id") if obj.task.metadata else None
            if did:
                if did in seen_data_ids:
                    continue
                seen_data_ids.add(did)
            deduped.append(obj)
        if len(deduped) < len(final_survivors):
            logger.info(f" [SaveFinal] Deduplication: {len(final_survivors)} → {len(deduped)} entries")
        final_survivors = deduped

        if is_sft_distill_enabled() and final_survivors:
            try:
                run_rl_aligned_distill_rollouts(
                    final_survivors,
                    config=self.manager._config,
                    tokenizer=self.manager._tokenizer,
                    exploration_strategy=self.manager._exploration_strategy,
                )
            except Exception as e:
                logger.error(f"[SFT-Distill] Distillation stage failed (does not affect main artifact writing): {e}")

        output_dir = os.environ.get("GEN_OUTPUT_DIR", "")
        output_file = (
            os.path.join(output_dir, "tasks_explored.train.json")
            if output_dir else "tasks_explored.train.json"
        )

        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(
                    [obj.dict() if hasattr(obj, 'dict') else obj for obj in final_survivors],
                    f, ensure_ascii=False, indent=2,
                )
            logger.info(f" Golden dataset saved to: {output_file} (total: {len(final_survivors)})")
        except Exception as e:
            logger.error(f" Failed to write {output_file}  failed: {e}")
            raise

        return final_survivors


# =============================================================================
# =============================================================================

class TaskManager(object):


    def __init__(
        self,
        config: DictConfig,
        exploration_strategy: str,
        env_profile: EnvProfile,
        exploration_strategy_args,
        llm_client: LlmClient,
        old_retrival: TaskObjectiveRetrieval,
        mixture_strategy: MixtureStrategy,
        reward_config: RewardProps,
        tokenizer,
        env_service_url: str,
        agent_flow: Optional[AgentFlow] = None,
        env_worker: Optional[Any] = None,
        **kwargs: Unpack[TaskManagerProps],
    ):
        self._config = config
        self._tokenizer = tokenizer
        self._exploration_strategy = get_exploration_strategy(
            exploration_strategy,
            exploration_strategy_args,
            tokenizer=tokenizer,
            config=config,
            llm_client=llm_client,
            env_profile=env_profile,
        )
        self._llm_client = llm_client
        self._old_retrival = old_retrival
        self._mixture_strategy = mixture_strategy
        self._reward_config = reward_config
        self._env_service_url = env_service_url
        self._num_exploration_threads = kwargs.get("num_explore_threads", 5)
        self._n = kwargs.get("n", 1)
        self._already_loaded_target_file = False

        self.agent_flow = agent_flow
        self.env_worker = env_worker

        self._post_filter: list = [
            LlmFilter(env_service_url, llm_client, self._num_exploration_threads,
                      tokenizer=tokenizer, config=config),
        ]

        self._tasks: List[Task] = []
        self._hindsight_file_offset = 0
        self._hindsight_file_path = self._config.task_manager.get(
            'exploration_strategy_args', {}
        ).get(
            'hindsight_data_path',
            './tasks_explored/hindsight_supplement.jsonl',
        )

    @property
    def seed_tasks(self):
        return self._tasks

    @property
    def seed_task_objectives(self):
        return [TaskObjective(task=task, confidence=1.0, reward=None) for task in self.seed_tasks]

    def load_tasks(self, tasks: Sequence[Task]):
        for task in tasks:
            assert task.query is None, f"Task to load {task.task_id} must have query set to None"
        self._tasks.extend(tasks)
        logger.info(f"loaded tasks, #tasks={len(self._tasks)}")

    def load_tasks_from_dataset(self, dataset: RLHFDataset, *, env_type: str):
        new_tasks = adapter.convert_to_tasks(
            dataset, env_type=env_type, grader=self._reward_config["original_grader"]
        )
        for task in new_tasks:
            assert task.query is None, f"Task from dataset {task.task_id} must have query set to None"
        self._tasks.extend(new_tasks)
        logger.info(f"loaded tasks from dataset, #tasks={len(self._tasks)}")

    @staticmethod
    def _load_appworld_ground_truth(task_id: str) -> Optional[str]:
        """Read compiled_solution.py from AppWorld data for process reward computation."""
        gt_path = os.path.join(
            "env_service", "environments", "appworld", "data",
            "tasks", task_id, "ground_truth", "compiled_solution.py",
        )
        if not os.path.isfile(gt_path):
            return None
        try:
            with open(gt_path, "r", encoding="utf-8") as f:
                return f.read()
        except Exception:
            return None

    @staticmethod
    def _load_bfcl_gt_map() -> Optional[dict]:
        """Build {task_id: ground_truth_json_str} for BFCL generated tasks (R2 fix).

        The env profile only returns task IDs; the GT lives in the generated-task
        JSONL pointed to by BFCL_GEN_DATA_PATH (same file env_service reads, see
        env_service/environments/bfcl/bfcl_env.py:_load_test_case). The grader's
        BFCLProcess._load_gt_from_ground_truth_str expects a JSON string of the
        per-turn call sequence, which is exactly the `expected_tool_calls` field.

        Without this, env-pool BFCL tasks get ground_truth=None -> gt_functions
        empty -> process reward dead for ~83% of the training pool (R2).
        Built once per load (O(file)) to avoid re-scanning the file per task.
        """
        gen_path = os.getenv("BFCL_GEN_DATA_PATH")
        if not gen_path or not os.path.isfile(gen_path):
            logger.warning(
                f"[BFCL GT] BFCL_GEN_DATA_PATH unset or missing ({gen_path}); "
                f"env-pool BFCL tasks will have no process-reward GT."
            )
            return None
        gt_map: dict = {}
        try:
            with open(gen_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    tid = data.get("id")
                    gt = data.get("expected_tool_calls")
                    if tid and gt:
                        gt_map[tid] = json.dumps(gt)
        except Exception as e:
            logger.warning(f"[BFCL GT] failed to build GT map from {gen_path}: {e}")
            return None
        logger.info(f"[BFCL GT] loaded {len(gt_map)} generated-task GTs from {gen_path}")
        return gt_map

    @staticmethod
    def _load_tau2_gt_map() -> Optional[dict]:
        """Build {task_id: ground_truth_json_str} for τ²-bench tasks.

        τ² task IDs are encoded as ``{domain}__{local_id}`` (e.g. ``retail__0``).
        The GT (``evaluation_criteria.actions``) lives in the τ² data directory's
        ``tasks.json`` per domain. We read all domains' tasks.json once and build
        a map so the tau2_process reward calculator can match GT tool calls.

        The ground_truth is a JSON string of:
        ``[{"name": str, "arguments": dict, "action_id": str}, ...]``
        (exactly ``evaluation_criteria.actions``).
        """
        data_dir = os.getenv("TAU2_DATA_DIR")
        if not data_dir:
            # fallback to the vendored path
            data_dir = os.path.join(
                "env_service", "environments", "tau2", "tau2-bench", "data"
            )
        domains_dir = os.path.join(data_dir, "tau2", "domains")
        if not os.path.isdir(domains_dir):
            logger.warning(
                f"[Tau2 GT] τ² domains dir not found: {domains_dir}; "
                f"τ² tasks will have no process-reward GT."
            )
            return None

        gt_map: dict = {}
        for domain in ("retail", "airline", "mock"):
            tasks_file = os.path.join(domains_dir, domain, "tasks.json")
            if not os.path.isfile(tasks_file):
                continue
            try:
                with open(tasks_file, "r", encoding="utf-8") as f:
                    tasks = json.load(f)
                for task in tasks:
                    tid = str(task.get("id", "")).strip()
                    if not tid:
                        continue
                    ec = task.get("evaluation_criteria", {})
                    actions = ec.get("actions") if isinstance(ec, dict) else None
                    if actions:
                        gt_map[f"{domain}__{tid}"] = json.dumps(actions, ensure_ascii=False)
            except Exception as e:
                logger.warning(f"[Tau2 GT] failed to read {tasks_file}: {e}")

        logger.info(f"[Tau2 GT] loaded {len(gt_map)} τ² task GTs from {domains_dir}")
        return gt_map

    def load_tasks_from_environment(
        self, env: EnvClient, *, env_type: str, split: str, params: Optional[dict] = None,
        grader_override: Optional[str] = None,
    ) -> int:
        try:
            response = env.get_env_profile(env_type, split, params)
        except requests.exceptions.RequestException as e:
            logger.error(f"failed to load tasks from environment: {e}")
            raise

        evaluator = grader_override if grader_override is not None else self._reward_config["original_grader"]
        new_tasks = []
        gt_loaded = 0
        # R2 fix: preload BFCL generated-task GT map once (O(file) instead of O(N*file)).
        bfcl_gt_map = self._load_bfcl_gt_map() if env_type == "bfcl" else None
        # τ²: preload GT from evaluation_criteria.actions
        tau2_gt_map = self._load_tau2_gt_map() if env_type == "tau2" else None
        for x in response:
            tid = str(x)
            ground_truth = None
            if env_type == "appworld":
                ground_truth = self._load_appworld_ground_truth(tid)
                if ground_truth:
                    gt_loaded += 1
            elif env_type == "bfcl" and bfcl_gt_map is not None:
                ground_truth = bfcl_gt_map.get(tid)
                if ground_truth:
                    gt_loaded += 1
            elif env_type == "tau2" and tau2_gt_map is not None:
                ground_truth = tau2_gt_map.get(tid)
                if ground_truth:
                    gt_loaded += 1
            new_tasks.append(Task(
                task_id=tid,
                env_type=env_type,
                open_query=False,
                evaluator=evaluator,
                ground_truth=ground_truth,
            ))
        for task in new_tasks:
            assert task.query is None, f"Newly loaded environment task {task.task_id} must have query set to None"
        self._tasks.extend(new_tasks)
        logger.info(
            f"loaded tasks from environment, #new_tasks={len(new_tasks)}, total={len(self._tasks)}"
            + (f", ground_truth_loaded={gt_loaded}" if gt_loaded else "")
        )
        return len(new_tasks)

    def load_new_hindsight_tasks(self, file_path: Optional[str] = None) -> int:
        target_path = file_path or self._hindsight_file_path
        if not os.path.exists(target_path):
            return 0

        new_tasks = []
        try:
            with open(target_path, 'r', encoding='utf-8') as f:
                f.seek(self._hindsight_file_offset)
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError as e:
                        logger.error(f"[hindsight] JSON decode failed: {e}")
                        raise

                    task_id = data['task_id']
                    env_sandbox_id = data.get('env_sandbox_id', task_id)

                    task = Task(
                        task_id=env_sandbox_id,
                        query=data['query'],
                        env_type="hindsight",
                        open_query=True,
                        evaluator=self._reward_config.get("synthetic_grader", "default"),
                        extra_info={"ground_truth": data.get('ground_truth')},
                    )
                    task.metadata = {"env_sandbox_id": task_id, "original_task_id": task_id}
                    new_tasks.append(task)
                self._hindsight_file_offset = f.tell()
        except Exception as e:
            logger.error(f"Failed to load hindsight tasks: {e}")
            raise

        if new_tasks:
            self._tasks.extend(new_tasks)
            return len(new_tasks)
        return 0

    def _compute_tasks_hash(self, tasks: Sequence[Task]) -> str:

        parts = []
        for task in tasks:
            query_hash = hashlib.md5((task.query or "").encode()).hexdigest()[:8]
            gt_hash = hashlib.md5((getattr(task, 'ground_truth', '') or "").encode()).hexdigest()[:8]
            parts.append(f"{task.task_id}:{task.env_type}:{query_hash}:{gt_hash}")
        combined_str = "|".join(parts)
        return hashlib.md5(combined_str.encode()).hexdigest()

    def _get_item_identifier(self, item: Any) -> str:
        if isinstance(item, TaskObjective):
            return item.task.task_id
        elif isinstance(item, Task):
            return item.task_id
        elif isinstance(item, dict):
            return item.get("task_id", str(id(item)))
        else:
            return str(id(item))

    def _get_item_desc(self, item: Any) -> str:
        task = item.task if isinstance(item, TaskObjective) else (item if isinstance(item, Task) else None)
        if task:
            return f"[Query]: {task.query}" if task.query else f"[ID]: {task.task_id} (No Query)"
        return str(item)[:100]

    def _apply_filters_with_report(self, items, filters, stage_name):
        if not items:
            return []
        current_items = items
        if len(current_items) > 0:
            logger.info(f"️ [{stage_name}] initial count: {len(current_items)}")
        for f in filters:
            filter_name = f.__class__.__name__
            before_count = len(current_items)
            before_map = {self._get_item_identifier(item): item for item in current_items}
            current_items = f.filter(current_items)
            after_count = len(current_items)
            dropped_count = before_count - after_count
            if dropped_count > 0:
                logger.warning(
                    f" [Filter: {filter_name}] rejected {dropped_count}  (passed: {after_count})"
                )
                after_ids = set(self._get_item_identifier(item) for item in current_items)
                dropped_items = [
                    item for uid, item in before_map.items() if uid not in after_ids
                ]
                for i, dropped in enumerate(dropped_items[:2]):
                    logger.warning(f"   -> Example rejected sample #{i+1}: {self._get_item_desc(dropped)}")
            else:
                logger.info(f" [Filter: {filter_name}] All passed (passed: {after_count})")
        return current_items

    def generate_task(
        self, tasks: Sequence[Task], *, show_progress: bool = False, resume_file: Optional[str] = None,
    ) -> List[TaskObjective]:
        gen_output_dir = os.environ.get("GEN_OUTPUT_DIR", "")
        target_file = (
            os.path.join(gen_output_dir, "tasks_explored.train.json")
            if gen_output_dir else "tasks_explored.train.json"
        )

        if os.path.exists(target_file):
            if getattr(self, "_already_loaded_target_file", False):
                return []

            total_results = []
            try:
                with open(target_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content.startswith('['):
                        data_list = json.loads(content)
                        for item in data_list:
                            total_results.append(TaskObjective.parse_obj(item))
                    else:
                        for line_no, line in enumerate(content.split('\n'), start=1):
                            if not line.strip():
                                continue
                            try:
                                total_results.append(TaskObjective.parse_obj(json.loads(line)))
                            except Exception as e:
                                logger.error(f"[short-circuit load] line {line_no}: {e}")
                                raise
            except Exception as e:
                logger.error(f" Failed to read or parse {target_file}  failed: {e}")
                raise

            if total_results:
                logger.info(f" [shortcut mount] Detected {target_file}; loading {len(total_results)}  archived entries.")
                self._already_loaded_target_file = True
                return total_results
            else:
                logger.warning(
                    f"️  [shortcut mount] {target_file} exists but is empty (0 entries)，"
                    f"falling through to the normal explore+distill flow."
                )

        strategy_type = (
            "api_driven"
            if isinstance(self._exploration_strategy, ApiDrivenExploreStrategy)
            else "random"
        )
        try:
            from anytool_agent.module.task_manager.strategies.bfcl import BFCLExploreStrategy
            if isinstance(self._exploration_strategy, BFCLExploreStrategy):
                strategy_type = "api_driven"
        except ImportError:
            pass
        try:
            from anytool_agent.module.task_manager.strategies.tau2 import Tau2ExploreStrategy
            if isinstance(self._exploration_strategy, Tau2ExploreStrategy):
                strategy_type = "api_driven"
        except ImportError:
            pass
        if strategy_type == "api_driven":
            pipeline = ApiDrivenPipeline(self, tasks, show_progress, resume_file)
            return pipeline.run()
        else:
            return self._generate_task_random(
                tasks, show_progress=show_progress, resume_file=resume_file
            )

    def _generate_task_random(self, tasks, *, show_progress=False, resume_file=None):
        if resume_file is None:
            resume_file = '.generate_task.checkpoint.json'
        current_tasks_hash = self._compute_tasks_hash(tasks)
        res = []
        processed_indices = set()

        if resume_file and os.path.exists(resume_file):
            try:
                with open(resume_file, 'r') as f:
                    checkpoint = json.load(f)
                    if checkpoint.get('tasks_hash') != current_tasks_hash:
                        logger.warning(
                            f"[checkpoint] tasks_hash mismatch, removing {resume_file}"
                        )
                        os.remove(resume_file)
                    else:
                        res = [
                            TaskObjective.parse_raw(json.dumps(obj))
                            for obj in checkpoint.get('results', [])
                        ]
                        processed_indices = {int(i) for i in checkpoint.get('processed_indices', [])}
            except Exception as e:
                logger.error(f"[checkpoint] Failed to load {resume_file}: {e}")
                raise

        task_q = list(copy.copy(tasks)) * self._n
        parallel_num = max(1, min(self._num_exploration_threads, len(tasks)))

        with ThreadPoolExecutor(max_workers=self._num_exploration_threads) as pool:
            batch_indices = list(range(0, len(task_q), parallel_num))
            for idx, i in enumerate(tqdm(batch_indices, desc="generating tasks (random)", disable=not show_progress)):
                if idx in processed_indices:
                    continue
                futures = [
                    pool.submit(self._explore_and_summarize, task, "unknown", "unknown")
                    for task in task_q[i: i + parallel_num]
                ]
                batch_filtered = sum([future.result() for future in futures], [])
                res.extend(batch_filtered)

                self._old_retrival.reset()
                for j in batch_filtered:
                    self._old_retrival.add_objective(j)
                processed_indices.add(idx)
                if resume_file:
                    self._save_checkpoint(
                        resume_file, res, processed_indices, len(batch_indices), current_tasks_hash
                    )

        return self._apply_post_filter(res)

    def _save_checkpoint(self, path, results, processed_indices, total, hash_val):
        try:
            checkpoint_data = {
                'results': [obj.dict() for obj in results],
                'processed_indices': list(processed_indices),
                'total_batches': total,
                'tasks_hash': hash_val,
                'timestamp': time.time(),
            }
            with open(path, 'w') as f:
                json.dump(checkpoint_data, f, indent=2)
        except Exception as e:
            logger.error(f"[checkpoint] Failed to save {path}: {e}")
            raise

    def _apply_post_filter(self, res):
        cnt_before = len(res)
        res = self._apply_filters_with_report(res, self._post_filter, "PostProcess-LLM")
        logger.info(f"Post-filtering complete: before={cnt_before}, after={len(res)}")
        random.shuffle(res)
        return res

    def _explore_and_summarize(self, task: Task, data_id: str, rollout_id: str) -> List[TaskObjective]:





        try:
            trajectories = self._step_explore(task, data_id, rollout_id)
            task_objectives = sum(
                [self._step_summarize(task, trajectory) for trajectory in trajectories],
                [],
            )
            filtered_objectives = [obj for obj in task_objectives if obj.task.open_query]
            return filtered_objectives
        except Exception as e:
            logger.error(f"[explore_and_summarize] Failed for task {task.task_id}: {e}")
            raise

    _exlore_and_summarize = _explore_and_summarize

    def _step_explore(self, task: Task, data_id: str, rollout_id: str) -> List[Trajectory]:
        return self._exploration_strategy.explore(task, data_id, rollout_id)

    def _step_summarize(self, task: Task, trajectory: Trajectory) -> List[TaskObjective]:
        return self._exploration_strategy.summarize(task, trajectory)


# =============================================================================
# =============================================================================

class FullDataset(Dataset):
    def __init__(
        self, manager, mixture_strategy, reward_config, cache_path=None,
        *, tokenizer, config, processor,
    ):
        self._manager = manager
        self._tasks = self._manager.seed_task_objectives
        self._mixture_strategy = mixture_strategy
        self._reward_config = reward_config
        self._cache_path = cache_path

        self._tokenizer = tokenizer
        self._config = config
        self._processor = processor

        self._objectives = []
        self._synthetic_objectives = []

        if self._mixture_strategy.need_synthetic:
            logger.info("Preparing synthetic task data...")
            if self._cache_path is not None and os.path.exists(self._cache_path):
                self.load_from_file()
            else:
                self.reload_new_task()
                if self._cache_path is not None:
                    self.save_to_file()

        self._rebuild_dataset()

    def _rebuild_dataset(self):
        self._objectives = self._mixture_strategy.mix_data(self._synthetic_objectives, self._tasks)
        if len(self._objectives) == 0:
            logger.error("[FATAL] No training data is available!")
            raise ValueError(
                "Dataset is empty. Please check env_service status or disable debug_log."
            )
        self._dataset = to_rl_dataset(
            self._objectives, self._tokenizer, self._config, self._processor
        )

    def update(self):
        self._rebuild_dataset()

    def set_mixture_strategy(self, strategy):
        self._mixture_strategy = strategy

    def save_to_file(self):
        assert self._cache_path is not None
        try:
            with open(self._cache_path, "w") as f:
                f.writelines([ob.json() + "\n" for ob in self._synthetic_objectives])
        except Exception as e:
            logger.error(f"[FullDataset.save_to_file] Failed to write {self._cache_path}: {e}")
            raise

    def load_from_file(self):
        if self._cache_path is None:
            return
        if not os.path.exists(self._cache_path):
            raise FileNotFoundError(f"Cache file not found: {self._cache_path}")

        with open(self._cache_path, "r") as f:
            content = f.read().strip()

        self._synthetic_objectives = []
        if content.startswith('['):
            data_list = json.loads(content)
        else:
            data_list = []
            for line_no, line in enumerate(content.split('\n'), start=1):
                if not line.strip():
                    continue
                try:
                    data_list.append(json.loads(line))
                except json.JSONDecodeError as e:
                    logger.error(f"[FullDataset.load_from_file] line {line_no}: {e}")
                    raise

        for t in data_list:
            if 'open_query' not in t['task']:
                t['task']['open_query'] = True
            tmp = TaskObjective.parse_obj(t)
            if tmp.ground_truth is None:
                tmp.ground_truth = t.get('ground_truth')
            self._synthetic_objectives.append(tmp)

        if self._synthetic_objectives is None:
            self._synthetic_objectives = []

        for item in self._synthetic_objectives:
            item.task.evaluator = self._reward_config["synthetic_grader"]

    def reload_new_task(self):
        result = self._manager.generate_task(
            [x.task for x in self._tasks], show_progress=True
        )
        self._synthetic_objectives = result if result is not None else []
        for item in self._synthetic_objectives:
            item.task.evaluator = self._reward_config["synthetic_grader"]

    def get_statistics(self) -> dict:
        if not self._objectives:
            return {"total": 0}
        synthetic_count = sum(1 for obj in self._objectives if obj.task.evaluator != "env")
        return {
            "total": len(self._objectives),
            "synthetic": synthetic_count,
            "original": len(self._objectives) - synthetic_count,
            "synthetic_ratio": synthetic_count / len(self._objectives) if len(self._objectives) > 0 else 0,
            "strategy_info": str(self._mixture_strategy),
        }

    def __getitem__(self, index):
        return self._dataset[index]

    def __len__(self):
        return 0 if self._dataset is None else len(self._dataset)


class AutoReloadDataset(IterableDataset):
    def __init__(
        self, manager, tasks, bs, mix_origins=False, *, tokenizer, config, processor,
    ):
        self._manager = manager
        self._tasks = tasks
        self._task_iter = iter(tasks)
        self._bs = bs
        self._tokenizer = tokenizer
        self._config = config
        self._processor = processor
        self._dataset = OnflyRlDataset(release_used_dataset=True)

    def reload(self):
        delta = []
        try:
            for _ in range(self._bs):
                delta.append(next(self._task_iter))
        except StopIteration:
            pass

        if not delta:
            return 0

        ls = self._manager.generate_task(delta)
        retry_count = 0
        while len(ls) < self._bs * self._manager._n and retry_count < 3:
            new_ls = self._manager.generate_task(delta)
            if not new_ls:
                break
            ls.extend(new_ls)
            retry_count += 1

        if not ls:
            return 0

        self._dataset.append_dataset(
            to_rl_dataset(ls, self._tokenizer, self._config, self._processor)
        )
        return self._dataset.num_rest_data

    def __iter__(self):
        return self

    def __next__(self):
        if self._dataset.num_rest_data == 0:
            if self.reload() == 0:
                raise StopIteration
        return next(self._dataset)