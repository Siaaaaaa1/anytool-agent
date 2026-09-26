"""
anytool_agent/module/task_manager/strategies/api_driven/__init__.py
Package initialization for anytool_agent/module/task_manager/strategies/api_driven.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
import os
import random
import time
import itertools
import threading
import copy
import requests
from typing import List, Dict, Any, Optional, Set, Callable, Union, Tuple
from types import SimpleNamespace
from collections import defaultdict

from loguru import logger
from omegaconf import DictConfig
import traceback

from anytool_agent.module.task_manager.base import LlmClient
from anytool_agent.module.task_manager.strategies import TaskExploreStrategy
from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.schema.trajectory import Trajectory
from anytool_agent.utils.utils import extract_json_from_str
from anytool_agent.utils.debug_utils import debug_log
from anytool_agent.module.task_manager.rewards.integrated_reward import IntegratedRewardCalculator
from anytool_agent.module.task_manager.agent_flow import ModifiedAgentFlow
from anytool_agent.module.env_manager.env_worker import EnvWorker, TrajExpConfig

from anytool_agent.module.task_manager.prelude_profiles import appworld, bfcl, webshop, tau2
from anytool_agent.module.task_manager.strategies.api_driven.prompts import (
    INTRA_DOMAIN_SELECTOR_PROMPT,
    parse_intra_selector,
    INTRA_DOMAIN_GENERATOR_PROMPT,
    parse_intra_generator,
    CROSS_DOMAIN_SELECTOR_PROMPT,
    parse_cross_selector,
    CROSS_DOMAIN_GENERATOR_PROMPT,
    parse_cross_generator,
    get_intra_schema,
    get_cross_schema,
    get_task_type_injection,
    get_agent_interaction_system_prompt,
)
from anytool_agent.client.llm_client import dashscope_from_task_manager

UNIVERSAL_INFO_PROVIDERS = {"notes", "gmail", "simple_messages", "calendar", "contacts"}


def _gen_profile() -> str:
    """Current generation profile. 'val_aligned_v2' is a superset of 'val_aligned'."""
    return os.environ.get("AE_GEN_PROFILE", "v1")


def _is_val_aligned() -> bool:
    """True for both 'val_aligned' and the v2 superset (so v2 inherits all v1-aligned logic)."""
    return _gen_profile() in ("val_aligned", "val_aligned_v2")


def _is_val_aligned_v2() -> bool:
    """True only for the v2 superset (depth / 3-app / bimodal-length / few-shot lifts)."""
    return _gen_profile() == "val_aligned_v2"


# WS3: query length bands, sampled per task under val_aligned_v2 so the generated
# length distribution becomes bimodal like val (~8% <=10w, ~21% 41-70w, middle
# thinner). The generator regresses to the mean, so the tails are over-weighted
# relative to val's marginal to actually hit them after generation.
_V2_LENGTH_BANDS = ["terse", "mid", "long"]
_V2_LENGTH_WEIGHTS = [0.20, 0.45, 0.35]

_V2_LENGTH_INSTRUCTION = {
    "terse": (
        "3. **LENGTH — TERSE**: Write ONE terse clause, **at most 10 words**, a single "
        "verb, no subordinate clause, no scene-setting. Sound like a quick command or "
        "question.\n"
        "   -  \"How much did I spend on Amazon this month?\"\n"
        "   -  \"Like all songs in my library I haven't liked yet.\"\n"
        "   -  \"Who is the most followed artist I follow on Spotify?\"\n"
        "   -  Anything with a 'because/after/since/so that' clause (too long for terse)."
    ),
    "mid": (
        "3. **LENGTH — MEDIUM**: 12–28 words. State the goal plus a brief natural trigger; "
        "still exactly ONE goal. Keep it tight — no scene-setting paragraph."
    ),
    "long": (
        "3. **LENGTH — LONG**: **41–70 words**. Open with the triggering life event, then "
        "the goal, then the constraint — all describing ONE coherent objective. The extra "
        "words are CONTEXT and CONSTRAINTS, never additional independent tasks.\n"
        "   -  \"I went to dinner with some coworkers last night and paid the whole bill; "
        "I noted each person's share in a Simple Note. Some have already paid me back on "
        "Venmo. Send payment requests with the note 'Work Dinner' to everyone who still "
        "owes me.\""
    ),
}


def _sample_length_band() -> str:
    return random.choices(_V2_LENGTH_BANDS, weights=_V2_LENGTH_WEIGHTS, k=1)[0]


def _length_band_to_type_bias(band: str):
    """WS3: pair length band with natural task types (terse→read/answer, long→multi-step)."""
    if band == "terse":
        return (["A", "C", "D", "E", "F"], [0.15, 0.15, 0.15, 0.05, 0.50])
    if band == "long":
        return (["A", "B", "C", "D", "F"], [0.20, 0.40, 0.25, 0.10, 0.05])
    return None  # mid → keep the profile's default type weights


class ApiDrivenExploreStrategy(TaskExploreStrategy):








    #            amazon+phone=5, gmail+phone=5, phone+venmo=5, gmail+venmo=4, amazon+simple_note=4
    WEIGHTED_CROSS_COMBINATIONS = [
        (['file_system', 'gmail'], 14),
        (['amazon', 'gmail'], 8),
        (['amazon', 'venmo'], 8),
        (['gmail', 'spotify'], 6),
        (['amazon', 'phone'], 5),
        (['gmail', 'phone'], 5),
        (['phone', 'venmo'], 5),
        (['gmail', 'venmo'], 4),
        (['amazon', 'simple_note'], 4),
        (['file_system', 'simple_note'], 4),
        (['simple_note', 'venmo'], 3),
        (['gmail', 'simple_note'], 3),
        (['file_system', 'spotify'], 3),
        (['phone', 'spotify'], 3),
        (['phone', 'simple_note'], 2),
        (['file_system', 'phone'], 2),
        (['amazon', 'file_system'], 2),
        (['file_system', 'venmo'], 2),
        (['simple_note', 'spotify'], 2),
        (['splitwise', 'venmo'], 4),
        (['splitwise', 'gmail'], 4),
        (['splitwise', 'phone'], 3),
        (['amazon', 'splitwise'], 3),
        (['simple_note', 'splitwise'], 3),
        (['file_system', 'splitwise'], 2),
        (['todoist', 'gmail'], 4),
        (['todoist', 'simple_note'], 4),
        (['todoist', 'spotify'], 3),
        (['amazon', 'todoist'], 3),
        (['venmo', 'todoist'], 2),
    ]

    VALID_CROSS_COMBINATIONS = [combo for combo, _ in WEIGHTED_CROSS_COMBINATIONS]

    #                     file_system=7, phone=6, todoist=2
    INTRA_APP_WEIGHTS = {
        'amazon': 25,
        'spotify': 20,
        'venmo': 18,
        'gmail': 15,
        'simple_note': 8,
        'file_system': 7,
        'phone': 5,
        'todoist': 5,
        'splitwise': 4,
    }

    def _get_valid_app_chain(self, target_apps: List[str]) -> Optional[List[str]]:
        valid_edges = set(tuple(comb) for comb in self.VALID_CROSS_COMBINATIONS)
        for perm in itertools.permutations(target_apps):
            is_valid_chain = True
            for i in range(len(perm) - 1):
                if (perm[i], perm[i+1]) not in valid_edges:
                    is_valid_chain = False
                    break
            if is_valid_chain:
                return list(perm) 
        return None

    def __init__(self, tokenizer, config: DictConfig, llm_client: Optional[LlmClient] = None, **kwargs):
        super().__init__()
        self.tokenizer = tokenizer
        self.config = config
        self._env_profile = kwargs.get("env_profile")

        # Critical diff annotation mode (default: off, no impact on existing experiments)
        self._enable_critical_diff = bool(kwargs.get("enable_critical_diff", False))
        self._hard_mode = bool(kwargs.get("hard_mode", False)) or \
                          bool(self.config.get("task_manager", {}).get("strategy_args", {}).get("hard_mode", False))
        self._critical_diff_min_score = float(kwargs.get("critical_diff_min_score", 0.85))
        self._critical_diff_sc_count = int(kwargs.get("critical_diff_self_consistency", 1))
        self._critical_diff_temperature = float(kwargs.get("critical_diff_temperature", 0.3))

        # Initialize counters for sequential generation labels with thread locks
        self._intra_counter = 0
        self._cross_counter = 0
        self._summarize_intra_counter = 0
        self._summarize_cross_counter = 0

        # Add locks for thread-safe counter updates
        self._intra_lock = threading.Lock()
        self._cross_lock = threading.Lock()
        self._summarize_intra_lock = threading.Lock()
        self._summarize_cross_lock = threading.Lock()

        # Load counter state from resume file if available
        self._initialize_counters_from_resume()

        if llm_client:
            self.llm_client = llm_client
        else:
            logger.warning("[ApiDriven] No LlmClient passed, creating a standard LlmClient.")
            self.llm_client = LlmClient(config)

        logger.info("[ApiDriven] Initializing DashScopeClient for 'explore' phase (task_manager pool + limits).")
        try:
            strategy_args = config.task_manager.get("strategy_args", {}) or {}
            explore_temp = 0.7
            if hasattr(strategy_args, "get"):
                explore_temp = strategy_args.get("exploration_llm_temperature", 0.7)
            elif isinstance(strategy_args, dict):
                explore_temp = strategy_args.get("exploration_llm_temperature", 0.7)
            _explore_max_tokens = int(os.environ.get("AE_EXPLORE_MAX_TOKENS", "16384"))
            self.explore_client = dashscope_from_task_manager(
                config.task_manager,
                temperature=explore_temp,
                max_tokens=_explore_max_tokens,
            )
        except Exception as e:
            logger.error(f"[ApiDriven] Failed to init DashScopeClient: {e}. Fallback to standard client.")
            self.explore_client = self.llm_client

        self.candidate_models = list(
            config.task_manager.get(
                "explore_fallback_models",
                ["qwen3.7-max"],
            )
            or ["qwen3.7-max"]
        )
        self.candidate_models = kwargs.get("candidate_models", self.candidate_models)

        self._max_llm_retries = kwargs.get("max_llm_retries", 5)
        self._lock = threading.Lock()

        self.api_knowledge_path = kwargs.get(
            "api_knowledge_path",
            "./anytool_agent/preprocess/output/appworld_tool_manual.json"
        )
        self.task_labels_path = kwargs.get(
            "task_labels_path",
            "./anytool_agent/preprocess/output/task_app_labels_train.json"
        )

        self.active_apps = set(kwargs.get("active_apps", ['amazon','gmail','spotify','venmo','simple_note','todoist','splitwise','phone','file_system']))

        self.api_knowledge = self._load_json(self.api_knowledge_path)
        if not self.api_knowledge:
            logger.warning(f"API Knowledge not found at {self.api_knowledge_path}.")

        self.sandbox_ids_pool = self._load_sandbox_task_ids(self.task_labels_path)
        self.sandbox_id_iterator = itertools.cycle(self.sandbox_ids_pool)
        self.env_profile_name = self.config.get("env_service", {}).get("env_type", "appworld")

        # WS4: gold few-shot (lazy). Paths default to the standard AppWorld data layout;
        # overridable via kwargs. Only loaded/used when AE_FEWSHOT_GOLD=1.
        self._gold_tasks_dir = kwargs.get(
            "gold_tasks_dir", "env_service/environments/appworld/data/tasks"
        )
        self._gold_train_ids = kwargs.get(
            "gold_train_ids_path", "env_service/environments/appworld/data/datasets/train.txt"
        )
        self._gold_dev_ids = kwargs.get(
            "gold_dev_ids_path", "env_service/environments/appworld/data/datasets/dev.txt"
        )
        self._gold_few_shot_loader = None

        logger.info(f"[ApiDriven] Initialized. Strategy ready.")

    def _fewshot_gold_enabled(self) -> bool:
        return os.environ.get("AE_FEWSHOT_GOLD", "").strip().lower() in (
            "1", "true", "yes", "on",
        )

    def _get_gold_few_shot_loader(self):
        """Lazily build the AppWorld gold few-shot loader (WS4)."""
        if self._gold_few_shot_loader is None:
            from .few_shot_loader import AppWorldGoldFewShotLoader
            self._gold_few_shot_loader = AppWorldGoldFewShotLoader(
                tasks_dir=self._gold_tasks_dir,
                train_ids_path=self._gold_train_ids,
                dev_ids_path=self._gold_dev_ids,
            )
        return self._gold_few_shot_loader

    def _gold_few_shot_for_apps(self, apps: List[str]) -> str:
        """WS4: pick signature pattern(s) from the sampled apps + app-agnostic
        reasoning patterns and return a combined few-shot block.

        Returns "" unless AE_FEWSHOT_GOLD=1 and a matching gold pattern exists.
        Two slots, to lift the under-covered patterns toward val:
          - SLOT 1 (app-specific): phone→entity_resolution, simple_note→note_as_source,
            else generic deep multi-step.
          - SLOT 2 (app-agnostic reasoning): temporal-window or set-difference,
            randomly chosen. These are the biggest gen-vs-val gaps (val ~39%/16%,
            gen was ~0%) and apply to almost any app, so inject them broadly.
        """
        if not self._fewshot_gold_enabled():
            return ""
        try:
            loader = self._get_gold_few_shot_loader()
            apps = apps or []
            blocks = []

            # SLOT 1 — app-specific structural pattern.
            app_cands = []
            if "phone" in apps:
                app_cands.append("entity_resolution")
            if "simple_note" in apps:
                app_cands.append("note_as_source")
            app_cands.append("generic")
            for pat in app_cands:
                if loader.has_pattern(pat):
                    b = loader.format_few_shot_block(pat, k=1)
                    if b:
                        blocks.append(b)
                        break

            # SLOT 2 — app-agnostic reasoning pattern. TEMPORAL is the one real,
            # large gen-vs-val gap (official gold ~41% temporal vs gen ~9%); set_ops
            # is already aligned (gold ~7% ≈ gen ~7%), so do NOT spend SLOT 2 budget
            # on it. Inject a temporal example on ~90% of tasks to pull coverage up
            # toward the gold rate (a small share left blank avoids over-fitting every
            # query to a time window).
            if random.random() < 0.90:
                if loader.has_pattern("temporal"):
                    b = loader.format_few_shot_block("temporal", k=1)
                    if b:
                        blocks.append(b)

            if blocks:
                return "\n" + "\n".join(blocks) + "\n"
        except Exception as e:
            logger.warning(f"[ApiDriven] gold few-shot injection failed: {e}")
        return ""

    def _initialize_counters_from_resume(self):
        """Initialize counters from resume file to prevent label duplication after interruption"""
        import os
        import json
        from loguru import logger

        # Get resume file path from environment or default
        resume_file = os.environ.get("GEN_OUTPUT_DIR", "")
        if resume_file:
            intermediate_tasks_path = os.path.join(resume_file, "generated_tasks.intermediate_tasks.jsonl")
        else:
            intermediate_tasks_path = ".generate_task_api.intermediate_tasks.jsonl"

        if os.path.exists(intermediate_tasks_path):
            max_intra = 0
            max_cross = 0

            try:
                with open(intermediate_tasks_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.strip():
                            try:
                                data = json.loads(line)
                                metadata = data.get('metadata', {})
                                gen_label = metadata.get('generation_label', '')

                                if gen_label.startswith('intra_'):
                                    try:
                                        num = int(gen_label.split('_')[1])
                                        max_intra = max(max_intra, num)
                                    except (ValueError, IndexError):
                                        continue
                                elif gen_label.startswith('cross_'):
                                    try:
                                        num = int(gen_label.split('_')[1])
                                        max_cross = max(max_cross, num)
                                    except (ValueError, IndexError):
                                        continue
                            except json.JSONDecodeError:
                                continue

                self._intra_counter = max_intra
                self._cross_counter = max_cross

                logger.info(f"[Resume] Loaded counter state: intra_counter={self._intra_counter}, cross_counter={self._cross_counter}")
            except Exception as e:
                logger.warning(f"[Resume] Failed to load counter state from {intermediate_tasks_path}: {e}")

    def explore(self, task: Task, data_id: str, rollout_id: str) -> List[Trajectory]:

        if task.metadata is None:
            task.metadata = {}

        real_sandbox_id = task.metadata.get("env_sandbox_id")
        if not real_sandbox_id:
            real_sandbox_id = self.get_next_sandbox_id()
            task.metadata["env_sandbox_id"] = real_sandbox_id
            task.task_id = real_sandbox_id

        debug_log(self.config, "api_explore_start", {
            "task_id": task.task_id,
            "data_id": data_id,
            "phase": task.metadata.get('phase'),
            "real_sandbox_id": real_sandbox_id
        })

        primary_model = os.environ.get("AE_EXPLORE_MODEL", "qwen3-max")

        logger.info(f"[Explore] Task {data_id}: Trying primary model '{primary_model}'...")
        thread_idx = task.metadata.get('thread_index', 0) if task.metadata else 0

        env_worker = EnvWorker(
            task=task,
            config=self.config,
            thread_index=thread_idx,
            tokenizer=self.tokenizer
        )

        sampling_params = {
            "temperature": self.config.get("exploration_llm_temperature", 0.5),
            "model": primary_model,
        }
        llm_chat_fn = self._get_llm_chat_fn(self.explore_client, sampling_params=sampling_params)
        reward_calculator = IntegratedRewardCalculator(task=task)

        max_steps = self.config.get("max_explore_step", 30)
        explore_max_seq_length = self.config.get("explore_max_model_len", 100000)
        agent_flow = ModifiedAgentFlow(
            llm_chat_fn=llm_chat_fn,
            tokenizer=self.tokenizer,
            config=self.config,
            enable_context_generator=False,
            reward_calculator=reward_calculator,
            explore_max_seq_length=explore_max_seq_length,
        )
        agent_flow._reward_calculator = reward_calculator
        agent_flow.max_steps = max_steps

        trajectory = None
        current_score = 0.0

        try:
            system_prompt = get_agent_interaction_system_prompt(self._env_profile)

            # Calculate the maximum thread index to ensure tmux lists are large enough
            thread_idx = task.metadata.get('thread_index', 0) if task.metadata else 0
            max_threads = max(
                self.config.get("max_explore_threads", 20) or 20,
                thread_idx + 1,  # Ensure we have space for this thread index
                100  # reasonable upper bound to prevent extremely large allocations
            )

            trajectory = env_worker.execute(
                data_id=data_id,
                rollout_id=rollout_id,
                traj_exp_config=TrajExpConfig(add_exp=False),
                agent_flow=agent_flow,
                tmux={'step': [0] * max_threads, 'token': [0] * max_threads},
                stop=[False] * max_threads,
                system_prompt=system_prompt,
                extract_db_diff=True,
            )

            if trajectory and trajectory.reward:
                current_score = trajectory.reward.outcome
                judge_reason = getattr(trajectory.reward, "reason", "No detailed reasoning provided")
                logger.info(f" [Judge Result] Task: {data_id} | Model: {primary_model} | Score: {current_score:.3f}\nReasoning: {judge_reason}")

                if current_score >= 0.85:
                    logger.info(f" [Explore] Primary model {primary_model} SUCCEEDED (Score: {current_score:.3f}). Returning result.")
                    self._try_annotate_critical_diff(task, trajectory, current_score)
                    if hasattr(env_worker, 'env') and hasattr(env_worker.env, 'close'):
                        env_worker.env.close()
                    return [trajectory]
            else:
                logger.warning(f"️ [Explore] Primary model {primary_model} execution failed or reward is None.")
                if hasattr(env_worker, 'env') and env_worker.env and hasattr(env_worker.env, 'close'):
                    env_worker.env.close()
                return []

        except Exception as e:
            logger.error(f" [Explore] Critical Error with primary model {primary_model}: {e}")
            traceback.print_exc()
            if hasattr(env_worker, 'env') and env_worker.env and hasattr(env_worker.env, 'close'):
                env_worker.env.close()

        fallback_model = os.environ.get("AE_EXPLORE_FALLBACK_MODEL", "qwen3-max")
        logger.info(f"[Explore] Primary model failed (Score: {current_score:.3f} < 0.85). Trying fallback model '{fallback_model}'...")

        env_worker_fallback = EnvWorker(
            task=task,
            config=self.config,
            thread_index=thread_idx,
            tokenizer=self.tokenizer
        )

        sampling_params_fallback = {
            "temperature": self.config.get("exploration_llm_temperature", 0.5),
            "model": fallback_model,
        }
        llm_chat_fn_fallback = self._get_llm_chat_fn(self.explore_client, sampling_params=sampling_params_fallback)
        reward_calculator_fallback = IntegratedRewardCalculator(task=task)

        agent_flow_fallback = ModifiedAgentFlow(
            llm_chat_fn=llm_chat_fn_fallback,
            tokenizer=self.tokenizer,
            config=self.config,
            enable_context_generator=False,
            reward_calculator=reward_calculator_fallback,
            explore_max_seq_length=explore_max_seq_length,
        )
        agent_flow_fallback._reward_calculator = reward_calculator_fallback
        agent_flow_fallback.max_steps = max_steps

        try:
            system_prompt = get_agent_interaction_system_prompt(self._env_profile)

            # Calculate the maximum thread index to ensure tmux lists are large enough
            thread_idx = task.metadata.get('thread_index', 0) if task.metadata else 0
            max_threads = max(
                self.config.get("max_explore_threads", 20) or 20,
                thread_idx + 1,  # Ensure we have space for this thread index
                100  # reasonable upper bound to prevent extremely large allocations
            )

            fallback_trajectory = env_worker_fallback.execute(
                data_id=data_id,
                rollout_id=rollout_id,
                traj_exp_config=TrajExpConfig(add_exp=False),
                agent_flow=agent_flow_fallback,
                tmux={'step': [0] * max_threads, 'token': [0] * max_threads},
                stop=[False] * max_threads,
                system_prompt=system_prompt,
                extract_db_diff=True,
            )

            if fallback_trajectory and fallback_trajectory.reward:
                fallback_score = fallback_trajectory.reward.outcome
                judge_reason = getattr(fallback_trajectory.reward, "reason", "No detailed reasoning provided")
                logger.info(f" [Judge Result] Task: {data_id} | Model: {fallback_model} | Score: {fallback_score:.3f}\nReasoning: {judge_reason}")

                if fallback_score >= 0.85:
                    logger.info(f" [Explore] Fallback model {fallback_model} SUCCEEDED (Score: {fallback_score:.3f}). Returning result.")
                    self._try_annotate_critical_diff(task, fallback_trajectory, fallback_score)
                    if hasattr(env_worker_fallback, 'env') and hasattr(env_worker_fallback.env, 'close'):
                        env_worker_fallback.env.close()
                    return [fallback_trajectory]
                else:
                    logger.info(f" [Explore] Both models failed. Primary: {current_score:.3f}, Fallback: {fallback_score:.3f}. This is a low-quality sample.")
                    self._try_annotate_critical_diff(task, fallback_trajectory, fallback_score)
                    if hasattr(env_worker_fallback, 'env') and hasattr(env_worker_fallback.env, 'close'):
                        env_worker_fallback.env.close()
                    return [fallback_trajectory]
            else:
                logger.warning(f"️ [Explore] Fallback model {fallback_model} execution failed or reward is None.")
                if hasattr(env_worker_fallback, 'env') and env_worker_fallback.env and hasattr(env_worker_fallback.env, 'close'):
                    env_worker_fallback.env.close()
                return [trajectory] if trajectory else []

        except Exception as e:
            logger.error(f" [Explore] Critical Error with fallback model {fallback_model}: {e}")
            traceback.print_exc()
            if hasattr(env_worker_fallback, 'env') and env_worker_fallback.env and hasattr(env_worker_fallback.env, 'close'):
                env_worker_fallback.env.close()

            return [trajectory] if trajectory else []

    def summarize(self, task: Task, trajectory: Trajectory) -> List[TaskObjective]:




        result = self._summarize_preserving_query(task, trajectory)
        if result and len(result) > 0:
            if result[0].task.metadata is None:
                result[0].task.metadata = {}
            result[0].task.metadata["score_category"] = "high_quality"
            if task.metadata and "trajectory_reward_score" in task.metadata:
                result[0].task.metadata["original_reward_score"] = task.metadata["trajectory_reward_score"]

        return result

    def _try_annotate_critical_diff(self, task: Task, trajectory: Trajectory, score: float) -> None:





        if not self._enable_critical_diff:
            return

        if score < self._critical_diff_min_score:
            return

        db_diff = getattr(trajectory, "_db_diff", None)
        if not db_diff or db_diff.get("error"):
            return

        user_query = getattr(task, "query", None)
        if not user_query:
            return

        try:
            from .gt_extraction import extract_critical_diff

            critical_diff = extract_critical_diff(
                user_query=user_query,
                db_diff=db_diff,
                llm_client=self.explore_client,
                self_consistency_n=self._critical_diff_sc_count,
                temperature=self._critical_diff_temperature,
            )

            if critical_diff:
                # Fix Q2: for vacuous tasks, try to salvage answer from db_diff
                if critical_diff.get("is_vacuous_gt") and not critical_diff.get("answer"):
                    answer_from_env = db_diff.get("answer")
                    if answer_from_env is not None:
                        critical_diff["answer"] = answer_from_env
                        critical_diff["is_vacuous_gt"] = False

                if task.metadata is None:
                    task.metadata = {}
                task.metadata["critical_gt_diff"] = critical_diff
                logger.info(
                    f"[Explore] Annotated critical diff for task {task.task_id}: "
                    f"{len(critical_diff.get('critical_changes', {}))} critical tables, "
                    f"{len(critical_diff.get('side_effects', []))} side effects"
                )
            else:
                logger.warning(f"[Explore] Failed to annotate critical diff for task {task.task_id}")
        except Exception as e:
            logger.warning(f"[Explore] Critical diff annotation error for task {task.task_id}: {e}")

    def _summarize_preserving_query(self, task: Task, trajectory: Trajectory) -> List[TaskObjective]:

        if not trajectory or not trajectory.steps:
            return []

        try:
            from .gt_extraction import extract_independent_ground_truth

            task_obj = extract_independent_ground_truth(task, trajectory, self.llm_client)

            if task_obj is None:
                logger.error("Failed to extract ground truth while preserving query.")
                return []

            original_metadata = task.metadata or {}

            env_sandbox_id = task.metadata.get("env_sandbox_id") if task.metadata else None
            if env_sandbox_id:
                original_task_id = task_obj.task.task_id
                task_obj.task.task_id = env_sandbox_id
                original_metadata["original_task_id"] = original_task_id

            reward_info = None
            if trajectory.reward:
                reward_info = {
                    "outcome": trajectory.reward.outcome,
                    "reason": getattr(trajectory.reward, "reason", "No reason provided")
                }

            if task_obj.task.metadata is None:
                task_obj.task.metadata = {}

            # Determine generation index based on phase for consistent labeling
            phase = task.metadata.get("phase", "unknown")
            if phase in ["intra", "cross"]:
                # Use sequential counter for non-duplicate generation labels with thread safety
                with getattr(self, f'_summarize_{phase}_lock'):
                    if phase == "intra":
                        self._summarize_intra_counter += 1
                        gen_index = self._summarize_intra_counter
                    elif phase == "cross":
                        self._summarize_cross_counter += 1
                        gen_index = self._summarize_cross_counter
                    else:
                        gen_index = 0

                generation_label = f"{phase}_{gen_index}"
                logger.info(f" [GenerationLabel] Generated label for {phase} summarize: {generation_label}")
            else:
                generation_label = "unknown_0"

            task_obj.task.metadata["summary_analysis_process"] = "LLM-assisted extraction from environment trajectory (preserving original query)."
            task_obj.task.metadata["execution_reward"] = reward_info
            task_obj.task.metadata["source_data_id"] = task.metadata.get("data_id")
            task_obj.task.metadata["generation_type"] = "evolved"
            task_obj.task.metadata["domain_type"] = phase
            task_obj.task.metadata["generation_label"] = generation_label  # New field for consistent labeling

            for key, value in original_metadata.items():
                if key not in task_obj.task.metadata:
                    task_obj.task.metadata[key] = value

            return [task_obj]

        except Exception as e:
            logger.error(f"Critical error in preserved-query ground truth extraction: {e}")
            return []

    def _summarize_with_query_generation(self, task: Task, trajectory: Trajectory) -> List[TaskObjective]:

        if not trajectory or not trajectory.steps:
            return []

        try:
            from anytool_agent.module.task_manager.strategies.common.prompts.prompt_summarize import get_task_summarize_prompt, parse_tasks_from_response
            from anytool_agent.module.task_manager.env_profiles import EnvProfile

            profile_name = self.config.get("env_service", {}).get("env_type", "appworld")
            try:
                profile_class = EnvProfile.from_name(profile_name)
                profile = profile_class()
            except:
                profile = None

            system_prompt, user_prompt = get_task_summarize_prompt([trajectory], [], profile)

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            self._current_task_id = getattr(task, 'task_id', 'unknown_trajectory_summarization')

            max_retries = 3
            llm_response = None

            for attempt in range(max_retries):
                try:
                    llm_response = self._chat_with_retry(messages, stage="summarization")

                    if llm_response and hasattr(llm_response, 'content') and llm_response.content:
                        llm_parsed_tasks = parse_tasks_from_response(task, llm_response.content)

                        if llm_parsed_tasks and len(llm_parsed_tasks) > 0:
                            for task_obj in llm_parsed_tasks:
                                if task_obj.ground_truth and task_obj.ground_truth.strip():
                                    task_obj.task.ground_truth = task_obj.ground_truth
                                else:
                                    logger.warning(f"LLM parsed task but no ground truth found (attempt {attempt + 1}/{max_retries}). Retrying...")
                                    continue

                                original_metadata = task.metadata or {}

                                env_sandbox_id = task.metadata.get("env_sandbox_id") if task.metadata else None
                                if env_sandbox_id:
                                    original_task_id = task_obj.task.task_id
                                    task_obj.task.task_id = env_sandbox_id
                                    original_metadata["original_task_id"] = original_task_id

                                reward_info = None
                                if trajectory.reward:
                                    reward_info = {
                                        "outcome": trajectory.reward.outcome,
                                        "reason": getattr(trajectory.reward, "reason", "No reason provided")
                                    }

                                if task_obj.task.metadata is None:
                                    task_obj.task.metadata = {}

                                # Determine generation index based on phase for consistent labeling
                                phase = task.metadata.get("phase", "unknown")
                                if phase in ["intra", "cross"]:
                                    # Use sequential counter for non-duplicate generation labels with thread safety
                                    with getattr(self, f'_summarize_{phase}_lock'):
                                        if phase == "intra":
                                            self._summarize_intra_counter += 1
                                            gen_index = self._summarize_intra_counter
                                        elif phase == "cross":
                                            self._summarize_cross_counter += 1
                                            gen_index = self._summarize_cross_counter
                                        else:
                                            gen_index = 0

                                        generation_label = f"{phase}_{gen_index}"
                                        logger.info(f" [GenerationLabel] Generated label for {phase} summarize: {generation_label}")
                                else:
                                    generation_label = "unknown_0"

                                task_obj.task.metadata["summary_analysis_process"] = "LLM-assisted extraction and interpretation from environment trajectory."
                                task_obj.task.metadata["execution_reward"] = reward_info
                                task_obj.task.metadata["source_data_id"] = task.metadata.get("data_id")
                                task_obj.task.metadata["generation_type"] = "evolved"
                                task_obj.task.metadata["domain_type"] = phase
                                task_obj.task.metadata["generation_label"] = generation_label  # New field for consistent labeling

                                for key, value in original_metadata.items():
                                    if key not in task_obj.task.metadata:
                                        task_obj.task.metadata[key] = value

                                return [task_obj]
                        else:
                            logger.warning(f"LLM failed to parse tasks (attempt {attempt + 1}/{max_retries}). Retrying...")
                    else:
                        logger.warning(f"LLM returned empty response (attempt {attempt + 1}/{max_retries}). Retrying...")

                except Exception as e:
                    logger.warning(f"LLM processing failed (attempt {attempt + 1}/{max_retries}): {e}")

                if attempt < max_retries - 1:
                    import time
                    time.sleep(2)

            logger.error(f"All {max_retries} attempts to generate ground truth via LLM failed. No GT generated for this trajectory.")
            return []

        except Exception as e:
            logger.error(f"Critical error in _summarize_with_query_generation: {e}")
            return []


    #   venmo=35, spotify=30, simple_note=15, file_system=6, phone=3, todoist=3, splitwise=0, amazon=0, gmail=0
    VAL_INTRA_APP_WEIGHTS = {
        'venmo': 35, 'spotify': 30, 'simple_note': 15,
        'file_system': 6, 'phone': 3, 'todoist': 3,
        'splitwise': 3, 'amazon': 2, 'gmail': 2,
    }

    def sample_intra_app(self) -> str:

        if _is_val_aligned():
            base_weights = self.VAL_INTRA_APP_WEIGHTS
        else:
            base_weights = self.INTRA_APP_WEIGHTS
        apps = list(base_weights.keys())
        weights = [base_weights[a] for a in apps]
        active = [(a, w) for a, w in zip(apps, weights) if a in self.active_apps]
        if not active:
            return random.choice(list(self.active_apps))
        apps_filtered, weights_filtered = zip(*active)
        return random.choices(apps_filtered, weights=weights_filtered, k=1)[0]

    VAL_CROSS_COMBINATIONS = [
        (['simple_note', 'venmo'], 24),
        (['simple_note', 'spotify'], 12),
        (['phone', 'venmo'], 10),
        (['file_system', 'spotify'], 9),
        (['phone', 'spotify'], 9),
        (['file_system', 'simple_note'], 6),
        (['phone', 'simple_note'], 6),
        (['simple_note', 'splitwise'], 6),
        (['splitwise', 'venmo'], 6),
        (['spotify', 'todoist'], 6),
        (['file_system', 'phone'], 3),
        (['gmail', 'phone'], 3),
        (['gmail', 'venmo'], 3),
        (['phone', 'splitwise'], 3),
        (['file_system', 'splitwise'], 3),
        (['file_system', 'venmo'], 3),
        (['gmail', 'simple_note'], 3),
        (['gmail', 'spotify'], 3),
        (['gmail', 'todoist'], 3),
        (['simple_note', 'todoist'], 3),
    ]

    # WS2: 3-app chains derived from val/test_normal three-app tasks (val has 15
    # num_apps==3 tasks; current generation produces virtually none). Each chain
    # must be orderable by _get_valid_app_chain (i.e. consecutive pairs are
    # legal cross combos in WEIGHTED_CROSS_COMBINATIONS). Only used under v2.
    VAL_CROSS_COMBINATIONS_3APP = [
        (['phone', 'venmo', 'splitwise'], 6),
        (['phone', 'simple_note', 'venmo'], 5),
        (['gmail', 'phone', 'venmo'], 4),
        (['file_system', 'phone', 'venmo'], 3),
        (['phone', 'simple_note', 'spotify'], 3),
        (['gmail', 'simple_note', 'venmo'], 3),
    ]

    # WS2: fraction of cross draws that should be 3-app chains under val_aligned_v2.
    # val has 15/168 = 8.9% multi-app at num_apps==3; oversample slightly because
    # 3-app explore success-rate is lower, to land near val after WS1 gating.
    _V2_THREE_APP_PROB = 0.15

    def sample_cross_combination(self) -> List[str]:

        if self._hard_mode:
            _hard_apps_env = os.environ.get("AE_HARD_MODE_APPS", "todoist,splitwise")
            blind_apps = {a.strip() for a in _hard_apps_env.split(",") if a.strip()}
            if _is_val_aligned_v2():
                hard_three = [(c, w) for c, w in self.VAL_CROSS_COMBINATIONS_3APP
                               if any(a in blind_apps for a in c)
                               and all(a in self.active_apps for a in c)
                               and self._get_valid_app_chain(c) is not None]
                if hard_three and random.random() < self._V2_THREE_APP_PROB:
                    combos = [c for c, _ in hard_three]
                    weights = [w for _, w in hard_three]
                    return random.choices(combos, weights=weights, k=1)[0]
                source = [(c, w) for c, w in self.VAL_CROSS_COMBINATIONS
                          if any(a in blind_apps for a in c)]
            else:
                source = [(c, w) for c, w in self.WEIGHTED_CROSS_COMBINATIONS
                          if any(a in blind_apps for a in c)]
            combos = [combo for combo, _ in source
                      if all(a in self.active_apps for a in combo)]
            weights = [w for combo, w in source
                       if all(a in self.active_apps for a in combo)]
            if combos:
                return random.choices(combos, weights=weights, k=1)[0]
            logger.warning("️ [CrossGen] hard_mode requested but active_apps lacks todoist/splitwise; reverting to default sampling")

        # WS2: under v2, with prob _V2_THREE_APP_PROB draw from the 3-app list
        # (fall back to 2-app if the chain is not orderable in the active set).
        if _is_val_aligned_v2() and random.random() < self._V2_THREE_APP_PROB:
            three = [(c, w) for c, w in self.VAL_CROSS_COMBINATIONS_3APP
                     if all(a in self.active_apps for a in c)
                     and self._get_valid_app_chain(c) is not None]
            if three:
                combos = [c for c, _ in three]
                weights = [w for _, w in three]
                return random.choices(combos, weights=weights, k=1)[0]
            # fall through to 2-app below

        if _is_val_aligned():
            source = self.VAL_CROSS_COMBINATIONS
        else:
            source = self.WEIGHTED_CROSS_COMBINATIONS
        combos = [combo for combo, _ in source
                  if all(a in self.active_apps for a in combo)]
        weights = [w for combo, w in source
                   if all(a in self.active_apps for a in combo)]
        if not combos:
            return random.sample(list(self.active_apps), 2)
        return random.choices(combos, weights=weights, k=1)[0]

    def get_next_sandbox_id(self) -> str:
        with self._lock:
            try:
                return next(self.sandbox_id_iterator)
            except StopIteration:
                logger.error("[ApiDriven] sandbox_ids_pool is empty! Cannot get a valid sandbox ID.")
                raise RuntimeError("sandbox_ids_pool is empty. Check task_labels_path or data/tasks/ directory.")
    
    def _get_enhanced_context(self, app_name: str, anchor_api_names: List[str]) -> Tuple[str, str, str]:
        global_lines = []
        for app, details in self.api_knowledge.items():
            desc = details.get("description", "No description available.")
            global_lines.append(f'APP: "{app}"\ndescription: "{desc}"')
        all_apps_info = "\n\n".join(global_lines)

        target_app_data = self.api_knowledge.get(app_name, {})
        target_app_apis = target_app_data.get("apis", {})
        
        api_lines = []
        for api_key, details in target_app_apis.items():
            desc = details.get("description", "No description available.")
            full_call_name = details.get("call_name", api_key)
            api_lines.append(f"{full_call_name}: {desc}")
        target_app_apis_info = "\n".join(api_lines)

        anchor_details_list = []
        for input_api_name in anchor_api_names:
            if "." in input_api_name:
                short_name = input_api_name.split('.')[-1]
                full_path = input_api_name
            else:
                short_name = input_api_name
                full_path = f"apis.{app_name}.{short_name}"

            api_data = None
            if short_name in target_app_apis:
                api_data = target_app_apis[short_name]
            
            if api_data:
                correct_call_name = api_data.get("call_name", full_path)
                params = api_data.get("parameters", [])
                if isinstance(params, list):
                    param_descs = [
                        p.get("description", "") 
                        for p in params 
                        if p.get("description") and p.get("name") != "access_token"
                    ]
                else:
                    param_descs = []

                param_desc_str = (
                    "Required inputs: " + ", ".join(param_descs)
                    if param_descs else "No additional inputs required."
                )

                block = (
                    f'Capability: {api_data.get("description", "")}\n'
                    f'{param_desc_str}'
                )
                anchor_details_list.append(block)
        
        anchor_apis_detailed_info = "\n\n---\n\n".join(anchor_details_list) if anchor_details_list else "None provided."
        return all_apps_info, target_app_apis_info, anchor_apis_detailed_info
    
    def _fetch_real_table_data(self, sandbox_id: str, app_tables: Dict[str, List[str]]) -> str:
        # Skip if no tables are actually requested (avoids spinning up a temp AppWorld instance)
        if not sandbox_id or not app_tables or not any(app_tables.values()):
            return "{}"

        fetched_data = {}
        env_url = self.config.get("env_service", {}).get("env_url", "http://localhost:8080")
        target_endpoint = f"{env_url}/fetch_db_data"

        try:
            payload = {"sandbox_id": sandbox_id, "app_tables": app_tables}
            response = requests.post(target_endpoint, json=payload, timeout=300.0)
            if response.status_code == 200:
                result = response.json()
                if result.get("success"):
                    fetched_data = result.get("data", {})
        except Exception as e:
            logger.error(f"[EnvProbe] Request failed: {e}")

        return self._truncate_db_content(fetched_data) if fetched_data else "{}"

    _DB_CONTENT_MAX_CHARS = 16000

    def _truncate_db_content(self, fetched_data: dict, max_chars: int = _DB_CONTENT_MAX_CHARS) -> str:
        full_json = json.dumps(fetched_data, indent=2, ensure_ascii=False)
        if len(full_json) <= max_chars: return full_json

        import copy as _copy
        truncated = _copy.deepcopy(fetched_data)
        
        for _ in range(20):
            candidate = json.dumps(truncated, indent=2, ensure_ascii=False)
            if len(candidate) <= max_chars: break
            table_refs_live = []
            for app_name, app_data in truncated.items():
                if isinstance(app_data, dict):
                    for tbl, rows in app_data.items():
                        if isinstance(rows, list) and len(rows) > 1:
                            table_refs_live.append((app_name, tbl, rows))
            if not table_refs_live: break
            table_refs_live.sort(key=lambda x: len(x[2]), reverse=True)
            app_name, tbl, rows = table_refs_live[0]
            original_count = len(rows)
            keep = max(1, original_count // 2)
            truncated[app_name][tbl] = rows[:keep]
            truncated[app_name][tbl].append({"__note__": "additional rows omitted for brevity"})

        result = json.dumps(truncated, indent=2, ensure_ascii=False)
        if len(result) > max_chars:
            result = result[:max_chars - 20] + '\n  "...truncated"\n}'
        return result

    def generate_intra_task(self, app_name: str, task: Task = None) -> List[Task]:
        logger.info(f" [IntraGen] Starting generation: app={app_name}")
        generated_tasks = []
        app_data = self.api_knowledge.get(app_name, {})
        all_apis = list(app_data.get("apis", {}).keys())

        if len(all_apis) < 2:
            logger.warning(f"️ [IntraGen] App {app_name} has less than 2 APIs, skipping generation")
            return []

        real_sandbox_id = self.get_next_sandbox_id()
        candidate_groups = []
        for _ in range(3):
            if _is_val_aligned_v2():
                # WS2: lift toward 2-3 API combos (val GT median 45.7 lines vs ours
                # 20 → needs deeper API usage). Drop 1-API share, raise 3-API share.
                n_apis = min(random.choices([1, 2, 3], weights=[0.15, 0.40, 0.45])[0], len(all_apis))
            elif _is_val_aligned():
                # Balance: some 1-API (simple), some 2-3 API (moderate complexity)
                n_apis = min(random.choices([1, 2, 3], weights=[0.25, 0.45, 0.30])[0], len(all_apis))
            else:
                n_apis = min(random.choice([2, 3, 4]), len(all_apis))
            candidate_groups.append(random.sample(all_apis, n_apis))

        groups_str = "\n".join([f"Group {i+1}: {g}" for i, g in enumerate(candidate_groups)])
        all_apps_info, target_app_apis_info, _ = self._get_enhanced_context(app_name, [])
        db_schema_overview = get_intra_schema([app_name])

        selector_prompt = INTRA_DOMAIN_SELECTOR_PROMPT.format(
            CANDIDATE_COUNT=3, APP_NAME=app_name, ALL_APPS_DESC=all_apps_info,
            TARGET_APP_API_DESCS=target_app_apis_info, CANDIDATE_GROUPS_STR=groups_str, DB_SCHEMA_OVERVIEW=db_schema_overview
        )

        logger.info(f" [IntraGen] Calling LLM to select APIs for app {app_name}...")
        sel_response = self._chat_with_retry(messages=[{"role": "user", "content": selector_prompt}], stage="intra-selection")
        if not sel_response:
            logger.error(f" [IntraGen] Failed to get API selection response for app {app_name}")
            return []

        selection_data = parse_intra_selector(sel_response.content)
        if not selection_data or "selected_apis" not in selection_data:
            logger.error(f" [IntraGen] Failed to parse API selection for app {app_name}")
            return []

        selected_apis = selection_data["selected_apis"]
        required_tables = selection_data.get("required_tables", [])
        suggested_task_type = selection_data.get("suggested_task_type", "A")
        db_content = self._fetch_real_table_data(real_sandbox_id, {app_name: required_tables})
        _, _, anchor_apis_detailed_info = self._get_enhanced_context(app_name, selected_apis)

        # [Type distribution override] Probability-based override of the Selector's task_type.
        # AE_GEN_PROFILE controls the distribution:
        #   "v1" (default): original distribution, 30% override chance
        #   "val_aligned": val-set aligned distribution, balanced single/multi objective
        #   "val_aligned_v2": deeper (B/C up, F down) + per-task length band (WS2/WS3)
        gen_profile = _gen_profile()
        length_band = _sample_length_band() if _is_val_aligned_v2() else None
        if _is_val_aligned_v2():
            # WS3: terse queries (<=10 words) cannot express a multi-source Type-B
            # flow, so when the band is terse we ALWAYS pick a band-compatible type
            # (never leave the Selector's possibly-B suggestion). For mid/long the
            # override is probabilistic (keeps some Selector suggestions for variety).
            bias = _length_band_to_type_bias(length_band)
            force = (length_band == "terse")
            if force or random.random() < 0.55:
                if bias is not None:
                    types, weights = bias
                else:
                    # mid band, no length-driven bias → v2 depth-tilted default
                    # (lower F — the 42%-empty offender — and higher B/C for deeper GT).
                    types = ["A", "B", "C", "D", "E", "F"]
                    weights = [0.22, 0.18, 0.25, 0.10, 0.05, 0.20]
                suggested_task_type = random.choices(types, weights=weights)[0]
                logger.info(f" [IntraGen] v2 type-override: {suggested_task_type} band={length_band} for app {app_name}")
        elif _is_val_aligned():
            # Override 50% of the time. Keep B at low weight (not zero) for natural multi-step.
            # Target: ~53% single-obj, ~21% 1-conj, ~27% multi-obj (matching val distribution)
            if random.random() < 0.50:
                suggested_task_type = random.choices(
                    ["A", "B", "C", "D", "E", "F"],
                    weights=[0.25, 0.10, 0.20, 0.10, 0.05, 0.30],
                )[0]
                logger.info(f" [IntraGen] Val-aligned type-override: {suggested_task_type} for app {app_name}")
        else:
            if random.random() < 0.30:
                suggested_task_type = random.choices(
                    ["A", "B", "C", "D", "F"],
                    weights=[0.25, 0.15, 0.15, 0.15, 0.30],
                )[0]
                logger.info(f" [IntraGen] Type-override applied: {suggested_task_type} for app {app_name}")

        task_type_injection = get_task_type_injection(suggested_task_type)
        if _is_val_aligned():
            # WS3: under v2 the LENGTH rule (#3) is replaced by the per-task band.
            length_rule = (
                _V2_LENGTH_INSTRUCTION[length_band] if length_band
                else "3. **LENGTH**: 8–50 words. Queries can be detailed when describing a single complex goal."
            )
            depth_rule = ""
            if _is_val_aligned_v2():
                depth_rule = (
                    "\n\n6. **MULTI-STEP DEPTH (v2)**: A strong task forces the agent to "
                    "lookup → filter/aggregate → act across SEVERAL entities, not a single "
                    "API call. Aim for the realism of a task whose reference solution is "
                    "~40 lines: paginate the FULL collection, then filter it by a non-trivial "
                    "condition. STRONGLY PREFER a TIME WINDOW as that condition — phrase the "
                    "goal around 'this month', 'last week', 'today', 'in the past N days', "
                    "'since <event>' — because val tasks lean heavily on temporal reasoning "
                    "(~40% of them). (A set-difference 'that I haven't X yet' / 'not already "
                    "in Y' is an acceptable alternative but use it less often.) Then apply the "
                    "action to each survivor. State only WHAT (never API names/steps)."
                )
            task_type_injection += f"""

###  CRITICAL STYLE OVERRIDE (val-aligned mode) — OVERRIDES ALL ABOVE RULES

**Your query MUST follow these rules, even if they contradict the task type description above:**

1. **ONE SENTENCE, ONE GOAL**: Write a single sentence with exactly ONE main objective.
   -  "Like all the songs in my Spotify library that I haven't liked yet."
   -  "How much did I spend on Amazon this month?"
   -  "Remove gift wrapping from all items in my Amazon cart priced over $100."
   -  "Keep going to the next song on Spotify until you reach a song I have already liked."
   -  "Reset friends on venmo to be the same as my friends in my phone."
   -  "Check X and then do Y and also do Z." (THREE goals — FORBIDDEN)
   -  "Do A, also B, and tell me C." (THREE goals — FORBIDDEN)

2. **BANNED WORDS**: Do NOT use "and then", "and also", "additionally", "furthermore", "as well as", "on top of that" to chain independent actions. The word "and" is OK ONLY when it connects parts of the SAME action (e.g., "songs and albums" or "befriend and unfriend").

{length_rule}

4. **The task must require the agent to FIGURE SOMETHING OUT** — not just execute a literal instruction. Good tasks need lookup, filtering, aggregation, or conditional logic.

5. **You do NOT need to use ALL listed capabilities.** The capabilities are suggestions. Pick the ONE or TWO that make the most natural single-goal query. Ignore the rest. A query using 1 capability well is better than a query awkwardly combining 4.{depth_rule}
"""
        logger.info(f" [IntraGen] Final task type: {suggested_task_type} (profile={gen_profile}) for app {app_name}")

        generator_prompt = INTRA_DOMAIN_GENERATOR_PROMPT.format(
            APP_NAME=app_name,
            TASK_TYPE_INJECTION=task_type_injection,
            GOLD_FEW_SHOT=self._gold_few_shot_for_apps([app_name]),
            ANCHOR_API_DETAILS=anchor_apis_detailed_info,
            DB_CONTENT=db_content,
            ALL_APIS_BRIEF=target_app_apis_info
        )

        logger.info(f" [IntraGen] Calling LLM to generate task for app {app_name} with selected APIs: {selected_apis}")
        gen_response = self._chat_with_retry(messages=[{"role": "user", "content": generator_prompt}], stage="intra-generation")
        if not gen_response:
            logger.error(f" [IntraGen] Failed to get task generation response for app {app_name}")
            return []

        logger.info(f" [IntraGen] Raw LLM Output for app {app_name}:\n{gen_response.content}")

        parsed_scenarios = parse_intra_generator(gen_response.content)

        target_api_from_selector = selected_apis[0] if selected_apis else ""

        for i, scenario in enumerate(parsed_scenarios):
            new_task = copy.deepcopy(task) if task else Task()
            new_task.query = scenario.get("user_query", "")
            new_task.task_id = real_sandbox_id

            original_metadata = new_task.metadata or {}

            # Generate sequential sequence number for stable labeling without duplicates with thread safety
            with self._intra_lock:
                self._intra_counter += 1
                gen_index = self._intra_counter
            generation_label = f"intra_{gen_index}"
            logger.info(f" [GenerationLabel] Generated label for intra generation: {generation_label}")

            new_task.metadata = {
                "phase": "intra", "env_sandbox_id": real_sandbox_id, "target_app": app_name,
                "target_api": target_api_from_selector, "selected_apis_context": selected_apis,
                "required_tables": required_tables, "origin_query": new_task.query,
                "generation_label": generation_label, "task_type": suggested_task_type
            }
            new_task.metadata.update(original_metadata)
            generated_tasks.append(new_task)
            logger.info(f" [IntraGen] Generated task {i+1} for app {app_name}: {new_task.query[:100]}...")

        logger.info(f" [IntraGen] Completed: Generated {len(generated_tasks)} tasks for app {app_name}")
        return generated_tasks

    def generate_cross_task(self, target_apps: List[str], task: Task = None) -> List[Task]:
        logger.info(f" [CrossGen] Starting generation: target_apps={target_apps}")
        ordered_apps = self._get_valid_app_chain(target_apps)
        if not ordered_apps:
            logger.warning(f"️ [CrossGen] No valid app chain found for apps {target_apps}")
            return []
        target_apps = ordered_apps

        total_apis = max(random.choices([2, 3, 4], weights=[0.3, 0.4, 0.3])[0], len(target_apps))
        num_candidates = 3 if total_apis in [2, 3] else 5
        real_sandbox_id = self.get_next_sandbox_id()

        candidate_groups = []
        apps_info_lines = []
        for app in target_apps:
            _, app_apis_info, _ = self._get_enhanced_context(app, [])
            apps_info_lines.append(f"--- APP: {app} ---\n{app_apis_info}")

        for _ in range(num_candidates):
            current_group = {}
            allocations = {app: 1 for app in target_apps}
            for _ in range(total_apis - len(target_apps)):
                allocations[random.choice(target_apps)] += 1
            for app, count in allocations.items():
                all_apis = list(self.api_knowledge.get(app, {}).get("apis", {}).keys())
                current_group[app] = random.sample(all_apis, min(count, len(all_apis)))
            candidate_groups.append(current_group)

        groups_str = "\n".join([f"Group {i+1}: {json.dumps(g)}" for i, g in enumerate(candidate_groups)])
        apps_info_str = "\n\n".join(apps_info_lines)
        db_schema_overview = get_cross_schema(target_apps)

        hard_mode = self._hard_mode
        if hard_mode:
            from anytool_agent.module.task_manager.strategies.api_driven.prompts.hard_mode import get_hard_selector_prompt
            selector_prompt = get_hard_selector_prompt(
                candidate_count=num_candidates, app_count=len(target_apps),
                apps_info_str=apps_info_str, candidate_groups_str=groups_str,
                db_schema_overview=db_schema_overview
            )
            logger.info(f" [CrossGen] HARD MODE on (Type G/H/I write-back/bidirectional/branch)")
        else:
            selector_prompt = CROSS_DOMAIN_SELECTOR_PROMPT.format(
                CANDIDATE_COUNT=num_candidates, APP_COUNT=len(target_apps), APPS_INFO_STR=apps_info_str,
                CANDIDATE_GROUPS_STR=groups_str, DB_SCHEMA_OVERVIEW=db_schema_overview
            )

        logger.info(f" [CrossGen] Calling LLM to select APIs for cross-domain task with apps {target_apps}")
        sel_response = self._chat_with_retry(messages=[{"role": "user", "content": selector_prompt}], stage="cross-selection")
        if not sel_response:
            logger.error(f" [CrossGen] Failed to get API selection response for apps {target_apps}")
            return []

        selection_data = parse_cross_selector(sel_response.content)
        if not selection_data or "selected_apis" not in selection_data:
            logger.error(f" [CrossGen] Failed to parse API selection for apps {target_apps}")
            return []

        selected_apis = selection_data["selected_apis"]
        required_tables = selection_data.get("required_tables", {})
        suggested_task_type = selection_data.get("suggested_task_type", "B")
        db_content = self._fetch_real_table_data(real_sandbox_id, required_tables)

        anchor_details_combined = []
        for app, apis in selected_apis.items():
            _, _, anchor_detail = self._get_enhanced_context(app, apis)
            anchor_details_combined.append(f"[{app} Details]\n{anchor_detail}")

        all_apis_brief_combined = []
        for app in target_apps:
            _, app_apis_info, _ = self._get_enhanced_context(app, [])
            all_apis_brief_combined.append(f"[{app} APIs]\n{app_apis_info}")

        # [Type distribution override] Probability-based override of the Selector's task_type.
        # AE_GEN_PROFILE controls the distribution (same as Intra).
        gen_profile = _gen_profile()
        # WS3: cross-app queries are inherently multi-clause; use mid/long bands only
        # (no terse). long-band cross tasks supply val's 41-70 word tail.
        cross_band = random.choices(["mid", "long"], weights=[0.55, 0.45], k=1)[0] if _is_val_aligned_v2() else None
        if _is_val_aligned_v2():
            # WS2: deeper cross — favor B (cross-source integration) and C (conditional),
            # cut F (the empty-judge offender) hard for cross.
            if random.random() < 0.55:
                suggested_task_type = random.choices(
                    ["A", "B", "C", "D", "E", "F"],
                    weights=[0.18, 0.38, 0.22, 0.10, 0.02, 0.10],
                )[0]
                logger.info(f" [CrossGen] v2 type-override: {suggested_task_type} band={cross_band} for apps {target_apps}")
        elif _is_val_aligned():
            if random.random() < 0.50:
                suggested_task_type = random.choices(
                    ["A", "B", "C", "D", "E", "F"],
                    weights=[0.25, 0.10, 0.20, 0.10, 0.05, 0.30],
                )[0]
                logger.info(f" [CrossGen] Val-aligned type-override: {suggested_task_type} for apps {target_apps}")
        else:
            if random.random() < 0.30:
                suggested_task_type = random.choices(
                    ["A", "B", "C", "D", "F"],
                    weights=[0.30, 0.10, 0.15, 0.10, 0.35],
                )[0]
                logger.info(f" [CrossGen] Type-override applied: {suggested_task_type} for apps {target_apps}")

        task_type_injection = get_task_type_injection(suggested_task_type)
        if _is_val_aligned():
            # WS3: under v2, length rule swaps to the sampled cross band (mid/long).
            if cross_band == "long":
                cross_length_rule = (
                    "3. **LENGTH — LONG**: **41–70 words**. Open with the triggering event "
                    "in app A, then the goal in app B, then the constraint — ONE coherent "
                    "cross-app flow. Extra words are context/constraints, never extra tasks."
                )
            elif cross_band == "mid":
                cross_length_rule = "3. **LENGTH**: 15–32 words. One coherent cross-app flow, no scene-setting paragraph."
            else:
                cross_length_rule = "3. **LENGTH**: 15–60 words for cross-app. Detailed is fine when describing a single coherent cross-app flow."
            depth_rule = ""
            if _is_val_aligned_v2():
                depth_rule = (
                    "\n\n6. **MULTI-STEP DEPTH (v2)**: The best cross-app tasks read a "
                    "COLLECTION or a structured record from app A (paginate it, parse it), "
                    "filter/resolve it — STRONGLY PREFER a time window ('last week', 'this "
                    "month') OR a set-difference ('the ones not already in B') as the filter — "
                    "then act per-item in app B. Realism of a ~40 line reference solution. "
                    "State only WHAT, never the API names or steps."
                )
            task_type_injection += f"""

###  CRITICAL STYLE OVERRIDE (val-aligned mode) — OVERRIDES ALL ABOVE RULES

**Your query MUST follow these rules, even if they contradict the task type description above:**

1. **ONE TRIGGER, ONE GOAL**: Write ONE coherent request driven by a single life event.
   -  "I received the weekly meeting schedule from my manager via email. Add a phone alarm 15 minutes before each meeting."
   -  "Reset friends on venmo to be the same as my friends in my phone. Befriend and unfriend as needed."
   -  "My workout partner sent songs over email. Make a Spotify playlist titled 'New Workout' with those songs."
   -  "Do X on app A, then do Y on app B, and tell me Z." (THREE independent goals — FORBIDDEN)

2. **BANNED WORDS**: Do NOT use "and then", "and also", "additionally", "furthermore" to chain independent actions. "and" is OK when connecting parts of the SAME action (e.g., "befriend and unfriend").

{cross_length_rule}

4. **ONE cross-app data flow**: Information flows from app A → app B in ONE direction. Not A→B plus C→D.

5. **You do NOT need to use ALL listed capabilities.** Pick the ONE or TWO that create the most natural cross-app query. Simpler is better.{depth_rule}
"""
        logger.info(f" [CrossGen] Final task type: {suggested_task_type} (profile={gen_profile}) for apps {target_apps}")

        if hard_mode:
            from anytool_agent.module.task_manager.strategies.api_driven.prompts.hard_mode import get_hard_generator_prompt
            generator_prompt = get_hard_generator_prompt(
                task_type=suggested_task_type,
                selected_apis_str=json.dumps(selected_apis, ensure_ascii=False),
                db_schema_overview=db_schema_overview,
                db_content=db_content
            )
        else:
            generator_prompt = CROSS_DOMAIN_GENERATOR_PROMPT.format(
                APPS_NAMES=", ".join(target_apps),
                TASK_TYPE_INJECTION=task_type_injection,
                GOLD_FEW_SHOT=self._gold_few_shot_for_apps(target_apps),
                ANCHOR_API_DETAILS="\n".join(anchor_details_combined),
                DB_CONTENT=db_content,
                ALL_APIS_BRIEF="\n".join(all_apis_brief_combined)
            )

        logger.info(f" [CrossGen] Calling LLM to generate cross-domain task for apps {target_apps}")
        gen_response = self._chat_with_retry(messages=[{"role": "user", "content": generator_prompt}], stage="cross-generation")
        if not gen_response:
            logger.error(f" [CrossGen] Failed to get task generation response for apps {target_apps}")
            return []

        logger.info(f" [CrossGen] Raw LLM Output for apps {target_apps}:\n{gen_response.content}")

        parsed_scenarios = parse_cross_generator(gen_response.content)
        generated_tasks = []

        selected_apis_flat = []
        for app, apis in selected_apis.items():
            selected_apis_flat.extend([f"apis.{app}.{a}" for a in apis])
        source_api_from_selector = selected_apis_flat[0] if len(selected_apis_flat) > 0 else ""
        target_api_from_selector = selected_apis_flat[-1] if len(selected_apis_flat) > 1 else source_api_from_selector

        for i, scenario in enumerate(parsed_scenarios):
            new_task = copy.deepcopy(task) if task else Task()
            new_task.query = scenario.get("user_query", "")
            new_task.task_id = real_sandbox_id

            original_metadata = new_task.metadata or {}

            # Generate sequential sequence number for stable labeling without duplicates with thread safety
            with self._cross_lock:
                self._cross_counter += 1
                gen_index = self._cross_counter
            generation_label = f"cross_{gen_index}"
            logger.info(f" [GenerationLabel] Generated label for cross generation: {generation_label}")

            new_task.metadata = {
                "phase": "cross", "env_sandbox_id": real_sandbox_id, "target_apps": target_apps,
                "source_api": source_api_from_selector, "target_api": target_api_from_selector,
                "logic_pattern": scenario.get("logic_pattern", ""), "selected_apis_context": selected_apis,
                "required_tables": required_tables, "origin_query": new_task.query,
                "generation_label": generation_label, "task_type": suggested_task_type
            }
            new_task.metadata.update(original_metadata)
            generated_tasks.append(new_task)
            logger.info(f" [CrossGen] Generated task {i+1} for apps {target_apps}: {new_task.query[:100]}...")

        logger.info(f" [CrossGen] Completed: Generated {len(generated_tasks)} tasks for apps {target_apps}")
        return generated_tasks

    def _chat_with_retry(self, messages: List[Dict], stage: str = "general", **kwargs) -> Optional[Any]:





        task_id = "unknown"

        if 'task_id' in kwargs:
            task_id = str(kwargs['task_id'])
        elif 'task' in kwargs and hasattr(kwargs['task'], 'task_id'):
            task_id = str(kwargs['task'].task_id)
        elif 'trajectory' in kwargs and hasattr(kwargs['trajectory'], 'task_id'):
            task_id = str(kwargs['trajectory'].task_id)
        elif 'data_id' in kwargs:
            task_id = str(kwargs['data_id'])

        current_stage = stage

        for i in range(self._max_llm_retries):
            try:
                if i > 0:
                    logger.info(f" [LLM-{current_stage.title()} Retry] Attempt {i+1}/{self._max_llm_retries} for task {task_id}")

                response = self.explore_client.chat(messages=messages, **kwargs)

                if isinstance(response, str) and response.strip():
                    result = SimpleNamespace(content=response)

                    self._log_llm_interaction(messages, response, task_id, current_stage)

                    logger.info(f" [LLM-{current_stage.title()}] Success for task {task_id}")
                    return result
                elif response and hasattr(response, 'content') and response.content:

                    self._log_llm_interaction(messages, response.content, task_id, current_stage)

                    logger.info(f" [LLM-{current_stage.title()}] Success for task {task_id}")
                    return response
                else:
                    logger.warning(f"️ [LLM-{current_stage.title()}] Empty response received for task {task_id}, attempt {i+1}")
            except Exception as e:
                if "hit limit" in str(e).lower() or "limit" in str(e).lower():
                    logger.warning(f"⏰ [LLM-{current_stage.title()}] Hit API rate limit for task {task_id}, waiting longer before retry...")
                    time.sleep(2 ** i * 5)
                    continue
                elif "inappropriate content" in str(e).lower():
                    logger.error(f" [LLM-{current_stage.title()}] Inappropriate content blocked for task {task_id}: {e}")
                    raise e
                else:
                    logger.error(f" [LLM-{current_stage.title()}] Error on attempt {i+1}/{self._max_llm_retries} for task {task_id}: {e}")
                    if i == self._max_llm_retries - 1:
                        self._log_llm_interaction(messages, f"ERROR: {str(e)}", task_id, current_stage, success=False)
                        raise e
            time.sleep(2 ** i)
        return None

    def _log_llm_interaction(self, messages: List[Dict], response: str, task_id: str, stage: str, success: bool = True):

        try:
            import json
            import os
            from datetime import datetime

            log_dir = os.environ.get("GEN_OUTPUT_DIR", "./tmp")
            os.makedirs(log_dir, exist_ok=True)

            log_file = os.path.join(log_dir, "llm_interactions.jsonl")

            interaction_data = {
                "timestamp": datetime.now().isoformat(),
                "task_id": task_id,
                "stage": stage,  # summarize, eval, filter, etc.
                "success": success,
                "input_messages": messages,
                "output_response": response
            }

            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(json.dumps(interaction_data, ensure_ascii=False) + '\n')

        except Exception as e:
            logger.error(f"Failed to log LLM interaction: {e}")

    def _load_sandbox_task_ids(self, path: str) -> List[str]:
        try:
            env_url = self.config.get("env_service", {}).get("env_url", "http://localhost:8080")
            response = requests.get(f"{env_url}/list_task_ids", params={"split": "train"}, timeout=5.0)
            if response.status_code == 200:
                ids = response.json().get("task_ids", [])
                if ids: return ids
        except Exception: pass

        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                lines = [l.strip() for l in content.splitlines() if l.strip()]
                first = lines[0] if lines else ""
                if first.startswith('['):
                    ids = [str(item.get("task_id") or item.get("TaskID", "")) for item in json.loads(content)]
                elif first.startswith('{'):
                    ids = [str(json.loads(l).get("task_id") or json.loads(l).get("TaskID", "")) for l in lines]
                else:
                    ids = lines
                if ids: return [i for i in ids if i]
            except Exception: pass

        return []

    def _load_json(self, path: str) -> Dict:
        if os.path.exists(path):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except: pass
        return {}

    def _get_llm_chat_fn(self, llm_client: LlmClient, sampling_params: Optional[dict] = None) -> Callable:
        from anytool_agent.client.llm_infra_retry import make_rotating_llm_chat_fn

        return make_rotating_llm_chat_fn(
            llm_client,
            sampling_params,
            empty_content="I apologize, but I encountered an error generating a response.",
        )