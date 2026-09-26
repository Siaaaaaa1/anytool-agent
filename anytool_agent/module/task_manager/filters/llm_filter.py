"""
anytool_agent/module/task_manager/filters/llm_filter.py
Module: llm_filter.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import copy
import random
import time
import json
import os
import uuid
import logging
import threading
import re
from typing import Callable, Optional, Sequence, List, Any, Dict, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from loguru import logger
from tqdm import tqdm

from anytool_agent.client.env_client import EnvClient
from anytool_agent.module.agent_flow.agent_flow import AgentFlow
from anytool_agent.module.agent_flow.base_agent_flow import BaseAgentFlow
from anytool_agent.module.env_manager.env_worker import EnvWorker
from anytool_agent.module.exp_manager.exp_manager import TrajExpConfig
from anytool_agent.module.task_manager.agent_flow import ModifiedAgentFlow
from anytool_agent.module.task_manager.base import LlmClient
from anytool_agent.client.llm_client import LlmRateLimitException, DashScopeClient
from anytool_agent.client.llm_infra_retry import make_rotating_llm_chat_fn
from anytool_agent.module.task_manager.rl_aligned_sft_distill import _traj_is_empty

_FILTER_ROLLOUT_RETRIES = int(os.environ.get("FILTER_ROLLOUT_RETRIES", "3"))

from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.schema.trajectory import Trajectory
from anytool_agent.module.task_manager.rewards.integrated_reward_gt import IntegratedRewardCalculator_GT
from anytool_agent.module.task_manager.rewards.bfcl_reward_calculator import BFCLProcessRewardCalculator
from anytool_agent.module.task_manager.rewards.bfcl_integrated_reward_gt import BFCLIntegratedRewardCalculator_GT
from anytool_agent.module.task_manager.strategies.bfcl.gt_extractor import extract_bfcl_gt_from_history
from anytool_agent.module.task_manager.strategies.common.prompts.prompt_extract_refsol import (
    get_task_summarize_prompt,
    parse_tasks_from_response,
)

from . import TaskPostFilter

std_logger = logging.getLogger(__name__)

class LlmFilter(TaskPostFilter):




    def __init__(self, env_url: str, llm_client: LlmClient, num_threads: int, *, tokenizer, config):



        self._env_client = EnvClient(env_url)
        self._num_threads = num_threads
        self._tokenizer = tokenizer
        self._config = config
        self._lock = threading.Lock()
        self._io_lock = threading.Lock()

        try:
            logger.info("️ [LlmFilter] Initializing DashScopeClient for tier polling.")
            self._llm_client = DashScopeClient(
                model_name=os.environ.get("AE_FILTER_MODEL", "qwen3-max"),
                temperature=config.get("exploration_llm_temperature", 0.7)
            )
        except Exception as e:
            logger.error(f"Failed to init DashScopeClient: {e}. Using passed client.")
            self._llm_client = llm_client

        self.output_dir = os.environ.get("GEN_OUTPUT_DIR", "./data/output/filter_logs")
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir, exist_ok=True)
            
        self.success_file = os.path.join(self.output_dir, "post_filter_success.jsonl")
        self.rejected_file = os.path.join(self.output_dir, "post_filter_rejected.jsonl")

    def _save_to_log(self, item: TaskObjective, is_success: bool, reason: str = ""):

        target_file = self.success_file if is_success else self.rejected_file
        with self._io_lock:
            try:
                data = item.dict()
                data["filter_info"] = {
                    "is_success": is_success,
                    "reason": reason,
                    "timestamp": time.time()
                }
                with open(target_file, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(data, ensure_ascii=False) + "\n")
            except Exception as e:
                logger.error(f"Failed to save log: {e}")

    def filter(self, tasks: Sequence[TaskObjective]) -> list[TaskObjective]:
        if not tasks:
            return []
        return self._filter_with_threadpool(tasks)

    def _filter_with_threadpool(self, tasks: Sequence[TaskObjective]) -> list[TaskObjective]:

        res = []

        total_tasks = len(tasks)
        logger.info(f" [Post-Filter] Starting filter for {total_tasks} tasks")

        progress = tqdm(total=len(tasks), desc=" [Post-Filter] Tier Polling & Sorting")
        with ThreadPoolExecutor(max_workers=self._num_threads) as executor:
            future_to_task = {
                executor.submit(self._execute_strategy1, task): task
                for task in tasks
            }

            successful_tasks = 0
            failed_tasks = 0

            for future in as_completed(future_to_task):
                original_task = future_to_task[future]
                progress.update(1)
                try:
                    t = future.result()
                    if t is not None:
                        res.append(t)
                        successful_tasks += 1
                        self._save_to_log(t, is_success=True)
                    else:
                        failed_tasks += 1
                        self._save_to_log(original_task, is_success=False, reason="Rejected: All model tiers failed.")
                except Exception as e:
                    logger.exception(f" Error processing task {original_task.task.task_id}: {e}")
                    failed_tasks += 1
                    self._save_to_log(original_task, is_success=False, reason=f"Exception: {str(e)}")
                    continue

        progress.close()

        success_rate = successful_tasks / total_tasks if total_tasks > 0 else 0
        logger.info(f" [Post-Filter] Filtering completed: Total={total_tasks}, Passed={successful_tasks}, Rejected={failed_tasks}, Success Rate={success_rate:.2%}")

        return res

    def _execute_strategy1(self, task: TaskObjective) -> TaskObjective | None:





        candidate_models = ["qwen3-max", "qwen3-235b-a22b-instruct-2507"]

        total_attempts = 0
        failed_attempts = 0
        is_bfcl_task = getattr(task.task, 'env_type', 'appworld') == 'bfcl'

        for attempt, model_name in enumerate(candidate_models):
            total_attempts += 1
            try:
                logger.info(f" [Filter] Task {task.task.task_id} -> Trying {model_name} (Attempt {attempt+1})")

                sampling_params = {
                    "model": model_name,
                    "temperature": self._config.get("exploration_llm_temperature", 0.7)
                }

                if is_bfcl_task:
                    variant_type = ""
                    if task.task.metadata:
                        variant_type = task.task.metadata.get("variant_type", "")
                    reward_calculator = BFCLIntegratedRewardCalculator_GT(
                        task=task.task, variant_type=variant_type,
                    )
                else:
                    reward_calculator = IntegratedRewardCalculator_GT(task=task.task)

                worker = EnvWorker(
                    task.task,
                    config=self._config,
                    thread_index=0,
                    tokenizer=self._tokenizer
                )

                agent_flow = ModifiedAgentFlow(
                    enable_context_generator=False,
                    llm_chat_fn=self._get_llm_chat_fn(sampling_params=sampling_params),
                    tokenizer=self._tokenizer,
                    config=self._config,
                    reward_calculator=reward_calculator
                )
                agent_flow._reward_calculator = reward_calculator

                assert task.task.query is not None, "Task query is missing"

                filter_system_prompt = (
                    None if is_bfcl_task
                    else make_solver_tip_prompt(task.task.query, getattr(task.task, 'ground_truth', ""))
                )

                original_query = task.task.query
                if is_bfcl_task:
                    gt_str = getattr(task.task, 'ground_truth', '') or ''
                    task.task.query = _inject_bfcl_hints(original_query, gt_str)

                try:
                    traj = None
                    for infra_try in range(max(1, _FILTER_ROLLOUT_RETRIES)):
                        try:
                            traj = worker.execute(
                                data_id=task.task.task_id,
                                rollout_id=f"filter_{model_name}_i{infra_try}",
                                traj_exp_config=TrajExpConfig(add_exp=False),
                                agent_flow=agent_flow,
                                tmux={'step': [0], 'token': [0]},
                                stop=[False],
                                system_prompt=filter_system_prompt
                            )
                        except LlmRateLimitException as e:
                            logger.warning(
                                f"⏳ [Filter] 429 on {model_name} task {task.task.task_id} "
                                f"infra {infra_try+1}/{_FILTER_ROLLOUT_RETRIES}: {e}"
                            )
                            time.sleep(min(2 ** min(infra_try, 8), 30))
                            continue
                        if traj and not _traj_is_empty(traj):
                            break
                        logger.warning(
                            f"⏳ [Filter] infra empty rollout on {model_name} "
                            f"task {task.task.task_id} retry {infra_try+1}/{_FILTER_ROLLOUT_RETRIES}"
                        )
                        time.sleep(min(2 ** min(infra_try, 8), 30))
                    else:
                        logger.warning(
                            f"⏭️ [Filter] {model_name} exhausted infra retries for {task.task.task_id}"
                        )
                        continue
                finally:
                    if is_bfcl_task:
                        task.task.query = original_query

                if traj and traj.reward:
                    score = traj.reward.outcome
                    if score >= 0.85:
                        logger.info(f" [Filter] Task {task.task.task_id} PASSED with {model_name} (Score: {score:.3f})")
                        logger.info(f"   Reason: {getattr(traj.reward, 'reason', 'No detailed reason provided')}")
                        task.task.metadata = task.task.metadata or {}
                        task.task.metadata["filter_model"] = model_name
                        if is_bfcl_task:
                            return self._rewrite_bfcl_gt_from_trajectory(task, traj)
                        return self._rewrite_new_gt(task, traj)
                    else:
                        failed_attempts += 1
                        logger.warning(f" [Filter] Task {task.task.task_id} FAILED with {model_name} (Score: {score:.3f} < 0.9)")
                        logger.info(f"   Reason: {getattr(traj.reward, 'reason', 'No detailed reason provided')}")

                logger.warning(f"⏭️ [Filter] {model_name} failed/low-score for {task.task.task_id}. Falling back to next tier...")

            except Exception as e:
                failed_attempts += 1
                logger.error(f" [Filter] Exception with {model_name} on task {task.task.task_id}: {e}")
                continue

        success_rate = (total_attempts - failed_attempts) / total_attempts if total_attempts > 0 else 0
        logger.warning(f" [Filter] Task {task.task.task_id} FINAL RESULT - Attempts: {total_attempts}, Failed: {failed_attempts}, Success Rate: {success_rate:.2%}")

        return None

    def _rewrite_bfcl_gt_from_trajectory(self, task: TaskObjective, trajectory: Trajectory) -> TaskObjective:

        md = getattr(task.task, "metadata", None) or {}
        if md.get("use_preserved_query_for_gt") and getattr(task.task, "ground_truth", None):
            logger.info(
                f" [BFCL-GT] Preserving query-aligned GT for {task.task.task_id} "
                f"(skip trajectory rewrite)"
            )
            return task
        steps = getattr(trajectory, "steps", None) or []
        history = [dict(s) for s in steps if isinstance(s, dict)]
        gt_turns = extract_bfcl_gt_from_history(history)
        if not gt_turns:
            logger.warning(f"️ [BFCL-GT] Failed to extract GT for {task.task.task_id}")
            return task

        gt_str = json.dumps(gt_turns, ensure_ascii=False)
        if task.task.origin_ground_truth is None:
            task.task.origin_ground_truth = getattr(task.task, "ground_truth", None)
        task.task.ground_truth = gt_str
        task.ground_truth = gt_str
        logger.info(
            f" [BFCL-GT] Extracted {len(gt_turns)} GT turns for {task.task.task_id}"
        )
        return task

    def _validate(self, task: TaskObjective, trajectory: Trajectory) -> bool:

        try:
            validator = TrajectoryEvaluator(self._llm_client)
            return validator.evaluate_trajectory_success(task, trajectory)
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return False

    def _rewrite_new_gt(self, task: TaskObjective, trajectory: Trajectory) -> TaskObjective:

        sys_prompt, user_prompt = get_task_summarize_prompt([trajectory], [task], None)
        messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]

        try:
            logger.info(f" [GT-Rewrite] Calling LLM for task {task.task.task_id} to extract ground truth...")
            llm_output_dict = self._get_llm_chat_fn()(messages)
            llm_output = llm_output_dict.get("content", "")

            logger.info(f" [GT-Rewrite] Raw LLM Output for {task.task.task_id}:\n{llm_output}")

            gt = parse_tasks_from_response(llm_output)
            if gt is not None:
                if task.task.origin_ground_truth is None:
                    task.task.origin_ground_truth = task.task.ground_truth
                task.ground_truth = gt
                logger.info(f" [GT-Rewrite] Successfully extracted ground truth for task {task.task.task_id}")
            else:
                logger.warning(f"️ [GT-Rewrite] Failed to parse ground truth from LLM output for task {task.task.task_id}")

        except Exception as e:
            logger.error(f" [GT-Rewrite] Failed to rewrite GT for task {task.task.task_id}: {e}")

        return task
        
    def _get_llm_chat_fn(self, sampling_params: Optional[dict] = None) -> Callable:

        return make_rotating_llm_chat_fn(
            self._llm_client,
            sampling_params,
            empty_content="Error generating response",
        )

class TrajectoryEvaluator:

    
    def __init__(self, client: LlmClient):
        self.client = client
        self.prompts = EvaluationPrompts()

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
            logger.error(f"Failed to log LLM interaction in TrajectoryEvaluator: {e}")

    def evaluate_trajectory_success(self, task: TaskObjective, trajectory: Trajectory) -> bool:

        try:
            trajectory_summary = self._create_trajectory_summary(trajectory)

            final_observation: str | None = None
            for step in reversed(trajectory.steps):
                role = step.get('role') if isinstance(step, dict) else getattr(step, 'role', '')
                content = step.get('content') if isinstance(step, dict) else getattr(step, 'content', '')
                if final_observation is None and role != 'assistant':
                    final_observation = content
                    break

            assert task.objective is not None, "synthetic task must have objective"

            prompt_messages = self.prompts.success_evaluation_prompt(
                query=task.objective,
                trajectory_summary=trajectory_summary,
                final_observation=final_observation or "[no observation]"
            )

            response = None
            for i in range(3):
                try:
                    logger.info(f" [Trajectory-Eval] Calling LLM to evaluate task {task.task.task_id}...")
                    response = self.client.chat(prompt_messages, model="qwen3.7-max")
                    if response:
                        logger.info(f" [Trajectory-Eval] Raw LLM Response for task {task.task.task_id}:\n{response}")

                        self._log_llm_interaction(prompt_messages, response, getattr(task.task, 'task_id', 'unknown'), "trajectory_eval")
                        break
                except Exception as e:
                    if i == 2:
                        error_msg = f"ERROR: {str(e)}"
                        self._log_llm_interaction(prompt_messages, error_msg, getattr(task.task, 'task_id', 'unknown'), "trajectory_eval", success=False)
                    logger.warning(f"Trajectory Eval LLM call failed (attempt {i+1}): {e}")
                    time.sleep(1)

            success = self._parse_evaluation_response(response if response else "")

            logger.debug(f"Trajectory evaluation result: {success}")
            return success

        except Exception as e:
            logger.error(f"Failed to evaluate trajectory: {e}")
            return False
    
    def _create_trajectory_summary(self, traj: Trajectory) -> str:

        summary_blocks = []
        for i, step in enumerate(traj.steps):
            role = step.get('role') if isinstance(step, dict) else getattr(step, 'role', '')
            content = step.get('content') if isinstance(step, dict) else getattr(step, 'content', '')
            block = f"(Step {i + 1}) {role}:\n"
            block += f"{content[:200]}...\n"  
            summary_blocks.append(block)
        return "\n".join(summary_blocks)
    
    def _parse_evaluation_response(self, response: str) -> bool:



        if not response:
            return False
        
        match = re.search(r"Success:\s*(true|false)", response, re.IGNORECASE)
        if match:
            return match.group(1).lower() == "true"
            
        if "success: true" in response.lower() or "successful: true" in response.lower():
            return True
            
        return False
    
class EvaluationPrompts:
    """Prompt templates for trajectory evaluation"""
    
    def success_evaluation_prompt(self, query: str, trajectory_summary: str,
                                final_observation: str) -> list:
        messages = [
            {
            "role": "user",
            "content": f"""You are a strict task evaluation expert. Your goal is to determine whether the following multi-step agent trajectory successfully completed the assigned task.

    # Task Details
    - Query: {query}

    # Execution Summary
    - Trajectory Summary:
    {trajectory_summary}

    - Final Observation: {final_observation}

    # Evaluation Instructions

    Carefully analyze the trajectory to determine if the task was truly completed. Specifically, consider the following aspects:

    1. **API Matching**: Did the agent correctly call the required APIs according to the task requirements?
    2. **Parameter Usage**: Were the parameters used in API calls correct and sufficient?
    3. **Logical Flow**: Was the sequence of steps logical without unreasonable skips?
    4. **Final Result**: Did the final state achieve the expected outcome, reasonably solve the task, obtain all necessary information, and complete the task objectives?
    5. **Failed or Skipped Steps**: Were there any critical errors, skipped steps, or invalid code that prevented the task from being actually executed?

    # Format Your Response Strictly As:

    Success: [true/false]
    Reason: [Concise and specific explanation, referring to the above criteria.]

    Note: Do NOT mark the task as successful if the correct API was never called, the parameters were incorrect, or the result was not achieved, even if the intent seemed right.
    """
            }
        ]
        
        return messages

def make_solver_tip_prompt(query: str, gt: str):

    return f"""You are an AI assistant helping to complete tasks in an interactive environment.
Feel free to use the tips to help you complete the task. The tips include a potential step-by-step solution to the task, but I do not ensure it is correct.

Your Query:
{query}

Tips:
{gt}
"""


def _inject_bfcl_hints(query: str, gt_str: str) -> str:





    if not gt_str or not gt_str.strip():
        return query
    return (
        f"{query}\n\n"
        f"[Hint: The following is a reference solution for this task. "
        f"Use it as a guide, but verify each step is correct.]\n"
        f"{gt_str}"
    )