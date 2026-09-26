"""
anytool_agent/module/adv_processor/hindsight.py
Hindsight experience manager for credit assignment.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""




import json
import os
import random
import re
import threading
import copy
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Sequence, Optional, Tuple, Callable

from loguru import logger
import gc

from anytool_agent.schema.trajectory import Trajectory, Reward
from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.module.task_manager.base import LlmClient
from anytool_agent.module.task_manager.env_profiles import EnvProfile
from anytool_agent.module.task_manager.filters.filters import NaiveTaskPostFilter
from anytool_agent.utils.step_parser import parse_response_ids_to_steps

# =============================================================================
# PART 1: Prompts & Parsing Logic (User Provided)
# =============================================================================

AGENT_SUMMARIZE_SYSTEM_PROMPT = """# ROLE
You are a **Real-World Task Discovery Expert**.  
Your job is to analyze an agent's API interaction history and transform it into **realistic, user-centered tasks** that could be solved using the same interaction **patterns**.

---

# OBJECTIVES
1. **Understand Capabilities** - Analyze the recorded API calls to identify the actual functional capabilities demonstrated.

2. **Think Like a Real Experienced User** - Imagine practical, everyday problems where a real person would naturally use this exact API call sequence (minus the documentation exploration).
   - Create problems that use **multiple different API calls**, not just a single call.
   - Use **clear, specific, verifiable** user requests.

3. **Abstract into Three Elements** For each realistic task, provide:
   - **query**: A natural-language request that a real user might make.
   - **confidence**: A number between `0.0` and `1.0` representing how confident you are that this is a real, common need.
   - **action_sequence**: The sequence of technical steps that directly accomplishes the task.

---

# RULES FOR SCENARIO CREATION
## 1. Focus on User Intent
- Always start from a **human goal**.
- Avoid restating the API function in technical terms—capture the **why** behind the action.

## 2. Remove Non-Essential Steps
- Do **not** include:
  - Capability exploration or debugging steps.

## 3. Specificity & Verifiability
- The query must be **precise enough** that someone can clearly judge success/failure.
- Include **concrete details**:  
  - Numbers, dates, names, locations, thresholds, item lists, etc.
- Avoid vague words like "check", "review", or "ensure" unless paired with measurable criteria.

## 4. Practicality
- Use **relatable, everyday** scenarios.
- Avoid tasks that are purely exploratory or only serve to test an API.

---

# OUTPUT FORMAT
For each identified task, output exactly one block in this format:

<task>
{
  "query": "[A natural, specific, verifiable user request]",
  "confidence": [0.0 - 1.0],
  "action_sequence": "[Technical sequence that directly solves the task]"
}
</task>

---

# GOOD EXAMPLES
<task>
{
  "query": "Joseph paid for my grocery recently as my payment cards were not working at the time. Send them the owed money with a description note 'Grocery Bill' as per my phone text conversation, and then send them a phone text message, 'Done.'",
  "confidence": 1.0,
  "action_sequence": "supervisor_profile = apis.supervisor.show_profile()\\nsupervisor_passwords = {ap['account_name']: ap['password'] for ap in apis.supervisor.show_account_passwords()}\\nphone_token = apis.phone.login(username=supervisor_profile['phone_number'], password=supervisor_passwords['phone'])['access_token']\\nfriend_contact = next(item for p in range(10) for item in apis.phone.search_contacts(page_index=p, access_token=phone_token, query='Joseph') if item['first_name'] == 'Joseph')\\nyesterday_msgs = [item for p in range(10) for item in apis.phone.search_text_messages(page_index=p, access_token=phone_token, phone_number=friend_contact['phone_number']) if pendulum.parse(item['sent_at']) > DateTime.now().subtract(days=1).start_of('day')]\\npattern = re.compile(r'\\\\$(\\\\d*)')\\nfor msg in yesterday_msgs:\\n    matches = pattern.search(msg['message'])\\n    if matches: grocery_cost = int(matches[1])\\nvenmo_token = apis.venmo.login(username=supervisor_profile['email'], password=supervisor_passwords['venmo'])['access_token']\\napis.venmo.create_transaction(access_token=venmo_token, receiver_email=friend_contact['email'], amount=grocery_cost, description='Grocery Bill')\\napis.phone.send_text_message(access_token=phone_token, phone_number=friend_contact['phone_number'], message='Done.')\\napis.supervisor.complete_task(status='success')"
}
</task>

<task>
{
  "query": "Send the following phone message to my roommates and friends, who do not have a venmo account, 'Make an account on venmo please.'",
  "confidence": 1.0,
  "action_sequence": "supervisor_profile = apis.supervisor.show_profile()\\nsupervisor_passwords = {ap['account_name']: ap['password'] for ap in apis.supervisor.show_account_passwords()}\\nphone_token = apis.phone.login(username=supervisor_profile['phone_number'], password=supervisor_passwords['phone'])['access_token']\\ncontacts = []\\nfor rel in ['roommates', 'friends']:\\n    for p in range(10): contacts += apis.phone.search_contacts(page_index=p, access_token=phone_token, query=rel, relationship=rel)\\nvenmo_token = apis.venmo.login(username=supervisor_profile['email'], password=supervisor_passwords['venmo'])['access_token']\\nfor c in contacts:\\n    prof = apis.venmo.show_profile(email=c['email'], access_token=venmo_token)\\n    if 'message' in prof and 'Account for this email does not exist.' in prof['message']:\\n        apis.phone.send_text_message(phone_number=c['phone_number'], message='Make an account on venmo please.', access_token=phone_token)\\napis.supervisor.complete_task(status='success')"
}
</task>

---

# CHECKLIST BEFORE FINALIZING
 **Clear goal** – What exactly is the user trying to achieve?  
 **Concrete details** – Who, what, when, where, how much/many?  
 **Verifiable** – Can success/failure be objectively determined?  
 **Human-first phrasing** – Sounds like something a real person would say.
"""

def _get_action_observation_pair(traj: Trajectory) -> list[tuple[str, str]]:
    res = []
    for idx, step in enumerate(traj.steps):
        role = step.get("role") if isinstance(step, dict) else getattr(step, "role", None)
        content = step.get("content") if isinstance(step, dict) else getattr(step, "content", "")
        
        if role == "assistant" and idx + 1 < len(traj.steps):
            next_step = traj.steps[idx + 1]
            next_role = next_step.get("role") if isinstance(next_step, dict) else getattr(next_step, "role", None)
            next_content = next_step.get("content") if isinstance(next_step, dict) else getattr(next_step, "content", "")

            # As there is no standard for environments, we do not know whether it will respond as user or tool.
            if next_role == "tool":
                # get observation from tool message
                observation = next_content
            elif next_role == "user":
                # get observation from user message
                observation = next_content
            else:
                continue
            res.append((content, observation))

    return res

def get_task_summarize_prompt(
    trajectories: Sequence[Trajectory],
    old_objectives: Sequence[TaskObjective],
    profile: EnvProfile | None,
) -> tuple[str, str]:
    x = ""
    idx = 0
    for traj in trajectories:
        pairs = _get_action_observation_pair(traj)
        x += f"## Record {idx}\n"
        x += f"### History\n"
        for step_idx, history in enumerate(pairs):
            x += f""">>> STEP {step_idx} <<<
<|ACTION|>
{history[0]}
<|END|>

<|OBSERVATION|>
{history[1]}
<|END|>
"""
        if traj.reward is not None:
            outcome = traj.reward.outcome if traj.reward else 0.0
            desc = traj.reward.description if traj.reward else ""
            x += f"### Reward: {outcome}\n{desc}\n"
        idx += 1

    objectives: list[str] = [obj.objective for obj in old_objectives if obj.objective is not None]

    user_prompt = f"""Please analyze the following agent interaction sequence and abstract specific tasks from it:

{x}

# Old Objectives
You have already explored the following objectives:

{objectives}

Please avoid repeating these objectives.

# Task Requirements

{profile.get_task_preference_instruction() if profile else "Please follow the instructions to generate tasks."}

# Now Start

Please identify the specific tasks the agent is attempting to complete in these interactions, and abstract them into clear task descriptions and queries following the specified format.
"""
    return AGENT_SUMMARIZE_SYSTEM_PROMPT, user_prompt

def parse_tasks_from_response(base_task: Task, response: str) -> list[TaskObjective]:
    """
    Args:
        base_task: Template task object to clone from
        response: LLM output string
    """
    tasks: list[TaskObjective] = []
    try:
        task_matches = re.findall(r"<task>(.*?)</task>", response, re.DOTALL)

        for task_content in task_matches:
            try:
                t = json.loads(task_content)
            except json.JSONDecodeError:
                continue

            if (
                "query" not in t
                or "confidence" not in t
                or "action_sequence" not in t
            ):
                continue

            new_task = copy.deepcopy(base_task)
            new_task.query = t["query"]
            new_task.open_query = True

            x = TaskObjective(
                task=new_task,
                confidence=t["confidence"],
                reward=None,
            )
            x.ground_truth = t["action_sequence"]
            tasks.append(x)

    except Exception as e:
        logger.error(f"Error parsing tasks: {e}")

    return tasks

# =============================================================================
# PART 2: Evaluator Components (Copied/Adapted for reuse)
# =============================================================================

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
    Carefully analyze the trajectory to determine if the task was truly completed. Specifically, consider:
    1. **Logical Flow**: Was the sequence of steps logical without unreasonable skips?
    2. **Final Result**: Did the final state achieve the expected outcome of the NEW Query?
    3. **Consistency**: Does the trajectory actually perform what the query asks for?

    # Format Your Response Strictly As:

    Success: [true/false]
    Reason: [Concise and specific explanation]
    """
            }
        ]
        return messages

class TrajectoryEvaluator:
    """Evaluate trajectory success using LLM"""
    
    def __init__(self, client: LlmClient):
        self.client = client
        self.prompts = EvaluationPrompts()

    def evaluate_trajectory_success(self, task: TaskObjective, trajectory: Trajectory) -> bool:
        """Evaluate if trajectory completed the task successfully"""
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
            prompt = self.prompts.success_evaluation_prompt(
                query=task.objective,
                trajectory_summary=trajectory_summary,
                final_observation=final_observation or "[no observation]"
            )
            
            # Get LLM evaluation
            response_dict = self.client.chat(prompt, sampling_params={"temperature": 0.0})
            response = response_dict.get("content", "") if isinstance(response_dict, dict) else str(response_dict)
            
            return self._parse_evaluation_response(response)
            
        except Exception as e:
            logger.error(f"Failed to evaluate trajectory: {e}")
            return False
    
    def _create_trajectory_summary(self, traj: Trajectory) -> str:
        summary_blocks = []
        for i, step in enumerate(traj.steps):
            role = step.get('role') if isinstance(step, dict) else getattr(step, 'role', 'unknown')
            content = step.get('content') if isinstance(step, dict) else getattr(step, 'content', '')
            
            block = f"(Step {i + 1}) {role}:\n"
            block += f"{content[:200]}...\n"
            summary_blocks.append(block)
        return "\n".join(summary_blocks)
    
    def _parse_evaluation_response(self, response: str) -> bool:
        if not response: return False
        response_lower = response.lower()
        if 'success: true' in response_lower: return True
        return False

# =============================================================================
# PART 3: Hindsight Manager (The Logic Reuser)
# =============================================================================

class HindsightManager:
    def __init__(self,
                 llm_client: LlmClient,
                 tokenizer,
                 save_path: str = "tasks_explored/hindsight_supplement.jsonl",
                 num_threads: int = 4,
                 llm_filter=None):





        self._llm_client = llm_client
        self._tokenizer = tokenizer
        self.save_path = save_path
        self._num_threads = num_threads
        self._llm_filter = llm_filter

        os.makedirs(os.path.dirname(self.save_path) or ".", exist_ok=True)
        self._lock = threading.Lock()

        self._validator = TrajectoryEvaluator(llm_client)

    def process_failed_batch(self,
                             prompts: List[List[int]],
                             responses: List[List[int]],
                             scores: List[float],
                             task_ids: List[str],
                             uids: List[str] = None,
                             threshold: float = 0.0,
                             success_rate_threshold: float = 0.5):









        n = len(scores)
        uid_list = uids if uids is not None else task_ids

        groups: Dict[str, List[int]] = defaultdict(list)
        for i in range(n):
            groups[uid_list[i]].append(i)

        total_groups = len(groups)
        triggered_groups = 0
        skipped_groups = 0
        selected: List[Tuple[Trajectory, str]] = []

        for uid, indices in groups.items():
            group_scores = [scores[i] for i in indices]
            success_count = sum(1 for s in group_scores if s > threshold)
            success_rate = success_count / len(indices)

            if success_rate >= success_rate_threshold:
                skipped_groups += 1
                continue

            triggered_groups += 1

            failed_indices = [i for i in indices if scores[i] <= threshold]
            if not failed_indices:
                continue

            best_idx = random.choice(failed_indices)

            traj = self._reconstruct_trajectory(prompts[best_idx], responses[best_idx], task_ids[best_idx])
            if traj and len(traj.steps) > 0:
                selected.append((traj, task_ids[best_idx]))

        logger.info(
            f"[Hindsight] Batch scan: groups={total_groups}, "
            f"triggered={triggered_groups} (success_rate<{success_rate_threshold}), "
            f"skipped={skipped_groups}, selected={len(selected)} trajectories for processing"
        )

        if not selected:
            return

        with ThreadPoolExecutor(max_workers=self._num_threads) as executor:
            for traj, original_tid in selected:
                executor.submit(self._execute_hindsight_strategy, traj, original_tid)

    def _execute_hindsight_strategy(self, traj: Trajectory, original_task_id: str):




        try:
            # --- 1. Generate Candidates ---
            sys_prompt, user_prompt = get_task_summarize_prompt(
                trajectories=[traj],
                old_objectives=[],
                profile=None,
            )
            messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
            resp_dict = self._get_llm_chat_fn()(messages, custom_sampling_params={"temperature": 0.7})
            response_content = resp_dict["content"]

            base_task = Task(task_id=original_task_id, env_type="appworld", query="", open_query=True)
            candidate_tasks = parse_tasks_from_response(base_task, response_content)
            raw_count = len(candidate_tasks)

            if not candidate_tasks:
                logger.debug(f"[Hindsight] {original_task_id}: LLM generated 0 candidate tasks, skipping.")
                return

            candidate_tasks = NaiveTaskPostFilter().filter(candidate_tasks)
            naive_count = len(candidate_tasks)
            logger.info(
                f"[Hindsight] {original_task_id}: raw={raw_count} → after NaiveFilter={naive_count}"
            )

            if not candidate_tasks:
                return

            if self._llm_filter is not None:
                candidate_tasks = self._llm_filter.filter(candidate_tasks)
                llm_count = len(candidate_tasks)
                logger.info(
                    f"[Hindsight] {original_task_id}: after LlmFilter(env)={llm_count}"
                )
                if not candidate_tasks:
                    return
            else:
                candidate_tasks_validated = []
                for task_obj in candidate_tasks:
                    unique_suffix = os.urandom(4).hex()
                    hindsight_task_id = f"hindsight_{original_task_id}_{unique_suffix}"

                    env_sandbox_id = None
                    if hasattr(traj, 'metadata') and traj.metadata and 'env_sandbox_id' in traj.metadata:
                        env_sandbox_id = traj.metadata['env_sandbox_id']

                    if not env_sandbox_id:
                        env_sandbox_id = hindsight_task_id

                    task_obj.task.task_id = env_sandbox_id
                    task_obj.task.metadata = task_obj.task.metadata or {}
                    task_obj.task.metadata["env_sandbox_id"] = env_sandbox_id

                    if self._validate(task_obj, traj):
                        task_obj = self._rewrite_new_gt(task_obj, traj)
                        candidate_tasks_validated.append(task_obj)
                        logger.debug(f"[Hindsight] Validated: {task_obj.objective[:60]}")
                    else:
                        logger.debug(f"[Hindsight] Rejected by validator: {task_obj.objective[:60]}")

                    del task_obj

                candidate_tasks = candidate_tasks_validated

            # --- 4. Save ---
            if candidate_tasks:
                self._save_tasks(candidate_tasks)
                logger.info(
                    f"[Hindsight] {original_task_id}: saved {len(candidate_tasks)} new tasks → {self.save_path}"
                )
            else:
                logger.debug(f"[Hindsight] {original_task_id}: no tasks passed all filters.")

        except Exception as e:
            logger.exception(f"[Hindsight] Strategy execution failed for {original_task_id}: {e}")
        finally:
            import gc
            gc.collect()

    # =========================================================
    # =========================================================

    def _validate(self, task: TaskObjective, trajectory: Trajectory) -> bool:
        """
        Validates the success of a task's execution by evaluating the provided trajectory.
        (Logic copied from LLM_filter)
        """
        try:
            return self._validator.evaluate_trajectory_success(task, trajectory)
        except Exception as e:
            logger.exception(f"Error in _validate for task {task}: {e}")
            return False

    def _rewrite_new_gt(self, task: TaskObjective, trajectory: Trajectory) -> TaskObjective:
        """
        Rewrite ground-truth
        (Logic copied from LLM_filter)
        """

        sys_prompt, user_prompt = get_task_summarize_prompt([trajectory], [task], None)
        messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]

        llm_output = self._get_llm_chat_fn()(messages)["content"]

        tasks_list = parse_tasks_from_response(task.task, llm_output)

        if tasks_list:
            task.ground_truth = tasks_list[0].ground_truth
            del tasks_list[0]

        del sys_prompt, user_prompt, messages, llm_output, tasks_list

        return task   

    def _get_llm_chat_fn(self, sampling_params: Optional[dict] = None) -> Callable:
        """
        Helper to wrap LLM client with retry logic (Copied logic style)
        """
        def llm_chat(messages: list[dict], custom_sampling_params: Optional[dict] = None) -> dict:
            params = {}
            if sampling_params: params.update(sampling_params)
            if custom_sampling_params: params.update(custom_sampling_params)

            for i in range(3):
                try:
                    res = self._llm_client.chat(messages=messages, sampling_params=params)
                    if isinstance(res, dict): return res
                    return {"role": "assistant", "content": res}
                except Exception as e:
                    logger.warning(f"LLM chat attempt {i + 1} error: {e}")
                    time.sleep(2 * (2**i))
            raise RuntimeError("LLM client failed after 3 attempts")

        return llm_chat

    def _reconstruct_trajectory(self, prompt_tokens: List[int], response_tokens: List[int], data_id: str) -> Optional[Trajectory]:

        try:
            parse_result = parse_response_ids_to_steps(response_tokens, self._tokenizer)
            steps = []
            for step_data in parse_result.steps:
                act = step_data.get('action_text', '').strip()
                obs = step_data.get('observation_text', '').strip()
                
                if act: steps.append({"role": "assistant", "content": act})
                if obs: steps.append({"role": "user", "content": obs})
            
            if not steps: return None
            
            return Trajectory(
                data_id=data_id,
                query=self._tokenizer.decode(prompt_tokens, skip_special_tokens=True),
                steps=steps,
                reward=Reward(outcome=0.0)
            )
        except Exception as e:
            logger.warning(f"[Hindsight] Reconstruct failed: {e}")
            return None

    def _save_tasks(self, tasks: List[TaskObjective]):

        with self._lock:
            with open(self.save_path, "a", encoding="utf-8") as f:
                for t in tasks:
                    record = {
                        "task_id": t.task.task_id,
                        "query": t.objective,
                        "ground_truth": t.ground_truth,
                        "confidence": t.confidence,
                        "source": "hindsight_verified",
                        "env_sandbox_id": t.task.metadata.get("env_sandbox_id") if t.task.metadata else t.task.task_id
                    }
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")