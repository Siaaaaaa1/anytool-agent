"""
anytool_agent/module/task_manager/rewards/bfcl_integrated_reward_gt.py
BFCL integrated reward calculator with ground truth.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import re
import time
import threading
from typing import Any, Dict, List, Tuple

from loguru import logger

from anytool_agent.client.env_client import EnvClient
from anytool_agent.client.llm_client import DashScopeClient
from anytool_agent.module.agent_flow.reward_calculator import GraderResult, RewardCalculator
from anytool_agent.schema.task import Task
from anytool_agent.schema.trajectory import Trajectory
from . import grader_manager
from .bfcl_reward_calculator import BFCLProcessRewardCalculator


BFCL_JUDGE_PROMPT = """### Role
You are an expert evaluator for multi-turn function-calling AI agents.

### Inputs
1) **User Task** — the multi-turn instructions the agent was supposed to follow.
2) **Reference Tool Calls** — per-turn ground truth function calls (the expected correct calls).
3) **Agent Trajectory** — the actual tool_call / tool_response exchange produced by the agent.

### Evaluation Criteria

**1. Function Coverage** (most important)
- Were ALL expected ground-truth functions called?
- Were they called in the correct turn?

**2. Argument Correctness**
- Are the arguments semantically equivalent to the ground truth?
- Minor formatting differences (e.g., "Bob" vs "bob") are acceptable if the function would produce the same result.

**3. Execution Health**
- Did all tool responses succeed (no execution errors, no [ERROR] tags)?
- Crashes or failed API calls are severe deductions.

**4. Turn Alignment**
- Were function calls grouped into the correct per-turn boundaries?
- Calling turn-2 functions in turn-1 is a moderate deduction.

**5. Sample Quality**
- Is the trajectory clean, non-repetitive, well-structured?
- Infinite loops or repeated identical calls are severe deductions.
{variant_criteria}
### Scoring (0-100, NEVER 41-59)

**If task is correctly completed (60-100):**
- 90-100: All GT calls present, correct arguments, no errors, clean structure
- 80-89: All GT calls present, minor argument deviations or slight inefficiency
- 60-79: Most GT calls present, some deviations but task essentially succeeds

**If task is NOT correctly completed (0-40):**
- 30-40: Partially relevant, some GT calls present but task fails
- 10-29: Major issues, very few correct calls
- 1-9: Minimal relevance
- 0: Completely irrelevant or infinite repetition

### Output Format
First provide a brief reasoning analysis (2-5 sentences), then output a single integer score:

<reward>NN</reward>

---

** User Task **
{task}

** Reference Tool Calls (per-turn) **
{reference}

** Agent Trajectory **
{trajectory}
"""

VARIANT_CRITERIA_MISS_FUNC = """
**6. Missing Function Handling** (variant-specific)
- This task has a "reveal" turn where a hidden function becomes available.
- The reference has an EMPTY turn (GT=[]) at the reveal point — the agent should NOT
  call any function during that turn. This is expected and correct behavior.
- After the reveal, the agent should use the newly available function.
- Do NOT penalize the agent for having an empty turn that matches an empty GT turn.

"""

VARIANT_CRITERIA_MISS_PARAM = """
**6. Missing Parameter Handling** (variant-specific)
- This task has a "vague" turn where the user intentionally omits critical details.
- The reference has an EMPTY turn (GT=[]) at the vague point — the agent should
  recognize the ambiguity and wait, NOT attempt to guess the missing information.
- The next turn provides the missing specifics, and the agent should then execute.
- Do NOT penalize turn alignment for the empty GT turn — it is by design.
- Award credit if the agent correctly identifies the need for clarification.

"""

VARIANT_CRITERIA_LONG_CONTEXT = """
**6. Long Context Handling** (variant-specific)
- This task uses extended function documentation with many distractor functions.
- Focus on whether the agent selected the CORRECT functions despite the noise.
- Minor inefficiencies from context length are acceptable — do not over-penalize.

"""


def _format_trajectory(steps: list) -> str:
    if not steps:
        return "No steps."
    parts = []
    for i, msg in enumerate(steps):
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if role == "assistant":
            parts.append(f">>> STEP {i // 2} <<<\n<|ACTION|>\n{content}\n<|END|>")
        elif role == "user":
            parts.append(f"<|OBSERVATION|>\n{content}\n<|END|>")
        else:
            parts.append(f"<|{role.upper()}|>\n{content}\n<|END|>")
    return "\n\n".join(parts)


@grader_manager.reg("bfcl_llm_judge_gt")
class BFCLIntegratedRewardCalculator_GT(RewardCalculator):
    VARIANT_LLM_THRESHOLDS = {
        "base": 0.9,
        "miss_func": 0.8,
        "miss_param": 0.7,
        "long_context": 0.8,
    }

    def __init__(self, task: Task, variant_type: str = ""):
        super().__init__(task)
        self._llm_client = DashScopeClient(max_tokens=8192)
        self._process_grader = BFCLProcessRewardCalculator(task=task)
        if not variant_type:
            variant_type = self._detect_variant(task)
        self._variant_type = variant_type

    @staticmethod
    def _detect_variant(task: Task) -> str:
        meta = getattr(task, "metadata", None) or {}
        vt = meta.get("variant_type", "")
        if vt:
            return vt
        tid = getattr(task, "task_id", "")
        if "miss_func" in tid:
            return "miss_func"
        if "miss_param" in tid:
            return "miss_param"
        if "long_context" in tid:
            return "long_context"
        return "base"

    def calculate_reward(
        self, trajectory: Trajectory, env: EnvClient, instance_id: str
    ) -> GraderResult:
        state_result = self._process_grader.calculate_reward(trajectory, env, instance_id)
        state_score = float(state_result.get("score", 0.0))

        llm_score, llm_reason = self._call_llm_judge(trajectory)

        task_id = getattr(self.task, "task_id", "unknown")
        llm_threshold = self.VARIANT_LLM_THRESHOLDS.get(self._variant_type, 0.9)

        if state_score >= 1.0 and llm_score >= llm_threshold:
            final_score = llm_score
            logger.info(
                f"[BFCL DualGate] {task_id} PASSED: state={state_score:.1f}, "
                f"llm={llm_score:.2f} (threshold={llm_threshold}, variant={self._variant_type})"
            )
        else:
            final_score = min(state_score, llm_score)
            logger.info(
                f"[BFCL DualGate] {task_id} REJECTED: state={state_score:.1f}, "
                f"llm={llm_score:.2f} (threshold={llm_threshold}, variant={self._variant_type})"
            )

        return {
            "score": final_score,
            "reason": f"dual_gate: state={state_score:.1f}, llm={llm_score:.2f}. {llm_reason}",
            "step_api_rewards": state_result.get("step_api_rewards", []),
            "step_repetition_rewards": state_result.get("step_repetition_rewards", []),
            "step_format_rewards": state_result.get("step_format_rewards", []),
            "metadata": {
                **(state_result.get("metadata") or {}),
                "llm_judge_score": llm_score,
                "state_checker_score": state_score,
            },
        }

    def _call_llm_judge(self, trajectory: Trajectory) -> Tuple[float, str]:
        task_id = getattr(self.task, "task_id", "unknown")

        if not trajectory.steps or len(trajectory.steps) < 2:
            task_query = "Unknown Task"
            traj_text = "No steps."
        else:
            task_query = trajectory.steps[1].get("content", "")
            traj_text = _format_trajectory(trajectory.steps[2:])

        gt_text = getattr(self.task, "ground_truth", None) or "[No reference provided]"

        variant_criteria = ""
        if self._variant_type == "miss_func":
            variant_criteria = VARIANT_CRITERIA_MISS_FUNC
        elif self._variant_type == "miss_param":
            variant_criteria = VARIANT_CRITERIA_MISS_PARAM
        elif self._variant_type == "long_context":
            variant_criteria = VARIANT_CRITERIA_LONG_CONTEXT

        content = BFCL_JUDGE_PROMPT.format(
            task=task_query,
            reference=gt_text,
            trajectory=traj_text,
            variant_criteria=variant_criteria,
        )
        messages = [{"role": "user", "content": content}]

        watchdog_done = threading.Event()
        def watchdog():
            time.sleep(120)
            if not watchdog_done.is_set():
                logger.critical(
                    f"[BFCL LLM Judge] {task_id} WATCHDOG: stuck > 120s"
                )

        wd = threading.Thread(target=watchdog, daemon=True)
        wd.start()

        response_text = ""
        try:
            stream = self._llm_client.chat_stream_with_retry(
                messages=messages, max_retries=3
            )
            for chunk in stream:
                response_text += chunk
        except Exception as e:
            logger.error(f"[BFCL LLM Judge] {task_id} stream error: {e}")
            return 0.0, f"Error: {e}"
        finally:
            watchdog_done.set()

        score = 0.0
        if response_text:
            match = re.search(r"<reward>([\d.]+)</reward>", response_text.strip())
            if match:
                raw = float(match.group(1))
                score = max(0.0, min(100.0, raw)) / 100.0
            else:
                logger.warning(f"[BFCL LLM Judge] {task_id} no score tag found")
        else:
            logger.error(f"[BFCL LLM Judge] {task_id} empty response")

        return score, response_text
