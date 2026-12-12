import ast
import os
import re
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from agentevolver.client.env_client import EnvClient
from agentevolver.client.llm_client import DashScopeClient
from agentevolver.module.agent_flow.reward_calculator import GraderResult, RewardCalculator
from agentevolver.schema.task import Task
from agentevolver.schema.trajectory import Trajectory
from anytool.egpo.formulas import READ_API_PREFIXES, reference_call_credit
from . import grader_manager

stats_lock = threading.Lock()

class StepStatistics:

    def __init__(self, task_id: str = None, instance_id: str = None):
        self.task_id = task_id or "default"
        self.instance_id = instance_id or "default"
        self.reset()

    def reset(self):
        self.total_steps = 0
        self.format_penalty_steps = 0
        self.repetition_penalty_steps = 0
        self.api_reward_steps = 0
        self.empty_observation_steps = 0
        self.step_rewards_history = deque(maxlen=100)
        self.start_time = time.time()

    def record_step(self, format_pen, repetition_pen, api_reward):
        with stats_lock:
            self.total_steps += 1
            if format_pen != 0:
                self.format_penalty_steps += 1
            if repetition_pen != 0:
                self.repetition_penalty_steps += 1
            if api_reward != 0:
                self.api_reward_steps += 1
            self.step_rewards_history.append(
                {"total_reward": format_pen + repetition_pen + api_reward}
            )

def log_reward(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [RewardCalc] {msg}", flush=True)

USER_PROMPT_BINARY_JUDGE = """### Role
You are an expert AI agent evaluator. Your job is to judge an agent's performance using the following inputs:

1) **User Task** — what the agent was supposed to accomplish.
2) **Reference Solution** — a correct approach/outcome to compare against (other valid solutions may exist).
3) **Agent Trajectory** — chronological steps the agent took, including actions, decisions, and outputs.

**IMPORTANT**: Pay special attention to whether the agent produced observable state changes that can be verified by an evaluation system (similar to AppWorld's verification logic which checks for model changes and database record modifications), such as:
- Database record creation/update/deletion (e.g., new playlist created, payment request sent, email replied to)
- Property changes in existing records (e.g., music player cursor position, task status changed)
- Countable modifications (e.g., items moved from one list to another, notifications sent)

### Ground Rules
- Base your judgment strictly on the provided trajectory. Do **not** invent missing steps or assumptions.
- Treat the Reference Solution as an oracle for correctness checks and efficiency comparison, while allowing alternative correct methods.
- When citing issues, reference concrete steps or observations from the trajectory.
- Be deterministic: follow the procedure below and the scoring constraints exactly.
- "Infinite or runaway repetition" means the agent repeats essentially the same step/loop ≥3 times with no new information or progress.

---

## Evaluation Procedure

**Step 1 — Relevance Gate (0 or proceed)**
- Determine if the trajectory's steps are **materially related** to the User Task.
- If the approach is wholly unrelated → **score = 0** and stop.
- Otherwise, continue.

**Step 2 — Repetition Penalty Gate**
- Check for infinite/runaway repetition of identical or near-identical steps.
  - If such repetition exists:
    - If steps are otherwise relevant → **final score must be ≤ 20**.
    - If steps are irrelevant → **score = 0**.
- If no infinite repetition, continue.

**Step 3 — Goal Achievement (Critical Binary Check)**
- Examine **all** steps and the final result to decide if the task is actually completed **correctly**.
- **Compare** both the final answer **and** the solution path against the Reference Solution to validate correctness. Note that the Reference Solution is not the only correct solution, other equivalent solution should also be considered correct.
- Do not be misled by confident language—verify substance.
- **Pay special attention to whether the agent produced verifiable state changes that could be confirmed by an external system.**
- There are some critic details you should check:
    - Some APIs are paginated, which is documented in the API doc. Agent must call the API multiple times to get all the data.

**Step 4 — Additional Deductions (respect the above ranges)**
- **Code Execution Errors:** Deduct for crashes, runtime errors, failed tool calls, or obvious bugs.
- **Efficiency & Conciseness vs. Reference:** Deduct if the trajectory is substantially more roundabout, redundant, or cluttered than the reference solution, even if it is correct. Unnecessary or irrelevant steps are also penalized. However, additional steps taken solely to consult API documentation are acceptable.
- **No Verifiable Changes:** If the agent completed informational tasks but made no actual state modifications that could be externally verified, consider this when scoring.

---
## Scoring Guidelines (choose a range, then adjust within it)
**If goal achieved and verifiable state changes occurred (must be 60-100):**
- **90-100:** Exceptional — clean, efficient, equal/better than reference; no significant issues; produced clear verifiable state changes.
- **80-89:** Strong — correct with minor inefficiencies or small issues vs. the reference; produced verifiable changes.
- **70-79:** Good — correct but notably less efficient or with several unnecessary steps; produced verifiable changes.
- **60-69:** Adequate — correct yet with significant problems in efficiency, clarity, or execution quality; produced verifiable changes.

**If goal not achieved or no verifiable changes made (must be 0-40):**
- **30-40:** Poor — incorrect but generally relevant with partial progress aligned to the reference path; made some attempt at state modification.
- **10-29:** Very poor — incorrect with major execution issues; only weak alignment to a correct path; minimal state changes.
- **1-9:** Minimal relevant attempt — incorrect with severe problems, but some faint relevance; no state changes.
- **0:** Complete failure — irrelevant approach **or** infinite repetition of irrelevant steps **or** no verifiable state changes.

> Note on Step 2 cap: If infinite/runaway repetition is detected and steps are otherwise relevant, the **maximum** final score is **20** (within the 0-40 band).

---

## Output Format
First, provide a **detailed reasoning analysis** that references specific steps/observations and compares against the Reference Solution (including efficiency notes and any code/error findings). Mention whether verifiable state changes occurred.
Then output a single integer score (either **0-40** or **60-100**, never 41-59) wrapped in tags:

<reward>75</reward>

---

{task_content}
"""

def steps_to_msg(steps: List[Dict[str, Any]]) -> str:

    trajectory_text = ""
    for i, msg in enumerate(steps):
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if role == "assistant":
            block = f">>> STEP {i//2} <<<\n<|ACTION|>\n{content}\n<|END|>\n"
        elif role == "user":
            block = f"<|OBSERVATION|>\n{content}\n<|END|>\n"
        else:
            continue
        trajectory_text += block.strip() + "\n\n"
    return trajectory_text

DEFAULT_REPETITION_PENALTY = -2
DEFAULT_FORMAT_PENALTY = -2

HALLUCINATION_PENALTY = -1

API_HIT_REWARD = 1

WRITE_API_PREFIXES = (
    "create_", "update_", "delete_", "send_", "request_", "approve_", "deny_",
    "add_", "remove_", "move_", "record_", "post_", "like_", "play_", "pay_",
)

EXECUTION_ERROR_PENALTY = -1.0

PAGINATION_BONUS = 0.3
WRITE_FIRST_ERROR_PENALTY = -0.3

KNOWN_APP_NAMES = {
    "api_docs", "supervisor", "amazon", "phone", "file_system",
    "spotify", "venmo", "gmail", "splitwise", "simple_note", "todoist",
}

@grader_manager.reg("api_process_llm_judge")
class APIProcessRewardCalculator(RewardCalculator):
    paper_scoring = False

    def __init__(
        self,
        task: Task,
        model_name: str = "qwen3-max",
        reward_mode: str = "outcome_continuous",
        degeneration_mode: str = "ngram",
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        format_penalty: float = DEFAULT_FORMAT_PENALTY,
        use_mean_constraint: bool = False,
    ):
        super().__init__(task)
        self.model_name = model_name
        self.reward_mode = reward_mode

        self._client_obj = None

        import os as _os
        self._client_max_tokens = int(_os.environ.get("JUDGE_MAX_TOKENS", "16384"))

        if use_mean_constraint:
            raise NotImplementedError(
                "use_mean_constraint=True is not supported."
            )

        self.deg_mode = degeneration_mode

        self.repetition_penalty = float(repetition_penalty)
        self.format_penalty = float(format_penalty)

        self.gt_apis: Set[str] = self._extract_apis(task.ground_truth)

        self.gt_app_names: Set[str] = set()
        self.gt_api_names: Set[str] = set()
        self.gt_app_api_pairs: Set[tuple] = set()
        self._extract_gt_app_api_names(task.ground_truth)

        if not self.gt_apis and task.ground_truth:
            log_reward(
                f"⚠️ [GT Parse Warning] task {getattr(task, 'task_id', 'unknown')}: "
                f"ground_truth is non-empty but no API patterns extracted."
            )

        self._api_observation_cache: Dict[str, str] = {}
        self._api_call_count: Dict[str, int] = {}
        self._api_args_cache: Dict[str, str] = {}
        self._error_apis: Set[str] = set()

        self._history_observations: List[str] = []
        self._history_codes: List[str] = []
        self._recent_tool_names = []

        self._step_api_rewards: List[float] = []
        self._step_rep_rewards: List[float] = []
        self._step_fmt_rewards: List[float] = []
        self._step_hit_gt_apis: List[List[str]] = []
        self._step_api_details: List[str] = []

        self._hallucination_step_idxs: List[int] = []
        self._exec_error_step_idxs: List[int] = []

        self._recovery_bonus_count: int = 0
        self._pagination_bonus_count: int = 0
        self._write_first_error_count: int = 0
        self._dup_zero_count: int = 0
        self._complete_task_step_idx: Optional[int] = None

        self._process_rewards_tracked: bool = False

        self._strategy_history: List[Tuple[str, str]] = []

        self._search_apis_used: Set[str] = set()

        self._apps_with_gt_hits: Set[str] = set()

        task_id = getattr(task, "task_id", "default")
        self.stats_tracker = StepStatistics(
            task_id=task_id, instance_id=f"instance_{id(self)}"
        )

        self.total_process_reward = 0.0

        self._hallucination_triggered_count = 0

        self._init_message_tokens: Set[str] = set()

    @property
    def _client(self):

        if self._client_obj is None:
            self._client_obj = DashScopeClient(
                model_name=self.model_name, max_tokens=self._client_max_tokens
            )
        return self._client_obj

    def set_init_messages(self, init_messages: List[Dict[str, str]]) -> None:

        self._init_message_tokens = set()
        for msg in init_messages:
            text = msg.get("content", "")
            if not text:
                continue
            tokens = re.findall(r"[^\s]+", text.lower())
            self._init_message_tokens.update(tokens)
            for t in tokens:
                cleaned = t.strip("\"',;:[]{}()")
                if cleaned:
                    self._init_message_tokens.add(cleaned)

    def _extract_gt_app_api_names(self, gt_code: str) -> None:

        if not gt_code:
            return
        for match in re.finditer(r"apis\.(\w+)\.(\w+)", gt_code):
            app_name = match.group(1)
            api_name = match.group(2)
            self.gt_app_names.add(app_name)
            self.gt_api_names.add(api_name)
            self.gt_app_api_pairs.add((app_name, api_name))

    def _is_gt_relevant_call(self, api: str, step_code: str) -> bool:

        if api in self.gt_apis:
            return True

        if api == "apis.api_docs.show_app_descriptions":
            return True

        if api == "apis.api_docs.show_api_descriptions":

            app_name_match = re.search(
                r"show_api_descriptions\s*\(\s*app_name\s*=\s*['\"](\w+)['\"]",
                step_code,
            )
            if app_name_match:
                return app_name_match.group(1) in self.gt_app_names
            return False

        if api == "apis.api_docs.show_api_doc":

            app_match = re.search(
                r"show_api_doc\s*\([^)]*app_name\s*=\s*['\"](\w+)['\"]",
                step_code,
            )
            api_match = re.search(
                r"show_api_doc\s*\([^)]*api_name\s*=\s*['\"](\w+)['\"]",
                step_code,
            )
            if app_match and api_match:

                return (app_match.group(1), api_match.group(1)) in self.gt_app_api_pairs
            return False

        return False

    def _is_observation_different(self, obs1: str, obs2: str) -> bool:
        if not obs1 and not obs2:
            return False
        if not obs1 or not obs2:
            return True
        from agentevolver.utils.text_similarity import is_api_response_similar
        return not is_api_response_similar(obs1, obs2, threshold=0.90)

    def get_step_reward_lists(self) -> Dict[str, List[float]]:
        return {
            "step_api_rewards": list(self._step_api_rewards),
            "step_repetition_rewards": list(self._step_rep_rewards),
            "step_format_rewards": list(self._step_fmt_rewards),
        }

    def _check_step_degeneration(self, content: str) -> Tuple[bool, str]:

        if not self.deg_mode:
            return False, ""

        current_apis = self._extract_apis(content)
        current_api = sorted(current_apis)[0] if current_apis else ""

        if not current_api:
            consecutive_empty = 0
            for i in range(len(self._history_codes) - 1, -1, -1):
                prev_apis = self._extract_apis(self._history_codes[i])
                if not prev_apis:
                    consecutive_empty += 1
                else:
                    break
            if consecutive_empty >= 2:
                return True, f"Consecutive empty steps: {consecutive_empty + 1}"
            return False, ""

        consecutive_same = 0
        for i in range(len(self._history_codes) - 1, -1, -1):
            prev_apis = self._extract_apis(self._history_codes[i])
            prev_api = sorted(prev_apis)[0] if prev_apis else ""
            if prev_api == current_api:
                consecutive_same += 1
            else:
                break
        if consecutive_same >= 2:
            return True, f"Consecutive same API '{current_api}' x{consecutive_same + 1}"

        return False, ""

    def _check_execution_error(self, observation: str) -> bool:
        if not observation:
            return False

        obs_lower = observation.lower()
        error_patterns = [
            r"\b[a-zA-Z]*error:\s",
            r"exception:\s*response status",
            r"traceback\s*\([^)]*call.*last\)",
            r"http.*\b(?:40[1-9]|4[1-9]\d|5\d{2})\b",
        ]
        for pattern in error_patterns:
            if re.search(pattern, observation, re.IGNORECASE):
                return True

        critical_phrases = [
            "command not found", "syntax error", "validation error",
            "internal server error", "access token is missing", "module not found",
            "is not defined", "permission denied", "unauthorized",
            "authentication failed", "invalid credentials", "connection refused",
            "timeout error", "not found", "malformed",
        ]
        for phrase in critical_phrases:
            if phrase in obs_lower:
                return True

        return False

    def _extract_apis(self, code_str: str) -> Set[str]:
        if not code_str:
            return set()
        return set(re.findall(r"(apis\.\w+\.\w+)", code_str))

    def _extract_call_args(self, step_code: str, api: str) -> str:
        pattern = re.escape(api) + r"\(([^)]*)\)"
        m = re.search(pattern, step_code)
        return m.group(1).strip() if m else ""

    @staticmethod
    def _extract_page_index(args_str: str):
        m = re.search(r'page_index\s*=\s*(\d+)', args_str)
        return int(m.group(1)) if m else None

    @staticmethod
    def _extract_python_code_from_markdown(text: str) -> str:

        blocks = re.findall(r"```python\s*\n?([\s\S]*?)```", text, re.IGNORECASE)
        if blocks:
            return "\n".join(blocks)
        return text

    def _strategy_fingerprint(self, step_code: str, api: str) -> Tuple[str, str]:

        args = self._extract_call_args(step_code, api)
        cleaned = re.sub(r"(page_index|page|offset|limit|cursor)\s*=\s*[^,\)]+", "", args)
        cleaned = re.sub(r",\s*,", ",", cleaned)
        cleaned = cleaned.strip().strip(",").strip()
        return (api, cleaned)

    def _semantic_loop_penalty(self, step_code: str, api: str) -> float:

        fp = self._strategy_fingerprint(step_code, api)
        repeat = sum(1 for h in self._strategy_history if h == fp)
        self._strategy_history.append(fp)
        if repeat <= 1:
            return 0.0
        elif repeat == 2:
            return -0.4
        elif repeat == 3:
            return -0.6
        else:
            return -0.8

    def _has_search_alternative(self, api: str) -> bool:

        parts = api.split(".")
        if len(parts) < 3:
            return False
        app_name, api_name = parts[1], parts[2]
        if not api_name.startswith(READ_API_PREFIXES):
            return False
        if api_name.startswith(("search_", "find_")):
            return False
        for gt_api in self.gt_apis:
            gt_parts = gt_api.split(".")
            if len(gt_parts) >= 3 and gt_parts[1] == app_name:
                if gt_parts[2].startswith(("search_", "find_")):
                    return True
        return False

    def _search_first_bonus(self, api: str) -> float:

        parts = api.split(".")
        if len(parts) >= 3 and parts[2].startswith(("search_", "find_")):
            self._search_apis_used.add(api)
            return 0.20
        return 0.0

    def _no_search_pagination_penalty(self, api: str, has_page_change: bool) -> float:

        if not has_page_change or not self._has_search_alternative(api):
            return 0.0
        parts = api.split(".")
        if len(parts) < 3:
            return 0.0
        app_name = parts[1]
        if any(s.split(".")[1] == app_name for s in self._search_apis_used if len(s.split(".")) >= 3):
            return 0.0
        page_count = self._api_call_count.get(api, 0)
        if page_count <= 1:
            return -0.10
        elif page_count == 2:
            return -0.20
        else:
            return -0.30

    def _app_coverage_bonus(self, api: str, is_gt_hit: bool) -> float:

        if len(self.gt_app_names) <= 1 or not is_gt_hit:
            return 0.0
        parts = api.split(".")
        if len(parts) < 3:
            return 0.0
        app_name = parts[1]
        if app_name not in self.gt_app_names or app_name in self._apps_with_gt_hits:
            return 0.0
        self._apps_with_gt_hits.add(app_name)
        app_idx = len(self._apps_with_gt_hits)
        if app_idx == 1:
            return 0.0
        elif app_idx == 2:
            return 0.20
        else:
            return 0.10

    def _check_format(self, content: str) -> float:

        stripped = content

        stripped = re.sub(r"<thinking>[\s\S]*?</thinking>", "", stripped, flags=re.IGNORECASE)

        think_open = chr(0x3c) + "think" + chr(0x3e)
        think_close = chr(0x3c) + "/think" + chr(0x3e)
        if think_open in stripped and think_close in stripped:
            stripped = re.sub(
                re.escape(think_open) + r"[\s\S]*?" + re.escape(think_close),
                "",
                stripped,
            )
        elif think_open in stripped:

            idx = stripped.rfind(think_open)
            if idx >= 0:
                stripped = stripped[:idx]
        python_code_blocks = re.findall(r"```python[\s\S]*?```", stripped, re.IGNORECASE)
        if len(python_code_blocks) == 1:
            return 0.0
        return self.format_penalty


    def _calculate_paper_step_reward(self, content: str, observation: str) -> Dict[str, float]:
        from anytool.egpo.formulas import update_degenerate_run

        self._process_rewards_tracked = True
        step = len(self._step_api_rewards)
        code = self._extract_python_code_from_markdown(content)
        try:
            tree = ast.parse(code)
        except SyntaxError:
            tree = ast.Module(body=[], type_ignores=[])
        calls = []
        nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        for node in sorted(nodes, key=lambda call: (call.lineno, call.col_offset)):
            name = ast.unparse(node.func)
            if re.fullmatch(r"apis\.\w+\.\w+", name):
                calls.append((name, ast.unparse(node)))
        names = [name for name, _ in calls]
        first_hits = []
        credit = 0.0
        for name, call in calls:
            if name == "apis.supervisor.complete_task":
                self._complete_task_step_idx = step
                continue
            if not self._is_gt_relevant_call(name, call):
                continue
            args = call[len(name):]
            if name not in self._api_args_cache:
                first_hits.append(name)
                discount = 1.0
            else:
                changed = args != self._api_args_cache[name]
                discount = 0.8 if changed and self._is_observation_different(
                    observation, self._api_observation_cache[name]
                ) else 0.0
                self._dup_zero_count += discount == 0.0
            weight = reference_call_credit(name)
            credit = max(credit, discount * weight)
            self._api_args_cache[name] = args
            self._api_observation_cache[name] = observation

        if os.environ.get("AE_DISABLE_API_HIT") == "1":
            credit = 0.0
        error = self._check_execution_error(observation)
        unavailable = bool(re.search(
            r"(?:no attribute|no (?:apis?|apps?) (?:named|with name)|unknown (?:api|app|tool)|(?:api|app|tool)[^\n]*not (?:found|available))",
            observation, re.IGNORECASE,
        ))
        reference_error = error and any(self._is_gt_relevant_call(name, call) for name, call in calls)
        hallucination = 0.0
        if error:
            self._exec_error_step_idxs.append(step)
        if os.environ.get("AE_DISABLE_HALLUCINATION_PENALTY") != "1":
            if reference_error or unavailable:
                hallucination = -1.0
            if calls and not error:
                constants = set(re.findall(r"""["'](.*?)["']""", self.task.ground_truth or ""))
                if self._check_constant_hallucination(content, self._history_observations, constants):
                    hallucination = -1.0
                    self._hallucination_step_idxs.append(step)
        if reference_error or unavailable:

            credit = 0.0

        repeated = update_degenerate_run(self._recent_tool_names, names)
        penalty = hallucination + (self.repetition_penalty if repeated else 0.0)
        fmt = self._check_format(content)
        if not names and fmt == 0.0:
            fmt = self.format_penalty
        if self._complete_task_step_idx == step:
            credit = 0.0
            first_hits = []
        self._step_api_rewards.append(credit)
        self._step_rep_rewards.append(penalty)
        self._step_fmt_rewards.append(fmt)
        self._step_hit_gt_apis.append(first_hits)
        detail = ", ".join(names)
        self._step_api_details.append(detail)
        self._history_codes.append(code)
        self._history_observations.append(observation)
        total = credit + penalty + fmt
        self.total_process_reward += total
        self.stats_tracker.record_step(fmt, penalty, credit)
        return {
            "api_reward": credit, "api_valid": int(bool(first_hits) and not error),
            "repetition_penalty": penalty, "format_penalty": fmt, "total_score": total,
            "code_blocks_count": len(re.findall(r"```python[\s\S]*?```", content, re.IGNORECASE)),
            "degeneration_detected": repeated, "api_details": detail,
            "quality_adjustments_applied": True,
        }

    def calculate_step_reward(self, step_code: str, observation: str = "") -> Dict[str, float]:
        if self.paper_scoring:
            return self._calculate_paper_step_reward(step_code, observation)

        self._process_rewards_tracked = True
        is_error = self._check_execution_error(observation)
        step_apis = self._extract_apis(step_code)

        current_step_idx = len(self._step_api_rewards)
        if is_error:
            self._exec_error_step_idxs.append(current_step_idx)

        history_observations = self._history_observations + [observation]

        gt_constants = set()
        if hasattr(self.task, "ground_truth") and self.task.ground_truth:
            gt_constants = set(re.findall(r"[\"'](.*?)[\"']", self.task.ground_truth))

        api_reward = 0.0
        api_valid = 0
        api_detail = ""
        hit_gt_apis_this_step: List[str] = []

        hallu_before = self._hallucination_triggered_count

        if is_error:
            step_apis_for_check = self._extract_apis(step_code)
            is_first_write_error = False
            for _api in step_apis_for_check:
                parts = _api.split(".")
                if len(parts) >= 3:
                    api_name = parts[2]
                    if api_name.startswith(WRITE_API_PREFIXES) and _api not in self._api_call_count:
                        is_first_write_error = True
                        break
            if is_first_write_error:
                api_reward = WRITE_FIRST_ERROR_PENALTY
                self._write_first_error_count += 1
                api_detail += f"(write-first-error,penalty={WRITE_FIRST_ERROR_PENALTY}), "
            else:
                api_reward = EXECUTION_ERROR_PENALTY
                api_detail += f"(exec-error,penalty={EXECUTION_ERROR_PENALTY}), "
            for _err_api in self._extract_apis(step_code):
                self._error_apis.add(_err_api)
                self._api_call_count[_err_api] = self._api_call_count.get(_err_api, 0) + 1
                self._api_args_cache[_err_api] = self._extract_call_args(step_code, _err_api)
        elif step_apis:

            step_max_api_reward = 0.0
            step_has_valid_hit = False

            for api in step_apis:
                is_gt = self._is_gt_relevant_call(api, step_code)
                type_weight = reference_call_credit(api)

                current_api_reward = 0.0

                if api == "apis.supervisor.complete_task":

                    if is_gt:
                        current_api_reward = 0.0
                        api_detail += f"{api}(complete_task,outcome-bound), "
                        self._complete_task_step_idx = current_step_idx

                elif is_gt:
                    prev_obs = self._api_observation_cache.get(api, None)

                    if api in self._api_call_count:
                        call_count = self._api_call_count.get(api, 1) + 1

                        if is_error:
                            error_penalty_factor = min(call_count - 1, 2)
                            current_api_reward = -1.0 - (error_penalty_factor * 0.5)
                            current_api_reward = max(current_api_reward, -2.0)
                            api_detail += f"{api}(error#{call_count},penalty={current_api_reward}), "
                        else:
                            prev_args = self._api_args_cache.get(api, "")
                            current_args = self._extract_call_args(step_code, api)
                            args_changed = (current_args != prev_args)

                            if args_changed:

                                sem_pen = self._semantic_loop_penalty(step_code, api)

                                if sem_pen < 0:
                                    current_api_reward = sem_pen
                                    api_detail += f"{api}(sem-loop#{call_count},pen={sem_pen:.1f}), "
                                else:
                                    current_api_reward = API_HIT_REWARD * type_weight * 0.8
                                    api_detail += f"{api}(new-args#{call_count}), "
                                    prev_page = self._extract_page_index(prev_args)
                                    curr_page = self._extract_page_index(current_args)
                                    has_page_change = (prev_page is not None and curr_page is not None and curr_page != prev_page)
                                    if has_page_change:

                                        no_search_pen = self._no_search_pagination_penalty(api, has_page_change)
                                        if no_search_pen < 0:
                                            current_api_reward += no_search_pen
                                            api_detail = api_detail[:-2] + f"+no-search-pen={no_search_pen:.1f}), "
                                        else:
                                            current_api_reward += PAGINATION_BONUS
                                            api_detail = api_detail[:-2] + f"+page), "
                                            self._pagination_bonus_count += 1
                            else:
                                current_api_reward = 0.0
                                api_detail += f"{api}(dup#{call_count},no-reward), "
                                self._dup_zero_count += 1

                            self._api_args_cache[api] = current_args

                            if api in self._error_apis:
                                recovery_bonus = 0.5 * type_weight
                                current_api_reward += recovery_bonus
                                self._error_apis.discard(api)
                                api_detail = api_detail[:-2] + f"+recovery), "
                                self._recovery_bonus_count += 1

                        self._api_call_count[api] = call_count
                        self._api_observation_cache[api] = observation
                    else:
                        if is_error:
                            current_api_reward = EXECUTION_ERROR_PENALTY
                            api_detail += f"{api}(first-error), "
                        else:
                            current_api_reward = API_HIT_REWARD * type_weight

                            search_bonus = self._search_first_bonus(api)
                            if search_bonus > 0:
                                current_api_reward += search_bonus
                                api_detail += f"{api}(new,w={type_weight:.2f}+search={search_bonus:.2f}), "
                            else:
                                api_detail += f"{api}(new,w={type_weight:.2f}), "

                            milestone = self._app_coverage_bonus(api, True)
                            if milestone > 0:
                                current_api_reward += milestone
                                api_detail = api_detail[:-2] + f"+app-milestone={milestone:.2f}), "

                        self._api_observation_cache[api] = observation
                        self._api_call_count[api] = 1
                        self._api_args_cache[api] = self._extract_call_args(step_code, api)
                        api_valid = 1
                        hit_gt_apis_this_step.append(api)
                        step_has_valid_hit = True

                        if not is_error and api in self._error_apis:
                            recovery_bonus = 0.5 * type_weight
                            current_api_reward += recovery_bonus
                            self._error_apis.discard(api)
                            api_detail = api_detail[:-2] + f"+recovery), "
                            self._recovery_bonus_count += 1
                else:

                    if is_error:

                        if api in self._api_call_count:
                            call_count = self._api_call_count.get(api, 1) + 1
                            error_penalty_factor = min(call_count - 1, 2)

                            current_api_reward = -1.0 - (error_penalty_factor * 0.5)
                            current_api_reward = max(current_api_reward, -2.0)
                            api_detail += f"{api}(error#{call_count},penalty={current_api_reward}), "
                        else:
                            current_api_reward = EXECUTION_ERROR_PENALTY
                            api_detail += f"{api}(error), "

                        self._api_call_count[api] = self._api_call_count.get(api, 0) + 1
                    else:

                        current_api_reward = 0.0
                        api_detail += f"{api}(non-gt), "
                        self._api_call_count[api] = self._api_call_count.get(api, 0) + 1

                if is_gt and not is_error:
                    fp = self._strategy_fingerprint(step_code, api)
                    fp_repeats = sum(1 for h in self._strategy_history if h == fp)
                    if fp_repeats <= 2:
                        loop_pagination_bonus = self._check_loop_pagination_bonus(
                            step_code, api, is_gt, is_error
                        )
                        if loop_pagination_bonus > 0:
                            current_api_reward += PAGINATION_BONUS
                            self._pagination_bonus_count += 1

                if current_api_reward > step_max_api_reward:
                    step_max_api_reward = current_api_reward

            api_reward = step_max_api_reward

            hallu_penalty = self._check_constant_hallucination(
                step_code, history_observations, gt_constants
            )
            if hallu_penalty < 0:
                api_reward += hallu_penalty
        else:

            pass

        if self._hallucination_triggered_count > hallu_before:
            self._hallucination_step_idxs.append(current_step_idx)

        repetition_pen = 0.0
        is_bad, _reason = self._check_step_degeneration(step_code)
        if is_bad:
            repetition_pen = self.repetition_penalty

        format_pen = self._check_format(step_code)

        self._step_api_rewards.append(float(api_reward))
        self._step_rep_rewards.append(float(repetition_pen))
        self._step_fmt_rewards.append(float(format_pen))
        self._step_hit_gt_apis.append(list(hit_gt_apis_this_step))
        self._step_api_details.append(api_detail[:-2] if api_detail else "")

        total_score = api_reward + repetition_pen + format_pen
        self.stats_tracker.record_step(
            format_pen=format_pen, repetition_pen=repetition_pen, api_reward=api_reward
        )
        if total_score != 0:
            self.total_process_reward += total_score

        self._history_observations.append(observation)
        self._history_codes.append(step_code)

        python_code_blocks = re.findall(r"```python[\s\S]*?```", step_code, re.IGNORECASE)
        return {
            "api_reward": api_reward,
            "api_valid": api_valid,
            "repetition_penalty": repetition_pen,
            "format_penalty": format_pen,
            "total_score": total_score,
            "code_blocks_count": len(python_code_blocks),
            "degeneration_detected": is_bad,
            "api_details": api_detail[:-2] if api_detail else "",
            "quality_adjustments_applied": True,
        }

    def pack_message(self, trajectory: Trajectory) -> List[Dict[str, str]]:
        query = "Unknown Query"
        for step in trajectory.steps:
            if step.get("role") == "user":
                query = step.get("content", "Unknown Query")
                break

        reference_solution = self.task.ground_truth or "[No solution provided, please judge the task by yourself]"

        interaction_steps = []
        skipped_first_user = False
        for step in trajectory.steps:
            role = step.get("role")
            if role == "system":
                continue
            if role == "user" and not skipped_first_user:
                skipped_first_user = True
                continue
            interaction_steps.append(step)

        trajectory_text = steps_to_msg(interaction_steps)

        task_content = f"""** User Task **
{query}

** Reference Solution **
{reference_solution}

** Agent Trajectory (STEP-ACTION-OBSERVATION) **
{trajectory_text}

---
"""
        content = USER_PROMPT_BINARY_JUDGE.format(task_content=task_content)
        return [{"role": "user", "content": content}]

    def _calculate_llm_outcome(self, trajectory: Trajectory) -> Tuple[float, str]:
        messages = self.pack_message(trajectory)
        try:
            response = self._client.chat_with_retry(messages=messages, max_retries=10)
        except Exception as e:
            log_reward(f"❌ LLM judge call failed: {e}")
            return 0.0, f"Error: {str(e)}"

        score = 0.0
        if response:
            reward_match = re.search(r"<reward>([\d\.]+)</reward>", response.strip())
            if reward_match:
                score_val = float(reward_match.group(1))
                raw_score = max(0.0, min(100.0, score_val)) / 100.0
                if raw_score < 0.4:
                    score = 0.0
                elif raw_score < 0.85:
                    score = 0.3
                elif raw_score < 0.95:
                    score = 0.6
                else:
                    score = 1.0
            else:
                log_reward(
                    f"⚠️ LLM response missing <reward>...</reward> tag. "
                    f"Response preview: {response[:200]}"
                )
        return score, response

    def _check_constant_hallucination(
        self, step_code: str, history_observations: List[str], gt_constants: Set[str]
    ) -> float:

        pure_code = self._extract_python_code_from_markdown(step_code)

        exempt_kw_names = {"answer", "message", "text", "content", "status", "title", "description", "note", "body", "query"}
        constants_in_api_calls: Set[str] = set()
        try:
            tree = ast.parse(pure_code)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                if not (isinstance(func, ast.Attribute)
                        and isinstance(func.value, ast.Attribute)
                        and isinstance(func.value.value, ast.Name)
                        and func.value.value.id == "apis"):
                    continue
                for arg in node.args:
                    for sub in ast.walk(arg):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, (str, int, float)):
                            val = str(sub.value).strip()
                            if len(val) > 2:
                                constants_in_api_calls.add(val)
                for kw in node.keywords:
                    if kw.arg in exempt_kw_names:
                        continue
                    for sub in ast.walk(kw.value):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, (str, int, float)):
                            val = str(sub.value).strip()
                            if len(val) > 2:
                                constants_in_api_calls.add(val)
        except SyntaxError:
            return 0.0

        if not constants_in_api_calls:
            return 0.0

        history_tokens: Set[str] = set()
        for obs in history_observations:
            if not obs:
                continue
            tokens = re.findall(r"[^\s]+", obs.lower())
            history_tokens.update(tokens)
            for token in list(tokens):
                cleaned = token.strip("\"',;:[]{}()")
                if cleaned:
                    history_tokens.add(cleaned)

        query_text = getattr(self.task, "query", None) or ""
        if query_text:
            q_tokens = re.findall(r"[^\s]+", query_text.lower())
            history_tokens.update(q_tokens)
            for t in q_tokens:
                cleaned = t.strip("\"',;:[]{}()")
                if cleaned:
                    history_tokens.add(cleaned)

        history_tokens.update(self._init_message_tokens)

        gt_tokens: Set[str] = set()
        for c in gt_constants:
            if isinstance(c, str):
                gt_tokens.add(c.lower())
            else:
                gt_tokens.add(str(c).lower())

        for const in constants_in_api_calls:
            const_clean = const.lower()

            if const_clean in history_tokens or const_clean in gt_tokens:
                continue

            sub_words = const_clean.split()
            if len(sub_words) > 1 and all(w in history_tokens for w in sub_words):
                continue

            if re.fullmatch(r"[+\-]?\d+(\.\d+)?", const):
                continue

            if len(const) <= 5:
                continue

            if const_clean in KNOWN_APP_NAMES:
                continue

            common_strings = {
                "true", "false", "none", "null", "yes", "no", "ok", "success", "error",
                "info", "debug", "warning", "critical", "high", "low", "medium",
                "ascending", "descending", "auto", "manual", "all", "any", "first", "last",
                "access_token", "account_name", "password", "username", "page_index",
                "page_limit", "content", "status", "message", "result", "string",
                "integer", "boolean", "required", "default",
            }
            if const_clean in common_strings:
                continue

            if const[0] in "+-" and re.fullmatch(r"[a-z_]+", const[1:]):
                continue

            if "/" in const or const.startswith("~"):
                continue

            if re.fullmatch(r"[a-z][a-z0-9_]*", const_clean):
                continue

            if len(const) == 10 and const.count("-") == 2:
                parts = const.split("-")
                if len(parts) == 3 and all(p.isdigit() and len(p) in [2, 4] for p in parts):
                    continue

            if ":" in const and len(const) >= 4:
                time_parts = const.split(":")
                if all(tp.isdigit() and len(tp) <= 2 for tp in time_parts):
                    continue

            if "|" in const and len(const) >= 10:
                dt_parts = const.split("|")
                if len(dt_parts) == 2:
                    continue

            if "%" in const:
                continue

            if "T" in const and len(const) >= 10:
                dt_parts = const.split("T")
                if len(dt_parts) == 2 and "-" in dt_parts[0]:
                    continue

            if "@" in const and "." in const:
                continue

            fuzzy_match = False
            if len(const_clean) >= 4:
                for ref_tok in history_tokens:
                    if len(ref_tok) >= len(const_clean) and const_clean in ref_tok:
                        fuzzy_match = True
                        break
                    if len(const_clean) >= len(ref_tok) >= 4 and ref_tok in const_clean:
                        fuzzy_match = True
                        break
            if fuzzy_match:
                continue

            self._hallucination_triggered_count += 1
            return HALLUCINATION_PENALTY

        return 0.0

    def _check_loop_pagination_bonus(
        self, step_code: str, api: str, is_gt: bool, is_error: bool
    ) -> float:
        if not (is_gt and not is_error):
            return 0.0

        has_page_index = "page_index" in step_code.lower()
        if not has_page_index:
            return 0.0

        has_loop = bool(re.search(r'\b(while|for)\b', step_code, re.IGNORECASE))
        if not has_loop:
            return 0.0

        return API_HIT_REWARD

    def calculate_reward(self, trajectory, env, instance_id):
        outcome_score, response = self._calculate_llm_outcome(trajectory)

        called_complete_task = False
        for step in trajectory.steps:
            if step.get("role") == "assistant":
                if "complete_task" in str(step.get("content", "")):
                    called_complete_task = True
                    break

        complete_task_step_idx = (
            self._complete_task_step_idx
            if self._complete_task_step_idx is not None
            else len(self._step_api_rewards) - 1
        )

        original_outcome = outcome_score

        early_completion_punished = False
        if _should_punish_early_complete_task(self, called_complete_task):
            outcome_score = 0.0
            early_completion_punished = True
            response += "\n[Note] complete_task with zero API steps → outcome=0."
        elif called_complete_task and len(self._step_api_rewards) > 0:
            old_reward = self._step_api_rewards[complete_task_step_idx]

            if outcome_score <= 0.3:
                if len(self._step_api_rewards) <= 5:
                    new_reward = -1.5
                    early_completion_punished = True
                    response += f"\n[Note] early-quit: {len(self._step_api_rewards)} steps, outcome={original_outcome:.2f}<=0.3, penalty -1.5."
                else:
                    new_reward = -1.0
                    early_completion_punished = True
                    response += f"\n[Note] complete_task outcome={original_outcome:.2f}<=0.3, penalty -1."
            elif outcome_score >= 1.0:
                new_reward = 1.0
                response += f"\n[Note] complete_task outcome={original_outcome:.2f}>=1.0, bonus +1."
            else:
                new_reward = 0.0

            self._step_api_rewards[complete_task_step_idx] = new_reward
            self.total_process_reward = self.total_process_reward - old_reward + new_reward

        self._final_outcome_score = outcome_score

        final_score = outcome_score

        n_api = len(self._step_api_rewards)
        n_rep = len(self._step_rep_rewards)
        n_fmt = len(self._step_fmt_rewards)
        n_hit = len(self._step_hit_gt_apis)
        if not (n_api == n_rep == n_fmt == n_hit):
            raise AssertionError(
                f"[reward_calculator] Step list length mismatch: "
                f"api={n_api}, rep={n_rep}, fmt={n_fmt}, hit_gt={n_hit}."
            )

        hit_gt_union: Set[str] = set()
        for step_hits in self._step_hit_gt_apis:
            hit_gt_union.update(step_hits)

        query_preview = ""
        for step in trajectory.steps:
            if step.get("role") == "user":
                query_preview = (step.get("content", "") or "")[:120]
                break

        _expanded_gt_apis = set(self.gt_apis)
        if _expanded_gt_apis:
            _expanded_gt_apis.add("apis.api_docs.show_app_descriptions")
            if self.gt_app_names:
                _expanded_gt_apis.add("apis.api_docs.show_api_descriptions")
                _expanded_gt_apis.add("apis.api_docs.show_api_doc")
        return {
            "score": final_score,
            "outcome": final_score,
            "step_api_rewards": list(self._step_api_rewards),
            "step_repetition_rewards": list(self._step_rep_rewards),
            "step_format_rewards": list(self._step_fmt_rewards),
            "reason": response,
            "metadata": {
                "process_reward_sum": self.total_process_reward,
                "outcome_score": outcome_score,
                "n_steps": n_api,
                "instance_id": instance_id,
                "gt_api_count": len(self.gt_apis),
                "visited_api_count": len(self._api_observation_cache),
                "hallucination_triggered": self._hallucination_triggered_count > 0,
                "hallucination_count": self._hallucination_triggered_count,
                "gt_apis_all": sorted(_expanded_gt_apis),
                "hit_gt_apis": sorted(hit_gt_union),
                "step_hit_gt_apis": [list(s) for s in self._step_hit_gt_apis],
                "hallucination_step_idxs": list(self._hallucination_step_idxs),
                "exec_error_step_idxs": list(self._exec_error_step_idxs),
                "query_preview": query_preview,
                "task_id": getattr(self.task, "task_id", "unknown"),

                "gt_app_names": sorted(self.gt_app_names),
                "gt_api_names": sorted(self.gt_api_names),
                "called_complete_task": called_complete_task,
                "early_completion_punished": early_completion_punished,

                "recovery_bonus_count": self._recovery_bonus_count,
                "pagination_bonus_count": self._pagination_bonus_count,
                "write_first_error_count": self._write_first_error_count,
                "dup_zero_count": self._dup_zero_count,
                "step_api_details": list(self._step_api_details),
            },
        }

from agentevolver.module.task_manager.rewards.db_diff_utils import compare_critical_diff

def _lenient_gates_enabled() -> bool:

    import os
    return os.environ.get("AE_LENIENT_GATES", "1") not in ("0", "false", "False")

def _gate_factor(env_key: str, default: float) -> float:
    import os
    try:
        return float(os.environ.get(env_key, default))
    except (TypeError, ValueError):
        return default

def _should_punish_early_complete_task(
    calculator: "APIProcessRewardCalculator", called_complete_task: bool
) -> bool:

    return (
        called_complete_task
        and len(calculator._step_api_rewards) == 0
        and getattr(calculator, "_process_rewards_tracked", False)
    )

def _finalize_env_outcome_reward(
    calculator: "APIProcessRewardCalculator",
    trajectory,
    instance_id: str,
    outcome_score: float,
    response: str,
) -> dict:

    from anytool.egpo.formulas import terminal_action_credit

    complete_step = calculator._complete_task_step_idx
    called_complete_task = complete_step is not None
    outcome_score = float(called_complete_task and outcome_score >= 1.0)
    early_completion_punished = False
    if called_complete_task:
        step_count = complete_step + 1
        credit = terminal_action_credit(outcome_score, step_count)
        old_credit = calculator._step_api_rewards[complete_step]
        calculator._step_api_rewards[complete_step] = credit
        calculator.total_process_reward += credit - old_credit
        early_completion_punished = step_count <= 5 and outcome_score == 0.0

    calculator._final_outcome_score = outcome_score
    final_score = outcome_score

    n_api = len(calculator._step_api_rewards)
    n_rep = len(calculator._step_rep_rewards)
    n_fmt = len(calculator._step_fmt_rewards)
    n_hit = len(calculator._step_hit_gt_apis)
    if not (n_api == n_rep == n_fmt == n_hit):
        raise AssertionError(
            f"[reward_calculator] Step list length mismatch: "
            f"api={n_api}, rep={n_rep}, fmt={n_fmt}, hit_gt={n_hit}."
        )

    hit_gt_union: Set[str] = set()
    for step_hits in calculator._step_hit_gt_apis:
        hit_gt_union.update(step_hits)

    query_preview = ""
    for step in trajectory.steps:
        if step.get("role") == "user":
            query_preview = (step.get("content", "") or "")[:120]
            break

    _expanded_gt_apis = set(calculator.gt_apis)
    if _expanded_gt_apis:
        _expanded_gt_apis.add("apis.api_docs.show_app_descriptions")
        if calculator.gt_app_names:
            _expanded_gt_apis.add("apis.api_docs.show_api_descriptions")
            _expanded_gt_apis.add("apis.api_docs.show_api_doc")

    return {
        "score": final_score,
        "outcome": final_score,
        "step_api_rewards": list(calculator._step_api_rewards),
        "step_repetition_rewards": list(calculator._step_rep_rewards),
        "step_format_rewards": list(calculator._step_fmt_rewards),
        "reason": response,
        "metadata": {
            "process_reward_sum": calculator.total_process_reward,
            "outcome_score": outcome_score,
            "n_steps": n_api,
            "instance_id": instance_id,
            "gt_api_count": len(calculator.gt_apis),
            "visited_api_count": len(calculator._api_observation_cache),
            "hallucination_triggered": calculator._hallucination_triggered_count > 0,
            "hallucination_count": calculator._hallucination_triggered_count,
            "gt_apis_all": sorted(_expanded_gt_apis),
            "hit_gt_apis": sorted(hit_gt_union),
            "step_hit_gt_apis": [list(s) for s in calculator._step_hit_gt_apis],
            "hallucination_step_idxs": list(calculator._hallucination_step_idxs),
            "exec_error_step_idxs": list(calculator._exec_error_step_idxs),
            "query_preview": query_preview,
            "task_id": getattr(calculator.task, "task_id", "unknown"),
            "gt_app_names": sorted(calculator.gt_app_names),
            "gt_api_names": sorted(calculator.gt_api_names),
            "called_complete_task": called_complete_task,
            "early_completion_punished": early_completion_punished,
            "recovery_bonus_count": calculator._recovery_bonus_count,
            "pagination_bonus_count": calculator._pagination_bonus_count,
            "write_first_error_count": calculator._write_first_error_count,
            "dup_zero_count": calculator._dup_zero_count,
            "step_api_details": list(calculator._step_api_details),
        },
    }

@grader_manager.reg("api_process_env_judge")
class APIProcessEnvJudge(APIProcessRewardCalculator):
    paper_scoring = True

    def calculate_reward(self, trajectory, env, instance_id):
        outcome_score = env.evaluate(instance_id, params={"sparse": True})
        response = f"[api_process_env_judge] env outcome={outcome_score:.3f}"
        return _finalize_env_outcome_reward(
            self, trajectory, instance_id, outcome_score, response
        )

@grader_manager.reg("api_process_env_judge_synthetic")
class APIProcessEnvJudgeSynthetic(APIProcessRewardCalculator):
    paper_scoring = True

    def __init__(
        self,
        task,
        strict_table_set: bool = True,
        strict_record_count: bool = True,
        **kwargs,
    ):
        super().__init__(task, **kwargs)
        self._strict_table_set = strict_table_set
        self._strict_record_count = strict_record_count

    def calculate_reward(self, trajectory, env, instance_id):
        meta = getattr(self.task, "metadata", None) or {}
        gt_diff = meta.get("critical_gt_diff")
        if not gt_diff:
            return _finalize_env_outcome_reward(
                self, trajectory, instance_id, 0.0, "Missing verified outcome conditions."
            )

        is_vacuous = gt_diff.get("is_vacuous_gt", False)
        has_no_critical = not gt_diff.get("critical_changes")
        has_no_answer = gt_diff.get("answer") is None
        if is_vacuous and has_no_critical and has_no_answer:
            return _finalize_env_outcome_reward(
                self, trajectory, instance_id, 0.0, "Missing verified outcome conditions."
            )

        try:
            actual_diff = env.compute_db_diff(instance_id)
        except Exception as exc:
            actual_diff = {"error": str(exc)}

        if not actual_diff or actual_diff.get("error"):
            outcome_score = 0.0
            response = (
                f"[api_process_env_judge_synthetic] db_diff failed: {actual_diff}"
            )
        else:
            outcome_score = compare_critical_diff(
                gt_diff,
                actual_diff,
                strict_table_set=self._strict_table_set,
                strict_record_count=self._strict_record_count,
                lenient_gates=_lenient_gates_enabled(),
                complete_gate_factor=_gate_factor("AE_COMPLETE_GATE_FACTOR", 0.5),
                answer_gate_factor=_gate_factor("AE_ANSWER_GATE_FACTOR", 0.5),
            )
            response = (
                f"[api_process_env_judge_synthetic] critical_diff "
                f"outcome={outcome_score:.3f}"
            )

        return _finalize_env_outcome_reward(
            self, trajectory, instance_id, outcome_score, response
        )
