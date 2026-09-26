"""
anytool_agent/module/task_manager/rewards/api_process_reward_calculator.py
API process reward calculator with multi-grader support.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import ast
import os
import re
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from anytool_agent.client.env_client import EnvClient
from anytool_agent.client.llm_client import DashScopeClient
from anytool_agent.module.agent_flow.reward_calculator import GraderResult, RewardCalculator
from anytool_agent.schema.task import Task
from anytool_agent.schema.trajectory import Trajectory
from . import grader_manager


# =============================================================================
# =============================================================================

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


# =============================================================================
# Prompts
# =============================================================================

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


# =============================================================================
# =============================================================================

DEFAULT_REPETITION_PENALTY = -2
DEFAULT_FORMAT_PENALTY = -2

HALLUCINATION_PENALTY = -1

# [v13] API name hallucination: calling apis.X.Y where Y is not a real API name
API_NAME_HALLUCINATION_PENALTY = -1.0

# [v13] Non-API-call hardcode: constants in assignment statements (not API args)
ASSIGN_HALLUCINATION_PENALTY = -1.0

API_HIT_REWARD = 1

API_DOCS_APP_DESC_REWARD_WEIGHT = 0.50
API_DOCS_API_DESC_REWARD_WEIGHT = 0.50
API_DOCS_API_DOC_REWARD_WEIGHT = 0.50
SUPERVISOR_SETUP_REWARD_WEIGHT = 0.50
LOGIN_REWARD_WEIGHT = 0.60
READ_REWARD_WEIGHT = 0.80
WRITE_REWARD_WEIGHT = 1.00

READ_API_PREFIXES = (
    "show_", "list_", "search_", "get_", "read_", "find_",
)
WRITE_API_PREFIXES = (
    "create_", "update_", "delete_", "send_", "request_", "approve_", "deny_",
    "add_", "remove_", "move_", "record_", "post_", "like_", "play_", "pay_",
)

EXECUTION_ERROR_PENALTY = -1.0

PAGINATION_BONUS = 0.0
WRITE_FIRST_ERROR_PENALTY = -0.3

KNOWN_APP_NAMES = {
    "api_docs", "supervisor", "amazon", "phone", "file_system",
    "spotify", "venmo", "gmail", "splitwise", "simple_note", "todoist",
}

APPWORLD_KNOWN_APIS = {
    "amazon": frozenset({"add_address", "add_gift_wrapping_to_product", "add_payment_card", "add_product_to_cart", "add_product_to_wish_list", "apply_promo_code_to_cart", "clear_cart", "clear_wish_list", "delete_account", "delete_address", "delete_payment_card", "delete_product_from_cart", "delete_product_from_wish_list", "delete_product_question", "delete_product_question_answer", "delete_product_review", "download_order_receipt", "download_prime_subscription_receipt", "initiate_return", "login", "logout", "move_product_from_cart_to_wish_list", "move_product_from_wish_list_to_cart", "place_order", "remove_gift_wrapping_from_product", "remove_promo_code_from_cart", "reset_password", "search_product_types", "search_products", "search_sellers", "send_password_reset_code", "send_verification_code", "show_account", "show_addresses", "show_cart", "show_order", "show_orders", "show_payment_card", "show_payment_cards", "show_prime_plans", "show_prime_subscriptions", "show_product", "show_product_feature_choices", "show_product_question_answers", "show_product_questions", "show_product_reviews", "show_profile", "show_return", "show_return_deliverers", "show_returns", "show_seller", "show_wish_list", "signup", "subscribe_prime", "update_account_name", "update_address", "update_payment_card", "update_product_quantity_in_cart", "update_product_quantity_in_wish_list", "update_product_question", "update_product_question_answer", "update_product_review", "verify_account", "write_product_question", "write_product_question_answer", "write_product_review"}),
    "api_docs": frozenset({"search_api_docs", "show_api_descriptions", "show_api_doc", "show_app_descriptions"}),
    "file_system": frozenset({"compress_directory", "copy_directory", "copy_file", "create_directory", "create_file", "decompress_file", "delete_account", "delete_directory", "delete_file", "directory_exists", "file_exists", "login", "logout", "move_directory", "move_file", "reset_password", "send_password_reset_code", "send_verification_code", "show_account", "show_directory", "show_file", "show_profile", "signup", "update_account_name", "update_file", "verify_account"}),
    "gmail": frozenset({"create_draft", "delete_account", "delete_draft", "delete_email_in_thread", "delete_thread", "download_attachment", "forward_email_from_thread", "forward_email_thread", "label_thread", "login", "logout", "mark_thread_archived", "mark_thread_not_spam", "mark_thread_read", "mark_thread_spam", "mark_thread_starred", "mark_thread_unarchived", "mark_thread_unread", "mark_thread_unstarred", "remove_attachment_from_draft", "reply_to_email", "reset_password", "search_users", "send_email", "send_email_from_draft", "send_password_reset_code", "show_account", "show_archived_threads", "show_category_sizes", "show_draft", "show_drafts", "show_email", "show_inbox_threads", "show_outbox_threads", "show_profile", "show_spam_threads", "show_thread", "signup", "unlabel_thread", "update_account_name", "update_draft", "upload_attachments_to_draft"}),
    "phone": frozenset({"add_contact", "create_alarm", "delete_account", "delete_alarm", "delete_contact", "delete_text_message", "delete_voice_message", "get_current_date_and_time", "login", "logout", "reset_password", "search_contacts", "search_text_messages", "search_voice_messages", "send_password_reset_code", "send_text_message", "send_voice_message", "show_account", "show_alarm", "show_alarms", "show_contact_relationships", "show_profile", "show_text_message", "show_text_message_window", "show_voice_message", "show_voice_message_window", "signup", "update_account_name", "update_alarm", "update_contact"}),
    "simple_note": frozenset({"add_content_to_note", "create_note", "delete_account", "delete_note", "login", "logout", "reset_password", "search_notes", "send_password_reset_code", "send_verification_code", "show_account", "show_note", "show_profile", "signup", "update_account_name", "update_note", "verify_account"}),
    "splitwise": frozenset({"accept_group_invitation", "add_member_to_group", "attach_expense_receipt_file", "attach_payment_receipt_file", "create_group", "delete_account", "delete_expense", "delete_expense_comment", "delete_expense_receipt_file", "delete_group", "delete_notification", "delete_notifications", "delete_payment", "delete_payment_comment", "delete_payment_receipt_file", "download_expense_receipt_file", "download_payment_receipt_file", "exit_group", "login", "logout", "mark_notification", "mark_notifications", "post_expense_comment", "post_payment_comment", "record_expense", "record_payment", "regenerate_invitation_code", "remove_member_from_group", "reset_password", "search_users", "send_password_reset_code", "send_verification_code", "settle_up", "show_account", "show_activity", "show_expense", "show_expense_comment", "show_expense_comments", "show_group", "show_group_balance", "show_group_expenses", "show_group_payments", "show_groups", "show_groups_balance", "show_no_group_expenses", "show_no_group_payments", "show_notifications", "show_notifications_count", "show_payment", "show_payment_comment", "show_payment_comments", "show_people_balance", "show_person_balance", "show_profile", "signup", "undelete_expense", "undelete_group", "undelete_payment", "update_account_name", "update_expense", "update_expense_comment", "update_group", "update_payment", "update_payment_comment", "verify_account"}),
    "spotify": frozenset({"add_album_to_library", "add_payment_card", "add_song_to_library", "add_song_to_playlist", "add_to_queue", "clear_song_queue", "create_playlist", "delete_account", "delete_album_review", "delete_payment_card", "delete_playlist", "delete_playlist_review", "delete_song_review", "download_premium_subscription_receipt", "download_song", "follow_artist", "like_album", "like_playlist", "like_song", "login", "logout", "loop_song", "move_song_in_queue", "next_song", "pause_music", "play_music", "previous_song", "remove_album_from_library", "remove_downloaded_song", "remove_song_from_library", "remove_song_from_playlist", "remove_song_from_queue", "reset_password", "review_album", "review_playlist", "review_song", "search_albums", "search_artists", "search_playlists", "search_songs", "seek_song", "send_password_reset_code", "send_verification_code", "set_volume", "show_account", "show_album", "show_album_library", "show_album_privates", "show_album_review", "show_album_reviews", "show_artist", "show_artist_following", "show_current_song", "show_downloaded_songs", "show_following_artists", "show_genres", "show_liked_albums", "show_liked_playlists", "show_liked_songs", "show_payment_card", "show_payment_cards", "show_playlist", "show_playlist_library", "show_playlist_privates", "show_playlist_review", "show_playlist_reviews", "show_premium_plans", "show_premium_subscriptions", "show_profile", "show_recommendations", "show_song", "show_song_library", "show_song_privates", "show_song_queue", "show_song_review", "show_song_reviews", "show_volume", "shuffle_song_queue", "signup", "subscribe_premium", "unfollow_artist", "unlike_album", "unlike_playlist", "unlike_song", "update_account_name", "update_album_review", "update_payment_card", "update_playlist", "update_playlist_review", "update_song_review", "verify_account"}),
    "supervisor": frozenset({"complete_task", "show_account_passwords", "show_active_task", "show_addresses", "show_payment_cards", "show_profile"}),
    "todoist": frozenset({"accept_project_invite", "add_label_to_task", "assign_or_unassign_task", "create_label", "create_project", "create_section", "create_sub_task", "create_task", "delete_account", "delete_attachment", "delete_label", "delete_notification", "delete_notifications", "delete_project", "delete_project_invite", "delete_section", "delete_sub_task", "delete_task", "delete_task_comment", "download_attachment", "login", "logout", "mark_notification", "mark_notifications", "post_task_comment", "remove_collaborator_from_project", "remove_label_from_task", "reset_password", "search_labels", "search_users", "send_password_reset_code", "send_project_invite", "send_verification_code", "show_account", "show_label", "show_notifications", "show_notifications_count", "show_profile", "show_project", "show_projects", "show_sections", "show_sub_tasks", "show_task", "show_task_comment", "show_task_comments", "show_tasks", "signup", "update_account_name", "update_label", "update_project", "update_section", "update_sub_task", "update_task", "update_task_comment", "upload_attachment", "verify_account"}),
    "venmo": frozenset({"add_friend", "add_payment_card", "add_to_venmo_balance", "approve_payment_request", "create_payment_request", "create_transaction", "create_transaction_comment", "delete_account", "delete_notification", "delete_notifications", "delete_payment_card", "delete_payment_request", "delete_transaction_comment", "deny_payment_request", "download_bank_transfer_receipt", "download_transaction_receipt", "like_transaction", "like_transaction_comment", "login", "logout", "mark_notification", "mark_notifications", "remind_payment_request", "remove_friend", "reset_password", "search_friends", "search_users", "send_password_reset_code", "send_verification_code", "show_account", "show_bank_transfer_history", "show_notifications", "show_notifications_count", "show_payment_card", "show_payment_cards", "show_profile", "show_received_payment_requests", "show_sent_payment_requests", "show_social_feed", "show_transaction", "show_transaction_comment", "show_transaction_comments", "show_transactions", "show_venmo_balance", "signup", "unlike_transaction", "unlike_transaction_comment", "update_account_name", "update_payment_card", "update_payment_request", "update_transaction", "update_transaction_comment", "verify_account", "withdraw_from_venmo_balance"}),
}


# =============================================================================
# =============================================================================

@grader_manager.reg("api_process_llm_judge")
class APIProcessRewardCalculator(RewardCalculator):











    def __init__(
        self,
        task: Task,
        model_name: str = "qwen3.7-max",
        reward_mode: str = "outcome_continuous",
        degeneration_mode: str = "ngram",
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        format_penalty: float = DEFAULT_FORMAT_PENALTY,
        use_mean_constraint: bool = False,
    ):
        super().__init__(task)
        self.model_name = model_name
        self.reward_mode = reward_mode
        # bug-1 fix (2026-06-18): lazy-init the DashScope client. The deterministic
        # subclasses (api_process_env_judge / _synthetic) never call the LLM judge,
        # yet eager construction created one DashScopeClient per task (~34k log lines
        # / wasted objects in an A11-scale run). Build it on first real use only.
        # Behavior unchanged: api_process_llm_judge still gets a client via the property.
        self._client_obj = None
        # max_tokens for judge LLM calls; configurable via JUDGE_MAX_TOKENS env var.
        # Default 16384 works for most models; set lower (e.g. 8192) if judge model caps out.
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
                f"️ [GT Parse Warning] task {getattr(task, 'task_id', 'unknown')}: "
                f"ground_truth is non-empty but no API patterns extracted."
            )

        self._api_observation_cache: Dict[str, str] = {}
        self._api_call_count: Dict[str, int] = {}
        self._api_args_cache: Dict[str, str] = {}
        self._error_apis: Set[str] = set()

        self._history_observations: List[str] = []
        self._history_codes: List[str] = []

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
        # True once calculate_step_reward runs (enable_gt_process_reward=True path).
        self._process_rewards_tracked: bool = False

        self._strategy_history: List[Tuple[str, str]] = []
        # [v12] search-before-paginate
        self._search_apis_used: Set[str] = set()
        self._apps_with_gt_hits: Set[str] = set()

        task_id = getattr(task, "task_id", "default")
        self.stats_tracker = StepStatistics(
            task_id=task_id, instance_id=f"instance_{id(self)}"
        )

        self.total_process_reward = 0.0

        self._hallucination_triggered_count = 0

        self._init_message_tokens: Set[str] = set()

        # [v13] Dynamic known-API cache, populated from show_api_descriptions output
        self._known_apis_cache: Dict[str, Set[str]] = {}
        self._api_name_hallucination_count: int = 0
        self._api_name_hallucination_step_idxs: List[int] = []
        self._assign_hallucination_count: int = 0

    @property
    def _client(self):
        """Lazy DashScope client (bug-1 fix). Constructed only on first access,
        so deterministic subclasses that never call the LLM judge pay nothing."""
        if self._client_obj is None:
            self._client_obj = DashScopeClient(
                model_name=self.model_name, max_tokens=self._client_max_tokens
            )
        return self._client_obj

    def set_init_messages(self, init_messages: List[Dict[str, str]]) -> None:
        """Extract tokens from init_messages (system prompt + few-shot) for hallucination check.

        The AppWorld system prompt contains user-specific info (name, email, phone)
        that the model legitimately uses in API calls. Without this, those values
        are falsely flagged as hallucinations.
        """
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

    # =========================================================================
    # =========================================================================

    def _extract_gt_app_api_names(self, gt_code: str) -> None:





        if not gt_code:
            return
        for match in re.finditer(r"apis\.(\w+)\.(\w+)", gt_code):
            app_name = match.group(1)
            api_name = match.group(2)
            self.gt_app_names.add(app_name)
            self.gt_api_names.add(api_name)
            self.gt_app_api_pairs.add((app_name, api_name))

    def _api_type_weight(self, api: str) -> float:
        """API-specific process reward weight.

        Keep global w_api at 1.0 and encode credit priorities here:
        docs/setup/login are useful but preparatory signals, read/search is
        medium-high, state-changing actions are strongest. complete_task is
        handled after outcome judging.
        """
        parts = api.split(".")
        if len(parts) < 3:
            return 1.0

        app_name = parts[1]
        api_name = parts[2]

        if app_name == "api_docs":
            if api_name == "show_app_descriptions":
                return API_DOCS_APP_DESC_REWARD_WEIGHT
            if api_name == "show_api_descriptions":
                return API_DOCS_API_DESC_REWARD_WEIGHT
            if api_name == "show_api_doc":
                return API_DOCS_API_DOC_REWARD_WEIGHT
            return READ_REWARD_WEIGHT
        if app_name == "supervisor":
            if api_name == "complete_task":
                return 0.0
            return SUPERVISOR_SETUP_REWARD_WEIGHT
        if api_name == "login":
            return LOGIN_REWARD_WEIGHT
        if api_name.startswith(WRITE_API_PREFIXES):
            return WRITE_REWARD_WEIGHT
        if api_name.startswith(READ_API_PREFIXES):
            return READ_REWARD_WEIGHT
        return 1.0

    # =========================================================================
    # =========================================================================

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

    # =========================================================================
    # =========================================================================

    def _is_observation_different(self, obs1: str, obs2: str) -> bool:
        if not obs1 and not obs2:
            return False
        if not obs1 or not obs2:
            return True
        from anytool_agent.utils.text_similarity import is_api_response_similar
        return not is_api_response_similar(obs1, obs2, threshold=0.90)

    # =========================================================================
    # =========================================================================

    def get_step_reward_lists(self) -> Dict[str, List[float]]:
        return {
            "step_api_rewards": list(self._step_api_rewards),
            "step_repetition_rewards": list(self._step_rep_rewards),
            "step_format_rewards": list(self._step_fmt_rewards),
        }

    # =========================================================================
    # =========================================================================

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

    # =========================================================================
    # =========================================================================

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

    # =========================================================================
    # =========================================================================

    @staticmethod
    def _extract_python_code_from_markdown(text: str) -> str:





        blocks = re.findall(r"```python\s*\n?([\s\S]*?)```", text, re.IGNORECASE)
        if blocks:
            return "\n".join(blocks)
        return text

    # =========================================================================
    # =========================================================================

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

    # =========================================================================
    # [v12] search-before-paginate
    # =========================================================================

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

    # =========================================================================
    # =========================================================================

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

    # =========================================================================
    # =========================================================================

    # def _efficiency_adjust(self, raw_outcome: float, num_steps: int) -> float:
    #     if raw_outcome < 0.5:
    #         return raw_outcome
    #     min_viable = max(len(self.gt_apis), 3)
    #     eff_ratio = min_viable / max(num_steps, min_viable)
    #     multiplier = max(0.80, 0.80 + 0.30 * eff_ratio)
    #     return min(1.0, raw_outcome * multiplier)

    # =========================================================================
    # =========================================================================

    def _check_format(self, content: str) -> float:
        # Strip thinking blocks before format check to avoid
        # unclosed thinking tags interfering with code block parsing.
        # Handles both special token  (151667/151668) and text <thinking>.
        stripped = content
        # Remove text <thinking>...</thinking>
        stripped = re.sub(r"<thinking>[\s\S]*?</thinking>", "", stripped, flags=re.IGNORECASE)
        # Remove special token thinking blocks (...</...>)
        think_open = chr(0x3c) + "think" + chr(0x3e)        # 
        think_close = chr(0x3c) + "/think" + chr(0x3e)     # 
        if think_open in stripped and think_close in stripped:
            stripped = re.sub(
                re.escape(think_open) + r"[\s\S]*?" + re.escape(think_close),
                "",
                stripped,
            )
        elif think_open in stripped:
            # Unclosed thinking: remove everything from the last  to end
            idx = stripped.rfind(think_open)
            if idx >= 0:
                stripped = stripped[:idx]
        python_code_blocks = re.findall(r"```python[\s\S]*?```", stripped, re.IGNORECASE)
        if len(python_code_blocks) == 1:
            return 0.0
        return self.format_penalty

    # =========================================================================
    # =========================================================================

    def calculate_step_reward(self, step_code: str, observation: str = "") -> Dict[str, float]:












        self._process_rewards_tracked = True
        is_error = self._check_execution_error(observation)
        step_apis = self._extract_apis(step_code)

        # [v13] Update known-API cache from show_api_descriptions output
        self._update_known_apis_from_observation(step_code, observation)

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

            # [v13] API name hallucination check on error steps too
            if os.environ.get("AE_DISABLE_HALLUCINATION_PENALTY", "").strip() not in ("1", "true", "True", "YES", "yes"):
                _api_name_hallu = self._check_api_name_hallucination(step_code)
                if _api_name_hallu < 0:
                    api_reward += _api_name_hallu
        elif step_apis:
            step_max_api_reward = 0.0
            step_has_valid_hit = False

            for api in step_apis:
                is_gt = self._is_gt_relevant_call(api, step_code)
                type_weight = self._api_type_weight(api)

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
                                    obs_changed = self._is_observation_different(
                                        prev_obs or "", observation
                                    )
                                    if not obs_changed:
                                        current_api_reward = 0.0
                                        api_detail += f"{api}(repeat-same-obs#{call_count},no-reward), "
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
                            # [v12] search-first bonus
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
                        # [v13] Non-GT API error escalation (same as GT path)
                        if api in self._api_call_count:
                            call_count = self._api_call_count.get(api, 1) + 1
                            error_penalty_factor = min(call_count - 1, 3)  # [v13] cap 3 (was 2)
                            # [v13] Escalate: -1.0, -1.5, -2.0, -2.5 (was capped at -2.0)
                            current_api_reward = -1.0 - (error_penalty_factor * 0.5)
                            current_api_reward = max(current_api_reward, -2.5)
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

            if os.environ.get("AE_DISABLE_HALLUCINATION_PENALTY", "").strip() not in ("1", "true", "True", "YES", "yes"):
                hallu_penalty = self._check_constant_hallucination(
                    step_code, history_observations, gt_constants
                )
                if hallu_penalty < 0:
                    api_reward += hallu_penalty

                # [v13] API name hallucination check (uses static APPWORLD_KNOWN_APIS)
                api_name_hallu = self._check_api_name_hallucination(step_code)
                if api_name_hallu < 0:
                    api_reward += api_name_hallu

                # [v13] Non-API-call hardcode check (assignment statements)
                assign_hallu = self._check_assign_hardcode_hallucination(
                    step_code, history_observations, gt_constants
                )
                if assign_hallu < 0:
                    api_reward += assign_hallu
        else:
            if os.environ.get("AE_DISABLE_HALLUCINATION_PENALTY", "").strip() not in ("1", "true", "True", "YES", "yes"):
                assign_hallu = self._check_assign_hardcode_hallucination(
                    step_code, history_observations, gt_constants
                )
                if assign_hallu < 0:
                    api_reward += assign_hallu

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

    # =========================================================================
    # =========================================================================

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
            log_reward(f" LLM judge call failed: {e}")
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
                    f"️ LLM response missing <reward>...</reward> tag. "
                    f"Response preview: {response[:200]}"
                )
        return score, response

    # =========================================================================
    # =========================================================================

    # =========================================================================
    # [v13] API name hallucination + dynamic API registry
    # =========================================================================

    def _update_known_apis_from_observation(self, step_code: str, observation: str) -> None:
        """Parse show_api_descriptions / show_app_descriptions output to populate
        the known-API cache. Called on every step so the cache is always up-to-date.

        Note: observation is the result of the *previous* step's code execution.
        So if step N-1 called show_api_descriptions(app_name='spotify'),
        the observation at step N will contain the API list. We also check
        the history of previous step codes to find which app was queried.
        """
        if not observation:
            return

        # Method 1: Check if the PREVIOUS step code called show_api_descriptions
        # The observation contains the result of that call
        if self._history_codes:
            prev_code = self._history_codes[-1]
            app_match = re.search(
                r"show_api_descriptions\s*\(\s*app_name\s*=\s*['\"](\w+)['\"]\s*\)",
                prev_code,
            )
            if app_match:
                app_name = app_match.group(1)
                names = set(re.findall(r'"name"\s*:\s*"([\w]+)"', observation))
                if names:
                    self._known_apis_cache[app_name] = names
                    all_apis = self._known_apis_cache.get("_all_api_names", set())
                    all_apis.update(names)
                    self._known_apis_cache["_all_api_names"] = all_apis

            if "show_app_descriptions" in prev_code and "app_name" not in prev_code:
                app_names = set(re.findall(r'"name"\s*:\s*"([\w]+)"', observation))
                if app_names:
                    self._known_apis_cache["_all_app_names"] = app_names

        # Method 2: Also check current step_code (in case obs is from same step)
        app_match = re.search(
            r"show_api_descriptions\s*\(\s*app_name\s*=\s*['\"](\w+)['\"]\s*\)",
            step_code,
        )
        if app_match:
            app_name = app_match.group(1)
            names = set(re.findall(r'"name"\s*:\s*"([\w]+)"', observation))
            if names:
                self._known_apis_cache[app_name] = names
                all_apis = self._known_apis_cache.get("_all_api_names", set())
                all_apis.update(names)
                self._known_apis_cache["_all_api_names"] = all_apis

        if "show_app_descriptions" in step_code and "app_name" not in step_code:
            app_names = set(re.findall(r'"name"\s*:\s*"([\w]+)"', observation))
            if app_names:
                self._known_apis_cache["_all_app_names"] = app_names

    def _check_api_name_hallucination(self, step_code: str) -> float:
        """Check if any called API (apis.X.Y) has an unknown Y for app X.

        Uses the static APPWORLD_KNOWN_APIS registry (complete, no truncation)
        as primary source; falls back to dynamic _known_apis_cache.
        """
        pure_code = self._extract_python_code_from_markdown(step_code)
        called_apis = re.findall(r"apis\.(\w+)\.(\w+)\s*\(", pure_code)
        if not called_apis:
            return 0.0

        for app_name, api_name in called_apis:
            if app_name in ("api_docs", "supervisor"):
                continue
            if app_name in APPWORLD_KNOWN_APIS:
                known_apis = APPWORLD_KNOWN_APIS[app_name]
            elif app_name in self._known_apis_cache:
                known_apis = self._known_apis_cache[app_name]
            else:
                continue
            if not known_apis:
                continue
            if api_name not in known_apis:
                if api_name in ("login", "logout"):
                    continue
                self._api_name_hallucination_count += 1
                self._api_name_hallucination_step_idxs.append(
                    len(self._step_api_rewards)
                )
                return API_NAME_HALLUCINATION_PENALTY
        return 0.0

    def _check_assign_hardcode_hallucination(
        self, step_code: str, history_observations: List[str], gt_constants: Set[str]
    ) -> float:
        """[v13] Check for hardcoded constants in assignment statements
        (not inside API call arguments). The original _check_constant_hallucination
        only checks constants inside apis.X.Y() calls — missing cases like:
            roommate_emails = {"alice@example.com"}  # from earlier
        """
        pure_code = self._extract_python_code_from_markdown(step_code)
        try:
            tree = ast.parse(pure_code)
        except SyntaxError:
            return 0.0

        # Build the set of constants already checked by _check_constant_hallucination
        api_call_constants: Set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute)
                    and isinstance(func.value, ast.Attribute)
                    and isinstance(func.value.value, ast.Name)
                    and func.value.value.id == "apis"):
                continue
            for arg in list(node.args) + list(node.keywords):
                for sub in ast.walk(arg):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, (str, int, float)):
                        val = str(sub.value).strip()
                        if len(val) > 2:
                            api_call_constants.add(val)

        suspicious_constants: Set[str] = set()
        has_assume_comment = False

        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            for val_node in ast.walk(node.value):
                if isinstance(val_node, ast.Constant) and isinstance(val_node.value, str):
                    val = val_node.value.strip()
                    if len(val) <= 5:
                        continue
                    if val in api_call_constants:
                        continue
                    val_lower = val.lower()
                    # Only flag well-known placeholder names (alice/bob/carol@example.com)
                    # AppWorld uses @example.com for real accounts too
                    if re.search(r"\b(?:alice|bob|carol|john_doe|test_user)@(?:example|test)\.com", val_lower):
                        suspicious_constants.add(val)

        # Scan raw source for "# assume" / "# from earlier" in assignment lines
        for line in pure_code.split("\n"):
            stripped = line.strip()
            if not stripped.startswith("#") and "=" in stripped:
                comment_part = stripped.split("#", 1)[1] if "#" in stripped else ""
                if comment_part:
                    comment_lower = comment_part.lower().strip()
                    if any(re.search(r"\b" + kw + r"\b", comment_lower) for kw in ("assume", "placeholder", "hardcoded", "hard-coded")):
                        has_assume_comment = True

        if not suspicious_constants and not has_assume_comment:
            return 0.0

        # Check if suspicious constants have a source in history
        history_tokens: Set[str] = set()
        for obs in history_observations:
            if not obs:
                continue
            tokens = re.findall(r"[^\s]+", obs.lower())
            history_tokens.update(tokens)
        history_tokens.update(self._init_message_tokens)
        if getattr(self.task, "query", None):
            for t in re.findall(r"[^\s]+", self.task.query.lower()):
                history_tokens.add(t)
        for c in gt_constants:
            if isinstance(c, str):
                history_tokens.add(c.lower())

        for const in suspicious_constants:
            const_clean = const.lower()
            if const_clean in history_tokens:
                continue
            if re.search(r"\b(?:alice|bob|carol|john_doe|test_user)@(?:example|test)\.com", const_clean):
                self._assign_hallucination_count += 1
                return ASSIGN_HALLUCINATION_PENALTY
            # [v13] Exempt format template strings (YYYY-MM-DD, HH:MM:SS, etc.)
            if re.match(r"^[ymdhis]{2,}([-/][ymdhis]{2,})+$", const_clean):
                continue
        return 0.0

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

    # =========================================================================
    # =========================================================================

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

        _hit_gt_union_preview: Set[str] = set()
        for _step_hits in self._step_hit_gt_apis:
            _hit_gt_union_preview.update(_step_hits)
        _expanded_gt_apis_preview: Set[str] = set(self.gt_apis)
        if _expanded_gt_apis_preview:
            _expanded_gt_apis_preview.add("apis.api_docs.show_app_descriptions")
            if self.gt_app_names:
                _expanded_gt_apis_preview.add("apis.api_docs.show_api_descriptions")
                _expanded_gt_apis_preview.add("apis.api_docs.show_api_doc")
        _gt_cov_preview: float = (
            len(_hit_gt_union_preview) / len(_expanded_gt_apis_preview)
            if _expanded_gt_apis_preview else 0.0
        )

        early_completion_punished = False
        if _should_punish_early_complete_task(self, called_complete_task):
            outcome_score = 0.0
            early_completion_punished = True
            response += "\n[Note] complete_task with zero API steps → outcome=0."
        elif called_complete_task and len(self._step_api_rewards) > 0:
            old_reward = self._step_api_rewards[complete_task_step_idx]

            # [v14] Coverage-calibrated complete_task reward.
            _cov = _gt_cov_preview
            _n_api = len(self._step_api_rewards)
            if outcome_score >= 1.0:
                new_reward = 1.0 + 0.3 * max(0.0, _cov - 0.5)
                response += f"\n[Note] complete_task outcome={original_outcome:.2f}>=1.0, cov={_cov:.2f}, bonus +{new_reward:.2f}."
            elif outcome_score >= 0.6:
                new_reward = 0.3 + 0.3 * _cov
                response += f"\n[Note] complete_task outcome={original_outcome:.2f} in [0.6,1.0), cov={_cov:.2f}, reward +{new_reward:.2f}."
            elif outcome_score >= 0.3:
                new_reward = -0.2 + 0.4 * _cov
                response += f"\n[Note] complete_task outcome={original_outcome:.2f} in [0.3,0.6), cov={_cov:.2f}, reward {new_reward:+.2f}."
            else:
                _base = -1.5 if _n_api <= 5 else -1.0
                new_reward = _base * (1.0 - 0.5 * _cov)
                early_completion_punished = True
                response += f"\n[Note] complete_task outcome={original_outcome:.2f}<0.3, cov={_cov:.2f}, steps={_n_api}, penalty {new_reward:.2f} (base {_base} * cov-softened)."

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
                "api_name_hallucination_count": self._api_name_hallucination_count,
                "assign_hallucination_count": self._assign_hallucination_count,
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



from anytool_agent.module.task_manager.rewards.db_diff_utils import compare_critical_diff


def _lenient_gates_enabled() -> bool:
    """Soften synthetic-judge completion/answer hard gates into partial-credit
    penalties. On by default; set AE_LENIENT_GATES=0 to restore legacy hard-zero
    behaviour (used for A18 ablation/control)."""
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
    """Penalize complete_task with no API steps only when step rewards were tracked."""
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
    """Shared outcome + step-process packaging for env / synthetic judges."""
    called_complete_task = False
    for step in trajectory.steps:
        if step.get("role") == "assistant":
            if "complete_task" in str(step.get("content", "")):
                called_complete_task = True
                break

    complete_task_step_idx = (
        calculator._complete_task_step_idx
        if calculator._complete_task_step_idx is not None
        else len(calculator._step_api_rewards) - 1
    )

    _hit_gt_union_preview: Set[str] = set()
    for _step_hits in calculator._step_hit_gt_apis:
        _hit_gt_union_preview.update(_step_hits)
    _expanded_gt_apis_preview: Set[str] = set(calculator.gt_apis)
    if _expanded_gt_apis_preview:
        _expanded_gt_apis_preview.add("apis.api_docs.show_app_descriptions")
        if calculator.gt_app_names:
            _expanded_gt_apis_preview.add("apis.api_docs.show_api_descriptions")
            _expanded_gt_apis_preview.add("apis.api_docs.show_api_doc")
    _gt_cov_preview: float = (
        len(_hit_gt_union_preview) / len(_expanded_gt_apis_preview)
        if _expanded_gt_apis_preview else 0.0
    )

    early_completion_punished = False
    if _should_punish_early_complete_task(calculator, called_complete_task):
        outcome_score = 0.0
        early_completion_punished = True
        response = (response or "") + "\n[Note] complete_task with zero API steps → outcome=0."
    elif called_complete_task and len(calculator._step_api_rewards) > 0:
        old_reward = calculator._step_api_rewards[complete_task_step_idx]
        _cov = _gt_cov_preview
        _n_api = len(calculator._step_api_rewards)
        if outcome_score >= 1.0:
            new_reward = 1.0 + 0.3 * max(0.0, _cov - 0.5)
        elif outcome_score >= 0.6:
            new_reward = 0.3 + 0.3 * _cov
        elif outcome_score >= 0.3:
            new_reward = -0.2 + 0.4 * _cov
        else:
            _base = -1.5 if _n_api <= 5 else -1.0
            new_reward = _base * (1.0 - 0.5 * _cov)
            early_completion_punished = True
        calculator._step_api_rewards[complete_task_step_idx] = new_reward
        calculator.total_process_reward = (
            calculator.total_process_reward - old_reward + new_reward
        )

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
            "api_name_hallucination_count": calculator._api_name_hallucination_count,
            "assign_hallucination_count": calculator._assign_hallucination_count,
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
    """Deterministic env outcome + step-level API process rewards."""

    def calculate_reward(self, trajectory, env, instance_id):
        outcome_score = env.evaluate(instance_id, params={"sparse": True})
        response = f"[api_process_env_judge] env outcome={outcome_score:.3f}"
        return _finalize_env_outcome_reward(
            self, trajectory, instance_id, outcome_score, response
        )


@grader_manager.reg("api_process_env_judge_synthetic")
class APIProcessEnvJudgeSynthetic(APIProcessRewardCalculator):
    """Synthetic tasks: critical_gt_diff DB diff (0/1); else LLM outcome fallback."""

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
            return super().calculate_reward(trajectory, env, instance_id)

        # Vacuous GT without answer → DB diff judge has no signal (always 1.0).
        # Fall back to LLM judge for these tasks.
        is_vacuous = gt_diff.get("is_vacuous_gt", False)
        has_no_critical = not gt_diff.get("critical_changes")
        has_no_answer = gt_diff.get("answer") is None
        if is_vacuous and has_no_critical and has_no_answer:
            return super().calculate_reward(trajectory, env, instance_id)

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
