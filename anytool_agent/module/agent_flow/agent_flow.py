"""
anytool_agent/module/agent_flow/agent_flow.py
Core agent flow implementing the Think-Act-Observe loop.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import time
import os
import json
import threading
from typing import Any, Dict, List, Union, Optional

from loguru import logger
from anytool_agent.client.em_client import EMClient
from anytool_agent.client.env_client import EnvClient
from anytool_agent.module.agent_flow.base_agent_flow import BaseAgentFlow
from anytool_agent.utils.utils import convert_tool_to_user_message
from anytool_agent.schema.trajectory import Reward, Trajectory
from best_logger import register_logger, print_dict, print_listofdict
from anytool_agent.module.context_manager.cmt_linear import Linear_CMT, ExtendedMessage
from anytool_agent.module.context_manager.cmt_linear_think import LinearThinkCMT
from anytool_agent.module.context_manager.cmt_context_clip import SelfContextClipCMT
from anytool_agent.module.agent_flow.reward_calculator import RewardCalculator
from anytool_agent.module.exp_manager.exp_manager import TrajExpConfig, ExperienceWorker

log_generate_lock = threading.Lock()
json_save_lock = threading.Lock()


class AgentFlow(BaseAgentFlow):









    def __init__(self, reward_calculator: Optional[RewardCalculator] = None, **kwargs):
        super().__init__(**kwargs)
        self._reward_calculator = reward_calculator
        self.instruction_template_ids = self.tokenizer.encode("user\n")
        self.response_template_ids = self.tokenizer.encode("assistant\n")
        self.sparse = self.config.actor_rollout_ref.rollout.sparse
        self.cmt: Union[Linear_CMT, LinearThinkCMT] = None
        self.console_debug_mode: bool = self.config.actor_rollout_ref.rollout.debug_llm_io
        self.exp_worker = ExperienceWorker(config=self.config)

        self._step_api_rewards: List[float] = []
        self._step_rep_rewards: List[float] = []
        self._step_fmt_rewards: List[float] = []

    def _reset_step_rewards(self):

        self._step_api_rewards = []
        self._step_rep_rewards = []
        self._step_fmt_rewards = []

    def _save_to_json(self, task_id: str, instance_id: str, rollout_id: str):




        folder_path = os.environ.get("GEN_OUTPUT_DIR", "./tmp")
        file_path = os.path.join(folder_path, "all_trajectories.jsonl")

        if not os.path.exists(folder_path):
            os.makedirs(folder_path, exist_ok=True)

        current_entry = {
            "task_id": task_id,
            "instance_id": instance_id,
            "rollout_id": rollout_id,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "experiment_metadata": {
                "train_mode": self.cmt.metadata.get("task_train_exp_mode", ""),
                "add_exp": self.cmt.metadata.get("add_exp", False),
                "experience_list": self.cmt.metadata.get("experience_list", []),
            },
            "statistics": {
                "generated_token_count": self.cmt.generated_token_cnt,
                "llm_mistakes": self.cmt.llm_output_mistakes,
                "context_status": self.cmt.current_context_status,
            },
            "step_details": {
                "api_rewards": list(self._step_api_rewards),
                "repetition_penalties": list(self._step_rep_rewards),
                "format_penalties": list(self._step_fmt_rewards),
            },
            "reward": {
                "outcome": self.cmt.reward.outcome,
                "success_rate": self.cmt.reward.success_rate,
                "reason": self.cmt.reward.description,
                "madness": self.cmt.reward.madness,
                "step_api_rewards": list(self.cmt.reward.step_api_rewards),
                "step_repetition_rewards": list(self.cmt.reward.step_repetition_rewards),
                "step_format_rewards": list(self.cmt.reward.step_format_rewards),
                "metadata": self.cmt.reward.metadata if self.cmt.reward.metadata else {},
            },
            "trajectory": self.cmt.to_role_content(self.cmt.full_context),
        }

        with json_save_lock:
            try:
                with open(file_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(current_entry, ensure_ascii=False) + "\n")
            except Exception as e:
                logger.error(f"Failed to append trajectory to {file_path}: {e}")

    def execute(
        self,
        context_manager,
        init_messages: List[dict],
        env: EnvClient,
        instance_id: str,
        tmux,
        stop,
        thread_index,
        task_id,
        traj_exp_config,
        data_id: str = "",
        rollout_id: str = "",
        query: str = "",
        ground_truth: str = "",
        **kwargs,
    ) -> Linear_CMT:
        self.cmt = context_manager
        add_nothink = self.config.actor_rollout_ref.rollout.use_qwen3

        self._reset_step_rewards()

        traj_exp_config.query = query
        init_messages, traj_exp_config = self.exp_worker.manage_rollout_context(
            init_messages=init_messages, traj_exp_config=traj_exp_config
        )

        if self._reward_calculator is not None and hasattr(self._reward_calculator, 'set_init_messages'):
            self._reward_calculator.set_init_messages(init_messages)

        self.cmt.metadata.update({
            "task_train_exp_mode": traj_exp_config.train_mode,
            "add_exp": traj_exp_config.add_exp,
            "experience_list": traj_exp_config.experience_list,
        })
        self.cmt.save_init_input(init_messages, add_nothink)

        request_id: str = ""
        err_in_env = False
        enable_gt_process_reward = self.config.actor_rollout_ref.rollout.get(
            "enable_gt_process_reward", False
        )
        can_calculate_process = (
            self._reward_calculator is not None
            and hasattr(self._reward_calculator, 'calculate_step_reward')
        )
        total_env_time = 0.0

        for act_step in range(self.max_steps):
            tmux['step'][thread_index] = act_step
            if (stop is not None) and stop[thread_index]:
                self.cmt.discarded = True
                break

            try:
                step_input_message_arr = self.cmt.prepare_next_llm_context()
            except Exception as e:
                logger.error(f"[AgentFlow] Thread-{thread_index} Step {act_step}: Context preparation failed.")
                raise e

            if not self.cmt.check_context_token_num_safe(step_input_message_arr):
                logger.warning(f"[AgentFlow] Thread-{thread_index}: Token Overflow at step {act_step}. Breaking loop.")
                self.cmt.is_terminated = False
                break

            # --- LLM Call ---
            llm_st = time.time()
            llm_output = self.llm_chat_fn(step_input_message_arr, request_id=request_id)

            if (stop is not None) and stop[thread_index]:
                self.cmt.discarded = True
                break

            self.cmt.save_llm_output(llm_output, input_msg_ref=step_input_message_arr)
            tmux['token'][thread_index] += self.cmt.generated_token_cnt

            step_api_reward = 0.0
            step_repetition_penalty = 0.0
            step_format_penalty = 0.0
            step_total_reward = 0.0

            try:
                action_content = self.cmt.prepare_world_interaction()
                st_time = time.time()
                env_output = env.step(
                    instance_id, {"content": action_content, "role": "assistant"}
                )
                env_dur = time.time() - st_time
                total_env_time += env_dur

                if isinstance(env_output['state'], list):
                    if len(env_output['state']) >= 1:
                        env_output["state"] = env_output["state"][0]
                    else:
                        env_output["state"] = {"content": "", "role": "user"}

                if enable_gt_process_reward and can_calculate_process:
                    observation_content = env_output["state"].get("content", "") if isinstance(env_output["state"], dict) else ""
                    reward_info = self._reward_calculator.calculate_step_reward(
                        action_content,
                        observation=observation_content,
                    )

                    if isinstance(reward_info, (float, int)):
                        step_total_reward = float(reward_info)
                    elif isinstance(reward_info, dict):
                        step_api_reward = float(reward_info.get("api_reward", 0.0))
                        step_repetition_penalty = float(reward_info.get("repetition_penalty", 0.0))
                        step_format_penalty = float(reward_info.get("format_penalty", 0.0))
                        step_total_reward = float(reward_info.get("total_score", 0.0))
                    else:
                        raise TypeError(
                            f"[AgentFlow] Unexpected reward_info type: {type(reward_info)}"
                        )

                    self._step_api_rewards.append(step_api_reward)
                    self._step_rep_rewards.append(step_repetition_penalty)
                    self._step_fmt_rewards.append(step_format_penalty)

                    current_val = env_output.get('reward', 0.0) or 0.0
                    env_output['reward'] = current_val + step_total_reward

                if env_output["state"]["role"] == "tool":
                    env_output["state"] = convert_tool_to_user_message(
                        env_output["state"], self.tokenizer, format="qwen"
                    )

            except Exception as e:
                logger.bind(exception=True).exception(
                    f"[AgentFlow] Thread-{thread_index} Step {act_step} Env Error: {e}"
                )
                err_in_env = True
                env_output = {
                    "reward": 0,
                    "is_terminated": True,
                    "state": {"content": str(e), "role": "user"},
                }

                if enable_gt_process_reward and can_calculate_process:
                    self._step_api_rewards.append(0.0)
                    self._step_rep_rewards.append(0.0)
                    self._step_fmt_rewards.append(0.0)

            state = env_output["state"]
            state.pop('tool_calls', None)

            self.cmt.save_env_output(
                state,
                input_msg_ref=step_input_message_arr,
                add_nothink=add_nothink,
                api_reward=step_api_reward,
                repetition_penalty=step_repetition_penalty,
                format_penalty=step_format_penalty,
            )

            self.cmt.is_terminated = env_output["is_terminated"]
            if self.cmt.is_terminated or err_in_env:
                break

        tmux['step'][thread_index] = -1

        if self._reward_calculator is not None:
            try:
                grader_res = self._reward_calculator.calculate_reward(self.cmt, env, instance_id)
                score = grader_res["score"]
                reason = grader_res.get("reason") or "No reason provided."
            except Exception as e:
                logger.error(f"[AgentFlow] Thread-{thread_index}: Reward calculation failed: {e}")
                score, reason = 0.0, f"Error: {e}"
                grader_res = None
        else:
            try:
                score = env.evaluate(instance_id, params={"sparse": self.sparse})
                reason = "Environment evaluated successfully (legacy mode)."
            except Exception as e:
                score, reason = 0.0, f"Error: {e}"
            grader_res = None

        success_rate = 1.0 if score >= 1 else 0.0

        if grader_res is not None and isinstance(grader_res, dict):
            step_api_list = grader_res.get("step_api_rewards", list(self._step_api_rewards))
            step_rep_list = grader_res.get("step_repetition_rewards", list(self._step_rep_rewards))
            step_fmt_list = grader_res.get("step_format_rewards", list(self._step_fmt_rewards))
        else:
            step_api_list = list(self._step_api_rewards)
            step_rep_list = list(self._step_rep_rewards)
            step_fmt_list = list(self._step_fmt_rewards)

        n_api = len(step_api_list)
        n_rep = len(step_rep_list)
        n_fmt = len(step_fmt_list)
        if not (n_api == n_rep == n_fmt):
            raise AssertionError(
                f"[AgentFlow] Step reward list length mismatch: "
                f"api={n_api}, rep={n_rep}, fmt={n_fmt}. "
                f"Bug in step reward accumulation."
            )

        self.cmt.reward = Reward(
            outcome=score,
            success_rate=success_rate,
            madness=self.cmt.compute_madness(),
            description=reason,
            step_api_rewards=step_api_list,
            step_repetition_rewards=step_rep_list,
            step_format_rewards=step_fmt_list,
        )

        if self.cmt.reward.metadata is None:
            self.cmt.reward.metadata = {}
        if grader_res is not None and isinstance(grader_res, dict):
            calc_meta = grader_res.get("metadata")
            if calc_meta and isinstance(calc_meta, dict):
                self.cmt.reward.metadata.update(calc_meta)
        self.cmt.reward.metadata.update({
            "env_time": total_env_time,
            "metric/api_reward_sum": sum(step_api_list),
            "metric/repetition_penalty_sum": sum(step_rep_list),
            "metric/format_penalty_sum": sum(step_fmt_list),
            "metric/api_call_count": len([r for r in step_api_list if r > 0]),
            "metric/generated_token_count": self.cmt.generated_token_cnt,
            "metric/n_steps": n_api,
        })

        self.cmt.reward = self.cmt.reward_patch(self.cmt.reward)

        try:
            self._save_to_json(task_id, instance_id, rollout_id)
        except Exception as e:
            logger.error(f"[AgentFlow] _save_to_json failed: {e}")

        return self.cmt