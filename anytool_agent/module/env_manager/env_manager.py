"""
anytool_agent/module/env_manager/env_manager.py
Parallel environment manager for multi-task rollout collection.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import copy
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from typing import Dict, List, Literal, Tuple

import numpy as np
import torch
import random
import os
from loguru import logger
from omegaconf import DictConfig
from tensordict import TensorDict
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from verl import DataProto
from verl.utils.torch_functional import pad_sequence_to_length

os.environ.setdefault("AE_API_STREAM", "1")
os.environ.setdefault("DASHSCOPE_INLINE_REASONING", "1")

from anytool_agent.module.agent_flow.agent_flow import AgentFlow
from anytool_agent.module.agent_flow.base_agent_flow import BaseAgentFlow
from anytool_agent.module.env_manager.env_worker import EnvWorker
from anytool_agent.module.trainer.ae_async_llm_server_manager import BaAsyncLLMServerManager
from anytool_agent.module.task_manager.rewards import grader_manager  # noqa: F401
from anytool_agent.schema.task import Task
from anytool_agent.schema.trajectory import Trajectory, Sample, Reward
from anytool_agent.utils.step_parser import parse_response_ids_to_steps
from best_logger import register_logger
from anytool_agent.module.exp_manager.exp_manager import TaskExpConfig, TrajExpConfig


def init_logger(experiment_name):

    if 'BEST_LOGGER_INIT' in os.environ:
        return
    os.environ['BEST_LOGGER_INIT'] = '1'
    os.environ['BEST_LOGGER_WEB_SERVICE_URL'] = "http://127.0.0.1:8181/"
    from datetime import datetime
    final_log_path = os.path.join(
        "experiments", experiment_name, "trace_rollout",
        datetime.now().strftime("%Y_%m_%d_%H_%M"),
    )
    non_console_mods = ["conversation", "rollout", "token_clip", "bad_case", "env_clip"]
    register_logger(
        mods=["evaluation", "exception"],
        non_console_mods=non_console_mods,
        auto_clean_mods=[],
        base_log_path=final_log_path,
        debug=False,
    )
    print('Run `best_logger_go` and click the url to inspect rollout logs. Continue in 5 seconds')
    time.sleep(2.5)


def reward_to_dict(reward: Reward) -> Dict:









    if reward is None:
        return {
            "outcome": 0.0,
            "score": 0.0,
            "success_rate": 0.0,
            "madness": 0.0,
            "step_api_rewards": [],
            "step_repetition_rewards": [],
            "step_format_rewards": [],
            "description": "",
            "metadata": {},
        }

    return {
        "outcome": float(reward.outcome),
        "step_api_rewards": list(reward.step_api_rewards),
        "step_repetition_rewards": list(reward.step_repetition_rewards),
        "step_format_rewards": list(reward.step_format_rewards),
        "score": float(reward.outcome),
        "success_rate": float(reward.success_rate),
        "madness": float(reward.madness),
        "description": str(reward.description),
        "metadata": dict(reward.metadata) if reward.metadata else {},
    }


class ParallelEnvManager(object):


    def __init__(
        self,
        config: DictConfig,
        async_rollout_manager: BaAsyncLLMServerManager,
        max_parallel: int,
        max_llm_retries: int = 3,
        max_task_retries: int = 6,
        **kwargs,
    ):
        init_logger(experiment_name=config.trainer.experiment_name)
        super().__init__(**kwargs)

        self.config: DictConfig = config
        self.async_rollout_manager: BaAsyncLLMServerManager = async_rollout_manager
        self.max_parallel: int = max_parallel
        self.max_llm_retries: int = max_llm_retries
        self.max_task_retries: int = max_task_retries

        self.rollout_n = config.actor_rollout_ref.rollout.n
        self.rollout_config = config.actor_rollout_ref.rollout

        self.llm_mode = os.getenv("AE_LLM_MODE", "local").lower()
        if self.llm_mode == "api":
            from anytool_agent.client.llm_client import DashScopeClient
            _api_model = os.getenv("AE_API_MODEL_NAME", "qwen3.7-max")
            self._api_llm_client = DashScopeClient(model_name=_api_model)
            from verl.utils.tokenizer import hf_tokenizer
            _model_path = config.actor_rollout_ref.model.path
            self.tokenizer = hf_tokenizer(_model_path)
            self.pad_token_id = self.tokenizer.pad_token_id
            self.model_name = self._api_llm_client.model_name
            logger.info(
                f"[EnvManager] API mode: model={self.model_name} tokenizer_path={_model_path} "
                f"(local actor placeholder; rollout uses the DashScope API) "
                f"[stream_dbg] _use_stream=True AE_API_STREAM={os.environ.get('AE_API_STREAM')} "
                f"INLINE={os.environ.get('DASHSCOPE_INLINE_REASONING')}"
            )
        else:
            self._api_llm_client = None
            self.model_name = self.async_rollout_manager.chat_scheduler.model_name
            self.tokenizer = self.async_rollout_manager.chat_scheduler.completion_callback.tokenizer
            self.pad_token_id = self.tokenizer.pad_token_id
        self.current_token = 0
        self.current_token_count_time = time.time()
        self.last_progress_print_time = time.time()
        self.progress_print_interval = 120

    def get_llm_chat_fn(self, sampling_params: dict = None) -> callable:


        if self.llm_mode == "api" and self._api_llm_client is not None:
            def llm_chat_api(messages, custom_sampling_params=None, request_id=None):
                sp = {}
                if sampling_params:
                    sp.update(sampling_params)
                if custom_sampling_params:
                    sp.update(custom_sampling_params)
                _chat_sp = {}
                for k, v in sp.items():
                    if k in ("temperature", "top_p", "max_tokens"):
                        _chat_sp[k] = v
                    elif k == "top_k":
                        if isinstance(v, int) and v >= 0:
                            _chat_sp[k] = v
                    elif k == "max_completion_tokens":
                        _chat_sp["max_tokens"] = v
                if "max_tokens" not in _chat_sp:
                    _chat_sp["max_tokens"] = 16384
                input_messages = copy.deepcopy(messages)
                _api_max_retries = max(self.max_llm_retries, 8)
                _use_stream = True
                for i in range(_api_max_retries):
                    try:
                        if _use_stream:
                            text = "".join(self._api_llm_client.chat_stream_with_retry(
                                input_messages, sampling_params=_chat_sp))
                        else:
                            text = self._api_llm_client.chat(input_messages, sampling_params=_chat_sp)
                        if not isinstance(text, str):
                            text = str(text) if text is not None else ""
                        return {"role": "assistant", "content": text}
                    except Exception as e:
                        _wait = min(2 ** i, 30.0)
                        logger.warning(f"[EnvManager API] llm_chat retry {i}/{_api_max_retries}: {str(e)[:80]} (wait {_wait:.0f}s)")
                        time.sleep(_wait)
                logger.error(f"[EnvManager API] llm_chat failed after {_api_max_retries} retries (request_id={request_id})")
                return {"role": "assistant", "content": ""}
            return llm_chat_api

        def llm_chat(messages, custom_sampling_params=None, request_id=None):
            updated_sampling_params = {}
            if sampling_params:
                updated_sampling_params.update(sampling_params)
            if custom_sampling_params:
                updated_sampling_params.update(custom_sampling_params)
            updated_sampling_params.update({"logprobs": 1, "return_tokens_as_token_ids": True})

            input_messages = copy.deepcopy(messages)
            for i in range(self.max_llm_retries):
                try:
                    self.async_rollout_manager.submit_chat_completions(
                        messages=input_messages,
                        sampling_params=updated_sampling_params,
                        request_id=request_id,
                    )
                    return input_messages[-1]
                except Exception as e:
                    logger.exception(f"rollout_server.{i} error: {e.args}")
                    time.sleep(i + 1)

            raise RuntimeError(f"llm_chat failed after {self.max_llm_retries} retries")

        def llm_chat_remote(messages, custom_sampling_params=None, request_id=None):
            updated_sampling_params = {}
            if sampling_params:
                updated_sampling_params.update(sampling_params)
            if custom_sampling_params:
                updated_sampling_params.update(custom_sampling_params)
            updated_sampling_params.update({"logprobs": 1, "return_tokens_as_token_ids": True})
            input_messages = copy.deepcopy(messages)
            for i in range(self.max_llm_retries):
                try:
                    output_message = self.async_rollout_manager.submit_chat_completions(
                        messages=input_messages,
                        sampling_params=updated_sampling_params,
                        request_id=request_id,
                    )
                    return output_message[-1]
                except Exception as e:
                    logger.exception(f"rollout_server.{i} error: {e.args}")
                    time.sleep(2 ** i)

            raise RuntimeError(f"llm_chat_remote failed after {self.max_llm_retries} retries")

        if self.llm_mode == "remote":
            return llm_chat_remote
        else:
            return llm_chat

    def step_status_printer(self, tmux):

        current_time = time.time()

        if current_time - self.last_progress_print_time < self.progress_print_interval:
            return

        self.last_progress_print_time = current_time

        step_counter = {}
        current_token = sum(tmux['token'])
        current_time = time.time()
        delta_token = current_token - self.current_token
        delta_time = current_time - self.current_token_count_time
        self.current_token = current_token
        self.current_token_count_time = current_time
        token_gen_per_sec_str = f"{delta_token/delta_time:.2f} tokens/s" if delta_time > 0 else "N/A"

        for step in tmux['step']:
            if step == -1:
                step_counter[(-1, 'terminated')] = step_counter.get((-1, 'terminated'), 0) + 1
                continue
            else:
                start = (step // 5) * 5
                end = start + 5
                step_counter[(start, end)] = step_counter.get((start, end), 0) + 1

        step_counter = dict(sorted(step_counter.items(), key=lambda x: x[0][0]))

        print_buf = []
        for (start, end), count in step_counter.items():
            if start != -1:
                print_buf += [f"[{start}-{end}]:{count} threads"]
        for (start, end), count in step_counter.items():
            if start == -1:
                print_buf += [f"[finished]:{count} threads"]

        print(f"Rollout progress ({token_gen_per_sec_str}): " + "  //  ".join(print_buf))

    def rollout_env_worker(
        self,
        task: Task,
        traj_exp_config: TrajExpConfig,
        data_id: str,
        rollout_id: str,
        mode: Literal["sample", "validate"],
        thread_index: int,
        tmux: dict,
        stop: list,
        **kwargs,
    ) -> Trajectory:

        task = copy.deepcopy(task)
        max_retry = self.max_task_retries
        for retry in range(max_retry):
            try:
                sampling_params = dict(
                    n=1,
                    max_completion_tokens=self.rollout_config.response_length,
                    temperature=self.rollout_config.temperature,
                    top_p=self.rollout_config.top_p,
                )

                if mode == "validate":
                    sampling_params["temperature"] = self.rollout_config.val_kwargs.temperature
                    sampling_params["top_k"] = self.rollout_config.val_kwargs.top_k
                    sampling_params["top_p"] = self.rollout_config.val_kwargs.top_p

                llm_chat_fn = self.get_llm_chat_fn(sampling_params)

                reward_caculator = grader_manager.get_calculator(task.evaluator, task=task)

                agent_flow: BaseAgentFlow = AgentFlow(
                    reward_calculator=reward_caculator,
                    llm_chat_fn=llm_chat_fn,
                    tokenizer=self.tokenizer,
                    config=self.config,
                    **kwargs,
                )

                env_worker = EnvWorker(
                    task=task, thread_index=thread_index,
                    config=self.config, tokenizer=self.tokenizer,
                )

                trajectory: Trajectory = env_worker.execute(
                    data_id=data_id,
                    rollout_id=rollout_id,
                    traj_exp_config=traj_exp_config,
                    agent_flow=agent_flow,
                    tmux=tmux,
                    stop=stop,
                )

                return trajectory

            except Exception as e:
                if retry < max_retry - 1:
                    logger.bind(exception=True).exception(
                        f"rollout_env_worker error: {e.args}, retrying {retry + 1}/{max_retry}"
                    )
                    time.sleep(2 ** retry)
                else:
                    logger.bind(exception=True).exception(
                        f"rollout_env_worker failed after {max_retry} retries: {e.args}"
                    )
                    raise e

    def rollout(
        self,
        tasks: List[Task],
        task_exp_configs: List[TaskExpConfig],
        mode: Literal["sample", "validate"],
        epoch: str,
    ) -> List[Trajectory]:

        traj_cmt_array = []
        rollout_n = self.rollout_config.val_kwargs.n if mode == "validate" else self.rollout_n

        future_to_params: Dict[Future, Tuple] = {}
        retry_counts: Dict[int, int] = {}
        MAX_RESUBMIT = 3

        tmux = {
            'step': [0 for _ in range(len(tasks) * rollout_n)],
            'token': [0 for _ in range(len(tasks) * rollout_n)],
        }
        stop = [False for _ in range(len(tasks) * rollout_n)]

        with ThreadPoolExecutor(max_workers=self.max_parallel) as executor:
            for data_id, (task, task_exp_config) in enumerate(zip(tasks, task_exp_configs)):
                for rollout_id in range(rollout_n):
                    thread_index = data_id * rollout_n + rollout_id
                    add_exp = task_exp_config.add_exp[rollout_id]
                    train_mode = task_exp_config.train_mode

                    traj_exp_config = TrajExpConfig(
                        add_exp=add_exp,
                        train_mode=train_mode,
                        task_id=task.task_id,
                        data_id=data_id,
                        rollout_id=rollout_id,
                        mode=mode,
                    )

                    params = (task, traj_exp_config, str(data_id), str(rollout_id), mode, thread_index, tmux, stop)
                    future = executor.submit(self.rollout_env_worker, *params)
                    future_to_params[future] = params
                    retry_counts[thread_index] = 0

            total_rollouts = len(future_to_params)
            # pbar = tqdm(total=total_rollouts, desc=f"Epoch {epoch}: Collecting rollouts")
            pbar = None  # Progress bar disabled

            while future_to_params:
                for future in as_completed(future_to_params):
                    params = future_to_params.pop(future)
                    task_id_info = f"{params[2]}-{params[3]}"
                    thread_index = params[5]

                    self.step_status_printer(tmux)

                    try:
                        result = future.result()

                        if 'error' in result.metadata:
                            error_msg = result.metadata['error']
                            retry_counts[thread_index] += 1
                            if retry_counts[thread_index] > MAX_RESUBMIT:
                                logger.error(
                                    f"Task {task_id_info} exceeded max resubmits ({MAX_RESUBMIT}), "
                                    f"giving up. Last error: {error_msg}"
                                )
                                traj_cmt_array.append(result)
                                if pbar:
                                    pbar.update(1)
                                continue

                            logger.warning(
                                f"Task {task_id_info} failed with metadata error: {error_msg}. "
                                f"Resubmit {retry_counts[thread_index]}/{MAX_RESUBMIT}"
                            )
                            time.sleep(30)
                            for k in tmux:
                                tmux[k][thread_index] = 0
                            stop[thread_index] = False

                            new_future = executor.submit(self.rollout_env_worker, *params)
                            future_to_params[new_future] = params
                            continue

                        traj_cmt_array.append(result)
                        if pbar:
                            pbar.update(1)

                    except Exception as e:
                        retry_counts[thread_index] += 1
                        if retry_counts[thread_index] > MAX_RESUBMIT:
                            logger.error(
                                f"Task {task_id_info} exceeded max resubmits ({MAX_RESUBMIT}) "
                                f"after exception: {e}. Giving up."
                            )
                            dummy = Trajectory(
                                data_id=str(params[2]),
                                rollout_id=str(params[3]),
                                steps=[],
                                is_terminated=True,
                                reward=Reward(outcome=0.0, success_rate=0.0),
                                metadata={"error": str(e), "dummy": True},
                            )
                            dummy.current_batch_success_rate = -1.0
                            traj_cmt_array.append(dummy)
                            if pbar:
                                pbar.update(1)
                            continue

                        logger.error(
                            f"Task {task_id_info} raised an exception: {e}. "
                            f"Resubmit {retry_counts[thread_index]}/{MAX_RESUBMIT}"
                        )
                        for k in tmux:
                            tmux[k][thread_index] = 0
                        stop[thread_index] = False

                        new_future = executor.submit(self.rollout_env_worker, *params)
                        future_to_params[new_future] = params
            if pbar:
                pbar.close()

        if traj_cmt_array:
            task_success_rate = np.mean([cmt.reward.success_rate for cmt in traj_cmt_array if cmt.reward is not None])
            for cmt in traj_cmt_array:
                cmt.current_batch_success_rate = float(task_success_rate)

        traj_cmt_array = sorted(traj_cmt_array, key=lambda x: (int(x.data_id), int(x.rollout_id)))
        return traj_cmt_array

    def to_dataproto(self, cmt_array) -> DataProto:

        samples = self.trajectories_to_samples(cmt_array)
        dataproto = self.samples_to_dataproto(samples)
        return dataproto

    def get_extra(self, cmt):
        return {
            "add_exp": cmt.metadata.get("add_exp", None),
            "task_train_expmode": cmt.metadata.get("task_train_exp_mode", None),
            "experience_list": cmt.metadata.get("experience_list", []),
        }

    def trajectories_to_samples(self, cmt_array: List) -> List[Sample]:






        sample_arr_final = []
        for cmt in cmt_array:
            if cmt.metadata and cmt.metadata.get("dummy"):
                continue
            extras = self.get_extra(cmt)
            sample_arr = cmt.group_tokenize()

            full_reward_dict = reward_to_dict(cmt.reward)

            for sample in sample_arr:
                sample.extras = extras

                if sample.reward_scores is None:
                    sample.reward_scores = dict(full_reward_dict)
                else:
                    merged = dict(full_reward_dict)
                    merged.update(sample.reward_scores)
                    merged["outcome"] = full_reward_dict["outcome"]
                    merged["step_api_rewards"] = full_reward_dict["step_api_rewards"]
                    merged["step_repetition_rewards"] = full_reward_dict["step_repetition_rewards"]
                    merged["step_format_rewards"] = full_reward_dict["step_format_rewards"]
                    sample.reward_scores = merged

            sample_arr_final += sample_arr

        world_size = self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes
        remainder = len(sample_arr_final) % world_size
        if remainder != 0:
            remove_indices = random.sample(range(len(sample_arr_final)), remainder)
            remove_indices.sort(reverse=True)
            for idx in remove_indices:
                sample_arr_final.pop(idx)

        return sample_arr_final

    def samples_to_dataproto(self, samples: List[Sample]) -> DataProto:

        step_ids_list = []
        steps_texts_list = []
        prompt_ids, response_ids = [], []
        prompt_attention_mask, response_attention_mask = [], []
        prompt_position_ids, response_position_ids = [], []
        prompt_loss_mask, response_loss_mask = [], []
        prompt_exp_mask_list, response_exp_mask_list = [], []
        messages = []
        reward_scores = []
        task_ids = []
        rollout_ids = []
        extras = []

        for sample in samples:
            assert (
                len(sample.input_ids) == len(sample.attention_mask)
                == len(sample.position_ids) == len(sample.loss_mask)
            ), (
                f"Sample {sample.request_id} has mismatched lengths: "
                f"{len(sample.input_ids)=}, {len(sample.attention_mask)=}, "
                f"{len(sample.position_ids)=}, {len(sample.loss_mask)=}"
            )

            task_ids.append(sample.task_id)
            rollout_ids.append(sample.rollout_id)

            if len(sample.prompt_ids) > self.config.data.max_prompt_length:
                raise RuntimeError(
                    f"Sample task_id={sample.task_id} rollout_id={sample.rollout_id}: "
                    f"prompt_ids length {len(sample.prompt_ids)} > "
                    f"max_prompt_length {self.config.data.max_prompt_length}"
                )

            if len(sample.response_ids) > self.config.data.max_response_length:
                logger.warning(
                    f"Sample task_id={sample.task_id} rollout_id={sample.rollout_id}: "
                    f"response_ids length {len(sample.response_ids)} > "
                    f"max_response_length {self.config.data.max_response_length}"
                )
                raise RuntimeError(
                    f"Sample task_id={sample.task_id} rollout_id={sample.rollout_id}: "
                    f"response_ids length {len(sample.response_ids)} exceeds limit"
                )

            resp_ids = sample.response_ids
            parse_result = parse_response_ids_to_steps(resp_ids, self.tokenizer)

            step_ids_list.append(torch.tensor(parse_result.step_ids, dtype=torch.long))
            steps_texts_list.append([
                {"action": s["action_text"], "observation": s["observation_text"]}
                for s in parse_result.steps
            ])

            assert len(sample.prompt_ids) != 0
            assert len(sample.response_ids) != 0
            prompt_ids.append(torch.tensor(sample.prompt_ids, dtype=torch.int))
            response_ids.append(torch.tensor(sample.response_ids, dtype=torch.int))

            prompt_attention_mask.append(torch.tensor(sample.prompt_attention_mask, dtype=torch.int))
            response_attention_mask.append(torch.tensor(sample.response_attention_mask, dtype=torch.int))

            prompt_position_ids.append(torch.tensor(sample.prompt_position_ids, dtype=torch.int))
            response_position_ids.append(torch.tensor(sample.response_position_ids, dtype=torch.int))

            prompt_loss_mask.append(torch.tensor(sample.prompt_loss_mask, dtype=torch.int))
            response_loss_mask.append(torch.tensor(sample.response_loss_mask, dtype=torch.int))

            messages.append({"messages": sample.messages})
            reward_scores.append(sample.reward_scores)
            extras.append(sample.extras)

            # exp_mask
            if (sample.extras.get("add_exp", False)
                    and sample.extras.get("task_train_expmode", None) == "discard"):
                prompt_exp_mask_list.append(torch.ones(len(sample.prompt_loss_mask), dtype=torch.int))
                response_exp_mask_list.append(torch.ones(len(sample.response_loss_mask), dtype=torch.int))
            else:
                prompt_exp_mask_list.append(torch.zeros(len(sample.prompt_loss_mask), dtype=torch.int))
                response_exp_mask_list.append(torch.zeros(len(sample.response_loss_mask), dtype=torch.int))

        max_prompt_length_this_batch = max([p.shape[-1] for p in prompt_ids])
        assert max_prompt_length_this_batch <= self.config.data.max_prompt_length
        max_response_length_this_batch = max([p.shape[-1] for p in response_ids])
        assert max_response_length_this_batch <= self.config.data.max_response_length

        step_ids_pad = pad_sequence(step_ids_list, batch_first=True, padding_value=-1)
        step_ids_pad = pad_sequence_to_length(
            step_ids_pad, self.config.data.max_response_length, -1
        )

        prompt_ids = pad_sequence(prompt_ids, batch_first=True, padding_value=self.pad_token_id, padding_side="left")
        prompt_attention_mask = pad_sequence(prompt_attention_mask, batch_first=True, padding_value=0, padding_side="left")
        prompt_position_ids = pad_sequence(prompt_position_ids, batch_first=True, padding_value=0, padding_side="left")
        prompt_loss_mask = pad_sequence(prompt_loss_mask, batch_first=True, padding_value=0, padding_side="left")
        prompt_exp_mask_list = pad_sequence(prompt_exp_mask_list, batch_first=True, padding_value=0, padding_side="left")

        prompt_ids = pad_sequence_to_length(prompt_ids, max_prompt_length_this_batch, self.pad_token_id, left_pad=True)
        prompt_attention_mask = pad_sequence_to_length(prompt_attention_mask, max_prompt_length_this_batch, 0, left_pad=True)
        prompt_position_ids = pad_sequence_to_length(prompt_position_ids, max_prompt_length_this_batch, 0, left_pad=True)
        prompt_loss_mask = pad_sequence_to_length(prompt_loss_mask, max_prompt_length_this_batch, 0, left_pad=True)
        prompt_exp_mask_list = pad_sequence_to_length(prompt_exp_mask_list, max_prompt_length_this_batch, 0, left_pad=True)

        response_ids = pad_sequence(response_ids, batch_first=True, padding_value=self.pad_token_id)
        response_attention_mask = pad_sequence(response_attention_mask, batch_first=True, padding_value=0)
        response_loss_mask = pad_sequence(response_loss_mask, batch_first=True, padding_value=0)
        response_exp_mask_list = pad_sequence(response_exp_mask_list, batch_first=True, padding_value=0)

        response_ids = pad_sequence_to_length(response_ids, max_response_length_this_batch, self.pad_token_id)
        response_attention_mask = pad_sequence_to_length(response_attention_mask, max_response_length_this_batch, 0)
        response_loss_mask = pad_sequence_to_length(response_loss_mask, max_response_length_this_batch, 0)
        response_exp_mask_list = pad_sequence_to_length(response_exp_mask_list, max_response_length_this_batch, 0)

        delta_position_id = torch.arange(1, response_ids.size(1) + 1, device=response_ids.device).unsqueeze(0).repeat(len(samples), 1)
        response_position_ids = prompt_position_ids[:, -1:] + delta_position_id

        input_ids = torch.cat((prompt_ids, response_ids), dim=-1)
        attention_mask = torch.cat((prompt_attention_mask, response_attention_mask), dim=-1)
        position_ids = torch.cat((prompt_position_ids, response_position_ids), dim=-1)
        loss_mask = torch.cat((prompt_loss_mask, response_loss_mask), dim=-1)
        exp_mask = torch.cat((prompt_exp_mask_list, response_exp_mask_list), dim=-1)

        # group_ids
        try:
            group_ids = torch.tensor([int(s.data_id) for s in samples], dtype=torch.long)
        except (ValueError, TypeError) as e:
            raise ValueError(
                f"Failed to convert sample.data_id to int. data_ids: "
                f"{[s.data_id for s in samples[:5]]}. Error: {e}"
            )

        assert exp_mask.shape == loss_mask.shape, f"Shape mismatch: {exp_mask.shape} vs {loss_mask.shape}"

        batch = TensorDict(
            {
                "prompts": prompt_ids,
                "responses": response_ids,
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "loss_mask": loss_mask,
                "exp_mask": exp_mask,
                "step_ids": step_ids_pad,
                "group_ids": group_ids,
            },
            batch_size=len(samples),
        )

        return DataProto(
            batch=batch,
            non_tensor_batch={
                "task_ids": np.array(task_ids),
                "rollout_ids": np.array(rollout_ids),
                "messages": np.array(messages),
                "reward_scores": np.array(reward_scores),
                "extras": np.array(extras),
                "steps": np.array(steps_texts_list, dtype=object),
            },
        )