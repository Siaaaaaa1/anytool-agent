"""
anytool_agent/module/env_manager/env_worker.py
Single-task environment worker managing the full task lifecycle.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from typing import Optional, List, Dict, Any
import os
import uuid
import traceback

from omegaconf import DictConfig
from loguru import logger
from anytool_agent.client.env_client import EnvClient
from anytool_agent.module.agent_flow.base_agent_flow import BaseAgentFlow
from anytool_agent.schema.task import Task
from anytool_agent.schema.trajectory import Trajectory
from anytool_agent.module.context_manager.cmt_linear import Linear_CMT, ExtendedMessage
from anytool_agent.module.context_manager.cmt_linear_think import LinearThinkCMT
from anytool_agent.module.context_manager.cmt_context_clip import SelfContextClipCMT
from anytool_agent.module.exp_manager.exp_manager import TrajExpConfig


class EnvWorker(object):





    def __init__(self, task: Task, instance_id: str = None, thread_index: int = None, tokenizer=None,
                 config: DictConfig = None):











        self.config = config
        self.env = EnvClient(base_url=config.env_service.env_url)  
        
        self.is_open_query = task.open_query 
        
        self.task = task
        self.env_type: str = task.env_type
        self.task_id: str = task.task_id
        
        self.instance_id: str = instance_id if instance_id is not None else uuid.uuid4().hex  
        self.thread_index: int = thread_index
        self.tokenizer = tokenizer

    def execute(self, data_id: str, rollout_id: str, traj_exp_config: TrajExpConfig, agent_flow: BaseAgentFlow, tmux:dict, stop:list[bool], system_prompt: Optional[str] = None, **kwargs) -> Trajectory:

















        try:
            max_retries = 5
            for attempt in range(max_retries):
                try:
                    init_response = self.env.create_instance(env_type=self.env_type,
                                                            task_id=self.task_id,
                                                            instance_id=self.instance_id,
                                                            params={'is_open_query': self.is_open_query})
                    break
                except Exception as create_error:
                    if attempt == max_retries - 1:
                        raise create_error
                    else:
                        logger.warning(f"Attempt {attempt + 1} to create instance failed for task {self.task_id}. Retrying in {2**(attempt)} seconds...")
                        import time
                        time.sleep(2**(attempt))

            init_messages: list[dict] = init_response["state"]

            assert isinstance(init_messages, list) and len(init_messages)==2, "init_messages must be list and its length must be 2"

            if self.task.query is not None:
                assert init_messages[-1]["role"] == "user", "the latest message from environment must be user query"
                init_messages[-1]["content"] = self.task.query
            else:
                self.task.query = init_messages[-1]["content"]

            _ae_directive = os.environ.get("AE_THINK_DIRECTIVE", "").strip()
            if _ae_directive and init_messages and init_messages[0].get("role") == "system":
                init_messages[0] = dict(init_messages[0])
                sys_content = str(init_messages[0].get("content", ""))
                try:
                    from anytool_agent.module.task_manager._bfcl_directives import normalize_bfcl_system_think_prompt
                    sys_content = normalize_bfcl_system_think_prompt(sys_content)
                except ImportError:
                    pass
                if "Reasoning requirement" not in sys_content:
                    sys_content = sys_content + _ae_directive
                init_messages[0]["content"] = sys_content

            if system_prompt is not None:
                assert self.task.query is not None
                system_prompt = system_prompt.replace('[USER_QUESTION]', self.task.query)
                init_messages.insert(1, {"role": "user", "content": system_prompt})
                init_messages.pop()

            if self.config.actor_rollout_ref.rollout.context_template == "linear":
                traj_cmt: Linear_CMT = Linear_CMT(self.config, self.tokenizer)
            elif self.config.actor_rollout_ref.rollout.context_template == "linear_think":
                traj_cmt: LinearThinkCMT = LinearThinkCMT(self.config, self.tokenizer)
            elif self.config.actor_rollout_ref.rollout.context_template == "context_selfclip":
                traj_cmt: SelfContextClipCMT = SelfContextClipCMT(self.config, self.tokenizer, self.llm_chat_fn)
            else:
                raise ValueError(f"Unsupported context template: {self.config.actor_rollout_ref.rollout.context_template}")

            traj_cmt.data_id = data_id
            traj_cmt.rollout_id = rollout_id
            traj_cmt.task_id = self.task_id
            traj_cmt.instance_id = self.instance_id
            # traj_cmt.task_train_exp_mode = self.task.metadata.get("task_train_exp_mode")
            assert self.task.query is not None
            traj_cmt.query = self.task.query

            # traj_exp_config.query=self.task.query
            # init_messages, traj_exp_config = self.exp_worker.manage_rollout_context(...)

            traj_cmt: Trajectory = agent_flow.execute(
                context_manager=traj_cmt,
                init_messages=init_messages,
                env=self.env,
                instance_id=self.instance_id,
                tmux=tmux,
                stop=stop,
                thread_index=self.thread_index,
                task_id=self.task_id,
                traj_exp_config=traj_exp_config,
                data_id=data_id,
                rollout_id=rollout_id,
                query=self.task.query,
                ground_truth=self.task.ground_truth,
                **kwargs
            )

            if kwargs.get("extract_db_diff", False):
                try:
                    db_diff = self.env.compute_db_diff(self.instance_id)
                    if db_diff and not db_diff.get("error"):
                        traj_cmt._db_diff = db_diff
                except Exception as diff_err:
                    logger.warning(f"[EnvWorker] compute_db_diff failed: {diff_err}")

            self.env.release_instance(self.instance_id)

        except Exception as e:
            try:
                self.env.release_instance(self.instance_id)
            except Exception as release_error:
                logger.error(f"Failed to release instance {self.instance_id} after error: {release_error}")
            logger.error(
                f"EnvWorker execution failed for task={self.task_id}, "
                f"env_type={self.env_type}, instance={self.instance_id}: {repr(e)}\n"
                f"{traceback.format_exc()}"
            )
            raise RuntimeError(
                f"EnvWorker execution failed for task={self.task_id}, "
                f"env_type={self.env_type}: {type(e).__name__}: {e}"
            ) from e

        return traj_cmt