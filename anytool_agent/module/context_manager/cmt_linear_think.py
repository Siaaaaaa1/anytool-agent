"""
anytool_agent/module/context_manager/cmt_linear_think.py
Linear context manager with chain-of-thought support.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import torch
import copy
from typing import List
from anytool_agent.schema.trajectory import Sample
from best_logger import print_dict, print_listofdict
from anytool_agent.module.context_manager.cmt_linear import ExtendedMessage, Linear_CMT
from anytool_agent.module.context_manager.cmt_linear import find_sublist_indices, replace_token_ids
from best_logger import register_logger, print_dict, print_nested, NestedJsonItem, SeqItem
from textwrap import dedent

class LinearThinkCMT(Linear_CMT):


















    def __init__(self, config, tokenizer):







        super().__init__(config, tokenizer)
        self.config = config
        self.tokenizer = tokenizer
        self.full_context: List[ExtendedMessage] = []
        self.current_context_status = ""
        max_response_length = self.config.actor_rollout_ref.rollout.response_length
        max_model_len: int = self.config.actor_rollout_ref.rollout.max_model_len

        assert self.config.data.max_response_length < self.config.data.max_prompt_length, "think linear template requires a big max_prompt_length"

        self.max_seq_length: int = max_model_len - max_response_length
        assert self.max_seq_length <= self.config.data.max_prompt_length, "max_seq_length should be less than or equal to max_prompt_length"


        self.max_env_output_length: int = self.config.actor_rollout_ref.rollout.max_env_len
        self.blackout_token_combo = tokenizer.encode("<|im_start|>assistant\n")

        self.terminal_rewards_dict = {}
        self.latest_llm_interaction_socket: List[ExtendedMessage] = None
        self.grouped_steps: List[List[ExtendedMessage]] = []

        self.discarded = False
        self.is_terminated = False
        self.reward = None
        self.context_time_cost = 0
        
        self.force_think = config.actor_rollout_ref.rollout.force_think
        self.env_feedin_preference = config.env_service.env_feedin_preference
        
        if not self.force_think:
            self.think_hint: str = "\n\nThink about the next step before answering. Your thought (<thinking>...</thinking>) should be as short and concise as possible."
        else:
            if self.env_feedin_preference == "box":
                force_think_prompt = dedent("""
                    Additional requirements: Think before action! You must think step by step before your next action, and you must use <thinking>...</thinking> to wrap your thinking process before finally produce your answer with \\box{}.
                    For example:
                    <thinking>...your thinking process...</thinking>
                    \\box{...your final answer...}
                """)
            elif self.env_feedin_preference == "code":
                force_think_prompt = dedent("""
                    Additional requirements: Think before action! You must think step by step before your next action, and you must use <thinking>...</thinking> to wrap your thinking process before finally produce the next-step action.
                    For example:
                    <thinking>...your thinking process...</thinking>
                    ```python
                    # your action here
                    ```
                """)
            else:
                raise ValueError(f"Unsupported env_feedin_preference: {self.env_feedin_preference}")
            self.think_hint: str = force_think_prompt

    def _get_seq_length(self, messages: List[dict]) -> int:









        prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return len(self.tokenizer(prompt_text, return_tensors="pt", padding=False)["input_ids"][0])


    def check_context_token_num_safe(self, messages: List[dict]) -> bool:









        return self._get_seq_length(messages) < self.max_seq_length


    @property
    def steps(self):






        return self.prepare_previous_context(mod='future')


    def prepare_next_llm_context(self):
























        import re as _re
        self.latest_llm_interaction_socket = []
        self.latest_llm_interaction_socket = self.filter_context_via_authors(["initialization", "llm", "env"])

        for index, ext_msg in enumerate(list(self.latest_llm_interaction_socket)):
            is_last = (index == len(self.latest_llm_interaction_socket) - 1)
            
            if ext_msg.author == "llm":
                new_content = _re.sub(r'<thinking>.*?</thinking>', '', ext_msg.content, flags=_re.DOTALL).strip()
                new_content = new_content.replace("<thinking>", "").replace("</thinking>", "")
                
                if self.config.actor_rollout_ref.rollout.train_history_infer_token:
                    self.latest_llm_interaction_socket[index] = ExtendedMessage(
                        author=ext_msg.author,
                        role=ext_msg.role,
                        content=new_content,
                        token_generator='auto',
                        tokenizer=self.tokenizer,
                    )
                else:
                    self.latest_llm_interaction_socket[index] = ExtendedMessage(
                        author="llm(do_not_train)",
                        role=ext_msg.role,
                        content=new_content,
                        token_generator='auto',
                        tokenizer=self.tokenizer,
                    )

            elif ext_msg.author in ["env", "initialization"]:
                if not is_last:
                    content = ext_msg.content_for_future
                    if self.config.actor_rollout_ref.rollout.train_history_infer_token:
                        if not content.rstrip().endswith("/no_think"):
                            content = content + "\n/no_think"
                    self.latest_llm_interaction_socket[index] = ExtendedMessage(
                        author=ext_msg.author,
                        role=ext_msg.role,
                        content=content,
                        token_generator='auto',
                        tokenizer=self.tokenizer,
                    )
                else:
                    clean_content = _re.sub(r'\s*/no_think\s*$', '', ext_msg.content_for_future).strip()
                    self.latest_llm_interaction_socket[index] = ExtendedMessage(
                        author=ext_msg.author,
                        role=ext_msg.role,
                        content=clean_content + self.think_hint,
                        token_generator='auto',
                        tokenizer=self.tokenizer,
                    )
            else:
                raise RuntimeError(f"Unknown author {ext_msg.author} in latest_llm_interaction_socket")

        dict_context = self.to_role_content(self.latest_llm_interaction_socket)
        return dict_context



    def generate_log(self, task_id):










        nested_items_print_buffer = {}
        for index, ext_steps in enumerate(self.grouped_steps):
            cmt_tokenized = self.tokenize_steps(ext_steps=ext_steps, debug=True)
            text_arr = [self.tokenizer.decode(t) for t in cmt_tokenized["input_ids"]]
            input_id_arr = [str(t) for t in cmt_tokenized["input_ids"]]
            loss_mask_color_arr = ["#09ABCF" if mask==1 else "#D98510" for mask in cmt_tokenized["loss_mask"]]
            buffer = {
                "text_arr": text_arr,
                "input_id_arr": input_id_arr,
                "loss_mask_color_arr": loss_mask_color_arr,
            }
            reward = self.reward.outcome
            task_outcome = str(self.reward.success_rate)
            selectors = [task_id, task_outcome, str(index)]
            len_prompt_ids = len(cmt_tokenized["prompt_ids"])
            len_response_ids = len(cmt_tokenized["response_ids"])
            len_input_ids = len(cmt_tokenized["input_ids"])
            assert len_prompt_ids + len_response_ids == len_input_ids, "len_prompt_ids + len_response_ids should equal to len_input_ids"
            
            nested_items_print_buffer[f".".join(selectors)] = NestedJsonItem(
                item_id=f"item",
                outcome=task_outcome,
                len_prompt_ids=len_prompt_ids,
                len_response_ids=len_response_ids,
                len_input_ids=len_input_ids,
                reward=f"{float(reward):.3f}",
                content=SeqItem(
                    text=buffer['text_arr'],  
                    title=buffer['text_arr'],  
                    count=buffer['input_id_arr'],  
                    color=buffer['loss_mask_color_arr']  
                )
            )
        print_nested(nested_items_print_buffer,
            main_content="This is the main content of the nested JSON",
            header=f"Training, task {task_id}",
            mod="rollout",
            narrow=False,
            attach="copy this"
        )


    def save_init_input(self, init_input_arr:list, add_nothink):



        super().save_init_input(init_input_arr, add_nothink)
        return


    def save_llm_output(self, llm_output, input_msg_ref):












        ext_msg = super().save_llm_output(llm_output, input_msg_ref)
        
        this_interaction = copy.deepcopy(self.latest_llm_interaction_socket + [ext_msg])  
        
        self.grouped_steps += [this_interaction]
        
        self.latest_llm_interaction_socket = []  
        return


    def save_env_output(self, env_output: dict, input_msg_ref: List[dict] = None,
                        add_nothink: bool = False, api_reward: float = 0.0,
                        repetition_penalty: float = 0.0, format_penalty: float = 0.0):
        super().save_env_output(env_output, input_msg_ref, add_nothink,
                                api_reward=api_reward,
                                repetition_penalty=repetition_penalty,
                                format_penalty=format_penalty)
        return


    def prepare_world_interaction(self) -> str:











        return self.full_context[-1].content


    def group_tokenize(self):







        sample_arr = []
        from omegaconf import OmegaConf as _OmegaConf
        max_num_group = _OmegaConf.select(
            self.config,
            "actor_rollout_ref.rollout.multi_turn.max_sample_per_task",
            default=None,
        )
        if max_num_group is None:
            max_num_group = 10_000_000
        max_num_group = int(max_num_group)
        
        for index, ext_steps in enumerate(self.grouped_steps):
            if index >= max_num_group:
                print(f"Warning: group_tokenize only process first {max_num_group} groups, but got {len(self.grouped_steps)} groups")
                break
            
            cmt_tokenized = self.tokenize_steps(ext_steps=ext_steps, debug=True)
            
            sample = Sample(
                data_id=self.data_id,
                rollout_id=self.rollout_id,
                task_id=self.task_id,
                minor_index_id=index,
                messages=self.to_role_content(ext_steps),
                input_ids=cmt_tokenized["input_ids"],
                prompt_ids=cmt_tokenized["prompt_ids"],
                response_ids=cmt_tokenized["response_ids"],
                attention_mask=cmt_tokenized["attention_mask"],
                prompt_attention_mask=cmt_tokenized["prompt_attention_mask"],
                response_attention_mask=cmt_tokenized["response_attention_mask"],
                loss_mask=cmt_tokenized["loss_mask"],
                prompt_loss_mask=cmt_tokenized["prompt_loss_mask"],
                response_loss_mask=cmt_tokenized["response_loss_mask"],
                position_ids=cmt_tokenized["position_ids"],
                prompt_position_ids=cmt_tokenized["prompt_position_ids"],
                response_position_ids=cmt_tokenized["response_position_ids"],
                reward_scores=self.reward.model_dump(),
                max_prompt_len=self.config.data.max_prompt_length,
                max_response_len=self.config.data.max_response_length,
                max_model_len=self.config.data.max_response_length + self.config.data.max_prompt_length,
            )
            sample.truncate_output_ids()
            assert len(sample.response_ids) != 0, "response_ids should not be empty"
            sample_arr += [sample]
        return sample_arr