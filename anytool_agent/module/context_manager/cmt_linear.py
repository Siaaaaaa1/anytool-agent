"""
anytool_agent/module/context_manager/cmt_linear.py
Linear context manager for standard conversation history.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import copy
import uuid
import json
import re
import torch
from typing import List, Union
from anytool_agent.schema.trajectory import Sample, Reward
from anytool_agent.schema.trajectory import Sample, Trajectory
from anytool_agent.utils.compute_madness import repetition_penalty_reward_scalar
from anytool_agent.module.context_manager.cmt_base import ExtendedMessage, ContextManagerBase
from anytool_agent.module.context_manager.cmt_base import find_sublist_indices, replace_token_ids
from best_logger import register_logger, print_listofdict, print_dict, print_nested, NestedJsonItem, SeqItem
from anytool_agent.module.exp_manager.exp_manager import ExperienceWorker, TrajExpConfig


try:
    from anytool_agent.module.task_manager.rewards.api_process_reward_calculator import global_stats_tracker
except ImportError:
    global_stats_tracker = None

class Linear_CMT(Trajectory, ContextManagerBase):






    def __init__(self, config, tokenizer):
        super().__init__()
        self.config = config
        self.tokenizer = tokenizer
        self.full_context: List[ExtendedMessage] = []
        self.current_context_status = ""
        
        max_response_length = self.config.actor_rollout_ref.rollout.response_length
        max_model_len: int = self.config.actor_rollout_ref.rollout.max_model_len
        self.max_seq_length: int = max_model_len - max_response_length
        self.max_env_output_length: int = self.config.actor_rollout_ref.rollout.max_env_len
        
        self.blackout_token_combo = tokenizer.encode("<|im_start|>assistant\n")
        self.generated_token_cnt = 0

        self.terminal_rewards_dict = {}
        self.discarded = False
        self.is_terminated = False
        self.reward: Union[Reward, None] = None
        self.context_time_cost = 0
        self.tag: str = ""
        self.task_id: str = ""
        self.current_batch_success_rate: float = -1.0
        self.llm_output_mistakes = {}
        
        self.step_api_rewards: List[float] = []
        self.step_repetition_rewards: List[float] = []
        self.step_format_rewards: List[float] = []


    def prepare_previous_context(self, mod='future'):
        if mod == 'future':
            return [{"role": c.role, "content": c.content_for_future} for c in self.full_context]
        elif mod == 'raw':
            return [{"role": c.role, "content": c.content} for c in self.full_context]
        else:
            raise ValueError(f"Unknown mod {mod} in prepare_previous_context, only support 'future' and 'raw'")

    def check_context_token_num_safe(self, messages: List[dict]):
        def get_seq_length(messages):
            prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return len(self.tokenizer(prompt_text, return_tensors="pt", padding=False)["input_ids"][0])
        messages = self.prepare_previous_context(mod="raw")
        return get_seq_length(messages) < self.max_seq_length

    def get_inc(self, text_frag_from, text_frag_to):
        tokenizer_output = self.tokenizer(text_frag_from, return_tensors="pt", padding=False)
        tokenizer_input_ids = tokenizer_output["input_ids"][0].tolist()
        token_ids_acc = tokenizer_input_ids

        tokenizer_output = self.tokenizer(text_frag_to, return_tensors="pt", padding=False)
        input_ids = tokenizer_output["input_ids"][0].tolist()
        input_id_increment = input_ids[len(token_ids_acc):]
        
        overlap_length = 0
        for i in range(len(token_ids_acc)):
            if i < len(token_ids_acc) and input_ids[i] == token_ids_acc[i]: overlap_length += 1
            else: break
        msg = f"previous token length: {len(token_ids_acc)}, overlap token length: {(overlap_length)}, increment token length: {len(input_id_increment)}"
        return input_id_increment, msg

    def remove_last_context(self):



        if len(self.full_context) > 0:
            last_msg = self.full_context[-1]
            if last_msg.author != "llm":
                self.full_context.pop(-1)
                
                if last_msg.author == "env" and len(self.step_api_rewards) > 0:
                    self.step_api_rewards.pop(-1)
                    self.step_repetition_rewards.pop(-1)
                    self.step_format_rewards.pop(-1)

    def remove_last_non_llm_msg(self, ext_msg_list: List[ExtendedMessage]):
        if len(ext_msg_list) > 0:
            if ext_msg_list[-1].author != "llm":
                ext_msg_list.pop(-1)
        return ext_msg_list

    @property
    def is_successful(self) -> bool:
        if self.reward is not None and hasattr(self.reward, 'success_rate'):
            return self.reward.success_rate > 0
        return False

    @property
    def steps(self):
        return self.prepare_previous_context(mod='future')

    def json(self):
        return json.dumps(self.prepare_previous_context(mod='future'), ensure_ascii=False, indent=2)

    def prepare_next_llm_context(self):
        return self.prepare_previous_context(mod='future')

    def save_init_input(self, init_input_arr: list, add_nothink: bool=False):
        assert len(self.full_context) == 0, "full_context should be empty when saving init input"
        for index, llm_msg in enumerate(init_input_arr):
            if (index == len(init_input_arr) - 1):
                if add_nothink:
                    llm_msg['content'] += "\n/no_think"
            ext_msg = ExtendedMessage(
                author="initialization",
                role=llm_msg['role'],
                content=llm_msg['content'],
                token_generator="manual",
                tokenizer=self.tokenizer,
            )
            self.full_context += [ext_msg]

        token_ids_acc = []
        for llm_msg, ext_msg, index in zip(init_input_arr, self.full_context, range(len(init_input_arr))):
            text_with_chat_template = self.tokenizer.apply_chat_template(init_input_arr[:(index+1)], tokenize=False)
            tokenizer_output = self.tokenizer(text_with_chat_template, return_tensors="pt", padding=False)
            input_ids = tokenizer_output["input_ids"][0].tolist()
            
            input_id_increment = input_ids[len(token_ids_acc):]  
            
            overlap_length = 0
            for i in range(len(token_ids_acc)):
                if (i < len(token_ids_acc)) and (input_ids[i] == token_ids_acc[i]): overlap_length += 1
                else: break
            ext_msg._info = f"previous token length: {len(token_ids_acc)}, overlap token length: {(overlap_length)}, increment token length: {len(input_id_increment)}"
            ext_msg.token_arr = input_id_increment
            token_ids_acc += input_ids
        return

    def influence_extra_reward(self, llm_output):
        this_msg_repetition_penalty_reward = repetition_penalty_reward_scalar(completion=llm_output['content'])  
        if this_msg_repetition_penalty_reward != 0:
            print_dict({
                "reason": "repetition_penalty_reward",
                "content": llm_output['content'],
                "score": this_msg_repetition_penalty_reward,
            })
        if 'repetition_penalty_reward' not in self.llm_output_mistakes:
            self.llm_output_mistakes['repetition_penalty_reward'] = 0
            
        self.llm_output_mistakes['repetition_penalty_reward'] = min(this_msg_repetition_penalty_reward, self.llm_output_mistakes['repetition_penalty_reward'])  

    def save_llm_output(self, llm_output, input_msg_ref, auto_register_full_context=True):
        assert isinstance(llm_output, dict)
        token_generator = "manual" if 'tokens' in llm_output else "auto"
        
        ext_msg = ExtendedMessage(
            author="llm",
            role=llm_output['role'],
            content=llm_output['content'],
            token_generator=token_generator,
            tokenizer=self.tokenizer,
        )
        
        if auto_register_full_context:
            self.full_context += [ext_msg]
            self.influence_extra_reward(llm_output)

        def get_token_inc_from_vllm_response(input_msg_ref) -> List[int]:
            generation_prompt_token, msg = self.get_inc(
                self.tokenizer.apply_chat_template(input_msg_ref, tokenize=False, add_generation_prompt=False),
                self.tokenizer.apply_chat_template(input_msg_ref, tokenize=False, add_generation_prompt=True),
            )
            completion_token_arr, msg2 = self.get_inc(
                self.tokenizer.apply_chat_template(input_msg_ref, tokenize=False),
                self.tokenizer.apply_chat_template(input_msg_ref + [ {"role": llm_output['role'],  "content": llm_output['content']} ], tokenize=False),
            )
            vllm_output_raw_token = [t.token_id for t in llm_output['tokens']]
            self.generated_token_cnt += len(vllm_output_raw_token)
            final_token_arr = replace_token_ids(place_holder=completion_token_arr, replace_with=vllm_output_raw_token, begin=generation_prompt_token, end=[self.tokenizer.eos_token_id])
            return final_token_arr

        if token_generator == "manual":
            token_arr_method2 = get_token_inc_from_vllm_response(input_msg_ref)
            ext_msg.token_arr = token_arr_method2
        return ext_msg

    def save_llm_output_do_not_register_full_context(self, llm_output, input_msg_ref):
        return Linear_CMT.save_llm_output(self, llm_output, input_msg_ref, auto_register_full_context=False)

    def save_env_output(self, env_output: dict, input_msg_ref: List[dict]=None, add_nothink=False, api_reward: float=0.0, repetition_penalty: float=0.0, format_penalty: float=0.0):



        assert isinstance(env_output, dict)

        content = env_output.get('state', {}).get('content') or env_output.get('observation') or env_output.get('content') or ""
        error = env_output.get('error', '')
        reward = env_output.get('reward', 0.0)

        if not content:
            if error:
                content = f"[Error from environment: {error}]"
            else:
                content = '[No content provided by the environment]'
                # print(f"[WARNING] Environment returned empty observation for step. Reward: {reward}")
                global global_stats_tracker
                if global_stats_tracker:
                    global_stats_tracker.empty_observation_steps += 1

        if add_nothink:
            content += "\n/no_think"

        env_output['content'] = content

        ext_msg = ExtendedMessage(
            author="env",
            role="user",
            content=env_output['content'],
            clip=True,
            clip_token_limit=self.max_env_output_length,
            token_generator="auto",
            tokenizer=self.tokenizer,
        )
        self.full_context += [ext_msg]

        self.step_api_rewards.append(api_reward)
        self.step_repetition_rewards.append(repetition_penalty)
        self.step_format_rewards.append(format_penalty)
        return

    def to_role_content(self, ext_msg_array: List[ExtendedMessage]) -> List[dict]:
        return [{"role": ext_msg.role, "content": ext_msg.content_for_future} for ext_msg in ext_msg_array]

    def prepare_world_interaction(self) -> str:
        latest_content = self.full_context[-1].content
        return latest_content

    def filter_context_via_author(self, author: str) -> List[ExtendedMessage]:
        return copy.deepcopy([ c for c in self.full_context if c.author == author ])

    def filter_context_via_authors(self, authors: str) -> List[ExtendedMessage]:
        return copy.deepcopy([ c for c in self.full_context if c.author in authors ])

    def group_tokenize(self):
        sample_arr = []
        ext_steps = self.full_context
        
        cmt_tokenized = self.tokenize_steps(ext_steps=ext_steps)
        
        if self.reward:
            self.reward.step_api_rewards = self.step_api_rewards
            self.reward.step_repetition_rewards = self.step_repetition_rewards
            self.reward.step_format_rewards = self.step_format_rewards

        sample = Sample(
            data_id=self.data_id,
            rollout_id=self.rollout_id,
            task_id=self.task_id,
            minor_index_id=0,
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
            reward_scores=self.reward.model_dump() if self.reward else {},
            max_prompt_len=self.config.data.max_prompt_length,
            max_response_len=self.config.data.max_response_length,
            max_model_len=self.config.data.max_response_length + self.config.data.max_prompt_length,
        )
        sample.truncate_output_ids()
        sample_arr += [sample]
        return sample_arr

    def group_render_token_log(self):
        ext_steps = self.full_context
        cmt_tokenized = self.tokenize_steps(ext_steps=ext_steps)
        text_arr = [self.tokenizer.decode(t) for t in cmt_tokenized["input_ids"]]
        input_id_arr = [str(t) for t in cmt_tokenized["input_ids"]]
        loss_mask_color_arr = ["#09ABCF" if mask==1 else "#D98510" for mask in cmt_tokenized["loss_mask"]]
        return {
            "text_arr": text_arr,
            "input_id_arr": input_id_arr,
            "loss_mask_color_arr": loss_mask_color_arr,
        }

    def generate_log(self, task_id):
        nested_items_print_buffer = {}
        ext_steps = self.full_context
        cmt_tokenized = self.tokenize_steps(ext_steps=ext_steps)
        text_arr = [self.tokenizer.decode(t) for t in cmt_tokenized["input_ids"]]
        input_id_arr = [str(t) for t in cmt_tokenized["input_ids"]]
        loss_mask_color_arr = ["#09ABCF" if mask==1 else "#D98510" for mask in cmt_tokenized["loss_mask"]]
        buffer = {
            "text_arr": text_arr,
            "input_id_arr": input_id_arr,
            "loss_mask_color_arr": loss_mask_color_arr,
        }
        len_prompt_ids = len(cmt_tokenized["prompt_ids"])  
        len_response_ids = len(cmt_tokenized["response_ids"])  
        len_input_ids = len(cmt_tokenized["input_ids"])  
        
        reward = self.reward.outcome if self.reward else 0.0
        task_outcome = str(self.reward.success_rate) if self.reward else "0.0"
        final_reward = self.reward_patch(self.reward).outcome if self.reward else 0.0
        
        selectors = [task_id, task_outcome]
        
        nested_items_print_buffer[f".".join(selectors)] = NestedJsonItem(
            item_id=f"item",
            outcome=task_outcome,
            len_prompt_ids=len_prompt_ids,
            len_response_ids=len_response_ids,
            len_input_ids=len_input_ids,
            reward=f"{float(reward):.3f}",
            final_reward=final_reward,
            content=SeqItem(
                text = buffer['text_arr'],
                title = buffer['text_arr'],
                count = buffer['input_id_arr'],
                color = buffer['loss_mask_color_arr']
            )
        )
        print_nested(nested_items_print_buffer,
            main_content="This is the main content of the nested JSON",
            header=f"Training task {task_id} (Final Reward {final_reward})",
            mod="rollout",
            narrow=False,
            attach="Copy Sample Message"
        )
        print_listofdict(
            self.steps,
            header=f"Training task {task_id} (Final Reward {final_reward})",
            mod="conversation",
            narrow=False,
        )

    def reward_patch(self, reward):
        _reward = copy.deepcopy(reward)
        return _reward

    def compute_madness(self) -> float:
        threshold = -0.01
        for k, v in self.llm_output_mistakes.items():
            if v < threshold: return -1.0
        return 0.0

    def tokenize_steps(self, ext_steps: List[ExtendedMessage], debug=False) -> dict:




        from verl.utils.model import compute_position_id_with_mask
        
        ext_steps = self.remove_last_non_llm_msg(copy.deepcopy(ext_steps))
        exp_worker = ExperienceWorker(self.config)
        
        for i, ext_msg in enumerate(ext_steps):
            experience, new_content = exp_worker.manage_training_context(ext_msg.content_for_future, self.metadata)
            if experience:
                ext_steps[i] = ExtendedMessage(
                    author=ext_msg.author,
                    role=ext_msg.role,
                    content=new_content,
                    token_generator='auto', 
                    tokenizer=self.tokenizer,
                    uuid=ext_msg.uuid,
                )

        input_ids = []
        attention_mask = []
        loss_mask = []
        split_prompt_reponse_index = -1 
        
        for ext_msg in ext_steps:
            if (split_prompt_reponse_index == -1) and (ext_msg.author == 'llm'):
                split_prompt_reponse_index = len(input_ids)
                
            current_tokens = ext_msg.token_arr if ext_msg.token_arr is not None else []
            input_ids += current_tokens
            attention_mask += [1] * len(current_tokens)
            loss_mask += ext_msg.get_loss_mask(blackout_token_combo=self.blackout_token_combo)

        if split_prompt_reponse_index == -1:
            split_prompt_reponse_index = len(input_ids)

        position_ids = compute_position_id_with_mask(torch.tensor(attention_mask)).tolist()

        cmt_tokenized = {
            "input_ids": input_ids,
            "prompt_ids": input_ids[:split_prompt_reponse_index],
            "response_ids": input_ids[split_prompt_reponse_index:],
            "attention_mask": attention_mask,
            "prompt_attention_mask": attention_mask[:split_prompt_reponse_index],
            "response_attention_mask": attention_mask[split_prompt_reponse_index:],
            "loss_mask": loss_mask,
            "prompt_loss_mask": loss_mask[:split_prompt_reponse_index],
            "response_loss_mask": loss_mask[split_prompt_reponse_index:],
            "position_ids": position_ids,
            "prompt_position_ids": position_ids[:split_prompt_reponse_index],
            "response_position_ids": position_ids[split_prompt_reponse_index:]
        }

        return cmt_tokenized