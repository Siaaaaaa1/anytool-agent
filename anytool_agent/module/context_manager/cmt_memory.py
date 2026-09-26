"""
anytool_agent/module/context_manager/cmt_memory.py
Memory-augmented context manager.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# https://arxiv.org/pdf/2505.10978

import torch
import copy
from typing import List
from best_logger import print_dict, print_listofdict
from anytool_agent.module.context_manager.cmt_linear import ExtendedMessage, Linear_CMT
from anytool_agent.module.context_manager.cmt_linear import find_sublist_indices, replace_token_ids
from anytool_agent.schema.trajectory import Sample
from anytool_agent.utils.markdown_parser import read_markdown_and_extract_sections

first_instruction = """Use strict markdown format
# next-step instruction code
CODE_PLACEHOLDER (use ```python ... ``` to wrap the code, this is REQUIRED for execution)"""

env_extra_instruction = """
---
1. Extract all useful information from the environment feedback above.
2. Generate code as next-step instruction.
3. Any information that is not extracted will be lost, so please extract all useful information relevant to current task such as accounts, keys, access tokens, etc.
4. Use strict markdown format, and strictly answer with the following 4 sections:
    - `# current step`
    - `# previous instruction code`
    - `# relevant environment feedback`
    - `# next-step instruction code`

---

# current step
STEP_PLACEHOLDER (step index and step summary)

# previous instruction code
PREVIOUS_CODE_PLACEHOLDER (use ```python ... ``` to wrap the code, this is REQUIRED for execution)

# relevant environment feedback
FEEDBACK_PLACEHOLDER (list of information, or traceback)

# next-step instruction code
CODE_PLACEHOLDER (use ```python ... ``` to wrap the code, this is REQUIRED for execution)
"""

from pydantic import BaseModel, Field


class GroupedSteps(BaseModel):
    num_groups: int = Field(default=0, description="Number of groups in the grouped steps")
    grouped_step_list: List[List[dict]] = Field(default_factory=list, description="List of grouped steps, each containing a list of ExtendedMessage objects")


class MemoryCoreCMT(Linear_CMT):






    def prepare_next_llm_context(self) -> List[dict]:
















        assert self.latest_llm_interaction_socket is None, "`prepare_next_llm_context` must be called at proper time!"
        self.current_step += 1
        self.latest_llm_interaction_socket = []
        is_first_interaction = (len(self.filter_context_via_author("llm")) == 0)


        if is_first_interaction:
            part_1_instruction_array = self.filter_context_via_author("initialization")
            part_1_instruction_array += [
                ExtendedMessage(
                    author="initialization",
                    role="user",
                    content=first_instruction,
                    token_generator="auto",
                    tokenizer=self.tokenizer,
                )
            ]
            self.latest_llm_interaction_socket += part_1_instruction_array
            dict_context = self.to_role_content(self.latest_llm_interaction_socket)
            return dict_context

        part_1_instruction_array = self.filter_context_via_author("initialization")

        memory_history_ext_msg = self.filter_context_via_author("memory")
        if len(memory_history_ext_msg) != 0:
            str_concat_buffer = "Previous steps:\n---\n"
            for ext_msg in memory_history_ext_msg:
                str_concat_buffer += ext_msg.content_for_future + "\n"
            part_2_memory_history_array = [ExtendedMessage(
                author="memory",
                role='assistant',
                content=str_concat_buffer,
                token_generator="auto",
                tokenizer=self.tokenizer,
            )]
        else:
            part_2_memory_history_array = []
            
        last_llm_result = self.filter_context_via_author("llm")[-1]
        last_llm_result_decompose, _, find_nothing = read_markdown_and_extract_sections(
            markdown_text=last_llm_result.content_for_future,
            expected_sections=["current step", "previous instruction code", "relevant environment feedback", "next-step instruction code"],
            default_placeholder=" not available."
        )
        if not find_nothing:
            last_llm_result_next_step_code = last_llm_result_decompose['next-step instruction code']
            part_3_previous_instruction = ExtendedMessage(
                author="llm",
                role='assistant',
                content=last_llm_result_next_step_code,
                token_generator="auto",
                tokenizer=self.tokenizer,
            )
        else:
            part_3_previous_instruction = ExtendedMessage(
                author="llm",
                role='assistant',
                content=last_llm_result.content_for_future,
                token_generator="auto",
                tokenizer=self.tokenizer,
            )
            
        message_arr_env_last = self.filter_context_via_author("env")[-1]
        part_4_env_and_env_extra = ExtendedMessage(
            author="env",
            role='user',
            content=message_arr_env_last.content_for_future + env_extra_instruction,
            token_generator="auto",
            tokenizer=self.tokenizer,
        )
        
        self.latest_llm_interaction_socket = part_1_instruction_array + \
                                             part_2_memory_history_array + \
                                             [part_3_previous_instruction] + \
                                             [part_4_env_and_env_extra]

        dict_context = self.to_role_content(self.latest_llm_interaction_socket)
        return dict_context


    def save_llm_output(self, llm_output, input_msg_ref):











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
            final_token_arr = replace_token_ids(place_holder=completion_token_arr, replace_with=vllm_output_raw_token, begin=generation_prompt_token, end=[self.tokenizer.eos_token_id])
            return final_token_arr

        assert isinstance(llm_output, dict)
        assert self.latest_llm_interaction_socket is not None, "`save_llm_output` must be called at proper time!"
        ext_msg = ExtendedMessage(
            author="llm",
            role=llm_output['role'],
            content=llm_output['content'],
            token_generator="manual",
            tokenizer=self.tokenizer,
        )
        self.full_context += [ext_msg]
        ext_msg.token_arr = get_token_inc_from_vllm_response(input_msg_ref)
        
        this_interaction = copy.deepcopy(self.latest_llm_interaction_socket + [ext_msg])
        self.grouped_steps += [this_interaction]
        self.latest_llm_interaction_socket = None

        lm_result_decompose, find_everything, find_nothing = read_markdown_and_extract_sections(
            markdown_text=llm_output['content'],
            expected_sections=["current step", "previous instruction code", "relevant environment feedback", "next-step instruction code"],
            default_placeholder=" not available."
        )
        from textwrap import dedent
        memory_construct = dedent("""
        >> step: {current_step}
        >> instruction:
        {next_step_instruction_code}
        >> feedback from environment:
        {relevant_environment_feedback}
        ---
        """).format(
            current_step=lm_result_decompose['current step'],
            next_step_instruction_code=lm_result_decompose['next-step instruction code'],
            relevant_environment_feedback=lm_result_decompose['relevant environment feedback']
        )
        ext_msg_memory = ExtendedMessage(
            author="memory",
            role="assistant",
            content=memory_construct,
            token_generator="auto",
            tokenizer=self.tokenizer,
        )
        if find_everything:
            self.full_context += [ext_msg_memory]
        return



class MemoryCMT(MemoryCoreCMT):














    def __init__(self, config, tokenizer):







        self.config = config
        self.tokenizer = tokenizer
        self.full_context: List[ExtendedMessage] = []
        self.current_context_status = ""
        max_response_length = self.config.actor_rollout_ref.rollout.response_length
        max_model_len: int = self.config.actor_rollout_ref.rollout.max_model_len
        self.max_seq_length: int = max_model_len - max_response_length
        self.max_env_output_length: int = self.config.actor_rollout_ref.rollout.max_env_len
        self.blackout_token_combo = tokenizer.encode("<|im_start|>assistant\n")

        self.terminal_rewards_dict = {}
        self.reward = None
        self.latest_llm_interaction_socket: List[ExtendedMessage] = None
        self.grouped_steps: List[List[ExtendedMessage]] = []
        self.data_id = None
        self.rollout_id = None
        self.task_id = None

        self.current_step = 0

    @property
    def steps(self):
        raise NotImplementedError("MemoryCMT does not support steps.")

    def generate_log(self, task_id):









        result = GroupedSteps()
        result.num_groups = len(self.grouped_steps)
        for steps in self.grouped_steps:
            result.grouped_step_list += [self.to_role_content(steps)]
        grouped_steps: GroupedSteps = result
        # for index, steps in enumerate(grouped_steps.grouped_step_list):
        #     print_listofdict(steps, mod='appworld_io', header=f'Task-{task_id} {index}/{grouped_steps.num_groups}')
        return



    def check_context_token_num_safe(self, messages: List[dict]):









        return super().check_context_token_num_safe(messages)


    def prepare_previous_context(self, mod='future'):









        if mod=='future':
            message_arr = [
                {"role": c.role, "content": c.content_for_future}
                for c in self.full_context
            ]
            return message_arr

        elif mod=='raw':
            message_arr = [
                {"role": c.role, "content": c.content}
                for c in self.full_context
            ]
            return message_arr

        else:
            raise ValueError(f"Unknown mod {mod} in prepare_previous_context, only support 'future' and 'raw'")


    def save_init_input(self, init_input_arr:list, add_nothink):







        assert self.latest_llm_interaction_socket is None, "`save_init_input` must be called at proper time!"
        super().save_init_input(init_input_arr, add_nothink)




    def save_env_output(self, env_output:dict, input_msg_ref:List[dict]=None, add_nothink=False):








        assert self.latest_llm_interaction_socket is None, "`save_env_output` must be called at proper time!"
        super().save_env_output(env_output, input_msg_ref=input_msg_ref, add_nothink=add_nothink)


    def prepare_world_interaction(self):








        import re
        ext_message_arr_memory = self.filter_context_via_author("llm")

        lm_result_decompose, find_everything, find_nothing = read_markdown_and_extract_sections(
            markdown_text=ext_message_arr_memory[-1].content,
            expected_sections=["current step", "previous instruction code", "relevant environment feedback", "next-step instruction code"],
            default_placeholder=" not available."
        )

        extracted_code = lm_result_decompose['next-step instruction code']

        python_code_blocks = re.findall(r'```python[\s\S]*?```', extracted_code, re.IGNORECASE)

        if python_code_blocks:
            first_block = python_code_blocks[0]
            code_match = re.search(r'```python\s*(.*?)\s*```', first_block, re.DOTALL | re.IGNORECASE)
            if code_match:
                return code_match.group(1).strip()
            else:
                cleaned = re.sub(r'^```python\s*', '', first_block, flags=re.IGNORECASE)
                cleaned = re.sub(r'\s*```$', '', cleaned, flags=re.IGNORECASE)
                return cleaned.strip()
        else:
            stripped_content = extracted_code.strip()

            has_code_features = (
                stripped_content.startswith('import ') or
                stripped_content.startswith('from ') or
                'print(' in stripped_content or
                'apis.' in stripped_content or
                ('=' in stripped_content and ('def ' in stripped_content or 'if ' in stripped_content)) or
                any(keyword in stripped_content for keyword in ['def ', 'class ', 'for ', 'while ', 'try:', 'except:', 'with '])
            )

            is_single_line_code = (
                stripped_content.count('\n') == 0 and
                ('apis.' in stripped_content or
                 stripped_content.strip().endswith(')') and '(' in stripped_content)
            )

            if (has_code_features or is_single_line_code) and not stripped_content.startswith('```'):
                return extracted_code
            else:
                return extracted_code


    def group_tokenize(self):







        # assert self.latest_llm_interaction_socket is None, "unprocessed message buffer! forget to call `save_llm_output` after `prepare_next_llm_context`?"
        sample_arr = []
        max_num_group = 30 # self.config.actor_rollout_ref.rollout.multi_turn.max_steps
        for index, ext_steps in enumerate(self.grouped_steps):
            if index >= max_num_group:
                print(f"Warning: group_tokenize only process first {max_num_group} groups, but got {len(self.grouped_steps)} groups")
                break
            cmt_tokenized = self.tokenize_steps(ext_steps=ext_steps)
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
            sample_arr += [sample]
        return sample_arr