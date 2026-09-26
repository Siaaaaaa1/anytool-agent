"""
anytool_agent/module/trainer/api_group_standardization.py
API group standardization plugin for reward normalization.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# """
# API Group-based Standardization Module for AnyToolAgent
# Provides plugin-based API reward enhancement with group-wise standardization
# """
# import torch
# import numpy as np
# from typing import Dict, List, Tuple, Optional
# import logging

# logger = logging.getLogger(__name__)

# class APIGroupStandardization:
#     """
#     """

#     def __init__(self, enabled: bool = True, uniform_api_reward: float = 0.1):
#         """
#         Args:
#         """
#         self.enabled = enabled
#         self.uniform_api_reward = uniform_api_reward


#     def update_penalty_adjustment(self, outcome_reward: float):
#         """
#         Args:
#         """
#         if outcome_reward > 0.8:
#             self.penalty_adjustment_factor = 0.0
#         elif 0.4 <= outcome_reward <= 0.8:
#             self.penalty_adjustment_factor = 0.5
#         else:
#             self.penalty_adjustment_factor = 1.0

#     def apply_uniform_api_reward(self, original_func):
#         """
#         """
#         def wrapper(*args, **kwargs):
#             if not self.enabled:
#                 return original_func(*args, **kwargs)

#             result = original_func(*args, **kwargs)

#             if isinstance(result, dict) and 'api_reward' in result:
#                     result['api_reward'] = self.uniform_api_reward * len(result.get('api_details', '').split(', ')) if result.get('api_details') else self.uniform_api_reward
#                 else:
#                     pass

#             return result
#         return wrapper

#     def get_api_weight_by_category_uniform(self, api_name: str) -> float:
#         """
#         """
#         if not self.enabled:
#             api_lower = api_name.lower()

#             setup_keywords = [
#                 'login', 'logout', 'signup', 'account', 'profile',
#                 'password', 'verification', 'verify', 'help'
#             ]
#             if any(kw in api_lower for kw in setup_keywords):
#                 return 0.02

#             write_action_keywords = [
#                 'create', 'update', 'delete', 'add', 'remove', 'move', 'copy',
#                 'compress', 'decompress', 'send', 'reply', 'forward', 'upload',
#                 'apply', 'place', 'write', 'initiate', 'subscribe',
#                 'record', 'attach', 'settle_up', 'post', 'like', 'unlike',
#                 'follow', 'unfollow', 'review', 'play', 'pause', 'previous',
#                 'next', 'seek', 'loop', 'shuffle', 'clear', 'set', 'label',
#                 'unlabel', 'mark', 'withdraw', 'approve', 'deny', 'remind'
#             ]
#             if any(kw in api_lower for kw in write_action_keywords):
#                 return 0.15

#             read_search_keywords = [
#                 'show', 'search', 'get', 'download', 'exists'
#             ]
#             if any(kw in api_lower for kw in read_search_keywords):
#                 return 0.08

#             return 0.08
#         else:
#             return self.uniform_api_reward

#     def apply_group_standardization(
#         self,
#         api_reward_tensor: torch.Tensor,
#         step_ids: torch.Tensor,
#         uid_index: np.ndarray,
#         loss_mask: torch.Tensor
#     ) -> torch.Tensor:
#         """

#         Args:

#         Returns:
#         """
#         if not self.enabled or api_reward_tensor is None:
#             return api_reward_tensor

#         standardized_api_reward = api_reward_tensor.clone()

#         unique_uids = np.unique(uid_index)

#         for uid in unique_uids:
#             group_mask = (uid_index == uid)
#             group_indices = np.where(group_mask)[0]

#             if len(group_indices) < 2:
#                 continue

#             group_api_rewards = api_reward_tensor[group_indices]  # (group_size, seq_len)
#             group_step_ids = step_ids[group_indices]              # (group_size, seq_len)
#             group_loss_mask = loss_mask[group_indices]            # (group_size, seq_len)

#             api_call_mask = (group_api_rewards.abs() > 1e-6) & (group_loss_mask.bool())

#             unique_step_ids = set()
#             for batch_idx in range(len(group_indices)):
#                 valid_steps = group_step_ids[batch_idx][group_loss_mask[batch_idx].bool()].unique()
#                 unique_step_ids.update(valid_steps.tolist())

#             for step_id in unique_step_ids:
#                     continue

#                 step_call_mask = (group_step_ids == step_id) & api_call_mask

#                 for batch_idx in range(len(group_indices)):
#                     step_has_api = step_call_mask[batch_idx].any()

#                     if step_has_api:

#                 diff_rewards = torch.zeros_like(group_api_rewards)

#                 for batch_idx in range(len(group_indices)):
#                     step_positions = (group_step_ids[batch_idx] == step_id) & (group_loss_mask[batch_idx].bool())
#                     if step_positions.any() and step_call_mask[batch_idx].any():
#                         diff_rewards[batch_idx][step_positions] = 1.0

#                 valid_diff_values = diff_rewards[step_call_mask]
#                 if len(valid_diff_values) > 0:
#                     mean_diff = valid_diff_values.mean()
#                     std_diff = valid_diff_values.std(unbiased=False) if len(valid_diff_values) > 1 else torch.tensor(1.0)

#                     standardized_diff = (diff_rewards - mean_diff) / (std_diff + self.epsilon)

#                     for batch_idx in range(len(group_indices)):
#                         step_positions = (group_step_ids[batch_idx] == step_id) & (group_loss_mask[batch_idx].bool())
#                         api_positions = step_positions & (api_call_mask[batch_idx])

#                         if api_positions.any():
#                             current_api_reward = group_api_rewards[batch_idx][api_positions]

#                             enhanced_factor = 1.0 + standardized_diff[batch_idx][api_positions]
#                             new_api_reward = current_api_reward * enhanced_factor

#                             standardized_api_reward[group_indices[batch_idx]][api_positions] = new_api_reward

#         return standardized_api_reward

#     def apply_multi_api_combination(self, standardized_api_rewards: torch.Tensor, step_ids: torch.Tensor,
#                                    uid_index: np.ndarray, loss_mask: torch.Tensor) -> torch.Tensor:
#         """

#         Args:

#         Returns:
#         """
#         if not self.enabled:
#             return standardized_api_rewards

#         final_api_rewards = standardized_api_rewards.clone()

#         unique_uids = np.unique(uid_index)

#         for uid in unique_uids:
#             group_mask = (uid_index == uid)
#             group_indices = np.where(group_mask)[0]

#             if len(group_indices) < 2:
#                 continue

#             group_api_rewards = final_api_rewards[group_indices]
#             group_step_ids = step_ids[group_indices]
#             group_loss_mask = loss_mask[group_indices]

#             for batch_offset, orig_idx in enumerate(group_indices):

#                 valid_positions = (group_step_ids[batch_idx] >= 0) & (group_loss_mask[batch_idx].bool())
#                 unique_steps = group_step_ids[batch_idx][valid_positions].unique()

#                 for step_id in unique_steps:
#                     if step_id < 0:
#                         continue

#                     step_positions = (group_step_ids[batch_idx] == step_id) & (group_loss_mask[batch_idx].bool())
#                     api_call_positions = step_positions & (group_api_rewards[batch_idx].abs() > 1e-6)

#                         api_values = group_api_rewards[batch_idx][api_call_positions]
#                         avg_api_value = api_values.mean()

#                         final_api_rewards[orig_idx][api_call_positions] = avg_api_value

#         return final_api_rewards

#     def apply_penalty_adjustment_to_tensors(self,
#                                           api_reward_tensor: torch.Tensor,
#                                           fmt_penalty_tensor: torch.Tensor,
#                                           rep_penalty_tensor: torch.Tensor,
#                                           step_ids: torch.Tensor,
#                                           uid_index: np.ndarray,
#                                           loss_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
#         """

#         Args:

#         Returns:
#         """
#         if not self.enabled:
#             return api_reward_tensor, fmt_penalty_tensor, rep_penalty_tensor

#         standardized_api_reward = self.apply_group_standardization(
#             api_reward_tensor, step_ids, uid_index, loss_mask
#         )

#         adjusted_fmt_penalty = fmt_penalty_tensor * self.penalty_adjustment_factor

#         adjusted_rep_penalty = rep_penalty_tensor * self.penalty_adjustment_factor

#         return standardized_api_reward, adjusted_fmt_penalty, adjusted_rep_penalty


# api_group_standardization = APIGroupStandardization(enabled=True)


# def patch_api_calculator(calculator_class):
#     """
#     """
#     original_extract_apis = calculator_class._extract_apis
#     original_get_api_weight_by_category = calculator_class._get_api_weight_by_category
#     original_calculate_step_reward = calculator_class.calculate_step_reward

#     def patched_extract_apis(self, code_str: str):
#         return original_extract_apis(code_str)

#     def patched_get_api_weight_by_category(self, api_name: str):
#         return api_group_standardization.get_api_weight_by_category_uniform(api_name)

#     def patched_calculate_step_reward(self, step_code: str, observation: str = ""):
#         return api_group_standardization.apply_uniform_api_reward(original_calculate_step_reward)(self, step_code, observation)

#     calculator_class._extract_apis = patched_extract_apis
#     calculator_class._get_api_weight_by_category = patched_get_api_weight_by_category
#     calculator_class.calculate_step_reward = patched_calculate_step_reward

#     return calculator_class