"""
anytool_agent/module/trainer/ae_ray_trainer.py
AnyToolAgent Ray PPO trainer with EGPO advantage computation.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Modifications copyright 2025 Anonymous Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0

























# =============================================================================
# =============================================================================

import json
import os
import shutil
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures.thread import ThreadPoolExecutor
from copy import deepcopy
from typing import Any, Dict, List, Optional

import numpy as np
import ray
import torch
import torch.nn.functional as F
from loguru import logger
from omegaconf import OmegaConf, open_dict
from torch.utils.data import IterableDataset, RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from anytool_agent.client.env_client import EnvClient
from anytool_agent.client.llm_client import DashScopeClient
from anytool_agent.module.env_manager.env_manager import ParallelEnvManager
from anytool_agent.module.exp_manager.exp_manager import ExperienceManager
from anytool_agent.module.task_manager.task_manager import AutoReloadDataset, FullDataset
from anytool_agent.module.task_manager import TaskManager
from anytool_agent.schema.task import Task
from anytool_agent.utils.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from anytool_agent.utils.tracking import ValidationGenerationsLogger

from anytool_agent.utils.trajectory_logger import extract_apis_per_step, trajectory_logger

from anytool_agent.utils.training_monitor import training_monitor

from verl import DataProto
from verl.single_controller.ray import RayClassWithInitArgs, create_colocated_worker_cls
from verl.single_controller.ray.base import RayWorkerGroup
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.ray_trainer import (
    AdvantageEstimator,
    RayPPOTrainer,
    ResourcePoolManager,
    Role,
    WorkerType,
    _timer,
    apply_kl_penalty,
    compute_response_mask,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.metric import reduce_metrics


# =============================================================================
# =============================================================================

_egpo_no_mean_center = os.environ.get("EGPO_DELTA_NO_MEAN_CENTER", "0") == "1"
_egpo_outcome_adv_clamp = float(os.environ.get("EGPO_OUTCOME_ADV_CLAMP", "2.0"))

# =============================================================================
# =============================================================================

def _latest_file_in_dir(directory: Optional[str], prefix: str = "", suffix: str = "") -> Optional[str]:
    """Return the most recently modified matching file in a directory."""
    if not directory or not os.path.isdir(directory):
        return None
    candidates = []
    try:
        for name in os.listdir(directory):
            if prefix and not name.startswith(prefix):
                continue
            if suffix and not name.endswith(suffix):
                continue
            path = os.path.join(directory, name)
            if os.path.isfile(path):
                candidates.append(path)
    except Exception:
        return None
    if not candidates:
        return None
    return max(candidates, key=lambda p: os.path.getmtime(p))


def parse_reward_from_dataproto(data: DataProto, return_dict=False):





    device = data.batch["input_ids"].device
    full_seq_shape_tensor = data.batch["input_ids"]

    outcome_tensor = torch.zeros_like(full_seq_shape_tensor, dtype=torch.float32, device=device)
    api_tensor = torch.zeros_like(full_seq_shape_tensor, dtype=torch.float32, device=device)
    rep_tensor = torch.zeros_like(full_seq_shape_tensor, dtype=torch.float32, device=device)
    fmt_tensor = torch.zeros_like(full_seq_shape_tensor, dtype=torch.float32, device=device)

    reward_extra_info = defaultdict(list)
    prompt_lengths = data.batch["prompts"].shape[-1]

    response_mask = data.batch["attention_mask"][:, prompt_lengths:]
    response_lengths = response_mask.sum(dim=1)
    step_ids = data.batch.get("step_ids", None)

    valid_response_mask = (response_lengths > 0)
    last_token_indices = prompt_lengths + response_lengths - 1
    max_len = full_seq_shape_tensor.shape[1]
    last_token_indices = torch.clamp(last_token_indices, max=max_len - 1)

    batch_indices = torch.arange(len(data), device=device)
    reward_scores_obj = data.non_tensor_batch["reward_scores"]
    outcome_list = [item["outcome"] for item in reward_scores_obj]

    if valid_response_mask.any():
        valid_batch_idxs = batch_indices[valid_response_mask]
        valid_token_idxs = last_token_indices[valid_response_mask]
        outcome_tensor[valid_batch_idxs, valid_token_idxs] = torch.tensor(
            outcome_list, dtype=torch.float32, device=device
        )[valid_response_mask]

    if step_ids is not None:
        batch_size, seq_len = step_ids.shape
        api_scores_batch = [item.get("step_api_rewards", []) for item in reward_scores_obj]
        rep_scores_batch = [item.get("step_repetition_rewards", []) for item in reward_scores_obj]
        fmt_scores_batch = [item.get("step_format_rewards", []) for item in reward_scores_obj]

        for b in range(batch_size):
            if not valid_response_mask[b]:
                continue

            cur_api = api_scores_batch[b]
            cur_rep = rep_scores_batch[b]
            cur_fmt = fmt_scores_batch[b]

            resp_len = int(response_lengths[b].item())
            effective_len = min(seq_len, resp_len)
            if effective_len <= 0:
                continue

            valid_steps_slice = step_ids[b, :effective_len]
            unique_sids = torch.unique(valid_steps_slice)
            unique_sids = unique_sids[unique_sids >= 0]

            for s_id_tensor in unique_sids:
                s_id = int(s_id_tensor.item())
                step_local_mask = (valid_steps_slice == s_id)
                response_positions = torch.arange(effective_len, device=device)[step_local_mask]
                write_positions = prompt_lengths + response_positions
                write_positions = write_positions[write_positions < max_len]

                if write_positions.numel() == 0:
                    continue

                if s_id < len(cur_api):
                    api_tensor[b, write_positions] = float(cur_api[s_id])
                if s_id < len(cur_rep):
                    rep_tensor[b, write_positions] = float(cur_rep[s_id])
                if s_id < len(cur_fmt):
                    fmt_tensor[b, write_positions] = float(cur_fmt[s_id])

    data.batch["outcome_reward_tensor"] = outcome_tensor
    data.batch["api_reward_tensor"] = api_tensor
    data.batch["rep_reward_tensor"] = rep_tensor
    data.batch["fmt_reward_tensor"] = fmt_tensor

    total_reward_tensor = outcome_tensor + api_tensor + rep_tensor + fmt_tensor

    if return_dict:
        return {"reward_tensor": total_reward_tensor, "reward_extra_info": reward_extra_info}
    return total_reward_tensor


def create_rl_sampler(data_config, dataset):
    if data_config.shuffle:
        gen = torch.Generator()
        gen.manual_seed(data_config.get("seed", 1))
        return RandomSampler(data_source=dataset, generator=gen)
    return SequentialSampler(data_source=dataset)


def union_gen_batch_via_task_id(tasks, batch: DataProto, gen_batch_output: DataProto):
    if "group_ids" in gen_batch_output.batch:
        group_ids = gen_batch_output.batch["group_ids"]
        if group_ids.dim() > 1:
            group_ids = group_ids.squeeze(-1)
        group_ids_list = group_ids.tolist()
        if (
            isinstance(group_ids_list, list)
            and len(group_ids_list) == len(gen_batch_output)
            and (not group_ids_list or max(group_ids_list) < len(batch))
        ):
            batch_extend = batch.select_idxs(group_ids_list)
            return batch_extend.union(gen_batch_output)

    logger.warning("Native 'group_ids' not found. Falling back to token fingerprint matching.")
    prompt_to_batch_idx = defaultdict(list)
    for i in range(len(batch)):
        p_tensor = batch.batch["prompts"][i]
        core_tokens = tuple(tok for tok in p_tensor.tolist() if tok > 10)
        prompt_to_batch_idx[core_tokens].append(i)

    indices = []
    for j in range(len(gen_batch_output)):
        p_tensor = gen_batch_output.batch["prompts"][j]
        core_tokens = tuple(tok for tok in p_tensor.tolist() if tok > 10)
        if core_tokens in prompt_to_batch_idx and prompt_to_batch_idx[core_tokens]:
            indices.append(prompt_to_batch_idx[core_tokens][0])
        else:
            raise ValueError(
                f"[union_gen_batch] Generated trajectory {j} cannot match any prompt fingerprint."
            )
    batch_extend = batch.select_idxs(indices)
    return batch_extend.union(gen_batch_output)


def align_dense_rewards_to_model(reward_tensor, loss_mask):
    if reward_tensor is None:
        return None
    aligned_tensor = torch.zeros_like(reward_tensor)
    bsz, seq_len = reward_tensor.shape
    for b in range(bsz):
        last_valid_idx = -1
        for i in range(seq_len):
            if loss_mask[b, i] == 1:
                last_valid_idx = i
            rew = reward_tensor[b, i].item()
            if rew != 0.0 and last_valid_idx != -1:
                aligned_tensor[b, last_valid_idx] += rew
    return aligned_tensor


# =============================================================================
# =============================================================================

def apply_scarcity_weighting(
    batch: DataProto,
    trajectories: List,
    clip_min: float = 0.0,
    clip_max: float = 5.0,
    log_stats: bool = True,
) -> tuple:















    stats = {
        "scarcity/total_groups": 0,
        "scarcity/affected_steps": 0,
        "scarcity/multiplier_mean": 1.0,
        "scarcity/multiplier_max": 1.0,
        "scarcity/multiplier_min": 1.0,
        "scarcity/zero_std_groups": 0,
        "scarcity/common_hit_zeroed_steps": 0,
    }

    if batch is None or "api_reward_tensor" not in batch.batch:
        return stats, []

    api_tensor = batch.batch["api_reward_tensor"]
    step_ids = batch.batch.get("step_ids", None)
    if step_ids is None:
        logger.warning("[scarcity] step_ids missing, skip")
        return stats, []

    uid_index = batch.non_tensor_batch.get("uid", None)
    if uid_index is None:
        logger.warning("[scarcity] uid missing, skip")
        return stats, []

    bsz = len(uid_index)
    if bsz != len(trajectories):
        logger.warning(
            f"[scarcity] batch size {bsz} != trajectories {len(trajectories)}, skip"
        )
        return stats, []

    traj_gt_all: List[List[str]] = []
    traj_hit: List[List[str]] = []
    traj_step_hits: List[List[List[str]]] = []
    traj_visited_api_counts: List[int] = []
    traj_gt_api_counts: List[int] = []
    traj_hallucination_counts: List[int] = []
    traj_loop_retry_counts: List[int] = []

    for traj in trajectories:
        reward_obj = getattr(traj, "reward", None)
        meta = getattr(reward_obj, "metadata", None) if reward_obj is not None else None
        if meta is None or not isinstance(meta, dict):
            traj_gt_all.append([])
            traj_hit.append([])
            traj_step_hits.append([])
            traj_visited_api_counts.append(0)
            traj_gt_api_counts.append(0)
            traj_hallucination_counts.append(0)
            traj_loop_retry_counts.append(0)
            continue
        traj_gt_all.append(list(meta.get("gt_apis_all", []) or []))
        traj_hit.append(list(meta.get("hit_gt_apis", []) or []))
        traj_step_hits.append(list(meta.get("step_hit_gt_apis", []) or []))
        traj_visited_api_counts.append(int(meta.get("visited_api_count", 0)))
        traj_gt_api_counts.append(int(meta.get("gt_api_count", 0)))
        traj_hallucination_counts.append(int(meta.get("hallucination_count", 0)))
        traj_loop_retry_counts.append(int(meta.get("loop_retry_count", 0)))

    groups: dict = defaultdict(list)
    for i, uid in enumerate(uid_index):
        groups[str(uid)].append(i)

    multiplier_per_step: List[List[float]] = [[] for _ in range(bsz)]
    all_multipliers_for_stats: List[float] = []

    for uid, idxs in groups.items():
        gt_union: set = set()
        for i in idxs:
            gt_union.update(traj_gt_all[i])
        if not gt_union:
            for i in idxs:
                multiplier_per_step[i] = [1.0] * len(traj_step_hits[i])
            continue

        stats["scarcity/total_groups"] += 1

        api_multipliers: dict = {}
        SCARCITY_EPS = 1e-8
        for api in gt_union:
            hits = np.array(
                [1.0 if api in traj_hit[i] else 0.0 for i in idxs],
                dtype=np.float64,
            )
            mean = float(hits.mean())
            std = float(hits.std())

            if std < 1e-9:
                stats["scarcity/zero_std_groups"] += 1
                if mean > 0.5:
                    stats["scarcity/common_hit_zeroed_steps"] += 1

            api_multipliers[api] = {}
            for local_pos, global_i in enumerate(idxs):
                if hits[local_pos] > 0.5:
                    z = (1.0 - mean) / (std + SCARCITY_EPS)
                    z_clipped = float(np.clip(z, clip_min, clip_max))
                    api_multipliers[api][global_i] = z_clipped
                else:
                    api_multipliers[api][global_i] = 1.0

        for global_i in idxs:
            step_hits_list = traj_step_hits[global_i]
            mults_for_traj = []
            for step_hits in step_hits_list:
                if not step_hits:
                    mults_for_traj.append(1.0)
                else:
                    best = max(
                        api_multipliers.get(api, {}).get(global_i, 1.0)
                        for api in step_hits
                    )
                    mults_for_traj.append(float(best))
                    if best == 0.0:
                        stats["scarcity/common_hit_zeroed_steps"] += 1
                    if best != 1.0:
                        all_multipliers_for_stats.append(best)
            multiplier_per_step[global_i] = mults_for_traj

    device = api_tensor.device
    prompt_lengths = batch.batch["prompts"].shape[-1]
    response_lengths = batch.batch["attention_mask"][:, prompt_lengths:].sum(dim=1)
    seq_len_full = api_tensor.shape[1]
    affected_steps = 0

    for b in range(bsz):
        mults = multiplier_per_step[b]
        if not mults:
            continue
        resp_len = int(response_lengths[b].item())
        effective_len = min(step_ids.shape[1], resp_len)
        if effective_len <= 0:
            continue
        valid_steps_slice = step_ids[b, :effective_len]
        unique_sids = torch.unique(valid_steps_slice)
        unique_sids = unique_sids[unique_sids >= 0]

        for s_id_tensor in unique_sids:
            s_id = int(s_id_tensor.item())
            if s_id >= len(mults):
                continue
            mult = mults[s_id]
            if abs(mult - 1.0) < 1e-9:
                continue

            step_local_mask = (valid_steps_slice == s_id)
            response_positions = torch.arange(effective_len, device=device)[step_local_mask]
            write_positions = prompt_lengths + response_positions
            write_positions = write_positions[write_positions < seq_len_full]
            if write_positions.numel() == 0:
                continue

            api_tensor[b, write_positions] = api_tensor[b, write_positions] * mult
            affected_steps += 1

    batch.batch["api_reward_tensor"] = api_tensor

    stats["scarcity/affected_steps"] = affected_steps
    if all_multipliers_for_stats:
        arr = np.array(all_multipliers_for_stats)
        stats["scarcity/multiplier_mean"] = float(arr.mean())
        stats["scarcity/multiplier_max"] = float(arr.max())
        stats["scarcity/multiplier_min"] = float(arr.min())

    if log_stats:
        logger.info(
            f"[scarcity] groups={stats['scarcity/total_groups']} "
            f"affected_steps={affected_steps} "
            f"mean_mult={stats['scarcity/multiplier_mean']:.3f} "
            f"max_mult={stats['scarcity/multiplier_max']:.3f}"
        )

    return stats, multiplier_per_step


# =============================================================================
# =============================================================================

def _gather_per_step_rewards(
    reward_tensor: torch.Tensor,
    step_ids: torch.Tensor,
    prompt_length: int,
    response_lengths: torch.Tensor,
    num_steps_per_traj: list,
) -> list:
    bsz = reward_tensor.shape[0]
    seq_len = reward_tensor.shape[1]
    per_step_list = []

    for b in range(bsz):
        n_steps = num_steps_per_traj[b] if b < len(num_steps_per_traj) else 0
        if n_steps == 0:
            per_step_list.append([])
            continue

        resp_len = int(response_lengths[b].item())
        effective_len = min(step_ids.shape[1], resp_len)
        if effective_len <= 0:
            per_step_list.append([0.0] * n_steps)
            continue

        step_slice = step_ids[b, :effective_len]
        rewards_per_step = [0.0] * n_steps
        for s_id in range(n_steps):
            mask = (step_slice == s_id)
            if not mask.any():
                continue
            first_local = int(torch.nonzero(mask, as_tuple=False)[0].item())
            global_pos = prompt_length + first_local
            if global_pos >= seq_len:
                continue
            rewards_per_step[s_id] = float(reward_tensor[b, global_pos].item())
        per_step_list.append(rewards_per_step)

    return per_step_list


def _broadcast_per_step_to_tokens(
    per_step_values: list,
    step_ids: torch.Tensor,
    prompt_length: int,
    response_lengths: torch.Tensor,
    full_seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    bsz = step_ids.shape[0]
    out = torch.zeros((bsz, full_seq_len), dtype=torch.float32, device=device)

    for b in range(bsz):
        mults = per_step_values[b] if b < len(per_step_values) else []
        if not mults:
            continue
        resp_len = int(response_lengths[b].item())
        effective_len = min(step_ids.shape[1], resp_len)
        if effective_len <= 0:
            continue

        step_slice = step_ids[b, :effective_len]
        unique_sids = torch.unique(step_slice)
        unique_sids = unique_sids[unique_sids >= 0]

        for s_id_tensor in unique_sids:
            s_id = int(s_id_tensor.item())
            if s_id >= len(mults):
                continue
            val = float(mults[s_id])

            step_local_mask = (step_slice == s_id)
            response_positions = torch.arange(effective_len, device=device)[step_local_mask]
            write_positions = prompt_length + response_positions
            write_positions = write_positions[write_positions < full_seq_len]
            if write_positions.numel() == 0:
                continue
            out[b, write_positions] = val

    return out


# =============================================================================
# =============================================================================

def _build_rollout_analysis_fields(
    idx: int,
    reward_scores_obj,
    batch_uids,
    traj_uid_list: List[str],
    traj,
    tl_records: dict,
) -> tuple:
    """Build per-rollout analysis dict + top-level outcome for offline §2 stats."""
    rs: dict = {}
    if reward_scores_obj is not None and idx < len(reward_scores_obj):
        item = reward_scores_obj[idx]
        rs = item if isinstance(item, dict) else {}

    outcome = None
    try:
        outcome = float(rs.get("outcome", 0.0) or 0.0)
    except (TypeError, ValueError, AttributeError):
        outcome = None

    step_api = rs.get("step_api_rewards") or []
    step_rep = rs.get("step_repetition_rewards") or []
    step_fmt = rs.get("step_format_rewards") or []
    outcome_val = float(outcome) if outcome is not None else 0.0
    components = {
        "outcome": outcome_val,
        "api": float(sum(step_api)),
        "rep": float(sum(step_rep)),
        "fmt": float(sum(step_fmt)),
    }
    components["total"] = (
        components["outcome"] + components["api"] + components["rep"] + components["fmt"]
    )

    group_uid = str(batch_uids[idx]) if batch_uids is not None and idx < len(batch_uids) else ""
    traj_uid = traj_uid_list[idx] if idx < len(traj_uid_list) else ""

    analysis: dict = {
        "group_uid": group_uid,
        "traj_uid": traj_uid,
        "termination": "success" if bool(getattr(traj, "is_successful", False)) else "failed",
        "reward_components": components,
    }
    if outcome is not None:
        analysis["outcome"] = outcome

    tl_rec = tl_records.get(traj_uid) if traj_uid else None
    if tl_rec is not None:
        analysis["outcome_adv"] = float(getattr(tl_rec, "outcome_adv", 0.0) or 0.0)
        analysis["gt_coverage"] = float(getattr(tl_rec, "gt_coverage", 0.0) or 0.0)
        final_adv = list(getattr(tl_rec, "final_advantage", []) or [])
        if final_adv:
            analysis["final_adv_nonzero_steps"] = sum(
                1 for x in final_adv if abs(float(x)) > 1e-8
            )
        if getattr(tl_rec, "advantage_attached", False):
            analysis["advantage_attached"] = True

    meta = rs.get("metadata") or {}
    if isinstance(meta, dict) and meta:
        slim_meta = {}
        for key in (
            "hit_gt_apis",
            "gt_apis_all",
            "called_complete_task",
            "early_completion_punished",
            "n_steps",
            "process_reward_sum",
            "hallucination_count",
            "exec_error_step_idxs",
        ):
            if key in meta:
                slim_meta[key] = meta[key]
        if slim_meta:
            analysis["reward_metadata"] = slim_meta

    return analysis, outcome_val if outcome is not None else None


# =============================================================================
# =============================================================================

def _record_trajectories_to_logger(batch: DataProto, trajectories: List) -> List[str]:








    if batch is None or "uid" not in batch.non_tensor_batch:
        logger.warning("[trajectory_logger] batch.uid missing, skip record")
        return []

    uid_index = batch.non_tensor_batch["uid"]
    bsz = len(uid_index)
    if bsz != len(trajectories):
        logger.warning(
            f"[trajectory_logger] batch size {bsz} != trajectories {len(trajectories)}, skip record"
        )
        return []

    traj_uid_list: List[str] = []
    group_counter: Dict[str, int] = defaultdict(int)
    for i in range(bsz):
        g = str(uid_index[i])
        idx = group_counter[g]
        group_counter[g] += 1
        traj_uid_list.append(f"{g}#{idx}")

    reward_scores_obj = batch.non_tensor_batch.get("reward_scores", None)
    for i in range(bsz):
        traj = trajectories[i]
        traj_uid = traj_uid_list[i]
        group_uid = str(uid_index[i])

        reward_obj = getattr(traj, "reward", None)
        meta = getattr(reward_obj, "metadata", None) if reward_obj is not None else None
        meta = meta if isinstance(meta, dict) else {}

        if reward_scores_obj is not None and i < len(reward_scores_obj):
            rs = reward_scores_obj[i]
            step_api = list(rs.get("step_api_rewards", []) or [])
            step_rep = list(rs.get("step_repetition_rewards", []) or [])
            step_fmt = list(rs.get("step_format_rewards", []) or [])
            outcome_score = float(rs.get("outcome", 0.0) or 0.0)
        elif reward_obj is not None:
            step_api = list(getattr(reward_obj, "step_api_rewards", []) or [])
            step_rep = list(getattr(reward_obj, "step_repetition_rewards", []) or [])
            step_fmt = list(getattr(reward_obj, "step_format_rewards", []) or [])
            outcome_score = float(getattr(reward_obj, "outcome", 0.0) or 0.0)
        else:
            step_api, step_rep, step_fmt = [], [], []
            outcome_score = 0.0

        n_steps = max(len(step_api), len(step_rep), len(step_fmt))

        step_api = step_api + [0.0] * (n_steps - len(step_api))
        step_rep = step_rep + [0.0] * (n_steps - len(step_rep))
        step_fmt = step_fmt + [0.0] * (n_steps - len(step_fmt))

        # apis_per_step
        apis_per_step = extract_apis_per_step(traj)
        if len(apis_per_step) < n_steps:
            apis_per_step = apis_per_step + [""] * (n_steps - len(apis_per_step))
        elif len(apis_per_step) > n_steps:
            apis_per_step = apis_per_step[:n_steps]

        try:
            trajectory_logger.record_trajectory(
                traj_uid=traj_uid,
                group_uid=group_uid,
                task_id=str(meta.get("task_id", "unknown")),
                query_preview=str(meta.get("query_preview", "")),
                gt_apis_all=list(meta.get("gt_apis_all", []) or []),
                gt_apis_hit=list(meta.get("hit_gt_apis", []) or []),
                step_hit_gt_apis=list(meta.get("step_hit_gt_apis", []) or []),
                step_api_rewards=step_api,
                step_rep_rewards=step_rep,
                step_fmt_rewards=step_fmt,
                apis_per_step=apis_per_step,
                step_api_details=list(meta.get("step_api_details", []) or []),
                hallucination_steps=list(meta.get("hallucination_step_idxs", []) or []),
                loop_retry_steps=list(meta.get("loop_retry_step_idxs", []) or []),
                exec_error_steps=list(meta.get("exec_error_step_idxs", []) or []),
                outcome_score=outcome_score,
                n_steps=n_steps,
                is_terminated=bool(getattr(traj, "is_terminated", False)),
                termination_reason=str(
                    (getattr(traj, "metadata", {}) or {}).get("termination_reason", "")
                ),
            )
        except Exception as e:
            logger.warning(f"[trajectory_logger] record_trajectory #{i} failed: {e}")

    return traj_uid_list


# =============================================================================
# =============================================================================

def compute_advantage(
    data: DataProto,
    adv_estimator,
    gamma=1.0,
    lam=1.0,
    num_repeat=1,
    multi_turn=False,
    norm_adv_by_std_in_grpo=True,  # False = mean-only (Dr.GRPO); True = divide group-centered outcome by (std+eps)
    config=None,
    tokenizer=None,
    global_steps=0,
    override_weights: dict = None,
    traj_uid_list: Optional[List[str]] = None,
):











    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)

    if adv_estimator == AdvantageEstimator.GAE:
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.get("pf_ppo_reweight_method", "pow"),
                config.get("pf_ppo_weight_pow", 2.0),
            )
        return data

    if adv_estimator == AdvantageEstimator.GRPO:
        loss_mask = data.batch.get("loss_mask", data.batch["response_mask"])
        base_tensor = data.batch.get("outcome_reward_tensor", data.batch["token_level_rewards"])

        if loss_mask.size(1) != base_tensor.size(1):
            pad_len = base_tensor.size(1) - loss_mask.size(1)
            padded_loss_mask = torch.zeros_like(base_tensor)
            if pad_len > 0:
                padded_loss_mask[:, pad_len:] = loss_mask
                loss_mask = padded_loss_mask

        uid_index = data.non_tensor_batch["uid"]
        bsz = loss_mask.size(0)
        full_seq_len = base_tensor.size(1)
        device = base_tensor.device

        step_ids_tensor = data.batch.get("step_ids", None)
        padded_step_ids = None
        if step_ids_tensor is not None:
            step_len = step_ids_tensor.size(1)
            if "prompts" in data.batch:
                prompt_length = data.batch["prompts"].shape[1]
            else:
                prompt_length = full_seq_len - step_len

            padded_step_ids = torch.full(
                (step_ids_tensor.size(0), full_seq_len),
                fill_value=-1,
                dtype=step_ids_tensor.dtype,
                device=step_ids_tensor.device,
            )
            actual_resp_len = full_seq_len - prompt_length
            if actual_resp_len <= 0:
                raise ValueError(f"[compute_advantage] actual_resp_len <= 0")
            valid_step_len = min(step_len, actual_resp_len)
            end_idx = prompt_length + valid_step_len
            padded_step_ids[:, prompt_length:end_idx] = step_ids_tensor[:, :valid_step_len]
        else:
            logger.warning("[compute_advantage v4] step_ids missing; falling back to pure outcome GRPO.")
            prompt_length = 0

        reward_scores_obj = data.non_tensor_batch.get("reward_scores", None)

        per_step_api: List[List[float]] = []
        per_step_rep: List[List[float]] = []
        per_step_fmt: List[List[float]] = []
        num_steps_per_traj: List[int] = []

        if reward_scores_obj is not None:
            for item in reward_scores_obj:
                api_list = list(item.get("step_api_rewards", []) or [])
                rep_list = list(item.get("step_repetition_rewards", []) or [])
                fmt_list = list(item.get("step_format_rewards", []) or [])
                n = max(len(api_list), len(rep_list), len(fmt_list))
                api_list = api_list + [0.0] * (n - len(api_list))
                rep_list = rep_list + [0.0] * (n - len(rep_list))
                fmt_list = fmt_list + [0.0] * (n - len(fmt_list))
                per_step_api.append(api_list)
                per_step_rep.append(rep_list)
                per_step_fmt.append(fmt_list)
                num_steps_per_traj.append(n)
        else:
            for _ in range(bsz):
                per_step_api.append([])
                per_step_rep.append([])
                per_step_fmt.append([])
                num_steps_per_traj.append(0)

        api_reward_tensor_current = data.batch.get("api_reward_tensor", None)
        if (
            api_reward_tensor_current is not None
            and step_ids_tensor is not None
            and reward_scores_obj is not None
        ):
            response_lengths_for_gather = data.batch["attention_mask"][:, prompt_length:].sum(dim=1)
            api_from_tensor = _gather_per_step_rewards(
                reward_tensor=api_reward_tensor_current,
                step_ids=step_ids_tensor,
                prompt_length=prompt_length,
                response_lengths=response_lengths_for_gather,
                num_steps_per_traj=num_steps_per_traj,
            )
            for b in range(bsz):
                if len(api_from_tensor[b]) == len(per_step_api[b]):
                    per_step_api[b] = api_from_tensor[b]

        alpha_base = float(config.get("modulation_alpha", 0.6)) if config is not None else 0.6
        warmup_steps = float(config.get("modulation_warmup_steps", 0)) if config is not None else 0
        if warmup_steps > 0 and global_steps < warmup_steps:
            alpha = 0.0
        elif warmup_steps > 0 and global_steps < 2 * warmup_steps:
            alpha = alpha_base * (global_steps - warmup_steps) / warmup_steps
        else:
            alpha = alpha_base
        beta = float(config.get("modulation_beta", 0.8)) if config is not None else 0.8
        gamma = float(config.get("modulation_gamma", 0.3)) if config is not None else 0.3
        pgna_delta = float(config.get("pgna_delta", 0.15)) if config is not None else 0.15
        pgna_neutral_threshold = float(config.get("pgna_neutral_threshold", 0.05)) if config is not None else 0.05

        w_outcome = 1.0
        w_api = 1.0
        w_rep = 1.0
        w_fmt = 1.0
        if config is not None:
            w_outcome = float(config.get("w_outcome", 1.0))
            w_api = float(config.get("w_api", 1.0))
            w_rep = float(config.get("w_rep", 1.0))
            w_fmt = float(config.get("w_fmt", 1.0))
        if override_weights:
            w_api = float(override_weights.get("w_api", w_api))
            w_rep = float(override_weights.get("w_rep", w_rep))
            w_fmt = float(override_weights.get("w_fmt", w_fmt))

        per_step_r_raw: List[List[float]] = []
        per_step_r_soft: List[List[float]] = []
        per_step_r_hard: List[List[float]] = []
        for b in range(bsz):
            n = num_steps_per_traj[b]
            raw_list = [0.0] * n
            soft_list = [0.0] * n
            hard_list = [0.0] * n
            for s in range(n):
                a = per_step_api[b][s] if s < len(per_step_api[b]) else 0.0
                r = per_step_rep[b][s] if s < len(per_step_rep[b]) else 0.0
                f = per_step_fmt[b][s] if s < len(per_step_fmt[b]) else 0.0
                raw = w_api * a + w_rep * r + w_fmt * f
                soft = max(-1.0, min(1.0, raw))
                hard = raw - soft
                raw_list[s] = raw
                soft_list[s] = soft
                hard_list[s] = hard
            per_step_r_raw.append(raw_list)
            per_step_r_soft.append(soft_list)
            per_step_r_hard.append(hard_list)

        # Step 5: outcome advantage — group mean centering; optional GRPO-style /std (verl compute_grpo_outcome_advantage)
        outcome_tensor = data.batch.get("outcome_reward_tensor", data.batch["token_level_rewards"])
        outcome_scores = outcome_tensor.sum(dim=-1)
        outcome_adv_scalar = torch.zeros_like(outcome_scores)
        grpo_eps = 1e-6
        if config is not None:
            grpo_eps = float(config.get("grpo_outcome_std_epsilon", 1e-6))

        id2idxs = defaultdict(list)
        for i in range(bsz):
            id2idxs[uid_index[i]].append(i)

        for uid, idxs in id2idxs.items():
            g_scores = outcome_scores[idxs]
            g_mean = g_scores.mean()
            g_adv = g_scores - g_mean
            if norm_adv_by_std_in_grpo:
                # Match verl: z-score within prompt group. Tiny std → large |z| before clamp (noise amplification risk).
                g_std = torch.std(g_scores, unbiased=(g_scores.numel() > 1))
                g_adv = g_adv / (g_std + grpo_eps)

            g_adv = torch.clamp(g_adv, min=-_egpo_outcome_adv_clamp, max=_egpo_outcome_adv_clamp).float()
            for local_i, global_idx in enumerate(idxs):
                outcome_adv_scalar[global_idx] = g_adv[local_i]

        # Step 5.5: PGNA (Process-Guided Neutral Advantage)
        # For neutral groups (|A_o| < threshold), use process quality to differentiate trajectories.
        # efficiency = sum(max(0, r_soft_i)) / n_steps — within-group Spearman ≈ 0.527 with outcome.
        per_traj_efficiency = []
        for b in range(bsz):
            n = num_steps_per_traj[b]
            if n == 0:
                per_traj_efficiency.append(0.0)
            else:
                pos_sum = sum(max(0.0, v) for v in per_step_r_soft[b])
                per_traj_efficiency.append(pos_sum / n)

        pgna_adv = [0.0] * bsz
        stat_pgna_activated_groups = 0
        stat_pgna_activated_trajs = 0
        if pgna_delta > 0:
            for uid, idxs in id2idxs.items():
                neutral_idxs = [i for i in idxs if abs(float(outcome_adv_scalar[i].item())) < pgna_neutral_threshold]
                if len(neutral_idxs) < 2:
                    continue
                effs = [per_traj_efficiency[i] for i in neutral_idxs]
                eff_std = (sum((e - sum(effs)/len(effs))**2 for e in effs) / len(effs)) ** 0.5
                if eff_std < 0.01:
                    continue
                stat_pgna_activated_groups += 1
                eff_mean = sum(effs) / len(effs)
                for local_i, global_idx in enumerate(neutral_idxs):
                    a_proc = max(-pgna_delta, min(pgna_delta, effs[local_i] - eff_mean))
                    pgna_adv[global_idx] = a_proc
                    stat_pgna_activated_trajs += 1

        per_step_advantage: List[List[float]] = []
        per_step_soft_modulation: List[List[float]] = []
        per_step_hard_penalty: List[List[float]] = []
        mean_r_soft_per_traj: List[float] = []

        stat_soft_min, stat_soft_max = [], []
        stat_hard_sum = []
        stat_cross_zero_count = 0
        stat_total_steps_with_reward = 0

        for b in range(bsz):
            n = num_steps_per_traj[b]
            if n == 0:
                per_step_advantage.append([])
                per_step_soft_modulation.append([])
                per_step_hard_penalty.append([])
                mean_r_soft_per_traj.append(0.0)
                continue

            A_o = float(outcome_adv_scalar[b].item())
            A_pgna = pgna_adv[b]
            A_eff = A_pgna if (abs(A_o) < pgna_neutral_threshold and A_pgna != 0.0) else A_o
            sign_A = 1.0 if A_eff > 0 else (-1.0 if A_eff < 0 else 0.0)

            r_soft_list = per_step_r_soft[b]
            r_hard_list = per_step_r_hard[b]
            mean_r_soft = sum(r_soft_list) / n if n > 0 else 0.0
            mean_r_soft_per_traj.append(mean_r_soft)

            step_adv = [0.0] * n
            step_soft = [0.0] * n
            step_hard = [0.0] * n
            for s in range(n):
                r_s = r_soft_list[s]
                delta = alpha * sign_A * (r_s if _egpo_no_mean_center else (r_s - mean_r_soft))
                soft_part = A_eff * (1.0 + delta)
                floor_part = gamma * (r_s - mean_r_soft)
                hard_part = 0.0
                step_soft[s] = soft_part
                step_hard[s] = hard_part
                step_adv[s] = soft_part + floor_part + hard_part

                if r_s != 0.0:
                    stat_total_steps_with_reward += 1
                    if A_eff > 0 and step_adv[s] < 0:
                        stat_cross_zero_count += 1
                    elif A_eff < 0 and step_adv[s] > 0:
                        stat_cross_zero_count += 1

            per_step_advantage.append(step_adv)
            per_step_soft_modulation.append(step_soft)
            per_step_hard_penalty.append(step_hard)
            if step_adv:
                stat_soft_min.append(min(step_adv))
                stat_soft_max.append(max(step_adv))
            stat_hard_sum.append(sum([beta * h for h in r_hard_list]))

        step_adv_clamp = 10.0 / max(w_outcome, 1.0)
        per_step_advantage = [
            [max(-step_adv_clamp, min(step_adv_clamp, v)) for v in traj]
            for traj in per_step_advantage
        ]
        if padded_step_ids is not None:
            response_lengths = data.batch["attention_mask"][:, prompt_length:].sum(dim=1)
            step_adv_token = _broadcast_per_step_to_tokens(
                per_step_advantage,
                step_ids_tensor,
                prompt_length,
                response_lengths,
                full_seq_len,
                device,
            )
            for b in range(bsz):
                if num_steps_per_traj[b] == 0:
                    resp_len = int(response_lengths[b].item())
                    resp_end = min(prompt_length + resp_len, full_seq_len)
                    if resp_end > prompt_length:
                        step_adv_token[b, prompt_length:resp_end] = outcome_adv_scalar[b]
            final_advantages = w_outcome * step_adv_token * loss_mask
        else:
            outcome_expanded = outcome_adv_scalar.unsqueeze(1).expand_as(loss_mask)
            final_advantages = w_outcome * outcome_expanded * loss_mask

        valid_mask = loss_mask.bool()
        valid_advs = final_advantages[valid_mask]
        if valid_advs.numel() > 0:
            valid_advs = torch.nan_to_num(valid_advs, nan=0.0, posinf=10.0, neginf=-10.0)
            valid_advs = torch.clamp(valid_advs, min=-10.0, max=10.0)
            final_advantages[valid_mask] = valid_advs

        data.batch["advantages"] = final_advantages

        # Step 9: returns
        returns_tensor = outcome_tensor.clone()
        for tensor_name in ("api_reward_tensor", "rep_reward_tensor", "fmt_reward_tensor"):
            rt = data.batch.get(tensor_name, None)
            if rt is not None:
                if rt.shape != returns_tensor.shape:
                    raise ValueError(
                        f"[compute_advantage] {tensor_name} shape mismatch"
                    )
                returns_tensor = returns_tensor + rt
        returns_tensor = torch.nan_to_num(returns_tensor, nan=0.0, posinf=10.0, neginf=-10.0)
        data.batch["returns"] = returns_tensor

        try:
            monitor = {
                "adv_modulation/norm_adv_by_std_in_grpo": (
                    1.0 if norm_adv_by_std_in_grpo else 0.0
                ),
                "adv_modulation/alpha": alpha,
                "adv_modulation/beta": beta,
                "adv_modulation/gamma": gamma,
                "adv_modulation/steps_with_reward": stat_total_steps_with_reward,
                "adv_modulation/cross_zero_steps": stat_cross_zero_count,
                "adv_modulation/cross_zero_ratio": (
                    stat_cross_zero_count / max(1, stat_total_steps_with_reward)
                ),
                "adv_modulation/step_adv_max": (
                    float(max(stat_soft_max)) if stat_soft_max else 0.0
                ),
                "adv_modulation/step_adv_min": (
                    float(min(stat_soft_min)) if stat_soft_min else 0.0
                ),
                "adv_modulation/hard_penalty_sum_mean": (
                    float(np.mean(stat_hard_sum)) if stat_hard_sum else 0.0
                ),
                "adv_modulation/pgna_delta": pgna_delta,
                "adv_modulation/pgna_activated_groups": stat_pgna_activated_groups,
                "adv_modulation/pgna_activated_trajs": stat_pgna_activated_trajs,
            }
            if data.meta_info is None:
                data.meta_info = {}
            if "metrics" not in data.meta_info:
                data.meta_info["metrics"] = {}
            data.meta_info["metrics"].update(monitor)
        except Exception as e:
            logger.debug(f"[adv v4] monitor write failed: {e}")

        # ====================================================================
        # ====================================================================
        if traj_uid_list is not None and len(traj_uid_list) == bsz:
            try:
                outcome_adv_list = outcome_adv_scalar.cpu().tolist()
                trajectory_logger.attach_advantage_stages(
                    traj_uids=traj_uid_list,
                    per_step_r_raw=per_step_r_raw,
                    per_step_r_soft=per_step_r_soft,
                    per_step_r_hard=per_step_r_hard,
                    outcome_adv_scalar=outcome_adv_list,
                    mean_r_soft_per_traj=mean_r_soft_per_traj,
                    per_step_soft_modulation=per_step_soft_modulation,
                    per_step_hard_penalty=per_step_hard_penalty,
                    per_step_final_advantage=per_step_advantage,
                    alpha=alpha,
                    beta=beta,
                )
            except Exception as e:
                logger.warning(f"[trajectory_logger] attach_advantage_stages failed: {e}")

        return data

    adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
    adv_kwargs = {
        "token_level_rewards": data.batch["token_level_rewards"],
        "response_mask": data.batch["response_mask"],
        "config": config,
    }
    if "uid" in data.non_tensor_batch:
        adv_kwargs["index"] = data.non_tensor_batch["uid"]
    if "reward_baselines" in data.batch:
        adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]

    advantages, returns = adv_estimator_fn(**adv_kwargs)
    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    return data


# =============================================================================
# =============================================================================

def _parse_metadata(raw) -> dict:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return {}
    if isinstance(raw, dict):
        return raw
    return {}


class AnyToolAgentRayPPOTrainer(RayPPOTrainer):


    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict,
        resource_pool_manager: ResourcePoolManager,
        train_task_manager: TaskManager,
        val_task_manager: TaskManager,
        ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        collate_fn=None,
        shuffle_trainset: bool = False,
        device_name="cuda",
        hindsight_manager: Optional[Any] = None,
    ):
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping
        else:
            logger.warning("[Hybrid Engine] Disabled.")

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager

        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping

        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name
        self.validation_generations_logger = ValidationGenerationsLogger()

        self.training_monitor = training_monitor

        self.ref_in_actor = config.actor_rollout_ref.model.get("lora_rank", 0) > 0

        if config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(config.algorithm.kl_ctrl)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
            AdvantageEstimator.GRPO,
            AdvantageEstimator.GRPO_PASSK,
            AdvantageEstimator.REINFORCE_PLUS_PLUS,
            AdvantageEstimator.REMAX,
            AdvantageEstimator.RLOO,
            AdvantageEstimator.OPO,
            AdvantageEstimator.REINFORCE_PLUS_PLUS_BASELINE,
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()

        self.env_manager: Optional[ParallelEnvManager] = None
        self.thread_pool: Optional[ThreadPoolExecutor] = None

        self.train_task_manager = train_task_manager
        self.val_task_manager = val_task_manager
        self._collate_fn = collate_fn

        self.llm_client = None
        if hasattr(self.config, "attribution_driven_credit_assignment"):
            try:
                self.llm_client = DashScopeClient()
                logger.info("LLM Client initialized for ADCA/Hindsight.")
            except Exception as e:
                logger.warning(f"Failed to initialize LLM Client: {e}")

        self._create_dataloader_from_manager(collate_fn, shuffle_trainset)
        self.hindsight_manager = hindsight_manager

        self._api_converged_count: int = 0
        self._api_anneal_start_step: Optional[int] = None

        rollout_dir = self.config.trainer.get("rollout_data_dir", None) or "./logs"
        self._wandb_log_path = os.path.join(rollout_dir, "wandb_full.jsonl")
        self._debug_bundle_dir = self.config.trainer.get(
            "debug_bundle_dir", "./latest_training_debug_bundle"
        )
        try:
            os.makedirs(os.path.dirname(self._wandb_log_path), exist_ok=True)
            logger.info(f"[wandb local dump] writing to {self._wandb_log_path}")
            tl_dir = os.path.join(rollout_dir, "tl")
            trajectory_logger.set_output_dir(tl_dir)
        except Exception as e:
            logger.warning(f"[wandb local dump] mkdir failed: {e}")

    def _copy_debug_artifact(self, src: Optional[str], dst_name: str) -> bool:
        if not src or not os.path.exists(src):
            return False
        try:
            os.makedirs(self._debug_bundle_dir, exist_ok=True)
            dst = os.path.join(self._debug_bundle_dir, dst_name)
            tmp = f"{dst}.tmp"
            shutil.copy2(src, tmp, follow_symlinks=True)
            os.replace(tmp, dst)
            return True
        except Exception as e:
            logger.debug(f"[debug bundle] copy {src} -> {dst_name} failed: {e}")
            return False

    def _sync_latest_debug_bundle(
        self,
        latest_rollout_path: Optional[str] = None,
        latest_rollout_task_path: Optional[str] = None,
    ) -> None:
        """Refresh a fixed-name debug bundle after each training batch."""
        try:
            rollout_dir = self.config.trainer.get("rollout_data_dir", None)
            val_dir = self.config.trainer.get("validation_data_dir", None)

            self._copy_debug_artifact("./logs/current_run/latest.log", "01-latest.log")
            self._copy_debug_artifact("./logs/current_run/latest_stats.txt", "02-latest_stats.txt")
            self._copy_debug_artifact(self._wandb_log_path, "03-wandb_full.jsonl")
            self._copy_debug_artifact(str(training_monitor.step_log_file), "04-monitor_steps.jsonl")
            self._copy_debug_artifact(str(training_monitor.alerts_file), "05-alerts.log")
            self._copy_debug_artifact(str(trajectory_logger.batch_file), "06-batch_summary.jsonl")
            self._copy_debug_artifact(str(trajectory_logger.traj_file), "07-trajectories.jsonl")

            latest_val = _latest_file_in_dir(val_dir, suffix=".jsonl")
            self._copy_debug_artifact(latest_val, "08-latest_validation.jsonl")

            latest_rollout = latest_rollout_path or _latest_file_in_dir(rollout_dir, suffix=".jsonl")
            self._copy_debug_artifact(latest_rollout, "09-latest_rollout.jsonl")

            latest_task = latest_rollout_task_path or _latest_file_in_dir(rollout_dir, prefix="task_", suffix=".jsonl")
            self._copy_debug_artifact(latest_task, "10-latest_rollout_task.jsonl")

            manifest = {
                "step": int(self.global_steps),
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "debug_bundle_dir": self._debug_bundle_dir,
                "rollout_data_dir": rollout_dir,
                "validation_data_dir": val_dir,
            }
            os.makedirs(self._debug_bundle_dir, exist_ok=True)
            manifest_path = os.path.join(self._debug_bundle_dir, "MANIFEST.json")
            tmp_path = f"{manifest_path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
                f.write("\n")
            os.replace(tmp_path, manifest_path)
        except Exception as e:
            logger.debug(f"[debug bundle] sync failed: {e}")

    def init_workers(self):

        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {
            pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()
        }

        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role="actor_rollout",
            )
            self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
        else:
            if Role.ActorRollout in self.role_worker_mapping:
                resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
                actor_rollout_cls = RayClassWithInitArgs(
                    cls=self.role_worker_mapping[Role.ActorRollout],
                    config=self.config.actor_rollout_ref,
                    role="actor_rollout",
                )
                self.resource_pool_to_cls[resource_pool]["actor_rollout"] = actor_rollout_cls
            else:
                logger.warning("ActorRollout not in role_worker_mapping under non-hybrid mode.")

        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.Critic], config=self.config.critic
            )
            self.resource_pool_to_cls[resource_pool]["critic"] = critic_cls

        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role="ref",
            )
            self.resource_pool_to_cls[resource_pool]["ref"] = ref_policy_cls

        if self.use_rm:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model
            )
            self.resource_pool_to_cls[resource_pool]["rm"] = rm_cls

        all_wg = {}
        wg_kwargs = {}
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = (
                self.config.trainer.ray_wait_register_center_timeout
            )

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                device_name=self.device_name,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg["critic"]
            self.critic_wg.init_model()
        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg["ref"]
            self.ref_policy_wg.init_model()
        if self.use_rm:
            self.rm_wg = all_wg["rm"]
            self.rm_wg.init_model()

        self.actor_rollout_wg = all_wg["actor_rollout"]
        self.actor_rollout_wg.init_model()

        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            from anytool_agent.module.trainer.ae_async_llm_server_manager import BaAsyncLLMServerManager
            self.async_rollout_mode = True
            self.async_rollout_manager = BaAsyncLLMServerManager(
                config=self.config,
                worker_group=self.actor_rollout_wg,
            )

        self.reward_fn = parse_reward_from_dataproto
        self.val_reward_fn = parse_reward_from_dataproto

        self.env_manager = ParallelEnvManager(
            config=self.config,
            async_rollout_manager=self.async_rollout_manager,
            max_parallel=self.config.actor_rollout_ref.rollout.max_env_worker,
            max_task_retries=self.config.actor_rollout_ref.rollout.get("max_task_retries", 6),
        )
        self.thread_pool = ThreadPoolExecutor(max_workers=self.config.thread_pool.max_workers)
        self.exp_manager = ExperienceManager(config=self.config)

    def _compute_api_annealing_weights(self, batch) -> dict:
        return {}

    def _update_curriculum(self, batch) -> None:
        curriculum_cfg = self.config.algorithm.get("curriculum", {})
        if not curriculum_cfg.get("enable", False):
            return

        mixture = getattr(self.train_task_manager, "_mixture_strategy", None)
        if mixture is None or not hasattr(mixture, "set_current_step"):
            return

        if hasattr(self, "total_training_steps"):
            total_steps = self.total_training_steps
        elif hasattr(self, "train_dataset") and hasattr(self.config.trainer, "total_epochs"):
            try:
                dataset_size = getattr(self.train_dataset, "dataset_size", 1000)
                batch_size = self.config.data.train_batch_size
                epochs = self.config.trainer.total_epochs
                total_steps = (dataset_size // batch_size) * epochs
            except Exception:
                total_steps = 100
        else:
            total_steps = 100

        should_rebuild = mixture.set_current_step(self.global_steps, total_steps)
        if should_rebuild:
            logger.info(
                f"[Curriculum] Step {self.global_steps}: cross_ratio → "
                f"{mixture.current_cross_ratio:.2f}. Rebuilding DataLoader..."
            )
            self.train_dataset.update()
            self.train_dataloader = StatefulDataLoader(
                dataset=self.train_dataset,
                batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
                num_workers=self.config.data.get("dataloader_num_workers", 8),
                drop_last=True,
                collate_fn=self._collate_fn,
                sampler=create_rl_sampler(self.config.data, self.train_dataset),
            )

    def _create_dataloader_from_manager(self, collate_fn, shuffle_trainset: bool = True):
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn
            collate_fn = default_collate_fn

        from verl.trainer.main_ppo import create_rl_dataset
        env_client = EnvClient(self.config.env_service.env_url)

        if self.config.data.train_files is not None:
            train_seed_dataset = create_rl_dataset(
                self.config.data.train_files, self.config.data, self.tokenizer, self.processor
            )
            assert isinstance(train_seed_dataset, RLHFDataset)
            self.train_task_manager.load_tasks_from_dataset(
                train_seed_dataset, env_type=self.config.env_service.env_type
            )
        else:
            self.train_task_manager.load_tasks_from_environment(
                env_client, env_type=self.config.env_service.env_type, split="train"
            )
            # Mixed mode only: keep pure BFCL runs independent when env_type == "bfcl".
            if (
                self.config.env_service.get("enable_bfcl", False)
                and self.config.env_service.env_type != "bfcl"
            ):
                try:
                    self.train_task_manager.load_tasks_from_environment(
                        env_client, env_type="bfcl", split="train", grader_override="bfcl_process"
                    )
                    logger.info("[BFCL] Loaded BFCL train tasks")
                except Exception as e:
                    logger.warning(f"[BFCL] Failed to load BFCL train tasks: {e}")

        if self.config.data.val_files is not None:
            val_seed_dataset = create_rl_dataset(
                self.config.data.val_files, self.config.data, self.tokenizer, self.processor
            )
            assert isinstance(val_seed_dataset, RLHFDataset)
            self.val_task_manager.load_tasks_from_dataset(
                val_seed_dataset, env_type=self.config.env_service.env_type
            )
        else:
            num_loaded_val_tasks = 0
            if (
                "val_on_test" in os.environ.get("DEBUG_ARG", "")
                or (
                    self.config.data.val_type == "test_normal"
                    and self.config.env_service.env_type == "appworld"
                )
            ):
                logger.warning("using test_normal as val dataset")
                num_loaded_val_tasks += self.val_task_manager.load_tasks_from_environment(
                    env_client, env_type=self.config.env_service.env_type, split="test_normal"
                )
            else:
                # AppWorld checkpoint selection uses the official dev split (Table 7).
                # BFCL checkpoint selection uses a synthetic holdout ("val").
                # BFCL final numbers use the official instances ("eval").
                env_type = self.config.env_service.env_type
                val_type = str(self.config.data.get("val_type", "val"))
                if env_type == "appworld":
                    val_splits = ["dev"]
                elif env_type == "bfcl" and val_type in ("eval", "test", "official"):
                    val_splits = ["eval"]
                else:
                    val_splits = ["val"]
                for split in val_splits:
                    try:
                        num_loaded_val_tasks += self.val_task_manager.load_tasks_from_environment(
                            env_client, env_type=self.config.env_service.env_type, split=split
                        )
                    except Exception:
                        logger.warning(f"failed to load val dataset, split={split}")
            # Mixed mode only: pure BFCL validation is already loaded above.
            if (
                self.config.env_service.get("enable_bfcl", False)
                and self.config.env_service.env_type != "bfcl"
            ):
                try:
                    bfcl_val_count = self.val_task_manager.load_tasks_from_environment(
                        env_client, env_type="bfcl", split="val", grader_override="bfcl_process"
                    )
                    num_loaded_val_tasks += bfcl_val_count
                    logger.info(f"[BFCL] Loaded {bfcl_val_count} BFCL val tasks")
                except Exception as e:
                    logger.warning(f"[BFCL] Failed to load BFCL val tasks: {e}")
            assert num_loaded_val_tasks > 0

        self.train_dataset = FullDataset(
            self.train_task_manager,
            self.train_task_manager._mixture_strategy,
            self.train_task_manager._reward_config,
            self.config.task_manager.train_data_path,
            tokenizer=self.tokenizer,
            config=self.config.data,
            processor=self.processor,
        )
        self.val_dataset = FullDataset(
            self.val_task_manager,
            self.val_task_manager._mixture_strategy,
            self.val_task_manager._reward_config,
            cache_path=None,
            tokenizer=self.tokenizer,
            config=self.config.data,
            processor=self.processor,
        )

        assert not isinstance(self.train_dataset, AutoReloadDataset)
        assert not isinstance(self.val_dataset, AutoReloadDataset)

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            drop_last=True,
            collate_fn=collate_fn,
            sampler=create_rl_sampler(self.config.data, self.train_dataset),
        )

        val_batch_size = self.config.data.val_batch_size
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data.get("dataloader_num_workers", 8),
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.val_dataloader) >= 1

        if not isinstance(self.train_dataset, IterableDataset):
            total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
            print(f"Size of train dataloader: {len(self.train_dataloader)}, "
                  f"Size of val dataloader: {len(self.val_dataloader)}")
        else:
            total_training_steps = len(self.train_task_manager.seed_tasks) * self.config.trainer.total_epochs
            print(f"Size of train dataloader: unknown, Size of val dataloader: {len(self.val_dataloader)}")

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config: {e}")

    def _get_attribution_config(self):
        if not hasattr(self.config, "attribution_driven_credit_assignment"):
            return OmegaConf.create({"enable_hindsight": False})
        config = self.config.attribution_driven_credit_assignment
        if not hasattr(config, "api_max_retries"):
            config.api_max_retries = 200
        return config

    def _validate_config(self):
        config = self.config
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes
        if config.actor_rollout_ref.actor.strategy == "megatron":
            model_parallel_size = (
                config.actor_rollout_ref.actor.megatron.tensor_model_parallel_size
                * config.actor_rollout_ref.actor.megatron.pipeline_model_parallel_size
            )
            assert n_gpus % (model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size) == 0
            megatron_dp = n_gpus // (model_parallel_size * config.actor_rollout_ref.actor.megatron.context_parallel_size)
            minimal_bsz = megatron_dp * config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu
        else:
            minimal_bsz = n_gpus

        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % minimal_bsz == 0

        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            settings = {
                "actor_rollout_ref.actor": "micro_batch_size",
                "critic": "micro_batch_size",
                "reward_model": "micro_batch_size",
                "actor_rollout_ref.ref": "log_prob_micro_batch_size",
                "actor_rollout_ref.rollout": "log_prob_micro_batch_size",
            }
            if name in settings:
                param = settings[name]
                param_per_gpu = f"{param}_per_gpu"
                if mbs is None and mbs_per_gpu is None:
                    raise ValueError(f"[{name}] Please set at least one of '{name}.{param}' or '{name}.{param_per_gpu}'.")
                if mbs is not None and mbs_per_gpu is not None:
                    raise ValueError(f"[{name}] You have set both '{name}.{param}' AND '{name}.{param_per_gpu}'.")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            check_mutually_exclusive(
                config.actor_rollout_ref.actor.ppo_micro_batch_size,
                config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                "actor_rollout_ref.actor",
            )
            if self.use_reference_policy:
                check_mutually_exclusive(
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                    config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                    "actor_rollout_ref.ref",
                )
            check_mutually_exclusive(
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                "actor_rollout_ref.rollout",
            )

        if self.use_critic and not config.critic.use_dynamic_bsz:
            check_mutually_exclusive(
                config.critic.ppo_micro_batch_size,
                config.critic.ppo_micro_batch_size_per_gpu,
                "critic",
            )

        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(
                config.reward_model.micro_batch_size,
                config.reward_model.micro_batch_size_per_gpu,
                "reward_model",
            )

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.actor_rollout_ref.actor.ppo_mini_batch_size
            sp_size = config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        assert config.actor_rollout_ref.actor.loss_agg_mode in [
            "token-mean", "seq-mean-token-sum",
            "seq-mean-token-mean", "seq-mean-token-sum-norm",
        ]

        if config.algorithm.use_kl_in_reward and config.actor_rollout_ref.actor.use_kl_loss:
            print("NOTICE: You have both enabled in-reward kl and kl loss.")

        if self.use_critic and not config.critic.use_dynamic_bsz:
            assert config.data.train_batch_size >= config.critic.ppo_mini_batch_size
            sp_size = config.critic.get("ulysses_sequence_parallel_size", 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        if config.actor_rollout_ref.actor.strategy == "fsdp" and (
            config.actor_rollout_ref.actor.get("ulysses_sequence_parallel_size", 1) > 1
            or config.actor_rollout_ref.ref.get("ulysses_sequence_parallel_size", 1) > 1
        ):
            assert config.actor_rollout_ref.model.use_remove_padding

        if self.use_critic and config.critic.strategy == "fsdp":
            if config.critic.get("ulysses_sequence_parallel_size", 1) > 1:
                assert config.critic.model.use_remove_padding

        if config.actor_rollout_ref.rollout.val_kwargs.do_sample:
            assert config.actor_rollout_ref.rollout.temperature > 0

        if config.actor_rollout_ref.rollout.multi_turn.enable:
            assert config.algorithm.adv_estimator in [AdvantageEstimator.GRPO]

        print("[validate_config] All configuration checks passed successfully!")

    def _dump_generations(self, inputs, outputs, scores, reward_extra_infos_dict, dump_path):
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")
        n = len(inputs)
        base_data = {
            "input": inputs, "output": outputs, "score": scores,
            "step": [self.global_steps] * n,
        }
        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v
        lines = []
        for i in range(n):
            entry = {k: v[i] for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False))
        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"Dumped generations to {filename}")

    def _validate(self):
        import time as _time

        def val_log(msg):
            print(f"[{_time.strftime('%H:%M:%S')}] [Validate] {msg}", flush=True)

        val_log(f"Starting validation at step {self.global_steps}...")

        data_source_lst = []
        reward_extra_infos_dict: dict = defaultdict(list)
        sample_inputs = []
        sample_outputs = []
        sample_scores = []
        validation_merged_records = []
        val_data_dir = self.config.trainer.get("validation_data_dir", None)

        for i, test_data in enumerate(self.val_dataloader):
            batch_start_time = _time.time()
            test_batch = DataProto.from_single_dict(test_data)

            if (
                getattr(self.config.reward_model, "enable", False)
                and getattr(self.config.reward_model, "style", "") == "model"
            ):
                return {}

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            for key in ("multi_modal_data", "raw_prompt", "tools_kwargs", "extras"):
                if key in test_batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append(key)

            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }

            if not self.async_rollout_mode:
                raise NotImplementedError

            self.async_rollout_manager.wake_up()
            tasks = [
                Task(
                    task_id=test_gen_batch.non_tensor_batch["extras"][j]["task_id"],
                    query=test_gen_batch.non_tensor_batch["extras"][j]["new_query"],
                    env_type=test_gen_batch.non_tensor_batch["extras"][j].get(
                        "env_type", self.config.env_service.env_type
                    ),
                    open_query=test_gen_batch.non_tensor_batch["extras"][j]["open_query"],
                    evaluator=test_gen_batch.non_tensor_batch["extras"][j].get("evaluator", "env"),
                    ground_truth=test_gen_batch.non_tensor_batch["extras"][j].get("ground_truth"),
                    metadata=_parse_metadata(test_gen_batch.non_tensor_batch["extras"][j].get("metadata", {})),
                )
                for j in range(len(test_gen_batch))
            ]
            task_exp_configs = self.exp_manager.get_complete_exp_configs(tasks, mode="validate")

            val_log(f"Batch {i}: Rollout ({len(tasks)} tasks)...")
            trajectories = self.env_manager.rollout(
                tasks, task_exp_configs, mode="validate", epoch=f"test.1.{i}"
            )
            val_log(f"Batch {i}: Rollout Finished. Count: {len(trajectories)}")

            total_reward_per_traj = [
                sum(getattr(step, "reward", 0.0) for step in traj.steps if hasattr(step, "reward"))
                for traj in trajectories
            ]
            avg_reward = np.mean(total_reward_per_traj) if total_reward_per_traj else 0.0
            success_rate = (
                sum(1 for r in total_reward_per_traj if r > 0) / len(total_reward_per_traj)
                if total_reward_per_traj else 0.0
            )
            val_log(f"Validation: Avg Reward: {avg_reward:.3f}, Success Rate: {success_rate:.3f}")

            test_output_gen_batch = self.env_manager.to_dataproto(trajectories)
            self.async_rollout_manager.sleep()

            input_ids = test_output_gen_batch.batch["prompts"]
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            _env_type = self.config.env_service.get("env_type", "")
            if _env_type in ("tau2",):
                _gid = test_output_gen_batch.batch.get("group_ids", None)
                _gid_list = _gid.tolist() if _gid is not None else []
                _val_group_keys = []
                for _idx in range(len(input_texts)):
                    if _idx < len(_gid_list):
                        _tk = int(_gid_list[_idx])
                    elif _idx < len(tasks):
                        _tk = _idx
                    else:
                        _tk = _idx % len(tasks) if tasks else 0
                    _val_group_keys.append(tasks[_tk].task_id)
                sample_inputs.extend(_val_group_keys)
            else:
                sample_inputs.extend(input_texts)

            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch.non_tensor_batch["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
            )
            test_batch = union_gen_batch_via_task_id(tasks, test_batch, test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            batch_reward_extra_infos = {"reward": scores}
            reward_extra_infos_dict["reward"].extend(scores)
            outcome_scores = [
                float(item.get("outcome", 0.0))
                for item in test_batch.non_tensor_batch.get("reward_scores", [])
            ]
            if len(outcome_scores) == len(scores):
                batch_reward_extra_infos["acc"] = outcome_scores
                reward_extra_infos_dict["acc"].extend(outcome_scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    batch_reward_extra_infos[key] = lst
                    reward_extra_infos_dict[key].extend(lst)

            if val_data_dir:
                group_ids = test_output_gen_batch.batch.get("group_ids", None)
                group_ids_list = group_ids.tolist() if group_ids is not None else []
                rollout_ids = test_output_gen_batch.non_tensor_batch.get("rollout_ids", [])
                traj_by_key = {
                    (int(getattr(t, "data_id", -1)), int(getattr(t, "rollout_id", -1))): t
                    for t in trajectories
                }
                for idx, (score, inp_txt, out_txt) in enumerate(
                    zip(scores, input_texts, output_texts)
                ):
                    if idx < len(group_ids_list):
                        task_idx = int(group_ids_list[idx])
                    else:
                        fallback_traj = trajectories[idx] if idx < len(trajectories) else None
                        task_idx = int(getattr(fallback_traj, "data_id", idx % len(tasks)))
                    rollout_id = int(rollout_ids[idx]) if idx < len(rollout_ids) else -1
                    traj = traj_by_key.get((task_idx, rollout_id))
                    if traj is None and idx < len(trajectories):
                        traj = trajectories[idx]
                    task = tasks[task_idx]
                    traj_steps = getattr(traj, "steps", []) if traj is not None else []
                    traj_metadata = getattr(traj, "metadata", {}) or {}
                    record = {
                        "step": self.global_steps,
                        "batch_index": i,
                        "sample_index": idx,
                        "task_sample_index": task_idx,
                        "rollout_id": rollout_id,
                        "input": inp_txt,
                        "output": out_txt,
                        "score": score,
                        "task_id": task.task_id,
                        "query": task.query,
                        "ground_truth": getattr(task, "ground_truth", "N/A"),
                        "interaction_trace": [
                            {
                                "order": step_i,
                                "action": s.action if hasattr(s, "action") else str(s),
                                "observation": s.observation if hasattr(s, "observation") else str(s),
                                "reward": s.reward if hasattr(s, "reward") else 0.0,
                                "is_terminal": s.done if hasattr(s, "done") else False,
                            }
                            for step_i, s in enumerate(traj_steps)
                        ],
                        "error_info": traj_metadata.get("error", None),
                        "termination_reason": "success" if bool(getattr(traj, "is_successful", False)) else "failed",
                        **{k: v[idx] for k, v in batch_reward_extra_infos.items() if len(v) > idx},
                    }
                    validation_merged_records.append(record)

            data_source_lst.append(
                test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0])
            )
            val_log(f"Batch {i} Finished. Cost: {_time.time() - batch_start_time:.2f}s")

        self._maybe_log_val_generations(
            inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores
        )

        if val_data_dir and validation_merged_records:
            save_path = os.path.join(val_data_dir, f"{self.global_steps}.jsonl")
            try:
                os.makedirs(val_data_dir, exist_ok=True)
                with open(save_path, "w", encoding="utf-8") as f:
                    for record in validation_merged_records:
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                logger.info(f"Saved merged validation traces to {save_path}")
            except Exception as e:
                print(f"Failed to save validation traces: {e}")

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores)

        data_sources = np.concatenate(data_source_lst, axis=0)
        data_src2var2metric2val = process_validation_metrics(
            data_sources, sample_inputs, reward_extra_infos_dict
        )
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                has_mean_all = "mean_all" in metric2val
                n_max = max(
                    [int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys() if "@" in name]
                ) if any("@" in n for n in metric2val.keys()) else 0
                for metric_name, metric_val in metric2val.items():
                    if metric_name == "mean_all":
                        metric_sec = "val-core" if var_name == core_var else "val-aux"
                    elif (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                        and not has_mean_all
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        val_log("Validation Complete.")
        return metric_dict

    def initialize_exp_pool(self):
        for i, test_data in enumerate(self.val_dataloader):
            test_batch = DataProto.from_single_dict(test_data)
            if (
                getattr(self.config.reward_model, "enable", False)
                and getattr(self.config.reward_model, "style", "") == "model"
            ):
                return {}

            batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
            for key in ("multi_modal_data", "raw_prompt", "tools_kwargs", "extras"):
                if key in test_batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append(key)
            test_gen_batch = test_batch.pop(
                batch_keys=batch_keys_to_pop,
                non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
            )
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
            }

            if not self.async_rollout_mode:
                raise NotImplementedError

            self.async_rollout_manager.wake_up()
            tasks = [
                Task(
                    task_id=test_gen_batch.non_tensor_batch["extras"][k]["task_id"],
                    query=test_gen_batch.non_tensor_batch["extras"][k]["new_query"],
                    env_type=test_gen_batch.non_tensor_batch["extras"][k].get(
                        "env_type", self.config.env_service.env_type
                    ),
                    open_query=test_gen_batch.non_tensor_batch["extras"][k]["open_query"],
                    evaluator=test_gen_batch.non_tensor_batch["extras"][k].get("evaluator", "env"),
                    ground_truth=test_gen_batch.non_tensor_batch["extras"][k].get("ground_truth"),
                    metadata=_parse_metadata(test_gen_batch.non_tensor_batch["extras"][k].get("metadata", {})),
                )
                for k in range(len(test_gen_batch))
            ]
            task_exp_configs = self.exp_manager.get_complete_exp_configs(tasks, mode="validate")
            trajectories = self.env_manager.rollout(
                tasks, task_exp_configs, mode="validate", epoch=f"test.1.{i}"
            )
            self.async_rollout_manager.sleep()
            self.exp_manager.summarize_in_batch(trajectories)
        return

    # =========================================================================
    # =========================================================================

    def fit(self):









        from omegaconf import OmegaConf as _OC
        import time as _time
        from anytool_agent.utils.tracking import Tracking

        def main_log(msg):
            print(f"[{_time.strftime('%H:%M:%S')}] [MainLoop] {msg}", flush=True)

        if self.config.task_manager.get("generate_task_only", False):
            main_log(" 'generate_task_only' mode. Initializing Generation Sequence...")
            if "GEN_OUTPUT_DIR" in os.environ:
                isolation_dir = os.environ["GEN_OUTPUT_DIR"]
                os.makedirs(isolation_dir, exist_ok=True)
            else:
                timestamp_str = _time.strftime("%Y%m%d_%H%M%S")
                dir_prefix = self.config.get("gen_output_prefix", "gen_")
                isolation_dir = os.path.join(os.getcwd(), f"{dir_prefix}{timestamp_str}")
                os.makedirs(isolation_dir, exist_ok=True)
                os.environ["GEN_OUTPUT_DIR"] = isolation_dir
            main_log(f" Output directory: {isolation_dir}")
            try:
                self.train_dataset.reload_new_task()
                self.train_dataset.save_to_file()
                main_log(f" Generation complete. Saved to {isolation_dir}")
            except Exception as e:
                main_log(f" Generation failed: {e}")
                raise
            return

        logger_obj = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=_OC.to_container(self.config, resolve=True),
        )

        self.global_steps = 0
        main_log("Starting training fit process...")

        self._load_checkpoint()
        if self.async_rollout_mode:
            self.async_rollout_manager.wake_up()
            self.async_rollout_manager.sleep()

        if self.config.exp_manager.get("init_exp_before_training", False):
            main_log("Initializing experience pool...")
            self.initialize_exp_pool()
            if self.config.exp_manager.get("init_exp_only", False):
                return

        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            main_log("Performing pre-train validation...")
            val_metrics = self._validate()
            assert val_metrics
            print(f"Initial validation metrics: {val_metrics}")
            logger_obj.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training")

        self.global_steps += 1
        last_val_metrics = None

        for epoch in range(self.config.trainer.total_epochs):
            main_log(f"=== Epoch {epoch} ===")

            if hasattr(self.train_task_manager, "load_new_hindsight_tasks"):
                new_count = self.train_task_manager.load_new_hindsight_tasks()
                if new_count > 0:
                    main_log(f" Detected {new_count} new hindsight tasks. Refreshing DataLoader...")
                    self._create_dataloader_from_manager(collate_fn=self._collate_fn, shuffle_trainset=True)
                    progress_bar.total = self.total_training_steps
                    progress_bar.refresh()

            for i, batch_dict in enumerate(self.train_dataloader):
                step_start_time = _time.time()
                main_log(f"Step {self.global_steps} (Epoch {epoch}.{i}): Started.")

                metrics = {}
                timing_raw = {}
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
                non_tensor_batch_keys_to_pop = ["raw_prompt_ids"]
                for key in ("multi_modal_data", "raw_prompt", "tools_kwargs"):
                    if key in batch.non_tensor_batch:
                        non_tensor_batch_keys_to_pop.append(key)

                batch_extras = None
                if "extras" in batch.non_tensor_batch:
                    non_tensor_batch_keys_to_pop.append("extras")
                    batch_extras = deepcopy(batch.non_tensor_batch["extras"])

                gen_batch = batch.pop(
                    batch_keys=batch_keys_to_pop,
                    non_tensor_batch_keys=non_tensor_batch_keys_to_pop,
                )

                is_last_step = self.global_steps >= self.total_training_steps

                with _timer("step", timing_raw):
                    # ----- Rollout -----
                    with _timer("gen", timing_raw):
                        trajectories = []
                        tasks = []
                        num_term_traj = 0
                        num_not_none_traj = 0

                        if not self.async_rollout_mode:
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)
                        else:
                            self.async_rollout_manager.wake_up()
                            tasks = [
                                Task(
                                    task_id=gen_batch.non_tensor_batch["extras"][j]["task_id"],
                                    query=gen_batch.non_tensor_batch["extras"][j]["new_query"],
                                    env_type=gen_batch.non_tensor_batch["extras"][j].get(
                                        "env_type", self.config.env_service.env_type
                                    ),
                                    open_query=gen_batch.non_tensor_batch["extras"][j]["open_query"],
                                    evaluator=gen_batch.non_tensor_batch["extras"][j]["evaluator"],
                                    ground_truth=gen_batch.non_tensor_batch["extras"][j]["ground_truth"],
                                    metadata=_parse_metadata(gen_batch.non_tensor_batch["extras"][j].get("metadata", {})),
                                )
                                for j in range(len(gen_batch))
                            ]
                            task_exp_configs = self.exp_manager.get_complete_exp_configs(tasks, mode="sample")

                            trajectories = self.env_manager.rollout(
                                tasks, task_exp_configs, mode="sample", epoch=f"train.{epoch}.{i}"
                            )
                            assert len(trajectories) > 0

                            gen_batch_output = self.env_manager.to_dataproto(trajectories)
                            exp_mask_ratio = gen_batch_output.batch["exp_mask"].float().mean()
                            metrics["exp_mask_ratio"] = exp_mask_ratio.detach().item()

                            context_time_cost = [
                                x.metadata["context_time_cost"]
                                for x in trajectories if "context_time_cost" in x.metadata
                            ]
                            if context_time_cost:
                                metrics.update({
                                    "exp_manager/context_cost_avg": float(np.mean(context_time_cost)),
                                    "exp_manager/context_cost_max": float(np.max(context_time_cost)),
                                    "exp_manager/context_cost_min": float(np.min(context_time_cost)),
                                })

                            num_term_traj = sum(traj.is_terminated for traj in trajectories)
                            num_not_none_traj = sum(len(traj.steps) > 0 for traj in trajectories)
                            self.async_rollout_manager.sleep()

                    # ----- REMAX baseline -----
                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        with _timer("gen_max", timing_raw):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                            baseline_eval_batch = deepcopy(batch).union(gen_baseline_output)
                            reward_baseline_tensor = self.reward_fn(baseline_eval_batch).sum(dim=-1)
                            batch.batch["reward_baselines"] = reward_baseline_tensor
                            del baseline_eval_batch, gen_baseline_output, gen_baseline_batch

                    batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                    )
                    batch.non_tensor_batch["original_extras"] = batch_extras

                    if self.async_rollout_mode:
                        batch = union_gen_batch_via_task_id(tasks, batch, gen_batch_output)
                    else:
                        batch = batch.union(gen_batch_output)

                    prompt_length = batch.batch["prompts"].shape[1]
                    attention_mask = batch.batch["attention_mask"]
                    response_mask = attention_mask.clone()
                    response_mask[:, :prompt_length] = 0
                    batch.batch["response_mask"] = response_mask

                    summary_task = self.exp_manager.submit_summary_task(trajectories, self.global_steps)

                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    batch.meta_info["global_token_num"] = torch.sum(
                        batch.batch["attention_mask"], dim=-1
                    ).tolist()

                    reward_extra_infos_dict: Dict[str, Any] = {}

                    with _timer("reward", timing_raw):
                        if self.use_rm:
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)
                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(batch, self.config, self.tokenizer)
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # =====================================================
                    # =====================================================
                    traj_uid_list: List[str] = []
                    try:
                        traj_uid_list = _record_trajectories_to_logger(batch, trajectories)
                    except Exception as e:
                        logger.warning(f"[trajectory_logger] record batch failed: {e}")

                    # ----- Old Log Probs -----
                    with _timer("old_log_prob", timing_raw):
                        old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                        entropys = old_log_prob.batch["entropys"]
                        response_masks = batch.batch["response_mask"]

                        ent_len = entropys.size(1)
                        mask_len = response_masks.size(1)
                        if ent_len != mask_len:
                            if ent_len < mask_len:
                                left_slice = response_masks[:, :ent_len]
                                right_slice = response_masks[:, -ent_len:]
                                orig_valid = response_masks.sum()
                                if left_slice.sum() == orig_valid:
                                    response_masks_for_loss = left_slice
                                elif right_slice.sum() == orig_valid:
                                    response_masks_for_loss = right_slice
                                else:
                                    raise RuntimeError(
                                        f"[LogProb Alignment] Cannot align mask."
                                    )
                            else:
                                response_masks_for_loss = F.pad(
                                    response_masks, (0, ent_len - mask_len), value=0
                                )
                        else:
                            response_masks_for_loss = response_masks

                        loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                        entropy_loss = agg_loss(
                            loss_mat=entropys,
                            loss_mask=response_masks_for_loss,
                            loss_agg_mode=loss_agg_mode,
                        )
                        metrics["actor/entropy_loss"] = entropy_loss.detach().item()
                        old_log_prob.batch.pop("entropys")
                        batch = batch.union(old_log_prob)

                        if "rollout_log_probs" in batch.batch.keys():
                            rollout_old_log_probs = batch.batch["rollout_log_probs"]
                            actor_old_log_probs = batch.batch["old_log_probs"]
                            response_length = batch.batch["responses"].size(1)
                            _response_mask = batch.batch["attention_mask"][:, -response_length:]
                            rollout_probs = torch.exp(rollout_old_log_probs)
                            actor_probs = torch.exp(actor_old_log_probs)
                            rollout_probs_diff = torch.abs(rollout_probs - actor_probs)
                            rollout_probs_diff = torch.masked_select(rollout_probs_diff, _response_mask.bool())
                            metrics.update({
                                "training/rollout_probs_diff_max": torch.max(rollout_probs_diff).detach().item(),
                                "training/rollout_probs_diff_mean": torch.mean(rollout_probs_diff).detach().item(),
                                "training/rollout_probs_diff_std": torch.std(rollout_probs_diff).detach().item(),
                            })

                    # ----- Ref Policy -----
                    if self.use_reference_policy:
                        with _timer("ref", timing_raw):
                            if not self.ref_in_actor:
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                            else:
                                ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    # ----- Critic Values -----
                    if self.use_critic:
                        with _timer("values", timing_raw):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    # ----- Advantage -----
                    with _timer("adv", timing_raw):
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update(
                                {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                            )

                        # Ray async reward: parse_reward ran only on the worker — rebuild dense tensors on driver
                        # so api_reward_tensor exists before scarcity / compute_advantage.
                        if self.config.reward_model.launch_reward_fn_async and "api_reward_tensor" not in batch.batch:
                            try:
                                parse_reward_from_dataproto(batch, return_dict=False)
                            except Exception as e:
                                logger.warning(f"[reward] driver-side parse_reward_from_dataproto failed: {e}")

                        # Must run after dense tensors exist (sync: compute_reward; async: parse above).
                        with _timer("scarcity", timing_raw):
                            try:
                                scarcity_stats, mult_per_step = apply_scarcity_weighting(
                                    batch,
                                    trajectories,
                                    clip_min=0.0,
                                    clip_max=5.0,
                                    log_stats=(self.global_steps % 10 == 0),
                                )
                                metrics.update(scarcity_stats)

                                if traj_uid_list and mult_per_step:
                                    try:
                                        trajectory_logger.attach_scarcity(
                                            traj_uids=traj_uid_list,
                                            multiplier_per_step=mult_per_step,
                                        )
                                    except Exception as e:
                                        logger.warning(f"[trajectory_logger] attach_scarcity failed: {e}")
                            except Exception as e:
                                logger.warning(f"[scarcity] failed: {e}")
                                import traceback

                                traceback.print_exc()

                        # Total reward tensor must match decomposed tensors after scarcity scaled api_reward_tensor.
                        if all(
                            k in batch.batch
                            for k in (
                                "outcome_reward_tensor",
                                "api_reward_tensor",
                                "rep_reward_tensor",
                                "fmt_reward_tensor",
                            )
                        ):
                            batch.batch["token_level_scores"] = (
                                batch.batch["outcome_reward_tensor"]
                                + batch.batch["api_reward_tensor"]
                                + batch.batch["rep_reward_tensor"]
                                + batch.batch["fmt_reward_tensor"]
                            )

                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch,
                                kl_ctrl=self.kl_ctrl_in_reward,
                                kl_penalty=self.config.algorithm.kl_penalty,
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
                        if "disable_adv_std" in os.environ.get("DEBUG_ARG", ""):
                            norm_adv_by_std_in_grpo = False

                        override_weights = self._compute_api_annealing_weights(batch)

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            multi_turn=self.config.actor_rollout_ref.rollout.multi_turn.enable,
                            config=self.config.algorithm,
                            tokenizer=self.tokenizer,
                            global_steps=self.global_steps,
                            override_weights=override_weights,
                            traj_uid_list=traj_uid_list,
                        )

                        resp_len = batch.batch["responses"].size(1)
                        p_len = batch.batch["prompts"].size(1)
                        if batch.batch["advantages"].size(1) != resp_len:
                            batch.batch["advantages"] = batch.batch["advantages"][:, p_len:]
                        if "returns" in batch.batch and batch.batch["returns"].size(1) != resp_len:
                            batch.batch["returns"] = batch.batch["returns"][:, p_len:]
                        if (
                            "token_level_rewards" in batch.batch
                            and batch.batch["token_level_rewards"].size(1) != resp_len
                        ):
                            batch.batch["token_level_rewards"] = batch.batch["token_level_rewards"][:, p_len:]

                        # DAPO-style: drop all-zero-advantage sequences from the update
                        # (simplified dynamic sampling without resampling).
                        if os.environ.get("AE_DAPO_FILTER_ZERO_ADV", "").strip() in ("1", "true", "True", "YES", "yes"):
                            adv = batch.batch["advantages"]
                            # sequence is zero-adv if all response tokens ≈ 0
                            seq_abs = adv.abs().sum(dim=-1)
                            keep = seq_abs > 1e-8
                            n_drop = int((~keep).sum().item())
                            if n_drop > 0 and int(keep.sum().item()) > 0:
                                idx_np = keep.nonzero(as_tuple=False).squeeze(-1).detach().cpu().numpy()
                                # Select kept rows via DataProto indexing so that BOTH
                                # tensor_batch (TensorDict batch_size auto-updated) and
                                # non_tensor_batch are sliced consistently.  Reassigning
                                # per-key with batch.batch[key] = val[idx] leaves the
                                # TensorDict batch_size stale → RuntimeError batch dim
                                # mismatch (e.g. 512 vs 192) on the next key assignment.
                                batch = batch[idx_np]
                                metrics["dapo/zero_adv_dropped"] = n_drop
                                metrics["dapo/kept"] = int(keep.sum().item())
                            elif n_drop > 0:
                                metrics["dapo/zero_adv_dropped"] = n_drop
                                metrics["dapo/kept"] = 0

                        # ----- Hindsight -----
                        attribution_cfg = self._get_attribution_config()
                        if (
                            getattr(attribution_cfg, "enable_hindsight", False)
                            and getattr(self, "hindsight_manager", None) is not None
                        ):
                            try:
                                prompts = batch.batch["prompts"].tolist()
                                responses = batch.batch["responses"].tolist()
                                if "extras" in batch.non_tensor_batch:
                                    task_ids = [
                                        e.get("task_id", "unknown")
                                        for e in batch.non_tensor_batch["extras"]
                                    ]
                                else:
                                    task_ids = batch.non_tensor_batch.get(
                                        "data_id", ["unknown"] * len(prompts)
                                    )

                                _uid_raw = batch.non_tensor_batch.get("uid", None)
                                uids = (
                                    _uid_raw.tolist() if hasattr(_uid_raw, "tolist")
                                    else (list(_uid_raw) if _uid_raw is not None else None)
                                )

                                token_rewards = batch.batch["token_level_rewards"]
                                if hasattr(token_rewards, "cpu"):
                                    token_rewards = token_rewards.cpu()
                                sample_scores = [
                                    1.0 if token_rewards[_idx].sum().item() > 0 else 0.0
                                    for _idx in range(len(prompts))
                                ]
                                hindsight_thresh = getattr(
                                    attribution_cfg, "hindsight_success_rate_threshold", 0.5
                                )
                                threading.Thread(
                                    target=self.hindsight_manager.process_failed_batch,
                                    args=(prompts, responses, sample_scores, task_ids),
                                    kwargs={
                                        "uids": uids,
                                        "threshold": 0.0,
                                        "success_rate_threshold": hindsight_thresh,
                                    },
                                ).start()
                            except Exception as e:
                                logger.warning(f"[Hindsight] error: {e}")

                    # ----- Update Critic -----
                    if self.use_critic:
                        with _timer("update_critic", timing_raw):
                            critic_output = self.critic_wg.update_critic(batch)
                        metrics.update(reduce_metrics(critic_output.meta_info["metrics"]))

                    # ----- Update Actor -----
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        with _timer("update_actor", timing_raw):
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))

                    # ----- Summary task -----
                    if summary_task is not None:
                        time_cost = self.exp_manager.collect_summary_result(summary_task)
                        metrics["exp_manager/summary"] = time_cost

                    latest_rollout_path = None
                    latest_rollout_task_path = None

                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        with _timer("dump_rollout_generations", timing_raw):
                            os.makedirs(rollout_data_dir, exist_ok=True)
                            scores_list = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
                            inputs_text = self.tokenizer.batch_decode(
                                batch.batch["prompts"], skip_special_tokens=True
                            )
                            outputs_text = self.tokenizer.batch_decode(
                                batch.batch["responses"], skip_special_tokens=True
                            )
                            merged_records = []
                            group_ids = batch.batch.get("group_ids", None)
                            group_ids_list = group_ids.tolist() if group_ids is not None else []
                            rollout_ids = batch.non_tensor_batch.get("rollout_ids", [])
                            reward_scores_obj = batch.non_tensor_batch.get("reward_scores", [])
                            batch_uids = batch.non_tensor_batch.get("uid", [])
                            tl_records = getattr(trajectory_logger, "_records", {}) or {}
                            traj_by_key = {
                                (int(getattr(t, "data_id", -1)), int(getattr(t, "rollout_id", -1))): t
                                for t in trajectories
                            }
                            for idx, score in enumerate(scores_list):
                                if idx < len(group_ids_list):
                                    task_idx = int(group_ids_list[idx])
                                else:
                                    fallback_traj = trajectories[idx] if idx < len(trajectories) else None
                                    task_idx = int(getattr(fallback_traj, "data_id", idx % len(tasks)))
                                rollout_id = int(rollout_ids[idx]) if idx < len(rollout_ids) else -1
                                traj = traj_by_key.get((task_idx, rollout_id))
                                if traj is None and idx < len(trajectories):
                                    traj = trajectories[idx]
                                task = tasks[task_idx]
                                traj_steps = getattr(traj, "steps", []) if traj is not None else []
                                traj_metadata = getattr(traj, "metadata", {}) or {}
                                analysis_fields, outcome_val = _build_rollout_analysis_fields(
                                    idx,
                                    reward_scores_obj,
                                    batch_uids,
                                    traj_uid_list,
                                    traj,
                                    tl_records,
                                )
                                record = {
                                    "step": self.global_steps,
                                    "sample_index": idx,
                                    "task_sample_index": task_idx,
                                    "rollout_id": rollout_id,
                                    "input": inputs_text[idx],
                                    "output": outputs_text[idx],
                                    "score": score,
                                    "outcome": outcome_val,
                                    "analysis": analysis_fields,
                                    "task_id": task.task_id,
                                    "ground_truth": getattr(task, "ground_truth", "N/A"),
                                    "query": task.query,
                                    "interaction_trace": [
                                        {
                                            "order": s_idx,
                                            "action": s.action if hasattr(s, "action") else str(s),
                                            "observation": s.observation if hasattr(s, "observation") else str(s),
                                            "reward": s.reward if hasattr(s, "reward") else 0.0,
                                            "is_terminal": s.done if hasattr(s, "done") else False,
                                        }
                                        for s_idx, s in enumerate(traj_steps)
                                    ],
                                    "error_info": traj_metadata.get("error", None),
                                    **{k: v[idx] for k, v in reward_extra_infos_dict.items() if len(v) > idx},
                                }
                                merged_records.append(record)

                            try:
                                save_path = os.path.join(rollout_data_dir, f"{self.global_steps}.jsonl")
                                with open(save_path, "w", encoding="utf-8") as f:
                                    for record in merged_records:
                                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                                latest_rollout_path = save_path

                                filename = os.path.join(rollout_data_dir, f"traj_{self.global_steps}.jsonl")
                                with open(filename, "w") as f:
                                    for traj in trajectories:
                                        if hasattr(traj, 'json'):
                                            f.write(traj.json() + "\n")
                                        else:
                                            f.write(json.dumps(traj.__dict__, default=str, ensure_ascii=False) + "\n")

                                filename = os.path.join(rollout_data_dir, f"task_{self.global_steps}.jsonl")
                                with open(filename, "w") as f:
                                    for task in tasks:
                                        f.write(task.json() + "\n")
                                latest_rollout_task_path = filename
                            except Exception as e:
                                logger.warning(f"[rollout_log] Failed to save rollout logs at step {self.global_steps}: {e}")

                    # ----- Validation -----
                    if (
                        self.val_reward_fn is not None
                        and self.config.trainer.test_freq > 0
                        and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                    ):
                        with _timer("testing", timing_raw):
                            val_metrics: dict = self._validate()
                            if is_last_step:
                                last_val_metrics = val_metrics
                        metrics.update(val_metrics)

                    # ----- Checkpoint -----
                    if (
                        self.config.trainer.save_freq > 0
                        and (is_last_step or self.global_steps % self.config.trainer.save_freq == 0)
                    ):
                        with _timer("save_checkpoint", timing_raw):
                            self._save_checkpoint()

                metrics.update({
                    "training/global_step": self.global_steps,
                    "training/epoch": epoch,
                    "training/num_not_none_traj": num_not_none_traj,
                    "training/num_term_traj": num_term_traj,
                })
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))

                self._inject_reward_distribution_metrics(batch, metrics)

                if "reward_scores" in batch.non_tensor_batch:
                    reward_scores_list = batch.non_tensor_batch["reward_scores"]
                    custom_stats = defaultdict(list)
                    for r_item in reward_scores_list:
                        meta = r_item.get("metadata", {})
                        if meta:
                            for k, v in meta.items():
                                if k.startswith("metric/"):
                                    custom_stats[k].append(v)
                    for k, v_list in custom_stats.items():
                        if v_list:
                            metrics[f"rollout/{k.split('/')[-1]}"] = float(np.mean(v_list))

                self.training_monitor.log_step(
                    step=self.global_steps,
                    metrics=metrics,
                    batch=batch,
                    trajectories=trajectories,
                )

                # =====================================================
                # pg_loss / ppo_kl / grad_norm / response_length/mean
                # =====================================================
                try:
                    seen: set = set()
                    group_uid_order: List[str] = []
                    for u in batch.non_tensor_batch.get("uid", []):
                        u_str = str(u)
                        if u_str not in seen:
                            seen.add(u_str)
                            group_uid_order.append(u_str)

                    batch_summary = trajectory_logger.flush(
                        global_step=self.global_steps,
                        metrics_snapshot=metrics,
                        group_uid_order=group_uid_order,
                    )
                    metrics.update(batch_summary.as_wandb_metrics())
                    batch_summary.print_stdout()
                except Exception as e:
                    logger.warning(f"[trajectory_logger] flush failed: {e}")
                    import traceback
                    traceback.print_exc()

                try:
                    flat = {
                        "_step": self.global_steps,
                        "_ts": _time.strftime("%Y-%m-%d %H:%M:%S"),
                        "_epoch": epoch,
                    }
                    for k, v in metrics.items():
                        if isinstance(v, (int, float, bool, str)):
                            flat[k] = v
                        elif hasattr(v, "item"):
                            try:
                                flat[k] = float(v.item())
                            except Exception:
                                pass
                    with open(self._wandb_log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(flat, ensure_ascii=False) + "\n")
                except Exception as e:
                    logger.debug(f"[wandb local dump] {e}")

                self._sync_latest_debug_bundle(
                    latest_rollout_path=latest_rollout_path,
                    latest_rollout_task_path=latest_rollout_task_path,
                )

                logger_obj.log(data=metrics, step=self.global_steps)

                # ----- Curriculum -----
                self._update_curriculum(batch)

                step_cost = _time.time() - step_start_time
                main_log(f"Step {self.global_steps} Finished. Cost: {step_cost:.2f}s")

                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    print(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

    # =========================================================================
    # =========================================================================

    def _inject_reward_distribution_metrics(self, batch, metrics: dict) -> None:
        def _stats(tensor, prefix: str):
            if tensor is None:
                for suf in ("sum_mean", "sum_std", "max", "min", "mean"):
                    metrics[f"{prefix}_{suf}"] = 0.0
                return
            try:
                if tensor.numel() == 0:
                    for suf in ("sum_mean", "sum_std", "max", "min", "mean"):
                        metrics[f"{prefix}_{suf}"] = 0.0
                    return
                per_sample = tensor.sum(dim=-1)
                metrics[f"{prefix}_sum_mean"] = per_sample.mean().item() if per_sample.numel() > 0 else 0.0
                metrics[f"{prefix}_sum_std"] = per_sample.std().item() if per_sample.numel() > 1 else 0.0
                metrics[f"{prefix}_max"] = tensor.max().item()
                metrics[f"{prefix}_min"] = tensor.min().item()
                metrics[f"{prefix}_mean"] = tensor.mean().item()
            except Exception:
                for suf in ("sum_mean", "sum_std", "max", "min", "mean"):
                    metrics[f"{prefix}_{suf}"] = 0.0

        _stats(batch.batch.get("outcome_reward_tensor", None), "rollout/outcome_reward")
        _stats(batch.batch.get("api_reward_tensor", None), "rollout/api_reward")
        _stats(batch.batch.get("rep_reward_tensor", None), "rollout/rep_reward")
        _stats(batch.batch.get("fmt_reward_tensor", None), "rollout/fmt_reward")