"""
anytool_agent/utils/training_monitor.py
Module: training_monitor.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# anytool_agent/utils/training_monitor.py




















import hashlib
import json
import os
import re
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from loguru import logger


# =============================================================================
# =============================================================================

ALERT_COOLDOWN_STEPS = 20

ALERT_CONSECUTIVE_STEPS = {
    "negative_api_overpower": 3,
    "api_reward_dry_spell": 3,
    "semantic_repetition": 3,
    "middle_band_collapse": 5,
    "shortcut_learning": 5,
    "grad_explosion": 2,
    "kl_divergence": 2,
    "length_collapse": 3,
}

THRESHOLDS = {
    "negative_api_mass_ratio_critical": 1.5,
    "api_reward_dry_spell_critical": 10,
    "cross_step_similarity_critical": 0.85,
    "middle_band_collapse_critical": 0.5,
    "outcome_length_corr_critical": -0.3,
    "grad_norm_critical": 30.0,
    "ppo_kl_critical": 0.15,
    "entropy_critical": 0.05,
    "length_collapse_ratio": 0.5,
    "learnable_group_warn": 0.2,
    "zero_advantage_warn": 0.9,
}

SHORTCUT_MAX_STEPS = 8
SHORTCUT_OUTCOME_THRESHOLD = 0.6
HERO_MULTIPLIER_THRESHOLD = 0.6

MIDDLE_BAND_LOW = 0.3
MIDDLE_BAND_HIGH = 0.5

LEARNABLE_STD_THRESHOLD = 0.05

CODE_BLOCK_PATTERN = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
API_CALL_PATTERN = re.compile(r"apis\.(\w+)\.(\w+)")

MAX_STEP_TERMINATION_KEYWORDS = (
    "max_step", "max_steps", "step_limit", "timeout", "time_out",
    "exceed", "limit_reached", "out_of_steps",
)


# =============================================================================
# =============================================================================

def _safe_float(value, default=0.0):

    try:
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return default
            return float(value.item() if value.numel() == 1 else value.mean().item())
        if isinstance(value, np.ndarray):
            if value.size == 0:
                return default
            return float(value.mean())
        return float(value)
    except Exception:
        return default


def _hash_code_line(text: str) -> str:




    if not text:
        return ""
    match = CODE_BLOCK_PATTERN.search(text)
    if not match:
        return ""
    code = match.group(1).strip()
    for line in code.split("\n"):
        line = line.strip()
        if line and not line.startswith("#"):
            return hashlib.md5(line.encode("utf-8", errors="ignore")).hexdigest()[:12]
    return ""


def _extract_api_calls(text: str) -> List[str]:

    if not text:
        return []
    return [f"{app}.{method}" for app, method in API_CALL_PATTERN.findall(text)]


def _longest_consecutive_zeros(values: List[float], eps: float = 1e-6) -> int:

    if not values:
        return 0
    max_run = 0
    cur_run = 0
    for v in values:
        if abs(v) < eps:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 0
    return max_run


def _split_half_sum(values: List[float]) -> Tuple[float, float]:

    if not values:
        return 0.0, 0.0
    mid = len(values) // 2
    if mid == 0:
        return sum(values), 0.0
    return sum(values[:mid]), sum(values[mid:])


def _pearson(xs: List[float], ys: List[float]) -> float:

    if len(xs) < 3 or len(xs) != len(ys):
        return 0.0
    x = np.array(xs, dtype=np.float64)
    y = np.array(ys, dtype=np.float64)
    if x.std() < 1e-9 or y.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _is_max_step_termination(traj) -> bool:






    metadata = getattr(traj, "metadata", None)
    if not isinstance(metadata, dict):
        return False
    reason = metadata.get("termination_reason", None)
    if reason is None:
        return False
    reason_str = str(reason).lower()
    return any(kw in reason_str for kw in MAX_STEP_TERMINATION_KEYWORDS)


# =============================================================================
# =============================================================================

class AlertManager:








    def __init__(self):
        self._consecutive_count: Dict[str, int] = defaultdict(int)
        self._last_fired_step: Dict[str, int] = {}
        self._snapshots: Dict[str, Dict] = {}

    def feed(
        self,
        step: int,
        name: str,
        is_abnormal: bool,
        severity: str = "WARN",
        detail: Optional[Dict] = None,
    ) -> Optional[Dict]:





        if not is_abnormal:
            self._consecutive_count[name] = 0
            return None

        self._consecutive_count[name] += 1
        need = ALERT_CONSECUTIVE_STEPS.get(name, 3)
        if self._consecutive_count[name] < need:
            return None

        last = self._last_fired_step.get(name, -10**9)
        if step - last < ALERT_COOLDOWN_STEPS:
            return None

        self._last_fired_step[name] = step
        return {
            "name": name,
            "severity": severity,
            "step": step,
            "consecutive": self._consecutive_count[name],
            "detail": detail or {},
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }


# =============================================================================
# =============================================================================

class TrainingMonitor:




    def __init__(self, output_dir: str = "./TRAINING_MONITOR"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.step_log_file = self.output_dir / "monitor_steps.jsonl"
        self.alerts_file = self.output_dir / "alerts.log"

        self.alert_mgr = AlertManager()

        self.hist_response_length = deque(maxlen=50)
        self.hist_grad_norm = deque(maxlen=50)
        self.hist_pg_loss = deque(maxlen=50)
        self.hist_entropy = deque(maxlen=50)
        self.hist_ppo_kl = deque(maxlen=50)
        self.hist_outcome_mean = deque(maxlen=50)
        self.initial_response_length: Optional[float] = None

        logger.info(f" TrainingMonitor initialized. Output dir: {self.output_dir}")

    # =========================================================================
    # =========================================================================

    def log_step(
        self,
        step: int,
        metrics: Dict[str, Any],
        batch=None,
        trajectories: Optional[List] = None,
    ) -> Dict[str, float]:








        t0 = time.time()
        new_metrics: Dict[str, float] = {}

        try:
            loop_metrics = self._compute_loop_metrics(trajectories)
            new_metrics.update(loop_metrics)

            reward_metrics = self._compute_reward_health_metrics(batch, trajectories)
            new_metrics.update(reward_metrics)

            group_metrics = self._compute_group_metrics(batch)
            new_metrics.update(group_metrics)

            adv_metrics = self._compute_advantage_metrics(batch)
            new_metrics.update(adv_metrics)

            self._update_history(metrics, new_metrics)

            alerts = self._run_anomaly_detection(step, metrics, new_metrics)

            self._write_step_log(step, metrics, new_metrics, alerts)
            self._write_alerts(alerts)

            metrics.update(new_metrics)
            new_metrics["monitor/compute_time_ms"] = (time.time() - t0) * 1000
            metrics["monitor/compute_time_ms"] = new_metrics["monitor/compute_time_ms"]

        except Exception as e:
            logger.warning(f"[TrainingMonitor] log_step failed at step {step}: {e}")
            import traceback
            traceback.print_exc()

        return new_metrics

    # =========================================================================
    # =========================================================================

    def _compute_loop_metrics(self, trajectories) -> Dict[str, float]:






        out: Dict[str, float] = {
            "loop/api_reward_dry_spell_max": 0.0,
            "loop/api_reward_dry_spell_mean": 0.0,
            "loop/api_reward_late_vs_early_ratio": 1.0,
            "loop/cross_step_action_similarity_p95": 0.0,
            "loop/cross_step_action_similarity_mean": 0.0,
            "loop/same_api_consecutive_max": 0.0,
            "loop/same_api_consecutive_mean": 0.0,
            "loop/short_completion_ratio": 0.0,
            "loop/outcome_plateau_ratio": 0.0,
            "loop/outcome_vs_length_corr": 0.0,
            "loop/max_steps_hit_ratio": 0.0,
            "loop/repetition_penalty_trigger_ratio": 0.0,
            "loop/format_penalty_trigger_ratio": 0.0,
            "loop/avg_trajectory_length": 0.0,
            "loop/p50_trajectory_length": 0.0,
            "loop/p95_trajectory_length": 0.0,
        }

        if not trajectories:
            return out

        n = len(trajectories)
        dry_spells: List[int] = []
        late_early_ratios: List[float] = []
        sim_scores: List[float] = []
        same_api_counts: List[int] = []
        traj_lengths: List[int] = []
        outcomes: List[float] = []
        short_completions = 0
        plateau_count = 0
        max_steps_hit = 0
        rep_triggered = 0
        fmt_triggered = 0

        for traj in trajectories:
            reward_obj = getattr(traj, "reward", None)
            steps = getattr(traj, "steps", None) or []

            assistant_msgs = [
                s.get("content", "") if isinstance(s, dict) else ""
                for s in steps
                if isinstance(s, dict) and s.get("role") == "assistant"
            ]
            n_actions = len(assistant_msgs)
            traj_lengths.append(n_actions)

            outcome = 0.0
            if reward_obj is not None:
                outcome = float(getattr(reward_obj, "outcome", 0.0) or 0.0)
            outcomes.append(outcome)

            if 0.0 < outcome < SHORTCUT_OUTCOME_THRESHOLD:
                plateau_count += 1
            if (
                n_actions > 0
                and n_actions < SHORTCUT_MAX_STEPS
                and outcome < SHORTCUT_OUTCOME_THRESHOLD
                and getattr(traj, "is_terminated", False)
            ):
                short_completions += 1

            # ============================================================
            #
            # ============================================================
            if _is_max_step_termination(traj):
                max_steps_hit += 1

            api_rewards: List[float] = []
            rep_rewards: List[float] = []
            fmt_rewards: List[float] = []
            if reward_obj is not None:
                api_rewards = list(getattr(reward_obj, "step_api_rewards", []) or [])
                rep_rewards = list(getattr(reward_obj, "step_repetition_rewards", []) or [])
                fmt_rewards = list(getattr(reward_obj, "step_format_rewards", []) or [])

            if api_rewards:
                dry_spells.append(_longest_consecutive_zeros(api_rewards))
                early_sum, late_sum = _split_half_sum(api_rewards)
                if abs(early_sum) > 1e-6:
                    late_early_ratios.append(late_sum / max(early_sum, 1e-6))
                else:
                    pass

            if any(abs(r) > 1e-6 for r in rep_rewards):
                rep_triggered += 1
            if any(abs(r) > 1e-6 for r in fmt_rewards):
                fmt_triggered += 1

            if n_actions >= 2:
                hashes = [_hash_code_line(a) for a in assistant_msgs]
                hashes = [h for h in hashes if h]
                if len(hashes) >= 2:
                    from collections import Counter
                    counts = Counter(hashes)
                    max_dup = max(counts.values()) / len(hashes)
                    sim_scores.append(max_dup)

            if n_actions >= 2:
                step_apis = [_extract_api_calls(a) for a in assistant_msgs]
                primary = [calls[0] if calls else "" for calls in step_apis]
                max_run = 0
                cur_run = 0
                last_api = None
                for api in primary:
                    if api and api == last_api:
                        cur_run += 1
                    else:
                        cur_run = 1 if api else 0
                    max_run = max(max_run, cur_run)
                    last_api = api
                same_api_counts.append(max_run)

        if dry_spells:
            out["loop/api_reward_dry_spell_max"] = float(max(dry_spells))
            out["loop/api_reward_dry_spell_mean"] = float(np.mean(dry_spells))
        if late_early_ratios:
            out["loop/api_reward_late_vs_early_ratio"] = float(np.mean(late_early_ratios))
        if sim_scores:
            out["loop/cross_step_action_similarity_mean"] = float(np.mean(sim_scores))
            out["loop/cross_step_action_similarity_p95"] = float(np.percentile(sim_scores, 95))
        if same_api_counts:
            out["loop/same_api_consecutive_max"] = float(max(same_api_counts))
            out["loop/same_api_consecutive_mean"] = float(np.mean(same_api_counts))
        if traj_lengths:
            out["loop/avg_trajectory_length"] = float(np.mean(traj_lengths))
            out["loop/p50_trajectory_length"] = float(np.percentile(traj_lengths, 50))
            out["loop/p95_trajectory_length"] = float(np.percentile(traj_lengths, 95))

        out["loop/short_completion_ratio"] = short_completions / max(1, n)
        out["loop/outcome_plateau_ratio"] = plateau_count / max(1, n)
        out["loop/max_steps_hit_ratio"] = max_steps_hit / max(1, n)
        out["loop/repetition_penalty_trigger_ratio"] = rep_triggered / max(1, n)
        out["loop/format_penalty_trigger_ratio"] = fmt_triggered / max(1, n)

        if len(outcomes) >= 3 and len(traj_lengths) == len(outcomes):
            out["loop/outcome_vs_length_corr"] = _pearson(
                [float(l) for l in traj_lengths], outcomes
            )

        return out

    # =========================================================================
    # =========================================================================

    def _compute_reward_health_metrics(self, batch, trajectories) -> Dict[str, float]:
        out: Dict[str, float] = {
            "reward/negative_api_mass_ratio": 0.0,
            "reward/api_positive_token_ratio": 0.0,
            "reward/api_negative_token_ratio": 0.0,
            "reward/visited_api_coverage": 0.0,
            "reward/hero_multiplier_trigger_ratio": 0.0,
            "reward/hallucination_penalty_rate": 0.0,
            "reward/loop_retry_penalty_rate": 0.0,
            "reward/avg_process_to_outcome_ratio_per_traj": 0.0,
            "reward/avg_abs_outcome_per_traj": 0.0,
            "reward/avg_abs_api_per_traj": 0.0,
            "reward/avg_abs_rep_per_traj": 0.0,
            "reward/avg_abs_fmt_per_traj": 0.0,
            "reward/step_process_to_outcome_ratio": 0.0,
            "reward/step_abs_api_mean": 0.0,
            "reward/step_abs_fmt_mean": 0.0,
            "reward/step_abs_rep_mean": 0.0,
            "reward/api_docs_traj_ratio": 0.0,
            "reward/api_docs_calls_per_traj": 0.0,
            "reward/api_docs_before_business_ratio": 0.0,
            "reward/business_write_calls_per_traj": 0.0,
            "reward/penalty_factor_full_rate": 0.0,
            "reward/penalty_factor_half_rate": 0.0,
            "reward/penalty_factor_zero_rate": 0.0,
        }

        if batch is not None and hasattr(batch, "batch"):
            try:
                api_t = batch.batch.get("api_reward_tensor", None)
                outcome_t = batch.batch.get("outcome_reward_tensor", None)
                rep_t = batch.batch.get("rep_reward_tensor", None)
                fmt_t = batch.batch.get("fmt_reward_tensor", None)

                if api_t is not None:
                    pos_mass = api_t[api_t > 0].abs().sum().item() if (api_t > 0).any() else 0.0
                    neg_mass = api_t[api_t < 0].abs().sum().item() if (api_t < 0).any() else 0.0
                    pos_count = int((api_t > 0).sum().item())
                    neg_count = int((api_t < 0).sum().item())
                    total_tokens = max(1, api_t.numel())
                    if pos_mass > 1e-6:
                        out["reward/negative_api_mass_ratio"] = neg_mass / pos_mass
                    elif neg_mass > 1e-6:
                        out["reward/negative_api_mass_ratio"] = 999.0
                    out["reward/api_positive_token_ratio"] = pos_count / total_tokens
                    out["reward/api_negative_token_ratio"] = neg_count / total_tokens

                if outcome_t is not None and api_t is not None:
                    outcome_scores = outcome_t.sum(dim=-1)
                    non_zero_outcomes = outcome_scores[torch.abs(outcome_scores) > 1e-6]
                    if len(non_zero_outcomes) > 0:
                        avg_outcome_reward = torch.abs(non_zero_outcomes).mean().item()
                        out["reward/avg_abs_outcome_per_traj"] = avg_outcome_reward

                    for name, tensor in [("api", api_t), ("rep", rep_t), ("fmt", fmt_t)]:
                        if tensor is not None:
                            traj_process_rewards = tensor.sum(dim=-1)
                            non_zero_process = traj_process_rewards[torch.abs(traj_process_rewards) > 1e-6]
                            if len(non_zero_process) > 0:
                                avg_process_reward = torch.abs(non_zero_process).mean().item()
                                out[f"reward/avg_abs_{name}_per_traj"] = avg_process_reward

                    outcome_scores = outcome_t.sum(dim=-1)
                    if api_t is not None or rep_t is not None or fmt_t is not None:
                        total_process = torch.zeros_like(outcome_scores)
                        for t in (api_t, rep_t, fmt_t):
                            if t is not None:
                                total_process += t.sum(dim=-1)

                        valid_mask = torch.abs(outcome_scores) > 1e-6
                        if valid_mask.any():
                            valid_outcomes = outcome_scores[valid_mask]
                            valid_process = total_process[valid_mask]

                            outcome_has_significant_value = torch.abs(valid_outcomes) > 1e-6
                            if outcome_has_significant_value.any():
                                valid_outcomes_filtered = valid_outcomes[outcome_has_significant_value]
                                valid_process_filtered = valid_process[outcome_has_significant_value]

                                per_traj_ratios = torch.abs(valid_process_filtered) / torch.abs(valid_outcomes_filtered)
                                avg_process_outcome_ratio = per_traj_ratios.mean().item()
                                out["reward/avg_process_to_outcome_ratio_per_traj"] = avg_process_outcome_ratio

            except Exception as e:
                logger.debug(f"[TrainingMonitor] reward tensor stats failed: {e}")

            try:
                reward_scores_obj = batch.non_tensor_batch.get("reward_scores", None)
                if reward_scores_obj is not None:
                    abs_outcomes: List[float] = []
                    abs_api_sums: List[float] = []
                    abs_fmt_sums: List[float] = []
                    abs_rep_sums: List[float] = []
                    process_to_outcome: List[float] = []

                    for rs in reward_scores_obj:
                        if not isinstance(rs, dict):
                            continue
                        outcome = abs(float(rs.get("outcome", 0.0) or 0.0))
                        step_api = [float(x) for x in (rs.get("step_api_rewards", []) or [])]
                        step_rep = [float(x) for x in (rs.get("step_repetition_rewards", []) or [])]
                        step_fmt = [float(x) for x in (rs.get("step_format_rewards", []) or [])]

                        api_abs = float(sum(abs(x) for x in step_api))
                        rep_abs = float(sum(abs(x) for x in step_rep))
                        fmt_abs = float(sum(abs(x) for x in step_fmt))
                        proc_abs = api_abs + rep_abs + fmt_abs

                        if outcome > 1e-6:
                            abs_outcomes.append(outcome)
                            process_to_outcome.append(proc_abs / outcome)
                        if api_abs > 1e-6:
                            abs_api_sums.append(api_abs)
                        if rep_abs > 1e-6:
                            abs_rep_sums.append(rep_abs)
                        if fmt_abs > 1e-6:
                            abs_fmt_sums.append(fmt_abs)

                    if abs_outcomes:
                        out["reward/avg_abs_outcome_per_traj"] = float(np.mean(abs_outcomes))
                    if abs_api_sums:
                        out["reward/step_abs_api_mean"] = float(np.mean(abs_api_sums))
                        out["reward/avg_abs_api_per_traj"] = float(np.mean(abs_api_sums))
                    if abs_rep_sums:
                        out["reward/step_abs_rep_mean"] = float(np.mean(abs_rep_sums))
                        out["reward/avg_abs_rep_per_traj"] = float(np.mean(abs_rep_sums))
                    if abs_fmt_sums:
                        out["reward/step_abs_fmt_mean"] = float(np.mean(abs_fmt_sums))
                        out["reward/avg_abs_fmt_per_traj"] = float(np.mean(abs_fmt_sums))
                    if process_to_outcome:
                        ratio = float(np.mean(process_to_outcome))
                        out["reward/step_process_to_outcome_ratio"] = ratio
                        out["reward/avg_process_to_outcome_ratio_per_traj"] = ratio
            except Exception as e:
                logger.debug(f"[TrainingMonitor] step-level reward stats failed: {e}")

        if trajectories:
            hero_count = 0
            hallu_count = 0
            loop_retry_count = 0
            factor_full = 0
            factor_half = 0
            factor_zero = 0
            coverage_values: List[float] = []
            docs_traj_count = 0
            docs_before_business = 0
            docs_call_count = 0
            business_write_count = 0

            for traj in trajectories:
                reward_obj = getattr(traj, "reward", None)
                if reward_obj is None:
                    continue
                outcome = float(getattr(reward_obj, "outcome", 0.0) or 0.0)
                if outcome >= HERO_MULTIPLIER_THRESHOLD:
                    hero_count += 1

                if outcome > 0.8:
                    factor_zero += 1
                elif 0.4 <= outcome <= 0.8:
                    factor_half += 1
                else:
                    factor_full += 1

                meta = getattr(reward_obj, "metadata", {}) or {}
                if "gt_api_count" in meta and "visited_api_count" in meta:
                    gt_n = max(1, int(meta["gt_api_count"]))
                    coverage_values.append(int(meta["visited_api_count"]) / gt_n)
                if meta.get("hallucination_triggered", False):
                    hallu_count += 1
                if meta.get("loop_retry_triggered", False):
                    loop_retry_count += 1

                try:
                    api_sequence: List[Tuple[str, str]] = []
                    for step in getattr(traj, "steps", []) or []:
                        if not isinstance(step, dict) or step.get("role") != "assistant":
                            continue
                        api_sequence.extend(API_CALL_PATTERN.findall(str(step.get("content", ""))))

                    docs_positions = [
                        idx for idx, (app, _api_name) in enumerate(api_sequence)
                        if app == "api_docs"
                    ]
                    business_positions = [
                        idx for idx, (app, api_name) in enumerate(api_sequence)
                        if app not in ("api_docs", "supervisor") and api_name != "login"
                    ]

                    docs_call_count += len(docs_positions)
                    if docs_positions:
                        docs_traj_count += 1
                    if docs_positions and business_positions and min(docs_positions) < min(business_positions):
                        docs_before_business += 1

                    for app, api_name in api_sequence:
                        if app in ("api_docs", "supervisor") or api_name == "login":
                            continue
                        if api_name.startswith((
                            "create_", "update_", "delete_", "send_", "request_",
                            "approve_", "deny_", "add_", "remove_", "move_",
                            "record_", "post_", "like_", "play_", "pay_",
                        )):
                            business_write_count += 1
                except Exception:
                    pass

            n = max(1, len(trajectories))
            out["reward/hero_multiplier_trigger_ratio"] = hero_count / n
            out["reward/hallucination_penalty_rate"] = hallu_count / n
            out["reward/loop_retry_penalty_rate"] = loop_retry_count / n
            out["reward/penalty_factor_full_rate"] = factor_full / n
            out["reward/penalty_factor_half_rate"] = factor_half / n
            out["reward/penalty_factor_zero_rate"] = factor_zero / n
            out["reward/api_docs_traj_ratio"] = docs_traj_count / n
            out["reward/api_docs_calls_per_traj"] = docs_call_count / n
            out["reward/api_docs_before_business_ratio"] = docs_before_business / n
            out["reward/business_write_calls_per_traj"] = business_write_count / n
            if coverage_values:
                out["reward/visited_api_coverage"] = float(np.mean(coverage_values))

        return out

    # =========================================================================
    # =========================================================================

    def _compute_group_metrics(self, batch) -> Dict[str, float]:
        out: Dict[str, float] = {
            "group/learnable_ratio": 0.0,
            "group/all_zero_ratio": 0.0,
            "group/all_saturated_ratio": 0.0,
            "group/middle_band_collapse_ratio": 0.0,
            "group/low_outcome_group_ratio": 0.0,
            "group/outcome_std_mean": 0.0,
            "group/outcome_range_mean": 0.0,
            "group/outcome_mean_mean": 0.0,
            "group/num_groups": 0.0,
            "group/avg_group_size": 0.0,
        }

        if batch is None or not hasattr(batch, "batch"):
            return out

        try:
            outcome_t = batch.batch.get("outcome_reward_tensor", None)
            if outcome_t is None:
                return out

            uid_index = batch.non_tensor_batch.get("uid", None)
            if uid_index is None:
                return out

            outcome_scores = outcome_t.sum(dim=-1).cpu().float().numpy()
            groups: Dict[str, List[int]] = defaultdict(list)
            for i, uid in enumerate(uid_index):
                groups[str(uid)].append(i)

            n_groups = len(groups)
            if n_groups == 0:
                return out

            learnable = 0
            all_zero = 0
            all_saturated = 0
            middle_collapse = 0
            low_outcome = 0
            stds: List[float] = []
            ranges: List[float] = []
            means: List[float] = []
            sizes: List[int] = []

            for uid, idxs in groups.items():
                scores = outcome_scores[idxs]
                sizes.append(len(idxs))
                g_mean = float(np.mean(scores))
                g_std = float(np.std(scores))
                g_max = float(np.max(scores))
                g_min = float(np.min(scores))
                means.append(g_mean)
                stds.append(g_std)
                ranges.append(g_max - g_min)

                if g_std > LEARNABLE_STD_THRESHOLD:
                    learnable += 1
                if np.all(scores < 1e-6):
                    all_zero += 1
                if np.all(scores >= HERO_MULTIPLIER_THRESHOLD):
                    all_saturated += 1
                if np.all((scores >= MIDDLE_BAND_LOW) & (scores <= MIDDLE_BAND_HIGH)):
                    middle_collapse += 1
                if g_max <= 0.4:
                    low_outcome += 1

            out["group/num_groups"] = float(n_groups)
            out["group/avg_group_size"] = float(np.mean(sizes))
            out["group/learnable_ratio"] = learnable / n_groups
            out["group/all_zero_ratio"] = all_zero / n_groups
            out["group/all_saturated_ratio"] = all_saturated / n_groups
            out["group/middle_band_collapse_ratio"] = middle_collapse / n_groups
            out["group/low_outcome_group_ratio"] = low_outcome / n_groups
            out["group/outcome_std_mean"] = float(np.mean(stds))
            out["group/outcome_range_mean"] = float(np.mean(ranges))
            out["group/outcome_mean_mean"] = float(np.mean(means))

        except Exception as e:
            logger.debug(f"[TrainingMonitor] group metrics failed: {e}")

        return out

    # =========================================================================
    # =========================================================================

    def _compute_advantage_metrics(self, batch) -> Dict[str, float]:
        out: Dict[str, float] = {
            "advantage/nonzero_valid_token_ratio": 0.0,
            "advantage/clip_ratio": 0.0,
            "advantage/abs_mean": 0.0,
            "advantage/abs_p50": 0.0,
            "advantage/abs_p95": 0.0,
            "advantage/abs_p95_over_mean": 0.0,
            "advantage/valid_token_count": 0.0,
        }

        if batch is None or not hasattr(batch, "batch"):
            return out

        try:
            adv = batch.batch.get("advantages", None)
            if adv is None:
                return out

            mask = batch.batch.get("loss_mask", None)
            if mask is None:
                mask = batch.batch.get("response_mask", None)
            if mask is None:
                return out

            if mask.shape != adv.shape:
                m = min(mask.shape[-1], adv.shape[-1])
                mask = mask[..., -m:]
                adv = adv[..., -m:]

            valid_mask = mask.bool()
            valid_adv = adv[valid_mask]
            n_valid = valid_adv.numel()
            if n_valid == 0:
                return out

            abs_adv = valid_adv.abs()
            nonzero = (abs_adv > 1e-6).sum().item()
            clipped = ((abs_adv >= 9.99)).sum().item()

            out["advantage/valid_token_count"] = float(n_valid)
            out["advantage/nonzero_valid_token_ratio"] = nonzero / n_valid
            out["advantage/clip_ratio"] = clipped / n_valid
            out["advantage/abs_mean"] = float(abs_adv.mean().item())
            out["advantage/abs_p50"] = float(torch.quantile(abs_adv.float(), 0.5).item())
            p95 = float(torch.quantile(abs_adv.float(), 0.95).item())
            out["advantage/abs_p95"] = p95
            if out["advantage/abs_mean"] > 1e-6:
                out["advantage/abs_p95_over_mean"] = p95 / out["advantage/abs_mean"]

        except Exception as e:
            logger.debug(f"[TrainingMonitor] advantage metrics failed: {e}")

        return out

    # =========================================================================
    # =========================================================================

    def _update_history(self, metrics: Dict, new_metrics: Dict):
        resp_len = _safe_float(metrics.get("response_length/mean", 0.0))
        if resp_len > 0:
            if self.initial_response_length is None:
                self.initial_response_length = resp_len
            self.hist_response_length.append(resp_len)
        self.hist_grad_norm.append(_safe_float(metrics.get("actor/grad_norm", 0.0)))
        self.hist_pg_loss.append(_safe_float(metrics.get("actor/pg_loss", 0.0)))
        self.hist_entropy.append(_safe_float(metrics.get("actor/entropy_loss", 0.0)))
        self.hist_ppo_kl.append(_safe_float(metrics.get("actor/ppo_kl", 0.0)))
        self.hist_outcome_mean.append(_safe_float(new_metrics.get("group/outcome_mean_mean", 0.0)))

    def _run_anomaly_detection(
        self, step: int, metrics: Dict, new_metrics: Dict
    ) -> List[Dict]:
        alerts: List[Dict] = []

        def push(name, abn, severity, **detail):
            a = self.alert_mgr.feed(step, name, abn, severity=severity, detail=detail)
            if a:
                alerts.append(a)

        nam = new_metrics.get("reward/negative_api_mass_ratio", 0.0)
        push(
            "negative_api_overpower",
            nam > THRESHOLDS["negative_api_mass_ratio_critical"],
            "CRITICAL",
            negative_api_mass_ratio=nam,
            msg=(
                f"Negative API reward overpowers positive "
                f"(ratio={nam:.2f}). Model may learn 'do nothing' strategy."
            ),
        )

        dry = new_metrics.get("loop/api_reward_dry_spell_max", 0.0)
        push(
            "api_reward_dry_spell",
            dry > THRESHOLDS["api_reward_dry_spell_critical"],
            "CRITICAL",
            max_dry_spell=dry,
            msg=f"Trajectories show long API-reward dry spells (max={dry:.0f} consecutive zero-reward steps).",
        )

        sim = new_metrics.get("loop/cross_step_action_similarity_p95", 0.0)
        push(
            "semantic_repetition",
            sim > THRESHOLDS["cross_step_similarity_critical"],
            "CRITICAL",
            p95_similarity=sim,
            msg=f"Cross-step action similarity p95={sim:.2f} — model repeating itself semantically.",
        )

        mid = new_metrics.get("group/middle_band_collapse_ratio", 0.0)
        push(
            "middle_band_collapse",
            mid > THRESHOLDS["middle_band_collapse_critical"],
            "CRITICAL",
            collapse_ratio=mid,
            msg=f"{mid*100:.0f}% of groups collapsed into outcome [{MIDDLE_BAND_LOW}, {MIDDLE_BAND_HIGH}] — no learning signal.",
        )

        corr = new_metrics.get("loop/outcome_vs_length_corr", 0.0)
        push(
            "shortcut_learning",
            corr < THRESHOLDS["outcome_length_corr_critical"],
            "CRITICAL",
            outcome_length_corr=corr,
            msg=f"Outcome negatively correlated with trajectory length (corr={corr:.2f}) — model learns to shortcut.",
        )

        gn = _safe_float(metrics.get("actor/grad_norm", 0.0))
        push(
            "grad_explosion",
            gn > THRESHOLDS["grad_norm_critical"],
            "CRITICAL",
            grad_norm=gn,
            msg=f"Gradient norm exploded: {gn:.2f}",
        )

        kl = _safe_float(metrics.get("actor/ppo_kl", 0.0))
        push(
            "kl_divergence",
            kl > THRESHOLDS["ppo_kl_critical"],
            "CRITICAL",
            ppo_kl=kl,
            msg=f"PPO KL exceeded threshold: {kl:.4f}",
        )

        if (
            self.initial_response_length
            and len(self.hist_response_length) >= 5
        ):
            cur = self.hist_response_length[-1]
            push(
                "length_collapse",
                cur < self.initial_response_length * THRESHOLDS["length_collapse_ratio"],
                "CRITICAL",
                current_length=cur,
                initial_length=self.initial_response_length,
                msg=f"Response length collapsed: {cur:.0f} vs initial {self.initial_response_length:.0f}",
            )

        lr = new_metrics.get("group/learnable_ratio", 1.0)
        if lr < THRESHOLDS["learnable_group_warn"]:
            a = self.alert_mgr.feed(
                step, "learnable_starvation", True,
                severity="WARN",
                detail={"learnable_ratio": lr, "msg": f"Only {lr*100:.0f}% of groups are learnable."},
            )
            if a:
                alerts.append(a)

        return alerts

    # =========================================================================
    # =========================================================================

    def _write_step_log(self, step, metrics, new_metrics, alerts):
        try:
            core = {
                k: _safe_float(metrics.get(k, 0.0))
                for k in [
                    "actor/pg_loss",
                    "actor/entropy_loss",
                    "actor/ppo_kl",
                    "actor/grad_norm",
                    "response_length/mean",
                    "rollout/outcome_reward_sum_mean",
                ]
            }
            record = {
                "step": step,
                "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "core": core,
                "monitor": {k: round(float(v), 6) for k, v in new_metrics.items()},
                "alerts": [
                    {"name": a["name"], "severity": a["severity"]} for a in alerts
                ],
            }
            with open(self.step_log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            logger.debug(f"[TrainingMonitor] step log write failed: {e}")

    def _write_alerts(self, alerts):
        if not alerts:
            return
        try:
            with open(self.alerts_file, "a", encoding="utf-8") as f:
                for a in alerts:
                    line = (
                        f"[{a['timestamp']}] step={a['step']} "
                        f"{a['severity']} {a['name']}: "
                        f"{a['detail'].get('msg', '')} "
                        f"(consecutive={a['consecutive']})"
                    )
                    f.write(line + "\n")
                    if a["severity"] == "CRITICAL":
                        logger.warning(f" {line}")
        except Exception as e:
            logger.debug(f"[TrainingMonitor] alerts write failed: {e}")


# =============================================================================
# =============================================================================

training_monitor = TrainingMonitor()