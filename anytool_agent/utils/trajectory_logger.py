"""
anytool_agent/utils/trajectory_logger.py
Trajectory logging utilities.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger


# =============================================================================
# =============================================================================

LEARNABLE_STD_THRESHOLD = 0.05
ALL_ZERO_MAX = 1e-6
ALL_SATURATED_MIN = 0.80
MIDDLE_BAND_LOW = 0.30
MIDDLE_BAND_HIGH = 0.50

STDOUT_LIST_HEAD = 8
STDOUT_LIST_TAIL = 3
STDOUT_LIST_THRESHOLD = 15

VERDICT_LEARNABLE_RATIO_OK = 0.7
VERDICT_POS_NEG_RATIO_OK = 1.0
VERDICT_CLIP_RATIO_OK = 0.10
VERDICT_NONZERO_ADV_OK = 0.30
VERDICT_KL_OK = 0.10
VERDICT_GRAD_OK = 30.0


# =============================================================================
# =============================================================================

def _r2(x: Any) -> float:
    """Round to 2 decimals, handle None/nan."""
    try:
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return 0.0
        return round(v, 2)
    except (TypeError, ValueError):
        return 0.0


def _r2_list(xs: Any) -> List[float]:
    """Round a list to 2 decimals."""
    if xs is None:
        return []
    try:
        return [_r2(v) for v in xs]
    except TypeError:
        return []


def _fmt_list_compact(xs: List[float], width: int = 5) -> str:
    """Format list as [.25,.50,.50,.00,.50] style for stdout; truncate if long."""
    if not xs:
        return "[]"

    def fmt_one(v: float) -> str:
        if abs(v) < 0.005:
            s = "0"
        else:
            s = f"{v:.2f}"
            if s.startswith("0."):
                s = s[1:]
            elif s.startswith("-0."):
                s = "-" + s[2:]
        return s.rjust(width)

    if len(xs) > STDOUT_LIST_THRESHOLD:
        head = [fmt_one(v) for v in xs[:STDOUT_LIST_HEAD]]
        tail = [fmt_one(v) for v in xs[-STDOUT_LIST_TAIL:]]
        return "[" + ",".join(head) + ", ..., " + ",".join(tail) + "]"
    return "[" + ",".join(fmt_one(v) for v in xs) + "]"


def _outcome_histogram(scores: List[float]) -> Dict[str, int]:
    """Bucket outcome scores for histogram display."""
    buckets = {"0": 0, "0-0.3": 0, "0.3-0.6": 0, "0.6-0.8": 0, ">0.8": 0}
    for s in scores:
        if s < 1e-6:
            buckets["0"] += 1
        elif s < 0.3:
            buckets["0-0.3"] += 1
        elif s < 0.6:
            buckets["0.3-0.6"] += 1
        elif s < 0.8:
            buckets["0.6-0.8"] += 1
        else:
            buckets[">0.8"] += 1
    return buckets


def _hist_bar(hist: Dict[str, int]) -> str:
    """Render histogram as bar chars for stdout."""
    out = []
    for k, v in hist.items():
        bars = "█" * v if v > 0 else "·"
        out.append(f"[{k}]{bars}")
    return " ".join(out)


def _extract_apis_from_text(text: str) -> List[str]:
    """Extract apis.xxx.yyy calls from a code block."""
    if not text:
        return []
    return re.findall(r"apis\.\w+\.\w+", text)


# =============================================================================
# =============================================================================

@dataclass
class TrajectoryRecord:


    traj_uid: str
    group_uid: str
    task_id: str
    query_preview: str = ""

    gt_apis_all: List[str] = field(default_factory=list)
    gt_apis_hit: List[str] = field(default_factory=list)
    step_hit_gt_apis: List[List[str]] = field(default_factory=list)

    step_api_rewards: List[float] = field(default_factory=list)
    step_rep_rewards: List[float] = field(default_factory=list)
    step_fmt_rewards: List[float] = field(default_factory=list)
    step_api_details: List[str] = field(default_factory=list)

    apis_per_step: List[str] = field(default_factory=list)

    hallucination_steps: List[int] = field(default_factory=list)
    loop_retry_steps: List[int] = field(default_factory=list)
    exec_error_steps: List[int] = field(default_factory=list)

    # Outcome
    outcome_score: float = 0.0
    n_steps: int = 0
    is_terminated: bool = False
    termination_reason: str = ""

    r_raw: List[float] = field(default_factory=list)
    r_soft: List[float] = field(default_factory=list)
    r_hard: List[float] = field(default_factory=list)
    mean_r_soft: float = 0.0
    outcome_adv: float = 0.0
    soft_modulation: List[float] = field(default_factory=list)
    hard_penalty: List[float] = field(default_factory=list)
    final_advantage: List[float] = field(default_factory=list)
    alpha: float = 0.0
    beta: float = 0.0
    advantage_attached: bool = False

    # Scarcity
    scarcity_multiplier_per_step: List[float] = field(default_factory=list)

    @property
    def gt_coverage(self) -> float:
        if not self.gt_apis_all:
            return 0.0
        return len(set(self.gt_apis_hit) & set(self.gt_apis_all)) / len(set(self.gt_apis_all))

    @property
    def cross_zero_step_idxs(self) -> List[int]:

        if not self.advantage_attached or not self.final_advantage:
            return []
        idxs = []
        for i, fa in enumerate(self.final_advantage):
            if self.outcome_adv > 0 and fa < -1e-6:
                idxs.append(i)
            elif self.outcome_adv < 0 and fa > 1e-6:
                idxs.append(i)
        return idxs

    def to_jsonl_dict(self, idx_in_group: int) -> Dict[str, Any]:
        return {
            "idx_in_group": idx_in_group,
            "traj_uid": self.traj_uid,
            "outcome_score": _r2(self.outcome_score),
            "n_steps": self.n_steps,
            "is_terminated": self.is_terminated,
            "termination_reason": self.termination_reason,
            "gt_apis_hit": sorted(self.gt_apis_hit),
            "gt_coverage": _r2(self.gt_coverage),
            "apis_per_step": self.apis_per_step,
            "step_rewards": {
                "api": _r2_list(self.step_api_rewards),
                "rep": _r2_list(self.step_rep_rewards),
                "fmt": _r2_list(self.step_fmt_rewards),
                "details": self.step_api_details,
            },
            "step_flags": {
                "hallucination": self.hallucination_steps,
                "loop_retry": self.loop_retry_steps,
                "exec_error": self.exec_error_steps,
            },
            "advantage_stages": {
                "r_raw": _r2_list(self.r_raw),
                "r_soft": _r2_list(self.r_soft),
                "r_hard": _r2_list(self.r_hard),
                "mean_r_soft": _r2(self.mean_r_soft),
                "outcome_adv": _r2(self.outcome_adv),
                "soft_modulation": _r2_list(self.soft_modulation),
                "hard_penalty": _r2_list(self.hard_penalty),
                "final_advantage": _r2_list(self.final_advantage),
            },
            "advantage_meta": {
                "alpha": _r2(self.alpha),
                "beta": _r2(self.beta),
                "sign_A_outcome": 1.0 if self.outcome_adv > 0 else (-1.0 if self.outcome_adv < 0 else 0.0),
                "cross_zero_step_idxs": self.cross_zero_step_idxs,
                "scarcity_multiplier_per_step": _r2_list(self.scarcity_multiplier_per_step),
            },
        }


@dataclass
class GroupSummary:

    group_uid: str
    task_id: str
    query_preview: str
    gt_apis_all: List[str]
    trajectories: List[TrajectoryRecord]

    @property
    def outcome_scores(self) -> List[float]:
        return [t.outcome_score for t in self.trajectories]

    @property
    def outcome_mean(self) -> float:
        return float(np.mean(self.outcome_scores)) if self.outcome_scores else 0.0

    @property
    def outcome_std(self) -> float:
        return float(np.std(self.outcome_scores)) if self.outcome_scores else 0.0

    @property
    def flag(self) -> Optional[str]:
        scores = self.outcome_scores
        if not scores:
            return None
        arr = np.array(scores)
        if np.all(arr < ALL_ZERO_MAX):
            return "all_zero"
        if np.all(arr >= ALL_SATURATED_MIN):
            return "all_saturated"
        if np.all((arr >= MIDDLE_BAND_LOW) & (arr <= MIDDLE_BAND_HIGH)):
            return "middle_collapse"
        return None

    @property
    def is_learnable(self) -> bool:
        return self.outcome_std > LEARNABLE_STD_THRESHOLD

    def sorted_trajectories(self) -> List[TrajectoryRecord]:

        return sorted(self.trajectories, key=lambda t: -t.outcome_score)


# =============================================================================
# BatchSummary
# =============================================================================

class BatchSummary:


    def __init__(
        self,
        global_step: int,
        groups: List[GroupSummary],
        delta_from_last: Dict[str, float],
        metrics_snapshot: Dict[str, Any],
        file_writer_fn,
    ):
        self.global_step = global_step
        self.groups = groups
        self.delta_from_last = delta_from_last
        self.metrics_snapshot = metrics_snapshot or {}
        self._file_writer_fn = file_writer_fn
        self.ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._compute()

    def _compute(self) -> None:
        all_trajs = [t for g in self.groups for t in g.trajectories]
        self.n_trajectories = len(all_trajs)
        self.n_groups = len(self.groups)
        self.total_steps = sum(t.n_steps for t in all_trajs)

        # Outcome
        scores = [t.outcome_score for t in all_trajs]
        self.outcome_mean = float(np.mean(scores)) if scores else 0.0
        self.outcome_std = float(np.std(scores)) if scores else 0.0
        self.outcome_median = float(np.median(scores)) if scores else 0.0
        self.outcome_hist = _outcome_histogram(scores)

        self.n_learnable = 0
        self.n_all_zero = 0
        self.n_all_saturated = 0
        self.n_middle_collapse = 0
        self.n_low_variance = 0

        for g in self.groups:
            if g.flag == "all_zero":
                self.n_all_zero += 1
            elif g.flag == "all_saturated":
                self.n_all_saturated += 1
            elif g.flag == "middle_collapse":
                self.n_middle_collapse += 1
            elif g.is_learnable:
                self.n_learnable += 1
            else:
                self.n_low_variance += 1

        # Reward signal
        self.api_hits_total = sum(
            sum(1 for r in t.step_api_rewards if r > 1e-6) for t in all_trajs
        )
        covs = [t.gt_coverage for t in all_trajs if t.gt_apis_all]
        self.gt_coverage_mean = float(np.mean(covs)) if covs else 0.0

        all_gt: set = set()
        all_hit: set = set()
        for t in all_trajs:
            all_gt.update(t.gt_apis_all)
            all_hit.update(t.gt_apis_hit)
        self.gt_apis_never_hit = sorted(all_gt - all_hit)

        self.penalty_hallu = sum(len(t.hallucination_steps) for t in all_trajs)
        self.penalty_loop = sum(len(t.loop_retry_steps) for t in all_trajs)
        self.penalty_rep = sum(
            1 for t in all_trajs for r in t.step_rep_rewards if r < -1e-6
        )
        self.penalty_fmt = sum(
            1 for t in all_trajs for r in t.step_fmt_rewards if r < -1e-6
        )
        self.exec_error_total = sum(len(t.exec_error_steps) for t in all_trajs)

        pos = sum(r for t in all_trajs for r in t.step_api_rewards if r > 0)
        neg = abs(sum(r for t in all_trajs for r in t.step_api_rewards if r < 0))
        if pos > 1e-6:
            self.pos_neg_api_mass_ratio = pos / max(neg, 1e-6)
        elif neg > 1e-6:
            self.pos_neg_api_mass_ratio = 0.0
        else:
            self.pos_neg_api_mass_ratio = 1.0

        # Advantage
        all_adv: List[float] = []
        total_steps_with_stages = 0
        cross_zero = 0
        soft_dominant = 0
        hard_triggered = 0
        for t in all_trajs:
            if not t.advantage_attached:
                continue
            n = len(t.final_advantage)
            total_steps_with_stages += n
            all_adv.extend(t.final_advantage)
            cross_zero += len(t.cross_zero_step_idxs)
            for i in range(n):
                soft_i = abs(t.soft_modulation[i]) if i < len(t.soft_modulation) else 0.0
                hard_i = abs(t.hard_penalty[i]) if i < len(t.hard_penalty) else 0.0
                if soft_i >= hard_i:
                    soft_dominant += 1
                if hard_i > 1e-6:
                    hard_triggered += 1

        self.adv_nonzero_ratio = 0.0
        self.adv_abs_mean = 0.0
        self.adv_abs_p95 = 0.0
        self.adv_clip_ratio = 0.0
        if all_adv:
            arr = np.array(all_adv)
            abs_arr = np.abs(arr)
            self.adv_nonzero_ratio = float((abs_arr > 1e-6).sum() / max(1, len(arr)))
            self.adv_abs_mean = float(abs_arr.mean())
            self.adv_abs_p95 = float(np.percentile(abs_arr, 95))
            self.adv_clip_ratio = float((abs_arr >= 9.99).sum() / max(1, len(arr)))
        self.adv_cross_zero_steps = cross_zero
        self.adv_soft_dominant_steps = soft_dominant
        self.adv_hard_triggered_steps = hard_triggered
        self._total_adv_steps = total_steps_with_stages

        self.alpha = 0.0
        self.beta = 0.0
        for t in all_trajs:
            if t.advantage_attached:
                self.alpha = t.alpha
                self.beta = t.beta
                break

        # Scarcity
        all_mults = [
            m for t in all_trajs for m in t.scarcity_multiplier_per_step
            if abs(m - 1.0) > 1e-6
        ]
        self.scarcity_affected_steps = len(all_mults)
        self.scarcity_mean_mult = float(np.mean(all_mults)) if all_mults else 1.0
        self.scarcity_max_mult = float(np.max(all_mults)) if all_mults else 1.0

        self.v11_recovery_bonus_count = sum(
            sum(1 for d in t.step_api_details if "+recovery" in d) for t in all_trajs
        )
        self.v11_pagination_bonus_count = sum(
            sum(1 for d in t.step_api_details if "+page" in d) for t in all_trajs
        )
        self.v11_dup_zero_count = sum(
            sum(1 for d in t.step_api_details if "no-reward" in d) for t in all_trajs
        )
        self.v11_write_first_error_count = sum(
            sum(1 for d in t.step_api_details if "write-first-error" in d)
            for t in all_trajs
        )
        self.v11_complete_task_penalized = sum(
            1 for t in all_trajs
            for d in t.step_api_details
            if "complete_task" in d and "outcome-bound" in d
        )
        self.v11_complete_task_penalty_triggered = sum(
            sum(
                1 for i, d in enumerate(t.step_api_details)
                if "complete_task" in d and i < len(t.step_api_rewards) and t.step_api_rewards[i] < -0.5
            )
            for t in all_trajs
        )

        # Dynamics
        self.pg_loss = float(self.metrics_snapshot.get("actor/pg_loss", 0.0) or 0.0)
        self.entropy = float(self.metrics_snapshot.get("actor/entropy_loss", 0.0) or 0.0)
        self.ppo_kl = float(self.metrics_snapshot.get("actor/ppo_kl", 0.0) or 0.0)
        self.grad_norm = float(self.metrics_snapshot.get("actor/grad_norm", 0.0) or 0.0)
        self.response_len = float(
            self.metrics_snapshot.get("response_length/mean", 0.0) or 0.0
        )

        # Verdict
        self.verdict, self.verdict_reasons = self._compute_verdict()

    def _compute_verdict(self) -> Tuple[str, List[str]]:
        good: List[str] = []
        bad: List[str] = []

        if self.n_groups > 0:
            ratio = self.n_learnable / self.n_groups
            if ratio >= VERDICT_LEARNABLE_RATIO_OK:
                good.append(f"{int(ratio*100)}% groups learnable")
            else:
                bad.append(f"only {int(ratio*100)}% groups learnable")

        delta = self.delta_from_last.get("mean", None)
        if delta is not None:
            if delta > 0.01:
                good.append(f"outcome improving (+{delta:.2f})")
            elif delta < -0.01:
                bad.append(f"outcome dropping ({delta:+.2f})")

        if self.pos_neg_api_mass_ratio >= VERDICT_POS_NEG_RATIO_OK:
            good.append(f"pos/neg api mass={self.pos_neg_api_mass_ratio:.2f}")
        else:
            bad.append(f"negative api mass dominates (ratio={self.pos_neg_api_mass_ratio:.2f})")

        if self.adv_clip_ratio < VERDICT_CLIP_RATIO_OK:
            good.append(f"low clip ({self.adv_clip_ratio*100:.1f}%)")
        else:
            bad.append(f"high clip ({self.adv_clip_ratio*100:.1f}%)")

        if self.adv_nonzero_ratio >= VERDICT_NONZERO_ADV_OK:
            good.append(f"nonzero adv {int(self.adv_nonzero_ratio*100)}%")
        else:
            bad.append(f"advantage mostly zero ({int(self.adv_nonzero_ratio*100)}% nonzero)")

        if self.ppo_kl > VERDICT_KL_OK:
            bad.append(f"KL high ({self.ppo_kl:.3f})")
        if self.grad_norm > VERDICT_GRAD_OK:
            bad.append(f"grad norm high ({self.grad_norm:.1f})")

        if not bad:
            label = " EFFECTIVE BATCH"
        elif len(bad) >= 3 or any("high" in b or "dominates" in b for b in bad):
            label = " INEFFECTIVE BATCH"
        else:
            label = "️  DEGRADED BATCH"

        return label, good + [f" {b}" for b in bad]

    # -------------------------------------------------------------- stdout

    def print_stdout(self) -> None:
        lines: List[str] = []
        lines.append("=" * 60)
        lines.append(f"  BATCH SUMMARY @ step={self.global_step}   ({self.ts})")
        lines.append("=" * 60)
        lines.append(
            f"Scale:        {self.n_trajectories} trajectories × {self.total_steps} steps  "
            f"|  {self.n_groups} groups"
        )
        lines.append("")

        lines.append("── OUTCOME (Task Success) ─────────────────────────────")
        lines.append(
            f"  mean={_r2(self.outcome_mean)}  std={_r2(self.outcome_std)}  "
            f"median={_r2(self.outcome_median)}"
        )
        lines.append(f"  histogram: {_hist_bar(self.outcome_hist)}")
        if self.delta_from_last:
            dm = self.delta_from_last.get("mean", None)
            ds = self.delta_from_last.get("std", None)
            if dm is not None or ds is not None:
                trend = []
                if dm is not None:
                    arrow = "↑" if dm > 0 else ("↓" if dm < 0 else "→")
                    trend.append(f"outcome_mean {dm:+.2f} {arrow}")
                if ds is not None:
                    arrow = "↑" if ds > 0 else ("↓" if ds < 0 else "→")
                    trend.append(f"std {ds:+.2f} {arrow}")
                lines.append(f"  trend vs last batch: {'   '.join(trend)}")
        lines.append("")

        lines.append("── LEARNABILITY (GRPO Signal Quality) ─────────────────")
        ng = max(1, self.n_groups)
        lines.append(
            f"  learnable groups:  {self.n_learnable}/{self.n_groups} "
            f"({int(self.n_learnable/ng*100)}%)        <- within-group variance; has gradient"
        )
        lines.append(f"  all-zero groups:   {self.n_all_zero}/{self.n_groups} ({int(self.n_all_zero/ng*100)}%)     <- all groups failed = zero gradient")
        lines.append(f"  all-saturated:     {self.n_all_saturated}/{self.n_groups} ({int(self.n_all_saturated/ng*100)}%)     <- all groups saturated = zero gradient")
        lines.append(f"  middle-collapse:   {self.n_middle_collapse}/{self.n_groups} ({int(self.n_middle_collapse/ng*100)}%)     <- all groups in [.3,.5]")
        lines.append(f"  low-variance:      {self.n_low_variance}/{self.n_groups} ({int(self.n_low_variance/ng*100)}%)     <- low within-group variance; no gradient")
        lines.append("")

        lines.append("── REWARD SIGNAL ──────────────────────────────────────")
        avg_hits = self.api_hits_total / max(1, self.n_trajectories)
        lines.append(f"  API hits:          {self.api_hits_total} total  (avg {avg_hits:.1f}/traj)")
        never = ",".join(self.gt_apis_never_hit[:5])
        if len(self.gt_apis_never_hit) > 5:
            never += f",... (+{len(self.gt_apis_never_hit)-5})"
        lines.append(
            f"  GT coverage:       mean={_r2(self.gt_coverage_mean)}  "
            f"never_hit=[{never}]"
        )
        lines.append(
            f"  Penalties:         hallu={self.penalty_hallu}  loop={self.penalty_loop}  "
            f"rep={self.penalty_rep}  fmt={self.penalty_fmt}  exec_err={self.exec_error_total}"
        )
        pn_healthy = "healthy" if self.pos_neg_api_mass_ratio >= VERDICT_POS_NEG_RATIO_OK else "UNHEALTHY"
        lines.append(f"  pos/neg api mass:  ratio={_r2(self.pos_neg_api_mass_ratio)} ({pn_healthy})")
        lines.append("")

        lines.append("── ADVANTAGE (What PPO Actually Sees) ─────────────────")
        lines.append(f"  nonzero token ratio:   {int(self.adv_nonzero_ratio*100)}%")
        lines.append(
            f"  abs_mean={_r2(self.adv_abs_mean)}  abs_p95={_r2(self.adv_abs_p95)}  "
            f"clip_ratio={self.adv_clip_ratio*100:.1f}%"
        )
        tot = max(1, self._total_adv_steps)
        lines.append(
            f"  cross_zero steps:      {self.adv_cross_zero_steps}/{self._total_adv_steps}  "
            f"({self.adv_cross_zero_steps/tot*100:.1f}%)   <- hard penalty crosses modulation on this step"
        )
        lines.append(
            f"  soft dominant:         {self.adv_soft_dominant_steps}/{self._total_adv_steps} "
            f"({self.adv_soft_dominant_steps/tot*100:.0f}%)    <- soft modulation dominates"
        )
        lines.append(
            f"  hard triggered:        {self.adv_hard_triggered_steps}/{self._total_adv_steps} "
            f"({self.adv_hard_triggered_steps/tot*100:.0f}%)    <- hard-penalty component present"
        )
        lines.append("")

        lines.append("── MODULATION & SCARCITY ──────────────────────────────")
        lines.append(f"  α={_r2(self.alpha)}  β={_r2(self.beta)}")
        lines.append(
            f"  scarcity affected:  {self.scarcity_affected_steps} steps  "
            f"mean_mult={_r2(self.scarcity_mean_mult)}  max_mult={_r2(self.scarcity_max_mult)}"
        )
        lines.append("")

        lines.append("── TRAINING DYNAMICS ──────────────────────────────────")
        lines.append(
            f"  pg_loss={_r2(self.pg_loss)}  entropy={_r2(self.entropy)}  "
            f"ppo_kl={self.ppo_kl:.3f}  grad_norm={_r2(self.grad_norm)}"
        )
        lines.append(f"  response_len={int(self.response_len)}")
        lines.append("")

        lines.append("═" * 60)
        lines.append(f"  VERDICT:  {self.verdict}")
        for r in self.verdict_reasons:
            lines.append(f"  • {r}")
        lines.append("═" * 60)
        lines.append("")

        for g in self.groups:
            flag_str = ""
            if g.flag == "all_zero":
                flag_str = "   ALL-ZERO"
            elif g.flag == "all_saturated":
                flag_str = "   ALL-SATURATED"
            elif g.flag == "middle_collapse":
                flag_str = "   MIDDLE-COLLAPSE"

            lines.append(
                f"GROUP {g.group_uid[:8]} (task={g.task_id})  "
                f"learnable={g.is_learnable}  "
                f"outcome_mean={_r2(g.outcome_mean)} std={_r2(g.outcome_std)}"
                f"{flag_str}"
            )
            lines.append("─" * 56)

            if g.flag == "all_zero":
                lines.append(f"  #0-{len(g.trajectories)-1}: all outcomes = 0.00, no learning signal")
                lines.append("")
                continue

            for idx, t in enumerate(g.sorted_trajectories()):
                cross_str = ""
                if t.advantage_attached and t.cross_zero_step_idxs:
                    cross_str = f"    cross_zero={t.cross_zero_step_idxs}"

                lines.append(
                    f"  #{idx} out={_r2(t.outcome_score)} cov={_r2(t.gt_coverage)}  "
                    f"n={t.n_steps}  A_out={t.outcome_adv:+.2f}"
                )
                lines.append(f"     api    {_fmt_list_compact(t.step_api_rewards)}")
                if any(abs(r) > 1e-6 for r in t.step_rep_rewards):
                    lines.append(f"     rep    {_fmt_list_compact(t.step_rep_rewards)}")
                if any(abs(r) > 1e-6 for r in t.step_fmt_rewards):
                    lines.append(f"     fmt    {_fmt_list_compact(t.step_fmt_rewards)}")
                if t.advantage_attached:
                    lines.append(
                        f"     r_soft {_fmt_list_compact(t.r_soft)}   "
                        f"r_hard {_fmt_list_compact(t.r_hard)}"
                    )
                    lines.append(
                        f"     soft_m {_fmt_list_compact(t.soft_modulation)}  "
                        f"hard_p {_fmt_list_compact(t.hard_penalty)}"
                    )
                    lines.append(f"     FINAL  {_fmt_list_compact(t.final_advantage)}{cross_str}")
                lines.append("")

        print("\n".join(lines), flush=True)

    # -------------------------------------------------------------- wandb

    def as_wandb_metrics(self) -> Dict[str, float]:
        ng = max(1, self.n_groups)
        tot = max(1, self._total_adv_steps)
        return {
            "tl/outcome_mean": self.outcome_mean,
            "tl/outcome_std": self.outcome_std,
            "tl/outcome_median": self.outcome_median,
            "tl/learnable_ratio": self.n_learnable / ng,
            "tl/all_zero_ratio": self.n_all_zero / ng,
            "tl/all_saturated_ratio": self.n_all_saturated / ng,
            "tl/middle_collapse_ratio": self.n_middle_collapse / ng,
            "tl/low_variance_ratio": self.n_low_variance / ng,
            "tl/api_hits_total": self.api_hits_total,
            "tl/gt_coverage_mean": self.gt_coverage_mean,
            "tl/gt_never_hit_count": len(self.gt_apis_never_hit),
            "tl/penalty_hallu": self.penalty_hallu,
            "tl/penalty_loop": self.penalty_loop,
            "tl/penalty_rep": self.penalty_rep,
            "tl/penalty_fmt": self.penalty_fmt,
            "tl/exec_error_total": self.exec_error_total,
            "tl/pos_neg_api_mass_ratio": self.pos_neg_api_mass_ratio,
            "tl/adv_nonzero_ratio": self.adv_nonzero_ratio,
            "tl/adv_abs_mean": self.adv_abs_mean,
            "tl/adv_abs_p95": self.adv_abs_p95,
            "tl/adv_clip_ratio": self.adv_clip_ratio,
            "tl/adv_cross_zero_ratio": self.adv_cross_zero_steps / tot,
            "tl/adv_soft_dominant_ratio": self.adv_soft_dominant_steps / tot,
            "tl/adv_hard_triggered_ratio": self.adv_hard_triggered_steps / tot,
            "tl/scarcity_affected_steps": self.scarcity_affected_steps,
            "tl/scarcity_mean_mult": self.scarcity_mean_mult,
            "tl/scarcity_max_mult": self.scarcity_max_mult,
            "tl/v11_recovery_bonus": self.v11_recovery_bonus_count,
            "tl/v11_pagination_bonus": self.v11_pagination_bonus_count,
            "tl/v11_dup_zero": self.v11_dup_zero_count,
            "tl/v11_write_first_error": self.v11_write_first_error_count,
            "tl/v11_complete_task_penalty": self.v11_complete_task_penalty_triggered,
        }

    # -------------------------------------------------------------- files

    def to_batch_jsonl_dict(self) -> Dict[str, Any]:
        return {
            "global_step": self.global_step,
            "ts": self.ts,
            "n_trajectories": self.n_trajectories,
            "n_groups": self.n_groups,
            "total_steps": self.total_steps,
            "outcome": {
                "mean": _r2(self.outcome_mean),
                "std": _r2(self.outcome_std),
                "median": _r2(self.outcome_median),
                "hist": self.outcome_hist,
                "delta_from_last": {k: _r2(v) for k, v in self.delta_from_last.items()},
            },
            "learnability": {
                "learnable": self.n_learnable,
                "all_zero": self.n_all_zero,
                "all_saturated": self.n_all_saturated,
                "middle_collapse": self.n_middle_collapse,
                "low_variance": self.n_low_variance,
            },
            "reward_signal": {
                "api_hits_total": self.api_hits_total,
                "gt_coverage_mean": _r2(self.gt_coverage_mean),
                "gt_apis_never_hit": self.gt_apis_never_hit,
                "penalty_triggers": {
                    "hallucination": self.penalty_hallu,
                    "loop_retry": self.penalty_loop,
                    "repetition": self.penalty_rep,
                    "format": self.penalty_fmt,
                    "exec_error": self.exec_error_total,
                },
                "pos_neg_api_mass_ratio": _r2(self.pos_neg_api_mass_ratio),
            },
            "advantage": {
                "nonzero_ratio": _r2(self.adv_nonzero_ratio),
                "abs_mean": _r2(self.adv_abs_mean),
                "abs_p95": _r2(self.adv_abs_p95),
                "clip_ratio": _r2(self.adv_clip_ratio),
                "cross_zero_steps": self.adv_cross_zero_steps,
                "soft_dominant_steps": self.adv_soft_dominant_steps,
                "hard_triggered_steps": self.adv_hard_triggered_steps,
            },
            "modulation": {"alpha": _r2(self.alpha), "beta": _r2(self.beta)},
            "v11_mechanisms": {
                "recovery_bonus_triggered": self.v11_recovery_bonus_count,
                "pagination_bonus_triggered": self.v11_pagination_bonus_count,
                "dup_zero_triggered": self.v11_dup_zero_count,
                "write_first_error_triggered": self.v11_write_first_error_count,
                "complete_task_penalty_triggered": self.v11_complete_task_penalty_triggered,
            },
            "scarcity": {
                "affected_steps": self.scarcity_affected_steps,
                "mean_multiplier": _r2(self.scarcity_mean_mult),
                "max_multiplier": _r2(self.scarcity_max_mult),
            },
            "dynamics": {
                "pg_loss": _r2(self.pg_loss),
                "entropy": _r2(self.entropy),
                "ppo_kl": _r2(self.ppo_kl),
                "grad_norm": _r2(self.grad_norm),
                "response_len": int(self.response_len),
            },
            "verdict": self.verdict,
        }

    def write_files(self) -> None:
        if self._file_writer_fn is not None:
            self._file_writer_fn(self)


# =============================================================================
# =============================================================================

class TrajectoryLogger:




    def __init__(self, output_dir: str = "./TRAINING_LOGS"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.batch_file = self.output_dir / "batch_summary.jsonl"
        self.traj_file = self.output_dir / "trajectories.jsonl"

        self._records: Dict[str, TrajectoryRecord] = {}
        self._uid_to_group: Dict[str, str] = {}

        self._last_outcome_mean: Optional[float] = None
        self._last_outcome_std: Optional[float] = None

        logger.info(f" TrajectoryLogger initialized. Output dir: {self.output_dir}")

    def set_output_dir(self, output_dir: str) -> None:
        """Point logger output under experiment rollout dir (e.g. rollout_log/tl/)."""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.batch_file = self.output_dir / "batch_summary.jsonl"
        self.traj_file = self.output_dir / "trajectories.jsonl"
        logger.info(f"[TrajectoryLogger] output dir -> {self.output_dir}")


    def record_trajectory(
        self,
        *,
        traj_uid: str,
        group_uid: str,
        task_id: str,
        query_preview: str,
        gt_apis_all: List[str],
        gt_apis_hit: List[str],
        step_hit_gt_apis: List[List[str]],
        step_api_rewards: List[float],
        step_rep_rewards: List[float],
        step_fmt_rewards: List[float],
        apis_per_step: List[str],
        step_api_details: Optional[List[str]] = None,
        hallucination_steps: List[int],
        loop_retry_steps: List[int],
        exec_error_steps: List[int],
        outcome_score: float,
        n_steps: int,
        is_terminated: bool,
        termination_reason: str,
    ) -> None:
        rec = TrajectoryRecord(
            traj_uid=traj_uid,
            group_uid=group_uid,
            task_id=task_id,
            query_preview=(query_preview or "")[:120],
            gt_apis_all=list(gt_apis_all or []),
            gt_apis_hit=list(gt_apis_hit or []),
            step_hit_gt_apis=[list(x) for x in (step_hit_gt_apis or [])],
            step_api_rewards=list(step_api_rewards or []),
            step_rep_rewards=list(step_rep_rewards or []),
            step_fmt_rewards=list(step_fmt_rewards or []),
            step_api_details=list(step_api_details or []),
            apis_per_step=list(apis_per_step or []),
            hallucination_steps=list(hallucination_steps or []),
            loop_retry_steps=list(loop_retry_steps or []),
            exec_error_steps=list(exec_error_steps or []),
            outcome_score=float(outcome_score or 0.0),
            n_steps=int(n_steps),
            is_terminated=bool(is_terminated),
            termination_reason=str(termination_reason or ""),
        )
        self._records[traj_uid] = rec
        self._uid_to_group[traj_uid] = group_uid


    def attach_advantage_stages(
        self,
        *,
        traj_uids: List[str],
        per_step_r_raw: List[List[float]],
        per_step_r_soft: List[List[float]],
        per_step_r_hard: List[List[float]],
        outcome_adv_scalar: List[float],
        mean_r_soft_per_traj: List[float],
        per_step_soft_modulation: List[List[float]],
        per_step_hard_penalty: List[List[float]],
        per_step_final_advantage: List[List[float]],
        alpha: float,
        beta: float,
    ) -> None:
        n = len(traj_uids)
        for i in range(n):
            uid = traj_uids[i]
            rec = self._records.get(uid)
            if rec is None:
                rec = TrajectoryRecord(
                    traj_uid=uid,
                    group_uid=self._uid_to_group.get(uid, uid),
                    task_id="unknown",
                )
                self._records[uid] = rec

            rec.r_raw = list(per_step_r_raw[i]) if i < len(per_step_r_raw) else []
            rec.r_soft = list(per_step_r_soft[i]) if i < len(per_step_r_soft) else []
            rec.r_hard = list(per_step_r_hard[i]) if i < len(per_step_r_hard) else []
            rec.outcome_adv = float(outcome_adv_scalar[i]) if i < len(outcome_adv_scalar) else 0.0
            rec.mean_r_soft = float(mean_r_soft_per_traj[i]) if i < len(mean_r_soft_per_traj) else 0.0
            rec.soft_modulation = list(per_step_soft_modulation[i]) if i < len(per_step_soft_modulation) else []
            rec.hard_penalty = list(per_step_hard_penalty[i]) if i < len(per_step_hard_penalty) else []
            rec.final_advantage = list(per_step_final_advantage[i]) if i < len(per_step_final_advantage) else []
            rec.alpha = float(alpha)
            rec.beta = float(beta)
            rec.advantage_attached = True


    def attach_scarcity(
        self,
        traj_uids: List[str],
        multiplier_per_step: List[List[float]],
    ) -> None:
        for i, uid in enumerate(traj_uids):
            rec = self._records.get(uid)
            if rec is None:
                continue
            rec.scarcity_multiplier_per_step = (
                list(multiplier_per_step[i]) if i < len(multiplier_per_step) else []
            )


    def flush(
        self,
        global_step: int,
        metrics_snapshot: Optional[Dict[str, Any]] = None,
        group_uid_order: Optional[List[str]] = None,
    ) -> BatchSummary:
        groups_dict: Dict[str, List[TrajectoryRecord]] = defaultdict(list)
        for rec in self._records.values():
            groups_dict[rec.group_uid].append(rec)

        if group_uid_order:
            ordered_uids = [u for u in group_uid_order if u in groups_dict]
            for u in groups_dict.keys():
                if u not in ordered_uids:
                    ordered_uids.append(u)
        else:
            ordered_uids = list(groups_dict.keys())

        groups: List[GroupSummary] = []
        for guid in ordered_uids:
            recs = groups_dict[guid]
            if not recs:
                continue
            first = recs[0]
            groups.append(GroupSummary(
                group_uid=guid,
                task_id=first.task_id,
                query_preview=first.query_preview,
                gt_apis_all=list(first.gt_apis_all),
                trajectories=recs,
            ))

        delta: Dict[str, float] = {}
        cur_scores = [t.outcome_score for g in groups for t in g.trajectories]
        cur_mean = float(np.mean(cur_scores)) if cur_scores else 0.0
        cur_std = float(np.std(cur_scores)) if cur_scores else 0.0
        if self._last_outcome_mean is not None:
            delta["mean"] = cur_mean - self._last_outcome_mean
            delta["std"] = cur_std - (self._last_outcome_std or 0.0)
        self._last_outcome_mean = cur_mean
        self._last_outcome_std = cur_std

        summary = BatchSummary(
            global_step=global_step,
            groups=groups,
            delta_from_last=delta,
            metrics_snapshot=metrics_snapshot or {},
            file_writer_fn=self._write_files,
        )
        summary.write_files()

        self._records.clear()
        self._uid_to_group.clear()
        return summary


    def _write_files(self, summary: BatchSummary) -> None:
        try:
            with open(self.batch_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(summary.to_batch_jsonl_dict(), ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"[TrajectoryLogger] write batch_summary failed: {e}")

        try:
            with open(self.traj_file, "a", encoding="utf-8") as f:
                for g in summary.groups:
                    header = {
                        "__group_header__": True,
                        "global_step": summary.global_step,
                        "group_uid": g.group_uid,
                        "task_id": g.task_id,
                        "query_preview": g.query_preview,
                        "gt_apis_all": sorted(g.gt_apis_all),
                        "group_stats": {
                            "outcome_mean": _r2(g.outcome_mean),
                            "outcome_std": _r2(g.outcome_std),
                            "is_learnable": g.is_learnable,
                            "flag": g.flag,
                        },
                    }
                    f.write(json.dumps(header, ensure_ascii=False) + "\n")
                    for idx, t in enumerate(g.sorted_trajectories()):
                        f.write(json.dumps(t.to_jsonl_dict(idx), ensure_ascii=False) + "\n")
        except Exception as e:
            logger.warning(f"[TrajectoryLogger] write trajectories failed: {e}")


# =============================================================================
# =============================================================================

def extract_apis_per_step(trajectory) -> List[str]:




    apis: List[str] = []
    steps = getattr(trajectory, "steps", None) or []
    for s in steps:
        if not isinstance(s, dict):
            continue
        if s.get("role") != "assistant":
            continue
        content = s.get("content", "") or ""
        found = _extract_apis_from_text(content)
        apis.append(found[0] if found else "")
    return apis


# =============================================================================
# =============================================================================

trajectory_logger = TrajectoryLogger()