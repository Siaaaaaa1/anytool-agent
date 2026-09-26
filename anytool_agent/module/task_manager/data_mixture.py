"""
anytool_agent/module/task_manager/data_mixture.py
Module: data_mixture.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from abc import ABC, abstractmethod
import copy
import re
from typing import Sequence, List, Optional
import random
import math
from anytool_agent.schema.task import Task, TaskObjective
from loguru import logger


# ---------------------------------------------------------------------------
# Synthetic task quality filter
# ---------------------------------------------------------------------------

_CONDITIONAL_PATTERN = re.compile(
    r"\b(if|unless|otherwise|if not|if there|if i have|if i don't|if i do not|in case)\b",
    re.IGNORECASE,
)


def _is_vacuous_gt(task: Task) -> bool:
    """Return True when a task has an empty critical_gt_diff despite being an action query."""
    meta = getattr(task, "metadata", None) or {}
    gt_diff = meta.get("critical_gt_diff")
    if not gt_diff:
        return False
    return bool(gt_diff.get("is_vacuous_gt", False))


def _has_sparse_critical_diff(task: Task, min_match_fields: int = 3) -> bool:
    """Return True when every critical table has fewer than min_match_fields match_fields."""
    meta = getattr(task, "metadata", None) or {}
    gt_diff = meta.get("critical_gt_diff")
    if not gt_diff:
        return False
    critical_changes = gt_diff.get("critical_changes", {})
    if not critical_changes:
        return False
    for spec in critical_changes.values():
        if isinstance(spec, dict) and len(spec.get("match_fields", [])) >= min_match_fields:
            return False  # at least one table is well-specified
    return True  # all tables are sparse


def _has_conditional_logic(task: Task) -> bool:
    """Return True when the query contains conditional branches (if/unless/otherwise).

    Skips tasks explicitly tagged as Type C — those are intentionally conditional.
    """
    meta = getattr(task, "metadata", None) or {}
    if meta.get("task_type") == "C":
        return False
    query = getattr(task, "query", "") or ""
    return bool(_CONDITIONAL_PATTERN.search(query))


def filter_synthetic_objectives(
    objectives: List[TaskObjective],
    filter_vacuous_gt: bool = True,
    filter_conditional: bool = True,
    filter_sparse_diff: bool = True,
    min_match_fields: int = 3,
) -> List[TaskObjective]:
    """Filter synthetic task objectives by quality criteria.

    Removes:
      - Tasks with vacuous GT (action query but empty critical_gt_diff)
      - Tasks with conditional logic in the query (if/otherwise/unless)
      - Tasks with sparse critical_diff (all tables have < min_match_fields)

    Returns the filtered list and logs the rejection counts.
    """
    n_total = len(objectives)
    n_vacuous = n_conditional = n_sparse = 0
    kept = []
    for obj in objectives:
        task = obj.task if hasattr(obj, "task") else obj
        if filter_vacuous_gt and _is_vacuous_gt(task):
            n_vacuous += 1
            continue
        if filter_conditional and _has_conditional_logic(task):
            n_conditional += 1
            continue
        if filter_sparse_diff and _has_sparse_critical_diff(task, min_match_fields):
            n_sparse += 1
            continue
        kept.append(obj)
    n_rejected = n_total - len(kept)
    logger.info(
        f"[SyntheticFilter] {n_total} → {len(kept)} kept "
        f"(vacuous_gt={n_vacuous}, conditional={n_conditional}, sparse_diff={n_sparse}, "
        f"total_rejected={n_rejected}, rejection_rate={n_rejected/max(n_total,1):.1%})"
    )
    return kept


class MixtureStrategy(ABC):
    """Data Mixture Strategy Interface"""
    
    @property
    def need_synthetic(self) -> bool:
        """Whether the strategy needs synthetic data."""
        return False

    @abstractmethod
    def mix_data(self,
                 synthetic_objectives: List[TaskObjective],
                 original_tasks: Sequence[TaskObjective]) -> List[TaskObjective]:
        """
        Mixes synthetic data and original data.

        Args:
            synthetic_objectives: A list of synthetic task objectives.
            original_tasks: A sequence of original tasks.

        Returns:
            A list of mixed task objectives.
        """
        pass


class UnifiedMixtureStrategy(MixtureStrategy):
    """
    A general-purpose mixture strategy that can cover all common mixing scenarios.

    Examples:
        # Use original data exclusively
        UnifiedMixtureStrategy(use_original=True, synthetic_ratio=0)

        # Use synthetic data exclusively
        UnifiedMixtureStrategy(use_original=False, synthetic_ratio=1.0)

        # Use all original data + 0.5 times the quantity of synthetic data
        UnifiedMixtureStrategy(use_original=True, synthetic_ratio=0.5)

        # Do not use original data; use 2 times the quantity of synthetic data (relative to the original data's quantity)
        UnifiedMixtureStrategy(use_original=False, synthetic_ratio=2.0)

        # Use all original data + 1.5 times the quantity of synthetic data
        UnifiedMixtureStrategy(use_original=True, synthetic_ratio=1.5)
    """

    def __init__(self, use_original: bool = True, synthetic_ratio: float = 0.0, shuffle: bool = True, seed: Optional[int] = None,
                 filter_synthetic: bool = True):
        """
        Args:
            use_original: Whether to use the original data.
                - True: Use all original data.
                - False: Do not use original data.
            synthetic_ratio: The ratio of synthetic data, relative to the quantity of the original data.
                - 0: Do not use synthetic data.
                - 0-1: Use 'quantity of original data * synthetic_ratio' synthetic data points.
            shuffle: Whether to shuffle the data after mixing.
            seed: The random seed, used to control the randomness of sampling and shuffling.
            filter_synthetic: Whether to apply quality filters to synthetic tasks before mixing.
        """
        self._use_original = use_original
        self._synthetic_ratio = synthetic_ratio
        self._shuffle = shuffle
        self._seed = seed
        self._filter_synthetic = filter_synthetic

        if synthetic_ratio < 0:
            raise ValueError("synthetic_ratio must be non-negative")
    
    @property
    def need_synthetic(self) -> bool:
        """Whether the strategy needs synthetic data."""
        return self._synthetic_ratio > 0

    def mix_data(self,
                 synthetic_objectives: List[TaskObjective],
                 original_tasks: Sequence[TaskObjective]) -> List[TaskObjective]:
        """
        Mixes synthetic and original task objectives according to the specified strategy.

        Args:
            synthetic_objectives (List[TaskObjective]): List of synthetic task objectives.
            original_tasks (Sequence[TaskObjective]): Sequence of original task objectives.

        Returns:
            List[TaskObjective]: List of mixed task objectives.
        """
        # if seed is set, create a separate random state
        rng = random.Random(self._seed) if self._seed is not None else random

        # Apply quality filter to synthetic objectives before mixing.
        if self._filter_synthetic and synthetic_objectives:
            synthetic_objectives = filter_synthetic_objectives(synthetic_objectives)

        mixed_objectives = []

        if self._use_original:
            mixed_objectives.extend(copy.deepcopy(original_tasks))
            logger.info(f"added {len(mixed_objectives)} original tasks")
        cnt_original_count = len(mixed_objectives)

        if self._synthetic_ratio > 0:
            if self._synthetic_ratio == 1.0:
                selected_synthetic = synthetic_objectives[:]
                logger.info(f"added {len(selected_synthetic)} synthetic tasks (ratio=1.0, using ALL available synthetic data)")
            else:
                target_synthetic_count = int(len(original_tasks) * self._synthetic_ratio)

                if target_synthetic_count > 0:
                    if target_synthetic_count > len(synthetic_objectives):
                        selected_synthetic = synthetic_objectives[:]
                        logger.warning(f"not enough synthetic data: need {target_synthetic_count}, have {len(synthetic_objectives)}, using all available")
                    else:
                        selected_synthetic = rng.sample(synthetic_objectives, target_synthetic_count)
                    logger.info(f"added {len(selected_synthetic)} synthetic tasks (ratio={self._synthetic_ratio})")
                else:
                    selected_synthetic = []
                    logger.warning(f"target_synthetic_count=0 (original_tasks={len(original_tasks)}, ratio={self._synthetic_ratio}), no synthetic data added")

            mixed_objectives.extend(selected_synthetic)

        if self._shuffle:
            logger.debug("shuffling data")
            rng.shuffle(mixed_objectives)

        synthetic_count = len(mixed_objectives) - cnt_original_count
        logger.info(f"final mixture: {cnt_original_count} original + {synthetic_count} synthetic = {len(mixed_objectives)} total")

        return mixed_objectives

    def __repr__(self):
        """
        Returns a string representation of the UnifiedMixtureStrategy instance.

        Returns:
            str: A string that represents the current state of the instance, including whether it uses original data, the synthetic ratio, shuffling status, and seed.
        """
        return f"UnifiedMixtureStrategy(use_original={self._use_original}, synthetic_ratio={self._synthetic_ratio}, shuffle={self._shuffle}, seed={self._seed})"  #  Generates the string representation

class OriginalOnlyStrategy(UnifiedMixtureStrategy):
    """A mixture strategy that only uses original data."""
    def __init__(self, shuffle: bool = True, seed: Optional[int] = None):
        super().__init__(use_original=True, synthetic_ratio=0.0, shuffle=shuffle, seed=seed)


class CurriculumMixtureStrategy(MixtureStrategy):














    def __init__(
        self,
        base_strategy: UnifiedMixtureStrategy,
        total_steps: int = 100,
        max_cross_ratio: float = 1.0,
        shuffle: bool = True,
    ):







        self._base = base_strategy
        self.total_steps = total_steps
        self.max_cross_ratio = max_cross_ratio
        self._shuffle = shuffle

        self.current_step: int = 0
        self.current_cross_ratio: float = 0.0

    @property
    def need_synthetic(self) -> bool:
        return self._base.need_synthetic

    def set_current_step(self, current_step: int, total_steps: int = None) -> bool:




        self.current_step = current_step
        if total_steps is not None:
            self.total_steps = total_steps

        progress = min(1.0, current_step / max(1, self.total_steps))

        level_count = 11
        level_index = min(level_count - 1, int(progress * level_count))

        new_cross_ratio = min(self.max_cross_ratio, (level_index / (level_count - 1)) * self.max_cross_ratio)

        new_cross_ratio = round(new_cross_ratio, 2)

        ratio_changed = abs(new_cross_ratio - self.current_cross_ratio) > 1e-6
        self.current_cross_ratio = new_cross_ratio

        return ratio_changed

    def mix_data(
        self,
        synthetic_objectives: List[TaskObjective],
        original_tasks,
    ) -> List[TaskObjective]:
        all_mixed = self._base.mix_data(synthetic_objectives, original_tasks)

        intra = [obj for obj in all_mixed if obj.task.metadata and obj.task.metadata.get("domain_type") == "intra"]
        cross = [obj for obj in all_mixed if obj.task.metadata and obj.task.metadata.get("domain_type") == "cross"]
        other = [obj for obj in all_mixed if not obj.task.metadata or obj.task.metadata.get("domain_type") not in ("intra", "cross")]


        total_needed = len(all_mixed)

        if not intra and not cross:
            result = other[:]
        elif not cross:
            result = intra + other
        elif not intra:
            n_cross_needed = int(total_needed * self.current_cross_ratio)
            n_other_needed = len(other)

            selected_cross = random.sample(cross, min(n_cross_needed, len(cross)))
            result = selected_cross + other
        else:

            if self.current_cross_ratio >= 1.0:
                selected_intra = []
                selected_cross = random.sample(cross, min(total_needed - len(other), len(cross)))
                result = selected_cross + other
            elif self.current_cross_ratio <= 0.0:
                selected_intra = intra[:]
                selected_cross = []
                remaining_slots = total_needed - len(selected_intra) - len(other)
                if remaining_slots > 0 and other:
                    selected_other = random.sample(other, min(remaining_slots, len(other)))
                else:
                    selected_other = other[:]
                result = selected_intra + selected_other
            else:


                if cross and intra:
                    intra_cross_budget = total_needed - len(other)

                    n_cross_to_select = int(intra_cross_budget * self.current_cross_ratio)
                    n_intra_to_select = intra_cross_budget - n_cross_to_select

                    n_intra_to_select = min(n_intra_to_select, len(intra))
                    n_cross_to_select = min(n_cross_to_select, len(cross))

                    selected_intra = random.sample(intra, n_intra_to_select) if n_intra_to_select > 0 else []
                    selected_cross = random.sample(cross, n_cross_to_select) if n_cross_to_select > 0 else []

                    result = selected_intra + selected_cross + other

        logger.info(
            f"[Curriculum] step={self.current_step}, cross_ratio={self.current_cross_ratio:.2f} | "
            f"intra_available={len(intra)} | cross_available={len(cross)} | other_available={len(other)} | "
            f"intra_selected={len([x for x in result if x in intra])} | cross_selected={len([x for x in result if x in cross])} | "
            f"other_selected={len([x for x in result if x in other])} | total={len(result)}"
        )

        if self._shuffle:
            random.shuffle(result)
        return result