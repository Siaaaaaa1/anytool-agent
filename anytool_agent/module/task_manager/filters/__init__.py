"""
anytool_agent/module/task_manager/filters/__init__.py
Package initialization for anytool_agent/module/task_manager/filters.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import abc
from typing import Sequence

from anytool_agent.schema.task import TaskObjective


class TaskPostFilter(abc.ABC):
    @abc.abstractmethod
    def filter(self, tasks: Sequence[TaskObjective]) -> list[TaskObjective]:
        """
        Abstract method to filter a sequence of TaskObjective objects.

        Args:
            tasks (Sequence[TaskObjective]): A sequence of TaskObjective objects to be filtered.

        Returns:
            list[TaskObjective]: A list of filtered TaskObjective objects.
        """
        pass


from .filters import NaiveTaskPostFilter

__all__ = [
    "NaiveTaskPostFilter"
]