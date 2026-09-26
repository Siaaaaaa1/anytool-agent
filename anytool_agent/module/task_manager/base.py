"""
anytool_agent/module/task_manager/base.py
Abstract base environment class.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import abc
from typing import Any, Protocol

from anytool_agent.schema.task import Task, TaskObjective


class LlmClient(Protocol):






    def chat(
        self, messages: list[dict[str, str]], sampling_params: dict[str, Any]
    ) -> str: 










        ...

class LlmRawClient(Protocol):





    def chat(
        self, messages: list[dict[str, str]], sampling_params: dict[str, Any]
    ) -> dict: 






        ...

class TaskObjectiveRetrieval(abc.ABC):










    @abc.abstractmethod
    def retrieve_objectives(self, task: Task) -> list[TaskObjective]: 









        ...

    @abc.abstractmethod
    def add_objective(self, objective: TaskObjective): 






        ...
    
    @abc.abstractmethod
    def reset(self):



        ...



class NaiveTaskObjectiveRetrieval(TaskObjectiveRetrieval):







    def __init__(self):
        self._mp: dict[str, list[TaskObjective]] = {}

    def retrieve_objectives(self, task: Task) -> list[TaskObjective]:



        if task.task_id not in self._mp:
            return []
        return self._mp[task.task_id]

    def add_objective(self, objective: TaskObjective):







        if objective.task.task_id not in self._mp:
            self._mp[objective.task.task_id] = []  #  Initialize an empty list for the task ID if it doesn't exist

        self._mp[objective.task.task_id].append(objective)  #  Add the objective to the list for the task ID

    def reset(self):



        self._mp = {}  #  Clear the internal mapping