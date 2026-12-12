from abc import ABC, abstractmethod
from typing import TypedDict

from agentevolver.client.env_client import EnvClient
from agentevolver.schema.task import Task
from agentevolver.schema.trajectory import Trajectory

class GraderResult(TypedDict):
    score: float
    reason: str | None

class RewardCalculator(ABC):
    def __init__(self,task: Task):
        self._task=task

    @property
    def task(self):
        return self._task

    @abstractmethod
    def calculate_reward(self, trajectory: Trajectory, env:EnvClient, instance_id:str) -> GraderResult:

        pass
