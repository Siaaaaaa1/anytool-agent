"""
anytool_agent/module/agent_flow/reward_calculator.py
Abstract reward calculator interface for trajectory evaluation.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from abc import ABC, abstractmethod
from typing import TypedDict

from anytool_agent.client.env_client import EnvClient
from anytool_agent.schema.task import Task
from anytool_agent.schema.trajectory import Trajectory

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
        """Calculate reward for a trajectory in specific environment.
        
        Args:
            trajectory (Trajectory): trajectory to calculate reward
            env (EnvClient): environment where the trajectory is executed
        """
        pass