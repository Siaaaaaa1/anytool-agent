from typing import cast
from agentevolver.client.env_client import EnvClient
from agentevolver.client.llm_client import DashScopeClient
from agentevolver.module.agent_flow.reward_calculator import GraderResult, RewardCalculator
from agentevolver.schema.task import Task
from agentevolver.schema.trajectory import Trajectory

from . import grader_manager

@grader_manager.reg("env")
class EnvGrader(RewardCalculator):
    def __init__(self, task:Task):
        super().__init__(task)
        pass

    def calculate_reward(self, trajectory: Trajectory, env: EnvClient, instance_id: str) -> GraderResult:

        score = env.evaluate(instance_id, params={"sparse": True})
        return {
            "score": score,
            "reason": "Env grader gives no reason."
        }
