import json
import time
from typing import Optional, cast

from loguru import logger

from agentevolver.module.agent_flow.agent_flow import AgentFlow
from agentevolver.module.agent_flow.reward_calculator import RewardCalculator

class ModifiedAgentFlow(AgentFlow):

    def __init__(
        self,
        reward_calculator: Optional[RewardCalculator] = None,
        enable_context_generator: Optional[bool] = None,
        explore_max_seq_length: Optional[int] = None,
        **kwargs
    ):

        super().__init__(reward_calculator, **kwargs)
        self._enable_context_generator = enable_context_generator
        self._explore_max_seq_length = explore_max_seq_length

    def execute(self, context_manager, **kwargs):

        if self._explore_max_seq_length is not None:
            context_manager.max_seq_length = self._explore_max_seq_length
        return super().execute(context_manager, **kwargs)
