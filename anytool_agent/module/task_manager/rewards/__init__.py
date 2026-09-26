"""
anytool_agent/module/task_manager/rewards/__init__.py
Package initialization for anytool_agent/module/task_manager/rewards.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import functools
from dataclasses import dataclass
from typing import Type, Dict, Callable, Any, Optional

@dataclass
class _RegEntry:
    cls: Type
    singleton: bool = False
    instance: Optional[Any] = None

class RewardCalculatorManager:
    _instance = None
    _registry: Dict[str, _RegEntry] = {}

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance

    def reg(self, name: str) -> Callable:
        def decorator(calculator_cls: Type) -> Type:
            if name in self._registry:
                print(f"'{name}' has been registered, will be overwritten by '{calculator_cls.__name__}'")
            self._registry[name] = _RegEntry(cls=calculator_cls, singleton=False, instance=None)
            return calculator_cls
        return decorator

    def get_calculator(self, name: str, *args, **kwargs) -> Any:
        entry = self._registry.get(name)
        if not entry:
            raise ValueError(
                f"no reward calculator named '{name}'. available calculators: {list(self._registry.keys())}"
            )
        if entry.singleton:
            if entry.instance is None:
                entry.instance = entry.cls(*args, **kwargs)
            return entry.instance
        return entry.cls(*args, **kwargs)

grader_manager = RewardCalculatorManager()

from .env_grader import EnvGrader  # noqa: E402,F401
from .api_process_reward_calculator import (  # noqa: E402,F401
    APIProcessRewardCalculator,
    APIProcessEnvJudge,
    APIProcessEnvJudgeSynthetic,
)
from .bfcl_reward_calculator import BFCLProcessRewardCalculator  # noqa: E402,F401
from .tau2_process_reward_calculator import Tau2ProcessRewardCalculator  # noqa: E402,F401
import anytool_agent.module.task_manager.rewards.integrated_reward  # noqa: E402,F401
import anytool_agent.module.task_manager.rewards.integrated_reward_gt  # noqa: E402,F401
import anytool_agent.module.task_manager.rewards.bfcl_integrated_reward_gt  # noqa: E402,F401

__all__ = [
    "EnvGrader",
    "APIProcessRewardCalculator",
    "APIProcessEnvJudge",
    "APIProcessEnvJudgeSynthetic",
    "BFCLProcessRewardCalculator",
    "Tau2ProcessRewardCalculator",
    "grader_manager",
]
