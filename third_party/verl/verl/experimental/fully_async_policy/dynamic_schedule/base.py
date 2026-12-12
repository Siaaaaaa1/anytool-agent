# Modified for this distribution: reduced documentation and English text.
# Copyright 2025 Meituan Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

_policy_registry: dict[str, type["DynamicSchedulePolicyBase"]] = {}

def register_policy(name: str):

    def decorator(cls: type["DynamicSchedulePolicyBase"]) -> type["DynamicSchedulePolicyBase"]:
        _policy_registry[name] = cls
        return cls

    return decorator

def build_policy(name: str, **kwargs) -> "DynamicSchedulePolicyBase":

    if name not in _policy_registry:
        raise KeyError(f"Unknown dynamic scheduling policy '{name}'. Registered: {list(_policy_registry.keys())}")
    return _policy_registry[name](**kwargs)

@dataclass
class DynamicScheduleContext:

    required_samples: int
    trigger_parameter_sync_step: int

    total_generated_samples: int
    expected_samples: int
    buffer_samples: int
    step_wait_times: list[float] = field(default_factory=list)
    step_wait_samples: list[int] = field(default_factory=list)
    only_hybrid: bool = False

    last_activate_duration_s: float = 0.0
    last_deactivate_duration_s: float = 0.0

    step_required_samples: int = field(init=False)

    def __post_init__(self) -> None:
        self.step_required_samples = self.required_samples * self.trigger_parameter_sync_step

class DynamicSchedulePolicyBase(ABC):

    @abstractmethod
    def should_deactivate(self, global_steps: int, is_hybrid_active: bool, ctx: DynamicScheduleContext) -> bool:
        pass

    @abstractmethod
    def deactivate_wait_samples(self, ctx: DynamicScheduleContext) -> int:
        pass

    def update_after_step(self, global_steps: int, ctx: DynamicScheduleContext) -> None:  # noqa: B027
        pass

    @abstractmethod
    def should_activate_after_step(
        self, global_steps: int, is_hybrid_active: bool, ctx: DynamicScheduleContext
    ) -> bool:
        pass

    def request_rebalance(self, global_steps: int, ctx: DynamicScheduleContext) -> None:  # noqa: B027
        pass
