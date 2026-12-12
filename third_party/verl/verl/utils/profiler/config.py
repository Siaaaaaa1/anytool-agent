# Modified for this distribution: reduced documentation and English text.
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import json
import os
import re
import shutil
import warnings
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Optional

import torch
from omegaconf import MISSING

from verl.base_config import BaseConfig

DEVICE_ACTIVITIES = {
    name.lower(): member
    for name, member in torch.profiler.ProfilerActivity.__members__.items()
    if name not in ("CPU", "PrivateUse1")
}

DEVICE_CONTENTS = frozenset(DEVICE_ACTIVITIES) | {"cpu"}

@dataclass
class NsightToolConfig(BaseConfig):

    discrete: bool = False
    name: str = "nsight"

    def __post_init__(self) -> None:
        pass

@dataclass
class TorchProfilerScheduleConfig(BaseConfig):

    skip_first: int = 0

    wait: int = 0

    warmup: int = 0

    active: int = 0

    repeat: int = 0
    name: str = "torch_schedule"

    def __post_init__(self) -> None:

        for field_name in ("skip_first", "wait", "warmup", "active", "repeat"):
            value = getattr(self, field_name)
            assert isinstance(value, int), f"{field_name} must be int, got {type(value)}"
            assert value >= 0, f"{field_name} must be >= 0, got {value}"

    @property
    def enabled(self) -> bool:

        return self.active > 0

@dataclass
class TorchProfilerToolConfig(BaseConfig):

    contents: list[str] = field(default_factory=list)
    discrete: bool = False

    profile_token_start: Optional[int] = None

    profile_token_end: Optional[int] = None

    schedule: Optional[TorchProfilerScheduleConfig] = None
    name: str = "torch"

    def __post_init__(self) -> None:

        __support_contents = sorted(DEVICE_CONTENTS | {"memory", "shapes", "stack"})
        for content in self.contents:
            assert content in __support_contents, (
                f"Profiler contents only supports {__support_contents}, but gets {content}"
            )
        assert isinstance(self.contents, list), f"Profiler contents must be of type list, got {type(self.contents)}"
        start = self.profile_token_start
        stop = self.profile_token_end
        for name, value in (("profile_token_start", start), ("profile_token_end", stop)):
            if value is not None:
                assert isinstance(value, int), f"{name} must be int or None, got {type(value)}"
                assert value >= 0, f"{name} must be >= 0, got {value}"
        if start is not None and stop is not None:
            assert stop > start, f"profile_token_end must be > profile_token_start, got start={start}, stop={stop}"

@dataclass
class TorchMemoryToolConfig(BaseConfig):

    trace_alloc_max_entries: int = 100_000
    stack_depth: int = 32
    memory_snapshot_num_steps: int = 1
    name: str = "torch_memory"

    def __post_init__(self) -> None:

        assert isinstance(self.trace_alloc_max_entries, int), (
            f"trace_alloc_max_entries must be int, got {type(self.trace_alloc_max_entries)}"
        )
        assert isinstance(self.stack_depth, int), f"stack_depth must be int, got {type(self.stack_depth)}"
        assert self.trace_alloc_max_entries > 0, (
            f"trace_alloc_max_entries must be positive, got {self.trace_alloc_max_entries}"
        )
        assert self.stack_depth > 0, f"stack_depth must be positive, got {self.stack_depth}"
        assert isinstance(self.memory_snapshot_num_steps, int), (
            f"memory_snapshot_num_steps must be int, got {type(self.memory_snapshot_num_steps)}"
        )
        assert self.memory_snapshot_num_steps > 0, (
            f"memory_snapshot_num_steps must be positive, got {self.memory_snapshot_num_steps}"
        )

@dataclass
class PrecisionDebuggerToolConfig(BaseConfig):

    name: str = "precision_debugger"
    config_path: Optional[str] = None

    steps: Optional[list[int]] = None

    stages: Optional[list[str]] = None
    strict: bool = False

    def __post_init__(self) -> None:
        if self.config_path is not None:
            assert isinstance(self.config_path, str), f"config_path must be str, got {type(self.config_path)}"
        if self.steps is not None:
            assert isinstance(self.steps, list), f"steps must be list[int], got {type(self.steps)}"
        if self.stages is not None:
            assert isinstance(self.stages, list), f"stages must be list[str], got {type(self.stages)}"
        assert isinstance(self.strict, bool), f"strict must be bool, got {type(self.strict)}"

@dataclass
class NPUToolConfig(NsightToolConfig):

    contents: list[str] = field(default_factory=list)

    level: str = "level0"

    analysis: bool = False

    profile_token_start: Optional[int] = None

    profile_token_end: Optional[int] = None

    name: str = "npu"

    def __post_init__(self) -> None:

        assert isinstance(self.contents, list), f"Profiler contents must be of type list, got {type(self.contents)}"
        assert isinstance(self.level, str), f"Profiler level must be of type str, got {type(self.level)}"
        assert isinstance(self.analysis, bool), f"Profiler analysis must be of type bool, got {type(self.analysis)}"
        for content in self.contents:
            assert content in ["npu", "cpu", "memory", "shapes", "module", "stack"], (
                f"Profiler contents only supports npu, cpu, memory, shapes, module, stack, but gets {content}"
            )
        assert self.level in ["level_none", "level0", "level1", "level2"], (
            f"Profiler level only supports level0, 1, 2, and level_none, but gets {self.level}"
        )
        start = self.profile_token_start
        stop = self.profile_token_end
        for name, value in (("profile_token_start", start), ("profile_token_end", stop)):
            if value is not None:
                assert isinstance(value, int), f"{name} must be int or None, got {type(value)}"
                assert value >= 0, f"{name} must be >= 0, got {value}"
        if start is not None and stop is not None:
            assert stop > start, f"profile_token_end must be > profile_token_start, got start={start}, stop={stop}"

@dataclass
class ProfilerConfig(BaseConfig):

    tool: Optional[str] = MISSING
    enable: bool = False
    all_ranks: bool = False
    ranks: list[int] = field(default_factory=list)
    save_path: Optional[str] = MISSING
    tool_config: Any = MISSING
    global_tool_config: Optional[Any] = None

    relocate_results: bool = False
    finish_hook_cmd: Optional[str] = None
    finish_hook_all_ranks: bool = False
    finish_hook_ranks: list[int] = field(default_factory=list)

    def union(self, other: "ProfilerConfig") -> "ProfilerConfig":
        assert self.tool == other.tool, f"Cannot union ProfilerConfig with different tools: {self.tool} vs {other.tool}"
        return ProfilerConfig(
            tool=self.tool,
            enable=self.enable or other.enable,
            all_ranks=self.all_ranks or other.all_ranks,
            ranks=list(set(self.ranks or []) | set(other.ranks or [])),
            save_path=self.save_path,
            tool_config=self.tool_config,
            global_tool_config=self.global_tool_config or other.global_tool_config,
            relocate_results=self.relocate_results or other.relocate_results,
            finish_hook_cmd=self.finish_hook_cmd or other.finish_hook_cmd,
            finish_hook_all_ranks=self.finish_hook_all_ranks or other.finish_hook_all_ranks,
            finish_hook_ranks=list(set(self.finish_hook_ranks or []) | set(other.finish_hook_ranks or [])),
        )

    def intersect(self, other: "ProfilerConfig") -> "ProfilerConfig":
        assert self.tool == other.tool, (
            f"Cannot intersect ProfilerConfig with different tools: {self.tool} vs {other.tool}"
        )
        return ProfilerConfig(
            tool=self.tool,
            enable=self.enable and other.enable,
            all_ranks=self.all_ranks and other.all_ranks,
            ranks=list(set(self.ranks or []) & set(other.ranks or [])),
            save_path=self.save_path,
            tool_config=self.tool_config,
            global_tool_config=self.global_tool_config if self.global_tool_config else other.global_tool_config,
            relocate_results=self.relocate_results and other.relocate_results,
            finish_hook_cmd=self.finish_hook_cmd if self.finish_hook_cmd else other.finish_hook_cmd,
            finish_hook_all_ranks=self.finish_hook_all_ranks and other.finish_hook_all_ranks,
            finish_hook_ranks=list(set(self.finish_hook_ranks or []) & set(other.finish_hook_ranks or [])),
        )

    def __post_init__(self) -> None:

        assert isinstance(self.ranks, set | list | tuple), (
            f"Profiler ranks must be of type list, got {type(self.ranks)}"
        )
        assert isinstance(self.finish_hook_ranks, set | list | tuple), (
            f"Profiler finish_hook_ranks must be of type list, got {type(self.finish_hook_ranks)}"
        )
        assert self.finish_hook_cmd is None or isinstance(self.finish_hook_cmd, str), (
            f"finish_hook_cmd must be str or None, got {type(self.finish_hook_cmd)}"
        )

def rollout_trace_dir(profiler_config: ProfilerConfig, rank: int) -> str:

    return os.path.join(profiler_config.save_path, f"agent_loop_rollout_replica_{rank}")

def rollout_profiler_global_ranks(profiler_config: Optional["ProfilerConfig"]) -> Optional[set[int]]:

    if profiler_config is None or getattr(profiler_config, "all_ranks", False):
        return None
    ranks = {int(r) for r in (getattr(profiler_config, "ranks", None) or [])}
    return ranks or None

_ROLLOUT_TRACE_TP_RANK_RES = (
    re.compile(r"(?:^|[-_.])TP-(\d+)", re.IGNORECASE),
    re.compile(r"(?:^|[-_.])rank[-_]?(\d+)", re.IGNORECASE),
)

_ROLLOUT_TRACE_MULTI_DIM_RE = re.compile(r"(?:^|[-_.])(?:DP|PP|EP)-\d+", re.IGNORECASE)

def rollout_trace_local_rank(name: str, world_size: int) -> Optional[int]:

    if world_size <= 1:
        return None
    if _ROLLOUT_TRACE_MULTI_DIM_RE.search(name):
        return None
    for pattern in _ROLLOUT_TRACE_TP_RANK_RES:
        match = pattern.search(name)
        if match:
            local_rank = int(match.group(1))
            return local_rank if 0 <= local_rank < world_size else None
    return None

def relocate_rollout_traces(
    profiler_config: ProfilerConfig,
    rank: int,
    world_size: int = 1,
    keep_global_ranks: Optional[Iterable[int]] = None,
) -> list[str]:

    if not getattr(profiler_config, "relocate_results", False):
        return []

    src_dir = rollout_trace_dir(profiler_config, rank)
    if not os.path.isdir(src_dir):
        return []

    keep = {int(r) for r in keep_global_ranks} if keep_global_ranks is not None else None
    base_global_rank = rank * world_size if world_size and world_size > 0 else rank

    relocated = []
    for name in sorted(os.listdir(src_dir)):
        prefix = f"rollout-replica{rank}_"
        local_rank = rollout_trace_local_rank(name, world_size) if world_size else None
        global_rank = base_global_rank + local_rank if local_rank is not None else None
        if global_rank is not None:
            prefix = f"rollout-replica{rank}-globalrank{global_rank}_"

        if keep is not None and global_rank is not None and global_rank not in keep:
            continue
        dst = os.path.join(profiler_config.save_path, prefix + name)
        try:
            shutil.move(os.path.join(src_dir, name), dst)
        except Exception as e:
            print(f"[Profiler] rank {rank}: relocating rollout trace {name} failed: {e}", flush=True)
            continue
        relocated.append(dst)
    return relocated

def build_vllm_profiler_args(
    profiler_config: ProfilerConfig, tool_config: BaseConfig, rank: int, legacy_env: bool = True
) -> dict:

    if not profiler_config or not tool_config or not hasattr(tool_config, "contents"):
        return {}

    contents = tool_config.contents
    with_stack = True if "stack" in contents or "module" in contents else False
    record_shapes = True if "shapes" in contents else False
    with_memory = True if "memory" in contents else False
    save_path = rollout_trace_dir(profiler_config, rank)

    if legacy_env:
        os.environ["VLLM_TORCH_PROFILER_DIR"] = save_path
        os.environ["VLLM_TORCH_PROFILER_WITH_STACK"] = "1" if with_stack else "0"
        os.environ["VLLM_TORCH_PROFILER_RECORD_SHAPES"] = "1" if record_shapes else "0"
        os.environ["VLLM_TORCH_PROFILER_WITH_PROFILE_MEMORY"] = "1" if with_memory else "0"

    profile_token_start = getattr(tool_config, "profile_token_start", None)
    profile_token_end = getattr(tool_config, "profile_token_end", None)

    delay_iterations = profile_token_start if profile_token_start is not None else 0
    max_iterations = (profile_token_end - delay_iterations) if profile_token_end is not None else 0

    return {
        "profiler_config": json.dumps(
            {
                "profiler": "torch",
                "torch_profiler_dir": save_path,
                "torch_profiler_with_memory": with_memory,
                "torch_profiler_with_stack": with_stack,
                "torch_profiler_record_shapes": record_shapes,
                "delay_iterations": delay_iterations,
                "max_iterations": max_iterations,
                "ignore_frontend": "true",
            }
        )
    }

def build_sglang_profiler_args(profiler_config: ProfilerConfig, tool_config: BaseConfig, rank: int) -> dict:

    if not profiler_config or not tool_config or not hasattr(tool_config, "contents"):
        return {}

    contents = tool_config.contents
    if "memory" in contents:
        warnings.warn("SGLang profiler does not support memory profiling. Ignoring memory content.", stacklevel=2)

    profile_token_start = getattr(tool_config, "profile_token_start", None)
    profile_token_end = getattr(tool_config, "profile_token_end", None)

    start_step = profile_token_start
    num_steps = (
        profile_token_end - (profile_token_start if profile_token_start is not None else 0)
        if profile_token_end is not None
        else None
    )

    return {
        "output_dir": rollout_trace_dir(profiler_config, rank),
        "with_stack": "stack" in contents or "module" in contents,
        "record_shapes": "shapes" in contents,
        "start_step": start_step,
        "num_steps": num_steps,
    }
