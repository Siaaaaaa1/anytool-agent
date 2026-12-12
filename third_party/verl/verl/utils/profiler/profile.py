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

import copy
import dataclasses
import functools
import logging
import os
import subprocess
from typing import Callable, Optional

from ..tracking import RLInsightLogger
from .config import ProfilerConfig

logger = logging.getLogger(__name__)

def _hook_print(msg: str) -> None:

    print(f"[Profiler][finish_hook] {msg}", flush=True)

def mark_start_range(
    message: Optional[str] = None,
    color: Optional[str] = None,
    domain: Optional[str] = None,
    category: Optional[str] = None,
) -> None:

    pass

def mark_end_range(range_id: str) -> None:

    pass

def mark_annotate(
    message: Optional[str] = None,
    color: Optional[str] = None,
    domain: Optional[str] = None,
    category: Optional[str] = None,
) -> Callable:

    def decorator(func):
        return func

    return decorator

class DistProfiler:

    def __init__(
        self,
        rank: int,
        config: Optional[ProfilerConfig] = None,
        tool_config: Optional[object] = None,
        save_file_prefix: Optional[str] = None,
        **kwargs,
    ):

        if config is None:
            config = ProfilerConfig(ranks=[], enable=False, tool_config=None)

        if tool_config is None:
            tool_config = config.tool_config

        self.rank = rank
        self.config = config
        self.tool_config = tool_config

        self.save_file_prefix = save_file_prefix

        self._impl = None
        self._tool = getattr(config, "tool", None)
        self._enable = config.enable
        self._this_step = False

        self._this_rank = False
        if config.all_ranks:
            self._this_rank = True
        elif config.ranks:
            self._this_rank = rank in config.ranks
        else:

            self._this_rank = (rank == 0) if self._enable else False

        if self._tool == "precision_debugger" and self._enable:
            self._this_rank = True

        self._finish_hook_cmd = getattr(config, "finish_hook_cmd", None)
        self._relocate_results = getattr(config, "relocate_results", False)
        if getattr(config, "finish_hook_all_ranks", False):
            self._finish_hook_this_rank = True
        elif getattr(config, "finish_hook_ranks", None):
            self._finish_hook_this_rank = rank in config.finish_hook_ranks
        else:
            self._finish_hook_this_rank = self._this_rank

        self._discrete = getattr(tool_config, "discrete", False) if tool_config else False

        if self._tool == "nsys":
            from .nvtx_profile import NsightSystemsProfiler as _Nsight

            self._impl = _Nsight(rank=rank, config=config, tool_config=tool_config, **kwargs)
        elif self._tool == "npu":
            from .mstx_profile import NPUProfiler as _Npu

            self._impl = _Npu(rank=rank, config=config, tool_config=tool_config, **kwargs)
        elif self._tool == "torch":
            from .torch_profile import Profiler as _Torch

            self._impl = _Torch(rank=rank, config=config, tool_config=tool_config, save_file_prefix=save_file_prefix)
        elif self._tool == "torch_memory":
            from .torch_memory_profile import TorchMemoryProfiler

            self._impl = TorchMemoryProfiler(rank=rank, config=config, tool_config=tool_config)
        elif self._tool == "precision_debugger":
            from .precision_debugger_profile import PrecisionDebuggerProfiler as _Precision

            self._impl = _Precision(precision_cfg=tool_config, rank=rank, save_path=config.save_path)
        else:

            self._impl = _NoOpProfiler()

    def check_enable(self):

        return self._enable

    def check_this_rank(self):

        return self._this_rank

    def check_this_step(self):

        return self._this_step

    def is_discrete_mode(self):

        return self._discrete

    def start(self, **kwargs):

        if self.check_enable() and self.check_this_rank():
            self._this_step = True
            return getattr(self._impl, "start", lambda **_: None)(**kwargs)

    def stop(self, run_command: bool = True):

        result = None
        if self.check_enable() and self.check_this_rank():
            self._this_step = False
            result = getattr(self._impl, "stop", lambda: None)()
        if self.check_enable():
            self._run_finish_hook(run_command=run_command)
        return result

    def run_finish_hook(self, run_command: bool = True) -> None:

        if self.check_enable():
            self._run_finish_hook(run_command=run_command)

    def _run_finish_hook(self, run_command: bool = True) -> None:

        save_path = getattr(self.config, "save_path", None)

        if self._relocate_results and self.check_this_rank():
            relocate = getattr(self._impl, "relocate_results", None)
            if callable(relocate):
                try:
                    relocate(save_path, rank=self.rank, save_file_prefix=self.save_file_prefix)
                except Exception as e:
                    _hook_print(f"rank {self.rank}: relocating results failed: {e}")

        if not run_command:
            return
        _hook_print(
            f"rank {self.rank}: profiling finished; cmd={self._finish_hook_cmd!r}, "
            f"run_on_this_rank={self._finish_hook_this_rank}, save_path={save_path!r}"
        )
        if not self._finish_hook_cmd:
            return
        if not self._finish_hook_this_rank:
            _hook_print(f"rank {self.rank}: command skipped, rank not selected by finish_hook_ranks/all_ranks")
            return
        self._run_finish_command(self._finish_hook_cmd, save_path)

    def _run_finish_command(self, cmd: str, save_path: Optional[str]) -> None:

        env = os.environ.copy()
        env["VERL_PROFILE_SAVE_PATH"] = str(save_path) if save_path else ""
        env["VERL_PROFILE_TOOL"] = str(self._tool) if self._tool else ""
        env["VERL_PROFILE_RANK"] = str(self.rank)
        env["VERL_PROFILE_PID"] = str(os.getpid())
        if self.save_file_prefix:
            env["VERL_PROFILE_ROLE"] = str(self.save_file_prefix)
        if self._tool == "nsys":
            from .nvtx_profile import RAY_NSIGHT_LOG_DIR

            env["VERL_PROFILE_RAY_NSIGHT_DIR"] = RAY_NSIGHT_LOG_DIR

        _hook_print(f"rank {self.rank}: running command: {cmd}")
        _hook_print(f"rank {self.rank}: VERL_PROFILE_SAVE_PATH={env['VERL_PROFILE_SAVE_PATH']}")

        try:
            proc = subprocess.Popen(
                ["/bin/sh", "-c", cmd],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except Exception as e:
            _hook_print(f"rank {self.rank}: command failed to launch: {e}")
            logger.warning("profiler finish hook: command failed to launch on rank %s: %s", self.rank, e)
            return
        with proc:
            for line in proc.stdout:
                _hook_print(f"rank {self.rank}: {line.rstrip()}")
        returncode = proc.returncode
        _hook_print(f"rank {self.rank}: command exited with {returncode}")
        if returncode != 0:
            logger.warning("profiler finish hook: command exited with %s on rank %s: %s", returncode, self.rank, cmd)

    def step(self):

        if self.check_enable() and self.check_this_rank():
            return getattr(self._impl, "step", lambda: None)()

    @classmethod
    def annotate(
        cls,
        message: Optional[str] = None,
        color: Optional[str] = None,
        domain: Optional[str] = None,
        category: Optional[str] = None,
        **kwargs_outer,
    ) -> Callable:

        def decorator(func):
            @functools.wraps(func)
            def wrapper(self_instance, *args, **kwargs_inner):
                profiler = getattr(self_instance, "profiler", None)
                if profiler is None:
                    return func(self_instance, *args, **kwargs_inner)

                with RLInsightLogger.trace_state(
                    kwargs_outer.get("role", func.__qualname__), state_lane_id=f"rank_{profiler.rank}"
                ):
                    if not profiler.check_enable() or not profiler.check_this_step() or not profiler.check_this_rank():
                        return func(self_instance, *args, **kwargs_inner)

                    impl = profiler._impl
                    if hasattr(impl, "annotate"):
                        try:
                            actual_decorator = impl.annotate(
                                message=message, color=color, domain=domain, category=category, **kwargs_outer
                            )
                            wrapped = actual_decorator(func)
                        except Exception:

                            wrapped = func
                        return wrapped(self_instance, *args, **kwargs_inner)
                    return func(self_instance, *args, **kwargs_inner)

            return wrapper

        return decorator

def build_rollout_dist_profiler(
    replica_rank: int,
    replica_world_size: int,
    config: Optional[ProfilerConfig] = None,
    tool_config: Optional[object] = None,
) -> "DistProfiler":

    if config is not None and not getattr(config, "all_ranks", False):
        ranks = list(getattr(config, "ranks", None) or [])
        if ranks and replica_world_size and replica_world_size > 0:
            replica_ranks = sorted({int(rank) // replica_world_size for rank in ranks})
            if dataclasses.is_dataclass(config) and not isinstance(config, type):
                config = dataclasses.replace(config, ranks=replica_ranks)
            else:

                config = copy.deepcopy(config)
                config.ranks = replica_ranks
    return DistProfiler(rank=replica_rank, config=config, tool_config=tool_config)

class _NoOpProfiler:
    def start(self, **kwargs):
        return

    def stop(self):
        return

    def step(self):
        return

class DistProfilerExtension:

    def __init__(self, profiler: DistProfiler):
        self.profiler = profiler

    from verl.single_controller.base.decorator import Dispatch, register

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def start_profile(self, **kwargs) -> None:

        self.profiler.start(**kwargs)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def stop_profile(self, run_command: bool = True) -> None:

        self.profiler.stop(run_command=run_command)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def step_profile(self) -> None:

        self.profiler.step()
