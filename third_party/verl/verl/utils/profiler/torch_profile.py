# Modified for this distribution: reduced documentation and English text.
# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

import functools
import logging
import os
import re
from datetime import datetime, timezone
from typing import Callable, Optional

import torch

from verl.plugin.platform import get_platform

from .config import DEVICE_ACTIVITIES, DEVICE_CONTENTS, ProfilerConfig, TorchProfilerToolConfig
from .profile import DistProfiler

logger = logging.getLogger(__name__)

def get_dist_topology() -> dict:

    info: dict = {}
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            info["rank"] = dist.get_rank()
            info["world_size"] = dist.get_world_size()
    except Exception:
        pass

    try:
        from megatron.core import parallel_state as mpu

        if mpu.model_parallel_is_initialized():
            info["tp"] = mpu.get_tensor_model_parallel_rank()
            info["pp"] = mpu.get_pipeline_model_parallel_rank()
            info["dp"] = mpu.get_data_parallel_rank()
            try:
                info["cp"] = mpu.get_context_parallel_rank()
            except Exception:
                pass
    except Exception:
        pass

    return info

def _sanitize_name_part(text: str) -> str:

    return re.sub(r"[^0-9A-Za-z.=+-]+", "-", str(text)).strip("-")

def build_trace_basename(
    rank: int,
    role: Optional[str] = None,
    save_file_prefix: Optional[str] = None,
    topology: Optional[dict] = None,
    profile_step: Optional[int] = None,
) -> str:

    topology = get_dist_topology() if topology is None else topology
    current_time = datetime.now(tz=timezone.utc).astimezone()
    timestamp = current_time.strftime("%Y%m%d%H%M%S%f")[:-3]
    pid = os.getpid()

    parts: list[str] = []
    if save_file_prefix:
        parts.append(_sanitize_name_part(save_file_prefix))
    if role:
        parts.append(_sanitize_name_part(role))
    if profile_step is not None:
        parts.append(f"step{_sanitize_name_part(profile_step)}")

    global_rank = topology.get("rank", rank)
    world_size = topology.get("world_size")
    rank_part = f"rank{global_rank}"
    if world_size:
        rank_part += f"-of-{world_size}"
    parts.append(rank_part)

    parallel_part = "-".join(f"{dim}{topology[dim]}" for dim in ("tp", "pp", "dp", "cp") if dim in topology)
    if parallel_part:
        parts.append(parallel_part)

    parts.append(f"pid{pid}")
    parts.append(timestamp)
    return "_".join(parts)

def get_torch_profiler(
    contents: list[str],
    save_path: str,
    role: Optional[str] = None,
    save_file_prefix: Optional[str] = None,
    rank: int = 0,
    profile_step: Optional[int] = None,
    schedule: Optional[dict] = None,
    name_mini_batch_window: bool = False,
):

    os.makedirs(save_path, exist_ok=True)

    base_file_name = build_trace_basename(
        rank=rank, role=role, save_file_prefix=save_file_prefix, profile_step=profile_step
    )

    handler_state = {"count": 0}

    def _scheduled_mini_batch_range(step_num: int) -> tuple[int, int]:

        skip_first = int(schedule.get("skip_first", 0) or 0)
        wait = int(schedule.get("wait", 0) or 0)
        warmup = int(schedule.get("warmup", 0) or 0)
        active = max(int(schedule.get("active", 1) or 1), 1)

        last_mb = max(step_num - 1, 0)
        cycle_len = wait + warmup + active
        cycle = max(last_mb - skip_first, 0) // cycle_len if cycle_len else 0

        first_mb = skip_first + cycle * cycle_len + wait + warmup
        return min(first_mb, last_mb), last_mb

    def _trace_handler(prof):
        idx = handler_state["count"]
        handler_state["count"] += 1
        suffix = ""
        if schedule and name_mini_batch_window:
            step_num = getattr(prof, "step_num", None)
            if isinstance(step_num, int):
                first_mb, last_mb = _scheduled_mini_batch_range(step_num)
                suffix = f"_mb{first_mb}" if first_mb == last_mb else f"_mb{first_mb}-{last_mb}"
            else:
                suffix = f"_part{idx}"
        elif idx:
            suffix = f"_part{idx}"
        out_path = os.path.join(save_path, f"{base_file_name}{suffix}.json.gz")
        print(f"[Profiler] Saving trace to {out_path}")
        prof.export_chrome_trace(out_path)

    contents = set(contents) if contents else set()

    activities = [torch.profiler.ProfilerActivity.CPU]

    device = get_platform().device_name
    device_activity = DEVICE_ACTIVITIES.get(device)
    device_requested = not contents or device in contents
    if device_requested and device_activity is not None:
        activities.append(device_activity)
    elif device_requested and device != "cpu":
        logger.warning(
            "torch.profiler has no activity for device '%s', so the trace holds CPU events only. "
            "If this platform has its own profiler, select it with global_profiler.tool instead.",
            device,
        )
    elif ignored := sorted((contents & DEVICE_CONTENTS) - {device, "cpu"}):

        logger.warning(
            "profiler contents selects device activity %s, but this platform's device is '%s': "
            "no device activity is recorded. Use '%s', or leave contents empty.",
            ignored,
            device,
            device,
        )

    profile_kwargs = dict(
        activities=activities,
        with_stack="stack" in contents,
        record_shapes="shapes" in contents,
        profile_memory="memory" in contents,
        on_trace_ready=_trace_handler,
    )

    if schedule:
        profile_kwargs["schedule"] = torch.profiler.schedule(**schedule)

    prof = torch.profiler.profile(**profile_kwargs)

    if schedule:

        prof.record_steps = False

    return prof

class Profiler(DistProfiler):

    _define_count = 0

    _active_prof = None

    def __init__(
        self,
        rank,
        config: ProfilerConfig,
        tool_config: Optional[TorchProfilerToolConfig] = None,
        save_file_prefix=None,
    ):

        config = config or ProfilerConfig(ranks=[], enable=False)
        self.save_file_prefix = save_file_prefix

        if not tool_config:
            assert not config.enable, "tool_config must be provided when profiler is enabled"

        self.prof = None
        self.rank = rank
        self.config = config
        self.tool_config = tool_config
        self.contents = self.tool_config.contents
        self.save_path = self.config.save_path

        self.discrete = getattr(self.tool_config, "discrete", False)

        self._schedule_kwargs = None

        self._profile_step = None

    def check(self):
        return self.prof is not None

    def _resolve_schedule_kwargs(self) -> Optional[dict]:

        sched = getattr(self.tool_config, "schedule", None) if self.tool_config else None
        if sched is None:
            return None
        active = int(getattr(sched, "active", 0) or 0)
        if active <= 0:
            return None
        return {
            "skip_first": int(getattr(sched, "skip_first", 0) or 0),
            "wait": int(getattr(sched, "wait", 0) or 0),
            "warmup": int(getattr(sched, "warmup", 0) or 0),
            "active": active,
            "repeat": int(getattr(sched, "repeat", 0) or 0),
        }

    def _resolve_continuous_schedule_kwargs(self) -> Optional[dict]:

        full = self._resolve_schedule_kwargs()
        if full is None:
            return None
        return {
            "skip_first": full["skip_first"],
            "wait": full["wait"],
            "warmup": full["warmup"],
            "active": full["active"],
            "repeat": full["repeat"] or 1,
        }

    def start(self, **kwargs):
        role = kwargs.get("role", None)

        profile_step = kwargs.get("profile_step", kwargs.get("global_step"))
        self._profile_step = profile_step
        if not self.discrete and Profiler._define_count == 0:
            self._schedule_kwargs = self._resolve_continuous_schedule_kwargs()
            self.prof = get_torch_profiler(
                contents=self.contents,
                save_path=self.save_path,
                role=role,
                save_file_prefix=self.save_file_prefix,
                rank=self.rank,
                profile_step=self._profile_step,
                schedule=self._schedule_kwargs,
            )
            if self._schedule_kwargs:
                sk = self._schedule_kwargs
                skipped = sk["skip_first"] + sk["wait"] + sk["warmup"]
                if skipped:
                    scope = (
                        f"capturing {sk['active']} update mini-batch(es) after the first {skipped} "
                        f"(earlier stages before that window are not kept)"
                    )
                else:
                    scope = f"keeping every stage in full plus the first {sk['active']} update mini-batch(es)"
                print(f"[Profiler] started for rank {self.rank}: {scope}")
            else:
                print(f"[Profiler] started for rank {self.rank}")
            self.prof.start()
            Profiler._active_prof = self.prof
            Profiler._define_count += 1

    def step(self):

        if Profiler._active_prof is not None:
            Profiler._active_prof.step()

    @staticmethod
    def _flush_partial_window(prof) -> None:

        record = getattr(torch.profiler.ProfilerAction, "RECORD", None)
        record_and_save = getattr(torch.profiler.ProfilerAction, "RECORD_AND_SAVE", None)
        if record is None or record_and_save is None:
            return
        if getattr(prof, "current_action", None) is record:
            prof.current_action = record_and_save

    def stop(self):
        if not self.discrete and Profiler._define_count == 1:
            if self._schedule_kwargs:

                self._flush_partial_window(self.prof)
            else:

                self.step()
            print(f"[Profiler] stopped for rank {self.rank}")
            self.prof.stop()
            Profiler._active_prof = None
            self._schedule_kwargs = None
            Profiler._define_count -= 1

    def annotate(self, message: Optional[str] = None, role: Optional[str] = None, **kwargs_outer) -> Callable:

        scheduled = bool(kwargs_outer.get("scheduled", False))

        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs_inner):

                profile_name = message or role or func.__name__

                if not self.discrete:

                    with torch.profiler.record_function(profile_name):
                        return func(*args, **kwargs_inner)

                schedule_kwargs = self._resolve_schedule_kwargs() if scheduled else None

                prof = get_torch_profiler(
                    contents=self.contents,
                    save_path=self.save_path,

                    role=role or profile_name,
                    save_file_prefix=self.save_file_prefix,
                    rank=self.rank,
                    profile_step=self._profile_step,
                    schedule=schedule_kwargs,
                    name_mini_batch_window=schedule_kwargs is not None,
                )
                prof.start()

                if schedule_kwargs is not None:
                    Profiler._active_prof = prof
                try:
                    with torch.profiler.record_function(profile_name):
                        return func(*args, **kwargs_inner)
                finally:
                    if schedule_kwargs is not None:
                        self._flush_partial_window(prof)
                        Profiler._active_prof = None
                    prof.stop()

            return wrapper

        return decorator
