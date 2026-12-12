# Modified for this distribution: reduced documentation and English text.
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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
import glob
import logging
import os
import shutil
import socket
from contextlib import contextmanager
from typing import Callable, Optional

import nvtx

from verl.plugin.platform import get_platform

from .config import NsightToolConfig
from .profile import DistProfiler, ProfilerConfig

logger = logging.getLogger(__name__)

RAY_NSIGHT_LOG_DIR = "/tmp/ray/session_latest/logs/nsight"

def mark_start_range(
    message: Optional[str] = None,
    color: Optional[str] = None,
    domain: Optional[str] = None,
    category: Optional[str] = None,
) -> None:

    return nvtx.start_range(message=message, color=color, domain=domain, category=category)

def mark_end_range(range_id: str) -> None:

    return nvtx.end_range(range_id)

def mark_annotate(
    message: Optional[str] = None,
    color: Optional[str] = None,
    domain: Optional[str] = None,
    category: Optional[str] = None,
) -> Callable:

    def decorator(func):
        profile_message = message or func.__name__
        return nvtx.annotate(profile_message, color=color, domain=domain, category=category)(func)

    return decorator

@contextmanager
def marked_timer(
    name: str,
    timing_raw: dict[str, float],
    color: str = None,
    domain: Optional[str] = None,
    category: Optional[str] = None,
):

    mark_range = mark_start_range(message=name, color=color, domain=domain, category=category)
    from .performance import _timer

    yield from _timer(name, timing_raw)
    mark_end_range(mark_range)

class NsightSystemsProfiler(DistProfiler):

    def __init__(self, rank: int, config: Optional[ProfilerConfig], tool_config: Optional[NsightToolConfig], **kwargs):

        if not config:
            config = ProfilerConfig(ranks=[])
        if not tool_config:
            assert not config.enable, "tool_config must be provided when profiler is enabled"
        self.discrete: bool = tool_config.discrete

    def start(self, **kwargs):
        if not self.discrete:
            get_platform().profiler_start()

    def stop(self):
        if not self.discrete:
            get_platform().profiler_stop()

    def relocate_results(
        self,
        save_path: Optional[str],
        *,
        rank: Optional[int] = None,
        save_file_prefix: Optional[str] = None,
        source_dir: Optional[str] = None,
    ) -> list[str]:

        if not save_path:
            logger.warning("nsys relocate_results: save_path is not set, skipping relocation (rank=%s)", rank)
            return []

        src_dir = source_dir or RAY_NSIGHT_LOG_DIR
        pid = os.getpid()

        matches = sorted(glob.glob(os.path.join(src_dir, f"worker_process_{pid}.*")))
        if not matches:
            logger.info(
                "nsys relocate_results: no reports for pid=%s under %s yet (rank=%s); "
                "nsys writes the report after the profiling session shuts down.",
                pid,
                src_dir,
                rank,
            )
            return []

        os.makedirs(save_path, exist_ok=True)
        hostname = socket.gethostname()
        prefix = f"{save_file_prefix}_" if save_file_prefix else ""
        moved: list[str] = []
        for src in matches:
            dst = os.path.join(save_path, f"{prefix}{hostname}_{os.path.basename(src)}")
            try:
                shutil.move(src, dst)
                moved.append(dst)
            except FileNotFoundError:

                continue
            except OSError as e:
                logger.warning("nsys relocate_results: failed to move %s -> %s (rank=%s): %s", src, dst, rank, e)
        if moved:
            logger.info("nsys relocate_results: moved %d file(s) to %s (rank=%s)", len(moved), save_path, rank)
        return moved

    def step(self):

        return

    def annotate(
        self,
        message: Optional[str] = None,
        color: Optional[str] = None,
        domain: Optional[str] = None,
        category: Optional[str] = None,
        **kwargs_outer,
    ) -> Callable:

        def decorator(func):
            @functools.wraps(func)
            def wrapper(*args, **kwargs_inner):

                profile_name = message or kwargs_outer.get("role") or func.__name__

                if self.discrete:
                    get_platform().profiler_start()
                mark_range = mark_start_range(message=profile_name, color=color, domain=domain, category=category)

                result = func(*args, **kwargs_inner)

                mark_end_range(mark_range)
                if self.discrete:
                    get_platform().profiler_stop()

                return result

            return wrapper

        return decorator
