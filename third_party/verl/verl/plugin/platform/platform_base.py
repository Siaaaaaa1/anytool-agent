# Modified for this distribution: reduced documentation and English text.
# Copyright (c) 2026 BAAI. All rights reserved.
# Adopted from https://github.com/microsoft/DeepSpeed/blob/master/accelerator/abstract_accelerator.py

import abc
import os
import shutil
import subprocess
from contextlib import contextmanager
from types import ModuleType
from typing import Any, Callable, Optional

class PlatformBase(abc.ABC):

    @staticmethod
    def check_smi_command(cmd: str) -> bool:

        cmd_path = shutil.which(cmd)
        if cmd_path is None:

            common_paths = [
                f"/usr/bin/{cmd}",
                f"/usr/local/bin/{cmd}",
                f"/usr/local/cuda/bin/{cmd}",
            ]
            for path in common_paths:
                if os.path.isfile(path) and os.access(path, os.X_OK):
                    cmd_path = path
                    break
            if cmd_path is None:
                return False
        try:
            result = subprocess.run([cmd_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            return result.returncode == 0
        except (subprocess.TimeoutExpired, OSError):
            return False

    @property
    @abc.abstractmethod
    def device_name(self) -> str:

        ...

    @property
    @abc.abstractmethod
    def vendor_name(self) -> str:

        ...

    @property
    @abc.abstractmethod
    def device_module(self) -> ModuleType:

        ...

    @abc.abstractmethod
    def is_available(self) -> bool:

        ...

    def is_platform_available(self, use_smi_check=False) -> bool:

        return self.is_available()

    @abc.abstractmethod
    def current_device(self) -> int:

        ...

    @abc.abstractmethod
    def device_count(self) -> int:

        ...

    @abc.abstractmethod
    def set_device(self, device_index: int) -> None:

        ...

    @abc.abstractmethod
    def synchronize(self, device_index: Optional[int] = None) -> None:

        ...

    @abc.abstractmethod
    def manual_seed(self, seed: int) -> None:

        ...

    @abc.abstractmethod
    def manual_seed_all(self, seed: int) -> None:

        ...

    @abc.abstractmethod
    def set_allocator_settings(self, settings: str) -> None:

        ...

    @abc.abstractmethod
    def empty_cache(self) -> None:

        ...

    @abc.abstractmethod
    def get_device_capability(self, device_index: int = 0) -> tuple[Optional[int], Optional[int]]:

        ...

    @abc.abstractmethod
    def communication_backend_name(self) -> str:

        ...

    @abc.abstractmethod
    def visible_devices_envvar(self) -> str:

        ...

    @abc.abstractmethod
    @contextmanager
    def nvtx_range(self, msg: str):

        ...

    @abc.abstractmethod
    def profiler_start(self) -> None:

        ...

    @abc.abstractmethod
    def profiler_stop(self) -> None:

        ...

    def profiler_markers(self) -> Optional[tuple[Callable, Callable, Callable, Callable]]:

        return None

    def get_device_uuid(self, device_id):
        if os.getenv(self.visible_devices_envvar()) is not None:
            visible_devices = os.environ[self.visible_devices_envvar()].split(",")
            assert device_id < len(visible_devices), f"device_id {device_id} must less than {visible_devices}"
            return self.ray_resource_name() + visible_devices[device_id]
        else:
            return f"{self.ray_resource_name()}-{device_id}"

    def apply_model_patches(self, model_type: str) -> None:

        return

    @abc.abstractmethod
    def ray_resource_name(self) -> str:

        ...

    @abc.abstractmethod
    def ray_noset_envvars(self) -> list[str]:

        ...

    def ray_resource_options(self, num_gpus: float) -> dict[str, Any]:

        resource_name = self.ray_resource_name()
        if resource_name == "GPU":
            return {"num_gpus": num_gpus}
        return {"resources": {resource_name: num_gpus}}

    def supports_colocated_worker_groups(self) -> bool:

        return True

    def get_ray_init_kwargs(self) -> dict[str, Any]:

        return {}

    @abc.abstractmethod
    def is_ipc_supported(self) -> bool:

        ...

    def rollout_env_vars(self) -> dict[str, str]:

        return {}

    def get_collective_module(self) -> Any:

        return None

    @abc.abstractmethod
    def cudart(self) -> Any:

        ...
