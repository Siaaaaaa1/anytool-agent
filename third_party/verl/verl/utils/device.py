# Modified for this distribution: reduced documentation and English text.
# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# This code is inspired by the torchtune.
# https://github.com/pytorch/torchtune/blob/main/torchtune/utils/_device.py
#
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license in https://github.com/pytorch/torchtune/blob/main/LICENSE

import logging
import os
import platform
import subprocess
from enum import IntEnum, unique

import torch
from packaging import version

from verl.plugin.platform import get_platform

logger = logging.getLogger(__name__)

def is_torch_npu_available(check_device=True) -> bool:

    try:
        if not hasattr(torch, "npu"):
            return False

        if check_device:
            return torch.npu.is_available()
        else:
            return True
    except ImportError:
        return False

is_cuda_available = torch.cuda.is_available()
is_npu_available = is_torch_npu_available()

def get_resource_name() -> str:

    return get_platform().ray_resource_name()

def get_vendor() -> str:

    return get_platform().vendor_name

def get_visible_devices_keyword() -> str:

    return get_platform().visible_devices_envvar()

def get_device_name() -> str:

    return get_platform().device_name

def get_torch_device():

    return get_platform().device_module

def get_device_id() -> int:

    return get_platform().current_device()

def get_nccl_backend() -> str:

    return get_platform().communication_backend_name()

def set_expandable_segments(enable: bool) -> None:

    get_platform().set_allocator_settings(f"expandable_segments:{enable}")

def auto_set_device(config) -> None:

    if config and hasattr(config, "trainer") and hasattr(config.trainer, "device"):
        detected = get_platform().device_name

        if detected != "cpu" and config.trainer.device != detected:
            if config.trainer.device != "cpu":
                logger.warning(
                    f"Detect setting config.trainer.device to {config.trainer.device} for "
                    f"{detected}, automatically set to `{detected}` instead."
                )
            config.trainer.device = detected

def get_device_capability(device_id: int = 0) -> tuple[int | None, int | None]:

    return get_platform().get_device_capability(device_id)

@unique
class AscendHardwareVersion(IntEnum):
    NONE = 0
    A2 = 2
    A3 = 3
    A5 = 5
    MAX_VERSION = 999

def get_npu_versions() -> tuple[AscendHardwareVersion, str, str]:

    try:
        import torch_npu

        device_name = torch_npu.npu.get_device_name()
    except Exception:
        hardware_version = AscendHardwareVersion.NONE
    else:
        if "Ascend910_95" in device_name or "Ascend950" in device_name:
            hardware_version = AscendHardwareVersion.A5
        elif "Ascend910_93" in device_name:
            hardware_version = AscendHardwareVersion.A3
        elif "Ascend910B" in device_name or "A2G" in device_name:
            hardware_version = AscendHardwareVersion.A2
        else:
            hardware_version = AscendHardwareVersion.MAX_VERSION

    try:
        result = subprocess.run(
            ["npu-smi", "info", "-t", "board", "-i", "1"], capture_output=True, text=True, check=True
        )
    except subprocess.CalledProcessError:

        visible_devices = os.environ.get("ASCEND_VISIBLE_DEVICES")
        if not visible_devices:
            raise

        try:
            npu_id = int(visible_devices.split(",")[0])
        except (ValueError, IndexError):
            raise

        try:
            result = subprocess.run(
                ["npu-smi", "info", "-t", "board", "-i", str(npu_id)], capture_output=True, text=True, check=True
            )
        except subprocess.CalledProcessError:

            physical_card_id = npu_id // 2
            result = subprocess.run(
                ["npu-smi", "info", "-t", "board", "-i", str(physical_card_id)],
                capture_output=True,
                text=True,
                check=True,
            )

    software_version = None
    for line in result.stdout.split("\n"):
        if "Software Version" in line:

            parts = line.split(":")
            if len(parts) > 1:
                software_version = parts[1].strip().lower()
            break

    if not software_version:
        raise RuntimeError("Could not find Software Version in npu-smi output")

    arch = platform.machine()
    if arch not in ["arm64", "aarch64", "x86_64"]:
        raise RuntimeError(f"Unsupported architecture: {arch}")

    ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    cann_path = os.path.join(ascend_home, f"{arch}-linux")

    if not os.path.exists(cann_path):
        raise RuntimeError(f"CANN toolkit path does not exist: {cann_path}")

    info_file = os.path.join(cann_path, "ascend_toolkit_install.info")
    if not os.path.exists(info_file):
        raise RuntimeError(f"CANN toolkit info file does not exist: {info_file}")

    cann_version = None
    with open(info_file) as f:
        for line in f:
            if line.startswith("version="):
                cann_version = line.split("=", 1)[1].strip().lower()
                break

    if not cann_version:
        raise RuntimeError("Could not find version in CANN toolkit info file")

    return hardware_version, software_version, cann_version

def check_ipc_version_support(software_version: str, cann_version: str) -> bool:

    import re

    ascend_version_pattern = r"(\d+\.\d+(?=\.t))|(\d+\.\d+(?:\.(?:rc\d+|\d+))?)"
    software_match = re.match(ascend_version_pattern, software_version)
    if not software_match:
        raise RuntimeError(f"Invalid software version format: {software_version}")

    software_base = software_match.group(1) if software_match.group(1) else software_match.group(2)

    cann_match = re.match(ascend_version_pattern, cann_version)
    if not cann_match:
        raise RuntimeError(f"Invalid CANN version format: {cann_version}")
    else:

        cann_base = cann_match.group(1) if cann_match.group(1) else cann_match.group(2)

    if version.parse(software_base) >= version.parse("25.3.rc1"):
        if version.parse(cann_base) >= version.parse("8.3.rc1"):
            return True
        else:
            logger.info(f"CANN version {cann_version} is below 8.3.RC1")
    else:
        logger.info(f"Software version {software_version} is below 25.3.rc1")

    return False

def is_support_ipc() -> bool:

    return get_platform().is_ipc_supported()

def is_device_available() -> bool:

    return get_platform().is_available()

def manual_seed(seed: int) -> None:

    get_platform().manual_seed(seed)

def manual_seed_all(seed: int) -> None:

    get_platform().manual_seed_all(seed)
