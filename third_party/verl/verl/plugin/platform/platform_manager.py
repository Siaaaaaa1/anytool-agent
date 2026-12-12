# Modified for this distribution: reduced documentation and English text.
# Copyright (c) 2026 BAAI. All rights reserved.

import logging
import os

from .platform_base import PlatformBase

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_current_platform: PlatformBase | None = None

class PlatformRegistry:

    _platforms: dict[str, type[PlatformBase]] = {}

    @classmethod
    def register(cls, platform: str):

        def decorator(platform_cls: type[PlatformBase]) -> type[PlatformBase]:
            assert issubclass(platform_cls, PlatformBase), f"{platform_cls.__name__} must be a subclass of PlatformBase"
            name = platform.strip().lower()
            if name in cls._platforms:
                logger.info(
                    "PlatformRegistry: overriding %s (%s -> %s)",
                    name,
                    cls._platforms[name].__name__,
                    platform_cls.__name__,
                )
            cls._platforms[name] = platform_cls
            return platform_cls

        return decorator

    @classmethod
    def get(cls, name: str) -> type[PlatformBase] | None:

        return cls._platforms.get(name.strip().lower())

    @classmethod
    def registered_names(cls) -> tuple[str, ...]:

        return tuple(cls._platforms.keys())

def _detect_platform_name() -> str:

    env_platform = os.environ.get("VERL_PLATFORM", "").strip().lower()
    if env_platform:
        logger.info("Platform override from VERL_PLATFORM: %s", env_platform)
        return env_platform

    names = PlatformRegistry.registered_names()
    logger.debug("Registered platforms: %s", names)

    for name in names:
        platform_cls = PlatformRegistry.get(name)
        if platform_cls is None:
            continue
        try:
            instance = platform_cls()
            if instance.is_platform_available(use_smi_check=True):
                logger.debug("Auto-detected platform: %s", name)
                return name
        except Exception as e:
            logger.debug("Platform '%s' detection failed: %s", name, e)
            continue

    logger.warning(
        "No supported accelerator detected. Registered: %s. Falling back to 'nvidia'.",
        names,
    )
    return "nvidia"

def _create_platform(name: str) -> PlatformBase:

    platform_cls = PlatformRegistry.get(name)
    if platform_cls is None:
        raise ValueError(
            f"Unknown platform '{name}'. "
            f"Registered: {PlatformRegistry.registered_names()}. "
            "Use @PlatformRegistry.register() to add a new platform."
        )
    platform = platform_cls()
    if not platform.is_available():
        logger.warning(
            "Platform '%s' (%s) is registered but not available. "
            "This may be due to this ray actor being a CPU-only actor.",
            name,
            platform_cls.__name__,
        )
    return platform

def get_platform() -> PlatformBase:

    global _current_platform
    if _current_platform is None:
        name = _detect_platform_name()
        _current_platform = _create_platform(name)
        logger.debug("verl platform initialised: %s", _current_platform.device_name)
    return _current_platform

def set_platform(platform: PlatformBase) -> None:

    global _current_platform
    if _current_platform is not None:
        logger.warning(
            "Replacing already-initialised platform '%s' with '%s'",
            _current_platform.device_name,
            platform.device_name,
        )
    _current_platform = platform

from .platform_cuda import PlatformCUDA  # noqa: E402, F401
from .platform_npu import PlatformNPU  # noqa: E402, F401
from .platform_rocm import PlatformROCm  # noqa: E402, F401
