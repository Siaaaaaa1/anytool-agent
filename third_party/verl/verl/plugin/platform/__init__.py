# Modified for this distribution: reduced documentation and English text.
# Copyright (c) 2026 BAAI. All rights reserved.

from .platform_base import PlatformBase
from .platform_manager import PlatformRegistry, get_platform, set_platform

__all__ = ["PlatformBase", "PlatformRegistry", "get_platform", "set_platform"]
