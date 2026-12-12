# -*- coding: utf-8 -*-

from typing import Dict, Type
from .base import BaseEnv

class Registry:

    _envs: Dict[str, Type[BaseEnv]] = {}

    @classmethod
    def register(cls, name: str):

        def _register(env_class):
            if not hasattr(env_class, "__bases__") or not any(
                "BaseEnv" in str(base) for base in env_class.__bases__
            ):
                raise TypeError(
                    f"{env_class.__name__} must inherit from BaseEnv",
                )
            cls._envs[name] = env_class
            return env_class

        return _register

    @classmethod
    def get(cls, name: str) -> Type[BaseEnv]:

        if name not in cls._envs:
            raise KeyError(
                f"Environment '{name}' not found. "
                f"Available: {list(cls._envs.keys())}",
            )
        return cls._envs[name]

    @classmethod
    def list(cls) -> list:

        return list(cls._envs.keys())
