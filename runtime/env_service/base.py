# -*- coding: utf-8 -*-

from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseEnv(ABC):

    @abstractmethod
    def __init__(self, task_id: str = None, instance_id: str = None):
        pass

    @abstractmethod
    def get_init_state(self, params: Dict[str, Any] = None) -> Dict[str, Any]:
        pass

    @abstractmethod
    def step(
        self,
        action: Dict[str, Any],
        params: Dict[str, Any] = None,
    ) -> Dict[str, Any]:
        pass

    @abstractmethod
    def evaluate(
        self,
        messages: Dict[str, Any] = None,
        params: Dict[str, Any] = None,
    ) -> float:
        pass

    @abstractmethod
    def close(self):
        pass

    @abstractmethod
    def get_info(
        self,
        messages: Dict[str, Any] = None,
        params: Dict[str, Any] = None,
    ):
        pass

    @staticmethod
    @abstractmethod
    def get_query_list(
        split: str = "train",
        params: Dict[str, Any] = None,
    ):
        pass
