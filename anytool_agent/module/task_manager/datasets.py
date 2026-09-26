"""
anytool_agent/module/task_manager/datasets.py
Module: datasets.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from typing import (
    Iterable,
    Sequence,
)

from loguru import logger
from torch.utils.data import IterableDataset,Dataset
from anytool_agent.module.task_manager.adapter import OnflyRlDataset, to_rl_dataset
from anytool_agent.module.task_manager.data_mixture import MixtureStrategy, OriginalOnlyStrategy

from anytool_agent.module.task_manager.task_manager import RewardProps, TaskManager
from anytool_agent.schema.task import Task, TaskObjective
