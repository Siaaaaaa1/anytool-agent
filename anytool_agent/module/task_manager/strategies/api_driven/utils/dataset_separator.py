"""
anytool_agent/module/task_manager/strategies/api_driven/utils/dataset_separator.py
Module: dataset_separator.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import os
import json
from typing import List
from loguru import logger

from anytool_agent.schema.task import TaskObjective


def save_separated_datasets(pipeline, output_dir: str = None):



    if output_dir is None:
        output_dir = os.environ.get("GEN_OUTPUT_DIR", "./tmp")

    os.makedirs(output_dir, exist_ok=True)

    high_quality_objs = pipeline._load_task_objectives(pipeline.explored_high_quality_tasks_path)
    low_quality_objs = pipeline._load_task_objectives(pipeline.explored_low_quality_tasks_path)
    legacy_objs = pipeline._load_task_objectives(pipeline.explored_tasks_path)

    high_quality_file = os.path.join(output_dir, "high_quality_tasks.train.json")
    low_quality_file = os.path.join(output_dir, "low_quality_tasks.train.json")
    legacy_file = os.path.join(output_dir, "legacy_tasks.train.json")

    try:
        with open(high_quality_file, 'w', encoding='utf-8') as f:
            json.dump([obj.dict() if hasattr(obj, 'dict') else obj for obj in high_quality_objs], f, ensure_ascii=False, indent=2)
        logger.info(f" High-quality dataset (>=0.85) saved to: {high_quality_file} (Total: {len(high_quality_objs)} entries)")
    except Exception as e:
        logger.error(f" Failed to save high-quality dataset: {e}")

    try:
        with open(low_quality_file, 'w', encoding='utf-8') as f:
            json.dump([obj.dict() if hasattr(obj, 'dict') else obj for obj in low_quality_objs], f, ensure_ascii=False, indent=2)
        logger.info(f" Low-quality dataset (<0.85, LLM-refined) saved to: {low_quality_file} (Total: {len(low_quality_objs)} entries)")
    except Exception as e:
        logger.error(f" Failed to save low-quality dataset: {e}")

    try:
        with open(legacy_file, 'w', encoding='utf-8') as f:
            json.dump([obj.dict() if hasattr(obj, 'dict') else obj for obj in legacy_objs], f, ensure_ascii=False, indent=2)
        logger.info(f" Legacy dataset (backward-compatible) saved to: {legacy_file} (Total: {len(legacy_objs)} entries)")
    except Exception as e:
        logger.error(f" Failed to save legacy dataset: {e}")

    logger.info(f" Dataset statistics:")
    logger.info(f"   High-quality data (>=0.85): {len(high_quality_objs)} entries")
    logger.info(f"   Low-quality data (<0.85, LLM-refined): {len(low_quality_objs)} entries")
    logger.info(f"   Legacy data (backward-compatible): {len(legacy_objs)} entries")
    logger.info(f"   Total: {len(high_quality_objs) + len(low_quality_objs) + len(legacy_objs)} entries")