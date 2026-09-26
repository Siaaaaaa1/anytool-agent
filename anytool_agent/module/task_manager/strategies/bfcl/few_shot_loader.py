"""
anytool_agent/module/task_manager/strategies/bfcl/few_shot_loader.py
Few-shot example loader for task generation.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
import logging
import os
import random
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class BFCLFewShotLoader:

    def __init__(
        self,
        processed_jsonl_path: str,
        split_ids_path: str,
        possible_answer_dir: str,
    ):
        self._examples: Dict[str, List[Dict]] = {
            "base": [], "miss_func": [], "miss_param": [], "long_context": [],
        }
        self._gt_map: Dict[str, List] = {}
        self._loaded = False
        self._processed_jsonl_path = processed_jsonl_path
        self._split_ids_path = split_ids_path
        self._possible_answer_dir = possible_answer_dir

    def _ensure_loaded(self):
        if self._loaded:
            return
        self._loaded = True
        try:
            self._load()
        except Exception as e:
            logger.warning(f"[FewShotLoader] Failed to load: {e}")

    def _load(self):
        with open(self._split_ids_path, encoding="utf-8") as f:
            splits = json.load(f)
        train_ids = set(splits.get("train", []))
        if not train_ids:
            logger.warning("[FewShotLoader] No train IDs found")
            return

        gt_files = {
            "base": "BFCL_v4_multi_turn_base.json",
            "miss_func": "BFCL_v4_multi_turn_miss_func.json",
            "miss_param": "BFCL_v4_multi_turn_miss_param.json",
            "long_context": "BFCL_v4_multi_turn_long_context.json",
        }
        for variant, fname in gt_files.items():
            fpath = os.path.join(self._possible_answer_dir, fname)
            if not os.path.exists(fpath):
                continue
            with open(fpath, encoding="utf-8") as f:
                for line in f:
                    entry = json.loads(line.strip())
                    self._gt_map[entry["id"]] = entry["ground_truth"]

        with open(self._processed_jsonl_path, encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line.strip())
                tid = entry["id"]
                if tid not in train_ids:
                    continue
                variant = self._id_to_variant(tid)
                if variant:
                    self._examples[variant].append(entry)

        for v, exs in self._examples.items():
            logger.info(f"[FewShotLoader] Loaded {len(exs)} train examples for {v}")

    @staticmethod
    def _id_to_variant(tid: str) -> Optional[str]:
        if "miss_func" in tid:
            return "miss_func"
        if "miss_param" in tid:
            return "miss_param"
        if "long_context" in tid:
            return "long_context"
        if "base" in tid:
            return "base"
        return None

    def get_examples(
        self,
        variant_type: str,
        k: int = 2,
        rng: random.Random = None,
    ) -> List[Dict]:
        self._ensure_loaded()
        pool = self._examples.get(variant_type, [])
        if not pool:
            return []
        _rng = rng or random
        selected = _rng.sample(pool, min(k, len(pool)))
        return selected

    def format_few_shot_block(
        self,
        variant_type: str,
        k: int = 2,
        rng: random.Random = None,
    ) -> str:
        examples = self.get_examples(variant_type, k=k, rng=rng)
        if not examples:
            return ""

        parts = []
        parts.append(
            f"## Official BFCL {variant_type} examples (train split, {len(examples)} samples)\n"
            " These are REFERENCE ONLY — do NOT copy them verbatim. "
            "Generate NEW scenarios with different classes, configs, and questions.\n"
        )

        for i, entry in enumerate(examples):
            gt = self._gt_map.get(entry["id"], [])
            compact = {
                "id": entry["id"],
                "involved_classes": entry.get("involved_classes", []),
                "initial_config": entry.get("initial_config", {}),
                "question": entry.get("question", []),
                "expected_tool_calls": gt,
            }
            if variant_type == "miss_func":
                compact["missed_function"] = entry.get("missed_function", {})
            if variant_type in ("miss_func", "miss_param"):
                compact["excluded_function"] = entry.get("excluded_function", [])
            if variant_type == "long_context":
                compact["long_context"] = True

            parts.append(f"### Example {i+1}: {entry['id']}")
            parts.append("```json")
            parts.append(json.dumps(compact, indent=2, ensure_ascii=False))
            parts.append("```\n")

        return "\n".join(parts)
