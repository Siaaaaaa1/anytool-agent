"""
anytool_agent/module/task_manager/filters/filters.py
Module: filters.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import abc
from typing import Sequence

from anytool_agent.module.task_manager.filters import TaskPostFilter
from anytool_agent.schema.task import TaskObjective


class NaiveTaskPostFilter(TaskPostFilter):



    def filter(self, tasks: Sequence[TaskObjective]) -> list[TaskObjective]:



        tasks = list(tasks)
        tasks.sort(key=lambda x: x.confidence or 0, reverse=True)

        unique_tasks = []
        seen_queries = set()

        for i, task in enumerate(tasks):
            query = task.objective
            assert query is not None
            normalized_query = (
                query.lower().strip()
            )  # FIXME: this only supports English

            is_duplicate = False
            for seen_query in seen_queries:
                if self._check_similarity(normalized_query, seen_query):
                    is_duplicate = True
                    break

            if task.ground_truth != "" and not is_duplicate:
                unique_tasks.append(task)  
                seen_queries.add(normalized_query)

        return unique_tasks

    def _check_similarity(
        self, query1: str, query2: str, threshold: float = 0.8
    ) -> bool:



        words1 = set(query1.split())
        words2 = set(query2.split())

        if not words1 or not words2:
            return False

        intersection = words1.intersection(words2)
        union = words1.union(words2)

        similarity = len(intersection) / len(union) if union else 0  
        return similarity >= threshold