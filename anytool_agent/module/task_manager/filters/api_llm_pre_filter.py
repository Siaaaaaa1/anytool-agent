"""
anytool_agent/module/task_manager/filters/api_llm_pre_filter.py
Module: api_llm_pre_filter.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import re
import time
import logging
from typing import Sequence, Optional, Callable, List
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import os
import json

from loguru import logger

from anytool_agent.module.task_manager.base import LlmClient
from anytool_agent.schema.task import Task

class LlmQualityPreFilter:




    def __init__(self, llm_client: LlmClient, num_threads: int = 20, **kwargs):







        self._llm_client = llm_client
        self._num_threads = num_threads
        
        self._max_retries = 5
        
        self._file_lock = threading.Lock()

    def filter(self, tasks: Sequence[Task]) -> List[Task]:



        if not tasks:
            return []
        
        logger.info(f"[PreFilter] Starting quality check for {len(tasks)} tasks...")
        
        valid_tasks = []
        
        with ThreadPoolExecutor(max_workers=self._num_threads) as executor:
            future_to_task = {
                executor.submit(self._check_single_task, task): task 
                for task in tasks
            }
            
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                try:
                    result_task = future.result()
                    if result_task:
                        valid_tasks.append(result_task)
                except Exception as e:
                    logger.exception(f"[PreFilter] Error processing task {task.task_id}: {e}")
                    continue
        
        logger.info(f"[PreFilter] Finished. Kept {len(valid_tasks)}/{len(tasks)} tasks.")
        return valid_tasks

    def _check_single_task(self, task: Task) -> Optional[Task]:




        query = task.query
        
        prompt = self._construct_prompt(query)
        
        response_content = self._chat_with_retry(prompt)
        
        if not response_content:
            logger.warning(f"[PreFilter] ️ LLM No Response | Task ID: {task.task_id}")
            return None

        is_good = self._parse_response(response_content)
        
        detailed_task_info = {
            "query": task.query,
            "data_id": task.metadata.get('data_id', 'unknown') if task.metadata else 'unknown',
            "response_content": response_content  
        }

        try:
            base_dir = "./tmp"
            os.makedirs(base_dir, exist_ok=True)

            if is_good:
                file_name_detail = "tasks_keep_pre_filter.jsonl"
            else:
                file_name_detail = "tasks_drop_pre_filter.jsonl"

            full_path = os.path.join(base_dir, file_name_detail)
            with self._file_lock:
                with open(full_path, 'a', encoding='utf-8') as f:
                    f.write(json.dumps(detailed_task_info, ensure_ascii=False) + "\n")

        except Exception as e:
            logger.error(f"[PreFilter] Failed to save task logs: {e}")
        # -----------------------------------

        if is_good:
            logger.info(f"[PreFilter]  KEEP | Query: {query[:100]}...")
            return task
        else:
            logger.warning(f"[PreFilter]  DROP | Reason: Poor Quality | Query: {query}")
            return None

    def _construct_prompt(self, query: str) -> list[dict]:



        content = f"""You are a **Data Quality Evaluator** for an AI Agent dataset. 
Your task is to determine whether a given user Query is "High Quality" and "Executable" by an advanced AI Agent.

#### Task Query:
"{query}"

#### Evaluation Criteria (Strictly Adhere to These):

1. **Intent Clarity:**
   - **ACCEPT**: The query must have a clear action (e.g., buy, move, reply, update) and a clear object (e.g., specific files, emails, or products).
   - **ACCEPT**: Moderate vagueness is acceptable if the Agent can fill in the gaps using common sense, search, or context (e.g., "find the cheapest option" or "based on highest ratings").

2. **Logical Sanity vs. Over-specification:**
   - **REJECT**: Commands with hyper-precise values that the user cannot guarantee (e.g., "Buy a fan that costs exactly $20.51").
   - **REJECT**: Commands based on blind speculation of internal system states (e.g., "If my bank balance is exactly $500, then..."). Users should ask the Agent to check the state first.
   - **ACCEPT**: Delegated constraints where the Agent handles the filtering (e.g., "Move items with under 4.2 rating from my cart to wish list").

3. **Complex Multi-step & Cross-App Reasoning:**
   - **ACCEPT**: Queries involving multi-step logic or cross-platform interaction (e.g., parsing an email to trigger an Amazon purchase, or managing files based on metadata).

4. **Privacy & Permission Boundaries:**
   - **ACCEPT**: Operations within the user's explicit or implied digital circle (e.g., "Email my parents," "Follow artists on my Spotify").

---

#### High-Quality Reference Examples:
* **File Management**: Add "YYYY-MM-DD_" prefix to all files in ~/downloads/ based on creation date and move old files to trash.
* **Cross-App Logistics**: Check a checklist sent via email and order the remaining missing items on Amazon with the highest ratings.
* **Social & Gifting**: Buy 2 identical earbuds; deliver one gift-wrapped to my parents' house and one to my home.
* **Workflow Automation**: Schedule a "gentle reminder" reply to every job application email I sent in the last 48 hours.
* **Media Management**: Follow all artists who have at least one song in my "Liked Songs" on Spotify.

---

#### Evaluation Process:
Analyze the query for logical traps, clarity of intent, and whether an Agent equipped with tools (Email, Browser, File System, Spotify, etc.) could realistically complete it.

**Response Format:**
Provide your thought process first (analyze intent, constraints, and executability), then conclude strictly in this format:
<answer>True</answer> (if valid and usable) or <answer>False</answer> (if invalid or logically flawed)."""

        return [{"role": "user", "content": content}]

    def _parse_response(self, content: str) -> bool:



        match = re.search(r"<answer>\s*(True|False)\s*</answer>", content, re.IGNORECASE)
        
        if match:
            result_str = match.group(1).lower()
            return result_str == "true"
        
        if "true" in content.lower() and "false" not in content.lower():
            return True
        
        return False

    def _chat_with_retry(self, messages: list[dict]) -> Optional[str]:



        for i in range(self._max_retries):
            try:
                response = self._llm_client.chat(
                    messages=messages,
                    model="qwen3-plus"
                )
                
                if isinstance(response, dict):
                    return response.get("content", "")
                elif hasattr(response, "content"):
                    return response.content
                elif isinstance(response, str):
                    return response
                
            except Exception as e:
                logger.warning(f"[PreFilter] Retry {i+1} failed due to network/API error: {e}")
                time.sleep(2 ** i)
        
        return None