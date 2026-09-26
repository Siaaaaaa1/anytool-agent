"""
anytool_agent/schema/task.py
Task data model.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from pydantic import BaseModel, Field
from typing import List, Dict, Optional, Any


class Task(BaseModel):
    task_id: str = Field(default=...)
    env_type: str = Field(default="appworld")
    open_query: bool = Field(default=False) 
    metadata: dict = Field(default_factory=dict)
    
    query: Optional[str] = Field(default=None, description="The active query for this task (New/Current)") 
    
    ground_truth: Optional[Any] = Field(default=None, description="Current refined Ground Truth (Code)")
    
    raw_trajectory: Optional[List[Any]] = Field(default=None, description="Raw execution trajectory steps")
    
    origin_ground_truth: Optional[Any] = Field(default=None, description="The Ground Truth of the seed task")
    
    origin_query: Optional[str] = Field(default=None, description="The query of the seed task")

    metrics: Dict = Field(default_factory=dict, description="Task execution metrics")
    evaluator: str = Field(default="env")


class TaskObjective(BaseModel):



    
    task: Task = Field(..., description="task")
    
    confidence: Optional[float] = Field(None, description="confidence")
    
    reward: Optional[float] = Field(None, description="reward")
    
    @property
    def objective(self):
        return self.task.query

    @objective.setter
    def objective(self, v):
        self.task.query = v

    @property
    def ground_truth(self):
        return self.task.ground_truth

    @ground_truth.setter
    def ground_truth(self, v):
        self.task.ground_truth = v
