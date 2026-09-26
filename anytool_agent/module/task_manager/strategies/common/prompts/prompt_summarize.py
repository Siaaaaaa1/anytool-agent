"""
anytool_agent/module/task_manager/strategies/common/prompts/prompt_summarize.py
Module: prompt_summarize.py

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import json
from typing import Optional, Sequence, Tuple

from anytool_agent.module.task_manager.env_profiles import EnvProfile
from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.schema.trajectory import Trajectory


AGENT_SUMMARIZE_SYSTEM_PROMPT = """# ROLE
You are a **Real-World Task Discovery Expert**.
Your job is to analyze an agent's API interaction history and transform it into **realistic, user-centered tasks** that could be solved using the same interaction **patterns**.

---

# OBJECTIVES
1. **Understand Capabilities**
   - Analyze the recorded API calls to identify the actual functional capabilities demonstrated.

2. **Think Like a Real Experienced User**
   - Imagine practical, everyday problems where a real person would naturally use this exact API call sequence (minus the documentation exploration).
   - Create problems that use **multiple different API calls**, not just a single call.
   - Use **clear, specific, verifiable** user requests.

3. **Abstract into Three Elements**
   For each realistic task, provide:
   - **query**: A natural-language request that a real user might make.
   - **confidence**: A number between `0.0` and `1.0` representing how confident you are that this is a real, common need.
   - **action_sequence**: The sequence of technical steps that directly accomplishes the task.

---

# RULES FOR SCENARIO CREATION
## 1. Focus on User Intent
- Always start from a **human goal**.
- Avoid restating the API function in technical terms—capture the **why** behind the action.

## 2. Remove Non-Essential Steps
- Do **not** include:
  - Capability exploration or debugging steps.

## 3. Specificity & Verifiability
- The query must be **precise enough** that someone can clearly judge success/failure.
- Include **concrete details**:
  - Numbers, dates, names, locations, thresholds, item lists, etc.
- Avoid vague words like "check", "review", or "ensure" unless paired with measurable criteria.

## 4. Practicality
- Use **relatable, everyday** scenarios.
- Avoid tasks that are purely exploratory or only serve to test an API.

---

# OUTPUT FORMAT
You MUST provide your response in the following exact format:
```json
{
  "tasks": [
    {
      "query": "[A natural, specific, verifiable user request]",
      "confidence": [0.0 - 1.0],
      "action_sequence": "[Technical sequence that directly solves the task]"
    },
    {
      "query": "[Another task query if multiple tasks are identified]",
      "confidence": [0.0 - 1.0],
      "action_sequence": "[Technical sequence that directly solves the task]"
    }
  ]
}
```

---

# GOOD EXAMPLES
```json
{
  "tasks": [
    {
      "query": "Do I have at least $150 in my Venmo account for this weekend's grocery shopping?",
      "confidence": 1.0,
      "action_sequence": "# step0\\nbalance = apis.venmo.get_balance()\\nif balance >= 150:\\n    print('Yes')\\nelse:\\n    print('No')"
    }
  ]
}
```

```json
{
  "tasks": [
    {
      "query": "Find red women's heels under $100 that can be delivered by next Friday",
      "confidence": 1.0,
      "action_sequence": "# step0\\n[click('https://www.taobao.com')]\\n# step1\\n[search('red women heels price<100 delivery:2025-08-22')]"
    }
  ]
}
```

---

# CHECKLIST BEFORE FINALIZING
 **Clear goal** – What exactly is the user trying to achieve?
 **Concrete details** – Who, what, when, where, how much/many?
 **Verifiable** – Can success/failure be objectively determined?
 **Human-first phrasing** – Sounds like something a real person would say.
"""


def _get_action_observation_pair(traj: Trajectory) -> list[tuple[str, str]]:
    res = []
    for idx, step in enumerate(traj.steps):
        assert "role" in step, "steps must have role field"
        if step["role"] == "assistant" and idx + 1 < len(traj.steps):
            next_step = traj.steps[idx + 1]
            # As there is no standard for environments, we do not know whether it will respond as user or tool.
            if next_step["role"] == "tool":
                # get observation from tool message
                observation = next_step["content"]
            elif next_step["role"] == "user":
                # get observation from user message
                observation = next_step["content"]
            else:
                continue
            res.append((step["content"], observation))

    return res


def get_task_summarize_prompt(
    trajectories: Sequence[Trajectory],
    old_objectives: Sequence[TaskObjective],
    profile: EnvProfile | None,
) -> tuple[str, str]:
    x = ""
    idx = 0
    for traj in trajectories:
        pairs = _get_action_observation_pair(traj)
        x += f"## Record {idx}\n"
        x += f"### History\n"
        for step_idx, history in enumerate(pairs):
            x+=f""">>> STEP {step_idx} <<<
<|ACTION|>
{history[0]}
<|END|>

<|OBSERVATION|>
{history[1]}
<|END|>
"""
            pass
        if traj.reward is not None:
            x += f"### Reward: {traj.reward.outcome}\n{traj.reward.description}\n"
        idx += 1

    objectives: list[str] = [x.objective for x in old_objectives if x.objective is not None]

    user_prompt = f"""Please analyze the following agent interaction sequence and abstract specific tasks from it:

{x}

# Old Objectives
You have already explored the following objectives:

{objectives}

Please avoid repeating these objectives.

# Task Requirements

{profile.get_task_preference_instruction() if profile is not None else "Please follow the instructions to generate tasks."}

# Now Start

Please identify the specific tasks the agent is attempting to complete in these interactions, and abstract them into clear task descriptions and queries following the specified format.
"""

    return AGENT_SUMMARIZE_SYSTEM_PROMPT, user_prompt


def parse_tasks_from_response(task: Task, response: str) -> list[TaskObjective]:
    task = task.copy()

    tasks: list[TaskObjective] = []
    try:
        import re

        # First, try to extract the JSON format that contains the tasks
        json_match = re.search(r'```json\s*(\{.*?\})\s*```', response, re.DOTALL | re.IGNORECASE)
        if json_match:
            try:
                json_content = json.loads(json_match.group(1))
                if "tasks" in json_content and isinstance(json_content["tasks"], list):
                    for task_item in json_content["tasks"]:
                        if "query" in task_item and "confidence" in task_item and "action_sequence" in task_item:
                            # Create a copy of the original task for each extracted task
                            current_task = task.copy()

                            # Set task properties
                            current_task.query = task_item["query"].replace('\\n', '\n').replace('\\r', '\r').replace('\\t', '\t')
                            current_task.open_query = True

                            # Create task objective
                            task_obj = TaskObjective(
                                task=current_task,
                                confidence=task_item["confidence"],
                                reward=None,
                            )
                            task_obj.ground_truth = task_item["action_sequence"].replace('\\n', '\n').replace('\\r', '\r').replace('\\t', '\t')
                            tasks.append(task_obj)
            except json.JSONDecodeError:
                pass  # Fall back to other methods if JSON parsing fails

        # If the JSON method didn't work, fall back to the original <task> method
        if not tasks:
            # Use the original method as fallback
            task_matches = re.findall(r'<task>(.*?)</task>', response, re.DOTALL)

            for task_content in task_matches:
                try:
                    t = json.loads(task_content.strip())
                except json.JSONDecodeError:
                    try:
                        safe_content = task_content.replace('\n', '\\n').replace('\r', '\\r').replace('\t', '\\t')
                        import codecs
                        try:
                            decoded_content = codecs.decode(safe_content, 'unicode_escape')
                            t = json.loads(decoded_content)
                        except UnicodeDecodeError:
                            query_match = re.search(r'"query"\s*:\s*"((?:[^"\\]|\\.)*?)"', task_content)
                            confidence_match = re.search(r'"confidence"\s*:\s*(\d+(?:\.\d+)?)', task_content)
                            action_seq_match = re.search(r'"action_sequence"\s*:\s*"((?:[^"\\]|\\.)*?)"', task_content)

                            if not query_match:
                                continue

                            t = {
                                "query": query_match.group(1).replace('\\n', '\n').replace('\\r', '\r').replace('\\t', '\t'),
                                "confidence": float(confidence_match.group(1)) if confidence_match else 1.0,
                                "action_sequence": action_seq_match.group(1).replace('\\n', '\n').replace('\\r', '\r').replace('\\t', '\t') if action_seq_match else ""
                            }
                    except:
                        query_match = re.search(r'"query"\s*:\s*"((?:[^"\\]|\\.)*?)"', task_content)
                        if not query_match:
                            continue

                        confidence_match = re.search(r'"confidence"\s*:\s*(\d+(?:\.\d+)?)', task_content)
                        action_seq_match = re.search(r'"action_sequence"\s*:\s*"((?:[^"\\]|\\.)*?)"', task_content)

                        t = {
                            "query": query_match.group(1).replace('\\n', '\n').replace('\\r', '\r').replace('\\t', '\t'),
                            "confidence": float(confidence_match.group(1)) if confidence_match else 1.0,
                            "action_sequence": action_seq_match.group(1).replace('\\n', '\n').replace('\\r', '\r').replace('\\t', '\t') if action_seq_match else ""
                        }

                if "query" not in t or "confidence" not in t or "action_sequence" not in t:
                    continue

                query = t["query"]
                if isinstance(query, str):
                    query = query.replace('\\n', '\n').replace('\\r', '\r').replace('\\t', '\t')

                action_sequence = t["action_sequence"]
                if isinstance(action_sequence, str):
                    action_sequence = action_sequence.replace('\\n', '\n').replace('\\r', '\r').replace('\\t', '\t')

                task.query = query
                task.open_query = True

                x = TaskObjective(
                    task=task,
                    confidence=t["confidence"],
                    reward=None,
                )
                x.ground_truth = action_sequence
                tasks.append(x)

    except Exception as e:
        print(f"Error parsing tasks: {e}")

    return tasks