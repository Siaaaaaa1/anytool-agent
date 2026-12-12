from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

TASK_PROMPT = """You are auditing a synthesized task for training a tool-using agent in a simulated app environment.

You receive the user task, a reference program that is supposed to solve it, and the output/state changes produced by running that program in a fresh copy of the environment.

Answer each question strictly from the evidence. Do not assume data exists unless the program output or state changes show it.

1. SOLVABLE: Does every object, person, relationship, record or prior event that the task presupposes actually exist? (e.g. "my therapist", "the note titled X", "the subscription I just bought", "messages mentioning 'camera'"). If the program had to guess, fall back to a different object, or its output shows the object is missing, answer no.
2. UNAMBIGUOUS: Can a careful human determine exactly what to do and which exact values to write (titles, message texts, amounts, names) from the task alone? If the checked outcome requires a specific wording/value the task does not give, answer no.
3. FAITHFUL: Does the reference program do exactly what the task asks — every requested part, over the complete set of matching records (all pages), and nothing extra that changes state?

Return JSON only:
{{"solvable": true/false, "unambiguous": true/false, "faithful": true/false, "score": <integer 0-100>, "reason": "<one or two sentences>"}}

Score 90-100 only if all three are true. Score below 60 if any is false.

# User task
{task}

# Reference program
```python
{program}
```

# Program output (tail)
{outputs}

# State changes produced by the program
{changes}
"""

TRAJECTORY_PROMPT = """You are an expert evaluator of tool-using agents. Evaluate whether the agent successfully completes the user task.

# Inputs
## User Task
{task}

## Reference Solution (verified by execution; use it to know what correct completion looks like, the agent may take a different valid path)
```python
{reference}
```

## Agent Trajectory
{trajectory}

# Procedure
1. Did the agent act on the correct objects, found through the environment rather than guessed?
2. Did it cover every matching record (pagination), and every part of the request?
3. Did it avoid state changes the task did not ask for (extra deletions, payments, subscriptions)?
4. Is its final answer / final message supported by the tool outputs it received? A claim of success after an error is a failure.

Output a short reasoning, then an integer score in [0, 100] inside <reward></reward>. Scores >= 85 mean the trajectory is a correct, clean demonstration.
"""


def _client(model: str, max_tokens: int = 8192, temperature: float = 0.7):
    from agentevolver.client.llm_client import DashScopeClient

    return DashScopeClient(model_name=model, temperature=temperature, max_tokens=max_tokens)


def _changes_summary(db_changes: Dict[str, Any], limit: int = 6000) -> str:
    lines = []
    for table, ch in (db_changes or {}).items():
        for op in ("added", "updated", "removed"):
            recs = ch.get(op) or []
            if recs:
                lines.append(
                    f"{table} {op} x{len(recs)}: {json.dumps(recs[:4], ensure_ascii=False, default=str)}"
                )
    s = "\n".join(lines) or "(no state change)"
    return s[:limit]


def _parse_json(text: str) -> Optional[dict]:
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def verify_task(
    query: str, program: str, replay: Dict[str, Any], model: str = "qwen3-max", client: Any = None
) -> Dict[str, Any]:
    client = client or _client(model, temperature=0.0)
    outputs = "\n---\n".join(replay.get("outputs_tail") or [])[-4000:]
    if replay.get("answer") is not None:
        outputs += f"\n(final answer submitted: {replay.get('answer')!r})"
    prompt = TASK_PROMPT.format(
        task=query,
        program=program[:8000],
        outputs=outputs or "(none)",
        changes=_changes_summary(replay.get("db_changes") or {}),
    )
    text = client.chat_with_retry(messages=[{"role": "user", "content": prompt}], max_retries=4)
    data = _parse_json(text) or {}
    score = data.get("score")
    return {
        "solvable": data.get("solvable") is True,
        "unambiguous": data.get("unambiguous") is True,
        "faithful": data.get("faithful") is True,
        "score": (float(score) / 100.0) if type(score) is int and 0 <= score <= 100 else 0.0,
        "reason": data.get("reason", ""),
        "model": model,
        "raw": (text or "")[-1500:],
    }


def _trajectory_text(messages: List[Dict[str, Any]], limit: int = 60000) -> str:
    parts = []
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "system":
            continue
        parts.append(f"[{role}]\n{m.get('content') or ''}")
    text = "\n\n".join(parts)
    return text if len(text) <= limit else text[: limit // 3] + "\n...\n" + text[-2 * limit // 3 :]


def parse_reward(text: str) -> float:
    # Accept exactly one unambiguous integer verdict. Invalid scores never pass a gate.
    values = re.findall(r"<reward>(.*?)</reward>", text or "", re.S)
    value = values[0].strip() if len(values) == 1 else ""
    return int(value) / 100.0 if re.fullmatch(r"(?:100|[0-9]{1,2})", value) else 0.0


def verify_trajectory(
    query: str, reference: str, messages: List[Dict[str, Any]], model: str = "qwen3-max", client: Any = None
) -> Dict[str, Any]:
    client = client or _client(model)
    prompt = TRAJECTORY_PROMPT.format(
        task=query, reference=(reference or "(not available)")[:8000], trajectory=_trajectory_text(messages)
    )
    text = client.chat_with_retry(messages=[{"role": "user", "content": prompt}], max_retries=4)
    score = parse_reward(text)
    return {"s_judge": score, "model": model, "reason": (text or "")[-1200:]}
