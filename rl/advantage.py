from collections import defaultdict
from math import sqrt
from statistics import mean


def per_action(groups, rewards):
    """Assign action advantages with mean-only group centering (paper, Eqs. 2–4)."""
    if len(groups) != len(rewards):
        raise ValueError("Each trajectory must have one group identifier")
    uids = defaultdict(list)
    for i, uid in enumerate(groups):
        uids[str(uid)].append(i)
    result = [None] * len(rewards)
    for rows in uids.values():
        baseline = mean(rewards[i]["outcome"] for i in rows)
        visited = [set(rewards[i]["metadata"]["hit_gt_apis"]) for i in rows]
        weights = {}
        for api in set().union(*visited):
            p = sum(api in row for row in visited) / len(rows)
            weights[api] = min(5.0, (1 - p) / (sqrt(p * (1 - p)) + 1e-8))
        for index in rows:
            reward = rewards[index]
            scores = []
            api, penalties, format_penalties = (
                reward["step_api_rewards"],
                reward["step_repetition_rewards"],
                reward["step_format_rewards"],
            )
            hits = reward["metadata"]["step_hit_gt_apis"]
            if len({len(api), len(penalties), len(format_penalties), len(hits)}) != 1:
                raise ValueError("Action traces have inconsistent lengths")
            for credit, penalty, format_penalty, first_hits in zip(api, penalties, format_penalties, hits):
                multiplier = max((weights[name] for name in first_hits), default=1.0)
                scores.append(max(-1.0, min(1.0, credit * multiplier + penalty + format_penalty)))
            outcome_advantage = reward["outcome"] - baseline
            center = mean(scores) if scores else 0.0
            sign = 1.0 if outcome_advantage > 0 else -1.0 if outcome_advantage < 0 else 0.0
            result[index] = [outcome_advantage * (1 + 0.6 * sign * (score - center)) for score in scores]
    return result


def compute_advantage(data, *args, **kwargs):
    import torch

    values = per_action(data.non_tensor_batch["uid"], data.non_tensor_batch["egpo_reward"])
    mask = data.batch["response_mask"]
    if len(values) != len(mask) or len(values) != len(data.non_tensor_batch["egpo_step_ids"]):
        raise ValueError("Inconsistent number of trajectories in the rollout batch")
    advantages = torch.zeros_like(mask, dtype=torch.float32)
    for index, (row, raw_steps) in enumerate(zip(values, data.non_tensor_batch["egpo_step_ids"])):
        steps = torch.as_tensor(raw_steps, device=mask.device, dtype=torch.long)
        if len(steps) > mask.shape[1]:
            raise ValueError("Step IDs exceed the response budget")
        active = mask[index, : len(steps)].bool()
        if (
            mask[index, len(steps) :].any()
            or ((steps < 0) & active).any()
            or ((steps >= len(row)) & active).any()
        ):
            raise ValueError("Assistant tokens are missing their action scores")
        if active.any():
            advantages[index, : len(steps)][active] = torch.as_tensor(row, device=mask.device)[
                steps[active]
            ]
    data.batch["advantages"] = advantages
    data.batch["returns"] = advantages.clone()
    return data
