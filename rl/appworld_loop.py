import asyncio
import json
import os
import time
from uuid import uuid4

from agentevolver.client.env_client import EnvClient
from agentevolver.module.task_manager._aw_directives import rollout_messages
from agentevolver.module.task_manager.rewards.api_process_reward_calculator import (
    APIProcessEnvJudge,
    APIProcessEnvJudgeSynthetic,
)
from agentevolver.schema.task import Task
from agentevolver.schema.trajectory import Trajectory
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput


def align_step_ids(previous, merge, step=-1):
    ids = previous.copy()
    if merge.removed_prefix_token_count:
        del ids[-merge.removed_prefix_token_count :]
    ids.extend([-1] * len(merge.inserted_token_ids))
    ids.extend([step if merge.kind == "assistant" else -1] * merge.appended_token_count)
    return ids


class AppWorldLoop(AgentLoopBase):
    merges_context_messages = True

    async def run(self, sampling_params, priority=0, **kwargs):
        row = json.loads(kwargs["appworld_task"])
        client = EnvClient(os.environ["ANYTOOL_ENV_URL"])
        instance = "anytool-" + uuid4().hex
        task = Task(
            task_id=row["id"],
            query=row.get("query"),
            ground_truth=row.get("reference", ""),
            metadata={"critical_gt_diff": row["critical_gt_diff"]} if "critical_gt_diff" in row else {},
        )
        checker = (
            APIProcessEnvJudgeSynthetic(task) if "critical_gt_diff" in row else APIProcessEnvJudge(task)
        )
        opened = False
        try:
            state = await asyncio.to_thread(client.create_instance, "appworld", row["sandbox"], instance)
            opened = True
            messages = rollout_messages(state["state"], row.get("query"))
            checker.set_init_messages(messages)
            tokens = await self.ct_build_initial_tokens(messages)
            if len(tokens) > self.rollout_config.prompt_length:
                raise ValueError(f"{row['id']} exceeds the AppWorld prompt budget")

            mask = []
            step_ids = []
            logprobs = [] if sampling_params.get("logprobs") else None
            completed = False
            generation_seconds = 0.0
            extra = {}
            run_metrics = []
            for step in range(30):
                remaining = min(
                    self.rollout_config.response_length - len(mask),
                    self.rollout_config.max_model_len - len(tokens),
                )
                if remaining <= 0:
                    break
                started = time.monotonic()
                output = await self.server_manager.generate(
                    request_id=instance,
                    prompt_ids=tokens,
                    priority=int(priority),
                    sampling_params={**sampling_params, "max_tokens": min(8192, remaining)},
                )
                generation_seconds += time.monotonic() - started
                run_metrics.append(getattr(output, "extra_fields", None) or {})
                if not output.token_ids:
                    break
                action = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
                merge, mask, logprobs = await self.ct_merge_assistant_token(
                    tokens,
                    output.token_ids,
                    mask,
                    logprobs,
                    assistant_logprobs=output.log_probs if logprobs is not None else None,
                )
                step_ids = align_step_ids(step_ids, merge, step)
                tokens = merge.token_ids
                messages.append(dict(role="assistant", content=action))
                state = await asyncio.to_thread(
                    client.step, instance, dict(role="assistant", content=action)
                )
                observations = state["state"]
                if isinstance(observations, dict):
                    observations = [observations]
                observation = "\n".join(message["content"] for message in observations)
                checker.calculate_step_reward(action, observation)
                previous = messages.copy()
                messages.append(dict(role="user", content=observation))
                completed = bool(state["is_terminated"])
                if completed:
                    break
                merge, next_mask, next_logprobs = await self.ct_merge_context_msg(
                    previous, messages, tokens, mask, logprobs
                )
                if (
                    len(next_mask) >= self.rollout_config.response_length
                    or len(merge.token_ids) >= self.rollout_config.max_model_len
                ):
                    break
                tokens, mask, logprobs = merge.token_ids, next_mask, next_logprobs
                step_ids = align_step_ids(step_ids, merge)

            trajectory = Trajectory(steps=messages, query=row.get("query"), is_terminated=completed)
            reward = await asyncio.to_thread(checker.calculate_reward, trajectory, client, instance)
            outcome = float(reward["score"]) if completed else 0.0
            if outcome not in (0.0, 1.0):
                raise ValueError("AppWorld outcome must be binary")
            reward["outcome"] = outcome
            if len(step_ids) != len(mask) or any(
                not 0 <= index < len(reward["step_api_rewards"])
                for index, active in zip(step_ids, mask)
                if active
            ):
                raise ValueError("Action scores and generated-token masks differ")
            extra.update(
                egpo_step_ids=step_ids,
                egpo_reward=reward,
                reward_extra_info=dict(task_id=row["id"], rollout_sample_id=instance, acc=outcome),
            )
            for name, select in [("min_global_steps", min), ("max_global_steps", max)]:
                values = [row[name] for row in run_metrics if row.get(name) is not None]
                if values:
                    extra[name] = select(values)
            prompt_length = len(tokens) - len(mask)
            return AgentLoopOutput(
                prompt_ids=tokens[:prompt_length],
                response_ids=tokens[prompt_length:],
                response_mask=mask,
                response_logprobs=logprobs,
                reward_score=outcome,
                num_turns=len(messages),
                metrics={"generate_sequences": generation_seconds},
                extra_fields=extra,
            )
        finally:
            if opened:
                await asyncio.to_thread(client.release_instance, instance)
