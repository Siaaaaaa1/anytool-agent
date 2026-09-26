"""
anytool_agent/module/task_manager/strategies/tau2/__init__.py
Package initialization for anytool_agent/module/task_manager/strategies/tau2.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

# -*- coding: utf-8 -*-
"""tau2-bench explore strategy for data generation.

Mirrors BFCLExploreStrategy but adapted for tau2's conversational tool-call format.
Uses EnvWorker + ModifiedAgentFlow to run real rollouts against the tau2 env_service,
then distills successful trajectories into SFT data via ENABLE_SFT_DISTILL=1.
"""
import json
import os
import random
import copy
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger
from omegaconf import DictConfig, OmegaConf

from anytool_agent.module.env_manager.env_worker import EnvWorker, TrajExpConfig
from anytool_agent.module.task_manager.agent_flow import ModifiedAgentFlow
from anytool_agent.module.task_manager.rewards.env_grader import EnvGrader
from anytool_agent.module.task_manager.rewards.tau2_process_reward_calculator import Tau2ProcessRewardCalculator
from anytool_agent.module.task_manager.strategies import TaskExploreStrategy
from anytool_agent.schema.task import Task, TaskObjective
from anytool_agent.schema.trajectory import Trajectory


TAU2_EXPLORE_SYSTEM_PROMPT = """# Role and Mission

You are a **Customer Service Agent** operating in the tau2-bench environment.
Your mission is to assist customers with their retail or airline requests
using the provided tools, following the domain policy.

---

## Task Context

You are operating in a customer-service chat environment:
- Retail domain: orders, products, returns, exchanges, user management
- Airline domain: flight search, reservations, baggage, cancellations, certificates
- A user simulator will chat with you - respond naturally and use tools when needed
- All state changes are tracked in the simulated environment database

---

## Core Principles

1. Read the domain policy carefully - it defines what actions are allowed
2. Use tools step by step - analyze each result before making the next call
3. Communicate with the customer - explain what you are doing and confirm details
4. Handle errors gracefully - if a tool call fails, try an alternative approach
5. Complete the task - call done() when the customer request is fully handled

---

## Output Format

For tool calls, use JSON format:
{"name": "tool_name", "arguments": {"param1": "value1"}}

You can also respond with plain text to communicate with the customer.

When the task is complete, call the done tool.

---

## Important Notes

- Always use the exact tool names and parameter names as shown in the policy
- The customer may provide incomplete information - ask clarifying questions
- Some actions have policy restrictions (e.g. cancellation time limits)
- Transfer to a human agent only when you cannot handle the request

---

## Current Assignment

The customer request is provided in the environment. Help them resolve their issue.

[USER_QUESTION]
"""


class Tau2ExploreStrategy(TaskExploreStrategy):
    """tau2-bench task exploration strategy.

    Uses EnvWorker + ModifiedAgentFlow to run real rollouts against the tau2
    env_service. Successful trajectories (outcome >= threshold) are distilled
    into SFT data via ENABLE_SFT_DISTILL=1.

    Unlike AppWorld (code execution) and BFCL (function calling), tau2 uses
    conversational tool calls with a user simulator LLM. The env_service handles
    user simulation internally - the agent just interacts via step().
    """

    def __init__(
        self,
        tokenizer,
        config: DictConfig,
        llm_client=None,
        env_profile=None,
        **kwargs,
    ):
        self.tokenizer = tokenizer
        self.config = config
        self._env_profile = env_profile
        self._llm_client = llm_client

        # Exploration model cascade
        tm = config.get("task_manager", {}) if hasattr(config, "get") else config.task_manager
        self._primary_model = os.environ.get(
            "AE_EXPLORE_MODEL",
            tm.get("llm_client", "qwen3-max") if hasattr(tm, "get") else "qwen3-max",
        )
        self._fallback_model = os.environ.get(
            "AE_EXPLORE_FALLBACK_MODEL", self._primary_model,
        )

        # SFT distill threshold
        self._sft_min_outcome = float(os.environ.get("SFT_DISTILL_MIN_OUTCOME", "0.85"))

        logger.info(
            f"[Tau2Explore] Initialized. primary_model={self._primary_model}, "
            f"fallback={self._fallback_model}, sft_min={self._sft_min_outcome}"
        )

    def _get_llm_chat_fn(self, llm_client, sampling_params: dict):
        """Build a chat function compatible with AgentFlow.

        Uses make_rotating_llm_chat_fn (same as AppWorld/BFCL strategies) to get
        a function that returns {"role": "assistant", "content": ...}.
        """
        from anytool_agent.client.llm_infra_retry import make_rotating_llm_chat_fn
        return make_rotating_llm_chat_fn(llm_client, sampling_params)

    def get_next_sandbox_id(self) -> str:
        return f"tau2_explore_{uuid.uuid4().hex[:8]}"

    def _build_reward_calculator(self, task: Task):
        """Build reward calculator for exploration.

        During exploration we use Tau2ProcessRewardCalculator to get both
        step-level process rewards AND the terminal outcome reward.
        """
        try:
            return Tau2ProcessRewardCalculator(task=task)
        except Exception as e:
            logger.warning(f"[Tau2Explore] Tau2ProcessRewardCalculator failed, falling back to EnvGrader: {e}")
            return EnvGrader(task=task)

    def explore(
        self, task: Task, data_id: str, rollout_id: str
    ) -> List[Trajectory]:
        """Execute exploration: run agent against tau2 env, collect trajectory."""
        if task.metadata is None:
            task.metadata = {}

        if not task.metadata.get("env_sandbox_id"):
            task.metadata["env_sandbox_id"] = self.get_next_sandbox_id()

        thread_idx = task.metadata.get("thread_index", 0) if task.metadata else 0

        # Model cascade: primary -> fallback
        candidate_models = [self._primary_model, self._fallback_model]
        seen = set()
        candidate_models = [m for m in candidate_models if not (m in seen or seen.add(m))]

        max_steps = int(
            OmegaConf.select(
                self.config, "task_manager.strategy_args.max_explore_step", default=30
            )
        )
        explore_max_model_len = int(
            OmegaConf.select(
                self.config,
                "task_manager.strategy_args.explore_max_model_len",
                default=24576,
            )
        )

        max_threads = max(100, int(thread_idx) + 1)
        best_trajectory = None
        best_score = -1.0

        for model_idx, model_name in enumerate(candidate_models):
            explore_temp = 0.7 if model_idx == 0 else 0.5
            sampling_params = {
                "temperature": explore_temp,
                "model": model_name,
            }

            env_worker = EnvWorker(
                task=task,
                config=self.config,
                thread_index=thread_idx,
                tokenizer=self.tokenizer,
            )
            reward_calculator = self._build_reward_calculator(task)
            llm_chat_fn = self._get_llm_chat_fn(self.llm_client_explore, sampling_params)

            agent_flow = ModifiedAgentFlow(
                reward_calculator=reward_calculator,
                llm_chat_fn=llm_chat_fn,
                tokenizer=self.tokenizer,
                config=self.config,
                enable_context_generator=False,
                explore_max_seq_length=explore_max_model_len,
            )
            agent_flow._reward_calculator = reward_calculator
            agent_flow.max_steps = max_steps

            try:
                trajectory = env_worker.execute(
                    data_id=data_id,
                    rollout_id=f"{rollout_id}_{model_name}",
                    traj_exp_config=TrajExpConfig(add_exp=False),
                    agent_flow=agent_flow,
                    tmux={"step": [0] * max_threads, "token": [0] * max_threads},
                    stop=[False] * max_threads,
                    system_prompt=TAU2_EXPLORE_SYSTEM_PROMPT,
                )

                if hasattr(env_worker, "env") and env_worker.env:
                    try:
                        env_worker.env.close()
                    except Exception:
                        pass

                if trajectory and trajectory.reward:
                    score = trajectory.reward.outcome
                    logger.info(
                        f"[Tau2Explore] Task {data_id} | Model: {model_name} | "
                        f"Score: {score:.3f}"
                    )

                    if score > best_score:
                        best_score = score
                        best_trajectory = trajectory

                    if score >= self._sft_min_outcome:
                        logger.info(
                            f"[Tau2Explore] SUCCEEDED with {model_name} "
                            f"(Score: {score:.3f} >= {self._sft_min_outcome})"
                        )
                        return [trajectory]
                else:
                    logger.warning(
                        f"[Tau2Explore] {model_name} execution failed or no reward."
                    )

            except Exception as e:
                logger.error(f"[Tau2Explore] Error with {model_name}: {e}")
                import traceback
                traceback.print_exc()
                if hasattr(env_worker, "env") and env_worker.env:
                    try:
                        env_worker.env.close()
                    except Exception:
                        pass

        if best_trajectory:
            logger.info(
                f"[Tau2Explore] Best score: {best_score:.3f} "
                f"(below threshold {self._sft_min_outcome})"
            )
            return [best_trajectory]

        return []

    def summarize(
        self, task: Task, trajectory: Trajectory
    ) -> List[TaskObjective]:
        """Summarize a trajectory into a TaskObjective.

        For tau2, the query is the customer initial request (from user_scenario),
        and the ground_truth is the evaluation_criteria.actions sequence.
        Since tau2 tasks come with pre-defined GT, we do not need LLM summarization -
        we just extract the query and GT from the task metadata.
        """
        if not trajectory or not trajectory.steps:
            return []

        # Extract the user initial request from trajectory
        query = ""
        for step in trajectory.steps:
            if isinstance(step, dict) and step.get("role") == "user":
                query = step.get("content", "")
                break

        if not query:
            query = task.query or ""

        # GT is already loaded into task.ground_truth by task_manager
        gt = task.ground_truth

        task_obj = TaskObjective(
            task=Task(
                task_id=task.task_id,
                env_type="tau2",
                open_query=False,
                evaluator="tau2_process",
                ground_truth=gt,
                query=query,
            ),
            confidence=1.0 if trajectory.reward and trajectory.reward.outcome >= 0.85 else 0.5,
            reward=trajectory.reward.outcome if trajectory.reward else 0.0,
        )

        return [task_obj]

    # ── Domain weighting (mirrors AppWorld's sample_intra_app) ──
    TAU2_DOMAIN_WEIGHTS = {"retail": 70, "airline": 30}

    def sample_intra_app(self) -> str:
        """Sample a single domain for intra-domain generation, weighted by
        task distribution (retail 74 train tasks vs airline 30)."""
        import random
        domains = list(self.TAU2_DOMAIN_WEIGHTS.keys())
        weights = [self.TAU2_DOMAIN_WEIGHTS[d] for d in domains]
        return random.choices(domains, weights=weights, k=1)[0]

    def sample_cross_combination(self) -> List[str]:
        """tau2 does not support cross-domain; return single domain."""
        return [self.sample_intra_app()]

    @property
    def active_apps(self) -> set:
        """Return the set of active domains for ApiDrivenPipeline compatibility."""
        return set(self.TAU2_DOMAIN_WEIGHTS.keys())

    @property
    def api_knowledge(self) -> dict:
        """Return empty dict — tau2 uses its own tool schemas, not api_knowledge.
        This property exists for ApiDrivenPipeline compatibility."""
        return {}

    def _chat_with_retry(self, messages, stage="general", **kwargs):
        """Wrapper for llm_client_summarize.chat_with_retry with logging."""
        try:
            response = self.llm_client_summarize.chat_with_retry(
                messages=messages,
                model=self._primary_model,
                **kwargs,
            )
            if isinstance(response, dict):
                return type("R", (), {"content": response.get("content", "")})()
            return type("R", (), {"content": str(response)})()
        except Exception as e:
            logger.error(f"[Tau2Gen] {stage} LLM call failed: {e}")
            return None

    def generate_intra_task(self, domain_name: str, task: Task = None) -> List[Task]:
        """Generate intra-domain task using Selector→Generator two-stage pipeline.

        Mirrors AppWorld's generate_intra_task but adapted for tau2's
        conversational customer-service format:
        1. Selector: LLM selects tool combination + persona + task type
        2. Generator: LLM writes user scenario based on selected tools + real DB data

        The generated scenario includes persona, reason_for_call, known_info,
        unknown_info, and task_instructions — matching tau2's user_scenario format.
        """
        import random
        from anytool_agent.module.task_manager.strategies.tau2.prompts import (
            TAU2_SELECTOR_PROMPT,
            TAU2_GENERATOR_PROMPT,
            TAU2_SCENARIO_TYPES,
            parse_tau2_selector,
            parse_tau2_generator,
            get_tau2_task_type_injection,
            build_db_content_for_generation,
            get_tools_brief,
            get_tools_detail,
            get_domain_description,
            get_db_schema_overview,
            get_domain_tools,
        )

        domain = domain_name.lower()
        tools = get_domain_tools(domain)
        if not tools:
            logger.warning(f"[Tau2Explore] Unknown domain: {domain_name}")
            return []

        all_tool_names = list(tools.keys())
        if len(all_tool_names) < 2:
            logger.warning(f"[Tau2Explore] Domain {domain} has < 2 tools, skipping")
            return []

        # ── Phase 1: Selector — pick tool combination + task type ──
        candidate_groups = []
        for _ in range(3):
            # Sample 2-4 tools per group, ensuring at least 1 write/generic + 1 read
            n_apis = min(random.choice([2, 3, 4]), len(all_tool_names))
            candidate_groups.append(random.sample(all_tool_names, n_apis))
        groups_str = "\n".join([f"Group {i+1}: {g}" for i, g in enumerate(candidate_groups)])

        selector_prompt = TAU2_SELECTOR_PROMPT.format(
            CANDIDATE_COUNT=3,
            DOMAIN=domain,
            DOMAIN_DESCRIPTION=get_domain_description(domain),
            TOOLS_BRIEF=get_tools_brief(domain),
            CANDIDATE_GROUPS_STR=groups_str,
            DB_SCHEMA_OVERVIEW=get_db_schema_overview(domain),
        )

        logger.info(f" [Tau2Gen] Calling LLM to select tools for domain {domain}...")
        sel_response = self._chat_with_retry(
            messages=[{"role": "user", "content": selector_prompt}],
            stage="tau2-selection",
            temperature=0.7,
            max_tokens=4096,
        )
        if not sel_response:
            logger.error(f" [Tau2Gen] Selector failed for domain {domain}")
            return []

        selection = parse_tau2_selector(sel_response.content)
        if not selection or "selected_tools" not in selection:
            # Fallback: use first candidate group
            selection = {
                "selected_tools": candidate_groups[0],
                "suggested_task_type": "A",
                "persona": {"name": "Customer", "reason_for_call": "", "known_info": "", "unknown_info": ""},
            }
            logger.warning(f"[Tau2Gen] Selector parse failed, using fallback")

        selected_tools = selection["selected_tools"]
        suggested_type = selection.get("suggested_task_type", "A")

        # Type override (mirrors AppWorld's probabilistic override)
        if random.random() < 0.30:
            types = list(TAU2_SCENARIO_TYPES.keys())
            weights = [TAU2_SCENARIO_TYPES[t]["weight"] for t in types]
            suggested_type = random.choices(types, weights=weights, k=1)[0]
            logger.info(f" [Tau2Gen] Type-override: {suggested_type} for domain {domain}")

        task_type_injection = get_tau2_task_type_injection(suggested_type)

        # ── Phase 2: Generator — write scenario based on selected tools + DB ──
        db_content = build_db_content_for_generation(domain)
        tools_detail = get_tools_detail(domain, selected_tools)

        generator_prompt = TAU2_GENERATOR_PROMPT.format(
            DOMAIN=domain,
            TASK_TYPE_INJECTION=task_type_injection,
            DB_CONTENT=db_content,
            SELECTED_TOOLS_DETAIL=tools_detail,
            ALL_TOOLS_BRIEF=get_tools_brief(domain),
        )

        logger.info(f" [Tau2Gen] Calling LLM to generate scenario for domain {domain} with tools: {selected_tools}")
        gen_response = self._chat_with_retry(
            messages=[{"role": "user", "content": generator_prompt}],
            stage="tau2-generation",
            temperature=0.8,
            max_tokens=4096,
        )
        if not gen_response:
            logger.error(f" [Tau2Gen] Generator failed for domain {domain}")
            return []

        logger.info(f" [Tau2Gen] Raw LLM Output for domain {domain}:\n{gen_response.content[:200]}")

        parsed_scenarios = parse_tau2_generator(gen_response.content)

        new_tasks = []
        for i, scenario in enumerate(parsed_scenarios):
            # Build the query from persona + reason_for_call
            persona = scenario.get("persona", "")
            reason = scenario.get("reason_for_call", "")
            known = scenario.get("known_info", "")
            unknown = scenario.get("unknown_info", "")
            instructions = scenario.get("task_instructions", "")

            if not reason:
                continue

            # The query is the full user_scenario in JSON (the env will parse it)
            # For SFT, the query is the reason_for_call (the main customer request)
            query = reason

            tid = f"tau2_gen_{domain}_{i}_{int(time.time())}"

            # Store full scenario in metadata for env to use
            new_task = copy.deepcopy(task) if task else Task()
            new_task.query = query
            new_task.task_id = tid
            new_task.env_type = "tau2"
            new_task.open_query = True
            new_task.evaluator = "tau2_process"

            original_metadata = new_task.metadata or {}
            new_task.metadata = {
                "phase": "intra",
                "domain_type": "intra",
                "target_domain": domain,
                "selected_tools": selected_tools,
                "task_type": suggested_type,
                "persona": persona,
                "reason_for_call": reason,
                "known_info": known,
                "unknown_info": unknown,
                "task_instructions": instructions,
                "generation_label": f"intra_tau2_{domain}_{i}",
            }
            new_task.metadata.update(original_metadata)
            new_tasks.append(new_task)
            logger.info(f" [Tau2Gen] Generated task {i+1} for {domain}: {query[:100]}...")

        logger.info(f" [Tau2Gen] Completed: Generated {len(new_tasks)} tasks for domain {domain}")
        return new_tasks
