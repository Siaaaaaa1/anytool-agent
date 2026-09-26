"""
anytool_agent/main_ppo.py
PPO/RL training entry point for AnyToolAgent.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

import torch
import os
from loguru import logger
import hydra
import ray
from anytool_agent.utils.utils import seed_everything

from anytool_agent.client.llm_client import dashscope_from_task_manager
from anytool_agent.module.task_manager.base import NaiveTaskObjectiveRetrieval
from anytool_agent.module.task_manager.data_mixture import OriginalOnlyStrategy, UnifiedMixtureStrategy, CurriculumMixtureStrategy
from anytool_agent.module.task_manager.strategies.random import LlmRandomSamplingExploreStrategy
from anytool_agent.module.task_manager.task_manager import TaskManager
from anytool_agent.module.task_manager.env_profiles import EnvProfile, TaskPreference
from anytool_agent.module.trainer.ae_ray_trainer import AnyToolAgentRayPPOTrainer
from anytool_agent.module.adv_processor.hindsight import HindsightManager

from verl.trainer.ppo.reward import load_reward_manager
from verl.trainer.ppo import core_algos
from dotenv import load_dotenv

load_dotenv()


def get_custom_reward_fn(config):



    import importlib.util
    import sys

    reward_fn_config = config.get("custom_reward_function") or {}
    file_path = reward_fn_config.get("path")
    if not file_path:
        return None

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Reward function file '{file_path}' not found.")

    spec = importlib.util.spec_from_file_location("custom_module", file_path)
    module = importlib.util.module_from_spec(spec)
    try:
        sys.modules["custom_module"] = module
        spec.loader.exec_module(module)
    except Exception as e:
        raise RuntimeError(f"Error loading module from '{file_path}': {e}") from e

    function_name = reward_fn_config.get("name")
    if not hasattr(module, function_name):
        raise AttributeError(f"Reward function '{function_name}' not found in '{file_path}'.")

    print(f"using customized reward function '{function_name}' from '{file_path}'")
    raw_fn = getattr(module, function_name)

    reward_kwargs = dict(reward_fn_config.get("reward_kwargs", {}))

    def wrapped_fn(*args, **kwargs):
        return raw_fn(*args, **kwargs, **reward_kwargs)

    return wrapped_fn


def load_task_manager_env_profile(config) -> EnvProfile:
    """
    AppWorld/API-driven generation needs an EnvProfile JSON. BFCL generation does
    not use AppWorld profiles, so pure BFCL runs should not read
    cookbook/env_profiles/appworld.json.
    """
    strategy = str(config.task_manager.get("strategy", ""))
    env_type = str(config.env_service.get("env_type", ""))
    if strategy == "bfcl" or env_type == "bfcl":
        return EnvProfile(
            name="bfcl",
            background="Berkeley Function Calling Leaderboard simulated API environment.",
            task=TaskPreference(num_entities=1, num_opts=1, relation_difficulty=1),
        )
    return EnvProfile.load_from_json(config.task_manager.env_profile)


@hydra.main(config_path="../config", config_name="script_config", version_base=None)
def main(config):



    seed = config.get("seed", 42)
    seed_everything(seed)
    run_ppo(config)


def run_ppo(config) -> None:



    if not ray.is_initialized():
        ray_address = getattr(config.ray_init, "address", "auto")
        ray_num_cpus = getattr(config.ray_init, "num_cpus", None)

        logger.info(f"Connecting to Ray Cluster at: {ray_address}")
        
        wandb_api_key = os.getenv("WANDB_API_KEY")
        if not wandb_api_key:
            raise ValueError("WANDB_API_KEY environment variable is not set. Please set it before running training.")
        
        runtime_env_config = {
            "env_vars": {
                "TOKENIZERS_PARALLELISM": "true",
                "NCCL_DEBUG": "WARN",
                "VLLM_LOGGING_LEVEL": "WARN",
                "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true",
                "VLLM_USE_V1": "1",
                "WANDB_API_KEY": wandb_api_key,
                # Single-node NVLink fix (A800/A100, full NV8 topology).
                # Symptom: training deadlocks in ref_init_model (the first FSDP
                # broadcast). NCCL logs show nNodes 2 -- the single box is
                # mis-detected as multi-node and routes the broadcast over IB
                # (NET/IB/GDRDMA), which hangs in this Kata container.
                # Root cause: the container shell pre-sets multi-node IB vars
                # (NCCL_IB_HCA=mlx5, NCCL_SOCKET_IFNAME=eth, ...) and the
                # passthrough loop below used to forward them to every worker.
                # Fix: force P2P over NVLink and disable IB so the box is always
                # seen as nNodes 1; the IB vars are also stripped from the
                # passthrough (see _nccl_ib_blocklist below).
                # Verified on the 8xA800 NV8 box, 2026/06/06 (A15 run).
                # History: an earlier A100 box needed NCCL_P2P_DISABLE=1 to route
                # the broadcast over SHM instead; if that box deadlocks again,
                # `export NCCL_P2P_DISABLE=1` still overrides this default.
                # All overridable via shell env (NCCL_* below).
                "NCCL_P2P_DISABLE": "0",
                "NCCL_P2P_LEVEL": "NVL",
                "NCCL_IB_DISABLE": "1",
                "NCCL_CUMEM_ENABLE": "0",
                # A100 torch.compile fix: vLLM's Triton compiles a launcher .so
                # via the C compiler. This env (migrated from an H20 box) defaults
                # CC to conda's x86_64-conda-linux-gnu-cc (gcc 14.3), whose sysroot
                # is missing crti.o on its lib search path -> "ld: cannot find
                # crti.o" -> BackendCompilerFailed in determine_available_memory.
                # The system gcc (/usr/bin/gcc) has a complete runtime and compiles
                # the launcher fine, so point Triton/Inductor at it. This KEEPS
                # torch.compile + CUDA graphs. Overridable via shell env.
                "CC": "/usr/bin/gcc",
                "CXX": "/usr/bin/g++",
                "TRITON_CC": "/usr/bin/gcc",
                "VLLM_DISABLE_COMPILE_CACHE": "1",
            }
        }
        # Forward any EGPO_*, NCCL_*, VLLM_* env var plus CC/CXX/TRITON_CC set in
        # the launching shell to all Ray workers (lets us tune without re-editing).
        _passthrough = {"CC", "CXX", "TRITON_CC"}
        _ae_passthrough_prefixes = ("AE_", "DASHSCOPE_", "HF_ENDPOINT")
        for k, v in list(os.environ.items()):
            if any(k.startswith(p) for p in _ae_passthrough_prefixes):
                runtime_env_config["env_vars"][k] = v
        # IB/multi-node NCCL vars baked into this container's shell profile force
        # single-node training onto IB -> nNodes>1 mis-detection -> FSDP broadcast
        # deadlock in ref_init_model (see the NVLink fix in env_vars above).
        # Block them from the passthrough unless the user opts into real
        # multi-node training via AE_ALLOW_IB_ENV=1.
        _nccl_ib_blocklist = {
            "NCCL_IB_HCA", "NCCL_IB_GID_INDEX", "NCCL_IB_SL", "NCCL_IB_TC",
            "NCCL_IB_TIMEOUT", "NCCL_IB_QPS_PER_CONNECTION",
            "NCCL_SOCKET_IFNAME", "NCCL_MIN_NCHANNELS",
        }
        _allow_ib = os.environ.get("AE_ALLOW_IB_ENV", "0") == "1"
        for k, v in os.environ.items():
            if not (k.startswith("EGPO_") or k.startswith("NCCL_") or k.startswith("VLLM_") or k in _passthrough):
                continue
            if k in _nccl_ib_blocklist and not _allow_ib:
                print(f"[ENV] Blocking {k}={v} (single-node IB guard; set AE_ALLOW_IB_ENV=1 to allow)")
                continue
            runtime_env_config["env_vars"][k] = v
            print(f"[ENV] Propagating {k}={v} to Ray workers")

        try:
            ray.init(
                address=ray_address, 
                runtime_env=runtime_env_config,
                include_dashboard=False,
                ignore_reinit_error=True,
                num_cpus=ray_num_cpus 
            )
            logger.info("Ray initialized successfully")
            
        except Exception as e:
            print(f"️ [DEBUG] Failed to init Ray with address={ray_address}: {e}")
            logger.info("Fallback: Trying to init generic local Ray...")
            ray.init(
                num_cpus=ray_num_cpus,
                runtime_env=runtime_env_config,
                ignore_reinit_error=True
            )

    max_model_len: int = config.actor_rollout_ref.rollout.max_model_len
    assert config.data.max_prompt_length + config.data.max_response_length <= max_model_len, \
        f"max_prompt_length {config.data.max_prompt_length} + max_response_length {config.data.max_response_length} should be <= max_model_len {max_model_len}"

    runner = TaskRunner.remote()
    ray.get(runner.run.remote(config))


@ray.remote
class TaskRunner:



    def run(self, config):
        from pprint import pprint
        from omegaconf import OmegaConf
        from verl.utils.fs import copy_to_local

        seed = config.get("seed", 42)
        seed_everything(seed)

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        local_path = copy_to_local(config.actor_rollout_ref.model.path, use_shm=config.actor_rollout_ref.model.get('use_shm', False))

        from verl.utils import hf_processor, hf_tokenizer
        trust_remote_code = config.data.get("trust_remote_code", False)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, use_fast=True)

        if config.actor_rollout_ref.rollout.name in ["vllm"]:
            from verl.utils.vllm_utils import is_version_ge
            if config.actor_rollout_ref.model.get('lora_rank', 0) > 0:
                if not is_version_ge(pkg='vllm', minver='0.7.3'):
                    raise NotImplementedError("PPO LoRA is not supported before vllm 0.7.3")

        if config.actor_rollout_ref.actor.strategy in ["fsdp", "fsdp2"]:
            assert config.critic.strategy in ["fsdp", "fsdp2"]
            from verl.single_controller.ray import RayWorkerGroup
            from verl.workers.fsdp_workers import CriticWorker
            
            from anytool_agent.module.exp_manager.het_fsdp_worker import HETAsyncActorRolloutRefWorker, HETActorRolloutRefWorker
            
            actor_rollout_cls = HETAsyncActorRolloutRefWorker if config.actor_rollout_ref.rollout.mode == "async" else HETActorRolloutRefWorker
            ray_worker_group_cls = RayWorkerGroup

        elif config.actor_rollout_ref.actor.strategy == "megatron":
            assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
            from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
            from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker

            actor_rollout_cls = ActorRolloutRefWorker
            ray_worker_group_cls = NVMegatronRayWorkerGroup
        else:
            raise NotImplementedError

        from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

        role_worker_mapping = {
            Role.ActorRollout: ray.remote(actor_rollout_cls), 
            Role.Critic: ray.remote(CriticWorker),            
        }

        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }
        mapping = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
        }

        if config.reward_model.enable:
            if config.reward_model.strategy in ["fsdp", "fsdp2"]:
                from verl.workers.fsdp_workers import RewardModelWorker
            elif config.reward_model.strategy == "megatron":
                from verl.workers.megatron_workers import RewardModelWorker
            else:
                raise NotImplementedError
            role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
            mapping[Role.RewardModel] = global_pool_id

        if config.algorithm.use_kl_in_reward or config.actor_rollout_ref.actor.use_kl_loss:
            from verl.workers.fsdp_workers import ActorRolloutRefWorker as DefaultActorRolloutRefWorker
            role_worker_mapping[Role.RefPolicy] = ray.remote(DefaultActorRolloutRefWorker)
            mapping[Role.RefPolicy] = global_pool_id

        reward_fn = load_reward_manager(config, tokenizer, num_examine=0, **config.reward_model.get("reward_kwargs", {}))
        val_reward_fn = load_reward_manager(config, tokenizer, num_examine=1, **config.reward_model.get("reward_kwargs", {}))
        
        resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
        from verl.utils.dataset.rl_dataset import collate_fn

        llm_client = dashscope_from_task_manager(config.task_manager)
        
        _filter_synthetic = config.task_manager.mixture.get("filter_synthetic", True)
        _base_mixture = UnifiedMixtureStrategy(
            use_original=config.task_manager.mixture.use_original_tasks,
            synthetic_ratio=config.task_manager.mixture.synthetic_data_ratio,
            shuffle=config.task_manager.mixture.shuffle,
            filter_synthetic=_filter_synthetic,
            seed=seed,
        )
        _curriculum_cfg = config.algorithm.get("curriculum", {})
        if _curriculum_cfg.get("enable", False):
            estimated_total_steps = config.trainer.total_epochs * 100

            try:
                if hasattr(config.task_manager, 'estimated_dataset_size'):
                    estimated_dataset_size = config.task_manager.estimated_dataset_size
                else:
                    estimated_dataset_size = 1000

                estimated_total_steps = (estimated_dataset_size // config.data.train_batch_size) * config.trainer.total_epochs
            except:
                estimated_total_steps = config.trainer.total_epochs * 100

            _mixture_strategy = CurriculumMixtureStrategy(
                base_strategy=_base_mixture,
                total_steps=estimated_total_steps,
                max_cross_ratio=_curriculum_cfg.get("max_cross_ratio", 1.0),
                shuffle=config.task_manager.mixture.shuffle,
            )
            print(f"[Main] Curriculum learning enabled: max_cross_ratio={_curriculum_cfg.get('max_cross_ratio', 1.0)}, estimated_total_steps={estimated_total_steps}")
        else:
            _mixture_strategy = _base_mixture

        train_task_manager = TaskManager(
            config=config,
            exploration_strategy=config.task_manager.strategy,
            env_profile=load_task_manager_env_profile(config),
            exploration_strategy_args=config.task_manager.strategy_args,
            llm_client=llm_client,
            old_retrival=NaiveTaskObjectiveRetrieval(),
            mixture_strategy=_mixture_strategy,
            reward_config=config.task_manager.grader,
            tokenizer=tokenizer,
            env_service_url=config.env_service.env_url,
            num_explore_threads=config.task_manager.num_explore_threads,
            n=config.task_manager.n,
        )

        val_grader_config = dict(config.task_manager.grader)
        # Respect configured grader for val (vanilla env grader must not be swapped to
        # api_process_env_judge, which couples outcome to process-reward bookkeeping).

        val_task_manager = TaskManager(
            config=config,
            exploration_strategy=config.task_manager.strategy,
            env_profile=load_task_manager_env_profile(config),
            exploration_strategy_args=config.task_manager.strategy_args,
            llm_client=llm_client,
            old_retrival=NaiveTaskObjectiveRetrieval(),
            mixture_strategy=OriginalOnlyStrategy(),
            reward_config=val_grader_config,
            tokenizer=tokenizer,
            env_service_url=config.env_service.env_url,
            num_explore_threads=config.task_manager.num_explore_threads,
            n=config.task_manager.n,
        )

        hindsight_manager = None
        attribution_cfg = config.get("attribution_driven_credit_assignment", {})
        if attribution_cfg.get("enable_hindsight", False):
            print("[Main] Initializing HindsightManager for AnyToolAgent...")
            try:
                from anytool_agent.module.task_manager.filters.llm_filter import LlmFilter
                save_path = attribution_cfg.get("hindsight_save_path", "tasks_explored/hindsight_supplement.jsonl")

                llm_filter = None
                if attribution_cfg.get("hindsight_use_llm_filter", False):
                    try:
                        llm_filter = LlmFilter(
                            env_url=config.env_service.env_url,
                            llm_client=llm_client,
                            num_threads=min(4, config.task_manager.get("num_explore_threads", 4)),
                            tokenizer=tokenizer,
                            config={**config.task_manager.get("strategy_args", {}), **config.task_manager.get("exploration_strategy_args", {})},
                        )
                        print("[Main] LlmFilter initialized for Hindsight quality verification.")
                    except Exception as e:
                        print(f"[Warning] Failed to init LlmFilter for Hindsight: {e}. Using lightweight validator.")

                hindsight_manager = HindsightManager(
                    llm_client=llm_client,
                    tokenizer=tokenizer,
                    save_path=save_path,
                    num_threads=config.task_manager.get("num_explore_threads", 4),
                    llm_filter=llm_filter,
                )
            except Exception as e:
                print(f"[Warning] Failed to initialize HindsightManager in main_ppo: {e}")

        trainer = AnyToolAgentRayPPOTrainer(
            config=config,
            tokenizer=tokenizer,
            processor=processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
            ray_worker_group_cls=ray_worker_group_cls,
            reward_fn=reward_fn,
            val_reward_fn=val_reward_fn,
            train_task_manager=train_task_manager,
            val_task_manager=val_task_manager,
            collate_fn=collate_fn,
            device_name=config.trainer.device,
            hindsight_manager=hindsight_manager,
        )

        if config.get("debug_log", False):
            print(" Debug logging enabled")

        if not config.task_manager.get("generate_task_only", False):
            trainer.init_workers()
        trainer.fit()


def create_rl_dataset(data_paths, data_config, tokenizer, processor):



    from torch.utils.data import Dataset
    from verl.utils.dataset.rl_dataset import RLHFDataset

    if "custom_cls" in data_config and data_config.custom_cls.get("path", None) is not None:
        from verl.utils.import_utils import load_extern_type
        dataset_cls = load_extern_type(data_config.custom_cls.path, data_config.custom_cls.name)
        if not issubclass(dataset_cls, Dataset):
            raise TypeError(f"The custom dataset class '{data_config.custom_cls.name}' from '{data_config.custom_cls.path}' must inherit from torch.utils.data.Dataset")
    else:
        dataset_cls = RLHFDataset
    print(f"Using dataset class: {dataset_cls.__name__}")

    dataset = dataset_cls(
        data_files=data_paths,
        tokenizer=tokenizer,
        processor=processor,
        config=data_config,
    )

    return dataset

if __name__ == "__main__":
    main()