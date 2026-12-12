# Modified for this distribution: reduced documentation and English text.
# Copyright 2025 Meituan Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import collections
import logging
import os
import time
from pprint import pformat

import numpy as np
import ray
import torch
from omegaconf import DictConfig, open_dict

from verl.experimental.agent_loop.agent_loop import AgentLoopManager
from verl.experimental.fully_async_policy.detach_utils import (
    RolloutSample,
    prepare_single_generation_data,
    safe_create_task,
)
from verl.experimental.fully_async_policy.message_queue import MessageQueueClient
from verl.experimental.separation.ray_trainer import SeparateRayPPOTrainer
from verl.protocol import DataProto
from verl.single_controller.ray import RayResourcePool, RayWorkerGroup, ResourcePoolManager
from verl.trainer.ppo.utils import (
    create_rl_dataset,
    create_rl_sampler,
    need_reward_model,
)
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.profiler import marked_timer
from verl.utils.skip import SkipManager
from verl.utils.tracking import ValidationGenerationsLogger
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient, LLMServerManager
from verl.workers.rollout.replica import RolloutReplica
from verl.workers.rollout.utils import update_prometheus_config

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

class FullyAsyncLLMServerManager(LLMServerManager):

    def __init__(
        self,
        config: DictConfig,
        worker_group: RayWorkerGroup = None,
        rollout_resource_pool: RayResourcePool = None,
    ):
        super().__init__(config, worker_group, rollout_resource_pool)

        self.hybrid_replicas: dict[str, RolloutReplica] = {}

        self.alive_replicas: dict[str, RolloutReplica] = {}

        self.alive_addresses: dict[str, str] = {}

        self.prometheus_server_addresses = []

        self.last_hybrid_add_time: float = 0.0
        self.last_hybrid_remove_time: float = 0.0

    async def _initialize_llm_servers(self, start_rank: int = 0):

        num_hybrid = 0
        if self.worker_group is not None:
            await super()._initialize_llm_servers(start_rank=0)
            num_hybrid = len(self.rollout_replicas)

            for i, replica in enumerate(self.rollout_replicas):
                resource_id = f"hybrid_{i}"
                self.hybrid_replicas[resource_id] = replica
                print(
                    f"[FullyAsyncAgentLoopManager] Hybrid replica '{resource_id}' "
                    f"(rank={i}) initialised at {replica._server_address} "
                )
            self.prometheus_server_addresses.extend(self.server_addresses)
            print(f"AgentLoopManager Hybrid: {self.server_addresses}")

            self.rollout_replicas = []
            self.server_handles = []
            self.server_addresses = []

        standalone_gmu = self.rollout_config.get("standalone_gpu_memory_utilization", None)
        original_gmu = self.rollout_config.get("gpu_memory_utilization", None)
        saved_worker_group = self.worker_group
        self.worker_group = None
        try:
            if standalone_gmu is not None and original_gmu is not None:
                with open_dict(self.rollout_config):
                    self.rollout_config.gpu_memory_utilization = standalone_gmu
            await super()._initialize_llm_servers(start_rank=num_hybrid)
        finally:

            if standalone_gmu is not None and original_gmu is not None:
                with open_dict(self.rollout_config):
                    self.rollout_config.gpu_memory_utilization = original_gmu
            self.worker_group = saved_worker_group

        if self.rollout_config.prometheus.enable:
            if self.rollout_config.disable_log_stats:
                raise ValueError("PROMETHEUS needs disable_log_stats==False, but it is currently True.")
            all_addresses = self.prometheus_server_addresses + self.server_addresses
            update_prometheus_config(self.rollout_config.prometheus, all_addresses, self.rollout_config.name)

        print(
            f"[FullyAsyncLLMServerManager] Created: "
            f"{len(self.rollout_replicas)} standalone replicas (rank {num_hybrid}+), "
            f"{num_hybrid} hybrid replicas registered (sleeping, rank 0-{num_hybrid - 1})"
        )

    async def add_replicas(self, resource_ids: list[str]) -> int:

        servers_to_add: dict[str, ray.actor.ActorHandle] = {}
        valid_resource_ids: list[str] = []
        for rid in resource_ids:
            if rid in self.alive_replicas:
                logger.warning("[FullyAsyncLLMServerManager] Replica '%s' already active, skipping", rid)
                continue
            replica = self.hybrid_replicas.get(rid)
            if replica is None:
                logger.error(
                    "[FullyAsyncLLMServerManager] Replica '%s' is not registered, skipping",
                    rid,
                )
                continue
            servers_to_add[replica._server_address] = replica._server_handle
            valid_resource_ids.append(rid)

        if not servers_to_add:
            return 0

        try:

            await self.global_load_balancer.add_servers.remote(servers=servers_to_add)

            for rid in valid_resource_ids:
                replica = self.hybrid_replicas[rid]
                server_address = replica._server_address
                server_handle = replica._server_handle
                if server_address not in self.server_addresses:
                    self.server_handles.append(server_handle)
                    self.server_addresses.append(server_address)
                if replica not in self.rollout_replicas:
                    self.rollout_replicas.append(replica)
                self.alive_replicas[rid] = replica
                self.alive_addresses[rid] = server_address

            self.last_hybrid_add_time = time.time()

            print(
                f"[FullyAsyncLLMServerManager] added {len(valid_resource_ids)} replicas: {valid_resource_ids}. "
                f"Active hybrid replicas ({len(self.alive_replicas)}): {list(self.alive_replicas.keys())}"
            )
            return len(valid_resource_ids)

        except Exception as e:
            logger.error("[FullyAsyncLLMServerManager] Failed to batch activate replicas: %s", e)
            return 0

    async def remove_replicas(self, resource_ids: list[str]) -> int:

        server_ids_to_remove: list[str] = []
        valid_resource_ids: list[str] = []
        for rid in resource_ids:
            if rid not in self.alive_replicas:
                logger.warning("[FullyAsyncLLMServerManager] Replica '%s' not active, skipping", rid)
                continue
            server_ids_to_remove.append(self.alive_addresses[rid])
            valid_resource_ids.append(rid)

        if not server_ids_to_remove:
            return 0

        try:

            await self.global_load_balancer.remove_servers.remote(server_ids=server_ids_to_remove)

            for rid in valid_resource_ids:
                server_address = self.alive_addresses[rid]
                replica = self.alive_replicas[rid]
                if server_address in self.server_addresses:
                    idx = self.server_addresses.index(server_address)
                    self.server_addresses.pop(idx)
                    self.server_handles.pop(idx)
                if replica in self.rollout_replicas:
                    self.rollout_replicas.remove(replica)
                self.alive_replicas.pop(rid)
                self.alive_addresses.pop(rid)

            self.last_hybrid_remove_time = time.time()

            print(
                f"[FullyAsyncLLMServerManager] removed {len(valid_resource_ids)} replicas: {valid_resource_ids}. "
                f"Remaining hybrid replicas ({len(self.alive_replicas)}): {list(self.alive_replicas.keys())}"
            )
            return len(valid_resource_ids)

        except Exception as e:
            logger.error("[FullyAsyncLLMServerManager] Failed to batch remove replicas: %s", e)
            return 0

    def get_num_hybrid_replicas(self) -> int:

        return len(self.alive_replicas)

    def get_hybrid_replicas_info(self) -> list[dict]:

        return [{"resource_id": rid, "server_address": addr} for rid, addr in self.alive_addresses.items()]

    def get_hybrid_statistics(self) -> dict:

        return {
            "hybrid/num_hybrid_replicas": len(self.alive_replicas),
            "hybrid/last_add_time": self.last_hybrid_add_time,
            "hybrid/last_remove_time": self.last_hybrid_remove_time,
        }

    def get_active_server_count(self) -> int:

        return len(self.rollout_replicas) + len(self.alive_replicas)

    def get_standalone_replicas(self) -> list:

        return self.rollout_replicas

    def get_client(self, client_cls=FullyAsyncLLMServerClient, **kwargs) -> LLMServerClient:

        only_hybrid = len(self.rollout_replicas) == 0
        return super().get_client(client_cls=client_cls, only_hybrid=only_hybrid, **kwargs)

class FullyAsyncAgentLoopManager(AgentLoopManager):
    @SkipManager.annotate(role="async_rollout")
    async def generate_sequences_single(self, prompts: DataProto) -> DataProto:

        worker = self._select_best_worker()
        output_future = worker.generate_sequences.remote(prompts)
        return await asyncio.wrap_future(output_future.future())

    def _select_best_worker(self):

        if not hasattr(self, "_worker_index"):
            self._worker_index = 0

        worker = self.agent_loop_workers[self._worker_index]
        self._worker_index = (self._worker_index + 1) % len(self.agent_loop_workers)
        return worker

@ray.remote(num_cpus=10, max_concurrency=100)
class FullyAsyncRollouter(SeparateRayPPOTrainer):

    def __init__(
        self,
        config,
        tokenizer,
        processor=None,
        device_name=None,
    ):

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine

        assert not self.hybrid_engine
        assert self.config.data.train_batch_size == 0, "train_batch_size must be zero"
        assert self.config.data.gen_batch_size == 1, "gen_batch_size must be one"
        assert self.config.async_training.staleness_threshold >= 0, "staleness_threshold must larger than 0"
        assert self.config.async_training.trigger_parameter_sync_step >= 1, (
            "trigger_parameter_sync_step must larger or equal than 1"
        )

        self.use_reference_policy = False

        self.use_rm = need_reward_model(self.config)
        if self.use_rm:
            assert self.config.reward.reward_model.enable_resource_pool, (
                "GenRM/DisRM in fully async mode requires standalone mode (enable_resource_pool=True). "
                "Colocate mode is not supported because async rollout never pauses."
            )

        self.use_critic = False
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        self.ref_in_actor = False
        self.kl_ctrl_in_reward = False

        self.use_prefix_grouper = self.config.actor_rollout_ref.actor.get("use_prefix_grouper", False)

        self._init_dump_executor()

        print("[FullyAsyncRollouter] Creating datasets...")
        from verl.utils.dataset.rl_dataset import collate_fn

        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            max_samples=config.data.get("train_max_samples", -1),
        )
        val_dataset = create_rl_dataset(
            config.data.val_files,
            config.data,
            tokenizer,
            processor,
            max_samples=config.data.get("val_max_samples", -1),
        )
        train_sampler = create_rl_sampler(config.data, train_dataset)

        self._validate_config()
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

        self.total_rollout_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        if self.config.rollout.total_rollout_steps is not None:
            self.total_rollout_steps = min(self.config.rollout.total_rollout_steps, self.total_rollout_steps)
        print(f"[FullyAsyncRollouter] Total rollout steps: {self.total_rollout_steps}")
        self.total_train_steps = None

        self.message_queue_client = None

        self.async_rollout_manager = None

        self._hybrid_worker_group = None

        self.staleness_threshold: float = config.async_training.get("staleness_threshold", 1)

        self.require_batches = config.async_training.require_batches
        self.required_samples = config.actor_rollout_ref.actor.ppo_mini_batch_size * self.require_batches
        self.concurrent_samples_per_replica: int = config.async_training.get("concurrent_samples_per_replica", 16)
        self.max_required_samples = None
        self.max_concurrent_samples = None

        self.max_queue_size = None

        self.total_generated_samples = 0
        self.staleness_samples = 0
        self.dropped_stale_samples = 0
        self.processed_sample_count = 0

        self._step_generated_samples: int = 0

        self._STEP_HISTORY_SIZE: int = 10
        self._step_samples_history: collections.deque = collections.deque(maxlen=self._STEP_HISTORY_SIZE)

        self._completed_steps: int = 1

        self.global_steps = 1
        self.idle_start_time = time.time()
        self.step_start_time = time.time()

        self.paused = False
        self.running = True

        self.dataloader_lock = asyncio.Lock()

        self.pending_queue = asyncio.Queue(maxsize=128)
        self.active_tasks = set()

        self._active_count_history: list[tuple[float, int, int]] = [(time.time(), 0, 0)]

    def _init_async_objects(self):

        self.lock = asyncio.Lock()

        self._resume_event = asyncio.Event()
        self._resume_event.set()

    async def set_message_queue_client(self, message_queue_client: MessageQueueClient):

        async with self.lock:
            self.message_queue_client = message_queue_client

    async def set_max_required_samples(self):
        async with self.lock:
            self.max_required_samples = int(
                self.required_samples
                * (self.staleness_threshold + 1)
                * self.config.async_training.trigger_parameter_sync_step
            )
            self.total_train_steps = int(
                self.total_rollout_steps
                / (self.required_samples * self.config.async_training.trigger_parameter_sync_step)
            )

            self.max_concurrent_samples = (
                self.llm_server_manager.get_active_server_count() * self.concurrent_samples_per_replica
            )
            self.max_concurrent_samples = min(self.max_concurrent_samples, self.max_required_samples)
            self.max_queue_size = self.max_required_samples

            print(
                f"[FullyAsyncRollouter] required_samples : {self.required_samples} "
                f"max_required_samples: {self.max_required_samples} "
                f"max_queue_size: {self.max_queue_size} "
                f"total_train_steps: {self.total_train_steps} "
                f"total_rollout_steps: {self.total_rollout_steps} "
                f"max_concurrent_samples: {self.max_concurrent_samples} "
            )

            if len(self._active_count_history) == 1:
                t0, active0, _capacity0 = self._active_count_history[0]
                self._active_count_history[0] = (t0, active0, self.max_concurrent_samples)

    def get_replicas(self):

        return self.llm_server_manager.get_replicas()

    def get_max_queue_size(self):
        return self.max_queue_size

    def get_total_train_steps(self):
        return self.total_train_steps

    def _compute_rollout_resource_utilization(self) -> float:

        current_max_concurrent = self.max_concurrent_samples if self.max_concurrent_samples is not None else 0
        self._active_count_history.append((time.time(), len(self.active_tasks), current_max_concurrent))

        print(
            f"[FullyAsyncRollouter][RolloutResourceUtilization] raw active_count_history "
            f"(timestamp, active_count, max_concurrent): {self._active_count_history}"
        )

        numerator = 0.0
        denominator = 0.0
        for (t_k, active_k, capacity_k), (t_k1, _active_k1, _capacity_k1) in zip(
            self._active_count_history, self._active_count_history[1:], strict=False
        ):
            dt = t_k1 - t_k
            if dt <= 0 or capacity_k <= 0:
                continue
            u_k = min(1.0, active_k / capacity_k)
            numerator += dt * capacity_k * u_k
            denominator += dt * capacity_k

        utilization = numerator / denominator if denominator > 0 else 0.0

        self._active_count_history = [(time.time(), len(self.active_tasks), current_max_concurrent)]

        return utilization

    async def reset_staleness(self):

        async with self.lock:
            self.paused = False

            self._resume_event.set()

            self.staleness_samples = len(self.active_tasks) + await self.message_queue_client.get_queue_size()
            timing_raw = {}
            rollout_version_time = max(time.time() - self.step_start_time, 1e-6)
            if self.idle_start_time > self.step_start_time:
                rollout_active_time = self.idle_start_time - self.step_start_time
                idle_ratio = 1 - rollout_active_time / rollout_version_time
            else:
                rollout_active_time = rollout_version_time
                idle_ratio = 0
            timing_raw["fully_async/rollouter/active_time"] = rollout_active_time
            timing_raw["fully_async/rollouter/version_time"] = rollout_version_time
            timing_raw["fully_async/rollouter/idle_ratio"] = idle_ratio

            if self._step_generated_samples > 0:
                self._completed_steps += 1
                self._step_samples_history.append((self._completed_steps, self._step_generated_samples))
            timing_raw["fully_async/rollouter/step_generated_samples"] = self._step_generated_samples

            self._step_generated_samples = 0

            timing_raw["dynamic_resource/rollout_resource_utilization"] = self._compute_rollout_resource_utilization()

            print(
                f"[FullyAsyncRollouter][Public][reset_staleness] "
                f"reset staleness_samples to: {self.staleness_samples} "
                f"idle_ratio: {timing_raw['fully_async/rollouter/idle_ratio']:.4f} "
                f"step_generated_samples(this_step): {timing_raw['fully_async/rollouter/step_generated_samples']} "
                f"rollout_resource_utilization: "
                f"{timing_raw['dynamic_resource/rollout_resource_utilization']:.4f} "
                f"recent_history(last {self._STEP_HISTORY_SIZE} steps): {list(self._step_samples_history)}"
            )
            self.step_start_time = time.time()

        return timing_raw

    async def _start_profiling(self):

        await self.llm_server_manager.start_profile()

    async def _stop_profiling(self):

        await self.llm_server_manager.stop_profile()

    def do_validate(self):

        timing_raw = {}
        with marked_timer("rollouter/validate_time", timing_raw, color="green"):
            val_metrics: dict = self._validate()
        return timing_raw | val_metrics

    async def save_checkpoint(self, local_global_step_folder: str):

        from verl.utils.fs import local_mkdir_safe

        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        async with self.dataloader_lock:
            dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)
        print(f"[FullyAsyncRollouter] Saved dataloader checkpoint to {dataloader_local_path}")

    def load_checkpoint(self):

        if self.config.trainer.resume_mode == "disable":
            print("[FullyAsyncRollouter] Resume mode is disabled, starting from scratch")
            return 0

        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("[FullyAsyncRollouter] Load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)

            global_step_folder = find_latest_ckpt_path(checkpoint_folder)

        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("[FullyAsyncRollouter] Training from scratch (no checkpoint found)")
                return 0
        elif self.config.trainer.resume_mode == "resume_path":
            assert isinstance(self.config.trainer.resume_from_path, str), (
                "[FullyAsyncRollouter] resume_from_path must be str type"
            )
            assert "global_step_" in self.config.trainer.resume_from_path, (
                "[FullyAsyncRollouter] resume_from_path must specify the global_steps"
            )
            global_step_folder = self.config.trainer.resume_from_path
            if not os.path.isabs(global_step_folder):
                working_dir = os.getcwd()
                global_step_folder = os.path.join(working_dir, global_step_folder)
        else:
            raise ValueError(f"[FullyAsyncRollouter] Unknown resume_mode: {self.config.trainer.resume_mode}")

        print(f"[FullyAsyncRollouter] Loading checkpoint from: {global_step_folder}")

        trainer_global_steps = int(global_step_folder.split("global_step_")[-1])
        self.global_steps = (
            trainer_global_steps * self.required_samples * self.config.async_training.trigger_parameter_sync_step + 1
        )
        print(f"[FullyAsyncRollouter] Setting global_steps to {self.global_steps}")

        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
            print(f"[FullyAsyncRollouter] Loaded dataloader state from {dataloader_local_path}")
        else:
            print(
                f"[FullyAsyncRollouter] Warning: No dataloader state found at {dataloader_local_path}, "
                f"will start from scratch"
            )

    def _validate_config(self):

        if not hasattr(self.config, "async_training"):
            raise ValueError("[FullyAsyncRollouter] Missing async_training configuration")
        assert self.config.actor_rollout_ref.rollout.calculate_log_probs, "must rollout calculate log_probs"

    async def init_workers(self):

        self._init_async_objects()
        self._create_worker_classes()
        await self._create_reward_loop_manager()
        await self._create_teacher_model_manager()
        await self._init_async_rollout_manager()
        SkipManager.init(self.config)

    async def _create_reward_loop_manager(self):

        import asyncio

        from verl.experimental.reward_loop import RewardLoopManager

        loop = asyncio.get_running_loop()
        self.reward_loop_manager = await loop.run_in_executor(
            None,
            lambda: RewardLoopManager(config=self.config, rm_resource_pool=None),
        )

    async def _create_teacher_model_manager(self):

        from verl.trainer.distillation.losses import is_distillation_enabled
        from verl.trainer.ppo.utils import Role

        self.teacher_model_manager = None
        if is_distillation_enabled(self.config.get("distillation")):
            from verl.experimental.teacher_loop import MultiTeacherModelManager

            resource_pool_spec = {}
            mapping = {}
            distillation_cfg = self.config.get("distillation", {})
            n_gpus = distillation_cfg.get("n_gpus_per_node", 0)
            nnodes = distillation_cfg.get("nnodes", 1)
            assert n_gpus > 0, "distillation.n_gpus_per_node must be greater than 0 for TeacherModel"
            teacher_pool = [n_gpus] * nnodes
            resource_pool_spec["teacher_pool"] = teacher_pool
            mapping[Role.TeacherModel] = "teacher_pool"

            resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
            resource_pool_manager.create_resource_pool()
            teacher_resource_pool = resource_pool_manager.get_resource_pool(Role.TeacherModel)

            loop = asyncio.get_running_loop()
            self.teacher_model_manager = await loop.run_in_executor(
                None,
                lambda: MultiTeacherModelManager(config=self.config, resource_pool=teacher_resource_pool),
            )

    def _create_actor_rollout_classes(self):

        pass

    def _create_reward_model_class(self):

        pass

    def _create_continuous_iterator(self):

        for epoch in range(self.config.trainer.total_epochs):
            iterator = iter(self.train_dataloader)
            for batch_dict in iterator:
                yield epoch, batch_dict

    async def _init_async_rollout_manager(self):

        enable_agent_reward_loop = not self.use_rm or self.config.reward.reward_model.enable_resource_pool

        reward_loop_worker_handles = self.reward_loop_manager.reward_loop_workers if enable_agent_reward_loop else None

        assert self.config.actor_rollout_ref.rollout.mode == "async"

        self.async_rollout_mode = True

        self.llm_server_manager = await FullyAsyncLLMServerManager.create(
            config=self.config,
            worker_group=self.get_hybrid_worker_group(),
        )
        self.async_rollout_manager = await FullyAsyncAgentLoopManager.create(
            config=self.config,
            llm_client=self.llm_server_manager.get_client(client_cls=FullyAsyncLLMServerClient),
            reward_loop_worker_handles=reward_loop_worker_handles,
            teacher_client=self.teacher_model_manager.get_client() if self.teacher_model_manager else None,
        )

    async def _feed_samples(self):
        continuous_iterator = self._create_continuous_iterator()

        for epoch, batch_dict in continuous_iterator:

            full_batch = prepare_single_generation_data(batch_dict, self.config)

            sample_id = f"sample_{epoch}_{self.global_steps}"

            rollout_sample = RolloutSample(
                full_batch=full_batch,
                sample_id=sample_id,
                epoch=epoch,
                rollout_status={},
            )

            await self.pending_queue.put(rollout_sample)

            if self.global_steps >= self.total_rollout_steps:
                print(
                    f"[FullyAsyncRollouter][Feed] "
                    f"Maximum count has been reached, stop adding new samples: "
                    f"{self.global_steps} >= {self.total_rollout_steps}"
                )
                break

            self.global_steps += 1

        await self.pending_queue.put(None)
        print(f"[FullyAsyncRollouter][Feed] Sample addition is complete, {self.global_steps} samples have been added")

    def _record_active_count(self):

        max_concurrent = self.max_concurrent_samples if self.max_concurrent_samples is not None else 0
        self._active_count_history.append((time.time(), len(self.active_tasks), max_concurrent))

    async def _processor_worker(self):

        while True:
            if self.paused or await self._should_pause_generation():
                print(
                    "[FullyAsyncRollouter][Processor] Received pause signal, waiting for remaining tasks to return..."
                )
                async with self.lock:
                    self.paused = True
                    self._resume_event.clear()

                resume_future = asyncio.ensure_future(self._resume_event.wait())
                try:

                    while self.active_tasks and not resume_future.done():
                        wait_set = set(self.active_tasks) | {resume_future}
                        done, _pending = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)
                        actual_done = done - {resume_future}
                        if actual_done:
                            async with self.lock:
                                for task in actual_done:
                                    self.active_tasks.discard(task)
                                    await task
                                self._record_active_count()
                        if resume_future in done:
                            print(
                                "[FullyAsyncRollouter][Processor] "
                                "Drain interrupted by resume signal, resuming generation early "
                                f"(active tasks remaining: {len(self.active_tasks)})"
                            )
                            break

                    if not resume_future.done():
                        self.idle_start_time = time.time()
                        await resume_future
                finally:
                    if not resume_future.done():
                        resume_future.cancel()
                        await asyncio.gather(resume_future, return_exceptions=True)
                continue

            rollout_sample = await self.pending_queue.get()
            self.pending_queue.task_done()
            self.staleness_samples += 1

            if rollout_sample is None:
                print(
                    "[FullyAsyncRollouter][Processor] Received end signal, waiting for remaining tasks to complete..."
                )
                while self.active_tasks:
                    async with self.lock:
                        if self.active_tasks:
                            done_tasks, self.active_tasks = await asyncio.wait(
                                self.active_tasks, return_when=asyncio.FIRST_COMPLETED
                            )
                            for task in done_tasks:
                                await task
                            self._record_active_count()
                break

            while len(self.active_tasks) >= self.max_concurrent_samples:
                async with self.lock:
                    if self.active_tasks:
                        done_tasks, self.active_tasks = await asyncio.wait(
                            self.active_tasks, return_when=asyncio.FIRST_COMPLETED
                        )
                        for task in done_tasks:
                            await task
                        self._record_active_count()

            if self.paused:
                await self._resume_event.wait()
            async with self.lock:
                task = safe_create_task(
                    self._process_single_sample_streaming(rollout_sample),
                    name=rollout_sample.sample_id,
                    task_set=self.active_tasks,
                )
                self._record_active_count()

    async def _process_single_sample_streaming(self, rollout_sample: RolloutSample):

        rollout_sample.full_batch.non_tensor_batch["uid"] = np.array(
            [f"uid_{rollout_sample.sample_id}"] * len(rollout_sample.full_batch), dtype=object
        )
        ret = await self.async_rollout_manager.generate_sequences_single(rollout_sample.full_batch)

        rollout_sample.full_batch = ret

        rollout_sample.full_batch.non_tensor_batch["uid"] = np.array(
            [f"uid_{rollout_sample.sample_id}"] * len(rollout_sample.full_batch), dtype=object
        )
        rollout_sample.rollout_status = await self.get_statistics()

        success = await self.message_queue_client.put_sample(
            sample=ray.cloudpickle.dumps(rollout_sample),
        )
        if success:
            self.total_generated_samples += 1
            self._step_generated_samples += 1
        else:
            self.dropped_stale_samples += 1
        self.processed_sample_count += 1

    async def _streaming_generation_main(self):

        if self.async_rollout_manager is None:
            await self._init_async_rollout_manager()

        print(f"[FullyAsyncRollouter] Start streaming mode, maximum concurrent samples: {self.max_concurrent_samples}")

        self.feed_task = safe_create_task(self._feed_samples(), name="feed_task")
        self.processor_task = safe_create_task(self._processor_worker(), name="processor_task")

        try:

            done, pending = await asyncio.wait(
                [self.feed_task, self.processor_task], return_when=asyncio.FIRST_COMPLETED
            )

            for task in done:
                if task.exception():
                    raise task.exception()

            if self.feed_task not in done:
                raise RuntimeError("Processor task exited prematurely")

            print("[FullyAsyncRollouter] Sample feed completed")

            await self.processor_task
            print("[FullyAsyncRollouter] Streaming process completed")

            await self.pending_queue.join()
            print("[FullyAsyncRollouter] pending_queue joined")

        except Exception as e:
            print(f"[FullyAsyncRollouter] Streaming process exception: {e}")
            raise e

        finally:
            if self.feed_task and not self.feed_task.done():
                self.feed_task.cancel()
                await asyncio.gather(self.feed_task, return_exceptions=True)

            if self.processor_task and not self.processor_task.done():
                self.processor_task.cancel()
                await asyncio.gather(self.processor_task, return_exceptions=True)

            self.feed_task = None
            self.processor_task = None

            await self.message_queue_client.put_sample(sample=None)

            async with self.lock:
                self.running = False

    async def fit(self):

        print("[FullyAsyncRollouter] Starting FullyAsyncRollouter...")

        if self.message_queue_client is None:
            raise ValueError("MessageQueue client not set. Call set_message_queue_client() first.")

        async with self.lock:
            self.paused = False
            self.running = True
            self._resume_event.set()

        generation_task = safe_create_task(self._streaming_generation_main(), name="generation_task")
        monitor_task = safe_create_task(self._async_monitor_loop(), name="monitor_task")

        try:

            await asyncio.gather(generation_task, monitor_task, return_exceptions=True)
        except Exception as e:
            print(f"[FullyAsyncRollouter] Asynchronous task execution error: {e}")
        finally:
            if not generation_task.done():
                generation_task.cancel()
            if not monitor_task.done():
                monitor_task.cancel()

            await asyncio.gather(generation_task, monitor_task, return_exceptions=True)

        print("[FullyAsyncRollouter] Rollouter fit completed")

    async def _async_monitor_loop(self):

        last_stats_time = time.time()
        stats_interval = 60.0
        check_interval = 10.0

        while True:
            async with self.lock:
                if not self.running:
                    break
            await asyncio.sleep(check_interval)

            current_time = time.time()
            if current_time - last_stats_time >= stats_interval:
                stats = await self.get_statistics()
                print(f"[FullyAsyncRollouter][MonitorLoop][Statistics] {pformat(stats)}")
                last_stats_time = current_time

            if self.paused and not await self._should_pause_generation():
                async with self.lock:
                    self.paused = False
                    print("[FullyAsyncRollouter][ShouldPause] resume rollouter.")
                    self._resume_event.set()

    async def _should_pause_generation(self) -> bool:

        queue_stats = await self.message_queue_client.get_statistics()
        queue_size = queue_stats["queue_size"]

        if queue_size >= self.max_queue_size:
            if not self.paused:
                print(
                    f"[FullyAsyncRollouter][ShouldPause]  "
                    f"due to full queue: size={queue_size}, max={self.max_queue_size}"
                )
            return True

        if self.staleness_samples >= self.max_required_samples:
            if not self.paused:
                print(
                    "[FullyAsyncRollouter][ShouldPause] "
                    f"due to "
                    f"staleness_samples {self.staleness_samples} >= max_required_samples {self.max_required_samples} "
                )
            return True

        return False

    async def get_statistics(self) -> dict:
        queue_stats = await self.message_queue_client.get_statistics()

        stats = {

            "monitor/active_tasks_size": len(self.active_tasks),
            "monitor/queue/pending_queue_size": self.pending_queue.qsize(),
            "monitor/queue/mq_queue_size": queue_stats["queue_size"],

            "count/total_generated_samples": self.total_generated_samples,
            "count/staleness_samples": self.staleness_samples,
            "count/dropped_stale_samples": self.dropped_stale_samples,

            "static/max_required_samples": self.max_required_samples,
            "static/required_samples": self.required_samples,
            "static/staleness_threshold": self.staleness_threshold,
            "static/max_queue_size": self.max_queue_size,
            "static/max_concurrent_samples": self.max_concurrent_samples,
        }

        return stats

    def set_hybrid_worker_group(self, worker_group: RayWorkerGroup):

        self._hybrid_worker_group = worker_group

    def get_hybrid_worker_group(self):

        return self._hybrid_worker_group

    async def add_replicas(self, resource_ids: list[str]) -> int:
        n = await self.llm_server_manager.add_replicas(resource_ids)
        if n > 0:
            self._update_max_concurrent_samples()
        return n

    async def remove_replicas(self, resource_ids: list[str]) -> int:
        n = await self.llm_server_manager.remove_replicas(resource_ids)
        if n > 0:
            self._update_max_concurrent_samples()
        return n

    async def rebalance_requests(
        self, wait_inflight_timeout_s: float = 30.0, wait_inflight_poll_interval_s: float = 0.2
    ) -> dict:

        result = await self.llm_server_manager.global_load_balancer.clear_sticky_cache.remote()
        print(
            f"[FullyAsyncRollouter] Rebalance step 1/4: sticky cache cleared, "
            f"{result['cleared_entries']} entries, loads={result['server_loads']}"
        )

        active_replicas = self.llm_server_manager.get_replicas()
        if active_replicas:
            await asyncio.gather(*[replica.abort_all_requests() for replica in active_replicas])
            print(f"[FullyAsyncRollouter] Rebalance step 2/4: aborted requests on {len(active_replicas)} replicas")

        deadline = time.time() + wait_inflight_timeout_s
        total_inflight = await self.llm_server_manager.global_load_balancer.get_total_inflight.remote()
        while total_inflight > 0 and time.time() < deadline:
            await asyncio.sleep(wait_inflight_poll_interval_s)
            total_inflight = await self.llm_server_manager.global_load_balancer.get_total_inflight.remote()
        if total_inflight > 0:
            print(
                f"[FullyAsyncRollouter] Rebalance step 3/4: timed out waiting for in-flight requests to "
                f"drain, total_inflight={total_inflight} still outstanding after {wait_inflight_timeout_s}s"
            )
        else:
            print("[FullyAsyncRollouter] Rebalance step 3/4: all in-flight requests drained to 0")

        if active_replicas:
            await asyncio.gather(*[replica.resume_generation() for replica in active_replicas])
            print(f"[FullyAsyncRollouter] Rebalance step 4/4: resumed generation on {len(active_replicas)} replicas")

        return result

    def _update_max_concurrent_samples(self):

        if self.max_required_samples is None:
            return
        new_val = len(self.llm_server_manager.get_replicas()) * self.concurrent_samples_per_replica
        new_val = min(new_val, self.max_required_samples)
        print(
            f"[FullyAsyncRollouter] max_concurrent_samples updated: "
            f"{self.max_concurrent_samples} -> {new_val} "
            f"(active_replicas={len(self.llm_server_manager.get_replicas())})"
        )
        self.max_concurrent_samples = new_val
        self._record_active_count()

    def get_hybrid_replica(self, resource_id: str):

        return self.llm_server_manager.hybrid_replicas.get(resource_id)

    def get_all_hybrid_replicas(self) -> dict:

        return dict(self.llm_server_manager.hybrid_replicas)

    async def get_hybrid_statistics(self) -> dict:

        base_stats = await self.get_statistics()
        hybrid_stats = self.llm_server_manager.get_hybrid_statistics()
        return {**base_stats, **hybrid_stats}

    def get_num_active_replicas(self) -> int:

        return self.llm_server_manager.get_active_server_count()

    def get_standalone_replicas(self) -> list:

        return self.llm_server_manager.get_standalone_replicas()

    def get_hybrid_replicas_info(self) -> list[dict]:

        return self.llm_server_manager.get_hybrid_replicas_info()

    def get_total_produced_samples(self) -> int:

        return self.total_generated_samples

    def get_completed_steps(self) -> int:

        return self._completed_steps

    async def get_sample_collection_ratio(self) -> float:

        queue_size = await self.message_queue_client.get_queue_size()
        ratio = queue_size / self.required_samples
        print(
            f"[FullyAsyncRollouter] get_sample_collection_ratio: "
            f"queue_size={queue_size}, required_samples={self.required_samples}, ratio={ratio:.4f}",
            flush=True,
        )
        return ratio

    async def wait_for_enough_samples(
        self,
        required_count: int,
        poll_interval: float = 1.0,
        timeout: float | None = None,
    ) -> int:

        start_time = time.time()
        while True:
            queue_size = await self.message_queue_client.get_queue_size()
            if queue_size >= required_count:
                print(
                    f"[FullyAsyncRollouter] wait_for_enough_samples: "
                    f"queue_size={queue_size} >= required={required_count}, done. "
                    f"waited={time.time() - start_time:.2f}s",
                    flush=True,
                )
                return queue_size

            if timeout is not None and (time.time() - start_time) >= timeout:
                raise TimeoutError(
                    f"Timed out waiting for {required_count} samples in queue (current={queue_size}, waited={timeout}s)"
                )

            await asyncio.sleep(poll_interval)
