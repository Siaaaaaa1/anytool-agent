# Modified for this distribution: reduced documentation and English text.
# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
import logging
import os
import time
from dataclasses import dataclass
from typing import AsyncGenerator, Generator
from unittest.mock import patch

with patch("importlib.metadata.distributions", return_value=[]):
    import cupy as cp

import ray
import ray.util.collective as collective
import torch
import zmq

from verl.checkpoint_engine.base import (
    CheckpointEngine,
    CheckpointEngineRegistry,
    TensorMeta,
    merge_weight_chunks,
    split_weight_chunks,
)
from verl.utils.net_utils import get_free_port, is_valid_ipv6_address

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

@dataclass
class MasterMetadata:

    zmq_ip: str
    zmq_port: int
    multi_sender: bool

@dataclass
class WorkerMetadata:

    node_id: str
    master: MasterMetadata | None = None

class BroadcastOperation:

    def __init__(
        self,
        rank: int,
        group_name: str,
        bucket: cp.ndarray | torch.Tensor,
        metadata: dict[str, TensorMeta],
        socket: zmq.Socket,
        topic: str,
    ) -> None:
        self.rank = rank
        self.group_name = group_name
        self.bucket = bucket
        self.metadata = metadata
        self.socket = socket
        self.topic = topic

        loop = asyncio.get_running_loop()
        self._task = loop.run_in_executor(None, self._run)

    def _run(self):

        if self.rank == 0:
            self.socket.send_string(self.topic, flags=zmq.SNDMORE)
            self.socket.send_pyobj(self.metadata)
        else:
            self.socket.recv_string()
            self.metadata = self.socket.recv_pyobj()
            self.bucket = self.bucket[: self.metadata["length"]]

        collective.broadcast(self.bucket, src_rank=0, group_name=self.group_name)

    async def wait_for_complete(self) -> dict[str, TensorMeta]:

        await self._task
        return self.metadata

@CheckpointEngineRegistry.register("nccl")
class NCCLCheckpointEngine(CheckpointEngine):

    def __init__(
        self,
        bucket_size: int,
        group_name: str = "default",
        rebuild_group: bool = False,
        is_master: bool = False,
        rollout_dtype: torch.dtype = torch.bfloat16,
        multi_sender: bool = True,
    ) -> None:
        self.bucket_size = bucket_size
        self.group_name = group_name
        self.rebuild_group = rebuild_group
        self.rollout_dtype = rollout_dtype
        self.multi_sender = multi_sender

        self.is_master = is_master
        self.topic = "bucket_metadata"
        if self.is_master:
            self._start_zmq_server()

    @staticmethod
    def get_node_id() -> str:

        return ray.get_runtime_context().get_node_id()

    def prepare(self) -> WorkerMetadata:

        if self.is_master:
            self.send_buf = cp.zeros(self.bucket_size, dtype=cp.uint8)
            self.recv_buf = cp.zeros(self.bucket_size, dtype=cp.uint8)
        else:
            self.send_buf = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")
            self.recv_buf = torch.zeros(self.bucket_size, dtype=torch.uint8, device="cuda")

        master = (
            MasterMetadata(zmq_ip=self.ip, zmq_port=self.listen_port, multi_sender=self.multi_sender)
            if self.is_master
            else None
        )
        return WorkerMetadata(node_id=self.get_node_id(), master=master)

    def finalize(self):

        if self.rebuild_group:
            if self.rank >= 0:
                collective.destroy_collective_group(self.group_name)
            self.rank = None
            self.world_size = None

        self.send_buf = None
        self.recv_buf = None

        torch.cuda.empty_cache()

    @staticmethod
    def _single_sender_ranks(actor_wg_world_size: int) -> list[int]:

        return [0] + [-1] * (actor_wg_world_size - 1)

    @staticmethod
    def _multi_sender_ranks(actor_wg_world_size: int, metadata: list[WorkerMetadata]) -> list[int]:

        source_node = metadata[0].node_id

        ranks, next_rank = [], 0
        for i in range(actor_wg_world_size):
            if i == 0 or metadata[i].node_id == source_node:
                ranks.append(next_rank)
                next_rank += 1
            else:
                ranks.append(-1)
        return ranks

    @classmethod
    def build_topology(cls, actor_wg_world_size: int, rollout_world_size: int, metadata: list[WorkerMetadata]):
        master = metadata[0].master
        assert master is not None, "actor rank 0 must be the checkpoint engine master"

        if master.multi_sender:
            actor_ranks = cls._multi_sender_ranks(actor_wg_world_size, metadata)
        else:
            actor_ranks = cls._single_sender_ranks(actor_wg_world_size)

        num_senders = sum(rank >= 0 for rank in actor_ranks)
        world_size = num_senders + rollout_world_size
        logger.info(
            f"build_topology: {num_senders} of {actor_wg_world_size} actor workers send, world_size {world_size}"
        )

        actor_wg_kwargs = {
            "rank": actor_ranks,
            "world_size": [world_size] * actor_wg_world_size,
            "master_metadata": [master] * actor_wg_world_size,
            "num_senders": [num_senders] * actor_wg_world_size,
        }
        rollout_kwargs = {
            "rank": list(range(num_senders, world_size)),
            "world_size": [world_size] * rollout_world_size,
            "master_metadata": [master] * rollout_world_size,
            "num_senders": [num_senders] * rollout_world_size,
        }
        return actor_wg_kwargs, rollout_kwargs

    def _start_zmq_server(self):
        self.ip = ray.util.get_node_ip_address().strip("[]")
        self.listen_port, _ = get_free_port(self.ip)

        context = zmq.Context()
        self.socket = context.socket(zmq.PUB)
        if is_valid_ipv6_address(self.ip):
            address = f"tcp://[{self.ip}]:{self.listen_port}"
            self.socket.setsockopt(zmq.IPV6, 1)
        else:
            address = f"tcp://{self.ip}:{self.listen_port}"

        self.socket.bind(address)

    def _connect_zmq_client(self, metadata: MasterMetadata):
        assert not self.is_master, "Master process should not connect to other processes."
        context = zmq.Context()
        self.socket = context.socket(zmq.SUB)
        if is_valid_ipv6_address(metadata.zmq_ip):
            address = f"tcp://[{metadata.zmq_ip}]:{metadata.zmq_port}"
            self.socket.setsockopt(zmq.IPV6, 1)
        else:
            address = f"tcp://{metadata.zmq_ip}:{metadata.zmq_port}"

        self.socket.connect(address)
        self.socket.setsockopt_string(zmq.SUBSCRIBE, self.topic)

    def init_process_group(self, rank: int, world_size: int, master_metadata: MasterMetadata, num_senders: int):

        self.num_senders = num_senders

        if rank < 0:
            self.rank = rank
            self.world_size = world_size
            return

        if self.rebuild_group or not collective.is_group_initialized(self.group_name):
            collective.init_collective_group(world_size, rank, "nccl", self.group_name)
            self.rank = rank
            self.world_size = world_size
        else:
            assert self.rank == rank, f"rank {rank} is not equal to self.rank {self.rank}"
            assert self.world_size == world_size, (
                f"world_size {world_size} is not equal to self.world_size {self.world_size}"
            )

        if self.rank >= num_senders:
            self._connect_zmq_client(master_metadata)
        collective.barrier(self.group_name)

        logger.info(f"init_process_group rank: {self.rank}, world_size: {self.world_size}")

    @torch.no_grad()
    async def send_weights(
        self,
        weights: Generator[tuple[str, torch.Tensor], None, None],
        global_steps: int | None = None,
    ):

        assert self.rank < self.num_senders, "Rollout workers should not send weights."

        if self.rank < 0:
            for _name, _weight in weights:
                pass
            return

        if self.rank > 0:
            await self._relay_weights(weights)
            return

        send_buf, recv_buf = self.send_buf, self.recv_buf
        broadcast_op = None

        pipelined = self.num_senders == 1

        start_time = time.time()
        bucket_meta: dict[str, TensorMeta] = {}
        offset = 0
        async for tensor_meta, chunk in split_weight_chunks(weights, self.bucket_size):

            if offset + tensor_meta.chunk_size > self.bucket_size:
                torch.cuda.synchronize()

                if pipelined and broadcast_op is not None:
                    await broadcast_op.wait_for_complete()

                broadcast_op = BroadcastOperation(
                    rank=self.rank,
                    group_name=self.group_name,
                    bucket=send_buf[:offset],
                    metadata={"bucket_meta": bucket_meta, "is_last": False, "length": offset},
                    socket=self.socket,
                    topic=self.topic,
                )

                send_buf, recv_buf = recv_buf, send_buf
                bucket_meta = {}
                offset = 0

            assert offset + tensor_meta.chunk_size <= self.bucket_size
            assert tensor_meta.name not in bucket_meta

            tensor_meta.offset = offset
            bucket_meta[tensor_meta.name] = tensor_meta
            send_buf[offset : offset + tensor_meta.chunk_size] = cp.asarray(chunk)
            offset += tensor_meta.chunk_size

            if not pipelined and broadcast_op is not None:
                await broadcast_op.wait_for_complete()

        torch.cuda.synchronize()
        if pipelined and broadcast_op is not None:
            await broadcast_op.wait_for_complete()

        broadcast_op = BroadcastOperation(
            rank=self.rank,
            group_name=self.group_name,
            bucket=send_buf[:offset],
            metadata={"bucket_meta": bucket_meta, "is_last": True, "length": offset},
            socket=self.socket,
            topic=self.topic,
        )
        await broadcast_op.wait_for_complete()

        torch.cuda.synchronize()

        logger.info(f"Rank {self.rank} send weights done, time cost: {time.time() - start_time:.2f}s")

    async def _relay_weights(self, weights: Generator[tuple[str, torch.Tensor], None, None]):

        start_time = time.time()
        offset = 0

        async for tensor_meta, _ in split_weight_chunks(weights, self.bucket_size, meta_only=True):
            if offset + tensor_meta.chunk_size > self.bucket_size:
                collective.broadcast(self.recv_buf[:offset], src_rank=0, group_name=self.group_name)
                offset = 0

            offset += tensor_meta.chunk_size

        collective.broadcast(self.recv_buf[:offset], src_rank=0, group_name=self.group_name)

        torch.cuda.synchronize()

        logger.info(f"Rank {self.rank} relay weights done, time cost: {time.time() - start_time:.2f}s")

    @torch.no_grad()
    async def receive_weights(
        self,
        global_steps: int | None = None,
    ) -> AsyncGenerator[tuple[str, torch.Tensor], None]:

        async for name, weight in merge_weight_chunks(self._receive_weight_chunks(), self.bucket_size):
            yield name, weight

    async def _receive_weight_chunks(self) -> AsyncGenerator[tuple[str, torch.Tensor], None]:

        assert self.rank > 0, "Rank 0 should not receive weights."
        send_buf, recv_buf = self.send_buf, self.recv_buf
        total_bytes, total_params = 0, 0

        start_time = time.time()
        broadcast_op = BroadcastOperation(
            rank=self.rank,
            group_name=self.group_name,
            bucket=recv_buf,
            metadata=None,
            socket=self.socket,
            topic=self.topic,
        )
        metadata = await broadcast_op.wait_for_complete()
        total_bytes += metadata["length"]
        total_params += len(metadata["bucket_meta"])

        torch.cuda.synchronize()

        send_buf, recv_buf = recv_buf, send_buf
        while not metadata["is_last"]:

            broadcast_op = BroadcastOperation(
                rank=self.rank,
                group_name=self.group_name,
                bucket=recv_buf,
                metadata=None,
                socket=self.socket,
                topic=self.topic,
            )

            for name, tensor_meta in metadata["bucket_meta"].items():
                tensor = send_buf[tensor_meta.offset : tensor_meta.offset + tensor_meta.chunk_size]
                yield tensor_meta, tensor

            metadata = await broadcast_op.wait_for_complete()
            total_bytes += metadata["length"]
            total_params += len(metadata["bucket_meta"])

            torch.cuda.synchronize()
            send_buf, recv_buf = recv_buf, send_buf

        for name, tensor_meta in metadata["bucket_meta"].items():
            tensor = send_buf[tensor_meta.offset : tensor_meta.offset + tensor_meta.chunk_size]
            yield tensor_meta, tensor

        time_cost = time.time() - start_time
        bandwidth = total_bytes / time_cost / (1024 * 1024 * 1024)
        logger.info(
            f"Rank {self.rank} receive weights done, total_params: {total_params}, "
            f"time cost: {time_cost:.2f}s, bandwidth: {bandwidth:.2f} GB/s"
        )
