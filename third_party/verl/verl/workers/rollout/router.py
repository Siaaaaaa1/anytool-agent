# Modified for this distribution: reduced documentation and English text.
# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

import logging
import os
import random
from typing import Any, Protocol

import ray
from cachetools import LRUCache
from omegaconf import OmegaConf

from verl.utils.import_utils import load_class_from_fqn, resolve_config_path

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

DEFAULT_ROUTING_CACHE_SIZE = 10000

class RequestLoadBalancer(Protocol):

    def acquire_server(self, request_id: str, **extra) -> tuple[str, Any]:

        ...

    def require_acquire_fields(self) -> list[str]:

        ...

    def require_release_fields(self) -> list[str]:

        ...

    def release_server(self, server_id: str, request_id: str | None = None) -> None:

        ...

    def add_servers(self, servers: dict[str, Any]) -> None:

        ...

    def remove_servers(self, server_ids: list[str]) -> None:

        ...

    def get_all_servers(self) -> list[str]:

        ...

    def get_status(self) -> dict:

        ...

    def clear_sticky_cache(self) -> dict:

        ...

    def get_total_inflight(self) -> int:

        ...

class GlobalRequestLoadBalancer:

    def __init__(
        self,
        servers: dict[str, ray.actor.ActorHandle],
        max_cache_size: int = DEFAULT_ROUTING_CACHE_SIZE,
        full_determinism: bool = False,
    ):

        self._servers: dict[str, ray.actor.ActorHandle] = dict(servers)
        self._inflight_requests: dict[str, int] = {sid: 0 for sid in servers}
        self._request_id_to_server: LRUCache = LRUCache(maxsize=max_cache_size)
        self._full_determinism = full_determinism

    def acquire_server(self, request_id: str) -> tuple[str, ray.actor.ActorHandle]:

        if request_id in self._request_id_to_server:
            server_id = self._request_id_to_server[request_id]

            if server_id in self._inflight_requests:
                self._inflight_requests[server_id] += 1
                return server_id, self._servers[server_id]

            del self._request_id_to_server[request_id]

        if not self._inflight_requests:
            raise RuntimeError("No available servers in load balancer")

        if self._full_determinism:

            server_id = list(self._servers)[hash(request_id) % len(self._servers)]
        else:
            min_count = min(self._inflight_requests.values())
            candidates = [sid for sid, count in self._inflight_requests.items() if count == min_count]
            server_id = random.choice(candidates)
        self._request_id_to_server[request_id] = server_id
        self._inflight_requests[server_id] += 1
        return server_id, self._servers[server_id]

    def release_server(self, server_id: str, request_id: str | None = None) -> None:

        if server_id not in self._inflight_requests:
            return
        if self._inflight_requests[server_id] > 0:
            self._inflight_requests[server_id] -= 1

    def require_acquire_fields(self) -> list[str]:

        return []

    def require_release_fields(self) -> list[str]:

        return []

    def add_servers(self, servers: dict[str, ray.actor.ActorHandle]) -> None:

        for sid, handle in servers.items():
            self._inflight_requests[sid] = 0
            self._servers[sid] = handle
        logger.info(f"[GlobalLoadBalancer] added {len(servers)} servers")

    def remove_servers(self, server_ids: list[str]) -> None:

        for sid in server_ids:
            self._inflight_requests.pop(sid, None)
            self._servers.pop(sid, None)
        logger.info(f"[GlobalLoadBalancer] removed {len(server_ids)} servers")

    def get_inflight_count(self, server_id: str) -> int:

        return self._inflight_requests.get(server_id, 0)

    def get_all_servers(self) -> list[str]:

        return list(self._inflight_requests.keys())

    def clear_sticky_cache(self) -> dict:

        cleared = len(self._request_id_to_server)
        self._request_id_to_server.clear()
        logger.info(
            f"[GlobalLoadBalancer] Sticky cache cleared: {cleared} entries dropped. "
            f"Server loads: {dict(self._inflight_requests)}"
        )
        return {
            "cleared_entries": cleared,
            "server_loads": dict(self._inflight_requests),
        }

    def get_status(self) -> dict:

        return {
            "servers": dict(self._inflight_requests),
            "total_inflight": sum(self._inflight_requests.values()),
            "active_servers": len(self._inflight_requests),
            "registered_handles": list(self._servers.keys()),
        }

    def get_total_inflight(self) -> int:

        return sum(self._inflight_requests.values())

def _create_global_sticky_inflight(
    servers: dict[str, Any],
    full_determinism: bool = False,
    load_balancer_cls: type | None = None,
):

    kwargs = dict(servers=servers, max_cache_size=DEFAULT_ROUTING_CACHE_SIZE)

    if load_balancer_cls is GlobalRequestLoadBalancer:
        kwargs["full_determinism"] = full_determinism
    return ray.remote(load_balancer_cls).remote(**kwargs)

def _load_router_yaml(router_config_path: str) -> dict:

    full_path = resolve_config_path(router_config_path)
    if not os.path.isfile(full_path):
        raise FileNotFoundError(f"Router config file not found: {full_path}")

    cfg = OmegaConf.load(full_path)
    if "defaults" in cfg:
        raise ValueError(
            f"Router config {full_path} uses a Hydra 'defaults' block, which is not "
            "supported. Inline the referenced configs or compose them inside the "
            "router plugin's constructor."
        )
    return OmegaConf.to_container(cfg, resolve=True)

def _resolve_router_class(router_class: str) -> type:

    cls = load_class_from_fqn(router_class, "load balancer class")
    if not callable(cls):
        raise TypeError(
            f"'{router_class}' is not callable (type: {type(cls).__name__}). "
            f"Expected a class with a .remote() constructor."
        )
    return cls

def _create_plugin_extension(
    servers: dict[str, Any],
    router_config_path: str,
):

    yaml_config = _load_router_yaml(router_config_path)
    router_class = yaml_config.get("router_class", None)
    if not router_class:
        raise ValueError(
            "External router YAML must contain 'router_class'. "
            "Example: router_class: uni_agent.llm_router.KvcAwareRouter"
        )
    cls = _resolve_router_class(router_class)
    logger.info(
        "Creating plugin load balancer from YAML: class=%s, servers=%d, config=%s",
        router_class,
        len(servers),
        yaml_config,
    )
    ray_cls = cls if isinstance(cls, ray.actor.ActorClass) else ray.remote(cls)
    return ray_cls.remote(servers, yaml_config)

def get_router_handle(
    servers: dict[str, Any],
    router_config_path: str | None = None,
    full_determinism: bool = False,
    load_balancer_cls: type | None = None,
) -> Any:

    if router_config_path and load_balancer_cls is None:
        return _create_plugin_extension(servers=servers, router_config_path=router_config_path)

    if router_config_path and load_balancer_cls is not None:
        logger.warning(
            "Both router_config_path=%r and load_balancer_cls=%s are set; "
            "the YAML plugin is ignored in favor of the injected subclass.",
            router_config_path,
            getattr(load_balancer_cls, "__name__", load_balancer_cls),
        )
    return _create_global_sticky_inflight(
        servers=servers,
        full_determinism=full_determinism,
        load_balancer_cls=load_balancer_cls or GlobalRequestLoadBalancer,
    )
