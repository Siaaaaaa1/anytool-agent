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

from __future__ import annotations

import os
from enum import Enum
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    import torch.nn as nn

__all__ = ["RouterReplayAction", "VeOmniRouterReplay"]

class RouterReplayAction(Enum):
    DISABLED = "disabled"
    RECORD = "record"
    REPLAY = "replay"

class VeOmniRouterReplay:

    def __init__(self) -> None:
        self._action: RouterReplayAction = RouterReplayAction.DISABLED

        self._id_to_pos: dict[int, int] = {}

        self._recorded: list[torch.Tensor] = []

        self._targets: list[torch.Tensor] = []

        self._debug: bool = os.environ.get("VERL_ROUTER_REPLAY_DEBUG") == "1"
        self._installed: bool = False

    @property
    def action(self) -> RouterReplayAction:
        return self._action

    @property
    def num_fired(self) -> int:

        return len(self._id_to_pos)

    @property
    def num_targets(self) -> int:

        return len(self._targets)

    def install(self, model: nn.Module) -> None:

        try:
            from veomni.utils.moe_router_replay import set_active_replay, validate_model_for_replay  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "router_replay.mode != 'disabled' requires a VeOmni build that "
                "exposes `veomni.utils.moe_router_replay.set_active_replay`. "
                "Either upgrade VeOmni or set router_replay.mode='disabled'."
            ) from e

        validate_model_for_replay(model)
        set_active_replay(self)
        self._installed = True

    def uninstall(self) -> None:

        if not self._installed:
            return
        try:
            from veomni.utils.moe_router_replay import set_active_replay  # type: ignore

            set_active_replay(None)
        except ImportError:
            pass
        self._installed = False

    def on_router_forward(
        self,
        module: nn.Module,
        routing_scores: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> torch.Tensor:

        if self._action is RouterReplayAction.DISABLED:
            return top_indices

        mid = id(module)
        pos = self._id_to_pos.get(mid)
        first_fire = pos is None
        if first_fire:
            pos = len(self._id_to_pos)
            self._id_to_pos[mid] = pos

        if self._debug:

            if routing_scores.dim() != 2 or top_indices.dim() != 2:
                raise AssertionError(
                    f"router_replay: expected 2D tensors, got routing_scores "
                    f"{tuple(routing_scores.shape)} and top_indices "
                    f"{tuple(top_indices.shape)}."
                )
            if routing_scores.shape[0] != top_indices.shape[0]:
                raise AssertionError(
                    f"router_replay: routing_scores / top_indices row count "
                    f"mismatch: {routing_scores.shape[0]} vs {top_indices.shape[0]}."
                )

        if self._action is RouterReplayAction.RECORD:

            if first_fire:
                self._recorded.append(top_indices.detach().to(torch.int16, copy=True))
            return top_indices

        if pos >= len(self._targets):
            raise RuntimeError(
                f"router_replay REPLAY: layer pos={pos} has no target "
                f"(only {len(self._targets)} targets set for this "
                "micro-batch). Likely cause: model has more MoE layers "
                "than the recorded routed_experts tensor describes, or "
                "begin_microbatch was not called before forward."
            )
        target = self._targets[pos]
        if target.shape != top_indices.shape:
            raise RuntimeError(
                f"router_replay REPLAY: layer pos={pos} target has shape "
                f"{tuple(target.shape)} but the router produced "
                f"{tuple(top_indices.shape)}. The engine must pad and Ulysses-slice "
                "the targets with the same rule it applies to input_ids."
            )

        sorted_target, _ = target.sort(dim=-1)
        has_duplicate = (sorted_target[:, 1:] == sorted_target[:, :-1]).any(dim=-1)
        return torch.where(has_duplicate.unsqueeze(-1), top_indices, target)

    def begin_record(self) -> None:

        self._action = RouterReplayAction.RECORD
        self._reset_microbatch()

    def begin_replay(self) -> None:

        self._action = RouterReplayAction.REPLAY
        self._reset_microbatch()

    def clear(self) -> None:

        self._action = RouterReplayAction.DISABLED
        self._reset_microbatch()

    def _reset_microbatch(self) -> None:
        self._id_to_pos = {}
        self._recorded = []
        self._targets = []

    def begin_microbatch(self, targets: list[torch.Tensor] | None = None) -> None:

        if self._action is RouterReplayAction.RECORD:
            if targets is not None:
                raise RuntimeError("begin_microbatch: RECORD does not take targets.")
        elif self._action is RouterReplayAction.REPLAY:
            if targets is None:
                raise RuntimeError("begin_microbatch: REPLAY requires per-layer targets.")
        else:
            raise RuntimeError(f"begin_microbatch requires RECORD or REPLAY action, got {self._action}")

        self._reset_microbatch()
        if targets is not None:
            self._targets = list(targets)

    def take_recorded(self) -> torch.Tensor:

        if self._action is not RouterReplayAction.RECORD:
            raise RuntimeError(f"take_recorded requires RECORD action, got {self._action}")
        if not self._recorded:
            raise RuntimeError(
                "router_replay RECORD: no router fired during this forward. "
                "Either the model has no MoE layers or its SparseMoeBlock is "
                "not wired to `veomni.utils.moe_router_replay.maybe_replay_indices`."
            )
        return torch.stack(self._recorded, dim=1)
