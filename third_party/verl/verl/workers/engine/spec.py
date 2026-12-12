# Modified for this distribution: reduced documentation and English text.
# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup
    from torch.distributed.device_mesh import DeviceMesh

__all__ = ["BlockPlacement", "ShardSpec", "derive_dtensor_placement", "translate_flat_indices"]

@dataclass
class ShardSpec:

    full_shape: tuple

    mesh: Optional[DeviceMesh] = None
    placements: Optional[tuple] = None

    place: Optional[int | BlockPlacement] = None
    gather_group: Optional[ProcessGroup] = None
    contributes: bool = True

    to_hf_chunk: Optional[Callable[[int, torch.Tensor], list[tuple[str, torch.Tensor]]]] = None

    hf_slots: Optional[list[tuple[str, tuple]]] = None

    @classmethod
    def from_param(cls, param: torch.Tensor) -> ShardSpec:
        if isinstance(param, DTensor):
            return cls(full_shape=tuple(param.shape), mesh=param.device_mesh, placements=tuple(param.placements))
        return cls(full_shape=tuple(param.shape))

def _prod(xs: tuple | list) -> int:
    n = 1
    for x in xs:
        n *= int(x)
    return n

def _row_major_strides(shape: tuple | list) -> tuple:
    strides, acc = [], 1
    for d in reversed([int(x) for x in shape]):
        strides.append(acc)
        acc *= d
    return tuple(reversed(strides))

@dataclass(frozen=True)
class BlockPlacement:

    local_shape: tuple
    global_offset: tuple
    full_shape: tuple

    @property
    def local_strides(self) -> tuple:
        return _row_major_strides(self.local_shape)

    @property
    def full_strides(self) -> tuple:
        return _row_major_strides(self.full_shape)

    @property
    def is_flat_contiguous(self) -> bool:

        return all(int(lo) == int(fu) for lo, fu in zip(self.local_shape[1:], self.full_shape[1:], strict=False))

    @property
    def flat_offset(self) -> int:

        return int(self.global_offset[0]) * _prod(self.full_shape[1:]) if self.full_shape else 0

def _shard_dim(p) -> Optional[int]:

    if p.is_shard():
        return int(p.dim)
    return int(p.dim) if type(p).__name__ == "_StridedShard" else None

def _assert_even_strided(spec: ShardSpec, placements: tuple) -> None:

    if not any(type(p).__name__ == "_StridedShard" for p in placements):
        return
    cuts: dict[int, int] = {}
    for mesh_dim, p in enumerate(placements):
        tdim = _shard_dim(p)
        if tdim is not None:
            cuts[tdim] = cuts.get(tdim, 1) * spec.mesh.size(mesh_dim)
    for tdim, total in cuts.items():
        if spec.full_shape[tdim] % total:
            raise NotImplementedError(
                f"sharded delta does not support uneven strided sharding: tensor dim {tdim} "
                f"has size {spec.full_shape[tdim]}, which {total} shards do not divide evenly "
                f"(placements={placements})"
            )

def translate_flat_indices(lidx: torch.Tensor, place: int | BlockPlacement) -> torch.Tensor:

    if isinstance(place, int):
        return lidx + place if place else lidx
    if place.is_flat_contiguous:
        off = place.flat_offset
        return lidx + off if off else lidx
    out = torch.zeros_like(lidx)
    rem = lidx
    for lstride, off, fstride in zip(place.local_strides, place.global_offset, place.full_strides, strict=False):
        coord = torch.div(rem, lstride, rounding_mode="floor")
        rem = rem - coord * lstride
        out = out + (coord + int(off)) * fstride
    return out

def derive_dtensor_placement(spec: ShardSpec) -> tuple[int | BlockPlacement, bool, Optional[ProcessGroup]]:

    import torch.distributed as dist

    assert spec.place is None, "explicit-place specs are dispatched by the caller, not derived"

    if spec.mesh is None:
        return 0, (dist.get_rank() == 0 if dist.is_initialized() else True), None

    placements = spec.placements
    shard_dims = [d for d, p in enumerate(placements) if _shard_dim(p) is not None]
    _assert_even_strided(spec, placements)

    coord = spec.mesh.get_coordinate()
    contributes = True
    if coord is not None:
        for d, p in enumerate(placements):
            if p.is_replicate() and coord[d] != 0:
                contributes = False
                break

    if not shard_dims:

        return 0, contributes, None

    local_shape, global_offset = compute_local_shape_and_global_offset(spec.full_shape, spec.mesh, list(placements))
    place = BlockPlacement(tuple(local_shape), tuple(global_offset), tuple(spec.full_shape))

    if len(shard_dims) == 1:
        return place, contributes, spec.mesh.get_group(mesh_dim=shard_dims[0])
    return place, contributes, _shard_dims_group(spec.mesh, shard_dims)

_GATHER_GROUPS: dict[tuple, ProcessGroup] = {}

def _shard_dims_group(mesh: DeviceMesh, shard_dims: list[int]) -> ProcessGroup:

    import itertools

    import torch.distributed as dist

    coord = mesh.get_coordinate()
    assert coord is not None, "cannot derive a gather group for a rank outside the mesh it exports from"
    other = [d for d in range(mesh.ndim) if d not in shard_dims]
    mine = None
    for combo in itertools.product(*[range(mesh.size(d)) for d in other]):
        index: list = [slice(None)] * mesh.ndim
        for d, c in zip(other, combo, strict=True):
            index[d] = c
        ranks = tuple(sorted(int(r) for r in mesh.mesh[tuple(index)].flatten().tolist()))
        got = _GATHER_GROUPS.get(ranks)
        if got is None:
            got = dist.new_group(list(ranks))
            _GATHER_GROUPS[ranks] = got
        if all(coord[d] == c for d, c in zip(other, combo, strict=True)):
            mine = got
    assert mine is not None, f"no gather group covers coordinate {coord} of mesh {tuple(mesh.mesh.shape)}"
    return mine
