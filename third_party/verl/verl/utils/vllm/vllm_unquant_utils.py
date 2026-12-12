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
import math
import os
from contextlib import contextmanager
from unittest.mock import patch

import torch

from verl.utils.vllm.vllm_fp8_utils import _copy_param_subclass_attrs, _fold_into_live_param

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

_MOE_WEIGHT_NAMES = ("w13_weight", "w2_weight")

_LIVE_ATTR = "_verl_moe_live_params"

def _checkpoint_layouts(layer, layerwise_info) -> dict[str, tuple[tuple[int, ...], torch.dtype]]:

    info = layerwise_info.get(layer)
    if info is None:
        return {}
    params, _ = info.restore_metadata
    return {name: (tuple(params[name].shape), params[name].dtype) for name in _MOE_WEIGHT_NAMES if name in params}

def _staging_data(param, shape, dtype):

    nbytes = math.prod(shape) * dtype.itemsize
    live = param.data
    if live.is_contiguous() and live.nbytes >= nbytes:
        return live.reshape(-1).view(torch.uint8)[:nbytes].view(dtype).view(shape)
    staging = torch.empty(shape, dtype=dtype, device=live.device)
    staging.view(torch.uint8).fill_(0xFF)
    return staging

def unquantized_moe_modules(model: torch.nn.Module) -> list[torch.nn.Module]:

    try:
        from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method
    except ImportError:
        return []
    method_cls = unquantized_fused_moe_method.UnquantizedFusedMoEMethod
    return [layer for layer in model.modules() if isinstance(getattr(layer, "quant_method", None), method_cls)]

def stage_unquantized_moe_params(model: torch.nn.Module) -> list[torch.nn.Module]:

    try:
        from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method
        from vllm.model_executor.model_loader.reload.layerwise import LAYERWISE_INFO
    except ImportError:
        return []

    if not hasattr(unquantized_fused_moe_method, "replace_parameter"):
        return []

    staged, fresh_bytes = [], 0
    for _, layer in model.named_modules():
        if not isinstance(getattr(layer, "quant_method", None), unquantized_fused_moe_method.UnquantizedFusedMoEMethod):
            continue
        stale = getattr(layer, _LIVE_ATTR, None)
        if stale is not None:

            for name, param in stale.items():
                setattr(layer, name, param)
            delattr(layer, _LIVE_ATTR)

        live = {}
        for name, (shape, dtype) in _checkpoint_layouts(layer, LAYERWISE_INFO).items():
            param = getattr(layer, name, None)
            if not isinstance(param, torch.nn.Parameter) or (tuple(param.shape) == shape and param.dtype == dtype):
                continue
            data = _staging_data(param, shape, dtype)
            if data.data_ptr() != param.data_ptr():
                fresh_bytes += data.nbytes
            staged_param = torch.nn.Parameter(data, requires_grad=False)
            _copy_param_subclass_attrs(staged_param, param)

            setattr(layer, _LIVE_ATTR, live)
            live[name] = param
            setattr(layer, name, staged_param)

        if live:
            staged.append(layer)

    if staged:
        logger.info("Staged %d unquantized MoE layers in checkpoint layout for the refit", len(staged))
    if fresh_bytes:
        logger.warning(
            "An unquantized MoE kernel layout has no room for the checkpoint layout, so %.1f MB of "
            "checkpoint-layout staging buffers were allocated for this refit",
            fresh_bytes / 2**20,
        )
    return staged

def _folding_replace_parameter(original):
    def replace_parameter(layer, param_name, new_data, *args, **kwargs):
        live = getattr(layer, _LIVE_ATTR, None)
        param = live.get(param_name) if live and new_data is not None else None
        if param is None:
            return original(layer, param_name, new_data, *args, **kwargs)

        _fold_into_live_param(layer, param_name, param, new_data)

        del live[param_name]

    return replace_parameter

@contextmanager
def fold_unquantized_moe_params(layers: list[torch.nn.Module]):

    if not layers:
        yield
        return

    from vllm.model_executor.layers.fused_moe import unquantized_fused_moe_method

    folding = _folding_replace_parameter(unquantized_fused_moe_method.replace_parameter)
    with patch.object(unquantized_fused_moe_method, "replace_parameter", folding):
        yield

    for layer in layers:

        live = getattr(layer, _LIVE_ATTR, None) or {}
        for name, param in list(live.items()):
            current = getattr(layer, name)
            if tuple(current.shape) != tuple(param.shape):
                raise RuntimeError(
                    f"{type(layer).__name__}.{name} was not re-derived into its kernel layout after the refit: "
                    f"the checkpoint-layout view {tuple(current.shape)} is still on the layer"
                )
            _fold_into_live_param(layer, name, param, current)
            del live[name]
        if hasattr(layer, _LIVE_ATTR):
            delattr(layer, _LIVE_ATTR)
