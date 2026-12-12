# Modified for this distribution: reduced documentation and English text.
# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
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

import inspect
import logging
import math
from unittest.mock import patch

import torch
from packaging import version

logger = logging.getLogger(__name__)

def _iter_transferable_param_attrs(src_param):

    base_param_attrs = dir(torch.nn.Parameter)
    for attr in dir(src_param):
        if attr in base_param_attrs or attr.startswith("__"):
            continue
        try:
            value = getattr(src_param, attr)
        except AttributeError:
            continue
        if inspect.ismethod(value) and isinstance(value.__self__, torch.Tensor):
            continue
        yield attr, value

def _copy_param_subclass_attrs(dst_param, src_param):

    if src_param is None:
        return

    for attr, value in _iter_transferable_param_attrs(src_param):
        try:
            setattr(dst_param, attr, value)
        except AttributeError:
            pass

    subclass_type = getattr(src_param, "subclass_type", type(src_param))
    if subclass_type is not torch.nn.Parameter:
        dst_param.subclass_type = subclass_type

_FP8_PRISTINE_ATTR = "_verl_fp8_pristine"
_FP8_LIVE_ATTR = "_verl_fp8_live_params"

_FP8_REPACKED_ATTR = "_verl_fp8_repacked"

_FP8_LINEAR_PARAM_NAMES = ("weight", "weight_scale_inv", "weight_scale")
_FP8_MOE_PARAM_NAMES = (
    "w13_weight",
    "w2_weight",
    "w13_weight_scale_inv",
    "w2_weight_scale_inv",
    "w13_weight_scale",
    "w2_weight_scale",
)
_FP8_REFIT_PARAM_NAMES = (*_FP8_LINEAR_PARAM_NAMES, *_FP8_MOE_PARAM_NAMES)

def _fold_into_live_param(layer, param_name, param, new_data):

    if isinstance(new_data, torch.nn.Parameter):
        new_data = new_data.data

    if new_data.shape != param.shape or new_data.dtype != param.dtype:
        raise RuntimeError(
            f"FP8 refit re-derived {param_name} as {tuple(new_data.shape)}/{new_data.dtype}, "
            f"but the live parameter is {tuple(param.shape)}/{param.dtype}; "
            "its storage cannot be updated in place."
        )
    if new_data.data_ptr() != param.data_ptr():
        param.data.copy_(new_data)
    setattr(layer, param_name, param)

def replace_parameter_preserve_subclass(
    layer: torch.nn.Module, param_name: str, new_data: torch.Tensor | None, prefer_copy: bool = False
):

    live = getattr(layer, _FP8_LIVE_ATTR, None) or {}
    param = live.get(param_name)
    if param is not None and new_data is not None:
        _fold_into_live_param(layer, param_name, param, new_data)
        del live[param_name]
        return

    if new_data is None:
        setattr(layer, param_name, None)
        return

    if isinstance(new_data, torch.nn.Parameter):
        new_data = new_data.data

    old_param = getattr(layer, param_name, None)

    if (
        param_name in _FP8_REFIT_PARAM_NAMES
        and isinstance(old_param, torch.nn.Parameter)
        and tuple(old_param.shape) == tuple(new_data.shape)
        and old_param.dtype == new_data.dtype
        and old_param.data_ptr() != new_data.data_ptr()
    ):
        repacked = getattr(layer, _FP8_REPACKED_ATTR, None)
        if repacked is None:
            repacked = set()
            setattr(layer, _FP8_REPACKED_ATTR, repacked)
        repacked.add(param_name)
    param = torch.nn.Parameter(new_data, requires_grad=False)
    _copy_param_subclass_attrs(param, old_param)
    setattr(layer, param_name, param)

def _restore_layer_param_subclass_attrs(layer: torch.nn.Module, old_params: dict[str, torch.nn.Parameter]):
    for name, old_param in old_params.items():
        new_param = getattr(layer, name, None)
        if isinstance(new_param, torch.nn.Parameter):
            _copy_param_subclass_attrs(new_param, old_param)

def _record_pristine_fp8_layout(layer, params):

    if hasattr(layer, _FP8_PRISTINE_ATTR):
        return

    pristine = {}
    for name in _FP8_REFIT_PARAM_NAMES:
        param = params.get(name)
        if not isinstance(param, torch.nn.Parameter):
            continue
        pristine[name] = (tuple(param.shape), param.dtype)

    if pristine:
        setattr(layer, _FP8_PRISTINE_ATTR, pristine)

def _record_same_layout_repacks(layer, old_params):

    for name in _FP8_REFIT_PARAM_NAMES:
        old_param = old_params.get(name)
        new_param = getattr(layer, name, None)
        if (
            isinstance(old_param, torch.nn.Parameter)
            and isinstance(new_param, torch.nn.Parameter)
            and tuple(old_param.shape) == tuple(new_param.shape)
            and old_param.dtype == new_param.dtype
            and old_param.data_ptr() != new_param.data_ptr()
        ):
            repacked = getattr(layer, _FP8_REPACKED_ATTR, None)
            if repacked is None:
                repacked = set()
                setattr(layer, _FP8_REPACKED_ATTR, repacked)
            repacked.add(name)

def _layer_needs_fp8_staging(layer, pristine) -> bool:
    repacked = getattr(layer, _FP8_REPACKED_ATTR, None) or ()
    for name, (shape, dtype) in pristine.items():
        param = getattr(layer, name, None)
        if not isinstance(param, torch.nn.Parameter):
            continue
        if tuple(param.shape) != shape or param.dtype != dtype:
            return True

        if getattr(param, "is_shuffled", False) or name in repacked:
            return True
    return False

def _fp8_staging_data(param, shape, dtype):

    if param.dtype == dtype and param.numel() == math.prod(shape):
        return param.data.reshape(shape)
    staging = torch.empty(shape, dtype=dtype, device=param.device)
    staging.view(torch.uint8).fill_(0xFF)
    return staging

def stage_fp8_params_for_loading(model):

    staged_layers = []
    for layer in model.modules():
        pristine = getattr(layer, _FP8_PRISTINE_ATTR, None)

        if not pristine or not _layer_needs_fp8_staging(layer, pristine):
            continue

        live = {}
        for name, (shape, dtype) in pristine.items():
            param = getattr(layer, name, None)
            if not isinstance(param, torch.nn.Parameter):
                continue
            live[name] = param
            staged = torch.nn.Parameter(_fp8_staging_data(param, shape, dtype), requires_grad=False)
            _copy_param_subclass_attrs(staged, param)
            setattr(layer, name, staged)

        setattr(layer, _FP8_LIVE_ATTR, live)
        staged_layers.append(layer)

    logger.info("Staged %d FP8 layers for refit", len(staged_layers))
    return staged_layers

def process_fp8_weights_after_loading(layers):

    for layer in layers:
        live = getattr(layer, _FP8_LIVE_ATTR, None) or {}

        quant_method = getattr(layer, "quant_method", None)
        process = getattr(quant_method, "process_weights_after_loading", None)
        if process is not None:
            process(layer)

        for name, param in list(live.items()):
            _fold_into_live_param(layer, name, param, getattr(layer, name))

        if hasattr(layer, _FP8_LIVE_ATTR):
            delattr(layer, _FP8_LIVE_ATTR)

def _make_process_weights_after_loading_for_vllm20(
    original_fn, replace_parameter_path="vllm.model_executor.layers.quantization.fp8.replace_parameter"
):
    def _patched_process_weights_after_loading(self, layer) -> None:
        old_params = dict(layer.named_parameters(recurse=False))
        _record_pristine_fp8_layout(layer, old_params)
        with patch(replace_parameter_path, replace_parameter_preserve_subclass):
            original_fn(self, layer)

        _record_same_layout_repacks(layer, old_params)
        _restore_layer_param_subclass_attrs(layer, old_params)

    return _patched_process_weights_after_loading

def process_weights_after_loading_for_vllm14(self, layer) -> None:

    from torch.nn import Parameter
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        maybe_post_process_fp8_weight_block,
        process_fp8_weight_block_strategy,
    )
    from vllm.model_executor.parameter import (
        BlockQuantScaleParameter,
        ModelWeightParameter,
    )

    assert self.block_quant and self.quant_config.is_checkpoint_fp8_serialized
    assert self.quant_config.activation_scheme == "dynamic"

    def _create_param_from_subclass_attributes(custom_param):
        param = Parameter(custom_param.data, requires_grad=False)
        _copy_param_subclass_attrs(param, custom_param)
        return param

    weight, weight_scale_inv = process_fp8_weight_block_strategy(layer.weight, layer.weight_scale_inv)

    layer.weight = _create_param_from_subclass_attributes(
        ModelWeightParameter(
            data=weight.data,
            output_dim=0,
            input_dim=1,
            weight_loader=layer.weight.weight_loader,
        )
    )
    layer.weight_scale_inv = _create_param_from_subclass_attributes(
        BlockQuantScaleParameter(
            data=weight_scale_inv.data,
            output_dim=0,
            input_dim=1,
            weight_loader=layer.weight_scale_inv.weight_loader,
        )
    )

    if not hasattr(layer, "input_scale"):
        layer.input_scale = None

    maybe_post_process_fp8_weight_block(layer)

def process_weights_after_loading_moe_for_vllm14(self, layer) -> None:

    from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
        convert_to_fp8_moe_kernel_format,
        make_fp8_moe_kernel,
    )

    w13 = layer.w13_weight
    w2 = layer.w2_weight
    w13_scale = getattr(layer, f"w13_{self.weight_scale_name}")
    w2_scale = getattr(layer, f"w2_{self.weight_scale_name}")
    w13_input_scale = layer.w13_input_scale
    w2_input_scale = layer.w2_input_scale

    w13, w2, w13_scale, w2_scale = convert_to_fp8_moe_kernel_format(
        fp8_backend=self.fp8_backend,
        layer=layer,
        w13=w13,
        w2=w2,
        w13_scale=w13_scale,
        w2_scale=w2_scale,
        w13_input_scale=w13_input_scale,
        w2_input_scale=w2_input_scale,
    )
    from torch.nn import Parameter

    def _create_param_from_subclass_attributes(custom_data, custom_weight):
        param = Parameter(custom_data, requires_grad=False)
        for attr, value in _iter_transferable_param_attrs(custom_weight):
            setattr(param, attr, value)
        return param

    layer.w13_weight = _create_param_from_subclass_attributes(w13, layer.w13_weight)
    layer.w2_weight = _create_param_from_subclass_attributes(w2, layer.w2_weight)
    layer.w13_weight_scale_inv = _create_param_from_subclass_attributes(w13_scale, layer.w13_weight_scale_inv)
    layer.w2_weight_scale_inv = _create_param_from_subclass_attributes(w2_scale, layer.w2_weight_scale_inv)

    self.moe_quant_config = self.get_fused_moe_quant_config(layer)
    if self.moe_quant_config:
        assert self.experts_cls is not None

        sig = inspect.signature(make_fp8_moe_kernel)
        if "routing_tables" in sig.parameters:

            self.moe_kernel = make_fp8_moe_kernel(
                moe_quant_config=self.moe_quant_config,
                moe_config=self.moe,
                fp8_backend=self.fp8_backend,
                experts_cls=self.experts_cls,
                routing_tables=layer._maybe_init_expert_routing_tables(),
                shared_experts=layer.shared_experts,
            )
        else:

            self.kernel, self.use_inplace = make_fp8_moe_kernel(
                moe_quant_config=self.moe_quant_config,
                moe_config=self.moe,
                fp8_backend=self.fp8_backend,
                experts_cls=self.experts_cls,
            )

def _build_compressed_tensors_fp8_patchers():

    ct = "vllm.model_executor.layers.quantization.compressed_tensors"
    ct_moe = f"{ct}.compressed_tensors_moe"
    fp8_moe = f"{ct_moe}.compressed_tensors_moe_w8a8_fp8"
    mxfp8_moe = f"{ct_moe}.compressed_tensors_moe_w8a8_mxfp8"
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsLinearMethod,
        )
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_fp8 import (  # noqa: E501
            CompressedTensorsW8A8Fp8MoEMethod,
        )
    except ImportError:
        logger.warning("compressed-tensors FP8 methods not found in this vLLM; skipping their refit patches")
        return []

    wrap = _make_process_weights_after_loading_for_vllm20
    patchers = [
        patch(
            f"{ct}.compressed_tensors.CompressedTensorsLinearMethod.process_weights_after_loading",
            wrap(CompressedTensorsLinearMethod.process_weights_after_loading),
        ),
        patch(
            f"{fp8_moe}.CompressedTensorsW8A8Fp8MoEMethod.process_weights_after_loading",
            wrap(CompressedTensorsW8A8Fp8MoEMethod.process_weights_after_loading, f"{fp8_moe}.replace_parameter"),
        ),
    ]
    try:
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w8a8_mxfp8 import (  # noqa: E501
            CompressedTensorsW8A8Mxfp8MoEMethod,
        )
    except ImportError:
        logger.info("compressed-tensors MXFP8 MoE method not found in this vLLM; skipping its refit patch")
    else:
        patchers.append(
            patch(
                f"{mxfp8_moe}.CompressedTensorsW8A8Mxfp8MoEMethod.process_weights_after_loading",
                wrap(
                    CompressedTensorsW8A8Mxfp8MoEMethod.process_weights_after_loading,
                    f"{mxfp8_moe}.replace_parameter",
                ),
            )
        )
    return patchers

def build_fp8_method_patchers(vllm_version):

    linear_path = "vllm.model_executor.layers.quantization.fp8.Fp8LinearMethod.process_weights_after_loading"
    moe_path = "vllm.model_executor.layers.quantization.fp8.Fp8MoEMethod.process_weights_after_loading"

    if vllm_version >= version.parse("0.20.0"):
        from vllm.model_executor.layers.quantization.fp8 import (
            Fp8LinearMethod,
            Fp8MoEMethod,
        )

        wrap = _make_process_weights_after_loading_for_vllm20
        return [
            patch(linear_path, wrap(Fp8LinearMethod.process_weights_after_loading)),
            patch(moe_path, wrap(Fp8MoEMethod.process_weights_after_loading)),
            *_build_compressed_tensors_fp8_patchers(),
        ]

    return [
        patch(linear_path, process_weights_after_loading_for_vllm14),
        patch(moe_path, process_weights_after_loading_moe_for_vllm14),
    ]
