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

import logging
from unittest.mock import patch

import torch

logger = logging.getLogger(__name__)

_MXFP4_SF_BLOCK = 32
_MXFP4_LIVE_ATTR = "_verl_mxfp4_live_params"
_NVFP4_SF_BLOCK = 16
_NVFP4_LIVE_ATTR = "_verl_nvfp4_live_params"

_NVFP4_TRTLLM_DERIVED = ("g1_scale_c", "gemm1_clamp_limit", "gemm1_beta", "gemm1_alpha")

def is_deepseek_v4_model(model):
    if model is None:
        return False

    for obj in (model, getattr(model, "config", None), getattr(model, "hf_config", None)):
        if obj is not None and getattr(obj, "model_type", None) is not None:
            return obj.model_type == "deepseek_v4"

    text_config = getattr(getattr(model, "config", None), "text_config", None)
    return getattr(text_config, "model_type", None) == "deepseek_v4"

def install_mxfp4_mxfp8_compressed_tensors_patch():

    from vllm.model_executor.layers.fused_moe import FusedMoEMethodBase
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import select_mxfp4_moe_backend
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
        compressed_tensors_moe_w4a4_mxfp4,
    )
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym

    CompressedTensorsW4A4Mxfp4MoEMethod = compressed_tensors_moe_w4a4_mxfp4.CompressedTensorsW4A4Mxfp4MoEMethod
    if getattr(CompressedTensorsMoEMethod, "_verl_mxfp4_mxfp8_patch", False):
        return

    class CompressedTensorsW4A8Mxfp4MoEMethod(Mxfp4MoEMethod):

        _verl_uses_packed_checkpoint_names = True

        def __init__(self, moe):
            FusedMoEMethodBase.__init__(self, moe)
            self.weight_dtype = "mxfp4"
            self.activation_key = kFp8Dynamic128Sym
            self.is_k3_situ_aiter = False
            self.is_k3_situ_int4_gfx942 = False
            self.group_size = _MXFP4_SF_BLOCK
            self.mxfp4_backend, self.experts_cls = select_mxfp4_moe_backend(moe, activation_key=kFp8Dynamic128Sym)
            self.max_capture_size = moe.max_capture_size
            self._cache_permute_indices = {}
            self.moe_kernel = None
            self.w13_precision_config = None
            self.w2_precision_config = None

        def create_weights(
            self,
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        ):
            CompressedTensorsW4A4Mxfp4MoEMethod.create_weights(
                self,
                layer,
                num_experts,
                hidden_size,
                intermediate_size_per_partition,
                params_dtype,
                **extra_weight_attrs,
            )
            self.num_experts = num_experts
            self.intermediate_size = intermediate_size_per_partition
            self.hidden_size = hidden_size

        def process_weights_after_loading(self, layer):

            if hasattr(layer, "w13_weight_packed"):
                layer.w13_weight = torch.nn.Parameter(layer.w13_weight_packed.data, requires_grad=False)
                delattr(layer, "w13_weight_packed")
                layer.w2_weight = torch.nn.Parameter(layer.w2_weight_packed.data, requires_grad=False)
                delattr(layer, "w2_weight_packed")
            return super().process_weights_after_loading(layer)

    original = CompressedTensorsMoEMethod.get_moe_method

    def get_moe_method(quant_config, layer, layer_name):
        quant_config._add_fused_moe_to_target_scheme_map()
        schemes = [
            quant_config.get_scheme_dict(layer, layer_name + projection)
            for projection in (".0.gate_proj", ".0.up_proj", ".0.down_proj")
        ]
        scheme = schemes[-1]
        if not all(candidate == scheme for candidate in schemes):
            return original(quant_config, layer, layer_name)
        weight_quant = None if scheme is None else scheme.get("weights")
        input_quant = None if scheme is None else scheme.get("input_activations")
        if quant_config._is_mxfp4(weight_quant) and quant_config._is_mxfp8(input_quant):
            logger.info("Using MXFP4 weights with dynamic MXFP8 activations for compressed-tensors MoE")
            return CompressedTensorsW4A8Mxfp4MoEMethod(layer.moe_config)
        return original(quant_config, layer, layer_name)

    CompressedTensorsMoEMethod.get_moe_method = staticmethod(get_moe_method)
    CompressedTensorsMoEMethod._verl_mxfp4_mxfp8_patch = True

def _is_mxfp4_fused_moe_module(module):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    return isinstance(module, RoutedExperts) and isinstance(module.quant_method, Mxfp4MoEMethod)

def _refittable_mxfp4_backends():

    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend

    return (
        Mxfp4MoeBackend.FLASHINFER_CUTLASS_MXFP4_MXFP8,
        Mxfp4MoeBackend.DEEPGEMM_MXFP4,
        Mxfp4MoeBackend.MARLIN,
        Mxfp4MoeBackend.BATCHED_MARLIN,
        Mxfp4MoeBackend.AITER_MXFP4_BF16,
    )

def _mxfp4_checkpoint_layout(module):

    quant_method = module.quant_method
    num_experts = quant_method.num_experts
    intermediate = quant_method.intermediate_size
    hidden = quant_method.hidden_size
    return {
        "w13_weight": ((num_experts, 2 * intermediate, hidden // 2), torch.uint8, None),
        "w2_weight": ((num_experts, hidden, intermediate // 2), torch.uint8, None),
        "w13_weight_scale": ((num_experts, 2 * intermediate, hidden // _MXFP4_SF_BLOCK), torch.uint8, "block"),
        "w2_weight_scale": ((num_experts, hidden, intermediate // _MXFP4_SF_BLOCK), torch.uint8, "block"),

        "w13_bias": ((num_experts, 2 * intermediate), torch.bfloat16, None),
        "w2_bias": ((num_experts, hidden), torch.bfloat16, None),
    }

def _mxfp4_staging_data(param, shape, dtype):

    data = param.data
    shape = torch.Size(shape)
    if data.dtype == dtype and data.shape == shape:
        return data
    if data.is_contiguous() and data.numel() * data.element_size() == shape.numel() * dtype.itemsize:
        return data.flatten().view(dtype).reshape(shape)

    return torch.zeros(shape, dtype=dtype, device=param.device)

def _stage_mxfp4_moe_params(module):

    live = {}
    uses_packed_names = getattr(module.quant_method, "_verl_uses_packed_checkpoint_names", False)
    for name, (shape, dtype, scale_kind) in _mxfp4_checkpoint_layout(module).items():
        param = getattr(module, name, None)
        if not isinstance(param, torch.nn.Parameter):
            continue
        live[name] = param

        staged = torch.nn.Parameter(_mxfp4_staging_data(param, shape, dtype), requires_grad=False)
        staged.weight_loader = module.weight_loader
        if scale_kind is not None:
            staged.quant_method = scale_kind
        checkpoint_name = f"{name}_packed" if uses_packed_names and name in ("w13_weight", "w2_weight") else name
        setattr(module, checkpoint_name, staged)

    setattr(module, _MXFP4_LIVE_ATTR, live)

def _replace_parameter_in_place(layer, param_name, new_data, prefer_copy=False):

    from vllm.model_executor.utils import replace_parameter

    live = getattr(layer, _MXFP4_LIVE_ATTR, None) or {}
    param = live.pop(param_name, None)
    if param is None or new_data is None:
        return replace_parameter(layer, param_name, new_data, prefer_copy)

    if isinstance(new_data, torch.nn.Parameter):
        new_data = new_data.data

    if new_data.shape != param.shape or new_data.dtype != param.dtype:
        raise RuntimeError(
            f"mxfp4 refit re-derived {param_name} as {tuple(new_data.shape)}/{new_data.dtype}, "
            f"but the live parameter is {tuple(param.shape)}/{param.dtype}; "
            "its storage cannot be updated in place."
        )
    if new_data.data_ptr() != param.data_ptr():
        param.data.copy_(new_data)
    setattr(layer, param_name, param)

def _process_mxfp4_moe_params(module):
    from vllm.model_executor.layers.quantization import mxfp4 as vllm_mxfp4

    with patch.object(vllm_mxfp4, "replace_parameter", _replace_parameter_in_place):
        module.quant_method.process_weights_after_loading(module)

    leftover = getattr(module, _MXFP4_LIVE_ATTR, None) or {}
    delattr(module, _MXFP4_LIVE_ATTR)
    if leftover:
        raise RuntimeError(
            f"mxfp4 refit left {sorted(leftover)} un-reinstated; every backend listed in "
            "_refittable_mxfp4_backends is expected to route each expert param through "
            "replace_parameter."
        )

def stage_mxfp4_moe_params_for_loading(model):

    supported = _refittable_mxfp4_backends()
    staged_modules = []
    backends = set()
    for module in model.modules():
        if not _is_mxfp4_fused_moe_module(module):
            continue

        backend = getattr(module.quant_method, "mxfp4_backend", None)
        if backend not in supported:

            raise NotImplementedError(
                f"mxfp4 MoE refit does not support the {backend} backend selected by "
                f"{type(module).__name__}. Supported backends: "
                f"{', '.join(str(b) for b in supported)}."
            )

        _stage_mxfp4_moe_params(module)
        staged_modules.append(module)
        backends.add(backend)

    logger.info(
        "Staged %d mxfp4 MoE modules for in-place refit (backends: %s)",
        len(staged_modules),
        ", ".join(sorted(str(b) for b in backends)) or "none",
    )
    return staged_modules

def process_mxfp4_moe_weights_after_loading(modules):

    for module in modules:
        _process_mxfp4_moe_params(module)

def _is_nvfp4_fused_moe_module(module):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w4a4_nvfp4,
    )

    CompressedTensorsW4A4Nvfp4MoEMethod = compressed_tensors_moe_w4a4_nvfp4.CompressedTensorsW4A4Nvfp4MoEMethod
    return isinstance(module, RoutedExperts) and isinstance(module.quant_method, CompressedTensorsW4A4Nvfp4MoEMethod)

def _nvfp4_checkpoint_layout(module):

    num_experts = module.num_experts
    intermediate = module.intermediate_size_per_partition
    hidden = module.hidden_size
    w13_shards = 2 if module.quant_method.moe.is_act_and_mul else 1
    tensor = "tensor"
    group = "group"
    return {
        "w13_weight": (
            (num_experts, w13_shards * intermediate, hidden // 2),
            torch.uint8,
            None,
            "w13_weight_packed",
        ),
        "w2_weight": (
            (num_experts, hidden, intermediate // 2),
            torch.uint8,
            None,
            "w2_weight_packed",
        ),
        "w13_weight_scale": (
            (num_experts, w13_shards * intermediate, hidden // _NVFP4_SF_BLOCK),
            torch.float8_e4m3fn,
            group,
            "w13_weight_scale",
        ),
        "w2_weight_scale": (
            (num_experts, hidden, intermediate // _NVFP4_SF_BLOCK),
            torch.float8_e4m3fn,
            group,
            "w2_weight_scale",
        ),
        "w13_weight_global_scale": (
            (num_experts, w13_shards),
            torch.float32,
            tensor,
            "w13_weight_global_scale",
        ),
        "w2_weight_global_scale": (
            (num_experts,),
            torch.float32,
            tensor,
            "w2_weight_global_scale",
        ),
        "w13_input_global_scale": (
            (num_experts, w13_shards),
            torch.float32,
            tensor,
            "w13_input_global_scale",
        ),
        "w2_input_global_scale": (
            (num_experts,),
            torch.float32,
            tensor,
            "w2_input_global_scale",
        ),
    }

def _stage_nvfp4_moe_params(module):
    live = {}
    layout = _nvfp4_checkpoint_layout(module)
    for live_name, (shape, dtype, scale_kind, checkpoint_name) in layout.items():
        param = getattr(module, live_name, None)
        if not isinstance(param, torch.nn.Parameter):
            continue

        if live_name.endswith("global_scale"):
            continue
        live[live_name] = param
        staged = torch.nn.Parameter(_mxfp4_staging_data(param, shape, dtype), requires_grad=False)
        staged.weight_loader = module.weight_loader
        if scale_kind is not None:
            staged.quant_method = scale_kind
        setattr(module, checkpoint_name, staged)

    for name in ("w13_weight_scale_2", "w2_weight_scale_2"):
        param = getattr(module, name, None)
        if isinstance(param, torch.nn.Parameter):
            live[name] = param

    for name in ("w13_input_scale", "w2_input_scale"):
        tensor = getattr(module, name, None)
        if isinstance(tensor, torch.Tensor):
            live[name] = tensor
    for name in _NVFP4_TRTLLM_DERIVED:
        param = getattr(module, name, None)
        if isinstance(param, torch.nn.Parameter):
            live[name] = param
    setattr(module, _NVFP4_LIVE_ATTR, live)

def _replace_nvfp4_parameter_in_place(layer, param_name, new_data, prefer_copy=False):
    from vllm.model_executor.utils import replace_parameter

    live = getattr(layer, _NVFP4_LIVE_ATTR, None) or {}
    param = live.pop(param_name, None)
    if param is None or new_data is None:
        return replace_parameter(layer, param_name, new_data, prefer_copy)
    if isinstance(new_data, torch.nn.Parameter):
        new_data = new_data.data
    if new_data.shape != param.shape or new_data.dtype != param.dtype:
        raise RuntimeError(
            f"nvfp4 refit re-derived {param_name} as {tuple(new_data.shape)}/{new_data.dtype}, "
            f"but the CUDA-graph live parameter is {tuple(param.shape)}/{param.dtype}"
        )
    if new_data.data_ptr() != param.data_ptr():
        param.data.copy_(new_data)
    setattr(layer, param_name, param)

def _restore_nvfp4_input_scales_in_place(module, converted):
    converted = list(converted)
    live = getattr(module, _NVFP4_LIVE_ATTR, None) or {}
    for index, name in ((3, "w13_input_scale"), (7, "w2_input_scale")):
        tensor = live.pop(name, None)
        new_data = converted[index]
        if tensor is None or new_data is None:
            continue
        if new_data.shape != tensor.shape or new_data.dtype != tensor.dtype:
            raise RuntimeError(
                f"nvfp4 refit re-derived {name} as {tuple(new_data.shape)}/{new_data.dtype}, "
                f"but the CUDA-graph live tensor is {tuple(tensor.shape)}/{tensor.dtype}"
            )
        if new_data.data_ptr() != tensor.data_ptr():
            tensor.copy_(new_data)
        converted[index] = tensor
    return tuple(converted)

def _restore_nvfp4_derived_params_in_place(module):

    live = getattr(module, _NVFP4_LIVE_ATTR, None) or {}
    for name in _NVFP4_TRTLLM_DERIVED:
        param = live.pop(name, None)
        if param is None:
            continue
        new_data = getattr(module, name)
        if new_data.shape != param.shape or new_data.dtype != param.dtype:
            raise RuntimeError(
                f"nvfp4 refit re-derived {name} as {tuple(new_data.shape)}/{new_data.dtype}, "
                f"but the CUDA-graph live parameter is {tuple(param.shape)}/{param.dtype}"
            )
        if new_data.data_ptr() != param.data_ptr():
            param.data.copy_(new_data)
        module.register_parameter(name, param)

def _attest_nvfp4_kernel_scale_references(module):

    method = module.quant_method
    kernel = method.moe_kernel
    config = method.moe_quant_config
    experts = getattr(kernel, "fused_experts", None)
    if experts is None or experts.quant_config is not config:
        raise RuntimeError("nvfp4 retained kernel no longer references its retained quant config")

    for config_name, parameter_name in (
        ("g1_alphas", "w13_weight_scale_2"),
        ("g2_alphas", "w2_weight_scale_2"),
        ("w1_scale", "w13_weight_scale"),
        ("w2_scale", "w2_weight_scale"),
    ):
        actual = getattr(config, config_name, None)
        registered = getattr(module, parameter_name, None)
        if not isinstance(actual, torch.Tensor) or not isinstance(registered, torch.Tensor):
            raise RuntimeError(f"nvfp4 kernel scale reference missing: {config_name}/{parameter_name}")
        if actual.device != registered.device or actual.data_ptr() != registered.data_ptr():
            raise RuntimeError(f"nvfp4 kernel has stale scale reference: {config_name}/{parameter_name}")

    for config_name, input_name in (("a1_gscale", "w13_input_scale"), ("a2_gscale", "w2_input_scale")):
        actual = getattr(config, config_name, None)
        input_scale = getattr(module, input_name, None)
        if not isinstance(actual, torch.Tensor) or not isinstance(input_scale, torch.Tensor):
            raise RuntimeError(f"nvfp4 activation scale reference missing: {config_name}/{input_name}")
        if not torch.equal(actual, 1.0 / input_scale):
            raise RuntimeError(f"nvfp4 {config_name} does not match the current activation scale")

    derived = getattr(experts, "g1_scale_c", None)
    if isinstance(derived, torch.Tensor):
        registered = getattr(module, "g1_scale_c", None)
        if not isinstance(registered, torch.Tensor) or derived.data_ptr() != registered.data_ptr():
            raise RuntimeError("nvfp4 kernel has a stale g1_scale_c reference")
        expected = config.a2_gscale
        if experts.moe_config.is_act_and_mul:
            expected = config.g1_alphas * config.a2_gscale
        if not torch.equal(registered, expected):
            raise RuntimeError("nvfp4 g1_scale_c does not match the current scales")

def _restore_nvfp4_kernel_config_in_place(module, retained_kernel, retained_config):

    method = module.quant_method
    processing_config = method.moe_quant_config
    for name in ("a1_gscale", "a2_gscale"):
        retained = getattr(retained_config, name, None)
        current = getattr(processing_config, name, None)
        if not isinstance(retained, torch.Tensor) or not isinstance(current, torch.Tensor):
            raise RuntimeError(f"nvfp4 refit cannot restore derived scale {name}")
        if retained.shape != current.shape or retained.dtype != current.dtype:
            raise RuntimeError(
                f"nvfp4 refit re-derived {name} as {tuple(current.shape)}/{current.dtype}, "
                f"but the CUDA-graph config has {tuple(retained.shape)}/{retained.dtype}"
            )
        retained.copy_(current)

    method.moe_kernel = retained_kernel
    method.moe_quant_config = retained_config
    _attest_nvfp4_kernel_scale_references(module)

def _process_nvfp4_moe_params(module):
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w4a4_nvfp4,
    )

    original_convert = compressed_tensors_moe_w4a4_nvfp4.convert_to_nvfp4_moe_kernel_format

    def convert_to_nvfp4_moe_kernel_format(*args, **kwargs):
        return _restore_nvfp4_input_scales_in_place(module, original_convert(*args, **kwargs))

    retained_kernel = module.quant_method.moe_kernel
    retained_config = module.quant_method.moe_quant_config
    with (
        patch.object(
            compressed_tensors_moe_w4a4_nvfp4,
            "replace_parameter",
            _replace_nvfp4_parameter_in_place,
        ),
        patch.object(
            compressed_tensors_moe_w4a4_nvfp4,
            "convert_to_nvfp4_moe_kernel_format",
            convert_to_nvfp4_moe_kernel_format,
        ),
    ):
        module.quant_method.process_weights_after_loading(module)
    _restore_nvfp4_derived_params_in_place(module)
    _restore_nvfp4_kernel_config_in_place(module, retained_kernel, retained_config)
    leftover = getattr(module, _NVFP4_LIVE_ATTR, None) or {}
    delattr(module, _NVFP4_LIVE_ATTR)
    if leftover:
        raise RuntimeError(f"nvfp4 refit left {sorted(leftover)} un-reinstated")

def stage_nvfp4_moe_params_for_loading(model):

    from verl.utils.vllm.vllm_nvfp4_per_token_utils import is_nvfp4_per_token_method

    staged = []
    for module in model.modules():
        if not _is_nvfp4_fused_moe_module(module):
            continue
        if not is_nvfp4_per_token_method(module.quant_method):
            raise NotImplementedError("NVFP4 refit supports only per-token NVFP4 W4A4 routed experts")
        _stage_nvfp4_moe_params(module)
        staged.append(module)
    logger.info("Staged %d NVFP4 W4A4 MoE modules for in-place refit", len(staged))
    return staged

def process_nvfp4_moe_weights_after_loading(modules):
    for module in modules:
        _process_nvfp4_moe_params(module)
