# Modified for this distribution: reduced documentation and English text.
# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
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
import os
from dataclasses import dataclass
from typing import Any

import torch
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.optimizer import ChainedOptimizer
from megatron.core.parallel_state import get_global_memory_buffer
from megatron.core.transformer import MLATransformerConfig, TransformerConfig
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.multi_token_prediction import MTPLossLoggingHelper
from megatron.core.utils import get_attr_wrapped_model
from transformers import PretrainedConfig

from verl.utils.device import get_device_id, get_device_name, get_torch_device
from verl.utils.fs import local_mkdir_safe
from verl.workers.config import HFModelConfig, McoreEngineConfig

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

def get_model_config(model):
    return get_attr_wrapped_model(model, "config", allow_none=False)

def _assert_muon_layer_wise_ddp_supported() -> None:

    try:
        from megatron.core.optimizer.layer_wise_optimizer import (  # noqa: F401
            LayerWiseDistributedOptimizer,
            tag_params_for_buffer_routing,
        )
    except ImportError as exc:
        raise ValueError(
            "Muon layer-wise distributed optimizer requires Megatron-Core "
            "layer_wise_optimizer support. Upgrade megatron-core or disable "
            "use_layer_wise_distributed_optimizer."
        ) from exc
    try:
        DistributedDataParallelConfig(use_layer_wise_param_layout=True)
    except TypeError as exc:
        raise ValueError(
            "Muon layer-wise distributed optimizer requires DistributedDataParallelConfig."
            "use_layer_wise_param_layout. Upgrade megatron-core or disable "
            "use_layer_wise_distributed_optimizer."
        ) from exc

def wrap_model_chunks_with_layerwise_aware_ddp(
    model_chunks,
    tfconfig,
    *,
    use_distributed_optimizer: bool = True,
    use_layer_wise_distributed_optimizer: bool = False,
    override_ddp_config: dict | None = None,
):

    from megatron.core.distributed import (
        DistributedDataParallel as DDP,
    )
    from megatron.core.optimizer.layer_wise_optimizer import (
        LayerWiseDistributedOptimizer,
        tag_params_for_buffer_routing,
    )
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.utils import get_pg_size

    ddp_config_dict = {
        "use_distributed_optimizer": use_distributed_optimizer,
        "grad_reduce_in_fp32": True,
        "overlap_grad_reduce": False,
    }
    if override_ddp_config is not None:
        ddp_config_dict.update(override_ddp_config)
    ddp_config = DistributedDataParallelConfig(**ddp_config_dict)

    per_chunk_layouts = [None] * len(model_chunks)
    if use_layer_wise_distributed_optimizer:
        tag_params_for_buffer_routing(model_chunks)

        ddp_config.use_distributed_optimizer = True
        if ddp_config_dict.get("use_layer_wise_param_layout") is None:
            ddp_config.use_layer_wise_param_layout = True
        layout_pgs = ProcessGroupCollection.use_mpu_process_groups()
        assert layout_pgs.dp_cp is not None, "dp_cp process group required for LayerWise param layout"
        dp_size = get_pg_size(layout_pgs.dp_cp)
        expt_dp_size = get_pg_size(getattr(layout_pgs, "expt_dp", None))
        for i, chunk in enumerate(model_chunks):
            all_params = [p for p in chunk.parameters() if p.requires_grad]
            per_chunk_layouts[i] = LayerWiseDistributedOptimizer.compute_full_param_layout(
                all_params,
                ddp_config.bucket_size,
                dp_size,
                ddp_config,
                expert_data_parallel_world_size=expt_dp_size,
            )

    ddp_models = []
    for model_chunk_idx, (model_chunk, layout) in enumerate(zip(model_chunks, per_chunk_layouts, strict=True)):
        chunk_kwargs = {}
        if layout is not None:
            chunk_kwargs["full_param_layout"] = layout
        ddp_models.append(
            DDP(
                config=tfconfig,
                module=model_chunk,
                disable_bucketing=(model_chunk_idx > 0),
                ddp_config=ddp_config,
                **chunk_kwargs,
            )
        )
    for model_module in ddp_models:
        model_module.broadcast_params()
    return ddp_models

_HF_CONFIG_CHILD_NAMES = ("text_config", "language_config", "thinker_config", "model_config")

def _get_hf_text_config(hf_config: PretrainedConfig):
    get_text_config = getattr(hf_config, "get_text_config", None)
    if callable(get_text_config):
        text_config = get_text_config()
        if text_config is not None:
            return text_config
    return getattr(hf_config, "text_config", None)

def _iter_hf_config_tree(hf_config: PretrainedConfig):
    seen = set()

    def _visit(config):
        if id(config) in seen:
            return
        seen.add(id(config))

        text_config = _get_hf_text_config(config)
        if text_config is not None and text_config is not config:
            yield from _visit(text_config)

        for child_name in _HF_CONFIG_CHILD_NAMES:
            child_config = getattr(config, child_name, None)
            if child_config is not None and child_config is not text_config:
                yield from _visit(child_config)
        yield config

    yield from _visit(hf_config)

def get_hf_config_attr(hf_config: PretrainedConfig, attr_name: str) -> Any:

    text_config = _get_hf_text_config(hf_config)
    if text_config is not None:
        value = getattr(text_config, attr_name, None)
        if value is not None:
            return value

    for config in _iter_hf_config_tree(hf_config):
        value = getattr(config, attr_name, None)
        if value is not None:
            return value
    raise AttributeError(f"{type(hf_config).__name__} has no nested {attr_name}.")

def get_hf_rope_theta(hf_config: PretrainedConfig) -> float:

    def _maybe_get_theta(config: Any) -> float | None:
        theta = getattr(config, "rope_theta", None)
        if theta is not None:
            return theta

        rope_parameters = getattr(config, "rope_parameters", None)
        if isinstance(rope_parameters, dict):
            if "rope_theta" in rope_parameters:
                return rope_parameters["rope_theta"]
            for value in rope_parameters.values():
                if isinstance(value, dict) and "rope_theta" in value:
                    return value["rope_theta"]
        return None

    for config in _iter_hf_config_tree(hf_config):
        theta = _maybe_get_theta(config)
        if theta is not None:
            return theta

    raise AttributeError(
        f"{type(hf_config).__name__} has no rope_theta and no rope_parameters['rope_theta'] — "
        "cannot determine RoPE base."
    )

@dataclass
class McoreModuleWrapperConfig:

    is_value_model: bool = False
    wrap_with_ddp: bool = True
    use_distributed_optimizer: bool = True
    use_layer_wise_distributed_optimizer: bool = False
    use_megatron_fsdp: bool = False

def make_megatron_module(
    wrap_config: McoreModuleWrapperConfig,
    hf_config: PretrainedConfig,
    bridge: Any = None,
    provider: Any = None,
    override_model_config: dict[str, Any] = None,
    override_ddp_config: dict[str, Any] = None,
    peft_cls: Any = None,
    peft_config: Any = None,
):
    try:
        hf_config.rope_theta = get_hf_rope_theta(hf_config)
    except AttributeError:

        pass

    if override_model_config is None:
        override_model_config = {}

    if bridge is None or provider is None:
        raise ValueError("Megatron-Bridge and its model provider are required")

    from verl.models.mcore.bridge import freeze_moe_router, make_value_model

    hidden_size = get_hf_config_attr(hf_config, "hidden_size")
    value_model_hook = make_value_model(hidden_size, provider.sequence_parallel)
    post_model_creation_callbacks = []
    if wrap_config.is_value_model:
        post_model_creation_callbacks.append(value_model_hook)
    if override_model_config.get("moe_config", {}).get("freeze_moe_router", False):
        post_model_creation_callbacks.append(freeze_moe_router)

    if peft_cls is not None:
        from megatron.bridge.peft.utils import create_peft_hook, load_peft_adapter_checkpoint

        from verl.utils.megatron_peft_utils import print_adapter_info

        provider.register_pre_wrap_hook(create_peft_hook(peft_cls, training=True))

        adapter_path = peft_config.get("adapter_path", None)
        if adapter_path:

            def adapter_checkpoint_hook(model):
                print(f"Loading adapter weights from: {adapter_path}")
                load_peft_adapter_checkpoint(
                    model,
                    adapter_path,
                    peft=peft_cls,
                    strict=False,
                )
                return model

            provider.register_pre_wrap_hook(adapter_checkpoint_hook)

        def peft_info_hook(model):
            if torch.distributed.get_rank() == 0:
                print_adapter_info(model)
            return model

        provider.register_pre_wrap_hook(peft_info_hook)

    for callback in post_model_creation_callbacks:
        provider.register_pre_wrap_hook(callback)

    layer_wise_ddp = wrap_config.wrap_with_ddp and wrap_config.use_layer_wise_distributed_optimizer
    if layer_wise_ddp:
        if wrap_config.use_megatron_fsdp:
            raise ValueError(
                "Muon layer-wise distributed optimizer is incompatible with Megatron FSDP. "
                "Set use_megatron_fsdp=False or disable use_layer_wise_distributed_optimizer."
            )
        _assert_muon_layer_wise_ddp_supported()

    try:
        from megatron.bridge.training.utils.config_utils import create_ddp_config

        ddp_config = create_ddp_config(
            wrap_with_ddp=wrap_config.wrap_with_ddp and not layer_wise_ddp,
            use_distributed_optimizer=wrap_config.use_distributed_optimizer,
            use_megatron_fsdp=wrap_config.use_megatron_fsdp,
            overrides=override_ddp_config,
        )
    except ImportError:
        ddp_config = None
        if wrap_config.wrap_with_ddp and not layer_wise_ddp:
            from megatron.bridge.training.config import DistributedDataParallelConfig

            ddp_config_dict = {
                "use_distributed_optimizer": wrap_config.use_distributed_optimizer,
            }
            if wrap_config.use_megatron_fsdp:
                ddp_config_dict["use_distributed_optimizer"] = True
                ddp_config_dict.setdefault("check_for_nan_in_grad", True)
                ddp_config_dict.setdefault("use_megatron_fsdp", True)
                ddp_config_dict.setdefault("data_parallel_sharding_strategy", "optim_grads_params")
                ddp_config_dict.setdefault("overlap_grad_reduce", True)
            if override_ddp_config is not None:
                ddp_config_dict.update(override_ddp_config)
            ddp_config = DistributedDataParallelConfig(**ddp_config_dict)
            ddp_config.finalize()

    model = provider.provide_distributed_model(
        wrap_with_ddp=wrap_config.wrap_with_ddp and not layer_wise_ddp,
        ddp_config=ddp_config,
        fp16=provider.fp16,
        bf16=provider.bf16,
        use_megatron_fsdp=wrap_config.use_megatron_fsdp,
    )

    if layer_wise_ddp:
        if not isinstance(model, list):
            model = [model]
        bridge_tf_config = get_model_config(model[0])
        model = wrap_model_chunks_with_layerwise_aware_ddp(
            model,
            bridge_tf_config,
            use_distributed_optimizer=wrap_config.use_distributed_optimizer,
            use_layer_wise_distributed_optimizer=True,
            override_ddp_config=override_ddp_config,
        )

    tf_config = get_model_config(model[0] if isinstance(model, list) else model)
    if isinstance(tf_config, MLATransformerConfig):

        from verl.models.mcore.patch import apply_patch

        apply_patch()
    return model, tf_config

try:
    from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel as _MegatronFSDP
    from megatron.core.distributed.fsdp.src.megatron_fsdp.megatron_fsdp import MegatronFSDP

    ALL_MODULE_WRAPPER_CLASSNAMES = (DDP, Float16Module, _MegatronFSDP, MegatronFSDP)
except ImportError:
    ALL_MODULE_WRAPPER_CLASSNAMES = (DDP, Float16Module)

def unwrap_model(model, module_instances=ALL_MODULE_WRAPPER_CLASSNAMES):
    return_list = True
    if not isinstance(model, list):
        model = [model]
        return_list = False
    unwrapped_model = []
    for model_module in model:
        while isinstance(model_module, module_instances):
            model_module = model_module.module
        unwrapped_model.append(model_module)
    if not return_list:
        return unwrapped_model[0]
    return unwrapped_model

def _can_safely_resize_storage(tensor: torch.Tensor) -> bool:

    return (

        tensor.storage().size() == tensor.numel()

        and tensor.storage_offset() == 0

        and tensor.is_contiguous()
    )

def _clear_te_fp8_weight_workspaces(model_chunk):

    cleared = 0
    for submodule in model_chunk.modules():
        workspaces = getattr(submodule, "_fp8_workspaces", None)
        if isinstance(workspaces, dict) and workspaces:
            cleared += len(workspaces)
            workspaces.clear()
    return cleared

@torch.no_grad()
def offload_megatron_model_to_cpu(models):

    for model_chunk in models:
        if isinstance(model_chunk, DDP):
            model_chunk_all_buffers = [model_chunk.buffers, model_chunk.expert_parallel_buffers]
            for buffers in model_chunk_all_buffers:
                for buffer in buffers:

                    if buffer.param_data.storage().size() > 0:

                        existing = getattr(buffer.param_data, "cpu_data", None)
                        if existing is None:
                            buffer.param_data.cpu_data = torch.empty(
                                buffer.param_data.size(),
                                dtype=buffer.param_data.dtype,
                                device="cpu",
                                pin_memory=True,
                            )
                            buffer.param_data_size = buffer.param_data.storage().size()
                        else:
                            assert existing.shape == buffer.param_data.shape, (
                                f"cpu_data shape {tuple(existing.shape)} != "
                                f"param_data shape {tuple(buffer.param_data.shape)}; "
                                "reallocating would reintroduce the 2x peak."
                            )
                            assert existing.dtype == buffer.param_data.dtype, (
                                f"cpu_data dtype {existing.dtype} != "
                                f"param_data dtype {buffer.param_data.dtype}; "
                                "reallocating would reintroduce the 2x peak."
                            )

                        buffer.param_data.cpu_data.copy_(buffer.param_data.data, non_blocking=False)
                        buffer.param_data.storage().resize_(0)

                    assert buffer.param_data_size == buffer.param_data.cpu_data.storage().size()

                    if buffer.grad_data.storage().size() > 0:

                        buffer.grad_data_size = buffer.grad_data.storage().size()
                        buffer.grad_data.storage().resize_(0)

            for param in model_chunk.module.parameters():
                if not param.requires_grad and param.device.type != "cpu":
                    param.data = param.data.to("cpu", non_blocking=True)
        else:

            for _, param in model_chunk.named_parameters():
                old_data = param.data
                param.data = param.data.to("cpu")
                if _can_safely_resize_storage(old_data):
                    old_data.storage().resize_(0)
                if param.grad is not None:
                    old_grad = param.grad
                    param.grad = param.grad.to("cpu")
                    if _can_safely_resize_storage(old_grad):
                        old_grad.storage().resize_(0)

        cleared = _clear_te_fp8_weight_workspaces(model_chunk)
        if cleared:
            logger.debug("Cleared %d TE FP8 weight workspaces on offload", cleared)

    get_torch_device().empty_cache()

@torch.no_grad()
def load_megatron_model_to_gpu(models, load_grad=True, load_frozen_params=True):

    for model_chunk in models:
        if isinstance(model_chunk, DDP):
            model_chunk_all_buffers = [model_chunk.buffers, model_chunk.expert_parallel_buffers]
            for buffers in model_chunk_all_buffers:
                for buffer in buffers:

                    if load_grad and hasattr(buffer, "grad_data_size"):
                        current_storage_size = buffer.grad_data.storage().size()
                        if current_storage_size == 0 or current_storage_size == buffer.grad_data_size:
                            buffer.grad_data.storage().resize_(buffer.grad_data_size)
                            buffer.grad_data.zero_()
                        else:

                            buffer.grad_data.zero_()

                    if buffer.param_data.storage().size() == 0:
                        buffer.param_data.storage().resize_(buffer.param_data_size)

                        buffer.param_data.copy_(buffer.param_data.cpu_data, non_blocking=True)

            if load_frozen_params:
                device_id = get_device_id()
                for param in model_chunk.module.parameters():
                    if not param.requires_grad and param.device.type == "cpu":
                        param.data = param.data.to(device_id, non_blocking=True)
        else:

            device_id = get_device_id()
            for _, param in model_chunk.named_parameters():
                param.data = param.data.to(device_id, non_blocking=True)
                if param.grad is not None:
                    param.grad = param.grad.to(device_id, non_blocking=True)
    get_torch_device().empty_cache()

@torch.no_grad()
def offload_megatron_copy_params(optimizers):

    def _iter_opts(opt):
        if isinstance(opt, ChainedOptimizer):
            return opt.chained_optimizers
        return [opt]

    def offload_tensor_to_cpu(tensor):
        if tensor is None:
            return
        tensor.data = tensor.data.to("cpu", non_blocking=True)

    def offload_group_to_cpu(group):
        if group is None:
            return

        if isinstance(group, list):
            for param_group in group:
                if isinstance(param_group, list):
                    for param in param_group:
                        offload_tensor_to_cpu(param)
                else:
                    offload_tensor_to_cpu(param_group)
        else:
            offload_tensor_to_cpu(group)

    for _opt in _iter_opts(optimizers):
        if hasattr(_opt, "shard_fp32_from_float16_groups"):
            offload_group_to_cpu(_opt.shard_fp32_from_float16_groups)

@torch.no_grad()
def load_megatron_copy_params(optimizers):

    def _iter_opts(opt):
        if isinstance(opt, ChainedOptimizer):
            return opt.chained_optimizers
        return [opt]

    def load_tensor_to_gpu(tensor):
        if tensor is None:
            return
        device_id = get_device_id()
        tensor.data = tensor.data.to(device_id, non_blocking=True)

    def load_group_to_gpu(group):
        if group is None:
            return

        if isinstance(group, list):
            for param_group in group:
                if isinstance(param_group, list):
                    for param in param_group:
                        load_tensor_to_gpu(param)
                else:
                    load_tensor_to_gpu(param_group)
        else:
            load_tensor_to_gpu(group)

    for _opt in _iter_opts(optimizers):
        if hasattr(_opt, "shard_fp32_from_float16_groups"):
            load_group_to_gpu(_opt.shard_fp32_from_float16_groups)

@torch.no_grad()
def offload_megatron_optimizer(optimizers):

    def _iter_opts(opt):
        if isinstance(opt, ChainedOptimizer):
            return opt.chained_optimizers
        return [opt]

    for _opt in _iter_opts(optimizers):
        offload_megatron_copy_params(_opt)

        if _opt.optimizer is not None:

            if not all(
                hasattr(_opt.optimizer, attr) for attr in ("sub_optimizers", "inner_param_to_orig_param", "state")
            ):
                opt_state_dict_values = _opt.optimizer.state.values()
                for v in opt_state_dict_values:
                    if "exp_avg" in v:
                        v["exp_avg"] = v["exp_avg"].to("cpu", non_blocking=True)
                    if "exp_avg_sq" in v:
                        v["exp_avg_sq"] = v["exp_avg_sq"].to("cpu", non_blocking=True)

                    if "master_param" in v:
                        v["master_param"] = v["master_param"].to("cpu", non_blocking=True)

        try:

            from transformer_engine.pytorch.module.base import _dummy_wgrads

            _dummy_wgrads.clear()
        except ImportError:
            pass

        get_global_memory_buffer().buffer.clear()

        get_torch_device().empty_cache()

@torch.no_grad()
def load_megatron_optimizer(optimizers):
    def _iter_opts(opt):
        if isinstance(opt, ChainedOptimizer):
            return opt.chained_optimizers
        return [opt]

    for _opt in _iter_opts(optimizers):
        load_megatron_copy_params(_opt)

        if _opt.optimizer is not None:

            if hasattr(_opt.optimizer, "_move_new_state_to_right_device"):
                _opt.optimizer._move_new_state_to_right_device()
            else:
                opt_state_dict_values = _opt.optimizer.state.values()
                for v in opt_state_dict_values:
                    if "exp_avg" in v:
                        v["exp_avg"] = v["exp_avg"].to(get_device_id(), non_blocking=True)
                    if "exp_avg_sq" in v:
                        v["exp_avg_sq"] = v["exp_avg_sq"].to(get_device_id(), non_blocking=True)

                    if "master_param" in v:
                        v["master_param"] = v["master_param"].to(get_device_id(), non_blocking=True)
        get_torch_device().empty_cache()

_MODEL_SUBDIR = "model"
_OPTIMIZER_SUBDIR = "optimizer"
_EXTRA_SUBDIR = "extra"
_DIST_CKPT_SUBDIR = "dist_ckpt"
_HUGGINGFACE_SUBDIR = "huggingface"

def get_model_checkpoint_path(checkpoint_path):

    local_mkdir_safe(checkpoint_path)
    p = os.path.join(checkpoint_path, _MODEL_SUBDIR)
    local_mkdir_safe(p)
    return p

def get_optimizer_checkpoint_path(checkpoint_path):

    local_mkdir_safe(checkpoint_path)
    p = os.path.join(checkpoint_path, _OPTIMIZER_SUBDIR)
    local_mkdir_safe(p)
    return p

def get_extra_checkpoint_path(checkpoint_path):

    local_mkdir_safe(checkpoint_path)
    p = os.path.join(checkpoint_path, _EXTRA_SUBDIR)
    local_mkdir_safe(p)
    return p

def get_model_dist_checkpoint_path(checkpoint_path):

    p = os.path.join(get_model_checkpoint_path(checkpoint_path), _DIST_CKPT_SUBDIR)
    local_mkdir_safe(p)
    return p

def get_optimizer_dist_checkpoint_path(checkpoint_path):

    p = os.path.join(get_optimizer_checkpoint_path(checkpoint_path), _DIST_CKPT_SUBDIR)
    local_mkdir_safe(p)
    return p

def get_extra_dist_checkpoint_path(checkpoint_path):

    p = os.path.join(get_extra_checkpoint_path(checkpoint_path), _DIST_CKPT_SUBDIR)
    local_mkdir_safe(p)
    return p

def get_hf_model_checkpoint_path(checkpoint_path):

    p = os.path.join(get_model_checkpoint_path(checkpoint_path), _HUGGINGFACE_SUBDIR)
    local_mkdir_safe(p)
    return p

def get_transformer_config_checkpoint_path(checkpoint_path):

    os.makedirs(checkpoint_path, exist_ok=True)
    return os.path.join(checkpoint_path, "transformer_config.json")

def get_checkpoint_contents_manifest_path(checkpoint_path):

    os.makedirs(checkpoint_path, exist_ok=True)
    return os.path.join(checkpoint_path, "ckpt_contents.json")

def get_legacy_dist_checkpoint_path(checkpoint_path):
    return os.path.join(checkpoint_path, _DIST_CKPT_SUBDIR)

def get_legacy_hf_model_checkpoint_path(checkpoint_path):
    return os.path.join(checkpoint_path, _HUGGINGFACE_SUBDIR)

def get_dist_checkpoint_path(checkpoint_path):  # pragma: no cover - back-compat shim

    raise RuntimeError(
        "get_dist_checkpoint_path is deprecated. The Megatron checkpoint layout "
        "now splits optimizer/extra/(model) into separate directories. Use the "
        "explicit helpers: get_model_dist_checkpoint_path, "
        "get_optimizer_dist_checkpoint_path, get_extra_dist_checkpoint_path. "
        "To migrate an old checkpoint, run scripts/migrate_megatron_checkpoint_layout.py."
    )

def get_transformer_layer_offset(pipeline_rank, vp_stage, config: TransformerConfig):

    has_vp_stage = (
        inspect.signature(parallel_state.is_pipeline_first_stage).parameters.get("vp_stage", None) is not None
    )
    extra_kwargs = {} if not has_vp_stage else {"ignore_virtual": False, "vp_stage": vp_stage}

    if config.pipeline_model_parallel_size > 1:
        if hasattr(config, "pipeline_model_parallel_layout") and config.pipeline_model_parallel_layout:
            from megatron.core.transformer.enums import LayerType

            offset = config.pipeline_model_parallel_layout.get_layer_offset(
                layer_type=LayerType.decoder, vp_stage=vp_stage
            )
        elif (
            config.num_layers_in_first_pipeline_stage is not None
            or config.num_layers_in_last_pipeline_stage is not None
        ):

            middle_pipeline_stages = config.pipeline_model_parallel_size
            middle_pipeline_stages -= sum(
                [
                    1 if x is not None else 0
                    for x in (
                        config.num_layers_in_first_pipeline_stage,
                        config.num_layers_in_last_pipeline_stage,
                    )
                ]
            )

            num_layers_in_first_pipeline_stage = (
                0 if config.num_layers_in_first_pipeline_stage is None else config.num_layers_in_first_pipeline_stage
            )
            num_layers_in_last_pipeline_stage = (
                0 if config.num_layers_in_last_pipeline_stage is None else config.num_layers_in_last_pipeline_stage
            )

            middle_num_layers = (
                config.num_layers - num_layers_in_first_pipeline_stage - num_layers_in_last_pipeline_stage
            )

            if (vp_size := config.virtual_pipeline_model_parallel_size) is not None:
                assert vp_stage is not None, "vp_stage must be provided if virtual pipeline model parallel size is set"

                num_layers_per_virtual_model_chunk_in_first_pipeline_stage = (
                    0
                    if config.num_layers_in_first_pipeline_stage is None
                    else config.num_layers_in_first_pipeline_stage // vp_size
                )

                num_layers_per_virtual_model_chunk_in_last_pipeline_stage = (
                    0
                    if config.num_layers_in_last_pipeline_stage is None
                    else config.num_layers_in_last_pipeline_stage // vp_size
                )

                num_layers_per_vritual_model_chunk_in_middle_pipeline_stage = middle_num_layers // vp_size

                total_virtual_chunks = (
                    num_layers_per_virtual_model_chunk_in_first_pipeline_stage
                    + num_layers_per_vritual_model_chunk_in_middle_pipeline_stage
                    + num_layers_per_virtual_model_chunk_in_last_pipeline_stage
                )

                if pipeline_rank == 0:
                    offset = vp_stage * total_virtual_chunks
                else:
                    offset = (
                        vp_stage * total_virtual_chunks
                        + num_layers_per_virtual_model_chunk_in_first_pipeline_stage
                        + (pipeline_rank - 1)
                        * (num_layers_per_vritual_model_chunk_in_middle_pipeline_stage // middle_pipeline_stages)
                    )
            else:
                if middle_pipeline_stages > 0:
                    num_layers_per_pipeline_rank = middle_num_layers // middle_pipeline_stages
                else:
                    num_layers_per_pipeline_rank = 0

                middle_pipeline_rank = (
                    pipeline_rank if config.num_layers_in_first_pipeline_stage is None else pipeline_rank - 1
                )

                if pipeline_rank == 0:
                    offset = 0
                else:
                    offset = (middle_pipeline_rank * num_layers_per_pipeline_rank) + num_layers_in_first_pipeline_stage
        else:
            num_layers = config.num_layers

            if config.account_for_embedding_in_pipeline_split:
                num_layers += 1

            if config.account_for_loss_in_pipeline_split:
                num_layers += 1

            num_layers_per_pipeline_rank = num_layers // config.pipeline_model_parallel_size

            if (vp_size := config.virtual_pipeline_model_parallel_size) is not None:
                assert vp_stage is not None, "vp_stage must be provided if virtual pipeline model parallel size is set"

                num_layers_per_virtual_rank = num_layers_per_pipeline_rank // vp_size
                total_virtual_chunks = num_layers // vp_size
                offset = vp_stage * total_virtual_chunks + (pipeline_rank * num_layers_per_virtual_rank)

                if config.account_for_embedding_in_pipeline_split and not parallel_state.is_pipeline_first_stage(
                    **extra_kwargs
                ):
                    offset -= 1
            else:
                offset = pipeline_rank * num_layers_per_pipeline_rank

                if config.account_for_embedding_in_pipeline_split and not parallel_state.is_pipeline_first_stage(
                    **extra_kwargs
                ):
                    offset -= 1
    else:
        offset = 0
    return offset

def register_megatron_training_hooks(model: list[torch.nn.Module], optimizer):
    from megatron.core.distributed import finalize_model_grads
    from megatron.core.utils import get_model_config

    try:
        from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel as megatron_FSDP
    except ImportError:
        megatron_FSDP = DDP

    for one_model in model:
        config = get_model_config(one_model)
        config.grad_scale_func = optimizer.scale_loss
        config.finalize_model_grads_func = finalize_model_grads

        overlap_param_gather = getattr(optimizer.config, "overlap_param_gather", False)
        overlap_grad_reduce = getattr(one_model.ddp_config, "overlap_grad_reduce", False)
        align_grad_reduce = True
        align_param_gather = getattr(one_model.ddp_config, "align_param_gather", False)

        if isinstance(model[0], megatron_FSDP | DDP) and overlap_grad_reduce:
            assert config.no_sync_func is None, (
                "When overlap_grad_reduce is True, config.no_sync_func must be None; "
                "a custom no_sync_func is not supported when overlapping grad-reduce"
            )
            config.no_sync_func = [model_chunk.no_sync for model_chunk in model]
            if len(model) == 1:
                config.no_sync_func = config.no_sync_func[0]
            if align_grad_reduce:
                config.grad_sync_func = [model_chunk.start_grad_sync for model_chunk in model]
                if len(model) == 1:
                    config.grad_sync_func = config.grad_sync_func[0]
        if overlap_param_gather and align_param_gather:
            config.param_sync_func = [model_chunk.start_param_sync for model_chunk in model]
            if len(model) == 1:
                config.param_sync_func = config.param_sync_func[0]

def mapping_string_to_attn_backend(args: dict) -> dict:
    if "attention_backend" in args and isinstance(args["attention_backend"], str):
        from megatron.core.transformer.enums import AttnBackend

        args["attention_backend"] = AttnBackend[args["attention_backend"]]
    return args

def get_megatron_mtp_loss(n_micro_batch):

    tracker = MTPLossLoggingHelper.tracker
    uses_global_token_mean = "loss_sums" in tracker and tracker.get("calculate_per_token_loss", True)
    mtp_loss_scale = 1.0 if uses_global_token_mean else 1.0 / n_micro_batch

    total_loss_dict = {}

    MTPLossLoggingHelper.track_mtp_metrics(
        loss_scale=mtp_loss_scale, iteration=0, writer=None, wandb_writer=None, total_loss_dict=total_loss_dict
    )

    output = {}
    if total_loss_dict:
        for key, value in total_loss_dict.items():

            formatted_key = f"mtp_losses/{key.replace(' ', '_')}"

            output[formatted_key] = value.cpu().item()
    return output

def get_megatron_module_device(models: list[Any]) -> str:
    if not models:
        return "cpu"

    model_chunk = models[0]
    if not model_chunk.buffers or not isinstance(model_chunk.buffers, list):
        try:
            module = getattr(model_chunk, "module", model_chunk)
            return next(module.parameters()).device.type
        except StopIteration:
            return "cpu"

    buffer = model_chunk.buffers[0]
    if buffer.param_data is None:

        try:
            return next(model_chunk.module.parameters()).device.type
        except StopIteration:
            return "cpu"
    if buffer.param_data.storage().size() == 0:
        return "cpu"
    else:
        return get_device_name()

def _get_mtp_num_layers(hf_config):

    if hasattr(hf_config, "num_nextn_predict_layers") and hf_config.num_nextn_predict_layers > 0:
        return hf_config.num_nextn_predict_layers
    if hasattr(hf_config, "mtp_num_hidden_layers") and hf_config.mtp_num_hidden_layers > 0:
        return hf_config.mtp_num_hidden_layers
    if hasattr(hf_config, "text_config") and hasattr(hf_config.text_config, "mtp_num_hidden_layers"):
        if hf_config.text_config.mtp_num_hidden_layers > 0:
            return hf_config.text_config.mtp_num_hidden_layers
    return 0

def _set_mtp_num_layers(hf_config, value: int):

    if hasattr(hf_config, "num_nextn_predict_layers"):
        hf_config.num_nextn_predict_layers = value
    if hasattr(hf_config, "mtp_num_hidden_layers"):
        hf_config.mtp_num_hidden_layers = value
    if hasattr(hf_config, "text_config") and hasattr(hf_config.text_config, "mtp_num_hidden_layers"):
        hf_config.text_config.mtp_num_hidden_layers = value

def check_mtp_config(model_config: HFModelConfig, engine_config: McoreEngineConfig):

    hf_config = model_config.hf_config
    mtp_num_layers = _get_mtp_num_layers(hf_config)
    has_mtp = mtp_num_layers > 0
    enable_mtp = model_config.mtp.enable

    if not enable_mtp:
        _set_mtp_num_layers(hf_config, 0)

        engine_config.override_transformer_config["mtp_num_layers"] = None
        engine_config.override_transformer_config.pop("mtp_loss_scaling_factor", None)

        pipeline_layout = engine_config.override_transformer_config.get("pipeline_model_parallel_layout")
        if pipeline_layout is not None:
            from megatron.core.transformer.enums import LayerType
            from megatron.core.transformer.pipeline_parallel_layer_layout import PipelineParallelLayerLayout

            if not isinstance(pipeline_layout, PipelineParallelLayerLayout):
                pipeline_layout = PipelineParallelLayerLayout(
                    pipeline_layout, engine_config.pipeline_model_parallel_size
                )

            engine_config.override_transformer_config["pipeline_model_parallel_layout"] = [
                [layer.name for layer in pipeline_layout.layout[pp_rank][vp_rank] if layer != LayerType.mtp]
                for vp_rank in range(pipeline_layout.virtual_pipeline_model_parallel_size)
                for pp_rank in range(pipeline_layout.pipeline_model_parallel_size)
            ]
        return

    elif enable_mtp and not has_mtp:
        raise ValueError("enable mtp while model has no mtp layer, please use a model with mtp layer")
    elif enable_mtp and has_mtp:
        if "mtp_loss_scaling_factor" not in engine_config.override_transformer_config:
            engine_config.override_transformer_config["mtp_loss_scaling_factor"] = (
                model_config.mtp.mtp_loss_scaling_factor
            )
    return

def patch_engine_mtp(module, model_config):

    logger.warning("Applying mtp patch...")
    from verl.models.mcore.mtp_patch import (
        patch_mtp_layer_checkpointed_forward,
        patch_mtp_layer_get_embeddings,
        patch_postprocess,
    )

    print(module)

    modules = module if isinstance(module, list) else [module]
    for m in modules:
        patch_postprocess(m)
        patch_mtp_layer_checkpointed_forward(m)
        if model_config.mtp.detach_encoder:
            patch_mtp_layer_get_embeddings(m)

@torch.no_grad()
def copy_megatron_model_to_cpu(models):

    cpu_state = {}

    for model_idx, model_chunk in enumerate(models):
        if isinstance(model_chunk, DDP):

            model_chunk_all_buffers = [model_chunk.buffers, model_chunk.expert_parallel_buffers]
            buffer_states = []

            for buffers in model_chunk_all_buffers:
                buffer_list = []
                for buffer in buffers:
                    buffer_state = {}

                    if buffer.param_data.storage().size() > 0:
                        buffer_state["param_data"] = buffer.param_data.data.cpu().clone().pin_memory()
                    else:
                        buffer_state["param_data"] = buffer.param_data.cpu_data.clone().pin_memory()

                    buffer_list.append(buffer_state)
                buffer_states.append(buffer_list)

            cpu_state[f"model_chunk_{model_idx}"] = {"buffer_states": buffer_states, "is_ddp": True}
        else:

            model_state = {}
            for name, param in model_chunk.named_parameters():
                param_state = {"data": param.data.cpu().clone().pin_memory()}
                model_state[name] = param_state

            cpu_state[f"model_chunk_{model_idx}"] = {"model_state": model_state, "is_ddp": False}

    return cpu_state

@torch.no_grad()
def restore_megatron_model_from_cpu(models, cpu_state):

    for model_idx, model_chunk in enumerate(models):
        chunk_key = f"model_chunk_{model_idx}"
        if chunk_key not in cpu_state:
            continue

        chunk_state = cpu_state[chunk_key]

        if chunk_state["is_ddp"] and isinstance(model_chunk, DDP):

            model_chunk_all_buffers = [model_chunk.buffers, model_chunk.expert_parallel_buffers]
            buffer_states = chunk_state["buffer_states"]

            for buffers, buffer_list in zip(model_chunk_all_buffers, buffer_states, strict=False):
                for buffer, buffer_state in zip(buffers, buffer_list, strict=False):

                    if "param_data" in buffer_state:
                        if buffer.param_data.storage().size() > 0:
                            buffer.param_data.data.copy_(buffer_state["param_data"].to(buffer.param_data.device))
                        else:
                            buffer.param_data.cpu_data.copy_(buffer_state["param_data"])

        elif not chunk_state["is_ddp"] and not isinstance(model_chunk, DDP):

            model_state = chunk_state["model_state"]
            for name, param in model_chunk.named_parameters():
                if name in model_state:
                    param_state = model_state[name]
                    param.data.copy_(param_state["data"].to(param.device))
