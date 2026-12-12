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

import fnmatch
from typing import Any, Mapping

from verl.utils.megatron.low_precision import bf16_layer_indices, hf_config_get, text_config

ROUTED_EXPERT_PATTERNS = ("*.mlp.experts.*linear_fc1", "*.mlp.experts.*linear_fc2")

def is_routed_expert_module(module_path: str) -> bool:

    return any(fnmatch.fnmatch(module_path, pattern) for pattern in ROUTED_EXPERT_PATTERNS)

def real_nvfp4_enabled(override_transformer_config: Mapping[str, Any]) -> bool:

    fp4 = override_transformer_config.get("fp4")
    if not fp4:
        return False
    fp4_recipe = override_transformer_config.get("fp4_recipe") or "nvfp4"
    if fp4 != "e2m1" or fp4_recipe != "nvfp4":
        raise ValueError(f"FP4 training supports fp4='e2m1' with fp4_recipe='nvfp4', got {fp4!r}/{fp4_recipe!r}")
    return True

def real_nvfp4_quant_recipe_config(num_layers: int, num_layers_at_start: int, num_layers_at_end: int) -> dict:

    def glob(config: str, pattern: str) -> dict:
        return {"config": config, "type": "glob", "pattern": pattern, "enabled": True}

    matchers = {
        f"layer_{index}_bf16": glob("bf16", f"*.layers.{index}.*")
        for index in bf16_layer_indices(num_layers, num_layers_at_start, num_layers_at_end)
    }
    matchers["experts_fc1_nvfp4"] = glob("nvfp4", ROUTED_EXPERT_PATTERNS[0])
    matchers["experts_fc2_nvfp4"] = glob("nvfp4", ROUTED_EXPERT_PATTERNS[1])
    matchers["other_bf16"] = glob("bf16", "*")
    return {
        "configs": {
            "bf16": {"transformer_engine_config_type": "TEQuantizationParams", "training_recipe": {}},
            "nvfp4": {
                "transformer_engine_config_type": "TEQuantizationParams",

                "training_recipe": {"fp4_quantization_recipe": "nvfp4", "override_nonquantized_autocast": True},
            },
        },
        "matchers": matchers,
    }

def validate_real_nvfp4_model_contract(hf_config: Any) -> None:

    decoder = text_config(hf_config)
    num_experts = int(hf_config_get(decoder, "num_experts") or hf_config_get(decoder, "n_routed_experts") or 0)
    if num_experts <= 0:
        raise ValueError(
            "real_nvfp4 requires a routed-expert MoE model; this config declares no experts "
            "(looked for num_experts / n_routed_experts)"
        )

def validate_real_nvfp4_parallelism(*, pipeline_size: int, virtual_pipeline_size: int | None) -> None:

    if pipeline_size != 1 or virtual_pipeline_size not in (None, 1):
        raise ValueError(
            "real_nvfp4 currently requires pipeline_model_parallel_size=1 and no virtual pipeline splitting; "
            "layer precision and local attestation use global layer indices, got pp="
            f"{pipeline_size} vpp={virtual_pipeline_size}"
        )

BACKWARD_OVERRIDES = ("dequantized", "high_precision")

def validate_real_nvfp4_te_recipe(recipe: Any) -> None:

    expected = {
        "row_scaled_activation": True,
        "disable_rht": True,
        "disable_stochastic_rounding": True,
        "disable_2d_quantization": True,

        "nvfp4_4over6": "none",
        "nvfp4_4over6_e4m3_use_256": "all",
        "nvfp4_4over6_err_mode": "MAE",
    }
    mismatches = {
        name: {"expected": wanted, "actual": getattr(recipe, name, None)}
        for name, wanted in expected.items()
        if getattr(recipe, name, None) != wanted
    }
    for group_name in ("fp4_quant_fwd_inp", "fp4_quant_fwd_weight", "fp4_quant_bwd_grad"):
        group = getattr(recipe, group_name, None)
        for field_name in ("random_hadamard_transform", "stochastic_rounding", "fp4_2d_quantization"):
            actual = getattr(group, field_name, None)
            if actual is not False:
                mismatches[f"{group_name}.{field_name}"] = {"expected": False, "actual": actual}
    backward_override = getattr(recipe, "backward_override", None)
    if backward_override not in BACKWARD_OVERRIDES:
        mismatches["backward_override"] = {"expected": BACKWARD_OVERRIDES, "actual": backward_override}
    if mismatches:
        raise RuntimeError(f"real_nvfp4 Transformer Engine recipe drifted: {mismatches}")

def check_nvfp4_per_token_rollout(
    rollout_config: Any, quantization_config: Any, compilation_config: dict, engine_kwargs: dict
) -> None:

    from verl.utils.qat.compressed_tensors import is_nvfp4_per_token_config

    if not is_nvfp4_per_token_config(quantization_config):
        return
    dp = rollout_config.data_parallel_size

    if dp != 1 or engine_kwargs.get("enable_eplb", False):
        raise ValueError(f"Per-token NVFP4 rollout requires data_parallel_size=1 and no EPLB, got dp={dp}")

    context_parallel = {
        key: engine_kwargs.get(key, 1) or 1 for key in ("decode_context_parallel_size", "prefill_context_parallel_size")
    }
    if any(size > 1 for size in context_parallel.values()):
        raise ValueError(f"Per-token NVFP4 rollout does not support context parallelism, got {context_parallel}")
    mtp = rollout_config.mtp
    if mtp is not None and mtp.enable and mtp.enable_rollout:
        raise ValueError("Per-token NVFP4 rollout does not support speculative decoding/MTP")
    checkpoint_backend = getattr(rollout_config.checkpoint_engine, "backend", None)
    if checkpoint_backend != "naive":
        raise ValueError(
            f"Per-token NVFP4 refits through the colocated naive IPC checkpoint backend, got {checkpoint_backend!r}"
        )
    compilation_config.setdefault("cudagraph_mode", "FULL_DECODE_ONLY")
    if compilation_config["cudagraph_mode"] != "FULL_DECODE_ONLY":
        raise ValueError("Per-token NVFP4 rollout requires compilation_config['cudagraph_mode']=FULL_DECODE_ONLY")
