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
import ctypes
import dataclasses
import functools
import json
import logging
import os
import platform
import signal
import threading
from collections.abc import Mapping
from types import MethodType
from typing import Any, Literal, Optional, get_args

import torch
from vllm.outputs import RequestOutput

from verl.utils.device import get_device_name, is_npu_available
from verl.utils.vllm import TensorLoRARequest, VLLMHijack, resolve_weight_name
from verl.utils.vllm.patch import patch_vllm_moe_model_weight_loader
from verl.utils.vllm.rocm_vllm_moe_expert_map import restore_moe_expert_maps
from verl.utils.vllm.vllm_quant_utils import (
    apply_vllm_quant_patches,
    configure_fp8_ignored_layers_match_mode,
    is_quantized_model,
    load_quanted_weights,
    prepare_quanted_weights_for_loading,
    process_quanted_weights_after_loading,
)
from verl.utils.vllm.vllm_unquant_utils import fold_unquantized_moe_params, stage_unquantized_moe_params
from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightReceiver
from verl.workers.rollout.vllm_rollout.weight_update_utils import (
    apply_buffer_updates,
    drop_tied_alias_updates,
    split_buffer_updates,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

VLLM_LORA_INT_ID = 123
VLLM_LORA_NAME = "123"
VLLM_LORA_PATH = "simon_lora_path"

VLLM_ASCEND_REQUIRED_ENV_VARS = {"VLLM_ALL2ALL_BACKEND": "flashinfer_all2allv", "VLLM_ASCEND_ENABLE_NZ": "0"}

def _resolve_vllm_weight_sync_local_rank(worker_local_rank: int, parallel_config: Any) -> int:
    worker_local_rank = int(worker_local_rank)
    if parallel_config is None:
        return worker_local_rank

    tp_size = max(int(getattr(parallel_config, "tensor_parallel_size", 1) or 1), 1)
    dp_size = int(getattr(parallel_config, "data_parallel_size", 1) or 1)
    dp_local_size = int(getattr(parallel_config, "data_parallel_size_local", 1) or 1)
    if dp_size <= 1 and dp_local_size <= 1:
        return worker_local_rank

    dp_local_rank = getattr(parallel_config, "data_parallel_rank_local", None)
    if dp_local_rank is None:
        dp_rank = getattr(parallel_config, "data_parallel_rank", None)
        if dp_rank is None:
            dp_rank = getattr(parallel_config, "data_parallel_index", None)
        if dp_rank is not None and dp_local_size > 0:
            dp_local_rank = int(dp_rank) % dp_local_size

    if dp_local_rank is None:
        return worker_local_rank

    tp_rank = worker_local_rank % tp_size
    return int(dp_local_rank) * tp_size + tp_rank

def set_death_signal():

    if platform.system() != "Linux":
        return
    libc = ctypes.CDLL("libc.so.6")
    libc.prctl(1, signal.SIGKILL)
    if os.getppid() == 1:
        os.kill(os.getpid(), signal.SIGKILL)

def get_vllm_max_lora_rank(lora_rank: int):

    assert lora_rank > 0, f"lora_rank must be greater than 0, get {lora_rank}"

    try:
        from vllm.config.lora import MaxLoRARanks
    except Exception:

        MaxLoRARanks = Literal[1, 8, 16, 32, 64, 128, 256, 320, 512]

    vllm_max_lora_ranks = sorted(get_args(MaxLoRARanks))
    if lora_rank > vllm_max_lora_ranks[-1]:
        raise ValueError(f"lora_rank must be less than or equal to {vllm_max_lora_ranks[-1]}, but got {lora_rank}")

    for rank in vllm_max_lora_ranks:
        if lora_rank <= rank:
            return rank

def monkey_patch_compute_logits(model, vocab_size: int, banned_token_ids: Optional[list[int]] = None):

    original_compute_logits = model.compute_logits

    banned_index = torch.tensor(banned_token_ids, dtype=torch.long) if banned_token_ids else None

    def compute_logits(
        self,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        nonlocal banned_index

        logits = original_compute_logits(*args, **kwargs)
        logits[..., vocab_size:] = float("-inf")
        if banned_index is not None:
            if banned_index.device != logits.device:
                banned_index = banned_index.to(logits.device)
            logits.index_fill_(-1, banned_index, float("-inf"))
        return logits

    model.compute_logits = MethodType(compute_logits, model)

class vLLMColocateWorkerExtension:

    _nvfp4_per_token_config = None

    def __new__(cls, **kwargs):
        set_death_signal()

        if os.environ.get("VERL_FULL_DETERMINISM", "0") == "1":
            from verl.workers.engine.utils import enable_full_determinism

            verl_seed = os.environ.get("VERL_SEED")
            if verl_seed is not None:
                enable_full_determinism(seed=int(verl_seed))

        VLLMHijack.hijack()
        vllm_config = kwargs.get("vllm_config")
        weight_transfer_config = getattr(vllm_config, "weight_transfer_config", None)
        if getattr(weight_transfer_config, "backend", None) == "verl_delta_ipc":
            from verl.workers.rollout.vllm_rollout.delta_weight_transfer import (
                register_verl_delta_weight_transfer_engine,
            )

            register_verl_delta_weight_transfer_engine()

        nvfp4_per_token_config = None
        if is_quantized_model(vllm_config):
            from verl.utils.vllm.vllm_nvfp4_per_token_utils import nvfp4_per_token_quantization_config

            configure_fp8_ignored_layers_match_mode(vllm_config)
            apply_vllm_quant_patches()
            nvfp4_per_token_config = nvfp4_per_token_quantization_config(vllm_config)

        if is_npu_available:
            for k in VLLM_ASCEND_REQUIRED_ENV_VARS:
                if k not in os.environ:
                    os.environ[k] = VLLM_ASCEND_REQUIRED_ENV_VARS[k]

        instance = super().__new__(cls)
        instance._nvfp4_per_token_config = nvfp4_per_token_config
        return instance

    def _get_drafter_model(self):

        drafter = getattr(self.model_runner, "drafter", None)
        return drafter.model if drafter is not None and hasattr(drafter, "model") else None

    def _get_draft_model_config(self):

        spec = self.model_runner.vllm_config.speculative_config
        return spec.draft_model_config if spec is not None and spec.draft_model_config is not None else None

    def _use_mtp_drafter_weight_sync(self):

        spec = self.model_runner.vllm_config.speculative_config
        return spec is not None and spec.method == "mtp" and self._get_drafter_model() is not None

    def _iter_all_models(self):

        yield self.model_runner.model
        if self._use_mtp_drafter_weight_sync():
            yield self._get_drafter_model()

    def _iter_all_models_with_config(self):

        yield self.model_runner.model, self.model_runner.vllm_config.model_config
        if self._use_mtp_drafter_weight_sync():
            draft_cfg = self._get_draft_model_config()
            if draft_cfg is not None:
                yield self._get_drafter_model(), draft_cfg

    def monkey_patch_model(self, vocab_size: int, banned_token_ids: Optional[list[int]] = None):
        for model in self._iter_all_models():

            monkey_patch_compute_logits(model, vocab_size, banned_token_ids)

            patch_vllm_moe_model_weight_loader(model)
        if self._nvfp4_per_token_config is not None:
            from verl.utils.vllm.vllm_nvfp4_per_token_utils import attest_nvfp4_per_token_runtime, clear_kv_cache

            model = self.model_runner.get_model()
            attest_nvfp4_per_token_runtime(model, self._nvfp4_per_token_config)
            clear_kv_cache(model)

    def update_weights_from_ipc(self, peft_config: dict = None, base_sync_done=False, use_shm: bool = False):

        if self.device is None:

            self.device = torch.device(f"{get_device_name()}:{self.local_rank}")

        quant_reload_states = None
        staged_moe_layers = []

        if torch.version.hip is not None:
            for model in self._iter_all_models():
                restore_moe_expert_maps(model)

        if peft_config and base_sync_done:

            self.remove_lora(VLLM_LORA_INT_ID)
            logger.info("LoRA adapter sync: remove old lora and prepare new lora")
        elif is_quantized_model(self.model_runner.vllm_config):
            quant_reload_states = [
                (model, prepare_quanted_weights_for_loading(model)) for model in self._iter_all_models()
            ]
        else:

            for model in self._iter_all_models():
                patch_vllm_moe_model_weight_loader(model)

            for model in self._iter_all_models():
                staged_moe_layers.extend(stage_unquantized_moe_params(model))

        receiver = BucketedWeightReceiver(
            zmq_handle=self._get_zmq_handle(),
            device=self.device,
            use_shm=use_shm,
        )

        lora_weights: dict[str, torch.Tensor] | None = {} if (peft_config and base_sync_done) else None
        lora_config = getattr(getattr(self.model_runner, "lora_manager", None), "lora_config", None)
        lora_dtype = getattr(lora_config, "lora_dtype", None)
        pin_memory = False
        if lora_weights is not None and isinstance(lora_dtype, torch.dtype):
            from vllm.utils.platform_utils import is_pin_memory_available

            pin_memory = is_pin_memory_available()

        def on_bucket_received(weights: list[tuple[str, torch.Tensor]], is_last: bool) -> None:
            if lora_weights is not None:

                if isinstance(lora_dtype, torch.dtype) and weights:
                    sizes = [tensor.numel() for _, tensor in weights]
                    block = torch.empty(sum(sizes), dtype=lora_dtype, device="cpu", pin_memory=pin_memory)
                    parts = block.split(sizes)
                    for part, (_, tensor) in zip(parts, weights, strict=True):
                        part.copy_(tensor.reshape(-1))
                    lora_weights.update(
                        (name, part.view(tensor.shape)) for (name, tensor), part in zip(weights, parts, strict=True)
                    )
                else:
                    lora_weights.update((name, tensor.clone()) for name, tensor in weights)
                if not is_last:
                    return
                self._update_weights(
                    list(lora_weights.items()),
                    peft_config=peft_config,
                    base_sync_done=base_sync_done,
                )
                lora_weights.clear()
                return
            self._update_weights(
                weights,
                peft_config=peft_config,
                base_sync_done=base_sync_done,
            )

        receiver.receive_weights(on_bucket_received=on_bucket_received)

        if peft_config and base_sync_done:
            logger.info("LoRA adapter sync, no post-process needed")
        elif is_quantized_model(self.model_runner.vllm_config):
            for model, reload_state in quant_reload_states:
                process_quanted_weights_after_loading(model, reload_state)
        else:

            from vllm.model_executor.model_loader.utils import process_weights_after_loading

            with fold_unquantized_moe_params(staged_moe_layers):
                for model, model_config in self._iter_all_models_with_config():
                    process_weights_after_loading(model, model_config, self.device)

    def _apply_buffer_updates_all_models(self, buffer_updates, main_named_buffers):

        models = list(self._iter_all_models())
        loaded = apply_buffer_updates(models[0], buffer_updates, named_buffers=main_named_buffers)
        for model in models[1:]:
            apply_buffer_updates(model, buffer_updates)
        return loaded

    def _update_weights(
        self,
        weights: list[tuple[str, torch.Tensor]],
        peft_config: dict,
        base_sync_done: bool,
    ):
        if peft_config and base_sync_done:

            weights = dict(weights)
            lora_request = TensorLoRARequest(
                lora_name=VLLM_LORA_NAME,
                lora_int_id=VLLM_LORA_INT_ID,
                lora_path=VLLM_LORA_PATH,
                peft_config=peft_config,
                lora_tensors=weights,
            )
            self.add_lora(lora_request)
            logger.info(f"vLLM load weights, loaded_params: {len(weights)}")
        else:
            param_updates, buffer_updates, named_buffers = split_buffer_updates(self.model_runner.model, weights)

            if is_quantized_model(self.model_runner.vllm_config):
                logger.info(f"FP8 model detected (async): {self.model_runner.vllm_config.quant_config}")

                model_updates = drop_tied_alias_updates(self.model_runner.model, param_updates)
                loaded_params = load_quanted_weights(model_updates, self.model_runner) if model_updates else []

                if self._use_mtp_drafter_weight_sync() and model_updates:
                    load_quanted_weights(model_updates, self.model_runner, is_drafter=True)
                loaded_buffers = self._apply_buffer_updates_all_models(buffer_updates, named_buffers)
                logger.info(
                    f"FP8 weights loaded (async), loaded_params: {len(loaded_params)}, loaded_buffers: {loaded_buffers}"
                )
            else:
                if param_updates:
                    for model in self._iter_all_models():
                        model_updates = drop_tied_alias_updates(model, param_updates)
                        if peft_config is None:
                            model.load_weights(model_updates)
                        else:
                            names = {n for n, _ in model.named_parameters(remove_duplicate=False)}
                            names.update(n for n, _ in model.named_buffers())
                            model.load_weights((resolve_weight_name(model, n, names), t) for n, t in model_updates)
                loaded_buffers = self._apply_buffer_updates_all_models(buffer_updates, named_buffers)
                logger.info(
                    f"Loading standard weights (non-FP8, async), "
                    f"loaded_params: {len(param_updates)}, loaded_buffers: {loaded_buffers}"
                )

    def _get_zmq_handle(self) -> str:

        replica_rank = os.environ.get("VERL_REPLICA_RANK", "0")
        job_id = os.environ.get("VERL_RAY_JOB_ID", "0")
        vllm_config = getattr(self.model_runner, "vllm_config", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        local_rank = _resolve_vllm_weight_sync_local_rank(self.local_rank, parallel_config)
        trainer_rank_base = os.environ.get("VERL_ZMQ_BASE_TRAINER_RANK")
        trainer_rank = int(trainer_rank_base) + local_rank if trainer_rank_base is not None else local_rank
        return f"ipc:///tmp/rl-colocate-zmq-{job_id}-replica-{replica_rank}-rank-{trainer_rank}.sock"

    def update_verl_delta_weights(self, update_info: dict) -> None:

        worker_update_info = dict(update_info)
        worker_update_info["zmq_handle"] = self._get_zmq_handle()
        self.update_weights(worker_update_info)

class SuppressSignalInThread:
    def __enter__(self):
        self.original_signal = signal.signal

        def no_op_signal(sig, action):
            if threading.current_thread() is not threading.main_thread():
                print(f"Ignored signal {sig} in thread {threading.current_thread().name}")
                return
            return self.original_signal(sig, action)

        signal.signal = no_op_signal
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        signal.signal = self.original_signal

@functools.lru_cache(maxsize=1)
def _optional_bool_vllm_args() -> set[str]:

    from vllm.engine.arg_utils import AsyncEngineArgs

    return {
        f.name
        for f in dataclasses.fields(AsyncEngineArgs)
        if set(get_args(f.type)) == {bool, type(None)} or (f.type is bool and (f.default is None or f.default is True))
    }

def build_cli_args_from_config(config: dict[str, Any]) -> list[str]:

    cli_args = []
    for k, v in config.items():
        if v is None:
            continue
        if isinstance(v, bool):
            if v:
                cli_args.append(f"--{k}")
            elif k.replace("-", "_") in _optional_bool_vllm_args():

                cli_args.append(f"--no-{k}")
        elif isinstance(v, list):
            if not v:

                continue

            cli_args.append(f"--{k}")
            cli_args.extend([str(item) for item in v])
        else:
            cli_args.append(f"--{k}")

            cli_args.append(json.dumps(v) if isinstance(v, dict) else str(v))
    return cli_args

def build_mtp_speculative_config(
    method: str, num_speculative_tokens: int, engine_speculative_config: Any = None
) -> dict[str, Any]:

    if engine_speculative_config is None:
        engine_speculative_config = {}
    if isinstance(engine_speculative_config, str):
        engine_speculative_config = json.loads(engine_speculative_config)
    if not isinstance(engine_speculative_config, Mapping):
        raise TypeError("rollout.engine_kwargs.vllm.speculative_config must be a mapping when MTP rollout is enabled")

    return {
        "method": method,
        "num_speculative_tokens": num_speculative_tokens,
        **{key: val for key, val in engine_speculative_config.items() if val is not None},
    }

def extract_prompt_logprobs(output: RequestOutput, num_prompt_logprobs: Optional[int], result_dict: dict[str, list]):

    if num_prompt_logprobs is None:
        return

    prompt_logprobs_ls, prompt_ids_ls = [], []

    for logprobs_dict in output.prompt_logprobs[1:]:
        if num_prompt_logprobs == 0:
            token_id_str = list(logprobs_dict.keys())[0]
            logprob = logprobs_dict[token_id_str].logprob
            prompt_logprobs_ls.append([logprob])
            prompt_ids_ls.append([int(token_id_str)])
        else:
            prompt_ids = [None] * num_prompt_logprobs
            prompt_logprobs = [None] * num_prompt_logprobs

            assert len(logprobs_dict) in [num_prompt_logprobs, num_prompt_logprobs + 1], len(logprobs_dict)
            for token_id_str, token_logprob in logprobs_dict.items():
                rank = token_logprob.rank
                if rank > num_prompt_logprobs:
                    continue
                logprob = token_logprob.logprob
                prompt_ids[rank - 1] = int(token_id_str)
                prompt_logprobs[rank - 1] = logprob
            prompt_logprobs_ls.append(prompt_logprobs)
            prompt_ids_ls.append(prompt_ids)

    prompt_logprobs_ls.append([0.0] * max(num_prompt_logprobs, 1))
    prompt_ids_ls.append([0] * max(num_prompt_logprobs, 1))

    result_dict["prompt_ids"] = prompt_ids_ls
    result_dict["prompt_logprobs"] = prompt_logprobs_ls
