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

import asyncio
import atexit
import copy
import functools
import inspect
import logging
import os
import threading
import time
from functools import wraps
from typing import TYPE_CHECKING, Any, Callable

import torch
from tensordict.tensorclass import NonTensorData, NonTensorStack

if TYPE_CHECKING:
    from verl.single_controller.base.decorator import Dispatch

from tensordict import TensorDict

try:
    import transfer_queue as tq
    from transfer_queue import (
        BatchMeta,
        KVBatchMeta,
    )

except ImportError:

    class BatchMeta:
        pass

    class KVBatchMeta:
        pass

    class _MockTQ:

        def __getattr__(self, name: str) -> Any:
            def _raise(*args, **kwargs):
                raise RuntimeError(
                    f"transfer_queue is not installed. Cannot use tq.{name}(). "
                    "Please install it by calling `pip install TransferQueue==0.1.11`"
                )

            return _raise

    tq = _MockTQ()

from verl.utils import tensordict_utils as tu

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

TQ_INITIALIZED = False
_ASYNC_BRIDGE_LOOP: asyncio.AbstractEventLoop | None = None
_ASYNC_BRIDGE_THREAD: threading.Thread | None = None
_ASYNC_BRIDGE_LOCK = threading.Lock()

def _run_event_loop_forever(loop: asyncio.AbstractEventLoop, ready: threading.Event) -> None:
    asyncio.set_event_loop(loop)
    ready.set()
    loop.run_forever()

def _shutdown_async_bridge_runtime(
    loop: asyncio.AbstractEventLoop | None = None,
    thread: threading.Thread | None = None,
) -> None:
    global _ASYNC_BRIDGE_LOOP, _ASYNC_BRIDGE_THREAD

    if loop is None and thread is None:
        with _ASYNC_BRIDGE_LOCK:
            loop = _ASYNC_BRIDGE_LOOP
            thread = _ASYNC_BRIDGE_THREAD
            _ASYNC_BRIDGE_LOOP = None
            _ASYNC_BRIDGE_THREAD = None

    if thread is not None and thread.is_alive():
        try:
            loop.call_soon_threadsafe(loop.stop)
        except RuntimeError:

            pass
        thread.join()

    if loop is not None and not loop.is_closed():
        loop.close()

def _get_async_bridge_loop() -> asyncio.AbstractEventLoop:
    global _ASYNC_BRIDGE_LOOP, _ASYNC_BRIDGE_THREAD
    with _ASYNC_BRIDGE_LOCK:
        loop = _ASYNC_BRIDGE_LOOP
        if loop is not None:
            return loop

        ready = threading.Event()
        loop = asyncio.new_event_loop()
        thread = threading.Thread(
            target=_run_event_loop_forever,
            args=(loop, ready),
            name="batchmeta tensordict converter",
            daemon=True,
        )
        thread.start()
        if not ready.wait(timeout=5):
            _shutdown_async_bridge_runtime(loop, thread)
            raise RuntimeError("Failed to start TransferQueue async bridge event loop.")
        _ASYNC_BRIDGE_LOOP = loop
        _ASYNC_BRIDGE_THREAD = thread
        return loop

atexit.register(_shutdown_async_bridge_runtime)

def _run_async_in_temp_loop(async_func: Callable[..., Any], *args, **kwargs) -> Any:

    loop = _get_async_bridge_loop()
    coroutine = async_func(*args, **kwargs)
    try:
        future = asyncio.run_coroutine_threadsafe(coroutine, loop)
    except RuntimeError:
        coroutine.close()
        raise
    return future.result()

def _find_meta(*args, **kwargs):
    for arg in args:
        if isinstance(arg, BatchMeta | KVBatchMeta):
            return arg
    for v in kwargs.values():
        if isinstance(v, BatchMeta | KVBatchMeta):
            return v
    return None

async def _async_meta_to_realdata(meta: BatchMeta | KVBatchMeta) -> TensorDict:
    if isinstance(meta, KVBatchMeta):
        meta = await async_kv_batch_meta2batch_meta(meta)
    meta_info = copy.deepcopy(meta.extra_info)
    if meta.size == 0:
        empty_td = TensorDict({}, batch_size=(0,))
        tu.assign_non_tensor(empty_td, **meta_info)
        return empty_td

    tq_client = tq.get_client()
    tensordict = await tq_client.async_get_data(meta)

    for key, val in meta_info.items():
        if isinstance(val, (NonTensorData | NonTensorStack)):
            tensordict[key] = val
        else:
            tu.assign_non_tensor_data(tensor_dict=tensordict, key=key, val=val)
    return tensordict

def _meta_to_realdata(meta: BatchMeta) -> TensorDict:
    return _run_async_in_temp_loop(_async_meta_to_realdata, meta)

async def _async_update_meta_with_output(output: TensorDict, meta: BatchMeta, func_name=None) -> BatchMeta:
    fields, meta_data = [], {}
    for k, v in output.items():
        if isinstance(v, torch.Tensor | NonTensorStack):
            fields.append(k)
        elif isinstance(v, NonTensorData):
            meta_data[k] = v.data
        else:
            raise ValueError(f"Unsupported type {type(v)} for key {k} in output TensorDict.")

    if fields:
        t1 = time.time()
        tq_client = tq.get_client()
        meta = await tq_client.async_put(data=output.select(*fields), metadata=meta)
        t2 = time.time()

        logger.info(f"Task {func_name} (pid={os.getpid()}) is writing to TransferQueue, cost time: {t2 - t1}s)")
        meta.extra_info = meta_data
    return meta

def _update_meta_with_output(output: TensorDict, meta: BatchMeta, func_name=None) -> BatchMeta:
    updated_meta = _run_async_in_temp_loop(_async_update_meta_with_output, output, meta, func_name)
    return updated_meta

def _compute_need_collect(dispatch_mode: "dict | Dispatch", args: list) -> bool:

    from verl.single_controller.base.decorator import Dispatch
    from verl.single_controller.base.worker import Worker

    if dispatch_mode is None or isinstance(dispatch_mode, Dispatch):
        return True

    assert "collect_fn" in dispatch_mode.keys(), "collect_fn should be in dispatch_mode."

    collect_fn = dispatch_mode["collect_fn"]

    if isinstance(collect_fn, functools.partial):
        collect_fn_name = collect_fn.func.__name__
        if collect_fn_name != "collect_lazy_compute_data_proto" or len(args) < 1 or not isinstance(args[0], Worker):
            return True

        collect_mesh_name = collect_fn.args[0] if collect_fn.args else None
        if collect_mesh_name is None:
            return True

        return args[0].query_collect_info(collect_mesh_name)
    else:

        return True

def _postprocess_common(output, put_data, need_collect):

    from verl.protocol import DataProto

    if put_data and not need_collect:
        return BatchMeta()
    elif not put_data and not need_collect and isinstance(output, DataProto):
        return DataProto()
    elif not put_data and not need_collect and isinstance(output, TensorDict):
        return TensorDict({}, batch_size=(0,))
    else:
        return output

async def async_kv_batch_meta2batch_meta(meta: KVBatchMeta) -> BatchMeta:
    global TQ_INITIALIZED
    if not TQ_INITIALIZED:
        tq.init()
        TQ_INITIALIZED = True
    tq_client = tq.get_client()
    batch_meta = await tq_client.async_kv_retrieve_meta(keys=meta.keys, partition_id=meta.partition_id, create=False)
    fields = meta.fields
    if fields is not None:
        if isinstance(fields, str):
            fields = [fields]
        batch_meta = batch_meta.select_fields(fields)

    batch_meta.extra_info = meta.extra_info
    return batch_meta

def kv_batch_meta2batch_meta(meta: KVBatchMeta):
    return _run_async_in_temp_loop(async_kv_batch_meta2batch_meta, meta)

async def async_batch_meta2kv_batch_meta(meta: BatchMeta) -> KVBatchMeta:
    global TQ_INITIALIZED
    if not TQ_INITIALIZED:
        tq.init()
        TQ_INITIALIZED = True
    tq_client = tq.get_client()
    partition_id = meta.partition_ids[0]
    assert all([partition_id == pid for pid in meta.partition_ids])
    keys = await tq_client.async_kv_retrieve_keys(global_indexes=meta.global_indexes, partition_id=partition_id)

    kv_batch_meta = KVBatchMeta(
        keys=keys,
        tags=[{}] * meta.size,
        partition_id=partition_id,
        fields=meta.field_names,
        extra_info=meta.extra_info,
    )
    return kv_batch_meta

def batch_meta2kv_batch_meta(meta: BatchMeta):
    return _run_async_in_temp_loop(async_batch_meta2kv_batch_meta, meta)

def tqbridge(dispatch_mode: "dict | Dispatch" = None):

    from verl.single_controller.base.decorator import _check_dispatch_mode

    if dispatch_mode is not None:
        _check_dispatch_mode(dispatch_mode)

    def decorator(func):
        pid = os.getpid()

        @wraps(func)
        def inner(*args, **kwargs):
            batch_meta = _find_meta(*args, **kwargs)
            if batch_meta is None:
                return func(*args, **kwargs)
            else:
                global TQ_INITIALIZED
                if not TQ_INITIALIZED:
                    tq.init()
                    TQ_INITIALIZED = True

                is_kv_batch_meta = isinstance(batch_meta, KVBatchMeta)
                if is_kv_batch_meta:
                    tags = batch_meta.tags
                    batch_meta = kv_batch_meta2batch_meta(batch_meta)
                t1 = time.time()
                args = [_meta_to_realdata(arg) if isinstance(arg, BatchMeta | KVBatchMeta) else arg for arg in args]
                kwargs = {
                    k: _meta_to_realdata(v) if isinstance(v, BatchMeta | KVBatchMeta) else v for k, v in kwargs.items()
                }
                t2 = time.time()
                logger.info(
                    f"Task {func.__name__} (pid={pid}) is getting len_samples={batch_meta.size}, cost time: {t2 - t1}"
                )

                output = func(*args, **kwargs)

                put_data = False
                if isinstance(output, TensorDict):
                    if output.batch_size:
                        assert output.batch_size[0] == batch_meta.size, (
                            f"output batch size {output.batch_size} != meta size {batch_meta.size}"
                        )
                        put_data = True

                if dispatch_mode is not None:
                    need_collect = _compute_need_collect(dispatch_mode, args)
                else:
                    need_collect = True
                if put_data and need_collect:
                    updated_meta = _update_meta_with_output(output, batch_meta, func.__name__)
                    if is_kv_batch_meta:
                        updated_meta = batch_meta2kv_batch_meta(updated_meta)
                        updated_meta.tags = tags
                    return updated_meta
                return _postprocess_common(output, put_data, need_collect)

        @wraps(func)
        async def async_inner(*args, **kwargs):
            batch_meta = _find_meta(*args, **kwargs)
            if batch_meta is None:
                return await func(*args, **kwargs)
            else:
                global TQ_INITIALIZED
                if not TQ_INITIALIZED:
                    tq.init()
                    TQ_INITIALIZED = True

                is_kv_batch_meta = isinstance(batch_meta, KVBatchMeta)
                if is_kv_batch_meta:
                    tags = batch_meta.tags
                    batch_meta = await async_kv_batch_meta2batch_meta(batch_meta)

                t1 = time.time()
                args = [
                    await _async_meta_to_realdata(arg) if isinstance(arg, BatchMeta | KVBatchMeta) else arg
                    for arg in args
                ]
                kwargs = {
                    k: await _async_meta_to_realdata(v) if isinstance(v, BatchMeta | KVBatchMeta) else v
                    for k, v in kwargs.items()
                }
                t2 = time.time()
                logger.info(
                    f"Task {func.__name__} (pid={pid}) is getting len_samples={batch_meta.size}, cost time: {t2 - t1}"
                )

                output = await func(*args, **kwargs)

                put_data = False
                if isinstance(output, TensorDict):
                    if output.batch_size:
                        assert output.batch_size[0] == batch_meta.size, (
                            f"output batch size {output.batch_size} != meta size {batch_meta.size}"
                        )
                        put_data = True

                if dispatch_mode is not None:
                    need_collect = _compute_need_collect(dispatch_mode, args)
                else:
                    need_collect = True
                if put_data and need_collect:
                    updated_meta = await _async_update_meta_with_output(output, batch_meta, func.__name__)
                    if is_kv_batch_meta:
                        updated_meta = await async_batch_meta2kv_batch_meta(updated_meta)
                        updated_meta.tags = tags
                    return updated_meta
                return _postprocess_common(output, put_data, need_collect)

        wrapper_inner = inner
        wrapper_async_inner = async_inner

        wrapper = wrapper_async_inner if inspect.iscoroutinefunction(func) else wrapper_inner
        return wrapper

    return decorator
