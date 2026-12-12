#!/usr/bin/env python3

import argparse
import hashlib
import json
import math
import os
import random
import signal
import time
from datetime import timedelta
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.fsdp import (
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
    StateDictType,
)
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

STOP = False


def stop_requested(signum, frame):
    global STOP
    STOP = True


def emit(value):
    if dist.get_rank() == 0:
        print(json.dumps(value, ensure_ascii=False), flush=True)


def atomic_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


class AssistantLoss(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, input_ids, loss_mask):
        hidden = self.base.model(input_ids=input_ids, use_cache=False).last_hidden_state
        selected = loss_mask[:, 1:].bool()
        h = hidden[:, :-1][selected]
        labels = input_ids[:, 1:][selected]
        if not len(labels):
            raise ValueError("SFT example has no supervised next-token targets")

        def project_and_score(x, y):
            return torch.nn.functional.cross_entropy(self.base.lm_head(x).float(), y, reduction="sum")

        losses = []
        for start in range(0, len(labels), 256):
            x, y = h[start : start + 256], labels[start : start + 256]
            if self.training:
                losses.append(checkpoint(project_and_score, x, y, use_reentrant=False))
            else:
                losses.append(project_and_score(x, y))
        return torch.stack(losses).sum()


def load_example(data_dir, record, device):
    with np.load(data_dir / record["file"]) as row:
        ids = torch.as_tensor(row["input_ids"].astype(np.int64), device=device)[None]
        mask = torch.as_tensor(row["loss_mask"].astype(np.int64), device=device)[None]
    return ids, mask


def save_resume(directory, model, optimizer, scheduler, metadata):
    step_dir = directory / f"step_{metadata['step']:06d}"
    state_m, state_o = get_state_dict(model, optimizer, options=StateDictOptions(cpu_offload=True))
    dcp.save({"model": state_m, "optimizer": state_o}, checkpoint_id=step_dir / "dcp")
    torch.save(
        dict(
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),
            numpy_rng=np.random.get_state(),
            python_rng=random.getstate(),
        ),
        step_dir / f"rng_rank{dist.get_rank()}.pt",
    )
    dist.barrier()
    if dist.get_rank() == 0:
        atomic_json(step_dir / "trainer.json", dict(metadata, scheduler=scheduler.state_dict()))
        atomic_json(directory / "latest.json", {"checkpoint": str(step_dir.resolve())})
    dist.barrier()


def export_shared(directory, model, tokenizer, step, val_loss):
    with FSDP.state_dict_type(
        model, StateDictType.FULL_STATE_DICT, FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    ):
        state = model.state_dict()
    if dist.get_rank() == 0:
        state = {
            k.removeprefix("base."): v.to(torch.bfloat16) if v.is_floating_point() else v
            for k, v in state.items()
        }
        base = model.module.base
        base.config.dtype = "bfloat16"
        base.save_pretrained(directory, state_dict=state, safe_serialization=True, max_shard_size="5GB")
        tokenizer.save_pretrained(directory)
        atomic_json(
            directory / "sft_selection.json",
            dict(
                step=step,
                val_token_cross_entropy=val_loss,
                rule="lowest heldout synthetic SFT token cross entropy at epoch end; earliest tie",
                benchmark_test_used=False,
                seed=1,
            ),
        )
    dist.barrier()


@torch.no_grad()
def validate(model, records, data_dir, device):
    model.eval()
    total = torch.zeros(2, device=device, dtype=torch.float64)
    rank, world = dist.get_rank(), dist.get_world_size()
    for k in range(math.ceil(len(records) / world)):
        idx = k * world + rank
        ids, mask = load_example(data_dir, records[idx % len(records)], device)
        loss = model(ids, mask)
        if idx < len(records):
            total[0] += loss.double()
            total[1] += mask[:, 1:].sum()
    dist.all_reduce(total)
    model.train()
    return float((total[0] / total[1]).item())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    assert dist.get_world_size() == 8 and torch.cuda.device_count() == 8
    signal.signal(signal.SIGTERM, stop_requested)
    signal.signal(signal.SIGINT, stop_requested)
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    torch.cuda.manual_seed_all(1)
    torch.set_num_threads(8)
    manifest = json.loads((args.data / "manifest.json").read_text())
    train = [r for r in manifest["records"] if r["split"] == "train"]
    val = [r for r in manifest["records"] if r["split"] == "val"]
    if len(train) < 32 or not val:
        raise ValueError("SFT requires at least 32 training conversations and a validation split")
    for record in train:
        with np.load(args.data / record["file"]) as row:
            record["causal_loss_tokens"] = int(row["loss_mask"][1:].sum())
    steps_per_epoch = len(train) // 32
    total_steps = steps_per_epoch * 5
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
    )
    base.config.use_cache = False

    base.model.visual.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = FSDP(
        AssistantLoss(base),
        auto_wrap_policy=partial(transformer_auto_wrap_policy, transformer_layer_cls={Qwen3_5DecoderLayer}),
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32
        ),
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        use_orig_params=True,
        sync_module_states=True,
        device_id=device,
        limit_all_gathers=True,
    )
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=5e-6, betas=(0.9, 0.95), weight_decay=0.01
    )
    warmup = max(1, int(total_steps * 0.05))

    def lr_scale(step):
        if step < warmup:
            return step / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / (total_steps - warmup))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    args.output.mkdir(parents=True, exist_ok=True)
    resume_dir = args.output / "resume"
    resume_dir.mkdir(exist_ok=True)
    state = dict(
        step=0,
        best_val_loss=float("inf"),
        best_step=None,
        seed=1,
        total_steps=total_steps,
        global_batch_size=32,
        train_manifest_sha256=hashlib.sha256((args.data / "manifest.json").read_bytes()).hexdigest(),
    )
    if (resume_dir / "latest.json").exists():
        saved = Path(json.loads((resume_dir / "latest.json").read_text())["checkpoint"])
        meta = json.loads((saved / "trainer.json").read_text())
        assert meta["train_manifest_sha256"] == state["train_manifest_sha256"]
        sm, so = get_state_dict(model, optimizer, options=StateDictOptions(cpu_offload=True))
        payload = {"model": sm, "optimizer": so}
        dcp.load(payload, checkpoint_id=saved / "dcp")
        set_state_dict(model, optimizer, model_state_dict=sm, optim_state_dict=so)
        scheduler.load_state_dict(meta.pop("scheduler"))
        state.update(meta)
        rng = torch.load(saved / f"rng_rank{dist.get_rank()}.pt", weights_only=False)
        torch.set_rng_state(rng["torch_rng"])
        torch.cuda.set_rng_state(rng["cuda_rng"])
        np.random.set_state(rng["numpy_rng"])
        random.setstate(rng["python_rng"])
    emit(
        dict(
            event="sft_start",
            state=state,
            torch=torch.__version__,
            attention="sdpa",
            local_trainable_shard_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        )
    )
    model.train()
    start_time = time.monotonic()
    for epoch in range(5):
        order = list(range(len(train)))
        random.Random(1 + epoch).shuffle(order)
        for batch_idx in range(steps_per_epoch):
            step = epoch * steps_per_epoch + batch_idx + 1
            if step <= state["step"]:
                continue
            records = [train[i] for i in order[batch_idx * 32 : (batch_idx + 1) * 32]]

            denominator = sum(r["causal_loss_tokens"] for r in records)
            local_records = records[dist.get_rank() :: 8]
            actual_count = torch.zeros((), device=device, dtype=torch.int64)
            optimizer.zero_grad(set_to_none=True)
            summed_loss = torch.zeros((), device=device, dtype=torch.float64)
            for record in local_records:
                ids, mask = load_example(args.data, record, device)
                actual_count += mask[:, 1:].sum()
                loss = model(ids, mask)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite SFT loss at step {step}")
                (loss * (8 / denominator)).backward()
                summed_loss += loss.detach().double()
            dist.all_reduce(actual_count)
            if int(actual_count) != denominator:
                raise ValueError("SFT shifted assistant-token denominator mismatch")
            grad_norm = model.clip_grad_norm_(1.0)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(f"Nonfinite SFT gradient at step {step}")
            optimizer.step()
            scheduler.step()
            dist.all_reduce(summed_loss)
            state["step"] = step
            emit(
                dict(
                    event="sft_update",
                    step=step,
                    token_ce=float(summed_loss / denominator),
                    grad_norm=float(grad_norm),
                    lr=scheduler.get_last_lr()[0],
                    elapsed_seconds=round(time.monotonic() - start_time, 1),
                )
            )
            epoch_end = batch_idx + 1 == steps_per_epoch
            if epoch_end:
                ce = validate(model, val, args.data, device)
                emit(dict(event="sft_validation", step=step, token_ce=ce))
                if ce < state["best_val_loss"]:
                    state.update(best_val_loss=ce, best_step=step)
                    export_shared(args.output / "shared_hf", model, tokenizer, step, ce)
            stop = torch.tensor(int(STOP), device=device)
            dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if step % 50 == 0 or epoch_end or int(stop):
                save_resume(resume_dir, model, optimizer, scheduler, state)
            if int(stop):
                emit(dict(event="sft_stopped_after_checkpoint", step=step))
                dist.destroy_process_group()
                return
    if dist.get_rank() == 0:
        atomic_json(
            args.output / "completed.json",
            dict(state, status="completed", shared_checkpoint=str((args.output / "shared_hf").resolve())),
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
