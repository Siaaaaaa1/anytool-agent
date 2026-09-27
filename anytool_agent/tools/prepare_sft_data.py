"""
anytool_agent/tools/prepare_sft_data.py
SFT data preparation tools.

Copyright (c) 2025-2026 AnyTool-Agent Contributors. All rights reserved.
Licensed under the Apache License, Version 2.0.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd


def _strip_nothink_from_assistant(content: str) -> str:
    """Remove the `/no_think` soft-switch ONLY when it appears in assistant turn content.

    `/no_think` is a Qwen3 native soft-switch token (learned via RL post-training).
    In our AppWorld pipeline, env_service appends `/no_think` to every USER turn — this
    is intentional and must be PRESERVED in SFT data so training aligns with RL serving.

    The pattern user-turn-ends-with-/no_think + assistant-turn-has-<think>...</think> is
    the CORRECT training format — proven by the old v8 data (41.2% step0 with this
    pattern, 19.8% step0 when /no_think was stripped from user turns).

    We only strip /no_think from ASSISTANT turn content because it should never appear
    there (it belongs in user turns as a serving signal). The negative lookbehind
    (?<!<) protects the `</think>` close tag.
    """
    if not content:
        return content
    out = re.sub(r"\s*(?<!<)/no_think\b", "", content)
    out = re.sub(r"\s*(?<![<>])/think\b", "", out)
    return out.rstrip()


def _clean_messages(messages: List[Dict], *, preserve_user_nothink: bool = True) -> List[Dict]:
    """Keep only the three trainable roles, strip whitespace.

    preserve_user_nothink=True (default for AppWorld):
        Only strip /no_think from assistant turn content; user/system turns are
        left intact. env_service injects /no_think into user turns during RL rollout,
        so SFT data must preserve it for train/serve alignment.

    preserve_user_nothink=False (BFCL or non-env-service pipelines):
        Strip /no_think from all roles (old behaviour). Use this when the serving
        path does not inject /no_think into user turns.
    """
    result = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant"):
            continue
        content = str(m.get("content", "")).strip()
        if role == "assistant" or not preserve_user_nothink:
            content = _strip_nothink_from_assistant(content)
        result.append({"role": role, "content": content})
    return result


# ── backward-compat alias ──────────────────────────────────────────────────
def _strip_nothink(content: str) -> str:
    """Deprecated alias: strips /no_think from any content string.
    Prefer _strip_nothink_from_assistant() for assistant turns only."""
    return _strip_nothink_from_assistant(content)


# R7 fix: assistant turns whose content was overwritten by the rollout callback
# (simple_completion_callback.py sets 'im_end' / 'vllm failed' on truncated/empty
# generations) are not real model output. Drop any record containing such a turn
# so it never enters SFT training data, regardless of which curate path produced it.
_CORRUPT_ASSISTANT_CONTENT = {"im_end", "vllm failed", "__VLLM_TRUNCATED__"}


def _has_corrupt_turn(messages: List[Dict]) -> bool:
    return any(
        m.get("role") == "assistant"
        and str(m.get("content", "")).strip() in _CORRUPT_ASSISTANT_CONTENT
        for m in messages
    )


def _load_aux_funreason(
    path: str,
    *,
    drop_error_tool_response: bool = True,
) -> List[Dict]:









    if not os.path.exists(path):
        raise FileNotFoundError(f"Auxiliary multi-turn file not found: {path}")

    out: List[Dict] = []
    started = False
    depth = 0
    el = ""
    in_str = False
    esc = False
    with open(path, encoding="utf-8") as fh:
        c = fh.read(1)
        while c and c != "[":
            c = fh.read(1)
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            for ch in chunk:
                if not started:
                    if ch == "[":
                        started = True
                        depth = 1
                        el = "["
                    continue
                el += ch
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "[":
                    depth += 1
                elif ch == "]":
                    depth -= 1
                    if depth == 0:
                        try:
                            conv = json.loads(el)
                        except json.JSONDecodeError:
                            conv = None
                        started = False
                        el = ""
                        if isinstance(conv, list) and conv:
                            if drop_error_tool_response and any(
                                m.get("error_tool_response") for m in conv
                                if isinstance(m, dict)
                            ):
                                continue
                            out.append({"messages": conv})
    return out


def _aux_to_clean_records(
    aux_convs: List[Dict],
    *,
    normalize_system: bool = True,
    canonical_system: str = "",
) -> List[Dict]:


    records: List[Dict] = []
    for entry in aux_convs:
        messages = entry.get("messages", [])
        if not messages or len(messages) < 3 or messages[-1].get("role") != "assistant":
            continue
        clean = []
        for m in messages:
            role = m.get("role")
            if role not in ("system", "user", "assistant"):
                continue
            content = str(m.get("content", "")).strip()
            if role == "system" and normalize_system and canonical_system:
                content = canonical_system
            clean.append({"role": role, "content": _strip_nothink(content)})
        if not clean or clean[-1]["role"] != "assistant":
            continue
        if _has_corrupt_turn(clean):
            continue
        records.append({"messages": clean})
    return records


def _filter_by_token_length(
    records: List[Dict],
    max_length: int,
    tokenizer_path: str,
) -> List[Dict]:


    try:
        from transformers import AutoTokenizer
    except Exception as exc:
        print(f"[Hybrid] transformers unavailable ({exc}); skipping length filtering")
        return records
    tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    kept, dropped = [], 0
    for r in records:
        try:
            text = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            n = len(tok(text, add_special_tokens=False)["input_ids"])
        except Exception:
            n = len(tok(" ".join(m["content"] for m in r["messages"]), add_special_tokens=False)["input_ids"])
        if n <= max_length:
            kept.append(r)
        else:
            dropped += 1
    print(f"[Hybrid] Length filtering (>{max_length} tok): dropped {dropped}, kept {len(kept)}")
    return kept


def prepare_distill_traj(
    input_jsonl: str,
    output_dir: str,
    val_ratio: float = 0.05,
    min_outcome: float = 0.95,
    *,
    aux_input: str = "",
    aux_ratio: float = 0.0,
    aux_format: str = "funreason",
    aux_normalize_system: bool = True,
    aux_canonical_system: str = "",
    aux_drop_error: bool = True,
    max_length: int = 0,
    tokenizer_path: str = "",
    prefix: str = "distill_traj_sft",
) -> None:








    path = Path(input_jsonl)
    if not path.exists():
        raise FileNotFoundError(
            f"Trajectory file not found: {input_jsonl}\n"
            "Run data generation with ENABLE_SFT_DISTILL=1 (_save_final writes sft_distill_trajectories.jsonl)."
        )

    log_tag = "DistillTraj"
    print(f"[{log_tag}] Reading {input_jsonl} ...")
    entries: List[Dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    print(f"[{log_tag}] Total {len(entries)} trajectories")

    records = []
    skipped_score = 0
    skipped_format = 0
    skipped_corrupt = 0

    for entry in entries:
        score = entry.get("outcome_score", 0.0)
        messages = entry.get("messages", [])

        if score < min_outcome:
            skipped_score += 1
            continue

        if (
            not messages
            or len(messages) < 3
            or messages[-1].get("role") != "assistant"
        ):
            skipped_format += 1
            continue

        # preserve_user_nothink=True for AppWorld (env_service injects /no_think
        # into user turns; SFT must keep it for RL serving alignment).
        # Set env var PRESERVE_USER_NOTHINK=0 for BFCL/non-env-service paths.
        preserve = os.environ.get("PRESERVE_USER_NOTHINK", "1").strip() not in ("0", "false", "no")
        clean = _clean_messages(messages, preserve_user_nothink=preserve)
        if not clean or clean[-1]["role"] != "assistant":
            skipped_format += 1
            continue

        if _has_corrupt_turn(clean):
            skipped_corrupt += 1
            continue

        records.append({"messages": clean})

    n_asst = sum(
        sum(1 for m in r["messages"] if m["role"] == "assistant")
        for r in records[:5]
    ) // max(len(records[:5]), 1)

    print(
        f"[{log_tag}] Valid samples: {len(records)}，"
        f"Filtered (score<{min_outcome}）: {skipped_score}，"
        f"Format errors: {skipped_format}，"
        f"im_end contamination: {skipped_corrupt}\n"
        f"  Mean assistant turns (first 5 samples): {n_asst}"
    )

    if aux_ratio > 0.0 and aux_input:
        if aux_ratio >= 1.0:
            raise ValueError("aux_ratio must be < 1.0 (the auxiliary-data share in the final dataset)")
        print(f"[Hybrid] Loading auxiliary data ({aux_format}): {aux_input}")
        if aux_format == "funreason":
            aux_convs = _load_aux_funreason(aux_input, drop_error_tool_response=aux_drop_error)
        elif aux_format == "distill_jsonl":
            aux_convs = []
            with open(aux_input, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            aux_convs.append({"messages": json.loads(line).get("messages", [])})
                        except json.JSONDecodeError:
                            pass
        else:
            raise ValueError(f"Unknown aux_format: {aux_format}")

        aux_records = _aux_to_clean_records(
            aux_convs,
            normalize_system=aux_normalize_system,
            canonical_system=aux_canonical_system,
        )
        if max_length > 0 and tokenizer_path:
            aux_records = _filter_by_token_length(aux_records, max_length, tokenizer_path)

        n_aux_target = int(len(records) * aux_ratio / (1.0 - aux_ratio))
        random.seed(42)
        random.shuffle(aux_records)
        selected_aux = aux_records[:n_aux_target]
        print(
            f"[Hybrid] Available auxiliary records: {len(aux_records)}  records; target mix-in {n_aux_target} entries "
            f"(actual {len(selected_aux)}); final auxiliary ratio≈"
            f"{len(selected_aux) / max(len(records) + len(selected_aux), 1):.2f}"
        )
        records.extend(selected_aux)

    _save_parquet(records, output_dir, val_ratio, prefix=prefix)


def _save_parquet(
    records: List[Dict],
    output_dir: str,
    val_ratio: float,
    prefix: str,
) -> None:
    if not records:
        print(f"[{prefix}] No valid data; skipping")
        return

    os.makedirs(output_dir, exist_ok=True)
    random.seed(42)
    shuffled = list(records)
    random.shuffle(shuffled)

    n_val = max(1, int(len(shuffled) * val_ratio))
    val_records = shuffled[:n_val]
    train_records = shuffled[n_val:]

    train_path = os.path.join(output_dir, f"{prefix}_train.parquet")
    val_path = os.path.join(output_dir, f"{prefix}_val.parquet")

    pd.DataFrame(train_records).to_parquet(train_path, index=False)
    pd.DataFrame(val_records).to_parquet(val_path, index=False)

    sample_roles = [m["role"] for m in records[0]["messages"]] if records else []
    n_asst = sum(1 for r in sample_roles if r == "assistant")
    print(
        f"[{prefix}] Saved:\n"
        f"  train: {len(train_records)} → {train_path}\n"
        f"  val:   {len(val_records)}   → {val_path}\n"
        f"  Sample turns: {sample_roles}\n"
        f"  assistant turns (loss-bearing): {n_asst}; all others masked"
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--input",
        default=os.environ.get(
            "SFT_DISTILL_JSONL",
            "./data/synthesized/sft_distill_trajectories.jsonl",
        ),
        help="Path to sft_distill_trajectories.jsonl",
    )
    p.add_argument("--output_dir", default="sft_data", help="Output directory")
    p.add_argument(
        "--prefix",
        default=os.environ.get("SFT_PARQUET_PREFIX", "distill_traj_sft"),
        help="Output filename prefix. The full pipeline uses <env>_sft.",
    )
    p.add_argument("--min_outcome", type=float, default=0.95, help="Minimum outcome threshold")
    p.add_argument("--val_ratio", type=float, default=0.05, help="Validation-set ratio")
    p.add_argument(
        "--aux_input", default=os.environ.get("SFT_AUX_JSONL", ""),
        help="External auxiliary-data path (BFCL multi-turn JSON or distill JSONL)",
    )
    p.add_argument(
        "--aux_ratio", type=float, default=float(os.environ.get("SFT_AUX_RATIO", "0.0")),
        help="Auxiliary-data share in the final dataset (0.0=none; recommend ≤0.3 initially)",
    )
    p.add_argument(
        "--aux_format", default=os.environ.get("SFT_AUX_FORMAT", "funreason"),
        choices=["funreason", "distill_jsonl"],
    )
    p.add_argument(
        "--aux_normalize_system", type=int,
        default=int(os.environ.get("SFT_AUX_NORMALIZE_SYSTEM", "1")),
        help="1=overwrite auxiliary system content with the canonical system (match validation)",
    )
    p.add_argument(
        "--aux_canonical_system", default=os.environ.get("SFT_AUX_CANONICAL_SYSTEM", ""),
        help="System text for normalization (empty keeps each source system)",
    )
    p.add_argument(
        "--aux_keep_error", action="store_true",
        help="Keep error-tool-response trajectories from the auxiliary file (discarded by default)",
    )
    p.add_argument(
        "--max_length", type=int, default=int(os.environ.get("SFT_MAX_LENGTH", "0")),
        help=">0: use tokenizer to discard overlong auxiliary samples (avoid truncating the final turn)",
    )
    p.add_argument(
        "--tokenizer_path", default=os.environ.get("SFT_TOKENIZER_PATH", ""),
        help="Tokenizer/model path for length filtering",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    prepare_distill_traj(
        input_jsonl=args.input,
        output_dir=args.output_dir,
        val_ratio=args.val_ratio,
        min_outcome=args.min_outcome,
        aux_input=args.aux_input,
        aux_ratio=args.aux_ratio,
        aux_format=args.aux_format,
        aux_normalize_system=bool(args.aux_normalize_system),
        aux_canonical_system=args.aux_canonical_system,
        aux_drop_error=not args.aux_keep_error,
        max_length=args.max_length,
        tokenizer_path=args.tokenizer_path,
        prefix=args.prefix,
    )


if __name__ == "__main__":
    main()
