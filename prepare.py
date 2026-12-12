import argparse
import json
import random
import re
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

HAN = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
START = "<|im_start|>"
END = "<|im_end|>"


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"No records in {path}")
    if any(HAN.search(json.dumps(row, ensure_ascii=False)) for row in rows):
        raise ValueError(f"Chinese text in {path}")
    return rows


def encode_conversation(messages, tokenizer):
    parts = []
    spans = []
    end = 0
    for index, message in enumerate(messages):
        role, content = message["role"], message["content"]
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            raise ValueError("Invalid conversation message")
        if START in content or END in content:
            raise ValueError("Conversation contains reserved message delimiters")
        prefix = f"{START}{role}\n"
        # Qwen3.5 inserts the disabled-thinking prefix only after the final user turn.
        # The template supplies it, so it must never be a prediction target.
        if role == "assistant" and index == len(messages) - 1:
            prefix += "<think>\n\n</think>\n\n"
        body = f"{content.strip()}{END}"
        if role == "assistant":
            spans.append((end + len(prefix), end + len(prefix) + len(body)))
        segment = prefix + body + "\n"
        parts.append(segment)
        end += len(segment)

    encoded = tokenizer("".join(parts), add_special_tokens=False, return_offsets_mapping=True)
    mask = []
    current = 0
    for start, stop in encoded["offset_mapping"]:
        while current < len(spans) and spans[current][1] <= start:
            current += 1
        mask.append(
            int(
                current < len(spans)
                and start < stop
                and start >= spans[current][0]
                and stop <= spans[current][1]
            )
        )
    return encoded["input_ids"], mask


def prepare_sft(source, output, model, max_length, appworld_root=None):
    """Rebuild Qwen token IDs and assistant-only labels for the fixed or a fresh split."""
    import numpy as np
    from transformers import AutoTokenizer

    fixed = source.is_dir()
    if fixed:
        train_file = source / "train.jsonl"
        val_file = source / "validation.jsonl"
        rows = load_rows(train_file)
        held_out = load_rows(val_file)
        validation = set(range(len(rows), len(rows) + len(held_out)))
        if {r["id"] for r in rows} & {r["id"] for r in held_out}:
            raise ValueError("SFT train and validation record IDs overlap")
        rows.extend(held_out)
        source_hash = sha256(train_file.read_bytes() + val_file.read_bytes()).hexdigest()
    else:
        if source.name == "train.jsonl" and source.with_name("validation.jsonl").exists():
            raise ValueError("Pass the SFT directory to preserve its fixed validation split")
        rows = load_rows(source)
        source_hash = sha256(source.read_bytes()).hexdigest()
    if appworld_root is not None:
        train = set(official_ids(appworld_root / "data", "train"))
        if any(r["task_id"] not in train for r in rows):
            raise ValueError("SFT sandbox outside the official AppWorld training split")
    if fixed:
        expected = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
        if sha256((model / "tokenizer.json").read_bytes()).hexdigest() != expected:
            raise ValueError("Use the Qwen3.5-9B tokenizer revision in the README")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, use_fast=True)
    if tokenizer.convert_tokens_to_ids(START) == tokenizer.unk_token_id:
        raise ValueError("The base tokenizer must implement the Qwen message delimiters")
    output.mkdir(parents=True)
    records = []
    skipped = 0
    for index, row in enumerate(rows):
        messages = row["messages"]
        if not messages or messages[-1]["role"] != "assistant":
            raise ValueError(f"Record {index} must end with an assistant message")
        ids, mask = encode_conversation(messages, tokenizer)
        if fixed:
            if len(ids) > max_length:
                raise ValueError(f"Curated record {index} exceeds the context limit")
            if not any(mask[1:]):
                raise ValueError(f"No supervised tokens for record {index}")
        elif len(ids) > max_length or not any(mask[1:]):
            skipped += 1
            continue
        filename = f"{index:06d}.npz"
        np.savez_compressed(
            output / filename,
            input_ids=np.asarray(ids, dtype=np.int32),
            loss_mask=np.asarray(mask, dtype=np.uint8),
        )
        records.append(
            dict(
                file=filename, task_id=row["task_id"], tokens=len(ids), assistant_loss_tokens=sum(mask[1:])
            )
        )
        if fixed:
            records[-1]["id"] = row["id"]
    if len(records) < 33:
        raise ValueError("SFT requires at least 32 training conversations and one validation conversation")
    if not fixed:
        shuffled = list(range(len(records)))
        random.Random(1).shuffle(shuffled)
        n_val = max(1, min(len(records) - 32, round(len(records) * 0.05)))
        validation = set(shuffled[:n_val])
    validation_count = len(validation)
    if not validation or len(records) - validation_count < 32:
        raise ValueError("SFT requires a nonempty validation split and a full training batch")
    for index, row in enumerate(records):
        row["split"] = "val" if index in validation else "train"
    manifest = dict(
        records=records,
        source_sha256=source_hash,
        max_length=max_length,
        skipped=skipped,
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Prepared {len(records) - validation_count} training and {validation_count} validation conversations."
    )


def official_ids(data, split):
    path = data / "datasets" / (split + ".txt")
    values = [line.strip().split(":", 1)[0] for line in path.read_text().splitlines() if line.strip()]
    if (
        not values
        or len(values) != len(set(values))
        or any(not re.fullmatch(r"[A-Za-z0-9_-]+", v) for v in values)
    ):
        raise ValueError(f"Invalid AppWorld split: {path}")
    return values


def official_reference(data, task_id):
    root = data / "tasks" / task_id / "ground_truth"
    for candidate in ("compiled_solution.py", "solution.py"):
        if (root / candidate).is_file():
            return (root / candidate).read_text(encoding="utf-8")
    raise ValueError(f"Training task {task_id} has no official reference in the installed benchmark")


def prepare_rl(source, output, root):
    data = root / "data"
    cohorts = {split: official_ids(data, split) for split in ("train", "dev", "test_normal")}
    if any(
        set(cohorts[a]) & set(cohorts[b])
        for a, b in [("train", "dev"), ("train", "test_normal"), ("dev", "test_normal")]
    ):
        raise ValueError("Official train, dev and test-normal splits must be disjoint")
    train_ids = set(cohorts["train"])
    queries = set()
    output.mkdir(parents=True)
    for split, ids in cohorts.items():
        tasks = [
            dict(
                id=task_id,
                sandbox=task_id,
                reference=official_reference(data, task_id) if split == "train" else "",
            )
            for task_id in ids
        ]
        if split == "train":
            for index, raw in enumerate(load_rows(source), 1):
                row = raw.get("task", raw)
                metadata = row.get("metadata") or {}
                sandbox = metadata.get("env_sandbox_id") or row["task_id"]
                reference = row.get("ground_truth") or metadata.get("reference_program")
                diff = metadata.get("critical_gt_diff")
                query = row.get("query")
                if sandbox not in train_ids:
                    raise ValueError(
                        f"Synthesized task {index} uses a sandbox outside the official training split"
                    )
                key = " ".join((query or "").casefold().split())
                if not key or key in queries:
                    raise ValueError(f"Empty or duplicate synthetic query at record {index}")
                queries.add(key)
                if not (
                    reference
                    and diff
                    and (diff.get("critical_changes") or diff.get("answer") not in (None, "<<NOT_GIVEN>>"))
                ):
                    raise ValueError(
                        f"Synthesized task {index} lacks a replayed reference or verified outcome conditions"
                    )
                tasks.append(
                    dict(
                        id=f"synthetic-{index:04d}",
                        sandbox=sandbox,
                        reference=reference,
                        query=query,
                        critical_gt_diff=diff,
                    )
                )
        with (output / (split + ".jsonl")).open("w", encoding="utf-8") as handle:
            for index, task in enumerate(tasks):
                if HAN.search(json.dumps(task, ensure_ascii=False)):
                    raise ValueError(f"Chinese text in prepared task {task['id']}")
                row = dict(
                    prompt=[dict(role="user", content=task["id"])],
                    data_source="appworld",
                    extra_info={"index": index},
                    appworld_task=json.dumps(task, ensure_ascii=False),
                )
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{split}: {len(tasks)} tasks")


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="stage", required=True)
    sft = actions.add_parser("sft")
    sft.add_argument("--base-model", type=Path, required=True)
    sft.add_argument("--appworld-root", type=Path)
    sft.add_argument("--max-length", type=int, default=24576)
    rl = actions.add_parser("rl")
    rl.add_argument("--appworld-root", type=Path, required=True)
    for command in (sft, rl):
        command.add_argument("--input", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    destination = args.out.resolve()
    if destination.exists():
        parser.error("Choose a new data preparation directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as scratch:
        output = Path(scratch) / "data"
        if args.stage == "sft":
            prepare_sft(args.input, output, args.base_model, args.max_length, args.appworld_root)
        else:
            prepare_rl(args.input, output, args.appworld_root)
        output.rename(destination)


if __name__ == "__main__":
    main()
