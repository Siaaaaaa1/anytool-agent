"""Install the encrypted AppWorld training inputs in a private run directory."""

import argparse
import ast
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare import load_rows, official_ids
from resources.unpack import BUNDLE, BUNDLE_SHA256, digest, extract_verified, unpack, verify_files
from runtime.anytool.outcomes import SCHEMA

ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "runtime/scripts/datagen/catalog.bundle"
CATALOG_SHA256 = "549d142f247ab265e513fce593ff1e6beeb5cdaabeda11ef0388f06c7af87e6d"
COUNTEREXAMPLES = ROOT / "tests/fixtures/counterexamples.bundle"
COUNTEREXAMPLES_SHA256 = "3dfdfbc8105637aafdf9920941d82f069b436cbab857e1973d974869cce6cf14"
TRAIN_SIZE, VAL_SIZE = 928, 49


def check_demo(row):
    messages = row["messages"]
    roles = [m["role"] for m in messages]
    if len(roles) < 3 or roles != ["system"] + ["user", "assistant"] * (len(roles) // 2):
        raise ValueError("Invalid SFT conversation roles")
    if messages[1]["content"] != row["query"] + "\n/no_think":
        raise ValueError("Inconsistent SFT user instruction")
    for i, msg in enumerate(messages[2:], 2):
        text = msg["content"]
        if msg["role"] == "user":
            if not text.startswith("Output:\n```\n") or "Execution failed." in text:
                raise ValueError("Invalid tool observation")
            continue
        match = re.fullmatch(r"<thinking>\n(.+?)\n</thinking>\n```python\n(.+?)\n```", text, re.S)
        if not match or text.count("```") != 2:
            raise ValueError("Malformed assistant action")
        tree = ast.parse(match.group(2))
        completions = sum(
            isinstance(n, ast.Call) and ast.unparse(n.func) == "apis.supervisor.complete_task"
            for n in ast.walk(tree)
        )
        if completions != int(i == len(messages) - 1):
            raise ValueError("SFT completion must occur once in the final turn")
    profile = re.findall(r"My personal email is (\S+)", messages[0]["content"])
    if not profile:
        raise ValueError("Missing sandbox identity")
    return profile[-1]


def check_inputs(directory, appworld_root):
    data = appworld_root / "data"
    train, dev, test = [set(official_ids(data, s)) for s in ("train", "dev", "test_normal")]
    if (len(train), len(dev), len(test), len(train | dev | test)) != (90, 57, 168, 315):
        raise ValueError("Expected disjoint AppWorld splits of 90, 57 and 168 tasks")
    sft_train = load_rows(directory / "sft/train.jsonl")
    sft_val = load_rows(directory / "sft/validation.jsonl")
    tasks = load_rows(directory / "rl/train.jsonl")
    if (len(sft_train), len(sft_val), len(tasks)) != (TRAIN_SIZE, VAL_SIZE, 60):
        raise ValueError("Unexpected training or validation counts")
    demos = sft_train + sft_val
    if {r["id"] for r in demos} != {f"sft-{i:04d}" for i in range(1, len(demos) + 1)}:
        raise ValueError("Invalid or repeated SFT record ID")
    if [r["id"] for r in tasks] != [f"synthetic-{i:04d}" for i in range(1, 61)]:
        raise ValueError("Unexpected synthetic task identifiers")
    seen = set()
    for name, rows in [("sft", demos), ("rl", tasks)]:
        queries = {" ".join(r["query"].casefold().split()) for r in rows}
        if "" in queries or len(queries) != len(rows) or seen.intersection(queries):
            raise ValueError(f"Empty or duplicate {name} instruction")
        seen.update(queries)
        for row in rows:
            sandbox = row.get("metadata", {}).get("env_sandbox_id", row["task_id"])
            if sandbox not in train:
                raise ValueError(f"Invalid training sandbox in {name}")
    profiles = [check_demo(row) for row in demos]
    for identities in (profiles, [row["task_id"] for row in demos]):
        if set(identities[:TRAIN_SIZE]) & set(identities[TRAIN_SIZE:]):
            raise ValueError("SFT identities overlap across splits")
    for i, row in enumerate(tasks, 1):
        rules = row["metadata"]["critical_gt_diff"]
        if rules.get("schema") != SCHEMA or not (rules["critical_changes"] or rules.get("read_groups")):
            raise ValueError(f"Missing outcome contract for RL task {i}")
        if row["task_id"] != row["metadata"]["env_sandbox_id"]:
            raise ValueError(f"Inconsistent sandbox for RL task {i}")
        ast.parse(row["ground_truth"])
    print("Checked AppWorld training inputs, conversation format and split boundaries.")


def install(directory, root):
    if directory.exists():
        verify_files(directory)
    else:
        unpack(directory)
    check_inputs(directory, root)


def install_catalog(directory, root):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as tmp:
        extract_verified(CATALOG, CATALOG_SHA256, tmp)
        source = Path(tmp) / "catalog"
        labels = json.loads((source / "task_app_labels_train.json").read_text())
        if {r["TaskID"] for r in labels} != set(official_ids(root / "data", "train")):
            raise ValueError("The synthesis catalog differs from the official training split")
        if directory.exists():
            if any(
                not (directory / f.name).is_file() or digest(f) != digest(directory / f.name)
                for f in source.iterdir()
            ):
                raise ValueError("Synthesis catalog changed. Choose a fresh output directory.")
        else:
            source.chmod(0o700)
            source.rename(directory)


def replay(directory, root, workers):
    import subprocess
    import sys

    runtime = Path(__file__).resolve().parent / "runtime"
    sys.path.insert(0, str(runtime))
    from agentevolver.module.task_manager.datagen.task_checks import strict_score

    rows = load_rows(directory / "rl/train.jsonl")
    with TemporaryDirectory() as tmp:
        extract_verified(COUNTEREXAMPLES, COUNTEREXAMPLES_SHA256, tmp)
        negatives = json.loads((Path(tmp) / "checks/counterexamples.json").read_text())
        if set(negatives) != {r["id"] for r in rows}:
            raise ValueError("Counterexamples must match all synthetic task IDs")
        jobs, output = Path(tmp) / "jobs.jsonl", Path(tmp) / "replay.jsonl"
        with jobs.open("w") as stream:
            for i, row in enumerate(rows, 1):
                for label, code in [("reference", row["ground_truth"]), ("contrast", negatives[row["id"]])]:
                    job = dict(job_id=f"{i}-{label}", task_id=row["metadata"]["env_sandbox_id"], code=code)
                    stream.write(json.dumps(job) + "\n")
        worker = runtime / "agentevolver/module/task_manager/datagen/appworld_replay_worker.py"
        subprocess.run(
            [
                sys.executable,
                worker,
                "--root",
                root,
                "--jobs",
                jobs,
                "--out",
                output,
                "--workers",
                str(workers),
            ],
            check=True,
        )
        results = {r["job_id"]: r for r in map(json.loads, output.read_text().splitlines())}
        for i, row in enumerate(rows, 1):
            contract = row["metadata"]["critical_gt_diff"]
            for label, expected in [("reference", 1), ("contrast", 0)]:
                actual = results.get(f"{i}-{label}", {})
                if not (
                    actual.get("exec_ok")
                    and actual.get("task_completed")
                    and strict_score(contract, actual) == expected
                ):
                    raise ValueError(f"Failed {label} replay for synthetic task {i}")
    print("All 60 references passed and all 60 completed counterexamples were rejected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Run directory, as in train.py")
    parser.add_argument(
        "--appworld-root",
        type=Path,
        default=os.environ.get("APPWORLD_ROOT", BUNDLE.parents[1] / ".appworld"),
    )
    parser.add_argument("--with-catalog", action="store_true", help="Install the optional synthesis catalog")
    parser.add_argument("--replay", action="store_true", help="Run the 60 references and their counterexamples locally")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if not args.appworld_root or args.workers < 1:
        parser.error("Provide APPWORLD_ROOT and a positive worker count")
    directory = args.out.resolve() / "inputs"
    install(directory, args.appworld_root.resolve())
    if args.with_catalog:
        install_catalog(args.out.resolve() / "catalog", args.appworld_root.resolve())
    if args.replay:
        replay(directory, args.appworld_root.resolve(), args.workers)
