import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
RUNTIME = ROOT / "runtime"
VERL = ROOT / "third_party/verl"


def rl_overrides(model, data, output, *, evaluate=False, env_url="http://127.0.0.1:8095"):
    args = json.loads((ROOT / "rl/overrides.json").read_text())
    paths = {
        "data.train_files": data / "train.jsonl",
        "data.val_files": data / ("test_normal.jsonl" if evaluate else "dev.jsonl"),
        "actor_rollout_ref.model.path": model,
        "actor_rollout_ref.rollout.agent.agent_loop_config_path": ROOT / "rl/agent_loop.yaml",
        "trainer.default_local_dir": output / "checkpoints",
        "trainer.validation_data_dir": output / "validation",
    }
    args.extend(f"{key}={json.dumps(str(path), ensure_ascii=False)}" for key, path in paths.items())
    args.append(f"trainer.val_only={str(evaluate).lower()}")
    env = release_env(env_url)
    for name in (
        "PYTHONPATH",
        "ANYTOOL_ENV_URL",
        "AE_CRITICAL_DIFF_BINARY",
        "AE_LENIENT_GATES",
        "NO_PROXY",
        "no_proxy",
    ):
        args.append(
            f"+ray_kwargs.ray_init.runtime_env.env_vars.{name}={json.dumps(env[name], ensure_ascii=False)}"
        )
    return args


def release_env(env_url):
    env = dict(os.environ)
    local_python = ROOT / ".venv-appworld/bin/python"
    if local_python.is_file():
        env.setdefault("APPWORLD_PYTHON", str(local_python))
    modules = [str(VERL), str(RUNTIME), str(ROOT / "rl")]
    env.update(
        PYTHONPATH=os.pathsep.join(modules + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])),
        ANYTOOL_ENV_URL=env_url,
        AE_CRITICAL_DIFF_BINARY="1",
        AE_LENIENT_GATES="0",
        TOKENIZERS_PARALLELISM="false",
    )
    hosts = env.get("no_proxy", "") or env.get("NO_PROXY", "")
    local = ",".join(host for host in (hosts, "127.0.0.1", "localhost", "::1") if host)
    env.update(NO_PROXY=local, no_proxy=local)
    return env


def scores(path, data):
    ids = [
        json.loads(json.loads(line)["appworld_task"])["id"]
        for line in data.read_text().splitlines()
        if line.strip()
    ]
    task_ids = set(ids)
    if not task_ids or len(ids) != len(task_ids):
        raise ValueError("Expected a nonempty evaluation split with unique task IDs")
    groups = defaultdict(dict)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        outcome, uid = row["score"], row["rollout_sample_id"]
        if (
            row["task_id"] not in task_ids
            or not uid
            or uid in groups[row["task_id"]]
            or outcome not in (0, 1)
        ):
            raise ValueError(f"Invalid validation record in {path.name}")
        groups[row["task_id"]][uid] = outcome
    if set(groups) != task_ids or any(len(values) != 4 for values in groups.values()):
        raise ValueError(f"{path.name} requires four distinct outcomes per evaluation task")
    return dict(
        tasks=len(groups),
        avg_at_4=mean(mean(group.values()) for group in groups.values()),
        best_at_4=mean(max(group.values()) for group in groups.values()),
    )


def main():
    parser = argparse.ArgumentParser(description="Train AnyTool-Agent on AppWorld from Qwen3.5-9B.")
    parser.add_argument("--base-model", type=Path)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Evaluate an exported Hugging Face policy in a fresh output directory",
    )
    parser.add_argument("--appworld-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env-url", default="http://127.0.0.1:8095")
    parser.add_argument("--stage", choices=("all", "synthesize", "sft", "rl", "evaluate"), default="all")
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Use fresh Qwen3-Max synthesis instead of the bundled training inputs",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.checkpoint and (args.stage != "evaluate" or args.base_model or args.regenerate):
        parser.error("Use --checkpoint only with --stage evaluate, without --base-model or --regenerate")
    if not (args.base_model or args.checkpoint):
        parser.error("Provide --base-model or use --stage evaluate --checkpoint")
    base, appworld_root, out = (
        path.resolve() for path in (args.base_model or args.checkpoint, args.appworld_root, args.out)
    )
    synthesis, sft, rl, evaluation = [out / name for name in ("synthesis", "sft", "rl", "evaluation")]
    inputs = out / "inputs"
    sft_source = synthesis / "sft.jsonl" if args.regenerate else inputs / "sft"
    rl_source = synthesis / "rl.jsonl" if args.regenerate else inputs / "rl/train.jsonl"
    prepared = out / "rl_data"
    tokens = out / "sft_tokens"
    checkpoint = base if args.checkpoint else out / "model"
    stages = ("synthesize", "sft", "rl", "evaluate") if args.stage == "all" else (args.stage,)
    env = release_env(args.env_url)
    env["APPWORLD_ROOT"] = str(appworld_root)
    env["ANYTOOL_CATALOG"] = str(out / "catalog")
    if args.stage == "synthesize" and not args.regenerate:
        parser.error("Use --stage synthesize --regenerate to request paid API calls")

    def run(*command):
        command = list(map(str, command))
        if args.dry_run:
            print(json.dumps(command))
        else:
            subprocess.run(command, cwd=ROOT, env=env, check=True)

    if not args.dry_run:
        if not (base / "config.json").is_file():
            parser.error("Provide a local Qwen3.5-9B checkpoint directory")
        if json.loads((base / "config.json").read_text()).get("model_type") != "qwen3_5":
            parser.error("Expected the Qwen3.5-9B model configuration")
        if not (appworld_root / "data/datasets/train.txt").is_file():
            parser.error("--appworld-root must point to an installed AppWorld workspace")
        out.mkdir(parents=True, exist_ok=True)
        settings = out / "run.json"
        config = dict(model=str(base), appworld_root=str(appworld_root), regenerate=args.regenerate)
        if settings.exists() and json.loads(settings.read_text()) != config:
            parser.error("Changed training inputs. Use a fresh output directory.")
        if not settings.exists():
            settings.write_text(json.dumps(config, indent=2) + "\n")
    if args.stage != "evaluate" or args.checkpoint:
        run(
            env.get("APPWORLD_PYTHON", sys.executable),
            ROOT / "inputs.py",
            "--appworld-root",
            appworld_root,
            "--out",
            out,
            *(["--with-catalog"] if args.regenerate else []),
        )

    if "synthesize" in stages and args.regenerate:
        run(
            sys.executable,
            RUNTIME / "scripts/datagen/paper_loop.py",
            "--base-model",
            base,
            "--output",
            synthesis,
            "--env-url",
            args.env_url,
            "--seed",
            "1",
        )
    if "sft" in stages:
        if not (tokens / "manifest.json").is_file():
            run(
                sys.executable,
                ROOT / "prepare.py",
                "sft",
                "--input",
                sft_source,
                "--base-model",
                base,
                "--appworld-root",
                appworld_root,
                "--out",
                tokens,
            )
        if not (sft / "completed.json").is_file():
            run(
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=8",
                ROOT / "sft/train.py",
                "--model",
                base,
                "--data",
                tokens,
                "--output",
                sft,
            )
    if "rl" in stages or args.checkpoint:
        if not (prepared / "test_normal.jsonl").is_file():
            run(
                sys.executable,
                ROOT / "prepare.py",
                "rl",
                "--input",
                rl_source,
                "--appworld-root",
                appworld_root,
                "--out",
                prepared,
            )
    if "rl" in stages:
        if not (checkpoint / "config.json").is_file():
            initialized = sft / "shared_hf"
            if not args.dry_run and not (
                (initialized / "config.json").is_file() and (sft / "completed.json").is_file()
            ):
                parser.error("Complete the SFT stage before EGPO training")
            run(
                sys.executable,
                ROOT / "rl/main.py",
                *rl_overrides(initialized, prepared, rl, env_url=args.env_url),
            )
            if args.dry_run:
                print("Select and export the trained checkpoint with the highest development avg@4.")
            else:
                candidates = []
                for path in (rl / "validation").glob("*.jsonl"):
                    if not path.stem.isdigit() or int(path.stem) == 0:
                        continue
                    step = int(path.stem)
                    actor = rl / "checkpoints" / f"global_step_{step}" / "actor"
                    if actor.is_dir():
                        result = scores(path, prepared / "dev.jsonl")
                        candidates.append((result["avg_at_4"], -step, actor, result))
                if not candidates:
                    raise RuntimeError(
                        "EGPO did not produce a checkpoint with complete development results"
                    )
                _, step, actor, result = max(candidates, key=lambda row: (row[0], row[1]))
                with tempfile.TemporaryDirectory(prefix="export-", dir=out) as export:
                    exported = Path(export) / "model"
                    run(
                        sys.executable,
                        "-m",
                        "verl.model_merger",
                        "merge",
                        "--backend",
                        "fsdp",
                        "--local_dir",
                        actor,
                        "--target_dir",
                        exported,
                    )
                    if not (exported / "config.json").is_file():
                        raise RuntimeError("The model merger did not write a Hugging Face checkpoint")
                    exported.rename(checkpoint)
                (rl / "selected.json").write_text(json.dumps(dict(step=-step, **result), indent=2) + "\n")
    if "evaluate" in stages:
        if not args.dry_run and not (checkpoint / "config.json").is_file():
            parser.error("Complete EGPO training before evaluation")
        if not args.dry_run and (evaluation / "validation/0.jsonl").exists():
            parser.error("An evaluation already exists. Use --checkpoint with a fresh --out.")
        run(
            sys.executable,
            ROOT / "rl/main.py",
            *rl_overrides(checkpoint, prepared, evaluation, evaluate=True, env_url=args.env_url),
        )
        if not args.dry_run:
            result = scores(evaluation / "validation/0.jsonl", prepared / "test_normal.jsonl")
            (evaluation / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
