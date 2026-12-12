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

'Manage envs.'

from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

INFERENCE_BACKENDS: list[str] = ["vllm", "sglang"]
TRAINING_BACKENDS: list[str] = ["fsdp", "megatron", "veomni"]

CU129_BACKENDS: list[str] = []

DEV_BACKENDS: list[str] = ["cpu"]

ADDON_EXTRAS: list[str] = ["math", "ci", "veomni-sft", "torchtitan"]
ALL_EXTRAS: list[str] = INFERENCE_BACKENDS + TRAINING_BACKENDS + CU129_BACKENDS + DEV_BACKENDS + ADDON_EXTRAS

CONFLICT_SETS: list[set[str]] = [
    {"vllm", "sglang", "cpu"},
    {"fsdp", "cpu"},
    {"megatron", "cpu"},
    {"veomni", "cpu"},
]

PYTHON_VERSION = "3.12"

SUPPORTED_ARCHES: tuple[str, ...] = ("x86_64", "aarch64")

GROUPS: dict[str, list[str]] = {
    "all": ALL_EXTRAS,
    "inference": INFERENCE_BACKENDS,
    "training": TRAINING_BACKENDS,
    "dev": DEV_BACKENDS,
    "addons": ADDON_EXTRAS,

    "cu130": INFERENCE_BACKENDS + TRAINING_BACKENDS,

}

VERL_DIR = Path(__file__).resolve().parent

DEFAULT_VENV_DIR = VERL_DIR / ".venv"

_VENV_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")

def _resolve_name(cli_name: str | None) -> str | None:

    name = cli_name if cli_name is not None else os.environ.get("VERL_VENV_NAME")
    if name is None:
        return None
    name = name.strip()
    if not name:
        return None
    if not _VENV_NAME_RE.match(name):
        sys.exit(
            f"error: invalid venv name {name!r}: use letters, digits, '.', '_' or '-' "
            "(it becomes the '.venv-<name>' directory suffix)"
        )
    return name

def _venv_dir(name: str | None) -> Path:

    if name:
        return VERL_DIR / f".venv-{name}"
    env = os.environ.get("UV_PROJECT_ENVIRONMENT")
    if env:
        return Path(env).expanduser().resolve()
    return DEFAULT_VENV_DIR

def _proj_env(venv_dir: Path) -> dict[str, str | None]:

    return {"UV_PROJECT_ENVIRONMENT": str(venv_dir)}

def _detach_symlink_target(venv_dir: Path) -> None:

    if venv_dir.is_symlink():
        prev = os.readlink(venv_dir)
        venv_dir.unlink()
        print(f"note: {venv_dir} was a symlink (-> {prev}); replacing it with a real env", flush=True)

def _point_default_venv(venv_dir: Path) -> None:

    link = DEFAULT_VENV_DIR
    if venv_dir == link or not venv_dir.exists():
        return
    if link.is_symlink():
        try:
            if link.resolve() == venv_dir.resolve():
                return
        except OSError:
            pass
        link.unlink()
    elif link.exists():
        print(
            f"warning: {link} is a real directory; not repointing it at {venv_dir.name}. "
            f"Activate {venv_dir}/bin/activate directly, or `python manage_envs.py clean` "
            "to replace it with a link.",
            file=sys.stderr,
        )
        return

    rel = os.path.relpath(venv_dir, VERL_DIR)
    target = rel if not rel.startswith("..") else str(venv_dir)
    link.symlink_to(target, target_is_directory=True)
    print(f"pointed {link} -> {target} (latest composition)", flush=True)

def _pop_name(tokens: list[str]) -> tuple[str | None, list[str]]:

    name: str | None = None
    out: list[str] = []
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "--":
            out.extend(tokens[i:])
            break
        if tok in ("--name", "-n"):
            if i + 1 >= n or tokens[i + 1] == "--":
                sys.exit("error: --name/-n requires a value")
            name, i = tokens[i + 1], i + 2
            continue
        if tok.startswith("--name="):
            name, i = tok[len("--name=") :], i + 1
            continue
        out.append(tok)
        i += 1
    return name, out

def _require_uv() -> None:
    if shutil.which("uv") is None:
        sys.exit("error: uv is not installed. Get it from https://astral.sh/uv")

def _expand(items: list[str]) -> list[str]:

    out: list[str] = []
    for item in items:
        if item in GROUPS:
            out.extend(GROUPS[item])
        elif item in ALL_EXTRAS:
            out.append(item)
        else:
            sys.exit(
                f"error: unknown extra {item!r}. valid: {', '.join(ALL_EXTRAS)} "
                "(or shortcuts: all, inference, training, dev)"
            )
    seen: set[str] = set()
    return [e for e in out if not (e in seen or seen.add(e))]

def _conflict_in(extras: list[str]) -> tuple[str, str] | None:

    chosen = set(extras)
    for cs in CONFLICT_SETS:
        clash = sorted(chosen & cs)
        if len(clash) > 1:
            return clash[0], clash[1]
    return None

def _validate_combo(extras: list[str]) -> None:
    clash = _conflict_in(extras)
    if clash:
        sys.exit(
            f"error: extras {clash[0]!r} and {clash[1]!r} are mutually exclusive "
            "(see [tool.uv].conflicts in pyproject.toml). A single .venv can hold "
            "at most one of each conflict set:\n  "
            + "\n  ".join("{" + ", ".join(sorted(cs)) + "}" for cs in CONFLICT_SETS)
        )

def _extra_flags(extras: list[str]) -> list[str]:
    flags: list[str] = []
    for e in extras:
        flags += ["--extra", e]
    return flags

def _no_install_packages() -> list[str]:

    return os.environ.get("VERL_UV_NO_INSTALL", "").replace(",", " ").split()

def _no_install_flags() -> list[str]:

    pkgs = _no_install_packages()
    if not pkgs:
        return []
    flags = ["--inexact"]
    for pkg in pkgs:
        flags += ["--no-install-package", pkg]
    return flags

def _run(cmd: list[str], env_overrides: dict[str, str | None] | None = None) -> int:

    if env_overrides:
        shown = " ".join(f"{k}={'' if v is None else v}" for k, v in env_overrides.items())
        print(f"$ {shown} {' '.join(cmd)}", flush=True)
    else:
        print(f"$ {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    for k, v in (env_overrides or {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    return subprocess.run(cmd, env=env, cwd=str(VERL_DIR)).returncode

def _covering_combos(extras: list[str] | None = None) -> list[list[str]]:

    pool = [e for e in (extras if extras is not None else ALL_EXTRAS) if e not in ADDON_EXTRAS]
    pset = set(pool)
    inference = [e for e in INFERENCE_BACKENDS if e in pset]
    training = [e for e in TRAINING_BACKENDS if e in pset]
    combos: list[list[str]] = []
    paired: set[str] = set()
    if inference and training:

        for inf in inference:
            for tr in training:
                if _conflict_in([inf, tr]) is None:
                    combos.append([inf, tr])
                    paired.update((inf, tr))

    combos += [[e] for e in pool if e not in paired]

    if not combos:
        return [list(ADDON_EXTRAS)]
    return [combo + ADDON_EXTRAS for combo in combos]

def cmd_lock(args: argparse.Namespace) -> int:

    _require_uv()
    return _run(["uv", "lock", "--python", PYTHON_VERSION, *args.uv_args])

def cmd_sync(args: argparse.Namespace) -> int:

    _require_uv()
    rest = list(args.rest)
    if "--" in rest:
        sep = rest.index("--")
        backends, uv_args = rest[:sep], rest[sep + 1 :]
    else:
        backends, uv_args = rest, []
    stray_name, backends = _pop_name(backends)
    name = _resolve_name(args.name if args.name is not None else stray_name)
    if not backends:
        sys.exit("error: usage: manage_envs.py sync [--name NAME] <extras...> [-- uv args...]")
    extras = _expand(backends)
    _validate_combo(extras)
    venv_dir = _venv_dir(name)
    _detach_symlink_target(venv_dir)
    cmd = [
        "uv",
        "sync",
        "--python",
        PYTHON_VERSION,
        *_extra_flags(extras),
        *_no_install_flags(),
        *uv_args,
    ]
    rc = _run(cmd, _proj_env(venv_dir))
    if rc == 0:
        _point_default_venv(venv_dir)
        print(
            f"\n.venv ready ({', '.join(extras)}) at {venv_dir}. Activate: source {venv_dir}/bin/activate",
            flush=True,
        )
    return rc

def cmd_run(args: argparse.Namespace) -> int:

    _require_uv()
    rest = list(args.rest)
    if "--" not in rest:
        sys.exit("error: usage: manage_envs.py run [--name NAME] <extras...> -- <command...>")
    sep = rest.index("--")
    stray_name, pre = _pop_name(rest[:sep])
    name = _resolve_name(args.name if args.name is not None else stray_name)
    extras = _expand(pre)
    command = rest[sep + 1 :]
    if not extras:
        sys.exit("error: no extras given before `--`")
    if not command:
        sys.exit("error: nothing to run after `--`")
    _validate_combo(extras)
    venv_dir = _venv_dir(name)
    cmd = ["uv", "run", "--python", PYTHON_VERSION, *_extra_flags(extras)]

    syncs = not _no_install_packages()
    if not syncs:
        cmd.append("--no-sync")
    elif venv_dir == DEFAULT_VENV_DIR:
        _detach_symlink_target(venv_dir)
    cmd += ["--", *command]
    rc = _run(cmd, _proj_env(venv_dir))
    if rc == 0 and syncs:
        _point_default_venv(venv_dir)
    return rc

def cmd_shell(args: argparse.Namespace) -> int:

    _require_uv()
    stray_name, backends = _pop_name(list(args.backends))
    name = _resolve_name(args.name if args.name is not None else stray_name)
    extras = _expand(backends)
    _validate_combo(extras)
    venv_dir = _venv_dir(name)
    _detach_symlink_target(venv_dir)
    rc = _run(
        ["uv", "sync", "--python", PYTHON_VERSION, *_extra_flags(extras), *_no_install_flags()],
        _proj_env(venv_dir),
    )
    if rc:
        return rc
    _point_default_venv(venv_dir)
    shell = os.environ.get("SHELL", "/bin/bash")
    print(f"spawning {shell} inside {venv_dir} [{', '.join(extras)}] (exit to leave)", flush=True)
    env = {
        **os.environ,
        "VIRTUAL_ENV": str(venv_dir),
        "UV_PROJECT_ENVIRONMENT": str(venv_dir),
        "PATH": f"{venv_dir / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
        "PS1": f"(verl:{'+'.join(extras)}) {os.environ.get('PS1', '$ ')}",
    }
    return subprocess.run([shell], env=env).returncode

def cmd_clean(args: argparse.Namespace) -> int:

    venv_dir = _venv_dir(_resolve_name(args.name))
    removed = False

    if venv_dir.is_symlink():
        venv_dir.unlink()
        print(f"removed symlink {venv_dir}")
        removed = True
    elif venv_dir.exists():
        shutil.rmtree(venv_dir)
        print(f"removed {venv_dir}")
        removed = True

    link = DEFAULT_VENV_DIR
    if link != venv_dir and link.is_symlink():
        try:
            points_here = link.resolve() == venv_dir.resolve()
        except OSError:
            points_here = True
        if points_here or not link.exists():
            link.unlink()
            print(f"removed dangling symlink {link}")
            removed = True
    legacy = VERL_DIR / ".venvs"
    if legacy.exists():
        shutil.rmtree(legacy)
        print(f"removed {legacy}")
        removed = True
    if not removed:
        print(f"(no-op) no venv to remove at {venv_dir}")
    return 0

def cmd_list(args: argparse.Namespace) -> int:

    print("extras (one universal uv.lock; cu130/torch-2.13 + cpu):")
    print(f"  inference (cu130/torch-2.13) : {', '.join(INFERENCE_BACKENDS)}")
    print(f"  training  (cu130/torch-2.13) : {', '.join(TRAINING_BACKENDS)}")
    print(f"  dev       (cpu/torch-2.13)   : {', '.join(DEV_BACKENDS)}")
    print(f"  addons    (any combo)        : {', '.join(ADDON_EXTRAS)}")
    print("  cu129     (torch-2.9.1)      : DEFERRED (nemoautomodel)")

    host = f"{platform.system()} {platform.machine()}"
    locked = sys.platform == "linux" and platform.machine() in SUPPORTED_ARCHES
    print(
        f"\nhost: {host} "
        + (
            "(covered by uv.lock; the extras above resolve here)"
            if locked
            else f"— NOT covered by uv.lock (Linux {' / '.join(SUPPORTED_ARCHES)} only), so `sync` will fail"
        )
    )
    print("\nmutually exclusive (at most one per `sync`):")
    for cs in CONFLICT_SETS:
        print("  {" + ", ".join(sorted(cs)) + "}")

    venv_dir = _venv_dir(_resolve_name(args.name))
    target_label = f"{venv_dir} -> {os.readlink(venv_dir)}" if venv_dir.is_symlink() else f"{venv_dir}"
    print(f"\nproject venv (target: {target_label}):")
    py = venv_dir / "bin" / "python"
    if py.exists():
        try:
            ver = subprocess.check_output(
                [str(py), "-c", "import sys;print('%d.%d.%d' % sys.version_info[:3])"],
                text=True,
            ).strip()
        except subprocess.CalledProcessError:
            ver = "?"
        print(f"  present (python {ver}) at {venv_dir}")
    else:
        print(f"  absent — run `python manage_envs.py sync <extras...>` to create {venv_dir}")

    others = sorted(p for p in VERL_DIR.glob(".venv*") if p != venv_dir and (p / "bin" / "python").exists())
    if others:
        print("  other venvs on this checkout (target with --name):")
        for p in others:
            if p.is_symlink():
                note = f"-> {os.readlink(p)} (latest-composition pointer)"
            elif p.name.startswith(".venv-"):
                note = f"[--name {p.name[len('.venv-') :]}]"
            else:
                note = "(default)"
            print(f"    {p}  {note}")

    combos = _covering_combos()
    print("\nprefetch plan (cache-warm combos; 1 inference + 1 training each):")
    for combo in combos:
        print(f"  uv sync --extra {' --extra '.join(combo)}")
    print("  (scope per Docker image: `prefetch cu130`)")
    return 0

def cmd_prefetch(args: argparse.Namespace) -> int:

    _require_uv()

    rest = list(args.rest)
    if "--" in rest:
        sep = rest.index("--")
        scope_args, uv_args = rest[:sep], rest[sep + 1 :]
    else:
        scope_args, uv_args = rest, []
    requested = _expand(scope_args) if scope_args else ALL_EXTRAS
    combos = _covering_combos(requested)
    scope = "every extra" if not scope_args else ", ".join(requested)
    print(f"prefetch: generating uv.lock + warming the uv cache for {scope} (throwaway envs; .venv untouched).")
    print("combos (1 inference + 1 training each):")
    for combo in combos:
        print(f"  {' + '.join(combo)}")
    print()

    print("resolving universal uv.lock (uv lock)...", flush=True)
    rc = _run(["uv", "lock", "--python", PYTHON_VERSION], {"VIRTUAL_ENV": None})
    if rc:
        print("error: prefetch failed to resolve uv.lock", file=sys.stderr)
        return rc
    print()

    for combo in combos:
        with tempfile.TemporaryDirectory(prefix="verl-prefetch-") as tmp:
            env_dir = Path(tmp) / ".venv"

            proj_env: dict[str, str | None] = {
                "UV_PROJECT_ENVIRONMENT": str(env_dir),
                "VIRTUAL_ENV": None,
            }

            warm_args = [a for a in uv_args if a not in ("--frozen", "--no-install-project")]
            cmd = [
                "uv",
                "sync",
                "--python",
                PYTHON_VERSION,
                "--frozen",
                "--no-install-project",
                *_extra_flags(combo),
                *warm_args,
            ]
            rc = _run(cmd, proj_env)
            if rc:
                print(f"error: prefetch failed while warming {combo}", file=sys.stderr)
                return rc
    print(f"\nuv.lock generated; uv cache warmed for: {scope}.")
    return 0

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="manage_envs.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    extras_help = (
        "extra name(s); shortcuts: all, inference (vllm sglang), "
        "training (fsdp megatron veomni), dev (cpu), addons (math ci veomni-sft torchtitan). "
        "Linux + Python 3.12, x86_64 or aarch64 (same extras on both). "
        "Add-ons are conflict-free and layer "
        "on top of a backend combo. Mutually exclusive sets (at most one each per sync): "
        "{vllm, sglang, cpu}, {fsdp, cpu}, {megatron, cpu}, {veomni, cpu}. DEFERRED (see "
        "pyproject.toml): the cu12.9 world (nemoautomodel) and trtllm "
        "(a CUDA-13 RC)."
    )
    name_help = (
        "keep this combination in a separate venv so several can coexist; '.venv' "
        "tracks the latest one you sync. Also settable via VERL_VENV_NAME. For "
        "'sync' / 'run' put it before the extras."
    )

    lk = sub.add_parser("lock", help="(re)generate the universal uv.lock (uv lock)")
    lk.add_argument(
        "uv_args",
        nargs=argparse.REMAINDER,
        help="anything after `--` is forwarded to `uv lock`",
    )
    lk.set_defaults(func=cmd_lock)

    s = sub.add_parser(
        "sync",
        help="materialize .venv (or .venv-<name>) for one conflict-free extra combination (runtime)",
    )
    s.add_argument("--name", "-n", default=None, help=name_help)
    s.add_argument(
        "rest",
        nargs=argparse.REMAINDER,
        help="[--name NAME] <extras...> [-- uv args...]: anything after `--` is forwarded to `uv sync`. " + extras_help,
    )
    s.set_defaults(func=cmd_sync)

    r = sub.add_parser(
        "run",
        help="uv run --extra ... -- <command> for a conflict-free combination",
    )
    r.add_argument("--name", "-n", default=None, help=name_help)
    r.add_argument(
        "rest",
        nargs=argparse.REMAINDER,
        help="[--name NAME] <extras...> -- <command...>",
    )
    r.set_defaults(func=cmd_run)

    sh = sub.add_parser("shell", help="sync a combination then open a shell with .venv (or .venv-<name>) active")
    sh.add_argument("--name", "-n", default=None, help=name_help)
    sh.add_argument("backends", nargs="+", help=extras_help)
    sh.set_defaults(func=cmd_shell)

    ls = sub.add_parser("list", help="show extras, conflict rules, venv state, prefetch plan")
    ls.add_argument("--name", "-n", default=None, help=name_help)
    ls.set_defaults(func=cmd_list)

    cl = sub.add_parser("clean", help="remove the project .venv (or .venv-<name>)")
    cl.add_argument("--name", "-n", default=None, help=name_help)
    cl.set_defaults(func=cmd_clean)

    pf = sub.add_parser(
        "prefetch",
        help="FIRST-TIME / Docker only: generate uv.lock + warm the uv cache with backend deps (NOT a runtime sync)",
        description=(
            "Generate the universal uv.lock from pyproject.toml (uv lock), then "
            "download & build backend dependencies into the uv cache "
            "($UV_CACHE_DIR, default ~/.cache/uv) by syncing the conflict-free "
            "runtime combos (1 inference + 1 training each) into throwaway envs "
            "(--frozen --no-install-project). Pass extras/groups to scope the "
            "cache warm (default: all); use the cu130 shortcut to bake the "
            "cu130 world per Docker image. The project .venv is never created "
            "or modified. Use once after cloning, or bake it into a Docker image "
            "layer; for a runtime env use `sync`."
        ),
    )
    pf.add_argument(
        "rest",
        nargs=argparse.REMAINDER,
        help="[extras/groups...] [-- uv args...]: optional extras/groups scope "
        "the cache warm (default: all; e.g. `cu130` to bake the cu130 world); "
        "anything after `--` is forwarded to each `uv sync`",
    )
    pf.set_defaults(func=cmd_prefetch)

    return parser

def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if hasattr(args, "uv_args") and args.uv_args and args.uv_args[0] == "--":
        args.uv_args = args.uv_args[1:]
    return args.func(args)

if __name__ == "__main__":
    sys.exit(main())
