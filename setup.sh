#!/usr/bin/env bash
# Install the isolated AppWorld service and, on the training host, the locked GPU stack.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != "--data-only" ) ]]; then
    echo "Usage: bash setup.sh [--data-only]" >&2
    exit 2
fi
command -v uv >/dev/null || { echo "Install uv before running setup." >&2; exit 1; }
export APPWORLD_ROOT="${APPWORLD_ROOT:-$PWD/.appworld}"
export APPWORLD_PYTHON="${APPWORLD_PYTHON:-$PWD/.venv-appworld/bin/python}"
if [[ "$APPWORLD_ROOT" != /* || "$APPWORLD_PYTHON" != /* ]]; then
    echo "Use absolute paths for APPWORLD_ROOT and APPWORLD_PYTHON." >&2
    exit 1
fi
if [[ ! -x "$APPWORLD_PYTHON" ]]; then
    if [[ "$APPWORLD_PYTHON" != "$PWD/.venv-appworld/bin/python" || -e .venv-appworld ]]; then
        echo "Check the existing AppWorld environment or unset APPWORLD_PYTHON." >&2
        exit 1
    fi
    uv venv --python 3.11 .venv-appworld
fi
"$APPWORLD_PYTHON" -c 'import sys
if sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 11):
    sys.exit("Use a dedicated Python 3.11 virtual environment for AppWorld.")'
uv pip install --python "$APPWORLD_PYTHON" -r requirements-appworld.txt
mkdir -p "$APPWORLD_ROOT"
if ! "$APPWORLD_PYTHON" -c 'import appworld.apps.api_docs' 2>/dev/null; then
    "$APPWORLD_PYTHON" -m appworld.cli install
fi
if [[ ! -e "$APPWORLD_ROOT/data" && ! -L "$APPWORLD_ROOT/data" ]]; then
    "$APPWORLD_PYTHON" -m appworld.cli download data --root "$APPWORLD_ROOT"
fi
for entry in datasets/train.txt datasets/dev.txt datasets/test_normal.txt tasks api_docs/standard; do
    if [[ ! -e "$APPWORLD_ROOT/data/$entry" ]]; then
        echo "Missing AppWorld data/$entry. Set APPWORLD_ROOT to a complete workspace or an empty directory." >&2
        exit 1
    fi
done
echo "AppWorld ready at $APPWORLD_ROOT"
if [[ $# -eq 0 ]]; then
    uv sync --frozen --no-dev --python 3.12 --project third_party/verl --extra fsdp --extra vllm
fi
