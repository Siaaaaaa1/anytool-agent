#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SERVICE_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="$(dirname "$ENV_SERVICE_DIR")"
REPOSITORY="$(dirname "$PROJECT_ROOT")"
PYTHON_BIN="${APPWORLD_PYTHON:-$REPOSITORY/.venv-appworld/bin/python}"
export APPWORLD_ROOT="${APPWORLD_ROOT:-$REPOSITORY/.appworld}"
export RAY_ENV_NAME=appworld
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
cd "$PROJECT_ROOT"
if ! "$PYTHON_BIN" -c "import appworld" 2>/dev/null; then
    echo "AppWorld is not installed for the selected interpreter: $PYTHON_BIN" >&2
    echo "Install the benchmark separately and set APPWORLD_PYTHON and APPWORLD_ROOT." >&2
    exit 1
fi
if [[ ! -d "$APPWORLD_ROOT/data/tasks" ]]; then
    echo "AppWorld task data are missing under $APPWORLD_ROOT/data/tasks." >&2
    exit 1
fi
exec "$PYTHON_BIN" -m env_service.env_service --env appworld --portal 127.0.0.1 --port "${APPWORLD_SERVICE_PORT:-8095}"
