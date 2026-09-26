#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SERVICE_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="$(dirname "$ENV_SERVICE_DIR")"

BFCL_ENV_DIR="${BFCL_ENV_DIR:-$ENV_SERVICE_DIR/environments/bfcl}"
BFCL_CATEGORIES="${BFCL_CATEGORIES:-multi_turn_base_multi_turn_miss_func_multi_turn_miss_param_multi_turn_long_context}"

export BFCL_DATA_PATH="${BFCL_DATA_PATH:-$BFCL_ENV_DIR/bfcl_data/${BFCL_CATEGORIES}_processed.jsonl}"
export BFCL_SPLID_ID_PATH="${BFCL_SPLID_ID_PATH:-$BFCL_ENV_DIR/bfcl_data/${BFCL_CATEGORIES}_split_ids.json}"
export BFCL_ANSWER_PATH="${BFCL_ANSWER_PATH:-$BFCL_ENV_DIR/bfcl_eval/possible_answer}"
export BFCL_GEN_DATA_PATH="${BFCL_GEN_DATA_PATH:-$BFCL_ENV_DIR/bfcl_data/generated_tasks.jsonl}"
export RAY_ENV_NAME=bfcl

GORILLA_BFCL_PATH="$BFCL_ENV_DIR/gorilla-main/berkeley-function-call-leaderboard"
if [ -d "$GORILLA_BFCL_PATH" ]; then
    export PYTHONPATH="$GORILLA_BFCL_PATH:${PYTHONPATH:-}"
    echo "[BFCL] PYTHONPATH += $GORILLA_BFCL_PATH"
fi

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

echo "BFCL_DATA_PATH: $BFCL_DATA_PATH"
echo "BFCL_ANSWER_PATH: $BFCL_ANSWER_PATH"
echo "Current working directory: $(pwd)"

if ! python -c "import importlib; importlib.import_module('env_service.environments.bfcl.env_handler')"; then
    echo "ERROR: BFCL dependencies are incomplete (current Python: $(command -v python)). Run the following in the bfcl conda environment:" >&2
    echo "  pip install -r \"$BFCL_ENV_DIR/requirements.txt\"" >&2
    exit 1
fi

exec python -m env_service.env_service --env bfcl --portal 127.0.0.1 --port "${BFCL_SERVICE_PORT:-8080}"
