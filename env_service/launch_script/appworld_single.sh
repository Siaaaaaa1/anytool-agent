#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SERVICE_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="$(dirname "$ENV_SERVICE_DIR")"

if [ -n "${APPWORLD_PATH:-}" ]; then
  export APPWORLD_ROOT="$APPWORLD_PATH"
fi
export RAY_ENV_NAME=appworld

BFCL_ENV_DIR="$ENV_SERVICE_DIR/environments/bfcl"
BFCL_CATEGORIES="${BFCL_CATEGORIES:-multi_turn_base_multi_turn_miss_func_multi_turn_miss_param_multi_turn_long_context}"

export BFCL_DATA_PATH="$BFCL_ENV_DIR/bfcl_data/${BFCL_CATEGORIES}_processed.jsonl"
export BFCL_SPLID_ID_PATH="$BFCL_ENV_DIR/bfcl_data/${BFCL_CATEGORIES}_split_ids.json"
export BFCL_ANSWER_PATH="$BFCL_ENV_DIR/bfcl_eval/possible_answer"

export BFCL_GEN_DATA_PATH="${BFCL_GEN_DATA_PATH:-$BFCL_ENV_DIR/bfcl_data/generated_tasks.jsonl}"

GORILLA_BFCL_PATH="$BFCL_ENV_DIR/gorilla-main/berkeley-function-call-leaderboard"
if [ -d "$GORILLA_BFCL_PATH" ]; then
    export PYTHONPATH="$GORILLA_BFCL_PATH:$PYTHONPATH"
    echo "[BFCL] Added gorilla bfcl_eval to PYTHONPATH: $GORILLA_BFCL_PATH"
fi

echo "APPWORLD_ROOT: ${APPWORLD_ROOT:-<appworld package default>}"
echo "BFCL_DATA_PATH: $BFCL_DATA_PATH"
echo "BFCL_ANSWER_PATH: $BFCL_ANSWER_PATH"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

echo "Current working directory: $(pwd)"

if ! python -c "import appworld" 2>/dev/null; then
    echo "ERROR: Python package 'appworld' is not installed (current interpreter: $(command -v python))." >&2
    echo "  Install the official package, then download its data:" >&2
    echo "    pip install appworld && appworld install && appworld download data" >&2
    echo "  If the data root is not the package default, set APPWORLD_PATH in .env." >&2
    exit 1
fi

exec python -m env_service.env_service --env appworld --portal 127.0.0.1 --port 8080
