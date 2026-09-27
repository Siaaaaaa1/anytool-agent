#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SERVICE_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="$(dirname "$ENV_SERVICE_DIR")"

BFCL_ENV_DIR="${BFCL_ENV_DIR:-$ENV_SERVICE_DIR/environments/bfcl}"
BFCL_CATEGORY_LIST="${BFCL_CATEGORY_LIST:-multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context}"
BFCL_TAG="${BFCL_CATEGORY_LIST//,/_}"

export BFCL_DATA_PATH="${BFCL_DATA_PATH:-$BFCL_ENV_DIR/bfcl_data/${BFCL_TAG}_processed.jsonl}"
export BFCL_SPLID_ID_PATH="${BFCL_SPLID_ID_PATH:-$BFCL_ENV_DIR/bfcl_data/${BFCL_TAG}_split_ids.json}"
export BFCL_ANSWER_PATH="${BFCL_ANSWER_PATH:-$BFCL_ENV_DIR/bfcl_eval/possible_answer}"
export BFCL_GEN_DATA_PATH="${BFCL_GEN_DATA_PATH:-$BFCL_ENV_DIR/bfcl_data/generated_tasks.jsonl}"
export BFCL_CATEGORY_LIST
export RAY_ENV_NAME=bfcl

GORILLA_BFCL_PATH="$BFCL_ENV_DIR/gorilla-main/berkeley-function-call-leaderboard"
if [ ! -d "$GORILLA_BFCL_PATH" ]; then
    echo "[BFCL] Cloning gorilla into $BFCL_ENV_DIR/gorilla-main"
    git clone --depth 1 https://github.com/ShishirPatil/gorilla.git "$BFCL_ENV_DIR/gorilla-main"
fi
export PYTHONPATH="$GORILLA_BFCL_PATH:${PYTHONPATH:-}"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"

if [ ! -s "$BFCL_DATA_PATH" ] || [ ! -s "$BFCL_SPLID_ID_PATH" ]; then
    echo "[BFCL] Downloading and preprocessing the four official multi-turn subsets"
    python -m env_service.environments.bfcl.bfcl_dataprocess
fi

echo "BFCL_DATA_PATH: $BFCL_DATA_PATH"
echo "BFCL_ANSWER_PATH: $BFCL_ANSWER_PATH"
echo "Current working directory: $(pwd)"

if ! python -c "import importlib; importlib.import_module('env_service.environments.bfcl.env_handler')"; then
    echo "ERROR: bfcl_eval did not import (current Python: $(command -v python))." >&2
    echo "  Expected package path: $GORILLA_BFCL_PATH" >&2
    exit 1
fi

exec python -m env_service.env_service --env bfcl --portal 127.0.0.1 --port "${BFCL_SERVICE_PORT:-8080}"
