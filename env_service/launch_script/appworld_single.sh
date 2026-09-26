#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SERVICE_DIR="$(dirname "$SCRIPT_DIR")"
PROJECT_ROOT="$(dirname "$ENV_SERVICE_DIR")"

APPWORLD_ROOT="${APPWORLD_ROOT:-$ENV_SERVICE_DIR/environments/appworld}"
export APPWORLD_ROOT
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

echo "APPWORLD_ROOT: $APPWORLD_ROOT"
echo "BFCL_DATA_PATH: $BFCL_DATA_PATH"
echo "BFCL_ANSWER_PATH: $BFCL_ANSWER_PATH"

cd "$PROJECT_ROOT"
export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

echo "Current working directory: $(pwd)"

if ! python -c "import appworld" 2>/dev/null; then
    echo "ERROR: Python package 'appworld' is not installed (current interpreter: $(command -v python))." >&2
    echo "  AppWorld requires https://github.com/StonyBrookNLP/appworld; it is separate from env_service/environments/appworld." >&2
    echo "  Install it in the **appworld conda environment** (or CONDA_APPWORLD_ENV); do not mix it with the anytool_agent training environment:" >&2
    echo "    conda activate appworld" >&2
    echo "    pip install -r \"$APPWORLD_ROOT/requirements.txt\"" >&2
    echo "    appworld install && appworld download data" >&2
    echo "  Alternatively: cd \"$APPWORLD_ROOT\" && bash setup.sh (creates the appworld conda environment)." >&2
    echo "  When using scripts/run_rl_egpo.sh, keep the parent shell in anytool_agent; the child process activates appworld automatically." >&2
    exit 1
fi

exec python -m env_service.env_service --env appworld --portal 127.0.0.1 --port 8080
