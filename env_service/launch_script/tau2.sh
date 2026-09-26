#!/bin/bash
# Launch τ²-bench env_service on :8083 (avoids clashing with appworld :8080 / bfcl).
# Does not modify appworld or bfcl launch scripts.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SERVICE_DIR="$(dirname "$SCRIPT_DIR")"
REPO_ROOT="$(dirname "$ENV_SERVICE_DIR")"
TAU2_ENV_DIR="$ENV_SERVICE_DIR/environments/tau2"
TAU2_BENCH="$TAU2_ENV_DIR/tau2-bench"
VENV_PY="$TAU2_BENCH/.venv/bin/python"

PORT="${TAU2_PORT:-8083}"
HOST="${TAU2_HOST:-127.0.0.1}"

if [[ ! -x "$VENV_PY" ]]; then
  echo "ERROR: tau2 venv missing. Run: bash $TAU2_ENV_DIR/setup.sh"
  exit 1
fi

export TAU2_DATA_DIR="${TAU2_DATA_DIR:-$TAU2_BENCH/data}"
export TAU2_DOMAINS="${TAU2_DOMAINS:-retail,airline}"
export RAY_ENV_NAME="${RAY_ENV_NAME:-tau2}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/tau2_ray}"
mkdir -p "$RAY_TMPDIR"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

# τ² requires a user-simulator LLM via LiteLLM. Default to DashScope (qwen-plus)
# if the caller hasn't set TAU2_USER_LLM; requires OPENAI_API_KEY + OPENAI_API_BASE
# for the LiteLLM openai/ provider. The .env file in repo root has DASHSCOPE_* keys.
if [[ -z "${TAU2_USER_LLM:-}" ]]; then
  export TAU2_USER_LLM="openai/qwen-plus"
  if [[ -z "${OPENAI_API_KEY:-}" && -n "${DASHSCOPE_API_KEY:-}" ]]; then
    export OPENAI_API_KEY="$DASHSCOPE_API_KEY"
  fi
  if [[ -z "${OPENAI_API_BASE:-}" && -n "${DASHSCOPE_BASE_URL:-}" ]]; then
    export OPENAI_API_BASE="$DASHSCOPE_BASE_URL"
  fi
fi
echo "TAU2_USER_LLM=$TAU2_USER_LLM"

echo "TAU2_DATA_DIR=$TAU2_DATA_DIR"
echo "TAU2_DOMAINS=$TAU2_DOMAINS"
echo "Starting env_service --env tau2 on ${HOST}:${PORT}"

cd "$REPO_ROOT"
exec "$VENV_PY" -m env_service.env_service --env tau2 --portal "$HOST" --port "$PORT"
