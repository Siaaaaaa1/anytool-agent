#!/bin/bash


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SERVICE_DIR="$(dirname "$SCRIPT_DIR")"
# APPWORLD_PATH in .env is the downloaded AppWorld data root. Do not point
# APPWORLD_ROOT at env_service/environments/appworld; that directory is only
# the HTTP adapter.
if [ -n "${APPWORLD_PATH:-}" ]; then
  export APPWORLD_ROOT="$APPWORLD_PATH"
fi
echo "APPWORLD_ROOT: ${APPWORLD_ROOT:-<appworld package default>}"

#
export RAY_ENV_NAME=appworld


SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

PROJECT_ROOT="$SCRIPT_DIR/../../"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

echo "Current working directory: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"

exec python -m env_service.env_service --env appworld --portal 127.0.0.1 --port 8080