#!/bin/bash


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_SERVICE_DIR="$(dirname "$SCRIPT_DIR")"
BEYONDAGENT_DIR="$(dirname "$(dirname "$ENV_SERVICE_DIR")")"
APPWORLD_ROOT="${APPWORLD_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../environments/appworld" && pwd)}"
export APPWORLD_ROOT
echo "APPWORLD_ROOT: $APPWORLD_ROOT"

#
export RAY_ENV_NAME=appworld


SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"

PROJECT_ROOT="$SCRIPT_DIR/../../"
cd "$PROJECT_ROOT"

export PYTHONPATH="$PROJECT_ROOT:$PYTHONPATH"

echo "Current working directory: $(pwd)"
echo "PYTHONPATH: $PYTHONPATH"

exec python -m env_service.env_service --env appworld --portal 127.0.0.1 --port 8080