#!/bin/bash
# ==============================================================================
# AnyTool-Agent: API-Guided Data Synthesis
#
# Generates training tasks and reference trajectories from API specifications.
# Uses a Qwen3-Max expert model via DashScope API to solve tasks in AppWorld
# sandbox, then extracts and verifies reference trajectories.
#
# Usage:
#   bash scripts/run_data_synthesis.sh [--env appworld|bfcl] [--num_tasks 800]
#
# Paper: §2.1 API-Guided Data Synthesis, Table 5 (4,932 candidate tasks,
#        3,696 after filtering, 1,868 SFT trajectories)
# ==============================================================================
set -euo pipefail

ENV_TYPE="${1:-appworld}"
NUM_TASKS="${2:-800}"

# Load environment
if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

export AE_LLM_MODE=api
export AE_API_MODEL_NAME="${AE_API_MODEL_NAME:-qwen3-max}"
export GEN_OUTPUT_DIR="${GEN_OUTPUT_DIR:-./data/synthesized}"

echo "============================================================"
echo "AnyTool-Agent Data Synthesis"
echo "  Environment: ${ENV_TYPE}"
echo "  Target tasks: ${NUM_TASKS}"
echo "  Expert model: ${AE_API_MODEL_NAME}"
echo "  Output dir: ${GEN_OUTPUT_DIR}"
echo "============================================================"

# Start the environment service
echo "[1/3] Starting environment service..."
python -m env_service.env_service --env "${ENV_TYPE}" --port 8080 &
ENV_PID=$!
sleep 5

# Run data synthesis via the task manager
echo "[2/3] Running API-Guided Data Synthesis..."
python -m anytool_agent.module.task_manager.__main__ \
    --config-path=config \
    --config-name=script_config \
    env_service.env_type="${ENV_TYPE}" \
    env_service.env_url="http://127.0.0.1:8080" \
    task_manager.strategy=api_driven \
    task_manager.generate_task_only=true \
    task_manager.num_explore_threads=16 \
    task_manager.n="${NUM_TASKS}" \
    trainer.experiment_name="data_synthesis_${ENV_TYPE}"

echo "[3/3] Data synthesis complete."
echo "Output: ${GEN_OUTPUT_DIR}/all_trajectories.jsonl"

# Cleanup
kill ${ENV_PID} 2>/dev/null || true
echo "Done."
