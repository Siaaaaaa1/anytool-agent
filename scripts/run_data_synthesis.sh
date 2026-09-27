#!/bin/bash
# ==============================================================================
# AnyTool-Agent: API-Guided Data Synthesis
#
# Generates training tasks and reference trajectories from API specifications.
# Uses a Qwen3-Max expert model via DashScope API to solve tasks in AppWorld
# sandbox, then extracts and verifies reference trajectories.
#
# Usage:
#   bash scripts/run_data_synthesis.sh [appworld|bfcl] [num_tasks]
#
# Paper Table 6: 4,932 candidates, 3,696 after filtering, 1,868 SFT trajectories.
# The expert model is Qwen3-Max. Official dev/test tasks are not used.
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
export ENABLE_SFT_DISTILL=1
if [ -n "${APPWORLD_PATH:-}" ] && [ -z "${APPWORLD_ROOT:-}" ]; then
    export APPWORLD_ROOT="$APPWORLD_PATH"
fi
mkdir -p "${GEN_OUTPUT_DIR}"

STRATEGY="api_driven"
if [ "${ENV_TYPE}" = "bfcl" ]; then
    STRATEGY="bfcl"
    export BFCL_CATEGORY_LIST="${BFCL_CATEGORY_LIST:-multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context}"
    export BFCL_GEN_DATA_PATH="${BFCL_GEN_DATA_PATH:-${GEN_OUTPUT_DIR}/generated_tasks.jsonl}"
fi

if [ "${ENV_TYPE}" = "appworld" ]; then
    if ! python -c "import appworld" 2>/dev/null; then
        echo "ERROR: pip install appworld && appworld install && appworld download data" >&2
        echo "Then set APPWORLD_PATH in .env if the data root is not the package default." >&2
        exit 1
    fi
    MANUAL="anytool_agent/preprocess/output/appworld_tool_manual.json"
    if [ ! -s "${MANUAL}" ]; then
        echo "Building the AppWorld API manual from the installed environment..."
        python -m anytool_agent.preprocess.main
    fi
fi

# Accepted-task budget. Zeros make the synthesizer exit before generating.
CROSS=$(( NUM_TASKS / 3 ))
if [ "${CROSS}" -lt 1 ]; then
    CROSS=1
fi
INTRA=$(( NUM_TASKS - CROSS ))

echo "============================================================"
echo "AnyTool-Agent Data Synthesis"
echo "  Environment: ${ENV_TYPE}"
echo "  Target tasks: ${NUM_TASKS}"
echo "  Expert model: ${AE_API_MODEL_NAME}"
echo "  Output dir: ${GEN_OUTPUT_DIR}"
echo "============================================================"

# Start the environment service
echo "[1/3] Starting environment service..."
if [ "${ENV_TYPE}" = "appworld" ]; then
    bash env_service/launch_script/appworld_single.sh &
elif [ "${ENV_TYPE}" = "bfcl" ]; then
    bash env_service/launch_script/bfcl_service.sh &
else
    python -m env_service.env_service --env "${ENV_TYPE}" --port 8080 &
fi
ENV_PID=$!
sleep 5

# Run data synthesis via the task manager
echo "[2/3] Running API-Guided Data Synthesis..."
python -m anytool_agent.module.task_manager.__main__ \
    --config-path=config \
    --config-name=script_config \
    env_service.env_type="${ENV_TYPE}" \
    env_service.env_url="http://127.0.0.1:8080" \
    task_manager.strategy="${STRATEGY}" \
    task_manager.generate_task_only=true \
    task_manager.num_explore_threads=16 \
    task_manager.n="${NUM_TASKS}" \
    task_manager.exploration_strategy_args.target_intra_count="${INTRA}" \
    task_manager.exploration_strategy_args.target_cross_count="${CROSS}" \
    trainer.experiment_name="data_synthesis_${ENV_TYPE}"

echo "[3/3] Data synthesis complete."
echo "Tasks: ${GEN_OUTPUT_DIR}/tasks_explored.train.json"
echo "SFT trajectories: ${GEN_OUTPUT_DIR}/sft_distill_trajectories.jsonl"

# Cleanup
kill ${ENV_PID} 2>/dev/null || true
echo "Done."
