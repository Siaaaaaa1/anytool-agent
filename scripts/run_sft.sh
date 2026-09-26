#!/bin/bash
# ==============================================================================
# AnyTool-Agent: Supervised Fine-Tuning (SFT)
#
# Fine-tunes the backbone model on synthesized reference trajectories.
#
# Usage:
#   bash scripts/run_sft.sh <model_path> <train_parquet> <val_parquet> [exp_name]
#
# Paper: §3.1, Table 3 — 5 epochs, 1,868 trajectories, min outcome ≥ 0.95
# Example:
#   bash scripts/run_sft.sh ./models/Qwen3-4B-Instruct-2507 \
#       sft_data/gt_sft_train.parquet sft_data/gt_sft_val.parquet \
#       anytool_sft_4b
# ==============================================================================
set -euo pipefail

MODEL_PATH="${1:?Usage: $0 <model_path> <train_parquet> <val_parquet> [exp_name]}"
TRAIN_FILES="${2:?Missing train parquet path}"
VAL_FILES="${3:?Missing val parquet path}"
EXP_NAME="${4:-anytool_sft}"

if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

echo "============================================================"
echo "AnyTool-Agent SFT Training"
echo "  Model: ${MODEL_PATH}"
echo "  Train: ${TRAIN_FILES}"
echo "  Val:   ${VAL_FILES}"
echo "  Experiment: ${EXP_NAME}"
echo "  Epochs: 5 (paper Table 3)"
echo "============================================================"

NUM_GPUS="${NUM_GPUS:-8}"

torchrun --standalone --nproc_per_node="${NUM_GPUS}" \
    -m anytool_agent.main_sft \
    --config-path=config \
    --config-name=anytool_agent_sft \
    model.partial_pretrain="${MODEL_PATH}" \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    trainer.total_epochs=5 \
    trainer.default_local_dir="checkpoints/${EXP_NAME}" \
    trainer.experiment_name="${EXP_NAME}"

echo "SFT training complete. Checkpoint: checkpoints/${EXP_NAME}"
