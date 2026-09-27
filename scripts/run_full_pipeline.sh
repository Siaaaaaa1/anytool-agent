#!/bin/bash
# ==============================================================================
# AnyTool-Agent: Full Pipeline (Data Synthesis → SFT → EGPO RL)
#
# Reproduces the main experiment from the paper (Table 1) in three stages:
#   1. API-Guided Data Synthesis (§2.1) — generate tasks + reference trajectories
#   2. SFT (§3.1, Table 3) — fine-tune backbone on synthesized data
#   3. EGPO RL (§3.1, Table 3) — Execution-Grounded Policy Optimization
#
# Usage:
#   bash scripts/run_full_pipeline.sh <backbone_model> [env_type]
#
# Example (AppWorld with Qwen3-4B-Instruct-2507):
#   bash scripts/run_full_pipeline.sh ./models/Qwen3-4B-Instruct-2507 appworld
#
# Paper results (Table 1):
#   Zero-shot: 5.4% avg@4 → SFT: 18.5% → EGPO: 55.2% avg@4, 77.4% best@4
#
# Compute (Table 4): ~42h wall-clock on 8×A800 (SFT ~2.6h + EGPO ~39h)
# ==============================================================================
set -euo pipefail

BACKBONE_MODEL="${1:?Usage: $0 <backbone_model_path> [env_type]}"
ENV_TYPE="${2:-appworld}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

echo "############################################################"
echo "#  AnyTool-Agent Full Pipeline"
echo "#  Backbone: ${BACKBONE_MODEL}"
echo "#  Environment: ${ENV_TYPE}"
echo "#  Timestamp: ${TIMESTAMP}"
echo "############################################################"

# ---- Stage 1: Data Synthesis ----
echo ""
echo "========== Stage 1: API-Guided Data Synthesis =========="
bash scripts/run_data_synthesis.sh "${ENV_TYPE}" 800

# Convert distilled trajectories to SFT parquet (outcome threshold 0.95).
echo "Converting trajectories to SFT parquet..."
python -m anytool_agent.tools.prepare_sft_data \
    --input "${GEN_OUTPUT_DIR:-./data/synthesized}/sft_distill_trajectories.jsonl" \
    --output_dir sft_data \
    --prefix "${ENV_TYPE}_sft" \
    --min_outcome 0.95

SFT_TRAIN="sft_data/${ENV_TYPE}_sft_train.parquet"
SFT_VAL="sft_data/${ENV_TYPE}_sft_val.parquet"

# ---- Stage 2: SFT ----
echo ""
echo "========== Stage 2: Supervised Fine-Tuning =========="
SFT_EXP="anytool_sft_${ENV_TYPE}_${TIMESTAMP}"
bash scripts/run_sft.sh "${BACKBONE_MODEL}" "${SFT_TRAIN}" "${SFT_VAL}" "${SFT_EXP}"
SFT_CKPT="checkpoints/${SFT_EXP}"

# ---- Stage 3: EGPO RL ----
echo ""
echo "========== Stage 3: EGPO Reinforcement Learning =========="
EGPO_EXP="egpo_${ENV_TYPE}_${TIMESTAMP}"
bash scripts/run_rl_egpo.sh "${SFT_CKPT}" "${ENV_TYPE}" "${EGPO_EXP}"

echo ""
echo "############################################################"
echo "#  Full Pipeline Complete!"
echo "#  SFT checkpoint: ${SFT_CKPT}"
echo "#  EGPO checkpoint: checkpoints/${EGPO_EXP}"
echo "#  Results: experiments/${EGPO_EXP}/validation_log/"
echo "############################################################"
