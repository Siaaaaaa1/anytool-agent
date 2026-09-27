#!/bin/bash
# ==============================================================================
# AnyTool-Agent: EGPO Reinforcement Learning
#
# Runs EGPO (Execution-Grounded Policy Optimization) RL training from an SFT
# checkpoint. Supports AppWorld and BFCL environments.
#
# Usage:
#   bash scripts/run_rl_egpo.sh <sft_model_path> [env_type] [exp_name]
#
# Paper: Table 1 — step 60 peak: 55.2% avg@4, 77.4% best@4 (AppWorld, Qwen3-4B)
# Hyperparameters (Table 3):
#   GRPO, group N=8, batch 64, lr 5e-7, KL β=0.01 (type=kl),
#   temp 0.7, val every 5 steps with n=4,
#   mean-only GRPO normalization, modulation α=0.6, scarcity cap κ=5,
#   w_api=w_hal=w_fmt=1.0 (config key w_rep is the hallucination channel),
#   grad_clip=5.0, tensor parallelism 2, max env workers 64,
#   loss_agg_mode=seq-mean-token-sum, optimizer_offload=true
#
# Example:
#   bash scripts/run_rl_egpo.sh checkpoints/anytool_sft_4b appworld egpo_4b
# ==============================================================================
set -euo pipefail

SFT_MODEL="${1:?Usage: $0 <sft_model_path> [env_type] [exp_name]}"
ENV_TYPE="${2:-appworld}"
EXP_NAME="${3:-egpo_${ENV_TYPE}}"

if [ -f .env ]; then
    export $(grep -v '^#' .env | xargs)
fi

echo "============================================================"
echo "AnyTool-Agent EGPO RL Training"
echo "  SFT model: ${SFT_MODEL}"
echo "  Environment: ${ENV_TYPE}"
echo "  Experiment: ${EXP_NAME}"
echo "  Algorithm: EGPO (GRPO + Execution-Grounded reweighting)"
echo "  Group size: 8, Batch: 64, LR: 5e-7, KL: 0.01 (type=kl), Temp: 0.7"
echo "  Modulation: alpha=0.6, mean-only outcome advantage, scarcity cap=5"
echo "  Action-score weights: w_api=1.0, w_hal(w_rep)=1.0, w_fmt=1.0"
echo "============================================================"

SYNTH_DIR="${GEN_OUTPUT_DIR:-./data/synthesized}"
VAL_TYPE="${VAL_TYPE:-val}"
STRATEGY="api_driven"
GRADER="api_process_env_judge"
POOL_ARGS=""
if [ "${ENV_TYPE}" = "appworld" ]; then
    # 90 official train tasks * 0.667 = 60 synthesized tasks (Table 7).
    POOL_ARGS="task_manager.train_data_path=${SYNTH_DIR}/tasks_explored.train.json task_manager.mixture.synthetic_data_ratio=0.667"
    if [ ! -f "${SYNTH_DIR}/tasks_explored.train.json" ]; then
        echo "WARNING: ${SYNTH_DIR}/tasks_explored.train.json is missing."
        echo "Run scripts/run_data_synthesis.sh first, or training uses official train tasks only."
    fi
elif [ "${ENV_TYPE}" = "bfcl" ]; then
    STRATEGY="bfcl"
    GRADER="bfcl_process"
    POOL_ARGS="task_manager.mixture.synthetic_data_ratio=0"
    export BFCL_CATEGORY_LIST="${BFCL_CATEGORY_LIST:-multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context}"
    export BFCL_GEN_DATA_PATH="${BFCL_GEN_DATA_PATH:-${SYNTH_DIR}/generated_tasks.jsonl}"
fi

# Start the environment service in background
echo "[1/2] Starting environment service on port 8080..."
if [ "${ENV_TYPE}" = "appworld" ]; then
    bash env_service/launch_script/appworld_single.sh &
elif [ "${ENV_TYPE}" = "bfcl" ]; then
    bash env_service/launch_script/bfcl_service.sh &
else
    python -m env_service.env_service --env "${ENV_TYPE}" --port 8080 &
fi
ENV_PID=$!
sleep 5
echo "Validation split selector: data.val_type=${VAL_TYPE}"
echo "  AppWorld val -> official dev (checkpoint selection). test_normal -> final test."
echo "  BFCL val -> synthetic holdout. eval -> official multi-turn instances."

echo "[2/2] Starting EGPO RL training..."
python -m anytool_agent.main_ppo \
    --config-path=config \
    --config-name=anytool_agent \
    ray_init.address=auto \
    env_service.env_type="${ENV_TYPE}" \
    env_service.env_url="http://127.0.0.1:8080" \
    seed=1 \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=1.0 \
    algorithm.norm_adv_by_std_in_grpo=False \
    algorithm.w_outcome=1.0 \
    algorithm.modulation_alpha=0.6 \
    algorithm.modulation_beta=2.5 \
    algorithm.modulation_gamma=0.0 \
    algorithm.enable_api_group_standardization=false \
    algorithm.use_uniform_api_weight=false \
    algorithm.w_api=1.0 algorithm.w_fmt=1.0 algorithm.w_rep=1.0 \
    algorithm.pgna_delta=0.0 algorithm.pgna_neutral_threshold=0.05 \
    data.train_batch_size=64 \
    data.val_type="${VAL_TYPE}" \
    data.max_prompt_length=4096 \
    data.max_response_length=20480 \
    actor_rollout_ref.model.path="${SFT_MODEL}" \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.actor.optim.lr=5e-7 \
    actor_rollout_ref.actor.grad_clip=5.0 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.use_kl_loss=true \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=kl \
    actor_rollout_ref.actor.off_cliprange_high=0.6 \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum \
    actor_rollout_ref.actor.entropy_coeff=0.001 \
    actor_rollout_ref.actor.clip_ratio=0.2 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.30 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.mode=async \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.temperature=0.7 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_model_len=32768 \
    actor_rollout_ref.rollout.prompt_length=20480 \
    actor_rollout_ref.rollout.response_length=8192 \
    actor_rollout_ref.rollout.enable_gt_process_reward=true \
    actor_rollout_ref.rollout.max_env_worker=64 \
    actor_rollout_ref.rollout.val_kwargs.n=4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.top_p=1.0 \
    actor_rollout_ref.ref.fsdp_config.param_offload=false \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768 \
    critic.ppo_max_token_len_per_gpu=32768 \
    critic.forward_max_token_len_per_gpu=32768 \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.critic_warmup=0 \
    trainer.logger="['console','wandb']" \
    trainer.project_name="AnyTool-Agent" \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    trainer.total_epochs=100 \
    trainer.val_before_train=true \
    trainer.default_local_dir="checkpoints/${EXP_NAME}" \
    trainer.validation_data_dir="experiments/${EXP_NAME}/validation_log" \
    trainer.rollout_data_dir="experiments/${EXP_NAME}/rollout_log" \
    task_manager.strategy="${STRATEGY}" \
    task_manager.grader.original_grader="${GRADER}" \
    task_manager.mixture.use_original_tasks=true \
    ${POOL_ARGS} \
    task_manager.strategy_args.max_explore_step=30 \
    task_manager.strategy_args.max_llm_retries=6 \
    thread_pool.max_workers=64 \
    task_manager.generate_task_only=false \
    2>&1 | tee "logs/rl_${EXP_NAME}.log"

# Cleanup
kill ${ENV_PID} 2>/dev/null || true
echo "EGPO RL training complete. Checkpoint: checkpoints/${EXP_NAME}"
echo "Validation results: experiments/${EXP_NAME}/validation_log/"
echo ""
echo "To compute metrics:"
echo "  python scripts/eval_mean_best_at4.py experiments/${EXP_NAME}/validation_log/60.jsonl"
