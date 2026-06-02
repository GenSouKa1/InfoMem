#!/usr/bin/env bash
set -xeuo pipefail


# Set project, dataset, runtime-env, and checkpoint locations.
PROJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT=${DATASET_ROOT:-"${PROJ_ROOT}"}
WORKING_DIR=${WORKING_DIR:-"${PROJ_ROOT}"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}

# Point to the local base model and prepared HotpotQA train/val parquet files.
MODEL_PATH="YOUR_MODEL_PATH"
VAL_PATH=${VAL_PATH:-"${DATASET_ROOT}/hotpotqa/hotpotqa_dev.parquet"}
TRAIN_PATH=${TRAIN_PATH:-"${DATASET_ROOT}/hotpotqa/hotpotqa_train_32k_downSampled_n64_i1.parquet"}

# Define experiment naming and output directory defaults.
EXP="InfoMem_1d5B"
PROJ_DIR=${PROJ_DIR:-"${PROJ_ROOT}/${EXP}"}
LOG_DIR=${LOG_DIR:-"${WORKING_DIR}/training_log"}
mkdir -p $LOG_DIR
TIMESTAMP=${TIMESTAMP:-$(date +"%Y-%m-%d_%H-%M-%S")}
TRAIN_LOG_PATH=${TRAIN_LOG_PATH:-"${LOG_DIR}/${TIMESTAMP}_main_ppo.log"}

# Keep the model sequence length settings aligned with the original 7B script.
MAXLEN=${MAXLEN:-8192}
MAX_NEW_TOKEN=${MAX_NEW_TOKEN:-1024}

# Keep the PPO, rollout, and saving hyperparameters aligned with the original 7B script.
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-256}
ROLLOUT_N=${ROLLOUT_N:-8}
VAL_N=${VAL_N:-1}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-64}
FSDP_SIZE=${FSDP_SIZE:-8}
ULYSSES_SP_SIZE=1

TP_SIZE=${TP_SIZE:-1}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.6}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-60}
SAVE_FREQ=${SAVE_FREQ:-2}
TEST_FREQ=${TEST_FREQ:-2}
LR_WARMUP_STEP=2        # 1epoch

# algorithm hyperparams
LAST_MEMORY_ONLY=True
RGAIN_BETA=0.2
STANDARDIZE_RGAIN=True
RGAIN_ZSCORE_SUCCESS_WEIGHT=1.0
RGAIN_ZSCORE_WRONG_WEIGHT=0.0
RGAIN_PMI_WITH_QUERY=False
REWARD_OUTCOME_WEIGHT=1.0
LEARNING_RATE=1e-6

# wandb log config
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_DIR="${PROJ_DIR}/wandb_log"

# vllm engine config
export VLLM_ENGINE_VERSION=v0
export VLLM_USE_V1=0

python3 -m verl.trainer.main_ppo \
    recurrent.enable=memory \
    recurrent.memory.config.chunk_size=5000 \
    algorithm.adv_estimator=grpo \
    algorithm.grpo_use_adv=True \
    trainer.save_freq=$SAVE_FREQ \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.rollout.val_kwargs.n=$VAL_N \
    trainer.logger=['console','wandb'] \
    actor_rollout_ref.actor.optim.lr_warmup_steps=$LR_WARMUP_STEP \
    actor_rollout_ref.actor.clip_ratio_high=0.20 \
    actor_rollout_ref.actor.entropy_coeff=0.000 \
    data.train_files=$TRAIN_PATH \
    data.val_files=$VAL_PATH \
    data.shuffle=False \
    data.filter_overlong_prompts=True \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.truncation='center' \
    +data.context_key='context' \
    data.max_prompt_length=$MAXLEN \
    data.max_response_length=$MAX_NEW_TOKEN \
    reward_model.reward_manager='thread' \
    actor_rollout_ref.model.path=$MODEL_PATH  \
    actor_rollout_ref.actor.optim.lr=$LEARNING_RATE \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=$ULYSSES_SP_SIZE \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=$FSDP_SIZE \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=1 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$TP_SIZE \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTILIZATION \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384\
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    algorithm.kl_ctrl.kl_coef=0.001 \
    algorithm.reward_outcome_weight=$REWARD_OUTCOME_WEIGHT \
    algorithm.memory_rgain_beta=$RGAIN_BETA \
    algorithm.rgain_pmi_with_query=$RGAIN_PMI_WITH_QUERY \
    algorithm.standardize_rgain=$STANDARDIZE_RGAIN \
    algorithm.memory_rgain_zscore_success_weight=$RGAIN_ZSCORE_SUCCESS_WEIGHT \
    algorithm.memory_rgain_zscore_wrong_weight=$RGAIN_ZSCORE_WRONG_WEIGHT \
    algorithm.last_memory_only=$LAST_MEMORY_ONLY \
    trainer.critic_warmup=0 \
    trainer.project_name='info-memory-agent' \
    trainer.experiment_name=${EXP} \
    trainer.val_before_train=True \
    trainer.default_hdfs_dir=null \
    trainer.default_local_dir=$PROJ_DIR \
    trainer.total_epochs=$TOTAL_EPOCHS \
    > "${TRAIN_LOG_PATH}" 2>&1
