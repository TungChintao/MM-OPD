#!/usr/bin/env bash
# Qwen3.5-9B MM-OPD training. Activate your Python environment before running.
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/verl${PYTHONPATH:+:${PYTHONPATH}}"

# Set STUDENT_MODEL and DATA_ROOT to your local directories before training.
STUDENT_MODEL=${STUDENT_MODEL:-/path/to/Qwen3.5-9B}
# Relative image paths in the Parquet files are resolved under DATA_ROOT.
DATA_ROOT=${DATA_ROOT:-/path/to/MM-OPD-32K}
TRAIN_FILES=${TRAIN_FILES:-"[\"${DATA_ROOT}/chart/chart.parquet\",\"${DATA_ROOT}/general/general.parquet\",\"${DATA_ROOT}/reason/reason.parquet\"]"}
VAL_FILES=${VAL_FILES:-${TRAIN_FILES}}

NNODES=${NNODES:-1}
NGPUS_PER_NODE=${NGPUS_PER_NODE:-8}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-256}       # Number of prompts per batch.
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-256}
ROLLOUT_N=${ROLLOUT_N:-2}                     # Responses generated per prompt.
MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-6144}
MAX_TEACHER_PROMPT_LENGTH=${MAX_TEACHER_PROMPT_LENGTH:-10240}
MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-8192}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-24576}
IMAGE_MAX_PIXELS=${IMAGE_MAX_PIXELS:-5242880}
DATALOADER_NUM_WORKERS=${DATALOADER_NUM_WORKERS:-16}
DO_OFFLOAD=${DO_OFFLOAD:-True}                # Offload parameters and activations to CPU.
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-False} # Offload optimizer states to CPU when enabled.
ACTOR_STRATEGY=${ACTOR_STRATEGY:-fsdp2}
ENABLE_THINKING=${ENABLE_THINKING:-False}

# Distillation target and teacher.
MMOPD_OBJECTIVE=${MMOPD_OBJECTIVE:-distill_loss}
MMOPD_TOKEN_STRATEGY=${MMOPD_TOKEN_STRATEGY:-topk}
MMOPD_TOPK_SOURCE=${MMOPD_TOPK_SOURCE:-teacher}
SELF_DISTILLATION_TOPK=${SELF_DISTILLATION_TOPK:-100}
SELF_DISTILLATION_ADD_TAIL=${SELF_DISTILLATION_ADD_TAIL:-True} # Group remaining vocabulary into a tail bucket.
MMOPD_DIVERGENCE_TARGET_WEIGHT=${MMOPD_DIVERGENCE_TARGET_WEIGHT:-0.5} # 0: forward KL; 0.5: JSD; 1: reverse KL.
SELF_DISTILLATION_IS_CLIP=${SELF_DISTILLATION_IS_CLIP:-2.0}    # Maximum importance-sampling weight.
MMOPD_TARGET_REFORMULATION=${MMOPD_TARGET_REFORMULATION:-residual_corrected} # teacher or residual_corrected.
MMOPD_RESIDUAL_TANH_SCALE=${MMOPD_RESIDUAL_TANH_SCALE:-10.0}  # Bound the residual with gamma * tanh(residual / gamma).
TEACHER_INCLUDE_IMAGE=${TEACHER_INCLUDE_IMAGE:-True}
TEACHER_MODE=${TEACHER_MODE:-frozen}           # frozen, ema, or current; residual_corrected requires frozen/ema.
TEACHER_PATH=${TEACHER_PATH:-}                # Optional local checkpoint for a frozen teacher.
TEACHER_UPDATE_RATE=${TEACHER_UPDATE_RATE:-0.05} # EMA update rate; unused for frozen teachers.
MMOPD_OPD_KL_COEF=${MMOPD_OPD_KL_COEF:-0.1}    # Used only by the grpo_opd objective.

ACTOR_LR=${ACTOR_LR:-1e-6}
LR_WARMUP_STEPS=${LR_WARMUP_STEPS:-10}
ROLLOUT_TP=${ROLLOUT_TP:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
SAVE_FREQ=${SAVE_FREQ:-50}
TEST_FREQ=${TEST_FREQ:--1}                    # -1 disables validation during training.
PROJECT_NAME=${PROJECT_NAME:-mm_opd}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen35_9b_mmopd}
TRAINER_LOGGER=${TRAINER_LOGGER:-'["console"]'} # Add "wandb" after configuring W&B in your environment.

ROLLOUT_MAX_MODEL_LEN=$(( MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1 ))

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    critic.enable=False
    data.train_files="${TRAIN_FILES}"
    data.val_files="${VAL_FILES}"
    +data.data_root="${DATA_ROOT}"
    data.train_batch_size="${TRAIN_BATCH_SIZE}"
    data.max_prompt_length="${MAX_PROMPT_LENGTH}"
    data.max_response_length="${MAX_RESPONSE_LENGTH}"
    data.dataloader_num_workers="${DATALOADER_NUM_WORKERS}"
    data.image_patch_size=16
    data.filter_overlong_prompts=False
    data.truncation=error
    data.image_key=image
    data.custom_cls.path="${ROOT_DIR}/mm_opd/data/dataset.py"
    data.custom_cls.name=MMOPDDataset
    +data.apply_chat_template_kwargs.enable_thinking="${ENABLE_THINKING}"
)
if [[ -n "${IMAGE_MAX_PIXELS}" ]]; then
    DATA+=(
        +data.mm_opd_image_max_pixels="${IMAGE_MAX_PIXELS}"
        +data.mm_processor_kwargs.max_pixels="${IMAGE_MAX_PIXELS}"
    )
fi

MODEL=(
    actor_rollout_ref.model.path="${STUDENT_MODEL}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.enable_activation_offload="${DO_OFFLOAD}"
    actor_rollout_ref.model.use_fused_kernels=False
)

ACTOR=(
    actor_rollout_ref.actor._target_=mm_opd.config.MMOPDFSDPActorConfig
    actor_rollout_ref.actor.strategy="${ACTOR_STRATEGY}"
    actor_rollout_ref.actor.optim.lr="${ACTOR_LR}"
    actor_rollout_ref.actor.optim.lr_warmup_steps="${LR_WARMUP_STEPS}"
    actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BATCH_SIZE}"
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
    actor_rollout_ref.actor.fsdp_config.param_offload="${DO_OFFLOAD}"
    actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OPTIMIZER_OFFLOAD}"
    actor_rollout_ref.actor.use_kl_loss=False
    actor_rollout_ref.actor.policy_loss.loss_mode=mmopd
    +actor_rollout_ref.actor.self_distillation.objective="${MMOPD_OBJECTIVE}"
    +actor_rollout_ref.actor.self_distillation.token_strategy="${MMOPD_TOKEN_STRATEGY}"
    +actor_rollout_ref.actor.self_distillation.topk_source="${MMOPD_TOPK_SOURCE}"
    +actor_rollout_ref.actor.self_distillation.opd_kl_coef="${MMOPD_OPD_KL_COEF}"
    +actor_rollout_ref.actor.self_distillation.target_reformulation="${MMOPD_TARGET_REFORMULATION}"
    +actor_rollout_ref.actor.self_distillation.residual_tanh_scale="${MMOPD_RESIDUAL_TANH_SCALE}"
    +actor_rollout_ref.actor.self_distillation.teacher_mode="${TEACHER_MODE}"
    +actor_rollout_ref.actor.self_distillation.teacher_path="${TEACHER_PATH}"
    +actor_rollout_ref.actor.self_distillation.teacher_update_rate="${TEACHER_UPDATE_RATE}"
    +actor_rollout_ref.actor.self_distillation.teacher_include_image="${TEACHER_INCLUDE_IMAGE}"
    +actor_rollout_ref.actor.self_distillation.divergence_target_weight="${MMOPD_DIVERGENCE_TARGET_WEIGHT}"
    +actor_rollout_ref.actor.self_distillation.distillation_topk="${SELF_DISTILLATION_TOPK}"
    +actor_rollout_ref.actor.self_distillation.distillation_add_tail="${SELF_DISTILLATION_ADD_TAIL}"
    +actor_rollout_ref.actor.self_distillation.is_clip="${SELF_DISTILLATION_IS_CLIP}"
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.prompt_length="${MAX_PROMPT_LENGTH}"
    actor_rollout_ref.rollout.response_length="${MAX_RESPONSE_LENGTH}"
    actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP}"
    actor_rollout_ref.rollout.gpu_memory_utilization="${ROLLOUT_GPU_MEM_UTIL}"
    actor_rollout_ref.rollout.n="${ROLLOUT_N}"
    actor_rollout_ref.rollout.max_model_len="${ROLLOUT_MAX_MODEL_LEN}"
    actor_rollout_ref.rollout.max_num_batched_tokens="${PPO_MAX_TOKEN_LEN_PER_GPU}"
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="${PPO_MAX_TOKEN_LEN_PER_GPU}"
    +actor_rollout_ref.rollout.agent.agent_loop_manager_class=mm_opd.rollout.manager.MMOPDAgentLoopManager
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0
)

REF=(
    actor_rollout_ref.ref.fsdp_config.param_offload="${DO_OFFLOAD}"
)

TRAINER=(
    trainer.logger="${TRAINER_LOGGER}"
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node="${NGPUS_PER_NODE}"
    trainer.nnodes="${NNODES}"
    trainer.val_before_train=False
    trainer.save_freq="${SAVE_FREQ}"
    trainer.max_actor_ckpt_to_keep=2
    trainer.test_freq="${TEST_FREQ}"
    trainer.total_epochs="${TOTAL_EPOCHS}"
)

DISTILLATION=(
    distillation.enabled=False
    distillation.n_gpus_per_node=0
    distillation.nnodes=0
)

REWARD=(
    reward.custom_reward_function.path="${ROOT_DIR}/mm_opd/rewards/match_reward.py"
    reward.custom_reward_function.name=compute_score
)

MM_OPD=(
    +mm_opd.teacher_include_image="${TEACHER_INCLUDE_IMAGE}"
    +mm_opd.max_teacher_prompt_length="${MAX_TEACHER_PROMPT_LENGTH}"
)


python3 -m mm_opd.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${TRAINER[@]}" \
    "${DISTILLATION[@]}" \
    "${REWARD[@]}" \
    "${MM_OPD[@]}" \
    "$@"
