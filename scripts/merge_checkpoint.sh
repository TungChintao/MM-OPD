#!/usr/bin/env bash
# Export an FSDP actor checkpoint as Hugging Face safetensors.
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="${ROOT_DIR}:${ROOT_DIR}/verl${PYTHONPATH:+:${PYTHONPATH}}"

CKPT_DIR=${1:-${CKPT_DIR:?"Set the checkpoint directory as arg1 or CKPT_DIR"}}
CKPT_DIR=$(cd "${CKPT_DIR}" && pwd)
if [[ -d "${CKPT_DIR}/actor" ]]; then
    ACTOR_DIR="${CKPT_DIR}/actor"
    STEP_DIR="${CKPT_DIR}"
elif [[ "$(basename "${CKPT_DIR}")" == "actor" ]]; then
    ACTOR_DIR="${CKPT_DIR}"
    STEP_DIR="$(dirname "${CKPT_DIR}")"
else
    echo "Cannot locate an actor checkpoint in ${CKPT_DIR}" >&2
    exit 1
fi

TARGET_DIR=${2:-${TARGET_DIR:-${STEP_DIR}/hf}}
BASE_MODEL=${BASE_MODEL:?"Set BASE_MODEL to the original local model directory"}

python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${ACTOR_DIR}" \
    --target_dir "${TARGET_DIR}" \
    --base_model_path "${BASE_MODEL}"
