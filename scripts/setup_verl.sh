#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VERL_DIR=${VERL_DIR:-"${ROOT_DIR}/verl"}
VERL_REPO=${VERL_REPO:-https://github.com/verl-project/verl.git}
VERL_TAG=${VERL_TAG:-v0.8.0}
VERL_COMMIT=${VERL_COMMIT:-7aed6b230776f963fa09509c10d9c3a767d1102c}
INSTALL_VERL=${INSTALL_VERL:-1}

mkdir -p "$(dirname "${VERL_DIR}")"
if [[ -d "${VERL_DIR}/.git" ]]; then
    git -C "${VERL_DIR}" fetch --tags origin "${VERL_TAG}"
    git -C "${VERL_DIR}" checkout --detach "${VERL_COMMIT}"

    actual_commit=$(git -C "${VERL_DIR}" rev-parse HEAD)
    if [[ "${actual_commit}" != "${VERL_COMMIT}" ]]; then
        echo "Expected verl ${VERL_COMMIT}, got ${actual_commit}" >&2
        exit 1
    fi
elif [[ -d "${VERL_DIR}/verl" ]]; then
    actual_commit="vendored:${VERL_COMMIT}"
else
    git clone --filter=blob:none --branch "${VERL_TAG}" "${VERL_REPO}" "${VERL_DIR}"
    git -C "${VERL_DIR}" checkout --detach "${VERL_COMMIT}"

    actual_commit=$(git -C "${VERL_DIR}" rev-parse HEAD)
    if [[ "${actual_commit}" != "${VERL_COMMIT}" ]]; then
        echo "Expected verl ${VERL_COMMIT}, got ${actual_commit}" >&2
        exit 1
    fi
fi

if [[ "${INSTALL_VERL}" == "1" ]]; then
    python -m pip install -r "${ROOT_DIR}/requirements.txt" -e "${VERL_DIR}"
    python - <<'PY'
from verl.utils.dataset.rl_dataset import RLHFDataset

missing = [
    name
    for name in ("_build_messages", "_process_multi_modal_info", "process_multi_modal_info")
    if not hasattr(RLHFDataset, name)
]
if missing:
    raise SystemExit(f"Installed verl is missing required RLHFDataset helpers: {missing}")
PY
fi

echo "verl ${VERL_TAG} ready at ${VERL_DIR} (${actual_commit})"
