#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${KERNELGUARD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS_DIR="${KERNELGUARD_MODELS_DIR:-}"
IMAGE_TAG="${IMAGE_TAG:-kernelguard:ae-v1}"
GPU_SPEC="${GPU_SPEC:-device=0}"

VOL_ARGS=(-v "${REPO_DIR}/results:/workspace/KernelGuard/results")
if [[ -n "${MODELS_DIR}" && -d "${MODELS_DIR}" ]]; then
    VOL_ARGS+=(-v "${MODELS_DIR}:/models:ro")
fi

exec docker run --rm -it \
    --gpus "\"${GPU_SPEC}\"" \
    --ipc=host \
    --network=host \
    --ulimit memlock=-1 \
    "${VOL_ARGS[@]}" \
    -e CUDA_CACHE_DISABLE=0 \
    -w /workspace/KernelGuard \
    "${IMAGE_TAG}" "$@"
