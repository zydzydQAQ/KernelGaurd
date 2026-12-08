#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${KERNELGUARD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
EXPORT_DIR="${KERNELGUARD_EXPORT_DIR:-${PROJECT_DIR}/exports}"
IMAGE_TAG="${IMAGE_TAG:-kernelguard:ae-v1}"
OUT_TAR="${EXPORT_DIR}/kernelguard_ae_v1.tar.zst"

mkdir -p "${EXPORT_DIR}"

echo "[KernelGuard] Building Docker image ${IMAGE_TAG}..."
BUILD_ARGS=()
EFF_HTTP_PROXY="${http_proxy:-${HTTP_PROXY:-}}"
EFF_HTTPS_PROXY="${https_proxy:-${HTTPS_PROXY:-}}"
if [[ -n "${EFF_HTTP_PROXY}" ]]; then
    BUILD_ARGS+=(--build-arg "HTTP_PROXY=${EFF_HTTP_PROXY}" --build-arg "http_proxy=${EFF_HTTP_PROXY}")
fi
if [[ -n "${EFF_HTTPS_PROXY}" ]]; then
    BUILD_ARGS+=(--build-arg "HTTPS_PROXY=${EFF_HTTPS_PROXY}" --build-arg "https_proxy=${EFF_HTTPS_PROXY}")
fi

docker build --network=host "${BUILD_ARGS[@]}" -t "${IMAGE_TAG}" "${PROJECT_DIR}"

echo "[KernelGuard] Running container smoke test on A100 (GPU 0)..."
docker run --rm --gpus '"device=0"' --ipc=host \
    "${IMAGE_TAG}" \
    bash -c "/opt/kernelguard_build/kg_cpp_test && LD_PRELOAD=/opt/kernelguard_build/libkernelguard_hook.so /opt/kernelguard_build/kg_hook_test && python3 -c 'import torch, triton, kernelguard; print(\"OK:\", torch.__version__, triton.__version__, torch.cuda.get_device_name(0))'"

echo "[KernelGuard] Exporting ${IMAGE_TAG} -> ${OUT_TAR} (for 8xA100 docker load)..."
if command -v zstd >/dev/null 2>&1; then
    docker save "${IMAGE_TAG}" | zstd -T0 -3 -f -o "${OUT_TAR}"
    zstd -t "${OUT_TAR}"
else
    docker save "${IMAGE_TAG}" | docker run --rm -i --entrypoint "" -v "${EXPORT_DIR}:/exports" "${IMAGE_TAG}" zstd -T0 -3 -f -o /exports/kernelguard_ae_v1.tar.zst
    docker run --rm --entrypoint "" -v "${EXPORT_DIR}:/exports" "${IMAGE_TAG}" zstd -t /exports/kernelguard_ae_v1.tar.zst
fi

ls -lh "${OUT_TAR}"
echo "[KernelGuard] Export complete! On 8xA100 run:"
echo "  zstd -d -c ${OUT_TAR} | docker load"
