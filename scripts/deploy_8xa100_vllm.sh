#!/usr/bin/env bash
# 8xA100 40GB PCIe Deployment Script (Section 7.1 & 7.2)
# NUMA 0 (GPU 0-3): vLLM Generator Pool | NUMA 1 (GPU 4-7): KernelGuard Sandbox Evaluation Pool
#
# Mode 1 (all-online, default):
#   GPU 0,1 (TP=2): cognition-ai/Kevin-32B (BF16, Port 8001)
#   GPU 2   (TP=1): facebook/KernelLLM     (BF16, Port 8002)
#   GPU 3   (TP=1): Qwen/Qwen3-32B-AWQ     (W4A16, Port 8003)
#
# Mode 2 (full-bf16-sleep):
#   GPU 0,1 (TP=2): cognition-ai/Kevin-32B (BF16, --enable-sleep-mode, Port 8001)
#   GPU 2,3 (TP=2): Qwen/Qwen3-32B         (BF16, --enable-sleep-mode, Port 8003)
#   (Sleep Kevin-32B via POST /sleep?level=1 when switching to Triton KernelLLM-8B batch)

set -euo pipefail

MODE="${1:-mode1}"
REPO_DIR="${KERNELGUARD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS_DIR="${MODELS_DIR:-${REPO_DIR}/models}"
LOG_DIR="${LOG_DIR:-/workspace/KernelGuard/results/vllm_logs}"
mkdir -p "${LOG_DIR}"

echo "[KernelGuard 8xA100] Topology check:"
nvidia-smi topo -m || true

if [[ "${MODE}" == "mode1" ]]; then
  echo "[Mode 1] Launching 3 concurrent vLLM servers pinned to NUMA Node 0 (GPU 0-3)..."

  CUDA_VISIBLE_DEVICES=0,1 numactl --cpunodebind=0 --membind=0 \
    python3 -m vllm.entrypoints.openai.api_server \
      --model "${MODELS_DIR}/cognition-ai__Kevin-32B" \
      --served-model-name kevin-32b \
      --tensor-parallel-size 2 \
      --dtype bfloat16 \
      --gpu-memory-utilization 0.92 \
      --max-model-len 16384 \
      --port 8001 > "${LOG_DIR}/kevin_32b.log" 2>&1 &

  CUDA_VISIBLE_DEVICES=2 numactl --cpunodebind=0 --membind=0 \
    python3 -m vllm.entrypoints.openai.api_server \
      --model "${MODELS_DIR}/facebook__KernelLLM" \
      --served-model-name kernelllm-8b \
      --tensor-parallel-size 1 \
      --dtype bfloat16 \
      --gpu-memory-utilization 0.85 \
      --max-model-len 16384 \
      --port 8002 > "${LOG_DIR}/kernelllm_8b.log" 2>&1 &

  CUDA_VISIBLE_DEVICES=3 numactl --cpunodebind=0 --membind=0 \
    python3 -m vllm.entrypoints.openai.api_server \
      --model "${MODELS_DIR}/Qwen__Qwen3-32B-AWQ" \
      --served-model-name qwen3-32b-awq \
      --tensor-parallel-size 1 \
      --quantization awq \
      --gpu-memory-utilization 0.88 \
      --max-model-len 16384 \
      --port 8003 > "${LOG_DIR}/qwen3_32b_awq.log" 2>&1 &

  echo "[Mode 1] Started ports 8001 (Kevin-32B), 8002 (KernelLLM-8B), 8003 (Qwen3-32B-AWQ)."
  echo "[Mode 1] NUMA Node 1 (GPU 4-7) reserved exclusively for KernelGuard & Baseline eval workers."

elif [[ "${MODE}" == "mode2" ]]; then
  echo "[Mode 2] Launching full BF16 vLLM servers with --enable-sleep-mode on NUMA Node 0 (GPU 0-3)..."

  VLLM_SERVER_DEV_MODE=1 CUDA_VISIBLE_DEVICES=0,1 numactl --cpunodebind=0 --membind=0 \
    python3 -m vllm.entrypoints.openai.api_server \
      --model "${MODELS_DIR}/cognition-ai__Kevin-32B" \
      --served-model-name kevin-32b \
      --tensor-parallel-size 2 \
      --dtype bfloat16 \
      --enable-sleep-mode \
      --gpu-memory-utilization 0.92 \
      --max-model-len 16384 \
      --port 8001 > "${LOG_DIR}/kevin_32b_bf16.log" 2>&1 &

  VLLM_SERVER_DEV_MODE=1 CUDA_VISIBLE_DEVICES=2,3 numactl --cpunodebind=0 --membind=0 \
    python3 -m vllm.entrypoints.openai.api_server \
      --model "${MODELS_DIR}/Qwen__Qwen3-32B" \
      --served-model-name qwen3-32b \
      --tensor-parallel-size 2 \
      --dtype bfloat16 \
      --enable-sleep-mode \
      --gpu-memory-utilization 0.92 \
      --max-model-len 16384 \
      --port 8003 > "${LOG_DIR}/qwen3_32b_bf16.log" 2>&1 &

  echo "[Mode 2] Full BF16 servers started on ports 8001 & 8003."
  echo "  Sleep Kevin-32B:  curl -X POST 'http://127.0.0.1:8001/sleep?level=1'"
  echo "  Wake Kevin-32B:   curl -X POST 'http://127.0.0.1:8001/wake_up'"
else
  echo "Usage: $0 {mode1|mode2}"
  exit 1
fi
