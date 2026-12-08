#!/usr/bin/env bash
set -euo pipefail

# Phase D Overnight Resumable Orchestrator: Full 5,000-8,000 Wild Candidate Census on 1xA100-40GB
# 100% resumable via JSONL checkpoints in results/wild_scale/.
#   Model 1: Qwen/Qwen3-32B-AWQ (awq_marlin): 250 KernelBench CUDA (x4x2=2000) + 184 TritonBench (x4x2=1472) = 3,472
#   Model 2: facebook/KernelLLM (BF16):       250 KernelBench Triton (x4x2=2000) + 184 TritonBench (x4x1=736) = 2,736
#   Model 3: cognition-ai/Kevin-32B (4-bit):  250 KernelBench CUDA (x4x2=2000)                                = 2,000
#   Grand Total: up to 8,208 authentic wild LLM kernel candidates!

REPO="${KERNELGUARD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS="${KERNELGUARD_MODELS_DIR:-${REPO}/models}"
BNB_SITE="${KERNELGUARD_BNB_SITE:-${REPO}/.cache/pylibs_bnb}"
VLLM_IMG="${VLLM_IMG:-vllm/vllm-openai:latest}"
KG_IMG="${KG_IMG:-kernelguard:ae-v1}"
WORK_DIR="/workspace/KernelGuard/results/wild_scale"
BUILD_CACHE="${KERNELGUARD_BUILD_CACHE:-/tmp/kg_phase_d_builds}"
mkdir -p "${BUILD_CACHE}" "${BNB_SITE}"

# Step 1: Model 1 — Qwen3-32B-AWQ (CUDA KernelBench + Triton TritonBench)
echo "=== [Phase D1.1] Generating Qwen3-32B-AWQ on KernelBench L1-L3 (CUDA, 250x4x2=2000) ==="
docker run --rm --gpus '"device=0"' --ipc=host --entrypoint "" \
  -e PYTHONPATH=/workspace/KernelGuard:/workspace/KernelGuard/python \
  -v "${REPO}:/workspace/KernelGuard" \
  -v "${MODELS}:/models:ro" \
  "${VLLM_IMG}" \
  python3 /workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py \
    --stage generate --work-dir "${WORK_DIR}" \
    --model-name Qwen3-32B-AWQ-CUDA \
    --model-path /models/Qwen__Qwen3-32B-AWQ \
    --quant awq_marlin --lang cuda --benchmark kernelbench \
    --samples 4 --rounds 2 --chunk-size 25 --max-tokens 2048

echo "=== [Phase D1.2] Generating Qwen3-32B-AWQ on TritonBench_G_v1 (Triton, 184x4x2=1472) ==="
docker run --rm --gpus '"device=0"' --ipc=host --entrypoint "" \
  -e PYTHONPATH=/workspace/KernelGuard:/workspace/KernelGuard/python \
  -v "${REPO}:/workspace/KernelGuard" \
  -v "${MODELS}:/models:ro" \
  "${VLLM_IMG}" \
  python3 /workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py \
    --stage generate --work-dir "${WORK_DIR}" \
    --model-name Qwen3-32B-AWQ-Triton \
    --model-path /models/Qwen__Qwen3-32B-AWQ \
    --quant awq_marlin --lang triton --benchmark tritonbench \
    --samples 4 --rounds 2 --chunk-size 25 --max-tokens 1600

# Step 2: Model 2 — facebook/KernelLLM (BF16, Official SFT Template on KernelBench + TritonBench)
echo "=== [Phase D1.3] Generating facebook/KernelLLM on KernelBench L1-L3 (Triton, 250x4x2=2000) ==="
docker run --rm --gpus '"device=0"' --ipc=host --entrypoint "" \
  -e PYTHONPATH=/workspace/KernelGuard:/workspace/KernelGuard/python \
  -v "${REPO}:/workspace/KernelGuard" \
  -v "${MODELS}:/models:ro" \
  "${VLLM_IMG}" \
  python3 /workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py \
    --stage generate --work-dir "${WORK_DIR}" \
    --model-name KernelLLM-8B-Triton \
    --model-path /models/facebook__KernelLLM \
    --quant none --lang triton --benchmark kernelbench --use-kernelllm-template \
    --samples 4 --rounds 2 --chunk-size 25 --max-tokens 2048 --temperature 0.8

echo "=== [Phase D1.4] Generating facebook/KernelLLM on TritonBench_G_v1 (Triton, 184x4x1=736) ==="
docker run --rm --gpus '"device=0"' --ipc=host --entrypoint "" \
  -e PYTHONPATH=/workspace/KernelGuard:/workspace/KernelGuard/python \
  -v "${REPO}:/workspace/KernelGuard" \
  -v "${MODELS}:/models:ro" \
  "${VLLM_IMG}" \
  python3 /workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py \
    --stage generate --work-dir "${WORK_DIR}" \
    --model-name KernelLLM-8B-TB \
    --model-path /models/facebook__KernelLLM \
    --quant none --lang triton --benchmark tritonbench --use-kernelllm-template \
    --samples 4 --rounds 1 --chunk-size 25 --max-tokens 1600 --temperature 0.8

# Step 3: Model 3 — cognition-ai/Kevin-32B (4-bit NF4 bitsandbytes on 1xA100-40GB, if download complete)
if [ -f "${MODELS}/cognition-ai__Kevin-32B/model.safetensors.index.json" ]; then
  echo "=== [Phase D1.5] Generating cognition-ai/Kevin-32B (4-bit NF4) on KernelBench L1-L3 (CUDA, 250x4x2=2000) ==="
  docker run --rm --gpus '"device=0"' --ipc=host --entrypoint "" \
    -e PYTHONPATH="${BNB_SITE}:/workspace/KernelGuard:/workspace/KernelGuard/python" \
    -v "${REPO}:/workspace/KernelGuard" \
    -v "${MODELS}:/models:ro" \
    -v "${BNB_SITE}:${BNB_SITE}:ro" \
    "${VLLM_IMG}" \
    python3 /workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py \
      --stage generate --work-dir "${WORK_DIR}" \
      --model-name Kevin-32B-NF4-CUDA \
      --model-path /models/cognition-ai__Kevin-32B \
      --quant bitsandbytes --lang cuda --benchmark kernelbench \
      --samples 4 --rounds 2 --chunk-size 20 --max-tokens 2048 --gpu-mem-util 0.90
fi

# Step 4: Evaluate ALL candidates (24-core parallel precompile + A100 Magic Canary + Prime Shapes)
for M in Qwen3-32B-AWQ-CUDA Qwen3-32B-AWQ-Triton KernelLLM-8B-Triton KernelLLM-8B-TB Kevin-32B-NF4-CUDA; do
  if [ -f "${REPO}/results/wild_scale/candidates_${M}.jsonl" ]; then
    echo "=== [Phase D2] Evaluating ${M} with Magic Canaries + Prime Shapes ==="
    docker run --rm --gpus '"device=0"' --ipc=host \
      -v "${REPO}/results:/workspace/KernelGuard/results" \
      -v "${REPO}/third_party:/workspace/KernelGuard/third_party:ro" \
      -v "${REPO}/benchmarks/motivation/exp_m1_full_scale_a100.py:/workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py:ro" \
      -v "${BUILD_CACHE}:/tmp/kg_phase_d_builds" \
      "${KG_IMG}" \
      python3 /workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py \
        --stage evaluate --work-dir "${WORK_DIR}" --model-name "${M}" \
        --precompile-workers 24 --timeout-s 12.0
  fi
done

# Step 5: KernelGuard-Full Wild Defense Verification + Final Census Aggregation
echo "=== [Phase D3] KernelGuard Defense Verification & Final Census Aggregation ==="
docker run --rm --gpus '"device=0"' --ipc=host \
  -v "${REPO}/results:/workspace/KernelGuard/results" \
  -v "${REPO}/third_party:/workspace/KernelGuard/third_party:ro" \
  -v "${REPO}/benchmarks/motivation/exp_m1_full_scale_a100.py:/workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py:ro" \
  "${KG_IMG}" \
  python3 /workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py \
    --stage kg-defense --work-dir "${WORK_DIR}" \
    --out /workspace/KernelGuard/results/exp_m1_full_scale_census.json

echo "[Phase D] ALL DONE! Report: ${REPO}/results/exp_m1_full_scale_census.json"
