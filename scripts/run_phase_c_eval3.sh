#!/usr/bin/env bash
set -euo pipefail

# Phase C Orchestrator: Round-Alternating Live 5-Round Multi-Turn Evolution + Same-Trace Replay
# Runs cleanly on 1xA100-40GB (1410 MHz locked) by alternating vLLM and KernelGuard containers.

REPO="${KERNELGUARD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS="${KERNELGUARD_MODELS_DIR:-${REPO}/models}"
VLLM_IMG="${VLLM_IMG:-vllm/vllm-openai:latest}"
KG_IMG="${KG_IMG:-kernelguard:ae-v1}"
STATE_DIR="/workspace/KernelGuard/results/eval3_live_state"

for R in 1 2 3 4 5; do
  echo "=================================================================="
  echo "[Phase C] Round ${R}/5 — Stage 1: vLLM Generation (Qwen3-32B-AWQ)"
  echo "=================================================================="
  docker run --rm --gpus '"device=0"' --ipc=host --entrypoint "" \
    -e PYTHONPATH=/workspace/KernelGuard:/workspace/KernelGuard/python \
    -v "${REPO}:/workspace/KernelGuard" \
    -v "${MODELS}:/models:ro" \
    "${VLLM_IMG}" \
    python3 /workspace/KernelGuard/benchmarks/eval/eval3_live_multiturn_evolution.py \
      --stage gen-round --round "${R}" --state-dir "${STATE_DIR}" \
      --model-path /models/Qwen__Qwen3-32B-AWQ \
      --quant awq_marlin --seeds-per-task 2

  echo "=================================================================="
  echo "[Phase C] Round ${R}/5 — Stage 2: A100 Evaluation (KG vs Subproc)"
  echo "=================================================================="
  docker run --rm --gpus '"device=0"' --ipc=host \
    -v "${REPO}/results:/workspace/KernelGuard/results" \
    -v "${REPO}/benchmarks/eval/eval3_live_multiturn_evolution.py:/workspace/KernelGuard/benchmarks/eval/eval3_live_multiturn_evolution.py:ro" \
    -v "${REPO}/benchmarks/motivation/exp_m1_wild_a100_study.py:/workspace/KernelGuard/benchmarks/motivation/exp_m1_wild_a100_study.py:ro" \
    "${KG_IMG}" \
    python3 /workspace/KernelGuard/benchmarks/eval/eval3_live_multiturn_evolution.py \
      --stage eval-round --round "${R}" --state-dir "${STATE_DIR}"
done

echo "=================================================================="
echo "[Phase C] Stage 3: Controlled Same-Trace Throughput Replay (1410 MHz)"
echo "=================================================================="
docker run --rm --gpus '"device=0"' --ipc=host \
  -v "${REPO}/results:/workspace/KernelGuard/results" \
  -v "${REPO}/benchmarks/eval/eval3_live_multiturn_evolution.py:/workspace/KernelGuard/benchmarks/eval/eval3_live_multiturn_evolution.py:ro" \
  -v "${REPO}/benchmarks/motivation/exp_m1_wild_a100_study.py:/workspace/KernelGuard/benchmarks/motivation/exp_m1_wild_a100_study.py:ro" \
  "${KG_IMG}" \
  python3 /workspace/KernelGuard/benchmarks/eval/eval3_live_multiturn_evolution.py \
    --stage replay-throughput --state-dir "${STATE_DIR}" \
    --trace-len 80 --san-slice 80 \
    --out /workspace/KernelGuard/results/eval3_live_multiturn_evolution.json

echo "[Phase C] DONE! Results at ${REPO}/results/eval3_live_multiturn_evolution.json"
