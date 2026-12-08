#!/usr/bin/env bash
set -euo pipefail

unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
export NO_PROXY="127.0.0.1,localhost,*"
export no_proxy="127.0.0.1,localhost,*"

REPO="${KERNELGUARD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS="${KERNELGUARD_MODELS_DIR:-${REPO}/models}"
BNB_SITE="${KERNELGUARD_BNB_SITE:-${REPO}/.cache/pylibs_bnb}"
VLLM_IMG="${VLLM_IMG:-vllm/vllm-openai:latest}"
KG_IMG="${KG_IMG:-kernelguard:ae-v1}"
WORK_DIR="/workspace/KernelGuard/results/wild_scale"
BUILD_CACHE="${KERNELGUARD_BUILD_CACHE:-/dev/shm/kg_phase_d_builds}"

cd "${REPO}"
python3 -m py_compile \
  python/kernelguard/modelnew_sandbox.py \
  benchmarks/motivation/exp_m1_full_scale_a100.py \
  benchmarks/eval/eval_full_corpus_overhead_cdf.py \
  benchmarks/eval/eval3_modelnew_multiturn.py \
  scripts/reaudit_idle_a100.py \
  scripts/generate_paper_figures.py

echo "=== [Step 0] Rebuilding ${KG_IMG} (loop-carried soundness + fail-closed gate) & running C++ tests on GPU 0 ==="
docker ps -q --filter ancestor="${KG_IMG}" | xargs -r docker stop || true
docker build -t "${KG_IMG}" .
docker run --rm --gpus '"device=0"' --ipc=host "${KG_IMG}" /opt/kernelguard_build/kg_cpp_test

# ------------------------------------------------------------------------------
# Step 1: Pillar 4a.2 — 5-Round Live Evolution for cognition-ai/Kevin-32B (reusing warm kg_vllm_kevin on 8099!)
# ------------------------------------------------------------------------------
echo "=== [Step 1] Pillar 4a.2: 5-Round Live Evolution — cognition-ai/Kevin-32B ==="
if ! curl --noproxy '*' -sf http://127.0.0.1:8099/v1/models >/dev/null 2>&1; then
  docker rm -f kg_vllm_kevin 2>/dev/null || true
  docker run -d --rm --name kg_vllm_kevin --gpus '"device=0"' --ipc=host --network=host --entrypoint "" \
    -e PYTHONPATH="${BNB_SITE}" \
    -v "${MODELS}:/models:ro" \
    -v "${BNB_SITE}:${BNB_SITE}:ro" \
    "${VLLM_IMG}" \
    python3 -m vllm.entrypoints.openai.api_server \
      --model /models/cognition-ai__Kevin-32B \
      --quantization bitsandbytes --load-format bitsandbytes --dtype bfloat16 \
      --max-model-len 6144 --gpu-memory-utilization 0.56 \
      --enforce-eager --port 8099 --no-enable-log-requests

  echo "Waiting for kg_vllm_kevin on port 8099..."
  for i in $(seq 1 450); do
    if curl --noproxy '*' -sf http://127.0.0.1:8099/v1/models >/dev/null 2>&1; then
      echo "kg_vllm_kevin READY!"
      break
    fi
    sleep 4
  done
else
  echo "Reusing warm kg_vllm_kevin already serving on port 8099!"
fi

docker run --rm --entrypoint "" -v "${REPO}/results:/workspace/KernelGuard/results" "${KG_IMG}" \
  bash -lc 'rm -f /workspace/KernelGuard/results/eval3_kevin_state/round1_shared.json /workspace/KernelGuard/results/eval3_kevin_state/state.json /workspace/KernelGuard/results/eval3_kevin_state/round[2345]_gen.json /workspace/KernelGuard/results/eval3_kevin_multiturn.json'

for R in 1 2 3 4 5; do
  docker run --rm --network=host --entrypoint "" \
    -e NO_PROXY="*" -e no_proxy="*" \
    -v "${REPO}/results:/workspace/KernelGuard/results" \
    -v "${REPO}/third_party:/workspace/KernelGuard/third_party:ro" \
    -v "${REPO}/benchmarks:/workspace/KernelGuard/benchmarks:ro" \
    -v "${MODELS}:/models:ro" \
    "${KG_IMG}" \
    python3 /workspace/KernelGuard/benchmarks/eval/eval3_modelnew_multiturn.py \
      --stage gen-round --round "${R}" \
      --api-base http://127.0.0.1:8099/v1 \
      --state-dir /workspace/KernelGuard/results/eval3_kevin_state \
      --model-name Kevin-32B-NF4 --model-path /models/cognition-ai__Kevin-32B \
      --lang cuda --seeds 1 --max-tokens 2100

  docker run --rm --gpus '"device=0"' --ipc=host \
    -v "${REPO}/results:/workspace/KernelGuard/results" \
    -v "${REPO}/third_party:/workspace/KernelGuard/third_party:ro" \
    -v "${REPO}/benchmarks:/workspace/KernelGuard/benchmarks:ro" \
    -v "${BUILD_CACHE}:/tmp/kg_phase_d_builds" \
    "${KG_IMG}" \
    python3 /workspace/KernelGuard/benchmarks/eval/eval3_modelnew_multiturn.py \
      --stage eval-round --round "${R}" \
      --build-cache-dir /tmp/kg_phase_d_builds \
      --state-dir /workspace/KernelGuard/results/eval3_kevin_state \
      --model-name Kevin-32B-NF4 --model-path /models/cognition-ai__Kevin-32B \
      --lang cuda --oracle-workers 1 \
      --out /workspace/KernelGuard/results/eval3_kevin_multiturn.json
done
docker stop kg_vllm_kevin || true

# ------------------------------------------------------------------------------
# Step 2: Idle 40GB A100 Clean Re-Audit of Former Canary-OOM Records & Multi-Turn States
# ------------------------------------------------------------------------------
echo "=== [Step 2] Idle 40GB A100 Clean Re-Audit ==="
docker run --rm --gpus '"device=0"' --ipc=host \
  -v "${REPO}/results:/workspace/KernelGuard/results" \
  -v "${REPO}/third_party:/workspace/KernelGuard/third_party:ro" \
  -v "${REPO}/benchmarks:/workspace/KernelGuard/benchmarks:ro" \
  -v "${REPO}/scripts:/workspace/KernelGuard/scripts:ro" \
  -v "${BUILD_CACHE}:/tmp/kg_phase_d_builds" \
  "${KG_IMG}" \
  python3 /workspace/KernelGuard/scripts/reaudit_idle_a100.py

# ------------------------------------------------------------------------------
# Step 3: Pillar 2 — Single-Context Live GPU Defense on ALL Genuine GPU Wild Toxic Kernels (Full 40GB GPU 0!)
# ------------------------------------------------------------------------------
echo "=== [Step 3] Pillar 2: Single-Context Live GPU Defense on ALL GPU Wild Toxic Kernels ==="
docker run --rm --gpus '"device=0"' --ipc=host \
  -v "${REPO}/results:/workspace/KernelGuard/results" \
  -v "${REPO}/third_party:/workspace/KernelGuard/third_party:ro" \
  -v "${REPO}/benchmarks:/workspace/KernelGuard/benchmarks:ro" \
  -v "${BUILD_CACHE}:/tmp/kg_phase_d_builds" \
  "${KG_IMG}" \
  python3 /workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py \
    --stage kg-defense --work-dir "${WORK_DIR}" \
    --build-cache-dir /tmp/kg_phase_d_builds \
    --out /workspace/KernelGuard/results/exp_m1_full_scale_census.json

# ------------------------------------------------------------------------------
# Step 4: Regenerate ALL Publication Figures (PDF + PNG)
# ------------------------------------------------------------------------------
echo "=== [Step 4] Regenerate ALL Publication Figures (PDF + PNG) ==="
docker run --rm --entrypoint "" \
  -v "${REPO}/results:/workspace/KernelGuard/results" \
  -v "${REPO}/scripts:/workspace/KernelGuard/scripts:ro" \
  "${KG_IMG}" \
  python3 /workspace/KernelGuard/scripts/generate_paper_figures.py

echo "=================================================================="
echo "[ALL FOUR PILLARS + FIGURES 100% COMPLETE] $(date -Iseconds)"
echo "=================================================================="
