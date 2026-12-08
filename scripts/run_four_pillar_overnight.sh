#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# KernelGuard v3.0 Comprehensive 8-10 Hour Four-Pillar Overnight Orchestrator
#   Pillar 1 (Phase D-Wild):    3 Models x 434 Tasks (~8,208 Wild Candidates) + Canary/Prime Eval
#   Pillar 2 (Phase D-Defense): Single-Context Live VMM+LD_PRELOAD Defense on ALL Wild Toxic Kernels
#   Pillar 3 (Phase E-CDF):     Dual-Source Full-Corpus Clean Overhead CDF (TritonBench + Clean LLM)
#   Pillar 4 (Phase F & G):     Kevin-32B (CUDA) & KernelLLM (Triton) 5-Round Evolution + V100 (sm_70)
#   Final:                      Regenerate ALL PDF/PNG Publication Figures
# ==============================================================================

REPO="${KERNELGUARD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS="${KERNELGUARD_MODELS_DIR:-${REPO}/models}"
BNB_SITE="${KERNELGUARD_BNB_SITE:-${REPO}/.cache/pylibs_bnb}"
VLLM_IMG="${VLLM_IMG:-vllm/vllm-openai:latest}"
KG_IMG="${KG_IMG:-kernelguard:ae-v1}"
WORK_DIR="/workspace/KernelGuard/results/wild_scale"
BUILD_CACHE="${KERNELGUARD_BUILD_CACHE:-/dev/shm/kg_phase_d_builds}"
V100_BUILD="${KERNELGUARD_V100_BUILD:-/tmp/kg_v100_cu126_build}"
V100_IMG="${V100_IMG:-nvcr.io/nvidia/pytorch:24.12-py3}"
mkdir -p "${BUILD_CACHE}" "${BNB_SITE}" "${V100_BUILD}"

echo "=================================================================="
echo "[Overnight Start] $(date -Iseconds)"
echo "=================================================================="

# ------------------------------------------------------------------------------
# Pillar 4b (Staggered on GPU 1: Tesla V100-32GB sm_70 during GPU 0 vLLM Gen!)
# Runs in background on separate physical GPU 1 so GPU 0 timed runs have 0% noise!
# ------------------------------------------------------------------------------
run_pillar_4b_v100_staggered() {
  echo "[Pillar 4b] Building & running Cross-Arch Volta V100 (sm_70) suite on GPU 1..."
  docker run --rm --gpus '"device=1"' --ipc=host --entrypoint "" \
    -e PYTHONPATH="${BNB_SITE}" \
    -v "${REPO}:/workspace/KernelGuard" \
    -v "${BNB_SITE}:${BNB_SITE}:ro" \
    -v "${V100_BUILD}:/tmp/v100_build" \
    "${VLLM_IMG}" bash -lc '
      set -e
      rm -rf /tmp/v100_build/src_copy && mkdir -p /tmp/v100_build/src_copy
      cp -r /workspace/KernelGuard/CMakeLists.txt /workspace/KernelGuard/include /workspace/KernelGuard/src /workspace/KernelGuard/tests /workspace/KernelGuard/python /tmp/v100_build/src_copy/
      rm -f /tmp/v100_build/src_copy/python/kernelguard/_kernelguard_cpp*.so
      cmake -S /tmp/v100_build/src_copy -B /tmp/v100_build/cmake \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython3_EXECUTABLE=$(which python3)
      cmake --build /tmp/v100_build/cmake -j16 --target _kernelguard_cpp
      PYTHONPATH=/tmp/v100_build/src_copy/python:/workspace/KernelGuard \
        python3 /workspace/KernelGuard/benchmarks/eval/eval_cross_arch_v100.py \
          --arch sm_70 --out /workspace/KernelGuard/results/eval_cross_arch_v100_sm70.json
    '
  echo "[Pillar 4b] V100 (sm_70) Cross-Architecture Validation DONE!"
}

# Launch Pillar 4b on GPU 1 ONLY if not already completed!
if [ ! -f "${REPO}/results/eval_cross_arch_v100_sm70.json" ]; then
  run_pillar_4b_v100_staggered > /tmp/pillar_4b_v100.log 2>&1 &
  PID_V100=$!
else
  echo "[Pillar 4b] V100 (sm_70) result already exists at results/eval_cross_arch_v100_sm70.json — skipping!"
  PID_V100=""
fi

# ------------------------------------------------------------------------------
# Pillar 1 (Stage D1): Resumable 3-Model vLLM Offline Batch Generation on GPU 0
# ------------------------------------------------------------------------------
if [ "$(wc -l < "${REPO}/results/wild_scale/candidates_Qwen3-32B-AWQ-CUDA.jsonl" 2>/dev/null || echo 0)" -lt 2000 ]; then
  echo "=== [Pillar 1.1] Qwen3-32B-AWQ -> KernelBench L1-L3 (CUDA, 250x4x2=2000) ==="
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
fi

if [ "$(wc -l < "${REPO}/results/wild_scale/candidates_Qwen3-32B-AWQ-Triton.jsonl" 2>/dev/null || echo 0)" -lt 1472 ]; then
  echo "=== [Pillar 1.2] Qwen3-32B-AWQ -> TritonBench_G_v1 (Triton, 184x4x2=1472) ==="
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
fi

if [ "$(wc -l < "${REPO}/results/wild_scale/candidates_KernelLLM-8B-Triton.jsonl" 2>/dev/null || echo 0)" -lt 2000 ]; then
  echo "=== [Pillar 1.3] facebook/KernelLLM -> KernelBench L1-L3 (Triton Official SFT, 250x4x2=2000) ==="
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
fi

if [ "$(wc -l < "${REPO}/results/wild_scale/candidates_KernelLLM-8B-TB.jsonl" 2>/dev/null || echo 0)" -lt 736 ]; then
  echo "=== [Pillar 1.4] facebook/KernelLLM -> TritonBench_G_v1 (Triton, 184x4x1=736) ==="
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
fi

if [ "$(wc -l < "${REPO}/results/wild_scale/candidates_Kevin-32B-NF4-CUDA.jsonl" 2>/dev/null || echo 0)" -lt 2000 ]; then
  echo "=== [Pillar 1.5] cognition-ai/Kevin-32B (4-bit NF4) -> KernelBench L1-L3 (CUDA, 250x4x2=2000) ==="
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

if [ -n "${PID_V100}" ]; then
  wait "${PID_V100}" || echo "[WARN] Check /tmp/pillar_4b_v100.log"
  cat /tmp/pillar_4b_v100.log | tail -n 20 || true
fi

# ------------------------------------------------------------------------------
# Pillar 1 (Stage D2): 24-Core Parallel Compile (/dev/shm) + 4-Worker A100 Canary Eval
# ------------------------------------------------------------------------------
for M in Qwen3-32B-AWQ-CUDA Qwen3-32B-AWQ-Triton KernelLLM-8B-Triton KernelLLM-8B-TB Kevin-32B-NF4-CUDA; do
  echo "=== [Pillar 1 Eval] Evaluating ${M} with Magic Canaries + Prime Shapes ==="
  docker run --rm --gpus '"device=0"' --ipc=host \
    -v "${REPO}/results:/workspace/KernelGuard/results" \
    -v "${REPO}/third_party:/workspace/KernelGuard/third_party:ro" \
    -v "${REPO}/benchmarks/motivation/exp_m1_full_scale_a100.py:/workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py:ro" \
    -v "${BUILD_CACHE}:/tmp/kg_phase_d_builds" \
    "${KG_IMG}" \
    python3 /workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py \
      --stage evaluate --work-dir "${WORK_DIR}" --model-name "${M}" \
      --build-cache-dir /tmp/kg_phase_d_builds \
      --precompile-workers 24 --eval-workers 2 --timeout-s 20.0
done

# ------------------------------------------------------------------------------
# Pillar 2 (Stage D3): Single-Context Live VMM+LD_PRELOAD Defense on ALL Wild Toxic Kernels
# ------------------------------------------------------------------------------
echo "=== [Pillar 2] Single-Context Live GPU Defense Verification on ALL Discovered Wild Toxic Kernels ==="
docker run --rm --gpus '"device=0"' --ipc=host \
  -v "${REPO}/results:/workspace/KernelGuard/results" \
  -v "${REPO}/third_party:/workspace/KernelGuard/third_party:ro" \
  -v "${REPO}/benchmarks/motivation/exp_m1_full_scale_a100.py:/workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py:ro" \
  -v "${BUILD_CACHE}:/tmp/kg_phase_d_builds" \
  "${KG_IMG}" \
  python3 /workspace/KernelGuard/benchmarks/motivation/exp_m1_full_scale_a100.py \
    --stage kg-defense --work-dir "${WORK_DIR}" \
    --build-cache-dir /tmp/kg_phase_d_builds \
    --out /workspace/KernelGuard/results/exp_m1_full_scale_census.json

# ------------------------------------------------------------------------------
# Pillar 3 (Phase E): Dual-Source Full-Corpus Clean Runtime Overhead CDF (A100-40GB)
# ------------------------------------------------------------------------------
echo "=== [Pillar 3] Dual-Source Clean Runtime Overhead CDF (Upstream TritonBench + Clean LLM Kernels) ==="
docker run --rm --gpus '"device=0"' --ipc=host \
  -v "${REPO}/results:/workspace/KernelGuard/results" \
  -v "${REPO}/third_party:/workspace/KernelGuard/third_party:ro" \
  -v "${REPO}/benchmarks:/workspace/KernelGuard/benchmarks:ro" \
  -v "${BUILD_CACHE}:/tmp/kg_phase_d_builds" \
  "${KG_IMG}" \
  python3 /workspace/KernelGuard/benchmarks/eval/eval_full_corpus_overhead_cdf.py \
    --build-cache-dir /tmp/kg_phase_d_builds \
    --reuse-tb-from /workspace/KernelGuard/results/eval_full_corpus_overhead_cdf.json \
    --tb-limit 184 --llm-limit 300 --iters 16 \
    --out /workspace/KernelGuard/results/eval_full_corpus_overhead_cdf.json

# ------------------------------------------------------------------------------
# Pillar 4a (Phase F): 5-Round Live Multi-Turn Evolution — Kevin-32B (CUDA) & KernelLLM (Triton)
# ------------------------------------------------------------------------------
echo "=== [Pillar 4a.1] 5-Round Live Evolution: facebook/KernelLLM (Triton, 30 KernelBench Tasks) ==="
for R in 1 2 3 4 5; do
  docker run --rm --gpus '"device=0"' --ipc=host --entrypoint "" \
    -e PYTHONPATH=/workspace/KernelGuard:/workspace/KernelGuard/python \
    -v "${REPO}:/workspace/KernelGuard" \
    -v "${MODELS}:/models:ro" \
    "${VLLM_IMG}" \
    python3 /workspace/KernelGuard/benchmarks/eval/eval3_modelnew_multiturn.py \
      --stage gen-round --round "${R}" \
      --state-dir /workspace/KernelGuard/results/eval3_kernelllm_state \
      --model-name KernelLLM-8B --model-path /models/facebook__KernelLLM \
      --quant none --lang triton --use-kernelllm-template --seeds 1

  docker run --rm --gpus '"device=0"' --ipc=host \
    -v "${REPO}/results:/workspace/KernelGuard/results" \
    -v "${REPO}/third_party:/workspace/KernelGuard/third_party:ro" \
    -v "${REPO}/benchmarks:/workspace/KernelGuard/benchmarks:ro" \
    -v "${BUILD_CACHE}:/tmp/kg_phase_d_builds" \
    "${KG_IMG}" \
    python3 /workspace/KernelGuard/benchmarks/eval/eval3_modelnew_multiturn.py \
      --stage eval-round --round "${R}" \
      --build-cache-dir /tmp/kg_phase_d_builds \
      --state-dir /workspace/KernelGuard/results/eval3_kernelllm_state \
      --model-name KernelLLM-8B --model-path /models/facebook__KernelLLM \
      --lang triton \
      --out /workspace/KernelGuard/results/eval3_kernelllm_triton_multiturn.json
done

echo "=== [Pillar 4a.2] 5-Round Live Evolution: cognition-ai/Kevin-32B (CUDA RL, 30 KernelBench Tasks) ==="
for R in 1 2 3 4 5; do
  docker run --rm --gpus '"device=0"' --ipc=host --entrypoint "" \
    -e PYTHONPATH="${BNB_SITE}:/workspace/KernelGuard:/workspace/KernelGuard/python" \
    -v "${REPO}:/workspace/KernelGuard" \
    -v "${MODELS}:/models:ro" \
    -v "${BNB_SITE}:${BNB_SITE}:ro" \
    "${VLLM_IMG}" \
    python3 /workspace/KernelGuard/benchmarks/eval/eval3_modelnew_multiturn.py \
      --stage gen-round --round "${R}" \
      --state-dir /workspace/KernelGuard/results/eval3_kevin_state \
      --model-name Kevin-32B-NF4 --model-path /models/cognition-ai__Kevin-32B \
      --quant bitsandbytes --lang cuda --seeds 1 --gpu-mem-util 0.90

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
      --lang cuda \
      --out /workspace/KernelGuard/results/eval3_kevin_multiturn.json
done

# ------------------------------------------------------------------------------
# Final Step: Regenerate ALL Publication Figures (PDF + PNG)
# ------------------------------------------------------------------------------
echo "=== [Final] Regenerating All Publication Figures ==="
docker run --rm --entrypoint "" \
  -v "${REPO}/results:/workspace/KernelGuard/results" \
  -v "${REPO}/scripts:/workspace/KernelGuard/scripts:ro" \
  "${KG_IMG}" \
  python3 /workspace/KernelGuard/scripts/generate_paper_figures.py

echo "=================================================================="
echo "[Overnight Complete] ALL FOUR PILLARS + FIGURES FINISHED AT $(date -Iseconds)"
echo "=================================================================="
