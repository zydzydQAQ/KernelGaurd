#!/usr/bin/env bash
set -euo pipefail

# Portable one-command Artifact Evaluation entrypoint for a single NVIDIA GPU (A100/H100).
#
# Reproducibility prerequisites:
#   - Locked GPU clocks (recommended for paper performance tables): on the host, run
#       bash tools/setup_a100_sudo.sh lock
#     to pin SM clocks to 1410 MHz (-lgc 1410,1410) before launching the container, and
#     export REQUIRE_LOCKED_CLOCKS=1 to fail fast if clocks are unlocked.
#   - Corpus & trace inputs: because .dockerignore excludes results/, mount the repository
#     (including results/wild_scale/ and results/eval3_live_state/) into the container via
#       bash tools/run_docker.sh
#
# Optional env vars:
#   KERNELGUARD_BUILD     : path to CMake build dir (default: "${REPO_DIR}/build")
#   REQUIRE_LOCKED_CLOCKS : set to 1 to pass --require-locked-clocks to timing benchmarks (default: 0)
#   LLM_MODEL_PATH        : optional local Llama-3.1-8B / KernelLLM weights for Eval-4 live LLM hot-plug
#   RUN_NCU               : set to 1 when container has --cap-add=SYS_ADMIN / RmProfilingAdminOnly=0

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"
KG_BUILD="${KERNELGUARD_BUILD:-${REPO_DIR}/build}"
export PYTHONPATH="${REPO_DIR}:${REPO_DIR}/python:${KG_BUILD}:${PYTHONPATH:-}"

RUN_NCU="${RUN_NCU:-0}"
LLM_MODEL_PATH="${LLM_MODEL_PATH:-}"
REQUIRE_LOCKED_CLOCKS="${REQUIRE_LOCKED_CLOCKS:-0}"
LOCK_FLAG=()
if [[ "${REQUIRE_LOCKED_CLOCKS}" == "1" ]]; then
    LOCK_FLAG=(--require-locked-clocks)
fi

echo "============================================================"
echo "[1/13] Running Pure-CPU Unit Tests & 41,993+ Grammar CFG Fuzzer / Z3 SACE Verifier"
echo "============================================================"
"${KG_BUILD}/kg_cpu_unit_test"
"${KG_BUILD}/kg_ptx_fuzzer"
python3 tools/verify_sace_z3.py --mode auto

echo "============================================================"
echo "[2/13] Running C++ GPU Core & LD_PRELOAD Driver Hook Verification"
echo "============================================================"
"${KG_BUILD}/kg_cpp_test"
LD_PRELOAD="${KG_BUILD}/libkernelguard_hook.so" "${KG_BUILD}/kg_hook_test"

echo "============================================================"
echo "[3/13] Running Pytest E2E & Worker Harness Suites"
echo "============================================================"
LD_PRELOAD="${KG_BUILD}/libkernelguard_hook.so" pytest -v tests/test_python_e2e.py tests/test_worker_harness.py

echo "============================================================"
echo "[4/13] Running Motivation Exp-M2 (Blast Radius) & Exp-M3 (Sanitizer Overhead)"
echo "============================================================"
python3 benchmarks/motivation/exp_m2_blast_radius.py
python3 benchmarks/motivation/exp_m2_mps_contagion.py || true
python3 benchmarks/motivation/exp_m3_impossibility_triangle.py ${LOCK_FLAG[@]+"${LOCK_FLAG[@]}"}

echo "============================================================"
echo "[5/13] Running Eval-1: Tier-3 Safety Matrix (70 Fault + 12 Clean + 10k Stress)"
echo "============================================================"
python3 benchmarks/eval/eval1_safety_matrix.py \
    --stress-iters 10000 \
    --out "${REPO_DIR}/results/eval1_safety_matrix.json"

echo "============================================================"
echo "[6/13] Running Eval-2: Tier-4 Clean Overhead (18 CUDA + 12 Triton, GPU + E2E)"
echo "============================================================"
python3 benchmarks/eval/eval2_perf_overhead.py \
    --out "${REPO_DIR}/results/eval2_perf_overhead.json" \
    ${LOCK_FLAG[@]+"${LOCK_FLAG[@]}"}

echo "============================================================"
echo "[7/13] Running Eval-5 (Ablations + Async VMM), GreenCtx/Warm-IPC & Triton-Frontend Baselines"
echo "============================================================"
python3 benchmarks/eval/eval5_ablations.py \
    --out "${REPO_DIR}/results/eval5_ablations.json" \
    ${LOCK_FLAG[@]+"${LOCK_FLAG[@]}"}
python3 benchmarks/eval/eval_mig_baseline.py \
    --out "${REPO_DIR}/results/eval_mig_full_a100.json"
python3 benchmarks/eval/eval_triton_ir_baseline.py \
    --out "${REPO_DIR}/results/eval_triton_ir_baseline.json" \
    ${LOCK_FLAG[@]+"${LOCK_FLAG[@]}"}

echo "============================================================"
echo "[8/13] Running Tier-2 Real TritonBench_G_v1 PTX + ptxas (Eager vs Stage-1 Lazy, 184 Scripts)"
echo "============================================================"
python3 benchmarks/eval/eval_tritonbench_real.py \
    --tb-dir "${REPO_DIR}/third_party/TritonBench/data/TritonBench_G_v1" \
    --limit 184 \
    --timeout 120 \
    --workers 6 \
    --out "${REPO_DIR}/results/eval_tier2_tritonbench.json"

echo "============================================================"
echo "[9/13] Running Pillar 3: Dual-Source Full-Corpus Clean Overhead CDF (ABBA Interleaved)"
echo "============================================================"
python3 benchmarks/eval/eval_full_corpus_overhead_cdf.py \
    --tb-dir "${REPO_DIR}/third_party/TritonBench/data/TritonBench_G_v1" \
    --wild-dir "${REPO_DIR}/results/wild_scale" \
    --out "${REPO_DIR}/results/eval_full_corpus_overhead_cdf.json" \
    ${LOCK_FLAG[@]+"${LOCK_FLAG[@]}"}

echo "============================================================"
echo "[10/13] Running CDF Outlier Dynamic Dispatch Audit & Stage-1 Lazy Prime-Miss Latency"
echo "============================================================"
python3 benchmarks/eval/eval_cdf_dispatch_audit.py \
    --tb-dir "${REPO_DIR}/third_party/TritonBench/data/TritonBench_G_v1" \
    --out "${REPO_DIR}/results/eval_cdf_dispatch_audit.json" \
    ${LOCK_FLAG[@]+"${LOCK_FLAG[@]}"}
python3 benchmarks/eval/eval_lazy_prime_miss.py \
    --out "${REPO_DIR}/results/eval_lazy_prime_miss.json" \
    ${LOCK_FLAG[@]+"${LOCK_FLAG[@]}"}

echo "============================================================"
echo "[11/13] Running Eval-3 Sticky-Crash-Rate Sensitivity Sweep (5%-27.5%, KG K=4 vs Warm Pool K=4)"
echo "============================================================"
python3 benchmarks/eval/eval3_crash_rate_sensitivity.py \
    --state-dir "${REPO_DIR}/results/eval3_live_state" \
    --out "${REPO_DIR}/results/eval3_crash_rate_sensitivity.json" \
    ${LOCK_FLAG[@]+"${LOCK_FLAG[@]}"}

echo "============================================================"
echo "[12/13] Running Optional Eval-6 (ncu) & Eval-4 (Live 15GB LLM Layer Hot-Plug)"
echo "============================================================"
if [[ "${RUN_NCU}" == "1" ]]; then
    python3 benchmarks/eval/eval6_ncu_microarch.py
else
    echo "  [SKIP] Eval-6 ncu (set RUN_NCU=1 inside a container with --cap-add=SYS_ADMIN to run)"
fi
if [[ -n "${LLM_MODEL_PATH}" && -d "${LLM_MODEL_PATH}" ]]; then
    python3 benchmarks/eval/eval4_live_llm_hotplug.py \
        --model-path "${LLM_MODEL_PATH}" \
        --out "${REPO_DIR}/results/eval4_live_llm_hotplug.json" \
        ${LOCK_FLAG[@]+"${LOCK_FLAG[@]}"}
else
    echo "  [SKIP] Eval-4 live LLM hot-plug (set LLM_MODEL_PATH=/path/to/facebook__KernelLLM to run)"
fi

echo "============================================================"
echo "[13/13] Regenerating All Paper Figures (results/figures/)"
echo "============================================================"
python3 tools/generate_paper_figures.py

echo "============================================================"
echo "[DONE] Single-GPU Artifact Evaluation Complete! Results in ${REPO_DIR}/results/"
echo "============================================================"
ls -lh "${REPO_DIR}/results/"
