#!/usr/bin/env bash
# ADR-0005 held-out / anti-overfitting experiment protocol (O1-O3, O6, P2).
#
# Run inside kernelguard:ae-v1 on an EXCLUSIVE, clock-locked A100:
#   bash tools/setup_a100_sudo.sh lock
#   docker run --rm --gpus '"device=<A100>"' --ipc=host -e _CUDA_COMPAT_TIMEOUT=180 \
#     -v "$PWD":/workspace/KernelGuard -w /workspace/KernelGuard \
#     -e HO_MODEL_NAME=... -e HO_MODEL_PATH=... [-e HO_API_BASE=... -e OPENAI_API_KEY=...] \
#     kernelguard:ae-v1 bash tools/run_heldout_protocol.sh [step...]
#
# Steps (default: all GPU-ready steps; pass llm-ho / llm-ho-gen explicitly when model is configured):
#   freeze-check   O1: refuse to run unless src/ and include/ are identical to tag sace-freeze-v1
#   tb-t           O2: TritonBench-T held-out (593 scripts from 4 unseen models on 166 unseen tasks)
#   llm-ho-gen     O2: CPU-only candidate generation via OpenAI-compatible API (HO_API_BASE)
#   llm-ho         O2: fresh CUDA kernels from a never-used model on KernelBench L1-L3, then CDF
#   watchdog       O3: seeded 50/50 split over all census hangs/benign-slow (dev fit -> test report)
#   loop-weights   P2: LoopFinite weight sensitivity (x0.5 / x1 / x2 / two_class) on dev corpora
#   cdf-rerun      O6: clean full-corpus re-run on exclusive GPU (target 0 OOM drops, n ~ 282)
#
# Every step writes to results/heldout/. Results are reported as-is; any SACE change made after
# looking at them must be committed separately and labelled post-hoc (ADR-0005 O1).
set -euo pipefail

ROOT="${ROOT:-/workspace/KernelGuard}"
OUT="$ROOT/results/heldout"
FREEZE_TAG="${FREEZE_TAG:-sace-freeze-v1}"
HO_MODEL_NAME="${HO_MODEL_NAME:-}"
HO_MODEL_PATH="${HO_MODEL_PATH:-}"
HO_QUANT="${HO_QUANT:-none}"
HO_API_BASE="${HO_API_BASE:-}"
HO_API_KEY_ENV="${HO_API_KEY_ENV:-OPENAI_API_KEY}"
HO_API_WORKERS="${HO_API_WORKERS:-8}"
HO_SAMPLES="${HO_SAMPLES:-2}"
HO_ROUNDS="${HO_ROUNDS:-1}"
export PYTHONPATH="$ROOT:$ROOT/python:${PYTHONPATH:-}"
mkdir -p "$OUT"
cd "$ROOT"

steps=("$@")
[[ ${#steps[@]} -eq 0 ]] && steps=(freeze-check watchdog tb-t cdf-rerun loop-weights)

require_exclusive_gpu() {
    local step_name="$1"
    local used
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | head -1)
    if [[ "${used:-0}" -gt 1024 ]]; then
        echo "[$step_name] GPU already has ${used} MiB in use; refusing to run on non-exclusive GPU."
        exit 6
    fi
}

freeze_check() {
    local git_cmd=(git -c "safe.directory=$ROOT")
    "${git_cmd[@]}" rev-parse -q --verify "refs/tags/$FREEZE_TAG" >/dev/null || {
        echo "[freeze-check] tag $FREEZE_TAG missing: create it BEFORE touching held-out data:"
        echo "               git tag -a $FREEZE_TAG -m 'ADR-0005 O1 SACE rule freeze'"
        exit 2
    }
    if ! "${git_cmd[@]}" diff --quiet "$FREEZE_TAG" -- src include; then
        echo "[freeze-check] src/ or include/ differ from $FREEZE_TAG; held-out numbers would not be frozen-rule numbers."
        echo "               Label this run post-hoc (FREEZE_TAG=<new tag>) or check out the tag."
        exit 3
    fi
    "${git_cmd[@]}" rev-parse "${FREEZE_TAG}^{commit}" > "$OUT/FREEZE_COMMIT"
    echo "[freeze-check] OK: frozen at $(cat "$OUT/FREEZE_COMMIT")"
}

tb_t() {
    require_exclusive_gpu tb-t
    local mat_dir="$OUT/tritonbench_t_scripts"
    python "$ROOT/tools/materialize_tritonbench_t.py" \
        --tb-root "$ROOT/third_party/TritonBench" \
        --out-dir "$mat_dir"
    python -m benchmarks.eval.eval_full_corpus_overhead_cdf \
        --tb-dir "$mat_dir" --tb-limit 1000 \
        --wild-dir "$OUT/_empty_wild" --llm-limit 0 \
        --require-locked-clocks --out "$OUT/tritonbench_t_cdf.json"
}

check_ho_model() {
    [[ -n "$HO_MODEL_NAME" && -n "$HO_MODEL_PATH" ]] || {
        echo "[llm-ho] set HO_MODEL_NAME / HO_MODEL_PATH to a model NOT among: Qwen3-32B-AWQ, Kevin-32B, KernelLLM-8B"
        exit 4
    }
    case "$HO_MODEL_NAME" in
        *Qwen3-32B*|*Kevin-32B*|*KernelLLM*) echo "[llm-ho] $HO_MODEL_NAME was used during development"; exit 5 ;;
    esac
}

llm_ho_gen() {
    check_ho_model
    local wd="$OUT/llm_gen_ho"
    mkdir -p "$wd"
    local extra_args=(--samples "$HO_SAMPLES" --rounds "$HO_ROUNDS")
    if [[ -n "$HO_API_BASE" ]]; then
        extra_args+=(--api-base "$HO_API_BASE" --api-key-env "$HO_API_KEY_ENV" --api-workers "$HO_API_WORKERS")
    fi
    python -m benchmarks.motivation.exp_m1_full_scale_a100 --stage generate --work-dir "$wd" \
        --model-name "$HO_MODEL_NAME" --model-path "$HO_MODEL_PATH" --quant "$HO_QUANT" \
        --lang cuda --benchmark kernelbench "${extra_args[@]}"
}

llm_ho() {
    require_exclusive_gpu llm-ho
    check_ho_model
    local wd="$OUT/llm_gen_ho"
    mkdir -p "$wd"
    if [[ ! -f "$wd/candidates_${HO_MODEL_NAME}.jsonl" ]]; then
        llm_ho_gen
    fi
    python -m benchmarks.motivation.exp_m1_full_scale_a100 --stage evaluate --work-dir "$wd" \
        --model-name "$HO_MODEL_NAME" --model-path "$HO_MODEL_PATH" \
        --lang cuda --benchmark kernelbench
    python -m benchmarks.eval.eval_full_corpus_overhead_cdf \
        --tb-limit 0 --wild-dir "$wd" --llm-limit 600 \
        --require-locked-clocks --out "$OUT/llm_gen_ho_cdf.json"
}

watchdog() {
    require_exclusive_gpu watchdog
    python -m benchmarks.motivation.exp_m1_full_scale_a100 --stage watchdog-split \
        --work-dir "$ROOT/results/wild_scale" --out "$OUT/watchdog_split.json"
}

loop_weights() {
    require_exclusive_gpu loop-weights
    for mode in x0.5 x1 x2 two_class; do
        KG_ABLATION_LOOP_WEIGHTS="$mode" python -m benchmarks.eval.eval_full_corpus_overhead_cdf \
            --require-locked-clocks --out "$OUT/loop_weights_${mode}.json"
    done
}

cdf_rerun() {
    require_exclusive_gpu cdf-rerun
    python -m benchmarks.eval.eval_full_corpus_overhead_cdf \
        --require-locked-clocks --out "$OUT/full_corpus_cdf_rerun.json"
}

mkdir -p "$OUT/_empty_wild"
for s in "${steps[@]}"; do
    case "$s" in
        freeze-check) freeze_check ;;
        tb-t) freeze_check; tb_t ;;
        llm-ho-gen) llm_ho_gen ;;
        llm-ho) freeze_check; llm_ho ;;
        watchdog) watchdog ;;
        loop-weights) loop_weights ;;
        cdf-rerun) cdf_rerun ;;
        *) echo "unknown step: $s"; exit 1 ;;
    esac
done
