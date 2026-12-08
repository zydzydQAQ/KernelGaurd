#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="${KERNELGUARD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS_DIR="${MODELS_DIR:-${REPO_DIR}/models}"
mkdir -p "${MODELS_DIR}"

# Preserve proxy if configured in environment
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"

MODELS=(
  "facebook/KernelLLM"
  "Qwen/Qwen3-32B-AWQ"
  "cognition-ai/Kevin-32B"
)

echo "[KernelGuard] Starting resumable model downloads into: ${MODELS_DIR}"
echo "[KernelGuard] Timestamp: $(date -Iseconds)"

for repo in "${MODELS[@]}"; do
  local_name="${repo//\//__}"
  target_dir="${MODELS_DIR}/${local_name}"
  echo "============================================================"
  echo "[KernelGuard] Downloading ${repo} -> ${target_dir}"
  echo "============================================================"
  python3 - "${repo}" "${target_dir}" <<'PY'
import sys, time
from huggingface_hub import snapshot_download

repo, target_dir = sys.argv[1], sys.argv[2]
t0 = time.time()
for attempt in range(1, 6):
    try:
        path = snapshot_download(
            repo_id=repo,
            local_dir=target_dir,
            max_workers=8,
            resume_download=True,
        )
        dt = time.time() - t0
        print(f"[OK] {repo} downloaded to {path} in {dt:.1f}s", flush=True)
        break
    except Exception as e:
        print(f"[WARN] attempt {attempt}/5 failed for {repo}: {e}", flush=True)
        if attempt == 5:
            raise
        time.sleep(10 * attempt)
PY
done

echo "[KernelGuard] All models downloaded successfully at $(date -Iseconds)"
ls -lh "${MODELS_DIR}"
