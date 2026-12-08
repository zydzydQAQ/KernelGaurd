#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Real A100 Hardware MIG Baseline Helper (Requires Interactive Root/Sudo)
# Benchmarks BOTH 1g.5gb (profile 19: 14 SMs, 5 GB) and 3g.20gb (profile 9:
# 42 SMs, 20 GB) hardware MIG instances on GPU 0 (A100-PCIE-40GB), measures
# MIG create/destroy reconfiguration latency, matched Tier-4 custom kernels,
# intra-slice F1/F6/F2 blindspots, and tears down MIG cleanly on exit.
# ==============================================================================

REPO="${KERNELGUARD_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
GPU_ID="${GPU_ID:-0}"
STOP_DISPLAY="${STOP_DISPLAY:-0}"
STOP_PERSISTENCED="${STOP_PERSISTENCED:-0}"
UNLOAD_DRM="${UNLOAD_DRM:-0}"
RESTART_GDM=0
RESTART_PERSISTENCED=0
RELOAD_MODS=()

if [[ "${EUID}" -ne 0 ]]; then
  echo "[MIG Helper] Re-invoking under sudo (interactive password may be required)..."
  exec sudo GPU_ID="${GPU_ID}" STOP_DISPLAY="${STOP_DISPLAY}" STOP_PERSISTENCED="${STOP_PERSISTENCED}" UNLOAD_DRM="${UNLOAD_DRM}" bash "$0" "$@"
fi

cleanup_mig() {
  echo "[MIG Helper] Tearing down MIG instances and restoring standard GPU ${GPU_ID} mode..."
  nvidia-smi mig -i "${GPU_ID}" -dci >/dev/null 2>&1 || true
  nvidia-smi mig -i "${GPU_ID}" -dgi >/dev/null 2>&1 || true
  nvidia-smi -i "${GPU_ID}" -mig 0 >/dev/null 2>&1 || true
  local post_mig
  post_mig="$(nvidia-smi -i "${GPU_ID}" --query-gpu=mig.mode.current --format=csv,noheader 2>/dev/null | tr -d '[:space:]' || true)"
  if [[ "${post_mig}" == "Enabled" ]]; then
    nvidia-smi -i "${GPU_ID}" --gpu-reset >/dev/null 2>&1 || true
  fi
  for (( idx=${#RELOAD_MODS[@]}-1; idx>=0; idx-- )); do
    modprobe "${RELOAD_MODS[$idx]}" >/dev/null 2>&1 || true
  done
  if [[ "${RESTART_PERSISTENCED}" == "1" ]]; then
    systemctl start nvidia-persistenced >/dev/null 2>&1 || true
  fi
  nvidia-smi -pm 1 >/dev/null 2>&1 || true
  if [[ "${RESTART_GDM}" == "1" ]]; then
    systemctl start gdm3 >/dev/null 2>&1 || systemctl start gdm >/dev/null 2>&1 || true
  fi
}
trap cleanup_mig EXIT

if [[ "${STOP_DISPLAY}" == "1" ]]; then
  if systemctl is-active --quiet gdm3 2>/dev/null || systemctl is-active --quiet gdm 2>/dev/null; then
    RESTART_GDM=1
    systemctl stop gdm3 gdm lightdm 2>/dev/null || true
    sleep 2
  fi
fi
if [[ "${STOP_PERSISTENCED}" == "1" ]]; then
  if systemctl is-active --quiet nvidia-persistenced 2>/dev/null; then
    RESTART_PERSISTENCED=1
    systemctl stop nvidia-persistenced 2>/dev/null || true
    sleep 1
  fi
fi
if [[ "${UNLOAD_DRM}" == "1" ]]; then
  for mod in nvidia_drm nvidia_modeset nvidia_fs nvidia_peermem; do
    if lsmod | awk '{print $1}' | grep -qx "${mod}"; then
      if modprobe -r "${mod}" 2>/dev/null; then
        RELOAD_MODS+=("${mod}")
        echo "[MIG Helper] Temporarily unloaded idle kernel module: ${mod}"
      fi
    fi
  done
fi

echo "[MIG Helper] Checking active clients on /dev/nvidia* and /dev/dri/*..."
fuser -v "/dev/nvidia${GPU_ID}" /dev/nvidiactl /dev/nvidia-uvm /dev/dri/card* /dev/dri/renderD* 2>&1 || true
lsmod | grep -E '^nvidia' || true

echo "[MIG Helper] Enabling Hardware MIG mode on GPU ${GPU_ID}..."
T_EN0=$(date +%s%3N)
nvidia-smi -i "${GPU_ID}" -mig 1
CUR_MIG="$(nvidia-smi -i "${GPU_ID}" --query-gpu=mig.mode.current --format=csv,noheader | tr -d '[:space:]')"
if [[ "${CUR_MIG}" != "Enabled" ]]; then
  nvidia-smi -i "${GPU_ID}" --gpu-reset || true
fi
T_EN1=$(date +%s%3N)
MIG_ENABLE_MS=$((T_EN1 - T_EN0))
echo "[MIG Helper] MIG mode enable latency: ${MIG_ENABLE_MS} ms"

CUR_MIG="$(nvidia-smi -i "${GPU_ID}" --query-gpu=mig.mode.current --format=csv,noheader | tr -d '[:space:]')"
if [[ "${CUR_MIG}" != "Enabled" ]]; then
  echo "[MIG Helper] ERROR: MIG mode is still '${CUR_MIG}' (device held by another client above)."
  echo "[MIG Helper] Tip: re-run with STOP_DISPLAY=1 STOP_PERSISTENCED=1 UNLOAD_DRM=1."
  exit 1
fi

run_profile() {
  local LABEL="$1"
  local PROFILE_ID="$2"
  local OUT_NAME="$3"
  nvidia-smi mig -i "${GPU_ID}" -dci >/dev/null 2>&1 || true
  nvidia-smi mig -i "${GPU_ID}" -dgi >/dev/null 2>&1 || true
  local T0=$(date +%s%3N)
  nvidia-smi mig -i "${GPU_ID}" -cgi "${PROFILE_ID}" -C
  local T1=$(date +%s%3N)
  local CREATE_MS=$((T1 - T0))
  local MIG_UUID
  MIG_UUID="$(nvidia-smi -L | grep -o 'MIG-[A-Za-z0-9-]*' | head -n 1)"
  echo "[MIG Helper] Active ${LABEL} (${MIG_UUID}), create=${CREATE_MS} ms"
  docker run --rm --gpus "\"device=${MIG_UUID}\"" --ipc=host \
    -v "${REPO}:/workspace/KernelGuard" -w /workspace/KernelGuard \
    -e PYTHONPATH=/workspace/KernelGuard:/workspace/KernelGuard/python:/workspace/KernelGuard/build \
    kernelguard:ae-v1 \
    python3 /workspace/KernelGuard/benchmarks/eval/eval_mig_hw_real.py \
      --profile-label "${LABEL}" \
      --out "/workspace/KernelGuard/results/${OUT_NAME}"
  local T2=$(date +%s%3N)
  nvidia-smi mig -i "${GPU_ID}" -dci
  nvidia-smi mig -i "${GPU_ID}" -dgi
  local T3=$(date +%s%3N)
  local DESTROY_MS=$((T3 - T2))
  python3 -c "
import json
p = '${REPO}/results/${OUT_NAME}'
d = json.load(open(p))
d['mig_enable_ms'] = ${MIG_ENABLE_MS}
d['mig_create_ms'] = ${CREATE_MS}
d['mig_destroy_ms'] = ${DESTROY_MS}
open(p, 'w').write(json.dumps(d, indent=2))
"
}

run_profile "1g.5gb" 19 "eval_mig_1g5gb_hw.json"
run_profile "3g.20gb" 9 "eval_mig_3g20gb_hw.json"

echo "[MIG Helper] Done! Saved eval_mig_1g5gb_hw.json and eval_mig_3g20gb_hw.json."
