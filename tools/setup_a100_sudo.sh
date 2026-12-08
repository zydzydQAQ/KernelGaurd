#!/usr/bin/env bash
# Run this script in a sudo-enabled terminal on Node B (1xA100 40GB) before locked-clock & ncu/MIG experiments.
set -euo pipefail

MODE="${1:-lock}" # lock | unlock | mig-on | mig-off | status

case "${MODE}" in
  status)
    nvidia-smi -i 0 --query-gpu=name,persistence_mode,clocks.gr,clocks.max.gr,mig.mode.current,mig.mode.pending --format=csv
    cat /proc/driver/nvidia/params | grep -iE "RmProfilingAdminOnly" || true
    ;;
  lock)
    echo "[sudo] Enabling Persistence Mode & locking A100 (GPU 0) graphics clock to 1410 MHz..."
    sudo nvidia-smi -i 0 -pm 1
    sudo nvidia-smi -i 0 -lgc 1410,1410
    nvidia-smi -i 0 --query-gpu=name,persistence_mode,clocks.gr,clocks.max.gr --format=csv
    echo "[Note] To allow non-root ncu inside container without sudo, add 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' in /etc/modprobe.d/nvidia-profiling.conf (takes effect after driver reload), OR run ncu with sudo on host."
    ;;
  unlock)
    echo "[sudo] Resetting A100 (GPU 0) graphics clock..."
    sudo nvidia-smi -i 0 -rgc
    ;;
  mig-on)
    echo "[sudo] Enabling A100 MIG mode (1g.5gb baseline) on GPU 0..."
    echo "[WARN] Requires no active processes (including Xorg) on GPU 0."
    sudo nvidia-smi -i 0 -mig 1
    sudo nvidia-smi -i 0 --gpu-reset || echo "Note: GPU reset needed if MIG pending"
    sudo nvidia-smi mig -i 0 -cgi 19 -C
    nvidia-smi -L
    ;;
  mig-off)
    echo "[sudo] Destroying MIG instances and disabling MIG on GPU 0..."
    sudo nvidia-smi mig -i 0 -dci || true
    sudo nvidia-smi mig -i 0 -dgi || true
    sudo nvidia-smi -i 0 -mig 0
    sudo nvidia-smi -i 0 --gpu-reset || true
    nvidia-smi -L
    ;;
  *)
    echo "Usage: $0 {status|lock|unlock|mig-on|mig-off}"
    exit 1
    ;;
esac
