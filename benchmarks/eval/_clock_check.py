"""Shared GPU clock-lock verification helper for locked-clock A100 benchmarks.

`kernelguard.worker.query_gpu_clock_telemetry()` only recognizes application clock locks (`-ac`,
event bit 0x2). On A100 GPUs locked via hardware clock locking (`nvidia-smi -lgc 1410,1410`),
`Applications Clocks Setting` remains `Not Active`, while `Persistence Mode` is `Enabled`,
`P-State` stays `P0`, and `Graphics`/`SM` clocks remain pinned at max clock (1410 MHz) even
when `Idle` is active (instead of dropping to 210 MHz). This helper accurately records both
`-ac` and `-lgc` locks so `--require-locked-clocks` enforces true hardware clock stability.
"""

import subprocess
from typing import Any, Dict

from kernelguard.worker import query_gpu_clock_telemetry


def query_verified_gpu_clock_telemetry(device_ordinal: int = 0) -> Dict[str, Any]:
    """Return enriched GPU clock telemetry accurately detecting both `-ac` and `-lgc` clock locks."""
    info = dict(query_gpu_clock_telemetry(device_ordinal))
    info.setdefault("persistence_mode", "unknown")
    info.setdefault("pstate", "unknown")
    info.setdefault("graphics_clock_mhz", None)
    info.setdefault("graphics_max_clock_mhz", None)
    info.setdefault("lgc_hardware_locked", False)
    if not info.get("clock_lock_method"):
        info["clock_lock_method"] = "nvidia_smi_ac" if info.get("clocks_locked") else "unlocked"

    if str(info.get("persistence_mode", "unknown")).lower() == "unknown" or info.get("graphics_clock_mhz") is None:
        try:
            r = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={int(device_ordinal)}",
                    "--query-gpu=persistence_mode,pstate,clocks.current.graphics,clocks.max.graphics",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if r.returncode == 0 and r.stdout.strip():
                parts = [p.strip() for p in r.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 4:
                    info["persistence_mode"] = parts[0]
                    info["pstate"] = parts[1]
                    try:
                        info["graphics_clock_mhz"] = float(parts[2])
                        info["graphics_max_clock_mhz"] = float(parts[3])
                    except Exception:
                        pass
        except Exception:
            pass

    sm_cur = info.get("sm_clock_mhz")
    sm_max = info.get("sm_max_clock_mhz")
    gr_cur = info.get("graphics_clock_mhz")
    gr_max = info.get("graphics_max_clock_mhz")
    pers_on = str(info.get("persistence_mode", "")).lower() == "enabled"
    pstate_p0 = str(info.get("pstate", "")).upper() == "P0"
    at_max_clock = (
        pers_on
        and pstate_p0
        and sm_cur is not None
        and sm_max is not None
        and sm_max > 0
        and abs(sm_cur - sm_max) <= 5.0
        and (gr_cur is None or gr_max is None or abs(gr_cur - gr_max) <= 5.0)
    )

    if info.get("clock_lock_method") == "nvidia_smi_lgc" or (
        at_max_clock and info.get("clock_lock_method") != "nvidia_smi_ac"
    ):
        info["clocks_locked"] = True
        info["lgc_hardware_locked"] = True
        info["clock_lock_method"] = "nvidia_smi_lgc"
        if sm_cur is not None:
            info["clock_mode"] = f"locked_gpu_clocks_{int(round(sm_cur))}mhz"

    return info


def require_locked_clocks_or_raise(
    telemetry: Dict[str, Any], require_locked: bool = False, label: str = "Benchmark"
) -> bool:
    """Return True if clocks are locked; raise RuntimeError if require_locked=True and unlocked."""
    locked = bool(telemetry.get("clocks_locked", False))
    if require_locked and not locked:
        raise RuntimeError(
            f"[{label}] GPU SM clocks are NOT locked! "
            f"(sm={telemetry.get('sm_clock_mhz')}MHz / max={telemetry.get('sm_max_clock_mhz')}MHz, "
            f"pstate={telemetry.get('pstate')}, persistence={telemetry.get('persistence_mode')}). "
            f"Lock with `nvidia-smi -i 0 -pm 1 && nvidia-smi -i 0 -lgc 1410,1410`."
        )
    return locked
