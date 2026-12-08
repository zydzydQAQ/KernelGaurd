"""Benchmark-side subprocess wrapper for `kernelguard.worker overhead-cdf`.

Captures per-session dynamic dispatch counters (`ModelNewSandboxSession.dispatch_stats`) for both
KG-Full (`write_only=False`) and KG-WriteOnly (`write_only=True`) executions and merges them into
the worker's output JSON without modifying `python/kernelguard/worker.py`.
"""

import json
from pathlib import Path
import sys
from typing import Dict

import kernelguard.modelnew_sandbox as _mns
import kernelguard.worker as _worker


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) < 2:
        sys.stderr.write("Usage: python -m benchmarks.eval._cdf_worker_wrapper <job.json> <out.json>\n")
        return 2
    out_j = Path(args[1])

    full_total: Dict[str, int] = {}
    full_last: Dict[str, int] = {}
    wo_total: Dict[str, int] = {}
    wo_last: Dict[str, int] = {}
    counts = {"full_sessions": 0, "wo_sessions": 0}

    orig_exit = _mns.ModelNewSandboxSession.__exit__

    def _wrapped_exit(self, exc_type, exc_val, exc_tb):
        res = orig_exit(self, exc_type, exc_val, exc_tb)
        ds = getattr(self, "dispatch_stats", None)
        if isinstance(ds, dict) and ds:
            if getattr(self, "write_only", False):
                counts["wo_sessions"] += 1
                for k, v in ds.items():
                    wo_total[k] = wo_total.get(k, 0) + int(v or 0)
                wo_last.clear()
                wo_last.update({k: int(v or 0) for k, v in ds.items()})
            else:
                counts["full_sessions"] += 1
                for k, v in ds.items():
                    full_total[k] = full_total.get(k, 0) + int(v or 0)
                full_last.clear()
                full_last.update({k: int(v or 0) for k, v in ds.items()})
        return res

    _mns.ModelNewSandboxSession.__exit__ = _wrapped_exit
    try:
        rc = _worker._cmd_overhead_cdf(args)
    finally:
        _mns.ModelNewSandboxSession.__exit__ = orig_exit

    if out_j.exists():
        try:
            d = json.loads(out_j.read_text())
            if isinstance(d, dict) and d.get("ok"):
                d["full_dispatch_stats"] = full_total
                d["full_per_call_dispatch_stats"] = full_last
                d["full_sessions_counted"] = counts["full_sessions"]
                d["wo_dispatch_stats"] = wo_total
                d["wo_per_call_dispatch_stats"] = wo_last
                d["wo_sessions_counted"] = counts["wo_sessions"]
                out_j.write_text(json.dumps(d))
        except Exception:
            pass
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
