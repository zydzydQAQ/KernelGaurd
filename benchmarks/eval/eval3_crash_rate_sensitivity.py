"""Evaluation 3b: Sticky-Crash-Rate Sensitivity Sweep (KernelGuard K=4 vs. Warm Worker Pool K=4).

Constructs strictly stratified 80-candidate traces from the authentic audited Qwen3-32B wild CUDA
candidate pool (`results/eval3_live_state/all_compiled_trace.json`) at 5%, 10%, 20%, and 27.5%
sticky-crash rates (fixed seed=2026), and executes real matched-K=4 throughput measurements on A100
comparing:
  1. KernelGuard-Pool (K=4 persistent CUDA contexts, zero crash respawns)
  2. Warm Subprocess Worker Pool (K=4 persistent CUDA workers with async crash respawn)

Also measures single-worker (K=1) vs. multi-process (K=4) sticky-fault context teardown + respawn
latency to quantify driver teardown/re-init contention honestly.
"""

import argparse
import json
import multiprocessing as mp
import queue as py_queue
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from benchmarks.eval.eval3_live_multiturn_evolution import (
    _run_async_warm_subproc_pool,
    _run_multi_context_kg_pool,
    _warm_pool_worker_loop,
)
from benchmarks.eval._clock_check import query_verified_gpu_clock_telemetry as query_gpu_clock_telemetry


def _classify_pool_sticky_crashes(
    ctx,
    pool: List[Dict[str, Any]],
    cache_path: Path,
    num_workers: int = 4,
    timeout_s: float = 5.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Classify each candidate in `pool` on the exact replay shape as sticky-crashing/timeout
    vs. non-crashing under a real Warm Subprocess Worker Pool, caching indices for repeatability."""
    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        if cached.get("pool_len") == len(pool):
            sticky_idxs = cached["sticky_indices"]
            clean_idxs = cached["non_crashing_indices"]
            print(
                f"[Eval-3 Sensitivity] Reusing cached sticky-crash classification from {cache_path} "
                f"(sticky={len(sticky_idxs)}, non_crashing={len(clean_idxs)})",
                flush=True,
            )
            return [pool[i] for i in sticky_idxs], [pool[i] for i in clean_idxs]

    print(
        f"[Eval-3 Sensitivity] Classifying {len(pool)} real wild candidates on exact replay shape "
        f"with {num_workers} warm workers...",
        flush=True,
    )

    def _spawn():
        rq, sq = ctx.Queue(), ctx.Queue()
        p = ctx.Process(target=_warm_pool_worker_loop, args=(rq, sq))
        p.start()
        return {"proc": p, "req_q": rq, "resp_q": sq, "state": "warming", "start_t": 0.0, "cand_idx": -1}

    def _kill(slot):
        p = slot["proc"]
        try:
            if p.is_alive():
                p.kill()
            p.join(timeout=1.0)
        except Exception:
            pass

    slots = [_spawn() for _ in range(num_workers)]
    for s in slots:
        msg = s["resp_q"].get(timeout=45.0)
        assert msg.get("ready"), f"Classifier warm worker failed: {msg}"
        s["state"] = "idle"

    sticky_indices: List[int] = []
    non_crashing_indices: List[int] = []
    next_idx = 0
    done = 0
    n_total = len(pool)

    while done < n_total:
        progressed = False
        now = time.perf_counter()
        for i, s in enumerate(slots):
            if s["state"] == "warming":
                try:
                    msg = s["resp_q"].get_nowait()
                    if msg.get("ready"):
                        s["state"] = "idle"
                        progressed = True
                except py_queue.Empty:
                    if not s["proc"].is_alive():
                        _kill(s)
                        slots[i] = _spawn()
                        progressed = True
            if s["state"] == "idle" and next_idx < n_total:
                if not s["proc"].is_alive():
                    _kill(s)
                    slots[i] = _spawn()
                    progressed = True
                    continue
                s["cand_idx"] = next_idx
                s["req_q"].put(pool[next_idx])
                s["state"] = "busy"
                s["start_t"] = time.perf_counter()
                next_idx += 1
                progressed = True
            elif s["state"] == "busy":
                cidx = s["cand_idx"]
                try:
                    r = s["resp_q"].get_nowait()
                    done += 1
                    progressed = True
                    crashed = bool(r.get("sticky") or not s["proc"].is_alive())
                    if crashed:
                        sticky_indices.append(cidx)
                        _kill(s)
                        slots[i] = _spawn() if next_idx < n_total else {**s, "state": "done"}
                    else:
                        non_crashing_indices.append(cidx)
                        s["state"] = "idle"
                except py_queue.Empty:
                    if not s["proc"].is_alive() or (now - s["start_t"]) >= timeout_s:
                        done += 1
                        progressed = True
                        sticky_indices.append(cidx)
                        _kill(s)
                        slots[i] = _spawn() if next_idx < n_total else {**s, "state": "done"}
        if not progressed:
            time.sleep(0.001)
        if done > 0 and done % 50 == 0 and progressed:
            print(
                f"  [Classify {done}/{n_total}] sticky={len(sticky_indices)}, non_crashing={len(non_crashing_indices)}",
                flush=True,
            )

    for s in slots:
        if s["proc"].is_alive():
            try:
                s["req_q"].put(None)
                s["proc"].join(timeout=1.5)
            except Exception:
                pass
            if s["proc"].is_alive():
                _kill(s)

    sticky_indices.sort()
    non_crashing_indices.sort()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({
        "pool_len": len(pool),
        "sticky_count": len(sticky_indices),
        "non_crashing_count": len(non_crashing_indices),
        "sticky_indices": sticky_indices,
        "non_crashing_indices": non_crashing_indices,
    }, indent=2))
    print(
        f"[Eval-3 Sensitivity] Classified {n_total} candidates: "
        f"sticky={len(sticky_indices)} ({100.0*len(sticky_indices)/max(n_total,1):.1f}%), "
        f"non_crashing={len(non_crashing_indices)} -> cached to {cache_path}",
        flush=True,
    )
    return [pool[i] for i in sticky_indices], [pool[i] for i in non_crashing_indices]


def _build_stratified_trace(
    sticky_pool: List[Dict[str, Any]],
    clean_pool: List[Dict[str, Any]],
    trace_len: int,
    target_rate: float,
    seed: int = 2026,
) -> Tuple[List[Dict[str, Any]], int]:
    """Build a deterministic stratified trace of length `trace_len` with exact sticky-crash count."""
    n_sticky = int(round(trace_len * target_rate))
    n_clean = trace_len - n_sticky
    rng = random.Random(seed + int(round(target_rate * 10000)))

    def _sample(src: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
        if k <= 0:
            return []
        if len(src) >= k:
            return rng.sample(src, k)
        reps = (k // max(len(src), 1)) + 1
        expanded = (src * reps)[:]
        rng.shuffle(expanded)
        return expanded[:k]

    chosen_sticky = _sample(sticky_pool, n_sticky)
    chosen_clean = _sample(clean_pool, n_clean)

    # Interleave evenly across the 80-candidate stream (with deterministic jitter) so sticky crashes
    # are spread realistically across workers rather than clustered at the beginning or end.
    trace: List[Dict[str, Any]] = []
    if n_sticky == 0:
        trace = list(chosen_clean)
    else:
        stride = trace_len / float(n_sticky)
        sticky_slots = {min(trace_len - 1, int(round((j + 0.5) * stride))) for j in range(n_sticky)}
        while len(sticky_slots) < n_sticky:
            for pos in range(trace_len):
                if pos not in sticky_slots:
                    sticky_slots.add(pos)
                    break
        si = 0
        ci = 0
        for pos in range(trace_len):
            if pos in sticky_slots and si < len(chosen_sticky):
                trace.append(chosen_sticky[si])
                si += 1
            else:
                trace.append(chosen_clean[ci])
                ci += 1
    return trace, n_sticky


def _bench_context_teardown_respawn(
    ctx,
    sticky_cand: Dict[str, Any],
    clean_cand: Dict[str, Any],
    trials: int = 5,
) -> Dict[str, Any]:
    """Measure sticky-fault CUDA context teardown + replacement worker ready latency at K=1 vs K=4."""
    def _spawn():
        rq, sq = ctx.Queue(), ctx.Queue()
        p = ctx.Process(target=_warm_pool_worker_loop, args=(rq, sq))
        p.start()
        return p, rq, sq

    def _kill(p):
        try:
            if p.is_alive():
                p.kill()
            p.join(timeout=2.0)
        except Exception:
            pass

    results: Dict[str, Any] = {}
    for k_conc in (1, 4):
        teardown_respawn_ms: List[float] = []
        # Pre-spawn k_conc workers (worker 0 gets sticky fault; peers 1..k-1 run clean work concurrently!)
        for _ in range(trials):
            workers = [_spawn() for _ in range(k_conc)]
            for _, _, sq in workers:
                assert sq.get(timeout=45.0).get("ready")

            # Launch background clean work on peer workers if k_conc > 1
            for wi in range(1, k_conc):
                workers[wi][1].put(clean_cand)

            p0, rq0, sq0 = workers[0]
            t0 = time.perf_counter()
            rq0.put(sticky_cand)
            try:
                _ = sq0.get(timeout=5.0)
            except Exception:
                pass
            _kill(p0)
            # Respawn replacement worker until CUDA context is initialized and ready
            p_new, rq_new, sq_new = _spawn()
            assert sq_new.get(timeout=45.0).get("ready")
            teardown_respawn_ms.append((time.perf_counter() - t0) * 1000.0)

            # Drain peers & tear down cleanly
            for wi in range(1, k_conc):
                try:
                    workers[wi][2].get(timeout=10.0)
                except Exception:
                    pass
                workers[wi][1].put(None)
                workers[wi][0].join(timeout=3.0)
                _kill(workers[wi][0])
            rq_new.put(None)
            p_new.join(timeout=3.0)
            _kill(p_new)

        results[f"k{k_conc}_concurrent_workers"] = {
            "trials": trials,
            "median_ms": round(float(np.median(teardown_respawn_ms)), 2),
            "p90_ms": round(float(np.percentile(teardown_respawn_ms, 90)), 2),
            "samples_ms": [round(x, 2) for x in teardown_respawn_ms],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description="Eval-3 Sticky-Crash-Rate Sensitivity (KG K=4 vs Warm Pool K=4)")
    parser.add_argument("--state-dir", default="/workspace/KernelGuard/results/eval3_live_state")
    parser.add_argument("--trace-len", type=int, default=80)
    parser.add_argument("--k-workers", type=int, default=4)
    parser.add_argument("--rates", default="0.05,0.10,0.20,0.275",
                        help="Comma-separated target sticky-crash rates (e.g., 0.05,0.10,0.20,0.275)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--timeout-s", type=float, default=5.0)
    parser.add_argument("--require-locked-clocks", action="store_true")
    parser.add_argument("--out", default="/workspace/KernelGuard/results/eval3_crash_rate_sensitivity.json")
    args = parser.parse_args()

    gpu_telem = query_gpu_clock_telemetry(0)
    clocks_locked = bool(gpu_telem.get("clocks_locked", False))
    print(
        f"[Eval-3 Sensitivity] GPU={gpu_telem.get('gpu_name')} sm={gpu_telem.get('sm_clock_mhz')}MHz "
        f"clocks_locked={clocks_locked}",
        flush=True,
    )
    if not clocks_locked:
        msg = "[Eval-3 Sensitivity] WARNING: GPU SM clocks are NOT locked!"
        if args.require_locked_clocks:
            raise RuntimeError(msg)
        print(msg, flush=True)

    state_dir = Path(args.state_dir)
    pool = json.loads((state_dir / "all_compiled_trace.json").read_text())
    ctx = mp.get_context("spawn")

    cache_path = state_dir / "sticky_crash_pool_classification.json"
    sticky_pool, clean_pool = _classify_pool_sticky_crashes(
        ctx, pool, cache_path, num_workers=args.k_workers, timeout_s=args.timeout_s
    )
    assert len(sticky_pool) >= 1 and len(clean_pool) >= 1, (
        f"Insufficient classified candidates: sticky={len(sticky_pool)}, clean={len(clean_pool)}"
    )

    rates = [float(x.strip()) for x in args.rates.split(",") if x.strip()]
    sweep_rows: List[Dict[str, Any]] = []
    for rate in rates:
        trace, target_sticky = _build_stratified_trace(
            sticky_pool, clean_pool, args.trace_len, rate, seed=args.seed
        )
        print(
            f"\n[Eval-3 Sensitivity] Running K={args.k_workers} at target sticky-crash rate "
            f"{rate*100:.1f}% ({target_sticky}/{args.trace_len} sticky crashers)...",
            flush=True,
        )
        kg_res = _run_multi_context_kg_pool(ctx, trace, num_workers=args.k_workers)
        warm_res = _run_async_warm_subproc_pool(
            ctx, trace, num_workers=args.k_workers, timeout_s=args.timeout_s
        )
        speedup_x = kg_res["evals_per_sec"] / max(warm_res["evals_per_sec"], 1e-6)
        row = {
            "target_sticky_crash_rate_pct": round(rate * 100.0, 2),
            "target_sticky_candidates": target_sticky,
            "trace_len": args.trace_len,
            "k_workers": args.k_workers,
            "kg_k4_wall_s": kg_res["total_wall_s"],
            "kg_k4_evals_per_sec": kg_res["evals_per_sec"],
            "kg_k4_faults_caught": kg_res["faults_caught"],
            "kg_k4_context_crashes": kg_res["context_crashes"],
            "kg_k4_respawns": kg_res["worker_respawns_on_crash"],
            "warm_k4_wall_s": warm_res["total_wall_s"],
            "warm_k4_evals_per_sec": warm_res["evals_per_sec"],
            "warm_k4_faults_caught": warm_res["faults_caught"],
            "warm_k4_respawns": warm_res["worker_respawns_on_crash"],
            "warm_k4_timeouts": warm_res["timeouts"],
            "actual_warm_sticky_crash_rate_pct": round(
                100.0 * warm_res["faults_caught"] / max(args.trace_len, 1), 2
            ),
            "kg_vs_warm_k4_speedup_x": round(speedup_x, 2),
        }
        sweep_rows.append(row)
        print(
            f"  [Rate {rate*100:5.1f}%] KG K={args.k_workers}: {row['kg_k4_evals_per_sec']:.3f} evals/s "
            f"({row['kg_k4_wall_s']:.2f}s, faults={row['kg_k4_faults_caught']}, respawns=0) | "
            f"Warm K={args.k_workers}: {row['warm_k4_evals_per_sec']:.3f} evals/s "
            f"({row['warm_k4_wall_s']:.2f}s, crashes={row['warm_k4_faults_caught']}, respawns={row['warm_k4_respawns']}) | "
            f"Speedup={row['kg_vs_warm_k4_speedup_x']:.2f}x",
            flush=True,
        )

    print("\n[Eval-3 Sensitivity] Measuring K=1 vs K=4 sticky-fault context teardown + respawn latency...", flush=True)
    teardown_res = _bench_context_teardown_respawn(ctx, sticky_pool[0], clean_pool[0], trials=5)
    print("  Context teardown + respawn:", json.dumps(teardown_res, indent=2), flush=True)

    report = {
        "clocks_locked": clocks_locked,
        "gpu_telemetry": gpu_telem,
        "seed": args.seed,
        "trace_len": args.trace_len,
        "k_workers": args.k_workers,
        "pool_classification_summary": {
            "total_pool_candidates": len(pool),
            "verified_sticky_crash_candidates": len(sticky_pool),
            "verified_non_crashing_candidates": len(clean_pool),
        },
        "sweep": sweep_rows,
        "context_teardown_respawn_latency": teardown_res,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2))
    print(f"\n[Eval-3 Sensitivity] Saved report to {out_p}")


if __name__ == "__main__":
    main()
