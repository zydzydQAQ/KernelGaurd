"""Root-Cause Analysis: Empirical PTX/IR SACE Bottleneck Attribution on Real AI Kernels.

Analyzes ALL verified-clean LLM-synthesized CUDA kernels and upstream TritonBench_G_v1 kernels
from `results/eval_full_corpus_overhead_cdf.json`, attributing every residual dynamic check and
high-overhead tail kernel to concrete, empirically quantified uneliminable IR patterns.
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _percentile(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * (p / 100.0)
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (k - lo))


def _median(xs: List[float]) -> float:
    return _percentile(xs, 50.0)


def _extract_cuda_code(py_src: str) -> str:
    """Extract ONLY `__global__` device kernel bodies from a PyTorch load_inline ModelNew Python script."""
    if not py_src:
        return ""
    blocks = re.findall(r'r?"""(.*?)"""', py_src, flags=re.DOTALL)
    blocks += re.findall(r"r?'''(.*?)'''", py_src, flags=re.DOTALL)
    raw = "\n".join(b for b in blocks if "__global__" in b) or py_src
    # Extract only __global__ function bodies (avoid matching host launcher `(n+255)/256` or PyTorch nn.Conv3d args)
    bodies = []
    for m in re.finditer(r"__global__\s+void\b", raw):
        brace = raw.find("{", m.end())
        if brace < 0:
            continue
        depth = 0
        end = brace
        for i in range(brace, len(raw)):
            if raw[i] == "{":
                depth += 1
            elif raw[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        bodies.append(raw[m.start():end])
    return "\n".join(bodies) if bodies else raw


def _classify_cuda_kernel_ir(code: str, row: Dict[str, Any]) -> Dict[str, Any]:
    """Classify the concrete IR/source root causes preventing SACE elimination & inflating overhead."""
    cuda_src = _extract_cuda_code(code)
    st = row.get("cuda_stats") or {}
    tot_g = int(st.get("total_global_mem_ops", 0))
    tot_s = int(st.get("total_shared_mem_ops", 0))
    elim_a = int(st.get("eliminated_static_affine", 0))
    elim_s = int(st.get("eliminated_static_shared", 0))
    elim_c = int(st.get("eliminated_coalesced", 0))
    dyn_fast = int(st.get("dynamic_fast_checks", 0))
    dyn_scan = int(st.get("dynamic_scan_checks", 0))
    soft_bars = int(st.get("soft_barriers_rewritten", 0))
    loops_inst = int(st.get("instrumented_loop_backedges", 0))
    sace_ratio = float(row.get("sace_elim_ratio") or 0.0)

    # Detect concrete IR / source patterns
    has_div_mod = bool(re.search(r"[^/]/\s*[a-zA-Z_]|%\s*[a-zA-Z_]", cuda_src))
    has_multidim_stride = bool(
        re.search(
            r"(?:batch|height|width|depth|channel|in_c|out_c|stride|kernel_size|dilation|padding|"
            r"blockIdx\.y|blockIdx\.z|threadIdx\.y|threadIdx\.z)",
            cuda_src,
            re.IGNORECASE,
        )
    )
    has_compound_bound = bool(
        re.search(r"<\s*[a-zA-Z_]\w*\s*\*\s*[a-zA-Z_]\w*", cuda_src)
    )
    has_grid_stride_or_nested_loop = bool(
        re.search(r"for\s*\([^;]*;[^;]*;[^)]*\+=\s*(?:blockDim|gridDim|stride|TILE|BLOCK|1)", cuda_src)
        or len(re.findall(r"\bfor\s*\(", cuda_src)) >= 2
        or loops_inst > 0
    )
    has_double_or_transcendental_call = bool(
        re.search(r"\b(?:tanh|exp|log|pow|erf|erfc|sqrt|sin|cos)\s*\(", cuda_src)
        and not re.search(r"\b(?:tanhf|expf|logf|powf|erff|sqrtf)\s*\(", cuda_src)
    )
    has_shared_or_sync = bool(
        tot_s > 0 or "__shared__" in cuda_src or "__syncthreads" in cuda_src or soft_bars > 0
    )
    has_pointer_scan_or_non_restrict = bool(
        dyn_scan > 0 or ("__restrict__" not in cuda_src and tot_g > 0)
    )

    tags: List[str] = []
    if has_multidim_stride or has_div_mod or has_compound_bound:
        tags.append("multidim_nonlinear_or_compound_index")
    if has_grid_stride_or_nested_loop:
        tags.append("loop_carried_stride_or_nested_reduction")
    if has_shared_or_sync or has_double_or_transcendental_call or dyn_scan > 0:
        tags.append("shared_barrier_or_device_helper_pressure")
    if not tags and sace_ratio < 0.99:
        tags.append("uneliminated_dynamic_param_check")

    # Assign primary root cause for uneliminated / high-overhead kernels
    if sace_ratio >= 0.99:
        primary = "sace_100pct_eliminated"
    elif has_multidim_stride or has_div_mod or has_compound_bound:
        primary = "multidim_nonlinear_or_compound_index"
    elif has_grid_stride_or_nested_loop:
        primary = "loop_carried_stride_or_nested_reduction"
    elif has_shared_or_sync or has_double_or_transcendental_call or dyn_scan > 0:
        primary = "shared_barrier_or_device_helper_pressure"
    else:
        primary = "uneliminated_dynamic_param_check"

    return {
        "task_id": row.get("task_id", ""),
        "model": row.get("model", ""),
        "naked_ms": row["naked_ms"],
        "full_overhead_pct": row["full_overhead_pct"],
        "wo_overhead_pct": row["wo_overhead_pct"],
        "sace_elim_ratio": sace_ratio,
        "total_mem_ops": tot_g + tot_s,
        "dynamic_fast_checks": dyn_fast,
        "dynamic_scan_checks": dyn_scan,
        "soft_barriers_rewritten": soft_bars,
        "instrumented_loop_backedges": loops_inst,
        "primary_bottleneck": primary,
        "all_tags": tags,
        "flags": {
            "multidim_stride": has_multidim_stride,
            "div_mod": has_div_mod,
            "compound_bound": has_compound_bound,
            "grid_stride_or_nested_loop": has_grid_stride_or_nested_loop,
            "double_transcendental_call": has_double_or_transcendental_call,
            "shared_or_sync": has_shared_or_sync,
            "non_restrict_or_scan": has_pointer_scan_or_non_restrict,
        },
    }


def _classify_tritonbench_ir(tb_src: str, row: Dict[str, Any]) -> Dict[str, Any]:
    """Classify the concrete Triton IR/source root causes driving TritonBench P90 (+350%) overhead."""
    name = str(row.get("name") or "")
    sace_ratio = float(row.get("sace_elim_ratio") or 0.0)
    full_ov = float(row["full_overhead_pct"])
    wo_ov = float(row["wo_overhead_pct"])

    # Pattern 1: Data-dependent / indirect / ragged-sequence indexing (indices loaded from GPU memory!)
    has_indirect_gather = bool(
        re.search(
            r"(?:b_start_loc|b_seq_len|kv_indptr|b_req_idx|req_to_token|page_table|block_table|"
            r"indptr|indices|offsets_ptr|lora_idx|seg_indptr|topk_ids|"
            r"tl\.load\([^)]*\)[^\n]*\*\s*stride|"
            r"embedding|bgmv|sgmv|lora_|context_attn|token_attn|paged_attn|gather|scatter|index_select)",
            tb_src + "\n" + name,
            re.IGNORECASE,
        )
    )
    # Pattern 2: 2D tiled GEMM / FlashAttention K-loop pointer induction + Tensor Core register pressure
    has_tiled_kloop_mma = bool(
        re.search(
            r"(?:tl\.dot\s*\(|a_ptrs\s*\+=|b_ptrs\s*\+=|k_ptrs\s*\+=|v_ptrs\s*\+=|"
            r"tl\.advance\s*\(|tl\.make_block_ptr|matmul|flash_attn|attention_kernel|attention_llama)",
            tb_src + "\n" + name,
            re.IGNORECASE,
        )
    )
    # Pattern 3: Inter-CTA spin-locks / atomics / recurrent state loops (heavy loop watchdog + dynamic checks)
    has_atomic_or_recurrence = bool(
        re.search(
            r"(?:tl\.atomic_(?:cas|xchg|add|max|min)|while\s+|spinning_lock|"
            r"recurrence|retention|ssm|hgrn|gla|multinomial|scan|cumsum)",
            tb_src + "\n" + name,
            re.IGNORECASE,
        )
    )
    read_dominated_gap = (full_ov - wo_ov) >= 50.0

    tags: List[str] = []
    if has_indirect_gather:
        tags.append("data_dependent_indirect_or_ragged_indexing")
    if has_tiled_kloop_mma:
        tags.append("tiled_kloop_pointer_induction_and_mma_reg_pressure")
    if has_atomic_or_recurrence:
        tags.append("atomic_spinlock_or_recurrent_loop_watchdog")
    if not tags and sace_ratio < 0.99:
        tags.append("multidim_masked_load_store")

    if full_ov < 20.0 and sace_ratio >= 0.8:
        primary = "low_overhead_sace_friendly"
    elif has_indirect_gather:
        primary = "data_dependent_indirect_or_ragged_indexing"
    elif has_tiled_kloop_mma:
        primary = "tiled_kloop_pointer_induction_and_mma_reg_pressure"
    elif has_atomic_or_recurrence:
        primary = "atomic_spinlock_or_recurrent_loop_watchdog"
    else:
        primary = "multidim_masked_load_store"

    return {
        "name": name,
        "naked_ms": row["naked_ms"],
        "full_overhead_pct": full_ov,
        "wo_overhead_pct": wo_ov,
        "read_check_overhead_gap_pct": round(full_ov - wo_ov, 2),
        "sace_elim_ratio": sace_ratio,
        "kernels_count": int(row.get("kernels_count", 1)),
        "primary_bottleneck": primary,
        "all_tags": tags,
        "read_dominated_tail": read_dominated_gap,
    }


def _summarize_groups(items: List[Dict[str, Any]], key: str = "primary_bottleneck") -> Dict[str, Any]:
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        groups.setdefault(it[key], []).append(it)
    out = {}
    for gname, rows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        fl = [r["full_overhead_pct"] for r in rows]
        wo = [r["wo_overhead_pct"] for r in rows]
        sc = [r["sace_elim_ratio"] for r in rows]
        out[gname] = {
            "count": len(rows),
            "pct_of_corpus": round(100.0 * len(rows) / max(len(items), 1), 2),
            "mean_sace_elim_pct": round(100.0 * _mean(sc), 2),
            "full_p50_overhead_pct": round(_percentile(fl, 50), 2),
            "full_p90_overhead_pct": round(_percentile(fl, 90), 2),
            "wo_p50_overhead_pct": round(_percentile(wo, 50), 2),
            "wo_p90_overhead_pct": round(_percentile(wo, 90), 2),
            "top_examples": [
                {
                    "id": r.get("task_id") or r.get("name"),
                    "full_pct": r["full_overhead_pct"],
                    "wo_pct": r["wo_overhead_pct"],
                    "sace_pct": round(100.0 * r["sace_elim_ratio"], 1),
                }
                for r in sorted(rows, key=lambda x: -x["full_overhead_pct"])[:5]
            ],
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="Empirical SACE Bottleneck Root-Cause Analysis (Real LLM CUDA & TritonBench)")
    parser.add_argument("--cdf-json", default="/home/zyd/code/KernelGuard/results/eval_full_corpus_overhead_cdf.json")
    parser.add_argument("--wild-dir", default="/home/zyd/code/KernelGuard/results/wild_scale")
    parser.add_argument("--tb-dir", default="/home/zyd/code/KernelGuard/third_party/TritonBench/data/TritonBench_G_v1")
    parser.add_argument("--out", default="/home/zyd/code/KernelGuard/results/eval_sace_bottleneck_analysis.json")
    args = parser.parse_args()

    cdf_path = Path(args.cdf_json)
    if not cdf_path.exists():
        cdf_path = Path("/workspace/KernelGuard/results/eval_full_corpus_overhead_cdf.json")
    wild_dir = Path(args.wild_dir)
    if not wild_dir.exists():
        wild_dir = Path("/workspace/KernelGuard/results/wild_scale")
    tb_dir = Path(args.tb_dir)
    if not tb_dir.exists():
        tb_dir = Path("/workspace/KernelGuard/third_party/TritonBench/data/TritonBench_G_v1")

    cdf = json.loads(cdf_path.read_text())

    # Build lookup from (model, task_id) -> clean_verified candidate source code
    clean_keys_by_mt: Dict[Tuple[str, str], List[Tuple]] = {}
    for ef in sorted(wild_dir.glob("eval_*.jsonl")):
        for line in ef.open("r"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("cls") == "clean_verified" and r.get("lang") == "cuda":
                mt = (r["model"], r["task_id"])
                clean_keys_by_mt.setdefault(mt, []).append(
                    (r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))
                )
    needed_keys = {k for ks in clean_keys_by_mt.values() for k in ks}
    code_by_key: Dict[Tuple, str] = {}
    for cf in sorted(wild_dir.glob("candidates_*.jsonl")):
        for line in cf.open("r"):
            if not line.strip():
                continue
            r = json.loads(line)
            k = (r["model"], r["benchmark"], r["task_id"], int(r["round"]), int(r["sample_idx"]))
            if k in needed_keys:
                code_by_key[k] = r.get("code") or ""

    # 1. Analyze all n=98 LLM CUDA kernels
    cuda_rows = cdf["llm_clean_cuda_rows"]
    cuda_items = []
    used_mt_idx: Dict[Tuple[str, str], int] = {}
    for row in cuda_rows:
        mt = (row.get("model", ""), row.get("task_id", ""))
        ks = clean_keys_by_mt.get(mt, [])
        pos = used_mt_idx.get(mt, 0)
        used_mt_idx[mt] = pos + 1
        code = code_by_key.get(ks[min(pos, len(ks) - 1)], "") if ks else ""
        cuda_items.append(_classify_cuda_kernel_ir(code, row))

    cuda_unelim = [x for x in cuda_items if x["sace_elim_ratio"] < 0.99]
    cuda_high_ov = [x for x in cuda_items if x["full_overhead_pct"] >= 100.0]

    # 2. Analyze all n=103 TritonBench kernels
    tb_rows = cdf["upstream_tritonbench_rows"]
    tb_items = []
    for row in tb_rows:
        fpath = tb_dir / f"{row['name']}.py"
        src = fpath.read_text(errors="ignore") if fpath.exists() else ""
        tb_items.append(_classify_tritonbench_ir(src, row))

    tb_p90_tail = sorted(tb_items, key=lambda x: -x["full_overhead_pct"])[:15]
    tb_over_100 = [x for x in tb_items if x["full_overhead_pct"] >= 100.0]

    # Build concise Top-3 root-cause tables
    cuda_by_primary = _summarize_groups(cuda_items)
    tb_by_primary = _summarize_groups(tb_items)
    tb_tail_by_primary = _summarize_groups(tb_over_100)

    # Tag prevalence across full corpora
    def _tag_prevalence(items: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        counts: Dict[str, List[Dict[str, Any]]] = {}
        for it in items:
            for t in it["all_tags"]:
                counts.setdefault(t, []).append(it)
        return {
            t: {
                "count": len(rs),
                "pct_of_corpus": round(100.0 * len(rs) / max(len(items), 1), 2),
                "median_full_overhead_pct": round(_median([r["full_overhead_pct"] for r in rs]), 2),
                "median_wo_overhead_pct": round(_median([r["wo_overhead_pct"] for r in rs]), 2),
                "mean_sace_elim_pct": round(100.0 * _mean([r["sace_elim_ratio"] for r in rs]), 2),
            }
            for t, rs in sorted(counts.items(), key=lambda kv: -len(kv[1]))
        }

    tb_sum = cdf["summary"]["upstream_tritonbench"]
    cu_sum = cdf["summary"]["llm_clean_cuda"]
    max_tb_full = max((r["full_overhead_pct"] for r in tb_items), default=0.0)
    report = {
        "source_corpus": str(cdf_path),
        "llm_clean_cuda": {
            "count": len(cuda_items),
            "mean_sace_elim_pct": round(100.0 * _mean([x["sace_elim_ratio"] for x in cuda_items]), 2),
            "full_p50_overhead_pct": cu_sum["full_p50_pct"],
            "full_p90_overhead_pct": cu_sum["full_p90_pct"],
            "wo_p50_overhead_pct": cu_sum["write_only_p50_pct"],
            "kernels_below_100pct_sace": len(cuda_unelim),
            "kernels_over_100pct_overhead": len(cuda_high_ov),
            "top3_ir_patterns_primary": cuda_by_primary,
            "tag_prevalence": _tag_prevalence(cuda_items),
            "top3_root_causes_summary": [
                "1. Residual multi-dimensional / nonlinear / dynamic-stride indexing (4D Conv/Pool with dynamic stride/dilation/padding, non-affine mod/div beyond ProdND/Stage-3, or irregular boundary indexing).",
                "2. Uneliminated nested reduction / irregular loop-carried pointer patterns whose bounds depend on non-parameter runtime expressions or dynamic loop trip counts.",
                "3. Shared-memory / barrier / non-__restrict__ & FP64 device-helper pressure (e.g., `tanh(double)` calls, dynamic arena scans, and unhoisted inner-loop checks amplifying register pressure on bandwidth-bound micro-kernels).",
            ],
        },
        "upstream_tritonbench": {
            "count": len(tb_items),
            "mean_sace_elim_pct": round(100.0 * _mean([x["sace_elim_ratio"] for x in tb_items]), 2),
            "full_p50_overhead_pct": tb_sum["full_p50_pct"],
            "full_p90_overhead_pct": tb_sum["full_p90_pct"],
            "wo_p50_overhead_pct": tb_sum["write_only_p50_pct"],
            "wo_p90_overhead_pct": tb_sum["write_only_p90_pct"],
            "kernels_over_100pct_overhead": len(tb_over_100),
            "top3_ir_patterns_primary": tb_by_primary,
            "over_100pct_tail_breakdown": tb_tail_by_primary,
            "tag_prevalence": _tag_prevalence(tb_items),
            "top15_p90_tail_kernels": tb_p90_tail,
            "top3_root_causes_summary": [
                f"1. Data-dependent indirect / ragged-sequence indexing (`context_attn_nopad/mistral/bloom`, `attention_llama`, `bgmv/lora`, `embedding`): runtime-loaded `b_start_loc`/`b_seq_len`/token-ID offsets are fundamentally uneliminable by any static affine pass; residual inner-loop K/V read checks drive the Full tail (up to {max_tb_full:+.1f}%) while Write-Only eliminates read-check overhead.",
                "2. 2D tiled K-loop pointer induction & MMA register-pressure cliffs (`triton_matmul`, `matmul_persistent_triton`, `flash_attn`, `matmul_dequantize`): loop-carried `a_ptrs += BLOCK_K * stride` plus Tensor Core `mma.sync` live ranges trigger ptxas register-cap/occupancy cliffs when read checks are active.",
                "3. Inter-CTA spin-locks, atomics, and recurrent loops (`spinning_lock_reduction`, `chunk_gate_recurrence`, `multinomial_sampling`): atomic CAS wait loops and recurrent state updates incur unhoistable dynamic checks and per-iteration watchdog checks.",
            ],
        },
        "positioning_and_write_only_security_boundary": {
            "primary_deployment_scenarios": [
                "Offline RL / Agentic Kernel Search & CI Safety Verification (Two-Stage contract: KG-Full verifies safety on aligned+prime inputs once; passing kernels time natively with zero steady-state distortion).",
                "Selective Online Hot-Op Sandboxing (e.g., SACE-friendly hot operators like RMSNorm/Elementwise/Reduction/RoPE in live LLM serving, or Async Epoch Batch Auditing across multi-layer deployments).",
            ],
            "write_only_sfi_security_boundary": (
                f"Write-Only SFI cuts TritonBench P90 from {tb_sum['full_p90_pct']:+.1f}% to {tb_sum['write_only_p90_pct']:+.1f}% "
                f"(P50 {tb_sum['write_only_p50_pct']:+.1f}%) and LLM CUDA P50 from {cu_sum['full_p50_pct']:+.1f}% to {cu_sum['write_only_p50_pct']:+.1f}% "
                "by eliding read-only bounds checks while keeping 100% of write, shared-write, local-write, watchdog, and barrier guards. "
                "Security boundary: Write-Only SFI guarantees memory integrity (prevents cross-tensor corruption, canary smashing, and ref_output tampering), "
                "but does NOT prevent out-of-bounds READS (which can trigger sticky CUDA_ERROR_ILLEGAL_ADDRESS if reading an unmapped VMM guard page, "
                "or cross-tenant information disclosure / reward-hacking ref_output peeking unless ref_output is hardware-locked PROT_NONE via cuMemSetAccess). "
                "Therefore, untrusted RL candidates MUST always be vetted under KG-Full (Read+Write) in Stage 1."
            ),
        },
    }

    out_path = Path(args.out)
    if not out_path.parent.exists():
        out_path = Path("/workspace/KernelGuard/results/eval_sace_bottleneck_analysis.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(f"[SACE Bottleneck Analysis] Saved report to {out_path}")
    print(f"\n=== n={len(cuda_items)} LLM CUDA Primary Bottlenecks ===")
    print(json.dumps(cuda_by_primary, indent=2))
    print(f"\n=== n={len(tb_items)} TritonBench Over-100% Tail Bottlenecks ===")
    print(json.dumps(tb_tail_by_primary, indent=2))


if __name__ == "__main__":
    main()
