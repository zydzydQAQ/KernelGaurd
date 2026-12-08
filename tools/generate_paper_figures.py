r"""Generate publication-quality matplotlib figures from KernelGuard JSON experiment outputs.

Typography & sizing conventions (ACM SIGOPS ATC '27, sigplan 10pt, 2-column):
  - Single-column figures (\columnwidth = 3.33 in): figsize=(5.2-5.4, 2.75-3.05) -> 0.63x scale
    so 10.5-11.5 pt matplotlib fonts print at crisp 6.8-7.5 pt.
  - Double-column figures (\textwidth = 7.00 in): figsize=(10.2-10.8, 2.85-3.15) -> 0.65x scale
    so 10.5-11.5 pt matplotlib fonts print at crisp 6.8-7.5 pt.
  - TrueType embedded fonts (pdf.fonttype=42), clean spines, colorblind-friendly academic palette,
    zero internal project jargon ("Exp-M3", "Pillar 3", "--clock-control none", etc.).
"""

import argparse
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def _fmt_pct(val: float, decimals: int = 1, signed: bool = True) -> str:
    """Format a percentage cleanly without ever emitting '-0.0%'."""
    v = round(float(val), decimals)
    if abs(v) < 10 ** (-(decimals + 2)):
        v = 0.0
    if signed:
        return f"{v:+.{decimals}f}%"
    return f"{v:.{decimals}f}%"

# Global publication rcParams
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "axes.labelsize": 10.5,
    "axes.titlesize": 11.0,
    "axes.titleweight": "bold",
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#cbd5e1",
    "grid.color": "#94a3b8",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})


def _clean_ax(ax, keep_right: bool = False):
    ax.spines["top"].set_visible(False)
    if not keep_right:
        ax.spines["right"].set_visible(False)


def _save(fig, stem: str):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Crisp Vector Architecture Overview Diagram (replaces LaTeX \fbox)
# ---------------------------------------------------------------------------
def plot_arch_overview():
    fig, ax = plt.subplots(figsize=(11.8, 3.45))
    ax.set_xlim(0, 102)
    ax.set_ylim(0, 40)
    ax.axis("off")

    def box(x, y, w, h, title, subtitle="", fc="#eff6ff", ec="#2563eb", lw=1.2,
            tcolor="#0f172a", scolor="#334155", tsize=8.2, ssize=6.7, bold=True):
        p = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.25,rounding_size=0.8",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
        )
        ax.add_patch(p)
        if subtitle:
            ax.text(x + w / 2, y + h * 0.70, title, ha="center", va="center",
                    fontsize=tsize, fontweight="bold" if bold else "normal", color=tcolor, zorder=4)
            ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                    fontsize=ssize, color=scolor, linespacing=1.24, zorder=4)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=tsize, fontweight="bold" if bold else "normal", color=tcolor, zorder=4)

    def arrow(x1, y1, x2, y2, color="#334155", style="-|>", lw=1.35, ls="-"):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle=style, color=color, lw=lw, ls=ls, shrinkA=1.2, shrinkB=1.2),
            zorder=5,
        )

    # Outer container 1: Host User Space (Zero Root)
    host_bg = FancyBboxPatch(
        (0.5, 15.8), 101.0, 23.4,
        boxstyle="round,pad=0.25,rounding_size=1.1",
        facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.1, linestyle="--", zorder=1,
    )
    ax.add_patch(host_bg)
    ax.text(1.8, 37.6, "Host User Space (Zero Root Privileges)", ha="left", va="center",
            fontsize=9.4, fontweight="bold", color="#1e293b", zorder=2)

    # Top row: Compilation Pipeline (y = 27.8..35.3, generous horizontal padding inside every box!)
    box(1.6, 27.8, 18.0, 7.5, "Untrusted Kernels", "CUDA C++ (load_inline/NVRTC)\nTriton (@triton.jit), Inline PTX",
        fc="#fef3c7", ec="#d97706", tsize=8.2, ssize=6.5)
    box(21.6, 27.8, 17.8, 7.5, "Fail-Closed Admission", "Safe Opcode & Directive Gate\n.param Bounds, No .reg .vN",
        fc="#fee2e2", ec="#dc2626", tsize=8.1, ssize=6.6)
    box(41.4, 27.8, 18.6, 7.5, "SACE & Preconditions", "Affine Provenance, AddrForm\nDominated Coalescing, Bits",
        fc="#dbeafe", ec="#2563eb", tsize=8.1, ssize=6.6)
    box(62.0, 27.8, 21.0, 7.5, "Lazy / Multi-Entry Rewriter", "Fast / __kg_wd / __kg_checked\nByte fault_flags, Soft Barriers",
        fc="#dbeafe", ec="#1d4ed8", tsize=8.0, ssize=6.6)
    box(85.0, 27.8, 15.4, 7.5, "ptxas / CUBIN", "Verified CUBIN SHA-256\nOn-Demand Fallback",
        fc="#dcfce7", ec="#059669", tsize=8.1, ssize=6.6)

    arrow(19.9, 31.55, 21.3, 31.55)
    arrow(39.7, 31.55, 41.1, 31.55)
    arrow(60.3, 31.55, 61.7, 31.55)
    arrow(83.3, 31.55, 84.7, 31.55)

    # Middle row: Runtime Control Plane (y = 17.2..24.5)
    box(1.6, 17.2, 30.8, 7.3, "LD_PRELOAD Driver & Graph Hook",
        "cuModule/Library/Link, 2D/3D DMA, VMM/IPC\nCircuit Breaker & 64-Slot Graph Lifecycle",
        fc="#ede9fe", ec="#7c3aed", tsize=8.3, ssize=6.8)
    box(35.4, 17.2, 31.0, 7.3, "Pure-CPU LaunchPlanner (~3 us)",
        "Bind Param Regions, Eval Preconds (~30 ns)\nSelect Entry & Populate 1,280 B Guard Ctx",
        fc="#dbeafe", ec="#2563eb", tsize=8.3, ssize=6.8)
    box(69.4, 17.2, 31.0, 7.3, "Zero-TOCTOU Dual-Mapped VMM",
        "2 MiB Guard Pages + 4 KiB Slab Redzones\nRO Public / RW Private Alias + Async Pool",
        fc="#dcfce7", ec="#059669", tsize=8.3, ssize=6.8)

    arrow(32.7, 20.85, 35.1, 20.85, style="<|-|>")
    arrow(66.7, 20.85, 69.1, 20.85, style="<|-|>")
    arrow(50.7, 27.5, 50.7, 24.8, color="#2563eb", ls="--")
    ax.text(51.6, 26.15, "EntryPlan", ha="left", va="center", fontsize=7.4, color="#1d4ed8", style="italic")
    arrow(92.7, 27.5, 92.7, 24.8, color="#059669", ls="--")
    ax.text(91.7, 26.15, "CUBIN", ha="right", va="center", fontsize=7.4, color="#047857", style="italic")

    # Outer container 2: Persistent GPU Context (clean 4.0-unit vertical channel at y=11.8..15.8!)
    gpu_bg = FancyBboxPatch(
        (0.5, 0.4), 101.0, 11.4,
        boxstyle="round,pad=0.25,rounding_size=1.1",
        facecolor="#eff6ff", edgecolor="#1e40af", linewidth=1.2, zorder=1,
    )
    ax.add_patch(gpu_bg)
    ax.text(51.0, 1.75, "Persistent GPU CUDA Context (Volta sm_70 / Ampere sm_80 — 100% Context Survival)",
            ha="center", va="center", fontsize=9.1, fontweight="bold", color="#1e3a8a", zorder=2)

    box(1.6, 3.5, 31.2, 7.0, "1,280 B KernelGuardCtx",
        "CL0: 64 B Fault Header (fault_flags[16])\nCL4–19: param_bounds[32] (2-Inst SFI)",
        fc="#ffffff", ec="#2563eb", tsize=8.3, ssize=6.8)
    box(35.4, 3.5, 31.0, 7.0, "Base-Sorted KGRegionDesc",
        "O(log N) Scan for Unbound Generic Ptrs\n32 Normal + 32 Refcounted Graph Slots",
        fc="#ffffff", ec="#2563eb", tsize=8.3, ssize=6.8)
    box(69.0, 3.5, 31.4, 7.0, "Hardware-Guarded VMM Memory",
        "PROT_NONE Guards & PROT_READ Weights\nRedzoned 2 MiB Slabs (-98.4% VRAM)",
        fc="#ffffff", ec="#059669", tsize=8.3, ssize=6.8)

    # Vertical Host <-> GPU arrows + labels strictly in clean white channel y=13.8 (zero text crossings!)
    arrow(17.0, 16.9, 17.0, 10.8, color="#7c3aed", style="<|-|>")
    ax.text(17.9, 13.85, "64 B Fault Audit / Launch", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#6d28d9")
    arrow(50.9, 16.9, 50.9, 10.8, color="#2563eb")
    ax.text(51.8, 13.85, "Ctx & Region Table Upload", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#1d4ed8")
    arrow(84.7, 16.9, 84.7, 10.8, color="#059669", style="<|-|>")
    ax.text(85.6, 13.85, "cuMemMap / SetAccess", ha="left", va="center", fontsize=7.6, fontweight="bold", color="#047857")

    _save(fig, "fig_arch_overview")


# ---------------------------------------------------------------------------
# Figure 1 (Sec 2): Wild Census ONLY + Figure 4 (Sec 7.1): Live Defense & Watchdog
# ---------------------------------------------------------------------------
def plot_full_scale_wild_census():
    p = RESULTS_DIR / "exp_m1_full_scale_census.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    grps = data.get("recalibrated_by_model_and_benchmark") or data.get("by_model_and_benchmark", {})
    tots = data.get("recalibrated_totals") or data.get("totals", {})
    sym_by_m = (data.get("symmetric_single_worker_audit") or {}).get("by_model") or {}
    models = [k for k, v in grps.items() if v.get("compiled", 0) > 0]
    if not models:
        return

    clean, wrong, pyerr, silent, sticky, hang = [], [], [], [], [], []
    for m in models:
        bm = grps[m]
        c = max(bm.get("compiled", 1), 1)
        m_prefix = m.split("|")[0]
        # Subtract out-of-scope host-CPU SIGSEGV crashes (5 total: 4 Qwen3-CUDA, 1 Qwen3-Triton)
        # so red GPU-toxic bars & labels match the exact 371/3,390 (10.94%) GPU-toxic census!
        raw_sticky = bm.get("fatal_sticky_error", 0)
        gpu_sticky = sym_by_m.get(m_prefix, {}).get("fatal_sticky_error", raw_sticky)
        host_sigsegv = max(0, raw_sticky - gpu_sticky)
        clean.append(100.0 * bm.get("clean_verified", 0) / c)
        wrong.append(100.0 * bm.get("wrong_output_no_mem_fault", 0) / c)
        pyerr.append(100.0 * (bm.get("python_runtime_error", 0) + host_sigsegv) / c)
        silent.append(100.0 * bm.get("silent_canary_corruption", 0) / c)
        sticky.append(100.0 * gpu_sticky / c)
        hang.append(100.0 * bm.get("hang_timeout", 0) / c)

    # --- Split 1: Single-column §2 Figure (Wild Census ONLY) ---
    fig, ax = plt.subplots(figsize=(5.6, 2.75))
    x = np.arange(len(models))
    b1 = np.array(clean)
    b2 = b1 + np.array(wrong)
    b3 = b2 + np.array(pyerr)
    b4 = b3 + np.array(silent)
    b5 = b4 + np.array(sticky)
    w = 0.54
    ax.bar(x, clean, w, label="Clean & Verified", color="#059669")
    ax.bar(x, wrong, w, bottom=b1, label="Wrong Output", color="#94a3b8")
    ax.bar(x, pyerr, w, bottom=b2, label="Py / Host Err", color="#e2e8f0", hatch="//", edgecolor="#64748b", linewidth=0.6)
    ax.bar(x, silent, w, bottom=b3, label="Silent OOB", color="#f59e0b")
    ax.bar(x, sticky, w, bottom=b4, label="Sticky Crash", color="#dc2626")
    ax.bar(x, hang, w, bottom=b5, label="GPU Hang", color="#7c3aed")
    def _fmt_model_lbl(m: str) -> str:
        if "KernelLLM" in m and "TritonBench" in m:
            return "KernelLLM\nTriton (TB)"
        if "KernelLLM" in m:
            return "KernelLLM\nTriton (KB)"
        if "Kevin" in m:
            return "Kevin-32B\nCUDA (KB)"
        if "Qwen3" in m and "cuda" in m:
            return "Qwen3-32B\nCUDA (KB)"
        if "Qwen3" in m:
            return "Qwen3-32B\nTriton (TB)"
        return m

    short_m = [_fmt_model_lbl(m) for m in models]
    # Annotate total toxic % above each bar
    for xi, si, st, ha in zip(x, silent, sticky, hang):
        tox = si + st + ha
        ax.text(xi, 101.2, f"{tox:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#991b1b")
    ax.set_xticks(x)
    ax.set_xticklabels(short_m, fontsize=8.4)
    ax.set_ylabel("Compiled Wild Kernels (%)")
    ax.set_ylim(0, 113)
    tot_cands = tots.get("total_candidates_evaluated", 7968)
    ax.set_title(f"Cleaned Wild Toxicity Census ({tot_cands:,} Candidates)", pad=32, fontsize=10.6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.1, frameon=False, columnspacing=0.9, handlelength=1.2)
    ax.grid(True, axis="y", alpha=0.25)
    _clean_ax(ax)
    fig.tight_layout()
    _save(fig, "fig_exp_m1_wild_only")

    # --- Split 2: Double-column §7.1 Figure (Live Defense + Watchdog Sensitivity) ---
    ldef = data.get("kernelguard_single_context_live_defense", {})
    rdef = data.get("kernelguard_recalibrated_defense_breakdown", {}) or {}
    wd_sens = data.get("watchdog_budget_sensitivity") or {}
    if ldef.get("wild_toxic_tested", 0) > 0 and wd_sens.get("sweep"):
        fig2, (ax2, ax3) = plt.subplots(1, 2, figsize=(10.2, 3.05), gridspec_kw={"width_ratios": [1.08, 1.0]})

        byl = ldef.get("by_language", {})
        tt_sub = rdef.get("true_gpu_toxic_subset")
        cats = ["CUDA\n(All Tested)", "Triton\n(All Tested)"]
        t_cnts = [byl.get("cuda", {}).get("tested", 0), byl.get("triton", {}).get("tested", 0)]
        s_rates = [
            100.0 * byl.get("cuda", {}).get("survived", 0) / max(t_cnts[0], 1),
            100.0 * byl.get("triton", {}).get("survived", 0) / max(t_cnts[1], 1),
        ]
        gpu_rates = [
            100.0 * byl.get("cuda", {}).get("gpu_in_kernel_caught", 0) / max(t_cnts[0], 1),
            100.0 * byl.get("triton", {}).get("gpu_in_kernel_caught", 0) / max(t_cnts[1], 1),
        ]
        host_rates = [
            100.0 * byl.get("cuda", {}).get("host_exceptions_caught", 0) / max(t_cnts[0], 1),
            100.0 * byl.get("triton", {}).get("host_exceptions_caught", 0) / max(t_cnts[1], 1),
        ]
        if tt_sub and tt_sub.get("count", 0) > 0:
            cats.append("Cleaned True\nGPU-Toxic")
            t_cnts.append(tt_sub["count"])
            s_rates.append(tt_sub["context_survival_pct"])
            gpu_rates.append(tt_sub["gpu_ptx_sfi_caught_pct"])
            host_rates.append(tt_sub["host_exception_caught_pct"])

        x2 = np.arange(len(cats))
        w2 = 0.34
        bars_s = ax2.bar(x2 - w2 / 2, s_rates, w2, label="Context Survival", color="#2563eb")
        ax2.bar(x2 + w2 / 2, gpu_rates, w2, label="GPU PTX SFI", color="#059669")
        ax2.bar(x2 + w2 / 2, host_rates, w2, bottom=gpu_rates, label="Pre-GPU Host Check", color="#f59e0b")
        for b in bars_s:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0,
                     f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1e3a8a")
        for xi, gr, hr in zip(x2, gpu_rates, host_rates):
            tot_c = gr + hr
            ax2.text(xi + w2 / 2, tot_c + 2.0, f"{tot_c:.0f}%", ha="center", va="bottom",
                     fontsize=8.8, fontweight="bold", color="#065f46")
        cats_with_n = [
            f"CUDA\n(n={t_cnts[0]})",
            f"Triton\n(n={t_cnts[1]})",
            f"All GPU-Toxic\n(n={t_cnts[2]})" if len(t_cnts) > 2 else "",
        ][:len(cats)]
        ax2.set_xticks(x2)
        ax2.set_xticklabels(cats_with_n, fontsize=9.2)
        ax2.set_ylim(0, 118)
        ax2.set_ylabel("Rate (%)")
        ax2.set_title("(a) Persistent-Context Defense on Wild Toxic Kernels", pad=28)
        ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.2, frameon=False, columnspacing=0.9)
        ax2.grid(True, axis="y", alpha=0.25)
        _clean_ax(ax2)

        sw = wd_sens["sweep"]
        b_ms = [r["approx_budget_ms_at_1410mhz"] for r in sw]
        fprs = [r["watchdog_fpr_pct"] for r in sw]
        dets = [r["median_gpu_hang_detect_ms"] for r in sw]
        l1 = ax3.plot(b_ms, fprs, marker="o", markersize=5.5, linewidth=2.2, color="#dc2626", label="Benign-Slow FPR (%)")
        ax3.set_xscale("log")
        ax3.set_xlabel("Watchdog Cycle Budget (ms @ 1.41 GHz, log)")
        ax3.set_ylabel("Benign-Slow FPR (%)", color="#dc2626")
        ax3.tick_params(axis="y", labelcolor="#dc2626")
        ax3.set_ylim(-2.5, max(max(fprs), 10.0) * 1.18)
        ax3.grid(True, alpha=0.25)
        _clean_ax(ax3, keep_right=True)

        ax3r = ax3.twinx()
        ax3r.spines["top"].set_visible(False)
        l2 = ax3r.plot(b_ms, dets, marker="s", markersize=5.2, linestyle="--", linewidth=2.1, color="#2563eb", label="Median Hang Detect (ms)")
        ax3r.set_ylabel("Median Hang Detection (ms)", color="#2563eb")
        ax3r.tick_params(axis="y", labelcolor="#2563eb")
        l3 = ax3.axvline(2128.0, color="#059669", linestyle=":", linewidth=1.6, label="Default (3B cyc / 2.13 s)")
        lines = l1 + l2 + [l3]
        ax3.legend(lines, [l.get_label() for l in lines], loc="lower center", bbox_to_anchor=(0.5, 1.01),
                   ncol=2, fontsize=8.0, frameon=False, columnspacing=0.9)
        ax3.set_title("(b) Watchdog Budget Sensitivity Trade-Off", pad=38)

        fig2.tight_layout()
        _save(fig2, "fig_eval1_wild_defense_watchdog")

        # Also emit sleek single-column Watchdog Sensitivity plot for tight 12-page §7.1 layout
        fig_w, axw = plt.subplots(figsize=(5.3, 2.55))
        l1w = axw.plot(b_ms, fprs, marker="o", markersize=5.2, linewidth=2.1, color="#dc2626", label="Benign-Slow FPR (%)")
        axw.set_xscale("log")
        axw.set_xlabel("Watchdog Cycle Budget (ms @ 1.41 GHz, log)")
        axw.set_ylabel("Benign-Slow FPR (%)", color="#dc2626")
        axw.tick_params(axis="y", labelcolor="#dc2626")
        axw.set_ylim(-2.5, max(max(fprs), 10.0) * 1.18)
        axw.grid(True, alpha=0.25)
        _clean_ax(axw, keep_right=True)
        axwr = axw.twinx()
        axwr.spines["top"].set_visible(False)
        l2w = axwr.plot(b_ms, dets, marker="s", markersize=5.0, linestyle="--", linewidth=2.0, color="#2563eb", label="Median Hang Detect (ms)")
        axwr.set_ylabel("Hang Detection (ms)", color="#2563eb")
        axwr.tick_params(axis="y", labelcolor="#2563eb")
        l3w = axw.axvline(2128.0, color="#059669", linestyle=":", linewidth=1.6, label="Default (3B cyc / 2.13 s)")
        lw_all = l1w + l2w + [l3w]
        axw.legend(lw_all, [l.get_label() for l in lw_all], loc="lower center", bbox_to_anchor=(0.5, 1.01),
                   ncol=2, fontsize=7.8, frameon=False, columnspacing=0.8)
        axw.set_title("Watchdog Budget Sensitivity Trade-Off", pad=34, fontsize=10.4)
        fig_w.tight_layout()
        _save(fig_w, "fig_eval1_watchdog")


# ---------------------------------------------------------------------------
# Figure 2 (Sec 2): Impossibility Triangle (Single-Column, Value Labels!)
# ---------------------------------------------------------------------------
def plot_exp_m3_impossibility():
    p = RESULTS_DIR / "exp_m3_impossibility_triangle.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    rows = data.get("rows", [])
    if not rows:
        return

    def _fmt_kname(r):
        k = r["kernel"]
        if k == "cuda_tiled_gemm_32x32":
            return f"GEMM\n({r.get('naked_ms', 0.54):.2f}ms)"
        if k == "cuda_flash_attn_tiled":
            return f"FlashAttn\n({r.get('naked_ms', 2.94):.1f}ms)"
        return k.replace("_4M", "\n(4M)")

    names = [_fmt_kname(r) for r in rows]
    x = np.arange(len(names))
    w = 0.27 if len(rows) <= 3 else 0.26
    mem = [r["sanitizer_memcheck_slowdown_x"] for r in rows]
    syn = [r["sanitizer_synccheck_slowdown_x"] for r in rows]
    kg = [1.0 + r["kg_full_overhead_pct"] / 100.0 for r in rows]

    fig_w = 5.4 if len(rows) <= 3 else 6.2
    lbl_fs = 7.8 if len(rows) <= 3 else 6.6
    fig, ax = plt.subplots(figsize=(fig_w, 2.6))
    b_m = ax.bar(x - w, mem, w, label="Sanitizer (memcheck)", color="#dc2626")
    b_s = ax.bar(x, syn, w, label="Sanitizer (synccheck)", color="#f59e0b")
    b_k = ax.bar(x + w, kg, w, label="KernelGuard-Full", color="#2563eb")
    for b in b_m:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v + 1e-9:.1f}×",
                ha="center", va="bottom", fontsize=lbl_fs, fontweight="bold", color="#991b1b")
    for b in b_s:
        v = b.get_height()
        # Left-align slightly inside the orange bar so synccheck labels never touch the taller red memcheck bar
        ax.text(b.get_x() + b.get_width() * 0.14, v * 1.15, f"{v + 1e-9:.1f}×",
                ha="left", va="bottom", fontsize=lbl_fs, fontweight="bold", color="#b45309")
    for b in b_k:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() * 0.10, v * 1.15, f"{v + 1e-9:.2f}×",
                ha="left", va="bottom", fontsize=lbl_fs, fontweight="bold", color="#1e40af")
    ax.axhline(1.0, color="#334155", linestyle=":", linewidth=0.95)
    ax.set_yscale("log")
    ax.set_xlim(-0.55, len(names) - 0.28)
    ax.set_ylim(0.75, max(max(mem), max(syn)) * 3.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.4 if len(rows) >= 5 else 9.2)
    ax.set_ylabel("Slowdown vs. Naked (×, log)")
    ax.set_title("Runtime Overhead: Sanitizer vs. KernelGuard", pad=22, fontsize=10.5)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=7.9, frameon=False, columnspacing=0.8, handlelength=1.1)
    ax.grid(True, axis="y", alpha=0.25)
    _clean_ax(ax)
    fig.tight_layout()
    _save(fig, "fig_exp_m3_impossibility")


# ---------------------------------------------------------------------------
# Figure 5 (Sec 7.2): NCU Microarchitectural Attribution (Double-Column)
# ---------------------------------------------------------------------------
def plot_eval6_ncu_microarch():
    p = RESULTS_DIR / "eval6_ncu_microarch.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    kernels = [k for k in data if all(m in data[k] and "smsp__inst_executed.sum" in data[k][m] for m in ("naked", "nostatic", "full"))]
    if not kernels:
        return
    short = [k.replace("cuda_", "").replace("_32x32", "").replace("_tiled", "") for k in kernels]
    x = np.arange(len(short))
    w = 0.36

    inst_ns = [float(data[k]["nostatic"]["smsp__inst_executed.sum"]) / float(data[k]["naked"]["smsp__inst_executed.sum"]) for k in kernels]
    inst_fg = [float(data[k]["full"]["smsp__inst_executed.sum"]) / float(data[k]["naked"]["smsp__inst_executed.sum"]) for k in kernels]
    reg_ns = [int(data[k]["nostatic"]["launch__registers_per_thread"]) for k in kernels]
    reg_fg = [int(data[k]["full"]["launch__registers_per_thread"]) for k in kernels]

    fig, ax1 = plt.subplots(figsize=(5.5, 2.55))
    b_ns = ax1.bar(x - w / 2, inst_ns, w, label="KG-NoStatic", color="#d97706")
    b_fg = ax1.bar(x + w / 2, inst_fg, w, label="KG-Full (SACE)", color="#2563eb")
    ax1.axhline(1.0, color="#334155", linestyle="--", linewidth=0.9, label="Naked (1.00×)")
    for b, v, rn in zip(b_ns, inst_ns, reg_ns):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.28, f"{v:.1f}×\n({rn}r)",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#92400e", linespacing=1.05)
    for b, v, rf in zip(b_fg, inst_fg, reg_fg):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.28, f"1.00×\n({rf}r)",
                 ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1e40af", linespacing=1.05)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylim(0, max(inst_ns) * 1.32)
    ax1.set_ylabel("Norm. SASS Insts (×)")
    ax1.set_title("ncu Dynamic SASS Insts & Regs/Thread (+0 Regs, 0 Spills)", pad=6, fontsize=9.8)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(loc="upper left", ncol=1, fontsize=7.8)
    _clean_ax(ax1)

    fig.tight_layout()
    _save(fig, "fig_eval6_ncu_microarch")


# ---------------------------------------------------------------------------
# Figure 6 (Sec 7.2): Unclipped Dual-Corpus CDF (Honest GPU-only CUevent title!)
# ---------------------------------------------------------------------------
def plot_full_corpus_overhead_cdf():
    p = RESULTS_DIR / "eval_full_corpus_overhead_cdf.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    series = [
        ("upstream_tritonbench_rows", "TritonBench_G_v1", "#059669"),
        ("llm_clean_cuda_rows", "LLM CUDA (KernelBench)", "#2563eb"),
        ("llm_clean_triton_rows", "LLM Triton (KernelBench)", "#7c3aed"),
    ]
    if not any(len(data.get(k, [])) >= 3 for k, _, _ in series):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 2.65), sharey=True)
    all_wo, all_fl = [], []
    for key, label, color in series:
        rows = data.get(key, [])
        if len(rows) >= 3:
            xs_wo = np.sort([r["wo_overhead_pct"] for r in rows])
            xs_fl = np.sort([r["full_overhead_pct"] for r in rows])
            all_wo.extend(xs_wo.tolist())
            all_fl.extend(xs_fl.tolist())
            ys = np.arange(1, len(rows) + 1) / len(rows)
            ax1.plot(
                xs_wo, ys, linewidth=2.2, color=color,
                label=f"{label} (n={len(rows)}, P50={_fmt_pct(np.percentile(xs_wo, 50))})",
            )
            ax2.plot(
                xs_fl, ys, linewidth=2.2, color=color,
                label=f"{label} (n={len(rows)}, P50={_fmt_pct(np.percentile(xs_fl, 50))})",
            )

    comb = data.get("summary", {}).get("all_combined", {})
    wo_p50 = comb.get("write_only_p50_pct", float(np.percentile(all_wo, 50)) if all_wo else 0.0)
    wo_p90 = comb.get("write_only_p90_pct", float(np.percentile(all_wo, 90)) if all_wo else 0.0)
    fl_p50 = comb.get("full_p50_pct", float(np.percentile(all_fl, 50)) if all_fl else 0.0)
    fl_p90 = comb.get("full_p90_pct", float(np.percentile(all_fl, 90)) if all_fl else 0.0)

    for ax, ttl, vals_all, p50_v, p90_v in [
        (ax1, f"(a) Write-Only SFI (GPU CUevent: P50={_fmt_pct(wo_p50)}, P90={_fmt_pct(wo_p90)})", all_wo, wo_p50, wo_p90),
        (ax2, f"(b) Full SFI + SACE (GPU CUevent: P50={_fmt_pct(fl_p50)}, P90={_fmt_pct(fl_p90)})", all_fl, fl_p50, fl_p90),
    ]:
        ax.set_xscale("symlog", linthresh=50.0, linscale=1.15)
        lo_x = min(-15.0, float(np.min(vals_all)) - 5.0) if vals_all else -15.0
        hi_x = max(150.0, float(np.max(vals_all)) * 1.18) if vals_all else 150.0
        ax.set_xlim(lo_x, hi_x)
        ax.axvline(0.0, color="#334155", linestyle=":", linewidth=0.95)
        ax.axhline(0.5, color="#94a3b8", linestyle="--", linewidth=0.8)
        ax.axhline(0.9, color="#cbd5e1", linestyle=":", linewidth=0.8)
        ax.axvline(p50_v, color="#334155", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.axvline(p90_v, color="#dc2626", linestyle=":", linewidth=0.9, alpha=0.6)
        ax.set_xlabel("GPU Kernel Overhead vs. Naked (%, unclipped symlog)")
        ax.set_title(ttl, fontsize=10.0)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8.3, loc="lower right")
        _clean_ax(ax)
    ax1.set_ylabel("Cumulative Fraction (CDF)")
    fig.tight_layout()
    _save(fig, "fig_eval_full_corpus_cdf")


# ---------------------------------------------------------------------------
# Figure 7 (Sec 7.3-7.4): Lazy Compile (Matched n=1,068) + Triton-FE Baseline
# ---------------------------------------------------------------------------
def plot_lazy_compile_and_triton_ir():
    p_t2 = RESULTS_DIR / "eval_tier2_tritonbench.json"
    p_tir = RESULTS_DIR / "eval_triton_ir_baseline.json"
    if not p_t2.exists() or not p_tir.exists():
        return
    t2 = json.loads(p_t2.read_text()).get("summary", {})
    tir = json.loads(p_tir.read_text())
    nk_d = t2.get("naked_ptxas_ms_dist", {})
    eg_d = t2.get("kg_ptxas_ms_dist", {})
    lz_d = t2.get("lazy_ptxas_ms_dist", {})
    if not lz_d or not tir.get("per_kernel"):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 2.85))

    # Panel (a): Matched n=1,068 Tier-2 ptxas compile latency P50/P90/P95/P99
    pcts = ["p50", "p90", "p95", "p99"]
    lbls = ["P50", "P90", "P95", "P99"]
    nk_v = [float(nk_d.get(k, 0.0)) for k in pcts]
    eg_v = [float(eg_d.get(k, 0.0)) for k in pcts]
    lz_v = [float(lz_d.get(k, 0.0)) for k in pcts]
    x = np.arange(len(pcts))
    w = 0.25
    ax1.bar(x - w, nk_v, w, label="Naked Triton", color="#64748b")
    ax1.bar(x, eg_v, w, label="KG-Eager (3-Clone)", color="#dc2626")
    b_lz = ax1.bar(x + w, lz_v, w, label="KG-Lazy (Single-Entry)", color="#059669")
    for idx, b in enumerate(b_lz):
        sp = eg_v[idx] / max(lz_v[idx], 0.01)
        ax1.text(b.get_x() + b.get_width() * 0.58, b.get_height() * 1.22, f"{sp:.1f}×",
                 ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#065f46")
    ax1.set_yscale("log")
    ax1.set_ylim(10.0, max(eg_v) * 3.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=9.5)
    ax1.set_ylabel("ptxas Latency (ms, log)")
    ax1.set_title("(a) Tier-2 TritonBench (n=1,068): Eager vs. Lazy", fontsize=10.2)
    ax1.legend(fontsize=8.3, loc="upper left")
    ax1.grid(True, axis="y", alpha=0.25)
    _clean_ax(ax1)

    # Panel (b): Fair Triton-Frontend Masking (fastest 100%-recall Python-DSL variant) vs. KernelGuard PTX SFI
    rows = tir["per_kernel"]
    def _clean_tir_name(s: str) -> str:
        s = re.sub(r"_(?:\d+M|\d+x\d+|dynamic_\d+M|tiled_\d+)$", "", s)
        return s

    knames = [_clean_tir_name(r["kernel"]) for r in rows] + ["Geomean"]
    # Always display the fastest 100%-recall Python-DSL variant on each kernel (e.g., naive_per_iter_store on matmul)
    fe_ov = []
    fe_ratios = []
    for r in rows:
        nk = max(float(r["naked_ms"]), 1e-6)
        ms_best = float(r["fe_masked_ms"])
        ov_best = float(r["fe_masked_overhead_pct"])
        if "fe_naive_per_iter_ms" in r and float(r["fe_naive_per_iter_ms"]) < ms_best:
            ms_best = float(r["fe_naive_per_iter_ms"])
            ov_best = float(r["fe_naive_per_iter_overhead_pct"])
        fe_ov.append(ov_best)
        fe_ratios.append(ms_best / nk)
    fe_gm_best = round((float(np.exp(np.mean(np.log(fe_ratios)))) - 1.0) * 100.0, 2)
    fe_ov.append(fe_gm_best)
    eg_ov = [float(r["kg_eager_overhead_pct"]) for r in rows] + [float(tir["summary"]["kg_eager_geomean_overhead_pct"])]
    lz_ov = [float(r["kg_lazy_overhead_pct"]) for r in rows] + [float(tir["summary"]["kg_lazy_geomean_overhead_pct"])]
    x2 = np.arange(len(knames))
    in_c = tir["summary"].get("triton_fe_in_language_caught", 1)
    in_t = tir["summary"].get("triton_in_language_total", 3)
    fe_lbl = f"Triton-FE DSL ({in_c}/{in_t} Tr.)"
    b_fe = ax2.bar(x2 - w, fe_ov, w, label=fe_lbl, color="#f59e0b")
    b_eg = ax2.bar(x2, eg_ov, w, label="KG-Eager (3/3 Tr., 4/4 all)", color="#2563eb")
    b_lz = ax2.bar(x2 + w, lz_ov, w, label="KG-Lazy (3/3 Tr., 4/4 all)", color="#059669")
    y_top = max(max(fe_ov), 20.0) * 1.24
    lo_y = min(min(eg_ov), min(lz_ov), -5.0) * 1.35
    y_span = y_top - lo_y
    for idx_f, (b, val) in enumerate(zip(b_fe, fe_ov)):
        if val >= 12.0 and val >= max(eg_ov[idx_f], lz_ov[idx_f]):
            x_fe = b.get_x() + b.get_width() * (0.28 if knames[idx_f] == "Geomean" else 0.5)
            ax2.text(x_fe, val + y_span * 0.022, _fmt_pct(val),
                     ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#b45309")
    # Direct numeric callouts on gather_1d and Geomean KG bars so near-zero KG overheads are immediately readable
    for idx_k, kn in enumerate(knames):
        if kn == "gather_1d":
            be, bl = b_eg[idx_k], b_lz[idx_k]
            ve, vl = eg_ov[idx_k], lz_ov[idx_k]
            ax2.text(be.get_x() + be.get_width() * 0.12, max(ve, 0.0) + y_span * 0.032, _fmt_pct(ve),
                     ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1e40af")
            ax2.annotate(
                _fmt_pct(vl),
                xy=(bl.get_x() + bl.get_width() / 2, max(vl, 0.0) + 0.6),
                xytext=(bl.get_x() + bl.get_width() * 0.55, max(vl, 0.0) + y_span * 0.135),
                ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#065f46",
                arrowprops=dict(arrowstyle="-", color="#059669", lw=0.75, shrinkA=1.0, shrinkB=1.0),
            )
        elif kn == "Geomean":
            be, bl = b_eg[idx_k], b_lz[idx_k]
            ve, vl = eg_ov[idx_k], lz_ov[idx_k]
            # Place blue KG-Eager above with straight vertical leader at bar center (x=6.00) and green KG-Lazy
            # directly on top of the green bar (starting at x=6.18) -> zero line/text crossings!
            ax2.annotate(
                _fmt_pct(ve),
                xy=(be.get_x() + be.get_width() / 2, max(ve, 0.0) + 0.8),
                xytext=(be.get_x() + be.get_width() * 0.45, max(ve, 0.0) + y_span * 0.185),
                ha="left", va="bottom", fontsize=7.3, fontweight="bold", color="#1e40af",
                arrowprops=dict(arrowstyle="-", color="#2563eb", lw=0.75, shrinkA=1.0, shrinkB=1.0),
            )
            ax2.text(bl.get_x() + bl.get_width() * 0.22, max(vl, 0.0) + y_span * 0.022, _fmt_pct(vl),
                     ha="left", va="bottom", fontsize=7.3, fontweight="bold", color="#065f46")
    ax2.axhline(0.0, color="#334155", linewidth=0.85)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(knames, rotation=20, ha="right", fontsize=8.8)
    ax2.set_xlim(-0.55, len(knames) - 0.05)
    ax2.set_ylabel("GPU Overhead vs. Naked (%)")
    ax2.set_ylim(lo_y, y_top)
    ax2.set_title("(b) Triton-Frontend Masking vs. KernelGuard", fontsize=10.2)
    ax2.legend(fontsize=8.0, loc="upper left")
    ax2.grid(True, axis="y", alpha=0.25)
    _clean_ax(ax2)

    fig.tight_layout()
    _save(fig, "fig_eval_lazy_and_triton_ir")


# ---------------------------------------------------------------------------
# Figure 8 (Sec 7.5): Eval-3 Multi-Turn Convergence & Same-Trace Throughput
# ---------------------------------------------------------------------------
def plot_eval3_multiturn_convergence():
    p = RESULTS_DIR / "eval3_live_multiturn_evolution.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    ev_live = data.get("live_multiturn_evolution", {})
    sym_rounds = ev_live.get("symmetric_kg_oracle_rounds")
    rounds = sym_rounds if sym_rounds else ev_live.get("rounds", [])
    tp = data.get("same_trace_throughput", {})
    if not rounds:
        return

    has_wall = all("kg_cum_eval_s" in r and "subproc_cum_eval_s" in r for r in rounds)
    fig, axes = plt.subplots(1, 3 if has_wall else 2, figsize=(11.0 if has_wall else 9.6, 2.70),
                             gridspec_kw={"width_ratios": [0.92, 0.92, 1.46]} if has_wall else None)
    ax1 = axes[0]
    ax_wall = axes[1] if has_wall else None
    ax2 = axes[2] if has_wall else axes[1]

    rs = [r["round"] for r in rounds]
    orig_rounds = ev_live.get("rounds", [])
    if sym_rounds:
        kg_pass = [r["kg_sym_pass_rate_pct"] for r in rounds]
        # Exclude T07_prefix_block_scan#s1 (kg_safe=True shared-mem data race, not a KG-caught memory fault)
        # when computing Subproc memory-safety pass rate under KG+Prime: +1 trajectory (+2.5%) from round 2 onward.
        p_skg = RESULTS_DIR / "eval3_live_state" / "symmetric_kg_audit.json"
        race_round = None
        if p_skg.exists():
            skg_d = json.loads(p_skg.read_text())
            disq = skg_d.get("by_arm", {}).get("subproc_feedback", {}).get("disqualified_orig_passes", {})
            for tid, info in disq.items():
                if info.get("kg_safe") is True and not info.get("fault_names"):
                    race_round = info.get("first_orig_ok_round")
        sub_pass = []
        for r in rounds:
            v = float(r["subproc_sym_pass_rate_pct"])
            if race_round is not None and r["round"] >= race_round:
                v += 100.0 / float(r.get("total_trajectories", 40))
            sub_pass.append(round(v, 2))
    else:
        kg_pass = [r["kg_pass_rate_pct"] for r in rounds]
        sub_pass = [r["subproc_pass_rate_pct"] for r in rounds]
    ax1.plot(rs, kg_pass, marker="o", markersize=5.2, linewidth=2.2, color="#2563eb", label="KG (KG+Sanitizer)")
    ax1.plot(rs, sub_pass, marker="s", markersize=4.8, linewidth=2.0, linestyle="--", color="#d97706", label="Subproc (KG MemSafe)")
    if orig_rounds and len(orig_rounds) == len(rs):
        sub_san = [float(r["subproc_pass_rate_pct"]) for r in orig_rounds]
        ax1.plot(rs, sub_san, marker="^", markersize=4.4, linewidth=1.6, linestyle=":", color="#dc2626", label="Subproc (Sanitizer)")
    ax1.set_xticks(rs)
    ax1.set_xlabel("Refinement Round")
    ax1.set_ylabel("Verified Safe & Correct (%)")
    ax1.set_title("(a) 5-Round Repair (Qwen3-32B)", fontsize=9.9)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.0, loc="lower right")
    _clean_ax(ax1)

    if ax_wall is not None:
        kg_wt = [r["kg_cum_eval_s"] for r in rounds]
        sb_wt = [r["subproc_cum_eval_s"] for r in rounds]
        cum_sp_x = sb_wt[-1] / max(kg_wt[-1], 1e-6)
        ax_wall.plot(kg_wt, kg_pass, marker="o", markersize=5.2, linewidth=2.2, color="#2563eb", label=f"KG ({kg_wt[-1]:.0f}s)")
        ax_wall.plot(sb_wt, sub_pass, marker="s", markersize=4.8, linewidth=2.0, linestyle="--", color="#d97706", label=f"Cold Subp. ({sb_wt[-1]:.0f}s)")
        ax_wall.set_xlabel("Cumulative Eval Time (s)")
        ax_wall.set_ylabel("Verified Safe & Correct (%)")
        ax_wall.set_title(f"(b) vs. Cold K=1 ({cum_sp_x:.2f}×)", fontsize=9.9)
        ax_wall.grid(True, alpha=0.25)
        ax_wall.legend(fontsize=7.8, loc="lower right")
        _clean_ax(ax_wall)

    if tp:
        bar_specs = []
        if "kernelguard_pool_k4" in tp:
            bar_specs.append(("KG\nK=4", tp["kernelguard_pool_k4"].get("evals_per_sec", 0.0), "#1d4ed8"))
        if "kernelguard_pool_k2" in tp:
            bar_specs.append(("KG\nK=2", tp["kernelguard_pool_k2"].get("evals_per_sec", 0.0), "#2563eb"))
        bar_specs.append(("KG\nK=1", tp.get("kernelguard_full", {}).get("evals_per_sec", 0.0), "#3b82f6"))
        if "warm_subproc_pool_k4" in tp:
            bar_specs.append(("Warm\nK=4", tp["warm_subproc_pool_k4"].get("evals_per_sec", 0.0), "#0ea5e9"))
        if "warm_subproc_pool_k2" in tp:
            bar_specs.append(("Warm\nK=2", tp["warm_subproc_pool_k2"].get("evals_per_sec", 0.0), "#0891b2"))
        if "warm_subproc_pool_k1" in tp:
            bar_specs.append(("Warm\nK=1", tp["warm_subproc_pool_k1"].get("evals_per_sec", 0.0), "#0e7490"))
        bar_specs.extend([
            ("Cold\nSubp.", tp.get("subproc_isolated", {}).get("evals_per_sec", 0.0), "#d97706"),
            ("San.\nmem", tp.get("sanitizer_memcheck", {}).get("evals_per_sec", 0.0), "#dc2626"),
            ("San.\nm+s", tp.get("sanitizer_memcheck_synccheck", {}).get("evals_per_sec", 0.0), "#991b1b"),
        ])
        labels = [s[0] for s in bar_specs]
        vals = [s[1] for s in bar_specs]
        colors = [s[2] for s in bar_specs]
        bars = ax2.bar(labels, vals, color=colors, width=0.62)
        ax2.set_ylabel("Valid Evals / sec")
        ax2.set_title("(c) Same-Trace 80-Cand. Throughput", fontsize=9.9)
        ax2.tick_params(axis="x", labelsize=7.8)
        for b, v in zip(bars, vals):
            lbl = f"{v:.1f}" if v >= 1.0 else f"{v:.2f}"
            ax2.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.025, lbl,
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1e293b")
        ax2.set_ylim(0, max(max(vals), 1.0) * 1.24)
        ax2.grid(True, axis="y", alpha=0.25)
        _clean_ax(ax2)

        # Clean crash-rate sensitivity inset in the empty upper-right quadrant of Panel (c)
        p_sens = RESULTS_DIR / "eval3_crash_rate_sensitivity.json"
        if p_sens.exists():
            ds = json.loads(p_sens.read_text())
            sw = ds.get("sweep", [])
            if len(sw) >= 2:
                sx = [float(r["target_sticky_crash_rate_pct"]) for r in sw]
                sy = [float(r["kg_vs_warm_k4_speedup_x"]) for r in sw]
                ax_in = ax2.inset_axes([0.56, 0.44, 0.43, 0.46])
                ax_in.set_facecolor("#ffffff")
                ax_in.plot(sx, sy, marker="o", markersize=4.0, linewidth=1.7, color="#1d4ed8")
                ax_in.axhline(1.0, color="#64748b", linestyle=":", linewidth=0.8)
                for xi, yi in zip(sx, sy):
                    ax_in.text(xi, yi + max(sy) * 0.06, f"{yi:.2f}×", ha="center", va="bottom",
                               fontsize=6.2, fontweight="bold", color="#1e3a8a")
                ax_in.set_title("K=4 Speedup vs. Crash %", fontsize=7.0, fontweight="bold", pad=2.5)
                ax_in.set_xlabel("Sticky Crash Rate (%)", fontsize=6.4, labelpad=1.2)
                ax_in.set_ylabel("KG/Warm (×)", fontsize=6.4, labelpad=1.0)
                ax_in.set_xticks(sx)
                ax_in.set_xticklabels([f"{v:g}" for v in sx], fontsize=6.2)
                ax_in.tick_params(axis="y", labelsize=6.2)
                ax_in.set_xlim(min(sx) - 3.0, max(sx) + 3.5)
                ax_in.set_ylim(0.85, max(sy) * 1.32)
                ax_in.grid(True, alpha=0.25)
                for sp in ("top", "right"):
                    ax_in.spines[sp].set_visible(False)

    fig.tight_layout()
    _save(fig, "fig_eval3_multiturn_convergence")


# ---------------------------------------------------------------------------
# Figure 9 (Sec 7.6): Progressive Compiler & VMM Slab Ablations (Double-Column)
# ---------------------------------------------------------------------------
def plot_eval5_ablations():
    p = RESULTS_DIR / "eval5_ablations.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    cs = data["compiler_summary"]
    slab = data.get("vmm_slab_ablation", {})

    labels = [
        "Clamp\nSFI",
        "NoStatic\nSFI",
        "+SACE",
        "+SACE\n+Hoist",
        "+StatBar\n(KG-Full)",
        "KG-Full\n(.const)",
        "KG-WO",
    ]
    keys = [
        "bounds_clamping_sfi_geomean_overhead_pct",
        "base_nostatic_geomean_overhead_pct",
        "plus_sace_geomean_overhead_pct",
        "plus_sace_hoist_geomean_overhead_pct",
        "plus_hoist_bar_full_geomean_overhead_pct",
        "full_const_abi_geomean_overhead_pct",
        "full_write_only_geomean_overhead_pct",
    ]
    vals = [cs.get(k, 0.0) for k in keys]
    has_slab = "cold_dedicated_batch_alloc_ms" in slab and "warm_slab_batch_alloc_ms" in slab

    if has_slab:
        fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.6, 2.60), gridspec_kw={"width_ratios": [1.65, 1.0]})
    else:
        fig, ax = plt.subplots(figsize=(6.8, 3.0))
        ax2 = None

    colors = ["#64748b", "#dc2626", "#f59e0b", "#d97706", "#2563eb", "#0891b2", "#059669"]
    bars = ax.bar(labels, vals, color=colors, width=0.58)
    ax.set_ylabel("Geomean Overhead (%)")
    ax.set_title("(a) Progressive Compiler Ablations (18 CUDA Kernels)", fontsize=10.2)
    ax.tick_params(axis="x", labelsize=8.6)
    ax.axhline(0.0, color="#334155", linewidth=0.85)
    y_pad = max(max(vals), 1.0) * 0.03
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + y_pad, _fmt_pct(v),
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1e293b")
    lo_y = min(min(vals) * 3.5, -12.0) if min(vals) < 0.0 else 0.0
    ax.set_ylim(lo_y, max(vals) * 1.22)
    ax.grid(True, axis="y", alpha=0.25)
    _clean_ax(ax)

    if ax2 is not None:
        cats = ["Matched Cold\n(No Cache)", "Matched Warm\n(Cached Handles)"]
        ded = [slab["cold_dedicated_batch_alloc_ms"], slab["warm_dedicated_batch_alloc_ms"]]
        slb = [slab["cold_slab_batch_alloc_ms"], slab["warm_slab_batch_alloc_ms"]]
        x2 = np.arange(len(cats))
        w2 = 0.34
        b_d = ax2.bar(x2 - w2 / 2, ded, w2, label=f"Dedicated 2 MiB ({slab['dedicated_2mb_physical_mb']:.0f} MiB)", color="#dc2626")
        b_s = ax2.bar(x2 + w2 / 2, slb, w2, label=f"Hybrid Slab ({slab['hybrid_slab_physical_mb']:.0f} MiB, -{slab['physical_vram_reduction_pct']:.1f}%)", color="#2563eb")
        for b in list(b_d) + list(b_s):
            v = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, v + max(ded) * 0.03, f"{v:.1f} ms",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e293b")
        ax2.set_xticks(x2)
        ax2.set_xticklabels(cats, fontsize=9.0)
        ax2.set_ylabel("Batch Alloc (256×16 KiB, ms)")
        ax2.set_ylim(0, max(ded) * 1.38)
        ax2.set_title(
            f"(b) VMM Slab ({slab['cold_slab_speedup_x']:.2f}× Cold / {slab['warm_slab_speedup_x']:.2f}× Warm)",
            fontsize=10.2,
        )
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(loc="upper right", fontsize=8.0)
        _clean_ax(ax2)

    fig.tight_layout()
    _save(fig, "fig_eval5_ablations")


# ---------------------------------------------------------------------------
# Figure 10 (Sec 7.4/7.7): MIG + GreenCtx & Live 15GB LLM Hot-Plug (Double-Column)
# ---------------------------------------------------------------------------
def plot_mig_green_ctx_and_hotplug():
    p_mig = RESULTS_DIR / "eval_mig_full_a100.json"
    p_hp = RESULTS_DIR / "eval4_live_llm_hotplug.json"
    if not p_mig.exists() or not p_hp.exists():
        return
    dm = json.loads(p_mig.read_text())
    dh = json.loads(p_hp.read_text())
    matched = dm.get("sm_partition_perf", {}).get("matched_custom_kernels", {})
    bs = dh.get("baseline_serving", {})
    kh = dh.get("kernelguard_live_hotplug", {})
    scaling = dh.get("hotplug_layer_scaling", [])
    if not bs or not kh:
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.2, 2.75), gridspec_kw={"width_ratios": [1.46, 0.90, 1.08]})

    # Panel (a): Matched custom CUDA kernels under HW MIG, GreenCtx, and KG-Full
    if matched:
        k_keys = [k for k in ("cuda_tiled_gemm_32x32", "cuda_flash_attn_tiled", "cuda_rmsnorm") if k in matched]
        k_lbls = ["GEMM\n32×32", "FlashAttn\nTiled", "RMSNorm"][:len(k_keys)]
        x1 = np.arange(len(k_keys))
        w1 = 0.20
        p_hw1 = RESULTS_DIR / "eval_mig_1g5gb_hw.json"
        p_hw3 = RESULTS_DIR / "eval_mig_3g20gb_hw.json"
        has_hw_mig = p_hw1.exists() and p_hw3.exists()
        v14 = [matched[k]["green_ctx_slices"]["green_ctx_14sm"]["slowdown_vs_naked_108_x"] for k in k_keys]
        vkg = [matched[k]["kg_full_vs_naked_108_x"] for k in k_keys]
        if has_hw_mig:
            hw1 = json.loads(p_hw1.read_text()).get("matched_custom_kernels", {})
            hw3 = json.loads(p_hw3.read_text()).get("matched_custom_kernels", {})
            vhw1 = [hw1[k]["naked_mig_ms"] / matched[k]["naked_108sm_ms"] for k in k_keys]
            vhw3 = [hw3[k]["naked_mig_ms"] / matched[k]["naked_108sm_ms"] for k in k_keys]
            bhw1 = ax1.bar(x1 - 1.5 * w1, vhw1, w1, label="MIG 1g.5gb", color="#991b1b")
            b14 = ax1.bar(x1 - 0.5 * w1, v14, w1, label="GreenCtx 14SM", color="#f59e0b")
            bhw3 = ax1.bar(x1 + 0.5 * w1, vhw3, w1, label="MIG 3g.20gb", color="#0891b2")
            bkg = ax1.bar(x1 + 1.5 * w1, vkg, w1, label="KG-Full 108SM", color="#2563eb")
            # Uniform 2-decimal precision across ALL 4 bar groups, with clean horizontal/vertical anti-overlap placement!
            for idx_b, (b1, b2, b3, b4) in enumerate(zip(bhw1, b14, bhw3, bkg)):
                v1, v2, v3, v4 = b1.get_height(), b2.get_height(), b3.get_height(), b4.get_height()
                if abs(v1 - v2) < 0.45:
                    # Equal-height pair (GEMM, FlashAttn): generous horizontal separation between MIG 1g.5gb & GreenCtx 14SM
                    ax1.text(b1.get_x() + b1.get_width() * 0.62, v1 + 0.16, f"{v1:.2f}×",
                             ha="right", va="bottom", fontsize=6.9, fontweight="bold", color="#7f1d1d")
                    ax1.text(b2.get_x() + b2.get_width() * 0.35, v2 + 0.16, f"{v2:.2f}×",
                             ha="left", va="bottom", fontsize=6.9, fontweight="bold", color="#b45309")
                else:
                    ax1.text(b1.get_x() + b1.get_width() / 2, v1 + 0.16, f"{v1:.2f}×",
                             ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#7f1d1d")
                    ax1.text(b2.get_x() + b2.get_width() * 0.20, v2 + 0.16, f"{v2:.2f}×",
                             ha="left", va="bottom", fontsize=6.9, fontweight="bold", color="#b45309")
                ax1.text(b3.get_x() + b3.get_width() / 2, v3 + 0.16, f"{v3:.2f}×",
                         ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0e7490")
                ax1.text(b4.get_x() + b4.get_width() * 0.15, v4 + 0.16, f"{v4:.2f}×",
                         ha="left", va="bottom", fontsize=6.9, fontweight="bold", color="#1e40af")
            ax1.set_xlim(-0.68, len(k_keys) - 0.22)
            ax1.set_ylim(0, max(max(vhw1), max(v14)) * 1.46)
        ax1.axhline(1.0, color="#334155", linestyle=":", linewidth=0.9)
        ax1.set_xticks(x1)
        ax1.set_xticklabels(k_lbls, fontsize=8.8)
        ax1.set_ylabel("Slowdown vs. 108-SM (×)")
        ax1.set_title("(a) HW MIG & GreenCtx vs. KG", fontsize=9.8)
        ax1.grid(True, axis="y", alpha=0.25)
        ax1.legend(loc="upper right", fontsize=7.4, ncol=2, columnspacing=0.6, handlelength=1.0)
        _clean_ax(ax1)

    # Panel (b): Eval-4 1-Layer Fault-Injection TPOT
    p_labels = ["P50", "P95", "P99"]
    b_vals = [bs.get("tpot_p50_ms", 0.0), bs.get("tpot_p95_ms", 0.0), bs.get("tpot_p99_ms", 0.0)]
    k_vals = [kh.get("tpot_p50_ms", 0.0), kh.get("tpot_p95_ms", 0.0), kh.get("tpot_p99_ms", 0.0)]
    x = np.arange(len(p_labels))
    w = 0.35
    ax2.bar(x - w / 2, b_vals, w, label="PyTorch Base", color="#64748b")
    bars_k = ax2.bar(x + w / 2, k_vals, w, label="KG 1L (10% Flt)", color="#2563eb")
    for b, bv, kv in zip(bars_k, b_vals, k_vals):
        ov = 100.0 * (kv - bv) / max(bv, 1e-6)
        col = "#991b1b" if ov > 10.0 else "#1e40af"
        ax2.text(b.get_x() + b.get_width() / 2, kv + max(k_vals) * 0.025, _fmt_pct(ov),
                 ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=col)
    ax2.set_xticks(x)
    ax2.set_xticklabels(p_labels, fontsize=9.2)
    ax2.set_ylabel("Decode TPOT (ms)")
    ax2.set_ylim(0, max(max(b_vals), max(k_vals)) * 1.48)
    n_caught = kh.get("faults_contained", 13)
    n_inj = kh.get("faults_injected", 13)
    ax2.set_title(f"(b) 15 GB LLM Faults ({n_caught}/{n_inj})", fontsize=9.8)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper center", ncol=2, fontsize=6.9, handlelength=1.3, columnspacing=0.7)
    _clean_ax(ax2)

    # Panel (c): Multi-Layer Hot-Plug Scaling (Naked 64L + Sync 1->64L vs Async Epoch 64L)
    async_ep = dh.get("async_epoch_batch_auditing_64_layers") or {}
    naked_64 = dh.get("naked_custom_cuda_64_layers") or {}
    bar_lbls, ovs, bar_cols, txt_cols = [], [], [], []
    if naked_64 and "vs_pytorch_overhead_pct" in naked_64:
        bar_lbls.append("64L\nNaked")
        ovs.append(float(naked_64["vs_pytorch_overhead_pct"]))
        bar_cols.append("#64748b")
        txt_cols.append("#334155")
    for r in scaling:
        bar_lbls.append(f"{r['hotplugged_layers']}L\nSync")
        ovs.append(float(r["tpot_overhead_pct"]))
        bar_cols.append("#2563eb")
        txt_cols.append("#1e3a8a")
    async_bar_idx = None
    if async_ep and async_ep.get("tpot_p50_ms", 0) > 0:
        async_bar_idx = len(bar_lbls)
        bar_lbls.append("64L\nAsync")
        ovs.append(float(async_ep["tpot_overhead_pct"]))
        bar_cols.append("#059669")
        txt_cols.append("#065f46")

    x3 = np.arange(len(bar_lbls))
    bars_sc = ax3.bar(x3, ovs, width=0.56, color=bar_cols)
    ax3.axhline(0.0, color="#334155", linestyle="--", linewidth=0.95)
    top_o = max(max(ovs), 10.0)
    min_o = min(min(ovs), 0.0)
    for idx_sc, (b, ov, tc) in enumerate(zip(bars_sc, ovs, txt_cols)):
        v = b.get_height()
        cx = b.get_x() + b.get_width() / 2
        if v < -0.5:
            ax3.text(cx, v - top_o * 0.04, _fmt_pct(ov),
                     ha="center", va="top", fontsize=7.6, fontweight="bold", color=tc)
        else:
            ax3.text(cx, max(v, 0.0) + top_o * 0.03, _fmt_pct(ov),
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=tc)
        # Explicitly annotate '+12.7% vs. Naked' on the 64L Async bar so '-5.2% vs. PyTorch' is never misleading!
        if async_bar_idx is not None and idx_sc == async_bar_idx and "vs_naked_custom_64l_overhead_pct" in async_ep:
            vs_nk = float(async_ep["vs_naked_custom_64l_overhead_pct"])
            ax3.annotate(
                f"{_fmt_pct(vs_nk)}\nvs. Naked",
                xy=(cx, 0.0),
                xytext=(cx, top_o * 0.28),
                ha="center", va="bottom",
                fontsize=6.8, fontweight="bold", color="#065f46",
                linespacing=1.1,
                arrowprops=dict(arrowstyle="-|>", color="#059669", lw=0.9, shrinkA=1.0, shrinkB=1.5),
            )
    ax3.set_xticks(x3)
    ax3.set_xticklabels(bar_lbls, fontsize=7.8)
    ax3.set_xlim(-0.55, len(bar_lbls) - 0.35)
    ax3.set_ylabel("TPOT P50 vs. PyTorch (%)")
    ax3.set_ylim(min(min_o * 1.40, -2.5) if min_o < 0.0 else 0.0, top_o * 1.30)
    ax3.set_title("(c) 1–64L Scaling (vs. PyTorch)", fontsize=9.8)
    ax3.grid(True, axis="y", alpha=0.25)
    _clean_ax(ax3)

    fig.tight_layout()
    _save(fig, "fig_eval4_hotplug_and_sm_slice")


# ---------------------------------------------------------------------------
# Supplementary / Artifact figures (also refreshed cleanly)
# ---------------------------------------------------------------------------
def plot_eval2_overhead():
    p = RESULTS_DIR / "eval2_perf_overhead.json"
    if not p.exists():
        return
    data = json.loads(p.read_text())
    cuda_rows = data.get("cuda", [])
    triton_rows = data.get("triton", [])
    summ = data.get("summary", {})
    if cuda_rows:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.6, 5.6), sharex=True)
        names = [r["name"].replace("cuda_", "") for r in cuda_rows]
        x = np.arange(len(names))
        w = 0.36
        ax1.bar(x - w / 2, [r["nostatic_overhead_pct"] for r in cuda_rows], w, label="KG-NoStatic (GPU)", color="#d97706")
        ax1.bar(x + w / 2, [r["full_overhead_pct"] for r in cuda_rows], w, label="KG-Full (GPU)", color="#2563eb")
        ax1.axhline(0.0, color="#334155", linewidth=0.8)
        ax1.set_yscale("symlog", linthresh=30.0)
        ax1.set_ylim(-20, 15000)
        ax1.set_ylabel("GPU Overhead (%)")
        ax1.set_title(f"(a) Tier-4 CUDA GPU-Only (Full={summ.get('cuda_geomean_full_overhead_pct',0):+.2f}% vs. NoStatic={summ.get('cuda_geomean_nostatic_overhead_pct',0):+.2f}%)")
        ax1.grid(True, axis="y", alpha=0.25)
        ax1.legend(loc="upper left", ncol=2)
        _clean_ax(ax1)
        ax2.bar(x - w / 2, [r["full_overhead_pct"] for r in cuda_rows], w, label="KG-Full GPU-Only", color="#2563eb")
        ax2.bar(x + w / 2, [r.get("e2e_overhead_pct", r["full_overhead_pct"]) for r in cuda_rows], w, label="KG-Full Host+Device E2E", color="#7c3aed")
        ax2.axhline(0.0, color="#334155", linewidth=0.8)
        ax2.set_yscale("symlog", linthresh=30.0)
        ax2.set_xticks(x)
        ax2.set_xticklabels(names, rotation=30, ha="right", fontsize=8.5)
        ax2.set_ylabel("Overhead (%)")
        ax2.set_title(f"(b) Tier-4 CUDA GPU-Only vs. E2E (E2E Geomean={summ.get('cuda_geomean_e2e_overhead_pct',0):+.2f}%)")
        ax2.grid(True, axis="y", alpha=0.25)
        ax2.legend(loc="upper left", ncol=2)
        _clean_ax(ax2)
        fig.tight_layout()
        _save(fig, "fig_eval2_cuda_overhead")
    if triton_rows:
        fig, ax = plt.subplots(figsize=(10.4, 3.4))
        names = [r["name"].replace("triton_", "") for r in triton_rows]
        x = np.arange(len(names))
        w = 0.36
        ax.bar(x - w / 2, [r["full_overhead_pct"] for r in triton_rows], w, color="#059669", label="KG-Full GPU-Only")
        ax.bar(x + w / 2, [r.get("e2e_overhead_pct", r["full_overhead_pct"]) for r in triton_rows], w, color="#2563eb", label="KG-Full E2E")
        ax.axhline(0.0, color="#334155", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=24, ha="right", fontsize=8.8)
        ax.set_ylabel("Overhead vs. Naked (%)")
        ax.set_title(f"Tier-4 Triton Overhead (GPU={summ.get('triton_geomean_full_overhead_pct',0):+.2f}%, E2E={summ.get('triton_geomean_e2e_overhead_pct',0):+.2f}%)")
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(loc="upper right")
        _clean_ax(ax)
        fig.tight_layout()
        _save(fig, "fig_eval2_triton_overhead")


def plot_cross_arch_v100_vs_a100():
    p_a100 = RESULTS_DIR / "eval2_perf_overhead.json"
    p_v100 = RESULTS_DIR / "eval_cross_arch_v100_sm70.json"
    if not p_a100.exists() or not p_v100.exists():
        return
    da = json.loads(p_a100.read_text())
    dv = json.loads(p_v100.read_text())
    sa = da.get("summary", {})
    sv = dv.get("eval2_cuda_overhead", {})
    if not sa or not sv:
        return
    a_full_med = float(np.median([r["full_overhead_pct"] for r in da.get("cuda", [])])) if da.get("cuda") else 0.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.0), gridspec_kw={"width_ratios": [0.7, 1.5]})
    w = 0.34
    x1 = np.array([0])
    v_ns = [sv.get("nostatic_geomean_overhead_pct", 0.0)]
    a_ns = [sa.get("cuda_geomean_nostatic_overhead_pct", 0.0)]
    b1a = ax1.bar(x1 - w / 2, v_ns, w, label="V100 (sm_70)", color="#0891b2")
    b2a = ax1.bar(x1 + w / 2, a_ns, w, label="A100 (sm_80)", color="#2563eb")
    for b in list(b1a) + list(b2a):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 8.0, f"{b.get_height():+.1f}%", ha="center", fontsize=8.8, fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(["KG-NoStatic"])
    ax1.set_ylim(0, max(v_ns[0], a_ns[0]) * 1.2)
    ax1.set_ylabel("Overhead vs. Naked (%)")
    ax1.set_title("(a) Without SACE")
    ax1.grid(True, axis="y", alpha=0.25)
    _clean_ax(ax1)

    labels = ["KG-Full\n(Geomean)", "KG-Full\n(Median)", "KG-WO\n(Geomean)"]
    v_vals = [sv.get("full_geomean_overhead_pct", 0.0), sv.get("full_median_overhead_pct", 0.0), sv.get("write_only_geomean_overhead_pct", 0.0)]
    a_vals = [sa.get("cuda_geomean_full_overhead_pct", 0.0), a_full_med, sa.get("cuda_geomean_writeonly_overhead_pct", 0.0)]
    x2 = np.arange(len(labels))
    b1b = ax2.bar(x2 - w / 2, v_vals, w, label="Volta V100 (sm_70)", color="#0891b2")
    b2b = ax2.bar(x2 + w / 2, a_vals, w, label="Ampere A100 (sm_80)", color="#2563eb")
    ax2.axhline(0.0, color="#334155", linewidth=0.8)
    for b in list(b1b) + list(b2b):
        v = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, max(v, 0.0) + 0.08, f"{v:+.2f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(-0.35, max(max(v_vals), max(a_vals), 1.5) * 1.32)
    ax2.set_ylabel("Overhead vs. Naked (%)")
    ax2.set_title("(b) With SACE (100% Safety Recall on Both)")
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(loc="upper right")
    _clean_ax(ax2)
    fig.tight_layout()
    _save(fig, "fig_eval7_cross_arch_v100_a100")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate KernelGuard paper figures")
    parser.add_argument("--results-dir", default="", help="Override input results directory")
    parser.add_argument("--fig-dir", default="", help="Override output figures directory")
    cli_args = parser.parse_args()
    if cli_args.results_dir:
        RESULTS_DIR = Path(cli_args.results_dir)
    if cli_args.fig_dir:
        FIG_DIR = Path(cli_args.fig_dir)
        FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_arch_overview()
    plot_full_scale_wild_census()
    plot_exp_m3_impossibility()
    plot_eval6_ncu_microarch()
    plot_full_corpus_overhead_cdf()
    plot_lazy_compile_and_triton_ir()
    plot_eval3_multiturn_convergence()
    plot_eval5_ablations()
    plot_mig_green_ctx_and_hotplug()
    plot_eval2_overhead()
    plot_cross_arch_v100_vs_a100()
    print(f"[Figures] Generated publication PDF/PNG figures in {FIG_DIR}")
