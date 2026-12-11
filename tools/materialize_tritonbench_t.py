#!/usr/bin/env python3
"""Materialize executable held-out TritonBench-T scripts (ADR-0005 O2).

``third_party/TritonBench/data/TritonBench_T_v1/*.py`` contains PyTorch
reference implementations plus ``def test_*`` harnesses, NOT Triton kernels.
This script deterministically pairs the upstream LLM-generated Triton
implementations in ``LLM_generated/Bench_T_general_purpose/`` (four frontier
models never used during KernelGuard development: o1, claude-3.5-sonnet,
DeepSeek-R1, gpt-4o) with the corresponding ``TritonBench_T_v1`` test
harnesses, producing standalone ``.py`` files consumable by
``benchmarks/eval/eval_full_corpus_overhead_cdf.py``.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_MODELS: Tuple[Tuple[str, str], ...] = (
    ("o1", "output_o1-2024-12-17.jsonl"),
    ("claude35_sonnet", "output_claude-3-5-sonnet-20240620.jsonl"),
    ("deepseek_r1", "output_DeepSeek-R1.jsonl"),
    ("gpt4o", "output_gpt-4o.jsonl"),
)


def _extract_code(raw: str) -> str:
    code = (raw or "").strip()
    if "```" in code:
        blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", code, re.S)
        if blocks:
            code = max(blocks, key=len).strip()
    # Strip occasional template artifact seen in upstream claude-3.5 output
    if code.startswith("{{ code }}"):
        code = code[len("{{ code }}") :].lstrip()
    return code


def _load_test_tail(t_file: Path) -> str:
    raw = t_file.read_text(encoding="utf-8", errors="ignore")
    parts = re.split(r"(?m)^#{50,}\s*$", raw, maxsplit=1)
    if len(parts) != 2 or "def test_" not in parts[1]:
        raise ValueError(f"Unexpected TritonBench_T_v1 layout in {t_file}")
    # Strip top-level ``test_results = test_*()`` so worker_cli exec() defines
    # functions without double-executing before entering ModelNewSandboxSession.
    tail = re.sub(r"(?m)^\s*test_results\s*=\s*test_\w+\(\)\s*$", "", parts[1])
    return tail.strip()


def _match_task_file(instruction: str, meta: List[Dict[str, str]]) -> str:
    norm_inst = instruction.replace("\n", "")
    matches = [
        item["file"]
        for item in meta
        if item.get("description") and item["description"].replace("\n", "") in norm_inst
    ]
    if len(matches) == 1:
        return matches[0]
    # Fallback: 40-char prefix match if minor formatting differs
    matches = [
        item["file"]
        for item in meta
        if item.get("description") and item["description"][:40].replace("\n", "") in norm_inst
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected 1 TritonBench_T_v1 match, got {len(matches)}: {matches}")
    return matches[0]


def materialize(tb_root: Path, out_dir: Path, models: Tuple[Tuple[str, str], ...] = DEFAULT_MODELS) -> Dict[str, object]:
    meta_path = tb_root / "data" / "TritonBench_T_v1.jsonl"
    t_dir = tb_root / "data" / "TritonBench_T_v1"
    gen_dir = tb_root / "LLM_generated" / "Bench_T_general_purpose"

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tails: Dict[str, str] = {}
    for item in meta:
        fname = item["file"]
        tails[fname] = _load_test_tail(t_dir / fname)

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.py"):
        old.unlink()

    per_model_stats: Dict[str, Dict[str, int]] = {}
    total_written = 0

    for tag, jsonl_name in models:
        src_path = gen_dir / jsonl_name
        rows = [json.loads(line) for line in src_path.open(encoding="utf-8") if line.strip()]
        stats = {"rows": len(rows), "written": 0, "skip_no_triton_jit": 0, "skip_syntax_error": 0}
        for row in rows:
            t_fname = _match_task_file(row["instruction"], meta)
            code = _extract_code(row.get("predict", ""))
            if "triton.jit" not in code:
                stats["skip_no_triton_jit"] += 1
                continue
            combined = (
                f"# Held-out TritonBench-T script (model={tag}, task={t_fname})\n"
                f"{code}\n\n"
                f"{'#' * 80}\n\n"
                f"{tails[t_fname]}\n"
            )
            try:
                ast.parse(combined)
            except SyntaxError:
                stats["skip_syntax_error"] += 1
                continue
            out_file = out_dir / f"{tag}__{Path(t_fname).stem}.py"
            out_file.write_text(combined, encoding="utf-8")
            stats["written"] += 1
            total_written += 1
        per_model_stats[tag] = stats

    manifest = {
        "protocol": "ADR-0005 O2 held-out TritonBench-T materialization",
        "tb_root": str(tb_root),
        "out_dir": str(out_dir),
        "models": [{"tag": tag, "source": fname} for tag, fname in models],
        "task_count": len(meta),
        "total_written": total_written,
        "per_model": per_model_stats,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize held-out TritonBench-T scripts for KernelGuard CDF.")
    parser.add_argument(
        "--tb-root",
        default="/workspace/KernelGuard/third_party/TritonBench",
        help="Path to third_party/TritonBench",
    )
    parser.add_argument(
        "--out-dir",
        default="/workspace/KernelGuard/results/heldout/tritonbench_t_scripts",
        help="Directory to write materialized .py scripts and manifest.json",
    )
    args = parser.parse_args()
    manifest = materialize(Path(args.tb_root), Path(args.out_dir))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
