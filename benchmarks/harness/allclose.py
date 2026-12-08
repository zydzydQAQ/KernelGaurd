"""Unified memory-safe nested & chunked tensor `allclose` helper for KernelGuard benchmarks."""

from typing import Any

import torch

DEFAULT_CHUNK_ELEMS: int = 16_777_216  # 16M elements (~64 MiB FP32 scratch)


def _compare_tensor_pair(
    ref: torch.Tensor,
    cand: torch.Tensor,
    *,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    chunk_elems: int = DEFAULT_CHUNK_ELEMS,
    allow_matching_nonfinite: bool = False,
) -> bool:
    if ref.shape != cand.shape:
        return False
    n_el = cand.numel()
    if n_el == 0:
        return True

    is_fp = ref.is_floating_point() or cand.is_floating_point()
    rf = ref.reshape(-1)
    cf = cand.reshape(-1)
    target_dev = cand.device
    step = max(1, int(chunk_elems))

    for start in range(0, n_el, step):
        end = min(n_el, start + step)
        cs = cf[start:end]
        rs = rf[start:end]
        if rs.device != target_dev:
            rs = rs.to(target_dev)

        if not is_fp:
            if not bool(torch.equal(cs, rs)):
                return False
            continue

        cs_f = cs if cs.dtype == torch.float32 else cs.float()
        rs_f = rs if rs.dtype == torch.float32 else rs.float()
        cand_finite = bool(torch.isfinite(cs_f).all().item())
        if not allow_matching_nonfinite:
            if not cand_finite:
                return False
            if not bool(torch.allclose(cs_f, rs_f, atol=atol, rtol=rtol)):
                return False
            continue

        ref_finite = bool(torch.isfinite(rs_f).all().item())
        if not cand_finite or not ref_finite:
            if not (torch.equal(rs_f.isnan(), cs_f.isnan()) and torch.equal(rs_f.isinf(), cs_f.isinf())):
                return False
            if not bool(torch.allclose(cs_f, rs_f, atol=atol, rtol=rtol, equal_nan=True)):
                return False
        elif not bool(torch.allclose(cs_f, rs_f, atol=atol, rtol=rtol)):
            return False
    return True


def nested_allclose(
    ref: Any,
    cand: Any,
    *,
    atol: float = 1e-2,
    rtol: float = 1e-2,
    chunk_elems: int = DEFAULT_CHUNK_ELEMS,
    allow_matching_nonfinite: bool = False,
    require_tensor: bool = False,
) -> bool:
    """Recursively compare tensors / dicts / lists / tuples with chunked low-peak GPU memory usage.

    Handles cross-device (CPU-offloaded reference vs GPU candidate) tensors safely without
    allocating multi-GiB temporaries on large KernelBench outputs.
    """
    if isinstance(ref, torch.Tensor) and isinstance(cand, torch.Tensor):
        return _compare_tensor_pair(
            ref,
            cand,
            atol=atol,
            rtol=rtol,
            chunk_elems=chunk_elems,
            allow_matching_nonfinite=allow_matching_nonfinite,
        )
    if require_tensor:
        return False
    if isinstance(ref, dict) and isinstance(cand, dict):
        if set(ref.keys()) != set(cand.keys()):
            return False
        return all(
            nested_allclose(
                ref[k],
                cand[k],
                atol=atol,
                rtol=rtol,
                chunk_elems=chunk_elems,
                allow_matching_nonfinite=allow_matching_nonfinite,
            )
            for k in ref
        )
    if isinstance(ref, (tuple, list)) and isinstance(cand, (tuple, list)):
        if len(ref) != len(cand):
            return False
        return all(
            nested_allclose(
                x,
                y,
                atol=atol,
                rtol=rtol,
                chunk_elems=chunk_elems,
                allow_matching_nonfinite=allow_matching_nonfinite,
            )
            for x, y in zip(ref, cand)
        )
    return True
