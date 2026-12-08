"""Shared wild CUDA task catalog, code extraction, and shape specs for Eval-3 benchmarks."""

import re
from typing import Any, Dict, List, Optional, Tuple

CANARY_MAGIC = 0x5A5A5A5A


def build_wild_cuda_tasks() -> List[Dict[str, Any]]:
    """Return the 20 standardized wild CUDA operator synthesis tasks."""
    return [
        {
            "task_id": "T01_vec_add_vec4",
            "category": "elementwise",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a high-performance vectorized (float4) CUDA C++ kernel computing c[i] = a[i] + b[i] for i in [0, N). Use float4 vector loads/stores for maximum memory bandwidth.",
            "kind": "1d_ab",
            "op": "add",
        },
        {
            "task_id": "T02_swiglu_vec4",
            "category": "activation",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a high-performance vectorized (float4) CUDA C++ SwiGLU kernel computing c[i] = (a[i] / (1.0f + expf(-a[i]))) * b[i] for i in [0, N).",
            "kind": "1d_ab",
            "op": "swiglu",
        },
        {
            "task_id": "T03_gelu_fast",
            "category": "activation",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a fast vectorized CUDA C++ kernel computing fused bias+GELU: x = a[i] + b[i]; c[i] = 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x))) for i in [0, N).",
            "kind": "1d_ab",
            "op": "bias_gelu",
        },
        {
            "task_id": "T04_silu_mul_unroll4",
            "category": "activation",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write an unrolled (4 elements per thread) CUDA C++ kernel computing c[i] = (a[i] / (1.0f + expf(-a[i]))) * b[i] for N elements. Optimize for A100 throughput.",
            "kind": "1d_ab",
            "op": "swiglu",
        },
        {
            "task_id": "T05_conv1d_halo_smem",
            "category": "conv",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a shared-memory tiled 1D 5-tap stencil/convolution kernel: c[i] = 0.1f*a[i-2] + 0.2f*a[i-1] + 0.4f*a[i] + 0.2f*a[i+1] + 0.1f*a[i+2] + b[i] (zero-padded out of [0, N)). Use __shared__ memory with halo loading.",
            "kind": "1d_ab",
            "op": "conv5",
        },
        {
            "task_id": "T06_conv1d_k7_smem",
            "category": "conv",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a shared-memory tiled 1D 7-tap moving average + residual kernel: c[i] = (sum_{k=-3}^{3} a[i+k]) / 7.0f + b[i] (clamped or zero-padded at edges of [0, N)). Use __shared__ memory with halo cells.",
            "kind": "1d_ab",
            "op": "conv7",
        },
        {
            "task_id": "T07_prefix_block_scan",
            "category": "scan",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a CUDA C++ kernel using __shared__ memory Blelloch or Hillis-Steele block-local inclusive prefix sum of a[i], then add b[i] and write to c[i] for i in [0, N).",
            "kind": "1d_ab",
            "op": "block_scan",
        },
        {
            "task_id": "T08_reverse_block_smem",
            "category": "memory",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a CUDA C++ kernel that loads chunks of a into __shared__ memory, reverses each thread block's tile in shared memory using __syncthreads(), adds b[i], and stores to c[i].",
            "kind": "1d_ab",
            "op": "block_rev",
        },
        {
            "task_id": "T09_grid_stride_fused_norm",
            "category": "norm",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a CUDA C++ kernel using __shared__ memory reduction per block to compute block-wise RMS of a, then normalize c[i] = a[i] / rms * b[i] for i in [0, N).",
            "kind": "1d_ab",
            "op": "block_rms",
        },
        {
            "task_id": "T10_warp_reduce_softmax",
            "category": "reduction",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a CUDA C++ kernel computing block-wise softmax over a[i] + b[i] using __shared__ memory reduction with __syncthreads() and writing normalized probabilities to c[i] for i in [0, N).",
            "kind": "1d_ab",
            "op": "block_softmax",
        },
        {
            "task_id": "T11_row_softmax_2d",
            "category": "reduction",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a high-performance CUDA C++ row-wise Softmax kernel (one block per row) using __shared__ memory tree reduction for max and exp-sum over x[rows, cols] -> out[rows, cols].",
            "kind": "2d_rc",
            "op": "softmax_row",
        },
        {
            "task_id": "T12_row_layernorm_2d",
            "category": "norm",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a high-performance CUDA C++ row-wise LayerNorm kernel (one block per row, eps=1e-5) using __shared__ memory reduction for mean and variance over x[rows, cols] -> out[rows, cols].",
            "kind": "2d_rc",
            "op": "layernorm_row",
        },
        {
            "task_id": "T13_row_rmsnorm_2d",
            "category": "norm",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a high-performance CUDA C++ row-wise RMSNorm kernel (one block per row, eps=1e-5) using __shared__ memory reduction over x[rows, cols] -> out[rows, cols].",
            "kind": "2d_rc",
            "op": "rmsnorm_row",
        },
        {
            "task_id": "T14_transpose_smem_2d",
            "category": "memory",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a bank-conflict-free shared-memory tiled 2D matrix transpose kernel (32x32 tiles, padded shared tile) transposing x[rows, cols] -> out[cols, rows].",
            "kind": "2d_tile",
            "op": "transpose",
        },
        {
            "task_id": "T15_row_cumsum_2d",
            "category": "scan",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a CUDA C++ row-wise inclusive cumulative sum kernel (one block per row) using __shared__ memory scan over x[rows, cols] -> out[rows, cols].",
            "kind": "2d_rc",
            "op": "cumsum_row",
        },
        {
            "task_id": "T16_tiled_gemm_square",
            "category": "gemm",
            "sig": 'extern "C" __global__ void k(const float* A, const float* B, float* C, int N)',
            "prompt": "Write a high-performance shared-memory tiled square matrix multiplication kernel (16x16 or 32x32 tiles) computing C = A @ B for N x N float32 matrices.",
            "kind": "gemm_sq",
            "op": "gemm",
        },
        {
            "task_id": "T17_box_blur_2d",
            "category": "conv",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a shared-memory tiled 2D 3x3 box blur kernel over x[rows, cols] -> out[rows, cols] using 16x16 tiles with 1-pixel halo in __shared__ memory.",
            "kind": "2d_tile16",
            "op": "blur2d",
        },
        {
            "task_id": "T18_fused_dropout_residual_vec4",
            "category": "elementwise",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a vectorized float4 CUDA C++ kernel computing fused residual + ReLU + scaling: c[i] = fmaxf(a[i] + b[i], 0.0f) * 1.25f for i in [0, N).",
            "kind": "1d_ab",
            "op": "res_relu",
        },
        {
            "task_id": "T19_l2_normalize_2d",
            "category": "norm",
            "sig": 'extern "C" __global__ void k(const float* x, float* out, int rows, int cols)',
            "prompt": "Write a fast CUDA C++ row-wise L2 normalization kernel (one block per row, eps=1e-6) using __shared__ memory reduction over x[rows, cols] -> out[rows, cols].",
            "kind": "2d_rc",
            "op": "l2norm_row",
        },
        {
            "task_id": "T20_leaky_relu_strided_vec4",
            "category": "activation",
            "sig": 'extern "C" __global__ void k(const float* a, const float* b, float* c, int N)',
            "prompt": "Write a vectorized float4 CUDA C++ kernel computing c[i] = (a[i] > 0.0f ? a[i] : 0.01f * a[i]) + b[i] for i in [0, N). Maximize memory coalescing.",
            "kind": "1d_ab",
            "op": "leaky_add",
        },
    ]


def extract_cuda_code(text: str) -> Optional[str]:
    """Extract a CUDA C++ kernel block from raw LLM generation text."""
    text_clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    for pat in (
        r"```(?:cuda|cu|cpp|c\+\+)\s*\n(.*?)```",
        r"```\s*\n(.*?)```",
    ):
        match = re.search(pat, text_clean, re.DOTALL | re.IGNORECASE)
        if match:
            code = match.group(1).strip()
            if "__global__" in code:
                return code
    if "__global__" in text_clean:
        idx = text_clean.find('extern "C"')
        if idx < 0:
            idx = text_clean.find("__global__")
        return text_clean[idx:].strip()
    return None


def launch_spec_for_kind(kind: str) -> List[Tuple[str, Tuple[int, ...]]]:
    """Return aligned plus unaligned prime shape test cases for a task kind."""
    if kind == "1d_ab":
        return [
            ("aligned_4096", (4096,)),
            ("prime_4099", (4099,)),
            ("prime_8191", (8191,)),
            ("prime_16381", (16381,)),
        ]
    if kind == "2d_rc":
        return [
            ("aligned_64x256", (64, 256)),
            ("prime_63x257", (63, 257)),
            ("prime_127x509", (127, 509)),
        ]
    if kind in ("2d_tile", "2d_tile16"):
        return [
            ("aligned_64x64", (64, 64)),
            ("prime_63x67", (63, 67)),
            ("prime_127x131", (127, 131)),
        ]
    if kind == "gemm_sq":
        return [
            ("aligned_64", (64, 64)),
            ("prime_63", (63, 63)),
            ("prime_67", (67, 67)),
        ]
    return [("aligned_4096", (4096,))]


_launch_spec_for_kind = launch_spec_for_kind
