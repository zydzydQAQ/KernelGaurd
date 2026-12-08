"""Tier 4 Benchmark: 30 Industrial Clean High-Performance Kernels (18 CUDA C++ + 12 Triton)."""

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import math
import torch


@dataclass
class CudaPerfKernel:
    name: str
    category: str
    cuda_src: str
    entry_name: str
    make_inputs: Callable[[str], Tuple[List[torch.Tensor], List[int], Tuple[int, int, int], Tuple[int, int, int], int]]
    # make_inputs(device) -> (read_only_inputs, write_output_shapes_elems, grid, block, smem_bytes) + extra scalar args via scalar_args
    scalar_args_fn: Callable[[], List]


def build_cuda_tier4_kernels() -> List[CudaPerfKernel]:
    N_LARGE = 4 * 1024 * 1024  # 4M floats = 16 MB (realistic A100 memory-bound workload)
    M, N, K = 1024, 1024, 1024
    ROWS, COLS = 4096, 1024
    SEQ, HEAD_DIM = 512, 64

    kernels: List[CudaPerfKernel] = []

    # 1. Vector Add (FP32)
    kernels.append(CudaPerfKernel(
        name="cuda_vec_add", category="elementwise",
        cuda_src=R"""
extern "C" __global__ void vec_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) c[idx] = a[idx] + b[idx];
}""",
        entry_name="vec_add",
        make_inputs=lambda d: ([torch.randn(N_LARGE, device=d), torch.randn(N_LARGE, device=d)], [(N_LARGE,)], ((N_LARGE + 255) // 256, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [N_LARGE],
    ))

    # 2. SAXPY
    kernels.append(CudaPerfKernel(
        name="cuda_saxpy", category="elementwise",
        cuda_src=R"""
extern "C" __global__ void saxpy(const float* __restrict__ x, const float* __restrict__ y, float* __restrict__ out, int N, float alpha) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = alpha * x[idx] + y[idx];
}""",
        entry_name="saxpy",
        make_inputs=lambda d: ([torch.randn(N_LARGE, device=d), torch.randn(N_LARGE, device=d)], [(N_LARGE,)], ((N_LARGE + 255) // 256, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [N_LARGE, ("f32", 2.5)],
    ))

    # 3. Fused Bias + GELU (tanh approx)
    kernels.append(CudaPerfKernel(
        name="cuda_fused_bias_gelu", category="activation",
        cuda_src=R"""
extern "C" __global__ void bias_gelu(const float* __restrict__ x, const float* __restrict__ bias, float* __restrict__ out, int N, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float v = x[idx] + bias[idx % cols];
        float c = 0.7978845608f * (v + 0.044715f * v * v * v);
        out[idx] = 0.5f * v * (1.0f + tanhf(c));
    }
}""",
        entry_name="bias_gelu",
        make_inputs=lambda d: ([torch.randn(N_LARGE, device=d), torch.randn(1024, device=d)], [(N_LARGE,)], ((N_LARGE + 255) // 256, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [N_LARGE, 1024],
    ))

    # 4. Fused SwiGLU
    kernels.append(CudaPerfKernel(
        name="cuda_fused_swiglu", category="activation",
        cuda_src=R"""
extern "C" __global__ void swiglu(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float g = gate[idx];
        float silu = g / (1.0f + expf(-g));
        out[idx] = silu * up[idx];
    }
}""",
        entry_name="swiglu",
        make_inputs=lambda d: ([torch.randn(N_LARGE, device=d), torch.randn(N_LARGE, device=d)], [(N_LARGE,)], ((N_LARGE + 255) // 256, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [N_LARGE],
    ))

    # 5. Vectorized Float4 SiLU * Mul
    kernels.append(CudaPerfKernel(
        name="cuda_vec4_silu_mul", category="activation",
        cuda_src=R"""
extern "C" __global__ void vec4_silu_mul(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ out, int N4) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N4) {
        float4 x = a[idx];
        float4 y = b[idx];
        float4 r;
        r.x = (x.x / (1.0f + expf(-x.x))) * y.x;
        r.y = (x.y / (1.0f + expf(-x.y))) * y.y;
        r.z = (x.z / (1.0f + expf(-x.z))) * y.z;
        r.w = (x.w / (1.0f + expf(-x.w))) * y.w;
        out[idx] = r;
    }
}""",
        entry_name="vec4_silu_mul",
        make_inputs=lambda d: ([torch.randn(N_LARGE, device=d), torch.randn(N_LARGE, device=d)], [(N_LARGE,)], ((N_LARGE // 4 + 255) // 256, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [N_LARGE // 4],
    ))

    # 6. RMSNorm (row-wise shared reduction)
    kernels.append(CudaPerfKernel(
        name="cuda_rmsnorm", category="norm",
        cuda_src=R"""
extern "C" __global__ void rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int rows, int cols) {
    __shared__ float ssum[256];
    int r = blockIdx.x;
    int t = threadIdx.x;
    if (r >= rows) return;
    float sum = 0.0f;
    for (int c = t; c < cols; c += blockDim.x) {
        float v = x[r * cols + c];
        sum += v * v;
    }
    ssum[t] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) ssum[t] += ssum[t + s];
        __syncthreads();
    }
    float inv = rsqrtf(ssum[0] / (float)cols + 1e-5f);
    for (int c = t; c < cols; c += blockDim.x) {
        out[r * cols + c] = x[r * cols + c] * inv * w[c];
    }
}""",
        entry_name="rmsnorm",
        make_inputs=lambda d: ([torch.randn(ROWS, COLS, device=d), torch.ones(COLS, device=d)], [(ROWS, COLS)], (ROWS, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [ROWS, COLS],
    ))

    # 7. LayerNorm (row-wise shared reduction)
    kernels.append(CudaPerfKernel(
        name="cuda_layernorm", category="norm",
        cuda_src=R"""
extern "C" __global__ void layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float* __restrict__ out, int rows, int cols) {
    __shared__ float s1[256];
    __shared__ float s2[256];
    int r = blockIdx.x;
    int t = threadIdx.x;
    if (r >= rows) return;
    float sum = 0.0f, sq = 0.0f;
    for (int c = t; c < cols; c += blockDim.x) {
        float v = x[r * cols + c];
        sum += v; sq += v * v;
    }
    s1[t] = sum; s2[t] = sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (t < s) { s1[t] += s1[t + s]; s2[t] += s2[t + s]; }
        __syncthreads();
    }
    float mean = s1[0] / (float)cols;
    float inv = rsqrtf(fmaxf(s2[0] / (float)cols - mean * mean, 0.0f) + 1e-5f);
    for (int c = t; c < cols; c += blockDim.x) {
        out[r * cols + c] = (x[r * cols + c] - mean) * inv * w[c] + b[c];
    }
}""",
        entry_name="layernorm",
        make_inputs=lambda d: ([torch.randn(ROWS, COLS, device=d), torch.ones(COLS, device=d), torch.zeros(COLS, device=d)], [(ROWS, COLS)], (ROWS, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [ROWS, COLS],
    ))

    # 8. Row Softmax (numerically stable 3-pass shared reduction)
    kernels.append(CudaPerfKernel(
        name="cuda_softmax_row", category="reduction",
        cuda_src=R"""
extern "C" __global__ void softmax_row(const float* __restrict__ x, float* __restrict__ out, int rows, int cols) {
    __shared__ float sm[256];
    int r = blockIdx.x;
    int t = threadIdx.x;
    if (r >= rows) return;
    float m = -1e30f;
    for (int c = t; c < cols; c += blockDim.x) m = fmaxf(m, x[r * cols + c]);
    sm[t] = m;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (t < s) sm[t] = fmaxf(sm[t], sm[t + s]); __syncthreads(); }
    float rmax = sm[0];
    __syncthreads();
    float sum = 0.0f;
    for (int c = t; c < cols; c += blockDim.x) sum += expf(x[r * cols + c] - rmax);
    sm[t] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) { if (t < s) sm[t] += sm[t + s]; __syncthreads(); }
    float inv = 1.0f / sm[0];
    for (int c = t; c < cols; c += blockDim.x) out[r * cols + c] = expf(x[r * cols + c] - rmax) * inv;
}""",
        entry_name="softmax_row",
        make_inputs=lambda d: ([torch.randn(ROWS, COLS, device=d)], [(ROWS, COLS)], (ROWS, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [ROWS, COLS],
    ))

    # 9. Rotary Position Embedding (RoPE)
    kernels.append(CudaPerfKernel(
        name="cuda_rope_2d", category="llm_op",
        cuda_src=R"""
extern "C" __global__ void rope_2d(const float* __restrict__ x, const float* __restrict__ cos_t, const float* __restrict__ sin_t, float* __restrict__ out, int total_pairs, int half_d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_pairs) {
        int d = idx % half_d;
        int base = (idx / half_d) * (half_d * 2) + d;
        float x0 = x[base];
        float x1 = x[base + half_d];
        float c = cos_t[d];
        float s = sin_t[d];
        out[base] = x0 * c - x1 * s;
        out[base + half_d] = x0 * s + x1 * c;
    }
}""",
        entry_name="rope_2d",
        make_inputs=lambda d: ([torch.randn(N_LARGE, device=d), torch.randn(64, device=d), torch.randn(64, device=d)], [(N_LARGE,)], ((N_LARGE // 2 + 255) // 256, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [N_LARGE // 2, 64],
    ))

    # 10. Tiled Shared-Memory GEMM (32x32)
    kernels.append(CudaPerfKernel(
        name="cuda_tiled_gemm_32x32", category="gemm",
        cuda_src=R"""
extern "C" __global__ __launch_bounds__(1024)
void tiled_gemm_32(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[32][33];
    __shared__ float Bs[32][33];
    int row = blockIdx.y * 32 + threadIdx.y;
    int col = blockIdx.x * 32 + threadIdx.x;
    float acc = 0.0f;
    for (int t = 0; t < K; t += 32) {
        As[threadIdx.y][threadIdx.x] = (row < M && (t + threadIdx.x) < K) ? A[row * K + t + threadIdx.x] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = ((t + threadIdx.y) < K && col < N) ? B[(t + threadIdx.y) * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) acc += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}""",
        entry_name="tiled_gemm_32",
        make_inputs=lambda d: ([torch.randn(M, K, device=d), torch.randn(K, N, device=d)], [(M, N)], (N // 32, M // 32, 1), (32, 32, 1), 0),
        scalar_args_fn=lambda: [M, N, K],
    ))

    # 11. Register-Blocked 2x2 Tiled GEMM (CUTLASS-style microkernel)
    kernels.append(CudaPerfKernel(
        name="cuda_reg_tiled_gemm_64x64", category="gemm",
        cuda_src=R"""
extern "C" __global__ __launch_bounds__(256)
void reg_gemm(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[32][17];
    __shared__ float Bs[16][33];
    int tx = threadIdx.x; // 0..15
    int ty = threadIdx.y; // 0..15
    int row0 = blockIdx.y * 32 + ty * 2;
    int col0 = blockIdx.x * 32 + tx * 2;
    float c00 = 0.f, c01 = 0.f, c10 = 0.f, c11 = 0.f;
    for (int t = 0; t < K; t += 16) {
        As[ty * 2][tx]     = A[row0 * K + t + tx];
        As[ty * 2 + 1][tx] = A[(row0 + 1) * K + t + tx];
        Bs[ty][tx * 2]     = B[(t + ty) * N + col0];
        Bs[ty][tx * 2 + 1] = B[(t + ty) * N + col0 + 1];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a0 = As[ty * 2][k], a1 = As[ty * 2 + 1][k];
            float b0 = Bs[k][tx * 2], b1 = Bs[k][tx * 2 + 1];
            c00 += a0 * b0; c01 += a0 * b1; c10 += a1 * b0; c11 += a1 * b1;
        }
        __syncthreads();
    }
    C[row0 * N + col0]           = c00;
    C[row0 * N + col0 + 1]       = c01;
    C[(row0 + 1) * N + col0]     = c10;
    C[(row0 + 1) * N + col0 + 1] = c11;
}""",
        entry_name="reg_gemm",
        make_inputs=lambda d: ([torch.randn(M, K, device=d), torch.randn(K, N, device=d)], [(M, N)], (N // 32, M // 32, 1), (16, 16, 1), 0),
        scalar_args_fn=lambda: [M, N, K],
    ))

    # 12. FlashAttention-2 Style Online-Softmax Tiled Attention
    kernels.append(CudaPerfKernel(
        name="cuda_flash_attn_tiled", category="attention",
        cuda_src=R"""
extern "C" __global__ __launch_bounds__(64)
void flash_attn_tiled(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V, float* __restrict__ O, int seq_len, int head_dim, float scale) {
    // 1 CTA per (batch*head, q_row), 64 threads = head_dim
    __shared__ float q_s[64];
    __shared__ float k_s[32][65];
    __shared__ float v_s[32][65];
    int bh = blockIdx.y;
    int q_idx = blockIdx.x;
    int d = threadIdx.x;
    int base = bh * seq_len * head_dim;
    q_s[d] = Q[base + q_idx * head_dim + d];
    __syncthreads();
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (int kv_start = 0; kv_start < seq_len; kv_start += 32) {
        for (int j = 0; j < 32; ++j) {
            k_s[j][d] = K[base + (kv_start + j) * head_dim + d];
            v_s[j][d] = V[base + (kv_start + j) * head_dim + d];
        }
        __syncthreads();
        for (int j = 0; j < 32; ++j) {
            float dot = 0.0f;
            #pragma unroll 8
            for (int kk = 0; kk < 64; ++kk) dot += q_s[kk] * k_s[j][kk];
            float s = dot * scale;
            float m_new = fmaxf(m_i, s);
            float alpha = expf(m_i - m_new);
            float p = expf(s - m_new);
            acc = acc * alpha + p * v_s[j][d];
            l_i = l_i * alpha + p;
            m_i = m_new;
        }
        __syncthreads();
    }
    O[base + q_idx * head_dim + d] = acc / l_i;
}""",
        entry_name="flash_attn_tiled",
        make_inputs=lambda d: ([torch.randn(8, SEQ, HEAD_DIM, device=d), torch.randn(8, SEQ, HEAD_DIM, device=d), torch.randn(8, SEQ, HEAD_DIM, device=d)], [(8, SEQ, HEAD_DIM)], (SEQ, 8, 1), (HEAD_DIM, 1, 1), 0),
        scalar_args_fn=lambda: [SEQ, HEAD_DIM, ("f32", 1.0 / math.sqrt(HEAD_DIM))],
    ))

    # 13. Shared-Memory Matrix Transpose (32x32 bank-conflict-free)
    kernels.append(CudaPerfKernel(
        name="cuda_transpose_shared", category="memory",
        cuda_src=R"""
extern "C" __global__ __launch_bounds__(256)
void transpose_32(const float* __restrict__ in, float* __restrict__ out, int M, int N) {
    __shared__ float tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8) {
        if (x < N && (y + j) < M) tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * N + x];
    }
    __syncthreads();
    x = blockIdx.y * 32 + threadIdx.x;
    y = blockIdx.x * 32 + threadIdx.y;
    for (int j = 0; j < 32; j += 8) {
        if (x < M && (y + j) < N) out[(y + j) * M + x] = tile[threadIdx.x][threadIdx.y + j];
    }
}""",
        entry_name="transpose_32",
        make_inputs=lambda d: ([torch.randn(2048, 2048, device=d)], [(2048, 2048)], (2048 // 32, 2048 // 32, 1), (32, 8, 1), 0),
        scalar_args_fn=lambda: [2048, 2048],
    ))

    # 14. Block-Level Parallel Reduction
    kernels.append(CudaPerfKernel(
        name="cuda_reduce_sum", category="reduction",
        cuda_src=R"""
extern "C" __global__ __launch_bounds__(256)
void reduce_sum(const float* __restrict__ x, float* __restrict__ out, int N) {
    __shared__ float s[256];
    int tid = threadIdx.x;
    int idx = blockIdx.x * 512 + tid;
    float v = (idx < N) ? x[idx] : 0.0f;
    if (idx + 256 < N) v += x[idx + 256];
    s[tid] = v;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s[tid] += s[tid + st];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}""",
        entry_name="reduce_sum",
        make_inputs=lambda d: ([torch.randn(N_LARGE, device=d)], [((N_LARGE + 511) // 512,)], ((N_LARGE + 511) // 512, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [N_LARGE],
    ))

    # 15. Shared-Memory 1D Convolution (Kernel Size 7)
    kernels.append(CudaPerfKernel(
        name="cuda_conv1d_k7", category="conv",
        cuda_src=R"""
extern "C" __global__ __launch_bounds__(256)
void conv1d_k7(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int N) {
    __shared__ float tile[262];
    int tid = threadIdx.x;
    int base = blockIdx.x * 256;
    int g = base + tid;
    tile[tid + 3] = (g < N) ? x[g] : 0.0f;
    if (tid < 3) {
        tile[tid] = (base - 3 + tid >= 0 && base - 3 + tid < N) ? x[base - 3 + tid] : 0.0f;
        tile[259 + tid] = (base + 256 + tid < N) ? x[base + 256 + tid] : 0.0f;
    }
    __syncthreads();
    if (g < N) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 7; ++k) acc += tile[tid + k] * w[k];
        out[g] = acc;
    }
}""",
        entry_name="conv1d_k7",
        make_inputs=lambda d: ([torch.randn(N_LARGE, device=d), torch.randn(7, device=d)], [(N_LARGE,)], ((N_LARGE + 255) // 256, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [N_LARGE],
    ))

    # 16. Gather / Embedding Lookup (Irregular Indirect Indexing — stresses dynamic SFI!)
    kernels.append(CudaPerfKernel(
        name="cuda_embedding_gather", category="indirect",
        cuda_src=R"""
extern "C" __global__ void emb_gather(const float* __restrict__ table, const int* __restrict__ ids, float* __restrict__ out, int num_ids, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_ids * dim;
    if (idx < total) {
        int row = ids[idx / dim];
        int col = idx % dim;
        out[idx] = table[row * dim + col];
    }
}""",
        entry_name="emb_gather",
        make_inputs=lambda d: ([torch.randn(16384, 256, device=d), torch.randint(0, 16384, (8192,), dtype=torch.int32, device=d)], [(8192, 256)], ((8192 * 256 + 255) // 256, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [8192, 256],
    ))

    # 17. Fused Residual + Dropout-Mask Scale
    kernels.append(CudaPerfKernel(
        name="cuda_fused_res_dropout", category="elementwise",
        cuda_src=R"""
extern "C" __global__ void res_drop(const float* __restrict__ x, const float* __restrict__ res, const float* __restrict__ mask, float* __restrict__ out, int N, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) out[idx] = res[idx] + x[idx] * mask[idx] * scale;
}""",
        entry_name="res_drop",
        make_inputs=lambda d: ([torch.randn(N_LARGE, device=d), torch.randn(N_LARGE, device=d), (torch.rand(N_LARGE, device=d) > 0.1).float()], [(N_LARGE,)], ((N_LARGE + 255) // 256, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [N_LARGE, ("f32", 1.0 / 0.9)],
    ))

    # 18. Fused AdamW Optimizer Step
    kernels.append(CudaPerfKernel(
        name="cuda_fused_adamw", category="optimizer",
        cuda_src=R"""
extern "C" __global__ void adamw_step(const float* __restrict__ grad, const float* __restrict__ m_in, const float* __restrict__ v_in, float* __restrict__ param, float* __restrict__ m_out, float* __restrict__ v_out, int N, float lr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float g = grad[idx];
        float m = 0.9f * m_in[idx] + 0.1f * g;
        float v = 0.999f * v_in[idx] + 0.001f * g * g;
        m_out[idx] = m;
        v_out[idx] = v;
        param[idx] = param[idx] * (1.0f - lr * 0.01f) - lr * m / (sqrtf(v) + 1e-8f);
    }
}""",
        entry_name="adamw_step",
        make_inputs=lambda d: ([torch.randn(N_LARGE // 2, device=d), torch.randn(N_LARGE // 2, device=d), torch.rand(N_LARGE // 2, device=d)], [(N_LARGE // 2,), (N_LARGE // 2,), (N_LARGE // 2,)], ((N_LARGE // 2 + 255) // 256, 1, 1), (256, 1, 1), 0),
        scalar_args_fn=lambda: [N_LARGE // 2, ("f32", 1e-3)],
    ))

    return kernels


def build_triton_tier4_kernels():
    """Returns 12 real-world Triton @triton.jit kernels + launch specs."""
    import triton
    import triton.language as tl

    @triton.jit
    def t_vec_add(a_ptr, b_ptr, c_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        tl.store(c_ptr + offs, tl.load(a_ptr + offs, mask=m) + tl.load(b_ptr + offs, mask=m), mask=m)

    @triton.jit
    def t_fused_softmax(x_ptr, out_ptr, stride_r, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < n_cols
        x = tl.load(x_ptr + row * stride_r + offs, mask=m, other=-float("inf"))
        x = x - tl.max(x, axis=0)
        ex = tl.exp(x)
        tl.store(out_ptr + row * stride_r + offs, ex / tl.sum(ex, axis=0), mask=m)

    @triton.jit
    def t_layernorm(x_ptr, w_ptr, b_ptr, out_ptr, stride_r, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < n_cols
        x = tl.load(x_ptr + row * stride_r + offs, mask=m, other=0.0)
        mean = tl.sum(x, axis=0) / n_cols
        xc = tl.where(m, x - mean, 0.0)
        var = tl.sum(xc * xc, axis=0) / n_cols
        rstd = tl.rsqrt(var + 1e-5)
        w = tl.load(w_ptr + offs, mask=m, other=1.0)
        b = tl.load(b_ptr + offs, mask=m, other=0.0)
        tl.store(out_ptr + row * stride_r + offs, xc * rstd * w + b, mask=m)

    @triton.jit
    def t_rmsnorm(x_ptr, w_ptr, out_ptr, stride_r, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < n_cols
        x = tl.load(x_ptr + row * stride_r + offs, mask=m, other=0.0)
        var = tl.sum(x * x, axis=0) / n_cols
        rstd = tl.rsqrt(var + 1e-5)
        w = tl.load(w_ptr + offs, mask=m, other=1.0)
        tl.store(out_ptr + row * stride_r + offs, x * rstd * w, mask=m)

    @triton.jit
    def t_matmul(a_ptr, b_ptr, c_ptr, M, N, K, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        rm = pid_m * BM + tl.arange(0, BM)
        rn = pid_n * BN + tl.arange(0, BN)
        rk = tl.arange(0, BK)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k in range(0, K, BK):
            a = tl.load(a_ptr + rm[:, None] * stride_am + (k + rk[None, :]) * stride_ak,
                        mask=(rm[:, None] < M) & ((k + rk[None, :]) < K), other=0.0)
            b = tl.load(b_ptr + (k + rk[:, None]) * stride_bk + rn[None, :] * stride_bn,
                        mask=((k + rk[:, None]) < K) & (rn[None, :] < N), other=0.0)
            acc += tl.dot(a, b)
        tl.store(c_ptr + rm[:, None] * stride_cm + rn[None, :] * stride_cn, acc,
                 mask=(rm[:, None] < M) & (rn[None, :] < N))

    @triton.jit
    def t_flash_attn(q_ptr, k_ptr, v_ptr, o_ptr, seq_len, scale,
                     BM: tl.constexpr, BN: tl.constexpr, D: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        base = pid_bh * seq_len * D
        rm = pid_m * BM + tl.arange(0, BM)
        rd = tl.arange(0, D)
        q = tl.load(q_ptr + base + rm[:, None] * D + rd[None, :], mask=rm[:, None] < seq_len, other=0.0)
        m_i = tl.full([BM], -float("inf"), dtype=tl.float32)
        l_i = tl.zeros([BM], dtype=tl.float32)
        acc = tl.zeros([BM, D], dtype=tl.float32)
        for start_n in range(0, seq_len, BN):
            rn = start_n + tl.arange(0, BN)
            k = tl.load(k_ptr + base + rn[:, None] * D + rd[None, :], mask=rn[:, None] < seq_len, other=0.0)
            v = tl.load(v_ptr + base + rn[:, None] * D + rd[None, :], mask=rn[:, None] < seq_len, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * scale
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            p = tl.exp(qk - m_ij[:, None])
            alpha = tl.exp(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_ij
        tl.store(o_ptr + base + rm[:, None] * D + rd[None, :], acc / l_i[:, None], mask=rm[:, None] < seq_len)

    @triton.jit
    def t_rope(x_ptr, cos_ptr, sin_ptr, out_ptr, n_pairs, half_d, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_pairs
        d = offs % half_d
        base = (offs // half_d) * (half_d * 2) + d
        x0 = tl.load(x_ptr + base, mask=m, other=0.0)
        x1 = tl.load(x_ptr + base + half_d, mask=m, other=0.0)
        c = tl.load(cos_ptr + d, mask=m, other=1.0)
        s = tl.load(sin_ptr + d, mask=m, other=0.0)
        tl.store(out_ptr + base, x0 * c - x1 * s, mask=m)
        tl.store(out_ptr + base + half_d, x0 * s + x1 * c, mask=m)

    @triton.jit
    def t_swiglu(g_ptr, u_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        g = tl.load(g_ptr + offs, mask=m, other=0.0)
        u = tl.load(u_ptr + offs, mask=m, other=0.0)
        tl.store(out_ptr + offs, g * tl.sigmoid(g) * u, mask=m)

    @triton.jit
    def t_gelu(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        out = 0.5 * x * (1.0 + tl.extra.cuda.libdevice.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
        tl.store(out_ptr + offs, out, mask=m)

    @triton.jit
    def t_cross_entropy(logits_ptr, targets_ptr, loss_ptr, stride_r, n_cols, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < n_cols
        x = tl.load(logits_ptr + row * stride_r + offs, mask=m, other=-float("inf"))
        mx = tl.max(x, axis=0)
        lse = mx + tl.log(tl.sum(tl.exp(x - mx), axis=0))
        tgt = tl.load(targets_ptr + row)
        tx = tl.load(logits_ptr + row * stride_r + tgt)
        tl.store(loss_ptr + row, lse - tx)

    @triton.jit
    def t_dropout(x_ptr, mask_ptr, out_ptr, n_elements, scale, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_elements
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        km = tl.load(mask_ptr + offs, mask=m, other=0.0)
        tl.store(out_ptr + offs, x * km * scale, mask=m)

    @triton.jit
    def t_moe_router(logits_ptr, probs_ptr, stride_r, n_experts, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        m = offs < n_experts
        x = tl.load(logits_ptr + row * stride_r + offs, mask=m, other=-float("inf"))
        mx = tl.max(x, axis=0)
        ex = tl.exp(x - mx)
        tl.store(probs_ptr + row * stride_r + offs, ex / tl.sum(ex, axis=0), mask=m)

    N_LARGE = 4 * 1024 * 1024
    return [
        ("triton_vec_add", "elementwise", t_vec_add,
         lambda arena: _triton_vec_add_spec(arena, N_LARGE)),
        ("triton_fused_softmax", "reduction", t_fused_softmax,
         lambda arena: _triton_row_op_spec(arena, 4096, 1024, 1024)),
        ("triton_layernorm", "norm", t_layernorm,
         lambda arena: _triton_ln_spec(arena, 4096, 1024, 1024)),
        ("triton_rmsnorm", "norm", t_rmsnorm,
         lambda arena: _triton_rms_spec(arena, 4096, 1024, 1024)),
        ("triton_matmul_tiled", "gemm", t_matmul,
         lambda arena: _triton_matmul_spec(arena, 1024, 1024, 1024)),
        ("triton_flash_attn", "attention", t_flash_attn,
         lambda arena: _triton_flash_spec(arena, 8, 512, 64)),
        ("triton_rope", "llm_op", t_rope,
         lambda arena: _triton_rope_spec(arena, N_LARGE, 64)),
        ("triton_swiglu", "activation", t_swiglu,
         lambda arena: _triton_vec_add_spec(arena, N_LARGE)),
        ("triton_gelu", "activation", t_gelu,
         lambda arena: _triton_unary_spec(arena, N_LARGE)),
        ("triton_cross_entropy", "loss", t_cross_entropy,
         lambda arena: _triton_ce_spec(arena, 4096, 1024)),
        ("triton_dropout", "elementwise", t_dropout,
         lambda arena: _triton_drop_spec(arena, N_LARGE)),
        ("triton_moe_router", "moe", t_moe_router,
         lambda arena: _triton_row_op_spec(arena, 16384, 64, 64)),
    ]


def _triton_vec_add_spec(arena, n):
    from kernelguard import _kernelguard_cpp as _cpp
    a = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "a")
    b = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "b")
    c = arena.empty((n,), torch.float32, _cpp.KG_PERM_RW, "c")
    return (a, b, c, n), ((n + 1023) // 1024,), {"BLOCK": 1024}


def _triton_unary_spec(arena, n):
    from kernelguard import _kernelguard_cpp as _cpp
    x = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "x")
    out = arena.empty((n,), torch.float32, _cpp.KG_PERM_RW, "out")
    return (x, out, n), ((n + 1023) // 1024,), {"BLOCK": 1024}


def _triton_row_op_spec(arena, rows, cols, blk):
    from kernelguard import _kernelguard_cpp as _cpp
    x = arena.from_tensor(torch.randn(rows, cols, device="cuda"), _cpp.KG_PERM_READ, "x")
    out = arena.empty((rows, cols), torch.float32, _cpp.KG_PERM_RW, "out")
    return (x, out, cols, cols), (rows,), {"BLOCK": blk}


def _triton_ln_spec(arena, rows, cols, blk):
    from kernelguard import _kernelguard_cpp as _cpp
    x = arena.from_tensor(torch.randn(rows, cols, device="cuda"), _cpp.KG_PERM_READ, "x")
    w = arena.from_tensor(torch.ones(cols, device="cuda"), _cpp.KG_PERM_READ, "w")
    b = arena.from_tensor(torch.zeros(cols, device="cuda"), _cpp.KG_PERM_READ, "b")
    out = arena.empty((rows, cols), torch.float32, _cpp.KG_PERM_RW, "out")
    return (x, w, b, out, cols, cols), (rows,), {"BLOCK": blk}


def _triton_rms_spec(arena, rows, cols, blk):
    from kernelguard import _kernelguard_cpp as _cpp
    x = arena.from_tensor(torch.randn(rows, cols, device="cuda"), _cpp.KG_PERM_READ, "x")
    w = arena.from_tensor(torch.ones(cols, device="cuda"), _cpp.KG_PERM_READ, "w")
    out = arena.empty((rows, cols), torch.float32, _cpp.KG_PERM_RW, "out")
    return (x, w, out, cols, cols), (rows,), {"BLOCK": blk}


def _triton_matmul_spec(arena, M, N, K):
    from kernelguard import _kernelguard_cpp as _cpp
    a = arena.from_tensor(torch.randn(M, K, dtype=torch.float16, device="cuda"), _cpp.KG_PERM_READ, "a")
    b = arena.from_tensor(torch.randn(K, N, dtype=torch.float16, device="cuda"), _cpp.KG_PERM_READ, "b")
    c = arena.empty((M, N), torch.float32, _cpp.KG_PERM_RW, "c")
    return (a, b, c, M, N, K, K, 1, N, 1, N, 1), (M // 64, N // 64), {"BM": 64, "BN": 64, "BK": 32}


def _triton_flash_spec(arena, bh, seq, d):
    from kernelguard import _kernelguard_cpp as _cpp
    q = arena.from_tensor(torch.randn(bh, seq, d, dtype=torch.float16, device="cuda"), _cpp.KG_PERM_READ, "q")
    k = arena.from_tensor(torch.randn(bh, seq, d, dtype=torch.float16, device="cuda"), _cpp.KG_PERM_READ, "k")
    v = arena.from_tensor(torch.randn(bh, seq, d, dtype=torch.float16, device="cuda"), _cpp.KG_PERM_READ, "v")
    o = arena.empty((bh, seq, d), torch.float32, _cpp.KG_PERM_RW, "o")
    return (q, k, v, o, seq, 1.0 / math.sqrt(d)), (seq // 32, bh), {"BM": 32, "BN": 32, "D": d}


def _triton_rope_spec(arena, n, half_d):
    from kernelguard import _kernelguard_cpp as _cpp
    x = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "x")
    c = arena.from_tensor(torch.randn(half_d, device="cuda"), _cpp.KG_PERM_READ, "cos")
    s = arena.from_tensor(torch.randn(half_d, device="cuda"), _cpp.KG_PERM_READ, "sin")
    out = arena.empty((n,), torch.float32, _cpp.KG_PERM_RW, "out")
    return (x, c, s, out, n // 2, half_d), ((n // 2 + 1023) // 1024,), {"BLOCK": 1024}


def _triton_ce_spec(arena, rows, cols):
    from kernelguard import _kernelguard_cpp as _cpp
    x = arena.from_tensor(torch.randn(rows, cols, device="cuda"), _cpp.KG_PERM_READ, "logits")
    t = arena.from_tensor(torch.randint(0, cols, (rows,), dtype=torch.int32, device="cuda"), _cpp.KG_PERM_READ, "tgt")
    out = arena.empty((rows,), torch.float32, _cpp.KG_PERM_RW, "loss")
    return (x, t, out, cols, cols), (rows,), {"BLOCK": 1024}


def _triton_drop_spec(arena, n):
    from kernelguard import _kernelguard_cpp as _cpp
    x = arena.from_tensor(torch.randn(n, device="cuda"), _cpp.KG_PERM_READ, "x")
    km = arena.from_tensor((torch.rand(n, device="cuda") > 0.1).float(), _cpp.KG_PERM_READ, "mask")
    out = arena.empty((n,), torch.float32, _cpp.KG_PERM_RW, "out")
    return (x, km, out, n, 1.0 / 0.9), ((n + 1023) // 1024,), {"BLOCK": 1024}
