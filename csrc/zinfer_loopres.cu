// zinfer_loopres.cu — Fused FP32 CUDA kernels for Superblock LoopRes (Sabi-Noema-1.5 / arXiv:2611.31094)
// adapted to Qwen4 4-stream hyper-connections (`[T, hc, D]`, per-stream RMSNorm, multi-head depth attention).

#include "zinfer_kernels.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float sm[kThreads / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float out = (threadIdx.x < (kThreads / 32)) ? sm[threadIdx.x] : 0.0f;
    if (warp == 0) {
        out = warp_sum(out);
        if (lane == 0) sm[0] = out;
    }
    __syncthreads();
    return sm[0];
}

// Per-stream Gemma-style RMSNorm: x[row, d] * rsqrt(mean(x^2) + eps) * scale[c, d]
// where `scale` already stores (1.0f + weight).
__global__ void loopres_rmsnorm_per_stream_kernel(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ out,
    int hc,
    int D,
    float eps
) {
    const int row = blockIdx.x;
    const int c = row % hc;
    const float* xr = x + (size_t)row * D;
    const float* sc = scale + (size_t)c * D;
    float* yr = out + (size_t)row * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float v = xr[d];
        sq += v * v;
    }
    const float rms_inv = rsqrtf(block_sum(sq) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += kThreads) {
        yr[d] = xr[d] * rms_inv * sc[d];
    }
}

__global__ void loopres_silu_inplace_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = v / (1.0f + expf(-v));
    }
}

__global__ void loopres_add_bias_row_kernel(
    float* __restrict__ q,
    const float* __restrict__ bias,
    int T,
    int D_res
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * D_res;
    if (idx < total) {
        q[idx] += bias[idx % D_res];
    }
}

// Online-softmax multi-head depth attention over K pre-allocated bank tensors.
// Grid: (T, H), Block: 256 threads. Supports any d_h >= 1 (fast single-register path for d_h <= 256).
__global__ void loopres_depth_attn_kernel(
    const float* __restrict__ q,              // [T, H, d_h]
    const float* const* __restrict__ v_ptrs,  // [K] pointers to [T, H, d_h]
    const float* const* __restrict__ vn_ptrs, // [K] pointers to [T, H, d_h] (pre-normed)
    const float* __restrict__ k_loop_g,       // [K, H, d_h]
    const float* __restrict__ rel_bias_g,     // [H, K]
    float* __restrict__ out,                  // [T, H, d_h]
    int K,
    int H,
    int d_h,
    float scale
) {
    const int pid_t = blockIdx.x;
    const int pid_h = blockIdx.y;
    const size_t th_off = ((size_t)pid_t * H + pid_h) * d_h;

    if (d_h <= kThreads) {
        const int d = threadIdx.x;
        const bool active = d < d_h;
        const float qv = active ? q[th_off + d] : 0.0f;

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float acc = 0.0f;

        for (int j = 0; j < K; ++j) {
            const float vn = active ? vn_ptrs[j][th_off + d] : 0.0f;
            const float kl = active ? k_loop_g[((size_t)j * H + pid_h) * d_h + d] : 0.0f;
            const float dot = block_sum(qv * (vn + kl));
            const float logit = dot * scale + rel_bias_g[(size_t)pid_h * K + j];

            const float m_new = fmaxf(m_i, logit);
            const float alpha_prev = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
            const float p_j = expf(logit - m_new);
            l_i = l_i * alpha_prev + p_j;

            const float vv = active ? v_ptrs[j][th_off + d] : 0.0f;
            acc = acc * alpha_prev + p_j * vv;
            m_i = m_new;
        }
        if (active) {
            out[th_off + d] = acc / l_i;
        }
        return;
    }

    // Generic path for d_h > 256: two-pass softmax over K (K <= 32).
    __shared__ float probs[64];
    float m_i = -INFINITY;
    for (int j = 0; j < K; ++j) {
        float partial = 0.0f;
        const float* vnj = vn_ptrs[j] + th_off;
        const float* klj = k_loop_g + ((size_t)j * H + pid_h) * d_h;
        const float* qj = q + th_off;
        for (int d = threadIdx.x; d < d_h; d += kThreads) {
            partial += qj[d] * (vnj[d] + klj[d]);
        }
        const float dot = block_sum(partial);
        const float logit = dot * scale + rel_bias_g[(size_t)pid_h * K + j];
        if (threadIdx.x == 0) probs[j] = logit;
        m_i = fmaxf(m_i, logit);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float l_i = 0.0f;
        for (int j = 0; j < K; ++j) {
            probs[j] = expf(probs[j] - m_i);
            l_i += probs[j];
        }
        const float inv = 1.0f / l_i;
        for (int j = 0; j < K; ++j) probs[j] *= inv;
    }
    __syncthreads();
    for (int d = threadIdx.x; d < d_h; d += kThreads) {
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            acc += probs[j] * v_ptrs[j][th_off + d];
        }
        out[th_off + d] = acc;
    }
}

} // namespace

int zf_loopres_rmsnorm_per_stream(
    const float* x,
    const float* scale,
    float* out,
    int T,
    int hc,
    int D,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0 || hc <= 0 || D <= 0) return 0;
    loopres_rmsnorm_per_stream_kernel<<<(unsigned)(T * hc), kThreads, 0, stream>>>(x, scale, out, hc, D, eps);
    return (int)cudaGetLastError();
}

int zf_loopres_silu_inplace(float* x, int64_t n, cudaStream_t stream) {
    if (n <= 0) return 0;
    const unsigned grid = (unsigned)((n + kThreads - 1) / kThreads);
    loopres_silu_inplace_kernel<<<grid, kThreads, 0, stream>>>(x, n);
    return (int)cudaGetLastError();
}

int zf_loopres_add_bias_row(float* q, const float* bias, int T, int D_res, cudaStream_t stream) {
    const int64_t total = (int64_t)T * D_res;
    if (total <= 0) return 0;
    const unsigned grid = (unsigned)((total + kThreads - 1) / kThreads);
    loopres_add_bias_row_kernel<<<grid, kThreads, 0, stream>>>(q, bias, T, D_res);
    return (int)cudaGetLastError();
}

int zf_loopres_depth_attn(
    const float* q,
    const float* const* v_ptrs,
    const float* const* vn_ptrs,
    const float* k_loop_g,
    const float* rel_bias_g,
    float* out,
    int T,
    int K,
    int H,
    int d_h,
    float scale,
    cudaStream_t stream
) {
    if (T <= 0 || K <= 0 || H <= 0 || d_h <= 0) return 0;
    if (K > 64) return (int)cudaErrorInvalidValue;
    dim3 grid((unsigned)T, (unsigned)H);
    loopres_depth_attn_kernel<<<grid, kThreads, 0, stream>>>(
        q, v_ptrs, vn_ptrs, k_loop_g, rel_bias_g, out, K, H, d_h, scale
    );
    return (int)cudaGetLastError();
}

// Mission #13 (`GDHCLoopBridge`, arXiv:2612.29156, ICLR 2027):
// Optional Decay + Rank-1 Write-Aligned Erase across the 4-stream hyper-connection residual
// at the LoopRes-v2 loop-entry boundary:
//   H'[t, c, d] = alpha_r[c] * H[t, c, d] - beta_r * k_hat[c] * sum_j (k_hat[j] * H[t, j, d])
// Operates strictly on transient residual activation `res [T, hc, D]`; NEVER mutates frozen mHC weights.
static __global__ void loopres_gdhc_bridge_kernel(
    float* __restrict__ res,
    const float* __restrict__ alpha_r,
    const float* __restrict__ k_hat_r,
    float beta_r,
    int T,
    int hc,
    int D
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    const int t = (int)(idx / D);
    const int d = (int)(idx % D);

    float h_vals[16];
    float proj = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float hv = res[((size_t)t * (size_t)hc + (size_t)c) * (size_t)D + (size_t)d];
        h_vals[c] = hv;
        proj += k_hat_r[c] * hv;
    }
    const float erase_scale = beta_r * proj;
    for (int c = 0; c < hc; ++c) {
        res[((size_t)t * (size_t)hc + (size_t)c) * (size_t)D + (size_t)d] =
            alpha_r[c] * h_vals[c] - erase_scale * k_hat_r[c];
    }
}

int zf_loopres_gdhc_bridge_f32(
    float* res,
    const float* alpha_r,
    const float* k_hat_r,
    float beta_r,
    int T,
    int hc,
    int D,
    cudaStream_t stream
) {
    if (T <= 0 || hc <= 0 || D <= 0) return 0;
    if (hc > 16) return (int)cudaErrorInvalidValue;
    const int64_t total = (int64_t)T * D;
    const unsigned grid = (unsigned)((total + kThreads - 1) / kThreads);
    loopres_gdhc_bridge_kernel<<<grid, kThreads, 0, stream>>>(res, alpha_r, k_hat_r, beta_r, T, hc, D);
    return (int)cudaGetLastError();
}

// ======================================================================================
// Mission #15: LoopRes-v2 AdaptiveDepthGate + Zero-Init Exit Blend (exact parity with
// `hua35b/scripts/v2_loopres/loopres_v2_module.py`)
// ======================================================================================

// Per-stream RMS of (h_cur - h_pre): out[t, c] = sqrt(mean_d((h_cur - h_pre)^2) + eps).
static __global__ void loopres_delta_rms_kernel(
    const float* __restrict__ h_pre,
    const float* __restrict__ h_cur,
    float* __restrict__ out_delta_rms,
    int D,
    float eps
) {
    const int row = blockIdx.x; // t * hc + c
    const float* pr = h_pre + (size_t)row * (size_t)D;
    const float* cr = h_cur + (size_t)row * (size_t)D;
    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float diff = cr[d] - pr[d];
        sq += diff * diff;
    }
    const float sum_sq = block_sum(sq);
    if (threadIdx.x == 0) {
        out_delta_rms[row] = sqrtf(sum_sq / (float)D + eps);
    }
}

int zf_loopres_delta_rms_f32(
    const float* h_pre,
    const float* h_cur,
    float* out_delta_rms,
    int T,
    int hc,
    int D,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0 || hc <= 0 || D <= 0) return 0;
    loopres_delta_rms_kernel<<<(unsigned)(T * hc), kThreads, 0, stream>>>(
        h_pre, h_cur, out_delta_rms, D, eps
    );
    return (int)cudaGetLastError();
}

// g[t] = sigmoid(logits[t] + b2); when hard_gating != 0, g[t] = (g[t] >= tau) ? 1.0f : 0.0f.
static __global__ void loopres_depth_gate_sigmoid_kernel(
    const float* __restrict__ logits,
    float b2,
    float tau,
    int hard_gating,
    float* __restrict__ g_out,
    int T
) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const float g = 1.0f / (1.0f + expf(-(logits[t] + b2)));
    g_out[t] = (hard_gating != 0) ? ((g >= tau) ? 1.0f : 0.0f) : g;
}

int zf_loopres_depth_gate_sigmoid_f32(
    const float* logits,
    float b2,
    float tau,
    int hard_gating,
    float* g_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return 0;
    const unsigned grid = (unsigned)((T + kThreads - 1) / kThreads);
    loopres_depth_gate_sigmoid_kernel<<<grid, kThreads, 0, stream>>>(
        logits, b2, tau, hard_gating, g_out, T
    );
    return (int)cudaGetLastError();
}

// Exact zero-init exit blend:
//   out[t, d] = h_prev_out[t, d] + g_depth[t] * tanh_exit_alpha[d] * (h_route[t, d] - h_prev_out[t, d])
// Safe in-place when `out == h_route` or `out == h_prev_out`.
static __global__ void loopres_exit_blend_kernel(
    const float* __restrict__ h_prev_out,
    const float* __restrict__ h_route,
    const float* __restrict__ g_depth,
    const float* __restrict__ tanh_exit_alpha,
    float* __restrict__ out,
    int T,
    int D_res
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * (int64_t)D_res;
    if (idx >= total) return;
    const int t = (int)(idx / D_res);
    const int d = (int)(idx % D_res);
    const float prev = h_prev_out[idx];
    const float route = h_route[idx];
    const float coeff = g_depth[t] * tanh_exit_alpha[d];
    out[idx] = fmaf(coeff, route - prev, prev);
}

int zf_loopres_exit_blend_f32(
    const float* h_prev_out,
    const float* h_route,
    const float* g_depth,
    const float* tanh_exit_alpha,
    float* out,
    int T,
    int D_res,
    cudaStream_t stream
) {
    const int64_t total = (int64_t)T * (int64_t)D_res;
    if (total <= 0) return 0;
    const unsigned grid = (unsigned)((total + kThreads - 1) / kThreads);
    loopres_exit_blend_kernel<<<grid, kThreads, 0, stream>>>(
        h_prev_out, h_route, g_depth, tanh_exit_alpha, out, T, D_res
    );
    return (int)cudaGetLastError();
}

// ======================================================================================
// Mission #16: Fused LoopRes bias+SiLU & Fused FP32-in / BF16-weight DoRA Decode Kernels
// ======================================================================================

static __global__ void loopres_add_bias_silu_kernel(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int T,
    int D
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * (int64_t)D;
    if (idx >= total) return;
    const float v = x[idx] + bias[(int)(idx % D)];
    x[idx] = v / (1.0f + expf(-v));
}

int zf_loopres_add_bias_silu_inplace(
    float* x,
    const float* bias,
    int T,
    int D,
    cudaStream_t stream
) {
    const int64_t total = (int64_t)T * (int64_t)D;
    if (total <= 0) return 0;
    const unsigned grid = (unsigned)((total + kThreads - 1) / kThreads);
    loopres_add_bias_silu_kernel<<<grid, kThreads, 0, stream>>>(x, bias, T, D);
    return (int)cudaGetLastError();
}

// Stage 1 fused DoRA down-projection: out_f32[row, r] = sum_c x[row, c] * bf16(A[r, c]).
// 1 warp per rank row (4 warps/CTA = 128 threads), 128-bit coalesced uint4 + float4 loads.
// Eliminates x_f32->x_bf16 conversion AND tiny cuBLAS launch overhead for decode/spec batches (m <= 16).
static __global__ void dora_down_f32_bf16_vec8_kernel(
    const float* __restrict__ x,
    int ldx,
    const uint16_t* __restrict__ a_bf16,
    int m,
    int rank,
    int in_dim,
    float* __restrict__ out_f32
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (int)blockIdx.x * 4 + warp_in_cta;
    const int row = (int)blockIdx.y;
    if (r >= rank || row >= m) return;

    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)row * (size_t)ldx);
    const uint4* a8 = reinterpret_cast<const uint4*>(a_bf16 + (size_t)r * (size_t)in_dim);
    const int n8 = in_dim >> 3;
    float acc = 0.0f;
    for (int g = lane; g < n8; g += 32) {
        const uint4 aq = a8[g];
        const float4 xl = x4[2 * g];
        const float4 xh = x4[2 * g + 1];
        const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&aq.x);
        const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&aq.y);
        const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&aq.z);
        const __nv_bfloat162 a3 = *reinterpret_cast<const __nv_bfloat162*>(&aq.w);
        acc = fmaf(xl.x, __bfloat162float(a0.x), acc);
        acc = fmaf(xl.y, __bfloat162float(a0.y), acc);
        acc = fmaf(xl.z, __bfloat162float(a1.x), acc);
        acc = fmaf(xl.w, __bfloat162float(a1.y), acc);
        acc = fmaf(xh.x, __bfloat162float(a2.x), acc);
        acc = fmaf(xh.y, __bfloat162float(a2.y), acc);
        acc = fmaf(xh.z, __bfloat162float(a3.x), acc);
        acc = fmaf(xh.w, __bfloat162float(a3.y), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out_f32[(size_t)row * (size_t)rank + (size_t)r] = acc;
    }
}

static __global__ void dora_down_f32_bf16_scalar_kernel(
    const float* __restrict__ x,
    int ldx,
    const uint16_t* __restrict__ a_bf16,
    int m,
    int rank,
    int in_dim,
    float* __restrict__ out_f32
) {
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (int)blockIdx.x * 4 + warp_in_cta;
    const int row = (int)blockIdx.y;
    if (r >= rank || row >= m) return;

    const float* xr = x + (size_t)row * (size_t)ldx;
    const uint16_t* ar = a_bf16 + (size_t)r * (size_t)in_dim;
    float acc = 0.0f;
    for (int c = lane; c < in_dim; c += 32) {
        const float av = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&ar[c]));
        acc = fmaf(xr[c], av, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out_f32[(size_t)row * (size_t)rank + (size_t)r] = acc;
    }
}

int zf_dora_down_f32_bf16(
    const float* x,
    int ldx,
    const uint16_t* a_bf16,
    int m,
    int rank,
    int in_dim,
    float* out_f32,
    cudaStream_t stream
) {
    if (m <= 0 || rank <= 0 || in_dim <= 0) return 0;
    const dim3 grid((unsigned)((rank + 3) / 4), (unsigned)m);
    const bool aligned = ((in_dim & 7) == 0) && ((ldx & 3) == 0)
        && (((uintptr_t)x & 15u) == 0) && (((uintptr_t)a_bf16 & 15u) == 0);
    if (aligned) {
        dora_down_f32_bf16_vec8_kernel<<<grid, 128, 0, stream>>>(x, ldx, a_bf16, m, rank, in_dim, out_f32);
    } else {
        dora_down_f32_bf16_scalar_kernel<<<grid, 128, 0, stream>>>(x, ldx, a_bf16, m, rank, in_dim, out_f32);
    }
    return (int)cudaGetLastError();
}

// Stage 2 specialized fused DoRA up-projection + residual add for canonical `rank == 32`:
// 4 lanes per output row (each lane holds 8 FP32 `h` elements in registers and loads 8 BF16
// weights via one coalesced 128-bit `uint4`), so 1 warp computes 8 consecutive output rows
// (`512 B` contiguous `B` read per warp, zero shared memory, only 2 shuffle steps!).
static __global__ void dora_up_add_f32_bf16_r32_kernel(
    const float* __restrict__ h_f32,
    const uint16_t* __restrict__ b_bf16,
    float scale,
    int m,
    int out_dim,
    float* __restrict__ y,
    int ldy
) {
    const int tid = threadIdx.x;
    const int sub_lane = tid & 3;       // 0..3 -> 8 elements of rank 32
    const int sub_row = tid >> 2;       // 0..63 -> 64 output rows per 256-thread CTA
    const int o = (int)blockIdx.x * 64 + sub_row;
    const int row = (int)blockIdx.y;
    if (row >= m) return;
    const bool valid = (o < out_dim);

    float acc = 0.0f;
    if (valid) {
        const float4* h4 = reinterpret_cast<const float4*>(h_f32 + (size_t)row * 32u);
        const float4 hl = h4[2 * sub_lane];
        const float4 hh = h4[2 * sub_lane + 1];

        const uint4* b8 = reinterpret_cast<const uint4*>(b_bf16 + (size_t)o * 32u);
        const uint4 bq = b8[sub_lane];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bq.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bq.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&bq.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&bq.w);

        acc = fmaf(hl.x, __bfloat162float(b0.x), acc);
        acc = fmaf(hl.y, __bfloat162float(b0.y), acc);
        acc = fmaf(hl.z, __bfloat162float(b1.x), acc);
        acc = fmaf(hl.w, __bfloat162float(b1.y), acc);
        acc = fmaf(hh.x, __bfloat162float(b2.x), acc);
        acc = fmaf(hh.y, __bfloat162float(b2.y), acc);
        acc = fmaf(hh.z, __bfloat162float(b3.x), acc);
        acc = fmaf(hh.w, __bfloat162float(b3.y), acc);
    }

    acc += __shfl_down_sync(0xffffffffu, acc, 2, 4);
    acc += __shfl_down_sync(0xffffffffu, acc, 1, 4);
    if (valid && sub_lane == 0) {
        y[(size_t)row * (size_t)ldy + (size_t)o] += scale * acc;
    }
}

// Stage 2 specialized fused DoRA up-projection + residual add for `rank == 64`:
// 8 lanes per output row (each lane holds 8 FP32 `h` elements and loads 8 BF16 weights via one
// coalesced 128-bit `uint4`), so 1 warp computes 4 consecutive output rows (`512 B` contiguous `B`
// read per warp, zero shared memory, 3 warp shuffles, 0 B spills on sm_120a).
static __global__ void dora_up_add_f32_bf16_r64_kernel(
    const float* __restrict__ h_f32,
    const uint16_t* __restrict__ b_bf16,
    float scale,
    int m,
    int out_dim,
    float* __restrict__ y,
    int ldy
) {
    const int tid = threadIdx.x;
    const int sub_lane = tid & 7;       // 0..7 -> 8 elements of rank 64
    const int sub_row = tid >> 3;       // 0..31 -> 32 output rows per 256-thread CTA
    const int o = (int)blockIdx.x * 32 + sub_row;
    const int row = (int)blockIdx.y;
    if (row >= m) return;
    const bool valid = (o < out_dim);

    float acc = 0.0f;
    if (valid) {
        const float4* h4 = reinterpret_cast<const float4*>(h_f32 + (size_t)row * 64u);
        const float4 hl = h4[2 * sub_lane];
        const float4 hh = h4[2 * sub_lane + 1];

        const uint4* b8 = reinterpret_cast<const uint4*>(b_bf16 + (size_t)o * 64u);
        const uint4 bq = b8[sub_lane];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bq.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bq.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&bq.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&bq.w);

        acc = fmaf(hl.x, __bfloat162float(b0.x), acc);
        acc = fmaf(hl.y, __bfloat162float(b0.y), acc);
        acc = fmaf(hl.z, __bfloat162float(b1.x), acc);
        acc = fmaf(hl.w, __bfloat162float(b1.y), acc);
        acc = fmaf(hh.x, __bfloat162float(b2.x), acc);
        acc = fmaf(hh.y, __bfloat162float(b2.y), acc);
        acc = fmaf(hh.z, __bfloat162float(b3.x), acc);
        acc = fmaf(hh.w, __bfloat162float(b3.y), acc);
    }

    acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);
    if (valid && sub_lane == 0) {
        y[(size_t)row * (size_t)ldy + (size_t)o] += scale * acc;
    }
}

// Mission #50: 4-row `B`-reusing vectorized Stage 2 up-projection (`rank == 32` or `rank == 64`).
// Used for `m >= 8` when `out_dim` supplies full SM occupancy (`>= 2048` for r32, `>= 1024` for r64),
// cutting `B` HBM bandwidth 4x across concurrent verify batches (`C=4` `m=16..32`) with 0 B spills.
template <int kRank>
static __global__ void dora_up_add_f32_bf16_vec_m4_kernel(
    const float* __restrict__ h_f32,
    const uint16_t* __restrict__ b_bf16,
    float scale,
    int m,
    int out_dim,
    float* __restrict__ y,
    int ldy
) {
    static_assert(kRank == 32 || kRank == 64, "kRank must be 32 or 64");
    constexpr int kLanes = kRank / 8;       // 4 or 8
    constexpr int kOutRows = kThreads / kLanes; // 64 or 32
    const int tid = threadIdx.x;
    const int sub_lane = tid & (kLanes - 1);
    const int sub_row = tid / kLanes;
    const int o = (int)blockIdx.x * kOutRows + sub_row;
    const int row0 = (int)blockIdx.y * 4;
    if (row0 >= m) return;
    const bool valid = (o < out_dim);

    float bf0 = 0.0f, bf1 = 0.0f, bf2 = 0.0f, bf3 = 0.0f;
    float bf4 = 0.0f, bf5 = 0.0f, bf6 = 0.0f, bf7 = 0.0f;
    if (valid) {
        const uint4* b8 = reinterpret_cast<const uint4*>(b_bf16 + (size_t)o * (size_t)kRank);
        const uint4 bq = b8[sub_lane];
        const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bq.x);
        const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bq.y);
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&bq.z);
        const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&bq.w);
        bf0 = __bfloat162float(b0.x);
        bf1 = __bfloat162float(b0.y);
        bf2 = __bfloat162float(b1.x);
        bf3 = __bfloat162float(b1.y);
        bf4 = __bfloat162float(b2.x);
        bf5 = __bfloat162float(b2.y);
        bf6 = __bfloat162float(b3.x);
        bf7 = __bfloat162float(b3.y);
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int row = row0 + s;
        if (row < m) {
            float acc = 0.0f;
            if (valid) {
                const float4* h4 = reinterpret_cast<const float4*>(h_f32 + (size_t)row * (size_t)kRank);
                const float4 hl = h4[2 * sub_lane];
                const float4 hh = h4[2 * sub_lane + 1];
                acc = fmaf(hl.x, bf0, acc);
                acc = fmaf(hl.y, bf1, acc);
                acc = fmaf(hl.z, bf2, acc);
                acc = fmaf(hl.w, bf3, acc);
                acc = fmaf(hh.x, bf4, acc);
                acc = fmaf(hh.y, bf5, acc);
                acc = fmaf(hh.z, bf6, acc);
                acc = fmaf(hh.w, bf7, acc);
            }
            if constexpr (kLanes == 8) {
                acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
            }
            acc += __shfl_down_sync(0xffffffffu, acc, 2, kLanes);
            acc += __shfl_down_sync(0xffffffffu, acc, 1, kLanes);
            if (valid && sub_lane == 0) {
                y[(size_t)row * (size_t)ldy + (size_t)o] += scale * acc;
            }
        }
    }
}

// General Stage 2 fused DoRA up-projection + residual add for arbitrary `1 <= rank <= 128`.
static __global__ void dora_up_add_f32_bf16_gen_kernel(
    const float* __restrict__ h_f32,
    const uint16_t* __restrict__ b_bf16,
    float scale,
    int m,
    int out_dim,
    int rank,
    float* __restrict__ y,
    int ldy
) {
    __shared__ float sm_h[128];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = (int)blockIdx.y;
    if (row >= m) return;
    if (tid < rank) {
        sm_h[tid] = h_f32[(size_t)row * (size_t)rank + (size_t)tid];
    }
    __syncthreads();

    const int o = (int)blockIdx.x * 8 + warp;
    if (o >= out_dim) return;
    const uint16_t* bo = b_bf16 + (size_t)o * (size_t)rank;
    float acc = 0.0f;
    for (int r = lane; r < rank; r += 32) {
        const float bv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bo[r]));
        acc = fmaf(sm_h[r], bv, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        y[(size_t)row * (size_t)ldy + (size_t)o] += scale * acc;
    }
}

int zf_dora_up_add_f32_bf16(
    const float* h_f32,
    const uint16_t* b_bf16,
    float scale,
    int m,
    int out_dim,
    int rank,
    float* y,
    int ldy,
    cudaStream_t stream
) {
    if (m <= 0 || out_dim <= 0 || rank <= 0 || scale == 0.0f) return 0;
    if (rank > 128) return (int)cudaErrorInvalidValue;
    const bool aligned16 = (((uintptr_t)h_f32 & 15u) == 0) && (((uintptr_t)b_bf16 & 15u) == 0);
    if (rank == 32 && aligned16) {
        if (m >= 8 && out_dim >= 2048) {
            const dim3 grid((unsigned)((out_dim + 63) / 64), (unsigned)((m + 3) / 4));
            dora_up_add_f32_bf16_vec_m4_kernel<32><<<grid, kThreads, 0, stream>>>(
                h_f32, b_bf16, scale, m, out_dim, y, ldy
            );
        } else {
            const dim3 grid((unsigned)((out_dim + 63) / 64), (unsigned)m);
            dora_up_add_f32_bf16_r32_kernel<<<grid, kThreads, 0, stream>>>(
                h_f32, b_bf16, scale, m, out_dim, y, ldy
            );
        }
    } else if (rank == 64 && aligned16) {
        if (m >= 8 && out_dim >= 1024) {
            const dim3 grid((unsigned)((out_dim + 31) / 32), (unsigned)((m + 3) / 4));
            dora_up_add_f32_bf16_vec_m4_kernel<64><<<grid, kThreads, 0, stream>>>(
                h_f32, b_bf16, scale, m, out_dim, y, ldy
            );
        } else {
            const dim3 grid((unsigned)((out_dim + 31) / 32), (unsigned)m);
            dora_up_add_f32_bf16_r64_kernel<<<grid, kThreads, 0, stream>>>(
                h_f32, b_bf16, scale, m, out_dim, y, ldy
            );
        }
    } else {
        const dim3 grid((unsigned)((out_dim + 7) / 8), (unsigned)m);
        dora_up_add_f32_bf16_gen_kernel<<<grid, kThreads, 0, stream>>>(
            h_f32, b_bf16, scale, m, out_dim, rank, y, ldy
        );
    }
    return (int)cudaGetLastError();
}

// ======================================================================================
// Mission #44 Pillar 2: Single-Launch Multi-Branch Fused DoRA Micro-Kernel
// ======================================================================================
// Computes up to 4 additive low-rank BF16 branches sharing the same FP32 input `x [m, ldx]`
// (e.g. Q+K+V, in_proj_qkv+in_proj_z, shared gate+up, or single dense linear) in ONE launch:
//   y_bi[row, o] += scale_bi * sum_r (<x[row], A_bi[r]> * B_bi[o, r])
// Eliminates global `dora_tmp_f32` HBM round-trips and collapses 500 tiny sequential launches
// across Hua-35B's 250 BF16 dense branches down to 160 fused launches (-68%) with 4x weight
// reuse across decode/spec-verify rows (m <= 16, rank <= 64, 0 B spills on sm_120a).
struct DoraFusedMultiArgs {
    ZfDoraBranchDesc br[ZF_DORA_MAX_FUSED_BRANCHES];
    int tile_off[ZF_DORA_MAX_FUSED_BRANCHES + 1];
    int tile_n[ZF_DORA_MAX_FUSED_BRANCHES];
    int n_branches;
};

template <int kStripM>
static __global__ __launch_bounds__(256, 2) void dora_fused_add_multi_f32_bf16_kernel(
    const float* __restrict__ x,
    int ldx,
    int m,
    int in_dim,
    DoraFusedMultiArgs args
) {
    const int blk = int(blockIdx.x);
    int bi = 0;
    #pragma unroll
    for (int j = 0; j < ZF_DORA_MAX_FUSED_BRANCHES; ++j) {
        if (j < args.n_branches && blk >= args.tile_off[j + 1]) {
            bi = j + 1;
        }
    }
    if (bi >= args.n_branches) return;

    const ZfDoraBranchDesc desc = args.br[bi];
    const int local_tile = blk - args.tile_off[bi];
    const int tile_n = args.tile_n[bi];
    const int o_base = local_tile * tile_n;
    const int o_end = (o_base + tile_n < desc.out_dim) ? (o_base + tile_n) : desc.out_dim;
    const int rank = desc.rank;

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n8 = in_dim >> 3;
    const bool fast_r32 = (rank == 32) && (((uintptr_t)desc.b_bf16 & 15u) == 0);

    __shared__ __align__(16) float sm_h[kStripM][64];

    for (int row0 = 0; row0 < m; row0 += kStripM) {
        const int rows_now = (m - row0 < kStripM) ? (m - row0) : kStripM;

        // Phase 1: Down projection `sm_h[s][r] = scale * <x[row0 + s], A[r]>` (A loaded ONCE per strip).
        for (int r = warp; r < rank; r += 8) {
            float acc[kStripM];
            #pragma unroll
            for (int s = 0; s < kStripM; ++s) acc[s] = 0.0f;

            const uint4* a8 = reinterpret_cast<const uint4*>(desc.a_bf16 + size_t(r) * size_t(in_dim));
            for (int g = lane; g < n8; g += 32) {
                const uint4 aq = a8[g];
                const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&aq.x);
                const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&aq.y);
                const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&aq.z);
                const __nv_bfloat162 a3 = *reinterpret_cast<const __nv_bfloat162*>(&aq.w);
                const float af0 = __bfloat162float(a0.x);
                const float af1 = __bfloat162float(a0.y);
                const float af2 = __bfloat162float(a1.x);
                const float af3 = __bfloat162float(a1.y);
                const float af4 = __bfloat162float(a2.x);
                const float af5 = __bfloat162float(a2.y);
                const float af6 = __bfloat162float(a3.x);
                const float af7 = __bfloat162float(a3.y);

                #pragma unroll
                for (int s = 0; s < kStripM; ++s) {
                    if (s < rows_now) {
                        const float4* x4 = reinterpret_cast<const float4*>(x + size_t(row0 + s) * size_t(ldx));
                        const float4 xl = x4[2 * g];
                        const float4 xh = x4[2 * g + 1];
                        float v = acc[s];
                        v = fmaf(xl.x, af0, v);
                        v = fmaf(xl.y, af1, v);
                        v = fmaf(xl.z, af2, v);
                        v = fmaf(xl.w, af3, v);
                        v = fmaf(xh.x, af4, v);
                        v = fmaf(xh.y, af5, v);
                        v = fmaf(xh.z, af6, v);
                        v = fmaf(xh.w, af7, v);
                        acc[s] = v;
                    }
                }
            }
            #pragma unroll
            for (int s = 0; s < kStripM; ++s) {
                if (s < rows_now) {
                    const float sum = warp_sum(acc[s]);
                    if (lane == 0) {
                        sm_h[s][r] = sum * desc.scale;
                    }
                }
            }
        }
        __syncthreads();

        // Phase 2: Up projection + residual add `y[row0 + s, o] += <sm_h[s], B[o]>` (B loaded ONCE per strip).
        if (fast_r32) {
            const int sub_lane = tid & 3; // 0..3 -> 8 elements of rank 32
            const int sub_row = tid >> 2; // 0..63 -> 64 output rows per iteration
            for (int o0 = o_base; o0 < o_end; o0 += 64) {
                const int o = o0 + sub_row;
                const bool valid = (o < o_end);
                float bf0 = 0.0f, bf1 = 0.0f, bf2 = 0.0f, bf3 = 0.0f;
                float bf4 = 0.0f, bf5 = 0.0f, bf6 = 0.0f, bf7 = 0.0f;
                if (valid) {
                    const uint4* b8 = reinterpret_cast<const uint4*>(desc.b_bf16 + size_t(o) * 32u);
                    const uint4 bq = b8[sub_lane];
                    const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bq.x);
                    const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bq.y);
                    const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&bq.z);
                    const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&bq.w);
                    bf0 = __bfloat162float(b0.x);
                    bf1 = __bfloat162float(b0.y);
                    bf2 = __bfloat162float(b1.x);
                    bf3 = __bfloat162float(b1.y);
                    bf4 = __bfloat162float(b2.x);
                    bf5 = __bfloat162float(b2.y);
                    bf6 = __bfloat162float(b3.x);
                    bf7 = __bfloat162float(b3.y);
                }
                #pragma unroll
                for (int s = 0; s < kStripM; ++s) {
                    if (s < rows_now) {
                        float acc_u = 0.0f;
                        if (valid) {
                            const float4* h4 = reinterpret_cast<const float4*>(&sm_h[s][sub_lane * 8]);
                            const float4 hl = h4[0];
                            const float4 hh = h4[1];
                            acc_u = fmaf(hl.x, bf0, acc_u);
                            acc_u = fmaf(hl.y, bf1, acc_u);
                            acc_u = fmaf(hl.z, bf2, acc_u);
                            acc_u = fmaf(hl.w, bf3, acc_u);
                            acc_u = fmaf(hh.x, bf4, acc_u);
                            acc_u = fmaf(hh.y, bf5, acc_u);
                            acc_u = fmaf(hh.z, bf6, acc_u);
                            acc_u = fmaf(hh.w, bf7, acc_u);
                        }
                        acc_u += __shfl_down_sync(0xffffffffu, acc_u, 2, 4);
                        acc_u += __shfl_down_sync(0xffffffffu, acc_u, 1, 4);
                        if (valid && sub_lane == 0) {
                            desc.y[size_t(row0 + s) * size_t(desc.ldy) + size_t(o)] += acc_u;
                        }
                    }
                }
            }
        } else {
            for (int o = o_base + warp; o < o_end; o += 8) {
                const uint16_t* bo = desc.b_bf16 + size_t(o) * size_t(rank);
                float acc_u[kStripM];
                #pragma unroll
                for (int s = 0; s < kStripM; ++s) acc_u[s] = 0.0f;
                for (int r = lane; r < rank; r += 32) {
                    const float bv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bo[r]));
                    #pragma unroll
                    for (int s = 0; s < kStripM; ++s) {
                        if (s < rows_now) acc_u[s] = fmaf(sm_h[s][r], bv, acc_u[s]);
                    }
                }
                #pragma unroll
                for (int s = 0; s < kStripM; ++s) {
                    if (s < rows_now) {
                        const float sum = warp_sum(acc_u[s]);
                        if (lane == 0) {
                            desc.y[size_t(row0 + s) * size_t(desc.ldy) + size_t(o)] += sum;
                        }
                    }
                }
            }
        }
        if (row0 + kStripM < m) __syncthreads();
    }
}

int zf_dora_fused_add_multi_f32_bf16(
    const float* x,
    int ldx,
    int m,
    int in_dim,
    const ZfDoraBranchDesc* branches,
    int n_branches,
    cudaStream_t stream
) {
    if (m <= 0 || in_dim <= 0 || n_branches <= 0) return 0;
    if (m > ZF_DORA_FUSED_MAX_M || n_branches > ZF_DORA_MAX_FUSED_BRANCHES || !branches) {
        return (int)cudaErrorInvalidValue;
    }
    if (((in_dim & 7) != 0) || ((ldx & 3) != 0) || (((uintptr_t)x & 15u) != 0)) {
        return (int)cudaErrorInvalidValue;
    }

    DoraFusedMultiArgs args{};
    int total_tiles = 0;
    int kept = 0;
    args.tile_off[0] = 0;
    for (int i = 0; i < n_branches; ++i) {
        const ZfDoraBranchDesc& b = branches[i];
        if (b.out_dim <= 0 || b.rank <= 0 || b.scale == 0.0f) continue;
        if (b.rank > 64 || !b.a_bf16 || !b.b_bf16 || !b.y || (((uintptr_t)b.a_bf16 & 15u) != 0)) {
            return (int)cudaErrorInvalidValue;
        }
        const int tn = (b.out_dim > 2048) ? 512 : 256;
        const int n_tiles = (b.out_dim + tn - 1) / tn;
        args.br[kept] = b;
        args.tile_n[kept] = tn;
        total_tiles += n_tiles;
        ++kept;
        args.tile_off[kept] = total_tiles;
    }
    if (kept == 0 || total_tiles == 0) return 0;
    args.n_branches = kept;

    if (m == 1) {
        dora_fused_add_multi_f32_bf16_kernel<1><<<(unsigned)total_tiles, kThreads, 0, stream>>>(
            x, ldx, m, in_dim, args
        );
    } else {
        dora_fused_add_multi_f32_bf16_kernel<4><<<(unsigned)total_tiles, kThreads, 0, stream>>>(
            x, ldx, m, in_dim, args
        );
    }
    return (int)cudaGetLastError();
}

// ======================================================================================
// Mission #50 P0: Zero-Redundancy Two-Stage Multi-Branch BF16 DoRA Grouped Kernels
// ======================================================================================
// Root cause of M44/M48 `ZINFER_DORA_FUSED=1` regression (-18.1% C=1, -40.9% C=4):
//   1) `dora_fused_add_multi_f32_bf16_kernel` recomputed `x @ A^T` inside EVERY output-tile CTA
//      (4x..20x redundant `A` HBM reads; 11.2x average across 250 branches).
//   2) Its sequential `for (row0 = 0; row0 < m; row0 += 4)` loop serialized `m` and re-read both
//      `A` and `B` `ceil(m/4)` times (up to 44.8x `A` amplification at `C=4 mtp`, `m=16`).
//   3) `rank == 64` fell back to unvectorized 2-byte scalar `B` loads.
// This two-stage grouped path collapses sibling branches into 2 launches (down + up_add) with:
//   - 1.0x `A` HBM reads (ZERO redundant `x @ A^T`), full `grid.y = m` parallelism in Stage 1
//   - L2-resident `tmp_f32` (`<= 32 KiB`, reusing `dora_tmp_f32` with 0 B extra VRAM)
//   - Vectorized 128-bit `uint4` Stage 2 for BOTH `rank == 32` AND `rank == 64`, with `kRow = 4`
//     `B`-reuse for `m >= 8` and `kRow = 1` for `m < 8` (full 170-SM occupancy, 0 B spills).
struct DoraMultiStageArgs {
    ZfDoraBranchDesc br[ZF_DORA_MAX_FUSED_BRANCHES];
    int tile_off[ZF_DORA_MAX_FUSED_BRANCHES + 1];
    int n_branches;
};

// Mission #55 / M54: Stage 1 templated by `kRow` (`1`, `2`, `4`) to reuse BF16 `A` across up to
// 4 tokens per CTA at `m >= 8`, mirroring Stage 2 (`dora_up_add_multi_f32_bf16_kernel<4>`).
// Exact bitwise FP32 FMA order preserved (`TVD = 0.0`); `m < 8` (including `T == 1`) stays `kRow = 1`.
template <int kRow>
static __global__ void dora_down_multi_f32_bf16_vec8_kernel(
    const float* __restrict__ x,
    int ldx,
    int m,
    int in_dim,
    DoraMultiStageArgs args,
    float* __restrict__ tmp_f32,
    int tmp_stride_f32
) {
    const int blk = (int)blockIdx.x;
    int bi = 0;
    #pragma unroll
    for (int j = 0; j < ZF_DORA_MAX_FUSED_BRANCHES; ++j) {
        if (j < args.n_branches && blk >= args.tile_off[j + 1]) {
            bi = j + 1;
        }
    }
    if (bi >= args.n_branches) return;

    const ZfDoraBranchDesc desc = args.br[bi];
    const int local_tile = blk - args.tile_off[bi];
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = local_tile * 4 + warp_in_cta;
    const int row0 = (int)blockIdx.y * kRow;
    if (r >= desc.rank || row0 >= m) return;

    const int rows_now = (m - row0 < kRow) ? (m - row0) : kRow;
    const float4* x4_base = reinterpret_cast<const float4*>(x + (size_t)row0 * (size_t)ldx);
    const size_t x4_stride = (size_t)(ldx >> 2);
    const uint4* a8 = reinterpret_cast<const uint4*>(desc.a_bf16 + (size_t)r * (size_t)in_dim);
    const int n8 = in_dim >> 3;

    float acc[kRow];
    #pragma unroll
    for (int s = 0; s < kRow; ++s) acc[s] = 0.0f;

    for (int g = lane; g < n8; g += 32) {
        const uint4 aq = a8[g];
        const __nv_bfloat162 a0 = *reinterpret_cast<const __nv_bfloat162*>(&aq.x);
        const __nv_bfloat162 a1 = *reinterpret_cast<const __nv_bfloat162*>(&aq.y);
        const __nv_bfloat162 a2 = *reinterpret_cast<const __nv_bfloat162*>(&aq.z);
        const __nv_bfloat162 a3 = *reinterpret_cast<const __nv_bfloat162*>(&aq.w);
        const float af0 = __bfloat162float(a0.x);
        const float af1 = __bfloat162float(a0.y);
        const float af2 = __bfloat162float(a1.x);
        const float af3 = __bfloat162float(a1.y);
        const float af4 = __bfloat162float(a2.x);
        const float af5 = __bfloat162float(a2.y);
        const float af6 = __bfloat162float(a3.x);
        const float af7 = __bfloat162float(a3.y);
        #pragma unroll
        for (int s = 0; s < kRow; ++s) {
            if (s < rows_now) {
                const float4* xs = x4_base + (size_t)s * x4_stride;
                const float4 xl = xs[2 * g];
                const float4 xh = xs[2 * g + 1];
                acc[s] = fmaf(xl.x, af0, acc[s]);
                acc[s] = fmaf(xl.y, af1, acc[s]);
                acc[s] = fmaf(xl.z, af2, acc[s]);
                acc[s] = fmaf(xl.w, af3, acc[s]);
                acc[s] = fmaf(xh.x, af4, acc[s]);
                acc[s] = fmaf(xh.y, af5, acc[s]);
                acc[s] = fmaf(xh.z, af6, acc[s]);
                acc[s] = fmaf(xh.w, af7, acc[s]);
            }
        }
    }
    #pragma unroll
    for (int s = 0; s < kRow; ++s) {
        if (s < rows_now) {
            const float sum = warp_sum(acc[s]);
            if (lane == 0) {
                tmp_f32[(size_t)bi * (size_t)tmp_stride_f32 + (size_t)(row0 + s) * (size_t)desc.rank + (size_t)r] = sum;
            }
        }
    }
}

template <int kRow>
static __global__ void dora_up_add_multi_f32_bf16_kernel(
    const float* __restrict__ tmp_f32,
    int tmp_stride_f32,
    int m,
    DoraMultiStageArgs args
) {
    const int blk = (int)blockIdx.x;
    int bi = 0;
    #pragma unroll
    for (int j = 0; j < ZF_DORA_MAX_FUSED_BRANCHES; ++j) {
        if (j < args.n_branches && blk >= args.tile_off[j + 1]) {
            bi = j + 1;
        }
    }
    if (bi >= args.n_branches) return;

    const int row0 = (int)blockIdx.y * kRow;
    if (row0 >= m) return;

    const ZfDoraBranchDesc desc = args.br[bi];
    const int local_tile = blk - args.tile_off[bi];
    const float* h_base = tmp_f32 + (size_t)bi * (size_t)tmp_stride_f32;
    const int tid = threadIdx.x;
    const bool b_aligned16 = (((uintptr_t)desc.b_bf16 & 15u) == 0);
    const bool fast_r32 = (desc.rank == 32) && b_aligned16;
    const bool fast_r64 = (desc.rank == 64) && b_aligned16;

    if (fast_r32 || fast_r64) {
        const int lanes = fast_r32 ? 4 : 8;
        const int out_rows = fast_r32 ? 64 : 32;
        const int sub_lane = tid & (lanes - 1);
        const int sub_row = fast_r32 ? (tid >> 2) : (tid >> 3);
        const int o = local_tile * out_rows + sub_row;
        const bool valid = (o < desc.out_dim);

        float bf0 = 0.0f, bf1 = 0.0f, bf2 = 0.0f, bf3 = 0.0f;
        float bf4 = 0.0f, bf5 = 0.0f, bf6 = 0.0f, bf7 = 0.0f;
        if (valid) {
            const uint4* b8 = reinterpret_cast<const uint4*>(desc.b_bf16 + (size_t)o * (size_t)desc.rank);
            const uint4 bq = b8[sub_lane];
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&bq.x);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&bq.y);
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&bq.z);
            const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&bq.w);
            bf0 = __bfloat162float(b0.x);
            bf1 = __bfloat162float(b0.y);
            bf2 = __bfloat162float(b1.x);
            bf3 = __bfloat162float(b1.y);
            bf4 = __bfloat162float(b2.x);
            bf5 = __bfloat162float(b2.y);
            bf6 = __bfloat162float(b3.x);
            bf7 = __bfloat162float(b3.y);
        }

        #pragma unroll
        for (int s = 0; s < kRow; ++s) {
            const int row = row0 + s;
            if (row < m) {
                float acc = 0.0f;
                if (valid) {
                    const float4* h4 = reinterpret_cast<const float4*>(h_base + (size_t)row * (size_t)desc.rank);
                    const float4 hl = h4[2 * sub_lane];
                    const float4 hh = h4[2 * sub_lane + 1];
                    acc = fmaf(hl.x, bf0, acc);
                    acc = fmaf(hl.y, bf1, acc);
                    acc = fmaf(hl.z, bf2, acc);
                    acc = fmaf(hl.w, bf3, acc);
                    acc = fmaf(hh.x, bf4, acc);
                    acc = fmaf(hh.y, bf5, acc);
                    acc = fmaf(hh.z, bf6, acc);
                    acc = fmaf(hh.w, bf7, acc);
                }
                if (fast_r64) {
                    acc += __shfl_down_sync(0xffffffffu, acc, 4, 8);
                    acc += __shfl_down_sync(0xffffffffu, acc, 2, 8);
                    acc += __shfl_down_sync(0xffffffffu, acc, 1, 8);
                } else {
                    acc += __shfl_down_sync(0xffffffffu, acc, 2, 4);
                    acc += __shfl_down_sync(0xffffffffu, acc, 1, 4);
                }
                if (valid && sub_lane == 0) {
                    desc.y[(size_t)row * (size_t)desc.ldy + (size_t)o] += desc.scale * acc;
                }
            }
        }
        return;
    }

    __shared__ float sm_h[kRow][128];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rows_now = (m - row0 < kRow) ? (m - row0) : kRow;
    for (int idx = tid; idx < rows_now * desc.rank; idx += kThreads) {
        const int s = idx / desc.rank;
        const int r = idx % desc.rank;
        sm_h[s][r] = h_base[(size_t)(row0 + s) * (size_t)desc.rank + (size_t)r];
    }
    __syncthreads();

    const int o = local_tile * 8 + warp;
    if (o >= desc.out_dim) return;
    const uint16_t* bo = desc.b_bf16 + (size_t)o * (size_t)desc.rank;
    float acc[kRow];
    #pragma unroll
    for (int s = 0; s < kRow; ++s) acc[s] = 0.0f;
    for (int r = lane; r < desc.rank; r += 32) {
        const float bv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bo[r]));
        #pragma unroll
        for (int s = 0; s < kRow; ++s) {
            if (s < rows_now) acc[s] = fmaf(sm_h[s][r], bv, acc[s]);
        }
    }
    #pragma unroll
    for (int s = 0; s < kRow; ++s) {
        if (s < rows_now) {
            const float sum = warp_sum(acc[s]);
            if (lane == 0) {
                desc.y[(size_t)(row0 + s) * (size_t)desc.ldy + (size_t)o] += desc.scale * sum;
            }
        }
    }
}

int zf_dora_multi_two_stage_f32_bf16(
    const float* x,
    int ldx,
    int m,
    int in_dim,
    const ZfDoraBranchDesc* branches,
    int n_branches,
    float* tmp_f32,
    int tmp_stride_f32,
    cudaStream_t stream
) {
    if (m <= 0 || in_dim <= 0 || n_branches <= 0) return 0;
    if (m > ZF_DORA_FUSED_MAX_M || n_branches > ZF_DORA_MAX_FUSED_BRANCHES || !branches || !tmp_f32) {
        return (int)cudaErrorInvalidValue;
    }
    if (((in_dim & 7) != 0) || ((ldx & 3) != 0) || ((tmp_stride_f32 & 3) != 0)
        || (((uintptr_t)x & 15u) != 0) || (((uintptr_t)tmp_f32 & 15u) != 0)) {
        return (int)cudaErrorInvalidValue;
    }

    DoraMultiStageArgs down_args{};
    DoraMultiStageArgs up_args{};
    int down_tiles = 0;
    int up_tiles = 0;
    int kept = 0;
    down_args.tile_off[0] = 0;
    up_args.tile_off[0] = 0;
    for (int i = 0; i < n_branches; ++i) {
        const ZfDoraBranchDesc& b = branches[i];
        if (b.out_dim <= 0 || b.rank <= 0 || b.scale == 0.0f) continue;
        if (b.rank > 128 || !b.a_bf16 || !b.b_bf16 || !b.y || (((uintptr_t)b.a_bf16 & 15u) != 0)) {
            return (int)cudaErrorInvalidValue;
        }
        if ((int64_t)m * (int64_t)b.rank > (int64_t)tmp_stride_f32) {
            return (int)cudaErrorInvalidValue;
        }
        down_args.br[kept] = b;
        up_args.br[kept] = b;
        down_tiles += (b.rank + 3) / 4;
        const bool b_aligned16 = (((uintptr_t)b.b_bf16 & 15u) == 0);
        const int out_per_cta = (b.rank == 32 && b_aligned16) ? 64
                              : (b.rank == 64 && b_aligned16) ? 32 : 8;
        up_tiles += (b.out_dim + out_per_cta - 1) / out_per_cta;
        ++kept;
        down_args.tile_off[kept] = down_tiles;
        up_args.tile_off[kept] = up_tiles;
    }
    if (kept == 0 || down_tiles == 0 || up_tiles == 0) return 0;
    down_args.n_branches = kept;
    up_args.n_branches = kept;

    if (m >= 8 && down_tiles >= 16) {
        const dim3 down_grid((unsigned)down_tiles, (unsigned)((m + 3) / 4));
        dora_down_multi_f32_bf16_vec8_kernel<4><<<down_grid, 128, 0, stream>>>(
            x, ldx, m, in_dim, down_args, tmp_f32, tmp_stride_f32
        );
    } else if (m >= 8) {
        const dim3 down_grid((unsigned)down_tiles, (unsigned)((m + 1) / 2));
        dora_down_multi_f32_bf16_vec8_kernel<2><<<down_grid, 128, 0, stream>>>(
            x, ldx, m, in_dim, down_args, tmp_f32, tmp_stride_f32
        );
    } else {
        const dim3 down_grid((unsigned)down_tiles, (unsigned)m);
        dora_down_multi_f32_bf16_vec8_kernel<1><<<down_grid, 128, 0, stream>>>(
            x, ldx, m, in_dim, down_args, tmp_f32, tmp_stride_f32
        );
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    if (m >= 8 && up_tiles >= 32) {
        const dim3 up_grid((unsigned)up_tiles, (unsigned)((m + 3) / 4));
        dora_up_add_multi_f32_bf16_kernel<4><<<up_grid, kThreads, 0, stream>>>(
            tmp_f32, tmp_stride_f32, m, up_args
        );
    } else {
        const dim3 up_grid((unsigned)up_tiles, (unsigned)m);
        dora_up_add_multi_f32_bf16_kernel<1><<<up_grid, kThreads, 0, stream>>>(
            tmp_f32, tmp_stride_f32, m, up_args
        );
    }
    return (int)cudaGetLastError();
}

// ======================================================================================
// Mission #56: LoopRes v2.2 FLM + LoopMemAttn InputMixer + DecoupledMonotonicHaltGate
// ======================================================================================

// Average over HC streams (`to_d_model`) + Gemma zero-centered RMSNorm (`scale = 1 + w`).
// 1 block (256 threads) per token; 32 B static SMEM, 0 spills.
static __global__ void loopres_mean_hc_rmsnorm_kernel(
    const float* __restrict__ h,
    const float* __restrict__ scale,
    float* __restrict__ out_d,
    int T,
    int hc,
    int D,
    float eps
) {
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const float inv_hc = 1.0f / (float)hc;
    const float* ht = h + (size_t)t * (size_t)hc * (size_t)D;
    float* od = out_d + (size_t)t * (size_t)D;

    float sq = 0.0f;
    for (int d = tid; d < D; d += kThreads) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            acc += ht[(size_t)c * (size_t)D + (size_t)d];
        }
        const float mean_v = acc * inv_hc;
        od[d] = mean_v;
        sq = fmaf(mean_v, mean_v, sq);
    }

    sq = warp_sum(sq);
    __shared__ float sm_sq[8];
    if (lane == 0) sm_sq[warp] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? sm_sq[lane] : 0.0f;
    if (warp == 0) {
        total_sq = warp_sum(total_sq);
        if (lane == 0) sm_sq[0] = rsqrtf(total_sq / (float)D + eps);
    }
    __syncthreads();
    const float inv_rms = sm_sq[0];

    for (int d = tid; d < D; d += kThreads) {
        od[d] = od[d] * inv_rms * scale[d];
    }
}

int zf_loopres_mean_hc_rmsnorm_f32(
    const float* h,
    const float* scale,
    float* out_d,
    int T,
    int hc,
    int D,
    float eps,
    cudaStream_t stream
) {
    if (T <= 0 || hc <= 0 || D <= 0) return 0;
    loopres_mean_hc_rmsnorm_kernel<<<(unsigned)T, kThreads, 0, stream>>>(
        h, scale, out_d, T, hc, D, eps
    );
    return (int)cudaGetLastError();
}

static __global__ void loopres_flm_apply_offset_kernel(
    const float* __restrict__ h_in,
    const float* __restrict__ delta_branch,
    float branch_scale,
    float* __restrict__ h_out,
    int64_t total,
    int D
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int d_idx = (int)(idx % (int64_t)D);
    const float v = h_in[idx];
    h_out[idx] = (branch_scale == 0.0f) ? v : fmaf(branch_scale, delta_branch[d_idx], v);
}

int zf_loopres_flm_apply_offset_f32(
    const float* h_in,
    const float* delta_branch,
    float branch_scale,
    float* h_out,
    int T,
    int hc,
    int D,
    cudaStream_t stream
) {
    const int64_t total = (int64_t)T * (int64_t)hc * (int64_t)D;
    if (total <= 0) return 0;
    const unsigned grid = (unsigned)((total + kThreads - 1) / kThreads);
    loopres_flm_apply_offset_kernel<<<grid, kThreads, 0, stream>>>(
        h_in, delta_branch, branch_scale, h_out, total, D
    );
    return (int)cudaGetLastError();
}

static __global__ void loopres_flm_mix_kernel(
    const float* __restrict__ y_unshifted,
    const float* __restrict__ y_shifted,
    const float* __restrict__ gate_logits,
    float b_gate,
    float* __restrict__ out,
    int T,
    int D_res
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * (int64_t)D_res;
    if (idx >= total) return;
    const int t = (int)(idx / (int64_t)D_res);
    const float g = 1.0f / (1.0f + expf(-(gate_logits[t] + b_gate)));
    const float u = y_unshifted[idx];
    const float s = y_shifted[idx];
    out[idx] = fmaf(g, s - u, u);
}

int zf_loopres_flm_mix_f32(
    const float* y_unshifted,
    const float* y_shifted,
    const float* gate_logits,
    float b_gate,
    float* out,
    int T,
    int D_res,
    cudaStream_t stream
) {
    const int64_t total = (int64_t)T * (int64_t)D_res;
    if (total <= 0) return 0;
    const unsigned grid = (unsigned)((total + kThreads - 1) / kThreads);
    loopres_flm_mix_kernel<<<grid, kThreads, 0, stream>>>(
        y_unshifted, y_shifted, gate_logits, b_gate, out, T, D_res
    );
    return (int)cudaGetLastError();
}

// LoopMemAttn (`<= 16` slots, typically `M <= 4`, `H_m = 4`, `Dh = 16`, `R = 64`):
// 1 block (128 threads = 4 warps) per token; dynamic SMEM = `(R + 4) * sizeof(float)`.
static __global__ void loopres_v22_mem_attn_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k_ring,
    const float* __restrict__ v_ring,
    const float* __restrict__ slot_bias,
    const float* __restrict__ w_out_gate,
    float b_out_gate,
    float* __restrict__ ctx_gated,
    int T,
    int M,
    int max_M,
    int ring_start,
    int ring_t_stride,
    int H_m,
    int Dh
) {
    constexpr int kMaxSlots = 16;
    const int t = (int)blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int R = H_m * Dh;
    const float inv_sqrt_dh = rsqrtf((float)Dh);

    extern __shared__ float sm_dyn[];
    float* sm_ctx = sm_dyn;          // [R]
    float* sm_warp = sm_dyn + R;     // [4]

    for (int h = warp; h < H_m; h += 4) {
        const float* qh = q + (size_t)t * (size_t)R + (size_t)h * (size_t)Dh;
        const float* bh = slot_bias + (size_t)h * (size_t)max_M;
        float sc[kMaxSlots];
        float max_sc = -1e38f;
        for (int m = 0; m < M; ++m) {
            const int slot = (ring_start + m) % max_M;
            const float* kh = k_ring + ((size_t)slot * (size_t)ring_t_stride + (size_t)t) * (size_t)R
                                     + (size_t)h * (size_t)Dh;
            float dot = 0.0f;
            for (int d = lane; d < Dh; d += 32) {
                dot = fmaf(qh[d], kh[d], dot);
            }
            dot = warp_sum(dot);
            const float s = __shfl_sync(0xffffffffu, dot, 0) * inv_sqrt_dh + bh[m];
            sc[m] = s;
            if (s > max_sc) max_sc = s;
        }
        float sum_e = 0.0f;
        for (int m = 0; m < M; ++m) {
            sc[m] = expf(sc[m] - max_sc);
            sum_e += sc[m];
        }
        const float inv_sum = 1.0f / sum_e;
        for (int d = lane; d < Dh; d += 32) {
            float acc = 0.0f;
            for (int m = 0; m < M; ++m) {
                const int slot = (ring_start + m) % max_M;
                const float* vh = v_ring + ((size_t)slot * (size_t)ring_t_stride + (size_t)t) * (size_t)R
                                         + (size_t)h * (size_t)Dh;
                acc = fmaf(sc[m] * inv_sum, vh[d], acc);
            }
            sm_ctx[h * Dh + d] = acc;
        }
    }
    __syncthreads();

    float g_dot = 0.0f;
    for (int r = tid; r < R; r += 128) {
        g_dot = fmaf(sm_ctx[r], w_out_gate[r], g_dot);
    }
    g_dot = warp_sum(g_dot);
    if (lane == 0) sm_warp[warp] = g_dot;
    __syncthreads();

    if (warp == 0) {
        float tot = (lane < 4) ? sm_warp[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) sm_warp[0] = 1.0f / (1.0f + expf(-(tot + b_out_gate)));
    }
    __syncthreads();
    const float gate = sm_warp[0];

    float* out_t = ctx_gated + (size_t)t * (size_t)R;
    for (int r = tid; r < R; r += 128) {
        out_t[r] = sm_ctx[r] * gate;
    }
}

int zf_loopres_v22_mem_attn_f32(
    const float* q,
    const float* k_ring,
    const float* v_ring,
    const float* slot_bias,
    const float* w_out_gate,
    float b_out_gate,
    float* ctx_gated,
    int T,
    int M,
    int max_M,
    int ring_start,
    int ring_t_stride,
    int H_m,
    int Dh,
    cudaStream_t stream
) {
    if (T <= 0) return 0;
    if (M <= 0 || M > max_M || max_M <= 0 || max_M > 16 || H_m <= 0 || Dh <= 0 || ring_t_stride < T) {
        return (int)cudaErrorInvalidValue;
    }
    const size_t smem = (size_t)(H_m * Dh + 4) * sizeof(float);
    loopres_v22_mem_attn_kernel<<<(unsigned)T, 128, smem, stream>>>(
        q, k_ring, v_ring, slot_bias, w_out_gate, b_out_gate, ctx_gated,
        T, M, max_M, ring_start, ring_t_stride, H_m, Dh
    );
    return (int)cudaGetLastError();
}

static __global__ void loopres_v22_input_mix_kernel(
    const float* __restrict__ h0,
    const float* __restrict__ h_curr,
    const float* __restrict__ delta_d,
    float alpha_t,
    float* __restrict__ out,
    int64_t total,
    int hc_D,
    int D
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const float h0_v = h0[idx];
    if (alpha_t == 0.0f) {
        out[idx] = h0_v;
        return;
    }
    const int t = (int)(idx / (int64_t)hc_D);
    const int d_idx = (int)(idx % (int64_t)D);
    const float mem_out = h_curr[idx] + delta_d[(size_t)t * (size_t)D + (size_t)d_idx];
    out[idx] = fmaf(alpha_t, mem_out - h0_v, h0_v);
}

int zf_loopres_v22_input_mix_f32(
    const float* h0,
    const float* h_curr,
    const float* delta_d,
    float alpha_t,
    float* out,
    int T,
    int hc,
    int D,
    cudaStream_t stream
) {
    const int64_t total = (int64_t)T * (int64_t)hc * (int64_t)D;
    if (total <= 0) return 0;
    const unsigned grid = (unsigned)((total + kThreads - 1) / kThreads);
    loopres_v22_input_mix_kernel<<<grid, kThreads, 0, stream>>>(
        h0, h_curr, delta_d, alpha_t, out, total, hc * D, D
    );
    return (int)cudaGetLastError();
}

static __global__ void loopres_v22_halt_freeze_kernel(
    const uint8_t* __restrict__ active_mask,
    const float* __restrict__ h_t,
    float* __restrict__ frozen_out,
    int T,
    int D_res
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * (int64_t)D_res;
    if (idx >= total) return;
    const int t = (int)(idx / (int64_t)D_res);
    if (active_mask[t]) {
        frozen_out[idx] = h_t[idx];
    }
}

int zf_loopres_v22_halt_freeze_f32(
    const uint8_t* active_mask,
    const float* h_t,
    float* frozen_out,
    int T,
    int D_res,
    cudaStream_t stream
) {
    const int64_t total = (int64_t)T * (int64_t)D_res;
    if (total <= 0) return 0;
    const unsigned grid = (unsigned)((total + kThreads - 1) / kThreads);
    loopres_v22_halt_freeze_kernel<<<grid, kThreads, 0, stream>>>(
        active_mask, h_t, frozen_out, T, D_res
    );
    return (int)cudaGetLastError();
}

static __global__ void loopres_v22_halt_update_mask_kernel(
    const float* __restrict__ logits,
    float b2,
    float tau,
    int update_mask,
    uint8_t* __restrict__ active_mask,
    float* __restrict__ p_halt_out,
    int T
) {
    const int t = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T) return;
    const float p = 1.0f / (1.0f + expf(-(logits[t] + b2)));
    if (p_halt_out) p_halt_out[t] = p;
    if (update_mask) {
        active_mask[t] = (active_mask[t] && (p < tau)) ? 1u : 0u;
    }
}

int zf_loopres_v22_halt_update_mask_f32(
    const float* logits,
    float b2,
    float tau,
    int update_mask,
    uint8_t* active_mask,
    float* p_halt_out,
    int T,
    cudaStream_t stream
) {
    if (T <= 0) return 0;
    const unsigned grid = (unsigned)((T + kThreads - 1) / kThreads);
    loopres_v22_halt_update_mask_kernel<<<grid, kThreads, 0, stream>>>(
        logits, b2, tau, update_mask, active_mask, p_halt_out, T
    );
    return (int)cudaGetLastError();
}


