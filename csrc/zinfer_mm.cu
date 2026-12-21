// Optimized SM120 CUDA kernels for opt-in native multimodal encoders (`--native-mm`, off by default):
//   - Qwen4MoeVisionModel (27L ViT + 3D patch embed + 4-tap bilinear pos_embed + 2D axial RoPE + 2x2 merger)
//   - Qwen3OmniMoeAudioEncoder (3x Conv2d stem via im2col+TensorCore + 32L encoder) + AuT65HzBridge (6.5 Hz)

#include "zinfer_kernels.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullWarp = 0xffffffffu;

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&bits);
    return __bfloat162float(b);
}

static __device__ __forceinline__ uint16_t f32_to_bf16(float x) {
    __nv_bfloat16 b = __float2bfloat16_rn(x);
    return *reinterpret_cast<const uint16_t*>(&b);
}

static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(kFullWarp, v, off);
    }
    return v;
}

static __device__ __forceinline__ float block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int nwarps = blockDim.x >> 5;
        v = (lane < nwarps) ? smem[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

static __device__ __forceinline__ float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

static __device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

static __global__ void k_f32_to_bf16(const float* src, uint16_t* dst, int64_t n) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16(src[i]);
}

static __global__ void k_layernorm_bf16(const float* x, const float* w, const float* b,
                                        int rows, int dim, float eps, uint16_t* y_bf16) {
    __shared__ float smem[32];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float* xr = x + size_t(r) * dim;
    uint16_t* yr = y_bf16 + size_t(r) * dim;

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) sum += xr[i];
    const float mean = block_sum(sum, smem) / float(dim);

    float var = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float d = xr[i] - mean;
        var += d * d;
    }
    const float inv = rsqrtf(block_sum(var, smem) / float(dim) + eps);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = (xr[i] - mean) * inv * w[i] + (b ? b[i] : 0.0f);
        yr[i] = f32_to_bf16(v);
    }
}

static __global__ void k_bias_add(float* x, const float* bias, int rows, int dim) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * dim;
    if (idx < total) x[idx] += bias[idx % dim];
}

static __global__ void k_residual_add_bias(float* residual, const float* x, const float* bias, int rows, int dim) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * dim;
    if (idx < total) {
        float b = bias ? bias[idx % dim] : 0.0f;
        residual[idx] += x[idx] + b;
    }
}

static __global__ void k_gelu_bias_to_bf16(const float* x, const float* bias, int rows, int dim,
                                           int approx_tanh, uint16_t* out_bf16) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * dim;
    if (idx < total) {
        float v = x[idx] + (bias ? bias[idx % dim] : 0.0f);
        v = approx_tanh ? gelu_tanh(v) : gelu_exact(v);
        out_bf16[idx] = f32_to_bf16(v);
    }
}

static __global__ void k_gelu_bias_inplace(float* x, const float* bias, int rows, int dim) {
    int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(rows) * dim;
    if (idx < total) {
        float v = x[idx] + (bias ? bias[idx % dim] : 0.0f);
        x[idx] = gelu_exact(v);
    }
}

static __global__ void k_vision_pos_embed_add(float* x, const uint16_t* pos_table_bf16,
                                              const int32_t* idx4, const float* w4, int N, int D) {
    int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = int64_t(N) * D;
    if (g >= total) return;
    int n = int(g / D);
    int d = int(g % D);
    const int32_t* id = idx4 + size_t(n) * 4;
    const float* wt = w4 + size_t(n) * 4;
    float acc = 0.0f;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        acc += bf16_to_f32(pos_table_bf16[size_t(id[t]) * D + d]) * wt[t];
    }
    x[g] += acc;
}

// Input qkv: [N, 3 * H * HD] where Q=[0..H*HD), K=[H*HD..2*H*HD), V=[2*H*HD..3*H*HD)
// Outputs q, k, v: [N, H, HD]. cos_tbl/sin_tbl: [N, HD].
static __global__ void k_vision_qkv_rope_split(const float* qkv, const float* qkv_bias,
                                               const float* cos_tbl, const float* sin_tbl,
                                               int N, int H, int HD,
                                               float* q, float* k, float* v) {
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (n >= N || h >= H || d >= HD) return;
    const int hdim = H * HD;
    const int half = HD / 2;
    const float* row = qkv + size_t(n) * (3 * hdim);
    const int off = h * HD;

    const float q0 = row[off + d] + qkv_bias[off + d];
    const float k0 = row[hdim + off + d] + qkv_bias[hdim + off + d];
    const float v0 = row[2 * hdim + off + d] + qkv_bias[2 * hdim + off + d];

    const int pair_d = (d < half) ? (d + half) : (d - half);
    const float sign = (d < half) ? -1.0f : 1.0f;
    const float q_pair = row[off + pair_d] + qkv_bias[off + pair_d];
    const float k_pair = row[hdim + off + pair_d] + qkv_bias[hdim + off + pair_d];

    const float c = cos_tbl[size_t(n) * HD + d];
    const float s = sin_tbl[size_t(n) * HD + d];

    const size_t dst = (size_t(n) * H + h) * HD + d;
    q[dst] = q0 * c + (sign * q_pair) * s;
    k[dst] = k0 * c + (sign * k_pair) * s;
    v[dst] = v0;
}

// Scalar fallback for arbitrary HD > 128 or architectures < sm_80.
static __global__ void k_varlen_mha_bidir_scalar(const float* q, const float* k, const float* v,
                                                 const int32_t* seg_bounds, int N, int H, int HD,
                                                 float scale, float* out) {
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (n >= N || h >= H) return;

    const int seg_start = seg_bounds[size_t(n) * 2 + 0];
    const int seg_end = seg_bounds[size_t(n) * 2 + 1];

    const float* qp = q + (size_t(n) * H + h) * HD;
    float qr[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int d = lane + p * 32;
        if (d < HD) qr[p] = qp[d];
    }

    float m = -1e30f;
    float l = 0.0f;
    for (int j = seg_start; j < seg_end; ++j) {
        const float* kp = k + (size_t(j) * H + h) * HD;
        const float* vp = v + (size_t(j) * H + h) * HD;
        float dot = 0.0f;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int d = lane + p * 32;
            if (d < HD) dot += qr[p] * kp[d];
        }
        dot = warp_sum(dot) * scale;
        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float beta = expf(dot - m_new);
        l = l * alpha + beta;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            int d = lane + p * 32;
            if (d < HD) acc[p] = acc[p] * alpha + beta * vp[d];
        }
        m = m_new;
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (size_t(n) * H + h) * HD;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        int d = lane + p * 32;
        if (d < HD) op[d] = acc[p] * inv_l;
    }
}

// Pack two float32 values into a single BF16x2 register (low16 = lo, high16 = hi)
// matching PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 operand layout.
static __device__ __forceinline__ uint32_t pack_f32x2_to_bf16x2(float lo, float hi) {
    const uint16_t b0 = f32_to_bf16(lo);
    const uint16_t b1 = f32_to_bf16(hi);
    return uint32_t(b0) | (uint32_t(b1) << 16);
}

static __device__ __forceinline__ uint32_t pack_u16x2(uint16_t lo, uint16_t hi) {
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
static __device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// FlashAttention-2 tiled BF16 Tensor Core bidirectional packed varlen MHA:
//   - Br = 64 query tokens per CTA (4 warps x 16 rows/warp), Bc = 64 KV tokens per tile.
//   - Q fragments, O accumulators, and online softmax (m, l) stay 100% in registers.
//   - Only sK[Bc][STRIDE] and sV[Bc][STRIDE] live in shared memory (18-34 KiB total, <=48 KiB
//     static smem across sm_80/86/89/90a/120a with high SM occupancy).
//   - Exact support for arbitrary per-token varlen seg_bounds (fast unmasked path when all rows
//     in the 64-query tile share the same segment, exact per-row masking across segment splits).
//   - Template params:
//       HD_FIXED: compile-time head dim (72 for Vision, 64 for AuT) or 0 for runtime HD <= HD_PAD.
//       HD_PAD:   multiple of 16 >= HD (64, 80, or 128).
//       N_O_TILES: ceil(HD / 8) output tiles of 8 columns (8 for HD=64, 9 for HD=72, 16 for HD=128).
template <int HD_FIXED, int HD_PAD, int N_O_TILES>
static __global__ void __launch_bounds__(128, 2) k_varlen_mha_bidir_fa2_tc(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const int32_t* __restrict__ seg_bounds,
    int N, int H, int HD_rt, float scale, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kBr = 64;
    constexpr int kBc = 64;
    constexpr int kKSteps = HD_PAD / 16;
    constexpr int kSmemStride = HD_PAD + 8; // +8 bf16 (+16B) breaks 32-bank smem conflicts

    const int HD = (HD_FIXED > 0) ? HD_FIXED : HD_rt;
    const int q_block = blockIdx.x * kBr;
    const int h = blockIdx.y;
    if (q_block >= N || h >= H) return;

    const int tid = threadIdx.x;        // 0..127
    const int warp = tid >> 5;          // 0..3
    const int lane = tid & 31;          // 0..31
    const int g = lane >> 2;            // 0..7  (row within 8-row half)
    const int t = lane & 3;             // 0..3  (pair index within 8-col tile)

    __shared__ uint16_t sK[kBc][kSmemStride];
    __shared__ uint16_t sV[kBc][kSmemStride];
    __shared__ int32_t s_seg_start[kBr];
    __shared__ int32_t s_seg_end[kBr];
    __shared__ int32_t s_tile_meta[3]; // [tile_seg_start, tile_seg_end, uniform_flag]

    if (tid < kBr) {
        const int qr = q_block + tid;
        if (qr < N) {
            s_seg_start[tid] = seg_bounds[size_t(qr) * 2 + 0];
            s_seg_end[tid] = seg_bounds[size_t(qr) * 2 + 1];
        } else {
            s_seg_start[tid] = 0;
            s_seg_end[tid] = 0;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int valid_q = min(kBr, N - q_block);
        int lo = s_seg_start[0];
        int hi = s_seg_end[0];
        int uniform = 1;
        for (int i = 1; i < valid_q; ++i) {
            int a = s_seg_start[i];
            int b = s_seg_end[i];
            if (a != lo || b != hi) uniform = 0;
            if (a < lo) lo = a;
            if (b > hi) hi = b;
        }
        s_tile_meta[0] = lo;
        s_tile_meta[1] = hi;
        s_tile_meta[2] = uniform;
    }
    __syncthreads();

    const int tile_seg_start = s_tile_meta[0];
    const int tile_seg_end = s_tile_meta[1];
    const bool uniform_seg = (s_tile_meta[2] != 0);

    const int r0_local = warp * 16 + g;
    const int r1_local = r0_local + 8;
    const int q0_idx = q_block + r0_local;
    const int q1_idx = q_block + r1_local;
    const int q0_seg_s = s_seg_start[r0_local];
    const int q0_seg_e = s_seg_end[r0_local];
    const int q1_seg_s = s_seg_start[r1_local];
    const int q1_seg_e = s_seg_end[r1_local];

    // Load Q fragments directly into registers once per CTA (`16 x HD_PAD` per warp, BF16x2).
    uint32_t q_frag[kKSteps][4];
    const float* q0_ptr = (q0_idx < N) ? (q + (size_t(q0_idx) * H + h) * HD) : nullptr;
    const float* q1_ptr = (q1_idx < N) ? (q + (size_t(q1_idx) * H + h) * HD) : nullptr;
    #pragma unroll
    for (int ks = 0; ks < kKSteps; ++ks) {
        const int d0 = ks * 16 + 2 * t;
        const int d1 = d0 + 8;
        float a00 = (q0_ptr && d0 < HD) ? q0_ptr[d0] : 0.0f;
        float a01 = (q0_ptr && d0 + 1 < HD) ? q0_ptr[d0 + 1] : 0.0f;
        float a10 = (q1_ptr && d0 < HD) ? q1_ptr[d0] : 0.0f;
        float a11 = (q1_ptr && d0 + 1 < HD) ? q1_ptr[d0 + 1] : 0.0f;
        float a20 = (q0_ptr && d1 < HD) ? q0_ptr[d1] : 0.0f;
        float a21 = (q0_ptr && d1 + 1 < HD) ? q0_ptr[d1 + 1] : 0.0f;
        float a30 = (q1_ptr && d1 < HD) ? q1_ptr[d1] : 0.0f;
        float a31 = (q1_ptr && d1 + 1 < HD) ? q1_ptr[d1 + 1] : 0.0f;
        q_frag[ks][0] = pack_f32x2_to_bf16x2(a00, a01);
        q_frag[ks][1] = pack_f32x2_to_bf16x2(a10, a11);
        q_frag[ks][2] = pack_f32x2_to_bf16x2(a20, a21);
        q_frag[ks][3] = pack_f32x2_to_bf16x2(a30, a31);
    }

    float o_acc[N_O_TILES][4];
    #pragma unroll
    for (int oj = 0; oj < N_O_TILES; ++oj) {
        o_acc[oj][0] = 0.0f;
        o_acc[oj][1] = 0.0f;
        o_acc[oj][2] = 0.0f;
        o_acc[oj][3] = 0.0f;
    }
    float m0 = -1e30f;
    float m1 = -1e30f;
    float l0 = 0.0f;
    float l1 = 0.0f;

    const size_t head_stride_f = size_t(H) * size_t(HD);
    const bool vec4_ok = ((HD & 3) == 0) && (((reinterpret_cast<uintptr_t>(k) | reinterpret_cast<uintptr_t>(v)) & 15u) == 0);
    const int n_vec4_per_row = HD_PAD >> 2; // HD_PAD is multiple of 16 -> multiple of 4
    const int total_vec4 = kBc * n_vec4_per_row;

    for (int kv_base = tile_seg_start; kv_base < tile_seg_end; kv_base += kBc) {
        const int kv_valid = min(kBc, tile_seg_end - kv_base);
        // Cooperative vectorized load of K and V tiles into BF16 shared memory.
        if (vec4_ok) {
            for (int idx = tid; idx < total_vec4; idx += 128) {
                const int r = idx / n_vec4_per_row;
                const int d = (idx - r * n_vec4_per_row) << 2;
                uint16_t k0 = 0, k1 = 0, k2 = 0, k3 = 0;
                uint16_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                if (r < kv_valid && d < HD) {
                    const size_t base = size_t(kv_base + r) * head_stride_f + size_t(h) * HD + d;
                    const float4 kf = *reinterpret_cast<const float4*>(k + base);
                    const float4 vf = *reinterpret_cast<const float4*>(v + base);
                    k0 = f32_to_bf16(kf.x);
                    k1 = f32_to_bf16(kf.y);
                    k2 = f32_to_bf16(kf.z);
                    k3 = f32_to_bf16(kf.w);
                    v0 = f32_to_bf16(vf.x);
                    v1 = f32_to_bf16(vf.y);
                    v2 = f32_to_bf16(vf.z);
                    v3 = f32_to_bf16(vf.w);
                }
                uint2 kp = make_uint2(pack_u16x2(k0, k1), pack_u16x2(k2, k3));
                uint2 vp = make_uint2(pack_u16x2(v0, v1), pack_u16x2(v2, v3));
                *reinterpret_cast<uint2*>(&sK[r][d]) = kp;
                *reinterpret_cast<uint2*>(&sV[r][d]) = vp;
            }
        } else {
            for (int idx = tid; idx < kBc * HD_PAD; idx += 128) {
                const int r = idx / HD_PAD;
                const int d = idx - r * HD_PAD;
                uint16_t kb = 0, vb = 0;
                if (r < kv_valid && d < HD) {
                    const size_t base = size_t(kv_base + r) * head_stride_f + size_t(h) * HD + d;
                    kb = f32_to_bf16(k[base]);
                    vb = f32_to_bf16(v[base]);
                }
                sK[r][d] = kb;
                sV[r][d] = vb;
            }
        }
        __syncthreads();

        // 1. Compute S = Q @ K^T (`16 x 64` per warp = 8 tiles of `16 x 8`).
        float s_acc[8][4];
        #pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            s_acc[nj][0] = 0.0f;
            s_acc[nj][1] = 0.0f;
            s_acc[nj][2] = 0.0f;
            s_acc[nj][3] = 0.0f;
            const int k_row = nj * 8 + g;
            #pragma unroll
            for (int ks = 0; ks < kKSteps; ++ks) {
                const int kd = ks * 16 + 2 * t;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[k_row][kd]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[k_row][kd + 8]);
                mma_m16n8k16_bf16_f32(
                    s_acc[nj][0], s_acc[nj][1], s_acc[nj][2], s_acc[nj][3],
                    q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                    b0, b1);
            }
        }

        // 2. Scale, mask out-of-segment / tail KV columns, and compute per-row max in registers.
        float row0_max = -1e30f;
        float row1_max = -1e30f;
        #pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
            const int c0 = kv_base + nj * 8 + 2 * t;
            const int c1 = c0 + 1;
            const bool v0_r0 = uniform_seg ? (c0 < tile_seg_end) : (c0 >= q0_seg_s && c0 < q0_seg_e);
            const bool v1_r0 = uniform_seg ? (c1 < tile_seg_end) : (c1 >= q0_seg_s && c1 < q0_seg_e);
            const bool v0_r1 = uniform_seg ? (c0 < tile_seg_end) : (c0 >= q1_seg_s && c0 < q1_seg_e);
            const bool v1_r1 = uniform_seg ? (c1 < tile_seg_end) : (c1 >= q1_seg_s && c1 < q1_seg_e);
            s_acc[nj][0] = v0_r0 ? (s_acc[nj][0] * scale) : -1e30f;
            s_acc[nj][1] = v1_r0 ? (s_acc[nj][1] * scale) : -1e30f;
            s_acc[nj][2] = v0_r1 ? (s_acc[nj][2] * scale) : -1e30f;
            s_acc[nj][3] = v1_r1 ? (s_acc[nj][3] * scale) : -1e30f;
            row0_max = fmaxf(row0_max, fmaxf(s_acc[nj][0], s_acc[nj][1]));
            row1_max = fmaxf(row1_max, fmaxf(s_acc[nj][2], s_acc[nj][3]));
        }
        // Reduce max across the 4 lanes sharing each row (t = 0..3).
        row0_max = fmaxf(row0_max, __shfl_xor_sync(kFullWarp, row0_max, 1));
        row0_max = fmaxf(row0_max, __shfl_xor_sync(kFullWarp, row0_max, 2));
        row1_max = fmaxf(row1_max, __shfl_xor_sync(kFullWarp, row1_max, 1));
        row1_max = fmaxf(row1_max, __shfl_xor_sync(kFullWarp, row1_max, 2));

        const bool r0_has_valid = (row0_max > -1e29f);
        const bool r1_has_valid = (row1_max > -1e29f);
        const float m0_new = r0_has_valid ? fmaxf(m0, row0_max) : m0;
        const float m1_new = r1_has_valid ? fmaxf(m1, row1_max) : m1;
        const float alpha0 = (r0_has_valid && l0 > 0.0f) ? expf(m0 - m0_new) : 1.0f;
        const float alpha1 = (r1_has_valid && l1 > 0.0f) ? expf(m1 - m1_new) : 1.0f;

        // Rescale existing O accumulators in registers.
        if (alpha0 != 1.0f || alpha1 != 1.0f) {
            #pragma unroll
            for (int oj = 0; oj < N_O_TILES; ++oj) {
                o_acc[oj][0] *= alpha0;
                o_acc[oj][1] *= alpha0;
                o_acc[oj][2] *= alpha1;
                o_acc[oj][3] *= alpha1;
            }
        }

        // 3. Compute P = exp(S - m_new), row sums, and pack P directly into BF16x2 A-operands.
        float row0_sum = 0.0f;
        float row1_sum = 0.0f;
        uint32_t p_frag[4][4];
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int nj0 = kt * 2;
            const int nj1 = nj0 + 1;
            const float p00 = (r0_has_valid && s_acc[nj0][0] > -1e29f) ? expf(s_acc[nj0][0] - m0_new) : 0.0f;
            const float p01 = (r0_has_valid && s_acc[nj0][1] > -1e29f) ? expf(s_acc[nj0][1] - m0_new) : 0.0f;
            const float p10 = (r1_has_valid && s_acc[nj0][2] > -1e29f) ? expf(s_acc[nj0][2] - m1_new) : 0.0f;
            const float p11 = (r1_has_valid && s_acc[nj0][3] > -1e29f) ? expf(s_acc[nj0][3] - m1_new) : 0.0f;
            const float p20 = (r0_has_valid && s_acc[nj1][0] > -1e29f) ? expf(s_acc[nj1][0] - m0_new) : 0.0f;
            const float p21 = (r0_has_valid && s_acc[nj1][1] > -1e29f) ? expf(s_acc[nj1][1] - m0_new) : 0.0f;
            const float p30 = (r1_has_valid && s_acc[nj1][2] > -1e29f) ? expf(s_acc[nj1][2] - m1_new) : 0.0f;
            const float p31 = (r1_has_valid && s_acc[nj1][3] > -1e29f) ? expf(s_acc[nj1][3] - m1_new) : 0.0f;
            row0_sum += (p00 + p01) + (p20 + p21);
            row1_sum += (p10 + p11) + (p30 + p31);
            p_frag[kt][0] = pack_f32x2_to_bf16x2(p00, p01);
            p_frag[kt][1] = pack_f32x2_to_bf16x2(p10, p11);
            p_frag[kt][2] = pack_f32x2_to_bf16x2(p20, p21);
            p_frag[kt][3] = pack_f32x2_to_bf16x2(p30, p31);
        }
        row0_sum += __shfl_xor_sync(kFullWarp, row0_sum, 1);
        row0_sum += __shfl_xor_sync(kFullWarp, row0_sum, 2);
        row1_sum += __shfl_xor_sync(kFullWarp, row1_sum, 1);
        row1_sum += __shfl_xor_sync(kFullWarp, row1_sum, 2);
        if (r0_has_valid) {
            l0 = l0 * alpha0 + row0_sum;
            m0 = m0_new;
        }
        if (r1_has_valid) {
            l1 = l1 * alpha1 + row1_sum;
            m1 = m1_new;
        }

        // 4. Accumulate O += P @ V (`16 x 64` x `64 x HD` = 4 k-tiles of 16 across N_O_TILES cols).
        #pragma unroll
        for (int oj = 0; oj < N_O_TILES; ++oj) {
            const int vd = oj * 8 + g;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int vr0 = kt * 16 + 2 * t;
                const int vr1 = vr0 + 8;
                const uint32_t b0 = pack_u16x2(sV[vr0][vd], sV[vr0 + 1][vd]);
                const uint32_t b1 = pack_u16x2(sV[vr1][vd], sV[vr1 + 1][vd]);
                mma_m16n8k16_bf16_f32(
                    o_acc[oj][0], o_acc[oj][1], o_acc[oj][2], o_acc[oj][3],
                    p_frag[kt][0], p_frag[kt][1], p_frag[kt][2], p_frag[kt][3],
                    b0, b1);
            }
        }
        __syncthreads();
    }

    // 5. Final normalization and direct register-to-global store.
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (q0_idx < N) {
        float* op0 = out + (size_t(q0_idx) * H + h) * HD;
        #pragma unroll
        for (int oj = 0; oj < N_O_TILES; ++oj) {
            const int d = oj * 8 + 2 * t;
            if (d < HD) op0[d] = o_acc[oj][0] * inv_l0;
            if (d + 1 < HD) op0[d + 1] = o_acc[oj][1] * inv_l0;
        }
    }
    if (q1_idx < N) {
        float* op1 = out + (size_t(q1_idx) * H + h) * HD;
        #pragma unroll
        for (int oj = 0; oj < N_O_TILES; ++oj) {
            const int d = oj * 8 + 2 * t;
            if (d < HD) op1[d] = o_acc[oj][2] * inv_l1;
            if (d + 1 < HD) op1[d + 1] = o_acc[oj][3] * inv_l1;
        }
    }
#else
    // Unused on < sm_80 (launcher routes < sm_80 to scalar fallback).
    (void)q; (void)k; (void)v; (void)seg_bounds; (void)N; (void)H; (void)HD_rt; (void)scale; (void)out;
#endif
}

// im2col for Conv2d(k=3, stride=2, pad=1): input NHWC [B, H_in, W_in, C_in] -> output [B*H_out*W_out, C_in*9] BF16
// Weight layout in PyTorch Conv2d is [C_out, C_in, 3, 3] (row-major k_idx = c*9 + kh*3 + kw).
static __global__ void k_im2col_3x3_s2_bf16(const float* in, int B, int H_in, int W_in, int C_in,
                                            int H_out, int W_out, uint16_t* col_bf16) {
    const int k_dim = C_in * 9;
    const int64_t total_rows = int64_t(B) * H_out * W_out;
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= total_rows * k_dim) return;

    const int64_t row = g / k_dim;
    const int col = int(g % k_dim);
    const int c = col / 9;
    const int rem = col % 9;
    const int kh = rem / 3;
    const int kw = rem % 3;

    const int w_out = int(row % W_out);
    const int tmp = int(row / W_out);
    const int h_out = tmp % H_out;
    const int b = tmp / H_out;

    const int h_in = h_out * 2 - 1 + kh;
    const int w_in = w_out * 2 - 1 + kw;
    float val = 0.0f;
    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
        val = in[((size_t(b) * H_in + h_in) * W_in + w_in) * C_in + c];
    }
    col_bf16[g] = f32_to_bf16(val);
}

// Permute post-conv3 NHWC [B, F=16, T=13, C=480] -> [B * T, C * F] BF16 matching PyTorch:
//   padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t, c * f)
// where PyTorch tensor was NCHW [B, C, F, T] so column order is (c * F + f).
static __global__ void k_aut_postconv_pack_bf16(const float* nhwc, int B, int F, int T, int C, uint16_t* out_bf16) {
    const int dim = C * F;
    const int64_t total = int64_t(B) * T * dim;
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= total) return;
    const int col = int(g % dim);
    const int64_t bt = g / dim;
    const int t = int(bt % T);
    const int b = int(bt / T);
    const int c = col / F;
    const int f = col % F;
    const float v = nhwc[((size_t(b) * F + f) * T + t) * C + c];
    out_bf16[g] = f32_to_bf16(v);
}

// Add sinusoidal positional embedding [max_t, D] to padded [B, max_t, D] and gather valid_indices [n_valid] -> [n_valid, D].
static __global__ void k_aut_pos_gather(const float* padded, const float* sin_pos,
                                        const int32_t* valid_indices, int n_valid, int max_t, int D, float* out) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= int64_t(n_valid) * D) return;
    const int vi = int(g / D);
    const int d = int(g % D);
    const int flat = valid_indices[vi];
    const int t_local = flat % max_t;
    out[g] = padded[size_t(flat) * D + d] + sin_pos[size_t(t_local) * D + d];
}

// AuT65HzBridge: odd-length replicate-last padding + 2x avgpool skip + RMSNorm_fp32 + depthwise Conv1d(k=5, s=2, p=2).
static __global__ void k_aut_bridge_rmsnorm_pad(const float* x, const float* norm_w, float eps,
                                                int T, int T_pad, int D, float* normed_pad) {
    __shared__ float smem[32];
    const int t = blockIdx.x;
    if (t >= T_pad) return;
    const int src_t = (t < T) ? t : (T - 1);
    const float* xr = x + size_t(src_t) * D;
    float* yr = normed_pad + size_t(t) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, smem) / float(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * inv * norm_w[i];
}

static __global__ void k_aut_bridge_dwconv_avgpool(const float* x, const float* normed_pad,
                                                   const uint16_t* dw_w_bf16, int T, int T_pad, int D,
                                                   uint16_t* dw_out_bf16, float* skip_out) {
    const int T_out = T_pad / 2;
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= int64_t(T_out) * D) return;
    const int t_out = int(g / D);
    const int d = int(g % D);

    const int t0 = min(t_out * 2, T - 1);
    const int t1 = min(t_out * 2 + 1, T - 1);
    skip_out[g] = 0.5f * (x[size_t(t0) * D + d] + x[size_t(t1) * D + d]);

    // Depthwise Conv1d(k=5, stride=2, padding=2): weight [D, 1, 5]
    float acc = 0.0f;
    const int center = t_out * 2;
    #pragma unroll
    for (int k = 0; k < 5; ++k) {
        int ti = center + k - 2;
        if (ti >= 0 && ti < T_pad) {
            acc += normed_pad[size_t(ti) * D + d] * bf16_to_f32(dw_w_bf16[size_t(d) * 5 + k]);
        }
    }
    dw_out_bf16[g] = f32_to_bf16(acc);
}

static __global__ void k_aut_bridge_gate_add(float* skip, const float* pw_out, const float* ds_gate,
                                             int T_out, int D) {
    const int64_t g = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g < int64_t(T_out) * D) {
        skip[g] += ds_gate[g % D] * pw_out[g];
    }
}

} // namespace

extern "C" {

int zf_mm_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, cudaStream_t stream) {
    if (n <= 0) return 0;
    const int blk = 256;
    const int grid = int((n + blk - 1) / blk);
    k_f32_to_bf16<<<grid, blk, 0, stream>>>(src, dst, n);
    return cudaGetLastError();
}

int zf_mm_layernorm_bf16(const float* x, const float* w, const float* b, int rows, int dim, float eps,
                         uint16_t* y_bf16, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return 0;
    const int blk = dim >= 1024 ? 256 : 128;
    k_layernorm_bf16<<<rows, blk, 0, stream>>>(x, w, b, rows, dim, eps, y_bf16);
    return cudaGetLastError();
}

int zf_mm_bias_add(float* x, const float* bias, int rows, int dim, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0 || !bias) return 0;
    const int64_t total = int64_t(rows) * dim;
    k_bias_add<<<int((total + 255) / 256), 256, 0, stream>>>(x, bias, rows, dim);
    return cudaGetLastError();
}

int zf_mm_residual_add_bias(float* residual, const float* x, const float* bias, int rows, int dim, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return 0;
    const int64_t total = int64_t(rows) * dim;
    k_residual_add_bias<<<int((total + 255) / 256), 256, 0, stream>>>(residual, x, bias, rows, dim);
    return cudaGetLastError();
}

int zf_mm_gelu_bias_to_bf16(const float* x, const float* bias, int rows, int dim, int approx_tanh,
                            uint16_t* out_bf16, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return 0;
    const int64_t total = int64_t(rows) * dim;
    k_gelu_bias_to_bf16<<<int((total + 255) / 256), 256, 0, stream>>>(x, bias, rows, dim, approx_tanh, out_bf16);
    return cudaGetLastError();
}

int zf_mm_gelu_bias_inplace(float* x, const float* bias, int rows, int dim, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return 0;
    const int64_t total = int64_t(rows) * dim;
    k_gelu_bias_inplace<<<int((total + 255) / 256), 256, 0, stream>>>(x, bias, rows, dim);
    return cudaGetLastError();
}

int zf_mm_vision_pos_embed_add(float* x, const uint16_t* pos_table_bf16, const int32_t* idx4, const float* w4,
                               int N, int D, cudaStream_t stream) {
    if (N <= 0 || D <= 0) return 0;
    const int64_t total = int64_t(N) * D;
    k_vision_pos_embed_add<<<int((total + 255) / 256), 256, 0, stream>>>(x, pos_table_bf16, idx4, w4, N, D);
    return cudaGetLastError();
}

int zf_mm_vision_qkv_rope_split(const float* qkv, const float* qkv_bias, const float* cos_tbl, const float* sin_tbl,
                                int N, int H, int HD, float* q, float* k, float* v, cudaStream_t stream) {
    if (N <= 0 || H <= 0 || HD <= 0) return 0;
    int blk = ((HD + 31) / 32) * 32;
    k_vision_qkv_rope_split<<<dim3(N, H), blk, 0, stream>>>(qkv, qkv_bias, cos_tbl, sin_tbl, N, H, HD, q, k, v);
    return cudaGetLastError();
}

int zf_mm_varlen_mha_bidir(const float* q, const float* k, const float* v, const int32_t* seg_bounds,
                           int N, int H, int HD, float scale, float* out, cudaStream_t stream) {
    if (N <= 0 || H <= 0 || HD <= 0) return 0;
    const dim3 fa_grid((N + 63) / 64, H);
    if (HD == 72) {
        // Vision ViT fast path (16 heads x 72 dim): 9 output tiles of 8, 5 K-steps of 16.
        k_varlen_mha_bidir_fa2_tc<72, 80, 9><<<fa_grid, 128, 0, stream>>>(
            q, k, v, seg_bounds, N, H, HD, scale, out);
    } else if (HD == 64) {
        // AuT audio encoder fast path (20 heads x 64 dim): exact 8 output tiles, 4 K-steps.
        k_varlen_mha_bidir_fa2_tc<64, 64, 8><<<fa_grid, 128, 0, stream>>>(
            q, k, v, seg_bounds, N, H, HD, scale, out);
    } else if (HD <= 64) {
        k_varlen_mha_bidir_fa2_tc<0, 64, 8><<<fa_grid, 128, 0, stream>>>(
            q, k, v, seg_bounds, N, H, HD, scale, out);
    } else if (HD <= 80) {
        k_varlen_mha_bidir_fa2_tc<0, 80, 10><<<fa_grid, 128, 0, stream>>>(
            q, k, v, seg_bounds, N, H, HD, scale, out);
    } else if (HD <= 128) {
        k_varlen_mha_bidir_fa2_tc<0, 128, 16><<<fa_grid, 128, 0, stream>>>(
            q, k, v, seg_bounds, N, H, HD, scale, out);
    } else {
        k_varlen_mha_bidir_scalar<<<dim3(N, H), kWarp, 0, stream>>>(
            q, k, v, seg_bounds, N, H, HD, scale, out);
    }
    return cudaGetLastError();
}

int zf_mm_im2col_3x3_s2_bf16(const float* in, int B, int H_in, int W_in, int C_in, int H_out, int W_out,
                             uint16_t* col_bf16, cudaStream_t stream) {
    const int64_t total = int64_t(B) * H_out * W_out * C_in * 9;
    if (total <= 0) return 0;
    k_im2col_3x3_s2_bf16<<<int((total + 255) / 256), 256, 0, stream>>>(in, B, H_in, W_in, C_in, H_out, W_out, col_bf16);
    return cudaGetLastError();
}

int zf_mm_aut_postconv_pack_bf16(const float* nhwc, int B, int F, int T, int C, uint16_t* out_bf16, cudaStream_t stream) {
    const int64_t total = int64_t(B) * T * C * F;
    if (total <= 0) return 0;
    k_aut_postconv_pack_bf16<<<int((total + 255) / 256), 256, 0, stream>>>(nhwc, B, F, T, C, out_bf16);
    return cudaGetLastError();
}

int zf_mm_aut_pos_gather(const float* padded, const float* sin_pos, const int32_t* valid_indices,
                         int n_valid, int max_t, int D, float* out, cudaStream_t stream) {
    const int64_t total = int64_t(n_valid) * D;
    if (total <= 0) return 0;
    k_aut_pos_gather<<<int((total + 255) / 256), 256, 0, stream>>>(padded, sin_pos, valid_indices, n_valid, max_t, D, out);
    return cudaGetLastError();
}

int zf_mm_aut_bridge_downsample(const float* x, const float* ds_norm_w, const uint16_t* dw_w_bf16, float eps,
                                int T, int D, float* normed_pad_scratch, uint16_t* dw_out_bf16,
                                float* skip_out, cudaStream_t stream) {
    if (T <= 0 || D <= 0) return 0;
    const int T_pad = (T & 1) ? (T + 1) : T;
    const int T_out = T_pad / 2;
    k_aut_bridge_rmsnorm_pad<<<T_pad, 256, 0, stream>>>(x, ds_norm_w, eps, T, T_pad, D, normed_pad_scratch);
    const int64_t total = int64_t(T_out) * D;
    k_aut_bridge_dwconv_avgpool<<<int((total + 255) / 256), 256, 0, stream>>>(
        x, normed_pad_scratch, dw_w_bf16, T, T_pad, D, dw_out_bf16, skip_out);
    return cudaGetLastError();
}

int zf_mm_aut_bridge_gate_add(float* skip, const float* pw_out, const float* ds_gate, int T_out, int D,
                              cudaStream_t stream) {
    const int64_t total = int64_t(T_out) * D;
    if (total <= 0) return 0;
    k_aut_bridge_gate_add<<<int((total + 255) / 256), 256, 0, stream>>>(skip, pw_out, ds_gate, T_out, D);
    return cudaGetLastError();
}

} // extern "C"
