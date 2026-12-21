#include "zinfer_kernels.h"
#include "zinfer_pdl.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if (defined(__has_include) && __has_include(<cuda_fp4.h>)) || (defined(CUDART_VERSION) && (CUDART_VERSION >= 12080))
#include <cuda_fp4.h>
#endif
#include <cuda_fp8.h>

#include <atomic>
#include <cooperative_groups.h>
#include <math_constants.h>

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kMaxDim = 256;
constexpr unsigned kFullWarp = 0xffffffffu;

// Mission #44 Pillar 4: Unquantized FP16 recent-token tail window for SealKV2-QJL
// (default 4 blocks = 64 recent tokens, configurable 1..=8 via `ZINFER_SEALKV_TAIL_BLOCKS`).
// Other SealKV formats (`sealkv3`/`sealkv2`/`sealkv4`) remain fixed at 1 block (`0%` change).
static std::atomic<int> g_sealkv2_qjl_tail_blocks{4};

void zf_sealkv2_qjl_set_tail_blocks(int blocks) {
    if (blocks < 1) blocks = 1;
    if (blocks > 8) blocks = 8;
    g_sealkv2_qjl_tail_blocks.store(blocks, std::memory_order_relaxed);
}

int zf_sealkv2_qjl_get_tail_blocks(void) {
    return g_sealkv2_qjl_tail_blocks.load(std::memory_order_relaxed);
}

static inline int sealkv_tail_blocks_for(int kv_dtype) {
    return (kv_dtype == ZF_KV_SEALKV2_QJL || kv_dtype == ZF_KV_SEALKV25_POLAR)
        ? g_sealkv2_qjl_tail_blocks.load(std::memory_order_relaxed) : 1;
}

// Exact 4-level (2-bit, SQNR = 9.30 dB) and 8-level (3-bit, SQNR = 14.62 dB)
// MSE-optimal Lloyd-Max centroids & decision thresholds for N(0, 1).
__device__ static constexpr float kLloyd2Centroids[4] = {
    -1.51041761f, -0.45278004f, 0.45278004f, 1.51041761f,
};
__device__ static constexpr float kLloyd2Thresholds[3] = {
    -0.98159883f, 0.0f, 0.98159883f,
};
__device__ static constexpr float kLloyd3Centroids[8] = {
    -2.1519457f, -1.3439093f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439093f,  2.1519457f,
};
__device__ static constexpr float kLloyd3Thresholds[7] = {
    -1.7479275f, -1.0499573f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499573f,  1.7479275f,
};

size_t zf_kv_k_block_bytes(int kv_dtype, int head_dim) {
    switch (kv_dtype) {
        case ZF_KV_F16: return size_t(ZF_KV_BLOCK) * size_t(head_dim) * sizeof(__half);
        case ZF_KV_Q8: return size_t(ZF_KV_BLOCK) * (size_t(head_dim) + sizeof(float));
        case ZF_KV_Q4: return size_t(ZF_KV_BLOCK) * (size_t(head_dim) / 2 + size_t(head_dim) / 32 * sizeof(__half));
        case ZF_KV_SEALKV3:
            return size_t(head_dim) * sizeof(__half) + size_t(ZF_KV_BLOCK) * sizeof(float)
                 + size_t(ZF_KV_BLOCK) * (size_t(head_dim) / 32) * 3 * sizeof(uint32_t);
        case ZF_KV_SEALKV2:
            return size_t(head_dim) * sizeof(__half) + size_t(ZF_KV_BLOCK) * sizeof(float)
                 + size_t(ZF_KV_BLOCK) * (size_t(head_dim) / 32) * 2 * sizeof(uint32_t);
        case ZF_KV_SEALKV4:
            // K header: float mu_min + float mu_step (8 B) + uint8_t[head_dim/2] INT4 offset-binary K-mean.
            // K rows (16): uint8_t[head_dim/2] E2M1 + uint8_t[head_dim/16] E4M3 group-16 scales (no global scale).
            return 2 * sizeof(float) + size_t(head_dim) / 2
                 + size_t(ZF_KV_BLOCK) * (size_t(head_dim) / 2 + size_t(head_dim) / 16);
        case ZF_KV_SEALKV2_QJL:
        case ZF_KV_SEALKV25_POLAR:
            // TurboQuant SealKV2-QJL / SealKV2.5-PolarQJL (no block mean):
            // 16 rows x (__half2{scale_lm, r_norm} + 2-bit Lloyd-Max planes + 1-bit QJL sign plane) = 1600 B/blk (3.125 bpe).
            return size_t(ZF_KV_BLOCK) * (2 * sizeof(__half) + (size_t(head_dim) / 32) * 3 * sizeof(uint32_t));
        default: return 0;
    }
}

size_t zf_kv_v_block_bytes(int kv_dtype, int head_dim) {
    switch (kv_dtype) {
        case ZF_KV_F16:
        case ZF_KV_Q8:
        case ZF_KV_Q4: return zf_kv_k_block_bytes(kv_dtype, head_dim);
        case ZF_KV_SEALKV3:
            return size_t(ZF_KV_BLOCK) * sizeof(float)
                 + size_t(ZF_KV_BLOCK) * (size_t(head_dim) / 32) * 3 * sizeof(uint32_t);
        case ZF_KV_SEALKV2:
        case ZF_KV_SEALKV4:
        case ZF_KV_SEALKV2_QJL:
            return size_t(ZF_KV_BLOCK) * sizeof(float)
                 + size_t(ZF_KV_BLOCK) * (size_t(head_dim) / 32) * 2 * sizeof(uint32_t);
        case ZF_KV_SEALKV25_POLAR:
            // P3.2-D SealKV2.5-PolarQJL V: 16 x __half scale (32 B) + 16 rows x 2-bit Gaussian Lloyd-Max bitplanes (1024 B)
            // = 1056 B/blk (2.0625 bpe; combined K+V = 3,320 B/tok = 2.59375 bpe = 3.242 GiB @ 1M ctx).
            return size_t(ZF_KV_BLOCK) * sizeof(__half)
                 + size_t(ZF_KV_BLOCK) * (size_t(head_dim) / 32) * 2 * sizeof(uint32_t);
        default: return 0;
    }
}

size_t zf_kv_row_bytes(int kv_dtype, int head_dim) {
    switch (kv_dtype) {
        case ZF_KV_F16: return size_t(head_dim) * sizeof(__half);
        case ZF_KV_Q8: return size_t(head_dim) + sizeof(float);
        case ZF_KV_Q4: return size_t(head_dim) / 2 + size_t(head_dim) / 32 * sizeof(__half);
        case ZF_KV_SEALKV3:
        case ZF_KV_SEALKV2:
        case ZF_KV_SEALKV4:
        case ZF_KV_SEALKV2_QJL:
        case ZF_KV_SEALKV25_POLAR:
            return (zf_kv_k_block_bytes(kv_dtype, head_dim) + zf_kv_v_block_bytes(kv_dtype, head_dim)) / (2 * ZF_KV_BLOCK);
        default: return 0;
    }
}


size_t zf_idx_pool_row_bytes(int idx_dim) {
    return size_t(idx_dim) + sizeof(float);
}

static __device__ __forceinline__ float warp_sum(float x) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        x += __shfl_xor_sync(kFullWarp, x, offset);
    }
    return x;
}

static __device__ __forceinline__ float warp_max(float x) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        x = fmaxf(x, __shfl_xor_sync(kFullWarp, x, offset));
    }
    return x;
}

static __device__ __forceinline__ float warp_min(float x) {
    for (int offset = kWarp / 2; offset > 0; offset /= 2) {
        x = fminf(x, __shfl_xor_sync(kFullWarp, x, offset));
    }
    return x;
}

static __device__ __forceinline__ float sealkv4_decode_e4m3_f32(uint8_t b) {
    return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
}

// IEEE-exact E2M1 nibble decode (portable sm_80/86/89/90a fallback: 3 ALU ops, 0 LUT loads).
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 1200)
static __device__ __forceinline__ float sealkv4_decode_e2m1_nib_portable(uint32_t n) {
    uint32_t mag = n & 7u;
    uint32_t bits;
    if (mag == 0u) {
        bits = 0u;
    } else if (mag == 1u) {
        bits = 0x3f000000u; // 0.5f
    } else {
        bits = (0x3f000000u + ((mag & 6u) << 22)) | ((mag & 1u) << 22);
    }
    bits |= (n & 8u) << 28;
    return __uint_as_float(bits);
}
#endif

static __device__ __forceinline__ float2 sealkv4_decode_e2m1x2_f2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
#else
    return make_float2(
        sealkv4_decode_e2m1_nib_portable(uint32_t(byte) & 0xFu),
        sealkv4_decode_e2m1_nib_portable((uint32_t(byte) >> 4) & 0xFu));
#endif
}

// Ties-to-even IEEE FP4 E2M1 quantization of a scaled value (magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}).
static __device__ __forceinline__ uint32_t sealkv4_quant_e2m1_nib(float x) {
    const float a = fabsf(x);
    const uint32_t mag = uint32_t((a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f)
                                + (a > 2.50f) + (a >= 3.50f) + (a > 5.00f));
    const uint32_t sign = (x < 0.0f && mag != 0u) ? 8u : 0u;
    return sign | mag;
}


// Full warps only; zero-pad the second reduction to retain its summation tree.
static __device__ __forceinline__ float block_sum(float x, float* scratch) {
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    x = warp_sum(x);
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = lane < int(blockDim.x) / kWarp ? scratch[lane] : 0.0f;
        x = warp_sum(x);
        if (lane == 0) scratch[0] = x;
    }
    __syncthreads();
    return scratch[0];
}

static __device__ __forceinline__ float block_max(float x, float* scratch) {
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    x = warp_max(x);
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    if (warp == 0) {
        x = lane < int(blockDim.x) / kWarp ? scratch[lane] : 0.0f;
        x = warp_max(x);
        if (lane == 0) scratch[0] = x;
    }
    __syncthreads();
    return scratch[0];
}

static __device__ __forceinline__ void norm_rope_store(float x, int dim, const float* w, float w_off, float eps, bool apply_norm,
                                                       int pos, int rot_dim, float theta, float* scratch, float* normed, float* dst) {
    const int i = threadIdx.x;
    if (apply_norm) {
        const float inv_rms = rsqrtf(block_sum(x * x, scratch) / dim + eps);
        if (i < dim) x *= inv_rms * (w[i] + w_off);
    }
    if (rot_dim != 0) {
        if (i < rot_dim) normed[i] = x;
        __syncthreads();
        const int half = rot_dim / 2;
        if (i < half) {
            // Keep double-precision frequency and cycle reduction for long-context phase accuracy.
            const double exponent = rot_dim == 64 ? -double(i) / 32.0 : -2.0 * i / rot_dim;
            float s, c;
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
            // PTX 9.5 sin/cos.approx.2pi.ftz.f32 expects cycles in [-0.5, 0.5]; exp2(exponent * log2(theta))
            // matches pow(double(theta), exponent) for positive theta without invoking __internal_accurate_pow.
            constexpr double kInvTwoPi = 0.159154943091895335768883763372514362;
            const double cycles_raw = double(pos) * exp2(exponent * log2(double(theta))) * kInvTwoPi;
            const float cycles = float(cycles_raw - rint(cycles_raw));
            __sincos2pif(cycles, &s, &c);
#else
            const float inv_freq = float(pow(double(theta), exponent));
            const float angle = pos * inv_freq;
            sincosf(angle, &s, &c);
#endif
            const float y = normed[i + half];
            // The first warp owns both halves for rot_dim=64: store the pair directly,
            // avoiding a second CTA barrier and round trip through shared memory.
            dst[i] = x * c - y * s;
            dst[i + half] = y * c + x * s;
        }
    }
    if (i >= rot_dim && i < dim) dst[i] = x;
}

static __global__ void head_norm_rope_kernel(float* x, int ld, int stride, int dim, const float* w, float w_off, float eps,
                                             bool apply_norm, const int32_t* positions, int rot_dim, float theta) {
    __shared__ float scratch[kWarps];
    __shared__ float normed[kMaxDim];
    const int i = threadIdx.x;
    float* row = x + size_t(blockIdx.x) * ld + size_t(blockIdx.y) * stride;
    float v = i < dim ? row[i] : 0.0f;
    norm_rope_store(v, dim, w, w_off, eps, apply_norm, rot_dim ? positions[blockIdx.x] : 0, rot_dim, theta, scratch, normed, row);
}

int zf_head_rmsnorm_rope(float* x, int ld, int T, int n_heads, int head_stride, int head_dim, const float* w, float w_off, float eps,
                         int apply_norm, const int32_t* positions, int rot_dim, float theta, cudaStream_t stream) {
    if (T == 0 || n_heads == 0 || (!apply_norm && rot_dim == 0)) return 0;
    head_norm_rope_kernel<<<dim3(T, n_heads), (head_dim + kWarp - 1) / kWarp * kWarp, 0, stream>>>(
        x, ld, head_stride, head_dim, w, w_off, eps, apply_norm != 0, positions, rot_dim, theta);
    return cudaGetLastError();
}

// Mission #40 Pillar 2: Fused single-launch Q + K head RMSNorm + partial RoPE (`dim3(T, n_q + n_kv)`).
// Bit-identical to calling `zf_head_rmsnorm_rope` twice (Q then K) while cutting 10 launches/verify.
static __global__ void head_norm_rope_qk_kernel(
    float* q, int ld_q, int n_q, int q_stride, const float* w_q,
    float* k, int ld_k, int k_stride, const float* w_k,
    int dim, float w_off, float eps, bool apply_norm,
    const int32_t* positions, int rot_dim, float theta) {
    __shared__ float scratch[kWarps];
    __shared__ float normed[kMaxDim];
    const int i = threadIdx.x;
    const int h = int(blockIdx.y);
    const bool is_q = h < n_q;
    float* row = is_q
        ? (q + size_t(blockIdx.x) * ld_q + size_t(h) * q_stride)
        : (k + size_t(blockIdx.x) * ld_k + size_t(h - n_q) * k_stride);
    const float* w = is_q ? w_q : w_k;
    zf_pdl_wait();
    float v = i < dim ? row[i] : 0.0f;
    norm_rope_store(v, dim, w, w_off, eps, apply_norm, rot_dim ? positions[blockIdx.x] : 0, rot_dim, theta, scratch, normed, row);
    __syncthreads();
    zf_pdl_trigger();
}

int zf_head_rmsnorm_rope_qk(float* q, int ld_q, int n_q, int q_stride, const float* w_q,
                            float* k, int ld_k, int n_kv, int k_stride, const float* w_k,
                            int T, int head_dim, float w_off, float eps, int apply_norm,
                            const int32_t* positions, int rot_dim, float theta, cudaStream_t stream) {
    if (T == 0 || (n_q + n_kv) == 0 || (!apply_norm && rot_dim == 0)) return 0;
    zf_launch_pdl(dim3(unsigned(T), unsigned(n_q + n_kv)), (head_dim + kWarp - 1) / kWarp * kWarp, 0, stream,
        head_norm_rope_qk_kernel,
        q, ld_q, n_q, q_stride, w_q, k, ld_k, k_stride, w_k,
        head_dim, w_off, eps, apply_norm != 0, positions, rot_dim, theta);
    return cudaGetLastError();
}

static __global__ void head_norm_mrope_kernel(float* x, int ld, int stride, int dim, const float* w, float w_off, float eps,
                                              bool apply_norm, const int32_t* pos_3d, int sec_t, int sec_h, int sec_w,
                                              int rot_dim, float theta) {
    __shared__ float scratch[kWarps];
    __shared__ float normed[kMaxDim];
    const int i = threadIdx.x;
    float* row = x + size_t(blockIdx.x) * ld + size_t(blockIdx.y) * stride;
    float v = i < dim ? row[i] : 0.0f;
    if (apply_norm) {
        const float inv_rms = rsqrtf(block_sum(v * v, scratch) / dim + eps);
        if (i < dim) v *= inv_rms * (w[i] + w_off);
    }
    if (rot_dim != 0) {
        if (i < rot_dim) normed[i] = v;
        __syncthreads();
        const int half = rot_dim / 2;
        if (i < half) {
            const int32_t* p3 = pos_3d + size_t(blockIdx.x) * 3;
            int pos = p3[0];
            if ((i % 3) == 1 && i < sec_h * 3) pos = p3[1];
            else if ((i % 3) == 2 && i < sec_w * 3) pos = p3[2];
            const double exponent = rot_dim == 64 ? -double(i) / 32.0 : -2.0 * i / rot_dim;
            float s, c;
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
            constexpr double kInvTwoPi = 0.159154943091895335768883763372514362;
            const double cycles_raw = double(pos) * exp2(exponent * log2(double(theta))) * kInvTwoPi;
            const float cycles = float(cycles_raw - rint(cycles_raw));
            __sincos2pif(cycles, &s, &c);
#else
            const float inv_freq = float(pow(double(theta), exponent));
            const float angle = pos * inv_freq;
            sincosf(angle, &s, &c);
#endif
            const float y = normed[i + half];
            row[i] = v * c - y * s;
            row[i + half] = y * c + v * s;
        }
    }
    if (i >= rot_dim && i < dim) row[i] = v;
}

int zf_head_rmsnorm_mrope(float* x, int ld, int T, int n_heads, int head_stride, int head_dim, const float* w, float w_off, float eps,
                          int apply_norm, const int32_t* pos_3d, int sec_t, int sec_h, int sec_w, int rot_dim, float theta,
                          cudaStream_t stream) {
    if (T == 0 || n_heads == 0 || (!apply_norm && rot_dim == 0)) return 0;
    head_norm_mrope_kernel<<<dim3(T, n_heads), (head_dim + kWarp - 1) / kWarp * kWarp, 0, stream>>>(
        x, ld, head_stride, head_dim, w, w_off, eps, apply_norm != 0, pos_3d, sec_t, sec_h, sec_w, rot_dim, theta);
    return cudaGetLastError();
}

static __device__ __forceinline__ int quantize(float x, float scale, int lo, int hi) {
    return scale == 0.0f ? 0 : min(hi, max(lo, __float2int_rn(x / scale)));
}

// Q8 rows are only guaranteed 4-byte aligned for dimensions divisible by 4;
// Q4 rows with an odd number of scale groups alternate 2-byte alignment.
static __device__ __forceinline__ unsigned load_word(const uint8_t* src) {
    if ((reinterpret_cast<uintptr_t>(src) & 3u) == 0) return *reinterpret_cast<const unsigned*>(src);
    return unsigned(src[0]) | (unsigned(src[1]) << 8) | (unsigned(src[2]) << 16) | (unsigned(src[3]) << 24);
}

static __device__ __forceinline__ void store_word(uint8_t* dst, unsigned bits) {
    if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0) {
        *reinterpret_cast<unsigned*>(dst) = bits;
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) dst[j] = uint8_t(bits >> (8 * j));
    }
}

static __device__ __forceinline__ float4 load_float4(const float* src, int i, int dim) {
    if (i + 3 < dim && (reinterpret_cast<uintptr_t>(src) & 15u) == 0)
        return reinterpret_cast<const float4*>(src)[i / 4];
    return make_float4(i < dim ? src[i] : 0.0f, i + 1 < dim ? src[i + 1] : 0.0f,
                       i + 2 < dim ? src[i + 2] : 0.0f, i + 3 < dim ? src[i + 3] : 0.0f);
}

static __device__ __forceinline__ float rademacher_sign(int i) {
    const uint32_t h = (uint32_t(i + 1) * 0x9e3779b9u) ^ 0x85ebca6bu;
    return ((h ^ (h >> 16)) & 1u) ? -1.0f : 1.0f;
}

// Independent Rademacher sign sequence for TurboQuant SealKV2-QJL 1-bit residual projection
// (orthogonal 2-stage SRHT U = (FWHT * D_2)(FWHT * D_1) guarantees unbiased inner-product estimator).
static __device__ __forceinline__ float rademacher_sign_qjl(int i) {
    const uint32_t h = (uint32_t(i + 1) * 0xc2b2ae35u) ^ 0x27d4eb2fu;
    return ((h ^ (h >> 15)) & 1u) ? -1.0f : 1.0f;
}

// Independent Rademacher sign sequence D_v for P3.2-D SealKV2.5-PolarQJL Value rotation.
static __device__ __forceinline__ float rademacher_sign_v(int i) {
    const uint32_t h = (uint32_t(i + 1) * 0x7feb352du) ^ 0x846ca68bu;
    return ((h ^ (h >> 16)) & 1u) ? -1.0f : 1.0f;
}

// Orthogonal self-inverse Walsh-Hadamard transform over a warp (lane owns d*32 + lane).
// Uses full dim-point FWHT when dim/32 is a power of 2 (32, 64, 128, 256), else 32-point per group.
template<int MaxParts>
static __device__ __forceinline__ void warp_fwht(float (&v)[MaxParts], int n_parts, int lane) {
    for (int d = 0; d < n_parts; ++d) {
        #pragma unroll
        for (int s = 1; s < kWarp; s <<= 1) {
            const float other = __shfl_xor_sync(kFullWarp, v[d], s);
            v[d] = (lane & s) ? (other - v[d]) : (v[d] + other);
        }
    }
    const bool pow2_parts = (n_parts & (n_parts - 1)) == 0;
    if (pow2_parts && n_parts > 1) {
        for (int s = 1; s < n_parts; s <<= 1) {
            for (int j = 0; j < n_parts; j += 2 * s) {
                for (int k = 0; k < s; ++k) {
                    const float a = v[j + k];
                    const float b = v[j + k + s];
                    v[j + k] = a + b;
                    v[j + k + s] = a - b;
                }
            }
        }
    }
    const float inv_sqrt = rsqrtf(float(pow2_parts ? n_parts * kWarp : kWarp));
    for (int d = 0; d < n_parts; ++d) v[d] *= inv_sqrt;
}

// Zero-spill register-only 8-stage H_256 FWHT fast path for SealKV2.5-PolarQJL (D = 256, n_parts = 8).
// Uses compile-time butterfly indices to prevent local-memory spills; falls back to warp_fwht for other dims.
template<int MaxParts>
static __device__ __forceinline__ void warp_fwht_polar(float (&v)[MaxParts], int n_parts, int lane) {
    if constexpr (MaxParts == 8) {
        if (n_parts == 8) {
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                #pragma unroll
                for (int s = 1; s < kWarp; s <<= 1) {
                    const float other = __shfl_xor_sync(kFullWarp, v[d], s);
                    v[d] = (lane & s) ? (other - v[d]) : (v[d] + other);
                }
            }
            // Stage 6 (stride 1 across parts)
            {
                float a0 = v[0], b0 = v[1]; v[0] = a0 + b0; v[1] = a0 - b0;
                float a1 = v[2], b1 = v[3]; v[2] = a1 + b1; v[3] = a1 - b1;
                float a2 = v[4], b2 = v[5]; v[4] = a2 + b2; v[5] = a2 - b2;
                float a3 = v[6], b3 = v[7]; v[6] = a3 + b3; v[7] = a3 - b3;
            }
            // Stage 7 (stride 2 across parts)
            {
                float a0 = v[0], b0 = v[2]; v[0] = a0 + b0; v[2] = a0 - b0;
                float a1 = v[1], b1 = v[3]; v[1] = a1 + b1; v[3] = a1 - b1;
                float a2 = v[4], b2 = v[6]; v[4] = a2 + b2; v[6] = a2 - b2;
                float a3 = v[5], b3 = v[7]; v[5] = a3 + b3; v[7] = a3 - b3;
            }
            // Stage 8 (stride 4 across parts) + 1/sqrt(256) = 1/16 normalization
            {
                float a0 = v[0], b0 = v[4]; v[0] = (a0 + b0) * 0.0625f; v[4] = (a0 - b0) * 0.0625f;
                float a1 = v[1], b1 = v[5]; v[1] = (a1 + b1) * 0.0625f; v[5] = (a1 - b1) * 0.0625f;
                float a2 = v[2], b2 = v[6]; v[2] = (a2 + b2) * 0.0625f; v[6] = (a2 - b2) * 0.0625f;
                float a3 = v[3], b3 = v[7]; v[3] = (a3 + b3) * 0.0625f; v[7] = (a3 - b3) * 0.0625f;
            }
            return;
        }
    }
    warp_fwht(v, n_parts, lane);
}

template<int MaxParts>
static __device__ __forceinline__ void polar_rotate_k_inplace(float (&v)[MaxParts], int n_parts, int dim, int lane) {
    #pragma unroll
    for (int d = 0; d < MaxParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) v[d] *= rademacher_sign(i);
    }
    warp_fwht_polar(v, n_parts, lane);
}

template<int MaxParts>
static __device__ __forceinline__ void polar_unrotate_v_inplace(float (&v)[MaxParts], int n_parts, int dim, int lane) {
    warp_fwht_polar(v, n_parts, lane);
    #pragma unroll
    for (int d = 0; d < MaxParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) v[d] *= rademacher_sign_v(i);
    }
}

static __device__ __forceinline__ void stage_f16_polar_k(const uint8_t* src, int dim, int lane, float* dst) {
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const __half* h = reinterpret_cast<const __half*>(src);
    float v[kParts];
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        v[d] = (i < dim) ? (__half2float(h[i]) * rademacher_sign(i)) : 0.0f;
    }
    warp_fwht_polar(v, n_parts, lane);
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) dst[i] = v[d];
    }
}

static __device__ __forceinline__ void stage_f16_polar_v(const uint8_t* src, int dim, int lane, float* dst) {
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const __half* h = reinterpret_cast<const __half*>(src);
    float v[kParts];
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        v[d] = (i < dim) ? (__half2float(h[i]) * rademacher_sign_v(i)) : 0.0f;
    }
    warp_fwht_polar(v, n_parts, lane);
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) dst[i] = v[d];
    }
}

static __device__ __forceinline__ void stage_f32_polar_k(const float* src, int dim, int lane, bool round_f16, float* dst) {
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    float v[kParts];
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) {
            const float x = round_f16 ? __half2float(__float2half_rn(src[i])) : src[i];
            v[d] = x * rademacher_sign(i);
        } else {
            v[d] = 0.0f;
        }
    }
    warp_fwht_polar(v, n_parts, lane);
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) dst[i] = v[d];
    }
}

static __device__ __forceinline__ void stage_f32_polar_v(const float* src, int dim, int lane, bool round_f16, float* dst) {
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    float v[kParts];
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) {
            const float x = round_f16 ? __half2float(__float2half_rn(src[i])) : src[i];
            v[d] = x * rademacher_sign_v(i);
        } else {
            v[d] = 0.0f;
        }
    }
    warp_fwht_polar(v, n_parts, lane);
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) dst[i] = v[d];
    }
}

template<int Bits, int MaxParts>
static __device__ __forceinline__ void sealkv_quant_pack_row(const float (&v)[MaxParts], int n_parts, int dim, int lane,
                                                             uint32_t* packed_row, float* scale_out) {
    float sq = 0.0f;
    for (int d = 0; d < n_parts; ++d) sq = fmaf(v[d], v[d], sq);
    const float inv_rms = rsqrtf(warp_sum(sq) / float(dim) + 1e-12f);

    int codes[MaxParts];
    float num = 0.0f, den = 0.0f;
    for (int d = 0; d < n_parts; ++d) {
        const float xn = v[d] * inv_rms;
        int c;
        float rec;
        if constexpr (Bits == 3) {
            c = (xn > kLloyd3Thresholds[0]) + (xn > kLloyd3Thresholds[1]) + (xn > kLloyd3Thresholds[2])
              + (xn > kLloyd3Thresholds[3]) + (xn > kLloyd3Thresholds[4]) + (xn > kLloyd3Thresholds[5])
              + (xn > kLloyd3Thresholds[6]);
            rec = kLloyd3Centroids[c];
        } else {
            c = (xn > kLloyd2Thresholds[0]) + (xn > kLloyd2Thresholds[1]) + (xn > kLloyd2Thresholds[2]);
            rec = kLloyd2Centroids[c];
        }
        codes[d] = c;
        num = fmaf(v[d], rec, num);
        den = fmaf(rec, rec, den);
    }
    num = warp_sum(num);
    den = fmaxf(warp_sum(den), 1e-12f);
    if (lane == 0) *scale_out = num / den;

    for (int d = 0; d < n_parts; ++d) {
        const uint32_t p0 = __ballot_sync(kFullWarp, codes[d] & 1);
        const uint32_t p1 = __ballot_sync(kFullWarp, (codes[d] >> 1) & 1);
        if constexpr (Bits == 3) {
            const uint32_t p2 = __ballot_sync(kFullWarp, (codes[d] >> 2) & 1);
            if (lane == 0) {
                packed_row[d * 3 + 0] = p0;
                packed_row[d * 3 + 1] = p1;
                packed_row[d * 3 + 2] = p2;
            }
        } else {
            if (lane == 0) {
                packed_row[d * 2 + 0] = p0;
                packed_row[d * 2 + 1] = p1;
            }
        }
    }
}

template<int Format>
static __global__ void kv_append_kernel(const float* k, int ld_k, const float* v, int ld_v, const int32_t* slot_mapping,
                                        int n_heads, int dim, size_t row_bytes, uint8_t* k_cache, uint8_t* v_cache) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const bool is_v = blockIdx.z;
    const float* src = (is_v ? v : k) + size_t(t) * (is_v ? ld_v : ld_k) + h * dim;
    uint8_t* dst = (is_v ? v_cache : k_cache) + (size_t(slot_mapping[t]) * n_heads + h) * row_bytes;
    const int i = threadIdx.x;

    if constexpr (Format == ZF_KV_F16) {
        const int d = 2 * i;
        if (d + 1 < dim && (dim & 1) == 0) {
            reinterpret_cast<__half2*>(dst)[i] = __floats2half2_rn(src[d], src[d + 1]);
        } else {
            if (d < dim) reinterpret_cast<__half*>(dst)[d] = __float2half_rn(src[d]);
            if (d + 1 < dim) reinterpret_cast<__half*>(dst)[d + 1] = __float2half_rn(src[d + 1]);
        }
    } else if constexpr (Format == ZF_KV_Q8) {
        const int d = 4 * i;
        const float4 v4 = load_float4(src, d, dim);
        const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
        float magnitude = fmaxf(fmaxf(fabsf(v4.x), fabsf(v4.y)), fmaxf(fabsf(v4.z), fabsf(v4.w)));
        __shared__ float absmax[2];
        magnitude = warp_max(magnitude);
        if ((i & 31) == 0) absmax[i / kWarp] = magnitude;
        __syncthreads();
        const float scale = fmaxf(absmax[0], absmax[1]) / 127.0f;
        if (i == 0) store_word(dst + dim, __float_as_uint(scale));
        unsigned bits = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) bits |= unsigned(quantize(vals[j], scale, -127, 127) & 255) << (8 * j);
        if (d + 3 < dim) store_word(dst + d, bits);
        else {
            for (int j = 0; d + j < dim; ++j) dst[d + j] = uint8_t(bits >> (8 * j));
        }
    } else {
        // Each group of four lanes reduces one 32-element scale, then writes
        // four packed 32-bit nibble words; no byte-wise packing shuffles.
        const int d = i * 8;
        const float4 a = load_float4(src, d, dim), b = load_float4(src, d + 4, dim);
        const float vals[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        float magnitude = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) magnitude = fmaxf(magnitude, fabsf(vals[j]));
        magnitude = fmaxf(magnitude, __shfl_xor_sync(kFullWarp, magnitude, 1));
        magnitude = fmaxf(magnitude, __shfl_xor_sync(kFullWarp, magnitude, 2));
        if (d >= dim) return;
        const float scale = magnitude / 7.0f;
        unsigned bits = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) bits |= unsigned(quantize(vals[j], scale, -8, 7) & 15) << (4 * j);
        store_word(dst + d / 2, bits);
        if ((i & 3) == 0) reinterpret_cast<__half*>(dst + dim / 2)[i / 4] = __float2half_rn(scale);
    }
}

int zf_kv_append(const float* k, int ld_k, const float* v, int ld_v, const int32_t* slot_mapping, int T, int n_kv_heads, int head_dim,
                 int kv_dtype, void* k_cache, void* v_cache, cudaStream_t stream) {
    if (T == 0 || n_kv_heads == 0) return 0;
    const dim3 grid(T, n_kv_heads, 2);
    const size_t bytes = zf_kv_row_bytes(kv_dtype, head_dim);
    auto* kc = static_cast<uint8_t*>(k_cache);
    auto* vc = static_cast<uint8_t*>(v_cache);
    switch (kv_dtype) {
        case ZF_KV_F16:
            kv_append_kernel<ZF_KV_F16><<<grid, kMaxDim / 2, 0, stream>>>(k, ld_k, v, ld_v, slot_mapping, n_kv_heads, head_dim, bytes, kc, vc);
            break;
        case ZF_KV_Q8:
            kv_append_kernel<ZF_KV_Q8><<<grid, kMaxDim / 4, 0, stream>>>(k, ld_k, v, ld_v, slot_mapping, n_kv_heads, head_dim, bytes, kc, vc);
            break;
        case ZF_KV_Q4:
            kv_append_kernel<ZF_KV_Q4><<<grid, kWarp, 0, stream>>>(k, ld_k, v, ld_v, slot_mapping, n_kv_heads, head_dim, bytes, kc, vc);
            break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// Seal every completed 16-token logical block (blk >= 1, closing position p % 16 == 15).
// Read-only on `tail_read`; writes disjoint physical blocks in `k_cache`/`v_cache`.
template<int Bits>
static __global__ void sealkv_seal_kernel(
    const float* k, int ld_k, const float* v, int ld_v, const int32_t* token_seq, const int32_t* token_slot,
    const int32_t* positions, const int32_t* cu_seqlens, const int32_t* block_tables, int max_blocks,
    int window_blocks, int Hkv, int dim, size_t k_blk_bytes, size_t v_blk_bytes,
    const __half* tail_read, uint8_t* k_cache, uint8_t* v_cache) {
    const int t = blockIdx.x;
    const int p_end = positions[t];
    if (p_end < ZF_KV_BLOCK || (p_end % ZF_KV_BLOCK) != ZF_KV_BLOCK - 1) return;

    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int b = token_seq[t];
    const int start = cu_seqlens[b];
    const int slot = token_slot[t];
    const int p_start = p_end - (ZF_KV_BLOCK - 1);
    const int off = t - start;
    const int blk = p_start / ZF_KV_BLOCK;
    const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
    const size_t phys = size_t(block_tables[size_t(slot) * max_blocks + blk_idx]);
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    const __half* tail_k = tail_read + (size_t(slot) * 2 + 0) * half_elems;
    const __half* tail_v = tail_read + (size_t(slot) * 2 + 1) * half_elems;

    __shared__ float blk_buf[ZF_KV_BLOCK][kMaxDim];
    float mu[kParts] = {};
    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        const int rel = off - (ZF_KV_BLOCK - 1) + r;
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            const float val = rel >= 0
                ? __half2float(__float2half_rn(k[size_t(start + rel) * ld_k + size_t(h) * dim + i]))
                : __half2float(tail_k[(size_t(r) * Hkv + h) * dim + i]);
            blk_buf[r][i] = val;
            mu[d] += val;
        }
    }

    uint8_t* k_blk = k_cache + (phys * Hkv + h) * k_blk_bytes;
    __half* k_mu = reinterpret_cast<__half*>(k_blk);
    float* k_scales = reinterpret_cast<float*>(k_blk + size_t(dim) * sizeof(__half));
    uint32_t* k_packed = reinterpret_cast<uint32_t*>(k_blk + size_t(dim) * sizeof(__half) + ZF_KV_BLOCK * sizeof(float));
    for (int d = 0; d < n_parts; ++d) {
        const int i = d * kWarp + lane;
        const __half mh = __float2half_rn(mu[d] * (1.0f / float(ZF_KV_BLOCK)));
        k_mu[i] = mh;
        mu[d] = __half2float(mh);
    }
    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        float vec[kParts];
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            vec[d] = (blk_buf[r][i] - mu[d]) * rademacher_sign(i);
        }
        warp_fwht(vec, n_parts, lane);
        sealkv_quant_pack_row<Bits>(vec, n_parts, dim, lane,
                                    k_packed + size_t(r) * n_parts * Bits, k_scales + r);
    }

    uint8_t* v_blk = v_cache + (phys * Hkv + h) * v_blk_bytes;
    float* v_scales = reinterpret_cast<float*>(v_blk);
    uint32_t* v_packed = reinterpret_cast<uint32_t*>(v_blk + ZF_KV_BLOCK * sizeof(float));
    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        const int rel = off - (ZF_KV_BLOCK - 1) + r;
        float vec[kParts];
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            const float val = rel >= 0
                ? __half2float(__float2half_rn(v[size_t(start + rel) * ld_v + size_t(h) * dim + i]))
                : __half2float(tail_v[(size_t(r) * Hkv + h) * dim + i]);
            vec[d] = val * rademacher_sign(i);
        }
        warp_fwht(vec, n_parts, lane);
        sealkv_quant_pack_row<Bits>(vec, n_parts, dim, lane,
                                    v_packed + size_t(r) * n_parts * Bits, v_scales + r);
    }
}

// SealKV4-NVFP4-K4V2 block sealing:
// K = INT4 offset-binary block mean (8 + D/2 B) + 16 rows of post-RoPE RHT no-global-scale 1x16 NVFP4.
// V = 2-bit Rademacher-FWHT Lloyd-Max bitplanes (identical to SealKV2 V).
static __global__ void sealkv4_seal_kernel(
    const float* k, int ld_k, const float* v, int ld_v, const int32_t* token_seq, const int32_t* token_slot,
    const int32_t* positions, const int32_t* cu_seqlens, const int32_t* block_tables, int max_blocks,
    int window_blocks, int Hkv, int dim, size_t k_blk_bytes, size_t v_blk_bytes,
    const __half* tail_read, uint8_t* k_cache, uint8_t* v_cache) {
    const int t = blockIdx.x;
    const int p_end = positions[t];
    if (p_end < ZF_KV_BLOCK || (p_end % ZF_KV_BLOCK) != ZF_KV_BLOCK - 1) return;

    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int b = token_seq[t];
    const int start = cu_seqlens[b];
    const int slot = token_slot[t];
    const int p_start = p_end - (ZF_KV_BLOCK - 1);
    const int off = t - start;
    const int blk = p_start / ZF_KV_BLOCK;
    const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
    const size_t phys = size_t(block_tables[size_t(slot) * max_blocks + blk_idx]);
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    const __half* tail_k = tail_read + (size_t(slot) * 2 + 0) * half_elems;
    const __half* tail_v = tail_read + (size_t(slot) * 2 + 1) * half_elems;

    __shared__ float blk_buf[ZF_KV_BLOCK][kMaxDim];
    float mu[kParts] = {};
    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        const int rel = off - (ZF_KV_BLOCK - 1) + r;
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            const float val = rel >= 0
                ? __half2float(__float2half_rn(k[size_t(start + rel) * ld_k + size_t(h) * dim + i]))
                : __half2float(tail_k[(size_t(r) * Hkv + h) * dim + i]);
            blk_buf[r][i] = val;
            mu[d] += val;
        }
    }

    float local_min = CUDART_INF_F;
    float local_max = -CUDART_INF_F;
    for (int d = 0; d < n_parts; ++d) {
        mu[d] *= (1.0f / float(ZF_KV_BLOCK));
        local_min = fminf(local_min, mu[d]);
        local_max = fmaxf(local_max, mu[d]);
    }
    const float mu_min = warp_min(local_min);
    const float mu_max = warp_max(local_max);
    const float mu_step = (mu_max > mu_min) ? ((mu_max - mu_min) * (1.0f / 15.0f)) : 0.0f;
    const float inv_mu_step = (mu_step > 0.0f) ? (1.0f / mu_step) : 0.0f;

    uint8_t* k_blk = k_cache + (phys * Hkv + h) * k_blk_bytes;
    float* k_mu_hdr = reinterpret_cast<float*>(k_blk);
    uint8_t* k_mu_nibs = k_blk + 2 * sizeof(float);
    uint8_t* k_rows = k_mu_nibs + size_t(dim) / 2;
    const size_t k_row_bytes = size_t(dim) / 2 + size_t(dim) / 16;
    if (lane == 0) {
        k_mu_hdr[0] = mu_min;
        k_mu_hdr[1] = mu_step;
    }
    for (int d = 0; d < n_parts; ++d) {
        const int q = __float2int_rn(fminf(fmaxf((mu[d] - mu_min) * inv_mu_step, 0.0f), 15.0f));
        const uint32_t qn = uint32_t(q) & 0xFu;
        const uint32_t qn_partner = __shfl_xor_sync(kFullWarp, qn, 1);
        if ((lane & 1) == 0) {
            k_mu_nibs[d * (kWarp / 2) + (lane >> 1)] = uint8_t(qn | (qn_partner << 4));
        }
        mu[d] = fmaf(float(qn), mu_step, mu_min);
    }

    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        float vec[kParts];
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            vec[d] = (blk_buf[r][i] - mu[d]) * rademacher_sign(i);
        }
        warp_fwht(vec, n_parts, lane);
        uint8_t* row_fp4 = k_rows + size_t(r) * k_row_bytes;
        uint8_t* row_scales = row_fp4 + size_t(dim) / 2;
        for (int d = 0; d < n_parts; ++d) {
            // Half-warp (16-lane) absmax for 1x16 no-global-scale NVFP4 block (max representable 448*6 = 2688).
            float amax = fabsf(vec[d]);
            amax = fmaxf(amax, __shfl_xor_sync(kFullWarp, amax, 8));
            amax = fmaxf(amax, __shfl_xor_sync(kFullWarp, amax, 4));
            amax = fmaxf(amax, __shfl_xor_sync(kFullWarp, amax, 2));
            amax = fmaxf(amax, __shfl_xor_sync(kFullWarp, amax, 1));
            const float raw_s = fminf(amax * (1.0f / 6.0f), 448.0f);
            const uint8_t s_e4m3 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(raw_s, __NV_SATFINITE, __NV_E4M3));
            const float s_f = sealkv4_decode_e4m3_f32(s_e4m3);
            const float xn = (s_f > 0.0f) ? (vec[d] / s_f) : 0.0f;
            const uint32_t nib = sealkv4_quant_e2m1_nib(xn);
            const uint32_t nib_partner = __shfl_xor_sync(kFullWarp, nib, 1);
            if ((lane & 1) == 0) {
                row_fp4[d * (kWarp / 2) + (lane >> 1)] = uint8_t(nib | (nib_partner << 4));
            }
            if ((lane & 15) == 0) {
                row_scales[d * 2 + (lane >> 4)] = s_e4m3;
            }
        }
    }

    uint8_t* v_blk = v_cache + (phys * Hkv + h) * v_blk_bytes;
    float* v_scales = reinterpret_cast<float*>(v_blk);
    uint32_t* v_packed = reinterpret_cast<uint32_t*>(v_blk + ZF_KV_BLOCK * sizeof(float));
    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        const int rel = off - (ZF_KV_BLOCK - 1) + r;
        float vec[kParts];
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            const float val = rel >= 0
                ? __half2float(__float2half_rn(v[size_t(start + rel) * ld_v + size_t(h) * dim + i]))
                : __half2float(tail_v[(size_t(r) * Hkv + h) * dim + i]);
            vec[d] = val * rademacher_sign(i);
        }
        warp_fwht(vec, n_parts, lane);
        sealkv_quant_pack_row<2>(vec, n_parts, dim, lane,
                                 v_packed + size_t(r) * n_parts * 2, v_scales + r);
    }
}

// TurboQuant SealKV2-QJL (arXiv:2504.19874, 2.625 bpe, calibration-free):
// K = 16 rows of {__half2(scale_lm, r_norm) + 2-bit Rademacher-FWHT Lloyd-Max + 1-bit unbiased QJL sign residual}
//     (3.125 bpe, NO block mean, 100 B/row = 1600 B/block at D=256).
// V = 2-bit Rademacher-FWHT Lloyd-Max bitplanes (2.125 bpe, 1088 B/block, identical to SealKV2/SealKV4 V).
static __global__ void sealkv2_qjl_seal_kernel(
    const float* k, int ld_k, const float* v, int ld_v, const int32_t* token_seq, const int32_t* token_slot,
    const int32_t* positions, const int32_t* cu_seqlens, const int32_t* block_tables, int max_blocks,
    int window_blocks, int Hkv, int dim, size_t k_blk_bytes, size_t v_blk_bytes,
    const __half* tail_read, int tail_blocks, uint8_t* k_cache, uint8_t* v_cache) {
    const int t = blockIdx.x;
    const int p_end = positions[t];
    if (p_end < ZF_KV_BLOCK || (p_end % ZF_KV_BLOCK) != ZF_KV_BLOCK - 1) return;

    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int b = token_seq[t];
    const int start = cu_seqlens[b];
    const int slot = token_slot[t];
    const int p_start = p_end - (ZF_KV_BLOCK - 1);
    const int off = t - start;
    const int blk = p_start / ZF_KV_BLOCK;
    const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
    const size_t phys = size_t(block_tables[size_t(slot) * max_blocks + blk_idx]);
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    const int ring = (tail_blocks > 1) ? (blk % tail_blocks) : 0;
    const size_t tail_ring_slot = size_t(slot) * size_t(tail_blocks) + size_t(ring);
    const __half* tail_k = tail_read + (tail_ring_slot * 2 + 0) * half_elems;
    const __half* tail_v = tail_read + (tail_ring_slot * 2 + 1) * half_elems;

    uint8_t* k_blk = k_cache + (phys * Hkv + h) * k_blk_bytes;
    __half2* k_meta = reinterpret_cast<__half2*>(k_blk);
    uint32_t* k_packed = reinterpret_cast<uint32_t*>(k_blk + size_t(ZF_KV_BLOCK) * sizeof(__half2));
    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        const int rel = off - (ZF_KV_BLOCK - 1) + r;
        float vec[kParts];
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            const float val = rel >= 0
                ? __half2float(__float2half_rn(k[size_t(start + rel) * ld_k + size_t(h) * dim + i]))
                : __half2float(tail_k[(size_t(r) * Hkv + h) * dim + i]);
            vec[d] = val * rademacher_sign(i);
        }
        warp_fwht(vec, n_parts, lane);

        float sq = 0.0f;
        for (int d = 0; d < n_parts; ++d) sq = fmaf(vec[d], vec[d], sq);
        const float inv_rms = rsqrtf(warp_sum(sq) / float(dim) + 1e-12f);

        int codes[kParts];
        float rec[kParts];
        float num = 0.0f, den = 0.0f;
        for (int d = 0; d < n_parts; ++d) {
            const float xn = vec[d] * inv_rms;
            const int c = (xn > kLloyd2Thresholds[0]) + (xn > kLloyd2Thresholds[1]) + (xn > kLloyd2Thresholds[2]);
            codes[d] = c;
            rec[d] = kLloyd2Centroids[c];
            num = fmaf(vec[d], rec[d], num);
            den = fmaf(rec[d], rec[d], den);
        }
        const float scale_lm_raw = warp_sum(num) / fmaxf(warp_sum(den), 1e-12f);
        const float scale_lm = __half2float(__float2half_rn(fminf(fmaxf(scale_lm_raw, -65504.0f), 65504.0f)));

        float res_sq = 0.0f;
        float qjl[kParts];
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            const float res = vec[d] - scale_lm * rec[d];
            res_sq = fmaf(res, res, res_sq);
            qjl[d] = res * rademacher_sign_qjl(i);
        }
        const float r_norm = fminf(sqrtf(fmaxf(warp_sum(res_sq), 0.0f)), 65504.0f);
        warp_fwht(qjl, n_parts, lane);

        if (lane == 0) {
            k_meta[r] = __floats2half2_rn(scale_lm, r_norm);
        }
        uint32_t* row_out = k_packed + size_t(r) * n_parts * 3;
        for (int d = 0; d < n_parts; ++d) {
            const uint32_t p0 = __ballot_sync(kFullWarp, codes[d] & 1);
            const uint32_t p1 = __ballot_sync(kFullWarp, (codes[d] >> 1) & 1);
            const uint32_t p2 = __ballot_sync(kFullWarp, qjl[d] >= 0.0f);
            if (lane == 0) {
                row_out[d * 3 + 0] = p0;
                row_out[d * 3 + 1] = p1;
                row_out[d * 3 + 2] = p2;
            }
        }
    }

    uint8_t* v_blk = v_cache + (phys * Hkv + h) * v_blk_bytes;
    float* v_scales = reinterpret_cast<float*>(v_blk);
    uint32_t* v_packed = reinterpret_cast<uint32_t*>(v_blk + ZF_KV_BLOCK * sizeof(float));
    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        const int rel = off - (ZF_KV_BLOCK - 1) + r;
        float vec[kParts];
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            const float val = rel >= 0
                ? __half2float(__float2half_rn(v[size_t(start + rel) * ld_v + size_t(h) * dim + i]))
                : __half2float(tail_v[(size_t(r) * Hkv + h) * dim + i]);
            vec[d] = val * rademacher_sign(i);
        }
        warp_fwht(vec, n_parts, lane);
        sealkv_quant_pack_row<2>(vec, n_parts, dim, lane,
                                 v_packed + size_t(r) * n_parts * 2, v_scales + r);
    }
}

// P3.2-D SealKV2.5-PolarQJL (2.59375 bpe mean, 3,320 B/tok, 3.242 GiB @ 1M ctx):
// K = 16 rows of {__half2(scale_lm, r_norm) + 2-bit Rademacher(D_k)-FWHT Lloyd-Max + 1-bit unbiased QJL sign residual}
//     (3.125 bpe, 1600 B/block at D=256).
// V = 16 x __half scale + 16 rows of 2-bit Rademacher(D_v)-FWHT Gaussian Lloyd-Max bitplanes
//     (2.0625 bpe, 1056 B/block at D=256). Read path stays in rotated space (0 per-token V FWHT!).
static __global__ void sealkv25_polar_seal_kernel(
    const float* k, int ld_k, const float* v, int ld_v, const int32_t* token_seq, const int32_t* token_slot,
    const int32_t* positions, const int32_t* cu_seqlens, const int32_t* block_tables, int max_blocks,
    int window_blocks, int Hkv, int dim, size_t k_blk_bytes, size_t v_blk_bytes,
    const __half* tail_read, int tail_blocks, uint8_t* k_cache, uint8_t* v_cache) {
    const int t = blockIdx.x;
    const int p_end = positions[t];
    if (p_end < ZF_KV_BLOCK || (p_end % ZF_KV_BLOCK) != ZF_KV_BLOCK - 1) return;

    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int b = token_seq[t];
    const int start = cu_seqlens[b];
    const int slot = token_slot[t];
    const int p_start = p_end - (ZF_KV_BLOCK - 1);
    const int off = t - start;
    const int blk = p_start / ZF_KV_BLOCK;
    const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
    const size_t phys = size_t(block_tables[size_t(slot) * max_blocks + blk_idx]);
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    const int ring = (tail_blocks > 1) ? (blk % tail_blocks) : 0;
    const size_t tail_ring_slot = size_t(slot) * size_t(tail_blocks) + size_t(ring);
    const __half* tail_k = tail_read + (tail_ring_slot * 2 + 0) * half_elems;
    const __half* tail_v = tail_read + (tail_ring_slot * 2 + 1) * half_elems;

    uint8_t* k_blk = k_cache + (phys * Hkv + h) * k_blk_bytes;
    __half2* k_meta = reinterpret_cast<__half2*>(k_blk);
    uint32_t* k_packed = reinterpret_cast<uint32_t*>(k_blk + size_t(ZF_KV_BLOCK) * sizeof(__half2));
    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        const int rel = off - (ZF_KV_BLOCK - 1) + r;
        float vec[kParts];
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) {
                const float val = rel >= 0
                    ? __half2float(__float2half_rn(k[size_t(start + rel) * ld_k + size_t(h) * dim + i]))
                    : __half2float(tail_k[(size_t(r) * Hkv + h) * dim + i]);
                vec[d] = val * rademacher_sign(i);
            } else {
                vec[d] = 0.0f;
            }
        }
        warp_fwht_polar(vec, n_parts, lane);

        float sq = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            if (d * kWarp + lane < dim) sq = fmaf(vec[d], vec[d], sq);
        }
        const float inv_rms = rsqrtf(warp_sum(sq) / float(dim) + 1e-12f);

        int codes[kParts];
        float rec[kParts];
        float num = 0.0f, den = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            if (d * kWarp + lane < dim) {
                const float xn = vec[d] * inv_rms;
                const int c = (xn > kLloyd2Thresholds[0]) + (xn > kLloyd2Thresholds[1]) + (xn > kLloyd2Thresholds[2]);
                codes[d] = c;
                rec[d] = kLloyd2Centroids[c];
                num = fmaf(vec[d], rec[d], num);
                den = fmaf(rec[d], rec[d], den);
            } else {
                codes[d] = 0;
                rec[d] = 0.0f;
            }
        }
        const float scale_lm_raw = warp_sum(num) / fmaxf(warp_sum(den), 1e-12f);
        const float scale_lm = __half2float(__float2half_rn(fminf(fmaxf(scale_lm_raw, -65504.0f), 65504.0f)));

        float res_sq = 0.0f;
        float qjl[kParts];
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) {
                const float res = vec[d] - scale_lm * rec[d];
                res_sq = fmaf(res, res, res_sq);
                qjl[d] = res * rademacher_sign_qjl(i);
            } else {
                qjl[d] = 0.0f;
            }
        }
        const float r_norm = fminf(sqrtf(fmaxf(warp_sum(res_sq), 0.0f)), 65504.0f);
        warp_fwht_polar(qjl, n_parts, lane);

        if (lane == 0) {
            k_meta[r] = __floats2half2_rn(scale_lm, r_norm);
        }
        uint32_t* row_out = k_packed + size_t(r) * n_parts * 3;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            if (d < n_parts) {
                const uint32_t p0 = __ballot_sync(kFullWarp, codes[d] & 1);
                const uint32_t p1 = __ballot_sync(kFullWarp, (codes[d] >> 1) & 1);
                const uint32_t p2 = __ballot_sync(kFullWarp, qjl[d] >= 0.0f);
                if (lane == 0) {
                    row_out[d * 3 + 0] = p0;
                    row_out[d * 3 + 1] = p1;
                    row_out[d * 3 + 2] = p2;
                }
            }
        }
    }

    uint8_t* v_blk = v_cache + (phys * Hkv + h) * v_blk_bytes;
    __half* v_scales = reinterpret_cast<__half*>(v_blk);
    uint32_t* v_packed = reinterpret_cast<uint32_t*>(v_blk + ZF_KV_BLOCK * sizeof(__half));
    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        const int rel = off - (ZF_KV_BLOCK - 1) + r;
        float vec[kParts];
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) {
                const float val = rel >= 0
                    ? __half2float(__float2half_rn(v[size_t(start + rel) * ld_v + size_t(h) * dim + i]))
                    : __half2float(tail_v[(size_t(r) * Hkv + h) * dim + i]);
                vec[d] = val * rademacher_sign_v(i);
            } else {
                vec[d] = 0.0f;
            }
        }
        warp_fwht_polar(vec, n_parts, lane);

        float sq = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            if (d * kWarp + lane < dim) sq = fmaf(vec[d], vec[d], sq);
        }
        const float inv_rms = rsqrtf(warp_sum(sq) / float(dim) + 1e-12f);

        int codes[kParts];
        float num = 0.0f, den = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            if (d * kWarp + lane < dim) {
                const float xn = vec[d] * inv_rms;
                const int c = (xn > kLloyd2Thresholds[0]) + (xn > kLloyd2Thresholds[1]) + (xn > kLloyd2Thresholds[2]);
                const float rec = kLloyd2Centroids[c];
                codes[d] = c;
                num = fmaf(vec[d], rec, num);
                den = fmaf(rec, rec, den);
            } else {
                codes[d] = 0;
            }
        }
        const float scale_v = warp_sum(num) / fmaxf(warp_sum(den), 1e-12f);
        if (lane == 0) {
            v_scales[r] = __float2half_rn(fminf(fmaxf(scale_v, -65504.0f), 65504.0f));
        }
        uint32_t* row_out = v_packed + size_t(r) * n_parts * 2;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            if (d < n_parts) {
                const uint32_t p0 = __ballot_sync(kFullWarp, codes[d] & 1);
                const uint32_t p1 = __ballot_sync(kFullWarp, (codes[d] >> 1) & 1);
                if (lane == 0) {
                    row_out[d * 2 + 0] = p0;
                    row_out[d * 2 + 1] = p1;
                }
            }
        }
    }
}

// Update per-sequence FP16 sink (logical block 0) and active unsealed tail staging buffers,
// plus optional speculative verification prefixes for `restore_prefix`.
// When `tail_blocks > 1` (SealKV2-QJL recent-64 FP16 residual window), maintains a `tail_blocks`-block
// ring `[max(1, final_hi - (W-1)) .. final_hi]` indexed by `blk % W` with zero aliasing even in-place.
static __global__ void sealkv_update_staging_kernel(
    const float* k, int ld_k, const float* v, int ld_v, const int32_t* positions, const int32_t* cu_seqlens,
    const int32_t* slot_ids, int Hkv, int dim, const __half* sink_read, __half* sink_write,
    const __half* tail_read, __half* tail_write, __half* tail_prefixes, int prefix_count, int tail_blocks) {
    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    if (i >= dim) return;
    const int start = cu_seqlens[b];
    const int count = cu_seqlens[b + 1] - start;
    if (count == 0) return;

    const int slot = slot_ids[b];
    const int p0 = positions[start];
    const int p_last = p0 + count - 1;
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    const __half zero_h = __float2half_rn(0.0f);

    const __half* sk_r = sink_read + (size_t(slot) * 2 + 0) * half_elems;
    const __half* sv_r = sink_read + (size_t(slot) * 2 + 1) * half_elems;
    __half* sk_w = sink_write + (size_t(slot) * 2 + 0) * half_elems;
    __half* sv_w = sink_write + (size_t(slot) * 2 + 1) * half_elems;
    if (sink_read != sink_write) {
        for (int r = 0; r < ZF_KV_BLOCK; ++r) {
            const size_t idx = (size_t(r) * Hkv + h) * dim + i;
            sk_w[idx] = sk_r[idx];
            sv_w[idx] = sv_r[idx];
        }
    }
    if (p0 < ZF_KV_BLOCK) {
        const int lim = min(count, ZF_KV_BLOCK - p0);
        for (int j = 0; j < lim; ++j) {
            const size_t dst_idx = (size_t(p0 + j) * Hkv + h) * dim + i;
            sk_w[dst_idx] = __float2half_rn(k[size_t(start + j) * ld_k + size_t(h) * dim + i]);
            sv_w[dst_idx] = __float2half_rn(v[size_t(start + j) * ld_v + size_t(h) * dim + i]);
        }
    }

    if (tail_blocks > 1) {
        if (tail_prefixes != nullptr && prefix_count > 0) {
            const int n_pref = min(prefix_count, count - 1);
            for (int acc = 0; acc < n_pref; ++acc) {
                const int last_p = p0 + acc;
                const int acc_hi = last_p / ZF_KV_BLOCK;
                const size_t pref_base = (size_t(slot) * size_t(prefix_count) + size_t(acc)) * size_t(tail_blocks);
                for (int w = 0; w < tail_blocks; ++w) {
                    const int blk = acc_hi - w;
                    if (blk < 1) continue;
                    const int ring = blk % tail_blocks;
                    const int blk_start = blk * ZF_KV_BLOCK;
                    const size_t src_slot = size_t(slot) * size_t(tail_blocks) + size_t(ring);
                    const __half* src_k = tail_read + (src_slot * 2 + 0) * half_elems;
                    const __half* src_v = tail_read + (src_slot * 2 + 1) * half_elems;
                    __half* pk = tail_prefixes + ((pref_base + size_t(ring)) * 2 + 0) * half_elems;
                    __half* pv = tail_prefixes + ((pref_base + size_t(ring)) * 2 + 1) * half_elems;
                    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
                        const int pos = blk_start + r;
                        __half vk = zero_h, vv = zero_h;
                        if (pos <= last_p) {
                            const int rel = pos - p0;
                            if (rel >= 0) {
                                vk = __float2half_rn(k[size_t(start + rel) * ld_k + size_t(h) * dim + i]);
                                vv = __float2half_rn(v[size_t(start + rel) * ld_v + size_t(h) * dim + i]);
                            } else {
                                const size_t idx = (size_t(r) * Hkv + h) * dim + i;
                                vk = src_k[idx];
                                vv = src_v[idx];
                            }
                        }
                        const size_t idx = (size_t(r) * Hkv + h) * dim + i;
                        pk[idx] = vk;
                        pv[idx] = vv;
                    }
                }
            }
        }
        const int final_hi = p_last / ZF_KV_BLOCK;
        for (int w = 0; w < tail_blocks; ++w) {
            const int blk = final_hi - w;
            if (blk < 1) continue;
            const int ring = blk % tail_blocks;
            const int blk_start = blk * ZF_KV_BLOCK;
            const size_t ring_slot = size_t(slot) * size_t(tail_blocks) + size_t(ring);
            const __half* src_k = tail_read + (ring_slot * 2 + 0) * half_elems;
            const __half* src_v = tail_read + (ring_slot * 2 + 1) * half_elems;
            __half* dst_k = tail_write + (ring_slot * 2 + 0) * half_elems;
            __half* dst_v = tail_write + (ring_slot * 2 + 1) * half_elems;
            for (int r = 0; r < ZF_KV_BLOCK; ++r) {
                const int pos = blk_start + r;
                __half vk = zero_h, vv = zero_h;
                if (pos <= p_last) {
                    const int rel = pos - p0;
                    if (rel >= 0) {
                        vk = __float2half_rn(k[size_t(start + rel) * ld_k + size_t(h) * dim + i]);
                        vv = __float2half_rn(v[size_t(start + rel) * ld_v + size_t(h) * dim + i]);
                    } else {
                        const size_t idx = (size_t(r) * Hkv + h) * dim + i;
                        vk = src_k[idx];
                        vv = src_v[idx];
                    }
                }
                const size_t idx = (size_t(r) * Hkv + h) * dim + i;
                dst_k[idx] = vk;
                dst_v[idx] = vv;
            }
        }
        return;
    }

    const __half* tk_r = tail_read + (size_t(slot) * 2 + 0) * half_elems;
    const __half* tv_r = tail_read + (size_t(slot) * 2 + 1) * half_elems;
    __half* tk_w = tail_write + (size_t(slot) * 2 + 0) * half_elems;
    __half* tv_w = tail_write + (size_t(slot) * 2 + 1) * half_elems;

    __half old_k[ZF_KV_BLOCK];
    __half old_v[ZF_KV_BLOCK];
    const bool need_old = (p0 >= ZF_KV_BLOCK) && ((p0 % ZF_KV_BLOCK) != 0);
    if (need_old) {
        for (int r = 0; r < ZF_KV_BLOCK; ++r) {
            const size_t idx = (size_t(r) * Hkv + h) * dim + i;
            old_k[r] = tk_r[idx];
            old_v[r] = tv_r[idx];
        }
    }

    if (tail_prefixes != nullptr && prefix_count > 0) {
        const int n_pref = min(prefix_count, count - 1);
        for (int acc = 0; acc < n_pref; ++acc) {
            const int last_p = p0 + acc;
            const int rem = (last_p + 1) % ZF_KV_BLOCK;
            const int blk_start = last_p + 1 - rem;
            __half* pk = tail_prefixes + ((size_t(slot) * prefix_count + acc) * 2 + 0) * half_elems;
            __half* pv = tail_prefixes + ((size_t(slot) * prefix_count + acc) * 2 + 1) * half_elems;
            for (int r = 0; r < ZF_KV_BLOCK; ++r) {
                __half vk = zero_h, vv = zero_h;
                if (blk_start >= ZF_KV_BLOCK && r < rem) {
                    const int rel = blk_start + r - p0;
                    if (rel >= 0) {
                        vk = __float2half_rn(k[size_t(start + rel) * ld_k + size_t(h) * dim + i]);
                        vv = __float2half_rn(v[size_t(start + rel) * ld_v + size_t(h) * dim + i]);
                    } else if (need_old) {
                        vk = old_k[r];
                        vv = old_v[r];
                    }
                }
                const size_t idx = (size_t(r) * Hkv + h) * dim + i;
                pk[idx] = vk;
                pv[idx] = vv;
            }
        }
    }

    const int rem = (p_last + 1) % ZF_KV_BLOCK;
    const int blk_start = p_last + 1 - rem;
    for (int r = 0; r < ZF_KV_BLOCK; ++r) {
        __half vk = zero_h, vv = zero_h;
        if (blk_start >= ZF_KV_BLOCK && r < rem) {
            const int rel = blk_start + r - p0;
            if (rel >= 0) {
                vk = __float2half_rn(k[size_t(start + rel) * ld_k + size_t(h) * dim + i]);
                vv = __float2half_rn(v[size_t(start + rel) * ld_v + size_t(h) * dim + i]);
            } else if (need_old) {
                vk = old_k[r];
                vv = old_v[r];
            }
        }
        const size_t idx = (size_t(r) * Hkv + h) * dim + i;
        tk_w[idx] = vk;
        tv_w[idx] = vv;
    }
}

int zf_kv_append_sealkv(const float* k, int ld_k, const float* v, int ld_v, const int32_t* token_seq, const int32_t* token_slot,
                        const int32_t* positions, const int32_t* cu_seqlens, const int32_t* slot_ids, const int32_t* block_tables,
                        int max_blocks, int window_blocks, int B, int T, int n_kv_heads, int head_dim, int kv_dtype, void* k_cache,
                        void* v_cache, const void* sink_read, void* sink_write, const void* tail_read, void* tail_write,
                        void* tail_prefixes, int prefix_count, cudaStream_t stream) {
    if (T == 0 || B == 0 || n_kv_heads == 0) return 0;
    const size_t k_blk_bytes = zf_kv_k_block_bytes(kv_dtype, head_dim);
    const size_t v_blk_bytes = zf_kv_v_block_bytes(kv_dtype, head_dim);
    auto* kc = static_cast<uint8_t*>(k_cache);
    auto* vc = static_cast<uint8_t*>(v_cache);
    const auto* tr = static_cast<const __half*>(tail_read);
    const int tail_blocks = sealkv_tail_blocks_for(kv_dtype);
    if (kv_dtype == ZF_KV_SEALKV3) {
        sealkv_seal_kernel<3><<<dim3(T, n_kv_heads), kWarp, 0, stream>>>(
            k, ld_k, v, ld_v, token_seq, token_slot, positions, cu_seqlens, block_tables, max_blocks,
            window_blocks, n_kv_heads, head_dim, k_blk_bytes, v_blk_bytes, tr, kc, vc);
    } else if (kv_dtype == ZF_KV_SEALKV2) {
        sealkv_seal_kernel<2><<<dim3(T, n_kv_heads), kWarp, 0, stream>>>(
            k, ld_k, v, ld_v, token_seq, token_slot, positions, cu_seqlens, block_tables, max_blocks,
            window_blocks, n_kv_heads, head_dim, k_blk_bytes, v_blk_bytes, tr, kc, vc);
    } else if (kv_dtype == ZF_KV_SEALKV4) {
        sealkv4_seal_kernel<<<dim3(T, n_kv_heads), kWarp, 0, stream>>>(
            k, ld_k, v, ld_v, token_seq, token_slot, positions, cu_seqlens, block_tables, max_blocks,
            window_blocks, n_kv_heads, head_dim, k_blk_bytes, v_blk_bytes, tr, kc, vc);
    } else if (kv_dtype == ZF_KV_SEALKV2_QJL) {
        sealkv2_qjl_seal_kernel<<<dim3(T, n_kv_heads), kWarp, 0, stream>>>(
            k, ld_k, v, ld_v, token_seq, token_slot, positions, cu_seqlens, block_tables, max_blocks,
            window_blocks, n_kv_heads, head_dim, k_blk_bytes, v_blk_bytes, tr, tail_blocks, kc, vc);
    } else if (kv_dtype == ZF_KV_SEALKV25_POLAR) {
        sealkv25_polar_seal_kernel<<<dim3(T, n_kv_heads), kWarp, 0, stream>>>(
            k, ld_k, v, ld_v, token_seq, token_slot, positions, cu_seqlens, block_tables, max_blocks,
            window_blocks, n_kv_heads, head_dim, k_blk_bytes, v_blk_bytes, tr, tail_blocks, kc, vc);
    } else {
        return cudaErrorInvalidValue;
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const int threads = (head_dim + kWarp - 1) / kWarp * kWarp;
    sealkv_update_staging_kernel<<<dim3(B, n_kv_heads), threads, 0, stream>>>(
        k, ld_k, v, ld_v, positions, cu_seqlens, slot_ids, n_kv_heads, head_dim,
        static_cast<const __half*>(sink_read), static_cast<__half*>(sink_write),
        tr, static_cast<__half*>(tail_write), static_cast<__half*>(tail_prefixes), prefix_count, tail_blocks);
    return cudaGetLastError();
}

static __device__ __forceinline__ size_t physical_slot_win(const int32_t* table, int pos, int window_blocks) {
    const int blk = pos / ZF_KV_BLOCK;
    const int idx = window_blocks > 0 ? (blk % window_blocks) : blk;
    return size_t(table[idx]) * ZF_KV_BLOCK + pos % ZF_KV_BLOCK;
}

static __device__ __forceinline__ int window_min_pos(int pos, int window_blocks) {
    if (window_blocks <= 0) return 0;
    const int blk_end = pos / ZF_KV_BLOCK + 1;
    return blk_end > window_blocks ? (blk_end - window_blocks) * ZF_KV_BLOCK : 0;
}

// Vector loads convert each selected cache row to shared FP32 exactly once.
// Warps consuming the row subsequently use dimension-strided, bank-conflict-free
// accesses. Q4 scale loads are one per group of 32 values, Q8 one per row.
template<int Format>
static __device__ __forceinline__ void stage_kv(const uint8_t* row, int dim, int lane, float* dst) {
    if constexpr (Format == ZF_KV_F16) {
        for (int i = lane * 2; i < dim; i += kWarp * 2) {
            if (i + 1 < dim && (dim & 1) == 0) {
                const float2 xy = __half22float2(reinterpret_cast<const __half2*>(row)[i / 2]);
                reinterpret_cast<float2*>(dst)[i / 2] = xy;
            } else {
                dst[i] = __half2float(reinterpret_cast<const __half*>(row)[i]);
                if (i + 1 < dim) dst[i + 1] = __half2float(reinterpret_cast<const __half*>(row)[i + 1]);
            }
        }
    } else if constexpr (Format == ZF_KV_Q8) {
        const float scale = __shfl_sync(kFullWarp, lane == 0 ? __uint_as_float(load_word(row + dim)) : 0.0f, 0);
        for (int i = lane * 4; i < dim; i += kWarp * 4) {
            if (i + 3 < dim) {
                const unsigned bits = load_word(row + i);
                reinterpret_cast<float4*>(dst)[i / 4] = make_float4(
                    int8_t(bits) * scale, int8_t(bits >> 8) * scale,
                    int8_t(bits >> 16) * scale, int8_t(bits >> 24) * scale);
            } else {
                for (int j = i; j < dim; ++j) dst[j] = int8_t(row[j]) * scale;
            }
        }
    } else {
        const int i = lane * 8;
        const float own_scale = (lane & 3) == 0 && i < dim
            ? __half2float(reinterpret_cast<const __half*>(row + dim / 2)[i / kWarp]) : 0.0f;
        const float scale = __shfl_sync(kFullWarp, own_scale, lane & ~3);
        if (i < dim) {
            const unsigned bits = load_word(row + i / 2);
            float vals[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) vals[j] = (int((bits >> (4 * j)) & 15u) ^ 8) - 8;
            reinterpret_cast<float4*>(dst)[i / 4] = make_float4(vals[0] * scale, vals[1] * scale, vals[2] * scale, vals[3] * scale);
            reinterpret_cast<float4*>(dst)[i / 4 + 1] = make_float4(vals[4] * scale, vals[5] * scale, vals[6] * scale, vals[7] * scale);
        }
    }
}

template<int Bits, bool HasMean>
static __device__ __forceinline__ void stage_sealkv(const uint8_t* blk_ptr, int in_blk, int dim, int lane, float* dst) {
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const __half* mu_ptr = HasMean ? reinterpret_cast<const __half*>(blk_ptr) : nullptr;
    const uint8_t* body = HasMean ? (blk_ptr + size_t(dim) * sizeof(__half)) : blk_ptr;
    const float scale = reinterpret_cast<const float*>(body)[in_blk];
    const uint32_t* packed_row =
        reinterpret_cast<const uint32_t*>(body + ZF_KV_BLOCK * sizeof(float)) + size_t(in_blk) * n_parts * Bits;

    float v[kParts];
    for (int d = 0; d < n_parts; ++d) {
        const uint32_t p0 = packed_row[d * Bits + 0];
        const uint32_t p1 = packed_row[d * Bits + 1];
        int idx = int((p0 >> lane) & 1u) | (int((p1 >> lane) & 1u) << 1);
        if constexpr (Bits == 3) {
            const uint32_t p2 = packed_row[d * 3 + 2];
            idx |= int((p2 >> lane) & 1u) << 2;
            v[d] = kLloyd3Centroids[idx] * scale;
        } else {
            v[d] = kLloyd2Centroids[idx] * scale;
        }
    }
    warp_fwht(v, n_parts, lane);
    for (int d = 0; d < n_parts; ++d) {
        const int i = d * kWarp + lane;
        float val = v[d] * rademacher_sign(i);
        if constexpr (HasMean) val += __half2float(mu_ptr[i]);
        dst[i] = val;
    }
}

static __device__ __forceinline__ void stage_sealkv4_k(const uint8_t* blk_ptr, int in_blk, int dim, int lane, float* dst) {
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const float* mu_hdr = reinterpret_cast<const float*>(blk_ptr);
    const float mu_min = mu_hdr[0];
    const float mu_step = mu_hdr[1];
    const uint8_t* mu_nibs = blk_ptr + 2 * sizeof(float);
    const size_t k_row_bytes = size_t(dim) / 2 + size_t(dim) / 16;
    const uint8_t* row_fp4 = mu_nibs + size_t(dim) / 2 + size_t(in_blk) * k_row_bytes;
    const uint8_t* row_scales = row_fp4 + size_t(dim) / 2;

    float v[kParts];
    for (int d = 0; d < n_parts; ++d) {
        const float gs = sealkv4_decode_e4m3_f32(row_scales[d * 2 + (lane >> 4)]);
        const uint8_t byte = row_fp4[d * (kWarp / 2) + (lane >> 1)];
        const float2 p = sealkv4_decode_e2m1x2_f2(byte);
        v[d] = ((lane & 1) == 0 ? p.x : p.y) * gs;
    }
    warp_fwht(v, n_parts, lane);
    for (int d = 0; d < n_parts; ++d) {
        const int i = d * kWarp + lane;
        const uint8_t mbyte = mu_nibs[i >> 1];
        const uint32_t mnib = ((i & 1) == 0) ? (uint32_t(mbyte) & 0xFu) : ((uint32_t(mbyte) >> 4) & 0xFu);
        const float mu = fmaf(float(mnib), mu_step, mu_min);
        dst[i] = fmaf(v[d], rademacher_sign(i), mu);
    }
}

// TurboQuant SealKV2-QJL K decode: 2-bit Rademacher-FWHT Lloyd-Max + 1-bit unbiased QJL residual
// with exact scale sqrt(pi / 2) * r_norm / sqrt(dim) (`1.2533141373f * r_norm * rsqrtf(float(dim))`).
static __device__ __forceinline__ void stage_sealkv2_qjl_k(
    const uint8_t* blk_ptr, int in_blk, int dim, int lane, float* dst) {
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const __half2 meta = reinterpret_cast<const __half2*>(blk_ptr)[in_blk];
    const float2 mf = __half22float2(meta);
    const float s_lm = mf.x;
    const float r_norm = mf.y;
    const float qjl_scale = 1.2533141373f * r_norm * rsqrtf(float(dim));
    const uint32_t* packed_row =
        reinterpret_cast<const uint32_t*>(blk_ptr + size_t(ZF_KV_BLOCK) * sizeof(__half2))
        + size_t(in_blk) * n_parts * 3;

    float v_mse[kParts];
    float v_qjl[kParts];
    for (int d = 0; d < n_parts; ++d) {
        const uint32_t p0 = packed_row[d * 3 + 0];
        const uint32_t p1 = packed_row[d * 3 + 1];
        const uint32_t p2 = packed_row[d * 3 + 2];
        const int idx = int((p0 >> lane) & 1u) | (int((p1 >> lane) & 1u) << 1);
        v_mse[d] = kLloyd2Centroids[idx] * s_lm;
        v_qjl[d] = ((p2 >> lane) & 1u) ? qjl_scale : -qjl_scale;
    }
    warp_fwht(v_qjl, n_parts, lane);
    for (int d = 0; d < n_parts; ++d) {
        const int i = d * kWarp + lane;
        v_mse[d] = fmaf(v_qjl[d], rademacher_sign_qjl(i), v_mse[d]);
    }
    warp_fwht(v_mse, n_parts, lane);
    for (int d = 0; d < n_parts; ++d) {
        const int i = d * kWarp + lane;
        dst[i] = v_mse[d] * rademacher_sign(i);
    }
}

// P3.2-D SealKV2.5-PolarQJL K decode in rotated space (k' = H*D_k*k):
// Unpacks 2-bit Lloyd-Max + 1-bit unbiased QJL residual with ONE FWHT (skips inverse K FWHT!).
static __device__ __forceinline__ void stage_sealkv25_polar_k(
    const uint8_t* blk_ptr, int in_blk, int dim, int lane, float* dst) {
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const __half2 meta = reinterpret_cast<const __half2*>(blk_ptr)[in_blk];
    const float2 mf = __half22float2(meta);
    const float s_lm = mf.x;
    const float r_norm = mf.y;
    const float qjl_scale = 1.2533141373f * r_norm * rsqrtf(float(dim));
    const uint32_t* packed_row =
        reinterpret_cast<const uint32_t*>(blk_ptr + size_t(ZF_KV_BLOCK) * sizeof(__half2))
        + size_t(in_blk) * n_parts * 3;

    float v_mse[kParts];
    float v_qjl[kParts];
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        if (d < n_parts) {
            const uint32_t p0 = packed_row[d * 3 + 0];
            const uint32_t p1 = packed_row[d * 3 + 1];
            const uint32_t p2 = packed_row[d * 3 + 2];
            const int idx = int((p0 >> lane) & 1u) | (int((p1 >> lane) & 1u) << 1);
            v_mse[d] = kLloyd2Centroids[idx] * s_lm;
            v_qjl[d] = ((p2 >> lane) & 1u) ? qjl_scale : -qjl_scale;
        } else {
            v_mse[d] = 0.0f;
            v_qjl[d] = 0.0f;
        }
    }
    warp_fwht_polar(v_qjl, n_parts, lane);
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) {
            dst[i] = fmaf(v_qjl[d], rademacher_sign_qjl(i), v_mse[d]);
        }
    }
}

// P3.2-D SealKV2.5-PolarQJL V decode in rotated space (v' = H*D_v*v):
// Direct 2-bit Gaussian Lloyd-Max register dequantization with ZERO per-token FWHT!
static __device__ __forceinline__ void stage_sealkv25_polar_v(
    const uint8_t* blk_ptr, int in_blk, int dim, int lane, float* dst) {
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    const float scale = __half2float(reinterpret_cast<const __half*>(blk_ptr)[in_blk]);
    const uint32_t* packed_row =
        reinterpret_cast<const uint32_t*>(blk_ptr + ZF_KV_BLOCK * sizeof(__half))
        + size_t(in_blk) * n_parts * 2;

    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) {
            const uint32_t p0 = packed_row[d * 2 + 0];
            const uint32_t p1 = packed_row[d * 2 + 1];
            const int idx = int((p0 >> lane) & 1u) | (int((p1 >> lane) & 1u) << 1);
            dst[i] = kLloyd2Centroids[idx] * scale;
        }
    }
}

template<int Format>
static __device__ __forceinline__ void stage_sealkv_f16_pair(
    const uint8_t* ptr_k, const uint8_t* ptr_v, int dim, int lane, float* dst_k, float* dst_v) {
    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        stage_f16_polar_k(ptr_k, dim, lane, dst_k);
        stage_f16_polar_v(ptr_v, dim, lane, dst_v);
    } else {
        stage_kv<ZF_KV_F16>(ptr_k, dim, lane, dst_k);
        stage_kv<ZF_KV_F16>(ptr_v, dim, lane, dst_v);
    }
}

template<int Format>
static __device__ __forceinline__ void stage_sealkv_f32_pair(
    const float* src_k, const float* src_v, int dim, int lane, bool round_f16, float* dst_k, float* dst_v) {
    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        stage_f32_polar_k(src_k, dim, lane, round_f16, dst_k);
        stage_f32_polar_v(src_v, dim, lane, round_f16, dst_v);
    } else {
        for (int i = lane; i < dim; i += kWarp) {
            dst_k[i] = round_f16 ? __half2float(__float2half_rn(src_k[i])) : src_k[i];
            dst_v[i] = round_f16 ? __half2float(__float2half_rn(src_v[i])) : src_v[i];
        }
    }
}

// Hopper/Blackwell (sm_90+) clustered paged attention: partitions selected positions across

// eight CTAs via Distributed Shared Memory (DSM) without global scratch or a second launch.
// Dynamic cluster dimensions via cudaLaunchKernelEx allow this kernel to coexist with
// Ampere/Ada (sm_80/sm_86/sm_89) code inside a single multi-arch fatbin.
constexpr int kSplits = 8;
namespace cg = cooperative_groups;

template<int Format, bool PreviewP1 = false>
__global__ static void attn_paged_kernel_cluster(
    const float* q, int ld_q, int q_stride, const float* gate, int ld_gate, int gate_stride,
    const uint8_t* k_cache, const uint8_t* v_cache, size_t k_stride_bytes, size_t v_stride_bytes,
    const int32_t* tables, int max_blocks, int window_blocks, const int32_t* token_seq, const int32_t* token_slot,
    const int32_t* cu_seqlens, const int32_t* positions, const int32_t* sel, const int32_t* nsel, int sel_cap,
    int ratio, int Hq, int Hkv, int dim, float scale, const __half* sealkv_sink, const __half* sealkv_tail,
    const __half* sealkv_tail_prefixes, int prefix_count,
    int tail_blocks, const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ __align__(16) float tile_k[kWarps][kMaxDim];
    __shared__ __align__(16) float tile_v[kWarps][kMaxDim];
    __shared__ float part_max[kWarps], part_sum[kWarps];
    __shared__ float weight[kSplits];
    cg::cluster_group cluster = cg::this_cluster();
    const int split = cluster.block_rank();
    const int t = blockIdx.x / kSplits;
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const int heads_per_kv = Hq / Hkv;
    const int groups_per_kv = (heads_per_kv + kWarps - 1) / kWarps;
    const int kh = blockIdx.y / groups_per_kv;
    const int local_head = (blockIdx.y % groups_per_kv) * kWarps + warp;
    const int h = kh * heads_per_kv + local_head;
    const bool valid_head = local_head < heads_per_kv;
    const int b = token_seq[t];
    const int slot = token_slot[t];
    const int pos_t = positions[t];
    const int length = pos_t + 1;
    constexpr bool kIsSeal = (Format == ZF_KV_SEALKV3 || Format == ZF_KV_SEALKV2 || Format == ZF_KV_SEALKV4
                           || Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    constexpr bool kIsRing = (Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    const int min_pos = window_min_pos(pos_t, window_blocks);
    const int sink_len = (kIsSeal && sealkv_sink && min_pos > 0) ? ZF_KV_BLOCK : 0;
    const int tail = sel ? length / ratio * ratio : min_pos;
    const int selected = sel ? nsel[t] * ratio : 0;
    const int attend = sink_len + selected + length - tail;
    const int32_t* table = tables + size_t(slot) * max_blocks;
    const int seq_start = PreviewP1 ? cu_seqlens[b] : 0;
    const int seq_count = PreviewP1 ? (cu_seqlens[b + 1] - seq_start) : 0;
    const int rel_t = PreviewP1 ? (t - seq_start) : 0;
    const int p_last = PreviewP1 ? positions[seq_start + seq_count - 1] : pos_t;
    const bool use_tail_pref = PreviewP1 && (rel_t + 1 < seq_count) && (sealkv_tail_prefixes != nullptr) && (rel_t < prefix_count);
    const int tail_blk = kIsSeal
        ? ((PreviewP1 && !use_tail_pref) ? ((p_last + 1) / ZF_KV_BLOCK) : (length / ZF_KV_BLOCK))
        : -1;
    const int qjl_tail_hi = kIsRing
        ? ((PreviewP1 && !use_tail_pref) ? (p_last / ZF_KV_BLOCK) : (pos_t / ZF_KV_BLOCK))
        : -1;
    const int qjl_tail_lo = kIsRing ? max(1, qjl_tail_hi - (tail_blocks - 1)) : -1;
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    constexpr int kParts = kMaxDim / kWarp;
    float qv[kParts], accum[kParts] = {};
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        qv[d] = valid_head && i < dim ? q[size_t(t) * ld_q + h * q_stride + i] : 0.0f;
    }
    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        if (valid_head) polar_rotate_k_inplace(qv, dim / kWarp, dim, lane);
    }

    float row_max = -CUDART_INF_F, row_sum = 0.0f;
    for (int base = split; base < attend; base += kSplits * kWarps) {
        const int n = base + warp * kSplits;
        if (n < attend) {
            if constexpr (kIsSeal) {
                int pos = 0;
                if (lane == 0) {
                    if (n < sink_len) {
                        pos = n;
                    } else {
                        const int m = n - sink_len;
                        pos = m < selected ? sel[size_t(t) * sel_cap + m / ratio] * ratio + m % ratio : tail + m - selected;
                    }
                }
                pos = __shfl_sync(kFullWarp, pos, 0);
                const int blk = pos / ZF_KV_BLOCK;
                const int in_blk = pos % ZF_KV_BLOCK;
                const bool in_tail = (kIsRing && tail_blocks > 1)
                    ? (blk >= qjl_tail_lo && blk <= qjl_tail_hi)
                    : (blk == tail_blk);
                if constexpr (PreviewP1) {
                    if (pos == pos_t && current_k != nullptr) {
                        const size_t off = size_t(t) * ld_kv + kh * dim;
                        stage_sealkv_f32_pair<Format>(current_k + off, current_v + off, dim, lane, true, tile_k[warp], tile_v[warp]);
                    } else if (blk == 0) {
                        const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k,
                                                      reinterpret_cast<const uint8_t*>(sealkv_sink) + off_v,
                                                      dim, lane, tile_k[warp], tile_v[warp]);
                    } else if (in_tail) {
                        const __half* tail_src = use_tail_pref ? sealkv_tail_prefixes : sealkv_tail;
                        const size_t base_slot = use_tail_pref
                            ? (size_t(slot) * size_t(prefix_count) + size_t(rel_t))
                            : size_t(slot);
                        const size_t ring_slot = (kIsRing && tail_blocks > 1)
                            ? (base_slot * size_t(tail_blocks) + size_t(blk % tail_blocks))
                            : base_slot;
                        const size_t off_k = ((ring_slot * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        const size_t off_v = ((ring_slot * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(tail_src) + off_k,
                                                      reinterpret_cast<const uint8_t*>(tail_src) + off_v,
                                                      dim, lane, tile_k[warp], tile_v[warp]);
                    } else {
                        const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
                        const size_t phys = size_t(table[blk_idx]);
                        constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
                        if constexpr (Format == ZF_KV_SEALKV4) {
                            stage_sealkv4_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else if constexpr (Format == ZF_KV_SEALKV2_QJL) {
                            stage_sealkv2_qjl_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                            stage_sealkv25_polar_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else {
                            stage_sealkv<kBits, true>(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        }
                        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                            stage_sealkv25_polar_v(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, tile_v[warp]);
                        } else {
                            stage_sealkv<kBits, false>(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, tile_v[warp]);
                        }
                    }
                } else {
                    if (blk == 0) {
                        const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k,
                                                      reinterpret_cast<const uint8_t*>(sealkv_sink) + off_v,
                                                      dim, lane, tile_k[warp], tile_v[warp]);
                    } else if (in_tail) {
                        const int start = cu_seqlens[b];
                        const int rel = pos - positions[start];
                        if (current_k && rel >= 0) {
                            const size_t off = size_t(start + rel) * ld_kv + kh * dim;
                            stage_sealkv_f32_pair<Format>(current_k + off, current_v + off, dim, lane, true, tile_k[warp], tile_v[warp]);
                        } else {
                            const size_t ring_slot = (kIsRing && tail_blocks > 1)
                                ? (size_t(slot) * size_t(tail_blocks) + size_t(blk % tail_blocks))
                                : size_t(slot);
                            const size_t off_k = ((ring_slot * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                            const size_t off_v = ((ring_slot * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                            stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k,
                                                          reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v,
                                                          dim, lane, tile_k[warp], tile_v[warp]);
                        }
                    } else {
                        const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
                        const size_t phys = size_t(table[blk_idx]);
                        constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
                        if constexpr (Format == ZF_KV_SEALKV4) {
                            stage_sealkv4_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else if constexpr (Format == ZF_KV_SEALKV2_QJL) {
                            stage_sealkv2_qjl_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                            stage_sealkv25_polar_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else {
                            stage_sealkv<kBits, true>(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        }
                        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                            stage_sealkv25_polar_v(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, tile_v[warp]);
                        } else {
                            stage_sealkv<kBits, false>(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, tile_v[warp]);
                        }
                    }
                }

            } else {
                if constexpr (PreviewP1) {
                    int pos = 0;
                    if (lane == 0) {
                        pos = n < selected ? sel[size_t(t) * sel_cap + n / ratio] * ratio + n % ratio : tail + n - selected;
                    }
                    pos = __shfl_sync(kFullWarp, pos, 0);
                    if (pos == pos_t && current_k != nullptr) {
                        const size_t off = size_t(t) * ld_kv + kh * dim;
                        for (int i = lane; i < dim; i += kWarp) {
                            if constexpr (Format == ZF_KV_F16) {
                                tile_k[warp][i] = __half2float(__float2half_rn(current_k[off + i]));
                                tile_v[warp][i] = __half2float(__float2half_rn(current_v[off + i]));
                            } else {
                                tile_k[warp][i] = current_k[off + i];
                                tile_v[warp][i] = current_v[off + i];
                            }
                        }
                    } else {
                        size_t offset = 0;
                        if (lane == 0) {
                            offset = (physical_slot_win(table, pos, window_blocks) * Hkv + kh) * k_stride_bytes;
                        }
                        offset = __shfl_sync(kFullWarp, static_cast<unsigned long long>(offset), 0);
                        stage_kv<Format>(k_cache + offset, dim, lane, tile_k[warp]);
                        stage_kv<Format>(v_cache + offset, dim, lane, tile_v[warp]);
                    }
                } else {
                    size_t offset = 0;
                    if (lane == 0) {
                        const int pos = n < selected ? sel[size_t(t) * sel_cap + n / ratio] * ratio + n % ratio : tail + n - selected;
                        offset = (physical_slot_win(table, pos, window_blocks) * Hkv + kh) * k_stride_bytes;
                    }
                    offset = __shfl_sync(kFullWarp, static_cast<unsigned long long>(offset), 0);
                    stage_kv<Format>(k_cache + offset, dim, lane, tile_k[warp]);
                    stage_kv<Format>(v_cache + offset, dim, lane, tile_v[warp]);
                }
            }
        }
        __syncthreads();
        if (valid_head) {
            const int rows = min(kWarps, (attend - base + kSplits - 1) / kSplits);
            for (int r = 0; r < rows; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < kParts; ++d) {
                    const int i = d * kWarp + lane;
                    if (i < dim) dot = fmaf(qv[d], tile_k[r][i], dot);
                }
                dot = warp_sum(dot);
                float alpha = 0.0f, beta = 0.0f;
                if (lane == 0) {
                    dot *= scale;
                    const float next_max = fmaxf(row_max, dot);
                    alpha = expf(row_max - next_max);
                    beta = expf(dot - next_max);
                    row_sum = row_sum * alpha + beta;
                    row_max = next_max;
                }
                alpha = __shfl_sync(kFullWarp, alpha, 0);
                beta = __shfl_sync(kFullWarp, beta, 0);
                #pragma unroll
                for (int d = 0; d < kParts; ++d) {
                    const int i = d * kWarp + lane;
                    if (i < dim) accum[d] = fmaf(beta, tile_v[r][i], accum[d] * alpha);
                }
            }
        }
        __syncthreads();
    }
    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        if (valid_head) polar_unrotate_v_inplace(accum, dim / kWarp, dim, lane);
    }
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) tile_k[warp][i] = accum[d];
    }
    if (lane == 0) {
        part_max[warp] = row_max;
        part_sum[warp] = row_sum;
    }
    cluster.sync();

    const int merge_head = (blockIdx.y % groups_per_kv) * kWarps + split;
    if (merge_head < heads_per_kv) {
        if (threadIdx.x == 0) {
            float maxima[kSplits], sums[kSplits], max_val = -CUDART_INF_F;
            #pragma unroll
            for (int j = 0; j < kSplits; ++j) {
                maxima[j] = *cluster.map_shared_rank(part_max + split, j);
                sums[j] = *cluster.map_shared_rank(part_sum + split, j);
                max_val = fmaxf(max_val, maxima[j]);
            }
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < kSplits; ++j) {
                weight[j] = sums[j] > 0.0f ? expf(maxima[j] - max_val) : 0.0f;
                sum += weight[j] * sums[j];
            }
            if (sum > 0.0f) {
                #pragma unroll
                for (int j = 0; j < kSplits; ++j) weight[j] /= sum;
            }
        }
        __syncthreads();
        const int i = threadIdx.x;
        if (i < dim) {
            float value = 0.0f;
            #pragma unroll
            for (int j = 0; j < kSplits; ++j) {
                const float* vec = cluster.map_shared_rank(tile_k[split], j);
                value = fmaf(weight[j], vec[i], value);
            }
            const int q_head = kh * heads_per_kv + merge_head;
            if (gate) value /= 1.0f + expf(-gate[size_t(t) * ld_gate + q_head * gate_stride + i]);
            out[size_t(t) * ld_out + q_head * dim + i] = value;
        }
    }
    cluster.sync();
#else
    // Never launched on < sm_90; zf_attn_paged routes Ampere/Ada to attn_paged_kernel_nocluster.
    (void)q; (void)ld_q; (void)q_stride; (void)gate; (void)ld_gate; (void)gate_stride;
    (void)k_cache; (void)v_cache; (void)k_stride_bytes; (void)v_stride_bytes;
    (void)tables; (void)max_blocks; (void)window_blocks; (void)token_seq; (void)token_slot;
    (void)cu_seqlens; (void)positions; (void)sel; (void)nsel; (void)sel_cap;
    (void)ratio; (void)Hq; (void)Hkv; (void)dim; (void)scale; (void)sealkv_sink; (void)sealkv_tail;
    (void)sealkv_tail_prefixes; (void)prefix_count;
    (void)tail_blocks; (void)current_k; (void)current_v; (void)ld_kv; (void)out; (void)ld_out;
#endif
}

// Ampere (sm_80/sm_86) & Ada (sm_89) single-CTA paged attention: eight warps cooperatively stage
// eight KV rows per tile and reuse K/V across all eight Q heads per KV head with zero DSM/clusters.
template<int Format, bool PreviewP1 = false>
__global__ static void attn_paged_kernel_nocluster(
    const float* q, int ld_q, int q_stride, const float* gate, int ld_gate, int gate_stride,
    const uint8_t* k_cache, const uint8_t* v_cache, size_t k_stride_bytes, size_t v_stride_bytes,
    const int32_t* tables, int max_blocks, int window_blocks, const int32_t* token_seq, const int32_t* token_slot,
    const int32_t* cu_seqlens, const int32_t* positions, const int32_t* sel, const int32_t* nsel, int sel_cap,
    int ratio, int Hq, int Hkv, int dim, float scale, const __half* sealkv_sink, const __half* sealkv_tail,
    const __half* sealkv_tail_prefixes, int prefix_count,
    int tail_blocks, const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out) {
    __shared__ __align__(16) float tile_k[kWarps][kMaxDim];
    __shared__ __align__(16) float tile_v[kWarps][kMaxDim];
    const int t = blockIdx.x;
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const int heads_per_kv = Hq / Hkv;
    const int groups_per_kv = (heads_per_kv + kWarps - 1) / kWarps;
    const int kh = blockIdx.y / groups_per_kv;
    const int local_head = (blockIdx.y % groups_per_kv) * kWarps + warp;
    const int h = kh * heads_per_kv + local_head;
    const bool valid_head = local_head < heads_per_kv;
    const int b = token_seq[t];
    const int slot = token_slot[t];
    const int pos_t = positions[t];
    const int length = pos_t + 1;
    constexpr bool kIsSeal = (Format == ZF_KV_SEALKV3 || Format == ZF_KV_SEALKV2 || Format == ZF_KV_SEALKV4
                           || Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    constexpr bool kIsRing = (Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    const int min_pos = window_min_pos(pos_t, window_blocks);
    const int sink_len = (kIsSeal && sealkv_sink && min_pos > 0) ? ZF_KV_BLOCK : 0;
    const int tail = sel ? length / ratio * ratio : min_pos;
    const int selected = sel ? nsel[t] * ratio : 0;
    const int attend = sink_len + selected + length - tail;
    const int32_t* table = tables + size_t(slot) * max_blocks;
    const int seq_start = PreviewP1 ? cu_seqlens[b] : 0;
    const int seq_count = PreviewP1 ? (cu_seqlens[b + 1] - seq_start) : 0;
    const int rel_t = PreviewP1 ? (t - seq_start) : 0;
    const int p_last = PreviewP1 ? positions[seq_start + seq_count - 1] : pos_t;
    const bool use_tail_pref = PreviewP1 && (rel_t + 1 < seq_count) && (sealkv_tail_prefixes != nullptr) && (rel_t < prefix_count);
    const int tail_blk = kIsSeal
        ? ((PreviewP1 && !use_tail_pref) ? ((p_last + 1) / ZF_KV_BLOCK) : (length / ZF_KV_BLOCK))
        : -1;
    const int qjl_tail_hi = kIsRing
        ? ((PreviewP1 && !use_tail_pref) ? (p_last / ZF_KV_BLOCK) : (pos_t / ZF_KV_BLOCK))
        : -1;
    const int qjl_tail_lo = kIsRing ? max(1, qjl_tail_hi - (tail_blocks - 1)) : -1;
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    constexpr int kParts = kMaxDim / kWarp;
    float qv[kParts], accum[kParts] = {};
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        qv[d] = valid_head && i < dim ? q[size_t(t) * ld_q + h * q_stride + i] : 0.0f;
    }
    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        if (valid_head) polar_rotate_k_inplace(qv, dim / kWarp, dim, lane);
    }

    float row_max = -CUDART_INF_F, row_sum = 0.0f;
    for (int base = 0; base < attend; base += kWarps) {
        const int n = base + warp;
        if (n < attend) {
            if constexpr (kIsSeal) {
                int pos = 0;
                if (lane == 0) {
                    if (n < sink_len) {
                        pos = n;
                    } else {
                        const int m = n - sink_len;
                        pos = m < selected ? sel[size_t(t) * sel_cap + m / ratio] * ratio + m % ratio : tail + m - selected;
                    }
                }
                pos = __shfl_sync(kFullWarp, pos, 0);
                const int blk = pos / ZF_KV_BLOCK;
                const int in_blk = pos % ZF_KV_BLOCK;
                const bool in_tail = (kIsRing && tail_blocks > 1)
                    ? (blk >= qjl_tail_lo && blk <= qjl_tail_hi)
                    : (blk == tail_blk);
                if constexpr (PreviewP1) {
                    if (pos == pos_t && current_k != nullptr) {
                        const size_t off = size_t(t) * ld_kv + kh * dim;
                        stage_sealkv_f32_pair<Format>(current_k + off, current_v + off, dim, lane, true, tile_k[warp], tile_v[warp]);
                    } else if (blk == 0) {
                        const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k,
                                                      reinterpret_cast<const uint8_t*>(sealkv_sink) + off_v,
                                                      dim, lane, tile_k[warp], tile_v[warp]);
                    } else if (in_tail) {
                        const __half* tail_src = use_tail_pref ? sealkv_tail_prefixes : sealkv_tail;
                        const size_t base_slot = use_tail_pref
                            ? (size_t(slot) * size_t(prefix_count) + size_t(rel_t))
                            : size_t(slot);
                        const size_t ring_slot = (kIsRing && tail_blocks > 1)
                            ? (base_slot * size_t(tail_blocks) + size_t(blk % tail_blocks))
                            : base_slot;
                        const size_t off_k = ((ring_slot * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        const size_t off_v = ((ring_slot * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(tail_src) + off_k,
                                                      reinterpret_cast<const uint8_t*>(tail_src) + off_v,
                                                      dim, lane, tile_k[warp], tile_v[warp]);
                    } else {
                        const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
                        const size_t phys = size_t(table[blk_idx]);
                        constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
                        if constexpr (Format == ZF_KV_SEALKV4) {
                            stage_sealkv4_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else if constexpr (Format == ZF_KV_SEALKV2_QJL) {
                            stage_sealkv2_qjl_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                            stage_sealkv25_polar_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else {
                            stage_sealkv<kBits, true>(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        }
                        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                            stage_sealkv25_polar_v(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, tile_v[warp]);
                        } else {
                            stage_sealkv<kBits, false>(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, tile_v[warp]);
                        }
                    }
                } else {
                    if (blk == 0) {
                        const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k,
                                                      reinterpret_cast<const uint8_t*>(sealkv_sink) + off_v,
                                                      dim, lane, tile_k[warp], tile_v[warp]);
                    } else if (in_tail) {
                        const int start = cu_seqlens[b];
                        const int rel = pos - positions[start];
                        if (current_k && rel >= 0) {
                            const size_t off = size_t(start + rel) * ld_kv + kh * dim;
                            stage_sealkv_f32_pair<Format>(current_k + off, current_v + off, dim, lane, true, tile_k[warp], tile_v[warp]);
                        } else {
                            const size_t ring_slot = (kIsRing && tail_blocks > 1)
                                ? (size_t(slot) * size_t(tail_blocks) + size_t(blk % tail_blocks))
                                : size_t(slot);
                            const size_t off_k = ((ring_slot * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                            const size_t off_v = ((ring_slot * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                            stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k,
                                                          reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v,
                                                          dim, lane, tile_k[warp], tile_v[warp]);
                        }
                    } else {
                        const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
                        const size_t phys = size_t(table[blk_idx]);
                        constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
                        if constexpr (Format == ZF_KV_SEALKV4) {
                            stage_sealkv4_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else if constexpr (Format == ZF_KV_SEALKV2_QJL) {
                            stage_sealkv2_qjl_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                            stage_sealkv25_polar_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        } else {
                            stage_sealkv<kBits, true>(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                        }
                        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                            stage_sealkv25_polar_v(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, tile_v[warp]);
                        } else {
                            stage_sealkv<kBits, false>(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, tile_v[warp]);
                        }
                    }
                }

            } else {
                if constexpr (PreviewP1) {
                    int pos = 0;
                    if (lane == 0) {
                        pos = n < selected ? sel[size_t(t) * sel_cap + n / ratio] * ratio + n % ratio : tail + n - selected;
                    }
                    pos = __shfl_sync(kFullWarp, pos, 0);
                    if (pos == pos_t && current_k != nullptr) {
                        const size_t off = size_t(t) * ld_kv + kh * dim;
                        for (int i = lane; i < dim; i += kWarp) {
                            if constexpr (Format == ZF_KV_F16) {
                                tile_k[warp][i] = __half2float(__float2half_rn(current_k[off + i]));
                                tile_v[warp][i] = __half2float(__float2half_rn(current_v[off + i]));
                            } else {
                                tile_k[warp][i] = current_k[off + i];
                                tile_v[warp][i] = current_v[off + i];
                            }
                        }
                    } else {
                        size_t offset = 0;
                        if (lane == 0) {
                            offset = (physical_slot_win(table, pos, window_blocks) * Hkv + kh) * k_stride_bytes;
                        }
                        offset = __shfl_sync(kFullWarp, static_cast<unsigned long long>(offset), 0);
                        stage_kv<Format>(k_cache + offset, dim, lane, tile_k[warp]);
                        stage_kv<Format>(v_cache + offset, dim, lane, tile_v[warp]);
                    }
                } else {
                    size_t offset = 0;
                    if (lane == 0) {
                        const int pos = n < selected ? sel[size_t(t) * sel_cap + n / ratio] * ratio + n % ratio : tail + n - selected;
                        offset = (physical_slot_win(table, pos, window_blocks) * Hkv + kh) * k_stride_bytes;
                    }
                    offset = __shfl_sync(kFullWarp, static_cast<unsigned long long>(offset), 0);
                    stage_kv<Format>(k_cache + offset, dim, lane, tile_k[warp]);
                    stage_kv<Format>(v_cache + offset, dim, lane, tile_v[warp]);
                }
            }
        }
        __syncthreads();
        if (valid_head) {
            const int rows = min(kWarps, attend - base);
            for (int r = 0; r < rows; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < kParts; ++d) {
                    const int i = d * kWarp + lane;
                    if (i < dim) dot = fmaf(qv[d], tile_k[r][i], dot);
                }
                dot = warp_sum(dot);
                float alpha = 0.0f, beta = 0.0f;
                if (lane == 0) {
                    dot *= scale;
                    const float next_max = fmaxf(row_max, dot);
                    alpha = expf(row_max - next_max);
                    beta = expf(dot - next_max);
                    row_sum = row_sum * alpha + beta;
                    row_max = next_max;
                }
                alpha = __shfl_sync(kFullWarp, alpha, 0);
                beta = __shfl_sync(kFullWarp, beta, 0);
                #pragma unroll
                for (int d = 0; d < kParts; ++d) {
                    const int i = d * kWarp + lane;
                    if (i < dim) accum[d] = fmaf(beta, tile_v[r][i], accum[d] * alpha);
                }
            }
        }
        __syncthreads();
    }
    if (valid_head) {
        const float inv_sum = __shfl_sync(kFullWarp, row_sum > 0.0f ? (1.0f / row_sum) : 0.0f, 0);
        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
            polar_unrotate_v_inplace(accum, dim / kWarp, dim, lane);
        }
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) {
                float value = accum[d] * inv_sum;
                if (gate) value /= 1.0f + expf(-gate[size_t(t) * ld_gate + h * gate_stride + i]);
                out[size_t(t) * ld_out + h * dim + i] = value;
            }
        }
    }
}

static inline bool zf_attn_use_cluster() {
    if (zf_device_cc_major() < 9) return false;
    static int force_nocluster = -1;
    if (force_nocluster < 0) {
        const char* env = getenv("ZINFER_ATTN_NOCLUSTER");
        force_nocluster = (env && env[0] == '1') ? 1 : 0;
    }
    return force_nocluster == 0;
}

template<int Format, bool PreviewP1 = false>
static inline void launch_attn_paged(
    bool use_cluster, int T, int Hkv, int groups_per_kv,
    const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
    const uint8_t* kc, const uint8_t* vc, size_t kb, size_t vb, const int32_t* block_tables, int max_blocks,
    int window_blocks, const int32_t* token_seq, const int32_t* token_slot, const int32_t* cu_seqlens,
    const int32_t* positions, const int32_t* qsa_sel, const int32_t* qsa_nsel, int sel_cap, int ratio,
    int Hq, int head_dim, float scale, const __half* sk, const __half* st,
    const __half* st_pref, int prefix_count, int tail_blocks,
    const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out, cudaStream_t stream) {
    if (use_cluster) {
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeClusterDimension;
        attrs[0].val.clusterDim.x = kSplits;
        attrs[0].val.clusterDim.y = 1;
        attrs[0].val.clusterDim.z = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(T * kSplits, Hkv * groups_per_kv);
        cfg.blockDim = dim3(kThreads);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, attn_paged_kernel_cluster<Format, PreviewP1>,
                           q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                           window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq, Hkv,
                           head_dim, scale, sk, st, st_pref, prefix_count, tail_blocks, current_k, current_v, ld_kv, out, ld_out);
    } else {
        const dim3 grid(T, Hkv * groups_per_kv);
        attn_paged_kernel_nocluster<Format, PreviewP1><<<grid, kThreads, 0, stream>>>(
            q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
            window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq, Hkv,
            head_dim, scale, sk, st, st_pref, prefix_count, tail_blocks, current_k, current_v, ld_kv, out, ld_out);
    }
}

template<bool PreviewP1>
static int dispatch_attn_paged(
    const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
    const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
    int window_blocks, const int32_t* token_seq, const int32_t* token_slot, const int32_t* cu_seqlens,
    const int32_t* positions, const int32_t* qsa_sel, const int32_t* qsa_nsel, int sel_cap, int ratio, int T,
    int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail,
    const void* sealkv_tail_prefixes, int prefix_count,
    const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out, cudaStream_t stream) {
    if (T == 0 || Hq == 0) return 0;
    const int groups_per_kv = (Hq / Hkv + kWarps - 1) / kWarps;
    const bool use_cluster = zf_attn_use_cluster();
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);
    const auto* sk = static_cast<const __half*>(sealkv_sink);
    const auto* st = static_cast<const __half*>(sealkv_tail);
    const auto* st_pref = static_cast<const __half*>(sealkv_tail_prefixes);
    const int tail_blocks = sealkv_tail_blocks_for(kv_dtype);
    switch (kv_dtype) {
        case ZF_KV_F16: {
            const size_t bytes = zf_kv_row_bytes(kv_dtype, head_dim);
            launch_attn_paged<ZF_KV_F16, PreviewP1>(use_cluster, T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, bytes, bytes, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq,
                head_dim, scale, sk, st, st_pref, prefix_count, 1, current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_Q8: {
            const size_t bytes = zf_kv_row_bytes(kv_dtype, head_dim);
            launch_attn_paged<ZF_KV_Q8, PreviewP1>(use_cluster, T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, bytes, bytes, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq,
                head_dim, scale, sk, st, st_pref, prefix_count, 1, current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_Q4: {
            const size_t bytes = zf_kv_row_bytes(kv_dtype, head_dim);
            launch_attn_paged<ZF_KV_Q4, PreviewP1>(use_cluster, T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, bytes, bytes, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq,
                head_dim, scale, sk, st, st_pref, prefix_count, 1, current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV3: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_paged<ZF_KV_SEALKV3, PreviewP1>(use_cluster, T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq,
                head_dim, scale, sk, st, st_pref, prefix_count, 1, current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV2: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_paged<ZF_KV_SEALKV2, PreviewP1>(use_cluster, T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq,
                head_dim, scale, sk, st, st_pref, prefix_count, 1, current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV4: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_paged<ZF_KV_SEALKV4, PreviewP1>(use_cluster, T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq,
                head_dim, scale, sk, st, st_pref, prefix_count, 1, current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV2_QJL: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_paged<ZF_KV_SEALKV2_QJL, PreviewP1>(use_cluster, T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq,
                head_dim, scale, sk, st, st_pref, prefix_count, tail_blocks, current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV25_POLAR: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_paged<ZF_KV_SEALKV25_POLAR, PreviewP1>(use_cluster, T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq,
                head_dim, scale, sk, st, st_pref, prefix_count, tail_blocks, current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

int zf_attn_paged(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                  const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                  int window_blocks, const int32_t* token_seq, const int32_t* token_slot, const int32_t* cu_seqlens,
                  const int32_t* positions, const int32_t* qsa_sel, const int32_t* qsa_nsel, int sel_cap, int ratio, int T,
                  int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail,
                  const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out, cudaStream_t stream) {
    return dispatch_attn_paged<false>(
        q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, k_cache, v_cache, kv_dtype, block_tables, max_blocks,
        window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, T,
        Hq, Hkv, head_dim, scale, sealkv_sink, sealkv_tail, nullptr, 0, current_k, current_v, ld_kv, out, ld_out, stream);
}

int zf_attn_paged_preview_p1(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                             const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                             int window_blocks, const int32_t* token_seq, const int32_t* token_slot, const int32_t* cu_seqlens,
                             const int32_t* positions, const int32_t* qsa_sel, const int32_t* qsa_nsel, int sel_cap, int ratio, int T,
                             int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail,
                             const void* sealkv_tail_prefixes, int prefix_count,
                             const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out, cudaStream_t stream) {
    return dispatch_attn_paged<true>(
        q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, k_cache, v_cache, kv_dtype, block_tables, max_blocks,
        window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, T,
        Hq, Hkv, head_dim, scale, sealkv_sink, sealkv_tail, sealkv_tail_prefixes, prefix_count,
        current_k, current_v, ld_kv, out, ld_out, stream);
}

// Mission #35: Shared-KV multi-token clustered paged attention for B=1 speculative verify
// (T = 2..8, qsa_sel == nullptr, window_blocks == 0). Groups up to kGroupT = 4 query tokens
// per 8-CTA DSM cluster so SealKV / Q4 / Q8 / F16 KV rows (and FWHT inverse transforms) are
// staged once and reused across all 4 queries in registers (~4x KV bandwidth & FWHT reduction).
// Strictly bit-exact with attn_paged_kernel_cluster even when a group straddles a 16-token
// SealKV block boundary. T == 1 plain decode is never routed here.
template<int Format>
__device__ __forceinline__ void stage_sealkv_pos_warp(
    int pos, int slot, int kh, int b, int tail_blk, int qjl_tail_lo, int qjl_tail_hi, int tail_blocks,
    int dim, int lane,
    const uint8_t* k_cache, const uint8_t* v_cache, size_t k_stride_bytes, size_t v_stride_bytes,
    const int32_t* table, const int32_t* cu_seqlens, const int32_t* positions,
    const __half* sealkv_sink, const __half* sealkv_tail,
    const float* current_k, const float* current_v, int ld_kv,
    int Hkv, float* dst_k, float* dst_v) {
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    const int blk = pos / ZF_KV_BLOCK;
    const int in_blk = pos % ZF_KV_BLOCK;
    constexpr bool kIsRing = (Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    const bool in_tail = (kIsRing && tail_blocks > 1)
        ? (blk >= qjl_tail_lo && blk <= qjl_tail_hi)
        : (blk == tail_blk);
    if (blk == 0) {
        const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
        const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
        stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k,
                                      reinterpret_cast<const uint8_t*>(sealkv_sink) + off_v,
                                      dim, lane, dst_k, dst_v);
    } else if (in_tail) {
        const int start = cu_seqlens[b];
        const int rel = pos - positions[start];
        if (current_k && rel >= 0) {
            const size_t off = size_t(start + rel) * ld_kv + kh * dim;
            stage_sealkv_f32_pair<Format>(current_k + off, current_v + off, dim, lane, true, dst_k, dst_v);
        } else {
            const size_t ring_slot = (kIsRing && tail_blocks > 1)
                ? (size_t(slot) * size_t(tail_blocks) + size_t(blk % tail_blocks))
                : size_t(slot);
            const size_t off_k = ((ring_slot * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
            const size_t off_v = ((ring_slot * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
            stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k,
                                          reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v,
                                          dim, lane, dst_k, dst_v);
        }
    } else {
        const size_t phys = size_t(table[blk]);
        constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
        if constexpr (Format == ZF_KV_SEALKV4) {
            stage_sealkv4_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, dst_k);
        } else if constexpr (Format == ZF_KV_SEALKV2_QJL) {
            stage_sealkv2_qjl_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, dst_k);
        } else if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
            stage_sealkv25_polar_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, dst_k);
        } else {
            stage_sealkv<kBits, true>(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, dst_k);
        }
        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
            stage_sealkv25_polar_v(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, dst_v);
        } else {
            stage_sealkv<kBits, false>(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, dst_v);
        }
    }
}

template<int Format, int kGroupT>
__global__ static void __launch_bounds__(kThreads, 1) attn_paged_kernel_cluster_mt(
    const float* q, int ld_q, int q_stride, const float* gate, int ld_gate, int gate_stride,
    const uint8_t* k_cache, const uint8_t* v_cache, size_t k_stride_bytes, size_t v_stride_bytes,
    const int32_t* tables, int max_blocks, const int32_t* token_seq, const int32_t* token_slot,
    const int32_t* cu_seqlens, const int32_t* positions, int T,
    int Hq, int Hkv, int dim, float scale, const __half* sealkv_sink, const __half* sealkv_tail,
    int tail_blocks, const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ __align__(16) float tile_k[kWarps][kMaxDim];
    __shared__ __align__(16) float tile_v[kWarps][kMaxDim];
    __shared__ float part_max[kWarps], part_sum[kWarps];
    __shared__ float weight[kSplits];
    cg::cluster_group cluster = cg::this_cluster();
    const int split = cluster.block_rank();
    const int group = blockIdx.x / kSplits;
    const int t0 = group * kGroupT;
    const int nt = min(kGroupT, T - t0);
    if (nt <= 0) return;

    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const int heads_per_kv = Hq / Hkv;
    const int groups_per_kv = (heads_per_kv + kWarps - 1) / kWarps;
    const int kh = blockIdx.y / groups_per_kv;
    const int local_head = (blockIdx.y % groups_per_kv) * kWarps + warp;
    const int h = kh * heads_per_kv + local_head;
    const bool valid_head = local_head < heads_per_kv;

    const int b = token_seq[t0];
    const int slot = token_slot[t0];
    const int32_t* table = tables + size_t(slot) * max_blocks;
    constexpr bool kIsSeal = (Format == ZF_KV_SEALKV3 || Format == ZF_KV_SEALKV2 || Format == ZF_KV_SEALKV4
                           || Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    constexpr bool kIsRing = (Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    constexpr int kParts = kMaxDim / kWarp;

    int pos_g[kGroupT];
    int min_pos_g = positions[t0];
    int max_pos_g = min_pos_g;
    #pragma unroll
    for (int gi = 0; gi < kGroupT; ++gi) {
        const int p = (gi < nt) ? positions[t0 + gi] : min_pos_g;
        pos_g[gi] = p;
        if (gi < nt) {
            if (p < min_pos_g) min_pos_g = p;
            if (p > max_pos_g) max_pos_g = p;
        }
    }

    float qv[kGroupT][kParts];
    float accum[kGroupT][kParts];
    float row_max[kGroupT];
    float row_sum[kGroupT];
    #pragma unroll
    for (int gi = 0; gi < kGroupT; ++gi) {
        row_max[gi] = -CUDART_INF_F;
        row_sum[gi] = 0.0f;
        const size_t q_base = (gi < nt) ? (size_t(t0 + gi) * ld_q + h * q_stride) : 0;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            qv[gi][d] = (gi < nt && valid_head && i < dim) ? q[q_base + i] : 0.0f;
            accum[gi][d] = 0.0f;
        }
        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
            if (gi < nt && valid_head) polar_rotate_k_inplace(qv[gi], dim / kWarp, dim, lane);
        }
    }

    const int tail_blk_first = kIsSeal ? ((min_pos_g + 1) / ZF_KV_BLOCK) : -1;
    const int tail_blk_last = kIsSeal ? ((max_pos_g + 1) / ZF_KV_BLOCK) : -1;
    const int qjl_hi_first = kIsRing ? (min_pos_g / ZF_KV_BLOCK) : -1;
    const int qjl_hi_last = kIsRing ? (max_pos_g / ZF_KV_BLOCK) : -1;
    const int qjl_lo_first = kIsRing ? max(1, qjl_hi_first - (tail_blocks - 1)) : -1;
    const int qjl_lo_last = kIsRing ? max(1, qjl_hi_last - (tail_blocks - 1)) : -1;
    const bool qjl_straddle = (kIsRing && tail_blocks > 1)
        ? (qjl_lo_first != qjl_lo_last || qjl_hi_first != qjl_hi_last)
        : (kIsSeal && tail_blk_first != tail_blk_last);
    const int shared_end = qjl_straddle
        ? (((kIsRing && tail_blocks > 1) ? qjl_lo_first : tail_blk_first) * ZF_KV_BLOCK)
        : (min_pos_g + 1);

    // Phase 1: KV positions [0, shared_end) attended identically by every query in the group.
    for (int base = split; base < shared_end; base += kSplits * kWarps) {
        const int pos = base + warp * kSplits;
        if (pos < shared_end) {
            if constexpr (kIsSeal) {
                stage_sealkv_pos_warp<Format>(
                    pos, slot, kh, b, tail_blk_first, qjl_lo_first, qjl_hi_first, tail_blocks,
                    dim, lane, k_cache, v_cache, k_stride_bytes, v_stride_bytes,
                    table, cu_seqlens, positions, sealkv_sink, sealkv_tail,
                    current_k, current_v, ld_kv, Hkv, tile_k[warp], tile_v[warp]);
            } else {
                const size_t offset = (physical_slot_win(table, pos, 0) * Hkv + kh) * k_stride_bytes;
                stage_kv<Format>(k_cache + offset, dim, lane, tile_k[warp]);
                stage_kv<Format>(v_cache + offset, dim, lane, tile_v[warp]);
            }
        }
        __syncthreads();
        if (valid_head) {
            const int rows = min(kWarps, (shared_end - base + kSplits - 1) / kSplits);
            for (int r = 0; r < rows; ++r) {
                float dots[kGroupT];
                #pragma unroll
                for (int gi = 0; gi < kGroupT; ++gi) dots[gi] = 0.0f;
                #pragma unroll
                for (int d = 0; d < kParts; ++d) {
                    const int i = d * kWarp + lane;
                    const float kv = (i < dim) ? tile_k[r][i] : 0.0f;
                    #pragma unroll
                    for (int gi = 0; gi < kGroupT; ++gi) {
                        dots[gi] = fmaf(qv[gi][d], kv, dots[gi]);
                    }
                }
                float alpha[kGroupT], beta[kGroupT];
                #pragma unroll
                for (int gi = 0; gi < kGroupT; ++gi) {
                    float dot = warp_sum(dots[gi]);
                    float a = 0.0f, bw = 0.0f;
                    if (lane == 0 && gi < nt) {
                        dot *= scale;
                        const float next_max = fmaxf(row_max[gi], dot);
                        a = expf(row_max[gi] - next_max);
                        bw = expf(dot - next_max);
                        row_sum[gi] = row_sum[gi] * a + bw;
                        row_max[gi] = next_max;
                    }
                    alpha[gi] = __shfl_sync(kFullWarp, a, 0);
                    beta[gi] = __shfl_sync(kFullWarp, bw, 0);
                }
                #pragma unroll
                for (int d = 0; d < kParts; ++d) {
                    const int i = d * kWarp + lane;
                    const float vv = (i < dim) ? tile_v[r][i] : 0.0f;
                    #pragma unroll
                    for (int gi = 0; gi < kGroupT; ++gi) {
                        accum[gi][d] = fmaf(beta[gi], vv, accum[gi][d] * alpha[gi]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Phase 2: Causal tail [shared_end, pos_g[gi]].
    if (!qjl_straddle) {
        const int rem = max_pos_g + 1 - shared_end;
        for (int base = split; base < rem; base += kSplits * kWarps) {
            const int n = base + warp * kSplits;
            if (n < rem) {
                const int pos = shared_end + n;
                if constexpr (kIsSeal) {
                    stage_sealkv_pos_warp<Format>(
                        pos, slot, kh, b, tail_blk_first, qjl_lo_first, qjl_hi_first, tail_blocks,
                        dim, lane, k_cache, v_cache, k_stride_bytes, v_stride_bytes,
                        table, cu_seqlens, positions, sealkv_sink, sealkv_tail,
                        current_k, current_v, ld_kv, Hkv, tile_k[warp], tile_v[warp]);
                } else {
                    const size_t offset = (physical_slot_win(table, pos, 0) * Hkv + kh) * k_stride_bytes;
                    stage_kv<Format>(k_cache + offset, dim, lane, tile_k[warp]);
                    stage_kv<Format>(v_cache + offset, dim, lane, tile_v[warp]);
                }
            }
            __syncthreads();
            if (valid_head) {
                const int rows = min(kWarps, (rem - base + kSplits - 1) / kSplits);
                for (int r = 0; r < rows; ++r) {
                    const int r_pos = shared_end + base + r * kSplits;
                    float dots[kGroupT];
                    #pragma unroll
                    for (int gi = 0; gi < kGroupT; ++gi) dots[gi] = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < kParts; ++d) {
                        const int i = d * kWarp + lane;
                        const float kv = (i < dim) ? tile_k[r][i] : 0.0f;
                        #pragma unroll
                        for (int gi = 0; gi < kGroupT; ++gi) {
                            dots[gi] = fmaf(qv[gi][d], kv, dots[gi]);
                        }
                    }
                    float alpha[kGroupT], beta[kGroupT];
                    #pragma unroll
                    for (int gi = 0; gi < kGroupT; ++gi) {
                        float dot = warp_sum(dots[gi]);
                        const bool active = (gi < nt) && (r_pos <= pos_g[gi]);
                        float a = 1.0f, bw = 0.0f;
                        if (lane == 0 && active) {
                            dot *= scale;
                            const float next_max = fmaxf(row_max[gi], dot);
                            a = expf(row_max[gi] - next_max);
                            bw = expf(dot - next_max);
                            row_sum[gi] = row_sum[gi] * a + bw;
                            row_max[gi] = next_max;
                        }
                        alpha[gi] = __shfl_sync(kFullWarp, a, 0);
                        beta[gi] = __shfl_sync(kFullWarp, bw, 0);
                    }
                    #pragma unroll
                    for (int d = 0; d < kParts; ++d) {
                        const int i = d * kWarp + lane;
                        const float vv = (i < dim) ? tile_v[r][i] : 0.0f;
                        #pragma unroll
                        for (int gi = 0; gi < kGroupT; ++gi) {
                            accum[gi][d] = fmaf(beta[gi], vv, accum[gi][d] * alpha[gi]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    } else if constexpr (kIsSeal) {
        // Rare SealKV block-boundary straddle (~25% of steps): finish [shared_end..pos_g[gi]] per query
        // with each query's exact tail_blk_gi so reads match attn_paged_kernel_cluster bit-for-bit.
        #pragma unroll
        for (int gi = 0; gi < kGroupT; ++gi) {
            if (gi < nt) {
                const int len_gi = pos_g[gi] + 1;
                const int tail_blk_gi = len_gi / ZF_KV_BLOCK;
                const int qjl_hi_gi = kIsRing ? (pos_g[gi] / ZF_KV_BLOCK) : -1;
                const int qjl_lo_gi = kIsRing ? max(1, qjl_hi_gi - (tail_blocks - 1)) : -1;
                const int rem_gi = len_gi - shared_end;
                for (int base = split; base < rem_gi; base += kSplits * kWarps) {
                    const int n = base + warp * kSplits;
                    if (n < rem_gi) {
                        const int pos = shared_end + n;
                        stage_sealkv_pos_warp<Format>(
                            pos, slot, kh, b, tail_blk_gi, qjl_lo_gi, qjl_hi_gi, tail_blocks,
                            dim, lane, k_cache, v_cache, k_stride_bytes, v_stride_bytes,
                            table, cu_seqlens, positions, sealkv_sink, sealkv_tail,
                            current_k, current_v, ld_kv, Hkv, tile_k[warp], tile_v[warp]);
                    }
                    __syncthreads();
                    if (valid_head) {
                        const int rows = min(kWarps, (rem_gi - base + kSplits - 1) / kSplits);
                        for (int r = 0; r < rows; ++r) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int d = 0; d < kParts; ++d) {
                                const int i = d * kWarp + lane;
                                if (i < dim) dot = fmaf(qv[gi][d], tile_k[r][i], dot);
                            }
                            dot = warp_sum(dot);
                            float a = 0.0f, bw = 0.0f;
                            if (lane == 0) {
                                dot *= scale;
                                const float next_max = fmaxf(row_max[gi], dot);
                                a = expf(row_max[gi] - next_max);
                                bw = expf(dot - next_max);
                                row_sum[gi] = row_sum[gi] * a + bw;
                                row_max[gi] = next_max;
                            }
                            a = __shfl_sync(kFullWarp, a, 0);
                            bw = __shfl_sync(kFullWarp, bw, 0);
                            #pragma unroll
                            for (int d = 0; d < kParts; ++d) {
                                const int i = d * kWarp + lane;
                                if (i < dim) accum[gi][d] = fmaf(bw, tile_v[r][i], accum[gi][d] * a);
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    // DSM cluster merge: unrolled over compile-time gi so accum[kGroupT][kParts] stays 100% in registers.
    const int merge_head = (blockIdx.y % groups_per_kv) * kWarps + split;
    #pragma unroll
    for (int gi = 0; gi < kGroupT; ++gi) {
        if (gi < nt) {
            if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                if (valid_head) polar_unrotate_v_inplace(accum[gi], dim / kWarp, dim, lane);
            }
            #pragma unroll
            for (int d = 0; d < kParts; ++d) {
                const int i = d * kWarp + lane;
                if (i < dim) tile_k[warp][i] = accum[gi][d];
            }
            if (lane == 0) {
                part_max[warp] = row_max[gi];
                part_sum[warp] = row_sum[gi];
            }
            cluster.sync();

            if (merge_head < heads_per_kv) {
                if (threadIdx.x == 0) {
                    float maxima[kSplits], sums[kSplits], max_val = -CUDART_INF_F;
                    #pragma unroll
                    for (int j = 0; j < kSplits; ++j) {
                        maxima[j] = *cluster.map_shared_rank(part_max + split, j);
                        sums[j] = *cluster.map_shared_rank(part_sum + split, j);
                        max_val = fmaxf(max_val, maxima[j]);
                    }
                    float sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < kSplits; ++j) {
                        weight[j] = sums[j] > 0.0f ? expf(maxima[j] - max_val) : 0.0f;
                        sum += weight[j] * sums[j];
                    }
                    if (sum > 0.0f) {
                        #pragma unroll
                        for (int j = 0; j < kSplits; ++j) weight[j] /= sum;
                    }
                }
                __syncthreads();
                const int i = threadIdx.x;
                if (i < dim) {
                    float value = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < kSplits; ++j) {
                        const float* vec = cluster.map_shared_rank(tile_k[split], j);
                        value = fmaf(weight[j], vec[i], value);
                    }
                    const int q_head = kh * heads_per_kv + merge_head;
                    const int t = t0 + gi;
                    if (gate) value /= 1.0f + expf(-gate[size_t(t) * ld_gate + q_head * gate_stride + i]);
                    out[size_t(t) * ld_out + q_head * dim + i] = value;
                }
            }
            cluster.sync();
        }
    }
#else
    (void)q; (void)ld_q; (void)q_stride; (void)gate; (void)ld_gate; (void)gate_stride;
    (void)k_cache; (void)v_cache; (void)k_stride_bytes; (void)v_stride_bytes;
    (void)tables; (void)max_blocks; (void)token_seq; (void)token_slot;
    (void)cu_seqlens; (void)positions; (void)T;
    (void)Hq; (void)Hkv; (void)dim; (void)scale; (void)sealkv_sink; (void)sealkv_tail;
    (void)tail_blocks; (void)current_k; (void)current_v; (void)ld_kv; (void)out; (void)ld_out;
#endif
}

template<int Format>
static inline void launch_attn_paged_mt(
    int T, int Hkv, int groups_per_kv,
    const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
    const uint8_t* kc, const uint8_t* vc, size_t kb, size_t vb, const int32_t* block_tables, int max_blocks,
    const int32_t* token_seq, const int32_t* token_slot, const int32_t* cu_seqlens,
    const int32_t* positions, int Hq, int head_dim, float scale, const __half* sk, const __half* st, int tail_blocks,
    const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out, cudaStream_t stream) {
    constexpr int kGroupT = 4;
    const int n_groups = (T + kGroupT - 1) / kGroupT;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = kSplits;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(n_groups * kSplits, Hkv * groups_per_kv);
    cfg.blockDim = dim3(kThreads);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = attrs;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, attn_paged_kernel_cluster_mt<Format, kGroupT>,
                       q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                       token_seq, token_slot, cu_seqlens, positions, T, Hq, Hkv,
                       head_dim, scale, sk, st, tail_blocks, current_k, current_v, ld_kv, out, ld_out);
}

int zf_attn_paged_mt(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                     const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                     int window_blocks, const int32_t* token_seq, const int32_t* token_slot, const int32_t* cu_seqlens,
                     const int32_t* positions, const int32_t* qsa_sel, const int32_t* qsa_nsel, int sel_cap, int ratio, int T,
                     int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail,
                     const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out, cudaStream_t stream) {
    if (T == 0 || Hq == 0) return 0;
    if (!zf_attn_use_cluster() || T < 2 || T > 8 || qsa_sel != nullptr || window_blocks != 0) {
        return zf_attn_paged(q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride,
                             k_cache, v_cache, kv_dtype, block_tables, max_blocks, window_blocks,
                             token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio,
                             T, Hq, Hkv, head_dim, scale, sealkv_sink, sealkv_tail,
                             current_k, current_v, ld_kv, out, ld_out, stream);
    }
    const int groups_per_kv = (Hq / Hkv + kWarps - 1) / kWarps;
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);
    const auto* sk = static_cast<const __half*>(sealkv_sink);
    const auto* st = static_cast<const __half*>(sealkv_tail);
    const int tail_blocks = sealkv_tail_blocks_for(kv_dtype);
    switch (kv_dtype) {
        case ZF_KV_F16: {
            const size_t bytes = zf_kv_row_bytes(kv_dtype, head_dim);
            launch_attn_paged_mt<ZF_KV_F16>(T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, bytes, bytes, block_tables, max_blocks,
                token_seq, token_slot, cu_seqlens, positions, Hq, head_dim, scale, sk, st, 1,
                current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_Q8: {
            const size_t bytes = zf_kv_row_bytes(kv_dtype, head_dim);
            launch_attn_paged_mt<ZF_KV_Q8>(T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, bytes, bytes, block_tables, max_blocks,
                token_seq, token_slot, cu_seqlens, positions, Hq, head_dim, scale, sk, st, 1,
                current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_Q4: {
            const size_t bytes = zf_kv_row_bytes(kv_dtype, head_dim);
            launch_attn_paged_mt<ZF_KV_Q4>(T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, bytes, bytes, block_tables, max_blocks,
                token_seq, token_slot, cu_seqlens, positions, Hq, head_dim, scale, sk, st, 1,
                current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV3: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_paged_mt<ZF_KV_SEALKV3>(T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                token_seq, token_slot, cu_seqlens, positions, Hq, head_dim, scale, sk, st, 1,
                current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV2: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_paged_mt<ZF_KV_SEALKV2>(T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                token_seq, token_slot, cu_seqlens, positions, Hq, head_dim, scale, sk, st, 1,
                current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV4: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_paged_mt<ZF_KV_SEALKV4>(T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                token_seq, token_slot, cu_seqlens, positions, Hq, head_dim, scale, sk, st, 1,
                current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV2_QJL: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_paged_mt<ZF_KV_SEALKV2_QJL>(T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                token_seq, token_slot, cu_seqlens, positions, Hq,
                head_dim, scale, sk, st, tail_blocks, current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV25_POLAR: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_paged_mt<ZF_KV_SEALKV25_POLAR>(T, Hkv, groups_per_kv,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                token_seq, token_slot, cu_seqlens, positions, Hq,
                head_dim, scale, sk, st, tail_blocks, current_k, current_v, ld_kv, out, ld_out, stream);
            break;
        }
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// Form Q8 pooled indexer keys (`int8_t[dim] + float scale`) directly from the per-sequence
// active tail (`tail_read`) + current batch `k_raw`, eliminating the full-pool `idx_raw` buffer.
static __global__ void index_pool_q8_kernel(
    const float* k_raw, int ld_k, const int32_t* token_seq, const int32_t* token_slot, const int32_t* positions,
    const int32_t* cu_seqlens, const int32_t* tables, int max_blocks, int window_blocks, int dim, int ratio,
    const float* w, float w_off, float eps, int rot_dim, float theta, const float* tail_read, uint8_t* pooled) {
    const int t = blockIdx.x;
    const int p_end = positions[t];
    if (p_end % ratio != ratio - 1) return;

    const int b = token_seq[t];
    const int start = cu_seqlens[b];
    const int slot = token_slot[t];
    const int p_start = p_end - ratio + 1;
    const int off = t - start;
    const int tail_len = ratio - 1;
    const int32_t* table = tables + size_t(slot) * max_blocks;
    const size_t pool_slot = physical_slot_win(table, p_start, window_blocks) / ratio;
    const int d = threadIdx.x;

    float mean = 0.0f;
    if (d < dim) {
        const float* seq_tail = tail_read + size_t(slot) * tail_len * dim;
        if (ratio == 4) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int rel = off - 3 + r;
                mean += rel >= 0 ? k_raw[size_t(start + rel) * ld_k + d] : seq_tail[size_t(r) * dim + d];
            }
            mean *= 0.25f;
        } else {
            for (int r = 0; r < ratio; ++r) {
                const int rel = off - (ratio - 1) + r;
                mean += rel >= 0 ? k_raw[size_t(start + rel) * ld_k + d] : seq_tail[size_t(r) * dim + d];
            }
            mean /= float(ratio);
        }
    }
    __shared__ float scratch[kWarps];
    __shared__ float normed[kMaxDim];
    __shared__ float out_vec[kMaxDim];
    norm_rope_store(mean, dim, w, w_off, eps, true, p_start, rot_dim, theta, scratch, normed, out_vec);
    __syncthreads();

    const float val = d < dim ? out_vec[d] : 0.0f;
    const float absmax = block_max(fabsf(val), scratch);
    const float scale = absmax / 127.0f;
    uint8_t* dst = pooled + pool_slot * (size_t(dim) + sizeof(float));
    if (d < dim) dst[d] = uint8_t(int8_t(quantize(val, scale, -127, 127)));
    if (d == 0) store_word(dst + dim, __float_as_uint(scale));
}

// Update the per-sequence FP32 active tail (`[max_seqs][ratio - 1][idx_dim]`) and capture
// proper verification prefixes when `tail_prefixes != nullptr`.
static __global__ void index_tail_update_kernel(
    const float* k_raw, int ld_k, const int32_t* positions, const int32_t* cu_seqlens, const int32_t* slot_ids,
    int dim, int ratio, const float* tail_read, float* tail_write, float* tail_prefixes, int prefix_count) {
    const int b = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const int start = cu_seqlens[b];
    const int count = cu_seqlens[b + 1] - start;
    if (count == 0) return;

    const int slot = slot_ids[b];
    const int p0 = positions[start];
    const int tail_len = ratio - 1;
    const float* r_ptr = tail_read + size_t(slot) * tail_len * dim;
    float* w_ptr = tail_write + size_t(slot) * tail_len * dim;

    float old_tail[ZF_KV_BLOCK];
    for (int r = 0; r < tail_len; ++r) old_tail[r] = r_ptr[size_t(r) * dim + d];

    if (tail_prefixes != nullptr && prefix_count > 0) {
        const int n_pref = min(prefix_count, count - 1);
        for (int acc = 0; acc < n_pref; ++acc) {
            const int last_p = p0 + acc;
            const int rem = (last_p + 1) % ratio;
            const int base_p = last_p + 1 - rem;
            float* p_ptr = tail_prefixes + (size_t(slot) * prefix_count + acc) * tail_len * dim;
            for (int r = 0; r < tail_len; ++r) {
                float val = 0.0f;
                if (r < rem) {
                    const int rel = base_p + r - p0;
                    val = rel >= 0 ? k_raw[size_t(start + rel) * ld_k + d] : old_tail[r];
                }
                p_ptr[size_t(r) * dim + d] = val;
            }
        }
    }

    const int p_last = p0 + count - 1;
    const int rem = (p_last + 1) % ratio;
    const int base_p = p_last + 1 - rem;
    for (int r = 0; r < tail_len; ++r) {
        float val = 0.0f;
        if (r < rem) {
            const int rel = base_p + r - p0;
            val = rel >= 0 ? k_raw[size_t(start + rel) * ld_k + d] : old_tail[r];
        }
        w_ptr[size_t(r) * dim + d] = val;
    }
}

int zf_qsa_index_append(const float* k_raw, int ld_k, const int32_t* token_seq, const int32_t* token_slot, const int32_t* positions,
                        const int32_t* cu_seqlens, const int32_t* slot_ids, const int32_t* block_tables, int max_blocks,
                        int window_blocks, int B, int T, int idx_dim, int ratio, const float* k_norm_w, float w_off, float eps,
                        int rot_dim, float theta, const float* tail_read, float* tail_write, float* tail_prefixes, int prefix_count,
                        int update_tail, void* pool_cache, cudaStream_t stream) {
    if (T == 0 || B == 0) return 0;
    const int threads = (idx_dim + kWarp - 1) / kWarp * kWarp;
    index_pool_q8_kernel<<<T, threads, 0, stream>>>(
        k_raw, ld_k, token_seq, token_slot, positions, cu_seqlens, block_tables, max_blocks, window_blocks,
        idx_dim, ratio, k_norm_w, w_off, eps, rot_dim, theta, tail_read, static_cast<uint8_t*>(pool_cache));
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    if (update_tail != 0) {
        index_tail_update_kernel<<<B, threads, 0, stream>>>(
            k_raw, ld_k, positions, cu_seqlens, slot_ids, idx_dim, ratio, tail_read, tail_write, tail_prefixes, prefix_count);
    }
    return cudaGetLastError();
}

// Register-resident queries for Hua's four 128-dimensional indexer heads over Q8 pooled keys.
template<bool Hua>
static __global__ void index_score_q8_kernel(const float* q, int ld_q, int n_heads, int dim, const uint8_t* pooled,
                                             const int32_t* tables, int max_blocks, int window_blocks,
                                             const int32_t* token_slot, const int32_t* positions, int ratio, int top,
                                             float* scores, int max_pools) {
    const int t = blockIdx.y;
    const int pos_t = positions[t];
    const int first_pool = window_min_pos(pos_t, window_blocks) / ratio;
    const int visible = (pos_t + 1) / ratio - first_pool;
    if (visible <= top) return;
    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const int32_t* table = tables + size_t(token_slot[t]) * max_blocks;
    const float* queries = q + size_t(t) * ld_q;
    const float scale = rsqrtf(float(dim));
    const size_t row_bytes = size_t(dim) + sizeof(float);
    constexpr int kParts = Hua ? 4 : kMaxDim / kWarp;
    float qv[4][4];
    if constexpr (Hua) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 q4 = reinterpret_cast<const float4*>(queries + h * 128)[lane];
            qv[h][0] = q4.x;
            qv[h][1] = q4.y;
            qv[h][2] = q4.z;
            qv[h][3] = q4.w;
        }
    }
    for (int local_j = blockIdx.x * kWarps + warp; local_j < visible; local_j += gridDim.x * kWarps) {
        const int j = first_pool + local_j;
        const size_t pool_slot = physical_slot_win(table, j * ratio, window_blocks) / ratio;
        const uint8_t* key = pooled + pool_slot * row_bytes;
        const float k_scale = __shfl_sync(kFullWarp, lane == 0 ? __uint_as_float(load_word(key + dim)) : 0.0f, 0);
        float kv[kParts];
        if constexpr (Hua) {
            const unsigned bits = load_word(key + lane * 4);
            kv[0] = float(int8_t(bits)) * k_scale;
            kv[1] = float(int8_t(bits >> 8)) * k_scale;
            kv[2] = float(int8_t(bits >> 16)) * k_scale;
            kv[3] = float(int8_t(bits >> 24)) * k_scale;
        } else {
            #pragma unroll
            for (int d = 0; d < kParts; ++d) {
                const int i = d * kWarp + lane;
                kv[d] = i < dim ? float(int8_t(key[i])) * k_scale : 0.0f;
            }
        }
        float score = 0.0f;
        if constexpr (Hua) {
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < 4; ++d) dot = fmaf(qv[h][d], kv[d], dot);
                dot = warp_sum(dot);
                if (lane == 0) score += fmaxf(dot, 0.0f);
            }
        } else {
            for (int h = 0; h < n_heads; ++h) {
                float dot = 0.0f;
                #pragma unroll
                for (int d = 0; d < kParts; ++d) {
                    const int i = d * kWarp + lane;
                    if (i < dim) dot = fmaf(queries[h * dim + i], kv[d], dot);
                }
                dot = warp_sum(dot);
                if (lane == 0) score += fmaxf(dot, 0.0f);
            }
        }
        if (lane == 0) scores[size_t(t) * max_pools + local_j] = score * scale;
    }
}

// Mission #55 / M54: Same-slot `kTok=4` shared-key QSA indexer scoring for Hua's four 128-dim heads.
// Groups up to 4 contiguous verify tokens per CTA (`sm_q[4][4][32]` = 8 KiB, zero SMEM bank conflicts)
// by `token_slot[t]` entirely on-device (CUDA-Graph safe), loading each 132 B Q8 pooled key once per
// same-slot group and preserving exact bitwise FP32 FMA order (`TVD = 0.0`). `T == 1` stays untouched.
static __global__ void index_score_q8_hua_ktok4_kernel(
    const float* q, int ld_q, int tile_t, const uint8_t* pooled, const int32_t* tables,
    int max_blocks, int window_blocks, const int32_t* token_slot, const int32_t* positions,
    int ratio, int top, float* scores, int max_pools
) {
    const int t_base = blockIdx.y * 4;
    const int n_tok = min(4, tile_t - t_base);
    if (n_tok <= 0) return;

    __shared__ int sm_slots[4];
    __shared__ int sm_fps[4];
    __shared__ int sm_vis[4];
    __shared__ int sm_active[4];
    __shared__ int sm_any_active;
    __shared__ int sm_n_groups;
    __shared__ int sm_grp_slot[4];
    __shared__ int sm_grp_min_j[4];
    __shared__ int sm_grp_max_j[4];
    __shared__ int sm_grp_mask[4];
    __shared__ float4 sm_q[4][4][32];

    if (threadIdx.x == 0) {
        int any_a = 0;
        for (int m = 0; m < 4; ++m) {
            if (m < n_tok) {
                const int pos_t = positions[t_base + m];
                const int first_pool = window_min_pos(pos_t, window_blocks) / ratio;
                const int visible = (pos_t + 1) / ratio - first_pool;
                sm_slots[m] = token_slot[t_base + m];
                sm_fps[m] = first_pool;
                sm_vis[m] = visible;
                const int act = (visible > top) ? 1 : 0;
                sm_active[m] = act;
                any_a |= act;
            } else {
                sm_slots[m] = -1;
                sm_fps[m] = 0;
                sm_vis[m] = 0;
                sm_active[m] = 0;
            }
        }
        sm_any_active = any_a;
        int n_groups = 0;
        unsigned done_mask = 0u;
        for (int g0 = 0; g0 < n_tok; ++g0) {
            if (!sm_active[g0] || (done_mask & (1u << g0))) continue;
            const int slot_g = sm_slots[g0];
            int min_j = sm_fps[g0];
            int max_j = sm_fps[g0] + sm_vis[g0];
            int gmask = 0;
            for (int m = g0; m < n_tok; ++m) {
                if (sm_active[m] && !(done_mask & (1u << m)) && sm_slots[m] == slot_g) {
                    done_mask |= (1u << m);
                    gmask |= (1 << m);
                    if (sm_fps[m] < min_j) min_j = sm_fps[m];
                    const int end_m = sm_fps[m] + sm_vis[m];
                    if (end_m > max_j) max_j = end_m;
                }
            }
            sm_grp_slot[n_groups] = slot_g;
            sm_grp_min_j[n_groups] = min_j;
            sm_grp_max_j[n_groups] = max_j;
            sm_grp_mask[n_groups] = gmask;
            ++n_groups;
        }
        sm_n_groups = n_groups;
    }
    __syncthreads();
    if (!sm_any_active) return;

    for (int idx = threadIdx.x; idx < n_tok * 128; idx += kThreads) {
        const int m = idx >> 7;
        const int rem = idx & 127;
        const int h = rem >> 5;
        const int l = rem & 31;
        if (sm_active[m]) {
            const float* queries = q + size_t(t_base + m) * ld_q;
            sm_q[m][h][l] = reinterpret_cast<const float4*>(queries + h * 128)[l];
        }
    }
    __syncthreads();

    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const float scale = rsqrtf(128.0f);
    constexpr size_t row_bytes = size_t(128) + sizeof(float);
    const int n_groups = sm_n_groups;

    for (int gi = 0; gi < n_groups; ++gi) {
        const int slot_g = sm_grp_slot[gi];
        const int min_j = sm_grp_min_j[gi];
        const int max_j = sm_grp_max_j[gi];
        const int gmask = sm_grp_mask[gi];
        const int32_t* table = tables + size_t(slot_g) * max_blocks;
        const int total_j = max_j - min_j;
        for (int off = blockIdx.x * kWarps + warp; off < total_j; off += gridDim.x * kWarps) {
            const int j = min_j + off;
            const size_t pool_slot = physical_slot_win(table, j * ratio, window_blocks) / ratio;
            const uint8_t* key = pooled + pool_slot * row_bytes;
            const float k_scale = __shfl_sync(kFullWarp, lane == 0 ? __uint_as_float(load_word(key + 128)) : 0.0f, 0);
            const unsigned bits = load_word(key + lane * 4);
            const float kv0 = float(int8_t(bits)) * k_scale;
            const float kv1 = float(int8_t(bits >> 8)) * k_scale;
            const float kv2 = float(int8_t(bits >> 16)) * k_scale;
            const float kv3 = float(int8_t(bits >> 24)) * k_scale;

            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (!(gmask & (1 << m))) continue;
                const int local_j = j - sm_fps[m];
                if (unsigned(local_j) >= unsigned(sm_vis[m])) continue;
                float score = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 q4 = sm_q[m][h][lane];
                    float dot = 0.0f;
                    dot = fmaf(q4.x, kv0, dot);
                    dot = fmaf(q4.y, kv1, dot);
                    dot = fmaf(q4.z, kv2, dot);
                    dot = fmaf(q4.w, kv3, dot);
                    dot = warp_sum(dot);
                    if (lane == 0) score += fmaxf(dot, 0.0f);
                }
                if (lane == 0) scores[size_t(t_base + m) * max_pools + local_j] = score * scale;
            }
        }
    }
}

// Scores are nonnegative, so their IEEE float bits sort in the same order. A bytewise radix
// search finds the exact top-k boundary with four passes over the visible scores and a small
// histogram, independent of k. Compaction then takes only the earliest ties in logical order.
static __global__ void index_select_kernel(const float* scores, int max_pools, int window_blocks, const int32_t* positions,
                                           int ratio, int top, int32_t* sel, int32_t* nsel) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int pos_t = positions[t];
    const int first_pool = window_min_pos(pos_t, window_blocks) / ratio;
    const int visible = (pos_t + 1) / ratio - first_pool;
    const int count = min(visible, top);
    if (tid == 0) nsel[t] = count;
    if (count == 0) return;
    int32_t* dst = sel + size_t(t) * top;
    if (visible <= top) {
        for (int j = tid; j < visible; j += kThreads) dst[j] = first_pool + j;
        return;
    }
    const float* row = scores + size_t(t) * max_pools;
    const int lane = tid % kWarp, warp = tid / kWarp;
    const unsigned before = (1u << lane) - 1u;
    __shared__ int hist[256], warp_hist[kWarps], warp_ties[kWarps];
    __shared__ unsigned prefix;
    __shared__ int rank;
    if (tid == 0) {
        prefix = 0;
        rank = top;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        const unsigned mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        const unsigned p = prefix;
        const int r = rank;
        hist[tid] = 0;
        __syncthreads();
        for (int base = 0; base < visible; base += kThreads) {
            const int j = base + tid;
            const unsigned bits = j < visible ? __float_as_uint(row[j]) : 0;
            const bool matches = j < visible && (bits & mask) == p;
            const unsigned active = __ballot_sync(kFullWarp, matches);
            if (matches) {
                const unsigned bin = (bits >> shift) & 255u;
                const unsigned peers = __match_any_sync(active, bin);
                if ((peers & before) == 0) atomicAdd(&hist[bin], __popc(peers));
            }
        }
        __syncthreads();

        // Parallel inclusive suffix counts, traversing bins in descending order.
        const int bin = 255 - tid;
        const int bin_count = hist[bin];
        int inclusive = bin_count;
        #pragma unroll
        for (int delta = 1; delta < kWarp; delta *= 2) {
            const int x = __shfl_up_sync(kFullWarp, inclusive, delta);
            if (lane >= delta) inclusive += x;
        }
        if (lane == kWarp - 1) warp_hist[warp] = inclusive;
        __syncthreads();
        for (int w = 0; w < warp; ++w) inclusive += warp_hist[w];
        const int preceding = inclusive - bin_count;
        if (preceding < r && inclusive >= r) {
            prefix = p | (unsigned(bin) << shift);
            rank = r - preceding;
        }
        __syncthreads();
    }

    const unsigned boundary = prefix;
    const int wanted_ties = rank;
    int ties = 0, emitted = 0;
    for (int base = 0; base < visible; base += kThreads) {
        const int j = base + tid;
        const unsigned bits = j < visible ? __float_as_uint(row[j]) : 0;
        const bool tie = j < visible && bits == boundary;
        const bool greater = j < visible && bits > boundary;
        const unsigned tie_mask = __ballot_sync(kFullWarp, tie);
        const unsigned greater_mask = __ballot_sync(kFullWarp, greater);
        if (lane == 0) {
            warp_ties[warp] = __popc(tie_mask);
            warp_hist[warp] = __popc(greater_mask);
        }
        __syncthreads();
        int tile_ties = 0, tile_greater = 0, prior_ties = 0, prior_greater = 0;
        #pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            const int nt = warp_ties[w], ng = warp_hist[w];
            if (w < warp) {
                prior_ties += nt;
                prior_greater += ng;
            }
            tile_ties += nt;
            tile_greater += ng;
        }
        const int remaining = max(0, wanted_ties - ties);
        const int tie_offset = prior_ties + __popc(tie_mask & before);
        const bool keep = greater || (tie && tie_offset < remaining);
        const unsigned kept = __ballot_sync(kFullWarp, keep);
        if (keep) dst[emitted + prior_greater + min(prior_ties, remaining) + __popc(kept & before)] = first_pool + j;
        ties += tile_ties;
        emitted += tile_greater + min(tile_ties, remaining);
        __syncthreads();
        if (emitted == top) break;
    }
}

int zf_qsa_select(const float* q_idx, int ld_q, int n_idx_heads, int idx_dim, const void* pool_cache, const int32_t* block_tables,
                  int max_blocks, int window_blocks, const int32_t* token_slot, const int32_t* positions, int T, int ratio,
                  int top_pools, float* score_scratch, int max_pools, int32_t* sel, int32_t* nsel, cudaStream_t stream) {
    if (T == 0) return 0;
    const auto* pooled = static_cast<const uint8_t*>(pool_cache);
    for (int t0 = 0; t0 < T; t0 += ZF_QSA_SCORE_TILE) {
        const int tile_t = min(ZF_QSA_SCORE_TILE, T - t0);
        if (top_pools > 0 && max_pools > top_pools) {
            if (n_idx_heads == 4 && idx_dim == 128 && (ld_q & 3) == 0) {
                if (tile_t > 1) {
                    const int n_chunks = (tile_t + 3) / 4;
                    const int blocks = min((max_pools + kWarps - 1) / kWarps, max(1, min(512, 1024 / n_chunks)));
                    index_score_q8_hua_ktok4_kernel<<<dim3(blocks, n_chunks), kThreads, 0, stream>>>(
                        q_idx + size_t(t0) * ld_q, ld_q, tile_t, pooled, block_tables, max_blocks,
                        window_blocks, token_slot + t0, positions + t0, ratio, top_pools, score_scratch, max_pools);
                } else {
                    const int blocks = min((max_pools + kWarps - 1) / kWarps, max(1, min(128, 1024 / tile_t)));
                    index_score_q8_kernel<true><<<dim3(blocks, tile_t), kThreads, 0, stream>>>(
                        q_idx + size_t(t0) * ld_q, ld_q, n_idx_heads, idx_dim, pooled, block_tables, max_blocks,
                        window_blocks, token_slot + t0, positions + t0, ratio, top_pools, score_scratch, max_pools);
                }
            } else {
                const int blocks = min((max_pools + kWarps - 1) / kWarps, max(1, min(128, 1024 / tile_t)));
                index_score_q8_kernel<false><<<dim3(blocks, tile_t), kThreads, 0, stream>>>(
                    q_idx + size_t(t0) * ld_q, ld_q, n_idx_heads, idx_dim, pooled, block_tables, max_blocks,
                    window_blocks, token_slot + t0, positions + t0, ratio, top_pools, score_scratch, max_pools);
            }
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return err;
        }
        index_select_kernel<<<tile_t, kThreads, 0, stream>>>(
            score_scratch, max_pools, window_blocks, positions + t0, ratio, top_pools,
            sel + size_t(t0) * top_pools, nsel + t0);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }
    return 0;
}

// Read-only Bitmask Tree-QSA Attention for speculative tree verification (`N <= 64` nodes):
// Query node `t in [0, N)` attends to ALL persistent KV positions `[min_pos, base_pos)` in the
// paged cache (F16/Q8/Q4/SealKV3/SealKV2) PLUS ONLY tree nodes `j in [0, N)` where bit `j` of
// `ancestor_mask[t]` is set (read directly from FP32 `tree_k`/`tree_v`). Persistent KV is never
// mutated during verify. One warp (32 lanes) per `(node t, Q head h)`.
template<int Format>
static __global__ void attn_tree_paged_kernel(
    const float* q, int ld_q, int q_stride, const float* gate, int ld_gate, int gate_stride,
    const uint8_t* k_cache, const uint8_t* v_cache, size_t k_stride_bytes, size_t v_stride_bytes,
    const int32_t* table, int window_blocks, int slot, int base_pos, int N,
    const uint64_t* ancestor_mask, const float* tree_k, const float* tree_v, int ld_kv,
    int Hq, int Hkv, int dim, float scale, const __half* sealkv_sink, const __half* sealkv_tail,
    int tail_blocks, float* out, int ld_out) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= N || h >= Hq) return;
    const int kh = h / (Hq / Hkv);
    const float* q_row = q + size_t(t) * ld_q + size_t(h) * q_stride;
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    float qv[kParts];
    float accum[kParts];
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        qv[d] = i < dim ? q_row[i] : 0.0f;
        accum[d] = 0.0f;
    }
    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        polar_rotate_k_inplace(qv, n_parts, dim, lane);
    }
    __shared__ __align__(16) float sk[kMaxDim];
    __shared__ __align__(16) float sv[kMaxDim];

    float row_max = -1e30f;
    float row_sum = 0.0f;
    const int min_pos = window_min_pos(base_pos, window_blocks);
    constexpr bool kIsSeal = (Format == ZF_KV_SEALKV3 || Format == ZF_KV_SEALKV2 || Format == ZF_KV_SEALKV4
                           || Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    constexpr bool kIsRing = (Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    const int sink_len = (kIsSeal && sealkv_sink && min_pos > 0) ? ZF_KV_BLOCK : 0;
    const int open_start = (base_pos / ZF_KV_BLOCK) * ZF_KV_BLOCK;
    const int qjl_tail_hi = (base_pos > 0) ? ((base_pos - 1) / ZF_KV_BLOCK) : 0;
    const int qjl_tail_lo = max(1, qjl_tail_hi - (tail_blocks - 1));
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    const size_t tail_slot_stride = size_t(tail_blocks) * 2 * half_elems;

    // 1. Attend to persistent prefix KV positions (BOS sink `blk == 0` when windowed + `[min_pos, base_pos)`)
    const int prefix_len = sink_len + max(0, base_pos - min_pos);
    for (int idx = 0; idx < prefix_len; ++idx) {
        const int pos = idx < sink_len ? idx : (min_pos + idx - sink_len);
        if constexpr (kIsSeal) {
            const int blk = pos / ZF_KV_BLOCK;
            const int in_blk = pos % ZF_KV_BLOCK;
            const bool in_qjl_tail = (kIsRing && tail_blocks > 1 && base_pos > ZF_KV_BLOCK
                && blk >= qjl_tail_lo && blk <= qjl_tail_hi);
            if (blk == 0) {
                const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k,
                                              reinterpret_cast<const uint8_t*>(sealkv_sink) + off_v,
                                              dim, lane, sk, sv);
            } else if (in_qjl_tail) {
                const int ring = blk % tail_blocks;
                const size_t base = size_t(slot) * tail_slot_stride + size_t(ring) * 2 * half_elems;
                const size_t off_k = (base + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                const size_t off_v = (base + half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k,
                                              reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v,
                                              dim, lane, sk, sv);
            } else if (pos >= open_start) {
                const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k,
                                              reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v,
                                              dim, lane, sk, sv);
            } else {
                const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
                const size_t phys = size_t(table[blk_idx]);
                constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
                if constexpr (Format == ZF_KV_SEALKV4) {
                    stage_sealkv4_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, sk);
                } else if constexpr (Format == ZF_KV_SEALKV2_QJL) {
                    stage_sealkv2_qjl_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, sk);
                } else if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                    stage_sealkv25_polar_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, sk);
                } else {
                    stage_sealkv<kBits, true>(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, sk);
                }
                if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                    stage_sealkv25_polar_v(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, sv);
                } else {
                    stage_sealkv<kBits, false>(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, sv);
                }
            }

        } else {
            const size_t off = (physical_slot_win(table, pos, window_blocks) * Hkv + kh) * k_stride_bytes;
            stage_kv<Format>(k_cache + off, dim, lane, sk);
            stage_kv<Format>(v_cache + off, dim, lane, sv);
        }
        __syncwarp();
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) dot = fmaf(qv[d], sk[i], dot);
        }
        dot = warp_sum(dot) * scale;
        float alpha = 0.0f, beta = 0.0f;
        if (lane == 0) {
            const float next_max = fmaxf(row_max, dot);
            alpha = expf(row_max - next_max);
            beta = expf(dot - next_max);
            row_sum = row_sum * alpha + beta;
            row_max = next_max;
        }
        alpha = __shfl_sync(kFullWarp, alpha, 0);
        beta = __shfl_sync(kFullWarp, beta, 0);
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) accum[d] = fmaf(beta, sv[i], accum[d] * alpha);
        }
        __syncwarp();
    }

    // 2. Attend to tree ancestors masked by `ancestor_mask[t]` directly from FP32 `tree_k`/`tree_v`
    uint64_t mask = ancestor_mask[t];
    while (mask != 0ull) {
        const int j = __ffsll(static_cast<long long>(mask)) - 1;
        mask &= (mask - 1ull);
        if (j >= N) break;
        const float* tk = tree_k + size_t(j) * ld_kv + size_t(kh) * dim;
        const float* tv = tree_v + size_t(j) * ld_kv + size_t(kh) * dim;
        const float* k_use = tk;
        const float* v_use = tv;
        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
            stage_f32_polar_k(tk, dim, lane, false, sk);
            stage_f32_polar_v(tv, dim, lane, false, sv);
            __syncwarp();
            k_use = sk;
            v_use = sv;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) dot = fmaf(qv[d], k_use[i], dot);
        }
        dot = warp_sum(dot) * scale;
        float alpha = 0.0f, beta = 0.0f;
        if (lane == 0) {
            const float next_max = fmaxf(row_max, dot);
            alpha = expf(row_max - next_max);
            beta = expf(dot - next_max);
            row_sum = row_sum * alpha + beta;
            row_max = next_max;
        }
        alpha = __shfl_sync(kFullWarp, alpha, 0);
        beta = __shfl_sync(kFullWarp, beta, 0);
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) accum[d] = fmaf(beta, v_use[i], accum[d] * alpha);
        }
        if constexpr (Format == ZF_KV_SEALKV25_POLAR) __syncwarp();
    }

    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        polar_unrotate_v_inplace(accum, n_parts, dim, lane);
    }
    row_sum = __shfl_sync(kFullWarp, row_sum, 0);
    const float inv = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
    const float* g_row = gate ? (gate + size_t(t) * ld_gate + size_t(h) * gate_stride) : nullptr;
    float* o_row = out + size_t(t) * ld_out + size_t(h) * dim;
    for (int d = 0; d < n_parts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) {
            float val = accum[d] * inv;
            if (g_row) val *= 1.0f / (1.0f + expf(-g_row[i]));
            o_row[i] = val;
        }
    }
}

int zf_attn_tree_paged(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                       const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                       int window_blocks, int slot, int base_pos, int N, const uint64_t* ancestor_mask,
                       const float* tree_k, const float* tree_v, int ld_kv, int Hq, int Hkv, int head_dim, float scale,
                       const void* sealkv_sink, const void* sealkv_tail, float* out, int ld_out, cudaStream_t stream) {
    if (N <= 0 || Hq <= 0) return 0;
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);
    const int32_t* table = block_tables + size_t(slot) * max_blocks;
    const auto* sink = static_cast<const __half*>(sealkv_sink);
    const auto* tail = static_cast<const __half*>(sealkv_tail);
    const int tail_blocks = sealkv_tail_blocks_for(kv_dtype);
    const dim3 grid(N, Hq);
    switch (kv_dtype) {
        case ZF_KV_F16: {
            const size_t rb = zf_kv_row_bytes(kv_dtype, head_dim);
            attn_tree_paged_kernel<ZF_KV_F16><<<grid, kWarp, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, rb, rb, table, window_blocks,
                slot, base_pos, N, ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv, head_dim, scale, sink, tail, 1, out, ld_out);
            break;
        }
        case ZF_KV_Q8: {
            const size_t rb = zf_kv_row_bytes(kv_dtype, head_dim);
            attn_tree_paged_kernel<ZF_KV_Q8><<<grid, kWarp, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, rb, rb, table, window_blocks,
                slot, base_pos, N, ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv, head_dim, scale, sink, tail, 1, out, ld_out);
            break;
        }
        case ZF_KV_Q4: {
            const size_t rb = zf_kv_row_bytes(kv_dtype, head_dim);
            attn_tree_paged_kernel<ZF_KV_Q4><<<grid, kWarp, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, rb, rb, table, window_blocks,
                slot, base_pos, N, ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv, head_dim, scale, sink, tail, 1, out, ld_out);
            break;
        }
        case ZF_KV_SEALKV3: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            attn_tree_paged_kernel<ZF_KV_SEALKV3><<<grid, kWarp, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, table, window_blocks,
                slot, base_pos, N, ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv, head_dim, scale, sink, tail, 1, out, ld_out);
            break;
        }
        case ZF_KV_SEALKV2: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            attn_tree_paged_kernel<ZF_KV_SEALKV2><<<grid, kWarp, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, table, window_blocks,
                slot, base_pos, N, ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv, head_dim, scale, sink, tail, 1, out, ld_out);
            break;
        }
        case ZF_KV_SEALKV4: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            attn_tree_paged_kernel<ZF_KV_SEALKV4><<<grid, kWarp, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, table, window_blocks,
                slot, base_pos, N, ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv, head_dim, scale, sink, tail, 1, out, ld_out);
            break;
        }
        case ZF_KV_SEALKV2_QJL: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            attn_tree_paged_kernel<ZF_KV_SEALKV2_QJL><<<grid, kWarp, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, table, window_blocks,
                slot, base_pos, N, ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv, head_dim, scale, sink, tail, tail_blocks, out, ld_out);
            break;
        }
        case ZF_KV_SEALKV25_POLAR: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            attn_tree_paged_kernel<ZF_KV_SEALKV25_POLAR><<<grid, kWarp, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, table, window_blocks,
                slot, base_pos, N, ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv, head_dim, scale, sink, tail, tail_blocks, out, ld_out);
            break;
        }
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// Mission #45: Batched multi-slot CUDA-graphable Bitmask Tree-QSA Attention (`B >= 1`, `N_b <= 64`).
// Reads `slot = slots[b]`, `base_pos = base_pos_dev[b]`, and `[cu[b], cu[b+1])` from device memory so
// the launch grid `(max_n, Hq, B)` is completely invariant to `base_pos` and captures cleanly into CUDA Graphs.
template<int Format>
static __global__ void attn_tree_paged_batch_kernel(
    const float* q, int ld_q, int q_stride, const float* gate, int ld_gate, int gate_stride,
    const uint8_t* k_cache, const uint8_t* v_cache, size_t k_stride_bytes, size_t v_stride_bytes,
    const int32_t* block_tables, int max_blocks, int window_blocks,
    const int32_t* slots, const int32_t* base_pos_dev, const int32_t* cu, int B, int max_n,
    const uint64_t* ancestor_mask, const float* tree_k, const float* tree_v, int ld_kv,
    int Hq, int Hkv, int dim, float scale, const __half* sealkv_sink, const __half* sealkv_tail,
    int tail_blocks, float* out, int ld_out) {
    const int t_local = blockIdx.x;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int lane = threadIdx.x;
    if (b >= B || h >= Hq || t_local >= max_n) return;
    const int start = cu[b];
    const int n_b = cu[b + 1] - start;
    if (t_local >= n_b) return;
    const int t = start + t_local;
    const int slot = slots[b];
    const int base_pos = base_pos_dev[b];
    const int32_t* table = block_tables + size_t(slot) * size_t(max_blocks);
    const int kh = h / (Hq / Hkv);
    const float* q_row = q + size_t(t) * ld_q + size_t(h) * q_stride;
    constexpr int kParts = kMaxDim / kWarp;
    const int n_parts = dim / kWarp;
    float qv[kParts];
    float accum[kParts];
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        qv[d] = i < dim ? q_row[i] : 0.0f;
        accum[d] = 0.0f;
    }
    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        polar_rotate_k_inplace(qv, n_parts, dim, lane);
    }
    __shared__ __align__(16) float sk[kMaxDim];
    __shared__ __align__(16) float sv[kMaxDim];

    float row_max = -1e30f;
    float row_sum = 0.0f;
    const int min_pos = window_min_pos(base_pos, window_blocks);
    constexpr bool kIsSeal = (Format == ZF_KV_SEALKV3 || Format == ZF_KV_SEALKV2 || Format == ZF_KV_SEALKV4
                           || Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    constexpr bool kIsRing = (Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    const int sink_len = (kIsSeal && sealkv_sink && min_pos > 0) ? ZF_KV_BLOCK : 0;
    const int open_start = (base_pos / ZF_KV_BLOCK) * ZF_KV_BLOCK;
    const int qjl_tail_hi = (base_pos > 0) ? ((base_pos - 1) / ZF_KV_BLOCK) : 0;
    const int qjl_tail_lo = max(1, qjl_tail_hi - (tail_blocks - 1));
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    const size_t tail_slot_stride = size_t(tail_blocks) * 2 * half_elems;

    // 1. Attend to persistent prefix KV positions for `slot` up to `base_pos`.
    const int prefix_len = sink_len + max(0, base_pos - min_pos);
    for (int idx = 0; idx < prefix_len; ++idx) {
        const int pos = idx < sink_len ? idx : (min_pos + idx - sink_len);
        if constexpr (kIsSeal) {
            const int blk = pos / ZF_KV_BLOCK;
            const int in_blk = pos % ZF_KV_BLOCK;
            const bool in_qjl_tail = (kIsRing && tail_blocks > 1 && base_pos > ZF_KV_BLOCK
                && blk >= qjl_tail_lo && blk <= qjl_tail_hi);
            if (blk == 0) {
                const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k,
                                              reinterpret_cast<const uint8_t*>(sealkv_sink) + off_v,
                                              dim, lane, sk, sv);
            } else if (in_qjl_tail) {
                const int ring = blk % tail_blocks;
                const size_t base = size_t(slot) * tail_slot_stride + size_t(ring) * 2 * half_elems;
                const size_t off_k = (base + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                const size_t off_v = (base + half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k,
                                              reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v,
                                              dim, lane, sk, sv);
            } else if (pos >= open_start) {
                const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k,
                                              reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v,
                                              dim, lane, sk, sv);
            } else {
                const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
                const size_t phys = size_t(table[blk_idx]);
                constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
                if constexpr (Format == ZF_KV_SEALKV4) {
                    stage_sealkv4_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, sk);
                } else if constexpr (Format == ZF_KV_SEALKV2_QJL) {
                    stage_sealkv2_qjl_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, sk);
                } else if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                    stage_sealkv25_polar_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, sk);
                } else {
                    stage_sealkv<kBits, true>(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, sk);
                }
                if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                    stage_sealkv25_polar_v(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, sv);
                } else {
                    stage_sealkv<kBits, false>(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, sv);
                }
            }
        } else {
            const size_t off = (physical_slot_win(table, pos, window_blocks) * Hkv + kh) * k_stride_bytes;
            stage_kv<Format>(k_cache + off, dim, lane, sk);
            stage_kv<Format>(v_cache + off, dim, lane, sv);
        }
        __syncwarp();
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) dot = fmaf(qv[d], sk[i], dot);
        }
        dot = warp_sum(dot) * scale;
        float alpha = 0.0f, beta = 0.0f;
        if (lane == 0) {
            const float next_max = fmaxf(row_max, dot);
            alpha = expf(row_max - next_max);
            beta = expf(dot - next_max);
            row_sum = row_sum * alpha + beta;
            row_max = next_max;
        }
        alpha = __shfl_sync(kFullWarp, alpha, 0);
        beta = __shfl_sync(kFullWarp, beta, 0);
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) accum[d] = fmaf(beta, sv[i], accum[d] * alpha);
        }
        __syncwarp();
    }

    // 2. Attend to tree ancestors masked by `ancestor_mask[t]` (local node indices `j in [0, n_b)`).
    uint64_t mask = ancestor_mask[t];
    while (mask != 0ull) {
        const int j = __ffsll(static_cast<long long>(mask)) - 1;
        mask &= (mask - 1ull);
        if (j >= n_b) break;
        const float* tk = tree_k + size_t(start + j) * ld_kv + size_t(kh) * dim;
        const float* tv = tree_v + size_t(start + j) * ld_kv + size_t(kh) * dim;
        const float* k_use = tk;
        const float* v_use = tv;
        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
            stage_f32_polar_k(tk, dim, lane, false, sk);
            stage_f32_polar_v(tv, dim, lane, false, sv);
            __syncwarp();
            k_use = sk;
            v_use = sv;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) dot = fmaf(qv[d], k_use[i], dot);
        }
        dot = warp_sum(dot) * scale;
        float alpha = 0.0f, beta = 0.0f;
        if (lane == 0) {
            const float next_max = fmaxf(row_max, dot);
            alpha = expf(row_max - next_max);
            beta = expf(dot - next_max);
            row_sum = row_sum * alpha + beta;
            row_max = next_max;
        }
        alpha = __shfl_sync(kFullWarp, alpha, 0);
        beta = __shfl_sync(kFullWarp, beta, 0);
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) accum[d] = fmaf(beta, v_use[i], accum[d] * alpha);
        }
        if constexpr (Format == ZF_KV_SEALKV25_POLAR) __syncwarp();
    }

    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        polar_unrotate_v_inplace(accum, n_parts, dim, lane);
    }
    row_sum = __shfl_sync(kFullWarp, row_sum, 0);
    const float inv = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
    const float* g_row = gate ? (gate + size_t(t) * ld_gate + size_t(h) * gate_stride) : nullptr;
    float* o_row = out + size_t(t) * ld_out + size_t(h) * dim;
    for (int d = 0; d < n_parts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) {
            float val = accum[d] * inv;
            if (g_row) val *= 1.0f / (1.0f + expf(-g_row[i]));
            o_row[i] = val;
        }
    }
}

// Mission #51 P1: Block-level SealKV mean decoding + GQA head-sharing + multi-node tree attention.
// Decodes a sealed block's shared K mean `mu[0..dim]` ONCE into CTA shared memory for all
// `ZF_KV_BLOCK = 16` rows, cooperatively stages 8 rows/step into `tile_k[8][256]`/`tile_v[8][256]`,
// and reuses every decoded K/V row across all `kWarps = 8` Q-heads x `kGroupN = 4` tree nodes (`32x`
// dequantization sharing per CTA; `512x` fewer K-mean decodes per group). `0 B` extra VRAM.
template<int Format>
static __device__ __forceinline__ void load_sealkv_block_mu(const uint8_t* k_blk, int dim, float* block_mu) {
    if constexpr (Format == ZF_KV_SEALKV3 || Format == ZF_KV_SEALKV2) {
        const __half* mu_ptr = reinterpret_cast<const __half*>(k_blk);
        for (int i = threadIdx.x; i < dim; i += kThreads) {
            block_mu[i] = __half2float(mu_ptr[i]);
        }
    } else if constexpr (Format == ZF_KV_SEALKV4) {
        const float* mu_hdr = reinterpret_cast<const float*>(k_blk);
        const float mu_min = mu_hdr[0];
        const float mu_step = mu_hdr[1];
        const uint8_t* mu_nibs = k_blk + 2 * sizeof(float);
        for (int i = threadIdx.x; i < dim; i += kThreads) {
            const uint8_t mbyte = mu_nibs[i >> 1];
            const uint32_t mnib = ((i & 1) == 0) ? (uint32_t(mbyte) & 0xFu) : ((uint32_t(mbyte) >> 4) & 0xFu);
            block_mu[i] = fmaf(float(mnib), mu_step, mu_min);
        }
    }
}

template<int Format>
static __device__ __forceinline__ void stage_sealkv_k_with_mu(
    const uint8_t* blk_ptr, int in_blk, int dim, int lane, const float* block_mu, float* dst) {
    if constexpr (Format == ZF_KV_SEALKV2_QJL) {
        stage_sealkv2_qjl_k(blk_ptr, in_blk, dim, lane, dst);
    } else if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        stage_sealkv25_polar_k(blk_ptr, in_blk, dim, lane, dst);
    } else if constexpr (Format == ZF_KV_SEALKV4) {
        constexpr int kParts = kMaxDim / kWarp;
        const int n_parts = dim / kWarp;
        const uint8_t* mu_nibs = blk_ptr + 2 * sizeof(float);
        const size_t k_row_bytes = size_t(dim) / 2 + size_t(dim) / 16;
        const uint8_t* row_fp4 = mu_nibs + size_t(dim) / 2 + size_t(in_blk) * k_row_bytes;
        const uint8_t* row_scales = row_fp4 + size_t(dim) / 2;

        float v[kParts];
        for (int d = 0; d < n_parts; ++d) {
            const float gs = sealkv4_decode_e4m3_f32(row_scales[d * 2 + (lane >> 4)]);
            const uint8_t byte = row_fp4[d * (kWarp / 2) + (lane >> 1)];
            const float2 p = sealkv4_decode_e2m1x2_f2(byte);
            v[d] = ((lane & 1) == 0 ? p.x : p.y) * gs;
        }
        warp_fwht(v, n_parts, lane);
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            dst[i] = fmaf(v[d], rademacher_sign(i), block_mu[i]);
        }
    } else {
        constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
        constexpr int kParts = kMaxDim / kWarp;
        const int n_parts = dim / kWarp;
        const uint8_t* body = blk_ptr + size_t(dim) * sizeof(__half);
        const float scale = reinterpret_cast<const float*>(body)[in_blk];
        const uint32_t* packed_row =
            reinterpret_cast<const uint32_t*>(body + ZF_KV_BLOCK * sizeof(float)) + size_t(in_blk) * n_parts * kBits;

        float v[kParts];
        for (int d = 0; d < n_parts; ++d) {
            const uint32_t p0 = packed_row[d * kBits + 0];
            const uint32_t p1 = packed_row[d * kBits + 1];
            int idx = int((p0 >> lane) & 1u) | (int((p1 >> lane) & 1u) << 1);
            if constexpr (kBits == 3) {
                const uint32_t p2 = packed_row[d * 3 + 2];
                idx |= int((p2 >> lane) & 1u) << 2;
                v[d] = kLloyd3Centroids[idx] * scale;
            } else {
                v[d] = kLloyd2Centroids[idx] * scale;
            }
        }
        warp_fwht(v, n_parts, lane);
        for (int d = 0; d < n_parts; ++d) {
            const int i = d * kWarp + lane;
            dst[i] = v[d] * rademacher_sign(i) + block_mu[i];
        }
    }
}

template<int Format>
static __device__ __forceinline__ void stage_sealkv_v_only(
    const uint8_t* blk_ptr, int in_blk, int dim, int lane, float* dst) {
    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        stage_sealkv25_polar_v(blk_ptr, in_blk, dim, lane, dst);
    } else {
        constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
        stage_sealkv<kBits, false>(blk_ptr, in_blk, dim, lane, dst);
    }
}

template<int kGroupN, int kParts>
static __device__ __forceinline__ void tree_attend_tile_rows(
    const float (&qv)[kGroupN][kParts],
    float (&accum)[kGroupN][kParts],
    float (&row_max)[kGroupN],
    float (&row_sum)[kGroupN],
    const float (*tile_k)[kMaxDim],
    const float (*tile_v)[kMaxDim],
    int rows,
    int ng,
    int dim,
    float scale,
    int lane) {
    for (int r = 0; r < rows; ++r) {
        float dots[kGroupN];
        #pragma unroll
        for (int gi = 0; gi < kGroupN; ++gi) dots[gi] = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            const float kv = (i < dim) ? tile_k[r][i] : 0.0f;
            #pragma unroll
            for (int gi = 0; gi < kGroupN; ++gi) {
                dots[gi] = fmaf(qv[gi][d], kv, dots[gi]);
            }
        }
        float alpha[kGroupN], beta[kGroupN];
        #pragma unroll
        for (int gi = 0; gi < kGroupN; ++gi) {
            float dot = warp_sum(dots[gi]);
            float a = 1.0f, bw = 0.0f;
            if (lane == 0 && gi < ng) {
                dot *= scale;
                const float next_max = fmaxf(row_max[gi], dot);
                a = expf(row_max[gi] - next_max);
                bw = expf(dot - next_max);
                row_sum[gi] = row_sum[gi] * a + bw;
                row_max[gi] = next_max;
            }
            alpha[gi] = __shfl_sync(kFullWarp, a, 0);
            beta[gi] = __shfl_sync(kFullWarp, bw, 0);
        }
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            const float vv = (i < dim) ? tile_v[r][i] : 0.0f;
            #pragma unroll
            for (int gi = 0; gi < kGroupN; ++gi) {
                accum[gi][d] = fmaf(beta[gi], vv, accum[gi][d] * alpha[gi]);
            }
        }
    }
}

template<int kGroupN, int kParts>
static __device__ __forceinline__ void tree_attend_tile_rows_masked(
    const float (&qv)[kGroupN][kParts],
    float (&accum)[kGroupN][kParts],
    float (&row_max)[kGroupN],
    float (&row_sum)[kGroupN],
    const uint64_t (&mask_g)[kGroupN],
    const int* tree_j,
    const float (*tile_k)[kMaxDim],
    const float (*tile_v)[kMaxDim],
    int rows,
    int ng,
    int dim,
    float scale,
    int lane) {
    for (int r = 0; r < rows; ++r) {
        const uint64_t bit = 1ull << tree_j[r];
        float dots[kGroupN];
        #pragma unroll
        for (int gi = 0; gi < kGroupN; ++gi) dots[gi] = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            const float kv = (i < dim) ? tile_k[r][i] : 0.0f;
            #pragma unroll
            for (int gi = 0; gi < kGroupN; ++gi) {
                dots[gi] = fmaf(qv[gi][d], kv, dots[gi]);
            }
        }
        float alpha[kGroupN], beta[kGroupN];
        #pragma unroll
        for (int gi = 0; gi < kGroupN; ++gi) {
            float dot = warp_sum(dots[gi]);
            const bool active = (gi < ng) && ((mask_g[gi] & bit) != 0ull);
            float a = 1.0f, bw = 0.0f;
            if (lane == 0 && active) {
                dot *= scale;
                const float next_max = fmaxf(row_max[gi], dot);
                a = expf(row_max[gi] - next_max);
                bw = expf(dot - next_max);
                row_sum[gi] = row_sum[gi] * a + bw;
                row_max[gi] = next_max;
            }
            alpha[gi] = __shfl_sync(kFullWarp, a, 0);
            beta[gi] = __shfl_sync(kFullWarp, bw, 0);
        }
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            const float vv = (i < dim) ? tile_v[r][i] : 0.0f;
            #pragma unroll
            for (int gi = 0; gi < kGroupN; ++gi) {
                accum[gi][d] = fmaf(beta[gi], vv, accum[gi][d] * alpha[gi]);
            }
        }
    }
}

template<int Format, int kGroupN, int kSplitStride>
static __device__ __forceinline__ void tree_paged_prefix_and_ancestors(
    int split, int slot, int base_pos, int start, int n_b, int ng,
    int kh, int Hkv, int dim, float scale, bool valid_head, int warp, int lane,
    const uint8_t* k_cache, const uint8_t* v_cache, size_t k_stride_bytes, size_t v_stride_bytes,
    const int32_t* table, int window_blocks, const __half* sealkv_sink, const __half* sealkv_tail,
    int tail_blocks, const float* tree_k, const float* tree_v, int ld_kv,
    const uint64_t (&mask_g)[kGroupN], uint64_t union_mask,
    const float (&qv)[kGroupN][kMaxDim / kWarp],
    float (&accum)[kGroupN][kMaxDim / kWarp],
    float (&row_max)[kGroupN],
    float (&row_sum)[kGroupN],
    float (*tile_k)[kMaxDim],
    float (*tile_v)[kMaxDim],
    float* block_mu,
    int* tree_j) {
    constexpr int kParts = kMaxDim / kWarp;
    constexpr bool kIsSeal = (Format == ZF_KV_SEALKV3 || Format == ZF_KV_SEALKV2
                           || Format == ZF_KV_SEALKV4 || Format == ZF_KV_SEALKV2_QJL
                           || Format == ZF_KV_SEALKV25_POLAR);
    constexpr bool kIsRing = (Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    const int min_pos = window_min_pos(base_pos, window_blocks);
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    const size_t tail_slot_stride = size_t(tail_blocks) * 2 * half_elems;

    if constexpr (kIsSeal) {
        // Exact bijective partition of persistent prefix [0, base_pos) into:
        // (1) Sink block 0 (FP16 in `sealkv_sink`),
        // (2) Full sealed blocks `[sealed_blk_start, sealed_blk_end)` (block-level `block_mu` decode once/block),
        // (3) Unsealed FP16 tail `[tail_start, base_pos)` (in `sealkv_tail` / QJL ring).
        const int sink_count = (min_pos == 0)
            ? min(base_pos, ZF_KV_BLOCK)
            : (sealkv_sink ? ZF_KV_BLOCK : 0);
        const int open_blk = base_pos / ZF_KV_BLOCK;
        const int qjl_tail_hi = (base_pos > 0) ? ((base_pos - 1) / ZF_KV_BLOCK) : 0;
        const int qjl_tail_lo = max(1, qjl_tail_hi - (tail_blocks - 1));
        const bool use_qjl_ring = (kIsRing && tail_blocks > 1 && base_pos > ZF_KV_BLOCK);
        const int sealed_blk_start = max(1, min_pos / ZF_KV_BLOCK);
        const int sealed_blk_end = use_qjl_ring ? min(open_blk, qjl_tail_lo) : open_blk;
        const int tail_start = max(max(min_pos, ZF_KV_BLOCK), max(sealed_blk_start, sealed_blk_end) * ZF_KV_BLOCK);

        // Phase 1: FP16 sink block 0 (`pos in [0, sink_count)`).
        for (int base = split; base < sink_count; base += kSplitStride * kWarps) {
            const int in_blk = base + warp * kSplitStride;
            if (in_blk < sink_count) {
                const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k,
                                              reinterpret_cast<const uint8_t*>(sealkv_sink) + off_v,
                                              dim, lane, tile_k[warp], tile_v[warp]);
            }
            __syncthreads();
            if (valid_head) {
                const int rows = min(kWarps, (sink_count - base + kSplitStride - 1) / kSplitStride);
                tree_attend_tile_rows<kGroupN, kParts>(
                    qv, accum, row_max, row_sum, tile_k, tile_v, rows, ng, dim, scale, lane);
            }
            __syncthreads();
        }

        // Phase 2: Full sealed SealKV blocks (whole-block assignment per split; `block_mu` decoded once/block).
        for (int blk = sealed_blk_start + split; blk < sealed_blk_end; blk += kSplitStride) {
            const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
            const size_t phys = size_t(table[blk_idx]);
            const uint8_t* k_blk = k_cache + (phys * Hkv + kh) * k_stride_bytes;
            const uint8_t* v_blk = v_cache + (phys * Hkv + kh) * v_stride_bytes;
            load_sealkv_block_mu<Format>(k_blk, dim, block_mu);
            __syncthreads();
            static_assert(ZF_KV_BLOCK == 2 * kWarps, "SealKV block size must equal 2 * kWarps");
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int in_blk = half * kWarps + warp;
                stage_sealkv_k_with_mu<Format>(k_blk, in_blk, dim, lane, block_mu, tile_k[warp]);
                stage_sealkv_v_only<Format>(v_blk, in_blk, dim, lane, tile_v[warp]);
                __syncthreads();
                if (valid_head) {
                    tree_attend_tile_rows<kGroupN, kParts>(
                        qv, accum, row_max, row_sum, tile_k, tile_v, kWarps, ng, dim, scale, lane);
                }
                __syncthreads();
            }
        }

        // Phase 3: Unsealed FP16 tail (`pos in [tail_start, base_pos)`).
        const int tail_len = max(0, base_pos - tail_start);
        for (int base = split; base < tail_len; base += kSplitStride * kWarps) {
            const int off = base + warp * kSplitStride;
            if (off < tail_len) {
                const int pos = tail_start + off;
                const int blk = pos / ZF_KV_BLOCK;
                const int in_blk = pos % ZF_KV_BLOCK;
                if (use_qjl_ring) {
                    const int ring = blk % tail_blocks;
                    const size_t rbase = size_t(slot) * tail_slot_stride + size_t(ring) * 2 * half_elems;
                    const size_t off_k = (rbase + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                    const size_t off_v = (rbase + half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                    stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k,
                                                  reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v,
                                                  dim, lane, tile_k[warp], tile_v[warp]);
                } else {
                    const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                    const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                    stage_sealkv_f16_pair<Format>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k,
                                                  reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v,
                                                  dim, lane, tile_k[warp], tile_v[warp]);
                }
            }
            __syncthreads();
            if (valid_head) {
                const int rows = min(kWarps, (tail_len - base + kSplitStride - 1) / kSplitStride);
                tree_attend_tile_rows<kGroupN, kParts>(
                    qv, accum, row_max, row_sum, tile_k, tile_v, rows, ng, dim, scale, lane);
            }
            __syncthreads();
        }
    } else {
        // Non-SealKV (F16/Q8/Q4): cooperatively stage kWarps rows/step, shared across all Q-heads x kGroupN nodes.
        const int prefix_len = max(0, base_pos - min_pos);
        for (int base = split; base < prefix_len; base += kSplitStride * kWarps) {
            const int idx = base + warp * kSplitStride;
            if (idx < prefix_len) {
                const int pos = min_pos + idx;
                const size_t off = (physical_slot_win(table, pos, window_blocks) * Hkv + kh) * k_stride_bytes;
                stage_kv<Format>(k_cache + off, dim, lane, tile_k[warp]);
                stage_kv<Format>(v_cache + off, dim, lane, tile_v[warp]);
            }
            __syncthreads();
            if (valid_head) {
                const int rows = min(kWarps, (prefix_len - base + kSplitStride - 1) / kSplitStride);
                tree_attend_tile_rows<kGroupN, kParts>(
                    qv, accum, row_max, row_sum, tile_k, tile_v, rows, ng, dim, scale, lane);
            }
            __syncthreads();
        }
    }

    // Phase 4: Tree ancestors (executed on `split == 0` only; shared across all Q-heads x kGroupN nodes).
    if (split == 0) {
        uint64_t rem_mask = union_mask;
        while (rem_mask != 0ull) {
            int cnt = 0;
            int my_j = -1;
            uint64_t m = rem_mask;
            #pragma unroll
            for (int r = 0; r < kWarps; ++r) {
                if (m == 0ull) break;
                const int j = __ffsll(static_cast<long long>(m)) - 1;
                m &= (m - 1ull);
                if (j >= n_b) {
                    m = 0ull;
                    break;
                }
                if (threadIdx.x == 0) tree_j[r] = j;
                if (warp == r) my_j = j;
                ++cnt;
            }
            rem_mask = m;
            if (cnt == 0) break;
            if (my_j >= 0) {
                const float* tk = tree_k + size_t(start + my_j) * ld_kv + size_t(kh) * dim;
                const float* tv = tree_v + size_t(start + my_j) * ld_kv + size_t(kh) * dim;
                stage_sealkv_f32_pair<Format>(tk, tv, dim, lane, false, tile_k[warp], tile_v[warp]);
            }
            __syncthreads();
            if (valid_head) {
                tree_attend_tile_rows_masked<kGroupN, kParts>(
                    qv, accum, row_max, row_sum, mask_g, tree_j, tile_k, tile_v, cnt, ng, dim, scale, lane);
            }
            __syncthreads();
        }
    }
}

template<int Format, int kGroupN>
__global__ static void __launch_bounds__(kThreads, 1) attn_tree_paged_batch_cluster_kernel(
    const float* q, int ld_q, int q_stride, const float* gate, int ld_gate, int gate_stride,
    const uint8_t* k_cache, const uint8_t* v_cache, size_t k_stride_bytes, size_t v_stride_bytes,
    const int32_t* block_tables, int max_blocks, int window_blocks,
    const int32_t* slots, const int32_t* base_pos_dev, const int32_t* cu, int B, int max_n,
    const uint64_t* ancestor_mask, const float* tree_k, const float* tree_v, int ld_kv,
    int Hq, int Hkv, int dim, float scale, const __half* sealkv_sink, const __half* sealkv_tail,
    int tail_blocks, float* out, int ld_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __shared__ __align__(16) float tile_k[kWarps][kMaxDim];
    __shared__ __align__(16) float tile_v[kWarps][kMaxDim];
    __shared__ __align__(16) float block_mu[kMaxDim];
    __shared__ float part_max[kWarps], part_sum[kWarps];
    __shared__ float weight[kSplits];
    __shared__ int tree_j[kWarps];

    cg::cluster_group cluster = cg::this_cluster();
    const int split = cluster.block_rank();
    const int group = blockIdx.x / kSplits;
    const int b = blockIdx.z;
    if (b >= B) return;
    const int start = cu[b];
    const int n_b = min(cu[b + 1] - start, max_n);
    const int t0 = group * kGroupN;
    const int ng = min(kGroupN, n_b - t0);
    if (ng <= 0) return;

    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const int heads_per_kv = Hq / Hkv;
    const int groups_per_kv = (heads_per_kv + kWarps - 1) / kWarps;
    const int kh = blockIdx.y / groups_per_kv;
    const int local_head = (blockIdx.y % groups_per_kv) * kWarps + warp;
    const int h = kh * heads_per_kv + local_head;
    const bool valid_head = local_head < heads_per_kv;

    const int slot = slots[b];
    const int base_pos = base_pos_dev[b];
    const int32_t* table = block_tables + size_t(slot) * size_t(max_blocks);
    constexpr int kParts = kMaxDim / kWarp;

    float qv[kGroupN][kParts];
    float accum[kGroupN][kParts];
    float row_max[kGroupN];
    float row_sum[kGroupN];
    uint64_t mask_g[kGroupN];
    uint64_t union_mask = 0ull;
    #pragma unroll
    for (int gi = 0; gi < kGroupN; ++gi) {
        row_max[gi] = -CUDART_INF_F;
        row_sum[gi] = 0.0f;
        const int t = start + t0 + gi;
        const uint64_t m = (gi < ng) ? ancestor_mask[t] : 0ull;
        mask_g[gi] = m;
        union_mask |= m;
        const size_t q_base = (gi < ng) ? (size_t(t) * ld_q + size_t(h) * q_stride) : 0;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            qv[gi][d] = (gi < ng && valid_head && i < dim) ? q[q_base + i] : 0.0f;
            accum[gi][d] = 0.0f;
        }
        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
            if (gi < ng && valid_head) polar_rotate_k_inplace(qv[gi], dim / kWarp, dim, lane);
        }
    }

    tree_paged_prefix_and_ancestors<Format, kGroupN, kSplits>(
        split, slot, base_pos, start, n_b, ng, kh, Hkv, dim, scale, valid_head, warp, lane,
        k_cache, v_cache, k_stride_bytes, v_stride_bytes, table, window_blocks,
        sealkv_sink, sealkv_tail, tail_blocks, tree_k, tree_v, ld_kv,
        mask_g, union_mask, qv, accum, row_max, row_sum, tile_k, tile_v, block_mu, tree_j);

    // DSM cluster merge: unrolled over compile-time gi so accum[kGroupN][kParts] stays 100% in registers.
    const int merge_head = (blockIdx.y % groups_per_kv) * kWarps + split;
    #pragma unroll
    for (int gi = 0; gi < kGroupN; ++gi) {
        if (gi < ng) {
            if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                if (valid_head) polar_unrotate_v_inplace(accum[gi], dim / kWarp, dim, lane);
            }
            #pragma unroll
            for (int d = 0; d < kParts; ++d) {
                const int i = d * kWarp + lane;
                if (i < dim) tile_k[warp][i] = accum[gi][d];
            }
            if (lane == 0) {
                part_max[warp] = row_max[gi];
                part_sum[warp] = row_sum[gi];
            }
            cluster.sync();

            if (merge_head < heads_per_kv) {
                if (threadIdx.x == 0) {
                    float maxima[kSplits], sums[kSplits], max_val = -CUDART_INF_F;
                    #pragma unroll
                    for (int j = 0; j < kSplits; ++j) {
                        maxima[j] = *cluster.map_shared_rank(part_max + split, j);
                        sums[j] = *cluster.map_shared_rank(part_sum + split, j);
                        if (sums[j] > 0.0f) max_val = fmaxf(max_val, maxima[j]);
                    }
                    float sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < kSplits; ++j) {
                        weight[j] = sums[j] > 0.0f ? expf(maxima[j] - max_val) : 0.0f;
                        sum += weight[j] * sums[j];
                    }
                    if (sum > 0.0f) {
                        #pragma unroll
                        for (int j = 0; j < kSplits; ++j) weight[j] /= sum;
                    }
                }
                __syncthreads();
                const int i = threadIdx.x;
                if (i < dim) {
                    float value = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < kSplits; ++j) {
                        const float* vec = cluster.map_shared_rank(tile_k[split], j);
                        value = fmaf(weight[j], vec[i], value);
                    }
                    const int q_head = kh * heads_per_kv + merge_head;
                    const int t = start + t0 + gi;
                    if (gate) value /= 1.0f + expf(-gate[size_t(t) * ld_gate + size_t(q_head) * gate_stride + i]);
                    out[size_t(t) * ld_out + size_t(q_head) * dim + i] = value;
                }
            }
            cluster.sync();
        }
    }
#else
    (void)q; (void)ld_q; (void)q_stride; (void)gate; (void)ld_gate; (void)gate_stride;
    (void)k_cache; (void)v_cache; (void)k_stride_bytes; (void)v_stride_bytes;
    (void)block_tables; (void)max_blocks; (void)window_blocks;
    (void)slots; (void)base_pos_dev; (void)cu; (void)B; (void)max_n;
    (void)ancestor_mask; (void)tree_k; (void)tree_v; (void)ld_kv;
    (void)Hq; (void)Hkv; (void)dim; (void)scale; (void)sealkv_sink; (void)sealkv_tail;
    (void)tail_blocks; (void)out; (void)ld_out;
#endif
}

// Non-cluster GQA + block-level SealKV tree attention kernel (sm_80/86/89 or ZINFER_ATTN_NOCLUSTER=1).
template<int Format, int kGroupN>
__global__ static void __launch_bounds__(kThreads, 1) attn_tree_paged_batch_gqa_kernel(
    const float* q, int ld_q, int q_stride, const float* gate, int ld_gate, int gate_stride,
    const uint8_t* k_cache, const uint8_t* v_cache, size_t k_stride_bytes, size_t v_stride_bytes,
    const int32_t* block_tables, int max_blocks, int window_blocks,
    const int32_t* slots, const int32_t* base_pos_dev, const int32_t* cu, int B, int max_n,
    const uint64_t* ancestor_mask, const float* tree_k, const float* tree_v, int ld_kv,
    int Hq, int Hkv, int dim, float scale, const __half* sealkv_sink, const __half* sealkv_tail,
    int tail_blocks, float* out, int ld_out) {
    __shared__ __align__(16) float tile_k[kWarps][kMaxDim];
    __shared__ __align__(16) float tile_v[kWarps][kMaxDim];
    __shared__ __align__(16) float block_mu[kMaxDim];
    __shared__ int tree_j[kWarps];

    const int group = blockIdx.x;
    const int b = blockIdx.z;
    if (b >= B) return;
    const int start = cu[b];
    const int n_b = min(cu[b + 1] - start, max_n);
    const int t0 = group * kGroupN;
    const int ng = min(kGroupN, n_b - t0);
    if (ng <= 0) return;

    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const int heads_per_kv = Hq / Hkv;
    const int groups_per_kv = (heads_per_kv + kWarps - 1) / kWarps;
    const int kh = blockIdx.y / groups_per_kv;
    const int local_head = (blockIdx.y % groups_per_kv) * kWarps + warp;
    const int h = kh * heads_per_kv + local_head;
    const bool valid_head = local_head < heads_per_kv;

    const int slot = slots[b];
    const int base_pos = base_pos_dev[b];
    const int32_t* table = block_tables + size_t(slot) * size_t(max_blocks);
    constexpr int kParts = kMaxDim / kWarp;

    float qv[kGroupN][kParts];
    float accum[kGroupN][kParts];
    float row_max[kGroupN];
    float row_sum[kGroupN];
    uint64_t mask_g[kGroupN];
    uint64_t union_mask = 0ull;
    #pragma unroll
    for (int gi = 0; gi < kGroupN; ++gi) {
        row_max[gi] = -CUDART_INF_F;
        row_sum[gi] = 0.0f;
        const int t = start + t0 + gi;
        const uint64_t m = (gi < ng) ? ancestor_mask[t] : 0ull;
        mask_g[gi] = m;
        union_mask |= m;
        const size_t q_base = (gi < ng) ? (size_t(t) * ld_q + size_t(h) * q_stride) : 0;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            qv[gi][d] = (gi < ng && valid_head && i < dim) ? q[q_base + i] : 0.0f;
            accum[gi][d] = 0.0f;
        }
        if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
            if (gi < ng && valid_head) polar_rotate_k_inplace(qv[gi], dim / kWarp, dim, lane);
        }
    }

    tree_paged_prefix_and_ancestors<Format, kGroupN, 1>(
        0, slot, base_pos, start, n_b, ng, kh, Hkv, dim, scale, valid_head, warp, lane,
        k_cache, v_cache, k_stride_bytes, v_stride_bytes, table, window_blocks,
        sealkv_sink, sealkv_tail, tail_blocks, tree_k, tree_v, ld_kv,
        mask_g, union_mask, qv, accum, row_max, row_sum, tile_k, tile_v, block_mu, tree_j);

    if (valid_head) {
        #pragma unroll
        for (int gi = 0; gi < kGroupN; ++gi) {
            if (gi < ng) {
                if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                    polar_unrotate_v_inplace(accum[gi], dim / kWarp, dim, lane);
                }
                const float sum = __shfl_sync(kFullWarp, row_sum[gi], 0);
                const float inv = sum > 0.0f ? (1.0f / sum) : 0.0f;
                const int t = start + t0 + gi;
                const float* g_row = gate ? (gate + size_t(t) * ld_gate + size_t(h) * gate_stride) : nullptr;
                float* o_row = out + size_t(t) * ld_out + size_t(h) * dim;
                #pragma unroll
                for (int d = 0; d < kParts; ++d) {
                    const int i = d * kWarp + lane;
                    if (i < dim) {
                        float val = accum[gi][d] * inv;
                        if (g_row) val /= 1.0f + expf(-g_row[i]);
                        o_row[i] = val;
                    }
                }
            }
        }
    }
}

template<int Format>
static inline void launch_attn_tree_paged_batch(
    bool use_cluster, int B, int max_n, int Hq, int Hkv, int head_dim,
    const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
    const uint8_t* kc, const uint8_t* vc, size_t kb, size_t vb, const int32_t* block_tables, int max_blocks,
    int window_blocks, const int32_t* slots, const int32_t* base_pos_dev, const int32_t* cu,
    const uint64_t* ancestor_mask, const float* tree_k, const float* tree_v, int ld_kv,
    float scale, const __half* sink, const __half* tail, int tail_blocks,
    float* out, int ld_out, cudaStream_t stream) {
    if (head_dim <= kMaxDim && Hkv > 0 && (Hq % Hkv) == 0) {
        constexpr int kGroupN = 4;
        const int n_groups = (max_n + kGroupN - 1) / kGroupN;
        const int groups_per_kv = (Hq / Hkv + kWarps - 1) / kWarps;
        if (use_cluster) {
            cudaLaunchAttribute attrs[1];
            attrs[0].id = cudaLaunchAttributeClusterDimension;
            attrs[0].val.clusterDim.x = kSplits;
            attrs[0].val.clusterDim.y = 1;
            attrs[0].val.clusterDim.z = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(n_groups * kSplits, Hkv * groups_per_kv, B);
            cfg.blockDim = dim3(kThreads);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = stream;
            cfg.attrs = attrs;
            cfg.numAttrs = 1;
            cudaLaunchKernelEx(&cfg, attn_tree_paged_batch_cluster_kernel<Format, kGroupN>,
                               q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb,
                               block_tables, max_blocks, window_blocks, slots, base_pos_dev, cu, B, max_n,
                               ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv, head_dim, scale,
                               sink, tail, tail_blocks, out, ld_out);
        } else {
            const dim3 grid(n_groups, Hkv * groups_per_kv, B);
            attn_tree_paged_batch_gqa_kernel<Format, kGroupN><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb,
                block_tables, max_blocks, window_blocks, slots, base_pos_dev, cu, B, max_n,
                ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv, head_dim, scale,
                sink, tail, tail_blocks, out, ld_out);
        }
        return;
    }
    const dim3 grid(max_n, Hq, B);
    attn_tree_paged_batch_kernel<Format><<<grid, kWarp, 0, stream>>>(
        q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
        window_blocks, slots, base_pos_dev, cu, B, max_n, ancestor_mask, tree_k, tree_v, ld_kv, Hq, Hkv,
        head_dim, scale, sink, tail, tail_blocks, out, ld_out);
}

int zf_attn_tree_paged_batch(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                             const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                             int window_blocks, const int32_t* slots, const int32_t* base_pos_dev, const int32_t* cu,
                             int B, int max_n, const uint64_t* ancestor_mask, const float* tree_k, const float* tree_v,
                             int ld_kv, int Hq, int Hkv, int head_dim, float scale,
                             const void* sealkv_sink, const void* sealkv_tail, float* out, int ld_out, cudaStream_t stream) {
    if (B <= 0 || max_n <= 0 || Hq <= 0) return 0;
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);
    const auto* sink = static_cast<const __half*>(sealkv_sink);
    const auto* tail = static_cast<const __half*>(sealkv_tail);
    const int tail_blocks = sealkv_tail_blocks_for(kv_dtype);
    const bool use_cluster = zf_attn_use_cluster();
    switch (kv_dtype) {
        case ZF_KV_F16: {
            const size_t rb = zf_kv_row_bytes(kv_dtype, head_dim);
            launch_attn_tree_paged_batch<ZF_KV_F16>(
                use_cluster, B, max_n, Hq, Hkv, head_dim,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, rb, rb, block_tables, max_blocks,
                window_blocks, slots, base_pos_dev, cu, ancestor_mask, tree_k, tree_v, ld_kv,
                scale, sink, tail, 1, out, ld_out, stream);
            break;
        }
        case ZF_KV_Q8: {
            const size_t rb = zf_kv_row_bytes(kv_dtype, head_dim);
            launch_attn_tree_paged_batch<ZF_KV_Q8>(
                use_cluster, B, max_n, Hq, Hkv, head_dim,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, rb, rb, block_tables, max_blocks,
                window_blocks, slots, base_pos_dev, cu, ancestor_mask, tree_k, tree_v, ld_kv,
                scale, sink, tail, 1, out, ld_out, stream);
            break;
        }
        case ZF_KV_Q4: {
            const size_t rb = zf_kv_row_bytes(kv_dtype, head_dim);
            launch_attn_tree_paged_batch<ZF_KV_Q4>(
                use_cluster, B, max_n, Hq, Hkv, head_dim,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, rb, rb, block_tables, max_blocks,
                window_blocks, slots, base_pos_dev, cu, ancestor_mask, tree_k, tree_v, ld_kv,
                scale, sink, tail, 1, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV3: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_tree_paged_batch<ZF_KV_SEALKV3>(
                use_cluster, B, max_n, Hq, Hkv, head_dim,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                window_blocks, slots, base_pos_dev, cu, ancestor_mask, tree_k, tree_v, ld_kv,
                scale, sink, tail, 1, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV2: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_tree_paged_batch<ZF_KV_SEALKV2>(
                use_cluster, B, max_n, Hq, Hkv, head_dim,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                window_blocks, slots, base_pos_dev, cu, ancestor_mask, tree_k, tree_v, ld_kv,
                scale, sink, tail, 1, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV4: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_tree_paged_batch<ZF_KV_SEALKV4>(
                use_cluster, B, max_n, Hq, Hkv, head_dim,
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                window_blocks, slots, base_pos_dev, cu, ancestor_mask, tree_k, tree_v, ld_kv,
                scale, sink, tail, 1, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV2_QJL: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_tree_paged_batch<ZF_KV_SEALKV2_QJL>(
                use_cluster, B, max_n, Hq, Hkv, head_dim, q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride,
                kc, vc, kb, vb, block_tables, max_blocks, window_blocks, slots, base_pos_dev, cu, ancestor_mask,
                tree_k, tree_v, ld_kv, scale, sink, tail, tail_blocks, out, ld_out, stream);
            break;
        }
        case ZF_KV_SEALKV25_POLAR: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            launch_attn_tree_paged_batch<ZF_KV_SEALKV25_POLAR>(
                use_cluster, B, max_n, Hq, Hkv, head_dim, q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride,
                kc, vc, kb, vb, block_tables, max_blocks, window_blocks, slots, base_pos_dev, cu, ancestor_mask,
                tree_k, tree_v, ld_kv, scale, sink, tail, tail_blocks, out, ld_out, stream);
            break;
        }
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// ======================================================================================
// Zero-Decode Spotlight Attention & QSA Indexer Scoring Kernels

// ======================================================================================

// Helper: stage one logical key vector `pos` for KV head `kh` into warp-private `dst[0..dim]`.
// Must be invoked AFTER zf_kv_append / zf_kv_append_sealkv has committed the current chunk
// covering [chunk_start_pos, chunk_end_pos), so block 0 lives in sealkv_sink, sealed blocks
// 1..chunk_tail_blk-1 live in k_cache, and any unsealed final block lives in sealkv_tail.
template<int Format>
static __device__ __forceinline__ void spotlight_stage_key(
    const uint8_t* k_cache, size_t k_stride_bytes, const int32_t* table, int window_blocks,
    int slot, int kh, int Hkv, int dim, int pos, int chunk_end_pos, int chunk_tail_blk, bool chunk_has_tail,
    const __half* sealkv_sink, const __half* sealkv_tail, int tail_blocks, int lane, float* dst) {
    constexpr bool kIsSeal = (Format == ZF_KV_SEALKV3 || Format == ZF_KV_SEALKV2 || Format == ZF_KV_SEALKV4
                           || Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    constexpr bool kIsRing = (Format == ZF_KV_SEALKV2_QJL || Format == ZF_KV_SEALKV25_POLAR);
    if constexpr (kIsSeal) {
        const int blk = pos / ZF_KV_BLOCK;
        const int in_blk = pos % ZF_KV_BLOCK;
        const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
        const int qjl_tail_hi = (chunk_end_pos > 0) ? ((chunk_end_pos - 1) / ZF_KV_BLOCK) : 0;
        const int qjl_tail_lo = max(1, qjl_tail_hi - (tail_blocks - 1));
        const bool in_qjl_tail = (kIsRing && tail_blocks > 1 && chunk_end_pos > ZF_KV_BLOCK
            && blk >= qjl_tail_lo && blk <= qjl_tail_hi);
        if (blk == 0) {
            const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
            if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                stage_f16_polar_k(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k, dim, lane, dst);
            } else {
                stage_kv<ZF_KV_F16>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k, dim, lane, dst);
            }
        } else if (in_qjl_tail) {
            const int ring = blk % tail_blocks;
            const size_t tail_slot_stride = size_t(tail_blocks) * 2 * half_elems;
            const size_t off_k = (size_t(slot) * tail_slot_stride + size_t(ring) * 2 * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
            if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                stage_f16_polar_k(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k, dim, lane, dst);
            } else {
                stage_kv<ZF_KV_F16>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k, dim, lane, dst);
            }
        } else if (chunk_has_tail && blk == chunk_tail_blk) {
            const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
            if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                stage_f16_polar_k(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k, dim, lane, dst);
            } else {
                stage_kv<ZF_KV_F16>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k, dim, lane, dst);
            }
        } else {
            const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
            const size_t phys = size_t(table[blk_idx]);
            constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
            if constexpr (Format == ZF_KV_SEALKV4) {
                stage_sealkv4_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, dst);
            } else if constexpr (Format == ZF_KV_SEALKV2_QJL) {
                stage_sealkv2_qjl_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, dst);
            } else if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
                stage_sealkv25_polar_k(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, dst);
            } else {
                stage_sealkv<kBits, true>(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, dst);
            }
        }

    } else {
        const size_t offset = (physical_slot_win(table, pos, window_blocks) * Hkv + kh) * k_stride_bytes;
        stage_kv<Format>(k_cache + offset, dim, lane, dst);
    }
}

// Dense exact softmax attention probability extraction from `n_q` query rows onto `[ctx_start, ctx_end)`
// with full causal softmax denominator over `[min_pos, pos_q]` (so attention sinks at `< ctx_start`
// naturally absorb irrelevant mass instead of inflating noise).
template<int Format>
static __global__ void spotlight_attn_scores_kernel(
    const float* q, int ld_q, int q_stride, const uint8_t* k_cache, size_t k_stride_bytes,
    const int32_t* table, int window_blocks, int slot, int chunk_start_pos, int chunk_end_pos,
    int q_row_start, int n_q, int q_total, int ctx_start, int ctx_end, int Hq, int Hkv, int dim, float scale,
    const __half* sealkv_sink, const __half* sealkv_tail, int tail_blocks, const float* head_weights,
    float* out_scores, float* out_per_head) {
    const int q_local = blockIdx.x;
    const int h = blockIdx.y;
    const float w_h = head_weights ? head_weights[h] : (1.0f / float(Hq));
    if (w_h == 0.0f && out_per_head == nullptr) return;

    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const int q_row = q_row_start + q_local;
    const int pos_q = chunk_start_pos + q_row;
    const int min_pos = window_min_pos(pos_q, window_blocks);
    const int attend_end = pos_q + 1;
    const int emit_start = max(ctx_start, min_pos);
    const int emit_end = min(ctx_end, attend_end);
    if (emit_start >= emit_end) return;

    const int heads_per_kv = Hq / Hkv;
    const int kh = h / heads_per_kv;
    const int chunk_tail_blk = chunk_end_pos / ZF_KV_BLOCK;
    const bool chunk_has_tail = (chunk_end_pos >= ZF_KV_BLOCK) && ((chunk_end_pos % ZF_KV_BLOCK) != 0);
    const int ctx_len = ctx_end - ctx_start;
    const float inv_nq = 1.0f / float(q_total > 0 ? q_total : n_q);

    constexpr int kParts = kMaxDim / kWarp;
    float qv[kParts];
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        qv[d] = i < dim ? q[size_t(q_row) * ld_q + size_t(h) * q_stride + i] : 0.0f;
    }
    if constexpr (Format == ZF_KV_SEALKV25_POLAR) {
        polar_rotate_k_inplace(qv, dim / kWarp, dim, lane);
    }

    __shared__ __align__(16) float tile_k[kWarps][kMaxDim];
    __shared__ float warp_m[kWarps];
    __shared__ float warp_l[kWarps];

    // Pass 1: exact online log-sum-exp over all causal keys [min_pos, pos_q].
    float local_m = -CUDART_INF_F;
    float local_l = 0.0f;
    for (int pos = min_pos + warp; pos < attend_end; pos += kWarps) {
        spotlight_stage_key<Format>(
            k_cache, k_stride_bytes, table, window_blocks, slot, kh, Hkv, dim, pos,
            chunk_end_pos, chunk_tail_blk, chunk_has_tail, sealkv_sink, sealkv_tail, tail_blocks, lane, tile_k[warp]);
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) dot = fmaf(qv[d], tile_k[warp][i], dot);
        }
        dot = warp_sum(dot) * scale;
        if (lane == 0) {
            const float next_m = fmaxf(local_m, dot);
            local_l = local_l * expf(local_m - next_m) + expf(dot - next_m);
            local_m = next_m;
        }
    }
    if (lane == 0) {
        warp_m[warp] = local_m;
        warp_l[warp] = local_l;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float g_m = -CUDART_INF_F;
        for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, warp_m[w]);
        float g_l = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            if (warp_l[w] > 0.0f) g_l += warp_l[w] * expf(warp_m[w] - g_m);
        }
        warp_m[0] = g_m;
        warp_l[0] = g_l > 0.0f ? (1.0f / g_l) : 0.0f;
    }
    __syncthreads();
    const float row_max = warp_m[0];
    const float inv_sum = warp_l[0];
    if (inv_sum == 0.0f) return;

    // Pass 2: emit weighted probabilities over [emit_start, emit_end) only.
    const float weighted_scale = w_h * inv_nq;
    for (int pos = emit_start + warp; pos < emit_end; pos += kWarps) {
        spotlight_stage_key<Format>(
            k_cache, k_stride_bytes, table, window_blocks, slot, kh, Hkv, dim, pos,
            chunk_end_pos, chunk_tail_blk, chunk_has_tail, sealkv_sink, sealkv_tail, tail_blocks, lane, tile_k[warp]);
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            if (i < dim) dot = fmaf(qv[d], tile_k[warp][i], dot);
        }
        dot = warp_sum(dot) * scale;
        if (lane == 0) {
            const float p = expf(dot - row_max) * inv_sum;
            const int rel = pos - ctx_start;
            if (out_scores && w_h != 0.0f) atomicAdd(&out_scores[rel], weighted_scale * p);
            if (out_per_head) atomicAdd(&out_per_head[size_t(h) * ctx_len + rel], inv_nq * p);
        }
    }
}

int zf_spotlight_attn_scores(
    const float* q, int ld_q, int q_head_stride, const void* k_cache, int kv_dtype,
    const int32_t* block_tables, int max_blocks, int window_blocks, int slot,
    int chunk_start_pos, int chunk_end_pos, int q_row_start, int n_q, int q_total, int ctx_start, int ctx_end,
    int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail,
    const float* head_weights, float* out_scores, float* out_per_head, cudaStream_t stream) {
    if (n_q <= 0 || Hq <= 0 || ctx_end <= ctx_start) return 0;
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const int32_t* table = block_tables + size_t(slot) * max_blocks;
    const auto* sink = static_cast<const __half*>(sealkv_sink);
    const auto* tail = static_cast<const __half*>(sealkv_tail);
    const int tail_blocks = sealkv_tail_blocks_for(kv_dtype);
    const dim3 grid(n_q, Hq);
    switch (kv_dtype) {
        case ZF_KV_F16: {
            const size_t rb = zf_kv_row_bytes(kv_dtype, head_dim);
            spotlight_attn_scores_kernel<ZF_KV_F16><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, kc, rb, table, window_blocks, slot, chunk_start_pos, chunk_end_pos,
                q_row_start, n_q, q_total, ctx_start, ctx_end, Hq, Hkv, head_dim, scale, sink, tail, 1, head_weights,
                out_scores, out_per_head);
            break;
        }
        case ZF_KV_Q8: {
            const size_t rb = zf_kv_row_bytes(kv_dtype, head_dim);
            spotlight_attn_scores_kernel<ZF_KV_Q8><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, kc, rb, table, window_blocks, slot, chunk_start_pos, chunk_end_pos,
                q_row_start, n_q, q_total, ctx_start, ctx_end, Hq, Hkv, head_dim, scale, sink, tail, 1, head_weights,
                out_scores, out_per_head);
            break;
        }
        case ZF_KV_Q4: {
            const size_t rb = zf_kv_row_bytes(kv_dtype, head_dim);
            spotlight_attn_scores_kernel<ZF_KV_Q4><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, kc, rb, table, window_blocks, slot, chunk_start_pos, chunk_end_pos,
                q_row_start, n_q, q_total, ctx_start, ctx_end, Hq, Hkv, head_dim, scale, sink, tail, 1, head_weights,
                out_scores, out_per_head);
            break;
        }
        case ZF_KV_SEALKV3: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            spotlight_attn_scores_kernel<ZF_KV_SEALKV3><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, kc, kb, table, window_blocks, slot, chunk_start_pos, chunk_end_pos,
                q_row_start, n_q, q_total, ctx_start, ctx_end, Hq, Hkv, head_dim, scale, sink, tail, 1, head_weights,
                out_scores, out_per_head);
            break;
        }
        case ZF_KV_SEALKV2: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            spotlight_attn_scores_kernel<ZF_KV_SEALKV2><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, kc, kb, table, window_blocks, slot, chunk_start_pos, chunk_end_pos,
                q_row_start, n_q, q_total, ctx_start, ctx_end, Hq, Hkv, head_dim, scale, sink, tail, 1, head_weights,
                out_scores, out_per_head);
            break;
        }
        case ZF_KV_SEALKV4: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            spotlight_attn_scores_kernel<ZF_KV_SEALKV4><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, kc, kb, table, window_blocks, slot, chunk_start_pos, chunk_end_pos,
                q_row_start, n_q, q_total, ctx_start, ctx_end, Hq, Hkv, head_dim, scale, sink, tail, 1, head_weights,
                out_scores, out_per_head);
            break;
        }
        case ZF_KV_SEALKV2_QJL: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            spotlight_attn_scores_kernel<ZF_KV_SEALKV2_QJL><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, kc, kb, table, window_blocks, slot, chunk_start_pos, chunk_end_pos,
                q_row_start, n_q, q_total, ctx_start, ctx_end, Hq, Hkv, head_dim, scale, sink, tail, tail_blocks,
                head_weights, out_scores, out_per_head);
            break;
        }
        case ZF_KV_SEALKV25_POLAR: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            spotlight_attn_scores_kernel<ZF_KV_SEALKV25_POLAR><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, kc, kb, table, window_blocks, slot, chunk_start_pos, chunk_end_pos,
                q_row_start, n_q, q_total, ctx_start, ctx_end, Hq, Hkv, head_dim, scale, sink, tail, tail_blocks,
                head_weights, out_scores, out_per_head);
            break;
        }
        default:
            return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// Native Qwen4 QSA lightning-indexer Spotlight scoring over all visible Q8 pooled keys.
// Computes ReLU-summed indexer scores across n_idx_heads, applies softmax over all visible pools
// [first_pool, end_pool), and broadcasts each pool's probability to its `ratio` token positions
// inside [ctx_start, ctx_end).
static __global__ void spotlight_idx_scores_kernel(
    const float* q_idx, int ld_q, int n_heads, int dim, const uint8_t* pooled,
    const int32_t* table, int window_blocks, int chunk_start_pos, int q_row_start, int n_q, int q_total,
    int ctx_start, int ctx_end, int ratio, float layer_weight, float* out_scores) {
    if (layer_weight == 0.0f) return;
    const int q_local = blockIdx.x;
    const int q_row = q_row_start + q_local;
    const int pos_q = chunk_start_pos + q_row;
    const int first_pool = window_min_pos(pos_q, window_blocks) / ratio;
    const int end_pool = (pos_q + 1) / ratio;
    if (end_pool <= first_pool) return;

    const int lane = threadIdx.x % kWarp;
    const int warp = threadIdx.x / kWarp;
    const float* queries = q_idx + size_t(q_row) * ld_q;
    const float scale = rsqrtf(float(dim));
    const size_t row_bytes = size_t(dim) + sizeof(float);
    constexpr int kParts = kMaxDim / kWarp;

    __shared__ float warp_m[kWarps];
    __shared__ float warp_l[kWarps];

    auto pool_score = [&](int j) -> float {
        const size_t pool_slot = physical_slot_win(table, j * ratio, window_blocks) / ratio;
        const uint8_t* key = pooled + pool_slot * row_bytes;
        const float k_scale = __shfl_sync(kFullWarp, lane == 0 ? __uint_as_float(load_word(key + dim)) : 0.0f, 0);
        float kv[kParts];
        #pragma unroll
        for (int d = 0; d < kParts; ++d) {
            const int i = d * kWarp + lane;
            kv[d] = i < dim ? float(int8_t(key[i])) * k_scale : 0.0f;
        }
        float score = 0.0f;
        for (int h = 0; h < n_heads; ++h) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < kParts; ++d) {
                const int i = d * kWarp + lane;
                if (i < dim) dot = fmaf(queries[h * dim + i], kv[d], dot);
            }
            dot = warp_sum(dot);
            if (lane == 0) score += fmaxf(dot, 0.0f);
        }
        return score * scale;
    };

    float local_m = -CUDART_INF_F;
    float local_l = 0.0f;
    for (int j = first_pool + warp; j < end_pool; j += kWarps) {
        const float s = pool_score(j);
        if (lane == 0) {
            const float next_m = fmaxf(local_m, s);
            local_l = local_l * expf(local_m - next_m) + expf(s - next_m);
            local_m = next_m;
        }
    }
    if (lane == 0) {
        warp_m[warp] = local_m;
        warp_l[warp] = local_l;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        float g_m = -CUDART_INF_F;
        for (int w = 0; w < kWarps; ++w) g_m = fmaxf(g_m, warp_m[w]);
        float g_l = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            if (warp_l[w] > 0.0f) g_l += warp_l[w] * expf(warp_m[w] - g_m);
        }
        warp_m[0] = g_m;
        warp_l[0] = g_l > 0.0f ? (1.0f / g_l) : 0.0f;
    }
    __syncthreads();
    const float row_max = warp_m[0];
    const float inv_sum = warp_l[0];
    if (inv_sum == 0.0f) return;

    const int p_start = max(first_pool, ctx_start / ratio);
    const int p_end = min(end_pool, (ctx_end + ratio - 1) / ratio);
    const float coeff = layer_weight / float(q_total > 0 ? q_total : n_q);
    for (int j = p_start + warp; j < p_end; j += kWarps) {
        const float s = pool_score(j);
        if (lane == 0) {
            const float p = expf(s - row_max) * inv_sum * coeff;
            const int base_pos = j * ratio;
            for (int r = 0; r < ratio; ++r) {
                const int pos = base_pos + r;
                if (pos >= ctx_start && pos < ctx_end) {
                    atomicAdd(&out_scores[pos - ctx_start], p);
                }
            }
        }
    }
}

int zf_spotlight_idx_scores(
    const float* q_idx, int ld_q, int n_idx_heads, int idx_dim, const void* pool_cache,
    const int32_t* block_tables, int max_blocks, int window_blocks, int slot,
    int chunk_start_pos, int q_row_start, int n_q, int q_total, int ctx_start, int ctx_end, int ratio,
    float layer_weight, float* out_scores, cudaStream_t stream) {
    if (n_q <= 0 || n_idx_heads <= 0 || ctx_end <= ctx_start || layer_weight == 0.0f) return 0;
    const auto* pooled = static_cast<const uint8_t*>(pool_cache);
    const int32_t* table = block_tables + size_t(slot) * max_blocks;
    spotlight_idx_scores_kernel<<<n_q, kThreads, 0, stream>>>(
        q_idx, ld_q, n_idx_heads, idx_dim, pooled, table, window_blocks,
        chunk_start_pos, q_row_start, n_q, q_total, ctx_start, ctx_end, ratio, layer_weight, out_scores);
    return cudaGetLastError();
}
