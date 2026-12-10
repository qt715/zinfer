#include "zinfer_kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <math_constants.h>

constexpr int kWarp = 32;
constexpr int kThreads = 256;
constexpr int kWarps = kThreads / kWarp;
constexpr int kMaxDim = 256;
constexpr unsigned kFullWarp = 0xffffffffu;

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
            return size_t(ZF_KV_BLOCK) * sizeof(float)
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
            // Keep the double-precision frequency for long-context phase accuracy.
            const double exponent = rot_dim == 64 ? -double(i) / 32.0 : -2.0 * i / rot_dim;
            const float inv_freq = float(pow(double(theta), exponent));
            const float angle = pos * inv_freq;
            float s, c;
            sincosf(angle, &s, &c);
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

// Update per-sequence FP16 sink (logical block 0) and active unsealed tail staging buffers,
// plus optional speculative verification prefixes for `restore_prefix`.
static __global__ void sealkv_update_staging_kernel(
    const float* k, int ld_k, const float* v, int ld_v, const int32_t* positions, const int32_t* cu_seqlens,
    const int32_t* slot_ids, int Hkv, int dim, const __half* sink_read, __half* sink_write,
    const __half* tail_read, __half* tail_write, __half* tail_prefixes, int prefix_count) {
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
    if (kv_dtype == ZF_KV_SEALKV3) {
        sealkv_seal_kernel<3><<<dim3(T, n_kv_heads), kWarp, 0, stream>>>(
            k, ld_k, v, ld_v, token_seq, token_slot, positions, cu_seqlens, block_tables, max_blocks,
            window_blocks, n_kv_heads, head_dim, k_blk_bytes, v_blk_bytes, tr, kc, vc);
    } else if (kv_dtype == ZF_KV_SEALKV2) {
        sealkv_seal_kernel<2><<<dim3(T, n_kv_heads), kWarp, 0, stream>>>(
            k, ld_k, v, ld_v, token_seq, token_slot, positions, cu_seqlens, block_tables, max_blocks,
            window_blocks, n_kv_heads, head_dim, k_blk_bytes, v_blk_bytes, tr, kc, vc);
    } else {
        return cudaErrorInvalidValue;
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    const int threads = (head_dim + kWarp - 1) / kWarp * kWarp;
    sealkv_update_staging_kernel<<<dim3(B, n_kv_heads), threads, 0, stream>>>(
        k, ld_k, v, ld_v, positions, cu_seqlens, slot_ids, n_kv_heads, head_dim,
        static_cast<const __half*>(sink_read), static_cast<__half*>(sink_write),
        tr, static_cast<__half*>(tail_write), static_cast<__half*>(tail_prefixes), prefix_count);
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

// A cluster partitions the selected positions across eight CTAs without any
// global scratch or a second launch. Each CTA stages eight rows cooperatively
// and uses one warp per Q head (up to eight), reusing both K and V across heads.
// Splits follow the old per-warp key ordering, preserving its FP32 merge order.
constexpr int kSplits = 8;
namespace cg = cooperative_groups;

template<int Format>
__global__ __cluster_dims__(kSplits, 1, 1) static void attn_paged_kernel(
    const float* q, int ld_q, int q_stride, const float* gate, int ld_gate, int gate_stride,
    const uint8_t* k_cache, const uint8_t* v_cache, size_t k_stride_bytes, size_t v_stride_bytes,
    const int32_t* tables, int max_blocks, int window_blocks, const int32_t* token_seq, const int32_t* token_slot,
    const int32_t* cu_seqlens, const int32_t* positions, const int32_t* sel, const int32_t* nsel, int sel_cap,
    int ratio, int Hq, int Hkv, int dim, float scale, const __half* sealkv_sink, const __half* sealkv_tail,
    const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out) {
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
    const int min_pos = window_min_pos(pos_t, window_blocks);
    const int tail = sel ? length / ratio * ratio : min_pos;
    const int selected = sel ? nsel[t] * ratio : 0;
    const int attend = selected + length - tail;
    const int32_t* table = tables + size_t(slot) * max_blocks;
    constexpr bool kIsSeal = (Format == ZF_KV_SEALKV3 || Format == ZF_KV_SEALKV2);
    // The open block is query-relative, not batch-relative. A later token
    // completing the block must not quantize keys/values seen by earlier queries.
    const int tail_blk = kIsSeal ? length / ZF_KV_BLOCK : -1;
    const size_t half_elems = size_t(ZF_KV_BLOCK) * Hkv * dim;
    constexpr int kParts = kMaxDim / kWarp;
    float qv[kParts], accum[kParts] = {};
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        qv[d] = valid_head && i < dim ? q[size_t(t) * ld_q + h * q_stride + i] : 0.0f;
    }

    float row_max = -CUDART_INF_F, row_sum = 0.0f;
    for (int base = split; base < attend; base += kSplits * kWarps) {
        const int n = base + warp * kSplits;
        if (n < attend) {
            if constexpr (kIsSeal) {
                int pos = 0;
                if (lane == 0) {
                    pos = n < selected ? sel[size_t(t) * sel_cap + n / ratio] * ratio + n % ratio : tail + n - selected;
                }
                pos = __shfl_sync(kFullWarp, pos, 0);
                const int blk = pos / ZF_KV_BLOCK;
                const int in_blk = pos % ZF_KV_BLOCK;
                if (blk == 0) {
                    const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                    const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                    stage_kv<ZF_KV_F16>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_k, dim, lane, tile_k[warp]);
                    stage_kv<ZF_KV_F16>(reinterpret_cast<const uint8_t*>(sealkv_sink) + off_v, dim, lane, tile_v[warp]);
                } else if (blk == tail_blk) {
                    const int start = cu_seqlens[b];
                    const int rel = pos - positions[start];
                    if (current_k && rel >= 0) {
                        const size_t off = size_t(start + rel) * ld_kv + kh * dim;
                        for (int i = lane; i < dim; i += kWarp) {
                            tile_k[warp][i] = __half2float(__float2half_rn(current_k[off + i]));
                            tile_v[warp][i] = __half2float(__float2half_rn(current_v[off + i]));
                        }
                    } else {
                        const size_t off_k = ((size_t(slot) * 2 + 0) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        const size_t off_v = ((size_t(slot) * 2 + 1) * half_elems + (size_t(in_blk) * Hkv + kh) * dim) * sizeof(__half);
                        stage_kv<ZF_KV_F16>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_k, dim, lane, tile_k[warp]);
                        stage_kv<ZF_KV_F16>(reinterpret_cast<const uint8_t*>(sealkv_tail) + off_v, dim, lane, tile_v[warp]);
                    }
                } else {
                    const int blk_idx = window_blocks > 0 ? (blk % window_blocks) : blk;
                    const size_t phys = size_t(table[blk_idx]);
                    constexpr int kBits = (Format == ZF_KV_SEALKV3) ? 3 : 2;
                    stage_sealkv<kBits, true>(k_cache + (phys * Hkv + kh) * k_stride_bytes, in_blk, dim, lane, tile_k[warp]);
                    stage_sealkv<kBits, false>(v_cache + (phys * Hkv + kh) * v_stride_bytes, in_blk, dim, lane, tile_v[warp]);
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
    #pragma unroll
    for (int d = 0; d < kParts; ++d) {
        const int i = d * kWarp + lane;
        if (i < dim) tile_k[warp][i] = accum[d]; // recycle the staged K tile for partial outputs
    }
    if (lane == 0) {
        part_max[warp] = row_max;
        part_sum[warp] = row_sum;
    }
    cluster.sync();

    // Distribute the final merge by head across cluster ranks, rather than
    // funnelling every head's DSM reads through rank zero.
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
    // Keep every DSM segment alive until all rank-local merges have completed.
    cluster.sync();
}

int zf_attn_paged(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                  const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                  int window_blocks, const int32_t* token_seq, const int32_t* token_slot, const int32_t* cu_seqlens,
                  const int32_t* positions, const int32_t* qsa_sel, const int32_t* qsa_nsel, int sel_cap, int ratio, int T,
                  int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail,
                  const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out, cudaStream_t stream) {
    if (T == 0 || Hq == 0) return 0;
    const dim3 grid(T * kSplits, Hkv * ((Hq / Hkv + kWarps - 1) / kWarps));
    const auto* kc = static_cast<const uint8_t*>(k_cache);
    const auto* vc = static_cast<const uint8_t*>(v_cache);
    const auto* sk = static_cast<const __half*>(sealkv_sink);
    const auto* st = static_cast<const __half*>(sealkv_tail);
    switch (kv_dtype) {
        case ZF_KV_F16: {
            const size_t bytes = zf_kv_row_bytes(kv_dtype, head_dim);
            attn_paged_kernel<ZF_KV_F16><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, bytes, bytes, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq, Hkv,
                head_dim, scale, sk, st, current_k, current_v, ld_kv, out, ld_out);
            break;
        }
        case ZF_KV_Q8: {
            const size_t bytes = zf_kv_row_bytes(kv_dtype, head_dim);
            attn_paged_kernel<ZF_KV_Q8><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, bytes, bytes, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq, Hkv,
                head_dim, scale, sk, st, current_k, current_v, ld_kv, out, ld_out);
            break;
        }
        case ZF_KV_Q4: {
            const size_t bytes = zf_kv_row_bytes(kv_dtype, head_dim);
            attn_paged_kernel<ZF_KV_Q4><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, bytes, bytes, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq, Hkv,
                head_dim, scale, sk, st, current_k, current_v, ld_kv, out, ld_out);
            break;
        }
        case ZF_KV_SEALKV3: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            attn_paged_kernel<ZF_KV_SEALKV3><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq, Hkv,
                head_dim, scale, sk, st, current_k, current_v, ld_kv, out, ld_out);
            break;
        }
        case ZF_KV_SEALKV2: {
            const size_t kb = zf_kv_k_block_bytes(kv_dtype, head_dim);
            const size_t vb = zf_kv_v_block_bytes(kv_dtype, head_dim);
            attn_paged_kernel<ZF_KV_SEALKV2><<<grid, kThreads, 0, stream>>>(
                q, ld_q, q_head_stride, gate, ld_gate, gate_head_stride, kc, vc, kb, vb, block_tables, max_blocks,
                window_blocks, token_seq, token_slot, cu_seqlens, positions, qsa_sel, qsa_nsel, sel_cap, ratio, Hq, Hkv,
                head_dim, scale, sk, st, current_k, current_v, ld_kv, out, ld_out);
            break;
        }
        default: return cudaErrorInvalidValue;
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
            const int blocks = min((max_pools + kWarps - 1) / kWarps, max(1, min(128, 1024 / tile_t)));
            if (n_idx_heads == 4 && idx_dim == 128 && (ld_q & 3) == 0) {
                index_score_q8_kernel<true><<<dim3(blocks, tile_t), kThreads, 0, stream>>>(
                    q_idx + size_t(t0) * ld_q, ld_q, n_idx_heads, idx_dim, pooled, block_tables, max_blocks,
                    window_blocks, token_slot + t0, positions + t0, ratio, top_pools, score_scratch, max_pools);
            } else {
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
