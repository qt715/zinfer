// Blackwell/Hopper per-row FP8 E4M3 dense linear kernels + pre-tuned cublasLtMatmul dispatch.
// Weight layout: data = __nv_fp8_e4m3[n][k] row-major, scales = float[n] (max_abs_row / 448).
// Runtime: dynamic per-token FP8 quantization of x[m][k] -> cublasLtMatmul (F32 out) ->
// outer-product scale epilogue y[r][c] *= x_scale[r] * w_scale[c].
#include "zinfer_kernels.h"
#include "zinfer_pdl.cuh"

#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#if (defined(__has_include) && __has_include(<cuda_fp4.h>)) || (defined(CUDART_VERSION) && (CUDART_VERSION >= 12080))
#include <cuda_fp4.h>
#endif
#include <cuda_fp8.h>
#include <atomic>
#include <math.h>
#include <mutex>
#include <string.h>
#include <unordered_map>

namespace {

constexpr int FP8_THREADS = 256;
constexpr unsigned FULL_MASK = 0xffffffffu;

static __device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_down_sync(FULL_MASK, v, d));
    return v;
}

static __device__ __forceinline__ float block_max(float v) {
    __shared__ float sm[FP8_THREADS / 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_max(v);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float out = (lane < FP8_THREADS / 32) ? sm[lane] : 0.0f;
    if (warp == 0) {
        out = warp_max(out);
        if (lane == 0) sm[0] = out;
    }
    __syncthreads();
    return sm[0];
}

static __global__ void quantize_bf16_to_fp8_rowwise_kernel(const uint16_t* src, int rows, int k,
                                                            uint8_t* dst_fp8, float* dst_scales) {
    int row = int(blockIdx.x);
    if (row >= rows) return;
    const uint16_t* in = src + size_t(row) * k;
    uint8_t* out = dst_fp8 + size_t(row) * k;

    float local_max = 0.0f;
    for (int c = threadIdx.x; c < k; c += FP8_THREADS) {
        float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(in + c));
        local_max = fmaxf(local_max, fabsf(v));
    }
    float amax = block_max(local_max);
    float scale = (amax > 1e-12f) ? (amax / 448.0f) : 1e-12f;
    float inv = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
    if (threadIdx.x == 0) dst_scales[row] = (amax > 1e-12f) ? scale : 0.0f;

    for (int c = threadIdx.x; c < k; c += FP8_THREADS) {
        float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(in + c)) * inv;
        out[c] = uint8_t(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
    }
}

static __global__ void f32_to_fp8_rowwise_kernel(const float* src, int lds, int rows, int k,
                                                 uint8_t* dst_fp8, float* dst_scales) {
    int row = int(blockIdx.x);
    if (row >= rows) return;
    const float* in = src + size_t(row) * lds;
    uint8_t* out = dst_fp8 + size_t(row) * k;
    zf_pdl_wait();
    float local_max = 0.0f;
    if ((k & 3) == 0 && (lds & 3) == 0 && ((reinterpret_cast<uintptr_t>(in) & 15u) == 0)) {
        const float4* in4 = reinterpret_cast<const float4*>(in);
        int k4 = k >> 2;
        for (int c = threadIdx.x; c < k4; c += FP8_THREADS) {
            float4 v = in4[c];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        float amax = block_max(local_max);
        float scale = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
        float inv = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
        if (threadIdx.x == 0) dst_scales[row] = scale;
        uint32_t* out4 = reinterpret_cast<uint32_t*>(out);
        for (int c = threadIdx.x; c < k4; c += FP8_THREADS) {
            float4 v = in4[c];
            uint32_t b0 = uint8_t(__nv_cvt_float_to_fp8(v.x * inv, __NV_SATFINITE, __NV_E4M3));
            uint32_t b1 = uint8_t(__nv_cvt_float_to_fp8(v.y * inv, __NV_SATFINITE, __NV_E4M3));
            uint32_t b2 = uint8_t(__nv_cvt_float_to_fp8(v.z * inv, __NV_SATFINITE, __NV_E4M3));
            uint32_t b3 = uint8_t(__nv_cvt_float_to_fp8(v.w * inv, __NV_SATFINITE, __NV_E4M3));
            out4[c] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    } else {
        for (int c = threadIdx.x; c < k; c += FP8_THREADS) {
            local_max = fmaxf(local_max, fabsf(in[c]));
        }
        float amax = block_max(local_max);
        float scale = (amax > 1e-12f) ? (amax / 448.0f) : 0.0f;
        float inv = (amax > 1e-12f) ? (448.0f / amax) : 0.0f;
        if (threadIdx.x == 0) dst_scales[row] = scale;
        for (int c = threadIdx.x; c < k; c += FP8_THREADS) {
            out[c] = uint8_t(__nv_cvt_float_to_fp8(in[c] * inv, __NV_SATFINITE, __NV_E4M3));
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

static __global__ void scale_outer_f32_vec4_kernel(float* y, int ldy4, int m, int n4,
                                                   const float* row_scales, const float4* col_scales4) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(m) * n4;
    if (idx >= total) return;
    int r = int(idx / n4);
    int c4 = int(idx % n4);
    float rs = row_scales[r];
    float4 cs = col_scales4[c4];
    float4* yp = reinterpret_cast<float4*>(y) + size_t(r) * ldy4 + c4;
    zf_pdl_wait();
    float4 v = *yp;
    v.x *= rs * cs.x;
    v.y *= rs * cs.y;
    v.z *= rs * cs.z;
    v.w *= rs * cs.w;
    *yp = v;
    zf_pdl_trigger();
}

static __global__ void scale_outer_f32_kernel(float* y, int ldy, int m, int n,
                                              const float* row_scales, const float* col_scales) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(m) * n;
    if (idx >= total) return;
    int r = int(idx / n);
    int c = int(idx % n);
    y[size_t(r) * ldy + c] *= row_scales[r] * col_scales[c];
}

// Fallback FP8 GEMV if a non-aligned shape ever misses cublasLt heuristics.
static __global__ void fp8_gemv_fallback_kernel(const float* x, int ldx, const uint8_t* w_data,
                                                const float* w_scales, int n, int k, float* y, int ldy, int m) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = int(blockIdx.x) * (FP8_THREADS / 32) + warp;
    if (row >= n) return;
    const uint8_t* wr = w_data + size_t(row) * k;
    float ws = w_scales[row];
    for (int r = 0; r < m; ++r) {
        const float* xr = x + size_t(r) * ldx;
        float acc = 0.0f;
        for (int c = lane; c < k; c += 32) {
            float wv = __half2float(__nv_cvt_fp8_to_halfraw(wr[c], __NV_E4M3));
            acc = fmaf(wv, xr[c], acc);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(FULL_MASK, acc, d);
        if (lane == 0) y[size_t(r) * ldy + row] = acc * ws;
    }
}

struct ShapeKey {
    int m, n, k, ldy;
    bool operator==(const ShapeKey& o) const { return m == o.m && n == o.n && k == o.k && ldy == o.ldy; }
};

// Mission #49 P0: Deterministic 64-bit SplitMix64 mixer for lock-free open-addressed algo cache.
static inline uint64_t shape_key_hash_u64(int m, int n, int k, int ldy) {
    uint64_t h = (uint64_t(uint32_t(m)) << 32) | uint64_t(uint32_t(n));
    h ^= (uint64_t(uint32_t(k)) << 19) ^ (uint64_t(uint32_t(ldy)) * 0x9e3779b97f4a7c15ull);
    h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ull;
    h = (h ^ (h >> 27)) * 0x94d049bb133111ebull;
    return h ^ (h >> 31);
}

struct ShapeKeyHash {
    size_t operator()(const ShapeKey& s) const {
        return size_t(shape_key_hash_u64(s.m, s.n, s.k, s.ldy));
    }
};

constexpr uint32_t ZF_ALGO_FAST_CAP = 2048u;
constexpr uint32_t ZF_ALGO_FAST_MASK = ZF_ALGO_FAST_CAP - 1u;
constexpr uint32_t ZF_ALGO_FAST_MAX_PROBE = 16u;

// Lock-free open-addressed host table (0 B GPU VRAM, ~180 KiB host RAM per table).
// Readers perform wait-free acquire loads; writers hold `ctx->mu` and publish with release stores.
struct AlgoFastSlot {
    std::atomic<uint8_t> state{0}; // 0 = empty, 1 = writing, 2 = valid algo, 3 = unsupported
    ShapeKey key{0, 0, 0, 0};
    cublasLtMatmulAlgo_t algo{};
};

struct AlgoFastTable {
    AlgoFastSlot slots[ZF_ALGO_FAST_CAP];

    // Returns: 1 = hit (valid algo), -1 = hit (unsupported), 0 = miss (caller falls back to mutex map).
    int lookup_at(uint32_t start, const ShapeKey& key, cublasLtMatmulAlgo_t* out_algo) const {
        for (uint32_t p = 0; p < ZF_ALGO_FAST_MAX_PROBE; ++p) {
            const AlgoFastSlot& s = slots[(start + p) & ZF_ALGO_FAST_MASK];
            const uint8_t st = s.state.load(std::memory_order_acquire);
            if (st == 0u) return 0;
            if (st == 2u) {
                if (s.key == key) {
                    if (out_algo) *out_algo = s.algo;
                    return 1;
                }
            } else if (st == 3u) {
                if (s.key == key) return -1;
            } else {
                // Slot currently being published by a concurrent writer; let mutex path resolve cleanly.
                return 0;
            }
        }
        return 0;
    }

    int lookup(const ShapeKey& key, cublasLtMatmulAlgo_t* out_algo) const {
        const uint32_t start = uint32_t(shape_key_hash_u64(key.m, key.n, key.k, key.ldy)) & ZF_ALGO_FAST_MASK;
        return lookup_at(start, key, out_algo);
    }

    // Must be called under `ctx->mu` (single writer). Returns true if inserted or already present.
    bool insert_at_locked(uint32_t start, const ShapeKey& key, const cublasLtMatmulAlgo_t& algo, bool unsupported) {
        for (uint32_t p = 0; p < ZF_ALGO_FAST_MAX_PROBE; ++p) {
            AlgoFastSlot& s = slots[(start + p) & ZF_ALGO_FAST_MASK];
            const uint8_t st = s.state.load(std::memory_order_relaxed);
            if (st == 0u) {
                s.state.store(1u, std::memory_order_relaxed);
                s.key = key;
                s.algo = algo;
                s.state.store(unsupported ? 3u : 2u, std::memory_order_release);
                return true;
            }
            if ((st == 2u || st == 3u) && s.key == key) {
                return true;
            }
        }
        return false;
    }

    bool insert_locked(const ShapeKey& key, const cublasLtMatmulAlgo_t& algo, bool unsupported) {
        const uint32_t start = uint32_t(shape_key_hash_u64(key.m, key.n, key.k, key.ldy)) & ZF_ALGO_FAST_MASK;
        return insert_at_locked(start, key, algo, unsupported);
    }
};

constexpr float NVFP4_X_GLOBAL = 0.25f;

static __host__ __device__ __forceinline__ size_t nvfp4_sf_bytes_impl(int rows, int k) {
    int r_tiles = (rows + 127) >> 7;
    int kb_tiles = ((k >> 4) + 3) >> 2;
    return size_t(r_tiles) * size_t(kb_tiles) * 512;
}

static __device__ __forceinline__ size_t nvfp4_sf_swizzle_offset(int r, int kb, int kb_tiles) {
    int r_tile = r >> 7;
    int kb_tile = kb >> 2;
    int r_in = r & 127;
    int r_outer = r_in >> 5;
    int r_inner = r_in & 31;
    int kb_in = kb & 3;
    return (size_t(r_tile) * kb_tiles + kb_tile) * 512 + size_t(r_inner) * 16 + size_t(r_outer) * 4 + kb_in;
}

static __global__ void nvfp4_bf16_amax_kernel(const uint16_t* src, size_t n_elems, unsigned int* d_amax_u32) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = size_t(gridDim.x) * blockDim.x;
    float lmax = 0.0f;
    for (size_t i = idx; i < n_elems; i += stride) {
        float v = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(src + i));
        lmax = fmaxf(lmax, fabsf(v));
    }
    float bmax = block_max(lmax);
    if (threadIdx.x == 0 && bmax > 0.0f) {
        atomicMax(d_amax_u32, __float_as_uint(bmax));
    }
}

static __global__ void nvfp4_finalize_alpha_kernel(uint8_t* tail_ptr) {
    float* f = reinterpret_cast<float*>(tail_ptr);
    float amax = __uint_as_float(*reinterpret_cast<const unsigned int*>(tail_ptr));
    float w_global = (amax > 1e-12f) ? (amax / (6.0f * 448.0f)) : 1.0f;
    f[0] = w_global * NVFP4_X_GLOBAL; // d_alpha for cublasLt CUBLASLT_POINTER_MODE_DEVICE
    f[1] = w_global;
}

static __global__ void nvfp4_quantize_bf16_kernel(const uint16_t* src, int rows, int k,
                                                  uint8_t* dst_fp4, uint8_t* dst_scales, size_t sf_bytes) {
    int n_kb = k >> 4;
    size_t blk = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(rows) * size_t(n_kb);
    if (blk >= total) return;
    int r = int(blk / n_kb);
    int kb = int(blk % n_kb);
    float w_global = reinterpret_cast<const float*>(dst_scales + sf_bytes)[1];
    float inv_g = 1.0f / (6.0f * w_global);

    const uint16_t* in = src + size_t(r) * k + kb * 16;
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(in + i));
        bmax = fmaxf(bmax, fabsf(vals[i]));
    }
    __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(bmax * inv_g, __NV_SATFINITE, __NV_E4M3);
    float s_real = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3)) * w_global;
    float inv_s = (s_real > 1e-12f) ? (1.0f / s_real) : 0.0f;

    int kb_tiles = (n_kb + 3) >> 2;
    dst_scales[nvfp4_sf_swizzle_offset(r, kb, kb_tiles)] = uint8_t(s_u8);

    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = uint8_t(__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * i] * inv_s, vals[2 * i + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        w0 |= uint32_t(b) << (i * 8);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = uint8_t(__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * i] * inv_s, vals[8 + 2 * i + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        w1 |= uint32_t(b) << (i * 8);
    }
    reinterpret_cast<uint2*>(dst_fp4 + size_t(r) * (k >> 1) + kb * 8)[0] = make_uint2(w0, w1);
}

static __device__ __forceinline__ void store_bf16_16(uint16_t* dst_bf16, size_t elem_off,
                                                     float4 v0, float4 v1, float4 v2, float4 v3) {
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v0.x, v0.y));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v0.z, v0.w));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(v1.x, v1.y));
    const __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(v1.z, v1.w));
    const __nv_bfloat162 b4 = __float22bfloat162_rn(make_float2(v2.x, v2.y));
    const __nv_bfloat162 b5 = __float22bfloat162_rn(make_float2(v2.z, v2.w));
    const __nv_bfloat162 b6 = __float22bfloat162_rn(make_float2(v3.x, v3.y));
    const __nv_bfloat162 b7 = __float22bfloat162_rn(make_float2(v3.z, v3.w));
    uint4* out4 = reinterpret_cast<uint4*>(dst_bf16 + elem_off);
    out4[0] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&b0),
        *reinterpret_cast<const uint32_t*>(&b1),
        *reinterpret_cast<const uint32_t*>(&b2),
        *reinterpret_cast<const uint32_t*>(&b3));
    out4[1] = make_uint4(
        *reinterpret_cast<const uint32_t*>(&b4),
        *reinterpret_cast<const uint32_t*>(&b5),
        *reinterpret_cast<const uint32_t*>(&b6),
        *reinterpret_cast<const uint32_t*>(&b7));
}

// Single-pass PDL-enabled dynamic F32 -> NVFP4 (E2M1 + swizzled VEC16_UE4M3) activation quantizer.
// Mission #49 P1: `EmitBf16=true` also emits BF16 for prefill DoRA (`m > 32`), keeping `EmitBf16=false`
// 100% identical for decode/`T == 1`.
template <bool EmitBf16>
static __global__ void f32_to_nvfp4_kernel(const float* src, int lds, int rows, int k,
                                           uint8_t* dst_fp4, uint8_t* dst_sf, uint16_t* dst_bf16) {
    int n_kb = k >> 4;
    size_t blk = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(rows) * size_t(n_kb);
    if (blk >= total) return;
    int r = int(blk / n_kb);
    int kb = int(blk % n_kb);
    const float* in = src + size_t(r) * lds + kb * 16;
    zf_pdl_wait();

    float4 v0, v1, v2, v3;
    if (((reinterpret_cast<uintptr_t>(in) & 15u) == 0)) {
        const float4* in4 = reinterpret_cast<const float4*>(in);
        v0 = in4[0]; v1 = in4[1]; v2 = in4[2]; v3 = in4[3];
    } else {
        v0 = make_float4(in[0], in[1], in[2], in[3]);
        v1 = make_float4(in[4], in[5], in[6], in[7]);
        v2 = make_float4(in[8], in[9], in[10], in[11]);
        v3 = make_float4(in[12], in[13], in[14], in[15]);
    }
    if constexpr (EmitBf16) {
        store_bf16_16(dst_bf16, size_t(r) * size_t(k) + size_t(kb) * 16u, v0, v1, v2, v3);
    }
    float m0 = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    float m1 = fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w)));
    float m2 = fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w)));
    float m3 = fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w)));
    float bmax = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));

    constexpr float INV_6_XG = 1.0f / (6.0f * NVFP4_X_GLOBAL);
    __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(bmax * INV_6_XG, __NV_SATFINITE, __NV_E4M3);
    float s_real = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3)) * NVFP4_X_GLOBAL;
    float inv_s = (s_real > 1e-12f) ? (1.0f / s_real) : 0.0f;

    int kb_tiles = (n_kb + 3) >> 2;
    dst_sf[nvfp4_sf_swizzle_offset(r, kb, kb_tiles)] = uint8_t(s_u8);

    uint32_t b0 = uint8_t(__nv_cvt_float2_to_fp4x2(make_float2(v0.x * inv_s, v0.y * inv_s), __NV_E2M1, cudaRoundNearest));
    uint32_t b1 = uint8_t(__nv_cvt_float2_to_fp4x2(make_float2(v0.z * inv_s, v0.w * inv_s), __NV_E2M1, cudaRoundNearest));
    uint32_t b2 = uint8_t(__nv_cvt_float2_to_fp4x2(make_float2(v1.x * inv_s, v1.y * inv_s), __NV_E2M1, cudaRoundNearest));
    uint32_t b3 = uint8_t(__nv_cvt_float2_to_fp4x2(make_float2(v1.z * inv_s, v1.w * inv_s), __NV_E2M1, cudaRoundNearest));
    uint32_t b4 = uint8_t(__nv_cvt_float2_to_fp4x2(make_float2(v2.x * inv_s, v2.y * inv_s), __NV_E2M1, cudaRoundNearest));
    uint32_t b5 = uint8_t(__nv_cvt_float2_to_fp4x2(make_float2(v2.z * inv_s, v2.w * inv_s), __NV_E2M1, cudaRoundNearest));
    uint32_t b6 = uint8_t(__nv_cvt_float2_to_fp4x2(make_float2(v3.x * inv_s, v3.y * inv_s), __NV_E2M1, cudaRoundNearest));
    uint32_t b7 = uint8_t(__nv_cvt_float2_to_fp4x2(make_float2(v3.z * inv_s, v3.w * inv_s), __NV_E2M1, cudaRoundNearest));
    uint32_t w0 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    uint32_t w1 = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
    reinterpret_cast<uint2*>(dst_fp4 + size_t(r) * (k >> 1) + kb * 8)[0] = make_uint2(w0, w1);
    zf_pdl_trigger();
}

static __device__ __forceinline__ float fp8_nvfp4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float fp8_nvfp4_silu(float x) {
    return x * fp8_nvfp4_sigmoid(x);
}

static __device__ __forceinline__ float fp8_nvfp4_warp_sum_all(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(FULL_MASK, v, off);
    }
    return v;
}

static __device__ __forceinline__ void nvfp4_quant_16_store(const float v[16], int r, int kb, int k,
                                                            uint8_t* dst_fp4, uint8_t* dst_sf) {
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    constexpr float INV_6_XG = 1.0f / (6.0f * NVFP4_X_GLOBAL);
    __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(bmax * INV_6_XG, __NV_SATFINITE, __NV_E4M3);
    float s_real = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3)) * NVFP4_X_GLOBAL;
    float inv_s = (s_real > 1e-12f) ? (1.0f / s_real) : 0.0f;
    int kb_tiles = ((k >> 4) + 3) >> 2;
    dst_sf[nvfp4_sf_swizzle_offset(r, kb, kb_tiles)] = uint8_t(s_u8);
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = uint8_t(__nv_cvt_float2_to_fp4x2(
            make_float2(v[2 * i] * inv_s, v[2 * i + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        w0 |= uint32_t(b) << (i * 8);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = uint8_t(__nv_cvt_float2_to_fp4x2(
            make_float2(v[8 + 2 * i] * inv_s, v[8 + 2 * i + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        w1 |= uint32_t(b) << (i * 8);
    }
    reinterpret_cast<uint2*>(dst_fp4 + size_t(r) * (k >> 1) + kb * 8)[0] = make_uint2(w0, w1);
}

// Row-wise FP8 E4M3 (data + float[rows] row scales) -> Blackwell NVFP4 (E2M1 + swizzled VEC16_UE4M3 + d_alpha tail).
static __global__ void nvfp4_fp8_amax_kernel(const uint8_t* src_fp8, const float* src_scales,
                                             int rows, int k, unsigned int* d_amax_u32) {
    float lmax = 0.0f;
    for (int r = int(blockIdx.x); r < rows; r += int(gridDim.x)) {
        const float rs = fabsf(src_scales[r]);
        if (rs == 0.0f) continue;
        const uint8_t* row_ptr = src_fp8 + size_t(r) * size_t(k);
        float row_raw_max = 0.0f;
        for (int c = int(threadIdx.x); c < k; c += FP8_THREADS) {
            float v = __half2float(__nv_cvt_fp8_to_halfraw(row_ptr[c], __NV_E4M3));
            row_raw_max = fmaxf(row_raw_max, fabsf(v));
        }
        lmax = fmaxf(lmax, row_raw_max * rs);
    }
    float bmax = block_max(lmax);
    if (threadIdx.x == 0 && bmax > 0.0f) {
        atomicMax(d_amax_u32, __float_as_uint(bmax));
    }
}

static __global__ void nvfp4_quantize_fp8_kernel(const uint8_t* src_fp8, const float* src_scales,
                                                 int rows, int k, uint8_t* dst_fp4,
                                                 uint8_t* dst_scales, size_t sf_bytes) {
    int n_kb = k >> 4;
    size_t blk = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(rows) * size_t(n_kb);
    if (blk >= total) return;
    int r = int(blk / n_kb);
    int kb = int(blk % n_kb);
    float w_global = reinterpret_cast<const float*>(dst_scales + sf_bytes)[1];
    float inv_g = 1.0f / (6.0f * w_global);
    float rs = src_scales[r];

    const uint8_t* in = src_fp8 + size_t(r) * size_t(k) + size_t(kb) * 16;
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = __half2float(__nv_cvt_fp8_to_halfraw(in[i], __NV_E4M3)) * rs;
        bmax = fmaxf(bmax, fabsf(vals[i]));
    }
    __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(bmax * inv_g, __NV_SATFINITE, __NV_E4M3);
    float s_real = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3)) * w_global;
    float inv_s = (s_real > 1e-12f) ? (1.0f / s_real) : 0.0f;

    int kb_tiles = (n_kb + 3) >> 2;
    dst_scales[nvfp4_sf_swizzle_offset(r, kb, kb_tiles)] = uint8_t(s_u8);

    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = uint8_t(__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * i] * inv_s, vals[2 * i + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        w0 |= uint32_t(b) << (i * 8);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint8_t b = uint8_t(__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * i] * inv_s, vals[8 + 2 * i + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        w1 |= uint32_t(b) << (i * 8);
    }
    reinterpret_cast<uint2*>(dst_fp4 + size_t(r) * (k >> 1) + kb * 8)[0] = make_uint2(w0, w1);
}

// Fused SiLU(a) * b -> optional FP32 y_opt + direct NVFP4 (E2M1 + swizzled VEC16_UE4M3) with PDL.
// Mission #49 P1: `EmitBf16=true` also emits BF16 for prefill DoRA (`m > 32`), skipping `y_opt` HBM traffic.
template <bool EmitBf16>
static __global__ void silu_mul_to_nvfp4_kernel(const float* a, int lda, const float* b, int ldb,
                                                int rows, int n, float* y_opt, int ldy,
                                                uint8_t* dst_fp4, uint8_t* dst_sf, uint16_t* dst_bf16) {
    int n_kb = n >> 4;
    size_t blk = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(rows) * size_t(n_kb);
    if (blk >= total) return;
    int r = int(blk / n_kb);
    int kb = int(blk % n_kb);
    const float* pa = a + size_t(r) * lda + kb * 16;
    const float* pb = b + size_t(r) * ldb + kb * 16;
    zf_pdl_wait();

    float v[16];
    if (((reinterpret_cast<uintptr_t>(pa) & 15u) == 0) && ((reinterpret_cast<uintptr_t>(pb) & 15u) == 0)) {
        const float4* a4 = reinterpret_cast<const float4*>(pa);
        const float4* b4 = reinterpret_cast<const float4*>(pb);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 av = a4[i], bv = b4[i];
            v[4 * i + 0] = fp8_nvfp4_silu(av.x) * bv.x;
            v[4 * i + 1] = fp8_nvfp4_silu(av.y) * bv.y;
            v[4 * i + 2] = fp8_nvfp4_silu(av.z) * bv.z;
            v[4 * i + 3] = fp8_nvfp4_silu(av.w) * bv.w;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = fp8_nvfp4_silu(pa[i]) * pb[i];
        }
    }
    if constexpr (EmitBf16) {
        store_bf16_16(
            dst_bf16,
            size_t(r) * size_t(n) + size_t(kb) * 16u,
            make_float4(v[0], v[1], v[2], v[3]),
            make_float4(v[4], v[5], v[6], v[7]),
            make_float4(v[8], v[9], v[10], v[11]),
            make_float4(v[12], v[13], v[14], v[15]));
    }
    if (y_opt) {
        float* py = y_opt + size_t(r) * ldy + kb * 16;
        if (((reinterpret_cast<uintptr_t>(py) & 15u) == 0)) {
            float4* y4 = reinterpret_cast<float4*>(py);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                y4[i] = make_float4(v[4 * i + 0], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) py[i] = v[i];
        }
    }
    nvfp4_quant_16_store(v, r, kb, n, dst_fp4, dst_sf);
    zf_pdl_trigger();
}

// Fused GDN gated RMSNorm (dv == 128) -> direct NVFP4 (4 consecutive lanes = 16-elem block, 0 smem).
// Mission #49 P1: `EmitBf16=true` also emits BF16 directly from registers for prefill DoRA (`m > 32`).
template <bool EmitBf16>
static __global__ void gdn_gated_norm128_nvfp4_kernel(float4* o, const float4* z, int ldz4,
                                                      const float4* w, int T, int Hv, float eps,
                                                      int write_f32, uint8_t* dst_fp4, uint8_t* dst_sf,
                                                      uint16_t* dst_bf16) {
    const size_t row = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const bool active = row < size_t(T) * size_t(Hv);
    const float4 gamma = active ? w[lane] : make_float4(0, 0, 0, 0);
    const float4 gate = active ? z[(row / Hv) * ldz4 + (row % Hv) * 32 + lane] : make_float4(0, 0, 0, 0);
    zf_pdl_wait();
    if (active) {
        float4* dst = o + row * 32 + lane;
        const float4 x = *dst;
        float sum = fmaf(x.x, x.x, 0.0f);
        sum = fmaf(x.y, x.y, sum);
        sum = fmaf(x.z, x.z, sum);
        sum = fmaf(x.w, x.w, sum);
        const float inv = rsqrtf(fp8_nvfp4_warp_sum_all(sum) / 128.0f + eps);
        const float4 y = make_float4(x.x * inv * gamma.x * fp8_nvfp4_sigmoid(gate.x),
                                     x.y * inv * gamma.y * fp8_nvfp4_sigmoid(gate.y),
                                     x.z * inv * gamma.z * fp8_nvfp4_sigmoid(gate.z),
                                     x.w * inv * gamma.w * fp8_nvfp4_sigmoid(gate.w));
        if constexpr (EmitBf16) {
            const __nv_bfloat162 b01 = __float22bfloat162_rn(make_float2(y.x, y.y));
            const __nv_bfloat162 b23 = __float22bfloat162_rn(make_float2(y.z, y.w));
            uint2 b2;
            b2.x = *reinterpret_cast<const uint32_t*>(&b01);
            b2.y = *reinterpret_cast<const uint32_t*>(&b23);
            reinterpret_cast<uint2*>(dst_bf16)[row * 32 + lane] = b2;
        }
        if (write_f32) *dst = y;
        float bmax = fmaxf(fmaxf(fabsf(y.x), fabsf(y.y)), fmaxf(fabsf(y.z), fabsf(y.w)));
        bmax = fmaxf(bmax, __shfl_xor_sync(FULL_MASK, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(FULL_MASK, bmax, 2));
        constexpr float INV_6_XG = 1.0f / (6.0f * NVFP4_X_GLOBAL);
        __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(bmax * INV_6_XG, __NV_SATFINITE, __NV_E4M3);
        float s_real = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3)) * NVFP4_X_GLOBAL;
        float inv_s = (s_real > 1e-12f) ? (1.0f / s_real) : 0.0f;
        int t_idx = int(row / Hv);
        int h_idx = int(row % Hv);
        int kb = h_idx * 8 + (lane >> 2);
        int kb_tiles = ((Hv * 8) + 3) >> 2;
        if ((lane & 3) == 0) {
            dst_sf[nvfp4_sf_swizzle_offset(t_idx, kb, kb_tiles)] = uint8_t(s_u8);
        }
        uint8_t b0 = uint8_t(__nv_cvt_float2_to_fp4x2(make_float2(y.x * inv_s, y.y * inv_s), __NV_E2M1, cudaRoundNearest));
        uint8_t b1 = uint8_t(__nv_cvt_float2_to_fp4x2(make_float2(y.z * inv_s, y.w * inv_s), __NV_E2M1, cudaRoundNearest));
        reinterpret_cast<uint16_t*>(dst_fp4)[row * 32 + lane] = uint16_t(b0) | (uint16_t(b1) << 8);
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Fused HC up+mix (`hc == 4, D % 64 == 0`) -> FP32 `mixed`, optional `mixed_bf16`, and direct NVFP4.
static __global__ void hc_up_mix_t_hc4_nvfp4_kernel(const float* xn, const float* lo, int ld_lo,
                                                    const uint16_t* w_up_t, int T, int D, int r,
                                                    float* mixed, uint16_t* mixed_bf16,
                                                    uint8_t* dst_fp4, uint8_t* dst_sf) {
    __shared__ float slo[4 * 64];
    __shared__ float sm[4][4][32];
    const int tid = threadIdx.x;
    const int c = tid >> 5;
    const int lane = tid & 31;
    const int d = int(blockIdx.x) * 32 + lane;
    const int t0 = int(blockIdx.y) * 4;
    const int t_cnt = min(4, T - t0);
    zf_pdl_wait();
    for (int i = tid; i < t_cnt * r; i += 128) {
        int ti = i / r;
        int k = i % r;
        slo[i] = fp8_nvfp4_silu(lo[size_t(t0 + ti) * ld_lo + k] * 0.25f);
    }
    __syncthreads();
    if (d < D) {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        const uint16_t* wp = w_up_t + size_t(c) * D + d;
        const size_t stride_k = size_t(4) * D;
        for (int k = 0; k < r; ++k) {
            float wv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(wp + size_t(k) * stride_k));
            g0 = fmaf(slo[k], wv, g0);
            if (t_cnt > 1) g1 = fmaf(slo[r + k], wv, g1);
            if (t_cnt > 2) g2 = fmaf(slo[2 * r + k], wv, g2);
            if (t_cnt > 3) g3 = fmaf(slo[3 * r + k], wv, g3);
        }
        sm[0][c][lane] = xn[(size_t(t0) * 4 + c) * D + d] * fp8_nvfp4_sigmoid(g0);
        if (t_cnt > 1) sm[1][c][lane] = xn[(size_t(t0 + 1) * 4 + c) * D + d] * fp8_nvfp4_sigmoid(g1);
        if (t_cnt > 2) sm[2][c][lane] = xn[(size_t(t0 + 2) * 4 + c) * D + d] * fp8_nvfp4_sigmoid(g2);
        if (t_cnt > 3) sm[3][c][lane] = xn[(size_t(t0 + 3) * 4 + c) * D + d] * fp8_nvfp4_sigmoid(g3);
    }
    __syncthreads();
    if (c < t_cnt) {
        float val = (sm[c][0][lane] + sm[c][1][lane] + sm[c][2][lane] + sm[c][3][lane]) * 0.25f;
        size_t out_idx = size_t(t0 + c) * D + d;
        mixed[out_idx] = val;
        if (mixed_bf16) mixed_bf16[out_idx] = __bfloat16_as_ushort(__float2bfloat16(val));
        if (dst_fp4 && dst_sf) {
            float bmax = fabsf(val);
            bmax = fmaxf(bmax, __shfl_xor_sync(FULL_MASK, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(FULL_MASK, bmax, 2));
            bmax = fmaxf(bmax, __shfl_xor_sync(FULL_MASK, bmax, 4));
            bmax = fmaxf(bmax, __shfl_xor_sync(FULL_MASK, bmax, 8));
            constexpr float INV_6_XG = 1.0f / (6.0f * NVFP4_X_GLOBAL);
            __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(bmax * INV_6_XG, __NV_SATFINITE, __NV_E4M3);
            float s_real = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3)) * NVFP4_X_GLOBAL;
            float inv_s = (s_real > 1e-12f) ? (1.0f / s_real) : 0.0f;
            int kb = int(blockIdx.x) * 2 + (lane >> 4);
            int kb_tiles = ((D >> 4) + 3) >> 2;
            if ((lane & 15) == 0) {
                dst_sf[nvfp4_sf_swizzle_offset(t0 + c, kb, kb_tiles)] = uint8_t(s_u8);
            }
            float val_next = __shfl_down_sync(FULL_MASK, val, 1);
            uint32_t b0 = uint8_t(__nv_cvt_float2_to_fp4x2(
                make_float2(val * inv_s, val_next * inv_s), __NV_E2M1, cudaRoundNearest));
            uint32_t b1 = __shfl_down_sync(FULL_MASK, b0, 2);
            uint32_t b2 = __shfl_down_sync(FULL_MASK, b0, 4);
            uint32_t b3 = __shfl_down_sync(FULL_MASK, b0, 6);
            if ((lane & 7) == 0) {
                reinterpret_cast<uint32_t*>(dst_fp4 + size_t(t0 + c) * (D >> 1))[d >> 3] =
                    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Single-pass RMSNorm + direct NVFP4 quantize for `dim % 512 == 0 && dim <= 4096` (1 thread = 16-elem block).
static __global__ void rmsnorm_to_nvfp4_kernel(const float* x, int ldx, const float* w, float w_off,
                                               int dim, float eps, float* y_opt, int ldy,
                                               uint8_t* dst_fp4, uint8_t* dst_sf) {
    __shared__ float sm[8];
    const int r = int(blockIdx.x);
    const int kb = int(threadIdx.x);
    const int warp = kb >> 5;
    const int lane = kb & 31;
    const int n_warps = int(blockDim.x) >> 5;
    const float* px = x + size_t(r) * ldx + kb * 16;
    const float* pw = w + kb * 16;
    zf_pdl_wait();
    float v[16];
    float sum = 0.0f;
    if (((reinterpret_cast<uintptr_t>(px) & 15u) == 0)) {
        const float4* x4 = reinterpret_cast<const float4*>(px);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 a = x4[i];
            v[4 * i + 0] = a.x; v[4 * i + 1] = a.y; v[4 * i + 2] = a.z; v[4 * i + 3] = a.w;
            sum = fmaf(a.x, a.x, sum);
            sum = fmaf(a.y, a.y, sum);
            sum = fmaf(a.z, a.z, sum);
            sum = fmaf(a.w, a.w, sum);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = px[i];
            sum = fmaf(v[i], v[i], sum);
        }
    }
    sum = fp8_nvfp4_warp_sum_all(sum);
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < n_warps) tot += sm[i];
    }
    const float inv_rms = rsqrtf(tot / float(dim) + eps);
    if (((reinterpret_cast<uintptr_t>(pw) & 15u) == 0)) {
        const float4* w4 = reinterpret_cast<const float4*>(pw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 ww = w4[i];
            v[4 * i + 0] *= inv_rms * (ww.x + w_off);
            v[4 * i + 1] *= inv_rms * (ww.y + w_off);
            v[4 * i + 2] *= inv_rms * (ww.z + w_off);
            v[4 * i + 3] *= inv_rms * (ww.w + w_off);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] *= inv_rms * (pw[i] + w_off);
        }
    }
    if (y_opt) {
        float* py = y_opt + size_t(r) * ldy + kb * 16;
        if (((reinterpret_cast<uintptr_t>(py) & 15u) == 0)) {
            float4* y4 = reinterpret_cast<float4*>(py);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                y4[i] = make_float4(v[4 * i + 0], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) py[i] = v[i];
        }
    }
    nvfp4_quant_16_store(v, r, kb, dim, dst_fp4, dst_sf);
    __syncthreads();
    zf_pdl_trigger();
}

struct ZfFp8Blas {
    cublasLtHandle_t lt = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 32 * 1024 * 1024;
    float* d_one = nullptr;
    float* d_zero = nullptr;
    AlgoFastTable fp8_fast;
    AlgoFastTable fp4_fast;
    std::mutex mu;
    std::unordered_map<ShapeKey, cublasLtMatmulAlgo_t, ShapeKeyHash> algos;
    std::unordered_map<ShapeKey, bool, ShapeKeyHash> unsupported;
    std::unordered_map<ShapeKey, cublasLtMatmulAlgo_t, ShapeKeyHash> fp4_algos;
    std::unordered_map<ShapeKey, bool, ShapeKeyHash> fp4_unsupported;
};

static cublasLtMatmulDesc_t make_fp8_desc(const float* d_one) {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    const void* sptr = d_one;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sptr, sizeof(sptr));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sptr, sizeof(sptr));
    return desc;
}

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
static cublasLtMatmulDesc_t make_nvfp4_desc(const void* a_sf, const void* b_sf) {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm));
    int32_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf, sizeof(a_sf));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf, sizeof(b_sf));
    return desc;
}
#endif
} // namespace

extern "C" {

void* zf_fp8_blas_create(void) {
    auto* ctx = new ZfFp8Blas();
    if (cublasLtCreate(&ctx->lt) != CUBLAS_STATUS_SUCCESS) {
        delete ctx;
        return nullptr;
    }
    if (cudaMalloc(&ctx->ws, ctx->ws_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_one, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_zero, sizeof(float)) != cudaSuccess) {
        if (ctx->d_zero) cudaFree(ctx->d_zero);
        if (ctx->d_one) cudaFree(ctx->d_one);
        if (ctx->ws) cudaFree(ctx->ws);
        cublasLtDestroy(ctx->lt);
        delete ctx;
        return nullptr;
    }
    float one = 1.0f, zero = 0.0f;
    cudaMemcpy(ctx->d_one, &one, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_zero, &zero, sizeof(float), cudaMemcpyHostToDevice);
    return ctx;
}

void zf_fp8_blas_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<ZfFp8Blas*>(handle);
    if (ctx->d_zero) cudaFree(ctx->d_zero);
    if (ctx->d_one) cudaFree(ctx->d_one);
    if (ctx->ws) cudaFree(ctx->ws);
    if (ctx->lt) cublasLtDestroy(ctx->lt);
    delete ctx;
}

// Offline one-time autotuning at Engine::load (never runs during inference or CUDA graph capture,
// zero workspace races, probes up to 32 Blackwell FP8 kernels for every common decode M).
static int fp8_prewarm_algos_impl(ZfFp8Blas* ctx, const void* dA, int n, int k,
                                  const int32_t* ms, int n_ms, cudaStream_t stream) {
    int max_m = 0;
    for (int i = 0; i < n_ms; ++i) if (ms[i] > max_m) max_m = ms[i];
    if (max_m <= 0) return cudaSuccess;

    void *dB = nullptr, *dC = nullptr;
    if (cudaMalloc(&dB, size_t(max_m) * k) != cudaSuccess ||
        cudaMalloc(&dC, size_t(max_m) * n * sizeof(float)) != cudaSuccess) {
        if (dC) cudaFree(dC);
        if (dB) cudaFree(dB);
        return cudaGetLastError();
    }
    cudaMemsetAsync(dB, 0x38, size_t(max_m) * k, stream);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cublasLtMatmulDesc_t desc = make_fp8_desc(ctx->d_one);
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, k, n, k);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx->ws_bytes, sizeof(ctx->ws_bytes));

    float alpha = 1.0f, beta = 0.0f;
    for (int mi = 0; mi < n_ms; ++mi) {
        int m = ms[mi];
        if (m <= 0) continue;
        ShapeKey key{m, n, k, n};
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            if (ctx->algos.find(key) != ctx->algos.end()) continue;
        }
        cublasLtMatrixLayout_t lB = nullptr, lC = nullptr;
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, k, m, k);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, n, m, n);
        // Probe up to 32 candidates (matching NVFP4 prewarm): small-M FP8 lm_head GEMMs
        // (M=2..8) often have faster split-K / CTA tiles past heuristic rank 6 on sm_120a.
        cublasLtMatmulHeuristicResult_t heur[32];
        int nret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(ctx->lt, desc, lA, lB, lC, lC, pref, 32, heur, &nret);
        if (st == CUBLAS_STATUS_SUCCESS && nret > 0) {
            cublasLtMatmulAlgo_t best = heur[0].algo;
            float best_ms = 1e9f;
            for (int a = 0; a < nret; ++a) {
                if (cublasLtMatmul(ctx->lt, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC,
                                   &heur[a].algo, ctx->ws, ctx->ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                cudaEventRecord(ev0, stream);
                for (int r = 0; r < 6; ++r) {
                    cublasLtMatmul(ctx->lt, desc, &alpha, dA, lA, dB, lB, &beta, dC, lC, dC, lC,
                                   &heur[a].algo, ctx->ws, ctx->ws_bytes, stream);
                }
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float cur = 1e9f;
                cudaEventElapsedTime(&cur, ev0, ev1);
                if (cur < best_ms) {
                    best_ms = cur;
                    best = heur[a].algo;
                }
            }
            std::lock_guard<std::mutex> lk(ctx->mu);
            ctx->algos[key] = best;
            ctx->fp8_fast.insert_locked(key, best, false);
        }
        cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatrixLayoutDestroy(lC);
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatmulDescDestroy(desc);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev0);
    cudaStreamSynchronize(stream);
    cudaFree(dC);
    cudaFree(dB);
    return cudaGetLastError();
}

// Mission #49 P0: Zero-VRAM, zero-launch CPU heuristic prewarm for prefill chunk sizes
// (`m = 64, 128, 256, 512`). Populates both the lock-free `fp8_fast` table and `ctx->algos`
// without allocating GPU scratch or running benchmark kernels (< 1 ms total startup).
int zf_fp8_prewarm_heuristic(void* handle, int n, int k, int ldy, const int32_t* ms, int n_ms) {
    if (!handle || n <= 0 || k <= 0 || ldy < n || (n & 15) != 0 || (k & 15) != 0 || (ldy & 3) != 0 || !ms || n_ms <= 0) {
        return cudaSuccess;
    }
    auto* ctx = static_cast<ZfFp8Blas*>(handle);
    cublasLtMatmulDesc_t desc = make_fp8_desc(ctx->d_one);
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, k, n, k);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx->ws_bytes, sizeof(ctx->ws_bytes));

    for (int mi = 0; mi < n_ms; ++mi) {
        const int m = ms[mi];
        if (m <= 0) continue;
        const ShapeKey key{m, n, k, ldy};
        if (ctx->fp8_fast.lookup(key, nullptr) != 0) continue;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            if (ctx->algos.find(key) != ctx->algos.end() || ctx->unsupported.find(key) != ctx->unsupported.end()) {
                continue;
            }
        }
        cublasLtMatrixLayout_t lB = nullptr, lC = nullptr;
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, k, m, k);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, n, m, ldy);
        cublasLtMatmulHeuristicResult_t heur{};
        int nret = 0;
        const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(ctx->lt, desc, lA, lB, lC, lC, pref, 1, &heur, &nret);
        cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatrixLayoutDestroy(lC);
        std::lock_guard<std::mutex> lk(ctx->mu);
        if (st == CUBLAS_STATUS_SUCCESS && nret > 0) {
            ctx->algos[key] = heur.algo;
            ctx->fp8_fast.insert_locked(key, heur.algo, false);
        } else {
            ctx->unsupported[key] = true;
            cublasLtMatmulAlgo_t empty{};
            ctx->fp8_fast.insert_locked(key, empty, true);
        }
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatmulDescDestroy(desc);
    return cudaSuccess;
}

int zf_fp8_prewarm_shape(void* handle, int n, int k, const int32_t* ms, int n_ms, cudaStream_t stream) {
    if (!handle || n <= 0 || k <= 0 || (n & 15) != 0 || (k & 15) != 0 || n_ms <= 0) return cudaSuccess;
    auto* ctx = static_cast<ZfFp8Blas*>(handle);
    void* dA = nullptr;
    if (cudaMalloc(&dA, size_t(n) * k) != cudaSuccess) {
        return cudaGetLastError();
    }
    cudaMemsetAsync(dA, 0x38, size_t(n) * k, stream);
    int rc = fp8_prewarm_algos_impl(ctx, dA, n, k, ms, n_ms, stream);
    cudaFree(dA);
    return rc;
}

// Mission #35: Prewarms FP8 cuBLASLt algorithms directly against a live weight's GPU buffer
// (read-only), avoiding a 500+ MiB transient weight malloc for lm_head.
int zf_fp8_prewarm_weight(void* handle, ZfWeight w, const int32_t* ms, int n_ms, cudaStream_t stream) {
    if (!handle || w.qtype != ZF_Q_FP8 || !w.data ||
        w.n <= 0 || w.k <= 0 || (w.n & 15) != 0 || (w.k & 15) != 0 || n_ms <= 0) {
        return cudaSuccess;
    }
    auto* ctx = static_cast<ZfFp8Blas*>(handle);
    return fp8_prewarm_algos_impl(ctx, w.data, w.n, w.k, ms, n_ms, stream);
}

int zf_quantize_bf16_to_fp8_rowwise(const uint16_t* src_bf16, int rows, int k,
                                    uint8_t* dst_fp8, float* dst_scales, cudaStream_t stream) {
    if (rows <= 0 || k <= 0) return cudaSuccess;
    quantize_bf16_to_fp8_rowwise_kernel<<<rows, FP8_THREADS, 0, stream>>>(src_bf16, rows, k, dst_fp8, dst_scales);
    return cudaGetLastError();
}

int zf_fp8_quantize_f32(const float* x, int ldx, int m, int k, uint8_t* x_fp8_buf, float* x_scales_buf, cudaStream_t stream) {
    if (m <= 0 || k <= 0) return cudaSuccess;
    zf_launch_pdl(m, FP8_THREADS, 0, stream, f32_to_fp8_rowwise_kernel, x, ldx, m, k, x_fp8_buf, x_scales_buf);
    return cudaGetLastError();
}

static int fp8_linear_prequant_impl(void* handle, const float* x_f32_fallback, int ldx,
                                    const uint8_t* x_fp8_buf, const float* x_scales_buf,
                                    ZfWeight w, float* y, int ldy, int m,
                                    bool apply_scale, cudaStream_t stream) {
    if (m <= 0 || w.n <= 0 || w.k <= 0) return cudaSuccess;
    auto* ctx = static_cast<ZfFp8Blas*>(handle);
    if (!ctx || (w.n & 15) != 0 || (w.k & 15) != 0 || (ldy & 3) != 0) {
        if (!apply_scale || !x_f32_fallback) return cudaErrorNotSupported;
        int rows_per_blk = FP8_THREADS / 32;
        fp8_gemv_fallback_kernel<<<(w.n + rows_per_blk - 1) / rows_per_blk, FP8_THREADS, 0, stream>>>(
            x_f32_fallback, ldx, static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales), w.n, w.k, y, ldy, m);
        return cudaGetLastError();
    }

    ShapeKey key{m, w.n, w.k, ldy};
    bool has_algo = false;
    bool is_bad = false;
    cublasLtMatmulAlgo_t algo{};
    const int fast_hit = ctx->fp8_fast.lookup(key, &algo);
    if (fast_hit > 0) {
        has_algo = true;
    } else if (fast_hit < 0) {
        is_bad = true;
    } else {
        std::lock_guard<std::mutex> lk(ctx->mu);
        if (ctx->unsupported.find(key) != ctx->unsupported.end()) {
            is_bad = true;
        } else {
            auto it = ctx->algos.find(key);
            if (it != ctx->algos.end()) {
                algo = it->second;
                has_algo = true;
            }
        }
    }
    if (is_bad) {
        if (!apply_scale || !x_f32_fallback) return cudaErrorNotSupported;
        int rows_per_blk = FP8_THREADS / 32;
        fp8_gemv_fallback_kernel<<<(w.n + rows_per_blk - 1) / rows_per_blk, FP8_THREADS, 0, stream>>>(
            x_f32_fallback, ldx, static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales), w.n, w.k, y, ldy, m);
        return cudaGetLastError();
    }

    cublasLtMatmulDesc_t desc = make_fp8_desc(ctx->d_one);
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, w.k, w.n, w.k);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, w.k, m, w.k);
    cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, w.n, m, ldy);

    if (!has_algo) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx->ws_bytes, sizeof(ctx->ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int nret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(ctx->lt, desc, lA, lB, lC, lC, pref, 1, &heur, &nret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || nret == 0) {
            {
                std::lock_guard<std::mutex> lk(ctx->mu);
                ctx->unsupported[key] = true;
                cublasLtMatmulAlgo_t empty{};
                ctx->fp8_fast.insert_locked(key, empty, true);
            }
            cublasLtMatrixLayoutDestroy(lA);
            cublasLtMatrixLayoutDestroy(lB);
            cublasLtMatrixLayoutDestroy(lC);
            cublasLtMatmulDescDestroy(desc);
            if (!apply_scale || !x_f32_fallback) return cudaErrorNotSupported;
            int rows_per_blk = FP8_THREADS / 32;
            fp8_gemv_fallback_kernel<<<(w.n + rows_per_blk - 1) / rows_per_blk, FP8_THREADS, 0, stream>>>(
                x_f32_fallback, ldx, static_cast<const uint8_t*>(w.data), static_cast<const float*>(w.scales), w.n, w.k, y, ldy, m);
            return cudaGetLastError();
        }
        algo = heur.algo;
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->algos[key] = algo;
        ctx->fp8_fast.insert_locked(key, algo, false);
    }

    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasLtMatmul(ctx->lt, desc, &alpha, w.data, lA, x_fp8_buf, lB, &beta, y, lC, y, lC,
                                       &algo, ctx->ws, ctx->ws_bytes, stream);

    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);

    if (st != CUBLAS_STATUS_SUCCESS) {
        return cudaErrorUnknown;
    }

    if (!apply_scale) {
        return cudaGetLastError();
    }

    const float* w_scales = static_cast<const float*>(w.scales);
    if ((w.n & 3) == 0 && (ldy & 3) == 0 && ((reinterpret_cast<uintptr_t>(y) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(w_scales) & 15u) == 0)) {
        int n4 = w.n >> 2;
        size_t total = size_t(m) * n4;
        int grid = int((total + FP8_THREADS - 1) / FP8_THREADS);
        zf_launch_pdl(grid, FP8_THREADS, 0, stream, scale_outer_f32_vec4_kernel,
            y, ldy >> 2, m, n4, x_scales_buf, reinterpret_cast<const float4*>(w_scales));
    } else {
        size_t total = size_t(m) * w.n;
        int grid = int((total + FP8_THREADS - 1) / FP8_THREADS);
        scale_outer_f32_kernel<<<grid, FP8_THREADS, 0, stream>>>(y, ldy, m, w.n, x_scales_buf, w_scales);
    }
    return cudaGetLastError();
}

int zf_fp8_linear_prequant(void* handle, const float* x_f32_fallback, int ldx, const uint8_t* x_fp8_buf, const float* x_scales_buf,
                           ZfWeight w, float* y, int ldy, int m, cudaStream_t stream) {
    return fp8_linear_prequant_impl(handle, x_f32_fallback, ldx, x_fp8_buf, x_scales_buf, w, y, ldy, m, true, stream);
}

// Mission #35: Runs cuBLASLt FP8 GEMM into `y` WITHOUT the outer scale pass so a downstream
// consumer (`zf_topk_tiled_scaled`) can fuse `row_scale * col_scale` in registers, eliminating
// a full `[rows, vocab]` read+write HBM pass on multi-row speculative verify (T = 2..8).
int zf_fp8_linear_prequant_raw(void* handle, const uint8_t* x_fp8_buf, ZfWeight w, float* y, int ldy, int m, cudaStream_t stream) {
    return fp8_linear_prequant_impl(handle, nullptr, 0, x_fp8_buf, nullptr, w, y, ldy, m, false, stream);
}

int zf_fp8_linear(void* handle, const float* x, int ldx, ZfWeight w, float* y, int ldy, int m,
                  uint8_t* x_fp8_buf, float* x_scales_buf, cudaStream_t stream) {
    if (m <= 0 || w.n <= 0 || w.k <= 0) return cudaSuccess;
    auto* ctx = static_cast<ZfFp8Blas*>(handle);
    if (ctx && (w.n & 15) == 0 && (w.k & 15) == 0 && (ldy & 3) == 0) {
        int rc = zf_fp8_quantize_f32(x, ldx, m, w.k, x_fp8_buf, x_scales_buf, stream);
        if (rc != cudaSuccess) return rc;
    }
    return zf_fp8_linear_prequant(handle, x, ldx, x_fp8_buf, x_scales_buf, w, y, ldy, m, stream);
}
size_t zf_nvfp4_scales_bytes(int rows, int k) {
    return nvfp4_sf_bytes_impl(rows, k) + 16;
}

int zf_quantize_bf16_to_nvfp4(const uint16_t* src_bf16, int rows, int k, uint8_t* dst_fp4, uint8_t* dst_scales, cudaStream_t stream) {
    if (rows <= 0 || k <= 0) return cudaSuccess;
    if ((k & 63) != 0 || (rows & 15) != 0) return cudaErrorInvalidValue;
    size_t sf_bytes = nvfp4_sf_bytes_impl(rows, k);
    cudaError_t e = cudaMemsetAsync(dst_scales, 0, sf_bytes + 16, stream);
    if (e != cudaSuccess) return e;
    size_t n_elems = size_t(rows) * size_t(k);
    int amax_grid = int((n_elems + FP8_THREADS - 1) / FP8_THREADS);
    if (amax_grid > 1024) amax_grid = 1024;
    nvfp4_bf16_amax_kernel<<<amax_grid, FP8_THREADS, 0, stream>>>(
        src_bf16, n_elems, reinterpret_cast<unsigned int*>(dst_scales + sf_bytes));
    nvfp4_finalize_alpha_kernel<<<1, 1, 0, stream>>>(dst_scales + sf_bytes);
    size_t total_blks = size_t(rows) * size_t(k >> 4);
    int q_grid = int((total_blks + FP8_THREADS - 1) / FP8_THREADS);
    nvfp4_quantize_bf16_kernel<<<q_grid, FP8_THREADS, 0, stream>>>(src_bf16, rows, k, dst_fp4, dst_scales, sf_bytes);
    return cudaGetLastError();
}

int zf_quantize_fp8_to_nvfp4(const uint8_t* src_fp8, const float* src_scales, int rows, int k,
                             uint8_t* dst_fp4, uint8_t* dst_scales, cudaStream_t stream) {
    if (rows <= 0 || k <= 0) return cudaSuccess;
    if ((k & 63) != 0 || (rows & 15) != 0 || !src_fp8 || !src_scales) return cudaErrorInvalidValue;
    size_t sf_bytes = nvfp4_sf_bytes_impl(rows, k);
    cudaError_t e = cudaMemsetAsync(dst_scales, 0, sf_bytes + 16, stream);
    if (e != cudaSuccess) return e;
    int amax_grid = rows < 1024 ? rows : 1024;
    nvfp4_fp8_amax_kernel<<<amax_grid, FP8_THREADS, 0, stream>>>(
        src_fp8, src_scales, rows, k, reinterpret_cast<unsigned int*>(dst_scales + sf_bytes));
    nvfp4_finalize_alpha_kernel<<<1, 1, 0, stream>>>(dst_scales + sf_bytes);
    size_t total_blks = size_t(rows) * size_t(k >> 4);
    int q_grid = int((total_blks + FP8_THREADS - 1) / FP8_THREADS);
    nvfp4_quantize_fp8_kernel<<<q_grid, FP8_THREADS, 0, stream>>>(
        src_fp8, src_scales, rows, k, dst_fp4, dst_scales, sf_bytes);
    return cudaGetLastError();
}

static int nvfp4_prewarm_algos_impl(ZfFp8Blas* ctx, const void* dA, const void* dAsf,
                                    int n, int k, const int32_t* ms, int n_ms, cudaStream_t stream) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    int max_m = 0;
    for (int i = 0; i < n_ms; ++i) if (ms[i] > max_m) max_m = ms[i];
    if (max_m <= 0) return cudaSuccess;

    size_t b_bytes = size_t(max_m) * size_t(k >> 1);
    size_t b_sf_bytes = nvfp4_sf_bytes_impl(max_m, k);
    void *dB = nullptr, *dBsf = nullptr, *dC = nullptr;
    if (cudaMalloc(&dB, b_bytes) != cudaSuccess ||
        cudaMalloc(&dBsf, b_sf_bytes) != cudaSuccess ||
        cudaMalloc(&dC, size_t(max_m) * size_t(n) * sizeof(float)) != cudaSuccess) {
        if (dC) cudaFree(dC);
        if (dBsf) cudaFree(dBsf);
        if (dB) cudaFree(dB);
        return cudaGetLastError();
    }
    cudaMemsetAsync(dB, 0x22, b_bytes, stream);
    cudaMemsetAsync(dBsf, 0x38, b_sf_bytes, stream);

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);
    cublasLtMatmulDesc_t desc = make_nvfp4_desc(dAsf, dBsf);
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, k, n, k);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx->ws_bytes, sizeof(ctx->ws_bytes));

    for (int mi = 0; mi < n_ms; ++mi) {
        int m = ms[mi];
        if (m <= 0) continue;
        ShapeKey key{m, n, k, n};
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            if (ctx->fp4_algos.find(key) != ctx->fp4_algos.end()) continue;
        }
        cublasLtMatrixLayout_t lB = nullptr, lC = nullptr;
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, k, m, k);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, n, m, n);
        // Probe up to 32 candidates (not 8): small-M NVFP4 GEMMs (m=1..8) often hide their
        // fastest split-K / CTA-tile algorithm well past heuristic rank 8 on sm_120a.
        cublasLtMatmulHeuristicResult_t heur[32];
        int nret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(ctx->lt, desc, lA, lB, lC, lC, pref, 32, heur, &nret);
        if (st == CUBLAS_STATUS_SUCCESS && nret > 0) {
            cublasLtMatmulAlgo_t best = heur[0].algo;
            float best_ms = 1e9f;
            for (int a = 0; a < nret; ++a) {
                if (cublasLtMatmul(ctx->lt, desc, ctx->d_one, dA, lA, dB, lB, ctx->d_zero, dC, lC, dC, lC,
                                   &heur[a].algo, ctx->ws, ctx->ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) {
                    continue;
                }
                cudaEventRecord(ev0, stream);
                for (int r = 0; r < 6; ++r) {
                    cublasLtMatmul(ctx->lt, desc, ctx->d_one, dA, lA, dB, lB, ctx->d_zero, dC, lC, dC, lC,
                                   &heur[a].algo, ctx->ws, ctx->ws_bytes, stream);
                }
                cudaEventRecord(ev1, stream);
                cudaEventSynchronize(ev1);
                float cur = 1e9f;
                cudaEventElapsedTime(&cur, ev0, ev1);
                if (cur < best_ms) {
                    best_ms = cur;
                    best = heur[a].algo;
                }
            }
            std::lock_guard<std::mutex> lk(ctx->mu);
            ctx->fp4_algos[key] = best;
            ctx->fp4_fast.insert_locked(key, best, false);
        }
        cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatrixLayoutDestroy(lC);
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatmulDescDestroy(desc);
    cudaEventDestroy(ev1);
    cudaEventDestroy(ev0);
    cudaStreamSynchronize(stream);
    cudaFree(dC);
    cudaFree(dBsf);
    cudaFree(dB);
    return cudaGetLastError();
#else
    (void)ctx; (void)dA; (void)dAsf; (void)n; (void)k; (void)ms; (void)n_ms; (void)stream;
    return cudaErrorNotSupported;
#endif
}

// Mission #49 P0: Zero-VRAM, zero-launch CPU heuristic prewarm for NVFP4 prefill chunk sizes
// (`m = 64, 128, 256, 512`). Populates `fp4_fast` + `fp4_algos` at load with 0 B VRAM.
int zf_nvfp4_prewarm_heuristic(void* handle, int n, int k, int ldy, const int32_t* ms, int n_ms) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (!handle || n <= 0 || k <= 0 || ldy < n || (n & 15) != 0 || (k & 63) != 0 || (ldy & 3) != 0 || !ms || n_ms <= 0) {
        return cudaSuccess;
    }
    auto* ctx = static_cast<ZfFp8Blas*>(handle);
    // Use existing 256B-aligned workspace pointer as non-null descriptor scale placeholder (never dereferenced).
    cublasLtMatmulDesc_t desc = make_nvfp4_desc(ctx->ws, ctx->ws);
    cublasLtMatrixLayout_t lA = nullptr;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, k, n, k);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx->ws_bytes, sizeof(ctx->ws_bytes));

    for (int mi = 0; mi < n_ms; ++mi) {
        const int m = ms[mi];
        if (m <= 0) continue;
        const ShapeKey key{m, n, k, ldy};
        if (ctx->fp4_fast.lookup(key, nullptr) != 0) continue;
        {
            std::lock_guard<std::mutex> lk(ctx->mu);
            if (ctx->fp4_algos.find(key) != ctx->fp4_algos.end() || ctx->fp4_unsupported.find(key) != ctx->fp4_unsupported.end()) {
                continue;
            }
        }
        cublasLtMatrixLayout_t lB = nullptr, lC = nullptr;
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, k, m, k);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, n, m, ldy);
        cublasLtMatmulHeuristicResult_t heur{};
        int nret = 0;
        const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(ctx->lt, desc, lA, lB, lC, lC, pref, 1, &heur, &nret);
        cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatrixLayoutDestroy(lC);
        std::lock_guard<std::mutex> lk(ctx->mu);
        if (st == CUBLAS_STATUS_SUCCESS && nret > 0) {
            ctx->fp4_algos[key] = heur.algo;
            ctx->fp4_fast.insert_locked(key, heur.algo, false);
        } else {
            ctx->fp4_unsupported[key] = true;
            cublasLtMatmulAlgo_t empty{};
            ctx->fp4_fast.insert_locked(key, empty, true);
        }
    }

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatmulDescDestroy(desc);
    return cudaSuccess;
#else
    (void)handle; (void)n; (void)k; (void)ldy; (void)ms; (void)n_ms;
    return cudaErrorNotSupported;
#endif
}

// Pure-CPU introspection & self-test hooks (0 CUDA calls, 0 B VRAM) for Mission #49 unit tests.
uint32_t zf_algo_cache_capacity(void) {
    return ZF_ALGO_FAST_CAP;
}

uint32_t zf_algo_cache_slot(int m, int n, int k, int ldy) {
    return uint32_t(shape_key_hash_u64(m, n, k, ldy)) & ZF_ALGO_FAST_MASK;
}

int zf_algo_cache_prefill_bucket(int m) {
    if (m == 64 || m == 128 || m == 256 || m == 512) return m;
    return 0;
}

int zf_algo_cache_cpu_selftest(void) {
    auto* tbl = new AlgoFastTable();
    int rc = 0;
    const int ms[4] = {64, 128, 256, 512};
    const int shapes[4][2] = {{4096, 2048}, {2048, 4096}, {1024, 2048}, {2048, 512}};
    for (int si = 0; si < 4; ++si) {
        for (int mi = 0; mi < 4; ++mi) {
            ShapeKey k{ms[mi], shapes[si][0], shapes[si][1], shapes[si][0]};
            cublasLtMatmulAlgo_t a{};
            memset(&a, 0, sizeof(a));
            a.data[0] = uint64_t((si + 1) * 1000 + ms[mi]);
            if (tbl->lookup(k, nullptr) != 0) rc = -1;
            if (!tbl->insert_locked(k, a, false)) rc = -2;
            cublasLtMatmulAlgo_t got{};
            if (tbl->lookup(k, &got) != 1 || got.data[0] != a.data[0]) rc = -3;
        }
    }
    // Unsupported marker round-trip.
    {
        ShapeKey bad{137, 2048, 512, 2048};
        cublasLtMatmulAlgo_t empty{};
        if (!tbl->insert_locked(bad, empty, true)) rc = -4;
        if (tbl->lookup(bad, nullptr) != -1) rc = -5;
    }
    // Forced collision probing up to ZF_ALGO_FAST_MAX_PROBE + graceful overflow (17th colliding key).
    {
        const uint32_t fixed_bucket = 1024u;
        for (uint32_t i = 0; i < ZF_ALGO_FAST_MAX_PROBE; ++i) {
            ShapeKey ck{1000 + int(i), 2048, 2048, 2048};
            cublasLtMatmulAlgo_t ca{};
            memset(&ca, 0, sizeof(ca));
            ca.data[0] = 0xCAFE0000ull + i;
            if (!tbl->insert_at_locked(fixed_bucket, ck, ca, false)) rc = -6;
            cublasLtMatmulAlgo_t got{};
            if (tbl->lookup_at(fixed_bucket, ck, &got) != 1 || got.data[0] != ca.data[0]) rc = -7;
        }
        ShapeKey overflow_k{2000, 2048, 2048, 2048};
        cublasLtMatmulAlgo_t oa{};
        if (tbl->insert_at_locked(fixed_bucket, overflow_k, oa, false)) rc = -8;
        if (tbl->lookup_at(fixed_bucket, overflow_k, nullptr) != 0) rc = -9;
    }
    delete tbl;
    return rc;
}

int zf_nvfp4_prewarm_shape(void* handle, int n, int k, const int32_t* ms, int n_ms, cudaStream_t stream) {
    if (!handle || n <= 0 || k <= 0 || (n & 15) != 0 || (k & 63) != 0 || n_ms <= 0) return cudaSuccess;
    auto* ctx = static_cast<ZfFp8Blas*>(handle);
    size_t a_bytes = size_t(n) * size_t(k >> 1);
    size_t a_sf_bytes = nvfp4_sf_bytes_impl(n, k);
    void *dA = nullptr, *dAsf = nullptr;
    if (cudaMalloc(&dA, a_bytes) != cudaSuccess ||
        cudaMalloc(&dAsf, a_sf_bytes) != cudaSuccess) {
        if (dAsf) cudaFree(dAsf);
        if (dA) cudaFree(dA);
        return cudaGetLastError();
    }
    cudaMemsetAsync(dA, 0x22, a_bytes, stream);
    cudaMemsetAsync(dAsf, 0x38, a_sf_bytes, stream);
    int rc = nvfp4_prewarm_algos_impl(ctx, dA, dAsf, n, k, ms, n_ms, stream);
    cudaFree(dAsf);
    cudaFree(dA);
    return rc;
}

// Prewarms cuBLASLt algorithms using the live weight's existing GPU buffers (read-only),
// avoiding a duplicate 286+ MiB temporary weight allocation for large matrices like lm_head.
int zf_nvfp4_prewarm_weight(void* handle, ZfWeight w, const int32_t* ms, int n_ms, cudaStream_t stream) {
    if (!handle || w.qtype != ZF_Q_NVFP4 || !w.data || !w.scales ||
        w.n <= 0 || w.k <= 0 || (w.n & 15) != 0 || (w.k & 63) != 0 || n_ms <= 0) {
        return cudaSuccess;
    }
    auto* ctx = static_cast<ZfFp8Blas*>(handle);
    return nvfp4_prewarm_algos_impl(ctx, w.data, w.scales, w.n, w.k, ms, n_ms, stream);
}

int zf_nvfp4_quantize_f32(const float* x, int ldx, int m, int k, uint8_t* x_fp4_buf, uint8_t* x_sf_buf, cudaStream_t stream) {
    if (m <= 0 || k <= 0) return cudaSuccess;
    size_t total_blks = size_t(m) * size_t(k >> 4);
    int grid = int((total_blks + FP8_THREADS - 1) / FP8_THREADS);
    zf_launch_pdl(grid, FP8_THREADS, 0, stream, f32_to_nvfp4_kernel<false>, x, ldx, m, k, x_fp4_buf, x_sf_buf, nullptr);
    return cudaGetLastError();
}

int zf_nvfp4_quantize_f32_bf16(const float* x, int ldx, int m, int k, uint8_t* x_fp4_buf, uint8_t* x_sf_buf,
                               uint16_t* dst_bf16, cudaStream_t stream) {
    if (m <= 0 || k <= 0) return cudaSuccess;
    if (!dst_bf16 || (k & 63) != 0 || ((reinterpret_cast<uintptr_t>(dst_bf16) & 15u) != 0)) {
        return cudaErrorInvalidValue;
    }
    size_t total_blks = size_t(m) * size_t(k >> 4);
    int grid = int((total_blks + FP8_THREADS - 1) / FP8_THREADS);
    zf_launch_pdl(grid, FP8_THREADS, 0, stream, f32_to_nvfp4_kernel<true>, x, ldx, m, k, x_fp4_buf, x_sf_buf, dst_bf16);
    return cudaGetLastError();
}

int zf_silu_mul_nvfp4(const float* a, int lda, const float* b, int ldb, int rows, int n,
                      float* y_opt, int ldy, uint8_t* dst_fp4, uint8_t* dst_sf, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return cudaSuccess;
    if ((n & 63) != 0) return cudaErrorInvalidValue;
    size_t total_blks = size_t(rows) * size_t(n >> 4);
    int grid = int((total_blks + FP8_THREADS - 1) / FP8_THREADS);
    zf_launch_pdl(grid, FP8_THREADS, 0, stream, silu_mul_to_nvfp4_kernel<false>,
        a, lda, b, ldb, rows, n, y_opt, ldy, dst_fp4, dst_sf, nullptr);
    return cudaGetLastError();
}

int zf_silu_mul_nvfp4_bf16(const float* a, int lda, const float* b, int ldb, int rows, int n,
                           float* y_opt, int ldy, uint8_t* dst_fp4, uint8_t* dst_sf,
                           uint16_t* dst_bf16, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return cudaSuccess;
    if (!dst_bf16 || (n & 63) != 0 || ((reinterpret_cast<uintptr_t>(dst_bf16) & 15u) != 0)) {
        return cudaErrorInvalidValue;
    }
    size_t total_blks = size_t(rows) * size_t(n >> 4);
    int grid = int((total_blks + FP8_THREADS - 1) / FP8_THREADS);
    zf_launch_pdl(grid, FP8_THREADS, 0, stream, silu_mul_to_nvfp4_kernel<true>,
        a, lda, b, ldb, rows, n, y_opt, ldy, dst_fp4, dst_sf, dst_bf16);
    return cudaGetLastError();
}

int zf_gdn_gated_rmsnorm_nvfp4(float* o, const float* z, int ldz, const float* w, int T, int Hv, int dv,
                               float eps, int write_f32, uint8_t* dst_fp4, uint8_t* dst_sf, cudaStream_t stream) {
    if (T <= 0 || Hv <= 0 || dv <= 0) return cudaSuccess;
    if (dv != 128 || (ldz & 3) != 0 || ((Hv * 128) & 63) != 0 ||
        ((reinterpret_cast<uintptr_t>(o) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(z) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w) & 15u) != 0)) {
        return cudaErrorInvalidValue;
    }
    constexpr int warps = FP8_THREADS / 32;
    int grid = int((size_t(T) * size_t(Hv) + warps - 1) / warps);
    zf_launch_pdl(grid, FP8_THREADS, 0, stream, gdn_gated_norm128_nvfp4_kernel<false>,
        reinterpret_cast<float4*>(o), reinterpret_cast<const float4*>(z), ldz >> 2,
        reinterpret_cast<const float4*>(w), T, Hv, eps, write_f32, dst_fp4, dst_sf, nullptr);
    return cudaGetLastError();
}

int zf_gdn_gated_rmsnorm_nvfp4_bf16(float* o, const float* z, int ldz, const float* w, int T, int Hv, int dv,
                                    float eps, int write_f32, uint8_t* dst_fp4, uint8_t* dst_sf,
                                    uint16_t* dst_bf16, cudaStream_t stream) {
    if (T <= 0 || Hv <= 0 || dv <= 0) return cudaSuccess;
    if (!dst_bf16 || dv != 128 || (ldz & 3) != 0 || ((Hv * 128) & 63) != 0 ||
        ((reinterpret_cast<uintptr_t>(o) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(z) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(w) & 15u) != 0) ||
        ((reinterpret_cast<uintptr_t>(dst_bf16) & 7u) != 0)) {
        return cudaErrorInvalidValue;
    }
    constexpr int warps = FP8_THREADS / 32;
    int grid = int((size_t(T) * size_t(Hv) + warps - 1) / warps);
    zf_launch_pdl(grid, FP8_THREADS, 0, stream, gdn_gated_norm128_nvfp4_kernel<true>,
        reinterpret_cast<float4*>(o), reinterpret_cast<const float4*>(z), ldz >> 2,
        reinterpret_cast<const float4*>(w), T, Hv, eps, write_f32, dst_fp4, dst_sf, dst_bf16);
    return cudaGetLastError();
}

int zf_hc_up_mix_t_nvfp4(const float* xn, const float* lo, int ld_lo, const uint16_t* w_up_t,
                         int T, int hc, int D, int r, float* mixed, uint16_t* mixed_bf16,
                         uint8_t* dst_fp4, uint8_t* dst_sf, cudaStream_t stream) {
    if (T <= 0 || D <= 0) return cudaSuccess;
    if (hc != 4 || r <= 0 || r > 64 || (D & 63) != 0) return cudaErrorInvalidValue;
    dim3 grid(D >> 5, (T + 3) >> 2);
    zf_launch_pdl(grid, 128, 0, stream, hc_up_mix_t_hc4_nvfp4_kernel,
        xn, lo, ld_lo, w_up_t, T, D, r, mixed, mixed_bf16, dst_fp4, dst_sf);
    return cudaGetLastError();
}

int zf_rmsnorm_nvfp4(const float* x, int ldx, const float* w, float w_off, int rows, int dim, float eps,
                     float* y_opt, int ldy, uint8_t* dst_fp4, uint8_t* dst_sf, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return cudaSuccess;
    int threads = dim >> 4;
    if ((dim & 511) != 0 || threads <= 0 || threads > 256) return cudaErrorInvalidValue;
    zf_launch_pdl(rows, threads, 0, stream, rmsnorm_to_nvfp4_kernel,
        x, ldx, w, w_off, dim, eps, y_opt, ldy, dst_fp4, dst_sf);
    return cudaGetLastError();
}

int zf_nvfp4_linear_prequant(void* handle, const uint8_t* x_fp4_buf, const uint8_t* x_sf_buf,
                             ZfWeight w, float* y, int ldy, int m, cudaStream_t stream) {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080)
    if (m <= 0 || w.n <= 0 || w.k <= 0) return cudaSuccess;
    auto* ctx = static_cast<ZfFp8Blas*>(handle);
    if (!ctx || (w.n & 15) != 0 || (w.k & 63) != 0 || (ldy & 3) != 0) return cudaErrorInvalidValue;

    ShapeKey key{m, w.n, w.k, ldy};
    bool has_algo = false;
    bool is_bad = false;
    cublasLtMatmulAlgo_t algo{};
    const int fast_hit = ctx->fp4_fast.lookup(key, &algo);
    if (fast_hit > 0) {
        has_algo = true;
    } else if (fast_hit < 0) {
        is_bad = true;
    } else {
        std::lock_guard<std::mutex> lk(ctx->mu);
        if (ctx->fp4_unsupported.find(key) != ctx->fp4_unsupported.end()) {
            is_bad = true;
        } else {
            auto it = ctx->fp4_algos.find(key);
            if (it != ctx->fp4_algos.end()) {
                algo = it->second;
                has_algo = true;
            }
        }
    }
    if (is_bad) {
        return cudaErrorNotSupported;
    }

    cublasLtMatmulDesc_t desc = make_nvfp4_desc(w.scales, x_sf_buf);
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_4F_E2M1, w.k, w.n, w.k);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_4F_E2M1, w.k, m, w.k);
    cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, w.n, m, ldy);

    if (!has_algo) {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx->ws_bytes, sizeof(ctx->ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int nret = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(ctx->lt, desc, lA, lB, lC, lC, pref, 1, &heur, &nret);
        cublasLtMatmulPreferenceDestroy(pref);
        if (st != CUBLAS_STATUS_SUCCESS || nret == 0) {
            {
                std::lock_guard<std::mutex> lk(ctx->mu);
                ctx->fp4_unsupported[key] = true;
                cublasLtMatmulAlgo_t empty{};
                ctx->fp4_fast.insert_locked(key, empty, true);
            }
            cublasLtMatrixLayoutDestroy(lA);
            cublasLtMatrixLayoutDestroy(lB);
            cublasLtMatrixLayoutDestroy(lC);
            cublasLtMatmulDescDestroy(desc);
            return cudaErrorNotSupported;
        }
        algo = heur.algo;
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->fp4_algos[key] = algo;
        ctx->fp4_fast.insert_locked(key, algo, false);
    }

    const float* d_alpha = reinterpret_cast<const float*>(
        static_cast<const uint8_t*>(w.scales) + nvfp4_sf_bytes_impl(w.n, w.k));
    cublasStatus_t st = cublasLtMatmul(ctx->lt, desc, d_alpha, w.data, lA, x_fp4_buf, lB, ctx->d_zero, y, lC, y, lC,
                                       &algo, ctx->ws, ctx->ws_bytes, stream);

    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
    return (st == CUBLAS_STATUS_SUCCESS) ? cudaGetLastError() : cudaErrorUnknown;
#else
    (void)handle; (void)x_fp4_buf; (void)x_sf_buf; (void)w; (void)y; (void)ldy; (void)m; (void)stream;
    return cudaErrorNotSupported;
#endif
}

int zf_nvfp4_linear(void* handle, const float* x, int ldx, ZfWeight w, float* y, int ldy, int m,
                    uint8_t* x_fp4_buf, uint8_t* x_sf_buf, cudaStream_t stream) {
    if (m <= 0 || w.n <= 0 || w.k <= 0) return cudaSuccess;
    int rc = zf_nvfp4_quantize_f32(x, ldx, m, w.k, x_fp4_buf, x_sf_buf, stream);
    if (rc != cudaSuccess) return rc;
    return zf_nvfp4_linear_prequant(handle, x_fp4_buf, x_sf_buf, w, y, ldy, m, stream);
}

} // extern "C"
