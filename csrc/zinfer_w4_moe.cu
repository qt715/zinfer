#include "zinfer_kernels.h"
#include "zinfer_pdl.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math_constants.h>

namespace {

constexpr int threads = 256;
constexpr int warps = threads / 32;
constexpr unsigned full_warp = 0xffffffffu;
constexpr int gemv_threads = 128;
constexpr int gemv_warps = gemv_threads / 32;

template<class T>
static __host__ __device__ __forceinline__ bool aligned16(const T* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

static __device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
static __device__ __forceinline__ float bf16(uint16_t bits) { return __uint_as_float(uint32_t(bits) << 16); }

template<int Q>
static __device__ __forceinline__ size_t row_bytes(int k) {
    if constexpr (Q == ZF_Q_F32) return size_t(k) * sizeof(float);
    else if constexpr (Q == ZF_Q_BF16) return size_t(k) * sizeof(uint16_t);
    else if constexpr (Q == ZF_Q_W4G128) return size_t(k) / 2;
    else if constexpr (Q == ZF_Q_W2G128) return size_t(k) / 4;
    else return size_t(k) / 32 * 3 * sizeof(uint32_t);
}

template<int Q>
static __device__ __forceinline__ const uint8_t* weight_row(ZfWeight w, size_t row) {
    return static_cast<const uint8_t*>(w.data) + row * row_bytes<Q>(w.k);
}

template<int Q>
static __device__ __forceinline__ const __half* scale_row(ZfWeight w, size_t row) {
    if constexpr (Q == ZF_Q_W4G128 || Q == ZF_Q_W3G128 || Q == ZF_Q_W2G128)
        return static_cast<const __half*>(w.scales) + row * (w.k / 128);
    else return nullptr;
}

template<int Q>
static __device__ __forceinline__ ZfWeight expert_weight(ZfExpertWeight w, int expert) {
    size_t row = size_t(expert) * w.n;
    return {static_cast<const uint8_t*>(w.data) + row * row_bytes<Q>(w.k),
            scale_row<Q>({w.data, w.scales, nullptr, Q, w.n, w.k, 0}, row),
            nullptr,
            Q, w.n, w.k, 0};
}

static __device__ __forceinline__ int signed_nibble(unsigned q) { return int((q & 15u) ^ 8u) - 8; }
// Bit-exact FP32 conversion of signed 4-bit two's-complement nibble without int->float:
// 0x4B000000 = 2^23 (LSB = 1.0f); adding ((q ^ 8) & 15) in [0..15] and subtracting 2^23 + 8 yields [-8..+7].
static __device__ __forceinline__ float float_nibble(unsigned q) {
    return __uint_as_float(0x4B000000u | ((q ^ 8u) & 15u)) - 8388616.0f;
}
static __device__ __forceinline__ int w3_value(uint32_t a, uint32_t b, uint32_t c, int i) {
    int bit = i * 3;
    if (bit < 32) return int(((a >> bit) | (bit > 29 ? b << (32 - bit) : 0u)) & 7u) - 4;
    if (bit < 64) {
        bit -= 32;
        return int(((b >> bit) | (bit > 29 ? c << (32 - bit) : 0u)) & 7u) - 4;
    }
    return int((c >> (bit - 64)) & 7u) - 4;
}
// Centered odd-integer 2-bit grid: u in {0,1,2,3} -> 2u - 3 in {-3,-1,+1,+3} (+2.6 dB SQNR over {-2,-1,0,+1}).
static __device__ __forceinline__ int w2_value(unsigned q) { return int((q & 3u) << 1) - 3; }

template<int Q>
static __device__ __forceinline__ float weight_value(const uint8_t* row, const __half* scales, int i) {
    if constexpr (Q == ZF_Q_F32) {
        return reinterpret_cast<const float*>(row)[i];
    } else if constexpr (Q == ZF_Q_BF16) {
        return bf16(reinterpret_cast<const uint16_t*>(row)[i]);
    } else if constexpr (Q == ZF_Q_W4G128) {
        return float(signed_nibble(row[i / 2] >> ((i & 1) * 4))) * __half2float(scales[i / 128]);
    } else if constexpr (Q == ZF_Q_W2G128) {
        return float(w2_value(row[i >> 2] >> ((i & 3) * 2))) * __half2float(scales[i >> 7]);
    } else {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(row) + (i / 32) * 3;
        return float(w3_value(g[0], g[1], g[2], i % 32)) * __half2float(scales[i / 128]);
    }
}

static __device__ __forceinline__ float warp_sum(float v) {
    for (int d = 16; d > 0; d /= 2) v += __shfl_down_sync(full_warp, v, d);
    return v;
}

// Each warp reduces the warp leaders after one CTA barrier. Successive
// reductions have distinct shared storage, so there is no reuse barrier.
template<int Id>
static __device__ __forceinline__ float block_sum(float v) {
    __shared__ float sums[warps];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) sums[warp] = v;
    __syncthreads();
    v = warp_sum(lane < warps ? sums[lane] : 0.0f);
    return __shfl_sync(full_warp, v, 0);
}

template<int Q>
constexpr int chunk_width = Q == ZF_Q_F32 ? 4 : (Q == ZF_Q_BF16 ? 8 : 32);

template<int Q>
constexpr int vector_tile = chunk_width<Q> * 32;

template<int Q>
static __host__ __device__ constexpr int staged_index(int i) {
    return i + i / chunk_width<Q>;
}

// Target 16 KiB of cached activations per CTA (one warp-wide tile minimum).
// Cache entire input rows when possible; strip-mine long K and batched decode.
template<int Q, int M, int Split>
static int cache_width(int k) {
    constexpr int unit = vector_tile<Q> * Split;
    constexpr int units = 4096 / (M * staged_index<Q>(unit));
    constexpr int limit = unit * (units > 0 ? units : 1);
    int rounded = ((k + unit - 1) / unit) * unit;
    return rounded > limit ? limit : rounded;
}

// Each lane reads an aligned 16-byte vector (F32, BF16, W4). For W3 four
// consecutive lanes cover three vectors, exchanging the crossing words.
template<int Q, int M>
static __device__ __forceinline__ void dot_chunk(const uint8_t* row, const __half* scales, int k, int col,
                                                 const float* sx, int pitch, int off, float* acc) {
    constexpr int width = chunk_width<Q>;
    if constexpr (Q == ZF_Q_W3G128) {
        // k is a multiple of 128, hence all four lanes of an active group exist.
        unsigned active = __ballot_sync(full_warp, col < k);
        if (col >= k) return;
        if (aligned16(row)) {
            int group = col / 32, slot = group % 4;
            const uint4* start = reinterpret_cast<const uint4*>(row) + (group / 4) * 3;
            uint4 v = start[slot == 3 ? 2 : slot];
            uint32_t prev_w = __shfl_up_sync(active, v.w, 1);
            uint32_t prev_z = __shfl_up_sync(active, v.z, 1);
            uint32_t a = slot == 0 ? v.x : slot == 1 ? prev_w : slot == 2 ? prev_z : v.y;
            uint32_t b = slot == 0 ? v.y : slot == 1 ? v.x : slot == 2 ? prev_w : v.z;
            uint32_t c = slot == 0 ? v.z : slot == 1 ? v.y : slot == 2 ? v.x : v.w;
            float s = __half2float(scales[col / 128]);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                float weight = float(w3_value(a, b, c, i)) * s;
                #pragma unroll
                for (int r = 0; r < M; ++r) acc[r] = fmaf(weight, sx[r * pitch + off + i], acc[r]);
            }
            return;
        }
    }
    if (col >= k) return;
    if (k - col < width || !aligned16(row)) {
        for (int i = 0; i < width && col + i < k; ++i) {
            float v = weight_value<Q>(row, scales, col + i);
            #pragma unroll
            for (int r = 0; r < M; ++r) acc[r] = fmaf(v, sx[r * pitch + off + i], acc[r]);
        }
        return;
    }
    if constexpr (Q == ZF_Q_F32) {
        uint4 packed = *reinterpret_cast<const uint4*>(row + size_t(col) * 4);
        float wv[4] = {__uint_as_float(packed.x), __uint_as_float(packed.y), __uint_as_float(packed.z), __uint_as_float(packed.w)};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int r = 0; r < M; ++r) acc[r] = fmaf(wv[i], sx[r * pitch + off + i], acc[r]);
        }
    } else if constexpr (Q == ZF_Q_BF16) {
        uint4 packed = *reinterpret_cast<const uint4*>(row + size_t(col) * 2);
        uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&words[wi]);
            float2 f2 = __bfloat1622float2(b2);
            int i0 = wi * 2;
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                acc[r] = fmaf(f2.x, sx[r * pitch + off + i0], acc[r]);
                acc[r] = fmaf(f2.y, sx[r * pitch + off + i0 + 1], acc[r]);
            }
        }
    } else if constexpr (Q == ZF_Q_W4G128) {
        // All 32 nibbles in this 16-byte chunk lie within one 128-element scale group:
        // hoist the scale multiply outside the 32-element inner loop (32x fewer FMULs).
        float s = __half2float(scales[col / 128]);
        uint4 packed = *reinterpret_cast<const uint4*>(row + col / 2);
        uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
        float ga[M] = {};
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            uint32_t w32 = words[wi];
            int base_i = wi * 8;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v = float_nibble(w32 >> (j * 4));
                int idx = off + base_i + j;
                #pragma unroll
                for (int r = 0; r < M; ++r) ga[r] = fmaf(v, sx[r * pitch + idx], ga[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < M; ++r) acc[r] = fmaf(s, ga[r], acc[r]);
    } else if constexpr (Q == ZF_Q_W2G128) {
        float s = __half2float(scales[col >> 7]);
        uint2 packed = *reinterpret_cast<const uint2*>(row + (col >> 2));
        uint32_t words[2] = {packed.x, packed.y};
        float ga[M] = {};
        #pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            uint32_t w32 = words[wi];
            int base_i = wi * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                float v = float(w2_value(w32 >> (j * 2)));
                int idx = off + base_i + j;
                #pragma unroll
                for (int r = 0; r < M; ++r) ga[r] = fmaf(v, sx[r * pitch + idx], ga[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < M; ++r) acc[r] = fmaf(s, ga[r], acc[r]);
    }
}
template<int Q, int M, int Split>
static __global__ void linear_gemv(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, bool accumulate,
                                   int tile, int pitch) {
    extern __shared__ float sx[];
    __shared__ float partial[M][gemv_warps];
    constexpr int stride = vector_tile<Q> * Split;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int row = int(blockIdx.x) * (gemv_warps / Split) + warp / Split;
    int offset = (warp % Split * 32 + lane) * chunk_width<Q>;
    const uint8_t* wr = row < w.n ? weight_row<Q>(w, row) : nullptr;
    const __half* sr = row < w.n ? scale_row<Q>(w, row) : nullptr;
    float acc[M] = {};
    for (int base = 0; base < w.k; base += tile) {
        for (int i = threadIdx.x; i < M * tile; i += blockDim.x) {
            int r = i / tile, c = i % tile + base;
            sx[r * pitch + staged_index<Q>(i % tile)] = r < m && c < w.k ? x[size_t(r) * ldx + c] : 0.0f;
        }
        __syncthreads();
        if (row < w.n) {
            for (int c = offset; c < tile; c += stride)
                dot_chunk<Q, M>(wr, sr, w.k, base + c, sx, pitch, staged_index<Q>(c), acc);
        }
        // A single full-K tile needs no trailing barrier.
        if (base + tile < w.k) __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < M; ++r) {
        float sum = warp_sum(acc[r]);
        if constexpr (Split > 1) {
            if (lane == 0) partial[r][warp] = sum;
            __syncthreads();
            if (warp % Split == 0 && lane == 0) {
                #pragma unroll
                for (int s = 1; s < Split; ++s) sum += partial[r][warp + s];
            }
        }
        if (row < w.n && r < m && warp % Split == 0 && lane == 0) {
            float& out = y[size_t(r) * ldy + row];
            out = accumulate ? out + sum : sum;
        }
    }
}

constexpr int gemm_m = 16, gemm_n = 32, gemm_k = 64;

// Decode shared weight tiles in contiguous packed groups rather than rereading
// scales and packed words for every element. The +1 pitch also gives the
// register GEMM conflict-free B reads across the output columns.
template<int Q>
constexpr int unpack_width = Q == ZF_Q_W3G128 ? 32 : Q == ZF_Q_W2G128 ? 16 : Q == ZF_Q_W4G128 ? 8 : chunk_width<Q>;

template<int Q>
static __device__ __forceinline__ void unpack(const uint8_t* wr, const __half* sr, int k, int c, float* dst) {
    constexpr int U = unpack_width<Q>;
    if (wr && c + U <= k) {
        if constexpr (Q == ZF_Q_W3G128) {
            const uint32_t* g = reinterpret_cast<const uint32_t*>(wr) + c / 32 * 3;
            uint32_t a = g[0], b = g[1], z = g[2];
            float scale = __half2float(sr[c / 128]);
            #pragma unroll
            for (int i = 0; i < U; ++i) dst[i] = float(w3_value(a, b, z, i)) * scale;
            return;
        } else if constexpr (Q == ZF_Q_W2G128) {
            if ((reinterpret_cast<uintptr_t>(wr) & 3u) == 0) {
                uint32_t word = reinterpret_cast<const uint32_t*>(wr)[c / 16];
                float scale = __half2float(sr[c / 128]);
                #pragma unroll
                for (int i = 0; i < U; ++i) dst[i] = float(w2_value(word >> (2 * i))) * scale;
                return;
            }
        } else if constexpr (Q == ZF_Q_W4G128) {
            if ((reinterpret_cast<uintptr_t>(wr) & 3u) == 0) {
                uint32_t word = reinterpret_cast<const uint32_t*>(wr)[c / 8];
                float scale = __half2float(sr[c / 128]);
                #pragma unroll
                for (int i = 0; i < U; ++i) dst[i] = float(signed_nibble(word >> (4 * i))) * scale;
                return;
            }
        } else if (aligned16(wr)) {
            uint4 v = reinterpret_cast<const uint4*>(wr)[c / U];
            uint32_t words[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int i = 0; i < U; ++i) {
                if constexpr (Q == ZF_Q_F32) dst[i] = __uint_as_float(words[i]);
                else dst[i] = bf16(uint16_t(words[i / 2] >> (16 * (i & 1))));
            }
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < U; ++i) dst[i] = wr && c + i < k ? weight_value<Q>(wr, sr, c + i) : 0.0f;
}

template<bool GateUp>
struct GemmScratch {
    float a[gemm_m][gemm_k];
    float b[gemm_n][gemm_k + 1];
    float up[GateUp ? gemm_n : 1][GateUp ? gemm_k + 1 : 1];
};

// Rows either form a dense token tile or refer to compacted MoE pair IDs.
// Gate and up use the same A tile, fusing SwiGLU before writing the result.
template<int Q, bool Expert, bool GateUp>
static __device__ __forceinline__ void tiled_gemm(const float* x, int ldx, ZfWeight w, float* y, int ldy,
    int m, int row, int col, int width, bool accumulate, const int* pairs, int top_k, GemmScratch<GateUp>& s) {
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
    float acc[2][2] = {}, up[2][2] = {};
    // Sparse expert tiles (1–4 pairs) parallelise K instead of running a
    // nearly empty 16-row register tile. The dense path retains its 2x2 reuse.
    bool small = Expert && m <= 4;
    int ks = m == 1 ? 4 : m == 2 ? 2 : 1;
    int small_row = threadIdx.x / (gemm_n * ks);
    int small_col = threadIdx.x / ks % gemm_n;
    int small_k = threadIdx.x % ks;
    float sparse_acc = 0.0f, sparse_up = 0.0f;
    constexpr int U = unpack_width<Q>;
    for (int base = 0; base < w.k; base += gemm_k) {
        for (int i = threadIdx.x; i < gemm_m * gemm_k; i += blockDim.x) {
            int r = i / gemm_k, c = i % gemm_k;
            size_t input = row + r;
            if constexpr (Expert) {
                if (r < m) input = GateUp ? pairs[r] / top_k : pairs[r];
            }
            s.a[r][c] = r < m && base + c < w.k ? x[input * ldx + base + c] : 0.0f;
        }
        for (int i = threadIdx.x; i < gemm_n * gemm_k / U; i += blockDim.x) {
            int r = i / (gemm_k / U), c = i % (gemm_k / U) * U;
            int j = col + r;
            unpack<Q>(j < width ? weight_row<Q>(w, j) : nullptr, j < width ? scale_row<Q>(w, j) : nullptr,
                      w.k, base + c, &s.b[r][c]);
            if constexpr (GateUp)
                unpack<Q>(j < width ? weight_row<Q>(w, j + width) : nullptr,
                          j < width ? scale_row<Q>(w, j + width) : nullptr, w.k, base + c, &s.up[r][c]);
        }
        __syncthreads();
        if (small) {
            for (int c = small_k; c < gemm_k; c += ks) {
                float a = s.a[small_row][c];
                sparse_acc = fmaf(a, s.b[small_col][c], sparse_acc);
                if constexpr (GateUp) sparse_up = fmaf(a, s.up[small_col][c], sparse_up);
            }
        } else {
            #pragma unroll
            for (int c = 0; c < gemm_k; ++c) {
                float a0 = s.a[ty][c], a1 = s.a[ty + 8][c];
                float b0 = s.b[tx][c], b1 = s.b[tx + 16][c];
                acc[0][0] = fmaf(a0, b0, acc[0][0]);
                acc[0][1] = fmaf(a0, b1, acc[0][1]);
                acc[1][0] = fmaf(a1, b0, acc[1][0]);
                acc[1][1] = fmaf(a1, b1, acc[1][1]);
                if constexpr (GateUp) {
                    float u0 = s.up[tx][c], u1 = s.up[tx + 16][c];
                    up[0][0] = fmaf(a0, u0, up[0][0]);
                    up[0][1] = fmaf(a0, u1, up[0][1]);
                    up[1][0] = fmaf(a1, u0, up[1][0]);
                    up[1][1] = fmaf(a1, u1, up[1][1]);
                }
            }
        }
        __syncthreads();
    }
    if constexpr (Expert) {
        if (small) {
            for (int delta = ks / 2; delta > 0; delta /= 2) {
                sparse_acc += __shfl_down_sync(full_warp, sparse_acc, delta, ks);
                if constexpr (GateUp) sparse_up += __shfl_down_sync(full_warp, sparse_up, delta, ks);
            }
            int j = col + small_col;
            if (small_k == 0 && small_row < m && j < width) {
                float v = sparse_acc;
                if constexpr (GateUp) v = silu(v) * sparse_up;
                y[size_t(pairs[small_row]) * ldy + j] = v;
            }
            return;
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int i = ty + r * 8;
        if (i < m) {
            size_t output = row + i;
            if constexpr (Expert) output = pairs[i];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                int j = col + tx + c * 16;
                if (j < width) {
                    float v = acc[r][c];
                    if constexpr (GateUp) v = silu(v) * up[r][c];
                    float& out = y[output * ldy + j];
                    out = accumulate ? out + v : v;
                }
            }
        }
    }
}

template<int Q>
static __global__ void linear_gemm(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, bool accumulate, int ntiles) {
    __shared__ GemmScratch<false> s;
    int row = int(blockIdx.x / ntiles) * gemm_m;
    int col = int(blockIdx.x % ntiles) * gemm_n;
    tiled_gemm<Q, false, false>(x, ldx, w, y, ldy, min(gemm_m, m - row), row, col, w.n, accumulate, nullptr, 0, s);
}

static int blocks(size_t n, int per_block) {
    size_t count = (n + per_block - 1) / per_block;
    return int(count > 65535 ? 65535 : count);
}

template<int Q, int M, int Split>
static void launch_gemv(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, bool accumulate, cudaStream_t stream) {
    int tile = cache_width<Q, M, Split>(w.k);
    int pitch = staged_index<Q>(tile);
    int rows = gemv_warps / Split;
    linear_gemv<Q, M, Split><<<(w.n + rows - 1) / rows, gemv_threads, size_t(M) * pitch * sizeof(float), stream>>>(
        x, ldx, w, y, ldy, m, accumulate, tile, pitch);
}

template<int Q>
static void launch_linear(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, bool accumulate, cudaStream_t stream) {
    if (m == 1) {
        if (w.n <= 256 && w.k >= vector_tile<Q> * 4) launch_gemv<Q, 1, 4>(x, ldx, w, y, ldy, m, accumulate, stream);
        else if (w.n <= 1024 && w.k >= vector_tile<Q> * 2) launch_gemv<Q, 1, 2>(x, ldx, w, y, ldy, m, accumulate, stream);
        else launch_gemv<Q, 1, 1>(x, ldx, w, y, ldy, m, accumulate, stream);
    } else if (m <= 2) launch_gemv<Q, 2, 1>(x, ldx, w, y, ldy, m, accumulate, stream);
    else if (m <= 4) launch_gemv<Q, 4, 1>(x, ldx, w, y, ldy, m, accumulate, stream);
    else if (m <= 8) launch_gemv<Q, 8, 1>(x, ldx, w, y, ldy, m, accumulate, stream);
    else {
        int ntiles = (w.n + gemm_n - 1) / gemm_n;
        int grid = ((m + gemm_m - 1) / gemm_m) * ntiles;
        linear_gemm<Q><<<grid, gemv_threads, 0, stream>>>(x, ldx, w, y, ldy, m, accumulate, ntiles);
    }
}
template<int Q>
static __global__ void dequant_weight(ZfWeight w, float* out) {
    size_t count = size_t(w.n) * w.k;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += size_t(gridDim.x) * blockDim.x) {
        size_t r = i / w.k;
        out[i] = weight_value<Q>(weight_row<Q>(w, r), scale_row<Q>(w, r), int(i % w.k));
    }
}

// Scalar variants preserve arbitrary strides and ragged dimensions.
template<int V>
struct Pack {
    float v[V];
};

template<int V>
static __device__ __forceinline__ Pack<V> load_pack(const float* p) {
    if constexpr (V == 4) {
        float4 v = *reinterpret_cast<const float4*>(p);
        return {{v.x, v.y, v.z, v.w}};
    } else return {{*p}};
}

template<int V>
static __device__ __forceinline__ void store_pack(float* p, Pack<V> v) {
    if constexpr (V == 4) *reinterpret_cast<float4*>(p) = make_float4(v.v[0], v.v[1], v.v[2], v.v[3]);
    else *p = v.v[0];
}

constexpr int elem_tile = 256;
constexpr int elem_threads = 64;

static int row_tiles(int width) { return (width + elem_tile - 1) / elem_tile; }

template<int V>
static __global__ void embed(const uint16_t* table, const int32_t* tokens, int D, int streams, float* out, int tiles) {
    size_t t = blockIdx.x / tiles;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(D, base + elem_tile);
    const uint16_t* row = table + size_t(tokens[t]) * D;
    float* dst = out + t * streams * D;
    for (int d = base + threadIdx.x * V; d < end; d += blockDim.x * V) {
        Pack<V> v;
        if constexpr (V == 4) {
            uint2 packed = *reinterpret_cast<const uint2*>(row + d);
            v = {{bf16(uint16_t(packed.x)), bf16(uint16_t(packed.x >> 16)),
                  bf16(uint16_t(packed.y)), bf16(uint16_t(packed.y >> 16))}};
        } else v = {{bf16(row[d])}};
        for (int c = 0; c < streams; ++c) store_pack(dst + size_t(c) * D + d, v);
    }
}

template<int V>
static __global__ void scatter_mm_embeds_bf16(const uint16_t* mm_embeds, const int32_t* mm_rows, int D, int streams,
                                              float* out, int tiles) {
    size_t m = blockIdx.x / tiles;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(D, base + elem_tile);
    const uint16_t* row = mm_embeds + m * size_t(D);
    size_t dst_t = size_t(mm_rows[m]);
    float* dst = out + dst_t * streams * D;
    for (int d = base + threadIdx.x * V; d < end; d += blockDim.x * V) {
        Pack<V> v;
        if constexpr (V == 4) {
            uint2 packed = *reinterpret_cast<const uint2*>(row + d);
            v = {{bf16(uint16_t(packed.x)), bf16(uint16_t(packed.x >> 16)),
                  bf16(uint16_t(packed.y)), bf16(uint16_t(packed.y >> 16))}};
        } else {
            v = {{bf16(row[d])}};
        }
        for (int c = 0; c < streams; ++c) store_pack(dst + size_t(c) * D + d, v);
    }
}

template<int V>
static __global__ void embed_w4(const uint8_t* table_q, const uint16_t* table_scales, const int32_t* tokens,
                                int D, int streams, float* out, int tiles) {
    size_t t = blockIdx.x / tiles;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(D, base + elem_tile);
    size_t tok = size_t(tokens[t]);
    const uint8_t* row_q = table_q + tok * (size_t(D) / 2);
    const __half* row_s = reinterpret_cast<const __half*>(table_scales) + tok * (size_t(D) / 128);
    float* dst = out + t * streams * D;
    for (int d = base + threadIdx.x * V; d < end; d += blockDim.x * V) {
        Pack<V> v;
        float s = __half2float(row_s[d >> 7]);
        if constexpr (V == 4) {
            uint8_t b0 = row_q[d >> 1];
            uint8_t b1 = row_q[(d >> 1) + 1];
            v = {{float_nibble(b0) * s, float_nibble(b0 >> 4) * s,
                  float_nibble(b1) * s, float_nibble(b1 >> 4) * s}};
        } else {
            uint8_t b = row_q[d >> 1];
            v = {{float_nibble(b >> ((d & 1) * 4)) * s}};
        }
        for (int c = 0; c < streams; ++c) store_pack(dst + size_t(c) * D + d, v);
    }
}

template<int V>
static __global__ void embed_soft(const uint16_t* table, const int32_t* soft_ids, const float* soft_weights,
                                  int K, int D, int streams, float* out, int tiles) {
    size_t t = blockIdx.x / tiles;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(D, base + elem_tile);
    const int32_t* ids = soft_ids + t * K;
    const float* ws = soft_weights + t * K;
    float* dst = out + t * streams * D;
    for (int d = base + threadIdx.x * V; d < end; d += blockDim.x * V) {
        Pack<V> acc = {};
        for (int j = 0; j < K; ++j) {
            float w = ws[j];
            if (w == 0.0f) continue;
            const uint16_t* row = table + size_t(ids[j]) * D;
            if constexpr (V == 4) {
                uint2 packed = *reinterpret_cast<const uint2*>(row + d);
                acc.v[0] = fmaf(w, bf16(uint16_t(packed.x)), acc.v[0]);
                acc.v[1] = fmaf(w, bf16(uint16_t(packed.x >> 16)), acc.v[1]);
                acc.v[2] = fmaf(w, bf16(uint16_t(packed.y)), acc.v[2]);
                acc.v[3] = fmaf(w, bf16(uint16_t(packed.y >> 16)), acc.v[3]);
            } else {
                acc.v[0] = fmaf(w, bf16(row[d]), acc.v[0]);
            }
        }
        for (int c = 0; c < streams; ++c) store_pack(dst + size_t(c) * D + d, acc);
    }
}

template<int V>
static __global__ void embed_w4_soft(const uint8_t* table_q, const uint16_t* table_scales,
                                     const int32_t* soft_ids, const float* soft_weights,
                                     int K, int D, int streams, float* out, int tiles) {
    size_t t = blockIdx.x / tiles;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(D, base + elem_tile);
    const int32_t* ids = soft_ids + t * K;
    const float* ws = soft_weights + t * K;
    float* dst = out + t * streams * D;
    for (int d = base + threadIdx.x * V; d < end; d += blockDim.x * V) {
        Pack<V> acc = {};
        for (int j = 0; j < K; ++j) {
            float w = ws[j];
            if (w == 0.0f) continue;
            size_t tok = size_t(ids[j]);
            const uint8_t* row_q = table_q + tok * (size_t(D) / 2);
            const __half* row_s = reinterpret_cast<const __half*>(table_scales) + tok * (size_t(D) / 128);
            float s = w * __half2float(row_s[d >> 7]);
            if constexpr (V == 4) {
                uint8_t b0 = row_q[d >> 1];
                uint8_t b1 = row_q[(d >> 1) + 1];
                acc.v[0] = fmaf(s, float_nibble(b0), acc.v[0]);
                acc.v[1] = fmaf(s, float_nibble(b0 >> 4), acc.v[1]);
                acc.v[2] = fmaf(s, float_nibble(b1), acc.v[2]);
                acc.v[3] = fmaf(s, float_nibble(b1 >> 4), acc.v[3]);
            } else {
                uint8_t b = row_q[d >> 1];
                acc.v[0] = fmaf(s, float_nibble(b >> ((d & 1) * 4)), acc.v[0]);
            }
        }
        for (int c = 0; c < streams; ++c) store_pack(dst + size_t(c) * D + d, acc);
    }
}

template<int V>
static __global__ void rmsnorm(const float* x, int ldx, const float* w, int w_rows, float w_off, int dim, float eps,
                               float* y, int ldy) {
    size_t r = blockIdx.x;
    x += r * ldx;
    y += r * ldy;
    w += (r % w_rows) * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x * V; i < dim; i += blockDim.x * V) {
        Pack<V> a = load_pack<V>(x + i);
        #pragma unroll
        for (int j = 0; j < V; ++j) ss = fmaf(a.v[j], a.v[j], ss);
    }
    float inv = rsqrtf(block_sum<0>(ss) / float(dim) + eps);
    for (int i = threadIdx.x * V; i < dim; i += blockDim.x * V) {
        Pack<V> a = load_pack<V>(x + i), g = load_pack<V>(w + i);
        #pragma unroll
        for (int j = 0; j < V; ++j) a.v[j] = a.v[j] * inv * (g.v[j] + w_off);
        store_pack(y + i, a);
    }
}

// Single-pass RMSNorm for dim==2048: keeps 2 float4/thread in registers, writes both F32 and BF16.
static __global__ void rmsnorm_f32_bf16_d2048(const float* x, int ldx, const float* w, int w_rows, float w_off,
                                              float eps, float* y, int ldy, uint16_t* y_bf16, int ld_bf16) {
    size_t r = blockIdx.x;
    x += r * ldx;
    y += r * ldy;
    y_bf16 += r * ld_bf16;
    w += (r % w_rows) * 2048;
    const int i0 = threadIdx.x * 4;
    const int i1 = i0 + 1024;
    Pack<4> a0 = load_pack<4>(x + i0);
    Pack<4> a1 = load_pack<4>(x + i1);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        ss = fmaf(a0.v[j], a0.v[j], ss);
        ss = fmaf(a1.v[j], a1.v[j], ss);
    }
    float inv = rsqrtf(block_sum<0>(ss) * (1.0f / 2048.0f) + eps);
    Pack<4> g0 = load_pack<4>(w + i0);
    Pack<4> g1 = load_pack<4>(w + i1);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a0.v[j] = a0.v[j] * inv * (g0.v[j] + w_off);
        a1.v[j] = a1.v[j] * inv * (g1.v[j] + w_off);
    }
    store_pack(y + i0, a0);
    store_pack(y + i1, a1);
    __nv_bfloat162 lo0 = __floats2bfloat162_rn(a0.v[0], a0.v[1]);
    __nv_bfloat162 hi0 = __floats2bfloat162_rn(a0.v[2], a0.v[3]);
    __nv_bfloat162 lo1 = __floats2bfloat162_rn(a1.v[0], a1.v[1]);
    __nv_bfloat162 hi1 = __floats2bfloat162_rn(a1.v[2], a1.v[3]);
    uint2 b0{*reinterpret_cast<const uint32_t*>(&lo0), *reinterpret_cast<const uint32_t*>(&hi0)};
    uint2 b1{*reinterpret_cast<const uint32_t*>(&lo1), *reinterpret_cast<const uint32_t*>(&hi1)};
    *reinterpret_cast<uint2*>(y_bf16 + i0) = b0;
    *reinterpret_cast<uint2*>(y_bf16 + i1) = b1;
}
template<int V>
static __global__ void layernorm(const float* x, int ldx, const float* w, const float* b, int dim, float eps, float* y, int ldy) {
    size_t r = blockIdx.x;
    x += r * ldx;
    y += r * ldy;
    float sum = 0.0f;
    for (int i = threadIdx.x * V; i < dim; i += blockDim.x * V) {
        Pack<V> a = load_pack<V>(x + i);
        #pragma unroll
        for (int j = 0; j < V; ++j) sum += a.v[j];
    }
    float mean = block_sum<0>(sum) / float(dim);
    float ss = 0.0f;
    for (int i = threadIdx.x * V; i < dim; i += blockDim.x * V) {
        Pack<V> a = load_pack<V>(x + i);
        #pragma unroll
        for (int j = 0; j < V; ++j) {
            float d = a.v[j] - mean;
            ss = fmaf(d, d, ss);
        }
    }
    float inv = rsqrtf(block_sum<1>(ss) / float(dim) + eps);
    for (int i = threadIdx.x * V; i < dim; i += blockDim.x * V) {
        Pack<V> a = load_pack<V>(x + i), g = load_pack<V>(w + i), bias = load_pack<V>(b + i);
        #pragma unroll
        for (int j = 0; j < V; ++j) a.v[j] = (a.v[j] - mean) * inv * g.v[j] + bias.v[j];
        store_pack(y + i, a);
    }
}

template<int V>
static __global__ void silu_mul(const float* a, int lda, const float* b, int ldb, int n, float* y, int ldy,
                                uint16_t* y_bf16, int tiles) {
    size_t r = blockIdx.x / tiles;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(n, base + elem_tile);
    a += r * lda; b += r * ldb; y += r * ldy;
    uint16_t* yb = y_bf16 ? (y_bf16 + r * n) : nullptr;
    for (int i = base + threadIdx.x * V; i < end; i += blockDim.x * V) {
        Pack<V> av = load_pack<V>(a + i), bv = load_pack<V>(b + i);
        #pragma unroll
        for (int j = 0; j < V; ++j) av.v[j] = silu(av.v[j]) * bv.v[j];
        store_pack(y + i, av);
        if constexpr (V == 4) {
            if (yb) {
                __nv_bfloat162 lo = __floats2bfloat162_rn(av.v[0], av.v[1]);
                __nv_bfloat162 hi = __floats2bfloat162_rn(av.v[2], av.v[3]);
                *reinterpret_cast<uint2*>(yb + i) = uint2{
                    *reinterpret_cast<const uint32_t*>(&lo),
                    *reinterpret_cast<const uint32_t*>(&hi)};
            }
        } else if (yb) {
            yb[i] = __bfloat16_as_ushort(__float2bfloat16(av.v[0]));
        }
    }
}

template<int V>
static __global__ void axpy(const float* x, const float* z, float alpha, size_t n, float* y) {
    for (size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * V; i + V <= n; i += size_t(gridDim.x) * blockDim.x * V) {
        Pack<V> a = load_pack<V>(x + i), b = load_pack<V>(z + i);
        #pragma unroll
        for (int j = 0; j < V; ++j) a.v[j] = fmaf(alpha, b.v[j], a.v[j]);
        store_pack(y + i, a);
    }
    if constexpr (V == 4) {
        if (blockIdx.x == 0 && threadIdx.x < n % 4) {
            size_t i = n / 4 * 4 + threadIdx.x;
            y[i] = fmaf(alpha, z[i], x[i]);
        }
    }
}

static __global__ void gather_rows(const float* src, int ld_src, const int32_t* rows, int width, float* dst, int ld_dst) {
    const float* from = src + size_t(rows[blockIdx.x]) * ld_src;
    float* to = dst + size_t(blockIdx.x) * ld_dst;
    for (int i = threadIdx.x; i < width; i += blockDim.x) to[i] = from[i];
}

struct Candidate {
    float logit;
    int id;
};

static __device__ __forceinline__ Candidate better(Candidate a, Candidate b) {
    return b.logit > a.logit || (b.logit == a.logit && b.id < a.id) ? b : a;
}

static __device__ __forceinline__ Candidate warp_best(Candidate c) {
    for (int d = 16; d > 0; d /= 2) {
        Candidate other{__shfl_down_sync(full_warp, c.logit, d), __shfl_down_sync(full_warp, c.id, d)};
        c = better(c, other);
    }
    return c;
}
// In-warp bitonic compare/exchange. Sorting eight independent groups keeps
// only their eight best candidates; the second pass merges those 64 registers.
static __device__ __forceinline__ Candidate bitonic_step(Candidate c, int d, bool high) {
    Candidate other{__shfl_xor_sync(full_warp, c.logit, d), __shfl_xor_sync(full_warp, c.id, d)};
    Candidate winner = better(c, other);
    if (high) return winner;
    return winner.id == c.id ? other : c;
}

static __device__ __forceinline__ Candidate bitonic_sort(Candidate c, int first_size) {
    const int lane = threadIdx.x % 32;
    #pragma unroll
    for (int size = first_size; size <= 32; size *= 2) {
        for (int d = size / 2; d > 0; d /= 2) {
            bool high = ((lane & size) == 0) == ((lane & d) == 0);
            c = bitonic_step(c, d, high);
        }
    }
    return c;
}

static __global__ void router_top8(const float* logits, int ld, int n_experts, int top_k, int32_t* topk_idx, float* topk_w) {
    __shared__ Candidate best[64];
    int id = threadIdx.x, lane = id % 32, warp = id / 32;
    size_t t = blockIdx.x;
    zf_pdl_wait();
    Candidate c = id < n_experts ? Candidate{logits[t * ld + id], id} : Candidate{-CUDART_INF_F, INT_MAX};
    c = bitonic_sort(c, 2);
    if (lane < 8) best[warp * 8 + (warp & 1 ? 7 - lane : lane)] = c;
    __syncthreads();
    if (warp == 0) {
        Candidate a = bitonic_sort(best[lane], 16);
        Candidate b = bitonic_sort(best[lane + 32], 16);
        b = {__shfl_xor_sync(full_warp, b.logit, 31), __shfl_xor_sync(full_warp, b.id, 31)};
        c = better(a, b);
        for (int d = 16; d > 0; d /= 2) c = bitonic_step(c, d, (lane & d) == 0);
        // The full softmax denominator cancels exactly under top-k
        // renormalisation. Compute the remaining denominator in one warp.
        float maxv = __shfl_sync(full_warp, c.logit, 0);
        float p = lane < top_k ? expf(c.logit - maxv) : 0.0f;
        float sum = __shfl_sync(full_warp, warp_sum(p), 0);
        if (lane < top_k) {
            topk_idx[t * top_k + lane] = c.id;
            topk_w[t * top_k + lane] = p / sum;
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

static __global__ void router_topk(const float* logits, int ld, int n_experts, int top_k, int32_t* topk_idx, float* topk_w) {
    __shared__ Candidate best[warps], previous;
    __shared__ float selected[16];
    logits += size_t(blockIdx.x) * ld;
    topk_idx += size_t(blockIdx.x) * top_k;
    topk_w += size_t(blockIdx.x) * top_k;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    Candidate upper{CUDART_INF_F, -1};
    for (int j = 0; j < top_k; ++j) {
        Candidate c{-CUDART_INF_F, INT_MAX};
        for (int i = threadIdx.x; i < n_experts; i += blockDim.x) {
            float v = logits[i];
            if (v < upper.logit || (v == upper.logit && i > upper.id)) c = better(c, {v, i});
        }
        c = warp_best(c);
        if (lane == 0) best[warp] = c;
        __syncthreads();
        if (warp == 0) {
            c = warp_best(lane < warps ? best[lane] : Candidate{-CUDART_INF_F, INT_MAX});
            if (lane == 0) {
                previous = c;
                selected[j] = c.logit;
                topk_idx[j] = c.id;
            }
        }
        __syncthreads();
        upper = previous;
    }
    if (threadIdx.x == 0) {
        // The denominator of the full softmax cancels in the top-k renormalisation.
        float maxv = selected[0], sum = 0.0f;
        for (int j = 0; j < top_k; ++j) {
            selected[j] = expf(selected[j] - maxv);
            sum += selected[j];
        }
        for (int j = 0; j < top_k; ++j) topk_w[j] = selected[j] / sum;
    }
}

template<int Q, bool GateUp>
static __global__ void expert_gemv(const float* x, int ldx, const int32_t* topk_idx, int top_k, ZfExpertWeight stack,
                                    float* y, int width, int tiles, int tile, int pitch) {
    extern __shared__ float sx[];
    constexpr int stride = vector_tile<Q>;
    size_t pair = blockIdx.x / tiles;
    int row = int(blockIdx.x % tiles) * gemv_warps + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    const float* input = x + (GateUp ? pair / top_k : pair) * ldx;
    ZfWeight w = expert_weight<Q>(stack, topk_idx[pair]);
    const uint8_t* wr = row < width ? weight_row<Q>(w, row) : nullptr;
    const __half* sr = row < width ? scale_row<Q>(w, row) : nullptr;
    const uint8_t* up = nullptr;
    const __half* up_scale = nullptr;
    if constexpr (GateUp) {
        if (row < width) {
            up = weight_row<Q>(w, row + width);
            up_scale = scale_row<Q>(w, row + width);
        }
    }
    float acc[1] = {}, u[1] = {};
    for (int base = 0; base < w.k; base += tile) {
        for (int i = threadIdx.x; i < tile; i += blockDim.x)
            sx[staged_index<Q>(i)] = base + i < w.k ? input[base + i] : 0.0f;
        __syncthreads();
        if (row < width) {
            for (int c = lane * chunk_width<Q>; c < tile; c += stride) {
                int off = staged_index<Q>(c);
                dot_chunk<Q, 1>(wr, sr, w.k, base + c, sx, pitch, off, acc);
                if constexpr (GateUp) dot_chunk<Q, 1>(up, up_scale, w.k, base + c, sx, pitch, off, u);
            }
        }
        if (base + tile < w.k) __syncthreads();
    }
    if (row < width) {
        float s = warp_sum(acc[0]);
        if constexpr (GateUp) s = silu(s) * warp_sum(u[0]);
        if (lane == 0) y[pair * width + row] = s;
    }
}

constexpr int route_window = 1024;

// Group routed pairs by expert in bounded windows without a host sort,
// auxiliary workspace, atomics, or an additional launch. Stable compaction
// gives each pair its original output slot and reproducible GEMM tiling.
template<int Q, bool GateUp>
static __global__ void expert_gemm(const float* x, int ldx, const int32_t* topk_idx, int pair_count, int top_k,
                                  ZfExpertWeight stack, float* y, int width, int tiles) {
    __shared__ GemmScratch<GateUp> s;
    __shared__ unsigned masks[route_window / 32];
    __shared__ int prefix[route_window / 32], pairs[route_window], count;
    int col = int(blockIdx.x % tiles) * gemm_n;
    int group = int(blockIdx.x / tiles);
    int expert = group % stack.n_experts;
    int base = group / stack.n_experts * route_window;
    int size = min(route_window, pair_count - base);
    int chunks = (size + 31) / 32;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int c = warp; c < chunks; c += gemv_warps) {
        int i = c * 32 + lane;
        unsigned mask = __ballot_sync(full_warp, i < size && topk_idx[base + i] == expert);
        if (lane == 0) masks[c] = mask;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int n = 0;
        for (int c = 0; c < chunks; ++c) {
            prefix[c] = n;
            n += __popc(masks[c]);
        }
        count = n;
    }
    __syncthreads();
    if (count == 0) return;
    for (int c = warp; c < chunks; c += gemv_warps) {
        unsigned mask = masks[c], bit = 1u << lane;
        if (mask & bit) pairs[prefix[c] + __popc(mask & (bit - 1))] = base + c * 32 + lane;
    }
    __syncthreads();
    ZfWeight w = expert_weight<Q>(stack, expert);
    for (int i = 0; i < count; i += gemm_m) {
        tiled_gemm<Q, true, GateUp>(x, ldx, w, y, width, min(gemm_m, count - i), 0, col, width, false, pairs + i, top_k, s);
    }
}

static __device__ __forceinline__ float warp_max_f(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor_sync(full_warp, v, d));
    return v;
}

static __device__ __forceinline__ float block_max_256(float v) {
    __shared__ float sm[8];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_max_f(v);
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float out = (lane < 8) ? sm[lane] : 0.0f;
        out = warp_max_f(out);
        if (lane == 0) sm[0] = out;
    }
    __syncthreads();
    return sm[0];
}

template<int M>
static __device__ __forceinline__ void dot_w4_16b_f162(uint4 packed, float s, const __half2* sx, int row_stride,
                                                       const float* tok_scales, float* acc) {
    uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    const uint32_t bias_bits = 0x64086408u; // (1032.0h, 1032.0h) = 1024 + 8 (exact 10-bit FP16 mantissa)
    const __half2 bias = *reinterpret_cast<const __half2*>(&bias_bits);
    __half2 ga[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) ga[r] = __float2half2_rn(0.0f);
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t u = words[wi] ^ 0x88888888u;
        int base_p = wi * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t bits = ((u >> (j * 4)) & 0x000F000Fu) | 0x64006400u;
            __half2 wv = __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
            int idx = base_p + j;
            #pragma unroll
            for (int r = 0; r < M; ++r) ga[r] = __hfma2(wv, sx[r * row_stride + idx], ga[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < M; ++r) {
        float2 f2 = __half22float2(ga[r]);
        float sc = tok_scales ? (s * tok_scales[r]) : s;
        acc[r] = fmaf(sc, f2.x + f2.y, acc[r]);
    }
}

// Specialized W4G128 k=512 down-proj: 16 half-warps x 16 lanes = 16 output rows/CTA, overflow-proof FP16x2 SIMD.
static __global__ void expert_gemv_w4_k512(const float* x, int ldx, const int32_t* topk_idx,
                                           ZfExpertWeight stack, float* y, int width, int tiles) {
    __shared__ __half2 sx[16 * 17];
    int pair = int(blockIdx.x) / tiles;
    int tile_idx = int(blockIdx.x) % tiles;
    int h_warp = threadIdx.x >> 4;
    int h_lane = threadIdx.x & 15;
    int row = tile_idx * 16 + h_warp;
    const float* xp_in = x + size_t(pair) * ldx;
    int p = threadIdx.x;
    int chunk = p >> 4;
    int in_c = p & 15;
    int c0 = chunk * 32 + (in_c >> 2) * 8 + (in_c & 3);
    zf_pdl_wait();
    float v0 = xp_in[c0], v1 = xp_in[c0 + 4];
    float amax = block_max_256(fmaxf(fabsf(v0), fabsf(v1)));
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    sx[chunk * 17 + in_c] = __floats2half2_rn(v0 * x_inv, v1 * x_inv);
    __syncthreads();
    float acc = 0.0f;
    if (row < width) {
        int expert = topk_idx[pair];
        ZfWeight w = expert_weight<ZF_Q_W4G128>(stack, expert);
        const uint8_t* wr = weight_row<ZF_Q_W4G128>(w, row);
        const __half* sr = scale_row<ZF_Q_W4G128>(w, row);
        uint4 packed = *reinterpret_cast<const uint4*>(wr + h_lane * 16);
        float s = __half2float(sr[h_lane >> 2]) * x_scale;
        dot_w4_16b_f162<1>(packed, s, sx + h_lane * 17, 0, nullptr, &acc);
    }
    #pragma unroll
    for (int d = 8; d > 0; d >>= 1) acc += __shfl_down_sync(full_warp, acc, d, 16);
    if (row < width && h_lane == 0) y[size_t(pair) * width + row] = acc;
    zf_pdl_trigger();
}

// Specialized W4G128 k=2048 gate_up+SiLU: 8 warps = 8 output rows/CTA, overflow-proof FP16x2 SIMD.
static __global__ void expert_gemv_w4_k2048_gateup(const float* x, int ldx, const int32_t* topk_idx, int top_k,
                                                   ZfExpertWeight stack, float* y, int width, int tiles) {
    __shared__ __half2 sx[64 * 17];
    int pair = int(blockIdx.x) / tiles;
    int tile_idx = int(blockIdx.x) % tiles;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile_idx * 8 + warp;
    const float* xp_in = x + size_t(pair / top_k) * ldx;
    float v0[4], v1[4];
    float lmax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = threadIdx.x + k * 256;
        int chunk = p >> 4;
        int in_c = p & 15;
        int c0 = chunk * 32 + (in_c >> 2) * 8 + (in_c & 3);
        v0[k] = xp_in[c0];
        v1[k] = xp_in[c0 + 4];
        lmax = fmaxf(lmax, fmaxf(fabsf(v0[k]), fabsf(v1[k])));
    }
    float amax = block_max_256(lmax);
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = threadIdx.x + k * 256;
        int chunk = p >> 4;
        int in_c = p & 15;
        sx[chunk * 17 + in_c] = __floats2half2_rn(v0[k] * x_inv, v1[k] * x_inv);
    }
    __syncthreads();
    zf_pdl_wait();
    float ga = 0.0f, ua = 0.0f;
    if (row < width) {
        int expert = topk_idx[pair];
        ZfWeight w = expert_weight<ZF_Q_W4G128>(stack, expert);
        const uint8_t* gr = weight_row<ZF_Q_W4G128>(w, row);
        const __half* gs = scale_row<ZF_Q_W4G128>(w, row);
        const uint8_t* ur = weight_row<ZF_Q_W4G128>(w, row + width);
        const __half* us = scale_row<ZF_Q_W4G128>(w, row + width);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int chunk = it * 32 + lane;
            const __half2* sp = sx + chunk * 17;
            uint4 gp = *reinterpret_cast<const uint4*>(gr + chunk * 16);
            dot_w4_16b_f162<1>(gp, __half2float(gs[chunk >> 2]) * x_scale, sp, 0, nullptr, &ga);
            uint4 up = *reinterpret_cast<const uint4*>(ur + chunk * 16);
            dot_w4_16b_f162<1>(up, __half2float(us[chunk >> 2]) * x_scale, sp, 0, nullptr, &ua);
        }
    }
    ga = warp_sum(ga);
    ua = warp_sum(ua);
    if (row < width && lane == 0) y[size_t(pair) * width + row] = silu(ga) * ua;
    zf_pdl_trigger();
}

// --- Blackwell FP16x2 SIMD W2G128 (centered {-3,-1,+1,+3}) and W3G128 MoE kernels ---

template<int M>
static __device__ __forceinline__ void dot_w2_16b_f162(uint4 packed, float s, const __half2* sx, int row_stride,
                                                       const float* tok_scales, float* acc) {
    uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    const uint32_t bias_bits = 0x64036403u; // (1027.0h, 1027.0h) = 1024 + 3
    const __half2 bias = *reinterpret_cast<const __half2*>(&bias_bits);
    __half2 ga[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) ga[r] = __float2half2_rn(0.0f);
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        uint32_t w32 = words[wi];
        int base_p = wi * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t bits = (((w32 >> (j * 2)) & 0x00030003u) << 1) | 0x64006400u;
            __half2 wv = __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
            int idx = base_p + j;
            #pragma unroll
            for (int r = 0; r < M; ++r) ga[r] = __hfma2(wv, sx[r * row_stride + idx], ga[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < M; ++r) {
        float2 f2 = __half22float2(ga[r]);
        float sc = tok_scales ? (s * tok_scales[r]) : s;
        acc[r] = fmaf(sc, f2.x + f2.y, acc[r]);
    }
}

// Coalesced 4-lane load of 128 x 3-bit weights (3 x uint4 = 48 B -> 32 weights/lane in (a,b,c)).
// Caller must keep all 32 warp lanes active across the __shfl_up_sync.
template<bool StreamLoad>
static __device__ __forceinline__ void load_w3_lane(const uint8_t* row, int group,
                                                    uint32_t& a, uint32_t& b, uint32_t& c) {
    int slot = group & 3;
    const uint4* start = reinterpret_cast<const uint4*>(row) + (group >> 2) * 3;
    const uint4* ptr = start + (slot == 3 ? 2 : slot);
    uint4 v = StreamLoad ? zf_ld_stream_u4(ptr) : *ptr;
    uint32_t prev_w = __shfl_up_sync(full_warp, v.w, 1);
    uint32_t prev_z = __shfl_up_sync(full_warp, v.z, 1);
    a = (slot == 0) ? v.x : (slot == 1) ? prev_w : (slot == 2) ? prev_z : v.y;
    b = (slot == 0) ? v.y : (slot == 1) ? v.x    : (slot == 2) ? prev_w : v.z;
    c = (slot == 0) ? v.z : (slot == 1) ? v.y    : (slot == 2) ? v.x    : v.w;
}

template<int M>
static __device__ __forceinline__ void dot_w3_32_f162(uint32_t a, uint32_t b, uint32_t c, float s,
                                                      const __half2* sx, int row_stride,
                                                      const float* tok_scales, float* acc) {
    const uint32_t bias_bits = 0x64046404u; // (1028.0h, 1028.0h) = 1024 + 4
    const __half2 bias = *reinterpret_cast<const __half2*>(&bias_bits);
    __half2 ga[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) ga[r] = __float2half2_rn(0.0f);
    auto step = [&](uint32_t t, int p) {
        uint32_t bits = 0x64006400u | (t & 7u) | ((t & 0x38u) << 13);
        __half2 wv = __hsub2(*reinterpret_cast<const __half2*>(&bits), bias);
        #pragma unroll
        for (int r = 0; r < M; ++r) ga[r] = __hfma2(wv, sx[r * row_stride + p], ga[r]);
    };
    step(a, 0);
    step(a >> 6, 1);
    step(a >> 12, 2);
    step(a >> 18, 3);
    step(a >> 24, 4);
    step((a >> 30) | (b << 2), 5);
    step(b >> 4, 6);
    step(b >> 10, 7);
    step(b >> 16, 8);
    step(b >> 22, 9);
    step((b >> 28) | (c << 4), 10);
    step(c >> 2, 11);
    step(c >> 8, 12);
    step(c >> 14, 13);
    step(c >> 20, 14);
    step(c >> 26, 15);
    #pragma unroll
    for (int r = 0; r < M; ++r) {
        float2 f2 = __half22float2(ga[r]);
        float sc = tok_scales ? (s * tok_scales[r]) : s;
        acc[r] = fmaf(sc, f2.x + f2.y, acc[r]);
    }
}

// Specialized W2G128 k=512 down-proj: 32 quarter-warps x 8 lanes = 32 output rows/CTA.
static __global__ void expert_gemv_w2_k512(const float* x, int ldx, const int32_t* topk_idx,
                                           ZfExpertWeight stack, float* y, int width, int tiles) {
    __shared__ __half2 sx[8 * 33];
    int pair = int(blockIdx.x) / tiles;
    int tile_idx = int(blockIdx.x) % tiles;
    int q_warp = threadIdx.x >> 3;
    int q_lane = threadIdx.x & 7;
    int row = tile_idx * 32 + q_warp;
    const float* xp_in = x + size_t(pair) * ldx;
    int p = threadIdx.x;
    int chunk = p >> 5;
    int in_c = p & 31;
    int c0 = chunk * 64 + (in_c >> 3) * 16 + (in_c & 7);
    zf_pdl_wait();
    float v0 = xp_in[c0], v1 = xp_in[c0 + 8];
    float amax = block_max_256(fmaxf(fabsf(v0), fabsf(v1)));
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    sx[chunk * 33 + in_c] = __floats2half2_rn(v0 * x_inv, v1 * x_inv);
    __syncthreads();
    float acc = 0.0f;
    if (row < width) {
        int expert = topk_idx[pair];
        ZfWeight w = expert_weight<ZF_Q_W2G128>(stack, expert);
        const uint8_t* wr = weight_row<ZF_Q_W2G128>(w, row);
        const __half* sr = scale_row<ZF_Q_W2G128>(w, row);
        uint4 packed = *reinterpret_cast<const uint4*>(wr + q_lane * 16);
        float s = __half2float(sr[q_lane >> 1]) * x_scale;
        dot_w2_16b_f162<1>(packed, s, sx + q_lane * 33, 0, nullptr, &acc);
    }
    #pragma unroll
    for (int d = 4; d > 0; d >>= 1) acc += __shfl_down_sync(full_warp, acc, d, 8);
    if (row < width && q_lane == 0) y[size_t(pair) * width + row] = acc;
    zf_pdl_trigger();
}

// Specialized W2G128 k=2048 gate_up+SiLU: 8 warps = 8 output rows/CTA; 1 uint4/lane covers all 2048 cols!
static __global__ void expert_gemv_w2_k2048_gateup(const float* x, int ldx, const int32_t* topk_idx, int top_k,
                                                   ZfExpertWeight stack, float* y, int width, int tiles) {
    __shared__ __half2 sx[32 * 33];
    int pair = int(blockIdx.x) / tiles;
    int tile_idx = int(blockIdx.x) % tiles;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile_idx * 8 + warp;
    const float* xp_in = x + size_t(pair / top_k) * ldx;
    float v0[4], v1[4];
    float lmax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = threadIdx.x + k * 256;
        int chunk = p >> 5;
        int in_c = p & 31;
        int c0 = chunk * 64 + (in_c >> 3) * 16 + (in_c & 7);
        v0[k] = xp_in[c0];
        v1[k] = xp_in[c0 + 8];
        lmax = fmaxf(lmax, fmaxf(fabsf(v0[k]), fabsf(v1[k])));
    }
    float amax = block_max_256(lmax);
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = threadIdx.x + k * 256;
        int chunk = p >> 5;
        int in_c = p & 31;
        sx[chunk * 33 + in_c] = __floats2half2_rn(v0[k] * x_inv, v1[k] * x_inv);
    }
    __syncthreads();
    zf_pdl_wait();
    float ga = 0.0f, ua = 0.0f;
    if (row < width) {
        int expert = topk_idx[pair];
        ZfWeight w = expert_weight<ZF_Q_W2G128>(stack, expert);
        const uint8_t* gr = weight_row<ZF_Q_W2G128>(w, row);
        const __half* gs = scale_row<ZF_Q_W2G128>(w, row);
        const uint8_t* ur = weight_row<ZF_Q_W2G128>(w, row + width);
        const __half* us = scale_row<ZF_Q_W2G128>(w, row + width);
        const __half2* sp = sx + lane * 33;
        uint4 gp = *reinterpret_cast<const uint4*>(gr + lane * 16);
        dot_w2_16b_f162<1>(gp, __half2float(gs[lane >> 1]) * x_scale, sp, 0, nullptr, &ga);
        uint4 up = *reinterpret_cast<const uint4*>(ur + lane * 16);
        dot_w2_16b_f162<1>(up, __half2float(us[lane >> 1]) * x_scale, sp, 0, nullptr, &ua);
    }
    ga = warp_sum(ga);
    ua = warp_sum(ua);
    if (row < width && lane == 0) y[size_t(pair) * width + row] = silu(ga) * ua;
    zf_pdl_trigger();
}

// Specialized W3G128 k=512 down-proj: 16 half-warps x 16 lanes = 16 output rows/CTA, FP16x2 SIMD.
static __global__ void expert_gemv_w3_k512(const float* x, int ldx, const int32_t* topk_idx,
                                           ZfExpertWeight stack, float* y, int width, int tiles) {
    __shared__ __half2 sx[16 * 17];
    int pair = int(blockIdx.x) / tiles;
    int tile_idx = int(blockIdx.x) % tiles;
    int h_warp = threadIdx.x >> 4;
    int h_lane = threadIdx.x & 15;
    int row = tile_idx * 16 + h_warp;
    const float* xp_in = x + size_t(pair) * ldx;
    int p = threadIdx.x;
    int chunk = p >> 4;
    int in_c = p & 15;
    int c0 = chunk * 32 + in_c * 2;
    zf_pdl_wait();
    float v0 = xp_in[c0], v1 = xp_in[c0 + 1];
    float amax = block_max_256(fmaxf(fabsf(v0), fabsf(v1)));
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    sx[chunk * 17 + in_c] = __floats2half2_rn(v0 * x_inv, v1 * x_inv);
    __syncthreads();
    int expert = topk_idx[pair];
    ZfWeight w = expert_weight<ZF_Q_W3G128>(stack, expert);
    int safe_row = row < width ? row : 0;
    const uint8_t* wr = weight_row<ZF_Q_W3G128>(w, safe_row);
    const __half* sr = scale_row<ZF_Q_W3G128>(w, safe_row);
    uint32_t a, b, c;
    load_w3_lane<false>(wr, h_lane, a, b, c);
    float acc = 0.0f;
    if (row < width) {
        float s = __half2float(sr[h_lane >> 2]) * x_scale;
        dot_w3_32_f162<1>(a, b, c, s, sx + h_lane * 17, 0, nullptr, &acc);
    }
    #pragma unroll
    for (int d = 8; d > 0; d >>= 1) acc += __shfl_down_sync(full_warp, acc, d, 16);
    if (row < width && h_lane == 0) y[size_t(pair) * width + row] = acc;
    zf_pdl_trigger();
}

// Specialized W3G128 k=2048 gate_up+SiLU: 8 warps = 8 output rows/CTA, FP16x2 SIMD.
static __global__ void expert_gemv_w3_k2048_gateup(const float* x, int ldx, const int32_t* topk_idx, int top_k,
                                                   ZfExpertWeight stack, float* y, int width, int tiles) {
    __shared__ __half2 sx[64 * 17];
    int pair = int(blockIdx.x) / tiles;
    int tile_idx = int(blockIdx.x) % tiles;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile_idx * 8 + warp;
    const float* xp_in = x + size_t(pair / top_k) * ldx;
    float v0[4], v1[4];
    float lmax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = threadIdx.x + k * 256;
        int chunk = p >> 4;
        int in_c = p & 15;
        int c0 = chunk * 32 + in_c * 2;
        v0[k] = xp_in[c0];
        v1[k] = xp_in[c0 + 1];
        lmax = fmaxf(lmax, fmaxf(fabsf(v0[k]), fabsf(v1[k])));
    }
    float amax = block_max_256(lmax);
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = threadIdx.x + k * 256;
        int chunk = p >> 4;
        int in_c = p & 15;
        sx[chunk * 17 + in_c] = __floats2half2_rn(v0[k] * x_inv, v1[k] * x_inv);
    }
    __syncthreads();
    zf_pdl_wait();
    int expert = topk_idx[pair];
    ZfWeight w = expert_weight<ZF_Q_W3G128>(stack, expert);
    int safe_row = row < width ? row : 0;
    const uint8_t* gr = weight_row<ZF_Q_W3G128>(w, safe_row);
    const __half* gs = scale_row<ZF_Q_W3G128>(w, safe_row);
    const uint8_t* ur = weight_row<ZF_Q_W3G128>(w, safe_row + width);
    const __half* us = scale_row<ZF_Q_W3G128>(w, safe_row + width);
    float ga = 0.0f, ua = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int chunk = it * 32 + lane;
        uint32_t ga0, gb0, gc0, ua0, ub0, uc0;
        load_w3_lane<false>(gr, chunk, ga0, gb0, gc0);
        load_w3_lane<false>(ur, chunk, ua0, ub0, uc0);
        if (row < width) {
            const __half2* sp = sx + chunk * 17;
            dot_w3_32_f162<1>(ga0, gb0, gc0, __half2float(gs[chunk >> 2]) * x_scale, sp, 0, nullptr, &ga);
            dot_w3_32_f162<1>(ua0, ub0, uc0, __half2float(us[chunk >> 2]) * x_scale, sp, 0, nullptr, &ua);
        }
    }
    ga = warp_sum(ga);
    ua = warp_sum(ua);
    if (row < width && lane == 0) y[size_t(pair) * width + row] = silu(ga) * ua;
    zf_pdl_trigger();
}

template<int Q, bool GateUp>
static void launch_expert_format(const float* x, int ldx, int T, const int32_t* topk_idx, int top_k,
                                ZfExpertWeight w, float* y, int width, cudaStream_t stream) {
    int pairs = T * top_k;
    if constexpr (Q == ZF_Q_W4G128 || Q == ZF_Q_W3G128 || Q == ZF_Q_W2G128) {
        if (pairs < w.n_experts * 2 && aligned16(w.data)) {
            if constexpr (!GateUp) {
                if (w.k == 512) {
                    if constexpr (Q == ZF_Q_W4G128) {
                        int tiles = (width + 15) / 16;
                        zf_launch_pdl(pairs * tiles, 256, 0, stream, expert_gemv_w4_k512, x, ldx, topk_idx, w, y, width, tiles);
                    } else if constexpr (Q == ZF_Q_W3G128) {
                        int tiles = (width + 15) / 16;
                        zf_launch_pdl(pairs * tiles, 256, 0, stream, expert_gemv_w3_k512, x, ldx, topk_idx, w, y, width, tiles);
                    } else {
                        int tiles = (width + 31) / 32;
                        zf_launch_pdl(pairs * tiles, 256, 0, stream, expert_gemv_w2_k512, x, ldx, topk_idx, w, y, width, tiles);
                    }
                    return;
                }
            } else {
                if (w.k == 2048) {
                    int tiles = (width + 7) / 8;
                    if constexpr (Q == ZF_Q_W4G128) {
                        zf_launch_pdl(pairs * tiles, 256, 0, stream, expert_gemv_w4_k2048_gateup, x, ldx, topk_idx, top_k, w, y, width, tiles);
                    } else if constexpr (Q == ZF_Q_W3G128) {
                        zf_launch_pdl(pairs * tiles, 256, 0, stream, expert_gemv_w3_k2048_gateup, x, ldx, topk_idx, top_k, w, y, width, tiles);
                    } else {
                        zf_launch_pdl(pairs * tiles, 256, 0, stream, expert_gemv_w2_k2048_gateup, x, ldx, topk_idx, top_k, w, y, width, tiles);
                    }
                    return;
                }
            }
        }
    }
    // Switch to expert-grouped GEMM only once average occupancy is high (>= 2 tok/expert for W4).
    if (pairs >= (Q == ZF_Q_W4G128 ? w.n_experts * 2 : w.n_experts)) {
        int tiles = (width + gemm_n - 1) / gemm_n;
        int grid = ((pairs + route_window - 1) / route_window) * w.n_experts * tiles;
        expert_gemm<Q, GateUp><<<grid, gemv_threads, 0, stream>>>(x, ldx, topk_idx, pairs, top_k, w, y, width, tiles);
    } else {
        int tiles = (width + gemv_warps - 1) / gemv_warps;
        int tile = cache_width<Q, 1, 1>(w.k);
        int pitch = staged_index<Q>(tile);
        expert_gemv<Q, GateUp><<<pairs * tiles, gemv_threads, pitch * sizeof(float), stream>>>(
            x, ldx, topk_idx, top_k, w, y, width, tiles, tile, pitch);
    }
}

// Single-CTA GPU expert grouping: compacts `pairs` routed (token, slot) entries into `u_num[0]`
// unique active experts so each active expert weight is loaded from GDDR7 once across all tokens.
static __global__ void moe_group_experts_kernel(const int32_t* topk_idx, int pairs, int n_experts,
                                                int32_t* u_exp, int32_t* u_off, int32_t* u_cnt,
                                                int32_t* u_pairs, int32_t* u_num) {
    __shared__ uint32_t cnt[256];
    __shared__ uint32_t cur[256];
    __shared__ uint32_t warp_act[8];
    __shared__ uint32_t warp_cnt[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    cnt[tid] = 0;
    __syncthreads();
    zf_pdl_wait();
    for (int p = tid; p < pairs; p += 256) {
        int e = topk_idx[p];
        if (e >= 0 && e < n_experts) atomicAdd(&cnt[e], 1u);
    }
    __syncthreads();

    uint32_t c = (tid < n_experts) ? cnt[tid] : 0u;
    uint32_t a = (c > 0u) ? 1u : 0u;

    // Inclusive warp scan for both active flag and pair count
    uint32_t sa = a, sc = c;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        uint32_t pa = __shfl_up_sync(full_warp, sa, d);
        uint32_t pc = __shfl_up_sync(full_warp, sc, d);
        if (lane >= d) { sa += pa; sc += pc; }
    }
    if (lane == 31) {
        warp_act[warp] = sa;
        warp_cnt[warp] = sc;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t wa = (lane < 8) ? warp_act[lane] : 0u;
        uint32_t wc = (lane < 8) ? warp_cnt[lane] : 0u;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            uint32_t pa = __shfl_up_sync(full_warp, wa, d);
            uint32_t pc = __shfl_up_sync(full_warp, wc, d);
            if (lane >= d) { wa += pa; wc += pc; }
        }
        if (lane < 8) {
            warp_act[lane] = wa;
            warp_cnt[lane] = wc;
        }
    }
    __syncthreads();
    uint32_t base_a = (warp > 0) ? warp_act[warp - 1] : 0u;
    uint32_t base_c = (warp > 0) ? warp_cnt[warp - 1] : 0u;
    uint32_t ex_a = base_a + sa - a;
    uint32_t ex_c = base_c + sc - c;
    if (c > 0u) {
        u_exp[ex_a] = tid;
        u_off[ex_a] = int32_t(ex_c);
        u_cnt[ex_a] = int32_t(c);
        cur[tid] = ex_c;
    }
    if (tid == 255) {
        *u_num = int32_t(warp_act[7]);
    }
    __syncthreads();
    for (int p = tid; p < pairs; p += 256) {
        int e = topk_idx[p];
        if (e >= 0 && e < n_experts) {
            uint32_t dst = atomicAdd(&cur[e], 1u);
            u_pairs[dst] = p;
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Grouped multi-token expert GEMV: loads each unique active expert weight once per <=4 routed tokens.
// Grid is static `min(pairs, n_experts) * tiles` so CUDA Graph capture works for any dynamic routing.
template<int Q, bool GateUp>
static __global__ void expert_gemv_grouped(const float* x, int ldx, int top_k, ZfExpertWeight stack,
                                           const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                           const int32_t* u_pairs, const int32_t* u_num,
                                           float* y, int width, int tiles, int tile, int pitch) {
    int u = int(blockIdx.x / tiles);
    if (u >= *u_num) return;
    extern __shared__ float sx[];
    constexpr int stride = vector_tile<Q>;
    int row = int(blockIdx.x % tiles) * gemv_warps + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    ZfWeight w = expert_weight<Q>(stack, u_exp[u]);
    const uint8_t* wr = row < width ? weight_row<Q>(w, row) : nullptr;
    const __half* sr = row < width ? scale_row<Q>(w, row) : nullptr;
    const uint8_t* up = nullptr;
    const __half* up_scale = nullptr;
    if constexpr (GateUp) {
        if (row < width) {
            up = weight_row<Q>(w, row + width);
            up_scale = scale_row<Q>(w, row + width);
        }
    }
    int off0 = u_off[u];
    int cnt = u_cnt[u];
    for (int base_m = 0; base_m < cnt; base_m += 4) {
        int m_cur = min(4, cnt - base_m);
        int p_ids[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) p_ids[r] = r < m_cur ? u_pairs[off0 + base_m + r] : 0;
        float acc[4] = {}, uv[4] = {};
        for (int base = 0; base < w.k; base += tile) {
            for (int i = threadIdx.x; i < m_cur * tile; i += blockDim.x) {
                int r = i / tile, c = i % tile;
                size_t in_row = GateUp ? size_t(p_ids[r] / top_k) : size_t(p_ids[r]);
                sx[r * pitch + staged_index<Q>(c)] = (base + c < w.k) ? x[in_row * ldx + base + c] : 0.0f;
            }
            __syncthreads();
            if (row < width) {
                if (m_cur == 1) {
                    for (int c = lane * chunk_width<Q>; c < tile; c += stride) {
                        int off = staged_index<Q>(c);
                        dot_chunk<Q, 1>(wr, sr, w.k, base + c, sx, pitch, off, acc);
                        if constexpr (GateUp) dot_chunk<Q, 1>(up, up_scale, w.k, base + c, sx, pitch, off, uv);
                    }
                } else if (m_cur == 2) {
                    for (int c = lane * chunk_width<Q>; c < tile; c += stride) {
                        int off = staged_index<Q>(c);
                        dot_chunk<Q, 2>(wr, sr, w.k, base + c, sx, pitch, off, acc);
                        if constexpr (GateUp) dot_chunk<Q, 2>(up, up_scale, w.k, base + c, sx, pitch, off, uv);
                    }
                } else if (m_cur == 3) {
                    for (int c = lane * chunk_width<Q>; c < tile; c += stride) {
                        int off = staged_index<Q>(c);
                        dot_chunk<Q, 3>(wr, sr, w.k, base + c, sx, pitch, off, acc);
                        if constexpr (GateUp) dot_chunk<Q, 3>(up, up_scale, w.k, base + c, sx, pitch, off, uv);
                    }
                } else {
                    for (int c = lane * chunk_width<Q>; c < tile; c += stride) {
                        int off = staged_index<Q>(c);
                        dot_chunk<Q, 4>(wr, sr, w.k, base + c, sx, pitch, off, acc);
                        if constexpr (GateUp) dot_chunk<Q, 4>(up, up_scale, w.k, base + c, sx, pitch, off, uv);
                    }
                }
            }
            if (base + tile < w.k) __syncthreads();
        }
        if (row < width) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (r < m_cur) {
                    float g = warp_sum(acc[r]);
                    float u_val = GateUp ? warp_sum(uv[r]) : 0.0f;
                    if (lane == 0) y[size_t(p_ids[r]) * width + row] = GateUp ? silu(g) * u_val : g;
                }
            }
        }
        if (base_m + 4 < cnt) __syncthreads();
    }
}

// Low-smem (8.50 KiB) grouped W4G128 k=512 down-proj: M<=8 tokens share one weight load via overflow-proof FP16x2 SIMD.
static __global__ void expert_gemv_w4_k512_g8(const float* x, int ldx, ZfExpertWeight stack,
                                              const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                              const int32_t* u_pairs, const int32_t* u_num,
                                              float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 16 * 17;
    __shared__ __half2 sx[8 * ROW_STRIDE];
    __shared__ float tok_scales[8];
    int tile_idx = int(blockIdx.x) % tiles;
    int h_warp = threadIdx.x >> 4;
    int h_lane = threadIdx.x & 15;
    int w_id = threadIdx.x >> 5;
    int w_lane = threadIdx.x & 31;
    int row = tile_idx * 16 + h_warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W4G128>(stack, expert);
    const uint8_t* wr = row < width ? weight_row<ZF_Q_W4G128>(w, row) : nullptr;
    const __half* sr = row < width ? scale_row<ZF_Q_W4G128>(w, row) : nullptr;
    uint4 packed = {};
    float s = 0.0f;
    if (row < width) {
        packed = *reinterpret_cast<const uint4*>(wr + h_lane * 16);
        s = __half2float(sr[h_lane >> 2]);
    }
    for (int base_m = 0; base_m < cnt; base_m += 8) {
        int m_cur = cnt - base_m;
        if (m_cur > 8) m_cur = 8;
        int p_ids[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
        if (w_id < m_cur) {
            const float* xp = x + size_t(p_ids[w_id]) * ldx;
            float a0[8], a1[8];
            float lmax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int p = k * 32 + w_lane;
                int chunk = p >> 4;
                int in_c = p & 15;
                int c0 = chunk * 32 + (in_c >> 2) * 8 + (in_c & 3);
                a0[k] = xp[c0];
                a1[k] = xp[c0 + 4];
                lmax = fmaxf(lmax, fmaxf(fabsf(a0[k]), fabsf(a1[k])));
            }
            float amax = warp_max_f(lmax);
            float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
            float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
            if (w_lane == 0) tok_scales[w_id] = x_scale;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int p = k * 32 + w_lane;
                int chunk = p >> 4;
                int in_c = p & 15;
                sx[w_id * ROW_STRIDE + chunk * 17 + in_c] = __floats2half2_rn(a0[k] * x_inv, a1[k] * x_inv);
            }
        }
        __syncthreads();
        float acc[8] = {};
        if (row < width) {
            const __half2* sp = sx + h_lane * 17;
            if (m_cur == 1) dot_w4_16b_f162<1>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 2) dot_w4_16b_f162<2>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 3) dot_w4_16b_f162<3>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 4) dot_w4_16b_f162<4>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur <= 6) {
                dot_w4_16b_f162<4>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
                if (m_cur == 5) dot_w4_16b_f162<1>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else dot_w4_16b_f162<2>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
            } else {
                dot_w4_16b_f162<4>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
                if (m_cur == 7) dot_w4_16b_f162<3>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else dot_w4_16b_f162<4>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cur) {
                float v = acc[r];
                #pragma unroll
                for (int d = 8; d > 0; d >>= 1) v += __shfl_down_sync(full_warp, v, d, 16);
                if (row < width && h_lane == 0) y[size_t(p_ids[r]) * width + row] = v;
            }
        }
        if (base_m + 8 < cnt) __syncthreads();
    }
}

// Low-smem (8.50 KiB) grouped W4G128 k=2048 gate_up+SiLU: M<=4 tokens share one weight load via overflow-proof FP16x2 SIMD.
// 1 warp per token with 2-pass L1 max+scale -> zero register spill and zero extra barrier.
static __global__ void expert_gemv_w4_k2048_gateup_g4(const float* x, int ldx, int top_k, ZfExpertWeight stack,
                                                      const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                      const int32_t* u_pairs, const int32_t* u_num,
                                                      float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 32 * 17;
    __shared__ __half2 sx[4 * ROW_STRIDE];
    __shared__ float tok_scales[4];
    int tile_idx = int(blockIdx.x) % tiles;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile_idx * 8 + warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W4G128>(stack, expert);
    const uint8_t* gr = row < width ? weight_row<ZF_Q_W4G128>(w, row) : nullptr;
    const __half* gs = row < width ? scale_row<ZF_Q_W4G128>(w, row) : nullptr;
    const uint8_t* ur = row < width ? weight_row<ZF_Q_W4G128>(w, row + width) : nullptr;
    const __half* us = row < width ? scale_row<ZF_Q_W4G128>(w, row + width) : nullptr;
    for (int base_m = 0; base_m < cnt; base_m += 4) {
        int m_cur = cnt - base_m;
        if (m_cur > 4) m_cur = 4;
        int p_ids[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
        const float* my_x = (warp < m_cur) ? (x + size_t(p_ids[warp] / top_k) * ldx) : nullptr;
        float ga[4] = {}, ua[4] = {};
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int k_base = it * 1024;
            if (warp < m_cur) {
                float lmax = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    int p = k * 32 + lane;
                    int chunk = p >> 4;
                    int in_c = p & 15;
                    int c0 = k_base + chunk * 32 + (in_c >> 2) * 8 + (in_c & 3);
                    lmax = fmaxf(lmax, fmaxf(fabsf(my_x[c0]), fabsf(my_x[c0 + 4])));
                }
                float amax = warp_max_f(lmax);
                float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
                float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
                if (lane == 0) tok_scales[warp] = x_scale;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    int p = k * 32 + lane;
                    int chunk = p >> 4;
                    int in_c = p & 15;
                    int c0 = k_base + chunk * 32 + (in_c >> 2) * 8 + (in_c & 3);
                    sx[warp * ROW_STRIDE + chunk * 17 + in_c] = __floats2half2_rn(my_x[c0] * x_inv, my_x[c0 + 4] * x_inv);
                }
            }
            __syncthreads();
            if (row < width) {
                int chunk = it * 32 + lane;
                const __half2* sp = sx + lane * 17;
                uint4 gp = *reinterpret_cast<const uint4*>(gr + chunk * 16);
                float sg = __half2float(gs[chunk >> 2]);
                uint4 up = *reinterpret_cast<const uint4*>(ur + chunk * 16);
                float su = __half2float(us[chunk >> 2]);
                if (m_cur == 1) {
                    dot_w4_16b_f162<1>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w4_16b_f162<1>(up, su, sp, ROW_STRIDE, tok_scales, ua);
                } else if (m_cur == 2) {
                    dot_w4_16b_f162<2>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w4_16b_f162<2>(up, su, sp, ROW_STRIDE, tok_scales, ua);
                } else if (m_cur == 3) {
                    dot_w4_16b_f162<3>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w4_16b_f162<3>(up, su, sp, ROW_STRIDE, tok_scales, ua);
                } else {
                    dot_w4_16b_f162<4>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w4_16b_f162<4>(up, su, sp, ROW_STRIDE, tok_scales, ua);
                }
            }
            if (it == 0) __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < m_cur) {
                float g = warp_sum(ga[r]);
                float u = warp_sum(ua[r]);
                if (row < width && lane == 0) y[size_t(p_ids[r]) * width + row] = silu(g) * u;
            }
        }
        if (base_m + 4 < cnt) __syncthreads();
    }
}

static __device__ __forceinline__ float block_max_f(float v) {
    __shared__ float sm[8];
    v = warp_max_f(v);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float x = (threadIdx.x < 8) ? sm[threadIdx.x] : 0.0f;
        x = warp_max_f(x);
        if (threadIdx.x == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

// Pre-pack FP32 activations [rows, K] -> chunk-ordered overflow-proof __half2 [rows, K/2] + float scales [rows].
static __global__ void pack_w4_act_f32_to_h2_k512(const float* x, int ldx, uint32_t* out_h2, float* out_scales) {
    int row = int(blockIdx.x);
    int p = threadIdx.x;
    int chunk = p >> 4;
    int in_c = p & 15;
    int c0 = chunk * 32 + (in_c >> 2) * 8 + (in_c & 3);
    const float* xr = x + size_t(row) * ldx;
    zf_pdl_wait();
    float v0 = xr[c0];
    float v1 = xr[c0 + 4];
    float amax = block_max_f(fmaxf(fabsf(v0), fabsf(v1)));
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    if (p == 0) out_scales[row] = x_scale;
    __half2 h2 = __floats2half2_rn(v0 * x_inv, v1 * x_inv);
    out_h2[size_t(row) * 256 + p] = *reinterpret_cast<const uint32_t*>(&h2);
    zf_pdl_trigger();
}

static __global__ void pack_w4_act_f32_to_h2_k2048(const float* x, int ldx, uint32_t* out_h2, float* out_scales) {
    int row = int(blockIdx.x);
    const float* xr = x + size_t(row) * ldx;
    float a0[4], a1[4];
    float lmax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = k * 256 + threadIdx.x;
        int chunk = p >> 4;
        int in_c = p & 15;
        int c0 = chunk * 32 + (in_c >> 2) * 8 + (in_c & 3);
        a0[k] = xr[c0];
        a1[k] = xr[c0 + 4];
        lmax = fmaxf(lmax, fmaxf(fabsf(a0[k]), fabsf(a1[k])));
    }
    float amax = block_max_f(lmax);
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    if (threadIdx.x == 0) out_scales[row] = x_scale;
    uint32_t* dst = out_h2 + size_t(row) * 1024;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = k * 256 + threadIdx.x;
        __half2 h2 = __floats2half2_rn(a0[k] * x_inv, a1[k] * x_inv);
        dst[p] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    zf_pdl_trigger();
}
static __global__ void pack_w3_act_f32_to_h2_k512(const float* x, int ldx, uint32_t* out_h2, float* out_scales) {
    int row = int(blockIdx.x);
    int p = threadIdx.x;
    const float* xr = x + size_t(row) * ldx;
    zf_pdl_wait();
    float v0 = xr[p * 2];
    float v1 = xr[p * 2 + 1];
    float amax = block_max_f(fmaxf(fabsf(v0), fabsf(v1)));
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    if (p == 0) out_scales[row] = x_scale;
    __half2 h2 = __floats2half2_rn(v0 * x_inv, v1 * x_inv);
    out_h2[size_t(row) * 256 + p] = *reinterpret_cast<const uint32_t*>(&h2);
    zf_pdl_trigger();
}

static __global__ void pack_w3_act_f32_to_h2_k2048(const float* x, int ldx, uint32_t* out_h2, float* out_scales) {
    int row = int(blockIdx.x);
    const float* xr = x + size_t(row) * ldx;
    float a0[4], a1[4];
    float lmax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = k * 256 + threadIdx.x;
        a0[k] = xr[p * 2];
        a1[k] = xr[p * 2 + 1];
        lmax = fmaxf(lmax, fmaxf(fabsf(a0[k]), fabsf(a1[k])));
    }
    float amax = block_max_f(lmax);
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    if (threadIdx.x == 0) out_scales[row] = x_scale;
    uint32_t* dst = out_h2 + size_t(row) * 1024;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = k * 256 + threadIdx.x;
        __half2 h2 = __floats2half2_rn(a0[k] * x_inv, a1[k] * x_inv);
        dst[p] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    zf_pdl_trigger();
}

static __global__ void pack_w2_act_f32_to_h2_k512(const float* x, int ldx, uint32_t* out_h2, float* out_scales) {
    int row = int(blockIdx.x);
    int p = threadIdx.x;
    int chunk = p >> 5;
    int in_c = p & 31;
    int c0 = chunk * 64 + (in_c >> 3) * 16 + (in_c & 7);
    const float* xr = x + size_t(row) * ldx;
    zf_pdl_wait();
    float v0 = xr[c0];
    float v1 = xr[c0 + 8];
    float amax = block_max_f(fmaxf(fabsf(v0), fabsf(v1)));
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    if (p == 0) out_scales[row] = x_scale;
    __half2 h2 = __floats2half2_rn(v0 * x_inv, v1 * x_inv);
    out_h2[size_t(row) * 256 + p] = *reinterpret_cast<const uint32_t*>(&h2);
    zf_pdl_trigger();
}

static __global__ void pack_w2_act_f32_to_h2_k2048(const float* x, int ldx, uint32_t* out_h2, float* out_scales) {
    int row = int(blockIdx.x);
    const float* xr = x + size_t(row) * ldx;
    float a0[4], a1[4];
    float lmax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = k * 256 + threadIdx.x;
        int chunk = p >> 5;
        int in_c = p & 31;
        int c0 = chunk * 64 + (in_c >> 3) * 16 + (in_c & 7);
        a0[k] = xr[c0];
        a1[k] = xr[c0 + 8];
        lmax = fmaxf(lmax, fmaxf(fabsf(a0[k]), fabsf(a1[k])));
    }
    float amax = block_max_f(lmax);
    float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
    float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
    if (threadIdx.x == 0) out_scales[row] = x_scale;
    uint32_t* dst = out_h2 + size_t(row) * 1024;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int p = k * 256 + threadIdx.x;
        __half2 h2 = __floats2half2_rn(a0[k] * x_inv, a1[k] * x_inv);
        dst[p] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    zf_pdl_trigger();
}

// Grouped W4G128 k=512 down-proj consuming pre-packed __half2 activations (all-8-warp uint4 loads, hoisted weights).
static __global__ void expert_gemv_w4_k512_g8_packed(const uint32_t* x_h2, const float* x_scales, ZfExpertWeight stack,
                                                     const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                     const int32_t* u_pairs, const int32_t* u_num,
                                                     float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 16 * 17;
    __shared__ __half2 sx[8 * ROW_STRIDE];
    __shared__ float tok_scales[8];
    int tile_idx = int(blockIdx.x) % tiles;
    int h_warp = threadIdx.x >> 4;
    int h_lane = threadIdx.x & 15;
    int row = tile_idx * 16 + h_warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W4G128>(stack, expert);
    const uint8_t* wr = row < width ? weight_row<ZF_Q_W4G128>(w, row) : nullptr;
    const __half* sr = row < width ? scale_row<ZF_Q_W4G128>(w, row) : nullptr;
    uint4 packed = {};
    float s = 0.0f;
    if (row < width) {
        packed = zf_ld_stream_u4(reinterpret_cast<const uint4*>(wr + h_lane * 16));
        s = __half2float(sr[h_lane >> 2]);
    }
    zf_pdl_wait();
    for (int base_m = 0; base_m < cnt; base_m += 8) {
        int m_cur = cnt - base_m;
        if (m_cur > 8) m_cur = 8;
        int p_ids[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
        if (threadIdx.x < m_cur) tok_scales[threadIdx.x] = x_scales[p_ids[threadIdx.x]];
        int tot_q = m_cur * 64;
        for (int q = threadIdx.x; q < tot_q; q += 256) {
            int r = q >> 6;
            int q_in = q & 63;
            int chunk = q_in >> 2;
            int in_c0 = (q_in & 3) << 2;
            uint4 v = reinterpret_cast<const uint4*>(x_h2 + size_t(p_ids[r]) * 256)[q_in];
            __half2* dst = sx + r * ROW_STRIDE + chunk * 17 + in_c0;
            dst[0] = *reinterpret_cast<const __half2*>(&v.x);
            dst[1] = *reinterpret_cast<const __half2*>(&v.y);
            dst[2] = *reinterpret_cast<const __half2*>(&v.z);
            dst[3] = *reinterpret_cast<const __half2*>(&v.w);
        }
        __syncthreads();
        float acc[8] = {};
        if (row < width) {
            const __half2* sp = sx + h_lane * 17;
            if (m_cur == 1) dot_w4_16b_f162<1>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 2) dot_w4_16b_f162<2>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 3) dot_w4_16b_f162<3>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 4) dot_w4_16b_f162<4>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur <= 6) {
                dot_w4_16b_f162<4>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
                if (m_cur == 5) dot_w4_16b_f162<1>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else dot_w4_16b_f162<2>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
            } else {
                dot_w4_16b_f162<4>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
                if (m_cur == 7) dot_w4_16b_f162<3>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else dot_w4_16b_f162<4>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cur) {
                float v = acc[r];
                #pragma unroll
                for (int d = 8; d > 0; d >>= 1) v += __shfl_down_sync(full_warp, v, d, 16);
                if (row < width && h_lane == 0) y[size_t(p_ids[r]) * width + row] = v;
            }
        }
        if (base_m + 8 < cnt) __syncthreads();
    }
    zf_pdl_trigger();
}

// Grouped W4G128 k=2048 gate_up+SiLU consuming pre-packed __half2 activations:
// Hoists all 4 weight uint4 loads (gp0,gp1,up0,up1) above the token loop -> zero DRAM re-reads for cnt>4 & hides latency!
static __global__ void expert_gemv_w4_k2048_gateup_g4_packed(const uint32_t* x_h2, const float* x_scales, int top_k,
                                                             ZfExpertWeight stack,
                                                             const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                             const int32_t* u_pairs, const int32_t* u_num,
                                                             float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 32 * 17;
    __shared__ __half2 sx[4 * ROW_STRIDE];
    __shared__ float tok_scales[4];
    int tile_idx = int(blockIdx.x) % tiles;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile_idx * 8 + warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W4G128>(stack, expert);
    uint4 gp0 = {}, gp1 = {}, up0 = {}, up1 = {};
    float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
    if (row < width) {
        const uint8_t* gr = weight_row<ZF_Q_W4G128>(w, row);
        const __half* gs = scale_row<ZF_Q_W4G128>(w, row);
        const uint8_t* ur = weight_row<ZF_Q_W4G128>(w, row + width);
        const __half* us = scale_row<ZF_Q_W4G128>(w, row + width);
        gp0 = zf_ld_stream_u4(reinterpret_cast<const uint4*>(gr + lane * 16));
        sg0 = __half2float(gs[lane >> 2]);
        up0 = zf_ld_stream_u4(reinterpret_cast<const uint4*>(ur + lane * 16));
        su0 = __half2float(us[lane >> 2]);
        gp1 = zf_ld_stream_u4(reinterpret_cast<const uint4*>(gr + (32 + lane) * 16));
        sg1 = __half2float(gs[(32 + lane) >> 2]);
        up1 = zf_ld_stream_u4(reinterpret_cast<const uint4*>(ur + (32 + lane) * 16));
        su1 = __half2float(us[(32 + lane) >> 2]);
    }
    zf_pdl_wait();
    for (int base_m = 0; base_m < cnt; base_m += 4) {
        int m_cur = cnt - base_m;
        if (m_cur > 4) m_cur = 4;
        int p_ids[4], tok_ids[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
            tok_ids[r] = p_ids[r] / top_k;
        }
        if (threadIdx.x < m_cur) tok_scales[threadIdx.x] = x_scales[tok_ids[threadIdx.x]];
        float ga[4] = {}, ua[4] = {};
        int tot_q = m_cur * 128;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            for (int q = threadIdx.x; q < tot_q; q += 256) {
                int r = q >> 7;
                int q_in = q & 127;
                int chunk = q_in >> 2;
                int in_c0 = (q_in & 3) << 2;
                uint4 v = reinterpret_cast<const uint4*>(x_h2 + size_t(tok_ids[r]) * 1024 + it * 512)[q_in];
                __half2* dst = sx + r * ROW_STRIDE + chunk * 17 + in_c0;
                dst[0] = *reinterpret_cast<const __half2*>(&v.x);
                dst[1] = *reinterpret_cast<const __half2*>(&v.y);
                dst[2] = *reinterpret_cast<const __half2*>(&v.z);
                dst[3] = *reinterpret_cast<const __half2*>(&v.w);
            }
            __syncthreads();
            if (row < width) {
                const __half2* sp = sx + lane * 17;
                uint4 gp = (it == 0) ? gp0 : gp1;
                float sg = (it == 0) ? sg0 : sg1;
                uint4 up = (it == 0) ? up0 : up1;
                float su = (it == 0) ? su0 : su1;
                if (m_cur == 1) {
                    dot_w4_16b_f162<1>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w4_16b_f162<1>(up, su, sp, ROW_STRIDE, tok_scales, ua);
                } else if (m_cur == 2) {
                    dot_w4_16b_f162<2>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w4_16b_f162<2>(up, su, sp, ROW_STRIDE, tok_scales, ua);
                } else if (m_cur == 3) {
                    dot_w4_16b_f162<3>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w4_16b_f162<3>(up, su, sp, ROW_STRIDE, tok_scales, ua);
                } else {
                    dot_w4_16b_f162<4>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w4_16b_f162<4>(up, su, sp, ROW_STRIDE, tok_scales, ua);
                }
            }
            if (it == 0) __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < m_cur) {
                float g = warp_sum(ga[r]);
                float u = warp_sum(ua[r]);
                if (row < width && lane == 0) y[size_t(p_ids[r]) * width + row] = silu(g) * u;
            }
        }
        if (base_m + 4 < cnt) __syncthreads();
    }
    zf_pdl_trigger();
}

// Grouped W2G128 k=512 down-proj: 32 output rows/CTA, hoisted streaming weights, PDL.
static __global__ void expert_gemv_w2_k512_g8(const float* x, int ldx, ZfExpertWeight stack,
                                              const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                              const int32_t* u_pairs, const int32_t* u_num,
                                              float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 8 * 33;
    __shared__ __half2 sx[8 * ROW_STRIDE];
    __shared__ float tok_scales[8];
    int tile_idx = int(blockIdx.x) % tiles;
    int q_warp = threadIdx.x >> 3;
    int q_lane = threadIdx.x & 7;
    int row = tile_idx * 32 + q_warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W2G128>(stack, expert);
    uint4 packed = {};
    float s = 0.0f;
    if (row < width) {
        const uint8_t* wr = weight_row<ZF_Q_W2G128>(w, row);
        const __half* sr = scale_row<ZF_Q_W2G128>(w, row);
        packed = zf_ld_stream_u4(reinterpret_cast<const uint4*>(wr + q_lane * 16));
        s = __half2float(sr[q_lane >> 1]);
    }
    zf_pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    for (int base_m = 0; base_m < cnt; base_m += 8) {
        int m_cur = cnt - base_m;
        if (m_cur > 8) m_cur = 8;
        int p_ids[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
        if (warp < m_cur) {
            const float* xp = x + size_t(p_ids[warp]) * ldx;
            float v0[8], v1[8];
            float lmax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int p = k * 32 + lane;
                int chunk = p >> 5;
                int in_c = p & 31;
                int c0 = chunk * 64 + (in_c >> 3) * 16 + (in_c & 7);
                v0[k] = xp[c0];
                v1[k] = xp[c0 + 8];
                lmax = fmaxf(lmax, fmaxf(fabsf(v0[k]), fabsf(v1[k])));
            }
            float amax = warp_max_f(lmax);
            float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
            float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
            if (lane == 0) tok_scales[warp] = x_scale;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int p = k * 32 + lane;
                int chunk = p >> 5;
                int in_c = p & 31;
                sx[warp * ROW_STRIDE + chunk * 33 + in_c] = __floats2half2_rn(v0[k] * x_inv, v1[k] * x_inv);
            }
        }
        __syncthreads();
        float acc[8] = {};
        if (row < width) {
            const __half2* sp = sx + q_lane * 33;
            if (m_cur == 1) dot_w2_16b_f162<1>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 2) dot_w2_16b_f162<2>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 3) dot_w2_16b_f162<3>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 4) dot_w2_16b_f162<4>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else {
                dot_w2_16b_f162<4>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
                if (m_cur == 5) dot_w2_16b_f162<1>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else if (m_cur == 6) dot_w2_16b_f162<2>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else if (m_cur == 7) dot_w2_16b_f162<3>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else dot_w2_16b_f162<4>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cur) {
                float v = acc[r];
                #pragma unroll
                for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(full_warp, v, d, 8);
                if (row < width && q_lane == 0) y[size_t(p_ids[r]) * width + row] = v;
            }
        }
        if (base_m + 8 < cnt) __syncthreads();
    }
    zf_pdl_trigger();
}

// Grouped W2G128 k=2048 gate_up+SiLU: 8 warps, hoisted 1 uint4/lane gate + 1 uint4/lane up, single pass!
static __global__ void expert_gemv_w2_k2048_gateup_g4(const float* x, int ldx, int top_k, ZfExpertWeight stack,
                                                      const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                      const int32_t* u_pairs, const int32_t* u_num,
                                                      float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 32 * 33;
    __shared__ __half2 sx[4 * ROW_STRIDE];
    __shared__ float tok_scales[4];
    int tile_idx = int(blockIdx.x) % tiles;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile_idx * 8 + warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W2G128>(stack, expert);
    uint4 gp = {}, up = {};
    float sg = 0.0f, su = 0.0f;
    if (row < width) {
        const uint8_t* gr = weight_row<ZF_Q_W2G128>(w, row);
        const __half* gs = scale_row<ZF_Q_W2G128>(w, row);
        const uint8_t* ur = weight_row<ZF_Q_W2G128>(w, row + width);
        const __half* us = scale_row<ZF_Q_W2G128>(w, row + width);
        gp = zf_ld_stream_u4(reinterpret_cast<const uint4*>(gr + lane * 16));
        sg = __half2float(gs[lane >> 1]);
        up = zf_ld_stream_u4(reinterpret_cast<const uint4*>(ur + lane * 16));
        su = __half2float(us[lane >> 1]);
    }
    zf_pdl_wait();
    for (int base_m = 0; base_m < cnt; base_m += 4) {
        int m_cur = cnt - base_m;
        if (m_cur > 4) m_cur = 4;
        int p_ids[4], tok_ids[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
            tok_ids[r] = p_ids[r] / top_k;
        }
        // 2 warps per token -> 64 threads cover 1024 pairs (16 pairs/thread)
        int t_slot = warp >> 1;
        int t_half = warp & 1;
        if (t_slot < m_cur) {
            const float* xp = x + size_t(tok_ids[t_slot]) * ldx;
            float lmax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                int p = (t_half * 16 + k) * 32 + lane;
                int chunk = p >> 5;
                int in_c = p & 31;
                int c0 = chunk * 64 + (in_c >> 3) * 16 + (in_c & 7);
                lmax = fmaxf(lmax, fmaxf(fabsf(xp[c0]), fabsf(xp[c0 + 8])));
            }
            float wmax = warp_max_f(lmax);
            if (lane == 0) {
                // Use tok_scales for 2-warp reduction via shared helper
                reinterpret_cast<float*>(sx)[t_slot * 2 + t_half] = wmax;
            }
        }
        __syncthreads();
        if (threadIdx.x < m_cur) {
            float amax = fmaxf(reinterpret_cast<float*>(sx)[threadIdx.x * 2], reinterpret_cast<float*>(sx)[threadIdx.x * 2 + 1]);
            tok_scales[threadIdx.x] = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
        }
        __syncthreads();
        if (t_slot < m_cur) {
            const float* xp = x + size_t(tok_ids[t_slot]) * ldx;
            float sc = tok_scales[t_slot];
            float x_inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                int p = (t_half * 16 + k) * 32 + lane;
                int chunk = p >> 5;
                int in_c = p & 31;
                int c0 = chunk * 64 + (in_c >> 3) * 16 + (in_c & 7);
                sx[t_slot * ROW_STRIDE + chunk * 33 + in_c] = __floats2half2_rn(xp[c0] * x_inv, xp[c0 + 8] * x_inv);
            }
        }
        __syncthreads();
        float ga[4] = {}, ua[4] = {};
        if (row < width) {
            const __half2* sp = sx + lane * 33;
            if (m_cur == 1) {
                dot_w2_16b_f162<1>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                dot_w2_16b_f162<1>(up, su, sp, ROW_STRIDE, tok_scales, ua);
            } else if (m_cur == 2) {
                dot_w2_16b_f162<2>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                dot_w2_16b_f162<2>(up, su, sp, ROW_STRIDE, tok_scales, ua);
            } else if (m_cur == 3) {
                dot_w2_16b_f162<3>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                dot_w2_16b_f162<3>(up, su, sp, ROW_STRIDE, tok_scales, ua);
            } else {
                dot_w2_16b_f162<4>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                dot_w2_16b_f162<4>(up, su, sp, ROW_STRIDE, tok_scales, ua);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < m_cur) {
                float g = warp_sum(ga[r]);
                float u = warp_sum(ua[r]);
                if (row < width && lane == 0) y[size_t(p_ids[r]) * width + row] = silu(g) * u;
            }
        }
        if (base_m + 4 < cnt) __syncthreads();
    }
    zf_pdl_trigger();
}

// Grouped W3G128 k=512 down-proj: 16 half-warps = 16 output rows/CTA, hoisted streaming weights, PDL.
static __global__ void expert_gemv_w3_k512_g8(const float* x, int ldx, ZfExpertWeight stack,
                                              const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                              const int32_t* u_pairs, const int32_t* u_num,
                                              float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 16 * 17;
    __shared__ __half2 sx[8 * ROW_STRIDE];
    __shared__ float tok_scales[8];
    int tile_idx = int(blockIdx.x) % tiles;
    int h_warp = threadIdx.x >> 4;
    int h_lane = threadIdx.x & 15;
    int row = tile_idx * 16 + h_warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W3G128>(stack, expert);
    int safe_row = row < width ? row : 0;
    const uint8_t* wr = weight_row<ZF_Q_W3G128>(w, safe_row);
    const __half* sr = scale_row<ZF_Q_W3G128>(w, safe_row);
    uint32_t wa, wb, wc;
    load_w3_lane<true>(wr, h_lane, wa, wb, wc);
    float s = __half2float(sr[h_lane >> 2]);
    zf_pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    for (int base_m = 0; base_m < cnt; base_m += 8) {
        int m_cur = cnt - base_m;
        if (m_cur > 8) m_cur = 8;
        int p_ids[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
        if (warp < m_cur) {
            const float* xp = x + size_t(p_ids[warp]) * ldx;
            float v0[8], v1[8];
            float lmax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int p = k * 32 + lane;
                int chunk = p >> 4;
                int in_c = p & 15;
                int c0 = chunk * 32 + in_c * 2;
                v0[k] = xp[c0];
                v1[k] = xp[c0 + 1];
                lmax = fmaxf(lmax, fmaxf(fabsf(v0[k]), fabsf(v1[k])));
            }
            float amax = warp_max_f(lmax);
            float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
            float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
            if (lane == 0) tok_scales[warp] = x_scale;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int p = k * 32 + lane;
                int chunk = p >> 4;
                int in_c = p & 15;
                sx[warp * ROW_STRIDE + chunk * 17 + in_c] = __floats2half2_rn(v0[k] * x_inv, v1[k] * x_inv);
            }
        }
        __syncthreads();
        float acc[8] = {};
        if (row < width) {
            const __half2* sp = sx + h_lane * 17;
            if (m_cur == 1) dot_w3_32_f162<1>(wa, wb, wc, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 2) dot_w3_32_f162<2>(wa, wb, wc, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 3) dot_w3_32_f162<3>(wa, wb, wc, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 4) dot_w3_32_f162<4>(wa, wb, wc, s, sp, ROW_STRIDE, tok_scales, acc);
            else {
                dot_w3_32_f162<4>(wa, wb, wc, s, sp, ROW_STRIDE, tok_scales, acc);
                if (m_cur == 5) dot_w3_32_f162<1>(wa, wb, wc, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else if (m_cur == 6) dot_w3_32_f162<2>(wa, wb, wc, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else if (m_cur == 7) dot_w3_32_f162<3>(wa, wb, wc, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else dot_w3_32_f162<4>(wa, wb, wc, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cur) {
                float v = acc[r];
                #pragma unroll
                for (int d = 8; d > 0; d >>= 1) v += __shfl_down_sync(full_warp, v, d, 16);
                if (row < width && h_lane == 0) y[size_t(p_ids[r]) * width + row] = v;
            }
        }
        if (base_m + 8 < cnt) __syncthreads();
    }
    zf_pdl_trigger();
}

// Grouped W3G128 k=2048 gate_up+SiLU: 8 warps, hoisted streaming weights across both K halves, PDL.
static __global__ void expert_gemv_w3_k2048_gateup_g4(const float* x, int ldx, int top_k, ZfExpertWeight stack,
                                                      const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                      const int32_t* u_pairs, const int32_t* u_num,
                                                      float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 32 * 17;
    __shared__ __half2 sx[4 * ROW_STRIDE];
    __shared__ float tok_scales[4];
    int tile_idx = int(blockIdx.x) % tiles;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile_idx * 8 + warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W3G128>(stack, expert);
    int safe_row = row < width ? row : 0;
    const uint8_t* gr = weight_row<ZF_Q_W3G128>(w, safe_row);
    const __half* gs = scale_row<ZF_Q_W3G128>(w, safe_row);
    const uint8_t* ur = weight_row<ZF_Q_W3G128>(w, safe_row + width);
    const __half* us = scale_row<ZF_Q_W3G128>(w, safe_row + width);
    uint32_t ga0, gb0, gc0, ga1, gb1, gc1, ua0, ub0, uc0, ua1, ub1, uc1;
    load_w3_lane<true>(gr, lane, ga0, gb0, gc0);
    load_w3_lane<true>(ur, lane, ua0, ub0, uc0);
    load_w3_lane<true>(gr, 32 + lane, ga1, gb1, gc1);
    load_w3_lane<true>(ur, 32 + lane, ua1, ub1, uc1);
    float sg0 = __half2float(gs[lane >> 2]);
    float su0 = __half2float(us[lane >> 2]);
    float sg1 = __half2float(gs[(32 + lane) >> 2]);
    float su1 = __half2float(us[(32 + lane) >> 2]);
    zf_pdl_wait();
    for (int base_m = 0; base_m < cnt; base_m += 4) {
        int m_cur = cnt - base_m;
        if (m_cur > 4) m_cur = 4;
        int p_ids[4], tok_ids[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
            tok_ids[r] = p_ids[r] / top_k;
        }
        float ga[4] = {}, ua[4] = {};
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int k_base = it * 1024;
            if (warp < m_cur) {
                const float* xp = x + size_t(tok_ids[warp]) * ldx + k_base;
                float lmax = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    int p = k * 32 + lane;
                    int c0 = p * 2;
                    lmax = fmaxf(lmax, fmaxf(fabsf(xp[c0]), fabsf(xp[c0 + 1])));
                }
                float amax = warp_max_f(lmax);
                float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
                float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
                if (lane == 0) tok_scales[warp] = x_scale;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    int p = k * 32 + lane;
                    int chunk = p >> 4;
                    int in_c = p & 15;
                    int c0 = p * 2;
                    sx[warp * ROW_STRIDE + chunk * 17 + in_c] = __floats2half2_rn(xp[c0] * x_inv, xp[c0 + 1] * x_inv);
                }
            }
            __syncthreads();
            if (row < width) {
                const __half2* sp = sx + lane * 17;
                uint32_t g_a = (it == 0) ? ga0 : ga1;
                uint32_t g_b = (it == 0) ? gb0 : gb1;
                uint32_t g_c = (it == 0) ? gc0 : gc1;
                float sg = (it == 0) ? sg0 : sg1;
                uint32_t u_a = (it == 0) ? ua0 : ua1;
                uint32_t u_b = (it == 0) ? ub0 : ub1;
                uint32_t u_c = (it == 0) ? uc0 : uc1;
                float su = (it == 0) ? su0 : su1;
                if (m_cur == 1) {
                    dot_w3_32_f162<1>(g_a, g_b, g_c, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w3_32_f162<1>(u_a, u_b, u_c, su, sp, ROW_STRIDE, tok_scales, ua);
                } else if (m_cur == 2) {
                    dot_w3_32_f162<2>(g_a, g_b, g_c, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w3_32_f162<2>(u_a, u_b, u_c, su, sp, ROW_STRIDE, tok_scales, ua);
                } else if (m_cur == 3) {
                    dot_w3_32_f162<3>(g_a, g_b, g_c, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w3_32_f162<3>(u_a, u_b, u_c, su, sp, ROW_STRIDE, tok_scales, ua);
                } else {
                    dot_w3_32_f162<4>(g_a, g_b, g_c, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w3_32_f162<4>(u_a, u_b, u_c, su, sp, ROW_STRIDE, tok_scales, ua);
                }
            }
            if (it == 0) __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < m_cur) {
                float g = warp_sum(ga[r]);
                float u = warp_sum(ua[r]);
                if (row < width && lane == 0) y[size_t(p_ids[r]) * width + row] = silu(g) * u;
            }
        }
        if (base_m + 4 < cnt) __syncthreads();
    }
    zf_pdl_trigger();
}

// Generalized W4G128 dense linear for K = K_IT * 1024 (k=2048 -> K_IT=2, k=4096 -> K_IT=4) and m=1..64.
// Weights are hoisted once into registers above the base_m+=8 token loop so GDDR7 reads happen once per CTA.
template<int K_IT>
static __global__ void linear_w4_f162(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m) {
    constexpr int ROW_STRIDE = 32 * 17;
    __shared__ __half2 sx[8 * ROW_STRIDE];
    __shared__ float tok_scales[8];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = int(blockIdx.x) * 8 + warp;
    uint4 gp[K_IT];
    float sc[K_IT];
    if (row < w.n) {
        const uint8_t* wr = weight_row<ZF_Q_W4G128>(w, row);
        const __half* sr = scale_row<ZF_Q_W4G128>(w, row);
        #pragma unroll
        for (int it = 0; it < K_IT; ++it) {
            int chunk = it * 32 + lane;
            gp[it] = zf_ld_stream_u4(reinterpret_cast<const uint4*>(wr + chunk * 16));
            sc[it] = __half2float(sr[chunk >> 2]);
        }
    }
    zf_pdl_wait();
    for (int base_m = 0; base_m < m; base_m += 8) {
        int m_cur = m - base_m;
        if (m_cur > 8) m_cur = 8;
        const float* my_x = (warp < m_cur) ? (x + size_t(base_m + warp) * ldx) : nullptr;
        float acc[8] = {};
        #pragma unroll
        for (int it = 0; it < K_IT; ++it) {
            int k_base = it * 1024;
            if (warp < m_cur) {
                float lmax = 0.0f;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    int p = k * 32 + lane;
                    int chunk = p >> 4;
                    int in_c = p & 15;
                    int c0 = k_base + chunk * 32 + (in_c >> 2) * 8 + (in_c & 3);
                    lmax = fmaxf(lmax, fmaxf(fabsf(my_x[c0]), fabsf(my_x[c0 + 4])));
                }
                float amax = warp_max_f(lmax);
                float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
                float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
                if (lane == 0) tok_scales[warp] = x_scale;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    int p = k * 32 + lane;
                    int chunk = p >> 4;
                    int in_c = p & 15;
                    int c0 = k_base + chunk * 32 + (in_c >> 2) * 8 + (in_c & 3);
                    sx[warp * ROW_STRIDE + chunk * 17 + in_c] = __floats2half2_rn(my_x[c0] * x_inv, my_x[c0 + 4] * x_inv);
                }
            }
            __syncthreads();
            if (row < w.n) {
                const __half2* sp = sx + lane * 17;
                if (m_cur == 1) dot_w4_16b_f162<1>(gp[it], sc[it], sp, ROW_STRIDE, tok_scales, acc);
                else if (m_cur == 2) dot_w4_16b_f162<2>(gp[it], sc[it], sp, ROW_STRIDE, tok_scales, acc);
                else if (m_cur == 3) dot_w4_16b_f162<3>(gp[it], sc[it], sp, ROW_STRIDE, tok_scales, acc);
                else if (m_cur == 4) dot_w4_16b_f162<4>(gp[it], sc[it], sp, ROW_STRIDE, tok_scales, acc);
                else if (m_cur <= 6) {
                    dot_w4_16b_f162<4>(gp[it], sc[it], sp, ROW_STRIDE, tok_scales, acc);
                    if (m_cur == 5) dot_w4_16b_f162<1>(gp[it], sc[it], sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                    else dot_w4_16b_f162<2>(gp[it], sc[it], sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                } else {
                    dot_w4_16b_f162<4>(gp[it], sc[it], sp, ROW_STRIDE, tok_scales, acc);
                    if (m_cur == 7) dot_w4_16b_f162<3>(gp[it], sc[it], sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                    else dot_w4_16b_f162<4>(gp[it], sc[it], sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                }
            }
            if (it + 1 < K_IT) __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cur) {
                float v = warp_sum(acc[r]);
                if (row < w.n && lane == 0) y[size_t(base_m + r) * ldy + row] = v;
            }
        }
        if (base_m + 8 < m) __syncthreads();
    }
    zf_pdl_trigger();
}
// Grouped W2G128 k=512 down-proj consuming pre-packed __half2 activations (all-8-warp uint4 loads, hoisted weights).
static __global__ void expert_gemv_w2_k512_g8_packed(const uint32_t* x_h2, const float* x_scales, ZfExpertWeight stack,
                                                     const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                     const int32_t* u_pairs, const int32_t* u_num,
                                                     float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 8 * 33;
    __shared__ __half2 sx[8 * ROW_STRIDE];
    __shared__ float tok_scales[8];
    int tile_idx = int(blockIdx.x) % tiles;
    int q_warp = threadIdx.x >> 3;
    int q_lane = threadIdx.x & 7;
    int row = tile_idx * 32 + q_warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W2G128>(stack, expert);
    uint4 packed = {};
    float s = 0.0f;
    if (row < width) {
        const uint8_t* wr = weight_row<ZF_Q_W2G128>(w, row);
        const __half* sr = scale_row<ZF_Q_W2G128>(w, row);
        packed = zf_ld_stream_u4(reinterpret_cast<const uint4*>(wr + q_lane * 16));
        s = __half2float(sr[q_lane >> 1]);
    }
    zf_pdl_wait();
    for (int base_m = 0; base_m < cnt; base_m += 8) {
        int m_cur = cnt - base_m;
        if (m_cur > 8) m_cur = 8;
        int p_ids[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
        if (threadIdx.x < m_cur) tok_scales[threadIdx.x] = x_scales[p_ids[threadIdx.x]];
        int tot_q = m_cur * 64;
        for (int q = threadIdx.x; q < tot_q; q += 256) {
            int r = q >> 6;
            int q_in = q & 63;
            int chunk = q_in >> 3;
            int in_c0 = (q_in & 7) << 2;
            uint4 v = reinterpret_cast<const uint4*>(x_h2 + size_t(p_ids[r]) * 256)[q_in];
            __half2* dst = sx + r * ROW_STRIDE + chunk * 33 + in_c0;
            dst[0] = *reinterpret_cast<const __half2*>(&v.x);
            dst[1] = *reinterpret_cast<const __half2*>(&v.y);
            dst[2] = *reinterpret_cast<const __half2*>(&v.z);
            dst[3] = *reinterpret_cast<const __half2*>(&v.w);
        }
        __syncthreads();
        float acc[8] = {};
        if (row < width) {
            const __half2* sp = sx + q_lane * 33;
            if (m_cur == 1) dot_w2_16b_f162<1>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 2) dot_w2_16b_f162<2>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 3) dot_w2_16b_f162<3>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 4) dot_w2_16b_f162<4>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
            else {
                dot_w2_16b_f162<4>(packed, s, sp, ROW_STRIDE, tok_scales, acc);
                if (m_cur == 5) dot_w2_16b_f162<1>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else if (m_cur == 6) dot_w2_16b_f162<2>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else if (m_cur == 7) dot_w2_16b_f162<3>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else dot_w2_16b_f162<4>(packed, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cur) {
                float v = acc[r];
                #pragma unroll
                for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(full_warp, v, d, 8);
                if (row < width && q_lane == 0) y[size_t(p_ids[r]) * width + row] = v;
            }
        }
        if (base_m + 8 < cnt) __syncthreads();
    }
    zf_pdl_trigger();
}

// Grouped W2G128 k=2048 gate_up+SiLU consuming pre-packed __half2 activations (single pass, hoisted weights).
static __global__ void expert_gemv_w2_k2048_gateup_g4_packed(const uint32_t* x_h2, const float* x_scales, int top_k,
                                                             ZfExpertWeight stack,
                                                             const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                             const int32_t* u_pairs, const int32_t* u_num,
                                                             float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 32 * 33;
    __shared__ __half2 sx[4 * ROW_STRIDE];
    __shared__ float tok_scales[4];
    int tile_idx = int(blockIdx.x) % tiles;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile_idx * 8 + warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W2G128>(stack, expert);
    uint4 gp = {}, up = {};
    float sg = 0.0f, su = 0.0f;
    if (row < width) {
        const uint8_t* gr = weight_row<ZF_Q_W2G128>(w, row);
        const __half* gs = scale_row<ZF_Q_W2G128>(w, row);
        const uint8_t* ur = weight_row<ZF_Q_W2G128>(w, row + width);
        const __half* us = scale_row<ZF_Q_W2G128>(w, row + width);
        gp = zf_ld_stream_u4(reinterpret_cast<const uint4*>(gr + lane * 16));
        sg = __half2float(gs[lane >> 1]);
        up = zf_ld_stream_u4(reinterpret_cast<const uint4*>(ur + lane * 16));
        su = __half2float(us[lane >> 1]);
    }
    zf_pdl_wait();
    for (int base_m = 0; base_m < cnt; base_m += 4) {
        int m_cur = cnt - base_m;
        if (m_cur > 4) m_cur = 4;
        int p_ids[4], tok_ids[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
            tok_ids[r] = p_ids[r] / top_k;
        }
        if (threadIdx.x < m_cur) tok_scales[threadIdx.x] = x_scales[tok_ids[threadIdx.x]];
        int tot_q = m_cur * 256;
        for (int q = threadIdx.x; q < tot_q; q += 256) {
            int r = q >> 8;
            int q_in = q & 255;
            int chunk = q_in >> 3;
            int in_c0 = (q_in & 7) << 2;
            uint4 v = reinterpret_cast<const uint4*>(x_h2 + size_t(tok_ids[r]) * 1024)[q_in];
            __half2* dst = sx + r * ROW_STRIDE + chunk * 33 + in_c0;
            dst[0] = *reinterpret_cast<const __half2*>(&v.x);
            dst[1] = *reinterpret_cast<const __half2*>(&v.y);
            dst[2] = *reinterpret_cast<const __half2*>(&v.z);
            dst[3] = *reinterpret_cast<const __half2*>(&v.w);
        }
        __syncthreads();
        float ga[4] = {}, ua[4] = {};
        if (row < width) {
            const __half2* sp = sx + lane * 33;
            if (m_cur == 1) {
                dot_w2_16b_f162<1>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                dot_w2_16b_f162<1>(up, su, sp, ROW_STRIDE, tok_scales, ua);
            } else if (m_cur == 2) {
                dot_w2_16b_f162<2>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                dot_w2_16b_f162<2>(up, su, sp, ROW_STRIDE, tok_scales, ua);
            } else if (m_cur == 3) {
                dot_w2_16b_f162<3>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                dot_w2_16b_f162<3>(up, su, sp, ROW_STRIDE, tok_scales, ua);
            } else {
                dot_w2_16b_f162<4>(gp, sg, sp, ROW_STRIDE, tok_scales, ga);
                dot_w2_16b_f162<4>(up, su, sp, ROW_STRIDE, tok_scales, ua);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < m_cur) {
                float g = warp_sum(ga[r]);
                float u = warp_sum(ua[r]);
                if (row < width && lane == 0) y[size_t(p_ids[r]) * width + row] = silu(g) * u;
            }
        }
        if (base_m + 4 < cnt) __syncthreads();
    }
    zf_pdl_trigger();
}

// Grouped W3G128 k=512 down-proj consuming pre-packed __half2 activations (all-8-warp uint4 loads, hoisted weights).
static __global__ void expert_gemv_w3_k512_g8_packed(const uint32_t* x_h2, const float* x_scales, ZfExpertWeight stack,
                                                     const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                     const int32_t* u_pairs, const int32_t* u_num,
                                                     float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 16 * 17;
    __shared__ __half2 sx[8 * ROW_STRIDE];
    __shared__ float tok_scales[8];
    int tile_idx = int(blockIdx.x) % tiles;
    int h_warp = threadIdx.x >> 4;
    int h_lane = threadIdx.x & 15;
    int row = tile_idx * 16 + h_warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W3G128>(stack, expert);
    int safe_row = row < width ? row : 0;
    const uint8_t* wr = weight_row<ZF_Q_W3G128>(w, safe_row);
    const __half* sr = scale_row<ZF_Q_W3G128>(w, safe_row);
    uint32_t wa, wb, wc;
    load_w3_lane<true>(wr, h_lane, wa, wb, wc);
    float s = __half2float(sr[h_lane >> 2]);
    zf_pdl_wait();
    for (int base_m = 0; base_m < cnt; base_m += 8) {
        int m_cur = cnt - base_m;
        if (m_cur > 8) m_cur = 8;
        int p_ids[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
        if (threadIdx.x < m_cur) tok_scales[threadIdx.x] = x_scales[p_ids[threadIdx.x]];
        int tot_q = m_cur * 64;
        for (int q = threadIdx.x; q < tot_q; q += 256) {
            int r = q >> 6;
            int q_in = q & 63;
            int chunk = q_in >> 2;
            int in_c0 = (q_in & 3) << 2;
            uint4 v = reinterpret_cast<const uint4*>(x_h2 + size_t(p_ids[r]) * 256)[q_in];
            __half2* dst = sx + r * ROW_STRIDE + chunk * 17 + in_c0;
            dst[0] = *reinterpret_cast<const __half2*>(&v.x);
            dst[1] = *reinterpret_cast<const __half2*>(&v.y);
            dst[2] = *reinterpret_cast<const __half2*>(&v.z);
            dst[3] = *reinterpret_cast<const __half2*>(&v.w);
        }
        __syncthreads();
        float acc[8] = {};
        if (row < width) {
            const __half2* sp = sx + h_lane * 17;
            if (m_cur == 1) dot_w3_32_f162<1>(wa, wb, wc, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 2) dot_w3_32_f162<2>(wa, wb, wc, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 3) dot_w3_32_f162<3>(wa, wb, wc, s, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 4) dot_w3_32_f162<4>(wa, wb, wc, s, sp, ROW_STRIDE, tok_scales, acc);
            else {
                dot_w3_32_f162<4>(wa, wb, wc, s, sp, ROW_STRIDE, tok_scales, acc);
                if (m_cur == 5) dot_w3_32_f162<1>(wa, wb, wc, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else if (m_cur == 6) dot_w3_32_f162<2>(wa, wb, wc, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else if (m_cur == 7) dot_w3_32_f162<3>(wa, wb, wc, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else dot_w3_32_f162<4>(wa, wb, wc, s, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cur) {
                float v = acc[r];
                #pragma unroll
                for (int d = 8; d > 0; d >>= 1) v += __shfl_down_sync(full_warp, v, d, 16);
                if (row < width && h_lane == 0) y[size_t(p_ids[r]) * width + row] = v;
            }
        }
        if (base_m + 8 < cnt) __syncthreads();
    }
    zf_pdl_trigger();
}

// Grouped W3G128 k=2048 gate_up+SiLU consuming pre-packed __half2 activations (hoisted weights across both K halves).
static __global__ void expert_gemv_w3_k2048_gateup_g4_packed(const uint32_t* x_h2, const float* x_scales, int top_k,
                                                             ZfExpertWeight stack,
                                                             const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                             const int32_t* u_pairs, const int32_t* u_num,
                                                             float* y, int width, int tiles) {
    int u_idx = int(blockIdx.x) / tiles;
    if (u_idx >= *u_num) return;
    constexpr int ROW_STRIDE = 32 * 17;
    __shared__ __half2 sx[4 * ROW_STRIDE];
    __shared__ float tok_scales[4];
    int tile_idx = int(blockIdx.x) % tiles;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = tile_idx * 8 + warp;
    int expert = u_exp[u_idx];
    int off = u_off[u_idx];
    int cnt = u_cnt[u_idx];
    ZfWeight w = expert_weight<ZF_Q_W3G128>(stack, expert);
    int safe_row = row < width ? row : 0;
    const uint8_t* gr = weight_row<ZF_Q_W3G128>(w, safe_row);
    const __half* gs = scale_row<ZF_Q_W3G128>(w, safe_row);
    const uint8_t* ur = weight_row<ZF_Q_W3G128>(w, safe_row + width);
    const __half* us = scale_row<ZF_Q_W3G128>(w, safe_row + width);
    uint32_t ga0, gb0, gc0, ga1, gb1, gc1, ua0, ub0, uc0, ua1, ub1, uc1;
    load_w3_lane<true>(gr, lane, ga0, gb0, gc0);
    float sg0 = __half2float(gs[lane >> 2]);
    load_w3_lane<true>(ur, lane, ua0, ub0, uc0);
    float su0 = __half2float(us[lane >> 2]);
    load_w3_lane<true>(gr, 32 + lane, ga1, gb1, gc1);
    float sg1 = __half2float(gs[(32 + lane) >> 2]);
    load_w3_lane<true>(ur, 32 + lane, ua1, ub1, uc1);
    float su1 = __half2float(us[(32 + lane) >> 2]);
    zf_pdl_wait();
    for (int base_m = 0; base_m < cnt; base_m += 4) {
        int m_cur = cnt - base_m;
        if (m_cur > 4) m_cur = 4;
        int p_ids[4], tok_ids[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            p_ids[r] = (r < m_cur) ? u_pairs[off + base_m + r] : 0;
            tok_ids[r] = p_ids[r] / top_k;
        }
        if (threadIdx.x < m_cur) tok_scales[threadIdx.x] = x_scales[tok_ids[threadIdx.x]];
        float ga[4] = {}, ua[4] = {};
        int tot_q = m_cur * 128;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            for (int q = threadIdx.x; q < tot_q; q += 256) {
                int r = q >> 7;
                int q_in = q & 127;
                int chunk = q_in >> 2;
                int in_c0 = (q_in & 3) << 2;
                uint4 v = reinterpret_cast<const uint4*>(x_h2 + size_t(tok_ids[r]) * 1024 + it * 512)[q_in];
                __half2* dst = sx + r * ROW_STRIDE + chunk * 17 + in_c0;
                dst[0] = *reinterpret_cast<const __half2*>(&v.x);
                dst[1] = *reinterpret_cast<const __half2*>(&v.y);
                dst[2] = *reinterpret_cast<const __half2*>(&v.z);
                dst[3] = *reinterpret_cast<const __half2*>(&v.w);
            }
            __syncthreads();
            if (row < width) {
                const __half2* sp = sx + lane * 17;
                uint32_t g_a = (it == 0) ? ga0 : ga1;
                uint32_t g_b = (it == 0) ? gb0 : gb1;
                uint32_t g_c = (it == 0) ? gc0 : gc1;
                float sg = (it == 0) ? sg0 : sg1;
                uint32_t u_a = (it == 0) ? ua0 : ua1;
                uint32_t u_b = (it == 0) ? ub0 : ub1;
                uint32_t u_c = (it == 0) ? uc0 : uc1;
                float su = (it == 0) ? su0 : su1;
                if (m_cur == 1) {
                    dot_w3_32_f162<1>(g_a, g_b, g_c, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w3_32_f162<1>(u_a, u_b, u_c, su, sp, ROW_STRIDE, tok_scales, ua);
                } else if (m_cur == 2) {
                    dot_w3_32_f162<2>(g_a, g_b, g_c, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w3_32_f162<2>(u_a, u_b, u_c, su, sp, ROW_STRIDE, tok_scales, ua);
                } else if (m_cur == 3) {
                    dot_w3_32_f162<3>(g_a, g_b, g_c, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w3_32_f162<3>(u_a, u_b, u_c, su, sp, ROW_STRIDE, tok_scales, ua);
                } else {
                    dot_w3_32_f162<4>(g_a, g_b, g_c, sg, sp, ROW_STRIDE, tok_scales, ga);
                    dot_w3_32_f162<4>(u_a, u_b, u_c, su, sp, ROW_STRIDE, tok_scales, ua);
                }
            }
            if (it == 0) __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < m_cur) {
                float g = warp_sum(ga[r]);
                float u = warp_sum(ua[r]);
                if (row < width && lane == 0) y[size_t(p_ids[r]) * width + row] = silu(g) * u;
            }
        }
        if (base_m + 4 < cnt) __syncthreads();
    }
    zf_pdl_trigger();
}

// Fast W4G128 dense linear for k=512 (e.g. shared_down 2048x512) at m=1..8.
// 16 half-warps x 16 lanes = 16 output rows/CTA; weights hoisted once above the token loop.
static __global__ void linear_w4_k512_f162(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m) {
    constexpr int ROW_STRIDE = 16 * 17;
    __shared__ __half2 sx[8 * ROW_STRIDE];
    __shared__ float tok_scales[8];
    int h_warp = threadIdx.x >> 4;
    int h_lane = threadIdx.x & 15;
    int row = int(blockIdx.x) * 16 + h_warp;
    uint4 gp = {};
    float sc = 0.0f;
    if (row < w.n) {
        const uint8_t* wr = weight_row<ZF_Q_W4G128>(w, row);
        const __half* sr = scale_row<ZF_Q_W4G128>(w, row);
        gp = zf_ld_stream_u4(reinterpret_cast<const uint4*>(wr + h_lane * 16));
        sc = __half2float(sr[h_lane >> 2]);
    }
    zf_pdl_wait();
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    for (int base_m = 0; base_m < m; base_m += 8) {
        int m_cur = m - base_m;
        if (m_cur > 8) m_cur = 8;
        if (warp < m_cur) {
            const float* xp = x + size_t(base_m + warp) * ldx;
            float v0[8], v1[8];
            float lmax = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int p = k * 32 + lane;
                int chunk = p >> 4;
                int in_c = p & 15;
                int c0 = chunk * 32 + (in_c >> 2) * 8 + (in_c & 3);
                v0[k] = xp[c0];
                v1[k] = xp[c0 + 4];
                lmax = fmaxf(lmax, fmaxf(fabsf(v0[k]), fabsf(v1[k])));
            }
            float amax = warp_max_f(lmax);
            float x_scale = (amax > 1e-12f) ? (amax * (1.0f / 128.0f)) : 0.0f;
            float x_inv = (amax > 1e-12f) ? (128.0f / amax) : 0.0f;
            if (lane == 0) tok_scales[warp] = x_scale;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int p = k * 32 + lane;
                int chunk = p >> 4;
                int in_c = p & 15;
                sx[warp * ROW_STRIDE + chunk * 17 + in_c] = __floats2half2_rn(v0[k] * x_inv, v1[k] * x_inv);
            }
        }
        __syncthreads();
        float acc[8] = {};
        if (row < w.n) {
            const __half2* sp = sx + h_lane * 17;
            if (m_cur == 1) dot_w4_16b_f162<1>(gp, sc, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 2) dot_w4_16b_f162<2>(gp, sc, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 3) dot_w4_16b_f162<3>(gp, sc, sp, ROW_STRIDE, tok_scales, acc);
            else if (m_cur == 4) dot_w4_16b_f162<4>(gp, sc, sp, ROW_STRIDE, tok_scales, acc);
            else {
                dot_w4_16b_f162<4>(gp, sc, sp, ROW_STRIDE, tok_scales, acc);
                if (m_cur == 5) dot_w4_16b_f162<1>(gp, sc, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else if (m_cur == 6) dot_w4_16b_f162<2>(gp, sc, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else if (m_cur == 7) dot_w4_16b_f162<3>(gp, sc, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
                else dot_w4_16b_f162<4>(gp, sc, sp + 4 * ROW_STRIDE, ROW_STRIDE, tok_scales + 4, acc + 4);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cur) {
                float v = acc[r];
                #pragma unroll
                for (int d = 8; d > 0; d >>= 1) v += __shfl_down_sync(full_warp, v, d, 16);
                if (row < w.n && h_lane == 0) y[size_t(base_m + r) * ldy + row] = v;
            }
        }
        if (base_m + 8 < m) __syncthreads();
    }
    zf_pdl_trigger();
}

// W4G128 -> FP16 Tensor Core GEMM (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, sm_80+).
// Preserves full 10-bit mantissa of W4G128 FP16 group scales with FP32 accumulation across
// Ampere/Ada/Hopper/Blackwell with zero extra VRAM and exact GSQ W4G128 weights.
// N_WARPS*K_WARPS == 4 (128 threads/CTA): (1,4) -> BN=16, BK=512; (2,2) -> BN=32, BK=256; (4,1) -> BN=64, BK=128.
static __device__ __forceinline__ uint32_t w4_byte_to_h2_scaled(uint32_t byte_val, __half2 s_h2) {
    uint32_t bx = (byte_val & 0xFFu) ^ 0x88u;
    // IEEE FP16 0x6400 = 1024.0 (10-bit mantissa -> LSB = 1.0); 0x6408 = 1032.0 = 1024 + 8.
    uint32_t bits = 0x64006400u | (bx & 0x0Fu) | ((bx & 0xF0u) << 12);
    const uint32_t bias_bits = 0x64086408u;
    __half2 h2 = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&bits),
                                 *reinterpret_cast<const __half2*>(&bias_bits)), s_h2);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

template<int N_WARPS, int K_WARPS, int BM_TILES>
static __global__ void linear_w4_tc_kernel(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BN = N_WARPS * 16;
    constexpr int BK = K_WARPS * 128;
    constexpr int BM = BM_TILES * 8;
    constexpr int BK_H2 = BK / 2;
    constexpr int BK_F4 = BK / 4;
    // +4 half2 pad makes stride === 4 (mod 32), so (group*4 + t4) hits 32 distinct banks with zero conflicts.
    constexpr int SX_STRIDE = BK_H2 + 4;

    union Shared {
        __half2 sx[BM * SX_STRIDE];
        float red[K_WARPS][BM][BN];
    };
    __shared__ Shared sh;

    int n_cta = int(blockIdx.x) * BN;
    int m_cta = int(blockIdx.y) * BM;
    int m_cur = m - m_cta;
    if (m_cur > BM) m_cur = BM;

    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warp = warp / K_WARPS;
    int k_warp = warp % K_WARPS;
    int group = lane >> 2;
    int t4 = lane & 3;

    int r0 = n_cta + n_warp * 16 + group;
    int r1 = r0 + 8;
    const uint8_t* wr0 = (r0 < w.n) ? weight_row<ZF_Q_W4G128>(w, r0) : nullptr;
    const uint8_t* wr1 = (r1 < w.n) ? weight_row<ZF_Q_W4G128>(w, r1) : nullptr;
    const __half* sr0 = (r0 < w.n) ? scale_row<ZF_Q_W4G128>(w, r0) : nullptr;
    const __half* sr1 = (r1 < w.n) ? scale_row<ZF_Q_W4G128>(w, r1) : nullptr;
    bool stream_w = (gridDim.y == 1);

    auto load_group = [&](int g, uint4& q0, uint4& q1, __half2& s0_h2, __half2& s1_h2) {
        if (wr0) {
            const uint4* p0 = reinterpret_cast<const uint4*>(wr0 + size_t(g) * 64 + t4 * 16);
            q0 = stream_w ? zf_ld_stream_u4(p0) : *p0;
            s0_h2 = __half2half2(sr0[g]);
        } else {
            q0 = {};
            s0_h2 = __float2half2_rn(0.0f);
        }
        if (wr1) {
            const uint4* p1 = reinterpret_cast<const uint4*>(wr1 + size_t(g) * 64 + t4 * 16);
            q1 = stream_w ? zf_ld_stream_u4(p1) : *p1;
            s1_h2 = __half2half2(sr1[g]);
        } else {
            q1 = {};
            s1_h2 = __float2half2_rn(0.0f);
        }
    };

    uint4 q0, q1;
    __half2 s0_h2, s1_h2;
    load_group(k_warp, q0, q1, s0_h2, s1_h2);
    zf_pdl_wait();

    float acc[BM_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < BM_TILES; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    int shf = t4 * 8;
    constexpr int TOT_F4 = BM * BK_F4;
    for (int k_base = 0; k_base < w.k; k_base += BK) {
        for (int idx = threadIdx.x; idx < TOT_F4; idx += 128) {
            int mr = idx / BK_F4;
            int kc4 = idx % BK_F4;
            if (mr < m_cur) {
                float4 xv = *reinterpret_cast<const float4*>(x + size_t(m_cta + mr) * ldx + k_base + kc4 * 4);
                sh.sx[mr * SX_STRIDE + kc4 * 2]     = __floats2half2_rn(xv.x, xv.y);
                sh.sx[mr * SX_STRIDE + kc4 * 2 + 1] = __floats2half2_rn(xv.z, xv.w);
            } else {
                sh.sx[mr * SX_STRIDE + kc4 * 2]     = __float2half2_rn(0.0f);
                sh.sx[mr * SX_STRIDE + kc4 * 2 + 1] = __float2half2_rn(0.0f);
            }
        }
        __syncthreads();

        // Software-pipeline next K-group's weight loads before the MMA loop so GDDR7 latency overlaps Tensor Core compute.
        uint4 nq0, nq1;
        __half2 ns0_h2, ns1_h2;
        bool has_next = (k_base + BK < w.k);
        if (has_next) {
            load_group(((k_base + BK) >> 7) + k_warp, nq0, nq1, ns0_h2, ns1_h2);
        }

        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            int src = sub >> 1;
            uint32_t w0_lo = (sub & 1) ? q0.z : q0.x;
            uint32_t w0_hi = (sub & 1) ? q0.w : q0.y;
            uint32_t w1_lo = (sub & 1) ? q1.z : q1.x;
            uint32_t w1_hi = (sub & 1) ? q1.w : q1.y;
            uint32_t u00 = __shfl_sync(full_warp, w0_lo, src, 4);
            uint32_t u01 = __shfl_sync(full_warp, w0_hi, src, 4);
            uint32_t u10 = __shfl_sync(full_warp, w1_lo, src, 4);
            uint32_t u11 = __shfl_sync(full_warp, w1_hi, src, 4);

            uint32_t a0 = w4_byte_to_h2_scaled(u00 >> shf, s0_h2);
            uint32_t a1 = w4_byte_to_h2_scaled(u10 >> shf, s1_h2);
            uint32_t a2 = w4_byte_to_h2_scaled(u01 >> shf, s0_h2);
            uint32_t a3 = w4_byte_to_h2_scaled(u11 >> shf, s1_h2);

            int kh2 = k_warp * 64 + sub * 8;
            #pragma unroll
            for (int mt = 0; mt < BM_TILES; ++mt) {
                int mr = mt * 8 + group;
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(&sh.sx[mr * SX_STRIDE + kh2]);
                uint32_t b0 = sp[t4];
                uint32_t b1 = sp[t4 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[mt][0]), "+f"(acc[mt][1]), "+f"(acc[mt][2]), "+f"(acc[mt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        if (has_next) {
            q0 = nq0; q1 = nq1; s0_h2 = ns0_h2; s1_h2 = ns1_h2;
            __syncthreads();
        }
    }

    if constexpr (K_WARPS == 1) {
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            int m0 = m_cta + mt * 8 + t4 * 2;
            int m1 = m0 + 1;
            if (r0 < w.n) {
                if (m0 < m) y[size_t(m0) * ldy + r0] = acc[mt][0];
                if (m1 < m) y[size_t(m1) * ldy + r0] = acc[mt][1];
            }
            if (r1 < w.n) {
                if (m0 < m) y[size_t(m0) * ldy + r1] = acc[mt][2];
                if (m1 < m) y[size_t(m1) * ldy + r1] = acc[mt][3];
            }
        }
    } else {
        __syncthreads();
        int n_off = n_warp * 16;
        #pragma unroll
        for (int mt = 0; mt < BM_TILES; ++mt) {
            int ml0 = mt * 8 + t4 * 2;
            sh.red[k_warp][ml0][n_off + group]         = acc[mt][0];
            sh.red[k_warp][ml0 + 1][n_off + group]     = acc[mt][1];
            sh.red[k_warp][ml0][n_off + group + 8]     = acc[mt][2];
            sh.red[k_warp][ml0 + 1][n_off + group + 8] = acc[mt][3];
        }
        __syncthreads();
        int tot_out = m_cur * BN;
        for (int idx = threadIdx.x; idx < tot_out; idx += 128) {
            int ml = idx / BN;
            int nl = idx % BN;
            int out_n = n_cta + nl;
            if (out_n < w.n) {
                float sum = sh.red[0][ml][nl];
                #pragma unroll
                for (int kw = 1; kw < K_WARPS; ++kw) sum += sh.red[kw][ml][nl];
                y[size_t(m_cta + ml) * ldy + out_n] = sum;
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();
#endif
}

static inline int w4_tc_min_m_threshold() {
    static int val = -1;
    if (val < 0) {
        const char* env = getenv("ZINFER_W4_TC_MIN_M");
        val = (env && env[0]) ? atoi(env) : 5;
    }
    return val;
}

static void launch_linear_w4_tc(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, cudaStream_t stream) {
    if (w.n < 4096 && (w.k & 511) == 0) {
        int gx = (w.n + 15) / 16;
        if (m <= 8) {
            zf_launch_pdl(dim3(gx, 1, 1), 128, 0, stream, linear_w4_tc_kernel<1, 4, 1>, x, ldx, w, y, ldy, m);
        } else {
            int gy = (m + 15) / 16;
            zf_launch_pdl(dim3(gx, gy, 1), 128, 0, stream, linear_w4_tc_kernel<1, 4, 2>, x, ldx, w, y, ldy, m);
        }
    } else if (w.n < 16384 && (w.k & 255) == 0) {
        int gx = (w.n + 31) / 32;
        if (m <= 8) {
            zf_launch_pdl(dim3(gx, 1, 1), 128, 0, stream, linear_w4_tc_kernel<2, 2, 1>, x, ldx, w, y, ldy, m);
        } else if (m <= 16) {
            zf_launch_pdl(dim3(gx, 1, 1), 128, 0, stream, linear_w4_tc_kernel<2, 2, 2>, x, ldx, w, y, ldy, m);
        } else {
            int gy = (m + 31) / 32;
            zf_launch_pdl(dim3(gx, gy, 1), 128, 0, stream, linear_w4_tc_kernel<2, 2, 4>, x, ldx, w, y, ldy, m);
        }
    } else {
        int gx = (w.n + 63) / 64;
        if (m <= 8) {
            zf_launch_pdl(dim3(gx, 1, 1), 128, 0, stream, linear_w4_tc_kernel<4, 1, 1>, x, ldx, w, y, ldy, m);
        } else if (m <= 16) {
            zf_launch_pdl(dim3(gx, 1, 1), 128, 0, stream, linear_w4_tc_kernel<4, 1, 2>, x, ldx, w, y, ldy, m);
        } else {
            int gy = (m + 31) / 32;
            zf_launch_pdl(dim3(gx, gy, 1), 128, 0, stream, linear_w4_tc_kernel<4, 1, 4>, x, ldx, w, y, ldy, m);
        }
    }
}

template<int Q, bool GateUp>
static void launch_expert_grouped_format(const float* x, int ldx, const uint32_t* x_h2, const float* x_scales,
                                         int T, int top_k, ZfExpertWeight w,
                                         const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                         const int32_t* u_pairs, const int32_t* u_num,
                                         float* y, int width, cudaStream_t stream) {
    int pairs = T * top_k;
    int max_u = pairs < w.n_experts ? pairs : w.n_experts;
    if constexpr (Q == ZF_Q_W4G128 || Q == ZF_Q_W3G128 || Q == ZF_Q_W2G128) {
        if (aligned16(w.data)) {
            if constexpr (!GateUp) {
                if (w.k == 512) {
                    if constexpr (Q == ZF_Q_W4G128) {
                        int tiles = (width + 15) / 16;
                        if (x_h2 && x_scales) {
                            zf_launch_pdl(max_u * tiles, 256, 0, stream, expert_gemv_w4_k512_g8_packed,
                                x_h2, x_scales, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        } else {
                            expert_gemv_w4_k512_g8<<<max_u * tiles, 256, 0, stream>>>(
                                x, ldx, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        }
                    } else if constexpr (Q == ZF_Q_W3G128) {
                        int tiles = (width + 15) / 16;
                        if (x_h2 && x_scales) {
                            zf_launch_pdl(max_u * tiles, 256, 0, stream, expert_gemv_w3_k512_g8_packed,
                                x_h2, x_scales, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        } else {
                            zf_launch_pdl(max_u * tiles, 256, 0, stream, expert_gemv_w3_k512_g8,
                                x, ldx, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        }
                    } else {
                        int tiles = (width + 31) / 32;
                        if (x_h2 && x_scales) {
                            zf_launch_pdl(max_u * tiles, 256, 0, stream, expert_gemv_w2_k512_g8_packed,
                                x_h2, x_scales, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        } else {
                            zf_launch_pdl(max_u * tiles, 256, 0, stream, expert_gemv_w2_k512_g8,
                                x, ldx, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        }
                    }
                    return;
                }
            } else {
                if (w.k == 2048) {
                    int tiles = (width + 7) / 8;
                    if constexpr (Q == ZF_Q_W4G128) {
                        if (x_h2 && x_scales) {
                            zf_launch_pdl(max_u * tiles, 256, 0, stream, expert_gemv_w4_k2048_gateup_g4_packed,
                                x_h2, x_scales, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        } else {
                            expert_gemv_w4_k2048_gateup_g4<<<max_u * tiles, 256, 0, stream>>>(
                                x, ldx, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        }
                    } else if constexpr (Q == ZF_Q_W3G128) {
                        if (x_h2 && x_scales) {
                            zf_launch_pdl(max_u * tiles, 256, 0, stream, expert_gemv_w3_k2048_gateup_g4_packed,
                                x_h2, x_scales, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        } else {
                            zf_launch_pdl(max_u * tiles, 256, 0, stream, expert_gemv_w3_k2048_gateup_g4,
                                x, ldx, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        }
                    } else {
                        if (x_h2 && x_scales) {
                            zf_launch_pdl(max_u * tiles, 256, 0, stream, expert_gemv_w2_k2048_gateup_g4_packed,
                                x_h2, x_scales, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        } else {
                            zf_launch_pdl(max_u * tiles, 256, 0, stream, expert_gemv_w2_k2048_gateup_g4,
                                x, ldx, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles);
                        }
                    }
                    return;
                }
            }
        }
    }
    int tiles = (width + gemv_warps - 1) / gemv_warps;
    int tile = cache_width<Q, 4, 1>(w.k);
    int pitch = staged_index<Q>(tile);
    expert_gemv_grouped<Q, GateUp><<<max_u * tiles, gemv_threads, size_t(4) * pitch * sizeof(float), stream>>>(
        x, ldx, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, tiles, tile, pitch);
}

template<bool GateUp>
static cudaError_t launch_expert_grouped(const float* x, int ldx, const uint32_t* x_h2, const float* x_scales,
                                         int T, int top_k, ZfExpertWeight w,
                                         const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                         const int32_t* u_pairs, const int32_t* u_num,
                                         float* y, cudaStream_t stream) {
    int width = GateUp ? w.n / 2 : w.n;
    if (T <= 0 || top_k <= 0 || width <= 0) return cudaSuccess;
    switch (w.qtype) {
        case ZF_Q_F32: launch_expert_grouped_format<ZF_Q_F32, GateUp>(x, ldx, x_h2, x_scales, T, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, stream); break;
        case ZF_Q_BF16: launch_expert_grouped_format<ZF_Q_BF16, GateUp>(x, ldx, x_h2, x_scales, T, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, stream); break;
        case ZF_Q_W4G128: launch_expert_grouped_format<ZF_Q_W4G128, GateUp>(x, ldx, x_h2, x_scales, T, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, stream); break;
        case ZF_Q_W3G128: launch_expert_grouped_format<ZF_Q_W3G128, GateUp>(x, ldx, x_h2, x_scales, T, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, stream); break;
        case ZF_Q_W2G128: launch_expert_grouped_format<ZF_Q_W2G128, GateUp>(x, ldx, x_h2, x_scales, T, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, width, stream); break;
        case ZF_Q_NVFP4_G16:
            if constexpr (GateUp) {
                return cudaError_t(zf_nvfp4_g16_moe_gate_up_swiglu_grouped_pre(x, ldx, x_h2, x_scales, T, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, stream));
            } else {
                return cudaError_t(zf_nvfp4_g16_moe_down_grouped_pre(x, x_h2, x_scales, T, top_k, w, u_exp, u_off, u_cnt, u_pairs, u_num, y, stream));
            }
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

static __global__ void f32_to_bf16_kernel(const float* src, int lds, int rows, int cols, uint16_t* dst, int ldd) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(rows) * size_t(cols);
    if (idx >= total) return;
    int r = int(idx / cols);
    int c = int(idx % cols);
    dst[size_t(r) * ldd + c] = __bfloat16_as_ushort(__float2bfloat16(src[size_t(r) * lds + c]));
}

static __global__ void f32_to_bf16_vec4_kernel(const float* src, int lds, int rows, int cols, uint16_t* dst, int ldd) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    int cols4 = cols / 4;
    size_t total4 = size_t(rows) * size_t(cols4);
    if (idx >= total4) return;
    int r = int(idx / cols4);
    int c4 = int(idx % cols4);
    float4 v = reinterpret_cast<const float4*>(src + size_t(r) * lds)[c4];
    __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 out2;
    out2.x = *reinterpret_cast<const uint32_t*>(&lo);
    out2.y = *reinterpret_cast<const uint32_t*>(&hi);
    reinterpret_cast<uint2*>(dst + size_t(r) * ldd)[c4] = out2;
}

// One warp per 128-element group: each lane handles 4 consecutive elements (2 packed bytes).
static __global__ void quantize_bf16_to_w4g128_kernel(const uint16_t* src_bf16, int rows, int k,
                                                      uint8_t* dst_q, uint16_t* dst_scales) {
    const int ng = k / 128;
    const size_t g_id = size_t(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x / 32);
    const int lane = threadIdx.x & 31;
    if (g_id >= size_t(rows) * size_t(ng)) return;
    const int row = int(g_id / ng);
    const int g = int(g_id % ng);
    const int col0 = g * 128 + lane * 4;
    const uint16_t* srow = src_bf16 + size_t(row) * k + col0;
    float v0 = bf16(srow[0]);
    float v1 = bf16(srow[1]);
    float v2 = bf16(srow[2]);
    float v3 = bf16(srow[3]);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(full_warp, amax, d));
    float scale = fmaxf(amax / 7.0f, 1e-8f);
    float inv = 1.0f / scale;
    auto q4 = [&](float v) -> uint8_t {
        int qi = __float2int_rn(v * inv);
        if (qi < -8) qi = -8;
        if (qi > 7) qi = 7;
        return uint8_t(qi & 15);
    };
    uint8_t b0 = q4(v0) | (q4(v1) << 4);
    uint8_t b1 = q4(v2) | (q4(v3) << 4);
    uint8_t* drow = dst_q + size_t(row) * (k / 2) + g * 64 + lane * 2;
    drow[0] = b0;
    drow[1] = b1;
    if (lane == 0) {
        dst_scales[g_id] = __half_as_ushort(__float2half(scale));
    }
}

template<bool GateUp>
static cudaError_t launch_expert(const float* x, int ldx, int T, const int32_t* topk_idx, int top_k,
                                ZfExpertWeight w, float* y, cudaStream_t stream) {
    int width = GateUp ? w.n / 2 : w.n;
    if (T <= 0 || top_k <= 0 || width <= 0) return cudaSuccess;
    switch (w.qtype) {
        case ZF_Q_F32: launch_expert_format<ZF_Q_F32, GateUp>(x, ldx, T, topk_idx, top_k, w, y, width, stream); break;
        case ZF_Q_BF16: launch_expert_format<ZF_Q_BF16, GateUp>(x, ldx, T, topk_idx, top_k, w, y, width, stream); break;
        case ZF_Q_W4G128: launch_expert_format<ZF_Q_W4G128, GateUp>(x, ldx, T, topk_idx, top_k, w, y, width, stream); break;
        case ZF_Q_W3G128: launch_expert_format<ZF_Q_W3G128, GateUp>(x, ldx, T, topk_idx, top_k, w, y, width, stream); break;
        case ZF_Q_W2G128: launch_expert_format<ZF_Q_W2G128, GateUp>(x, ldx, T, topk_idx, top_k, w, y, width, stream); break;
        case ZF_Q_NVFP4_G16:
            if constexpr (GateUp) {
                return cudaError_t(zf_nvfp4_g16_moe_gate_up_swiglu(x, ldx, T, topk_idx, top_k, w, y, stream));
            } else {
                return cudaError_t(zf_nvfp4_g16_moe_down(x, T, topk_idx, top_k, w, y, stream));
            }
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
template<int V>
static __global__ void moe_combine(const float* out_pairs, const float* topk_w, int top_k, int D, const float* shared,
                                   int ld_shared, const float* shared_gate_logit, int ld_sg, float* y, int ldy, int tiles) {
    size_t t = blockIdx.x / tiles, pair = t * top_k;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(D, base + elem_tile);
    zf_pdl_wait();
    float gate = shared ? sigmoid(shared_gate_logit[t * ld_sg]) : 0.0f;
    for (int d = base + threadIdx.x * V; d < end; d += blockDim.x * V) {
        Pack<V> sum{};
        // Each channel keeps the exact same deterministic j accumulation order.
        for (int j = 0; j < top_k; ++j) {
            float weight = topk_w[pair + j];
            Pack<V> a = load_pack<V>(out_pairs + (pair + j) * D + d);
            #pragma unroll
            for (int i = 0; i < V; ++i) sum.v[i] = fmaf(weight, a.v[i], sum.v[i]);
        }
        if (shared) {
            Pack<V> a = load_pack<V>(shared + t * ld_shared + d);
            #pragma unroll
            for (int i = 0; i < V; ++i) sum.v[i] = fmaf(gate, a.v[i], sum.v[i]);
        }
        store_pack(y + t * ldy + d, sum);
    }
    __syncthreads();
    zf_pdl_trigger();
}

template<int V>
static __global__ void hc_lo_silu(float* lo, int ld, int n, float scale, int tiles) {
    lo += size_t(blockIdx.x / tiles) * ld;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(n, base + elem_tile);
    for (int i = base + threadIdx.x * V; i < end; i += blockDim.x * V) {
        Pack<V> a = load_pack<V>(lo + i);
        #pragma unroll
        for (int j = 0; j < V; ++j) a.v[j] = silu(a.v[j] * scale);
        store_pack(lo + i, a);
    }
}

template<int V>
static __global__ void hc_mix(const float* xn, const float* gate, int hc, int D, float* mixed, int tiles) {
    size_t t = blockIdx.x / tiles;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(D, base + elem_tile);
    xn += t * hc * D;
    gate += t * hc * D;
    mixed += t * D;
    for (int i = base + threadIdx.x * V; i < end; i += blockDim.x * V) {
        Pack<V> sum{};
        for (int c = 0; c < hc; ++c) {
            size_t off = size_t(c) * D + i;
            Pack<V> a = load_pack<V>(xn + off), g = load_pack<V>(gate + off);
            #pragma unroll
            for (int j = 0; j < V; ++j) sum.v[j] = fmaf(a.v[j], sigmoid(g.v[j]), sum.v[j]);
        }
        #pragma unroll
        for (int j = 0; j < V; ++j) sum.v[j] /= float(hc);
        store_pack(mixed + i, sum);
    }
}

// Fused hc_lo_silu + BF16 up-projection [4*D, R] + hc_mix for hc == 4, T <= 64, R <= 64.
// Eliminates s.gate HBM traffic, f32->bf16 cast, and tiny-K cublasGemmEx launches (80x per step).
template<int MaxR>
static __global__ void hc_up_mix_bf16_hc4(const float* xn, const float* lo, int ld_lo,
                                          const uint16_t* w_up, int T, int D, int r, float* mixed) {
    extern __shared__ float slo[];
    const int tid = threadIdx.x;
    const int total_lo = T * r;
    for (int i = tid; i < total_lo; i += 64) {
        int t = i / r;
        int k = i % r;
        slo[i] = silu(lo[size_t(t) * ld_lo + k] * 0.25f);
    }
    __syncthreads();
    const int d = int(blockIdx.x) * 16 + (tid >> 2);
    const int c = tid & 3;
    float wr[MaxR];
    if (d < D) {
        const uint16_t* wrow = w_up + size_t(c * D + d) * r;
        if constexpr (MaxR == 36) {
            const uint32_t* w2 = reinterpret_cast<const uint32_t*>(wrow);
            #pragma unroll
            for (int k = 0; k < 18; ++k) {
                __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(w2 + k);
                float2 f2 = __bfloat1622float2(b2);
                wr[2 * k] = f2.x;
                wr[2 * k + 1] = f2.y;
            }
        } else {
            for (int k = 0; k < r; ++k) wr[k] = bf16(wrow[k]);
        }
    }
    for (int t = 0; t < T; ++t) {
        float v = 0.0f;
        if (d < D) {
            const float* lt = slo + t * r;
            float g = 0.0f;
            if constexpr (MaxR == 36) {
                #pragma unroll
                for (int k = 0; k < 36; ++k) g = fmaf(lt[k], wr[k], g);
            } else {
                for (int k = 0; k < r; ++k) g = fmaf(lt[k], wr[k], g);
            }
            v = xn[(size_t(t) * 4 + c) * D + d] * sigmoid(g);
        }
        v += __shfl_down_sync(full_warp, v, 2, 4);
        v += __shfl_down_sync(full_warp, v, 1, 4);
        if (d < D && c == 0) mixed[size_t(t) * D + d] = v * 0.25f;
    }
}

template<int V>
static __global__ void hc_combine(float* res, const float* y, int ldy, const float* inject, int ld_inject, float inj_scale,
                                  const float* chan_gate, int hc, int D, int tiles) {
    size_t tc = blockIdx.x / tiles, t = tc / hc;
    int c = tc % hc;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(D, base + elem_tile);
    float g = 2.0f * sigmoid(inject[t * ld_inject + c] * inj_scale);
    res += tc * D;
    y += t * ldy;
    for (int i = base + threadIdx.x * V; i < end; i += blockDim.x * V) {
        Pack<V> a = load_pack<V>(y + i), r = load_pack<V>(res + i);
        if (chan_gate) {
            Pack<V> cg = load_pack<V>(chan_gate + i);
            #pragma unroll
            for (int j = 0; j < V; ++j) a.v[j] *= cg.v[j];
        }
        #pragma unroll
        for (int j = 0; j < V; ++j) r.v[j] = fmaf(a.v[j], g, r.v[j]);
        store_pack(res + i, r);
    }
}

} // namespace

int zf_linear(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, int accumulate, cudaStream_t stream) {
    if (m <= 0 || w.n <= 0) return 0;
    if (w.qtype == ZF_Q_W4G128 && !accumulate && aligned16(w.data)) {
        int tc_min = w4_tc_min_m_threshold();
        if (tc_min > 0 && m >= tc_min && w.n >= 512 && w.k >= 512 && (w.k & 127) == 0 && aligned16(x) && (ldx & 3) == 0) {
            launch_linear_w4_tc(x, ldx, w, y, ldy, m, stream);
            return cudaGetLastError();
        }
        if (w.n >= 512 && m >= 1 && m <= 64) {
            if (w.k == 512) {
                zf_launch_pdl((w.n + 15) / 16, 256, 0, stream, linear_w4_k512_f162, x, ldx, w, y, ldy, m);
                return cudaGetLastError();
            }
            if (w.k == 2048) {
                zf_launch_pdl((w.n + 7) / 8, 256, 0, stream, linear_w4_f162<2>, x, ldx, w, y, ldy, m);
                return cudaGetLastError();
            }
            if (w.k == 4096) {
                zf_launch_pdl((w.n + 7) / 8, 256, 0, stream, linear_w4_f162<4>, x, ldx, w, y, ldy, m);
                return cudaGetLastError();
            }
        }
    }
    switch (w.qtype) {
        case ZF_Q_F32: launch_linear<ZF_Q_F32>(x, ldx, w, y, ldy, m, accumulate != 0, stream); break;
        case ZF_Q_BF16: launch_linear<ZF_Q_BF16>(x, ldx, w, y, ldy, m, accumulate != 0, stream); break;
        case ZF_Q_W4G128: launch_linear<ZF_Q_W4G128>(x, ldx, w, y, ldy, m, accumulate != 0, stream); break;
        case ZF_Q_W3G128: launch_linear<ZF_Q_W3G128>(x, ldx, w, y, ldy, m, accumulate != 0, stream); break;
        case ZF_Q_W2G128: launch_linear<ZF_Q_W2G128>(x, ldx, w, y, ldy, m, accumulate != 0, stream); break;
        case ZF_Q_NVFP4_G16: return zf_nvfp4_g16_linear(x, ldx, w, y, ldy, m, accumulate, stream);
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

int zf_f32_to_bf16(const float* src, int lds, int rows, int cols, uint16_t* dst, int ldd, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return 0;
    if ((cols | lds | ldd) % 4 == 0 && aligned16(src) && (reinterpret_cast<uintptr_t>(dst) & 7u) == 0) {
        size_t total4 = size_t(rows) * size_t(cols / 4);
        int grid = int((total4 + threads - 1) / threads);
        f32_to_bf16_vec4_kernel<<<grid, threads, 0, stream>>>(src, lds, rows, cols, dst, ldd);
    } else {
        size_t total = size_t(rows) * size_t(cols);
        int grid = int((total + threads - 1) / threads);
        f32_to_bf16_kernel<<<grid, threads, 0, stream>>>(src, lds, rows, cols, dst, ldd);
    }
    return cudaGetLastError();
}

int zf_quantize_bf16_to_w4g128(const uint16_t* src_bf16, int rows, int k, uint8_t* dst_q, uint16_t* dst_scales, cudaStream_t stream) {
    if (rows <= 0 || k <= 0) return 0;
    if (k % 128 != 0) return cudaErrorInvalidValue;
    size_t total_groups = size_t(rows) * size_t(k / 128);
    constexpr int warps_per_blk = 4;
    int grid = int((total_groups + warps_per_blk - 1) / warps_per_blk);
    quantize_bf16_to_w4g128_kernel<<<grid, warps_per_blk * 32, 0, stream>>>(src_bf16, rows, k, dst_q, dst_scales);
    return cudaGetLastError();
}

int zf_dequant_weight(ZfWeight w, float* out, cudaStream_t stream) {
    if (w.n <= 0 || w.k <= 0) return 0;
    if (w.qtype == ZF_Q_NVFP4_G16) return zf_nvfp4_g16_dequant_weight(w, out, stream);
    int grid = blocks(size_t(w.n) * w.k, threads);
    switch (w.qtype) {
        case ZF_Q_F32: dequant_weight<ZF_Q_F32><<<grid, threads, 0, stream>>>(w, out); break;
        case ZF_Q_BF16: dequant_weight<ZF_Q_BF16><<<grid, threads, 0, stream>>>(w, out); break;
        case ZF_Q_W4G128: dequant_weight<ZF_Q_W4G128><<<grid, threads, 0, stream>>>(w, out); break;
        case ZF_Q_W3G128: dequant_weight<ZF_Q_W3G128><<<grid, threads, 0, stream>>>(w, out); break;
        case ZF_Q_W2G128: dequant_weight<ZF_Q_W2G128><<<grid, threads, 0, stream>>>(w, out); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

int zf_embed(const uint16_t* table, const int32_t* tokens, int T, int D, int n_streams, float* out, cudaStream_t stream) {
    if (T <= 0 || D <= 0 || n_streams <= 0) return 0;
    int tiles = row_tiles(D);
    if (D % 4 == 0 && aligned16(out) && (reinterpret_cast<uintptr_t>(table) & 7u) == 0)
        embed<4><<<T * tiles, elem_threads, 0, stream>>>(table, tokens, D, n_streams, out, tiles);
    else
        embed<1><<<T * tiles, elem_threads, 0, stream>>>(table, tokens, D, n_streams, out, tiles);
    return cudaGetLastError();
}

int zf_scatter_mm_embeds_bf16(const uint16_t* mm_embeds_bf16, const int32_t* mm_rows, int n_mm, int D, int n_streams,
                              float* out, cudaStream_t stream) {
    if (n_mm <= 0 || D <= 0 || n_streams <= 0) return 0;
    int tiles = row_tiles(D);
    if (D % 4 == 0 && aligned16(out) && (reinterpret_cast<uintptr_t>(mm_embeds_bf16) & 7u) == 0)
        scatter_mm_embeds_bf16<4><<<n_mm * tiles, elem_threads, 0, stream>>>(mm_embeds_bf16, mm_rows, D, n_streams, out, tiles);
    else
        scatter_mm_embeds_bf16<1><<<n_mm * tiles, elem_threads, 0, stream>>>(mm_embeds_bf16, mm_rows, D, n_streams, out, tiles);
    return cudaGetLastError();
}

int zf_embed_w4(const uint8_t* table_q, const void* table_scales, const int32_t* tokens, int T, int D, int n_streams,
                float* out, cudaStream_t stream) {
    if (T <= 0 || D <= 0 || n_streams <= 0) return 0;
    if (D % 128 != 0) return cudaErrorInvalidValue;
    const uint16_t* scales_u16 = static_cast<const uint16_t*>(table_scales);
    int tiles = row_tiles(D);
    if (D % 4 == 0 && aligned16(out))
        embed_w4<4><<<T * tiles, elem_threads, 0, stream>>>(table_q, scales_u16, tokens, D, n_streams, out, tiles);
    else
        embed_w4<1><<<T * tiles, elem_threads, 0, stream>>>(table_q, scales_u16, tokens, D, n_streams, out, tiles);
    return cudaGetLastError();
}

int zf_embed_soft(const uint16_t* table, const int32_t* soft_ids, const float* soft_weights,
                  int T, int K, int D, int n_streams, float* out, cudaStream_t stream) {
    if (T <= 0 || K <= 0 || D <= 0 || n_streams <= 0) return 0;
    int tiles = row_tiles(D);
    if (D % 4 == 0 && aligned16(out) && (reinterpret_cast<uintptr_t>(table) & 7u) == 0)
        embed_soft<4><<<T * tiles, elem_threads, 0, stream>>>(table, soft_ids, soft_weights, K, D, n_streams, out, tiles);
    else
        embed_soft<1><<<T * tiles, elem_threads, 0, stream>>>(table, soft_ids, soft_weights, K, D, n_streams, out, tiles);
    return cudaGetLastError();
}

int zf_embed_w4_soft(const uint8_t* table_q, const void* table_scales, const int32_t* soft_ids, const float* soft_weights,
                     int T, int K, int D, int n_streams, float* out, cudaStream_t stream) {
    if (T <= 0 || K <= 0 || D <= 0 || n_streams <= 0) return 0;
    if (D % 128 != 0) return cudaErrorInvalidValue;
    const uint16_t* scales_u16 = static_cast<const uint16_t*>(table_scales);
    int tiles = row_tiles(D);
    if (D % 4 == 0 && aligned16(out))
        embed_w4_soft<4><<<T * tiles, elem_threads, 0, stream>>>(table_q, scales_u16, soft_ids, soft_weights, K, D, n_streams, out, tiles);
    else
        embed_w4_soft<1><<<T * tiles, elem_threads, 0, stream>>>(table_q, scales_u16, soft_ids, soft_weights, K, D, n_streams, out, tiles);
    return cudaGetLastError();
}

int zf_rmsnorm(const float* x, int ldx, const float* w, int w_rows, float w_off, int rows, int dim, float eps, float* y, int ldy,
               cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return 0;
    if ((dim | ldx | ldy) % 4 == 0 && aligned16(x) && aligned16(w) && aligned16(y))
        rmsnorm<4><<<rows, threads, 0, stream>>>(x, ldx, w, w_rows, w_off, dim, eps, y, ldy);
    else
        rmsnorm<1><<<rows, threads, 0, stream>>>(x, ldx, w, w_rows, w_off, dim, eps, y, ldy);
    return cudaGetLastError();
}

int zf_layernorm(const float* x, int ldx, const float* w, const float* b, int rows, int dim, float eps, float* y, int ldy,
                 cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return 0;
    if ((dim | ldx | ldy) % 4 == 0 && aligned16(x) && aligned16(w) && aligned16(b) && aligned16(y))
        layernorm<4><<<rows, threads, 0, stream>>>(x, ldx, w, b, dim, eps, y, ldy);
    else
        layernorm<1><<<rows, threads, 0, stream>>>(x, ldx, w, b, dim, eps, y, ldy);
    return cudaGetLastError();
}

int zf_silu_mul(const float* a, int lda, const float* b, int ldb, int rows, int n, float* y, int ldy,
                uint16_t* y_bf16, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return 0;
    int tiles = row_tiles(n);
    if ((n | lda | ldb | ldy) % 4 == 0 && aligned16(a) && aligned16(b) && aligned16(y) &&
        (!y_bf16 || ((reinterpret_cast<uintptr_t>(y_bf16) & 7u) == 0)))
        silu_mul<4><<<rows * tiles, elem_threads, 0, stream>>>(a, lda, b, ldb, n, y, ldy, y_bf16, tiles);
    else
        silu_mul<1><<<rows * tiles, elem_threads, 0, stream>>>(a, lda, b, ldb, n, y, ldy, y_bf16, tiles);
    return cudaGetLastError();
}

int zf_axpy(const float* x, const float* z, float alpha, int64_t n, float* y, cudaStream_t stream) {
    if (n <= 0) return 0;
    if (aligned16(x) && aligned16(z) && aligned16(y))
        axpy<4><<<blocks(size_t(n), threads * 4), threads, 0, stream>>>(x, z, alpha, size_t(n), y);
    else
        axpy<1><<<blocks(size_t(n), threads), threads, 0, stream>>>(x, z, alpha, size_t(n), y);
    return cudaGetLastError();
}

int zf_gather_rows(const float* src, int ld_src, const int32_t* rows, int n_rows, int width, float* dst, int ld_dst, cudaStream_t stream) {
    if (n_rows <= 0 || width <= 0) return 0;
    gather_rows<<<n_rows, threads, 0, stream>>>(src, ld_src, rows, width, dst, ld_dst);
    return cudaGetLastError();
}

int zf_moe_router_topk(const float* logits, int ld, int T, int n_experts, int top_k, int32_t* topk_idx, float* topk_w, cudaStream_t stream) {
    if (T <= 0 || n_experts <= 0 || top_k <= 0) return 0;
    if (top_k > 16 || top_k > n_experts) return cudaErrorInvalidValue;
    if (n_experts <= 256 && top_k <= 8)
        zf_launch_pdl(T, threads, 0, stream, router_top8, logits, ld, n_experts, top_k, topk_idx, topk_w);
    else
        router_topk<<<T, threads, 0, stream>>>(logits, ld, n_experts, top_k, topk_idx, topk_w);
    return cudaGetLastError();
}
int zf_moe_group_experts(const int32_t* topk_idx, int pairs, int n_experts,
                         int32_t* u_exp, int32_t* u_off, int32_t* u_cnt, int32_t* u_pairs, int32_t* u_num,
                         cudaStream_t stream) {
    if (pairs <= 0 || n_experts <= 0) return 0;
    if (n_experts > 256) return cudaErrorInvalidValue;
    zf_launch_pdl(1, 256, 0, stream, moe_group_experts_kernel, topk_idx, pairs, n_experts, u_exp, u_off, u_cnt, u_pairs, u_num);
    return cudaGetLastError();
}

int zf_moe_gate_up_swiglu(const float* x, int ldx, int T, const int32_t* topk_idx, int top_k, ZfExpertWeight w_gate_up, float* act,
                          cudaStream_t stream) {
    return launch_expert<true>(x, ldx, T, topk_idx, top_k, w_gate_up, act, stream);
}

int zf_pack_w4_act_f32_to_h2(const float* x, int ldx, int rows, int K, uint32_t* out_h2, float* out_scales, cudaStream_t stream) {
    if (rows <= 0) return 0;
    if (K == 512) {
        zf_launch_pdl(rows, 256, 0, stream, pack_w4_act_f32_to_h2_k512, x, ldx, out_h2, out_scales);
        return cudaGetLastError();
    }
    if (K == 2048) {
        pack_w4_act_f32_to_h2_k2048<<<rows, 256, 0, stream>>>(x, ldx, out_h2, out_scales);
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}
int zf_pack_moe_act_f32_to_h2(int qtype, const float* x, int ldx, int rows, int K, uint32_t* out_h2, float* out_scales, cudaStream_t stream) {
    if (rows <= 0) return 0;
    if (qtype == ZF_Q_W4G128) {
        return zf_pack_w4_act_f32_to_h2(x, ldx, rows, K, out_h2, out_scales, stream);
    }
    if (qtype == ZF_Q_W3G128) {
        if (K == 512) {
            zf_launch_pdl(rows, 256, 0, stream, pack_w3_act_f32_to_h2_k512, x, ldx, out_h2, out_scales);
            return cudaGetLastError();
        }
        if (K == 2048) {
            pack_w3_act_f32_to_h2_k2048<<<rows, 256, 0, stream>>>(x, ldx, out_h2, out_scales);
            return cudaGetLastError();
        }
        return cudaErrorInvalidValue;
    }
    if (qtype == ZF_Q_W2G128) {
        if (K == 512) {
            zf_launch_pdl(rows, 256, 0, stream, pack_w2_act_f32_to_h2_k512, x, ldx, out_h2, out_scales);
            return cudaGetLastError();
        }
        if (K == 2048) {
            pack_w2_act_f32_to_h2_k2048<<<rows, 256, 0, stream>>>(x, ldx, out_h2, out_scales);
            return cudaGetLastError();
        }
        return cudaErrorInvalidValue;
    }
    if (qtype == ZF_Q_NVFP4_G16) {
        return zf_nvfp4_moe_pack_act_h2(x, ldx, rows, K, out_h2, out_scales, stream);
    }
    return cudaErrorInvalidValue;
}

int zf_moe_gate_up_swiglu_grouped(const float* x, int ldx, const uint32_t* x_h2, const float* x_scales,
                                  int T, int top_k, ZfExpertWeight w_gate_up,
                                  const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                  const int32_t* u_pairs, const int32_t* u_num,
                                  float* act, cudaStream_t stream) {
    return launch_expert_grouped<true>(x, ldx, x_h2, x_scales, T, top_k, w_gate_up, u_exp, u_off, u_cnt, u_pairs, u_num, act, stream);
}

int zf_moe_down(const float* act, int T, const int32_t* topk_idx, int top_k, ZfExpertWeight w_down, float* out_pairs, cudaStream_t stream) {
    return launch_expert<false>(act, w_down.k, T, topk_idx, top_k, w_down, out_pairs, stream);
}

int zf_moe_down_grouped(const float* act, const uint32_t* act_h2, const float* act_scales,
                        int T, int top_k, ZfExpertWeight w_down,
                        const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                        const int32_t* u_pairs, const int32_t* u_num,
                        float* out_pairs, cudaStream_t stream) {
    return launch_expert_grouped<false>(act, w_down.k, act_h2, act_scales, T, top_k, w_down, u_exp, u_off, u_cnt, u_pairs, u_num, out_pairs, stream);
}

int zf_moe_combine(const float* out_pairs, const float* topk_w, int T, int top_k, int D, const float* shared, int ld_shared,
                   const float* shared_gate_logit, int ld_sg, float* y, int ldy, cudaStream_t stream) {
    if (T <= 0 || D <= 0) return 0;
    int tiles = row_tiles(D);
    if ((D | ldy) % 4 == 0 && aligned16(out_pairs) && aligned16(y) &&
            (!shared || (ld_shared % 4 == 0 && aligned16(shared))))
        zf_launch_pdl(T * tiles, elem_threads, 0, stream, moe_combine<4>, out_pairs, topk_w, top_k, D, shared, ld_shared, shared_gate_logit, ld_sg, y, ldy, tiles);
    else
        zf_launch_pdl(T * tiles, elem_threads, 0, stream, moe_combine<1>, out_pairs, topk_w, top_k, D, shared, ld_shared, shared_gate_logit, ld_sg, y, ldy, tiles);
    return cudaGetLastError();
}

int zf_hc_lo_silu(float* lo, int ld, int T, int n, float scale, cudaStream_t stream) {
    if (T <= 0 || n <= 0) return 0;
    int tiles = row_tiles(n);
    if ((n | ld) % 4 == 0 && aligned16(lo))
        hc_lo_silu<4><<<T * tiles, elem_threads, 0, stream>>>(lo, ld, n, scale, tiles);
    else
        hc_lo_silu<1><<<T * tiles, elem_threads, 0, stream>>>(lo, ld, n, scale, tiles);
    return cudaGetLastError();
}

int zf_hc_mix(const float* xn, const float* gate, int T, int hc, int D, float* mixed, cudaStream_t stream) {
    if (T <= 0 || hc <= 0 || D <= 0) return 0;
    int tiles = row_tiles(D);
    if (D % 4 == 0 && aligned16(xn) && aligned16(gate) && aligned16(mixed))
        hc_mix<4><<<T * tiles, elem_threads, 0, stream>>>(xn, gate, hc, D, mixed, tiles);
    else
        hc_mix<1><<<T * tiles, elem_threads, 0, stream>>>(xn, gate, hc, D, mixed, tiles);
    return cudaGetLastError();
}
int zf_hc_up_mix(const float* xn, const float* lo, int ld_lo, ZfWeight w_up, int T, int hc, int D, int r,
                 float* mixed, cudaStream_t stream) {
    if (T <= 0 || D <= 0) return 0;
    if (w_up.qtype != ZF_Q_BF16 || hc != 4 || r <= 0 || r > 64 || T > 64) return cudaErrorInvalidValue;
    int grid = (D + 15) / 16;
    size_t smem = size_t(T) * size_t(r) * sizeof(float);
    const uint16_t* wp = static_cast<const uint16_t*>(w_up.data);
    if (r == 36 && ((reinterpret_cast<uintptr_t>(wp) & 3u) == 0)) {
        hc_up_mix_bf16_hc4<36><<<grid, 64, smem, stream>>>(xn, lo, ld_lo, wp, T, D, 36, mixed);
    } else {
        hc_up_mix_bf16_hc4<64><<<grid, 64, smem, stream>>>(xn, lo, ld_lo, wp, T, D, r, mixed);
    }
    return cudaGetLastError();
}
int zf_hc_combine(float* res, const float* y, int ldy, const float* inject, int ld_inject, float inj_scale, const float* chan_gate,
                  int T, int hc, int D, cudaStream_t stream) {
    if (T <= 0 || hc <= 0 || D <= 0) return 0;
    int tiles = row_tiles(D);
    if ((D | ldy) % 4 == 0 && aligned16(res) && aligned16(y) && (!chan_gate || aligned16(chan_gate)))
        hc_combine<4><<<T * hc * tiles, elem_threads, 0, stream>>>(res, y, ldy, inject, ld_inject, inj_scale, chan_gate, hc, D, tiles);
    else
        hc_combine<1><<<T * hc * tiles, elem_threads, 0, stream>>>(res, y, ldy, inject, ld_inject, inj_scale, chan_gate, hc, D, tiles);
    return cudaGetLastError();
}

static __global__ void bf16_dot_small_n_kernel(const float* x, int ldx, const uint16_t* w, int n, int k, float* y, int ldy, int m) {
    int row = int(blockIdx.x);
    int col = int(blockIdx.y);
    if (row >= m || col >= n) return;
    const float* xr = x + size_t(row) * ldx;
    const uint16_t* wc = w + size_t(col) * k;
    float acc = 0.0f;
    if ((k & 3) == 0 && aligned16(xr) && ((reinterpret_cast<uintptr_t>(wc) & 7u) == 0)) {
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        const uint2* w4 = reinterpret_cast<const uint2*>(wc);
        int k4 = k >> 2;
        for (int i = threadIdx.x; i < k4; i += blockDim.x) {
            float4 xv = x4[i];
            uint2 wv = w4[i];
            float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
            float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
            acc = fmaf(xv.x, w0.x, fmaf(xv.y, w0.y, fmaf(xv.z, w1.x, fmaf(xv.w, w1.y, acc))));
        }
    } else {
        for (int i = threadIdx.x; i < k; i += blockDim.x) acc = fmaf(xr[i], bf16(wc[i]), acc);
    }
    float tot = block_sum<0>(acc);
    if (threadIdx.x == 0) y[size_t(row) * ldy + col] = tot;
}

int zf_bf16_dot_small_n(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, cudaStream_t stream) {
    if (m <= 0 || w.n <= 0 || w.k <= 0) return 0;
    bf16_dot_small_n_kernel<<<dim3(m, w.n), threads, 0, stream>>>(
        x, ldx, static_cast<const uint16_t*>(w.data), w.n, w.k, y, ldy, m);
    return cudaGetLastError();
}

static __global__ void remap_draft_ids_kernel(const int32_t* src, int32_t* dst, int n, int prefix_cap, int tail_start) {
    int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int id = src[i];
    dst[i] = (id < prefix_cap) ? id : (tail_start + (id - prefix_cap));
}

static __global__ void mtp_set_tokens_kernel(int32_t* meta_dev, const int32_t* tokens, int c) {
    int s = threadIdx.x;
    if (s < c) meta_dev[s] = tokens[s];
}

static __global__ void mtp_advance_meta_kernel(int32_t* meta_dev, const int32_t* next_tokens, int c, int mtp_window_blocks) {
    int s = threadIdx.x;
    if (s >= c) return;
    meta_dev[s] = next_tokens[s];
    int pos = meta_dev[3 * c + s] + 1;
    meta_dev[3 * c + s] = pos;
    int slot = meta_dev[2 * c + s];
    int blk = pos / ZF_KV_BLOCK;
    int phys = slot * mtp_window_blocks + (blk % mtp_window_blocks);
    meta_dev[4 * c + s] = phys * ZF_KV_BLOCK + (pos % ZF_KV_BLOCK);
    meta_dev[8 * c + 1 + s] = s;
    // o_rpos starts right after o_src (= 8*c+1, len c) in MTP single-token Meta buffers.
    meta_dev[9 * c + 1 + s] += 1;
}

int zf_remap_draft_ids(const int32_t* src, int32_t* dst, int n, int prefix_cap, int tail_start, cudaStream_t stream) {
    if (n <= 0) return 0;
    remap_draft_ids_kernel<<<(n + 63) / 64, 64, 0, stream>>>(src, dst, n, prefix_cap, tail_start);
    return cudaGetLastError();
}

int zf_mtp_set_tokens(int32_t* meta_dev, const int32_t* tokens, int c, cudaStream_t stream) {
    if (c <= 0) return 0;
    mtp_set_tokens_kernel<<<1, c <= 64 ? 64 : 256, 0, stream>>>(meta_dev, tokens, c);
    return cudaGetLastError();
}

int zf_mtp_advance_meta(int32_t* meta_dev, const int32_t* next_tokens, int c, int mtp_window_blocks, cudaStream_t stream) {
    if (c <= 0) return 0;
    mtp_advance_meta_kernel<<<1, c <= 64 ? 64 : 256, 0, stream>>>(meta_dev, next_tokens, c, mtp_window_blocks);
    return cudaGetLastError();
}

int zf_rmsnorm_f32_bf16(const float* x, int ldx, const float* w, int w_rows, float w_off, int rows, int dim, float eps,
                        float* y, int ldy, uint16_t* y_bf16, int ld_bf16, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return 0;
    if (dim == 2048 && (ldx | ldy | ld_bf16) % 4 == 0 && aligned16(x) && aligned16(w) && aligned16(y) &&
        ((reinterpret_cast<uintptr_t>(y_bf16) & 7u) == 0)) {
        rmsnorm_f32_bf16_d2048<<<rows, 256, 0, stream>>>(x, ldx, w, w_rows, w_off, eps, y, ldy, y_bf16, ld_bf16);
        return cudaGetLastError();
    }
    int rc = zf_rmsnorm(x, ldx, w, w_rows, w_off, rows, dim, eps, y, ldy, stream);
    if (rc != 0) return rc;
    return zf_f32_to_bf16(y, ldy, rows, dim, y_bf16, ld_bf16, stream);
}

static __global__ void transpose_bf16_kernel(const uint16_t* src, uint16_t* dst, int rows, int cols) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t tot = size_t(rows) * size_t(cols);
    if (idx >= tot) return;
    int r = int(idx / cols);
    int c = int(idx % cols);
    dst[size_t(c) * rows + r] = src[idx];
}

int zf_transpose_bf16(const uint16_t* src, uint16_t* dst, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return 0;
    size_t tot = size_t(rows) * size_t(cols);
    transpose_bf16_kernel<<<int((tot + 255) / 256), 256, 0, stream>>>(src, dst, rows, cols);
    return cudaGetLastError();
}

static __global__ void hc_up_mix_bf16_t_hc4_kernel(const float* xn, const float* lo, int ld_lo,
                                                   const uint16_t* w_up_t, int T, int D, int r,
                                                   float* mixed, uint16_t* mixed_bf16) {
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
        slo[i] = silu(lo[size_t(t0 + ti) * ld_lo + k] * 0.25f);
    }
    __syncthreads();
    if (d < D) {
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        const uint16_t* wp = w_up_t + size_t(c) * D + d;
        const size_t stride_k = size_t(4) * D;
        for (int k = 0; k < r; ++k) {
            float wv = bf16(wp[size_t(k) * stride_k]);
            g0 = fmaf(slo[k], wv, g0);
            if (t_cnt > 1) g1 = fmaf(slo[r + k], wv, g1);
            if (t_cnt > 2) g2 = fmaf(slo[2 * r + k], wv, g2);
            if (t_cnt > 3) g3 = fmaf(slo[3 * r + k], wv, g3);
        }
        sm[0][c][lane] = xn[(size_t(t0) * 4 + c) * D + d] * sigmoid(g0);
        if (t_cnt > 1) sm[1][c][lane] = xn[(size_t(t0 + 1) * 4 + c) * D + d] * sigmoid(g1);
        if (t_cnt > 2) sm[2][c][lane] = xn[(size_t(t0 + 2) * 4 + c) * D + d] * sigmoid(g2);
        if (t_cnt > 3) sm[3][c][lane] = xn[(size_t(t0 + 3) * 4 + c) * D + d] * sigmoid(g3);
    }
    __syncthreads();
    if (d < D && c < t_cnt) {
        float val = (sm[c][0][lane] + sm[c][1][lane] + sm[c][2][lane] + sm[c][3][lane]) * 0.25f;
        size_t out_idx = size_t(t0 + c) * D + d;
        mixed[out_idx] = val;
        if (mixed_bf16) mixed_bf16[out_idx] = __bfloat16_as_ushort(__float2bfloat16(val));
    }
    __syncthreads();
    zf_pdl_trigger();
}

int zf_hc_up_mix_t(const float* xn, const float* lo, int ld_lo, const uint16_t* w_up_t, int T, int hc, int D, int r,
                   float* mixed, uint16_t* mixed_bf16, cudaStream_t stream) {
    if (T <= 0 || D <= 0) return 0;
    if (hc != 4 || r <= 0 || r > 64) return cudaErrorInvalidValue;
    dim3 grid((D + 31) / 32, (T + 3) / 4);
    zf_launch_pdl(grid, 128, 0, stream, hc_up_mix_bf16_t_hc4_kernel, xn, lo, ld_lo, w_up_t, T, D, r, mixed, mixed_bf16);
    return cudaGetLastError();
}

// Single-pass fused hc_combine + rmsnorm_f32_bf16 for dim==2048: updates res in-place and emits xn + x_bf16.
static __global__ void hc_combine_rmsnorm_f32_bf16_d2048(float* res, const float* y, int ldy,
                                                         const float* inject, int ld_inject, float inj_scale,
                                                         const float* chan_gate, int hc,
                                                         const float* norm_w, float w_off, float eps,
                                                         float* xn, uint16_t* x_bf16) {
    size_t tc = blockIdx.x;
    size_t t = tc / hc;
    int c = int(tc % hc);
    res += tc * 2048;
    y += t * ldy;
    xn += tc * 2048;
    x_bf16 += tc * 2048;
    norm_w += size_t(c) * 2048;
    const int i0 = threadIdx.x * 4;
    const int i1 = i0 + 1024;
    Pack<4> r0 = load_pack<4>(res + i0), r1 = load_pack<4>(res + i1);
    Pack<4> nw0 = load_pack<4>(norm_w + i0), nw1 = load_pack<4>(norm_w + i1);
    zf_pdl_wait();
    float g_inj = 2.0f * sigmoid(inject[t * ld_inject + c] * inj_scale);
    Pack<4> a0 = load_pack<4>(y + i0), a1 = load_pack<4>(y + i1);
    if (chan_gate) {
        Pack<4> cg0 = load_pack<4>(chan_gate + i0), cg1 = load_pack<4>(chan_gate + i1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { a0.v[j] *= cg0.v[j]; a1.v[j] *= cg1.v[j]; }
    }
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        r0.v[j] = fmaf(a0.v[j], g_inj, r0.v[j]);
        r1.v[j] = fmaf(a1.v[j], g_inj, r1.v[j]);
        ss = fmaf(r0.v[j], r0.v[j], ss);
        ss = fmaf(r1.v[j], r1.v[j], ss);
    }
    store_pack(res + i0, r0);
    store_pack(res + i1, r1);
    float inv = rsqrtf(block_sum<0>(ss) * (1.0f / 2048.0f) + eps);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        r0.v[j] = r0.v[j] * inv * (nw0.v[j] + w_off);
        r1.v[j] = r1.v[j] * inv * (nw1.v[j] + w_off);
    }
    store_pack(xn + i0, r0);
    store_pack(xn + i1, r1);
    __nv_bfloat162 lo0 = __floats2bfloat162_rn(r0.v[0], r0.v[1]);
    __nv_bfloat162 hi0 = __floats2bfloat162_rn(r0.v[2], r0.v[3]);
    __nv_bfloat162 lo1 = __floats2bfloat162_rn(r1.v[0], r1.v[1]);
    __nv_bfloat162 hi1 = __floats2bfloat162_rn(r1.v[2], r1.v[3]);
    *reinterpret_cast<uint2*>(x_bf16 + i0) = uint2{*reinterpret_cast<const uint32_t*>(&lo0), *reinterpret_cast<const uint32_t*>(&hi0)};
    *reinterpret_cast<uint2*>(x_bf16 + i1) = uint2{*reinterpret_cast<const uint32_t*>(&lo1), *reinterpret_cast<const uint32_t*>(&hi1)};
    __syncthreads();
    zf_pdl_trigger();
}

int zf_hc_combine_rmsnorm_f32_bf16(float* res, const float* y, int ldy, const float* inject, int ld_inject, float inj_scale,
                                   const float* chan_gate, const float* norm_w, float w_off, float eps,
                                   int T, int hc, int D, float* xn, uint16_t* x_bf16, cudaStream_t stream) {
    if (T <= 0 || hc <= 0 || D <= 0) return 0;
    if (D == 2048 && (ldy % 4 == 0) && aligned16(res) && aligned16(y) && (!chan_gate || aligned16(chan_gate)) &&
        aligned16(norm_w) && aligned16(xn) && ((reinterpret_cast<uintptr_t>(x_bf16) & 7u) == 0)) {
        zf_launch_pdl(T * hc, 256, 0, stream, hc_combine_rmsnorm_f32_bf16_d2048,
            res, y, ldy, inject, ld_inject, inj_scale, chan_gate, hc, norm_w, w_off, eps, xn, x_bf16);
        return cudaGetLastError();
    }
    int rc = zf_hc_combine(res, y, ldy, inject, ld_inject, inj_scale, chan_gate, T, hc, D, stream);
    if (rc != 0) return rc;
    return zf_rmsnorm_f32_bf16(res, D, norm_w, hc, w_off, T * hc, D, eps, xn, D, x_bf16, D, stream);
}

static __global__ void restore_prefix_region_u4(uint4* pool, const uint4* prefixes,
                                                const int32_t* slots, const int32_t* accs,
                                                int sd, int stride_u4) {
    int idx = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= stride_u4) return;
    int j = int(blockIdx.y);
    size_t slot = size_t(slots[j]);
    size_t acc = size_t(accs[j]);
    pool[slot * stride_u4 + idx] = prefixes[(slot * sd + acc) * stride_u4 + idx];
}

static __global__ void restore_prefix_region_u32(uint32_t* pool, const uint32_t* prefixes,
                                                 const int32_t* slots, const int32_t* accs,
                                                 int sd, int stride_u32) {
    int idx = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= stride_u32) return;
    int j = int(blockIdx.y);
    size_t slot = size_t(slots[j]);
    size_t acc = size_t(accs[j]);
    pool[slot * stride_u32 + idx] = prefixes[(slot * sd + acc) * stride_u32 + idx];
}

int zf_restore_prefix_region(void* pool, const void* prefixes, const int32_t* slots, const int32_t* accs,
                             int k, int sd, int stride_bytes, cudaStream_t stream) {
    if (k <= 0 || stride_bytes <= 0) return 0;
    if ((stride_bytes & 15) == 0 && aligned16(pool) && aligned16(prefixes)) {
        int s4 = stride_bytes >> 4;
        restore_prefix_region_u4<<<dim3((s4 + 255) / 256, k), 256, 0, stream>>>(
            static_cast<uint4*>(pool), static_cast<const uint4*>(prefixes), slots, accs, sd, s4);
        return cudaGetLastError();
    }
    if ((stride_bytes & 3) == 0) {
        int s1 = stride_bytes >> 2;
        restore_prefix_region_u32<<<dim3((s1 + 255) / 256, k), 256, 0, stream>>>(
            static_cast<uint32_t*>(pool), static_cast<const uint32_t*>(prefixes), slots, accs, sd, s1);
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}

// Exact FP32-accumulating BF16xBF16 GEMM for narrow-N (hw.down N=40, in_ba N=32, router N=256, shared_gate N=1) and M<=64.
// Grid (N, ceil(M/8)), 256 threads/CTA, 128-bit uint4 loads (8 BF16s), single-barrier shared reduction.
static __global__ void bf16_gemm_small_n_bf16in_kernel(const uint16_t* x, int ldx, const uint16_t* w,
                                                       int n, int k, float* y, int ldy, int m) {
    const int col = int(blockIdx.x);
    const int m0 = int(blockIdx.y) * 8;
    const int m_cur = min(8, m - m0);
    if (col >= n || m_cur <= 0) return;
    const int k8 = k >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(w + size_t(col) * k);
    const uint4* x8[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        x8[r] = (r < m_cur) ? reinterpret_cast<const uint4*>(x + size_t(m0 + r) * ldx) : nullptr;
    }
    float acc[8] = {};
    zf_pdl_wait();
    for (int i = threadIdx.x; i < k8; i += 256) {
        uint4 wv = w8[i];
        float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cur) {
                uint4 xv = x8[r][i];
                float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
                float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.z));
                float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.w));
                float s = acc[r];
                s = fmaf(a0.x, w0.x, fmaf(a0.y, w0.y, s));
                s = fmaf(a1.x, w1.x, fmaf(a1.y, w1.y, s));
                s = fmaf(a2.x, w2.x, fmaf(a2.y, w2.y, s));
                s = fmaf(a3.x, w3.x, fmaf(a3.y, w3.y, s));
                acc[r] = s;
            }
        }
    }
    __shared__ float sm[8][8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < m_cur) {
            float v = warp_sum(acc[r]);
            if (lane == 0) sm[r][warp] = v;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < 8) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m_cur) {
                float v = sm[r][lane];
                #pragma unroll
                for (int d = 4; d > 0; d >>= 1) v += __shfl_down_sync(0xFFu, v, d, 8);
                if (lane == 0) y[size_t(m0 + r) * ldy + col] = v;
            }
        }
    }
    zf_pdl_trigger();
}

int zf_bf16_gemm_small_n_bf16in(const uint16_t* x, int ldx, ZfWeight w, float* y, int ldy, int m, cudaStream_t stream) {
    if (m <= 0 || w.n <= 0 || w.k <= 0) return 0;
    if (w.qtype != ZF_Q_BF16 || (w.k & 7) != 0 || (ldx & 7) != 0 || !aligned16(x) || !aligned16(w.data)) {
        return cudaErrorInvalidValue;
    }
    dim3 grid(w.n, (m + 7) / 8);
    zf_launch_pdl(grid, 256, 0, stream, bf16_gemm_small_n_bf16in_kernel,
        x, ldx, static_cast<const uint16_t*>(w.data), w.n, w.k, y, ldy, m);
    return cudaGetLastError();
}
