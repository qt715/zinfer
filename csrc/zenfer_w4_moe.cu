#include "zenfer_kernels.h"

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
    else return size_t(k) / 32 * 3 * sizeof(uint32_t);
}

template<int Q>
static __device__ __forceinline__ const uint8_t* weight_row(ZfWeight w, size_t row) {
    return static_cast<const uint8_t*>(w.data) + row * row_bytes<Q>(w.k);
}

template<int Q>
static __device__ __forceinline__ const __half* scale_row(ZfWeight w, size_t row) {
    if constexpr (Q == ZF_Q_W4G128 || Q == ZF_Q_W3G128) return static_cast<const __half*>(w.scales) + row * (w.k / 128);
    else return nullptr;
}

template<int Q>
static __device__ __forceinline__ ZfWeight expert_weight(ZfExpertWeight w, int expert) {
    size_t row = size_t(expert) * w.n;
    return {static_cast<const uint8_t*>(w.data) + row * row_bytes<Q>(w.k),
            scale_row<Q>({w.data, w.scales, Q, w.n, w.k, 0}, row),
            Q, w.n, w.k, 0};
}

static __device__ __forceinline__ int signed_nibble(unsigned q) { return int((q & 15u) ^ 8u) - 8; }

// Each 32-value W3 group consists of exactly three words; two of its elements cross word boundaries.
static __device__ __forceinline__ int w3_value(uint32_t a, uint32_t b, uint32_t c, int i) {
    int bit = i * 3;
    if (bit < 32) return int(((a >> bit) | (bit > 29 ? b << (32 - bit) : 0u)) & 7u) - 4;
    if (bit < 64) {
        bit -= 32;
        return int(((b >> bit) | (bit > 29 ? c << (32 - bit) : 0u)) & 7u) - 4;
    }
    return int((c >> (bit - 64)) & 7u) - 4;
}

template<int Q>
static __device__ __forceinline__ float weight_value(const uint8_t* row, const __half* scales, int i) {
    if constexpr (Q == ZF_Q_F32) {
        return reinterpret_cast<const float*>(row)[i];
    } else if constexpr (Q == ZF_Q_BF16) {
        return bf16(reinterpret_cast<const uint16_t*>(row)[i]);
    } else if constexpr (Q == ZF_Q_W4G128) {
        return float(signed_nibble(row[i / 2] >> ((i & 1) * 4))) * __half2float(scales[i / 128]);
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
                                                 const float* sx, int pitch, int off, float (&acc)[M]) {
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
    if constexpr (Q == ZF_Q_F32 || Q == ZF_Q_BF16) {
        constexpr int elem_bytes = Q == ZF_Q_F32 ? 4 : 2;
        uint4 packed = *reinterpret_cast<const uint4*>(row + size_t(col) * elem_bytes);
        uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
        #pragma unroll
        for (int i = 0; i < width; ++i) {
            float v;
            if constexpr (Q == ZF_Q_F32) v = __uint_as_float(words[i]);
            else v = bf16(uint16_t(words[i / 2] >> ((i & 1) * 16)));
            #pragma unroll
            for (int r = 0; r < M; ++r) acc[r] = fmaf(v, sx[r * pitch + off + i], acc[r]);
        }
    } else if constexpr (Q == ZF_Q_W4G128) {
        float s = __half2float(scales[col / 128]);
        uint4 packed = *reinterpret_cast<const uint4*>(row + col / 2);
        uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float v = float(signed_nibble(words[i / 8] >> ((i % 8) * 4))) * s;
            #pragma unroll
            for (int r = 0; r < M; ++r) acc[r] = fmaf(v, sx[r * pitch + off + i], acc[r]);
        }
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
constexpr int unpack_width = Q == ZF_Q_W3G128 ? 32 : Q == ZF_Q_W4G128 ? 8 : chunk_width<Q>;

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
        else if (w.n <= 512 && w.k >= vector_tile<Q> * 2) launch_gemv<Q, 1, 2>(x, ldx, w, y, ldy, m, accumulate, stream);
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
static __global__ void silu_mul(const float* a, int lda, const float* b, int ldb, int n, float* y, int ldy, int tiles) {
    size_t r = blockIdx.x / tiles;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(n, base + elem_tile);
    a += r * lda; b += r * ldb; y += r * ldy;
    for (int i = base + threadIdx.x * V; i < end; i += blockDim.x * V) {
        Pack<V> av = load_pack<V>(a + i), bv = load_pack<V>(b + i);
        #pragma unroll
        for (int j = 0; j < V; ++j) av.v[j] = silu(av.v[j]) * bv.v[j];
        store_pack(y + i, av);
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

template<int Q, bool GateUp>
static void launch_expert_format(const float* x, int ldx, int T, const int32_t* topk_idx, int top_k,
                                ZfExpertWeight w, float* y, int width, cudaStream_t stream) {
    int pairs = T * top_k;
    if (T >= 16) {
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
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

template<int V>
static __global__ void moe_combine(const float* out_pairs, const float* topk_w, int top_k, int D, const float* shared,
                                   int ld_shared, const float* shared_gate_logit, int ld_sg, float* y, int ldy, int tiles) {
    size_t t = blockIdx.x / tiles, pair = t * top_k;
    int base = int(blockIdx.x % tiles) * elem_tile, end = min(D, base + elem_tile);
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
    switch (w.qtype) {
        case ZF_Q_F32: launch_linear<ZF_Q_F32>(x, ldx, w, y, ldy, m, accumulate != 0, stream); break;
        case ZF_Q_BF16: launch_linear<ZF_Q_BF16>(x, ldx, w, y, ldy, m, accumulate != 0, stream); break;
        case ZF_Q_W4G128: launch_linear<ZF_Q_W4G128>(x, ldx, w, y, ldy, m, accumulate != 0, stream); break;
        case ZF_Q_W3G128: launch_linear<ZF_Q_W3G128>(x, ldx, w, y, ldy, m, accumulate != 0, stream); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

int zf_dequant_weight(ZfWeight w, float* out, cudaStream_t stream) {
    if (w.n <= 0 || w.k <= 0) return 0;
    int grid = blocks(size_t(w.n) * w.k, threads);
    switch (w.qtype) {
        case ZF_Q_F32: dequant_weight<ZF_Q_F32><<<grid, threads, 0, stream>>>(w, out); break;
        case ZF_Q_BF16: dequant_weight<ZF_Q_BF16><<<grid, threads, 0, stream>>>(w, out); break;
        case ZF_Q_W4G128: dequant_weight<ZF_Q_W4G128><<<grid, threads, 0, stream>>>(w, out); break;
        case ZF_Q_W3G128: dequant_weight<ZF_Q_W3G128><<<grid, threads, 0, stream>>>(w, out); break;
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

int zf_silu_mul(const float* a, int lda, const float* b, int ldb, int rows, int n, float* y, int ldy, cudaStream_t stream) {
    if (rows <= 0 || n <= 0) return 0;
    int tiles = row_tiles(n);
    if ((n | lda | ldb | ldy) % 4 == 0 && aligned16(a) && aligned16(b) && aligned16(y))
        silu_mul<4><<<rows * tiles, elem_threads, 0, stream>>>(a, lda, b, ldb, n, y, ldy, tiles);
    else
        silu_mul<1><<<rows * tiles, elem_threads, 0, stream>>>(a, lda, b, ldb, n, y, ldy, tiles);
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
        router_top8<<<T, threads, 0, stream>>>(logits, ld, n_experts, top_k, topk_idx, topk_w);
    else
        router_topk<<<T, threads, 0, stream>>>(logits, ld, n_experts, top_k, topk_idx, topk_w);
    return cudaGetLastError();
}

int zf_moe_gate_up_swiglu(const float* x, int ldx, int T, const int32_t* topk_idx, int top_k, ZfExpertWeight w_gate_up, float* act,
                          cudaStream_t stream) {
    return launch_expert<true>(x, ldx, T, topk_idx, top_k, w_gate_up, act, stream);
}

int zf_moe_down(const float* act, int T, const int32_t* topk_idx, int top_k, ZfExpertWeight w_down, float* out_pairs, cudaStream_t stream) {
    return launch_expert<false>(act, w_down.k, T, topk_idx, top_k, w_down, out_pairs, stream);
}

int zf_moe_combine(const float* out_pairs, const float* topk_w, int T, int top_k, int D, const float* shared, int ld_shared,
                   const float* shared_gate_logit, int ld_sg, float* y, int ldy, cudaStream_t stream) {
    if (T <= 0 || D <= 0) return 0;
    int tiles = row_tiles(D);
    if ((D | ldy) % 4 == 0 && aligned16(out_pairs) && aligned16(y) &&
            (!shared || (ld_shared % 4 == 0 && aligned16(shared))))
        moe_combine<4><<<T * tiles, elem_threads, 0, stream>>>(out_pairs, topk_w, top_k, D, shared, ld_shared, shared_gate_logit, ld_sg, y, ldy, tiles);
    else
        moe_combine<1><<<T * tiles, elem_threads, 0, stream>>>(out_pairs, topk_w, top_k, D, shared, ld_shared, shared_gate_logit, ld_sg, y, ldy, tiles);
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
