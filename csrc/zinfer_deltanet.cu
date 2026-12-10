#include "zinfer_kernels.h"
#include <cuda_runtime.h>

static constexpr int WARP = 32;
static constexpr int THREADS = 128;

static __device__ __forceinline__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float silu(float x) {
    return x * sigmoid(x);
}

static __device__ __forceinline__ float softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

static __device__ __forceinline__ float warp_sum(float x) {
    for (int delta = WARP / 2; delta; delta /= 2) {
        x += __shfl_xor_sync(0xffffffff, x, delta);
    }
    return x;
}

// CUDA allocations are aligned, but ABI callers may pass subviews.
static bool aligned4(const void* x) {
    return (reinterpret_cast<uintptr_t>(x) & (alignof(float4) - 1)) == 0;
}

static __device__ __forceinline__ float4 scale4(float4 x, float s) {
    return make_float4(x.x * s, x.y * s, x.z * s, x.w * s);
}

static __device__ __forceinline__ float4 fma4(float4 x, float a, float4 y) {
    return make_float4(fmaf(x.x, a, y.x), fmaf(x.y, a, y.y), fmaf(x.z, a, y.z), fmaf(x.w, a, y.w));
}

static __device__ __forceinline__ float conv4_dot(float4 w, float a, float b, float c, float d) {
    float sum = fmaf(w.x, a, 0.0f);
    sum = fmaf(w.y, b, sum);
    sum = fmaf(w.z, c, sum);
    return silu(fmaf(w.w, d, sum));
}

// Vectorize four adjacent channels. A rolling window advances separately for
// each residue class modulo dilation, so each input row is loaded just once.
template <bool Residual>
static __global__ void causal_conv4(const float4* x, int ldx, const float4* w, int dilation,
                                    float4* pool, const int32_t* slots, const int32_t* cu, int C,
                                    const float4* gated, float4* out) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const int b = blockIdx.y, start = cu[b], count = cu[b + 1] - start;
    if (!count) return;
    const int hist = 3 * dilation;
    float4* state = pool + size_t(slots[b]) * hist * C + ch;
    const float4* src = x + size_t(start) * ldx + ch;
    const float4 wx = w[ch * 4], wy = w[ch * 4 + 1], wz = w[ch * 4 + 2], ww = w[ch * 4 + 3];
    for (int phase = 0; phase < min(count, dilation); ++phase) {
        float4 a = state[size_t(phase) * C];
        float4 b0 = state[size_t(phase + dilation) * C];
        float4 c = state[size_t(phase + 2 * dilation) * C];
        for (int t = phase; t < count; t += dilation) {
            const float4 d = src[size_t(t) * ldx];
            float4 y = make_float4(conv4_dot(wx, a.x, b0.x, c.x, d.x),
                                   conv4_dot(wy, a.y, b0.y, c.y, d.y),
                                   conv4_dot(wz, a.z, b0.z, c.z, d.z),
                                   conv4_dot(ww, a.w, b0.w, c.w, d.w));
            const size_t idx = size_t(start + t) * C + ch;
            if constexpr (Residual) {
                const float4 old = out[idx], gate = gated[idx];
                y = make_float4(old.x + (gate.x + y.x), old.y + (gate.y + y.y),
                                old.z + (gate.z + y.z), old.w + (gate.w + y.w));
            }
            out[idx] = y;
            a = b0;
            b0 = c;
            c = d;
        }
        if (dilation == 1) {
            state[0] = a;
            state[C] = b0;
            state[2 * C] = c;
            return;
        }
    }
    // Preserve the original prefix across all dilation phases; ascending
    // history copy remains overlap-safe for sequences shorter than history.
    for (int i = 0; i < hist; ++i) {
        const int pos = count - hist + i;
        state[size_t(i) * C] = pos < 0 ? state[size_t(hist + pos) * C] : src[size_t(pos) * ldx];
    }
}

// One thread owns a channel throughout the sequence, including its history.
// Deferring history writes lets every token read the original prefix directly.
template <bool Residual>
static __global__ void causal_conv(const float* x, int ldx, const float* w, int conv_k, int dilation,
                                   float* pool, const int32_t* slots, const int32_t* cu, int C,
                                   const float* gated, float* out) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (ch >= C) return;
    const int start = cu[b], count = cu[b + 1] - start;
    if (!count) return;
    const int hist = (conv_k - 1) * dilation;
    float* state = hist ? pool + size_t(slots[b]) * hist * C + ch : nullptr;
    const float* src = x + size_t(start) * ldx + ch;
    const float* weights = w + size_t(ch) * conv_k;
    for (int t = 0; t < count; ++t) {
        float sum = 0.0f;
        for (int j = 0; j < conv_k; ++j) {
            int pos = t - (conv_k - 1 - j) * dilation;
            float val = pos < 0 ? state[size_t(hist + pos) * C] : src[size_t(pos) * ldx];
            sum = fmaf(weights[j], val, sum);
        }
        size_t idx = size_t(start + t) * C + ch;
        if constexpr (Residual) {
            out[idx] += gated[idx] + silu(sum);
        } else {
            out[idx] = silu(sum);
        }
    }
    // An ascending copy is safe even when the source overlaps this slot.
    for (int i = 0; i < hist; ++i) {
        int pos = count - hist + i;
        state[size_t(i) * C] = pos < 0 ? state[size_t(hist + pos) * C] : src[size_t(pos) * ldx];
    }
}

// Snapshot the proper prefix histories from the original state and input rows, before
// the convolution advances the live state. This works for arbitrary history/dilation.
static __global__ void conv_save_prefixes(const float* x, int ldx, const float* pool,
                                          const int32_t* slots, const int32_t* cu, int C,
                                          int hist, float* prefixes, int prefix_count) {
    const int b = blockIdx.y, p = blockIdx.z;
    const int start = cu[b], count = cu[b + 1] - start;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = hist * C;
    if (p + 1 >= count || i >= stride) return;
    const size_t slot = slots[b];
    const int pos = p + 1 - hist + i / C;
    const int ch = i % C;
    prefixes[(slot * prefix_count + p) * stride + i] =
        pos < 0 ? pool[slot * stride + size_t(hist + pos) * C + ch]
                : x[size_t(start + pos) * ldx + ch];
}

int zf_conv_save_prefixes(const float* x, int ldx, const float* pool, const int32_t* slot_ids,
                           const int32_t* cu_seqlens, int B, int C, int hist,
                           float* prefixes, int prefix_count, cudaStream_t stream) {
    if (!B || !C || !hist || !prefix_count) return 0;
    conv_save_prefixes<<<dim3((hist * C + THREADS - 1) / THREADS, B, prefix_count), THREADS, 0, stream>>>(
        x, ldx, pool, slot_ids, cu_seqlens, C, hist, prefixes, prefix_count);
    return cudaGetLastError();
}

int zf_gdn_conv1d_silu(const float* x, int ldx, const float* w, int conv_k, float* conv_state_pool, const int32_t* slot_ids,
                       const int32_t* cu_seqlens, int B, int C, float* out, cudaStream_t stream) {
    if (!B || !C) return 0;
    if (conv_k == 4 && C % 4 == 0 && ldx % 4 == 0 && aligned4(x) && aligned4(w)
            && aligned4(conv_state_pool) && aligned4(out)) {
        constexpr int threads = 64;
        causal_conv4<false><<<dim3((C / 4 + threads - 1) / threads, B), threads, 0, stream>>>(
            reinterpret_cast<const float4*>(x), ldx / 4, reinterpret_cast<const float4*>(w), 1,
            reinterpret_cast<float4*>(conv_state_pool), slot_ids, cu_seqlens, C / 4, nullptr,
            reinterpret_cast<float4*>(out));
        return cudaGetLastError();
    }
    causal_conv<false><<<dim3((C + THREADS - 1) / THREADS, B), THREADS, 0, stream>>>(
        x, ldx, w, conv_k, 1, conv_state_pool, slot_ids, cu_seqlens, C, nullptr, out);
    return cudaGetLastError();
}

static __global__ void gdn_prep(float* qkv, int T, int Hk, int Hv, int dk, int dv, const float* ba, int ld_ba,
                                const float* A_log, const float* dt_bias, float* g, float* beta) {
    const int lane = threadIdx.x % WARP;
    const int units = 2 * Hk + (Hv + WARP - 1) / WARP;
    const size_t unit = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
    const size_t t = unit / units;
    const int h = unit % units;
    if (t >= size_t(T)) return;
    if (h < 2 * Hk) {
        float* x = qkv + t * (2 * Hk * dk + Hv * dv) + h * dk;
        // Retain the four lane-strided elements across the reduction, keeping
        // the original accumulation order and avoiding a second global read.
        float values[4];
        float sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = lane + i * WARP;
            if (j < dk) {
                values[i] = x[j];
                sum = fmaf(values[i], values[i], sum);
            }
        }
        float scale = rsqrtf(warp_sum(sum) + 1e-6f);
        if (h < Hk) scale *= rsqrtf(float(dk));
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = lane + i * WARP;
            if (j < dk) x[j] = values[i] * scale;
        }
    } else {
        int vh = (h - 2 * Hk) * WARP + lane;
        if (vh < Hv) {
            g[t * Hv + vh] = -expf(A_log[vh]) * softplus(ba[t * ld_ba + Hv + vh] + dt_bias[vh]);
            beta[t * Hv + vh] = sigmoid(ba[t * ld_ba + vh]);
        }
    }
}

int zf_gdn_prep(float* qkv, int T, int Hk, int Hv, int dk, int dv, const float* ba, int ld_ba, const float* A_log,
                const float* dt_bias, float* g, float* beta, cudaStream_t stream) {
    if (!T || !Hv) return 0;
    constexpr int warps = THREADS / WARP;
    size_t units = size_t(T) * (2 * Hk + (Hv + WARP - 1) / WARP);
    gdn_prep<<<(units + warps - 1) / warps, THREADS, 0, stream>>>(qkv, T, Hk, Hv, dk, dv, ba, ld_ba, A_log, dt_bias, g, beta);
    return cudaGetLastError();
}

// Four warps partition the key rows of a 32-value-column tile. Keeping it in
// registers avoids reading/writing the entire recurrent state for every token.
template <int MaxDk, bool Save>
static __global__ void gdn_recurrent(const float* qkv, const float* g, const float* beta, float* pool,
                                     const int32_t* slots, const int32_t* cu, int Hk, int Hv, int dk, int dv,
                                     float* out, float* prefixes, int prefix_count) {
    constexpr int warps = THREADS / WARP;
    constexpr int rows = MaxDk / warps;
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    const int h = blockIdx.x, b = blockIdx.y, col = blockIdx.z * WARP + lane;
    const int start = cu[b], end = cu[b + 1];
    if (start == end) return;
    const int hk = h / (Hv / Hk), qk = Hk * dk, C = 2 * qk + Hv * dv;
    float* state = pool + (size_t(slots[b]) * Hv + h) * dk * dv;
    float s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        int row = warp + i * warps;
        s[i] = row < dk && col < dv ? state[row * dv + col] : 0.0f;
    }
    __shared__ float partial_k[warps][WARP], partial_q[warps][WARP];
    for (int t = start; t < end; ++t) {
        const float* q = qkv + size_t(t) * C + hk * dk;
        const float* k = q + qk;
        const float* v = qkv + size_t(t) * C + 2 * qk + h * dv;
        const size_t gh = size_t(t) * Hv + h;
        float decay = expf(g[gh]);
        float kv = 0.0f;
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            int row = warp + i * warps;
            if (row < dk) {
                s[i] *= decay;
                kv = fmaf(s[i], k[row], kv);
            }
        }
        partial_k[warp][lane] = kv;
        __syncthreads();
        float dot = 0.0f;
        #pragma unroll
        for (int w = 0; w < warps; ++w) dot += partial_k[w][lane];
        float delta = col < dv ? beta[gh] * (v[col] - dot) : 0.0f;
        float o = 0.0f;
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            int row = warp + i * warps;
            if (row < dk) {
                s[i] = fmaf(k[row], delta, s[i]);
                o = fmaf(s[i], q[row], o);
            }
        }
        partial_q[warp][lane] = o;
        __syncthreads();
        if (warp == 0 && col < dv) {
            float result = 0.0f;
            #pragma unroll
            for (int w = 0; w < warps; ++w) result += partial_q[w][lane];
            out[(size_t(t) * Hv + h) * dv + col] = result;
        }
        if constexpr (Save) {
            if (t + 1 < end && t - start < prefix_count && col < dv) {
                float* dst = prefixes + ((size_t(slots[b]) * prefix_count + t - start) * Hv + h) * dk * dv;
                #pragma unroll
                for (int i = 0; i < rows; ++i) {
                    const int row = warp + i * warps;
                    if (row < dk) dst[row * dv + col] = s[i];
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        int row = warp + i * warps;
        if (row < dk && col < dv) state[row * dv + col] = s[i];
    }
}

// One CTA owns the entire 128x128 matrix. Each lane keeps four adjacent
// value columns for 32 key rows in registers; a warp issues a contiguous
// 512-byte row load/store. The four-way key-row partition and summation
// order match the scalar tile path exactly.
template <bool Save>
static __global__ void gdn_recurrent128(const float* qkv, const float* g, const float* beta, float* pool,
                                       const int32_t* slots, const int32_t* cu, int Hk, int Hv,
                                       float* out, float* prefixes, int prefix_count) {
    constexpr int warps = THREADS / WARP, rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    const int h = blockIdx.x, b = blockIdx.y, start = cu[b], end = cu[b + 1];
    if (start == end) return;
    const int hk = h / (Hv / Hk), qk = Hk * 128, C = 2 * qk + Hv * 128;
    float4* state = reinterpret_cast<float4*>(pool + (size_t(slots[b]) * Hv + h) * 128 * 128);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) s[i] = state[(warp + i * warps) * WARP + lane];
    __shared__ float q[128], k[128], decay, bet;
    __shared__ float4 v[WARP], partial_k[warps][WARP], partial_q[warps][WARP];
    for (int t = start; t < end; ++t) {
        const float* x = qkv + size_t(t) * C + hk * 128;
        const size_t gh = size_t(t) * Hv + h;
        q[tid] = x[tid];
        k[tid] = x[qk + tid];
        if (warp == 0) {
            v[lane] = reinterpret_cast<const float4*>(qkv + size_t(t) * C + 2 * qk + h * 128)[lane];
        }
        if (tid == 0) {
            decay = expf(g[gh]);
            bet = beta[gh];
        }
        __syncthreads();
        float4 kv = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            s[i] = scale4(s[i], decay);
            kv = fma4(s[i], k[warp + i * warps], kv);
        }
        partial_k[warp][lane] = kv;
        __syncthreads();
        float4 dot = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int w = 0; w < warps; ++w) {
            const float4 p = partial_k[w][lane];
            dot = make_float4(dot.x + p.x, dot.y + p.y, dot.z + p.z, dot.w + p.w);
        }
        const float4 vv = v[lane];
        const float4 delta = scale4(make_float4(vv.x - dot.x, vv.y - dot.y, vv.z - dot.z, vv.w - dot.w), bet);
        float4 o = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            s[i] = fma4(delta, k[row], s[i]);
            o = fma4(s[i], q[row], o);
        }
        partial_q[warp][lane] = o;
        __syncthreads();
        if (warp == 0) {
            float4 result = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int w = 0; w < warps; ++w) {
                const float4 p = partial_q[w][lane];
                result = make_float4(result.x + p.x, result.y + p.y, result.z + p.z, result.w + p.w);
            }
            reinterpret_cast<float4*>(out + gh * 128)[lane] = result;
        }
        if constexpr (Save) {
            if (t + 1 < end && t - start < prefix_count) {
                float4* dst = reinterpret_cast<float4*>(prefixes) +
                    ((size_t(slots[b]) * prefix_count + t - start) * Hv + h) * 128 * WARP;
                #pragma unroll
                for (int i = 0; i < rows; ++i) dst[(warp + i * warps) * WARP + lane] = s[i];
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < rows; ++i) state[(warp + i * warps) * WARP + lane] = s[i];
}

template <bool Save>
static int launch_gdn_recurrent(const float* qkv, const float* g, const float* beta, float* ssm_state_pool,
                                const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int Hk, int Hv,
                                int dk, int dv, float* out, float* prefixes, int prefix_count, cudaStream_t stream) {
    if (dk == 128 && dv == 128 && aligned4(qkv) && aligned4(ssm_state_pool) && aligned4(out)
            && (!Save || aligned4(prefixes))) {
        gdn_recurrent128<Save><<<dim3(Hv, B), THREADS, 0, stream>>>(
            qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, out, prefixes, prefix_count);
        return cudaGetLastError();
    }
    const dim3 grid(Hv, B, (dv + WARP - 1) / WARP);
    if (dk <= 32) {
        gdn_recurrent<32, Save><<<grid, THREADS, 0, stream>>>(qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, dk, dv, out, prefixes, prefix_count);
    } else if (dk <= 64) {
        gdn_recurrent<64, Save><<<grid, THREADS, 0, stream>>>(qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, dk, dv, out, prefixes, prefix_count);
    } else {
        gdn_recurrent<128, Save><<<grid, THREADS, 0, stream>>>(qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, dk, dv, out, prefixes, prefix_count);
    }
    return cudaGetLastError();
}

int zf_gdn_recurrent(const float* qkv, const float* g, const float* beta, float* ssm_state_pool, const int32_t* slot_ids,
                     const int32_t* cu_seqlens, int B, int Hk, int Hv, int dk, int dv, float* out,
                     float* prefixes, int prefix_count, cudaStream_t stream) {
    if (!B || !Hv || !dk || !dv) return 0;
    if (prefixes) {
        return launch_gdn_recurrent<true>(qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, B, Hk, Hv, dk, dv, out, prefixes, prefix_count, stream);
    }
    return launch_gdn_recurrent<false>(qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, B, Hk, Hv, dk, dv, out, nullptr, 0, stream);
}

static constexpr int CHUNK = 64, DIM = 128, TILE = 32;
static constexpr int TRI = CHUNK * (CHUNK + 1) / 2;

static __device__ __forceinline__ int triangle(int t, int j) { return t * (t + 1) / 2 + j; }

// Write S_t = p_t S_0 + sum_{j<=t} e_tj k_j u_j^T, with p_t = product_{i<=t} d_i
// and e_tj = product_{j<i<=t} d_i, d_i = exp(g_i). Eliminating S_t gives the WY
// solve (I + tril(beta_t e_tj <k_t,k_j>, -1)) U = beta_t (V - diag(p) K S_0).
// Once U is known, O = diag(p) Q S_0 + tril(e_tj <q_t,k_j>) U; the final state
// follows the same expansion. Each CTA carries a tile of value columns across chunks.
static __global__ void gdn_chunk(const float* qkv, const float* g, const float* beta, float* pool,
                                 const int32_t* slots, const int32_t* cu, int Hk, int Hv, float* out) {
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    constexpr int warps = THREADS / WARP;
    const int h = blockIdx.x, b = blockIdx.y, v0 = blockIdx.z * TILE;
    const int start = cu[b], end = cu[b + 1];
    if (start == end) return;
    const int hk = h / (Hv / Hk), qk = Hk * DIM, C = 2 * qk + Hv * DIM;
    float* state = pool + (size_t(slots[b]) * Hv + h) * DIM * DIM + v0;
    __shared__ float s[DIM][TILE], u[CHUNK][TILE];
    // Reuse the WY triangular workspace for the transposed, decay-weighted
    // K tile after the projections. +1 avoids 32-way bank aliasing when
    // loading contiguous key dimensions into transposed shared memory.
    __shared__ union {
        struct {
            float lower[TRI], attn[TRI];
        } wy;
        float weighted_k[DIM / 2][CHUNK + 1];
    } workspace;
    float* lower = workspace.wy.lower;
    float* attn = workspace.wy.attn;
    __shared__ float decay[CHUNK], prefix[CHUNK], tail[CHUNK], bet[CHUNK];
    for (int i = tid; i < DIM * TILE; i += THREADS) s[i / TILE][i % TILE] = state[(i / TILE) * DIM + i % TILE];
    __syncthreads();
    for (int base = start; base < end; base += CHUNK) {
        const int n = min(CHUNK, end - base);
        const float* q = qkv + size_t(base) * C + hk * DIM;
        const float* k = q + qk;
        const float* v = qkv + size_t(base) * C + 2 * qk + h * DIM + v0;
        if (tid < n) {
            size_t idx = size_t(base + tid) * Hv + h;
            decay[tid] = expf(g[idx]);
            bet[tid] = beta[idx];
        }
        __syncthreads();
        if (tid < n) {
            // Products avoid subtracting large log prefixes or dividing by
            // underflowed prefix decays (the gate can erase state entirely).
            float p = 1.0f;
            for (int j = tid; j >= 0; --j) {
                lower[triangle(tid, j)] = p;
                if (tid == n - 1) tail[j] = p;
                p *= decay[j];
            }
            prefix[tid] = p;
        }
        __syncthreads();
        // Each warp keeps its target token's k/q in registers across the
        // triangular row, loading only the changing source key for each dot.
        for (int t = warp; t < n; t += warps) {
            float kt[DIM / WARP], qt[DIM / WARP];
            #pragma unroll
            for (int d = 0; d < DIM / WARP; ++d) {
                kt[d] = k[size_t(t) * C + lane + d * WARP];
                qt[d] = q[size_t(t) * C + lane + d * WARP];
            }
            for (int j = 0; j <= t; ++j) {
                const float* kj = k + size_t(j) * C;
                float kk = 0.0f, qkj = 0.0f;
                #pragma unroll
                for (int d = 0; d < DIM / WARP; ++d) {
                    const float x = kj[lane + d * WARP];
                    kk = fmaf(kt[d], x, kk);
                    qkj = fmaf(qt[d], x, qkj);
                }
                kk = warp_sum(kk);
                qkj = warp_sum(qkj);
                if (lane == 0) {
                    const int ij = triangle(t, j);
                    const float e = lower[ij];
                    lower[ij] = bet[t] * e * kk;
                    attn[ij] = e * qkj;
                }
            }
        }
        // K*S and Q*S share the same state tile. Retain the query projection
        // in registers across the triangular solve, preserving each dot's
        // original ascending-dimension FMA sequence.
        float qs[CHUNK / warps];
        #pragma unroll
        for (int i = 0; i < CHUNK / warps; ++i) {
            const int t = warp + i * warps;
            if (t < n) {
                const float* kt = k + size_t(t) * C;
                const float* qt = q + size_t(t) * C;
                float ks = 0.0f, qsum = 0.0f;
                #pragma unroll 4
                for (int d = 0; d < DIM; ++d) {
                    const float x = s[d][lane];
                    ks = fmaf(kt[d], x, ks);
                    qsum = fmaf(qt[d], x, qsum);
                }
                qs[i] = qsum;
                u[t][lane] = bet[t] * fmaf(-prefix[t], ks, v[size_t(t) * C + lane]);
            }
        }
        __syncthreads();
        if (tid < TILE) {
            for (int t = 0; t < n; ++t) {
                float x = u[t][tid];
                for (int j = 0; j < t; ++j) x = fmaf(-lower[triangle(t, j)], u[j][tid], x);
                u[t][tid] = x;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < CHUNK / warps; ++i) {
            const int t = warp + i * warps;
            if (t < n) {
                float intra = 0.0f;
                for (int j = 0; j <= t; ++j) intra = fmaf(attn[triangle(t, j)], u[j][lane], intra);
                out[(size_t(base + t) * Hv + h) * DIM + v0 + lane] = fmaf(prefix[t], qs[i], intra);
            }
        }
        __syncthreads();
        // Stage half of the key dimension at a time, transforming the
        // strided scalar loads of the state update into coalesced row loads.
        for (int d0 = 0; d0 < DIM; d0 += DIM / 2) {
            for (int i = tid; i < n * (DIM / 2); i += THREADS) {
                const int j = i / (DIM / 2), d = i % (DIM / 2);
                workspace.weighted_k[d][j] = tail[j] * k[size_t(j) * C + d0 + d];
            }
            __syncthreads();
            for (int d = warp; d < DIM / 2; d += warps) {
                float update = 0.0f;
                for (int j = 0; j < n; ++j) update = fmaf(workspace.weighted_k[d][j], u[j][lane], update);
                s[d0 + d][lane] = fmaf(prefix[n - 1], s[d0 + d][lane], update);
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < DIM * TILE; i += THREADS) state[(i / TILE) * DIM + i % TILE] = s[i / TILE][i % TILE];
}

int zf_gdn_chunk_prefill(const float* qkv, const float* g, const float* beta, float* ssm_state_pool, const int32_t* slot_ids,
                         const int32_t* cu_seqlens, int B, int Hk, int Hv, int dk, int dv, float* out, cudaStream_t stream) {
    if (!B || !Hv) return 0;
    if (dk != DIM || dv != DIM) return cudaErrorInvalidValue;
    gdn_chunk<<<dim3(Hv, B, DIM / TILE), THREADS, 0, stream>>>(qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, out);
    return cudaGetLastError();
}

static __global__ void gated_norm(float* o, const float* z, int ldz, const float* w, int T, int Hv, int dv, float eps) {
    size_t row = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
    if (row >= size_t(T) * Hv) return;
    const int lane = threadIdx.x % WARP;
    float* x = o + row * dv;
    const float* gate = z + (row / Hv) * ldz + (row % Hv) * dv;
    float sum = 0.0f;
    for (int j = lane; j < dv; j += WARP) sum = fmaf(x[j], x[j], sum);
    float inv = rsqrtf(warp_sum(sum) / dv + eps);
    for (int j = lane; j < dv; j += WARP) x[j] = x[j] * inv * w[j] * sigmoid(gate[j]);
}

static __global__ void gated_norm128(float4* o, const float4* z, int ldz, const float4* w, int T, int Hv, float eps) {
    const size_t row = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
    if (row >= size_t(T) * Hv) return;
    const int lane = threadIdx.x % WARP;
    float4* dst = o + row * WARP + lane;
    const float4 x = *dst;
    float sum = fmaf(x.x, x.x, 0.0f);
    sum = fmaf(x.y, x.y, sum);
    sum = fmaf(x.z, x.z, sum);
    sum = fmaf(x.w, x.w, sum);
    const float inv = rsqrtf(warp_sum(sum) / 128.0f + eps);
    const float4 gamma = w[lane], gate = z[(row / Hv) * ldz + (row % Hv) * WARP + lane];
    *dst = make_float4(x.x * inv * gamma.x * sigmoid(gate.x),
                       x.y * inv * gamma.y * sigmoid(gate.y),
                       x.z * inv * gamma.z * sigmoid(gate.z),
                       x.w * inv * gamma.w * sigmoid(gate.w));
}

int zf_gdn_gated_rmsnorm(float* o, const float* z, int ldz, const float* w, int T, int Hv, int dv, float eps, cudaStream_t stream) {
    if (!T || !Hv || !dv) return 0;
    constexpr int warps = THREADS / WARP;
    if (dv == 128 && ldz % 4 == 0 && aligned4(o) && aligned4(z) && aligned4(w)) {
        gated_norm128<<<(size_t(T) * Hv + warps - 1) / warps, THREADS, 0, stream>>>(
            reinterpret_cast<float4*>(o), reinterpret_cast<const float4*>(z), ldz / 4,
            reinterpret_cast<const float4*>(w), T, Hv, eps);
        return cudaGetLastError();
    }
    gated_norm<<<(size_t(T) * Hv + warps - 1) / warps, THREADS, 0, stream>>>(o, z, ldz, w, T, Hv, dv, eps);
    return cudaGetLastError();
}

static __global__ void ple_gate(const float* res, const float* key, const float* value, const float* w_key, const float* w_query,
                                 const float* w_conv, int hc, int D, float eps, float* gated, float* normed) {
    const int t = blockIdx.x, c = blockIdx.y, tid = threadIdx.x;
    const int lane = tid % WARP, warp = tid / WARP;
    const size_t offset = (size_t(t) * hc + c) * D;
    res += offset;
    key += offset;
    value += size_t(t) * D;
    w_key += size_t(c) * D;
    w_query += size_t(c) * D;
    w_conv += size_t(c) * D;
    float kk = 0.0f, qq = 0.0f, dot = 0.0f, vv = 0.0f;
    for (int d = tid; d < D; d += THREADS) {
        float k = key[d], q = res[d], v = value[d];
        kk = fmaf(k, k, kk);
        qq = fmaf(q, q, qq);
        dot = fmaf(k * (1.0f + w_key[d]), q * (1.0f + w_query[d]), dot);
        vv = fmaf(v, v, vv);
    }
    kk = warp_sum(kk);
    qq = warp_sum(qq);
    dot = warp_sum(dot);
    vv = warp_sum(vv);
    __shared__ float sums[THREADS / WARP][4], gate, inv;
    if (lane == 0) {
        sums[warp][0] = kk;
        sums[warp][1] = qq;
        sums[warp][2] = dot;
        sums[warp][3] = vv;
    }
    __syncthreads();
    if (tid == 0) {
        kk = qq = dot = vv = 0.0f;
        for (int i = 0; i < THREADS / WARP; ++i) {
            kk += sums[i][0];
            qq += sums[i][1];
            dot += sums[i][2];
            vv += sums[i][3];
        }
        float s = dot * rsqrtf(kk / D + eps) * rsqrtf(qq / D + eps) * rsqrtf(float(D));
        float signed_root = s == 0.0f ? 0.0f : copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s);
        gate = sigmoid(signed_root);
        inv = rsqrtf(gate * gate * (vv / D) + eps);
    }
    __syncthreads();
    for (int d = tid; d < D; d += THREADS) {
        float x = gate * value[d];
        gated[offset + d] = x;
        normed[offset + d] = x * inv * (1.0f + w_conv[d]);
    }
}

int zf_ple_gate(const float* res, const float* key, const float* value, const float* w_key, const float* w_query,
                const float* w_conv, int T, int hc, int D, float eps, float* gated, float* normed, cudaStream_t stream) {
    if (!T || !hc || !D) return 0;
    ple_gate<<<dim3(T, hc), THREADS, 0, stream>>>(res, key, value, w_key, w_query, w_conv, hc, D, eps, gated, normed);
    return cudaGetLastError();
}

int zf_ple_conv_residual(float* res, const float* gated, const float* normed, const float* w, int conv_k, int dilation,
                         float* state_pool, const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int HD, cudaStream_t stream) {
    if (!B || !HD) return 0;
    if (conv_k == 4 && dilation > 0 && HD % 4 == 0 && aligned4(res) && aligned4(gated)
            && aligned4(normed) && aligned4(w) && aligned4(state_pool)) {
        constexpr int threads = 64;
        causal_conv4<true><<<dim3((HD / 4 + threads - 1) / threads, B), threads, 0, stream>>>(
            reinterpret_cast<const float4*>(normed), HD / 4, reinterpret_cast<const float4*>(w), dilation,
            reinterpret_cast<float4*>(state_pool), slot_ids, cu_seqlens, HD / 4,
            reinterpret_cast<const float4*>(gated), reinterpret_cast<float4*>(res));
        return cudaGetLastError();
    }
    causal_conv<true><<<dim3((HD + THREADS - 1) / THREADS, B), THREADS, 0, stream>>>(
        normed, HD, w, conv_k, dilation, state_pool, slot_ids, cu_seqlens, HD, gated, res);
    return cudaGetLastError();
}
