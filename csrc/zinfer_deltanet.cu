#include "zinfer_kernels.h"
#include "zinfer_pdl.cuh"
#include <atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
static std::atomic<int> g_gdn_splitv4{1};
static std::atomic<int> g_gdn_verify_chunk{1};
// Mission #42: Compact-WY / TreeWY (arXiv:2608.20961) + ReplaySSM (arXiv:2610.13778)
// 0 = M38 chunk8 baseline, 1 = TreeWY ping-pong verify + 1-barrier WY replay,
// 2 = ReplaySSM output-only verify + L=16 ring buffer + 1-barrier flush.
static std::atomic<int> g_gdn_treewy{0};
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
                                    const float4* gated, float4* out,
                                    float4* prefixes, int prefix_count) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y, start = cu[b], count = cu[b + 1] - start;
    if (!count) {
        if (dilation == 1) {
            zf_pdl_wait();
            zf_pdl_trigger();
        }
        return;
    }
    const bool active = ch < C;
    const int hist = 3 * dilation;
    const size_t slot = slots[b];
    float4* state = pool + slot * hist * C + (active ? ch : 0);
    const float4* src = x + size_t(start) * ldx + (active ? ch : 0);
    const float4 wx = active ? w[ch * 4] : make_float4(0, 0, 0, 0);
    const float4 wy = active ? w[ch * 4 + 1] : make_float4(0, 0, 0, 0);
    const float4 wz = active ? w[ch * 4 + 2] : make_float4(0, 0, 0, 0);
    const float4 ww = active ? w[ch * 4 + 3] : make_float4(0, 0, 0, 0);
    for (int phase = 0; phase < min(count, dilation); ++phase) {
        float4 a = active ? state[size_t(phase) * C] : make_float4(0, 0, 0, 0);
        float4 b0 = active ? state[size_t(phase + dilation) * C] : make_float4(0, 0, 0, 0);
        float4 c = active ? state[size_t(phase + 2 * dilation) * C] : make_float4(0, 0, 0, 0);
        if (phase == 0) zf_pdl_wait();
        if (active) {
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
                if constexpr (!Residual) {
                    if (prefixes && dilation == 1 && t + 1 < count && t < prefix_count) {
                        float4* p = prefixes + (slot * prefix_count + t) * (3 * C) + ch;
                        p[0] = a;
                        p[C] = b0;
                        p[2 * C] = c;
                    }
                }
            }
        }
        if (dilation == 1) {
            __syncthreads();
            zf_pdl_trigger();
            if (active) {
                state[0] = a;
                state[C] = b0;
                state[2 * C] = c;
            }
            return;
        }
    }
    if (!active) return;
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
                       const int32_t* cu_seqlens, int B, int C, float* out,
                       float* prefixes, int prefix_count, cudaStream_t stream) {
    if (!B || !C) return 0;
    if (conv_k == 4 && C % 4 == 0 && ldx % 4 == 0 && aligned4(x) && aligned4(w)
            && aligned4(conv_state_pool) && aligned4(out) && (!prefixes || aligned4(prefixes))) {
        constexpr int threads = 64;
        zf_launch_pdl(dim3((C / 4 + threads - 1) / threads, B), threads, 0, stream, causal_conv4<false>,
            reinterpret_cast<const float4*>(x), ldx / 4, reinterpret_cast<const float4*>(w), 1,
            reinterpret_cast<float4*>(conv_state_pool), slot_ids, cu_seqlens, C / 4, static_cast<const float4*>(nullptr),
            reinterpret_cast<float4*>(out), reinterpret_cast<float4*>(prefixes), prefix_count);
        return cudaGetLastError();
    }
    if (prefixes && prefix_count > 0) {
        int rc = zf_conv_save_prefixes(x, ldx, conv_state_pool, slot_ids, cu_seqlens, B, C, conv_k - 1, prefixes, prefix_count, stream);
        if (rc != 0) return rc;
    }
    causal_conv<false><<<dim3((C + THREADS - 1) / THREADS, B), THREADS, 0, stream>>>(
        x, ldx, w, conv_k, 1, conv_state_pool, slot_ids, cu_seqlens, C, nullptr, out);
    return cudaGetLastError();
}

// Mission #52: Read-only LoopRes-v2 `preview_p1` Pass r>=2 causal conv4 + SiLU.
// Tap 0 is Pass r's x[t]; taps 1..3 come from Pass 1's pre-batch state (t == 0) or
// Pass 1's saved proper prefix `p1_prefixes[slot, t - 1]` (t >= 1). Zero state writes.
static __global__ void causal_conv4_preview_p1(
    const float4* __restrict__ x, int ldx, const float4* __restrict__ w,
    const float4* __restrict__ pre_pool, const float4* __restrict__ p1_prefixes, int prefix_count,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ cu, int C,
    float4* __restrict__ out) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y, start = cu[b], count = cu[b + 1] - start;
    if (!count) {
        zf_pdl_wait();
        zf_pdl_trigger();
        return;
    }
    const bool active = ch < C;
    const size_t slot = slots[b];
    const float4* pre_state = pre_pool + slot * 3 * C + (active ? ch : 0);
    const float4* src = x + size_t(start) * ldx + (active ? ch : 0);
    const float4 wx = active ? w[ch * 4] : make_float4(0, 0, 0, 0);
    const float4 wy = active ? w[ch * 4 + 1] : make_float4(0, 0, 0, 0);
    const float4 wz = active ? w[ch * 4 + 2] : make_float4(0, 0, 0, 0);
    const float4 ww = active ? w[ch * 4 + 3] : make_float4(0, 0, 0, 0);
    zf_pdl_wait();
    if (active) {
        for (int t = 0; t < count; ++t) {
            float4 a, b0, c;
            if (t == 0) {
                a = pre_state[0];
                b0 = pre_state[C];
                c = pre_state[2 * C];
            } else {
                const int pidx = (t - 1 < prefix_count) ? (t - 1) : (prefix_count - 1);
                const float4* p = p1_prefixes + (slot * size_t(prefix_count) + size_t(pidx)) * (3 * C) + ch;
                a = p[0];
                b0 = p[C];
                c = p[2 * C];
            }
            const float4 d = src[size_t(t) * ldx];
            out[size_t(start + t) * C + ch] = make_float4(
                conv4_dot(wx, a.x, b0.x, c.x, d.x),
                conv4_dot(wy, a.y, b0.y, c.y, d.y),
                conv4_dot(wz, a.z, b0.z, c.z, d.z),
                conv4_dot(ww, a.w, b0.w, c.w, d.w));
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

static __global__ void causal_conv_preview_p1(
    const float* __restrict__ x, int ldx, const float* __restrict__ w, int conv_k,
    const float* __restrict__ pre_pool, const float* __restrict__ p1_prefixes, int prefix_count,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ cu, int C,
    float* __restrict__ out) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (ch >= C) return;
    const int start = cu[b], count = cu[b + 1] - start;
    if (!count) return;
    const int hist = conv_k - 1;
    const size_t slot = slots[b];
    const float* pre_state = hist ? pre_pool + slot * size_t(hist) * C + ch : nullptr;
    const float* src = x + size_t(start) * ldx + ch;
    const float* weights = w + size_t(ch) * conv_k;
    for (int t = 0; t < count; ++t) {
        const float* h_ptr = pre_state;
        if (t > 0 && hist > 0 && p1_prefixes && prefix_count > 0) {
            const int pidx = (t - 1 < prefix_count) ? (t - 1) : (prefix_count - 1);
            h_ptr = p1_prefixes + (slot * size_t(prefix_count) + size_t(pidx)) * size_t(hist) * C + ch;
        }
        float sum = 0.0f;
        for (int j = 0; j < hist; ++j) {
            sum = fmaf(weights[j], h_ptr[size_t(j) * C], sum);
        }
        sum = fmaf(weights[hist], src[size_t(t) * ldx], sum);
        out[size_t(start + t) * C + ch] = silu(sum);
    }
}

int zf_gdn_conv1d_silu_preview_p1(const float* x, int ldx, const float* w, int conv_k,
                                  const float* pre_conv_pool, const float* p1_prefixes, int prefix_count,
                                  const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int C,
                                  float* out, cudaStream_t stream) {
    if (!B || !C) return 0;
    if (conv_k == 4 && C % 4 == 0 && ldx % 4 == 0 && aligned4(x) && aligned4(w)
            && aligned4(pre_conv_pool) && aligned4(out) && (!p1_prefixes || aligned4(p1_prefixes))) {
        constexpr int threads = 64;
        zf_launch_pdl(dim3((C / 4 + threads - 1) / threads, B), threads, 0, stream, causal_conv4_preview_p1,
            reinterpret_cast<const float4*>(x), ldx / 4, reinterpret_cast<const float4*>(w),
            reinterpret_cast<const float4*>(pre_conv_pool), reinterpret_cast<const float4*>(p1_prefixes),
            prefix_count, slot_ids, cu_seqlens, C / 4, reinterpret_cast<float4*>(out));
        return cudaGetLastError();
    }
    causal_conv_preview_p1<<<dim3((C + THREADS - 1) / THREADS, B), THREADS, 0, stream>>>(
        x, ldx, w, conv_k, pre_conv_pool, p1_prefixes, prefix_count, slot_ids, cu_seqlens, C, out);
    return cudaGetLastError();
}

static __global__ void gdn_prep(float* qkv, int T, int Hk, int Hv, int dk, int dv, const float* ba, int ld_ba,
                                const float* A_log, const float* dt_bias, float* g, float* beta) {
    const int lane = threadIdx.x % WARP;
    const int units = 2 * Hk + (Hv + WARP - 1) / WARP;
    const size_t unit = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
    const size_t t = unit / units;
    const int h = unit % units;
    zf_pdl_wait();
    if (t < size_t(T)) {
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
    __syncthreads();
    zf_pdl_trigger();
}

int zf_gdn_prep(float* qkv, int T, int Hk, int Hv, int dk, int dv, const float* ba, int ld_ba, const float* A_log,
                const float* dt_bias, float* g, float* beta, cudaStream_t stream) {
    if (!T || !Hv) return 0;
    constexpr int warps = THREADS / WARP;
    size_t units = size_t(T) * (2 * Hk + (Hv + WARP - 1) / WARP);
    zf_launch_pdl((units + warps - 1) / warps, THREADS, 0, stream, gdn_prep, qkv, T, Hk, Hv, dk, dv, ba, ld_ba, A_log, dt_bias, g, beta);
    return cudaGetLastError();
}

// Four warps partition the key rows of a 32-value-column tile. Keeping it in
// registers avoids reading/writing the entire recurrent state for every token.
template <int MaxDk, bool Save>
static __global__ void gdn_recurrent(const float* qkv, const float* g, const float* beta, float* pool,
                                     float* alt_pool, const int32_t* buf_sel,
                                     const int32_t* slots, const int32_t* cu, int Hk, int Hv, int dk, int dv,
                                     float* out, float* prefixes, int prefix_count) {
    constexpr int warps = THREADS / WARP;
    constexpr int rows = MaxDk / warps;
    const int lane = threadIdx.x % WARP, warp = threadIdx.x / WARP;
    const int h = blockIdx.x, b = blockIdx.y, col = blockIdx.z * WARP + lane;
    const int start = cu[b], end = cu[b + 1];
    if (start == end) return;
    const int hk = h / (Hv / Hk), qk = Hk * dk, C = 2 * qk + Hv * dv;
    const int slot = slots[b];
    float* base_pool = (buf_sel && buf_sel[slot]) ? alt_pool : pool;
    float* state = base_pool + (size_t(slot) * Hv + h) * dk * dv;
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

static constexpr int GDN_T256 = 256;

// One CTA owns the entire 128x128 matrix using 4 warps (THREADS=128, 32 key rows/warp) with PDL
// overlap across zf_gdn_prep -> recurrent -> zf_gdn_gated_rmsnorm. The 4-way key-row partition and
// FP32 summation order match the scalar `gdn_recurrent<128>` path (and M15/M16) bit-for-bit; using
// 8 warps changes the FP32 reduction tree (4x32 vs 8x16), which perturbs borderline Top-8/256 MoE
// router ties across 30 GDN layers without improving B=1..4 SM occupancy (32*B <= 128 < 170 SMs).
template <bool Save>
static __global__ void gdn_recurrent128(const float* qkv, const float* g, const float* beta, float* pool,
                                       float* alt_pool, const int32_t* buf_sel,
                                       const int32_t* slots, const int32_t* cu, int Hk, int Hv,
                                       float* out, float* prefixes, int prefix_count) {
    constexpr int warps = THREADS / WARP, rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    const int h = blockIdx.x, b = blockIdx.y, start = cu[b], end = cu[b + 1];
    if (start == end) {
        zf_pdl_wait();
        zf_pdl_trigger();
        return;
    }
    const int hk = h / (Hv / Hk), qk = Hk * 128, C = 2 * qk + Hv * 128;
    const int slot = slots[b];
    float* base_pool = (buf_sel && buf_sel[slot]) ? alt_pool : pool;
    float4* state = reinterpret_cast<float4*>(base_pool + (size_t(slot) * Hv + h) * 128 * 128);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) s[i] = state[(warp + i * warps) * WARP + lane];
    zf_pdl_wait();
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
    // Warp 0 writes `out[end - 1]` above while warps 1..3 skip the branch; synchronize the CTA
    // before signaling PDL completion so `gated_norm128` cannot read stale `out`.
    __syncthreads();
    zf_pdl_trigger();
    #pragma unroll
    for (int i = 0; i < rows; ++i) state[(warp + i * warps) * WARP + lane] = s[i];
}

template <bool Save>
static int launch_gdn_recurrent(const float* qkv, const float* g, const float* beta, float* ssm_state_pool,
                                float* alt_pool, const int32_t* buf_sel,
                                const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int Hk, int Hv,
                                int dk, int dv, float* out, float* prefixes, int prefix_count, cudaStream_t stream) {
    if (dk == 128 && dv == 128 && aligned4(qkv) && aligned4(ssm_state_pool) && aligned4(out)
            && (!Save || aligned4(prefixes))) {
        zf_launch_pdl(dim3(Hv, B), THREADS, 0, stream, gdn_recurrent128<Save>,
            qkv, g, beta, ssm_state_pool, alt_pool, buf_sel, slot_ids, cu_seqlens, Hk, Hv, out, prefixes, prefix_count);
        return cudaGetLastError();
    }
    const dim3 grid(Hv, B, (dv + WARP - 1) / WARP);
    if (dk <= 32) {
        gdn_recurrent<32, Save><<<grid, THREADS, 0, stream>>>(qkv, g, beta, ssm_state_pool, alt_pool, buf_sel, slot_ids, cu_seqlens, Hk, Hv, dk, dv, out, prefixes, prefix_count);
    } else if (dk <= 64) {
        gdn_recurrent<64, Save><<<grid, THREADS, 0, stream>>>(qkv, g, beta, ssm_state_pool, alt_pool, buf_sel, slot_ids, cu_seqlens, Hk, Hv, dk, dv, out, prefixes, prefix_count);
    } else {
        gdn_recurrent<128, Save><<<grid, THREADS, 0, stream>>>(qkv, g, beta, ssm_state_pool, alt_pool, buf_sel, slot_ids, cu_seqlens, Hk, Hv, dk, dv, out, prefixes, prefix_count);
    }
    return cudaGetLastError();
}

static __global__ void gdn_recurrent128_rank1(const float* qkv, const float* g, const float* beta, float* pool,
                                              const int32_t* slots, const int32_t* cu, int Hk, int Hv,
                                              float* out, float* prefixes_s0, float* rank1, int prefix_count,
                                              const int32_t* buf_sel) {
    constexpr int warps = GDN_T256 / WARP, rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    const int h = blockIdx.x, b = blockIdx.y, start = cu[b], end = cu[b + 1];
    if (start == end) {
        zf_pdl_wait();
        zf_pdl_trigger();
        return;
    }
    const int hk = h / (Hv / Hk), qk = Hk * 128, C = 2 * qk + Hv * 128;
    const int slot = slots[b];
    const size_t off = (size_t(slot) * Hv + h) * 128 * 128;
    const bool pingpong = (buf_sel != nullptr);
    const int sel = pingpong ? buf_sel[slot] : 0;
    const float4* src_state = reinterpret_cast<const float4*>((sel ? prefixes_s0 : pool) + off);
    float4* dst_state = reinterpret_cast<float4*>(pingpong ? ((sel ? pool : prefixes_s0) + off) : (pool + off));
    float4* s0_dst = pingpong ? nullptr : reinterpret_cast<float4*>(prefixes_s0 + off);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        float4 v0 = src_state[(warp + i * warps) * WARP + lane];
        s[i] = v0;
        if (s0_dst) s0_dst[(warp + i * warps) * WARP + lane] = v0;
    }
    zf_pdl_wait();
    // Mission #29: Single-pass algebraic recurrence `q@(d*S + k*delta^T) = q@(d*S) + (q@k)*delta^T`
    // with 2-slot ping-pong `q/k/v` cuts per-token `__syncthreads()` barriers from 3 -> 2 (33%)
    // and eliminates the second cross-warp `partial_q` barrier across all 30 GDN verify layers.
    __shared__ float q[2][128], k[2][128], decay_s[2], bet_s[2], qk_warp[2][4];
    __shared__ float4 v[2][WARP], partial_k[warps][WARP], partial_q[warps][WARP];
    for (int t = start; t < end; ++t) {
        const int buf = (t - start) & 1;
        const float* x = qkv + size_t(t) * C + hk * 128;
        const size_t gh = size_t(t) * Hv + h;
        if (tid < 128) {
            const float qv = x[tid];
            const float kv_in = x[qk + tid];
            q[buf][tid] = qv;
            k[buf][tid] = kv_in;
            const float qk_p = warp_sum(qv * kv_in);
            if (lane == 0) qk_warp[buf][warp] = qk_p;
        }
        if (warp == 0) {
            v[buf][lane] = reinterpret_cast<const float4*>(qkv + size_t(t) * C + 2 * qk + h * 128)[lane];
        }
        if (tid == 0) {
            decay_s[buf] = expf(g[gh]);
            bet_s[buf] = beta[gh];
        }
        __syncthreads();
        const float dec = decay_s[buf];
        const float bet = bet_s[buf];
        const float qk_dot = qk_warp[buf][0] + qk_warp[buf][1] + qk_warp[buf][2] + qk_warp[buf][3];
        float4 kv = make_float4(0, 0, 0, 0);
        float4 qs = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            s[i] = scale4(s[i], dec);
            kv = fma4(s[i], k[buf][row], kv);
            qs = fma4(s[i], q[buf][row], qs);
        }
        partial_k[warp][lane] = kv;
        partial_q[warp][lane] = qs;
        __syncthreads();
        float4 dot = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int w = 0; w < warps; ++w) {
            const float4 p = partial_k[w][lane];
            dot = make_float4(dot.x + p.x, dot.y + p.y, dot.z + p.z, dot.w + p.w);
        }
        const float4 vv = v[buf][lane];
        const float4 delta = scale4(make_float4(vv.x - dot.x, vv.y - dot.y, vv.z - dot.z, vv.w - dot.w), bet);
        if (warp == 0) {
            float4 dot_q = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int w = 0; w < warps; ++w) {
                const float4 p = partial_q[w][lane];
                dot_q = make_float4(dot_q.x + p.x, dot_q.y + p.y, dot_q.z + p.z, dot_q.w + p.w);
            }
            reinterpret_cast<float4*>(out + gh * 128)[lane] = fma4(delta, qk_dot, dot_q);
        }
        if (t + 1 < end && t - start < prefix_count) {
            float* r1 = rank1 + ((size_t(slot) * prefix_count + (t - start)) * Hv + h) * 260;
            if (tid < 128) r1[tid] = k[buf][tid];
            if (warp == 0) {
                reinterpret_cast<float4*>(r1 + 128)[lane] = delta;
                if (lane == 0) r1[256] = dec;
            }
        }
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            s[i] = fma4(delta, k[buf][row], s[i]);
        }
    }
    __syncthreads();
    zf_pdl_trigger();
    #pragma unroll
    for (int i = 0; i < rows; ++i) dst_state[(warp + i * warps) * WARP + lane] = s[i];
}

// Mission #34: 4-way V-column split (`dim3(Hv, 4, B) = 128 CTAs` for B=1, Hv=32 -> 75.3% of 170
// Blackwell SMs vs 32 CTAs = 18.8% in `gdn_recurrent128_rank1`). Each CTA uses 4 warps (128 threads),
// halves per-thread state registers (`float s[32]` vs `float4 s[16]`), performs 128B coalesced row
// loads/stores across the 32 V-columns owned by `vc = blockIdx.y`, and keeps bit-identical `out` /
// `dst_state` / `rank1` layout (`vc == 0` writes shared `k` and `dec`). Strictly called via
// `zf_gdn_recurrent_rank1` (`save_spec_prefixes == true`, T >= 2), leaving T == 1 100% untouched.
static __global__ void __launch_bounds__(128, 4) gdn_recurrent128_rank1_splitv4(
    const float* qkv, const float* g, const float* beta, float* pool,
    const int32_t* slots, const int32_t* cu, int Hk, int Hv,
    float* out, float* prefixes_s0, float* rank1, int prefix_count,
    const int32_t* buf_sel) {
    constexpr int warps = 4, rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.x, vc = blockIdx.y, b = blockIdx.z;
    const int start = cu[b], end = cu[b + 1];
    if (start == end) {
        zf_pdl_wait();
        zf_pdl_trigger();
        return;
    }
    const int col = vc * 32 + lane;
    const int hk = h / (Hv / Hk), qk = Hk * 128, C = 2 * qk + Hv * 128;
    const int slot = slots[b];
    const size_t off = (size_t(slot) * Hv + h) * 128 * 128;
    const bool pingpong = (buf_sel != nullptr);
    const int sel = pingpong ? buf_sel[slot] : 0;
    const float* src_state = (sel ? prefixes_s0 : pool) + off;
    float* dst_state = pingpong ? ((sel ? pool : prefixes_s0) + off) : (pool + off);
    float* s0_dst = pingpong ? nullptr : (prefixes_s0 + off);

    float s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        const int idx = (warp + i * warps) * 128 + col;
        const float v0 = src_state[idx];
        s[i] = v0;
        if (s0_dst) s0_dst[idx] = v0;
    }
    zf_pdl_wait();

    __shared__ float q[2][128], k[2][128], decay_s[2], bet_s[2], qk_warp[2][4];
    __shared__ float v[2][WARP], partial_k[warps][WARP], partial_q[warps][WARP];
    for (int t = start; t < end; ++t) {
        const int buf = (t - start) & 1;
        const float* x = qkv + size_t(t) * C + hk * 128;
        const size_t gh = size_t(t) * Hv + h;
        const float qv = x[tid];
        const float kv_in = x[qk + tid];
        q[buf][tid] = qv;
        k[buf][tid] = kv_in;
        const float qk_p = warp_sum(qv * kv_in);
        if (lane == 0) qk_warp[buf][warp] = qk_p;
        if (warp == 0) {
            v[buf][lane] = qkv[size_t(t) * C + 2 * qk + h * 128 + col];
        }
        if (tid == 0) {
            decay_s[buf] = expf(g[gh]);
            bet_s[buf] = beta[gh];
        }
        __syncthreads();

        const float dec = decay_s[buf];
        const float bet = bet_s[buf];
        const float qk_dot = qk_warp[buf][0] + qk_warp[buf][1] + qk_warp[buf][2] + qk_warp[buf][3];
        float kv = 0.0f;
        float qs = 0.0f;
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            s[i] *= dec;
            kv = fmaf(s[i], k[buf][row], kv);
            qs = fmaf(s[i], q[buf][row], qs);
        }
        partial_k[warp][lane] = kv;
        partial_q[warp][lane] = qs;
        __syncthreads();

        const float dot = partial_k[0][lane] + partial_k[1][lane] + partial_k[2][lane] + partial_k[3][lane];
        const float delta = (v[buf][lane] - dot) * bet;
        if (warp == 0) {
            const float dot_q = partial_q[0][lane] + partial_q[1][lane] + partial_q[2][lane] + partial_q[3][lane];
            out[gh * 128 + col] = fmaf(delta, qk_dot, dot_q);
        }
        if (t + 1 < end && t - start < prefix_count) {
            float* r1 = rank1 + ((size_t(slot) * prefix_count + (t - start)) * Hv + h) * 260;
            if (vc == 0) {
                r1[tid] = k[buf][tid];
                if (tid == 0) r1[256] = dec;
            }
            if (warp == 0) {
                r1[128 + col] = delta;
            }
        }
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            s[i] = fmaf(delta, k[buf][row], s[i]);
        }
    }
    __syncthreads();
    zf_pdl_trigger();
    #pragma unroll
    for (int i = 0; i < rows; ++i) dst_state[(warp + i * warps) * 128 + col] = s[i];
}

// Mission #38: Chunk-8 splitv4 GDN verify kernel (`dim3(Hv, 4, B)` for `B <= 4`, `0% T==1` touch).
// Hoists all `q, k, v, g, beta` loads + parallel `expf(g)` for up to 8 tokens into shared memory,
// double-buffers `partial_k`/`partial_q` to cut per-token CTA barriers in half (`2*T -> T`),
// fuses step `t-1`'s rank-1 state update (`fmaf(delta_prev, k_prev, s[i])`) with step `t`'s decay
// and matvec (`* dec`, `kv`, `qs`), and fuses the final rank-1 update directly into `dst_state`.
// Bit-identical IEEE-754 arithmetic order and `rank1` layout to `gdn_recurrent128_rank1_splitv4`.
static __global__ void __launch_bounds__(128, 4) gdn_recurrent128_rank1_splitv4_chunk8(
    const float* __restrict__ qkv, const float* __restrict__ g, const float* __restrict__ beta,
    float* __restrict__ pool, const int32_t* __restrict__ slots, const int32_t* __restrict__ cu,
    int Hk, int Hv, float* __restrict__ out, float* __restrict__ prefixes_s0,
    float* __restrict__ rank1, int prefix_count, const int32_t* __restrict__ buf_sel) {
    constexpr int warps = 4, rows = 128 / warps;
    constexpr int kChunkT = 8;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.x, vc = blockIdx.y, b = blockIdx.z;
    const int start = cu[b], end = cu[b + 1];
    if (start == end) {
        zf_pdl_wait();
        zf_pdl_trigger();
        return;
    }
    const int col = vc * 32 + lane;
    const int hk = h / (Hv / Hk), qk = Hk * 128, C = 2 * qk + Hv * 128;
    const int slot = slots[b];
    const size_t off = (size_t(slot) * Hv + h) * 128 * 128;
    const bool pingpong = (buf_sel != nullptr);
    const int sel = pingpong ? buf_sel[slot] : 0;
    const float* src_state = (sel ? prefixes_s0 : pool) + off;
    float* dst_state = pingpong ? ((sel ? pool : prefixes_s0) + off) : (pool + off);
    float* s0_dst = pingpong ? nullptr : (prefixes_s0 + off);

    float s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        const int idx = (warp + i * warps) * 128 + col;
        const float v0 = src_state[idx];
        s[i] = v0;
        if (s0_dst) s0_dst[idx] = v0;
    }
    zf_pdl_wait();

    __shared__ float q_s[kChunkT][128];
    __shared__ float k_s[kChunkT][128];
    __shared__ float v_s[kChunkT][WARP];
    __shared__ float dec_s[kChunkT];
    __shared__ float bet_s[kChunkT];
    __shared__ float qk_warp[kChunkT][4];
    __shared__ float partial_k[2][warps][WARP];
    __shared__ float partial_q[2][warps][WARP];

    for (int chunk_start = start; chunk_start < end; chunk_start += kChunkT) {
        const int chunk_end = (chunk_start + kChunkT < end) ? (chunk_start + kChunkT) : end;
        const int chunk_len = chunk_end - chunk_start;

        for (int ci = 0; ci < chunk_len; ++ci) {
            const int t = chunk_start + ci;
            const float* x = qkv + size_t(t) * C + hk * 128;
            const float qv = x[tid];
            const float kv_in = x[qk + tid];
            q_s[ci][tid] = qv;
            k_s[ci][tid] = kv_in;
            const float qk_p = warp_sum(qv * kv_in);
            if (lane == 0) qk_warp[ci][warp] = qk_p;
            if (warp == 0) {
                v_s[ci][lane] = qkv[size_t(t) * C + 2 * qk + h * 128 + col];
            }
        }
        if (tid < chunk_len) {
            const size_t gh = size_t(chunk_start + tid) * Hv + h;
            dec_s[tid] = expf(g[gh]);
            bet_s[tid] = beta[gh];
        }
        __syncthreads();

        float delta_prev = 0.0f;
        for (int ci = 0; ci < chunk_len; ++ci) {
            const int t = chunk_start + ci;
            const int pbuf = ci & 1;
            const float dec = dec_s[ci];
            const float bet = bet_s[ci];
            const float qk_dot = qk_warp[ci][0] + qk_warp[ci][1] + qk_warp[ci][2] + qk_warp[ci][3];
            float kv = 0.0f;
            float qs = 0.0f;
            if (ci == 0) {
                #pragma unroll
                for (int i = 0; i < rows; ++i) {
                    const int row = warp + i * warps;
                    s[i] *= dec;
                    kv = fmaf(s[i], k_s[ci][row], kv);
                    qs = fmaf(s[i], q_s[ci][row], qs);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < rows; ++i) {
                    const int row = warp + i * warps;
                    s[i] = fmaf(delta_prev, k_s[ci - 1][row], s[i]) * dec;
                    kv = fmaf(s[i], k_s[ci][row], kv);
                    qs = fmaf(s[i], q_s[ci][row], qs);
                }
            }
            partial_k[pbuf][warp][lane] = kv;
            partial_q[pbuf][warp][lane] = qs;
            __syncthreads();

            const float dot = partial_k[pbuf][0][lane] + partial_k[pbuf][1][lane] + partial_k[pbuf][2][lane] + partial_k[pbuf][3][lane];
            const float delta = (v_s[ci][lane] - dot) * bet;
            const size_t gh = size_t(t) * Hv + h;
            if (warp == 0) {
                const float dot_q = partial_q[pbuf][0][lane] + partial_q[pbuf][1][lane] + partial_q[pbuf][2][lane] + partial_q[pbuf][3][lane];
                out[gh * 128 + col] = fmaf(delta, qk_dot, dot_q);
            }
            if (t + 1 < end && t - start < prefix_count) {
                float* r1 = rank1 + ((size_t(slot) * prefix_count + (t - start)) * Hv + h) * 260;
                if (vc == 0) {
                    r1[tid] = k_s[ci][tid];
                    if (tid == 0) r1[256] = dec;
                }
                if (warp == 0) {
                    r1[128 + col] = delta;
                }
            }
            delta_prev = delta;
        }

        const int last_ci = chunk_len - 1;
        if (chunk_end < end) {
            #pragma unroll
            for (int i = 0; i < rows; ++i) {
                const int row = warp + i * warps;
                s[i] = fmaf(delta_prev, k_s[last_ci][row], s[i]);
            }
            __syncthreads();
        } else {
            __syncthreads();
            zf_pdl_trigger();
            #pragma unroll
            for (int i = 0; i < rows; ++i) {
                const int row = warp + i * warps;
                dst_state[row * 128 + col] = fmaf(delta_prev, k_s[last_ci][row], s[i]);
            }
        }
    }
}

static __global__ void gdn_replay_prefix128(float* pool, float* prefixes_s0, const float* rank1,
                                            int slot, int accepted_len, int prefix_count, int Hv,
                                            const int32_t* buf_sel) {
    constexpr int warps = GDN_T256 / WARP, rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    const int h = blockIdx.x;
    const size_t off = (size_t(slot) * Hv + h) * 128 * 128;
    const int sel = buf_sel ? buf_sel[slot] : 0;
    const float4* s0_src = reinterpret_cast<const float4*>((sel ? pool : prefixes_s0) + off);
    float4* dst = reinterpret_cast<float4*>((sel ? prefixes_s0 : pool) + off);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) s[i] = s0_src[(warp + i * warps) * WARP + lane];
    __shared__ float k[128], decay;
    __shared__ float4 delta_s[WARP];
    for (int step = 0; step <= accepted_len; ++step) {
        const float* r1 = rank1 + ((size_t(slot) * prefix_count + step) * Hv + h) * 260;
        if (tid < 128) k[tid] = r1[tid];
        if (warp == 0) {
            delta_s[lane] = reinterpret_cast<const float4*>(r1 + 128)[lane];
            if (lane == 0) decay = r1[256];
        }
        __syncthreads();
        const float d = decay;
        const float4 del = delta_s[lane];
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            s[i] = fma4(del, k[row], scale4(s[i], d));
        }
        if (step < accepted_len) __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < rows; ++i) dst[(warp + i * warps) * WARP + lane] = s[i];
}

static __global__ void gdn_replay_prefix128_batch(float* pool, float* prefixes_s0, const float* rank1,
                                                  const int32_t* slots, const int32_t* acc_lens, int prefix_count, int Hv,
                                                  const int32_t* buf_sel) {
    constexpr int warps = GDN_T256 / WARP, rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    const int h = blockIdx.x;
    const int bi = blockIdx.y;
    const int slot = slots[bi];
    const int accepted_len = acc_lens[bi];
    const size_t off = (size_t(slot) * Hv + h) * 128 * 128;
    const int sel = buf_sel ? buf_sel[slot] : 0;
    const float4* s0_src = reinterpret_cast<const float4*>((sel ? pool : prefixes_s0) + off);
    float4* dst = reinterpret_cast<float4*>((sel ? prefixes_s0 : pool) + off);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) s[i] = s0_src[(warp + i * warps) * WARP + lane];
    __shared__ float k[128], decay;
    __shared__ float4 delta_s[WARP];
    for (int step = 0; step <= accepted_len; ++step) {
        const float* r1 = rank1 + ((size_t(slot) * prefix_count + step) * Hv + h) * 260;
        if (tid < 128) k[tid] = r1[tid];
        if (warp == 0) {
            delta_s[lane] = reinterpret_cast<const float4*>(r1 + 128)[lane];
            if (lane == 0) decay = r1[256];
        }
        __syncthreads();
        const float d = decay;
        const float4 del = delta_s[lane];
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            s[i] = fma4(del, k[row], scale4(s[i], d));
        }
        if (step < accepted_len) __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < rows; ++i) dst[(warp + i * warps) * WARP + lane] = s[i];
}

int zf_gdn_recurrent(const float* qkv, const float* g, const float* beta, float* ssm_state_pool,
                     float* alt_pool, const int32_t* buf_sel,
                     const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int Hk, int Hv, int dk, int dv, float* out,
                     float* prefixes, int prefix_count, cudaStream_t stream) {
    if (!B || !Hv || !dk || !dv) return 0;
    if (prefixes) {
        return launch_gdn_recurrent<true>(qkv, g, beta, ssm_state_pool, alt_pool, buf_sel, slot_ids, cu_seqlens, B, Hk, Hv, dk, dv, out, prefixes, prefix_count, stream);
    }
    return launch_gdn_recurrent<false>(qkv, g, beta, ssm_state_pool, alt_pool, buf_sel, slot_ids, cu_seqlens, B, Hk, Hv, dk, dv, out, nullptr, 0, stream);
}

void zf_gdn_set_splitv4(int enable) {
    g_gdn_splitv4.store(enable != 0 ? 1 : 0, std::memory_order_relaxed);
}

void zf_gdn_set_verify_chunk(int enable) {
    g_gdn_verify_chunk.store(enable != 0 ? 1 : 0, std::memory_order_relaxed);
}

void zf_gdn_set_treewy(int mode) {
    if (mode < 0) mode = 0;
    if (mode > 2) mode = 2;
    g_gdn_treewy.store(mode, std::memory_order_relaxed);
}

// Mission #42: Compact-WY / TreeWY (`arXiv:2608.20961`) + ReplaySSM (`arXiv:2610.13778`)
// speculative GDN verify kernel (`dk == dv == 128`, `T >= 2`, `0% T==1` touch, strict `TVD = 0.0`).
//
// Mathematical identity (for any topological tree `parent_idx[t] in {-1, 0..t-1}`, or linear chain
// when `HAS_TREE == false`):
//   p_t = prod_{r <=_anc t} d_r,   e_{t,j} = prod_{j <_anc r <=_anc t} d_r  (e_{t,t} = 1, 0 off-path)
//   (I + L) U = R,   L[t,j] = beta_t e_{t,j} <k_t, k_j> (j <_anc t),   R[t] = beta_t (v_t - p_t S_0*^T k_t)
//   o_t = p_t S_0*^T q_t + sum_{j <=_anc t} e_{t,j} <q_t, k_j> u_j
//   S_last = p_last S_0* + sum_{j=0}^{N-1} e_{last,j} k_j u_j^T
//
// Replaces `T` serialized per-step `__syncthreads()` barriers and `T` serial state updates with:
//   - 1 single parallel read pass over `S_0` + 1 reduction barrier across 4 warps,
//   - register-resident `N x N` unit lower-triangular WY solve in `warp == 0` (0 barriers),
//   - optional ReplaySSM historical ring prefix (`ring_len_dev[slot] <= 16`) with `WRITE_DST == false`
//     output-only verify (eliminating 60 MiB/seq state writes on verify + 120 MiB/seq on rollback).
template <bool WRITE_DST, bool HAS_TREE>
static __global__ void __launch_bounds__(128, 4) gdn_treewy_verify128_splitv4(
    const float* __restrict__ qkv, const float* __restrict__ g, const float* __restrict__ beta,
    float* __restrict__ pool, const int32_t* __restrict__ slots, const int32_t* __restrict__ cu,
    int Hk, int Hv, float* __restrict__ out, float* __restrict__ prefixes_s0,
    float* __restrict__ rank1, int prefix_count, const int32_t* __restrict__ buf_sel,
    const int32_t* __restrict__ parent_idx, int parent_stride,
    const int32_t* __restrict__ ring_len_dev) {
    constexpr int warps = 4, rows = 128 / warps;
    constexpr int kChunkT = 8;
    constexpr int kMaxRing = 16;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.x, vc = blockIdx.y, b = blockIdx.z;
    const int start = cu[b], end = cu[b + 1];
    if (start == end) {
        zf_pdl_wait();
        zf_pdl_trigger();
        return;
    }
    const int col = vc * 32 + lane;
    const int hk = h / (Hv / Hk), qk = Hk * 128, C = 2 * qk + Hv * 128;
    const int slot = slots[b];
    const size_t off = (size_t(slot) * Hv + h) * 128 * 128;
    const bool pingpong = (buf_sel != nullptr);
    const int sel = pingpong ? buf_sel[slot] : 0;
    const float* src_state = (sel ? prefixes_s0 : pool) + off;
    float* dst_state = nullptr;
    float* s0_dst = nullptr;
    if constexpr (WRITE_DST) {
        dst_state = pingpong ? ((sel ? pool : prefixes_s0) + off) : (pool + off);
        s0_dst = pingpong ? nullptr : (prefixes_s0 + off);
    } else {
        (void)dst_state;
        (void)s0_dst;
    }
    if constexpr (!HAS_TREE) {
        (void)parent_idx;
        (void)parent_stride;
    }

    int ring_h = 0;
    if constexpr (!WRITE_DST) {
        if (ring_len_dev != nullptr) {
            ring_h = ring_len_dev[slot];
            if (ring_h < 0) ring_h = 0;
            if (ring_h > kMaxRing) ring_h = kMaxRing;
        }
    } else {
        (void)ring_len_dev;
    }

    float s[WRITE_DST ? rows : 1];
    if constexpr (WRITE_DST) {
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int idx = (warp + i * warps) * 128 + col;
            const float v0 = src_state[idx];
            s[i] = v0;
            if (s0_dst) s0_dst[idx] = v0;
        }
    } else {
        s[0] = 0.0f;
    }
    zf_pdl_wait();

    __shared__ float q_s[kChunkT][128];
    __shared__ float k_s[kChunkT][128];
    __shared__ float v_s[kChunkT][WARP];
    __shared__ float u_s[kChunkT][WARP];
    __shared__ float dec_s[kChunkT];
    __shared__ float bet_s[kChunkT];
    __shared__ float p_s[kChunkT];
    __shared__ float e_s[kChunkT][kChunkT];
    __shared__ float kk_s[kChunkT][kChunkT];
    __shared__ float qk_s[kChunkT][kChunkT];
    __shared__ float ak_red[kChunkT][warps][WARP];
    __shared__ float aq_red[kChunkT][warps][WARP];
    __shared__ float ring_k_s[128];
    __shared__ float ring_u_s[WARP];
    __shared__ float ring_dec_s[kMaxRing];
    __shared__ float ring_e_s[kMaxRing];
    __shared__ float ring_dot_k[kChunkT];
    __shared__ float ring_dot_q[kChunkT];
    __shared__ float p_ring_s;

    for (int chunk_start = start; chunk_start < end; chunk_start += kChunkT) {
        const int chunk_end = (chunk_start + kChunkT < end) ? (chunk_start + kChunkT) : end;
        const int chunk_len = chunk_end - chunk_start;

        #pragma unroll 1
        for (int ci = 0; ci < kChunkT; ++ci) {
            if (ci < chunk_len) {
                const int t = chunk_start + ci;
                const float* x = qkv + size_t(t) * C + hk * 128;
                q_s[ci][tid] = x[tid];
                k_s[ci][tid] = x[qk + tid];
                if (warp == 0) {
                    v_s[ci][lane] = qkv[size_t(t) * C + 2 * qk + h * 128 + col];
                }
            } else {
                q_s[ci][tid] = 0.0f;
                k_s[ci][tid] = 0.0f;
            }
        }
        if (tid < chunk_len) {
            const size_t gh = size_t(chunk_start + tid) * Hv + h;
            dec_s[tid] = expf(g[gh]);
            bet_s[tid] = beta[gh];
        }
        if constexpr (!WRITE_DST) {
            if (ring_h > 0 && chunk_start == start && tid < ring_h) {
                const float* r1 = rank1 + ((size_t(slot) * prefix_count + size_t(tid)) * Hv + h) * 260u;
                ring_dec_s[tid] = r1[256];
            }
        }
        __syncthreads();

        // Phase 1a (tid == 0): Exact root-to-node `p_s` & ancestor-to-node `e_s` decay products
        // computed strictly by multiplication (zero division, immune to small-decay underflow).
        if (tid == 0) {
            if constexpr (HAS_TREE) {
                for (int ci = 0; ci < chunk_len; ++ci) {
                    for (int j = 0; j < chunk_len; ++j) e_s[ci][j] = 0.0f;
                    const int par = parent_idx ? parent_idx[b * parent_stride + (chunk_start - start) + ci] : (ci - 1);
                    const float d = dec_s[ci];
                    if (par < 0) {
                        p_s[ci] = d;
                    } else {
                        p_s[ci] = p_s[par] * d;
                        for (int j = 0; j <= par; ++j) {
                            const float ep = e_s[par][j];
                            if (ep != 0.0f) e_s[ci][j] = ep * d;
                        }
                    }
                    e_s[ci][ci] = 1.0f;
                }
            } else {
                for (int ci = 0; ci < chunk_len; ++ci) {
                    const float d = dec_s[ci];
                    p_s[ci] = (ci == 0) ? d : (p_s[ci - 1] * d);
                    for (int j = 0; j < ci; ++j) e_s[ci][j] = e_s[ci - 1][j] * d;
                    e_s[ci][ci] = 1.0f;
                    for (int j = ci + 1; j < chunk_len; ++j) e_s[ci][j] = 0.0f;
                }
            }
            if constexpr (!WRITE_DST) {
                if (ring_h > 0 && chunk_start == start) {
                    ring_e_s[ring_h - 1] = 1.0f;
                    for (int j = ring_h - 2; j >= 0; --j) {
                        ring_e_s[j] = ring_e_s[j + 1] * ring_dec_s[j + 1];
                    }
                    p_ring_s = ring_e_s[0] * ring_dec_s[0];
                } else {
                    p_ring_s = 1.0f;
                }
            }
        }

        // Phase 1b (all 4 warps in parallel): Pairwise 128-dim Gram dots `<k_ci, k_j>` & `<q_ci, k_j>`.
        const int n_pairs = (chunk_len * (chunk_len + 1)) >> 1;
        for (int pid = warp; pid < n_pairs; pid += warps) {
            int ci = 0;
            int rem = pid;
            while (rem > ci) {
                rem -= (ci + 1);
                ++ci;
            }
            const int j = rem;
            float s_kk = 0.0f, s_qk = 0.0f;
            #pragma unroll
            for (int d = lane; d < 128; d += WARP) {
                const float kj = k_s[j][d];
                s_kk = fmaf(k_s[ci][d], kj, s_kk);
                s_qk = fmaf(q_s[ci][d], kj, s_qk);
            }
            s_kk = warp_sum(s_kk);
            s_qk = warp_sum(s_qk);
            if (lane == 0) {
                kk_s[ci][j] = s_kk;
                qk_s[ci][j] = s_qk;
            }
        }

        // Phase 1c (all 4 warps): Parallel pass over `S_0` computing `S_0^T k_ci` & `S_0^T q_ci`.
        // Indexed strictly by compile-time `ci` in bounded register sets so `ak`/`aq` stay pure
        // scalar registers with 0 B local stack frame and 0 B spills on sm_120a.
        if constexpr (WRITE_DST) {
            // `s[32]` is already register-resident: two 4-token sub-passes keep live accumulators
            // at 8 regs (zero extra global reads) and skip the upper half whenever `chunk_len <= 4`.
            float ak0 = 0.0f, ak1 = 0.0f, ak2 = 0.0f, ak3 = 0.0f;
            float aq0 = 0.0f, aq1 = 0.0f, aq2 = 0.0f, aq3 = 0.0f;
            #pragma unroll
            for (int i = 0; i < rows; ++i) {
                const int row = warp + i * warps;
                const float sv = s[i];
                ak0 = fmaf(sv, k_s[0][row], ak0);
                aq0 = fmaf(sv, q_s[0][row], aq0);
                ak1 = fmaf(sv, k_s[1][row], ak1);
                aq1 = fmaf(sv, q_s[1][row], aq1);
                ak2 = fmaf(sv, k_s[2][row], ak2);
                aq2 = fmaf(sv, q_s[2][row], aq2);
                ak3 = fmaf(sv, k_s[3][row], ak3);
                aq3 = fmaf(sv, q_s[3][row], aq3);
            }
            ak_red[0][warp][lane] = ak0; aq_red[0][warp][lane] = aq0;
            ak_red[1][warp][lane] = ak1; aq_red[1][warp][lane] = aq1;
            ak_red[2][warp][lane] = ak2; aq_red[2][warp][lane] = aq2;
            ak_red[3][warp][lane] = ak3; aq_red[3][warp][lane] = aq3;
            if (chunk_len > 4) {
                float ak4 = 0.0f, ak5 = 0.0f, ak6 = 0.0f, ak7 = 0.0f;
                float aq4 = 0.0f, aq5 = 0.0f, aq6 = 0.0f, aq7 = 0.0f;
                #pragma unroll
                for (int i = 0; i < rows; ++i) {
                    const int row = warp + i * warps;
                    const float sv = s[i];
                    ak4 = fmaf(sv, k_s[4][row], ak4);
                    aq4 = fmaf(sv, q_s[4][row], aq4);
                    ak5 = fmaf(sv, k_s[5][row], ak5);
                    aq5 = fmaf(sv, q_s[5][row], aq5);
                    ak6 = fmaf(sv, k_s[6][row], ak6);
                    aq6 = fmaf(sv, q_s[6][row], aq6);
                    ak7 = fmaf(sv, k_s[7][row], ak7);
                    aq7 = fmaf(sv, q_s[7][row], aq7);
                }
                ak_red[4][warp][lane] = ak4; aq_red[4][warp][lane] = aq4;
                ak_red[5][warp][lane] = ak5; aq_red[5][warp][lane] = aq5;
                ak_red[6][warp][lane] = ak6; aq_red[6][warp][lane] = aq6;
                ak_red[7][warp][lane] = ak7; aq_red[7][warp][lane] = aq7;
            }
        } else {
            // Single global read pass over `src_state`; `#pragma unroll 2` bounds LDG hoisting so
            // `!WRITE_DST` stays strictly spill-free under `__launch_bounds__(128, 4)`.
            float ak[kChunkT];
            float aq[kChunkT];
            #pragma unroll
            for (int ci = 0; ci < kChunkT; ++ci) {
                ak[ci] = 0.0f;
                aq[ci] = 0.0f;
            }
            #pragma unroll 2
            for (int i = 0; i < rows; ++i) {
                const int row = warp + i * warps;
                const float sv = src_state[row * 128 + col];
                #pragma unroll
                for (int ci = 0; ci < kChunkT; ++ci) {
                    ak[ci] = fmaf(sv, k_s[ci][row], ak[ci]);
                    aq[ci] = fmaf(sv, q_s[ci][row], aq[ci]);
                }
            }
            #pragma unroll
            for (int ci = 0; ci < kChunkT; ++ci) {
                ak_red[ci][warp][lane] = ak[ci];
                aq_red[ci][warp][lane] = aq[ci];
            }
        }
        __syncthreads();

        if (warp == 0) {
            float pr = 1.0f;
            if constexpr (!WRITE_DST) {
                if (ring_h > 0 && chunk_start == start) pr = p_ring_s;
            }
            for (int ci = 0; ci < chunk_len; ++ci) {
                ak_red[ci][0][lane] = pr * (ak_red[ci][0][lane] + ak_red[ci][1][lane] + ak_red[ci][2][lane] + ak_red[ci][3][lane]);
                aq_red[ci][0][lane] = pr * (aq_red[ci][0][lane] + aq_red[ci][1][lane] + aq_red[ci][2][lane] + aq_red[ci][3][lane]);
            }
        }

        // Optional Phase 1d (ReplaySSM `!WRITE_DST && ring_h > 0`): fold L2-resident committed
        // historical rank-1 updates `0..ring_h-1` into `(S_0*^T k_ci, S_0*^T q_ci)`.
        if constexpr (!WRITE_DST) {
            if (ring_h > 0 && chunk_start == start) {
                for (int j = 0; j < ring_h; ++j) {
                    const float* r1 = rank1 + ((size_t(slot) * prefix_count + size_t(j)) * Hv + h) * 260u;
                    ring_k_s[tid] = r1[tid];
                    if (warp == 0) ring_u_s[lane] = r1[128 + col];
                    __syncthreads();
                    for (int ci = warp; ci < chunk_len; ci += warps) {
                        float dk_v = 0.0f, dq_v = 0.0f;
                        #pragma unroll
                        for (int d = lane; d < 128; d += WARP) {
                            const float rk = ring_k_s[d];
                            dk_v = fmaf(k_s[ci][d], rk, dk_v);
                            dq_v = fmaf(q_s[ci][d], rk, dq_v);
                        }
                        dk_v = warp_sum(dk_v);
                        dq_v = warp_sum(dq_v);
                        if (lane == 0) {
                            ring_dot_k[ci] = dk_v;
                            ring_dot_q[ci] = dq_v;
                        }
                    }
                    __syncthreads();
                    if (warp == 0) {
                        const float ej = ring_e_s[j];
                        const float uj = ring_u_s[lane];
                        for (int ci = 0; ci < chunk_len; ++ci) {
                            ak_red[ci][0][lane] = fmaf(ej * ring_dot_k[ci], uj, ak_red[ci][0][lane]);
                            aq_red[ci][0][lane] = fmaf(ej * ring_dot_q[ci], uj, aq_red[ci][0][lane]);
                        }
                    }
                    if (j + 1 < ring_h) __syncthreads();
                }
            }
        }

        // Phase 2 (warp == 0, 0 barriers): Exact `chunk_len x chunk_len` unit lower-triangular
        // WY forward substitution `(I + L) U = R` and output emission `O` directly via bank-conflict-free smem.
        if (warp == 0) {
            for (int ci = 0; ci < chunk_len; ++ci) {
                const float bet = bet_s[ci];
                float rhs = bet * (v_s[ci][lane] - p_s[ci] * ak_red[ci][0][lane]);
                for (int j = 0; j < ci; ++j) {
                    const float eij = e_s[ci][j];
                    if (eij != 0.0f) {
                        rhs = fmaf(-(bet * eij * kk_s[ci][j]), u_s[j][lane], rhs);
                    }
                }
                u_s[ci][lane] = rhs;

                float o_val = p_s[ci] * aq_red[ci][0][lane];
                for (int j = 0; j <= ci; ++j) {
                    const float eij = e_s[ci][j];
                    if (eij != 0.0f) {
                        const float uj = (j == ci) ? rhs : u_s[j][lane];
                        o_val = fmaf(eij * qk_s[ci][j], uj, o_val);
                    }
                }
                const size_t gh = size_t(chunk_start + ci) * Hv + h;
                out[gh * 128 + col] = o_val;
            }
        }
        __syncthreads();

        // Phase 3: Write compact rank-1 tuples `(k_t, u_t, dec_t)` for rollback/ring commit.
        if (rank1 != nullptr) {
            #pragma unroll 1
            for (int ci = 0; ci < chunk_len; ++ci) {
                const int t = chunk_start + ci;
                if constexpr (WRITE_DST) {
                    if (t + 1 < end && (t - start) < prefix_count) {
                        float* r1 = rank1 + ((size_t(slot) * prefix_count + size_t(t - start)) * Hv + h) * 260u;
                        if (vc == 0) {
                            r1[tid] = k_s[ci][tid];
                            if (tid == 0) r1[256] = dec_s[ci];
                        }
                        if (warp == 0) r1[128 + col] = u_s[ci][lane];
                    }
                } else {
                    const int dst_step = ring_h + (t - start);
                    if (dst_step < prefix_count) {
                        float* r1 = rank1 + ((size_t(slot) * prefix_count + size_t(dst_step)) * Hv + h) * 260u;
                        if (vc == 0) {
                            r1[tid] = k_s[ci][tid];
                            if (tid == 0) r1[256] = dec_s[ci];
                        }
                        if (warp == 0) r1[128 + col] = u_s[ci][lane];
                    }
                }
            }
        }

        // Phase 4: Fused single-pass final state update (skipped completely when `!WRITE_DST`).
        // Pre-scale `u_s[j][lane]` by `e_s[last][j]` in-place (Phase 3 already wrote raw `u_s`),
        // then iterate `j` outside `s[i]` so the compiler never hoists 32 nested runtime loops.
        if constexpr (WRITE_DST) {
            const int last = chunk_len - 1;
            const float pl = p_s[last];
            if (warp == 0) {
                for (int j = 0; j < chunk_len; ++j) {
                    u_s[j][lane] *= e_s[last][j];
                }
            }
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < rows; ++i) s[i] *= pl;
            #pragma unroll 1
            for (int j = 0; j < chunk_len; ++j) {
                const float eu = u_s[j][lane];
                #pragma unroll
                for (int i = 0; i < rows; ++i) {
                    s[i] = fmaf(k_s[j][warp + i * warps], eu, s[i]);
                }
            }
            if (chunk_end < end) {
                __syncthreads();
            } else {
                zf_pdl_trigger();
                #pragma unroll
                for (int i = 0; i < rows; ++i) {
                    dst_state[(warp + i * warps) * 128 + col] = s[i];
                }
            }
        } else {
            if (chunk_end == end) {
                zf_pdl_trigger();
            } else {
                __syncthreads();
            }
        }
    }
}

int zf_gdn_treewy_verify128(const float* qkv, const float* g, const float* beta, float* ssm_state_pool,
                            const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int Hk, int Hv,
                            float* out, float* prefixes_s0, float* rank1, int prefix_count,
                            const int32_t* buf_sel, const int32_t* parent_idx, int parent_stride,
                            const int32_t* ring_len_dev, int write_dst, cudaStream_t stream) {
    if (!B || !Hv) return 0;
    const dim3 grid(Hv, 4, B);
    if (write_dst) {
        if (parent_idx != nullptr) {
            zf_launch_pdl(grid, 128, 0, stream, (gdn_treewy_verify128_splitv4<true, true>),
                qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, out, prefixes_s0,
                rank1, prefix_count, buf_sel, parent_idx, parent_stride, ring_len_dev);
        } else {
            zf_launch_pdl(grid, 128, 0, stream, (gdn_treewy_verify128_splitv4<true, false>),
                qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, out, prefixes_s0,
                rank1, prefix_count, buf_sel, parent_idx, parent_stride, ring_len_dev);
        }
    } else {
        if (parent_idx != nullptr) {
            zf_launch_pdl(grid, 128, 0, stream, (gdn_treewy_verify128_splitv4<false, true>),
                qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, out, prefixes_s0,
                rank1, prefix_count, buf_sel, parent_idx, parent_stride, ring_len_dev);
        } else {
            zf_launch_pdl(grid, 128, 0, stream, (gdn_treewy_verify128_splitv4<false, false>),
                qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, out, prefixes_s0,
                rank1, prefix_count, buf_sel, parent_idx, parent_stride, ring_len_dev);
        }
    }
    return cudaGetLastError();
}

int zf_gdn_recurrent_rank1(const float* qkv, const float* g, const float* beta, float* ssm_state_pool, const int32_t* slot_ids,
                           const int32_t* cu_seqlens, int B, int Hk, int Hv, float* out,
                           float* prefixes_s0, float* rank1, int prefix_count, const int32_t* buf_sel, cudaStream_t stream) {
    if (!B || !Hv) return 0;
    if (B <= 4 && g_gdn_splitv4.load(std::memory_order_relaxed) != 0) {
        if (g_gdn_treewy.load(std::memory_order_relaxed) == 1) {
            zf_launch_pdl(dim3(Hv, 4, B), 128, 0, stream, (gdn_treewy_verify128_splitv4<true, false>),
                qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, out, prefixes_s0,
                rank1, prefix_count, buf_sel, nullptr, 0, nullptr);
        } else if (g_gdn_verify_chunk.load(std::memory_order_relaxed) != 0) {
            zf_launch_pdl(dim3(Hv, 4, B), 128, 0, stream, gdn_recurrent128_rank1_splitv4_chunk8,
                qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, out, prefixes_s0, rank1, prefix_count, buf_sel);
        } else {
            zf_launch_pdl(dim3(Hv, 4, B), 128, 0, stream, gdn_recurrent128_rank1_splitv4,
                qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, out, prefixes_s0, rank1, prefix_count, buf_sel);
        }
    } else {
        zf_launch_pdl(dim3(Hv, B), GDN_T256, 0, stream, gdn_recurrent128_rank1,
            qkv, g, beta, ssm_state_pool, slot_ids, cu_seqlens, Hk, Hv, out, prefixes_s0, rank1, prefix_count, buf_sel);
    }
    return cudaGetLastError();
}

// Mission #52: Read-only LoopRes-v2 `preview_p1` Pass r>=2 GDN recurrence (dk == dv == 128, splitv4).
// Loads Pass 1's pre-batch state S^(1)_{base-1} once into registers, computes Pass r's output for
// each token t without mutating S^(1), and advances S^(1)_{t-1} -> S^(1)_t in registers via Pass 1's
// `p1_rank1` log in exact IEEE-754 order (`fmaf(delta_p1, k_p1, s * dec_p1)`). Zero state writes.
static __global__ void __launch_bounds__(128, 4) gdn_recurrent128_preview_p1_splitv4(
    const float* __restrict__ qkv, const float* __restrict__ g, const float* __restrict__ beta,
    const float* __restrict__ p1_s0_pool, const float* __restrict__ p1_alt_pool, const int32_t* __restrict__ buf_sel,
    const float* __restrict__ p1_rank1, int prefix_count,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ cu,
    int Hk, int Hv, float* __restrict__ out) {
    constexpr int warps = 4, rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.x, vc = blockIdx.y, b = blockIdx.z;
    const int start = cu[b], end = cu[b + 1];
    if (start == end) {
        zf_pdl_wait();
        zf_pdl_trigger();
        return;
    }
    const int col = vc * 32 + lane;
    const int hk = h / (Hv / Hk), qk = Hk * 128, C = 2 * qk + Hv * 128;
    const int slot = slots[b];
    const size_t off = (size_t(slot) * size_t(Hv) + size_t(h)) * 128u * 128u;
    const int sel = (buf_sel != nullptr) ? buf_sel[slot] : 0;
    const float* src_state = ((sel && p1_alt_pool != nullptr) ? p1_alt_pool : p1_s0_pool) + off;

    float s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        s[i] = src_state[(warp + i * warps) * 128 + col];
    }
    zf_pdl_wait();

    __shared__ float q_s[128];
    __shared__ float k_s[128];
    __shared__ float v_s[WARP];
    __shared__ float dec_s;
    __shared__ float bet_s;
    __shared__ float qk_warp[4];
    __shared__ float partial_k[warps][WARP];
    __shared__ float partial_q[warps][WARP];

    for (int t = start; t < end; ++t) {
        const float* x = qkv + size_t(t) * C + hk * 128;
        const float qv = x[tid];
        const float kv_in = x[qk + tid];
        q_s[tid] = qv;
        k_s[tid] = kv_in;
        const float qk_p = warp_sum(qv * kv_in);
        if (lane == 0) qk_warp[warp] = qk_p;
        if (warp == 0) {
            v_s[lane] = qkv[size_t(t) * C + 2 * qk + h * 128 + col];
        }
        const size_t gh = size_t(t) * Hv + h;
        if (tid == 0) {
            dec_s = expf(g[gh]);
            bet_s = beta[gh];
        }
        __syncthreads();

        const float dec = dec_s;
        const float bet = bet_s;
        const float qk_dot = qk_warp[0] + qk_warp[1] + qk_warp[2] + qk_warp[3];
        float kv = 0.0f;
        float qs = 0.0f;
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            const float sd = s[i] * dec;
            kv = fmaf(sd, k_s[row], kv);
            qs = fmaf(sd, q_s[row], qs);
        }
        partial_k[warp][lane] = kv;
        partial_q[warp][lane] = qs;
        __syncthreads();

        const float dot = partial_k[0][lane] + partial_k[1][lane] + partial_k[2][lane] + partial_k[3][lane];
        const float delta = (v_s[lane] - dot) * bet;
        if (warp == 0) {
            const float dot_q = partial_q[0][lane] + partial_q[1][lane] + partial_q[2][lane] + partial_q[3][lane];
            out[gh * 128 + col] = fmaf(delta, qk_dot, dot_q);
        }

        if (t + 1 < end && p1_rank1 != nullptr && (t - start) < prefix_count) {
            __syncthreads();
            const float* r1 = p1_rank1 + ((size_t(slot) * size_t(prefix_count) + size_t(t - start)) * size_t(Hv) + size_t(h)) * 260u;
            k_s[tid] = r1[tid];
            if (warp == 0) {
                v_s[lane] = r1[128 + col];
                if (lane == 0) dec_s = r1[256];
            }
            __syncthreads();
            const float dec_p1 = dec_s;
            const float delta_p1 = v_s[lane];
            #pragma unroll
            for (int i = 0; i < rows; ++i) {
                const int row = warp + i * warps;
                s[i] = fmaf(delta_p1, k_s[row], s[i] * dec_p1);
            }
            __syncthreads();
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

int zf_gdn_recurrent128_preview_p1(const float* qkv, const float* g, const float* beta,
                                   const float* p1_s0_pool, const float* p1_alt_pool, const int32_t* buf_sel,
                                   const float* p1_rank1, int prefix_count,
                                   const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int Hk, int Hv,
                                   float* out, cudaStream_t stream) {
    if (!B || !Hv) return 0;
    zf_launch_pdl(dim3(Hv, 4, B), 128, 0, stream, gdn_recurrent128_preview_p1_splitv4,
        qkv, g, beta, p1_s0_pool, p1_alt_pool, buf_sel, p1_rank1, prefix_count, slot_ids, cu_seqlens, Hk, Hv, out);
    return cudaGetLastError();
}


int zf_gdn_replay_prefix128(float* ssm_state_pool, float* prefixes_s0, const float* rank1,
                            int slot, int accepted_len, int prefix_count, int Hv, const int32_t* buf_sel, cudaStream_t stream) {
    if (!Hv) return 0;
    gdn_replay_prefix128<<<Hv, GDN_T256, 0, stream>>>(ssm_state_pool, prefixes_s0, rank1, slot, accepted_len, prefix_count, Hv, buf_sel);
    return cudaGetLastError();
}

int zf_gdn_replay_prefix128_batch(float* ssm_state_pool, float* prefixes_s0, const float* rank1,
                                  const int32_t* slots, const int32_t* acc_lens, int count, int prefix_count, int Hv,
                                  const int32_t* buf_sel, cudaStream_t stream) {
    if (!Hv || count <= 0) return 0;
    gdn_replay_prefix128_batch<<<dim3(Hv, count), GDN_T256, 0, stream>>>(
        ssm_state_pool, prefixes_s0, rank1, slots, acc_lens, prefix_count, Hv, buf_sel);
    return cudaGetLastError();
}

// Mission #31: Single-launch multi-layer GDN prefix replay across all `n_layers` (e.g. 30 * 32 = 960 CTAs)
// saturating all 170 Blackwell SMs instead of 30 serialized 32-CTA launches (18.8% SM utilization).
static __global__ void gdn_replay_prefix128_multilayer_kernel(
    const ZfGdnLayerPtrs* __restrict__ layers, int slot, int accepted_len, int prefix_count, int Hv,
    const int32_t* __restrict__ buf_sel) {
    constexpr int warps = GDN_T256 / WARP, rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    const int h = int(blockIdx.x);
    const ZfGdnLayerPtrs lp = layers[blockIdx.y];
    zf_pdl_wait();
    const size_t off = (size_t(slot) * size_t(Hv) + size_t(h)) * 128u * 128u;
    const int sel = buf_sel ? buf_sel[slot] : 0;
    const float4* s0_src = reinterpret_cast<const float4*>((sel ? lp.pool : lp.prefixes_s0) + off);
    float4* dst = reinterpret_cast<float4*>((sel ? lp.prefixes_s0 : lp.pool) + off);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) s[i] = s0_src[(warp + i * warps) * WARP + lane];
    __shared__ float k[128], decay;
    __shared__ float4 delta_s[WARP];
    for (int step = 0; step <= accepted_len; ++step) {
        const float* r1 = lp.rank1 + ((size_t(slot) * size_t(prefix_count) + size_t(step)) * size_t(Hv) + size_t(h)) * 260u;
        if (tid < 128) k[tid] = r1[tid];
        if (warp == 0) {
            delta_s[lane] = reinterpret_cast<const float4*>(r1 + 128)[lane];
            if (lane == 0) decay = r1[256];
        }
        __syncthreads();
        const float d = decay;
        const float4 del = delta_s[lane];
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            s[i] = fma4(del, k[row], scale4(s[i], d));
        }
        if (step < accepted_len) __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < rows; ++i) dst[(warp + i * warps) * WARP + lane] = s[i];
    __syncthreads();
    zf_pdl_trigger();
}

// Mission #42: 1-barrier Compact-WY multi-layer replay / ReplaySSM ring flush (`1 <= count <= 16`).
// Folds `count` committed rank-1 updates `(k_j, u_j, d_j)` into `S_0` via:
//   S_final = p_tot * S_0 + sum_{j=0}^{count-1} (e_j * k_j) u_j^T
// Streams one `float4` row at a time (~36 regs/thread, 0 B spills, 1 barrier vs `count` barriers).
// `IN_PLACE == false`: ping-pong rollback (after host flipped `buf_sel`: `s0_src = 1-sel`, `dst = sel`).
// `IN_PLACE == true`: ReplaySSM flush (no flip: `s0_src = dst = sel`).
template <bool IN_PLACE>
static __global__ void __launch_bounds__(GDN_T256, 2) gdn_replay_wy128_multilayer_kernel(
    const ZfGdnLayerPtrs* __restrict__ layers, int slot, int count, int prefix_count, int Hv,
    const int32_t* __restrict__ buf_sel) {
    constexpr int warps = GDN_T256 / WARP, rows = 128 / warps;
    constexpr int kMaxCount = 16;
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    const int h = int(blockIdx.x);
    const ZfGdnLayerPtrs lp = layers[blockIdx.y];
    zf_pdl_wait();

    __shared__ float k_s[kMaxCount][128];
    __shared__ float4 u_s[kMaxCount][WARP];
    __shared__ float dec_s[kMaxCount];
    __shared__ float e_s[kMaxCount];
    __shared__ float p_tot_s;

    for (int j = 0; j < count; ++j) {
        const float* r1 = lp.rank1 + ((size_t(slot) * size_t(prefix_count) + size_t(j)) * size_t(Hv) + size_t(h)) * 260u;
        if (tid < 128) k_s[j][tid] = r1[tid];
        if (warp == 0) {
            u_s[j][lane] = reinterpret_cast<const float4*>(r1 + 128)[lane];
            if (lane == 0) dec_s[j] = r1[256];
        }
    }
    __syncthreads();

    if (tid == 0) {
        e_s[count - 1] = 1.0f;
        for (int j = count - 2; j >= 0; --j) {
            e_s[j] = e_s[j + 1] * dec_s[j + 1];
        }
        p_tot_s = e_s[0] * dec_s[0];
    }
    __syncthreads();

    const size_t off = (size_t(slot) * size_t(Hv) + size_t(h)) * 128u * 128u;
    const int sel = buf_sel ? buf_sel[slot] : 0;
    const float4* s0_src = reinterpret_cast<const float4*>(
        (IN_PLACE ? (sel ? lp.prefixes_s0 : lp.pool) : (sel ? lp.pool : lp.prefixes_s0)) + off);
    float4* dst = reinterpret_cast<float4*>((sel ? lp.prefixes_s0 : lp.pool) + off);
    const float p_tot = p_tot_s;

    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        const int row = warp + i * warps;
        const int idx = row * WARP + lane;
        float4 acc = scale4(s0_src[idx], p_tot);
        for (int j = 0; j < count; ++j) {
            acc = fma4(u_s[j][lane], e_s[j] * k_s[j][row], acc);
        }
        dst[idx] = acc;
    }
    __syncthreads();
    zf_pdl_trigger();
}

static __device__ __forceinline__ void copy_bytes_block(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t nbytes) {
    const int tid = int(threadIdx.x);
    const int bdim = int(blockDim.x);
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        const size_t n16 = nbytes >> 4;
        uint4* d16 = reinterpret_cast<uint4*>(dst);
        const uint4* s16 = reinterpret_cast<const uint4*>(src);
        for (size_t i = size_t(tid); i < n16; i += size_t(bdim)) d16[i] = s16[i];
        for (size_t i = (n16 << 4) + size_t(tid); i < nbytes; i += size_t(bdim)) dst[i] = src[i];
    } else if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u) {
        const size_t n4 = nbytes >> 2;
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        for (size_t i = size_t(tid); i < n4; i += size_t(bdim)) d4[i] = s4[i];
        for (size_t i = (n4 << 2) + size_t(tid); i < nbytes; i += size_t(bdim)) dst[i] = src[i];
    } else {
        for (size_t i = size_t(tid); i < nbytes; i += size_t(bdim)) dst[i] = src[i];
    }
}

// Mission #31: Single-launch coalesced restore of all recurrent prefix tail regions (`gdn_conv`,
// `ple_conv`, `idx_tail`, `sealkv_tail`), replacing 51 per-region D2D memcpy graph nodes.
static __global__ void copy_prefix_regions_kernel(
    const ZfPrefixCopyDesc* __restrict__ descs, int slot, int accepted_len, int sd) {
    zf_pdl_wait();
    const ZfPrefixCopyDesc d = descs[blockIdx.x];
    const size_t stride = size_t(d.stride);
    uint8_t* dst = d.dst_base + size_t(slot) * stride;
    const uint8_t* src = d.src_base + (size_t(slot) * size_t(sd) + size_t(accepted_len)) * stride;
    copy_bytes_block(dst, src, stride);
    __syncthreads();
    zf_pdl_trigger();
}

// Mission #31: Single-launch coalesced D2D copy over arbitrary cache-undo spans, eliminating
// `cudaMemcpyBatchAsync` driver stalls in `capture_cache_undo` / `rollback_cache_undo` (`commit_ms`).
static __global__ void copy_spans_batch_kernel(const ZfSpanCopy* __restrict__ spans) {
    zf_pdl_wait();
    const ZfSpanCopy sp = spans[blockIdx.x];
    copy_bytes_block(static_cast<uint8_t*>(sp.dst), static_cast<const uint8_t*>(sp.src), size_t(sp.bytes));
    __syncthreads();
    zf_pdl_trigger();
}

int zf_gdn_replay_prefix128_multilayer(const ZfGdnLayerPtrs* layers, int n_layers,
                                       int slot, int accepted_len, int prefix_count, int Hv,
                                       const int32_t* buf_sel, cudaStream_t stream) {
    if (!Hv || n_layers <= 0) return 0;
    const int count = accepted_len + 1;
    if (g_gdn_treewy.load(std::memory_order_relaxed) != 0 && count >= 1 && count <= 16) {
        zf_launch_pdl(dim3(unsigned(Hv), unsigned(n_layers)), GDN_T256, 0, stream,
            (gdn_replay_wy128_multilayer_kernel<false>), layers, slot, count, prefix_count, Hv, buf_sel);
    } else {
        zf_launch_pdl(dim3(unsigned(Hv), unsigned(n_layers)), GDN_T256, 0, stream,
            gdn_replay_prefix128_multilayer_kernel, layers, slot, accepted_len, prefix_count, Hv, buf_sel);
    }
    return cudaGetLastError();
}

int zf_gdn_replay_ssm_flush128_multilayer(const ZfGdnLayerPtrs* layers, int n_layers,
                                          int slot, int ring_len, int ring_cap, int Hv,
                                          const int32_t* buf_sel, cudaStream_t stream) {
    if (!Hv || n_layers <= 0 || ring_len <= 0) return 0;
    const int count = (ring_len > 16) ? 16 : ring_len;
    zf_launch_pdl(dim3(unsigned(Hv), unsigned(n_layers)), GDN_T256, 0, stream,
        (gdn_replay_wy128_multilayer_kernel<true>), layers, slot, count, ring_cap, Hv, buf_sel);
    return cudaGetLastError();
}

int zf_copy_prefix_regions(const ZfPrefixCopyDesc* descs, int n_regions,
                           int slot, int accepted_len, int sd, cudaStream_t stream) {
    if (n_regions <= 0) return 0;
    zf_launch_pdl(unsigned(n_regions), GDN_T256, 0, stream,
        copy_prefix_regions_kernel, descs, slot, accepted_len, sd);
    return cudaGetLastError();
}

int zf_copy_spans_batch(const ZfSpanCopy* spans, int n_spans, cudaStream_t stream) {
    if (n_spans <= 0) return 0;
    zf_launch_pdl(unsigned(n_spans), GDN_T256, 0, stream,
        copy_spans_batch_kernel, spans);
    return cudaGetLastError();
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
                                 float* alt_pool, const int32_t* buf_sel,
                                 const int32_t* slots, const int32_t* cu, int Hk, int Hv, float* out) {
    const int tid = threadIdx.x, lane = tid % WARP, warp = tid / WARP;
    constexpr int warps = THREADS / WARP;
    const int h = blockIdx.x, b = blockIdx.y, v0 = blockIdx.z * TILE;
    const int start = cu[b], end = cu[b + 1];
    if (start == end) return;
    const int hk = h / (Hv / Hk), qk = Hk * DIM, C = 2 * qk + Hv * DIM;
    const int slot = slots[b];
    float* base_pool = (buf_sel && buf_sel[slot]) ? alt_pool : pool;
    float* state = base_pool + (size_t(slot) * Hv + h) * DIM * DIM + v0;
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

int zf_gdn_chunk_prefill(const float* qkv, const float* g, const float* beta, float* ssm_state_pool,
                         float* alt_pool, const int32_t* buf_sel,
                         const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int Hk, int Hv, int dk, int dv,
                         float* out, cudaStream_t stream) {
    if (!B || !Hv) return 0;
    if (dk != DIM || dv != DIM) return cudaErrorInvalidValue;
    gdn_chunk<<<dim3(Hv, B, DIM / TILE), THREADS, 0, stream>>>(
        qkv, g, beta, ssm_state_pool, alt_pool, buf_sel, slot_ids, cu_seqlens, Hk, Hv, out);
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

static __global__ void gated_norm128(float4* o, const float4* z, int ldz, const float4* w, int T, int Hv, float eps,
                                     uint2* out_bf16) {
    const size_t row = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / WARP;
    const int lane = threadIdx.x % WARP;
    const bool active = row < size_t(T) * Hv;
    const float4 gamma = active ? w[lane] : make_float4(0, 0, 0, 0);
    const float4 gate = active ? z[(row / Hv) * ldz + (row % Hv) * WARP + lane] : make_float4(0, 0, 0, 0);
    zf_pdl_wait();
    if (active) {
        float4* dst = o + row * WARP + lane;
        const float4 x = *dst;
        float sum = fmaf(x.x, x.x, 0.0f);
        sum = fmaf(x.y, x.y, sum);
        sum = fmaf(x.z, x.z, sum);
        sum = fmaf(x.w, x.w, sum);
        const float inv = rsqrtf(warp_sum(sum) / 128.0f + eps);
        const float4 y = make_float4(x.x * inv * gamma.x * sigmoid(gate.x),
                                     x.y * inv * gamma.y * sigmoid(gate.y),
                                     x.z * inv * gamma.z * sigmoid(gate.z),
                                     x.w * inv * gamma.w * sigmoid(gate.w));
        *dst = y;
        if (out_bf16) {
            __nv_bfloat162 lo = __floats2bfloat162_rn(y.x, y.y);
            __nv_bfloat162 hi = __floats2bfloat162_rn(y.z, y.w);
            out_bf16[row * WARP + lane] = uint2{
                *reinterpret_cast<const uint32_t*>(&lo),
                *reinterpret_cast<const uint32_t*>(&hi)};
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

int zf_gdn_gated_rmsnorm(float* o, const float* z, int ldz, const float* w, int T, int Hv, int dv, float eps,
                         uint16_t* out_bf16, cudaStream_t stream) {
    if (!T || !Hv || !dv) return 0;
    constexpr int warps = THREADS / WARP;
    if (dv == 128 && ldz % 4 == 0 && aligned4(o) && aligned4(z) && aligned4(w) &&
        (!out_bf16 || ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0))) {
        zf_launch_pdl((size_t(T) * Hv + warps - 1) / warps, THREADS, 0, stream, gated_norm128,
            reinterpret_cast<float4*>(o), reinterpret_cast<const float4*>(z), ldz / 4,
            reinterpret_cast<const float4*>(w), T, Hv, eps, reinterpret_cast<uint2*>(out_bf16));
        return cudaGetLastError();
    }
    gated_norm<<<(size_t(T) * Hv + warps - 1) / warps, THREADS, 0, stream>>>(o, z, ldz, w, T, Hv, dv, eps);
    if (out_bf16) {
        return zf_f32_to_bf16(o, Hv * dv, T, Hv * dv, out_bf16, Hv * dv, stream);
    }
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
            reinterpret_cast<const float4*>(gated), reinterpret_cast<float4*>(res), nullptr, 0);
        return cudaGetLastError();
    }
    causal_conv<true><<<dim3((HD + THREADS - 1) / THREADS, B), THREADS, 0, stream>>>(
        normed, HD, w, conv_k, dilation, state_pool, slot_ids, cu_seqlens, HD, gated, res);
    return cudaGetLastError();
}
