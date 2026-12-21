#include "zinfer_kernels.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>

namespace {
constexpr int Threads = 256;
constexpr int Warps = Threads / 32;

static __device__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static __device__ float silu(float x) { return x * sigmoid(x); }
static __device__ float dsilu(float x) {
    const float s = sigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}
static __device__ float clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

// Four contiguous channels per thread on aligned model rows. Keep a scalar
// instantiation for arbitrary ABI dimensions, strides and pointer offsets.
template<int N> struct Pack { float v[N]; };
template<int N> static __device__ __forceinline__ Pack<N> load(const float* x) {
    if constexpr (N == 4) {
        const float4 v = *reinterpret_cast<const float4*>(x);
        return {{v.x, v.y, v.z, v.w}};
    } else {
        return {{*x}};
    }
}
template<int N> static __device__ __forceinline__ void store(float* x, Pack<N> p) {
    if constexpr (N == 4) {
        *reinterpret_cast<float4*>(x) = make_float4(p.v[0], p.v[1], p.v[2], p.v[3]);
    } else {
        *x = p.v[0];
    }
}
template<typename... Ptrs> static bool vector_ok(int64_t n, Ptrs... ptrs) {
    return n % 4 == 0 && ((reinterpret_cast<uintptr_t>(ptrs) % 16 == 0) && ...);
}
template<int N> static __device__ __forceinline__ float dot_part(const float* a, const float* b, int n,
                                                               int lane, int stride) {
    float s = 0.0f;
    for (int i = N * lane; i < n; i += N * stride) {
        const auto av = load<N>(a + i), bv = load<N>(b + i);
        #pragma unroll
        for (int j = 0; j < N; ++j) s += av.v[j] * bv.v[j];
    }
    return s;
}
static __device__ float warp_sum(float x) {
    for (int off = 16; off; off >>= 1) x += __shfl_down_sync(0xffffffff, x, off);
    return x;
}
template<bool Max = false>
static __device__ float reduce(float x) {
    __shared__ float partial[Warps];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int off = 16; off; off >>= 1) {
        const float y = __shfl_down_sync(0xffffffff, x, off);
        x = Max ? fmaxf(x, y) : x + y;
    }
    if (!lane) partial[warp] = x;
    __syncthreads();
    x = partial[0];
    for (int w = 1; w < Warps; ++w) x = Max ? fmaxf(x, partial[w]) : x + partial[w];
    __syncthreads();
    return x;
}
template<int N> static __device__ float dot(const float* a, const float* b, int n) {
    return reduce(dot_part<N>(a, b, n, threadIdx.x, Threads));
}
static __device__ void softmax(float* vals, int n) {
    float mx = -CUDART_INF_F;
    for (int i = threadIdx.x; i < n; i += Threads) mx = fmaxf(mx, vals[i]);
    mx = reduce<true>(mx);
    float den = 0.0f;
    for (int i = threadIdx.x; i < n; i += Threads) {
        const float e = expf(vals[i] - mx);
        vals[i] = e;
        den += e;
    }
    den = reduce(den);
    for (int i = threadIdx.x; i < n; i += Threads) vals[i] /= den;
    __syncthreads();
}
template<int N> static __device__ void ln_stats(const float* x, int n, float& mean, float& invstd) {
    float s = 0.0f;
    for (int i = N * threadIdx.x; i < n; i += N * Threads) {
        const auto v = load<N>(x + i);
        #pragma unroll
        for (int j = 0; j < N; ++j) s += v.v[j];
    }
    mean = reduce(s) / n;
    s = 0.0f;
    for (int i = N * threadIdx.x; i < n; i += N * Threads) {
        const auto v = load<N>(x + i);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const float d = v.v[j] - mean;
            s += d * d;
        }
    }
    invstd = rsqrtf(reduce(s) / n + 1e-5f);
}

template<int N> static __global__ void hc_mean(const float* res, int64_t n, int hc, int D, float* out) {
    const int64_t i = N * ((int64_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float* row = res + (i / D) * hc * D + i % D;
    Pack<N> sum{};
    for (int c = 0; c < hc; ++c) {
        const auto v = load<N>(row + c * D);
        #pragma unroll
        for (int j = 0; j < N; ++j) sum.v[j] += v.v[j];
    }
    #pragma unroll
    for (int j = 0; j < N; ++j) sum.v[j] /= hc;
    store<N>(out + i, sum);
}
template<int N> static __global__ void broadcast_add(float* res, const float* delta, int ld, float scale, int64_t n, int hc, int D) {
    const int64_t i = N * ((int64_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const auto v = load<N>(delta + (i / (hc * D)) * ld + i % D);
    auto r = load<N>(res + i);
    #pragma unroll
    for (int j = 0; j < N; ++j) r.v[j] += scale * v.v[j];
    store<N>(res + i, r);
}
template<int N> static __global__ void sigmoid_scale(const float* x, int64_t n, float s, float* out) {
    const int64_t i = N * ((int64_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    auto v = load<N>(x + i);
    #pragma unroll
    for (int j = 0; j < N; ++j) v.v[j] = sigmoid(s * v.v[j]);
    store<N>(out + i, v);
}
template<int N> static __global__ void square(const float* x, int64_t n, float* out) {
    const int64_t i = N * ((int64_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    auto v = load<N>(x + i);
    #pragma unroll
    for (int j = 0; j < N; ++j) v.v[j] *= v.v[j];
    store<N>(out + i, v);
}
template<int N> static __global__ void rmsnorm_var(const float* x, const float* u, const float* w, float off, int D, float eps, float* out) {
    const size_t base = (size_t)blockIdx.x * D;
    x += base; u += base; out += base;
    // Accumulate both moments in one pass; cross = sum(x^2 u) / (D s2)^2.
    float sum = 0.0f, weighted = 0.0f;
    for (int i = N * threadIdx.x; i < D; i += N * Threads) {
        const auto xv = load<N>(x + i), uv = load<N>(u + i);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const float v2 = xv.v[j] * xv.v[j];
            sum += v2;
            weighted += v2 * uv.v[j];
        }
    }
    const float inv_s2 = 1.0f / (reduce(sum) / D + eps);
    const float inv_ds2 = inv_s2 / D;
    const float cross = reduce(weighted) * inv_ds2 * inv_ds2;
    for (int i = N * threadIdx.x; i < D; i += N * Threads) {
        const auto xv = load<N>(x + i), uv = load<N>(u + i), wv = load<N>(w + i);
        Pack<N> r;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const float v = xv.v[j], a = v * inv_ds2, g = wv.v[j] + off;
            r.v[j] = fmaxf(g * g * inv_s2 * (fmaxf(1.0f - 2.0f * v * a, 0.0f) * uv.v[j] + v * v * cross), 0.0f);
        }
        store<N>(out + i, r);
    }
}
template<int N> static __global__ void swiglu_var(const float* a, const float* ua, const float* b, const float* ub, int64_t n, float* out) {
    const int64_t i = N * ((int64_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const auto av = load<N>(a + i), uav = load<N>(ua + i), bv = load<N>(b + i), ubv = load<N>(ub + i);
    Pack<N> r;
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        const float x = av.v[j], sig = sigmoid(x);
        const float A = sig * (1.0f + x * (1.0f - sig)) * bv.v[j], B = x * sig;
        r.v[j] = fmaxf(A * A * uav.v[j] + B * B * ubv.v[j], 0.0f);
    }
    store<N>(out + i, r);
}
template<int N> static __global__ void var_update(const float* u, const float* umlp, const float* pre, const float* post, int D,
                                                  float scale, float* out, float* tok_u) {
    const size_t base = (size_t)blockIdx.x * D;
    float s = 0.0f;
    for (int d = N * threadIdx.x; d < D; d += N * Threads) {
        const size_t i = base + d;
        const auto uv = load<N>(u + i), prev = load<N>(pre + i), postv = load<N>(post + i);
        const auto mlpv = umlp ? load<N>(umlp + i) : Pack<N>{};
        Pack<N> r;
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const float delta = postv.v[j] - prev.v[j];
            const float val = clamp(0.5f * uv.v[j] + (umlp ? scale * mlpv.v[j] : 0.0f) + 0.1f * delta * delta, 1e-6f, 1e4f);
            r.v[j] = val;
            if (tok_u) s += val;
        }
        store<N>(out + i, r);
    }
    if (tok_u) {
        s = reduce(s);
        if (!threadIdx.x) tok_u[blockIdx.x] = s / D;
    }
}

// Streaming softmax: subtracting the same uncertainty mean (or a scalar bias) from every logit
// cancels in the softmax. No sequence-length-dependent scratch is needed.
template<int N> static __device__ void attention_pool(const float* h, const float* tok_u, const float* q, int begin, int end, int D,
                                                       float scale, float* pool) {
    if (end - begin == 1) {
        for (int d = N * threadIdx.x; d < D; d += N * Threads) store<N>(pool + d, load<N>(h + (size_t)begin * D + d));
        __syncthreads();
        return;
    }
    for (int d = N * threadIdx.x; d < D; d += N * Threads) store<N>(pool + d, Pack<N>{});
    __syncthreads();
    float max_logit = -CUDART_INF_F, den = 0.0f;
    for (int t = begin; t < end; ++t) {
        const float* row = h + (size_t)t * D;
        const float score = scale * dot<N>(q, row, D) + (tok_u ? 0.25f * log1pf(clamp(tok_u[t], 0.0f, 100.0f)) : 0.0f);
        const float mx = fmaxf(max_logit, score);
        const float a = expf(max_logit - mx), b = expf(score - mx);
        for (int d = N * threadIdx.x; d < D; d += N * Threads) {
            auto p = load<N>(pool + d);
            const auto v = load<N>(row + d);
            #pragma unroll
            for (int j = 0; j < N; ++j) p.v[j] = a * p.v[j] + b * v.v[j];
            store<N>(pool + d, p);
        }
        den = a * den + b;
        max_logit = mx;
    }
    if (begin < end) {
        for (int d = N * threadIdx.x; d < D; d += N * Threads) {
            auto p = load<N>(pool + d);
            #pragma unroll
            for (int j = 0; j < N; ++j) p.v[j] /= den;
            store<N>(pool + d, p);
        }
    }
    __syncthreads();
}
template<int N> static __global__ void slot_attn(const float* h, const float* tok_u, const float* q, const int32_t* cu, int M, int D,
                                               float* ctx) {
    extern __shared__ __align__(16) float pool[];
    const int b = blockIdx.x, m = blockIdx.y;
    attention_pool<N>(h, tok_u, q + (size_t)m * D, cu[b], cu[b + 1], D, rsqrtf((float)D), pool);
    float* out = ctx + ((size_t)b * M + m) * D;
    for (int d = N * threadIdx.x; d < D; d += N * Threads) store<N>(out + d, load<N>(pool + d));
}
static __device__ void slot_probs(const float* logits, float* p, int M, int C) {
    for (int m = threadIdx.x; m < M; m += Threads) {
        const float* l = logits + m * C;
        float* pp = p + m * C;
        float mx = -CUDART_INF_F;
        for (int c = 0; c < C; ++c) mx = fmaxf(mx, l[c]);
        float den = 0.0f;
        for (int c = 0; c < C; ++c) {
            pp[c] = expf(l[c] - mx);
            den += pp[c];
        }
        for (int c = 0; c < C; ++c) pp[c] /= den;
    }
    __syncthreads();
}

// At the 16x8 Hua geometry, distribute the two D-wide projections over
// slots. The first C locations of each output slot are dead until the
// reconstruction: reuse them for the bias and final posterior, respectively.
static __global__ void obs_bias(const float* ctx, const float* obs_w, const float* obs_b, const float* stat,
                                int M, int C, int D, float* vecs) {
    const int m = blockIdx.y, b = blockIdx.x;
    const int c = threadIdx.x / 32, lane = threadIdx.x % 32;
    const size_t base = ((size_t)b * M + m) * D;
    const float v = warp_sum(dot_part<4>(ctx + base, obs_w + (size_t)c * D, D, lane, 32));
    __syncthreads();
    if (!lane) vecs[base + c] = v + obs_b[c] + stat[m * C + c];
}

static __global__ void slot_proto(const float* proto, int M, int C, int D, float* vecs) {
    __shared__ float p[8];
    const int m = blockIdx.y;
    vecs += ((size_t)blockIdx.x * M + m) * D;
    if (threadIdx.x < C) p[threadIdx.x] = vecs[threadIdx.x];
    __syncthreads();
    for (int d = 4 * threadIdx.x; d < D; d += 4 * Threads) {
        Pack<4> sum{};
        for (int c = 0; c < C; ++c) {
            const auto v = load<4>(proto + ((size_t)m * C + c) * D + d);
            #pragma unroll
            for (int k = 0; k < 4; ++k) sum.v[k] += p[c] * v.v[k];
        }
        store<4>(vecs + d, sum);
    }
}
template<int N, bool Fixed> static __global__ void descent(const float* ctx, const float* obs_w, const float* obs_b, const float* stat,
                               const float* K, const float* proto, int M, int C, int D, int steps, float step_size,
                               float* vecs, float* energy) {
    extern __shared__ __align__(16) float sm[];
    const int MC = M * C, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float* bias = sm; float* logits = bias + MC; float* p = logits + MC;
    ctx += (size_t)blockIdx.x * M * D;
    vecs += (size_t)blockIdx.x * M * D;
    if constexpr (Fixed) {
        if (threadIdx.x < MC) {
            const int j = threadIdx.x;
            bias[j] = logits[j] = vecs[(j / C) * D + j % C];
        }
    } else {
        for (int j = warp; j < MC; j += Warps) {
            const float* row = ctx + (size_t)(j / C) * D;
            const float* w = obs_w + (size_t)(j % C) * D;
            const float v = warp_sum(dot_part<N>(row, w, D, lane, 32));
            if (!lane) logits[j] = bias[j] = v + obs_b[j % C] + stat[j];
        }
    }
    __syncthreads();
    slot_probs(logits, p, M, C);
    // One packed K row per warp iteration; the Hua geometry is exactly 128
    // columns. Keep each lane's 16 float4 coefficients live across all steps.
    constexpr int FixedRows = 128 / Warps;
    Pack<4> k_rows[Fixed ? FixedRows : 1];
    if constexpr (Fixed) {
        #pragma unroll
        for (int r = 0; r < FixedRows; ++r)
            k_rows[r] = load<4>(K + (warp + r * Warps) * 128 + lane * 4);
    }
    for (int s = 0; s <= steps; ++s) {
        if constexpr (Fixed) {
            const auto pv = load<4>(p + lane * 4);
            #pragma unroll
            for (int r = 0; r < FixedRows; ++r) {
                const int j = warp + r * Warps;
                float v = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) v += k_rows[r].v[k] * pv.v[k];
                v = warp_sum(v);
                if (!lane) {
                    if (s == steps) logits[j] = -p[j] * (0.5f * v + bias[j]);
                    else logits[j] += step_size * (v + bias[j]);
                }
            }
        } else {
            for (int j = warp; j < MC; j += Warps) {
                const float v = warp_sum(dot_part<1>(K + (size_t)j * MC, p, MC, lane, 32));
                if (!lane) {
                    if (s == steps) logits[j] = -p[j] * (0.5f * v + bias[j]);
                    else logits[j] += step_size * (v + bias[j]);
                }
            }
        }
        __syncthreads();
        if (s < steps) slot_probs(logits, p, M, C);
    }
    float e = 0.0f;
    for (int j = threadIdx.x; j < MC; j += Threads) e += logits[j];
    e = reduce(e);
    if (!threadIdx.x) energy[blockIdx.x] = e;
    if constexpr (Fixed) {
        if (threadIdx.x < MC) {
            const int j = threadIdx.x;
            vecs[(j / C) * D + j % C] = p[j];
        }
    } else {
        for (int i = N * threadIdx.x; i < M * D; i += N * Threads) {
            const int m = i / D, d = i % D;
            Pack<N> sum{};
            for (int c = 0; c < C; ++c) {
                const auto v = load<N>(proto + ((size_t)m * C + c) * D + d);
                const float prob = p[m * C + c];
                #pragma unroll
                for (int k = 0; k < N; ++k) sum.v[k] += prob * v.v[k];
            }
            store<N>(vecs + i, sum);
        }
    }
}
// Damped Potts CRAM free-energy solver with Hoover monotonic early-stop.
// Minimizes F(s) = -0.5 s^T K_eff s - bias^T s + sum s log(max(s, 1e-12)) via
// u_{k+1} = (1 - eta) * u_k + eta * (K_eff @ s_k + bias) with optional half-step backtrack.
template<int N> static __global__ void descent_potts(const float* ctx, const float* obs_w, const float* obs_b, const float* stat,
                                                     const float* K, const float* proto, int M, int C, int D,
                                                     int steps, float eta, int damped_potts, int hoover_early_stop,
                                                     int monotonic_accept, float eps_de, float tau_s,
                                                     float* vecs, float* energy, float* s_star_out, int32_t* steps_used_out) {
    extern __shared__ __align__(16) float sm[];
    const int MC = M * C, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float* bias = sm;
    float* u = bias + MC;
    float* p = u + MC;
    float* kp = p + MC;
    float* u_cand = kp + MC;
    float* p_cand = u_cand + MC;
    float* kp_cand = p_cand + MC;

    ctx += (size_t)blockIdx.x * M * D;
    if (vecs) vecs += (size_t)blockIdx.x * M * D;
    for (int j = warp; j < MC; j += Warps) {
        const float* row = ctx + (size_t)(j / C) * D;
        const float* w = obs_w + (size_t)(j % C) * D;
        const float v = warp_sum(dot_part<N>(row, w, D, lane, 32));
        if (!lane) u[j] = bias[j] = v + obs_b[j % C] + stat[j];
    }
    __syncthreads();
    slot_probs(u, p, M, C);

    auto eval_obj = [&](const float* probs, float* kp_buf) -> float {
        for (int j = warp; j < MC; j += Warps) {
            const float v = warp_sum(dot_part<1>(K + (size_t)j * MC, probs, MC, lane, 32));
            if (!lane) kp_buf[j] = v;
        }
        __syncthreads();
        float e = 0.0f;
        for (int j = threadIdx.x; j < MC; j += Threads) {
            const float pj = probs[j];
            e += -0.5f * pj * kp_buf[j] - pj * bias[j];
            if (damped_potts != 0) e += pj * logf(fmaxf(pj, 1e-12f));
        }
        return reduce(e);
    };

    float obj_curr = eval_obj(p, kp);
    int steps_used = 0;
    const float one_minus_eta = 1.0f - eta;
    const float eta_bt = 0.5f * eta;
    const float one_minus_eta_bt = 1.0f - eta_bt;
    const float de_thresh = -(eps_de * (float)M);

    for (int st = 0; st < steps; ++st) {
        for (int j = threadIdx.x; j < MC; j += Threads) {
            const float neg_grad = kp[j] + bias[j];
            u_cand[j] = (damped_potts != 0) ? (one_minus_eta * u[j] + eta * neg_grad) : (u[j] + eta * neg_grad);
        }
        __syncthreads();
        slot_probs(u_cand, p_cand, M, C);
        float obj_cand = eval_obj(p_cand, kp_cand);

        bool accepted = true;
        if (monotonic_accept != 0) {
            bool improved = (obj_cand <= obj_curr);
            if (!improved) {
                for (int j = threadIdx.x; j < MC; j += Threads) {
                    const float neg_grad = kp[j] + bias[j];
                    u_cand[j] = (damped_potts != 0) ? (one_minus_eta_bt * u[j] + eta_bt * neg_grad) : (u[j] + eta_bt * neg_grad);
                }
                __syncthreads();
                slot_probs(u_cand, p_cand, M, C);
                obj_cand = eval_obj(p_cand, kp_cand);
                improved = (obj_cand <= obj_curr);
            }
            accepted = improved;
        }

        const float de = obj_cand - obj_curr;
        float linf = 0.0f;
        if (hoover_early_stop != 0) {
            float d_loc = 0.0f;
            for (int j = threadIdx.x; j < MC; j += Threads) d_loc = fmaxf(d_loc, fabsf(p_cand[j] - p[j]));
            linf = reduce<true>(d_loc);
        }

        if (accepted) {
            for (int j = threadIdx.x; j < MC; j += Threads) {
                u[j] = u_cand[j];
                p[j] = p_cand[j];
                kp[j] = kp_cand[j];
            }
            __syncthreads();
            obj_curr = obj_cand;
        }
        steps_used += 1;

        if (hoover_early_stop != 0) {
            if (!accepted || (de > de_thresh) || (linf < tau_s)) break;
        }
    }

    if (!threadIdx.x) {
        if (energy) energy[blockIdx.x] = (damped_potts != 0) ? (obj_curr / (float)M) : obj_curr;
        if (steps_used_out) steps_used_out[blockIdx.x] = steps_used;
    }
    if (s_star_out) {
        for (int j = threadIdx.x; j < MC; j += Threads) s_star_out[(size_t)blockIdx.x * MC + j] = p[j];
    }
    if (vecs && proto) {
        for (int i = N * threadIdx.x; i < M * D; i += N * Threads) {
            const int m = i / D, d = i % D;
            Pack<N> sum{};
            for (int c = 0; c < C; ++c) {
                const auto v = load<N>(proto + ((size_t)m * C + c) * D + d);
                const float prob = p[m * C + c];
                #pragma unroll
                for (int k = 0; k < N; ++k) sum.v[k] += prob * v.v[k];
            }
            store<N>(vecs + i, sum);
        }
    }
}
template<int N> static __global__ void readout(const float* h, const float* vecs, const int32_t* seq, int M, int D, float* ctx) {
    extern __shared__ float p[];
    const int t = blockIdx.x, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    h += (size_t)t * D;
    vecs += (size_t)seq[t] * M * D;
    for (int m = warp; m < M; m += Warps) {
        const float v = warp_sum(dot_part<N>(h, vecs + (size_t)m * D, D, lane, 32));
        if (!lane) p[m] = v * rsqrtf((float)D);
    }
    __syncthreads();
    softmax(p, M);
    for (int d = N * threadIdx.x; d < D; d += N * Threads) {
        Pack<N> sum{};
        for (int m = 0; m < M; ++m) {
            const auto v = load<N>(vecs + (size_t)m * D + d);
            #pragma unroll
            for (int k = 0; k < N; ++k) sum.v[k] += p[m] * v.v[k];
        }
        store<N>(ctx + (size_t)t * D + d, sum);
    }
}
template<int N> static __global__ void finalize(float* res, const float* proj, const float* w, const float* bias, const float* tok_u,
                                               const int32_t* cu, int hc, int D, float scale) {
    const int begin = cu[blockIdx.x], end = cu[blockIdx.x + 1];
    if (begin + (int)blockIdx.y >= end) return;
    float umean = 1.0f;
    if (tok_u) {
        float s = 0.0f;
        for (int t = begin + threadIdx.x; t < end; t += Threads) s += tok_u[t];
        umean = fmaxf(reduce(s) / (end - begin), 1e-6f);
    }
    for (int t = begin + blockIdx.y; t < end; t += gridDim.y) {
        const float* p = proj + (size_t)t * D;
        float mean, invstd;
        ln_stats<N>(p, D, mean, invstd);
        const float gain = scale * (tok_u ? clamp(0.75f + 0.25f * tok_u[t] / umean, 0.75f, 1.5f) : 1.0f);
        for (int d = N * threadIdx.x; d < D; d += N * Threads) {
            const auto pv = load<N>(p + d), wv = load<N>(w + d), bv = load<N>(bias + d);
            Pack<N> delta;
            #pragma unroll
            for (int j = 0; j < N; ++j) delta.v[j] = gain * ((pv.v[j] - mean) * invstd * wv.v[j] + bv.v[j]);
            for (int c = 0; c < hc; ++c) {
                float* dst = res + ((size_t)t * hc + c) * D + d;
                auto rv = load<N>(dst);
                #pragma unroll
                for (int j = 0; j < N; ++j) rv.v[j] += delta.v[j];
                store<N>(dst, rv);
            }
        }
    }
}

// Split the energy head across SMs: the full FC1 matrix (8 MiB at Hua's
// geometry) should never be streamed through just one CTA per sequence.
// All intermediates reside in the original scratch layout, and the backward
// pass reuses the preactivation arrays in place.
template<int N> static __global__ void energy_input(const float* h, const int32_t* cu, int D, const float* pq,
                                                     const float* ln_w, const float* ln_b, int H1, int H2, float* scratch) {
    extern __shared__ __align__(16) float pool[];
    const int b = blockIdx.x, begin = cu[b], end = cu[b + 1], n = 2 * D;
    float* raw = scratch + (size_t)b * (2 * n + H1 + H2);
    float* work = raw + n + H1 + H2;
    attention_pool<N>(h, nullptr, pq, begin, end, D, 1.0f, pool);
    for (int d = N * threadIdx.x; d < D; d += N * Threads) {
        store<N>(raw + d, load<N>(pool + d));
        store<N>(raw + D + d, begin < end ? load<N>(h + (size_t)(end - 1) * D + d) : Pack<N>{});
    }
    __syncthreads();
    float mean, invstd;
    ln_stats<N>(raw, n, mean, invstd);
    for (int i = N * threadIdx.x; i < n; i += N * Threads) {
        const auto x = load<N>(raw + i), w = load<N>(ln_w + i), b = load<N>(ln_b + i);
        Pack<N> r;
        #pragma unroll
        for (int j = 0; j < N; ++j) r.v[j] = (x.v[j] - mean) * invstd * w.v[j] + b.v[j];
        store<N>(work + i, r);
    }
}
template<int N, bool Second> static __global__ void energy_affine(const float* w, const float* bias, int n, int H1, int H2,
                                                                float* scratch) {
    extern __shared__ __align__(16) float act[];
    float* raw = scratch + (size_t)blockIdx.y * (2 * n + H1 + H2);
    float* a1 = raw + n;
    float* a2 = a1 + H1;
    const float* x = a2 + H2;
    float* y = a1;
    const int k = Second ? H1 : n, m = Second ? H2 : H1;
    if constexpr (Second) {
        for (int i = N * threadIdx.x; i < H1; i += N * Threads) {
            auto v = load<N>(a1 + i);
            #pragma unroll
            for (int j = 0; j < N; ++j) v.v[j] = silu(v.v[j]);
            store<N>(act + i, v);
        }
        __syncthreads();
        x = act;
        y = a2;
    }
    const int lane = threadIdx.x % 32, row = blockIdx.x * Warps + threadIdx.x / 32;
    if (row >= m) return;
    const float s = warp_sum(dot_part<N>(x, w + (size_t)row * k, k, lane, 32));
    if (!lane) y[row] = s + bias[row];
}
template<int N> static __global__ void energy_out(const float* w, float bias, int n, int H1, int H2, bool backward,
                                                  float* energy, float* scratch) {
    float* a2 = scratch + (size_t)blockIdx.x * (2 * n + H1 + H2) + n + H1;
    float e = 0.0f;
    for (int i = N * threadIdx.x; i < H2; i += N * Threads) {
        auto v = load<N>(a2 + i);
        const auto wv = load<N>(w + i);
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            const float x = v.v[j], sig = sigmoid(x);
            e += wv.v[j] * (x * sig);
            if (backward) v.v[j] = wv.v[j] * (sig * (1.0f + x * (1.0f - sig)));
        }
        if (backward) store<N>(a2 + i, v);
    }
    e = reduce(e);
    if (!threadIdx.x) energy[blockIdx.x] = e + bias;
}
// Each 8-lane group covers one complete 128-byte sector (N=4).
// Split the reduction over rows as well as columns to occupy many SMs.
constexpr int BackTile = 8;
template<int N, bool Second> static __global__ void energy_backward(const float* w, const float* ln_w, int n, int H1, int H2,
                                                                    float* scratch) {
    __shared__ __align__(16) float partial[Threads * N];
    float* a1 = scratch + (size_t)blockIdx.y * (2 * n + H1 + H2) + n;
    float* a2 = a1 + H1;
    float* out = Second ? a1 : a2 + H2;
    const float* g = Second ? a2 : a1;
    const int cols = Second ? H1 : n, rows = Second ? H2 : H1;
    const int lane = threadIdx.x % BackTile, group = threadIdx.x / BackTile;
    constexpr int Groups = Threads / BackTile;
    const int i = N * (blockIdx.x * BackTile + lane);
    Pack<N> sum{};
    if (i < cols) {
        for (int j = group; j < rows; j += Groups) {
            const auto wv = load<N>(w + (size_t)j * cols + i);
            const float v = g[j];
            #pragma unroll
            for (int k = 0; k < N; ++k) sum.v[k] += v * wv.v[k];
        }
    }
    store<N>(partial + threadIdx.x * N, sum);
    __syncthreads();
    if (group || i >= cols) return;
    for (int j = 1; j < Groups; ++j) {
        const auto v = load<N>(partial + (j * BackTile + lane) * N);
        #pragma unroll
        for (int k = 0; k < N; ++k) sum.v[k] += v.v[k];
    }
    const auto v = load<N>((Second ? out : ln_w) + i);
    #pragma unroll
    for (int k = 0; k < N; ++k) sum.v[k] *= Second ? dsilu(v.v[k]) : v.v[k];
    store<N>(out + i, sum);
}
template<int N> static __global__ void energy_grad(const int32_t* cu, int D, int H1, int H2, float* scratch, float* grad) {
    const int b = blockIdx.x, n = 2 * D;
    const float* raw = scratch + (size_t)b * (2 * n + H1 + H2);
    const float* work = raw + n + H1 + H2;
    float mean, invstd;
    ln_stats<N>(raw, n, mean, invstd);
    float gsum = 0.0f, gdot = 0.0f;
    for (int i = N * threadIdx.x; i < n; i += N * Threads) {
        const auto g = load<N>(work + i), x = load<N>(raw + i);
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            gsum += g.v[k];
            gdot += g.v[k] * (x.v[k] - mean) * invstd;
        }
    }
    const float mg = reduce(gsum) / n, mgx = reduce(gdot) / n;
    // Partial derivative of last-token half with attention-pooled half fixed.
    for (int d = N * threadIdx.x; d < D; d += N * Threads) {
        const auto x = load<N>(raw + D + d), g = load<N>(work + D + d);
        Pack<N> r;
        #pragma unroll
        for (int k = 0; k < N; ++k)
            r.v[k] = cu[b] < cu[b + 1] ? invstd * (g.v[k] - mg - (x.v[k] - mean) * invstd * mgx) : 0.0f;
        store<N>(grad + (size_t)b * D + d, r);
    }
}
template<int N> static __global__ void latent_refine(float* res, const float* grad, const int32_t* cu, int hc, int D, float eta) {
    const int b = blockIdx.x, last = cu[b + 1] - 1;
    if (last < cu[b]) return;
    for (int d = N * threadIdx.x; d < D; d += N * Threads) {
        const auto g = load<N>(grad + (size_t)b * D + d);
        for (int c = 0; c < hc; ++c) {
            float* dst = res + ((size_t)last * hc + c) * D + d;
            auto rv = load<N>(dst);
            #pragma unroll
            for (int k = 0; k < N; ++k) rv.v[k] -= eta * g.v[k];
            store<N>(dst, rv);
        }
    }
}
template<int N> static __global__ void halt_router(const float* h, const float* tok_u, const int32_t* cu, int D, const float* le,
                                                  const float* re, int E, const float* energy, const float* prev, const float* w, float bias, float* p) {
    const int b = blockIdx.x, begin = cu[b], end = cu[b + 1], len = end - begin;
    float s = 0.0f, u = 0.0f;
    for (int d = N * threadIdx.x; d < D; d += N * Threads) {
        Pack<N> sum{};
        for (int t = begin; t < end; ++t) {
            const auto v = load<N>(h + (size_t)t * D + d);
            #pragma unroll
            for (int k = 0; k < N; ++k) sum.v[k] += v.v[k];
        }
        const auto wv = load<N>(w + d);
        #pragma unroll
        for (int k = 0; k < N; ++k) s += wv.v[k] * (len ? sum.v[k] / len : 0.0f);
    }
    for (int i = threadIdx.x; i < E; i += Threads) s += w[D + i] * le[i] + w[D + E + i] * re[i];
    if (tok_u) for (int t = begin + threadIdx.x; t < end; t += Threads) u += tok_u[t];
    u = reduce(u);
    s = reduce(s);
    if (!threadIdx.x) {
        const float* aux = w + D + 2 * E;
        p[b] = sigmoid(s + bias + aux[0] * energy[b] + aux[1] * (prev[b] - energy[b]) +
                       aux[2] * log1pf(clamp(len ? u / len : 0.0f, 0.0f, 1e3f)));
    }
}
template<int N> static __global__ void halt_blend(float* next, const float* prev, const float* p, const int32_t* seq, int64_t n,
                                                  int width, int hard, float threshold) {
    const int64_t i = N * ((int64_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        float a = p[seq[i / width]];
        if (hard) a = a >= threshold ? 1.0f : 0.0f;
        if (a == 1.0f) return;
        const auto pv = load<N>(prev + i);
        if (a == 0.0f) {
            store<N>(next + i, pv);
        } else {
            auto nv = load<N>(next + i);
            #pragma unroll
            for (int k = 0; k < N; ++k) nv.v[k] = (1.0f - a) * pv.v[k] + a * nv.v[k];
            store<N>(next + i, nv);
        }
    }
}
template<int N> static __global__ void orthogonalize(float* res, const float* v, float strength, int D) {
    float* row = res + (size_t)blockIdx.x * D;
    const float delta = strength * dot<N>(row, v, D);
    for (int d = N * threadIdx.x; d < D; d += N * Threads) {
        auto r = load<N>(row + d);
        const auto vv = load<N>(v + d);
        #pragma unroll
        for (int k = 0; k < N; ++k) r.v[k] -= delta * vv.v[k];
        store<N>(row + d, r);
    }
}
template<int N, bool RankVec> static __global__ void wsp_steer(float* res, const float* A, const float* Bm, int rank, float alpha,
                                                               int hc, int D) {
    extern __shared__ __align__(16) float sm[];
    float* mean = sm;
    float* lo = sm + D;
    res += (size_t)blockIdx.x * hc * D;
    for (int d = N * threadIdx.x; d < D; d += N * Threads) {
        Pack<N> sum{};
        for (int c = 0; c < hc; ++c) {
            const auto v = load<N>(res + c * D + d);
            #pragma unroll
            for (int k = 0; k < N; ++k) sum.v[k] += v.v[k];
        }
        #pragma unroll
        for (int k = 0; k < N; ++k) sum.v[k] /= hc;
        store<N>(mean + d, sum);
    }
    __syncthreads();
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int j = warp; j < rank; j += Warps) {
        const float s = warp_sum(dot_part<N>(A + (size_t)j * D, mean, D, lane, 32));
        if (!lane) lo[j] = s;
    }
    __syncthreads();
    for (int d = N * threadIdx.x; d < D; d += N * Threads) {
        Pack<N> delta;
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const float s = dot_part<RankVec ? 4 : 1>(Bm + (size_t)(d + k) * rank, lo, rank, 0, 1);
            delta.v[k] = alpha * s;
        }
        for (int c = 0; c < hc; ++c) {
            float* dst = res + c * D + d;
            auto v = load<N>(dst);
            #pragma unroll
            for (int k = 0; k < N; ++k) v.v[k] += delta.v[k];
            store<N>(dst, v);
        }
    }
}
template<int N> static __global__ void depth_mix(const float* const* hist, int depth, const float* q, const float* bias, const float* w,
                                                 const float* b, int hc, int D, float* out) {
    extern __shared__ float p[];
    const int row = blockIdx.x, c = row % hc;
    const size_t base = (size_t)row * D;
    q += (size_t)c * D;
    for (int j = 0; j < depth; ++j) {
        const float* x = hist[j] + base;
        float mean, invstd;
        ln_stats<N>(x, D, mean, invstd);
        float s = 0.0f;
        for (int d = threadIdx.x; d < D; d += Threads) s += q[d] * ((x[d] - mean) * invstd * w[d] + b[d]);
        s = reduce(s);
        if (!threadIdx.x) p[j] = s * rsqrtf((float)D) + bias[j * hc + c];
    }
    __syncthreads();
    softmax(p, depth);
    for (int d = threadIdx.x; d < D; d += Threads) {
        float s = 0.0f;
        for (int j = 0; j < depth; ++j) s += p[j] * hist[j][base + d];
        out[base + d] = s;
    }
}
static unsigned grid_size(int64_t n) { return (unsigned)((n + Threads - 1) / Threads); }
} // namespace

// Dispatch vector kernels only when every participating row is aligned.
#define VEC_LAUNCH(ok, kernel, grid, shared, ...) do { \
    if (ok) kernel<4><<<grid, Threads, shared, stream>>>(__VA_ARGS__); \
    else kernel<1><<<grid, Threads, shared, stream>>>(__VA_ARGS__); \
} while (0)

int zf_hc_stream_mean(const float* res, int T, int hc, int D, float* out, cudaStream_t stream) {
    const int64_t n = (int64_t)T * D;
    if (!n || !hc) return 0;
    const bool vec = vector_ok(D, res, out);
    VEC_LAUNCH(vec, hc_mean, grid_size(n / (vec ? 4 : 1)), 0, res, n, hc, D, out);
    return cudaGetLastError();
}
int zf_hc_broadcast_add(float* res, const float* delta, int ld_delta, float scale, int T, int hc, int D, cudaStream_t stream) {
    const int64_t n = (int64_t)T * hc * D;
    if (!n) return 0;
    const bool vec = vector_ok(D, res, delta) && ld_delta % 4 == 0;
    VEC_LAUNCH(vec, broadcast_add, grid_size(n / (vec ? 4 : 1)), 0, res, delta, ld_delta, scale, n, hc, D);
    return cudaGetLastError();
}
int zf_sigmoid_scale(const float* theta, int64_t n, float s, float* g, cudaStream_t stream) {
    if (!n) return 0;
    const bool vec = vector_ok(n, theta, g);
    VEC_LAUNCH(vec, sigmoid_scale, grid_size(n / (vec ? 4 : 1)), 0, theta, n, s, g);
    return cudaGetLastError();
}
int zf_square(const float* x, int64_t n, float* out, cudaStream_t stream) {
    if (!n) return 0;
    const bool vec = vector_ok(n, x, out);
    VEC_LAUNCH(vec, square, grid_size(n / (vec ? 4 : 1)), 0, x, n, out);
    return cudaGetLastError();
}
int zf_probformer_rmsnorm_var(const float* x, const float* u, const float* w, float w_off, int T, int D, float eps, float* u_out,
                              cudaStream_t stream) {
    if (!T || !D) return 0;
    VEC_LAUNCH(vector_ok(D, x, u, w, u_out), rmsnorm_var, T, 0, x, u, w, w_off, D, eps, u_out);
    return cudaGetLastError();
}
int zf_probformer_swiglu_var(const float* a, const float* ua, const float* b, const float* ub, int64_t n, float* out, cudaStream_t stream) {
    if (!n) return 0;
    const bool vec = vector_ok(n, a, ua, b, ub, out);
    VEC_LAUNCH(vec, swiglu_var, grid_size(n / (vec ? 4 : 1)), 0, a, ua, b, ub, n, out);
    return cudaGetLastError();
}
int zf_probformer_update(const float* u_in, const float* u_mlp, const float* h_pre, const float* h_post, int T, int D,
                         float resid_scale, float* u_out, float* tok_u, cudaStream_t stream) {
    if (!T || !D) return 0;
    VEC_LAUNCH(vector_ok(D, u_in, u_mlp, h_pre, h_post, u_out), var_update, T, 0, u_in, u_mlp, h_pre, h_post, D, resid_scale, u_out, tok_u);
    return cudaGetLastError();
}
int zf_cram_slot_attn(const float* h, const float* tok_u, const float* slot_q, const int32_t* cu_seqlens, int B, int M, int D,
                      float* slot_ctx, cudaStream_t stream) {
    if (!B || !M || !D) return 0;
    VEC_LAUNCH(vector_ok(D, h, slot_q, slot_ctx), slot_attn, dim3(B, M), D * sizeof(float), h, tok_u, slot_q, cu_seqlens, M, D, slot_ctx);
    return cudaGetLastError();
}
int zf_cram_descent(const float* slot_ctx, const float* obs_w, const float* obs_b, const float* Bstat, const float* K_eff,
                    const float* proto, int B, int M, int C, int D, int steps, float step_size, float* slot_vecs, float* energy,
                    cudaStream_t stream) {
    if (!B || !M || !C || !D) return 0;
    const bool vec = vector_ok(D, slot_ctx, obs_w, proto, slot_vecs);
    const bool fixed = M == 16 && C == 8 && D >= C && vector_ok(128, K_eff);
    const size_t sh = 3 * M * C * sizeof(float);
    if (vec && fixed) {
        obs_bias<<<dim3(B, M), Threads, 0, stream>>>(slot_ctx, obs_w, obs_b, Bstat, M, C, D, slot_vecs);
        descent<4, true><<<B, Threads, sh, stream>>>(slot_ctx, obs_w, obs_b, Bstat, K_eff, proto, M, C, D, steps, step_size, slot_vecs, energy);
        slot_proto<<<dim3(B, M), Threads, 0, stream>>>(proto, M, C, D, slot_vecs);
    } else if (vec)
        descent<4, false><<<B, Threads, sh, stream>>>(slot_ctx, obs_w, obs_b, Bstat, K_eff, proto, M, C, D, steps, step_size, slot_vecs, energy);
    else
        descent<1, false><<<B, Threads, sh, stream>>>(slot_ctx, obs_w, obs_b, Bstat, K_eff, proto, M, C, D, steps, step_size, slot_vecs, energy);
    return cudaGetLastError();
}
int zf_cram_descent_potts(const float* slot_ctx, const float* obs_w, const float* obs_b, const float* Bstat, const float* K_eff,
                          const float* proto, int B, int M, int C, int D, int steps, float eta,
                          int damped_potts, int hoover_early_stop, int monotonic_accept, float eps_de, float tau_s,
                          float* slot_vecs, float* energy, float* s_star_out, int32_t* steps_used_out,
                          cudaStream_t stream) {
    if (!B || !M || !C || !D) return 0;
    const bool vec = vector_ok(D, slot_ctx, obs_w, proto ? proto : slot_ctx, slot_vecs ? slot_vecs : slot_ctx);
    const size_t sh = 7 * M * C * sizeof(float);
    VEC_LAUNCH(vec, descent_potts, B, sh, slot_ctx, obs_w, obs_b, Bstat, K_eff, proto, M, C, D, steps, eta,
               damped_potts, hoover_early_stop, monotonic_accept, eps_de, tau_s, slot_vecs, energy, s_star_out, steps_used_out);
    return cudaGetLastError();
}
int zf_cram_readout(const float* h, const float* slot_vecs, const int32_t* token_seq, int T, int M, int D, float* ctx, cudaStream_t stream) {
    if (!T || !M || !D) return 0;
    VEC_LAUNCH(vector_ok(D, h, slot_vecs, ctx), readout, T, M * sizeof(float), h, slot_vecs, token_seq, M, D, ctx);
    return cudaGetLastError();
}
int zf_cram_finalize(float* res, const float* proj, const float* norm_w, const float* norm_b, const float* tok_u,
                     const int32_t* cu_seqlens, int B, int hc, int D, float residual_scale, cudaStream_t stream) {
    if (!B || !hc || !D) return 0;
    VEC_LAUNCH(vector_ok(D, res, proj, norm_w, norm_b), finalize, dim3(B, 16), 0, res, proj, norm_w, norm_b, tok_u, cu_seqlens, hc, D, residual_scale);
    return cudaGetLastError();
}

template<int N> static int launch_energy(const float* h, const int32_t* cu, int B, int D, const float* pq, const float* ln_w,
                                        const float* ln_b, const float* w1, const float* b1, int H1, const float* w2, const float* b2,
                                        int H2, const float* w3, float b3, float* energy, float* grad, float* scratch, cudaStream_t stream) {
    const int n = 2 * D;
    energy_input<N><<<B, Threads, D * sizeof(float), stream>>>(h, cu, D, pq, ln_w, ln_b, H1, H2, scratch);
    energy_affine<N, false><<<dim3((H1 + Warps - 1) / Warps, B), Threads, 0, stream>>>(w1, b1, n, H1, H2, scratch);
    energy_affine<N, true><<<dim3((H2 + Warps - 1) / Warps, B), Threads, H1 * sizeof(float), stream>>>(w2, b2, n, H1, H2, scratch);
    energy_out<N><<<B, Threads, 0, stream>>>(w3, b3, n, H1, H2, grad != nullptr, energy, scratch);
    if (grad) {
        energy_backward<N, true><<<dim3((H1 + BackTile * N - 1) / (BackTile * N), B), Threads, 0, stream>>>(w2, ln_w, n, H1, H2, scratch);
        energy_backward<N, false><<<dim3((n + BackTile * N - 1) / (BackTile * N), B), Threads, 0, stream>>>(w1, ln_w, n, H1, H2, scratch);
        energy_grad<N><<<B, Threads, 0, stream>>>(cu, D, H1, H2, scratch, grad);
    }
    return cudaGetLastError();
}
int zf_energy_head(const float* h, const int32_t* cu_seqlens, int B, int D, const float* pq_w, float pq_b, const float* ln_w,
                   const float* ln_b, const float* fc1_w, const float* fc1_b, int H1, const float* fc2_w, const float* fc2_b, int H2,
                   const float* fc3_w, float fc3_b, float* energy, float* grad_last, float* scratch, cudaStream_t stream) {
    if (!B || !D || !H1 || !H2) return 0;
    (void)pq_b; // Constant across tokens; cancels in softmax.
    const bool vec = vector_ok(D, h, pq_w, ln_w, ln_b, fc1_w, fc2_w, fc3_w, grad_last, scratch) && H1 % 4 == 0 && H2 % 4 == 0;
    const auto launch = vec ? launch_energy<4> : launch_energy<1>;
    return launch(h, cu_seqlens, B, D, pq_w, ln_w, ln_b, fc1_w, fc1_b, H1, fc2_w, fc2_b, H2, fc3_w, fc3_b, energy, grad_last, scratch, stream);
}
int zf_latent_refine(float* res, const float* grad_last, const int32_t* cu_seqlens, int B, int hc, int D, float eta, cudaStream_t stream) {
    if (!B || !hc || !D) return 0;
    VEC_LAUNCH(vector_ok(D, res, grad_last), latent_refine, B, 0, res, grad_last, cu_seqlens, hc, D, eta);
    return cudaGetLastError();
}
int zf_halt_router(const float* h, const float* tok_u, const int32_t* cu_seqlens, int B, int D, const float* layer_emb,
                   const float* round_emb, int E, const float* energy, const float* energy_prev, const float* full_w, float full_b,
                   float* p_cont, cudaStream_t stream) {
    if (!B || !D) return 0;
    VEC_LAUNCH(vector_ok(D, h, full_w), halt_router, B, 0, h, tok_u, cu_seqlens, D, layer_emb, round_emb, E, energy, energy_prev, full_w, full_b, p_cont);
    return cudaGetLastError();
}
int zf_halt_blend(float* x_next, const float* x_prev, const float* p_cont, const int32_t* token_seq, int T, int width, int hard,
                  float threshold, cudaStream_t stream) {
    const int64_t n = (int64_t)T * width;
    if (!n) return 0;
    const bool vec = vector_ok(width, x_next, x_prev);
    VEC_LAUNCH(vec, halt_blend, grid_size(n / (vec ? 4 : 1)), 0, x_next, x_prev, p_cont, token_seq, n, width, hard, threshold);
    return cudaGetLastError();
}
int zf_orthogonalize(float* res, const float* v, float strength, int T, int hc, int D, cudaStream_t stream) {
    if (!T || !hc || !D) return 0;
    VEC_LAUNCH(vector_ok(D, res, v), orthogonalize, T * hc, 0, res, v, strength, D);
    return cudaGetLastError();
}
int zf_wsp_steer(float* res, const float* A, const float* Bm, int r, float alpha, int T, int hc, int D, cudaStream_t stream) {
    if (!T || !hc || !D || !r) return 0;
    const size_t sh = (D + r) * sizeof(float);
    if (vector_ok(D, res, A)) {
        if (vector_ok(r, Bm)) wsp_steer<4, true><<<T, Threads, sh, stream>>>(res, A, Bm, r, alpha, hc, D);
        else wsp_steer<4, false><<<T, Threads, sh, stream>>>(res, A, Bm, r, alpha, hc, D);
    } else {
        wsp_steer<1, false><<<T, Threads, sh, stream>>>(res, A, Bm, r, alpha, hc, D);
    }
    return cudaGetLastError();
}
int zf_loop_attn_res(const float* const* hist, int depth, const float* q, const float* bias, const float* norm_w, const float* norm_b,
                     int T, int hc, int D, float* out, cudaStream_t stream) {
    if (!T || !hc || !D || !depth) return 0;
    // The history pointers themselves live on the device; no host alignment assumption.
    depth_mix<1><<<T * hc, Threads, depth * sizeof(float), stream>>>(hist, depth, q, bias, norm_w, norm_b, hc, D, out);
    return cudaGetLastError();
}
#undef VEC_LAUNCH

// Workspace layers operate on each stream in FP32 and use zero-centered norm weights.
__global__ static void workspace_norm(const float* src, const float* w, int hc, int d,
                                      int stride, int offset, float eps, float* out) {
    const int token = blockIdx.x / hc, stream = blockIdx.x % hc;
    src += blockIdx.x * d;
    out += token * stride + offset + stream * d;
    w += stream * d;
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += Threads) ss += src[i] * src[i];
    const float inv = rsqrtf(reduce(ss) / d + eps);
    for (int i = threadIdx.x; i < d; i += Threads) out[i] = src[i] * inv * (1.f + w[i]);
}
__global__ static void workspace_finish(float* out, const float* x, const float* norm_prev,
                                       const float* delta, const float* g, const float* k,
                                       int hc, int d, float eps, bool entry) {
    const int token = blockIdx.x / hc, stream = blockIdx.x % hc;
    const int off = stream * d;
    x += blockIdx.x * d;
    out += blockIdx.x * d;
    delta += blockIdx.x * d;
    g += off;
    k += off;
    float xx = 0.f, dd = 0.f, nn = 0.f;
    if (entry) norm_prev += token * 2 * hc * d + off;
    for (int i = threadIdx.x; i < d; i += Threads) {
        xx += x[i] * x[i]; dd += delta[i] * delta[i];
        if (entry) nn += norm_prev[i] * norm_prev[i];
    }
    const float xr = sqrtf(reduce(xx) / d + eps);
    const float dr = xr / sqrtf(reduce(dd) / d + eps);
    const float nr = entry ? xr / sqrtf(reduce(nn) / d + eps) : 0.f;
    for (int i = threadIdx.x; i < d; i += Threads) {
        const float v = x[i];
        out[i] = entry ? v + g[i] * (norm_prev[i] * nr - v) + k[i] * delta[i] * dr
                       : v + k[i] * v + g[i] * delta[i] * dr;
    }
}
__global__ static void workspace_syndrome(const float* x, int hc, int d, float* out) {
    x += blockIdx.x * hc * d;
    float inv[4];
    for (int a = 0; a < hc; ++a) {
        float ss = 0.f;
        for (int i = threadIdx.x; i < d; i += Threads) ss += x[a*d+i] * x[a*d+i];
        inv[a] = 1.f / (sqrtf(reduce(ss)) + 1e-8f);
    }
    float ss = 0.f;
    for (int i = threadIdx.x; i < d; i += Threads) {
        float s = 0.f;
        for (int a = 0; a < hc; ++a) s += x[a*d+i] * inv[a];
        ss += s*s;
    }
    const float sum = reduce(ss);
    if (threadIdx.x == 0) out[blockIdx.x] = float(hc) - sum / float(hc);
}
__global__ static void workspace_entropy_probe(const float* x, const float* w, float b,
                                               int hc, int d, float* out) {
    x += blockIdx.x * hc * d;
    const float inv_hc = 1.f / float(hc);
    float ss = 0.f;
    float dot = 0.f;
    for (int i = threadIdx.x; i < d; i += Threads) {
        float m = 0.f;
        for (int a = 0; a < hc; ++a) m += x[a*d + i];
        m *= inv_hc;
        ss += m * m;
        dot += m * w[i];
    }
    const float rms = sqrtf(reduce(ss) / float(d)) + 1e-6f;
    const float z = fminf(fmaxf(reduce(dot) / rms + b, 0.f), 5.f);
    if (threadIdx.x == 0) out[blockIdx.x] = expm1f(z);
}
__global__ static void workspace_select(float* out, const float* early, const float* syndrome,
                                       float tau, int width) {
    const int t = blockIdx.x;
    if (syndrome[t] <= tau)
        for (int i = threadIdx.x; i < width; i += Threads) out[t*width+i] = early[t*width+i];
}
__global__ static void workspace_contrast(float* out, const float* first,
                                         const float* syndrome, float tau,
                                         float omega, int hc, int d) {
    if (syndrome && syndrome[blockIdx.x / hc] <= tau) return;
    out += blockIdx.x * d;
    first += blockIdx.x * d;
    float before = 0.f, after = 0.f;
    for (int i = threadIdx.x; i < d; i += Threads) {
        const float x = out[i], y = x + omega * (x - first[i]);
        before += x*x; after += y*y;
    }
    const float b = reduce(before), a = reduce(after);
    // If contrast cancels a stream exactly, retain its original direction;
    // a zero direction cannot be rescaled to a nonzero RMS.
    if (a == 0.f) return;
    const float ratio = sqrtf(b/a);
    for (int i = threadIdx.x; i < d; i += Threads) {
        const float x = out[i];
        out[i] = (x + omega * (x - first[i])) * ratio;
    }
}
int zf_workspace_contrast(float* out, const float* first, const float* syndrome,
                          float tau, float omega, int t, int hc, int d, cudaStream_t stream) {
    if (!t || omega == 0.f) return 0;
    workspace_contrast<<<t*hc, Threads, 0, stream>>>(out, first, syndrome, tau, omega, hc, d);
    return cudaGetLastError();
}
int zf_workspace_norm(const float* x, const float* w, int t, int hc, int d, int stride,
                      int offset, float eps, float* out, cudaStream_t stream) {
    workspace_norm<<<t*hc, Threads, 0, stream>>>(x, w, hc, d, stride, offset, eps, out);
    return cudaGetLastError();
}
int zf_workspace_finish(float* out, const float* x, const float* norm_prev, const float* delta,
                        const float* g, const float* k, int t, int hc, int d, float eps,
                        int entry, cudaStream_t stream) {
    workspace_finish<<<t*hc, Threads, 0, stream>>>(out, x, norm_prev, delta, g, k, hc, d, eps, entry != 0);
    return cudaGetLastError();
}
int zf_workspace_syndrome(const float* x, int t, int hc, int d, float* out, cudaStream_t stream) {
    if (hc != 4) return cudaErrorInvalidValue;
    workspace_syndrome<<<t, Threads, 0, stream>>>(x, hc, d, out);
    return cudaGetLastError();
}
int zf_workspace_entropy_probe(const float* x, const float* w, float b, int t, int hc, int d,
                               float* out, cudaStream_t stream) {
    if (!t) return 0;
    if (hc <= 0 || d <= 0) return cudaErrorInvalidValue;
    workspace_entropy_probe<<<t, Threads, 0, stream>>>(x, w, b, hc, d, out);
    return cudaGetLastError();
}
int zf_workspace_select(float* out, const float* early, const float* syndrome, float tau,
                        int t, int width, cudaStream_t stream) {
    workspace_select<<<t, Threads, 0, stream>>>(out, early, syndrome, tau, width);
    return cudaGetLastError();
}

// The preview table aliases untouched prefix blocks and remaps only blocks
// visited by this forward into a bounded step-local shadow suffix.
__global__ static void workspace_remap(const int32_t* cu, const int32_t* token_seq,
                                      const int32_t* token_slot, const int32_t* positions,
                                      int t, int max_blocks, int shadow_base,
                                      int32_t* table, int32_t* mapping) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t) return;
    const int s = token_seq[i], start = cu[s], pos = positions[i];
    const int logical = pos / ZF_KV_BLOCK;
    const int shadow = shadow_base + start / ZF_KV_BLOCK + 2*s
        + logical - positions[start] / ZF_KV_BLOCK;
    if (i == start || pos % ZF_KV_BLOCK == 0)
        table[token_slot[i]*max_blocks + logical] = shadow;
    mapping[i] = shadow * ZF_KV_BLOCK + pos % ZF_KV_BLOCK;
}
int zf_workspace_remap(const int32_t* cu, const int32_t* token_seq, const int32_t* token_slot,
                       const int32_t* positions, int t, int max_blocks, int shadow_base,
                       int32_t* table, int32_t* mapping, cudaStream_t stream) {
    workspace_remap<<<(t+Threads-1)/Threads,Threads,0,stream>>>(cu,token_seq,token_slot,positions,t,max_blocks,shadow_base,table,mapping);
    return cudaGetLastError();
}
