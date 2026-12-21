#include "zinfer_kernels.h"
#include "zinfer_pdl.cuh"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if (defined(__has_include) && __has_include(<cuda_fp4.h>)) || (defined(CUDART_VERSION) && (CUDART_VERSION >= 12080))
#include <cuda_fp4.h>
#endif
#include <cuda_fp8.h>
#include <math.h>


static constexpr int kWarp = 32;
static constexpr int kThreads = 128;

static __device__ __forceinline__ float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float siluf_fast(float x) {
    return x * sigmoidf_fast(x);
}

static __device__ __forceinline__ float warp_sum(float x) {
    for (int delta = kWarp / 2; delta > 0; delta /= 2) {
        x += __shfl_xor_sync(0xffffffffu, x, delta);
    }
    return x;
}

static __device__ __forceinline__ float4 scale4(float4 x, float s) {
    return make_float4(x.x * s, x.y * s, x.z * s, x.w * s);
}

static __device__ __forceinline__ float4 fma4(float4 x, float a, float4 y) {
    return make_float4(fmaf(x.x, a, y.x), fmaf(x.y, a, y.y), fmaf(x.z, a, y.z), fmaf(x.w, a, y.w));
}

static constexpr float kSpecNvfp4XGlobal = 0.25f;

static __device__ __forceinline__ size_t spec_nvfp4_sf_swizzle_offset(int r, int kb, int kb_tiles) {
    const int r_tile = r >> 7;
    const int kb_tile = kb >> 2;
    const int r_in = r & 127;
    const int r_outer = r_in >> 5;
    const int r_inner = r_in & 31;
    const int kb_in = kb & 3;
    return (size_t(r_tile) * size_t(kb_tiles) + size_t(kb_tile)) * 512u
         + size_t(r_inner) * 16u + size_t(r_outer) * 4u + size_t(kb_in);
}

static __device__ __forceinline__ void spec_nvfp4_quant_16_store(
    const float v[16], int r, int kb, int k, uint8_t* dst_fp4, uint8_t* dst_sf) {
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    constexpr float INV_6_XG = 1.0f / (6.0f * kSpecNvfp4XGlobal);
    const __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(bmax * INV_6_XG, __NV_SATFINITE, __NV_E4M3);
    const float s_real = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3)) * kSpecNvfp4XGlobal;
    const float inv_s = (s_real > 1e-12f) ? (1.0f / s_real) : 0.0f;
    const int kb_tiles = ((k >> 4) + 3) >> 2;
    dst_sf[spec_nvfp4_sf_swizzle_offset(r, kb, kb_tiles)] = uint8_t(s_u8);
    uint32_t w0 = 0, w1 = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b = uint8_t(__nv_cvt_float2_to_fp4x2(
            make_float2(v[2 * i] * inv_s, v[2 * i + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        w0 |= uint32_t(b) << (i * 8);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b = uint8_t(__nv_cvt_float2_to_fp4x2(
            make_float2(v[8 + 2 * i] * inv_s, v[8 + 2 * i + 1] * inv_s), __NV_E2M1, cudaRoundNearest));
        w1 |= uint32_t(b) << (i * 8);
    }
    reinterpret_cast<uint2*>(dst_fp4 + size_t(r) * size_t(k >> 1) + size_t(kb) * 8u)[0] = make_uint2(w0, w1);
}

// ======================================================================================
// 1. Target hidden extraction & DFlash / DMTP block drafting helpers
// ======================================================================================

static __global__ void hc_mean_pack_kernel(const float* h4, int T, int hc, int d,
                                           int slot_idx, int n_slots, float* dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T * d;
    if (idx >= total) return;
    const int t = idx / d;
    const int c = idx % d;
    float acc = 0.0f;
    const float* base = h4 + size_t(t) * size_t(hc) * size_t(d) + c;
    for (int s = 0; s < hc; ++s) {
        acc += base[size_t(s) * size_t(d)];
    }
    dst[size_t(t) * size_t(n_slots) * size_t(d) + size_t(slot_idx) * size_t(d) + c] = acc / float(hc);
}

int zf_hc_mean_pack(const float* h4, int T, int hc, int d, int slot_idx, int n_slots,
                    float* dst, cudaStream_t stream) {
    if (T <= 0 || hc <= 0 || d <= 0) return 0;
    const int total = T * d;
    hc_mean_pack_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        h4, T, hc, d, slot_idx, n_slots, dst);
    return cudaGetLastError();
}

static __global__ void draft_init_block_kernel(const float* a_emb, const float* t1_emb, const float* mtp_delta,
                                               const float* mask_emb, int blk_len, int d_draft,
                                               int use_dmtp, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = blk_len * d_draft;
    if (idx >= total) return;
    const int s = idx / d_draft;
    const int c = idx % d_draft;
    float v;
    if (s == 0) {
        v = a_emb[c];
    } else if (s == 1 && use_dmtp != 0) {
        v = t1_emb[c] + (mtp_delta ? mtp_delta[c] : 0.0f);
    } else {
        v = mask_emb[c];
    }
    out[idx] = v;
}

int zf_draft_init_block(const float* a_emb, const float* t1_emb, const float* mtp_delta, const float* mask_emb,
                        int blk_len, int d_draft, int use_dmtp, float* out, cudaStream_t stream) {
    if (blk_len <= 0 || d_draft <= 0) return 0;
    const int total = blk_len * d_draft;
    draft_init_block_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        a_emb, t1_emb, mtp_delta, mask_emb, blk_len, d_draft, use_dmtp, out);
    return cudaGetLastError();
}

static __global__ void silu_mul_f32_kernel(const float* gate, const float* up, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = siluf_fast(gate[i]) * up[i];
}

int zf_silu_mul_f32(const float* gate, const float* up, float* out, int n, cudaStream_t stream) {
    if (n <= 0) return 0;
    silu_mul_f32_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(gate, up, out, n);
    return cudaGetLastError();
}

static __global__ void add_residual_f32_kernel(float* y, const float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

int zf_add_residual_f32(float* y, const float* x, int n, cudaStream_t stream) {
    if (n <= 0) return 0;
    add_residual_f32_kernel<<<(n + kThreads - 1) / kThreads, kThreads, 0, stream>>>(y, x, n);
    return cudaGetLastError();
}

// Exact DFlash attention: query `s in [0, blk_len)` attends to all `ctx_len` cached target
// context K/V rows (`[ctx_len][Hkv][dim]`) AND all `blk_len` bidirectional block K/V rows.
// One warp (32 lanes) per `(s, q_head)`. Supports `dim <= 256` (`kParts <= 8`).
static __global__ void draft_attn_kernel(const float* q_blk, const float* k_ctx, const float* v_ctx, int ctx_len,
                                         const float* k_blk, const float* v_blk, int blk_len,
                                         int Hq, int Hkv, int dim, float scale, float* out) {
    constexpr int kMaxParts = 8;
    const int s = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (s >= blk_len || h >= Hq) return;
    const int kh = h / (Hq / Hkv);
    const int kv_stride = Hkv * dim;
    const int q_stride = Hq * dim;
    const float* q_row = q_blk + size_t(s) * q_stride + size_t(h) * dim;

    float qv[kMaxParts];
    float acc[kMaxParts];
    const int n_parts = (dim + kWarp - 1) / kWarp;
    for (int p = 0; p < n_parts; ++p) {
        const int i = p * kWarp + lane;
        qv[p] = i < dim ? q_row[i] : 0.0f;
        acc[p] = 0.0f;
    }

    float row_max = -1e30f;
    float row_sum = 0.0f;
    const int total_kv = ctx_len + blk_len;
    for (int t = 0; t < total_kv; ++t) {
        const float* kr;
        const float* vr;
        if (t < ctx_len) {
            kr = k_ctx + size_t(t) * kv_stride + size_t(kh) * dim;
            vr = v_ctx + size_t(t) * kv_stride + size_t(kh) * dim;
        } else {
            const int j = t - ctx_len;
            kr = k_blk + size_t(j) * kv_stride + size_t(kh) * dim;
            vr = v_blk + size_t(j) * kv_stride + size_t(kh) * dim;
        }
        float dot = 0.0f;
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) dot = fmaf(qv[p], kr[i], dot);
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
        alpha = __shfl_sync(0xffffffffu, alpha, 0);
        beta = __shfl_sync(0xffffffffu, beta, 0);
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) acc[p] = fmaf(beta, vr[i], acc[p] * alpha);
        }
    }
    row_sum = __shfl_sync(0xffffffffu, row_sum, 0);
    const float inv = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
    float* dst = out + size_t(s) * q_stride + size_t(h) * dim;
    for (int p = 0; p < n_parts; ++p) {
        const int i = p * kWarp + lane;
        if (i < dim) dst[i] = acc[p] * inv;
    }
}

int zf_draft_attn(const float* q_blk, const float* k_ctx, const float* v_ctx, int ctx_len,
                  const float* k_blk, const float* v_blk, int blk_len, int Hq, int Hkv, int dim,
                  float scale, float* out, cudaStream_t stream) {
    if (blk_len <= 0 || Hq <= 0 || dim <= 0) return 0;
    draft_attn_kernel<<<dim3(blk_len, Hq), kWarp, 0, stream>>>(
        q_blk, k_ctx, v_ctx, ctx_len, k_blk, v_blk, blk_len, Hq, Hkv, dim, scale, out);
    return cudaGetLastError();
}

// ======================================================================================
// 2. Read-only Tree Verification (PLE Tree Conv + GDN Tree Conv + Bole Tree-GDN)
//    & HybridSpec Compact Winning-Path Commit (ZERO persistent mutation during verify!)
// ======================================================================================



// Walk `steps` edges back from `node`: returns node id >= 0 if inside tree, or negative offset
// (-1 == newest history slot `hist - 1`, -2 == `hist - 2`, ...) past root 0.
static __device__ __forceinline__ int walk_parent_hist(const int32_t* parents, int node, int steps) {
    int cur = node;
    int s = 0;
    for (; s < steps && cur >= 0; ++s) {
        cur = parents[cur];
    }
    if (cur >= 0) return cur;
    // We stepped off root 0 on step `s` (when `cur` became -1); remaining steps into history is `steps - s`.
    // Specifically: `s` was the step that moved from 0 -> -1, so `-1` is 1 step before root (offset -1),
    // and each remaining step moves 1 further back into history!
    return -(1 + (steps - s));
}

template <bool Residual>
static __global__ void tree_conv_kernel(const float* x, int ldx, const float* w, int conv_k, int dilation,
                                        const float* pool, int slot, const int32_t* parents,
                                        int N, int C, const float* gated, float* out) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int node = blockIdx.y;
    if (ch >= C || node >= N) return;
    const int hist = (conv_k - 1) * dilation;
    const float* state = hist > 0 ? (pool + size_t(slot) * size_t(hist) * size_t(C) + ch) : nullptr;
    const float* weights = w + size_t(ch) * size_t(conv_k);

    float sum = 0.0f;
    for (int j = 0; j < conv_k; ++j) {
        const int back = (conv_k - 1 - j) * dilation;
        float val;
        if (back == 0) {
            val = x[size_t(node) * size_t(ldx) + ch];
        } else {
            const int anc = walk_parent_hist(parents, node, back);
            if (anc >= 0) {
                val = x[size_t(anc) * size_t(ldx) + ch];
            } else {
                const int hidx = hist + anc; // anc is in [-hist, -1]
                val = hidx >= 0 ? state[size_t(hidx) * size_t(C)] : 0.0f;
            }
        }
        sum = fmaf(weights[j], val, sum);
    }
    const size_t oidx = size_t(node) * size_t(C) + ch;
    if constexpr (Residual) {
        out[oidx] += gated[oidx] + siluf_fast(sum);
    } else {
        out[oidx] = siluf_fast(sum);
    }
}

int zf_ple_tree_conv_residual(float* res, const float* gated, const float* normed, const float* w, int conv_k,
                              int dilation, const float* state_pool, int slot, const int32_t* parents,
                              int N, int HD, cudaStream_t stream) {
    if (N <= 0 || HD <= 0) return 0;
    tree_conv_kernel<true><<<dim3((HD + kThreads - 1) / kThreads, N), kThreads, 0, stream>>>(
        normed, HD, w, conv_k, dilation, state_pool, slot, parents, N, HD, gated, res);
    return cudaGetLastError();
}

int zf_gdn_tree_conv1d_silu(const float* x, int ldx, const float* w, int conv_k, const float* conv_state_pool,
                            int slot, const int32_t* parents, int N, int C, float* out, cudaStream_t stream) {
    if (N <= 0 || C <= 0) return 0;
    tree_conv_kernel<false><<<dim3((C + kThreads - 1) / kThreads, N), kThreads, 0, stream>>>(
        x, ldx, w, conv_k, 1, conv_state_pool, slot, parents, N, C, nullptr, out);
    return cudaGetLastError();
}

// Mission #45: Batched multi-slot CUDA-graphable tree conv (`B >= 1`, `cu[b]..cu[b+1]`, `slots[b]`).
// When `Residual == false` and `conv_in_copy != nullptr`, also copies the un-convolved `x[global_node, ch]`
// into `conv_in_copy[global_node * ld_copy + ch]` in the same load, eliminating all 30 `zf_gather_rows_f32`
// launches inside GDN TreeSpark verify with zero extra HBM reads.
template <bool Residual>
static __global__ void tree_conv_batch_kernel(const float* x, int ldx, const float* w, int conv_k, int dilation,
                                              const float* pool, const int32_t* slots, const int32_t* cu,
                                              const int32_t* parents, int parent_stride, int B, int max_n, int C,
                                              const float* gated, float* out, float* conv_in_copy, int ld_copy) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int node = blockIdx.y;
    const int b = blockIdx.z;
    if (ch >= C || b >= B || node >= max_n) return;
    const int start = cu[b];
    const int n_b = cu[b + 1] - start;
    if (node >= n_b) return;
    const int slot = slots[b];
    const int32_t* par_b = parents + size_t(b) * size_t(parent_stride);
    const int hist = (conv_k - 1) * dilation;
    const float* state = hist > 0 ? (pool + size_t(slot) * size_t(hist) * size_t(C) + ch) : nullptr;
    const float* weights = w + size_t(ch) * size_t(conv_k);
    const int global_node = start + node;

    float sum = 0.0f;
    for (int j = 0; j < conv_k; ++j) {
        const int back = (conv_k - 1 - j) * dilation;
        float val;
        if (back == 0) {
            val = x[size_t(global_node) * size_t(ldx) + ch];
            if constexpr (!Residual) {
                if (conv_in_copy != nullptr) {
                    conv_in_copy[size_t(global_node) * size_t(ld_copy) + ch] = val;
                }
            }
        } else {
            const int anc = walk_parent_hist(par_b, node, back);
            if (anc >= 0) {
                val = x[size_t(start + anc) * size_t(ldx) + ch];
            } else {
                const int hidx = hist + anc;
                val = hidx >= 0 ? state[size_t(hidx) * size_t(C)] : 0.0f;
            }
        }
        sum = fmaf(weights[j], val, sum);
    }
    const size_t oidx = size_t(global_node) * size_t(C) + ch;
    if constexpr (Residual) {
        out[oidx] += gated[oidx] + siluf_fast(sum);
    } else {
        out[oidx] = siluf_fast(sum);
    }
}

int zf_ple_tree_conv_residual_batch(float* res, const float* gated, const float* normed, const float* w, int conv_k,
                                    int dilation, const float* state_pool, const int32_t* slots, const int32_t* cu,
                                    const int32_t* parents, int parent_stride, int B, int max_n, int HD,
                                    cudaStream_t stream) {
    if (B <= 0 || max_n <= 0 || HD <= 0) return 0;
    tree_conv_batch_kernel<true><<<dim3((HD + kThreads - 1) / kThreads, max_n, B), kThreads, 0, stream>>>(
        normed, HD, w, conv_k, dilation, state_pool, slots, cu, parents, parent_stride, B, max_n, HD, gated, res,
        nullptr, 0);
    return cudaGetLastError();
}

int zf_gdn_tree_conv1d_silu_batch(const float* x, int ldx, const float* w, int conv_k, const float* conv_state_pool,
                                  const int32_t* slots, const int32_t* cu, const int32_t* parents, int parent_stride,
                                  int B, int max_n, int C, float* out, float* conv_in_copy, int ld_copy,
                                  cudaStream_t stream) {
    if (B <= 0 || max_n <= 0 || C <= 0) return 0;
    tree_conv_batch_kernel<false><<<dim3((C + kThreads - 1) / kThreads, max_n, B), kThreads, 0, stream>>>(
        x, ldx, w, conv_k, 1, conv_state_pool, slots, cu, parents, parent_stride, B, max_n, C, nullptr, out,
        conv_in_copy, ld_copy);
    return cudaGetLastError();
}

// Bole Parent-Index Tree-GDN for one tree depth level (`dk = dv = 128`, exact float4 parity with `gdn_recurrent128`).
// Every node `nid = depth_nodes[blockIdx.y]` at the same depth executes in parallel across all `Hv` heads:
// reads `S_in` from `ssm_state_pool[slot]` (if `parent[nid] < 0`) else `s_tree[parent[nid]]`,
// writes updated `S` into `s_tree[nid]` and output into `out[nid]`. Never mutates `ssm_state_pool`.
static __global__ void gdn_tree_recurrent128_kernel(const float* qkv, const float* g, const float* beta,
                                                    const float* ssm_state_pool, int slot,
                                                    const int32_t* parents, const int32_t* depth_nodes,
                                                    int depth_count, int Hk, int Hv,
                                                    float* s_tree, float* out) {
    constexpr int warps = kThreads / kWarp;
    constexpr int rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp;
    const int h = blockIdx.x;
    const int j = blockIdx.y;
    if (h >= Hv || j >= depth_count) return;
    const int nid = depth_nodes[j];
    const int par = parents[nid];
    const int hk = h / (Hv / Hk);
    const int qk = Hk * 128;
    const int C = 2 * qk + Hv * 128;

    const float4* src_state = (par < 0)
        ? reinterpret_cast<const float4*>(ssm_state_pool + (size_t(slot) * size_t(Hv) + size_t(h)) * 128 * 128)
        : reinterpret_cast<const float4*>(s_tree + (size_t(par) * size_t(Hv) + size_t(h)) * 128 * 128);
    float4* dst_state = reinterpret_cast<float4*>(s_tree + (size_t(nid) * size_t(Hv) + size_t(h)) * 128 * 128);

    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        s[i] = src_state[(warp + i * warps) * kWarp + lane];
    }

    __shared__ float q[128], k[128], decay, bet;
    __shared__ float4 v[kWarp], partial_k[warps][kWarp], partial_q[warps][kWarp];

    const float* x = qkv + size_t(nid) * size_t(C) + size_t(hk) * 128;
    const size_t gh = size_t(nid) * size_t(Hv) + size_t(h);
    q[tid] = x[tid];
    k[tid] = x[qk + tid];
    if (warp == 0) {
        v[lane] = reinterpret_cast<const float4*>(qkv + size_t(nid) * size_t(C) + 2 * qk + size_t(h) * 128)[lane];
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
    #pragma unroll
    for (int i = 0; i < rows; ++i) {
        dst_state[(warp + i * warps) * kWarp + lane] = s[i];
    }
}

int zf_gdn_tree_recurrent128(const float* qkv, const float* g, const float* beta, const float* ssm_state_pool,
                             int slot, const int32_t* parents, const int32_t* depth_nodes, int depth_count,
                             int Hk, int Hv, float* s_tree, float* out, cudaStream_t stream) {
    if (depth_count <= 0 || Hv <= 0) return 0;
    gdn_tree_recurrent128_kernel<<<dim3(Hv, depth_count), kThreads, 0, stream>>>(
        qkv, g, beta, ssm_state_pool, slot, parents, depth_nodes, depth_count, Hk, Hv, s_tree, out);
    return cudaGetLastError();
}

// Register-resident read-only GDN verify for linear chains (nodes 0..N-1): loads persistent
// `ssm_state_pool[slot]` ONCE into registers and advances across all N tokens without touching
// `s_tree` or mutating `ssm_state_pool` (eliminates N-1 launches & ~2 GB HBM traffic per verify!).
static __global__ void gdn_chain_verify128_kernel(const float* qkv, const float* g, const float* beta,
                                                  const float* ssm_state_pool, int slot, int N,
                                                  int Hk, int Hv, float* out) {
    constexpr int warps = kThreads / kWarp;
    constexpr int rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp;
    const int h = blockIdx.x;
    if (h >= Hv) return;
    const int hk = h / (Hv / Hk);
    const int qk = Hk * 128;
    const int C = 2 * qk + Hv * 128;

    const float4* src_state = reinterpret_cast<const float4*>(ssm_state_pool + (size_t(slot) * size_t(Hv) + size_t(h)) * 128 * 128);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) s[i] = src_state[(warp + i * warps) * kWarp + lane];

    __shared__ float q[128], k[128], decay, bet;
    __shared__ float4 v[kWarp], partial_k[warps][kWarp], partial_q[warps][kWarp];

    for (int nid = 0; nid < N; ++nid) {
        const float* x = qkv + size_t(nid) * size_t(C) + size_t(hk) * 128;
        const size_t gh = size_t(nid) * size_t(Hv) + size_t(h);
        q[tid] = x[tid];
        k[tid] = x[qk + tid];
        if (warp == 0) {
            v[lane] = reinterpret_cast<const float4*>(qkv + size_t(nid) * size_t(C) + 2 * qk + size_t(h) * 128)[lane];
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
        __syncthreads();
    }
}

int zf_gdn_chain_verify128(const float* qkv, const float* g, const float* beta, const float* ssm_state_pool,
                           int slot, int N, int Hk, int Hv, float* out, cudaStream_t stream) {
    if (N <= 0 || Hv <= 0) return 0;
    gdn_chain_verify128_kernel<<<Hv, kThreads, 0, stream>>>(
        qkv, g, beta, ssm_state_pool, slot, N, Hk, Hv, out);
    return cudaGetLastError();
}

// HybridSpec Compact GDN Winning-Path Commit: advances `ssm_state_pool[slot]` along `path_nodes[0..path_len-1]`
// directly from the saved compact `(qkv, g, beta)` verify buffers — ZERO 35B replay forward pass!
static __global__ void gdn_commit_path128_kernel(const float* qkv, const float* g, const float* beta,
                                                 float* ssm_state_pool, int slot,
                                                 const int32_t* path_nodes, int path_len, int Hk, int Hv) {
    constexpr int warps = kThreads / kWarp;
    constexpr int rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp;
    const int h = blockIdx.x;
    if (h >= Hv) return;
    const int hk = h / (Hv / Hk);
    const int qk = Hk * 128;
    const int C = 2 * qk + Hv * 128;

    float4* state = reinterpret_cast<float4*>(ssm_state_pool + (size_t(slot) * size_t(Hv) + size_t(h)) * 128 * 128);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) s[i] = state[(warp + i * warps) * kWarp + lane];

    __shared__ float k[128], decay, bet;
    __shared__ float4 v[kWarp], partial_k[warps][kWarp];

    for (int p = 0; p < path_len; ++p) {
        const int nid = path_nodes[p];
        const float* x = qkv + size_t(nid) * size_t(C) + size_t(hk) * 128;
        const size_t gh = size_t(nid) * size_t(Hv) + size_t(h);
        k[tid] = x[qk + tid];
        if (warp == 0) {
            v[lane] = reinterpret_cast<const float4*>(qkv + size_t(nid) * size_t(C) + 2 * qk + size_t(h) * 128)[lane];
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
            const float4 pk = partial_k[w][lane];
            dot = make_float4(dot.x + pk.x, dot.y + pk.y, dot.z + pk.z, dot.w + pk.w);
        }
        const float4 vv = v[lane];
        const float4 delta = scale4(make_float4(vv.x - dot.x, vv.y - dot.y, vv.z - dot.z, vv.w - dot.w), bet);
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            s[i] = fma4(delta, k[warp + i * warps], s[i]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < rows; ++i) state[(warp + i * warps) * kWarp + lane] = s[i];
}

int zf_gdn_commit_path128(const float* qkv, const float* g, const float* beta, float* ssm_state_pool, int slot,
                          const int32_t* path_nodes, int path_len, int Hk, int Hv, cudaStream_t stream) {
    if (path_len <= 0 || Hv <= 0) return 0;
    gdn_commit_path128_kernel<<<Hv, kThreads, 0, stream>>>(
        qkv, g, beta, ssm_state_pool, slot, path_nodes, path_len, Hk, Hv);
    return cudaGetLastError();
}

// Mission #46 Pillar 2: Batched indirect GDN winning-path commit for CUDA-graphed zero-replay commit.
// Reads `slots[bi]`, `tree_cu[bi]`, `commit_cu[bi..bi+1]`, and optional ping-pong `buf_sel[slot]`
// from device memory so the commit graph is invariant to per-slot path lengths and buffer selection.
static __global__ void gdn_commit_path128_batch_kernel(
    const float* __restrict__ qkv, const float* __restrict__ g, const float* __restrict__ beta,
    float* __restrict__ ssm_state_pool, float* __restrict__ ssm_alt_pool, const int32_t* __restrict__ buf_sel,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ tree_cu,
    const int32_t* __restrict__ commit_cu, const int32_t* __restrict__ path_nodes_local,
    int Hk, int Hv) {
    const int h = blockIdx.x;
    const int bi = blockIdx.y;
    const int p_off = commit_cu[bi];
    const int path_len = commit_cu[bi + 1] - p_off;
    if (path_len <= 0) return;

    const int slot = slots[bi];
    const int tree_start = tree_cu[bi];
    const int tid = threadIdx.x;
    const int warp = tid / kWarp;
    const int lane = tid % kWarp;
    const int warps = kThreads / kWarp;
    const int rows = 128 / warps;
    const int hk = h / (Hv / Hk);
    const size_t qk = size_t(Hk) * 128;
    const int C = 2 * Hk * 128 + Hv * 128;

    float* active_pool = (buf_sel && ssm_alt_pool && buf_sel[slot] != 0) ? ssm_alt_pool : ssm_state_pool;
    float4* state = reinterpret_cast<float4*>(active_pool + (size_t(slot) * size_t(Hv) + size_t(h)) * 128 * 128);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) s[i] = state[(warp + i * warps) * kWarp + lane];

    __shared__ float k[128];
    __shared__ float4 v[kWarp];
    __shared__ float4 partial_k[kThreads / kWarp][kWarp];
    __shared__ float decay, bet;

    for (int p = 0; p < path_len; ++p) {
        const int nid = tree_start + path_nodes_local[p_off + p];
        const float* x = qkv + size_t(nid) * size_t(C) + size_t(hk) * 128;
        const size_t gh = size_t(nid) * size_t(Hv) + size_t(h);
        k[tid] = x[qk + tid];
        if (warp == 0) {
            v[lane] = reinterpret_cast<const float4*>(qkv + size_t(nid) * size_t(C) + 2 * qk + size_t(h) * 128)[lane];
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
            const float4 pk = partial_k[w][lane];
            dot = make_float4(dot.x + pk.x, dot.y + pk.y, dot.z + pk.z, dot.w + pk.w);
        }
        const float4 vv = v[lane];
        const float4 delta = scale4(make_float4(vv.x - dot.x, vv.y - dot.y, vv.z - dot.z, vv.w - dot.w), bet);
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            s[i] = fma4(delta, k[warp + i * warps], s[i]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < rows; ++i) state[(warp + i * warps) * kWarp + lane] = s[i];
}

int zf_gdn_commit_path128_batch(const float* qkv, const float* g, const float* beta, float* ssm_state_pool,
                                float* ssm_alt_pool, const int32_t* buf_sel, const int32_t* slots,
                                const int32_t* tree_cu, const int32_t* commit_cu, const int32_t* path_nodes_local,
                                int b, int Hk, int Hv, cudaStream_t stream) {
    if (b <= 0 || Hv <= 0) return 0;
    dim3 grid(static_cast<unsigned int>(Hv), static_cast<unsigned int>(b), 1u);
    gdn_commit_path128_batch_kernel<<<grid, kThreads, 0, stream>>>(
        qkv, g, beta, ssm_state_pool, ssm_alt_pool, buf_sel, slots, tree_cu, commit_cu, path_nodes_local, Hk, Hv);
    return cudaGetLastError();
}

// Advance a persistent causal-conv history buffer (`[n_slots][hist][C]`) by the winning path `path_nodes[0..path_len-1]`.
static __global__ void conv_commit_path_kernel(const float* x, int ldx, float* pool, int slot,
                                               const int32_t* path_nodes, int path_len, int hist, int C) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float* state = pool + size_t(slot) * size_t(hist) * size_t(C) + ch;
    // Ascending shift is overlap-safe when path_len < hist (max hist <= 9 for PLE dilation=3, 3 for GDN)
    for (int i = 0; i < hist; ++i) {
        const int pos = path_len - hist + i;
        if (pos < 0) {
            state[size_t(i) * size_t(C)] = state[size_t(hist + pos) * size_t(C)];
        } else {
            const int nid = path_nodes[pos];
            state[size_t(i) * size_t(C)] = x[size_t(nid) * size_t(ldx) + ch];
        }
    }
}

int zf_conv_commit_path(const float* x, int ldx, float* conv_state_pool, int slot, const int32_t* path_nodes,
                        int path_len, int hist, int C, cudaStream_t stream) {
    if (path_len <= 0 || hist <= 0 || C <= 0) return 0;
    conv_commit_path_kernel<<<(C + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        x, ldx, conv_state_pool, slot, path_nodes, path_len, hist, C);
    return cudaGetLastError();
}

// Mission #46 Pillar 2: Batched indirect causal-conv winning-path commit (PLE & GDN) for CUDA-graphed commit.
static __global__ void conv_commit_path_batch_kernel(
    const float* __restrict__ x, int ldx, float* __restrict__ pool,
    const int32_t* __restrict__ slots, const int32_t* __restrict__ tree_cu,
    const int32_t* __restrict__ commit_cu, const int32_t* __restrict__ path_nodes_local,
    int hist, int C) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const int bi = blockIdx.y;
    const int p_off = commit_cu[bi];
    const int path_len = commit_cu[bi + 1] - p_off;
    if (path_len <= 0) return;

    const int slot = slots[bi];
    const int tree_start = tree_cu[bi];
    float* state = pool + size_t(slot) * size_t(hist) * size_t(C) + ch;
    for (int i = 0; i < hist; ++i) {
        const int pos = path_len - hist + i;
        if (pos < 0) {
            state[size_t(i) * size_t(C)] = state[size_t(hist + pos) * size_t(C)];
        } else {
            const int nid = tree_start + path_nodes_local[p_off + pos];
            state[size_t(i) * size_t(C)] = x[size_t(nid) * size_t(ldx) + ch];
        }
    }
}

int zf_conv_commit_path_batch(const float* x, int ldx, float* conv_state_pool, const int32_t* slots,
                              const int32_t* tree_cu, const int32_t* commit_cu, const int32_t* path_nodes_local,
                              int b, int hist, int C, cudaStream_t stream) {
    if (b <= 0 || hist <= 0 || C <= 0) return 0;
    dim3 grid(static_cast<unsigned int>((C + kThreads - 1) / kThreads), static_cast<unsigned int>(b), 1u);
    conv_commit_path_batch_kernel<<<grid, kThreads, 0, stream>>>(
        x, ldx, conv_state_pool, slots, tree_cu, commit_cu, path_nodes_local, hist, C);
    return cudaGetLastError();
}

static __global__ void gather_rows_f32_kernel(const float* src, int ld_src, const int32_t* rows, int n_rows,
                                              int width, float* dst, int ld_dst) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_rows * width;
    if (idx >= total) return;
    const int r = idx / width;
    const int c = idx % width;
    dst[size_t(r) * size_t(ld_dst) + c] = src[size_t(rows[r]) * size_t(ld_src) + c];
}

int zf_gather_rows_f32(const float* src, int ld_src, const int32_t* rows, int n_rows, int width,
                       float* dst, int ld_dst, cudaStream_t stream) {
    if (n_rows <= 0 || width <= 0) return 0;
    const int total = n_rows * width;
    gather_rows_f32_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        src, ld_src, rows, n_rows, width, dst, ld_dst);
    return cudaGetLastError();
}

// ======================================================================================
// 3. RadixArk DFlash-2 Kernels (Grouped Dynamic Causal Conv, Constant-Size BF16 SWA-2048
//    Ring Attention, and Low-Rank Markov Pairwise Candidate Selector)
// ======================================================================================

// Block-local grouped dynamic causal convolution (`k = kernel_size`, `g = group_size`):
//   out[t, c] = sum_{off=0..k-1} (base[phase, off, c] + dyn[t, phase, off, c / g]) * (t >= off ? x[t - off, c] : 0)
static __global__ void dflash2_dyn_conv_kernel(
    const float* x, const float* dyn_proj, const float* base_kernel,
    int blk_len, int hidden_size, int kernel_size, int group_size, int phase, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = blk_len * hidden_size;
    if (idx >= total) return;
    const int t = idx / hidden_size;
    const int c = idx % hidden_size;
    const int groups = hidden_size / group_size;
    const int g = c / group_size;
    const size_t dyn_row_stride = size_t(2) * size_t(kernel_size) * size_t(groups);
    const size_t dyn_phase_off = size_t(phase) * size_t(kernel_size) * size_t(groups);
    const size_t base_phase_off = size_t(phase) * size_t(kernel_size) * size_t(hidden_size);

    float acc = 0.0f;
    for (int off = 0; off < kernel_size; ++off) {
        if (t >= off) {
            const float xv = x[size_t(t - off) * size_t(hidden_size) + c];
            const float bw = base_kernel[base_phase_off + size_t(off) * size_t(hidden_size) + c];
            const float dw = dyn_proj[size_t(t) * dyn_row_stride + dyn_phase_off + size_t(off) * size_t(groups) + g];
            acc = fmaf(bw + dw, xv, acc);
        }
    }
    out[idx] = acc;
}

int zf_dflash2_dyn_conv(const float* x, const float* dyn_proj, const float* base_kernel,
                        int blk_len, int hidden_size, int kernel_size, int group_size,
                        int phase, float* out, cudaStream_t stream) {
    if (blk_len <= 0 || hidden_size <= 0 || kernel_size <= 0 || group_size <= 0) return 0;
    const int total = blk_len * hidden_size;
    dflash2_dyn_conv_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        x, dyn_proj, base_kernel, blk_len, hidden_size, kernel_size, group_size, phase, out);
    return cudaGetLastError();
}

// Mission #30: Fused grouped dynamic causal conv + NVFP4 (E2M1 + swizzled UE4M3) block quantize.
// Each thread computes 16 contiguous channels sharing one conv group (`group_size % 16 == 0`),
// eliminating the standalone `zf_nvfp4_quantize_f32` launch + intermediate FP32 HBM round-trip.
static __global__ void dflash2_dyn_conv_nvfp4_kernel(
    const float* __restrict__ x, const float* __restrict__ dyn_proj, const float* __restrict__ base_kernel,
    int blk_len, int hidden_size, int kernel_size, int group_size, int phase,
    float* __restrict__ out_opt, uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf) {
    const int n_kb = hidden_size >> 4;
    const size_t blk = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = size_t(blk_len) * size_t(n_kb);
    if (blk >= total) return;
    const int t = int(blk / size_t(n_kb));
    const int kb = int(blk % size_t(n_kb));
    const int c0 = kb << 4;
    const int groups = hidden_size / group_size;
    const int g = c0 / group_size;
    const size_t dyn_row_stride = size_t(2) * size_t(kernel_size) * size_t(groups);
    const size_t dyn_phase_off = size_t(phase) * size_t(kernel_size) * size_t(groups);
    const size_t base_phase_off = size_t(phase) * size_t(kernel_size) * size_t(hidden_size);

    zf_pdl_wait();

    float v[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = 0.0f;

    for (int off = 0; off < kernel_size; ++off) {
        if (t >= off) {
            const float dw = dyn_proj[size_t(t) * dyn_row_stride + dyn_phase_off + size_t(off) * size_t(groups) + g];
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(t - off) * size_t(hidden_size) + c0);
            const float4* b4 = reinterpret_cast<const float4*>(base_kernel + base_phase_off + size_t(off) * size_t(hidden_size) + c0);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 xv = x4[q];
                const float4 bv = b4[q];
                v[q * 4 + 0] = fmaf(bv.x + dw, xv.x, v[q * 4 + 0]);
                v[q * 4 + 1] = fmaf(bv.y + dw, xv.y, v[q * 4 + 1]);
                v[q * 4 + 2] = fmaf(bv.z + dw, xv.z, v[q * 4 + 2]);
                v[q * 4 + 3] = fmaf(bv.w + dw, xv.w, v[q * 4 + 3]);
            }
        }
    }

    if (out_opt != nullptr) {
        float4* o4 = reinterpret_cast<float4*>(out_opt + size_t(t) * size_t(hidden_size) + c0);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            o4[q] = make_float4(v[q * 4 + 0], v[q * 4 + 1], v[q * 4 + 2], v[q * 4 + 3]);
        }
    }

    spec_nvfp4_quant_16_store(v, t, kb, hidden_size, dst_fp4, dst_sf);
    zf_pdl_trigger();
}

int zf_dflash2_dyn_conv_nvfp4(const float* x, const float* dyn_proj, const float* base_kernel,
                              int blk_len, int hidden_size, int kernel_size, int group_size,
                              int phase, float* out_opt, uint8_t* dst_fp4, uint8_t* dst_sf,
                              cudaStream_t stream) {
    if (blk_len <= 0 || hidden_size <= 0 || kernel_size <= 0 || group_size <= 0) return 0;
    if ((hidden_size & 63) != 0 || (group_size & 15) != 0 || !dst_fp4 || !dst_sf ||
        (((uintptr_t)x | (uintptr_t)base_kernel | (uintptr_t)out_opt | (uintptr_t)dst_fp4) & 15u) != 0u) {
        return (int)cudaErrorInvalidValue;
    }
    const size_t total_blks = size_t(blk_len) * size_t(hidden_size >> 4);
    const int grid = int((total_blks + kThreads - 1) / kThreads);
    zf_launch_pdl(grid, kThreads, 0, stream, dflash2_dyn_conv_nvfp4_kernel,
        x, dyn_proj, base_kernel, blk_len, hidden_size, kernel_size, group_size, phase,
        out_opt, dst_fp4, dst_sf);
    return cudaGetLastError();
}

// Mission #40 Pillar 3: Fused `zf_dflash2_dyn_conv_residual` + `zf_rmsnorm_nvfp4` (1 CTA/token,
// `hidden_size >> 4` threads = 128 threads for D=2048). Updates `residual_io[t]` in-place, then
// for `t >= norm_row_start` computes exact RMSNorm + swizzled NVFP4 quant into row `t - norm_row_start`
// (and optional FP32 `y_opt`), eliminating 10 launches & 10 global `blk_h` round-trips per DFlash-2 step.
static __global__ void __launch_bounds__(256, 4) dflash2_dyn_conv_residual_rmsnorm_nvfp4_kernel(
    const float* __restrict__ x, const float* __restrict__ dyn_proj, const float* __restrict__ base_kernel,
    int blk_len, int hidden_size, int kernel_size, int group_size, int phase,
    float* __restrict__ residual_io,
    const float* __restrict__ norm_w, float w_off, float eps, int norm_row_start,
    float* __restrict__ y_opt, int ldy,
    uint8_t* __restrict__ dst_fp4, uint8_t* __restrict__ dst_sf) {
    const int t = int(blockIdx.x);
    if (t >= blk_len) return;
    const int kb = int(threadIdx.x);
    const int c0 = kb << 4;
    const int groups = hidden_size / group_size;
    const int g = c0 / group_size;
    const size_t dyn_row_stride = size_t(2) * size_t(kernel_size) * size_t(groups);
    const size_t dyn_phase_off = size_t(phase) * size_t(kernel_size) * size_t(groups);
    const size_t base_phase_off = size_t(phase) * size_t(kernel_size) * size_t(hidden_size);

    zf_pdl_wait();

    float v[16];
    float4* r4 = reinterpret_cast<float4*>(residual_io + size_t(t) * size_t(hidden_size) + c0);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 rv = r4[q];
        v[q * 4 + 0] = rv.x;
        v[q * 4 + 1] = rv.y;
        v[q * 4 + 2] = rv.z;
        v[q * 4 + 3] = rv.w;
    }
    for (int off = 0; off < kernel_size; ++off) {
        if (t >= off) {
            const float dw = dyn_proj[size_t(t) * dyn_row_stride + dyn_phase_off + size_t(off) * size_t(groups) + g];
            const float4* x4 = reinterpret_cast<const float4*>(x + size_t(t - off) * size_t(hidden_size) + c0);
            const float4* b4 = reinterpret_cast<const float4*>(base_kernel + base_phase_off + size_t(off) * size_t(hidden_size) + c0);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 xv = x4[q];
                const float4 bv = b4[q];
                v[q * 4 + 0] = fmaf(bv.x + dw, xv.x, v[q * 4 + 0]);
                v[q * 4 + 1] = fmaf(bv.y + dw, xv.y, v[q * 4 + 1]);
                v[q * 4 + 2] = fmaf(bv.z + dw, xv.z, v[q * 4 + 2]);
                v[q * 4 + 3] = fmaf(bv.w + dw, xv.w, v[q * 4 + 3]);
            }
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        r4[q] = make_float4(v[q * 4 + 0], v[q * 4 + 1], v[q * 4 + 2], v[q * 4 + 3]);
    }

    if (t < norm_row_start) {
        __syncthreads();
        zf_pdl_trigger();
        return;
    }

    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) ss = fmaf(v[i], v[i], ss);
    ss = warp_sum(ss);
    __shared__ float sm_sum[8];
    const int lane = kb & (kWarp - 1);
    const int warp = kb >> 5;
    if (lane == 0) sm_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        const int n_warps = int(blockDim.x) >> 5;
        float b = (lane < n_warps) ? sm_sum[lane] : 0.0f;
        b = warp_sum(b);
        if (lane == 0) sm_sum[0] = rsqrtf(b / float(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_rms = sm_sum[0];

    const float4* w4 = reinterpret_cast<const float4*>(norm_w + c0);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float4 ww = w4[q];
        v[q * 4 + 0] *= inv_rms * (ww.x + w_off);
        v[q * 4 + 1] *= inv_rms * (ww.y + w_off);
        v[q * 4 + 2] *= inv_rms * (ww.z + w_off);
        v[q * 4 + 3] *= inv_rms * (ww.w + w_off);
    }

    const int out_r = t - norm_row_start;
    if (y_opt != nullptr) {
        float4* y4 = reinterpret_cast<float4*>(y_opt + size_t(out_r) * size_t(ldy) + c0);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            y4[q] = make_float4(v[q * 4 + 0], v[q * 4 + 1], v[q * 4 + 2], v[q * 4 + 3]);
        }
    }
    spec_nvfp4_quant_16_store(v, out_r, kb, hidden_size, dst_fp4, dst_sf);
    __syncthreads();
    zf_pdl_trigger();
}

int zf_dflash2_dyn_conv_residual_rmsnorm_nvfp4(
    const float* x, const float* dyn_proj, const float* base_kernel,
    int blk_len, int hidden_size, int kernel_size, int group_size, int phase,
    float* residual_io,
    const float* norm_w, float w_off, float eps, int norm_row_start,
    float* y_opt, int ldy, uint8_t* dst_fp4, uint8_t* dst_sf,
    cudaStream_t stream) {
    if (blk_len <= 0 || hidden_size <= 0 || kernel_size <= 0 || group_size <= 0) return 0;
    const int threads = hidden_size >> 4;
    if ((hidden_size & 511) != 0 || (group_size & 15) != 0 || threads <= 0 || threads > 256 ||
        norm_row_start < 0 || norm_row_start >= blk_len || !residual_io || !norm_w || !dst_fp4 || !dst_sf ||
        (y_opt && (ldy & 3) != 0) ||
        (((uintptr_t)x | (uintptr_t)base_kernel | (uintptr_t)residual_io | (uintptr_t)norm_w |
          (uintptr_t)y_opt | (uintptr_t)dst_fp4) & 15u) != 0u) {
        return (int)cudaErrorInvalidValue;
    }
    zf_launch_pdl(blk_len, threads, 0, stream, dflash2_dyn_conv_residual_rmsnorm_nvfp4_kernel,
        x, dyn_proj, base_kernel, blk_len, hidden_size, kernel_size, group_size, phase,
        residual_io, norm_w, w_off, eps, norm_row_start, y_opt, ldy, dst_fp4, dst_sf);
    return cudaGetLastError();
}

// Append `n_new` FP32 K/V rows (`[n_new, kv_dim]`) into a constant-size rotating BF16 ring buffer
// (`[ring_cap, kv_dim]`), writing row `r` at slot `(write_pos + r) % ring_cap`.
static __global__ void dflash2_ring_append_bf16_kernel(
    const float* k_src, const float* v_src, int n_new, int kv_dim,
    int ring_cap, int write_pos, uint16_t* k_ring, uint16_t* v_ring) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_new * kv_dim;
    if (idx >= total) return;
    const int r = idx / kv_dim;
    const int c = idx % kv_dim;
    const int slot = (write_pos + r) % ring_cap;
    const size_t dst_off = size_t(slot) * size_t(kv_dim) + c;
    const __nv_bfloat16 kb = __float2bfloat16_rn(k_src[idx]);
    const __nv_bfloat16 vb = __float2bfloat16_rn(v_src[idx]);
    k_ring[dst_off] = *reinterpret_cast<const uint16_t*>(&kb);
    v_ring[dst_off] = *reinterpret_cast<const uint16_t*>(&vb);
}

int zf_dflash2_ring_append_bf16(const float* k_src, const float* v_src, int n_new, int kv_dim,
                                int ring_cap, int write_pos, uint16_t* k_ring, uint16_t* v_ring,
                                cudaStream_t stream) {
    if (n_new <= 0 || kv_dim <= 0 || ring_cap <= 0) return 0;
    const int total = n_new * kv_dim;
    dflash2_ring_append_bf16_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        k_src, v_src, n_new, kv_dim, ring_cap, write_pos, k_ring, v_ring);
    return cudaGetLastError();
}

// Exact DFlash-2 SWA-2048 GQA attention reading a constant-size rotating BF16 context KV ring
// (`ctx_len <= ring_cap`, oldest element at `ring_start`) concatenated with FP32 proposal block K/V.
// Mask matches upstream DFlash2Attention:
//   context `i in [0, ctx_len)` visible to query `s` iff `(ctx_len + s) - i < sliding_window`
//   proposal `j in [0, blk_len)` visible to query `s` iff `!is_causal || j <= s`.
static __global__ void dflash2_swa_attn_bf16_kernel(
    const float* q_blk, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
    int ring_cap, int ring_start, int ctx_len, int sliding_window, int is_causal,
    const float* k_blk, const float* v_blk, int blk_len,
    int Hq, int Hkv, int dim, float scale, float* out) {
    constexpr int kMaxParts = 8;
    const int s = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (s >= blk_len || h >= Hq) return;
    const int kh = h / (Hq / Hkv);
    const int kv_stride = Hkv * dim;
    const int q_stride = Hq * dim;
    const float* q_row = q_blk + size_t(s) * q_stride + size_t(h) * dim;

    float qv[kMaxParts];
    float acc[kMaxParts];
    const int n_parts = (dim + kWarp - 1) / kWarp;
    for (int p = 0; p < n_parts; ++p) {
        const int i = p * kWarp + lane;
        qv[p] = i < dim ? q_row[i] : 0.0f;
        acc[p] = 0.0f;
    }

    float row_max = -1e30f;
    float row_sum = 0.0f;
    const bool pow2_cap = (ring_cap > 0) && ((ring_cap & (ring_cap - 1)) == 0);
    const int ring_mask = ring_cap - 1;
    const int ctx_first = (sliding_window > 0) ? max(0, (ctx_len + s) - (sliding_window - 1)) : 0;
    for (int ci = ctx_first; ci < ctx_len; ++ci) {
        const int rslot = pow2_cap ? ((ring_start + ci) & ring_mask) : ((ring_start + ci) % ring_cap);
        const uint16_t* kr = k_ctx_ring + size_t(rslot) * kv_stride + size_t(kh) * dim;
        const uint16_t* vr = v_ctx_ring + size_t(rslot) * kv_stride + size_t(kh) * dim;
        float dot = 0.0f;
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) {
                const float kv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&kr[i]));
                dot = fmaf(qv[p], kv, dot);
            }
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
        alpha = __shfl_sync(0xffffffffu, alpha, 0);
        beta = __shfl_sync(0xffffffffu, beta, 0);
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) {
                const float vv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vr[i]));
                acc[p] = fmaf(beta, vv, acc[p] * alpha);
            }
        }
    }

    const int blk_end = is_causal ? (s + 1) : blk_len;
    for (int j = 0; j < blk_end; ++j) {
        const float* kr = k_blk + size_t(j) * kv_stride + size_t(kh) * dim;
        const float* vr = v_blk + size_t(j) * kv_stride + size_t(kh) * dim;
        float dot = 0.0f;
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) dot = fmaf(qv[p], kr[i], dot);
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
        alpha = __shfl_sync(0xffffffffu, alpha, 0);
        beta = __shfl_sync(0xffffffffu, beta, 0);
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) acc[p] = fmaf(beta, vr[i], acc[p] * alpha);
        }
    }

    row_sum = __shfl_sync(0xffffffffu, row_sum, 0);
    const float inv = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
    float* dst = out + size_t(s) * q_stride + size_t(h) * dim;
    for (int p = 0; p < n_parts; ++p) {
        const int i = p * kWarp + lane;
        if (i < dim) dst[i] = acc[p] * inv;
    }
}

// Mission #26: GQA-tiled vectorized DFlash-2 SWA attention for dim == 128.
// One CTA per `(s, kh)` with `blockDim = (32, gqa)` stages `kTile = 16` BF16 KV rows once into
// shared memory via 128-bit `uint4` loads, cutting global KV traffic by `gqa` (8x on Qwen4 DFlash-2)
// and replacing `% ring_cap` with a bitmask for power-of-2 ring capacities (exact FP32 online softmax).
template <bool kIndirect, bool kEmitNvfp4>
static __global__ void dflash2_swa_attn_bf16_d128_gqa_kernel(
    const float* q_blk, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
    int ring_cap, int ring_start_arg, int ctx_len_arg, const int32_t* ring_meta_dev,
    int sliding_window, int is_causal,
    const float* k_blk, const float* v_blk, int blk_len,
    int Hq, int Hkv, float scale, float* out, uint8_t* dst_fp4, uint8_t* dst_sf) {
    constexpr int kDim = 128;
    constexpr int kTile = 16;
    __shared__ __nv_bfloat16 s_k[kTile][kDim];
    __shared__ __nv_bfloat16 s_v[kTile][kDim];

    const int s = blockIdx.x;
    const int kh = blockIdx.y;
    const int lane = threadIdx.x;
    const int wy = threadIdx.y;
    const int gqa = blockDim.y;
    const int h = kh * gqa + wy;
    if (s >= blk_len || kh >= Hkv || h >= Hq) return;

    if constexpr (kEmitNvfp4) {
        zf_pdl_wait();
    }

    const int ring_start = kIndirect ? ring_meta_dev[0] : ring_start_arg;
    const int ctx_len = kIndirect ? ring_meta_dev[1] : ctx_len_arg;
    const int kv_stride = Hkv * kDim;
    const int q_stride = Hq * kDim;
    const float* q_row = q_blk + size_t(s) * q_stride + size_t(h) * kDim;
    const float4 q4 = reinterpret_cast<const float4*>(q_row)[lane];
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    float row_max = -1e30f;
    float row_sum = 0.0f;
    const bool pow2_cap = (ring_cap > 0) && ((ring_cap & (ring_cap - 1)) == 0);
    const int ring_mask = ring_cap - 1;
    const int ctx_first = (sliding_window > 0) ? max(0, (ctx_len + s) - (sliding_window - 1)) : 0;
    const int tid = wy * kWarp + lane;
    const int total_threads = gqa * kWarp;

    for (int ci0 = ctx_first; ci0 < ctx_len; ci0 += kTile) {
        const int tile_len = min(kTile, ctx_len - ci0);
        const int n_vec8 = tile_len * (kDim / 8);
        for (int idx = tid; idx < n_vec8; idx += total_threads) {
            const int r = idx >> 4;
            const int c8 = idx & 15;
            const int ci = ci0 + r;
            const int rslot = pow2_cap ? ((ring_start + ci) & ring_mask) : ((ring_start + ci) % ring_cap);
            const size_t base = size_t(rslot) * kv_stride + size_t(kh) * kDim;
            reinterpret_cast<uint4*>(s_k[r])[c8] = reinterpret_cast<const uint4*>(k_ctx_ring + base)[c8];
            reinterpret_cast<uint4*>(s_v[r])[c8] = reinterpret_cast<const uint4*>(v_ctx_ring + base)[c8];
        }
        __syncthreads();

        for (int r = 0; r < tile_len; ++r) {
            const uint2 k2 = reinterpret_cast<const uint2*>(&s_k[r][lane * 4])[0];
            const float2 kf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k2.x));
            const float2 kf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&k2.y));
            float dot = fmaf(q4.x, kf0.x, 0.0f);
            dot = fmaf(q4.y, kf0.y, dot);
            dot = fmaf(q4.z, kf1.x, dot);
            dot = fmaf(q4.w, kf1.y, dot);
            dot = warp_sum(dot) * scale;
            float alpha = 0.0f, beta = 0.0f;
            if (lane == 0) {
                const float next_max = fmaxf(row_max, dot);
                alpha = expf(row_max - next_max);
                beta = expf(dot - next_max);
                row_sum = row_sum * alpha + beta;
                row_max = next_max;
            }
            alpha = __shfl_sync(0xffffffffu, alpha, 0);
            beta = __shfl_sync(0xffffffffu, beta, 0);
            const uint2 v2 = reinterpret_cast<const uint2*>(&s_v[r][lane * 4])[0];
            const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.x));
            const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v2.y));
            a0 = fmaf(beta, vf0.x, a0 * alpha);
            a1 = fmaf(beta, vf0.y, a1 * alpha);
            a2 = fmaf(beta, vf1.x, a2 * alpha);
            a3 = fmaf(beta, vf1.y, a3 * alpha);
        }
        __syncthreads();
    }

    const int blk_end = is_causal ? (s + 1) : blk_len;
    for (int j = 0; j < blk_end; ++j) {
        const float* kr = k_blk + size_t(j) * kv_stride + size_t(kh) * kDim;
        const float* vr = v_blk + size_t(j) * kv_stride + size_t(kh) * kDim;
        const float4 k4 = reinterpret_cast<const float4*>(kr)[lane];
        float dot = fmaf(q4.x, k4.x, 0.0f);
        dot = fmaf(q4.y, k4.y, dot);
        dot = fmaf(q4.z, k4.z, dot);
        dot = fmaf(q4.w, k4.w, dot);
        dot = warp_sum(dot) * scale;
        float alpha = 0.0f, beta = 0.0f;
        if (lane == 0) {
            const float next_max = fmaxf(row_max, dot);
            alpha = expf(row_max - next_max);
            beta = expf(dot - next_max);
            row_sum = row_sum * alpha + beta;
            row_max = next_max;
        }
        alpha = __shfl_sync(0xffffffffu, alpha, 0);
        beta = __shfl_sync(0xffffffffu, beta, 0);
        const float4 v4 = reinterpret_cast<const float4*>(vr)[lane];
        a0 = fmaf(beta, v4.x, a0 * alpha);
        a1 = fmaf(beta, v4.y, a1 * alpha);
        a2 = fmaf(beta, v4.z, a2 * alpha);
        a3 = fmaf(beta, v4.w, a3 * alpha);
    }

    row_sum = __shfl_sync(0xffffffffu, row_sum, 0);
    const float inv = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
    const float o0 = a0 * inv;
    const float o1 = a1 * inv;
    const float o2 = a2 * inv;
    const float o3 = a3 * inv;
    if (out != nullptr) {
        float* dst = out + size_t(s) * q_stride + size_t(h) * kDim;
        reinterpret_cast<float4*>(dst)[lane] = make_float4(o0, o1, o2, o3);
    }
    if constexpr (kEmitNvfp4) {
        // 4 contiguous lanes (`lane & ~3`) hold 16 contiguous channels = 1 exact NVFP4 block,
        // enabling a zero-smem 2-shuffle block-max reduction and direct E2M1 + UE4M3 scale write.
        float bmax = fmaxf(fmaxf(fabsf(o0), fabsf(o1)), fmaxf(fabsf(o2), fabsf(o3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        constexpr float INV_6_XG = 1.0f / (6.0f * kSpecNvfp4XGlobal);
        const __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(bmax * INV_6_XG, __NV_SATFINITE, __NV_E4M3);
        const float s_real = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3)) * kSpecNvfp4XGlobal;
        const float inv_s = (s_real > 1e-12f) ? (1.0f / s_real) : 0.0f;

        const int kb = h * (kDim >> 4) + (lane >> 2);
        const int kb_tiles = ((q_stride >> 4) + 3) >> 2;
        if ((lane & 3) == 0) {
            dst_sf[spec_nvfp4_sf_swizzle_offset(s, kb, kb_tiles)] = uint8_t(s_u8);
        }
        const uint8_t b0 = uint8_t(__nv_cvt_float2_to_fp4x2(
            make_float2(o0 * inv_s, o1 * inv_s), __NV_E2M1, cudaRoundNearest));
        const uint8_t b1 = uint8_t(__nv_cvt_float2_to_fp4x2(
            make_float2(o2 * inv_s, o3 * inv_s), __NV_E2M1, cudaRoundNearest));
        const uint16_t packed2 = uint16_t(b0) | (uint16_t(b1) << 8);
        uint16_t* fp4_row = reinterpret_cast<uint16_t*>(
            dst_fp4 + size_t(s) * size_t(q_stride >> 1) + size_t(h) * size_t(kDim >> 1));
        fp4_row[lane] = packed2;
        __syncthreads();
        zf_pdl_trigger();
    }
}

static inline bool dflash2_swa_can_use_d128_gqa(
    const float* q_blk, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
    const float* k_blk, const float* v_blk, const float* out,
    int Hq, int Hkv, int dim) {
    if (dim != 128 || Hkv <= 0 || Hq <= 0 || (Hq % Hkv) != 0) return false;
    const int gqa = Hq / Hkv;
    if (gqa < 1 || gqa > 16) return false;
    return (((uintptr_t)q_blk | (uintptr_t)k_ctx_ring | (uintptr_t)v_ctx_ring
             | (uintptr_t)k_blk | (uintptr_t)v_blk | (uintptr_t)out) & 15u) == 0u;
}

int zf_dflash2_swa_attn_bf16(const float* q_blk, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
                             int ring_cap, int ring_start, int ctx_len, int sliding_window, int is_causal,
                             const float* k_blk, const float* v_blk, int blk_len,
                             int Hq, int Hkv, int dim, float scale, float* out, cudaStream_t stream) {
    if (blk_len <= 0 || Hq <= 0 || dim <= 0) return 0;
    if (dflash2_swa_can_use_d128_gqa(q_blk, k_ctx_ring, v_ctx_ring, k_blk, v_blk, out, Hq, Hkv, dim)) {
        const int gqa = Hq / Hkv;
        dflash2_swa_attn_bf16_d128_gqa_kernel<false, false><<<dim3(blk_len, Hkv), dim3(kWarp, gqa), 0, stream>>>(
            q_blk, k_ctx_ring, v_ctx_ring, ring_cap, ring_start, ctx_len, nullptr, sliding_window, is_causal,
            k_blk, v_blk, blk_len, Hq, Hkv, scale, out, nullptr, nullptr);
        return cudaGetLastError();
    }
    dflash2_swa_attn_bf16_kernel<<<dim3(blk_len, Hq), kWarp, 0, stream>>>(
        q_blk, k_ctx_ring, v_ctx_ring, ring_cap, ring_start, ctx_len, sliding_window, is_causal,
        k_blk, v_blk, blk_len, Hq, Hkv, dim, scale, out);
    return cudaGetLastError();
}

// Mission #16: Device-indirect `[ring_start, ctx_len]` variant so the entire 5-layer DFlash-2
// forward pass is 100% CUDA-graph-capturable across advancing ring positions.
static __global__ void dflash2_swa_attn_bf16_indirect_kernel(
    const float* q_blk, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
    int ring_cap, const int32_t* ring_meta_dev, int sliding_window, int is_causal,
    const float* k_blk, const float* v_blk, int blk_len,
    int Hq, int Hkv, int dim, float scale, float* out) {
    constexpr int kMaxParts = 8;
    const int s = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (s >= blk_len || h >= Hq) return;
    const int ring_start = ring_meta_dev[0];
    const int ctx_len = ring_meta_dev[1];
    const int kh = h / (Hq / Hkv);
    const int kv_stride = Hkv * dim;
    const int q_stride = Hq * dim;
    const float* q_row = q_blk + size_t(s) * q_stride + size_t(h) * dim;

    float qv[kMaxParts];
    float acc[kMaxParts];
    const int n_parts = (dim + kWarp - 1) / kWarp;
    for (int p = 0; p < n_parts; ++p) {
        const int i = p * kWarp + lane;
        qv[p] = i < dim ? q_row[i] : 0.0f;
        acc[p] = 0.0f;
    }

    float row_max = -1e30f;
    float row_sum = 0.0f;
    const bool pow2_cap = (ring_cap > 0) && ((ring_cap & (ring_cap - 1)) == 0);
    const int ring_mask = ring_cap - 1;
    const int ctx_first = (sliding_window > 0) ? max(0, (ctx_len + s) - (sliding_window - 1)) : 0;
    for (int ci = ctx_first; ci < ctx_len; ++ci) {
        const int rslot = pow2_cap ? ((ring_start + ci) & ring_mask) : ((ring_start + ci) % ring_cap);
        const uint16_t* kr = k_ctx_ring + size_t(rslot) * kv_stride + size_t(kh) * dim;
        const uint16_t* vr = v_ctx_ring + size_t(rslot) * kv_stride + size_t(kh) * dim;
        float dot = 0.0f;
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) {
                const float kv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&kr[i]));
                dot = fmaf(qv[p], kv, dot);
            }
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
        alpha = __shfl_sync(0xffffffffu, alpha, 0);
        beta = __shfl_sync(0xffffffffu, beta, 0);
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) {
                const float vv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vr[i]));
                acc[p] = fmaf(beta, vv, acc[p] * alpha);
            }
        }
    }

    const int blk_end = is_causal ? (s + 1) : blk_len;
    for (int j = 0; j < blk_end; ++j) {
        const float* kr = k_blk + size_t(j) * kv_stride + size_t(kh) * dim;
        const float* vr = v_blk + size_t(j) * kv_stride + size_t(kh) * dim;
        float dot = 0.0f;
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) dot = fmaf(qv[p], kr[i], dot);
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
        alpha = __shfl_sync(0xffffffffu, alpha, 0);
        beta = __shfl_sync(0xffffffffu, beta, 0);
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) acc[p] = fmaf(beta, vr[i], acc[p] * alpha);
        }
    }

    row_sum = __shfl_sync(0xffffffffu, row_sum, 0);
    const float inv = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
    float* dst = out + size_t(s) * q_stride + size_t(h) * dim;
    for (int p = 0; p < n_parts; ++p) {
        const int i = p * kWarp + lane;
        if (i < dim) dst[i] = acc[p] * inv;
    }
}

int zf_dflash2_swa_attn_bf16_indirect(const float* q_blk, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
                                      int ring_cap, const int32_t* ring_meta_dev, int sliding_window, int is_causal,
                                      const float* k_blk, const float* v_blk, int blk_len,
                                      int Hq, int Hkv, int dim, float scale, float* out, cudaStream_t stream) {
    if (blk_len <= 0 || Hq <= 0 || dim <= 0) return 0;
    if (dflash2_swa_can_use_d128_gqa(q_blk, k_ctx_ring, v_ctx_ring, k_blk, v_blk, out, Hq, Hkv, dim)) {
        const int gqa = Hq / Hkv;
        dflash2_swa_attn_bf16_d128_gqa_kernel<true, false><<<dim3(blk_len, Hkv), dim3(kWarp, gqa), 0, stream>>>(
            q_blk, k_ctx_ring, v_ctx_ring, ring_cap, 0, 0, ring_meta_dev, sliding_window, is_causal,
            k_blk, v_blk, blk_len, Hq, Hkv, scale, out, nullptr, nullptr);
        return cudaGetLastError();
    }
    dflash2_swa_attn_bf16_indirect_kernel<<<dim3(blk_len, Hq), kWarp, 0, stream>>>(
        q_blk, k_ctx_ring, v_ctx_ring, ring_cap, ring_meta_dev, sliding_window, is_causal,
        k_blk, v_blk, blk_len, Hq, Hkv, dim, scale, out);
    return cudaGetLastError();
}

int zf_dflash2_swa_attn_bf16_indirect_nvfp4(const float* q_blk, const uint16_t* k_ctx_ring,
                                            const uint16_t* v_ctx_ring, int ring_cap,
                                            const int32_t* ring_meta_dev, int sliding_window,
                                            int is_causal, const float* k_blk, const float* v_blk,
                                            int blk_len, int Hq, int Hkv, int dim, float scale,
                                            float* out_opt, uint8_t* dst_fp4, uint8_t* dst_sf,
                                            cudaStream_t stream) {
    if (blk_len <= 0 || Hq <= 0 || dim <= 0) return 0;
    if (!dst_fp4 || !dst_sf || (((uintptr_t)dst_fp4 & 15u) != 0u) ||
        !dflash2_swa_can_use_d128_gqa(q_blk, k_ctx_ring, v_ctx_ring, k_blk, v_blk, out_opt, Hq, Hkv, dim)) {
        return (int)cudaErrorInvalidValue;
    }
    const int gqa = Hq / Hkv;
    zf_launch_pdl(dim3(blk_len, Hkv), dim3(kWarp, gqa), 0, stream,
        dflash2_swa_attn_bf16_d128_gqa_kernel<true, true>,
        q_blk, k_ctx_ring, v_ctx_ring, ring_cap, 0, 0, ring_meta_dev, sliding_window, is_causal,
        k_blk, v_blk, blk_len, Hq, Hkv, scale, out_opt, dst_fp4, dst_sf);
    return cudaGetLastError();
}

// Low-rank Markov pairwise candidate selector edge scoring (`rank = 256`, `top_k = 16`):
//   out_scores[c] = unary_logits[c] + sum_{r=0..rank-1} pred_cb[pred_id, r] * h_proj[r] * succ_cb[cand_ids[c], r]
// One warp per candidate `c in [0, top_k)`.
static __global__ void dflash2_markov_edge_scores_kernel(
    int32_t pred_id, const int32_t* cand_ids, const float* unary_logits,
    const float* h_proj, const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
    int top_k, int rank, float* out_scores) {
    const int c = blockIdx.x;
    const int lane = threadIdx.x;
    if (c >= top_k) return;
    const int32_t cid = cand_ids[c];
    const uint16_t* pr = pred_cb_bf16 + size_t(pred_id) * size_t(rank);
    const uint16_t* sr = succ_cb_bf16 + size_t(cid) * size_t(rank);
    float acc = 0.0f;
    for (int r = lane; r < rank; r += kWarp) {
        const float pv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&pr[r]));
        const float sv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sr[r]));
        acc = fmaf(pv * h_proj[r], sv, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out_scores[c] = unary_logits[c] + acc;
    }
}

int zf_dflash2_markov_edge_scores(int32_t pred_id, const int32_t* cand_ids, const float* unary_logits,
                                  const float* h_proj, const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
                                  int top_k, int rank, float* out_scores, cudaStream_t stream) {
    if (top_k <= 0 || rank <= 0) return 0;
    dflash2_markov_edge_scores_kernel<<<top_k, kWarp, 0, stream>>>(
        pred_id, cand_ids, unary_logits, h_proj, pred_cb_bf16, succ_cb_bf16, top_k, rank, out_scores);
    return cudaGetLastError();
}

// Single-launch, zero-intermediate-sync GPU DFlash-2 Markov chain sampler (`gamma` positions across
// up to 16 warps in parallel: 1 warp per candidate `c`, shared `s_ph[r] = pred_cb[pred_id, r] * hp[r]`).
// Eliminates `gamma` CPU-GPU host round-trips per draft step while preserving exact stochastic
// sampling (`temperature >= 0.6`) and returning exact `out_probs[gamma, top_k]` for lossless verification.
static __global__ void dflash2_markov_sample_chain_kernel(
    int32_t anchor_id, int gamma, int top_k, int rank, float inv_temp, float out_mul,
    const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
    const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16, const float* uniforms,
    int32_t* out_tokens, float* out_probs) {
    constexpr int kMaxTopK = 64;
    constexpr int kMaxSharedRank = 512;
    __shared__ float s_scores[kMaxTopK];
    __shared__ float s_ph[kMaxSharedRank];
    __shared__ int32_t s_next_pred;
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1);
    const int warp = tid / kWarp;
    const int n_warps = blockDim.x / kWarp;
    const int eff_k = top_k < kMaxTopK ? top_k : kMaxTopK;
    const bool use_shared_ph = rank <= kMaxSharedRank;
    const bool vec4_succ = use_shared_ph && ((rank & 3) == 0) && (((uintptr_t)succ_cb_bf16 & 7u) == 0u);
    int32_t pred_id = anchor_id;

    for (int pos = 0; pos < gamma; ++pos) {
        const int32_t* cids = cand_ids_all + size_t(pos) * size_t(top_k);
        const float* uvals = unary_logits_all + size_t(pos) * size_t(top_k);
        const float* hp = h_proj_all + size_t(pos) * size_t(rank);
        const uint16_t* pr = pred_cb_bf16 + size_t(pred_id) * size_t(rank);

        if (use_shared_ph) {
            for (int r = tid; r < rank; r += blockDim.x) {
                const float pv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&pr[r]));
                s_ph[r] = pv * hp[r];
            }
            __syncthreads();
        }

        for (int c = warp; c < eff_k; c += n_warps) {
            const int32_t cid = cids[c];
            const uint16_t* sr = succ_cb_bf16 + size_t(cid) * size_t(rank);
            float acc = 0.0f;
            if (vec4_succ) {
                const int n4 = rank >> 2;
                for (int r4 = lane; r4 < n4; r4 += kWarp) {
                    const uint2 sv4 = reinterpret_cast<const uint2*>(sr)[r4];
                    const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv4.x));
                    const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv4.y));
                    const int base = r4 << 2;
                    acc = fmaf(s_ph[base], s0.x, acc);
                    acc = fmaf(s_ph[base + 1], s0.y, acc);
                    acc = fmaf(s_ph[base + 2], s1.x, acc);
                    acc = fmaf(s_ph[base + 3], s1.y, acc);
                }
            } else if (use_shared_ph) {
                for (int r = lane; r < rank; r += kWarp) {
                    const float sv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sr[r]));
                    acc = fmaf(s_ph[r], sv, acc);
                }
            } else {
                for (int r = lane; r < rank; r += kWarp) {
                    const float pv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&pr[r]));
                    const float sv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sr[r]));
                    acc = fmaf(pv * hp[r], sv, acc);
                }
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                s_scores[c] = (uvals[c] + acc) * out_mul * inv_temp;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float max_s = -1e30f;
            for (int c = 0; c < eff_k; ++c) {
                if (s_scores[c] > max_s) max_s = s_scores[c];
            }
            double z = 0.0;
            for (int c = 0; c < eff_k; ++c) {
                const double e = exp(double(s_scores[c] - max_s));
                s_scores[c] = float(e);
                z += e;
            }
            const float inv_z = z > 0.0 ? float(1.0 / z) : (1.0f / float(eff_k));
            float* dst_p = out_probs + size_t(pos) * size_t(top_k);
            const float u = fminf(fmaxf(uniforms[pos], 0.0f), 1.0f - 1e-7f);
            float cdf = 0.0f;
            int chosen = eff_k - 1;
            bool picked = false;
            for (int c = 0; c < eff_k; ++c) {
                const float p = s_scores[c] * inv_z;
                dst_p[c] = p;
                cdf += p;
                if (!picked && u < cdf) {
                    chosen = c;
                    picked = true;
                }
            }
            for (int c = eff_k; c < top_k; ++c) {
                dst_p[c] = 0.0f;
            }
            const int32_t next_pred = cids[chosen];
            out_tokens[pos] = next_pred;
            s_next_pred = next_pred;
        }
        __syncthreads();
        pred_id = s_next_pred;
    }
}

int zf_dflash2_markov_sample_chain(int32_t anchor_id, int gamma, int top_k, int rank, float inv_temp, float out_mul,
                                   const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
                                   const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16, const float* uniforms,
                                   int32_t* out_tokens, float* out_probs, cudaStream_t stream) {
    if (gamma <= 0 || top_k <= 0 || rank <= 0) return 0;
    const int n_warps = min(max(top_k, 1), 16);
    dflash2_markov_sample_chain_kernel<<<1, n_warps * kWarp, 0, stream>>>(
        anchor_id, gamma, top_k, rank, inv_temp, out_mul, cand_ids_all, unary_logits_all, h_proj_all,
        pred_cb_bf16, succ_cb_bf16, uniforms, out_tokens, out_probs);
    return cudaGetLastError();
}

// ======================================================================================
// 4. Zero Entropy SpecDec (arXiv:2612.25280) + FlashSampling (arXiv:2603.15854) Kernels
// ======================================================================================

// Counter-based SplitMix64 Gumbel(0,1) matching Rust `ze_gumbel(seed, pos, vocab_id)` bit-for-bit.
static __device__ __forceinline__ float ze_gumbel_f32(uint64_t seed, uint64_t pos, uint32_t vocab_id) {
    uint64_t x = seed ^ (pos * 0x9E3779B97F4A7C15ULL) ^ (uint64_t(vocab_id) * 0xBF58476D1CE4E5B9ULL);
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    const double u = double((x >> 40) + 1ULL) / 16777218.0;
    return float(-log(-log(u)));
}

// Single-launch GPU DFlash-2 Markov chain sampler coupled to the Zero Entropy fixed random tape
// `ze_gumbel_f32(seed, base_pos + 1 + pos, cand_id)`. Parallelized across up to 16 warps (1 warp
// per candidate) with shared `s_ph` staging while keeping exact bit-for-bit softmax/top-p/Gumbel-Max.
static __device__ __forceinline__ void dflash2_markov_sample_chain_ze_impl(
    int32_t anchor_id, int gamma, int top_k, int rank, float inv_temp, float out_mul, float top_p,
    uint64_t seed, uint64_t base_pos,
    const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
    const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
    int32_t* out_tokens, float* out_probs) {
    constexpr int kMaxTopK = 64;
    constexpr int kMaxSharedRank = 512;
    __shared__ float s_scores[kMaxTopK];
    __shared__ float s_ph[kMaxSharedRank];
    __shared__ int32_t s_next_pred;
    const int tid = threadIdx.x;
    const int lane = tid & (kWarp - 1);
    const int warp = tid / kWarp;
    const int n_warps = blockDim.x / kWarp;
    const int eff_k = top_k < kMaxTopK ? top_k : kMaxTopK;
    const bool use_shared_ph = rank <= kMaxSharedRank;
    const bool vec4_succ = use_shared_ph && ((rank & 3) == 0) && (((uintptr_t)succ_cb_bf16 & 7u) == 0u);
    int32_t pred_id = anchor_id;

    for (int pos = 0; pos < gamma; ++pos) {
        const int32_t* cids = cand_ids_all + size_t(pos) * size_t(top_k);
        const float* uvals = unary_logits_all + size_t(pos) * size_t(top_k);
        const float* hp = h_proj_all + size_t(pos) * size_t(rank);
        const uint16_t* pr = pred_cb_bf16 + size_t(pred_id) * size_t(rank);

        if (use_shared_ph) {
            for (int r = tid; r < rank; r += blockDim.x) {
                const float pv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&pr[r]));
                s_ph[r] = pv * hp[r];
            }
            __syncthreads();
        }

        for (int c = warp; c < eff_k; c += n_warps) {
            const int32_t cid = cids[c];
            const uint16_t* sr = succ_cb_bf16 + size_t(cid) * size_t(rank);
            float acc = 0.0f;
            if (vec4_succ) {
                const int n4 = rank >> 2;
                for (int r4 = lane; r4 < n4; r4 += kWarp) {
                    const uint2 sv4 = reinterpret_cast<const uint2*>(sr)[r4];
                    const float2 s0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv4.x));
                    const float2 s1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sv4.y));
                    const int base = r4 << 2;
                    acc = fmaf(s_ph[base], s0.x, acc);
                    acc = fmaf(s_ph[base + 1], s0.y, acc);
                    acc = fmaf(s_ph[base + 2], s1.x, acc);
                    acc = fmaf(s_ph[base + 3], s1.y, acc);
                }
            } else if (use_shared_ph) {
                for (int r = lane; r < rank; r += kWarp) {
                    const float sv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sr[r]));
                    acc = fmaf(s_ph[r], sv, acc);
                }
            } else {
                for (int r = lane; r < rank; r += kWarp) {
                    const float pv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&pr[r]));
                    const float sv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sr[r]));
                    acc = fmaf(pv * hp[r], sv, acc);
                }
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                s_scores[c] = (uvals[c] + acc) * out_mul * inv_temp;
            }
        }
        __syncthreads();

        if (tid == 0) {
            float max_s = -1e30f;
            for (int c = 0; c < eff_k; ++c) {
                if (s_scores[c] > max_s) max_s = s_scores[c];
            }
            double z = 0.0;
            for (int c = 0; c < eff_k; ++c) {
                const double e = exp(double(s_scores[c] - max_s));
                s_scores[c] = float(e);
                z += e;
            }
            const float inv_z = z > 0.0 ? float(1.0 / z) : (1.0f / float(eff_k));
            for (int c = 0; c < eff_k; ++c) {
                s_scores[c] *= inv_z;
            }
            if (top_p > 0.0f && top_p < 1.0f && eff_k > 1) {
                int ord[kMaxTopK];
                for (int c = 0; c < eff_k; ++c) ord[c] = c;
                for (int i = 1; i < eff_k; ++i) {
                    const int key = ord[i];
                    const float kv = s_scores[key];
                    int j = i - 1;
                    while (j >= 0 && s_scores[ord[j]] < kv) {
                        ord[j + 1] = ord[j];
                        --j;
                    }
                    ord[j + 1] = key;
                }
                float cum = 0.0f;
                int keep = eff_k;
                for (int i = 0; i < eff_k; ++i) {
                    cum += s_scores[ord[i]];
                    if (cum >= top_p) {
                        keep = i + 1;
                        break;
                    }
                }
                for (int i = keep; i < eff_k; ++i) {
                    s_scores[ord[i]] = 0.0f;
                }
                if (cum > 0.0f) {
                    const float renorm = 1.0f / cum;
                    for (int i = 0; i < keep; ++i) {
                        s_scores[ord[i]] *= renorm;
                    }
                }
            }
            float* dst_p = out_probs ? (out_probs + size_t(pos) * size_t(top_k)) : nullptr;
            const uint64_t tape_pos = base_pos + 1ULL + uint64_t(pos);
            float best_val = -1e38f;
            int chosen = 0;
            for (int c = 0; c < eff_k; ++c) {
                const float p = s_scores[c];
                if (dst_p) dst_p[c] = p;
                if (p > 0.0f && cids[c] >= 0) {
                    const float g = ze_gumbel_f32(seed, tape_pos, uint32_t(cids[c]));
                    const float score = logf(p) + g;
                    if (score > best_val) {
                        best_val = score;
                        chosen = c;
                    }
                }
            }
            if (dst_p) {
                for (int c = eff_k; c < top_k; ++c) {
                    dst_p[c] = 0.0f;
                }
            }
            const int32_t next_pred = cids[chosen];
            out_tokens[pos] = next_pred;
            s_next_pred = next_pred;
        }
        __syncthreads();
        pred_id = s_next_pred;
    }
}

static __global__ void dflash2_markov_sample_chain_ze_kernel(
    int32_t anchor_id, int gamma, int top_k, int rank, float inv_temp, float out_mul, float top_p,
    uint64_t seed, uint64_t base_pos,
    const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
    const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
    int32_t* out_tokens, float* out_probs) {
    dflash2_markov_sample_chain_ze_impl(
        anchor_id, gamma, top_k, rank, inv_temp, out_mul, top_p, seed, base_pos,
        cand_ids_all, unary_logits_all, h_proj_all, pred_cb_bf16, succ_cb_bf16, out_tokens, out_probs);
}

int zf_dflash2_markov_sample_chain_ze_topp(int32_t anchor_id, int gamma, int top_k, int rank,
                                           float inv_temp, float out_mul, float top_p,
                                           uint64_t seed, uint64_t base_pos,
                                           const int32_t* cand_ids_all, const float* unary_logits_all,
                                           const float* h_proj_all, const uint16_t* pred_cb_bf16,
                                           const uint16_t* succ_cb_bf16, int32_t* out_tokens,
                                           float* out_probs, cudaStream_t stream) {
    if (gamma <= 0 || top_k <= 0 || rank <= 0) return 0;
    const int n_warps = min(max(top_k, 1), 16);
    dflash2_markov_sample_chain_ze_kernel<<<1, n_warps * kWarp, 0, stream>>>(
        anchor_id, gamma, top_k, rank, inv_temp, out_mul, top_p, seed, base_pos,
        cand_ids_all, unary_logits_all, h_proj_all, pred_cb_bf16, succ_cb_bf16, out_tokens, out_probs);
    return cudaGetLastError();
}

int zf_dflash2_markov_sample_chain_ze(int32_t anchor_id, int gamma, int top_k, int rank, float inv_temp, float out_mul,
                                      uint64_t seed, uint64_t base_pos,
                                      const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
                                      const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
                                      int32_t* out_tokens, float* out_probs, cudaStream_t stream) {
    return zf_dflash2_markov_sample_chain_ze_topp(
        anchor_id, gamma, top_k, rank, inv_temp, out_mul, 1.0f, seed, base_pos,
        cand_ids_all, unary_logits_all, h_proj_all, pred_cb_bf16, succ_cb_bf16, out_tokens, out_probs, stream);
}

// FlashSampling (arXiv:2603.15854) single-pass Gumbel-Max sampler directly over `[rows, vocab]`
// logits without softmax normalization or intermediate probability buffers, using the exact same
// counter-based `(seed, base_pos + r, v)` tape as Zero Entropy Speculative Decoding.
static __global__ void flash_gumbel_argmax_logits_kernel(
    const float* logits, int ld_logits, int rows, int vocab, float inv_temp,
    uint64_t seed, uint64_t base_pos, int32_t* out_tokens, float* out_scores) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const float* src = logits + size_t(row) * size_t(ld_logits);
    const uint64_t tape_pos = base_pos + uint64_t(row);

    float best_val = -1e38f;
    int32_t best_id = 0;
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) {
        const float lv = src[v];
        if (isfinite(lv)) {
            const float s = lv * inv_temp + ze_gumbel_f32(seed, tape_pos, uint32_t(v));
            if (s > best_val) {
                best_val = s;
                best_id = v;
            }
        }
    }

    // Warp reduction
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_val, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_id, off);
        if (ov > best_val || (ov == best_val && oi < best_id)) {
            best_val = ov;
            best_id = oi;
        }
    }

    __shared__ float sm_val[8];
    __shared__ int32_t sm_id[8];
    if (lane == 0) {
        sm_val[warp] = best_val;
        sm_id[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0) {
        const int n_warps = blockDim.x >> 5;
        float v = (lane < n_warps) ? sm_val[lane] : -1e38f;
        int32_t id = (lane < n_warps) ? sm_id[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, id, off);
            if (ov > v || (ov == v && oi < id)) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            out_tokens[row] = id;
            if (out_scores) out_scores[row] = v;
        }
    }
}

int zf_flash_gumbel_argmax_logits(const float* logits, int ld_logits, int rows, int vocab, float inv_temp,
                                  uint64_t seed, uint64_t base_pos, int32_t* out_tokens, float* out_scores,
                                  cudaStream_t stream) {
    if (rows <= 0 || vocab <= 0) return 0;
    flash_gumbel_argmax_logits_kernel<<<rows, kThreads, 0, stream>>>(
        logits, ld_logits, rows, vocab, inv_temp, seed, base_pos, out_tokens, out_scores);
    return cudaGetLastError();
}

// ======================================================================================
// Mission #11 (11a): Fused Tile-Local Top-K (K=20) BF16 lm_head FlashSampling Epilogue
// ======================================================================================
// Eliminates writing the full `[rows, V]` FP32 logit tensor to HBM (`248,320 * 4 B = 993.3 KiB/row`)
// by computing BF16->FP32 dot products per vocab tile (`N_TILE=4096` -> `61` tiles for Qwen4-35B)
// and streaming only the exact per-tile Top-K `(id, val)` pairs (`61 * 20 * 8 B = 9.76 KiB/row` ->
// `101.8x` HBM logit write reduction) into Stage 2 merge (`zf_tile_topk_merge_final`).
// Deterministic tie-breaking (`val desc`, then `id asc`) matches full-vocab Top-K bit-for-bit,
// preserving exact `top_k=20, top_p=0.95` + exact Zero-Entropy / Leviathan verification at `T=1.0`.

static constexpr int kTileTopKThreads = 256; // 8 warps/CTA
static constexpr int kTileTopKWarps = kTileTopKThreads / kWarp;
static constexpr int kTileTopKMax = 32;
static constexpr int kTileTopKSharedX = 4096; // 16 KiB shared-mem staging for x[row, 0..hidden]

static __device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static __global__ void lm_head_bf16_tile_topk_kernel(
    const float* __restrict__ x, int ld_x,
    const uint16_t* __restrict__ w_bf16, int ld_w,
    int rows, int hidden, int vocab, int n_tile, int k,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    const int tile = blockIdx.x;
    const int row = blockIdx.y;
    const int n_tiles = gridDim.x;
    if (row >= rows) return;

    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float* x_row = x + size_t(row) * size_t(ld_x);

    __shared__ float sm_x[kTileTopKSharedX];
    __shared__ float sm_cand_val[kTileTopKWarps * kTileTopKMax];
    __shared__ int32_t sm_cand_id[kTileTopKWarps * kTileTopKMax];
    __shared__ uint8_t sm_used[kTileTopKWarps * kTileTopKMax];
    __shared__ float sm_red_val[kTileTopKWarps];
    __shared__ int32_t sm_red_id[kTileTopKWarps];
    __shared__ int32_t sm_red_idx[kTileTopKWarps];

    const bool use_sm_x = (hidden <= kTileTopKSharedX);
    if (use_sm_x) {
        for (int d = tid; d < hidden; d += kTileTopKThreads) {
            sm_x[d] = x_row[d];
        }
    }
    if (tid < kTileTopKWarps * kTileTopKMax) {
        sm_cand_val[tid] = -1e38f;
        sm_cand_id[tid] = 0x7fffffff;
        sm_used[tid] = 0;
    }
    __syncthreads();

    const float* x_src = use_sm_x ? sm_x : x_row;
    const int warp_base = warp * k;

    // Each warp cooperates across `hidden` with coalesced BF16 loads for its assigned vocab rows.
    for (int v = tile_start + warp; v < tile_end; v += kTileTopKWarps) {
        const uint16_t* w_row = w_bf16 + size_t(v) * size_t(ld_w);
        float acc = 0.0f;
        int d = lane;
        for (; d + 32 < hidden; d += 64) {
            const float w0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w_row[d]));
            const float w1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w_row[d + 32]));
            acc = fmaf(x_src[d], w0, acc);
            acc = fmaf(x_src[d + 32], w1, acc);
        }
        for (; d < hidden; d += 32) {
            const float w0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&w_row[d]));
            acc = fmaf(x_src[d], w0, acc);
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0 && isfinite(acc)) {
            const int last = warp_base + k - 1;
            if (topk_better(acc, v, sm_cand_val[last], sm_cand_id[last])) {
                int pos = k - 1;
                while (pos > 0 && topk_better(acc, v, sm_cand_val[warp_base + pos - 1], sm_cand_id[warp_base + pos - 1])) {
                    sm_cand_val[warp_base + pos] = sm_cand_val[warp_base + pos - 1];
                    sm_cand_id[warp_base + pos] = sm_cand_id[warp_base + pos - 1];
                    --pos;
                }
                sm_cand_val[warp_base + pos] = acc;
                sm_cand_id[warp_base + pos] = v;
            }
        }
    }
    __syncthreads();

    // Exact k-pass CTA merge over the `kTileTopKWarps * k` (<= 256) warp-local Top-K candidates.
    const int n_cand = kTileTopKWarps * k;
    const size_t out_base = (size_t(row) * size_t(n_tiles) + size_t(tile)) * size_t(k);
    for (int r = 0; r < k; ++r) {
        float bv = -1e38f;
        int32_t bi = 0x7fffffff;
        int32_t bidx = -1;
        if (tid < n_cand && !sm_used[tid]) {
            bv = sm_cand_val[tid];
            bi = sm_cand_id[tid];
            bidx = tid;
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const int32_t oidx = __shfl_down_sync(0xffffffffu, bidx, off);
            if (oidx >= 0 && (bidx < 0 || topk_better(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
                bidx = oidx;
            }
        }
        if (lane == 0) {
            sm_red_val[warp] = bv;
            sm_red_id[warp] = bi;
            sm_red_idx[warp] = bidx;
        }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < kTileTopKWarps) ? sm_red_val[lane] : -1e38f;
            int32_t gi = (lane < kTileTopKWarps) ? sm_red_id[lane] : 0x7fffffff;
            int32_t gidx = (lane < kTileTopKWarps) ? sm_red_idx[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, gv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, gi, off);
                const int32_t oidx = __shfl_down_sync(0xffffffffu, gidx, off);
                if (oidx >= 0 && (gidx < 0 || topk_better(ov, oi, gv, gi))) {
                    gv = ov;
                    gi = oi;
                    gidx = oidx;
                }
            }
            if (lane == 0) {
                if (gidx >= 0 && gi != 0x7fffffff) {
                    sm_used[gidx] = 1;
                    tile_ids[out_base + size_t(r)] = gi;
                    tile_vals[out_base + size_t(r)] = gv;
                } else {
                    tile_ids[out_base + size_t(r)] = -1;
                    tile_vals[out_base + size_t(r)] = -INFINITY;
                }
            }
        }
        __syncthreads();
    }
}

// Mission #15: Multi-row shared-W Tile-Local Top-K BF16 `lm_head` fast path (`2 <= rows <= 8`,
// `hidden <= 2048`, `k <= 20`, 8-aligned `hidden`/`ld_w`).
// Loads `W_bf16` ONCE per vocab tile using 128-bit `uint4` loads across ALL `rows` simultaneously,
// eliminating both repeated `W_bf16` HBM reads (`gamma`x cut) and full-vocab FP32 logit writes
// (`>100x` cut). Static shared memory: `32 KiB` (`sm_x`) + `10 KiB` (`sm_cand`) = `42 KiB < 48 KiB`.
static constexpr int kMultiRowMaxR = 8;
static constexpr int kMultiRowMaxH = 2048;
static constexpr int kMultiRowMaxK = 20;

static __global__ void lm_head_bf16_multirow_tile_topk_kernel(
    const float* __restrict__ x, int ld_x,
    const uint16_t* __restrict__ w_bf16, int ld_w,
    int rows, int hidden, int vocab, int n_tile, int k,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    const int tile = blockIdx.x;
    const int n_tiles = gridDim.x;
    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ __nv_bfloat16 sm_x[kMultiRowMaxR * kMultiRowMaxH];
    __shared__ float sm_cand_val[kMultiRowMaxR * kTileTopKWarps * kMultiRowMaxK];
    __shared__ int32_t sm_cand_id[kMultiRowMaxR * kTileTopKWarps * kMultiRowMaxK];

    // Stage all `rows` hidden vectors as BF16 once (matches cuBLAS BF16 GEMM input precision).
    const int total_x = rows * hidden;
    for (int idx = tid; idx < total_x; idx += kTileTopKThreads) {
        const int r = idx / hidden;
        const int d = idx - r * hidden;
        sm_x[r * hidden + d] = __float2bfloat16_rn(x[(size_t)r * (size_t)ld_x + (size_t)d]);
    }
    const int total_cand = rows * kTileTopKWarps * k;
    for (int idx = tid; idx < total_cand; idx += kTileTopKThreads) {
        sm_cand_val[idx] = -1e38f;
        sm_cand_id[idx] = 0x7fffffff;
    }
    __syncthreads();

    // Local per-warp Top-K in registers for zero shared-memory traffic during the vocab sweep.
    // Stored in shared memory at the end of the sweep for CTA merge.
    const int h8 = hidden >> 3;
    for (int v = tile_start + warp; v < tile_end; v += kTileTopKWarps) {
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_bf16 + (size_t)v * (size_t)ld_w);
        float acc[kMultiRowMaxR];
        #pragma unroll
        for (int r = 0; r < kMultiRowMaxR; ++r) acc[r] = 0.0f;

        for (int g = lane; g < h8; g += 32) {
            const uint4 wq = w_vec[g];
            const __nv_bfloat162 w0 = *reinterpret_cast<const __nv_bfloat162*>(&wq.x);
            const __nv_bfloat162 w1 = *reinterpret_cast<const __nv_bfloat162*>(&wq.y);
            const __nv_bfloat162 w2 = *reinterpret_cast<const __nv_bfloat162*>(&wq.z);
            const __nv_bfloat162 w3 = *reinterpret_cast<const __nv_bfloat162*>(&wq.w);
            const float wf0 = __bfloat162float(w0.x), wf1 = __bfloat162float(w0.y);
            const float wf2 = __bfloat162float(w1.x), wf3 = __bfloat162float(w1.y);
            const float wf4 = __bfloat162float(w2.x), wf5 = __bfloat162float(w2.y);
            const float wf6 = __bfloat162float(w3.x), wf7 = __bfloat162float(w3.y);

            const int d0 = g << 3;
            for (int r = 0; r < rows; ++r) {
                const uint4 xq = *reinterpret_cast<const uint4*>(&sm_x[r * hidden + d0]);
                const __nv_bfloat162 x0 = *reinterpret_cast<const __nv_bfloat162*>(&xq.x);
                const __nv_bfloat162 x1 = *reinterpret_cast<const __nv_bfloat162*>(&xq.y);
                const __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(&xq.z);
                const __nv_bfloat162 x3 = *reinterpret_cast<const __nv_bfloat162*>(&xq.w);
                float a = acc[r];
                a = fmaf(__bfloat162float(x0.x), wf0, a);
                a = fmaf(__bfloat162float(x0.y), wf1, a);
                a = fmaf(__bfloat162float(x1.x), wf2, a);
                a = fmaf(__bfloat162float(x1.y), wf3, a);
                a = fmaf(__bfloat162float(x2.x), wf4, a);
                a = fmaf(__bfloat162float(x2.y), wf5, a);
                a = fmaf(__bfloat162float(x3.x), wf6, a);
                a = fmaf(__bfloat162float(x3.y), wf7, a);
                acc[r] = a;
            }
        }
        for (int r = 0; r < rows; ++r) {
            float val = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                val += __shfl_down_sync(0xffffffffu, val, off);
            }
            if (lane == 0 && isfinite(val)) {
                const int base = (r * kTileTopKWarps + warp) * k;
                const int last = base + k - 1;
                if (topk_better(val, v, sm_cand_val[last], sm_cand_id[last])) {
                    int pos = k - 1;
                    while (pos > 0 && topk_better(val, v, sm_cand_val[base + pos - 1], sm_cand_id[base + pos - 1])) {
                        sm_cand_val[base + pos] = sm_cand_val[base + pos - 1];
                        sm_cand_id[base + pos] = sm_cand_id[base + pos - 1];
                        --pos;
                    }
                    sm_cand_val[base + pos] = val;
                    sm_cand_id[base + pos] = v;
                }
            }
        }
    }
    __syncthreads();

    // Merge the 8 warps per row `r`: warp `r` handles row `r` independently in parallel!
    if (warp < rows && lane == 0) {
        const int r = warp;
        const int row_base = r * kTileTopKWarps * k;
        float best_v[kMultiRowMaxK];
        int32_t best_i[kMultiRowMaxK];
        for (int i = 0; i < k; ++i) {
            best_v[i] = -1e38f;
            best_i[i] = 0x7fffffff;
        }
        const int n_cand = kTileTopKWarps * k;
        for (int c = 0; c < n_cand; ++c) {
            const int32_t cid = sm_cand_id[row_base + c];
            if (cid == 0x7fffffff) continue;
            const float cv = sm_cand_val[row_base + c];
            if (topk_better(cv, cid, best_v[k - 1], best_i[k - 1])) {
                int pos = k - 1;
                while (pos > 0 && topk_better(cv, cid, best_v[pos - 1], best_i[pos - 1])) {
                    best_v[pos] = best_v[pos - 1];
                    best_i[pos] = best_i[pos - 1];
                    --pos;
                }
                best_v[pos] = cv;
                best_i[pos] = cid;
            }
        }
        const size_t out_base = ((size_t)r * (size_t)n_tiles + (size_t)tile) * (size_t)k;
        for (int i = 0; i < k; ++i) {
            if (best_i[i] != 0x7fffffff) {
                tile_ids[out_base + (size_t)i] = best_i[i];
                tile_vals[out_base + (size_t)i] = best_v[i];
            } else {
                tile_ids[out_base + (size_t)i] = -1;
                tile_vals[out_base + (size_t)i] = -INFINITY;
            }
        }
    }
}

int zf_lm_head_bf16_tile_topk(const float* x, int ld_x, const uint16_t* w_bf16, int ld_w,
                              int rows, int hidden, int vocab, int n_tile, int k,
                              int32_t* tile_ids, float* tile_vals, cudaStream_t stream) {
    if (rows <= 0 || hidden <= 0 || vocab <= 0 || n_tile <= 0 || k <= 0) return 0;
    if (k > kTileTopKMax) return cudaErrorInvalidValue;
    const int n_tiles = (vocab + n_tile - 1) / n_tile;
    if (rows >= 2 && hidden <= kMultiRowMaxH && k <= kMultiRowMaxK
        && (hidden & 7) == 0 && (ld_w & 7) == 0
        && (((uintptr_t)w_bf16 & 15u) == 0)) {
        for (int r0 = 0; r0 < rows; r0 += kMultiRowMaxR) {
            const int chunk = (rows - r0 < kMultiRowMaxR) ? (rows - r0) : kMultiRowMaxR;
            const float* x_chunk = x + (size_t)r0 * (size_t)ld_x;
            const size_t tile_off = (size_t)r0 * (size_t)n_tiles * (size_t)k;
            if (chunk >= 2) {
                lm_head_bf16_multirow_tile_topk_kernel<<<(unsigned)n_tiles, kTileTopKThreads, 0, stream>>>(
                    x_chunk, ld_x, w_bf16, ld_w, chunk, hidden, vocab, n_tile, k,
                    tile_ids + tile_off, tile_vals + tile_off);
            } else {
                lm_head_bf16_tile_topk_kernel<<<dim3(n_tiles, 1), kTileTopKThreads, 0, stream>>>(
                    x_chunk, ld_x, w_bf16, ld_w, 1, hidden, vocab, n_tile, k,
                    tile_ids + tile_off, tile_vals + tile_off);
            }
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return (int)err;
        }
        return 0;
    }
    lm_head_bf16_tile_topk_kernel<<<dim3(n_tiles, rows), kTileTopKThreads, 0, stream>>>(
        x, ld_x, w_bf16, ld_w, rows, hidden, vocab, n_tile, k, tile_ids, tile_vals);
    return cudaGetLastError();
}

// Mission #16 / #30: 2-stage SM-tiled exact FP32 Top-K (Stage 1) over cuBLAS `[rows, vocab]` logits.
// Launches `dim3(n_tiles, rows)` CTAs (e.g. `61 * 7 = 427` CTAs vs `7` CTAs in `zf_topk`),
// using 128-bit `float4` coalesced loads + warp-threshold ballot filtering + a 1-barrier
// 1-warp 8-way sorted merge (eliminating 39 of 40 `__syncthreads()`) + PDL overlap.
// Supports optional `row_ids` indirection (`nullptr` -> dense `0..rows-1`).
static __global__ void topk_tiled_f32_kernel(
    const float* __restrict__ logits, int ld, const int32_t* __restrict__ row_ids,
    int rows, int vocab, int n_tile, int k,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    const int tile = blockIdx.x;
    const int row = blockIdx.y;
    const int n_tiles = gridDim.x;
    if (row >= rows) return;

    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float sm_cand_val[kTileTopKWarps * kTileTopKMax];
    __shared__ int32_t sm_cand_id[kTileTopKWarps * kTileTopKMax];

    if (tid < kTileTopKWarps * kTileTopKMax) {
        sm_cand_val[tid] = -1e38f;
        sm_cand_id[tid] = 0x7fffffff;
    }
    __syncthreads();

    zf_pdl_wait();

    const int src_row = (row_ids != nullptr) ? row_ids[row] : row;
    const float* src = logits + (size_t)src_row * (size_t)ld;
    const int warp_base = warp * k;
    const int last = warp_base + k - 1;
    float thr_v = -1e38f;
    int32_t thr_i = 0x7fffffff;

    auto warp_push = [&](float lv, int32_t vid) {
        const bool hit = (vid >= 0) && isfinite(lv) && topk_better(lv, vid, thr_v, thr_i);
        unsigned mask = __ballot_sync(0xffffffffu, hit);
        while (mask != 0u) {
            const int src_lane = __ffs((int)mask) - 1;
            mask &= (mask - 1u);
            const float cand_v = __shfl_sync(0xffffffffu, lv, src_lane);
            const int32_t cand_i = __shfl_sync(0xffffffffu, vid, src_lane);
            if (lane == 0) {
                if (topk_better(cand_v, cand_i, sm_cand_val[last], sm_cand_id[last])) {
                    int pos = k - 1;
                    while (pos > 0 && topk_better(cand_v, cand_i, sm_cand_val[warp_base + pos - 1], sm_cand_id[warp_base + pos - 1])) {
                        sm_cand_val[warp_base + pos] = sm_cand_val[warp_base + pos - 1];
                        sm_cand_id[warp_base + pos] = sm_cand_id[warp_base + pos - 1];
                        --pos;
                    }
                    sm_cand_val[warp_base + pos] = cand_v;
                    sm_cand_id[warp_base + pos] = cand_i;
                }
                thr_v = sm_cand_val[last];
                thr_i = sm_cand_id[last];
            }
            thr_v = __shfl_sync(0xffffffffu, thr_v, 0);
            thr_i = __shfl_sync(0xffffffffu, thr_i, 0);
        }
    };

    const bool vec4_ok = (((uintptr_t)src & 15u) == 0) && ((tile_start & 3) == 0);
    if (vec4_ok) {
        const int tile_vec_end = tile_start + ((tile_end - tile_start) & ~3);
        const int n_vec = (tile_vec_end - tile_start) >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src + tile_start);
        const int n_iters = (n_vec + kTileTopKThreads - 1) / kTileTopKThreads;
        for (int it = 0; it < n_iters; ++it) {
            const int g = it * kTileTopKThreads + tid;
            float4 q = make_float4(-1e38f, -1e38f, -1e38f, -1e38f);
            int32_t base_v = -1;
            if (g < n_vec) {
                q = src4[g];
                base_v = tile_start + (g << 2);
            }
            warp_push(q.x, base_v >= 0 ? base_v : -1);
            warp_push(q.y, base_v >= 0 ? base_v + 1 : -1);
            warp_push(q.z, base_v >= 0 ? base_v + 2 : -1);
            warp_push(q.w, base_v >= 0 ? base_v + 3 : -1);
        }
        const int tail_len = tile_end - tile_vec_end;
        if (tail_len > 0) {
            const int v = tile_vec_end + tid;
            const float lv = (v < tile_end) ? src[v] : -1e38f;
            warp_push(lv, (v < tile_end) ? v : -1);
        }
    } else {
        const int len = tile_end - tile_start;
        const int n_iters = (len + kTileTopKThreads - 1) / kTileTopKThreads;
        for (int it = 0; it < n_iters; ++it) {
            const int off = it * kTileTopKThreads + tid;
            const int v = tile_start + off;
            const float lv = (v < tile_end) ? src[v] : -1e38f;
            warp_push(lv, (v < tile_end) ? v : -1);
        }
    }
    __syncthreads();

    // Exact 1-warp 8-way sorted merge over the 8 already-sorted warp candidate lists (0 extra barriers).
    if (warp == 0) {
        const size_t out_base = ((size_t)row * (size_t)n_tiles + (size_t)tile) * (size_t)k;
        int ptr = 0;
        float cur_v = (lane < kTileTopKWarps) ? sm_cand_val[lane * k] : -1e38f;
        int32_t cur_i = (lane < kTileTopKWarps) ? sm_cand_id[lane * k] : 0x7fffffff;
        for (int r = 0; r < k; ++r) {
            float bv = cur_v;
            int32_t bi = cur_i;
            int32_t bw = (lane < kTileTopKWarps && cur_i != 0x7fffffff) ? lane : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int32_t win_w = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                if (win_w >= 0 && bi != 0x7fffffff) {
                    tile_ids[out_base + (size_t)r] = bi;
                    tile_vals[out_base + (size_t)r] = bv;
                } else {
                    tile_ids[out_base + (size_t)r] = -1;
                    tile_vals[out_base + (size_t)r] = -INFINITY;
                }
            }
            if (lane == win_w) {
                ++ptr;
                if (ptr < k) {
                    cur_v = sm_cand_val[lane * k + ptr];
                    cur_i = sm_cand_id[lane * k + ptr];
                } else {
                    cur_v = -1e38f;
                    cur_i = 0x7fffffff;
                }
            }
        }
        if (lane == 0) {
            zf_pdl_trigger();
        }
    }
}

int zf_topk_tiled(const float* logits, int ld, int rows, int vocab, int n_tile, int k,
                  int32_t* tile_ids, float* tile_vals, cudaStream_t stream) {
    if (rows <= 0 || vocab <= 0 || n_tile <= 0 || k <= 0) return 0;
    if (k > kTileTopKMax) return cudaErrorInvalidValue;
    const int n_tiles = (vocab + n_tile - 1) / n_tile;
    zf_launch_pdl(dim3((unsigned)n_tiles, (unsigned)rows), kTileTopKThreads, 0, stream,
        topk_tiled_f32_kernel, logits, ld, static_cast<const int32_t*>(nullptr),
        rows, vocab, n_tile, k, tile_ids, tile_vals);
    return cudaGetLastError();
}

int zf_topk_tiled_indexed(const float* logits, int ld, const int32_t* row_ids, int rows,
                          int vocab, int n_tile, int k, int32_t* tile_ids, float* tile_vals,
                          cudaStream_t stream) {
    if (rows <= 0 || vocab <= 0 || n_tile <= 0 || k <= 0) return 0;
    if (k > kTileTopKMax) return cudaErrorInvalidValue;
    const int n_tiles = (vocab + n_tile - 1) / n_tile;
    zf_launch_pdl(dim3((unsigned)n_tiles, (unsigned)rows), kTileTopKThreads, 0, stream,
        topk_tiled_f32_kernel, logits, ld, row_ids, rows, vocab, n_tile, k, tile_ids, tile_vals);
    return cudaGetLastError();
}

// Mission #35 / #38: Fused FP8 outer-scale (`row_scales[src_row] * col_scales[v]`) + 2-stage SM-tiled
// exact FP32 Top-K (Stage 1). Consumes raw cuBLASLt FP8 GEMM output directly from `zf_fp8_linear_prequant_raw`,
// eliminating the full `[rows, vocab]` read+write HBM pass of `scale_outer_f32_vec4_kernel` (~12.4 MB
// at T=6, ~16.5 MB at T=8 for V=248320) with bit-exact scaling (`q *= rs * cs`).
// Mission #38: `__any_sync` 4-push fast-path + L2-friendly `dim3(rows, n_tiles)` grid + `__launch_bounds__(256, 4)`.
static __global__ void __launch_bounds__(kTileTopKThreads, 4) topk_tiled_f32_scaled_kernel(
    const float* __restrict__ logits, int ld, const int32_t* __restrict__ row_ids,
    int rows, int vocab, int n_tile, int k,
    const float* __restrict__ row_scales, const float* __restrict__ col_scales,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    const int row = blockIdx.x;
    const int tile = blockIdx.y;
    const int n_tiles = gridDim.y;
    if (row >= rows) return;

    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float sm_cand_val[kTileTopKWarps * kTileTopKMax];
    __shared__ int32_t sm_cand_id[kTileTopKWarps * kTileTopKMax];

    if (tid < kTileTopKWarps * kTileTopKMax) {
        sm_cand_val[tid] = -1e38f;
        sm_cand_id[tid] = 0x7fffffff;
    }
    __syncthreads();

    zf_pdl_wait();

    const int src_row = (row_ids != nullptr) ? row_ids[row] : row;
    const float rs = row_scales[src_row];
    const float* src = logits + (size_t)src_row * (size_t)ld;
    const int warp_base = warp * k;
    const int last = warp_base + k - 1;
    float thr_v = -1e38f;
    int32_t thr_i = 0x7fffffff;

    auto warp_push = [&](float lv, int32_t vid) {
        const bool hit = (vid >= 0) && isfinite(lv) && topk_better(lv, vid, thr_v, thr_i);
        unsigned mask = __ballot_sync(0xffffffffu, hit);
        while (mask != 0u) {
            const int src_lane = __ffs((int)mask) - 1;
            mask &= (mask - 1u);
            const float cand_v = __shfl_sync(0xffffffffu, lv, src_lane);
            const int32_t cand_i = __shfl_sync(0xffffffffu, vid, src_lane);
            if (lane == 0) {
                if (topk_better(cand_v, cand_i, sm_cand_val[last], sm_cand_id[last])) {
                    int pos = k - 1;
                    while (pos > 0 && topk_better(cand_v, cand_i, sm_cand_val[warp_base + pos - 1], sm_cand_id[warp_base + pos - 1])) {
                        sm_cand_val[warp_base + pos] = sm_cand_val[warp_base + pos - 1];
                        sm_cand_id[warp_base + pos] = sm_cand_id[warp_base + pos - 1];
                        --pos;
                    }
                    sm_cand_val[warp_base + pos] = cand_v;
                    sm_cand_id[warp_base + pos] = cand_i;
                }
                thr_v = sm_cand_val[last];
                thr_i = sm_cand_id[last];
            }
            thr_v = __shfl_sync(0xffffffffu, thr_v, 0);
            thr_i = __shfl_sync(0xffffffffu, thr_i, 0);
        }
    };

    const bool pos_rs = isfinite(rs) && (rs > 0.0f);
    const bool vec4_ok = (((uintptr_t)src & 15u) == 0) &&
                         (((uintptr_t)col_scales & 15u) == 0) &&
                         ((tile_start & 3) == 0);
    if (vec4_ok) {
        const int tile_vec_end = tile_start + ((tile_end - tile_start) & ~3);
        const int n_vec = (tile_vec_end - tile_start) >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(src + tile_start);
        const float4* cs4 = reinterpret_cast<const float4*>(col_scales + tile_start);
        const int n_iters = (n_vec + kTileTopKThreads - 1) / kTileTopKThreads;
        for (int it = 0; it < n_iters; ++it) {
            const int g = it * kTileTopKThreads + tid;
            float4 q = make_float4(-1e38f, -1e38f, -1e38f, -1e38f);
            int32_t base_v = -1;
            if (g < n_vec) {
                q = src4[g];
                const float4 cs = cs4[g];
                if (pos_rs) {
                    q.x *= cs.x;
                    q.y *= cs.y;
                    q.z *= cs.z;
                    q.w *= cs.w;
                } else {
                    q.x *= rs * cs.x;
                    q.y *= rs * cs.y;
                    q.z *= rs * cs.z;
                    q.w *= rs * cs.w;
                }
                base_v = tile_start + (g << 2);
            }
            const bool h0 = (base_v >= 0) && isfinite(q.x) && topk_better(q.x, base_v, thr_v, thr_i);
            const bool h1 = (base_v >= 0) && isfinite(q.y) && topk_better(q.y, base_v + 1, thr_v, thr_i);
            const bool h2 = (base_v >= 0) && isfinite(q.z) && topk_better(q.z, base_v + 2, thr_v, thr_i);
            const bool h3 = (base_v >= 0) && isfinite(q.w) && topk_better(q.w, base_v + 3, thr_v, thr_i);
            if (__any_sync(0xffffffffu, h0 || h1 || h2 || h3)) {
                warp_push(q.x, base_v >= 0 ? base_v : -1);
                warp_push(q.y, base_v >= 0 ? base_v + 1 : -1);
                warp_push(q.z, base_v >= 0 ? base_v + 2 : -1);
                warp_push(q.w, base_v >= 0 ? base_v + 3 : -1);
            }
        }
        const int tail_len = tile_end - tile_vec_end;
        if (tail_len > 0) {
            const int v = tile_vec_end + tid;
            const float lv = (v < tile_end)
                ? (pos_rs ? (src[v] * col_scales[v]) : (src[v] * (rs * col_scales[v])))
                : -1e38f;
            warp_push(lv, (v < tile_end) ? v : -1);
        }
    } else {
        const int len = tile_end - tile_start;
        const int n_iters = (len + kTileTopKThreads - 1) / kTileTopKThreads;
        for (int it = 0; it < n_iters; ++it) {
            const int off = it * kTileTopKThreads + tid;
            const int v = tile_start + off;
            const float lv = (v < tile_end)
                ? (pos_rs ? (src[v] * col_scales[v]) : (src[v] * (rs * col_scales[v])))
                : -1e38f;
            warp_push(lv, (v < tile_end) ? v : -1);
        }
    }
    __syncthreads();

    if (warp == 0) {
        const size_t out_base = ((size_t)row * (size_t)n_tiles + (size_t)tile) * (size_t)k;
        int ptr = 0;
        float cur_v = (lane < kTileTopKWarps) ? sm_cand_val[lane * k] : -1e38f;
        int32_t cur_i = (lane < kTileTopKWarps) ? sm_cand_id[lane * k] : 0x7fffffff;
        for (int r = 0; r < k; ++r) {
            float bv = cur_v;
            int32_t bi = cur_i;
            int32_t bw = (lane < kTileTopKWarps && cur_i != 0x7fffffff) ? lane : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int32_t win_w = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                if (win_w >= 0 && bi != 0x7fffffff) {
                    tile_ids[out_base + (size_t)r] = bi;
                    tile_vals[out_base + (size_t)r] = pos_rs ? (bv * rs) : bv;
                } else {
                    tile_ids[out_base + (size_t)r] = -1;
                    tile_vals[out_base + (size_t)r] = -INFINITY;
                }
            }
            if (lane == win_w) {
                ++ptr;
                if (ptr < k) {
                    cur_v = sm_cand_val[lane * k + ptr];
                    cur_i = sm_cand_id[lane * k + ptr];
                } else {
                    cur_v = -1e38f;
                    cur_i = 0x7fffffff;
                }
            }
        }
        if (lane == 0) {
            zf_pdl_trigger();
        }
    }
}

// Mission #38: 2-row-per-CTA fused FP8 outer-scale + SM-tiled Top-K for `rows >= 5` (`T = 5..8`).
// Caches `col_scales[tile_start..tile_end]` ONCE in 16 KB shared memory (`sm_cs[1024]`, requires
// `n_tile <= 4096` and 16B-aligned `col_scales`), halving both CTA wave count (`488 -> 244` at
// `rows=8`, `366 -> 183` at `rows=6`) and global `col_scales` traffic by 2x with bit-exact output.
static __global__ void __launch_bounds__(kTileTopKThreads, 4) topk_tiled_f32_scaled_r2_kernel(
    const float* __restrict__ logits, int ld, const int32_t* __restrict__ row_ids,
    int rows, int vocab, int n_tile, int k,
    const float* __restrict__ row_scales, const float* __restrict__ col_scales,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    const int tile = blockIdx.x;
    const int row0 = blockIdx.y * 2;
    const int n_tiles = gridDim.x;
    if (row0 >= rows) return;

    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;
    const int tile_vec_end = tile_start + ((tile_end - tile_start) & ~3);
    const int n_vec = (tile_vec_end - tile_start) >> 2;
    const int tail_len = tile_end - tile_vec_end;
    const float4* cs4 = reinterpret_cast<const float4*>(col_scales + tile_start);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_base = warp * k;
    const int last = warp_base + k - 1;

    __shared__ float sm_cand_val[kTileTopKWarps * kTileTopKMax];
    __shared__ int32_t sm_cand_id[kTileTopKWarps * kTileTopKMax];
    __shared__ float4 sm_cs[1024];

    zf_pdl_wait();

    bool cs_cached = false;
    const int n_iters_vec = (n_vec + kTileTopKThreads - 1) / kTileTopKThreads;

    for (int ri = 0; ri < 2; ++ri) {
        const int row = row0 + ri;
        if (row >= rows) break;

        if (tid < kTileTopKWarps * kTileTopKMax) {
            sm_cand_val[tid] = -1e38f;
            sm_cand_id[tid] = 0x7fffffff;
        }
        __syncthreads();

        const int src_row = (row_ids != nullptr) ? row_ids[row] : row;
        const float rs = row_scales[src_row];
        const float* src = logits + (size_t)src_row * (size_t)ld;
        float thr_v = -1e38f;
        int32_t thr_i = 0x7fffffff;

        auto warp_push = [&](float lv, int32_t vid) {
            const bool hit = (vid >= 0) && isfinite(lv) && topk_better(lv, vid, thr_v, thr_i);
            unsigned mask = __ballot_sync(0xffffffffu, hit);
            while (mask != 0u) {
                const int src_lane = __ffs((int)mask) - 1;
                mask &= (mask - 1u);
                const float cand_v = __shfl_sync(0xffffffffu, lv, src_lane);
                const int32_t cand_i = __shfl_sync(0xffffffffu, vid, src_lane);
                if (lane == 0) {
                    if (topk_better(cand_v, cand_i, sm_cand_val[last], sm_cand_id[last])) {
                        int pos = k - 1;
                        while (pos > 0 && topk_better(cand_v, cand_i, sm_cand_val[warp_base + pos - 1], sm_cand_id[warp_base + pos - 1])) {
                            sm_cand_val[warp_base + pos] = sm_cand_val[warp_base + pos - 1];
                            sm_cand_id[warp_base + pos] = sm_cand_id[warp_base + pos - 1];
                            --pos;
                        }
                        sm_cand_val[warp_base + pos] = cand_v;
                        sm_cand_id[warp_base + pos] = cand_i;
                    }
                    thr_v = sm_cand_val[last];
                    thr_i = sm_cand_id[last];
                }
                thr_v = __shfl_sync(0xffffffffu, thr_v, 0);
                thr_i = __shfl_sync(0xffffffffu, thr_i, 0);
            }
        };

        const bool pos_rs = isfinite(rs) && (rs > 0.0f);
        const bool vec4_ok = (((uintptr_t)src & 15u) == 0) && ((tile_start & 3) == 0);
        if (vec4_ok) {
            const float4* src4 = reinterpret_cast<const float4*>(src + tile_start);
            const bool cache_now = (ri == 0) && (row0 + 1 < rows);
            const bool use_cache = (ri == 1) && cs_cached;
            for (int it = 0; it < n_iters_vec; ++it) {
                const int g = it * kTileTopKThreads + tid;
                float4 q = make_float4(-1e38f, -1e38f, -1e38f, -1e38f);
                int32_t base_v = -1;
                if (g < n_vec) {
                    q = src4[g];
                    const float4 cs = use_cache ? sm_cs[g] : cs4[g];
                    if (cache_now) sm_cs[g] = cs;
                    if (pos_rs) {
                        q.x *= cs.x;
                        q.y *= cs.y;
                        q.z *= cs.z;
                        q.w *= cs.w;
                    } else {
                        q.x *= rs * cs.x;
                        q.y *= rs * cs.y;
                        q.z *= rs * cs.z;
                        q.w *= rs * cs.w;
                    }
                    base_v = tile_start + (g << 2);
                }
                const bool h0 = (base_v >= 0) && isfinite(q.x) && topk_better(q.x, base_v, thr_v, thr_i);
                const bool h1 = (base_v >= 0) && isfinite(q.y) && topk_better(q.y, base_v + 1, thr_v, thr_i);
                const bool h2 = (base_v >= 0) && isfinite(q.z) && topk_better(q.z, base_v + 2, thr_v, thr_i);
                const bool h3 = (base_v >= 0) && isfinite(q.w) && topk_better(q.w, base_v + 3, thr_v, thr_i);
                if (__any_sync(0xffffffffu, h0 || h1 || h2 || h3)) {
                    warp_push(q.x, base_v >= 0 ? base_v : -1);
                    warp_push(q.y, base_v >= 0 ? base_v + 1 : -1);
                    warp_push(q.z, base_v >= 0 ? base_v + 2 : -1);
                    warp_push(q.w, base_v >= 0 ? base_v + 3 : -1);
                }
            }
            if (cache_now) cs_cached = true;
            if (tail_len > 0) {
                const int v = tile_vec_end + tid;
                const float lv = (v < tile_end)
                    ? (pos_rs ? (src[v] * col_scales[v]) : (src[v] * (rs * col_scales[v])))
                    : -1e38f;
                warp_push(lv, (v < tile_end) ? v : -1);
            }
        } else {
            const int len = tile_end - tile_start;
            const int n_iters = (len + kTileTopKThreads - 1) / kTileTopKThreads;
            for (int it = 0; it < n_iters; ++it) {
                const int off = it * kTileTopKThreads + tid;
                const int v = tile_start + off;
                const float lv = (v < tile_end)
                    ? (pos_rs ? (src[v] * col_scales[v]) : (src[v] * (rs * col_scales[v])))
                    : -1e38f;
                warp_push(lv, (v < tile_end) ? v : -1);
            }
        }
        __syncthreads();

        if (warp == 0) {
            const size_t out_base = ((size_t)row * (size_t)n_tiles + (size_t)tile) * (size_t)k;
            int ptr = 0;
            float cur_v = (lane < kTileTopKWarps) ? sm_cand_val[lane * k] : -1e38f;
            int32_t cur_i = (lane < kTileTopKWarps) ? sm_cand_id[lane * k] : 0x7fffffff;
            for (int r = 0; r < k; ++r) {
                float bv = cur_v;
                int32_t bi = cur_i;
                int32_t bw = (lane < kTileTopKWarps && cur_i != 0x7fffffff) ? lane : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                    const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                    if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                        bv = ov;
                        bi = oi;
                        bw = ow;
                    }
                }
                const int32_t win_w = __shfl_sync(0xffffffffu, bw, 0);
                if (lane == 0) {
                    if (win_w >= 0 && bi != 0x7fffffff) {
                        tile_ids[out_base + (size_t)r] = bi;
                        tile_vals[out_base + (size_t)r] = pos_rs ? (bv * rs) : bv;
                    } else {
                        tile_ids[out_base + (size_t)r] = -1;
                        tile_vals[out_base + (size_t)r] = -INFINITY;
                    }
                }
                if (lane == win_w) {
                    ++ptr;
                    if (ptr < k) {
                        cur_v = sm_cand_val[lane * k + ptr];
                        cur_i = sm_cand_id[lane * k + ptr];
                    } else {
                        cur_v = -1e38f;
                        cur_i = 0x7fffffff;
                    }
                }
            }
        }
        if (ri == 0 && row0 + 1 < rows) {
            __syncthreads();
        }
    }
    if (warp == 0 && lane == 0) {
        zf_pdl_trigger();
    }
}

// Mission #40 Pillar 2: 4-row-per-CTA scaled tile Top-K (`rows >= 12`, e.g. Harbor B=4 T=16..24).
// Caches `col_scales[tile_start..tile_end]` ONCE in the same 16 KB `sm_cs[1024]` and reuses across
// 4 rows, cutting CTA waves and `col_scales` HBM traffic 4x (`976 -> 244` CTAs at `rows=16`) with
// bit-exact output.
static __global__ void __launch_bounds__(kTileTopKThreads, 4) topk_tiled_f32_scaled_r4_kernel(
    const float* __restrict__ logits, int ld, const int32_t* __restrict__ row_ids,
    int rows, int vocab, int n_tile, int k,
    const float* __restrict__ row_scales, const float* __restrict__ col_scales,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    const int tile = blockIdx.x;
    const int row0 = blockIdx.y * 4;
    const int n_tiles = gridDim.x;
    if (row0 >= rows) return;

    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;
    const int tile_vec_end = tile_start + ((tile_end - tile_start) & ~3);
    const int n_vec = (tile_vec_end - tile_start) >> 2;
    const int tail_len = tile_end - tile_vec_end;
    const float4* cs4 = reinterpret_cast<const float4*>(col_scales + tile_start);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_base = warp * k;
    const int last = warp_base + k - 1;

    __shared__ float sm_cand_val[kTileTopKWarps * kTileTopKMax];
    __shared__ int32_t sm_cand_id[kTileTopKWarps * kTileTopKMax];
    __shared__ float4 sm_cs[1024];

    zf_pdl_wait();

    bool cs_cached = false;
    const int n_iters_vec = (n_vec + kTileTopKThreads - 1) / kTileTopKThreads;

    for (int ri = 0; ri < 4; ++ri) {
        const int row = row0 + ri;
        if (row >= rows) break;

        if (tid < kTileTopKWarps * kTileTopKMax) {
            sm_cand_val[tid] = -1e38f;
            sm_cand_id[tid] = 0x7fffffff;
        }
        __syncthreads();

        const int src_row = (row_ids != nullptr) ? row_ids[row] : row;
        const float rs = row_scales[src_row];
        const float* src = logits + (size_t)src_row * (size_t)ld;
        float thr_v = -1e38f;
        int32_t thr_i = 0x7fffffff;

        auto warp_push = [&](float lv, int32_t vid) {
            const bool hit = (vid >= 0) && isfinite(lv) && topk_better(lv, vid, thr_v, thr_i);
            unsigned mask = __ballot_sync(0xffffffffu, hit);
            while (mask != 0u) {
                const int src_lane = __ffs((int)mask) - 1;
                mask &= (mask - 1u);
                const float cand_v = __shfl_sync(0xffffffffu, lv, src_lane);
                const int32_t cand_i = __shfl_sync(0xffffffffu, vid, src_lane);
                if (lane == 0) {
                    if (topk_better(cand_v, cand_i, sm_cand_val[last], sm_cand_id[last])) {
                        int pos = k - 1;
                        while (pos > 0 && topk_better(cand_v, cand_i, sm_cand_val[warp_base + pos - 1], sm_cand_id[warp_base + pos - 1])) {
                            sm_cand_val[warp_base + pos] = sm_cand_val[warp_base + pos - 1];
                            sm_cand_id[warp_base + pos] = sm_cand_id[warp_base + pos - 1];
                            --pos;
                        }
                        sm_cand_val[warp_base + pos] = cand_v;
                        sm_cand_id[warp_base + pos] = cand_i;
                    }
                    thr_v = sm_cand_val[last];
                    thr_i = sm_cand_id[last];
                }
                thr_v = __shfl_sync(0xffffffffu, thr_v, 0);
                thr_i = __shfl_sync(0xffffffffu, thr_i, 0);
            }
        };

        const bool pos_rs = isfinite(rs) && (rs > 0.0f);
        const bool vec4_ok = (((uintptr_t)src & 15u) == 0) && ((tile_start & 3) == 0);
        if (vec4_ok) {
            const float4* src4 = reinterpret_cast<const float4*>(src + tile_start);
            const bool cache_now = (!cs_cached) && (row + 1 < rows);
            const bool use_cache = cs_cached;
            for (int it = 0; it < n_iters_vec; ++it) {
                const int g = it * kTileTopKThreads + tid;
                float4 q = make_float4(-1e38f, -1e38f, -1e38f, -1e38f);
                int32_t base_v = -1;
                if (g < n_vec) {
                    q = src4[g];
                    const float4 cs = use_cache ? sm_cs[g] : cs4[g];
                    if (cache_now) sm_cs[g] = cs;
                    if (pos_rs) {
                        q.x *= cs.x;
                        q.y *= cs.y;
                        q.z *= cs.z;
                        q.w *= cs.w;
                    } else {
                        q.x *= rs * cs.x;
                        q.y *= rs * cs.y;
                        q.z *= rs * cs.z;
                        q.w *= rs * cs.w;
                    }
                    base_v = tile_start + (g << 2);
                }
                const bool h0 = (base_v >= 0) && isfinite(q.x) && topk_better(q.x, base_v, thr_v, thr_i);
                const bool h1 = (base_v >= 0) && isfinite(q.y) && topk_better(q.y, base_v + 1, thr_v, thr_i);
                const bool h2 = (base_v >= 0) && isfinite(q.z) && topk_better(q.z, base_v + 2, thr_v, thr_i);
                const bool h3 = (base_v >= 0) && isfinite(q.w) && topk_better(q.w, base_v + 3, thr_v, thr_i);
                if (__any_sync(0xffffffffu, h0 || h1 || h2 || h3)) {
                    warp_push(q.x, base_v >= 0 ? base_v : -1);
                    warp_push(q.y, base_v >= 0 ? base_v + 1 : -1);
                    warp_push(q.z, base_v >= 0 ? base_v + 2 : -1);
                    warp_push(q.w, base_v >= 0 ? base_v + 3 : -1);
                }
            }
            if (cache_now) cs_cached = true;
            if (tail_len > 0) {
                const int v = tile_vec_end + tid;
                const float lv = (v < tile_end)
                    ? (pos_rs ? (src[v] * col_scales[v]) : (src[v] * (rs * col_scales[v])))
                    : -1e38f;
                warp_push(lv, (v < tile_end) ? v : -1);
            }
        } else {
            const int len = tile_end - tile_start;
            const int n_iters = (len + kTileTopKThreads - 1) / kTileTopKThreads;
            for (int it = 0; it < n_iters; ++it) {
                const int off = it * kTileTopKThreads + tid;
                const int v = tile_start + off;
                const float lv = (v < tile_end)
                    ? (pos_rs ? (src[v] * col_scales[v]) : (src[v] * (rs * col_scales[v])))
                    : -1e38f;
                warp_push(lv, (v < tile_end) ? v : -1);
            }
        }
        __syncthreads();

        if (warp == 0) {
            const size_t out_base = ((size_t)row * (size_t)n_tiles + (size_t)tile) * (size_t)k;
            int ptr = 0;
            float cur_v = (lane < kTileTopKWarps) ? sm_cand_val[lane * k] : -1e38f;
            int32_t cur_i = (lane < kTileTopKWarps) ? sm_cand_id[lane * k] : 0x7fffffff;
            for (int r = 0; r < k; ++r) {
                float bv = cur_v;
                int32_t bi = cur_i;
                int32_t bw = (lane < kTileTopKWarps && cur_i != 0x7fffffff) ? lane : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                    const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                    if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                        bv = ov;
                        bi = oi;
                        bw = ow;
                    }
                }
                const int32_t win_w = __shfl_sync(0xffffffffu, bw, 0);
                if (lane == 0) {
                    if (win_w >= 0 && bi != 0x7fffffff) {
                        tile_ids[out_base + (size_t)r] = bi;
                        tile_vals[out_base + (size_t)r] = pos_rs ? (bv * rs) : bv;
                    } else {
                        tile_ids[out_base + (size_t)r] = -1;
                        tile_vals[out_base + (size_t)r] = -INFINITY;
                    }
                }
                if (lane == win_w) {
                    ++ptr;
                    if (ptr < k) {
                        cur_v = sm_cand_val[lane * k + ptr];
                        cur_i = sm_cand_id[lane * k + ptr];
                    } else {
                        cur_v = -1e38f;
                        cur_i = 0x7fffffff;
                    }
                }
            }
        }
        if (ri < 3 && row + 1 < rows) {
            __syncthreads();
        }
    }
    if (warp == 0 && lane == 0) {
        zf_pdl_trigger();
    }
}

int zf_topk_tiled_scaled(const float* logits, int ld, const int32_t* row_ids, int rows,
                         int vocab, int n_tile, int k,
                         const float* row_scales, const float* col_scales,
                         int32_t* tile_ids, float* tile_vals, cudaStream_t stream) {
    if (rows <= 0 || vocab <= 0 || n_tile <= 0 || k <= 0) return 0;
    if (k > kTileTopKMax) return cudaErrorInvalidValue;
    const int n_tiles = (vocab + n_tile - 1) / n_tile;
    const bool cs_ok = (n_tile <= 4096) && ((n_tile & 3) == 0) && (((uintptr_t)col_scales & 15u) == 0);
    if (rows >= 12 && cs_ok) {
        zf_launch_pdl(dim3((unsigned)n_tiles, (unsigned)((rows + 3) / 4)), kTileTopKThreads, 0, stream,
            topk_tiled_f32_scaled_r4_kernel, logits, ld, row_ids, rows, vocab, n_tile, k,
            row_scales, col_scales, tile_ids, tile_vals);
    } else if (rows >= 5 && cs_ok) {
        zf_launch_pdl(dim3((unsigned)n_tiles, (unsigned)((rows + 1) / 2)), kTileTopKThreads, 0, stream,
            topk_tiled_f32_scaled_r2_kernel, logits, ld, row_ids, rows, vocab, n_tile, k,
            row_scales, col_scales, tile_ids, tile_vals);
    } else {
        zf_launch_pdl(dim3((unsigned)rows, (unsigned)n_tiles), kTileTopKThreads, 0, stream,
            topk_tiled_f32_scaled_kernel, logits, ld, row_ids, rows, vocab, n_tile, k,
            row_scales, col_scales, tile_ids, tile_vals);
    }
    return cudaGetLastError();
}

static __device__ __forceinline__ int32_t remap_draft_id_inline(
    int32_t id, int prefix_cap, int tail_start) {
    if (id < 0 || prefix_cap <= 0) return id;
    return (id < prefix_cap) ? id : (tail_start + (id - prefix_cap));
}

// Mission #30: 1-warp register-resident k-way sorted merge over `n_tiles <= 128` sorted tiles.
// Reads only `n_tiles + k` `(id, val)` pairs from HBM (vs `k * n_tiles * k` in the naive scan)
// with zero `__syncthreads()` and exact `(val desc, id asc)` tie-breaking.
static __device__ __forceinline__ void warp_merge_sorted_tiles_128(
    const int32_t* __restrict__ tile_ids, const float* __restrict__ tile_vals,
    size_t src_base, int n_tiles, int k, int lane,
    int32_t* __restrict__ dst_ids, float* __restrict__ dst_vals,
    int prefix_cap = 0, int tail_start = 0) {
    constexpr int kSlots = 4; // 32 lanes * 4 = 128 tiles max
    int ptr[kSlots];
    float head_v[kSlots];
    int32_t head_i[kSlots];

    #pragma unroll
    for (int s = 0; s < kSlots; ++s) {
        const int t = lane + s * kWarp;
        if (t < n_tiles) {
            const size_t idx = src_base + size_t(t) * size_t(k);
            const int32_t cid = tile_ids[idx];
            const float cv = (cid >= 0) ? tile_vals[idx] : -1e38f;
            if (cid >= 0 && isfinite(cv)) {
                ptr[s] = 0;
                head_v[s] = cv;
                head_i[s] = cid;
            } else {
                ptr[s] = k;
                head_v[s] = -1e38f;
                head_i[s] = 0x7fffffff;
            }
        } else {
            ptr[s] = k;
            head_v[s] = -1e38f;
            head_i[s] = 0x7fffffff;
        }
    }

    for (int r = 0; r < k; ++r) {
        float bv = -1e38f;
        int32_t bi = 0x7fffffff;
        int32_t bslot = -1;
        #pragma unroll
        for (int s = 0; s < kSlots; ++s) {
            if (ptr[s] < k && (bslot < 0 || topk_better(head_v[s], head_i[s], bv, bi))) {
                bv = head_v[s];
                bi = head_i[s];
                bslot = s;
            }
        }
        int32_t bwin = (bslot >= 0) ? ((lane << 2) | bslot) : -1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const int32_t ow = __shfl_down_sync(0xffffffffu, bwin, off);
            if (ow >= 0 && (bwin < 0 || topk_better(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
                bwin = ow;
            }
        }
        const int32_t win = __shfl_sync(0xffffffffu, bwin, 0);
        if (lane == 0) {
            if (win >= 0 && bi != 0x7fffffff) {
                dst_ids[r] = remap_draft_id_inline(bi, prefix_cap, tail_start);
                dst_vals[r] = bv;
            } else {
                dst_ids[r] = -1;
                dst_vals[r] = -INFINITY;
            }
        }
        if (win >= 0 && (win >> 2) == lane) {
            const int s = win & 3;
            const int np = ptr[s] + 1;
            ptr[s] = np;
            if (np < k) {
                const int t = lane + s * kWarp;
                const size_t idx = src_base + size_t(t) * size_t(k) + size_t(np);
                const int32_t cid = tile_ids[idx];
                const float cv = (cid >= 0) ? tile_vals[idx] : -1e38f;
                if (cid >= 0 && isfinite(cv)) {
                    head_v[s] = cv;
                    head_i[s] = cid;
                } else {
                    ptr[s] = k;
                    head_v[s] = -1e38f;
                    head_i[s] = 0x7fffffff;
                }
            } else {
                head_v[s] = -1e38f;
                head_i[s] = 0x7fffffff;
            }
        }
    }
}

static __global__ void tile_topk_merge_final_fast_kernel(
    const int32_t* __restrict__ tile_ids, const float* __restrict__ tile_vals,
    int rows, int n_tiles, int k, int prefix_cap, int tail_start,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    zf_pdl_wait();
    const size_t src_base = size_t(row) * size_t(n_tiles) * size_t(k);
    const size_t dst_base = size_t(row) * size_t(k);
    warp_merge_sorted_tiles_128(
        tile_ids, tile_vals, src_base, n_tiles, k, threadIdx.x & 31,
        out_ids + dst_base, out_vals + dst_base, prefix_cap, tail_start);
}

// Mission #31: 4-warp PDL merge for `128 < n_tiles <= 512` (supports `n_tile=256/512` SM-saturating
// NVFP4/FP8 `lm_head` tile-TopK with 385..485 tiles in ~2 us, 0 spills).
static __global__ void tile_topk_merge_final_fast512_kernel(
    const int32_t* __restrict__ tile_ids, const float* __restrict__ tile_vals,
    int rows, int n_tiles, int k, int prefix_cap, int tail_start,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_chunks = (n_tiles + 127) >> 7;

    __shared__ int32_t sm_cids[4][kTileTopKMax];
    __shared__ float sm_cvals[4][kTileTopKMax];

    zf_pdl_wait();

    if (warp < n_chunks) {
        const int c_start = warp * 128;
        const int c_len = (c_start + 128 < n_tiles) ? 128 : (n_tiles - c_start);
        const size_t src_base = (size_t(row) * size_t(n_tiles) + size_t(c_start)) * size_t(k);
        warp_merge_sorted_tiles_128(
            tile_ids, tile_vals, src_base, c_len, k, lane, sm_cids[warp], sm_cvals[warp]);
    }
    __syncthreads();

    if (warp == 0) {
        int ptr = (lane < n_chunks) ? 0 : k;
        float hv = -1e38f;
        int32_t hi = 0x7fffffff;
        if (lane < n_chunks) {
            const int32_t cid = sm_cids[lane][0];
            const float cv = (cid >= 0) ? sm_cvals[lane][0] : -1e38f;
            if (cid >= 0 && isfinite(cv)) {
                hv = cv;
                hi = cid;
            } else {
                ptr = k;
            }
        }
        const size_t dst_base = size_t(row) * size_t(k);
        for (int r = 0; r < k; ++r) {
            float bv = (ptr < k) ? hv : -1e38f;
            int32_t bi = (ptr < k) ? hi : 0x7fffffff;
            int32_t bw = (ptr < k) ? lane : -1;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                if (win >= 0 && bi != 0x7fffffff) {
                    out_ids[dst_base + size_t(r)] = remap_draft_id_inline(bi, prefix_cap, tail_start);
                    out_vals[dst_base + size_t(r)] = bv;
                } else {
                    out_ids[dst_base + size_t(r)] = -1;
                    out_vals[dst_base + size_t(r)] = -INFINITY;
                }
            }
            if (win >= 0 && lane == win) {
                ++ptr;
                if (ptr < k) {
                    const int32_t cid = sm_cids[lane][ptr];
                    const float cv = (cid >= 0) ? sm_cvals[lane][ptr] : -1e38f;
                    if (cid >= 0 && isfinite(cv)) {
                        hv = cv;
                        hi = cid;
                    } else {
                        ptr = k;
                    }
                }
            }
        }
    }
}

static __global__ void tile_topk_merge_final_kernel(
    const int32_t* __restrict__ tile_ids, const float* __restrict__ tile_vals,
    int rows, int n_tiles, int k, int prefix_cap, int tail_start,
    int32_t* __restrict__ out_ids, float* __restrict__ out_vals) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int total = n_tiles * k;
    const size_t src_base = size_t(row) * size_t(total);
    const size_t dst_base = size_t(row) * size_t(k);

    __shared__ int32_t sm_picked_idx[kTileTopKMax];
    __shared__ float sm_red_val[kTileTopKWarps];
    __shared__ int32_t sm_red_id[kTileTopKWarps];
    __shared__ int32_t sm_red_idx[kTileTopKWarps];

    for (int r = 0; r < k; ++r) {
        float bv = -1e38f;
        int32_t bi = 0x7fffffff;
        int32_t bidx = -1;
        for (int idx = tid; idx < total; idx += kTileTopKThreads) {
            bool already = false;
            for (int p = 0; p < r; ++p) {
                if (sm_picked_idx[p] == idx) {
                    already = true;
                    break;
                }
            }
            if (already) continue;
            const int32_t cid = tile_ids[src_base + size_t(idx)];
            if (cid < 0) continue;
            const float cv = tile_vals[src_base + size_t(idx)];
            if (!isfinite(cv)) continue;
            if (bidx < 0 || topk_better(cv, cid, bv, bi)) {
                bv = cv;
                bi = cid;
                bidx = idx;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const int32_t oidx = __shfl_down_sync(0xffffffffu, bidx, off);
            if (oidx >= 0 && (bidx < 0 || topk_better(ov, oi, bv, bi))) {
                bv = ov;
                bi = oi;
                bidx = oidx;
            }
        }
        if (lane == 0) {
            sm_red_val[warp] = bv;
            sm_red_id[warp] = bi;
            sm_red_idx[warp] = bidx;
        }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < kTileTopKWarps) ? sm_red_val[lane] : -1e38f;
            int32_t gi = (lane < kTileTopKWarps) ? sm_red_id[lane] : 0x7fffffff;
            int32_t gidx = (lane < kTileTopKWarps) ? sm_red_idx[lane] : -1;
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, gv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, gi, off);
                const int32_t oidx = __shfl_down_sync(0xffffffffu, gidx, off);
                if (oidx >= 0 && (gidx < 0 || topk_better(ov, oi, gv, gi))) {
                    gv = ov;
                    gi = oi;
                    gidx = oidx;
                }
            }
            if (lane == 0) {
                sm_picked_idx[r] = gidx;
                if (gidx >= 0 && gi != 0x7fffffff) {
                    out_ids[dst_base + size_t(r)] = remap_draft_id_inline(gi, prefix_cap, tail_start);
                    out_vals[dst_base + size_t(r)] = gv;
                } else {
                    out_ids[dst_base + size_t(r)] = -1;
                    out_vals[dst_base + size_t(r)] = -INFINITY;
                }
            }
        }
        __syncthreads();
    }
}

int zf_tile_topk_merge_final_remap(const int32_t* tile_ids, const float* tile_vals,
                                   int rows, int n_tiles, int k,
                                   int prefix_cap, int tail_start,
                                   int32_t* out_ids, float* out_vals, cudaStream_t stream) {
    if (rows <= 0 || n_tiles <= 0 || k <= 0) return 0;
    if (k > kTileTopKMax) return cudaErrorInvalidValue;
    if (n_tiles <= 128) {
        zf_launch_pdl(rows, kWarp, 0, stream, tile_topk_merge_final_fast_kernel,
            tile_ids, tile_vals, rows, n_tiles, k, prefix_cap, tail_start, out_ids, out_vals);
    } else if (n_tiles <= 512) {
        zf_launch_pdl(rows, 4 * kWarp, 0, stream, tile_topk_merge_final_fast512_kernel,
            tile_ids, tile_vals, rows, n_tiles, k, prefix_cap, tail_start, out_ids, out_vals);
    } else {
        tile_topk_merge_final_kernel<<<rows, kTileTopKThreads, 0, stream>>>(
            tile_ids, tile_vals, rows, n_tiles, k, prefix_cap, tail_start, out_ids, out_vals);
    }
    return cudaGetLastError();
}

int zf_tile_topk_merge_final(const int32_t* tile_ids, const float* tile_vals,
                             int rows, int n_tiles, int k,
                             int32_t* out_ids, float* out_vals, cudaStream_t stream) {
    return zf_tile_topk_merge_final_remap(
        tile_ids, tile_vals, rows, n_tiles, k, 0, 0, out_ids, out_vals, stream);
}

// Mission #30: Single-CTA in-graph fused Top-K merge + exact `topk_candidates_to_probs` +
// exact Zero-Entropy chain verifier (`arXiv:2612.25280` Theorem 1).
// Eliminates `t * k * 8` B D2H copy + host softmax/nucleus/Gumbel-Max loop, returning 8 bytes
// `[accepted_count, bonus_or_corrected_token]` directly from inside the verify CUDA Graph.
static __global__ void tile_topk_merge_ze_verify_kernel(
    const int32_t* __restrict__ tile_ids, const float* __restrict__ tile_vals,
    int rows, int n_tiles, int k, const ZfZeVerifyMeta* __restrict__ meta_dev,
    int32_t* __restrict__ out_acc_and_bonus) {
    constexpr int kMaxRows = 16;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= rows) return;

    __shared__ int32_t sm_ids[kMaxRows][kTileTopKMax];
    __shared__ float sm_vals[kMaxRows][kTileTopKMax];
    __shared__ int32_t sm_cids[kMaxRows][4][kTileTopKMax];
    __shared__ float sm_cvals[kMaxRows][4][kTileTopKMax];
    __shared__ int32_t sm_z[kMaxRows];

    zf_pdl_wait();

    const size_t src_base = size_t(w) * size_t(n_tiles) * size_t(k);
    if (n_tiles <= 128) {
        warp_merge_sorted_tiles_128(
            tile_ids, tile_vals, src_base, n_tiles, k, lane, sm_ids[w], sm_vals[w]);
    } else {
        const int n_chunks = (n_tiles + 127) >> 7;
        for (int c = 0; c < n_chunks; ++c) {
            const int c_start = c * 128;
            const int c_len = (c_start + 128 < n_tiles) ? 128 : (n_tiles - c_start);
            warp_merge_sorted_tiles_128(
                tile_ids, tile_vals, src_base + size_t(c_start) * size_t(k), c_len, k, lane,
                sm_cids[w][c], sm_cvals[w][c]);
        }
        __syncwarp();
        int ptr = (lane < n_chunks) ? 0 : k;
        float hv = -1e38f;
        int32_t hi = 0x7fffffff;
        if (lane < n_chunks) {
            const int32_t cid = sm_cids[w][lane][0];
            const float cv = (cid >= 0) ? sm_cvals[w][lane][0] : -1e38f;
            if (cid >= 0 && isfinite(cv)) {
                hv = cv;
                hi = cid;
            } else {
                ptr = k;
            }
        }
        for (int r = 0; r < k; ++r) {
            float bv = (ptr < k) ? hv : -1e38f;
            int32_t bi = (ptr < k) ? hi : 0x7fffffff;
            int32_t bw = (ptr < k) ? lane : -1;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                if (win >= 0 && bi != 0x7fffffff) {
                    sm_ids[w][r] = bi;
                    sm_vals[w][r] = bv;
                } else {
                    sm_ids[w][r] = -1;
                    sm_vals[w][r] = -INFINITY;
                }
            }
            if (win >= 0 && lane == win) {
                ++ptr;
                if (ptr < k) {
                    const int32_t cid = sm_cids[w][lane][ptr];
                    const float cv = (cid >= 0) ? sm_cvals[w][lane][ptr] : -1e38f;
                    if (cid >= 0 && isfinite(cv)) {
                        hv = cv;
                        hi = cid;
                    } else {
                        ptr = k;
                    }
                }
            }
        }
    }

    const ZfZeVerifyMeta meta = *meta_dev;
    if (lane == 0) {
        const int32_t* ids = sm_ids[w];
        const float* logits = sm_vals[w];
        int len = 0;
        while (len < k && ids[len] >= 0) ++len;
        int32_t z_tok = 0;
        if (len > 0) {
            const int32_t first_id = ids[0];
            const float max_logit = logits[0];
            const float temperature = meta.temperature;
            if (temperature <= 0.0f || len == 1 || !isfinite(max_logit)) {
                z_tok = first_id;
            } else {
                const int n = (meta.top_k > 0 && meta.top_k < len) ? meta.top_k : len;
                float weights[kTileTopKMax];
                float total = 0.0f;
                for (int i = 0; i < n; ++i) {
                    const float l = logits[i];
                    float wt = 0.0f;
                    if (isfinite(l)) {
                        wt = (l == max_logit) ? 1.0f : expf((l - max_logit) / temperature);
                    }
                    weights[i] = wt;
                    total += wt;
                }
                if (total <= 0.0f || !isfinite(total)) {
                    z_tok = first_id;
                } else {
                    for (int i = 0; i < n; ++i) weights[i] /= total;
                    const float min_weight = meta.min_p * weights[0];
                    const float nucleus = fminf(fmaxf(meta.top_p, 0.0f), 1.0f);
                    float retained = 0.0f;
                    int keep = 0;
                    for (int i = 0; i < n; ++i) {
                        const float p = weights[i];
                        if (!(p > 0.0f && p >= min_weight)) break;
                        retained += p;
                        keep = i + 1;
                        if (nucleus < 1.0f && retained >= nucleus) break;
                    }
                    if (keep == 0 || retained <= 0.0f) {
                        z_tok = first_id;
                    } else {
                        const float inv = 1.0f / retained;
                        const uint64_t tape_pos = meta.base_pos + 1ULL + uint64_t(w);
                        uint32_t best_tok = uint32_t(ids[0]);
                        float best_score = -INFINITY;
                        for (int i = 0; i < keep; ++i) {
                            const float p = weights[i] * inv;
                            if (p > 0.0f) {
                                const uint32_t tok = uint32_t(ids[i]);
                                const float score = logf(p) + ze_gumbel_f32(meta.seed, tape_pos, tok);
                                if (score > best_score || (score == best_score && tok < best_tok)) {
                                    best_score = score;
                                    best_tok = tok;
                                }
                            }
                        }
                        z_tok = int32_t(best_tok);
                    }
                }
            }
        }
        sm_z[w] = z_tok;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int gamma = rows - 1;
        int acc = gamma;
        int32_t bonus = sm_z[gamma];
        for (int i = 0; i < gamma; ++i) {
            if (meta.draft_tokens[i] != sm_z[i]) {
                acc = i;
                bonus = sm_z[i];
                break;
            }
        }
        out_acc_and_bonus[0] = acc;
        out_acc_and_bonus[1] = bonus;
    }
}

int zf_tile_topk_merge_ze_verify(const int32_t* tile_ids, const float* tile_vals,
                                 int rows, int n_tiles, int k,
                                 const ZfZeVerifyMeta* meta_dev,
                                 int32_t* out_acc_and_bonus, cudaStream_t stream) {
    if (rows <= 0 || n_tiles <= 0 || k <= 0) return 0;
    if (rows > 16 || n_tiles > 512 || k > kTileTopKMax || !meta_dev || !out_acc_and_bonus) {
        return (int)cudaErrorInvalidValue;
    }
    zf_launch_pdl(1, rows * kWarp, 0, stream, tile_topk_merge_ze_verify_kernel,
        tile_ids, tile_vals, rows, n_tiles, k, meta_dev, out_acc_and_bonus);
    return cudaGetLastError();
}

// ======================================================================================
// 6. Mission #12 — Hua-JetFlash (JetSpec + JetSpec++ Retrofit on RadixArk DFlash-2)
//    - Tree-causal grouped dynamic conv walking `parent_indices` (ZERO sibling leakage)
//    - Tree-causal SWA-2048 GQA attention with dense `[N, N]` ancestor mask + `node_depths`
//    - Batched `candidate_selector` (rank=256, top_k=16) tree-edge branch scorer
//    - JetSpec++ algebraic GDN verify (`q @ (dS + k*delta^T) = d(q@S) + (q@k)*delta^T`)
//      emitting compact `delta_keep` + reduction-free winning-path GDN delta commit
// ======================================================================================

// Tree-causal grouped dynamic causal conv (`k = kernel_size`, `g = group_size`):
// Walks `parents[node]` `off` edges back instead of linear `t - off` so siblings never leak.
// Bit-identical to `zf_dflash2_dyn_conv` when `parents[t] == t - 1`.
static __global__ void dflash2_dyn_conv_tree_kernel(
    const float* x, const float* dyn_proj, const float* base_kernel,
    const int32_t* parents, int n_nodes, int hidden_size,
    int kernel_size, int group_size, int phase, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_nodes * hidden_size;
    if (idx >= total) return;
    const int node = idx / hidden_size;
    const int c = idx % hidden_size;
    const int groups = hidden_size / group_size;
    const int g = c / group_size;
    const size_t dyn_row_stride = size_t(2) * size_t(kernel_size) * size_t(groups);
    const size_t dyn_phase_off = size_t(phase) * size_t(kernel_size) * size_t(groups);
    const size_t base_phase_off = size_t(phase) * size_t(kernel_size) * size_t(hidden_size);

    float acc = 0.0f;
    int cur = node;
    for (int off = 0; off < kernel_size; ++off) {
        if (cur >= 0) {
            const float xv = x[size_t(cur) * size_t(hidden_size) + c];
            const float bw = base_kernel[base_phase_off + size_t(off) * size_t(hidden_size) + c];
            const float dw = dyn_proj[size_t(node) * dyn_row_stride + dyn_phase_off + size_t(off) * size_t(groups) + g];
            acc = fmaf(bw + dw, xv, acc);
            cur = parents[cur];
        } else {
            break;
        }
    }
    out[idx] = acc;
}

int zf_dflash2_dyn_conv_tree(const float* x, const float* dyn_proj, const float* base_kernel,
                             const int32_t* parents, int n_nodes, int hidden_size,
                             int kernel_size, int group_size, int phase, float* out,
                             cudaStream_t stream) {
    if (n_nodes <= 0 || hidden_size <= 0 || kernel_size <= 0 || group_size <= 0) return 0;
    const int total = n_nodes * hidden_size;
    dflash2_dyn_conv_tree_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        x, dyn_proj, base_kernel, parents, n_nodes, hidden_size, kernel_size, group_size, phase, out);
    return cudaGetLastError();
}

// Tree-causal DFlash-2 SWA-2048 GQA attention reading constant-size rotating BF16 context KV ring
// + FP32 tree block K/V. Context visibility uses exact `node_depths[s]` (NOT flat node index `s`),
// and tree visibility attends to node `j` iff `ancestor_mask[s * n_nodes + j] != 0`.
static __global__ void dflash2_swa_tree_attn_bf16_kernel(
    const float* q_tree, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
    int ring_cap, int ring_start, int ctx_len, int sliding_window,
    const float* k_tree, const float* v_tree, int n_nodes,
    const uint8_t* ancestor_mask, const int32_t* node_depths,
    int Hq, int Hkv, int dim, float scale, float* out) {
    constexpr int kMaxParts = 8;
    const int s = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (s >= n_nodes || h >= Hq) return;
    const int kh = h / (Hq / Hkv);
    const int kv_stride = Hkv * dim;
    const int q_stride = Hq * dim;
    const float* q_row = q_tree + size_t(s) * q_stride + size_t(h) * dim;

    float qv[kMaxParts];
    float acc[kMaxParts];
    const int n_parts = (dim + kWarp - 1) / kWarp;
    for (int p = 0; p < n_parts; ++p) {
        const int i = p * kWarp + lane;
        qv[p] = i < dim ? q_row[i] : 0.0f;
        acc[p] = 0.0f;
    }

    float row_max = -1e30f;
    float row_sum = 0.0f;
    const int depth_s = node_depths ? node_depths[s] : s;
    const int ctx_first = (sliding_window > 0) ? max(0, (ctx_len + depth_s) - (sliding_window - 1)) : 0;
    for (int ci = ctx_first; ci < ctx_len; ++ci) {
        const int rslot = (ring_start + ci) % ring_cap;
        const uint16_t* kr = k_ctx_ring + size_t(rslot) * kv_stride + size_t(kh) * dim;
        const uint16_t* vr = v_ctx_ring + size_t(rslot) * kv_stride + size_t(kh) * dim;
        float dot = 0.0f;
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) {
                const float kv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&kr[i]));
                dot = fmaf(qv[p], kv, dot);
            }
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
        alpha = __shfl_sync(0xffffffffu, alpha, 0);
        beta = __shfl_sync(0xffffffffu, beta, 0);
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) {
                const float vv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&vr[i]));
                acc[p] = fmaf(beta, vv, acc[p] * alpha);
            }
        }
    }

    const uint8_t* mask_row = ancestor_mask + size_t(s) * size_t(n_nodes);
    for (int j = 0; j < n_nodes; ++j) {
        if (mask_row[j] == 0) continue;
        const float* kr = k_tree + size_t(j) * kv_stride + size_t(kh) * dim;
        const float* vr = v_tree + size_t(j) * kv_stride + size_t(kh) * dim;
        float dot = 0.0f;
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) dot = fmaf(qv[p], kr[i], dot);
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
        alpha = __shfl_sync(0xffffffffu, alpha, 0);
        beta = __shfl_sync(0xffffffffu, beta, 0);
        for (int p = 0; p < n_parts; ++p) {
            const int i = p * kWarp + lane;
            if (i < dim) acc[p] = fmaf(beta, vr[i], acc[p] * alpha);
        }
    }

    row_sum = __shfl_sync(0xffffffffu, row_sum, 0);
    const float inv = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
    float* dst = out + size_t(s) * q_stride + size_t(h) * dim;
    for (int p = 0; p < n_parts; ++p) {
        const int i = p * kWarp + lane;
        if (i < dim) dst[i] = acc[p] * inv;
    }
}

int zf_dflash2_swa_tree_attn_bf16(const float* q_tree, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
                                  int ring_cap, int ring_start, int ctx_len, int sliding_window,
                                  const float* k_tree, const float* v_tree, int n_nodes,
                                  const uint8_t* ancestor_mask, const int32_t* node_depths,
                                  int Hq, int Hkv, int dim, float scale, float* out, cudaStream_t stream) {
    if (n_nodes <= 0 || Hq <= 0 || dim <= 0) return 0;
    dflash2_swa_tree_attn_bf16_kernel<<<dim3(n_nodes, Hq), kWarp, 0, stream>>>(
        q_tree, k_ctx_ring, v_ctx_ring, ring_cap, ring_start, ctx_len, sliding_window,
        k_tree, v_tree, n_nodes, ancestor_mask, node_depths, Hq, Hkv, dim, scale, out);
    return cudaGetLastError();
}

// Batched `candidate_selector` (`rank=256, top_k=16`) tree-branch scorer:
// Reuses existing `predecessor_codebook` / `successor_codebook` / `h_proj` to score all
// `n_edges` parent->child expansions in parallel (1 warp per `(cand, edge)`), avoiding
// full `248,320`-vocab `lm_head` matmuls for tree branch pruning.
static __global__ void dflash2_markov_tree_scores_kernel(
    const int32_t* edge_parent_toks, const int32_t* edge_child_slots, int n_edges,
    const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
    const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
    int top_k, int rank, float out_mul, float inv_temp, float* out_scores) {
    const int c = blockIdx.x;
    const int e = blockIdx.y;
    const int lane = threadIdx.x;
    if (c >= top_k || e >= n_edges) return;
    const int32_t pred_id = edge_parent_toks[e];
    const int32_t slot = edge_child_slots[e];
    const int32_t cid = cand_ids_all[size_t(slot) * size_t(top_k) + size_t(c)];
    const float unary = unary_logits_all[size_t(slot) * size_t(top_k) + size_t(c)];
    const float* hp = h_proj_all + size_t(slot) * size_t(rank);
    const uint16_t* pr = pred_cb_bf16 + size_t(pred_id) * size_t(rank);
    const uint16_t* sr = succ_cb_bf16 + size_t(cid) * size_t(rank);

    float acc = 0.0f;
    for (int r = lane; r < rank; r += kWarp) {
        const float pv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&pr[r]));
        const float sv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sr[r]));
        acc = fmaf(pv * hp[r], sv, acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        out_scores[size_t(e) * size_t(top_k) + size_t(c)] = (unary + acc) * out_mul * inv_temp;
    }
}

int zf_dflash2_markov_tree_scores(const int32_t* edge_parent_toks, const int32_t* edge_child_slots, int n_edges,
                                  const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
                                  const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
                                  int top_k, int rank, float out_mul, float inv_temp, float* out_scores,
                                  cudaStream_t stream) {
    if (n_edges <= 0 || top_k <= 0 || rank <= 0) return 0;
    dflash2_markov_tree_scores_kernel<<<dim3(top_k, n_edges), kWarp, 0, stream>>>(
        edge_parent_toks, edge_child_slots, n_edges, cand_ids_all, unary_logits_all, h_proj_all,
        pred_cb_bf16, succ_cb_bf16, top_k, rank, out_mul, inv_temp, out_scores);
    return cudaGetLastError();
}

// Mission #47 Pillar 1: Single-launch GPU-resident Markov delayed-tree builder.
// Executes all depths `1..=max_depth` on device in 1 CTA (4 warps = 128 threads, all
// scratch in `__shared__` -> 0 B stack / 0 B register spills on sm_120a), with exact
// parity against `zf_dflash2_markov_tree_scores` + `topk_candidates_to_probs` +
// `sample_siblings_without_replacement` + `sample_from_probs_with_u`.
static constexpr float kDFlash2TreeF32Eps = 1.1920928955078125e-7f;

static __device__ int dflash2_topk_to_probs_dev(
    const int32_t* __restrict__ cids,
    const float* __restrict__ scores,
    int top_k,
    float top_p,
    float min_p,
    int eff_top_k,
    float* __restrict__ weights,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_probs) {
    int len = 0;
    while (len < top_k && cids[len] >= 0) {
        ++len;
    }
    if (len == 0) return 0;
    const int32_t first_id = cids[0];
    const float max_logit = scores[0];
    if (len == 1 || !isfinite(max_logit)) {
        out_ids[0] = first_id;
        out_probs[0] = 1.0f;
        return 1;
    }
    const int n = (eff_top_k > 0 && eff_top_k < len) ? eff_top_k : len;
    float total = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float l = scores[i];
        const float w = isfinite(l) ? (l == max_logit ? 1.0f : expf(l - max_logit)) : 0.0f;
        weights[i] = w;
        total += w;
    }
    if (!(total > 0.0f) || !isfinite(total)) {
        out_ids[0] = first_id;
        out_probs[0] = 1.0f;
        return 1;
    }
    for (int i = 0; i < n; ++i) {
        weights[i] /= total;
    }
    const float min_weight = min_p * weights[0];
    const float nucleus = fminf(fmaxf(top_p, 0.0f), 1.0f);
    float retained = 0.0f;
    int keep = 0;
    for (int i = 0; i < n; ++i) {
        const float p = weights[i];
        if (!(p > 0.0f && p >= min_weight)) break;
        retained += p;
        keep = i + 1;
        if (nucleus < 1.0f && retained >= nucleus) break;
    }
    if (keep == 0 || !(retained > 0.0f)) {
        out_ids[0] = first_id;
        out_probs[0] = 1.0f;
        return 1;
    }
    const float inv = 1.0f / retained;
    for (int i = 0; i < keep; ++i) {
        out_ids[i] = cids[i];
        out_probs[i] = weights[i] * inv;
    }
    return keep;
}

static __device__ int32_t dflash2_sample_from_probs_dev(
    const int32_t* __restrict__ ids,
    const float* __restrict__ probs,
    int len,
    float u) {
    if (len <= 0) return 0;
    float total = 0.0f;
    for (int i = 0; i < len; ++i) total += probs[i];
    const float uc = fminf(fmaxf(u, 0.0f), 1.0f - kDFlash2TreeF32Eps);
    float draw = uc * total;
    for (int i = 0; i < len; ++i) {
        draw -= probs[i];
        if (draw < 0.0f) return ids[i];
    }
    return ids[len - 1];
}

static __global__ void dflash2_build_delayed_tree_gpu_kernel(
    const ZfDFlash2TreeMeta* __restrict__ meta_dev,
    const int32_t* __restrict__ cand_ids_all,
    const float* __restrict__ unary_logits_all,
    const float* __restrict__ h_proj_all,
    const uint16_t* __restrict__ pred_cb_bf16,
    const uint16_t* __restrict__ succ_cb_bf16,
    int top_k,
    int rank,
    ZfDFlash2TreeOut* __restrict__ out_dev) {
    __shared__ ZfDFlash2TreeMeta sm_meta;
    __shared__ int32_t sm_cids[ZF_DFLASH2_TREE_MAX_TOPK];
    __shared__ float sm_scores[ZF_DFLASH2_TREE_MAX_NODES][ZF_DFLASH2_TREE_MAX_TOPK];
    __shared__ float sm_weights[ZF_DFLASH2_TREE_MAX_TOPK];
    __shared__ int32_t sm_q_ids[ZF_DFLASH2_TREE_MAX_TOPK];
    __shared__ float sm_q_probs[ZF_DFLASH2_TREE_MAX_TOPK];
    __shared__ int32_t sm_dtoks[ZF_DFLASH2_TREE_MAX_NODES];
    __shared__ int32_t sm_edge_nodes[ZF_DFLASH2_TREE_MAX_NODES];
    __shared__ int32_t sm_edge_parents[ZF_DFLASH2_TREE_MAX_NODES];
    __shared__ int32_t sm_picked[ZF_DFLASH2_TREE_MAX_NODES];
    __shared__ int32_t sm_n_edges;
    __shared__ int32_t sm_cur_branch_k;
    __shared__ int32_t sm_cur_num_nodes;

    const int tid = threadIdx.x;
    const int warp = tid / kWarp;
    const int lane = tid % kWarp;

    if (tid == 0) {
        sm_meta = *meta_dev;
        sm_dtoks[0] = sm_meta.anchor_id;
        sm_cur_branch_k = sm_meta.branch_k;
        sm_cur_num_nodes = sm_meta.num_nodes;
        out_dev->dprobs_len[0] = 0;
    }
    __syncthreads();

    const int fork = sm_meta.fork_node;
    const int fork_child_depth = sm_meta.depths[fork] + 1;
    const int max_depth = sm_meta.max_depth;

    for (int dep = 1; dep <= max_depth; ++dep) {
        const int slot_idx = dep - 1;
        if (tid < top_k) {
            sm_cids[tid] = cand_ids_all[size_t(slot_idx) * size_t(top_k) + size_t(tid)];
        }
        if (tid == 0) {
            if (dep == fork_child_depth) {
                sm_n_edges = 1;
                sm_edge_nodes[0] = fork;
                sm_edge_parents[0] = sm_dtoks[fork];
            } else {
                int ne = 0;
                for (int nid = 1; nid < sm_cur_num_nodes; ++nid) {
                    if (sm_meta.depths[nid] == dep) {
                        sm_edge_nodes[ne] = nid;
                        sm_edge_parents[ne] = sm_dtoks[sm_meta.parent_idx[nid]];
                        ++ne;
                    }
                }
                sm_n_edges = ne;
            }
        }
        __syncthreads();

        const int n_edges = sm_n_edges;
        if (n_edges == 0) continue;

        const int total_pairs = n_edges * top_k;
        constexpr int kNumWarps = kThreads / kWarp;
        const float* hp = h_proj_all + size_t(slot_idx) * size_t(rank);
        for (int pair = warp; pair < total_pairs; pair += kNumWarps) {
            const int e = pair / top_k;
            const int c = pair % top_k;
            const int32_t pred_id = sm_edge_parents[e];
            const int32_t cid = sm_cids[c];
            if (cid < 0 || pred_id < 0) {
                if (lane == 0) sm_scores[e][c] = -INFINITY;
                continue;
            }
            const float unary = unary_logits_all[size_t(slot_idx) * size_t(top_k) + size_t(c)];
            const uint16_t* pr = pred_cb_bf16 + size_t(pred_id) * size_t(rank);
            const uint16_t* sr = succ_cb_bf16 + size_t(cid) * size_t(rank);
            float acc = 0.0f;
            for (int r = lane; r < rank; r += kWarp) {
                const float pv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&pr[r]));
                const float sv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&sr[r]));
                acc = fmaf(pv * hp[r], sv, acc);
            }
            acc = warp_sum(acc);
            if (lane == 0) {
                sm_scores[e][c] = (unary + acc) * sm_meta.out_mul * sm_meta.inv_temp;
            }
        }
        __syncthreads();

        if (tid == 0) {
            if (dep == fork_child_depth) {
                const int q_len = dflash2_topk_to_probs_dev(
                    sm_cids, sm_scores[0], top_k, sm_meta.top_p, sm_meta.min_p, sm_meta.eff_top_k,
                    sm_weights, sm_q_ids, sm_q_probs);
                int n_picked = 0;
                for (int j = 0; j < sm_meta.branch_k; ++j) {
                    double rem_sum = 0.0;
                    for (int i = 0; i < q_len; ++i) {
                        const float p = sm_q_probs[i];
                        if (!(p > 0.0f)) continue;
                        bool used = false;
                        for (int u = 0; u < n_picked; ++u) {
                            if (sm_picked[u] == sm_q_ids[i]) {
                                used = true;
                                break;
                            }
                        }
                        if (!used) rem_sum += double(p);
                    }
                    if (rem_sum <= 1e-12) break;
                    const float inv = float(1.0 / rem_sum);
                    const int cn = sm_meta.fork_children[j];
                    int q_tilde_len = 0;
                    for (int i = 0; i < q_len; ++i) {
                        const float p = sm_q_probs[i];
                        if (!(p > 0.0f)) continue;
                        bool used = false;
                        for (int u = 0; u < n_picked; ++u) {
                            if (sm_picked[u] == sm_q_ids[i]) {
                                used = true;
                                break;
                            }
                        }
                        if (!used) {
                            out_dev->dprobs_ids[cn][q_tilde_len] = sm_q_ids[i];
                            out_dev->dprobs_probs[cn][q_tilde_len] = p * inv;
                            ++q_tilde_len;
                        }
                    }
                    out_dev->dprobs_len[cn] = q_tilde_len;
                    const int32_t tok = dflash2_sample_from_probs_dev(
                        out_dev->dprobs_ids[cn], out_dev->dprobs_probs[cn], q_tilde_len, sm_meta.uniforms[cn]);
                    sm_picked[n_picked++] = tok;
                    sm_dtoks[cn] = tok;
                }
                if (n_picked < sm_meta.branch_k) {
                    sm_cur_branch_k = n_picked;
                    sm_cur_num_nodes = sm_meta.trunk_len + n_picked * sm_meta.branch_depth;
                }
            } else {
                for (int e = 0; e < n_edges; ++e) {
                    const int nid = sm_edge_nodes[e];
                    const int q_len = dflash2_topk_to_probs_dev(
                        sm_cids, sm_scores[e], top_k, sm_meta.top_p, sm_meta.min_p, sm_meta.eff_top_k,
                        sm_weights, out_dev->dprobs_ids[nid], out_dev->dprobs_probs[nid]);
                    out_dev->dprobs_len[nid] = q_len;
                    sm_dtoks[nid] = dflash2_sample_from_probs_dev(
                        out_dev->dprobs_ids[nid], out_dev->dprobs_probs[nid], q_len, sm_meta.uniforms[nid]);
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_dev->actual_branch_k = sm_cur_branch_k;
        out_dev->actual_num_nodes = sm_cur_num_nodes;
        for (int i = 0; i < sm_cur_num_nodes; ++i) {
            out_dev->dtoks[i] = sm_dtoks[i];
        }
    }
}

int zf_dflash2_build_delayed_tree_gpu(const ZfDFlash2TreeMeta* meta_dev,
                                      const int32_t* cand_ids_all, const float* unary_logits_all,
                                      const float* h_proj_all, const uint16_t* pred_cb_bf16,
                                      const uint16_t* succ_cb_bf16, int top_k, int rank,
                                      ZfDFlash2TreeOut* out_dev, cudaStream_t stream) {
    if (!meta_dev || !out_dev || top_k <= 0 || top_k > ZF_DFLASH2_TREE_MAX_TOPK || rank <= 0) {
        return cudaErrorInvalidValue;
    }
    dflash2_build_delayed_tree_gpu_kernel<<<1, kThreads, 0, stream>>>(
        meta_dev, cand_ids_all, unary_logits_all, h_proj_all,
        pred_cb_bf16, succ_cb_bf16, top_k, rank, out_dev);
    return cudaGetLastError();
}

// JetSpec++ Algebraic GDN Verify (`gdn_recurrence_tiled.py` + `verify_commitdelta27b.py`):
// Computes `kv = k @ (d*S)` AND `qs = q @ (d*S)` in ONE single pass over register-resident `S`,
// then `o = qs + (q @ k) * delta` (1 reduction sync per token instead of 2!), and saves compact
// `out_delta[N, Hv, 128]` + `out_decay[N, Hv]` for reduction-free winning-path commit.
static __global__ void gdn_chain_algebra_verify128_kernel(
    const float* qkv, const float* g, const float* beta,
    const float* ssm_state_pool, int slot, int N, int Hk, int Hv,
    float* out, float* out_delta, float* out_decay) {
    constexpr int warps = kThreads / kWarp;
    constexpr int rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp;
    const int h = blockIdx.x;
    if (h >= Hv) return;
    const int hk = h / (Hv / Hk);
    const int qk = Hk * 128;
    const int C = 2 * qk + Hv * 128;

    const float4* src_state = reinterpret_cast<const float4*>(ssm_state_pool + (size_t(slot) * size_t(Hv) + size_t(h)) * 128 * 128);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) s[i] = src_state[(warp + i * warps) * kWarp + lane];

    __shared__ float q[128], k[128], decay, bet, qk_dot_s;
    __shared__ float4 v[kWarp], partial_k[warps][kWarp], partial_q[warps][kWarp];
    __shared__ float partial_qk[warps];

    for (int nid = 0; nid < N; ++nid) {
        const float* x = qkv + size_t(nid) * size_t(C) + size_t(hk) * 128;
        const size_t gh = size_t(nid) * size_t(Hv) + size_t(h);
        const float q_t = x[tid];
        const float k_t = x[qk + tid];
        q[tid] = q_t;
        k[tid] = k_t;
        if (warp == 0) {
            v[lane] = reinterpret_cast<const float4*>(qkv + size_t(nid) * size_t(C) + 2 * qk + size_t(h) * 128)[lane];
        }
        const float qk_w = warp_sum(q_t * k_t);
        if (lane == 0) partial_qk[warp] = qk_w;
        if (tid == 0) {
            decay = expf(g[gh]);
            bet = beta[gh];
        }
        __syncthreads();

        if (tid == 0) {
            float s_qk = 0.0f;
            #pragma unroll
            for (int w = 0; w < warps; ++w) s_qk += partial_qk[w];
            qk_dot_s = s_qk;
            if (out_decay) out_decay[gh] = decay;
        }

        // Single pass over register-resident `s[rows]` computes BOTH `kv = k @ (d*S)` AND `qs = q @ (d*S)`.
        float4 kv = make_float4(0, 0, 0, 0);
        float4 qs = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            s[i] = scale4(s[i], decay);
            kv = fma4(s[i], k[row], kv);
            qs = fma4(s[i], q[row], qs);
        }
        partial_k[warp][lane] = kv;
        partial_q[warp][lane] = qs;
        __syncthreads();

        float4 dot_k = make_float4(0, 0, 0, 0);
        float4 dot_q = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int w = 0; w < warps; ++w) {
            const float4 pk = partial_k[w][lane];
            const float4 pq = partial_q[w][lane];
            dot_k = make_float4(dot_k.x + pk.x, dot_k.y + pk.y, dot_k.z + pk.z, dot_k.w + pk.w);
            dot_q = make_float4(dot_q.x + pq.x, dot_q.y + pq.y, dot_q.z + pq.z, dot_q.w + pq.w);
        }
        const float4 vv = v[lane];
        const float4 delta = scale4(make_float4(vv.x - dot_k.x, vv.y - dot_k.y, vv.z - dot_k.z, vv.w - dot_k.w), bet);
        if (warp == 0) {
            // Algebraic identity: q @ (d*S + k*delta^T) = (q @ d*S) + (q @ k) * delta^T
            const float4 out_v = fma4(delta, qk_dot_s, dot_q);
            reinterpret_cast<float4*>(out + gh * 128)[lane] = out_v;
            if (out_delta) {
                reinterpret_cast<float4*>(out_delta + gh * 128)[lane] = delta;
            }
        }
        if (nid + 1 < N) {
            #pragma unroll
            for (int i = 0; i < rows; ++i) {
                const int row = warp + i * warps;
                s[i] = fma4(delta, k[row], s[i]);
            }
            __syncthreads();
        }
    }
}

int zf_gdn_chain_algebra_verify128(const float* qkv, const float* g, const float* beta,
                                   const float* ssm_state_pool, int slot, int N, int Hk, int Hv,
                                   float* out, float* out_delta, float* out_decay, cudaStream_t stream) {
    if (N <= 0 || Hv <= 0) return 0;
    gdn_chain_algebra_verify128_kernel<<<Hv, kThreads, 0, stream>>>(
        qkv, g, beta, ssm_state_pool, slot, N, Hk, Hv, out, out_delta, out_decay);
    return cudaGetLastError();
}

// JetSpec++ Reduction-Free GDN Winning-Path Commit (`verify_commitdelta27b.py`):
// Advances `ssm_state_pool[slot]` along `path_nodes[0..path_len-1]` directly from saved
// `(k, delta, decay)` — ZERO `k @ S` reductions, ZERO `expf()`, ZERO cross-warp syncs!
static __global__ void gdn_commit_delta_path128_kernel(
    const float* qkv, const float* delta_keep, const float* decay_keep,
    float* ssm_state_pool, int slot, const int32_t* path_nodes, int path_len, int Hk, int Hv) {
    constexpr int warps = kThreads / kWarp;
    constexpr int rows = 128 / warps;
    const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp;
    const int h = blockIdx.x;
    if (h >= Hv) return;
    const int hk = h / (Hv / Hk);
    const int qk = Hk * 128;
    const int C = 2 * qk + Hv * 128;

    float4* state = reinterpret_cast<float4*>(ssm_state_pool + (size_t(slot) * size_t(Hv) + size_t(h)) * 128 * 128);
    float4 s[rows];
    #pragma unroll
    for (int i = 0; i < rows; ++i) s[i] = state[(warp + i * warps) * kWarp + lane];

    __shared__ float k_sh[128], decay_sh;
    __shared__ float4 delta_sh[kWarp];

    for (int p = 0; p < path_len; ++p) {
        const int nid = path_nodes[p];
        const size_t gh = size_t(nid) * size_t(Hv) + size_t(h);
        const float* x = qkv + size_t(nid) * size_t(C) + size_t(hk) * 128;
        k_sh[tid] = x[qk + tid];
        if (warp == 0) {
            delta_sh[lane] = reinterpret_cast<const float4*>(delta_keep + gh * 128)[lane];
        }
        if (tid == 0) {
            decay_sh = decay_keep[gh];
        }
        __syncthreads();

        const float4 d4 = delta_sh[lane];
        const float dec = decay_sh;
        #pragma unroll
        for (int i = 0; i < rows; ++i) {
            const int row = warp + i * warps;
            s[i] = fma4(d4, k_sh[row], scale4(s[i], dec));
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < rows; ++i) state[(warp + i * warps) * kWarp + lane] = s[i];
}

int zf_gdn_commit_delta_path128(const float* qkv, const float* delta_keep, const float* decay_keep,
                                float* ssm_state_pool, int slot, const int32_t* path_nodes,
                                int path_len, int Hk, int Hv, cudaStream_t stream) {
    if (path_len <= 0 || Hv <= 0) return 0;
    gdn_commit_delta_path128_kernel<<<Hv, kThreads, 0, stream>>>(
        qkv, delta_keep, decay_keep, ssm_state_pool, slot, path_nodes, path_len, Hk, Hv);
    return cudaGetLastError();
}

// ======================================================================================
// Mission #13 (`Hua-HyperSpec`): LoopMax carry_norm, DNeo MoFA + KV-only Rejection Memory,
// and DSpine `parent_indices`-masked `selected_prefix_bridge` CUDA kernels.
// ======================================================================================

// LoopMax (`arXiv:2612.11533`) fused `carry_norm`:
// Post-branch RMSNorm + residual add + next-branch RMSNorm in one launch (zero extra passes).
static __global__ void loopmax_carry_norm_f32_kernel(
    const float* __restrict__ update,
    const float* __restrict__ residual,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ next_norm_w,
    float norm_offset,
    float eps,
    float next_eps,
    int D,
    float* __restrict__ out_residual,
    float* __restrict__ out_normed
) {
    const int row = blockIdx.x;
    const size_t base = (size_t)row * (size_t)D;
    const float* u = update + base;
    const float* r = residual + base;
    float* o_res = out_residual + base;

    __shared__ float sm[kThreads / kWarp];
    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x / kWarp;

    float sq1 = 0.0f;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float v = u[d];
        sq1 += v * v;
    }
    sq1 = warp_sum(sq1);
    if (lane == 0) sm[warp] = sq1;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (kThreads / kWarp)) ? sm[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = rsqrtf(s / (float)D + eps);
    }
    __syncthreads();
    const float inv1 = sm[0];

    float sq2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float w1 = post_norm_w ? (post_norm_w[d] + norm_offset) : 1.0f;
        const float carried = r[d] + u[d] * inv1 * w1;
        o_res[d] = carried;
        sq2 += carried * carried;
    }
    if (!out_normed) return;

    sq2 = warp_sum(sq2);
    if (lane == 0) sm[warp] = sq2;
    __syncthreads();
    if (warp == 0) {
        float s = (lane < (kThreads / kWarp)) ? sm[lane] : 0.0f;
        s = warp_sum(s);
        if (lane == 0) sm[0] = rsqrtf(s / (float)D + next_eps);
    }
    __syncthreads();
    const float inv2 = sm[0];
    float* o_norm = out_normed + base;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        const float w2 = next_norm_w ? (next_norm_w[d] + norm_offset) : 1.0f;
        o_norm[d] = o_res[d] * inv2 * w2;
    }
}

int zf_loopmax_carry_norm_f32(const float* update, const float* residual,
                              const float* post_norm_w, const float* next_norm_w,
                              float norm_offset, float eps, float next_eps,
                              int rows, int D, float* out_residual, float* out_normed,
                              cudaStream_t stream) {
    if (rows <= 0 || D <= 0) return 0;
    loopmax_carry_norm_f32_kernel<<<(unsigned)rows, kThreads, 0, stream>>>(
        update, residual, post_norm_w, next_norm_w, norm_offset, eps, next_eps, D,
        out_residual, out_normed);
    return (int)cudaGetLastError();
}

// DNeo (`arXiv:2611.21925`) Shared-Layer MoFA (`router_layers = 1`):
// Computes masked FP32 softmax over `router_logits[0..L-1]` and combines `taps[t, l, d]`
// into `out[t, d]` as a pure convex mixture (zero coordinate mixing, zero matmuls).
static __global__ void dneo_mofa_mix_f32_kernel(
    const float* __restrict__ taps,
    const float* __restrict__ router_logits,
    const uint8_t* __restrict__ candidate_mask,
    int T,
    int L,
    int D,
    float* __restrict__ out
) {
    __shared__ float probs[64];
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int l = 0; l < L; ++l) {
            if (!candidate_mask || candidate_mask[l] != 0) {
                mx = fmaxf(mx, router_logits[l]);
            }
        }
        float sum = 0.0f;
        for (int l = 0; l < L; ++l) {
            if (!candidate_mask || candidate_mask[l] != 0) {
                const float e = expf(router_logits[l] - mx);
                probs[l] = e;
                sum += e;
            } else {
                probs[l] = 0.0f;
            }
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        for (int l = 0; l < L; ++l) probs[l] *= inv;
    }
    __syncthreads();

    const int t = blockIdx.x;
    if (t >= T) return;
    const size_t t_base = (size_t)t * (size_t)L * (size_t)D;
    float* dst = out + (size_t)t * (size_t)D;
    for (int d = threadIdx.x; d < D; d += kThreads) {
        float acc = 0.0f;
        for (int l = 0; l < L; ++l) {
            const float w = probs[l];
            if (w != 0.0f) {
                acc += w * taps[t_base + (size_t)l * (size_t)D + (size_t)d];
            }
        }
        dst[d] = acc;
    }
}

int zf_dneo_mofa_mix_f32(const float* taps, const float* router_logits,
                         const uint8_t* candidate_mask, int T, int L, int D,
                         float* out, cudaStream_t stream) {
    if (T <= 0 || L <= 0 || D <= 0) return 0;
    if (L > 64) return (int)cudaErrorInvalidValue;
    dneo_mofa_mix_f32_kernel<<<(unsigned)T, kThreads, 0, stream>>>(
        taps, router_logits, candidate_mask, T, L, D, out);
    return (int)cudaGetLastError();
}

// DNeo (`arXiv:2611.21925`) KV-Only Rejection Memory + JetSpec Tree-Causal SWA-2048 Attention:
// Attends over `(prefix_ctx_ring [BF16], rejection_memory_kv [FP32, zero-MLP], tree_local_kv [FP32])`.
// Prefix visibility uses `node_depths[s]` (exact tree depth); tree visibility uses `ancestor_mask[s, j]`.
static __global__ void dflash2_swa_tree_attn_rej_bf16_kernel(
    const float* __restrict__ q_tree,
    const uint16_t* __restrict__ k_ctx_ring,
    const uint16_t* __restrict__ v_ctx_ring,
    int ring_cap,
    int ring_start,
    int ctx_len,
    int sliding_window,
    const float* __restrict__ k_rej,
    const float* __restrict__ v_rej,
    const uint8_t* __restrict__ rej_keep_mask,
    int n_rej,
    const float* __restrict__ k_tree,
    const float* __restrict__ v_tree,
    int n_nodes,
    const uint8_t* __restrict__ ancestor_mask,
    const int32_t* __restrict__ node_depths,
    int Hq,
    int Hkv,
    int dim,
    float scale,
    float* __restrict__ out
) {
    const int s = blockIdx.x;
    const int hq = blockIdx.y;
    const int lane = threadIdx.x;
    if (s >= n_nodes || hq >= Hq) return;
    const int hkv = hq / (Hq / Hkv);
    const int q_stride = Hq * dim;
    const int kv_stride = Hkv * dim;
    const float* q = q_tree + (size_t)s * (size_t)q_stride + (size_t)hq * (size_t)dim;
    const int depth = node_depths[s];

    float qv[8];
    float acc[8];
    int elems = 0;
    for (int d = lane; d < dim && elems < 8; d += kWarp, ++elems) {
        qv[elems] = q[d];
        acc[elems] = 0.0f;
    }
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    const int q_abs = ctx_len + depth;
    const int ci_start = (sliding_window > 0 && q_abs >= sliding_window) ? (q_abs - sliding_window + 1) : 0;
    for (int ci = ci_start; ci < ctx_len; ++ci) {
        const int phys = (ring_start + ci) % ring_cap;
        const uint16_t* k = k_ctx_ring + (size_t)phys * (size_t)kv_stride + (size_t)hkv * (size_t)dim;
        const uint16_t* v = v_ctx_ring + (size_t)phys * (size_t)kv_stride + (size_t)hkv * (size_t)dim;
        float dot = 0.0f;
        for (int e = 0, d = lane; e < elems; ++e, d += kWarp) {
            dot += qv[e] * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&k[d]));
        }
        dot = warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        for (int e = 0, d = lane; e < elems; ++e, d += kWarp) {
            acc[e] = acc[e] * alpha + p * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&v[d]));
        }
        m_max = m_new;
    }

    // KV-only rejection memory (zero MLP FLOPs on rejected tokens)
    for (int r = 0; r < n_rej; ++r) {
        if (rej_keep_mask && rej_keep_mask[r] == 0) continue;
        const float* k = k_rej + (size_t)r * (size_t)kv_stride + (size_t)hkv * (size_t)dim;
        const float* v = v_rej + (size_t)r * (size_t)kv_stride + (size_t)hkv * (size_t)dim;
        float dot = 0.0f;
        for (int e = 0, d = lane; e < elems; ++e, d += kWarp) dot += qv[e] * k[d];
        dot = warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        for (int e = 0, d = lane; e < elems; ++e, d += kWarp) acc[e] = acc[e] * alpha + p * v[d];
        m_max = m_new;
    }

    // Tree-causal local keys strictly filtered by `ancestor_mask[s * n_nodes + j]`
    const uint8_t* row_mask = ancestor_mask + (size_t)s * (size_t)n_nodes;
    for (int j = 0; j < n_nodes; ++j) {
        if (row_mask[j] == 0) continue;
        const float* k = k_tree + (size_t)j * (size_t)kv_stride + (size_t)hkv * (size_t)dim;
        const float* v = v_tree + (size_t)j * (size_t)kv_stride + (size_t)hkv * (size_t)dim;
        float dot = 0.0f;
        for (int e = 0, d = lane; e < elems; ++e, d += kWarp) dot += qv[e] * k[d];
        dot = warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        for (int e = 0, d = lane; e < elems; ++e, d += kWarp) acc[e] = acc[e] * alpha + p * v[d];
        m_max = m_new;
    }

    float* o = out + (size_t)s * (size_t)q_stride + (size_t)hq * (size_t)dim;
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int e = 0, d = lane; e < elems; ++e, d += kWarp) o[d] = acc[e] * inv_l;
}

int zf_dflash2_swa_tree_attn_rej_bf16(const float* q_tree, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
                                      int ring_cap, int ring_start, int ctx_len, int sliding_window,
                                      const float* k_rej, const float* v_rej, const uint8_t* rej_keep_mask, int n_rej,
                                      const float* k_tree, const float* v_tree, int n_nodes,
                                      const uint8_t* ancestor_mask, const int32_t* node_depths,
                                      int Hq, int Hkv, int dim, float scale, float* out, cudaStream_t stream) {
    if (n_nodes <= 0 || Hq <= 0 || Hkv <= 0 || dim <= 0) return 0;
    dflash2_swa_tree_attn_rej_bf16_kernel<<<dim3((unsigned)n_nodes, (unsigned)Hq), kWarp, 0, stream>>>(
        q_tree, k_ctx_ring, v_ctx_ring, ring_cap, ring_start, ctx_len, sliding_window,
        k_rej, v_rej, rej_keep_mask, n_rej,
        k_tree, v_tree, n_nodes, ancestor_mask, node_depths, Hq, Hkv, dim, scale, out);
    return (int)cudaGetLastError();
}

// DSpine (`arXiv:2609.36173`) `selected_prefix_bridge` (`rank <= 512`, `parent_indices`-masked):
// Depth-wise gated parent->child injection across all 5 drafter layers sharing `candidate_selector`
// codebooks. Reads ONLY from `p = parents[u]` (root `p < 0` untouched; ZERO sibling leakage).
static __global__ void dspine_parent_bridge_f32_kernel(
    float* __restrict__ h_nodes,
    const float* __restrict__ gate_feat,
    const float* __restrict__ prev_feat,
    const float* __restrict__ gate_pred,
    const float* __restrict__ pred_code,
    const float* __restrict__ write_weight,
    const int32_t* __restrict__ parents,
    int n_nodes,
    int hidden_size,
    int rank,
    float scale
) {
    const int u = blockIdx.x;
    if (u >= n_nodes) return;
    const int p = parents[u];
    if (p < 0 || p >= n_nodes) return;

    __shared__ float msg_sh[512];
    const size_t p_off = (size_t)p * (size_t)rank;
    for (int r = threadIdx.x; r < rank; r += kThreads) {
        const float gf = 1.0f / (1.0f + expf(-gate_feat[p_off + (size_t)r]));
        const float gp = 1.0f / (1.0f + expf(-gate_pred[p_off + (size_t)r]));
        msg_sh[r] = gf * prev_feat[p_off + (size_t)r] + gp * pred_code[p_off + (size_t)r];
    }
    __syncthreads();

    float* hu = h_nodes + (size_t)u * (size_t)hidden_size;
    for (int d = threadIdx.x; d < hidden_size; d += kThreads) {
        const float* wrow = write_weight + (size_t)d * (size_t)rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) {
            acc += wrow[r] * msg_sh[r];
        }
        hu[d] += scale * acc;
    }
}

int zf_dspine_parent_bridge_f32(float* h_nodes, const float* gate_feat, const float* prev_feat,
                                const float* gate_pred, const float* pred_code,
                                const float* write_weight, const int32_t* parents,
                                int n_nodes, int hidden_size, int rank, float scale,
                                cudaStream_t stream) {
    if (n_nodes <= 0 || hidden_size <= 0 || rank <= 0) return 0;
    if (rank > 512) return (int)cudaErrorInvalidValue;
    dspine_parent_bridge_f32_kernel<<<(unsigned)n_nodes, kThreads, 0, stream>>>(
        h_nodes, gate_feat, prev_feat, gate_pred, pred_code, write_weight, parents,
        n_nodes, hidden_size, rank, scale);
    return (int)cudaGetLastError();
}

// ======================================================================================
// Mission #14 (`Hua-HyperSpec v2` — Brief 15 P0 Kernels):
// 1. `DFly2` (`arXiv:2611.34776`) Zero-KV Drafter via Target QSA Sparsity Sharing
// 2. `NarrowSpec` (`arXiv:2611.23835`) Folded `lm_head` Tile-Local Top-K (`K <= 20`)
// ======================================================================================

static __device__ __forceinline__ float load_kv_elem_bf16_or_f32(const void* base, size_t idx, int is_bf16) {
    if (is_bf16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(base);
        return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&p[idx]));
    }
    return reinterpret_cast<const float*>(base)[idx];
}

// Reads target QSA paged KV `[phys_blk, Hkv_target, ZF_KV_BLOCK, dim]` strictly at the pool indices
// emitted by `zf_qsa_select` (`qsa_sel_pools[s * top_pools + pi]`, each pool covering `compress_ratio`
// tokens) with ZERO separate drafter KV ring memory and ZERO out-of-bounds reads, plus optional DNeo
// KV-only rejection memory and `ancestor_mask`-causal local tree keys.
static __global__ void dfly2_qsa_shared_attn_f32_kernel(
    const float* __restrict__ q_tree,
    const void* __restrict__ k_target_paged,
    const void* __restrict__ v_target_paged,
    int kv_is_bf16,
    const int32_t* __restrict__ block_tables,
    int max_blocks,
    int slot,
    int ctx_len,
    const int32_t* __restrict__ qsa_sel_pools,
    const int32_t* __restrict__ qsa_nsel,
    int top_pools,
    int compress_ratio,
    const float* __restrict__ k_rej,
    const float* __restrict__ v_rej,
    const uint8_t* __restrict__ rej_keep_mask,
    int n_rej,
    const float* __restrict__ k_tree,
    const float* __restrict__ v_tree,
    int n_nodes,
    const uint8_t* __restrict__ ancestor_mask,
    int Hq,
    int Hkv_target,
    int Hkv_draft,
    int dim,
    float scale,
    float* __restrict__ out
) {
    const int s = blockIdx.x;
    const int hq = blockIdx.y;
    const int lane = threadIdx.x;
    if (s >= n_nodes || hq >= Hq) return;

    const int hkv_d = hq / (Hq / Hkv_draft);
    const int hkv_t = (Hkv_target > 0) ? (hq * Hkv_target) / Hq : 0;
    const int q_stride = Hq * dim;
    const int kv_d_stride = Hkv_draft * dim;
    const float* q = q_tree + (size_t)s * (size_t)q_stride + (size_t)hq * (size_t)dim;

    float qv[8];
    float acc[8];
    int elems = 0;
    for (int d = lane; d < dim && elems < 8; d += kWarp, ++elems) {
        qv[elems] = q[d];
        acc[elems] = 0.0f;
    }
    float m_max = -INFINITY;
    float l_sum = 0.0f;

    // 1. Target QSA sparse-selected prefix pools (ZERO drafter KV cache / prefill)
    if (k_target_paged && v_target_paged && block_tables && qsa_sel_pools && qsa_nsel && ctx_len > 0 && compress_ratio > 0) {
        const int32_t* slot_bt = block_tables + (size_t)slot * (size_t)max_blocks;
        const int n_sel_raw = qsa_nsel[s];
        const int n_sel = (n_sel_raw < 0) ? 0 : (n_sel_raw > top_pools ? top_pools : n_sel_raw);
        const int32_t* sel_row = qsa_sel_pools + (size_t)s * (size_t)top_pools;
        for (int pi = 0; pi < n_sel; ++pi) {
            const int pool_id = sel_row[pi];
            if (pool_id < 0) continue;
            const int pos0 = pool_id * compress_ratio;
            if (pos0 >= ctx_len) continue;
            const int pos1 = (pos0 + compress_ratio < ctx_len) ? (pos0 + compress_ratio) : ctx_len;
            for (int pos = pos0; pos < pos1; ++pos) {
                const int blk_idx = pos / ZF_KV_BLOCK;
                const int blk_off = pos % ZF_KV_BLOCK;
                if (blk_idx < 0 || blk_idx >= max_blocks) continue;
                const int phys_blk = slot_bt[blk_idx];
                if (phys_blk < 0) continue;
                const size_t base_idx =
                    (((size_t)phys_blk * (size_t)Hkv_target + (size_t)hkv_t) * (size_t)ZF_KV_BLOCK + (size_t)blk_off) * (size_t)dim;
                float dot = 0.0f;
                for (int e = 0, d = lane; e < elems; ++e, d += kWarp) {
                    dot += qv[e] * load_kv_elem_bf16_or_f32(k_target_paged, base_idx + (size_t)d, kv_is_bf16);
                }
                dot = warp_sum(dot) * scale;
                const float m_new = fmaxf(m_max, dot);
                const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
                const float p = expf(dot - m_new);
                l_sum = l_sum * alpha + p;
                for (int e = 0, d = lane; e < elems; ++e, d += kWarp) {
                    acc[e] = acc[e] * alpha + p * load_kv_elem_bf16_or_f32(v_target_paged, base_idx + (size_t)d, kv_is_bf16);
                }
                m_max = m_new;
            }
        }
    }

    // 2. Optional DNeo KV-only rejection memory (tenant-isolated, 0 MLP FLOPs)
    for (int r = 0; r < n_rej; ++r) {
        if (rej_keep_mask && rej_keep_mask[r] == 0) continue;
        const float* k = k_rej + (size_t)r * (size_t)kv_d_stride + (size_t)hkv_d * (size_t)dim;
        const float* v = v_rej + (size_t)r * (size_t)kv_d_stride + (size_t)hkv_d * (size_t)dim;
        float dot = 0.0f;
        for (int e = 0, d = lane; e < elems; ++e, d += kWarp) dot += qv[e] * k[d];
        dot = warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        for (int e = 0, d = lane; e < elems; ++e, d += kWarp) acc[e] = acc[e] * alpha + p * v[d];
        m_max = m_new;
    }

    // 3. Tree-causal local draft keys (`ancestor_mask[s * n_nodes + j]`)
    const uint8_t* row_mask = ancestor_mask + (size_t)s * (size_t)n_nodes;
    for (int j = 0; j < n_nodes; ++j) {
        if (row_mask[j] == 0) continue;
        const float* k = k_tree + (size_t)j * (size_t)kv_d_stride + (size_t)hkv_d * (size_t)dim;
        const float* v = v_tree + (size_t)j * (size_t)kv_d_stride + (size_t)hkv_d * (size_t)dim;
        float dot = 0.0f;
        for (int e = 0, d = lane; e < elems; ++e, d += kWarp) dot += qv[e] * k[d];
        dot = warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        for (int e = 0, d = lane; e < elems; ++e, d += kWarp) acc[e] = acc[e] * alpha + p * v[d];
        m_max = m_new;
    }

    float* o = out + (size_t)s * (size_t)q_stride + (size_t)hq * (size_t)dim;
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    for (int e = 0, d = lane; e < elems; ++e, d += kWarp) o[d] = acc[e] * inv_l;
}

int zf_dfly2_qsa_shared_attn_f32(const float* q_tree, const void* k_target_paged, const void* v_target_paged,
                                 int kv_is_bf16, const int32_t* block_tables, int max_blocks, int slot,
                                 int ctx_len, const int32_t* qsa_sel_pools, const int32_t* qsa_nsel,
                                 int top_pools, int compress_ratio,
                                 const float* k_rej, const float* v_rej, const uint8_t* rej_keep_mask, int n_rej,
                                 const float* k_tree, const float* v_tree, int n_nodes,
                                 const uint8_t* ancestor_mask,
                                 int Hq, int Hkv_target, int Hkv_draft, int dim, float scale,
                                 float* out, cudaStream_t stream) {
    if (n_nodes <= 0 || Hq <= 0 || Hkv_draft <= 0 || dim <= 0) return 0;
    if (dim > 256) return (int)cudaErrorInvalidValue;
    dfly2_qsa_shared_attn_f32_kernel<<<dim3((unsigned)n_nodes, (unsigned)Hq), kWarp, 0, stream>>>(
        q_tree, k_target_paged, v_target_paged, kv_is_bf16, block_tables, max_blocks, slot,
        ctx_len, qsa_sel_pools, qsa_nsel, top_pools, compress_ratio,
        k_rej, v_rej, rej_keep_mask, n_rej,
        k_tree, v_tree, n_nodes, ancestor_mask,
        Hq, Hkv_target, Hkv_draft, dim, scale, out);
    return (int)cudaGetLastError();
}

// NarrowSpec (`arXiv:2611.23835`) folded `lm_head` tile-local Top-K (`K <= 20`, `N_TILE = 4096`):
// Evaluates `h_narrow [rows, d_narrow] @ W_folded_bf16 [vocab, d_narrow]^T` directly on `1/2` or `1/4`
// width residual streams (`d_narrow <= 2048`), keeping exact logits up to BF16 rounding while cutting
// `lm_head` bandwidth `2x..4x` and HBM logit writes `>100x` (pair with `zf_tile_topk_merge_final`).
static __global__ void narrowspec_folded_lm_head_bf16_kernel(
    const float* __restrict__ h_narrow,
    const uint16_t* __restrict__ w_folded_bf16,
    int rows,
    int vocab_size,
    int d_narrow,
    int top_k,
    int32_t* __restrict__ tile_ids,
    float* __restrict__ tile_vals
) {
    constexpr int kTile = 4096;
    constexpr int kMaxK = 20;
    constexpr int kWarps = kThreads / kWarp; // 8 warps

    const int tile_idx = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= rows) return;

    const int v0 = tile_idx * kTile;
    const int v1 = (v0 + kTile < vocab_size) ? (v0 + kTile) : vocab_size;
    if (v0 >= vocab_size) return;

    extern __shared__ float h_sh[];
    const float* h_row = h_narrow + (size_t)row * (size_t)d_narrow;
    for (int d = threadIdx.x; d < d_narrow; d += kThreads) {
        h_sh[d] = h_row[d];
    }
    __syncthreads();

    const int warp_id = threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;

    float local_vals[kMaxK];
    int32_t local_ids[kMaxK];
    for (int i = 0; i < top_k; ++i) {
        local_vals[i] = -INFINITY;
        local_ids[i] = -1;
    }

    for (int v = v0 + warp_id; v < v1; v += kWarps) {
        const uint16_t* wrow = w_folded_bf16 + (size_t)v * (size_t)d_narrow;
        float dot = 0.0f;
        for (int d = lane; d < d_narrow; d += kWarp) {
            dot += h_sh[d] * __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&wrow[d]));
        }
        dot = warp_sum(dot);
        if (lane == 0 && dot > local_vals[top_k - 1]) {
            int pos = top_k - 1;
            while (pos > 0 && dot > local_vals[pos - 1]) {
                local_vals[pos] = local_vals[pos - 1];
                local_ids[pos] = local_ids[pos - 1];
                --pos;
            }
            local_vals[pos] = dot;
            local_ids[pos] = v;
        }
    }

    __shared__ float warp_vals[kWarps * kMaxK];
    __shared__ int32_t warp_ids[kWarps * kMaxK];
    if (lane == 0) {
        for (int i = 0; i < top_k; ++i) {
            warp_vals[warp_id * kMaxK + i] = local_vals[i];
            warp_ids[warp_id * kMaxK + i] = local_ids[i];
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int n_tiles = (vocab_size + kTile - 1) / kTile;
        int32_t* out_id = tile_ids + ((size_t)row * (size_t)n_tiles + (size_t)tile_idx) * (size_t)top_k;
        float* out_val = tile_vals + ((size_t)row * (size_t)n_tiles + (size_t)tile_idx) * (size_t)top_k;
        float best_v[kMaxK];
        int32_t best_i[kMaxK];
        for (int i = 0; i < top_k; ++i) {
            best_v[i] = -INFINITY;
            best_i[i] = -1;
        }
        for (int w = 0; w < kWarps; ++w) {
            for (int i = 0; i < top_k; ++i) {
                const float val = warp_vals[w * kMaxK + i];
                const int32_t id = warp_ids[w * kMaxK + i];
                if (id < 0 || val <= best_v[top_k - 1]) continue;
                int pos = top_k - 1;
                while (pos > 0 && val > best_v[pos - 1]) {
                    best_v[pos] = best_v[pos - 1];
                    best_i[pos] = best_i[pos - 1];
                    --pos;
                }
                best_v[pos] = val;
                best_i[pos] = id;
            }
        }
        for (int i = 0; i < top_k; ++i) {
            out_id[i] = best_i[i];
            out_val[i] = best_v[i];
        }
    }
}

int zf_narrowspec_folded_lm_head_bf16(const float* h_narrow, const uint16_t* w_folded_bf16,
                                      int rows, int vocab_size, int d_narrow, int top_k,
                                      int32_t* tile_ids, float* tile_vals, cudaStream_t stream) {
    if (rows <= 0 || vocab_size <= 0 || d_narrow <= 0) return 0;
    if (top_k < 1 || top_k > 20 || d_narrow > 4096) return (int)cudaErrorInvalidValue;
    const int n_tiles = (vocab_size + 4095) / 4096;
    const size_t shmem = (size_t)d_narrow * sizeof(float);
    narrowspec_folded_lm_head_bf16_kernel<<<dim3((unsigned)n_tiles, (unsigned)rows), kThreads, shmem, stream>>>(
        h_narrow, w_folded_bf16, rows, vocab_size, d_narrow, top_k, tile_ids, tile_vals);
    return (int)cudaGetLastError();
}

// ======================================================================================
// 9. Mission #28: Fused DFlash-2 Draft Kernels + Full-Graph Indirect ZE Markov Sampling
// ======================================================================================

static __global__ void dflash2_dyn_conv_residual_kernel(
    const float* x, const float* dyn_proj, const float* base_kernel,
    int blk_len, int hidden_size, int kernel_size, int group_size, int phase, float* residual_io) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = blk_len * hidden_size;
    if (idx >= total) return;
    const int t = idx / hidden_size;
    const int c = idx % hidden_size;
    const int groups = hidden_size / group_size;
    const int g = c / group_size;
    const size_t dyn_row_stride = size_t(2) * size_t(kernel_size) * size_t(groups);
    const size_t dyn_phase_off = size_t(phase) * size_t(kernel_size) * size_t(groups);
    const size_t base_phase_off = size_t(phase) * size_t(kernel_size) * size_t(hidden_size);

    float acc = 0.0f;
    for (int off = 0; off < kernel_size; ++off) {
        if (t >= off) {
            const float xv = x[size_t(t - off) * size_t(hidden_size) + c];
            const float bw = base_kernel[base_phase_off + size_t(off) * size_t(hidden_size) + c];
            const float dw = dyn_proj[size_t(t) * dyn_row_stride + dyn_phase_off + size_t(off) * size_t(groups) + g];
            acc = fmaf(bw + dw, xv, acc);
        }
    }
    residual_io[idx] += acc;
}

int zf_dflash2_dyn_conv_residual(const float* x, const float* dyn_proj, const float* base_kernel,
                                 int blk_len, int hidden_size, int kernel_size, int group_size,
                                 int phase, float* residual_io, cudaStream_t stream) {
    if (blk_len <= 0 || hidden_size <= 0 || kernel_size <= 0 || group_size <= 0) return 0;
    const int total = blk_len * hidden_size;
    dflash2_dyn_conv_residual_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        x, dyn_proj, base_kernel, blk_len, hidden_size, kernel_size, group_size, phase, residual_io);
    return cudaGetLastError();
}

static constexpr int kDFlashMaxHeadDim = 256;
static constexpr int kDFlashMaxHeadWarps = kDFlashMaxHeadDim / kWarp;

static __device__ __forceinline__ float dflash2_block_sum(float x, float* scratch) {
    x = warp_sum(x);
    const int lane = threadIdx.x & (kWarp - 1);
    const int warp = threadIdx.x / kWarp;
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

static __device__ __forceinline__ void dflash2_rope_sincos(int pos, int i, int rot_dim, float theta, float* s, float* c) {
    const double exponent = rot_dim == 64 ? -double(i) / 32.0 : -2.0 * double(i) / double(rot_dim);
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
    constexpr double kInvTwoPi = 0.159154943091895335768883763372514362;
    const double cycles_raw = double(pos) * exp2(exponent * log2(double(theta))) * kInvTwoPi;
    const float cycles = float(cycles_raw - rint(cycles_raw));
    __sincos2pif(cycles, s, c);
#else
    const float inv_freq = float(pow(double(theta), exponent));
    const float angle = float(pos) * inv_freq;
    sincosf(angle, s, c);
#endif
}

static __global__ void dflash2_split_qkv_rope_kernel(
    const float* qkv, int n_q_heads, int n_kv_heads, int head_dim,
    const float* q_norm_w, const float* k_norm_w, float eps,
    const int32_t* positions, int rot_dim, float theta,
    float* q_out, float* k_out, float* v_out) {
    __shared__ float scratch[kDFlashMaxHeadWarps];
    __shared__ float normed[kDFlashMaxHeadDim];
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int i = threadIdx.x;
    const int total_heads = n_q_heads + 2 * n_kv_heads;
    const size_t qkv_row_stride = size_t(total_heads) * size_t(head_dim);
    const float* src = qkv + size_t(t) * qkv_row_stride + size_t(h) * size_t(head_dim);

    if (h >= n_q_heads + n_kv_heads) {
        const int vh = h - n_q_heads - n_kv_heads;
        float* dst = v_out + size_t(t) * size_t(n_kv_heads * head_dim) + size_t(vh) * size_t(head_dim);
        if (i < head_dim) dst[i] = src[i];
        return;
    }

    const bool is_q = h < n_q_heads;
    const float* norm_w = is_q ? q_norm_w : k_norm_w;
    float* dst = is_q
        ? (q_out + size_t(t) * size_t(n_q_heads * head_dim) + size_t(h) * size_t(head_dim))
        : (k_out + size_t(t) * size_t(n_kv_heads * head_dim) + size_t(h - n_q_heads) * size_t(head_dim));
    float x = i < head_dim ? src[i] : 0.0f;
    if (norm_w != nullptr) {
        const float inv_rms = rsqrtf(dflash2_block_sum(x * x, scratch) / float(head_dim) + eps);
        if (i < head_dim) x *= inv_rms * norm_w[i];
    }
    if (rot_dim != 0) {
        if (i < rot_dim) normed[i] = x;
        __syncthreads();
        const int half = rot_dim / 2;
        if (i < half) {
            float s, c;
            dflash2_rope_sincos(positions[t], i, rot_dim, theta, &s, &c);
            const float y = normed[i + half];
            dst[i] = x * c - y * s;
            dst[i + half] = y * c + x * s;
        }
    }
    if (i >= rot_dim && i < head_dim) dst[i] = x;
}

int zf_dflash2_split_qkv_rope(const float* qkv, int blk_len, int n_q_heads, int n_kv_heads, int head_dim,
                              const float* q_norm_w, const float* k_norm_w, float eps,
                              const int32_t* positions, int rot_dim, float theta,
                              float* q_out, float* k_out, float* v_out, cudaStream_t stream) {
    if (blk_len <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0) return 0;
    if (head_dim > kDFlashMaxHeadDim || rot_dim > head_dim) return (int)cudaErrorInvalidValue;
    const int threads = ((head_dim + kWarp - 1) / kWarp) * kWarp;
    const int total_heads = n_q_heads + 2 * n_kv_heads;
    dflash2_split_qkv_rope_kernel<<<dim3(blk_len, total_heads), threads, 0, stream>>>(
        qkv, n_q_heads, n_kv_heads, head_dim, q_norm_w, k_norm_w, eps, positions, rot_dim, theta, q_out, k_out, v_out);
    return cudaGetLastError();
}

static __device__ __forceinline__ void dflash2_kv_rope_ring_append_bf16_impl(
    const float* kv, int n_kv_heads, int head_dim,
    const float* k_norm_w, float eps, int32_t pos, int rot_dim, float theta,
    int ring_cap, int write_pos, int r, int h, int i, uint16_t* k_ring, uint16_t* v_ring) {
    __shared__ float scratch[kDFlashMaxHeadWarps];
    __shared__ float normed[kDFlashMaxHeadDim];
    const int kv_dim = n_kv_heads * head_dim;
    const int slot = (write_pos + r) % ring_cap;
    const float* src = kv + size_t(r) * size_t(2 * kv_dim) + size_t(h) * size_t(head_dim);

    if (h >= n_kv_heads) {
        const int vh = h - n_kv_heads;
        if (i < head_dim) {
            const __nv_bfloat16 vb = __float2bfloat16_rn(src[i]);
            v_ring[size_t(slot) * size_t(kv_dim) + size_t(vh) * size_t(head_dim) + i] =
                *reinterpret_cast<const uint16_t*>(&vb);
        }
        return;
    }

    uint16_t* dst = k_ring + size_t(slot) * size_t(kv_dim) + size_t(h) * size_t(head_dim);
    float x = i < head_dim ? src[i] : 0.0f;
    if (k_norm_w != nullptr) {
        const float inv_rms = rsqrtf(dflash2_block_sum(x * x, scratch) / float(head_dim) + eps);
        if (i < head_dim) x *= inv_rms * k_norm_w[i];
    }
    if (rot_dim != 0) {
        if (i < rot_dim) normed[i] = x;
        __syncthreads();
        const int half = rot_dim / 2;
        if (i < half) {
            float s, c;
            dflash2_rope_sincos(pos, i, rot_dim, theta, &s, &c);
            const float y = normed[i + half];
            const __nv_bfloat16 k0 = __float2bfloat16_rn(x * c - y * s);
            const __nv_bfloat16 k1 = __float2bfloat16_rn(y * c + x * s);
            dst[i] = *reinterpret_cast<const uint16_t*>(&k0);
            dst[i + half] = *reinterpret_cast<const uint16_t*>(&k1);
        }
    }
    if (i >= rot_dim && i < head_dim) {
        const __nv_bfloat16 kb = __float2bfloat16_rn(x);
        dst[i] = *reinterpret_cast<const uint16_t*>(&kb);
    }
}

static __global__ void dflash2_kv_rope_ring_append_bf16_kernel(
    const float* kv, int n_kv_heads, int head_dim,
    const float* k_norm_w, float eps, const int32_t* positions, int rot_dim, float theta,
    int ring_cap, int write_pos, uint16_t* k_ring, uint16_t* v_ring) {
    const int r = blockIdx.x;
    dflash2_kv_rope_ring_append_bf16_impl(
        kv, n_kv_heads, head_dim, k_norm_w, eps, positions[r], rot_dim, theta,
        ring_cap, write_pos, r, blockIdx.y, threadIdx.x, k_ring, v_ring);
}

static __global__ void dflash2_kv_rope_ring_append_bf16_indirect_kernel(
    const float* kv, int n_kv_heads, int head_dim,
    const float* k_norm_w, float eps, const int32_t* append_meta_dev, int rot_dim, float theta,
    int ring_cap, uint16_t* k_ring, uint16_t* v_ring) {
    const int r = blockIdx.x;
    const int write_pos = append_meta_dev[0];
    const int start_pos = append_meta_dev[1];
    dflash2_kv_rope_ring_append_bf16_impl(
        kv, n_kv_heads, head_dim, k_norm_w, eps, start_pos + r, rot_dim, theta,
        ring_cap, write_pos, r, blockIdx.y, threadIdx.x, k_ring, v_ring);
}

int zf_dflash2_kv_rope_ring_append_bf16(const float* kv, int n_new, int n_kv_heads, int head_dim,
                                        const float* k_norm_w, float eps, const int32_t* positions,
                                        int rot_dim, float theta, int ring_cap, int write_pos,
                                        uint16_t* k_ring, uint16_t* v_ring, cudaStream_t stream) {
    if (n_new <= 0 || n_kv_heads <= 0 || head_dim <= 0 || ring_cap <= 0) return 0;
    if (head_dim > kDFlashMaxHeadDim || rot_dim > head_dim) return (int)cudaErrorInvalidValue;
    const int threads = ((head_dim + kWarp - 1) / kWarp) * kWarp;
    dflash2_kv_rope_ring_append_bf16_kernel<<<dim3(n_new, 2 * n_kv_heads), threads, 0, stream>>>(
        kv, n_kv_heads, head_dim, k_norm_w, eps, positions, rot_dim, theta, ring_cap, write_pos, k_ring, v_ring);
    return cudaGetLastError();
}

int zf_dflash2_kv_rope_ring_append_bf16_indirect(const float* kv, int n_new, int n_kv_heads, int head_dim,
                                                 const float* k_norm_w, float eps, const int32_t* append_meta_dev,
                                                 int rot_dim, float theta, int ring_cap,
                                                 uint16_t* k_ring, uint16_t* v_ring, cudaStream_t stream) {
    if (n_new <= 0 || n_kv_heads <= 0 || head_dim <= 0 || ring_cap <= 0 || !append_meta_dev) return 0;
    if (head_dim > kDFlashMaxHeadDim || rot_dim > head_dim) return (int)cudaErrorInvalidValue;
    const int threads = ((head_dim + kWarp - 1) / kWarp) * kWarp;
    dflash2_kv_rope_ring_append_bf16_indirect_kernel<<<dim3(n_new, 2 * n_kv_heads), threads, 0, stream>>>(
        kv, n_kv_heads, head_dim, k_norm_w, eps, append_meta_dev, rot_dim, theta, ring_cap, k_ring, v_ring);
    return cudaGetLastError();
}

static __global__ void dflash2_silu_mul_split_vec4_kernel(
    const float* gate_up, int blk_len, int n4, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total4 = blk_len * n4;
    if (idx >= total4) return;
    const int t = idx / n4;
    const int c4 = idx % n4;
    const int inter_dim = n4 << 2;
    const float* row = gate_up + size_t(t) * size_t(2 * inter_dim);
    const float4 gv = reinterpret_cast<const float4*>(row)[c4];
    const float4 uv = reinterpret_cast<const float4*>(row + inter_dim)[c4];
    reinterpret_cast<float4*>(out + size_t(t) * size_t(inter_dim))[c4] = make_float4(
        siluf_fast(gv.x) * uv.x,
        siluf_fast(gv.y) * uv.y,
        siluf_fast(gv.z) * uv.z,
        siluf_fast(gv.w) * uv.w);
}

static __global__ void dflash2_silu_mul_split_scalar_kernel(
    const float* gate_up, int blk_len, int inter_dim, float* out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = blk_len * inter_dim;
    if (idx >= total) return;
    const int t = idx / inter_dim;
    const int c = idx % inter_dim;
    const float* row = gate_up + size_t(t) * size_t(2 * inter_dim);
    out[idx] = siluf_fast(row[c]) * row[inter_dim + c];
}

int zf_dflash2_silu_mul_split(const float* gate_up, int blk_len, int inter_dim, float* out, cudaStream_t stream) {
    if (blk_len <= 0 || inter_dim <= 0) return 0;
    if ((inter_dim & 3) == 0 && ((((uintptr_t)gate_up | (uintptr_t)out) & 15u) == 0u)) {
        const int n4 = inter_dim >> 2;
        const int total4 = blk_len * n4;
        dflash2_silu_mul_split_vec4_kernel<<<(total4 + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            gate_up, blk_len, n4, out);
    } else {
        const int total = blk_len * inter_dim;
        dflash2_silu_mul_split_scalar_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
            gate_up, blk_len, inter_dim, out);
    }
    return cudaGetLastError();
}

static __global__ void dflash2_markov_sample_chain_ze_indirect_kernel(
    const ZfDFlash2StepMeta* step_meta_dev,
    int gamma, int top_k, int rank, float out_mul,
    const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
    const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
    int32_t* out_tokens, float* out_probs) {
    const ZfDFlash2StepMeta meta = *step_meta_dev;
    dflash2_markov_sample_chain_ze_impl(
        meta.anchor_id, gamma, top_k, rank, meta.inv_temp, out_mul, meta.top_p,
        meta.seed, meta.base_pos, cand_ids_all, unary_logits_all, h_proj_all,
        pred_cb_bf16, succ_cb_bf16, out_tokens, out_probs);
}

int zf_dflash2_markov_sample_chain_ze_topp_indirect(const ZfDFlash2StepMeta* step_meta_dev,
                                                    int gamma, int top_k, int rank, float out_mul,
                                                    const int32_t* cand_ids_all, const float* unary_logits_all,
                                                    const float* h_proj_all, const uint16_t* pred_cb_bf16,
                                                    const uint16_t* succ_cb_bf16, int32_t* out_tokens,
                                                    float* out_probs, cudaStream_t stream) {
    if (gamma <= 0 || top_k <= 0 || rank <= 0) return 0;
    const int n_warps = min(max(top_k, 1), 16);
    dflash2_markov_sample_chain_ze_indirect_kernel<<<1, n_warps * kWarp, 0, stream>>>(
        step_meta_dev, gamma, top_k, rank, out_mul,
        cand_ids_all, unary_logits_all, h_proj_all, pred_cb_bf16, succ_cb_bf16, out_tokens, out_probs);
    return cudaGetLastError();
}

// ======================================================================================
// 9. Mission #31: Custom Warp-Specialized NVFP4 & FP8 Small-M lm_head + Tile-Local Top-K
//    - `zf_nvfp4_gemv_f32_m1`: fast M=1 K=2048 NVFP4 GEMV (avoids cuBLASLt M=1 tile padding)
//    - `zf_nvfp4_lm_head_tile_topk`: fused NVFP4 GEMM + prefix/tail remap + Tile-Local Top-K
//      (`1 <= M <= 8`, `K=2048`, `k <= 20`, 0-bank-conflict smem, 1-barrier 8-way warp merge)
//    - `zf_fp8_lm_head_tile_topk`: fused FP8 GEMM + row-scale + Tile-Local Top-K
//      (`1 <= M <= 8`, `K=2048`, `k <= 20`, 485 CTAs saturating all 170 RTX 5090 SMs, PDL)
// ======================================================================================

static constexpr int kM31TopKMax = 20;

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 1200)
static __device__ __forceinline__ float spec_decode_e2m1_nib_portable(uint32_t n) {
    const uint32_t mag = n & 7u;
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

static __device__ __forceinline__ __half2 spec_decode_e2m1x2_h2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&hr);
#else
    return __floats2half2_rn(
        spec_decode_e2m1_nib_portable(uint32_t(byte) & 0xFu),
        spec_decode_e2m1_nib_portable((uint32_t(byte) >> 4) & 0xFu));
#endif
}

static __device__ __forceinline__ __half2 spec_decode_e4m3x2_h2(uint16_t u2) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(u2, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
}

static __device__ __forceinline__ float2 spec_decode_e4m3x2_f2(uint16_t u2) {
    return __half22float2(spec_decode_e4m3x2_h2(u2));
}

static __device__ __forceinline__ float warp_reduce_sum_down(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, d);
    }
    return v;
}

static __device__ __forceinline__ float block_reduce_amax_256(float local_amax, float* sm_amax, int warp, int lane) {
    float v = local_amax;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, d));
    }
    if (lane == 0) sm_amax[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float b = (lane < 8) ? sm_amax[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            b = fmaxf(b, __shfl_down_sync(0xffffffffu, b, d));
        }
        if (lane == 0) sm_amax[0] = b;
    }
    __syncthreads();
    return sm_amax[0];
}

// Swizzled byte offset for the 4 contiguous UE4M3 scales of `(row r, kb = lane*4 + 0..3)` at K=2048.
static __device__ __forceinline__ size_t nvfp4_k2048_lane_sf_offset(int r, int lane) {
    return (size_t(r >> 7) * 32u + size_t(lane)) * 512u
         + size_t(r & 31) * 16u + size_t((r & 127) >> 5) * 4u;
}

// Coalesced 128-row scale sub-block preload (`16,384 B` = `1,024 uint4` = 4 `LDG.E.128` per thread)
// into `sm_sf[32][129]`. Stride 129 (`gcd(129, 32) == 1`) gives 0 bank conflicts when 32 lanes
// read `sm_sf[lane][((r & 31) << 2) | ((r & 127) >> 5)]` for the same row `r`, eliminating the
// 8x HBM sector amplification of 32-way 512B-strided scale loads.
static __device__ __forceinline__ void preload_nvfp4_k2048_sf_block(
    const uint8_t* __restrict__ w_scales, int rb, int tid, uint32_t sm_sf[32][129]) {
    const uint4* src = reinterpret_cast<const uint4*>(w_scales + size_t(rb) * 16384u);
    #pragma unroll
    for (int idx = tid; idx < 1024; idx += 256) {
        const uint4 v4 = src[idx];
        const int ln = idx >> 5;
        const int base = (idx & 31) << 2;
        sm_sf[ln][base + 0] = v4.x;
        sm_sf[ln][base + 1] = v4.y;
        sm_sf[ln][base + 2] = v4.z;
        sm_sf[ln][base + 3] = v4.w;
    }
}

// 16-element E2M1 x normalized `__half2` (`|x_norm| <= 1.0`) dot product: `|dot16| <= 96.0`,
// so FP16 `__hfma2` never overflows; 19 ALU ops vs 41 scalar FP32 ops (`2.16x` ALU reduction).
static __device__ __forceinline__ float nvfp4_dot16_h2_ptr(
    uint32_t w0, uint32_t w1, float gs, const __half2* __restrict__ xp) {
    __half2 acc = __hmul2(spec_decode_e2m1x2_h2(uint8_t(w0 & 0xFFu)), xp[0]);
    acc = __hfma2(spec_decode_e2m1x2_h2(uint8_t((w0 >> 8) & 0xFFu)), xp[1], acc);
    acc = __hfma2(spec_decode_e2m1x2_h2(uint8_t((w0 >> 16) & 0xFFu)), xp[2], acc);
    acc = __hfma2(spec_decode_e2m1x2_h2(uint8_t((w0 >> 24) & 0xFFu)), xp[3], acc);
    acc = __hfma2(spec_decode_e2m1x2_h2(uint8_t(w1 & 0xFFu)), xp[4], acc);
    acc = __hfma2(spec_decode_e2m1x2_h2(uint8_t((w1 >> 8) & 0xFFu)), xp[5], acc);
    acc = __hfma2(spec_decode_e2m1x2_h2(uint8_t((w1 >> 16) & 0xFFu)), xp[6], acc);
    acc = __hfma2(spec_decode_e2m1x2_h2(uint8_t((w1 >> 24) & 0xFFu)), xp[7], acc);
    const float2 a2 = __half22float2(acc);
    return (a2.x + a2.y) * gs;
}

// Mission #39: Coalesced 128-row-per-CTA NVFP4 M=1 GEMV (`sm_sf[32][129]` + register `__half2 rx[32]`).
static __global__ void __launch_bounds__(256, 4) nvfp4_gemv_f32_m1_k2048_kernel(
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    int n, size_t sf_bytes,
    float* __restrict__ y) {
    const int rb = int(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_base = rb * 128;
    const int row_end = (row_base + 128 < n) ? (row_base + 128) : n;

    __shared__ uint32_t sm_sf[32][129];
    __shared__ __half2 sm_x[32][33];
    __shared__ float sm_amax[8];

    zf_pdl_wait();

    preload_nvfp4_k2048_sf_block(w_scales, rb, tid, sm_sf);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[tid + 256];
    float local_amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float x_amax = block_reduce_amax_256(local_amax, sm_amax, warp, lane);
    const float inv_x = (x_amax > 0.0f && isfinite(x_amax)) ? (1.0f / x_amax) : 0.0f;
    const float scale_out = reinterpret_cast<const float*>(w_scales + sf_bytes)[1] * ((inv_x > 0.0f) ? x_amax : 0.0f);

    const int p0 = tid * 2;
    const int p1 = (tid + 256) * 2;
    sm_x[p0 >> 5][p0 & 31] = __floats2half2_rn(v0.x * inv_x, v0.y * inv_x);
    sm_x[(p0 + 1) >> 5][(p0 + 1) & 31] = __floats2half2_rn(v0.z * inv_x, v0.w * inv_x);
    sm_x[p1 >> 5][p1 & 31] = __floats2half2_rn(v1.x * inv_x, v1.y * inv_x);
    sm_x[(p1 + 1) >> 5][(p1 + 1) & 31] = __floats2half2_rn(v1.z * inv_x, v1.w * inv_x);
    __syncthreads();

    const __half2* xp = &sm_x[lane][0];
    for (int r = row_base + warp; r < row_end; r += 8) {
        const uint8_t* w_row = w_data + size_t(r) * 1024u + size_t(lane) * 32u;
        const uint4 q0 = reinterpret_cast<const uint4*>(w_row)[0];
        const uint4 q1 = reinterpret_cast<const uint4*>(w_row)[1];
        const uint32_t s4 = sm_sf[lane][((r & 31) << 2) | ((r & 127) >> 5)];
        const float2 sf01 = spec_decode_e4m3x2_f2(uint16_t(s4 & 0xFFFFu));
        const float2 sf23 = spec_decode_e4m3x2_f2(uint16_t(s4 >> 16));

        float acc = nvfp4_dot16_h2_ptr(q0.x, q0.y, sf01.x, xp);
        acc += nvfp4_dot16_h2_ptr(q0.z, q0.w, sf01.y, xp + 8);
        acc += nvfp4_dot16_h2_ptr(q1.x, q1.y, sf23.x, xp + 16);
        acc += nvfp4_dot16_h2_ptr(q1.z, q1.w, sf23.y, xp + 24);

        const float sum = warp_reduce_sum_down(acc) * scale_out;
        if (lane == 0) y[r] = sum;
    }
    zf_pdl_trigger();
}

int zf_nvfp4_gemv_f32_m1(const float* x, ZfWeight w, float* y, cudaStream_t stream) {
    if (w.n <= 0 || w.k <= 0) return 0;
    if (w.qtype != ZF_Q_NVFP4 || w.k != 2048 || !w.data || !w.scales || !x || !y) {
        return (int)cudaErrorInvalidValue;
    }
    const size_t sf_bytes = size_t((w.n + 127) >> 7) * 32u * 512u;
    const int blocks = (w.n + 127) / 128;
    zf_launch_pdl(blocks, 256, 0, stream, nvfp4_gemv_f32_m1_k2048_kernel,
        x, reinterpret_cast<const uint8_t*>(w.data), reinterpret_cast<const uint8_t*>(w.scales),
        w.n, sf_bytes, y);
    return cudaGetLastError();
}

// Mission #39: M=1 specialized NVFP4 lm_head + Tile-Local Top-K (`21.5 KiB` static smem, 4 CTAs/SM).
// Fixes M37/M38's 32-way 512B-strided uncoalesced scale reads via 128-row coalesced `sm_sf[32][129]`
// preload and replaces scalar FP32 `F2F+FFMA` with bank-conflict-free normalized `__half2 sm_x[32][33]`
// + `__hfma2` (`0` bank conflicts, `0` stack, `0` spills).
static __global__ void __launch_bounds__(256, 4) nvfp4_lm_head_tile_topk_m1_k2048_kernel(
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    int vocab, size_t sf_bytes,
    int prefix_cap, int tail_start, int n_tile, int k,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    const int tile = int(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;

    __shared__ uint32_t sm_sf[32][129];
    __shared__ __half2 sm_x[32][33];
    __shared__ float sm_cand_v[kTileTopKWarps][kM31TopKMax];
    __shared__ int32_t sm_cand_i[kTileTopKWarps][kM31TopKMax];
    __shared__ float sm_amax[8];

    zf_pdl_wait();

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[tid + 256];
    float local_amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    if (lane < k) {
        sm_cand_v[warp][lane] = -1e38f;
        sm_cand_i[warp][lane] = 0x7fffffff;
    }
    const float x_amax = block_reduce_amax_256(local_amax, sm_amax, warp, lane);
    const float inv_x = (x_amax > 0.0f && isfinite(x_amax)) ? (1.0f / x_amax) : 0.0f;
    const float scale_out = reinterpret_cast<const float*>(w_scales + sf_bytes)[1] * ((inv_x > 0.0f) ? x_amax : 0.0f);

    const int p0 = tid * 2;
    const int p1 = (tid + 256) * 2;
    sm_x[p0 >> 5][p0 & 31] = __floats2half2_rn(v0.x * inv_x, v0.y * inv_x);
    sm_x[(p0 + 1) >> 5][(p0 + 1) & 31] = __floats2half2_rn(v0.z * inv_x, v0.w * inv_x);
    sm_x[p1 >> 5][p1 & 31] = __floats2half2_rn(v1.x * inv_x, v1.y * inv_x);
    sm_x[(p1 + 1) >> 5][(p1 + 1) & 31] = __floats2half2_rn(v1.z * inv_x, v1.w * inv_x);

    float min_v = -1e38f;
    int32_t min_i = 0x7fffffff;
    const __half2* xp = &sm_x[lane][0];

    const int rb_begin = tile_start >> 7;
    const int rb_end = (tile_end + 127) >> 7;
    for (int rb = rb_begin; rb < rb_end; ++rb) {
        preload_nvfp4_k2048_sf_block(w_scales, rb, tid, sm_sf);
        __syncthreads();
        const int sub_lo = (rb * 128 > tile_start) ? (rb * 128) : tile_start;
        const int sub_hi = ((rb + 1) * 128 < tile_end) ? ((rb + 1) * 128) : tile_end;

        for (int v = sub_lo + warp; v < sub_hi; v += kTileTopKWarps) {
            const uint8_t* w_row = w_data + size_t(v) * 1024u + size_t(lane) * 32u;
            const uint4 q0 = reinterpret_cast<const uint4*>(w_row)[0];
            const uint4 q1 = reinterpret_cast<const uint4*>(w_row)[1];
            const uint32_t s4 = sm_sf[lane][((v & 31) << 2) | ((v & 127) >> 5)];
            const float2 sf01 = spec_decode_e4m3x2_f2(uint16_t(s4 & 0xFFFFu));
            const float2 sf23 = spec_decode_e4m3x2_f2(uint16_t(s4 >> 16));

            float acc = nvfp4_dot16_h2_ptr(q0.x, q0.y, sf01.x, xp);
            acc += nvfp4_dot16_h2_ptr(q0.z, q0.w, sf01.y, xp + 8);
            acc += nvfp4_dot16_h2_ptr(q1.x, q1.y, sf23.x, xp + 16);
            acc += nvfp4_dot16_h2_ptr(q1.z, q1.w, sf23.y, xp + 24);

            const float sum = warp_reduce_sum_down(acc) * scale_out;
            if (lane == 0 && isfinite(sum)) {
                const int32_t tok_id = (v < prefix_cap) ? v : (tail_start + (v - prefix_cap));
                if (topk_better(sum, tok_id, min_v, min_i)) {
                    int pos = k - 1;
                    while (pos > 0 && topk_better(sum, tok_id, sm_cand_v[warp][pos - 1], sm_cand_i[warp][pos - 1])) {
                        sm_cand_v[warp][pos] = sm_cand_v[warp][pos - 1];
                        sm_cand_i[warp][pos] = sm_cand_i[warp][pos - 1];
                        --pos;
                    }
                    sm_cand_v[warp][pos] = sum;
                    sm_cand_i[warp][pos] = tok_id;
                    min_v = sm_cand_v[warp][k - 1];
                    min_i = sm_cand_i[warp][k - 1];
                }
            }
        }
        if (rb + 1 < rb_end) __syncthreads();
    }
    __syncthreads();
    zf_pdl_trigger();

    if (warp == 0) {
        int ptr = (lane < kTileTopKWarps) ? 0 : k;
        float hv = -1e38f;
        int32_t hi = 0x7fffffff;
        if (lane < kTileTopKWarps) {
            const int32_t cid = sm_cand_i[lane][0];
            if (cid != 0x7fffffff) {
                hv = sm_cand_v[lane][0];
                hi = cid;
            } else {
                ptr = k;
            }
        }
        const size_t dst_base = size_t(tile) * size_t(k);
        for (int r = 0; r < k; ++r) {
            float bv = (ptr < k) ? hv : -1e38f;
            int32_t bi = (ptr < k) ? hi : 0x7fffffff;
            int32_t bw = (ptr < k) ? lane : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                if (win >= 0 && bi != 0x7fffffff) {
                    tile_ids[dst_base + size_t(r)] = bi;
                    tile_vals[dst_base + size_t(r)] = bv;
                } else {
                    tile_ids[dst_base + size_t(r)] = -1;
                    tile_vals[dst_base + size_t(r)] = -INFINITY;
                }
            }
            if (win >= 0 && lane == win) {
                ++ptr;
                if (ptr < k) {
                    const int32_t cid = sm_cand_i[lane][ptr];
                    if (cid != 0x7fffffff) {
                        hv = sm_cand_v[lane][ptr];
                        hi = cid;
                    } else {
                        ptr = k;
                    }
                }
            }
        }
    }
}

// Mission #39: Multi-row (2 <= M <= 4) NVFP4 lm_head + Tile-Local Top-K for Harbor B=2..4 batched
// MTP draft: coalesced 128-row `sm_sf[32][129]` preload + per-row normalized `__half2` `__hfma2`
// (`38.6 KiB` static smem < 48 KiB, 2 CTAs/SM, 0 spills, 0 bank conflicts).
static __global__ void __launch_bounds__(256, 2) nvfp4_lm_head_tile_topk_m4_k2048_kernel(
    const float* __restrict__ x, int ld_x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    int rows, int vocab, size_t sf_bytes,
    int prefix_cap, int tail_start, int n_tile, int k,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    constexpr int kMaxM = 4;
    const int tile = int(blockIdx.x);
    const int n_tiles = int(gridDim.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;

    __shared__ uint32_t sm_sf[32][129];
    __shared__ __half2 sm_x[kMaxM][32][33];
    __shared__ float sm_cand_v[kMaxM][kTileTopKWarps][kM31TopKMax];
    __shared__ int32_t sm_cand_i[kMaxM][kTileTopKWarps][kM31TopKMax];
    __shared__ float sm_scale_x[kMaxM];
    __shared__ float sm_amax[8];

    zf_pdl_wait();

    for (int m = 0; m < rows; ++m) {
        const float4* xm4 = reinterpret_cast<const float4*>(x + size_t(m) * size_t(ld_x));
        const float4 v0 = xm4[tid];
        const float4 v1 = xm4[tid + 256];
        float la = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        la = fmaxf(la, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float amax = block_reduce_amax_256(la, sm_amax, warp, lane);
        const float inv = (amax > 0.0f && isfinite(amax)) ? (1.0f / amax) : 0.0f;
        if (tid == 0) sm_scale_x[m] = (inv > 0.0f) ? amax : 0.0f;
        const int p0 = tid * 2;
        const int p1 = (tid + 256) * 2;
        sm_x[m][p0 >> 5][p0 & 31] = __floats2half2_rn(v0.x * inv, v0.y * inv);
        sm_x[m][(p0 + 1) >> 5][(p0 + 1) & 31] = __floats2half2_rn(v0.z * inv, v0.w * inv);
        sm_x[m][p1 >> 5][p1 & 31] = __floats2half2_rn(v1.x * inv, v1.y * inv);
        sm_x[m][(p1 + 1) >> 5][(p1 + 1) & 31] = __floats2half2_rn(v1.z * inv, v1.w * inv);
    }
    if (lane < k) {
        for (int m = 0; m < rows; ++m) {
            sm_cand_v[m][warp][lane] = -1e38f;
            sm_cand_i[m][warp][lane] = 0x7fffffff;
        }
    }
    __syncthreads();

    const float w_global = reinterpret_cast<const float*>(w_scales + sf_bytes)[1];
    float scale_out[kMaxM];
    float min_v[kMaxM];
    int32_t min_i[kMaxM];
    #pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
        scale_out[m] = (m < rows) ? (w_global * sm_scale_x[m]) : 0.0f;
        min_v[m] = -1e38f;
        min_i[m] = 0x7fffffff;
    }

    const int rb_begin = tile_start >> 7;
    const int rb_end = (tile_end + 127) >> 7;
    for (int rb = rb_begin; rb < rb_end; ++rb) {
        preload_nvfp4_k2048_sf_block(w_scales, rb, tid, sm_sf);
        __syncthreads();
        const int sub_lo = (rb * 128 > tile_start) ? (rb * 128) : tile_start;
        const int sub_hi = ((rb + 1) * 128 < tile_end) ? ((rb + 1) * 128) : tile_end;

        for (int v = sub_lo + warp; v < sub_hi; v += kTileTopKWarps) {
            const uint8_t* w_row = w_data + size_t(v) * 1024u + size_t(lane) * 32u;
            const uint4 q0 = reinterpret_cast<const uint4*>(w_row)[0];
            const uint4 q1 = reinterpret_cast<const uint4*>(w_row)[1];
            const uint32_t s4 = sm_sf[lane][((v & 31) << 2) | ((v & 127) >> 5)];
            const float2 sf01 = spec_decode_e4m3x2_f2(uint16_t(s4 & 0xFFFFu));
            const float2 sf23 = spec_decode_e4m3x2_f2(uint16_t(s4 >> 16));
            const float sfs[4] = {sf01.x, sf01.y, sf23.x, sf23.y};
            const uint32_t w0s[4] = {q0.x, q0.z, q1.x, q1.z};
            const uint32_t w1s[4] = {q0.y, q0.w, q1.y, q1.w};

            float acc[kMaxM];
            #pragma unroll
            for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t w0 = w0s[g];
                const uint32_t w1 = w1s[g];
                const float gs = sfs[g];
                const int pbase = g * 8;
                __half2 gacc[kMaxM];
                #pragma unroll
                for (int m = 0; m < kMaxM; ++m) gacc[m] = __float2half2_rn(0.0f);

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 wh = spec_decode_e2m1x2_h2(uint8_t((w0 >> (j * 8)) & 0xFFu));
                    #pragma unroll
                    for (int m = 0; m < kMaxM; ++m) {
                        if (m < rows) gacc[m] = __hfma2(wh, sm_x[m][lane][pbase + j], gacc[m]);
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 wh = spec_decode_e2m1x2_h2(uint8_t((w1 >> (j * 8)) & 0xFFu));
                    #pragma unroll
                    for (int m = 0; m < kMaxM; ++m) {
                        if (m < rows) gacc[m] = __hfma2(wh, sm_x[m][lane][pbase + 4 + j], gacc[m]);
                    }
                }
                #pragma unroll
                for (int m = 0; m < kMaxM; ++m) {
                    if (m < rows) {
                        const float2 a2 = __half22float2(gacc[m]);
                        acc[m] = fmaf(a2.x + a2.y, gs, acc[m]);
                    }
                }
            }

            const int32_t tok_id = (v < prefix_cap) ? v : (tail_start + (v - prefix_cap));
            #pragma unroll
            for (int m = 0; m < kMaxM; ++m) {
                if (m < rows) {
                    const float sum = warp_reduce_sum_down(acc[m]) * scale_out[m];
                    if (lane == 0 && isfinite(sum) && topk_better(sum, tok_id, min_v[m], min_i[m])) {
                        int pos = k - 1;
                        while (pos > 0 && topk_better(sum, tok_id, sm_cand_v[m][warp][pos - 1], sm_cand_i[m][warp][pos - 1])) {
                            sm_cand_v[m][warp][pos] = sm_cand_v[m][warp][pos - 1];
                            sm_cand_i[m][warp][pos] = sm_cand_i[m][warp][pos - 1];
                            --pos;
                        }
                        sm_cand_v[m][warp][pos] = sum;
                        sm_cand_i[m][warp][pos] = tok_id;
                        min_v[m] = sm_cand_v[m][warp][k - 1];
                        min_i[m] = sm_cand_i[m][warp][k - 1];
                    }
                }
            }
        }
        if (rb + 1 < rb_end) __syncthreads();
    }
    __syncthreads();
    zf_pdl_trigger();

    if (warp < rows) {
        const int m = warp;
        int ptr = (lane < kTileTopKWarps) ? 0 : k;
        float hv = -1e38f;
        int32_t hi = 0x7fffffff;
        if (lane < kTileTopKWarps) {
            const int32_t cid = sm_cand_i[m][lane][0];
            if (cid != 0x7fffffff) {
                hv = sm_cand_v[m][lane][0];
                hi = cid;
            } else {
                ptr = k;
            }
        }
        const size_t dst_base = (size_t(m) * size_t(n_tiles) + size_t(tile)) * size_t(k);
        for (int r = 0; r < k; ++r) {
            float bv = (ptr < k) ? hv : -1e38f;
            int32_t bi = (ptr < k) ? hi : 0x7fffffff;
            int32_t bw = (ptr < k) ? lane : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                if (win >= 0 && bi != 0x7fffffff) {
                    tile_ids[dst_base + size_t(r)] = bi;
                    tile_vals[dst_base + size_t(r)] = bv;
                } else {
                    tile_ids[dst_base + size_t(r)] = -1;
                    tile_vals[dst_base + size_t(r)] = -INFINITY;
                }
            }
            if (win >= 0 && lane == win) {
                ++ptr;
                if (ptr < k) {
                    const int32_t cid = sm_cand_i[m][lane][ptr];
                    if (cid != 0x7fffffff) {
                        hv = sm_cand_v[m][lane][ptr];
                        hi = cid;
                    } else {
                        ptr = k;
                    }
                }
            }
        }
    }
}

// Multi-row (5 <= M <= 24 via 2D grid of <=8-row chunks) NVFP4 lm_head + Tile-Local Top-K
// (`44.1 KiB` static smem < 48 KiB, 2 CTAs/SM, 0 spills).
// Grid is `dim3(n_row_chunks, n_tiles)` so all row chunks of a vocab tile co-schedule into L2.
static __global__ void __launch_bounds__(256, 2) nvfp4_lm_head_tile_topk_m8_k2048_kernel(
    const float* __restrict__ x, int ld_x,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    int rows, int vocab, size_t sf_bytes,
    int prefix_cap, int tail_start, int n_tile, int k,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    constexpr int kMaxM = 8;
    const int chunk = int(blockIdx.x);
    const int tile = int(blockIdx.y);
    const int n_tiles = int(gridDim.y);
    const int row_base = chunk * kMaxM;
    const int rem_rows = rows - row_base;
    const int chunk_rows = (rem_rows < kMaxM) ? rem_rows : kMaxM;
    if (chunk_rows <= 0) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;

    __shared__ __half2 sm_x[kMaxM][32][33];
    __shared__ float sm_cand_v[kMaxM][kTileTopKWarps][kM31TopKMax];
    __shared__ int32_t sm_cand_i[kMaxM][kTileTopKWarps][kM31TopKMax];
    __shared__ float sm_scale_x[kMaxM];
    __shared__ float sm_amax[8];

    zf_pdl_wait();

    for (int m = 0; m < chunk_rows; ++m) {
        const float4* xm4 = reinterpret_cast<const float4*>(x + size_t(row_base + m) * size_t(ld_x));
        const float4 v0 = xm4[tid];
        const float4 v1 = xm4[tid + 256];
        float la = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        la = fmaxf(la, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float amax = block_reduce_amax_256(la, sm_amax, warp, lane);
        const float inv = (amax > 0.0f && isfinite(amax)) ? (1.0f / amax) : 0.0f;
        if (tid == 0) sm_scale_x[m] = (inv > 0.0f) ? amax : 0.0f;
        const int p0 = tid * 2;
        const int p1 = (tid + 256) * 2;
        sm_x[m][p0 >> 5][p0 & 31] = __floats2half2_rn(v0.x * inv, v0.y * inv);
        sm_x[m][(p0 + 1) >> 5][(p0 + 1) & 31] = __floats2half2_rn(v0.z * inv, v0.w * inv);
        sm_x[m][p1 >> 5][p1 & 31] = __floats2half2_rn(v1.x * inv, v1.y * inv);
        sm_x[m][(p1 + 1) >> 5][(p1 + 1) & 31] = __floats2half2_rn(v1.z * inv, v1.w * inv);
    }
    if (lane < k) {
        for (int m = 0; m < chunk_rows; ++m) {
            sm_cand_v[m][warp][lane] = -1e38f;
            sm_cand_i[m][warp][lane] = 0x7fffffff;
        }
    }
    __syncthreads();

    const float w_global = reinterpret_cast<const float*>(w_scales + sf_bytes)[1];
    float scale_out[kMaxM];
    float min_v[kMaxM];
    int32_t min_i[kMaxM];
    #pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
        scale_out[m] = (m < chunk_rows) ? (w_global * sm_scale_x[m]) : 0.0f;
        min_v[m] = -1e38f;
        min_i[m] = 0x7fffffff;
    }

    for (int v = tile_start + warp; v < tile_end; v += kTileTopKWarps) {
        const uint8_t* w_row = w_data + size_t(v) * 1024u + size_t(lane) * 32u;
        const uint4 q0 = reinterpret_cast<const uint4*>(w_row)[0];
        const uint4 q1 = reinterpret_cast<const uint4*>(w_row)[1];
        const uint32_t s4 = *reinterpret_cast<const uint32_t*>(w_scales + nvfp4_k2048_lane_sf_offset(v, lane));
        const float2 sf01 = spec_decode_e4m3x2_f2(uint16_t(s4 & 0xFFFFu));
        const float2 sf23 = spec_decode_e4m3x2_f2(uint16_t(s4 >> 16));
        const float sfs[4] = {sf01.x, sf01.y, sf23.x, sf23.y};
        const uint32_t w0s[4] = {q0.x, q0.z, q1.x, q1.z};
        const uint32_t w1s[4] = {q0.y, q0.w, q1.y, q1.w};

        float acc[kMaxM];
        #pragma unroll
        for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t w0 = w0s[g];
            const uint32_t w1 = w1s[g];
            const float gs = sfs[g];
            const int pbase = g * 8;
            __half2 gacc[kMaxM];
            #pragma unroll
            for (int m = 0; m < kMaxM; ++m) gacc[m] = __float2half2_rn(0.0f);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 wh = spec_decode_e2m1x2_h2(uint8_t((w0 >> (j * 8)) & 0xFFu));
                #pragma unroll
                for (int m = 0; m < kMaxM; ++m) {
                    if (m < chunk_rows) gacc[m] = __hfma2(wh, sm_x[m][lane][pbase + j], gacc[m]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 wh = spec_decode_e2m1x2_h2(uint8_t((w1 >> (j * 8)) & 0xFFu));
                #pragma unroll
                for (int m = 0; m < kMaxM; ++m) {
                    if (m < chunk_rows) gacc[m] = __hfma2(wh, sm_x[m][lane][pbase + 4 + j], gacc[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < kMaxM; ++m) {
                if (m < chunk_rows) {
                    const float2 a2 = __half22float2(gacc[m]);
                    acc[m] = fmaf(a2.x + a2.y, gs, acc[m]);
                }
            }
        }

        const int32_t tok_id = (v < prefix_cap) ? v : (tail_start + (v - prefix_cap));
        #pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
            if (m < chunk_rows) {
                const float sum = warp_reduce_sum_down(acc[m]) * scale_out[m];
                if (lane == 0 && isfinite(sum) && topk_better(sum, tok_id, min_v[m], min_i[m])) {
                    int pos = k - 1;
                    while (pos > 0 && topk_better(sum, tok_id, sm_cand_v[m][warp][pos - 1], sm_cand_i[m][warp][pos - 1])) {
                        sm_cand_v[m][warp][pos] = sm_cand_v[m][warp][pos - 1];
                        sm_cand_i[m][warp][pos] = sm_cand_i[m][warp][pos - 1];
                        --pos;
                    }
                    sm_cand_v[m][warp][pos] = sum;
                    sm_cand_i[m][warp][pos] = tok_id;
                    min_v[m] = sm_cand_v[m][warp][k - 1];
                    min_i[m] = sm_cand_i[m][warp][k - 1];
                }
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();

    if (warp < chunk_rows) {
        const int m = warp;
        int ptr = (lane < kTileTopKWarps) ? 0 : k;
        float hv = -1e38f;
        int32_t hi = 0x7fffffff;
        if (lane < kTileTopKWarps) {
            const int32_t cid = sm_cand_i[m][lane][0];
            if (cid != 0x7fffffff) {
                hv = sm_cand_v[m][lane][0];
                hi = cid;
            } else {
                ptr = k;
            }
        }
        const size_t dst_base = (size_t(row_base + m) * size_t(n_tiles) + size_t(tile)) * size_t(k);
        for (int r = 0; r < k; ++r) {
            float bv = (ptr < k) ? hv : -1e38f;
            int32_t bi = (ptr < k) ? hi : 0x7fffffff;
            int32_t bw = (ptr < k) ? lane : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                if (win >= 0 && bi != 0x7fffffff) {
                    tile_ids[dst_base + size_t(r)] = bi;
                    tile_vals[dst_base + size_t(r)] = bv;
                } else {
                    tile_ids[dst_base + size_t(r)] = -1;
                    tile_vals[dst_base + size_t(r)] = -INFINITY;
                }
            }
            if (win >= 0 && lane == win) {
                ++ptr;
                if (ptr < k) {
                    const int32_t cid = sm_cand_i[m][lane][ptr];
                    if (cid != 0x7fffffff) {
                        hv = sm_cand_v[m][lane][ptr];
                        hi = cid;
                    } else {
                        ptr = k;
                    }
                }
            }
        }
    }
}

int zf_nvfp4_lm_head_tile_topk(const float* x, int ld_x, ZfWeight w, int rows, int vocab,
                               int prefix_cap, int tail_start, int n_tile, int k,
                               int32_t* tile_ids, float* tile_vals, cudaStream_t stream) {
    if (rows <= 0 || vocab <= 0 || n_tile <= 0 || k <= 0) return 0;
    const int n_tiles = (vocab + n_tile - 1) / n_tile;
    if (w.qtype != ZF_Q_NVFP4 || w.k != 2048 || rows > 24 || k > kM31TopKMax || vocab > w.n
        || n_tiles > 65535 || !x || !w.data || !w.scales || !tile_ids || !tile_vals) {
        return (int)cudaErrorInvalidValue;
    }
    const size_t sf_bytes = size_t((w.n + 127) >> 7) * 32u * 512u;
    const uint8_t* wd = reinterpret_cast<const uint8_t*>(w.data);
    const uint8_t* ws = reinterpret_cast<const uint8_t*>(w.scales);
    if (rows == 1) {
        zf_launch_pdl(n_tiles, 256, 0, stream, nvfp4_lm_head_tile_topk_m1_k2048_kernel,
            x, wd, ws, vocab, sf_bytes, prefix_cap, tail_start, n_tile, k, tile_ids, tile_vals);
    } else if (rows <= 4) {
        zf_launch_pdl(n_tiles, 256, 0, stream, nvfp4_lm_head_tile_topk_m4_k2048_kernel,
            x, ld_x, wd, ws, rows, vocab, sf_bytes, prefix_cap, tail_start, n_tile, k, tile_ids, tile_vals);
    } else {
        const int n_row_chunks = (rows + 7) >> 3;
        zf_launch_pdl(dim3(n_row_chunks, n_tiles), 256, 0, stream, nvfp4_lm_head_tile_topk_m8_k2048_kernel,
            x, ld_x, wd, ws, rows, vocab, sf_bytes, prefix_cap, tail_start, n_tile, k, tile_ids, tile_vals);
    }
    return cudaGetLastError();
}

// Mission #39: Dedicated M=1 rowwise FP8 E4M3 lm_head + Tile-Local Top-K (`5.4 KiB` static smem,
// 4+ CTAs/SM, 0 stack, 0 spills, 0 bank conflicts). Stores lane-ordered normalized `__half2 sm_x[32][33]`
// (`ck * 8 + 0..7` per lane) and accumulates per-chunk (`|dot16| <= 16*448 = 7,168`, zero FP16 overflow)
// via `__hfma2`.
static __global__ void __launch_bounds__(256, 4) fp8_lm_head_tile_topk_m1_k2048_kernel(
    const float* __restrict__ x,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    int vocab, int n_tile, int k,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    const int tile = int(blockIdx.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;

    __shared__ __half2 sm_x[32][33];
    __shared__ float sm_cand_v[kTileTopKWarps][kM31TopKMax];
    __shared__ int32_t sm_cand_i[kTileTopKWarps][kM31TopKMax];
    __shared__ float sm_amax[8];

    zf_pdl_wait();

    const float4* x4 = reinterpret_cast<const float4*>(x);
    const float4 v0 = x4[tid];
    const float4 v1 = x4[tid + 256];
    float local_amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    if (lane < k) {
        sm_cand_v[warp][lane] = -1e38f;
        sm_cand_i[warp][lane] = 0x7fffffff;
    }
    const float x_amax = block_reduce_amax_256(local_amax, sm_amax, warp, lane);
    const float inv_x = (x_amax > 0.0f && isfinite(x_amax)) ? (1.0f / x_amax) : 0.0f;
    const float scale_x = (inv_x > 0.0f) ? x_amax : 0.0f;

    // Pack `e in 0..1024` (`x[2*e], x[2*e+1]`) into lane-ordered `sm_x[(e>>3)&31][((e>>8)<<3)|(e&7)]`
    // so each lane's 4 coalesced 16-elem chunks sit contiguously at `&sm_x[lane][ck * 8]`.
    const int e0 = tid * 2;
    const int e1 = (tid + 256) * 2;
    sm_x[(e0 >> 3) & 31][((e0 >> 8) << 3) | (e0 & 7)] = __floats2half2_rn(v0.x * inv_x, v0.y * inv_x);
    sm_x[((e0 + 1) >> 3) & 31][(((e0 + 1) >> 8) << 3) | ((e0 + 1) & 7)] = __floats2half2_rn(v0.z * inv_x, v0.w * inv_x);
    sm_x[(e1 >> 3) & 31][((e1 >> 8) << 3) | (e1 & 7)] = __floats2half2_rn(v1.x * inv_x, v1.y * inv_x);
    sm_x[((e1 + 1) >> 3) & 31][(((e1 + 1) >> 8) << 3) | ((e1 + 1) & 7)] = __floats2half2_rn(v1.z * inv_x, v1.w * inv_x);
    __syncthreads();

    float min_v = -1e38f;
    int32_t min_i = 0x7fffffff;
    const __half2* xp = &sm_x[lane][0];

    for (int v = tile_start + warp; v < tile_end; v += kTileTopKWarps) {
        const uint8_t* w_row = w_data + size_t(v) * 2048u;
        const float ws = w_scales[v] * scale_x;
        float acc = 0.0f;

        #pragma unroll
        for (int ck = 0; ck < 4; ++ck) {
            const uint4 wq = reinterpret_cast<const uint4*>(w_row + size_t(ck) * 512u + size_t(lane) * 16u)[0];
            const __half2* rp = xp + ck * 8;
            __half2 cacc = __hmul2(spec_decode_e4m3x2_h2(uint16_t(wq.x & 0xFFFFu)), rp[0]);
            cacc = __hfma2(spec_decode_e4m3x2_h2(uint16_t(wq.x >> 16)), rp[1], cacc);
            cacc = __hfma2(spec_decode_e4m3x2_h2(uint16_t(wq.y & 0xFFFFu)), rp[2], cacc);
            cacc = __hfma2(spec_decode_e4m3x2_h2(uint16_t(wq.y >> 16)), rp[3], cacc);
            cacc = __hfma2(spec_decode_e4m3x2_h2(uint16_t(wq.z & 0xFFFFu)), rp[4], cacc);
            cacc = __hfma2(spec_decode_e4m3x2_h2(uint16_t(wq.z >> 16)), rp[5], cacc);
            cacc = __hfma2(spec_decode_e4m3x2_h2(uint16_t(wq.w & 0xFFFFu)), rp[6], cacc);
            cacc = __hfma2(spec_decode_e4m3x2_h2(uint16_t(wq.w >> 16)), rp[7], cacc);
            const float2 a2 = __half22float2(cacc);
            acc += a2.x + a2.y;
        }

        const float sum = warp_reduce_sum_down(acc) * ws;
        if (lane == 0 && isfinite(sum) && topk_better(sum, v, min_v, min_i)) {
            int pos = k - 1;
            while (pos > 0 && topk_better(sum, v, sm_cand_v[warp][pos - 1], sm_cand_i[warp][pos - 1])) {
                sm_cand_v[warp][pos] = sm_cand_v[warp][pos - 1];
                sm_cand_i[warp][pos] = sm_cand_i[warp][pos - 1];
                --pos;
            }
            sm_cand_v[warp][pos] = sum;
            sm_cand_i[warp][pos] = v;
            min_v = sm_cand_v[warp][k - 1];
            min_i = sm_cand_i[warp][k - 1];
        }
    }
    __syncthreads();
    zf_pdl_trigger();

    if (warp == 0) {
        int ptr = (lane < kTileTopKWarps) ? 0 : k;
        float hv = -1e38f;
        int32_t hi = 0x7fffffff;
        if (lane < kTileTopKWarps) {
            const int32_t cid = sm_cand_i[lane][0];
            if (cid != 0x7fffffff) {
                hv = sm_cand_v[lane][0];
                hi = cid;
            } else {
                ptr = k;
            }
        }
        const size_t dst_base = size_t(tile) * size_t(k);
        for (int r = 0; r < k; ++r) {
            float bv = (ptr < k) ? hv : -1e38f;
            int32_t bi = (ptr < k) ? hi : 0x7fffffff;
            int32_t bw = (ptr < k) ? lane : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                if (win >= 0 && bi != 0x7fffffff) {
                    tile_ids[dst_base + size_t(r)] = bi;
                    tile_vals[dst_base + size_t(r)] = bv;
                } else {
                    tile_ids[dst_base + size_t(r)] = -1;
                    tile_vals[dst_base + size_t(r)] = -INFINITY;
                }
            }
            if (win >= 0 && lane == win) {
                ++ptr;
                if (ptr < k) {
                    const int32_t cid = sm_cand_i[lane][ptr];
                    if (cid != 0x7fffffff) {
                        hv = sm_cand_v[lane][ptr];
                        hi = cid;
                    } else {
                        ptr = k;
                    }
                }
            }
        }
    }
}

// Multi-row (2 <= M <= kMaxM) rowwise FP8 E4M3 lm_head + fused `w_scales[v]` + Tile-Local Top-K.
// Eliminates cuBLASLt small-M FP8 padding + `scale_outer_f32_vec4` + `[M, 248320]` HBM logit R/W.
// With `n_tile=512` -> `485` CTAs saturating all 170 RTX 5090 SMs at 2-4 CTAs/SM, 0 bank conflicts.
template <int kMaxM, int kMinBlocks>
static __global__ void __launch_bounds__(256, kMinBlocks) fp8_lm_head_tile_topk_mrow_k2048_kernel(
    const float* __restrict__ x, int ld_x,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    int rows, int vocab, int n_tile, int k,
    int32_t* __restrict__ tile_ids, float* __restrict__ tile_vals) {
    const int tile = int(blockIdx.x);
    const int n_tiles = int(gridDim.x);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int tile_start = tile * n_tile;
    const int tile_end = (tile_start + n_tile < vocab) ? (tile_start + n_tile) : vocab;

    // [kMaxM][4 chunks][32 lanes][9 bf16x2]: odd stride 9 => 0 bank conflicts across 32 lanes.
    // kMaxM=8: 36,864 B + 10,240 B = 47,104 B (< 48 KiB default static smem, 2 CTAs/SM on sm_120).
    __shared__ __nv_bfloat162 sm_x[kMaxM][4][32][9];
    __shared__ float sm_cand_v[kMaxM][kTileTopKWarps][kM31TopKMax];
    __shared__ int32_t sm_cand_i[kMaxM][kTileTopKWarps][kM31TopKMax];

    zf_pdl_wait();

    const int total_pairs = rows * 1024;
    for (int idx = tid; idx < total_pairs; idx += 256) {
        const int m = idx >> 10;
        const int rem = idx & 1023;
        const int ck = rem >> 8;
        const int l = (rem >> 3) & 31;
        const int p = rem & 7;
        const float2 xv = reinterpret_cast<const float2*>(x + size_t(m) * size_t(ld_x))[rem];
        sm_x[m][ck][l][p] = __floats2bfloat162_rn(xv.x, xv.y);
    }
    if (lane < k) {
        for (int m = 0; m < rows; ++m) {
            sm_cand_v[m][warp][lane] = -1e38f;
            sm_cand_i[m][warp][lane] = 0x7fffffff;
        }
    }
    __syncthreads();

    float min_v[kMaxM];
    int32_t min_i[kMaxM];
    #pragma unroll
    for (int m = 0; m < kMaxM; ++m) {
        min_v[m] = -1e38f;
        min_i[m] = 0x7fffffff;
    }

    for (int v = tile_start + warp; v < tile_end; v += kTileTopKWarps) {
        const uint8_t* w_row = w_data + size_t(v) * 2048u;
        const float ws = w_scales[v];
        float acc[kMaxM];
        #pragma unroll
        for (int m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int ck = 0; ck < 4; ++ck) {
            const uint4 wq = reinterpret_cast<const uint4*>(w_row + size_t(ck) * 512u + size_t(lane) * 16u)[0];
            const uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
            #pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t word = words[wi];
                const float2 wf0 = spec_decode_e4m3x2_f2(uint16_t(word & 0xFFFFu));
                const float2 wf1 = spec_decode_e4m3x2_f2(uint16_t(word >> 16));
                const int p0 = wi * 2;
                #pragma unroll
                for (int m = 0; m < kMaxM; ++m) {
                    if (m < rows) {
                        const float2 x0 = __bfloat1622float2(sm_x[m][ck][lane][p0]);
                        const float2 x1 = __bfloat1622float2(sm_x[m][ck][lane][p0 + 1]);
                        acc[m] = fmaf(wf0.x, x0.x, fmaf(wf0.y, x0.y,
                                 fmaf(wf1.x, x1.x, fmaf(wf1.y, x1.y, acc[m]))));
                    }
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < kMaxM; ++m) {
            if (m < rows) {
                const float sum = warp_reduce_sum_down(acc[m]) * ws;
                if (lane == 0 && isfinite(sum) && topk_better(sum, v, min_v[m], min_i[m])) {
                    int pos = k - 1;
                    while (pos > 0 && topk_better(sum, v, sm_cand_v[m][warp][pos - 1], sm_cand_i[m][warp][pos - 1])) {
                        sm_cand_v[m][warp][pos] = sm_cand_v[m][warp][pos - 1];
                        sm_cand_i[m][warp][pos] = sm_cand_i[m][warp][pos - 1];
                        --pos;
                    }
                    sm_cand_v[m][warp][pos] = sum;
                    sm_cand_i[m][warp][pos] = v;
                    min_v[m] = sm_cand_v[m][warp][k - 1];
                    min_i[m] = sm_cand_i[m][warp][k - 1];
                }
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();

    if (warp < rows) {
        const int m = warp;
        int ptr = (lane < kTileTopKWarps) ? 0 : k;
        float hv = -1e38f;
        int32_t hi = 0x7fffffff;
        if (lane < kTileTopKWarps) {
            const int32_t cid = sm_cand_i[m][lane][0];
            if (cid != 0x7fffffff) {
                hv = sm_cand_v[m][lane][0];
                hi = cid;
            } else {
                ptr = k;
            }
        }
        const size_t dst_base = (size_t(m) * size_t(n_tiles) + size_t(tile)) * size_t(k);
        for (int r = 0; r < k; ++r) {
            float bv = (ptr < k) ? hv : -1e38f;
            int32_t bi = (ptr < k) ? hi : 0x7fffffff;
            int32_t bw = (ptr < k) ? lane : -1;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                if (win >= 0 && bi != 0x7fffffff) {
                    tile_ids[dst_base + size_t(r)] = bi;
                    tile_vals[dst_base + size_t(r)] = bv;
                } else {
                    tile_ids[dst_base + size_t(r)] = -1;
                    tile_vals[dst_base + size_t(r)] = -INFINITY;
                }
            }
            if (win >= 0 && lane == win) {
                ++ptr;
                if (ptr < k) {
                    const int32_t cid = sm_cand_i[m][lane][ptr];
                    if (cid != 0x7fffffff) {
                        hv = sm_cand_v[m][lane][ptr];
                        hi = cid;
                    } else {
                        ptr = k;
                    }
                }
            }
        }
    }
}

int zf_fp8_lm_head_tile_topk(const float* x, int ld_x, ZfWeight w, int rows, int vocab,
                             int n_tile, int k,
                             int32_t* tile_ids, float* tile_vals, cudaStream_t stream) {
    if (rows <= 0 || vocab <= 0 || n_tile <= 0 || k <= 0) return 0;
    if (w.qtype != ZF_Q_FP8 || w.k != 2048 || rows > 8 || k > kM31TopKMax || vocab > w.n
        || !x || !w.data || !w.scales || !tile_ids || !tile_vals) {
        return (int)cudaErrorInvalidValue;
    }
    const int n_tiles = (vocab + n_tile - 1) / n_tile;
    const uint8_t* wd = reinterpret_cast<const uint8_t*>(w.data);
    const float* ws = reinterpret_cast<const float*>(w.scales);
    if (rows == 1) {
        zf_launch_pdl(n_tiles, 256, 0, stream, fp8_lm_head_tile_topk_m1_k2048_kernel,
            x, wd, ws, vocab, n_tile, k, tile_ids, tile_vals);
    } else if (rows <= 4) {
        zf_launch_pdl(n_tiles, 256, 0, stream, fp8_lm_head_tile_topk_mrow_k2048_kernel<4, 4>,
            x, ld_x, wd, ws, rows, vocab, n_tile, k, tile_ids, tile_vals);
    } else {
        zf_launch_pdl(n_tiles, 256, 0, stream, fp8_lm_head_tile_topk_mrow_k2048_kernel<8, 2>,
            x, ld_x, wd, ws, rows, vocab, n_tile, k, tile_ids, tile_vals);
    }
    return cudaGetLastError();
}

// ======================================================================================
// 11. Mission #33 — Fused MTP Draft Merge+Sample+Remap & In-Graph Stochastic Verify
// ======================================================================================
static __device__ __forceinline__ int spec_compute_topk_probs(
    const int32_t* ids, const float* logits, int k,
    float temperature, float top_p, float min_p, int top_k,
    int prefix_cap, int tail_start, bool do_remap,
    int32_t* out_ids, float* out_probs) {
    int len = 0;
    while (len < k && ids[len] >= 0) ++len;
    if (len == 0) return 0;
    auto remap = [&](int32_t id) -> int32_t {
        if (!do_remap) return id;
        return (id < prefix_cap) ? id : (tail_start + (id - prefix_cap));
    };
    const int32_t first_id = remap(ids[0]);
    const float max_logit = logits[0];
    if (temperature <= 0.0f || len == 1 || !isfinite(max_logit)) {
        out_ids[0] = first_id;
        out_probs[0] = 1.0f;
        return 1;
    }
    const int n = (top_k > 0 && top_k < len) ? top_k : len;
    float weights[kTileTopKMax];
    float total = 0.0f;
    for (int i = 0; i < n; ++i) {
        const float l = logits[i];
        float wt = 0.0f;
        if (isfinite(l)) {
            wt = (l == max_logit) ? 1.0f : expf((l - max_logit) / temperature);
        }
        weights[i] = wt;
        total += wt;
    }
    if (total <= 0.0f || !isfinite(total)) {
        out_ids[0] = first_id;
        out_probs[0] = 1.0f;
        return 1;
    }
    for (int i = 0; i < n; ++i) weights[i] /= total;
    const float min_weight = min_p * weights[0];
    const float nucleus = fminf(fmaxf(top_p, 0.0f), 1.0f);
    float retained = 0.0f;
    int keep = 0;
    for (int i = 0; i < n; ++i) {
        const float p = weights[i];
        if (!(p > 0.0f && p >= min_weight)) break;
        retained += p;
        keep = i + 1;
        if (nucleus < 1.0f && retained >= nucleus) break;
    }
    if (keep == 0 || retained <= 0.0f) {
        out_ids[0] = first_id;
        out_probs[0] = 1.0f;
        return 1;
    }
    const float inv = 1.0f / retained;
    for (int i = 0; i < keep; ++i) {
        out_ids[i] = remap(ids[i]);
        out_probs[i] = weights[i] * inv;
    }
    return keep;
}

static __device__ __forceinline__ int32_t spec_sample_probs_u(
    const int32_t* ids, const float* probs, int len, float u) {
    if (len <= 0) return 0;
    float total = 0.0f;
    for (int i = 0; i < len; ++i) total += probs[i];
    const float uc = fminf(fmaxf(u, 0.0f), 1.0f - 1.1920928955078125e-7f);
    float draw = uc * total;
    for (int i = 0; i < len; ++i) {
        draw -= probs[i];
        if (draw < 0.0f) return ids[i];
    }
    return ids[len - 1];
}

// Single-row fused tile-topk merge + sparse probability normalization + draft vocab remap + sample.
// Replaces `zf_tile_topk_merge_final` + `zf_sample_topk` + `zf_remap_draft_ids` + CPU `topk_candidates_to_probs`
// for single-sequence MTP drafting so `draft_ids` / `draft_probs` stay strictly GPU-resident for verify.
static __global__ void tile_topk_merge_sample_remap_kernel(
    const int32_t* __restrict__ tile_ids, const float* __restrict__ tile_vals,
    int n_tiles, int k, int prefix_cap, int tail_start,
    const float* __restrict__ temp_ptr, const float* __restrict__ top_p_ptr,
    const float* __restrict__ min_p_ptr, const int32_t* __restrict__ top_k_ptr,
    const float* __restrict__ uniform_ptr,
    int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
    int32_t* __restrict__ out_sampled_tok) {
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ int32_t sm_cids[4][kTileTopKMax];
    __shared__ float sm_cvals[4][kTileTopKMax];
    __shared__ int32_t sm_ids[kTileTopKMax];
    __shared__ float sm_vals[kTileTopKMax];

    zf_pdl_wait();

    if (n_tiles <= 128) {
        if (w == 0) {
            warp_merge_sorted_tiles_128(tile_ids, tile_vals, 0, n_tiles, k, lane, sm_ids, sm_vals);
        }
    } else {
        const int n_chunks = (n_tiles + 127) >> 7;
        if (w < n_chunks) {
            const int c_start = w * 128;
            const int c_len = (c_start + 128 < n_tiles) ? 128 : (n_tiles - c_start);
            warp_merge_sorted_tiles_128(
                tile_ids, tile_vals, size_t(c_start) * size_t(k), c_len, k, lane,
                sm_cids[w], sm_cvals[w]);
        }
        __syncthreads();
        if (w == 0) {
            int ptr = (lane < n_chunks) ? 0 : k;
            float hv = -1e38f;
            int32_t hi = 0x7fffffff;
            if (lane < n_chunks) {
                const int32_t cid = sm_cids[lane][0];
                const float cv = (cid >= 0) ? sm_cvals[lane][0] : -1e38f;
                if (cid >= 0 && isfinite(cv)) {
                    hv = cv;
                    hi = cid;
                } else {
                    ptr = k;
                }
            }
            for (int r = 0; r < k; ++r) {
                float bv = (ptr < k) ? hv : -1e38f;
                int32_t bi = (ptr < k) ? hi : 0x7fffffff;
                int32_t bw = (ptr < k) ? lane : -1;
                #pragma unroll
                for (int off = 2; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                    const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                    if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                        bv = ov;
                        bi = oi;
                        bw = ow;
                    }
                }
                const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
                if (lane == 0) {
                    if (win >= 0 && bi != 0x7fffffff) {
                        sm_ids[r] = bi;
                        sm_vals[r] = bv;
                    } else {
                        sm_ids[r] = -1;
                        sm_vals[r] = -INFINITY;
                    }
                }
                if (win >= 0 && lane == win) {
                    ++ptr;
                    if (ptr < k) {
                        const int32_t cid = sm_cids[lane][ptr];
                        const float cv = (cid >= 0) ? sm_cvals[lane][ptr] : -1e38f;
                        if (cid >= 0 && isfinite(cv)) {
                            hv = cv;
                            hi = cid;
                        } else {
                            ptr = k;
                        }
                    }
                }
            }
        }
    }

    if (threadIdx.x == 0) {
        int32_t p_ids[kTileTopKMax];
        float p_probs[kTileTopKMax];
        const int keep = spec_compute_topk_probs(
            sm_ids, sm_vals, k, *temp_ptr, *top_p_ptr, *min_p_ptr, *top_k_ptr,
            prefix_cap, tail_start, true, p_ids, p_probs);
        for (int i = 0; i < k; ++i) {
            if (i < keep) {
                out_ids[i] = p_ids[i];
                out_probs[i] = p_probs[i];
            } else {
                out_ids[i] = -1;
                out_probs[i] = 0.0f;
            }
        }
        *out_sampled_tok = spec_sample_probs_u(p_ids, p_probs, keep, *uniform_ptr);
    }
}

int zf_tile_topk_merge_sample_remap(const int32_t* tile_ids, const float* tile_vals,
                                    int n_tiles, int k, int prefix_cap, int tail_start,
                                    const float* temp_ptr, const float* top_p_ptr,
                                    const float* min_p_ptr, const int32_t* top_k_ptr,
                                    const float* uniform_ptr,
                                    int32_t* out_ids, float* out_probs,
                                    int32_t* out_sampled_tok, cudaStream_t stream) {
    if (n_tiles <= 0 || k <= 0) return 0;
    if (n_tiles > 512 || k > kTileTopKMax || !tile_ids || !tile_vals
        || !temp_ptr || !top_p_ptr || !min_p_ptr || !top_k_ptr || !uniform_ptr
        || !out_ids || !out_probs || !out_sampled_tok) {
        return (int)cudaErrorInvalidValue;
    }
    const int threads = (n_tiles <= 128) ? kWarp : (4 * kWarp);
    zf_launch_pdl(1, threads, 0, stream, tile_topk_merge_sample_remap_kernel,
        tile_ids, tile_vals, n_tiles, k, prefix_cap, tail_start,
        temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, uniform_ptr,
        out_ids, out_probs, out_sampled_tok);
    return cudaGetLastError();
}

// Mission #41 + #43: Shared in-graph lossless speculative verifier supporting both:
// - Bottom-up Optimal Block Verification (`arXiv:2505.12398`, `ZF_MTP_VERIFY_FLAG_OPT_BLOCK`)
// - Legacy top-down Leviathan/Chen rejection (`flags == 0`, default).
// Uses FP32 arithmetic (avoiding RTX 5090 1/64-rate FP64) and caller-provided shared
// `sm_opt_r[17]` + `sm_opt_diff[kTileTopKMax]` (eliminating the second O(p_len * draft_k_stride)
// nested scan) so `ptxas` emits 0 B local-memory spills.
static __device__ __forceinline__ void spec_mtp_verify_chain_device(
    const int32_t (*sm_p_ids)[kTileTopKMax],
    const float (*sm_p_probs)[kTileTopKMax],
    const int32_t* sm_p_len,
    float* sm_opt_r,
    float* sm_opt_diff,
    int dk,
    const int32_t* seq_toks,
    const int32_t* seq_ids,
    const float* seq_probs,
    int draft_k_stride,
    const ZfMtpVerifyMeta& meta,
    int32_t* out_acc,
    int32_t* out_bonus) {
    if (dk <= 0) {
        *out_acc = 0;
        *out_bonus = spec_sample_probs_u(sm_p_ids[0], sm_p_probs[0], sm_p_len[0], meta.u_res[0]);
        return;
    }

    if ((meta.flags & ZF_MTP_VERIFY_FLAG_OPT_BLOCK) != 0) {
        // Exact EOS truncation: stop chain at earliest EOS draft token so downstream p_{e+1} is never needed.
        int eff_dk = dk;
        bool leaf_is_eos = false;
        for (int i = 0; i < dk; ++i) {
            if (seq_toks[i] == meta.eos_id) {
                eff_dk = i + 1;
                leaf_is_eos = true;
                break;
            }
        }
        // Pass 1: top-down cumulative path acceptance probabilities `r[0..=eff_dk]` in fast FP32.
        sm_opt_r[0] = 1.0f;
        for (int i = 0; i < eff_dk; ++i) {
            const float ri = sm_opt_r[i];
            const int p_len = sm_p_len[i];
            if (ri <= 0.0f || p_len <= 0) {
                sm_opt_r[i + 1] = 0.0f;
                continue;
            }
            const int32_t d_tok = seq_toks[i];
            const int32_t* q_ids = seq_ids + size_t(i) * size_t(draft_k_stride);
            const float* q_probs = seq_probs + size_t(i) * size_t(draft_k_stride);
            float p_d = 0.0f;
            for (int m = 0; m < p_len; ++m) {
                if (sm_p_ids[i][m] == d_tok) {
                    p_d = sm_p_probs[i][m];
                    break;
                }
            }
            float q_d = 0.0f;
            for (int j = 0; j < draft_k_stride; ++j) {
                const int32_t qid = q_ids[j];
                if (qid < 0) break;
                if (qid == d_tok) {
                    q_d = q_probs[j];
                    break;
                }
            }
            if (p_d <= 0.0f) {
                sm_opt_r[i + 1] = 0.0f;
            } else if (q_d <= 0.0f) {
                sm_opt_r[i + 1] = 1.0f;
            } else {
                const float ratio = ri * __fdividef(p_d, q_d);
                sm_opt_r[i + 1] = (ratio < 1.0f) ? ratio : 1.0f;
            }
        }
        // Pass 2: leaf acceptance check at `eff_dk`.
        const float r_leaf = sm_opt_r[eff_dk];
        if (r_leaf >= 1.0f || (r_leaf > 0.0f && meta.u_acc[eff_dk - 1] < r_leaf)) {
            if (leaf_is_eos) {
                *out_acc = eff_dk - 1;
                *out_bonus = seq_toks[eff_dk - 1];
            } else {
                *out_acc = eff_dk;
                *out_bonus = (sm_p_len[eff_dk] > 0)
                    ? spec_sample_probs_u(sm_p_ids[eff_dk], sm_p_probs[eff_dk], sm_p_len[eff_dk], meta.u_res[eff_dk])
                    : seq_toks[eff_dk - 1];
            }
            return;
        }
        // Pass 3: bottom-up traversal `i = eff_dk - 1` down to `0` with single-pass `sm_opt_diff` cache.
        for (int i = eff_dk - 1; i >= 0; --i) {
            const float ri = sm_opt_r[i];
            if (i > 0 && ri <= 0.0f) continue;
            const int p_len = sm_p_len[i];
            if (p_len <= 0) {
                if (i == 0) {
                    *out_acc = 0;
                    *out_bonus = seq_toks[0];
                    return;
                }
                continue;
            }
            const int32_t* q_ids = seq_ids + size_t(i) * size_t(draft_k_stride);
            const float* q_probs = seq_probs + size_t(i) * size_t(draft_k_stride);
            float z_i = 0.0f;
            for (int m = 0; m < p_len; ++m) {
                const int32_t pid = sm_p_ids[i][m];
                const float pv = sm_p_probs[i][m];
                float qv = 0.0f;
                for (int j = 0; j < draft_k_stride; ++j) {
                    const int32_t qid = q_ids[j];
                    if (qid < 0) break;
                    if (qid == pid) {
                        qv = q_probs[j];
                        break;
                    }
                }
                const float diff = fmaf(ri, pv, -qv);
                const float pos = (diff > 0.0f) ? diff : 0.0f;
                sm_opt_diff[m] = pos;
                z_i += pos;
            }
            bool accept_node;
            if (i == 0 || ri >= 1.0f) {
                accept_node = true;
            } else {
                const float denom = z_i + (1.0f - ri);
                const float p_prime = (denom > 0.0f) ? __fdividef(z_i, denom) : 0.0f;
                accept_node = (z_i > 0.0f) && (meta.u_acc[i - 1] < p_prime);
            }
            if (accept_node) {
                if (z_i > 0.0f) {
                    float draw = meta.u_res[i] * z_i;
                    int32_t chosen = sm_p_ids[i][0];
                    for (int m = 0; m < p_len; ++m) {
                        const float diff = sm_opt_diff[m];
                        if (diff > 0.0f) {
                            chosen = sm_p_ids[i][m];
                            draw -= diff;
                            if (draw <= 0.0f) break;
                        }
                    }
                    *out_acc = i;
                    *out_bonus = chosen;
                } else {
                    *out_acc = i;
                    *out_bonus = spec_sample_probs_u(sm_p_ids[i], sm_p_probs[i], p_len, meta.u_res[i]);
                }
                return;
            }
        }
        *out_acc = 0;
        *out_bonus = spec_sample_probs_u(sm_p_ids[0], sm_p_probs[0], sm_p_len[0], meta.u_res[0]);
        return;
    }

    // Legacy top-down Leviathan/Chen token-by-token stochastic rejection (FP32 + cached sm_opt_diff).
    int acc = 0;
    int32_t bonus = 0;
    bool all_acc = true;
    for (int i = 0; i < dk; ++i) {
        const int p_len = sm_p_len[i];
        const int32_t d_tok = seq_toks[i];
        if (p_len <= 0) {
            acc = i;
            bonus = d_tok;
            all_acc = false;
            break;
        }
        const int32_t* q_ids = seq_ids + size_t(i) * size_t(draft_k_stride);
        const float* q_probs = seq_probs + size_t(i) * size_t(draft_k_stride);
        float p_d = 0.0f;
        for (int m = 0; m < p_len; ++m) {
            if (sm_p_ids[i][m] == d_tok) {
                p_d = sm_p_probs[i][m];
                break;
            }
        }
        float q_d = 0.0f;
        for (int j = 0; j < draft_k_stride; ++j) {
            const int32_t qid = q_ids[j];
            if (qid < 0) break;
            if (qid == d_tok) {
                q_d = q_probs[j];
                break;
            }
        }
        if (p_d > 0.0f && (q_d <= 0.0f || p_d >= q_d || meta.u_acc[i] * q_d < p_d)) {
            if (d_tok == meta.eos_id) {
                acc = i;
                bonus = d_tok;
                all_acc = false;
                break;
            }
            acc = i + 1;
            continue;
        }
        float res_sum = 0.0f;
        for (int m = 0; m < p_len; ++m) {
            const int32_t pid = sm_p_ids[i][m];
            const float pv = sm_p_probs[i][m];
            float qv = 0.0f;
            for (int j = 0; j < draft_k_stride; ++j) {
                const int32_t qid = q_ids[j];
                if (qid < 0) break;
                if (qid == pid) {
                    qv = q_probs[j];
                    break;
                }
            }
            const float diff = (pv > qv) ? (pv - qv) : 0.0f;
            sm_opt_diff[m] = diff;
            res_sum += diff;
        }
        if (res_sum > 0.0f) {
            float draw = meta.u_res[i] * res_sum;
            int32_t chosen = sm_p_ids[i][0];
            for (int m = 0; m < p_len; ++m) {
                const float diff = sm_opt_diff[m];
                if (diff > 0.0f) {
                    chosen = sm_p_ids[i][m];
                    draw -= diff;
                    if (draw <= 0.0f) break;
                }
            }
            acc = i;
            bonus = chosen;
        } else {
            acc = i;
            bonus = spec_sample_probs_u(sm_p_ids[i], sm_p_probs[i], p_len, meta.u_res[i]);
        }
        all_acc = false;
        break;
    }
    if (all_acc) {
        acc = dk;
        bonus = spec_sample_probs_u(sm_p_ids[dk], sm_p_probs[dk], sm_p_len[dk], meta.u_res[dk]);
    }
    *out_acc = acc;
    *out_bonus = bonus;
}

// In-graph lossless stochastic speculative verification for MTP (Optimal Block Verification or legacy top-down).
// Merges `rows = draft_k + 1` tiled top-k rows on GPU, normalizes sparse target probabilities,
// executes exact stochastic verification against GPU-resident `draft_toks/draft_ids/draft_probs`,
// and writes 8 bytes `[acc, bonus]` so the verify CUDA Graph returns with a single 8-byte D2H.
static __global__ void tile_topk_merge_mtp_verify_kernel(
    const int32_t* __restrict__ tile_ids, const float* __restrict__ tile_vals,
    int rows, int n_tiles, int k,
    const int32_t* __restrict__ draft_toks, const int32_t* __restrict__ draft_ids,
    const float* __restrict__ draft_probs, int draft_k_stride,
    const ZfMtpVerifyMeta* __restrict__ meta_dev,
    int32_t* __restrict__ out_acc_and_bonus) {
    constexpr int kMaxRows = 16;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= rows) return;

    __shared__ int32_t sm_ids[kMaxRows][kTileTopKMax];
    __shared__ float sm_vals[kMaxRows][kTileTopKMax];
    __shared__ int32_t sm_cids[kMaxRows][4][kTileTopKMax];
    __shared__ float sm_cvals[kMaxRows][4][kTileTopKMax];
    __shared__ int32_t sm_p_ids[kMaxRows][kTileTopKMax];
    __shared__ float sm_p_probs[kMaxRows][kTileTopKMax];
    __shared__ int32_t sm_p_len[kMaxRows];
    __shared__ float sm_opt_r[kMaxRows + 1];
    __shared__ float sm_opt_diff[kTileTopKMax];

    zf_pdl_wait();

    const size_t src_base = size_t(w) * size_t(n_tiles) * size_t(k);
    if (n_tiles <= 128) {
        warp_merge_sorted_tiles_128(
            tile_ids, tile_vals, src_base, n_tiles, k, lane, sm_ids[w], sm_vals[w]);
    } else {
        const int n_chunks = (n_tiles + 127) >> 7;
        for (int c = 0; c < n_chunks; ++c) {
            const int c_start = c * 128;
            const int c_len = (c_start + 128 < n_tiles) ? 128 : (n_tiles - c_start);
            warp_merge_sorted_tiles_128(
                tile_ids, tile_vals, src_base + size_t(c_start) * size_t(k), c_len, k, lane,
                sm_cids[w][c], sm_cvals[w][c]);
        }
        __syncwarp();
        int ptr = (lane < n_chunks) ? 0 : k;
        float hv = -1e38f;
        int32_t hi = 0x7fffffff;
        if (lane < n_chunks) {
            const int32_t cid = sm_cids[w][lane][0];
            const float cv = (cid >= 0) ? sm_cvals[w][lane][0] : -1e38f;
            if (cid >= 0 && isfinite(cv)) {
                hv = cv;
                hi = cid;
            } else {
                ptr = k;
            }
        }
        for (int r = 0; r < k; ++r) {
            float bv = (ptr < k) ? hv : -1e38f;
            int32_t bi = (ptr < k) ? hi : 0x7fffffff;
            int32_t bw = (ptr < k) ? lane : -1;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
            if (lane == 0) {
                if (win >= 0 && bi != 0x7fffffff) {
                    sm_ids[w][r] = bi;
                    sm_vals[w][r] = bv;
                } else {
                    sm_ids[w][r] = -1;
                    sm_vals[w][r] = -INFINITY;
                }
            }
            if (win >= 0 && lane == win) {
                ++ptr;
                if (ptr < k) {
                    const int32_t cid = sm_cids[w][lane][ptr];
                    const float cv = (cid >= 0) ? sm_cvals[w][lane][ptr] : -1e38f;
                    if (cid >= 0 && isfinite(cv)) {
                        hv = cv;
                        hi = cid;
                    } else {
                        ptr = k;
                    }
                }
            }
        }
    }

    const ZfMtpVerifyMeta meta = *meta_dev;
    if (lane == 0) {
        sm_p_len[w] = spec_compute_topk_probs(
            sm_ids[w], sm_vals[w], k, meta.temperature, meta.top_p, meta.min_p, meta.top_k,
            0, 0, false, sm_p_ids[w], sm_p_probs[w]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int dk = (meta.draft_k < rows) ? meta.draft_k : (rows - 1);
        spec_mtp_verify_chain_device(
            sm_p_ids, sm_p_probs, sm_p_len, sm_opt_r, sm_opt_diff,
            dk, draft_toks, draft_ids, draft_probs, draft_k_stride,
            meta, &out_acc_and_bonus[0], &out_acc_and_bonus[1]);
    }
}

int zf_tile_topk_merge_mtp_verify(const int32_t* tile_ids, const float* tile_vals,
                                  int rows, int n_tiles, int k,
                                  const int32_t* draft_toks, const int32_t* draft_ids,
                                  const float* draft_probs, int draft_k_stride,
                                  const ZfMtpVerifyMeta* meta_dev,
                                  int32_t* out_acc_and_bonus, cudaStream_t stream) {
    if (rows <= 0 || n_tiles <= 0 || k <= 0) return 0;
    if (rows > 16 || n_tiles > 512 || k > kTileTopKMax || draft_k_stride <= 0
        || !tile_ids || !tile_vals || !draft_toks || !draft_ids || !draft_probs
        || !meta_dev || !out_acc_and_bonus) {
        return (int)cudaErrorInvalidValue;
    }
    zf_launch_pdl(1, rows * kWarp, 0, stream, tile_topk_merge_mtp_verify_kernel,
        tile_ids, tile_vals, rows, n_tiles, k,
        draft_toks, draft_ids, draft_probs, draft_k_stride, meta_dev, out_acc_and_bonus);
    return cudaGetLastError();
}

// ======================================================================================
// 12. Mission #40 — Batched Harbor (B=2..8) GPU-Resident MTP Draft & Stochastic Verify
// ======================================================================================
static __global__ void tile_topk_merge_sample_remap_batch_kernel(
    const int32_t* __restrict__ tile_ids, const float* __restrict__ tile_vals,
    int batch, int n_tiles, int k, int prefix_cap, int tail_start,
    const float* __restrict__ temps, const float* __restrict__ top_ps,
    const float* __restrict__ min_ps, const int32_t* __restrict__ top_ks,
    const float* __restrict__ uniforms,
    int32_t* __restrict__ out_ids, float* __restrict__ out_probs, int out_seq_stride,
    int32_t* __restrict__ out_step_toks,
    int32_t* __restrict__ out_draft_toks_col, int draft_tok_stride) {
    const int s = blockIdx.x;
    if (s >= batch) return;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ int32_t sm_cids[4][kTileTopKMax];
    __shared__ float sm_cvals[4][kTileTopKMax];
    __shared__ int32_t sm_ids[kTileTopKMax];
    __shared__ float sm_vals[kTileTopKMax];

    zf_pdl_wait();

    const size_t row_base = size_t(s) * size_t(n_tiles) * size_t(k);
    if (n_tiles <= 128) {
        if (w == 0) {
            warp_merge_sorted_tiles_128(
                tile_ids, tile_vals, row_base, n_tiles, k, lane, sm_ids, sm_vals);
        }
    } else {
        const int n_chunks = (n_tiles + 127) >> 7;
        if (w < n_chunks) {
            const int c_start = w * 128;
            const int c_len = (c_start + 128 < n_tiles) ? 128 : (n_tiles - c_start);
            warp_merge_sorted_tiles_128(
                tile_ids, tile_vals, row_base + size_t(c_start) * size_t(k), c_len, k, lane,
                sm_cids[w], sm_cvals[w]);
        }
        __syncthreads();
        if (w == 0) {
            int ptr = (lane < n_chunks) ? 0 : k;
            float hv = -1e38f;
            int32_t hi = 0x7fffffff;
            if (lane < n_chunks) {
                const int32_t cid = sm_cids[lane][0];
                const float cv = (cid >= 0) ? sm_cvals[lane][0] : -1e38f;
                if (cid >= 0 && isfinite(cv)) {
                    hv = cv;
                    hi = cid;
                } else {
                    ptr = k;
                }
            }
            for (int r = 0; r < k; ++r) {
                float bv = (ptr < k) ? hv : -1e38f;
                int32_t bi = (ptr < k) ? hi : 0x7fffffff;
                int32_t bw = (ptr < k) ? lane : -1;
                #pragma unroll
                for (int off = 2; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                    const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                    if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                        bv = ov;
                        bi = oi;
                        bw = ow;
                    }
                }
                const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
                if (lane == 0) {
                    if (win >= 0 && bi != 0x7fffffff) {
                        sm_ids[r] = bi;
                        sm_vals[r] = bv;
                    } else {
                        sm_ids[r] = -1;
                        sm_vals[r] = -INFINITY;
                    }
                }
                if (win >= 0 && lane == win) {
                    ++ptr;
                    if (ptr < k) {
                        const int32_t cid = sm_cids[lane][ptr];
                        const float cv = (cid >= 0) ? sm_cvals[lane][ptr] : -1e38f;
                        if (cid >= 0 && isfinite(cv)) {
                            hv = cv;
                            hi = cid;
                        } else {
                            ptr = k;
                        }
                    }
                }
            }
        }
    }

    if (threadIdx.x == 0) {
        int32_t p_ids[kTileTopKMax];
        float p_probs[kTileTopKMax];
        const int keep = spec_compute_topk_probs(
            sm_ids, sm_vals, k, temps[s], top_ps[s], min_ps[s], top_ks[s],
            prefix_cap, tail_start, prefix_cap > 0, p_ids, p_probs);
        int32_t* dst_ids = out_ids + size_t(s) * size_t(out_seq_stride);
        float* dst_probs = out_probs + size_t(s) * size_t(out_seq_stride);
        for (int i = 0; i < k; ++i) {
            if (i < keep) {
                dst_ids[i] = p_ids[i];
                dst_probs[i] = p_probs[i];
            } else {
                dst_ids[i] = -1;
                dst_probs[i] = 0.0f;
            }
        }
        const int32_t tok = spec_sample_probs_u(p_ids, p_probs, keep, uniforms[s]);
        out_step_toks[s] = tok;
        if (out_draft_toks_col != nullptr) {
            out_draft_toks_col[size_t(s) * size_t(draft_tok_stride)] = tok;
        }
    }
}

int zf_tile_topk_merge_sample_remap_batch(const int32_t* tile_ids, const float* tile_vals,
                                          int batch, int n_tiles, int k,
                                          int prefix_cap, int tail_start,
                                          const float* temps, const float* top_ps,
                                          const float* min_ps, const int32_t* top_ks,
                                          const float* uniforms,
                                          int32_t* out_ids, float* out_probs, int out_seq_stride,
                                          int32_t* out_step_toks,
                                          int32_t* out_draft_toks_col, int draft_tok_stride,
                                          cudaStream_t stream) {
    if (batch <= 0 || n_tiles <= 0 || k <= 0) return 0;
    if (n_tiles > 512 || k > kTileTopKMax || out_seq_stride < k
        || !tile_ids || !tile_vals || !temps || !top_ps || !min_ps || !top_ks || !uniforms
        || !out_ids || !out_probs || !out_step_toks) {
        return (int)cudaErrorInvalidValue;
    }
    const int threads = (n_tiles <= 128) ? kWarp : (4 * kWarp);
    zf_launch_pdl(batch, threads, 0, stream, tile_topk_merge_sample_remap_batch_kernel,
        tile_ids, tile_vals, batch, n_tiles, k, prefix_cap, tail_start,
        temps, top_ps, min_ps, top_ks, uniforms,
        out_ids, out_probs, out_seq_stride, out_step_toks, out_draft_toks_col, draft_tok_stride);
    return cudaGetLastError();
}

static __global__ void tile_topk_merge_mtp_verify_batch_kernel(
    const int32_t* __restrict__ tile_ids, const float* __restrict__ tile_vals,
    int batch, const int32_t* __restrict__ row_offsets, int n_tiles, int k,
    const int32_t* __restrict__ draft_toks, const int32_t* __restrict__ draft_ids,
    const float* __restrict__ draft_probs, int draft_seq_tok_stride, int draft_k_stride,
    const ZfMtpVerifyMeta* __restrict__ meta_dev,
    int32_t* __restrict__ out_acc_and_bonus) {
    constexpr int kMaxRows = 16;
    const int s = blockIdx.x;
    if (s >= batch) return;
    const int w = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    __shared__ int32_t sm_ids[kMaxRows][kTileTopKMax];
    __shared__ float sm_vals[kMaxRows][kTileTopKMax];
    __shared__ int32_t sm_cids[kMaxRows][4][kTileTopKMax];
    __shared__ float sm_cvals[kMaxRows][4][kTileTopKMax];
    __shared__ int32_t sm_p_ids[kMaxRows][kTileTopKMax];
    __shared__ float sm_p_probs[kMaxRows][kTileTopKMax];
    __shared__ int32_t sm_p_len[kMaxRows];
    __shared__ float sm_opt_r[kMaxRows + 1];
    __shared__ float sm_opt_diff[kTileTopKMax];

    zf_pdl_wait();

    const int row0 = row_offsets[s];
    const int rows = row_offsets[s + 1] - row0;
    const ZfMtpVerifyMeta meta = meta_dev[s];

    if (w < rows && w < kMaxRows) {
        const size_t src_base = size_t(row0 + w) * size_t(n_tiles) * size_t(k);
        if (n_tiles <= 128) {
            warp_merge_sorted_tiles_128(
                tile_ids, tile_vals, src_base, n_tiles, k, lane, sm_ids[w], sm_vals[w]);
        } else {
            const int n_chunks = (n_tiles + 127) >> 7;
            for (int c = 0; c < n_chunks; ++c) {
                const int c_start = c * 128;
                const int c_len = (c_start + 128 < n_tiles) ? 128 : (n_tiles - c_start);
                warp_merge_sorted_tiles_128(
                    tile_ids, tile_vals, src_base + size_t(c_start) * size_t(k), c_len, k, lane,
                    sm_cids[w][c], sm_cvals[w][c]);
            }
            __syncwarp();
            int ptr = (lane < n_chunks) ? 0 : k;
            float hv = -1e38f;
            int32_t hi = 0x7fffffff;
            if (lane < n_chunks) {
                const int32_t cid = sm_cids[w][lane][0];
                const float cv = (cid >= 0) ? sm_cvals[w][lane][0] : -1e38f;
                if (cid >= 0 && isfinite(cv)) {
                    hv = cv;
                    hi = cid;
                } else {
                    ptr = k;
                }
            }
            for (int r = 0; r < k; ++r) {
                float bv = (ptr < k) ? hv : -1e38f;
                int32_t bi = (ptr < k) ? hi : 0x7fffffff;
                int32_t bw = (ptr < k) ? lane : -1;
                #pragma unroll
                for (int off = 2; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                    const int32_t ow = __shfl_down_sync(0xffffffffu, bw, off);
                    if (ow >= 0 && (bw < 0 || topk_better(ov, oi, bv, bi))) {
                        bv = ov;
                        bi = oi;
                        bw = ow;
                    }
                }
                const int32_t win = __shfl_sync(0xffffffffu, bw, 0);
                if (lane == 0) {
                    if (win >= 0 && bi != 0x7fffffff) {
                        sm_ids[w][r] = bi;
                        sm_vals[w][r] = bv;
                    } else {
                        sm_ids[w][r] = -1;
                        sm_vals[w][r] = -INFINITY;
                    }
                }
                if (win >= 0 && lane == win) {
                    ++ptr;
                    if (ptr < k) {
                        const int32_t cid = sm_cids[w][lane][ptr];
                        const float cv = (cid >= 0) ? sm_cvals[w][lane][ptr] : -1e38f;
                        if (cid >= 0 && isfinite(cv)) {
                            hv = cv;
                            hi = cid;
                        } else {
                            ptr = k;
                        }
                    }
                }
            }
        }
        if (lane == 0) {
            sm_p_len[w] = spec_compute_topk_probs(
                sm_ids[w], sm_vals[w], k, meta.temperature, meta.top_p, meta.min_p, meta.top_k,
                0, 0, false, sm_p_ids[w], sm_p_probs[w]);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const int eff_rows = (rows < kMaxRows) ? rows : kMaxRows;
        const int dk = (meta.draft_k < eff_rows) ? meta.draft_k : (eff_rows - 1);
        const int32_t* seq_toks = draft_toks + size_t(s) * size_t(draft_seq_tok_stride);
        const int32_t* seq_ids = draft_ids + size_t(s) * size_t(draft_seq_tok_stride) * size_t(draft_k_stride);
        const float* seq_probs = draft_probs + size_t(s) * size_t(draft_seq_tok_stride) * size_t(draft_k_stride);
        spec_mtp_verify_chain_device(
            sm_p_ids, sm_p_probs, sm_p_len, sm_opt_r, sm_opt_diff,
            dk, seq_toks, seq_ids, seq_probs, draft_k_stride,
            meta, &out_acc_and_bonus[2 * s], &out_acc_and_bonus[2 * s + 1]);
    }
}

int zf_tile_topk_merge_mtp_verify_batch(const int32_t* tile_ids, const float* tile_vals,
                                        int batch, const int32_t* row_offsets,
                                        int max_rows_per_seq, int n_tiles, int k,
                                        const int32_t* draft_toks, const int32_t* draft_ids,
                                        const float* draft_probs,
                                        int draft_seq_tok_stride, int draft_k_stride,
                                        const ZfMtpVerifyMeta* meta_dev,
                                        int32_t* out_acc_and_bonus, cudaStream_t stream) {
    if (batch <= 0 || max_rows_per_seq <= 0 || n_tiles <= 0 || k <= 0) return 0;
    if (max_rows_per_seq > 16 || n_tiles > 512 || k > kTileTopKMax
        || draft_seq_tok_stride <= 0 || draft_k_stride <= 0
        || !tile_ids || !tile_vals || !row_offsets
        || !draft_toks || !draft_ids || !draft_probs
        || !meta_dev || !out_acc_and_bonus) {
        return (int)cudaErrorInvalidValue;
    }
    zf_launch_pdl(batch, max_rows_per_seq * kWarp, 0, stream, tile_topk_merge_mtp_verify_batch_kernel,
        tile_ids, tile_vals, batch, row_offsets, n_tiles, k,
        draft_toks, draft_ids, draft_probs, draft_seq_tok_stride, draft_k_stride,
        meta_dev, out_acc_and_bonus);
    return cudaGetLastError();
}
