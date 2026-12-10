// zinfer — unified C ABI for every CUDA kernel launcher (Rust FFI: src/cuda/ffi.rs).
//
// Conventions (apply to every launcher unless stated otherwise):
// - Every launcher enqueues work on `stream`, never synchronises, never allocates, and returns
//   `cudaGetLastError()` (0 == cudaSuccess). A launch with zero work items returns 0 immediately.
// - Activations, recurrent states and scratch are row-major FP32. `ld*` arguments are row strides in
//   elements. Token-major batches are flattened: T tokens of B sequences, sequence b owning rows
//   [cu_seqlens[b], cu_seqlens[b+1]); `token_seq[t]` is the sequence index of row t.
// - Every RMSNorm multiplies by `(w[i] + w_off)`: pass w_off = 1.0f for Qwen4's zero-centred
//   gammas (HC norms, q/k norms, indexer norms, PLE norms, MTP pre-fc norms) and w_off = 0.0f for
//   raw gammas (Gated DeltaNet `RMSNormGated`). The exporter never folds the offset.
// - Positions are absolute token positions inside their sequence.
// - Partial RoPE uses rotate_half (NeoX) on the first `rot_dim` dims of a head with
//   inv_freq[i] = theta^(-2i/rot_dim), i < rot_dim/2:  y[i] = x[i]cos - x[i+h]sin,
//   y[i+h] = x[i+h]cos + x[i]sin (h = rot_dim/2). For text tokens Qwen4's interleaved MRoPE
//   sections [11, 11, 10] collapse to this exact rotation.
#pragma once

#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ======================================================================================
// Weight formats
// ======================================================================================
// ZF_Q_F32     data: float[n][k]
// ZF_Q_BF16    data: uint16_t (bf16 bits)[n][k]
// ZF_Q_W4G128  data: uint8_t[n][k/2]; byte j of a row holds element 2j in its low nibble and
//              element 2j+1 in its high nibble, both signed two's-complement int4 (-8..7).
//              scales: __half[n][k/128]; w[r][c] = q * scales[r][c/128]. Requires k % 128 == 0.
// ZF_Q_W3G128  data: uint32_t[n][k/32*3]; each group of 32 consecutive elements occupies three
//              consecutive words read as one little-endian 96-bit integer, element i at bits
//              [3i, 3i+3) storing q + 4 (q in -4..3). scales: __half[n][k/128]; w = q * scale.
//              Requires k % 128 == 0.
enum ZfQType {
    ZF_Q_F32 = 0,
    ZF_Q_BF16 = 1,
    ZF_Q_W4G128 = 2,
    ZF_Q_W3G128 = 3,
};

// One linear weight W[n][k] (PyTorch nn.Linear layout: y = x @ W^T).
typedef struct ZfWeight {
    const void* data;
    const void* scales;  // __half*; NULL for F32/BF16
    int32_t qtype;       // enum ZfQType
    int32_t n;           // output features (rows)
    int32_t k;           // input features (cols)
    int32_t _pad;
} ZfWeight;

// A stack of `n_experts` equally shaped weights stored back to back:
// expert e starts at data + e * (bytes of one [n][k] matrix) and scales + e * n * (k/128).
typedef struct ZfExpertWeight {
    const void* data;
    const void* scales;  // __half*; NULL for F32/BF16
    int32_t qtype;
    int32_t n_experts;
    int32_t n;
    int32_t k;
} ZfExpertWeight;

// KV cache element formats:
// ZF_KV_F16     : __half[head_dim] per token
// ZF_KV_Q8      : int8_t[head_dim] + float scale (absmax/127) per token (head_dim + 4 B)
// ZF_KV_Q4      : uint8_t[head_dim/2] + __half scale per 32 elements per token
// ZF_KV_SEALKV3 : SealKV BMS-16 (16-token block): K = __half[head_dim] mean + float[16] scales +
//                 3-bit Rademacher-FWHT Lloyd-Max bitplanes (12 B per 32 elems); V = float[16]
//                 scales + 3-bit Rademacher-FWHT Lloyd-Max bitplanes. Sink (block 0) & active tail
//                 block stay FP16 in per-sequence staging buffers.
// ZF_KV_SEALKV2 : SealKV BMS-16 with 2-bit Rademacher-FWHT Lloyd-Max bitplanes (8 B per 32 elems).
enum ZfKvType {
    ZF_KV_F16 = 0,
    ZF_KV_Q8 = 1,
    ZF_KV_Q4 = 2,
    ZF_KV_SEALKV3 = 3,
    ZF_KV_SEALKV2 = 4,
};

#define ZF_KV_BLOCK 16
#define ZF_QSA_SCORE_TILE 64

// Paged cache geometry:
// - F16/Q8/Q4: [n_blocks][ZF_KV_BLOCK][n_kv_heads][row_bytes].
// - SEALKV3/SEALKV2: [n_blocks][n_kv_heads][k_block_bytes / v_block_bytes] for sealed blocks.
// A sequence maps logical block j (positions [16j, 16j+16)) to physical block
// `block_tables[slot * max_blocks + j]` (modulo `window_blocks` when `window_blocks > 0`).
size_t zf_kv_row_bytes(int kv_dtype, int head_dim);
size_t zf_kv_k_block_bytes(int kv_dtype, int head_dim);
size_t zf_kv_v_block_bytes(int kv_dtype, int head_dim);
size_t zf_idx_pool_row_bytes(int idx_dim);
// ======================================================================================
// zinfer_w4_moe.cu — dense primitives, W4/W3 GEMM, MoE, Hyper-Connections (Slice A)
// ======================================================================================

// y[m][n] = (accumulate ? y[m][n] : 0) + sum_k x[m][k] * W[n][k]. FP32 accumulation.
int zf_linear(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, int accumulate, cudaStream_t stream);

// out[n][k] = dequantised W (FP32). Used once at load for ProbFormer squared weights.
int zf_dequant_weight(ZfWeight w, float* out, cudaStream_t stream);

// out[t][c][d] = bf16_to_f32(table[tokens[t]][d]) for every stream c < n_streams (n_streams >= 1).
int zf_embed(const uint16_t* table, const int32_t* tokens, int T, int D, int n_streams, float* out, cudaStream_t stream);

// Row-wise RMSNorm over `dim`: y[r][i] = x[r][i] * rsqrt(mean(x[r]^2) + eps) * (w[(r % w_rows) * dim + i] + w_off);
// w_rows = 1 broadcasts one gamma, w_rows = hc applies
// the per-stream gammas of a grouped [rows = T*hc] norm. In-place (y == x) allowed.
int zf_rmsnorm(const float* x, int ldx, const float* w, int w_rows, float w_off, int rows, int dim, float eps, float* y, int ldy,
               cudaStream_t stream);

// Row-wise LayerNorm: y = (x - mean) * rsqrt(var + eps) * w + b (biased variance). In-place allowed.
int zf_layernorm(const float* x, int ldx, const float* w, const float* b, int rows, int dim, float eps, float* y, int ldy,
                 cudaStream_t stream);

// y[r][i] = silu(a[r][i]) * b[r][i] for i < n (a, b, y may alias row-wise).
int zf_silu_mul(const float* a, int lda, const float* b, int ldb, int rows, int n, float* y, int ldy, cudaStream_t stream);

// y[i] = x[i] + alpha * z[i], contiguous (y may alias x or z).
int zf_axpy(const float* x, const float* z, float alpha, int64_t n, float* y, cudaStream_t stream);

// dst[i][:] = src[rows[i]][:] for i < n_rows (width floats).
int zf_gather_rows(const float* src, int ld_src, const int32_t* rows, int n_rows, int width, float* dst, int ld_dst,
                   cudaStream_t stream);

// --- MoE (256 experts, top-8, softmax router, renormalised top-k weights) -------------------
// Router: p = softmax(logits[t]); pick the top_k largest (ties -> lower expert id), renormalise
// so the picked weights sum to 1. topk_idx/topk_w: [T][top_k].
int zf_moe_router_topk(const float* logits, int ld, int T, int n_experts, int top_k, int32_t* topk_idx, float* topk_w,
                       cudaStream_t stream);

// For every (token t, slot j) pair p = t*top_k + j with expert e = topk_idx[p]:
//   gu = x[t] @ W_gu[e]^T (W_gu[e]: [2I][K], rows [0, I) = gate, [I, 2I) = up)
//   act[p][i] = silu(gu[i]) * gu[I + i]                                  act: [T*top_k][I]
int zf_moe_gate_up_swiglu(const float* x, int ldx, int T, const int32_t* topk_idx, int top_k, ZfExpertWeight w_gate_up,
                          float* act, cudaStream_t stream);

// out_pairs[p][:] = act[p] @ W_down[topk_idx[p]]^T (W_down[e]: [D][I]).   out_pairs: [T*top_k][D]
int zf_moe_down(const float* act, int T, const int32_t* topk_idx, int top_k, ZfExpertWeight w_down, float* out_pairs,
                cudaStream_t stream);

// y[t][d] = sum_j topk_w[t][j] * out_pairs[t*top_k + j][d] (fixed j order: deterministic)
//         + (shared ? sigmoid(shared_gate_logit[t * ld_sg]) * shared[t][d] : 0)
int zf_moe_combine(const float* out_pairs, const float* topk_w, int T, int top_k, int D, const float* shared, int ld_shared,
                   const float* shared_gate_logit, int ld_sg, float* y, int ldy, cudaStream_t stream);

// --- Hyper-Connections (GatedResidual), hc streams of width D --------------------------------
// The per-stream pre-norm is zf_rmsnorm(res, D, hc_norm, hc, 1.0f, T*hc, D, eps, xn, D):
// xn[t][c*D + i] = rmsnorm_D(res[t][c][:])[i] * (hc_norm[c*D + i] + 1).

// lo[t][i] = silu(lo[t][i] * scale) for i < n (in place; scale = 1/hc).
int zf_hc_lo_silu(float* lo, int ld, int T, int n, float scale, cudaStream_t stream);

// mixed[t][i] = (1/hc) * sum_c xn[t][c*D + i] * sigmoid(gate[t][c*D + i])
int zf_hc_mix(const float* xn, const float* gate, int T, int hc, int D, float* mixed, cudaStream_t stream);

// res[t][c][i] += y[t][i] * (chan_gate ? chan_gate[i] : 1) * 2 * sigmoid(inject[t * ld_inject + c] * inj_scale)
// (inject = raw xn @ W_inject^T, inj_scale = 1/hc; chan_gate = UpLoop round gate, nullable).
int zf_hc_combine(float* res, const float* y, int ldy, const float* inject, int ld_inject, float inj_scale, const float* chan_gate,
                  int T, int hc, int D, cudaStream_t stream);

// ======================================================================================
// zinfer_deltanet.cu — Gated DeltaNet + PLE/Engram causal conv (Slice B)
// ======================================================================================
// GDN geometry: Hk key heads x dk, Hv value heads x dv (Hv % Hk == 0, v head h reads key head
// h / (Hv/Hk)), conv channels C = 2*Hk*dk + Hv*dv laid out [q | k | v]. dk, dv <= 128.
// Recurrent pools are indexed by `slot_ids[b]`:
//   conv_state_pool  float[n_slots][conv_k - 1][C]   (oldest input first)
//   ssm_state_pool   float[n_slots][Hv][dk][dv]

// Save proper prefix histories before running the convolution. Prefixes are indexed by
// [slot][prefix_count][hist][C], where p contains the state after the first p+1 input rows.
// The last token's state is live and not saved.
int zf_conv_save_prefixes(const float* x, int ldx, const float* pool, const int32_t* slot_ids,
                           const int32_t* cu_seqlens, int B, int C, int hist,
                           float* prefixes, int prefix_count, cudaStream_t stream);

// Depthwise causal conv1d (kernel conv_k, weight w[C][conv_k], last tap = current token) + SiLU
// over each sequence's rows of x (ld = ldx), prepending that sequence's conv state; the state is
// replaced by the sequence's last conv_k - 1 inputs. out: [T][C] contiguous.
int zf_gdn_conv1d_silu(const float* x, int ldx, const float* w, int conv_k, float* conv_state_pool, const int32_t* slot_ids,
                       const int32_t* cu_seqlens, int B, int C, float* out, cudaStream_t stream);

// In place on qkv [T][C]: q, k heads L2-normalised (x * rsqrt(sum x^2 + 1e-6)), q scaled by
// dk^-0.5. Gates from ba [T][ld_ba] holding b at [0, Hv) and a at [Hv, 2Hv):
//   g[t][h] = -exp(A_log[h]) * softplus(a + dt_bias[h]),  beta[t][h] = sigmoid(b)
int zf_gdn_prep(float* qkv, int T, int Hk, int Hv, int dk, int dv, const float* ba, int ld_ba, const float* A_log,
                const float* dt_bias, float* g, float* beta, cudaStream_t stream);

// Token-sequential gated delta rule (decode / short chunks), per value head h:
//   S *= exp(g_t); kv = S^T k_t; S += k_t (beta_t (v_t - kv))^T; o_t = S^T q_t
// out: [T][Hv*dv]. Final state written back to the slot. Optional prefixes (null disables
// capture) are [slot][prefix_count][Hv][dk][dv], with the same proper-prefix convention.
int zf_gdn_recurrent(const float* qkv, const float* g, const float* beta, float* ssm_state_pool, const int32_t* slot_ids,
                     const int32_t* cu_seqlens, int B, int Hk, int Hv, int dk, int dv, float* out,
                     float* prefixes, int prefix_count, cudaStream_t stream);

// Chunked WY (chunk 64) prefill of the identical recurrence; same arguments and results as
// zf_gdn_recurrent up to FP32 rounding. Requires dk == dv == 128.
int zf_gdn_chunk_prefill(const float* qkv, const float* g, const float* beta, float* ssm_state_pool, const int32_t* slot_ids,
                         const int32_t* cu_seqlens, int B, int Hk, int Hv, int dk, int dv, float* out, cudaStream_t stream);

// RMSNormGated (sigmoid gate, raw gamma): o[t][h][:] = rmsnorm(o[t][h][:]) * w[:] * sigmoid(z[t][h*dv + :]), in place.
int zf_gdn_gated_rmsnorm(float* o, const float* z, int ldz, const float* w, int T, int Hv, int dv, float eps, cudaStream_t stream);

// PLE gate on hc streams (width D each, HD = hc*D), per token t and stream c:
//   kn = rmsnorm_D(key[t][c]) * (w_key[c] + 1),  qn = rmsnorm_D(res[t][c]) * (w_query[c] + 1)
//   s = <kn, qn> / sqrt(D);  gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
//   gated[t][c][:] = gate * value[t][:];  normed[t][c][:] = rmsnorm_D(gated[t][c]) * (w_conv[c] + 1)
int zf_ple_gate(const float* res, const float* key, const float* value, const float* w_key, const float* w_query,
                const float* w_conv, int T, int hc, int D, float eps, float* gated, float* normed, cudaStream_t stream);

// res[t][:] += gated[t][:] + silu(sum_j w[ch][j] * normed[t - (conv_k-1-j)*dilation][ch]) over HD channels,
// dilated causal depthwise conv with history from `state_pool` float[n_slots][(conv_k-1)*dilation][HD]
// (oldest first), updated to each sequence's last (conv_k-1)*dilation normed rows.
int zf_ple_conv_residual(float* res, const float* gated, const float* normed, const float* w, int conv_k, int dilation,
                         float* state_pool, const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int HD, cudaStream_t stream);

// ======================================================================================
// zinfer_attn_qsa.cu — paged Q4/Q8 KV, partial RoPE, Full-GQA attention, QSA indexer (Slice C)
// ======================================================================================

// Per head of each row: optional RMSNorm (apply_norm != 0) with (w + w_off) then partial RoPE at
// positions[t]. Head h of row t starts at x + t*ld + h*head_stride and spans head_dim floats.
int zf_head_rmsnorm_rope(float* x, int ld, int T, int n_heads, int head_stride, int head_dim, const float* w, float w_off, float eps,
                         int apply_norm, const int32_t* positions, int rot_dim, float theta, cudaStream_t stream);

// Quantise and store k/v rows ([T][n_kv_heads*head_dim] at ld_k/ld_v) into the paged caches (F16/Q8/Q4).
int zf_kv_append(const float* k, int ld_k, const float* v, int ld_v, const int32_t* slot_mapping, int T, int n_kv_heads, int head_dim,
                 int kv_dtype, void* k_cache, void* v_cache, cudaStream_t stream);

// SealKV BMS-16 append: seals completed 16-token blocks (logical block >= 1) into k_cache/v_cache
// and updates per-sequence FP16 sink (block 0) and active tail staging buffers (+ optional prefixes).
int zf_kv_append_sealkv(const float* k, int ld_k, const float* v, int ld_v, const int32_t* token_seq, const int32_t* token_slot,
                        const int32_t* positions, const int32_t* cu_seqlens, const int32_t* slot_ids, const int32_t* block_tables,
                        int max_blocks, int window_blocks, int B, int T, int n_kv_heads, int head_dim, int kv_dtype, void* k_cache,
                        void* v_cache, const void* sink_read, void* sink_write, const void* tail_read, void* tail_write,
                        void* tail_prefixes, int prefix_count, cudaStream_t stream);

// Causal GQA attention over the paged cache (the current rows must already be appended).
// Query row t (head h at q + t*ld_q + h*q_head_stride) of batch sequence token_seq[t] (slot
// token_slot[t]) at position positions[t] attends either to every valid position in the window
// [min_pos, positions[t]] (qsa_sel == NULL) or to the QSA selection plus the unpooled tail.
// When window_blocks > 0, physical block lookups wrap modulo window_blocks and min_pos bounds the
// active sliding window (exact 0..positions[t] while positions[t] < window_blocks * ZF_KV_BLOCK).
int zf_attn_paged(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                  const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                  int window_blocks, const int32_t* token_seq, const int32_t* token_slot, const int32_t* cu_seqlens,
                  const int32_t* positions, const int32_t* qsa_sel, const int32_t* qsa_nsel, int sel_cap, int ratio, int T,
                  int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail,
                  const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out, cudaStream_t stream);

// Zero-idx_raw QSA indexer key append with Q8 pooled keys (`int8_t[idx_dim] + float scale`).
// Uses per-sequence FP32 active tail `tail_read` (`[max_seqs][ratio-1][idx_dim]`) plus in-batch
// `k_raw` to finalise every pool whose closing position satisfies p % ratio == ratio-1:
// mean -> rmsnorm(w + w_off) -> partial RoPE at position p-ratio+1 -> Q8 into `pool_cache`.
// When `update_tail != 0`, updates `tail_write` (and optional `tail_prefixes` for spec rollback).
int zf_qsa_index_append(const float* k_raw, int ld_k, const int32_t* token_seq, const int32_t* token_slot, const int32_t* positions,
                        const int32_t* cu_seqlens, const int32_t* slot_ids, const int32_t* block_tables, int max_blocks,
                        int window_blocks, int B, int T, int idx_dim, int ratio, const float* k_norm_w, float w_off, float eps,
                        int rot_dim, float theta, const float* tail_read, float* tail_write, float* tail_prefixes, int prefix_count,
                        int update_tail, void* pool_cache, cudaStream_t stream);

// Lightning-indexer block selection over Q8 pooled keys. Tiled in chunks of ZF_QSA_SCORE_TILE rows
// so `score_scratch` only needs float[min(T, ZF_QSA_SCORE_TILE)][max_pools].
int zf_qsa_select(const float* q_idx, int ld_q, int n_idx_heads, int idx_dim, const void* pool_cache, const int32_t* block_tables,
                  int max_blocks, int window_blocks, const int32_t* token_slot, const int32_t* positions, int T, int ratio,
                  int top_pools, float* score_scratch, int max_pools, int32_t* sel, int32_t* nsel, cudaStream_t stream);

// ======================================================================================
// zinfer_loop_cram.cu — UpLoop, ProbFormer, CRAM, EBR, HaltRouter, WSP (Slice D)
// ======================================================================================

// out[t][i] = (1/hc) * sum_c res[t][c][i]
int zf_hc_stream_mean(const float* res, int T, int hc, int D, float* out, cudaStream_t stream);

// res[t][c][i] += delta[t][i] * scale for every stream c (broadcast write-back).
int zf_hc_broadcast_add(float* res, const float* delta, int ld_delta, float scale, int T, int hc, int D, cudaStream_t stream);

// g[i] = sigmoid(s * theta[i]) (UpLoop channel gates, computed once at load).
int zf_sigmoid_scale(const float* theta, int64_t n, float s, float* g, cudaStream_t stream);

// out[i] = x[i]^2 (ProbFormer squared weights).
int zf_square(const float* x, int64_t n, float* out, cudaStream_t stream);

// ProbFormer RMSNorm diagonal-Jacobian variance (O(D) per row), gamma = w + w_off:
//   s2 = mean(x^2) + eps, a = x / (D s2), cross = sum a^2 u
//   u_out = gamma^2 / s2 * (max(1 - 2 x a, 0) * u + x^2 * cross), clamped >= 0
int zf_probformer_rmsnorm_var(const float* x, const float* u, const float* w, float w_off, int T, int D, float eps, float* u_out,
                              cudaStream_t stream);

// SwiGLU variance (diagonal closure) of silu(a) * b, elementwise over n:
//   A = sig(a)(1 + a(1 - sig(a))) * b, B = silu(a): out = max(A^2 ua + B^2 ub, 0)
int zf_probformer_swiglu_var(const float* a, const float* ua, const float* b, const float* ub, int64_t n, float* out, cudaStream_t stream);

// u_out = clamp(0.5 u_in + resid_scale * u_mlp + 0.1 (h_post - h_pre)^2, 1e-6, 1e4); tok_u[t] = mean_i u_out[t][i].
// u_out may alias u_in. u_mlp may be NULL (treated as 0). tok_u may be NULL.
int zf_probformer_update(const float* u_in, const float* u_mlp, const float* h_pre, const float* h_post, int T, int D,
                         float resid_scale, float* u_out, float* tok_u, cudaStream_t stream);

// CRAM step 1, per sequence b and slot m over the sequence's rows of h [T][D]:
//   l_t = <slot_q[m], h_t>/sqrt(D) + (tok_u ? 0.25 (log1p(clamp(u_t,0,100)) - mean_seq log1p(clamp(u,0,100))) : 0)
//   slot_ctx[b][m] = sum_t softmax_t(l)_t h_t
int zf_cram_slot_attn(const float* h, const float* tok_u, const float* slot_q, const int32_t* cu_seqlens, int B, int M, int D,
                      float* slot_ctx, cudaStream_t stream);

// CRAM steps 2-4 per sequence (one block, shared memory), MC = M*C:
//   bias[m][c] = <obs_w[c], slot_ctx[b][m]> + obs_b[c] + Bstat[m][c];  logits = bias; p = softmax_c(logits)
//   repeat steps: logits += step_size * ((K_eff @ p_flat)[m*C + c] + bias[m][c]); p = softmax_c(logits)
//   energy[b] = -0.5 p.K_eff.p - sum p*bias;  slot_vecs[b][m][:] = sum_c p[m][c] * proto[m][c][:]
int zf_cram_descent(const float* slot_ctx, const float* obs_w, const float* obs_b, const float* Bstat, const float* K_eff,
                    const float* proto, int B, int M, int C, int D, int steps, float step_size, float* slot_vecs, float* energy,
                    cudaStream_t stream);

// CRAM step 5a: ctx[t][:] = sum_m softmax_m(<h_t, slot_vecs[b][m]>/sqrt(D)) slot_vecs[b][m][:], b = token_seq[t].
int zf_cram_readout(const float* h, const float* slot_vecs, const int32_t* token_seq, int T, int M, int D, float* ctx,
                    cudaStream_t stream);

// CRAM step 5b (after out_proj): delta = layernorm_1e-5(proj[t]) * norm_w + norm_b;
// when tok_u: delta *= clamp(0.75 + 0.25 u_t / max(mean_seq u, 1e-6), 0.75, 1.5);
// res[t][c][:] += residual_scale * delta for every stream c.
int zf_cram_finalize(float* res, const float* proj, const float* norm_w, const float* norm_b, const float* tok_u,
                     const int32_t* cu_seqlens, int B, int hc, int D, float residual_scale, cudaStream_t stream);

// Energy head per sequence over its rows of h [T][D] (H1 = fc1 rows, H2 = fc2 rows):
//   w_t = <pq_w, h_t> + pq_b; a = softmax_t(w); pooled = [sum_t a_t h_t ; h_last] (2D)
//   x = layernorm_1e-5(pooled) * ln_w + ln_b; s1 = silu(fc1 x + b1); s2 = silu(fc2 s1 + b2); E = <fc3, s2> + b3
// When grad_last != NULL also writes dE/dh_last (the h_last half of dE/dpooled) to grad_last[b][D].
// scratch: float[B][2D + H1 + H2 + 2D] .
int zf_energy_head(const float* h, const int32_t* cu_seqlens, int B, int D, const float* pq_w, float pq_b, const float* ln_w,
                   const float* ln_b, const float* fc1_w, const float* fc1_b, int H1, const float* fc2_w, const float* fc2_b, int H2,
                   const float* fc3_w, float fc3_b, float* energy, float* grad_last, float* scratch, cudaStream_t stream);

// EBR 1-step latent refinement: res[last_t(b)][c][:] -= eta * grad_last[b][:] for every stream c.
int zf_latent_refine(float* res, const float* grad_last, const int32_t* cu_seqlens, int B, int hc, int D, float eta,
                     cudaStream_t stream);

// Adaptive halting router (EBR + ProbFormer head) per sequence b:
//   h_pool = mean of the sequence's rows of h; u = mean of its tok_u rows (0 when NULL)
//   x = [h_pool (D), layer_emb (E), round_emb (E), energy[b], energy_prev[b] - energy[b], log1p(clamp(u, 0, 1e3))]
//   p_cont[b] = sigmoid(<full_w, x> + full_b)
int zf_halt_router(const float* h, const float* tok_u, const int32_t* cu_seqlens, int B, int D, const float* layer_emb,
                   const float* round_emb, int E, const float* energy, const float* energy_prev, const float* full_w, float full_b,
                   float* p_cont, cudaStream_t stream);

// Soft / hard halting blend: x_next[t][i] = (1 - p) x_prev[t][i] + p x_next[t][i], p = p_cont[token_seq[t]]
// (hard = 1 forces p to 0 or 1 by p >= threshold). width = hc*D.
int zf_workspace_norm(const float* x, const float* w, int t, int hc, int d, int stride, int offset, float eps, float* out, cudaStream_t stream);
int zf_workspace_finish(float* out, const float* x, const float* norm_prev, const float* delta, const float* g, const float* k, int t, int hc, int d, float eps, int entry, cudaStream_t stream);
int zf_workspace_syndrome(const float* x, int t, int hc, int d, float* out, cudaStream_t stream);
int zf_workspace_select(float* out, const float* early, const float* syndrome, float tau, int t, int width, cudaStream_t stream);
int zf_workspace_contrast(float* out, const float* first, const float* syndrome, float tau, float omega, int t, int hc, int d, cudaStream_t stream);
int zf_workspace_remap(const int32_t* cu, const int32_t* token_seq, const int32_t* token_slot, const int32_t* positions, int t, int max_blocks, int shadow_base, int32_t* table, int32_t* mapping, cudaStream_t stream);

int zf_halt_blend(float* x_next, const float* x_prev, const float* p_cont, const int32_t* token_seq, int T, int width, int hard,
                  float threshold, cudaStream_t stream);

// Over-refusal orthogonalisation on every stream: x -= strength * <x, v> v (v unit-norm [D]).
int zf_orthogonalize(float* res, const float* v, float strength, int T, int hc, int D, cudaStream_t stream);

// WSP rank-r steering on the stream mean m_t: res[t][c][:] += alpha * Bm @ (A @ m_t)  (A [r][D], Bm [D][r]).
int zf_wsp_steer(float* res, const float* A, const float* Bm, int r, float alpha, int T, int hc, int D, cudaStream_t stream);

// Block-loop HyperConnectionLoopAttnRes depth mix (loop_mode = "block"):
//   hist: device array of `depth` pointers to [T][hc][D] states; kn = layernorm_1e-5(hist[d][t][c]) * norm_w + norm_b
//   score[d] = <q[c], kn>/sqrt(D) + bias[d][c]; out[t][c] = sum_d softmax_d(score)_d hist[d][t][c]
int zf_loop_attn_res(const float* const* hist, int depth, const float* q, const float* bias, const float* norm_w, const float* norm_b,
                     int T, int hc, int D, float* out, cudaStream_t stream);

// ======================================================================================
// zinfer_sampler.cu — GPU sampling (Slice E)
// ======================================================================================

// For every b < B and j < P with ids[b*P + j] >= 0: l = logits[b*ld + id];
// l = (l > 0 ? l / mul : l * mul) - add   (repetition multiplier, then additive presence/frequency/DRY).
int zf_apply_token_penalties(float* logits, int ld, int B, const int32_t* ids, const float* mul, const float* add, int P,
                             cudaStream_t stream);

// logits[b][v] = -inf where bit v of mask[b*mask_words + v/32] is 0 (grammar constraint), v < V.
int zf_apply_bitmask(float* logits, int ld, int B, int V, const uint32_t* mask, int mask_words, cudaStream_t stream);

// out_id[b] = argmax_v logits[b][v] (ties -> lowest id), out_val[b] = that logit (nullable).
int zf_argmax(const float* logits, int ld, int B, int V, int32_t* out_id, float* out_val, cudaStream_t stream);

// Exact top-k per row (k <= 1024), sorted by descending logit (ties -> lower id). Output rows have
// stride k; when k > V the trailing k - V entries are padding (id = -1, val = -inf).
int zf_topk(const float* logits, int ld, int B, int V, int k, int32_t* out_ids, float* out_vals, cudaStream_t stream);
// Raw-logit confidence, output [KL(U||p), -mean(log p_top20)].
int zf_confidence(const float* logits, int V, int32_t* top_ids, float* top_vals, float* out, cudaStream_t stream);

// Sample from sorted top-k candidates per row b: keep the first top_k[b] (<= k; <= 0 means k),
// probs = softmax(vals / temperature[b]); drop candidates with p < min_p[b] * p_max; keep the
// shortest prefix with cumulative mass >= top_p[b]; renormalise; pick by inverse CDF with
// uniform[b] in [0, 1). temperature[b] <= 0 -> greedy (first candidate).
int zf_sample_topk(const int32_t* ids, const float* vals, int B, int k, const float* temperature, const float* top_p,
                   const float* min_p, const int32_t* top_k, const float* uniform, int32_t* out_token, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
