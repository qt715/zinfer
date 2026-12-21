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
    ZF_Q_FP8 = 4,
    ZF_Q_NVFP4 = 5,
    ZF_Q_W2G128 = 6,
    ZF_Q_NVFP4_G16 = 7,
};
// One linear weight W[n][k] (PyTorch nn.Linear layout: y = x @ W^T).
typedef struct ZfWeight {
    const void* data;
    const void* scales;  // __half* (W4/W3/W2), uint8_t* FP8 E4M3 (NVFP4_G16); NULL for F32/BF16
    const float* scale2; // optional FP32 global tensor scale (NVFP4_G16); NULL => 1.0f
    int32_t qtype;       // enum ZfQType
    int32_t n;           // output features (rows)
    int32_t k;           // input features (cols)
    int32_t _pad;
} ZfWeight;

// A stack of `n_experts` equally shaped weights stored back to back:
// expert e starts at data + e * (bytes of one [n][k] matrix) and scales + e * n * (k/group_size).
// For ZF_Q_NVFP4_G16: scale2 is float[n_experts][2] for gate_up (separate gate/up tensor scales)
// or float[n_experts] for down (NULL => 1.0f).
typedef struct ZfExpertWeight {
    const void* data;
    const void* scales;  // __half* or uint8_t* FP8 E4M3; NULL for F32/BF16
    const float* scale2; // optional FP32 per-expert (or per-half) scale2; NULL => 1.0f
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
// ZF_KV_SEALKV4 : SealKV4-NVFP4-K4V2 (4.307 GiB @ 1M ctx on Qwen4-35B): K = INT4 offset-binary
//                 channel mean (8 + D/2 B) + 16 rows of post-RoPE RHT no-global-scale 1x16 NVFP4
//                 E2M1/E4M3 (D/2 + D/16 B/row); V = 2-bit Rademacher-FWHT Lloyd-Max (same as SEALKV2).
// ZF_KV_SEALKV2_QJL : TurboQuant SealKV2-QJL (arXiv:2504.19874, 2.625 bpe, 3.28125 GiB @ 1M ctx on
//                 Qwen4-35B, calibration-free): K = 16 rows of {__half2(scale_lm, r_norm) + 2-bit
//                 Rademacher-FWHT Lloyd-Max + 1-bit unbiased QJL sign residual} (3.125 bpe, no block
//                 mean); V = 2-bit Rademacher-FWHT Lloyd-Max (2.125 bpe, identical to SEALKV2/SEALKV4).
// ZF_KV_SEALKV25_POLAR : P3.2-D SealKV2.5-PolarQJL (2.59375 bpe mean, 3,320 B/tok, 3.242 GiB @ 1M ctx):
//                 In-register Rademacher-FWHT H_256 on K (D_k) and V (D_v), 2-bit+1-bit QJL K (100 B/row,
//                 3.125 bpe), 2-bit Gaussian Lloyd-Max V with __half scale (66 B/row, 2.0625 bpe), 64-tok
//                 FP16 recent tail ring. Read path rotates Q once (H*D_k*q), accumulates V in rotated space
//                 with zero per-token V FWHT, and applies a single epilogue inverse D_v*H(acc).
enum ZfKvType {
    ZF_KV_F16 = 0,
    ZF_KV_Q8 = 1,
    ZF_KV_Q4 = 2,
    ZF_KV_SEALKV3 = 3,
    ZF_KV_SEALKV2 = 4,
    ZF_KV_SEALKV4 = 5,
    ZF_KV_SEALKV2_QJL = 6,
    ZF_KV_SEALKV25_POLAR = 7,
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

// Convert FP32 matrix [rows, cols] (stride lds) to BF16 [rows, cols] (stride ldd).
int zf_f32_to_bf16(const float* src, int lds, int rows, int cols, uint16_t* dst, int ldd, cudaStream_t stream);

// Symmetric group-128 W4 quantization from BF16 [rows, k] (k % 128 == 0) into packed nibbles + F16 scales.
int zf_quantize_bf16_to_w4g128(const uint16_t* src_bf16, int rows, int k, uint8_t* dst_q, uint16_t* dst_scales, cudaStream_t stream);

// Per-row FP8 E4M3 dense linear weights and cublasLtMatmul execution.
void* zf_fp8_blas_create(void);
void zf_fp8_blas_destroy(void* handle);
int zf_fp8_prewarm_shape(void* handle, int n, int k, const int32_t* ms, int n_ms, cudaStream_t stream);
int zf_fp8_prewarm_weight(void* handle, ZfWeight w, const int32_t* ms, int n_ms, cudaStream_t stream);
int zf_fp8_prewarm_heuristic(void* handle, int n, int k, int ldy, const int32_t* ms, int n_ms);
int zf_quantize_bf16_to_fp8_rowwise(const uint16_t* src_bf16, int rows, int k, uint8_t* dst_fp8, float* dst_scales, cudaStream_t stream);
int zf_fp8_quantize_f32(const float* x, int ldx, int m, int k, uint8_t* x_fp8_buf, float* x_scales_buf, cudaStream_t stream);
int zf_fp8_linear_prequant(void* handle, const float* x_f32_fallback, int ldx, const uint8_t* x_fp8_buf, const float* x_scales_buf,
                           ZfWeight w, float* y, int ldy, int m, cudaStream_t stream);
int zf_fp8_linear_prequant_raw(void* handle, const uint8_t* x_fp8_buf, ZfWeight w, float* y, int ldy, int m, cudaStream_t stream);
int zf_fp8_linear(void* handle, const float* x, int ldx, ZfWeight w, float* y, int ldy, int m,
                  uint8_t* x_fp8_buf, float* x_scales_buf, cudaStream_t stream);
// Blackwell NVFP4 (E2M1 + VEC16_UE4M3) dense linear weights and cublasLtMatmul execution.
size_t zf_nvfp4_scales_bytes(int rows, int k);
int zf_nvfp4_prewarm_shape(void* handle, int n, int k, const int32_t* ms, int n_ms, cudaStream_t stream);
int zf_nvfp4_prewarm_weight(void* handle, ZfWeight w, const int32_t* ms, int n_ms, cudaStream_t stream);
int zf_nvfp4_prewarm_heuristic(void* handle, int n, int k, int ldy, const int32_t* ms, int n_ms);
uint32_t zf_algo_cache_capacity(void);
uint32_t zf_algo_cache_slot(int m, int n, int k, int ldy);
int zf_algo_cache_prefill_bucket(int m);
int zf_algo_cache_cpu_selftest(void);
int zf_quantize_bf16_to_nvfp4(const uint16_t* src_bf16, int rows, int k, uint8_t* dst_fp4, uint8_t* dst_scales, cudaStream_t stream);
int zf_quantize_fp8_to_nvfp4(const uint8_t* src_fp8, const float* src_scales, int rows, int k,
                             uint8_t* dst_fp4, uint8_t* dst_scales, cudaStream_t stream);
int zf_nvfp4_quantize_f32(const float* x, int ldx, int m, int k, uint8_t* x_fp4_buf, uint8_t* x_sf_buf, cudaStream_t stream);
int zf_nvfp4_quantize_f32_bf16(const float* x, int ldx, int m, int k, uint8_t* x_fp4_buf, uint8_t* x_sf_buf,
                               uint16_t* dst_bf16, cudaStream_t stream);
int zf_silu_mul_nvfp4(const float* a, int lda, const float* b, int ldb, int rows, int n,
                      float* y_opt, int ldy, uint8_t* dst_fp4, uint8_t* dst_sf, cudaStream_t stream);
int zf_silu_mul_nvfp4_bf16(const float* a, int lda, const float* b, int ldb, int rows, int n,
                           float* y_opt, int ldy, uint8_t* dst_fp4, uint8_t* dst_sf,
                           uint16_t* dst_bf16, cudaStream_t stream);
int zf_gdn_gated_rmsnorm_nvfp4(float* o, const float* z, int ldz, const float* w, int T, int Hv, int dv,
                               float eps, int write_f32, uint8_t* dst_fp4, uint8_t* dst_sf, cudaStream_t stream);
int zf_gdn_gated_rmsnorm_nvfp4_bf16(float* o, const float* z, int ldz, const float* w, int T, int Hv, int dv,
                                    float eps, int write_f32, uint8_t* dst_fp4, uint8_t* dst_sf,
                                    uint16_t* dst_bf16, cudaStream_t stream);
int zf_hc_up_mix_t_nvfp4(const float* xn, const float* lo, int ld_lo, const uint16_t* w_up_t,
                         int T, int hc, int D, int r, float* mixed, uint16_t* mixed_bf16,
                         uint8_t* dst_fp4, uint8_t* dst_sf, cudaStream_t stream);
int zf_rmsnorm_nvfp4(const float* x, int ldx, const float* w, float w_off, int rows, int dim, float eps,
                     float* y_opt, int ldy, uint8_t* dst_fp4, uint8_t* dst_sf, cudaStream_t stream);
int zf_nvfp4_linear_prequant(void* handle, const uint8_t* x_fp4_buf, const uint8_t* x_sf_buf,
                             ZfWeight w, float* y, int ldy, int m, cudaStream_t stream);
int zf_nvfp4_linear(void* handle, const float* x, int ldx, ZfWeight w, float* y, int ldy, int m,
                    uint8_t* x_fp4_buf, uint8_t* x_sf_buf, cudaStream_t stream);
// out[n][k] = dequantised W (FP32). Used once at load for ProbFormer squared weights.
int zf_dequant_weight(ZfWeight w, float* out, cudaStream_t stream);
// Native ModelOpt NVFP4 (ZF_Q_NVFP4_G16: E2M1 + per-16 FP8 E4M3 + FP32 scale2) entrypoints.
int zf_nvfp4_g16_dequant_weight(ZfWeight w, float* out, cudaStream_t stream);
int zf_nvfp4_g16_linear(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, int accumulate, cudaStream_t stream);
int zf_nvfp4_g16_moe_gate_up_swiglu(const float* x, int ldx, int T, const int32_t* topk_idx, int top_k,
                                    ZfExpertWeight w_gate_up, float* act, cudaStream_t stream);
int zf_nvfp4_g16_moe_down(const float* act, int T, const int32_t* topk_idx, int top_k,
                          ZfExpertWeight w_down, float* out_pairs, cudaStream_t stream);
int zf_nvfp4_g16_moe_gate_up_swiglu_grouped(const float* x, int ldx, int T, int top_k, ZfExpertWeight w_gate_up,
                                            const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                            const int32_t* u_pairs, const int32_t* u_num,
                                            float* act, cudaStream_t stream);
int zf_nvfp4_g16_moe_down_grouped(const float* act, int T, int top_k, ZfExpertWeight w_down,
                                  const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                  const int32_t* u_pairs, const int32_t* u_num,
                                  float* out_pairs, cudaStream_t stream);
int zf_quantize_bf16_to_nvfp4_g16(const uint16_t* src_bf16, int n_experts, int n, int k, int split_half,
                                  uint8_t* dst_q, uint8_t* dst_scales, float* dst_scale2, cudaStream_t stream);
void zf_nvfp4_moe_set_policy(int gateup_r4, int down_r4);
void zf_nvfp4_moe_set_hfma2(int enable);
int zf_nvfp4_moe_pack_act_h2(const float* x, int ldx, int rows, int k_dim,
                             uint32_t* out_h2, float* out_scales, cudaStream_t stream);
int zf_nvfp4_g16_moe_gate_up_swiglu_pre(const float* x, int ldx, const uint32_t* x_h2, const float* x_scales,
                                        int T, const int32_t* topk_idx, int top_k,
                                        ZfExpertWeight w_gate_up, float* act, cudaStream_t stream);
int zf_nvfp4_g16_moe_down_pre(const float* act, const uint32_t* act_h2, const float* act_scales,
                              int T, const int32_t* topk_idx, int top_k,
                              ZfExpertWeight w_down, float* out_pairs, cudaStream_t stream);
int zf_nvfp4_g16_moe_gate_up_swiglu_grouped_pre(const float* x, int ldx, const uint32_t* x_h2, const float* x_scales,
                                                int T, int top_k, ZfExpertWeight w_gate_up,
                                                const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                const int32_t* u_pairs, const int32_t* u_num,
                                                float* act, cudaStream_t stream);
int zf_nvfp4_g16_moe_down_grouped_pre(const float* act, const uint32_t* act_h2, const float* act_scales,
                                      int T, int top_k, ZfExpertWeight w_down,
                                      const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                      const int32_t* u_pairs, const int32_t* u_num,
                                      float* out_pairs, cudaStream_t stream);
// Mission #41: Blackwell sm_120a native NVFP4 block-scaled mma.sync (m16n8k64) MoE kernels (`T >= 2` only).
void zf_nvfp4_moe_set_sm120_mma(int mode);
void zf_nvfp4_moe_set_sm120_mma_g16(int enable);
int zf_nvfp4_moe_get_sm120_mma_g16(void);
int zf_nvfp4_moe_quant_act_e2m1(const float* x, int ldx, int rows, int k_dim,
                                uint8_t* out_q, uint8_t* out_sf, float* out_s2, cudaStream_t stream);
int zf_nvfp4_g16_moe_gate_up_swiglu_grouped_sm120_mma(
    const uint8_t* x_q, const uint8_t* x_sf, const float* x_s2,
    int T, int top_k, ZfExpertWeight w_gate_up,
    const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
    const int32_t* u_pairs, const int32_t* u_num,
    float* act, cudaStream_t stream);
int zf_nvfp4_g16_moe_down_grouped_sm120_mma(
    const uint8_t* act_q, const uint8_t* act_sf, const float* act_s2,
    int T, int top_k, ZfExpertWeight w_down,
    const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
    const int32_t* u_pairs, const int32_t* u_num,
    float* out_pairs, cudaStream_t stream);
int zf_nvfp4_g16_moe_gate_up_swiglu_sm120_mma(
    const uint8_t* x_q, const uint8_t* x_sf, const float* x_s2,
    int T, const int32_t* topk_idx, int top_k,
    ZfExpertWeight w_gate_up, float* act, cudaStream_t stream);
int zf_nvfp4_g16_moe_down_sm120_mma(
    const uint8_t* act_q, const uint8_t* act_sf, const float* act_s2,
    int T, const int32_t* topk_idx, int top_k,
    ZfExpertWeight w_down, float* out_pairs, cudaStream_t stream);
int zf_nvfp4_g16_moe_fused_direct_sm120_mma(
    const uint8_t* x_q, const uint8_t* x_sf, const float* x_s2,
    int T, const int32_t* topk_idx, int top_k,
    ZfExpertWeight w_gate_up, ZfExpertWeight w_down,
    float* out_pairs, cudaStream_t stream);
// out[t][c][d] = bf16_to_f32(table[tokens[t]][d]) for every stream c < n_streams (n_streams >= 1).
int zf_embed(const uint16_t* table, const int32_t* tokens, int T, int D, int n_streams, float* out, cudaStream_t stream);
int zf_embed_w4(const uint8_t* qdata, const void* scales, const int32_t* tokens, int T, int D, int n_streams, float* out, cudaStream_t stream);
int zf_embed_soft(const uint16_t* table, const int32_t* soft_ids, const float* soft_weights, int T, int K, int D, int n_streams, float* out, cudaStream_t stream);
int zf_embed_w4_soft(const uint8_t* qdata, const void* scales, const int32_t* soft_ids, const float* soft_weights, int T, int K, int D, int n_streams, float* out, cudaStream_t stream);
// Scatter BF16 multimodal embeddings [n_mm, D] into out[mm_rows[m]][0..n_streams][0..D].
int zf_scatter_mm_embeds_bf16(const uint16_t* mm_embeds_bf16, const int32_t* mm_rows, int n_mm, int D, int n_streams,
                              float* out, cudaStream_t stream);

// Row-wise RMSNorm over `dim`: y[r][i] = x[r][i] * rsqrt(mean(x[r]^2) + eps) * (w[(r % w_rows) * dim + i] + w_off);
// w_rows = 1 broadcasts one gamma, w_rows = hc applies
// the per-stream gammas of a grouped [rows = T*hc] norm. In-place (y == x) allowed.
int zf_rmsnorm(const float* x, int ldx, const float* w, int w_rows, float w_off, int rows, int dim, float eps, float* y, int ldy,
               cudaStream_t stream);

// Row-wise LayerNorm: y = (x - mean) * rsqrt(var + eps) * w + b (biased variance). In-place allowed.
int zf_layernorm(const float* x, int ldx, const float* w, const float* b, int rows, int dim, float eps, float* y, int ldy,
                 cudaStream_t stream);

// y[r][i] = silu(a[r][i]) * b[r][i] for i < n (a, b, y may alias row-wise); optional y_bf16 [rows][n].
int zf_silu_mul(const float* a, int lda, const float* b, int ldb, int rows, int n, float* y, int ldy,
                uint16_t* y_bf16, cudaStream_t stream);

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

// Compact routing table for unique active experts (n_experts <= 256, pairs = T * top_k <= 2048).
// Produces u_num[0] unique experts u in [0, u_num[0]): expert id u_exp[u], pair range [u_off[u], u_off[u] + u_cnt[u]) in u_pairs.
int zf_moe_group_experts(const int32_t* topk_idx, int pairs, int n_experts,
                         int32_t* u_exp, int32_t* u_off, int32_t* u_cnt, int32_t* u_pairs, int32_t* u_num,
                         cudaStream_t stream);

// Mission #57: GPU-only 1-CTA active-expert dedup + low-M grouped NVFP4 MoE (`M = 6..31`, `top_k <= 16`,
// `n_experts <= 256`, CUDA-Graph-safe, zero host sync, exact FP32 accumulation parity, 0 B spills).
int zf_nvfp4_moe_lowm_dedup_pack(const int32_t* topk_idx, int pairs, int n_experts,
                                 int32_t* active_experts, int32_t* expert_offsets, int32_t* expert_counts,
                                 int32_t* sorted_pairs, int32_t* d_num_active, cudaStream_t stream);
int zf_nvfp4_g16_moe_gate_up_swiglu_lowm_grouped(const float* x, int ldx, int T, int top_k,
                                                 ZfExpertWeight w_gate_up,
                                                 const int32_t* active_experts, const int32_t* expert_offsets,
                                                 const int32_t* expert_counts, const int32_t* sorted_pairs,
                                                 const int32_t* d_num_active, float* act, cudaStream_t stream);
int zf_nvfp4_g16_moe_down_lowm_grouped(const float* act, int T, int top_k, ZfExpertWeight w_down,
                                       const int32_t* active_experts, const int32_t* expert_offsets,
                                       const int32_t* expert_counts, const int32_t* sorted_pairs,
                                       const int32_t* d_num_active, float* out_pairs, cudaStream_t stream);

// For every (token t, slot j) pair p = t*top_k + j with expert e = topk_idx[p]:
//   gu = x[t] @ W_gu[e]^T (W_gu[e]: [2I][K], rows [0, I) = gate, [I, 2I) = up)
//   act[p][i] = silu(gu[i]) * gu[I + i]                                  act: [T*top_k][I]
int zf_moe_gate_up_swiglu(const float* x, int ldx, int T, const int32_t* topk_idx, int top_k, ZfExpertWeight w_gate_up,
                          float* act, cudaStream_t stream);

// Grouped variant: reads each unique active expert weight once across all routed tokens (CUDA-graph safe).
int zf_pack_w4_act_f32_to_h2(const float* x, int ldx, int rows, int K, uint32_t* out_h2, float* out_scales, cudaStream_t stream);
int zf_pack_moe_act_f32_to_h2(int qtype, const float* x, int ldx, int rows, int K, uint32_t* out_h2, float* out_scales, cudaStream_t stream);
int zf_moe_gate_up_swiglu_grouped(const float* x, int ldx, const uint32_t* x_h2, const float* x_scales,
                                  int T, int top_k, ZfExpertWeight w_gate_up,
                                  const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                  const int32_t* u_pairs, const int32_t* u_num,
                                  float* act, cudaStream_t stream);

// out_pairs[p][:] = act[p] @ W_down[topk_idx[p]]^T (W_down[e]: [D][I]).   out_pairs: [T*top_k][D]
int zf_moe_down(const float* act, int T, const int32_t* topk_idx, int top_k, ZfExpertWeight w_down, float* out_pairs,
                cudaStream_t stream);

// Grouped variant: reads each unique active expert weight once across all routed tokens (CUDA-graph safe).
int zf_moe_down_grouped(const float* act, const uint32_t* act_h2, const float* act_scales,
                        int T, int top_k, ZfExpertWeight w_down,
                        const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                        const int32_t* u_pairs, const int32_t* u_num,
                        float* out_pairs, cudaStream_t stream);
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

// Fused hc_lo_silu + w_up(BF16 [hc*D, r]) + hc_mix for small T<=64, hc==4, r<=64 (does not modify lo).
int zf_hc_up_mix(const float* xn, const float* lo, int ld_lo, ZfWeight w_up, int T, int hc, int D, int r,
                 float* mixed, cudaStream_t stream);

// res[t][c][i] += y[t][i] * (chan_gate ? chan_gate[i] : 1) * 2 * sigmoid(inject[t * ld_inject + c] * inj_scale)
// (inject = raw xn @ W_inject^T, inj_scale = 1/hc; chan_gate = UpLoop round gate, nullable).
int zf_hc_combine(float* res, const float* y, int ldy, const float* inject, int ld_inject, float inj_scale, const float* chan_gate,
                  int T, int hc, int D, cudaStream_t stream);
int zf_bf16_dot_small_n(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, cudaStream_t stream);
int zf_remap_draft_ids(const int32_t* src, int32_t* dst, int n, int prefix_cap, int tail_start, cudaStream_t stream);
int zf_mtp_set_tokens(int32_t* meta_dev, const int32_t* tokens, int c, cudaStream_t stream);
int zf_mtp_advance_meta(int32_t* meta_dev, const int32_t* next_tokens, int c, int mtp_window_blocks, cudaStream_t stream);
int zf_rmsnorm_f32_bf16(const float* x, int ldx, const float* w, int w_rows, float w_off, int rows, int dim, float eps,
                        float* y, int ldy, uint16_t* y_bf16, int ld_bf16, cudaStream_t stream);
int zf_transpose_bf16(const uint16_t* src, uint16_t* dst, int rows, int cols, cudaStream_t stream);
int zf_hc_up_mix_t(const float* xn, const float* lo, int ld_lo, const uint16_t* w_up_t, int T, int hc, int D, int r,
                   float* mixed, uint16_t* mixed_bf16, cudaStream_t stream);
int zf_hc_combine_rmsnorm_f32_bf16(float* res, const float* y, int ldy, const float* inject, int ld_inject, float inj_scale,
                                   const float* chan_gate, const float* norm_w, float w_off, float eps,
                                   int T, int hc, int D, float* xn, uint16_t* x_bf16, cudaStream_t stream);
int zf_restore_prefix_region(void* pool, const void* prefixes, const int32_t* slots, const int32_t* accs,
                             int k, int sd, int stride_bytes, cudaStream_t stream);
int zf_bf16_gemm_small_n_bf16in(const uint16_t* x, int ldx, ZfWeight w, float* y, int ldy, int m, cudaStream_t stream);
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
                       const int32_t* cu_seqlens, int B, int C, float* out,
                       float* prefixes, int prefix_count, cudaStream_t stream);
// Mission #52: Read-only LoopRes-v2 `preview_p1` Pass r>=2 causal conv1d + SiLU.
// For token t in a sequence, tap 0 is Pass r's x[t] and taps 1..conv_k-1 come from Pass 1's
// pre-batch conv state (t == 0) or Pass 1's saved proper prefixes `p1_prefixes[slot, t-1]` (t >= 1).
// Never mutates any conv state; bit-exact with serial T == 1 `preview_p1`.
int zf_gdn_conv1d_silu_preview_p1(const float* x, int ldx, const float* w, int conv_k,
                                  const float* pre_conv_pool, const float* p1_prefixes, int prefix_count,
                                  const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int C,
                                  float* out, cudaStream_t stream);

// In place on qkv [T][C]: q, k heads L2-normalised (x * rsqrt(sum x^2 + 1e-6)), q scaled by
// dk^-0.5. Gates from ba [T][ld_ba] holding b at [0, Hv) and a at [Hv, 2Hv):
//   g[t][h] = -exp(A_log[h]) * softplus(a + dt_bias[h]),  beta[t][h] = sigmoid(b)
int zf_gdn_prep(float* qkv, int T, int Hk, int Hv, int dk, int dv, const float* ba, int ld_ba, const float* A_log,
                const float* dt_bias, float* g, float* beta, cudaStream_t stream);

// Token-sequential gated delta rule (decode / short chunks), per value head h:
//   S *= exp(g_t); kv = S^T k_t; S += k_t (beta_t (v_t - kv))^T; o_t = S^T q_t
// out: [T][Hv*dv]. Final state written back to the slot. Optional prefixes (null disables
// capture) are [slot][prefix_count][Hv][dk][dv], with the same proper-prefix convention.
int zf_gdn_recurrent(const float* qkv, const float* g, const float* beta, float* ssm_state_pool,
                     float* alt_pool, const int32_t* buf_sel,
                     const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int Hk, int Hv, int dk, int dv, float* out,
                     float* prefixes, int prefix_count, cudaStream_t stream);

int zf_gdn_recurrent_rank1(const float* qkv, const float* g, const float* beta, float* ssm_state_pool, const int32_t* slot_ids,
                           const int32_t* cu_seqlens, int B, int Hk, int Hv, float* out,
                           float* prefixes_s0, float* rank1, int prefix_count, const int32_t* buf_sel, cudaStream_t stream);
// Mission #52: Read-only LoopRes-v2 `preview_p1` Pass r>=2 GDN recurrence (dk == dv == 128).
// Loads Pass 1's pre-batch state S^(1)_{base-1} once, evaluates Pass r's output for each token t
// without mutating S^(1), and advances S^(1)_{t-1} -> S^(1)_t in registers via Pass 1's `p1_rank1`.
// Zero global state write-back; bit-exact with serial T == 1 `preview_p1`.
int zf_gdn_recurrent128_preview_p1(const float* qkv, const float* g, const float* beta,
                                   const float* p1_s0_pool, const float* p1_alt_pool, const int32_t* buf_sel,
                                   const float* p1_rank1, int prefix_count,
                                   const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int Hk, int Hv,
                                   float* out, cudaStream_t stream);
void zf_gdn_set_splitv4(int enable);
void zf_gdn_set_verify_chunk(int enable);
void zf_gdn_set_treewy(int mode);
int zf_gdn_treewy_verify128(const float* qkv, const float* g, const float* beta, float* ssm_state_pool,
                            const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int Hk, int Hv,
                            float* out, float* prefixes_s0, float* rank1, int prefix_count,
                            const int32_t* buf_sel, const int32_t* parent_idx, int parent_stride,
                            const int32_t* ring_len_dev, int write_dst, cudaStream_t stream);
int zf_gdn_replay_prefix128(float* ssm_state_pool, float* prefixes_s0, const float* rank1,
                            int slot, int accepted_len, int prefix_count, int Hv, const int32_t* buf_sel, cudaStream_t stream);
int zf_gdn_replay_prefix128_batch(float* ssm_state_pool, float* prefixes_s0, const float* rank1,
                                  const int32_t* slots, const int32_t* acc_lens, int count, int prefix_count, int Hv,
                                  const int32_t* buf_sel, cudaStream_t stream);
// zf_gdn_recurrent up to FP32 rounding. Requires dk == dv == 128.
int zf_gdn_chunk_prefill(const float* qkv, const float* g, const float* beta, float* ssm_state_pool,
                         float* alt_pool, const int32_t* buf_sel,
                         const int32_t* slot_ids, const int32_t* cu_seqlens, int B, int Hk, int Hv, int dk, int dv,
                         float* out, cudaStream_t stream);
// RMSNormGated (sigmoid gate, raw gamma): o[t][h][:] = rmsnorm(o[t][h][:]) * w[:] * sigmoid(z[t][h*dv + :]), in place.
int zf_gdn_gated_rmsnorm(float* o, const float* z, int ldz, const float* w, int T, int Hv, int dv, float eps,
                         uint16_t* out_bf16, cudaStream_t stream);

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
int zf_head_rmsnorm_rope_qk(float* q, int ld_q, int n_q, int q_stride, const float* w_q,
                            float* k, int ld_k, int n_kv, int k_stride, const float* w_k,
                            int T, int head_dim, float w_off, float eps, int apply_norm,
                            const int32_t* positions, int rot_dim, float theta, cudaStream_t stream);
// Per-head optional RMSNorm + Qwen4 interleaved 3D M-RoPE using pos_3d [T, 3] = {pos_t, pos_h, pos_w}.
int zf_head_rmsnorm_mrope(float* x, int ld, int T, int n_heads, int head_stride, int head_dim, const float* w, float w_off, float eps,
                          int apply_norm, const int32_t* pos_3d, int sec_t, int sec_h, int sec_w, int rot_dim, float theta,
                          cudaStream_t stream);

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
// Mission #44 Pillar 4: Configure the unquantized recent-block FP16 ring window for SealKV2-QJL
// (default 4 blocks = 64 recent tokens; clamped 1..8; SealKV3/SealKV2/SealKV4 stay fixed at 1 block).
void zf_sealkv2_qjl_set_tail_blocks(int blocks);
int zf_sealkv2_qjl_get_tail_blocks(void);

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
int zf_attn_paged_mt(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                     const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                     int window_blocks, const int32_t* token_seq, const int32_t* token_slot, const int32_t* cu_seqlens,
                     const int32_t* positions, const int32_t* qsa_sel, const int32_t* qsa_nsel, int sel_cap, int ratio, int T,
                     int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail,
                     const float* current_k, const float* current_v, int ld_kv, float* out, int ld_out, cudaStream_t stream);
// Mission #52: Read-only LoopRes-v2 `preview_p1` Pass r>=2 paged attention.
// For each query t at pos_t: attends to Pass r's own (current_k[t], current_v[t]) at pos == pos_t
// and to Pass 1's KV cache (including `sealkv_tail_prefixes` across block boundaries) for pos < pos_t.
// Bit-exact with serial T == 1 `preview_p1` across all 7 KV dtypes; zero KV mutations.
int zf_attn_paged_preview_p1(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                             const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                             int window_blocks, const int32_t* token_seq, const int32_t* token_slot, const int32_t* cu_seqlens,
                             const int32_t* positions, const int32_t* qsa_sel, const int32_t* qsa_nsel, int sel_cap, int ratio, int T,
                             int Hq, int Hkv, int head_dim, float scale, const void* sealkv_sink, const void* sealkv_tail,
                             const void* sealkv_tail_prefixes, int prefix_count,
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

// Zero-Decode Spotlight: dense exact softmax attention extraction from `n_q` query rows onto
// `[ctx_start, ctx_end)` over full causal keys `[min_pos, pos_q]` (all 5 KV dtypes incl. SealKV-3).
// Accumulates query-averaged head-weighted probabilities into `out_scores[ctx_end - ctx_start]` and
// optionally per-head probabilities into `out_per_head[Hq][ctx_end - ctx_start]`.
int zf_spotlight_attn_scores(const float* q, int ld_q, int q_head_stride, const void* k_cache, int kv_dtype,
                             const int32_t* block_tables, int max_blocks, int window_blocks, int slot,
                             int chunk_start_pos, int chunk_end_pos, int q_row_start, int n_q, int q_total,
                             int ctx_start, int ctx_end, int Hq, int Hkv, int head_dim, float scale,
                             const void* sealkv_sink, const void* sealkv_tail, const float* head_weights,
                             float* out_scores, float* out_per_head, cudaStream_t stream);

// Zero-Decode Spotlight: native QSA lightning-indexer softmax score extraction over all visible Q8 pools.
int zf_spotlight_idx_scores(const float* q_idx, int ld_q, int n_idx_heads, int idx_dim, const void* pool_cache,
                            const int32_t* block_tables, int max_blocks, int window_blocks, int slot,
                            int chunk_start_pos, int q_row_start, int n_q, int q_total, int ctx_start, int ctx_end,
                            int ratio, float layer_weight, float* out_scores, cudaStream_t stream);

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
// Damped Potts CRAM free-energy solver with Hoover monotonic early-stop (optional s_star_out [B, M*C] & steps_used_out [B]).
// When damped_potts != 0: u <- (1 - eta)*u + eta*(K_eff @ s + bias), F(s) = -0.5 s^T K_eff s - bias^T s + sum s log(max(s, 1e-12)).
int zf_cram_descent_potts(const float* slot_ctx, const float* obs_w, const float* obs_b, const float* Bstat, const float* K_eff,
                          const float* proto, int B, int M, int C, int D, int steps, float eta,
                          int damped_potts, int hoover_early_stop, int monotonic_accept, float eps_de, float tau_s,
                          float* slot_vecs, float* energy, float* s_star_out, int32_t* steps_used_out,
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
int zf_workspace_entropy_probe(const float* x, const float* w, float b, int t, int hc, int d, float* out, cudaStream_t stream);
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
int zf_apply_token_penalties_indexed(float* logits, int ld, const int32_t* row_ids, int B, const int32_t* ids,
                                     const float* mul, const float* add, int P, cudaStream_t stream);

// logits[b][v] = -inf where bit v of mask[b*mask_words + v/32] is 0 (grammar constraint), v < V.
int zf_apply_bitmask(float* logits, int ld, int B, int V, const uint32_t* mask, int mask_words, cudaStream_t stream);
int zf_apply_bitmask_indexed(float* logits, int ld, const int32_t* row_ids, int B, int V, const uint32_t* mask,
                             int mask_words, cudaStream_t stream);

// out_id[b] = argmax_v logits[b][v] (ties -> lowest id), out_val[b] = that logit (nullable).
int zf_argmax(const float* logits, int ld, int B, int V, int32_t* out_id, float* out_val, cudaStream_t stream);
int zf_argmax_indexed(const float* logits, int ld, const int32_t* row_ids, int B, int V, int32_t* out_id,
                      float* out_val, cudaStream_t stream);

// Exact top-k per row (k <= 1024), sorted by descending logit (ties -> lower id). Output rows have
// stride k; when k > V the trailing k - V entries are padding (id = -1, val = -inf).
int zf_topk(const float* logits, int ld, int B, int V, int k, int32_t* out_ids, float* out_vals, cudaStream_t stream);
int zf_topk_indexed(const float* logits, int ld, const int32_t* row_ids, int B, int V, int k, int32_t* out_ids,
                    float* out_vals, cudaStream_t stream);
// Raw-logit confidence, output [KL(U||p), -mean(log p_top20)].
int zf_confidence(const float* logits, int V, int32_t* top_ids, float* top_vals, float* out, cudaStream_t stream);
// Parallel batched raw-logit confidence across B rows indexed by row_ids (nullable -> 0..B-1).
int zf_confidence_batch(const float* logits, int ld, const int32_t* row_ids, int B, int V, int32_t* top_ids,
                        float* top_vals, float* out, cudaStream_t stream);

// Sample from sorted top-k candidates per row b: keep the first top_k[b] (<= k; <= 0 means k),
// probs = softmax(vals / temperature[b]); drop candidates with p < min_p[b] * p_max; keep the
// shortest prefix with cumulative mass >= top_p[b]; renormalise; pick by inverse CDF with
// uniform[b] in [0, 1). temperature[b] <= 0 -> greedy (first candidate).
int zf_sample_topk(const int32_t* ids, const float* vals, int B, int k, const float* temperature, const float* top_p,
                   const float* min_p, const int32_t* top_k, const float* uniform, int32_t* out_token, cudaStream_t stream);

// ======================================================================================
// zinfer_spec_draft.cu + zinfer_attn_qsa.cu — DFlash/DMTP drafting & Tree-GDN / Tree-QSA
// ======================================================================================
int zf_hc_mean_pack(const float* h4, int T, int hc, int d, int slot_idx, int n_slots, float* dst, cudaStream_t stream);
int zf_draft_init_block(const float* a_emb, const float* t1_emb, const float* mtp_delta, const float* mask_emb,
                        int blk_len, int d_draft, int use_dmtp, float* out, cudaStream_t stream);
int zf_silu_mul_f32(const float* gate, const float* up, float* out, int n, cudaStream_t stream);
int zf_add_residual_f32(float* y, const float* x, int n, cudaStream_t stream);
int zf_draft_attn(const float* q_blk, const float* k_ctx, const float* v_ctx, int ctx_len,
                  const float* k_blk, const float* v_blk, int blk_len, int Hq, int Hkv, int dim,
                  float scale, float* out, cudaStream_t stream);
int zf_ple_tree_conv_residual(float* res, const float* gated, const float* normed, const float* w, int conv_k,
                              int dilation, const float* state_pool, int slot, const int32_t* parents,
                              int N, int HD, cudaStream_t stream);
int zf_gdn_tree_conv1d_silu(const float* x, int ldx, const float* w, int conv_k, const float* conv_state_pool,
                            int slot, const int32_t* parents, int N, int C, float* out, cudaStream_t stream);
int zf_gdn_tree_recurrent128(const float* qkv, const float* g, const float* beta, const float* ssm_state_pool,
                             int slot, const int32_t* parents, const int32_t* depth_nodes, int depth_count,
                             int Hk, int Hv, float* s_tree, float* out, cudaStream_t stream);
int zf_gdn_chain_verify128(const float* qkv, const float* g, const float* beta, const float* ssm_state_pool,
                           int slot, int N, int Hk, int Hv, float* out, cudaStream_t stream);
int zf_gdn_commit_path128(const float* qkv, const float* g, const float* beta, float* ssm_state_pool, int slot,
                          const int32_t* path_nodes, int path_len, int Hk, int Hv, cudaStream_t stream);
int zf_gdn_commit_path128_batch(const float* qkv, const float* g, const float* beta, float* ssm_state_pool,
                                float* ssm_alt_pool, const int32_t* buf_sel, const int32_t* slots,
                                const int32_t* tree_cu, const int32_t* commit_cu, const int32_t* path_nodes_local,
                                int b, int Hk, int Hv, cudaStream_t stream);
int zf_conv_commit_path(const float* x, int ldx, float* conv_state_pool, int slot, const int32_t* path_nodes,
                        int path_len, int hist, int C, cudaStream_t stream);
int zf_conv_commit_path_batch(const float* x, int ldx, float* conv_state_pool, const int32_t* slots,
                              const int32_t* tree_cu, const int32_t* commit_cu, const int32_t* path_nodes_local,
                              int b, int hist, int C, cudaStream_t stream);
int zf_gather_rows_f32(const float* src, int ld_src, const int32_t* rows, int n_rows, int width,
                       float* dst, int ld_dst, cudaStream_t stream);
int zf_dflash2_dyn_conv(const float* x, const float* dyn_proj, const float* base_kernel,
                        int blk_len, int hidden_size, int kernel_size, int group_size,
                        int phase, float* out, cudaStream_t stream);
int zf_dflash2_ring_append_bf16(const float* k_src, const float* v_src, int n_new, int kv_dim,
                                int ring_cap, int write_pos, uint16_t* k_ring, uint16_t* v_ring,
                                cudaStream_t stream);
int zf_dflash2_swa_attn_bf16(const float* q_blk, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
                             int ring_cap, int ring_start, int ctx_len, int sliding_window, int is_causal,
                             const float* k_blk, const float* v_blk, int blk_len,
                             int Hq, int Hkv, int dim, float scale, float* out, cudaStream_t stream);
int zf_dflash2_markov_edge_scores(int32_t pred_id, const int32_t* cand_ids, const float* unary_logits,
                                  const float* h_proj, const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
                                  int top_k, int rank, float* out_scores, cudaStream_t stream);
int zf_dflash2_markov_sample_chain(int32_t anchor_id, int gamma, int top_k, int rank, float inv_temp, float out_mul,
                                   const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
                                   const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16, const float* uniforms,
                                   int32_t* out_tokens, float* out_probs, cudaStream_t stream);
int zf_dflash2_markov_sample_chain_ze(int32_t anchor_id, int gamma, int top_k, int rank, float inv_temp, float out_mul,
                                      uint64_t seed, uint64_t base_pos,
                                      const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
                                      const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
                                      int32_t* out_tokens, float* out_probs, cudaStream_t stream);
int zf_flash_gumbel_argmax_logits(const float* logits, int ld_logits, int rows, int vocab, float inv_temp,
                                  uint64_t seed, uint64_t base_pos, int32_t* out_tokens, float* out_scores,
                                  cudaStream_t stream);
int zf_lm_head_bf16_tile_topk(const float* x, int ld_x, const uint16_t* w_bf16, int ld_w,
                              int rows, int hidden, int vocab, int n_tile, int k,
                              int32_t* tile_ids, float* tile_vals, cudaStream_t stream);
int zf_tile_topk_merge_final(const int32_t* tile_ids, const float* tile_vals,
                             int rows, int n_tiles, int k,
                             int32_t* out_ids, float* out_vals, cudaStream_t stream);
int zf_dflash2_dyn_conv_tree(const float* x, const float* dyn_proj, const float* base_kernel,
                             const int32_t* parents, int n_nodes, int hidden_size,
                             int kernel_size, int group_size, int phase, float* out,
                             cudaStream_t stream);
int zf_dflash2_swa_tree_attn_bf16(const float* q_tree, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
                                  int ring_cap, int ring_start, int ctx_len, int sliding_window,
                                  const float* k_tree, const float* v_tree, int n_nodes,
                                  const uint8_t* ancestor_mask, const int32_t* node_depths,
                                  int Hq, int Hkv, int dim, float scale, float* out, cudaStream_t stream);
int zf_dflash2_markov_tree_scores(const int32_t* edge_parent_toks, const int32_t* edge_child_slots, int n_edges,
                                  const int32_t* cand_ids_all, const float* unary_logits_all, const float* h_proj_all,
                                  const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
                                  int top_k, int rank, float out_mul, float inv_temp, float* out_scores,
                                  cudaStream_t stream);
// Mission #47 Pillar 1: Single-launch GPU-resident Markov delayed-tree builder
// (eliminates per-depth H2D/D2H/stream.synchronize stalls in `dflash2_tree_step_batch`).
#define ZF_DFLASH2_TREE_MAX_NODES 8
#define ZF_DFLASH2_TREE_MAX_TOPK 32

typedef struct {
    int32_t anchor_id;
    int32_t num_nodes;
    int32_t trunk_len;
    int32_t branch_k;
    int32_t branch_depth;
    int32_t fork_node;
    int32_t max_depth;
    int32_t eff_top_k;
    float inv_temp;
    float top_p;
    float min_p;
    float out_mul;
    int32_t parent_idx[ZF_DFLASH2_TREE_MAX_NODES];
    int32_t depths[ZF_DFLASH2_TREE_MAX_NODES];
    int32_t fork_children[ZF_DFLASH2_TREE_MAX_NODES];
    float uniforms[ZF_DFLASH2_TREE_MAX_NODES];
} ZfDFlash2TreeMeta;

typedef struct {
    int32_t actual_branch_k;
    int32_t actual_num_nodes;
    int32_t dtoks[ZF_DFLASH2_TREE_MAX_NODES];
    int32_t dprobs_len[ZF_DFLASH2_TREE_MAX_NODES];
    int32_t dprobs_ids[ZF_DFLASH2_TREE_MAX_NODES][ZF_DFLASH2_TREE_MAX_TOPK];
    float dprobs_probs[ZF_DFLASH2_TREE_MAX_NODES][ZF_DFLASH2_TREE_MAX_TOPK];
} ZfDFlash2TreeOut;

int zf_dflash2_build_delayed_tree_gpu(const ZfDFlash2TreeMeta* meta_dev,
                                      const int32_t* cand_ids_all, const float* unary_logits_all,
                                      const float* h_proj_all, const uint16_t* pred_cb_bf16,
                                      const uint16_t* succ_cb_bf16, int top_k, int rank,
                                      ZfDFlash2TreeOut* out_dev, cudaStream_t stream);
int zf_gdn_chain_algebra_verify128(const float* qkv, const float* g, const float* beta,
                                   const float* ssm_state_pool, int slot, int N, int Hk, int Hv,
                                   float* out, float* out_delta, float* out_decay, cudaStream_t stream);
int zf_gdn_commit_delta_path128(const float* qkv, const float* delta_keep, const float* decay_keep,
                                float* ssm_state_pool, int slot, const int32_t* path_nodes,
                                int path_len, int Hk, int Hv, cudaStream_t stream);
int zf_loopmax_carry_norm_f32(const float* update, const float* residual,
                              const float* post_norm_w, const float* next_norm_w,
                              float norm_offset, float eps, float next_eps,
                              int rows, int D, float* out_residual, float* out_normed,
                              cudaStream_t stream);
int zf_dneo_mofa_mix_f32(const float* taps, const float* router_logits,
                         const uint8_t* candidate_mask, int T, int L, int D,
                         float* out, cudaStream_t stream);
int zf_dflash2_swa_tree_attn_rej_bf16(const float* q_tree, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
                                      int ring_cap, int ring_start, int ctx_len, int sliding_window,
                                      const float* k_rej, const float* v_rej, const uint8_t* rej_keep_mask, int n_rej,
                                      const float* k_tree, const float* v_tree, int n_nodes,
                                      const uint8_t* ancestor_mask, const int32_t* node_depths,
                                      int Hq, int Hkv, int dim, float scale, float* out, cudaStream_t stream);
int zf_dspine_parent_bridge_f32(float* h_nodes, const float* gate_feat, const float* prev_feat,
                                const float* gate_pred, const float* pred_code,
                                const float* write_weight, const int32_t* parents,
                                int n_nodes, int hidden_size, int rank, float scale,
                                cudaStream_t stream);
int zf_dfly2_qsa_shared_attn_f32(const float* q_tree, const void* k_target_paged, const void* v_target_paged,
                                 int kv_is_bf16, const int32_t* block_tables, int max_blocks, int slot,
                                 int ctx_len, const int32_t* qsa_sel_pools, const int32_t* qsa_nsel,
                                 int top_pools, int compress_ratio,
                                 const float* k_rej, const float* v_rej, const uint8_t* rej_keep_mask, int n_rej,
                                 const float* k_tree, const float* v_tree, int n_nodes,
                                 const uint8_t* ancestor_mask,
                                 int Hq, int Hkv_target, int Hkv_draft, int dim, float scale,
                                 float* out, cudaStream_t stream);
int zf_narrowspec_folded_lm_head_bf16(const float* h_narrow, const uint16_t* w_folded_bf16,
                                      int rows, int vocab_size, int d_narrow, int top_k,
                                      int32_t* tile_ids, float* tile_vals, cudaStream_t stream);

int zf_attn_tree_paged(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                       const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                       int window_blocks, int slot, int base_pos, int N, const uint64_t* ancestor_mask,
                       const float* tree_k, const float* tree_v, int ld_kv, int Hq, int Hkv, int head_dim, float scale,
                       const void* sealkv_sink, const void* sealkv_tail, float* out, int ld_out, cudaStream_t stream);

// Mission #45: Batched multi-slot CUDA-graphable TreeSpark PLE/GDN tree-conv (with fused conv_in copy) & Tree-QSA
int zf_ple_tree_conv_residual_batch(float* res, const float* gated, const float* normed, const float* w, int conv_k,
                                    int dilation, const float* state_pool, const int32_t* slots, const int32_t* cu,
                                    const int32_t* parents, int parent_stride, int B, int max_n, int HD,
                                    cudaStream_t stream);
int zf_gdn_tree_conv1d_silu_batch(const float* x, int ldx, const float* w, int conv_k, const float* conv_state_pool,
                                  const int32_t* slots, const int32_t* cu, const int32_t* parents, int parent_stride,
                                  int B, int max_n, int C, float* out, float* conv_in_copy, int ld_copy,
                                  cudaStream_t stream);
int zf_attn_tree_paged_batch(const float* q, int ld_q, int q_head_stride, const float* gate, int ld_gate, int gate_head_stride,
                             const void* k_cache, const void* v_cache, int kv_dtype, const int32_t* block_tables, int max_blocks,
                             int window_blocks, const int32_t* slots, const int32_t* base_pos_dev, const int32_t* cu,
                             int B, int max_n, const uint64_t* ancestor_mask, const float* tree_k, const float* tree_v,
                             int ld_kv, int Hq, int Hkv, int head_dim, float scale,
                             const void* sealkv_sink, const void* sealkv_tail, float* out, int ld_out, cudaStream_t stream);

// ======================================================================================
// zinfer_ncm.cu — Stage-2/3 NCM latent thinking + Concept-CRAM + EBM + Latent-DFlash
// ======================================================================================
int zf_ncm_l2_norm_drift(float* c_tmp, int ldc, const float* c_real, int ldr, const int32_t* dst_slots,
                         int rows, int dim, float eps, float ema_beta,
                         float* slot_c_hat, float* slot_c_ema,
                         uint32_t* slot_step_count, float* step_out, int step_stride,
                         float* c_ema_prev_out, cudaStream_t stream);
int zf_ncm_l2_norm_drift_spec(float* c_tmp, int ldc, const float* c_real, int ldr, const int32_t* seq_offsets,
                              const int32_t* seq_slots, int n_seqs, int dim, float eps, float ema_beta,
                              const float* slot_c_hat, const float* slot_c_ema,
                              const uint32_t* slot_step_count, float* step_out, int step_stride,
                              float* c_ema_prev_out, cudaStream_t stream);
int zf_ncm_commit_spec_slots(const float* c_hat_tmp, const float* c_raw_tmp, int ldc,
                             const int32_t* seq_offsets, const int32_t* seq_slots,
                             const int32_t* seq_commits, int n_seqs, int dim, float ema_beta,
                             float* slot_c_hat, float* slot_c_ema,
                             uint32_t* slot_step_count, cudaStream_t stream);
int zf_ncm_projector_inject(float* res, const float* delta, int ld_delta,
                            const float* row_scale, float alpha_tanh,
                            int T, int hc, int D, float eps, cudaStream_t stream);
int zf_ncm_pack_halt_in(const float* h, int ldh, const float* c_hat, int ldc,
                        int rows, int D, int C, float eps,
                        float* out, int ld_out, cudaStream_t stream);
int zf_ncm_halt_finish(const float* fc1_out, int ld_fc1, const float* fc1_bias,
                       const float* fc2_w, float fc2_bias,
                       int rows, int H, float* logits_out, int out_stride, cudaStream_t stream);
int zf_ncm_cram_step(const float* c_in, const float* c_ema_prev, int ldc, int rows, int K,
                     const float* obs_w, const float* mem_w, const float* obs_b,
                     const float* k_eff, const float* b_vec, const float* prototypes,
                     float beta_tanh, int M, int C_cls, int K_steps, float step_size,
                     int D, float eps, float* c_out, float* cram_e_out, float* cram_de_out,
                     cudaStream_t stream);
int zf_ncm_cram_step_potts(const float* c_in, const float* c_ema_prev, int ldc, int rows, int K,
                           const float* obs_w, const float* mem_w, const float* obs_b,
                           const float* k_eff, const float* b_vec, const float* prototypes,
                           float beta_tanh, int M, int C_cls, int K_steps, float eta,
                           int damped_potts, int hoover_early_stop, int monotonic_accept,
                           float eps_de, float tau_s, int D, float eps,
                           float* c_out, float* cram_e_out, float* cram_de_out,
                           float* s_star_out, int32_t* steps_used_out,
                           cudaStream_t stream);
int zf_ncm_diffuser_pack_cond(const float* c_raw, const float* c_ema_prev, int ldc,
                              int rows, int D, float* cond_in, cudaStream_t stream);
int zf_ncm_silu_bias_inplace(float* x, const float* bias, int rows, int D, cudaStream_t stream);
int zf_ncm_diffuser_init_seeds(float* c_block, int rows, int K, int H, int D,
                               float noise_scale, cudaStream_t stream);
int zf_ncm_diffuser_prep_x(const float* c_block, const float* pos_emb, const float* cond,
                           const float* time_emb, int rows, int K, int H, int D, float eps,
                           float* x_out, cudaStream_t stream);
int zf_ncm_diffuser_attn(const float* q, const float* k, const float* v, float* ctx,
                         int n_seq, int H, int num_heads, int head_dim, cudaStream_t stream);
int zf_ncm_axpy_inplace(float* dst, const float* src, float alpha, int n_elems, cudaStream_t stream);
int zf_ncm_diffuser_blend(const float* c_raw, const float* c_block, int rows, int K, int H, int D,
                          float gamma_tanh, float eps, float* c_cand_out, cudaStream_t stream);
int zf_ncm_pack_ebm_in(const float* h, int ldh, const float* c_cand, int ldc,
                       const float* step_out, int step_stride,
                       const float* cram_e, const float* cram_de,
                       int rows, int K, int D, int C, float eps,
                       float* ebm_in, int ld_ebm, cudaStream_t stream);
int zf_ncm_select_best_candidate(const float* c_cand, const float* ebm_cand, const float* cram_e_cand,
                                 int rows, int K, int C, float* c_out, float* step_out, int step_stride,
                                 const int32_t* dst_slots, float* slot_c_hat, cudaStream_t stream);
int zf_ncm_pack_p2_ebm_in(const float* c_hat, const float* c_ema_prev, int ldc,
                          const float* step_out, int step_stride,
                          int rows, int C, float* out, int ld_out, cudaStream_t stream);
int zf_ncm_pack_p2_halt_in(const float* c_hat, const float* c_ema_prev, int ldc,
                           const float* step_out, int step_stride,
                           int rows, int C, float* out, int ld_out, cudaStream_t stream);

// ======================================================================================
// zinfer_mm.cu — opt-in native multimodal encoders (--native-mm, off by default)
// ======================================================================================
int zf_mm_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, cudaStream_t stream);
int zf_mm_layernorm_bf16(const float* x, const float* w, const float* b, int rows, int dim, float eps,
                         uint16_t* y_bf16, cudaStream_t stream);
int zf_mm_bias_add(float* x, const float* bias, int rows, int dim, cudaStream_t stream);
int zf_mm_residual_add_bias(float* residual, const float* x, const float* bias, int rows, int dim, cudaStream_t stream);
int zf_mm_gelu_bias_to_bf16(const float* x, const float* bias, int rows, int dim, int approx_tanh,
                            uint16_t* out_bf16, cudaStream_t stream);
int zf_mm_gelu_bias_inplace(float* x, const float* bias, int rows, int dim, cudaStream_t stream);
int zf_mm_vision_pos_embed_add(float* x, const uint16_t* pos_table_bf16, const int32_t* idx4, const float* w4,
                               int N, int D, cudaStream_t stream);
int zf_mm_vision_qkv_rope_split(const float* qkv, const float* qkv_bias, const float* cos_tbl, const float* sin_tbl,
                                int N, int H, int HD, float* q, float* k, float* v, cudaStream_t stream);
int zf_mm_varlen_mha_bidir(const float* q, const float* k, const float* v, const int32_t* seg_bounds,
                           int N, int H, int HD, float scale, float* out, cudaStream_t stream);
int zf_mm_im2col_3x3_s2_bf16(const float* in, int B, int H_in, int W_in, int C_in, int H_out, int W_out,
                             uint16_t* col_bf16, cudaStream_t stream);
int zf_mm_aut_postconv_pack_bf16(const float* nhwc, int B, int F, int T, int C, uint16_t* out_bf16, cudaStream_t stream);
int zf_mm_aut_pos_gather(const float* padded, const float* sin_pos, const int32_t* valid_indices,
                         int n_valid, int max_t, int D, float* out, cudaStream_t stream);
int zf_mm_aut_bridge_downsample(const float* x, const float* ds_norm_w, const uint16_t* dw_w_bf16, float eps,
                                int T, int D, float* normed_pad_scratch, uint16_t* dw_out_bf16,
                                float* skip_out, cudaStream_t stream);
int zf_mm_aut_bridge_gate_add(float* skip, const float* pw_out, const float* ds_gate, int T_out, int D,
                              cudaStream_t stream);

// ======================================================================================
// zinfer_loopres.cu — Superblock LoopRes (Sabi-Noema-1.5 / arXiv:2611.31094) kernels
// ======================================================================================
int zf_loopres_rmsnorm_per_stream(const float* x, const float* scale, float* out, int T, int hc, int D,
                                  float eps, cudaStream_t stream);
int zf_loopres_silu_inplace(float* x, int64_t n, cudaStream_t stream);
int zf_loopres_add_bias_row(float* q, const float* bias, int T, int D_res, cudaStream_t stream);
int zf_loopres_depth_attn(const float* q, const float* const* v_ptrs, const float* const* vn_ptrs,
                          const float* k_loop_g, const float* rel_bias_g, float* out,
                          int T, int K, int H, int d_h, float scale, cudaStream_t stream);
int zf_loopres_gdhc_bridge_f32(float* res, const float* alpha_r, const float* k_hat_r, float beta_r,
                               int T, int hc, int D, cudaStream_t stream);
int zf_loopres_delta_rms_f32(const float* h_pre, const float* h_cur, float* out_delta_rms,
                             int T, int hc, int D, float eps, cudaStream_t stream);
int zf_loopres_depth_gate_sigmoid_f32(const float* logits, float b2, float tau, int hard_gating,
                                      float* g_out, int T, cudaStream_t stream);
int zf_loopres_exit_blend_f32(const float* h_prev_out, const float* h_route, const float* g_depth,
                              const float* tanh_exit_alpha, float* out, int T, int D_res,
                              cudaStream_t stream);
int zf_loopres_add_bias_silu_inplace(float* x, const float* bias, int T, int D, cudaStream_t stream);

// Mission #16: Fused FP32-in / BF16-weight DoRA decode/verify kernels (zero f32->bf16 & zero tiny cuBLAS)
int zf_dora_down_f32_bf16(const float* x, int ldx, const uint16_t* a_bf16,
                          int m, int rank, int in_dim, float* out_f32, cudaStream_t stream);
int zf_dora_up_add_f32_bf16(const float* h_f32, const uint16_t* b_bf16, float scale,
                            int m, int out_dim, int rank, float* y, int ldy, cudaStream_t stream);

// Mission #44 + #45: Single-launch fused down+up multi-branch BF16 DoRA micro-kernel (up to 4 sibling
// branches sharing `x`, zero `dora_tmp_f32` HBM traffic, 4x weight reuse for `m = 2..32`).
#define ZF_DORA_MAX_FUSED_BRANCHES 4
#define ZF_DORA_FUSED_MAX_M 32
typedef struct {
    const uint16_t* a_bf16;
    const uint16_t* b_bf16;
    float* y;
    int ldy;
    int out_dim;
    int rank;
    float scale;
} ZfDoraBranchDesc;
int zf_dora_fused_add_multi_f32_bf16(const float* x, int ldx, int m, int in_dim,
                                     const ZfDoraBranchDesc* branches, int n_branches,
                                     cudaStream_t stream);
// Mission #50 P0: Zero-redundancy two-stage multi-branch BF16 DoRA grouped kernel (1.0x `A` HBM
// reads, L2-resident `tmp_f32`, vectorized `r32` & `r64` with `4x` `B` reuse at `m >= 8`).
int zf_dora_multi_two_stage_f32_bf16(const float* x, int ldx, int m, int in_dim,
                                     const ZfDoraBranchDesc* branches, int n_branches,
                                     float* tmp_f32, int tmp_stride_f32,
                                     cudaStream_t stream);

// Mission #16: CUDA-graph-capturable indirect DFlash-2 SWA, ZE top_p alignment, and SM-tiled FP32 Top-K
int zf_dflash2_swa_attn_bf16_indirect(const float* q_blk, const uint16_t* k_ctx_ring, const uint16_t* v_ctx_ring,
                                      int ring_cap, const int32_t* ring_meta_dev, int sliding_window, int is_causal,
                                      const float* k_blk, const float* v_blk, int blk_len,
                                      int Hq, int Hkv, int dim, float scale, float* out, cudaStream_t stream);
int zf_dflash2_markov_sample_chain_ze_topp(int32_t anchor_id, int gamma, int top_k, int rank,
                                           float inv_temp, float out_mul, float top_p,
                                           uint64_t seed, uint64_t base_pos,
                                           const int32_t* cand_ids_all, const float* unary_logits_all,
                                           const float* h_proj_all, const uint16_t* pred_cb_bf16,
                                           const uint16_t* succ_cb_bf16, int32_t* out_tokens,
                                           float* out_probs, cudaStream_t stream);
int zf_topk_tiled(const float* logits, int ld, int rows, int vocab, int n_tile, int k,
                  int32_t* tile_ids, float* tile_vals, cudaStream_t stream);

// Mission #28: Fused DFlash-2 draft kernels + full-graph indirect ZE Markov sampling
typedef struct {
    int32_t ring_start;
    int32_t ctx_len;
    int32_t anchor_id;
    int32_t _pad0;
    uint64_t base_pos;
    uint64_t seed;
    float inv_temp;
    float top_p;
    int32_t _pad1;
    int32_t _pad2;
} ZfDFlash2StepMeta;

int zf_dflash2_dyn_conv_residual(const float* x, const float* dyn_proj, const float* base_kernel,
                                 int blk_len, int hidden_size, int kernel_size, int group_size,
                                 int phase, float* residual_io, cudaStream_t stream);
int zf_dflash2_split_qkv_rope(const float* qkv, int blk_len, int n_q_heads, int n_kv_heads, int head_dim,
                              const float* q_norm_w, const float* k_norm_w, float eps,
                              const int32_t* positions, int rot_dim, float theta,
                              float* q_out, float* k_out, float* v_out, cudaStream_t stream);
int zf_dflash2_kv_rope_ring_append_bf16(const float* kv, int n_new, int n_kv_heads, int head_dim,
                                        const float* k_norm_w, float eps, const int32_t* positions,
                                        int rot_dim, float theta, int ring_cap, int write_pos,
                                        uint16_t* k_ring, uint16_t* v_ring, cudaStream_t stream);
int zf_dflash2_kv_rope_ring_append_bf16_indirect(const float* kv, int n_new, int n_kv_heads, int head_dim,
                                                 const float* k_norm_w, float eps, const int32_t* append_meta_dev,
                                                 int rot_dim, float theta, int ring_cap,
                                                 uint16_t* k_ring, uint16_t* v_ring, cudaStream_t stream);
int zf_dflash2_silu_mul_split(const float* gate_up, int blk_len, int inter_dim, float* out, cudaStream_t stream);
int zf_dflash2_markov_sample_chain_ze_topp_indirect(const ZfDFlash2StepMeta* step_meta_dev,
                                                    int gamma, int top_k, int rank, float out_mul,
                                                    const int32_t* cand_ids_all, const float* unary_logits_all,
                                                    const float* h_proj_all, const uint16_t* pred_cb_bf16,
                                                    const uint16_t* succ_cb_bf16, int32_t* out_tokens,
                                                    float* out_probs, cudaStream_t stream);

// Mission #30: Fused DFlash-2 NVFP4 kernels, indexed SM-tiled Top-K, and in-graph ZE chain verify
typedef struct {
    uint64_t seed;
    uint64_t base_pos;
    float temperature;
    float top_p;
    float min_p;
    int32_t top_k;
    int32_t draft_tokens[16];
} ZfZeVerifyMeta;

int zf_dflash2_dyn_conv_nvfp4(const float* x, const float* dyn_proj, const float* base_kernel,
                              int blk_len, int hidden_size, int kernel_size, int group_size,
                              int phase, float* out_opt, uint8_t* dst_fp4, uint8_t* dst_sf,
                              cudaStream_t stream);
int zf_dflash2_swa_attn_bf16_indirect_nvfp4(const float* q_blk, const uint16_t* k_ctx_ring,
                                            const uint16_t* v_ctx_ring, int ring_cap,
                                            const int32_t* ring_meta_dev, int sliding_window,
                                            int is_causal, const float* k_blk, const float* v_blk,
                                            int blk_len, int Hq, int Hkv, int dim, float scale,
                                            float* out_opt, uint8_t* dst_fp4, uint8_t* dst_sf,
                                            cudaStream_t stream);
int zf_topk_tiled_indexed(const float* logits, int ld, const int32_t* row_ids, int rows,
                          int vocab, int n_tile, int k, int32_t* tile_ids, float* tile_vals,
                          cudaStream_t stream);
int zf_topk_tiled_scaled(const float* logits, int ld, const int32_t* row_ids, int rows,
                         int vocab, int n_tile, int k,
                         const float* row_scales, const float* col_scales,
                         int32_t* tile_ids, float* tile_vals, cudaStream_t stream);
int zf_tile_topk_merge_ze_verify(const int32_t* tile_ids, const float* tile_vals,
                                 int rows, int n_tiles, int k,
                                 const ZfZeVerifyMeta* meta_dev,
                                 int32_t* out_acc_and_bonus, cudaStream_t stream);

// ---------------- Mission #31: Fused Multi-Layer GDN Replay, Span Copy, NVFP4/FP8 Tile-TopK ----------------
typedef struct {
    float* pool;
    float* prefixes_s0;
    const float* rank1;
} ZfGdnLayerPtrs;

typedef struct {
    uint8_t* dst_base;
    const uint8_t* src_base;
    uint32_t stride;
    uint32_t _pad;
} ZfPrefixCopyDesc;

typedef struct {
    void* dst;
    const void* src;
    uint64_t bytes;
} ZfSpanCopy;

int zf_gdn_replay_prefix128_multilayer(const ZfGdnLayerPtrs* layers, int n_layers,
                                       int slot, int accepted_len, int prefix_count, int Hv,
                                       const int32_t* buf_sel, cudaStream_t stream);
int zf_gdn_replay_ssm_flush128_multilayer(const ZfGdnLayerPtrs* layers, int n_layers,
                                          int slot, int ring_len, int ring_cap, int Hv,
                                          const int32_t* buf_sel, cudaStream_t stream);
int zf_copy_prefix_regions(const ZfPrefixCopyDesc* descs, int n_regions,
                           int slot, int accepted_len, int sd, cudaStream_t stream);
int zf_copy_spans_batch(const ZfSpanCopy* spans, int n_spans, cudaStream_t stream);

int zf_nvfp4_gemv_f32_m1(const float* x, ZfWeight w, float* y, cudaStream_t stream);
int zf_nvfp4_lm_head_tile_topk(const float* x, int ld_x, ZfWeight w, int rows, int vocab,
                               int prefix_cap, int tail_start, int n_tile, int k,
                               int32_t* tile_ids, float* tile_vals, cudaStream_t stream);
int zf_fp8_lm_head_tile_topk(const float* x, int ld_x, ZfWeight w, int rows, int vocab,
                             int n_tile, int k,
                             int32_t* tile_ids, float* tile_vals, cudaStream_t stream);

// ---------------- Mission #33 + #41: Fused MTP Draft Merge+Sample+Remap & In-Graph Stochastic Verify ----------------
#define ZF_MTP_VERIFY_FLAG_OPT_BLOCK 1

typedef struct {
    float temperature;
    float top_p;
    float min_p;
    int32_t top_k;
    int32_t eos_id;
    int32_t draft_k;
    int32_t flags;
    int32_t _pad1;
    float u_acc[16];
    float u_res[16];
} ZfMtpVerifyMeta;

int zf_tile_topk_merge_sample_remap(const int32_t* tile_ids, const float* tile_vals,
                                    int n_tiles, int k, int prefix_cap, int tail_start,
                                    const float* temp_ptr, const float* top_p_ptr,
                                    const float* min_p_ptr, const int32_t* top_k_ptr,
                                    const float* uniform_ptr,
                                    int32_t* out_ids, float* out_probs,
                                    int32_t* out_sampled_tok, cudaStream_t stream);

int zf_tile_topk_merge_mtp_verify(const int32_t* tile_ids, const float* tile_vals,
                                  int rows, int n_tiles, int k,
                                  const int32_t* draft_toks, const int32_t* draft_ids,
                                  const float* draft_probs, int draft_k_stride,
                                  const ZfMtpVerifyMeta* meta_dev,
                                  int32_t* out_acc_and_bonus, cudaStream_t stream);

// ---------------- Mission #40: Fused DFlash-2 Conv+Res+Norm+NVFP4, Merge+Remap, Batched MTP Draft/Verify ----------------
int zf_dflash2_dyn_conv_residual_rmsnorm_nvfp4(
    const float* x, const float* dyn_proj, const float* base_kernel,
    int blk_len, int hidden_size, int kernel_size, int group_size,
    int phase, float* residual_io,
    const float* norm_w, float w_off, float eps, int norm_row_start,
    float* y_opt, int ldy, uint8_t* dst_fp4, uint8_t* dst_sf, cudaStream_t stream);

int zf_tile_topk_merge_final_remap(const int32_t* tile_ids, const float* tile_vals,
                                   int rows, int n_tiles, int k,
                                   int prefix_cap, int tail_start,
                                   int32_t* out_ids, float* out_vals, cudaStream_t stream);

int zf_tile_topk_merge_sample_remap_batch(const int32_t* tile_ids, const float* tile_vals,
                                          int batch, int n_tiles, int k,
                                          int prefix_cap, int tail_start,
                                          const float* temps, const float* top_ps,
                                          const float* min_ps, const int32_t* top_ks,
                                          const float* uniforms,
                                          int32_t* out_ids, float* out_probs, int out_seq_stride,
                                          int32_t* out_step_toks,
                                          int32_t* out_draft_toks_col, int draft_tok_stride,
                                          cudaStream_t stream);

int zf_tile_topk_merge_mtp_verify_batch(const int32_t* tile_ids, const float* tile_vals,
                                        int batch, const int32_t* row_offsets,
                                        int max_rows_per_seq, int n_tiles, int k,
                                        const int32_t* draft_toks, const int32_t* draft_ids,
                                        const float* draft_probs,
                                        int draft_seq_tok_stride, int draft_k_stride,
                                        const ZfMtpVerifyMeta* meta_dev,
                                        int32_t* out_acc_and_bonus, cudaStream_t stream);

// ---------------- Mission #56: LoopRes v2.2 FLM + LoopMemAttn InputMixer + Monotonic Halt ----------------
int zf_loopres_mean_hc_rmsnorm_f32(const float* h, const float* scale, float* out_d,
                                   int T, int hc, int D, float eps, cudaStream_t stream);
int zf_loopres_flm_apply_offset_f32(const float* h_in, const float* delta_branch,
                                    float branch_scale, float* h_out,
                                    int T, int hc, int D, cudaStream_t stream);
int zf_loopres_flm_mix_f32(const float* y_unshifted, const float* y_shifted,
                           const float* gate_logits, float b_gate, float* out,
                           int T, int D_res, cudaStream_t stream);
int zf_loopres_v22_mem_attn_f32(const float* q, const float* k_ring, const float* v_ring,
                                const float* slot_bias, const float* w_out_gate, float b_out_gate,
                                float* ctx_gated, int T, int M, int max_M, int ring_start,
                                int ring_t_stride, int H_m, int Dh, cudaStream_t stream);
int zf_loopres_v22_input_mix_f32(const float* h0, const float* h_curr, const float* delta_d,
                                 float alpha_t, float* out, int T, int hc, int D,
                                 cudaStream_t stream);
int zf_loopres_v22_halt_freeze_f32(const uint8_t* active_mask, const float* h_t,
                                   float* frozen_out, int T, int D_res, cudaStream_t stream);
int zf_loopres_v22_halt_update_mask_f32(const float* logits, float b2, float tau, int update_mask,
                                        uint8_t* active_mask, float* p_halt_out, int T,
                                        cudaStream_t stream);
#ifdef __cplusplus
}
#endif
