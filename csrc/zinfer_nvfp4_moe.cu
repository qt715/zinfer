// Native NVIDIA ModelOpt NVFP4 (FP4 E2M1 + per-16-element FP8 E4M3 block scale + per-tensor/per-half
// FP32 scale2) MoE & dense kernels for zinfer (ZF_Q_NVFP4_G16).
//
// Exact ModelOpt NVFP4 layout (verified empirically against nvidia/Qwen4-35B-A3B-NVFP4):
// - data   : uint8_t[E][n][k/2] (low nibble = even col 2j, high nibble = odd col 2j+1)
// - scales : uint8_t[E][n][k/16] (FP8 E4M3FN, 1 byte per 16-element group along K)
// - scale2 : float* (NULL => 1.0f; plain linear: float[1]; MoE down: float[E]; MoE gate_up: float[E][2]
//            with scale2[2*e+0] for gate rows [0..n/2) and scale2[2*e+1] for up rows [n/2..n))
// - Value  : w[r, c] = e2m1(nibble) * fp8_e4m3(scales[r, c/16]) * scale2
//
// Blackwell (sm_120a) decodes pairs via hardware `cvt.rn.f16x2.e2m1x2` (__nv_cvt_fp4x2_to_halfraw2);
// Ampere/Ada/Hopper (sm_80/86/89/90a) use an IEEE-exact 3-op branchless E2M1 bit decoder with identical
// floating-point values (0 ULP diff).
#include "zinfer_kernels.h"
#include "zinfer_pdl.cuh"

#include <atomic>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if (defined(__has_include) && __has_include(<cuda_fp4.h>)) || (defined(CUDART_VERSION) && (CUDART_VERSION >= 12080))
#include <cuda_fp4.h>
#endif
#include <cuda_fp8.h>
#include <math.h>
#include <stdint.h>

namespace {

static std::atomic<int> g_moe_gateup_r4{0};
static std::atomic<int> g_moe_down_r4{1};
static std::atomic<int> g_moe_hfma2{1};

constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int WARP_SIZE = 32;

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(FULL_MASK, v, d);
    return v;
}

static __device__ __forceinline__ float moe_block_reduce_amax_256(float local_amax, float* sm_amax, int warp, int lane) {
    float v = local_amax;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = fmaxf(v, __shfl_down_sync(FULL_MASK, v, d));
    }
    if (lane == 0) sm_amax[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float b = (lane < 8) ? sm_amax[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            b = fmaxf(b, __shfl_down_sync(FULL_MASK, b, d));
        }
        if (lane == 0) sm_amax[0] = b;
    }
    __syncthreads();
    return sm_amax[0];
}

static __device__ __forceinline__ float decode_e4m3_f32(uint8_t b) {
    return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
}

static __device__ __forceinline__ float2 decode_e4m3x2_f2(uint16_t b2) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(b2, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
}

static __device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

// IEEE round-to-nearest-even FP32 -> E2M1 nibble (exact ModelOpt / sm_120a match across all 5 archs).
static __device__ __forceinline__ uint8_t encode_e2m1_nib_rne(float v) {
    uint32_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint32_t mag;
    if (a <= 0.25f) {
        mag = 0u;
    } else if (a < 0.75f) {
        mag = 1u;
    } else if (a <= 1.25f) {
        mag = 2u;
    } else if (a < 1.75f) {
        mag = 3u;
    } else if (a <= 2.50f) {
        mag = 4u;
    } else if (a < 3.50f) {
        mag = 5u;
    } else if (a <= 5.00f) {
        mag = 6u;
    } else {
        mag = 7u;
    }
    return static_cast<uint8_t>(sign | mag);
}

static __device__ __forceinline__ uint8_t encode_e2m1x2_u8(float v0, float v1) {
    return static_cast<uint8_t>(encode_e2m1_nib_rne(v0) | (encode_e2m1_nib_rne(v1) << 4));
}

// IEEE-exact E2M1 single-nibble decode (portable sm_80/86/89/90a fallback: 3 ALU ops, 0 memory loads).
static __device__ __forceinline__ float decode_e2m1_nib_portable(uint32_t n) {
    uint32_t mag = n & 7u;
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

static __device__ __forceinline__ __half2 decode_e2m1x2_h2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&hr);
#else
    return __floats2half2_rn(
        decode_e2m1_nib_portable(uint32_t(byte) & 0xFu),
        decode_e2m1_nib_portable((uint32_t(byte) >> 4) & 0xFu));
#endif
}

// Decode 2 packed E2M1 nibbles (low nibble -> .x, high nibble -> .y) into float2.
static __device__ __forceinline__ float2 decode_e2m1x2_f2(uint8_t byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(byte, __NV_E2M1);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
#else
    return make_float2(
        decode_e2m1_nib_portable(uint32_t(byte) & 0xFu),
        decode_e2m1_nib_portable((uint32_t(byte) >> 4) & 0xFu));
#endif
}

// Decode 16 packed E2M1 nibbles ONCE into `out[0..15]`, pre-scaled by `gs`.
// Used by grouped MoE kernels (`gateup_k2048_g4`, `down_k512_g8`) so multi-token chunks decode
// each active expert weight group ONCE (72 F2FP instead of 264) while preserving bit-exact
// `w[j] = e2m1 * gs` FP32 accumulation order.
static __device__ __forceinline__ void decode_e2m1_16_scaled(uint2 qw, float gs, float out[16]) {
    const uint32_t w0 = qw.x;
    const uint32_t w1 = qw.y;
    float2 p0 = decode_e2m1x2_f2(uint8_t(w0 & 0xFFu));
    out[0] = p0.x * gs; out[1] = p0.y * gs;
    float2 p1 = decode_e2m1x2_f2(uint8_t((w0 >> 8) & 0xFFu));
    out[2] = p1.x * gs; out[3] = p1.y * gs;
    float2 p2 = decode_e2m1x2_f2(uint8_t((w0 >> 16) & 0xFFu));
    out[4] = p2.x * gs; out[5] = p2.y * gs;
    float2 p3 = decode_e2m1x2_f2(uint8_t((w0 >> 24) & 0xFFu));
    out[6] = p3.x * gs; out[7] = p3.y * gs;

    float2 p4 = decode_e2m1x2_f2(uint8_t(w1 & 0xFFu));
    out[8] = p4.x * gs; out[9] = p4.y * gs;
    float2 p5 = decode_e2m1x2_f2(uint8_t((w1 >> 8) & 0xFFu));
    out[10] = p5.x * gs; out[11] = p5.y * gs;
    float2 p6 = decode_e2m1x2_f2(uint8_t((w1 >> 16) & 0xFFu));
    out[12] = p6.x * gs; out[13] = p6.y * gs;
    float2 p7 = decode_e2m1x2_f2(uint8_t((w1 >> 24) & 0xFFu));
    out[14] = p7.x * gs; out[15] = p7.y * gs;
}

static __device__ __forceinline__ float dot16_decoded_f4(
    const float w[16], float4 a0, float4 a1, float4 a2, float4 a3) {
    float acc = 0.0f;
    acc = fmaf(w[0],  a0.x, acc);
    acc = fmaf(w[1],  a0.y, acc);
    acc = fmaf(w[2],  a0.z, acc);
    acc = fmaf(w[3],  a0.w, acc);
    acc = fmaf(w[4],  a1.x, acc);
    acc = fmaf(w[5],  a1.y, acc);
    acc = fmaf(w[6],  a1.z, acc);
    acc = fmaf(w[7],  a1.w, acc);
    acc = fmaf(w[8],  a2.x, acc);
    acc = fmaf(w[9],  a2.y, acc);
    acc = fmaf(w[10], a2.z, acc);
    acc = fmaf(w[11], a2.w, acc);
    acc = fmaf(w[12], a3.x, acc);
    acc = fmaf(w[13], a3.y, acc);
    acc = fmaf(w[14], a3.z, acc);
    acc = fmaf(w[15], a3.w, acc);
    return acc;
}

// Streaming single-token E2M1x16 dot against pre-loaded `float4 a0..a3` with zero `float[16]`
// register array; factors the shared E4M3 group scale `gs` once per 16-element group.
static __device__ __forceinline__ float dot16_e2m1_f4(
    uint2 qw, float gs, float4 a0, float4 a1, float4 a2, float4 a3) {
    const uint32_t w0 = qw.x;
    const uint32_t w1 = qw.y;
    float acc = 0.0f;
    float2 p0 = decode_e2m1x2_f2(uint8_t(w0 & 0xFFu));
    acc = fmaf(p0.x, a0.x, acc);
    acc = fmaf(p0.y, a0.y, acc);
    float2 p1 = decode_e2m1x2_f2(uint8_t((w0 >> 8) & 0xFFu));
    acc = fmaf(p1.x, a0.z, acc);
    acc = fmaf(p1.y, a0.w, acc);
    float2 p2 = decode_e2m1x2_f2(uint8_t((w0 >> 16) & 0xFFu));
    acc = fmaf(p2.x, a1.x, acc);
    acc = fmaf(p2.y, a1.y, acc);
    float2 p3 = decode_e2m1x2_f2(uint8_t((w0 >> 24) & 0xFFu));
    acc = fmaf(p3.x, a1.z, acc);
    acc = fmaf(p3.y, a1.w, acc);

    float2 p4 = decode_e2m1x2_f2(uint8_t(w1 & 0xFFu));
    acc = fmaf(p4.x, a2.x, acc);
    acc = fmaf(p4.y, a2.y, acc);
    float2 p5 = decode_e2m1x2_f2(uint8_t((w1 >> 8) & 0xFFu));
    acc = fmaf(p5.x, a2.z, acc);
    acc = fmaf(p5.y, a2.w, acc);
    float2 p6 = decode_e2m1x2_f2(uint8_t((w1 >> 16) & 0xFFu));
    acc = fmaf(p6.x, a3.x, acc);
    acc = fmaf(p6.y, a3.y, acc);
    float2 p7 = decode_e2m1x2_f2(uint8_t((w1 >> 24) & 0xFFu));
    acc = fmaf(p7.x, a3.z, acc);
    acc = fmaf(p7.y, a3.w, acc);
    return acc * gs;
}

// Mission #39: 2-wide `__half2` `__hfma2` E2M1x16 dot against max-abs normalized `uint4 hx0, hx1`
// (`|x_norm| <= 1.0`, `|dot16| <= 96.0`, zero FP16 overflow). Cuts 41 scalar FP32 ops -> 19 ops
// (`2.16x` ALU reduction) and halves activation register + smem footprint (`8` vs `16` regs).
static __device__ __forceinline__ float dot16_e2m1_h2(
    uint2 qw, float gs, uint4 hx0, uint4 hx1) {
    const uint32_t w0 = qw.x;
    const uint32_t w1 = qw.y;
    const __half2 x0 = *reinterpret_cast<const __half2*>(&hx0.x);
    const __half2 x1 = *reinterpret_cast<const __half2*>(&hx0.y);
    const __half2 x2 = *reinterpret_cast<const __half2*>(&hx0.z);
    const __half2 x3 = *reinterpret_cast<const __half2*>(&hx0.w);
    const __half2 x4 = *reinterpret_cast<const __half2*>(&hx1.x);
    const __half2 x5 = *reinterpret_cast<const __half2*>(&hx1.y);
    const __half2 x6 = *reinterpret_cast<const __half2*>(&hx1.z);
    const __half2 x7 = *reinterpret_cast<const __half2*>(&hx1.w);
    __half2 acc = __hmul2(decode_e2m1x2_h2(uint8_t(w0 & 0xFFu)), x0);
    acc = __hfma2(decode_e2m1x2_h2(uint8_t((w0 >> 8) & 0xFFu)), x1, acc);
    acc = __hfma2(decode_e2m1x2_h2(uint8_t((w0 >> 16) & 0xFFu)), x2, acc);
    acc = __hfma2(decode_e2m1x2_h2(uint8_t((w0 >> 24) & 0xFFu)), x3, acc);
    acc = __hfma2(decode_e2m1x2_h2(uint8_t(w1 & 0xFFu)), x4, acc);
    acc = __hfma2(decode_e2m1x2_h2(uint8_t((w1 >> 8) & 0xFFu)), x5, acc);
    acc = __hfma2(decode_e2m1x2_h2(uint8_t((w1 >> 16) & 0xFFu)), x6, acc);
    acc = __hfma2(decode_e2m1x2_h2(uint8_t((w1 >> 24) & 0xFFu)), x7, acc);
    const float2 a2 = __half22float2(acc);
    return (a2.x + a2.y) * gs;
}

// ======================================================================================
// Dequantize & Plain Linear
// ======================================================================================

static __global__ void nvfp4_g16_dequant_kernel(ZfWeight w, float* out) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(w.n) * size_t(w.k);
    if (idx >= total) return;
    int r = int(idx / size_t(w.k));
    int c = int(idx % size_t(w.k));
    const uint8_t* qrow = static_cast<const uint8_t*>(w.data) + size_t(r) * size_t(w.k / 2);
    const uint8_t* srow = static_cast<const uint8_t*>(w.scales) + size_t(r) * size_t(w.k / 16);
    uint8_t byte = qrow[c >> 1];
    uint32_t nib = (c & 1) ? ((uint32_t(byte) >> 4) & 0xFu) : (uint32_t(byte) & 0xFu);
    float v = decode_e2m1_nib_portable(nib);
    float gs = decode_e4m3_f32(srow[c >> 4]);
    float s2 = w.scale2 ? w.scale2[0] : 1.0f;
    out[idx] = v * gs * s2;
}

// 8 warps/block (256 threads), 1 warp per output row.
static __global__ void nvfp4_g16_linear_kernel(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, bool accumulate) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = int(blockIdx.x) * 8 + warp;
    if (row >= w.n) return;
    const int ng = w.k >> 4;
    const uint2* qrow = reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(w.data) + size_t(row) * size_t(w.k >> 1));
    const uint8_t* srow = static_cast<const uint8_t*>(w.scales) + size_t(row) * size_t(ng);
    const float s2 = w.scale2 ? w.scale2[0] : 1.0f;

    for (int r = 0; r < m; ++r) {
        const float* xr = x + size_t(r) * size_t(ldx);
        float acc = 0.0f;
        for (int g = lane; g < ng; g += WARP_SIZE) {
            const float4* x4 = reinterpret_cast<const float4*>(xr + g * 16);
            acc += dot16_e2m1_f4(qrow[g], decode_e4m3_f32(srow[g]), x4[0], x4[1], x4[2], x4[3]);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            float out_val = acc * s2;
            float* dst = y + size_t(r) * size_t(ldy) + row;
            *dst = accumulate ? (*dst + out_val) : out_val;
        }
    }
}

// ======================================================================================
// Fast Grouped MoE Kernels (RTX 5090 / Blackwell + Portable)
// ======================================================================================

// Fast GateUp+SiLU for K=2048 (128 groups of 16):
// - 8 warps/block = 8 output rows/block (`tiles = ceil(width / 8)`).
// - Stages up to 4 tokens per active expert into smem (`4 * 2048 * 4 = 32 KB`, which caps SM
//   occupancy at 2 CTAs/SM regardless of register count <= 128).
// - Decodes each 16-element gate/up weight group ONCE per pass outside the `gi` loop (72 F2FP
//   total instead of 264) and reuses `sx[gi]` across both `gate` and `up`.
static __global__ void __launch_bounds__(256, 2) nvfp4_g16_moe_gateup_k2048_g4(
    const float* x, int ldx, int top_k, ZfExpertWeight stack,
    const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
    const int32_t* u_pairs, const int32_t* u_num,
    float* y, int width, int tiles) {
    const int u = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    zf_pdl_wait();
    if (u >= *u_num) {
        zf_pdl_trigger();
        return;
    }
    const int expert = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = tile * 8 + warp;
    const bool valid_row = row < width;

    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const int safe_row = valid_row ? row : 0;
    const uint2* gq = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(safe_row)) * 1024u);
    const uint2* uq = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(safe_row + width)) * 1024u);
    const uint8_t* gs_ptr = s_base + (exp_row_base + size_t(safe_row)) * 128u;
    const uint8_t* us_ptr = s_base + (exp_row_base + size_t(safe_row + width)) * 128u;

    const float s2_g = stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f;
    const float s2_u = stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f;

    __shared__ __align__(16) float sx[4][2048];
    __shared__ int spair[4];

    for (int base = 0; base < cnt; base += 4) {
        const int gcnt = (cnt - base < 4) ? (cnt - base) : 4;
        if (threadIdx.x < gcnt) spair[threadIdx.x] = u_pairs[off + base + threadIdx.x];
        __syncthreads();

        // Coalesced float4 staging of gcnt * 2048 floats (512 float4 per token across 256 threads).
        for (int gi = 0; gi < gcnt; ++gi) {
            const int tok = spair[gi] / top_k;
            const float4* src4 = reinterpret_cast<const float4*>(x + size_t(tok) * size_t(ldx));
            float4* dst4 = reinterpret_cast<float4*>(sx[gi]);
            #pragma unroll
            for (int c4 = int(threadIdx.x); c4 < 512; c4 += 256) {
                dst4[c4] = src4[c4];
            }
        }
        __syncthreads();

        if (valid_row) {
            if (gcnt == 1) {
                float ag = 0.0f, au = 0.0f;
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int grp = pass * 32 + lane;
                    const float4* x4 = reinterpret_cast<const float4*>(&sx[0][grp * 16]);
                    const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
                    ag += dot16_e2m1_f4(gq[grp], decode_e4m3_f32(gs_ptr[grp]), a0, a1, a2, a3);
                    au += dot16_e2m1_f4(uq[grp], decode_e4m3_f32(us_ptr[grp]), a0, a1, a2, a3);
                }
                ag = warp_reduce_sum(ag) * s2_g;
                au = warp_reduce_sum(au) * s2_u;
                if (lane == 0) {
                    y[size_t(spair[0]) * size_t(width) + row] = silu_f32(ag) * au;
                }
            } else {
                float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int grp = pass * 32 + lane;
                    float gw[16], uw[16];
                    decode_e2m1_16_scaled(gq[grp], decode_e4m3_f32(gs_ptr[grp]), gw);
                    decode_e2m1_16_scaled(uq[grp], decode_e4m3_f32(us_ptr[grp]), uw);

                    const int col0 = grp * 16;
                    #pragma unroll
                    for (int gi = 0; gi < 4; ++gi) {
                        if (gi < gcnt) {
                            const float4* x4 = reinterpret_cast<const float4*>(&sx[gi][col0]);
                            const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
                            acc_g[gi] += dot16_decoded_f4(gw, a0, a1, a2, a3);
                            acc_u[gi] += dot16_decoded_f4(uw, a0, a1, a2, a3);
                        }
                    }
                }

                for (int gi = 0; gi < gcnt; ++gi) {
                    float gv = warp_reduce_sum(acc_g[gi]) * s2_g;
                    float uv = warp_reduce_sum(acc_u[gi]) * s2_u;
                    if (lane == 0) {
                        y[size_t(spair[gi]) * size_t(width) + row] = silu_f32(gv) * uv;
                    }
                }
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// Mission #37: Zero-spill streaming 2-token E2M1 dot product (decodes each weight nibble ONCE
// across both tokens in 4-element chunks -> <= 12 live regs vs 48 regs for gw[16]+uw[16],
// eliminating the 64 B stack frame / 76 B spill stores / 104 B spill loads at 4 CTAs/SM).
static __device__ __forceinline__ void dot16_e2m1_2tok_f4(
    uint2 qw, float gs, const float4* __restrict__ x0, const float4* __restrict__ x1,
    float& acc0, float& acc1) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    const uint32_t w0 = qw.x;
    const uint32_t w1 = qw.y;
    {
        const float2 p0 = decode_e2m1x2_f2(uint8_t(w0 & 0xFFu));
        const float2 p1 = decode_e2m1x2_f2(uint8_t((w0 >> 8) & 0xFFu));
        const float4 a = x0[0];
        const float4 b = x1[0];
        s0 = fmaf(p0.x, a.x, fmaf(p0.y, a.y, fmaf(p1.x, a.z, fmaf(p1.y, a.w, s0))));
        s1 = fmaf(p0.x, b.x, fmaf(p0.y, b.y, fmaf(p1.x, b.z, fmaf(p1.y, b.w, s1))));
    }
    {
        const float2 p2 = decode_e2m1x2_f2(uint8_t((w0 >> 16) & 0xFFu));
        const float2 p3 = decode_e2m1x2_f2(uint8_t((w0 >> 24) & 0xFFu));
        const float4 a = x0[1];
        const float4 b = x1[1];
        s0 = fmaf(p2.x, a.x, fmaf(p2.y, a.y, fmaf(p3.x, a.z, fmaf(p3.y, a.w, s0))));
        s1 = fmaf(p2.x, b.x, fmaf(p2.y, b.y, fmaf(p3.x, b.z, fmaf(p3.y, b.w, s1))));
    }
    {
        const float2 p4 = decode_e2m1x2_f2(uint8_t(w1 & 0xFFu));
        const float2 p5 = decode_e2m1x2_f2(uint8_t((w1 >> 8) & 0xFFu));
        const float4 a = x0[2];
        const float4 b = x1[2];
        s0 = fmaf(p4.x, a.x, fmaf(p4.y, a.y, fmaf(p5.x, a.z, fmaf(p5.y, a.w, s0))));
        s1 = fmaf(p4.x, b.x, fmaf(p4.y, b.y, fmaf(p5.x, b.z, fmaf(p5.y, b.w, s1))));
    }
    {
        const float2 p6 = decode_e2m1x2_f2(uint8_t((w1 >> 16) & 0xFFu));
        const float2 p7 = decode_e2m1x2_f2(uint8_t((w1 >> 24) & 0xFFu));
        const float4 a = x0[3];
        const float4 b = x1[3];
        s0 = fmaf(p6.x, a.x, fmaf(p6.y, a.y, fmaf(p7.x, a.z, fmaf(p7.y, a.w, s0))));
        s1 = fmaf(p6.x, b.x, fmaf(p6.y, b.y, fmaf(p7.x, b.z, fmaf(p7.y, b.w, s1))));
    }
    acc0 = fmaf(s0, gs, acc0);
    acc1 = fmaf(s1, gs, acc1);
}

// Mission #28 + #37: Zero-spill 4-CTA/SM grouped GateUp+SiLU for small speculative verify batches
// (`T = 5..12`). Stages up to 2 tokens per active expert into 16 KB smem (vs 32 KB in `g4`),
// loads 2 adjacent groups via coalesced `uint4` (`LDG.E.128`) + `decode_e4m3x2_f2`, and streams
// 2-token E2M1 decode with 0 B stack / 0 B spills at 4 CTAs/SM.
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_gateup_k2048_g2(
    const float* x, int ldx, int top_k, ZfExpertWeight stack,
    const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
    const int32_t* u_pairs, const int32_t* u_num,
    float* y, int width, int tiles) {
    const int u = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    zf_pdl_wait();
    if (u >= *u_num) {
        zf_pdl_trigger();
        return;
    }
    const int expert = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = tile * 8 + warp;
    const bool valid_row = row < width;

    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const int safe_row = valid_row ? row : 0;
    const uint4* gq4 = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(safe_row)) * 1024u);
    const uint4* uq4 = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(safe_row + width)) * 1024u);
    const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(safe_row)) * 128u);
    const uint16_t* us2 = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(safe_row + width)) * 128u);

    const float s2_g = stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f;
    const float s2_u = stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f;

    __shared__ __align__(16) float sx[2][2048];
    __shared__ int spair[2];

    for (int base = 0; base < cnt; base += 2) {
        const int gcnt = (cnt - base < 2) ? (cnt - base) : 2;
        if (threadIdx.x < gcnt) spair[threadIdx.x] = u_pairs[off + base + threadIdx.x];
        __syncthreads();

        for (int gi = 0; gi < gcnt; ++gi) {
            const int tok = spair[gi] / top_k;
            const float4* src4 = reinterpret_cast<const float4*>(x + size_t(tok) * size_t(ldx));
            float4* dst4 = reinterpret_cast<float4*>(sx[gi]);
            #pragma unroll
            for (int c4 = int(threadIdx.x); c4 < 512; c4 += 256) {
                dst4[c4] = src4[c4];
            }
        }
        __syncthreads();

        if (valid_row) {
            if (gcnt == 1) {
                float ag = 0.0f, au = 0.0f;
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int gp = pass * 32 + lane;
                    const uint4 gq = gq4[gp];
                    const uint4 uq = uq4[gp];
                    const float2 gsf = decode_e4m3x2_f2(gs2[gp]);
                    const float2 usf = decode_e4m3x2_f2(us2[gp]);
                    const float4* x4 = reinterpret_cast<const float4*>(&sx[0][gp * 32]);
                    {
                        const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
                        ag += dot16_e2m1_f4(make_uint2(gq.x, gq.y), gsf.x, a0, a1, a2, a3);
                        au += dot16_e2m1_f4(make_uint2(uq.x, uq.y), usf.x, a0, a1, a2, a3);
                    }
                    {
                        const float4 a0 = x4[4], a1 = x4[5], a2 = x4[6], a3 = x4[7];
                        ag += dot16_e2m1_f4(make_uint2(gq.z, gq.w), gsf.y, a0, a1, a2, a3);
                        au += dot16_e2m1_f4(make_uint2(uq.z, uq.w), usf.y, a0, a1, a2, a3);
                    }
                }
                ag = warp_reduce_sum(ag) * s2_g;
                au = warp_reduce_sum(au) * s2_u;
                if (lane == 0) {
                    y[size_t(spair[0]) * size_t(width) + row] = silu_f32(ag) * au;
                }
            } else {
                float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int gp = pass * 32 + lane;
                    const uint4 gq = gq4[gp];
                    const uint4 uq = uq4[gp];
                    const float2 gsf = decode_e4m3x2_f2(gs2[gp]);
                    const float2 usf = decode_e4m3x2_f2(us2[gp]);
                    const float4* x0 = reinterpret_cast<const float4*>(&sx[0][gp * 32]);
                    const float4* x1 = reinterpret_cast<const float4*>(&sx[1][gp * 32]);
                    dot16_e2m1_2tok_f4(make_uint2(gq.x, gq.y), gsf.x, x0, x1, ag0, ag1);
                    dot16_e2m1_2tok_f4(make_uint2(uq.x, uq.y), usf.x, x0, x1, au0, au1);
                    dot16_e2m1_2tok_f4(make_uint2(gq.z, gq.w), gsf.y, x0 + 4, x1 + 4, ag0, ag1);
                    dot16_e2m1_2tok_f4(make_uint2(uq.z, uq.w), usf.y, x0 + 4, x1 + 4, au0, au1);
                }
                ag0 = warp_reduce_sum(ag0) * s2_g;
                au0 = warp_reduce_sum(au0) * s2_u;
                ag1 = warp_reduce_sum(ag1) * s2_g;
                au1 = warp_reduce_sum(au1) * s2_u;
                if (lane == 0) {
                    y[size_t(spair[0]) * size_t(width) + row] = silu_f32(ag0) * au0;
                    y[size_t(spair[1]) * size_t(width) + row] = silu_f32(ag1) * au1;
                }
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}
// Fast Down projection for K=512 (32 groups of 16 = EXACTLY 1 group per warp lane!):
// - 8 warps/block, 2 rows per warp = 16 output rows/block (`tiles = ceil(width / 16)`).
// - Stages up to 8 tokens into smem (`8 * 512 * 4 = 16 KB`).
// - Decodes `w0[16]` / `w1[16]` ONCE per active expert before the token loop (zero F2FP inside
//   the `gi` loop, still fits 3 CTAs/SM at <= 74 regs/thread) and reuses `sx[gi]` across both rows.
static __global__ void __launch_bounds__(256, 3) nvfp4_g16_moe_down_k512_g8(
    const float* x, ZfExpertWeight stack,
    const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
    const int32_t* u_pairs, const int32_t* u_num,
    float* y, int width, int tiles) {
    const int u = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    zf_pdl_wait();
    if (u >= *u_num) {
        zf_pdl_trigger();
        return;
    }
    const int expert = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = tile * 16 + warp * 2;
    const int row1 = row0 + 1;
    const bool valid0 = row0 < width;
    const bool valid1 = row1 < width;

    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const float s2 = stack.scale2 ? stack.scale2[expert] : 1.0f;

    float w0[16], w1[16];
    if (valid0) {
        const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row0)) * 256u);
        const uint8_t* s0 = s_base + (exp_row_base + size_t(row0)) * 32u;
        decode_e2m1_16_scaled(q0[lane], decode_e4m3_f32(s0[lane]), w0);
    }
    if (valid1) {
        const uint2* q1 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row1)) * 256u);
        const uint8_t* s1 = s_base + (exp_row_base + size_t(row1)) * 32u;
        decode_e2m1_16_scaled(q1[lane], decode_e4m3_f32(s1[lane]), w1);
    }

    __shared__ __align__(16) float sx[8][512];
    __shared__ int spair[8];

    const int col0 = lane * 16;
    for (int base = 0; base < cnt; base += 8) {
        const int gcnt = (cnt - base < 8) ? (cnt - base) : 8;
        if (threadIdx.x < gcnt) spair[threadIdx.x] = u_pairs[off + base + threadIdx.x];
        __syncthreads();

        // Stage gcnt * 512 floats (128 float4 per token).
        const int total_f4 = gcnt * 128;
        for (int idx4 = int(threadIdx.x); idx4 < total_f4; idx4 += 256) {
            const int gi = idx4 >> 7;
            const int c4 = idx4 & 127;
            reinterpret_cast<float4*>(sx[gi])[c4] =
                reinterpret_cast<const float4*>(x + size_t(spair[gi]) * 512u)[c4];
        }
        __syncthreads();

        for (int gi = 0; gi < gcnt; ++gi) {
            const float4* x4 = reinterpret_cast<const float4*>(&sx[gi][col0]);
            const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
            const size_t dst_base = size_t(spair[gi]) * size_t(width);
            if (valid0) {
                float v0 = warp_reduce_sum(dot16_decoded_f4(w0, a0, a1, a2, a3)) * s2;
                if (lane == 0) y[dst_base + row0] = v0;
            }
            if (valid1) {
                float v1 = warp_reduce_sum(dot16_decoded_f4(w1, a0, a1, a2, a3)) * s2;
                if (lane == 0) y[dst_base + row1] = v1;
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// ======================================================================================
// Fast PDL-Enabled Ungrouped MoE Kernels (T=1..15 decode & speculative verify roofline)
// ======================================================================================

// Fast ungrouped GateUp+SiLU for K=2048:
// - Stages `x[tok]` ONCE into 8 KB smem BEFORE `zf_pdl_wait()` (overlapping activation staging
//   with `router_top8`, safe because `x = s.mixed` precedes the non-PDL router GEMM).
// - Reuses `a0..a3` across both `gate` and `up` with exact `e2m1 * gs` parity, and synchronizes
//   all warps (`__syncthreads()`) before `zf_pdl_trigger()` so `down_k512_ungrouped` never races.
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_gateup_k2048_ungrouped(
    const float* x, int ldx, const int32_t* topk_idx, int top_k, ZfExpertWeight stack,
    float* y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int tok = pair / top_k;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = tile * 8 + warp;
    const bool valid_row = row < width;

    __shared__ __align__(16) float sx[2048];
    const float4* src4 = reinterpret_cast<const float4*>(x + size_t(tok) * size_t(ldx));
    float4* dst4 = reinterpret_cast<float4*>(sx);
    #pragma unroll
    for (int c4 = int(threadIdx.x); c4 < 512; c4 += 256) {
        dst4[c4] = src4[c4];
    }
    __syncthreads();
    zf_pdl_wait();
    const int expert = topk_idx[pair];

    if (valid_row) {
        const size_t exp_row_base = size_t(expert) * size_t(stack.n);
        const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
        const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
        const uint2* gq = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row)) * 1024u);
        const uint2* uq = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row + width)) * 1024u);
        const uint8_t* gs_ptr = s_base + (exp_row_base + size_t(row)) * 128u;
        const uint8_t* us_ptr = s_base + (exp_row_base + size_t(row + width)) * 128u;
        const float s2_g = stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f;
        const float s2_u = stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f;

        float ag = 0.0f, au = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int grp = pass * 32 + lane;
            const float4* x4 = reinterpret_cast<const float4*>(&sx[grp * 16]);
            const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
            ag += dot16_e2m1_f4(gq[grp], decode_e4m3_f32(gs_ptr[grp]), a0, a1, a2, a3);
            au += dot16_e2m1_f4(uq[grp], decode_e4m3_f32(us_ptr[grp]), a0, a1, a2, a3);
        }
        ag = warp_reduce_sum(ag) * s2_g;
        au = warp_reduce_sum(au) * s2_u;
        if (lane == 0) {
            y[size_t(pair) * size_t(width) + row] = silu_f32(ag) * au;
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Mission #34: Pair-major, 2-pass coalesced `uint4` (`LDG.E.128`) + `uint16_t` (`decode_e4m3x2_f2`)
// 2-output-rows-per-warp (16 rows/CTA = 32 tiles) ungrouped GateUp+SiLU for K=2048 at T >= 6
// (`T=6 -> 1,536 CTAs`, `T=8 -> 2,048 CTAs = 3.01 waves`). Halves weight/scale LDG instructions and
// loop trips vs M33's 4-pass `uint2` + `uint8_t` path while staying <= 64 regs (0 spills, 4 CTAs/SM).
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_gateup_k2048_ungrouped_r2(
    const float* x, int ldx, const int32_t* topk_idx, int top_k, ZfExpertWeight stack,
    float* y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int tok = pair / top_k;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = tile * 16 + warp * 2;
    const int row1 = row0 + 1;
    const bool valid0 = row0 < width;
    const bool valid1 = row1 < width;

    __shared__ __align__(16) float sx[2048];
    const float4* src4 = reinterpret_cast<const float4*>(x + size_t(tok) * size_t(ldx));
    float4* dst4 = reinterpret_cast<float4*>(sx);
    #pragma unroll
    for (int c4 = int(threadIdx.x); c4 < 512; c4 += 256) {
        dst4[c4] = src4[c4];
    }
    __syncthreads();
    zf_pdl_wait();
    const int expert = topk_idx[pair];

    if (valid0) {
        const size_t exp_row_base = size_t(expert) * size_t(stack.n);
        const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
        const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
        const uint4* gq0 = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(row0)) * 1024u);
        const uint4* uq0 = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(row0 + width)) * 1024u);
        const uint16_t* gs0 = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(row0)) * 128u);
        const uint16_t* us0 = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(row0 + width)) * 128u);
        const float s2_g = stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f;
        const float s2_u = stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f;

        float ag0 = 0.0f, au0 = 0.0f;
        float ag1 = 0.0f, au1 = 0.0f;
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int p = pass * 32 + lane;
            const float4* x4 = reinterpret_cast<const float4*>(&sx[p * 32]);
            const uint4 wg0 = gq0[p];
            const uint16_t sg0 = gs0[p];
            const uint4 wu0 = uq0[p];
            const uint16_t su0 = us0[p];
            uint4 wg1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sg1 = 0u;
            uint4 wu1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t su1 = 0u;
            if (valid1) {
                wg1 = gq0[p + 64];
                sg1 = gs0[p + 64];
                wu1 = uq0[p + 64];
                su1 = us0[p + 64];
            }
            {
                const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
                ag0 += dot16_e2m1_f4(make_uint2(wg0.x, wg0.y), decode_e4m3_f32(uint8_t(sg0 & 0xFFu)), a0, a1, a2, a3);
                au0 += dot16_e2m1_f4(make_uint2(wu0.x, wu0.y), decode_e4m3_f32(uint8_t(su0 & 0xFFu)), a0, a1, a2, a3);
                if (valid1) {
                    ag1 += dot16_e2m1_f4(make_uint2(wg1.x, wg1.y), decode_e4m3_f32(uint8_t(sg1 & 0xFFu)), a0, a1, a2, a3);
                    au1 += dot16_e2m1_f4(make_uint2(wu1.x, wu1.y), decode_e4m3_f32(uint8_t(su1 & 0xFFu)), a0, a1, a2, a3);
                }
            }
            {
                const float4 b0 = x4[4], b1 = x4[5], b2 = x4[6], b3 = x4[7];
                ag0 += dot16_e2m1_f4(make_uint2(wg0.z, wg0.w), decode_e4m3_f32(uint8_t(sg0 >> 8)), b0, b1, b2, b3);
                au0 += dot16_e2m1_f4(make_uint2(wu0.z, wu0.w), decode_e4m3_f32(uint8_t(su0 >> 8)), b0, b1, b2, b3);
                if (valid1) {
                    ag1 += dot16_e2m1_f4(make_uint2(wg1.z, wg1.w), decode_e4m3_f32(uint8_t(sg1 >> 8)), b0, b1, b2, b3);
                    au1 += dot16_e2m1_f4(make_uint2(wu1.z, wu1.w), decode_e4m3_f32(uint8_t(su1 >> 8)), b0, b1, b2, b3);
                }
            }
        }
        ag0 = warp_reduce_sum(ag0) * s2_g;
        au0 = warp_reduce_sum(au0) * s2_u;
        if (lane == 0) {
            y[size_t(pair) * size_t(width) + row0] = silu_f32(ag0) * au0;
        }
        if (valid1) {
            ag1 = warp_reduce_sum(ag1) * s2_g;
            au1 = warp_reduce_sum(au1) * s2_u;
            if (lane == 0) {
                y[size_t(pair) * size_t(width) + row1] = silu_f32(ag1) * au1;
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Mission #34: Pair-major 2-pass `uint4` (`LDG.E.128`) + `uint16_t` 4-output-rows-per-warp
// (32 rows/CTA = 16 tiles) ungrouped GateUp+SiLU strictly for `T = 2..5` (`256..640 CTAs <= 680`
// = 1 single full wave on 170 SMs). Halves weight/scale LDGs vs M33's `uint2`/`uint8_t` while
// staying <= 64 regs (0 spills, 4 CTAs/SM). `T == 1` stays 100% untouched on `gateup_k2048_ungrouped`.
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_gateup_k2048_ungrouped_r4(
    const float* x, int ldx, const int32_t* topk_idx, int top_k, ZfExpertWeight stack,
    float* y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int tok = pair / top_k;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = tile * 32 + warp * 4;

    __shared__ __align__(16) float sx[2048];
    const float4* src4 = reinterpret_cast<const float4*>(x + size_t(tok) * size_t(ldx));
    float4* dst4 = reinterpret_cast<float4*>(sx);
    #pragma unroll
    for (int c4 = int(threadIdx.x); c4 < 512; c4 += 256) {
        dst4[c4] = src4[c4];
    }
    __syncthreads();
    zf_pdl_wait();
    const int expert = topk_idx[pair];

    if (row_base < width) {
        const size_t exp_row_base = size_t(expert) * size_t(stack.n);
        const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
        const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
        const float s2_g = stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f;
        const float s2_u = stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f;

        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const int row = row_base + r;
            if (row >= width) break;
            const uint4* gq = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(row)) * 1024u);
            const uint4* uq = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(row + width)) * 1024u);
            const uint16_t* gs = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(row)) * 128u);
            const uint16_t* us = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(row + width)) * 128u);

            float ag = 0.0f, au = 0.0f;
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int p = pass * 32 + lane;
                const float4* x4 = reinterpret_cast<const float4*>(&sx[p * 32]);
                const uint4 wg = gq[p];
                const uint16_t sg = gs[p];
                const uint4 wu = uq[p];
                const uint16_t su = us[p];
                const float2 fsg = decode_e4m3x2_f2(sg);
                const float2 fsu = decode_e4m3x2_f2(su);
                {
                    const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
                    ag += dot16_e2m1_f4(make_uint2(wg.x, wg.y), fsg.x, a0, a1, a2, a3);
                    au += dot16_e2m1_f4(make_uint2(wu.x, wu.y), fsu.x, a0, a1, a2, a3);
                }
                {
                    const float4 b0 = x4[4], b1 = x4[5], b2 = x4[6], b3 = x4[7];
                    ag += dot16_e2m1_f4(make_uint2(wg.z, wg.w), fsg.y, b0, b1, b2, b3);
                    au += dot16_e2m1_f4(make_uint2(wu.z, wu.w), fsu.y, b0, b1, b2, b3);
                }
            }
            ag = warp_reduce_sum(ag) * s2_g;
            au = warp_reduce_sum(au) * s2_u;
            if (lane == 0) {
                y[size_t(pair) * size_t(width) + row] = silu_f32(ag) * au;
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Fast ungrouped Down projection for K=512: 2 output rows per warp (halving CTA grid), stages
// `act[pair]` ONCE into 2 KB smem shared across all 16 rows, reuses `a0..a3` across `row0`/`row1`,
// and synchronizes all warps (`__syncthreads()`) before `zf_pdl_trigger()`.
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_down_k512_ungrouped(
    const float* x, const int32_t* topk_idx, ZfExpertWeight stack,
    float* y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = tile * 16 + warp * 2;
    const int row1 = row0 + 1;
    const bool valid0 = row0 < width;
    const bool valid1 = row1 < width;

    __shared__ __align__(16) float sx[512];
    zf_pdl_wait();
    const int expert = topk_idx[pair];
    if (threadIdx.x < 128) {
        reinterpret_cast<float4*>(sx)[threadIdx.x] =
            reinterpret_cast<const float4*>(x + size_t(pair) * 512u)[threadIdx.x];
    }
    __syncthreads();

    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const float s2 = stack.scale2 ? stack.scale2[expert] : 1.0f;
    const float4* x4 = reinterpret_cast<const float4*>(&sx[lane * 16]);
    const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
    const size_t dst_base = size_t(pair) * size_t(width);

    if (valid0) {
        const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row0)) * 256u);
        const uint8_t* s0 = s_base + (exp_row_base + size_t(row0)) * 32u;
        float v0 = warp_reduce_sum(dot16_e2m1_f4(q0[lane], decode_e4m3_f32(s0[lane]), a0, a1, a2, a3)) * s2;
        if (lane == 0) y[dst_base + row0] = v0;
    }
    if (valid1) {
        const uint2* q1 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row1)) * 256u);
        const uint8_t* s1 = s_base + (exp_row_base + size_t(row1)) * 32u;
        float v1 = warp_reduce_sum(dot16_e2m1_f4(q1[lane], decode_e4m3_f32(s1[lane]), a0, a1, a2, a3)) * s2;
        if (lane == 0) y[dst_base + row1] = v1;
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Mission #30 / #33: Pair-major high-throughput T=2..3 ungrouped Down projection for K=512
// (4 output rows/warp = 32 rows/CTA, 2x the T=1 2-rows/warp baseline).
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_down_k512_ungrouped_r2(
    const float* x, const int32_t* topk_idx, ZfExpertWeight stack,
    float* y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = tile * 32 + warp * 4;
    const int row1 = row0 + 1;
    const int row2 = row0 + 2;
    const int row3 = row0 + 3;
    const bool valid0 = row0 < width;
    const bool valid1 = row1 < width;
    const bool valid2 = row2 < width;
    const bool valid3 = row3 < width;

    __shared__ __align__(16) float sx[512];
    zf_pdl_wait();
    const int expert = topk_idx[pair];
    if (threadIdx.x < 128) {
        reinterpret_cast<float4*>(sx)[threadIdx.x] =
            reinterpret_cast<const float4*>(x + size_t(pair) * 512u)[threadIdx.x];
    }
    __syncthreads();

    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const float s2 = stack.scale2 ? stack.scale2[expert] : 1.0f;
    const float4* x4 = reinterpret_cast<const float4*>(&sx[lane * 16]);
    const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
    const size_t dst_base = size_t(pair) * size_t(width);

    // Pairwise prefetch of 2 rows at a time keeps register pressure well under 64 regs (0 spills, 4 CTAs/SM).
    if (valid0) {
        const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row0)) * 256u);
        const uint8_t* s0 = s_base + (exp_row_base + size_t(row0)) * 32u;
        const uint2 w0 = q0[lane];
        const uint8_t sc0 = s0[lane];
        uint2 w1 = make_uint2(0u, 0u);
        uint8_t sc1 = 0u;
        if (valid1) {
            const uint2* q1 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row1)) * 256u);
            const uint8_t* s1 = s_base + (exp_row_base + size_t(row1)) * 32u;
            w1 = q1[lane];
            sc1 = s1[lane];
        }
        float v0 = warp_reduce_sum(dot16_e2m1_f4(w0, decode_e4m3_f32(sc0), a0, a1, a2, a3)) * s2;
        if (lane == 0) y[dst_base + row0] = v0;
        if (valid1) {
            float v1 = warp_reduce_sum(dot16_e2m1_f4(w1, decode_e4m3_f32(sc1), a0, a1, a2, a3)) * s2;
            if (lane == 0) y[dst_base + row1] = v1;
        }
    }
    if (valid2) {
        const uint2* q2 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row2)) * 256u);
        const uint8_t* s2p = s_base + (exp_row_base + size_t(row2)) * 32u;
        const uint2 w2 = q2[lane];
        const uint8_t sc2 = s2p[lane];
        uint2 w3 = make_uint2(0u, 0u);
        uint8_t sc3 = 0u;
        if (valid3) {
            const uint2* q3 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row3)) * 256u);
            const uint8_t* s3p = s_base + (exp_row_base + size_t(row3)) * 32u;
            w3 = q3[lane];
            sc3 = s3p[lane];
        }
        float v2 = warp_reduce_sum(dot16_e2m1_f4(w2, decode_e4m3_f32(sc2), a0, a1, a2, a3)) * s2;
        if (lane == 0) y[dst_base + row2] = v2;
        if (valid3) {
            float v3 = warp_reduce_sum(dot16_e2m1_f4(w3, decode_e4m3_f32(sc3), a0, a1, a2, a3)) * s2;
            if (lane == 0) y[dst_base + row3] = v3;
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Mission #34 / #36: Pair-major 8-output-rows-per-warp (64 rows/CTA = 32 tiles) ungrouped Down projection
// for K=512 at T >= 4. Restores M34's proven `__launch_bounds__(256, 4)` (44 regs, 0 spills) which
// beat M33 at T=8 without M35's tighter `(256, 5)` register-scheduling bottleneck. `T == 1` stays untouched.
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_down_k512_ungrouped_r4(
    const float* x, const int32_t* topk_idx, ZfExpertWeight stack,
    float* y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_base = tile * 64 + warp * 8;

    __shared__ __align__(16) float sx[512];
    zf_pdl_wait();
    const int expert = topk_idx[pair];
    if (threadIdx.x < 128) {
        reinterpret_cast<float4*>(sx)[threadIdx.x] =
            reinterpret_cast<const float4*>(x + size_t(pair) * 512u)[threadIdx.x];
    }
    __syncthreads();

    if (row_base < width) {
        const size_t exp_row_base = size_t(expert) * size_t(stack.n);
        const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
        const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
        const float s2 = stack.scale2 ? stack.scale2[expert] : 1.0f;
        const float4* x4 = reinterpret_cast<const float4*>(&sx[lane * 16]);
        const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
        const size_t dst_base = size_t(pair) * size_t(width);

        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int row0 = row_base + g * 2;
            if (row0 >= width) break;
            const int row1 = row0 + 1;
            const bool valid1 = row1 < width;
            const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row0)) * 256u);
            const uint8_t* s0 = s_base + (exp_row_base + size_t(row0)) * 32u;
            const uint2 w0 = q0[lane];
            const uint8_t sc0 = s0[lane];
            uint2 w1 = make_uint2(0u, 0u);
            uint8_t sc1 = 0u;
            if (valid1) {
                w1 = q0[lane + 32];
                sc1 = s0[lane + 32];
            }
            const float v0 = warp_reduce_sum(dot16_e2m1_f4(w0, decode_e4m3_f32(sc0), a0, a1, a2, a3)) * s2;
            if (lane == 0) y[dst_base + row0] = v0;
            if (valid1) {
                const float v1 = warp_reduce_sum(dot16_e2m1_f4(w1, decode_e4m3_f32(sc1), a0, a1, a2, a3)) * s2;
                if (lane == 0) y[dst_base + row1] = v1;
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Mission #39 Pillar 2: Normalized `__half2` (`__hfma2`) pair-major 2-pass `uint4` (`LDG.E.128`) +
// `decode_e4m3x2_f2` 2-rows/warp GateUp+SiLU strictly for `T >= 2` (`0%` `T == 1` touch).
// Cuts `sx` smem in half (`4 KiB` vs `8 KiB`), halves `LDS.128` loads, eliminates 128 scalar `F2F`
// per pass, and unrolls both K-passes (`<= 64` regs, 0 spills, 4 CTAs/SM).
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_gateup_k2048_ungrouped_r2_h2(
    const float* x, int ldx, const int32_t* topk_idx, int top_k, ZfExpertWeight stack,
    float* y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int tok = pair / top_k;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = tile * 16 + warp * 2;
    const int row1 = row0 + 1;
    const bool valid0 = row0 < width;
    const bool valid1 = row1 < width;

    __shared__ __align__(16) __half2 sx_h2[1024];
    __shared__ float sm_amax[8];
    const float4* src4 = reinterpret_cast<const float4*>(x + size_t(tok) * size_t(ldx));
    const float4 v0 = src4[tid];
    const float4 v1 = src4[tid + 256];
    float local_amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float x_amax = moe_block_reduce_amax_256(local_amax, sm_amax, warp, lane);
    const float inv_x = (x_amax > 0.0f && isfinite(x_amax)) ? (1.0f / x_amax) : 0.0f;
    const float scale_x = (inv_x > 0.0f) ? x_amax : 0.0f;
    sx_h2[tid * 2 + 0] = __floats2half2_rn(v0.x * inv_x, v0.y * inv_x);
    sx_h2[tid * 2 + 1] = __floats2half2_rn(v0.z * inv_x, v0.w * inv_x);
    sx_h2[(tid + 256) * 2 + 0] = __floats2half2_rn(v1.x * inv_x, v1.y * inv_x);
    sx_h2[(tid + 256) * 2 + 1] = __floats2half2_rn(v1.z * inv_x, v1.w * inv_x);
    __syncthreads();
    zf_pdl_wait();
    const int expert = topk_idx[pair];

    if (valid0) {
        const size_t exp_row_base = size_t(expert) * size_t(stack.n);
        const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
        const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
        const uint4* gq0 = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(row0)) * 1024u);
        const uint4* uq0 = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(row0 + width)) * 1024u);
        const uint16_t* gs0 = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(row0)) * 128u);
        const uint16_t* us0 = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(row0 + width)) * 128u);
        const float s2_g = (stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f) * scale_x;
        const float s2_u = (stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f) * scale_x;

        float ag0 = 0.0f, au0 = 0.0f;
        float ag1 = 0.0f, au1 = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int p = pass * 32 + lane;
            const uint4* xh4 = reinterpret_cast<const uint4*>(&sx_h2[p * 16]);
            const uint4 wg0 = gq0[p];
            const uint16_t sg0 = gs0[p];
            const uint4 wu0 = uq0[p];
            const uint16_t su0 = us0[p];
            uint4 wg1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sg1 = 0u;
            uint4 wu1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t su1 = 0u;
            if (valid1) {
                wg1 = gq0[p + 64];
                sg1 = gs0[p + 64];
                wu1 = uq0[p + 64];
                su1 = us0[p + 64];
            }
            const float2 sg0_f = decode_e4m3x2_f2(sg0);
            const float2 su0_f = decode_e4m3x2_f2(su0);
            float2 sg1_f = make_float2(0.0f, 0.0f);
            float2 su1_f = make_float2(0.0f, 0.0f);
            if (valid1) {
                sg1_f = decode_e4m3x2_f2(sg1);
                su1_f = decode_e4m3x2_f2(su1);
            }
            {
                const uint4 hx0 = xh4[0], hx1 = xh4[1];
                ag0 += dot16_e2m1_h2(make_uint2(wg0.x, wg0.y), sg0_f.x, hx0, hx1);
                au0 += dot16_e2m1_h2(make_uint2(wu0.x, wu0.y), su0_f.x, hx0, hx1);
                if (valid1) {
                    ag1 += dot16_e2m1_h2(make_uint2(wg1.x, wg1.y), sg1_f.x, hx0, hx1);
                    au1 += dot16_e2m1_h2(make_uint2(wu1.x, wu1.y), su1_f.x, hx0, hx1);
                }
            }
            {
                const uint4 hx2 = xh4[2], hx3 = xh4[3];
                ag0 += dot16_e2m1_h2(make_uint2(wg0.z, wg0.w), sg0_f.y, hx2, hx3);
                au0 += dot16_e2m1_h2(make_uint2(wu0.z, wu0.w), su0_f.y, hx2, hx3);
                if (valid1) {
                    ag1 += dot16_e2m1_h2(make_uint2(wg1.z, wg1.w), sg1_f.y, hx2, hx3);
                    au1 += dot16_e2m1_h2(make_uint2(wu1.z, wu1.w), su1_f.y, hx2, hx3);
                }
            }
        }
        ag0 = warp_reduce_sum(ag0) * s2_g;
        au0 = warp_reduce_sum(au0) * s2_u;
        if (lane == 0) {
            y[size_t(pair) * size_t(width) + row0] = silu_f32(ag0) * au0;
        }
        if (valid1) {
            ag1 = warp_reduce_sum(ag1) * s2_g;
            au1 = warp_reduce_sum(au1) * s2_u;
            if (lane == 0) {
                y[size_t(pair) * size_t(width) + row1] = silu_f32(ag1) * au1;
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Mission #39 Pillar 2: Normalized `__half2` (`__hfma2`) pair-major 4-rows/warp Down projection
// for K=512 at T=2..3 (`1 KiB` `sx_h2`, 8 activation regs vs 16, 2.16x fewer ALU ops, 0% T==1 touch).
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_down_k512_ungrouped_r2_h2(
    const float* x, const int32_t* topk_idx, ZfExpertWeight stack,
    float* y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = tile * 32 + warp * 4;
    const int row1 = row0 + 1;
    const int row2 = row0 + 2;
    const int row3 = row0 + 3;
    const bool valid0 = row0 < width;
    const bool valid1 = row1 < width;
    const bool valid2 = row2 < width;
    const bool valid3 = row3 < width;

    __shared__ __align__(16) __half2 sx_h2[256];
    __shared__ float sm_amax[8];
    zf_pdl_wait();
    const int expert = topk_idx[pair];
    const float2 xv = reinterpret_cast<const float2*>(x + size_t(pair) * 512u)[tid];
    const float x_amax = moe_block_reduce_amax_256(fmaxf(fabsf(xv.x), fabsf(xv.y)), sm_amax, warp, lane);
    const float inv_x = (x_amax > 0.0f && isfinite(x_amax)) ? (1.0f / x_amax) : 0.0f;
    const float scale_x = (inv_x > 0.0f) ? x_amax : 0.0f;
    sx_h2[tid] = __floats2half2_rn(xv.x * inv_x, xv.y * inv_x);
    __syncthreads();

    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const float s2 = (stack.scale2 ? stack.scale2[expert] : 1.0f) * scale_x;
    const uint4* xh4 = reinterpret_cast<const uint4*>(&sx_h2[lane * 8]);
    const uint4 hx0 = xh4[0], hx1 = xh4[1];
    const size_t dst_base = size_t(pair) * size_t(width);

    if (valid0) {
        const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row0)) * 256u);
        const uint8_t* s0 = s_base + (exp_row_base + size_t(row0)) * 32u;
        const uint2 w0 = q0[lane];
        const uint8_t sc0 = s0[lane];
        uint2 w1 = make_uint2(0u, 0u);
        uint8_t sc1 = 0u;
        if (valid1) {
            w1 = q0[lane + 32];
            sc1 = s0[lane + 32];
        }
        const float v0 = warp_reduce_sum(dot16_e2m1_h2(w0, decode_e4m3_f32(sc0), hx0, hx1)) * s2;
        if (lane == 0) y[dst_base + row0] = v0;
        if (valid1) {
            const float v1 = warp_reduce_sum(dot16_e2m1_h2(w1, decode_e4m3_f32(sc1), hx0, hx1)) * s2;
            if (lane == 0) y[dst_base + row1] = v1;
        }
    }
    if (valid2) {
        const uint2* q2 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row2)) * 256u);
        const uint8_t* s2p = s_base + (exp_row_base + size_t(row2)) * 32u;
        const uint2 w2 = q2[lane];
        const uint8_t sc2 = s2p[lane];
        uint2 w3 = make_uint2(0u, 0u);
        uint8_t sc3 = 0u;
        if (valid3) {
            w3 = q2[lane + 32];
            sc3 = s2p[lane + 32];
        }
        const float v2 = warp_reduce_sum(dot16_e2m1_h2(w2, decode_e4m3_f32(sc2), hx0, hx1)) * s2;
        if (lane == 0) y[dst_base + row2] = v2;
        if (valid3) {
            const float v3 = warp_reduce_sum(dot16_e2m1_h2(w3, decode_e4m3_f32(sc3), hx0, hx1)) * s2;
            if (lane == 0) y[dst_base + row3] = v3;
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Mission #39 Pillar 2: Normalized `__half2` (`__hfma2`) pair-major 8-rows/warp Down projection
// for K=512 at T >= 4 (`1 KiB` `sx_h2`, 8 activation regs vs 16, 2.16x fewer ALU ops, 0% T==1 touch).
static __global__ void __launch_bounds__(256, 6) nvfp4_g16_moe_down_k512_ungrouped_r4_h2(
    const float* x, const int32_t* topk_idx, ZfExpertWeight stack,
    float* y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = tile * 64 + warp * 8;

    __shared__ __align__(16) __half2 sx_h2[256];
    __shared__ float sm_amax[8];
    zf_pdl_wait();
    const int expert = topk_idx[pair];
    const float2 xv = reinterpret_cast<const float2*>(x + size_t(pair) * 512u)[tid];
    const float x_amax = moe_block_reduce_amax_256(fmaxf(fabsf(xv.x), fabsf(xv.y)), sm_amax, warp, lane);
    const float inv_x = (x_amax > 0.0f && isfinite(x_amax)) ? (1.0f / x_amax) : 0.0f;
    const float scale_x = (inv_x > 0.0f) ? x_amax : 0.0f;
    sx_h2[tid] = __floats2half2_rn(xv.x * inv_x, xv.y * inv_x);
    __syncthreads();

    if (row_base < width) {
        const size_t exp_row_base = size_t(expert) * size_t(stack.n);
        const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
        const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
        const float s2 = (stack.scale2 ? stack.scale2[expert] : 1.0f) * scale_x;
        const uint4* xh4 = reinterpret_cast<const uint4*>(&sx_h2[lane * 8]);
        const uint4 hx0 = xh4[0], hx1 = xh4[1];
        const size_t dst_base = size_t(pair) * size_t(width);

        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int row0 = row_base + g * 2;
            if (row0 >= width) break;
            const int row1 = row0 + 1;
            const bool valid1 = row1 < width;
            const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row0)) * 256u);
            const uint8_t* s0 = s_base + (exp_row_base + size_t(row0)) * 32u;
            const uint2 w0 = q0[lane];
            const uint8_t sc0 = s0[lane];
            uint2 w1 = make_uint2(0u, 0u);
            uint8_t sc1 = 0u;
            if (valid1) {
                w1 = q0[lane + 32];
                sc1 = s0[lane + 32];
            }
            const float v0 = warp_reduce_sum(dot16_e2m1_h2(w0, decode_e4m3_f32(sc0), hx0, hx1)) * s2;
            if (lane == 0) y[dst_base + row0] = v0;
            if (valid1) {
                const float v1 = warp_reduce_sum(dot16_e2m1_h2(w1, decode_e4m3_f32(sc1), hx0, hx1)) * s2;
                if (lane == 0) y[dst_base + row1] = v1;
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// ======================================================================================
// Mission #40 Pillar 2: Pre-Packed Normalized `__half2` NVFP4 MoE Activations +
// Pre-Packed Ungrouped (`T=2..11`) & Zero-Spill Grouped `__hfma2` (`T >= 12`) Kernels
// (0% `T == 1` touch, 0 extra VRAM — reuses `Scratch::moe_act_h2` & `moe_act_scales`)
// ======================================================================================

static __device__ __forceinline__ void decode_e2m1_16_h2(uint2 qw, __half2 wh[8]) {
    const uint32_t w0 = qw.x;
    const uint32_t w1 = qw.y;
    wh[0] = decode_e2m1x2_h2(uint8_t(w0 & 0xFFu));
    wh[1] = decode_e2m1x2_h2(uint8_t((w0 >> 8) & 0xFFu));
    wh[2] = decode_e2m1x2_h2(uint8_t((w0 >> 16) & 0xFFu));
    wh[3] = decode_e2m1x2_h2(uint8_t((w0 >> 24) & 0xFFu));
    wh[4] = decode_e2m1x2_h2(uint8_t(w1 & 0xFFu));
    wh[5] = decode_e2m1x2_h2(uint8_t((w1 >> 8) & 0xFFu));
    wh[6] = decode_e2m1x2_h2(uint8_t((w1 >> 16) & 0xFFu));
    wh[7] = decode_e2m1x2_h2(uint8_t((w1 >> 24) & 0xFFu));
}

static __device__ __forceinline__ float dot16_decoded_h2(
    const __half2 wh[8], float gs, uint4 hx0, uint4 hx1) {
    __half2 acc = __hmul2(wh[0], *reinterpret_cast<const __half2*>(&hx0.x));
    acc = __hfma2(wh[1], *reinterpret_cast<const __half2*>(&hx0.y), acc);
    acc = __hfma2(wh[2], *reinterpret_cast<const __half2*>(&hx0.z), acc);
    acc = __hfma2(wh[3], *reinterpret_cast<const __half2*>(&hx0.w), acc);
    acc = __hfma2(wh[4], *reinterpret_cast<const __half2*>(&hx1.x), acc);
    acc = __hfma2(wh[5], *reinterpret_cast<const __half2*>(&hx1.y), acc);
    acc = __hfma2(wh[6], *reinterpret_cast<const __half2*>(&hx1.z), acc);
    acc = __hfma2(wh[7], *reinterpret_cast<const __half2*>(&hx1.w), acc);
    const float2 f = __half22float2(acc);
    return (f.x + f.y) * gs;
}

static __global__ void __launch_bounds__(256, 4) nvfp4_moe_pack_act_h2_k2048_kernel(
    const float* __restrict__ x, int ldx, uint32_t* __restrict__ out_h2, float* __restrict__ out_scales) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm_amax[8];

    zf_pdl_wait();
    const float4* src4 = reinterpret_cast<const float4*>(x + size_t(row) * size_t(ldx));
    const float4 v0 = src4[tid];
    const float4 v1 = src4[tid + 256];
    float local_amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    const float x_amax = moe_block_reduce_amax_256(local_amax, sm_amax, warp, lane);
    const float inv_x = (x_amax > 0.0f && isfinite(x_amax)) ? (1.0f / x_amax) : 0.0f;
    const float scale_x = (inv_x > 0.0f) ? x_amax : 0.0f;

    __half2* dst = reinterpret_cast<__half2*>(out_h2 + size_t(row) * 1024u);
    const __half2 h0 = __floats2half2_rn(v0.x * inv_x, v0.y * inv_x);
    const __half2 h1 = __floats2half2_rn(v0.z * inv_x, v0.w * inv_x);
    const __half2 h2 = __floats2half2_rn(v1.x * inv_x, v1.y * inv_x);
    const __half2 h3 = __floats2half2_rn(v1.z * inv_x, v1.w * inv_x);
    reinterpret_cast<uint2*>(dst)[tid] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    reinterpret_cast<uint2*>(dst)[tid + 256] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    if (tid == 0) out_scales[row] = scale_x;
    __syncthreads();
    zf_pdl_trigger();
}

static __global__ void __launch_bounds__(256, 6) nvfp4_moe_pack_act_h2_k512_kernel(
    const float* __restrict__ x, int ldx, uint32_t* __restrict__ out_h2, float* __restrict__ out_scales) {
    const int row = int(blockIdx.x);
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float sm_amax[8];

    zf_pdl_wait();
    const float2 xv = reinterpret_cast<const float2*>(x + size_t(row) * size_t(ldx))[tid];
    const float x_amax = moe_block_reduce_amax_256(fmaxf(fabsf(xv.x), fabsf(xv.y)), sm_amax, warp, lane);
    const float inv_x = (x_amax > 0.0f && isfinite(x_amax)) ? (1.0f / x_amax) : 0.0f;
    const float scale_x = (inv_x > 0.0f) ? x_amax : 0.0f;
    const __half2 h = __floats2half2_rn(xv.x * inv_x, xv.y * inv_x);
    out_h2[size_t(row) * 256u + tid] = *reinterpret_cast<const uint32_t*>(&h);
    if (tid == 0) out_scales[row] = scale_x;
    __syncthreads();
    zf_pdl_trigger();
}

// Pre-packed ungrouped GateUp+SiLU (`T >= 2`): reads `x_h2` via 1 `LDG.E.128`/thread (2x less HBM,
// zero per-CTA `amax` reduction or FP32->FP16 conversion).
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_gateup_k2048_ungrouped_r2_h2_pre(
    const uint32_t* __restrict__ x_h2, const float* __restrict__ x_scales,
    const int32_t* __restrict__ topk_idx, int top_k, ZfExpertWeight stack,
    float* __restrict__ y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int tok = pair / top_k;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = tile * 16 + warp * 2;
    const int row1 = row0 + 1;
    const bool valid0 = row0 < width;
    const bool valid1 = row1 < width;

    __shared__ __align__(16) __half2 sx_h2[1024];
    zf_pdl_wait();
    const uint4* src4 = reinterpret_cast<const uint4*>(x_h2 + size_t(tok) * 1024u);
    reinterpret_cast<uint4*>(sx_h2)[tid] = src4[tid];
    const float scale_x = x_scales[tok];
    const int expert = topk_idx[pair];
    __syncthreads();

    if (valid0) {
        const size_t exp_row_base = size_t(expert) * size_t(stack.n);
        const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
        const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
        const uint4* gq0 = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(row0)) * 1024u);
        const uint4* uq0 = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(row0 + width)) * 1024u);
        const uint16_t* gs0 = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(row0)) * 128u);
        const uint16_t* us0 = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(row0 + width)) * 128u);
        const float s2_g = (stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f) * scale_x;
        const float s2_u = (stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f) * scale_x;

        float ag0 = 0.0f, au0 = 0.0f;
        float ag1 = 0.0f, au1 = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int p = pass * 32 + lane;
            const uint4* xh4 = reinterpret_cast<const uint4*>(&sx_h2[p * 16]);
            const uint4 wg0 = gq0[p];
            const uint16_t sg0 = gs0[p];
            const uint4 wu0 = uq0[p];
            const uint16_t su0 = us0[p];
            uint4 wg1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sg1 = 0u;
            uint4 wu1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t su1 = 0u;
            if (valid1) {
                wg1 = gq0[p + 64];
                sg1 = gs0[p + 64];
                wu1 = uq0[p + 64];
                su1 = us0[p + 64];
            }
            const float2 sg0_f = decode_e4m3x2_f2(sg0);
            const float2 su0_f = decode_e4m3x2_f2(su0);
            float2 sg1_f = make_float2(0.0f, 0.0f);
            float2 su1_f = make_float2(0.0f, 0.0f);
            if (valid1) {
                sg1_f = decode_e4m3x2_f2(sg1);
                su1_f = decode_e4m3x2_f2(su1);
            }
            {
                const uint4 hx0 = xh4[0], hx1 = xh4[1];
                ag0 += dot16_e2m1_h2(make_uint2(wg0.x, wg0.y), sg0_f.x, hx0, hx1);
                au0 += dot16_e2m1_h2(make_uint2(wu0.x, wu0.y), su0_f.x, hx0, hx1);
                if (valid1) {
                    ag1 += dot16_e2m1_h2(make_uint2(wg1.x, wg1.y), sg1_f.x, hx0, hx1);
                    au1 += dot16_e2m1_h2(make_uint2(wu1.x, wu1.y), su1_f.x, hx0, hx1);
                }
            }
            {
                const uint4 hx2 = xh4[2], hx3 = xh4[3];
                ag0 += dot16_e2m1_h2(make_uint2(wg0.z, wg0.w), sg0_f.y, hx2, hx3);
                au0 += dot16_e2m1_h2(make_uint2(wu0.z, wu0.w), su0_f.y, hx2, hx3);
                if (valid1) {
                    ag1 += dot16_e2m1_h2(make_uint2(wg1.z, wg1.w), sg1_f.y, hx2, hx3);
                    au1 += dot16_e2m1_h2(make_uint2(wu1.z, wu1.w), su1_f.y, hx2, hx3);
                }
            }
        }
        ag0 = warp_reduce_sum(ag0) * s2_g;
        au0 = warp_reduce_sum(au0) * s2_u;
        if (lane == 0) {
            y[size_t(pair) * size_t(width) + row0] = silu_f32(ag0) * au0;
        }
        if (valid1) {
            ag1 = warp_reduce_sum(ag1) * s2_g;
            au1 = warp_reduce_sum(au1) * s2_u;
            if (lane == 0) {
                y[size_t(pair) * size_t(width) + row1] = silu_f32(ag1) * au1;
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_down_k512_ungrouped_r2_h2_pre(
    const uint32_t* __restrict__ x_h2, const float* __restrict__ x_scales,
    const int32_t* __restrict__ topk_idx, ZfExpertWeight stack,
    float* __restrict__ y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = tile * 32 + warp * 4;
    const int row1 = row0 + 1;
    const int row2 = row0 + 2;
    const int row3 = row0 + 3;
    const bool valid0 = row0 < width;
    const bool valid1 = row1 < width;
    const bool valid2 = row2 < width;
    const bool valid3 = row3 < width;

    __shared__ __align__(16) __half2 sx_h2[256];
    zf_pdl_wait();
    if (tid < 64) {
        reinterpret_cast<uint4*>(sx_h2)[tid] = reinterpret_cast<const uint4*>(x_h2 + size_t(pair) * 256u)[tid];
    }
    const float scale_x = x_scales[pair];
    const int expert = topk_idx[pair];
    __syncthreads();

    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const float s2 = (stack.scale2 ? stack.scale2[expert] : 1.0f) * scale_x;
    const uint4* xh4 = reinterpret_cast<const uint4*>(&sx_h2[lane * 8]);
    const uint4 hx0 = xh4[0], hx1 = xh4[1];
    const size_t dst_base = size_t(pair) * size_t(width);

    if (valid0) {
        const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row0)) * 256u);
        const uint8_t* s0 = s_base + (exp_row_base + size_t(row0)) * 32u;
        const uint2 w0 = q0[lane];
        const uint8_t sc0 = s0[lane];
        uint2 w1 = make_uint2(0u, 0u);
        uint8_t sc1 = 0u;
        if (valid1) {
            w1 = q0[lane + 32];
            sc1 = s0[lane + 32];
        }
        const float v0 = warp_reduce_sum(dot16_e2m1_h2(w0, decode_e4m3_f32(sc0), hx0, hx1)) * s2;
        if (lane == 0) y[dst_base + row0] = v0;
        if (valid1) {
            const float v1 = warp_reduce_sum(dot16_e2m1_h2(w1, decode_e4m3_f32(sc1), hx0, hx1)) * s2;
            if (lane == 0) y[dst_base + row1] = v1;
        }
    }
    if (valid2) {
        const uint2* q2 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row2)) * 256u);
        const uint8_t* s2p = s_base + (exp_row_base + size_t(row2)) * 32u;
        const uint2 w2 = q2[lane];
        const uint8_t sc2 = s2p[lane];
        uint2 w3 = make_uint2(0u, 0u);
        uint8_t sc3 = 0u;
        if (valid3) {
            w3 = q2[lane + 32];
            sc3 = s2p[lane + 32];
        }
        const float v2 = warp_reduce_sum(dot16_e2m1_h2(w2, decode_e4m3_f32(sc2), hx0, hx1)) * s2;
        if (lane == 0) y[dst_base + row2] = v2;
        if (valid3) {
            const float v3 = warp_reduce_sum(dot16_e2m1_h2(w3, decode_e4m3_f32(sc3), hx0, hx1)) * s2;
            if (lane == 0) y[dst_base + row3] = v3;
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

static __global__ void __launch_bounds__(256, 6) nvfp4_g16_moe_down_k512_ungrouped_r4_h2_pre(
    const uint32_t* __restrict__ x_h2, const float* __restrict__ x_scales,
    const int32_t* __restrict__ topk_idx, ZfExpertWeight stack,
    float* __restrict__ y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = tile * 64 + warp * 8;

    __shared__ __align__(16) __half2 sx_h2[256];
    zf_pdl_wait();
    if (tid < 64) {
        reinterpret_cast<uint4*>(sx_h2)[tid] = reinterpret_cast<const uint4*>(x_h2 + size_t(pair) * 256u)[tid];
    }
    const float scale_x = x_scales[pair];
    const int expert = topk_idx[pair];
    __syncthreads();

    if (row_base < width) {
        const size_t exp_row_base = size_t(expert) * size_t(stack.n);
        const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
        const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
        const float s2 = (stack.scale2 ? stack.scale2[expert] : 1.0f) * scale_x;
        const uint4* xh4 = reinterpret_cast<const uint4*>(&sx_h2[lane * 8]);
        const uint4 hx0 = xh4[0], hx1 = xh4[1];
        const size_t dst_base = size_t(pair) * size_t(width);

        #pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int row0 = row_base + g * 2;
            if (row0 >= width) break;
            const int row1 = row0 + 1;
            const bool valid1 = row1 < width;
            const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row0)) * 256u);
            const uint8_t* s0 = s_base + (exp_row_base + size_t(row0)) * 32u;
            const uint2 w0 = q0[lane];
            const uint8_t sc0 = s0[lane];
            uint2 w1 = make_uint2(0u, 0u);
            uint8_t sc1 = 0u;
            if (valid1) {
                w1 = q0[lane + 32];
                sc1 = s0[lane + 32];
            }
            const float v0 = warp_reduce_sum(dot16_e2m1_h2(w0, decode_e4m3_f32(sc0), hx0, hx1)) * s2;
            if (lane == 0) y[dst_base + row0] = v0;
            if (valid1) {
                const float v1 = warp_reduce_sum(dot16_e2m1_h2(w1, decode_e4m3_f32(sc1), hx0, hx1)) * s2;
                if (lane == 0) y[dst_base + row1] = v1;
            }
        }
    }
    __syncthreads();
    zf_pdl_trigger();
}

// Mission #40 Pillar 2: Zero-spill 3-CTA/SM grouped `__hfma2` GateUp+SiLU (`K=2048`, 2 rows/warp =
// 16 rows/CTA, stages up to 4 pre-packed `__half2` tokens in `16 KiB` smem). Decodes every active
// expert weight ONCE per up-to-4-token chunk across `T >= 12` (Harbor B=2/B=4 verify).
static __global__ void __launch_bounds__(256, 3) nvfp4_g16_moe_gateup_k2048_g4_r2_h2(
    const uint32_t* __restrict__ x_h2, const float* __restrict__ x_scales,
    int top_k, ZfExpertWeight stack,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_cnt, const int32_t* __restrict__ u_pairs,
    const int32_t* __restrict__ u_num,
    float* __restrict__ y, int width, int tiles) {
    const int u = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    zf_pdl_wait();
    if (u >= *u_num) {
        zf_pdl_trigger();
        return;
    }
    const int expert = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = tile * 16 + warp * 2;
    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const float s2_g = stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f;
    const float s2_u = stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f;

    __shared__ __align__(16) __half2 sx_h2[4][1024];
    __shared__ int spair[4];
    __shared__ float sscale[4];

    for (int base = 0; base < cnt; base += 4) {
        const int gcnt = (cnt - base < 4) ? (cnt - base) : 4;
        if (tid < gcnt) {
            const int p = u_pairs[off + base + tid];
            spair[tid] = p;
            sscale[tid] = x_scales[p / top_k];
        }
        __syncthreads();

        for (int gi = 0; gi < gcnt; ++gi) {
            const int tok = spair[gi] / top_k;
            reinterpret_cast<uint4*>(sx_h2[gi])[tid] =
                reinterpret_cast<const uint4*>(x_h2 + size_t(tok) * 1024u)[tid];
        }
        __syncthreads();

        if (row0 < width) {
            #pragma unroll 1
            for (int ri = 0; ri < 2; ++ri) {
                const int row = row0 + ri;
                if (row >= width) break;
                const uint4* gq4 = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(row)) * 1024u);
                const uint4* uq4 = reinterpret_cast<const uint4*>(q_base + (exp_row_base + size_t(row + width)) * 1024u);
                const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(row)) * 128u);
                const uint16_t* us2 = reinterpret_cast<const uint16_t*>(s_base + (exp_row_base + size_t(row + width)) * 128u);

                if (gcnt == 1) {
                    float ag = 0.0f, au = 0.0f;
                    #pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int p = pass * 32 + lane;
                        const uint4 wg = gq4[p];
                        const uint4 wu = uq4[p];
                        const float2 gsf = decode_e4m3x2_f2(gs2[p]);
                        const float2 usf = decode_e4m3x2_f2(us2[p]);
                        const uint4* xh4 = reinterpret_cast<const uint4*>(&sx_h2[0][p * 16]);
                        {
                            const uint4 hx0 = xh4[0], hx1 = xh4[1];
                            ag += dot16_e2m1_h2(make_uint2(wg.x, wg.y), gsf.x, hx0, hx1);
                            au += dot16_e2m1_h2(make_uint2(wu.x, wu.y), usf.x, hx0, hx1);
                        }
                        {
                            const uint4 hx2 = xh4[2], hx3 = xh4[3];
                            ag += dot16_e2m1_h2(make_uint2(wg.z, wg.w), gsf.y, hx2, hx3);
                            au += dot16_e2m1_h2(make_uint2(wu.z, wu.w), usf.y, hx2, hx3);
                        }
                    }
                    const float sc = sscale[0];
                    ag = warp_reduce_sum(ag) * (s2_g * sc);
                    au = warp_reduce_sum(au) * (s2_u * sc);
                    if (lane == 0) {
                        y[size_t(spair[0]) * size_t(width) + row] = silu_f32(ag) * au;
                    }
                } else {
                    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
                    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
                    #pragma unroll 1
                    for (int pass = 0; pass < 2; ++pass) {
                        const int p = pass * 32 + lane;
                        __half2 wh[8];

                        // Gate projection (Half 0 + Half 1): keep `wu`/`usf` out of live registers.
                        {
                            const uint4 wg = gq4[p];
                            const float2 gsf = decode_e4m3x2_f2(gs2[p]);
                            decode_e2m1_16_h2(make_uint2(wg.x, wg.y), wh);
                            {
                                const uint4* x0 = reinterpret_cast<const uint4*>(&sx_h2[0][p * 16]);
                                ag0 += dot16_decoded_h2(wh, gsf.x, x0[0], x0[1]);
                                const uint4* x1 = reinterpret_cast<const uint4*>(&sx_h2[1][p * 16]);
                                ag1 += dot16_decoded_h2(wh, gsf.x, x1[0], x1[1]);
                                if (gcnt >= 3) {
                                    const uint4* x2 = reinterpret_cast<const uint4*>(&sx_h2[2][p * 16]);
                                    ag2 += dot16_decoded_h2(wh, gsf.x, x2[0], x2[1]);
                                    if (gcnt == 4) {
                                        const uint4* x3 = reinterpret_cast<const uint4*>(&sx_h2[3][p * 16]);
                                        ag3 += dot16_decoded_h2(wh, gsf.x, x3[0], x3[1]);
                                    }
                                }
                            }
                            decode_e2m1_16_h2(make_uint2(wg.z, wg.w), wh);
                            {
                                const uint4* x0 = reinterpret_cast<const uint4*>(&sx_h2[0][p * 16]);
                                ag0 += dot16_decoded_h2(wh, gsf.y, x0[2], x0[3]);
                                const uint4* x1 = reinterpret_cast<const uint4*>(&sx_h2[1][p * 16]);
                                ag1 += dot16_decoded_h2(wh, gsf.y, x1[2], x1[3]);
                                if (gcnt >= 3) {
                                    const uint4* x2 = reinterpret_cast<const uint4*>(&sx_h2[2][p * 16]);
                                    ag2 += dot16_decoded_h2(wh, gsf.y, x2[2], x2[3]);
                                    if (gcnt == 4) {
                                        const uint4* x3 = reinterpret_cast<const uint4*>(&sx_h2[3][p * 16]);
                                        ag3 += dot16_decoded_h2(wh, gsf.y, x3[2], x3[3]);
                                    }
                                }
                            }
                        }

                        // Up projection (Half 0 + Half 1)
                        {
                            const uint4 wu = uq4[p];
                            const float2 usf = decode_e4m3x2_f2(us2[p]);
                            decode_e2m1_16_h2(make_uint2(wu.x, wu.y), wh);
                            {
                                const uint4* x0 = reinterpret_cast<const uint4*>(&sx_h2[0][p * 16]);
                                au0 += dot16_decoded_h2(wh, usf.x, x0[0], x0[1]);
                                const uint4* x1 = reinterpret_cast<const uint4*>(&sx_h2[1][p * 16]);
                                au1 += dot16_decoded_h2(wh, usf.x, x1[0], x1[1]);
                                if (gcnt >= 3) {
                                    const uint4* x2 = reinterpret_cast<const uint4*>(&sx_h2[2][p * 16]);
                                    au2 += dot16_decoded_h2(wh, usf.x, x2[0], x2[1]);
                                    if (gcnt == 4) {
                                        const uint4* x3 = reinterpret_cast<const uint4*>(&sx_h2[3][p * 16]);
                                        au3 += dot16_decoded_h2(wh, usf.x, x3[0], x3[1]);
                                    }
                                }
                            }
                            decode_e2m1_16_h2(make_uint2(wu.z, wu.w), wh);
                            {
                                const uint4* x0 = reinterpret_cast<const uint4*>(&sx_h2[0][p * 16]);
                                au0 += dot16_decoded_h2(wh, usf.y, x0[2], x0[3]);
                                const uint4* x1 = reinterpret_cast<const uint4*>(&sx_h2[1][p * 16]);
                                au1 += dot16_decoded_h2(wh, usf.y, x1[2], x1[3]);
                                if (gcnt >= 3) {
                                    const uint4* x2 = reinterpret_cast<const uint4*>(&sx_h2[2][p * 16]);
                                    au2 += dot16_decoded_h2(wh, usf.y, x2[2], x2[3]);
                                    if (gcnt == 4) {
                                        const uint4* x3 = reinterpret_cast<const uint4*>(&sx_h2[3][p * 16]);
                                        au3 += dot16_decoded_h2(wh, usf.y, x3[2], x3[3]);
                                    }
                                }
                            }
                        }
                    }
                    ag0 = warp_reduce_sum(ag0) * (s2_g * sscale[0]);
                    au0 = warp_reduce_sum(au0) * (s2_u * sscale[0]);
                    ag1 = warp_reduce_sum(ag1) * (s2_g * sscale[1]);
                    au1 = warp_reduce_sum(au1) * (s2_u * sscale[1]);
                    if (lane == 0) {
                        y[size_t(spair[0]) * size_t(width) + row] = silu_f32(ag0) * au0;
                        y[size_t(spair[1]) * size_t(width) + row] = silu_f32(ag1) * au1;
                    }
                    if (gcnt >= 3) {
                        ag2 = warp_reduce_sum(ag2) * (s2_g * sscale[2]);
                        au2 = warp_reduce_sum(au2) * (s2_u * sscale[2]);
                        if (lane == 0) {
                            y[size_t(spair[2]) * size_t(width) + row] = silu_f32(ag2) * au2;
                        }
                        if (gcnt == 4) {
                            ag3 = warp_reduce_sum(ag3) * (s2_g * sscale[3]);
                            au3 = warp_reduce_sum(au3) * (s2_u * sscale[3]);
                            if (lane == 0) {
                                y[size_t(spair[3]) * size_t(width) + row] = silu_f32(ag3) * au3;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// Mission #40 Pillar 2: Zero-spill 4-CTA/SM grouped `__hfma2` Down projection (`K=512`, 8 rows/warp =
// 64 rows/CTA, stages up to 8 pre-packed `__half2` pairs in `8 KiB` smem). Decodes each active expert
// weight group ONCE across all staged pairs (4x fewer CTAs than `down_k512_g8`, 0 spills).
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_down_k512_g8_r4_h2(
    const uint32_t* __restrict__ x_h2, const float* __restrict__ x_scales,
    ZfExpertWeight stack,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_cnt, const int32_t* __restrict__ u_pairs,
    const int32_t* __restrict__ u_num,
    float* __restrict__ y, int width, int tiles) {
    const int u = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    zf_pdl_wait();
    if (u >= *u_num) {
        zf_pdl_trigger();
        return;
    }
    const int expert = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row_base = tile * 64 + warp * 8;
    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const float s2 = stack.scale2 ? stack.scale2[expert] : 1.0f;

    __shared__ __align__(16) __half2 sx_h2[8][256];
    __shared__ int spair[8];
    __shared__ float sscale[8];

    for (int base = 0; base < cnt; base += 8) {
        const int gcnt = (cnt - base < 8) ? (cnt - base) : 8;
        if (tid < gcnt) {
            const int p = u_pairs[off + base + tid];
            spair[tid] = p;
            sscale[tid] = x_scales[p] * s2;
        }
        __syncthreads();

        // Cooperative uint4 load: 64 threads per pair -> up to 4 pairs loaded simultaneously per pass!
        for (int gi = 0; gi < gcnt; gi += 4) {
            const int sub = tid >> 6; // 0..3
            const int idx4 = tid & 63;
            const int g = gi + sub;
            if (g < gcnt) {
                reinterpret_cast<uint4*>(sx_h2[g])[idx4] =
                    reinterpret_cast<const uint4*>(x_h2 + size_t(spair[g]) * 256u)[idx4];
            }
        }
        __syncthreads();

        if (row_base < width) {
            #pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int row = row_base + r;
                if (row >= width) break;
                const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row)) * 256u);
                const uint8_t* s0 = s_base + (exp_row_base + size_t(row)) * 32u;
                __half2 wh[8];
                decode_e2m1_16_h2(q0[lane], wh);
                const float gs = decode_e4m3_f32(s0[lane]);

                #pragma unroll 1
                for (int gi = 0; gi < gcnt; ++gi) {
                    const uint4* xh4 = reinterpret_cast<const uint4*>(&sx_h2[gi][lane * 8]);
                    const float acc = dot16_decoded_h2(wh, gs, xh4[0], xh4[1]);
                    const float val = warp_reduce_sum(acc) * sscale[gi];
                    if (lane == 0) {
                        y[size_t(spair[gi]) * size_t(width) + row] = val;
                    }
                }
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// ======================================================================================
// Mission #57: GPU-Only 1-CTA Active-Expert Dedup + Low-M Grouped NVFP4 MoE (M = 6..31)
// ======================================================================================

// 1-CTA device-side active-expert deduplication & bucketing (`M <= 32, top_k <= 16, pairs <= 512,
// n_experts <= 256`). Zero host sync, 100% CUDA-Graph-safe, PDL-friendly.
static __global__ void __launch_bounds__(256, 1) nvfp4_moe_lowm_dedup_pack_kernel(
    const int32_t* __restrict__ topk_idx, int pairs, int n_experts,
    int32_t* __restrict__ active_experts, int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_counts, int32_t* __restrict__ sorted_pairs,
    int32_t* __restrict__ d_num_active) {
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_cur[256];
    __shared__ uint32_t s_warp_act[8];
    __shared__ uint32_t s_warp_cnt[8];

    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    s_cnt[tid] = 0u;
    __syncthreads();
    zf_pdl_wait();

    for (int p = tid; p < pairs; p += 256) {
        const int e = topk_idx[p];
        if (e >= 0 && e < n_experts) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();

    const uint32_t c = (tid < n_experts) ? s_cnt[tid] : 0u;
    const uint32_t a = (c > 0u) ? 1u : 0u;

    uint32_t sa = a;
    uint32_t sc = c;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const uint32_t pa = __shfl_up_sync(FULL_MASK, sa, d);
        const uint32_t pc = __shfl_up_sync(FULL_MASK, sc, d);
        if (lane >= d) {
            sa += pa;
            sc += pc;
        }
    }
    if (lane == 31) {
        s_warp_act[warp] = sa;
        s_warp_cnt[warp] = sc;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t wa = (lane < 8) ? s_warp_act[lane] : 0u;
        uint32_t wc = (lane < 8) ? s_warp_cnt[lane] : 0u;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            const uint32_t pa = __shfl_up_sync(FULL_MASK, wa, d);
            const uint32_t pc = __shfl_up_sync(FULL_MASK, wc, d);
            if (lane >= d) {
                wa += pa;
                wc += pc;
            }
        }
        if (lane < 8) {
            s_warp_act[lane] = wa;
            s_warp_cnt[lane] = wc;
        }
    }
    __syncthreads();

    const uint32_t base_a = (warp > 0) ? s_warp_act[warp - 1] : 0u;
    const uint32_t base_c = (warp > 0) ? s_warp_cnt[warp - 1] : 0u;
    const uint32_t ex_a = base_a + sa - a;
    const uint32_t ex_c = base_c + sc - c;

    if (c > 0u) {
        active_experts[ex_a] = tid;
        expert_offsets[ex_a] = int32_t(ex_c);
        expert_counts[ex_a] = int32_t(c);
        s_cur[tid] = ex_c;
    }
    if (tid == 255) {
        *d_num_active = int32_t(s_warp_act[7]);
    }
    __syncthreads();

    for (int p = tid; p < pairs; p += 256) {
        const int e = topk_idx[p];
        if (e >= 0 && e < n_experts) {
            const uint32_t dst = atomicAdd(&s_cur[e], 1u);
            sorted_pairs[dst] = p;
        }
    }
    zf_pdl_trigger();
}

// Streaming FP32-exact E2M1x16 dot across `gcnt` (2..4) staged tokens in `sx[4][2048]`.
// Decodes each weight byte ONCE across all `gcnt` tokens with exact `dot16_e2m1_f4` FP32 parity
// and minimal live registers (0 B spills across sm_80/89/90a/120a).
static __device__ __forceinline__ void dot16_e2m1_lowm4_f32(
    uint2 qw, float gs, const float sx[4][2048], int col0, int gcnt, float acc[4]) {
    const uint32_t w0 = qw.x;
    const uint32_t w1 = qw.y;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const uint32_t word = (b < 4) ? w0 : w1;
        const uint8_t byte = uint8_t((word >> ((b & 3) * 8)) & 0xFFu);
        const float2 p = decode_e2m1x2_f2(byte);
        const int c = col0 + (b << 1);
        s0 = fmaf(p.x, sx[0][c], s0);
        s0 = fmaf(p.y, sx[0][c + 1], s0);
        s1 = fmaf(p.x, sx[1][c], s1);
        s1 = fmaf(p.y, sx[1][c + 1], s1);
        if (gcnt >= 3) {
            s2 = fmaf(p.x, sx[2][c], s2);
            s2 = fmaf(p.y, sx[2][c + 1], s2);
        }
        if (gcnt >= 4) {
            s3 = fmaf(p.x, sx[3][c], s3);
            s3 = fmaf(p.y, sx[3][c + 1], s3);
        }
    }
    acc[0] = fmaf(s0, gs, acc[0]);
    acc[1] = fmaf(s1, gs, acc[1]);
    if (gcnt >= 3) acc[2] = fmaf(s2, gs, acc[2]);
    if (gcnt >= 4) acc[3] = fmaf(s3, gs, acc[3]);
}

// Low-M grouped GateUp+SiLU (`K=2048`, 0 B spills, exact FP32 accumulation parity with ungrouped).
// Reads each active expert's weights ONCE per up-to-4-token chunk.
static __global__ void __launch_bounds__(256, 2) nvfp4_g16_moe_gateup_k2048_lowm_grouped(
    const float* __restrict__ x, int ldx, int top_k, ZfExpertWeight stack,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_num_active,
    float* __restrict__ y, int width, int tiles) {
    const int u = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    zf_pdl_wait();
    if (u >= *d_num_active) {
        zf_pdl_trigger();
        return;
    }
    const int expert = active_experts[u];
    const int off = expert_offsets[u];
    const int cnt = expert_counts[u];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = tile * 8 + warp;
    const bool valid_row = row < width;

    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const int safe_row = valid_row ? row : 0;
    const uint2* gq = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(safe_row)) * 1024u);
    const uint2* uq = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(safe_row + width)) * 1024u);
    const uint8_t* gs_ptr = s_base + (exp_row_base + size_t(safe_row)) * 128u;
    const uint8_t* us_ptr = s_base + (exp_row_base + size_t(safe_row + width)) * 128u;

    const float s2_g = stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f;
    const float s2_u = stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f;

    __shared__ __align__(16) float sx[4][2048];
    __shared__ int spair[4];

    for (int base = 0; base < cnt; base += 4) {
        const int gcnt = (cnt - base < 4) ? (cnt - base) : 4;
        if (tid < gcnt) {
            spair[tid] = sorted_pairs[off + base + tid];
        }
        __syncthreads();

        for (int gi = 0; gi < gcnt; ++gi) {
            const int tok = spair[gi] / top_k;
            const float4* src4 = reinterpret_cast<const float4*>(x + size_t(tok) * size_t(ldx));
            float4* dst4 = reinterpret_cast<float4*>(sx[gi]);
            #pragma unroll
            for (int c4 = tid; c4 < 512; c4 += 256) {
                dst4[c4] = src4[c4];
            }
        }
        __syncthreads();

        if (valid_row) {
            if (gcnt == 1) {
                float ag = 0.0f, au = 0.0f;
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int grp = pass * 32 + lane;
                    const float4* x4 = reinterpret_cast<const float4*>(&sx[0][grp * 16]);
                    const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
                    ag += dot16_e2m1_f4(gq[grp], decode_e4m3_f32(gs_ptr[grp]), a0, a1, a2, a3);
                    au += dot16_e2m1_f4(uq[grp], decode_e4m3_f32(us_ptr[grp]), a0, a1, a2, a3);
                }
                ag = warp_reduce_sum(ag) * s2_g;
                au = warp_reduce_sum(au) * s2_u;
                if (lane == 0) {
                    y[size_t(spair[0]) * size_t(width) + row] = silu_f32(ag) * au;
                }
            } else {
                float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll 1
                for (int pass = 0; pass < 4; ++pass) {
                    const int grp = pass * 32 + lane;
                    const int col0 = grp * 16;
                    dot16_e2m1_lowm4_f32(gq[grp], decode_e4m3_f32(gs_ptr[grp]), sx, col0, gcnt, acc_g);
                    dot16_e2m1_lowm4_f32(uq[grp], decode_e4m3_f32(us_ptr[grp]), sx, col0, gcnt, acc_u);
                }
                for (int gi = 0; gi < gcnt; ++gi) {
                    const float gv = warp_reduce_sum(acc_g[gi]) * s2_g;
                    const float uv = warp_reduce_sum(acc_u[gi]) * s2_u;
                    if (lane == 0) {
                        y[size_t(spair[gi]) * size_t(width) + row] = silu_f32(gv) * uv;
                    }
                }
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// Low-M grouped Down projection (`K=512`, 0 B spills, exact FP32 accumulation parity with ungrouped).
// Reads each active expert's weights ONCE per up-to-8-pair chunk (2 rows/warp = 16 rows/CTA).
static __global__ void __launch_bounds__(256, 4) nvfp4_g16_moe_down_k512_lowm_grouped(
    const float* __restrict__ x, ZfExpertWeight stack,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ d_num_active,
    float* __restrict__ y, int width, int tiles) {
    const int u = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    zf_pdl_wait();
    if (u >= *d_num_active) {
        zf_pdl_trigger();
        return;
    }
    const int expert = active_experts[u];
    const int off = expert_offsets[u];
    const int cnt = expert_counts[u];

    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = tile * 16 + warp * 2;

    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);
    const float s2 = stack.scale2 ? stack.scale2[expert] : 1.0f;

    __shared__ __align__(16) float sx[8][512];
    __shared__ int spair[8];

    const int col0 = lane * 16;
    for (int base = 0; base < cnt; base += 8) {
        const int gcnt = (cnt - base < 8) ? (cnt - base) : 8;
        if (tid < gcnt) {
            spair[tid] = sorted_pairs[off + base + tid];
        }
        __syncthreads();

        const int total_f4 = gcnt * 128;
        for (int idx4 = tid; idx4 < total_f4; idx4 += 256) {
            const int gi = idx4 >> 7;
            const int c4 = idx4 & 127;
            reinterpret_cast<float4*>(sx[gi])[c4] =
                reinterpret_cast<const float4*>(x + size_t(spair[gi]) * 512u)[c4];
        }
        __syncthreads();

        #pragma unroll 1
        for (int ri = 0; ri < 2; ++ri) {
            const int row = row0 + ri;
            if (row >= width) break;
            const uint2* q_ptr = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row)) * 256u);
            const uint8_t* s_ptr = s_base + (exp_row_base + size_t(row)) * 32u;
            const uint2 qw = q_ptr[lane];
            const float gs = decode_e4m3_f32(s_ptr[lane]);

            if (gcnt == 1) {
                const float4* x4 = reinterpret_cast<const float4*>(&sx[0][col0]);
                const float v = warp_reduce_sum(dot16_e2m1_f4(qw, gs, x4[0], x4[1], x4[2], x4[3])) * s2;
                if (lane == 0) {
                    y[size_t(spair[0]) * size_t(width) + row] = v;
                }
            } else {
                float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll 1
                for (int b = 0; b < 8; ++b) {
                    const uint32_t word = (b < 4) ? qw.x : qw.y;
                    const uint8_t byte = uint8_t((word >> ((b & 3) * 8)) & 0xFFu);
                    const float2 p = decode_e2m1x2_f2(byte);
                    const int c = col0 + (b << 1);
                    #pragma unroll 1
                    for (int gi = 0; gi < gcnt; ++gi) {
                        acc[gi] = fmaf(p.x, sx[gi][c], acc[gi]);
                        acc[gi] = fmaf(p.y, sx[gi][c + 1], acc[gi]);
                    }
                }
                for (int gi = 0; gi < gcnt; ++gi) {
                    const float v = warp_reduce_sum(acc[gi] * gs) * s2;
                    if (lane == 0) {
                        y[size_t(spair[gi]) * size_t(width) + row] = v;
                    }
                }
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// ======================================================================================
// On-Load BF16 -> ModelOpt NVFP4_G16 Quantization (Mission #34: MTP MoE experts)
// ======================================================================================

static __global__ void nvfp4_g16_bf16_seg_amax_kernel(
    const uint16_t* __restrict__ src_bf16, size_t seg_elems, float* __restrict__ dst_scale2) {
    const int seg = int(blockIdx.x);
    const uint16_t* base = src_bf16 + size_t(seg) * seg_elems;
    float amax = 0.0f;
    for (size_t i = size_t(threadIdx.x); i < seg_elems; i += size_t(blockDim.x)) {
        const float v = fabsf(bf16_bits_to_f32(base[i]));
        if (v > amax) amax = v;
    }
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        const float o = __shfl_down_sync(FULL_MASK, amax, d);
        if (o > amax) amax = o;
    }
    __shared__ float warp_max[8];
    const int warp = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    if (lane == 0) warp_max[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float bmax = (lane < 8) ? warp_max[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d > 0; d >>= 1) {
            const float o = __shfl_down_sync(FULL_MASK, bmax, d);
            if (o > bmax) bmax = o;
        }
        if (lane == 0) {
            dst_scale2[seg] = (bmax > 0.0f) ? (bmax / (6.0f * 448.0f)) : 1.0f;
        }
    }
}

static __global__ void nvfp4_g16_bf16_quantize_kernel(
    const uint16_t* __restrict__ src_bf16, const float* __restrict__ scale2,
    size_t total_groups, size_t groups_per_seg,
    uint8_t* __restrict__ dst_q, uint8_t* __restrict__ dst_scales) {
    const size_t g = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
    if (g >= total_groups) return;
    const size_t seg = g / groups_per_seg;
    const float s2 = scale2[seg];
    const uint16_t* sptr = src_bf16 + g * 16u;
    float vals[16];
    float gmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = bf16_bits_to_f32(sptr[i]);
        vals[i] = v;
        const float av = fabsf(v);
        if (av > gmax) gmax = av;
    }
    const float s_ideal = (gmax > 0.0f && s2 > 0.0f) ? (gmax / (6.0f * s2)) : 0.0f;
    const uint8_t sb = static_cast<uint8_t>(__nv_cvt_float_to_fp8(s_ideal, __NV_SATFINITE, __NV_E4M3));
    dst_scales[g] = sb;
    const float eff = decode_e4m3_f32(sb) * s2;
    const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
    uint8_t* qptr = dst_q + g * 8u;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        qptr[j] = encode_e2m1x2_u8(vals[2 * j] * inv, vals[2 * j + 1] * inv);
    }
}

// ======================================================================================
// Generic Grouped & Ungrouped MoE Kernels (arbitrary k % 16 == 0)
// ======================================================================================

template<bool GateUp>
static __global__ void nvfp4_g16_moe_generic_grouped(
    const float* x, int ldx, int top_k, ZfExpertWeight stack,
    const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
    const int32_t* u_pairs, const int32_t* u_num,
    float* y, int width, int tiles) {
    const int u = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    if (u >= *u_num) return;
    const int expert = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = tile * 8 + warp;
    if (row >= width) return;

    const int ng = stack.k >> 4;
    const size_t q_row_bytes = size_t(stack.k >> 1);
    const size_t s_row_bytes = size_t(ng);
    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);

    const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row)) * q_row_bytes);
    const uint8_t* s0 = s_base + (exp_row_base + size_t(row)) * s_row_bytes;

    if constexpr (GateUp) {
        const uint2* q1 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row + width)) * q_row_bytes);
        const uint8_t* s1 = s_base + (exp_row_base + size_t(row + width)) * s_row_bytes;
        const float s2_g = stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f;
        const float s2_u = stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f;

        for (int i = 0; i < cnt; ++i) {
            const int pair = u_pairs[off + i];
            const int tok = pair / top_k;
            const float* xr = x + size_t(tok) * size_t(ldx);
            float ag = 0.0f, au = 0.0f;
            for (int g = lane; g < ng; g += WARP_SIZE) {
                const float4* x4 = reinterpret_cast<const float4*>(xr + g * 16);
                const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
                ag += dot16_e2m1_f4(q0[g], decode_e4m3_f32(s0[g]), a0, a1, a2, a3);
                au += dot16_e2m1_f4(q1[g], decode_e4m3_f32(s1[g]), a0, a1, a2, a3);
            }
            ag = warp_reduce_sum(ag) * s2_g;
            au = warp_reduce_sum(au) * s2_u;
            if (lane == 0) y[size_t(pair) * size_t(width) + row] = silu_f32(ag) * au;
        }
    } else {
        const float s2 = stack.scale2 ? stack.scale2[expert] : 1.0f;
        for (int i = 0; i < cnt; ++i) {
            const int pair = u_pairs[off + i];
            const float* xr = x + size_t(pair) * size_t(ldx);
            float acc = 0.0f;
            for (int g = lane; g < ng; g += WARP_SIZE) {
                const float4* x4 = reinterpret_cast<const float4*>(xr + g * 16);
                acc += dot16_e2m1_f4(q0[g], decode_e4m3_f32(s0[g]), x4[0], x4[1], x4[2], x4[3]);
            }
            acc = warp_reduce_sum(acc) * s2;
            if (lane == 0) y[size_t(pair) * size_t(width) + row] = acc;
        }
    }
}

template<bool GateUp>
static __global__ void nvfp4_g16_moe_ungrouped(
    const float* x, int ldx, const int32_t* topk_idx, int top_k, ZfExpertWeight stack,
    float* y, int width, int tiles) {
    const int pair = int(blockIdx.x) / tiles;
    const int tile = int(blockIdx.x) % tiles;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = tile * 8 + warp;
    if (row >= width) return;

    const int expert = topk_idx[pair];
    const int ng = stack.k >> 4;
    const size_t q_row_bytes = size_t(stack.k >> 1);
    const size_t s_row_bytes = size_t(ng);
    const size_t exp_row_base = size_t(expert) * size_t(stack.n);
    const uint8_t* q_base = static_cast<const uint8_t*>(stack.data);
    const uint8_t* s_base = static_cast<const uint8_t*>(stack.scales);

    const uint2* q0 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row)) * q_row_bytes);
    const uint8_t* s0 = s_base + (exp_row_base + size_t(row)) * s_row_bytes;

    if constexpr (GateUp) {
        const int tok = pair / top_k;
        const float* xr = x + size_t(tok) * size_t(ldx);
        const uint2* q1 = reinterpret_cast<const uint2*>(q_base + (exp_row_base + size_t(row + width)) * q_row_bytes);
        const uint8_t* s1 = s_base + (exp_row_base + size_t(row + width)) * s_row_bytes;
        const float s2_g = stack.scale2 ? stack.scale2[expert * 2 + 0] : 1.0f;
        const float s2_u = stack.scale2 ? stack.scale2[expert * 2 + 1] : 1.0f;

        float ag = 0.0f, au = 0.0f;
        for (int g = lane; g < ng; g += WARP_SIZE) {
            const float4* x4 = reinterpret_cast<const float4*>(xr + g * 16);
            const float4 a0 = x4[0], a1 = x4[1], a2 = x4[2], a3 = x4[3];
            ag += dot16_e2m1_f4(q0[g], decode_e4m3_f32(s0[g]), a0, a1, a2, a3);
            au += dot16_e2m1_f4(q1[g], decode_e4m3_f32(s1[g]), a0, a1, a2, a3);
        }
        ag = warp_reduce_sum(ag) * s2_g;
        au = warp_reduce_sum(au) * s2_u;
        if (lane == 0) y[size_t(pair) * size_t(width) + row] = silu_f32(ag) * au;
    } else {
        const float* xr = x + size_t(pair) * size_t(ldx);
        const float s2 = stack.scale2 ? stack.scale2[expert] : 1.0f;
        float acc = 0.0f;
        for (int g = lane; g < ng; g += WARP_SIZE) {
            const float4* x4 = reinterpret_cast<const float4*>(xr + g * 16);
            acc += dot16_e2m1_f4(q0[g], decode_e4m3_f32(s0[g]), x4[0], x4[1], x4[2], x4[3]);
        }
        acc = warp_reduce_sum(acc) * s2;
        if (lane == 0) y[size_t(pair) * size_t(width) + row] = acc;
    }
}

// ======================================================================================
// Mission #41: Blackwell sm_120a Native NVFP4 Block-Scaled `mma.sync` MoE Micro-Kernels
// ======================================================================================
// Hardware instruction (`sm_120a`, PTX 8.7+):
//   mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
// Computes D[16x8] = (A[16x64] * SF_A) @ (B[64x8] * SF_B) + C[16x8] (4 K-blocks of 16 elements).
// Swap-AB mapping maps ModelOpt NVFP4 row-major weights W[N_out, K] directly to Matrix A (zero
// weight transpose/swizzle!) and quantized activations X[M<=8, K] to Matrix B (col-major in SMEM).
// Strictly `T >= 2` only (`0% T == 1` touch); compiles cleanly with 0 warnings on sm_80/86/89/90a/120a.

static std::atomic<int> g_moe_sm120_mma{0};
static std::atomic<int> g_moe_sm120_mma_g16{1};
static std::atomic<int> g_cached_sm_major{-1};

static inline bool is_sm120_device() {
    int maj = g_cached_sm_major.load(std::memory_order_relaxed);
    if (maj < 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            int attr = 0;
            if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
                maj = attr;
                g_cached_sm_major.store(maj, std::memory_order_relaxed);
            }
        }
    }
    return maj >= 12;
}

static __device__ __forceinline__ void mma_m16n8k64_nvf4_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    constexpr uint16_t bid_a = 0u;
    constexpr uint16_t tid_a = 0u;
    constexpr uint16_t bid_b = 0u;
    constexpr uint16_t tid_b = 0u;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13}, "
        "%14, {%15, %16}, "
        "%17, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "h"(bid_a), "h"(tid_a),
          "r"(sfb), "h"(bid_b), "h"(tid_b));
#else
    // Portable compile-time fallback for sm_80/86/89/90a (host dispatch guards on is_sm120_device()).
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
    d0 = c0; d1 = c1; d2 = c2; d3 = c3;
#endif
}

// Single-pass FP32 -> ModelOpt NVFP4 (E2M1 + UE4M3 group-16 + FP32 s2) quantizer for K = 2048.
// 1 CTA (256 threads) per row; keeps all 8 floats/thread in registers across block amax reduction.
static __global__ __launch_bounds__(256, 4) void nvfp4_moe_quant_act_e2m1_k2048_kernel(
    const float* __restrict__ x, int ldx,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, float* __restrict__ out_s2) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = tid >> 1;   // 0..127 (group of 16)
    const int half = tid & 1; // 0 => elems [0..7], 1 => elems [8..15]

    __shared__ float sm_amax[8];
    zf_pdl_wait();

    const float* xr = x + size_t(row) * size_t(ldx) + g * 16 + half * 8;
    const float4 v0 = *reinterpret_cast<const float4*>(xr);
    const float4 v1 = *reinterpret_cast<const float4*>(xr + 4);
    float my_amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    my_amax = fmaxf(my_amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));

    const float row_amax = moe_block_reduce_amax_256(my_amax, sm_amax, warp, lane);
    const float s2 = (row_amax > 1e-12f) ? (row_amax / 2688.0f) : 1.0f;
    if (tid == 0) out_s2[row] = s2;

    const float g_amax = fmaxf(my_amax, __shfl_xor_sync(FULL_MASK, my_amax, 1));
    const float sf_f = fminf(448.0f, g_amax / (6.0f * s2));
    const uint8_t sf_u8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_f, __NV_SATFINITE, __NV_E4M3));
    const float sf_q = decode_e4m3_f32(sf_u8);
    const float inv = (sf_q > 0.0f) ? (1.0f / (sf_q * s2)) : 0.0f;

    const uint32_t b0 = encode_e2m1x2_u8(v0.x * inv, v0.y * inv);
    const uint32_t b1 = encode_e2m1x2_u8(v0.z * inv, v0.w * inv);
    const uint32_t b2 = encode_e2m1x2_u8(v1.x * inv, v1.y * inv);
    const uint32_t b3 = encode_e2m1x2_u8(v1.z * inv, v1.w * inv);
    const uint32_t pack = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    *reinterpret_cast<uint32_t*>(out_q + size_t(row) * 1024u + g * 8 + half * 4) = pack;
    if (half == 0) {
        out_sf[size_t(row) * 128u + g] = sf_u8;
    }
    zf_pdl_trigger();
}

// Single-pass FP32 -> ModelOpt NVFP4 quantizer for K = 512 (1 CTA = 64 threads = 2 warps per row).
static __global__ __launch_bounds__(64, 8) void nvfp4_moe_quant_act_e2m1_k512_kernel(
    const float* __restrict__ x, int ldx,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, float* __restrict__ out_s2) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = tid >> 1;   // 0..31 (group of 16)
    const int half = tid & 1; // 0 => elems [0..7], 1 => elems [8..15]

    __shared__ float sm_amax[2];
    zf_pdl_wait();

    const float* xr = x + size_t(row) * size_t(ldx) + g * 16 + half * 8;
    const float4 v0 = *reinterpret_cast<const float4*>(xr);
    const float4 v1 = *reinterpret_cast<const float4*>(xr + 4);
    float my_amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    my_amax = fmaxf(my_amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));

    float w_amax = my_amax;
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        w_amax = fmaxf(w_amax, __shfl_down_sync(FULL_MASK, w_amax, d));
    }
    if (lane == 0) sm_amax[warp] = w_amax;
    __syncthreads();
    const float row_amax = fmaxf(sm_amax[0], sm_amax[1]);
    const float s2 = (row_amax > 1e-12f) ? (row_amax / 2688.0f) : 1.0f;
    if (tid == 0) out_s2[row] = s2;

    const float g_amax = fmaxf(my_amax, __shfl_xor_sync(FULL_MASK, my_amax, 1));
    const float sf_f = fminf(448.0f, g_amax / (6.0f * s2));
    const uint8_t sf_u8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_f, __NV_SATFINITE, __NV_E4M3));
    const float sf_q = decode_e4m3_f32(sf_u8);
    const float inv = (sf_q > 0.0f) ? (1.0f / (sf_q * s2)) : 0.0f;

    const uint32_t b0 = encode_e2m1x2_u8(v0.x * inv, v0.y * inv);
    const uint32_t b1 = encode_e2m1x2_u8(v0.z * inv, v0.w * inv);
    const uint32_t b2 = encode_e2m1x2_u8(v1.x * inv, v1.y * inv);
    const uint32_t b3 = encode_e2m1x2_u8(v1.z * inv, v1.w * inv);
    const uint32_t pack = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    *reinterpret_cast<uint32_t*>(out_q + size_t(row) * 256u + g * 8 + half * 4) = pack;
    if (half == 0) {
        out_sf[size_t(row) * 32u + g] = sf_u8;
    }
    zf_pdl_trigger();
}

// Grouped Swap-AB SM120 FP4 Tensor Core GateUp + SwiGLU (`K = 2048`, up to 8 tokens/expert per MMA tile).
// Zero-bank-conflict SMEM strides (`sm_b_q[8][260]` -> `(group*4 + tid4) % 32` bijective 32-way;
// `sm_b_sf[8][33]` -> 0 conflicts across `tid4==0` quads), `uint4` LDG.E.128 staging, and `tid4==0` sfb gating.
// 8 warps = 256 threads = 128 output rows/CTA (`4` CTAs/expert for `width = 512`, dispatched for `T >= 12`).
static __global__ __launch_bounds__(256, 3) void nvfp4_g16_moe_gateup_k2048_g8_sm120_mma(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_s2,
    int top_k, ZfExpertWeight w_gate_up,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_cnt, const int32_t* __restrict__ u_pairs,
    const int32_t* __restrict__ u_num,
    float* __restrict__ act, int width, int tiles) {
    const int u = blockIdx.x / tiles;
    const int tile = blockIdx.x % tiles;
    zf_pdl_wait();
    if (u >= *u_num) {
        zf_pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2; // 0..7
    const int tid4 = lane & 3;   // 0..3

    const int e = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];
    const int m_base = tile * 128 + warp * 16;
    const int r0 = m_base + group;
    const int r1 = r0 + 8;
    const int r_sf = m_base + group + ((tid4 & 1) << 3);

    const size_t exp_row_base = size_t(e) * size_t(w_gate_up.n);
    const uint8_t* w_data_e = static_cast<const uint8_t*>(w_gate_up.data) + exp_row_base * 1024u;
    const uint8_t* w_sf_e = static_cast<const uint8_t*>(w_gate_up.scales) + exp_row_base * 128u;
    const float g_s2 = w_gate_up.scale2 ? w_gate_up.scale2[size_t(e) * 2u + 0u] : 1.0f;
    const float u_s2 = w_gate_up.scale2 ? w_gate_up.scale2[size_t(e) * 2u + 1u] : 1.0f;

    __shared__ __align__(16) uint32_t sm_b_q[8][260];
    __shared__ uint32_t sm_b_sf[8][33];
    __shared__ float sm_b_s2[8];
    __shared__ int32_t sm_pair[8];

    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const int n_tok = (cnt - c0 < 8) ? (cnt - c0) : 8;
        if (tid < n_tok) {
            const int pair = u_pairs[off + c0 + tid];
            sm_pair[tid] = pair;
            sm_b_s2[tid] = x_s2[pair / top_k];
        }
        __syncthreads();

        // Coalesced 128-bit staging: 64 uint4/token (`<= 512` uint4 across 256 threads = <= 2 iters).
        const int total_q4 = n_tok * 64;
        for (int idx = tid; idx < total_q4; idx += 256) {
            const int c = idx >> 6;
            const int q4_i = idx & 63;
            const int tok = sm_pair[c] / top_k;
            *reinterpret_cast<uint4*>(&sm_b_q[c][q4_i * 4]) =
                *reinterpret_cast<const uint4*>(x_q + size_t(tok) * 1024u + size_t(q4_i) * 16u);
        }
        const int total_sf = n_tok * 32;
        if (tid < total_sf) {
            const int c = tid >> 5;
            const int s_i = tid & 31;
            const int tok = sm_pair[c] / top_k;
            sm_b_sf[c][s_i] = *reinterpret_cast<const uint32_t*>(x_sf + size_t(tok) * 128u + size_t(s_i) * 4u);
        }
        __syncthreads();

        if (m_base < width) {
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            const int r0_c = (r0 < width) ? r0 : (width - 1);
            const int r1_c = (r1 < width) ? r1 : (width - 1);
            const int rsf_c = (r_sf < width) ? r_sf : (width - 1);

            const uint8_t* wg_r0 = w_data_e + size_t(r0_c) * 1024u;
            const uint8_t* wg_r1 = w_data_e + size_t(r1_c) * 1024u;
            const uint8_t* wg_sf = w_sf_e + size_t(rsf_c) * 128u;
            const uint8_t* wu_r0 = w_data_e + size_t(width + r0_c) * 1024u;
            const uint8_t* wu_r1 = w_data_e + size_t(width + r1_c) * 1024u;
            const uint8_t* wu_sf = w_sf_e + size_t(width + rsf_c) * 128u;

            #pragma unroll 4
            for (int ks = 0; ks < 32; ++ks) {
                const int q_off = ks * 32 + tid4 * 4;
                const int b_idx = ks * 8 + tid4;
                const uint32_t b0 = (group < n_tok) ? sm_b_q[group][b_idx] : 0u;
                const uint32_t b1 = (group < n_tok) ? sm_b_q[group][b_idx + 4] : 0u;
                const uint32_t sfb = (tid4 == 0 && group < n_tok) ? sm_b_sf[group][ks] : 0u;

                const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off);
                const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off);
                const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off + 16);
                const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off + 16);
                const uint32_t gsfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wg_sf + ks * 4) : 0u;
                mma_m16n8k64_nvf4_f32(g0, g1, g2, g3, ga0, ga1, ga2, ga3, b0, b1, g0, g1, g2, g3, gsfa, sfb);

                const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off);
                const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off);
                const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off + 16);
                const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off + 16);
                const uint32_t usfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wu_sf + ks * 4) : 0u;
                mma_m16n8k64_nvf4_f32(u0, u1, u2, u3, ua0, ua1, ua2, ua3, b0, b1, u0, u1, u2, u3, usfa, sfb);
            }

            const int col0 = tid4 * 2;
            const int col1 = col0 + 1;
            if (r0 < width) {
                if (col0 < n_tok) {
                    const float xs = sm_b_s2[col0];
                    act[size_t(sm_pair[col0]) * size_t(width) + size_t(r0)] = silu_f32(g0 * g_s2 * xs) * (u0 * u_s2 * xs);
                }
                if (col1 < n_tok) {
                    const float xs = sm_b_s2[col1];
                    act[size_t(sm_pair[col1]) * size_t(width) + size_t(r0)] = silu_f32(g1 * g_s2 * xs) * (u1 * u_s2 * xs);
                }
            }
            if (r1 < width) {
                if (col0 < n_tok) {
                    const float xs = sm_b_s2[col0];
                    act[size_t(sm_pair[col0]) * size_t(width) + size_t(r1)] = silu_f32(g2 * g_s2 * xs) * (u2 * u_s2 * xs);
                }
                if (col1 < n_tok) {
                    const float xs = sm_b_s2[col1];
                    act[size_t(sm_pair[col1]) * size_t(width) + size_t(r1)] = silu_f32(g3 * g_s2 * xs) * (u3 * u_s2 * xs);
                }
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// Mission #49 P0: Weight-Reusing `g16` Grouped Swap-AB SM120 FP4 Tensor Core GateUp + SwiGLU (`K = 2048`).
// Stages up to 16 tokens/expert (`2x8` MMA tiles per weight load) when `cnt > 8`, halving routed-MoE
// GateUp NVFP4 weight HBM traffic during prefill (`T >= 64`). When `n_tok <= 8` (cold experts in the
// same batch), executes the exact 1x8 MMA loop with zero wasted Tensor Core ops. Zero bank conflicts
// on both `group` and `group + 8` (`sm_b_q[16][260]`, `sm_b_sf[16][33]`), pre-divided `sm_tok[16]`.
// 8 warps = 256 threads = 128 output rows/CTA (`18.9 KiB` SMEM, 3 CTAs/SM, 0 B spills on sm_120a).
static __global__ __launch_bounds__(256, 3) void nvfp4_g16_moe_gateup_k2048_g16_sm120_mma(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_s2,
    int top_k, ZfExpertWeight w_gate_up,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_cnt, const int32_t* __restrict__ u_pairs,
    const int32_t* __restrict__ u_num,
    float* __restrict__ act, int width, int tiles) {
    const int u = blockIdx.x / tiles;
    const int tile = blockIdx.x % tiles;
    zf_pdl_wait();
    if (u >= *u_num) {
        zf_pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2; // 0..7
    const int tid4 = lane & 3;   // 0..3

    const int e = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];
    const int m_base = tile * 128 + warp * 16;
    const int r0 = m_base + group;
    const int r1 = r0 + 8;
    const int r_sf = m_base + group + ((tid4 & 1) << 3);

    const size_t exp_row_base = size_t(e) * size_t(w_gate_up.n);
    const uint8_t* w_data_e = static_cast<const uint8_t*>(w_gate_up.data) + exp_row_base * 1024u;
    const uint8_t* w_sf_e = static_cast<const uint8_t*>(w_gate_up.scales) + exp_row_base * 128u;
    const float g_s2 = w_gate_up.scale2 ? w_gate_up.scale2[size_t(e) * 2u + 0u] : 1.0f;
    const float u_s2 = w_gate_up.scale2 ? w_gate_up.scale2[size_t(e) * 2u + 1u] : 1.0f;

    __shared__ __align__(16) uint32_t sm_b_q[16][260];
    __shared__ uint32_t sm_b_sf[16][33];
    __shared__ float sm_b_s2[16];
    __shared__ int32_t sm_pair[16];
    __shared__ int32_t sm_tok[16];

    const int r0_c = (r0 < width) ? r0 : (width - 1);
    const int r1_c = (r1 < width) ? r1 : (width - 1);
    const int rsf_c = (r_sf < width) ? r_sf : (width - 1);
    const uint8_t* wg_r0 = w_data_e + size_t(r0_c) * 1024u;
    const uint8_t* wg_r1 = w_data_e + size_t(r1_c) * 1024u;
    const uint8_t* wg_sf = w_sf_e + size_t(rsf_c) * 128u;
    const uint8_t* wu_r0 = w_data_e + size_t(width + r0_c) * 1024u;
    const uint8_t* wu_r1 = w_data_e + size_t(width + r1_c) * 1024u;
    const uint8_t* wu_sf = w_sf_e + size_t(width + rsf_c) * 128u;

    for (int c0 = 0; c0 < cnt; c0 += 16) {
        const int n_tok = (cnt - c0 < 16) ? (cnt - c0) : 16;
        if (tid < n_tok) {
            const int pair = u_pairs[off + c0 + tid];
            const int tok = pair / top_k;
            sm_pair[tid] = pair;
            sm_tok[tid] = tok;
            sm_b_s2[tid] = x_s2[tok];
        }
        __syncthreads();

        // Coalesced 128-bit staging: 64 uint4/token (`<= 1024` uint4 across 256 threads = <= 4 iters).
        const int total_q4 = n_tok * 64;
        for (int idx = tid; idx < total_q4; idx += 256) {
            const int c = idx >> 6;
            const int q4_i = idx & 63;
            const int tok = sm_tok[c];
            *reinterpret_cast<uint4*>(&sm_b_q[c][q4_i * 4]) =
                *reinterpret_cast<const uint4*>(x_q + size_t(tok) * 1024u + size_t(q4_i) * 16u);
        }
        const int total_sf = n_tok * 32;
        for (int idx = tid; idx < total_sf; idx += 256) {
            const int c = idx >> 5;
            const int s_i = idx & 31;
            const int tok = sm_tok[c];
            sm_b_sf[c][s_i] = *reinterpret_cast<const uint32_t*>(x_sf + size_t(tok) * 128u + size_t(s_i) * 4u);
        }
        __syncthreads();

        if (m_base < width) {
            const int col0 = tid4 * 2;
            const int col1 = col0 + 1;

            if (n_tok <= 8) {
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                #pragma unroll 4
                for (int ks = 0; ks < 32; ++ks) {
                    const int q_off = ks * 32 + tid4 * 4;
                    const int b_idx = ks * 8 + tid4;
                    const uint32_t b0 = (group < n_tok) ? sm_b_q[group][b_idx] : 0u;
                    const uint32_t b1 = (group < n_tok) ? sm_b_q[group][b_idx + 4] : 0u;
                    const uint32_t sfb = (tid4 == 0 && group < n_tok) ? sm_b_sf[group][ks] : 0u;

                    const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off);
                    const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off);
                    const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off + 16);
                    const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off + 16);
                    const uint32_t gsfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wg_sf + ks * 4) : 0u;
                    mma_m16n8k64_nvf4_f32(g0, g1, g2, g3, ga0, ga1, ga2, ga3, b0, b1, g0, g1, g2, g3, gsfa, sfb);

                    const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off);
                    const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off);
                    const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off + 16);
                    const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off + 16);
                    const uint32_t usfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wu_sf + ks * 4) : 0u;
                    mma_m16n8k64_nvf4_f32(u0, u1, u2, u3, ua0, ua1, ua2, ua3, b0, b1, u0, u1, u2, u3, usfa, sfb);
                }
                if (r0 < width) {
                    if (col0 < n_tok) {
                        const float xs = sm_b_s2[col0];
                        act[size_t(sm_pair[col0]) * size_t(width) + size_t(r0)] = silu_f32(g0 * g_s2 * xs) * (u0 * u_s2 * xs);
                    }
                    if (col1 < n_tok) {
                        const float xs = sm_b_s2[col1];
                        act[size_t(sm_pair[col1]) * size_t(width) + size_t(r0)] = silu_f32(g1 * g_s2 * xs) * (u1 * u_s2 * xs);
                    }
                }
                if (r1 < width) {
                    if (col0 < n_tok) {
                        const float xs = sm_b_s2[col0];
                        act[size_t(sm_pair[col0]) * size_t(width) + size_t(r1)] = silu_f32(g2 * g_s2 * xs) * (u2 * u_s2 * xs);
                    }
                    if (col1 < n_tok) {
                        const float xs = sm_b_s2[col1];
                        act[size_t(sm_pair[col1]) * size_t(width) + size_t(r1)] = silu_f32(g3 * g_s2 * xs) * (u3 * u_s2 * xs);
                    }
                }
            } else {
                // Weight-outer 2x8 MMA tile: each Gate and Up weight block is read ONCE and
                // multiplied against both token groups [0..7] and [8..n_tok-1].
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
                float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                float u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;
                const bool has_g1 = (group + 8 < n_tok);

                #pragma unroll 4
                for (int ks = 0; ks < 32; ++ks) {
                    const int q_off = ks * 32 + tid4 * 4;
                    const int b_idx = ks * 8 + tid4;
                    const uint32_t b0_0 = sm_b_q[group][b_idx];
                    const uint32_t b1_0 = sm_b_q[group][b_idx + 4];
                    const uint32_t sfb_0 = (tid4 == 0) ? sm_b_sf[group][ks] : 0u;
                    const uint32_t b0_1 = has_g1 ? sm_b_q[group + 8][b_idx] : 0u;
                    const uint32_t b1_1 = has_g1 ? sm_b_q[group + 8][b_idx + 4] : 0u;
                    const uint32_t sfb_1 = (tid4 == 0 && has_g1) ? sm_b_sf[group + 8][ks] : 0u;

                    const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off);
                    const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off);
                    const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off + 16);
                    const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off + 16);
                    const uint32_t gsfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wg_sf + ks * 4) : 0u;
                    mma_m16n8k64_nvf4_f32(g0, g1, g2, g3, ga0, ga1, ga2, ga3, b0_0, b1_0, g0, g1, g2, g3, gsfa, sfb_0);
                    mma_m16n8k64_nvf4_f32(g4, g5, g6, g7, ga0, ga1, ga2, ga3, b0_1, b1_1, g4, g5, g6, g7, gsfa, sfb_1);

                    const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off);
                    const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off);
                    const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off + 16);
                    const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off + 16);
                    const uint32_t usfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wu_sf + ks * 4) : 0u;
                    mma_m16n8k64_nvf4_f32(u0, u1, u2, u3, ua0, ua1, ua2, ua3, b0_0, b1_0, u0, u1, u2, u3, usfa, sfb_0);
                    mma_m16n8k64_nvf4_f32(u4, u5, u6, u7, ua0, ua1, ua2, ua3, b0_1, b1_1, u4, u5, u6, u7, usfa, sfb_1);
                }

                const int col2 = 8 + col0;
                const int col3 = 8 + col1;
                if (r0 < width) {
                    const float xs0 = sm_b_s2[col0];
                    const float xs1 = sm_b_s2[col1];
                    act[size_t(sm_pair[col0]) * size_t(width) + size_t(r0)] = silu_f32(g0 * g_s2 * xs0) * (u0 * u_s2 * xs0);
                    act[size_t(sm_pair[col1]) * size_t(width) + size_t(r0)] = silu_f32(g1 * g_s2 * xs1) * (u1 * u_s2 * xs1);
                    if (col2 < n_tok) {
                        const float xs2 = sm_b_s2[col2];
                        act[size_t(sm_pair[col2]) * size_t(width) + size_t(r0)] = silu_f32(g4 * g_s2 * xs2) * (u4 * u_s2 * xs2);
                    }
                    if (col3 < n_tok) {
                        const float xs3 = sm_b_s2[col3];
                        act[size_t(sm_pair[col3]) * size_t(width) + size_t(r0)] = silu_f32(g5 * g_s2 * xs3) * (u5 * u_s2 * xs3);
                    }
                }
                if (r1 < width) {
                    const float xs0 = sm_b_s2[col0];
                    const float xs1 = sm_b_s2[col1];
                    act[size_t(sm_pair[col0]) * size_t(width) + size_t(r1)] = silu_f32(g2 * g_s2 * xs0) * (u2 * u_s2 * xs0);
                    act[size_t(sm_pair[col1]) * size_t(width) + size_t(r1)] = silu_f32(g3 * g_s2 * xs1) * (u3 * u_s2 * xs1);
                    if (col2 < n_tok) {
                        const float xs2 = sm_b_s2[col2];
                        act[size_t(sm_pair[col2]) * size_t(width) + size_t(r1)] = silu_f32(g6 * g_s2 * xs2) * (u6 * u_s2 * xs2);
                    }
                    if (col3 < n_tok) {
                        const float xs3 = sm_b_s2[col3];
                        act[size_t(sm_pair[col3]) * size_t(width) + size_t(r1)] = silu_f32(g7 * g_s2 * xs3) * (u7 * u_s2 * xs3);
                    }
                }
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// 4-warp (`128` threads, `64` rows/CTA = `8` tiles/expert) Grouped Swap-AB SM120 GateUp for `T < 12`.
// Doubles CTA parallelism across RTX 5090's 170 SMs (`~128..448` CTAs at `T=2..8`) with 0 bank conflicts.
static __global__ __launch_bounds__(128, 4) void nvfp4_g16_moe_gateup_k2048_g8_r64_sm120_mma(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_s2,
    int top_k, ZfExpertWeight w_gate_up,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_cnt, const int32_t* __restrict__ u_pairs,
    const int32_t* __restrict__ u_num,
    float* __restrict__ act, int width, int tiles) {
    const int u = blockIdx.x / tiles;
    const int tile = blockIdx.x % tiles;
    zf_pdl_wait();
    if (u >= *u_num) {
        zf_pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    const int e = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];
    const int m_base = tile * 64 + warp * 16;
    const int r0 = m_base + group;
    const int r1 = r0 + 8;
    const int r_sf = m_base + group + ((tid4 & 1) << 3);

    const size_t exp_row_base = size_t(e) * size_t(w_gate_up.n);
    const uint8_t* w_data_e = static_cast<const uint8_t*>(w_gate_up.data) + exp_row_base * 1024u;
    const uint8_t* w_sf_e = static_cast<const uint8_t*>(w_gate_up.scales) + exp_row_base * 128u;
    const float g_s2 = w_gate_up.scale2 ? w_gate_up.scale2[size_t(e) * 2u + 0u] : 1.0f;
    const float u_s2 = w_gate_up.scale2 ? w_gate_up.scale2[size_t(e) * 2u + 1u] : 1.0f;

    __shared__ __align__(16) uint32_t sm_b_q[8][260];
    __shared__ uint32_t sm_b_sf[8][33];
    __shared__ float sm_b_s2[8];
    __shared__ int32_t sm_pair[8];

    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const int n_tok = (cnt - c0 < 8) ? (cnt - c0) : 8;
        if (tid < n_tok) {
            const int pair = u_pairs[off + c0 + tid];
            sm_pair[tid] = pair;
            sm_b_s2[tid] = x_s2[pair / top_k];
        }
        __syncthreads();

        const int total_q4 = n_tok * 64;
        for (int idx = tid; idx < total_q4; idx += 128) {
            const int c = idx >> 6;
            const int q4_i = idx & 63;
            const int tok = sm_pair[c] / top_k;
            *reinterpret_cast<uint4*>(&sm_b_q[c][q4_i * 4]) =
                *reinterpret_cast<const uint4*>(x_q + size_t(tok) * 1024u + size_t(q4_i) * 16u);
        }
        const int total_sf = n_tok * 32;
        for (int idx = tid; idx < total_sf; idx += 128) {
            const int c = idx >> 5;
            const int s_i = idx & 31;
            const int tok = sm_pair[c] / top_k;
            sm_b_sf[c][s_i] = *reinterpret_cast<const uint32_t*>(x_sf + size_t(tok) * 128u + size_t(s_i) * 4u);
        }
        __syncthreads();

        if (m_base < width) {
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            const int r0_c = (r0 < width) ? r0 : (width - 1);
            const int r1_c = (r1 < width) ? r1 : (width - 1);
            const int rsf_c = (r_sf < width) ? r_sf : (width - 1);

            const uint8_t* wg_r0 = w_data_e + size_t(r0_c) * 1024u;
            const uint8_t* wg_r1 = w_data_e + size_t(r1_c) * 1024u;
            const uint8_t* wg_sf = w_sf_e + size_t(rsf_c) * 128u;
            const uint8_t* wu_r0 = w_data_e + size_t(width + r0_c) * 1024u;
            const uint8_t* wu_r1 = w_data_e + size_t(width + r1_c) * 1024u;
            const uint8_t* wu_sf = w_sf_e + size_t(width + rsf_c) * 128u;

            #pragma unroll 4
            for (int ks = 0; ks < 32; ++ks) {
                const int q_off = ks * 32 + tid4 * 4;
                const int b_idx = ks * 8 + tid4;
                const uint32_t b0 = (group < n_tok) ? sm_b_q[group][b_idx] : 0u;
                const uint32_t b1 = (group < n_tok) ? sm_b_q[group][b_idx + 4] : 0u;
                const uint32_t sfb = (tid4 == 0 && group < n_tok) ? sm_b_sf[group][ks] : 0u;

                const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off);
                const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off);
                const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off + 16);
                const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off + 16);
                const uint32_t gsfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wg_sf + ks * 4) : 0u;
                mma_m16n8k64_nvf4_f32(g0, g1, g2, g3, ga0, ga1, ga2, ga3, b0, b1, g0, g1, g2, g3, gsfa, sfb);

                const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off);
                const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off);
                const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off + 16);
                const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off + 16);
                const uint32_t usfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wu_sf + ks * 4) : 0u;
                mma_m16n8k64_nvf4_f32(u0, u1, u2, u3, ua0, ua1, ua2, ua3, b0, b1, u0, u1, u2, u3, usfa, sfb);
            }

            const int col0 = tid4 * 2;
            const int col1 = col0 + 1;
            if (r0 < width) {
                if (col0 < n_tok) {
                    const float xs = sm_b_s2[col0];
                    act[size_t(sm_pair[col0]) * size_t(width) + size_t(r0)] = silu_f32(g0 * g_s2 * xs) * (u0 * u_s2 * xs);
                }
                if (col1 < n_tok) {
                    const float xs = sm_b_s2[col1];
                    act[size_t(sm_pair[col1]) * size_t(width) + size_t(r0)] = silu_f32(g1 * g_s2 * xs) * (u1 * u_s2 * xs);
                }
            }
            if (r1 < width) {
                if (col0 < n_tok) {
                    const float xs = sm_b_s2[col0];
                    act[size_t(sm_pair[col0]) * size_t(width) + size_t(r1)] = silu_f32(g2 * g_s2 * xs) * (u2 * u_s2 * xs);
                }
                if (col1 < n_tok) {
                    const float xs = sm_b_s2[col1];
                    act[size_t(sm_pair[col1]) * size_t(width) + size_t(r1)] = silu_f32(g3 * g_s2 * xs) * (u3 * u_s2 * xs);
                }
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// Grouped Swap-AB SM120 FP4 Tensor Core Down (`K = 512`, up to 8 pairs/expert per MMA tile).
// Zero-bank-conflict SMEM strides (`sm_b_q[8][68]`, `sm_b_sf[8][9]`), `uint4` staging, `tid4==0` sfb gating.
// 8 warps = 256 threads = 128 output rows/CTA (`16` CTAs/expert for `width = 2048`).
static __global__ __launch_bounds__(256, 4) void nvfp4_g16_moe_down_k512_g8_sm120_mma(
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_s2,
    ZfExpertWeight w_down,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_cnt, const int32_t* __restrict__ u_pairs,
    const int32_t* __restrict__ u_num,
    float* __restrict__ out_pairs, int width, int tiles) {
    const int u = blockIdx.x / tiles;
    const int tile = blockIdx.x % tiles;
    zf_pdl_wait();
    if (u >= *u_num) {
        zf_pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    const int e = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];
    const int m_base = tile * 128 + warp * 16;
    const int r0 = m_base + group;
    const int r1 = r0 + 8;
    const int r_sf = m_base + group + ((tid4 & 1) << 3);

    const size_t exp_row_base = size_t(e) * size_t(w_down.n);
    const uint8_t* w_data_e = static_cast<const uint8_t*>(w_down.data) + exp_row_base * 256u;
    const uint8_t* w_sf_e = static_cast<const uint8_t*>(w_down.scales) + exp_row_base * 32u;
    const float w_s2 = w_down.scale2 ? w_down.scale2[e] : 1.0f;

    __shared__ __align__(16) uint32_t sm_b_q[8][68];
    __shared__ uint32_t sm_b_sf[8][9];
    __shared__ float sm_b_s2[8];
    __shared__ int32_t sm_pair[8];

    for (int c0 = 0; c0 < cnt; c0 += 8) {
        const int n_tok = (cnt - c0 < 8) ? (cnt - c0) : 8;
        if (tid < n_tok) {
            const int pair = u_pairs[off + c0 + tid];
            sm_pair[tid] = pair;
            sm_b_s2[tid] = act_s2[pair];
        }
        __syncthreads();

        // Single-pass 128-bit staging: 16 uint4/pair (`<= 128` uint4 total across 256 threads).
        const int total_q4 = n_tok * 16;
        if (tid < total_q4) {
            const int c = tid >> 4;
            const int q4_i = tid & 15;
            *reinterpret_cast<uint4*>(&sm_b_q[c][q4_i * 4]) =
                *reinterpret_cast<const uint4*>(act_q + size_t(sm_pair[c]) * 256u + size_t(q4_i) * 16u);
        }
        const int total_sf = n_tok * 8;
        if (tid < total_sf) {
            const int c = tid >> 3;
            const int s_i = tid & 7;
            sm_b_sf[c][s_i] = *reinterpret_cast<const uint32_t*>(act_sf + size_t(sm_pair[c]) * 32u + size_t(s_i) * 4u);
        }
        __syncthreads();

        if (m_base < width) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const int r0_c = (r0 < width) ? r0 : (width - 1);
            const int r1_c = (r1 < width) ? r1 : (width - 1);
            const int rsf_c = (r_sf < width) ? r_sf : (width - 1);
            const uint8_t* wr0 = w_data_e + size_t(r0_c) * 256u;
            const uint8_t* wr1 = w_data_e + size_t(r1_c) * 256u;
            const uint8_t* wsf = w_sf_e + size_t(rsf_c) * 32u;

            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int q_off = ks * 32 + tid4 * 4;
                const int b_idx = ks * 8 + tid4;
                const uint32_t b0 = (group < n_tok) ? sm_b_q[group][b_idx] : 0u;
                const uint32_t b1 = (group < n_tok) ? sm_b_q[group][b_idx + 4] : 0u;
                const uint32_t sfb = (tid4 == 0 && group < n_tok) ? sm_b_sf[group][ks] : 0u;

                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wr0 + q_off);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wr1 + q_off);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wr0 + q_off + 16);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wr1 + q_off + 16);
                const uint32_t sfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wsf + ks * 4) : 0u;
                mma_m16n8k64_nvf4_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
            }

            const int col0 = tid4 * 2;
            const int col1 = col0 + 1;
            if (r0 < width) {
                if (col0 < n_tok) out_pairs[size_t(sm_pair[col0]) * size_t(width) + size_t(r0)] = d0 * w_s2 * sm_b_s2[col0];
                if (col1 < n_tok) out_pairs[size_t(sm_pair[col1]) * size_t(width) + size_t(r0)] = d1 * w_s2 * sm_b_s2[col1];
            }
            if (r1 < width) {
                if (col0 < n_tok) out_pairs[size_t(sm_pair[col0]) * size_t(width) + size_t(r1)] = d2 * w_s2 * sm_b_s2[col0];
                if (col1 < n_tok) out_pairs[size_t(sm_pair[col1]) * size_t(width) + size_t(r1)] = d3 * w_s2 * sm_b_s2[col1];
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// Mission #49 P0: Multi-Group Weight-Reusing (`g16`..`g32`) Grouped Swap-AB SM120 FP4 Tensor Core Down (`K = 512`).
// Stages up to 32 pairs/expert (`sm_b_q[32][68]`, `sm_b_sf[32][9]`, `10.1 KiB` SMEM, 0 bank conflicts across all
// 4 groups) and dynamically dispatches 1x8 (`n_tok <= 8`), 2x8 (`9..16`), or 4x8 (`17..32`) MMA tiles per
// single weight load, cutting routed-MoE Down HBM weight reads by 2x-4x on hot prefill experts while holding
// <= 16 accumulator floats (`4 CTAs/SM`, `0 B` spills on sm_120a).
static __global__ __launch_bounds__(256, 4) void nvfp4_g16_moe_down_k512_g16_sm120_mma(
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_s2,
    ZfExpertWeight w_down,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_off,
    const int32_t* __restrict__ u_cnt, const int32_t* __restrict__ u_pairs,
    const int32_t* __restrict__ u_num,
    float* __restrict__ out_pairs, int width, int tiles) {
    const int u = blockIdx.x / tiles;
    const int tile = blockIdx.x % tiles;
    zf_pdl_wait();
    if (u >= *u_num) {
        zf_pdl_trigger();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    const int e = u_exp[u];
    const int off = u_off[u];
    const int cnt = u_cnt[u];
    const int m_base = tile * 128 + warp * 16;
    const int r0 = m_base + group;
    const int r1 = r0 + 8;
    const int r_sf = m_base + group + ((tid4 & 1) << 3);

    const size_t exp_row_base = size_t(e) * size_t(w_down.n);
    const uint8_t* w_data_e = static_cast<const uint8_t*>(w_down.data) + exp_row_base * 256u;
    const uint8_t* w_sf_e = static_cast<const uint8_t*>(w_down.scales) + exp_row_base * 32u;
    const float w_s2 = w_down.scale2 ? w_down.scale2[e] : 1.0f;

    __shared__ __align__(16) uint32_t sm_b_q[32][68];
    __shared__ uint32_t sm_b_sf[32][9];
    __shared__ float sm_b_s2[32];
    __shared__ int32_t sm_pair[32];

    const int r0_c = (r0 < width) ? r0 : (width - 1);
    const int r1_c = (r1 < width) ? r1 : (width - 1);
    const int rsf_c = (r_sf < width) ? r_sf : (width - 1);
    const uint8_t* wr0 = w_data_e + size_t(r0_c) * 256u;
    const uint8_t* wr1 = w_data_e + size_t(r1_c) * 256u;
    const uint8_t* wsf = w_sf_e + size_t(rsf_c) * 32u;

    for (int c0 = 0; c0 < cnt; c0 += 32) {
        const int n_tok = (cnt - c0 < 32) ? (cnt - c0) : 32;
        if (tid < n_tok) {
            const int pair = u_pairs[off + c0 + tid];
            sm_pair[tid] = pair;
            sm_b_s2[tid] = act_s2[pair];
        }
        __syncthreads();

        // Coalesced 128-bit staging: 16 uint4/pair (`<= 512` uint4 across 256 threads = <= 2 iters).
        const int total_q4 = n_tok * 16;
        for (int idx = tid; idx < total_q4; idx += 256) {
            const int c = idx >> 4;
            const int q4_i = idx & 15;
            *reinterpret_cast<uint4*>(&sm_b_q[c][q4_i * 4]) =
                *reinterpret_cast<const uint4*>(act_q + size_t(sm_pair[c]) * 256u + size_t(q4_i) * 16u);
        }
        const int total_sf = n_tok * 8;
        if (tid < total_sf) {
            const int c = tid >> 3;
            const int s_i = tid & 7;
            sm_b_sf[c][s_i] = *reinterpret_cast<const uint32_t*>(act_sf + size_t(sm_pair[c]) * 32u + size_t(s_i) * 4u);
        }
        __syncthreads();

        if (m_base < width) {
            const int col0 = tid4 * 2;
            const int col1 = col0 + 1;

            if (n_tok <= 8) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int q_off = ks * 32 + tid4 * 4;
                    const int b_idx = ks * 8 + tid4;
                    const uint32_t b0 = (group < n_tok) ? sm_b_q[group][b_idx] : 0u;
                    const uint32_t b1 = (group < n_tok) ? sm_b_q[group][b_idx + 4] : 0u;
                    const uint32_t sfb = (tid4 == 0 && group < n_tok) ? sm_b_sf[group][ks] : 0u;

                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wr0 + q_off);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wr1 + q_off);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wr0 + q_off + 16);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wr1 + q_off + 16);
                    const uint32_t sfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wsf + ks * 4) : 0u;
                    mma_m16n8k64_nvf4_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
                }
                if (r0 < width) {
                    if (col0 < n_tok) out_pairs[size_t(sm_pair[col0]) * size_t(width) + size_t(r0)] = d0 * w_s2 * sm_b_s2[col0];
                    if (col1 < n_tok) out_pairs[size_t(sm_pair[col1]) * size_t(width) + size_t(r0)] = d1 * w_s2 * sm_b_s2[col1];
                }
                if (r1 < width) {
                    if (col0 < n_tok) out_pairs[size_t(sm_pair[col0]) * size_t(width) + size_t(r1)] = d2 * w_s2 * sm_b_s2[col0];
                    if (col1 < n_tok) out_pairs[size_t(sm_pair[col1]) * size_t(width) + size_t(r1)] = d3 * w_s2 * sm_b_s2[col1];
                }
            } else if (n_tok <= 16) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                const bool has_g1 = (group + 8 < n_tok);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int q_off = ks * 32 + tid4 * 4;
                    const int b_idx = ks * 8 + tid4;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wr0 + q_off);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wr1 + q_off);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wr0 + q_off + 16);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wr1 + q_off + 16);
                    const uint32_t sfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wsf + ks * 4) : 0u;

                    const uint32_t b0_0 = sm_b_q[group][b_idx];
                    const uint32_t b1_0 = sm_b_q[group][b_idx + 4];
                    const uint32_t sfb_0 = (tid4 == 0) ? sm_b_sf[group][ks] : 0u;
                    mma_m16n8k64_nvf4_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0_0, b1_0, d0, d1, d2, d3, sfa, sfb_0);

                    const uint32_t b0_1 = has_g1 ? sm_b_q[group + 8][b_idx] : 0u;
                    const uint32_t b1_1 = has_g1 ? sm_b_q[group + 8][b_idx + 4] : 0u;
                    const uint32_t sfb_1 = (tid4 == 0 && has_g1) ? sm_b_sf[group + 8][ks] : 0u;
                    mma_m16n8k64_nvf4_f32(d4, d5, d6, d7, a0, a1, a2, a3, b0_1, b1_1, d4, d5, d6, d7, sfa, sfb_1);
                }
                const int col2 = 8 + col0;
                const int col3 = 8 + col1;
                if (r0 < width) {
                    out_pairs[size_t(sm_pair[col0]) * size_t(width) + size_t(r0)] = d0 * w_s2 * sm_b_s2[col0];
                    out_pairs[size_t(sm_pair[col1]) * size_t(width) + size_t(r0)] = d1 * w_s2 * sm_b_s2[col1];
                    if (col2 < n_tok) out_pairs[size_t(sm_pair[col2]) * size_t(width) + size_t(r0)] = d4 * w_s2 * sm_b_s2[col2];
                    if (col3 < n_tok) out_pairs[size_t(sm_pair[col3]) * size_t(width) + size_t(r0)] = d5 * w_s2 * sm_b_s2[col3];
                }
                if (r1 < width) {
                    out_pairs[size_t(sm_pair[col0]) * size_t(width) + size_t(r1)] = d2 * w_s2 * sm_b_s2[col0];
                    out_pairs[size_t(sm_pair[col1]) * size_t(width) + size_t(r1)] = d3 * w_s2 * sm_b_s2[col1];
                    if (col2 < n_tok) out_pairs[size_t(sm_pair[col2]) * size_t(width) + size_t(r1)] = d6 * w_s2 * sm_b_s2[col2];
                    if (col3 < n_tok) out_pairs[size_t(sm_pair[col3]) * size_t(width) + size_t(r1)] = d7 * w_s2 * sm_b_s2[col3];
                }
            } else {
                // 4x8 weight-outer tile (`n_tok in 17..=32`): 1 weight load feeds 4 MMA tiles (4x HBM reuse).
                float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
                float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;
                float d20 = 0.0f, d21 = 0.0f, d22 = 0.0f, d23 = 0.0f;
                float d30 = 0.0f, d31 = 0.0f, d32 = 0.0f, d33 = 0.0f;
                const bool has_g2 = (group + 16 < n_tok);
                const bool has_g3 = (group + 24 < n_tok);
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int q_off = ks * 32 + tid4 * 4;
                    const int b_idx = ks * 8 + tid4;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wr0 + q_off);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wr1 + q_off);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wr0 + q_off + 16);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wr1 + q_off + 16);
                    const uint32_t sfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wsf + ks * 4) : 0u;

                    {
                        const uint32_t b0 = sm_b_q[group][b_idx];
                        const uint32_t b1 = sm_b_q[group][b_idx + 4];
                        const uint32_t sfb = (tid4 == 0) ? sm_b_sf[group][ks] : 0u;
                        mma_m16n8k64_nvf4_f32(d00, d01, d02, d03, a0, a1, a2, a3, b0, b1, d00, d01, d02, d03, sfa, sfb);
                    }
                    {
                        const uint32_t b0 = sm_b_q[group + 8][b_idx];
                        const uint32_t b1 = sm_b_q[group + 8][b_idx + 4];
                        const uint32_t sfb = (tid4 == 0) ? sm_b_sf[group + 8][ks] : 0u;
                        mma_m16n8k64_nvf4_f32(d10, d11, d12, d13, a0, a1, a2, a3, b0, b1, d10, d11, d12, d13, sfa, sfb);
                    }
                    {
                        const uint32_t b0 = has_g2 ? sm_b_q[group + 16][b_idx] : 0u;
                        const uint32_t b1 = has_g2 ? sm_b_q[group + 16][b_idx + 4] : 0u;
                        const uint32_t sfb = (tid4 == 0 && has_g2) ? sm_b_sf[group + 16][ks] : 0u;
                        mma_m16n8k64_nvf4_f32(d20, d21, d22, d23, a0, a1, a2, a3, b0, b1, d20, d21, d22, d23, sfa, sfb);
                    }
                    {
                        const uint32_t b0 = has_g3 ? sm_b_q[group + 24][b_idx] : 0u;
                        const uint32_t b1 = has_g3 ? sm_b_q[group + 24][b_idx + 4] : 0u;
                        const uint32_t sfb = (tid4 == 0 && has_g3) ? sm_b_sf[group + 24][ks] : 0u;
                        mma_m16n8k64_nvf4_f32(d30, d31, d32, d33, a0, a1, a2, a3, b0, b1, d30, d31, d32, d33, sfa, sfb);
                    }
                }
                const int col2 = 8 + col0, col3 = 8 + col1;
                const int col4 = 16 + col0, col5 = 16 + col1;
                const int col6 = 24 + col0, col7 = 24 + col1;
                if (r0 < width) {
                    out_pairs[size_t(sm_pair[col0]) * size_t(width) + size_t(r0)] = d00 * w_s2 * sm_b_s2[col0];
                    out_pairs[size_t(sm_pair[col1]) * size_t(width) + size_t(r0)] = d01 * w_s2 * sm_b_s2[col1];
                    out_pairs[size_t(sm_pair[col2]) * size_t(width) + size_t(r0)] = d10 * w_s2 * sm_b_s2[col2];
                    out_pairs[size_t(sm_pair[col3]) * size_t(width) + size_t(r0)] = d11 * w_s2 * sm_b_s2[col3];
                    if (col4 < n_tok) out_pairs[size_t(sm_pair[col4]) * size_t(width) + size_t(r0)] = d20 * w_s2 * sm_b_s2[col4];
                    if (col5 < n_tok) out_pairs[size_t(sm_pair[col5]) * size_t(width) + size_t(r0)] = d21 * w_s2 * sm_b_s2[col5];
                    if (col6 < n_tok) out_pairs[size_t(sm_pair[col6]) * size_t(width) + size_t(r0)] = d30 * w_s2 * sm_b_s2[col6];
                    if (col7 < n_tok) out_pairs[size_t(sm_pair[col7]) * size_t(width) + size_t(r0)] = d31 * w_s2 * sm_b_s2[col7];
                }
                if (r1 < width) {
                    out_pairs[size_t(sm_pair[col0]) * size_t(width) + size_t(r1)] = d02 * w_s2 * sm_b_s2[col0];
                    out_pairs[size_t(sm_pair[col1]) * size_t(width) + size_t(r1)] = d03 * w_s2 * sm_b_s2[col1];
                    out_pairs[size_t(sm_pair[col2]) * size_t(width) + size_t(r1)] = d12 * w_s2 * sm_b_s2[col2];
                    out_pairs[size_t(sm_pair[col3]) * size_t(width) + size_t(r1)] = d13 * w_s2 * sm_b_s2[col3];
                    if (col4 < n_tok) out_pairs[size_t(sm_pair[col4]) * size_t(width) + size_t(r1)] = d22 * w_s2 * sm_b_s2[col4];
                    if (col5 < n_tok) out_pairs[size_t(sm_pair[col5]) * size_t(width) + size_t(r1)] = d23 * w_s2 * sm_b_s2[col5];
                    if (col6 < n_tok) out_pairs[size_t(sm_pair[col6]) * size_t(width) + size_t(r1)] = d32 * w_s2 * sm_b_s2[col6];
                    if (col7 < n_tok) out_pairs[size_t(sm_pair[col7]) * size_t(width) + size_t(r1)] = d33 * w_s2 * sm_b_s2[col7];
                }
            }
        }
        __syncthreads();
    }
    zf_pdl_trigger();
}

// High-occupancy tile-parallel ungrouped SM120 FP4 Tensor Core GateUp (`K = 2048`, `T = 2..3`, zero group_experts).
// 4 warps = 128 threads = 64 output rows/CTA (`8` CTAs/pair -> `128..192` CTAs at `T=2..3`). SMEM = 1.2 KiB.
static __global__ __launch_bounds__(128, 6) void nvfp4_g16_moe_gateup_k2048_ungrouped_r64_sm120_mma(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_s2,
    const int32_t* __restrict__ topk_idx, int top_k, ZfExpertWeight w_gate_up,
    float* __restrict__ act, int width, int tiles) {
    const int pair = blockIdx.x / tiles;
    const int tile = blockIdx.x % tiles;
    const int tok = pair / top_k;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ __align__(16) uint32_t sm_x_q[256];
    __shared__ uint32_t sm_x_sf[32];

    zf_pdl_wait();
    if (tid < 64) {
        *reinterpret_cast<uint4*>(&sm_x_q[tid * 4]) =
            *reinterpret_cast<const uint4*>(x_q + size_t(tok) * 1024u + size_t(tid) * 16u);
    }
    if (tid < 32) {
        sm_x_sf[tid] = *reinterpret_cast<const uint32_t*>(x_sf + size_t(tok) * 128u + size_t(tid) * 4u);
    }
    __syncthreads();

    const int m_base = tile * 64 + warp * 16;
    if (m_base < width) {
        const int e = topk_idx[pair];
        const int r0 = m_base + group;
        const int r1 = r0 + 8;
        const int r_sf = m_base + group + ((tid4 & 1) << 3);
        const int r0_c = (r0 < width) ? r0 : (width - 1);
        const int r1_c = (r1 < width) ? r1 : (width - 1);
        const int rsf_c = (r_sf < width) ? r_sf : (width - 1);

        const size_t exp_row_base = size_t(e) * size_t(w_gate_up.n);
        const uint8_t* w_data_e = static_cast<const uint8_t*>(w_gate_up.data) + exp_row_base * 1024u;
        const uint8_t* w_sf_e = static_cast<const uint8_t*>(w_gate_up.scales) + exp_row_base * 128u;
        const float xs = x_s2[tok];
        const float g_s2 = (w_gate_up.scale2 ? w_gate_up.scale2[size_t(e) * 2u + 0u] : 1.0f) * xs;
        const float u_s2 = (w_gate_up.scale2 ? w_gate_up.scale2[size_t(e) * 2u + 1u] : 1.0f) * xs;

        const uint8_t* wg_r0 = w_data_e + size_t(r0_c) * 1024u;
        const uint8_t* wg_r1 = w_data_e + size_t(r1_c) * 1024u;
        const uint8_t* wg_sf = w_sf_e + size_t(rsf_c) * 128u;
        const uint8_t* wu_r0 = w_data_e + size_t(width + r0_c) * 1024u;
        const uint8_t* wu_r1 = w_data_e + size_t(width + r1_c) * 1024u;
        const uint8_t* wu_sf = w_sf_e + size_t(width + rsf_c) * 128u;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        #pragma unroll 4
        for (int ks = 0; ks < 32; ++ks) {
            const int q_off = ks * 32 + tid4 * 4;
            const int b_idx = ks * 8 + tid4;
            const uint32_t b0 = (group == 0) ? sm_x_q[b_idx] : 0u;
            const uint32_t b1 = (group == 0) ? sm_x_q[b_idx + 4] : 0u;
            const uint32_t sfb = (lane == 0) ? sm_x_sf[ks] : 0u;

            const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off);
            const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off);
            const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off + 16);
            const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off + 16);
            const uint32_t gsfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wg_sf + ks * 4) : 0u;
            mma_m16n8k64_nvf4_f32(g0, g1, g2, g3, ga0, ga1, ga2, ga3, b0, b1, g0, g1, g2, g3, gsfa, sfb);

            const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off);
            const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off);
            const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off + 16);
            const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off + 16);
            const uint32_t usfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wu_sf + ks * 4) : 0u;
            mma_m16n8k64_nvf4_f32(u0, u1, u2, u3, ua0, ua1, ua2, ua3, b0, b1, u0, u1, u2, u3, usfa, sfb);
        }

        if (tid4 == 0) {
            if (r0 < width) act[size_t(pair) * size_t(width) + size_t(r0)] = silu_f32(g0 * g_s2) * (u0 * u_s2);
            if (r1 < width) act[size_t(pair) * size_t(width) + size_t(r1)] = silu_f32(g2 * g_s2) * (u2 * u_s2);
        }
    }
    zf_pdl_trigger();
}

// High-occupancy tile-parallel ungrouped SM120 FP4 Tensor Core Down (`K = 512`, `T = 2..3`, zero group_experts).
// 8 warps = 256 threads = 128 output rows/CTA (`16` CTAs/pair -> `256..384` CTAs at `T=2..3`). SMEM = 0.3 KiB.
static __global__ __launch_bounds__(256, 4) void nvfp4_g16_moe_down_k512_ungrouped_r128_sm120_mma(
    const uint8_t* __restrict__ act_q, const uint8_t* __restrict__ act_sf, const float* __restrict__ act_s2,
    const int32_t* __restrict__ topk_idx, ZfExpertWeight w_down,
    float* __restrict__ out_pairs, int width, int tiles) {
    const int pair = blockIdx.x / tiles;
    const int tile = blockIdx.x % tiles;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ __align__(16) uint32_t sm_a_q[64];
    __shared__ uint32_t sm_a_sf[8];

    zf_pdl_wait();
    if (tid < 16) {
        *reinterpret_cast<uint4*>(&sm_a_q[tid * 4]) =
            *reinterpret_cast<const uint4*>(act_q + size_t(pair) * 256u + size_t(tid) * 16u);
    }
    if (tid < 8) {
        sm_a_sf[tid] = *reinterpret_cast<const uint32_t*>(act_sf + size_t(pair) * 32u + size_t(tid) * 4u);
    }
    __syncthreads();

    const int m_base = tile * 128 + warp * 16;
    if (m_base < width) {
        const int e = topk_idx[pair];
        const int r0 = m_base + group;
        const int r1 = r0 + 8;
        const int r_sf = m_base + group + ((tid4 & 1) << 3);
        const int r0_c = (r0 < width) ? r0 : (width - 1);
        const int r1_c = (r1 < width) ? r1 : (width - 1);
        const int rsf_c = (r_sf < width) ? r_sf : (width - 1);

        const size_t exp_row_base = size_t(e) * size_t(w_down.n);
        const uint8_t* w_data_e = static_cast<const uint8_t*>(w_down.data) + exp_row_base * 256u;
        const uint8_t* w_sf_e = static_cast<const uint8_t*>(w_down.scales) + exp_row_base * 32u;
        const float s_tot = (w_down.scale2 ? w_down.scale2[e] : 1.0f) * act_s2[pair];

        const uint8_t* wr0 = w_data_e + size_t(r0_c) * 256u;
        const uint8_t* wr1 = w_data_e + size_t(r1_c) * 256u;
        const uint8_t* wsf = w_sf_e + size_t(rsf_c) * 32u;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int q_off = ks * 32 + tid4 * 4;
            const int b_idx = ks * 8 + tid4;
            const uint32_t b0 = (group == 0) ? sm_a_q[b_idx] : 0u;
            const uint32_t b1 = (group == 0) ? sm_a_q[b_idx + 4] : 0u;
            const uint32_t sfb = (lane == 0) ? sm_a_sf[ks] : 0u;

            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wr0 + q_off);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wr1 + q_off);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wr0 + q_off + 16);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wr1 + q_off + 16);
            const uint32_t sfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wsf + ks * 4) : 0u;
            mma_m16n8k64_nvf4_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
        }

        if (tid4 == 0) {
            if (r0 < width) out_pairs[size_t(pair) * size_t(width) + size_t(r0)] = d0 * s_tot;
            if (r1 < width) out_pairs[size_t(pair) * size_t(width) + size_t(r1)] = d2 * s_tot;
        }
    }
    zf_pdl_trigger();
}

// 1-Launch Fused Direct SM120 FP4 Tensor Core MoE (`GateUp + SwiGLU + in-SMEM E2M1 Quant + Down`).
// Kept for ABI/compatibility; low-T runtime routes through high-occupancy tiled ungrouped SM120 MMA above.
static __global__ __launch_bounds__(256, 4) void nvfp4_g16_moe_fused_direct_k2048_i512_sm120_mma(
    const uint8_t* __restrict__ x_q, const uint8_t* __restrict__ x_sf, const float* __restrict__ x_s2,
    const int32_t* __restrict__ topk_idx, int top_k,
    ZfExpertWeight w_gate_up, ZfExpertWeight w_down,
    float* __restrict__ out_pairs) {
    const int pair = blockIdx.x;
    const int tok = pair / top_k;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int tid4 = lane & 3;

    __shared__ __align__(16) uint32_t sm_x_q[256];
    __shared__ uint32_t sm_x_sf[32];
    __shared__ float sm_mid_f32[512];
    __shared__ float sm_amax[8];
    __shared__ __align__(16) uint32_t sm_mid_q[64];
    __shared__ uint32_t sm_mid_sf[8];

    zf_pdl_wait();
    const int e = topk_idx[pair];

    if (tid < 64) {
        *reinterpret_cast<uint4*>(&sm_x_q[tid * 4]) =
            *reinterpret_cast<const uint4*>(x_q + size_t(tok) * 1024u + size_t(tid) * 16u);
    }
    if (tid < 32) {
        sm_x_sf[tid] = *reinterpret_cast<const uint32_t*>(x_sf + size_t(tok) * 128u + size_t(tid) * 4u);
    }
    __syncthreads();

    const float xs = x_s2[tok];
    const size_t gu_row_base = size_t(e) * size_t(w_gate_up.n);
    const uint8_t* wgu_data = static_cast<const uint8_t*>(w_gate_up.data) + gu_row_base * 1024u;
    const uint8_t* wgu_sf = static_cast<const uint8_t*>(w_gate_up.scales) + gu_row_base * 128u;
    const float g_s2 = (w_gate_up.scale2 ? w_gate_up.scale2[size_t(e) * 2u + 0u] : 1.0f) * xs;
    const float u_s2 = (w_gate_up.scale2 ? w_gate_up.scale2[size_t(e) * 2u + 1u] : 1.0f) * xs;

    for (int it = 0; it < 4; ++it) {
        const int m_base = it * 128 + warp * 16;
        const int r0 = m_base + group;
        const int r1 = r0 + 8;
        const int r_sf = m_base + group + ((tid4 & 1) << 3);

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        const uint8_t* wg_r0 = wgu_data + size_t(r0) * 1024u;
        const uint8_t* wg_r1 = wgu_data + size_t(r1) * 1024u;
        const uint8_t* wg_sf = wgu_sf + size_t(r_sf) * 128u;
        const uint8_t* wu_r0 = wgu_data + size_t(512 + r0) * 1024u;
        const uint8_t* wu_r1 = wgu_data + size_t(512 + r1) * 1024u;
        const uint8_t* wu_sf = wgu_sf + size_t(512 + r_sf) * 128u;

        #pragma unroll 4
        for (int ks = 0; ks < 32; ++ks) {
            const int q_off = ks * 32 + tid4 * 4;
            const int b_idx = ks * 8 + tid4;
            const uint32_t b0 = (group == 0) ? sm_x_q[b_idx] : 0u;
            const uint32_t b1 = (group == 0) ? sm_x_q[b_idx + 4] : 0u;
            const uint32_t sfb = (lane == 0) ? sm_x_sf[ks] : 0u;

            const uint32_t ga0 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off);
            const uint32_t ga1 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off);
            const uint32_t ga2 = *reinterpret_cast<const uint32_t*>(wg_r0 + q_off + 16);
            const uint32_t ga3 = *reinterpret_cast<const uint32_t*>(wg_r1 + q_off + 16);
            const uint32_t gsfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wg_sf + ks * 4) : 0u;
            mma_m16n8k64_nvf4_f32(g0, g1, g2, g3, ga0, ga1, ga2, ga3, b0, b1, g0, g1, g2, g3, gsfa, sfb);

            const uint32_t ua0 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off);
            const uint32_t ua1 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off);
            const uint32_t ua2 = *reinterpret_cast<const uint32_t*>(wu_r0 + q_off + 16);
            const uint32_t ua3 = *reinterpret_cast<const uint32_t*>(wu_r1 + q_off + 16);
            const uint32_t usfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wu_sf + ks * 4) : 0u;
            mma_m16n8k64_nvf4_f32(u0, u1, u2, u3, ua0, ua1, ua2, ua3, b0, b1, u0, u1, u2, u3, usfa, sfb);
        }

        if (tid4 == 0) {
            sm_mid_f32[r0] = silu_f32(g0 * g_s2) * (u0 * u_s2);
            sm_mid_f32[r1] = silu_f32(g2 * g_s2) * (u2 * u_s2);
        }
    }
    __syncthreads();

    const float m_a = fabsf(sm_mid_f32[tid * 2]);
    const float m_b = fabsf(sm_mid_f32[tid * 2 + 1]);
    const float mid_amax = moe_block_reduce_amax_256(fmaxf(m_a, m_b), sm_amax, warp, lane);
    const float mid_s2 = (mid_amax > 1e-12f) ? (mid_amax / 2688.0f) : 1.0f;

    if (tid < 64) {
        const int g = tid >> 1;
        const int half = tid & 1;
        const float* mp = sm_mid_f32 + g * 16 + half * 8;
        const float4 v0 = *reinterpret_cast<const float4*>(mp);
        const float4 v1 = *reinterpret_cast<const float4*>(mp + 4);
        float my_am = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        my_am = fmaxf(my_am, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        const float g_am = fmaxf(my_am, __shfl_xor_sync(FULL_MASK, my_am, 1));
        const float sf_f = fminf(448.0f, g_am / (6.0f * mid_s2));
        const uint8_t sf_u8 = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_f, __NV_SATFINITE, __NV_E4M3));
        const float sf_q = decode_e4m3_f32(sf_u8);
        const float inv = (sf_q > 0.0f) ? (1.0f / (sf_q * mid_s2)) : 0.0f;
        const uint32_t b0 = encode_e2m1x2_u8(v0.x * inv, v0.y * inv);
        const uint32_t b1 = encode_e2m1x2_u8(v0.z * inv, v0.w * inv);
        const uint32_t b2 = encode_e2m1x2_u8(v1.x * inv, v1.y * inv);
        const uint32_t b3 = encode_e2m1x2_u8(v1.z * inv, v1.w * inv);
        sm_mid_q[tid] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (half == 0) {
            reinterpret_cast<uint8_t*>(sm_mid_sf)[g] = sf_u8;
        }
    }
    __syncthreads();

    const size_t dn_row_base = size_t(e) * size_t(w_down.n);
    const uint8_t* wd_data = static_cast<const uint8_t*>(w_down.data) + dn_row_base * 256u;
    const uint8_t* wd_sf = static_cast<const uint8_t*>(w_down.scales) + dn_row_base * 32u;
    const float dn_s2 = (w_down.scale2 ? w_down.scale2[e] : 1.0f) * mid_s2;
    float* out_p = out_pairs + size_t(pair) * 2048u;

    for (int it = 0; it < 16; ++it) {
        const int m_base = it * 128 + warp * 16;
        const int r0 = m_base + group;
        const int r1 = r0 + 8;
        const int r_sf = m_base + group + ((tid4 & 1) << 3);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const uint8_t* wr0 = wd_data + size_t(r0) * 256u;
        const uint8_t* wr1 = wd_data + size_t(r1) * 256u;
        const uint8_t* wsf = wd_sf + size_t(r_sf) * 32u;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int q_off = ks * 32 + tid4 * 4;
            const int b_idx = ks * 8 + tid4;
            const uint32_t b0 = (group == 0) ? sm_mid_q[b_idx] : 0u;
            const uint32_t b1 = (group == 0) ? sm_mid_q[b_idx + 4] : 0u;
            const uint32_t sfb = (lane == 0) ? sm_mid_sf[ks] : 0u;

            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(wr0 + q_off);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(wr1 + q_off);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(wr0 + q_off + 16);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(wr1 + q_off + 16);
            const uint32_t sfa = (tid4 < 2) ? *reinterpret_cast<const uint32_t*>(wsf + ks * 4) : 0u;
            mma_m16n8k64_nvf4_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3, sfa, sfb);
        }

        if (tid4 == 0) {
            out_p[r0] = d0 * dn_s2;
            out_p[r1] = d2 * dn_s2;
        }
    }
    zf_pdl_trigger();
}

} // namespace

extern "C" {

int zf_nvfp4_g16_dequant_weight(ZfWeight w, float* out, cudaStream_t stream) {
    if (w.n <= 0 || w.k <= 0) return 0;
    if ((w.k & 15) != 0 || !w.data || !w.scales) return cudaErrorInvalidValue;
    size_t total = size_t(w.n) * size_t(w.k);
    int grid = int((total + 255u) / 256u);
    nvfp4_g16_dequant_kernel<<<grid, 256, 0, stream>>>(w, out);
    return cudaGetLastError();
}

int zf_nvfp4_g16_linear(const float* x, int ldx, ZfWeight w, float* y, int ldy, int m, int accumulate, cudaStream_t stream) {
    if (m <= 0 || w.n <= 0) return 0;
    if ((w.k & 15) != 0 || !w.data || !w.scales) return cudaErrorInvalidValue;
    int grid = (w.n + 7) / 8;
    nvfp4_g16_linear_kernel<<<grid, 256, 0, stream>>>(x, ldx, w, y, ldy, m, accumulate != 0);
    return cudaGetLastError();
}

void zf_nvfp4_moe_set_policy(int gateup_r4, int down_r4) {
    g_moe_gateup_r4.store(gateup_r4 != 0 ? 1 : 0, std::memory_order_relaxed);
    g_moe_down_r4.store(down_r4 != 0 ? 1 : 0, std::memory_order_relaxed);
}

void zf_nvfp4_moe_set_hfma2(int enable) {
    g_moe_hfma2.store(enable != 0 ? 1 : 0, std::memory_order_relaxed);
}

void zf_nvfp4_moe_set_sm120_mma(int mode) {
    g_moe_sm120_mma.store(mode < 0 ? 0 : (mode > 2 ? 2 : mode), std::memory_order_relaxed);
}

void zf_nvfp4_moe_set_sm120_mma_g16(int enable) {
    g_moe_sm120_mma_g16.store(enable != 0 ? 1 : 0, std::memory_order_relaxed);
}

int zf_nvfp4_moe_get_sm120_mma_g16(void) {
    return g_moe_sm120_mma_g16.load(std::memory_order_relaxed);
}

int zf_nvfp4_moe_quant_act_e2m1(const float* x, int ldx, int rows, int k_dim,
                                uint8_t* out_q, uint8_t* out_sf, float* out_s2, cudaStream_t stream) {
    if (rows <= 0) return 0;
    if (!x || !out_q || !out_sf || !out_s2 || (ldx & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(out_q) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(out_sf) & 3u) != 0) {
        return cudaErrorInvalidValue;
    }
    if (k_dim == 2048) {
        zf_launch_pdl(rows, 256, 0, stream, nvfp4_moe_quant_act_e2m1_k2048_kernel, x, ldx, out_q, out_sf, out_s2);
        return cudaGetLastError();
    }
    if (k_dim == 512) {
        zf_launch_pdl(rows, 64, 0, stream, nvfp4_moe_quant_act_e2m1_k512_kernel, x, ldx, out_q, out_sf, out_s2);
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}

int zf_nvfp4_g16_moe_gate_up_swiglu_grouped_sm120_mma(
    const uint8_t* x_q, const uint8_t* x_sf, const float* x_s2,
    int T, int top_k, ZfExpertWeight w_gate_up,
    const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
    const int32_t* u_pairs, const int32_t* u_num,
    float* act, cudaStream_t stream) {
    int width = w_gate_up.n / 2;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    if (!is_sm120_device() || T < 2 || !x_q || !x_sf || !x_s2 ||
        w_gate_up.k != 2048 || (w_gate_up.n & 1) != 0 || !w_gate_up.data || !w_gate_up.scales ||
        (reinterpret_cast<uintptr_t>(x_q) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_gate_up.data) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 3u) != 0) {
        return cudaErrorNotSupported;
    }
    int pairs = T * top_k;
    int max_u = pairs < w_gate_up.n_experts ? pairs : w_gate_up.n_experts;
    if (T < 12) {
        int tiles = (width + 63) / 64;
        zf_launch_pdl(max_u * tiles, 128, 0, stream, nvfp4_g16_moe_gateup_k2048_g8_r64_sm120_mma,
            x_q, x_sf, x_s2, top_k, w_gate_up, u_exp, u_off, u_cnt, u_pairs, u_num, act, width, tiles);
    } else if (g_moe_sm120_mma_g16.load(std::memory_order_relaxed) != 0) {
        int tiles = (width + 127) / 128;
        zf_launch_pdl(max_u * tiles, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_g16_sm120_mma,
            x_q, x_sf, x_s2, top_k, w_gate_up, u_exp, u_off, u_cnt, u_pairs, u_num, act, width, tiles);
    } else {
        int tiles = (width + 127) / 128;
        zf_launch_pdl(max_u * tiles, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_g8_sm120_mma,
            x_q, x_sf, x_s2, top_k, w_gate_up, u_exp, u_off, u_cnt, u_pairs, u_num, act, width, tiles);
    }
    return cudaGetLastError();
}

int zf_nvfp4_g16_moe_down_grouped_sm120_mma(
    const uint8_t* act_q, const uint8_t* act_sf, const float* act_s2,
    int T, int top_k, ZfExpertWeight w_down,
    const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
    const int32_t* u_pairs, const int32_t* u_num,
    float* out_pairs, cudaStream_t stream) {
    int width = w_down.n;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    if (!is_sm120_device() || T < 2 || !act_q || !act_sf || !act_s2 ||
        w_down.k != 512 || !w_down.data || !w_down.scales ||
        (reinterpret_cast<uintptr_t>(act_q) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_down.data) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_down.scales) & 3u) != 0) {
        return cudaErrorNotSupported;
    }
    int pairs = T * top_k;
    int max_u = pairs < w_down.n_experts ? pairs : w_down.n_experts;
    int tiles = (width + 127) / 128;
    if (T >= 12 && g_moe_sm120_mma_g16.load(std::memory_order_relaxed) != 0) {
        zf_launch_pdl(max_u * tiles, 256, 0, stream, nvfp4_g16_moe_down_k512_g16_sm120_mma,
            act_q, act_sf, act_s2, w_down, u_exp, u_off, u_cnt, u_pairs, u_num, out_pairs, width, tiles);
    } else {
        zf_launch_pdl(max_u * tiles, 256, 0, stream, nvfp4_g16_moe_down_k512_g8_sm120_mma,
            act_q, act_sf, act_s2, w_down, u_exp, u_off, u_cnt, u_pairs, u_num, out_pairs, width, tiles);
    }
    return cudaGetLastError();
}

int zf_nvfp4_g16_moe_gate_up_swiglu_sm120_mma(
    const uint8_t* x_q, const uint8_t* x_sf, const float* x_s2,
    int T, const int32_t* topk_idx, int top_k, ZfExpertWeight w_gate_up,
    float* act, cudaStream_t stream) {
    int width = w_gate_up.n / 2;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    if (!is_sm120_device() || T < 2 || !x_q || !x_sf || !x_s2 || !topk_idx || !act ||
        w_gate_up.k != 2048 || (w_gate_up.n & 1) != 0 || !w_gate_up.data || !w_gate_up.scales ||
        (reinterpret_cast<uintptr_t>(x_q) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_gate_up.data) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 3u) != 0) {
        return cudaErrorNotSupported;
    }
    int pairs = T * top_k;
    int tiles = (width + 63) / 64;
    zf_launch_pdl(pairs * tiles, 128, 0, stream, nvfp4_g16_moe_gateup_k2048_ungrouped_r64_sm120_mma,
        x_q, x_sf, x_s2, topk_idx, top_k, w_gate_up, act, width, tiles);
    return cudaGetLastError();
}

int zf_nvfp4_g16_moe_down_sm120_mma(
    const uint8_t* act_q, const uint8_t* act_sf, const float* act_s2,
    int T, const int32_t* topk_idx, int top_k, ZfExpertWeight w_down,
    float* out_pairs, cudaStream_t stream) {
    int width = w_down.n;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    if (!is_sm120_device() || T < 2 || !act_q || !act_sf || !act_s2 || !topk_idx || !out_pairs ||
        w_down.k != 512 || !w_down.data || !w_down.scales ||
        (reinterpret_cast<uintptr_t>(act_q) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_down.data) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_down.scales) & 3u) != 0) {
        return cudaErrorNotSupported;
    }
    int pairs = T * top_k;
    int tiles = (width + 127) / 128;
    zf_launch_pdl(pairs * tiles, 256, 0, stream, nvfp4_g16_moe_down_k512_ungrouped_r128_sm120_mma,
        act_q, act_sf, act_s2, topk_idx, w_down, out_pairs, width, tiles);
    return cudaGetLastError();
}

int zf_nvfp4_g16_moe_fused_direct_sm120_mma(
    const uint8_t* x_q, const uint8_t* x_sf, const float* x_s2,
    int T, const int32_t* topk_idx, int top_k,
    ZfExpertWeight w_gate_up, ZfExpertWeight w_down,
    float* out_pairs, cudaStream_t stream) {
    if (T <= 0 || top_k <= 0) return 0;
    if (!is_sm120_device() || T < 2 || !x_q || !x_sf || !x_s2 || !topk_idx || !out_pairs ||
        w_gate_up.k != 2048 || w_gate_up.n != 1024 || w_down.k != 512 || w_down.n != 2048 ||
        !w_gate_up.data || !w_gate_up.scales || !w_down.data || !w_down.scales ||
        (reinterpret_cast<uintptr_t>(x_q) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_gate_up.data) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_gate_up.scales) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_down.data) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_down.scales) & 3u) != 0) {
        return cudaErrorNotSupported;
    }
    int pairs = T * top_k;
    zf_launch_pdl(pairs, 256, 0, stream, nvfp4_g16_moe_fused_direct_k2048_i512_sm120_mma,
        x_q, x_sf, x_s2, topk_idx, top_k, w_gate_up, w_down, out_pairs);
    return cudaGetLastError();
}

int zf_nvfp4_moe_pack_act_h2(const float* x, int ldx, int rows, int k_dim,
                             uint32_t* out_h2, float* out_scales, cudaStream_t stream) {
    if (rows <= 0) return 0;
    if (!x || !out_h2 || !out_scales || (ldx & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(out_h2) & 15u) != 0) {
        return cudaErrorInvalidValue;
    }
    if (k_dim == 2048) {
        zf_launch_pdl(rows, 256, 0, stream, nvfp4_moe_pack_act_h2_k2048_kernel, x, ldx, out_h2, out_scales);
        return cudaGetLastError();
    }
    if (k_dim == 512) {
        zf_launch_pdl(rows, 256, 0, stream, nvfp4_moe_pack_act_h2_k512_kernel, x, ldx, out_h2, out_scales);
        return cudaGetLastError();
    }
    return cudaErrorInvalidValue;
}

int zf_nvfp4_g16_moe_gate_up_swiglu(const float* x, int ldx, int T, const int32_t* topk_idx, int top_k,
                                    ZfExpertWeight w_gate_up, float* act, cudaStream_t stream) {
    int width = w_gate_up.n / 2;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    if ((w_gate_up.k & 15) != 0 || (w_gate_up.n & 1) != 0 || !w_gate_up.data || !w_gate_up.scales) {
        return cudaErrorInvalidValue;
    }
    int pairs = T * top_k;
    int tiles = (width + 7) / 8;
    const bool aligned16_w = ((reinterpret_cast<uintptr_t>(w_gate_up.data) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u) == 0);
    if (w_gate_up.k == 2048 && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_gate_up.data) & 7u) == 0) {
        if (T >= 2 && aligned16_w) {
            // Mission #36 / #39: Vectorized LDG.E.128 `r2` for all T >= 2 (`T == 1` untouched).
            // Mission #39 defaults to normalized `__half2` (`__hfma2`) `r2_h2` via `ZINFER_MOE_HFMA2=1`.
            if (g_moe_gateup_r4.load(std::memory_order_relaxed) != 0 && (T <= 5 || T >= 8)) {
                int tiles4 = (width + 31) / 32;
                zf_launch_pdl(pairs * tiles4, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_ungrouped_r4,
                    x, ldx, topk_idx, top_k, w_gate_up, act, width, tiles4);
            } else if (g_moe_hfma2.load(std::memory_order_relaxed) != 0) {
                int tiles2 = (width + 15) / 16;
                zf_launch_pdl(pairs * tiles2, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_ungrouped_r2_h2,
                    x, ldx, topk_idx, top_k, w_gate_up, act, width, tiles2);
            } else {
                int tiles2 = (width + 15) / 16;
                zf_launch_pdl(pairs * tiles2, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_ungrouped_r2,
                    x, ldx, topk_idx, top_k, w_gate_up, act, width, tiles2);
            }
        } else {
            zf_launch_pdl(pairs * tiles, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_ungrouped,
                x, ldx, topk_idx, top_k, w_gate_up, act, width, tiles);
        }
    } else {
        nvfp4_g16_moe_ungrouped<true><<<pairs * tiles, 256, 0, stream>>>(
            x, ldx, topk_idx, top_k, w_gate_up, act, width, tiles);
    }
    return cudaGetLastError();
}

int zf_nvfp4_g16_moe_gate_up_swiglu_pre(const float* x, int ldx, const uint32_t* x_h2, const float* x_scales,
                                        int T, const int32_t* topk_idx, int top_k,
                                        ZfExpertWeight w_gate_up, float* act, cudaStream_t stream) {
    int width = w_gate_up.n / 2;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    const bool aligned16_w = ((reinterpret_cast<uintptr_t>(w_gate_up.data) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u) == 0);
    if (T >= 2 && x_h2 && x_scales &&
        w_gate_up.k == 2048 && (w_gate_up.n & 1) == 0 && w_gate_up.data && w_gate_up.scales &&
        aligned16_w && (reinterpret_cast<uintptr_t>(x_h2) & 15u) == 0 &&
        g_moe_hfma2.load(std::memory_order_relaxed) != 0 &&
        g_moe_gateup_r4.load(std::memory_order_relaxed) == 0) {
        int pairs = T * top_k;
        int tiles2 = (width + 15) / 16;
        zf_launch_pdl(pairs * tiles2, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_ungrouped_r2_h2_pre,
            x_h2, x_scales, topk_idx, top_k, w_gate_up, act, width, tiles2);
        return cudaGetLastError();
    }
    return zf_nvfp4_g16_moe_gate_up_swiglu(x, ldx, T, topk_idx, top_k, w_gate_up, act, stream);
}

int zf_nvfp4_g16_moe_down(const float* act, int T, const int32_t* topk_idx, int top_k,
                          ZfExpertWeight w_down, float* out_pairs, cudaStream_t stream) {
    int width = w_down.n;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    if ((w_down.k & 15) != 0 || !w_down.data || !w_down.scales) {
        return cudaErrorInvalidValue;
    }
    int pairs = T * top_k;
    if (w_down.k == 512 && (reinterpret_cast<uintptr_t>(act) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_down.data) & 7u) == 0) {
        const bool use_h2 = g_moe_hfma2.load(std::memory_order_relaxed) != 0;
        if (T >= 4 && g_moe_down_r4.load(std::memory_order_relaxed) != 0) {
            int tiles4 = (width + 63) / 64;
            if (use_h2) {
                zf_launch_pdl(pairs * tiles4, 256, 0, stream, nvfp4_g16_moe_down_k512_ungrouped_r4_h2,
                    act, topk_idx, w_down, out_pairs, width, tiles4);
            } else {
                zf_launch_pdl(pairs * tiles4, 256, 0, stream, nvfp4_g16_moe_down_k512_ungrouped_r4,
                    act, topk_idx, w_down, out_pairs, width, tiles4);
            }
        } else if (T >= 2) {
            int tiles2 = (width + 31) / 32;
            if (use_h2) {
                zf_launch_pdl(pairs * tiles2, 256, 0, stream, nvfp4_g16_moe_down_k512_ungrouped_r2_h2,
                    act, topk_idx, w_down, out_pairs, width, tiles2);
            } else {
                zf_launch_pdl(pairs * tiles2, 256, 0, stream, nvfp4_g16_moe_down_k512_ungrouped_r2,
                    act, topk_idx, w_down, out_pairs, width, tiles2);
            }
        } else {
            int tiles = (width + 15) / 16;
            zf_launch_pdl(pairs * tiles, 256, 0, stream, nvfp4_g16_moe_down_k512_ungrouped,
                act, topk_idx, w_down, out_pairs, width, tiles);
        }
    } else {
        int tiles = (width + 7) / 8;
        nvfp4_g16_moe_ungrouped<false><<<pairs * tiles, 256, 0, stream>>>(
            act, w_down.k, topk_idx, top_k, w_down, out_pairs, width, tiles);
    }
    return cudaGetLastError();
}

int zf_nvfp4_g16_moe_down_pre(const float* act, const uint32_t* act_h2, const float* act_scales,
                              int T, const int32_t* topk_idx, int top_k,
                              ZfExpertWeight w_down, float* out_pairs, cudaStream_t stream) {
    int width = w_down.n;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    if (T >= 2 && act_h2 && act_scales &&
        w_down.k == 512 && w_down.data && w_down.scales &&
        (reinterpret_cast<uintptr_t>(act_h2) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_down.data) & 7u) == 0 &&
        g_moe_hfma2.load(std::memory_order_relaxed) != 0) {
        int pairs = T * top_k;
        if (T >= 4 && g_moe_down_r4.load(std::memory_order_relaxed) != 0) {
            int tiles4 = (width + 63) / 64;
            zf_launch_pdl(pairs * tiles4, 256, 0, stream, nvfp4_g16_moe_down_k512_ungrouped_r4_h2_pre,
                act_h2, act_scales, topk_idx, w_down, out_pairs, width, tiles4);
        } else {
            int tiles2 = (width + 31) / 32;
            zf_launch_pdl(pairs * tiles2, 256, 0, stream, nvfp4_g16_moe_down_k512_ungrouped_r2_h2_pre,
                act_h2, act_scales, topk_idx, w_down, out_pairs, width, tiles2);
        }
        return cudaGetLastError();
    }
    return zf_nvfp4_g16_moe_down(act, T, topk_idx, top_k, w_down, out_pairs, stream);
}

int zf_nvfp4_g16_moe_gate_up_swiglu_grouped(const float* x, int ldx, int T, int top_k, ZfExpertWeight w_gate_up,
                                            const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                            const int32_t* u_pairs, const int32_t* u_num,
                                            float* act, cudaStream_t stream) {
    int width = w_gate_up.n / 2;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    if ((w_gate_up.k & 15) != 0 || (w_gate_up.n & 1) != 0 || !w_gate_up.data || !w_gate_up.scales) {
        return cudaErrorInvalidValue;
    }
    int pairs = T * top_k;
    int max_u = pairs < w_gate_up.n_experts ? pairs : w_gate_up.n_experts;
    int tiles = (width + 7) / 8;
    const bool aligned16_w = ((reinterpret_cast<uintptr_t>(w_gate_up.data) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u) == 0);
    if (w_gate_up.k == 2048 && (ldx & 3) == 0 && (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_gate_up.data) & 7u) == 0) {
        if (T <= 12 && aligned16_w) {
            zf_launch_pdl(max_u * tiles, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_g2,
                x, ldx, top_k, w_gate_up, u_exp, u_off, u_cnt, u_pairs, u_num, act, width, tiles);
        } else {
            zf_launch_pdl(max_u * tiles, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_g4,
                x, ldx, top_k, w_gate_up, u_exp, u_off, u_cnt, u_pairs, u_num, act, width, tiles);
        }
    } else {
        nvfp4_g16_moe_generic_grouped<true><<<max_u * tiles, 256, 0, stream>>>(
            x, ldx, top_k, w_gate_up, u_exp, u_off, u_cnt, u_pairs, u_num, act, width, tiles);
    }
    return cudaGetLastError();
}

int zf_nvfp4_g16_moe_gate_up_swiglu_grouped_pre(const float* x, int ldx, const uint32_t* x_h2, const float* x_scales,
                                                int T, int top_k, ZfExpertWeight w_gate_up,
                                                const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                                const int32_t* u_pairs, const int32_t* u_num,
                                                float* act, cudaStream_t stream) {
    int width = w_gate_up.n / 2;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    const bool aligned16_w = ((reinterpret_cast<uintptr_t>(w_gate_up.data) & 15u) == 0)
        && ((reinterpret_cast<uintptr_t>(w_gate_up.scales) & 1u) == 0);
    if (x_h2 && x_scales && w_gate_up.k == 2048 && (w_gate_up.n & 1) == 0 &&
        w_gate_up.data && w_gate_up.scales && aligned16_w &&
        (reinterpret_cast<uintptr_t>(x_h2) & 15u) == 0 &&
        g_moe_hfma2.load(std::memory_order_relaxed) != 0) {
        int pairs = T * top_k;
        int max_u = pairs < w_gate_up.n_experts ? pairs : w_gate_up.n_experts;
        int tiles2 = (width + 15) / 16;
        zf_launch_pdl(max_u * tiles2, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_g4_r2_h2,
            x_h2, x_scales, top_k, w_gate_up, u_exp, u_off, u_cnt, u_pairs, u_num, act, width, tiles2);
        return cudaGetLastError();
    }
    return zf_nvfp4_g16_moe_gate_up_swiglu_grouped(
        x, ldx, T, top_k, w_gate_up, u_exp, u_off, u_cnt, u_pairs, u_num, act, stream);
}

int zf_nvfp4_g16_moe_down_grouped(const float* act, int T, int top_k, ZfExpertWeight w_down,
                                  const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                  const int32_t* u_pairs, const int32_t* u_num,
                                  float* out_pairs, cudaStream_t stream) {
    int width = w_down.n;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    if ((w_down.k & 15) != 0 || !w_down.data || !w_down.scales) {
        return cudaErrorInvalidValue;
    }
    int pairs = T * top_k;
    int max_u = pairs < w_down.n_experts ? pairs : w_down.n_experts;
    if (w_down.k == 512 && (reinterpret_cast<uintptr_t>(act) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_down.data) & 7u) == 0) {
        int tiles = (width + 15) / 16;
        zf_launch_pdl(max_u * tiles, 256, 0, stream, nvfp4_g16_moe_down_k512_g8,
            act, w_down, u_exp, u_off, u_cnt, u_pairs, u_num, out_pairs, width, tiles);
    } else {
        int tiles = (width + 7) / 8;
        nvfp4_g16_moe_generic_grouped<false><<<max_u * tiles, 256, 0, stream>>>(
            act, w_down.k, top_k, w_down, u_exp, u_off, u_cnt, u_pairs, u_num, out_pairs, width, tiles);
    }
    return cudaGetLastError();
}

int zf_nvfp4_g16_moe_down_grouped_pre(const float* act, const uint32_t* act_h2, const float* act_scales,
                                      int T, int top_k, ZfExpertWeight w_down,
                                      const int32_t* u_exp, const int32_t* u_off, const int32_t* u_cnt,
                                      const int32_t* u_pairs, const int32_t* u_num,
                                      float* out_pairs, cudaStream_t stream) {
    int width = w_down.n;
    if (T <= 0 || top_k <= 0 || width <= 0) return 0;
    if (act_h2 && act_scales && w_down.k == 512 && w_down.data && w_down.scales &&
        (reinterpret_cast<uintptr_t>(act_h2) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_down.data) & 7u) == 0 &&
        g_moe_hfma2.load(std::memory_order_relaxed) != 0) {
        int pairs = T * top_k;
        int max_u = pairs < w_down.n_experts ? pairs : w_down.n_experts;
        int tiles4 = (width + 63) / 64;
        zf_launch_pdl(max_u * tiles4, 256, 0, stream, nvfp4_g16_moe_down_k512_g8_r4_h2,
            act_h2, act_scales, w_down, u_exp, u_off, u_cnt, u_pairs, u_num, out_pairs, width, tiles4);
        return cudaGetLastError();
    }
    return zf_nvfp4_g16_moe_down_grouped(
        act, T, top_k, w_down, u_exp, u_off, u_cnt, u_pairs, u_num, out_pairs, stream);
}

int zf_nvfp4_moe_lowm_dedup_pack(const int32_t* topk_idx, int pairs, int n_experts,
                                 int32_t* active_experts, int32_t* expert_offsets, int32_t* expert_counts,
                                 int32_t* sorted_pairs, int32_t* d_num_active, cudaStream_t stream) {
    if (pairs <= 0 || n_experts <= 0) return cudaSuccess;
    if (!topk_idx || !active_experts || !expert_offsets || !expert_counts || !sorted_pairs || !d_num_active ||
        n_experts > 256 || pairs > 512) {
        return cudaErrorInvalidValue;
    }
    zf_launch_pdl(1, 256, 0, stream, nvfp4_moe_lowm_dedup_pack_kernel,
        topk_idx, pairs, n_experts, active_experts, expert_offsets, expert_counts, sorted_pairs, d_num_active);
    return cudaGetLastError();
}

int zf_nvfp4_g16_moe_gate_up_swiglu_lowm_grouped(const float* x, int ldx, int T, int top_k,
                                                 ZfExpertWeight w_gate_up,
                                                 const int32_t* active_experts, const int32_t* expert_offsets,
                                                 const int32_t* expert_counts, const int32_t* sorted_pairs,
                                                 const int32_t* d_num_active, float* act, cudaStream_t stream) {
    const int width = w_gate_up.n / 2;
    if (T <= 0 || top_k <= 0 || width <= 0) return cudaSuccess;
    if ((w_gate_up.k & 15) != 0 || (w_gate_up.n & 1) != 0 || !w_gate_up.data || !w_gate_up.scales ||
        !x || !active_experts || !expert_offsets || !expert_counts || !sorted_pairs || !d_num_active || !act) {
        return cudaErrorInvalidValue;
    }
    const int pairs = T * top_k;
    const int max_u = (pairs < w_gate_up.n_experts) ? pairs : w_gate_up.n_experts;
    const int tiles = (width + 7) / 8;
    if (w_gate_up.k == 2048 && (ldx & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_gate_up.data) & 7u) == 0) {
        zf_launch_pdl(max_u * tiles, 256, 0, stream, nvfp4_g16_moe_gateup_k2048_lowm_grouped,
            x, ldx, top_k, w_gate_up, active_experts, expert_offsets, expert_counts, sorted_pairs, d_num_active,
            act, width, tiles);
    } else {
        nvfp4_g16_moe_generic_grouped<true><<<max_u * tiles, 256, 0, stream>>>(
            x, ldx, top_k, w_gate_up, active_experts, expert_offsets, expert_counts, sorted_pairs, d_num_active,
            act, width, tiles);
    }
    return cudaGetLastError();
}

int zf_nvfp4_g16_moe_down_lowm_grouped(const float* act, int T, int top_k, ZfExpertWeight w_down,
                                       const int32_t* active_experts, const int32_t* expert_offsets,
                                       const int32_t* expert_counts, const int32_t* sorted_pairs,
                                       const int32_t* d_num_active, float* out_pairs, cudaStream_t stream) {
    const int width = w_down.n;
    if (T <= 0 || top_k <= 0 || width <= 0) return cudaSuccess;
    if ((w_down.k & 15) != 0 || !w_down.data || !w_down.scales ||
        !act || !active_experts || !expert_offsets || !expert_counts || !sorted_pairs || !d_num_active || !out_pairs) {
        return cudaErrorInvalidValue;
    }
    const int pairs = T * top_k;
    const int max_u = (pairs < w_down.n_experts) ? pairs : w_down.n_experts;
    if (w_down.k == 512 &&
        (reinterpret_cast<uintptr_t>(act) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_down.data) & 7u) == 0) {
        const int tiles = (width + 15) / 16;
        zf_launch_pdl(max_u * tiles, 256, 0, stream, nvfp4_g16_moe_down_k512_lowm_grouped,
            act, w_down, active_experts, expert_offsets, expert_counts, sorted_pairs, d_num_active,
            out_pairs, width, tiles);
    } else {
        const int tiles = (width + 7) / 8;
        nvfp4_g16_moe_generic_grouped<false><<<max_u * tiles, 256, 0, stream>>>(
            act, w_down.k, top_k, w_down, active_experts, expert_offsets, expert_counts, sorted_pairs, d_num_active,
            out_pairs, width, tiles);
    }
    return cudaGetLastError();
}

int zf_quantize_bf16_to_nvfp4_g16(const uint16_t* src_bf16, int n_experts, int n, int k, int split_half,
                                  uint8_t* dst_q, uint8_t* dst_scales, float* dst_scale2, cudaStream_t stream) {
    if (n_experts <= 0 || n <= 0 || k <= 0) return 0;
    if ((k & 15) != 0 || (split_half != 0 && (n & 1) != 0) || !src_bf16 || !dst_q || !dst_scales || !dst_scale2) {
        return cudaErrorInvalidValue;
    }
    const int n_segments = split_half ? (n_experts * 2) : n_experts;
    const size_t seg_rows = size_t(split_half ? (n / 2) : n);
    const size_t seg_elems = seg_rows * size_t(k);
    const size_t groups_per_seg = seg_rows * size_t(k >> 4);
    const size_t total_groups = size_t(n_segments) * groups_per_seg;
    nvfp4_g16_bf16_seg_amax_kernel<<<n_segments, 256, 0, stream>>>(src_bf16, seg_elems, dst_scale2);
    const int q_grid = int((total_groups + 255u) / 256u);
    nvfp4_g16_bf16_quantize_kernel<<<q_grid, 256, 0, stream>>>(
        src_bf16, dst_scale2, total_groups, groups_per_seg, dst_q, dst_scales);
    return cudaGetLastError();
}

} // extern "C"
