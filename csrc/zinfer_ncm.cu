#include "zinfer_kernels.h"
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int Threads = 256;
constexpr int Warps = Threads / 32;
constexpr int MaxCramN = 256;

static __device__ __forceinline__ float block_reduce_sum(float x) {
    __shared__ float partial[Warps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        x += __shfl_down_sync(0xffffffffu, x, off);
    }
    if (lane == 0) {
        partial[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        float sum = (lane < Warps) ? partial[lane] : 0.0f;
        for (int off = Warps / 2; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if (lane == 0) {
            partial[0] = sum;
        }
    }
    __syncthreads();
    const float out = partial[0];
    __syncthreads();
    return out;
}
static __device__ __forceinline__ float block_reduce_max(float x) {
    __shared__ float partial[Warps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, off));
    }
    if (lane == 0) {
        partial[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        float mx = (lane < Warps) ? partial[lane] : -1e38f;
        for (int off = Warps / 2; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
        }
        if (lane == 0) {
            partial[0] = mx;
        }
    }
    __syncthreads();
    const float out = partial[0];
    __syncthreads();
    return out;
}

static __device__ __forceinline__ uint32_t wang_hash(uint32_t x) {
    x = (x ^ 61u) ^ (x >> 16);
    x *= 9u;
    x = x ^ (x >> 4);
    x *= 0x27d4eb2du;
    x = x ^ (x >> 15);
    return x;
}

__global__ void ncm_l2_norm_drift_kernel(float* __restrict__ c_tmp, int ldc,
                                         const float* __restrict__ c_real, int ldr,
                                         const int32_t* __restrict__ dst_slots,
                                         int dim, float eps, float ema_beta,
                                         float* __restrict__ slot_c_hat,
                                         float* __restrict__ slot_c_ema,
                                         uint32_t* __restrict__ slot_step_count,
                                         float* __restrict__ step_out, int step_stride,
                                         float* __restrict__ c_ema_prev_out) {
    const int r = blockIdx.x;
    float* cr = c_tmp + static_cast<size_t>(r) * ldc;
    const float* rr = c_real ? (c_real + static_cast<size_t>(r) * ldr) : nullptr;
    float* ema_prev_dst = c_ema_prev_out ? (c_ema_prev_out + static_cast<size_t>(r) * ldc) : nullptr;
    const int slot = dst_slots[r];

    __shared__ uint32_t s_step;
    if (threadIdx.x == 0 && slot >= 0) {
        s_step = slot_step_count[slot];
    }

    float ss = 0.0f;
    float ss_r = 0.0f;
    for (int i = threadIdx.x; i < dim; i += Threads) {
        const float v = cr[i];
        ss += v * v;
        if (rr != nullptr) {
            const float rv = rr[i];
            ss_r += rv * rv;
        }
    }
    const float norm = fmaxf(sqrtf(block_reduce_sum(ss)), eps);
    const float inv = 1.0f / norm;
    const float inv_r = (rr != nullptr) ? (1.0f / fmaxf(sqrtf(block_reduce_sum(ss_r)), eps)) : 0.0f;

    if (slot < 0) {
        for (int i = threadIdx.x; i < dim; i += Threads) {
            const float c_new = cr[i] * inv;
            cr[i] = c_new;
            if (ema_prev_dst != nullptr) {
                ema_prev_dst[i] = c_new;
            }
        }
        if (threadIdx.x == 0 && step_out != nullptr) {
            float* so = step_out + static_cast<size_t>(r) * step_stride;
            so[1] = 0.0f;
            so[2] = 1.0f;
            so[3] = 0.0f;
            if (step_stride >= 6) {
                so[4] = 0.0f;
                so[5] = 0.0f;
            }
        }
        return;
    }

    float* chat_s = slot_c_hat + static_cast<size_t>(slot) * dim;
    float* cema_s = slot_c_ema + static_cast<size_t>(slot) * dim;
    const uint32_t step = s_step;

    if (step == 0u) {
        for (int i = threadIdx.x; i < dim; i += Threads) {
            const float c_new = cr[i] * inv;
            cr[i] = c_new;
            chat_s[i] = c_new;
            cema_s[i] = c_new;
            if (ema_prev_dst != nullptr) {
                ema_prev_dst[i] = c_new;
            }
        }
        if (threadIdx.x == 0) {
            slot_step_count[slot] = 1u;
            if (step_out != nullptr) {
                float* so = step_out + static_cast<size_t>(r) * step_stride;
                so[1] = 0.0f;
                so[2] = 1.0f;
                so[3] = 0.0f;
                if (step_stride >= 6) {
                    so[4] = 0.0f;
                    so[5] = 0.0f;
                }
            }
        }
    } else {
        const float one_minus_beta = 1.0f - ema_beta;
        float dot_acc = 0.0f;
        float ema_ss = 0.0f;
        float ema_prev_ss = 0.0f;
        float surp_dot = 0.0f;
        for (int i = threadIdx.x; i < dim; i += Threads) {
            const float c_ema_prev = cema_s[i];
            ema_prev_ss += c_ema_prev * c_ema_prev;
        }
        const float ema_prev_inv = 1.0f / fmaxf(sqrtf(block_reduce_sum(ema_prev_ss)), eps);

        for (int i = threadIdx.x; i < dim; i += Threads) {
            const float c_new = cr[i] * inv;
            const float c_prev = chat_s[i];
            const float c_ema_prev = cema_s[i];
            const float c_ema_new = one_minus_beta * c_ema_prev + ema_beta * c_new;
            cr[i] = c_new;
            chat_s[i] = c_new;
            cema_s[i] = c_ema_new;
            if (ema_prev_dst != nullptr) {
                ema_prev_dst[i] = c_ema_prev * ema_prev_inv;
            }
            dot_acc += c_prev * c_new;
            ema_ss += c_ema_new * c_ema_new;
            if (rr != nullptr) {
                surp_dot += (c_ema_prev * ema_prev_inv) * (rr[i] * inv_r);
            }
        }
        const float dot_val = block_reduce_sum(dot_acc);
        const float ema_norm = sqrtf(block_reduce_sum(ema_ss));
        float surprise = 0.0f;
        if (rr != nullptr) {
            const float surp_cos = block_reduce_sum(surp_dot);
            surprise = fminf(fmaxf(1.0f - surp_cos, 0.0f), 2.0f);
        }
        if (threadIdx.x == 0) {
            slot_step_count[slot] = step + 1u;
            if (step_out != nullptr) {
                float* so = step_out + static_cast<size_t>(r) * step_stride;
                so[1] = fminf(fmaxf(1.0f - dot_val, 0.0f), 2.0f);
                so[2] = fminf(fmaxf(1.0f - ema_norm, 0.0f), 1.0f);
                so[3] = surprise;
                if (step_stride >= 6) {
                    so[4] = 0.0f;
                    so[5] = 0.0f;
                }
            }
        }
    }
}

__global__ void ncm_projector_inject_kernel(float* __restrict__ res, const float* __restrict__ delta, int ld_delta,
                                            const float* __restrict__ row_scale, float alpha_tanh,
                                            int hc, int D, float eps) {
    const int t = blockIdx.x;
    const float scale = row_scale ? row_scale[t] : 1.0f;
    const float gate = alpha_tanh * scale;
    if (gate == 0.0f) return;

    float* res_t = res + static_cast<size_t>(t) * hc * D;
    const float* d_row = delta + static_cast<size_t>(t) * ld_delta;

    float sum_e2 = 0.0f;
    float sum_d2 = 0.0f;
    for (int i = threadIdx.x; i < D; i += Threads) {
        const float e = res_t[i];
        const float d = d_row[i];
        sum_e2 += e * e;
        sum_d2 += d * d;
    }
    const float target_rms = sqrtf(block_reduce_sum(sum_e2) / static_cast<float>(D) + 1e-8f);
    const float inv_d_rms = rsqrtf(block_reduce_sum(sum_d2) / static_cast<float>(D) + eps);
    const float coeff = gate * inv_d_rms * target_rms;

    for (int i = threadIdx.x; i < D; i += Threads) {
        const float v = res_t[i] + coeff * d_row[i];
        for (int c = 0; c < hc; ++c) {
            res_t[static_cast<size_t>(c) * D + i] = v;
        }
    }
}

__global__ void ncm_pack_halt_in_kernel(const float* __restrict__ h, int ldh,
                                        const float* __restrict__ c_hat, int ldc,
                                        int D, int C, float eps,
                                        float* __restrict__ out, int ld_out) {
    const int r = blockIdx.x;
    const float* hr = h + static_cast<size_t>(r) * ldh;
    const float* cr = c_hat + static_cast<size_t>(r) * ldc;
    float* orow = out + static_cast<size_t>(r) * ld_out;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += Threads) {
        const float v = hr[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss) / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += Threads) {
        orow[i] = hr[i] * inv_rms;
    }
    for (int j = threadIdx.x; j < C; j += Threads) {
        orow[D + j] = cr[j];
    }
}

__global__ void ncm_halt_finish_kernel(const float* __restrict__ fc1_out, int ld_fc1,
                                       const float* __restrict__ fc1_bias,
                                       const float* __restrict__ fc2_w, float fc2_bias,
                                       int H, float* __restrict__ logits_out, int out_stride) {
    const int r = blockIdx.x;
    const float* x = fc1_out + static_cast<size_t>(r) * ld_fc1;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < H; i += Threads) {
        const float v = x[i] + fc1_bias[i];
        const float u = v / (1.0f + expf(-v));
        acc += u * fc2_w[i];
    }
    const float total = block_reduce_sum(acc);
    if (threadIdx.x == 0) {
        logits_out[static_cast<size_t>(r) * out_stride] = total + fc2_bias;
    }
}

// Speculative batched L2-norm + per-sequence drift/conv_var preview without mutating persistent slot state.
__global__ void ncm_l2_norm_drift_spec_kernel(float* __restrict__ c_tmp, int ldc,
                                              const float* __restrict__ c_real, int ldr,
                                              const int32_t* __restrict__ seq_offsets,
                                              const int32_t* __restrict__ seq_slots,
                                              int dim, float eps, float ema_beta,
                                              const float* __restrict__ slot_c_hat,
                                              const float* __restrict__ slot_c_ema,
                                              const uint32_t* __restrict__ slot_step_count,
                                              float* __restrict__ step_out, int step_stride,
                                              float* __restrict__ c_ema_prev_out) {
    extern __shared__ float smem[];
    float* s_prev = smem;
    float* s_ema = smem + dim;

    const int s = blockIdx.x;
    const int start = seq_offsets[s];
    const int end = seq_offsets[s + 1];
    if (start >= end) return;
    const int slot = seq_slots[s];

    __shared__ uint32_t s_step;
    if (threadIdx.x == 0) {
        s_step = (slot >= 0) ? slot_step_count[slot] : 0u;
    }
    if (slot >= 0) {
        const float* chat_s = slot_c_hat + static_cast<size_t>(slot) * dim;
        const float* cema_s = slot_c_ema + static_cast<size_t>(slot) * dim;
        for (int i = threadIdx.x; i < dim; i += Threads) {
            s_prev[i] = chat_s[i];
            s_ema[i] = cema_s[i];
        }
    }
    __syncthreads();

    uint32_t step = s_step;
    const float one_minus_beta = 1.0f - ema_beta;
    for (int r = start; r < end; ++r) {
        float* cr = c_tmp + static_cast<size_t>(r) * ldc;
        const float* rr = c_real ? (c_real + static_cast<size_t>(r) * ldr) : nullptr;
        float* ema_prev_dst = c_ema_prev_out ? (c_ema_prev_out + static_cast<size_t>(r) * ldc) : nullptr;
        float ss = 0.0f;
        float ss_r = 0.0f;
        for (int i = threadIdx.x; i < dim; i += Threads) {
            const float v = cr[i];
            ss += v * v;
            if (rr != nullptr) {
                const float rv = rr[i];
                ss_r += rv * rv;
            }
        }
        const float norm = fmaxf(sqrtf(block_reduce_sum(ss)), eps);
        const float inv = 1.0f / norm;
        const float inv_r = (rr != nullptr) ? (1.0f / fmaxf(sqrtf(block_reduce_sum(ss_r)), eps)) : 0.0f;

        if (slot < 0) {
            for (int i = threadIdx.x; i < dim; i += Threads) {
                const float c_new = cr[i] * inv;
                cr[i] = c_new;
                if (ema_prev_dst != nullptr) {
                    ema_prev_dst[i] = c_new;
                }
            }
            if (threadIdx.x == 0 && step_out != nullptr) {
                float* so = step_out + static_cast<size_t>(r) * step_stride;
                so[1] = 0.0f;
                so[2] = 1.0f;
                so[3] = 0.0f;
                if (step_stride >= 6) {
                    so[4] = 0.0f;
                    so[5] = 0.0f;
                }
            }
        } else if (step == 0u) {
            for (int i = threadIdx.x; i < dim; i += Threads) {
                const float c_new = cr[i] * inv;
                cr[i] = c_new;
                s_prev[i] = c_new;
                s_ema[i] = c_new;
                if (ema_prev_dst != nullptr) {
                    ema_prev_dst[i] = c_new;
                }
            }
            __syncthreads();
            if (threadIdx.x == 0 && step_out != nullptr) {
                float* so = step_out + static_cast<size_t>(r) * step_stride;
                so[1] = 0.0f;
                so[2] = 1.0f;
                so[3] = 0.0f;
                if (step_stride >= 6) {
                    so[4] = 0.0f;
                    so[5] = 0.0f;
                }
            }
            step = 1u;
        } else {
            float dot_acc = 0.0f;
            float ema_ss = 0.0f;
            float ema_prev_ss = 0.0f;
            float surp_dot = 0.0f;
            for (int i = threadIdx.x; i < dim; i += Threads) {
                const float c_ema_prev = s_ema[i];
                ema_prev_ss += c_ema_prev * c_ema_prev;
            }
            const float ema_prev_inv = 1.0f / fmaxf(sqrtf(block_reduce_sum(ema_prev_ss)), eps);

            for (int i = threadIdx.x; i < dim; i += Threads) {
                const float c_new = cr[i] * inv;
                const float c_prev = s_prev[i];
                const float c_ema_prev = s_ema[i];
                const float c_ema_new = one_minus_beta * c_ema_prev + ema_beta * c_new;
                cr[i] = c_new;
                s_prev[i] = c_new;
                s_ema[i] = c_ema_new;
                if (ema_prev_dst != nullptr) {
                    ema_prev_dst[i] = c_ema_prev * ema_prev_inv;
                }
                dot_acc += c_prev * c_new;
                ema_ss += c_ema_new * c_ema_new;
                if (rr != nullptr) {
                    surp_dot += (c_ema_prev * ema_prev_inv) * (rr[i] * inv_r);
                }
            }
            const float dot_val = block_reduce_sum(dot_acc);
            const float ema_norm = sqrtf(block_reduce_sum(ema_ss));
            float surprise = 0.0f;
            if (rr != nullptr) {
                const float surp_cos = block_reduce_sum(surp_dot);
                surprise = fminf(fmaxf(1.0f - surp_cos, 0.0f), 2.0f);
            }
            if (threadIdx.x == 0 && step_out != nullptr) {
                float* so = step_out + static_cast<size_t>(r) * step_stride;
                so[1] = fminf(fmaxf(1.0f - dot_val, 0.0f), 2.0f);
                so[2] = fminf(fmaxf(1.0f - ema_norm, 0.0f), 1.0f);
                so[3] = surprise;
                if (step_stride >= 6) {
                    so[4] = 0.0f;
                    so[5] = 0.0f;
                }
            }
            step += 1u;
        }
    }
}

__global__ void ncm_commit_spec_slots_kernel(const float* __restrict__ c_hat_tmp,
                                             const float* __restrict__ c_raw_tmp, int ldc,
                                             const int32_t* __restrict__ seq_offsets,
                                             const int32_t* __restrict__ seq_slots,
                                             const int32_t* __restrict__ seq_commits,
                                             int dim, float ema_beta,
                                             float* __restrict__ slot_c_hat,
                                             float* __restrict__ slot_c_ema,
                                             uint32_t* __restrict__ slot_step_count) {
    const int s = blockIdx.x;
    const int slot = seq_slots[s];
    const int cnt = seq_commits[s];
    if (slot < 0 || cnt <= 0) return;
    const int start = seq_offsets[s];
    float* chat_s = slot_c_hat + static_cast<size_t>(slot) * dim;
    float* cema_s = slot_c_ema + static_cast<size_t>(slot) * dim;

    __shared__ uint32_t s_step;
    if (threadIdx.x == 0) {
        s_step = slot_step_count[slot];
    }
    __syncthreads();
    uint32_t step = s_step;
    const float one_minus_beta = 1.0f - ema_beta;
    for (int j = 0; j < cnt; ++j) {
        const float* ch = c_hat_tmp + static_cast<size_t>(start + j) * ldc;
        const float* cr = (c_raw_tmp != nullptr) ? (c_raw_tmp + static_cast<size_t>(start + j) * ldc) : ch;
        if (step == 0u) {
            for (int i = threadIdx.x; i < dim; i += Threads) {
                chat_s[i] = ch[i];
                cema_s[i] = cr[i];
            }
            step = 1u;
        } else {
            for (int i = threadIdx.x; i < dim; i += Threads) {
                chat_s[i] = ch[i];
                cema_s[i] = one_minus_beta * cema_s[i] + ema_beta * cr[i];
            }
            step += 1u;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        slot_step_count[slot] = step;
    }
}

// ======================================================================================
// Stage-3 U4: Concept-CRAM Hopfield-Tank Associative Memory Refinement (N = M * C <= 256)
// ======================================================================================
__global__ void ncm_cram_step_kernel(const float* __restrict__ c_in,
                                     const float* __restrict__ c_ema_prev, int ldc, int K,
                                     const float* __restrict__ obs_w,
                                     const float* __restrict__ mem_w,
                                     const float* __restrict__ obs_b,
                                     const float* __restrict__ k_eff,
                                     const float* __restrict__ b_vec,
                                     const float* __restrict__ prototypes,
                                     float beta_tanh, int M, int C_cls, int K_steps, float step_size,
                                     int damped_potts, int hoover_early_stop, int monotonic_accept,
                                     float eps_de, float tau_s,
                                     int D, float eps,
                                     float* __restrict__ c_out,
                                     float* __restrict__ cram_e_out,
                                     float* __restrict__ cram_de_out,
                                     float* __restrict__ s_star_out,
                                     int32_t* __restrict__ steps_used_out) {
    const int cand_idx = blockIdx.x;
    const int r = cand_idx / K;
    const int N = M * C_cls;
    if (N > MaxCramN) return;

    const float* cin_row = c_in + static_cast<size_t>(cand_idx) * ldc;
    const float* ema_row = c_ema_prev + static_cast<size_t>(r) * ldc;
    float* cout_row = c_out + static_cast<size_t>(cand_idx) * ldc;

    __shared__ float s_bias[MaxCramN];
    __shared__ float s_x[MaxCramN];
    __shared__ float s_p[MaxCramN];
    __shared__ float s_kp[MaxCramN];
    __shared__ float s_x_cand[MaxCramN];
    __shared__ float s_p_cand[MaxCramN];
    __shared__ float s_kp_cand[MaxCramN];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    // 1. Compute total_bias[n] = dot(obs_w[n], c_in) + dot(mem_w[n], c_ema_prev) + obs_b[n] + b_vec[n]
    for (int n = warp; n < N; n += Warps) {
        const float* ow = obs_w + static_cast<size_t>(n) * D;
        const float* mw = mem_w + static_cast<size_t>(n) * D;
        float acc = 0.0f;
        for (int d = lane; d < D; d += 32) {
            acc += ow[d] * cin_row[d] + mw[d] * ema_row[d];
        }
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            const float h = acc + obs_b[n];
            const float tb = h + b_vec[n];
            s_bias[n] = tb;
            // Damped Potts starts at u_0 = total_bias; legacy undamped starts at u_0 = h_obs.
            s_x[n] = (damped_potts != 0) ? tb : h;
        }
    }
    __syncthreads();

    // Helper: per-slot softmax (M <= 16 slots, C_cls <= 16 classes)
    auto compute_softmax = [&](const float* logits, float* probs) {
        if (threadIdx.x < M) {
            const int m = threadIdx.x;
            const int base = m * C_cls;
            float mx = logits[base];
            for (int c = 1; c < C_cls; ++c) {
                mx = fmaxf(mx, logits[base + c]);
            }
            float sm = 0.0f;
            for (int c = 0; c < C_cls; ++c) {
                const float e = expf(logits[base + c] - mx);
                probs[base + c] = e;
                sm += e;
            }
            const float inv_sm = 1.0f / fmaxf(sm, 1e-20f);
            for (int c = 0; c < C_cls; ++c) {
                probs[base + c] *= inv_sm;
            }
        }
        __syncthreads();
    };

    // Compute objective (Potts free energy F(s) if damped_potts, else quadratic E(s)) and K_eff @ probs.
    auto compute_obj_and_kp = [&](const float* probs, float* kp_out) -> float {
        float e_local = 0.0f;
        if (threadIdx.x < N) {
            const int n = threadIdx.x;
            const float* kr = k_eff + static_cast<size_t>(n) * N;
            float kp = 0.0f;
            for (int j = 0; j < N; ++j) {
                kp += kr[j] * probs[j];
            }
            kp_out[n] = kp;
            const float p = probs[n];
            e_local = -0.5f * p * kp - p * s_bias[n];
            if (damped_potts != 0) {
                e_local += p * logf(fmaxf(p, 1e-12f));
            }
        }
        return block_reduce_sum(e_local);
    };

    compute_softmax(s_x, s_p);
    const float obj_init = compute_obj_and_kp(s_p, s_kp);
    float obj_curr = obj_init;
    int steps_used = 0;
    const float one_minus_eta = 1.0f - step_size;
    const float eta_bt = 0.5f * step_size;
    const float one_minus_eta_bt = 1.0f - eta_bt;
    const float de_thresh = -(eps_de * static_cast<float>(M));

    for (int st = 0; st < K_steps; ++st) {
        if (threadIdx.x < N) {
            const int n = threadIdx.x;
            const float neg_grad = s_kp[n] + s_bias[n];
            s_x_cand[n] = (damped_potts != 0)
                ? (one_minus_eta * s_x[n] + step_size * neg_grad)
                : (s_x[n] + step_size * neg_grad);
        }
        __syncthreads();
        compute_softmax(s_x_cand, s_p_cand);
        float obj_cand = compute_obj_and_kp(s_p_cand, s_kp_cand);

        bool accepted = true;
        if (monotonic_accept != 0) {
            bool improved = (obj_cand <= obj_curr);
            if (!improved) {
                if (threadIdx.x < N) {
                    const int n = threadIdx.x;
                    const float neg_grad = s_kp[n] + s_bias[n];
                    s_x_cand[n] = (damped_potts != 0)
                        ? (one_minus_eta_bt * s_x[n] + eta_bt * neg_grad)
                        : (s_x[n] + eta_bt * neg_grad);
                }
                __syncthreads();
                compute_softmax(s_x_cand, s_p_cand);
                obj_cand = compute_obj_and_kp(s_p_cand, s_kp_cand);
                improved = (obj_cand <= obj_curr);
            }
            accepted = improved;
        }

        const float de = obj_cand - obj_curr;
        float linf = 0.0f;
        if (hoover_early_stop != 0) {
            const float d_local = (threadIdx.x < N) ? fabsf(s_p_cand[threadIdx.x] - s_p[threadIdx.x]) : 0.0f;
            linf = block_reduce_max(d_local);
        }

        if (accepted) {
            if (threadIdx.x < N) {
                const int n = threadIdx.x;
                s_x[n] = s_x_cand[n];
                s_p[n] = s_p_cand[n];
                s_kp[n] = s_kp_cand[n];
            }
            __syncthreads();
            obj_curr = obj_cand;
        }
        steps_used += 1;

        if (hoover_early_stop != 0) {
            if (!accepted || (de > de_thresh) || (linf < tau_s)) {
                break;
            }
        }
    }

    if (s_star_out != nullptr && threadIdx.x < N) {
        s_star_out[static_cast<size_t>(cand_idx) * N + threadIdx.x] = s_p[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        const float scale = (damped_potts != 0) ? (1.0f / static_cast<float>(M)) : 1.0f;
        if (cram_e_out != nullptr) cram_e_out[cand_idx] = obj_curr * scale;
        if (cram_de_out != nullptr) cram_de_out[cand_idx] = (obj_init - obj_curr) * scale;
        if (steps_used_out != nullptr) steps_used_out[cand_idx] = steps_used;
    }

    if (beta_tanh == 0.0f) {
        if (cout_row != cin_row) {
            for (int d = threadIdx.x; d < D; d += Threads) {
                cout_row[d] = cin_row[d];
            }
        }
        return;
    }

    // Readout: c_mem = L2Norm(p @ prototypes), c_out = L2Norm(c_in + beta_tanh * c_mem)
    // Cache c_mem in registers (D <= 1024 -> <= 4 floats per thread)
    float mem_reg[4];
    float mem_ss = 0.0f;
    int reg_k = 0;
    for (int d = threadIdx.x; d < D; d += Threads) {
        float acc = 0.0f;
        for (int n = 0; n < N; ++n) {
            acc += s_p[n] * prototypes[static_cast<size_t>(n) * D + d];
        }
        mem_reg[reg_k++] = acc;
        mem_ss += acc * acc;
    }
    const float inv_mem = 1.0f / fmaxf(sqrtf(block_reduce_sum(mem_ss)), eps);

    float out_reg[4];
    float out_ss = 0.0f;
    reg_k = 0;
    for (int d = threadIdx.x; d < D; d += Threads) {
        const float v = cin_row[d] + beta_tanh * (mem_reg[reg_k] * inv_mem);
        out_reg[reg_k++] = v;
        out_ss += v * v;
    }
    const float inv_out = 1.0f / fmaxf(sqrtf(block_reduce_sum(out_ss)), eps);
    reg_k = 0;
    for (int d = threadIdx.x; d < D; d += Threads) {
        cout_row[d] = out_reg[reg_k++] * inv_out;
    }
}

// ======================================================================================
// Stage-3 U4: Latent-DFlash Bidirectional Block Concept Diffuser + K-Seed Tree Selection
// ======================================================================================
__global__ void ncm_diffuser_pack_cond_kernel(const float* __restrict__ c_raw,
                                              const float* __restrict__ c_ema_prev, int ldc,
                                              int D, float* __restrict__ cond_in) {
    const int r = blockIdx.x;
    const float* cr = c_raw + static_cast<size_t>(r) * ldc;
    const float* ep = c_ema_prev + static_cast<size_t>(r) * ldc;
    float* dst = cond_in + static_cast<size_t>(r) * (2 * D);
    for (int i = threadIdx.x; i < D; i += Threads) {
        dst[i] = cr[i];
        dst[D + i] = ep[i];
    }
}

__global__ void ncm_silu_bias_inplace_kernel(float* __restrict__ x, const float* __restrict__ bias,
                                             int rows, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = rows * D;
    if (idx >= tot) return;
    const int d = idx % D;
    const float v = x[idx] + bias[d];
    x[idx] = v / (1.0f + expf(-v));
}

__global__ void ncm_diffuser_init_seeds_kernel(float* __restrict__ c_block,
                                               int rows, int K, int H, int D, float noise_scale) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int tot = rows * K * H * D;
    if (idx >= tot) return;
    const int d = idx % D;
    const int rem1 = idx / D;
    const int h = rem1 % H;
    const int rem2 = rem1 / H;
    const int k = rem2 % K;
    if (k == 0 || noise_scale == 0.0f) {
        c_block[idx] = 0.0f;
        return;
    }
    // Deterministic Irwin-Hall zero-mean unit-variance approximation (sum of 3 uniforms * 2 - 3)
    const uint32_t base = static_cast<uint32_t>(k * 73856093u ^ h * 19349663u ^ d * 83492791u);
    const float u0 = (wang_hash(base + 1u) & 0x00ffffffu) * (1.0f / 16777216.0f);
    const float u1 = (wang_hash(base + 2u) & 0x00ffffffu) * (1.0f / 16777216.0f);
    const float u2 = (wang_hash(base + 3u) & 0x00ffffffu) * (1.0f / 16777216.0f);
    const float z = (u0 + u1 + u2 - 1.5f) * 2.0f; // mean 0, std 1.0
    c_block[idx] = z * noise_scale * rsqrtf(static_cast<float>(D));
}

__global__ void ncm_diffuser_prep_x_kernel(const float* __restrict__ c_block,
                                           const float* __restrict__ pos_emb,
                                           const float* __restrict__ cond,
                                           const float* __restrict__ time_emb,
                                           int K, int H, int D, float eps,
                                           float* __restrict__ x_out) {
    const int b = blockIdx.x; // [0 .. rows*K*H)
    const int h = b % H;
    const int r = b / (K * H);
    const float* cb = c_block + static_cast<size_t>(b) * D;
    const float* pe = pos_emb + static_cast<size_t>(h) * D;
    const float* cd = cond + static_cast<size_t>(r) * D;
    float* xo = x_out + static_cast<size_t>(b) * D;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += Threads) {
        const float v = cb[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss) / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += Threads) {
        xo[i] = cb[i] * inv_rms + pe[i] + cd[i] + time_emb[i];
    }
}

__global__ void ncm_diffuser_attn_kernel(const float* __restrict__ q,
                                         const float* __restrict__ k_ptr,
                                         const float* __restrict__ v,
                                         float* __restrict__ ctx,
                                         int H, int num_heads, int head_dim) {
    // Grid: (n_seq * num_heads), Block: head_dim (<= 256)
    const int bh = blockIdx.x;
    const int seq = bh / num_heads;
    const int head = bh % num_heads;
    const int d_a = num_heads * head_dim;
    const int lane = threadIdx.x;
    if (lane >= head_dim) return;

    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float* q_base = q + static_cast<size_t>(seq) * H * d_a + head * head_dim;
    const float* k_base = k_ptr + static_cast<size_t>(seq) * H * d_a + head * head_dim;
    const float* v_base = v + static_cast<size_t>(seq) * H * d_a + head * head_dim;
    float* o_base = ctx + static_cast<size_t>(seq) * H * d_a + head * head_dim;

    __shared__ float s_scores[8]; // H <= 8
    __shared__ float s_red[256];

    for (int qi = 0; qi < H; ++qi) {
        const float qv = q_base[qi * d_a + lane];
        float mx = -1e30f;
        for (int ki = 0; ki < H; ++ki) {
            s_red[lane] = qv * k_base[ki * d_a + lane];
            __syncthreads();
            for (int off = head_dim >> 1; off > 0; off >>= 1) {
                if (lane < off) s_red[lane] += s_red[lane + off];
                __syncthreads();
            }
            if (lane == 0) {
                const float sc = s_red[0] * scale;
                s_scores[ki] = sc;
                mx = fmaxf(mx, sc);
            }
            __syncthreads();
        }
        if (lane == 0) {
            float sm = 0.0f;
            for (int ki = 0; ki < H; ++ki) {
                const float w = expf(s_scores[ki] - mx);
                s_scores[ki] = w;
                sm += w;
            }
            const float inv = 1.0f / fmaxf(sm, 1e-20f);
            for (int ki = 0; ki < H; ++ki) {
                s_scores[ki] *= inv;
            }
        }
        __syncthreads();
        float acc = 0.0f;
        for (int ki = 0; ki < H; ++ki) {
            acc += s_scores[ki] * v_base[ki * d_a + lane];
        }
        o_base[qi * d_a + lane] = acc;
        __syncthreads();
    }
}

__global__ void ncm_axpy_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                        float alpha, int n_elems) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        dst[idx] += alpha * src[idx];
    }
}

__global__ void ncm_diffuser_blend_kernel(const float* __restrict__ c_raw,
                                          const float* __restrict__ c_block,
                                          int K, int H, int D, float gamma_tanh, float eps,
                                          float* __restrict__ c_cand_out) {
    const int cand = blockIdx.x; // [0 .. rows*K)
    const int r = cand / K;
    const float* cr = c_raw + static_cast<size_t>(r) * D;
    float* co = c_cand_out + static_cast<size_t>(cand) * D;

    if (gamma_tanh == 0.0f) {
        for (int i = threadIdx.x; i < D; i += Threads) {
            co[i] = cr[i];
        }
        return;
    }

    const float raw_w[4] = {0.55f, 0.25f, 0.12f, 0.08f};
    float w_sum = 0.0f;
    for (int h = 0; h < H && h < 4; ++h) w_sum += raw_w[h];
    const float inv_w = 1.0f / fmaxf(w_sum, 1e-6f);

    float plan_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < H && h < 4; ++h) {
        const float* cb = c_block + (static_cast<size_t>(cand) * H + h) * D;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < D; i += Threads) {
            const float v = cb[i];
            ss += v * v;
        }
        const float inv_h = 1.0f / fmaxf(sqrtf(block_reduce_sum(ss)), eps);
        const float wh = raw_w[h] * inv_w;
        int rk = 0;
        for (int i = threadIdx.x; i < D; i += Threads) {
            plan_reg[rk++] += wh * (cb[i] * inv_h);
        }
    }

    float out_reg[4];
    float out_ss = 0.0f;
    int rk = 0;
    for (int i = threadIdx.x; i < D; i += Threads) {
        const float v = cr[i] + gamma_tanh * plan_reg[rk];
        out_reg[rk++] = v;
        out_ss += v * v;
    }
    const float inv_out = 1.0f / fmaxf(sqrtf(block_reduce_sum(out_ss)), eps);
    rk = 0;
    for (int i = threadIdx.x; i < D; i += Threads) {
        co[i] = out_reg[rk++] * inv_out;
    }
}

__global__ void ncm_pack_ebm_in_kernel(const float* __restrict__ h, int ldh,
                                       const float* __restrict__ c_cand, int ldc,
                                       const float* __restrict__ step_out, int step_stride,
                                       const float* __restrict__ cram_e,
                                       const float* __restrict__ cram_de,
                                       int K, int D, int C, float eps,
                                       float* __restrict__ ebm_in, int ld_ebm) {
    const int cand = blockIdx.x; // [0 .. rows*K)
    const int r = cand / K;
    const float* hr = h + static_cast<size_t>(r) * ldh;
    const float* cr = c_cand + static_cast<size_t>(cand) * ldc;
    float* orow = ebm_in + static_cast<size_t>(cand) * ld_ebm;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += Threads) {
        const float v = hr[i];
        ss += v * v;
    }
    const float inv_rms = rsqrtf(block_reduce_sum(ss) / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += Threads) {
        orow[i] = hr[i] * inv_rms;
    }
    for (int j = threadIdx.x; j < C; j += Threads) {
        orow[D + j] = cr[j];
    }
    if (threadIdx.x == 0) {
        const float* so = step_out + static_cast<size_t>(r) * step_stride;
        orow[D + C + 0] = so[3];                                    // surprise_energy
        orow[D + C + 1] = cram_e ? cram_e[cand] : 0.0f;             // cram_energy
        orow[D + C + 2] = cram_de ? cram_de[cand] : 0.0f;           // cram_delta_energy
        orow[D + C + 3] = so[1];                                    // drift_energy
    }
}

__global__ void ncm_select_best_candidate_kernel(const float* __restrict__ c_cand,
                                                 const float* __restrict__ ebm_cand,
                                                 const float* __restrict__ cram_e_cand,
                                                 int K, int C,
                                                 float* __restrict__ c_out,
                                                 float* __restrict__ step_out, int step_stride,
                                                 const int32_t* __restrict__ dst_slots,
                                                 float* __restrict__ slot_c_hat) {
    const int r = blockIdx.x;
    __shared__ int s_best_k;
    if (threadIdx.x == 0) {
        int best_k = 0;
        float best_score = 1e30f;
        for (int k = 0; k < K; ++k) {
            const int idx = r * K + k;
            const float e_ebm = ebm_cand ? ebm_cand[idx] : 0.0f;
            const float e_cram = cram_e_cand ? cram_e_cand[idx] : 0.0f;
            const float score = e_ebm + 0.5f * e_cram;
            if (score < best_score) {
                best_score = score;
                best_k = k;
            }
        }
        s_best_k = best_k;
        if (step_out != nullptr && step_stride >= 6) {
            float* so = step_out + static_cast<size_t>(r) * step_stride;
            const int best_idx = r * K + best_k;
            so[4] = ebm_cand ? ebm_cand[best_idx] : 0.0f;
            so[5] = cram_e_cand ? cram_e_cand[best_idx] : 0.0f;
        }
    }
    __syncthreads();

    const int best_idx = r * K + s_best_k;
    const float* src = c_cand + static_cast<size_t>(best_idx) * C;
    float* dst = c_out + static_cast<size_t>(r) * C;
    const int slot = (dst_slots != nullptr) ? dst_slots[r] : -1;
    float* chat_s = (slot >= 0 && slot_c_hat != nullptr) ? (slot_c_hat + static_cast<size_t>(slot) * C) : nullptr;
    for (int i = threadIdx.x; i < C; i += Threads) {
        const float v = src[i];
        dst[i] = v;
        if (chat_s != nullptr) {
            chat_s[i] = v;
        }
    }
}

// P2 v2 ConceptEBMHead input: [z (C), c_hat (C), surprise_u (1)] -> dim 2*C + 1.
// Uses step_out[3] (surprise) when real concept is present, falling back to step_out[1] (drift_energy).
__global__ void ncm_pack_p2_ebm_in_kernel(const float* __restrict__ c_hat,
                                          const float* __restrict__ c_ema_prev, int ldc,
                                          const float* __restrict__ step_out, int step_stride,
                                          int C, float* __restrict__ out, int ld_out) {
    const int r = blockIdx.x;
    const float* zr = c_hat + static_cast<size_t>(r) * ldc;
    const float* cr = c_ema_prev + static_cast<size_t>(r) * ldc;
    float* orow = out + static_cast<size_t>(r) * ld_out;
    for (int j = threadIdx.x; j < C; j += Threads) {
        orow[j] = zr[j];
        orow[C + j] = cr[j];
    }
    if (threadIdx.x == 0) {
        float u = 0.0f;
        if (step_out != nullptr && step_stride >= 4) {
            const float* so = step_out + static_cast<size_t>(r) * step_stride;
            u = (so[3] > 0.0f) ? so[3] : so[1];
        }
        orow[2 * C] = u;
    }
}

// P2 v2 ConceptHaltHead input: [z (C), c_hat (C), surprise_u (1), energy (1)] -> dim 2*C + 2.
__global__ void ncm_pack_p2_halt_in_kernel(const float* __restrict__ c_hat,
                                           const float* __restrict__ c_ema_prev, int ldc,
                                           const float* __restrict__ step_out, int step_stride,
                                           int C, float* __restrict__ out, int ld_out) {
    const int r = blockIdx.x;
    const float* zr = c_hat + static_cast<size_t>(r) * ldc;
    const float* cr = c_ema_prev + static_cast<size_t>(r) * ldc;
    float* orow = out + static_cast<size_t>(r) * ld_out;
    for (int j = threadIdx.x; j < C; j += Threads) {
        orow[j] = zr[j];
        orow[C + j] = cr[j];
    }
    if (threadIdx.x == 0) {
        float u = 0.0f;
        float e = 0.0f;
        if (step_out != nullptr && step_stride >= 5) {
            const float* so = step_out + static_cast<size_t>(r) * step_stride;
            u = (so[3] > 0.0f) ? so[3] : so[1];
            e = so[4];
        }
        orow[2 * C] = u;
        orow[2 * C + 1] = e;
    }
}

} // namespace

extern "C" {

int zf_ncm_l2_norm_drift(float* c_tmp, int ldc, const float* c_real, int ldr, const int32_t* dst_slots,
                         int rows, int dim, float eps, float ema_beta,
                         float* slot_c_hat, float* slot_c_ema,
                         uint32_t* slot_step_count, float* step_out, int step_stride,
                         float* c_ema_prev_out, cudaStream_t stream) {
    if (rows <= 0 || dim <= 0) return 0;
    ncm_l2_norm_drift_kernel<<<rows, Threads, 0, stream>>>(
        c_tmp, ldc, c_real, ldr, dst_slots, dim, eps, ema_beta,
        slot_c_hat, slot_c_ema, slot_step_count, step_out, step_stride, c_ema_prev_out);
    return cudaGetLastError();
}

int zf_ncm_l2_norm_drift_spec(float* c_tmp, int ldc, const float* c_real, int ldr, const int32_t* seq_offsets,
                              const int32_t* seq_slots, int n_seqs, int dim, float eps, float ema_beta,
                              const float* slot_c_hat, const float* slot_c_ema,
                              const uint32_t* slot_step_count, float* step_out, int step_stride,
                              float* c_ema_prev_out, cudaStream_t stream) {
    if (n_seqs <= 0 || dim <= 0) return 0;
    const size_t smem_bytes = static_cast<size_t>(dim) * 2 * sizeof(float);
    ncm_l2_norm_drift_spec_kernel<<<n_seqs, Threads, smem_bytes, stream>>>(
        c_tmp, ldc, c_real, ldr, seq_offsets, seq_slots, dim, eps, ema_beta,
        slot_c_hat, slot_c_ema, slot_step_count, step_out, step_stride, c_ema_prev_out);
    return cudaGetLastError();
}

int zf_ncm_commit_spec_slots(const float* c_hat_tmp, const float* c_raw_tmp, int ldc,
                             const int32_t* seq_offsets, const int32_t* seq_slots,
                             const int32_t* seq_commits, int n_seqs, int dim, float ema_beta,
                             float* slot_c_hat, float* slot_c_ema,
                             uint32_t* slot_step_count, cudaStream_t stream) {
    if (n_seqs <= 0 || dim <= 0) return 0;
    ncm_commit_spec_slots_kernel<<<n_seqs, Threads, 0, stream>>>(
        c_hat_tmp, c_raw_tmp, ldc, seq_offsets, seq_slots, seq_commits, dim, ema_beta,
        slot_c_hat, slot_c_ema, slot_step_count);
    return cudaGetLastError();
}

int zf_ncm_projector_inject(float* res, const float* delta, int ld_delta,
                            const float* row_scale, float alpha_tanh,
                            int T, int hc, int D, float eps, cudaStream_t stream) {
    if (T <= 0 || hc <= 0 || D <= 0 || alpha_tanh == 0.0f) return 0;
    ncm_projector_inject_kernel<<<T, Threads, 0, stream>>>(res, delta, ld_delta, row_scale, alpha_tanh, hc, D, eps);
    return cudaGetLastError();
}

int zf_ncm_pack_halt_in(const float* h, int ldh, const float* c_hat, int ldc,
                        int rows, int D, int C, float eps,
                        float* out, int ld_out, cudaStream_t stream) {
    if (rows <= 0 || D <= 0 || C < 0) return 0;
    ncm_pack_halt_in_kernel<<<rows, Threads, 0, stream>>>(h, ldh, c_hat, ldc, D, C, eps, out, ld_out);
    return cudaGetLastError();
}

int zf_ncm_halt_finish(const float* fc1_out, int ld_fc1, const float* fc1_bias,
                       const float* fc2_w, float fc2_bias,
                       int rows, int H, float* logits_out, int out_stride, cudaStream_t stream) {
    if (rows <= 0 || H <= 0 || out_stride <= 0) return 0;
    ncm_halt_finish_kernel<<<rows, Threads, 0, stream>>>(
        fc1_out, ld_fc1, fc1_bias, fc2_w, fc2_bias, H, logits_out, out_stride);
    return cudaGetLastError();
}

int zf_ncm_cram_step(const float* c_in, const float* c_ema_prev, int ldc, int rows, int K,
                     const float* obs_w, const float* mem_w, const float* obs_b,
                     const float* k_eff, const float* b_vec, const float* prototypes,
                     float beta_tanh, int M, int C_cls, int K_steps, float step_size,
                     int D, float eps, float* c_out, float* cram_e_out, float* cram_de_out,
                     cudaStream_t stream) {
    const int n_cand = rows * K;
    if (n_cand <= 0 || M <= 0 || C_cls <= 0 || D <= 0) return 0;
    ncm_cram_step_kernel<<<n_cand, Threads, 0, stream>>>(
        c_in, c_ema_prev, ldc, K, obs_w, mem_w, obs_b, k_eff, b_vec, prototypes,
        beta_tanh, M, C_cls, K_steps, step_size, 0, 0, 0, 0.0f, 0.0f, D, eps,
        c_out, cram_e_out, cram_de_out, nullptr, nullptr);
    return cudaGetLastError();
}

int zf_ncm_cram_step_potts(const float* c_in, const float* c_ema_prev, int ldc, int rows, int K,
                           const float* obs_w, const float* mem_w, const float* obs_b,
                           const float* k_eff, const float* b_vec, const float* prototypes,
                           float beta_tanh, int M, int C_cls, int K_steps, float eta,
                           int damped_potts, int hoover_early_stop, int monotonic_accept,
                           float eps_de, float tau_s, int D, float eps,
                           float* c_out, float* cram_e_out, float* cram_de_out,
                           float* s_star_out, int32_t* steps_used_out,
                           cudaStream_t stream) {
    const int n_cand = rows * K;
    if (n_cand <= 0 || M <= 0 || C_cls <= 0 || D <= 0) return 0;
    ncm_cram_step_kernel<<<n_cand, Threads, 0, stream>>>(
        c_in, c_ema_prev, ldc, K, obs_w, mem_w, obs_b, k_eff, b_vec, prototypes,
        beta_tanh, M, C_cls, K_steps, eta, damped_potts, hoover_early_stop, monotonic_accept,
        eps_de, tau_s, D, eps, c_out, cram_e_out, cram_de_out, s_star_out, steps_used_out);
    return cudaGetLastError();
}

int zf_ncm_diffuser_pack_cond(const float* c_raw, const float* c_ema_prev, int ldc,
                              int rows, int D, float* cond_in, cudaStream_t stream) {
    if (rows <= 0 || D <= 0) return 0;
    ncm_diffuser_pack_cond_kernel<<<rows, Threads, 0, stream>>>(c_raw, c_ema_prev, ldc, D, cond_in);
    return cudaGetLastError();
}

int zf_ncm_silu_bias_inplace(float* x, const float* bias, int rows, int D, cudaStream_t stream) {
    const int tot = rows * D;
    if (tot <= 0) return 0;
    const int blocks = (tot + Threads - 1) / Threads;
    ncm_silu_bias_inplace_kernel<<<blocks, Threads, 0, stream>>>(x, bias, rows, D);
    return cudaGetLastError();
}

int zf_ncm_diffuser_init_seeds(float* c_block, int rows, int K, int H, int D,
                               float noise_scale, cudaStream_t stream) {
    const int tot = rows * K * H * D;
    if (tot <= 0) return 0;
    const int blocks = (tot + Threads - 1) / Threads;
    ncm_diffuser_init_seeds_kernel<<<blocks, Threads, 0, stream>>>(c_block, rows, K, H, D, noise_scale);
    return cudaGetLastError();
}

int zf_ncm_diffuser_prep_x(const float* c_block, const float* pos_emb, const float* cond,
                           const float* time_emb, int rows, int K, int H, int D, float eps,
                           float* x_out, cudaStream_t stream) {
    const int n_blk = rows * K * H;
    if (n_blk <= 0 || D <= 0) return 0;
    ncm_diffuser_prep_x_kernel<<<n_blk, Threads, 0, stream>>>(c_block, pos_emb, cond, time_emb, K, H, D, eps, x_out);
    return cudaGetLastError();
}

int zf_ncm_diffuser_attn(const float* q, const float* k, const float* v, float* ctx,
                         int n_seq, int H, int num_heads, int head_dim, cudaStream_t stream) {
    if (n_seq <= 0 || H <= 0 || num_heads <= 0 || head_dim <= 0) return 0;
    ncm_diffuser_attn_kernel<<<n_seq * num_heads, head_dim, 0, stream>>>(q, k, v, ctx, H, num_heads, head_dim);
    return cudaGetLastError();
}

int zf_ncm_axpy_inplace(float* dst, const float* src, float alpha, int n_elems, cudaStream_t stream) {
    if (n_elems <= 0) return 0;
    const int blocks = (n_elems + Threads - 1) / Threads;
    ncm_axpy_inplace_kernel<<<blocks, Threads, 0, stream>>>(dst, src, alpha, n_elems);
    return cudaGetLastError();
}

int zf_ncm_diffuser_blend(const float* c_raw, const float* c_block, int rows, int K, int H, int D,
                          float gamma_tanh, float eps, float* c_cand_out, cudaStream_t stream) {
    const int n_cand = rows * K;
    if (n_cand <= 0 || H <= 0 || D <= 0) return 0;
    ncm_diffuser_blend_kernel<<<n_cand, Threads, 0, stream>>>(c_raw, c_block, K, H, D, gamma_tanh, eps, c_cand_out);
    return cudaGetLastError();
}

int zf_ncm_pack_ebm_in(const float* h, int ldh, const float* c_cand, int ldc,
                       const float* step_out, int step_stride,
                       const float* cram_e, const float* cram_de,
                       int rows, int K, int D, int C, float eps,
                       float* ebm_in, int ld_ebm, cudaStream_t stream) {
    const int n_cand = rows * K;
    if (n_cand <= 0 || D <= 0) return 0;
    ncm_pack_ebm_in_kernel<<<n_cand, Threads, 0, stream>>>(
        h, ldh, c_cand, ldc, step_out, step_stride, cram_e, cram_de, K, D, C, eps, ebm_in, ld_ebm);
    return cudaGetLastError();
}

int zf_ncm_select_best_candidate(const float* c_cand, const float* ebm_cand, const float* cram_e_cand,
                                 int rows, int K, int C, float* c_out, float* step_out, int step_stride,
                                 const int32_t* dst_slots, float* slot_c_hat, cudaStream_t stream) {
    if (rows <= 0 || K <= 0 || C <= 0) return 0;
    ncm_select_best_candidate_kernel<<<rows, Threads, 0, stream>>>(
        c_cand, ebm_cand, cram_e_cand, K, C, c_out, step_out, step_stride, dst_slots, slot_c_hat);
    return cudaGetLastError();
}

int zf_ncm_pack_p2_ebm_in(const float* c_hat, const float* c_ema_prev, int ldc,
                          const float* step_out, int step_stride,
                          int rows, int C, float* out, int ld_out, cudaStream_t stream) {
    if (rows <= 0 || C <= 0) return 0;
    ncm_pack_p2_ebm_in_kernel<<<rows, Threads, 0, stream>>>(
        c_hat, c_ema_prev, ldc, step_out, step_stride, C, out, ld_out);
    return cudaGetLastError();
}

int zf_ncm_pack_p2_halt_in(const float* c_hat, const float* c_ema_prev, int ldc,
                           const float* step_out, int step_stride,
                           int rows, int C, float* out, int ld_out, cudaStream_t stream) {
    if (rows <= 0 || C <= 0) return 0;
    ncm_pack_p2_halt_in_kernel<<<rows, Threads, 0, stream>>>(
        c_hat, c_ema_prev, ldc, step_out, step_stride, C, out, ld_out);
    return cudaGetLastError();
}

} // extern "C"
