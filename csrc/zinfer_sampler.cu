#include "zinfer_kernels.h"

#include <climits>
#include <cmath>
#include <math_constants.h>

namespace {

constexpr int block_size = 512;
constexpr int warp_count = block_size / 32;
constexpr int max_k = 1024;

// A monotonic IEEE-754 key for numeric order. Normalize signed zero so that
// the token-ID tie break also applies to -0/+0; NaNs rank below -infinity.
static __device__ __forceinline__ uint32_t logit_key(float x) {
    uint32_t bits = __float_as_uint(x);
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return 0;
    if (magnitude == 0) bits = 0;
    return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
}

static __global__ void token_penalties_kernel(float* logits, int ld, const int32_t* row_ids, const int32_t* ids,
                                               const float* mul, const float* add, int P) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= P) return;
    const int r = row_ids ? row_ids[blockIdx.y] : static_cast<int>(blockIdx.y);
    const size_t p = static_cast<size_t>(blockIdx.y) * P + j;
    const int id = ids[p];
    if (id < 0) return;
    float& l = logits[static_cast<size_t>(r) * ld + id];
    // Sparse, unique token ids: no vocabulary scan and no atomics needed.
    if (l != -CUDART_INF_F) {
        const float m = mul[p];
        l = (m == 1.0f ? l : (l > 0.0f ? l / m : l * m)) - add[p];
    }
}

static __global__ void bitmask_kernel(float* logits, int ld, const int32_t* row_ids, int V,
                                      const uint32_t* mask, int mask_words) {
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (v >= V) return;
    const uint32_t word = mask[static_cast<size_t>(blockIdx.y) * mask_words + v / 32];
    const uint32_t bits = (word >> (v % 32)) & 15u;
    if (bits == 15u) return;
    const int r = row_ids ? row_ids[blockIdx.y] : static_cast<int>(blockIdx.y);
    float* row = logits + static_cast<size_t>(r) * ld;
    if (bits == 0 && v + 3 < V && (reinterpret_cast<uintptr_t>(row) & 15u) == 0) {
        reinterpret_cast<float4*>(row)[v / 4] = make_float4(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (v + i < V && !(bits & (1u << i))) row[v + i] = -CUDART_INF_F;
        }
    }
}
static __device__ __forceinline__ unsigned long long warp_max(unsigned long long x) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        const auto other = __shfl_down_sync(0xffffffffu, x, offset);
        if (other > x) x = other;
    }
    return x;
}

// All scan tiles start on a four-logit boundary. The scalar fallback handles
// arbitrary row strides, unaligned row pointers and a final partial vector.
template<bool Aligned>
static __device__ __forceinline__ void load_keys(const float* row, int v, int V, uint32_t (&keys)[4]) {
    if (Aligned && v + 3 < V) {
        const float4 x = reinterpret_cast<const float4*>(row)[v / 4];
        keys[0] = logit_key(x.x);
        keys[1] = logit_key(x.y);
        keys[2] = logit_key(x.z);
        keys[3] = logit_key(x.w);
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) keys[i] = v + i < V ? logit_key(row[v + i]) : 0;
    }
}

template<bool Aligned>
static __device__ __forceinline__ unsigned long long local_argmax(const float* row, int begin, int end, int tid) {
    unsigned long long best = 0;
    for (int v = begin + 4 * tid; v < end; v += 4 * block_size) {
        uint32_t keys[4];
        load_keys<Aligned>(row, v, end, keys);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (v + i < end) {
                const auto key = (static_cast<unsigned long long>(keys[i]) << 32) | ~static_cast<uint32_t>(v + i);
                if (key > best) best = key;
            }
        }
    }
    return best;
}

constexpr int argmax_tile = 8 * block_size;

template<bool Tiled>
static __global__ void argmax_kernel(const float* logits, int ld, const int32_t* row_ids, int V, int32_t* ids, float* vals) {
    const int b = Tiled ? blockIdx.y : blockIdx.x;
    const int r = row_ids ? row_ids[b] : b;
    const float* row = logits + static_cast<size_t>(r) * ld;
    const int begin = Tiled ? blockIdx.x * argmax_tile : 0;
    const int end = Tiled ? min(V, begin + argmax_tile) : V;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    __shared__ unsigned long long warp_best[warp_count];
    unsigned long long best = (reinterpret_cast<uintptr_t>(row) & 15u) == 0
        ? local_argmax<true>(row, begin, end, tid)
        : local_argmax<false>(row, begin, end, tid);
    best = warp_max(best);
    if (lane == 0) warp_best[warp] = best;
    __syncthreads();
    if (warp == 0) {
        best = warp_max(lane < warp_count ? warp_best[lane] : 0);
        if (lane == 0) {
            const int id = static_cast<int>(~static_cast<uint32_t>(best));
            if (Tiled) {
                // The output id doubles as scratch. All contenders compare
                // the same total order, so CAS convergence is deterministic.
                int old = atomicCAS(ids + b, 0, 0);
                while (best > ((static_cast<unsigned long long>(logit_key(row[old])) << 32) | ~static_cast<uint32_t>(old))) {
                    const int seen = atomicCAS(ids + b, old, id);
                    if (seen == old) break;
                    old = seen;
                }
            } else {
                ids[b] = id;
                if (vals) vals[b] = row[id];
            }
        }
    }
}

static __global__ void argmax_values_kernel(const float* logits, int ld, const int32_t* row_ids, int B, const int32_t* ids, float* vals) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) {
        const int r = row_ids ? row_ids[b] : b;
        vals[b] = logits[static_cast<size_t>(r) * ld + ids[b]];
    }
}
static __device__ __forceinline__ void histogram_add(int* histogram, uint32_t bin, bool active) {
    const uint32_t active_lanes = __ballot_sync(0xffffffffu, active);
    if (active) {
        const uint32_t peers = __match_any_sync(active_lanes, bin);
        if ((threadIdx.x & 31) == __ffs(peers) - 1) atomicAdd(histogram + bin, __popc(peers));
    }
}

template<bool Aligned>
static __device__ __forceinline__ void radix_histogram(const float* row, int V, int shift, uint32_t mask,
                                                       uint32_t prior, int* histogram) {
    for (int base = 0; base < V; base += 4 * block_size) {
        const int v = base + 4 * threadIdx.x;
        uint32_t keys[4];
        load_keys<Aligned>(row, v, V, keys);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            histogram_add(histogram, (keys[i] >> shift) & 255u, v + i < V && (keys[i] & mask) == prior);
        }
    }
}

static __device__ __forceinline__ int warp_prefix(int x) {
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int p = __shfl_up_sync(0xffffffffu, x, offset);
        if (lane >= offset) x += p;
    }
    return x;
}

static __global__ void topk_kernel(const float* logits, int ld, const int32_t* row_ids, int V, int k, int32_t* out_ids, float* out_vals) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int r = row_ids ? row_ids[blockIdx.x] : static_cast<int>(blockIdx.x);
    const float* row = logits + static_cast<size_t>(r) * ld;
    const bool aligned = (reinterpret_cast<uintptr_t>(row) & 15u) == 0;
    const int count = min(k, V);
    // of IEEE-754 keys, which frequently concentrate into very few bins.
    __shared__ int histograms[warp_count][256];
    __shared__ uint32_t prefix;
    __shared__ int rank;
    __shared__ bool complete_bin;
    __shared__ int greater_offsets[warp_count], equal_offsets[warp_count];
    __shared__ uint32_t keys[max_k];
    __shared__ int32_t ids[max_k];

    if (count == V) {
        for (int v = tid; v < V; v += block_size) {
            keys[v] = logit_key(row[v]);
            ids[v] = v;
        }
    } else {
        if (tid == 0) {
            prefix = 0;
            rank = count;
        }
        __syncthreads();

        // Up to four byte-wise radix passes find the kth key or a prefix
        // whose entire selected bin belongs to the result.
        for (int shift = 24; shift >= 0; shift -= 8) {
            const uint32_t prior = prefix;
            const uint32_t mask = 0xffffff00u << shift;
            for (int j = tid; j < warp_count * 256; j += block_size) histograms[j / 256][j % 256] = 0;
            __syncthreads();
            if (aligned) radix_histogram<true>(row, V, shift, mask, prior, histograms[warp]);
            else radix_histogram<false>(row, V, shift, mask, prior, histograms[warp]);
            __syncthreads();
            if (tid < 256) {
                int sum = 0;
                #pragma unroll
                for (int w = 0; w < warp_count; ++w) sum += histograms[w][tid];
                histograms[0][tid] = sum;
            }
            __syncthreads();
            if (tid == 0) {
                int remaining = rank;
                int bin = 255;
                while (histograms[0][bin] < remaining) remaining -= histograms[0][bin--];
                prefix = prior | (static_cast<uint32_t>(bin) << shift);
                rank = remaining;
                complete_bin = remaining == histograms[0][bin];
            }
            __syncthreads();
            if (complete_bin) break;
        }
        const uint32_t threshold = prefix;

        // Assign contiguous ranges to warps, then use warp prefix counts to
        // retain the lowest-ID threshold ties without order-dependent atomics.
        constexpr int warp_tile = 32 * 4;
        const int tiles_per_warp = (V + warp_tile * warp_count - 1) / (warp_tile * warp_count);
        const int begin = warp * tiles_per_warp * warp_tile;
        const int end = min(begin + tiles_per_warp * warp_tile, (V + warp_tile - 1) / warp_tile * warp_tile);
        int greater = 0, equal = 0;
        for (int v = begin + 4 * lane; v < end; v += warp_tile) {
            uint32_t ks[4];
            if (aligned) load_keys<true>(row, v, V, ks);
            else load_keys<false>(row, v, V, ks);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                greater += v + i < V && ks[i] > threshold;
                equal += v + i < V && ks[i] == threshold;
            }
        }
        greater = __reduce_add_sync(0xffffffffu, greater);
        equal = __reduce_add_sync(0xffffffffu, equal);
        if (lane == 0) {
            greater_offsets[warp] = greater;
            equal_offsets[warp] = equal;
        }
        __syncthreads();
        if (tid == 0) {
            int ng = 0, ne = 0;
            for (int w = 0; w < warp_count; ++w) {
                const int g = greater_offsets[w];
                const int e = equal_offsets[w];
                greater_offsets[w] = ng;
                equal_offsets[w] = ne;
                ng += g;
                ne += e;
            }
            // If refinement stopped at a complete bin, the threshold is a
            // prefix lower bound; this also works for an exact kth key.
            rank = count - ng;
        }
        __syncthreads();
        const int ties_needed = rank;
        int gp = greater_offsets[warp];
        int ep = equal_offsets[warp];
        for (int base = begin; base < end; base += warp_tile) {
            const int v = base + 4 * lane;
            uint32_t ks[4];
            if (aligned) load_keys<true>(row, v, V, ks);
            else load_keys<false>(row, v, V, ks);
            int ng = 0, ne = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                ng += v + i < V && ks[i] > threshold;
                ne += v + i < V && ks[i] == threshold;
            }
            if (!__any_sync(0xffffffffu, ng != 0 || ne != 0)) continue;
            // Inclusive scans of the four adjacent ids per lane keep threshold
            // ties in exact token-id order, including a final partial tile.
            const int g = warp_prefix(ng), e = warp_prefix(ne);
            int local_g = gp + g - ng, local_e = ep + e - ne;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (v + i >= V) continue;
                int dst = -1;
                if (ks[i] > threshold) dst = local_g++;
                else if (ks[i] == threshold && local_e++ < ties_needed) dst = count - ties_needed + local_e - 1;
                if (dst >= 0) {
                    keys[dst] = ks[i];
                    ids[dst] = v + i;
                }
            }
            gp += __shfl_sync(0xffffffffu, g, 31);
            ep += __shfl_sync(0xffffffffu, e, 31);
        }
    }

    int n_pad = 1;
    while (n_pad < count) n_pad <<= 1;
    for (int i = count + tid; i < n_pad; i += block_size) {
        keys[i] = 0;
        ids[i] = INT_MAX;
    }
    __syncthreads();
    for (int size = 2; size <= n_pad; size <<= 1) {
        for (int stride = size / 2; stride > 0; stride >>= 1) {
            for (int i = tid; i < n_pad; i += block_size) {
                const int j = i ^ stride;
                if (j <= i) continue;
                const uint32_t ka = keys[i], kb = keys[j];
                const int32_t ia = ids[i], ib = ids[j];
                const bool a_better = ka > kb || (ka == kb && ia < ib);
                if (((i & size) == 0) != a_better) {
                    keys[i] = kb;
                    keys[j] = ka;
                    ids[i] = ib;
                    ids[j] = ia;
                }
            }
            __syncthreads();
        }
    }
    const size_t offset = static_cast<size_t>(blockIdx.x) * k;
    // When k exceeds V, preserve the fixed output stride with invalid-ID padding.
    for (int i = tid; i < k; i += block_size) {
        const int32_t id = i < count ? ids[i] : -1;
        out_ids[offset + i] = id;
        out_vals[offset + i] = id >= 0 ? row[id] : -CUDART_INF_F;
    }
}

static __global__ void sample_topk_kernel(const int32_t* ids, const float* vals, int k, const float* temperature,
                                         const float* top_p, const float* min_p, const int32_t* top_k,
                                         const float* uniform, int32_t* out_token) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t offset = static_cast<size_t>(b) * k;
    ids += offset;
    vals += offset;
    const int n = top_k[b] > 0 ? min(k, top_k[b]) : k;
    const float t = temperature[b];
    const float max_val = vals[0];
    if (n == 1 || t <= 0.0f || max_val == -CUDART_INF_F) {
        if (tid == 0) out_token[b] = ids[0];
        return;
    }
    __shared__ float weights[max_k];
    __shared__ float total;
    for (int i = tid; i < n; i += blockDim.x) {
        const float l = vals[i];
        float p = 0.0f;
        if (ids[i] >= 0 && l != -CUDART_INF_F) {
            p = l == max_val ? 1.0f : expf((l - max_val) / t);
        }
        weights[i] = p;
    }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) sum += weights[i];
        total = sum;
    }
    __syncthreads();
    for (int i = tid; i < n; i += blockDim.x) weights[i] /= total;
    __syncthreads();
    if (tid != 0) return;

    // Min-p and the nucleus threshold are measured against the original
    // softmax. Keep the crossing candidate and never a zero probability.
    const float min_weight = min_p[b] * weights[0];
    const float nucleus = top_p[b];
    float retained = 0.0f;
    int keep = 0;
    for (int i = 0; i < n; ++i) {
        const float p = weights[i];
        if (!(p > 0.0f && p >= min_weight)) break;
        retained += p;
        weights[i] = retained; // Cache the CDF using identical summation order.
        keep = i + 1;
        if (nucleus < 1.0f && retained >= nucleus) break;
    }
    if (keep == 0) {
        out_token[b] = ids[0];
        return;
    }
    const float draw = uniform[b] * retained;
    int lo = 0, hi = keep;
    while (lo < hi) {
        const int mid = lo + (hi - lo) / 2;
        if (draw < weights[mid]) hi = mid;
        else lo = mid + 1;
    }
    if (lo < keep) {
        out_token[b] = ids[lo];
        return;
    }
    // Rounding can put the draw at the final CDF boundary.
    out_token[b] = ids[keep - 1];
}

// Use raw logits (not the sampling distribution) and max-centered FP32
// accumulation. DeepConf uses positive mean surprisal over top-20, NOT
// mean log probability: a larger score is more confident in its convention.
static __global__ void confidence_batch_kernel(const float* logits, int ld, const int32_t* row_ids,
                                               int v, int k, const float* top_vals, float* out) {
    const int b = blockIdx.x;
    const int r = row_ids ? row_ids[b] : b;
    const float* row = logits + static_cast<size_t>(r) * ld;
    const float* top = top_vals + static_cast<size_t>(b) * k;
    float* dst = out + static_cast<size_t>(b) * 2;
    const float m = top[0];
    float sum = 0.f, exp_sum = 0.f;
    if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0) {
        const int v4 = v & ~3;
        for (int i = 4 * threadIdx.x; i < v4; i += 4 * block_size) {
            const float4 q = reinterpret_cast<const float4*>(row)[i / 4];
            const float x0 = q.x - m, x1 = q.y - m, x2 = q.z - m, x3 = q.w - m;
            sum += (x0 + x1) + (x2 + x3);
            exp_sum += (expf(x0) + expf(x1)) + (expf(x2) + expf(x3));
        }
        for (int i = v4 + threadIdx.x; i < v; i += block_size) {
            const float x = row[i] - m;
            sum += x;
            exp_sum += expf(x);
        }
    } else {
        for (int i = threadIdx.x; i < v; i += block_size) {
            const float x = row[i] - m;
            sum += x;
            exp_sum += expf(x);
        }
    }
    for (int delta = 16; delta; delta >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, delta);
        exp_sum += __shfl_down_sync(0xffffffffu, exp_sum, delta);
    }
    __shared__ float sums[warp_count], exps[warp_count];
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    if (!lane) { sums[warp] = sum; exps[warp] = exp_sum; }
    __syncthreads();
    if (warp == 0) {
        sum = lane < warp_count ? sums[lane] : 0.f;
        exp_sum = lane < warp_count ? exps[lane] : 0.f;
        for (int delta = 16; delta; delta >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
            exp_sum += __shfl_down_sync(0xffffffffu, exp_sum, delta);
        }
        if (!lane) {
            float top_sum = 0.f;
            for (int j = 0; j < k; ++j) top_sum += top[j] - m;
            const float lse = logf(exp_sum);
            dst[0] = lse - sum / v - logf(float(v)); // KL(U||p)
            dst[1] = lse - top_sum / k;              // -mean(log p_top20)
        }
    }
}

} // namespace

int zf_apply_token_penalties_indexed(float* logits, int ld, const int32_t* row_ids, int B, const int32_t* ids,
                                     const float* mul, const float* add, int P, cudaStream_t stream) {
    if (B <= 0 || P <= 0) return 0;
    token_penalties_kernel<<<dim3((P + block_size - 1) / block_size, B), block_size, 0, stream>>>(logits, ld, row_ids, ids, mul, add, P);
    return cudaGetLastError();
}

int zf_apply_token_penalties(float* logits, int ld, int B, const int32_t* ids, const float* mul, const float* add, int P,
                             cudaStream_t stream) {
    return zf_apply_token_penalties_indexed(logits, ld, nullptr, B, ids, mul, add, P, stream);
}

int zf_apply_bitmask_indexed(float* logits, int ld, const int32_t* row_ids, int B, int V, const uint32_t* mask,
                             int mask_words, cudaStream_t stream) {
    if (B <= 0 || V <= 0) return 0;
    bitmask_kernel<<<dim3((V + 4 * block_size - 1) / (4 * block_size), B), block_size, 0, stream>>>(logits, ld, row_ids, V, mask, mask_words);
    return cudaGetLastError();
}

int zf_apply_bitmask(float* logits, int ld, int B, int V, const uint32_t* mask, int mask_words, cudaStream_t stream) {
    return zf_apply_bitmask_indexed(logits, ld, nullptr, B, V, mask, mask_words, stream);
}

int zf_argmax_indexed(const float* logits, int ld, const int32_t* row_ids, int B, int V, int32_t* out_id, float* out_val, cudaStream_t stream) {
    if (B <= 0 || V <= 0) return 0;
    if (V >= 32768 && B < 64) {
        // A single CTA per large row leaves almost the whole GPU idle at
        // decode batch sizes. Tile across SMs without allocating a workspace.
        const cudaError_t init = cudaMemsetAsync(out_id, 0, static_cast<size_t>(B) * sizeof(int32_t), stream);
        if (init != cudaSuccess) return init;
        argmax_kernel<true><<<dim3((V - 1) / argmax_tile + 1, B), block_size, 0, stream>>>(logits, ld, row_ids, V, out_id, out_val);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess || !out_val) return status;
        argmax_values_kernel<<<(B + 31) / 32, 32, 0, stream>>>(logits, ld, row_ids, B, out_id, out_val);
    } else {
        argmax_kernel<false><<<B, block_size, 0, stream>>>(logits, ld, row_ids, V, out_id, out_val);
    }
    return cudaGetLastError();
}

int zf_argmax(const float* logits, int ld, int B, int V, int32_t* out_id, float* out_val, cudaStream_t stream) {
    return zf_argmax_indexed(logits, ld, nullptr, B, V, out_id, out_val, stream);
}

int zf_topk_indexed(const float* logits, int ld, const int32_t* row_ids, int B, int V, int k, int32_t* out_ids, float* out_vals, cudaStream_t stream) {
    if (B <= 0 || V <= 0 || k <= 0) return 0;
    if (k == 1) return zf_argmax_indexed(logits, ld, row_ids, B, V, out_ids, out_vals, stream);
    topk_kernel<<<B, block_size, 0, stream>>>(logits, ld, row_ids, V, k, out_ids, out_vals);
    return cudaGetLastError();
}

int zf_topk(const float* logits, int ld, int B, int V, int k, int32_t* out_ids, float* out_vals, cudaStream_t stream) {
    return zf_topk_indexed(logits, ld, nullptr, B, V, k, out_ids, out_vals, stream);
}

int zf_confidence_batch(const float* logits, int ld, const int32_t* row_ids, int B, int V, int32_t* top_ids,
                        float* top_vals, float* out, cudaStream_t stream) {
    if (B <= 0) return 0;
    if (V <= 0) return cudaErrorInvalidValue;
    const int k = min(V, 20);
    const int status = zf_topk_indexed(logits, ld, row_ids, B, V, k, top_ids, top_vals, stream);
    if (status != cudaSuccess) return status;
    confidence_batch_kernel<<<B, block_size, 0, stream>>>(logits, ld, row_ids, V, k, top_vals, out);
    return cudaGetLastError();
}

int zf_confidence(const float* logits, int V, int32_t* top_ids, float* top_vals,
                  float* out, cudaStream_t stream) {
    return zf_confidence_batch(logits, V, nullptr, 1, V, top_ids, top_vals, out, stream);
}

int zf_sample_topk(const int32_t* ids, const float* vals, int B, int k, const float* temperature, const float* top_p,
                   const float* min_p, const int32_t* top_k, const float* uniform, int32_t* out_token, cudaStream_t stream) {
    if (B <= 0 || k <= 0) return 0;
    const int threads = k <= 32 ? 32 : (k <= 128 ? 128 : block_size);
    sample_topk_kernel<<<B, threads, 0, stream>>>(ids, vals, k, temperature, top_p, min_p, top_k, uniform, out_token);
    return cudaGetLastError();
}
