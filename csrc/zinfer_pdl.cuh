#pragma once

#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

[[maybe_unused]] static inline int zf_device_cc_major() {
    static int cached[64] = {0};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0) == cudaSuccess) return maj;
        return 0;
    }
    int v = cached[dev];
    if (v == 0) {
        int maj = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            cached[dev] = maj;
            v = maj;
        }
    }
    return v;
}

[[maybe_unused]] static inline bool zf_pdl_enabled() {
    // PDL (cudaLaunchAttributeProgrammaticStreamSerialization) is supported only on sm_90+
    // (Hopper/Blackwell). Never emit PDL launch attributes on Ampere (sm_80/86) or Ada (sm_89).
    if (zf_device_cc_major() < 9) return false;
    static int env_pref = -1;
    if (env_pref < 0) {
        const char* env = getenv("ZINFER_PDL");
        env_pref = (env && env[0] == '0') ? 0 : 1;
    }
    return env_pref != 0;
}
[[maybe_unused]] static __device__ __forceinline__ void zf_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

[[maybe_unused]] static __device__ __forceinline__ void zf_pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Streaming 128-bit global load for one-shot W4 weights: avoids polluting L1 and marks
// 96 MB Blackwell L2 lines evict_first so activations, KV cache, and GDN states stay L2-resident.
[[maybe_unused]] static __device__ __forceinline__ uint4 zf_ld_stream_u4(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return *ptr;
#endif
}

template <typename Kernel, typename... Args>
[[maybe_unused]] static inline void zf_launch_pdl(dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                                                  Kernel kernel, Args... args) {
    if (zf_pdl_enabled()) {
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        cudaLaunchKernelEx(&cfg, kernel, args...);
    } else {
        kernel<<<grid, block, smem, stream>>>(args...);
    }
}
