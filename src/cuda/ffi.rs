//! Raw FFI: the CUDA runtime / cuBLAS subset zinfer uses plus every launcher declared in
//! `csrc/zinfer_kernels.h`. Semantics of each launcher are documented in the header; the Rust
//! signatures mirror it 1:1 (`int` -> `c_int`, pointers keep their constness).
#![allow(non_camel_case_types, clippy::too_many_arguments)]

use std::ffi::{c_char, c_int, c_void};

pub type cudaError_t = c_int;
pub type cudaStream_t = *mut c_void;
pub type cudaEvent_t = *mut c_void;
pub type cudaGraph_t = *mut c_void;
pub type cudaGraphExec_t = *mut c_void;
pub type cublasHandle_t = *mut c_void;
pub type cublasStatus_t = c_int;

pub const CUDA_SUCCESS: cudaError_t = 0;
pub const CUDA_ERROR_MEMORY_ALLOCATION: cudaError_t = 2;
pub const CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER: cudaError_t = 36;
pub const CUDA_ERROR_SET_ON_ACTIVE_PROCESS: cudaError_t = 708;
pub const CUDA_ERROR_NOT_SUPPORTED: cudaError_t = 801;
pub const CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED: cudaError_t = 900;
pub const CUDA_MEMCPY_H2D: c_int = 1;
pub const CUDA_MEMCPY_D2H: c_int = 2;
pub const CUDA_MEMCPY_D2D: c_int = 3;
pub const CUDA_HOST_ALLOC_PORTABLE: u32 = 0x01;
pub const CUDA_HOST_ALLOC_MAPPED: u32 = 0x02;
pub const CUDA_DEVICE_MAP_HOST: u32 = 0x08;
pub const CUDA_MEM_LOCATION_TYPE_NONE: c_int = 0;
pub const CUDA_MEMCPY_SRC_ACCESS_ORDER_STREAM: c_int = 1;
pub const CUDA_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL: c_int = 2;
pub const CUDA_MEMCPY_FLAG_DEFAULT: u32 = 0;
pub const CUDA_STREAM_NON_BLOCKING: u32 = 1;
pub const CUDA_EVENT_DISABLE_TIMING: u32 = 2;
pub const CUDA_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CUDA_STREAM_CAPTURE_STATUS_NONE: c_int = 0;
pub const CUDA_STREAM_CAPTURE_STATUS_ACTIVE: c_int = 1;
pub const CUDA_STREAM_CAPTURE_STATUS_INVALIDATED: c_int = 2;
pub const CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CUDA_DEV_ATTR_CAN_MAP_HOST_MEMORY: c_int = 19;
pub const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUDA_R_32F: c_int = 0;
pub const CUDA_R_16BF: c_int = 14;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;
pub const CUBLAS_DEFAULT_MATH: c_int = 0;
pub const ZF_Q_F32: i32 = 0;
pub const ZF_Q_BF16: i32 = 1;
pub const ZF_Q_W4G128: i32 = 2;
pub const ZF_Q_W3G128: i32 = 3;
pub const ZF_Q_FP8: i32 = 4;
pub const ZF_Q_NVFP4: i32 = 5;
pub const ZF_Q_W2G128: i32 = 6;
pub const ZF_Q_NVFP4_G16: i32 = 7;
/// `enum ZfKvType`.
pub const ZF_KV_F16: i32 = 0;
pub const ZF_KV_Q8: i32 = 1;
pub const ZF_KV_Q4: i32 = 2;
pub const ZF_KV_SEALKV3: i32 = 3;
pub const ZF_KV_SEALKV2: i32 = 4;
pub const ZF_KV_SEALKV4: i32 = 5;
pub const ZF_KV_SEALKV2_QJL: i32 = 6;
pub const ZF_KV_SEALKV25_POLAR: i32 = 7;


/// `ZF_KV_BLOCK`: tokens per paged KV block.
pub const ZF_KV_BLOCK: usize = 16;
/// `ZF_QSA_SCORE_TILE`: row tile size used by `zf_qsa_select` to bound score scratch VRAM.
pub const ZF_QSA_SCORE_TILE: usize = 64;
/// Mission #44: max sibling DoRA branches fused into a single `zf_dora_fused_add_multi_f32_bf16` launch.
pub const ZF_DORA_MAX_FUSED_BRANCHES: usize = 4;
/// Mission #45: max token rows `m` supported by `zf_dora_fused_add_multi_f32_bf16` (covers `B=4 x N=8 = 32`).
pub const ZF_DORA_FUSED_MAX_M: usize = 32;

/// `struct ZfDoraBranchDesc`: one BF16 DoRA low-rank branch `y += scale * ((x @ A^T) @ B^T)`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZfDoraBranchDesc {
    pub a_bf16: *const u16,
    pub b_bf16: *const u16,
    pub y: *mut f32,
    pub ldy: c_int,
    pub out_dim: c_int,
    pub rank: c_int,
    pub scale: f32,
}
/// `struct cudaMemLocation` (CUDA 13.5 driver_types.h: sizeof=8, alignof=4).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct cudaMemLocation {
    pub loc_type: c_int,
    pub id: c_int,
}

/// `struct cudaMemcpyAttributes` (CUDA 13.5 driver_types.h: sizeof=24, alignof=4).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct cudaMemcpyAttributes {
    pub src_access_order: c_int,
    pub src_loc_hint: cudaMemLocation,
    pub dst_loc_hint: cudaMemLocation,
    pub flags: u32,
}

/// `struct ZfWeight`: one linear weight `W[n][k]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZfWeight {
    pub data: *const c_void,
    pub scales: *const c_void,
    pub scale2: *const f32,
    pub qtype: i32,
    pub n: i32,
    pub k: i32,
    pub _pad: i32,
}

/// `struct ZfExpertWeight`: `n_experts` equally shaped `[n][k]` weights stored back to back.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZfExpertWeight {
    pub data: *const c_void,
    pub scales: *const c_void,
    pub scale2: *const f32,
    pub qtype: i32,
    pub n_experts: i32,
    pub n: i32,
    pub k: i32,
}

unsafe extern "C" {
    // ---------------- CUDA runtime ----------------
    pub fn cudaGetDeviceCount(count: *mut c_int) -> cudaError_t;
    pub fn cudaGetDevice(device: *mut c_int) -> cudaError_t;
    pub fn cudaSetDevice(device: c_int) -> cudaError_t;
    pub fn cudaSetDeviceFlags(flags: u32) -> cudaError_t;
    pub fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> cudaError_t;
    pub fn cudaDeviceGetPCIBusId(pci_bus_id: *mut c_char, len: c_int, device: c_int) -> cudaError_t;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> cudaError_t;
    pub fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> cudaError_t;
    pub fn cudaFree(ptr: *mut c_void) -> cudaError_t;
    pub fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> cudaError_t;
    pub fn cudaHostAlloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> cudaError_t;
    pub fn cudaHostGetDevicePointer(p_device: *mut *mut c_void, p_host: *mut c_void, flags: u32) -> cudaError_t;
    pub fn cudaFreeHost(ptr: *mut c_void) -> cudaError_t;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int) -> cudaError_t;
    pub fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int, stream: cudaStream_t) -> cudaError_t;
    #[cfg(zinfer_cuda_13)]
    pub fn cudaMemcpyBatchAsync(
        dsts: *const *mut c_void,
        srcs: *const *const c_void,
        sizes: *const usize,
        count: usize,
        attrs: *mut cudaMemcpyAttributes,
        attrs_idxs: *mut usize,
        num_attrs: usize,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn cudaMemcpy2DAsync(
        dst: *mut c_void,
        dpitch: usize,
        src: *const c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: c_int,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn cudaMemsetAsync(ptr: *mut c_void, value: c_int, count: usize, stream: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamCreateWithFlags(stream: *mut cudaStream_t, flags: u32) -> cudaError_t;
    pub fn cudaStreamDestroy(stream: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamSynchronize(stream: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamWaitEvent(stream: cudaStream_t, event: cudaEvent_t, flags: u32) -> cudaError_t;
    pub fn cudaEventCreateWithFlags(event: *mut cudaEvent_t, flags: u32) -> cudaError_t;
    pub fn cudaEventDestroy(event: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventRecord(event: cudaEvent_t, stream: cudaStream_t) -> cudaError_t;
    pub fn cudaEventSynchronize(event: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventElapsedTime(ms: *mut f32, start: cudaEvent_t, end: cudaEvent_t) -> cudaError_t;
    pub fn cudaStreamBeginCapture(stream: cudaStream_t, mode: c_int) -> cudaError_t;
    pub fn cudaStreamEndCapture(stream: cudaStream_t, graph: *mut cudaGraph_t) -> cudaError_t;
    pub fn cudaStreamIsCapturing(stream: cudaStream_t, capture_status: *mut c_int) -> cudaError_t;
    pub fn cudaGraphInstantiate(exec: *mut cudaGraphExec_t, graph: cudaGraph_t, flags: u64) -> cudaError_t;
    pub fn cudaGraphLaunch(exec: cudaGraphExec_t, stream: cudaStream_t) -> cudaError_t;
    pub fn cudaGraphExecDestroy(exec: cudaGraphExec_t) -> cudaError_t;
    pub fn cudaGraphDestroy(graph: cudaGraph_t) -> cudaError_t;
    pub fn cudaGetLastError() -> cudaError_t;
    pub fn cudaGetErrorString(err: cudaError_t) -> *const c_char;
    pub fn cudaDeviceSynchronize() -> cudaError_t;

    // ---------------- cuBLAS ----------------
    pub fn cublasCreate_v2(handle: *mut cublasHandle_t) -> cublasStatus_t;
    pub fn cublasDestroy_v2(handle: cublasHandle_t) -> cublasStatus_t;
    pub fn cublasSetStream_v2(handle: cublasHandle_t, stream: cudaStream_t) -> cublasStatus_t;
    pub fn cublasSetWorkspace_v2(handle: cublasHandle_t, workspace: *mut c_void, bytes: usize) -> cublasStatus_t;
    pub fn cublasSetMathMode(handle: cublasHandle_t, mode: c_int) -> cublasStatus_t;
    pub fn cublasGemmEx(
        handle: cublasHandle_t,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        a_type: c_int,
        lda: c_int,
        b: *const c_void,
        b_type: c_int,
        ldb: c_int,
        beta: *const c_void,
        c: *mut c_void,
        c_type: c_int,
        ldc: c_int,
        compute_type: c_int,
        algo: c_int,
    ) -> cublasStatus_t;

    // ---------------- zinfer_kernels.h: geometry ----------------
    pub fn zf_kv_row_bytes(kv_dtype: c_int, head_dim: c_int) -> usize;
    pub fn zf_kv_k_block_bytes(kv_dtype: c_int, head_dim: c_int) -> usize;
    pub fn zf_kv_v_block_bytes(kv_dtype: c_int, head_dim: c_int) -> usize;
    pub fn zf_idx_pool_row_bytes(idx_dim: c_int) -> usize;
    // ---------------- zinfer_w4_moe.cu (Slice A) ----------------
    pub fn zf_linear(
        x: *const f32,
        ldx: c_int,
        w: ZfWeight,
        y: *mut f32,
        ldy: c_int,
        m: c_int,
        accumulate: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_f32_to_bf16(
        src: *const f32,
        lds: c_int,
        rows: c_int,
        cols: c_int,
        dst: *mut u16,
        ldd: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_quantize_bf16_to_w4g128(
        src_bf16: *const u16,
        rows: c_int,
        k: c_int,
        dst_q: *mut u8,
        dst_scales: *mut u16,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_quantize_bf16_to_nvfp4_g16(
        src_bf16: *const u16,
        n_experts: c_int,
        n: c_int,
        k: c_int,
        split_half: c_int,
        dst_q: *mut u8,
        dst_scales: *mut u8,
        dst_scale2: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_moe_set_policy(gateup_r4: c_int, down_r4: c_int);
    pub fn zf_nvfp4_moe_set_hfma2(enable: c_int);
    pub fn zf_nvfp4_moe_pack_act_h2(
        x: *const f32,
        ldx: c_int,
        rows: c_int,
        k_dim: c_int,
        out_h2: *mut u32,
        out_scales: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_g16_moe_gate_up_swiglu_pre(
        x: *const f32,
        ldx: c_int,
        x_h2: *const u32,
        x_scales: *const f32,
        t: c_int,
        topk_idx: *const i32,
        top_k: c_int,
        w_gate_up: ZfExpertWeight,
        act: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_g16_moe_down_pre(
        act: *const f32,
        act_h2: *const u32,
        act_scales: *const f32,
        t: c_int,
        topk_idx: *const i32,
        top_k: c_int,
        w_down: ZfExpertWeight,
        out_pairs: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_moe_lowm_dedup_pack(
        topk_idx: *const i32,
        pairs: c_int,
        n_experts: c_int,
        active_experts: *mut i32,
        expert_offsets: *mut i32,
        expert_counts: *mut i32,
        sorted_pairs: *mut i32,
        d_num_active: *mut i32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_g16_moe_gate_up_swiglu_lowm_grouped(
        x: *const f32,
        ldx: c_int,
        t: c_int,
        top_k: c_int,
        w_gate_up: ZfExpertWeight,
        active_experts: *const i32,
        expert_offsets: *const i32,
        expert_counts: *const i32,
        sorted_pairs: *const i32,
        d_num_active: *const i32,
        act: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_g16_moe_down_lowm_grouped(
        act: *const f32,
        t: c_int,
        top_k: c_int,
        w_down: ZfExpertWeight,
        active_experts: *const i32,
        expert_offsets: *const i32,
        expert_counts: *const i32,
        sorted_pairs: *const i32,
        d_num_active: *const i32,
        out_pairs: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_moe_set_sm120_mma(mode: c_int);
    pub fn zf_nvfp4_moe_set_sm120_mma_g16(enable: c_int);
    pub fn zf_nvfp4_moe_get_sm120_mma_g16() -> c_int;
    pub fn zf_nvfp4_moe_quant_act_e2m1(
        x: *const f32,
        ldx: c_int,
        rows: c_int,
        k_dim: c_int,
        out_q: *mut u8,
        out_sf: *mut u8,
        out_s2: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_g16_moe_gate_up_swiglu_grouped_sm120_mma(
        x_q: *const u8,
        x_sf: *const u8,
        x_s2: *const f32,
        t: c_int,
        top_k: c_int,
        w_gate_up: ZfExpertWeight,
        u_exp: *const i32,
        u_off: *const i32,
        u_cnt: *const i32,
        u_pairs: *const i32,
        u_num: *const i32,
        act: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_g16_moe_down_grouped_sm120_mma(
        act_q: *const u8,
        act_sf: *const u8,
        act_s2: *const f32,
        t: c_int,
        top_k: c_int,
        w_down: ZfExpertWeight,
        u_exp: *const i32,
        u_off: *const i32,
        u_cnt: *const i32,
        u_pairs: *const i32,
        u_num: *const i32,
        out_pairs: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_g16_moe_gate_up_swiglu_sm120_mma(
        x_q: *const u8,
        x_sf: *const u8,
        x_s2: *const f32,
        t: c_int,
        topk_idx: *const i32,
        top_k: c_int,
        w_gate_up: ZfExpertWeight,
        act: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_g16_moe_down_sm120_mma(
        act_q: *const u8,
        act_sf: *const u8,
        act_s2: *const f32,
        t: c_int,
        topk_idx: *const i32,
        top_k: c_int,
        w_down: ZfExpertWeight,
        out_pairs: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_g16_moe_fused_direct_sm120_mma(
        x_q: *const u8,
        x_sf: *const u8,
        x_s2: *const f32,
        t: c_int,
        topk_idx: *const i32,
        top_k: c_int,
        w_gate_up: ZfExpertWeight,
        w_down: ZfExpertWeight,
        out_pairs: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_fp8_blas_create() -> *mut c_void;
    pub fn zf_fp8_blas_destroy(handle: *mut c_void);
    pub fn zf_fp8_prewarm_shape(handle: *mut c_void, n: c_int, k: c_int, ms: *const i32, n_ms: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_fp8_prewarm_weight(handle: *mut c_void, w: ZfWeight, ms: *const i32, n_ms: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_fp8_prewarm_heuristic(handle: *mut c_void, n: c_int, k: c_int, ldy: c_int, ms: *const i32, n_ms: c_int) -> c_int;
    pub fn zf_quantize_bf16_to_fp8_rowwise(
        src_bf16: *const u16,
        rows: c_int,
        k: c_int,
        dst_fp8: *mut u8,
        dst_scales: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_fp8_quantize_f32(
        x: *const f32,
        ldx: c_int,
        m: c_int,
        k: c_int,
        x_fp8_buf: *mut u8,
        x_scales_buf: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_fp8_linear_prequant(
        handle: *mut c_void,
        x_f32_fallback: *const f32,
        ldx: c_int,
        x_fp8_buf: *const u8,
        x_scales_buf: *const f32,
        w: ZfWeight,
        y: *mut f32,
        ldy: c_int,
        m: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_fp8_linear_prequant_raw(
        handle: *mut c_void,
        x_fp8_buf: *const u8,
        w: ZfWeight,
        y: *mut f32,
        ldy: c_int,
        m: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_fp8_linear(
        handle: *mut c_void,
        x: *const f32,
        ldx: c_int,
        w: ZfWeight,
        y: *mut f32,
        ldy: c_int,
        m: c_int,
        x_fp8_buf: *mut u8,
        x_scales_buf: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_scales_bytes(rows: c_int, k: c_int) -> usize;
    pub fn zf_nvfp4_prewarm_shape(handle: *mut c_void, n: c_int, k: c_int, ms: *const i32, n_ms: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_nvfp4_prewarm_weight(handle: *mut c_void, w: ZfWeight, ms: *const i32, n_ms: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_nvfp4_prewarm_heuristic(handle: *mut c_void, n: c_int, k: c_int, ldy: c_int, ms: *const i32, n_ms: c_int) -> c_int;
    pub fn zf_algo_cache_capacity() -> u32;
    pub fn zf_algo_cache_slot(m: c_int, n: c_int, k: c_int, ldy: c_int) -> u32;
    pub fn zf_algo_cache_prefill_bucket(m: c_int) -> c_int;
    pub fn zf_algo_cache_cpu_selftest() -> c_int;
    pub fn zf_quantize_bf16_to_nvfp4(
        src_bf16: *const u16,
        rows: c_int,
        k: c_int,
        dst_fp4: *mut u8,
        dst_scales: *mut u8,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_quantize_fp8_to_nvfp4(
        src_fp8: *const u8,
        src_scales: *const f32,
        rows: c_int,
        k: c_int,
        dst_fp4: *mut u8,
        dst_scales: *mut u8,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_quantize_f32(
        x: *const f32,
        ldx: c_int,
        m: c_int,
        k: c_int,
        x_fp4_buf: *mut u8,
        x_sf_buf: *mut u8,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_quantize_f32_bf16(
        x: *const f32,
        ldx: c_int,
        m: c_int,
        k: c_int,
        x_fp4_buf: *mut u8,
        x_sf_buf: *mut u8,
        dst_bf16: *mut u16,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_silu_mul_nvfp4(
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        rows: c_int,
        n: c_int,
        y_opt: *mut f32,
        ldy: c_int,
        dst_fp4: *mut u8,
        dst_sf: *mut u8,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_silu_mul_nvfp4_bf16(
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        rows: c_int,
        n: c_int,
        y_opt: *mut f32,
        ldy: c_int,
        dst_fp4: *mut u8,
        dst_sf: *mut u8,
        dst_bf16: *mut u16,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_gated_rmsnorm_nvfp4(
        o: *mut f32,
        z: *const f32,
        ldz: c_int,
        w: *const f32,
        t: c_int,
        hv: c_int,
        dv: c_int,
        eps: f32,
        write_f32: c_int,
        dst_fp4: *mut u8,
        dst_sf: *mut u8,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_gated_rmsnorm_nvfp4_bf16(
        o: *mut f32,
        z: *const f32,
        ldz: c_int,
        w: *const f32,
        t: c_int,
        hv: c_int,
        dv: c_int,
        eps: f32,
        write_f32: c_int,
        dst_fp4: *mut u8,
        dst_sf: *mut u8,
        dst_bf16: *mut u16,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_hc_up_mix_t_nvfp4(
        xn: *const f32,
        lo: *const f32,
        ld_lo: c_int,
        w_up_t: *const u16,
        t: c_int,
        hc: c_int,
        d: c_int,
        r: c_int,
        mixed: *mut f32,
        mixed_bf16: *mut u16,
        dst_fp4: *mut u8,
        dst_sf: *mut u8,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_rmsnorm_nvfp4(
        x: *const f32,
        ldx: c_int,
        w: *const f32,
        w_off: f32,
        rows: c_int,
        dim: c_int,
        eps: f32,
        y_opt: *mut f32,
        ldy: c_int,
        dst_fp4: *mut u8,
        dst_sf: *mut u8,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_linear_prequant(
        handle: *mut c_void,
        x_fp4_buf: *const u8,
        x_sf_buf: *const u8,
        w: ZfWeight,
        y: *mut f32,
        ldy: c_int,
        m: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_linear(
        handle: *mut c_void,
        x: *const f32,
        ldx: c_int,
        w: ZfWeight,
        y: *mut f32,
        ldy: c_int,
        m: c_int,
        x_fp4_buf: *mut u8,
        x_sf_buf: *mut u8,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dequant_weight(w: ZfWeight, out: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_embed(
        table: *const u16,
        tokens: *const i32,
        t: c_int,
        d: c_int,
        n_streams: c_int,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_embed_w4(
        qdata: *const u8,
        scales: *const c_void,
        tokens: *const i32,
        t: c_int,
        d: c_int,
        n_streams: c_int,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_embed_soft(
        table: *const u16,
        soft_ids: *const i32,
        soft_weights: *const f32,
        t: c_int,
        k: c_int,
        d: c_int,
        n_streams: c_int,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_embed_w4_soft(
        qdata: *const u8,
        scales: *const c_void,
        soft_ids: *const i32,
        soft_weights: *const f32,
        t: c_int,
        k: c_int,
        d: c_int,
        n_streams: c_int,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_scatter_mm_embeds_bf16(
        mm_embeds_bf16: *const u16,
        mm_rows: *const i32,
        n_mm: c_int,
        d: c_int,
        n_streams: c_int,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_rmsnorm(
        x: *const f32,
        ldx: c_int,
        w: *const f32,
        w_rows: c_int,
        w_off: f32,
        rows: c_int,
        dim: c_int,
        eps: f32,
        y: *mut f32,
        ldy: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_layernorm(
        x: *const f32,
        ldx: c_int,
        w: *const f32,
        b: *const f32,
        rows: c_int,
        dim: c_int,
        eps: f32,
        y: *mut f32,
        ldy: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_silu_mul(
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        rows: c_int,
        n: c_int,
        y: *mut f32,
        ldy: c_int,
        y_bf16: *mut u16,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_axpy(x: *const f32, z: *const f32, alpha: f32, n: i64, y: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_gather_rows(
        src: *const f32,
        ld_src: c_int,
        rows: *const i32,
        n_rows: c_int,
        width: c_int,
        dst: *mut f32,
        ld_dst: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_moe_router_topk(
        logits: *const f32,
        ld: c_int,
        t: c_int,
        n_experts: c_int,
        top_k: c_int,
        topk_idx: *mut i32,
        topk_w: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_moe_group_experts(
        topk_idx: *const i32,
        pairs: c_int,
        n_experts: c_int,
        u_exp: *mut i32,
        u_off: *mut i32,
        u_cnt: *mut i32,
        u_pairs: *mut i32,
        u_num: *mut i32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_moe_gate_up_swiglu(
        x: *const f32,
        ldx: c_int,
        t: c_int,
        topk_idx: *const i32,
        top_k: c_int,
        w_gate_up: ZfExpertWeight,
        act: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_pack_moe_act_f32_to_h2(
        qtype: c_int,
        x: *const f32,
        ldx: c_int,
        rows: c_int,
        k: c_int,
        out_h2: *mut u32,
        out_scales: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_pack_w4_act_f32_to_h2(
        x: *const f32,
        ldx: c_int,
        rows: c_int,
        k: c_int,
        out_h2: *mut u32,
        out_scales: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_moe_gate_up_swiglu_grouped(
        x: *const f32,
        ldx: c_int,
        x_h2: *const u32,
        x_scales: *const f32,
        t: c_int,
        top_k: c_int,
        w_gate_up: ZfExpertWeight,
        u_exp: *const i32,
        u_off: *const i32,
        u_cnt: *const i32,
        u_pairs: *const i32,
        u_num: *const i32,
        act: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_moe_down(
        act: *const f32,
        t: c_int,
        topk_idx: *const i32,
        top_k: c_int,
        w_down: ZfExpertWeight,
        out_pairs: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_moe_down_grouped(
        act: *const f32,
        act_h2: *const u32,
        act_scales: *const f32,
        t: c_int,
        top_k: c_int,
        w_down: ZfExpertWeight,
        u_exp: *const i32,
        u_off: *const i32,
        u_cnt: *const i32,
        u_pairs: *const i32,
        u_num: *const i32,
        out_pairs: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_moe_combine(
        out_pairs: *const f32,
        topk_w: *const f32,
        t: c_int,
        top_k: c_int,
        d: c_int,
        shared: *const f32,
        ld_shared: c_int,
        shared_gate_logit: *const f32,
        ld_sg: c_int,
        y: *mut f32,
        ldy: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_hc_lo_silu(lo: *mut f32, ld: c_int, t: c_int, n: c_int, scale: f32, stream: cudaStream_t) -> c_int;
    pub fn zf_hc_mix(xn: *const f32, gate: *const f32, t: c_int, hc: c_int, d: c_int, mixed: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_hc_up_mix(
        xn: *const f32,
        lo: *const f32,
        ld_lo: c_int,
        w_up: ZfWeight,
        t: c_int,
        hc: c_int,
        d: c_int,
        r: c_int,
        mixed: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_hc_combine(
        res: *mut f32,
        y: *const f32,
        ldy: c_int,
        inject: *const f32,
        ld_inject: c_int,
        inj_scale: f32,
        chan_gate: *const f32,
        t: c_int,
        hc: c_int,
        d: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_bf16_dot_small_n(
        x: *const f32,
        ldx: c_int,
        w: ZfWeight,
        y: *mut f32,
        ldy: c_int,
        m: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_remap_draft_ids(
        src: *const i32,
        dst: *mut i32,
        n: c_int,
        prefix_cap: c_int,
        tail_start: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mtp_set_tokens(
        meta_dev: *mut i32,
        tokens: *const i32,
        c: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mtp_advance_meta(
        meta_dev: *mut i32,
        next_tokens: *const i32,
        c: c_int,
        mtp_window_blocks: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_rmsnorm_f32_bf16(
        x: *const f32,
        ldx: c_int,
        w: *const f32,
        w_rows: c_int,
        w_off: f32,
        rows: c_int,
        dim: c_int,
        eps: f32,
        y: *mut f32,
        ldy: c_int,
        y_bf16: *mut u16,
        ld_bf16: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_transpose_bf16(
        src: *const u16,
        dst: *mut u16,
        rows: c_int,
        cols: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_hc_up_mix_t(
        xn: *const f32,
        lo: *const f32,
        ld_lo: c_int,
        w_up_t: *const u16,
        t: c_int,
        hc: c_int,
        d: c_int,
        r: c_int,
        mixed: *mut f32,
        mixed_bf16: *mut u16,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_hc_combine_rmsnorm_f32_bf16(
        res: *mut f32,
        y: *const f32,
        ldy: c_int,
        inject: *const f32,
        ld_inject: c_int,
        inj_scale: f32,
        chan_gate: *const f32,
        norm_w: *const f32,
        w_off: f32,
        eps: f32,
        t: c_int,
        hc: c_int,
        d: c_int,
        xn: *mut f32,
        x_bf16: *mut u16,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_restore_prefix_region(
        pool: *mut c_void,
        prefixes: *const c_void,
        slots: *const i32,
        accs: *const i32,
        k: c_int,
        sd: c_int,
        stride_bytes: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_bf16_gemm_small_n_bf16in(
        x: *const u16,
        ldx: c_int,
        w: ZfWeight,
        y: *mut f32,
        ldy: c_int,
        m: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    // ---------------- zinfer_deltanet.cu (Slice B) ----------------
    pub fn zf_conv_save_prefixes(
        x: *const f32,
        ldx: c_int,
        pool: *const f32,
        slot_ids: *const i32,
        cu_seqlens: *const i32,
        b: c_int,
        c: c_int,
        hist: c_int,
        prefixes: *mut f32,
        prefix_count: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_conv1d_silu(
        x: *const f32,
        ldx: c_int,
        w: *const f32,
        conv_k: c_int,
        conv_state_pool: *mut f32,
        slot_ids: *const i32,
        cu_seqlens: *const i32,
        b: c_int,
        c: c_int,
        out: *mut f32,
        prefixes: *mut f32,
        prefix_count: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_conv1d_silu_preview_p1(
        x: *const f32,
        ldx: c_int,
        w: *const f32,
        conv_k: c_int,
        pre_conv_pool: *const f32,
        p1_prefixes: *const f32,
        prefix_count: c_int,
        slot_ids: *const i32,
        cu_seqlens: *const i32,
        b: c_int,
        c: c_int,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_prep(
        qkv: *mut f32,
        t: c_int,
        hk: c_int,
        hv: c_int,
        dk: c_int,
        dv: c_int,
        ba: *const f32,
        ld_ba: c_int,
        a_log: *const f32,
        dt_bias: *const f32,
        g: *mut f32,
        beta: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_recurrent(
        qkv: *const f32,
        g: *const f32,
        beta: *const f32,
        ssm_state_pool: *mut f32,
        alt_pool: *mut f32,
        buf_sel: *const i32,
        slot_ids: *const i32,
        cu_seqlens: *const i32,
        b: c_int,
        hk: c_int,
        hv: c_int,
        dk: c_int,
        dv: c_int,
        out: *mut f32,
        prefixes: *mut f32,
        prefix_count: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_recurrent_rank1(
        qkv: *const f32,
        g: *const f32,
        beta: *const f32,
        ssm_state_pool: *mut f32,
        slot_ids: *const i32,
        cu_seqlens: *const i32,
        b: c_int,
        hk: c_int,
        hv: c_int,
        out: *mut f32,
        prefixes_s0: *mut f32,
        rank1: *mut f32,
        prefix_count: c_int,
        buf_sel: *const i32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_recurrent128_preview_p1(
        qkv: *const f32,
        g: *const f32,
        beta: *const f32,
        p1_s0_pool: *const f32,
        p1_alt_pool: *const f32,
        buf_sel: *const i32,
        p1_rank1: *const f32,
        prefix_count: c_int,
        slot_ids: *const i32,
        cu_seqlens: *const i32,
        b: c_int,
        hk: c_int,
        hv: c_int,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_set_splitv4(enable: c_int);
    pub fn zf_gdn_set_verify_chunk(enable: c_int);
    pub fn zf_gdn_set_treewy(mode: c_int);
    pub fn zf_gdn_treewy_verify128(
        qkv: *const f32,
        g: *const f32,
        beta: *const f32,
        ssm_state_pool: *mut f32,
        slot_ids: *const i32,
        cu_seqlens: *const i32,
        b: c_int,
        hk: c_int,
        hv: c_int,
        out: *mut f32,
        prefixes_s0: *mut f32,
        rank1: *mut f32,
        prefix_count: c_int,
        buf_sel: *const i32,
        parent_idx: *const i32,
        parent_stride: c_int,
        ring_len_dev: *const i32,
        write_dst: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_replay_prefix128(
        ssm_state_pool: *mut f32,
        prefixes_s0: *mut f32,
        rank1: *const f32,
        slot: c_int,
        accepted_len: c_int,
        prefix_count: c_int,
        hv: c_int,
        buf_sel: *const i32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_replay_prefix128_batch(
        ssm_state_pool: *mut f32,
        prefixes_s0: *mut f32,
        rank1: *const f32,
        slots: *const i32,
        acc_lens: *const i32,
        count: c_int,
        prefix_count: c_int,
        hv: c_int,
        buf_sel: *const i32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_chunk_prefill(
        qkv: *const f32,
        g: *const f32,
        beta: *const f32,
        ssm_state_pool: *mut f32,
        alt_pool: *mut f32,
        buf_sel: *const i32,
        slot_ids: *const i32,
        cu_seqlens: *const i32,
        b: c_int,
        hk: c_int,
        hv: c_int,
        dk: c_int,
        dv: c_int,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_gated_rmsnorm(
        o: *mut f32,
        z: *const f32,
        ldz: c_int,
        w: *const f32,
        t: c_int,
        hv: c_int,
        dv: c_int,
        eps: f32,
        out_bf16: *mut u16,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ple_gate(
        res: *const f32,
        key: *const f32,
        value: *const f32,
        w_key: *const f32,
        w_query: *const f32,
        w_conv: *const f32,
        t: c_int,
        hc: c_int,
        d: c_int,
        eps: f32,
        gated: *mut f32,
        normed: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ple_conv_residual(
        res: *mut f32,
        gated: *const f32,
        normed: *const f32,
        w: *const f32,
        conv_k: c_int,
        dilation: c_int,
        state_pool: *mut f32,
        slot_ids: *const i32,
        cu_seqlens: *const i32,
        b: c_int,
        hd: c_int,
        stream: cudaStream_t,
    ) -> c_int;

    // ---------------- zinfer_attn_qsa.cu (Slice C) ----------------
    pub fn zf_head_rmsnorm_rope(
        x: *mut f32,
        ld: c_int,
        t: c_int,
        n_heads: c_int,
        head_stride: c_int,
        head_dim: c_int,
        w: *const f32,
        w_off: f32,
        eps: f32,
        apply_norm: c_int,
        positions: *const i32,
        rot_dim: c_int,
        theta: f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_head_rmsnorm_rope_qk(
        q: *mut f32,
        ld_q: c_int,
        n_q: c_int,
        q_stride: c_int,
        w_q: *const f32,
        k: *mut f32,
        ld_k: c_int,
        n_kv: c_int,
        k_stride: c_int,
        w_k: *const f32,
        t: c_int,
        head_dim: c_int,
        w_off: f32,
        eps: f32,
        apply_norm: c_int,
        positions: *const i32,
        rot_dim: c_int,
        theta: f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_head_rmsnorm_mrope(
        x: *mut f32,
        ld: c_int,
        t: c_int,
        n_heads: c_int,
        head_stride: c_int,
        head_dim: c_int,
        w: *const f32,
        w_off: f32,
        eps: f32,
        apply_norm: c_int,
        pos_3d: *const i32,
        sec_t: c_int,
        sec_h: c_int,
        sec_w: c_int,
        rot_dim: c_int,
        theta: f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_kv_append(
        k: *const f32,
        ld_k: c_int,
        v: *const f32,
        ld_v: c_int,
        slot_mapping: *const i32,
        t: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        kv_dtype: c_int,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_kv_append_sealkv(
        k: *const f32,
        ld_k: c_int,
        v: *const f32,
        ld_v: c_int,
        token_seq: *const i32,
        token_slot: *const i32,
        positions: *const i32,
        cu_seqlens: *const i32,
        slot_ids: *const i32,
        block_tables: *const i32,
        max_blocks: c_int,
        window_blocks: c_int,
        b: c_int,
        t: c_int,
        n_kv_heads: c_int,
        head_dim: c_int,
        kv_dtype: c_int,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        sink_read: *const c_void,
        sink_write: *mut c_void,
        tail_read: *const c_void,
        tail_write: *mut c_void,
        tail_prefixes: *mut c_void,
        prefix_count: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_sealkv2_qjl_set_tail_blocks(blocks: c_int);
    pub fn zf_sealkv2_qjl_get_tail_blocks() -> c_int;
    pub fn zf_attn_paged(
        q: *const f32,
        ld_q: c_int,
        q_head_stride: c_int,
        gate: *const f32,
        ld_gate: c_int,
        gate_head_stride: c_int,
        k_cache: *const c_void,
        v_cache: *const c_void,
        kv_dtype: c_int,
        block_tables: *const i32,
        max_blocks: c_int,
        window_blocks: c_int,
        token_seq: *const i32,
        token_slot: *const i32,
        cu_seqlens: *const i32,
        positions: *const i32,
        qsa_sel: *const i32,
        qsa_nsel: *const i32,
        sel_cap: c_int,
        ratio: c_int,
        t: c_int,
        hq: c_int,
        hkv: c_int,
        head_dim: c_int,
        scale: f32,
        sealkv_sink: *const c_void,
        sealkv_tail: *const c_void,
        current_k: *const f32,
        current_v: *const f32,
        ld_kv: c_int,
        out: *mut f32,
        ld_out: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_attn_paged_preview_p1(
        q: *const f32,
        ld_q: c_int,
        q_head_stride: c_int,
        gate: *const f32,
        ld_gate: c_int,
        gate_head_stride: c_int,
        k_cache: *const c_void,
        v_cache: *const c_void,
        kv_dtype: c_int,
        block_tables: *const i32,
        max_blocks: c_int,
        window_blocks: c_int,
        token_seq: *const i32,
        token_slot: *const i32,
        cu_seqlens: *const i32,
        positions: *const i32,
        qsa_sel: *const i32,
        qsa_nsel: *const i32,
        sel_cap: c_int,
        ratio: c_int,
        t: c_int,
        hq: c_int,
        hkv: c_int,
        head_dim: c_int,
        scale: f32,
        sealkv_sink: *const c_void,
        sealkv_tail: *const c_void,
        sealkv_tail_prefixes: *const c_void,
        prefix_count: c_int,
        current_k: *const f32,
        current_v: *const f32,
        ld_kv: c_int,
        out: *mut f32,
        ld_out: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_attn_paged_mt(
        q: *const f32,
        ld_q: c_int,
        q_head_stride: c_int,
        gate: *const f32,
        ld_gate: c_int,
        gate_head_stride: c_int,
        k_cache: *const c_void,
        v_cache: *const c_void,
        kv_dtype: c_int,
        block_tables: *const i32,
        max_blocks: c_int,
        window_blocks: c_int,
        token_seq: *const i32,
        token_slot: *const i32,
        cu_seqlens: *const i32,
        positions: *const i32,
        qsa_sel: *const i32,
        qsa_nsel: *const i32,
        sel_cap: c_int,
        ratio: c_int,
        t: c_int,
        hq: c_int,
        hkv: c_int,
        head_dim: c_int,
        scale: f32,
        sealkv_sink: *const c_void,
        sealkv_tail: *const c_void,
        current_k: *const f32,
        current_v: *const f32,
        ld_kv: c_int,
        out: *mut f32,
        ld_out: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_qsa_index_append(
        k_raw: *const f32,
        ld_k: c_int,
        token_seq: *const i32,
        token_slot: *const i32,
        positions: *const i32,
        cu_seqlens: *const i32,
        slot_ids: *const i32,
        block_tables: *const i32,
        max_blocks: c_int,
        window_blocks: c_int,
        b: c_int,
        t: c_int,
        idx_dim: c_int,
        ratio: c_int,
        k_norm_w: *const f32,
        w_off: f32,
        eps: f32,
        rot_dim: c_int,
        theta: f32,
        tail_read: *const f32,
        tail_write: *mut f32,
        tail_prefixes: *mut f32,
        prefix_count: c_int,
        update_tail: c_int,
        pool_cache: *mut c_void,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_qsa_select(
        q_idx: *const f32,
        ld_q: c_int,
        n_idx_heads: c_int,
        idx_dim: c_int,
        pool_cache: *const c_void,
        block_tables: *const i32,
        max_blocks: c_int,
        window_blocks: c_int,
        token_slot: *const i32,
        positions: *const i32,
        t: c_int,
        ratio: c_int,
        top_pools: c_int,
        score_scratch: *mut f32,
        max_pools: c_int,
        sel: *mut i32,
        nsel: *mut i32,
        stream: cudaStream_t,
    ) -> c_int;
    // ---------------- zinfer_loop_cram.cu (Slice D) ----------------
    pub fn zf_hc_stream_mean(res: *const f32, t: c_int, hc: c_int, d: c_int, out: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_hc_broadcast_add(
        res: *mut f32,
        delta: *const f32,
        ld_delta: c_int,
        scale: f32,
        t: c_int,
        hc: c_int,
        d: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_sigmoid_scale(theta: *const f32, n: i64, s: f32, g: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_square(x: *const f32, n: i64, out: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_probformer_rmsnorm_var(
        x: *const f32,
        u: *const f32,
        w: *const f32,
        w_off: f32,
        t: c_int,
        d: c_int,
        eps: f32,
        u_out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_probformer_swiglu_var(
        a: *const f32,
        ua: *const f32,
        b: *const f32,
        ub: *const f32,
        n: i64,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_probformer_update(
        u_in: *const f32,
        u_mlp: *const f32,
        h_pre: *const f32,
        h_post: *const f32,
        t: c_int,
        d: c_int,
        resid_scale: f32,
        u_out: *mut f32,
        tok_u: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_cram_slot_attn(
        h: *const f32,
        tok_u: *const f32,
        slot_q: *const f32,
        cu_seqlens: *const i32,
        b: c_int,
        m: c_int,
        d: c_int,
        slot_ctx: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_cram_descent(
        slot_ctx: *const f32,
        obs_w: *const f32,
        obs_b: *const f32,
        bstat: *const f32,
        k_eff: *const f32,
        proto: *const f32,
        b: c_int,
        m: c_int,
        c: c_int,
        d: c_int,
        steps: c_int,
        step_size: f32,
        slot_vecs: *mut f32,
        energy: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_cram_descent_potts(
        slot_ctx: *const f32,
        obs_w: *const f32,
        obs_b: *const f32,
        bstat: *const f32,
        k_eff: *const f32,
        proto: *const f32,
        b: c_int,
        m: c_int,
        c: c_int,
        d: c_int,
        steps: c_int,
        eta: f32,
        damped_potts: c_int,
        hoover_early_stop: c_int,
        monotonic_accept: c_int,
        eps_de: f32,
        tau_s: f32,
        slot_vecs: *mut f32,
        energy: *mut f32,
        s_star_out: *mut f32,
        steps_used_out: *mut i32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_cram_readout(
        h: *const f32,
        slot_vecs: *const f32,
        token_seq: *const i32,
        t: c_int,
        m: c_int,
        d: c_int,
        ctx: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_cram_finalize(
        res: *mut f32,
        proj: *const f32,
        norm_w: *const f32,
        norm_b: *const f32,
        tok_u: *const f32,
        cu_seqlens: *const i32,
        b: c_int,
        hc: c_int,
        d: c_int,
        residual_scale: f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_energy_head(
        h: *const f32,
        cu_seqlens: *const i32,
        b: c_int,
        d: c_int,
        pq_w: *const f32,
        pq_b: f32,
        ln_w: *const f32,
        ln_b: *const f32,
        fc1_w: *const f32,
        fc1_b: *const f32,
        h1: c_int,
        fc2_w: *const f32,
        fc2_b: *const f32,
        h2: c_int,
        fc3_w: *const f32,
        fc3_b: f32,
        energy: *mut f32,
        grad_last: *mut f32,
        scratch: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_latent_refine(
        res: *mut f32,
        grad_last: *const f32,
        cu_seqlens: *const i32,
        b: c_int,
        hc: c_int,
        d: c_int,
        eta: f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_halt_router(
        h: *const f32,
        tok_u: *const f32,
        cu_seqlens: *const i32,
        b: c_int,
        d: c_int,
        layer_emb: *const f32,
        round_emb: *const f32,
        e: c_int,
        energy: *const f32,
        energy_prev: *const f32,
        full_w: *const f32,
        full_b: f32,
        p_cont: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_halt_blend(
        x_next: *mut f32,
        x_prev: *const f32,
        p_cont: *const f32,
        token_seq: *const i32,
        t: c_int,
        width: c_int,
        hard: c_int,
        threshold: f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_workspace_norm(x: *const f32, w: *const f32, t: c_int, hc: c_int, d: c_int, stride: c_int, offset: c_int, eps: f32, out: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_workspace_finish(out: *mut f32, x: *const f32, norm_prev: *const f32, delta: *const f32, g: *const f32, k: *const f32, t: c_int, hc: c_int, d: c_int, eps: f32, entry: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_workspace_syndrome(x: *const f32, t: c_int, hc: c_int, d: c_int, out: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_workspace_entropy_probe(x: *const f32, w: *const f32, b: f32, t: c_int, hc: c_int, d: c_int, out: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_workspace_select(out: *mut f32, early: *const f32, syndrome: *const f32, tau: f32, t: c_int, width: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_workspace_contrast(out: *mut f32, first: *const f32, syndrome: *const f32, tau: f32, omega: f32, t: c_int, hc: c_int, d: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_workspace_remap(cu: *const i32, token_seq: *const i32, token_slot: *const i32, positions: *const i32, t: c_int, max_blocks: c_int, shadow_base: c_int, table: *mut i32, mapping: *mut i32, stream: cudaStream_t) -> c_int;
    pub fn zf_orthogonalize(res: *mut f32, v: *const f32, strength: f32, t: c_int, hc: c_int, d: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_wsp_steer(
        res: *mut f32,
        a: *const f32,
        bm: *const f32,
        r: c_int,
        alpha: f32,
        t: c_int,
        hc: c_int,
        d: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loop_attn_res(
        hist: *const *const f32,
        depth: c_int,
        q: *const f32,
        bias: *const f32,
        norm_w: *const f32,
        norm_b: *const f32,
        t: c_int,
        hc: c_int,
        d: c_int,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;

    // ---------------- zinfer_sampler.cu (Slice E) ----------------
    pub fn zf_apply_token_penalties(
        logits: *mut f32,
        ld: c_int,
        b: c_int,
        ids: *const i32,
        mul: *const f32,
        add: *const f32,
        p: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_apply_token_penalties_indexed(
        logits: *mut f32,
        ld: c_int,
        row_ids: *const i32,
        b: c_int,
        ids: *const i32,
        mul: *const f32,
        add: *const f32,
        p: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_apply_bitmask(
        logits: *mut f32,
        ld: c_int,
        b: c_int,
        v: c_int,
        mask: *const u32,
        mask_words: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_apply_bitmask_indexed(
        logits: *mut f32,
        ld: c_int,
        row_ids: *const i32,
        b: c_int,
        v: c_int,
        mask: *const u32,
        mask_words: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_confidence(logits: *const f32, v: c_int, top_ids: *mut i32, top_vals: *mut f32, out: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_confidence_batch(
        logits: *const f32,
        ld: c_int,
        row_ids: *const i32,
        b: c_int,
        v: c_int,
        top_ids: *mut i32,
        top_vals: *mut f32,
        out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_argmax(logits: *const f32, ld: c_int, b: c_int, v: c_int, out_id: *mut i32, out_val: *mut f32, stream: cudaStream_t)
    -> c_int;
    pub fn zf_argmax_indexed(
        logits: *const f32,
        ld: c_int,
        row_ids: *const i32,
        b: c_int,
        v: c_int,
        out_id: *mut i32,
        out_val: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_topk(
        logits: *const f32,
        ld: c_int,
        b: c_int,
        v: c_int,
        k: c_int,
        out_ids: *mut i32,
        out_vals: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_topk_indexed(
        logits: *const f32,
        ld: c_int,
        row_ids: *const i32,
        b: c_int,
        v: c_int,
        k: c_int,
        out_ids: *mut i32,
        out_vals: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_sample_topk(
        ids: *const i32,
        vals: *const f32,
        b: c_int,
        k: c_int,
        temperature: *const f32,
        top_p: *const f32,
        min_p: *const f32,
        top_k: *const i32,
        uniform: *const f32,
        out_token: *mut i32,
        stream: cudaStream_t,
    ) -> c_int;

    // ---------------- zinfer_spec_draft.cu + tree attention ----------------
    pub fn zf_hc_mean_pack(
        h4: *const f32, t: c_int, hc: c_int, d: c_int, slot_idx: c_int, n_slots: c_int,
        dst: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_draft_init_block(
        a_emb: *const f32, t1_emb: *const f32, mtp_delta: *const f32, mask_emb: *const f32,
        blk_len: c_int, d_draft: c_int, use_dmtp: c_int, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_silu_mul_f32(gate: *const f32, up: *const f32, out: *mut f32, n: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_add_residual_f32(y: *mut f32, x: *const f32, n: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_draft_attn(
        q_blk: *const f32, k_ctx: *const f32, v_ctx: *const f32, ctx_len: c_int,
        k_blk: *const f32, v_blk: *const f32, blk_len: c_int, hq: c_int, hkv: c_int, dim: c_int,
        scale: f32, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ple_tree_conv_residual(
        res: *mut f32, gated: *const f32, normed: *const f32, w: *const f32, conv_k: c_int,
        dilation: c_int, state_pool: *const f32, slot: c_int, parents: *const i32,
        n: c_int, hd: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_tree_conv1d_silu(
        x: *const f32, ldx: c_int, w: *const f32, conv_k: c_int, conv_state_pool: *const f32,
        slot: c_int, parents: *const i32, n: c_int, c: c_int, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_tree_recurrent128(
        qkv: *const f32, g: *const f32, beta: *const f32, ssm_state_pool: *const f32,
        slot: c_int, parents: *const i32, depth_nodes: *const i32, depth_count: c_int,
        hk: c_int, hv: c_int, s_tree: *mut f32, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_chain_verify128(
        qkv: *const f32, g: *const f32, beta: *const f32, ssm_state_pool: *const f32,
        slot: c_int, n: c_int, hk: c_int, hv: c_int, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_commit_path128(
        qkv: *const f32, g: *const f32, beta: *const f32, ssm_state_pool: *mut f32, slot: c_int,
        path_nodes: *const i32, path_len: c_int, hk: c_int, hv: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_commit_path128_batch(
        qkv: *const f32, g: *const f32, beta: *const f32, ssm_state_pool: *mut f32,
        ssm_alt_pool: *mut f32, buf_sel: *const i32, slots: *const i32,
        tree_cu: *const i32, commit_cu: *const i32, path_nodes_local: *const i32,
        b: c_int, hk: c_int, hv: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_conv_commit_path(
        x: *const f32, ldx: c_int, conv_state_pool: *mut f32, slot: c_int, path_nodes: *const i32,
        path_len: c_int, hist: c_int, c: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_conv_commit_path_batch(
        x: *const f32, ldx: c_int, conv_state_pool: *mut f32, slots: *const i32,
        tree_cu: *const i32, commit_cu: *const i32, path_nodes_local: *const i32,
        b: c_int, hist: c_int, c: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gather_rows_f32(
        src: *const f32, ld_src: c_int, rows: *const i32, n_rows: c_int, width: c_int,
        dst: *mut f32, ld_dst: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_attn_tree_paged(
        q: *const f32, ld_q: c_int, q_head_stride: c_int, gate: *const f32, ld_gate: c_int, gate_head_stride: c_int,
        k_cache: *const c_void, v_cache: *const c_void, kv_dtype: c_int, block_tables: *const i32, max_blocks: c_int,
        window_blocks: c_int, slot: c_int, base_pos: c_int, n: c_int, ancestor_mask: *const u64,
        tree_k: *const f32, tree_v: *const f32, ld_kv: c_int, hq: c_int, hkv: c_int, head_dim: c_int, scale: f32,
        sealkv_sink: *const c_void, sealkv_tail: *const c_void, out: *mut f32, ld_out: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ple_tree_conv_residual_batch(
        res: *mut f32, gated: *const f32, normed: *const f32, w: *const f32, conv_k: c_int,
        dilation: c_int, state_pool: *const f32, slots: *const i32, cu: *const i32,
        parents: *const i32, parent_stride: c_int, b: c_int, max_n: c_int, hd: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_tree_conv1d_silu_batch(
        x: *const f32, ldx: c_int, w: *const f32, conv_k: c_int, conv_state_pool: *const f32,
        slots: *const i32, cu: *const i32, parents: *const i32, parent_stride: c_int,
        b: c_int, max_n: c_int, c: c_int, out: *mut f32, conv_in_copy: *mut f32, ld_copy: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_attn_tree_paged_batch(
        q: *const f32, ld_q: c_int, q_head_stride: c_int, gate: *const f32, ld_gate: c_int, gate_head_stride: c_int,
        k_cache: *const c_void, v_cache: *const c_void, kv_dtype: c_int, block_tables: *const i32, max_blocks: c_int,
        window_blocks: c_int, slots: *const i32, base_pos_dev: *const i32, cu: *const i32,
        b: c_int, max_n: c_int, ancestor_mask: *const u64, tree_k: *const f32, tree_v: *const f32,
        ld_kv: c_int, hq: c_int, hkv: c_int, head_dim: c_int, scale: f32,
        sealkv_sink: *const c_void, sealkv_tail: *const c_void, out: *mut f32, ld_out: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_spotlight_attn_scores(
        q: *const f32, ld_q: c_int, q_head_stride: c_int, k_cache: *const c_void, kv_dtype: c_int,
        block_tables: *const i32, max_blocks: c_int, window_blocks: c_int, slot: c_int,
        chunk_start_pos: c_int, chunk_end_pos: c_int, q_row_start: c_int, n_q: c_int, q_total: c_int,
        ctx_start: c_int, ctx_end: c_int, hq: c_int, hkv: c_int, head_dim: c_int, scale: f32,
        sealkv_sink: *const c_void, sealkv_tail: *const c_void, head_weights: *const f32,
        out_scores: *mut f32, out_per_head: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_spotlight_idx_scores(
        q_idx: *const f32, ld_q: c_int, n_idx_heads: c_int, idx_dim: c_int, pool_cache: *const c_void,
        block_tables: *const i32, max_blocks: c_int, window_blocks: c_int, slot: c_int,
        chunk_start_pos: c_int, q_row_start: c_int, n_q: c_int, q_total: c_int, ctx_start: c_int, ctx_end: c_int,
        ratio: c_int, layer_weight: f32, out_scores: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    // ---------------- zinfer_ncm.cu ----------------
    pub fn zf_ncm_l2_norm_drift(
        c_tmp: *mut f32, ldc: c_int, c_real: *const f32, ldr: c_int, dst_slots: *const i32,
        rows: c_int, dim: c_int, eps: f32, ema_beta: f32,
        slot_c_hat: *mut f32, slot_c_ema: *mut f32,
        slot_step_count: *mut u32, step_out: *mut f32, step_stride: c_int,
        c_ema_prev_out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_l2_norm_drift_spec(
        c_tmp: *mut f32, ldc: c_int, c_real: *const f32, ldr: c_int, seq_offsets: *const i32, seq_slots: *const i32,
        n_seqs: c_int, dim: c_int, eps: f32, ema_beta: f32,
        slot_c_hat: *const f32, slot_c_ema: *const f32,
        slot_step_count: *const u32, step_out: *mut f32, step_stride: c_int,
        c_ema_prev_out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_commit_spec_slots(
        c_hat_tmp: *const f32, c_raw_tmp: *const f32, ldc: c_int,
        seq_offsets: *const i32, seq_slots: *const i32, seq_commits: *const i32,
        n_seqs: c_int, dim: c_int, ema_beta: f32,
        slot_c_hat: *mut f32, slot_c_ema: *mut f32,
        slot_step_count: *mut u32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_projector_inject(
        res: *mut f32, delta: *const f32, ld_delta: c_int, row_scale: *const f32, alpha_tanh: f32,
        t: c_int, hc: c_int, d: c_int, eps: f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_pack_halt_in(
        h: *const f32, ldh: c_int, c_hat: *const f32, ldc: c_int, rows: c_int, d: c_int, c: c_int, eps: f32,
        out: *mut f32, ld_out: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_halt_finish(
        fc1_out: *const f32, ld_fc1: c_int, fc1_bias: *const f32, fc2_w: *const f32, fc2_bias: f32,
        rows: c_int, h: c_int, logits_out: *mut f32, out_stride: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_cram_step(
        c_in: *const f32, c_ema_prev: *const f32, ldc: c_int, rows: c_int, k: c_int,
        obs_w: *const f32, mem_w: *const f32, obs_b: *const f32,
        k_eff: *const f32, b_vec: *const f32, prototypes: *const f32,
        beta_tanh: f32, m_slots: c_int, c_cls: c_int, k_steps: c_int, step_size: f32,
        d: c_int, eps: f32, c_out: *mut f32, cram_e_out: *mut f32, cram_de_out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_cram_step_potts(
        c_in: *const f32, c_ema_prev: *const f32, ldc: c_int, rows: c_int, k: c_int,
        obs_w: *const f32, mem_w: *const f32, obs_b: *const f32,
        k_eff: *const f32, b_vec: *const f32, prototypes: *const f32,
        beta_tanh: f32, m_slots: c_int, c_cls: c_int, k_steps: c_int, eta: f32,
        damped_potts: c_int, hoover_early_stop: c_int, monotonic_accept: c_int,
        eps_de: f32, tau_s: f32, d: c_int, eps: f32,
        c_out: *mut f32, cram_e_out: *mut f32, cram_de_out: *mut f32,
        s_star_out: *mut f32, steps_used_out: *mut i32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_diffuser_pack_cond(
        c_raw: *const f32, c_ema_prev: *const f32, ldc: c_int,
        rows: c_int, d: c_int, cond_in: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_silu_bias_inplace(
        x: *mut f32, bias: *const f32, rows: c_int, d: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_diffuser_init_seeds(
        c_block: *mut f32, rows: c_int, k: c_int, h: c_int, d: c_int,
        noise_scale: f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_diffuser_prep_x(
        c_block: *const f32, pos_emb: *const f32, cond: *const f32,
        time_emb: *const f32, rows: c_int, k: c_int, h: c_int, d: c_int, eps: f32,
        x_out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_diffuser_attn(
        q: *const f32, k_ptr: *const f32, v: *const f32, ctx: *mut f32,
        n_seq: c_int, h: c_int, num_heads: c_int, head_dim: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_axpy_inplace(
        dst: *mut f32, src: *const f32, alpha: f32, n_elems: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_diffuser_blend(
        c_raw: *const f32, c_block: *const f32, rows: c_int, k: c_int, h: c_int, d: c_int,
        gamma_tanh: f32, eps: f32, c_cand_out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_pack_ebm_in(
        h: *const f32, ldh: c_int, c_cand: *const f32, ldc: c_int,
        step_out: *const f32, step_stride: c_int,
        cram_e: *const f32, cram_de: *const f32,
        rows: c_int, k: c_int, d: c_int, c: c_int, eps: f32,
        ebm_in: *mut f32, ld_ebm: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_select_best_candidate(
        c_cand: *const f32, ebm_cand: *const f32, cram_e_cand: *const f32,
        rows: c_int, k: c_int, c: c_int, c_out: *mut f32, step_out: *mut f32, step_stride: c_int,
        dst_slots: *const i32, slot_c_hat: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_pack_p2_ebm_in(
        c_hat: *const f32, c_ema_prev: *const f32, ldc: c_int,
        step_out: *const f32, step_stride: c_int,
        rows: c_int, c: c_int, out: *mut f32, ld_out: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_ncm_pack_p2_halt_in(
        c_hat: *const f32, c_ema_prev: *const f32, ldc: c_int,
        step_out: *const f32, step_stride: c_int,
        rows: c_int, c: c_int, out: *mut f32, ld_out: c_int, stream: cudaStream_t,
    ) -> c_int;

    // ---------------- zinfer_mm.cu (opt-in native multimodal encoders) ----------------
    pub fn zf_mm_f32_to_bf16(src: *const f32, dst: *mut u16, n: i64, stream: cudaStream_t) -> c_int;
    pub fn zf_mm_layernorm_bf16(
        x: *const f32, w: *const f32, b: *const f32, rows: c_int, dim: c_int, eps: f32,
        y_bf16: *mut u16, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_bias_add(x: *mut f32, bias: *const f32, rows: c_int, dim: c_int, stream: cudaStream_t) -> c_int;
    pub fn zf_mm_residual_add_bias(
        residual: *mut f32, x: *const f32, bias: *const f32, rows: c_int, dim: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_gelu_bias_to_bf16(
        x: *const f32, bias: *const f32, rows: c_int, dim: c_int, approx_tanh: c_int,
        out_bf16: *mut u16, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_gelu_bias_inplace(
        x: *mut f32, bias: *const f32, rows: c_int, dim: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_vision_pos_embed_add(
        x: *mut f32, pos_table_bf16: *const u16, idx4: *const i32, w4: *const f32,
        n: c_int, d: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_vision_qkv_rope_split(
        qkv: *const f32, qkv_bias: *const f32, cos_tbl: *const f32, sin_tbl: *const f32,
        n: c_int, h: c_int, hd: c_int, q: *mut f32, k: *mut f32, v: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_varlen_mha_bidir(
        q: *const f32, k: *const f32, v: *const f32, seg_bounds: *const i32,
        n: c_int, h: c_int, hd: c_int, scale: f32, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_im2col_3x3_s2_bf16(
        input: *const f32, b: c_int, h_in: c_int, w_in: c_int, c_in: c_int,
        h_out: c_int, w_out: c_int, col_bf16: *mut u16, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_aut_postconv_pack_bf16(
        nhwc: *const f32, b: c_int, f: c_int, t: c_int, c: c_int,
        out_bf16: *mut u16, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_aut_pos_gather(
        padded: *const f32, sin_pos: *const f32, valid_indices: *const i32,
        n_valid: c_int, max_t: c_int, d: c_int, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_aut_bridge_downsample(
        x: *const f32, ds_norm_w: *const f32, dw_w_bf16: *const u16, eps: f32,
        t: c_int, d: c_int, normed_pad_scratch: *mut f32, dw_out_bf16: *mut u16,
        skip_out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_mm_aut_bridge_gate_add(
        skip: *mut f32, pw_out: *const f32, ds_gate: *const f32, t_out: c_int, d: c_int,
        stream: cudaStream_t,
    ) -> c_int;

    // ---------------- zinfer_loopres.cu (Superblock LoopRes R=2 + A_FULL) ----------------
    pub fn zf_loopres_rmsnorm_per_stream(
        x: *const f32, scale: *const f32, out: *mut f32, t: c_int, hc: c_int, d: c_int,
        eps: f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_silu_inplace(x: *mut f32, n: i64, stream: cudaStream_t) -> c_int;
    pub fn zf_loopres_add_bias_row(
        q: *mut f32, bias: *const f32, t: c_int, d_res: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_depth_attn(
        q: *const f32, v_ptrs: *const *const f32, vn_ptrs: *const *const f32,
        k_loop_g: *const f32, rel_bias_g: *const f32, out: *mut f32,
        t: c_int, k: c_int, h: c_int, d_h: c_int, scale: f32, stream: cudaStream_t,
    ) -> c_int;

    // ---------------- zinfer_spec_draft.cu (RadixArk DFlash-2) ----------------
    pub fn zf_dflash2_dyn_conv(
        x: *const f32, dyn_proj: *const f32, base_kernel: *const f32,
        blk_len: c_int, hidden_size: c_int, kernel_size: c_int, group_size: c_int,
        phase: c_int, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_ring_append_bf16(
        k_src: *const f32, v_src: *const f32, n_new: c_int, kv_dim: c_int,
        ring_cap: c_int, write_pos: c_int, k_ring: *mut u16, v_ring: *mut u16,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_swa_attn_bf16(
        q_blk: *const f32, k_ctx_ring: *const u16, v_ctx_ring: *const u16,
        ring_cap: c_int, ring_start: c_int, ctx_len: c_int, sliding_window: c_int, is_causal: c_int,
        k_blk: *const f32, v_blk: *const f32, blk_len: c_int,
        hq: c_int, hkv: c_int, dim: c_int, scale: f32, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_markov_edge_scores(
        pred_id: i32, cand_ids: *const i32, unary_logits: *const f32,
        h_proj: *const f32, pred_cb_bf16: *const u16, succ_cb_bf16: *const u16,
        top_k: c_int, rank: c_int, out_scores: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_markov_sample_chain(
        anchor_id: i32, gamma: c_int, top_k: c_int, rank: c_int, inv_temp: f32, out_mul: f32,
        cand_ids_all: *const i32, unary_logits_all: *const f32, h_proj_all: *const f32,
        pred_cb_bf16: *const u16, succ_cb_bf16: *const u16, uniforms: *const f32,
        out_tokens: *mut i32, out_probs: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_markov_sample_chain_ze(
        anchor_id: i32, gamma: c_int, top_k: c_int, rank: c_int, inv_temp: f32, out_mul: f32,
        seed: u64, base_pos: u64,
        cand_ids_all: *const i32, unary_logits_all: *const f32, h_proj_all: *const f32,
        pred_cb_bf16: *const u16, succ_cb_bf16: *const u16,
        out_tokens: *mut i32, out_probs: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_flash_gumbel_argmax_logits(
        logits: *const f32, ld_logits: c_int, rows: c_int, vocab: c_int, inv_temp: f32,
        seed: u64, base_pos: u64, out_tokens: *mut i32, out_scores: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_lm_head_bf16_tile_topk(
        x: *const f32, ld_x: c_int, w_bf16: *const u16, ld_w: c_int,
        rows: c_int, hidden: c_int, vocab: c_int, n_tile: c_int, k: c_int,
        tile_ids: *mut i32, tile_vals: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_tile_topk_merge_final(
        tile_ids: *const i32, tile_vals: *const f32,
        rows: c_int, n_tiles: c_int, k: c_int,
        out_ids: *mut i32, out_vals: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_dyn_conv_tree(
        x: *const f32, dyn_proj: *const f32, base_kernel: *const f32,
        parents: *const i32, n_nodes: c_int, hidden_size: c_int,
        kernel_size: c_int, group_size: c_int, phase: c_int, out: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_swa_tree_attn_bf16(
        q_tree: *const f32, k_ctx_ring: *const u16, v_ctx_ring: *const u16,
        ring_cap: c_int, ring_start: c_int, ctx_len: c_int, sliding_window: c_int,
        k_tree: *const f32, v_tree: *const f32, n_nodes: c_int,
        ancestor_mask: *const u8, node_depths: *const i32,
        hq: c_int, hkv: c_int, dim: c_int, scale: f32, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_markov_tree_scores(
        edge_parent_toks: *const i32, edge_child_slots: *const i32, n_edges: c_int,
        cand_ids_all: *const i32, unary_logits_all: *const f32, h_proj_all: *const f32,
        pred_cb_bf16: *const u16, succ_cb_bf16: *const u16,
        top_k: c_int, rank: c_int, out_mul: f32, inv_temp: f32, out_scores: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_build_delayed_tree_gpu(
        meta_dev: *const ZfDFlash2TreeMeta,
        cand_ids_all: *const i32, unary_logits_all: *const f32, h_proj_all: *const f32,
        pred_cb_bf16: *const u16, succ_cb_bf16: *const u16,
        top_k: c_int, rank: c_int, out_dev: *mut ZfDFlash2TreeOut, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_chain_algebra_verify128(
        qkv: *const f32, g: *const f32, beta: *const f32,
        ssm_state_pool: *const f32, slot: c_int, n: c_int, hk: c_int, hv: c_int,
        out: *mut f32, out_delta: *mut f32, out_decay: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_commit_delta_path128(
        qkv: *const f32, delta_keep: *const f32, decay_keep: *const f32,
        ssm_state_pool: *mut f32, slot: c_int, path_nodes: *const i32,
        path_len: c_int, hk: c_int, hv: c_int, stream: cudaStream_t,
    ) -> c_int;

    // ---------------- Mission #13: GDHCLoopBridge + Hua-HyperSpec ----------------
    pub fn zf_loopres_gdhc_bridge_f32(
        res: *mut f32, alpha_r: *const f32, k_hat_r: *const f32, beta_r: f32,
        t: c_int, hc: c_int, d: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopmax_carry_norm_f32(
        update: *const f32, residual: *const f32,
        post_norm_w: *const f32, next_norm_w: *const f32,
        norm_offset: f32, eps: f32, next_eps: f32,
        rows: c_int, d: c_int, out_residual: *mut f32, out_normed: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dneo_mofa_mix_f32(
        taps: *const f32, router_logits: *const f32, candidate_mask: *const u8,
        t: c_int, l: c_int, d: c_int, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_swa_tree_attn_rej_bf16(
        q_tree: *const f32, k_ctx_ring: *const u16, v_ctx_ring: *const u16,
        ring_cap: c_int, ring_start: c_int, ctx_len: c_int, sliding_window: c_int,
        k_rej: *const f32, v_rej: *const f32, rej_keep_mask: *const u8, n_rej: c_int,
        k_tree: *const f32, v_tree: *const f32, n_nodes: c_int,
        ancestor_mask: *const u8, node_depths: *const i32,
        hq: c_int, hkv: c_int, dim: c_int, scale: f32, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dspine_parent_bridge_f32(
        h_nodes: *mut f32, gate_feat: *const f32, prev_feat: *const f32,
        gate_pred: *const f32, pred_code: *const f32,
        write_weight: *const f32, parents: *const i32,
        n_nodes: c_int, hidden_size: c_int, rank: c_int, scale: f32,
        stream: cudaStream_t,
    ) -> c_int;

    // ---------------- Mission #14: Hua-HyperSpec v2 (Brief 15 P0) ----------------
    pub fn zf_dfly2_qsa_shared_attn_f32(
        q_tree: *const f32, k_target_paged: *const c_void, v_target_paged: *const c_void,
        kv_is_bf16: c_int, block_tables: *const i32, max_blocks: c_int, slot: c_int,
        ctx_len: c_int, qsa_sel_pools: *const i32, qsa_nsel: *const i32,
        top_pools: c_int, compress_ratio: c_int,
        k_rej: *const f32, v_rej: *const f32, rej_keep_mask: *const u8, n_rej: c_int,
        k_tree: *const f32, v_tree: *const f32, n_nodes: c_int,
        ancestor_mask: *const u8,
        hq: c_int, hkv_target: c_int, hkv_draft: c_int, dim: c_int, scale: f32,
        out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_narrowspec_folded_lm_head_bf16(
        h_narrow: *const f32, w_folded_bf16: *const u16,
        rows: c_int, vocab_size: c_int, d_narrow: c_int, top_k: c_int,
        tile_ids: *mut i32, tile_vals: *mut f32, stream: cudaStream_t,
    ) -> c_int;

    // ---------------- Mission #15: LoopRes-v2 AdaptiveDepthGate + Exit Blend ----------------
    pub fn zf_loopres_delta_rms_f32(
        h_pre: *const f32, h_cur: *const f32, out_delta_rms: *mut f32,
        t: c_int, hc: c_int, d: c_int, eps: f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_depth_gate_sigmoid_f32(
        logits: *const f32, b2: f32, tau: f32, hard_gating: c_int,
        g_out: *mut f32, t: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_exit_blend_f32(
        h_prev_out: *const f32, h_route: *const f32, g_depth: *const f32,
        tanh_exit_alpha: *const f32, out: *mut f32, t: c_int, d_res: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_add_bias_silu_inplace(
        x: *mut f32, bias: *const f32, t: c_int, d: c_int, stream: cudaStream_t,
    ) -> c_int;

    // ---------------- Mission #56: LoopRes v2.2 FLM + LoopMemAttn InputMixer + Monotonic Halt ----------------
    pub fn zf_loopres_mean_hc_rmsnorm_f32(
        h: *const f32, scale: *const f32, out_d: *mut f32,
        t: c_int, hc: c_int, d: c_int, eps: f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_flm_apply_offset_f32(
        h_in: *const f32, delta_branch: *const f32, branch_scale: f32, h_out: *mut f32,
        t: c_int, hc: c_int, d: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_flm_mix_f32(
        y_unshifted: *const f32, y_shifted: *const f32, gate_logits: *const f32,
        b_gate: f32, out: *mut f32, t: c_int, d_res: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_v22_mem_attn_f32(
        q: *const f32, k_ring: *const f32, v_ring: *const f32,
        slot_bias: *const f32, w_out_gate: *const f32, b_out_gate: f32,
        ctx_gated: *mut f32, t: c_int, m: c_int, max_m: c_int, ring_start: c_int,
        ring_t_stride: c_int, h_m: c_int, dh: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_v22_input_mix_f32(
        h0: *const f32, h_curr: *const f32, delta_d: *const f32,
        alpha_t: f32, out: *mut f32, t: c_int, hc: c_int, d: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_v22_halt_freeze_f32(
        active_mask: *const u8, h_t: *const f32, frozen_out: *mut f32,
        t: c_int, d_res: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_loopres_v22_halt_update_mask_f32(
        logits: *const f32, b2: f32, tau: f32, update_mask: c_int,
        active_mask: *mut u8, p_halt_out: *mut f32, t: c_int, stream: cudaStream_t,
    ) -> c_int;

    // ---------------- Mission #16: Fused DoRA + CUDA-graphed DFlash-2 + SM-tiled Top-K ----------------
    pub fn zf_dora_down_f32_bf16(
        x: *const f32, ldx: c_int, a_bf16: *const u16,
        m: c_int, rank: c_int, in_dim: c_int, out_f32: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dora_up_add_f32_bf16(
        h_f32: *const f32, b_bf16: *const u16, scale: f32,
        m: c_int, out_dim: c_int, rank: c_int, y: *mut f32, ldy: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dora_fused_add_multi_f32_bf16(
        x: *const f32, ldx: c_int, m: c_int, in_dim: c_int,
        branches: *const ZfDoraBranchDesc, n_branches: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dora_multi_two_stage_f32_bf16(
        x: *const f32, ldx: c_int, m: c_int, in_dim: c_int,
        branches: *const ZfDoraBranchDesc, n_branches: c_int,
        tmp_f32: *mut f32, tmp_stride_f32: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_swa_attn_bf16_indirect(
        q_blk: *const f32, k_ctx_ring: *const u16, v_ctx_ring: *const u16,
        ring_cap: c_int, ring_meta_dev: *const i32, sliding_window: c_int, is_causal: c_int,
        k_blk: *const f32, v_blk: *const f32, blk_len: c_int,
        hq: c_int, hkv: c_int, dim: c_int, scale: f32, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_markov_sample_chain_ze_topp(
        anchor_id: i32, gamma: c_int, top_k: c_int, rank: c_int,
        inv_temp: f32, out_mul: f32, top_p: f32,
        seed: u64, base_pos: u64,
        cand_ids_all: *const i32, unary_logits_all: *const f32, h_proj_all: *const f32,
        pred_cb_bf16: *const u16, succ_cb_bf16: *const u16,
        out_tokens: *mut i32, out_probs: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_topk_tiled(
        logits: *const f32, ld: c_int, rows: c_int, vocab: c_int, n_tile: c_int, k: c_int,
        tile_ids: *mut i32, tile_vals: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_dyn_conv_residual(
        x: *const f32, dyn_proj: *const f32, base_kernel: *const f32,
        blk_len: c_int, hidden_size: c_int, kernel_size: c_int, group_size: c_int,
        phase: c_int, residual_io: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_split_qkv_rope(
        qkv: *const f32, blk_len: c_int, n_q_heads: c_int, n_kv_heads: c_int, head_dim: c_int,
        q_norm_w: *const f32, k_norm_w: *const f32, eps: f32,
        positions: *const i32, rot_dim: c_int, theta: f32,
        q_out: *mut f32, k_out: *mut f32, v_out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_kv_rope_ring_append_bf16(
        kv: *const f32, n_new: c_int, n_kv_heads: c_int, head_dim: c_int,
        k_norm_w: *const f32, eps: f32, positions: *const i32,
        rot_dim: c_int, theta: f32, ring_cap: c_int, write_pos: c_int,
        k_ring: *mut u16, v_ring: *mut u16, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_kv_rope_ring_append_bf16_indirect(
        kv: *const f32, n_new: c_int, n_kv_heads: c_int, head_dim: c_int,
        k_norm_w: *const f32, eps: f32, append_meta_dev: *const i32,
        rot_dim: c_int, theta: f32, ring_cap: c_int,
        k_ring: *mut u16, v_ring: *mut u16, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_silu_mul_split(
        gate_up: *const f32, blk_len: c_int, inter_dim: c_int, out: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_markov_sample_chain_ze_topp_indirect(
        step_meta_dev: *const ZfDFlash2StepMeta,
        gamma: c_int, top_k: c_int, rank: c_int, out_mul: f32,
        cand_ids_all: *const i32, unary_logits_all: *const f32, h_proj_all: *const f32,
        pred_cb_bf16: *const u16, succ_cb_bf16: *const u16,
        out_tokens: *mut i32, out_probs: *mut f32, stream: cudaStream_t,
    ) -> c_int;

    // ---------------- Mission #30: Fused DFlash-2 NVFP4 kernels, indexed SM-tiled Top-K, in-graph ZE verify ----------------
    pub fn zf_dflash2_dyn_conv_nvfp4(
        x: *const f32, dyn_proj: *const f32, base_kernel: *const f32,
        blk_len: c_int, hidden_size: c_int, kernel_size: c_int, group_size: c_int,
        phase: c_int, out_opt: *mut f32, dst_fp4: *mut u8, dst_sf: *mut u8,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_dflash2_swa_attn_bf16_indirect_nvfp4(
        q_blk: *const f32, k_ctx_ring: *const u16, v_ctx_ring: *const u16,
        ring_cap: c_int, ring_meta_dev: *const i32, sliding_window: c_int, is_causal: c_int,
        k_blk: *const f32, v_blk: *const f32, blk_len: c_int,
        hq: c_int, hkv: c_int, dim: c_int, scale: f32,
        out_opt: *mut f32, dst_fp4: *mut u8, dst_sf: *mut u8, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_topk_tiled_indexed(
        logits: *const f32, ld: c_int, row_ids: *const i32, rows: c_int,
        vocab: c_int, n_tile: c_int, k: c_int, tile_ids: *mut i32, tile_vals: *mut f32,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_topk_tiled_scaled(
        logits: *const f32, ld: c_int, row_ids: *const i32, rows: c_int,
        vocab: c_int, n_tile: c_int, k: c_int,
        row_scales: *const f32, col_scales: *const f32,
        tile_ids: *mut i32, tile_vals: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_tile_topk_merge_ze_verify(
        tile_ids: *const i32, tile_vals: *const f32,
        rows: c_int, n_tiles: c_int, k: c_int,
        meta_dev: *const ZfZeVerifyMeta,
        out_acc_and_bonus: *mut i32, stream: cudaStream_t,
    ) -> c_int;

    // ---------------- Mission #31: Fused Multi-Layer GDN Replay, Span Copy, NVFP4/FP8 Tile-TopK ----------------
    pub fn zf_gdn_replay_prefix128_multilayer(
        layers: *const ZfGdnLayerPtrs, n_layers: c_int,
        slot: c_int, accepted_len: c_int, prefix_count: c_int, hv: c_int,
        buf_sel: *const i32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_gdn_replay_ssm_flush128_multilayer(
        layers: *const ZfGdnLayerPtrs, n_layers: c_int,
        slot: c_int, ring_len: c_int, ring_cap: c_int, hv: c_int,
        buf_sel: *const i32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_copy_prefix_regions(
        descs: *const ZfPrefixCopyDesc, n_regions: c_int,
        slot: c_int, accepted_len: c_int, sd: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_copy_spans_batch(
        spans: *const ZfSpanCopy, n_spans: c_int, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_gemv_f32_m1(
        x: *const f32, w: ZfWeight, y: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_nvfp4_lm_head_tile_topk(
        x: *const f32, ld_x: c_int, w: ZfWeight, rows: c_int, vocab: c_int,
        prefix_cap: c_int, tail_start: c_int, n_tile: c_int, k: c_int,
        tile_ids: *mut i32, tile_vals: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_fp8_lm_head_tile_topk(
        x: *const f32, ld_x: c_int, w: ZfWeight, rows: c_int, vocab: c_int,
        n_tile: c_int, k: c_int,
        tile_ids: *mut i32, tile_vals: *mut f32, stream: cudaStream_t,
    ) -> c_int;

    // ---------------- Mission #33: Fused MTP Draft Merge+Sample+Remap & In-Graph Stochastic Verify ----------------
    pub fn zf_tile_topk_merge_sample_remap(
        tile_ids: *const i32, tile_vals: *const f32,
        n_tiles: c_int, k: c_int, prefix_cap: c_int, tail_start: c_int,
        temp_ptr: *const f32, top_p_ptr: *const f32,
        min_p_ptr: *const f32, top_k_ptr: *const i32,
        uniform_ptr: *const f32,
        out_ids: *mut i32, out_probs: *mut f32,
        out_sampled_tok: *mut i32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_tile_topk_merge_mtp_verify(
        tile_ids: *const i32, tile_vals: *const f32,
        rows: c_int, n_tiles: c_int, k: c_int,
        draft_toks: *const i32, draft_ids: *const i32,
        draft_probs: *const f32, draft_k_stride: c_int,
        meta_dev: *const ZfMtpVerifyMeta,
        out_acc_and_bonus: *mut i32, stream: cudaStream_t,
    ) -> c_int;

    // ---------------- Mission #40: Fused DFlash-2 Conv+Res+Norm+NVFP4, Merge+Remap, Batched MTP Draft/Verify ----------------
    pub fn zf_dflash2_dyn_conv_residual_rmsnorm_nvfp4(
        x: *const f32, dyn_proj: *const f32, base_kernel: *const f32,
        blk_len: c_int, hidden_size: c_int, kernel_size: c_int, group_size: c_int,
        phase: c_int, residual_io: *mut f32,
        norm_w: *const f32, w_off: f32, eps: f32, norm_row_start: c_int,
        y_opt: *mut f32, ldy: c_int, dst_fp4: *mut u8, dst_sf: *mut u8, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_tile_topk_merge_final_remap(
        tile_ids: *const i32, tile_vals: *const f32,
        rows: c_int, n_tiles: c_int, k: c_int,
        prefix_cap: c_int, tail_start: c_int,
        out_ids: *mut i32, out_vals: *mut f32, stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_tile_topk_merge_sample_remap_batch(
        tile_ids: *const i32, tile_vals: *const f32,
        batch: c_int, n_tiles: c_int, k: c_int,
        prefix_cap: c_int, tail_start: c_int,
        temps: *const f32, top_ps: *const f32,
        min_ps: *const f32, top_ks: *const i32,
        uniforms: *const f32,
        out_ids: *mut i32, out_probs: *mut f32, out_seq_stride: c_int,
        out_step_toks: *mut i32,
        out_draft_toks_col: *mut i32, draft_tok_stride: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_tile_topk_merge_mtp_verify_batch(
        tile_ids: *const i32, tile_vals: *const f32,
        batch: c_int, row_offsets: *const i32,
        max_rows_per_seq: c_int, n_tiles: c_int, k: c_int,
        draft_toks: *const i32, draft_ids: *const i32,
        draft_probs: *const f32,
        draft_seq_tok_stride: c_int, draft_k_stride: c_int,
        meta_dev: *const ZfMtpVerifyMeta,
        out_acc_and_bonus: *mut i32, stream: cudaStream_t,
    ) -> c_int;
}

/// Mission #28: 48-byte device packet uploaded once per DFlash-2 draft step.
/// First two `i32` fields (`ring_start`, `ctx_len`) match `ring_meta_dev` for
/// `zf_dflash2_swa_attn_bf16_indirect`, while the remaining fields drive the
/// CUDA-graphed `zf_dflash2_markov_sample_chain_ze_topp_indirect` kernel.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZfDFlash2StepMeta {
    pub ring_start: i32,
    pub ctx_len: i32,
    pub anchor_id: i32,
    pub _pad0: i32,
    pub base_pos: u64,
    pub seed: u64,
    pub inv_temp: f32,
    pub top_p: f32,
    pub _pad1: i32,
    pub _pad2: i32,
}

/// Mission #30: 96-byte device packet uploaded once per fused Zero-Entropy verify step.
/// Mirrors `struct ZfZeVerifyMeta` in `csrc/zinfer_kernels.h` (8-byte aligned, no implicit padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZfZeVerifyMeta {
    pub seed: u64,
    pub base_pos: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: i32,
    pub draft_tokens: [i32; 16],
}

/// Bit flag for `ZfMtpVerifyMeta::flags`: enable exact bottom-up Optimal Block Verification (`arXiv:2505.12398`).
pub const ZF_MTP_VERIFY_FLAG_OPT_BLOCK: i32 = 1;

/// Mission #33 + #41: 160-byte device packet uploaded once per in-graph MTP stochastic verify step.
/// Mirrors `struct ZfMtpVerifyMeta` in `csrc/zinfer_kernels.h` (4-byte aligned, no implicit padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZfMtpVerifyMeta {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: i32,
    pub eos_id: i32,
    pub draft_k: i32,
    pub flags: i32,
    pub _pad1: i32,
    pub u_acc: [f32; 16],
    pub u_res: [f32; 16],
}

/// Mission #31: 24-byte per-layer GDN pointer descriptor for single-launch multi-layer prefix replay.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZfGdnLayerPtrs {
    pub pool: *mut f32,
    pub prefixes_s0: *mut f32,
    pub rank1: *const f32,
}

/// Mission #31: 24-byte recurrent region descriptor for single-launch prefix tail restore.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZfPrefixCopyDesc {
    pub dst_base: *mut u8,
    pub src_base: *const u8,
    pub stride: u32,
    pub _pad: u32,
}

/// Mission #31: 24-byte span copy descriptor for single-launch cache undo capture/rollback.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZfSpanCopy {
    pub dst: *mut c_void,
    pub src: *const c_void,
    pub bytes: u64,
}

unsafe impl Send for ZfSpanCopy {}

/// Mission #47 Pillar 1: Maximum nodes and top-k supported by `zf_dflash2_build_delayed_tree_gpu`.
pub const ZF_DFLASH2_TREE_MAX_NODES: usize = 8;
pub const ZF_DFLASH2_TREE_MAX_TOPK: usize = 32;

/// Mission #47 Pillar 1: 176-byte input descriptor for `zf_dflash2_build_delayed_tree_gpu`.
/// Mirrors `ZfDFlash2TreeMeta` in `csrc/zinfer_kernels.h` (4-byte aligned, no implicit padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZfDFlash2TreeMeta {
    pub anchor_id: i32,
    pub num_nodes: i32,
    pub trunk_len: i32,
    pub branch_k: i32,
    pub branch_depth: i32,
    pub fork_node: i32,
    pub max_depth: i32,
    pub eff_top_k: i32,
    pub inv_temp: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub out_mul: f32,
    pub parent_idx: [i32; ZF_DFLASH2_TREE_MAX_NODES],
    pub depths: [i32; ZF_DFLASH2_TREE_MAX_NODES],
    pub fork_children: [i32; ZF_DFLASH2_TREE_MAX_NODES],
    pub uniforms: [f32; ZF_DFLASH2_TREE_MAX_NODES],
}

/// Mission #47 Pillar 1: 2,120-byte device output struct for `zf_dflash2_build_delayed_tree_gpu`.
/// Mirrors `ZfDFlash2TreeOut` in `csrc/zinfer_kernels.h` (4-byte aligned, no implicit padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZfDFlash2TreeOut {
    pub actual_branch_k: i32,
    pub actual_num_nodes: i32,
    pub dtoks: [i32; ZF_DFLASH2_TREE_MAX_NODES],
    pub dprobs_len: [i32; ZF_DFLASH2_TREE_MAX_NODES],
    pub dprobs_ids: [[i32; ZF_DFLASH2_TREE_MAX_TOPK]; ZF_DFLASH2_TREE_MAX_NODES],
    pub dprobs_probs: [[f32; ZF_DFLASH2_TREE_MAX_TOPK]; ZF_DFLASH2_TREE_MAX_NODES],
}

const _: () = assert!(std::mem::size_of::<ZfDFlash2TreeMeta>() == 176);
const _: () = assert!(std::mem::size_of::<ZfDFlash2TreeOut>() == 2120);


