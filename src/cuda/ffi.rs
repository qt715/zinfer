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
pub const CUDA_MEMCPY_H2D: c_int = 1;
pub const CUDA_MEMCPY_D2H: c_int = 2;
pub const CUDA_MEMCPY_D2D: c_int = 3;
pub const CUDA_STREAM_NON_BLOCKING: u32 = 1;
pub const CUDA_EVENT_DISABLE_TIMING: u32 = 2;
pub const CUDA_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT: c_int = 16;

pub const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;
pub const CUDA_R_32F: c_int = 0;
pub const CUBLAS_COMPUTE_32F: c_int = 68;
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;
pub const CUBLAS_DEFAULT_MATH: c_int = 0;

/// `enum ZfQType`.
pub const ZF_Q_F32: i32 = 0;
pub const ZF_Q_BF16: i32 = 1;
pub const ZF_Q_W4G128: i32 = 2;
pub const ZF_Q_W3G128: i32 = 3;

/// `enum ZfKvType`.
pub const ZF_KV_F16: i32 = 0;
pub const ZF_KV_Q8: i32 = 1;
pub const ZF_KV_Q4: i32 = 2;
pub const ZF_KV_SEALKV3: i32 = 3;
pub const ZF_KV_SEALKV2: i32 = 4;

/// `ZF_KV_BLOCK`: tokens per paged KV block.
pub const ZF_KV_BLOCK: usize = 16;
/// `ZF_QSA_SCORE_TILE`: row tile size used by `zf_qsa_select` to bound score scratch VRAM.
pub const ZF_QSA_SCORE_TILE: usize = 64;
/// `struct ZfWeight`: one linear weight `W[n][k]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZfWeight {
    pub data: *const c_void,
    pub scales: *const c_void,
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
    pub qtype: i32,
    pub n_experts: i32,
    pub n: i32,
    pub k: i32,
}

unsafe extern "C" {
    // ---------------- CUDA runtime ----------------
    pub fn cudaGetDeviceCount(count: *mut c_int) -> cudaError_t;
    pub fn cudaSetDevice(device: c_int) -> cudaError_t;
    pub fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> cudaError_t;
    pub fn cudaDeviceGetPCIBusId(pci_bus_id: *mut c_char, len: c_int, device: c_int) -> cudaError_t;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> cudaError_t;
    pub fn cudaMalloc(ptr: *mut *mut c_void, size: usize) -> cudaError_t;
    pub fn cudaFree(ptr: *mut c_void) -> cudaError_t;
    pub fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> cudaError_t;
    pub fn cudaFreeHost(ptr: *mut c_void) -> cudaError_t;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int) -> cudaError_t;
    pub fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int, stream: cudaStream_t) -> cudaError_t;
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
    pub fn cudaStreamBeginCapture(stream: cudaStream_t, mode: c_int) -> cudaError_t;
    pub fn cudaStreamEndCapture(stream: cudaStream_t, graph: *mut cudaGraph_t) -> cudaError_t;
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
    pub fn zf_moe_down(
        act: *const f32,
        t: c_int,
        topk_idx: *const i32,
        top_k: c_int,
        w_down: ZfExpertWeight,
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
    pub fn zf_gdn_chunk_prefill(
        qkv: *const f32,
        g: *const f32,
        beta: *const f32,
        ssm_state_pool: *mut f32,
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
    pub fn zf_apply_bitmask(
        logits: *mut f32,
        ld: c_int,
        b: c_int,
        v: c_int,
        mask: *const u32,
        mask_words: c_int,
        stream: cudaStream_t,
    ) -> c_int;
    pub fn zf_confidence(logits: *const f32, v: c_int, top_ids: *mut i32, top_vals: *mut f32, out: *mut f32, stream: cudaStream_t) -> c_int;
    pub fn zf_argmax(logits: *const f32, ld: c_int, b: c_int, v: c_int, out_id: *mut i32, out_val: *mut f32, stream: cudaStream_t)
    -> c_int;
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
}
