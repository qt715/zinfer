//! GPU forward engine for Hua-35B (Slice D host side): varlen chunked prefill and batched decode
//! (optionally replayed as CUDA Graphs), 4-stream Hyper-Connections, GDN / QSA mixers, MoE, Layer-1
//! PLE, UpLoop layerwise gated recurrence or block loop, CRAM + ProbFormer checkpoints, EBR latent
//! refinement, adaptive halting, over-refusal orthogonalisation, WSP steering, the MTP-3 drafter,
//! paged KV + recurrent slot pools with radix checkpoints and speculative snapshots.
//!
//! Every forward is a flat batch of `T` tokens from `B` sequences. All per-forward metadata is
//! written into one pinned staging block and uploaded with a single H2D copy, so the enqueued
//! kernel sequence only reads device memory and can be captured into a CUDA graph.

use super::arch::{ArchConfig, HaltMode, LayerKind, LayerStep, LoopConfig, LoopMode, SlotMap, layer_schedule};
use super::bundle::Bundle;
use super::ple::{EngramTable, PleGatherer, PleHasher};
use super::weights::{AttnWeights, DeviceLinear, DeviceVec, HcWeights, LayerWeights, Mixer, ModelWeights, MoeWeights};
use super::wsp::WspState;
use crate::cuda::ffi::{self, ZF_KV_BLOCK};
use crate::cuda::runtime::{Cublas, CudaGraph, DeviceBuffer, Event, PinnedBuffer, Stream, kcheck, mem_info};
use crate::sampling::PenaltyEntry;
use crate::scheduler::batcher::{ConfidenceStats, Fetch, ForwardOut, LogitsSource, ModelRunner, MtpSeq, RowRequest, RowResult, SPEC_DRAFT, StepOptions, StepSeq};
use crate::scheduler::pool::PoolBackend;
use crate::scheduler::radix::CkptBackend;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;

macro_rules! k {
    ($call:ident ( $($arg:expr),* $(,)? )) => {
        kcheck(unsafe { ffi::$call($($arg),*) }, stringify!($call))?
    };
}

/// Maximum sliding window (in tokens) for the 1 MTP draft layer's KV cache.
/// Bounds MTP KV VRAM to < 50 MiB even at 1M context while preserving exact parity for `<= 4096`.
pub const MTP_KV_WINDOW: usize = 4096;

/// KV cache element format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    F16,
    Q8,
    Q4,
    SealKv3,
    SealKv2,
}

impl KvDtype {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Some(Self::F16),
            "q8" | "int8" => Some(Self::Q8),
            "q4" | "int4" => Some(Self::Q4),
            "sealkv3" | "seal3" => Some(Self::SealKv3),
            "sealkv2" | "seal2" => Some(Self::SealKv2),
            _ => None,
        }
    }
    pub fn code(self) -> i32 {
        match self {
            Self::F16 => ffi::ZF_KV_F16,
            Self::Q8 => ffi::ZF_KV_Q8,
            Self::Q4 => ffi::ZF_KV_Q4,
            Self::SealKv3 => ffi::ZF_KV_SEALKV3,
            Self::SealKv2 => ffi::ZF_KV_SEALKV2,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
            Self::SealKv3 => "sealkv3",
            Self::SealKv2 => "sealkv2",
        }
    }
    pub fn is_sealkv(self) -> bool {
        matches!(self, Self::SealKv3 | Self::SealKv2)
    }
}

/// Exact device-memory breakdown matching `Engine::load`.
#[derive(Debug, Clone, Copy)]
pub struct VramEstimate {
    pub weights_bytes: usize,
    pub trunk_kv_bytes: usize,
    pub trunk_idx_pool_bytes: usize,
    pub mtp_kv_bytes: usize,
    pub kv_bytes: usize,
    pub slot_state_bytes: usize,
    pub recurrent_and_ckpt_bytes: usize,
    pub scratch_bytes: usize,
    pub total_bytes: usize,
}

impl EngineConfig {
    /// Compute the exact VRAM footprint `Engine::load` allocates for `(arch, loop_cfg, weights_bytes)`.
    pub fn estimate_vram(&self, arch: &ArchConfig, loop_cfg: Option<&LoopConfig>, weights_bytes: usize) -> VramEstimate {
        let lp = if self.disable_loop { None } else { loop_cfg };
        let slots = SlotMap::new(arch, lp);
        let (tm, bm, rm) = (self.max_tokens, self.max_seqs, self.max_logit_rows);
        let max_blocks = self.max_seq_len.div_ceil(ZF_KV_BLOCK);
        let n_blocks = self.kv_pool_tokens.div_ceil(ZF_KV_BLOCK).max(max_blocks).max(64);
        let mtp_window_blocks = self.max_seq_len.min(MTP_KV_WINDOW).div_ceil(ZF_KV_BLOCK).max(1);
        let mtp_n_blocks = bm * mtp_window_blocks;
        let k_blk_bytes = unsafe { ffi::zf_kv_k_block_bytes(self.kv_dtype.code(), arch.head_dim as i32) };
        let v_blk_bytes = unsafe { ffi::zf_kv_v_block_bytes(self.kv_dtype.code(), arch.head_dim as i32) };
        let idx_row_bytes = unsafe { ffi::zf_idx_pool_row_bytes(arch.indexer_head_dim as i32) };
        let pools_per_block = ZF_KV_BLOCK / arch.indexer_compress_ratio;

        let trunk_kv_bytes = slots.n_full * n_blocks * arch.num_kv_heads * (k_blk_bytes + v_blk_bytes);
        let trunk_idx_pool_bytes = slots.n_full * n_blocks * pools_per_block * idx_row_bytes;
        let mtp_kv_bytes = if slots.mtp_kv_layer().is_some() {
            mtp_n_blocks * (arch.num_kv_heads * (k_blk_bytes + v_blk_bytes) + pools_per_block * idx_row_bytes)
        } else {
            0
        };
        let kv_bytes = trunk_kv_bytes + trunk_idx_pool_bytes + mtp_kv_bytes;

        let max_loops = lp.map_or(1, |l| l.max_loops);
        let schedules: Vec<_> = (1..=max_loops).map(|r| layer_schedule(arch, lp, r)).collect();
        let save_prefixes = self.spec_snapshots && schedules.iter().any(|steps| !steps.iter().any(|s| s.cram_after));
        let hcd = arch.hc_dim();
        let ssm_stride = arch.linear_v_heads * arch.linear_k_dim * arch.linear_v_dim * 4;
        let conv_stride = (arch.conv_kernel - 1) * arch.gdn_conv_dim() * 4;
        let ple_stride = arch.ple.as_ref().map_or(0, |g| g.conv_history() * hcd * 4);
        let idx_tail_stride = (arch.indexer_compress_ratio - 1) * arch.indexer_head_dim * 4;
        let sealkv_stage_stride = if self.kv_dtype.is_sealkv() { 2 * ZF_KV_BLOCK * arch.num_kv_heads * arch.head_dim * 2 } else { 0 };
        let n_kv = slots.n_kv_cache_layers();
        let slot_state_bytes = slots.n_gdn_cache_layers() * (ssm_stride + conv_stride)
            + ple_stride
            + n_kv * idx_tail_stride
            + n_kv * 2 * sealkv_stage_stride;
        let prefix_stride = slots.n_gdn_cache_layers() * (ssm_stride + conv_stride)
            + ple_stride
            + slots.n_full * idx_tail_stride
            + slots.n_full * sealkv_stage_stride;
        let recurrent_and_ckpt_bytes = (bm + self.gpu_ckpts + if self.spec_snapshots { bm } else { 0 }) * slot_state_bytes
            + if save_prefixes { bm * SPEC_DRAFT * prefix_stride } else { 0 }
            + bm * cache_undo_bytes(arch, self.kv_dtype, if self.spec_snapshots { slots.n_full } else { 0 }, false)
            + bm * cache_undo_bytes(arch, self.kv_dtype, usize::from(slots.mtp_kv_layer().is_some()), true);

        let d = arch.hidden_size;
        let lo_cols = arch.hc_low_rank + arch.hc_count;
        let max_pools = self.max_seq_len.div_ceil(arch.indexer_compress_ratio);
        let top_pools = arch.qsa_top_pools();
        let k = arch.experts_per_tok;
        let is = arch.shared_intermediate;
        let ple_dim = arch.ple.as_ref().map_or(0, |g| g.embed_dim());
        let (m, h1, h2, n_hist) = match lp {
            Some(l) => (l.cram_slots, l.energy_hidden, l.energy_hidden / 2, if l.mode == LoopMode::Block { l.max_loops + 1 } else { 0 }),
            None => (0, 0, 0, 0),
        };
        let has_mtp = arch.mtp_layers > 0;
        let mtp_rows = if has_mtp { tm } else { 0 };
        let f32b = |n: usize| n.max(1) * 4;
        let scratch_bytes = f32b(tm * hcd) * 4
            + f32b(tm * lo_cols)
            + f32b(tm * d) * 2
            + f32b(tm * (arch.gdn_conv_dim() + arch.gdn_value_dim()))
            + f32b(tm * 2 * arch.linear_v_heads)
            + f32b(tm * arch.gdn_conv_dim())
            + f32b(tm * arch.linear_v_heads) * 2
            + f32b(tm * arch.gdn_value_dim())
            + f32b(tm * arch.q_proj_dim())
            + f32b(tm * 2 * arch.kv_dim())
            + f32b(tm * arch.indexer_qk_dim())
            + f32b(tm * arch.attn_out_dim())
            + f32b(tm * top_pools)
            + f32b(tm)
            + f32b(tm.min(ffi::ZF_QSA_SCORE_TILE) * max_pools)
            + f32b(tm * arch.num_experts)
            + f32b(tm * k) * 2
            + f32b(tm * k * arch.moe_intermediate)
            + f32b(tm * k * d)
            + f32b(tm * 2 * is)
            + f32b(tm * is)
            + f32b(tm * d)
            + f32b(tm)
            + f32b(tm * ple_dim)
            + f32b(if ple_dim > 0 { tm * hcd } else { 0 }) * 3
            + f32b(if ple_dim > 0 { tm * d } else { 0 })
            + f32b(tm * d) * 9
            + f32b(tm) * 2
            + f32b(tm * is) * 5
            + f32b(bm * m * d) * 2
            + f32b(bm) * 4
            + f32b(bm * d)
            + f32b(bm * (4 * d + h1 + h2))
            + n_hist * f32b(tm * hcd)
            + f32b(rm.max(bm) * hcd)
            + f32b(rm * arch.vocab_size)
            + f32b(mtp_rows * hcd) * 3
            + f32b(mtp_rows * d) * 2
            + f32b(if has_mtp { bm * arch.vocab_size } else { 0 })
            + (bm * idx_tail_stride).max(4)
            + 2 * (bm * sealkv_stage_stride).max(4)
            + bm * max_blocks * 4
            + mtp_n_blocks * 4
            + 2 * (6 * tm + 2 * bm + 1 + rm) * 4;
        let scratch_bytes = scratch_bytes + lp.filter(|l| l.mode == LoopMode::GatedWorkspace).map_or(0, |l| {
            let (pre, shadow, stage) = workspace_cache_sizes(arch, self, l);
            pre.max(1) + shadow + stage + bm*(ssm_stride+conv_stride)
                + f32b(tm*hcd)*6 + f32b(tm)*3 + f32b(tm*128.min(hcd)) + bm*max_blocks*4
        });

        VramEstimate {
            weights_bytes,
            trunk_kv_bytes,
            trunk_idx_pool_bytes,
            mtp_kv_bytes,
            kv_bytes,
            slot_state_bytes,
            recurrent_and_ckpt_bytes,
            scratch_bytes,
            total_bytes: weights_bytes + kv_bytes + recurrent_and_ckpt_bytes + scratch_bytes,
        }
    }
}
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub max_seqs: usize,
    pub max_seq_len: usize,
    /// Tokens per forward (prefill chunk size, also bounds decode batch * draft length).
    pub max_tokens: usize,
    /// Maximum logits rows per forward (decode batch x (1 + draft tokens)).
    pub max_logit_rows: usize,
    pub kv_dtype: KvDtype,
    /// Paged KV pool capacity in tokens (shared by all sequences + the radix cache).
    pub kv_pool_tokens: usize,
    pub gpu_ckpts: usize,
    pub cpu_ckpts: usize,
    /// Allocate per-slot recurrent snapshots (required for MTP / LoopMax speculation).
    pub spec_snapshots: bool,
    pub cuda_graphs: bool,
    /// Ignore loop sidecars and run the plain stack (parity / ablation).
    pub disable_loop: bool,
    pub tau_p1: f32,
    pub tau_p2: f32,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            max_seqs: 8,
            max_seq_len: 131_072,
            max_tokens: 512,
            max_logit_rows: 64,
            kv_dtype: KvDtype::Q8,
            kv_pool_tokens: 262_144,
            gpu_ckpts: 4,
            cpu_ckpts: 16,
            spec_snapshots: true,
            cuda_graphs: true,
            disable_loop: false,
            tau_p1: super::workspace::TAU_P1,
            tau_p2: super::workspace::TAU_P2,
        }
    }
}

struct KvLayer {
    k: DeviceBuffer,
    v: DeviceBuffer,
    idx_pool: DeviceBuffer,
}

#[derive(Clone, Copy)]
enum UndoRegion { K, V, Index, Sink, Tail, IndexTail }

struct UndoSpan {
    pos: usize,
    layer: usize,
    region: UndoRegion,
    offset: usize,
    bytes: usize,
    saved: usize,
}

/// Write-ahead journal for the at-most-four positions touched by speculation.
/// Copies run on the inference stream, outside graph capture.
#[derive(Default)]
struct CacheUndo {
    data: Option<DeviceBuffer>,
    spans: Vec<UndoSpan>,
    used: usize,
    base: Option<usize>,
    snapshot: bool,
}

fn cache_undo_bytes(a: &ArchConfig, dtype: KvDtype, layers: usize, mtp: bool) -> usize {
    let window = SPEC_DRAFT + 1;
    let ratio = a.indexer_compress_ratio;
    let idx = unsafe { ffi::zf_idx_pool_row_bytes(a.indexer_head_dim as i32) };
    let kv = a.num_kv_heads * unsafe {
        ffi::zf_kv_k_block_bytes(dtype.code(), a.head_dim as i32) + ffi::zf_kv_v_block_bytes(dtype.code(), a.head_dim as i32)
    };
    let fp16 = a.kv_dim() * 2;
    let cache = if dtype.is_sealkv() { kv + window * 2 * fp16 } else { window * kv / ZF_KV_BLOCK };
    let staging = if mtp {
        (ratio - 1) * a.indexer_head_dim * 4 + if dtype.is_sealkv() { 4 * ZF_KV_BLOCK * fp16 } else { 0 }
    } else { 0 };
    layers * (cache + window.div_ceil(ratio) * idx + staging)
}

impl CacheUndo {
    fn new(bytes: usize) -> Result<Self> {
        Ok(Self { data: Some(DeviceBuffer::alloc(bytes)?), ..Self::default() })
    }

    fn clear(&mut self) {
        self.spans.clear();
        self.used = 0;
        self.base = None;
        self.snapshot = false;
    }
}

#[derive(Clone, Copy)]
enum KvRoundMode {
    Commit,
    Preview,
    EarlyExitFirst,
    EarlyExitNext,
    WorkspacePreview,
}
/// One per-slot recurrent region: `pool` holds `n_slots` consecutive `stride`-byte states.
struct RecurrentRegion {
    pool: DeviceBuffer,
    stride: usize,
    /// Proper verification prefixes indexed by [slot][accepted draft count][state].
    prefixes: Option<DeviceBuffer>,
}

impl RecurrentRegion {
    fn new(bm: usize, stride: usize, save_prefixes: bool, stream: &Stream) -> Result<Self> {
        Ok(Self {
            pool: DeviceBuffer::zeroed(bm * stride, stream)?,
            stride,
            prefixes: if save_prefixes { Some(DeviceBuffer::alloc(bm * SPEC_DRAFT * stride)?) } else { None },
        })
    }

    fn prefix_ptr(&self, save: bool) -> *mut f32 {
        if save { self.prefixes.as_ref().expect("prefix arena").as_ptr() } else { ptr::null_mut() }
    }
}

/// Step-local cache workspace: pre-anchor recurrent state and touched
/// blocks only. Each preview QSA table aliases the persistent prefix, with
/// current step blocks remapped to a shadow suffix of that layer's allocation.
struct WorkspaceRun {
    operators: super::workspace::WorkspaceScratch,
    loop_cd_omega: f32,
    anchor: DeviceBuffer,
    p0: DeviceBuffer,
    p1: DeviceBuffer,
    syndrome0: DeviceBuffer,
    syndrome1: DeviceBuffer,
    host: PinnedBuffer<f32>,
    pre: DeviceBuffer,
    block_tables: DeviceBuffer,
    slot_mapping: DeviceBuffer,
    index_tail: RecurrentRegion,
    sink: Option<RecurrentRegion>,
    tail: Option<RecurrentRegion>,
    conv: RecurrentRegion,
    ssm: RecurrentRegion,
}

#[derive(Clone, Copy)]
struct WorkspaceSpan {
    scratch: *mut u8,
    bytes: usize,
    offset: usize,
}

fn workspace_cache_sizes(a: &ArchConfig, cfg: &EngineConfig, lp: &LoopConfig) -> (usize, usize, usize) {
    let bm = cfg.max_seqs;
    let gdn = bm * (a.linear_v_heads * a.linear_k_dim * a.linear_v_dim
        + (a.conv_kernel - 1) * a.gdn_conv_dim()) * 4;
    let blocks = cfg.max_tokens.div_ceil(ZF_KV_BLOCK) + 2 * bm;
    let kv = a.num_kv_heads * unsafe {
        ffi::zf_kv_k_block_bytes(cfg.kv_dtype.code(), a.head_dim as i32)
        + ffi::zf_kv_v_block_bytes(cfg.kv_dtype.code(), a.head_dim as i32)
    };
    let idx = ZF_KV_BLOCK / a.indexer_compress_ratio * unsafe { ffi::zf_idx_pool_row_bytes(a.indexer_head_dim as i32) };
    let stage = bm * ((a.indexer_compress_ratio - 1) * a.indexer_head_dim * 4
        + if cfg.kv_dtype.is_sealkv() { 4 * ZF_KV_BLOCK * a.kv_dim() * 2 } else { 0 });
    let qsa = blocks * (kv + idx) + stage;
    let (mut pre, mut shadow) = (0, 0);
    for layer in lp.core_start..lp.core_end {
        if a.kind(layer) == LayerKind::Linear { pre += gdn; }
        else { pre += qsa; shadow += blocks * (kv + idx); }
    }
    (pre, shadow, stage)
}

fn fixed_pass_counts(tokens: usize, loops: usize) -> [usize; 3] {
    let mut counts = [0; 3];
    counts[loops.clamp(1, 3)-1] = tokens;
    counts
}

#[path = "workspace_run.rs"]
mod workspace_run;

/// Per-forward metadata, mirrored host (pinned) -> device in one copy.
struct Meta {
    host: PinnedBuffer<i32>,
    dev: DeviceBuffer,
    upload_done: Event,
    pending: bool,
}

/// Metadata input, including the optional residual row for the MTP drafter.
type SeqSpec<'a> = (usize, &'a [u32], usize, bool, Option<usize>);

impl Meta {
    fn new(tm: usize, bm: usize, rm: usize) -> Result<Self> {
        let len = 6 * tm + 2 * bm + 1 + rm;
        Ok(Self {
            host: PinnedBuffer::new(len)?,
            dev: DeviceBuffer::alloc(len * 4)?,
            upload_done: Event::new()?,
            pending: false,
        })
    }
    fn d(&self, off: usize) -> *const i32 {
        self.dev.at::<i32>(off)
    }
    fn prepare(&mut self) -> Result<()> {
        if self.pending {
            self.upload_done.synchronize()?;
            self.pending = false;
        }
        Ok(())
    }
    fn upload(&mut self, stream: &Stream, len: usize) -> Result<()> {
        unsafe { stream.h2d(self.dev.ptr(), self.host.as_ptr().cast(), len * 4)? };
        self.upload_done.record(stream)?;
        self.pending = true;
        Ok(())
    }
}

/// Device pointers + sizes of the forward being enqueued.
#[derive(Clone, Copy)]
struct Fwd {
    t: usize,
    b: usize,
    rows: usize,
    max_len: usize,
    tokens: *const i32,
    token_seq: *const i32,
    token_slot: *const i32,
    positions: *const i32,
    slot_mapping: *const i32,
    cu: *const i32,
    slot_ids: *const i32,
    logit_rows: *const i32,
    src_rows: *const i32,
    use_select: bool,
    save_spec_prefixes: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GraphKey {
    b: usize,
    t: usize,
    rows: usize,
    num_loops: usize,
    halt_soft: bool,
    use_select: bool,
    save_spec_prefixes: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MtpGraphKey {
    b: usize,
    from_main: bool,
    use_select: bool,
}

/// Activation scratch (all FP32 unless noted), sized for `tm` tokens / `bm` sequences.
struct Scratch {
    res: DeviceBuffer,
    res_prev: DeviceBuffer,
    xn: DeviceBuffer,
    lo: DeviceBuffer,
    gate: DeviceBuffer,
    mixed: DeviceBuffer,
    y: DeviceBuffer,
    gin: DeviceBuffer,
    ba: DeviceBuffer,
    conv_out: DeviceBuffer,
    g: DeviceBuffer,
    beta: DeviceBuffer,
    core: DeviceBuffer,
    qg: DeviceBuffer,
    kvb: DeviceBuffer,
    idx: DeviceBuffer,
    attn: DeviceBuffer,
    sel: DeviceBuffer,
    nsel: DeviceBuffer,
    scores: DeviceBuffer,
    rlog: DeviceBuffer,
    tidx: DeviceBuffer,
    tw: DeviceBuffer,
    act: DeviceBuffer,
    pairs: DeviceBuffer,
    sgu: DeviceBuffer,
    shact: DeviceBuffer,
    sh: DeviceBuffer,
    sg: DeviceBuffer,
    ple_host: PinnedBuffer<f32>,
    ple_upload_done: Event,
    ple_pending: bool,
    ple_emb: DeviceBuffer,
    pkey: DeviceBuffer,
    pval: DeviceBuffer,
    gated: DeviceBuffer,
    normed: DeviceBuffer,
    hmean: DeviceBuffer,
    hlayer_in: DeviceBuffer,
    u_state: DeviceBuffer,
    u_tmp: DeviceBuffer,
    u_init: DeviceBuffer,
    u_norm: DeviceBuffer,
    u_mlp: DeviceBuffer,
    tok_u: DeviceBuffer,
    tok_u_tmp: DeviceBuffer,
    pf_g: DeviceBuffer,
    pf_up: DeviceBuffer,
    pf_ug: DeviceBuffer,
    pf_uup: DeviceBuffer,
    pf_uact: DeviceBuffer,
    ctx: DeviceBuffer,
    proj: DeviceBuffer,
    slot_ctx: DeviceBuffer,
    slot_vecs: DeviceBuffer,
    cram_e: DeviceBuffer,
    e_cur: DeviceBuffer,
    e_prev: DeviceBuffer,
    p_cont: DeviceBuffer,
    halt_host: PinnedBuffer<f32>,
    grad: DeviceBuffer,
    eh_scratch: DeviceBuffer,
    hist: Vec<DeviceBuffer>,
    hist_ptrs: DeviceBuffer,
    head_in: DeviceBuffer,
    logits: DeviceBuffer,
    mtp_h: DeviceBuffer,
    mtp_res: DeviceBuffer,
    mtp_e: DeviceBuffer,
    mtp_fe: DeviceBuffer,
    mtp_hn: DeviceBuffer,
    draft_logits: DeviceBuffer,
    idx_tail_tmp: DeviceBuffer,
    sealkv_sink_tmp: DeviceBuffer,
    sealkv_tail_tmp: DeviceBuffer,
}
fn f32buf(n: usize) -> Result<DeviceBuffer> {
    DeviceBuffer::alloc(n.max(1) * 4)
}

/// Device + pinned staging for logits post-processing (grown on demand).
#[derive(Default)]
struct PostBufs {
    cap_pen: usize,
    cap_rows: usize,
    pen_ids: Option<(PinnedBuffer<i32>, DeviceBuffer)>,
    pen_mul: Option<(PinnedBuffer<f32>, DeviceBuffer)>,
    pen_add: Option<(PinnedBuffer<f32>, DeviceBuffer)>,
    mask: Option<(PinnedBuffer<u32>, DeviceBuffer)>,
    params_f: Option<(PinnedBuffer<f32>, DeviceBuffer)>,
    params_i: Option<(PinnedBuffer<i32>, DeviceBuffer)>,
    out_ids: Option<(PinnedBuffer<i32>, DeviceBuffer)>,
    out_vals: Option<(PinnedBuffer<f32>, DeviceBuffer)>,
    confidence: Option<(PinnedBuffer<f32>, DeviceBuffer)>,
}

fn staged<T: Copy>(n: usize) -> Result<(PinnedBuffer<T>, DeviceBuffer)> {
    Ok((PinnedBuffer::new(n.max(1))?, DeviceBuffer::alloc(n.max(1) * std::mem::size_of::<T>())?))
}

pub struct Engine {
    pub arch: ArchConfig,
    pub loop_cfg: Option<LoopConfig>,
    pub slots: SlotMap,
    pub cfg: EngineConfig,
    stream: Stream,
    blas: Cublas,
    w: ModelWeights,
    ple: Option<PleGatherer>,
    kv: Vec<KvLayer>,
    n_blocks: usize,
    max_blocks: usize,
    mtp_window: usize,
    mtp_window_blocks: usize,
    mtp_block_tables: DeviceBuffer,
    kv_bytes: usize,
    gdn_ssm: Vec<RecurrentRegion>,
    gdn_conv: Vec<RecurrentRegion>,
    ple_conv: Option<RecurrentRegion>,
    idx_tail: Vec<RecurrentRegion>,
    sealkv_sink: Vec<RecurrentRegion>,
    sealkv_tail: Vec<RecurrentRegion>,
    slot_state_bytes: usize,
    block_tables_host: Vec<i32>,
    block_tables: DeviceBuffer,
    block_tables_stage: PinnedBuffer<i32>,
    block_tables_dirty: Vec<Option<std::ops::Range<usize>>>,
    block_tables_done: Event,
    block_tables_pending: bool,
    ckpt_gpu: Vec<DeviceBuffer>,
    ckpt_cpu: Vec<PinnedBuffer<u8>>,
    snapshots: Vec<DeviceBuffer>,
    /// Length of each sequence in the latest prefix-causal verification, zero otherwise.
    prefix_lens: Vec<usize>,
    prefix_gdn_layers: usize,
    trunk_undo: Vec<CacheUndo>,
    mtp_undo: Vec<CacheUndo>,
    s: Scratch,
    workspace: Option<WorkspaceRun>,
    meta: Meta,
    mtp_meta: Meta,
    attn_res_bias: Option<DeviceBuffer>,
    steering: Option<(DeviceVec, DeviceVec, usize, f32)>,
    wsp_version: u64,
    graphs: HashMap<GraphKey, CudaGraph>,
    mtp_graphs: HashMap<MtpGraphKey, CudaGraph>,
    snapshot_graphs: HashMap<(usize, bool), CudaGraph>,
    prefix_graphs: HashMap<(usize, usize, usize), CudaGraph>,
    schedules: Vec<Vec<LayerStep>>,
    ple_rows: Vec<u32>,
    post: PostBufs,
    n_logit_rows: usize,
    n_draft_rows: usize,
    last_main_t: usize,
    mtp_rows_out: Vec<usize>,
    pub load_time_s: f64,
}

impl Engine {
    pub fn load(bundle: &Bundle, cfg: EngineConfig) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let arch = bundle.arch().clone();
        let loop_cfg = if cfg.disable_loop { None } else { bundle.loop_cfg.clone() };
        ensure!(cfg.max_seqs > 0 && cfg.max_tokens > 0 && cfg.max_logit_rows > 0, "engine sizes must be > 0");
        ensure!(cfg.tau_p1.is_finite() && cfg.tau_p2.is_finite(), "syndrome thresholds must be finite");
        ensure!(cfg.max_logit_rows <= cfg.max_tokens, "max_logit_rows must be <= max_tokens");
        ensure!(cfg.gpu_ckpts >= 1, "at least one GPU checkpoint slot is required");
        let slots = SlotMap::new(&arch, loop_cfg.as_ref());
        let stream = Stream::new()?;
        let blas = Cublas::new(&stream)?;
        let w = ModelWeights::load(bundle, &stream).context("uploading weights")?;
        ensure!(w.loop_w.is_some() || w.workspace.is_some() || loop_cfg.is_none(), "loop configuration without loop weights");

        let ple = match (&arch.ple, bundle.ple_dir()) {
            (Some(geom), Some(dir)) => Some(PleGatherer::new(
                PleHasher::new(geom, arch.eos_token_id),
                EngramTable::open(&dir, geom).context("opening PLE engram")?,
            )),
            (Some(_), None) => bail!("the architecture has a PLE layer but the bundle has no ple_engram sidecar"),
            (None, _) => None,
        };

        let hcd = arch.hc_dim();
        let tm = cfg.max_tokens;
        let bm = cfg.max_seqs;
        let rm = cfg.max_logit_rows;
        let max_blocks = cfg.max_seq_len.div_ceil(ZF_KV_BLOCK);
        // The pool hands out at least 64 blocks and one full-length sequence must always fit.
        let n_blocks = cfg.kv_pool_tokens.div_ceil(ZF_KV_BLOCK).max(max_blocks).max(64);
        let mtp_window_blocks = cfg.max_seq_len.min(MTP_KV_WINDOW).div_ceil(ZF_KV_BLOCK).max(1);
        let mtp_window = mtp_window_blocks * ZF_KV_BLOCK;
        let mtp_n_blocks = bm * mtp_window_blocks;

        let k_blk_bytes = unsafe { ffi::zf_kv_k_block_bytes(cfg.kv_dtype.code(), arch.head_dim as i32) };
        let v_blk_bytes = unsafe { ffi::zf_kv_v_block_bytes(cfg.kv_dtype.code(), arch.head_dim as i32) };
        let idx_row_bytes = unsafe { ffi::zf_idx_pool_row_bytes(arch.indexer_head_dim as i32) };
        let ratio = arch.indexer_compress_ratio;
        let pools_per_block = ZF_KV_BLOCK / ratio;
        let mut kv = Vec::new();
        let mut kv_bytes = 0;
        for li in 0..slots.n_kv_cache_layers() {
            let blocks = if Some(li) == slots.mtp_kv_layer() { mtp_n_blocks } else { n_blocks };
            let shadow = loop_cfg.as_ref().is_some_and(|l| l.mode == LoopMode::GatedWorkspace
                && (l.core_start..l.core_end).any(|layer| slots.kv_slot(layer) == Some(li)));
            let capacity = blocks + if shadow { tm.div_ceil(ZF_KV_BLOCK)+2*bm } else { 0 };
            let kv_layer = KvLayer {
                k: DeviceBuffer::zeroed(capacity * arch.num_kv_heads * k_blk_bytes, &stream)?,
                v: DeviceBuffer::zeroed(capacity * arch.num_kv_heads * v_blk_bytes, &stream)?,
                idx_pool: DeviceBuffer::zeroed(capacity * pools_per_block * idx_row_bytes, &stream)?,
            };
            kv_bytes += blocks * (arch.num_kv_heads*(k_blk_bytes+v_blk_bytes) + pools_per_block*idx_row_bytes);
            kv.push(kv_layer);
        }
        let mtp_tables_host: Vec<i32> = (0..mtp_n_blocks as i32).collect();
        let mtp_block_tables = DeviceBuffer::from_slice(&mtp_tables_host)?;

        let schedules: Vec<_> = (1..=loop_cfg.as_ref().map_or(1, |l| l.max_loops))
            .map(|r| layer_schedule(&arch, loop_cfg.as_ref(), r))
            .collect();
        let save_prefixes = cfg.spec_snapshots && schedules.iter().any(|steps| !steps.iter().any(|s| s.cram_after));
        let ssm_stride = arch.linear_v_heads * arch.linear_k_dim * arch.linear_v_dim * 4;
        let conv_stride = (arch.conv_kernel - 1) * arch.gdn_conv_dim() * 4;
        let mut gdn_ssm = Vec::new();
        let mut gdn_conv = Vec::new();
        for _ in 0..slots.n_gdn_cache_layers() {
            gdn_ssm.push(RecurrentRegion::new(bm, ssm_stride, save_prefixes, &stream)?);
            gdn_conv.push(RecurrentRegion::new(bm, conv_stride, save_prefixes, &stream)?);
        }
        let ple_conv = match &arch.ple {
            Some(g) => {
                let stride = g.conv_history() * hcd * 4;
                Some(RecurrentRegion::new(bm, stride, save_prefixes, &stream)?)
            }
            None => None,
        };
        let idx_tail_stride = (ratio - 1) * arch.indexer_head_dim * 4;
        let mut idx_tail = Vec::with_capacity(slots.n_kv_cache_layers());
        let mut sealkv_sink = Vec::new();
        let mut sealkv_tail = Vec::new();
        let sealkv_stage_stride = 2 * ZF_KV_BLOCK * arch.num_kv_heads * arch.head_dim * 2;
        for li in 0..slots.n_kv_cache_layers() {
            let trunk = Some(li) != slots.mtp_kv_layer();
            idx_tail.push(RecurrentRegion::new(bm, idx_tail_stride, save_prefixes && trunk, &stream)?);
            if cfg.kv_dtype.is_sealkv() {
                sealkv_sink.push(RecurrentRegion::new(bm, sealkv_stage_stride, false, &stream)?);
                sealkv_tail.push(RecurrentRegion::new(bm, sealkv_stage_stride, save_prefixes && trunk, &stream)?);
            }
        }
        let slot_state_bytes = slots.n_gdn_cache_layers() * (ssm_stride + conv_stride)
            + ple_conv.as_ref().map_or(0, |r| r.stride)
            + idx_tail.iter().map(|r| r.stride).sum::<usize>()
            + sealkv_sink.iter().map(|r| r.stride).sum::<usize>()
            + sealkv_tail.iter().map(|r| r.stride).sum::<usize>();

        let ckpt_gpu = (0..cfg.gpu_ckpts).map(|_| DeviceBuffer::alloc(slot_state_bytes)).collect::<Result<Vec<_>>>()?;
        let ckpt_cpu = (0..cfg.cpu_ckpts).map(|_| PinnedBuffer::<u8>::new(slot_state_bytes)).collect::<Result<Vec<_>>>()?;
        let snapshots = if cfg.spec_snapshots {
            (0..bm).map(|_| DeviceBuffer::alloc(slot_state_bytes)).collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let s = Self::alloc_scratch(&arch, loop_cfg.as_ref(), &cfg, &w)?;
        let workspace = match (&w.workspace, &loop_cfg) {
            (Some(w), Some(lp)) if lp.mode == LoopMode::GatedWorkspace => {
                let (pre, _, _) = workspace_cache_sizes(&arch, &cfg, lp);
                Some(WorkspaceRun {
                    operators: w.scratch(tm, &arch)?,
                    loop_cd_omega: bundle.workspace.as_ref().unwrap().loop_cd_omega(),
                    anchor: f32buf(tm*hcd)?, p0: f32buf(tm*hcd)?, p1: f32buf(tm*hcd)?,
                    syndrome0: f32buf(tm)?, syndrome1: f32buf(tm)?,
                    host: PinnedBuffer::new(tm)?,
                    pre: DeviceBuffer::alloc(pre.max(1))?,
                    block_tables: DeviceBuffer::alloc(bm*max_blocks*4)?,
                    slot_mapping: f32buf(tm)?,
                    index_tail: RecurrentRegion::new(bm,idx_tail_stride,false,&stream)?,
                    sink: cfg.kv_dtype.is_sealkv().then(|| RecurrentRegion::new(bm,sealkv_stage_stride,false,&stream)).transpose()?,
                    tail: cfg.kv_dtype.is_sealkv().then(|| RecurrentRegion::new(bm,sealkv_stage_stride,false,&stream)).transpose()?,
                    conv: RecurrentRegion::new(bm, conv_stride, false, &stream)?,
                    ssm: RecurrentRegion::new(bm, ssm_stride, false, &stream)?,
                })
            }
            _ => None,
        };
        let attn_res_bias = match (&w.loop_w, &loop_cfg) {
            (Some(lw), Some(lp)) if lp.mode == LoopMode::Block => {
                let ar = lw.attn_res.as_ref().context("block loop mode without loop_attn_res weights")?;
                Some(DeviceBuffer::from_slice(&attn_res_bias_table(ar.max_loops, arch.hc_count, &ar.loop_depth_bias, &ar.coda_depth_bias))?)
            }
            _ => None,
        };

        let block_tables_host = vec![0i32; bm * max_blocks];
        let block_tables = DeviceBuffer::from_slice(&block_tables_host)?;
        let block_tables_stage = PinnedBuffer::new(bm * max_blocks)?;
        let block_tables_done = Event::new()?;
        let ple_rows = Vec::with_capacity(tm * ple.as_ref().map_or(0, |g| g.hasher.n_heads()));
        let meta = Meta::new(tm, bm, rm)?;
        let mtp_meta = Meta::new(tm, bm, rm)?;
        let trunk_undo = (0..bm).map(|_| CacheUndo::new(cache_undo_bytes(&arch, cfg.kv_dtype, if cfg.spec_snapshots { slots.n_full } else { 0 }, false))).collect::<Result<Vec<_>>>()?;
        let mtp_undo = (0..bm).map(|_| CacheUndo::new(cache_undo_bytes(&arch, cfg.kv_dtype, usize::from(slots.mtp_kv_layer().is_some()), true))).collect::<Result<Vec<_>>>()?;
        stream.synchronize()?;
        Ok(Self {
            arch,
            loop_cfg,
            slots,
            stream,
            blas,
            w,
            ple,
            kv,
            n_blocks,
            max_blocks,
            mtp_window,
            mtp_window_blocks,
            mtp_block_tables,
            kv_bytes,
            gdn_ssm,
            gdn_conv,
            ple_conv,
            idx_tail,
            sealkv_sink,
            sealkv_tail,
            slot_state_bytes,
            block_tables_host,
            block_tables,
            block_tables_stage,
            block_tables_dirty: vec![None; bm],
            block_tables_done,
            block_tables_pending: false,
            ckpt_gpu,
            ckpt_cpu,
            snapshots,
            prefix_lens: vec![0; bm],
            prefix_gdn_layers: 0,
            trunk_undo,
            mtp_undo,
            s,
            workspace,
            meta,
            mtp_meta,
            attn_res_bias,
            steering: None,
            wsp_version: 0,
            graphs: HashMap::new(),
            mtp_graphs: HashMap::new(),
            snapshot_graphs: HashMap::new(),
            prefix_graphs: HashMap::new(),
            schedules,
            ple_rows,
            post: PostBufs::default(),
            n_logit_rows: 0,
            n_draft_rows: 0,
            last_main_t: 0,
            mtp_rows_out: Vec::with_capacity(bm),
            load_time_s: t0.elapsed().as_secs_f64(),
            cfg,
        })
    }

    fn alloc_scratch(arch: &ArchConfig, lp: Option<&LoopConfig>, cfg: &EngineConfig, w: &ModelWeights) -> Result<Scratch> {
        let (tm, bm, rm) = (cfg.max_tokens, cfg.max_seqs, cfg.max_logit_rows);
        let d = arch.hidden_size;
        let hcd = arch.hc_dim();
        let lo_cols = arch.hc_low_rank + arch.hc_count;
        let max_pools = cfg.max_seq_len.div_ceil(arch.indexer_compress_ratio);
        let top_pools = arch.qsa_top_pools();
        let k = arch.experts_per_tok;
        let is = arch.shared_intermediate;
        let ple_dim = arch.ple.as_ref().map_or(0, |g| g.embed_dim());
        let (m, h1, h2, n_hist) = match lp {
            Some(l) => (l.cram_slots, l.energy_hidden, l.energy_hidden / 2, if l.mode == LoopMode::Block { l.max_loops + 1 } else { 0 }),
            None => (0, 0, 0, 0),
        };
        let has_mtp = w.mtp.is_some();
        let mtp_rows = if has_mtp { tm } else { 0 };
        let hist = (0..n_hist).map(|_| f32buf(tm * hcd)).collect::<Result<Vec<_>>>()?;
        let ptrs: Vec<u64> = hist.iter().map(|b| b.ptr() as u64).collect();
        let hist_ptrs = DeviceBuffer::from_slice(if ptrs.is_empty() { &[0u64][..] } else { &ptrs })?;
        let u_init = f32buf(tm * d)?;
        if lp.is_some() {
            u_init.copy_from_host_sync(0, &vec![1e-2f32; tm * d])?;
        }
        Ok(Scratch {
            res: f32buf(tm * hcd)?,
            res_prev: f32buf(tm * hcd)?,
            xn: f32buf(tm * hcd)?,
            lo: f32buf(tm * lo_cols)?,
            gate: f32buf(tm * hcd)?,
            mixed: f32buf(tm * d)?,
            y: f32buf(tm * d)?,
            gin: f32buf(tm * (arch.gdn_conv_dim() + arch.gdn_value_dim()))?,
            ba: f32buf(tm * 2 * arch.linear_v_heads)?,
            conv_out: f32buf(tm * arch.gdn_conv_dim())?,
            g: f32buf(tm * arch.linear_v_heads)?,
            beta: f32buf(tm * arch.linear_v_heads)?,
            core: f32buf(tm * arch.gdn_value_dim())?,
            qg: f32buf(tm * arch.q_proj_dim())?,
            kvb: f32buf(tm * 2 * arch.kv_dim())?,
            idx: f32buf(tm * arch.indexer_qk_dim())?,
            attn: f32buf(tm * arch.attn_out_dim())?,
            sel: f32buf(tm * top_pools)?,
            nsel: f32buf(tm)?,
            scores: f32buf(tm.min(ffi::ZF_QSA_SCORE_TILE) * max_pools)?,
            rlog: f32buf(tm * arch.num_experts)?,
            tidx: f32buf(tm * k)?,
            tw: f32buf(tm * k)?,
            act: f32buf(tm * k * arch.moe_intermediate)?,
            pairs: f32buf(tm * k * d)?,
            sgu: f32buf(tm * 2 * is)?,
            shact: f32buf(tm * is)?,
            sh: f32buf(tm * d)?,
            sg: f32buf(tm)?,
            ple_host: PinnedBuffer::new((tm * ple_dim).max(1))?,
            ple_upload_done: Event::new()?,
            ple_pending: false,
            ple_emb: f32buf(tm * ple_dim)?,
            pkey: f32buf(if ple_dim > 0 { tm * hcd } else { 0 })?,
            pval: f32buf(if ple_dim > 0 { tm * d } else { 0 })?,
            gated: f32buf(if ple_dim > 0 { tm * hcd } else { 0 })?,
            normed: f32buf(if ple_dim > 0 { tm * hcd } else { 0 })?,
            hmean: f32buf(tm * d)?,
            hlayer_in: f32buf(tm * d)?,
            u_state: f32buf(tm * d)?,
            u_tmp: f32buf(tm * d)?,
            u_init,
            u_norm: f32buf(tm * d)?,
            u_mlp: f32buf(tm * d)?,
            tok_u: f32buf(tm)?,
            tok_u_tmp: f32buf(tm)?,
            pf_g: f32buf(tm * is)?,
            pf_up: f32buf(tm * is)?,
            pf_ug: f32buf(tm * is)?,
            pf_uup: f32buf(tm * is)?,
            pf_uact: f32buf(tm * is)?,
            ctx: f32buf(tm * d)?,
            proj: f32buf(tm * d)?,
            slot_ctx: f32buf(bm * m * d)?,
            slot_vecs: f32buf(bm * m * d)?,
            cram_e: f32buf(bm)?,
            e_cur: f32buf(bm)?,
            e_prev: f32buf(bm)?,
            p_cont: f32buf(bm)?,
            halt_host: PinnedBuffer::new(bm)?,
            grad: f32buf(bm * d)?,
            eh_scratch: f32buf(bm * (4 * d + h1 + h2))?,
            hist,
            hist_ptrs,
            head_in: f32buf(rm.max(bm) * hcd)?,
            logits: f32buf(rm * arch.vocab_size)?,
            mtp_h: f32buf(mtp_rows * hcd)?,
            mtp_res: f32buf(mtp_rows * hcd)?,
            mtp_e: f32buf(mtp_rows * d)?,
            mtp_fe: f32buf(mtp_rows * d)?,
            mtp_hn: f32buf(mtp_rows * hcd)?,
            draft_logits: f32buf(if has_mtp { bm * arch.vocab_size } else { 0 })?,
            idx_tail_tmp: DeviceBuffer::alloc((bm * (arch.indexer_compress_ratio - 1) * arch.indexer_head_dim * 4).max(4))?,
            sealkv_sink_tmp: DeviceBuffer::alloc(
                if cfg.kv_dtype.is_sealkv() { bm * 2 * ZF_KV_BLOCK * arch.num_kv_heads * arch.head_dim * 2 } else { 4 },
            )?,
            sealkv_tail_tmp: DeviceBuffer::alloc(
                if cfg.kv_dtype.is_sealkv() { bm * 2 * ZF_KV_BLOCK * arch.num_kv_heads * arch.head_dim * 2 } else { 4 },
            )?,
        })
    }

    pub fn weights_bytes(&self) -> usize {
        self.w.bytes
    }
    pub fn kv_bytes(&self) -> usize {
        self.kv_bytes
    }
    pub fn slot_state_bytes(&self) -> usize {
        self.slot_state_bytes
    }

    // ------------------------------------------------------------------------------------
    // Metadata
    // ------------------------------------------------------------------------------------

    fn upload_block_tables(&mut self) -> Result<()> {
        if !self.block_tables_dirty.iter().any(Option::is_some) {
            return Ok(());
        }
        if self.block_tables_pending {
            self.block_tables_done.synchronize()?;
            self.block_tables_pending = false;
        }
        for range in self.block_tables_dirty.iter_mut().flatten() {
            self.block_tables_stage.as_mut_slice()[range.clone()].copy_from_slice(&self.block_tables_host[range.clone()]);
            unsafe {
                self.stream.h2d(
                    self.block_tables.at::<i32>(range.start).cast(),
                    self.block_tables_stage.as_ptr().add(range.start).cast(),
                    range.len() * 4,
                )?;
            }
        }
        self.block_tables_done.record(&self.stream)?;
        self.block_tables_pending = true;
        self.block_tables_dirty.fill(None);
        Ok(())
    }

    /// Fill `meta` for `seqs` (each with its tokens, start position and whether all its rows need logits).
    fn fill_meta<'a>(&mut self, mtp: bool, seqs: impl Iterator<Item = SeqSpec<'a>> + Clone) -> Result<Fwd> {
        let t: usize = seqs.clone().map(|s| s.1.len()).sum();
        let b = seqs.clone().count();
        let rows: usize = seqs.clone().map(|s| if s.3 { s.1.len() } else { 1 }).sum();
        ensure!(t > 0, "empty forward");
        ensure!(t <= self.cfg.max_tokens, "forward of {t} tokens exceeds max_tokens {}", self.cfg.max_tokens);
        ensure!(b <= self.cfg.max_seqs, "forward of {b} sequences exceeds max_seqs");
        ensure!(rows <= self.cfg.max_logit_rows, "forward requests {rows} logits rows > max_logit_rows {}", self.cfg.max_logit_rows);
        self.upload_block_tables()?;
        let meta = if mtp { &mut self.mtp_meta } else { &mut self.meta };
        meta.prepare()?;
        // Tight packing depends only on the active shape (part of the graph key).
        // Avoid uploading the unused max_tokens tail for single-token decode.
        let (o_tok, o_seq, o_slot, o_pos, o_map, o_cu) = (0, t, 2 * t, 3 * t, 4 * t, 5 * t);
        let o_ids = o_cu + b + 1;
        let o_rows = o_ids + b;
        let o_src = o_rows + rows;
        let h = meta.host.as_mut_slice();
        let mut ti = 0;
        let mut ri = 0;
        let mut max_len = 0;
        let mut max_pos = 0;
        h[o_cu] = 0;
        for (bi, (slot, toks, start, all, src)) in seqs.enumerate() {
            ensure!(slot < self.cfg.max_seqs, "slot {slot} out of range");
            ensure!(!toks.is_empty(), "empty sequence in forward");
            h[o_ids + bi] = slot as i32;
            max_len = max_len.max(toks.len());
            for (j, &tok) in toks.iter().enumerate() {
                ensure!((tok as usize) < self.arch.vocab_size, "token id {tok} outside the {}-token vocabulary", self.arch.vocab_size);
                let pos = start + j;
                let blk = pos / ZF_KV_BLOCK;
                ensure!(blk < self.max_blocks, "position {pos} exceeds max_seq_len");
                let phys = if mtp {
                    (slot * self.mtp_window_blocks + (blk % self.mtp_window_blocks)) as i32
                } else {
                    let p = self.block_tables_host[slot * self.max_blocks + blk];
                    ensure!(p >= 0 && (p as usize) < self.n_blocks, "slot {slot} has no KV block for position {pos}");
                    p
                };
                h[o_tok + ti] = tok as i32;
                h[o_seq + ti] = bi as i32;
                h[o_slot + ti] = slot as i32;
                h[o_pos + ti] = pos as i32;
                h[o_map + ti] = phys * ZF_KV_BLOCK as i32 + (pos % ZF_KV_BLOCK) as i32;
                if let Some(src) = src {
                    h[o_src + ti] = (src + j) as i32;
                }
                if all || j + 1 == toks.len() {
                    h[o_rows + ri] = ti as i32;
                    ri += 1;
                }
                max_pos = max_pos.max(start + j);
                ti += 1;
            }
            h[o_cu + bi + 1] = ti as i32;
        }
        meta.upload(&self.stream, o_src + if mtp { t } else { 0 })?;
        let use_select = if mtp {
            let blk_end = max_pos / ZF_KV_BLOCK + 1;
            let min_pos = if blk_end > self.mtp_window_blocks { (blk_end - self.mtp_window_blocks) * ZF_KV_BLOCK } else { 0 };
            let visible = (max_pos + 1) / self.arch.indexer_compress_ratio - min_pos / self.arch.indexer_compress_ratio;
            visible > self.arch.qsa_top_pools()
        } else {
            (max_pos + 1) / self.arch.indexer_compress_ratio > self.arch.qsa_top_pools()
        };
        Ok(Fwd {
            t,
            b,
            rows,
            max_len,
            tokens: meta.d(o_tok),
            token_seq: meta.d(o_seq),
            token_slot: meta.d(o_slot),
            positions: meta.d(o_pos),
            slot_mapping: meta.d(o_map),
            cu: meta.d(o_cu),
            slot_ids: meta.d(o_ids),
            logit_rows: meta.d(o_rows),
            src_rows: if mtp { meta.d(o_src) } else { ptr::null() },
            use_select,
            save_spec_prefixes: false,
        })
    }

    fn upload_ple(&mut self, seqs: &[StepSeq<'_>], t: usize) -> Result<()> {
        let Some(g) = &self.ple else { return Ok(()) };
        if self.s.ple_pending {
            self.s.ple_upload_done.synchronize()?;
            self.s.ple_pending = false;
        }
        let e = g.embed_dim();
        let host = self.s.ple_host.as_mut_slice();
        let mut off = 0;
        for s in seqs {
            let n = s.tokens.len() * e;
            g.hasher.rows_for_seq(s.prev, s.tokens, &mut self.ple_rows);
            g.table.gather(&self.ple_rows, &mut host[off..off + n])?;
            off += n;
        }
        debug_assert_eq!(off, t * e);
        unsafe { self.stream.h2d(self.s.ple_emb.ptr(), self.s.ple_host.as_ptr().cast(), t * e * 4)? };
        self.s.ple_upload_done.record(&self.stream)?;
        self.s.ple_pending = true;
        Ok(())
    }

    // ------------------------------------------------------------------------------------
    // Sub-layers (enqueue only; no host synchronisation unless stated)
    // ------------------------------------------------------------------------------------

    fn linear(&self, x: *const f32, ldx: usize, w: &DeviceLinear, y: *mut f32, ldy: usize, m: usize) -> Result<()> {
        k!(zf_linear(x, ldx as i32, w.zf(), y, ldy as i32, m as i32, 0, self.stream.raw()));
        Ok(())
    }

    /// Dense FP32 GEMM through cuBLAS (loop-module projections).
    fn gemm_f32(&self, x: *const f32, w: &DeviceLinear, y: *mut f32, m: usize) -> Result<()> {
        let zw = w.zf();
        self.blas.gemm_f32_nt(m, w.n, w.k, x, w.k, zw.data.cast(), w.k, y, w.n, 0.0)
    }

    /// GatedResidual pre-mix of `res [t, hc, D]` into `s.mixed`; leaves `s.xn`, `s.lo` (low-rank + inject) and `s.gate`.
    fn hc_pre(&self, res: *const f32, hw: &HcWeights, t: usize) -> Result<()> {
        let a = &self.arch;
        let (d, hc, hcd) = (a.hidden_size, a.hc_count, a.hc_dim());
        let st = self.stream.raw();
        let s = &self.s;
        k!(zf_rmsnorm(res, d as i32, hw.norm.ptr(), hc as i32, 1.0, (t * hc) as i32, d as i32, a.rms_eps, s.xn.as_ptr(), d as i32, st));
        self.linear(s.xn.as_ptr(), hcd, &hw.down, s.lo.as_ptr(), hw.down.n, t)?;
        k!(zf_hc_lo_silu(s.lo.as_ptr(), hw.down.n as i32, t as i32, a.hc_low_rank as i32, 1.0 / hc as f32, st));
        self.linear(s.lo.as_ptr(), hw.down.n, &hw.up, s.gate.as_ptr(), hcd, t)?;
        k!(zf_hc_mix(s.xn.as_ptr(), s.gate.as_ptr(), t as i32, hc as i32, d as i32, s.mixed.as_ptr(), st));
        Ok(())
    }

    /// `res += y * chan_gate * 2 sigmoid(inject / hc)` using the inject columns left by `hc_pre`.
    fn hc_post(&self, res: *mut f32, hw: &HcWeights, chan_gate: *const f32, t: usize) -> Result<()> {
        let a = &self.arch;
        let inject = self.s.lo.at::<f32>(a.hc_low_rank);
        k!(zf_hc_combine(
            res,
            self.s.y.as_ptr(),
            a.hidden_size as i32,
            inject,
            hw.down.n as i32,
            1.0 / a.hc_count as f32,
            chan_gate,
            t as i32,
            a.hc_count as i32,
            a.hidden_size as i32,
            self.stream.raw()
        ));
        Ok(())
    }

    fn ple_block(&self, lw: &LayerWeights, res: *mut f32, f: &Fwd) -> Result<()> {
        let (Some(pw), Some(geom), Some(state)) = (&lw.ple, &self.arch.ple, &self.ple_conv) else { return Ok(()) };
        let a = &self.arch;
        let (d, hc, hcd, t) = (a.hidden_size, a.hc_count, a.hc_dim(), f.t);
        let s = &self.s;
        let e = geom.embed_dim();
        self.linear(s.ple_emb.as_ptr(), e, &pw.key_proj, s.pkey.as_ptr(), hcd, t)?;
        self.linear(s.ple_emb.as_ptr(), e, &pw.value_proj, s.pval.as_ptr(), d, t)?;
        k!(zf_ple_gate(
            res,
            s.pkey.as_ptr(),
            s.pval.as_ptr(),
            pw.norm_key.ptr(),
            pw.norm_query.ptr(),
            pw.norm_conv.ptr(),
            t as i32,
            hc as i32,
            d as i32,
            a.rms_eps,
            s.gated.as_ptr(),
            s.normed.as_ptr(),
            self.stream.raw()
        ));
        if f.save_spec_prefixes {
            k!(zf_conv_save_prefixes(
                s.normed.as_ptr(), hcd as i32, state.pool.as_ptr(), f.slot_ids, f.cu,
                f.b as i32, hcd as i32, geom.conv_history() as i32,
                state.prefix_ptr(true), SPEC_DRAFT as i32, self.stream.raw()
            ));
        }
        k!(zf_ple_conv_residual(
            res,
            s.gated.as_ptr(),
            s.normed.as_ptr(),
            pw.conv1d.ptr(),
            geom.conv_kernel as i32,
            geom.dilation() as i32,
            state.pool.as_ptr(),
            f.slot_ids,
            f.cu,
            f.b as i32,
            hcd as i32,
            self.stream.raw()
        ));
        Ok(())
    }

    fn gdn_block(&self, gw: &super::weights::GdnWeights, cache_layer: usize, f: &Fwd, preview: bool) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, t) = (a.hidden_size, f.t);
        let conv = a.gdn_conv_dim();
        let nqz = conv + a.gdn_value_dim();
        let (hk, hv, dk, dv) = (a.linear_k_heads as i32, a.linear_v_heads as i32, a.linear_k_dim as i32, a.linear_v_dim as i32);
        self.linear(s.mixed.as_ptr(), d, &gw.in_qkvz, s.gin.as_ptr(), nqz, t)?;
        self.linear(s.mixed.as_ptr(), d, &gw.in_ba, s.ba.as_ptr(), 2 * a.linear_v_heads, t)?;
        let state = if preview { &self.workspace.as_ref().unwrap().conv } else { &self.gdn_conv[cache_layer] };
        if f.save_spec_prefixes {
            k!(zf_conv_save_prefixes(
                s.gin.as_ptr(), nqz as i32, state.pool.as_ptr(), f.slot_ids, f.cu,
                f.b as i32, conv as i32, (a.conv_kernel - 1) as i32,
                state.prefix_ptr(true), SPEC_DRAFT as i32, st
            ));
        }
        k!(zf_gdn_conv1d_silu(
            s.gin.as_ptr(),
            nqz as i32,
            gw.conv1d.ptr(),
            a.conv_kernel as i32,
            state.pool.as_ptr(),
            f.slot_ids,
            f.cu,
            f.b as i32,
            conv as i32,
            s.conv_out.as_ptr(),
            st
        ));
        k!(zf_gdn_prep(
            s.conv_out.as_ptr(),
            t as i32,
            hk,
            hv,
            dk,
            dv,
            s.ba.as_ptr(),
            2 * hv,
            gw.a_log.ptr(),
            gw.dt_bias.ptr(),
            s.g.as_ptr(),
            s.beta.as_ptr(),
            st
        ));
        let ssm_region = if preview { &self.workspace.as_ref().unwrap().ssm } else { &self.gdn_ssm[cache_layer] };
        let ssm = ssm_region.pool.as_ptr::<f32>();
        if f.max_len >= 64 && dk == 128 && dv == 128 {
            k!(zf_gdn_chunk_prefill(
                s.conv_out.as_ptr(),
                s.g.as_ptr(),
                s.beta.as_ptr(),
                ssm,
                f.slot_ids,
                f.cu,
                f.b as i32,
                hk,
                hv,
                dk,
                dv,
                s.core.as_ptr(),
                st
            ));
        } else {
            k!(zf_gdn_recurrent(
                s.conv_out.as_ptr(),
                s.g.as_ptr(),
                s.beta.as_ptr(),
                ssm,
                f.slot_ids,
                f.cu,
                f.b as i32,
                hk,
                hv,
                dk,
                dv,
                s.core.as_ptr(),
                ssm_region.prefix_ptr(f.save_spec_prefixes),
                SPEC_DRAFT as i32,
                st
            ));
        }
        k!(zf_gdn_gated_rmsnorm(s.core.as_ptr(), s.gin.at::<f32>(conv), nqz as i32, gw.norm.ptr(), t as i32, hv, dv, a.rms_eps, st));
        self.linear(s.core.as_ptr(), a.gdn_value_dim(), &gw.out_proj, s.y.as_ptr(), d, t)
    }

    fn attn_block(&self, aw: &AttnWeights, kv_layer: usize, f: &Fwd, round_mode: KvRoundMode) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, t, hd) = (a.hidden_size, f.t, a.head_dim);
        let (hq, hkv) = (a.num_q_heads, a.num_kv_heads);
        let (n_idx, idim) = (a.indexer_heads, a.indexer_head_dim);
        let (rot, theta, eps) = (a.rotary_dim as i32, a.rope_theta, a.rms_eps);
        let qld = a.q_proj_dim();
        let kvld = 2 * a.kv_dim();
        let ild = a.indexer_qk_dim();
        let cache = &self.kv[kv_layer];
        let is_mtp = Some(kv_layer) == self.slots.mtp_kv_layer();
        let workspace = matches!(round_mode, KvRoundMode::WorkspacePreview).then(|| self.workspace.as_ref().unwrap());
        let round_mode = if workspace.is_some() { KvRoundMode::Commit } else { round_mode };
        let block_tables = if let Some(ws) = workspace { ws.block_tables.as_ptr() }
            else if is_mtp { self.mtp_block_tables.as_ptr() } else { self.block_tables.as_ptr() };
        let max_blocks = if is_mtp { self.mtp_window_blocks } else { self.max_blocks };
        let window_blocks = if is_mtp { self.mtp_window_blocks } else { 0 };
        let save_prefixes = !is_mtp && f.save_spec_prefixes;

        self.linear(s.mixed.as_ptr(), d, &aw.q_proj, s.qg.as_ptr(), qld, t)?;
        self.linear(s.mixed.as_ptr(), d, &aw.kv_proj, s.kvb.as_ptr(), kvld, t)?;
        self.linear(s.mixed.as_ptr(), d, &aw.idx_qk, s.idx.as_ptr(), ild, t)?;
        k!(zf_head_rmsnorm_rope(
            s.qg.as_ptr(),
            qld as i32,
            t as i32,
            hq as i32,
            2 * hd as i32,
            hd as i32,
            aw.q_norm.ptr(),
            1.0,
            eps,
            1,
            f.positions,
            rot,
            theta,
            st
        ));
        k!(zf_head_rmsnorm_rope(
            s.kvb.as_ptr(),
            kvld as i32,
            t as i32,
            hkv as i32,
            hd as i32,
            hd as i32,
            aw.k_norm.ptr(),
            1.0,
            eps,
            1,
            f.positions,
            rot,
            theta,
            st
        ));
        let (sealkv_sink_attn, sealkv_tail_attn): (*const c_void, *const c_void) = if self.cfg.kv_dtype.is_sealkv() {
            let sink = workspace.map_or(&self.sealkv_sink[kv_layer], |ws| ws.sink.as_ref().unwrap());
            let tail = workspace.map_or(&self.sealkv_tail[kv_layer], |ws| ws.tail.as_ref().unwrap());
            if matches!(round_mode, KvRoundMode::EarlyExitFirst) {
                unsafe {
                    self.stream.d2d(s.sealkv_sink_tmp.ptr(), sink.pool.ptr(), sink.pool.bytes())?;
                    self.stream.d2d(s.sealkv_tail_tmp.ptr(), tail.pool.ptr(), tail.pool.bytes())?;
                }
            }
            if f.max_len > 1 && matches!(round_mode, KvRoundMode::Commit) {
                unsafe { self.stream.d2d(s.sealkv_tail_tmp.ptr(), tail.pool.ptr(), tail.pool.bytes())? };
            }
            let (sink_r, sink_w, tail_r, tail_w, tail_pref) = match round_mode {
                KvRoundMode::Commit => (
                    sink.pool.ptr() as *const c_void,
                    sink.pool.ptr(),
                    if f.max_len > 1 { s.sealkv_tail_tmp.ptr() } else { tail.pool.ptr() } as *const c_void,
                    tail.pool.ptr(),
                    tail.prefix_ptr(save_prefixes).cast::<c_void>(),
                ),
                KvRoundMode::Preview => (
                    sink.pool.ptr() as *const c_void,
                    s.sealkv_sink_tmp.ptr(),
                    tail.pool.ptr() as *const c_void,
                    s.sealkv_tail_tmp.ptr(),
                    ptr::null_mut(),
                ),
                KvRoundMode::EarlyExitFirst | KvRoundMode::EarlyExitNext => (
                    s.sealkv_sink_tmp.ptr() as *const c_void,
                    sink.pool.ptr(),
                    s.sealkv_tail_tmp.ptr() as *const c_void,
                    tail.pool.ptr(),
                    ptr::null_mut(),
                ),
                KvRoundMode::WorkspacePreview => unreachable!(),
            };
            k!(zf_kv_append_sealkv(
                s.kvb.as_ptr(),
                kvld as i32,
                s.kvb.at::<f32>(a.kv_dim()),
                kvld as i32,
                f.token_seq,
                f.token_slot,
                f.positions,
                f.cu,
                f.slot_ids,
                block_tables,
                max_blocks as i32,
                window_blocks as i32,
                f.b as i32,
                t as i32,
                hkv as i32,
                hd as i32,
                self.cfg.kv_dtype.code(),
                cache.k.ptr(),
                cache.v.ptr(),
                sink_r,
                sink_w,
                tail_r,
                tail_w,
                tail_pref,
                SPEC_DRAFT as i32,
                st
            ));
            (sink_w as *const c_void, if f.max_len > 1 { tail_r } else { tail_w as *const c_void })
        } else {
            k!(zf_kv_append(
                s.kvb.as_ptr(),
                kvld as i32,
                s.kvb.at::<f32>(a.kv_dim()),
                kvld as i32,
                workspace.map_or(f.slot_mapping, |ws| ws.slot_mapping.as_ptr()),
                t as i32,
                hkv as i32,
                hd as i32,
                self.cfg.kv_dtype.code(),
                cache.k.ptr(),
                cache.v.ptr(),
                st
            ));
            (ptr::null(), ptr::null())
        };
        k!(zf_head_rmsnorm_rope(
            s.idx.as_ptr(),
            ild as i32,
            t as i32,
            n_idx as i32,
            idim as i32,
            idim as i32,
            aw.idx_q_norm.ptr(),
            1.0,
            eps,
            1,
            f.positions,
            rot,
            theta,
            st
        ));
        let idx_tail = workspace.map_or(&self.idx_tail[kv_layer], |ws| &ws.index_tail);
        if matches!(round_mode, KvRoundMode::EarlyExitFirst) {
            unsafe { self.stream.d2d(s.idx_tail_tmp.ptr(), idx_tail.pool.ptr(), idx_tail.pool.bytes())? };
        }
        let (idx_r, idx_w, idx_pref, update_tail) = match round_mode {
            KvRoundMode::Commit => (
                idx_tail.pool.as_ptr::<f32>() as *const f32,
                idx_tail.pool.as_ptr::<f32>(),
                idx_tail.prefix_ptr(save_prefixes),
                1,
            ),
            KvRoundMode::Preview => (idx_tail.pool.as_ptr::<f32>() as *const f32, ptr::null_mut(), ptr::null_mut(), 0),
            KvRoundMode::EarlyExitFirst | KvRoundMode::EarlyExitNext => (
                s.idx_tail_tmp.as_ptr::<f32>() as *const f32,
                idx_tail.pool.as_ptr::<f32>(),
                ptr::null_mut(),
                1,
            ),
            KvRoundMode::WorkspacePreview => unreachable!(),
        };
        k!(zf_qsa_index_append(
            s.idx.at::<f32>(n_idx * idim),
            ild as i32,
            f.token_seq,
            f.token_slot,
            f.positions,
            f.cu,
            f.slot_ids,
            block_tables,
            max_blocks as i32,
            window_blocks as i32,
            f.b as i32,
            t as i32,
            idim as i32,
            a.indexer_compress_ratio as i32,
            aw.idx_k_norm.ptr(),
            1.0,
            eps,
            rot,
            theta,
            idx_r,
            idx_w,
            idx_pref,
            SPEC_DRAFT as i32,
            update_tail,
            cache.idx_pool.ptr(),
            st
        ));
        let top_pools = a.qsa_top_pools();
        let (sel, nsel): (*const i32, *const i32) = if f.use_select {
            let max_pools = if is_mtp {
                self.mtp_window.div_ceil(a.indexer_compress_ratio)
            } else {
                self.cfg.max_seq_len.div_ceil(a.indexer_compress_ratio)
            };
            k!(zf_qsa_select(
                s.idx.as_ptr(),
                ild as i32,
                n_idx as i32,
                idim as i32,
                cache.idx_pool.ptr(),
                block_tables,
                max_blocks as i32,
                window_blocks as i32,
                f.token_slot,
                f.positions,
                t as i32,
                a.indexer_compress_ratio as i32,
                top_pools as i32,
                s.scores.as_ptr(),
                max_pools as i32,
                s.sel.as_ptr(),
                s.nsel.as_ptr(),
                st
            ));
            (s.sel.as_ptr(), s.nsel.as_ptr())
        } else {
            (ptr::null(), ptr::null())
        };
        k!(zf_attn_paged(
            s.qg.as_ptr(),
            qld as i32,
            2 * hd as i32,
            s.qg.at::<f32>(hd),
            qld as i32,
            2 * hd as i32,
            cache.k.ptr(),
            cache.v.ptr(),
            self.cfg.kv_dtype.code(),
            block_tables,
            max_blocks as i32,
            window_blocks as i32,
            f.token_seq,
            f.token_slot,
            f.cu,
            f.positions,
            sel,
            nsel,
            top_pools as i32,
            a.indexer_compress_ratio as i32,
            t as i32,
            hq as i32,
            hkv as i32,
            hd as i32,
            1.0 / (hd as f32).sqrt(),
            sealkv_sink_attn,
            sealkv_tail_attn,
            s.kvb.as_ptr(),
            s.kvb.at::<f32>(a.kv_dim()),
            kvld as i32,
            s.attn.as_ptr(),
            a.attn_out_dim() as i32,
            st
        ));
        self.linear(s.attn.as_ptr(), a.attn_out_dim(), &aw.o_proj, s.y.as_ptr(), d, t)
    }
    fn moe_block(&self, mw: &MoeWeights, t: usize) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, e, k, is) = (a.hidden_size, a.num_experts, a.experts_per_tok, a.shared_intermediate);
        self.linear(s.mixed.as_ptr(), d, &mw.router, s.rlog.as_ptr(), e, t)?;
        k!(zf_moe_router_topk(s.rlog.as_ptr(), e as i32, t as i32, e as i32, k as i32, s.tidx.as_ptr(), s.tw.as_ptr(), st));
        k!(zf_moe_gate_up_swiglu(
            s.mixed.as_ptr(),
            d as i32,
            t as i32,
            s.tidx.as_ptr(),
            k as i32,
            mw.gate_up.zf_experts(),
            s.act.as_ptr(),
            st
        ));
        k!(zf_moe_down(s.act.as_ptr(), t as i32, s.tidx.as_ptr(), k as i32, mw.down.zf_experts(), s.pairs.as_ptr(), st));
        self.linear(s.mixed.as_ptr(), d, &mw.shared_gate_up, s.sgu.as_ptr(), 2 * is, t)?;
        k!(zf_silu_mul(
            s.sgu.as_ptr(),
            2 * is as i32,
            s.sgu.at::<f32>(is),
            2 * is as i32,
            t as i32,
            is as i32,
            s.shact.as_ptr(),
            is as i32,
            st
        ));
        self.linear(s.shact.as_ptr(), is, &mw.shared_down, s.sh.as_ptr(), d, t)?;
        self.linear(s.mixed.as_ptr(), d, &mw.shared_gate, s.sg.as_ptr(), 1, t)?;
        k!(zf_moe_combine(
            s.pairs.as_ptr(),
            s.tw.as_ptr(),
            t as i32,
            k as i32,
            d as i32,
            s.sh.as_ptr(),
            d as i32,
            s.sg.as_ptr(),
            1,
            s.y.as_ptr(),
            d as i32,
            st
        ));
        Ok(())
    }

    /// One decoder layer (mixer + MoE, each through its GatedResidual) on `res`.
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        lw: &LayerWeights,
        res: *mut f32,
        f: &Fwd,
        gdn_cache: Option<usize>,
        kv_layer: Option<usize>,
        kv_round_mode: KvRoundMode,
        gates: (*const f32, *const f32),
    ) -> Result<()> {
        self.hc_pre(res, &lw.attn_hc, f.t)?;
        match &lw.mixer {
            Mixer::Gdn(gw) => self.gdn_block(gw, gdn_cache.context("GDN layer without a recurrent cache slot")?, f, matches!(kv_round_mode, KvRoundMode::WorkspacePreview))?,
            Mixer::Attn(aw) => self.attn_block(aw, kv_layer.context("attention layer without a KV slot")?, f, kv_round_mode)?,
        }
        self.hc_post(res, &lw.attn_hc, gates.0, f.t)?;
        self.hc_pre(res, &lw.mlp_hc, f.t)?;
        self.moe_block(&lw.moe, f.t)?;
        self.hc_post(res, &lw.mlp_hc, gates.1, f.t)
    }
    fn stream_mean(&self, res: *const f32, out: *mut f32, t: usize) -> Result<()> {
        let a = &self.arch;
        k!(zf_hc_stream_mean(res, t as i32, a.hc_count as i32, a.hidden_size as i32, out, self.stream.raw()));
        Ok(())
    }

    /// ProbFormer propagation through the probe layer: `u_out, tok_u` from `(h_pre, h_post, u_in)`.
    fn probformer(
        &self,
        h_pre: *const f32,
        h_post: *const f32,
        u_in: *const f32,
        u_out: *mut f32,
        tok_u: *mut f32,
        t: usize,
    ) -> Result<()> {
        let lw = self.w.loop_w.as_ref().expect("probformer without loop weights");
        let p = &lw.probe;
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, is) = (a.hidden_size, a.shared_intermediate);
        k!(zf_probformer_rmsnorm_var(h_post, u_in, p.norm_w.ptr(), 1.0, t as i32, d as i32, a.rms_eps, s.u_norm.as_ptr(), st));
        self.gemm_f32(h_post, &p.gate, s.pf_g.as_ptr(), t)?;
        self.gemm_f32(h_post, &p.up, s.pf_up.as_ptr(), t)?;
        self.gemm_f32(s.u_norm.as_ptr(), &p.gate_sq, s.pf_ug.as_ptr(), t)?;
        self.gemm_f32(s.u_norm.as_ptr(), &p.up_sq, s.pf_uup.as_ptr(), t)?;
        k!(zf_probformer_swiglu_var(
            s.pf_g.as_ptr(),
            s.pf_ug.as_ptr(),
            s.pf_up.as_ptr(),
            s.pf_uup.as_ptr(),
            (t * is) as i64,
            s.pf_uact.as_ptr(),
            st
        ));
        self.gemm_f32(s.pf_uact.as_ptr(), &p.down_sq, s.u_mlp.as_ptr(), t)?;
        k!(zf_probformer_update(u_in, s.u_mlp.as_ptr(), h_pre, h_post, t as i32, d as i32, 0.25, u_out, tok_u, st));
        Ok(())
    }

    fn energy(&self, h: *const f32, out: *mut f32, grad: *mut f32, f: &Fwd) -> Result<()> {
        let e = &self.w.loop_w.as_ref().expect("energy head without loop weights").energy;
        k!(zf_energy_head(
            h,
            f.cu,
            f.b as i32,
            self.arch.hidden_size as i32,
            e.pq_w.ptr(),
            e.pq_b,
            e.ln_w.ptr(),
            e.ln_b.ptr(),
            e.fc1_w.ptr(),
            e.fc1_b.ptr(),
            e.h1 as i32,
            e.fc2_w.ptr(),
            e.fc2_b.ptr(),
            e.h2 as i32,
            e.fc3_w.ptr(),
            e.fc3_b,
            out,
            grad,
            self.s.eh_scratch.as_ptr(),
            self.stream.raw()
        ));
        Ok(())
    }

    /// CRAM checkpoint: ProbFormer update (h_layer_in -> current), Hopfield-Tank descent, readout broadcast
    /// into every stream, then the optional EBR 1-step latent refinement.
    fn cram(&self, res: *mut f32, h_pre: *const f32, f: &Fwd) -> Result<()> {
        let lp = self.loop_cfg.as_ref().expect("cram without loop config");
        let lw = self.w.loop_w.as_ref().expect("cram without loop weights");
        let cw = &lw.cram;
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, hc, t) = (a.hidden_size, a.hc_count, f.t);
        self.stream_mean(res, s.hmean.as_ptr(), t)?;
        let tok_u: *const f32 = if lp.probformer {
            self.probformer(h_pre, s.hmean.as_ptr(), s.u_state.as_ptr(), s.u_state.as_ptr(), s.tok_u.as_ptr(), t)?;
            s.tok_u.as_ptr()
        } else {
            ptr::null()
        };
        k!(zf_cram_slot_attn(s.hmean.as_ptr(), tok_u, cw.slot_q.ptr(), f.cu, f.b as i32, cw.m as i32, d as i32, s.slot_ctx.as_ptr(), st));
        k!(zf_cram_descent(
            s.slot_ctx.as_ptr(),
            cw.obs_w.ptr(),
            cw.obs_b.ptr(),
            cw.bias.ptr(),
            cw.k_eff.ptr(),
            cw.proto.ptr(),
            f.b as i32,
            cw.m as i32,
            cw.c as i32,
            d as i32,
            lp.cram_steps as i32,
            lp.cram_step_size,
            s.slot_vecs.as_ptr(),
            s.cram_e.as_ptr(),
            st
        ));
        k!(zf_cram_readout(s.hmean.as_ptr(), s.slot_vecs.as_ptr(), f.token_seq, t as i32, cw.m as i32, d as i32, s.ctx.as_ptr(), st));
        self.gemm_f32(s.ctx.as_ptr(), &cw.out_proj, s.proj.as_ptr(), t)?;
        k!(zf_cram_finalize(
            res,
            s.proj.as_ptr(),
            cw.out_norm_w.ptr(),
            cw.out_norm_b.ptr(),
            tok_u,
            f.cu,
            f.b as i32,
            hc as i32,
            d as i32,
            cw.residual_scale,
            st
        ));
        if lp.ebr_refine_eta > 0.0 {
            self.stream_mean(res, s.hmean.as_ptr(), t)?;
            self.energy(s.hmean.as_ptr(), s.e_cur.as_ptr(), s.grad.as_ptr(), f)?;
            k!(zf_latent_refine(res, s.grad.as_ptr(), f.cu, f.b as i32, hc as i32, d as i32, lp.ebr_refine_eta, st));
        }
        Ok(())
    }

    /// Halting probability for the next round of core layer `loc`; reads `s.hlayer_in` and `s.e_prev`.
    fn halt_p(&self, res: *const f32, loc: usize, round: usize, f: &Fwd) -> Result<()> {
        let lw = self.w.loop_w.as_ref().expect("halting without loop weights");
        let hw = lw.halt.as_ref().context("halt_mode requested but the bundle has no halt_router")?;
        let s = &self.s;
        let t = f.t;
        let d = self.arch.hidden_size;
        self.stream_mean(res, s.hmean.as_ptr(), t)?;
        self.energy(s.hmean.as_ptr(), s.e_cur.as_ptr(), ptr::null_mut(), f)?;
        let probformer = self.loop_cfg.as_ref().is_some_and(|l| l.probformer);
        let tok_u: *const f32 = if probformer {
            self.probformer(s.hlayer_in.as_ptr(), s.hmean.as_ptr(), s.u_state.as_ptr(), s.u_tmp.as_ptr(), s.tok_u_tmp.as_ptr(), t)?;
            s.tok_u_tmp.as_ptr()
        } else {
            ptr::null()
        };
        let r = (round - 1).min(hw.n_rounds - 1);
        k!(zf_halt_router(
            s.hmean.as_ptr(),
            tok_u,
            f.cu,
            f.b as i32,
            d as i32,
            hw.layer_emb.at(loc * hw.emb_dim),
            hw.round_emb.at(r * hw.emb_dim),
            hw.emb_dim as i32,
            s.e_cur.as_ptr(),
            s.e_prev.as_ptr(),
            hw.full_w.ptr(),
            hw.full_b,
            s.p_cont.as_ptr(),
            self.stream.raw()
        ));
        Ok(())
    }

    fn overrefusal(&self, res: *mut f32, layer: usize, t: usize) -> Result<()> {
        let Some(o) = &self.w.overrefusal else { return Ok(()) };
        let strength = o.strength[layer];
        if strength == 0.0 {
            return Ok(());
        }
        let a = &self.arch;
        k!(zf_orthogonalize(
            res,
            o.directions.at(layer * a.hidden_size),
            strength,
            t as i32,
            a.hc_count as i32,
            a.hidden_size as i32,
            self.stream.raw()
        ));
        Ok(())
    }

    fn copy_res(&self, dst: *mut f32, src: *const f32, t: usize) -> Result<()> {
        unsafe { self.stream.d2d(dst.cast(), src.cast(), t * self.arch.hc_dim() * 4) }
    }

    /// Block-loop depth mix of `depth` history states into `res`.
    fn depth_mix(&self, res: *mut f32, depth: usize, pass: Option<usize>, t: usize) -> Result<()> {
        let lw = self.w.loop_w.as_ref().expect("block loop without loop weights");
        let ar = lw.attn_res.as_ref().expect("block loop without loop_attn_res");
        let a = &self.arch;
        let hc = a.hc_count;
        let table = self.attn_res_bias.as_ref().expect("bias table");
        let (q, bias) = match pass {
            Some(p) => {
                let li = p.min(ar.max_loops - 1);
                (ar.loop_queries.at(li * hc * a.hidden_size), table.at::<f32>(attn_res_bias_offset(ar.max_loops, hc, Some(li), depth)))
            }
            None => (ar.coda_query.ptr(), table.at::<f32>(attn_res_bias_offset(ar.max_loops, hc, None, depth))),
        };
        k!(zf_loop_attn_res(
            self.s.hist_ptrs.as_ptr::<*const f32>(),
            depth as i32,
            q,
            bias,
            ar.norm_w.ptr(),
            ar.norm_b.ptr(),
            t as i32,
            hc as i32,
            a.hidden_size as i32,
            res,
            self.stream.raw()
        ));
        Ok(())
    }

    /// Enqueue the full trunk for the forward `f` (embedding -> layers -> head logits). Host
    /// synchronisation happens only for `HaltMode::EarlyExit` decisions.
    fn launch_trunk(&self, f: &Fwd, num_loops: usize, halt: HaltMode) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, hc, hcd, t) = (a.hidden_size, a.hc_count, a.hc_dim(), f.t);
        let res = s.res.as_ptr::<f32>();
        k!(zf_embed(self.w.embed.as_ptr(), f.tokens, t as i32, d as i32, hc as i32, res, st));

        let lp = self.loop_cfg.as_ref();
        let steps = &self.schedules[num_loops - 1];
        let r = lp.map_or(1, |l| num_loops.clamp(1, l.max_loops));
        let lw = self.w.loop_w.as_ref();
        let halting = matches!(halt, HaltMode::Soft | HaltMode::EarlyExit) && lp.is_some_and(|l| l.mode == LoopMode::UpLoop) && r > 1;
        let mut skip_layer: Option<usize> = None;
        let mut pass_hist = 0usize;

        for (si, step) in steps.iter().enumerate() {
            let LayerStep { layer, round, gate_index, cram_after } = *step;
            let lw_layer = &self.w.layers[layer];
            if skip_layer == Some(layer) {
                if cram_after {
                    self.cram(res, s.hlayer_in.as_ptr(), f)?;
                }
                continue;
            }
            let lpc = lp.filter(|l| l.is_core(layer));
            if let Some(l) = lpc {
                if layer == l.core_start && round == 0 {
                    if l.probformer {
                        unsafe { self.stream.d2d(s.u_state.ptr(), s.u_init.ptr(), t * d * 4)? };
                    }
                    if l.mode == LoopMode::Block {
                        self.copy_res(s.hist[0].as_ptr(), res, t)?;
                        pass_hist = 1;
                    }
                }
                match l.mode {
                    LoopMode::UpLoop if round == 0 => {
                        if l.is_cram_checkpoint(layer) || halting {
                            self.stream_mean(res, s.hlayer_in.as_ptr(), t)?;
                        }
                        if halting {
                            self.energy(s.hlayer_in.as_ptr(), s.e_prev.as_ptr(), ptr::null_mut(), f)?;
                        }
                    }
                    LoopMode::Block if layer == l.core_start => {
                        if round > 0 {
                            self.depth_mix(res, pass_hist, Some(round), t)?;
                        }
                        self.stream_mean(res, s.hlayer_in.as_ptr(), t)?;
                    }
                    _ => {}
                }
            }

            let halt_round = halting && round > 0 && lw.is_some_and(|w| w.halt.is_some());
            if halt_round {
                let loc = layer - lp.expect("core").core_start;
                self.halt_p(res, loc, round, f)?;
                if halt == HaltMode::EarlyExit {
                    let thr = lp.expect("core").halt_threshold;
                    unsafe { self.stream.d2h(s.halt_host.as_ptr().cast(), s.p_cont.ptr(), f.b * 4)? };
                    self.stream.synchronize()?;
                    if s.halt_host.as_slice()[..f.b].iter().all(|&x| x < thr) {
                        skip_layer = Some(layer);
                        if cram_after {
                            self.cram(res, s.hlayer_in.as_ptr(), f)?;
                        }
                        continue;
                    }
                }
                self.copy_res(s.res_prev.as_ptr(), res, t)?;
            }

            if round == 0 && a.is_ple_layer(layer) {
                self.ple_block(lw_layer, res, f)?;
            }
            let gates = match (gate_index, lw) {
                (Some(loc), Some(w)) => w.gates(loc, round, d),
                _ => (ptr::null(), ptr::null()),
            };
            let gdn_cache = match a.kind(layer) {
                LayerKind::Linear => self.slots.gdn_slot(layer, round),
                LayerKind::Full => None,
            };
            let kv_round_mode = if lpc.is_none() || r <= 1 {
                KvRoundMode::Commit
            } else if halt == HaltMode::EarlyExit && halting {
                if round == 0 { KvRoundMode::EarlyExitFirst } else { KvRoundMode::EarlyExitNext }
            } else if round + 1 == r {
                KvRoundMode::Commit
            } else {
                KvRoundMode::Preview
            };
            self.layer(lw_layer, res, f, gdn_cache, self.slots.kv_slot(layer), kv_round_mode, gates)?;

            if halt_round {
                let thr = lp.expect("core").halt_threshold;
                let hard = i32::from(halt == HaltMode::EarlyExit);
                k!(zf_halt_blend(res, s.res_prev.as_ptr(), s.p_cont.as_ptr(), f.token_seq, t as i32, hcd as i32, hard, thr, st));
            }
            let last_round_of_layer = steps.get(si + 1).is_none_or(|n| n.layer != layer || lp.is_some_and(|l| l.mode == LoopMode::Block));
            if last_round_of_layer {
                self.overrefusal(res, layer, t)?;
            }
            if cram_after {
                self.cram(res, s.hlayer_in.as_ptr(), f)?;
            }
            if let Some(l) = lpc
                && l.mode == LoopMode::Block
                && layer == l.core_end - 1
            {
                self.copy_res(s.hist[pass_hist].as_ptr(), res, t)?;
                pass_hist += 1;
                if round == r - 1 {
                    self.depth_mix(res, pass_hist, None, t)?;
                }
            }
        }

        if let Some((sa, sb, rank, alpha)) = &self.steering {
            k!(zf_wsp_steer(res, sa.ptr(), sb.ptr(), *rank as i32, *alpha, t as i32, hc as i32, d as i32, st));
        }
        self.head(res, f.logit_rows, f.rows, f.t, &self.w.head, s.logits.as_ptr())
    }

    /// Final GatedResidual head mixer over the selected rows, then the LM head.
    fn head(&self, res: *const f32, rows: *const i32, n_rows: usize, t: usize, hw: &HcWeights, logits: *mut f32) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let hcd = a.hc_dim();
        let input = if n_rows == t {
            res
        } else {
            k!(zf_gather_rows(res, hcd as i32, rows, n_rows as i32, hcd as i32, s.head_in.as_ptr(), hcd as i32, self.stream.raw()));
            s.head_in.as_ptr()
        };
        self.hc_pre(input, hw, n_rows)?;
        self.linear(s.mixed.as_ptr(), a.hidden_size, &self.w.lm_head, logits, a.vocab_size, n_rows)
    }

    // ------------------------------------------------------------------------------------
    // Public forward API
    // ------------------------------------------------------------------------------------

    /// CRAM, latent refinement and adaptive halting aggregate over the entire sequence;
    /// those schedules are not prefix-causal and must reconstruct rejected prefixes.
    fn exact_spec_prefixes(&self, num_loops: usize, halt: HaltMode) -> bool {
        self.cfg.spec_snapshots
            && !self.schedules[num_loops - 1].iter().any(|s| s.cram_after)
            && !(num_loops > 1 && self.workspace.is_some())
            && !(num_loops > 1 && matches!(halt, HaltMode::Soft | HaltMode::EarlyExit)
                && self.loop_cfg.as_ref().is_some_and(|l| l.mode == LoopMode::UpLoop))
    }

    /// Run one forward over `seqs`; logits rows stay on the device for [`Engine::process`].
    pub fn forward_seqs(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> {
        self.prefix_lens.fill(0);
        let mut f = self.fill_meta(false, seqs.iter().map(|s| (s.slot, s.tokens, s.start_pos, s.all_logits, None)))?;
        self.upload_ple(seqs, f.t)?;
        let max_loops = self.loop_cfg.as_ref().map_or(1, |l| l.max_loops);
        let num_loops = opts.num_loops.clamp(1, max_loops);
        f.save_spec_prefixes = f.max_len > 1 && f.max_len <= SPEC_DRAFT + 1
            && f.rows == f.t && self.exact_spec_prefixes(num_loops, opts.halt_mode);
        for seq in seqs {
            let slot = seq.slot;
            if !self.trunk_undo[slot].snapshot {
                self.trunk_undo[slot].clear();
            }
            if f.save_spec_prefixes || self.trunk_undo[slot].snapshot {
                self.capture_cache_undo(slot, seq.start_pos, seq.tokens.len(), false)?;
            }
        }
        // Decode, LoopMax and short speculative verification have bounded graph shapes.
        // Long prefill stays eager rather than retaining a graph for every prompt length.
        let workspace = self.workspace.is_some() && num_loops > 1;
        let graphable = !workspace && self.cfg.cuda_graphs && f.max_len <= 4 && f.t == f.b * f.max_len && opts.halt_mode != HaltMode::EarlyExit;
        let pass_counts = if workspace {
            self.launch_workspace(&f, seqs, num_loops, opts)?
        } else if graphable {
            let key = GraphKey {
                b: f.b, t: f.t, rows: f.rows, num_loops, halt_soft: opts.halt_mode == HaltMode::Soft,
                use_select: f.use_select, save_spec_prefixes: f.save_spec_prefixes,
            };
            if !self.graphs.contains_key(&key) {
                let g = CudaGraph::capture(&self.stream, || self.launch_trunk(&f, num_loops, opts.halt_mode))?;
                self.graphs.insert(key, g);
            }
            self.graphs[&key].launch(&self.stream)?;
            seqs.iter().map(|s| fixed_pass_counts(s.tokens.len(), num_loops)).collect()
        } else {
            self.launch_trunk(&f, num_loops, opts.halt_mode)?;
            seqs.iter().map(|s| fixed_pass_counts(s.tokens.len(), num_loops)).collect()
        };
        if f.save_spec_prefixes {
            // UpLoop round caches are indexed contiguously by active round. Inactive rounds
            // were not written by this forward and must remain untouched.
            self.prefix_gdn_layers = self.slots.n_linear + (num_loops - 1) * self.slots.n_core_linear;
            for s in seqs {
                self.prefix_lens[s.slot] = s.tokens.len();
            }
        }
        self.n_logit_rows = f.rows;
        self.last_main_t = f.t;
        let mut out = ForwardOut { logit_row0: Vec::with_capacity(seqs.len()), token_row0: Vec::with_capacity(seqs.len()), pass_counts };
        let (mut r, mut t) = (0, 0);
        for s in seqs {
            out.logit_row0.push(r);
            out.token_row0.push(t);
            r += if s.all_logits { s.tokens.len() } else { 1 };
            t += s.tokens.len();
        }
        Ok(out)
    }

    /// MTP over rows of the last main forward: row `token_row0 + j` of a sequence pairs with
    /// `next_tokens[j]` at position `start_pos + j`. Draft logits row `i` = last row of `seqs[i]`.
    pub fn mtp_extend_seqs(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()> {
        ensure!(self.w.mtp.is_some(), "bundle has no MTP head");
        for s in seqs {
            ensure!(s.token_row0 + s.next_tokens.len() <= self.last_main_t, "MTP rows exceed the last main forward");
            self.rollback_cache_undo(s.slot, 0, true)?;
        }
        let f = self.fill_meta(true, seqs.iter().map(|s| (s.slot, s.next_tokens, s.start_pos, false, Some(s.token_row0))))?;
        self.mtp_forward(&f, true)?;
        self.mtp_rows_out.clear();
        let mut end = 0;
        for s in seqs {
            end += s.next_tokens.len();
            self.mtp_rows_out.push(end - 1);
        }
        self.n_draft_rows = seqs.len();
        Ok(())
    }

    /// One autoregressive MTP draft step: `h` = the previous MTP output row of each sequence.
    pub fn mtp_step_seqs(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> {
        ensure!(self.w.mtp.is_some(), "bundle has no MTP head");
        ensure!(slots.len() == tokens.len() && tokens.len() == positions.len(), "mtp_step argument lengths differ");
        ensure!(self.mtp_rows_out.len() == slots.len(), "mtp_step needs a preceding mtp_extend over the same sequences");
        // Temporarily move the reusable row vector out to allow the mutable metadata borrow.
        let rows = std::mem::take(&mut self.mtp_rows_out);
        let result = self.fill_meta(true, slots.iter().zip(tokens).zip(positions).zip(&rows).map(|(((&s, t), &p), &r)| {
            (s, std::slice::from_ref(t), p, false, Some(r))
        }));
        self.mtp_rows_out = rows;
        let f = result?;
        for (&slot, &pos) in slots.iter().zip(positions) {
            self.capture_cache_undo(slot, pos, 1, true)?;
        }
        self.mtp_forward(&f, false)?;
        self.mtp_rows_out.clear();
        self.mtp_rows_out.extend(0..slots.len());
        self.n_draft_rows = slots.len();
        Ok(())
    }

    fn mtp_forward(&mut self, f: &Fwd, from_main: bool) -> Result<()> {
        if self.cfg.cuda_graphs && f.max_len == 1 {
            let key = MtpGraphKey { b: f.b, from_main, use_select: f.use_select };
            if !self.mtp_graphs.contains_key(&key) {
                let g = CudaGraph::capture(&self.stream, || self.mtp_gather_launch(f, from_main))?;
                self.mtp_graphs.insert(key, g);
            }
            self.mtp_graphs[&key].launch(&self.stream)
        } else {
            self.mtp_gather_launch(f, from_main)
        }
    }

    fn mtp_gather_launch(&self, f: &Fwd, from_main: bool) -> Result<()> {
        let hcd = self.arch.hc_dim() as i32;
        let src = if from_main { &self.s.res } else { &self.s.mtp_res };
        k!(zf_gather_rows(src.as_ptr(), hcd, f.src_rows, f.t as i32, hcd, self.s.mtp_h.as_ptr(), hcd, self.stream.raw()));
        self.mtp_launch(f)
    }

    /// MTP head over `s.mtp_h` rows: `[pre_fc_norm_embedding(e) ; pre_fc_norm_hidden(h)]` -> per-stream
    /// `fc_embedding(e) + fc_hidden(h_c)` -> QSA layer -> MTP head mixer -> LM head (draft logits).
    fn mtp_launch(&self, f: &Fwd) -> Result<()> {
        let mw = self.w.mtp.as_ref().expect("mtp weights");
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, hc, hcd, t) = (a.hidden_size, a.hc_count, a.hc_dim(), f.t);
        k!(zf_embed(self.w.embed.as_ptr(), f.tokens, t as i32, d as i32, 1, s.mtp_e.as_ptr(), st));
        k!(zf_rmsnorm(
            s.mtp_e.as_ptr(),
            d as i32,
            mw.norm_embedding.ptr(),
            1,
            1.0,
            t as i32,
            d as i32,
            a.rms_eps,
            s.mtp_e.as_ptr(),
            d as i32,
            st
        ));
        k!(zf_rmsnorm(
            s.mtp_h.as_ptr(),
            hcd as i32,
            mw.norm_hidden.ptr(),
            1,
            1.0,
            t as i32,
            hcd as i32,
            a.rms_eps,
            s.mtp_hn.as_ptr(),
            hcd as i32,
            st
        ));
        self.linear(s.mtp_e.as_ptr(), d, &mw.fc_embedding, s.mtp_fe.as_ptr(), d, t)?;
        self.linear(s.mtp_hn.as_ptr(), d, &mw.fc_hidden, s.mtp_res.as_ptr(), d, t * hc)?;
        k!(zf_hc_broadcast_add(s.mtp_res.as_ptr(), s.mtp_fe.as_ptr(), d as i32, 1.0, t as i32, hc as i32, d as i32, st));
        let kv = self.slots.mtp_kv_layer().context("MTP without a KV cache layer")?;
        self.layer(&mw.layer, s.mtp_res.as_ptr(), f, None, Some(kv), KvRoundMode::Commit, (ptr::null(), ptr::null()))?;
        // Only the last row of each sequence needs draft logits; `logit_rows` holds exactly those.
        self.head(s.mtp_res.as_ptr(), f.logit_rows, f.rows, f.t, &mw.head, s.draft_logits.as_ptr())
    }

    /// Penalties, grammar masks and the requested fetch for logits rows (main or draft).
    pub fn process(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
        let v = self.arch.vocab_size;
        let (logits, n_rows) = match src {
            LogitsSource::Main => (self.s.logits.as_ptr::<f32>(), self.n_logit_rows),
            LogitsSource::Draft => (self.s.draft_logits.as_ptr::<f32>(), self.n_draft_rows),
        };
        for r in reqs {
            ensure!(r.row < n_rows, "logits row {} out of range ({n_rows} rows)", r.row);
        }
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let st = self.stream.raw();
        let words = v.div_ceil(32);
        let max_pen = reqs.iter().map(|r| r.penalties.len()).max().unwrap_or(0);
        let any_mask = reqs.iter().any(|r| r.mask.is_some());
        self.post.ensure(n_rows, max_pen, words, any_mask)?;
        let pb = &mut self.post;

        if max_pen > 0 {
            let (ids, mul, add) = (pb.pen_ids.as_mut().unwrap(), pb.pen_mul.as_mut().unwrap(), pb.pen_add.as_mut().unwrap());
            let (hi, hm, ha) = (ids.0.as_mut_slice(), mul.0.as_mut_slice(), add.0.as_mut_slice());
            hi[..n_rows * max_pen].fill(-1);
            for r in reqs {
                for (j, p) in r.penalties.iter().enumerate() {
                    let PenaltyEntry { id, mul, add } = *p;
                    hi[r.row * max_pen + j] = id;
                    hm[r.row * max_pen + j] = mul;
                    ha[r.row * max_pen + j] = add;
                }
            }
            let n = n_rows * max_pen;
            unsafe {
                self.stream.h2d(ids.1.ptr(), ids.0.as_ptr().cast(), n * 4)?;
                self.stream.h2d(mul.1.ptr(), mul.0.as_ptr().cast(), n * 4)?;
                self.stream.h2d(add.1.ptr(), add.0.as_ptr().cast(), n * 4)?;
            }
            k!(zf_apply_token_penalties(
                logits,
                v as i32,
                n_rows as i32,
                ids.1.as_ptr(),
                mul.1.as_ptr(),
                add.1.as_ptr(),
                max_pen as i32,
                st
            ));
        }
        if any_mask {
            let m = pb.mask.as_mut().unwrap();
            let hm = m.0.as_mut_slice();
            hm[..n_rows * words].fill(u32::MAX);
            for r in reqs {
                if let Some(mask) = r.mask {
                    ensure!(mask.len() >= words, "grammar bitmask has {} words, expected {words}", mask.len());
                    hm[r.row * words..(r.row + 1) * words].copy_from_slice(&mask[..words]);
                }
            }
            unsafe { self.stream.h2d(m.1.ptr(), m.0.as_ptr().cast(), n_rows * words * 4)? };
            k!(zf_apply_bitmask(logits, v as i32, n_rows as i32, v as i32, m.1.as_ptr(), words as i32, st));
        }

        let kmax = reqs
            .iter()
            .map(|r| match r.fetch {
                Fetch::Argmax => 0,
                Fetch::TopK(k) | Fetch::Sample { k, .. } => k,
            })
            .max()
            .unwrap_or(0)
            .clamp(0, crate::sampling::MAX_GPU_TOPK);
        let any_argmax = reqs.iter().any(|r| matches!(r.fetch, Fetch::Argmax));
        let any_sample = reqs.iter().any(|r| matches!(r.fetch, Fetch::Sample { .. }));
        let any_topk = reqs.iter().any(|r| matches!(r.fetch, Fetch::TopK(_)));
        let (oid, oval) = (pb.out_ids.as_mut().unwrap(), pb.out_vals.as_mut().unwrap());
        // Output layout: [argmax ids n_rows][topk ids n_rows*kmax][sampled n_rows] (ids), [topk vals n_rows*kmax] (vals).
        let o_top = n_rows;
        let o_samp = n_rows + n_rows * kmax;
        if any_argmax {
            k!(zf_argmax(logits, v as i32, n_rows as i32, v as i32, oid.1.as_ptr(), ptr::null_mut(), st));
        }
        if kmax > 0 {
            k!(zf_topk(logits, v as i32, n_rows as i32, v as i32, kmax as i32, oid.1.at::<i32>(o_top), oval.1.as_ptr(), st));
        }
        if any_sample {
            let (pf, pi) = (pb.params_f.as_mut().unwrap(), pb.params_i.as_mut().unwrap());
            let (hf, hi) = (pf.0.as_mut_slice(), pi.0.as_mut_slice());
            // f32 params: [temperature | top_p | min_p | uniform] x n_rows; i32: top_k x n_rows.
            for row in 0..n_rows {
                hf[row] = 0.0;
                hf[n_rows + row] = 1.0;
                hf[2 * n_rows + row] = 0.0;
                hf[3 * n_rows + row] = 0.0;
                hi[row] = 1;
            }
            for r in reqs {
                if let Fetch::Sample { temperature, top_p, min_p, top_k, uniform, .. } = r.fetch {
                    hf[r.row] = temperature;
                    hf[n_rows + r.row] = top_p;
                    hf[2 * n_rows + r.row] = min_p;
                    hf[3 * n_rows + r.row] = uniform;
                    hi[r.row] = top_k as i32;
                }
            }
            unsafe {
                self.stream.h2d(pf.1.ptr(), pf.0.as_ptr().cast(), 4 * n_rows * 4)?;
                self.stream.h2d(pi.1.ptr(), pi.0.as_ptr().cast(), n_rows * 4)?;
            }
            k!(zf_sample_topk(
                oid.1.at::<i32>(o_top),
                oval.1.as_ptr(),
                n_rows as i32,
                kmax as i32,
                pf.1.as_ptr(),
                pf.1.at::<f32>(n_rows),
                pf.1.at::<f32>(2 * n_rows),
                pi.1.as_ptr(),
                pf.1.at::<f32>(3 * n_rows),
                oid.1.at::<i32>(o_samp),
                st
            ));
        }
        unsafe {
            if any_argmax {
                self.stream.d2h(oid.0.as_ptr().cast(), oid.1.ptr(), n_rows * 4)?;
            }
            if any_topk && kmax > 0 {
                self.stream.d2h(oid.0.as_ptr().add(o_top).cast(), oid.1.at::<i32>(o_top).cast(), n_rows * kmax * 4)?;
                self.stream.d2h(oval.0.as_ptr().cast(), oval.1.ptr(), n_rows * kmax * 4)?;
            }
            if any_sample {
                self.stream.d2h(oid.0.as_ptr().add(o_samp).cast(), oid.1.at::<i32>(o_samp).cast(), n_rows * 4)?;
            }
        }
        self.stream.synchronize()?;
        self.meta.pending = false;
        self.mtp_meta.pending = false;
        self.s.ple_pending = false;
        self.block_tables_pending = false;
        let ids = oid.0.as_slice();
        let vals = oval.0.as_slice();
        Ok(reqs
            .iter()
            .map(|r| match r.fetch {
                Fetch::Argmax => RowResult::Token(ids[r.row] as u32),
                Fetch::Sample { .. } => RowResult::Token(ids[o_samp + r.row] as u32),
                Fetch::TopK(k) => {
                    let base = r.row * kmax;
                    let k = k.min(kmax);
                    let cand: Vec<i32> = ids[o_top + base..o_top + base + k].iter().copied().take_while(|&id| id >= 0).collect();
                    let n = cand.len();
                    RowResult::Candidates(cand, vals[base..base + n].to_vec())
                }
            })
            .collect())
    }

    /// Copy logits rows of the last main forward to the host (`[rows, V]`, parity / dump tools).
    pub fn logits_to_host(&self) -> Result<Vec<f32>> {
        let n = self.n_logit_rows * self.arch.vocab_size;
        let mut out = vec![0f32; n];
        unsafe { self.stream.d2h(out.as_mut_ptr().cast(), self.s.logits.ptr(), n * 4)? };
        self.stream.synchronize()?;
        Ok(out)
    }

    // ------------------------------------------------------------------------------------
    // Recurrent state movement (checkpoints, snapshots)
    // ------------------------------------------------------------------------------------

    fn undo_region(&self, layer: usize, region: UndoRegion) -> &DeviceBuffer {
        match region {
            UndoRegion::K => &self.kv[layer].k,
            UndoRegion::V => &self.kv[layer].v,
            UndoRegion::Index => &self.kv[layer].idx_pool,
            UndoRegion::Sink => &self.sealkv_sink[layer].pool,
            UndoRegion::Tail => &self.sealkv_tail[layer].pool,
            UndoRegion::IndexTail => &self.idx_tail[layer].pool,
        }
    }

    fn capture_cache_undo(&mut self, slot: usize, start: usize, count: usize, mtp: bool) -> Result<()> {
        let mut undo = std::mem::take(if mtp { &mut self.mtp_undo[slot] } else { &mut self.trunk_undo[slot] });
        let result = (|| {
            let first = undo.base.is_none();
            let base = *undo.base.get_or_insert(start);
            ensure!(start >= base && start + count <= base + SPEC_DRAFT + 1, "speculative cache journal exceeded its window");
            let a = &self.arch;
            let ratio = a.indexer_compress_ratio;
            let idx = unsafe { ffi::zf_idx_pool_row_bytes(a.indexer_head_dim as i32) };
            let kb = a.num_kv_heads * unsafe { ffi::zf_kv_k_block_bytes(self.cfg.kv_dtype.code(), a.head_dim as i32) };
            let vb = a.num_kv_heads * unsafe { ffi::zf_kv_v_block_bytes(self.cfg.kv_dtype.code(), a.head_dim as i32) };
            let seal = self.cfg.kv_dtype.is_sealkv();
            let fp16 = a.kv_dim() * 2;
            let layers = if mtp {
                let l = self.slots.mtp_kv_layer().expect("MTP layer");
                l..l + 1
            } else {
                0..self.slots.n_full
            };
            let mut save = |pos, layer, region, offset, bytes| -> Result<()> {
                let data = undo.data.as_ref().unwrap();
                ensure!(undo.used + bytes <= data.bytes(), "speculative cache journal overflow");
                let src = self.undo_region(layer, region);
                unsafe { self.stream.d2d(data.at::<u8>(undo.used).cast(), src.at::<u8>(offset).cast(), bytes)? };
                undo.spans.push(UndoSpan { pos, layer, region, offset, bytes, saved: undo.used });
                undo.used += bytes;
                Ok(())
            };
            for layer in layers {
                // MTP drafts use their own staging, which must be restored to
                // the last main-derived residual before extending again.
                if mtp && first {
                    let stride = self.idx_tail[layer].stride;
                    save(0, layer, UndoRegion::IndexTail, slot * stride, stride)?;
                    if seal {
                        let stride = self.sealkv_tail[layer].stride;
                        save(0, layer, UndoRegion::Sink, slot * stride, stride)?;
                        save(0, layer, UndoRegion::Tail, slot * stride, stride)?;
                    }
                }
                for pos in start..start + count {
                    let logical = pos / ZF_KV_BLOCK;
                    let row = pos % ZF_KV_BLOCK;
                    let phys = if mtp {
                        slot * self.mtp_window_blocks + logical % self.mtp_window_blocks
                    } else {
                        self.block_tables_host[slot * self.max_blocks + logical] as usize
                    };
                    if seal {
                        if logical == 0 && !mtp {
                            let stride = self.sealkv_sink[layer].stride;
                            for plane in 0..2 {
                                save(pos, layer, UndoRegion::Sink, slot * stride + (plane * ZF_KV_BLOCK + row) * fp16, fp16)?;
                            }
                        } else if logical != 0 && row == ZF_KV_BLOCK - 1 {
                            save(pos, layer, UndoRegion::K, phys * kb, kb)?;
                            save(pos, layer, UndoRegion::V, phys * vb, vb)?;
                        }
                    } else {
                        let kr = kb / ZF_KV_BLOCK;
                        let vr = vb / ZF_KV_BLOCK;
                        save(pos, layer, UndoRegion::K, phys * kb + row * kr, kr)?;
                        save(pos, layer, UndoRegion::V, phys * vb + row * vr, vr)?;
                    }
                    if row % ratio == ratio - 1 {
                        save(pos, layer, UndoRegion::Index, (phys * (ZF_KV_BLOCK / ratio) + row / ratio) * idx, idx)?;
                    }
                }
            }
            Ok(())
        })();
        if mtp { self.mtp_undo[slot] = undo; } else { self.trunk_undo[slot] = undo; }
        result
    }

    fn rollback_cache_undo(&mut self, slot: usize, keep: usize, mtp: bool) -> Result<()> {
        let undo = if mtp { &self.mtp_undo[slot] } else { &self.trunk_undo[slot] };
        let end = if keep == 0 { 0 } else { undo.base.context("missing speculative cache journal")? + keep };
        for span in undo.spans.iter().rev().filter(|s| s.pos >= end) {
            let dst = self.undo_region(span.layer, span.region);
            let src = undo.data.as_ref().unwrap();
            unsafe { self.stream.d2d(dst.at::<u8>(span.offset).cast(), src.at::<u8>(span.saved).cast(), span.bytes)? };
        }
        if mtp { self.mtp_undo[slot].clear(); } else { self.trunk_undo[slot].clear(); }
        Ok(())
    }

    fn regions(&self) -> impl Iterator<Item = &RecurrentRegion> {
        self.gdn_ssm
            .iter()
            .chain(self.gdn_conv.iter())
            .chain(self.ple_conv.iter())
            .chain(self.idx_tail.iter())
            .chain(self.sealkv_sink.iter())
            .chain(self.sealkv_tail.iter())
    }
    fn slot_to_dev(&self, slot: usize, dst: *mut u8) -> Result<()> {
        let mut off = 0;
        for r in self.regions() {
            unsafe { self.stream.d2d(dst.add(off).cast(), r.pool.as_ptr::<u8>().add(slot * r.stride).cast(), r.stride)? };
            off += r.stride;
        }
        Ok(())
    }

    fn dev_to_slot(&self, src: *const u8, slot: usize) -> Result<()> {
        let mut off = 0;
        for r in self.regions() {
            unsafe { self.stream.d2d(r.pool.as_ptr::<u8>().add(slot * r.stride).cast(), src.add(off).cast(), r.stride)? };
            off += r.stride;
        }
        Ok(())
    }

    fn host_to_slot(&self, src: *const u8, slot: usize) -> Result<()> {
        let mut off = 0;
        for r in self.regions() {
            unsafe { self.stream.h2d(r.pool.as_ptr::<u8>().add(slot * r.stride).cast(), src.add(off).cast(), r.stride)? };
            off += r.stride;
        }
        Ok(())
    }

    fn snapshot_transfer(&mut self, slot: usize, restore: bool) -> Result<()> {
        ensure!(!self.snapshots.is_empty(), "speculative snapshots are disabled (EngineConfig::spec_snapshots)");
        let launch = |engine: &Self| {
            if restore {
                engine.dev_to_slot(engine.snapshots[slot].as_ptr(), slot)
            } else {
                engine.slot_to_dev(slot, engine.snapshots[slot].as_ptr())
            }
        };
        if self.cfg.cuda_graphs {
            let key = (slot, restore);
            if !self.snapshot_graphs.contains_key(&key) {
                let g = CudaGraph::capture(&self.stream, || launch(self))?;
                self.snapshot_graphs.insert(key, g);
            }
            self.snapshot_graphs[&key].launch(&self.stream)
        } else {
            launch(self)
        }
    }

    pub fn snapshot_slot(&mut self, slot: usize) -> Result<()> {
        self.trunk_undo[slot].clear();
        self.trunk_undo[slot].snapshot = true;
        self.snapshot_transfer(slot, false)
    }

    pub fn restore_slot(&mut self, slot: usize) -> Result<()> {
        self.prefix_lens[slot] = 0;
        self.rollback_cache_undo(slot, 0, false)?;
        self.snapshot_transfer(slot, true)
    }

    /// Restore the state after `last` plus `accepted_len` drafts, including
    /// persistent cache writes made by rejected verification rows.
    pub fn restore_prefix(&mut self, slot: usize, accepted_len: usize) -> Result<()> {
        ensure!(accepted_len < SPEC_DRAFT && self.prefix_lens[slot] > accepted_len + 1, "missing proper verification prefix");
        let n = self.prefix_gdn_layers;
        let n_full = self.slots.n_full;
        let launch = |engine: &Self| -> Result<()> {
            let regions = engine.gdn_ssm[..n]
                .iter()
                .chain(&engine.gdn_conv[..n])
                .chain(engine.ple_conv.iter())
                .chain(&engine.idx_tail[..n_full])
                .chain(engine.sealkv_tail.iter().take(n_full));
            for r in regions {
                let src = r.prefixes.as_ref().expect("prefix arena").as_ptr::<u8>();
                unsafe {
                    engine.stream.d2d(
                        r.pool.as_ptr::<u8>().add(slot * r.stride).cast(),
                        src.add((slot * SPEC_DRAFT + accepted_len) * r.stride).cast(),
                        r.stride,
                    )?;
                }
            }
            Ok(())
        };
        if self.cfg.cuda_graphs {
            let key = (slot, accepted_len, n);
            if !self.prefix_graphs.contains_key(&key) {
                let g = CudaGraph::capture(&self.stream, || launch(self))?;
                self.prefix_graphs.insert(key, g);
            }
            self.prefix_graphs[&key].launch(&self.stream)?;
        } else {
            launch(self)?;
        }
        self.rollback_cache_undo(slot, accepted_len + 1, false)?;
        self.prefix_lens[slot] = 0;
        Ok(())
    }

    /// Upload a WSP state (CRAM K_eff / B in place, steering adapter) between forwards.
    pub fn apply_wsp_state(&mut self, st: &WspState) -> Result<()> {
        if st.version == self.wsp_version {
            return Ok(());
        }
        let lw = self.w.loop_w.as_ref().context("WSP needs loop modules")?;
        let cw = &lw.cram;
        ensure!(st.m == cw.m && st.c == cw.c && st.d == self.arch.hidden_size, "WSP state geometry differs from the CRAM block");
        self.stream.synchronize()?;
        cw.k_eff.buf.copy_from_host_sync(0, &st.k_eff)?;
        cw.bias.buf.copy_from_host_sync(0, &st.b)?;
        let new_steer = match &st.steer {
            Some(sv) => Some((DeviceVec::from_slice(&sv.a)?, DeviceVec::from_slice(&sv.b)?, sv.rank, sv.alpha)),
            None => None,
        };
        self.steering = new_steer;
        // Captured graphs baked in the old steering buffers / rank / alpha: re-capture lazily.
        self.graphs.clear();
        self.wsp_version = st.version;
        Ok(())
    }

    pub fn info_json(&self) -> Value {
        let (free, total) = mem_info().unwrap_or((0, 0));
        let gib = (1u64 << 30) as f64;
        json!({
            "vocab": self.arch.vocab_size,
            "layers": self.arch.num_layers(),
            "max_loops": self.loop_cfg.as_ref().map_or(1, |l| l.max_loops),
            "loop_mode": self.loop_cfg.as_ref().map(|l| match l.mode { LoopMode::UpLoop => "uploop", LoopMode::Block => "block", LoopMode::GatedWorkspace => "gated_workspace" }),
            "tau_p1": self.cfg.tau_p1,
            "tau_p2": self.cfg.tau_p2,
            "gdn_cache_layers": self.slots.n_gdn_cache_layers(),
            "kv_cache_layers": self.slots.n_kv_cache_layers(),
            "trunk_cache_layers": self.slots.n_gdn_cache_layers() + self.slots.n_full,
            "extra_gdn_slots": self.slots.n_extra_gdn_slots(),
            "cache_policy": self.workspace.as_ref().map(|_| "commit_p1"),
            "kv_dtype": self.cfg.kv_dtype.as_str(),
            "kv_blocks": self.n_blocks,
            "mtp_kv_window": self.mtp_window,
            "max_seqs": self.cfg.max_seqs,
            "max_seq_len": self.cfg.max_seq_len,
            "max_tokens_per_step": self.cfg.max_tokens,
            "weights_gib": self.w.bytes as f64 / gib,
            "kv_gib": self.kv_bytes as f64 / gib,
            "slot_state_mib": self.slot_state_bytes as f64 / (1u64 << 20) as f64,
            "spec_prefix_mib": self.regions().filter_map(|r| r.prefixes.as_ref()).map(|b| b.bytes()).sum::<usize>() as f64 / (1u64 << 20) as f64,
            "vram_used_gib": (total - free) as f64 / gib,
            "vram_total_gib": total as f64 / gib,
            "mtp": self.w.mtp.is_some(),
            "ple": self.ple.is_some(),
            "cram": self.w.loop_w.is_some(),
            "halt_router": self.w.loop_w.as_ref().is_some_and(|l| l.halt.is_some()),
            "overrefusal_layers": self.w.overrefusal.as_ref().map_or(0, |o| o.strength.iter().filter(|&&s| s != 0.0).count()),
            "wsp_version": self.wsp_version,
            "steering": self.steering.is_some(),
            "qsa_top_pools": self.arch.qsa_top_pools(),
            "qsa_compress_ratio": self.arch.indexer_compress_ratio,
            "cuda_graphs": self.cfg.cuda_graphs,
            "captured_graphs": self.graphs.len(),
            "mtp_captured_graphs": self.mtp_graphs.len(),
            "snapshot_captured_graphs": self.snapshot_graphs.len(),
            "load_time_s": self.load_time_s,
        })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        // Drain queued work before freeing its pinned backing storage.
        let _ = self.stream.synchronize();
    }
}

impl PostBufs {
    fn ensure(&mut self, rows: usize, pen: usize, words: usize, mask: bool) -> Result<()> {
        if rows > self.cap_rows || self.out_ids.is_none() {
            let r = rows.max(self.cap_rows).max(1);
            let kmax = crate::sampling::MAX_GPU_TOPK;
            self.out_ids = Some(staged::<i32>(r * (kmax + 2))?);
            self.out_vals = Some(staged::<f32>(r * kmax)?);
            self.params_f = Some(staged::<f32>(4 * r)?);
            self.params_i = Some(staged::<i32>(r)?);
            self.confidence = Some(staged::<f32>(2 * r)?);
            self.mask = None;
            self.pen_ids = None;
            self.cap_pen = 0;
            self.cap_rows = r;
        }
        if pen > 0 && (pen > self.cap_pen || self.pen_ids.is_none()) {
            let p = pen.next_power_of_two();
            self.pen_ids = Some(staged::<i32>(self.cap_rows * p)?);
            self.pen_mul = Some(staged::<f32>(self.cap_rows * p)?);
            self.pen_add = Some(staged::<f32>(self.cap_rows * p)?);
            self.cap_pen = p;
        }
        if mask && self.mask.is_none() {
            self.mask = Some(staged::<u32>(self.cap_rows * words)?);
        }
        Ok(())
    }
}

/// Device table of block-loop depth biases: for pass `p` (depth `p + 1`) rows `loop_depth_bias[p][..depth]`,
/// then for every coda depth `2..=max_loops + 1` rows `coda_depth_bias[..depth]` with `+3` on the last row.
fn attn_res_bias_table(max_loops: usize, hc: usize, loop_bias: &[f32], coda_bias: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    for p in 0..max_loops {
        let depth = p + 1;
        let base = p * (max_loops + 1) * hc;
        out.extend_from_slice(&loop_bias[base..base + depth * hc]);
    }
    for depth in 1..=max_loops + 1 {
        let start = out.len();
        out.extend_from_slice(&coda_bias[..depth * hc]);
        for c in 0..hc {
            out[start + (depth - 1) * hc + c] += 3.0;
        }
    }
    out
}

/// Offset (floats) of the bias rows for a pass mix (`pass = Some(li)`, depth `li + 1`) or a coda mix of `depth`.
fn attn_res_bias_offset(max_loops: usize, hc: usize, pass: Option<usize>, depth: usize) -> usize {
    match pass {
        Some(li) => {
            debug_assert_eq!(depth, li + 1);
            (0..li).map(|p| (p + 1) * hc).sum()
        }
        None => {
            let loops: usize = (0..max_loops).map(|p| (p + 1) * hc).sum();
            loops + (1..depth).map(|d| d * hc).sum::<usize>()
        }
    }
}

impl CkptBackend for Engine {
    fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.slot_to_dev(seq_slot, self.ckpt_gpu[gpu_slot].as_ptr())
    }
    fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> Result<()> {
        unsafe { self.stream.d2h(self.ckpt_cpu[cpu_slot].as_ptr().cast(), self.ckpt_gpu[gpu_slot].ptr(), self.slot_state_bytes) }
    }
    fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.prefix_lens[seq_slot] = 0;
        self.trunk_undo[seq_slot].clear();
        self.mtp_undo[seq_slot].clear();
        self.dev_to_slot(self.ckpt_gpu[gpu_slot].as_ptr(), seq_slot)
    }
    fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.prefix_lens[seq_slot] = 0;
        self.trunk_undo[seq_slot].clear();
        self.mtp_undo[seq_slot].clear();
        self.host_to_slot(self.ckpt_cpu[cpu_slot].as_ptr(), seq_slot)
    }
    fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> Result<()> {
        self.slot_to_dev(seq_slot, self.ckpt_gpu[gpu_slot].as_ptr())
    }
}

impl PoolBackend for Engine {
    fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> {
        ensure!(start + blocks.len() <= self.max_blocks, "block table overflow for slot {slot}");
        let row = slot * self.max_blocks;
        for (j, &b) in blocks.iter().enumerate() {
            ensure!((b as usize) < self.n_blocks, "block id {b} out of range");
            self.block_tables_host[row + start + j] = b as i32;
        }
        // Stage changed ranges before the next forward on the inference stream.
        // The CPU mirror is immediately available to slot_mapping construction.
        if !blocks.is_empty() {
            let range = row + start..row + start + blocks.len();
            let dirty = &mut self.block_tables_dirty[slot];
            *dirty = Some(match dirty.take() {
                Some(old) => old.start.min(range.start)..old.end.max(range.end),
                None => range,
            });
        }
        Ok(())
    }

    fn zero_recurrent(&mut self, slot: usize) -> Result<()> {
        self.prefix_lens[slot] = 0;
        self.trunk_undo[slot].clear();
        self.mtp_undo[slot].clear();
        for r in self.regions() {
            unsafe { self.stream.memset(r.pool.as_ptr::<u8>().add(slot * r.stride).cast::<c_void>(), 0, r.stride)? };
        }
        Ok(())
    }
}

impl ModelRunner for Engine {
    fn max_seqs(&self) -> usize {
        self.cfg.max_seqs
    }
    fn max_seq_len(&self) -> usize {
        self.cfg.max_seq_len
    }
    fn kv_blocks(&self) -> usize {
        self.n_blocks
    }
    fn ckpt_capacity(&self) -> (usize, usize) {
        (self.ckpt_gpu.len(), self.ckpt_cpu.len())
    }
    fn vocab_size(&self) -> usize {
        self.arch.vocab_size
    }
    fn eos_token_id(&self) -> u32 {
        self.arch.eos_token_id
    }
    fn max_tokens_per_step(&self) -> usize {
        self.cfg.max_tokens
    }
    fn max_logit_rows(&self) -> usize {
        self.cfg.max_logit_rows
    }
    fn max_loops(&self) -> usize {
        self.loop_cfg.as_ref().map_or(1, |l| l.max_loops)
    }
    fn default_loops(&self) -> usize {
        self.loop_cfg.as_ref().map_or(1, |l| l.loop_steps)
    }
    fn has_mtp(&self) -> bool {
        self.w.mtp.is_some()
    }
    fn can_snapshot(&self) -> bool {
        !self.snapshots.is_empty()
    }
    fn cacheable_prefix(&self, opts: &StepOptions) -> bool {
        // commit_p1 protects the core only. Coda KV/GDN depends on the
        // selected core exit (and latent contrast); previews can also depend
        // on prefill chunk boundaries. Radix reuse is not proven causal here.
        self.workspace.is_none() || opts.num_loops <= 1
    }
    fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> {
        self.forward_seqs(seqs, opts)
    }
    fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
        self.process(src, reqs)
    }
    fn process_logits_with_confidence(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<(RowResult, Option<ConfidenceStats>)>> {
        if src != LogitsSource::Main || reqs.is_empty() {
            return Ok(self.process(src, reqs)?.into_iter().map(|r| (r, None)).collect());
        }
        let v = self.arch.vocab_size;
        let n = self.n_logit_rows;
        ensure!(reqs.iter().all(|r| r.row < n) && reqs.len() <= n, "invalid target rows");
        self.post.ensure(n, reqs.iter().map(|r| r.penalties.len()).max().unwrap_or(0),
            v.div_ceil(32), reqs.iter().any(|r| r.mask.is_some()))?;
        let pb = &self.post;
        let conf = pb.confidence.as_ref().unwrap();
        // Reuse candidate scratch before the sampler overwrites it; enqueue
        // all reads of unmodified logits ahead of any penalty or mask edits.
        for (i, r) in reqs.iter().enumerate() {
            k!(zf_confidence(self.s.logits.at::<f32>(r.row * v), v as i32,
                pb.out_ids.as_ref().unwrap().1.as_ptr(), pb.out_vals.as_ref().unwrap().1.as_ptr(),
                conf.1.at::<f32>(2 * i), self.stream.raw()));
        }
        unsafe { self.stream.d2h(conf.0.as_ptr().cast(), conf.1.ptr(), reqs.len() * 8)?; }
        // process() performs the existing sampling copy/synchronization.
        let results = self.process(src, reqs)?;
        let host = self.post.confidence.as_ref().unwrap().0.as_slice();
        Ok(results.into_iter().zip(host.chunks_exact(2)).map(|(r, s)| {
            (r, Some(ConfidenceStats { self_certainty: s[0], deepconf_top20: s[1] }))
        }).collect())
    }
    fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()> {
        self.mtp_extend_seqs(seqs)
    }
    fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> {
        self.mtp_step_seqs(slots, tokens, positions)
    }
    fn finish_mtp_drafts(&mut self, slot: usize) -> Result<()> {
        self.rollback_cache_undo(slot, 0, true)
    }
    fn snapshot(&mut self, slot: usize) -> Result<()> {
        self.snapshot_slot(slot)
    }
    fn restore(&mut self, slot: usize) -> Result<()> {
        self.restore_slot(slot)
    }
    fn commit_spec(&mut self, slot: usize) {
        self.trunk_undo[slot].clear();
        self.prefix_lens[slot] = 0;
    }
    fn can_restore_prefix(&self, opts: &StepOptions) -> bool {
        let num_loops = opts.num_loops.clamp(1, self.loop_cfg.as_ref().map_or(1, |l| l.max_loops));
        self.exact_spec_prefixes(num_loops, opts.halt_mode)
    }
    fn restore_prefix(&mut self, slot: usize, accepted_len: usize) -> Result<()> {
        Engine::restore_prefix(self, slot, accepted_len)
    }
    fn apply_wsp(&mut self, state: &WspState) -> Result<()> {
        self.apply_wsp_state(state)
    }
    fn info(&self) -> Value {
        self.info_json()
    }
}

#[cfg(test)]
mod cache_transaction_tests {
    use super::*;
    use crate::cuda::runtime::select_device;
    use crate::model::{arch::QuantRecipe, bundle::synthetic};

    fn contents(buf: &DeviceBuffer) -> Vec<u8> {
        let mut out = vec![0; buf.bytes()];
        buf.copy_to_host_sync(0, &mut out).unwrap();
        out
    }

    #[test]
    fn sealkv_rejected_seal_restores_persistent_bytes() {
        select_device(0, None).unwrap();
        let dir = tempfile::tempdir().unwrap();
        synthetic::write_bundle(dir.path(), &synthetic::tiny_arch(), None, QuantRecipe::W4G128, 7).unwrap();
        let bundle = Bundle::open(dir.path()).unwrap();
        let mut e = Engine::load(&bundle, EngineConfig {
            max_seqs: 1, max_seq_len: 64, max_tokens: 64, max_logit_rows: 64,
            kv_pool_tokens: 64, kv_dtype: KvDtype::SealKv3, gpu_ckpts: 1, cpu_ckpts: 0,
            spec_snapshots: true, cuda_graphs: true, disable_loop: true,
            ..EngineConfig::default()
        }).unwrap();
        e.set_block_table(0, 0, &[7, 2, 9, 1]).unwrap();
        e.zero_recurrent(0).unwrap();
        let toks: Vec<u32> = (0..34).map(|i| (i * 37 + 5) % 500).collect();
        let opts = StepOptions { num_loops: 1, halt_mode: HaltMode::Off, ..Default::default() };
        let out = e.forward_seqs(&[StepSeq { slot: 0, tokens: &toks[..29], start_pos: 0, prev: &[], all_logits: false }], &opts).unwrap();
        // A speculative MTP draft also seals block 1, but it must not
        // destroy the staging or pooled keys of the main-derived MTP prefix.
        let mtp = e.slots.mtp_kv_layer().unwrap();
        e.mtp_extend_seqs(&[MtpSeq { slot: 0, token_row0: out.token_row0[0], next_tokens: &toks[1..30], start_pos: 1 }]).unwrap();
        let capture = |e: &Engine, layer| {
            e.stream.synchronize().unwrap();
            [UndoRegion::K, UndoRegion::V, UndoRegion::Index, UndoRegion::Sink, UndoRegion::Tail, UndoRegion::IndexTail]
                .map(|r| contents(e.undo_region(layer, r)))
        };
        let before_mtp = capture(&e, mtp);
        e.mtp_step_seqs(&[0], &[toks[30]], &[30]).unwrap();
        e.mtp_step_seqs(&[0], &[toks[31]], &[31]).unwrap();
        assert_ne!(capture(&e, mtp)[0], before_mtp[0]);
        e.finish_mtp_drafts(0).unwrap();
        assert_eq!(capture(&e, mtp), before_mtp);

        let before = capture(&e, 0);
        let verify = [StepSeq { slot: 0, tokens: &toks[29..33], start_pos: 29, prev: &toks[..29], all_logits: true }];
        e.forward_seqs(&verify, &opts).unwrap();
        let sealed = capture(&e, 0);
        assert_ne!(sealed[0], before[0]);
        assert_ne!(sealed[1], before[1]);
        assert_ne!(sealed[2], before[2]);
        e.restore_prefix(0, 0).unwrap();
        // Only position 29 survives; neither the block seal nor the index
        // pool closing at rejected position 31 may remain in persistent KV.
        let restored = capture(&e, 0);
        assert_eq!(&restored[..3], &before[..3]);
        e.forward_seqs(&[StepSeq { slot: 0, tokens: &toks[30..33], start_pos: 30, prev: &toks[..30], all_logits: true }], &opts).unwrap();
        let resealed = capture(&e, 0);
        e.restore_prefix(0, 1).unwrap(); // accepted position 31 owns the seal
        assert_eq!(&capture(&e, 0)[..3], &resealed[..3]);
    }

    #[test]
    fn workspace_commit_p1_core_caches_are_byte_identical() {
        select_device(0, None).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let arch = synthetic::tiny_arch();
        synthetic::write_bundle(dir.path(), &arch, None, QuantRecipe::W4G128, 9).unwrap();
        synthetic::write_workspace_sidecar(dir.path(), &arch, 2..6, 11).unwrap();
        let bundle = Bundle::open(dir.path()).unwrap();
        let opts1 = StepOptions::default();
        let opts3 = StepOptions { num_loops: 3, halt_mode: HaltMode::Syndrome, tau_p1: -1., tau_p2: -1., ..Default::default() };
        let tokens: Vec<u32> = (0..38).map(|i| (i*37+5)%500).collect();
        for dtype in [KvDtype::SealKv3, KvDtype::F16] {
            let cfg = EngineConfig { max_seqs: 1, max_seq_len: 64, max_tokens: 64, max_logit_rows: 64,
                kv_pool_tokens: 64, kv_dtype: dtype, gpu_ckpts: 1, cpu_ckpts: 0,
                spec_snapshots: true, cuda_graphs: false, ..Default::default() };
            let mut base = Engine::load(&bundle, cfg.clone()).unwrap();
            let mut looped = Engine::load(&bundle, cfg.clone()).unwrap();
            let mut contrasted = Engine::load(&bundle, cfg).unwrap();
            assert_eq!(looped.slots.n_gdn_cache_layers(), looped.slots.n_linear);
            assert_eq!(looped.slots.n_extra_gdn_slots(), 0);
            assert_eq!(looped.slots.n_kv_cache_layers(), looped.slots.n_full+1);
            for e in [&mut base, &mut looped, &mut contrasted] {
                e.set_block_table(0, 0, &[7,2,9,1]).unwrap();
                e.zero_recurrent(0).unwrap();
            }
            let capture_core = |e: &Engine| {
                e.stream.synchronize().unwrap();
                let mut bytes = Vec::new();
                for layer in 2..6 {
                    if let Some(r) = e.slots.gdn_slot(layer,0) {
                        for b in [&e.gdn_ssm[r].pool,&e.gdn_conv[r].pool] { bytes.extend(contents(b)); }
                    } else {
                        let k = e.slots.kv_slot(layer).unwrap();
                        let mut regs = vec![UndoRegion::K,UndoRegion::V,UndoRegion::Index,UndoRegion::IndexTail];
                        if dtype.is_sealkv() { regs.extend([UndoRegion::Sink,UndoRegion::Tail]); }
                        for reg in regs {
                            let b = e.undo_region(k,reg);
                            let mut data = contents(b);
                            if matches!(reg, UndoRegion::K | UndoRegion::V | UndoRegion::Index) {
                                let capacity = e.n_blocks + e.cfg.max_tokens.div_ceil(ZF_KV_BLOCK) + 2*e.cfg.max_seqs;
                                data.truncate(data.len()/capacity*e.n_blocks);
                            }
                            bytes.extend(data);
                        }
                    }
                }
                bytes
            };
            // Multi-token prefill, single-token decode, and a step sealing the
            // previously open non-sink block (with a partial indexer pool).
            for (start,end) in [(0,29),(29,30),(30,34)] {
                let seq = [StepSeq { slot:0, tokens:&tokens[start..end], start_pos:start, prev:&tokens[..start], all_logits:false }];
                base.forward_seqs(&seq,&opts1).unwrap();
                let out = looped.forward_seqs(&seq,&opts3).unwrap();
                assert_eq!(out.pass_counts,vec![[0,0,end-start]]);
                assert_eq!(capture_core(&base),capture_core(&looped),"{dtype:?} positions {start}..{end}");
                contrasted.forward_seqs(&seq,&StepOptions { loop_cd_omega: Some(0.25), ..opts3 }).unwrap();
                assert_eq!(capture_core(&looped), capture_core(&contrasted));
                assert_ne!(looped.logits_to_host().unwrap(), contrasted.logits_to_host().unwrap());
            }
            assert!(!ModelRunner::can_restore_prefix(&looped,&opts3));
            let prev = capture_core(&looped);
            looped.snapshot_slot(0).unwrap();
            looped.forward_seqs(&[StepSeq { slot:0, tokens:&tokens[34..38], start_pos:34, prev:&tokens[..34], all_logits:true }], &opts3).unwrap();
            looped.restore_slot(0).unwrap();
            assert_eq!(capture_core(&looped),prev);
        }
    }

    #[test]
    fn workspace_mixed_halts_select_each_sequence_exit() {
        select_device(0, None).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let arch = synthetic::tiny_arch();
        synthetic::write_bundle(dir.path(),&arch,None,QuantRecipe::W4G128,13).unwrap();
        synthetic::write_workspace_sidecar(dir.path(),&arch,2..6,17).unwrap();
        let bundle = Bundle::open(dir.path()).unwrap();
        for dtype in [KvDtype::SealKv3,KvDtype::F16] {
            let mut e = Engine::load(&bundle, EngineConfig { max_seqs:2,max_seq_len:64,max_tokens:64,max_logit_rows:64,
                kv_pool_tokens:128,kv_dtype:dtype,gpu_ckpts:1,cpu_ckpts:0,spec_snapshots:true,cuda_graphs:false,..Default::default() }).unwrap();
            e.set_block_table(0,0,&[7,2,9,1]).unwrap();
            e.set_block_table(1,0,&[8,3,10,4]).unwrap();
            e.zero_recurrent(0).unwrap(); e.zero_recurrent(1).unwrap();
            let a: Vec<u32> = (0..16).map(|i| (i*37+3)%500).collect();
            let b: Vec<u32> = (0..32).map(|i| (i*53+11)%500).collect();
            let pref = [StepSeq {slot:0,tokens:&a[..15],start_pos:0,prev:&[],all_logits:false},
                StepSeq {slot:1,tokens:&b[..31],start_pos:0,prev:&[],all_logits:false}];
            let all = StepOptions { num_loops:3,halt_mode:HaltMode::Syndrome,tau_p1:-1.,tau_p2:-1.,..Default::default() };
            e.forward_seqs(&pref,&all).unwrap();
            e.snapshot_slot(0).unwrap(); e.snapshot_slot(1).unwrap();
            let decode = [StepSeq {slot:0,tokens:&a[15..],start_pos:15,prev:&a[..15],all_logits:false},
                StepSeq {slot:1,tokens:&b[31..],start_pos:31,prev:&b[..31],all_logits:false}];
            e.forward_seqs(&decode,&StepOptions::default()).unwrap();
            let base = e.logits_to_host().unwrap();
            e.restore_slot(0).unwrap(); e.restore_slot(1).unwrap();
            e.snapshot_slot(0).unwrap(); e.snapshot_slot(1).unwrap();
            e.forward_seqs(&decode,&all).unwrap();
            let full = e.logits_to_host().unwrap();
            let mut syn = [0f32;2];
            e.workspace.as_ref().unwrap().syndrome0.copy_to_host_sync(0,&mut syn).unwrap();
            assert_ne!(syn[0],syn[1]);
            e.restore_slot(0).unwrap(); e.restore_slot(1).unwrap();
            let tau = (syn[0]+syn[1])*0.5;
            let out = e.forward_seqs(&decode,&StepOptions{tau_p1:tau,..all}).unwrap();
            let mixed = e.logits_to_host().unwrap();
            let width = arch.vocab_size;
            for i in 0..2 {
                let expected = if syn[i] <= tau { &base } else { &full };
                let counts = if syn[i] <= tau { [1,0,0] } else { [0,0,1] };
                assert_eq!(out.pass_counts[i],counts);
                assert_eq!(&mixed[i*width..(i+1)*width], &expected[i*width..(i+1)*width]);
            }
        }
    }
}
