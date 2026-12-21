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
use super::ncm::{NcmSidecar, ncm_sigmoid};
use super::ple::{EngramTable, PleGatherer, PleHasher};
use super::weights::{AttnWeights, DeviceLinear, DeviceVec, HcWeights, LayerWeights, Mixer, ModelWeights, MoeWeights};
use super::wsp::WspState;
use crate::cuda::ffi::{self, ZF_KV_BLOCK};
use crate::cuda::runtime::{
    Cublas, CudaGraph, DeviceBuffer, Event, GraphCaptureOutcome, PinnedBuffer, Stream,
    capture_graph_with_oom_recovery, kcheck, low_vram_headroom_warning, mem_info,
};
use crate::sampling::{MAX_DRAFT_TOPK, PenaltyEntry, sample_from_probs_with_u, topk_candidates_to_probs};
use crate::scheduler::batcher::{ConfidenceStats, DraftSampleParams, Fetch, ForwardOut, LogitsSource, ModelRunner, MtpSeq, NcmStepTelemetry, RowRequest, RowResult, SPEC_DRAFT, StepOptions, StepSeq};
use crate::scheduler::pool::PoolBackend;
use crate::scheduler::radix::CkptBackend;
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::PathBuf;
use std::ptr;

#[path = "spec_runtime.rs"]
mod spec_runtime;
pub use spec_runtime::{
    DFlash2AsyncForesightConfig, DFlash2AsyncForesightStats, DFlash2ForesightPrediction,
    DFlash2ForesightStateMachine, DFlash2ForesightTicket, DFlash2HybridSpecConfig,
    DFlash2HybridSpecStats, DFlash2MfPruneConfig, DFlash2MfPruneStats, Exp01PromptEntry,
    Exp01TraceRecord, SpecBenchMetrics, build_exp01_trace_records,
    dflash2_apply_mf_prune_and_foresight, dflash2_apply_verify_width_and_foresight,
    dflash2_hybridspec_optimal_width, dflash2_mf_prune_length, dflash2_predict_foresight_anchor,
    parse_prompts_jsonl_str,
};
macro_rules! k {
    ($call:ident ( $($arg:expr),* $(,)? )) => {
        kcheck(unsafe { ffi::$call($($arg),*) }, stringify!($call))?
    };
}

/// Maximum sliding window (in tokens) for the 1 MTP draft layer's KV cache.
/// Bounds MTP KV VRAM to ~7.8 MiB/seq in SealKV-3 even at 1M context while preserving exact parity
/// for `<= 16384` (plus permanent FP16 BOS sink `blk == 0` beyond the sliding window).
pub const MTP_KV_WINDOW: usize = 16384;

/// KV cache element format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvDtype {
    F16,
    Q8,
    Q4,
    SealKv3,
    SealKv2,
    SealKv4,
    SealKv2Qjl,
    SealKv25Polar,
}

impl KvDtype {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "f16" | "fp16" => Some(Self::F16),
            "q8" | "int8" => Some(Self::Q8),
            "q4" | "int4" => Some(Self::Q4),
            "sealkv3" | "seal3" => Some(Self::SealKv3),
            "sealkv2" | "seal2" => Some(Self::SealKv2),
            "sealkv4" | "seal4" | "sealkv4_nvfp4" | "k4v2" => Some(Self::SealKv4),
            "sealkv2_qjl" | "sealkv2-qjl" | "turboquant" | "tq2" => Some(Self::SealKv2Qjl),
            "sealkv25_polar" | "sealkv25-polar" | "sealkv2_5" | "sealkv2.5" | "sealkv25" | "polarqjl" => Some(Self::SealKv25Polar),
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
            Self::SealKv4 => ffi::ZF_KV_SEALKV4,
            Self::SealKv2Qjl => ffi::ZF_KV_SEALKV2_QJL,
            Self::SealKv25Polar => ffi::ZF_KV_SEALKV25_POLAR,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
            Self::SealKv3 => "sealkv3",
            Self::SealKv2 => "sealkv2",
            Self::SealKv4 => "sealkv4",
            Self::SealKv2Qjl => "sealkv2_qjl",
            Self::SealKv25Polar => "sealkv25_polar",
        }
    }
    pub fn is_sealkv(self) -> bool {
        matches!(self, Self::SealKv3 | Self::SealKv2 | Self::SealKv4 | Self::SealKv2Qjl | Self::SealKv25Polar)
    }
}


/// Exact device-memory breakdown matching `Engine::load`.
#[derive(Debug, Clone, Copy)]
pub struct VramEstimate {
    pub weights_bytes: usize,
    pub trunk_kv_bytes: usize,
    pub trunk_idx_pool_bytes: usize,
    pub mtp_kv_bytes: usize,
    pub aux_kv_bytes: usize,
    pub kv_bytes: usize,
    pub slot_state_bytes: usize,
    pub recurrent_and_ckpt_bytes: usize,
    pub scratch_bytes: usize,
    pub total_bytes: usize,
}

impl EngineConfig {
    /// Compute the exact VRAM footprint `Engine::load` allocates for `(arch, loop_cfg, weights_bytes)`.
    pub fn estimate_vram(&self, arch: &ArchConfig, loop_cfg: Option<&LoopConfig>, weights_bytes: usize) -> VramEstimate {
        let lp_owned = if self.disable_loop {
            None
        } else {
            loop_cfg.cloned().map(|mut l| {
                if self.flashloop.shares_base_kv() {
                    l.flashloop_share_base_kv = true;
                }
                l
            })
        };
        let lp = lp_owned.as_ref();
        let slots = SlotMap::new(arch, lp);
        let (tm, bm, rm) = (self.max_tokens, self.max_seqs, self.max_logit_rows);
        let total_slots = bm + usize::from(self.aux_slot);
        let max_blocks = self.max_seq_len.div_ceil(ZF_KV_BLOCK);
        let n_blocks = self.kv_pool_tokens.div_ceil(ZF_KV_BLOCK).max(max_blocks).max(64);
        let n_aux_blocks = if self.aux_slot && self.aux_kv_tokens > 0 {
            self.aux_kv_tokens.div_ceil(ZF_KV_BLOCK)
        } else {
            0
        };
        let mtp_window_blocks = self.max_seq_len.min(MTP_KV_WINDOW).div_ceil(ZF_KV_BLOCK).max(1);
        let mtp_n_blocks = bm * mtp_window_blocks;
        let k_blk_bytes = unsafe { ffi::zf_kv_k_block_bytes(self.kv_dtype.code(), arch.head_dim as i32) };
        let v_blk_bytes = unsafe { ffi::zf_kv_v_block_bytes(self.kv_dtype.code(), arch.head_dim as i32) };
        let idx_row_bytes = unsafe { ffi::zf_idx_pool_row_bytes(arch.indexer_head_dim as i32) };
        let pools_per_block = ZF_KV_BLOCK / arch.indexer_compress_ratio;

        let n_trunk_kv = slots.n_trunk_kv_layers();
        let trunk_kv_bytes = n_trunk_kv * n_blocks * arch.num_kv_heads * (k_blk_bytes + v_blk_bytes);
        let trunk_idx_pool_bytes = n_trunk_kv * n_blocks * pools_per_block * idx_row_bytes;
        let mtp_kv_bytes = if slots.mtp_kv_layer().is_some() {
            mtp_n_blocks * (arch.num_kv_heads * (k_blk_bytes + v_blk_bytes) + pools_per_block * idx_row_bytes)
        } else {
            0
        };
        let aux_kv_bytes = n_trunk_kv
            * n_aux_blocks
            * (arch.num_kv_heads * (k_blk_bytes + v_blk_bytes) + pools_per_block * idx_row_bytes);
        let kv_bytes = trunk_kv_bytes + trunk_idx_pool_bytes + mtp_kv_bytes + aux_kv_bytes;

        let max_loops = lp.map_or(1, |l| l.max_loops);
        let schedules: Vec<_> = (1..=max_loops).map(|r| layer_schedule(arch, lp, r)).collect();
        let save_prefixes = self.spec_snapshots && self.spec_prefixes && schedules.iter().any(|steps| !steps.iter().any(|s| s.cram_after));
        let hcd = arch.hc_dim();
        let ssm_stride = arch.linear_v_heads * arch.linear_k_dim * arch.linear_v_dim * 4;
        let conv_stride = (arch.conv_kernel - 1) * arch.gdn_conv_dim() * 4;
        let ple_stride = arch.ple.as_ref().map_or(0, |g| g.conv_history() * hcd * 4);
        let idx_tail_stride = (arch.indexer_compress_ratio - 1) * arch.indexer_head_dim * 4;
        let sealkv_stage_stride = if self.kv_dtype.is_sealkv() { 2 * ZF_KV_BLOCK * arch.num_kv_heads * arch.head_dim * 2 } else { 0 };
        let sealkv_tail_blocks = parse_sealkv_tail_blocks_env(
            self.kv_dtype,
            std::env::var("ZINFER_SEALKV_TAIL_BLOCKS").ok().as_deref(),
        );
        let sealkv_tail_stride = sealkv_stage_stride * sealkv_tail_blocks;
        let n_kv = slots.n_kv_cache_layers();
        let slot_state_bytes = slots.n_gdn_cache_layers() * (ssm_stride + conv_stride)
            + ple_stride
            + n_kv * idx_tail_stride
            + n_kv * (sealkv_stage_stride + sealkv_tail_stride);
        // Exact rank-1 GDN prefix footprint (dk == dv == 128 allocates 1*bm*ssm_stride + rank-1 log,
        // NOT bm*spec_draft*ssm_stride). `aux_slot` carries ZERO snapshots, prefixes, or undo arenas.
        let use_rank1_gdn = arch.linear_k_dim == 128 && arch.linear_v_dim == 128;
        let prefix_bytes = if save_prefixes {
            let gdn_ssm_prefix = if use_rank1_gdn {
                slots.n_gdn_cache_layers() * (bm * ssm_stride + bm * self.spec_draft * arch.linear_v_heads * 260 * 4)
            } else {
                slots.n_gdn_cache_layers() * bm * self.spec_draft * ssm_stride
            };
            let other_prefix = bm
                * self.spec_draft
                * (slots.n_gdn_cache_layers() * conv_stride
                    + ple_stride
                    + n_trunk_kv * idx_tail_stride
                    + n_trunk_kv * sealkv_tail_stride);
            gdn_ssm_prefix + other_prefix
        } else {
            0
        };
        let recurrent_and_ckpt_bytes = (total_slots + self.gpu_ckpts + if self.spec_snapshots { bm } else { 0 }) * slot_state_bytes
            + prefix_bytes
            + bm * cache_undo_bytes(arch, self.kv_dtype, if self.spec_snapshots { n_trunk_kv } else { 0 }, false, self.spec_draft, sealkv_tail_blocks)
            + bm * cache_undo_bytes(arch, self.kv_dtype, usize::from(slots.mtp_kv_layer().is_some()), true, self.spec_draft, sealkv_tail_blocks);
        let d = arch.hidden_size;
        let lo_cols = super::weights::hc_down_padded_rows(arch.hc_low_rank + arch.hc_count);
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
            + (total_slots * idx_tail_stride).max(4)
            + (total_slots * sealkv_stage_stride).max(4)
            + (total_slots * sealkv_tail_stride).max(4)
            + total_slots * max_blocks * 4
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
            aux_kv_bytes,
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
    /// GPU recurrent checkpoints (0 = direct-to-CPU checkpoints, zero GPU ckpt VRAM).
    pub gpu_ckpts: usize,
    pub cpu_ckpts: usize,
    /// Allocate a dedicated uncacheable auxiliary slot (`slot_id = max_seqs`) for 5-in-1 endpoints
    /// (`/v1/embeddings`, `/v1/rerank`, `/v1/spotlight`, `/v1/decisions`, probes, plugins) so
    /// auxiliary calls NEVER evict chat Radix KV. Adds only `+1 * slot_state_bytes` (zero snapshots/prefixes/undo).
    pub aux_slot: bool,
    /// Dedicated KV token capacity reserved for `aux_slot` (default 8192 tokens; ~3.5 MiB in SealKV3).
    pub aux_kv_tokens: usize,
    /// Allocate per-slot recurrent snapshots (required for MTP / LoopMax speculation).
    pub spec_snapshots: bool,
    /// Allocate per-slot intermediate prefix buffers for zero-rerun rejection rollback.
    /// Disabling saves ~72.56 MiB/stream (rank-1 GDN) while keeping batched MTP verify via snapshot+replay.
    pub spec_prefixes: bool,
    /// Maximum speculative draft tokens per verify round (default 3, up to 7 for MTP-7 / N=8).
    pub spec_draft: usize,
    pub cuda_graphs: bool,
    /// Ignore loop sidecars and run the plain stack (parity / ablation).
    pub disable_loop: bool,
    pub tau_p1: f32,
    pub tau_p2: f32,
    /// Optional runtime fused BF16 DoRA / LoRA delta sidecar `.safetensors` (250 dense linears only, 0 NVFP4 expert touch).
    pub dora_delta: Option<PathBuf>,
    /// Brief 12 #1 (`DLoop` `arXiv:2610.07659`): max confidence-gated DFlash-2 refinement passes (`1..=3`, default `1` = off).
    pub dloop_passes: usize,
    /// Brief 12 #1 (`DLoop`): summed log-prob confidence gate threshold (`<= gate` triggers extra refinement pass; default `-0.5`).
    pub dloop_gate: f32,
    /// Brief 12 #1 (`DDTree`): candidate tree branches per step (`1..=4`, default `1` = linear chain).
    pub ddtree_branches: usize,
    /// Brief 12 #4 (`KV-Surgeon` `arXiv:2610.25933`): optional offline compacted pinned-prefix `.safetensors` sidecar for 12-16 GB Preset A.
    pub kv_surgeon_sidecar: Option<PathBuf>,
    /// Mission #10 (10a): Zero Entropy Speculative Decoding (`arXiv:2612.25280`) coupled-randomness verification.
    pub zero_entropy_spec: bool,
    /// Mission #12 (`Hua-JetFlash`): `JetSpec` + `JetSpec++` tree-causal DFlash-2 + Jacobi + foresight config.
    pub jetflash: super::jetflash::JetFlashConfig,
    /// Mission #13 (`Hua-HyperSpec`): `LoopMax` two-stage verify + `DNeo` MoFA/rejection memory + `DSpine` bridge config.
    pub hyperspec: super::hyperspec::HyperSpecConfig,
    /// Mission #13 (`LoopMax` Profile A `<120 MB`): optional `CopiedAttention` shared-backbone self-drafter path.
    pub loopmax_drafter: Option<PathBuf>,
    /// Mission #28: optional RadixArk DFlash-2 drafter directory or `model.safetensors` (`--dflash2-dir`).
    pub dflash2_dir: Option<PathBuf>,
    /// Mission #10 (10c): FlashLoop (`arXiv:2609.29812`) training-free cross-loop token/KV sparsity configuration.
    pub flashloop: super::loopres::FlashLoopConfig,
    /// Mission #22: Enable LoopRes-v2 `preview_p1` hard-gated early-exit pass skipping (default `true`;
    /// skips Pass `r >= 2` when all tokens in the step have `dg_g < tau_loop[r - 2]`).
    pub loopres_early_exit: bool,
    /// Mission #11 (11b): Adaptive halt probe backend (`lite` = LiTe linear probe `arXiv:2612.12575`, `ebm` = Concept-CRAM EBM).
    pub halt_probe: super::loopres::HaltProbeKind,
    /// Mission #11 (11b): Optional path to a calibrated `LiTeHaltProbe` (`.json` `lite_halt_probe_v1` or `.safetensors`).
    pub lite_halt_probe: Option<PathBuf>,
    /// Mission #11 (11c): Enable Coda (`arXiv:2612.22688`) hierarchical GPU<->Host-RAM KV offloading (0 extra GPU VRAM).
    pub coda_kv_offload: bool,
    /// Mission #11 (11c): Pinned Host-RAM budget (GiB) reserved for Coda lossless KV offloading (`0.0` when disabled).
    pub coda_host_gib: f64,
    /// Mission #19: Allocate `embed_tokens` in zero-copy pinned host memory (`cudaHostAllocMapped`, `0` GPU VRAM).
    pub embed_host_pinned: bool,
    /// Mission #19: Offload routed MoE expert stacks exceeding `resident_experts_gib` to zero-copy pinned host memory.
    pub expert_host_offload: bool,
    /// Mission #19: GPU VRAM budget (GiB) for GPU-resident routed expert layers when `expert_host_offload == true`.
    pub resident_experts_gib: f64,
    /// Mission #19: Whether to load `mtp.layer` weights & MTP KV (default `true`; `false` on P4 recipes with `spec_mode != mtp|amtp`).
    pub load_mtp: bool,
    /// Optional Stage-2 NCM latent thinking sidecar `.safetensors` file or directory.
    pub ncm_sidecar: Option<PathBuf>,
    /// Optional runtime overrides for Concept-CRAM damped Potts relaxation.
    pub ncm_cram: super::ncm::NcmCramOverrides,
    /// Optional Clef-2 JointSchemaHead decision sidecar directory or `.safetensors` file.
    pub decision_sidecar: Option<PathBuf>,
    /// Optional JSON calibrated head-weight profile for Zero-Decode Spotlight.
    pub spotlight_profile: Option<PathBuf>,
    /// Optional frozen-backbone contrastive embedding projector sidecar (`.safetensors` or dir).
    pub embed_sidecar: Option<PathBuf>,
    /// Mission #53: Optional native WAM v2.6 / V-JEPA 2 action predictor sidecar (`.safetensors` or dir, `None` -> 0 B VRAM).
    pub action_predictor: Option<PathBuf>,

    /// Optional C ABI zero-decode plugins `(so_path, optional_config_json)` loaded into the GPU worker.
    pub plugins: Vec<(PathBuf, Option<String>)>,
    /// Mission #30: Enable zero-overhead host-EMA adaptive DFlash-2 draft length (`[4, 5, 6, 8]`).
    pub spec_adaptive_k: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        let spec_draft = std::env::var("ZINFER_SPEC_DRAFT").ok().and_then(|v| v.parse().ok()).unwrap_or(SPEC_DRAFT).clamp(1, 7);
        Self {
            max_seqs: 8,
            max_seq_len: 131_072,
            max_tokens: 512,
            max_logit_rows: 64,
            kv_dtype: KvDtype::Q8,
            kv_pool_tokens: 262_144,
            gpu_ckpts: 4,
            cpu_ckpts: 16,
            aux_slot: true,
            aux_kv_tokens: 8_192,
            spec_snapshots: true,
            spec_prefixes: true,
            spec_draft,
            cuda_graphs: true,
            disable_loop: false,
            tau_p1: super::workspace::TAU_P1,
            tau_p2: super::workspace::TAU_P2,
            dora_delta: None,
            dloop_passes: 1,
            dloop_gate: -0.5,
            ddtree_branches: 1,
            kv_surgeon_sidecar: None,
            zero_entropy_spec: false,
            jetflash: super::jetflash::JetFlashConfig::default(),
            hyperspec: super::hyperspec::HyperSpecConfig::default(),
            loopmax_drafter: None,
            dflash2_dir: None,
            flashloop: super::loopres::FlashLoopConfig::default(),
            loopres_early_exit: true,
            halt_probe: super::loopres::HaltProbeKind::Lite,
            lite_halt_probe: None,
            coda_kv_offload: false,
            coda_host_gib: 0.0,
            embed_host_pinned: false,
            expert_host_offload: false,
            resident_experts_gib: 0.0,
            load_mtp: true,
            ncm_sidecar: None,
            ncm_cram: super::ncm::NcmCramOverrides::default(),
            decision_sidecar: None,
            spotlight_profile: None,
            embed_sidecar: None,
            action_predictor: None,
            plugins: Vec::new(),
            spec_adaptive_k: false,
        }
    }
}

/// Active per-chunk Spotlight attention/QSA capture configuration passed only during zero-decode passes.
struct SpotlightCapture<'a> {
    slot: usize,
    chunk_start_pos: usize,
    q_row_start: usize,
    n_q: usize,
    q_total: usize,
    ctx_start: usize,
    ctx_end: usize,
    stop_layer: usize,
    skip_stop_tail: bool,
    attn_weights_dev: &'a HashMap<usize, DeviceBuffer>,
    qsa_weights: &'a std::collections::BTreeMap<usize, f32>,
    out_scores_dev: *mut f32,
    per_head_dev: Option<&'a mut std::collections::BTreeMap<usize, DeviceBuffer>>,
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
    next_pos: usize,
    window_cap: usize,
    may_overlap: bool,
    snapshot: bool,
}

/// Mission #63 Bug 1 Fix: Exact speculative cache journal sizing accounting for multi-block SealKV
/// FP16 tail rings (`sealkv_tail_blocks`, e.g. `4` for `SealKv2Qjl`/`SealKv25Polar` or custom
/// `ZINFER_SEALKV_TAIL_BLOCKS`). MTP staging backs up `1` sink block (`2 * ZF_KV_BLOCK * fp16`)
/// plus `sealkv_tail_blocks` tail blocks (`2 * sealkv_tail_blocks * ZF_KV_BLOCK * fp16`), totaling
/// `2 * (1 + sealkv_tail_blocks) * ZF_KV_BLOCK * fp16` bytes per layer.
pub(crate) fn cache_undo_bytes_for_window_with_tail_blocks(
    a: &ArchConfig,
    dtype: KvDtype,
    layers: usize,
    mtp: bool,
    window: usize,
    sealkv_tail_blocks: usize,
) -> usize {
    let window = window.max(1);
    let ratio = a.indexer_compress_ratio;
    let idx = unsafe { ffi::zf_idx_pool_row_bytes(a.indexer_head_dim as i32) };
    let kv = a.num_kv_heads * unsafe {
        ffi::zf_kv_k_block_bytes(dtype.code(), a.head_dim as i32) + ffi::zf_kv_v_block_bytes(dtype.code(), a.head_dim as i32)
    };
    let fp16 = a.kv_dim() * 2;
    // A contiguous window of `W` positions can cross up to `ceil(W / ZF_KV_BLOCK)` SealKV block
    // boundaries (`row == ZF_KV_BLOCK - 1`); for `W <= ZF_KV_BLOCK` (`16`) this equals `1 * kv` (0 B delta).
    let sealkv_blks = window.div_ceil(ZF_KV_BLOCK);
    let cache = if dtype.is_sealkv() {
        sealkv_blks * kv + window * 2 * fp16
    } else {
        window * kv / ZF_KV_BLOCK
    };
    let tail_blks = sealkv_tail_blocks.max(1);
    let staging = if mtp {
        (ratio - 1) * a.indexer_head_dim * 4
            + if dtype.is_sealkv() { 2 * (1 + tail_blks) * ZF_KV_BLOCK * fp16 } else { 0 }
    } else {
        0
    };
    layers * (cache + window.div_ceil(ratio) * idx + staging)
}

#[cfg(test)]
pub(crate) fn cache_undo_bytes_for_window(
    a: &ArchConfig,
    dtype: KvDtype,
    layers: usize,
    mtp: bool,
    window: usize,
) -> usize {
    let default_tail = parse_sealkv_tail_blocks_env(dtype, None);
    cache_undo_bytes_for_window_with_tail_blocks(a, dtype, layers, mtp, window, default_tail)
}

fn cache_undo_bytes(
    a: &ArchConfig,
    dtype: KvDtype,
    layers: usize,
    mtp: bool,
    spec_draft: usize,
    sealkv_tail_blocks: usize,
) -> usize {
    cache_undo_bytes_for_window_with_tail_blocks(a, dtype, layers, mtp, spec_draft + 1, sealkv_tail_blocks)
}

/// Mission #64 Bug #1 Fix: Compute `max_logit_rows` so `serve` with `--dflash2-dir` always
/// provisions enough logit rows for full 16-token DFlash-2 verify blocks (`>= 16` for `max_seqs=1`,
/// `>= 32` for `max_seqs>=2`), while changing `0 B` when no DFlash-2 drafter is configured.
pub fn dflash2_required_logit_rows(
    max_seqs: usize,
    spec_draft: usize,
    max_tokens: usize,
    has_dflash2: bool,
) -> usize {
    let base = max_seqs.saturating_mul(spec_draft.saturating_add(1));
    let min_dflash2 = if has_dflash2 {
        max_seqs.min(2).max(1).saturating_mul(16)
    } else {
        0
    };
    base.max(min_dflash2).min(max_tokens).max(1)
}

impl CacheUndo {
    fn new(bytes: usize, window_cap: usize) -> Result<Self> {
        Ok(Self { data: Some(DeviceBuffer::alloc(bytes)?), window_cap, ..Self::default() })
    }

    fn clear(&mut self) {
        self.spans.clear();
        self.used = 0;
        self.base = None;
        self.next_pos = 0;
        self.may_overlap = false;
        self.snapshot = false;
    }
}

#[derive(Clone, Copy)]
enum KvRoundMode {
    Commit,
    Preview,
    /// Mission #52 P0: Read-only Pass `r >= 2` under `LoopRes-v2 cache_policy = "preview_p1"`.
    /// Never mutates Pass 1 GDN/KV/idx state; reads Pass 1 pre-token prefix `(conv, S, KV)`
    /// plus Pass `r`'s current token `t`.
    PreviewP1 {
        base_gdn: Option<usize>,
        pre_gdn: Option<usize>,
    },
    EarlyExitFirst,
    EarlyExitNext,
    WorkspacePreview,
}
/// One per-slot recurrent region: `pool` holds `pool_slots` consecutive `stride`-byte states,
/// while `prefixes`/`rank1` hold only `prefix_slots` (chat slots; `aux_slot` never speculates).
struct RecurrentRegion {
    pool: DeviceBuffer,
    stride: usize,
    /// Proper verification prefixes indexed by [slot][accepted draft count][state],
    /// or single pre-step S_0 copy [slot][state] when `rank1` is Some.
    prefixes: Option<DeviceBuffer>,
    /// Optional rank-1 update log [slot][step][Hv][260] for dk==dv==128 GDN states.
    rank1: Option<DeviceBuffer>,
}

impl RecurrentRegion {
    fn new(pool_slots: usize, prefix_slots: usize, stride: usize, save_prefixes: bool, spec_draft: usize, stream: &Stream) -> Result<Self> {
        Ok(Self {
            pool: DeviceBuffer::zeroed(pool_slots * stride, stream)?,
            stride,
            prefixes: if save_prefixes { Some(DeviceBuffer::alloc(prefix_slots * spec_draft * stride)?) } else { None },
            rank1: None,
        })
    }

    fn new_gdn_rank1(pool_slots: usize, prefix_slots: usize, stride: usize, hv: usize, save_prefixes: bool, spec_draft: usize, stream: &Stream) -> Result<Self> {
        Ok(Self {
            pool: DeviceBuffer::zeroed(pool_slots * stride, stream)?,
            stride,
            prefixes: if save_prefixes { Some(DeviceBuffer::alloc(prefix_slots * stride)?) } else { None },
            rank1: if save_prefixes { Some(DeviceBuffer::alloc(prefix_slots * spec_draft * hv * 260 * 4)?) } else { None },
        })
    }

    fn prefix_ptr(&self, save: bool) -> *mut f32 {
        if save { self.prefixes.as_ref().expect("prefix arena").as_ptr() } else { ptr::null_mut() }
    }

    fn rank1_ptr(&self, save: bool) -> *mut f32 {
        if save { self.rank1.as_ref().map_or(ptr::null_mut(), |b| b.as_ptr()) } else { ptr::null_mut() }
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
        let len = 7 * tm + 2 * bm + 1 + rm;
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
    fn prepare(&mut self, tag: &str) -> Result<()> {
        if self.pending {
            self.upload_done.synchronize().with_context(|| format!("meta.prepare({tag})"))?;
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

pub const MAX_SOFT_K: usize = 16;

/// Device pointers + sizes of the forward being enqueued.
pub(crate) const QSA_MT_ATTN_MIN_KV_LEN: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QsaMtAttnMode {
    Off,
    Auto,
    Force,
}

impl QsaMtAttnMode {
    pub(crate) fn parse(val: Option<&str>) -> Self {
        let Some(raw) = val else { return Self::Auto };
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => Self::Off,
            "1" | "force" | "on" | "true" | "yes" => Self::Force,
            "" | "auto" => Self::Auto,
            _ => Self::Auto,
        }
    }
}

pub(crate) fn parse_env_bool_flag(val: Option<&str>, default: bool) -> bool {
    let Some(raw) = val else { return default };
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "false" | "no" => false,
        "1" | "on" | "true" | "yes" => true,
        _ => default,
    }
}

/// Mission #42: Default ReplaySSM (`arXiv:2610.13778`) per-slot deferred rank-1 ring capacity (`L = 16`).
pub const REPLAY_SSM_RING_CAP: usize = 16;

/// Mission #42: Parse `ZINFER_GDN_TREEWY` mode (`0` = M38 chunk-8 baseline [default], `1` = TreeWY
/// compact-WY ping-pong verify + 1-barrier WY rollback, `2` = ReplaySSM output-only verify + `L=16`
/// deferred rank-1 ring + O(1) rollback + 1-barrier in-place flush).
pub fn parse_gdn_treewy_mode(val: Option<&str>) -> i32 {
    let Some(raw) = val else { return 0 };
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | "0" | "off" | "false" | "no" => 0,
        "1" | "on" | "true" | "yes" | "treewy" | "wy" => 1,
        "2" | "replay" | "replayssm" | "replay_ssm" => 2,
        other => other.parse::<i32>().unwrap_or(0).clamp(0, 2),
    }
}

#[derive(Clone, Copy)]
struct Fwd {
    t: usize,
    b: usize,
    rows: usize,
    max_len: usize,
    max_pos: usize,
    tokens: *const i32,
    token_seq: *const i32,
    token_slot: *const i32,
    positions: *const i32,
    rope_positions: *const i32,
    slot_mapping: *const i32,
    cu: *const i32,
    slot_ids: *const i32,
    logit_rows: *const i32,
    src_rows: *const i32,
    use_select: bool,
    save_spec_prefixes: bool,
    preview_p1_batched: bool,
    gdn_replay_ssm: bool,
    tree_parent_idx: *const i32,
    tree_parent_stride: i32,
    soft_k: usize,
    ncm_active: bool,
    pos_3d: *const i32,
    mm_rows: *const i32,
    mm_embeds: *const u16,
    n_mm: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct GraphKey {
    b: usize,
    t: usize,
    rows: usize,
    multi_tok: bool,
    num_loops: usize,
    halt_soft: bool,
    use_select: bool,
    use_qsa_mt_attn: bool,
    save_spec_prefixes: bool,
    preview_p1_batched: bool,
    gdn_replay_ssm: bool,
    soft_k: usize,
    ncm_active: bool,
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MtpGraphKey {
    b: usize,
    t: usize,
    from_main: bool,
    use_select: bool,
    multi_tok: bool,
    topk_k: u8,
    n_tile: u16,
    tile_ids_ptr: usize,
}
const MAX_MTP_SPEC_DRAFT_K: usize = 16;
const MAX_MTP_SPEC_TOPK: usize = 32;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MtpExtendDraftGraphKey {
    t: usize,
    ext_use_select: bool,
    step_use_select: bool,
    multi_tok: bool,
    slot: u16,
    draft_k: u8,
    k: u8,
    n_tile: u16,
    use_fused_lm_topk: bool,
    seal: bool,
    tile_ids_ptr: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MtpDraftChainGraphKey {
    draft_k: u8,
    k: u8,
    n_tile: u16,
    use_select: bool,
    use_fused_lm_topk: bool,
    tile_ids_ptr: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MtpVerifyGraphKey {
    t: usize,
    use_select: bool,
    use_qsa_mt_attn: bool,
    save_spec_prefixes: bool,
    gdn_replay_ssm: bool,
    k: u8,
    n_tile: u16,
    draft_k_stride: u8,
    use_fp8_scaled_topk: bool,
    tile_ids_ptr: usize,
}

/// Fixed-address GPU staging for single-sequence lossless stochastic MTP drafting
/// (`mtp_extend_and_draft_sampled_single`) and in-graph verify (`mtp_verify_sampled_single`).
/// Allocated lazily once on first use so graph-captured device pointers stay invariant.
struct MtpSpecGpuBufs {
    draft_toks_h: PinnedBuffer<i32>,
    draft_toks_d: DeviceBuffer,
    draft_ids_h: PinnedBuffer<i32>,
    draft_ids_d: DeviceBuffer,
    draft_probs_h: PinnedBuffer<f32>,
    draft_probs_d: DeviceBuffer,
    params_f_h: PinnedBuffer<f32>,
    params_f_d: DeviceBuffer,
    params_i_h: PinnedBuffer<i32>,
    params_i_d: DeviceBuffer,
    /// Mission #34: Dedicated 11-int single-token MTP step metadata (`c=1`) so the fused
    /// extend + `j=1..draft_k` chain executes in ONE single CUDA graph with zero mid-draft CPU sync.
    step_meta_h: PinnedBuffer<i32>,
    step_meta_d: DeviceBuffer,
    /// Mission #34: Fixed-address per-slot backup slices for `idx_tail` / `sealkv_sink` /
    /// `sealkv_tail` so speculative MTP staging rollback runs directly inside the fused CUDA graph.
    mtp_idx_tail_bak: Option<DeviceBuffer>,
    mtp_sink_bak: Option<DeviceBuffer>,
    mtp_tail_bak: Option<DeviceBuffer>,
    verify_meta_h: PinnedBuffer<ffi::ZfMtpVerifyMeta>,
    verify_meta_d: DeviceBuffer,
    verify_out_h: PinnedBuffer<i32>,
    verify_out_d: DeviceBuffer,
    last_draft_k: usize,
    last_k: usize,
}

impl MtpSpecGpuBufs {
    fn alloc(idx_tail_stride: usize, sink_stride: usize, tail_stride: usize) -> Result<Self> {
        let dk = MAX_MTP_SPEC_DRAFT_K;
        let k = MAX_MTP_SPEC_TOPK;
        Ok(Self {
            draft_toks_h: PinnedBuffer::new(dk)?,
            draft_toks_d: DeviceBuffer::alloc(dk * 4)?,
            draft_ids_h: PinnedBuffer::new(dk * k)?,
            draft_ids_d: DeviceBuffer::alloc(dk * k * 4)?,
            draft_probs_h: PinnedBuffer::new(dk * k)?,
            draft_probs_d: DeviceBuffer::alloc(dk * k * 4)?,
            params_f_h: PinnedBuffer::new(3 + dk)?,
            params_f_d: DeviceBuffer::alloc((3 + dk) * 4)?,
            params_i_h: PinnedBuffer::new(1)?,
            params_i_d: DeviceBuffer::alloc(4)?,
            step_meta_h: PinnedBuffer::new(16)?,
            step_meta_d: DeviceBuffer::alloc(16 * 4)?,
            mtp_idx_tail_bak: (idx_tail_stride > 0).then(|| DeviceBuffer::alloc(idx_tail_stride)).transpose()?,
            mtp_sink_bak: (sink_stride > 0).then(|| DeviceBuffer::alloc(sink_stride)).transpose()?,
            mtp_tail_bak: (tail_stride > 0).then(|| DeviceBuffer::alloc(tail_stride)).transpose()?,
            verify_meta_h: PinnedBuffer::new(1)?,
            verify_meta_d: DeviceBuffer::alloc(std::mem::size_of::<ffi::ZfMtpVerifyMeta>())?,
            verify_out_h: PinnedBuffer::new(2)?,
            verify_out_d: DeviceBuffer::alloc(8)?,
            last_draft_k: 0,
            last_k: 0,
        })
    }
}

const MAX_MTP_BATCH_B: usize = 8;
const MAX_MTP_BATCH_DRAFT_K: usize = 8;

/// Mission #40: CUDA graph key for batched GPU-resident lossless stochastic MTP verify
/// (`mtp_verify_sampled_batch`, Harbor `B = 1..=8`).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MtpBatchVerifyGraphKey {
    b: u8,
    t: usize,
    max_rows_per_seq: u8,
    use_select: bool,
    use_qsa_mt_attn: bool,
    save_spec_prefixes: bool,
    gdn_replay_ssm: bool,
    k: u8,
    n_tile: u16,
    draft_seq_tok_stride: u8,
    draft_k_stride: u8,
    use_fp8_scaled_topk: bool,
    tile_ids_ptr: usize,
}

/// Mission #40: Fixed-address GPU staging for batched (`B = 1..=8`) GPU-resident MTP drafting
/// (`mtp_extend_and_draft_sampled_batch`) and single-graph stochastic verify (`mtp_verify_sampled_batch`).
/// Keeps `draft_ids` / `draft_probs` strictly GPU-resident across draft -> verify (~20 KiB VRAM).
struct MtpBatchSpecGpuBufs {
    draft_toks_h: PinnedBuffer<i32>,
    draft_toks_d: DeviceBuffer,
    step_toks_d: DeviceBuffer,
    draft_ids_h: PinnedBuffer<i32>,
    draft_ids_d: DeviceBuffer,
    draft_probs_h: PinnedBuffer<f32>,
    draft_probs_d: DeviceBuffer,
    params_f_h: PinnedBuffer<f32>,
    params_f_d: DeviceBuffer,
    params_i_h: PinnedBuffer<i32>,
    params_i_d: DeviceBuffer,
    row_offsets_h: PinnedBuffer<i32>,
    row_offsets_d: DeviceBuffer,
    verify_meta_h: PinnedBuffer<ffi::ZfMtpVerifyMeta>,
    verify_meta_d: DeviceBuffer,
    verify_out_h: PinnedBuffer<i32>,
    verify_out_d: DeviceBuffer,
    last_b: usize,
    last_draft_k: usize,
    last_k: usize,
}

impl MtpBatchSpecGpuBufs {
    fn alloc() -> Result<Self> {
        let b = MAX_MTP_BATCH_B;
        let dk = MAX_MTP_BATCH_DRAFT_K;
        let k = MAX_MTP_SPEC_TOPK;
        Ok(Self {
            draft_toks_h: PinnedBuffer::new(b * dk)?,
            draft_toks_d: DeviceBuffer::alloc(b * dk * 4)?,
            step_toks_d: DeviceBuffer::alloc(b * 4)?,
            draft_ids_h: PinnedBuffer::new(b * dk * k)?,
            draft_ids_d: DeviceBuffer::alloc(b * dk * k * 4)?,
            draft_probs_h: PinnedBuffer::new(b * dk * k)?,
            draft_probs_d: DeviceBuffer::alloc(b * dk * k * 4)?,
            params_f_h: PinnedBuffer::new((3 + dk) * b)?,
            params_f_d: DeviceBuffer::alloc((3 + dk) * b * 4)?,
            params_i_h: PinnedBuffer::new(b)?,
            params_i_d: DeviceBuffer::alloc(b * 4)?,
            row_offsets_h: PinnedBuffer::new(b + 1)?,
            row_offsets_d: DeviceBuffer::alloc((b + 1) * 4)?,
            verify_meta_h: PinnedBuffer::new(b)?,
            verify_meta_d: DeviceBuffer::alloc(b * std::mem::size_of::<ffi::ZfMtpVerifyMeta>())?,
            verify_out_h: PinnedBuffer::new(2 * b)?,
            verify_out_d: DeviceBuffer::alloc(2 * b * 4)?,
            last_b: 0,
            last_draft_k: 0,
            last_k: 0,
        })
    }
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
    last_hidden: DeviceBuffer,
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
    x_bf16: DeviceBuffer,
    x_fp8: DeviceBuffer,
    x_fp8_scales: DeviceBuffer,
    x_nvfp4_sf: DeviceBuffer,
    moe_u_exp: DeviceBuffer,
    moe_u_off: DeviceBuffer,
    moe_u_cnt: DeviceBuffer,
    moe_u_pairs: DeviceBuffer,
    moe_u_num: DeviceBuffer,
    moe_act_h2: DeviceBuffer,
    moe_act_scales: DeviceBuffer,
    moe_act_sf: DeviceBuffer,
    dora_tmp_f32: DeviceBuffer,
    dora_tmp_bf16: DeviceBuffer,
}
fn f32buf(n: usize) -> Result<DeviceBuffer> {
    DeviceBuffer::alloc(n.max(1) * 4)
}

/// Device + pinned staging for logits post-processing (grown on demand).
#[derive(Default)]
struct PostBufs {
    cap_pen: usize,
    cap_rows: usize,
    row_ids: Option<(PinnedBuffer<i32>, DeviceBuffer)>,
    pen_ids: Option<(PinnedBuffer<i32>, DeviceBuffer)>,
    pen_mul: Option<(PinnedBuffer<f32>, DeviceBuffer)>,
    pen_add: Option<(PinnedBuffer<f32>, DeviceBuffer)>,
    mask: Option<(PinnedBuffer<u32>, DeviceBuffer)>,
    params_f: Option<(PinnedBuffer<f32>, DeviceBuffer)>,
    params_i: Option<(PinnedBuffer<i32>, DeviceBuffer)>,
    out_ids: Option<(PinnedBuffer<i32>, DeviceBuffer)>,
    out_vals: Option<(PinnedBuffer<f32>, DeviceBuffer)>,
    confidence: Option<(PinnedBuffer<f32>, DeviceBuffer)>,
    tile_topk_ids: Option<DeviceBuffer>,
    tile_topk_vals: Option<DeviceBuffer>,
    tile_topk_cap: usize,
}
fn staged<T: Copy>(n: usize) -> Result<(PinnedBuffer<T>, DeviceBuffer)> {
    Ok((PinnedBuffer::new(n.max(1))?, DeviceBuffer::alloc(n.max(1) * std::mem::size_of::<T>())?))
}

/// Lazy device + pinned staging for multimodal prefill/decode (`pos_3d` + BF16 embed overrides).
/// Remains unallocated (0 bytes VRAM) until a multimodal request runs.
#[derive(Default)]
struct MmBufs {
    cap_t: usize,
    cap_mm: usize,
    pos_3d: Option<(PinnedBuffer<i32>, DeviceBuffer)>,
    mm_rows: Option<(PinnedBuffer<i32>, DeviceBuffer)>,
    mm_embeds: Option<(PinnedBuffer<u16>, DeviceBuffer)>,
    upload_done: Option<Event>,
    pending: bool,
}

impl MmBufs {
    fn ensure(&mut self, t: usize, n_mm: usize, hidden: usize) -> Result<()> {
        if self.upload_done.is_none() {
            self.upload_done = Some(Event::new()?);
        }
        if t > self.cap_t {
            self.pos_3d = Some(staged::<i32>(t * 3)?);
            self.cap_t = t;
        }
        if n_mm > self.cap_mm {
            self.mm_rows = Some(staged::<i32>(n_mm)?);
            self.mm_embeds = Some(staged::<u16>(n_mm * hidden)?);
            self.cap_mm = n_mm;
        }
        Ok(())
    }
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
    n_aux_blocks: usize,
    total_slots: usize,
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
    prefix_kv_layers: usize,
    gdn_replay_ptrs_dev: Option<DeviceBuffer>,
    prefix_copy_descs_dev: Option<DeviceBuffer>,
    prefix_copy_count: usize,
    prefix_copy_count_base: usize,
    undo_spans_host: Vec<PinnedBuffer<ffi::ZfSpanCopy>>,
    undo_spans_dev: Vec<DeviceBuffer>,
    undo_spans_done: Vec<Event>,
    undo_spans_pending: [bool; 8],
    undo_spans_cursor: usize,
    trunk_undo: Vec<CacheUndo>,
    mtp_undo: Vec<CacheUndo>,
    s: Scratch,
    workspace: Option<WorkspaceRun>,
    loopres: Option<super::loopres::LoopResScratch>,
    meta: Meta,
    mtp_meta: Meta,
    soft_ids: (PinnedBuffer<i32>, DeviceBuffer),
    soft_weights: (PinnedBuffer<f32>, DeviceBuffer),
    soft_upload_done: Event,
    soft_pending: bool,
    ncm: Option<NcmSidecar>,
    decision: Option<(super::decision::DecisionHead, super::decision::LmHeadTable)>,
    spotlight_profile: super::spotlight::SpotlightHeadProfile,
    embed_sidecar: Option<super::spotlight::EmbedSidecar>,
    action_predictor: Option<super::action_predictor::ActionPredictorSidecar>,
    plugins: crate::plugin::PluginRegistry,
    attn_res_bias: Option<DeviceBuffer>,
    steering: Option<(DeviceVec, DeviceVec, usize, f32)>,
    wsp_version: u64,
    graphs: HashMap<GraphKey, CudaGraph>,
    loopres_stage_graphs: HashMap<(GraphKey, u8), CudaGraph>,
    mtp_graphs: HashMap<MtpGraphKey, CudaGraph>,
    mtp_graph_hits: HashMap<MtpGraphKey, usize>,
    mtp_extend_draft_graphs: HashMap<MtpExtendDraftGraphKey, CudaGraph>,
    mtp_draft_chain_graphs: HashMap<MtpDraftChainGraphKey, CudaGraph>,
    mtp_verify_graphs: HashMap<MtpVerifyGraphKey, CudaGraph>,
    mtp_spec_bufs: Option<MtpSpecGpuBufs>,
    mtp_batch_verify_graphs: HashMap<MtpBatchVerifyGraphKey, CudaGraph>,
    mtp_batch_spec_bufs: Option<MtpBatchSpecGpuBufs>,
    fused_lm_topk_enabled: bool,
    pub(crate) fp8_scaled_topk_enabled: bool,
    pub(crate) fp8_scaled_topk_max_rows: usize,
    gdn_verify_chunk: bool,
    pub(crate) gdn_treewy: i32,
    pub(crate) gdn_rank1_cap: usize,
    pub(crate) gdn_ring_cap: usize,
    moe_hfma2: bool,
    moe_prepack_h2: bool,
    pub(crate) moe_sm120_mma: i32,
    pub(crate) moe_sm120_mma_mode: &'static str,
    pub(crate) moe_sm120_mma_g16: bool,
    pub(crate) moe_sm120_mma_min_t: usize,
    pub(crate) moe_sm120_mma_group_min_t: usize,
    pub(crate) dora_fused_mode: DoraFusedMode,
    pub(crate) sealkv_tail_blocks: usize,
    pub(crate) opt_block_verify: bool,
    pub(crate) dflash2_mf_prune: DFlash2MfPruneConfig,
    pub(crate) dflash2_mf_prune_stats: DFlash2MfPruneStats,
    pub(crate) dflash2_hybridspec: DFlash2HybridSpecConfig,
    pub(crate) dflash2_hybridspec_stats: DFlash2HybridSpecStats,
    pub(crate) dflash2_async_foresight: DFlash2AsyncForesightConfig,
    pub(crate) dflash2_foresight_sm: DFlash2ForesightStateMachine,
    pub(crate) exp01_tracer: Option<spec_runtime::Exp01TraceSink>,
    pub(crate) shared_expert_nvfp4: bool,
    pub(crate) tree_spec: bool,
    pub(crate) treespark_cuda_graph: bool,
    pub(crate) treespark_commit_graph: bool,
    pub(crate) dflash2_gpu_tree: bool,
    pub(crate) qsa_mt_attn_mode: QsaMtAttnMode,
    snapshot_graphs: HashMap<(usize, bool, i32), CudaGraph>,
    prefix_graphs: HashMap<(usize, usize, usize), CudaGraph>,
    pub(crate) graph_oom_disabled: bool,
    gdn_buf_sel_host: PinnedBuffer<i32>,
    gdn_buf_sel_dev: DeviceBuffer,
    gdn_buf_sel_done: Event,
    gdn_buf_sel_pending: bool,
    gdn_buf_sel_dirty: bool,
    gdn_pingpong: bool,
    gdn_ring_len_host: PinnedBuffer<i32>,
    gdn_ring_len_dev: DeviceBuffer,
    gdn_ring_len_done: Event,
    pub(crate) gdn_ring_len_pending: bool,
    gdn_ring_len_dirty: bool,
    gdn_ring_pending_base: Vec<i32>,
    gdn_slot_used_replay: Vec<bool>,
    restore_meta: (PinnedBuffer<i32>, DeviceBuffer),
    restore_meta_done: Event,
    restore_meta_pending: bool,
    schedules: Vec<Vec<LayerStep>>,
    ple_rows: Vec<u32>,
    post: PostBufs,
    mm_bufs: MmBufs,
    slot_rope_delta: Vec<i32>,
    n_logit_rows: usize,
    n_draft_rows: usize,
    last_main_t: usize,
    mtp_rows_out: Vec<usize>,
    spec_rt: Option<spec_runtime::SpecDrafterGpu>,
    dflash2_rt: Option<spec_runtime::DFlash2Gpu>,
    loopmax_rt: Option<spec_runtime::LoopMaxDrafterGpu>,
    pub(crate) treespark_rt: Option<spec_runtime::TreeSparkScratch>,
    dloop_cfg: super::spec_drafter::DLoopConfig,
    kv_surgeon: Option<super::kv_surgeon::KvSurgeonSidecar>,
    fp8_blas: Option<crate::cuda::runtime::Fp8Blas>,
    cublas_bf16_min_m: usize,
    moe_group_min_t: usize,
    nvfp4_moe_group_min_t: usize,
    nvfp4_moe_lowm_dedup: bool,
    nvfp4_moe_lowm_dedup_min_t: usize,
    nvfp4_moe_lowm_hfma2: bool,
    ple_mmap: bool,
    small_n_max: usize,
    /// Optional reusable GPU Copy-Engine DMA staging scratch for host-offloaded MoE layers
    /// (`None` when `w.host_expert_layers == 0`, consuming `0` VRAM on 24/32 GB tiers).
    expert_stage: Option<std::cell::RefCell<ExpertStageScratch>>,
    pub load_time_s: f64,
}

/// Default active-expert GPU DMA staging capacity for host-offloaded MoE layers (`16` experts =
/// `27.0 MiB` GPU scratch on `Qwen4-35B-A3B-NVFP4`; override via `ZINFER_EXPERT_STAGE_CAP`).
pub const DEFAULT_EXPERT_STAGE_CAP: usize = 16;

/// Clamp the active-expert GPU DMA staging capacity into `[top_k.max(1), num_experts.max(1)]`.
pub fn resolve_expert_stage_cap(env_override: Option<usize>, top_k: usize, num_experts: usize) -> usize {
    let hi = num_experts.max(1);
    let lo = top_k.max(1).min(hi);
    env_override.unwrap_or(DEFAULT_EXPERT_STAGE_CAP).clamp(lo, hi)
}

/// One deterministic chunk of unique active routed experts staged via Copy-Engine H2D DMA into
/// reusable GPU scratch (`experts.len() <= stage_cap`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedExpertChunk {
    /// Unique global expert IDs (`0..num_experts`) staged into local GPU scratch slots `0..experts.len()`.
    pub experts: Vec<usize>,
    /// Local staged expert slot IDs (`0..experts.len()`), passed as `u_exp`.
    pub u_exp: Vec<i32>,
    /// Starting offset into `u_pairs` for each staged expert.
    pub u_off: Vec<i32>,
    /// Number of token-expert pairs routed to each staged expert.
    pub u_cnt: Vec<i32>,
    /// Original pair indices (`0..T*top_k`) routed to the staged experts in this chunk.
    pub u_pairs: Vec<i32>,
}

/// Group `topk_idx` (`len == T * top_k`) by unique active expert ID and partition into bounded
/// DMA staging chunks of at most `stage_cap` unique experts. Each unique active expert is staged
/// once per layer regardless of `T`, and `u_pairs` across all chunks forms an exact bijection of
/// `0..topk_idx.len()`.
pub fn plan_staged_expert_chunks(
    topk_idx: &[i32],
    num_experts: usize,
    stage_cap: usize,
) -> Result<Vec<StagedExpertChunk>> {
    ensure!(num_experts > 0, "num_experts must be > 0");
    ensure!(stage_cap > 0, "stage_cap must be > 0");
    if topk_idx.is_empty() {
        return Ok(Vec::new());
    }
    let mut buckets: Vec<Vec<i32>> = vec![Vec::new(); num_experts];
    for (pair, &exp_i32) in topk_idx.iter().enumerate() {
        ensure!(
            exp_i32 >= 0 && (exp_i32 as usize) < num_experts,
            "router topk_idx[{pair}] = {exp_i32} out of bounds 0..{num_experts}"
        );
        buckets[exp_i32 as usize].push(pair as i32);
    }
    let mut active: Vec<(usize, Vec<i32>)> = Vec::new();
    for (exp, pairs) in buckets.into_iter().enumerate() {
        if !pairs.is_empty() {
            active.push((exp, pairs));
        }
    }
    let mut chunks = Vec::with_capacity(active.len().div_ceil(stage_cap));
    for slice in active.chunks(stage_cap) {
        let c = slice.len();
        let total_pairs: usize = slice.iter().map(|(_, ps)| ps.len()).sum();
        let mut experts = Vec::with_capacity(c);
        let mut u_exp = Vec::with_capacity(c);
        let mut u_off = Vec::with_capacity(c);
        let mut u_cnt = Vec::with_capacity(c);
        let mut u_pairs = Vec::with_capacity(total_pairs);
        for (slot, (exp, ps)) in slice.iter().enumerate() {
            experts.push(*exp);
            u_exp.push(slot as i32);
            u_off.push(u_pairs.len() as i32);
            u_cnt.push(ps.len() as i32);
            u_pairs.extend_from_slice(ps);
        }
        chunks.push(StagedExpertChunk { experts, u_exp, u_off, u_cnt, u_pairs });
    }
    Ok(chunks)
}

/// Reusable GPU scratch + dedicated Copy-Engine stream for staging ONLY the active routed experts
/// of host-offloaded MoE layers via `cudaMemcpyAsync` H2D DMA (avoiding slow SM zero-copy PCIe
/// reads on `sm_89` laptops and accelerating PCIe 5.0 Blackwell offload as well).
struct ExpertStageScratch {
    stage_cap: usize,
    max_pairs: usize,
    copy_stream: Stream,
    ev_gu: Event,
    ev_dn: Event,
    gu_data: DeviceBuffer,
    gu_scales: DeviceBuffer,
    gu_scale2: DeviceBuffer,
    dn_data: DeviceBuffer,
    dn_scales: DeviceBuffer,
    dn_scale2: DeviceBuffer,
    d_iota_idx: DeviceBuffer,
    d_u_exp: DeviceBuffer,
    d_u_off: DeviceBuffer,
    d_u_cnt: DeviceBuffer,
    d_u_pairs: DeviceBuffer,
    d_u_num: DeviceBuffer,
    h_tidx: PinnedBuffer<i32>,
    h_gu_scale2: PinnedBuffer<f32>,
    h_dn_scale2: PinnedBuffer<f32>,
    h_u_exp: PinnedBuffer<i32>,
    h_u_off: PinnedBuffer<i32>,
    h_u_cnt: PinnedBuffer<i32>,
    h_u_pairs: PinnedBuffer<i32>,
    h_u_num: PinnedBuffer<i32>,
    gu_copies: Vec<(*mut std::ffi::c_void, *const std::ffi::c_void, usize)>,
    dn_copies: Vec<(*mut std::ffi::c_void, *const std::ffi::c_void, usize)>,
}

impl ExpertStageScratch {
    fn alloc_if_needed(w: &ModelWeights, arch: &ArchConfig, cfg: &EngineConfig) -> Result<Option<Self>> {
        if w.host_expert_layers == 0 {
            return Ok(None);
        }
        if std::env::var("ZINFER_EXPERT_DMA_STAGE").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        let mut max_gu_data = 0usize;
        let mut max_gu_scales = 0usize;
        let mut max_gu_s2 = 0usize;
        let mut max_dn_data = 0usize;
        let mut max_dn_scales = 0usize;
        let mut max_dn_s2 = 0usize;
        for lw in &w.layers {
            let mw = &lw.moe;
            if mw.gate_up.is_host_mapped() && mw.down.is_host_mapped() {
                let e_gu = mw.gate_up.experts.unwrap_or(1).max(1);
                let e_dn = mw.down.experts.unwrap_or(1).max(1);
                max_gu_data = max_gu_data.max(mw.gate_up.expert_data_bytes());
                max_gu_scales = max_gu_scales.max(mw.gate_up.expert_scales_bytes());
                max_gu_s2 = max_gu_s2.max(mw.gate_up.host_scale2().map_or(0, |s| s.len() / e_gu));
                max_dn_data = max_dn_data.max(mw.down.expert_data_bytes());
                max_dn_scales = max_dn_scales.max(mw.down.expert_scales_bytes());
                max_dn_s2 = max_dn_s2.max(mw.down.host_scale2().map_or(0, |s| s.len() / e_dn));
            }
        }
        if max_gu_data == 0 || max_dn_data == 0 {
            return Ok(None);
        }
        let env_cap = std::env::var("ZINFER_EXPERT_STAGE_CAP").ok().and_then(|v| v.parse::<usize>().ok());
        let stage_cap = resolve_expert_stage_cap(env_cap, arch.experts_per_tok, arch.num_experts);
        let max_pairs = (cfg.max_tokens * arch.experts_per_tok).max(stage_cap);
        let iota: Vec<i32> = (0..stage_cap as i32).collect();
        Ok(Some(Self {
            stage_cap,
            max_pairs,
            copy_stream: Stream::new()?,
            ev_gu: Event::new()?,
            ev_dn: Event::new()?,
            gu_data: DeviceBuffer::alloc(stage_cap * max_gu_data)?,
            gu_scales: DeviceBuffer::alloc(stage_cap * max_gu_scales)?,
            gu_scale2: DeviceBuffer::alloc(stage_cap * max_gu_s2 * 4)?,
            dn_data: DeviceBuffer::alloc(stage_cap * max_dn_data)?,
            dn_scales: DeviceBuffer::alloc(stage_cap * max_dn_scales)?,
            dn_scale2: DeviceBuffer::alloc(stage_cap * max_dn_s2 * 4)?,
            d_iota_idx: DeviceBuffer::from_slice(&iota)?,
            d_u_exp: DeviceBuffer::alloc(stage_cap * 4)?,
            d_u_off: DeviceBuffer::alloc(stage_cap * 4)?,
            d_u_cnt: DeviceBuffer::alloc(stage_cap * 4)?,
            d_u_pairs: DeviceBuffer::alloc(max_pairs * 4)?,
            d_u_num: DeviceBuffer::alloc(4)?,
            h_tidx: PinnedBuffer::new(max_pairs)?,
            h_gu_scale2: PinnedBuffer::new((stage_cap * max_gu_s2).max(1))?,
            h_dn_scale2: PinnedBuffer::new((stage_cap * max_dn_s2).max(1))?,
            h_u_exp: PinnedBuffer::new(stage_cap)?,
            h_u_off: PinnedBuffer::new(stage_cap)?,
            h_u_cnt: PinnedBuffer::new(stage_cap)?,
            h_u_pairs: PinnedBuffer::new(max_pairs)?,
            h_u_num: PinnedBuffer::new(1)?,
            gu_copies: Vec::with_capacity(stage_cap * 2 + 8),
            dn_copies: Vec::with_capacity(stage_cap * 2 + 2),
        }))
    }

    fn vram_bytes(&self) -> usize {
        self.gu_data.bytes()
            + self.gu_scales.bytes()
            + self.gu_scale2.bytes()
            + self.dn_data.bytes()
            + self.dn_scales.bytes()
            + self.dn_scale2.bytes()
            + self.d_iota_idx.bytes()
            + self.d_u_exp.bytes()
            + self.d_u_off.bytes()
            + self.d_u_cnt.bytes()
            + self.d_u_pairs.bytes()
            + self.d_u_num.bytes()
    }
}

impl Drop for ExpertStageScratch {
    fn drop(&mut self) {
        let _ = self.copy_stream.synchronize();
    }
}

/// Minimum token count before routing NVFP4 MoE layers through `zf_moe_group_experts` + grouped
/// kernels. Mission #41 restores `32` after live RTX 5090 M40 A/B showed `T=16` (`B=4 mtp`) lost
/// `10.1%` normalized verify latency in grouped mode (`9.68 -> 10.66 ms`) vs pre-packed ungrouped
/// `__hfma2` (`0% T==1` touch). Override via `ZINFER_NVFP4_MOE_GROUP_MIN_T` (e.g. `12` for A/B).
pub const DEFAULT_NVFP4_MOE_GROUP_MIN_T: usize = 32;

/// Mission #57 + #65: Token range `[lowm_min_t, group_min_t)` (default `10..32`, override via
/// `ZINFER_NVFP4_MOE_LOWM_DEDUP_MIN_T`) eligible for GPU-only 1-CTA active-expert dedup +
/// grouped NVFP4 MoE when `ZINFER_NVFP4_MOE_LOWM_DEDUP=1`. Keeping `T = 6..9` on pre-packed
/// ungrouped `__hfma2` (4-6 CTAs/SM, L2-cached duplicates on RTX 5090's 96 MiB L2) eliminates
/// the `+2.0..2.8 ms` scalar-FP32 `lowm_grouped` regression on `dflash2_16` pruned blocks, while
/// `T = 10..31` upgrades from scalar-FP32 `lowm_grouped` to `__hfma2` grouped (`g4_r2_h2` + `g8_r4_h2`).
pub const DEFAULT_NVFP4_MOE_LOWM_DEDUP_MIN_T: usize = 10;
pub const DEFAULT_NVFP4_MOE_LOWM_DEDUP_MAX_T: usize = 32;

/// Pure-Rust policy gate determining whether `T` routes through 1-CTA `lowm_dedup_pack`.
#[inline]
pub fn nvfp4_moe_lowm_dedup_active(
    enabled: bool,
    qtype_gu: i32,
    qtype_dn: i32,
    t: usize,
    lowm_min_t: usize,
    group_min_t: usize,
    k: usize,
    e: usize,
    pairs_bytes: usize,
) -> bool {
    enabled
        && qtype_gu == ffi::ZF_Q_NVFP4_G16
        && qtype_dn == ffi::ZF_Q_NVFP4_G16
        && t >= lowm_min_t
        && t < group_min_t
        && t <= DEFAULT_NVFP4_MOE_LOWM_DEDUP_MAX_T
        && k <= 16
        && e <= 256
        && t.saturating_mul(k).saturating_mul(4) <= pairs_bytes
}

/// Mission #65 Lever #1: Prefer pre-packed `__hfma2` grouped NVFP4 kernels (`g4_r2_h2` + `g8_r4_h2`:
/// 2x-4x fewer CTAs, 2x smaller smem, 3-4 CTAs/SM) over scalar-FP32 `lowm_grouped` once 1-CTA
/// `lowm_dedup_pack` has bucketed the active experts.
#[inline]
pub fn nvfp4_moe_lowm_uses_hfma2(
    lowm_hfma2: bool,
    moe_hfma2: bool,
    moe_prepack_h2: bool,
    d: usize,
    moe_intermediate: usize,
    t: usize,
    k: usize,
    act_h2_bytes: usize,
) -> bool {
    lowm_hfma2
        && moe_hfma2
        && moe_prepack_h2
        && d == 2048
        && moe_intermediate == 512
        && t >= 2
        && t.saturating_mul(d).saturating_mul(2) <= act_h2_bytes
        && t.saturating_mul(k).saturating_mul(moe_intermediate).saturating_mul(2) <= act_h2_bytes
}

/// Pure-CPU mirror of `zf_nvfp4_moe_lowm_dedup_pack` for deterministic unit testing and invariant
/// verification (`M <= 32, top_k <= 16, n_experts <= 256`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LowmDedupPlan {
    pub num_active: usize,
    pub active_experts: Vec<i32>,
    pub expert_offsets: Vec<i32>,
    pub expert_counts: Vec<i32>,
    pub sorted_pairs: Vec<i32>,
}

/// Deterministic CPU reference matching `nvfp4_moe_lowm_dedup_pack_kernel`:
/// buckets valid `topk_idx` entries (`0 <= e < n_experts`, `n_experts <= 256`, `pairs <= 512`)
/// into ascending unique `active_experts`, exclusive prefix `expert_offsets`, `expert_counts`,
/// and packed `sorted_pairs`.
pub fn nvfp4_moe_lowm_dedup_pack_cpu(topk_idx: &[i32], n_experts: usize) -> LowmDedupPlan {
    assert!(n_experts <= 256, "n_experts={n_experts} exceeds 256");
    assert!(topk_idx.len() <= 512, "pairs={} exceeds 512", topk_idx.len());
    let mut counts = [0u32; 256];
    let mut total_valid = 0usize;
    for &e in topk_idx {
        if e >= 0 && (e as usize) < n_experts {
            counts[e as usize] += 1;
            total_valid += 1;
        }
    }
    let mut active_experts = Vec::new();
    let mut expert_offsets = Vec::new();
    let mut expert_counts = Vec::new();
    let mut cursor = [0usize; 256];
    let mut running = 0usize;
    for e in 0..n_experts {
        let c = counts[e] as usize;
        if c > 0 {
            active_experts.push(e as i32);
            expert_offsets.push(running as i32);
            expert_counts.push(c as i32);
            cursor[e] = running;
            running += c;
        }
    }
    let mut sorted_pairs = vec![-1i32; total_valid];
    for (p, &e) in topk_idx.iter().enumerate() {
        if e >= 0 && (e as usize) < n_experts {
            let slot = cursor[e as usize];
            sorted_pairs[slot] = p as i32;
            cursor[e as usize] = slot + 1;
        }
    }
    LowmDedupPlan {
        num_active: active_experts.len(),
        active_experts,
        expert_offsets,
        expert_counts,
        sorted_pairs,
    }
}

/// Mission #44 Pillar 1: FP32 cached bottom-up Optimal Block Verification (`TVD = 0.0`, 0.00ms
/// overhead on live RTX 5090 M43 silicon: `+0.23..+0.45 Tau`, `+9.1%..+15.3%` throughput) is ON
/// by default; opt-out via `ZINFER_OPT_BLOCK_VERIFY=0`.
pub const DEFAULT_OPT_BLOCK_VERIFY: bool = true;

/// Mission #44 Pillar 3: Minimum token count before routing NVFP4 MoE layers to Blackwell SM120
/// block-scaled `mma.sync` kernels (`T >= 64` prefill/large-batch regime; `T < 64` stays 100%
/// bandwidth-optimal `HFMA2` and `T == 1` is 0% untouched). Override via `ZINFER_MOE_SM120_MMA_MIN_T`.
pub const DEFAULT_MOE_SM120_MMA_MIN_T: usize = 64;

/// Mission #49 P0: Enable weight-reusing `g16`/`g32` SM120_MMA routed-MoE prefill kernels by default
/// when `SM120_MMA` is active (`T >= moe_sm120_mma_min_t`). Override via `ZINFER_MOE_SM120_MMA_G16=1|0`.
pub const DEFAULT_MOE_SM120_MMA_G16: bool = true;

/// Mission #52 P1: Smart `ZINFER_DORA_FUSED` dispatch mode (`auto` default, explicit `0`/`1` override).
/// Live RTX 5090 `m51` A/B proved the 2-stage grouped path (`zf_dora_multi_two_stage_f32_bf16`)
/// wins on `r=32 C=1 (+11.7%)`, `r=64 C=1 (+8.2%)`, and `r=64 C=4 (+4.1%)`, while per-branch `FUSED=0`
/// wins on `r=32 C=4 m=16 (+4.2%)`. `Auto` selects 2-stage grouped whenever `max_rank == 64 || m <= 8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DoraFusedMode {
    Off,
    On,
    Auto,
}

impl DoraFusedMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Auto => "auto",
        }
    }
}

pub const DEFAULT_DORA_FUSED_MODE: DoraFusedMode = DoraFusedMode::Auto;

pub fn parse_dora_fused_mode(raw: Option<&str>, default: DoraFusedMode) -> DoraFusedMode {
    let Some(s) = raw else {
        return default;
    };
    match s.trim().to_ascii_lowercase().as_str() {
        "auto" | "smart" => DoraFusedMode::Auto,
        "1" | "true" | "yes" | "on" => DoraFusedMode::On,
        "0" | "false" | "no" | "off" => DoraFusedMode::Off,
        _ => default,
    }
}

#[inline]
pub const fn dora_fused_selected(mode: DoraFusedMode, max_rank: usize, m: usize) -> bool {
    if m == 0 || m > ffi::ZF_DORA_FUSED_MAX_M {
        return false;
    }
    match mode {
        DoraFusedMode::Off => false,
        DoraFusedMode::On => true,
        DoraFusedMode::Auto => max_rank == 64 || m <= 8,
    }
}

/// Mission #49 P0: Prefill chunk sizes pre-populated via zero-VRAM CPU-only cuBLASLt heuristic lookup
/// into the lock-free `AlgoFastTable` at `Engine::load`.
pub const PREFILL_ALGO_PREWARM_MS: [i32; 4] = [64, 128, 256, 512];

/// Mission #49 P1: Plan whether an NVFP4 prefill activation producer (`gdn_gated_rmsnorm_nvfp4`,
/// `silu_mul_nvfp4`, `nvfp4_quantize_f32`) should emit `s.x_bf16` in the same pass for DoRA (`m > 32`),
/// eliminating standalone `zf_f32_to_bf16` launches and intermediate FP32 HBM round-trips (`0%` `m <= 32` touch).
#[inline]
pub fn dora_prefill_fuse_bf16_plan(
    has_active_delta: bool,
    m: usize,
    k_dim: usize,
    x_bf16_bytes: usize,
) -> bool {
    has_active_delta
        && m > ffi::ZF_DORA_FUSED_MAX_M
        && k_dim > 0
        && m.saturating_mul(k_dim).saturating_mul(2) <= x_bf16_bytes
}

#[inline]
fn has_active_delta(w: &DeviceLinear) -> bool {
    w.delta
        .as_deref()
        .is_some_and(|bs| bs.iter().any(|b| !b.is_zero && b.scale != 0.0))
}

/// Mission #44 Pillar 4: Default unquantized FP16 recent-token tail window in blocks for
/// `sealkv2_qjl` (`4` blocks = `64` recent tokens; `1.25 MiB/slot` across 10 QSA layers).
/// Override via `ZINFER_SEALKV_TAIL_BLOCKS` (`1..=8` for `sealkv2_qjl`; fixed `1` for other formats).
pub const DEFAULT_SEALKV2_QJL_TAIL_BLOCKS: usize = 4;

/// Resolve `ZINFER_MOE_SM120_MMA=auto|0|1|2` against device compute capability `cc_major`.
/// Returns `(effective_mode_i32, label_str)`.
/// - `None` or `"auto"` (Mission #44 default): `(2, "auto")` on Blackwell (`cc >= 12`) routed strictly
///   to `T >= moe_sm120_mma_min_t` (default `64`), `(0, "auto")` on pre-Blackwell GPUs.
/// - `"0" | "false" | "off" | "no"`: `(0, "0")` (force HFMA2 for all `T`).
/// - `"1" | "true" | "on" | "yes"`: `(1, "1")` on `cc >= 12` else `(0, "1")`.
/// - `"2"`: `(2, "2")` on `cc >= 12` else `(0, "2")`.
pub fn parse_moe_sm120_mma_env(val: Option<&str>, cc_major: i32) -> (i32, &'static str) {
    let blackwell = cc_major >= 12;
    let Some(raw) = val else {
        return (if blackwell { 2 } else { 0 }, "auto");
    };
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        "" | "auto" => (if blackwell { 2 } else { 0 }, "auto"),
        "0" | "false" | "off" | "no" => (0, "0"),
        "1" | "true" | "on" | "yes" => (if blackwell { 1 } else { 0 }, "1"),
        "2" => (if blackwell { 2 } else { 0 }, "2"),
        _ => match s.parse::<i32>().unwrap_or(0).clamp(0, 2) {
            1 => (if blackwell { 1 } else { 0 }, "1"),
            2 => (if blackwell { 2 } else { 0 }, "2"),
            _ => (0, "0"),
        },
    }
}

/// Resolve `ZINFER_SEALKV_TAIL_BLOCKS` for a given `KvDtype`.
/// `KvDtype::SealKv2Qjl` and `KvDtype::SealKv25Polar` use the multi-block recent FP16 ring
/// (`1..=8`, default `4` = 64 tok); all other KV formats stay fixed at `1`
/// (0% touch to `sealkv3`/`sealkv2`/`sealkv4`).
pub fn parse_sealkv_tail_blocks_env(kv_dtype: KvDtype, val: Option<&str>) -> usize {
    if !matches!(kv_dtype, KvDtype::SealKv2Qjl | KvDtype::SealKv25Polar) {
        return 1;
    }
    val.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_SEALKV2_QJL_TAIL_BLOCKS)
        .clamp(1, 8)
}

/// Pre-quantized representations of `s.mixed` emitted by `hc_pre` / `hc_post_then_pre`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MixedAct {
    pub(crate) bf16: bool,
    pub(crate) nvfp4: bool,
}

impl Engine {
    pub fn load(bundle: &Bundle, cfg: EngineConfig) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let mut arch = bundle.arch().clone();
        if !cfg.load_mtp {
            arch.mtp_layers = 0;
        }
        let mut loop_cfg = if cfg.disable_loop { None } else { bundle.loop_cfg.clone() };
        if let Some(ref mut l) = loop_cfg
            && cfg.flashloop.shares_base_kv()
        {
            l.flashloop_share_base_kv = true;
        }
        ensure!(cfg.max_seqs > 0 && cfg.max_tokens > 0 && cfg.max_logit_rows > 0, "engine sizes must be > 0");
        ensure!(cfg.tau_p1.is_finite() && cfg.tau_p2.is_finite(), "syndrome thresholds must be finite");
        ensure!(cfg.max_logit_rows <= cfg.max_tokens, "max_logit_rows must be <= max_tokens");
        let dloop_cfg = super::spec_drafter::DLoopConfig {
            max_passes: cfg.dloop_passes,
            confidence_gate: cfg.dloop_gate,
            tree_branches: cfg.ddtree_branches,
        };
        dloop_cfg.validate().context("validating DLoop/DDTree config")?;
        let kv_surgeon = if let Some(ref kvs_path) = cfg.kv_surgeon_sidecar {
            let sidecar = super::kv_surgeon::KvSurgeonSidecar::load_safetensors(kvs_path)
                .with_context(|| format!("loading KV-Surgeon sidecar {}", kvs_path.display()))?;
            let n_qsa = arch.layer_types.iter().filter(|&&l| l == LayerKind::Full).count();
            sidecar.validate_against_model(
                n_qsa,
                arch.num_kv_heads,
                arch.head_dim,
                bundle.meta.base_model_sha.as_deref(),
            )?;
            eprintln!(
                "[zinfer] loaded KV-Surgeon pinned-prefix sidecar {} ({} -> {} toks, {:.1}x, {:.2} MiB, hash=0x{:016x})",
                kvs_path.display(),
                sidecar.header.orig_tokens,
                sidecar.header.compacted_tokens,
                sidecar.compression_ratio(),
                sidecar.compacted_vram_bytes() as f64 / (1u64 << 20) as f64,
                sidecar.header.prefix_token_hash,
            );
            Some(sidecar)
        } else {
            None
        };
        let slots = SlotMap::new(&arch, loop_cfg.as_ref());
        let stream = Stream::new()?;
        let blas = Cublas::new(&stream)?;
        let offload_policy = super::weights::WeightOffloadPolicy {
            embed_host_pinned: cfg.embed_host_pinned,
            expert_host_offload: cfg.expert_host_offload,
            resident_experts_gib: cfg.resident_experts_gib,
            load_mtp: cfg.load_mtp,
        };
        let mut w = ModelWeights::load_with_policy(bundle, &stream, offload_policy).context("uploading weights")?;
        if w.host_mapped_bytes > 0 || cfg.expert_host_offload || cfg.embed_host_pinned {
            let gib = (1u64 << 30) as f64;
            let total_exp_layers = w.gpu_expert_layers + w.host_expert_layers;
            eprintln!(
                "[zinfer] weight residency: gpu={:.2} GiB, host_mapped={:.2} GiB saved (embed_host_pinned={}, experts={}/{} GPU [{:.2} GiB] + {}/{} host-mapped [{:.2} GiB], mtp={})",
                w.bytes as f64 / gib,
                w.host_mapped_bytes as f64 / gib,
                w.embed_host_mapped,
                w.gpu_expert_layers,
                total_exp_layers,
                w.gpu_expert_bytes as f64 / gib,
                w.host_expert_layers,
                total_exp_layers,
                w.host_expert_bytes as f64 / gib,
                w.mtp.is_some(),
            );
        }
        if let Some(ref dora_path) = cfg.dora_delta {
            let sidecar = super::dora_delta::DoraDeltaSidecar::open(dora_path, &arch, &bundle.meta)
                .with_context(|| format!("opening DoRA delta sidecar {}", dora_path.display()))?;
            w.attach_dora_delta(&sidecar)?;
            eprintln!(
                "[zinfer] attached runtime BF16 DoRA delta sidecar {} (sha={}.., active_branches={}/{}, max_rank={}, {:.2} MiB, 0 routed experts touched)",
                dora_path.display(),
                &sidecar.sha256[..12.min(sidecar.sha256.len())],
                w.dora_active_branches,
                sidecar.branches.len(),
                w.dora_max_rank,
                w.dora_bytes as f64 / (1u64 << 20) as f64,
            );
        }
        ensure!(
            w.loop_w.is_some() || w.workspace.is_some() || w.loopres.is_some() || loop_cfg.is_none(),
            "loop configuration without loop weights"
        );

        let ple_mmap_env = super::ple::parse_ple_mmap_env(std::env::var("ZINFER_PLE_MMAP").ok().as_deref());
        let ple = match (&arch.ple, bundle.ple_dir()) {
            (Some(geom), Some(dir)) => Some(PleGatherer::new(
                PleHasher::new(geom, arch.eos_token_id),
                EngramTable::open_with_options(&dir, geom, ple_mmap_env, None).context("opening PLE engram")?,
            )),
            (Some(_), None) => bail!("the architecture has a PLE layer but the bundle has no ple_engram sidecar"),
            (None, _) => None,
        };
        let ple_mmap = ple.as_ref().map_or(ple_mmap_env, |g| g.table.is_mmap_only());

        let hcd = arch.hc_dim();
        let tm = cfg.max_tokens;
        let bm = cfg.max_seqs;
        let total_slots = bm + usize::from(cfg.aux_slot);
        let rm = cfg.max_logit_rows;
        let max_blocks = cfg.max_seq_len.div_ceil(ZF_KV_BLOCK);
        // The pool hands out at least 64 blocks and one full-length sequence must always fit.
        let n_blocks = cfg.kv_pool_tokens.div_ceil(ZF_KV_BLOCK).max(max_blocks).max(64);
        let n_aux_blocks = if cfg.aux_slot && cfg.aux_kv_tokens > 0 {
            cfg.aux_kv_tokens.div_ceil(ZF_KV_BLOCK)
        } else {
            0
        };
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
            let blocks = if Some(li) == slots.mtp_kv_layer() { mtp_n_blocks } else { n_blocks + n_aux_blocks };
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
        let save_prefixes = cfg.spec_snapshots && cfg.spec_prefixes && schedules.iter().any(|steps| !steps.iter().any(|s| s.cram_after));
        let ssm_stride = arch.linear_v_heads * arch.linear_k_dim * arch.linear_v_dim * 4;
        let conv_stride = (arch.conv_kernel - 1) * arch.gdn_conv_dim() * 4;
        let gdn_treewy = parse_gdn_treewy_mode(std::env::var("ZINFER_GDN_TREEWY").ok().as_deref());
        let gdn_rank1_cap = if gdn_treewy == 2 {
            cfg.spec_draft.max(REPLAY_SSM_RING_CAP)
        } else {
            cfg.spec_draft
        };
        let mut gdn_ssm = Vec::new();
        let mut gdn_conv = Vec::new();
        let use_rank1_gdn = arch.linear_k_dim == 128 && arch.linear_v_dim == 128;
        for _ in 0..slots.n_gdn_cache_layers() {
            if use_rank1_gdn {
                gdn_ssm.push(RecurrentRegion::new_gdn_rank1(total_slots, bm, ssm_stride, arch.linear_v_heads, save_prefixes, gdn_rank1_cap, &stream)?);
            } else {
                gdn_ssm.push(RecurrentRegion::new(total_slots, bm, ssm_stride, save_prefixes, cfg.spec_draft, &stream)?);
            }
            gdn_conv.push(RecurrentRegion::new(total_slots, bm, conv_stride, save_prefixes, cfg.spec_draft, &stream)?);
        }
        let ple_conv = match &arch.ple {
            Some(g) => {
                let stride = g.conv_history() * hcd * 4;
                Some(RecurrentRegion::new(total_slots, bm, stride, save_prefixes, cfg.spec_draft, &stream)?)
            }
            None => None,
        };
        let idx_tail_stride = (ratio - 1) * arch.indexer_head_dim * 4;
        let mut idx_tail = Vec::with_capacity(slots.n_kv_cache_layers());
        let mut sealkv_sink = Vec::new();
        let mut sealkv_tail = Vec::new();
        let sealkv_stage_stride = 2 * ZF_KV_BLOCK * arch.num_kv_heads * arch.head_dim * 2;
        let sealkv_tail_blocks = parse_sealkv_tail_blocks_env(
            cfg.kv_dtype,
            std::env::var("ZINFER_SEALKV_TAIL_BLOCKS").ok().as_deref(),
        );
        let sealkv_tail_stride = sealkv_stage_stride * sealkv_tail_blocks;
        for li in 0..slots.n_kv_cache_layers() {
            let trunk = Some(li) != slots.mtp_kv_layer();
            idx_tail.push(RecurrentRegion::new(total_slots, bm, idx_tail_stride, save_prefixes && trunk, cfg.spec_draft, &stream)?);
            if cfg.kv_dtype.is_sealkv() {
                sealkv_sink.push(RecurrentRegion::new(total_slots, bm, sealkv_stage_stride, false, cfg.spec_draft, &stream)?);
                sealkv_tail.push(RecurrentRegion::new(total_slots, bm, sealkv_tail_stride, save_prefixes && trunk, cfg.spec_draft, &stream)?);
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
        let s = Self::alloc_scratch(&arch, loop_cfg.as_ref(), &cfg, &w, sealkv_tail_blocks)?;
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
                    index_tail: RecurrentRegion::new(bm,bm,idx_tail_stride,false,cfg.spec_draft,&stream)?,
                    sink: cfg.kv_dtype.is_sealkv().then(|| RecurrentRegion::new(bm,bm,sealkv_stage_stride,false,cfg.spec_draft,&stream)).transpose()?,
                    tail: cfg.kv_dtype.is_sealkv().then(|| RecurrentRegion::new(bm,bm,sealkv_tail_stride,false,cfg.spec_draft,&stream)).transpose()?,
                    conv: RecurrentRegion::new(bm, bm, conv_stride, false, cfg.spec_draft, &stream)?,
                    ssm: RecurrentRegion::new(bm, bm, ssm_stride, false, cfg.spec_draft, &stream)?,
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

        let block_tables_host = vec![0i32; total_slots * max_blocks];
        let block_tables = DeviceBuffer::from_slice(&block_tables_host)?;
        let block_tables_stage = PinnedBuffer::new(total_slots * max_blocks)?;
        let block_tables_done = Event::new()?;
        let ple_rows = Vec::with_capacity(tm * ple.as_ref().map_or(0, |g| g.hasher.n_heads()));
        let meta = Meta::new(tm, bm, rm)?;
        let mtp_meta = Meta::new(tm, bm, rm)?;
        let loopres = match (&w.loopres, &loop_cfg) {
            (Some(lr), Some(lp)) if lp.mode == LoopMode::LoopRes => Some(lr.scratch(tm)?),
            _ => None,
        };
        let trunk_undo = (0..bm).map(|_| CacheUndo::new(cache_undo_bytes(&arch, cfg.kv_dtype, if cfg.spec_snapshots { slots.n_trunk_kv_layers() } else { 0 }, false, cfg.spec_draft, sealkv_tail_blocks), cfg.spec_draft + 1)).collect::<Result<Vec<_>>>()?;
        let (gdn_replay_ptrs_dev, prefix_copy_descs_dev, prefix_copy_count, prefix_copy_count_base) = if save_prefixes
            && !gdn_ssm.is_empty()
            && gdn_ssm.iter().all(|r| r.rank1.is_some() && r.prefixes.is_some())
            && gdn_conv.iter().all(|r| r.prefixes.is_some())
            && ple_conv.as_ref().is_none_or(|r| r.prefixes.is_some())
            && idx_tail.iter().take(slots.n_full).all(|r| r.prefixes.is_some())
            && sealkv_tail.iter().take(slots.n_full).all(|r| r.prefixes.is_some())
        {
            let gdn_ptrs: Vec<ffi::ZfGdnLayerPtrs> = gdn_ssm
                .iter()
                .map(|r| ffi::ZfGdnLayerPtrs {
                    pool: r.pool.as_ptr(),
                    prefixes_s0: r.prefixes.as_ref().unwrap().as_ptr(),
                    rank1: r.rank1.as_ref().unwrap().as_ptr(),
                })
                .collect();
            // Mission #52 P0: Place Pass-1 base regions first (`prefix_copy_count_base`) and extra
            // looped GDN conv slots after, so both `LoopRes PreviewP1` (`n == slots.n_linear`) and
            // full `a_full` (`n == gdn_ssm.len()`) use the 2-launch fused prefix restore path.
            let n_base_copies = slots.n_linear.min(gdn_conv.len())
                + usize::from(ple_conv.is_some())
                + idx_tail.iter().take(slots.n_full).count()
                + sealkv_tail.iter().take(slots.n_full).count();
            let copy_descs: Vec<ffi::ZfPrefixCopyDesc> = gdn_conv
                .iter()
                .take(slots.n_linear)
                .chain(ple_conv.iter())
                .chain(idx_tail.iter().take(slots.n_full))
                .chain(sealkv_tail.iter().take(slots.n_full))
                .chain(gdn_conv.iter().skip(slots.n_linear))
                .map(|r| ffi::ZfPrefixCopyDesc {
                    dst_base: r.pool.as_ptr(),
                    src_base: r.prefixes.as_ref().unwrap().as_ptr(),
                    stride: r.stride as u32,
                    _pad: 0,
                })
                .collect();
            let n_copies = copy_descs.len();
            (
                Some(DeviceBuffer::from_slice(&gdn_ptrs)?),
                if n_copies > 0 { Some(DeviceBuffer::from_slice(&copy_descs)?) } else { None },
                n_copies,
                n_base_copies,
            )
        } else {
            (None, None, 0, 0)
        };
        const UNDO_SPAN_RING: usize = 8;
        const UNDO_SPAN_CAP: usize = 512;
        let mut undo_spans_host = Vec::with_capacity(UNDO_SPAN_RING);
        let mut undo_spans_dev = Vec::with_capacity(UNDO_SPAN_RING);
        let mut undo_spans_done = Vec::with_capacity(UNDO_SPAN_RING);
        for _ in 0..UNDO_SPAN_RING {
            undo_spans_host.push(PinnedBuffer::new(UNDO_SPAN_CAP)?);
            undo_spans_dev.push(DeviceBuffer::alloc(UNDO_SPAN_CAP * std::mem::size_of::<ffi::ZfSpanCopy>())?);
            undo_spans_done.push(Event::new()?);
        }
        let mtp_undo = (0..bm).map(|_| CacheUndo::new(cache_undo_bytes(&arch, cfg.kv_dtype, usize::from(slots.mtp_kv_layer().is_some()), true, cfg.spec_draft, sealkv_tail_blocks), cfg.spec_draft + 1)).collect::<Result<Vec<_>>>()?;
        let prec = crate::cuda::runtime::DensePrecisionConfig::resolve_for_current_device(false);
        let fp8_blas = if prec.dense_fp8
            || prec.dense_nvfp4
            || prec.fp8_hc
            || prec.fp8_lm_head
            || prec.nvfp4_lm_head
            || prec.shared_expert_nvfp4
        {
            let fb = crate::cuda::runtime::Fp8Blas::new()?;
            let mut fp8_weights = std::collections::BTreeMap::<(i32, i32), ffi::ZfWeight>::new();
            let mut fp4_weights = std::collections::BTreeMap::<(i32, i32), ffi::ZfWeight>::new();
            let mut collect = |l: &super::weights::DeviceLinear| {
                if l.qtype == ffi::ZF_Q_FP8 {
                    fp8_weights.entry((l.n as i32, l.k as i32)).or_insert_with(|| l.zf());
                } else if l.qtype == ffi::ZF_Q_NVFP4 {
                    fp4_weights.entry((l.n as i32, l.k as i32)).or_insert_with(|| l.zf());
                }
            };
            collect(&w.lm_head);
            collect(&w.head.down);
            collect(&w.head.up);
            if let Some(ref dl) = w.draft_lm_head_bf16 {
                collect(dl);
            }
            for lw in &w.layers {
                collect(&lw.attn_hc.down);
                collect(&lw.attn_hc.up);
                collect(&lw.mlp_hc.down);
                collect(&lw.mlp_hc.up);
                match &lw.mixer {
                    super::weights::Mixer::Gdn(g) => { collect(&g.in_qkvz); collect(&g.out_proj); }
                    super::weights::Mixer::Attn(a) => { collect(&a.q_proj); collect(&a.kv_proj); collect(&a.o_proj); collect(&a.idx_qk); }
                }
                collect(&lw.moe.shared_gate_up);
                collect(&lw.moe.shared_down);
            }
            if let Some(ref m) = w.mtp {
                collect(&m.head.down);
                collect(&m.head.up);
                collect(&m.layer.attn_hc.down);
                collect(&m.layer.attn_hc.up);
                collect(&m.layer.mlp_hc.down);
                collect(&m.layer.mlp_hc.up);
                collect(&m.fc_embedding);
                collect(&m.fc_hidden);
                match &m.layer.mixer {
                    super::weights::Mixer::Gdn(g) => { collect(&g.in_qkvz); collect(&g.out_proj); }
                    super::weights::Mixer::Attn(a) => { collect(&a.q_proj); collect(&a.kv_proj); collect(&a.o_proj); collect(&a.idx_qk); }
                }
                collect(&m.layer.moe.shared_gate_up);
                collect(&m.layer.moe.shared_down);
            }
            let ms: [i32; 15] = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 20, 24, 32, 40, 48];
            for ((n, k), zw) in fp8_weights {
                kcheck(unsafe { ffi::zf_fp8_prewarm_weight(fb.raw(), zw, ms.as_ptr(), ms.len() as i32, stream.raw()) }, "zf_fp8_prewarm_weight")?;
                kcheck(unsafe {
                    ffi::zf_fp8_prewarm_heuristic(
                        fb.raw(),
                        n,
                        k,
                        n,
                        PREFILL_ALGO_PREWARM_MS.as_ptr(),
                        PREFILL_ALGO_PREWARM_MS.len() as i32,
                    )
                }, "zf_fp8_prewarm_heuristic")?;
            }
            for ((n, k), zw) in fp4_weights {
                kcheck(unsafe { ffi::zf_nvfp4_prewarm_weight(fb.raw(), zw, ms.as_ptr(), ms.len() as i32, stream.raw()) }, "zf_nvfp4_prewarm_weight")?;
                kcheck(unsafe {
                    ffi::zf_nvfp4_prewarm_heuristic(
                        fb.raw(),
                        n,
                        k,
                        n,
                        PREFILL_ALGO_PREWARM_MS.as_ptr(),
                        PREFILL_ALGO_PREWARM_MS.len() as i32,
                    )
                }, "zf_nvfp4_prewarm_heuristic")?;
            }
            Some(fb)
        } else {
            None
        };
        unsafe { stream.memset(s.x_nvfp4_sf.ptr(), 0, s.x_nvfp4_sf.bytes())? };
        let mut gdn_buf_sel_host = PinnedBuffer::<i32>::new(total_slots)?;
        gdn_buf_sel_host.as_mut_slice().fill(0);
        let gdn_buf_sel_dev = DeviceBuffer::alloc(total_slots * 4)?;
        unsafe { stream.memset(gdn_buf_sel_dev.ptr(), 0, total_slots * 4)? };
        let gdn_pingpong = arch.linear_k_dim == 128
            && arch.linear_v_dim == 128
            && gdn_ssm.len() == slots.n_linear
            && gdn_ssm.first().is_some_and(|r| r.rank1.is_some());
        let gdn_buf_sel_done = Event::new()?;
        let mut gdn_ring_len_host = PinnedBuffer::<i32>::new(total_slots)?;
        gdn_ring_len_host.as_mut_slice().fill(0);
        let gdn_ring_len_dev = DeviceBuffer::alloc(total_slots * 4)?;
        unsafe { stream.memset(gdn_ring_len_dev.ptr(), 0, total_slots * 4)? };
        let gdn_ring_len_done = Event::new()?;
        let gdn_ring_cap = if gdn_treewy == 2 && gdn_pingpong && gdn_replay_ptrs_dev.is_some() {
            gdn_rank1_cap
        } else {
            0
        };
        let gdn_ring_pending_base = vec![0i32; total_slots];
        let gdn_slot_used_replay = vec![false; total_slots];
        // Dedicated H2D staging for restore_prefix_batch (never borrow self.post.params_i across
        // async launches, or subsequent mtp_draft_sampled_batch / process_inner overwrites slot IDs in flight).
        let restore_meta = staged::<i32>((2 * bm).max(2))?;
        let restore_meta_done = Event::new()?;
        let soft_cap = cfg.max_tokens * MAX_SOFT_K;
        let soft_ids = staged::<i32>(soft_cap)?;
        let soft_weights = staged::<f32>(soft_cap)?;
        let soft_upload_done = Event::new()?;
        let ncm = match &cfg.ncm_sidecar {
            Some(p) => Some(NcmSidecar::load_with_overrides(p, &arch, total_slots, rm, &stream, false, cfg.ncm_cram)?),
            None => None,
        };
        let decision = match &cfg.decision_sidecar {
            Some(p) => {
                let head = super::decision::DecisionHead::load(p, true)
                    .with_context(|| format!("loading decision sidecar {}", p.display()))?;
                ensure!(
                    head.cfg.hidden_size == arch.hidden_size,
                    "decision sidecar hidden_size {} != model hidden_size {}",
                    head.cfg.hidden_size,
                    arch.hidden_size
                );
                let lm_table = super::decision::LmHeadTable::open(&bundle.dir)
                    .context("opening bundle lm_head table for decision sidecar")?;
                Some((head, lm_table))
            }
            None => None,
        };
        let spotlight_profile = match &cfg.spotlight_profile {
            Some(p) => super::spotlight::SpotlightHeadProfile::load(p, &arch)?,
            None => super::spotlight::SpotlightHeadProfile::default_for_arch(&arch),
        };
        let embed_sidecar = match &cfg.embed_sidecar {
            Some(p) => Some(super::spotlight::EmbedSidecar::load(p, &arch, cfg.max_tokens)?),
            None => None,
        };
        let action_predictor = match &cfg.action_predictor {
            Some(p) => {
                let expected_sha = bundle
                    .meta
                    .base_model_sha
                    .clone()
                    .filter(|s| !s.is_empty())
                    .or_else(|| super::action_predictor::compute_base_bundle_sha(&bundle.dir).ok());
                let ap = super::action_predictor::ActionPredictorSidecar::load(p, expected_sha.as_deref(), &arch)
                    .with_context(|| format!("loading action predictor sidecar {}", p.display()))?;
                eprintln!(
                    "[zinfer] action predictor loaded: {} (tensors={}, stop_layer={}, vram={:.2} MiB, wam_v25={}, grid={}, psg={}, flow={})",
                    ap.meta.path.display(),
                    ap.meta.tensor_count,
                    ap.cfg().preferred_stop_layer,
                    ap.vram_bytes as f64 / (1024.0 * 1024.0),
                    ap.cfg().enable_wam_v25,
                    ap.cfg().enable_wam_spatial_grid,
                    ap.cfg().enable_wam_progressive_subgoals,
                    ap.cfg().enable_wam_flow_control,
                );
                Some(ap)
            }
            None => None,
        };

        let mut plugins = crate::plugin::PluginRegistry::new(stream.raw());
        let plugin_meta = crate::plugin::ZfEngineMeta {
            struct_size: std::mem::size_of::<crate::plugin::ZfEngineMeta>() as u32,
            hidden_size: arch.hidden_size as i32,
            num_layers: arch.num_layers() as i32,
            num_q_heads: arch.num_q_heads as i32,
            num_kv_heads: arch.num_kv_heads as i32,
            vocab_size: arch.vocab_size as i32,
            d_concept: ncm.as_ref().map_or(0, NcmSidecar::d_concept) as i32,
            embed_dim: embed_sidecar.as_ref().map_or(0, |s| s.cfg.d_embed) as i32,
            has_ncm: i32::from(ncm.is_some()),
            has_decision: i32::from(decision.is_some()),
            has_embed_sidecar: i32::from(embed_sidecar.is_some()),
            kv_dtype: cfg.kv_dtype.code(),
            cuda_stream: stream.raw().cast(),
        };
        for (p_path, p_cfg) in &cfg.plugins {
            let info = plugins
                .load(p_path, p_cfg.as_deref(), plugin_meta)
                .with_context(|| format!("loading C ABI plugin {}", p_path.display()))?;
            eprintln!("[zinfer] loaded C ABI plugin {} v{} (caps=0x{:x})", info.name, info.version, info.caps);
        }
        let expert_stage = ExpertStageScratch::alloc_if_needed(&w, &arch, &cfg)?;
        if let Some(ref stg) = expert_stage {
            eprintln!(
                "[zinfer] expert DMA stage: cap={} experts ({:.2} MiB GPU scratch, copy-engine H2D active for {}/{} offloaded layers)",
                stg.stage_cap,
                stg.vram_bytes() as f64 / (1u64 << 20) as f64,
                w.host_expert_layers,
                arch.num_layers(),
            );
        }
        stream.synchronize()?;
        let mut engine = Self {
            arch,
            loop_cfg,
            slots,
            stream,
            blas,
            w,
            ple,
            kv,
            n_blocks,
            n_aux_blocks,
            total_slots,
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
            block_tables_dirty: vec![None; total_slots],
            block_tables_done,
            block_tables_pending: false,
            ckpt_gpu,
            ckpt_cpu,
            snapshots,
            prefix_lens: vec![0; total_slots],
            prefix_gdn_layers: 0,
            prefix_kv_layers: 0,
            gdn_replay_ptrs_dev,
            prefix_copy_descs_dev,
            prefix_copy_count,
            prefix_copy_count_base,
            undo_spans_host,
            undo_spans_dev,
            undo_spans_done,
            undo_spans_pending: [false; 8],
            undo_spans_cursor: 0,
            trunk_undo,
            mtp_undo,
            s,
            workspace,
            loopres,
            meta,
            mtp_meta,
            soft_ids,
            soft_weights,
            soft_upload_done,
            soft_pending: false,
            ncm,
            decision,
            spotlight_profile,
            embed_sidecar,
            action_predictor,
            plugins,
            attn_res_bias,
            steering: None,
            wsp_version: 0,
            graphs: HashMap::new(),
            loopres_stage_graphs: HashMap::new(),
            mtp_graphs: HashMap::new(),
            mtp_graph_hits: HashMap::new(),
            mtp_extend_draft_graphs: HashMap::new(),
            mtp_draft_chain_graphs: HashMap::new(),
            mtp_verify_graphs: HashMap::new(),
            mtp_spec_bufs: None,
            mtp_batch_verify_graphs: HashMap::new(),
            mtp_batch_spec_bufs: None,
            fused_lm_topk_enabled: parse_env_bool_flag(
                std::env::var("ZINFER_M31_FUSED_LM_TOPK").ok().as_deref(),
                true,
            ),
            fp8_scaled_topk_enabled: parse_env_bool_flag(
                std::env::var("ZINFER_FP8_TOPK_SCALED").ok().as_deref(),
                true,
            ),
            fp8_scaled_topk_max_rows: std::env::var("ZINFER_FP8_TOPK_SCALED_MAX_ROWS")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(Self::DEFAULT_FP8_SCALED_TOPK_MAX_ROWS)
                .min(32),
            gdn_verify_chunk: parse_env_bool_flag(
                std::env::var("ZINFER_GDN_VERIFY_CHUNK").ok().as_deref(),
                true,
            ),
            gdn_treewy,
            gdn_rank1_cap,
            gdn_ring_cap,
            moe_hfma2: parse_env_bool_flag(
                std::env::var("ZINFER_MOE_HFMA2").ok().as_deref(),
                true,
            ),
            moe_prepack_h2: parse_env_bool_flag(
                std::env::var("ZINFER_MOE_PREPACK_H2").ok().as_deref(),
                true,
            ),
            moe_sm120_mma: parse_moe_sm120_mma_env(
                std::env::var("ZINFER_MOE_SM120_MMA").ok().as_deref(),
                crate::cuda::runtime::current_device_cc().0,
            )
            .0,
            moe_sm120_mma_mode: parse_moe_sm120_mma_env(
                std::env::var("ZINFER_MOE_SM120_MMA").ok().as_deref(),
                crate::cuda::runtime::current_device_cc().0,
            )
            .1,
            moe_sm120_mma_g16: parse_env_bool_flag(
                std::env::var("ZINFER_MOE_SM120_MMA_G16").ok().as_deref(),
                DEFAULT_MOE_SM120_MMA_G16,
            ),
            moe_sm120_mma_min_t: std::env::var("ZINFER_MOE_SM120_MMA_MIN_T")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(DEFAULT_MOE_SM120_MMA_MIN_T)
                .max(2),
            moe_sm120_mma_group_min_t: std::env::var("ZINFER_MOE_SM120_MMA_GROUP_MIN_T")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(4)
                .max(2),
            dora_fused_mode: parse_dora_fused_mode(
                std::env::var("ZINFER_DORA_FUSED").ok().as_deref(),
                DEFAULT_DORA_FUSED_MODE,
            ),
            sealkv_tail_blocks,
            opt_block_verify: parse_env_bool_flag(
                std::env::var("ZINFER_OPT_BLOCK_VERIFY").ok().as_deref(),
                DEFAULT_OPT_BLOCK_VERIFY,
            ),
            dflash2_mf_prune: DFlash2MfPruneConfig::from_env(),
            dflash2_mf_prune_stats: DFlash2MfPruneStats::default(),
            dflash2_hybridspec: DFlash2HybridSpecConfig::from_env(),
            dflash2_hybridspec_stats: DFlash2HybridSpecStats::default(),
            dflash2_async_foresight: DFlash2AsyncForesightConfig::from_env(),
            dflash2_foresight_sm: DFlash2ForesightStateMachine::default(),
            exp01_tracer: None,
            shared_expert_nvfp4: prec.shared_expert_nvfp4,
            tree_spec: super::tree_spec::parse_tree_spec_env(
                std::env::var("ZINFER_TREE_SPEC").ok().as_deref(),
            ),
            treespark_cuda_graph: parse_env_bool_flag(
                std::env::var("ZINFER_TREESPARK_CUDA_GRAPH").ok().as_deref(),
                true,
            ),
            treespark_commit_graph: parse_env_bool_flag(
                std::env::var("ZINFER_TREESPARK_COMMIT_GRAPH").ok().as_deref(),
                true,
            ),
            dflash2_gpu_tree: parse_env_bool_flag(
                std::env::var("ZINFER_DFLASH2_GPU_TREE").ok().as_deref(),
                true,
            ),
            qsa_mt_attn_mode: QsaMtAttnMode::parse(
                std::env::var("ZINFER_QSA_MT_ATTN").ok().as_deref(),
            ),
            snapshot_graphs: HashMap::new(),
            prefix_graphs: HashMap::new(),
            graph_oom_disabled: false,
            gdn_buf_sel_host,
            gdn_buf_sel_dev,
            gdn_buf_sel_done,
            gdn_buf_sel_pending: false,
            gdn_buf_sel_dirty: false,
            gdn_pingpong,
            gdn_ring_len_host,
            gdn_ring_len_dev,
            gdn_ring_len_done,
            gdn_ring_len_pending: false,
            gdn_ring_len_dirty: false,
            gdn_ring_pending_base,
            gdn_slot_used_replay,
            restore_meta,
            restore_meta_done,
            restore_meta_pending: false,
            schedules,
            ple_rows,
            post: PostBufs::default(),
            mm_bufs: MmBufs::default(),
            slot_rope_delta: vec![0; total_slots],
            n_logit_rows: 0,
            n_draft_rows: 0,
            last_main_t: 0,
            mtp_rows_out: Vec::with_capacity(bm),
            spec_rt: None,
            dflash2_rt: None,
            loopmax_rt: None,
            treespark_rt: None,
            dloop_cfg,
            kv_surgeon,
            fp8_blas,
            cublas_bf16_min_m: std::env::var("ZINFER_CUBLAS_BF16_MIN_M").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            moe_group_min_t: std::env::var("ZINFER_MOE_GROUP_MIN_T").ok().and_then(|v| v.parse().ok()).unwrap_or(16),
            nvfp4_moe_group_min_t: std::env::var("ZINFER_NVFP4_MOE_GROUP_MIN_T")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(DEFAULT_NVFP4_MOE_GROUP_MIN_T),
            nvfp4_moe_lowm_dedup: parse_env_bool_flag(
                std::env::var("ZINFER_NVFP4_MOE_LOWM_DEDUP").ok().as_deref(),
                false,
            ),
            nvfp4_moe_lowm_dedup_min_t: std::env::var("ZINFER_NVFP4_MOE_LOWM_DEDUP_MIN_T")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(DEFAULT_NVFP4_MOE_LOWM_DEDUP_MIN_T)
                .clamp(2, DEFAULT_NVFP4_MOE_LOWM_DEDUP_MAX_T),
            nvfp4_moe_lowm_hfma2: parse_env_bool_flag(
                std::env::var("ZINFER_NVFP4_MOE_LOWM_HFMA2").ok().as_deref(),
                true,
            ),
            ple_mmap,
            small_n_max: std::env::var("ZINFER_SMALL_N_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(4),
            expert_stage: expert_stage.map(std::cell::RefCell::new),
            load_time_s: t0.elapsed().as_secs_f64(),
            cfg,
        };
        // Mission #36 / #38 / #39 / #41 / #42 / #44: Runtime kernel ablation policy toggles (`0% T==1` touch).
        // - `ZINFER_MOE_GATEUP_R4=0` (vectorized LDG.E.128 `r2` for all T>=2; eliminates +0.38..+0.60ms regression)
        // - `ZINFER_MOE_DOWN_R4=1` (`r4` 8 rows/warp for T>=4; set 0 to A/B `r2`)
        // - `ZINFER_MOE_HFMA2=1` (Mission #39 normalized `__half2` `__hfma2` for T>=2 GateUp/Down; set 0 for FP32 A/B)
        // - `ZINFER_MOE_SM120_MMA=auto|0|1|2` + `ZINFER_MOE_SM120_MMA_MIN_T=64` (Mission #44 Blackwell SM120 NVFP4 MMA strictly on prefill `T>=64`; `T<64` stays HFMA2)
        // - `ZINFER_DORA_FUSED=1` (Mission #44 single-launch multi-branch fused BF16 DoRA micro-kernel; 0 = legacy 2-launch)
        // - `ZINFER_SEALKV_TAIL_BLOCKS=4` (Mission #44 recent-64 FP16 unquantized tail ring for `sealkv2_qjl`)
        // - `ZINFER_GDN_SPLITV4=1` (4-way V-split rank-1 GDN for B<=4; set 0 to A/B baseline `gdn_recurrent128_rank1`)
        // - `ZINFER_GDN_VERIFY_CHUNK=1` (Mission #38 chunk-8 splitv4 verify kernel with hoisted smem preload + fused rank-1 update)
        // - `ZINFER_GDN_TREEWY=0|1|2` (Mission #42 `1` = TreeWY Compact-WY verify + 1-barrier WY rollback, `2` = ReplaySSM `L=16` ring)
        let moe_gateup_r4 = parse_env_bool_flag(std::env::var("ZINFER_MOE_GATEUP_R4").ok().as_deref(), false);
        let moe_down_r4 = parse_env_bool_flag(std::env::var("ZINFER_MOE_DOWN_R4").ok().as_deref(), true);
        let gdn_splitv4 = parse_env_bool_flag(std::env::var("ZINFER_GDN_SPLITV4").ok().as_deref(), true);
        let gdn_verify_chunk = engine.gdn_verify_chunk;
        let gdn_treewy_mode = engine.gdn_treewy;
        let moe_hfma2 = engine.moe_hfma2;
        let moe_sm120_mma = engine.moe_sm120_mma;
        let moe_sm120_mma_g16 = moe_sm120_mma > 0 && engine.moe_sm120_mma_g16;
        let sealkv_tail_blocks_i32 = engine.sealkv_tail_blocks as i32;
        unsafe {
            ffi::zf_nvfp4_moe_set_policy(i32::from(moe_gateup_r4), i32::from(moe_down_r4));
            ffi::zf_nvfp4_moe_set_hfma2(i32::from(moe_hfma2));
            ffi::zf_nvfp4_moe_set_sm120_mma(moe_sm120_mma);
            ffi::zf_nvfp4_moe_set_sm120_mma_g16(i32::from(moe_sm120_mma_g16));
            ffi::zf_gdn_set_splitv4(i32::from(gdn_splitv4));
            ffi::zf_gdn_set_verify_chunk(i32::from(gdn_verify_chunk));
            ffi::zf_gdn_set_treewy(gdn_treewy_mode);
            ffi::zf_sealkv2_qjl_set_tail_blocks(sealkv_tail_blocks_i32);
        }
        if let Some(lm_path) = engine.cfg.loopmax_drafter.clone() {
            let lm_bundle = super::hyperspec::CopiedAttentionBundle::open(&lm_path, true)?;
            engine.load_loopmax_drafter(&lm_bundle)?;
        }
        if let Some(d2_path) = engine.cfg.dflash2_dir.clone() {
            let d2_bundle = super::spec_drafter::DFlash2Bundle::open(&d2_path)?;
            engine.load_dflash2_drafter(&d2_bundle)?;
        }
        if let Ok((free, total)) = mem_info()
            && let Some(msg) = low_vram_headroom_warning(free, total)
        {
            eprintln!("{msg}");
        }
        Ok(engine)
    }

    /// Evict every cached CUDA graph across trunk, LoopRes stages, MTP, snapshots, prefixes,
    /// and DFlash-2 draft/verify caches to reclaim VRAM on `cudaErrorMemoryAllocation`.
    pub(crate) fn clear_all_cuda_graphs(&mut self) -> usize {
        let mut n = self.graphs.len()
            + self.loopres_stage_graphs.len()
            + self.mtp_graphs.len()
            + self.mtp_extend_draft_graphs.len()
            + self.mtp_draft_chain_graphs.len()
            + self.mtp_verify_graphs.len()
            + self.mtp_batch_verify_graphs.len()
            + self.snapshot_graphs.len()
            + self.prefix_graphs.len();
        self.graphs.clear();
        self.loopres_stage_graphs.clear();
        self.mtp_graphs.clear();
        self.mtp_extend_draft_graphs.clear();
        self.mtp_draft_chain_graphs.clear();
        self.mtp_verify_graphs.clear();
        self.mtp_batch_verify_graphs.clear();
        self.snapshot_graphs.clear();
        self.prefix_graphs.clear();
        if let Some(rt) = self.dflash2_rt.as_mut() {
            n += rt.draft_graphs.len() + rt.ctx_ring_graphs.len() + rt.verify_graphs.len();
            rt.draft_graphs.clear();
            rt.ctx_ring_graphs.clear();
            rt.verify_graphs.clear();
        }
        if let Some(ts) = self.treespark_rt.as_mut() {
            n += ts.verify_graphs.len() + ts.commit_graphs.len();
            ts.verify_graphs.clear();
            ts.commit_graphs.clear();
        }
        n
    }

    /// Mission #38 / #40: Default upper row bound for raw cuBLASLt FP8 `lm_head` + fused SM-tiled
    /// scaled Top-K (`zf_topk_tiled_scaled`, dispatching `r4` for `rows >= 12` with 4× smem
    /// `col_scales` reuse across Harbor `B=4` verify `T=12..24`, `r2` for `5..=11`, `r1` for `2..=4`).
    /// Override via `ZINFER_FP8_TOPK_SCALED_MAX_ROWS` (e.g. `8` for M39 A/B or `0` to disable).
    pub(crate) const DEFAULT_FP8_SCALED_TOPK_MAX_ROWS: usize = 24;

    /// Mission #38: CUDA graph eligibility gate for `forward_seqs`.
    /// Allows both uniform batches (`t == b * max_len`) and bounded heterogeneous multi-stream
    /// speculative verify batches (`save_spec_prefixes && b in 2..=4 && max_len in 2..=8`), keeping
    /// `mtp_adaptive` / `amtp` multi-stream Harbor serving 100% CUDA-graphed even when concurrent
    /// streams prune to different draft lengths (`GraphKey::multi_tok` distinguishes `max_len > 1`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_graphable(
        prof: bool,
        workspace: bool,
        cuda_graphs: bool,
        has_expert_stage: bool,
        b: usize,
        t: usize,
        max_len: usize,
        save_spec_prefixes: bool,
        early_exit: bool,
        has_pos_3d: bool,
        n_mm: usize,
    ) -> bool {
        let shape_ok = t == b.saturating_mul(max_len)
            || (save_spec_prefixes
                && (2..=4).contains(&b)
                && (2..=8).contains(&max_len)
                && t > b
                && t < b.saturating_mul(max_len));
        !prof
            && !workspace
            && cuda_graphs
            && !has_expert_stage
            && max_len <= 17
            && t <= 128
            && shape_ok
            && !early_exit
            && !has_pos_3d
            && n_mm == 0
    }

    /// Mission #33 / #39 / #56: Regime gate for fused `lm_head` + Tile-Local Top-K.
    /// - NVFP4 fused tile-TopK eliminates dense logits DRAM traffic for `rows <= 24` (`m1` for `1`,
    ///   `m4` for `2..=4`, and 2D row-chunked `m8` for `5..=24` covering `DFlash-2 K=16` `rows=17`).
    /// - FP8 fused tile-TopK (`fp8_lm_head_tile_topk_m1_k2048_kernel` `__hfma2`) wins at `rows == 1`;
    ///   `rows >= 2` uses cuBLASLt FP8 Tensor Cores + `zf_topk_tiled` / `zf_topk_tiled_scaled`.
    pub(crate) fn fused_lm_head_tile_topk_allowed(qtype: i32, rows: usize, k: usize) -> bool {
        if rows == 0 || k == 0 || k > 20 {
            return false;
        }
        match qtype {
            ffi::ZF_Q_NVFP4 => rows <= 24,
            ffi::ZF_Q_FP8 => rows == 1,
            _ => false,
        }
    }

    /// Mission #35 / #36 / #38: Regime gate for raw cuBLASLt FP8 `lm_head` (`zf_fp8_linear_prequant_raw`)
    /// fused directly into SM-tiled scaled Top-K (`zf_topk_tiled_scaled`).
    /// Mission #38 adds 2-row-per-CTA smem-cached `col_scales` (`topk_tiled_f32_scaled_r2_kernel`)
    /// for `rows >= 5`, unlocking `rows in 2..=max_rows` (default `max_rows = 8`; `T == 1` excluded).
    pub(crate) fn fp8_scaled_topk_verify_allowed_with_max(
        qtype: i32,
        rows: usize,
        vocab: usize,
        k_dim: usize,
        k: usize,
        max_rows: usize,
    ) -> bool {
        max_rows >= 2
            && qtype == ffi::ZF_Q_FP8
            && (2..=max_rows).contains(&rows)
            && vocab > 0
            && (vocab & 15) == 0
            && k_dim > 0
            && (k_dim & 15) == 0
            && (1..=32).contains(&k)
    }

    #[cfg(test)]
    pub(crate) fn fp8_scaled_topk_verify_allowed(
        qtype: i32,
        rows: usize,
        vocab: usize,
        k_dim: usize,
        k: usize,
    ) -> bool {
        Self::fp8_scaled_topk_verify_allowed_with_max(
            qtype,
            rows,
            vocab,
            k_dim,
            k,
            Self::DEFAULT_FP8_SCALED_TOPK_MAX_ROWS,
        )
    }

    /// Mission #35 / #36: Regime gate for shared-KV multi-token clustered paged QSA attention
    /// (`zf_attn_paged_mt`, `kGroupT = 4`, 0% `T == 1` touch).
    /// Live GPU 1 M35 ablation proved 220-reg 1-CTA/SM occupancy collapse costs `+0.25..+0.53 ms`
    /// on short/medium prompts where KV is L2-cached. Under `Auto` (default), activate only when
    /// `kv_len >= QSA_MT_ATTN_MIN_KV_LEN` (4096) where HBM KV reuse outweighs occupancy loss.
    pub(crate) fn qsa_mt_attn_allowed(
        mode: QsaMtAttnMode,
        b: usize,
        t: usize,
        use_select: bool,
        window_blocks: usize,
        kv_len: usize,
    ) -> bool {
        b == 1
            && (2..=8).contains(&t)
            && !use_select
            && window_blocks == 0
            && match mode {
                QsaMtAttnMode::Off => false,
                QsaMtAttnMode::Force => true,
                QsaMtAttnMode::Auto => kv_len >= QSA_MT_ATTN_MIN_KV_LEN,
            }
    }

    /// Capture a CUDA graph for `body`, recovering automatically from `cudaErrorMemoryAllocation`
    /// by evicting cached graphs and retrying once before falling back to eager stream execution.
    pub(crate) fn capture_or_eager<F>(&mut self, site: &str, body: F) -> Result<GraphCaptureOutcome<CudaGraph>>
    where
        F: Fn(&Self) -> Result<()>,
    {
        capture_graph_with_oom_recovery(
            self,
            site,
            |e| e.graph_oom_disabled,
            |e| e.graph_oom_disabled = true,
            |e| CudaGraph::capture(&e.stream, || body(e)),
            Self::clear_all_cuda_graphs,
            |e| body(e),
        )
    }
    fn alloc_scratch(arch: &ArchConfig, lp: Option<&LoopConfig>, cfg: &EngineConfig, w: &ModelWeights, sealkv_tail_blocks: usize) -> Result<Scratch> {
        let (tm, bm, rm) = (cfg.max_tokens, cfg.max_seqs, cfg.max_logit_rows);
        let total_slots = bm + usize::from(cfg.aux_slot);
        let d = arch.hidden_size;
        let hcd = arch.hc_dim();
        let lo_cols = super::weights::hc_down_padded_rows(arch.hc_low_rank + arch.hc_count);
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
        let loop_tm = if lp.is_some() { tm } else { 0 };
        let loop_bm = if lp.is_some() { bm } else { 0 };
        let u_init = f32buf(loop_tm * d)?;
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
            hmean: f32buf(loop_tm * d)?,
            hlayer_in: f32buf(loop_tm * d)?,
            u_state: f32buf(loop_tm * d)?,
            u_tmp: f32buf(loop_tm * d)?,
            u_init,
            u_norm: f32buf(loop_tm * d)?,
            u_mlp: f32buf(loop_tm * d)?,
            tok_u: f32buf(loop_tm)?,
            tok_u_tmp: f32buf(loop_tm)?,
            pf_g: f32buf(loop_tm * is)?,
            pf_up: f32buf(loop_tm * is)?,
            pf_ug: f32buf(loop_tm * is)?,
            pf_uup: f32buf(loop_tm * is)?,
            pf_uact: f32buf(loop_tm * is)?,
            ctx: f32buf(loop_tm * d)?,
            proj: f32buf(loop_tm * d)?,
            slot_ctx: f32buf(loop_bm * m * d)?,
            slot_vecs: f32buf(loop_bm * m * d)?,
            cram_e: f32buf(loop_bm)?,
            e_cur: f32buf(loop_bm)?,
            e_prev: f32buf(loop_bm)?,
            p_cont: f32buf(loop_bm)?,
            halt_host: PinnedBuffer::new(bm)?,
            grad: f32buf(loop_bm * d)?,
            eh_scratch: f32buf(loop_bm * (4 * d + h1 + h2))?,
            hist,
            hist_ptrs,
            head_in: f32buf(rm.max(bm) * hcd)?,
            last_hidden: f32buf(if cfg.ncm_sidecar.is_some() { rm * d } else { 0 })?,
            logits: f32buf(rm * arch.vocab_size)?,
            mtp_h: f32buf(mtp_rows * hcd)?,
            mtp_res: f32buf(mtp_rows * hcd)?,
            mtp_e: f32buf(mtp_rows * d)?,
            mtp_fe: f32buf(mtp_rows * d)?,
            mtp_hn: f32buf(mtp_rows * hcd)?,
            draft_logits: f32buf(if has_mtp { bm * arch.vocab_size } else { 0 })?,
            idx_tail_tmp: DeviceBuffer::alloc((total_slots * (arch.indexer_compress_ratio - 1) * arch.indexer_head_dim * 4).max(4))?,
            sealkv_sink_tmp: DeviceBuffer::alloc(
                if cfg.kv_dtype.is_sealkv() { total_slots * 2 * ZF_KV_BLOCK * arch.num_kv_heads * arch.head_dim * 2 } else { 4 },
            )?,
            sealkv_tail_tmp: DeviceBuffer::alloc(
                if cfg.kv_dtype.is_sealkv() {
                    total_slots * sealkv_tail_blocks * 2 * ZF_KV_BLOCK * arch.num_kv_heads * arch.head_dim * 2
                } else {
                    4
                },
            )?,
            x_bf16: DeviceBuffer::alloc(tm.max(64) * hcd.max(arch.attn_out_dim()).max(arch.gdn_value_dim()).max(5 * d).max(8192) * 2)?,
            x_fp8: DeviceBuffer::alloc(
                (tm * arch.hc_count * d)
                    .max(tm.max(64) * hcd.max(arch.attn_out_dim()).max(arch.gdn_value_dim()).max(5 * d).max(8192)),
            )?,
            x_fp8_scales: f32buf((tm * arch.hc_count).max(64))?,
            x_nvfp4_sf: DeviceBuffer::alloc(unsafe {
                ffi::zf_nvfp4_scales_bytes(
                    (tm * arch.hc_count).max(64) as i32,
                    hcd.max(arch.attn_out_dim()).max(arch.gdn_value_dim()).max(5 * d).max(8192) as i32,
                )
            })?,
            moe_u_exp: DeviceBuffer::alloc(256 * 4)?,
            moe_u_off: DeviceBuffer::alloc(256 * 4)?,
            moe_u_cnt: DeviceBuffer::alloc(256 * 4)?,
            moe_u_pairs: DeviceBuffer::alloc((tm * k).max(64 * k).max(256) * 4)?,
            moe_u_num: DeviceBuffer::alloc(4)?,
            moe_act_h2: DeviceBuffer::alloc((tm * k * arch.moe_intermediate.max(512) * 2).max(tm * d * 2))?,
            moe_act_scales: f32buf((tm * k).max(tm).max(64))?,
            moe_act_sf: DeviceBuffer::alloc((tm * k * (arch.moe_intermediate.max(512) / 16)).max(tm * (d / 16)).max(4096))?,
            dora_tmp_f32: DeviceBuffer::alloc(if w.dora_max_rank > 0 { tm * w.dora_max_rank * 4 } else { 4 })?,
            dora_tmp_bf16: DeviceBuffer::alloc(if w.dora_max_rank > 0 { tm * w.dora_max_rank * 2 } else { 4 })?,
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
            self.block_tables_done.synchronize().context("upload_block_tables")?;
            self.block_tables_pending = false;
        }
        let mut copies = Vec::new();
        for range in self.block_tables_dirty.iter_mut().flatten() {
            self.block_tables_stage.as_mut_slice()[range.clone()].copy_from_slice(&self.block_tables_host[range.clone()]);
            copies.push((
                self.block_tables.at::<i32>(range.start).cast(),
                unsafe { self.block_tables_stage.as_ptr().add(range.start) }.cast_const().cast(),
                range.len() * 4,
            ));
        }
        unsafe { self.stream.h2d_batch(&copies)? };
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
        if !mtp {
            self.upload_gdn_buf_sel()?;
        }
        let meta = if mtp { &mut self.mtp_meta } else { &mut self.meta };
        meta.prepare(if mtp { "mtp" } else { "main" })?;
        // Tight packing depends only on the active shape (part of the graph key).
        let (o_tok, o_seq, o_slot, o_pos, o_map, o_cu) = (0, t, 2 * t, 3 * t, 4 * t, 5 * t);
        let o_ids = o_cu + b + 1;
        let o_rows = o_ids + b;
        let o_src = o_rows + rows;
        let o_rpos = o_src + if mtp { t } else { 0 };
        let h = meta.host.as_mut_slice();
        let mut ti = 0;
        let mut ri = 0;
        let mut max_len = 0;
        let mut max_pos = 0;
        h[o_cu] = 0;
        let slot_limit = if mtp { self.cfg.max_seqs } else { self.total_slots };
        let blk_limit = self.n_blocks + self.n_aux_blocks;
        for (bi, (slot, toks, start, all, src)) in seqs.enumerate() {
            ensure!(slot < slot_limit, "slot {slot} out of range (limit {slot_limit})");
            ensure!(!toks.is_empty(), "empty sequence in forward");
            h[o_ids + bi] = slot as i32;
            max_len = max_len.max(toks.len());
            let rope_delta = self.slot_rope_delta[slot];
            for (j, &tok) in toks.iter().enumerate() {
                ensure!((tok as usize) < self.arch.vocab_size, "token id {tok} outside the {}-token vocabulary", self.arch.vocab_size);
                let pos = start + j;
                let blk = pos / ZF_KV_BLOCK;
                ensure!(blk < self.max_blocks, "position {pos} exceeds max_seq_len");
                let phys = if mtp {
                    (slot * self.mtp_window_blocks + (blk % self.mtp_window_blocks)) as i32
                } else {
                    let p = self.block_tables_host[slot * self.max_blocks + blk];
                    ensure!(p >= 0 && (p as usize) < blk_limit, "slot {slot} has no KV block for position {pos}");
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
                h[o_rpos + ti] = (pos as i32).saturating_add(rope_delta).max(0);
                if all || j + 1 == toks.len() {
                    h[o_rows + ri] = ti as i32;
                    ri += 1;
                }
                max_pos = max_pos.max(start + j);
                ti += 1;
            }
            h[o_cu + bi + 1] = ti as i32;
        }
        meta.upload(&self.stream, o_rpos + t)?;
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
            max_pos,
            tokens: meta.d(o_tok),
            token_seq: meta.d(o_seq),
            token_slot: meta.d(o_slot),
            positions: meta.d(o_pos),
            rope_positions: meta.d(o_rpos),
            slot_mapping: meta.d(o_map),
            cu: meta.d(o_cu),
            slot_ids: meta.d(o_ids),
            logit_rows: meta.d(o_rows),
            src_rows: if mtp { meta.d(o_src) } else { ptr::null() },
            use_select,
            save_spec_prefixes: false,
            preview_p1_batched: false,
            gdn_replay_ssm: false,
            tree_parent_idx: ptr::null(),
            tree_parent_stride: 0,
            soft_k: 0,
            ncm_active: false,
            pos_3d: ptr::null(),
            mm_rows: ptr::null(),
            mm_embeds: ptr::null(),
            n_mm: 0,
        })
    }

    fn upload_ple(&mut self, seqs: &[StepSeq<'_>], t: usize) -> Result<()> {
        let Some(g) = &self.ple else { return Ok(()) };
        if self.s.ple_pending {
            self.s.ple_upload_done.synchronize().context("upload_ple")?;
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

    pub(crate) fn embed_tokens(&self, tokens: *const i32, t: usize, n_streams: usize, out: *mut f32) -> Result<()> {
        let ew = self.w.embed.zf();
        let d = self.arch.hidden_size as i32;
        let st = self.stream.raw();
        if ew.qtype == ffi::ZF_Q_W4G128 {
            k!(zf_embed_w4(ew.data.cast(), ew.scales, tokens, t as i32, d, n_streams as i32, out, st));
        } else {
            k!(zf_embed(ew.data.cast(), tokens, t as i32, d, n_streams as i32, out, st));
        }
        Ok(())
    }

    fn embed_input(&self, f: &Fwd, n_streams: usize, out: *mut f32) -> Result<()> {
        if f.soft_k == 0 {
            self.embed_tokens(f.tokens, f.t, n_streams, out)?;
        } else {
            let ew = self.w.embed.zf();
            let d = self.arch.hidden_size as i32;
            let st = self.stream.raw();
            let ids = self.soft_ids.1.as_ptr::<i32>();
            let ws = self.soft_weights.1.as_ptr::<f32>();
            if ew.qtype == ffi::ZF_Q_W4G128 {
                k!(zf_embed_w4_soft(ew.data.cast(), ew.scales, ids, ws, f.t as i32, f.soft_k as i32, d, n_streams as i32, out, st));
            } else {
                k!(zf_embed_soft(ew.data.cast(), ids, ws, f.t as i32, f.soft_k as i32, d, n_streams as i32, out, st));
            }
        }
        if f.n_mm > 0 {
            let d = self.arch.hidden_size as i32;
            k!(zf_scatter_mm_embeds_bf16(f.mm_embeds, f.mm_rows, f.n_mm as i32, d, n_streams as i32, out, self.stream.raw()));
        }
        Ok(())
    }

    /// Add optional fused BF16 DoRA/LoRA delta branches attached to one or more dense `DeviceLinear`s
    /// sharing the same input `x_f32`:
    /// `y_i[:, row_offset..row_offset+out_dim] += scale * ((x @ A^T) @ B^T)`.
    ///
    /// Mission #44 + #45 Pillar 2: when `self.dora_fused` is enabled and `m <= ZF_DORA_FUSED_MAX_M` (32),
    /// fuses up to `ZF_DORA_MAX_FUSED_BRANCHES` (4) sibling branches sharing `x` across ALL 30 GDN
    /// (`in_qkvz + in_ba`), 40 MoE (`shared_gate_up + shared_gate`), and 10 QSA (`q_proj + kv_proj + idx_qk`)
    /// Mission #50 P0: when opt-in `self.dora_fused` (`ZINFER_DORA_FUSED=1`) is enabled and
    /// `m <= ZF_DORA_FUSED_MAX_M` (32), groups `1..=4` sibling branches sharing `x` into the
    /// zero-recompute two-stage grouped kernel (`zf_dora_multi_two_stage_f32_bf16`: 1.0x `A` HBM
    /// reads, L2-resident `dora_tmp_f32`, vectorized `r32` & `r64` with `4x` `B` reuse at `m >= 8`).
    /// When `self.dora_fused == false` (default), executes the proven per-branch 2-stage path with
    /// upgraded vectorized `r64` & `m4` up-add kernels.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_dora_delta_multi(
        &self,
        x_f32: *const f32,
        ldx: usize,
        x_bf16_opt: Option<*const u16>,
        targets: &[(&DeviceLinear, *mut f32, usize)],
        m: usize,
    ) -> Result<()> {
        if m == 0 || targets.is_empty() {
            return Ok(());
        }
        let mut active_count = 0usize;
        let mut max_branch_rank = 0usize;
        let mut common_in_dim: Option<usize> = None;
        let mut can_fuse_multi = self.dora_fused_mode != DoraFusedMode::Off
            && m <= ffi::ZF_DORA_FUSED_MAX_M
            && (ldx & 3) == 0;
        let mut descs = [ffi::ZfDoraBranchDesc {
            a_bf16: ptr::null(),
            b_bf16: ptr::null(),
            y: ptr::null_mut(),
            ldy: 0,
            out_dim: 0,
            rank: 0,
            scale: 0.0,
        }; ffi::ZF_DORA_MAX_FUSED_BRANCHES];

        for &(w, y, ldy) in targets {
            let Some(branches) = w.delta.as_deref() else {
                continue;
            };
            for br in branches {
                if br.is_zero || br.scale == 0.0 {
                    continue;
                }
                if can_fuse_multi {
                    let in_ok = match common_in_dim {
                        None => {
                            common_in_dim = Some(br.in_dim);
                            br.in_dim > 0 && (br.in_dim & 7) == 0
                        }
                        Some(d0) => br.in_dim == d0,
                    };
                    if active_count < ffi::ZF_DORA_MAX_FUSED_BRANCHES
                        && in_ok
                        && br.rank >= 1
                        && br.rank <= 128
                        && br.out_dim >= 1
                    {
                        descs[active_count] = ffi::ZfDoraBranchDesc {
                            a_bf16: br.a.as_ptr(),
                            b_bf16: br.b.as_ptr(),
                            y: unsafe { y.add(br.row_offset) },
                            ldy: ldy as i32,
                            out_dim: br.out_dim as i32,
                            rank: br.rank as i32,
                            scale: br.scale,
                        };
                        max_branch_rank = max_branch_rank.max(br.rank);
                    } else {
                        can_fuse_multi = false;
                    }
                }
                active_count += 1;
            }
        }
        if active_count == 0 {
            return Ok(());
        }
        let st = self.stream.raw();
        if can_fuse_multi
            && dora_fused_selected(self.dora_fused_mode, max_branch_rank, m)
            && let Some(in_dim) = common_in_dim
        {
            let tmp_stride_f32 = (m * max_branch_rank).next_multiple_of(4);
            if active_count * tmp_stride_f32 * 4 <= self.s.dora_tmp_f32.bytes() {
                k!(zf_dora_multi_two_stage_f32_bf16(
                    x_f32,
                    ldx as i32,
                    m as i32,
                    in_dim as i32,
                    descs.as_ptr(),
                    active_count as i32,
                    self.s.dora_tmp_f32.as_ptr::<f32>(),
                    tmp_stride_f32 as i32,
                    st
                ));
                return Ok(());
            }
        }

        let all_rank_le_128 = targets.iter().all(|&(w, _, _)| {
            w.delta
                .as_deref()
                .is_none_or(|bs| bs.iter().all(|b| b.is_zero || b.scale == 0.0 || b.rank <= 128))
        });
        // Legacy 2-launch fallback (`ZINFER_DORA_FUSED=0` or `rank in 65..=128` at `m <= 32`).
        if m <= ffi::ZF_DORA_FUSED_MAX_M && all_rank_le_128 {
            let tmp_f32 = self.s.dora_tmp_f32.as_ptr::<f32>();
            for &(w, y, ldy) in targets {
                let Some(branches) = w.delta.as_deref() else {
                    continue;
                };
                for br in branches {
                    if br.is_zero || br.scale == 0.0 {
                        continue;
                    }
                    ensure!(
                        m * br.rank * 4 <= self.s.dora_tmp_f32.bytes(),
                        "dora_delta rank scratch overflow: m={m} rank={}",
                        br.rank
                    );
                    k!(zf_dora_down_f32_bf16(
                        x_f32,
                        ldx as i32,
                        br.a.as_ptr(),
                        m as i32,
                        br.rank as i32,
                        br.in_dim as i32,
                        tmp_f32,
                        st
                    ));
                    let y_slice = unsafe { y.add(br.row_offset) };
                    k!(zf_dora_up_add_f32_bf16(
                        tmp_f32,
                        br.b.as_ptr(),
                        br.scale,
                        m as i32,
                        br.out_dim as i32,
                        br.rank as i32,
                        y_slice,
                        ldy as i32,
                        st
                    ));
                }
            }
            return Ok(());
        }

        let k_dim = targets[0].0.k;
        let x_bf = match x_bf16_opt {
            Some(p) => p,
            None => {
                ensure!(
                    m * k_dim * 2 <= self.s.x_bf16.bytes(),
                    "dora_delta x_bf16 scratch overflow: m={m} k={} bytes={}",
                    k_dim,
                    self.s.x_bf16.bytes()
                );
                let dst = self.s.x_bf16.as_ptr::<u16>();
                k!(zf_f32_to_bf16(x_f32, ldx as i32, m as i32, k_dim as i32, dst, k_dim as i32, st));
                dst as *const u16
            }
        };
        let tmp_bf16 = self.s.dora_tmp_bf16.as_ptr::<u16>();
        for &(w, y, ldy) in targets {
            let Some(branches) = w.delta.as_deref() else {
                continue;
            };
            for br in branches {
                if br.is_zero || br.scale == 0.0 {
                    continue;
                }
                ensure!(
                    m * br.rank * 2 <= self.s.dora_tmp_bf16.bytes(),
                    "dora_delta rank scratch overflow: m={m} rank={}",
                    br.rank
                );
                // Direct BF16-output cuBLAS GEMM (FP32 accumulation) eliminates the intermediate
                // `dora_tmp_f32` HBM round-trip and `zf_f32_to_bf16` launch (250 fewer launches/chunk).
                self.blas.gemm_bf16_bf16_nt(m, br.rank, br.in_dim, x_bf, br.in_dim, br.a.as_ptr(), br.in_dim, tmp_bf16, br.rank, 0.0)?;
                let y_slice = unsafe { y.add(br.row_offset) };
                self.blas.gemm_bf16_f32_nt_scaled(
                    m,
                    br.out_dim,
                    br.rank,
                    tmp_bf16,
                    br.rank,
                    br.b.as_ptr(),
                    br.rank,
                    y_slice,
                    ldy,
                    br.scale,
                    1.0,
                )?;
            }
        }
        Ok(())
    }

    /// Add optional fused BF16 DoRA/LoRA delta branches attached to a dense `DeviceLinear`:
    /// `y[:, row_offset..row_offset+out_dim] += scale * ((x @ A^T) @ B^T)`.
    /// Zero-cost when `w.delta` is `None` or all branches are `is_zero` (`t=0` identity).
    #[allow(clippy::too_many_arguments)]
    fn apply_dora_delta(
        &self,
        x_f32: *const f32,
        ldx: usize,
        x_bf16_opt: Option<*const u16>,
        w: &DeviceLinear,
        y: *mut f32,
        ldy: usize,
        m: usize,
    ) -> Result<()> {
        if w.delta.is_none() || m == 0 {
            return Ok(());
        }
        self.apply_dora_delta_multi(x_f32, ldx, x_bf16_opt, &[(w, y, ldy)], m)
    }

    fn linear_no_dora(&self, x: *const f32, ldx: usize, w: &DeviceLinear, y: *mut f32, ldy: usize, m: usize) -> Result<Option<*const u16>> {
        if w.qtype == ffi::ZF_Q_NVFP4 {
            ensure!(
                m * (w.k / 2) <= self.s.x_fp8.bytes(),
                "x_fp8 NVFP4 scratch overflow: m={m} k={} bytes={}",
                w.k,
                self.s.x_fp8.bytes()
            );
            let handle = self.fp8_blas.as_ref().map_or(ptr::null_mut(), |b| b.raw());
            k!(zf_nvfp4_linear(
                handle,
                x,
                ldx as i32,
                w.zf(),
                y,
                ldy as i32,
                m as i32,
                self.s.x_fp8.as_ptr(),
                self.s.x_nvfp4_sf.as_ptr(),
                self.stream.raw()
            ));
            return Ok(None);
        }
        if w.qtype == ffi::ZF_Q_FP8 {
            ensure!(
                m * 4 <= self.s.x_fp8_scales.bytes() && m * w.k <= self.s.x_fp8.bytes(),
                "x_fp8 scratch overflow: m={m} k={} scales_cap={} fp8_bytes={}",
                w.k,
                self.s.x_fp8_scales.bytes() / 4,
                self.s.x_fp8.bytes()
            );
            let handle = self.fp8_blas.as_ref().map_or(ptr::null_mut(), |b| b.raw());
            k!(zf_fp8_linear(
                handle,
                x,
                ldx as i32,
                w.zf(),
                y,
                ldy as i32,
                m as i32,
                self.s.x_fp8.as_ptr(),
                self.s.x_fp8_scales.as_ptr(),
                self.stream.raw()
            ));
            return Ok(None);
        }
        if w.qtype == ffi::ZF_Q_BF16 && w.n <= 4 {
            k!(zf_bf16_dot_small_n(x, ldx as i32, w.zf(), y, ldy as i32, m as i32, self.stream.raw()));
            return Ok(None);
        }
        if w.qtype == ffi::ZF_Q_BF16 && m >= self.cublas_bf16_min_m && m * w.k * 2 <= self.s.x_bf16.bytes() {
            let x_bf = self.s.x_bf16.as_ptr::<u16>();
            k!(zf_f32_to_bf16(x, ldx as i32, m as i32, w.k as i32, x_bf, w.k as i32, self.stream.raw()));
            self.blas.gemm_bf16_f32_nt(m, w.n, w.k, x_bf, w.k, w.zf().data.cast(), w.k, y, ldy, 0.0)?;
            return Ok(Some(x_bf));
        }
        k!(zf_linear(x, ldx as i32, w.zf(), y, ldy as i32, m as i32, 0, self.stream.raw()));
        Ok(None)
    }

    fn linear(&self, x: *const f32, ldx: usize, w: &DeviceLinear, y: *mut f32, ldy: usize, m: usize) -> Result<()> {
        // Mission #49 P1: For NVFP4 dense linears with active DoRA during prefill (`m > 32`, e.g. QSA `o_proj`),
        // emit NVFP4 + `s.x_bf16` in one pass, eliminating the standalone `zf_f32_to_bf16` launch (`0%` `m <= 32` touch).
        if w.qtype == ffi::ZF_Q_NVFP4
            && (w.k & 63) == 0
            && m * (w.k / 2) <= self.s.x_fp8.bytes()
            && dora_prefill_fuse_bf16_plan(has_active_delta(w), m, w.k, self.s.x_bf16.bytes())
        {
            let dst_bf16 = self.s.x_bf16.as_ptr::<u16>();
            k!(zf_nvfp4_quantize_f32_bf16(
                x,
                ldx as i32,
                m as i32,
                w.k as i32,
                self.s.x_fp8.as_ptr(),
                self.s.x_nvfp4_sf.as_ptr(),
                dst_bf16,
                self.stream.raw()
            ));
            let handle = self.fp8_blas.as_ref().map_or(ptr::null_mut(), |b| b.raw());
            k!(zf_nvfp4_linear_prequant(
                handle,
                self.s.x_fp8.as_ptr(),
                self.s.x_nvfp4_sf.as_ptr(),
                w.zf(),
                y,
                ldy as i32,
                m as i32,
                self.stream.raw()
            ));
            return self.apply_dora_delta(x, ldx, Some(dst_bf16), w, y, ldy, m);
        }
        let x_bf = self.linear_no_dora(x, ldx, w, y, ldy, m)?;
        self.apply_dora_delta(x, ldx, x_bf, w, y, ldy, m)
    }

    /// Base linear over `s.mixed` reusing pre-quantized `s.x_bf16` and/or `s.x_fp8`/`s.x_nvfp4_sf`
    /// without applying DoRA deltas, so sibling projections sharing `s.mixed` can fuse into one
    /// `apply_dora_delta_multi` launch (Mission #45 Pillar 2).
    pub(crate) fn linear_mixed_no_dora(
        &self,
        w: &DeviceLinear,
        y: *mut f32,
        ldy: usize,
        m: usize,
        mixed: MixedAct,
    ) -> Result<Option<*const u16>> {
        let d = self.arch.hidden_size;
        if mixed.nvfp4
            && w.qtype == ffi::ZF_Q_NVFP4
            && (w.k & 63) == 0
            && m * (w.k / 2) <= self.s.x_fp8.bytes()
            && let Some(ref fb) = self.fp8_blas
        {
            k!(zf_nvfp4_linear_prequant(
                fb.raw(),
                self.s.x_fp8.as_ptr(),
                self.s.x_nvfp4_sf.as_ptr(),
                w.zf(),
                y,
                ldy as i32,
                m as i32,
                self.stream.raw()
            ));
            let x_bf = (mixed.bf16 && m * w.k * 2 <= self.s.x_bf16.bytes())
                .then(|| self.s.x_bf16.as_ptr::<u16>() as *const u16);
            return Ok(x_bf);
        }
        if mixed.bf16 && w.qtype == ffi::ZF_Q_BF16 && m * w.k * 2 <= self.s.x_bf16.bytes() {
            let x_bf = self.s.x_bf16.as_ptr::<u16>();
            if w.n <= self.small_n_max && m <= 64 && (w.k & 7) == 0 {
                k!(zf_bf16_gemm_small_n_bf16in(x_bf, w.k as i32, w.zf(), y, ldy as i32, m as i32, self.stream.raw()));
                return Ok(Some(x_bf));
            }
            if w.n > 4 && m >= self.cublas_bf16_min_m {
                self.blas.gemm_bf16_f32_nt(m, w.n, w.k, x_bf, w.k, w.zf().data.cast(), w.k, y, ldy, 0.0)?;
                return Ok(Some(x_bf));
            }
        }
        self.linear_no_dora(self.s.mixed.as_ptr(), d, w, y, ldy, m)
    }

    /// Linear over `s.mixed` reusing pre-quantized `s.x_bf16` and/or `s.x_fp8`/`s.x_nvfp4_sf`
    /// emitted by `hc_up_mix_t` / `hc_up_mix_t_nvfp4`.
    fn linear_mixed(&self, w: &DeviceLinear, y: *mut f32, ldy: usize, m: usize, mixed: MixedAct) -> Result<()> {
        let d = self.arch.hidden_size;
        let x_bf = self.linear_mixed_no_dora(w, y, ldy, m, mixed)?;
        self.apply_dora_delta(self.s.mixed.as_ptr(), d, x_bf, w, y, ldy, m)
    }
    /// Dense FP32 GEMM through cuBLAS (loop-module projections).
    fn gemm_f32(&self, x: *const f32, w: &DeviceLinear, y: *mut f32, m: usize) -> Result<()> {
        let zw = w.zf();
        self.blas.gemm_f32_nt(m, w.n, w.k, x, w.k, zw.data.cast(), w.k, y, w.n, 0.0)
    }

    /// GatedResidual pre-mix of `res [t, hc, D]` into `s.mixed`; returns which pre-quantized copies
    /// (`s.x_bf16`, `s.x_fp8`/`s.x_nvfp4_sf`) were emitted in the same kernel pass.
    fn hc_pre(&self, res: *const f32, hw: &HcWeights, t: usize) -> Result<MixedAct> {
        let a = &self.arch;
        let (d, hc, hcd) = (a.hidden_size, a.hc_count, a.hc_dim());
        let st = self.stream.raw();
        let s = &self.s;
        if hw.down.qtype == ffi::ZF_Q_BF16 && t >= self.cublas_bf16_min_m && t * hcd * 2 <= s.x_bf16.bytes() {
            let x_bf = s.x_bf16.as_ptr::<u16>();
            k!(zf_rmsnorm_f32_bf16(res, d as i32, hw.norm.ptr(), hc as i32, 1.0, (t * hc) as i32, d as i32, a.rms_eps, s.xn.as_ptr(), d as i32, x_bf, d as i32, st));
            if hw.down.n <= self.small_n_max && t <= 64 && (hcd & 7) == 0 {
                k!(zf_bf16_gemm_small_n_bf16in(x_bf, hcd as i32, hw.down.zf(), s.lo.as_ptr(), hw.down.n as i32, t as i32, st));
            } else {
                self.blas.gemm_bf16_f32_nt(t, hw.down.n, hcd, x_bf, hcd, hw.down.zf().data.cast(), hcd, s.lo.as_ptr(), hw.down.n, 0.0)?;
            }
        } else {
            k!(zf_rmsnorm(res, d as i32, hw.norm.ptr(), hc as i32, 1.0, (t * hc) as i32, d as i32, a.rms_eps, s.xn.as_ptr(), d as i32, st));
            self.linear(s.xn.as_ptr(), hcd, &hw.down, s.lo.as_ptr(), hw.down.n, t)?;
        }
        if let Some(ref up_t) = hw.up_t {
            let emit_bf16 = t * d * 2 <= s.x_bf16.bytes();
            let mixed_bf16 = if emit_bf16 { s.x_bf16.as_ptr::<u16>() } else { ptr::null_mut() };
            let emit_nvfp4 = self.fp8_blas.is_some()
                && hc == 4
                && (d & 63) == 0
                && a.hc_low_rank <= 64
                && t * (d / 2) <= s.x_fp8.bytes();
            if emit_nvfp4 {
                k!(zf_hc_up_mix_t_nvfp4(
                    s.xn.as_ptr(), s.lo.as_ptr(), hw.down.n as i32, up_t.as_ptr(),
                    t as i32, hc as i32, d as i32, a.hc_low_rank as i32,
                    s.mixed.as_ptr(), mixed_bf16, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), st
                ));
            } else {
                k!(zf_hc_up_mix_t(s.xn.as_ptr(), s.lo.as_ptr(), hw.down.n as i32, up_t.as_ptr(), t as i32, hc as i32, d as i32, a.hc_low_rank as i32, s.mixed.as_ptr(), mixed_bf16, st));
            }
            Ok(MixedAct { bf16: emit_bf16, nvfp4: emit_nvfp4 })
        } else {
            k!(zf_hc_lo_silu(s.lo.as_ptr(), hw.down.n as i32, t as i32, a.hc_low_rank as i32, 1.0 / hc as f32, st));
            self.linear(s.lo.as_ptr(), hw.down.n, &hw.up, s.gate.as_ptr(), hcd, t)?;
            k!(zf_hc_mix(s.xn.as_ptr(), s.gate.as_ptr(), t as i32, hc as i32, d as i32, s.mixed.as_ptr(), st));
            Ok(MixedAct::default())
        }
    }

    /// Fused `hc_post(prev_hw)` + `hc_pre(next_hw)` eliminating one full read pass of `res [t, hc, D]`.
    fn hc_post_then_pre(&self, res: *mut f32, prev_hw: &HcWeights, next_hw: &HcWeights, chan_gate: *const f32, t: usize) -> Result<MixedAct> {
        let a = &self.arch;
        let (d, hc, hcd) = (a.hidden_size, a.hc_count, a.hc_dim());
        let st = self.stream.raw();
        let s = &self.s;
        if next_hw.down.qtype == ffi::ZF_Q_BF16 && t >= self.cublas_bf16_min_m && t * hcd * 2 <= s.x_bf16.bytes() {
            let inject = s.lo.at::<f32>(a.hc_low_rank);
            let x_bf = s.x_bf16.as_ptr::<u16>();
            k!(zf_hc_combine_rmsnorm_f32_bf16(
                res, s.y.as_ptr(), d as i32, inject, prev_hw.down.n as i32, 1.0 / hc as f32,
                chan_gate, next_hw.norm.ptr(), 1.0, a.rms_eps, t as i32, hc as i32, d as i32,
                s.xn.as_ptr(), x_bf, st
            ));
            if next_hw.down.n <= self.small_n_max && t <= 64 && (hcd & 7) == 0 {
                k!(zf_bf16_gemm_small_n_bf16in(x_bf, hcd as i32, next_hw.down.zf(), s.lo.as_ptr(), next_hw.down.n as i32, t as i32, st));
            } else {
                self.blas.gemm_bf16_f32_nt(t, next_hw.down.n, hcd, x_bf, hcd, next_hw.down.zf().data.cast(), hcd, s.lo.as_ptr(), next_hw.down.n, 0.0)?;
            }
            if let Some(ref up_t) = next_hw.up_t {
                let emit_bf16 = t * d * 2 <= s.x_bf16.bytes();
                let mixed_bf16 = if emit_bf16 { s.x_bf16.as_ptr::<u16>() } else { ptr::null_mut() };
                let emit_nvfp4 = self.fp8_blas.is_some()
                    && hc == 4
                    && (d & 63) == 0
                    && a.hc_low_rank <= 64
                    && t * (d / 2) <= s.x_fp8.bytes();
                if emit_nvfp4 {
                    k!(zf_hc_up_mix_t_nvfp4(
                        s.xn.as_ptr(), s.lo.as_ptr(), next_hw.down.n as i32, up_t.as_ptr(),
                        t as i32, hc as i32, d as i32, a.hc_low_rank as i32,
                        s.mixed.as_ptr(), mixed_bf16, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), st
                    ));
                } else {
                    k!(zf_hc_up_mix_t(s.xn.as_ptr(), s.lo.as_ptr(), next_hw.down.n as i32, up_t.as_ptr(), t as i32, hc as i32, d as i32, a.hc_low_rank as i32, s.mixed.as_ptr(), mixed_bf16, st));
                }
                return Ok(MixedAct { bf16: emit_bf16, nvfp4: emit_nvfp4 });
            } else {
                k!(zf_hc_lo_silu(s.lo.as_ptr(), next_hw.down.n as i32, t as i32, a.hc_low_rank as i32, 1.0 / hc as f32, st));
                self.linear(s.lo.as_ptr(), next_hw.down.n, &next_hw.up, s.gate.as_ptr(), hcd, t)?;
                k!(zf_hc_mix(s.xn.as_ptr(), s.gate.as_ptr(), t as i32, hc as i32, d as i32, s.mixed.as_ptr(), st));
                return Ok(MixedAct::default());
            }
        }
        self.hc_post(res, prev_hw, chan_gate, t)?;
        self.hc_pre(res, next_hw, t)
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
                state.prefix_ptr(true), self.cfg.spec_draft as i32, self.stream.raw()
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

    fn gdn_block(&self, gw: &super::weights::GdnWeights, cache_layer: usize, f: &Fwd, round_mode: KvRoundMode, mixed: MixedAct) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, t) = (a.hidden_size, f.t);
        let conv = a.gdn_conv_dim();
        let nqz = conv + a.gdn_value_dim();
        let (hk, hv, dk, dv) = (a.linear_k_heads as i32, a.linear_v_heads as i32, a.linear_k_dim as i32, a.linear_v_dim as i32);
        let preview = matches!(round_mode, KvRoundMode::WorkspacePreview);
        let qkvz_bf16 = self.linear_mixed_no_dora(&gw.in_qkvz, s.gin.as_ptr(), nqz, t, mixed)?;
        let ba_mixed = MixedAct { bf16: mixed.bf16, nvfp4: mixed.nvfp4 && gw.in_qkvz.qtype != ffi::ZF_Q_FP8 };
        let ba_bf16 = self.linear_mixed_no_dora(&gw.in_ba, s.ba.as_ptr(), 2 * a.linear_v_heads, t, ba_mixed)?;
        let mixed_bf16 = qkvz_bf16.or(ba_bf16).or_else(|| {
            (mixed.bf16 && t * d * 2 <= s.x_bf16.bytes()).then(|| s.x_bf16.as_ptr::<u16>() as *const u16)
        });
        self.apply_dora_delta_multi(
            s.mixed.as_ptr(),
            d,
            mixed_bf16,
            &[
                (&gw.in_qkvz, s.gin.as_ptr(), nqz),
                (&gw.in_ba, s.ba.as_ptr(), 2 * a.linear_v_heads),
            ],
            t,
        )?;
        if let KvRoundMode::PreviewP1 { base_gdn: Some(base_gdn), pre_gdn: Some(pre_gdn) } = round_mode {
            // Mission #52 P0: Read-only Pass `r >= 2` Preview-P1 Conv1d + GDN.
            // Every token `t` reads Pass 1's pre-token `(conv_p1[t-1], S^(1)_{t-1})` with zero state mutation.
            let pre_conv = &self.gdn_conv[pre_gdn];
            let base_conv = &self.gdn_conv[base_gdn];
            let p1_conv_pref = if f.preview_p1_batched {
                base_conv.prefixes.as_ref().expect("preview_p1 conv prefixes").as_ptr()
            } else {
                ptr::null()
            };
            k!(zf_gdn_conv1d_silu_preview_p1(
                s.gin.as_ptr(),
                nqz as i32,
                gw.conv1d.ptr(),
                a.conv_kernel as i32,
                pre_conv.pool.as_ptr(),
                p1_conv_pref,
                self.cfg.spec_draft as i32,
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
            if f.preview_p1_batched {
                let base_ssm = &self.gdn_ssm[base_gdn];
                let use_pp = self.gdn_pingpong && base_ssm.rank1.is_some();
                let (p1_s0, p1_alt, buf_sel): (*const f32, *const f32, *const i32) = if use_pp {
                    (
                        base_ssm.pool.as_ptr(),
                        base_ssm.prefixes.as_ref().expect("preview_p1 s0").as_ptr(),
                        self.gdn_buf_sel_dev.as_ptr::<i32>(),
                    )
                } else {
                    (
                        base_ssm.prefixes.as_ref().expect("preview_p1 s0").as_ptr(),
                        ptr::null(),
                        ptr::null(),
                    )
                };
                k!(zf_gdn_recurrent128_preview_p1(
                    s.conv_out.as_ptr(),
                    s.g.as_ptr(),
                    s.beta.as_ptr(),
                    p1_s0,
                    p1_alt,
                    buf_sel,
                    base_ssm.rank1.as_ref().expect("preview_p1 rank1").as_ptr(),
                    self.gdn_rank1_cap as i32,
                    f.slot_ids,
                    f.cu,
                    f.b as i32,
                    hk,
                    hv,
                    s.core.as_ptr(),
                    st
                ));
            } else {
                let pre_ssm = &self.gdn_ssm[pre_gdn];
                let use_pp = self.gdn_pingpong && pre_ssm.prefixes.is_some();
                let (p1_s0, p1_alt, buf_sel): (*const f32, *const f32, *const i32) = if use_pp {
                    (
                        pre_ssm.pool.as_ptr(),
                        pre_ssm.prefixes.as_ref().expect("preview_p1 alt").as_ptr(),
                        self.gdn_buf_sel_dev.as_ptr::<i32>(),
                    )
                } else {
                    (pre_ssm.pool.as_ptr(), ptr::null(), ptr::null())
                };
                k!(zf_gdn_recurrent128_preview_p1(
                    s.conv_out.as_ptr(),
                    s.g.as_ptr(),
                    s.beta.as_ptr(),
                    p1_s0,
                    p1_alt,
                    buf_sel,
                    ptr::null(),
                    0,
                    f.slot_ids,
                    f.cu,
                    f.b as i32,
                    hk,
                    hv,
                    s.core.as_ptr(),
                    st
                ));
            }
        } else {
            let save_p1_prefixes = !preview
                && matches!(round_mode, KvRoundMode::Commit)
                && (f.save_spec_prefixes || f.preview_p1_batched);
            let state = if preview { &self.workspace.as_ref().unwrap().conv } else { &self.gdn_conv[cache_layer] };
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
                state.prefix_ptr(save_p1_prefixes),
                self.cfg.spec_draft as i32,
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
            let use_pp = !preview && self.gdn_pingpong && ssm_region.rank1.is_some();
            let buf_sel = if use_pp { self.gdn_buf_sel_dev.as_ptr::<i32>() } else { ptr::null() };
            let alt_pool = if use_pp { ssm_region.prefix_ptr(true) } else { ptr::null_mut() };
            if f.max_len >= 64 && dk == 128 && dv == 128 {
                k!(zf_gdn_chunk_prefill(
                    s.conv_out.as_ptr(),
                    s.g.as_ptr(),
                    s.beta.as_ptr(),
                    ssm,
                    alt_pool,
                    buf_sel,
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
            } else if f.gdn_replay_ssm && !preview && dk == 128 && dv == 128 && ssm_region.rank1.is_some() {
                k!(zf_gdn_treewy_verify128(
                    s.conv_out.as_ptr(),
                    s.g.as_ptr(),
                    s.beta.as_ptr(),
                    ssm,
                    f.slot_ids,
                    f.cu,
                    f.b as i32,
                    hk,
                    hv,
                    s.core.as_ptr(),
                    ssm_region.prefix_ptr(true),
                    ssm_region.rank1_ptr(true),
                    self.gdn_rank1_cap as i32,
                    buf_sel,
                    f.tree_parent_idx,
                    f.tree_parent_stride,
                    self.gdn_ring_len_dev.as_ptr(),
                    0,
                    st
                ));
            } else if save_p1_prefixes && dk == 128 && dv == 128 && ssm_region.rank1.is_some() {
                k!(zf_gdn_recurrent_rank1(
                    s.conv_out.as_ptr(),
                    s.g.as_ptr(),
                    s.beta.as_ptr(),
                    ssm,
                    f.slot_ids,
                    f.cu,
                    f.b as i32,
                    hk,
                    hv,
                    s.core.as_ptr(),
                    ssm_region.prefix_ptr(true),
                    ssm_region.rank1_ptr(true),
                    self.gdn_rank1_cap as i32,
                    buf_sel,
                    st
                ));
            } else {
                k!(zf_gdn_recurrent(
                    s.conv_out.as_ptr(),
                    s.g.as_ptr(),
                    s.beta.as_ptr(),
                    ssm,
                    alt_pool,
                    buf_sel,
                    f.slot_ids,
                    f.cu,
                    f.b as i32,
                    hk,
                    hv,
                    dk,
                    dv,
                    s.core.as_ptr(),
                    ssm_region.prefix_ptr(save_p1_prefixes),
                    self.cfg.spec_draft as i32,
                    st
                ));
            }
        }
        let vdim = a.gdn_value_dim();
        let out_nvfp4 = gw.out_proj.qtype == ffi::ZF_Q_NVFP4
            && self.fp8_blas.is_some()
            && dv == 128
            && (nqz & 3) == 0
            && (vdim & 63) == 0
            && t * (vdim / 2) <= s.x_fp8.bytes();
        if out_nvfp4 {
            let active_dora = has_active_delta(&gw.out_proj);
            let handle = self.fp8_blas.as_ref().unwrap().raw();
            if dora_prefill_fuse_bf16_plan(active_dora, t, vdim, s.x_bf16.bytes()) {
                // Mission #49 P1: Prefill (`t > 32`) emits `s.x_bf16` directly from registers and skips
                // writing FP32 `s.core`, eliminating 30 `zf_f32_to_bf16` launches + FP32 HBM round-trips.
                let dst_bf16 = s.x_bf16.as_ptr::<u16>();
                k!(zf_gdn_gated_rmsnorm_nvfp4_bf16(
                    s.core.as_ptr(), s.gin.at::<f32>(conv), nqz as i32, gw.norm.ptr(),
                    t as i32, hv, dv, a.rms_eps, 0, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), dst_bf16, st
                ));
                k!(zf_nvfp4_linear_prequant(
                    handle, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), gw.out_proj.zf(), s.y.as_ptr(), d as i32, t as i32, st
                ));
                self.apply_dora_delta(s.core.as_ptr(), vdim, Some(dst_bf16), &gw.out_proj, s.y.as_ptr(), d, t)
            } else {
                let write_f32 = i32::from(active_dora);
                k!(zf_gdn_gated_rmsnorm_nvfp4(
                    s.core.as_ptr(), s.gin.at::<f32>(conv), nqz as i32, gw.norm.ptr(),
                    t as i32, hv, dv, a.rms_eps, write_f32, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), st
                ));
                k!(zf_nvfp4_linear_prequant(
                    handle, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), gw.out_proj.zf(), s.y.as_ptr(), d as i32, t as i32, st
                ));
                self.apply_dora_delta(s.core.as_ptr(), vdim, None, &gw.out_proj, s.y.as_ptr(), d, t)
            }
        } else {
            let out_bf16 = gw.out_proj.qtype == ffi::ZF_Q_BF16 && t >= self.cublas_bf16_min_m && t * vdim * 2 <= s.x_bf16.bytes();
            let out_bf_ptr = if out_bf16 { s.x_bf16.as_ptr::<u16>() } else { ptr::null_mut() };
            k!(zf_gdn_gated_rmsnorm(s.core.as_ptr(), s.gin.at::<f32>(conv), nqz as i32, gw.norm.ptr(), t as i32, hv, dv, a.rms_eps, out_bf_ptr, st));
            if out_bf16 {
                self.blas.gemm_bf16_f32_nt(t, d, vdim, out_bf_ptr, vdim, gw.out_proj.zf().data.cast(), vdim, s.y.as_ptr(), d, 0.0)?;
                self.apply_dora_delta(s.core.as_ptr(), vdim, Some(out_bf_ptr), &gw.out_proj, s.y.as_ptr(), d, t)
            } else {
                self.linear(s.core.as_ptr(), vdim, &gw.out_proj, s.y.as_ptr(), d, t)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_block(
        &self,
        aw: &AttnWeights,
        phys_layer: usize,
        kv_layer: usize,
        f: &Fwd,
        round_mode: KvRoundMode,
        mixed: MixedAct,
        spotlight: Option<&mut SpotlightCapture<'_>>,
        skip_attn_out: bool,
    ) -> Result<()> {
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
        let save_prefixes = !is_mtp && (f.save_spec_prefixes || f.preview_p1_batched);
        let is_preview_p1 = matches!(round_mode, KvRoundMode::PreviewP1 { .. });

        let any_nvfp4 = aw.q_proj.qtype == ffi::ZF_Q_NVFP4 || aw.kv_proj.qtype == ffi::ZF_Q_NVFP4 || aw.idx_qk.qtype == ffi::ZF_Q_NVFP4;
        let any_fp8 = aw.q_proj.qtype == ffi::ZF_Q_FP8 || aw.kv_proj.qtype == ffi::ZF_Q_FP8 || aw.idx_qk.qtype == ffi::ZF_Q_FP8;
        if any_nvfp4 {
            if !mixed.nvfp4 {
                k!(zf_nvfp4_quantize_f32(s.mixed.as_ptr(), d as i32, t as i32, d as i32, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), st));
            }
        } else if any_fp8 {
            k!(zf_fp8_quantize_f32(s.mixed.as_ptr(), d as i32, t as i32, d as i32, s.x_fp8.as_ptr(), s.x_fp8_scales.as_ptr(), st));
        }
        let handle = self.fp8_blas.as_ref().map_or(ptr::null_mut(), |b| b.raw());
        let mixed_bf16 = if mixed.bf16 && t * d * 2 <= s.x_bf16.bytes() {
            Some(s.x_bf16.as_ptr::<u16>() as *const u16)
        } else {
            None
        };
        let mut fused_dora_targets: [Option<(&DeviceLinear, *mut f32, usize)>; 3] = [None; 3];
        let mut n_fused_dora = 0usize;
        for (w, dst, ld) in [
            (&aw.q_proj, s.qg.as_ptr(), qld),
            (&aw.kv_proj, s.kvb.as_ptr(), kvld),
            (&aw.idx_qk, s.idx.as_ptr(), ild),
        ] {
            if w.qtype == ffi::ZF_Q_NVFP4 {
                k!(zf_nvfp4_linear_prequant(handle, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), w.zf(), dst, ld as i32, t as i32, st));
                if w.delta.is_some() {
                    fused_dora_targets[n_fused_dora] = Some((w, dst, ld));
                    n_fused_dora += 1;
                }
            } else if w.qtype == ffi::ZF_Q_FP8 {
                k!(zf_fp8_linear_prequant(handle, s.mixed.as_ptr(), d as i32, s.x_fp8.as_ptr(), s.x_fp8_scales.as_ptr(), w.zf(), dst, ld as i32, t as i32, st));
                if w.delta.is_some() {
                    fused_dora_targets[n_fused_dora] = Some((w, dst, ld));
                    n_fused_dora += 1;
                }
            } else {
                self.linear_mixed_no_dora(w, dst, ld, t, mixed)?;
                if w.delta.is_some() {
                    fused_dora_targets[n_fused_dora] = Some((w, dst, ld));
                    n_fused_dora += 1;
                }
            }
        }
        if n_fused_dora > 0 {
            let mut active = [(&aw.q_proj, s.qg.as_ptr(), qld); 3];
            for i in 0..n_fused_dora {
                active[i] = fused_dora_targets[i].unwrap();
            }
            self.apply_dora_delta_multi(s.mixed.as_ptr(), d, mixed_bf16, &active[..n_fused_dora], t)?;
        }
        if !f.pos_3d.is_null() {
            let sec = super::mm::QWEN4_MROPE_SECTION;
            k!(zf_head_rmsnorm_mrope(
                s.qg.as_ptr(), qld as i32, t as i32, hq as i32, 2 * hd as i32, hd as i32,
                aw.q_norm.ptr(), 1.0, eps, 1, f.pos_3d, sec[0], sec[1], sec[2], rot, theta, st
            ));
            k!(zf_head_rmsnorm_mrope(
                s.kvb.as_ptr(), kvld as i32, t as i32, hkv as i32, hd as i32, hd as i32,
                aw.k_norm.ptr(), 1.0, eps, 1, f.pos_3d, sec[0], sec[1], sec[2], rot, theta, st
            ));
        } else if t >= 2 {
            // Mission #40: Single fused Q+K head RMSNorm+RoPE launch for T>=2 (0% T==1 touch).
            k!(zf_head_rmsnorm_rope_qk(
                s.qg.as_ptr(), qld as i32, hq as i32, 2 * hd as i32, aw.q_norm.ptr(),
                s.kvb.as_ptr(), kvld as i32, hkv as i32, hd as i32, aw.k_norm.ptr(),
                t as i32, hd as i32, 1.0, eps, 1, f.rope_positions, rot, theta, st
            ));
        } else {
            k!(zf_head_rmsnorm_rope(
                s.qg.as_ptr(), qld as i32, t as i32, hq as i32, 2 * hd as i32, hd as i32,
                aw.q_norm.ptr(), 1.0, eps, 1, f.rope_positions, rot, theta, st
            ));
            k!(zf_head_rmsnorm_rope(
                s.kvb.as_ptr(), kvld as i32, t as i32, hkv as i32, hd as i32, hd as i32,
                aw.k_norm.ptr(), 1.0, eps, 1, f.rope_positions, rot, theta, st
            ));
        }
        let (sealkv_sink_attn, sealkv_tail_attn, sealkv_tail_pref_attn): (*const c_void, *const c_void, *const c_void) =
            if is_preview_p1 {
                // Mission #52 P0: Read-only Preview-P1 skips `zf_kv_append*` completely; Pass `r`
                // reads Pass 1's sealed KV / sink / tail (or `tail_prefixes` for batched `t < count-1`)
                // and substitutes Pass `r`'s own `(current_k[t], current_v[t])` at `pos == pos_t`.
                if self.cfg.kv_dtype.is_sealkv() {
                    let sink = &self.sealkv_sink[kv_layer];
                    let tail = &self.sealkv_tail[kv_layer];
                    let pref = if f.preview_p1_batched {
                        tail.prefixes.as_ref().map_or(ptr::null(), |b| b.ptr() as *const c_void)
                    } else {
                        ptr::null()
                    };
                    (sink.pool.ptr() as *const c_void, tail.pool.ptr() as *const c_void, pref)
                } else {
                    (ptr::null(), ptr::null(), ptr::null())
                }
            } else if self.cfg.kv_dtype.is_sealkv() {
                let sink = workspace.map_or(&self.sealkv_sink[kv_layer], |ws| ws.sink.as_ref().unwrap());
                let tail = workspace.map_or(&self.sealkv_tail[kv_layer], |ws| ws.tail.as_ref().unwrap());
                if matches!(round_mode, KvRoundMode::EarlyExitFirst) {
                    unsafe {
                        self.stream.d2d_batch(&[
                            (s.sealkv_sink_tmp.ptr(), sink.pool.ptr(), sink.pool.bytes()),
                            (s.sealkv_tail_tmp.ptr(), tail.pool.ptr(), tail.pool.bytes()),
                        ])?;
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
                    KvRoundMode::PreviewP1 { .. } | KvRoundMode::WorkspacePreview => unreachable!(),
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
                    self.cfg.spec_draft as i32,
                    st
                ));
                (sink_w as *const c_void, if f.max_len > 1 { tail_r } else { tail_w as *const c_void }, ptr::null())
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
                (ptr::null(), ptr::null(), ptr::null())
            };
        if !f.pos_3d.is_null() {
            let sec = super::mm::QWEN4_MROPE_SECTION;
            k!(zf_head_rmsnorm_mrope(
                s.idx.as_ptr(), ild as i32, t as i32, n_idx as i32, idim as i32, idim as i32,
                aw.idx_q_norm.ptr(), 1.0, eps, 1, f.pos_3d, sec[0], sec[1], sec[2], rot, theta, st
            ));
        } else {
            k!(zf_head_rmsnorm_rope(
                s.idx.as_ptr(), ild as i32, t as i32, n_idx as i32, idim as i32, idim as i32,
                aw.idx_q_norm.ptr(), 1.0, eps, 1, f.rope_positions, rot, theta, st
            ));
        }
        if !is_preview_p1 {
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
                KvRoundMode::PreviewP1 { .. } | KvRoundMode::WorkspacePreview => unreachable!(),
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
                self.cfg.spec_draft as i32,
                update_tail,
                cache.idx_pool.ptr(),
                st
            ));
        }
        if let Some(cap) = spotlight {
            let chunk_end_pos = cap.chunk_start_pos + t;
            let (seal_sink_spot, seal_tail_spot): (*const c_void, *const c_void) = if self.cfg.kv_dtype.is_sealkv() {
                (self.sealkv_sink[kv_layer].pool.ptr() as *const c_void, self.sealkv_tail[kv_layer].pool.ptr() as *const c_void)
            } else {
                (ptr::null(), ptr::null())
            };
            let w_dev_ptr: *const f32 = cap
                .attn_weights_dev
                .get(&phys_layer)
                .map_or(ptr::null(), |b| b.as_ptr::<f32>() as *const f32);
            let per_head_ptr: *mut f32 = if let Some(ref mut ph_map) = cap.per_head_dev {
                ph_map.get_mut(&phys_layer).map_or(ptr::null_mut(), |b| b.as_ptr::<f32>())
            } else {
                ptr::null_mut()
            };
            if !w_dev_ptr.is_null() || !per_head_ptr.is_null() {
                k!(zf_spotlight_attn_scores(
                    s.qg.as_ptr(),
                    qld as i32,
                    (2 * hd) as i32,
                    cache.k.ptr(),
                    self.cfg.kv_dtype.code(),
                    block_tables,
                    max_blocks as i32,
                    window_blocks as i32,
                    cap.slot as i32,
                    cap.chunk_start_pos as i32,
                    chunk_end_pos as i32,
                    cap.q_row_start as i32,
                    cap.n_q as i32,
                    cap.q_total as i32,
                    cap.ctx_start as i32,
                    cap.ctx_end as i32,
                    hq as i32,
                    hkv as i32,
                    hd as i32,
                    1.0 / (hd as f32).sqrt(),
                    seal_sink_spot,
                    seal_tail_spot,
                    w_dev_ptr,
                    if w_dev_ptr.is_null() { ptr::null_mut() } else { cap.out_scores_dev },
                    per_head_ptr,
                    st
                ));
            }
            if let Some(&qsa_w) = cap.qsa_weights.get(&phys_layer) {
                if qsa_w != 0.0 {
                    k!(zf_spotlight_idx_scores(
                        s.idx.as_ptr(),
                        ild as i32,
                        n_idx as i32,
                        idim as i32,
                        cache.idx_pool.ptr(),
                        block_tables,
                        max_blocks as i32,
                        window_blocks as i32,
                        cap.slot as i32,
                        cap.chunk_start_pos as i32,
                        cap.q_row_start as i32,
                        cap.n_q as i32,
                        cap.q_total as i32,
                        cap.ctx_start as i32,
                        cap.ctx_end as i32,
                        a.indexer_compress_ratio as i32,
                        qsa_w,
                        cap.out_scores_dev,
                        st
                    ));
                }
            }
            if cap.skip_stop_tail && phys_layer == cap.stop_layer {
                return Ok(());
            }
        }
        if skip_attn_out {
            return Ok(());
        }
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
        if is_preview_p1 {
            k!(zf_attn_paged_preview_p1(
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
                sealkv_tail_pref_attn,
                self.cfg.spec_draft as i32,
                s.kvb.as_ptr(),
                s.kvb.at::<f32>(a.kv_dim()),
                kvld as i32,
                s.attn.as_ptr(),
                a.attn_out_dim() as i32,
                st
            ));
        } else if Self::qsa_mt_attn_allowed(
            self.qsa_mt_attn_mode,
            f.b,
            t,
            f.use_select,
            window_blocks,
            f.max_pos.saturating_add(1),
        ) {
            k!(zf_attn_paged_mt(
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
        } else {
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
        }
        self.linear(s.attn.as_ptr(), a.attn_out_dim(), &aw.o_proj, s.y.as_ptr(), d, t)
    }
    fn moe_shared_expert(&self, mw: &MoeWeights, t: usize, mixed: MixedAct) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, is) = (a.hidden_size, a.shared_intermediate);
        let sgu_bf16 = self.linear_mixed_no_dora(&mw.shared_gate_up, s.sgu.as_ptr(), 2 * is, t, mixed)?;
        let sg_mixed = MixedAct { bf16: mixed.bf16, nvfp4: mixed.nvfp4 && mw.shared_gate_up.qtype != ffi::ZF_Q_FP8 };
        let sg_bf16 = self.linear_mixed_no_dora(&mw.shared_gate, s.sg.as_ptr(), 1, t, sg_mixed)?;
        let mixed_bf16 = sgu_bf16.or(sg_bf16).or_else(|| {
            (mixed.bf16 && t * d * 2 <= s.x_bf16.bytes()).then(|| s.x_bf16.as_ptr::<u16>() as *const u16)
        });
        self.apply_dora_delta_multi(
            s.mixed.as_ptr(),
            d,
            mixed_bf16,
            &[
                (&mw.shared_gate_up, s.sgu.as_ptr(), 2 * is),
                (&mw.shared_gate, s.sg.as_ptr(), 1),
            ],
            t,
        )?;
        let sh_nvfp4 = mw.shared_down.qtype == ffi::ZF_Q_NVFP4
            && self.fp8_blas.is_some()
            && (is & 63) == 0
            && t * (is / 2) <= s.x_fp8.bytes();
        if sh_nvfp4 {
            let active_dora = has_active_delta(&mw.shared_down);
            let handle = self.fp8_blas.as_ref().unwrap().raw();
            if dora_prefill_fuse_bf16_plan(active_dora, t, is, s.x_bf16.bytes()) {
                // Mission #49 P1: Prefill (`t > 32`) emits `s.x_bf16` directly from `silu_mul_to_nvfp4`
                // registers and skips writing FP32 `s.shact`, eliminating 40 `zf_f32_to_bf16` launches.
                let dst_bf16 = s.x_bf16.as_ptr::<u16>();
                k!(zf_silu_mul_nvfp4_bf16(
                    s.sgu.as_ptr(),
                    2 * is as i32,
                    s.sgu.at::<f32>(is),
                    2 * is as i32,
                    t as i32,
                    is as i32,
                    ptr::null_mut(),
                    is as i32,
                    s.x_fp8.as_ptr(),
                    s.x_nvfp4_sf.as_ptr(),
                    dst_bf16,
                    st
                ));
                k!(zf_nvfp4_linear_prequant(
                    handle, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), mw.shared_down.zf(), s.sh.as_ptr(), d as i32, t as i32, st
                ));
                self.apply_dora_delta(s.shact.as_ptr(), is, Some(dst_bf16), &mw.shared_down, s.sh.as_ptr(), d, t)?;
            } else {
                let y_opt = if active_dora { s.shact.as_ptr() } else { ptr::null_mut() };
                k!(zf_silu_mul_nvfp4(
                    s.sgu.as_ptr(),
                    2 * is as i32,
                    s.sgu.at::<f32>(is),
                    2 * is as i32,
                    t as i32,
                    is as i32,
                    y_opt,
                    is as i32,
                    s.x_fp8.as_ptr(),
                    s.x_nvfp4_sf.as_ptr(),
                    st
                ));
                k!(zf_nvfp4_linear_prequant(
                    handle, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), mw.shared_down.zf(), s.sh.as_ptr(), d as i32, t as i32, st
                ));
                self.apply_dora_delta(s.shact.as_ptr(), is, None, &mw.shared_down, s.sh.as_ptr(), d, t)?;
            }
        } else {
            let sh_bf16 = mw.shared_down.qtype == ffi::ZF_Q_BF16 && t >= self.cublas_bf16_min_m && t * is * 2 <= s.x_bf16.bytes();
            let sh_bf_ptr = if sh_bf16 { s.x_bf16.as_ptr::<u16>() } else { ptr::null_mut() };
            k!(zf_silu_mul(
                s.sgu.as_ptr(),
                2 * is as i32,
                s.sgu.at::<f32>(is),
                2 * is as i32,
                t as i32,
                is as i32,
                s.shact.as_ptr(),
                is as i32,
                sh_bf_ptr,
                st
            ));
            if sh_bf16 {
                self.blas.gemm_bf16_f32_nt(t, d, is, sh_bf_ptr, is, mw.shared_down.zf().data.cast(), is, s.sh.as_ptr(), d, 0.0)?;
                self.apply_dora_delta(s.shact.as_ptr(), is, Some(sh_bf_ptr), &mw.shared_down, s.sh.as_ptr(), d, t)?;
            } else {
                self.linear(s.shact.as_ptr(), is, &mw.shared_down, s.sh.as_ptr(), d, t)?;
            }
        }
        Ok(())
    }

    /// Stage ONLY the active routed experts of a host-offloaded MoE layer into reusable GPU VRAM
    /// scratch via Copy-Engine `cudaMemcpyAsync` H2D DMA, overlapping `down` DMA on `copy_stream`
    /// with `gate_up` (and optional GPU-resident `shared_expert`) compute on `self.stream`.
    /// Preserves 100% bit-exact parity with GPU-resident MoE kernels while turning laptop PCIe 4.0 x8
    /// SM zero-copy (~93 MB/s) into full Copy-Engine DMA speed (~10-14 GB/s) with ~27 MiB scratch.
    fn moe_routed_dma_staged(
        &self,
        mw: &MoeWeights,
        t: usize,
        mut overlap_shared: Option<&mut dyn FnMut() -> Result<()>>,
    ) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, e, k) = (a.hidden_size, a.num_experts, a.experts_per_tok);
        let pairs = t * k;
        let mut stg_guard = self
            .expert_stage
            .as_ref()
            .expect("moe_routed_dma_staged requires expert_stage")
            .borrow_mut();
        let stg = &mut *stg_guard;
        ensure!(pairs <= stg.max_pairs, "MoE DMA staging pairs {pairs} exceeds max_pairs {}", stg.max_pairs);

        unsafe {
            self.stream.d2h(stg.h_tidx.as_ptr().cast(), s.tidx.ptr().cast_const(), pairs * 4)?;
        }
        self.stream.synchronize()?;

        let gu_data_stride = mw.gate_up.expert_data_bytes();
        let gu_scales_stride = mw.gate_up.expert_scales_bytes();
        let dn_data_stride = mw.down.expert_data_bytes();
        let dn_scales_stride = mw.down.expert_scales_bytes();
        let gu_data_src = mw.gate_up.data_host_ptr() as *const u8;
        let gu_scales_src = mw.gate_up.scales_host_ptr() as *const u8;
        let dn_data_src = mw.down.data_host_ptr() as *const u8;
        let dn_scales_src = mw.down.scales_host_ptr() as *const u8;
        let gu_s2_src = mw.gate_up.host_scale2();
        let dn_s2_src = mw.down.host_scale2();
        let gu_s2_stride = gu_s2_src.map_or(0, |v| v.len() / e);
        let dn_s2_stride = dn_s2_src.map_or(0, |v| v.len() / e);

        let gu_data_dst = stg.gu_data.ptr() as *mut u8;
        let gu_scales_dst = stg.gu_scales.ptr() as *mut u8;
        let dn_data_dst = stg.dn_data.ptr() as *mut u8;
        let dn_scales_dst = stg.dn_scales.ptr() as *mut u8;

        let mut shared_ran = false;

        if t == 1 && pairs <= stg.stage_cap {
            // Fast T=1 decode path: pack the k active experts directly into slots 0..k and launch
            // the fastest ungrouped MoE kernels with constant identity indices d_iota_idx = 0..k.
            let c = pairs;
            stg.gu_copies.clear();
            stg.dn_copies.clear();
            for slot in 0..c {
                let exp_i32 = stg.h_tidx.as_slice()[slot];
                ensure!(
                    exp_i32 >= 0 && (exp_i32 as usize) < e,
                    "router topk_idx[{slot}] = {exp_i32} out of bounds 0..{e}"
                );
                let exp = exp_i32 as usize;
                unsafe {
                    stg.gu_copies.push((
                        gu_data_dst.add(slot * gu_data_stride).cast(),
                        gu_data_src.add(exp * gu_data_stride).cast(),
                        gu_data_stride,
                    ));
                    if gu_scales_stride > 0 {
                        stg.gu_copies.push((
                            gu_scales_dst.add(slot * gu_scales_stride).cast(),
                            gu_scales_src.add(exp * gu_scales_stride).cast(),
                            gu_scales_stride,
                        ));
                    }
                    stg.dn_copies.push((
                        dn_data_dst.add(slot * dn_data_stride).cast(),
                        dn_data_src.add(exp * dn_data_stride).cast(),
                        dn_data_stride,
                    ));
                    if dn_scales_stride > 0 {
                        stg.dn_copies.push((
                            dn_scales_dst.add(slot * dn_scales_stride).cast(),
                            dn_scales_src.add(exp * dn_scales_stride).cast(),
                            dn_scales_stride,
                        ));
                    }
                }
                if let Some(src_s2) = gu_s2_src {
                    stg.h_gu_scale2.as_mut_slice()[slot * gu_s2_stride..(slot + 1) * gu_s2_stride]
                        .copy_from_slice(&src_s2[exp * gu_s2_stride..(exp + 1) * gu_s2_stride]);
                }
                if let Some(src_s2) = dn_s2_src {
                    stg.h_dn_scale2.as_mut_slice()[slot * dn_s2_stride..(slot + 1) * dn_s2_stride]
                        .copy_from_slice(&src_s2[exp * dn_s2_stride..(exp + 1) * dn_s2_stride]);
                }
            }
            if gu_s2_stride > 0 {
                stg.gu_copies.push((
                    stg.gu_scale2.ptr(),
                    stg.h_gu_scale2.as_ptr().cast(),
                    c * gu_s2_stride * 4,
                ));
            }
            if dn_s2_stride > 0 {
                stg.dn_copies.push((
                    stg.dn_scale2.ptr(),
                    stg.h_dn_scale2.as_ptr().cast(),
                    c * dn_s2_stride * 4,
                ));
            }

            unsafe { self.stream.h2d_batch(&stg.gu_copies)? };
            stg.ev_gu.record(&self.stream)?;
            stg.copy_stream.wait_event(&stg.ev_gu)?;
            unsafe { stg.copy_stream.h2d_batch(&stg.dn_copies)? };
            stg.ev_dn.record(&stg.copy_stream)?;

            let stage_gu = ffi::ZfExpertWeight {
                data: stg.gu_data.ptr(),
                scales: if gu_scales_stride > 0 { stg.gu_scales.ptr() } else { ptr::null() },
                scale2: if gu_s2_stride > 0 { stg.gu_scale2.as_ptr::<f32>().cast_const() } else { ptr::null() },
                qtype: mw.gate_up.qtype,
                n_experts: c as i32,
                n: mw.gate_up.n as i32,
                k: mw.gate_up.k as i32,
            };
            k!(zf_moe_gate_up_swiglu(
                s.mixed.as_ptr(),
                d as i32,
                1,
                stg.d_iota_idx.as_ptr(),
                k as i32,
                stage_gu,
                s.act.as_ptr(),
                st
            ));
            if let Some(ref mut sh_fn) = overlap_shared {
                sh_fn()?;
                shared_ran = true;
            }
            self.stream.wait_event(&stg.ev_dn)?;
            let stage_dn = ffi::ZfExpertWeight {
                data: stg.dn_data.ptr(),
                scales: if dn_scales_stride > 0 { stg.dn_scales.ptr() } else { ptr::null() },
                scale2: if dn_s2_stride > 0 { stg.dn_scale2.as_ptr::<f32>().cast_const() } else { ptr::null() },
                qtype: mw.down.qtype,
                n_experts: c as i32,
                n: mw.down.n as i32,
                k: mw.down.k as i32,
            };
            k!(zf_moe_down(
                s.act.as_ptr(),
                1,
                stg.d_iota_idx.as_ptr(),
                k as i32,
                stage_dn,
                s.pairs.as_ptr(),
                st
            ));
        } else {
            // T > 1 prefill / verify path: deduplicate active experts across tokens so each unique
            // expert is transferred over PCIe ONCE via Copy-Engine DMA in bounded chunks <= stage_cap.
            let chunks = plan_staged_expert_chunks(&stg.h_tidx.as_slice()[..pairs], e, stg.stage_cap)?;
            let use_pack_gu = matches!(mw.gate_up.qtype, ffi::ZF_Q_W4G128 | ffi::ZF_Q_W3G128 | ffi::ZF_Q_W2G128) && d == 2048;
            let (gu_h2, gu_sc) = if use_pack_gu {
                k!(zf_pack_moe_act_f32_to_h2(
                    mw.gate_up.qtype,
                    s.mixed.as_ptr(),
                    d as i32,
                    t as i32,
                    d as i32,
                    s.moe_act_h2.as_ptr(),
                    s.moe_act_scales.as_ptr(),
                    st
                ));
                (s.moe_act_h2.as_ptr::<u32>() as *const u32, s.moe_act_scales.as_ptr::<f32>() as *const f32)
            } else {
                (ptr::null(), ptr::null())
            };

            let n_chunks = chunks.len();
            for (chunk_idx, chunk) in chunks.iter().enumerate() {
                let c = chunk.experts.len();
                let np = chunk.u_pairs.len();
                stg.h_u_exp.as_mut_slice()[..c].copy_from_slice(&chunk.u_exp);
                stg.h_u_off.as_mut_slice()[..c].copy_from_slice(&chunk.u_off);
                stg.h_u_cnt.as_mut_slice()[..c].copy_from_slice(&chunk.u_cnt);
                stg.h_u_pairs.as_mut_slice()[..np].copy_from_slice(&chunk.u_pairs);
                stg.h_u_num.as_mut_slice()[0] = c as i32;

                stg.gu_copies.clear();
                stg.dn_copies.clear();
                for (slot, &exp) in chunk.experts.iter().enumerate() {
                    unsafe {
                        stg.gu_copies.push((
                            gu_data_dst.add(slot * gu_data_stride).cast(),
                            gu_data_src.add(exp * gu_data_stride).cast(),
                            gu_data_stride,
                        ));
                        if gu_scales_stride > 0 {
                            stg.gu_copies.push((
                                gu_scales_dst.add(slot * gu_scales_stride).cast(),
                                gu_scales_src.add(exp * gu_scales_stride).cast(),
                                gu_scales_stride,
                            ));
                        }
                        stg.dn_copies.push((
                            dn_data_dst.add(slot * dn_data_stride).cast(),
                            dn_data_src.add(exp * dn_data_stride).cast(),
                            dn_data_stride,
                        ));
                        if dn_scales_stride > 0 {
                            stg.dn_copies.push((
                                dn_scales_dst.add(slot * dn_scales_stride).cast(),
                                dn_scales_src.add(exp * dn_scales_stride).cast(),
                                dn_scales_stride,
                            ));
                        }
                    }
                    if let Some(src_s2) = gu_s2_src {
                        stg.h_gu_scale2.as_mut_slice()[slot * gu_s2_stride..(slot + 1) * gu_s2_stride]
                            .copy_from_slice(&src_s2[exp * gu_s2_stride..(exp + 1) * gu_s2_stride]);
                    }
                    if let Some(src_s2) = dn_s2_src {
                        stg.h_dn_scale2.as_mut_slice()[slot * dn_s2_stride..(slot + 1) * dn_s2_stride]
                            .copy_from_slice(&src_s2[exp * dn_s2_stride..(exp + 1) * dn_s2_stride]);
                    }
                }
                if gu_s2_stride > 0 {
                    stg.gu_copies.push((
                        stg.gu_scale2.ptr(),
                        stg.h_gu_scale2.as_ptr().cast(),
                        c * gu_s2_stride * 4,
                    ));
                }
                stg.gu_copies.push((stg.d_u_exp.ptr(), stg.h_u_exp.as_ptr().cast(), c * 4));
                stg.gu_copies.push((stg.d_u_off.ptr(), stg.h_u_off.as_ptr().cast(), c * 4));
                stg.gu_copies.push((stg.d_u_cnt.ptr(), stg.h_u_cnt.as_ptr().cast(), c * 4));
                stg.gu_copies.push((stg.d_u_pairs.ptr(), stg.h_u_pairs.as_ptr().cast(), np * 4));
                stg.gu_copies.push((stg.d_u_num.ptr(), stg.h_u_num.as_ptr().cast(), 4));
                if dn_s2_stride > 0 {
                    stg.dn_copies.push((
                        stg.dn_scale2.ptr(),
                        stg.h_dn_scale2.as_ptr().cast(),
                        c * dn_s2_stride * 4,
                    ));
                }

                unsafe { self.stream.h2d_batch(&stg.gu_copies)? };
                stg.ev_gu.record(&self.stream)?;
                stg.copy_stream.wait_event(&stg.ev_gu)?;
                unsafe { stg.copy_stream.h2d_batch(&stg.dn_copies)? };
                stg.ev_dn.record(&stg.copy_stream)?;

                let stage_gu = ffi::ZfExpertWeight {
                    data: stg.gu_data.ptr(),
                    scales: if gu_scales_stride > 0 { stg.gu_scales.ptr() } else { ptr::null() },
                    scale2: if gu_s2_stride > 0 { stg.gu_scale2.as_ptr::<f32>().cast_const() } else { ptr::null() },
                    qtype: mw.gate_up.qtype,
                    n_experts: c as i32,
                    n: mw.gate_up.n as i32,
                    k: mw.gate_up.k as i32,
                };
                k!(zf_moe_gate_up_swiglu_grouped(
                    s.mixed.as_ptr(),
                    d as i32,
                    gu_h2,
                    gu_sc,
                    t as i32,
                    k as i32,
                    stage_gu,
                    stg.d_u_exp.as_ptr(),
                    stg.d_u_off.as_ptr(),
                    stg.d_u_cnt.as_ptr(),
                    stg.d_u_pairs.as_ptr(),
                    stg.d_u_num.as_ptr(),
                    s.act.as_ptr(),
                    st
                ));
                if chunk_idx == 0
                    && let Some(ref mut sh_fn) = overlap_shared
                {
                    sh_fn()?;
                    shared_ran = true;
                }
                self.stream.wait_event(&stg.ev_dn)?;
                let stage_dn = ffi::ZfExpertWeight {
                    data: stg.dn_data.ptr(),
                    scales: if dn_scales_stride > 0 { stg.dn_scales.ptr() } else { ptr::null() },
                    scale2: if dn_s2_stride > 0 { stg.dn_scale2.as_ptr::<f32>().cast_const() } else { ptr::null() },
                    qtype: mw.down.qtype,
                    n_experts: c as i32,
                    n: mw.down.n as i32,
                    k: mw.down.k as i32,
                };
                k!(zf_moe_down_grouped(
                    s.act.as_ptr(),
                    ptr::null(),
                    ptr::null(),
                    t as i32,
                    k as i32,
                    stage_dn,
                    stg.d_u_exp.as_ptr(),
                    stg.d_u_off.as_ptr(),
                    stg.d_u_cnt.as_ptr(),
                    stg.d_u_pairs.as_ptr(),
                    stg.d_u_num.as_ptr(),
                    s.pairs.as_ptr(),
                    st
                ));
                if chunk_idx + 1 < n_chunks {
                    // Ensure all pinned host metadata/scale2 reads from this chunk finished before overwriting.
                    stg.ev_dn.synchronize()?;
                }
            }
        }

        if !shared_ran
            && let Some(ref mut sh_fn) = overlap_shared
        {
            sh_fn()?;
        }
        Ok(())
    }

    fn moe_block(&self, mw: &MoeWeights, t: usize, mixed: MixedAct) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, e, k) = (a.hidden_size, a.num_experts, a.experts_per_tok);
        self.linear_mixed(&mw.router, s.rlog.as_ptr(), e, t, mixed)?;
        let shared_mixed = MixedAct { bf16: mixed.bf16, nvfp4: mixed.nvfp4 && mw.router.qtype != ffi::ZF_Q_FP8 };
        k!(zf_moe_router_topk(s.rlog.as_ptr(), e as i32, t as i32, e as i32, k as i32, s.tidx.as_ptr(), s.tw.as_ptr(), st));
        if self.expert_stage.is_some() && mw.gate_up.is_host_mapped() && mw.down.is_host_mapped() {
            let mut sh = || self.moe_shared_expert(mw, t, shared_mixed);
            self.moe_routed_dma_staged(mw, t, Some(&mut sh))?;
        } else {
            if t >= self.moe_sm120_mma_min_t
                && self.moe_sm120_mma > 0
                && mw.gate_up.qtype == ffi::ZF_Q_NVFP4_G16
                && mw.down.qtype == ffi::ZF_Q_NVFP4_G16
                && d == 2048
                && a.moe_intermediate == 512
                && e <= 256
                && t * k * 4 <= s.moe_u_pairs.bytes()
                && t * (d / 2) <= s.moe_act_h2.bytes()
                && t * k * (a.moe_intermediate / 2) <= s.moe_act_h2.bytes()
                && t * (d / 16) <= s.moe_act_sf.bytes()
                && t * k * (a.moe_intermediate / 16) <= s.moe_act_sf.bytes()
            {
                // Mission #44 Pillar 3: Blackwell SM120 native NVFP4 block-scaled MMA routed strictly
                // to prefill / large-batch (`t >= moe_sm120_mma_min_t`, default `64`), keeping
                // decode/verify `T < 64` 100% bandwidth-optimal `HFMA2` and `T == 1` 0% untouched.
                k!(zf_nvfp4_moe_quant_act_e2m1(
                    s.mixed.as_ptr(), d as i32, t as i32, d as i32,
                    s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(), st
                ));
                let use_grouped_mma = self.moe_sm120_mma >= 2 || t >= self.moe_sm120_mma_group_min_t;
                if use_grouped_mma {
                    k!(zf_moe_group_experts(
                        s.tidx.as_ptr(),
                        (t * k) as i32,
                        e as i32,
                        s.moe_u_exp.as_ptr(),
                        s.moe_u_off.as_ptr(),
                        s.moe_u_cnt.as_ptr(),
                        s.moe_u_pairs.as_ptr(),
                        s.moe_u_num.as_ptr(),
                        st
                    ));
                    k!(zf_nvfp4_g16_moe_gate_up_swiglu_grouped_sm120_mma(
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(),
                        t as i32, k as i32, mw.gate_up.zf_experts(),
                        s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(),
                        s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), s.act.as_ptr(), st
                    ));
                    k!(zf_nvfp4_moe_quant_act_e2m1(
                        s.act.as_ptr(), a.moe_intermediate as i32, (t * k) as i32, a.moe_intermediate as i32,
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(), st
                    ));
                    k!(zf_nvfp4_g16_moe_down_grouped_sm120_mma(
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(),
                        t as i32, k as i32, mw.down.zf_experts(),
                        s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(),
                        s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), s.pairs.as_ptr(), st
                    ));
                } else {
                    k!(zf_nvfp4_g16_moe_gate_up_swiglu_sm120_mma(
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(),
                        t as i32, s.tidx.as_ptr(), k as i32, mw.gate_up.zf_experts(), s.act.as_ptr(), st
                    ));
                    k!(zf_nvfp4_moe_quant_act_e2m1(
                        s.act.as_ptr(), a.moe_intermediate as i32, (t * k) as i32, a.moe_intermediate as i32,
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(), st
                    ));
                    k!(zf_nvfp4_g16_moe_down_sm120_mma(
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(),
                        t as i32, s.tidx.as_ptr(), k as i32, mw.down.zf_experts(), s.pairs.as_ptr(), st
                    ));
                }
            } else {
                let group_min_t = if mw.gate_up.qtype == ffi::ZF_Q_NVFP4_G16 {
                    self.nvfp4_moe_group_min_t
                } else {
                    self.moe_group_min_t
                };
                let use_lowm_dedup = nvfp4_moe_lowm_dedup_active(
                    self.nvfp4_moe_lowm_dedup,
                    mw.gate_up.qtype,
                    mw.down.qtype,
                    t,
                    self.nvfp4_moe_lowm_dedup_min_t,
                    group_min_t,
                    k,
                    e,
                    s.moe_u_pairs.bytes(),
                );
                if use_lowm_dedup {
                    k!(zf_nvfp4_moe_lowm_dedup_pack(
                        s.tidx.as_ptr(),
                        (t * k) as i32,
                        e as i32,
                        s.moe_u_exp.as_ptr(),
                        s.moe_u_off.as_ptr(),
                        s.moe_u_cnt.as_ptr(),
                        s.moe_u_pairs.as_ptr(),
                        s.moe_u_num.as_ptr(),
                        st
                    ));
                    if nvfp4_moe_lowm_uses_hfma2(
                        self.nvfp4_moe_lowm_hfma2,
                        self.moe_hfma2,
                        self.moe_prepack_h2,
                        d,
                        a.moe_intermediate,
                        t,
                        k,
                        s.moe_act_h2.bytes(),
                    ) {
                        k!(zf_nvfp4_moe_pack_act_h2(
                            s.mixed.as_ptr(),
                            d as i32,
                            t as i32,
                            d as i32,
                            s.moe_act_h2.as_ptr(),
                            s.moe_act_scales.as_ptr(),
                            st
                        ));
                        k!(zf_moe_gate_up_swiglu_grouped(
                            s.mixed.as_ptr(),
                            d as i32,
                            s.moe_act_h2.as_ptr(),
                            s.moe_act_scales.as_ptr(),
                            t as i32,
                            k as i32,
                            mw.gate_up.zf_experts(),
                            s.moe_u_exp.as_ptr(),
                            s.moe_u_off.as_ptr(),
                            s.moe_u_cnt.as_ptr(),
                            s.moe_u_pairs.as_ptr(),
                            s.moe_u_num.as_ptr(),
                            s.act.as_ptr(),
                            st
                        ));
                        k!(zf_nvfp4_moe_pack_act_h2(
                            s.act.as_ptr(),
                            a.moe_intermediate as i32,
                            (t * k) as i32,
                            a.moe_intermediate as i32,
                            s.moe_act_h2.as_ptr(),
                            s.moe_act_scales.as_ptr(),
                            st
                        ));
                        k!(zf_moe_down_grouped(
                            s.act.as_ptr(),
                            s.moe_act_h2.as_ptr(),
                            s.moe_act_scales.as_ptr(),
                            t as i32,
                            k as i32,
                            mw.down.zf_experts(),
                            s.moe_u_exp.as_ptr(),
                            s.moe_u_off.as_ptr(),
                            s.moe_u_cnt.as_ptr(),
                            s.moe_u_pairs.as_ptr(),
                            s.moe_u_num.as_ptr(),
                            s.pairs.as_ptr(),
                            st
                        ));
                    } else {
                        k!(zf_nvfp4_g16_moe_gate_up_swiglu_lowm_grouped(
                            s.mixed.as_ptr(),
                            d as i32,
                            t as i32,
                            k as i32,
                            mw.gate_up.zf_experts(),
                            s.moe_u_exp.as_ptr(),
                            s.moe_u_off.as_ptr(),
                            s.moe_u_cnt.as_ptr(),
                            s.moe_u_pairs.as_ptr(),
                            s.moe_u_num.as_ptr(),
                            s.act.as_ptr(),
                            st
                        ));
                        k!(zf_nvfp4_g16_moe_down_lowm_grouped(
                            s.act.as_ptr(),
                            t as i32,
                            k as i32,
                            mw.down.zf_experts(),
                            s.moe_u_exp.as_ptr(),
                            s.moe_u_off.as_ptr(),
                            s.moe_u_cnt.as_ptr(),
                            s.moe_u_pairs.as_ptr(),
                            s.moe_u_num.as_ptr(),
                            s.pairs.as_ptr(),
                            st
                        ));
                    }
                } else if t >= group_min_t && e <= 256 && t * k * 4 <= s.moe_u_pairs.bytes() {
                    k!(zf_moe_group_experts(
                        s.tidx.as_ptr(),
                        (t * k) as i32,
                        e as i32,
                        s.moe_u_exp.as_ptr(),
                        s.moe_u_off.as_ptr(),
                        s.moe_u_cnt.as_ptr(),
                        s.moe_u_pairs.as_ptr(),
                        s.moe_u_num.as_ptr(),
                        st
                    ));
                    let use_pack_gu = (matches!(mw.gate_up.qtype, ffi::ZF_Q_W4G128 | ffi::ZF_Q_W3G128 | ffi::ZF_Q_W2G128)
                        || (mw.gate_up.qtype == ffi::ZF_Q_NVFP4_G16 && self.moe_prepack_h2 && self.moe_hfma2 && t >= 2))
                        && d == 2048;
                    let (gu_h2, gu_sc) = if use_pack_gu {
                        k!(zf_pack_moe_act_f32_to_h2(mw.gate_up.qtype, s.mixed.as_ptr(), d as i32, t as i32, d as i32, s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), st));
                        (s.moe_act_h2.as_ptr::<u32>() as *const u32, s.moe_act_scales.as_ptr::<f32>() as *const f32)
                    } else {
                        (ptr::null(), ptr::null())
                    };
                    k!(zf_moe_gate_up_swiglu_grouped(
                        s.mixed.as_ptr(),
                        d as i32,
                        gu_h2,
                        gu_sc,
                        t as i32,
                        k as i32,
                        mw.gate_up.zf_experts(),
                        s.moe_u_exp.as_ptr(),
                        s.moe_u_off.as_ptr(),
                        s.moe_u_cnt.as_ptr(),
                        s.moe_u_pairs.as_ptr(),
                        s.moe_u_num.as_ptr(),
                        s.act.as_ptr(),
                        st
                    ));
                    let use_pack_dn = (matches!(mw.down.qtype, ffi::ZF_Q_W4G128 | ffi::ZF_Q_W3G128 | ffi::ZF_Q_W2G128)
                        || (mw.down.qtype == ffi::ZF_Q_NVFP4_G16 && self.moe_prepack_h2 && self.moe_hfma2 && t >= 2))
                        && a.moe_intermediate == 512;
                    let (dn_h2, dn_sc) = if use_pack_dn {
                        k!(zf_pack_moe_act_f32_to_h2(mw.down.qtype, s.act.as_ptr(), a.moe_intermediate as i32, (t * k) as i32, a.moe_intermediate as i32, s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), st));
                        (s.moe_act_h2.as_ptr::<u32>() as *const u32, s.moe_act_scales.as_ptr::<f32>() as *const f32)
                    } else {
                        (ptr::null(), ptr::null())
                    };
                    k!(zf_moe_down_grouped(
                        s.act.as_ptr(),
                        dn_h2,
                        dn_sc,
                        t as i32,
                        k as i32,
                        mw.down.zf_experts(),
                        s.moe_u_exp.as_ptr(),
                        s.moe_u_off.as_ptr(),
                        s.moe_u_cnt.as_ptr(),
                        s.moe_u_pairs.as_ptr(),
                        s.moe_u_num.as_ptr(),
                        s.pairs.as_ptr(),
                        st
                    ));
                } else {
                    if t >= 2
                        && self.moe_prepack_h2
                        && self.moe_hfma2
                        && mw.gate_up.qtype == ffi::ZF_Q_NVFP4_G16
                        && d == 2048
                        && t * d * 2 <= s.moe_act_h2.bytes()
                    {
                        k!(zf_nvfp4_moe_pack_act_h2(
                            s.mixed.as_ptr(), d as i32, t as i32, d as i32,
                            s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), st
                        ));
                        k!(zf_nvfp4_g16_moe_gate_up_swiglu_pre(
                            s.mixed.as_ptr(), d as i32, s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(),
                            t as i32, s.tidx.as_ptr(), k as i32, mw.gate_up.zf_experts(), s.act.as_ptr(), st
                        ));
                    } else {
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
                    }
                    if t >= 2
                        && self.moe_prepack_h2
                        && self.moe_hfma2
                        && mw.down.qtype == ffi::ZF_Q_NVFP4_G16
                        && a.moe_intermediate == 512
                        && t * k * a.moe_intermediate * 2 <= s.moe_act_h2.bytes()
                    {
                        k!(zf_nvfp4_moe_pack_act_h2(
                            s.act.as_ptr(), a.moe_intermediate as i32, (t * k) as i32, a.moe_intermediate as i32,
                            s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), st
                        ));
                        k!(zf_nvfp4_g16_moe_down_pre(
                            s.act.as_ptr(), s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(),
                            t as i32, s.tidx.as_ptr(), k as i32, mw.down.zf_experts(), s.pairs.as_ptr(), st
                        ));
                    } else {
                        k!(zf_moe_down(s.act.as_ptr(), t as i32, s.tidx.as_ptr(), k as i32, mw.down.zf_experts(), s.pairs.as_ptr(), st));
                    }
                }
            }
            // Shared expert MUST run for both SM120 MMA and HFMA2/legacy routed paths before zf_moe_combine.
            self.moe_shared_expert(mw, t, shared_mixed)?;
        }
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
        let have_bf16 = self.hc_pre(res, &lw.attn_hc, f.t)?;
        self.layer_body(lw, 0, res, f, gdn_cache, kv_layer, kv_round_mode, gates.0, have_bf16, None, false)?;
        self.hc_post(res, &lw.mlp_hc, gates.1, f.t)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_body(
        &self,
        lw: &LayerWeights,
        phys_layer: usize,
        res: *mut f32,
        f: &Fwd,
        gdn_cache: Option<usize>,
        kv_layer: Option<usize>,
        kv_round_mode: KvRoundMode,
        attn_gate: *const f32,
        mixed: MixedAct,
        spotlight: Option<&mut SpotlightCapture<'_>>,
        skip_stop_tail: bool,
    ) -> Result<()> {
        match &lw.mixer {
            Mixer::Gdn(gw) => {
                if skip_stop_tail {
                    return Ok(());
                }
                self.gdn_block(gw, gdn_cache.context("GDN layer without a recurrent cache slot")?, f, kv_round_mode, mixed)?;
            }
            Mixer::Attn(aw) => {
                self.attn_block(
                    aw,
                    phys_layer,
                    kv_layer.context("attention layer without a KV slot")?,
                    f,
                    kv_round_mode,
                    mixed,
                    spotlight,
                    skip_stop_tail,
                )?;
                if skip_stop_tail {
                    return Ok(());
                }
            }
        }
        let mixed_mlp = self.hc_post_then_pre(res, &lw.attn_hc, &lw.mlp_hc, attn_gate, f.t)?;
        self.moe_block(&lw.moe, f.t, mixed_mlp)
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
    fn launch_trunk_profiled(&self, f: &Fwd) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, hc, t) = (a.hidden_size, a.hc_count, f.t);
        let res = s.res.as_ptr::<f32>();
        let mut evs: Vec<(u8, Event)> = Vec::with_capacity(a.num_layers() * 9 + 4);
        let mut mark = |tag: u8| -> Result<()> {
            let e = Event::new_timed()?;
            e.record(&self.stream)?;
            evs.push((tag, e));
            Ok(())
        };
        // Bucket tags: 0=embed, 1=hc_pre, 2=gdn_lin, 3=gdn_core, 4=attn, 5=hc_mid, 6=moe_r, 7=moe_exp, 8=moe_sh, 9=hc_post, 10=head
        mark(0)?;
        self.embed_input(f, hc, res)?;
        mark(0)?;
        let mut pending_post: Option<&HcWeights> = None;
        for layer in 0..a.num_layers() {
            let lw = &self.w.layers[layer];
            let have_bf16 = if let Some(prev_hw) = pending_post.take() {
                self.hc_post_then_pre(res, prev_hw, &lw.attn_hc, ptr::null(), t)?
            } else {
                self.hc_pre(res, &lw.attn_hc, t)?
            };
            mark(1)?;
            match &lw.mixer {
                Mixer::Gdn(gw) => {
                    let conv = a.gdn_conv_dim();
                    let nqz = conv + a.gdn_value_dim();
                    self.linear_mixed(&gw.in_qkvz, s.gin.as_ptr(), nqz, t, have_bf16)?;
                    self.linear_mixed(&gw.in_ba, s.ba.as_ptr(), 2 * a.linear_v_heads, t, have_bf16)?;
                    mark(2)?;
                    let cache_layer = self.slots.gdn_slot(layer, 0).unwrap();
                    let state = &self.gdn_conv[cache_layer];
                    k!(zf_gdn_conv1d_silu(s.gin.as_ptr(), nqz as i32, gw.conv1d.ptr(), a.conv_kernel as i32, state.pool.as_ptr(), f.slot_ids, f.cu, f.b as i32, conv as i32, s.conv_out.as_ptr(), state.prefix_ptr(f.save_spec_prefixes), self.cfg.spec_draft as i32, st));
                    let (hk, hv, dk, dv) = (a.linear_k_heads as i32, a.linear_v_heads as i32, a.linear_k_dim as i32, a.linear_v_dim as i32);
                    k!(zf_gdn_prep(s.conv_out.as_ptr(), t as i32, hk, hv, dk, dv, s.ba.as_ptr(), 2 * hv, gw.a_log.ptr(), gw.dt_bias.ptr(), s.g.as_ptr(), s.beta.as_ptr(), st));
                    let ssm_region = &self.gdn_ssm[cache_layer];
                    let use_pp = self.gdn_pingpong && ssm_region.rank1.is_some();
                    let buf_sel = if use_pp { self.gdn_buf_sel_dev.as_ptr::<i32>() } else { ptr::null() };
                    let alt_pool = if use_pp { ssm_region.prefix_ptr(true) } else { ptr::null_mut() };
                    if f.gdn_replay_ssm && dk == 128 && dv == 128 && ssm_region.rank1.is_some() {
                        k!(zf_gdn_treewy_verify128(
                            s.conv_out.as_ptr(), s.g.as_ptr(), s.beta.as_ptr(), ssm_region.pool.as_ptr(),
                            f.slot_ids, f.cu, f.b as i32, hk, hv, s.core.as_ptr(),
                            ssm_region.prefix_ptr(true), ssm_region.rank1_ptr(true),
                            self.gdn_rank1_cap as i32, buf_sel, f.tree_parent_idx, f.tree_parent_stride,
                            self.gdn_ring_len_dev.as_ptr(), 0, st
                        ));
                    } else if f.save_spec_prefixes && dk == 128 && dv == 128 && ssm_region.rank1.is_some() {
                        k!(zf_gdn_recurrent_rank1(s.conv_out.as_ptr(), s.g.as_ptr(), s.beta.as_ptr(), ssm_region.pool.as_ptr(), f.slot_ids, f.cu, f.b as i32, hk, hv, s.core.as_ptr(), ssm_region.prefix_ptr(true), ssm_region.rank1_ptr(true), self.gdn_rank1_cap as i32, buf_sel, st));
                    } else {
                        k!(zf_gdn_recurrent(s.conv_out.as_ptr(), s.g.as_ptr(), s.beta.as_ptr(), ssm_region.pool.as_ptr(), alt_pool, buf_sel, f.slot_ids, f.cu, f.b as i32, hk, hv, dk, dv, s.core.as_ptr(), ssm_region.prefix_ptr(f.save_spec_prefixes), self.cfg.spec_draft as i32, st));
                    }
                    let vdim = a.gdn_value_dim();
                    let out_nvfp4 = gw.out_proj.qtype == ffi::ZF_Q_NVFP4
                        && self.fp8_blas.is_some()
                        && dv == 128
                        && (nqz & 3) == 0
                        && (vdim & 63) == 0
                        && t * (vdim / 2) <= s.x_fp8.bytes();
                    if out_nvfp4 {
                        let write_f32 = i32::from(gw.out_proj.delta.is_some());
                        k!(zf_gdn_gated_rmsnorm_nvfp4(
                            s.core.as_ptr(), s.gin.at::<f32>(conv), nqz as i32, gw.norm.ptr(),
                            t as i32, hv, dv, a.rms_eps, write_f32, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), st
                        ));
                        mark(3)?;
                        let handle = self.fp8_blas.as_ref().unwrap().raw();
                        k!(zf_nvfp4_linear_prequant(
                            handle, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), gw.out_proj.zf(), s.y.as_ptr(), d as i32, t as i32, st
                        ));
                    } else {
                        let out_bf16 = gw.out_proj.qtype == ffi::ZF_Q_BF16 && t >= self.cublas_bf16_min_m && t * vdim * 2 <= s.x_bf16.bytes();
                        let out_bf_ptr = if out_bf16 { s.x_bf16.as_ptr::<u16>() } else { ptr::null_mut() };
                        k!(zf_gdn_gated_rmsnorm(s.core.as_ptr(), s.gin.at::<f32>(conv), nqz as i32, gw.norm.ptr(), t as i32, hv, dv, a.rms_eps, out_bf_ptr, st));
                        mark(3)?;
                        if out_bf16 {
                            self.blas.gemm_bf16_f32_nt(t, d, vdim, out_bf_ptr, vdim, gw.out_proj.zf().data.cast(), vdim, s.y.as_ptr(), d, 0.0)?;
                        } else {
                            self.linear(s.core.as_ptr(), vdim, &gw.out_proj, s.y.as_ptr(), d, t)?;
                        }
                    }
                    mark(2)?;
                }
                Mixer::Attn(aw) => {
                    self.attn_block(aw, layer, self.slots.kv_slot(layer).unwrap(), f, KvRoundMode::Commit, have_bf16, None, false)?;
                    mark(4)?;
                }
            }
            let have_bf16_mlp = self.hc_post_then_pre(res, &lw.attn_hc, &lw.mlp_hc, ptr::null(), t)?;
            mark(5)?;
            let mw = &lw.moe;
            let (e, k, is) = (a.num_experts, a.experts_per_tok, a.shared_intermediate);
            self.linear_mixed(&mw.router, s.rlog.as_ptr(), e, t, have_bf16_mlp)?;
            k!(zf_moe_router_topk(s.rlog.as_ptr(), e as i32, t as i32, e as i32, k as i32, s.tidx.as_ptr(), s.tw.as_ptr(), st));
            let group_min_t = if mw.gate_up.qtype == ffi::ZF_Q_NVFP4_G16 {
                self.nvfp4_moe_group_min_t
            } else {
                self.moe_group_min_t
            };
            let staged = self.expert_stage.is_some() && mw.gate_up.is_host_mapped() && mw.down.is_host_mapped();
            let sm120_mma = !staged
                && t >= self.moe_sm120_mma_min_t
                && self.moe_sm120_mma > 0
                && mw.gate_up.qtype == ffi::ZF_Q_NVFP4_G16
                && mw.down.qtype == ffi::ZF_Q_NVFP4_G16
                && d == 2048
                && a.moe_intermediate == 512
                && e <= 256
                && t * k * 4 <= s.moe_u_pairs.bytes()
                && t * (d / 2) <= s.moe_act_h2.bytes()
                && t * k * (a.moe_intermediate / 2) <= s.moe_act_h2.bytes()
                && t * (d / 16) <= s.moe_act_sf.bytes()
                && t * k * (a.moe_intermediate / 16) <= s.moe_act_sf.bytes();
            let sm120_grouped = sm120_mma && (self.moe_sm120_mma >= 2 || t >= self.moe_sm120_mma_group_min_t);
            let lowm_dedup = !staged
                && !sm120_mma
                && nvfp4_moe_lowm_dedup_active(
                    self.nvfp4_moe_lowm_dedup,
                    mw.gate_up.qtype,
                    mw.down.qtype,
                    t,
                    self.nvfp4_moe_lowm_dedup_min_t,
                    group_min_t,
                    k,
                    e,
                    s.moe_u_pairs.bytes(),
                );
            let grouped = !staged && !sm120_mma && !lowm_dedup && t >= group_min_t && e <= 256 && t * k * 4 <= s.moe_u_pairs.bytes();
            if lowm_dedup {
                k!(zf_nvfp4_moe_lowm_dedup_pack(s.tidx.as_ptr(), (t * k) as i32, e as i32, s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(), s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), st));
            } else if grouped || sm120_grouped {
                k!(zf_moe_group_experts(s.tidx.as_ptr(), (t * k) as i32, e as i32, s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(), s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), st));
            }
            mark(6)?;
            if staged {
                self.moe_routed_dma_staged(mw, t, None)?;
            } else if lowm_dedup {
                if nvfp4_moe_lowm_uses_hfma2(
                    self.nvfp4_moe_lowm_hfma2,
                    self.moe_hfma2,
                    self.moe_prepack_h2,
                    d,
                    a.moe_intermediate,
                    t,
                    k,
                    s.moe_act_h2.bytes(),
                ) {
                    k!(zf_nvfp4_moe_pack_act_h2(s.mixed.as_ptr(), d as i32, t as i32, d as i32, s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), st));
                    k!(zf_moe_gate_up_swiglu_grouped(s.mixed.as_ptr(), d as i32, s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), t as i32, k as i32, mw.gate_up.zf_experts(), s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(), s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), s.act.as_ptr(), st));
                    k!(zf_nvfp4_moe_pack_act_h2(s.act.as_ptr(), a.moe_intermediate as i32, (t * k) as i32, a.moe_intermediate as i32, s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), st));
                    k!(zf_moe_down_grouped(s.act.as_ptr(), s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), t as i32, k as i32, mw.down.zf_experts(), s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(), s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), s.pairs.as_ptr(), st));
                } else {
                    k!(zf_nvfp4_g16_moe_gate_up_swiglu_lowm_grouped(s.mixed.as_ptr(), d as i32, t as i32, k as i32, mw.gate_up.zf_experts(), s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(), s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), s.act.as_ptr(), st));
                    k!(zf_nvfp4_g16_moe_down_lowm_grouped(s.act.as_ptr(), t as i32, k as i32, mw.down.zf_experts(), s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(), s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), s.pairs.as_ptr(), st));
                }
            } else if sm120_mma {
                k!(zf_nvfp4_moe_quant_act_e2m1(
                    s.mixed.as_ptr(), d as i32, t as i32, d as i32,
                    s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(), st
                ));
                if sm120_grouped {
                    k!(zf_nvfp4_g16_moe_gate_up_swiglu_grouped_sm120_mma(
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(),
                        t as i32, k as i32, mw.gate_up.zf_experts(),
                        s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(),
                        s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), s.act.as_ptr(), st
                    ));
                    k!(zf_nvfp4_moe_quant_act_e2m1(
                        s.act.as_ptr(), a.moe_intermediate as i32, (t * k) as i32, a.moe_intermediate as i32,
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(), st
                    ));
                    k!(zf_nvfp4_g16_moe_down_grouped_sm120_mma(
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(),
                        t as i32, k as i32, mw.down.zf_experts(),
                        s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(),
                        s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), s.pairs.as_ptr(), st
                    ));
                } else {
                    k!(zf_nvfp4_g16_moe_gate_up_swiglu_sm120_mma(
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(),
                        t as i32, s.tidx.as_ptr(), k as i32, mw.gate_up.zf_experts(), s.act.as_ptr(), st
                    ));
                    k!(zf_nvfp4_moe_quant_act_e2m1(
                        s.act.as_ptr(), a.moe_intermediate as i32, (t * k) as i32, a.moe_intermediate as i32,
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(), st
                    ));
                    k!(zf_nvfp4_g16_moe_down_sm120_mma(
                        s.moe_act_h2.as_ptr(), s.moe_act_sf.as_ptr(), s.moe_act_scales.as_ptr(),
                        t as i32, s.tidx.as_ptr(), k as i32, mw.down.zf_experts(), s.pairs.as_ptr(), st
                    ));
                }
            } else if grouped {
                let use_pack_gu = (matches!(mw.gate_up.qtype, ffi::ZF_Q_W4G128 | ffi::ZF_Q_W3G128 | ffi::ZF_Q_W2G128)
                    || (mw.gate_up.qtype == ffi::ZF_Q_NVFP4_G16 && self.moe_prepack_h2 && self.moe_hfma2 && t >= 2))
                    && d == 2048;
                let (gu_h2, gu_sc) = if use_pack_gu {
                    k!(zf_pack_moe_act_f32_to_h2(mw.gate_up.qtype, s.mixed.as_ptr(), d as i32, t as i32, d as i32, s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), st));
                    (s.moe_act_h2.as_ptr::<u32>() as *const u32, s.moe_act_scales.as_ptr::<f32>() as *const f32)
                } else {
                    (ptr::null(), ptr::null())
                };
                k!(zf_moe_gate_up_swiglu_grouped(s.mixed.as_ptr(), d as i32, gu_h2, gu_sc, t as i32, k as i32, mw.gate_up.zf_experts(), s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(), s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), s.act.as_ptr(), st));
                let use_pack_dn = (matches!(mw.down.qtype, ffi::ZF_Q_W4G128 | ffi::ZF_Q_W3G128 | ffi::ZF_Q_W2G128)
                    || (mw.down.qtype == ffi::ZF_Q_NVFP4_G16 && self.moe_prepack_h2 && self.moe_hfma2 && t >= 2))
                    && a.moe_intermediate == 512;
                let (dn_h2, dn_sc) = if use_pack_dn {
                    k!(zf_pack_moe_act_f32_to_h2(mw.down.qtype, s.act.as_ptr(), a.moe_intermediate as i32, (t * k) as i32, a.moe_intermediate as i32, s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), st));
                    (s.moe_act_h2.as_ptr::<u32>() as *const u32, s.moe_act_scales.as_ptr::<f32>() as *const f32)
                } else {
                    (ptr::null(), ptr::null())
                };
                k!(zf_moe_down_grouped(s.act.as_ptr(), dn_h2, dn_sc, t as i32, k as i32, mw.down.zf_experts(), s.moe_u_exp.as_ptr(), s.moe_u_off.as_ptr(), s.moe_u_cnt.as_ptr(), s.moe_u_pairs.as_ptr(), s.moe_u_num.as_ptr(), s.pairs.as_ptr(), st));
            } else {
                if t >= 2
                    && self.moe_prepack_h2
                    && self.moe_hfma2
                    && mw.gate_up.qtype == ffi::ZF_Q_NVFP4_G16
                    && d == 2048
                    && t * d * 2 <= s.moe_act_h2.bytes()
                {
                    k!(zf_nvfp4_moe_pack_act_h2(
                        s.mixed.as_ptr(), d as i32, t as i32, d as i32,
                        s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), st
                    ));
                    k!(zf_nvfp4_g16_moe_gate_up_swiglu_pre(
                        s.mixed.as_ptr(), d as i32, s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(),
                        t as i32, s.tidx.as_ptr(), k as i32, mw.gate_up.zf_experts(), s.act.as_ptr(), st
                    ));
                } else {
                    k!(zf_moe_gate_up_swiglu(s.mixed.as_ptr(), d as i32, t as i32, s.tidx.as_ptr(), k as i32, mw.gate_up.zf_experts(), s.act.as_ptr(), st));
                }
                if t >= 2
                    && self.moe_prepack_h2
                    && self.moe_hfma2
                    && mw.down.qtype == ffi::ZF_Q_NVFP4_G16
                    && a.moe_intermediate == 512
                    && t * k * a.moe_intermediate * 2 <= s.moe_act_h2.bytes()
                {
                    k!(zf_nvfp4_moe_pack_act_h2(
                        s.act.as_ptr(), a.moe_intermediate as i32, (t * k) as i32, a.moe_intermediate as i32,
                        s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(), st
                    ));
                    k!(zf_nvfp4_g16_moe_down_pre(
                        s.act.as_ptr(), s.moe_act_h2.as_ptr(), s.moe_act_scales.as_ptr(),
                        t as i32, s.tidx.as_ptr(), k as i32, mw.down.zf_experts(), s.pairs.as_ptr(), st
                    ));
                } else {
                    k!(zf_moe_down(s.act.as_ptr(), t as i32, s.tidx.as_ptr(), k as i32, mw.down.zf_experts(), s.pairs.as_ptr(), st));
                }
            }
            mark(7)?;
            let shared_mixed = MixedAct { bf16: have_bf16_mlp.bf16, nvfp4: have_bf16_mlp.nvfp4 && mw.router.qtype != ffi::ZF_Q_FP8 };
            self.linear_mixed(&mw.shared_gate_up, s.sgu.as_ptr(), 2 * is, t, shared_mixed)?;
            let sg_mixed = MixedAct { bf16: shared_mixed.bf16, nvfp4: shared_mixed.nvfp4 && mw.shared_gate_up.qtype != ffi::ZF_Q_FP8 };
            self.linear_mixed(&mw.shared_gate, s.sg.as_ptr(), 1, t, sg_mixed)?;
            let sh_nvfp4 = mw.shared_down.qtype == ffi::ZF_Q_NVFP4
                && self.fp8_blas.is_some()
                && (is & 63) == 0
                && t * (is / 2) <= s.x_fp8.bytes();
            if sh_nvfp4 {
                let y_opt = if mw.shared_down.delta.is_some() { s.shact.as_ptr() } else { ptr::null_mut() };
                k!(zf_silu_mul_nvfp4(s.sgu.as_ptr(), 2 * is as i32, s.sgu.at::<f32>(is), 2 * is as i32, t as i32, is as i32, y_opt, is as i32, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), st));
                let handle = self.fp8_blas.as_ref().unwrap().raw();
                k!(zf_nvfp4_linear_prequant(handle, s.x_fp8.as_ptr(), s.x_nvfp4_sf.as_ptr(), mw.shared_down.zf(), s.sh.as_ptr(), d as i32, t as i32, st));
            } else {
                let sh_bf16 = mw.shared_down.qtype == ffi::ZF_Q_BF16 && t >= self.cublas_bf16_min_m && t * is * 2 <= s.x_bf16.bytes();
                let sh_bf_ptr = if sh_bf16 { s.x_bf16.as_ptr::<u16>() } else { ptr::null_mut() };
                k!(zf_silu_mul(s.sgu.as_ptr(), 2 * is as i32, s.sgu.at::<f32>(is), 2 * is as i32, t as i32, is as i32, s.shact.as_ptr(), is as i32, sh_bf_ptr, st));
                if sh_bf16 {
                    self.blas.gemm_bf16_f32_nt(t, d, is, sh_bf_ptr, is, mw.shared_down.zf().data.cast(), is, s.sh.as_ptr(), d, 0.0)?;
                } else {
                    self.linear(s.shact.as_ptr(), is, &mw.shared_down, s.sh.as_ptr(), d, t)?;
                }
            }
            k!(zf_moe_combine(s.pairs.as_ptr(), s.tw.as_ptr(), t as i32, k as i32, d as i32, s.sh.as_ptr(), d as i32, s.sg.as_ptr(), 1, s.y.as_ptr(), d as i32, st));
            mark(8)?;
            if layer + 1 < a.num_layers() {
                pending_post = Some(&lw.mlp_hc);
            } else {
                self.hc_post(res, &lw.mlp_hc, ptr::null(), t)?;
                mark(9)?;
            }
        }
        self.head(res, f.logit_rows, f.rows, f.t, &self.w.head, s.logits.as_ptr())?;
        mark(10)?;
        self.stream.synchronize()?;
        let mut ms = [0.0f64; 11];
        for w in evs.windows(2) {
            ms[w[1].0 as usize] += w[0].1.elapsed_ms(&w[1].1)? as f64;
        }
        let tot: f64 = ms.iter().sum();
        static SEEN: std::sync::Mutex<Option<std::collections::HashMap<(usize, usize), usize>>> = std::sync::Mutex::new(None);
        let mut guard = SEEN.lock().unwrap();
        let map = guard.get_or_insert_with(std::collections::HashMap::new);
        let cnt = map.entry((f.b, f.t)).or_insert(0);
        *cnt += 1;
        if *cnt == 2 || *cnt == 3 {
            eprintln!(
                "[EVPROF#{cnt} b={} t={} rows={}] tot={tot:.2}ms | hc={:.2}({:.2}/{:.2}/{:.2}) gdn_lin={:.2} gdn_core={:.2} attn={:.2} moe_r={:.2} moe_exp={:.2} moe_sh={:.2} head={:.2}",
                f.b, f.t, f.rows, ms[1]+ms[5]+ms[9], ms[1], ms[5], ms[9], ms[2], ms[3], ms[4], ms[6], ms[7], ms[8], ms[10]
            );
        }
        Ok(())
    }

    /// Enqueue the full trunk for the forward `f` (embedding -> layers -> head logits). Host
    /// synchronisation happens only for `HaltMode::EarlyExit` decisions.
    fn launch_trunk(&self, f: &Fwd, num_loops: usize, halt: HaltMode) -> Result<()> {
        self.launch_trunk_inner(f, num_loops, halt, false)
    }

    fn run_loopres_layer(&self, f: &Fwd, num_loops: usize, layer: usize, round: usize) -> Result<()> {
        let a = &self.arch;
        let c = &self.w.loopres.as_ref().expect("loopres weights").cfg;
        let res = self.s.res.as_ptr::<f32>();
        let lw = &self.w.layers[layer];
        if round == 0 && a.is_ple_layer(layer) {
            self.ple_block(lw, res, f)?;
        }
        let use_preview_p1_gdn = round > 0
            && c.is_preview_p1()
            && a.linear_k_dim == 128
            && a.linear_v_dim == 128
            && (f.max_len == 1 || f.preview_p1_batched);
        let kv_mode = if round > 0 && c.is_preview_p1() {
            KvRoundMode::PreviewP1 {
                base_gdn: if use_preview_p1_gdn { self.slots.gdn_slot(layer, 0) } else { None },
                pre_gdn: if use_preview_p1_gdn { self.slots.gdn_slot(layer, 1) } else { None },
            }
        } else if round > 0 && self.cfg.flashloop.shares_base_kv() {
            KvRoundMode::Preview
        } else {
            KvRoundMode::Commit
        };
        self.layer(
            lw,
            res,
            f,
            self.slots.gdn_slot(layer, round),
            self.slots.kv_slot_round(layer, round),
            kv_mode,
            (ptr::null(), ptr::null()),
        )?;
        if round + 1 == num_loops || !c.core_start.le(&layer) || layer >= c.core_end {
            self.overrefusal(res, layer, f.t)?;
        }
        Ok(())
    }

    /// Stage 0 of LoopRes: embed + optional NCM + Prelude + optional `preview_p1` GDN snapshot +
    /// Pass 1 core superblocks + `save_prev_out` (+ Pass-2 hard depth gate when `eval_p2_hard_gate`).
    fn launch_loopres_stage0(&self, f: &Fwd, num_loops: usize, eval_p2_hard_gate: bool) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let lr_w = self.w.loopres.as_ref().expect("loopres weights");
        let lr_s = self.loopres.as_ref().expect("loopres scratch");
        let c = &lr_w.cfg;
        let t = f.t;
        let hc = a.hc_count;
        let res = s.res.as_ptr::<f32>();

        self.embed_input(f, hc, res)?;
        if f.ncm_active {
            if let Some(ncm) = &self.ncm {
                ncm.inject_latent(res, f.token_slot, f.t, hc, &self.stream, &self.blas)?;
            }
        }

        // 1. Prelude [0, core_start) runs once -> bank[0] ("pre").
        for layer in 0..c.core_start {
            self.run_loopres_layer(f, num_loops, layer, 0)?;
        }
        lr_w.store_bank(&self.stream, lr_s, 0, res, t)?;

        let num_sb = c.num_superblocks();
        let sb_len = c.superblock_layers;

        // Under `cache_policy = "preview_p1"`, snapshot Pass 1's pre-step GDN recurrent state
        // `S^(1)_{t-1}` BEFORE Pass 1 advances `S^(1)`.
        // Mission #52 P0: Read-only `PreviewP1` GDN kernels (`f.max_len == 1 || f.preview_p1_batched`)
        // never mutate the snapshot, so we only snapshot `round = 1` (cutting `R = 3` copies in half),
        // and when `f.preview_p1_batched` is active Pass 1's `zf_gdn_recurrent_rank1` writes `S_0`
        // directly to `src_ssm.prefixes`, eliminating ALL `ssm.pool` D2D copies (~100% bandwidth win).
        if c.is_preview_p1() && num_loops > 1 {
            let preview_gdn_readonly = a.linear_k_dim == 128
                && a.linear_v_dim == 128
                && (f.max_len == 1 || f.preview_p1_batched);
            let rounds_end = if preview_gdn_readonly { 2.min(num_loops) } else { num_loops };
            let copy_ssm = !f.preview_p1_batched;
            let mut copies: Vec<(*mut c_void, *const c_void, usize)> = Vec::new();
            for layer in c.core_start..c.core_end {
                if let Some(base_gdn) = self.slots.gdn_slot(layer, 0) {
                    let src_conv = &self.gdn_conv[base_gdn];
                    let src_ssm = &self.gdn_ssm[base_gdn];
                    for round in 1..rounds_end {
                        if let Some(dst_gdn) = self.slots.gdn_slot(layer, round)
                            && dst_gdn != base_gdn
                        {
                            let dst_conv = &self.gdn_conv[dst_gdn];
                            copies.push((dst_conv.pool.ptr(), src_conv.pool.ptr(), src_conv.pool.bytes()));
                            if copy_ssm {
                                let dst_ssm = &self.gdn_ssm[dst_gdn];
                                copies.push((dst_ssm.pool.ptr(), src_ssm.pool.ptr(), src_ssm.pool.bytes()));
                                if self.gdn_pingpong
                                    && let (Some(dp), Some(sp)) = (&dst_ssm.prefixes, &src_ssm.prefixes)
                                {
                                    copies.push((dp.ptr(), sp.ptr(), sp.bytes()));
                                }
                            }
                        }
                    }
                }
            }
            if !copies.is_empty() {
                unsafe { self.stream.d2d_batch(&copies)? };
            }
        }

        // 2. Pass 1 (round = 0): unmodified weights, populate bank[(1, sb)].
        for sb in 0..num_sb {
            let base = c.core_start + sb * sb_len;
            for k in 0..sb_len {
                self.run_loopres_layer(f, num_loops, base + k, 0)?;
            }
            lr_w.store_bank(&self.stream, lr_s, c.bank_slot(1, sb), res, t)?;
        }
        let is_v2_adaptive = lr_w.has_v2_adaptive();
        if is_v2_adaptive {
            // Save Pass 1 canonical output `h_out^(1)` as baseline for AdaptiveDepthGate + exit_blend.
            lr_w.save_prev_out(&self.stream, lr_s, res, t)?;
            if eval_p2_hard_gate && num_loops >= 2 {
                lr_w.eval_depth_gate(&self.stream, &self.blas, lr_s, 2, t, true)?;
            }
        }
        if lr_w.has_v22_input_mixer() {
            // Seed v2.2 LoopMemAttn ring with `[h_pre, h_p1_core]`.
            lr_w.v22_push_mem_state(&self.stream, &self.blas, lr_s, 0, lr_s.bank_ptr(0), t)?;
            lr_w.v22_push_mem_state(&self.stream, &self.blas, lr_s, 1, res, t)?;
        }
        if lr_w.has_v22_halt_gate() {
            lr_w.v22_halt_step(&self.stream, &self.blas, lr_s, 0, res, t, true)?;
        }
        Ok(())
    }

    /// Execute one LoopRes extra pass `pass_1based >= 2` (superblocks + GDHC + v2.2 InputMixer + FLM + exit_attn + exit_blend + v2.2 HaltGate).
    fn launch_loopres_pass(
        &self,
        f: &Fwd,
        num_loops: usize,
        pass_1based: usize,
        eval_cur_soft_gate: bool,
        eval_next_hard_gate: bool,
    ) -> Result<()> {
        let lr_w = self.w.loopres.as_ref().expect("loopres weights");
        let lr_s = self.loopres.as_ref().expect("loopres scratch");
        let c = &lr_w.cfg;
        let t = f.t;
        let res = self.s.res.as_ptr::<f32>();
        let num_sb = c.num_superblocks();
        let sb_len = c.superblock_layers;
        let is_v2_adaptive = lr_w.has_v2_adaptive();
        let round = pass_1based - 1;

        if is_v2_adaptive && eval_cur_soft_gate {
            lr_w.eval_depth_gate(&self.stream, &self.blas, lr_s, pass_1based, t, false)?;
        }
        for sb in 0..num_sb {
            lr_w.route(&self.stream, &self.blas, lr_s, pass_1based, sb, res, t)?;
            if sb == 0 {
                // Mission #13 (`GDHCLoopBridge`, arXiv:2612.29156): optional Decay + Rank-1 Erase
                // at loop-entry boundary (exact no-op / 0 VRAM when absent; never mutates base mHC).
                lr_w.apply_gdhc_entry(&self.stream, pass_1based, res, t)?;
                if lr_w.has_v22_input_mixer() {
                    lr_w.v22_input_mix(&self.stream, &self.blas, lr_s, pass_1based, pass_1based, res, t)?;
                }
            }
            let base = c.core_start + sb * sb_len;
            if lr_w.has_flm() && pass_1based == num_loops && sb == num_sb - 1 {
                // Mission #56 Final-Loop Mixture (`arXiv:2612.04683`): run unshifted and offset
                // final-loop branches and mix with context-dependent gate `g(h_p1_core)`.
                lr_w.flm_save_h_in(&self.stream, lr_s, res, t)?;
                for k in 0..sb_len {
                    self.run_loopres_layer(f, num_loops, base + k, round)?;
                }
                lr_w.flm_save_y_unshifted(&self.stream, lr_s, res, t)?;
                lr_w.flm_apply_offset(&self.stream, lr_s, res, t)?;
                for k in 0..sb_len {
                    self.run_loopres_layer(f, num_loops, base + k, round)?;
                }
                let h_p1 = lr_s.bank_ptr(c.bank_slot(1, num_sb - 1));
                lr_w.flm_mix_branches(&self.stream, &self.blas, lr_s, h_p1, res, t)?;
            } else {
                for k in 0..sb_len {
                    self.run_loopres_layer(f, num_loops, base + k, round)?;
                }
            }
            lr_w.store_bank(&self.stream, lr_s, c.bank_slot(pass_1based, sb), res, t)?;
        }
        if c.loopres_exit_attn {
            lr_w.route(&self.stream, &self.blas, lr_s, pass_1based, num_sb, res, t)?;
        }
        if is_v2_adaptive {
            lr_w.exit_blend(&self.stream, lr_s, pass_1based, res, t)?;
            if pass_1based < num_loops {
                lr_w.save_prev_out(&self.stream, lr_s, res, t)?;
                if eval_next_hard_gate {
                    lr_w.eval_depth_gate(&self.stream, &self.blas, lr_s, pass_1based + 1, t, true)?;
                }
            }
        }
        if lr_w.has_v22_input_mixer() && pass_1based < num_loops {
            lr_w.v22_push_mem_state(&self.stream, &self.blas, lr_s, pass_1based, res, t)?;
        }
        if lr_w.has_v22_halt_gate() {
            lr_w.v22_halt_step(&self.stream, &self.blas, lr_s, pass_1based - 1, res, t, false)?;
        }
        Ok(())
    }

    /// Coda stage of LoopRes: layers `[core_end, num_layers)` + optional steering + head logits.
    fn launch_loopres_coda(&self, f: &Fwd, num_loops: usize, skip_lm: bool) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let lr_w = self.w.loopres.as_ref().expect("loopres weights");
        let c = &lr_w.cfg;
        let t = f.t;
        let (d, hc) = (a.hidden_size, a.hc_count);
        let res = s.res.as_ptr::<f32>();

        if lr_w.has_v22_halt_gate() {
            let lr_s = self.loopres.as_ref().expect("loopres scratch");
            lr_w.v22_halt_finalize(&self.stream, lr_s, res, t)?;
        }

        // 4. Coda [core_end, num_layers) runs once -> head logits.
        for layer in c.core_end..a.num_layers() {
            self.run_loopres_layer(f, num_loops, layer, 0)?;
        }
        if let Some((sa, sb, rank, alpha)) = &self.steering {
            k!(zf_wsp_steer(res, sa.ptr(), sb.ptr(), *rank as i32, *alpha, t as i32, hc as i32, d as i32, self.stream.raw()));
        }
        if skip_lm {
            let _ = self.hc_pre(res, &self.w.head, f.t)?;
            Ok(())
        } else {
            self.head(res, f.logit_rows, f.rows, f.t, &self.w.head, s.logits.as_ptr())
        }
    }

    /// Superblock LoopRes (`R >= 2`) + `A_FULL` isolated per-pass KV & GDN execution.
    /// Static control flow -> automatically CUDA-graph-captured and 100% prefix-causal for MTP-3!
    fn launch_loopres(&self, f: &Fwd, num_loops: usize, skip_lm: bool) -> Result<()> {
        self.launch_loopres_stage0(f, num_loops, false)?;
        for pass_1based in 2..=num_loops {
            self.launch_loopres_pass(f, num_loops, pass_1based, true, false)?;
        }
        self.launch_loopres_coda(f, num_loops, skip_lm)
    }

    fn run_or_capture_loopres_stage<F>(&mut self, key: Option<(GraphKey, u8)>, body: F) -> Result<()>
    where
        F: Fn(&Self) -> Result<()>,
    {
        if let Some(k) = key
            && !self.graph_oom_disabled
        {
            if !self.loopres_stage_graphs.contains_key(&k) {
                match self.capture_or_eager("loopres_stage", &body)? {
                    GraphCaptureOutcome::Captured(g) => {
                        self.loopres_stage_graphs.insert(k, g);
                    }
                    GraphCaptureOutcome::EagerFallback => return Ok(()),
                }
            }
            self.loopres_stage_graphs[&k].launch(&self.stream)
        } else {
            body(self)
        }
    }

    /// Mission #22: LoopRes-v2 `preview_p1` hard-gated early-exit execution with per-stage CUDA graphs.
    ///
    /// Runs Stage 0 (Prelude + Pass 1 + hard `AdaptiveDepthGate(p=2)`), reads `t * 4` bytes via
    /// pre-allocated pinned staging, and breaks directly to Coda whenever every token has
    /// `dg_g < tau_loop[p]` (skipping 20 or 40 Core layers with exact 0.0 effect on future KV/GDN).
    fn launch_loopres_early_exit(
        &mut self,
        f: &Fwd,
        seqs: &[StepSeq<'_>],
        num_loops: usize,
        graph_key: Option<GraphKey>,
    ) -> Result<(usize, Vec<[usize; 3]>)> {
        let t = f.t;
        self.run_or_capture_loopres_stage(graph_key.map(|k| (k, 0u8)), |eng| {
            eng.launch_loopres_stage0(f, num_loops, true)
        })?;
        let mut per_tok_passes = vec![1usize; t];
        let mut executed_loops = 1usize;
        for pass_1based in 2..=num_loops {
            let any_continue = {
                let lr_w = self.w.loopres.as_ref().expect("loopres weights");
                let lr_s = self.loopres.as_mut().expect("loopres scratch");
                let gates = lr_w.read_depth_gate_host(&self.stream, lr_s, t)?;
                super::loopres::decide_loopres_v2_pass_skip(gates, &mut per_tok_passes, pass_1based)
            };
            if !any_continue {
                break;
            }
            executed_loops = pass_1based;
            let eval_next = pass_1based < num_loops;
            self.run_or_capture_loopres_stage(graph_key.map(|k| (k, pass_1based as u8)), |eng| {
                eng.launch_loopres_pass(f, num_loops, pass_1based, false, eval_next)
            })?;
        }
        self.run_or_capture_loopres_stage(graph_key.map(|k| (k, 0xFFu8)), |eng| {
            eng.launch_loopres_coda(f, num_loops, false)
        })?;
        let seq_lens: Vec<usize> = seqs.iter().map(|s| s.tokens.len()).collect();
        let pass_counts = super::loopres::aggregate_loopres_pass_counts(&per_tok_passes, &seq_lens);
        Ok((executed_loops, pass_counts))
    }

    fn launch_trunk_inner(&self, f: &Fwd, num_loops: usize, halt: HaltMode, skip_lm: bool) -> Result<()> {
        self.launch_trunk_with_zero_decode(f, num_loops, halt, skip_lm, None, None, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_trunk_with_zero_decode(
        &self,
        f: &Fwd,
        num_loops: usize,
        halt: HaltMode,
        skip_lm: bool,
        stop_layer: Option<usize>,
        mut spotlight: Option<&mut SpotlightCapture<'_>>,
        skip_stop_tail: bool,
    ) -> Result<()> {
        if num_loops > 1 && self.w.loopres.is_some() && stop_layer.is_none() && spotlight.is_none() {
            return self.launch_loopres(f, num_loops, skip_lm);
        }
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, hc, hcd, t) = (a.hidden_size, a.hc_count, a.hc_dim(), f.t);
        let res = s.res.as_ptr::<f32>();
        self.embed_input(f, hc, res)?;
        if f.ncm_active {
            if let Some(ncm) = &self.ncm {
                ncm.inject_latent(res, f.token_slot, f.t, hc, &self.stream, &self.blas)?;
            }
        }

        let lp = self.loop_cfg.as_ref();
        let steps = &self.schedules[num_loops - 1];
        let r = lp.map_or(1, |l| num_loops.clamp(1, l.max_loops));
        let lw = self.w.loop_w.as_ref();
        let halting = matches!(halt, HaltMode::Soft | HaltMode::EarlyExit) && lp.is_some_and(|l| l.mode == LoopMode::UpLoop) && r > 1;
        let mut skip_layer: Option<usize> = None;
        let mut pass_hist = 0usize;
        let mut pending_post: Option<(&HcWeights, *const f32)> = None;

        let last_phys_layer = a.num_layers().saturating_sub(1);
        let eff_stop = stop_layer.map_or(last_phys_layer, |sl| sl.min(last_phys_layer));
        for (si, step) in steps.iter().enumerate() {
            let LayerStep { layer, round, gate_index, cram_after } = *step;
            if layer > eff_stop {
                break;
            }
            let is_stop_layer = layer == eff_stop;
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
            let have_bf16 = if let Some((prev_hw, prev_gate)) = pending_post.take() {
                self.hc_post_then_pre(res, prev_hw, &lw_layer.attn_hc, prev_gate, t)?
            } else {
                self.hc_pre(res, &lw_layer.attn_hc, t)?
            };
            let drop_stop_tail = is_stop_layer && skip_stop_tail;
            self.layer_body(
                lw_layer,
                layer,
                res,
                f,
                gdn_cache,
                self.slots.kv_slot(layer),
                kv_round_mode,
                gates.0,
                have_bf16,
                spotlight.as_deref_mut(),
                drop_stop_tail,
            )?;
            if drop_stop_tail {
                break;
            }
            let next_is_in_bounds = steps.get(si + 1).is_some_and(|next| next.layer <= eff_stop);
            let can_fuse_next = !halt_round
                && !cram_after
                && self.w.overrefusal.is_none()
                && lpc.is_none()
                && next_is_in_bounds
                && steps.get(si + 1).is_some_and(|next| {
                    !(next.round == 0 && a.is_ple_layer(next.layer)) && !lp.is_some_and(|l| l.is_core(next.layer))
                });
            if can_fuse_next {
                pending_post = Some((&lw_layer.mlp_hc, gates.1));
            } else {
                self.hc_post(res, &lw_layer.mlp_hc, gates.1, t)?;
            }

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
        if skip_lm {
            if !skip_stop_tail {
                if eff_stop == last_phys_layer {
                    let _ = self.hc_pre(res, &self.w.head, f.t)?;
                } else {
                    self.stream_mean(res, s.mixed.as_ptr(), f.t)?;
                }
            }
            Ok(())
        } else {
            self.head(res, f.logit_rows, f.rows, f.t, &self.w.head, s.logits.as_ptr())
        }
    }

    /// Final GatedResidual head mixer over the selected rows, then the target LM head.
    fn head(&self, res: *const f32, rows: *const i32, n_rows: usize, t: usize, hw: &HcWeights, logits: *mut f32) -> Result<()> {
        self.head_with_lm(res, rows, n_rows, t, hw, &self.w.lm_head, logits)
    }

    pub(super) fn head_mixed_only(
        &self,
        res: *const f32,
        rows: *const i32,
        n_rows: usize,
        t: usize,
        hw: &HcWeights,
    ) -> Result<MixedAct> {
        let hcd = self.arch.hc_dim();
        let input = if n_rows == t {
            res
        } else {
            k!(zf_gather_rows(res, hcd as i32, rows, n_rows as i32, hcd as i32, self.s.head_in.as_ptr(), hcd as i32, self.stream.raw()));
            self.s.head_in.as_ptr()
        };
        self.hc_pre(input, hw, n_rows)
    }

    /// Mission #35: Quantize `self.s.mixed` (`[rows, lm_head.k]`) to FP8 and run raw cuBLASLt FP8
    /// GEMM without `scale_outer_f32_vec4_kernel`, leaving row scales in `self.s.x_fp8_scales` for
    /// fused consumption by `zf_topk_tiled_scaled`.
    pub(super) fn lm_head_fp8_raw_from_mixed(
        &self,
        lm_head: &DeviceLinear,
        logits: *mut f32,
        rows: usize,
    ) -> Result<()> {
        let fb = self.fp8_blas.as_ref().context("lm_head_fp8_raw_from_mixed requires fp8_blas")?;
        ensure!(
            rows * 4 <= self.s.x_fp8_scales.bytes() && rows * lm_head.k <= self.s.x_fp8.bytes(),
            "lm_head_fp8_raw_from_mixed rows={rows} k={} exceeds FP8 scratch",
            lm_head.k
        );
        let st = self.stream.raw();
        k!(zf_fp8_quantize_f32(
            self.s.mixed.as_ptr(),
            lm_head.k as i32,
            rows as i32,
            lm_head.k as i32,
            self.s.x_fp8.as_ptr(),
            self.s.x_fp8_scales.as_ptr(),
            st
        ));
        k!(zf_fp8_linear_prequant_raw(
            fb.raw(),
            self.s.x_fp8.as_ptr(),
            lm_head.zf(),
            logits,
            lm_head.n as i32,
            rows as i32,
            st
        ));
        Ok(())
    }

    fn head_with_lm(&self, res: *const f32, rows: *const i32, n_rows: usize, t: usize, hw: &HcWeights, lm_head: &DeviceLinear, logits: *mut f32) -> Result<()> {
        let a = &self.arch;
        let s = &self.s;
        let have_bf16 = self.head_mixed_only(res, rows, n_rows, t, hw)?;
        if self.ncm.is_some() && std::ptr::eq(lm_head, &self.w.lm_head) {
            unsafe { self.stream.d2d(s.last_hidden.ptr(), s.mixed.ptr(), n_rows * a.hidden_size * 4)? };
        }
        if n_rows == 1 && lm_head.qtype == ffi::ZF_Q_NVFP4 && lm_head.k == 2048 && lm_head.delta.is_none() {
            k!(zf_nvfp4_gemv_f32_m1(s.mixed.as_ptr(), lm_head.zf(), logits, self.stream.raw()));
            return Ok(());
        }
        self.linear_mixed(lm_head, logits, lm_head.n, n_rows, have_bf16)
    }
    // ------------------------------------------------------------------------------------
    // Public forward API
    // ------------------------------------------------------------------------------------

    /// Returns true iff all per-layer prefix buffers required by batched read-only `PreviewP1`
    /// Conv1d/GDN/SealKV kernels are allocated (`dk == dv == 128`, `spec_prefixes == true`).
    #[inline]
    pub(super) fn preview_p1_batched_ready(&self) -> bool {
        self.cfg.spec_prefixes
            && self.arch.linear_k_dim == 128
            && self.arch.linear_v_dim == 128
            && self.gdn_ssm.first().is_some_and(|r| r.rank1.is_some() && r.prefixes.is_some())
            && self.gdn_conv.first().is_some_and(|r| r.prefixes.is_some())
            && (!self.cfg.kv_dtype.is_sealkv() || self.sealkv_tail.first().is_some_and(|r| r.prefixes.is_some()))
    }

    /// Determine whether multi-token speculative verification is mathematically prefix-causal.
    /// Mission #52 P0: `LoopRes-v2 preview_p1` is prefix-causal whenever `preview_p1_batched_ready()`
    /// holds (exact read-only Pass `r >= 2` Conv1d + GDN + QSA kernels). CRAM, latent workspace,
    /// `Omega_t` halt gate, and `a_full` early-exit remain serial.
    pub(super) fn is_prefix_causal(&self, num_loops: usize, halt: HaltMode) -> bool {
        let lr_policy = if num_loops > 1 {
            let (has_lr, is_p1, ee_active) = match self.w.loopres.as_ref() {
                Some(lr_w) => (
                    true,
                    lr_w.cfg.is_preview_p1(),
                    lr_w.cfg.early_exit_active(lr_w.has_v2_adaptive(), self.cfg.loopres_early_exit, num_loops),
                ),
                None => (false, false, false),
            };
            let p1_ready = !is_p1 || self.preview_p1_batched_ready();
            p1_ready
                && super::loopres::loopres_spec_verify_policy(
                    num_loops,
                    has_lr,
                    is_p1,
                    ee_active,
                    self.cfg.lite_halt_probe.is_some() && matches!(halt, HaltMode::EarlyExit),
                    self.cfg.spec_prefixes,
                )
                .batched_spec_causal
        } else {
            true
        };
        self.cfg.spec_snapshots
            && lr_policy
            && !self.schedules[num_loops - 1].iter().any(|s| s.cram_after)
            && !(num_loops > 1 && self.workspace.is_some())
            && !(num_loops > 1 && matches!(halt, HaltMode::Soft | HaltMode::EarlyExit)
                && self.loop_cfg.as_ref().is_some_and(|l| l.mode == LoopMode::UpLoop))
    }

    pub(super) fn exact_spec_prefixes(&self, num_loops: usize, halt: HaltMode) -> bool {
        self.cfg.spec_prefixes && self.is_prefix_causal(num_loops, halt)
    }
    /// Run one forward over `seqs`; logits rows stay on the device for [`Engine::process`].
    pub fn forward_seqs(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> {
        self.forward_seqs_impl(seqs, None, None, None, opts)
    }

    /// Run one forward with optional per-sequence 3D M-RoPE positions and BF16 multimodal
    /// embedding overrides (images, video, audio).
    pub fn forward_seqs_mm(
        &mut self,
        seqs: &[StepSeq<'_>],
        mm: &[Option<super::mm::StepMm<'_>>],
        opts: &StepOptions,
    ) -> Result<ForwardOut> {
        ensure!(seqs.len() == mm.len(), "mm slice length mismatch");
        if mm.iter().all(|m| m.is_none()) {
            return self.forward_seqs_impl(seqs, None, None, None, opts);
        }
        self.forward_seqs_impl(seqs, None, None, Some(mm), opts)
    }

    /// Run one forward where selected single-token sequences inject continuous expected embeddings
    /// `sum_j w_j * E[id_j]` instead of discrete token lookups (Stage 1 Soft-Thinking).
    pub fn forward_seqs_soft(
        &mut self,
        seqs: &[StepSeq<'_>],
        soft: &[Option<&[(u32, f32)]>],
        opts: &StepOptions,
    ) -> Result<ForwardOut> {
        ensure!(seqs.len() == soft.len(), "soft embed length mismatch");
        if soft.iter().all(|s| s.is_none()) {
            return self.forward_seqs_impl(seqs, None, None, None, opts);
        }
        self.forward_seqs_impl(seqs, Some(soft), None, None, opts)
    }

    /// Run one forward with optional Stage-1 soft embeddings and Stage-2 NCM latent projector
    /// injection on selected 1-token decode rows (`ncm_inject[i] == true`).
    pub fn forward_seqs_soft_ncm(
        &mut self,
        seqs: &[StepSeq<'_>],
        soft: &[Option<&[(u32, f32)]>],
        ncm_inject: &[bool],
        opts: &StepOptions,
    ) -> Result<ForwardOut> {
        ensure!(seqs.len() == soft.len(), "soft embed length mismatch");
        ensure!(seqs.len() == ncm_inject.len(), "ncm_inject length mismatch");
        let soft_arg = (!soft.iter().all(|s| s.is_none())).then_some(soft);
        let ncm_arg = (self.ncm.is_some() && ncm_inject.iter().any(|&b| b)).then_some(ncm_inject);
        self.forward_seqs_impl(seqs, soft_arg, ncm_arg, None, opts)
    }

    fn stage_mm_inputs(
        &mut self,
        f: &mut Fwd,
        seq_meta: impl Iterator<Item = (usize, usize, usize)>,
        mm_slices: &[Option<super::mm::StepMm<'_>>],
    ) -> Result<()> {
        if self.mm_bufs.pending {
            if let Some(ev) = &self.mm_bufs.upload_done {
                ev.synchronize()?;
            }
            self.mm_bufs.pending = false;
        }
        let d = self.arch.hidden_size;
        let n_mm: usize = mm_slices.iter().flatten().map(|m| m.local_rows.len()).sum();
        self.mm_bufs.ensure(f.t, n_mm, d)?;
        let pos_h = self.mm_bufs.pos_3d.as_mut().unwrap().0.as_mut_slice();
        let mut ti = 0usize;
        let mut mi = 0usize;
        for ((slot, start_pos, tok_len), maybe_mm) in seq_meta.zip(mm_slices.iter()) {
            let seq_base_t = ti;
            if let Some(m) = maybe_mm {
                ensure!(m.pos_3d.len() == tok_len, "mm pos_3d len {} != tokens len {}", m.pos_3d.len(), tok_len);
                ensure!(m.embeds_bf16.len() == m.local_rows.len() * d, "mm embeds_bf16 len mismatch");
                for p3 in m.pos_3d {
                    pos_h[ti * 3] = p3[0];
                    pos_h[ti * 3 + 1] = p3[1];
                    pos_h[ti * 3 + 2] = p3[2];
                    ti += 1;
                }
                if !m.local_rows.is_empty() {
                    let rows_h = self.mm_bufs.mm_rows.as_mut().unwrap().0.as_mut_slice();
                    let emb_h = self.mm_bufs.mm_embeds.as_mut().unwrap().0.as_mut_slice();
                    for &lr in m.local_rows {
                        ensure!(lr >= 0 && (lr as usize) < tok_len, "mm local_row {lr} out of range");
                        rows_h[mi] = (seq_base_t + lr as usize) as i32;
                        mi += 1;
                    }
                    let dst_off = (mi - m.local_rows.len()) * d;
                    emb_h[dst_off..dst_off + m.embeds_bf16.len()].copy_from_slice(m.embeds_bf16);
                }
            } else {
                let delta = self.slot_rope_delta[slot];
                for j in 0..tok_len {
                    let p = ((start_pos + j) as i32).saturating_add(delta).max(0);
                    pos_h[ti * 3] = p;
                    pos_h[ti * 3 + 1] = p;
                    pos_h[ti * 3 + 2] = p;
                    ti += 1;
                }
            }
        }
        let pos_buf = self.mm_bufs.pos_3d.as_ref().unwrap();
        unsafe { self.stream.h2d(pos_buf.1.ptr(), pos_buf.0.as_ptr().cast(), f.t * 3 * 4)? };
        f.pos_3d = pos_buf.1.as_ptr();
        if n_mm > 0 {
            let rows_buf = self.mm_bufs.mm_rows.as_ref().unwrap();
            let emb_buf = self.mm_bufs.mm_embeds.as_ref().unwrap();
            unsafe {
                self.stream.h2d(rows_buf.1.ptr(), rows_buf.0.as_ptr().cast(), n_mm * 4)?;
                self.stream.h2d(emb_buf.1.ptr(), emb_buf.0.as_ptr().cast(), n_mm * d * 2)?;
            }
            f.mm_rows = rows_buf.1.as_ptr();
            f.mm_embeds = emb_buf.1.as_ptr();
            f.n_mm = n_mm;
        }
        if let Some(ev) = &self.mm_bufs.upload_done {
            ev.record(&self.stream)?;
            self.mm_bufs.pending = true;
        }
        Ok(())
    }

    fn forward_seqs_impl(
        &mut self,
        seqs: &[StepSeq<'_>],
        soft: Option<&[Option<&[(u32, f32)]>]>,
        ncm_inject: Option<&[bool]>,
        mm: Option<&[Option<super::mm::StepMm<'_>>]>,
        opts: &StepOptions,
    ) -> Result<ForwardOut> {
        self.prefix_lens.fill(0);
        let mut f = self.fill_meta(false, seqs.iter().map(|s| (s.slot, s.tokens, s.start_pos, s.all_logits, None)))?;
        if let Some(mm_slices) = mm {
            self.stage_mm_inputs(&mut f, seqs.iter().map(|s| (s.slot, s.start_pos, s.tokens.len())), mm_slices)?;
        }
        if let Some(soft_slices) = soft {
            if self.soft_pending {
                self.soft_upload_done.synchronize()?;
                self.soft_pending = false;
            }
            let k = MAX_SOFT_K;
            let ids_h = self.soft_ids.0.as_mut_slice();
            let ws_h = self.soft_weights.0.as_mut_slice();
            let mut ti = 0usize;
            for (seq, maybe_pairs) in seqs.iter().zip(soft_slices.iter()) {
                for &tok in seq.tokens {
                    let base = ti * k;
                    if let Some(pairs) = *maybe_pairs {
                        ensure!(seq.tokens.len() == 1, "soft embeddings require 1-token decode rows");
                        ensure!(!pairs.is_empty() && pairs.len() <= k, "soft pairs len {} out of 1..={k}", pairs.len());
                        for j in 0..k {
                            if let Some(&(id, w)) = pairs.get(j) {
                                ensure!((id as usize) < self.arch.vocab_size, "soft token id {id} out of range");
                                ensure!(w.is_finite() && w >= 0.0, "soft weight must be finite non-negative");
                                ids_h[base + j] = id as i32;
                                ws_h[base + j] = w;
                            } else {
                                ids_h[base + j] = 0;
                                ws_h[base + j] = 0.0;
                            }
                        }
                    } else {
                        ids_h[base] = tok as i32;
                        ws_h[base] = 1.0;
                        for j in 1..k {
                            ids_h[base + j] = 0;
                            ws_h[base + j] = 0.0;
                        }
                    }
                    ti += 1;
                }
            }
            let n_elem = f.t * k;
            unsafe {
                self.stream.h2d_batch(&[
                    (self.soft_ids.1.ptr(), self.soft_ids.0.as_ptr().cast(), n_elem * 4),
                    (self.soft_weights.1.ptr(), self.soft_weights.0.as_ptr().cast(), n_elem * 4),
                ])?;
            }
            self.soft_upload_done.record(&self.stream)?;
            self.soft_pending = true;
            f.soft_k = k;
        }
        if let Some(inject_flags) = ncm_inject
            && let Some(ncm) = &mut self.ncm
        {
            let mut scales = Vec::with_capacity(f.t);
            for (seq, &inj) in seqs.iter().zip(inject_flags.iter()) {
                if inj && f.soft_k > 0 {
                    ensure!(seq.tokens.len() == 1, "Soft-Thinking + NCM latent injection requires 1-token decode rows");
                }
                let s_val = if inj { 1.0f32 } else { 0.0f32 };
                for _ in seq.tokens {
                    scales.push(s_val);
                }
            }
            ncm.stage_row_scale(&scales, &self.stream)?;
            f.ncm_active = true;
        }
        self.upload_ple(seqs, f.t)?;
        let max_loops = self.loop_cfg.as_ref().map_or(1, |l| l.max_loops);
        let num_loops = opts.num_loops.clamp(1, max_loops);
        let all_chat_slots = seqs.iter().all(|s| s.slot < self.cfg.max_seqs);
        let is_preview_p1 = num_loops > 1
            && self.w.loopres.as_ref().is_some_and(|lr| lr.cfg.is_preview_p1());
        f.preview_p1_batched = is_preview_p1
            && all_chat_slots
            && f.max_len > 1
            && f.max_len <= self.cfg.spec_draft + 1
            && f.max_len <= self.gdn_rank1_cap + 1
            && self.preview_p1_batched_ready();
        f.save_spec_prefixes = all_chat_slots
            && f.max_len > 1
            && f.max_len <= self.cfg.spec_draft + 1
            && (!is_preview_p1 || f.preview_p1_batched)
            && f.rows == f.t
            && self.exact_spec_prefixes(num_loops, opts.halt_mode);
        let workspace = self.workspace.is_some() && num_loops > 1;
        f.gdn_replay_ssm = f.save_spec_prefixes
            && self.gdn_replay_ssm_active()
            && !workspace
            && num_loops == 1
            && f.b <= 4
            && f.max_len <= 8
            && self.slots.n_linear == self.gdn_ssm.len();
        if self.gdn_ring_cap > 0 {
            let mut slots_lens = [(0usize, 0usize); 64];
            if seqs.len() <= slots_lens.len() {
                for (i, s) in seqs.iter().enumerate() {
                    slots_lens[i] = (s.slot, s.tokens.len());
                }
                self.prepare_gdn_replay_for_step(&slots_lens[..seqs.len()], f.gdn_replay_ssm)?;
            } else {
                let v: Vec<(usize, usize)> = seqs.iter().map(|s| (s.slot, s.tokens.len())).collect();
                self.prepare_gdn_replay_for_step(&v, f.gdn_replay_ssm)?;
            }
        }
        for seq in seqs {
            let slot = seq.slot;
            if slot < self.cfg.max_seqs {
                if !self.trunk_undo[slot].snapshot {
                    self.trunk_undo[slot].clear();
                }
                if f.save_spec_prefixes || self.trunk_undo[slot].snapshot {
                    self.capture_cache_undo(slot, seq.start_pos, seq.tokens.len(), false)?;
                }
            }
        }
        // Decode, LoopMax and speculative verification (up to gamma=16, t=17) have bounded graph shapes.
        // Long prefill stays eager rather than retaining a graph for every prompt length.
        let prof = std::env::var("ZINFER_PROFILE").map_or(false, |v| v == "1");
        let graphable = Self::forward_graphable(
            prof,
            workspace,
            self.cfg.cuda_graphs,
            self.expert_stage.is_some(),
            f.b,
            f.t,
            f.max_len,
            f.save_spec_prefixes,
            opts.halt_mode == HaltMode::EarlyExit,
            !f.pos_3d.is_null(),
            f.n_mm,
        );
        let loopres_early_exit = !prof
            && !workspace
            && self.loopres.is_some()
            && self.w.loopres.as_ref().is_some_and(|lr_w| {
                lr_w.cfg.early_exit_active(lr_w.has_v2_adaptive(), self.cfg.loopres_early_exit, num_loops)
            });
        let use_qsa_mt_attn = Self::qsa_mt_attn_allowed(
            self.qsa_mt_attn_mode,
            f.b,
            f.t,
            f.use_select,
            0,
            f.max_pos.saturating_add(1),
        );
        let (executed_loops, pass_counts) = if workspace {
            (num_loops, self.launch_workspace(&f, seqs, num_loops, opts)?)
        } else if prof && f.save_spec_prefixes && f.t <= 64 {
            self.launch_trunk_profiled(&f)?;
            (num_loops, seqs.iter().map(|s| fixed_pass_counts(s.tokens.len(), num_loops)).collect())
        } else if loopres_early_exit {
            let key = graphable.then_some(GraphKey {
                b: f.b, t: f.t, rows: f.rows, multi_tok: f.max_len > 1, num_loops, halt_soft: opts.halt_mode == HaltMode::Soft,
                use_select: f.use_select, use_qsa_mt_attn, save_spec_prefixes: f.save_spec_prefixes,
                preview_p1_batched: f.preview_p1_batched,
                gdn_replay_ssm: f.gdn_replay_ssm, soft_k: f.soft_k,
                ncm_active: f.ncm_active,
            });
            self.launch_loopres_early_exit(&f, seqs, num_loops, key)?
        } else if graphable && !self.graph_oom_disabled {
            let key = GraphKey {
                b: f.b, t: f.t, rows: f.rows, multi_tok: f.max_len > 1, num_loops, halt_soft: opts.halt_mode == HaltMode::Soft,
                use_select: f.use_select, use_qsa_mt_attn, save_spec_prefixes: f.save_spec_prefixes,
                preview_p1_batched: f.preview_p1_batched,
                gdn_replay_ssm: f.gdn_replay_ssm, soft_k: f.soft_k,
                ncm_active: f.ncm_active,
            };
            if !self.graphs.contains_key(&key) {
                match self.capture_or_eager("forward_seqs", |eng| eng.launch_trunk(&f, num_loops, opts.halt_mode))? {
                    GraphCaptureOutcome::Captured(g) => {
                        self.graphs.insert(key, g);
                        self.graphs[&key].launch(&self.stream)?;
                    }
                    GraphCaptureOutcome::EagerFallback => {}
                }
            } else {
                self.graphs[&key].launch(&self.stream)?;
            }
            (num_loops, seqs.iter().map(|s| fixed_pass_counts(s.tokens.len(), num_loops)).collect())
        } else {
            self.launch_trunk(&f, num_loops, opts.halt_mode)?;
            (num_loops, seqs.iter().map(|s| fixed_pass_counts(s.tokens.len(), num_loops)).collect())
        };
        if f.save_spec_prefixes {
            // UpLoop / LoopRes round caches are indexed contiguously by active round. Under
            // `LoopRes-v2 preview_p1`, Pass `r >= 2` is strictly read-only so only Pass 1's base
            // layers (`n_linear` GDN + `n_full` QSA) require prefix restoration.
            self.prefix_gdn_layers = if is_preview_p1 {
                self.slots.n_linear
            } else {
                self.slots.n_linear + (executed_loops - 1) * self.slots.n_core_linear
            };
            self.prefix_kv_layers = self.slots.n_full
                + if !is_preview_p1 && self.slots.a_full_kv() { (executed_loops - 1) * self.slots.n_core_full } else { 0 };
            if f.gdn_replay_ssm {
                let mut slots_lens = [(0usize, 0usize); 4];
                for (i, s) in seqs.iter().enumerate() {
                    self.prefix_lens[s.slot] = s.tokens.len();
                    slots_lens[i] = (s.slot, s.tokens.len());
                }
                self.record_gdn_replay_verify_slots(&slots_lens[..seqs.len()])?;
            } else {
                let flip_pp = self.gdn_pingpong && self.prefix_gdn_layers == self.gdn_ssm.len();
                if flip_pp {
                    self.sync_gdn_buf_sel_host()?;
                }
                for s in seqs {
                    self.prefix_lens[s.slot] = s.tokens.len();
                    if flip_pp {
                        self.gdn_buf_sel_host.as_mut_slice()[s.slot] ^= 1;
                        self.gdn_buf_sel_dirty = true;
                    }
                }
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
        self.mtp_extend_seqs_impl(seqs, None)
    }

    /// Multimodal MTP prefill extension: supplies 3D M-RoPE coordinates and vision/audio embeddings
    /// for `next_tokens` during prompt prefill while leaving post-prompt decode on the CUDA-graphed path.
    pub fn mtp_extend_mm_seqs(&mut self, seqs: &[MtpSeq<'_>], mm: &[Option<super::mm::StepMm<'_>>]) -> Result<()> {
        ensure!(seqs.len() == mm.len(), "mtp_extend_mm_seqs length mismatch");
        let mm_arg = (!mm.iter().all(|m| m.is_none())).then_some(mm);
        self.mtp_extend_seqs_impl(seqs, mm_arg)
    }

    fn mtp_extend_seqs_impl(&mut self, seqs: &[MtpSeq<'_>], mm: Option<&[Option<super::mm::StepMm<'_>>]>) -> Result<()> {
        ensure!(self.w.mtp.is_some(), "bundle has no MTP head");
        for s in seqs {
            ensure!(s.token_row0 + s.next_tokens.len() <= self.last_main_t, "MTP rows exceed the last main forward");
            self.rollback_cache_undo(s.slot, 0, true)?;
        }
        let mut f = self
            .fill_meta(true, seqs.iter().map(|s| (s.slot, s.next_tokens, s.start_pos, false, Some(s.token_row0))))
            .with_context(|| format!("mtp_extend_seqs(c={}, t={})", seqs.len(), seqs.iter().map(|s| s.next_tokens.len()).sum::<usize>()))?;
        if let Some(mm_slices) = mm {
            self.stage_mm_inputs(&mut f, seqs.iter().map(|s| (s.slot, s.start_pos, s.next_tokens.len())), mm_slices)?;
        }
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

    /// Zero-sync device-chained greedy MTP drafting for `c` streams after `mtp_extend_seqs`.
    /// `step1_positions[s]` is the position of the first autoregressive `mtp_step` (`last_pos + 1`).
    /// Also rolls back speculative MTP cache writes before returning `[c][draft_k]` token IDs.
    pub fn mtp_draft_greedy_batch(&mut self, slots: &[usize], step1_positions: &[usize], draft_k: usize) -> Result<Vec<Vec<u32>>> {
        ensure!(self.w.mtp.is_some(), "bundle has no MTP head");
        let c = slots.len();
        ensure!(c > 0 && c == step1_positions.len(), "mtp_draft_greedy_batch length mismatch");
        ensure!(self.mtp_rows_out.len() == c && self.n_draft_rows == c, "mtp_draft_greedy_batch requires preceding mtp_extend");
        let draft_k = draft_k.max(1);
        let v = self.w.draft_vocab;
        let max_p0 = step1_positions.iter().copied().max().unwrap_or(0);
        let max_p1 = max_p0 + draft_k.saturating_sub(1);
        let use_sel = |p: usize| -> bool {
            let blk_end = p / ZF_KV_BLOCK + 1;
            let min_pos = if blk_end > self.mtp_window_blocks { (blk_end - self.mtp_window_blocks) * ZF_KV_BLOCK } else { 0 };
            let visible = (p + 1) / self.arch.indexer_compress_ratio - min_pos / self.arch.indexer_compress_ratio;
            visible > self.arch.qsa_top_pools()
        };
        if draft_k > 1 && (use_sel(max_p0) != use_sel(max_p1) || max_p1 / ZF_KV_BLOCK >= self.max_blocks) {
            // Rare boundary crossing where QSA selection toggles mid-draft: fall back to host-stepped path.
            let row_reqs: Vec<RowRequest<'_>> = (0..c)
                .map(|r| RowRequest { row: r, penalties: &[], mask: None, fetch: Fetch::Argmax })
                .collect();
            let d0 = self.process(LogitsSource::Draft, &row_reqs)?;
            let mut out: Vec<Vec<u32>> = vec![Vec::with_capacity(draft_k); c];
            let mut cur = vec![0u32; c];
            for s in 0..c {
                let t = match d0[s] { RowResult::Token(x) => x, _ => bail!("draft argmax failed") };
                cur[s] = t;
                out[s].push(t);
            }
            for j in 1..draft_k {
                let pos: Vec<usize> = step1_positions.iter().map(|&p| p + j - 1).collect();
                self.mtp_step_seqs(slots, &cur, &pos)?;
                let dj = self.process(LogitsSource::Draft, &row_reqs)?;
                for s in 0..c {
                    let t = match dj[s] { RowResult::Token(x) => x, _ => bail!("draft step argmax failed") };
                    cur[s] = t;
                    out[s].push(t);
                }
            }
            for &slot in slots {
                self.rollback_cache_undo(slot, 0, true)?;
            }
            return Ok(out);
        }

        self.post.ensure(c * (draft_k + 1), 0, 0, false)?;
        let st = self.stream.raw();
        let logits = self.s.draft_logits.as_ptr::<f32>();
        let prefix_cap = self.w.draft_prefix_cap as i32;
        let tail_start = self.w.draft_tail_start as i32;
        let raw_ptr = self.post.out_ids.as_ref().unwrap().1.as_ptr::<i32>();
        let out_base = self.post.out_ids.as_ref().unwrap().1.at::<i32>(c);

        // Step j = 0: argmax + remap from mtp_extend_seqs logits.
        k!(zf_argmax(logits, v as i32, c as i32, v as i32, raw_ptr, ptr::null_mut(), st));
        k!(zf_remap_draft_ids(raw_ptr, out_base, c as i32, prefix_cap, tail_start, st));

        if draft_k > 1 {
            // Prepare mtp_meta once on host for j = 1 (tokens overwritten on GPU before launch).
            let rows = std::mem::take(&mut self.mtp_rows_out);
            let zeros = vec![0u32; c];
            let res_meta = self.fill_meta(true, slots.iter().zip(&zeros).zip(step1_positions).zip(&rows).map(|(((&s, t), &p), &r)| {
                (s, std::slice::from_ref(t), p, false, Some(r))
            }));
            self.mtp_rows_out = rows;
            let f = res_meta?;
            let meta_dev = self.mtp_meta.dev.as_ptr::<i32>();
            let seal = self.cfg.kv_dtype.is_sealkv();
            for j in 1..draft_k {
                if seal || j == 1 {
                    for (&slot, &p1) in slots.iter().zip(step1_positions) {
                        self.capture_cache_undo(slot, p1 + j - 1, 1, true)?;
                    }
                }
                let prev_toks = unsafe { out_base.add((j - 1) * c) };
                let cur_out = unsafe { out_base.add(j * c) };
                if j == 1 {
                    k!(zf_mtp_set_tokens(meta_dev, prev_toks, c as i32, st));
                } else {
                    k!(zf_mtp_advance_meta(meta_dev, prev_toks, c as i32, self.mtp_window_blocks as i32, st));
                }
                self.mtp_forward(&f, false)?;
                k!(zf_argmax(logits, v as i32, c as i32, v as i32, raw_ptr, ptr::null_mut(), st));
                k!(zf_remap_draft_ids(raw_ptr, cur_out, c as i32, prefix_cap, tail_start, st));
            }
            self.mtp_rows_out.clear();
            self.mtp_rows_out.extend(0..c);
            self.n_draft_rows = c;
        }

        let oid = self.post.out_ids.as_mut().unwrap();
        unsafe {
            self.stream.d2h(oid.0.as_ptr().cast(), oid.1.at::<i32>(c).cast(), draft_k * c * 4)?;
        }
        for &slot in slots {
            self.rollback_cache_undo(slot, 0, true)?;
        }
        self.stream.synchronize()?;
        self.meta.pending = false;
        self.mtp_meta.pending = false;
        self.s.ple_pending = false;
        self.block_tables_pending = false;
        self.gdn_buf_sel_pending = false;
        self.restore_meta_pending = false;
        self.undo_spans_pending.fill(false);
        let host = self.post.out_ids.as_ref().unwrap().0.as_slice();
        let mut out = vec![Vec::with_capacity(draft_k); c];
        for j in 0..draft_k {
            for s in 0..c {
                out[s].push(host[j * c + s] as u32);
            }
        }
        Ok(out)
    }

    /// Zero-sync device-chained stochastic MTP drafting for `c` streams after `mtp_extend_seqs`.
    /// Samples draft tokens on GPU via `zf_topk` + `zf_sample_topk` + `zf_remap_draft_ids` with
    /// ONE single host sync across all `draft_k` steps, returning `(token_id, sparse_draft_probs)`
    /// for lossless Leviathan/Chen stochastic rejection sampling.
    pub fn mtp_draft_sampled_batch(
        &mut self,
        slots: &[usize],
        step1_positions: &[usize],
        draft_k: usize,
        params: &[DraftSampleParams],
        uniforms: &[f32],
    ) -> Result<Vec<Vec<(u32, Vec<(u32, f32)>)>>> {
        ensure!(self.w.mtp.is_some(), "bundle has no MTP head");
        let c = slots.len();
        let draft_k = draft_k.max(1);
        ensure!(c > 0 && c == step1_positions.len() && c == params.len(), "mtp_draft_sampled_batch length mismatch");
        ensure!(uniforms.len() >= draft_k * c, "mtp_draft_sampled_batch uniforms too short");
        ensure!(self.mtp_rows_out.len() == c && self.n_draft_rows == c, "mtp_draft_sampled_batch requires preceding mtp_extend");
        let v = self.w.draft_vocab;
        let k = params.iter().map(|p| p.top_k).max().unwrap_or(1).clamp(1, MAX_DRAFT_TOPK);
        let max_p0 = step1_positions.iter().copied().max().unwrap_or(0);
        let max_p1 = max_p0 + draft_k.saturating_sub(1);
        let use_sel = |p: usize| -> bool {
            let blk_end = p / ZF_KV_BLOCK + 1;
            let min_pos = if blk_end > self.mtp_window_blocks { (blk_end - self.mtp_window_blocks) * ZF_KV_BLOCK } else { 0 };
            let visible = (p + 1) / self.arch.indexer_compress_ratio - min_pos / self.arch.indexer_compress_ratio;
            visible > self.arch.qsa_top_pools()
        };
        if draft_k > 1 && (use_sel(max_p0) != use_sel(max_p1) || max_p1 / ZF_KV_BLOCK >= self.max_blocks) {
            // Rare QSA selection boundary crossing mid-draft: host-stepped top-k sampling fallback.
            let row_reqs: Vec<RowRequest<'_>> = (0..c)
                .map(|r| RowRequest { row: r, penalties: &[], mask: None, fetch: Fetch::TopK(k) })
                .collect();
            let d0 = self.process(LogitsSource::Draft, &row_reqs)?;
            let mut out: Vec<Vec<(u32, Vec<(u32, f32)>)>> = vec![Vec::with_capacity(draft_k); c];
            let mut cur = vec![0u32; c];
            for s in 0..c {
                let p = params[s];
                let mut probs = Vec::new();
                let tok = match &d0[s] {
                    RowResult::Candidates(ids, vals) if !ids.is_empty() => {
                        topk_candidates_to_probs(ids, vals, p.temperature, p.top_p, p.min_p, p.top_k, &mut probs);
                        sample_from_probs_with_u(&probs, uniforms[s])
                    }
                    RowResult::Token(t) => { probs.push((*t, 1.0)); *t }
                    _ => bail!("draft stochastic topk failed"),
                };
                cur[s] = tok;
                out[s].push((tok, probs));
            }
            for j in 1..draft_k {
                let pos: Vec<usize> = step1_positions.iter().map(|&p| p + j - 1).collect();
                self.mtp_step_seqs(slots, &cur, &pos)?;
                let dj = self.process(LogitsSource::Draft, &row_reqs)?;
                for s in 0..c {
                    let p = params[s];
                    let mut probs = Vec::new();
                    let tok = match &dj[s] {
                        RowResult::Candidates(ids, vals) if !ids.is_empty() => {
                            topk_candidates_to_probs(ids, vals, p.temperature, p.top_p, p.min_p, p.top_k, &mut probs);
                            sample_from_probs_with_u(&probs, uniforms[j * c + s])
                        }
                        RowResult::Token(t) => { probs.push((*t, 1.0)); *t }
                        _ => bail!("draft step stochastic topk failed"),
                    };
                    cur[s] = tok;
                    out[s].push((tok, probs));
                }
            }
            for &slot in slots {
                self.rollback_cache_undo(slot, 0, true)?;
            }
            return Ok(out);
        }

        // `PostBufs::ensure(c * (draft_k + 1))` guarantees capacity for:
        //   out_ids:  [raw_tok: c][remapped_toks: draft_k * c][topk_ids: draft_k * c * k]
        //   out_vals: [topk_vals: draft_k * c * k]
        //   params_f: [temp: c][top_p: c][min_p: c][uniforms: draft_k * c]
        //   params_i: [top_k: c]
        self.post.ensure(c * (draft_k + 1), 0, 0, false)?;
        let st = self.stream.raw();
        {
            let pf = self.post.params_f.as_mut().unwrap();
            let pi = self.post.params_i.as_mut().unwrap();
            let hf = pf.0.as_mut_slice();
            let hi = pi.0.as_mut_slice();
            for s in 0..c {
                let p = params[s];
                hf[s] = p.temperature;
                hf[c + s] = p.top_p;
                hf[2 * c + s] = p.min_p;
                hi[s] = p.top_k.min(k) as i32;
            }
            hf[3 * c..3 * c + draft_k * c].copy_from_slice(&uniforms[..draft_k * c]);
            unsafe {
                self.stream.h2d_batch(&[
                    (pf.1.ptr(), pf.0.as_ptr().cast(), (3 + draft_k) * c * 4),
                    (pi.1.ptr(), pi.0.as_ptr().cast(), c * 4),
                ])?;
            }
        }

        let mtp_lm = self.select_mtp_lm_head(c);
        let use_nvfp4_fused_lm_topk = draft_k > 1
            && self.fused_lm_topk_enabled
            && matches!(mtp_lm.qtype, ffi::ZF_Q_NVFP4 | ffi::ZF_Q_FP8)
            && Self::fused_lm_head_tile_topk_allowed(mtp_lm.qtype, c, k)
            && mtp_lm.k == 2048
            && mtp_lm.n == v
            && mtp_lm.delta.is_none();
        let n_tile_logits = Self::mtp_logits_lm_n_tile(v);
        let n_tiles_logits = v.div_ceil(n_tile_logits);
        let n_tile_fused = Self::mtp_fused_lm_n_tile(v);
        let n_tiles_fused = v.div_ceil(n_tile_fused);
        let use_tiled_topk = c <= 16 && v >= 32768 && k <= 32 && n_tiles_logits <= 512;
        let need_tiles = if use_nvfp4_fused_lm_topk {
            n_tiles_logits.max(n_tiles_fused)
        } else {
            n_tiles_logits
        };
        let need_tile_buf = use_tiled_topk || (use_nvfp4_fused_lm_topk && n_tiles_fused <= 512);
        if need_tile_buf {
            self.post.ensure_tile_topk(c, need_tiles, k)?;
        }
        let tile_topk_ptrs = if need_tile_buf {
            Some((
                self.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>(),
                self.post.tile_topk_vals.as_ref().unwrap().as_ptr::<f32>(),
            ))
        } else {
            None
        };
        let fused_lm_topk = if use_nvfp4_fused_lm_topk && n_tiles_fused <= 512 {
            tile_topk_ptrs.map(|(tids, tvals)| (n_tile_fused, k, tids, tvals))
        } else {
            None
        };

        let logits = self.s.draft_logits.as_ptr::<f32>();
        let prefix_cap = self.w.draft_prefix_cap as i32;
        let tail_start = self.w.draft_tail_start as i32;
        let raw_ptr = self.post.out_ids.as_ref().unwrap().1.as_ptr::<i32>();
        let out_base = self.post.out_ids.as_ref().unwrap().1.at::<i32>(c);
        let topk_ids_base = self.post.out_ids.as_ref().unwrap().1.at::<i32>(c + draft_k * c);
        let topk_vals_base = self.post.out_vals.as_ref().unwrap().1.as_ptr::<f32>();
        let temp_ptr = self.post.params_f.as_ref().unwrap().1.as_ptr::<f32>();
        let top_p_ptr = self.post.params_f.as_ref().unwrap().1.at::<f32>(c);
        let min_p_ptr = self.post.params_f.as_ref().unwrap().1.at::<f32>(2 * c);
        let unif_base = self.post.params_f.as_ref().unwrap().1.at::<f32>(3 * c);
        let top_k_ptr = self.post.params_i.as_ref().unwrap().1.as_ptr::<i32>();

        // Step j = 0: SM-tiled top-k + GPU stochastic sample + remap from mtp_extend_seqs logits.
        if use_tiled_topk && let Some((tids, tvals)) = tile_topk_ptrs {
            k!(zf_topk_tiled_indexed(logits, v as i32, ptr::null(), c as i32, v as i32, n_tile_logits as i32, k as i32, tids, tvals, st));
            k!(zf_tile_topk_merge_final(tids, tvals, c as i32, n_tiles_logits as i32, k as i32, topk_ids_base, topk_vals_base, st));
        } else {
            k!(zf_topk(logits, v as i32, c as i32, v as i32, k as i32, topk_ids_base, topk_vals_base, st));
        }
        k!(zf_sample_topk(
            topk_ids_base, topk_vals_base, c as i32, k as i32,
            temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, unif_base, raw_ptr, st
        ));
        k!(zf_remap_draft_ids(raw_ptr, out_base, c as i32, prefix_cap, tail_start, st));

        if draft_k > 1 {
            let rows = std::mem::take(&mut self.mtp_rows_out);
            let zeros = vec![0u32; c];
            let res_meta = self.fill_meta(true, slots.iter().zip(&zeros).zip(step1_positions).zip(&rows).map(|(((&s, t), &p), &r)| {
                (s, std::slice::from_ref(t), p, false, Some(r))
            }));
            self.mtp_rows_out = rows;
            let f = res_meta?;
            let meta_dev = self.mtp_meta.dev.as_ptr::<i32>();
            let seal = self.cfg.kv_dtype.is_sealkv();
            for j in 1..draft_k {
                if seal || j == 1 {
                    for (&slot, &p1) in slots.iter().zip(step1_positions) {
                        self.capture_cache_undo(slot, p1 + j - 1, 1, true)?;
                    }
                }
                let prev_toks = unsafe { out_base.add((j - 1) * c) };
                let cur_out = unsafe { out_base.add(j * c) };
                let step_ids = unsafe { topk_ids_base.add(j * c * k) };
                let step_vals = unsafe { topk_vals_base.add(j * c * k) };
                let step_unif = unsafe { unif_base.add(j * c) };
                if j == 1 {
                    k!(zf_mtp_set_tokens(meta_dev, prev_toks, c as i32, st));
                } else {
                    k!(zf_mtp_advance_meta(meta_dev, prev_toks, c as i32, self.mtp_window_blocks as i32, st));
                }
                if let Some((nt, kk, tids, tvals)) = fused_lm_topk {
                    self.mtp_forward_inner(&f, false, Some((nt, kk, tids, tvals)))?;
                    k!(zf_tile_topk_merge_final(tids, tvals, c as i32, n_tiles_fused as i32, k as i32, step_ids, step_vals, st));
                } else {
                    self.mtp_forward(&f, false)?;
                    if use_tiled_topk && let Some((tids, tvals)) = tile_topk_ptrs {
                        k!(zf_topk_tiled_indexed(logits, v as i32, ptr::null(), c as i32, v as i32, n_tile_logits as i32, k as i32, tids, tvals, st));
                        k!(zf_tile_topk_merge_final(tids, tvals, c as i32, n_tiles_logits as i32, k as i32, step_ids, step_vals, st));
                    } else {
                        k!(zf_topk(logits, v as i32, c as i32, v as i32, k as i32, step_ids, step_vals, st));
                    }
                }
                k!(zf_sample_topk(
                    step_ids, step_vals, c as i32, k as i32,
                    temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, step_unif, raw_ptr, st
                ));
                k!(zf_remap_draft_ids(raw_ptr, cur_out, c as i32, prefix_cap, tail_start, st));
            }
            self.mtp_rows_out.clear();
            self.mtp_rows_out.extend(0..c);
            self.n_draft_rows = c;
        }

        let oid = self.post.out_ids.as_mut().unwrap();
        let oval = self.post.out_vals.as_mut().unwrap();
        let n_ids_copy = draft_k * c * (1 + k);
        let n_vals_copy = draft_k * c * k;
        unsafe {
            self.stream.d2h(oid.0.as_ptr().add(c).cast(), oid.1.at::<i32>(c).cast(), n_ids_copy * 4)?;
            self.stream.d2h(oval.0.as_ptr().cast(), oval.1.ptr(), n_vals_copy * 4)?;
        }
        for &slot in slots {
            self.rollback_cache_undo(slot, 0, true)?;
        }
        self.stream.synchronize()?;
        self.meta.pending = false;
        self.mtp_meta.pending = false;
        self.s.ple_pending = false;
        self.block_tables_pending = false;
        self.gdn_buf_sel_pending = false;
        self.restore_meta_pending = false;
        self.soft_pending = false;
        self.undo_spans_pending.fill(false);

        let ids_host = self.post.out_ids.as_ref().unwrap().0.as_slice();
        let vals_host = self.post.out_vals.as_ref().unwrap().0.as_slice();
        let tok_slice = &ids_host[c..c + draft_k * c];
        let topk_ids_slice = &ids_host[c + draft_k * c..c + draft_k * c + n_vals_copy];
        let mut out: Vec<Vec<(u32, Vec<(u32, f32)>)>> = vec![Vec::with_capacity(draft_k); c];
        let mut remapped = [0i32; MAX_DRAFT_TOPK];
        for j in 0..draft_k {
            for s in 0..c {
                let tok = tok_slice[j * c + s] as u32;
                let row_off = (j * c + s) * k;
                for idx in 0..k {
                    let raw_id = topk_ids_slice[row_off + idx];
                    remapped[idx] = if raw_id >= 0 { self.w.remap_draft_id(raw_id as u32) as i32 } else { -1 };
                }
                let p = params[s];
                let mut probs = Vec::new();
                topk_candidates_to_probs(
                    &remapped[..k],
                    &vals_host[row_off..row_off + k],
                    p.temperature,
                    p.top_p,
                    p.min_p,
                    p.top_k,
                    &mut probs,
                );
                out[s].push((tok, probs));
            }
        }
        Ok(out)
    }

    fn ensure_mtp_spec_bufs(&mut self) -> Result<()> {
        if self.mtp_spec_bufs.is_none() {
            let (idx_stride, sink_stride, tail_stride) = if let Some(kv) = self.slots.mtp_kv_layer() {
                let idx_s = self.idx_tail[kv].stride;
                let sink_s = if self.cfg.kv_dtype.is_sealkv() { self.sealkv_sink[kv].stride } else { 0 };
                let tail_s = if self.cfg.kv_dtype.is_sealkv() { self.sealkv_tail[kv].stride } else { 0 };
                (idx_s, sink_s, tail_s)
            } else {
                (0, 0, 0)
            };
            self.mtp_spec_bufs = Some(MtpSpecGpuBufs::alloc(idx_stride, sink_stride, tail_stride)?);
        }
        Ok(())
    }

    /// Mission #34: True iff speculative MTP steps `step1_pos..step1_pos+count` touch any
    /// `K`/`V`/`Index` block entry outside the fixed-address `(idx_tail, sealkv_sink, sealkv_tail)`
    /// buffers that are backed up and restored in-graph.
    pub(crate) fn mtp_draft_needs_block_undo(
        step1_pos: usize,
        count: usize,
        ratio: usize,
        seal: bool,
        snapshot: bool,
    ) -> bool {
        if count == 0 {
            return false;
        }
        if !seal {
            return snapshot;
        }
        let ratio = ratio.max(1);
        for pos in step1_pos..step1_pos + count {
            let logical = pos / ZF_KV_BLOCK;
            let row = pos % ZF_KV_BLOCK;
            if (logical != 0 && row == ZF_KV_BLOCK - 1) || (row % ratio == ratio - 1) {
                return true;
            }
        }
        false
    }

    fn mtp_use_sel(&self, p: usize) -> bool {
        let blk_end = p / ZF_KV_BLOCK + 1;
        let min_pos = if blk_end > self.mtp_window_blocks { (blk_end - self.mtp_window_blocks) * ZF_KV_BLOCK } else { 0 };
        let visible = (p + 1) / self.arch.indexer_compress_ratio - min_pos / self.arch.indexer_compress_ratio;
        visible > self.arch.qsa_top_pools()
    }

    fn mtp_upload_draft_cpu_fallback(
        &mut self,
        draft_k: usize,
        k: usize,
        drafted: &[(u32, Vec<(u32, f32)>)],
    ) -> Result<Vec<u32>> {
        self.ensure_mtp_spec_bufs()?;
        let bufs = self.mtp_spec_bufs.as_mut().unwrap();
        let toks_h = bufs.draft_toks_h.as_mut_slice();
        let ids_h = bufs.draft_ids_h.as_mut_slice();
        let probs_h = bufs.draft_probs_h.as_mut_slice();
        let mut out = Vec::with_capacity(draft_k);
        for (j, (tok, probs)) in drafted.iter().take(draft_k).enumerate() {
            toks_h[j] = *tok as i32;
            out.push(*tok);
            let base = j * k;
            for i in 0..k {
                if let Some(&(id, p)) = probs.get(i) {
                    ids_h[base + i] = id as i32;
                    probs_h[base + i] = p;
                } else {
                    ids_h[base + i] = -1;
                    probs_h[base + i] = 0.0;
                }
            }
        }
        unsafe {
            self.stream.h2d_batch(&[
                (bufs.draft_toks_d.ptr(), bufs.draft_toks_h.as_ptr().cast(), draft_k * 4),
                (bufs.draft_ids_d.ptr(), bufs.draft_ids_h.as_ptr().cast(), draft_k * k * 4),
                (bufs.draft_probs_d.ptr(), bufs.draft_probs_h.as_ptr().cast(), draft_k * k * 4),
            ])?;
        }
        bufs.last_draft_k = draft_k;
        bufs.last_k = k;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_draft_chain_after_step0(
        &mut self,
        slot: usize,
        step1_pos: usize,
        draft_k: usize,
        k: usize,
        use_fused_lm_topk: bool,
        n_tile_fused: usize,
        n_tiles_fused: usize,
        n_tile_logits: usize,
        n_tiles_logits: usize,
        fetch_probs: bool,
    ) -> Result<Vec<u32>> {
        if draft_k > 1 {
            let ext_row = self.mtp_rows_out[0];
            let f_step = self.fill_meta(
                true,
                std::iter::once((slot, &[0u32][..], step1_pos, false, Some(ext_row))),
            )?;
            self.capture_cache_undo(slot, step1_pos, draft_k - 1, true)?;
            let graphable = self.cfg.cuda_graphs
                && !self.graph_oom_disabled
                && self.expert_stage.is_none()
                && f_step.pos_3d.is_null()
                && f_step.n_mm == 0;
            let active_n_tile = if use_fused_lm_topk { n_tile_fused } else { n_tile_logits };
            let tile_ids_ptr = self.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>() as usize;
            let launch_chain = |eng: &Self| -> Result<()> {
                let st = eng.stream.raw();
                let meta_dev = eng.mtp_meta.dev.as_ptr::<i32>();
                let bufs = eng.mtp_spec_bufs.as_ref().unwrap();
                let draft_toks_d = bufs.draft_toks_d.as_ptr::<i32>();
                let draft_ids_d = bufs.draft_ids_d.as_ptr::<i32>();
                let draft_probs_d = bufs.draft_probs_d.as_ptr::<f32>();
                let temp_ptr = bufs.params_f_d.as_ptr::<f32>();
                let top_p_ptr = bufs.params_f_d.at::<f32>(1);
                let min_p_ptr = bufs.params_f_d.at::<f32>(2);
                let unif_base = bufs.params_f_d.at::<f32>(3);
                let top_k_ptr = bufs.params_i_d.as_ptr::<i32>();
                let tids = eng.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>();
                let tvals = eng.post.tile_topk_vals.as_ref().unwrap().as_ptr::<f32>();
                let logits = eng.s.draft_logits.as_ptr::<f32>();
                let v = eng.w.draft_vocab;
                let prefix_cap = eng.w.draft_prefix_cap as i32;
                let tail_start = eng.w.draft_tail_start as i32;
                for j in 1..draft_k {
                    let prev_tok = unsafe { draft_toks_d.add(j - 1) };
                    let cur_tok = unsafe { draft_toks_d.add(j) };
                    let step_ids = unsafe { draft_ids_d.add(j * k) };
                    let step_probs = unsafe { draft_probs_d.add(j * k) };
                    let step_unif = unsafe { unif_base.add(j) };
                    if j == 1 {
                        k!(zf_mtp_set_tokens(meta_dev, prev_tok, 1, st));
                    } else {
                        k!(zf_mtp_advance_meta(meta_dev, prev_tok, 1, eng.mtp_window_blocks as i32, st));
                    }
                    if use_fused_lm_topk {
                        eng.mtp_gather_launch(&f_step, false, Some((n_tile_fused, k, tids, tvals)))?;
                        k!(zf_tile_topk_merge_sample_remap(
                            tids, tvals, n_tiles_fused as i32, k as i32, prefix_cap, tail_start,
                            temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, step_unif,
                            step_ids, step_probs, cur_tok, st
                        ));
                    } else {
                        eng.mtp_gather_launch(&f_step, false, None)?;
                        k!(zf_topk_tiled_indexed(
                            logits, v as i32, ptr::null(), 1, v as i32, n_tile_logits as i32, k as i32,
                            tids, tvals, st
                        ));
                        k!(zf_tile_topk_merge_sample_remap(
                            tids, tvals, n_tiles_logits as i32, k as i32, prefix_cap, tail_start,
                            temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, step_unif,
                            step_ids, step_probs, cur_tok, st
                        ));
                    }
                }
                Ok(())
            };
            if graphable {
                let key = MtpDraftChainGraphKey {
                    draft_k: draft_k as u8,
                    k: k as u8,
                    n_tile: active_n_tile as u16,
                    use_select: f_step.use_select,
                    use_fused_lm_topk,
                    tile_ids_ptr,
                };
                if let Some(g) = self.mtp_draft_chain_graphs.get(&key) {
                    g.launch(&self.stream)?;
                } else {
                    match self.capture_or_eager("mtp_draft_chain", launch_chain)? {
                        GraphCaptureOutcome::Captured(g) => {
                            self.mtp_draft_chain_graphs.insert(key, g);
                            self.mtp_draft_chain_graphs[&key].launch(&self.stream)?;
                        }
                        GraphCaptureOutcome::EagerFallback => {}
                    }
                }
            } else {
                launch_chain(self)?;
            }
            self.mtp_rows_out.clear();
            self.mtp_rows_out.push(0);
            self.n_draft_rows = 1;
        }

        {
            let bufs = self.mtp_spec_bufs.as_mut().unwrap();
            unsafe {
                if fetch_probs {
                    self.stream.d2h_batch(&[
                        (bufs.draft_toks_h.as_ptr().cast(), bufs.draft_toks_d.ptr(), draft_k * 4),
                        (bufs.draft_probs_h.as_ptr().cast(), bufs.draft_probs_d.ptr(), draft_k * k * 4),
                    ])?;
                } else {
                    self.stream.d2h(bufs.draft_toks_h.as_ptr().cast(), bufs.draft_toks_d.ptr(), draft_k * 4)?;
                }
            }
        }
        self.rollback_cache_undo(slot, 0, true)?;
        self.stream.synchronize()?;
        self.meta.pending = false;
        self.mtp_meta.pending = false;
        self.s.ple_pending = false;
        self.block_tables_pending = false;
        self.gdn_buf_sel_pending = false;
        self.restore_meta_pending = false;
        self.soft_pending = false;
        self.undo_spans_pending.fill(false);

        let bufs = self.mtp_spec_bufs.as_mut().unwrap();
        bufs.last_draft_k = draft_k;
        bufs.last_k = k;
        let host = bufs.draft_toks_h.as_slice();
        Ok((0..draft_k).map(|j| host[j] as u32).collect())
    }

    /// Mission #35: Return per-step top-1 draft probabilities from the most recent
    /// `mtp_draft_sampled_single` / `mtp_extend_and_draft_sampled_single` call with
    /// `fetch_probs = true` (used by `mtp_adaptive` lossless pre-verify pruning).
    pub(crate) fn mtp_last_draft_top1_probs(&self) -> Vec<f32> {
        let Some(bufs) = self.mtp_spec_bufs.as_ref() else {
            return Vec::new();
        };
        let probs = bufs.draft_probs_h.as_slice();
        (0..bufs.last_draft_k)
            .map(|j| probs.get(j * bufs.last_k).copied().unwrap_or(0.0))
            .collect()
    }

    /// Mission #33: Single-sequence CUDA-graphed stochastic MTP draft after an existing
    /// Mission #37: Choose tile width for `zf_nvfp4_lm_head_tile_topk` so L2-resident shortlists
    /// (`32768` -> `256` CTAs, `65536` -> `512` CTAs) saturate all 170 RTX 5090 SMs within the
    /// `<= 512` tile-topk merge cap.
    #[inline]
    pub(crate) const fn mtp_fused_lm_n_tile(vocab: usize) -> usize {
        if vocab <= 65_536 {
            128
        } else if vocab <= 131_072 {
            256
        } else {
            512
        }
    }

    #[inline]
    pub(crate) const fn mtp_logits_lm_n_tile(vocab: usize) -> usize {
        if vocab <= 65_536 {
            512
        } else if vocab <= 131_072 {
            1024
        } else {
            2048
        }
    }

    /// Single-sequence fused MTP drafting after `mtp_extend_seqs` (round 0 after prefill).
    /// Keeps `draft_ids/draft_probs` GPU-resident for `mtp_verify_sampled_single` and D2Hs only
    /// `draft_k * 4` bytes (plus `draft_k * k * 4` bytes when `fetch_probs = true` for `mtp_adaptive`).
    pub(crate) fn mtp_draft_sampled_single(
        &mut self,
        slot: usize,
        step1_pos: usize,
        draft_k: usize,
        params: DraftSampleParams,
        uniforms: &[f32],
        fetch_probs: bool,
    ) -> Result<Vec<u32>> {
        ensure!(self.w.mtp.is_some(), "bundle has no MTP head");
        let draft_k = draft_k.max(1);
        ensure!(draft_k <= MAX_MTP_SPEC_DRAFT_K, "mtp_draft_sampled_single draft_k={draft_k} exceeds cap");
        ensure!(uniforms.len() >= draft_k, "mtp_draft_sampled_single uniforms too short");
        ensure!(self.mtp_rows_out.len() == 1 && self.n_draft_rows == 1, "mtp_draft_sampled_single requires preceding single-seq mtp_extend");
        let k = params.top_k.clamp(1, MAX_MTP_SPEC_TOPK.min(MAX_DRAFT_TOPK));
        let max_p1 = step1_pos + draft_k.saturating_sub(1);
        if draft_k > 1 && (self.mtp_use_sel(step1_pos) != self.mtp_use_sel(max_p1) || max_p1 / ZF_KV_BLOCK >= self.max_blocks) {
            let mut batch = self.mtp_draft_sampled_batch(&[slot], &[step1_pos], draft_k, &[params], uniforms)?;
            let drafted = batch.pop().unwrap_or_default();
            return self.mtp_upload_draft_cpu_fallback(draft_k, k, &drafted);
        }

        self.ensure_mtp_spec_bufs()?;
        let v = self.w.draft_vocab;
        let mtp_lm = self.select_mtp_lm_head(1);
        let n_tile_logits = Self::mtp_logits_lm_n_tile(v);
        let n_tiles_logits = v.div_ceil(n_tile_logits);
        let n_tile_fused = Self::mtp_fused_lm_n_tile(v);
        let n_tiles_fused = v.div_ceil(n_tile_fused);
        let use_fused_lm_topk = self.fused_lm_topk_enabled
            && matches!(mtp_lm.qtype, ffi::ZF_Q_NVFP4 | ffi::ZF_Q_FP8)
            && Self::fused_lm_head_tile_topk_allowed(mtp_lm.qtype, 1, k)
            && mtp_lm.k == 2048
            && mtp_lm.n == v
            && mtp_lm.delta.is_none()
            && n_tiles_fused <= 512;
        ensure!(n_tiles_logits <= 512, "draft vocab {v} exceeds 512 tile-topk merge cap");
        let need_tiles = if use_fused_lm_topk { n_tiles_logits.max(n_tiles_fused) } else { n_tiles_logits };
        self.post.ensure_tile_topk(1, need_tiles, k)?;

        {
            let bufs = self.mtp_spec_bufs.as_mut().unwrap();
            let hf = bufs.params_f_h.as_mut_slice();
            hf[0] = params.temperature;
            hf[1] = params.top_p;
            hf[2] = params.min_p;
            hf[3..3 + draft_k].copy_from_slice(&uniforms[..draft_k]);
            bufs.params_i_h.as_mut_slice()[0] = params.top_k.min(k) as i32;
            unsafe {
                self.stream.h2d_batch(&[
                    (bufs.params_f_d.ptr(), bufs.params_f_h.as_ptr().cast(), (3 + draft_k) * 4),
                    (bufs.params_i_d.ptr(), bufs.params_i_h.as_ptr().cast(), 4),
                ])?;
            }
        }

        let st = self.stream.raw();
        let tids = self.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>();
        let tvals = self.post.tile_topk_vals.as_ref().unwrap().as_ptr::<f32>();
        let bufs = self.mtp_spec_bufs.as_ref().unwrap();
        k!(zf_topk_tiled_indexed(
            self.s.draft_logits.as_ptr(), v as i32, ptr::null(), 1, v as i32,
            n_tile_logits as i32, k as i32, tids, tvals, st
        ));
        k!(zf_tile_topk_merge_sample_remap(
            tids, tvals, n_tiles_logits as i32, k as i32,
            self.w.draft_prefix_cap as i32, self.w.draft_tail_start as i32,
            bufs.params_f_d.as_ptr(), bufs.params_f_d.at(1), bufs.params_f_d.at(2),
            bufs.params_i_d.as_ptr(), bufs.params_f_d.at(3),
            bufs.draft_ids_d.as_ptr(), bufs.draft_probs_d.as_ptr(), bufs.draft_toks_d.as_ptr(), st
        ));
        self.mtp_draft_chain_after_step0(
            slot, step1_pos, draft_k, k, use_fused_lm_topk,
            n_tile_fused, n_tiles_fused, n_tile_logits, n_tiles_logits, fetch_probs,
        )
    }

    /// Mission #33 / #34 / #35: Single-graph fused `mtp_extend` + `draft_k`-step stochastic MTP drafting.
    /// Captures `mtp_extend + merge_sample_remap(j=0)` + in-graph `(idx_tail, sealkv_sink, sealkv_tail)`
    /// backup + `j=1..draft_k` autoregressive chain (on dedicated `bufs.step_meta_d`) + in-graph tail
    /// restore into ONE single CUDA graph launch with zero mid-draft CPU sync or second `fill_meta`.
    /// On 75% of SealKV rounds (`!mtp_draft_needs_block_undo`), eliminates ALL host cache-undo work;
    /// on the remaining 25% boundary rounds, backs up only the disjoint `K`/`V`/`Index` blocks before
    /// the graph and rolls them back after. Keeps `draft_ids/draft_probs` GPU-resident and returns
    /// `draft_k` tokens via a single `draft_k * 4`-byte D2H (plus `draft_k * k * 4` bytes when
    /// `fetch_probs = true` for `mtp_adaptive`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mtp_extend_and_draft_sampled_single(
        &mut self,
        slot: usize,
        token_row0: usize,
        next_tokens: &[u32],
        start_pos: usize,
        draft_k: usize,
        params: DraftSampleParams,
        uniforms: &[f32],
        fetch_probs: bool,
    ) -> Result<Vec<u32>> {
        ensure!(self.w.mtp.is_some(), "bundle has no MTP head");
        ensure!(!next_tokens.is_empty(), "mtp_extend_and_draft_sampled_single requires non-empty next_tokens");
        ensure!(token_row0 + next_tokens.len() <= self.last_main_t, "MTP rows exceed the last main forward");
        let draft_k = draft_k.max(1);
        ensure!(draft_k <= MAX_MTP_SPEC_DRAFT_K, "mtp_extend_and_draft_sampled_single draft_k={draft_k} exceeds cap");
        ensure!(uniforms.len() >= draft_k, "mtp_extend_and_draft_sampled_single uniforms too short");
        let k = params.top_k.clamp(1, MAX_MTP_SPEC_TOPK.min(MAX_DRAFT_TOPK));
        let step1_pos = start_pos + next_tokens.len();
        let max_p1 = step1_pos + draft_k.saturating_sub(1);
        if draft_k > 1
            && (self.mtp_use_sel(step1_pos) != self.mtp_use_sel(max_p1)
                || max_p1 / ZF_KV_BLOCK >= self.max_blocks
                || self.mtp_window_blocks <= 4)
        {
            self.mtp_extend_seqs(&[MtpSeq { slot, token_row0, next_tokens, start_pos }])?;
            let mut batch = self.mtp_draft_sampled_batch(&[slot], &[step1_pos], draft_k, &[params], uniforms)?;
            let drafted = batch.pop().unwrap_or_default();
            return self.mtp_upload_draft_cpu_fallback(draft_k, k, &drafted);
        }

        if !self.mtp_undo[slot].spans.is_empty() {
            self.rollback_cache_undo(slot, 0, true)?;
        }
        self.ensure_mtp_spec_bufs()?;
        let v = self.w.draft_vocab;
        let mtp_lm = self.select_mtp_lm_head(1);
        let n_tile_logits = Self::mtp_logits_lm_n_tile(v);
        let n_tiles_logits = v.div_ceil(n_tile_logits);
        let n_tile_fused = Self::mtp_fused_lm_n_tile(v);
        let n_tiles_fused = v.div_ceil(n_tile_fused);
        let use_fused_lm_topk = self.fused_lm_topk_enabled
            && matches!(mtp_lm.qtype, ffi::ZF_Q_NVFP4 | ffi::ZF_Q_FP8)
            && Self::fused_lm_head_tile_topk_allowed(mtp_lm.qtype, 1, k)
            && mtp_lm.k == 2048
            && mtp_lm.n == v
            && mtp_lm.delta.is_none()
            && n_tiles_fused <= 512;
        ensure!(use_fused_lm_topk || n_tiles_logits <= 512, "draft vocab {v} exceeds 512 tile-topk merge cap");
        let need_tiles = if use_fused_lm_topk { n_tiles_fused } else { n_tiles_logits };
        self.post.ensure_tile_topk(1, need_tiles, k)?;

        let ext_last_row = next_tokens.len() - 1;
        let step_use_select = if draft_k > 1 { self.mtp_use_sel(step1_pos) } else { false };
        {
            let rope_delta = self.slot_rope_delta[slot];
            let mtp_wb = self.mtp_window_blocks;
            let bufs = self.mtp_spec_bufs.as_mut().unwrap();
            let hf = bufs.params_f_h.as_mut_slice();
            hf[0] = params.temperature;
            hf[1] = params.top_p;
            hf[2] = params.min_p;
            hf[3..3 + draft_k].copy_from_slice(&uniforms[..draft_k]);
            bufs.params_i_h.as_mut_slice()[0] = params.top_k.min(k) as i32;
            if draft_k > 1 {
                let blk = step1_pos / ZF_KV_BLOCK;
                let phys = (slot * mtp_wb + (blk % mtp_wb)) as i32;
                let sm = bufs.step_meta_h.as_mut_slice();
                // Exact c=1 MTP Meta layout expected by `zf_mtp_set_tokens` & `zf_mtp_advance_meta`.
                sm[0] = 0; // o_tok (filled on GPU by zf_mtp_set_tokens)
                sm[1] = 0; // o_seq
                sm[2] = slot as i32; // o_slot
                sm[3] = step1_pos as i32; // o_pos
                sm[4] = phys * ZF_KV_BLOCK as i32 + (step1_pos % ZF_KV_BLOCK) as i32; // o_map
                sm[5] = 0; // o_cu[0]
                sm[6] = 1; // o_cu[1]
                sm[7] = slot as i32; // o_ids[0]
                sm[8] = 0; // o_rows[0]
                sm[9] = ext_last_row as i32; // o_src[0] (reset to 0 by zf_mtp_advance_meta for j>=2)
                sm[10] = (step1_pos as i32).saturating_add(rope_delta).max(0); // o_rpos[0]
                unsafe {
                    self.stream.h2d_batch(&[
                        (bufs.params_f_d.ptr(), bufs.params_f_h.as_ptr().cast(), (3 + draft_k) * 4),
                        (bufs.params_i_d.ptr(), bufs.params_i_h.as_ptr().cast(), 4),
                        (bufs.step_meta_d.ptr(), bufs.step_meta_h.as_ptr().cast(), 11 * 4),
                    ])?;
                }
            } else {
                unsafe {
                    self.stream.h2d_batch(&[
                        (bufs.params_f_d.ptr(), bufs.params_f_h.as_ptr().cast(), (3 + draft_k) * 4),
                        (bufs.params_i_d.ptr(), bufs.params_i_h.as_ptr().cast(), 4),
                    ])?;
                }
            }
        }

        let f_ext = self.fill_meta(
            true,
            std::iter::once((slot, next_tokens, start_pos, false, Some(token_row0))),
        )?;
        let seal = self.cfg.kv_dtype.is_sealkv();
        let has_block_undo = draft_k > 1
            && Self::mtp_draft_needs_block_undo(
                step1_pos,
                draft_k - 1,
                self.arch.indexer_compress_ratio,
                seal,
                self.mtp_undo[slot].snapshot,
            );
        if has_block_undo {
            // `f_ext` writes strictly to positions `< step1_pos`; K/V seals & compressed index
            // rows at `>= step1_pos` are disjoint and can be snapshotted before the fused graph.
            self.capture_mtp_block_undo_only(slot, step1_pos, draft_k - 1)?;
        }

        let graphable = self.cfg.cuda_graphs
            && !self.graph_oom_disabled
            && self.expert_stage.is_none()
            && f_ext.max_len <= 16
            && f_ext.t <= 128
            && f_ext.pos_3d.is_null()
            && f_ext.n_mm == 0;
        let active_n_tile = if use_fused_lm_topk { n_tile_fused } else { n_tile_logits };
        let tile_ids_ptr = self.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>() as usize;
        let launch_ext_and_chain = |eng: &Self| -> Result<()> {
            let st = eng.stream.raw();
            let tids = eng.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>();
            let tvals = eng.post.tile_topk_vals.as_ref().unwrap().as_ptr::<f32>();
            let bufs = eng.mtp_spec_bufs.as_ref().unwrap();
            let draft_toks_d = bufs.draft_toks_d.as_ptr::<i32>();
            let draft_ids_d = bufs.draft_ids_d.as_ptr::<i32>();
            let draft_probs_d = bufs.draft_probs_d.as_ptr::<f32>();
            let temp_ptr = bufs.params_f_d.as_ptr::<f32>();
            let top_p_ptr = bufs.params_f_d.at::<f32>(1);
            let min_p_ptr = bufs.params_f_d.at::<f32>(2);
            let unif_base = bufs.params_f_d.at::<f32>(3);
            let top_k_ptr = bufs.params_i_d.as_ptr::<i32>();
            let logits = eng.s.draft_logits.as_ptr::<f32>();
            let prefix_cap = eng.w.draft_prefix_cap as i32;
            let tail_start = eng.w.draft_tail_start as i32;

            // Step j = 0: committed `mtp_extend` + sample + remap.
            if use_fused_lm_topk {
                eng.mtp_gather_launch(&f_ext, true, Some((n_tile_fused, k, tids, tvals)))?;
                k!(zf_tile_topk_merge_sample_remap(
                    tids, tvals, n_tiles_fused as i32, k as i32, prefix_cap, tail_start,
                    temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, unif_base,
                    draft_ids_d, draft_probs_d, draft_toks_d, st
                ));
            } else {
                eng.mtp_gather_launch(&f_ext, true, None)?;
                k!(zf_topk_tiled_indexed(
                    logits, v as i32, ptr::null(), 1, v as i32,
                    n_tile_logits as i32, k as i32, tids, tvals, st
                ));
                k!(zf_tile_topk_merge_sample_remap(
                    tids, tvals, n_tiles_logits as i32, k as i32, prefix_cap, tail_start,
                    temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, unif_base,
                    draft_ids_d, draft_probs_d, draft_toks_d, st
                ));
            }

            if draft_k > 1 {
                let kv = eng.slots.mtp_kv_layer().expect("MTP layer");
                let idx_reg = &eng.idx_tail[kv];
                let idx_ptr = idx_reg.pool.at::<u8>(slot * idx_reg.stride);
                let idx_bak = bufs.mtp_idx_tail_bak.as_ref().expect("mtp_idx_tail_bak").ptr();
                if seal {
                    let sink_reg = &eng.sealkv_sink[kv];
                    let tail_reg = &eng.sealkv_tail[kv];
                    let sink_ptr = sink_reg.pool.at::<u8>(slot * sink_reg.stride);
                    let tail_ptr = tail_reg.pool.at::<u8>(slot * tail_reg.stride);
                    let sink_bak = bufs.mtp_sink_bak.as_ref().expect("mtp_sink_bak").ptr();
                    let tail_bak = bufs.mtp_tail_bak.as_ref().expect("mtp_tail_bak").ptr();
                    unsafe {
                        eng.stream.d2d_batch(&[
                            (idx_bak, idx_ptr.cast(), idx_reg.stride),
                            (sink_bak, sink_ptr.cast(), sink_reg.stride),
                            (tail_bak, tail_ptr.cast(), tail_reg.stride),
                        ])?;
                    }
                } else {
                    unsafe {
                        eng.stream.d2d(idx_bak, idx_ptr.cast(), idx_reg.stride)?;
                    }
                }

                let sm_dev = bufs.step_meta_d.as_ptr::<i32>();
                let f_step = Fwd {
                    t: 1,
                    b: 1,
                    rows: 1,
                    max_len: 1,
                    max_pos: 0,
                    tokens: bufs.step_meta_d.at(0),
                    token_seq: bufs.step_meta_d.at(1),
                    token_slot: bufs.step_meta_d.at(2),
                    positions: bufs.step_meta_d.at(3),
                    slot_mapping: bufs.step_meta_d.at(4),
                    cu: bufs.step_meta_d.at(5),
                    slot_ids: bufs.step_meta_d.at(7),
                    logit_rows: bufs.step_meta_d.at(8),
                    src_rows: bufs.step_meta_d.at(9),
                    rope_positions: bufs.step_meta_d.at(10),
                    use_select: step_use_select,
                    save_spec_prefixes: false,
                    preview_p1_batched: false,
                    gdn_replay_ssm: false,
                    tree_parent_idx: ptr::null(),
                    tree_parent_stride: 0,
                    soft_k: 0,
                    ncm_active: false,
                    pos_3d: ptr::null(),
                    mm_rows: ptr::null(),
                    mm_embeds: ptr::null(),
                    n_mm: 0,
                };
                for j in 1..draft_k {
                    let prev_tok = unsafe { draft_toks_d.add(j - 1) };
                    let cur_tok = unsafe { draft_toks_d.add(j) };
                    let step_ids = unsafe { draft_ids_d.add(j * k) };
                    let step_probs = unsafe { draft_probs_d.add(j * k) };
                    let step_unif = unsafe { unif_base.add(j) };
                    if j == 1 {
                        k!(zf_mtp_set_tokens(sm_dev, prev_tok, 1, st));
                    } else {
                        k!(zf_mtp_advance_meta(sm_dev, prev_tok, 1, eng.mtp_window_blocks as i32, st));
                    }
                    if use_fused_lm_topk {
                        eng.mtp_gather_launch(&f_step, false, Some((n_tile_fused, k, tids, tvals)))?;
                        k!(zf_tile_topk_merge_sample_remap(
                            tids, tvals, n_tiles_fused as i32, k as i32, prefix_cap, tail_start,
                            temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, step_unif,
                            step_ids, step_probs, cur_tok, st
                        ));
                    } else {
                        eng.mtp_gather_launch(&f_step, false, None)?;
                        k!(zf_topk_tiled_indexed(
                            logits, v as i32, ptr::null(), 1, v as i32,
                            n_tile_logits as i32, k as i32, tids, tvals, st
                        ));
                        k!(zf_tile_topk_merge_sample_remap(
                            tids, tvals, n_tiles_logits as i32, k as i32, prefix_cap, tail_start,
                            temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, step_unif,
                            step_ids, step_probs, cur_tok, st
                        ));
                    }
                }

                // Restore committed post-`f_ext` staging buffers inside the same CUDA graph.
                if seal {
                    let sink_reg = &eng.sealkv_sink[kv];
                    let tail_reg = &eng.sealkv_tail[kv];
                    let sink_ptr = sink_reg.pool.at::<u8>(slot * sink_reg.stride);
                    let tail_ptr = tail_reg.pool.at::<u8>(slot * tail_reg.stride);
                    let sink_bak = bufs.mtp_sink_bak.as_ref().expect("mtp_sink_bak").ptr();
                    let tail_bak = bufs.mtp_tail_bak.as_ref().expect("mtp_tail_bak").ptr();
                    unsafe {
                        eng.stream.d2d_batch(&[
                            (idx_ptr.cast(), idx_bak, idx_reg.stride),
                            (sink_ptr.cast(), sink_bak, sink_reg.stride),
                            (tail_ptr.cast(), tail_bak, tail_reg.stride),
                        ])?;
                    }
                } else {
                    unsafe {
                        eng.stream.d2d(idx_ptr.cast(), idx_bak, idx_reg.stride)?;
                    }
                }
            }
            Ok(())
        };

        if graphable {
            let key = MtpExtendDraftGraphKey {
                t: f_ext.t,
                ext_use_select: f_ext.use_select,
                step_use_select,
                multi_tok: f_ext.max_len > 1,
                slot: slot as u16,
                draft_k: draft_k as u8,
                k: k as u8,
                n_tile: active_n_tile as u16,
                use_fused_lm_topk,
                seal,
                tile_ids_ptr,
            };
            if let Some(g) = self.mtp_extend_draft_graphs.get(&key) {
                g.launch(&self.stream)?;
            } else {
                match self.capture_or_eager("mtp_extend_draft", launch_ext_and_chain)? {
                    GraphCaptureOutcome::Captured(g) => {
                        self.mtp_extend_draft_graphs.insert(key, g);
                        self.mtp_extend_draft_graphs[&key].launch(&self.stream)?;
                    }
                    GraphCaptureOutcome::EagerFallback => {}
                }
            }
        } else {
            launch_ext_and_chain(self)?;
        }

        self.mtp_rows_out.clear();
        self.mtp_rows_out.push(if draft_k > 1 { 0 } else { ext_last_row });
        self.n_draft_rows = 1;

        {
            let bufs = self.mtp_spec_bufs.as_mut().unwrap();
            unsafe {
                if fetch_probs {
                    self.stream.d2h_batch(&[
                        (bufs.draft_toks_h.as_ptr().cast(), bufs.draft_toks_d.ptr(), draft_k * 4),
                        (bufs.draft_probs_h.as_ptr().cast(), bufs.draft_probs_d.ptr(), draft_k * k * 4),
                    ])?;
                } else {
                    self.stream.d2h(bufs.draft_toks_h.as_ptr().cast(), bufs.draft_toks_d.ptr(), draft_k * 4)?;
                }
            }
        }
        if has_block_undo {
            self.rollback_cache_undo(slot, 0, true)?;
        }
        self.stream.synchronize()?;
        self.meta.pending = false;
        self.mtp_meta.pending = false;
        self.s.ple_pending = false;
        self.block_tables_pending = false;
        self.gdn_buf_sel_pending = false;
        self.restore_meta_pending = false;
        self.soft_pending = false;
        self.undo_spans_pending.fill(false);

        let bufs = self.mtp_spec_bufs.as_mut().unwrap();
        bufs.last_draft_k = draft_k;
        bufs.last_k = k;
        let host = bufs.draft_toks_h.as_slice();
        Ok((0..draft_k).map(|j| host[j] as u32).collect())
    }

    /// Mission #33 / #35: Single-launch CUDA-graphed lossless Leviathan/Chen stochastic MTP verify.
    /// Captures trunk + (fused raw FP8 `lm_head` -> `zf_topk_tiled_scaled`, or `zf_topk_tiled_indexed`)
    /// + `zf_tile_topk_merge_mtp_verify` into one CUDA graph against GPU-resident `MtpSpecGpuBufs`
    /// draft distributions (allowing prefix-pruned `draft_k <= last_draft_k` for `mtp_adaptive`)
    /// and returns `(ForwardOut, acc, bonus)` via a single 8-byte D2H.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mtp_verify_sampled_single(
        &mut self,
        seq: StepSeq<'_>,
        opts: &StepOptions,
        params: &crate::sampling::SamplingParams,
        k: usize,
        eff_top_k: usize,
        eos: u32,
        u_acc: &[f32],
        u_res: &[f32],
    ) -> Result<(ForwardOut, usize, u32)> {
        let t = seq.tokens.len();
        ensure!(t >= 2 && t <= MAX_MTP_SPEC_DRAFT_K, "mtp_verify_sampled_single requires 2..=16 tokens, got {t}");
        let draft_k = t - 1;
        ensure!(k >= 1 && k <= MAX_MTP_SPEC_TOPK, "mtp_verify_sampled_single k={k} out of 1..={MAX_MTP_SPEC_TOPK}");
        ensure!(u_acc.len() >= draft_k && u_res.len() >= t, "mtp_verify_sampled_single uniforms too short");
        let max_loops = self.loop_cfg.as_ref().map_or(1, |l| l.max_loops);
        ensure!(opts.num_loops.clamp(1, max_loops) == 1 && opts.halt_mode == HaltMode::Off, "mtp_verify_sampled_single requires single-pass HaltMode::Off");
        let draft_k_stride = {
            let bufs = self.mtp_spec_bufs.as_ref().context("mtp_verify_sampled_single requires preceding mtp_draft_sampled_single")?;
            ensure!(
                draft_k >= 1 && draft_k <= bufs.last_draft_k,
                "mtp_verify_sampled_single draft_k={draft_k} exceeds last_draft_k={}",
                bufs.last_draft_k
            );
            bufs.last_k
        };

        let seq_slot = seq.slot;
        let seq_start_pos = seq.start_pos;
        self.prefix_lens.fill(0);
        let mut f = self.fill_meta(false, std::iter::once((seq_slot, seq.tokens, seq_start_pos, true, None)))?;
        self.upload_ple(&[seq], f.t)?;
        f.save_spec_prefixes = seq_slot < self.cfg.max_seqs
            && f.max_len > 1
            && f.max_len <= self.cfg.spec_draft + 1
            && f.rows == f.t
            && self.exact_spec_prefixes(1, HaltMode::Off);
        f.gdn_replay_ssm = f.save_spec_prefixes
            && self.gdn_replay_ssm_active()
            && f.max_len <= 8
            && self.slots.n_linear == self.gdn_ssm.len();
        if self.gdn_ring_cap > 0 {
            self.prepare_gdn_replay_for_step(&[(seq_slot, t)], f.gdn_replay_ssm)?;
        }
        if seq_slot < self.cfg.max_seqs {
            if !self.trunk_undo[seq_slot].snapshot {
                self.trunk_undo[seq_slot].clear();
            }
            if f.save_spec_prefixes || self.trunk_undo[seq_slot].snapshot {
                self.capture_cache_undo(seq_slot, seq_start_pos, t, false)?;
            }
        }

        let vocab = self.arch.vocab_size;
        let n_tile_v = 4096usize;
        let n_tiles_v = vocab.div_ceil(n_tile_v);
        ensure!(n_tiles_v <= 512, "vocab {vocab} exceeds 512 tile-topk merge cap");
        self.post.ensure_tile_topk(f.t, n_tiles_v, k)?;

        {
            let mut meta = ffi::ZfMtpVerifyMeta {
                temperature: params.temperature,
                top_p: params.top_p,
                min_p: params.min_p,
                top_k: eff_top_k as i32,
                eos_id: eos as i32,
                draft_k: draft_k as i32,
                flags: if self.opt_block_verify { ffi::ZF_MTP_VERIFY_FLAG_OPT_BLOCK } else { 0 },
                _pad1: 0,
                u_acc: [0.0f32; 16],
                u_res: [0.0f32; 16],
            };
            meta.u_acc[..draft_k].copy_from_slice(&u_acc[..draft_k]);
            meta.u_res[..t].copy_from_slice(&u_res[..t]);
            let bufs = self.mtp_spec_bufs.as_mut().unwrap();
            bufs.verify_meta_h.as_mut_slice()[0] = meta;
            unsafe {
                self.stream.h2d(
                    bufs.verify_meta_d.ptr(),
                    bufs.verify_meta_h.as_ptr().cast(),
                    std::mem::size_of::<ffi::ZfMtpVerifyMeta>(),
                )?;
            }
        }

        let prof = std::env::var("ZINFER_PROFILE").map_or(false, |v| v == "1");
        let use_fp8_scaled_topk = !prof
            && self.fp8_scaled_topk_enabled
            && self.fp8_blas.is_some()
            && self.ncm.is_none()
            && self.w.lm_head.delta.is_none()
            && Self::fp8_scaled_topk_verify_allowed_with_max(
                self.w.lm_head.qtype,
                f.t,
                vocab,
                self.w.lm_head.k,
                k,
                self.fp8_scaled_topk_max_rows,
            )
            && f.t * 4 <= self.s.x_fp8_scales.bytes()
            && f.t * self.w.lm_head.k <= self.s.x_fp8.bytes();
        let graphable = !prof
            && self.workspace.is_none()
            && self.loopres.is_none()
            && self.ncm.is_none()
            && self.cfg.cuda_graphs
            && !self.graph_oom_disabled
            && self.expert_stage.is_none()
            && f.pos_3d.is_null()
            && f.n_mm == 0;
        let tile_ids_ptr = self.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>() as usize;
        let launch_verify = |eng: &Self| -> Result<()> {
            let st = eng.stream.raw();
            let tids = eng.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>();
            let tvals = eng.post.tile_topk_vals.as_ref().unwrap().as_ptr::<f32>();
            let bufs = eng.mtp_spec_bufs.as_ref().unwrap();
            if use_fp8_scaled_topk {
                eng.launch_trunk_inner(&f, 1, HaltMode::Off, true)?;
                eng.lm_head_fp8_raw_from_mixed(&eng.w.lm_head, eng.s.logits.as_ptr(), f.t)?;
                k!(zf_topk_tiled_scaled(
                    eng.s.logits.as_ptr(), vocab as i32, ptr::null(), f.t as i32, vocab as i32,
                    n_tile_v as i32, k as i32,
                    eng.s.x_fp8_scales.as_ptr(), eng.w.lm_head.zf().scales.cast(),
                    tids, tvals, st
                ));
            } else {
                eng.launch_trunk(&f, 1, HaltMode::Off)?;
                k!(zf_topk_tiled_indexed(
                    eng.s.logits.as_ptr(), vocab as i32, ptr::null(), f.t as i32, vocab as i32,
                    n_tile_v as i32, k as i32, tids, tvals, st
                ));
            }
            k!(zf_tile_topk_merge_mtp_verify(
                tids, tvals, f.t as i32, n_tiles_v as i32, k as i32,
                bufs.draft_toks_d.as_ptr(), bufs.draft_ids_d.as_ptr(), bufs.draft_probs_d.as_ptr(),
                draft_k_stride as i32, bufs.verify_meta_d.as_ptr(), bufs.verify_out_d.as_ptr(), st
            ));
            Ok(())
        };
        if graphable {
            let use_qsa_mt_attn = Self::qsa_mt_attn_allowed(
                self.qsa_mt_attn_mode,
                f.b,
                f.t,
                f.use_select,
                0,
                f.max_pos.saturating_add(1),
            );
            let key = MtpVerifyGraphKey {
                t: f.t,
                use_select: f.use_select,
                use_qsa_mt_attn,
                save_spec_prefixes: f.save_spec_prefixes,
                gdn_replay_ssm: f.gdn_replay_ssm,
                k: k as u8,
                n_tile: n_tile_v as u16,
                draft_k_stride: draft_k_stride as u8,
                use_fp8_scaled_topk,
                tile_ids_ptr,
            };
            if let Some(g) = self.mtp_verify_graphs.get(&key) {
                g.launch(&self.stream)?;
            } else {
                match self.capture_or_eager("mtp_verify_sampled", launch_verify)? {
                    GraphCaptureOutcome::Captured(g) => {
                        self.mtp_verify_graphs.insert(key, g);
                        self.mtp_verify_graphs[&key].launch(&self.stream)?;
                    }
                    GraphCaptureOutcome::EagerFallback => {}
                }
            }
        } else {
            launch_verify(self)?;
        }

        {
            let bufs = self.mtp_spec_bufs.as_mut().unwrap();
            unsafe {
                self.stream.d2h(bufs.verify_out_h.as_ptr().cast(), bufs.verify_out_d.ptr(), 8)?;
            }
        }
        self.stream.synchronize()?;
        self.meta.pending = false;
        self.mtp_meta.pending = false;
        self.s.ple_pending = false;
        self.block_tables_pending = false;
        self.gdn_buf_sel_pending = false;
        self.gdn_ring_len_pending = false;
        self.restore_meta_pending = false;
        self.soft_pending = false;
        self.undo_spans_pending.fill(false);

        if f.save_spec_prefixes {
            self.prefix_gdn_layers = self.slots.n_linear;
            self.prefix_kv_layers = self.slots.n_full;
            self.prefix_lens[seq_slot] = t;
            if f.gdn_replay_ssm {
                self.record_gdn_replay_verify_slots(&[(seq_slot, t)])?;
            } else {
                let flip_pp = self.gdn_pingpong && self.prefix_gdn_layers == self.gdn_ssm.len();
                if flip_pp {
                    self.gdn_buf_sel_host.as_mut_slice()[seq_slot] ^= 1;
                    self.gdn_buf_sel_dirty = true;
                }
            }
        }
        self.n_logit_rows = f.rows;
        self.last_main_t = f.t;

        let out_h = self.mtp_spec_bufs.as_ref().unwrap().verify_out_h.as_slice();
        let acc = (out_h[0] as usize).min(draft_k);
        let bonus = out_h[1] as u32;
        Ok((
            ForwardOut {
                logit_row0: vec![0],
                token_row0: vec![0],
                pass_counts: vec![fixed_pass_counts(f.t, 1)],
            },
            acc,
            bonus,
        ))
    }

    fn ensure_mtp_batch_spec_bufs(&mut self) -> Result<()> {
        if self.mtp_batch_spec_bufs.is_none() {
            self.mtp_batch_spec_bufs = Some(MtpBatchSpecGpuBufs::alloc()?);
        }
        Ok(())
    }

    /// Mission #40: Upload CPU-computed per-stream draft tokens & distributions into
    /// `MtpBatchSpecGpuBufs` (used once after round-0 prefill and on rare QSA boundary fallback)
    /// so `mtp_verify_sampled_batch` stays 100% GPU-resident from round 0 onward.
    pub(crate) fn mtp_upload_batch_drafts_cpu(
        &mut self,
        draft_k: usize,
        k: usize,
        drafted: &[Vec<(u32, Vec<(u32, f32)>)>],
    ) -> Result<()> {
        let c = drafted.len();
        ensure!(c >= 1 && c <= MAX_MTP_BATCH_B, "mtp_upload_batch_drafts_cpu c={c} out of 1..={MAX_MTP_BATCH_B}");
        ensure!(draft_k >= 1 && draft_k <= MAX_MTP_BATCH_DRAFT_K, "mtp_upload_batch_drafts_cpu draft_k={draft_k} out of cap");
        ensure!(k >= 1 && k <= MAX_MTP_SPEC_TOPK, "mtp_upload_batch_drafts_cpu k={k} out of cap");
        self.ensure_mtp_batch_spec_bufs()?;
        let bufs = self.mtp_batch_spec_bufs.as_mut().unwrap();
        let toks_h = bufs.draft_toks_h.as_mut_slice();
        let ids_h = bufs.draft_ids_h.as_mut_slice();
        let probs_h = bufs.draft_probs_h.as_mut_slice();
        for (s, steps) in drafted.iter().enumerate() {
            for j in 0..draft_k {
                let tok_idx = s * MAX_MTP_BATCH_DRAFT_K + j;
                let dist_base = (s * MAX_MTP_BATCH_DRAFT_K + j) * k;
                if let Some((tok, probs)) = steps.get(j) {
                    toks_h[tok_idx] = *tok as i32;
                    for i in 0..k {
                        if let Some(&(id, p)) = probs.get(i) {
                            ids_h[dist_base + i] = id as i32;
                            probs_h[dist_base + i] = p;
                        } else {
                            ids_h[dist_base + i] = -1;
                            probs_h[dist_base + i] = 0.0;
                        }
                    }
                } else {
                    toks_h[tok_idx] = 0;
                    for i in 0..k {
                        ids_h[dist_base + i] = -1;
                        probs_h[dist_base + i] = 0.0;
                    }
                }
            }
        }
        let toks_bytes = c * MAX_MTP_BATCH_DRAFT_K * 4;
        let dist_bytes = c * MAX_MTP_BATCH_DRAFT_K * k * 4;
        unsafe {
            self.stream.h2d_batch(&[
                (bufs.draft_toks_d.ptr(), bufs.draft_toks_h.as_ptr().cast(), toks_bytes),
                (bufs.draft_ids_d.ptr(), bufs.draft_ids_h.as_ptr().cast(), dist_bytes),
                (bufs.draft_probs_d.ptr(), bufs.draft_probs_h.as_ptr().cast(), dist_bytes),
            ])?;
        }
        bufs.last_b = c;
        bufs.last_draft_k = draft_k;
        bufs.last_k = k;
        Ok(())
    }

    /// Mission #40: Batched (`B = 1..=8`) GPU-resident `mtp_extend` + `draft_k`-step stochastic
    /// MTP drafting. Keeps all `draft_ids` / `draft_probs` strictly GPU-resident in
    /// `MtpBatchSpecGpuBufs` (zero D2H of `draft_k * B * k` candidate arrays, zero host softmax)
    /// and D2Hs only `B * MAX_MTP_BATCH_DRAFT_K * 4` bytes (128 B at `B=4`) in one sync.
    pub(crate) fn mtp_extend_and_draft_sampled_batch(
        &mut self,
        ext_seqs: &[MtpSeq<'_>],
        step1_positions: &[usize],
        draft_k: usize,
        params: &[DraftSampleParams],
        uniforms: &[f32],
    ) -> Result<Vec<Vec<u32>>> {
        ensure!(self.w.mtp.is_some(), "bundle has no MTP head");
        let c = ext_seqs.len();
        ensure!(c >= 1 && c <= MAX_MTP_BATCH_B, "mtp_extend_and_draft_sampled_batch c={c} out of 1..={MAX_MTP_BATCH_B}");
        ensure!(step1_positions.len() == c && params.len() == c, "mtp_extend_and_draft_sampled_batch length mismatch");
        let draft_k = draft_k.max(1);
        ensure!(draft_k <= MAX_MTP_BATCH_DRAFT_K, "mtp_extend_and_draft_sampled_batch draft_k={draft_k} exceeds cap");
        ensure!(uniforms.len() >= draft_k * c, "mtp_extend_and_draft_sampled_batch uniforms too short");
        for s in ext_seqs {
            ensure!(!s.next_tokens.is_empty(), "mtp_extend_and_draft_sampled_batch requires non-empty next_tokens");
            ensure!(s.token_row0 + s.next_tokens.len() <= self.last_main_t, "MTP rows exceed the last main forward");
        }
        let k = params
            .iter()
            .map(|p| p.top_k)
            .max()
            .unwrap_or(1)
            .clamp(1, MAX_MTP_SPEC_TOPK.min(MAX_DRAFT_TOPK));
        let slots: Vec<usize> = ext_seqs.iter().map(|s| s.slot).collect();
        let boundary_cross = draft_k > 1
            && step1_positions.iter().any(|&p1| {
                let max_p1 = p1 + draft_k - 1;
                self.mtp_use_sel(p1) != self.mtp_use_sel(max_p1) || max_p1 / ZF_KV_BLOCK >= self.max_blocks
            });
        if boundary_cross {
            self.mtp_extend_seqs(ext_seqs)?;
            let batch = self.mtp_draft_sampled_batch(&slots, step1_positions, draft_k, params, uniforms)?;
            self.mtp_upload_batch_drafts_cpu(draft_k, k, &batch)?;
            return Ok(batch.into_iter().map(|steps| steps.into_iter().map(|(tok, _)| tok).collect()).collect());
        }

        for &slot in &slots {
            if !self.mtp_undo[slot].spans.is_empty() {
                self.rollback_cache_undo(slot, 0, true)?;
            }
        }
        self.ensure_mtp_batch_spec_bufs()?;
        let v = self.w.draft_vocab;
        let mtp_lm = self.select_mtp_lm_head(c);
        let n_tile_logits = Self::mtp_logits_lm_n_tile(v);
        let n_tiles_logits = v.div_ceil(n_tile_logits);
        let n_tile_fused = Self::mtp_fused_lm_n_tile(v);
        let n_tiles_fused = v.div_ceil(n_tile_fused);
        let use_fused_lm_topk = self.fused_lm_topk_enabled
            && matches!(mtp_lm.qtype, ffi::ZF_Q_NVFP4 | ffi::ZF_Q_FP8)
            && Self::fused_lm_head_tile_topk_allowed(mtp_lm.qtype, c, k)
            && mtp_lm.k == 2048
            && mtp_lm.n == v
            && mtp_lm.delta.is_none()
            && n_tiles_fused <= 512;
        ensure!(use_fused_lm_topk || n_tiles_logits <= 512, "draft vocab {v} exceeds 512 tile-topk merge cap");
        let need_tiles = if use_fused_lm_topk { n_tiles_fused } else { n_tiles_logits };
        self.post.ensure_tile_topk(c, need_tiles, k)?;

        {
            let bufs = self.mtp_batch_spec_bufs.as_mut().unwrap();
            let hf = bufs.params_f_h.as_mut_slice();
            let hi = bufs.params_i_h.as_mut_slice();
            for s in 0..c {
                let p = params[s];
                hf[s] = p.temperature;
                hf[c + s] = p.top_p;
                hf[2 * c + s] = p.min_p;
                hi[s] = p.top_k.min(k) as i32;
            }
            hf[3 * c..3 * c + draft_k * c].copy_from_slice(&uniforms[..draft_k * c]);
            unsafe {
                self.stream.h2d_batch(&[
                    (bufs.params_f_d.ptr(), bufs.params_f_h.as_ptr().cast(), (3 + draft_k) * c * 4),
                    (bufs.params_i_d.ptr(), bufs.params_i_h.as_ptr().cast(), c * 4),
                ])?;
            }
        }

        let f_ext = self
            .fill_meta(
                true,
                ext_seqs.iter().map(|s| (s.slot, s.next_tokens, s.start_pos, false, Some(s.token_row0))),
            )
            .with_context(|| {
                format!(
                    "mtp_extend_and_draft_sampled_batch(c={}, t={})",
                    c,
                    ext_seqs.iter().map(|s| s.next_tokens.len()).sum::<usize>()
                )
            })?;

        let st = self.stream.raw();
        let tids = self.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>();
        let tvals = self.post.tile_topk_vals.as_ref().unwrap().as_ptr::<f32>();
        let fused_lm_topk = use_fused_lm_topk.then_some((n_tile_fused, k, tids, tvals));
        let logits = self.s.draft_logits.as_ptr::<f32>();
        let prefix_cap = self.w.draft_prefix_cap as i32;
        let tail_start = self.w.draft_tail_start as i32;
        let out_seq_stride = (MAX_MTP_BATCH_DRAFT_K * k) as i32;
        let draft_tok_stride = MAX_MTP_BATCH_DRAFT_K as i32;
        let (draft_toks_d, step_toks_d, draft_ids_d, draft_probs_d, temp_ptr, top_p_ptr, min_p_ptr, unif_base, top_k_ptr) = {
            let bufs = self.mtp_batch_spec_bufs.as_ref().unwrap();
            (
                bufs.draft_toks_d.as_ptr::<i32>(),
                bufs.step_toks_d.as_ptr::<i32>(),
                bufs.draft_ids_d.as_ptr::<i32>(),
                bufs.draft_probs_d.as_ptr::<f32>(),
                bufs.params_f_d.as_ptr::<f32>(),
                bufs.params_f_d.at::<f32>(c),
                bufs.params_f_d.at::<f32>(2 * c),
                bufs.params_f_d.at::<f32>(3 * c),
                bufs.params_i_d.as_ptr::<i32>(),
            )
        };

        // Step j = 0: committed batched mtp_extend + fused merge/sample/remap into MtpBatchSpecGpuBufs.
        if let Some((nt, kk, ptids, ptvals)) = fused_lm_topk {
            self.mtp_forward_inner(&f_ext, true, Some((nt, kk, ptids, ptvals)))?;
            k!(zf_tile_topk_merge_sample_remap_batch(
                ptids, ptvals, c as i32, n_tiles_fused as i32, k as i32, prefix_cap, tail_start,
                temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, unif_base,
                draft_ids_d, draft_probs_d, out_seq_stride, step_toks_d, draft_toks_d, draft_tok_stride, st
            ));
        } else {
            self.mtp_forward_inner(&f_ext, true, None)?;
            k!(zf_topk_tiled_indexed(
                logits, v as i32, ptr::null(), c as i32, v as i32, n_tile_logits as i32, k as i32, tids, tvals, st
            ));
            k!(zf_tile_topk_merge_sample_remap_batch(
                tids, tvals, c as i32, n_tiles_logits as i32, k as i32, prefix_cap, tail_start,
                temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, unif_base,
                draft_ids_d, draft_probs_d, out_seq_stride, step_toks_d, draft_toks_d, draft_tok_stride, st
            ));
        }

        self.mtp_rows_out.clear();
        let mut end = 0usize;
        for s in ext_seqs {
            end += s.next_tokens.len();
            self.mtp_rows_out.push(end - 1);
        }
        self.n_draft_rows = c;

        if draft_k > 1 {
            let rows = std::mem::take(&mut self.mtp_rows_out);
            let zeros = vec![0u32; c];
            let res_meta = self.fill_meta(
                true,
                slots
                    .iter()
                    .zip(&zeros)
                    .zip(step1_positions)
                    .zip(&rows)
                    .map(|(((&s, t), &p), &r)| (s, std::slice::from_ref(t), p, false, Some(r))),
            );
            self.mtp_rows_out = rows;
            let f_step = res_meta?;
            let meta_dev = self.mtp_meta.dev.as_ptr::<i32>();
            let seal = self.cfg.kv_dtype.is_sealkv();
            for j in 1..draft_k {
                if seal || j == 1 {
                    for (&slot, &p1) in slots.iter().zip(step1_positions) {
                        self.capture_cache_undo(slot, p1 + j - 1, 1, true)?;
                    }
                }
                if j == 1 {
                    k!(zf_mtp_set_tokens(meta_dev, step_toks_d, c as i32, st));
                } else {
                    k!(zf_mtp_advance_meta(meta_dev, step_toks_d, c as i32, self.mtp_window_blocks as i32, st));
                }
                let step_ids = unsafe { draft_ids_d.add(j * k) };
                let step_probs = unsafe { draft_probs_d.add(j * k) };
                let step_col = unsafe { draft_toks_d.add(j) };
                let step_unif = unsafe { unif_base.add(j * c) };
                if let Some((nt, kk, ptids, ptvals)) = fused_lm_topk {
                    self.mtp_forward_inner(&f_step, false, Some((nt, kk, ptids, ptvals)))?;
                    k!(zf_tile_topk_merge_sample_remap_batch(
                        ptids, ptvals, c as i32, n_tiles_fused as i32, k as i32, prefix_cap, tail_start,
                        temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, step_unif,
                        step_ids, step_probs, out_seq_stride, step_toks_d, step_col, draft_tok_stride, st
                    ));
                } else {
                    self.mtp_forward_inner(&f_step, false, None)?;
                    k!(zf_topk_tiled_indexed(
                        logits, v as i32, ptr::null(), c as i32, v as i32, n_tile_logits as i32, k as i32, tids, tvals, st
                    ));
                    k!(zf_tile_topk_merge_sample_remap_batch(
                        tids, tvals, c as i32, n_tiles_logits as i32, k as i32, prefix_cap, tail_start,
                        temp_ptr, top_p_ptr, min_p_ptr, top_k_ptr, step_unif,
                        step_ids, step_probs, out_seq_stride, step_toks_d, step_col, draft_tok_stride, st
                    ));
                }
            }
            self.mtp_rows_out.clear();
            self.mtp_rows_out.extend(0..c);
            self.n_draft_rows = c;
        }

        for &slot in &slots {
            self.rollback_cache_undo(slot, 0, true)?;
        }
        {
            let bufs = self.mtp_batch_spec_bufs.as_mut().unwrap();
            unsafe {
                self.stream.d2h(
                    bufs.draft_toks_h.as_ptr().cast(),
                    bufs.draft_toks_d.ptr(),
                    c * MAX_MTP_BATCH_DRAFT_K * 4,
                )?;
            }
        }
        self.stream.synchronize()?;
        self.meta.pending = false;
        self.mtp_meta.pending = false;
        self.s.ple_pending = false;
        self.block_tables_pending = false;
        self.gdn_buf_sel_pending = false;
        self.restore_meta_pending = false;
        self.soft_pending = false;
        self.undo_spans_pending.fill(false);

        let bufs = self.mtp_batch_spec_bufs.as_mut().unwrap();
        bufs.last_b = c;
        bufs.last_draft_k = draft_k;
        bufs.last_k = k;
        let host = bufs.draft_toks_h.as_slice();
        let mut out = Vec::with_capacity(c);
        for s in 0..c {
            let base = s * MAX_MTP_BATCH_DRAFT_K;
            out.push((0..draft_k).map(|j| host[base + j] as u32).collect());
        }
        Ok(out)
    }

    /// Mission #40: Single-launch CUDA-graphed batched lossless Leviathan/Chen stochastic MTP
    /// verify for Harbor `B = 1..=8` (uniform or heterogeneous `mtp_adaptive` lengths).
    /// Captures trunk + (raw cuBLASLt FP8 `lm_head` -> `zf_topk_tiled_scaled` `r4`/`r2`, or
    /// `zf_topk_tiled_indexed`) + `zf_tile_topk_merge_mtp_verify_batch` against GPU-resident
    /// `MtpBatchSpecGpuBufs` and returns `(ForwardOut, Vec<(acc, bonus)>)` via a single `8 * B`-byte D2H.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mtp_verify_sampled_batch(
        &mut self,
        seqs: &[StepSeq<'_>],
        opts: &StepOptions,
        params: &crate::sampling::SamplingParams,
        k: usize,
        eff_top_k: usize,
        eos: u32,
        u_acc_per_seq: &[&[f32]],
        u_res_per_seq: &[&[f32]],
    ) -> Result<(ForwardOut, Vec<(usize, u32)>)> {
        let c = seqs.len();
        ensure!(c >= 1 && c <= MAX_MTP_BATCH_B, "mtp_verify_sampled_batch c={c} out of 1..={MAX_MTP_BATCH_B}");
        ensure!(u_acc_per_seq.len() == c && u_res_per_seq.len() == c, "mtp_verify_sampled_batch uniforms length mismatch");
        ensure!(k >= 1 && k <= MAX_MTP_SPEC_TOPK, "mtp_verify_sampled_batch k={k} out of 1..={MAX_MTP_SPEC_TOPK}");
        let max_loops = self.loop_cfg.as_ref().map_or(1, |l| l.max_loops);
        ensure!(
            opts.num_loops.clamp(1, max_loops) == 1 && opts.halt_mode == HaltMode::Off,
            "mtp_verify_sampled_batch requires single-pass HaltMode::Off"
        );
        let (last_b, last_draft_k, draft_k_stride) = {
            let bufs = self
                .mtp_batch_spec_bufs
                .as_ref()
                .context("mtp_verify_sampled_batch requires preceding mtp_extend_and_draft_sampled_batch")?;
            (bufs.last_b, bufs.last_draft_k, bufs.last_k)
        };
        ensure!(last_b == c, "mtp_verify_sampled_batch c={c} != last_b={last_b}");
        for s in 0..c {
            let t_s = seqs[s].tokens.len();
            ensure!(t_s >= 2 && t_s <= MAX_MTP_BATCH_DRAFT_K + 1, "mtp_verify_sampled_batch seq {s} len {t_s} out of range");
            let dk_s = t_s - 1;
            ensure!(dk_s <= last_draft_k, "mtp_verify_sampled_batch seq {s} draft_k={dk_s} > last_draft_k={last_draft_k}");
            ensure!(u_acc_per_seq[s].len() >= dk_s && u_res_per_seq[s].len() >= t_s, "mtp_verify_sampled_batch seq {s} uniforms too short");
        }

        self.prefix_lens.fill(0);
        let mut f = self.fill_meta(
            false,
            seqs.iter().map(|s| (s.slot, s.tokens, s.start_pos, true, None)),
        )?;
        self.upload_ple(seqs, f.t)?;
        let all_chat_slots = seqs.iter().all(|s| s.slot < self.cfg.max_seqs);
        f.save_spec_prefixes = all_chat_slots
            && f.max_len > 1
            && f.max_len <= self.cfg.spec_draft + 1
            && f.rows == f.t
            && self.exact_spec_prefixes(1, HaltMode::Off);
        f.gdn_replay_ssm = f.save_spec_prefixes
            && self.gdn_replay_ssm_active()
            && f.b <= 4
            && f.max_len <= 8
            && self.slots.n_linear == self.gdn_ssm.len();
        if self.gdn_ring_cap > 0 {
            let mut slots_lens = [(0usize, 0usize); MAX_MTP_BATCH_B];
            for (i, s) in seqs.iter().enumerate() {
                slots_lens[i] = (s.slot, s.tokens.len());
            }
            self.prepare_gdn_replay_for_step(&slots_lens[..c], f.gdn_replay_ssm)?;
        }
        for seq in seqs {
            if seq.slot < self.cfg.max_seqs {
                if !self.trunk_undo[seq.slot].snapshot {
                    self.trunk_undo[seq.slot].clear();
                }
                if f.save_spec_prefixes || self.trunk_undo[seq.slot].snapshot {
                    self.capture_cache_undo(seq.slot, seq.start_pos, seq.tokens.len(), false)?;
                }
            }
        }

        let vocab = self.arch.vocab_size;
        let n_tile_v = 4096usize;
        let n_tiles_v = vocab.div_ceil(n_tile_v);
        ensure!(n_tiles_v <= 512, "vocab {vocab} exceeds 512 tile-topk merge cap");
        self.post.ensure_tile_topk(f.t, n_tiles_v, k)?;

        let mut row0s = Vec::with_capacity(c);
        {
            let bufs = self.mtp_batch_spec_bufs.as_mut().unwrap();
            let ro = bufs.row_offsets_h.as_mut_slice();
            let vm = bufs.verify_meta_h.as_mut_slice();
            let mut off = 0usize;
            for s in 0..c {
                ro[s] = off as i32;
                row0s.push(off);
                let t_s = seqs[s].tokens.len();
                let dk_s = t_s - 1;
                let mut meta = ffi::ZfMtpVerifyMeta {
                    temperature: params.temperature,
                    top_p: params.top_p,
                    min_p: params.min_p,
                    top_k: eff_top_k as i32,
                    eos_id: eos as i32,
                    draft_k: dk_s as i32,
                    flags: if self.opt_block_verify { ffi::ZF_MTP_VERIFY_FLAG_OPT_BLOCK } else { 0 },
                    _pad1: 0,
                    u_acc: [0.0f32; 16],
                    u_res: [0.0f32; 16],
                };
                meta.u_acc[..dk_s].copy_from_slice(&u_acc_per_seq[s][..dk_s]);
                meta.u_res[..t_s].copy_from_slice(&u_res_per_seq[s][..t_s]);
                vm[s] = meta;
                off += t_s;
            }
            ro[c] = off as i32;
            unsafe {
                self.stream.h2d_batch(&[
                    (bufs.row_offsets_d.ptr(), bufs.row_offsets_h.as_ptr().cast(), (c + 1) * 4),
                    (
                        bufs.verify_meta_d.ptr(),
                        bufs.verify_meta_h.as_ptr().cast(),
                        c * std::mem::size_of::<ffi::ZfMtpVerifyMeta>(),
                    ),
                ])?;
            }
        }

        let prof = std::env::var("ZINFER_PROFILE").map_or(false, |v| v == "1");
        let use_fp8_scaled_topk = !prof
            && self.fp8_scaled_topk_enabled
            && self.fp8_blas.is_some()
            && self.ncm.is_none()
            && self.w.lm_head.delta.is_none()
            && Self::fp8_scaled_topk_verify_allowed_with_max(
                self.w.lm_head.qtype,
                f.t,
                vocab,
                self.w.lm_head.k,
                k,
                self.fp8_scaled_topk_max_rows,
            )
            && f.t * 4 <= self.s.x_fp8_scales.bytes()
            && f.t * self.w.lm_head.k <= self.s.x_fp8.bytes();
        let graphable = Self::forward_graphable(
            prof,
            false,
            self.cfg.cuda_graphs,
            self.expert_stage.is_some(),
            f.b,
            f.t,
            f.max_len,
            f.save_spec_prefixes,
            false,
            !f.pos_3d.is_null(),
            f.n_mm,
        ) && self.workspace.is_none()
            && self.loopres.is_none()
            && self.ncm.is_none()
            && !self.graph_oom_disabled;
        let tile_ids_ptr = self.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>() as usize;
        let launch_verify = |eng: &Self| -> Result<()> {
            let st = eng.stream.raw();
            let tids = eng.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>();
            let tvals = eng.post.tile_topk_vals.as_ref().unwrap().as_ptr::<f32>();
            let bufs = eng.mtp_batch_spec_bufs.as_ref().unwrap();
            if use_fp8_scaled_topk {
                eng.launch_trunk_inner(&f, 1, HaltMode::Off, true)?;
                eng.lm_head_fp8_raw_from_mixed(&eng.w.lm_head, eng.s.logits.as_ptr(), f.t)?;
                k!(zf_topk_tiled_scaled(
                    eng.s.logits.as_ptr(), vocab as i32, ptr::null(), f.t as i32, vocab as i32,
                    n_tile_v as i32, k as i32,
                    eng.s.x_fp8_scales.as_ptr(), eng.w.lm_head.zf().scales.cast(),
                    tids, tvals, st
                ));
            } else {
                eng.launch_trunk(&f, 1, HaltMode::Off)?;
                k!(zf_topk_tiled_indexed(
                    eng.s.logits.as_ptr(), vocab as i32, ptr::null(), f.t as i32, vocab as i32,
                    n_tile_v as i32, k as i32, tids, tvals, st
                ));
            }
            k!(zf_tile_topk_merge_mtp_verify_batch(
                tids, tvals, c as i32, bufs.row_offsets_d.as_ptr(), f.max_len as i32,
                n_tiles_v as i32, k as i32,
                bufs.draft_toks_d.as_ptr(), bufs.draft_ids_d.as_ptr(), bufs.draft_probs_d.as_ptr(),
                MAX_MTP_BATCH_DRAFT_K as i32, draft_k_stride as i32,
                bufs.verify_meta_d.as_ptr(), bufs.verify_out_d.as_ptr(), st
            ));
            Ok(())
        };
        if graphable {
            let use_qsa_mt_attn = Self::qsa_mt_attn_allowed(
                self.qsa_mt_attn_mode,
                f.b,
                f.t,
                f.use_select,
                0,
                f.max_pos.saturating_add(1),
            );
            let key = MtpBatchVerifyGraphKey {
                b: c as u8,
                t: f.t,
                max_rows_per_seq: f.max_len as u8,
                use_select: f.use_select,
                use_qsa_mt_attn,
                save_spec_prefixes: f.save_spec_prefixes,
                gdn_replay_ssm: f.gdn_replay_ssm,
                k: k as u8,
                n_tile: n_tile_v as u16,
                draft_seq_tok_stride: MAX_MTP_BATCH_DRAFT_K as u8,
                draft_k_stride: draft_k_stride as u8,
                use_fp8_scaled_topk,
                tile_ids_ptr,
            };
            if let Some(g) = self.mtp_batch_verify_graphs.get(&key) {
                g.launch(&self.stream)?;
            } else {
                match self.capture_or_eager("mtp_verify_sampled_batch", launch_verify)? {
                    GraphCaptureOutcome::Captured(g) => {
                        self.mtp_batch_verify_graphs.insert(key, g);
                        self.mtp_batch_verify_graphs[&key].launch(&self.stream)?;
                    }
                    GraphCaptureOutcome::EagerFallback => {}
                }
            }
        } else {
            launch_verify(self)?;
        }

        {
            let bufs = self.mtp_batch_spec_bufs.as_mut().unwrap();
            unsafe {
                self.stream.d2h(bufs.verify_out_h.as_ptr().cast(), bufs.verify_out_d.ptr(), 8 * c)?;
            }
        }
        self.stream.synchronize()?;
        self.meta.pending = false;
        self.mtp_meta.pending = false;
        self.s.ple_pending = false;
        self.block_tables_pending = false;
        self.gdn_buf_sel_pending = false;
        self.gdn_ring_len_pending = false;
        self.restore_meta_pending = false;
        self.soft_pending = false;
        self.undo_spans_pending.fill(false);

        if f.save_spec_prefixes {
            self.prefix_gdn_layers = self.slots.n_linear;
            self.prefix_kv_layers = self.slots.n_full;
            if f.gdn_replay_ssm {
                let mut slots_lens = [(0usize, 0usize); 4];
                for (i, s) in seqs.iter().enumerate() {
                    self.prefix_lens[s.slot] = s.tokens.len();
                    slots_lens[i] = (s.slot, s.tokens.len());
                }
                self.record_gdn_replay_verify_slots(&slots_lens[..c])?;
            } else {
                let flip_pp = self.gdn_pingpong && self.prefix_gdn_layers == self.gdn_ssm.len();
                for s in seqs {
                    self.prefix_lens[s.slot] = s.tokens.len();
                    if flip_pp {
                        self.gdn_buf_sel_host.as_mut_slice()[s.slot] ^= 1;
                        self.gdn_buf_sel_dirty = true;
                    }
                }
            }
        }
        self.n_logit_rows = f.rows;
        self.last_main_t = f.t;

        let out_h = self.mtp_batch_spec_bufs.as_ref().unwrap().verify_out_h.as_slice();
        let mut outcomes = Vec::with_capacity(c);
        for s in 0..c {
            let dk_s = seqs[s].tokens.len() - 1;
            let acc = (out_h[2 * s] as usize).min(dk_s);
            let bonus = out_h[2 * s + 1] as u32;
            outcomes.push((acc, bonus));
        }
        let pass_counts = seqs.iter().map(|s| fixed_pass_counts(s.tokens.len(), 1)).collect();
        Ok((
            ForwardOut {
                logit_row0: row0s.clone(),
                token_row0: row0s,
                pass_counts,
            },
            outcomes,
        ))
    }

    fn mtp_forward(&mut self, f: &Fwd, from_main: bool) -> Result<()> {
        self.mtp_forward_inner(f, from_main, None)
    }

    fn mtp_forward_inner(
        &mut self,
        f: &Fwd,
        from_main: bool,
        lm_topk: Option<(usize, usize, *mut i32, *mut f32)>,
    ) -> Result<()> {
        if self.cfg.cuda_graphs && !self.graph_oom_disabled && f.max_len <= 8 && f.t <= 128 && f.pos_3d.is_null() && f.n_mm == 0 {
            let (topk_k, n_tile, tile_ids_ptr) = match lm_topk {
                Some((nt, kk, tids, _)) => (kk as u8, nt as u16, tids as usize),
                None => (0, 0, 0),
            };
            let key = MtpGraphKey {
                b: f.b,
                t: f.t,
                from_main,
                use_select: f.use_select,
                multi_tok: f.max_len > 1,
                topk_k,
                n_tile,
                tile_ids_ptr,
            };
            if let Some(g) = self.mtp_graphs.get(&key) {
                return g.launch(&self.stream);
            }
            let eager_first = from_main && f.b > 1 && f.t != f.b;
            let capture = if eager_first {
                let h = self.mtp_graph_hits.entry(key).or_insert(0);
                *h += 1;
                *h >= 3
            } else {
                true
            };
            if capture {
                return match self.capture_or_eager("mtp_forward", |eng| eng.mtp_gather_launch(f, from_main, lm_topk))? {
                    GraphCaptureOutcome::Captured(g) => {
                        self.mtp_graphs.insert(key, g);
                        self.mtp_graphs[&key].launch(&self.stream)
                    }
                    GraphCaptureOutcome::EagerFallback => Ok(()),
                };
            }
        }
        self.mtp_gather_launch(f, from_main, lm_topk)
    }

    fn mtp_gather_launch(
        &self,
        f: &Fwd,
        from_main: bool,
        lm_topk: Option<(usize, usize, *mut i32, *mut f32)>,
    ) -> Result<()> {
        let hcd = self.arch.hc_dim() as i32;
        let src = if from_main { &self.s.res } else { &self.s.mtp_res };
        k!(zf_gather_rows(src.as_ptr(), hcd, f.src_rows, f.t as i32, hcd, self.s.mtp_h.as_ptr(), hcd, self.stream.raw()));
        self.mtp_launch(f, lm_topk)
    }

    fn select_mtp_lm_head(&self, rows: usize) -> &DeviceLinear {
        if let Some(dl) = self.w.draft_lm_head_bf16.as_ref().filter(|l| l.qtype == ffi::ZF_Q_NVFP4) {
            dl
        } else if rows <= 4 {
            self.w.draft_lm_head.as_ref().or(self.w.draft_lm_head_bf16.as_ref()).unwrap_or(&self.w.lm_head)
        } else {
            self.w.draft_lm_head_bf16.as_ref().unwrap_or(&self.w.lm_head)
        }
    }

    /// MTP head over `s.mtp_h` rows: `[pre_fc_norm_embedding(e) ; pre_fc_norm_hidden(h)]` -> per-stream
    /// `fc_embedding(e) + fc_hidden(h_c)` -> QSA layer -> MTP head mixer -> LM head (draft logits).
    fn mtp_launch(&self, f: &Fwd, lm_topk: Option<(usize, usize, *mut i32, *mut f32)>) -> Result<()> {
        let mw = self.w.mtp.as_ref().expect("mtp weights");
        let a = &self.arch;
        let s = &self.s;
        let st = self.stream.raw();
        let (d, hc, hcd, t) = (a.hidden_size, a.hc_count, a.hc_dim(), f.t);
        self.embed_tokens(f.tokens, t, 1, s.mtp_e.as_ptr())?;
        if f.n_mm > 0 {
            k!(zf_scatter_mm_embeds_bf16(f.mm_embeds, f.mm_rows, f.n_mm as i32, d as i32, 1, s.mtp_e.as_ptr(), st));
        }
        let emb_nvfp4 = mw.fc_embedding.qtype == ffi::ZF_Q_NVFP4
            && self.fp8_blas.is_some()
            && (d & 511) == 0
            && d <= 4096
            && t * (d / 2) <= s.x_fp8.bytes();
        if emb_nvfp4 {
            let y_opt = if mw.fc_embedding.delta.is_some() { s.mtp_e.as_ptr() } else { ptr::null_mut() };
            k!(zf_rmsnorm_nvfp4(
                s.mtp_e.as_ptr(),
                d as i32,
                mw.norm_embedding.ptr(),
                1.0,
                t as i32,
                d as i32,
                a.rms_eps,
                y_opt,
                d as i32,
                s.x_fp8.as_ptr(),
                s.x_nvfp4_sf.as_ptr(),
                st
            ));
            let handle = self.fp8_blas.as_ref().unwrap().raw();
            k!(zf_nvfp4_linear_prequant(
                handle,
                s.x_fp8.as_ptr(),
                s.x_nvfp4_sf.as_ptr(),
                mw.fc_embedding.zf(),
                s.mtp_fe.as_ptr(),
                d as i32,
                t as i32,
                st
            ));
            self.apply_dora_delta(s.mtp_e.as_ptr(), d, None, &mw.fc_embedding, s.mtp_fe.as_ptr(), d, t)?;
        } else {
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
            self.linear(s.mtp_e.as_ptr(), d, &mw.fc_embedding, s.mtp_fe.as_ptr(), d, t)?;
        }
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
        self.linear(s.mtp_hn.as_ptr(), d, &mw.fc_hidden, s.mtp_res.as_ptr(), d, t * hc)?;
        k!(zf_hc_broadcast_add(s.mtp_res.as_ptr(), s.mtp_fe.as_ptr(), d as i32, 1.0, t as i32, hc as i32, d as i32, st));
        let kv = self.slots.mtp_kv_layer().context("MTP without a KV cache layer")?;
        self.layer(&mw.layer, s.mtp_res.as_ptr(), f, None, Some(kv), KvRoundMode::Commit, (ptr::null(), ptr::null()))?;
        let lm = self.select_mtp_lm_head(f.rows);
        if let Some((n_tile, k, tids, tvals)) = lm_topk
            && self.fused_lm_topk_enabled
            && matches!(lm.qtype, ffi::ZF_Q_NVFP4 | ffi::ZF_Q_FP8)
            && Self::fused_lm_head_tile_topk_allowed(lm.qtype, f.rows, k)
            && lm.k == 2048
            && lm.delta.is_none()
        {
            let _ = self.head_mixed_only(s.mtp_res.as_ptr(), f.logit_rows, f.rows, f.t, &mw.head)?;
            if lm.qtype == ffi::ZF_Q_NVFP4 {
                k!(zf_nvfp4_lm_head_tile_topk(
                    s.mixed.as_ptr(),
                    d as i32,
                    lm.zf(),
                    f.rows as i32,
                    lm.n as i32,
                    lm.n as i32,
                    lm.n as i32,
                    n_tile as i32,
                    k as i32,
                    tids,
                    tvals,
                    st
                ));
            } else {
                k!(zf_fp8_lm_head_tile_topk(
                    s.mixed.as_ptr(),
                    d as i32,
                    lm.zf(),
                    f.rows as i32,
                    lm.n as i32,
                    n_tile as i32,
                    k as i32,
                    tids,
                    tvals,
                    st
                ));
            }
            return Ok(());
        }
        self.head_with_lm(s.mtp_res.as_ptr(), f.logit_rows, f.rows, f.t, &mw.head, lm, s.draft_logits.as_ptr())
    }
    /// Penalties, grammar masks and the requested fetch for logits rows (main or draft).
    pub fn process(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
        self.process_inner(src, reqs, false)
    }

    fn stage_post_row_ids(&mut self, reqs: &[RowRequest<'_>]) -> Result<()> {
        let m = reqs.len();
        let rids = self.post.row_ids.as_mut().unwrap();
        {
            let h = rids.0.as_mut_slice();
            for (i, r) in reqs.iter().enumerate() {
                h[i] = r.row as i32;
            }
        }
        unsafe { self.stream.h2d(rids.1.ptr(), rids.0.as_ptr().cast(), m * 4) }
    }

    fn process_inner(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>], row_ids_staged: bool) -> Result<Vec<RowResult>> {
        let is_draft = matches!(src, LogitsSource::Draft);
        let v = if is_draft { self.w.draft_vocab } else { self.arch.vocab_size };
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
        let m = reqs.len();
        let st = self.stream.raw();
        let words = v.div_ceil(32);
        let max_pen = reqs.iter().map(|r| r.penalties.len()).max().unwrap_or(0);
        let any_mask = reqs.iter().any(|r| r.mask.is_some());
        if is_draft && v != self.arch.vocab_size {
            ensure!(max_pen == 0 && !any_mask, "pruned draft vocab does not support penalties or grammar masks");
        }
        self.post.ensure(m, max_pen, words, any_mask)?;
        let contiguous = m == n_rows && reqs.iter().enumerate().all(|(i, r)| r.row == i);
        if !contiguous && !row_ids_staged {
            self.stage_post_row_ids(reqs)?;
        }
        let pb = &mut self.post;
        let row_ids_ptr: *const i32 = if contiguous {
            ptr::null()
        } else {
            pb.row_ids.as_ref().unwrap().1.as_ptr()
        };
        if max_pen > 0 {
            let (ids, mul, add) = (pb.pen_ids.as_mut().unwrap(), pb.pen_mul.as_mut().unwrap(), pb.pen_add.as_mut().unwrap());
            let (hi, hm, ha) = (ids.0.as_mut_slice(), mul.0.as_mut_slice(), add.0.as_mut_slice());
            hi[..m * max_pen].fill(-1);
            for (i, r) in reqs.iter().enumerate() {
                for (j, p) in r.penalties.iter().enumerate() {
                    let PenaltyEntry { id, mul, add } = *p;
                    hi[i * max_pen + j] = id;
                    hm[i * max_pen + j] = mul;
                    ha[i * max_pen + j] = add;
                }
            }
            let n = m * max_pen;
            unsafe {
                self.stream.h2d_batch(&[
                    (ids.1.ptr(), ids.0.as_ptr().cast(), n * 4),
                    (mul.1.ptr(), mul.0.as_ptr().cast(), n * 4),
                    (add.1.ptr(), add.0.as_ptr().cast(), n * 4),
                ])?;
            }
            k!(zf_apply_token_penalties_indexed(
                logits,
                v as i32,
                row_ids_ptr,
                m as i32,
                ids.1.as_ptr(),
                mul.1.as_ptr(),
                add.1.as_ptr(),
                max_pen as i32,
                st
            ));
        }
        if any_mask {
            let mask_buf = pb.mask.as_mut().unwrap();
            let hm = mask_buf.0.as_mut_slice();
            hm[..m * words].fill(u32::MAX);
            for (i, r) in reqs.iter().enumerate() {
                if let Some(mask) = r.mask {
                    ensure!(mask.len() >= words, "grammar bitmask has {} words, expected {words}", mask.len());
                    hm[i * words..(i + 1) * words].copy_from_slice(&mask[..words]);
                }
            }
            unsafe { self.stream.h2d(mask_buf.1.ptr(), mask_buf.0.as_ptr().cast(), m * words * 4)? };
            k!(zf_apply_bitmask_indexed(logits, v as i32, row_ids_ptr, m as i32, v as i32, mask_buf.1.as_ptr(), words as i32, st));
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
        let n_tile = 4096usize;
        let n_tiles = v.div_ceil(n_tile);
        let use_tiled_topk = kmax > 0 && m <= 32 && v >= 32768 && kmax <= 32 && n_tiles <= 128;
        if use_tiled_topk {
            pb.ensure_tile_topk(m, n_tiles, kmax)?;
        }
        let tile_topk_ptrs = if use_tiled_topk {
            Some((
                pb.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>(),
                pb.tile_topk_vals.as_ref().unwrap().as_ptr::<f32>(),
            ))
        } else {
            None
        };
        let (oid, oval) = (pb.out_ids.as_mut().unwrap(), pb.out_vals.as_mut().unwrap());
        // Output layout (packed by request index 0..m): [argmax ids m][topk ids m*kmax][sampled m], [topk vals m*kmax].
        let o_top = m;
        let o_samp = m + m * kmax;
        if any_argmax {
            k!(zf_argmax_indexed(logits, v as i32, row_ids_ptr, m as i32, v as i32, oid.1.as_ptr(), ptr::null_mut(), st));
        }
        if kmax > 0 {
            if let Some((tids, tvals)) = tile_topk_ptrs {
                k!(zf_topk_tiled_indexed(logits, v as i32, row_ids_ptr, m as i32, v as i32, n_tile as i32, kmax as i32, tids, tvals, st));
                k!(zf_tile_topk_merge_final(tids, tvals, m as i32, n_tiles as i32, kmax as i32, oid.1.at::<i32>(o_top), oval.1.as_ptr(), st));
            } else {
                k!(zf_topk_indexed(logits, v as i32, row_ids_ptr, m as i32, v as i32, kmax as i32, oid.1.at::<i32>(o_top), oval.1.as_ptr(), st));
            }
        }
        if any_sample {
            let (pf, pi) = (pb.params_f.as_mut().unwrap(), pb.params_i.as_mut().unwrap());
            let (hf, hi) = (pf.0.as_mut_slice(), pi.0.as_mut_slice());
            // f32 params: [temperature | top_p | min_p | uniform] x m; i32: top_k x m.
            for (i, r) in reqs.iter().enumerate() {
                if let Fetch::Sample { temperature, top_p, min_p, top_k, uniform, .. } = r.fetch {
                    hf[i] = temperature;
                    hf[m + i] = top_p;
                    hf[2 * m + i] = min_p;
                    hf[3 * m + i] = uniform;
                    hi[i] = top_k as i32;
                } else {
                    hf[i] = 0.0;
                    hf[m + i] = 1.0;
                    hf[2 * m + i] = 0.0;
                    hf[3 * m + i] = 0.0;
                    hi[i] = 1;
                }
            }
            unsafe {
                self.stream.h2d_batch(&[
                    (pf.1.ptr(), pf.0.as_ptr().cast(), 4 * m * 4),
                    (pi.1.ptr(), pi.0.as_ptr().cast(), m * 4),
                ])?;
            }
            k!(zf_sample_topk(
                oid.1.at::<i32>(o_top),
                oval.1.as_ptr(),
                m as i32,
                kmax as i32,
                pf.1.as_ptr(),
                pf.1.at::<f32>(m),
                pf.1.at::<f32>(2 * m),
                pi.1.as_ptr(),
                pf.1.at::<f32>(3 * m),
                oid.1.at::<i32>(o_samp),
                st
            ));
        }
        unsafe {
            if any_argmax {
                self.stream.d2h(oid.0.as_ptr().cast(), oid.1.ptr(), m * 4)?;
            }
            if any_topk && kmax > 0 {
                self.stream.d2h(oid.0.as_ptr().add(o_top).cast(), oid.1.at::<i32>(o_top).cast(), m * kmax * 4)?;
                self.stream.d2h(oval.0.as_ptr().cast(), oval.1.ptr(), m * kmax * 4)?;
            }
            if any_sample {
                self.stream.d2h(oid.0.as_ptr().add(o_samp).cast(), oid.1.at::<i32>(o_samp).cast(), m * 4)?;
            }
        }
        self.stream.synchronize()?;
        self.meta.pending = false;
        self.mtp_meta.pending = false;
        self.s.ple_pending = false;
        self.block_tables_pending = false;
        self.gdn_buf_sel_pending = false;
        self.restore_meta_pending = false;
        self.soft_pending = false;
        self.undo_spans_pending.fill(false);
        if let Some(ncm) = &mut self.ncm {
            ncm.mark_synced();
        }
        let ids = oid.0.as_slice();
        let vals = oval.0.as_slice();
        let remap = |id: i32| -> u32 {
            if is_draft { self.w.remap_draft_id(id as u32) } else { id as u32 }
        };
        Ok(reqs
            .iter()
            .enumerate()
            .map(|(i, r)| match r.fetch {
                Fetch::Argmax => RowResult::Token(remap(ids[i])),
                Fetch::Sample { .. } => RowResult::Token(remap(ids[o_samp + i])),
                Fetch::TopK(k) => {
                    let base = i * kmax;
                    let k = k.min(kmax);
                    let cand: Vec<i32> = ids[o_top + base..o_top + base + k]
                        .iter()
                        .copied()
                        .take_while(|&id| id >= 0)
                        .map(|id| remap(id) as i32)
                        .collect();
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

    pub fn ncm(&self) -> Option<&NcmSidecar> {
        self.ncm.as_ref()
    }

    pub fn ncm_mut(&mut self) -> Option<&mut NcmSidecar> {
        self.ncm.as_mut()
    }

    /// Copy `last_hidden` (`[n_logit_rows, hidden_size]`, captured inside `head_with_lm`) to host.
    /// Single-prefill Clef-2 decision forward: extracts all `last_hidden [T, hidden_size]` rows
    /// (skipping `lm_head` and decode) and scores all schema questions jointly via `DecisionHead`.
    pub fn run_decision(
        &mut self,
        slot: usize,
        encoded: &super::decision::EncodedRecord,
    ) -> Result<super::decision::DecisionOutput> {
        ensure!(self.decision.is_some(), "decision sidecar is not loaded (start zinfer with --decision-sidecar)");
        let seq_len = encoded.input_ids.len();
        let d = self.arch.hidden_size;
        ensure!(seq_len > 0 && seq_len <= self.cfg.max_seq_len, "decision input len {seq_len} out of 1..={}", self.cfg.max_seq_len);
        self.zero_recurrent(slot)?;
        let t_prefill = std::time::Instant::now();
        let mut all_hidden = vec![0.0f32; seq_len * d];
        let chunk_max = self.cfg.max_tokens;
        let mut pos = 0usize;
        while pos < seq_len {
            let end = (pos + chunk_max).min(seq_len);
            let chunk = &encoded.input_ids[pos..end];
            let seq = StepSeq {
                slot,
                tokens: chunk,
                start_pos: pos,
                prev: &encoded.input_ids[..pos],
                all_logits: false,
            };
            let f = self.fill_meta(false, [(slot, chunk, pos, false, None)].into_iter())?;
            self.upload_ple(&[seq], f.t)?;
            self.launch_trunk_inner(&f, 1, HaltMode::Off, true)?;
            let n_floats = chunk.len() * d;
            unsafe {
                self.stream.d2h(
                    all_hidden[pos * d..(pos + chunk.len()) * d].as_mut_ptr().cast(),
                    self.s.mixed.ptr(),
                    n_floats * 4,
                )?;
            }
            self.stream.synchronize()?;
            pos = end;
        }
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
        let t_head = std::time::Instant::now();
        let (head, lm_table) = self.decision.as_mut().expect("checked above");
        let logits = head.forward(&all_hidden, encoded, |tid| lm_table.row(tid), Some((&self.stream, &self.blas)))?;
        let head_ms = t_head.elapsed().as_secs_f64() * 1000.0;
        let answers = super::decision::format_systemone_answers(encoded, &logits);
        Ok(super::decision::DecisionOutput {
            answers,
            input_tokens: seq_len,
            prefill_ms,
            head_ms,
        })
    }

    pub fn has_embed_sidecar(&self) -> bool {
        self.embed_sidecar.is_some()
    }

    pub fn default_embed_mode_label(&self) -> &'static str {
        if self.embed_sidecar.is_some() {
            "sidecar"
        } else if self.ncm.is_some() {
            "concept"
        } else {
            "hidden_last"
        }
    }

    pub fn engine_meta(&self) -> crate::plugin::ZfEngineMeta {
        crate::plugin::ZfEngineMeta {
            struct_size: std::mem::size_of::<crate::plugin::ZfEngineMeta>() as u32,
            hidden_size: self.arch.hidden_size as i32,
            num_layers: self.arch.num_layers() as i32,
            num_q_heads: self.arch.num_q_heads as i32,
            num_kv_heads: self.arch.num_kv_heads as i32,
            vocab_size: self.arch.vocab_size as i32,
            d_concept: self.ncm.as_ref().map_or(0, NcmSidecar::d_concept) as i32,
            embed_dim: self.embed_sidecar.as_ref().map_or(0, |s| s.cfg.d_embed) as i32,
            has_ncm: i32::from(self.ncm.is_some()),
            has_decision: i32::from(self.decision.is_some()),
            has_embed_sidecar: i32::from(self.embed_sidecar.is_some()),
            kv_dtype: self.cfg.kv_dtype.code(),
            cuda_stream: self.stream.raw().cast(),
        }
    }

    pub fn load_plugin(&mut self, so_path: &std::path::Path, config_json: Option<&str>) -> Result<crate::plugin::PluginInfo> {
        let meta = self.engine_meta();
        self.plugins.load(so_path, config_json, meta)
    }

    pub fn list_plugins(&self) -> Vec<crate::plugin::PluginInfo> {
        self.plugins.list()
    }

    /// Upload chunked multimodal M-RoPE `pos_3d` and BF16 embeddings onto `Fwd` for a single
    /// zero-decode sequence slice `[pos, end)`.
    fn attach_mm_chunk(
        &mut self,
        f: &mut Fwd,
        mm: &super::mm::MultimodalInputs,
        pos: usize,
        len: usize,
    ) -> Result<()> {
        let end = pos + len;
        let mut pos_3d_chunk: Vec<[i32; 3]> = Vec::with_capacity(len);
        for p in pos..end {
            if let Some(&p3) = mm.pos_3d.get(p) {
                pos_3d_chunk.push(p3);
            } else {
                let adj = p as i32 + mm.rope_delta;
                pos_3d_chunk.push([adj, adj, adj]);
            }
        }
        let mut mm_rows_vec: Vec<i32> = Vec::new();
        let mut mm_embeds_vec: Vec<u16> = Vec::new();
        let d = mm.hidden_size;
        for sp in &mm.spans {
            let ov_start = sp.tok_start.max(pos);
            let ov_end = (sp.tok_start + sp.len).min(end);
            if ov_start < ov_end {
                for p in ov_start..ov_end {
                    let embed_row = sp.embed_row_offset + (p - sp.tok_start);
                    mm_rows_vec.push((p - pos) as i32);
                    mm_embeds_vec.extend_from_slice(&mm.embeds_bf16[embed_row * d..(embed_row + 1) * d]);
                }
            }
        }
        self.mm_bufs.ensure(len, mm_rows_vec.len(), d)?;
        if let Some((ref mut p_host, ref p_dev)) = self.mm_bufs.pos_3d {
            let slice = p_host.as_mut_slice();
            for (i, p3) in pos_3d_chunk.iter().enumerate() {
                slice[i * 3] = p3[0];
                slice[i * 3 + 1] = p3[1];
                slice[i * 3 + 2] = p3[2];
            }
            unsafe { self.stream.h2d(p_dev.ptr(), p_host.as_ptr().cast(), len * 3 * 4)? };
            f.pos_3d = p_dev.as_ptr();
        }
        if !mm_rows_vec.is_empty() {
            if let (Some((r_host, r_dev)), Some((e_host, e_dev))) =
                (self.mm_bufs.mm_rows.as_mut(), self.mm_bufs.mm_embeds.as_mut())
            {
                r_host.as_mut_slice()[..mm_rows_vec.len()].copy_from_slice(&mm_rows_vec);
                e_host.as_mut_slice()[..mm_embeds_vec.len()].copy_from_slice(&mm_embeds_vec);
                unsafe {
                    self.stream.h2d(r_dev.ptr(), r_host.as_ptr().cast(), mm_rows_vec.len() * 4)?;
                    self.stream.h2d(e_dev.ptr(), e_host.as_ptr().cast(), mm_embeds_vec.len() * 2)?;
                }
                f.mm_rows = r_dev.as_ptr();
                f.mm_embeds = e_dev.as_ptr();
                f.n_mm = mm_rows_vec.len();
            }
        }
        Ok(())
    }

    /// Core Zero-Decode Spotlight runner. Returns `(SpotlightOutput, optional final hidden row,
    /// last hidden_rows count, live scores device buffer)` so `StateProbe` and C ABI plugins can
    /// read zero-copy GPU device pointers (`hidden_dev`, `spotlight_scores_dev`) in ONE pass.
    fn run_spotlight_inner(
        &mut self,
        slot: usize,
        req: &super::spotlight::SpotlightRequest,
        capture_final_hidden: bool,
    ) -> Result<(super::spotlight::SpotlightOutput, Option<Vec<f32>>, usize, DeviceBuffer)> {
        use super::spotlight::*;
        let ctx_total = req.context_ids.len();
        let ctx_start = req.ctx_start;
        let ctx_end = req.ctx_end;
        ensure!(ctx_end > ctx_start && ctx_end <= ctx_total, "invalid spotlight context range [{ctx_start}, {ctx_end}) / {ctx_total}");
        let ctx_len = ctx_end - ctx_start;
        let max_q_len = req.queries.iter().map(|q| q.token_ids.len()).max().unwrap_or(0);
        ensure!(
            ctx_total + max_q_len <= self.cfg.max_seq_len,
            "spotlight len {} exceeds engine max_seq_len {}",
            ctx_total + max_q_len,
            self.cfg.max_seq_len
        );

        let stop_layer = req.depth.resolve_stop_layer(&self.arch);
        let skip_stop_tail = !capture_final_hidden;
        let profile = req.custom_profile.as_ref().unwrap_or(&self.spotlight_profile);
        let layer_weights = profile.normalized_layer_weights(&self.arch, stop_layer, req.signal.attn_scale());
        let qsa_weights = profile.normalized_qsa_weights(&self.arch, stop_layer, req.signal.qsa_scale());

        let mut attn_weights_dev: HashMap<usize, DeviceBuffer> = HashMap::with_capacity(layer_weights.len());
        for (&l, w) in &layer_weights {
            let db = DeviceBuffer::from_slice(w)?;
            attn_weights_dev.insert(l, db);
        }

        // 1. Prefill the shared context ONCE through layers 0..=stop_layer.
        let t_prefill = std::time::Instant::now();
        self.zero_recurrent(slot)?;
        let chunk_max = self.cfg.max_tokens;
        let mut pos = 0usize;
        while pos < ctx_total {
            let end = (pos + chunk_max).min(ctx_total);
            let chunk = &req.context_ids[pos..end];
            let seq = StepSeq {
                slot,
                tokens: chunk,
                start_pos: pos,
                prev: &req.context_ids[..pos],
                all_logits: false,
            };
            let mut f = self.fill_meta(false, [(slot, chunk, pos, false, None)].into_iter())?;
            if let Some(ref mm) = req.mm {
                self.attach_mm_chunk(&mut f, mm, pos, chunk.len())?;
            }
            self.upload_ple(&[seq], f.t)?;
            self.launch_trunk_with_zero_decode(&f, 1, HaltMode::Off, true, Some(stop_layer), None, skip_stop_tail)?;
            pos = end;
        }
        self.stream.synchronize()?;
        let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;

        // If multiple queries share this context, snapshot the slot's recurrent/tail state once at `ctx_total`.
        let ctx_snap = if req.queries.len() > 1 {
            let snap = DeviceBuffer::alloc(self.slot_state_bytes.max(4))?;
            self.slot_to_dev(slot, snap.as_ptr())?;
            self.stream.synchronize()?;
            Some(snap)
        } else {
            None
        };

        // 2. Run each query suffix and extract dense Spotlight attention + optional QSA scores.
        let t_score = std::time::Instant::now();
        let out_scores_dev = DeviceBuffer::alloc(ctx_len * 4)?;
        let mut query_scores = Vec::with_capacity(req.queries.len());
        let mut query_raw_scores = Vec::with_capacity(req.queries.len());
        let mut vision_heatmaps = Vec::with_capacity(req.queries.len());
        let mut all_token_scores = if req.return_token_scores { Some(Vec::with_capacity(req.queries.len())) } else { None };
        let mut per_head_out: Option<Vec<PerHeadLayerScores>> = None;
        let mut captured_hidden: Option<Vec<f32>> = None;
        let mut last_hidden_rows: usize = 0;
        let mut total_input_tokens = ctx_total;

        let active_full_layers: Vec<usize> = (0..=stop_layer)
            .filter(|&l| self.arch.kind(l) == LayerKind::Full)
            .collect();

        for (qi, q) in req.queries.iter().enumerate() {
            if qi > 0 {
                if let Some(ref snap) = ctx_snap {
                    self.dev_to_slot(snap.as_ptr(), slot)?;
                }
            }
            total_input_tokens += q.token_ids.len();
            out_scores_dev.memset(0, &self.stream)?;

            let mut per_head_dev_map = if req.return_per_head && qi == 0 {
                let mut m = std::collections::BTreeMap::new();
                for &l in &active_full_layers {
                    let buf = DeviceBuffer::zeroed(self.arch.num_q_heads * ctx_len * 4, &self.stream)?;
                    m.insert(l, buf);
                }
                Some(m)
            } else {
                None
            };

            let q_len = q.token_ids.len();
            let q_score_global = ctx_total + q.score_row_offset;
            let q_score_total = q_len.saturating_sub(q.score_row_offset).max(1);
            let mut full_prev = Vec::with_capacity(ctx_total + q_len);
            full_prev.extend_from_slice(&req.context_ids);
            full_prev.extend_from_slice(&q.token_ids);

            let mut q_off = 0usize;
            while q_off < q_len {
                let q_end = (q_off + chunk_max).min(q_len);
                let chunk = &q.token_ids[q_off..q_end];
                let chunk_pos = ctx_total + q_off;
                let seq = StepSeq {
                    slot,
                    tokens: chunk,
                    start_pos: chunk_pos,
                    prev: &full_prev[..chunk_pos],
                    all_logits: false,
                };
                let mut f = self.fill_meta(false, [(slot, chunk, chunk_pos, false, None)].into_iter())?;
                if let Some(ref mm) = req.mm {
                    self.attach_mm_chunk(&mut f, mm, chunk_pos, chunk.len())?;
                }
                self.upload_ple(&[seq], f.t)?;

                let chunk_end_pos = chunk_pos + chunk.len();
                if chunk_end_pos > q_score_global {
                    let q_row_start = q_score_global.saturating_sub(chunk_pos);
                    let n_q = chunk.len() - q_row_start;
                    let mut cap = SpotlightCapture {
                        slot,
                        chunk_start_pos: chunk_pos,
                        q_row_start,
                        n_q,
                        q_total: q_score_total,
                        ctx_start,
                        ctx_end,
                        stop_layer,
                        skip_stop_tail,
                        attn_weights_dev: &attn_weights_dev,
                        qsa_weights: &qsa_weights,
                        out_scores_dev: out_scores_dev.as_ptr(),
                        per_head_dev: per_head_dev_map.as_mut(),
                    };
                    self.launch_trunk_with_zero_decode(
                        &f,
                        1,
                        HaltMode::Off,
                        true,
                        Some(stop_layer),
                        Some(&mut cap),
                        skip_stop_tail,
                    )?;
                } else {
                    self.launch_trunk_with_zero_decode(
                        &f,
                        1,
                        HaltMode::Off,
                        true,
                        Some(stop_layer),
                        None,
                        skip_stop_tail,
                    )?;
                }

                if capture_final_hidden && qi == 0 && q_end == q_len {
                    let d = self.arch.hidden_size;
                    let mut h = vec![0.0f32; d];
                    let last_row_off = (chunk.len() - 1) * d;
                    unsafe {
                        self.stream.d2h(h.as_mut_ptr().cast(), self.s.mixed.at::<f32>(last_row_off).cast(), d * 4)?;
                    }
                    last_hidden_rows = chunk.len();
                    captured_hidden = Some(h);
                }
                q_off = q_end;
            }

            let mut tok_scores = vec![0.0f32; ctx_len];
            unsafe {
                self.stream.d2h(tok_scores.as_mut_ptr().cast(), out_scores_dev.ptr(), ctx_len * 4)?;
            }
            self.stream.synchronize()?;

            let raw_spans = pool_all_spans(&tok_scores, ctx_start, &req.spans, req.pool);
            let norm_spans = normalize_scores(&raw_spans);
            let vis_maps: Vec<VisionHeatmap> = req
                .vision_grids
                .iter()
                .map(|g| build_vision_heatmap(&tok_scores, ctx_start, g, req.top_k_vision_points))
                .collect();

            if let Some(ref ph_map) = per_head_dev_map {
                let mut ph_vec = Vec::with_capacity(ph_map.len());
                let hq = self.arch.num_q_heads;
                for (&l, buf) in ph_map {
                    let mut flat = vec![0.0f32; hq * ctx_len];
                    unsafe {
                        self.stream.d2h(flat.as_mut_ptr().cast(), buf.ptr(), flat.len() * 4)?;
                    }
                    self.stream.synchronize()?;
                    let mut head_span_scores = Vec::with_capacity(hq);
                    for h in 0..hq {
                        let hs = &flat[h * ctx_len..(h + 1) * ctx_len];
                        head_span_scores.push(pool_all_spans(hs, ctx_start, &req.spans, req.pool));
                    }
                    ph_vec.push(PerHeadLayerScores { layer: l, num_heads: hq, head_span_scores });
                }
                per_head_out = Some(ph_vec);
            }

            query_raw_scores.push(raw_spans);
            query_scores.push(norm_spans);
            vision_heatmaps.push(vis_maps);
            if let Some(ref mut ts) = all_token_scores {
                ts.push(tok_scores);
            }
        }
        let score_ms = t_score.elapsed().as_secs_f64() * 1000.0;

        let folded = req.fold_budget_tokens.map(|budget| {
            let mut max_scores = vec![0.0f32; req.spans.len()];
            for qs in &query_scores {
                for (i, &v) in qs.iter().enumerate() {
                    if v > max_scores[i] {
                        max_scores[i] = v;
                    }
                }
            }
            fold_spans_to_budget(&req.spans, &max_scores, budget, req.context_lines)
        });

        Ok((
            SpotlightOutput {
                query_scores,
                query_raw_scores,
                vision_heatmaps,
                folded,
                token_scores: all_token_scores,
                per_head_scores: per_head_out,
                layers_run: stop_layer + 1,
                total_layers: self.arch.num_layers(),
                input_tokens: total_input_tokens,
                context_tokens: ctx_len,
                prefill_ms,
                score_ms,
            },
            captured_hidden,
            last_hidden_rows,
            out_scores_dev,
        ))
    }

    pub fn run_spotlight(
        &mut self,
        slot: usize,
        req: &super::spotlight::SpotlightRequest,
    ) -> Result<super::spotlight::SpotlightOutput> {
        let (out, _, _, _) = self.run_spotlight_inner(slot, req, false)?;
        Ok(out)
    }

    /// Invoke one loaded C ABI plugin directly on `slot` with zero-copy GPU pointers (`hidden_dev`,
    /// `spotlight_scores_dev`, `cuda_stream`) and optional Spotlight / Embedding / NCM signals.
    pub fn run_plugin(
        &mut self,
        slot: usize,
        req: &crate::plugin::PluginInvokeRequest,
    ) -> Result<crate::plugin::PluginInvokeOutput> {
        use crate::plugin::*;
        let pinfo = self
            .plugins
            .get_info(&req.plugin_name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("plugin {:?} is not loaded", req.plugin_name))?;
        let need_hidden = req.include_hidden
            || req.include_embedding
            || (req.include_latent_signals && self.ncm.is_some())
            || (pinfo.caps & ZF_PLUGIN_CAP_HIDDEN_HOOK) != 0;

        let mut spotlight_out: Option<super::spotlight::SpotlightOutput> = None;
        let mut scores_dev_holder: Option<DeviceBuffer> = None;
        let hidden_row: Option<Vec<f32>>;
        let hidden_rows: usize;
        let stop_layer: usize;
        let prefill_ms: f64;

        if let Some(ref sreq_in) = req.spotlight {
            let mut sreq = sreq_in.clone();
            if let Some(sl) = req.explicit_stop_layer {
                sreq.depth = super::spotlight::SpotlightDepth::Layer(sl);
            } else if pinfo.preferred_stop_layer >= 0 && matches!(req.depth, super::spotlight::SpotlightDepth::Low) {
                sreq.depth = super::spotlight::SpotlightDepth::Layer(pinfo.preferred_stop_layer as usize);
            }
            stop_layer = sreq.depth.resolve_stop_layer(&self.arch);
            let (sout, h, hrows, sdev) = self.run_spotlight_inner(slot, &sreq, need_hidden)?;
            prefill_ms = sout.prefill_ms + sout.score_ms;
            hidden_row = h;
            hidden_rows = hrows;
            scores_dev_holder = Some(sdev);
            spotlight_out = Some(sout);
        } else {
            let sl = req
                .explicit_stop_layer
                .or_else(|| (pinfo.preferred_stop_layer >= 0).then_some(pinfo.preferred_stop_layer as usize))
                .unwrap_or_else(|| req.depth.resolve_stop_layer(&self.arch))
                .min(self.arch.num_layers().saturating_sub(1));
            stop_layer = sl;
            let t0 = std::time::Instant::now();
            let h = self.extract_pooled_hidden(slot, &req.context_ids, None, Some(sl), 1, req.embed_mode == super::spotlight::EmbedMode::HiddenMean)?;
            prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
            hidden_rows = req.context_ids.len() - ((req.context_ids.len().saturating_sub(1)) / self.cfg.max_tokens) * self.cfg.max_tokens;
            hidden_row = Some(h);
        }

        let mut emb_vec: Option<Vec<f32>> = None;
        let mut latent_sig: Option<super::spotlight::LatentActionabilitySignals> = None;
        if let Some(ref h) = hidden_row {
            if req.include_embedding {
                let (proj, proj_dim, _, space_id) = self.project_embeddings(h, 1, req.embed_mode)?;
                let (vec, _) = super::spotlight::finalize_embedding(
                    &proj[..proj_dim],
                    None,
                    &space_id,
                    false,
                    super::clipboard::ClipboardFormat::Q4rht,
                )?;
                emb_vec = Some(vec);
            }
            if req.include_latent_signals {
                if let Some(ref mut ncm) = self.ncm {
                    latent_sig = Some(ncm.probe_hidden_signals(h, slot, &self.stream, &self.blas)?);
                }
            }
        }

        let vision_c: Vec<ZfSpatialHotspot> = spotlight_out
            .as_ref()
            .and_then(|s| s.vision_heatmaps.first())
            .and_then(|v| v.first())
            .map(|hm| {
                hm.top_points
                    .iter()
                    .map(|pt| ZfSpatialHotspot {
                        x: pt.x,
                        y: pt.y,
                        box_xyxy: pt.box_xyxy,
                        row: pt.row as i32,
                        col: pt.col as i32,
                        score: pt.score,
                        raw_score: pt.raw_score,
                    })
                    .collect()
            })
            .unwrap_or_default();
        let params_c = req
            .params_json
            .as_deref()
            .and_then(|s| std::ffi::CString::new(s).ok());
        let span_scores_slice: &[f32] = spotlight_out
            .as_ref()
            .and_then(|s| s.query_scores.first())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let span_raw_slice: &[f32] = spotlight_out
            .as_ref()
            .and_then(|s| s.query_raw_scores.first())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let tok_scores_slice: &[f32] = spotlight_out
            .as_ref()
            .and_then(|s| s.token_scores.as_ref())
            .and_then(|v| v.first())
            .map(Vec::as_slice)
            .unwrap_or(&[]);

        let ctx = ZfPluginCtx {
            struct_size: std::mem::size_of::<ZfPluginCtx>() as u32,
            phase: ZF_PHASE_PLUGIN_CALL,
            slot: slot as i32,
            stop_layer: stop_layer as i32,
            layers_run: (stop_layer + 1) as i32,
            hidden_size: self.arch.hidden_size as i32,
            hidden_rows: hidden_rows as i32,
            hidden_dev: if need_hidden && hidden_rows > 0 { self.s.mixed.as_ptr::<f32>() as *const f32 } else { ptr::null() },
            hidden_host: hidden_row.as_ref().map_or(ptr::null(), Vec::as_ptr),
            ctx_len: spotlight_out.as_ref().map_or(0, |s| s.context_tokens) as i32,
            spotlight_scores_dev: scores_dev_holder.as_ref().map_or(ptr::null(), |b| b.as_ptr::<f32>() as *const f32),
            spotlight_scores_host: if tok_scores_slice.is_empty() { ptr::null() } else { tok_scores_slice.as_ptr() },
            n_spans: span_scores_slice.len() as i32,
            span_scores: if span_scores_slice.is_empty() { ptr::null() } else { span_scores_slice.as_ptr() },
            span_raw_scores: if span_raw_slice.is_empty() { ptr::null() } else { span_raw_slice.as_ptr() },
            n_vision_hotspots: vision_c.len() as i32,
            vision_hotspots: if vision_c.is_empty() { ptr::null() } else { vision_c.as_ptr() },
            has_latent_signals: i32::from(latent_sig.is_some()),
            latent_signals: latent_sig.as_ref().map_or_else(ZfLatentSignals::default, |ls| ZfLatentSignals {
                halt_logit: ls.halt_logit,
                halt_prob: ls.halt_prob,
                drift_energy: ls.drift_energy,
                surprise_energy: ls.surprise_energy,
                ebm_energy: ls.ebm_energy,
                cram_energy: ls.cram_energy,
            }),
            embed_dim: emb_vec.as_ref().map_or(0, Vec::len) as i32,
            embedding: emb_vec.as_ref().map_or(ptr::null(), Vec::as_ptr),
            cuda_stream: self.stream.raw().cast(),
            params_json: params_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
        };
        self.plugins.invoke(&req.plugin_name, &ctx, stop_layer + 1, prefill_ms)
    }

    /// Extract a single pooled FP32 hidden state (`[d_model]`) for `tokens`.
    /// When `num_loops >= 2` and `stop_layer.is_none()`, runs full `LoopRes` (`loopres_exit_attn`
    /// + Coda + `hc_pre` into `s.mixed`) for Brief 11 `RDR` (`R=2..4`) multi-hop queries.
    fn extract_pooled_hidden(
        &mut self,
        slot: usize,
        tokens: &[u32],
        mm: Option<&super::mm::MultimodalInputs>,
        stop_layer: Option<usize>,
        num_loops: usize,
        mean_pool: bool,
    ) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty() && tokens.len() <= self.cfg.max_seq_len, "embed input len {} out of range", tokens.len());
        self.zero_recurrent(slot)?;
        let d = self.arch.hidden_size;
        let chunk_max = self.cfg.max_tokens;
        let mut accum = vec![0.0f64; d];
        let mut last_row = vec![0.0f32; d];
        let mut pos = 0usize;
        while pos < tokens.len() {
            let end = (pos + chunk_max).min(tokens.len());
            let chunk = &tokens[pos..end];
            let seq = StepSeq { slot, tokens: chunk, start_pos: pos, prev: &tokens[..pos], all_logits: false };
            let mut f = self.fill_meta(false, [(slot, chunk, pos, false, None)].into_iter())?;
            if let Some(mm_in) = mm {
                self.attach_mm_chunk(&mut f, mm_in, pos, chunk.len())?;
            }
            self.upload_ple(&[seq], f.t)?;
            self.launch_trunk_with_zero_decode(&f, num_loops.max(1), HaltMode::Off, true, stop_layer, None, false)?;
            if mean_pool {
                let mut host = vec![0.0f32; chunk.len() * d];
                unsafe { self.stream.d2h(host.as_mut_ptr().cast(), self.s.mixed.ptr(), host.len() * 4)? };
                self.stream.synchronize()?;
                for r in 0..chunk.len() {
                    let row = &host[r * d..(r + 1) * d];
                    for (a, &v) in accum.iter_mut().zip(row.iter()) {
                        *a += f64::from(v);
                    }
                }
            } else if end == tokens.len() {
                let last_off = (chunk.len() - 1) * d;
                unsafe { self.stream.d2h(last_row.as_mut_ptr().cast(), self.s.mixed.at::<f32>(last_off).cast(), d * 4)? };
                self.stream.synchronize()?;
            }
            pos = end;
        }
        if mean_pool {
            let inv = 1.0 / (tokens.len() as f64);
            Ok(accum.into_iter().map(|v| (v * inv) as f32).collect())
        } else {
            Ok(last_row)
        }
    }

    /// Project a batch of `[n, d_model]` host hidden states according to `EmbedMode`.
    fn project_embeddings(
        &self,
        hidden_rows: &[f32],
        n_rows: usize,
        mode: super::spotlight::EmbedMode,
    ) -> Result<(Vec<f32>, usize, String, String)> {
        use super::spotlight::EmbedMode;
        let d = self.arch.hidden_size;
        let resolved = match mode {
            EmbedMode::Auto => {
                if self.embed_sidecar.is_some() {
                    EmbedMode::Sidecar
                } else if self.ncm.is_some() {
                    EmbedMode::Concept
                } else {
                    EmbedMode::HiddenLast
                }
            }
            other => other,
        };
        match resolved {
            EmbedMode::Sidecar => {
                let sc = self.embed_sidecar.as_ref().ok_or_else(|| anyhow::anyhow!("embed sidecar not loaded (pass --embed-sidecar)"))?;
                let vecs = sc.project_host(hidden_rows, n_rows, &self.stream, &self.blas)?;
                Ok((vecs, sc.cfg.d_embed, "sidecar".into(), sc.cfg.space_id.clone()))
            }
            EmbedMode::Concept => {
                let ncm = self.ncm.as_ref().ok_or_else(|| anyhow::anyhow!("NCM sidecar not loaded (pass --ncm-sidecar) for concept embeddings"))?;
                let (vecs, label) = ncm.encode_concept_host(hidden_rows, n_rows, true, &self.stream, &self.blas)?;
                Ok((vecs, ncm.d_concept(), "concept".into(), label.to_string()))
            }
            EmbedMode::HiddenLast | EmbedMode::HiddenMean | EmbedMode::Auto => {
                let mode_str = if resolved == EmbedMode::HiddenMean { "hidden_mean" } else { "hidden_last" };
                Ok((hidden_rows.to_vec(), d, mode_str.into(), format!("hua35b_{mode_str}")))
            }
        }
    }

    pub fn run_embed(
        &mut self,
        slot: usize,
        req: &super::spotlight::EmbedRequest,
    ) -> Result<super::spotlight::EmbedOutput> {
        use super::spotlight::*;
        ensure!(!req.inputs.is_empty(), "embeddings request has no inputs");
        let last_layer = self.arch.num_layers().saturating_sub(1);
        let sidecar_stop = if matches!(req.mode, EmbedMode::Auto | EmbedMode::Sidecar) {
            self.embed_sidecar.as_ref().and_then(|s| s.cfg.stop_layer)
        } else {
            None
        };
        let max_loop_steps = self.loop_cfg.as_ref().map_or(1, |l| l.max_loops.max(l.loop_steps).max(1));
        let plan = resolve_embed_plan(req.stop_layer, req.loop_steps, sidecar_stop, last_layer, max_loop_steps);
        let mean_pool = req.mode == EmbedMode::HiddenMean
            || (matches!(req.mode, EmbedMode::Auto | EmbedMode::Sidecar)
                && self.embed_sidecar.as_ref().is_some_and(|s| s.cfg.pool.eq_ignore_ascii_case("mean")));

        let t0 = std::time::Instant::now();
        let d = self.arch.hidden_size;
        let mut hidden_all = Vec::with_capacity(req.inputs.len() * d);
        let mut total_toks = 0usize;
        for toks in &req.inputs {
            total_toks += toks.len();
            let h = self.extract_pooled_hidden(slot, toks, None, plan.stop_layer, plan.num_loops, mean_pool)?;
            hidden_all.extend_from_slice(&h);
        }
        let (projected, proj_dim, resolved_mode, space_id) = self.project_embeddings(&hidden_all, req.inputs.len(), req.mode)?;
        let mut items = Vec::with_capacity(req.inputs.len());
        let mut out_dim = proj_dim;
        for i in 0..req.inputs.len() {
            let raw = &projected[i * proj_dim..(i + 1) * proj_dim];
            let (vec, zlc1) = finalize_embedding(raw, req.dimensions, &space_id, req.return_zlc1, req.zlc1_format)?;
            out_dim = vec.len();
            items.push(EmbedItemOutput { index: i, embedding: vec, zlc1 });
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(EmbedOutput {
            items,
            resolved_mode,
            space_id,
            dimensions: out_dim,
            layers_run: plan.layers_run,
            loop_steps_used: plan.num_loops,
            input_tokens: total_toks,
            prefill_ms,
        })
    }

    /// Native WAM v2.6 / V-JEPA 2 action prediction (`POST /v1/action_predict`):
    /// runs a single zero-decode prefill stopping at `preferred_stop_layer` (default 27),
    /// mean-pools the FP32 hidden state (`[2048]`), runs the BF16 sidecar, and updates the
    /// bounded per-`session_id` ProWAM ring state.
    pub fn run_action_predict(
        &mut self,
        slot: usize,
        req: &super::action_predictor::ActionPredictRequest,
    ) -> Result<super::action_predictor::ActionPredictorOutput> {
        ensure!(!req.tokens.is_empty(), "action_predict request has no input tokens");
        let stop_layer = self
            .action_predictor
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("action predictor sidecar is not loaded (pass --action-predictor)"))?
            .cfg()
            .preferred_stop_layer
            .min(self.arch.num_layers().saturating_sub(1));
        let t_pre = std::time::Instant::now();
        let hidden = self.extract_pooled_hidden(slot, &req.tokens, req.mm.as_deref(), Some(stop_layer), 1, true)?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let stream = &self.stream;
        let blas = &self.blas;
        let ap = self
            .action_predictor
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("action predictor sidecar is not loaded (pass --action-predictor)"))?;
        let mut out = ap.predict_with_session(&hidden, req, stream, blas)?;
        out.prefill_ms = prefill_ms;
        out.stop_layer = stop_layer;
        out.input_tokens = req.tokens.len();
        Ok(out)
    }

    /// Unified Zero-Decode State Probe (`POST /v1/state/probe`): computes Spotlight (text +
    /// vision `(x, y)` hotspots), Embeddings/`ZLC1`, NCM latent actionability signals, and
    /// SystemOne `DecisionHead` answers in a single zero-decode call.
    pub fn run_state_probe(
        &mut self,
        slot: usize,
        req: &super::spotlight::StateProbeRequest,
    ) -> Result<super::spotlight::StateProbeOutput> {
        use super::spotlight::*;
        let t_all = std::time::Instant::now();
        let plugin_names: Vec<String> = if req.plugins.iter().any(|p| p == "*") {
            self.plugins.list().into_iter().map(|i| i.name).collect()
        } else {
            req.plugins.clone()
        };
        let any_plugin_needs_hidden = plugin_names
            .iter()
            .any(|n| self.plugins.has_cap(n, crate::plugin::ZF_PLUGIN_CAP_HIDDEN_HOOK));
        let need_hidden = req.include_embedding
            || (req.include_latent_signals && self.ncm.is_some())
            || any_plugin_needs_hidden;
        let mut spotlight_out: Option<SpotlightOutput> = None;
        let mut decision_out: Option<super::decision::DecisionOutput> = None;
        let mut hidden_row: Option<Vec<f32>> = None;
        let mut hidden_rows: usize = 0;
        let mut scores_dev_holder: Option<DeviceBuffer> = None;
        let mut layers_run = 0usize;
        let mut input_tokens = 0usize;
        let mut prefill_ms = 0.0f64;

        if let Some(ref sreq) = req.spotlight {
            let (sout, h, hrows, sdev) = self.run_spotlight_inner(slot, sreq, need_hidden)?;
            layers_run = layers_run.max(sout.layers_run);
            input_tokens += sout.input_tokens;
            prefill_ms += sout.prefill_ms;
            hidden_row = h;
            hidden_rows = hrows;
            scores_dev_holder = Some(sdev);
            spotlight_out = Some(sout);
        }

        if let Some(ref drec) = req.decision {
            self.zero_recurrent(slot)?;
            let dout = self.run_decision(slot, drec)?;
            layers_run = self.arch.num_layers();
            input_tokens += dout.input_tokens;
            prefill_ms += dout.prefill_ms;
            if need_hidden && hidden_row.is_none() {
                // Capture final row from last chunk of `run_decision` via `s.mixed` (`[last_chunk_len, d]`).
                let d = self.arch.hidden_size;
                let last_chunk_len = drec.input_ids.len() - ((drec.input_ids.len().saturating_sub(1)) / self.cfg.max_tokens) * self.cfg.max_tokens;
                let mut h = vec![0.0f32; d];
                unsafe {
                    self.stream.d2h(h.as_mut_ptr().cast(), self.s.mixed.at::<f32>((last_chunk_len - 1) * d).cast(), d * 4)?;
                }
                self.stream.synchronize()?;
                hidden_rows = last_chunk_len;
                hidden_row = Some(h);
            }
            decision_out = Some(dout);
        }

        if spotlight_out.is_none() && decision_out.is_none() {
            let toks = req.raw_tokens.as_deref().ok_or_else(|| anyhow::anyhow!("state/probe requires spotlight, decision, or raw_tokens"))?;
            let sl = req.depth.resolve_stop_layer(&self.arch);
            let t0 = std::time::Instant::now();
            let h = self.extract_pooled_hidden(slot, toks, None, Some(sl), 1, req.embed_mode == EmbedMode::HiddenMean)?;
            prefill_ms += t0.elapsed().as_secs_f64() * 1000.0;
            layers_run = sl + 1;
            input_tokens += toks.len();
            hidden_rows = toks.len() - ((toks.len().saturating_sub(1)) / self.cfg.max_tokens) * self.cfg.max_tokens;
            hidden_row = Some(h);
        }

        let mut embedding_out: Option<EmbedItemOutput> = None;
        let mut embedding_space: Option<String> = None;
        let mut latent_signals: Option<LatentActionabilitySignals> = None;

        if let Some(ref h) = hidden_row {
            if req.include_embedding {
                let (proj, proj_dim, _mode, space_id) = self.project_embeddings(h, 1, req.embed_mode)?;
                let (vec, zlc1) = finalize_embedding(
                    &proj[..proj_dim],
                    req.embed_dimensions,
                    &space_id,
                    req.return_zlc1,
                    super::clipboard::ClipboardFormat::Q4rht,
                )?;
                embedding_space = Some(space_id);
                embedding_out = Some(EmbedItemOutput { index: 0, embedding: vec, zlc1 });
            }
            if req.include_latent_signals {
                if let Some(ref mut ncm) = self.ncm {
                    latent_signals = Some(ncm.probe_hidden_signals(h, slot, &self.stream, &self.blas)?);
                }
            }
        }

        let mut plugin_outputs = std::collections::BTreeMap::new();
        if !plugin_names.is_empty() {
            use crate::plugin::*;
            let vision_c: Vec<ZfSpatialHotspot> = spotlight_out
                .as_ref()
                .and_then(|s| s.vision_heatmaps.first())
                .and_then(|v| v.first())
                .map(|hm| {
                    hm.top_points
                        .iter()
                        .map(|pt| ZfSpatialHotspot {
                            x: pt.x,
                            y: pt.y,
                            box_xyxy: pt.box_xyxy,
                            row: pt.row as i32,
                            col: pt.col as i32,
                            score: pt.score,
                            raw_score: pt.raw_score,
                        })
                        .collect()
                })
                .unwrap_or_default();
            let params_c = req
                .plugin_params_json
                .as_deref()
                .and_then(|s| std::ffi::CString::new(s).ok());
            let span_scores_slice: &[f32] = spotlight_out
                .as_ref()
                .and_then(|s| s.query_scores.first())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let span_raw_slice: &[f32] = spotlight_out
                .as_ref()
                .and_then(|s| s.query_raw_scores.first())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let tok_scores_slice: &[f32] = spotlight_out
                .as_ref()
                .and_then(|s| s.token_scores.as_ref())
                .and_then(|v| v.first())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let pctx = ZfPluginCtx {
                struct_size: std::mem::size_of::<ZfPluginCtx>() as u32,
                phase: ZF_PHASE_STATE_PROBE,
                slot: slot as i32,
                stop_layer: layers_run.saturating_sub(1) as i32,
                layers_run: layers_run as i32,
                hidden_size: self.arch.hidden_size as i32,
                hidden_rows: hidden_rows as i32,
                hidden_dev: if need_hidden && hidden_rows > 0 { self.s.mixed.as_ptr::<f32>() as *const f32 } else { ptr::null() },
                hidden_host: hidden_row.as_ref().map_or(ptr::null(), Vec::as_ptr),
                ctx_len: spotlight_out.as_ref().map_or(0, |s| s.context_tokens) as i32,
                spotlight_scores_dev: scores_dev_holder.as_ref().map_or(ptr::null(), |b| b.as_ptr::<f32>() as *const f32),
                spotlight_scores_host: if tok_scores_slice.is_empty() { ptr::null() } else { tok_scores_slice.as_ptr() },
                n_spans: span_scores_slice.len() as i32,
                span_scores: if span_scores_slice.is_empty() { ptr::null() } else { span_scores_slice.as_ptr() },
                span_raw_scores: if span_raw_slice.is_empty() { ptr::null() } else { span_raw_slice.as_ptr() },
                n_vision_hotspots: vision_c.len() as i32,
                vision_hotspots: if vision_c.is_empty() { ptr::null() } else { vision_c.as_ptr() },
                has_latent_signals: i32::from(latent_signals.is_some()),
                latent_signals: latent_signals.as_ref().map_or_else(ZfLatentSignals::default, |ls| ZfLatentSignals {
                    halt_logit: ls.halt_logit,
                    halt_prob: ls.halt_prob,
                    drift_energy: ls.drift_energy,
                    surprise_energy: ls.surprise_energy,
                    ebm_energy: ls.ebm_energy,
                    cram_energy: ls.cram_energy,
                }),
                embed_dim: embedding_out.as_ref().map_or(0, |e| e.embedding.len()) as i32,
                embedding: embedding_out.as_ref().map_or(ptr::null(), |e| e.embedding.as_ptr()),
                cuda_stream: self.stream.raw().cast(),
                params_json: params_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()),
            };
            for pname in plugin_names {
                let pout = self.plugins.invoke(&pname, &pctx, layers_run, prefill_ms)?;
                plugin_outputs.insert(pname, pout);
            }
        }

        Ok(StateProbeOutput {
            spotlight: spotlight_out,
            decision: decision_out,
            embedding: embedding_out,
            embedding_space,
            latent_signals,
            plugins: plugin_outputs,
            layers_run,
            total_layers: self.arch.num_layers(),
            input_tokens,
            prefill_ms,
            total_ms: t_all.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn last_hidden_to_host(&self) -> Result<Vec<f32>> {
        ensure!(self.ncm.is_some(), "last_hidden buffer is only allocated when an NCM sidecar is loaded");
        let n = self.n_logit_rows * self.arch.hidden_size;
        let mut out = vec![0f32; n];
        unsafe { self.stream.d2h(out.as_mut_ptr().cast(), self.s.last_hidden.ptr(), n * 4)? };
        self.stream.synchronize()?;
        Ok(out)
    }

    /// Synchronously run NCM predictor + halt head on `(logit_row, slot)` pairs from the last forward.
    /// Returns raw halt logits `[items.len()]` and updates `slot_c_hat` on device.
    pub fn predict_and_halt_ncm(&mut self, items: &[(usize, usize)]) -> Result<Vec<f32>> {
        let ncm = self.ncm.as_mut().context("no NCM sidecar loaded")?;
        for &(row, _) in items {
            ensure!(row < self.n_logit_rows, "NCM logit row {row} out of range (n_logit_rows={})", self.n_logit_rows);
        }
        ncm.predict_and_halt(self.s.last_hidden.as_ptr(), items, &self.stream, &self.blas)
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

    /// Mission #31: Execute disjoint cache-undo D2D spans in a single GPU kernel launch
    /// (`zf_copy_spans_batch`) via an 8-slot pinned+device staging ring, eliminating
    /// `cudaMemcpyBatchAsync` driver stalls in `capture_cache_undo`/`rollback_cache_undo`.
    fn launch_span_copies(&mut self, copies: &[(*mut std::ffi::c_void, *const std::ffi::c_void, usize)], allow_parallel: bool) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let cap = self.undo_spans_host[0].len();
        if !allow_parallel || copies.len() > cap {
            return unsafe { self.stream.d2d_batch(copies) };
        }
        let ring_idx = self.undo_spans_cursor;
        self.undo_spans_cursor = (ring_idx + 1) % self.undo_spans_host.len();
        if self.undo_spans_pending[ring_idx] {
            self.undo_spans_done[ring_idx].synchronize().context("sync undo_spans staging")?;
            self.undo_spans_pending[ring_idx] = false;
        }
        let n = copies.len();
        {
            let h = self.undo_spans_host[ring_idx].as_mut_slice();
            for (dst_slot, &(dst, src, bytes)) in h[..n].iter_mut().zip(copies.iter()) {
                *dst_slot = ffi::ZfSpanCopy { dst, src, bytes: bytes as u64 };
            }
        }
        let bytes = n * std::mem::size_of::<ffi::ZfSpanCopy>();
        unsafe {
            self.stream.h2d(
                self.undo_spans_dev[ring_idx].ptr(),
                self.undo_spans_host[ring_idx].as_ptr().cast(),
                bytes,
            )?;
        }
        self.undo_spans_done[ring_idx].record(&self.stream)?;
        self.undo_spans_pending[ring_idx] = true;
        kcheck(
            unsafe {
                ffi::zf_copy_spans_batch(
                    self.undo_spans_dev[ring_idx].as_ptr(),
                    n as i32,
                    self.stream.raw(),
                )
            },
            "zf_copy_spans_batch",
        )
    }

    /// Mission #51 P0: Lazily grow a slot's speculative cache journal window (e.g. for multi-block
    /// `LoopMax` stitched verification windows up to `max_extend_blocks * block_size + 2`) without
    /// inflating `cfg.spec_draft` or allocating extra GDN prefix buffers (`0 B` overhead when unused).
    pub(crate) fn ensure_cache_undo_window(&mut self, slot: usize, needed_window: usize, mtp: bool) -> Result<()> {
        let needed_window = needed_window.max(self.cfg.spec_draft + 1);
        let cur_cap = if mtp { self.mtp_undo[slot].window_cap } else { self.trunk_undo[slot].window_cap };
        if needed_window <= cur_cap {
            return Ok(());
        }
        let layers = if mtp {
            usize::from(self.slots.mtp_kv_layer().is_some())
        } else if self.cfg.spec_snapshots || self.cfg.kv_dtype.is_sealkv() {
            self.slots.n_trunk_kv_layers()
        } else {
            0
        };
        let need_bytes = cache_undo_bytes_for_window_with_tail_blocks(
            &self.arch,
            self.cfg.kv_dtype,
            layers,
            mtp,
            needed_window,
            self.sealkv_tail_blocks,
        );
        let u = if mtp { &mut self.mtp_undo[slot] } else { &mut self.trunk_undo[slot] };
        ensure!(
            u.spans.is_empty(),
            "cannot resize active speculative cache journal while spans are live"
        );
        if u.data.as_ref().is_none_or(|b| b.bytes() < need_bytes) {
            u.data = Some(DeviceBuffer::alloc(need_bytes)?);
        }
        u.window_cap = needed_window;
        Ok(())
    }

    fn capture_cache_undo(&mut self, slot: usize, start: usize, count: usize, mtp: bool) -> Result<()> {
        let seal = self.cfg.kv_dtype.is_sealkv();
        {
            let u = if mtp { &self.mtp_undo[slot] } else { &self.trunk_undo[slot] };
            // Non-SealKV non-snapshot verify only writes K/V/Index rows at positions >= start,
            // which are never read if rejected and are overwritten on the next step. Only
            // SealKV (block seals) and explicit snapshots require byte-identical K/V undo.
            if !seal && !u.snapshot && !mtp {
                return Ok(());
            }
        }
        let mut undo = std::mem::take(if mtp { &mut self.mtp_undo[slot] } else { &mut self.trunk_undo[slot] });
        let mut copies_to_run: Vec<(*mut std::ffi::c_void, *const std::ffi::c_void, usize)> = Vec::new();
        let result = (|| {
            let first = undo.base.is_none();
            let base = *undo.base.get_or_insert(start);
            let win_cap = undo.window_cap.max(self.cfg.spec_draft + 1);
            ensure!(
                start >= base && start + count <= base + win_cap,
                "speculative cache journal exceeded its window (start={start}, count={count}, base={base}, window_cap={win_cap}, mtp={mtp})"
            );
            if !first && start < undo.next_pos {
                undo.may_overlap = true;
            }
            undo.next_pos = undo.next_pos.max(start + count);
            let a = &self.arch;
            let ratio = a.indexer_compress_ratio;
            let idx = unsafe { ffi::zf_idx_pool_row_bytes(a.indexer_head_dim as i32) };
            let kb = a.num_kv_heads * unsafe { ffi::zf_kv_k_block_bytes(self.cfg.kv_dtype.code(), a.head_dim as i32) };
            let vb = a.num_kv_heads * unsafe { ffi::zf_kv_v_block_bytes(self.cfg.kv_dtype.code(), a.head_dim as i32) };
            let fp16 = a.kv_dim() * 2;
            let layers = if mtp {
                let l = self.slots.mtp_kv_layer().expect("MTP layer");
                l..l + 1
            } else {
                0..self.slots.n_trunk_kv_layers()
            };
            let mut save = |pos, layer, region, offset, bytes| -> Result<()> {
                let data = undo.data.as_ref().unwrap();
                ensure!(undo.used + bytes <= data.bytes(), "speculative cache journal overflow");
                let src = self.undo_region(layer, region);
                copies_to_run.push((data.at::<u8>(undo.used).cast(), src.at::<u8>(offset).cast_const().cast(), bytes));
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
                        // Mission #63 Bug 1 Fix: `sealkv_sink` is always 1 block/slot while
                        // `sealkv_tail` holds `sealkv_tail_blocks` (`4` for SealKv2Qjl/SealKv25Polar).
                        // Using `sealkv_tail.stride` for `Sink` both read OOB and overflowed `undo.data`.
                        let sink_stride = self.sealkv_sink[layer].stride;
                        let tail_stride = self.sealkv_tail[layer].stride;
                        save(0, layer, UndoRegion::Sink, slot * sink_stride, sink_stride)?;
                        save(0, layer, UndoRegion::Tail, slot * tail_stride, tail_stride)?;
                    }
                }
                if !seal && !undo.snapshot {
                    continue;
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
        result?;
        self.launch_span_copies(&copies_to_run, true)
    }

    /// Mission #34: Save ONLY the disjoint `K`/`V`/`Index` block spans touched by speculative MTP
    /// steps `start..start+count` (`IndexTail`/`Sink`/`Tail` are backed up & restored in-graph).
    fn capture_mtp_block_undo_only(&mut self, slot: usize, start: usize, count: usize) -> Result<()> {
        let seal = self.cfg.kv_dtype.is_sealkv();
        let mut undo = std::mem::take(&mut self.mtp_undo[slot]);
        let mut copies_to_run: Vec<(*mut std::ffi::c_void, *const std::ffi::c_void, usize)> = Vec::new();
        let result = (|| {
            let first = undo.base.is_none();
            let base = *undo.base.get_or_insert(start);
            let win_cap = undo.window_cap.max(self.cfg.spec_draft + 1);
            ensure!(
                start >= base && start + count <= base + win_cap,
                "speculative cache journal exceeded its window (start={start}, count={count}, base={base}, window_cap={win_cap}, mtp=true)"
            );
            if !first && start < undo.next_pos {
                undo.may_overlap = true;
            }
            undo.next_pos = undo.next_pos.max(start + count);
            if !seal && !undo.snapshot {
                return Ok(());
            }
            let a = &self.arch;
            let ratio = a.indexer_compress_ratio;
            let idx = unsafe { ffi::zf_idx_pool_row_bytes(a.indexer_head_dim as i32) };
            let kb = a.num_kv_heads * unsafe { ffi::zf_kv_k_block_bytes(self.cfg.kv_dtype.code(), a.head_dim as i32) };
            let vb = a.num_kv_heads * unsafe { ffi::zf_kv_v_block_bytes(self.cfg.kv_dtype.code(), a.head_dim as i32) };
            let layer = self.slots.mtp_kv_layer().expect("MTP layer");
            let mut save = |pos, region, offset, bytes| -> Result<()> {
                let data = undo.data.as_ref().unwrap();
                ensure!(undo.used + bytes <= data.bytes(), "speculative cache journal overflow");
                let src = self.undo_region(layer, region);
                copies_to_run.push((data.at::<u8>(undo.used).cast(), src.at::<u8>(offset).cast_const().cast(), bytes));
                undo.spans.push(UndoSpan { pos, layer, region, offset, bytes, saved: undo.used });
                undo.used += bytes;
                Ok(())
            };
            for pos in start..start + count {
                let logical = pos / ZF_KV_BLOCK;
                let row = pos % ZF_KV_BLOCK;
                let phys = slot * self.mtp_window_blocks + logical % self.mtp_window_blocks;
                if seal {
                    if logical != 0 && row == ZF_KV_BLOCK - 1 {
                        save(pos, UndoRegion::K, phys * kb, kb)?;
                        save(pos, UndoRegion::V, phys * vb, vb)?;
                    }
                } else {
                    let kr = kb / ZF_KV_BLOCK;
                    let vr = vb / ZF_KV_BLOCK;
                    save(pos, UndoRegion::K, phys * kb + row * kr, kr)?;
                    save(pos, UndoRegion::V, phys * vb + row * vr, vr)?;
                }
                if row % ratio == ratio - 1 {
                    save(pos, UndoRegion::Index, (phys * (ZF_KV_BLOCK / ratio) + row / ratio) * idx, idx)?;
                }
            }
            Ok(())
        })();
        self.mtp_undo[slot] = undo;
        result?;
        if copies_to_run.is_empty() {
            return Ok(());
        }
        self.launch_span_copies(&copies_to_run, true)
    }

    fn rollback_cache_undo(&mut self, slot: usize, keep: usize, mtp: bool) -> Result<()> {
        let undo = if mtp { &self.mtp_undo[slot] } else { &self.trunk_undo[slot] };
        if undo.spans.is_empty() {
            if mtp { self.mtp_undo[slot].clear(); } else { self.trunk_undo[slot].clear(); }
            return Ok(());
        }
        let end = if keep == 0 { 0 } else { undo.base.context("missing speculative cache journal")? + keep };
        let allow_parallel = !undo.may_overlap;
        let src = undo.data.as_ref().unwrap();
        let mut copies: Vec<(*mut std::ffi::c_void, *const std::ffi::c_void, usize)> = Vec::new();
        for span in undo.spans.iter().rev().filter(|s| s.pos >= end) {
            let dst = self.undo_region(span.layer, span.region);
            copies.push((dst.at::<u8>(span.offset).cast(), src.at::<u8>(span.saved).cast(), span.bytes));
        }
        if !copies.is_empty() {
            self.launch_span_copies(&copies, allow_parallel)?;
        }
        if mtp { self.mtp_undo[slot].clear(); } else { self.trunk_undo[slot].clear(); }
        Ok(())
    }

    /// Mission #44 Pillar 1: Roll back speculative cache spans at `pos >= end_pos` while retaining
    /// earlier spans (`pos < end_pos`) so TreeSpark sibling branches can rewind cleanly to the fork
    /// node without losing the trunk undo journal.
    pub(crate) fn rollback_cache_undo_to_pos(&mut self, slot: usize, end_pos: usize, mtp: bool) -> Result<()> {
        let undo = if mtp { &self.mtp_undo[slot] } else { &self.trunk_undo[slot] };
        if undo.spans.is_empty() {
            return Ok(());
        }
        let allow_parallel = !undo.may_overlap;
        let src = undo.data.as_ref().unwrap();
        let mut copies: Vec<(*mut std::ffi::c_void, *const std::ffi::c_void, usize)> = Vec::new();
        for span in undo.spans.iter().rev().filter(|s| s.pos >= end_pos) {
            let dst = self.undo_region(span.layer, span.region);
            copies.push((dst.at::<u8>(span.offset).cast(), src.at::<u8>(span.saved).cast(), span.bytes));
        }
        if !copies.is_empty() {
            self.launch_span_copies(&copies, allow_parallel)?;
        }
        let undo_mut = if mtp { &mut self.mtp_undo[slot] } else { &mut self.trunk_undo[slot] };
        undo_mut.spans.retain(|s| s.pos < end_pos);
        undo_mut.used = undo_mut.spans.iter().map(|s| s.saved + s.bytes).max().unwrap_or(0);
        if undo_mut.spans.is_empty() {
            undo_mut.base = None;
            undo_mut.may_overlap = false;
        }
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
    fn sync_gdn_buf_sel_host(&mut self) -> Result<()> {
        if self.gdn_buf_sel_pending {
            self.gdn_buf_sel_done.synchronize().context("sync_gdn_buf_sel_host")?;
            self.gdn_buf_sel_pending = false;
        }
        Ok(())
    }
    fn upload_gdn_buf_sel(&mut self) -> Result<()> {
        if self.gdn_buf_sel_dirty {
            unsafe {
                self.stream.h2d(
                    self.gdn_buf_sel_dev.ptr(),
                    self.gdn_buf_sel_host.as_ptr().cast(),
                    self.total_slots * 4,
                )?;
            }
            self.gdn_buf_sel_done.record(&self.stream)?;
            self.gdn_buf_sel_pending = true;
            self.gdn_buf_sel_dirty = false;
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn gdn_replay_ssm_active(&self) -> bool {
        self.gdn_treewy == 2
            && self.gdn_pingpong
            && self.gdn_replay_ptrs_dev.is_some()
            && self.gdn_ring_cap >= 2
    }

    fn sync_gdn_ring_len_host(&mut self) -> Result<()> {
        if self.gdn_ring_len_pending {
            self.gdn_ring_len_done.synchronize().context("sync_gdn_ring_len_host")?;
            self.gdn_ring_len_pending = false;
        }
        Ok(())
    }

    fn upload_gdn_ring_len(&mut self) -> Result<()> {
        if self.gdn_ring_len_dirty {
            unsafe {
                self.stream.h2d(
                    self.gdn_ring_len_dev.ptr(),
                    self.gdn_ring_len_host.as_ptr().cast(),
                    self.total_slots * 4,
                )?;
            }
            self.gdn_ring_len_done.record(&self.stream)?;
            self.gdn_ring_len_pending = true;
            self.gdn_ring_len_dirty = false;
        }
        Ok(())
    }

    /// Mission #42 (`ReplaySSM`): materialize any pending deferred rank-1 ring updates for `slot`
    /// onto its live GDN checkpoint state with a single 1-barrier multilayer WY kernel launch.
    pub(crate) fn flush_gdn_replay_ring(&mut self, slot: usize) -> Result<()> {
        if self.gdn_ring_cap == 0 || slot >= self.total_slots {
            return Ok(());
        }
        let ring_len = self.gdn_ring_len_host.as_slice()[slot];
        if ring_len <= 0 {
            self.gdn_slot_used_replay[slot] = false;
            return Ok(());
        }
        self.upload_gdn_buf_sel()?;
        let gdn_ptrs = self.gdn_replay_ptrs_dev.as_ref().expect("gdn_replay_ptrs_dev").as_ptr();
        let buf_sel = self.gdn_buf_sel_dev.as_ptr::<i32>();
        kcheck(
            unsafe {
                ffi::zf_gdn_replay_ssm_flush128_multilayer(
                    gdn_ptrs,
                    self.gdn_ssm.len() as i32,
                    slot as i32,
                    ring_len,
                    self.gdn_rank1_cap as i32,
                    self.arch.linear_v_heads as i32,
                    buf_sel,
                    self.stream.raw(),
                )
            },
            "zf_gdn_replay_ssm_flush128_multilayer",
        )?;
        self.sync_gdn_ring_len_host()?;
        self.gdn_ring_len_host.as_mut_slice()[slot] = 0;
        self.gdn_ring_pending_base[slot] = 0;
        self.gdn_slot_used_replay[slot] = false;
        self.gdn_ring_len_dirty = true;
        Ok(())
    }

    fn reset_gdn_replay_slot(&mut self, slot: usize) -> Result<()> {
        if self.gdn_ring_cap == 0 || slot >= self.total_slots {
            return Ok(());
        }
        if self.gdn_ring_len_host.as_slice()[slot] != 0
            || self.gdn_ring_pending_base[slot] != 0
            || self.gdn_slot_used_replay[slot]
        {
            self.sync_gdn_ring_len_host()?;
            self.gdn_ring_len_host.as_mut_slice()[slot] = 0;
            self.gdn_ring_pending_base[slot] = 0;
            self.gdn_slot_used_replay[slot] = false;
            self.gdn_ring_len_dirty = true;
        }
        Ok(())
    }

    pub(crate) fn prepare_gdn_replay_for_step(
        &mut self,
        slots_and_lens: &[(usize, usize)],
        will_use_replay_ssm: bool,
    ) -> Result<()> {
        if self.gdn_ring_cap == 0 {
            return Ok(());
        }
        for &(slot, len) in slots_and_lens {
            if slot >= self.total_slots {
                continue;
            }
            let cur = self.gdn_ring_len_host.as_slice()[slot] as usize;
            if cur > 0 && (!will_use_replay_ssm || cur + len > self.gdn_ring_cap) {
                self.flush_gdn_replay_ring(slot)?;
            } else if !will_use_replay_ssm {
                self.gdn_slot_used_replay[slot] = false;
            }
        }
        if will_use_replay_ssm {
            self.upload_gdn_buf_sel()?;
            self.upload_gdn_ring_len()?;
        }
        Ok(())
    }

    pub(crate) fn record_gdn_replay_verify_slots(&mut self, slots_and_lens: &[(usize, usize)]) -> Result<()> {
        if self.gdn_ring_cap == 0 {
            return Ok(());
        }
        self.sync_gdn_ring_len_host()?;
        for &(slot, len) in slots_and_lens {
            if slot >= self.total_slots {
                continue;
            }
            let base = self.gdn_ring_len_host.as_slice()[slot];
            self.gdn_ring_pending_base[slot] = base;
            self.gdn_ring_len_host.as_mut_slice()[slot] = base + len as i32;
            self.gdn_slot_used_replay[slot] = true;
            self.gdn_ring_len_dirty = true;
        }
        Ok(())
    }
    fn live_region_ptr(&self, r: &RecurrentRegion, slot: usize, is_gdn_ssm: bool) -> *mut u8 {
        if is_gdn_ssm && self.gdn_pingpong && self.gdn_buf_sel_host.as_slice()[slot] != 0 {
            unsafe { r.prefixes.as_ref().expect("gdn alt pool").as_ptr::<u8>().add(slot * r.stride) }
        } else {
            unsafe { r.pool.as_ptr::<u8>().add(slot * r.stride) }
        }
    }

    fn slot_to_dev(&self, slot: usize, dst: *mut u8) -> Result<()> {
        let mut off = 0;
        let n_ssm = self.gdn_ssm.len();
        let mut copies = Vec::with_capacity(n_ssm * 2 + self.idx_tail.len() + self.sealkv_sink.len() + self.sealkv_tail.len() + 1);
        for (i, r) in self.regions().enumerate() {
            let src = self.live_region_ptr(r, slot, i < n_ssm);
            copies.push((unsafe { dst.add(off) }.cast(), src.cast_const().cast(), r.stride));
            off += r.stride;
        }
        unsafe { self.stream.d2d_batch(&copies) }
    }

    fn slot_to_host(&self, slot: usize, dst: *mut u8) -> Result<()> {
        let mut off = 0;
        let n_ssm = self.gdn_ssm.len();
        let mut copies = Vec::with_capacity(n_ssm * 2 + self.idx_tail.len() + self.sealkv_sink.len() + self.sealkv_tail.len() + 1);
        for (i, r) in self.regions().enumerate() {
            let src = self.live_region_ptr(r, slot, i < n_ssm);
            copies.push((unsafe { dst.add(off) }.cast(), src.cast_const().cast(), r.stride));
            off += r.stride;
        }
        unsafe { self.stream.d2h_batch(&copies) }
    }

    fn dev_to_slot(&self, src: *const u8, slot: usize) -> Result<()> {
        let mut off = 0;
        let n_ssm = self.gdn_ssm.len();
        let mut copies = Vec::with_capacity(n_ssm * 2 + self.idx_tail.len() + self.sealkv_sink.len() + self.sealkv_tail.len() + 1);
        for (i, r) in self.regions().enumerate() {
            let dst = self.live_region_ptr(r, slot, i < n_ssm);
            copies.push((dst.cast(), unsafe { src.add(off) }.cast(), r.stride));
            off += r.stride;
        }
        unsafe { self.stream.d2d_batch(&copies) }
    }

    fn host_to_slot(&self, src: *const u8, slot: usize) -> Result<()> {
        let mut off = 0;
        let n_ssm = self.gdn_ssm.len();
        let mut copies = Vec::with_capacity(n_ssm * 2 + self.idx_tail.len() + self.sealkv_sink.len() + self.sealkv_tail.len() + 1);
        for (i, r) in self.regions().enumerate() {
            let dst = self.live_region_ptr(r, slot, i < n_ssm);
            copies.push((dst.cast(), unsafe { src.add(off) }.cast(), r.stride));
            off += r.stride;
        }
        unsafe { self.stream.h2d_batch(&copies) }
    }

    fn snapshot_transfer(&mut self, slot: usize, restore: bool) -> Result<()> {
        ensure!(!self.snapshots.is_empty(), "speculative snapshots are disabled (EngineConfig::spec_snapshots)");
        let sel = if self.gdn_pingpong { self.gdn_buf_sel_host.as_slice()[slot] } else { 0 };
        let launch = |engine: &Self| {
            if restore {
                engine.dev_to_slot(engine.snapshots[slot].as_ptr(), slot)
            } else {
                engine.slot_to_dev(slot, engine.snapshots[slot].as_ptr())
            }
        };
        if self.cfg.cuda_graphs && !self.graph_oom_disabled {
            let key = (slot, restore, sel);
            if let Some(g) = self.snapshot_graphs.get(&key) {
                return g.launch(&self.stream);
            }
            match self.capture_or_eager("snapshot_transfer", launch)? {
                GraphCaptureOutcome::Captured(g) => {
                    self.snapshot_graphs.insert(key, g);
                    self.snapshot_graphs[&key].launch(&self.stream)
                }
                GraphCaptureOutcome::EagerFallback => Ok(()),
            }
        } else {
            launch(self)
        }
    }
    pub fn snapshot_slot(&mut self, slot: usize) -> Result<()> {
        self.flush_gdn_replay_ring(slot)?;
        self.trunk_undo[slot].clear();
        self.trunk_undo[slot].snapshot = true;
        self.snapshot_transfer(slot, false)
    }

    pub fn restore_slot(&mut self, slot: usize) -> Result<()> {
        self.prefix_lens[slot] = 0;
        self.reset_gdn_replay_slot(slot)?;
        self.rollback_cache_undo(slot, 0, false)?;
        self.snapshot_transfer(slot, true)
    }

    /// Replay recurrent states (GDN, conv, PLE, idx/SealKV tails) to `accepted_len` without
    /// touching the KV cache undo journal or clearing `prefix_lens`.
    fn replay_prefix_recurrent(&mut self, slot: usize, accepted_len: usize) -> Result<()> {
        let sd = self.cfg.spec_draft;
        let gdn_r1_cap = self.gdn_rank1_cap;
        ensure!(accepted_len < sd && self.prefix_lens[slot] > accepted_len + 1, "missing proper verification prefix");
        let n = self.prefix_gdn_layers;
        let n_full = self.prefix_kv_layers.max(self.slots.n_full);
        if self.gdn_ring_cap > 0 && slot < self.total_slots && self.gdn_slot_used_replay[slot] {
            // Mission #42 (`ReplaySSM`): O(1) zero-write GDN rollback — simply rewind ring length
            // back to `pending_base + accepted_len + 1` and restore only non-GDN conv/tail regions!
            self.sync_gdn_ring_len_host()?;
            self.gdn_ring_len_host.as_mut_slice()[slot] = self.gdn_ring_pending_base[slot] + (accepted_len + 1) as i32;
            self.gdn_slot_used_replay[slot] = false;
            self.gdn_ring_len_dirty = true;
            let copy_count = if n == self.gdn_ssm.len() {
                Some(self.prefix_copy_count)
            } else if n == self.slots.n_linear {
                Some(self.prefix_copy_count_base)
            } else {
                None
            };
            if let (Some(copy_descs), Some(n_copies)) = (&self.prefix_copy_descs_dev, copy_count)
                && n_full == self.slots.n_full
            {
                return kcheck(
                    unsafe {
                        ffi::zf_copy_prefix_regions(
                            copy_descs.as_ptr(),
                            n_copies as i32,
                            slot as i32,
                            accepted_len as i32,
                            sd as i32,
                            self.stream.raw(),
                        )
                    },
                    "zf_copy_prefix_regions",
                );
            }
            let mut d2d_copies = Vec::with_capacity(n + n_full * 2 + 1);
            let regions = self.gdn_conv[..n]
                .iter()
                .chain(self.ple_conv.iter())
                .chain(&self.idx_tail[..n_full])
                .chain(self.sealkv_tail.iter().take(n_full));
            for r in regions {
                let src = r.prefixes.as_ref().expect("prefix arena").as_ptr::<u8>();
                d2d_copies.push((
                    unsafe { r.pool.as_ptr::<u8>().add(slot * r.stride) }.cast(),
                    unsafe { src.add((slot * sd + accepted_len) * r.stride) }.cast_const().cast(),
                    r.stride,
                ));
            }
            return unsafe { self.stream.d2d_batch(&d2d_copies) };
        }
        self.upload_gdn_buf_sel()?;
        let buf_sel = if self.gdn_pingpong { self.gdn_buf_sel_dev.as_ptr::<i32>() } else { ptr::null() };
        let launch = |engine: &Self| -> Result<()> {
            let hv = engine.arch.linear_v_heads as i32;
            let copy_count = if n == engine.gdn_ssm.len() {
                Some(engine.prefix_copy_count)
            } else if n == engine.slots.n_linear {
                Some(engine.prefix_copy_count_base)
            } else {
                None
            };
            if let (Some(gdn_ptrs), Some(copy_descs), Some(n_copies)) =
                (&engine.gdn_replay_ptrs_dev, &engine.prefix_copy_descs_dev, copy_count)
                && n_full == engine.slots.n_full
            {
                kcheck(
                    unsafe {
                        ffi::zf_gdn_replay_prefix128_multilayer(
                            gdn_ptrs.as_ptr(),
                            n as i32,
                            slot as i32,
                            accepted_len as i32,
                            gdn_r1_cap as i32,
                            hv,
                            buf_sel,
                            engine.stream.raw(),
                        )
                    },
                    "zf_gdn_replay_prefix128_multilayer",
                )?;
                return kcheck(
                    unsafe {
                        ffi::zf_copy_prefix_regions(
                            copy_descs.as_ptr(),
                            n_copies as i32,
                            slot as i32,
                            accepted_len as i32,
                            sd as i32,
                            engine.stream.raw(),
                        )
                    },
                    "zf_copy_prefix_regions",
                );
            }
            let mut d2d_copies = Vec::with_capacity(n * 2 + n_full * 2 + 1);
            for r in &engine.gdn_ssm[..n] {
                if let Some(ref r1) = r.rank1 {
                    kcheck(
                        unsafe {
                            ffi::zf_gdn_replay_prefix128(
                                r.pool.as_ptr(),
                                r.prefixes.as_ref().expect("prefix arena").as_ptr(),
                                r1.as_ptr(),
                                slot as i32,
                                accepted_len as i32,
                                gdn_r1_cap as i32,
                                hv,
                                buf_sel,
                                engine.stream.raw(),
                            )
                        },
                        "zf_gdn_replay_prefix128",
                    )?;
                } else {
                    let src = r.prefixes.as_ref().expect("prefix arena").as_ptr::<u8>();
                    d2d_copies.push((
                        unsafe { r.pool.as_ptr::<u8>().add(slot * r.stride) }.cast(),
                        unsafe { src.add((slot * sd + accepted_len) * r.stride) }.cast_const().cast(),
                        r.stride,
                    ));
                }
            }
            let regions = engine.gdn_conv[..n]
                .iter()
                .chain(engine.ple_conv.iter())
                .chain(&engine.idx_tail[..n_full])
                .chain(engine.sealkv_tail.iter().take(n_full));
            for r in regions {
                let src = r.prefixes.as_ref().expect("prefix arena").as_ptr::<u8>();
                d2d_copies.push((
                    unsafe { r.pool.as_ptr::<u8>().add(slot * r.stride) }.cast(),
                    unsafe { src.add((slot * sd + accepted_len) * r.stride) }.cast_const().cast(),
                    r.stride,
                ));
            }
            unsafe { engine.stream.d2d_batch(&d2d_copies) }
        };
        if self.cfg.cuda_graphs && !self.graph_oom_disabled {
            let key = (slot, accepted_len, n);
            if let Some(g) = self.prefix_graphs.get(&key) {
                g.launch(&self.stream)?;
                return Ok(());
            }
            if let GraphCaptureOutcome::Captured(g) = self.capture_or_eager("replay_prefix", launch)? {
                self.prefix_graphs.insert(key, g);
                self.prefix_graphs[&key].launch(&self.stream)?;
            }
        } else {
            launch(self)?;
        }
        Ok(())
    }

    /// Restore the state after `last` plus `accepted_len` drafts, including
    /// persistent cache writes made by rejected verification rows.
    pub fn restore_prefix(&mut self, slot: usize, accepted_len: usize) -> Result<()> {
        self.replay_prefix_recurrent(slot, accepted_len)?;
        self.rollback_cache_undo(slot, accepted_len + 1, false)?;
        self.prefix_lens[slot] = 0;
        Ok(())
    }

    /// Batched `restore_prefix` across multiple `(slot, accepted_len)` pairs: executes one
    /// `zf_gdn_replay_prefix128_batch` per GDN layer across all slots instead of serial per-slot launches.
    pub fn restore_prefix_batch(&mut self, items: &[(usize, usize)]) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if items.len() == 1 {
            return self.restore_prefix(items[0].0, items[0].1);
        }
        let sd = self.cfg.spec_draft;
        let gdn_r1_cap = self.gdn_rank1_cap;
        let n = self.prefix_gdn_layers;
        let n_full = self.prefix_kv_layers.max(self.slots.n_full);
        let k = items.len();
        for &(slot, acc) in items {
            ensure!(acc < sd && self.prefix_lens[slot] > acc + 1, "missing proper verification prefix");
        }
        ensure!(k <= self.cfg.max_seqs, "restore_prefix_batch of {k} items exceeds max_seqs {}", self.cfg.max_seqs);
        let any_replay = self.gdn_ring_cap > 0
            && items.iter().any(|&(slot, _)| slot < self.total_slots && self.gdn_slot_used_replay[slot]);
        let mut non_replay_items: Vec<(usize, usize)> = Vec::new();
        if any_replay {
            self.sync_gdn_ring_len_host()?;
            for &(slot, acc) in items {
                if slot < self.total_slots && self.gdn_slot_used_replay[slot] {
                    self.gdn_ring_len_host.as_mut_slice()[slot] = self.gdn_ring_pending_base[slot] + (acc + 1) as i32;
                    self.gdn_slot_used_replay[slot] = false;
                    self.gdn_ring_len_dirty = true;
                } else {
                    non_replay_items.push((slot, acc));
                }
            }
        }
        self.upload_gdn_buf_sel()?;
        if self.restore_meta_pending {
            self.restore_meta_done.synchronize().context("restore_prefix_batch")?;
            self.restore_meta_pending = false;
            self.undo_spans_pending.fill(false);
        }
        {
            let h = self.restore_meta.0.as_mut_slice();
            for (i, &(slot, acc)) in items.iter().enumerate() {
                h[i] = slot as i32;
                h[k + i] = acc as i32;
            }
        }
        unsafe {
            self.stream.h2d(self.restore_meta.1.ptr(), self.restore_meta.0.as_ptr().cast(), 2 * k * 4)?;
        }
        self.restore_meta_done.record(&self.stream)?;
        self.restore_meta_pending = true;
        let d_slots = self.restore_meta.1.as_ptr::<i32>();
        let d_accs = self.restore_meta.1.at::<i32>(k);
        let buf_sel = if self.gdn_pingpong { self.gdn_buf_sel_dev.as_ptr::<i32>() } else { ptr::null() };
        let hv = self.arch.linear_v_heads as i32;
        let mut fallback_d2d = Vec::new();
        if !any_replay {
            for r in &self.gdn_ssm[..n] {
                if let Some(ref r1) = r.rank1 {
                    kcheck(
                        unsafe {
                            ffi::zf_gdn_replay_prefix128_batch(
                                r.pool.as_ptr(),
                                r.prefixes.as_ref().expect("prefix arena").as_ptr(),
                                r1.as_ptr(),
                                d_slots,
                                d_accs,
                                k as i32,
                                gdn_r1_cap as i32,
                                hv,
                                buf_sel,
                                self.stream.raw(),
                            )
                        },
                        "zf_gdn_replay_prefix128_batch",
                    )?;
                } else {
                    let src = r.prefixes.as_ref().expect("prefix arena").as_ptr::<u8>();
                    for &(slot, acc) in items {
                        fallback_d2d.push((
                            unsafe { r.pool.as_ptr::<u8>().add(slot * r.stride) }.cast(),
                            unsafe { src.add((slot * sd + acc) * r.stride) }.cast_const().cast(),
                            r.stride,
                        ));
                    }
                }
            }
        } else if !non_replay_items.is_empty() {
            for &(slot, acc) in &non_replay_items {
                for r in &self.gdn_ssm[..n] {
                    if let Some(ref r1) = r.rank1 {
                        kcheck(
                            unsafe {
                                ffi::zf_gdn_replay_prefix128(
                                    r.pool.as_ptr(),
                                    r.prefixes.as_ref().expect("prefix arena").as_ptr(),
                                    r1.as_ptr(),
                                    slot as i32,
                                    acc as i32,
                                    gdn_r1_cap as i32,
                                    hv,
                                    buf_sel,
                                    self.stream.raw(),
                                )
                            },
                            "zf_gdn_replay_prefix128",
                        )?;
                    } else {
                        let src = r.prefixes.as_ref().expect("prefix arena").as_ptr::<u8>();
                        fallback_d2d.push((
                            unsafe { r.pool.as_ptr::<u8>().add(slot * r.stride) }.cast(),
                            unsafe { src.add((slot * sd + acc) * r.stride) }.cast_const().cast(),
                            r.stride,
                        ));
                    }
                }
            }
        }
        let regions = self.gdn_conv[..n]
            .iter()
            .chain(self.ple_conv.iter())
            .chain(&self.idx_tail[..n_full])
            .chain(self.sealkv_tail.iter().take(n_full));
        for r in regions {
            let src = r.prefixes.as_ref().expect("prefix arena").as_ptr::<std::ffi::c_void>();
            if (r.stride & 3) == 0 {
                kcheck(
                    unsafe {
                        ffi::zf_restore_prefix_region(
                            r.pool.as_ptr(),
                            src,
                            d_slots,
                            d_accs,
                            k as i32,
                            sd as i32,
                            r.stride as i32,
                            self.stream.raw(),
                        )
                    },
                    "zf_restore_prefix_region",
                )?;
            } else {
                let src_u8 = src.cast::<u8>();
                for &(slot, acc) in items {
                    fallback_d2d.push((
                        unsafe { r.pool.as_ptr::<u8>().add(slot * r.stride) }.cast(),
                        unsafe { src_u8.add((slot * sd + acc) * r.stride) }.cast_const().cast(),
                        r.stride,
                    ));
                }
            }
        }
        unsafe { self.stream.d2d_batch(&fallback_d2d)? };
        for &(slot, acc) in items {
            self.rollback_cache_undo(slot, acc + 1, false)?;
            self.prefix_lens[slot] = 0;
        }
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
        self.loopres_stage_graphs.clear();
        self.wsp_version = st.version;
        Ok(())
    }

    pub fn set_dloop_config(&mut self, cfg: super::spec_drafter::DLoopConfig) -> Result<()> {
        cfg.validate()?;
        self.dloop_cfg = cfg;
        Ok(())
    }

    pub fn dloop_config(&self) -> super::spec_drafter::DLoopConfig {
        self.dloop_cfg
    }

    pub fn kv_surgeon_sidecar(&self) -> Option<&super::kv_surgeon::KvSurgeonSidecar> {
        self.kv_surgeon.as_ref()
    }

    /// Index of the first QSA attention layer in the hybrid stack (`3` on Qwen4-35B-A3B: layers 0, 1, 2 are GDN).
    pub fn first_qsa_layer(&self) -> usize {
        self.arch.layer_types.iter().position(|&l| l == LayerKind::Full).unwrap_or(0)
    }

    /// Brief 12 #3 (`CatchUp`, OpenReview #15833): hybrid `30 GDN + 10 QSA` partial prefix recovery.
    ///
    /// When QSA KV blocks in the Radix tree extend past the deepest live GDN checkpoint, replays ONLY
    /// the pre-first-QSA GDN layers (`0..first_qsa_layer`, with `ple_block` where present) across the
    /// CatchUp tail `[start_pos .. start_pos + tokens.len())` in chunks of `max_tokens`. Zero QSA KV
    /// layers (`first_qsa_layer..num_layers`) are touched, preserving all recovered QSA KV pages untouched.
    /// Returns the number of GDN layers replayed (`first_qsa_layer`).
    pub fn catchup_replay_gdn_prefix(
        &mut self,
        slot: usize,
        tokens: &[u32],
        start_pos: usize,
        prev: &[u32],
    ) -> Result<usize> {
        let first_qsa = self.first_qsa_layer();
        if tokens.is_empty() || first_qsa == 0 {
            return Ok(first_qsa);
        }
        self.flush_gdn_replay_ring(slot)?;
        let hc = self.arch.hc_count;
        let chunk_max = self.cfg.max_tokens;
        let res = self.s.res.as_ptr::<f32>();
        let mut off = 0usize;
        while off < tokens.len() {
            let end = (off + chunk_max).min(tokens.len());
            let chunk = &tokens[off..end];
            let chunk_pos = start_pos + off;
            let mut full_prev = Vec::with_capacity(prev.len() + off);
            full_prev.extend_from_slice(prev);
            full_prev.extend_from_slice(&tokens[..off]);
            let seq = [StepSeq { slot, tokens: chunk, start_pos: chunk_pos, prev: &full_prev, all_logits: false }];
            let f = self.fill_meta(false, seq.iter().map(|s| (s.slot, s.tokens, s.start_pos, s.all_logits, None)))?;
            self.upload_ple(&seq, f.t)?;
            self.embed_tokens(f.tokens, f.t, hc, res)?;
            for layer in 0..first_qsa {
                let lw = &self.w.layers[layer];
                if lw.ple.is_some() {
                    self.ple_block(lw, res, &f)?;
                }
                let have_bf16 = self.hc_pre(res, &lw.attn_hc, f.t)?;
                self.layer_body(
                    lw,
                    layer,
                    res,
                    &f,
                    self.slots.gdn_slot(layer, 0),
                    None,
                    KvRoundMode::Commit,
                    ptr::null(),
                    have_bf16,
                    None,
                    false,
                )?;
                self.hc_post(res, &lw.mlp_hc, ptr::null(), f.t)?;
            }
            off = end;
        }
        Ok(first_qsa)
    }

    pub fn info_json(&self) -> Value {
        let (free, total) = mem_info().unwrap_or((0, 0));
        let gib = (1u64 << 30) as f64;
        let mut out = json!({
            "vocab": self.arch.vocab_size,
            "layers": self.arch.num_layers(),
            "max_loops": self.loop_cfg.as_ref().map_or(1, |l| l.max_loops),
            "loop_mode": self.loop_cfg.as_ref().map(|l| match l.mode { LoopMode::UpLoop => "uploop", LoopMode::Block => "block", LoopMode::GatedWorkspace => "gated_workspace", LoopMode::LoopRes => "loopres" }),
            "tau_p1": self.cfg.tau_p1,
            "tau_p2": self.cfg.tau_p2,
            "gdn_cache_layers": self.slots.n_gdn_cache_layers(),
            "kv_cache_layers": self.slots.n_kv_cache_layers(),
            "trunk_cache_layers": self.slots.n_gdn_cache_layers() + self.slots.n_trunk_kv_layers(),
            "extra_kv_slots": self.slots.n_extra_kv_slots(),
            "loopres_sidecar": self.w.loopres.is_some(),
            "loopres_gdhc_bridge": self.w.loopres.as_ref().is_some_and(|w| w.has_gdhc()),
            "extra_gdn_slots": self.slots.n_extra_gdn_slots(),
            "cache_policy": if let (Some(_), Some(lr_w)) = (&self.loopres, &self.w.loopres) {
                Some(lr_w.cfg.cache_policy_label(self.cfg.flashloop.shares_base_kv()))
            } else {
                self.workspace.as_ref().map(|_| "commit_p1")
            },
            "loopres_early_exit": self.loopres.is_some()
                && self.w.loopres.as_ref().is_some_and(|lr_w| {
                    lr_w.cfg.early_exit_active(
                        lr_w.has_v2_adaptive(),
                        self.cfg.loopres_early_exit,
                        self.loop_cfg.as_ref().map_or(1, |l| l.max_loops),
                    )
                }),
            "flashloop_enabled": self.cfg.flashloop.enabled,
            "flashloop_kv_policy": self.cfg.flashloop.kv_policy.as_str(),
            "halt_probe": self.cfg.halt_probe.as_str(),
            "lite_halt_probe": self.cfg.lite_halt_probe.is_some(),
            "coda_kv_offload": self.cfg.coda_kv_offload,
            "coda_host_gib": self.cfg.coda_host_gib,
            "embed_host_pinned": self.w.embed_host_mapped,
            "expert_host_offload": self.cfg.expert_host_offload,
            "resident_experts_gib": self.cfg.resident_experts_gib,
            "gpu_expert_layers": self.w.gpu_expert_layers,
            "host_expert_layers": self.w.host_expert_layers,
            "gpu_expert_gib": self.w.gpu_expert_bytes as f64 / gib,
            "host_expert_gib": self.w.host_expert_bytes as f64 / gib,
            "host_mapped_weights_gib": self.w.host_mapped_bytes as f64 / gib,
            "kv_dtype": self.cfg.kv_dtype.as_str(),
            "kv_blocks": self.n_blocks,
            "aux_slot": self.cfg.aux_slot,
            "aux_kv_blocks": self.n_aux_blocks,
            "gpu_ckpts": self.ckpt_gpu.len(),
            "cpu_ckpts": self.ckpt_cpu.len(),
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
            "dflash2_loaded": self.dflash2_rt.is_some(),
            "dflash2_quant": self.dflash2_rt.as_ref().map(|r| r.weight_quant.as_str()),
            "dflash2_lm_head_quant": self.dflash2_rt.as_ref().map(|r| r.lm_head_quant.as_str()),
            "dflash2_drafter_lm_head_active": self.dflash2_rt.as_ref().map(|r| r.has_drafter_lm_head(&self.w)),
            "draft_lm_head_qtype": self.w.draft_lm_head_qtype_name(),
            "draft_lm_head_mib": self.w.draft_lm_head_bf16.as_ref().map_or(0.0, |l| l.bytes() as f64 / (1u64 << 20) as f64),
            "draft_vocab": self.w.draft_vocab,
            "draft_prefix_cap": self.w.draft_prefix_cap,
            "draft_tail_start": self.w.draft_tail_start,
            "draft_cuda_graph_enabled": self.dflash2_rt.as_ref().map(|r| r.draft_cuda_graph),
            "dflash2_draft_graphs_cached": self.dflash2_rt.as_ref().map(|r| r.draft_graphs.len()),
            "dflash2_ctx_ring_graphs_cached": self.dflash2_rt.as_ref().map(|r| r.ctx_ring_graphs.len()),
            "dflash2_verify_graphs_cached": self.dflash2_rt.as_ref().map(|r| r.verify_graphs.len()),
            "spec_adaptive_k": self.cfg.spec_adaptive_k,
            "nvfp4_moe_group_min_t": self.nvfp4_moe_group_min_t,
            "moe_hfma2": self.moe_hfma2,
            "moe_prepack_h2": self.moe_prepack_h2,
            "mtp_batch_verify_graphs_cached": self.mtp_batch_verify_graphs.len(),
            "fp8_scaled_topk_max_rows": self.fp8_scaled_topk_max_rows,
            "gdn_verify_chunk": self.gdn_verify_chunk,
            "loopmax_drafter_loaded": self.loopmax_rt.is_some(),
            "loopmax_drafter_mib": self.loopmax_rt.as_ref().map_or(0.0, |r| r.total_bytes as f64 / (1u64 << 20) as f64),
            "zero_entropy_spec": self.cfg.zero_entropy_spec,
            "jetflash_enabled": self.cfg.jetflash.enabled,
            "jetflash_jacobi_steps": self.cfg.jetflash.jacobi_steps,
            "jetflash_max_nodes": self.cfg.jetflash.max_tree_nodes,
            "hyperspec_enabled": self.cfg.hyperspec.enabled,
            "loopmax_min_match": self.cfg.hyperspec.loopmax.min_match,
            "dneo_mofa_enabled": self.cfg.hyperspec.dneo_mofa || self.dflash2_rt.as_ref().is_some_and(|r| r.has_dneo_mofa()),
            "dneo_rejection_memory_cap": self.cfg.hyperspec.dneo_rejection_memory_cap,
            "dspine_bridge_enabled": self.cfg.hyperspec.dspine_bridge || self.dflash2_rt.as_ref().is_some_and(|r| r.has_dspine_bridge()),
            "verify_cliff_control": self.cfg.hyperspec.verify_cliff_control,
            "dfly2_zero_kv": self.cfg.hyperspec.dfly2_zero_kv || self.dflash2_rt.as_ref().is_some_and(|r| r.dfly2_zero_kv),
            "narrowspec_folded": self.cfg.hyperspec.narrowspec_folded || self.dflash2_rt.as_ref().is_some_and(|r| r.has_narrow_folded_lm_head()),
            "pando_cpd_coupling": self.cfg.hyperspec.pando_cpd_coupling,
            "tenant_isolation": self.cfg.hyperspec.tenant_isolation,
            "strict_real_eos_default": true,
            "graph_oom_eager_fallback": self.graph_oom_disabled,
        });
        let extra = json!({
            "nvfp4_moe_lowm_dedup": self.nvfp4_moe_lowm_dedup,
            "ple_mmap": self.ple_mmap,
            "gdn_treewy": self.gdn_treewy,
            "gdn_replay_ssm_ring_cap": self.gdn_ring_cap,
            "moe_sm120_mma": self.moe_sm120_mma,
            "moe_sm120_mma_mode": self.moe_sm120_mma_mode,
            "moe_sm120_mma_g16": self.moe_sm120_mma > 0 && self.moe_sm120_mma_g16,
            "moe_sm120_mma_min_t": self.moe_sm120_mma_min_t,
            "moe_sm120_mma_group_min_t": self.moe_sm120_mma_group_min_t,
            "dora_fused": self.dora_fused_mode != DoraFusedMode::Off,
            "dora_fused_mode": self.dora_fused_mode.as_str(),
            "dora_fused_max_m": ffi::ZF_DORA_FUSED_MAX_M,
            "sealkv_tail_blocks": self.sealkv_tail_blocks,
            "opt_block_verify": self.opt_block_verify,
            "mf_prune_enabled": self.dflash2_mf_prune.enabled,
            "mf_prune_surv_tau": self.dflash2_mf_prune.surv_tau,
            "mf_prune_ent_tau": self.dflash2_mf_prune.ent_tau,
            "mf_prune_min_k": self.dflash2_mf_prune.min_k,
            "mean_gamma_eff": self.dflash2_mf_prune_stats.mean_gamma_eff(),
            "mean_saved_verify_tokens": self.dflash2_mf_prune_stats.mean_saved_verify_tokens(),
            "foresight_enabled": self.dflash2_async_foresight.enabled,
            "foresight_conf_tau": self.dflash2_async_foresight.conf_tau,
            "foresight_launches": self.dflash2_foresight_sm.stats.launches,
            "foresight_hits": self.dflash2_foresight_sm.stats.hits,
            "foresight_misses": self.dflash2_foresight_sm.stats.misses,
            "foresight_hit_rate": self.dflash2_foresight_sm.stats.hit_rate(),
            "foresight_avg_verify_trunc": self.dflash2_foresight_sm.stats.avg_verify_trunc(),
            "shared_expert_nvfp4": self.shared_expert_nvfp4,
            "tree_spec": self.tree_spec,
            "treespark_cuda_graph": self.treespark_cuda_graph,
            "treespark_verify_graphs_cached": self.treespark_rt.as_ref().map_or(0, |r| r.verify_graphs.len()),
            "treespark_commit_graph": self.treespark_commit_graph,
            "treespark_commit_graphs_cached": self.treespark_rt.as_ref().map_or(0, |r| r.commit_graphs.len()),
            "dflash2_ring_slots": self.dflash2_rt.as_ref().map_or(0, |r| r.n_ring_slots),
            "dflash2_gpu_tree": self.dflash2_gpu_tree,
            "dloop_passes": self.dloop_cfg.max_passes,
            "dloop_gate": self.dloop_cfg.confidence_gate,
            "ddtree_branches": self.dloop_cfg.tree_branches,
            "kv_surgeon_loaded": self.kv_surgeon.is_some(),
            "kv_surgeon_ratio": self.kv_surgeon.as_ref().map(super::kv_surgeon::KvSurgeonSidecar::compression_ratio),
            "first_qsa_layer": self.first_qsa_layer(),
            "dora_delta_sha": self.w.dora_delta_sha,
            "dora_active_branches": self.w.dora_active_branches,
            "dora_mib": self.w.dora_bytes as f64 / (1u64 << 20) as f64,
            "ple": self.ple.is_some(),
            "cram": self.w.loop_w.is_some(),
            "halt_router": self.w.loop_w.as_ref().is_some_and(|l| l.halt.is_some()),
            "overrefusal_layers": self.w.overrefusal.as_ref().map_or(0, |o| o.strength.iter().filter(|&&s| s != 0.0).count()),
            "wsp_version": self.wsp_version,
            "steering": self.steering.is_some(),
            "ncm_sidecar": self.ncm.is_some(),
            "decision_sidecar": self.decision.is_some(),
            "spotlight": true,
            "spotlight_profile": self.spotlight_profile.name,
            "rerank": true,
            "embed_sidecar": self.embed_sidecar.is_some(),
            "embed_mode": self.default_embed_mode_label(),
            "action_predictor_loaded": self.action_predictor.is_some(),
            "action_predictor_mib": self.action_predictor.as_ref().map_or(0.0, |a| a.vram_bytes as f64 / (1u64 << 20) as f64),
            "action_predictor_stop_layer": self.action_predictor.as_ref().map(|a| a.cfg().preferred_stop_layer),
            "action_predictor_sessions": self.action_predictor.as_ref().map_or(0, |a| a.sessions.len()),

            "state_probe": true,
            "c_abi_version": crate::plugin::ZF_ABI_VERSION,
            "plugins": self.plugins.list(),
            "ncm_target_encoder": self.ncm.as_ref().is_some_and(NcmSidecar::has_target_encoder),
            "ncm_cram": self.ncm.as_ref().is_some_and(NcmSidecar::has_cram),
            "ncm_ebm": self.ncm.as_ref().is_some_and(NcmSidecar::has_ebm),
            "ncm_diffuser": self.ncm.as_ref().is_some_and(NcmSidecar::has_diffuser),
            "ncm_diffuser_k": self.ncm.as_ref().map_or(0, NcmSidecar::diffuser_k),
            "ncm_breadth_k": self.ncm.as_ref().map_or(0, NcmSidecar::breadth_k),
            "ncm_mib": self.ncm.as_ref().map_or(0.0, |n| n.total_bytes() as f64 / (1u64 << 20) as f64),
            "ncm_alpha": self.ncm.as_ref().map(|n| n.alpha()),
            "ncm_alpha_tanh": self.ncm.as_ref().map(|n| n.alpha_tanh()),
            "qsa_compress_ratio": self.arch.indexer_compress_ratio,
            "cuda_graphs": self.cfg.cuda_graphs,
            "expert_dma_stage_cap": self.expert_stage.as_ref().map_or(0, |s| s.borrow().stage_cap),
            "expert_dma_stage_mib": self.expert_stage.as_ref().map_or(0.0, |s| s.borrow().vram_bytes() as f64 / (1u64 << 20) as f64),
            "captured_graphs": self.graphs.len(),
            "mtp_captured_graphs": self.mtp_graphs.len(),
            "snapshot_captured_graphs": self.snapshot_graphs.len(),
            "load_time_s": self.load_time_s,
        });
        if let (Some(dst), Some(src)) = (out.as_object_mut(), extra.as_object()) {
            for (k, v) in src {
                dst.insert(k.clone(), v.clone());
            }
            dst.insert("hybridspec_enabled".into(), json!(self.dflash2_hybridspec.enabled));
            dst.insert("hybridspec_base_ms".into(), json!(self.dflash2_hybridspec.base_ms));
            dst.insert("hybridspec_per_tok_ms".into(), json!(self.dflash2_hybridspec.per_tok_ms));
            dst.insert("hybridspec_min_w".into(), json!(self.dflash2_hybridspec.min_w));
            dst.insert("hybridspec_steps".into(), json!(self.dflash2_hybridspec_stats.steps));
            dst.insert("hybridspec_avg_width".into(), json!(self.dflash2_hybridspec_stats.avg_width()));
            dst.insert("foresight_backend_mode".into(), json!(self.dflash2_foresight_backend_mode()));
            dst.insert("foresight_free_conf_tau".into(), json!(self.dflash2_async_foresight.free_conf_tau));
            dst.insert("nvfp4_moe_lowm_dedup_min_t".into(), json!(self.nvfp4_moe_lowm_dedup_min_t));
            dst.insert("nvfp4_moe_lowm_hfma2".into(), json!(self.nvfp4_moe_lowm_hfma2));
        }
        out
    }

    /// Mission #30 + #37 + #38 + #39 + #40: Compact DFlash-2, draft-NVFP4/FP8 shortlist, GDN
    /// chunk-8, MoE HFMA2 pre-pack, batched MTP verify & adaptive spec-dec telemetry snapshot.
    pub fn dflash2_telemetry_json(&self) -> Value {
        let mut out = json!({
            "dflash2_loaded": self.dflash2_rt.is_some(),
            "dflash2_quant": self.dflash2_rt.as_ref().map(|r| r.weight_quant.as_str()),
            "dflash2_lm_head_quant": self.dflash2_rt.as_ref().map(|r| r.lm_head_quant.as_str()),
            "dflash2_drafter_lm_head_active": self.dflash2_rt.as_ref().map(|r| r.has_drafter_lm_head(&self.w)),
            "draft_lm_head_qtype": self.w.draft_lm_head_qtype_name(),
            "draft_lm_head_mib": self.w.draft_lm_head_bf16.as_ref().map_or(0.0, |l| l.bytes() as f64 / (1u64 << 20) as f64),
            "draft_vocab": self.w.draft_vocab,
            "draft_prefix_cap": self.w.draft_prefix_cap,
            "draft_tail_start": self.w.draft_tail_start,
            "nvfp4_moe_group_min_t": self.nvfp4_moe_group_min_t,
            "nvfp4_moe_lowm_dedup": self.nvfp4_moe_lowm_dedup,
            "ple_mmap": self.ple_mmap,
            "moe_hfma2": self.moe_hfma2,
            "moe_prepack_h2": self.moe_prepack_h2,
            "moe_sm120_mma": self.moe_sm120_mma,
            "moe_sm120_mma_mode": self.moe_sm120_mma_mode,
            "moe_sm120_mma_g16": self.moe_sm120_mma > 0 && self.moe_sm120_mma_g16,
            "moe_sm120_mma_min_t": self.moe_sm120_mma_min_t,
            "moe_sm120_mma_group_min_t": self.moe_sm120_mma_group_min_t,
            "dora_fused": self.dora_fused_mode != DoraFusedMode::Off,
            "dora_fused_mode": self.dora_fused_mode.as_str(),
            "dora_fused_max_m": ffi::ZF_DORA_FUSED_MAX_M,
            "sealkv_tail_blocks": self.sealkv_tail_blocks,
            "opt_block_verify": self.opt_block_verify,
            "mf_prune_enabled": self.dflash2_mf_prune.enabled,
            "mf_prune_surv_tau": self.dflash2_mf_prune.surv_tau,
            "mf_prune_ent_tau": self.dflash2_mf_prune.ent_tau,
            "mf_prune_min_k": self.dflash2_mf_prune.min_k,
            "mean_gamma_eff": self.dflash2_mf_prune_stats.mean_gamma_eff(),
            "mean_saved_verify_tokens": self.dflash2_mf_prune_stats.mean_saved_verify_tokens(),
            "foresight_enabled": self.dflash2_async_foresight.enabled,
            "foresight_conf_tau": self.dflash2_async_foresight.conf_tau,
            "foresight_launches": self.dflash2_foresight_sm.stats.launches,
            "foresight_hits": self.dflash2_foresight_sm.stats.hits,
            "foresight_misses": self.dflash2_foresight_sm.stats.misses,
            "foresight_hit_rate": self.dflash2_foresight_sm.stats.hit_rate(),
            "foresight_avg_verify_trunc": self.dflash2_foresight_sm.stats.avg_verify_trunc(),
            "shared_expert_nvfp4": self.shared_expert_nvfp4,
            "tree_spec": self.tree_spec,
            "treespark_cuda_graph": self.treespark_cuda_graph,
            "treespark_verify_graphs_cached": self.treespark_rt.as_ref().map_or(0, |t| t.verify_graphs.len()),
            "treespark_commit_graph": self.treespark_commit_graph,
            "treespark_commit_graphs_cached": self.treespark_rt.as_ref().map_or(0, |t| t.commit_graphs.len()),
            "dflash2_ring_slots": self.dflash2_rt.as_ref().map_or(0, |r| r.n_ring_slots),
            "dflash2_gpu_tree": self.dflash2_gpu_tree,
            "mtp_batch_verify_graphs_cached": self.mtp_batch_verify_graphs.len(),
            "fp8_scaled_topk_max_rows": self.fp8_scaled_topk_max_rows,
            "gdn_verify_chunk": self.gdn_verify_chunk,
            "gdn_treewy": self.gdn_treewy,
            "gdn_replay_ssm_ring_cap": self.gdn_ring_cap,
            "draft_cuda_graph_enabled": self.dflash2_rt.as_ref().map(|r| r.draft_cuda_graph),
            "dflash2_draft_graphs_cached": self.dflash2_rt.as_ref().map(|r| r.draft_graphs.len()),
            "dflash2_ctx_ring_graphs_cached": self.dflash2_rt.as_ref().map(|r| r.ctx_ring_graphs.len()),
            "dflash2_verify_graphs_cached": self.dflash2_rt.as_ref().map(|r| r.verify_graphs.len()),
            "spec_adaptive_k": self.cfg.spec_adaptive_k,
            "m31_fused_lm_topk": self.dflash2_rt.as_ref().map(|r| r.use_fused_lm_topk),
            "m31_multilayer_prefix_replay": self.gdn_replay_ptrs_dev.is_some() && self.prefix_copy_descs_dev.is_some(),
        });
        if let Some(dst) = out.as_object_mut() {
            dst.insert("hybridspec_enabled".into(), json!(self.dflash2_hybridspec.enabled));
            dst.insert("hybridspec_base_ms".into(), json!(self.dflash2_hybridspec.base_ms));
            dst.insert("hybridspec_per_tok_ms".into(), json!(self.dflash2_hybridspec.per_tok_ms));
            dst.insert("hybridspec_min_w".into(), json!(self.dflash2_hybridspec.min_w));
            dst.insert("hybridspec_steps".into(), json!(self.dflash2_hybridspec_stats.steps));
            dst.insert("hybridspec_avg_width".into(), json!(self.dflash2_hybridspec_stats.avg_width()));
            dst.insert("foresight_backend_mode".into(), json!(self.dflash2_foresight_backend_mode()));
            dst.insert("foresight_free_conf_tau".into(), json!(self.dflash2_async_foresight.free_conf_tau));
            dst.insert("nvfp4_moe_lowm_dedup_min_t".into(), json!(self.nvfp4_moe_lowm_dedup_min_t));
            dst.insert("nvfp4_moe_lowm_hfma2".into(), json!(self.nvfp4_moe_lowm_hfma2));
        }
        out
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
            self.row_ids = Some(staged::<i32>(r)?);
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

    fn ensure_tile_topk(&mut self, rows: usize, n_tiles: usize, k: usize) -> Result<()> {
        let need = rows.saturating_mul(n_tiles).saturating_mul(k);
        if need > self.tile_topk_cap || self.tile_topk_ids.is_none() {
            let cap = need.max(1);
            self.tile_topk_ids = Some(DeviceBuffer::alloc(cap * 4)?);
            self.tile_topk_vals = Some(DeviceBuffer::alloc(cap * 4)?);
            self.tile_topk_cap = cap;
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
        self.flush_gdn_replay_ring(seq_slot)?;
        self.slot_to_dev(seq_slot, self.ckpt_gpu[gpu_slot].as_ptr())
    }
    fn save_prefix_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize, prefix_idx: usize) -> Result<()> {
        ensure!(!self.snapshots.is_empty(), "speculative snapshots required for save_prefix_to_gpu");
        let was_replay = self.gdn_ring_cap > 0 && seq_slot < self.total_slots && self.gdn_slot_used_replay[seq_slot];
        let (saved_ring_len, saved_base) = if was_replay {
            (self.gdn_ring_len_host.as_slice()[seq_slot], self.gdn_ring_pending_base[seq_slot])
        } else {
            (0, 0)
        };
        // Preserve the slot's post-step live recurrent state while replaying the earlier page-boundary prefix.
        self.slot_to_dev(seq_slot, self.snapshots[seq_slot].as_ptr())?;
        let res = (|| -> Result<()> {
            self.replay_prefix_recurrent(seq_slot, prefix_idx)?;
            if was_replay {
                self.flush_gdn_replay_ring(seq_slot)?;
            }
            self.slot_to_dev(seq_slot, self.ckpt_gpu[gpu_slot].as_ptr())
        })();
        let restore_res = self.dev_to_slot(self.snapshots[seq_slot].as_ptr(), seq_slot);
        if was_replay {
            self.sync_gdn_ring_len_host()?;
            self.gdn_ring_len_host.as_mut_slice()[seq_slot] = saved_ring_len;
            self.gdn_ring_pending_base[seq_slot] = saved_base;
            self.gdn_slot_used_replay[seq_slot] = true;
            self.gdn_ring_len_dirty = true;
        }
        res?;
        restore_res
    }
    fn save_to_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.flush_gdn_replay_ring(seq_slot)?;
        self.slot_to_host(seq_slot, self.ckpt_cpu[cpu_slot].as_ptr())
    }
    fn save_prefix_to_cpu(&mut self, cpu_slot: usize, seq_slot: usize, prefix_idx: usize) -> Result<()> {
        ensure!(!self.snapshots.is_empty(), "speculative snapshots required for save_prefix_to_cpu");
        let was_replay = self.gdn_ring_cap > 0 && seq_slot < self.total_slots && self.gdn_slot_used_replay[seq_slot];
        let (saved_ring_len, saved_base) = if was_replay {
            (self.gdn_ring_len_host.as_slice()[seq_slot], self.gdn_ring_pending_base[seq_slot])
        } else {
            (0, 0)
        };
        self.slot_to_dev(seq_slot, self.snapshots[seq_slot].as_ptr())?;
        let res = (|| -> Result<()> {
            self.replay_prefix_recurrent(seq_slot, prefix_idx)?;
            if was_replay {
                self.flush_gdn_replay_ring(seq_slot)?;
            }
            self.slot_to_host(seq_slot, self.ckpt_cpu[cpu_slot].as_ptr())
        })();
        let restore_res = self.dev_to_slot(self.snapshots[seq_slot].as_ptr(), seq_slot);
        if was_replay {
            self.sync_gdn_ring_len_host()?;
            self.gdn_ring_len_host.as_mut_slice()[seq_slot] = saved_ring_len;
            self.gdn_ring_pending_base[seq_slot] = saved_base;
            self.gdn_slot_used_replay[seq_slot] = true;
            self.gdn_ring_len_dirty = true;
        }
        res?;
        restore_res
    }
    fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> Result<()> {
        unsafe { self.stream.d2h(self.ckpt_cpu[cpu_slot].as_ptr().cast(), self.ckpt_gpu[gpu_slot].ptr(), self.slot_state_bytes) }
    }
    fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.prefix_lens[seq_slot] = 0;
        self.reset_gdn_replay_slot(seq_slot)?;
        self.trunk_undo[seq_slot].clear();
        self.mtp_undo[seq_slot].clear();
        if let Some(ref mut ts) = self.treespark_rt {
            ts.invalidate_slot(seq_slot);
        }
        self.invalidate_dflash2_ring_slot(seq_slot);
        self.dev_to_slot(self.ckpt_gpu[gpu_slot].as_ptr(), seq_slot)
    }
    fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.prefix_lens[seq_slot] = 0;
        self.reset_gdn_replay_slot(seq_slot)?;
        self.trunk_undo[seq_slot].clear();
        self.mtp_undo[seq_slot].clear();
        if let Some(ref mut ts) = self.treespark_rt {
            ts.invalidate_slot(seq_slot);
        }
        self.invalidate_dflash2_ring_slot(seq_slot);
        self.host_to_slot(self.ckpt_cpu[cpu_slot].as_ptr(), seq_slot)
    }
    fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> Result<()> {
        self.flush_gdn_replay_ring(seq_slot)?;
        self.slot_to_dev(seq_slot, self.ckpt_gpu[gpu_slot].as_ptr())
    }
}

impl PoolBackend for Engine {
    fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> {
        ensure!(slot < self.total_slots, "slot {slot} out of range (total_slots {})", self.total_slots);
        ensure!(start + blocks.len() <= self.max_blocks, "block table overflow for slot {slot}");
        let blk_limit = self.n_blocks + self.n_aux_blocks;
        let row = slot * self.max_blocks;
        for (j, &b) in blocks.iter().enumerate() {
            ensure!((b as usize) < blk_limit, "block id {b} out of range (limit {blk_limit})");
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
        ensure!(slot < self.total_slots, "slot {slot} out of range (total_slots {})", self.total_slots);
        self.prefix_lens[slot] = 0;
        self.reset_gdn_replay_slot(slot)?;
        self.slot_rope_delta[slot] = 0;
        if slot < self.cfg.max_seqs {
            self.trunk_undo[slot].clear();
            self.mtp_undo[slot].clear();
        }
        if let Some(ref mut ts) = self.treespark_rt {
            ts.invalidate_slot(slot);
        }
        self.invalidate_dflash2_ring_slot(slot);
        if self.gdn_pingpong && self.gdn_buf_sel_host.as_slice()[slot] != 0 {
            self.sync_gdn_buf_sel_host()?;
            self.gdn_buf_sel_host.as_mut_slice()[slot] = 0;
            self.gdn_buf_sel_dirty = true;
        }
        for r in self.regions() {
            unsafe { self.stream.memset(r.pool.as_ptr::<u8>().add(slot * r.stride).cast::<c_void>(), 0, r.stride)? };
            // `r.prefixes` is allocated for `0..max_seqs` only (aux_slot never participates in spec prefix replay).
            if slot < self.cfg.max_seqs && r.rank1.is_some() {
                if let Some(alt) = &r.prefixes {
                    unsafe { self.stream.memset(alt.as_ptr::<u8>().add(slot * r.stride).cast::<c_void>(), 0, r.stride)? };
                }
            }
        }
        if let Some(ncm) = &mut self.ncm {
            ncm.reset_slot(slot, &self.stream)?;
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
    fn aux_slot_config(&self) -> Option<(usize, u32, usize)> {
        self.cfg.aux_slot.then_some((self.cfg.max_seqs, self.n_blocks as u32, self.n_aux_blocks))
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
    fn max_spec_draft(&self) -> usize {
        self.cfg.spec_draft
    }
    fn has_ncm(&self) -> bool {
        self.ncm.is_some()
    }
    fn ncm_breadth_k(&self) -> usize {
        self.ncm.as_ref().map_or(0, NcmSidecar::breadth_k)
    }
    fn ncm_ebm_prune_params(&self) -> (usize, f32) {
        self.ncm.as_ref().map_or((4, 1.25), |n| (n.ebm_prune_warmup(), n.ebm_prune_delta()))
    }
    fn can_snapshot(&self) -> bool {
        !self.snapshots.is_empty()
    }
    fn cacheable_prefix(&self, opts: &StepOptions) -> bool {
        let _ = opts;
        true
    }
    fn prefix_cache_key(&self, opts: &StepOptions) -> u64 {
        let max_loops = self.loop_cfg.as_ref().map_or(1, |l| l.max_loops);
        let num_loops = opts.num_loops.clamp(1, max_loops);
        let dora_hash = self.w.dora_radix_hash;
        let mix_dora = |base: u64| -> u64 {
            if dora_hash == 0 {
                return base;
            }
            let mut h: u64 = 0xcbf29ce484222325;
            for b in base.to_le_bytes().into_iter().chain(dora_hash.to_le_bytes()) {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
            // Bit 62 isolates adapted Radix roots from unadapted `1..=max_loops` keys.
            h | (1u64 << 62)
        };
        let Some(ws) = &self.workspace else {
            return mix_dora(num_loops as u64);
        };
        if num_loops <= 1 {
            return mix_dora(1);
        }
        // commit_p1 keeps persistent core KV/GDN identical to T=1, while coda
        // KV/GDN depends on loop depth, halt mode/thresholds, and loop_cd_omega.
        // Partition radix roots by all effective workspace options (with bit 63
        // set so workspace keys never collide with plain `1..=max_loops` keys).
        let norm_f32 = |v: f32| -> u32 { if v == 0.0 { 0.0f32.to_bits() } else { v.to_bits() } };
        let omega = opts.loop_cd_omega.unwrap_or(ws.loop_cd_omega);
        let halt_tag: u64 = match opts.halt_mode {
            HaltMode::Off => 0,
            HaltMode::Soft => 1,
            HaltMode::EarlyExit => 2,
            HaltMode::Syndrome => 3,
            HaltMode::PhaseLatch => 4,
            HaltMode::EntropyProbe => 5,
        };
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(&mut h, &(num_loops as u64).to_le_bytes());
        mix(&mut h, &halt_tag.to_le_bytes());
        if matches!(opts.halt_mode, HaltMode::Syndrome | HaltMode::EntropyProbe) {
            mix(&mut h, &norm_f32(opts.tau_p1).to_le_bytes());
            if num_loops >= 3 {
                mix(&mut h, &norm_f32(opts.tau_p2).to_le_bytes());
            }
        }
        mix(&mut h, &norm_f32(omega).to_le_bytes());
        if dora_hash != 0 {
            mix(&mut h, &dora_hash.to_le_bytes());
        }
        h | (1u64 << 63)
    }
    fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> {
        self.forward_seqs(seqs, opts)
    }
    fn forward_mm(&mut self, seqs: &[StepSeq<'_>], mm: &[Option<super::mm::StepMm<'_>>], opts: &StepOptions) -> Result<ForwardOut> {
        self.forward_seqs_mm(seqs, mm, opts)
    }
    fn forward_soft(&mut self, seqs: &[StepSeq<'_>], soft: &[Option<&[(u32, f32)]>], opts: &StepOptions) -> Result<ForwardOut> {
        self.forward_seqs_soft(seqs, soft, opts)
    }
    fn forward_soft_ncm(
        &mut self,
        seqs: &[StepSeq<'_>],
        soft: &[Option<&[(u32, f32)]>],
        ncm_inject: &[bool],
        opts: &StepOptions,
    ) -> Result<ForwardOut> {
        self.forward_seqs_soft_ncm(seqs, soft, ncm_inject, opts)
    }
    fn reset_ncm_slot(&mut self, slot: usize) -> Result<()> {
        if let Some(ncm) = &mut self.ncm {
            ncm.reset_slot(slot, &self.stream)?;
        }
        Ok(())
    }
    fn read_ncm_slot_concept(&mut self, slot: usize) -> Result<Option<Vec<f32>>> {
        if let Some(ncm) = &self.ncm {
            let v = ncm.read_slot_c_hat(slot, &self.stream)?;
            return Ok(Some(v));
        }
        Ok(None)
    }
    fn write_ncm_slot_concept(&mut self, slot: usize, vec: &[f32]) -> Result<bool> {
        if let Some(ncm) = &mut self.ncm {
            ncm.write_slot_c_hat(slot, vec, &self.stream)?;
            return Ok(true);
        }
        Ok(false)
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
        let m = reqs.len();
        ensure!(reqs.iter().all(|r| r.row < n) && m <= n, "invalid target rows");
        self.post.ensure(m, reqs.iter().map(|r| r.penalties.len()).max().unwrap_or(0),
            v.div_ceil(32), reqs.iter().any(|r| r.mask.is_some()))?;
        let contiguous = m == n && reqs.iter().enumerate().all(|(i, r)| r.row == i);
        if !contiguous {
            self.stage_post_row_ids(reqs)?;
        }
        let pb = &self.post;
        let conf = pb.confidence.as_ref().unwrap();
        let row_ids_ptr: *const i32 = if contiguous {
            ptr::null()
        } else {
            pb.row_ids.as_ref().unwrap().1.as_ptr()
        };
        // Parallel batched raw-logit confidence across all M rows (1 block per row) ahead of any penalty/mask edits.
        k!(zf_confidence_batch(
            self.s.logits.as_ptr(),
            v as i32,
            row_ids_ptr,
            m as i32,
            v as i32,
            pb.out_ids.as_ref().unwrap().1.as_ptr(),
            pb.out_vals.as_ref().unwrap().1.as_ptr(),
            conf.1.as_ptr(),
            self.stream.raw()
        ));
        unsafe { self.stream.d2h(conf.0.as_ptr().cast(), conf.1.ptr(), m * 8)?; }
        // process_inner reuses row_ids and performs the single stream.synchronize().
        let results = self.process_inner(src, reqs, !contiguous)?;
        let host = self.post.confidence.as_ref().unwrap().0.as_slice();
        Ok(results.into_iter().zip(host.chunks_exact(2)).map(|(r, s)| {
            (r, Some(ConfidenceStats { self_certainty: s[0], deepconf_top20: s[1] }))
        }).collect())
    }
    fn process_logits_with_ncm_telemetry(
        &mut self,
        src: LogitsSource,
        reqs: &[RowRequest<'_>],
        ncm_slots: &[Option<usize>],
    ) -> Result<Vec<(RowResult, Option<ConfidenceStats>, Option<NcmStepTelemetry>)>> {
        ensure!(reqs.len() == ncm_slots.len(), "ncm_slots length mismatch");
        if src != LogitsSource::Main || reqs.is_empty() || self.ncm.is_none() || ncm_slots.iter().all(|s| s.is_none()) {
            return Ok(self
                .process_logits_with_confidence(src, reqs)?
                .into_iter()
                .map(|(r, c)| (r, c, None))
                .collect());
        }
        let n = self.n_logit_rows;
        ensure!(reqs.iter().all(|r| r.row < n) && reqs.len() <= n, "invalid target rows");
        let mut ncm_items: Vec<(usize, usize)> = Vec::new();
        let mut ncm_idx: Vec<usize> = Vec::new();
        for (i, (&slot_opt, r)) in ncm_slots.iter().zip(reqs.iter()).enumerate() {
            if let Some(slot) = slot_opt {
                ncm_items.push((r.row, slot));
                ncm_idx.push(i);
            }
        }
        // Enqueue predictor + drift/convergence + halt_head BEFORE process()'s single
        // stream.synchronize() (zero extra syncs!).
        self.ncm
            .as_mut()
            .unwrap()
            .enqueue_predict_and_halt(self.s.last_hidden.as_ptr(), &ncm_items, &self.stream, &self.blas)?;
        let conf_res = self.process_logits_with_confidence(src, reqs)?;
        let ncm_ref = self.ncm.as_ref().unwrap();
        let mut telemetry: Vec<Option<NcmStepTelemetry>> = vec![None; reqs.len()];
        for (k, &orig_i) in ncm_idx.iter().enumerate() {
            let raw = ncm_ref.read_step_result(k);
            telemetry[orig_i] = Some(NcmStepTelemetry {
                p_halt: ncm_sigmoid(raw.halt_logit),
                drift_energy: raw.drift_energy,
                conv_var: raw.conv_var,
                surprise_energy: raw.surprise_energy,
                ebm_energy: raw.ebm_energy,
                cram_energy: raw.cram_energy,
            });
        }
        Ok(conf_res
            .into_iter()
            .zip(telemetry)
            .map(|((r, c), t)| (r, c, t))
            .collect())
    }
    fn process_logits_with_ncm(
        &mut self,
        src: LogitsSource,
        reqs: &[RowRequest<'_>],
        ncm_slots: &[Option<usize>],
    ) -> Result<Vec<(RowResult, Option<ConfidenceStats>, Option<f32>)>> {
        Ok(self
            .process_logits_with_ncm_telemetry(src, reqs, ncm_slots)?
            .into_iter()
            .map(|(r, c, t)| (r, c, t.map(|x| x.p_halt)))
            .collect())
    }
    fn process_logits_spec_ncm(
        &mut self,
        reqs: &[RowRequest<'_>],
        ncm_spans: &[(usize, usize, usize)],
    ) -> Result<Option<Vec<(RowResult, Option<ConfidenceStats>, Option<NcmStepTelemetry>)>>> {
        if reqs.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let mut flat_ncm_rows: Vec<usize> = Vec::new();
        let mut packed_spans: Vec<(usize, usize, usize)> = Vec::new();
        let mut req_to_ncm: Vec<Option<usize>> = vec![None; reqs.len()];
        if self.ncm.is_some() && !ncm_spans.is_empty() {
            let n = self.n_logit_rows;
            for &(slot, start, len) in ncm_spans {
                let ncm_start = flat_ncm_rows.len();
                for r in &reqs[start..start + len] {
                    ensure!(r.row < n, "NCM spec logit row {} out of range ({n})", r.row);
                    flat_ncm_rows.push(r.row);
                }
                for k in 0..len {
                    req_to_ncm[start + k] = Some(ncm_start + k);
                }
                packed_spans.push((slot, ncm_start, len));
            }
            self.ncm.as_mut().unwrap().enqueue_predict_and_halt_spec(
                self.s.last_hidden.as_ptr(),
                &flat_ncm_rows,
                &packed_spans,
                &self.stream,
                &self.blas,
            )?;
        }
        let conf_res = self.process_logits_with_confidence(LogitsSource::Main, reqs)?;
        let ncm_ref = self.ncm.as_ref();
        let mut out = Vec::with_capacity(reqs.len());
        for (i, (r, c)) in conf_res.into_iter().enumerate() {
            let tel = req_to_ncm[i].and_then(|k| {
                ncm_ref.map(|ncm| {
                    let raw = ncm.read_step_result(k);
                    NcmStepTelemetry {
                        p_halt: ncm_sigmoid(raw.halt_logit),
                        drift_energy: raw.drift_energy,
                        conv_var: raw.conv_var,
                        surprise_energy: raw.surprise_energy,
                        ebm_energy: raw.ebm_energy,
                        cram_energy: raw.cram_energy,
                    }
                })
            });
            out.push((r, c, tel));
        }
        Ok(Some(out))
    }
    fn commit_ncm_spec_slots(&mut self, commits: &[usize]) -> Result<()> {
        if let Some(ncm) = &mut self.ncm {
            ncm.commit_spec_slots(commits, &self.stream)?;
        }
        Ok(())
    }
    fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()> {
        self.mtp_extend_seqs(seqs)
    }
    fn mtp_extend_mm(&mut self, seqs: &[MtpSeq<'_>], mm: &[Option<super::mm::StepMm<'_>>]) -> Result<()> {
        self.mtp_extend_mm_seqs(seqs, mm)
    }
    fn set_slot_rope_delta(&mut self, slot: usize, delta: i32) {
        if slot < self.slot_rope_delta.len() {
            self.slot_rope_delta[slot] = delta;
        }
    }
    fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> {
        self.mtp_step_seqs(slots, tokens, positions)
    }
    fn mtp_draft_greedy_batch(&mut self, slots: &[usize], step1_positions: &[usize], draft_k: usize) -> Result<Option<Vec<Vec<u32>>>> {
        Ok(Some(Engine::mtp_draft_greedy_batch(self, slots, step1_positions, draft_k)?))
    }
    fn mtp_draft_sampled_batch(
        &mut self,
        slots: &[usize],
        step1_positions: &[usize],
        draft_k: usize,
        params: &[DraftSampleParams],
        uniforms: &[f32],
    ) -> Result<Option<Vec<Vec<(u32, Vec<(u32, f32)>)>>>> {
        Ok(Some(Engine::mtp_draft_sampled_batch(self, slots, step1_positions, draft_k, params, uniforms)?))
    }
    fn has_dflash2(&self) -> bool {
        self.dflash2_rt.is_some()
    }
    fn treespark_capture_root(
        &mut self,
        slot: usize,
        params: &crate::sampling::SamplingParams,
    ) -> Result<bool> {
        self.treespark_capture_root_after_mtp_extend(slot, params)?;
        Ok(true)
    }
    fn treespark_capture_roots(
        &mut self,
        slots: &[usize],
        params: &[&crate::sampling::SamplingParams],
    ) -> Result<bool> {
        self.treespark_capture_roots_after_mtp_extend(slots, params)?;
        Ok(true)
    }
    fn treespark_step(
        &mut self,
        slot: usize,
        anchor: u32,
        base_pos: usize,
        prev: &[u32],
        tree_budget: usize,
        eos: u32,
        params: &crate::sampling::SamplingParams,
        rng: &mut rand::rngs::SmallRng,
    ) -> Result<Option<Vec<u32>>> {
        let (emitted, _d_ms, _v_ms, _c_ms) =
            self.treespark_step_single(slot, anchor, base_pos, prev, tree_budget, eos, params, rng)?;
        Ok(Some(emitted))
    }
    fn treespark_step_batch(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        base_positions: &[usize],
        prevs: &[&[u32]],
        tree_budget: usize,
        eos: u32,
        params: &[&crate::sampling::SamplingParams],
        rngs: &mut [&mut rand::rngs::SmallRng],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        let (emitted, _d_ms, _v_ms, _c_ms) = Engine::treespark_step_batch(
            self,
            slots,
            anchors,
            base_positions,
            prevs,
            tree_budget,
            eos,
            params,
            rngs,
        )?;
        Ok(Some(emitted))
    }
    fn dflash2_ring_slots(&self) -> usize {
        Engine::dflash2_ring_slots(self)
    }
    fn dflash2_draft_k(&self) -> usize {
        Engine::dflash2_draft_k(self)
    }
    fn dflash2_prefill_slot(
        &mut self,
        slot: usize,
        tokens: &[u32],
        params: &crate::sampling::SamplingParams,
        rng: &mut rand::rngs::SmallRng,
    ) -> Result<Option<u32>> {
        if self.dflash2_rt.is_none() {
            return Ok(None);
        }
        Ok(Some(self.dflash2_prefill_for_tree(slot, tokens, params, rng)?))
    }
    fn dflash2_tree_step(
        &mut self,
        slot: usize,
        anchor: u32,
        base_pos: usize,
        prev: &[u32],
        tree_budget: usize,
        eos: u32,
        params: &crate::sampling::SamplingParams,
        rng: &mut rand::rngs::SmallRng,
    ) -> Result<Option<Vec<u32>>> {
        if self.dflash2_rt.is_none() {
            return Ok(None);
        }
        let (emitted, _d_ms, _v_ms, _c_ms) =
            self.dflash2_tree_step_single(slot, anchor, base_pos, prev, tree_budget, eos, params, rng)?;
        Ok(Some(emitted))
    }
    fn dflash2_tree_step_batch(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        base_positions: &[usize],
        prevs: &[&[u32]],
        tree_budget: usize,
        eos: u32,
        params: &[&crate::sampling::SamplingParams],
        rngs: &mut [&mut rand::rngs::SmallRng],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        if self.dflash2_rt.is_none() {
            return Ok(None);
        }
        let (emitted, _d_ms, _v_ms, _c_ms) = Engine::dflash2_tree_step_batch(
            self,
            slots,
            anchors,
            base_positions,
            prevs,
            tree_budget,
            eos,
            params,
            rngs,
        )?;
        Ok(Some(emitted))
    }
    fn dflash2_linear_step_serve(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        base_positions: &[usize],
        prevs: &[&[u32]],
        eos: u32,
        params: &[&crate::sampling::SamplingParams],
        rngs: &mut [&mut rand::rngs::SmallRng],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        Engine::dflash2_linear_step_serve(self, slots, anchors, base_positions, prevs, eos, params, rngs)
    }
    fn dflash2_drain_foresight_slot(&mut self, slot: usize) -> Result<()> {
        Engine::dflash2_drain_foresight_slot(self, slot)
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
    fn save_rollback_snapshot(&mut self, slot: usize) -> Result<()> {
        self.snapshot_transfer(slot, false)?;
        if let Some(ncm) = &self.ncm {
            ncm.save_rollback_slot(slot, &self.stream)?;
        }
        Ok(())
    }
    fn restore_rollback_snapshot(&mut self, slot: usize) -> Result<()> {
        self.prefix_lens[slot] = 0;
        self.trunk_undo[slot].clear();
        self.mtp_undo[slot].clear();
        self.snapshot_transfer(slot, true)?;
        if let Some(ncm) = &self.ncm {
            ncm.restore_rollback_slot(slot, &self.stream)?;
        }
        Ok(())
    }
    fn commit_spec(&mut self, slot: usize) {
        self.trunk_undo[slot].clear();
        self.prefix_lens[slot] = 0;
    }
    fn can_batched_spec(&self, opts: &StepOptions) -> bool {
        let num_loops = opts.num_loops.clamp(1, self.loop_cfg.as_ref().map_or(1, |l| l.max_loops));
        self.is_prefix_causal(num_loops, opts.halt_mode)
    }
    fn can_restore_prefix(&self, opts: &StepOptions) -> bool {
        let num_loops = opts.num_loops.clamp(1, self.loop_cfg.as_ref().map_or(1, |l| l.max_loops));
        self.exact_spec_prefixes(num_loops, opts.halt_mode)
    }
    fn restore_prefix(&mut self, slot: usize, accepted_len: usize) -> Result<()> {
        Engine::restore_prefix(self, slot, accepted_len)
    }
    fn restore_prefix_batch(&mut self, items: &[(usize, usize)]) -> Result<()> {
        Engine::restore_prefix_batch(self, items)
    }
    fn apply_wsp(&mut self, state: &WspState) -> Result<()> {
        self.apply_wsp_state(state)
    }
    fn has_decision(&self) -> bool {
        self.decision.is_some()
    }
    fn run_decision(
        &mut self,
        slot: usize,
        encoded: &super::decision::EncodedRecord,
    ) -> Result<super::decision::DecisionOutput> {
        Engine::run_decision(self, slot, encoded)
    }
    fn run_spotlight(
        &mut self,
        slot: usize,
        req: &super::spotlight::SpotlightRequest,
    ) -> Result<super::spotlight::SpotlightOutput> {
        Engine::run_spotlight(self, slot, req)
    }
    fn run_embed(
        &mut self,
        slot: usize,
        req: &super::spotlight::EmbedRequest,
    ) -> Result<super::spotlight::EmbedOutput> {
        Engine::run_embed(self, slot, req)
    }
    fn run_action_predict(
        &mut self,
        slot: usize,
        req: &super::action_predictor::ActionPredictRequest,
    ) -> Result<super::action_predictor::ActionPredictorOutput> {
        Engine::run_action_predict(self, slot, req)
    }

    fn run_state_probe(
        &mut self,
        slot: usize,
        req: &super::spotlight::StateProbeRequest,
    ) -> Result<super::spotlight::StateProbeOutput> {
        Engine::run_state_probe(self, slot, req)
    }
    fn run_plugin(
        &mut self,
        slot: usize,
        req: &crate::plugin::PluginInvokeRequest,
    ) -> Result<crate::plugin::PluginInvokeOutput> {
        Engine::run_plugin(self, slot, req)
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

#[cfg(test)]
mod lowm_moe_dedup_tests {
    use super::*;

    fn verify_dedup_invariants(topk_idx: &[i32], n_experts: usize) -> LowmDedupPlan {
        let plan = nvfp4_moe_lowm_dedup_pack_cpu(topk_idx, n_experts);
        assert_eq!(plan.num_active, plan.active_experts.len());
        assert_eq!(plan.num_active, plan.expert_offsets.len());
        assert_eq!(plan.num_active, plan.expert_counts.len());
        assert!(plan.num_active <= n_experts);
        assert!(plan.num_active <= topk_idx.len());

        // Active experts must be strictly ascending and within [0, n_experts).
        for i in 0..plan.num_active {
            let e = plan.active_experts[i];
            assert!(e >= 0 && (e as usize) < n_experts, "expert {e} out of bounds");
            if i > 0 {
                assert!(plan.active_experts[i - 1] < e, "active experts not strictly ascending");
            }
            assert!(plan.expert_counts[i] > 0, "zero-count active expert");
        }

        // Prefix-sum offsets and exact total valid pair count.
        let expected_valid = topk_idx
            .iter()
            .filter(|&&e| e >= 0 && (e as usize) < n_experts)
            .count();
        assert_eq!(plan.sorted_pairs.len(), expected_valid);
        let mut off = 0i32;
        let mut seen_pair = vec![false; topk_idx.len()];
        for u in 0..plan.num_active {
            assert_eq!(plan.expert_offsets[u], off);
            let cnt = plan.expert_counts[u];
            let exp_id = plan.active_experts[u];
            for j in 0..cnt {
                let p = plan.sorted_pairs[(off + j) as usize];
                assert!(p >= 0 && (p as usize) < topk_idx.len(), "pair {p} out of bounds");
                assert!(!seen_pair[p as usize], "duplicate pair {p} in sorted_pairs");
                seen_pair[p as usize] = true;
                assert_eq!(
                    topk_idx[p as usize], exp_id,
                    "pair {p} bucketed under wrong expert {exp_id} != {}",
                    topk_idx[p as usize]
                );
            }
            off += cnt;
        }
        assert_eq!(off as usize, expected_valid);
        for (p, &e) in topk_idx.iter().enumerate() {
            let is_valid = e >= 0 && (e as usize) < n_experts;
            assert_eq!(seen_pair[p], is_valid, "pair {p} bijection mismatch");
        }
        plan
    }

    #[test]
    fn lowm_dedup_correlated_routes_m6_m9_m17_invariants() {
        let n_experts = 256usize;
        let top_k = 8usize;
        // Synthetic correlated speculative-decode routes (shared hot pool + per-token drift)
        // mirroring Qwen4-35B-A3B M=6 (K=5), M=9 (K=8), and M=17 (K=16).
        for m in [6usize, 9, 17] {
            let mut routes = Vec::with_capacity(m * top_k);
            for t in 0..m {
                // 4 shared hot experts across tokens + 4 drifting experts
                let mut picked = [0i32; 8];
                picked[0] = ((t % 3) * 2) as i32;
                picked[1] = 17 + (t % 2) as i32;
                picked[2] = 64 + (t % 4) as i32;
                picked[3] = 128;
                for j in 4..top_k {
                    picked[j] = ((t * 13 + j * 29 + 7) % n_experts) as i32;
                }
                routes.extend_from_slice(&picked);
            }
            let plan = verify_dedup_invariants(&routes, n_experts);
            let pairs = m * top_k;
            let dedup_ratio = plan.num_active as f64 / pairs as f64;
            assert!(
                plan.num_active < pairs,
                "M={m}: expected deduplication ({} < {pairs})",
                plan.num_active
            );
            assert!(
                dedup_ratio < 0.75,
                "M={m}: expected meaningful dedup ratio (<0.75), got {dedup_ratio:.3}"
            );
            // Expert 128 was routed by every token.
            let pos128 = plan.active_experts.iter().position(|&e| e == 128).expect("expert 128 active");
            assert_eq!(plan.expert_counts[pos128] as usize, m);
        }
    }

    #[test]
    fn lowm_dedup_edge_cases_and_oob_filtering() {
        // Single-expert saturation (M=32, top_k=16 => 512 pairs, max supported).
        let all_same = vec![42i32; 512];
        let plan = verify_dedup_invariants(&all_same, 256);
        assert_eq!(plan.num_active, 1);
        assert_eq!(plan.active_experts, vec![42]);
        assert_eq!(plan.expert_offsets, vec![0]);
        assert_eq!(plan.expert_counts, vec![512]);

        // All unique experts (256 experts, 1 pair each).
        let all_unique: Vec<i32> = (0..256).rev().collect();
        let plan_u = verify_dedup_invariants(&all_unique, 256);
        assert_eq!(plan_u.num_active, 256);
        assert_eq!(plan_u.active_experts, (0..256).collect::<Vec<i32>>());

        // Out-of-bounds expert IDs are cleanly ignored without OOB writes.
        let mixed_oob = vec![-1, 0, 256, 5, 999, 0, -42, 255];
        let plan_oob = verify_dedup_invariants(&mixed_oob, 256);
        assert_eq!(plan_oob.num_active, 3);
        assert_eq!(plan_oob.active_experts, vec![0, 5, 255]);
        assert_eq!(plan_oob.expert_counts, vec![2, 1, 1]);
        assert_eq!(plan_oob.sorted_pairs.len(), 4);
    }
}
