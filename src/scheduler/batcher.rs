//! Swarm continuous batcher: a dedicated GPU worker thread with iteration-level batching,
//! varlen chunked prefill (several requests per forward), radix checkpointing, per-request
//! `num_loops` / `halt_mode` / `spec_mode`, MTP-3 and LoopMax self-speculative decoding, live WSP
//! uploads and the 3x periodic-tail circuit breaker.
//!
//! The model side is the [`ModelRunner`] trait (implemented by `model::engine::Engine`, and by a
//! deterministic CPU mock in the test-suite); the HTTP side talks to the worker only through
//! channels, so the async runtime never blocks on the GPU.

use super::pool::{PagedSwarmPool, PoolBackend, ckpt_interval_for};
use super::radix::BLOCK_SIZE;
use super::suffix_draft::{AmtpController, SuffixDrafter};
use crate::model::arch::{HaltMode, SpecMode};
use crate::model::hyperspec_v2::MtpAdaptiveController;
use crate::model::wsp::{SharedWsp, WspState};
use crate::sampling::{
    BitmaskOutcome, DryConfig, MAX_DRAFT_TOPK, MAX_GPU_TOPK, PenaltyEntry, SamplingParams, SamplingState, SpecialTokenIds,
    ToolCallMatcher, build_penalties, effective_dry_multiplier, effective_temp_and_min_p, optimal_block_verify_chain,
    recommended_gpu_topk, rejection_sample_spec, sample_from_probs_with_u, sample_from_topk_candidates,
    sample_next_token, topk_candidates_to_probs,
};
use toktrie::SimpleVob;
use anyhow::{Result, anyhow, bail};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, unbounded};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

/// Draft tokens per speculative step (MTP-3 / LoopMax k = 3).
pub const SPEC_DRAFT: usize = 3;
/// Maximum per-step speculative draft tokens handled by the HTTP batcher (`mtp_k4` = 4, `mtp_k5` = 5, `mtp_k6`/`mtp_adaptive` = 6).
pub const MAX_BATCHER_SPEC_DRAFT: usize = 6;

/// Parse `ZINFER_OPT_BLOCK_VERIFY` (default ON; opt-out via `0|false|off|no`).
#[inline]
pub(crate) fn parse_opt_block_verify_env(val: Option<&str>) -> bool {
    val.map_or(true, |raw| {
        !matches!(raw.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no")
    })
}

/// Returns `true` iff a speculative sequence is eligible for exact bottom-up Optimal Block
/// Verification (`arXiv:2505.12398`, `TVD = 0.0`) on the batched `serve` verify path.
///
/// Mission #55: removes the blanket `!(state.in_think && think_end_valid.is_some())` suppression
/// (thinking circuit-breakers still run on the emitted prefix inside the commit loop and stop
/// the block immediately if triggered), while guarding `eos_guard` boundary-flip steps so
/// downstream row penalties never diverge from autoregressive decoding (`TVD = 0.0`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn spec_seq_eligible_for_obv(
    opt_block_verify: bool,
    k: usize,
    len: usize,
    drafts: &[u32],
    draft_probs: &[Vec<(u32, f32)>],
    state: &SamplingState,
    params: &SamplingParams,
    ncm_active: bool,
    specials: &SpecialTokenIds,
) -> bool {
    if !opt_block_verify
        || k <= 1
        || drafts.is_empty()
        || len != drafts.len() + 1
        || state.think_close_requested
        || state.ncm_halt_requested
        || ncm_active
        || params.code_temperature.is_some()
    {
        return false;
    }
    if !(0..drafts.len()).all(|j| draft_probs.get(j).is_some_and(|q| !q.is_empty())) {
        return false;
    }
    if params.eos_guard {
        let flips_eos_guard = drafts.iter().any(|&tok| {
            specials.is(specials.think_start, tok)
                || specials.is(specials.think_end, tok)
                || specials.is(specials.tool_call_start, tok)
                || specials.is(specials.tool_call_end, tok)
        });
        if flips_eos_guard {
            return false;
        }
    }
    true
}

/// Choose the GPU `Fetch` request for verify row `i` of a speculative sequence.
///
/// Mission #55: when `seq_obv_eligible` is `true`, requests `Fetch::TopK(k)` on ALL `0..len` rows
/// including bonus row `len - 1`, so `process_logits_spec_ncm` returns `RowResult::Candidates` for
/// every row and `optimal_block_verify_chain` actually activates in live `serve`.
#[inline]
pub(crate) fn spec_row_fetch(
    k: usize,
    has_draft_q: bool,
    seq_obv_eligible: bool,
    eff_temp: f32,
    eff_min_p: f32,
    p: &SamplingParams,
    rng: &mut SmallRng,
) -> Fetch {
    if k <= 1 {
        Fetch::Argmax
    } else if has_draft_q || seq_obv_eligible {
        // Return top-k target logits in the same single GPU sync so CPU performs
        // lossless Optimal Block Verification (all 0..len rows) or Leviathan/Chen
        // stochastic rejection sampling against draft_probs[i].
        Fetch::TopK(k)
    } else {
        Fetch::Sample {
            k,
            temperature: eff_temp,
            top_p: p.top_p,
            min_p: eff_min_p,
            top_k: if p.top_k > 0 { p.top_k as usize } else { k },
            uniform: rng.random::<f32>(),
        }
    }
}

// ----------------------------------------------------------------------------------------------
// Model runner contract
// ----------------------------------------------------------------------------------------------

/// One sequence of a forward: `tokens` at positions `start_pos..`, `prev` = the tokens before them
/// (only the last `ngram - 1` matter, for PLE hashing).
pub struct StepSeq<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub start_pos: usize,
    pub prev: &'a [u32],
    /// Logits for every token (speculative verification) instead of only the last one.
    pub all_logits: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepOptions {
    pub num_loops: usize,
    pub halt_mode: HaltMode,
    pub tau_p1: f32,
    pub tau_p2: f32,
    /// None inherits the workspace sidecar setting.
    pub loop_cd_omega: Option<f32>,
}

impl Default for StepOptions {
    fn default() -> Self {
        Self { num_loops: 1, halt_mode: HaltMode::Off, tau_p1: crate::model::workspace::TAU_P1, tau_p2: crate::model::workspace::TAU_P2, loop_cd_omega: None }
    }
}

/// Row offsets of each sequence in the forward's logits and token rows.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ForwardOut {
    pub logit_row0: Vec<usize>,
    pub token_row0: Vec<usize>,
    /// Per sequence, number of tokens selecting each of the three core exits.
    pub pass_counts: Vec<[usize; 3]>,
}

/// MTP over the rows `token_row0..token_row0 + next_tokens.len()` of the last main forward,
/// pairing row `j` with `next_tokens[j]` at position `start_pos + j`.
pub struct MtpSeq<'a> {
    pub slot: usize,
    pub token_row0: usize,
    pub next_tokens: &'a [u32],
    pub start_pos: usize,
}

/// Per-stream sampling parameters for stochastic MTP drafting (`mtp_draft_sampled_batch`).
#[derive(Debug, Clone, Copy)]
pub struct DraftSampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub min_p: f32,
    pub top_k: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitsSource {
    Main,
    Draft,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fetch {
    Argmax,
    /// Sorted top-k candidates (ids, logits) for host-side sampling.
    TopK(usize),
    /// Fully on-device sampling (temperature / top-k / min-p / top-p, inverse CDF with `uniform`).
    Sample {
        k: usize,
        temperature: f32,
        top_p: f32,
        min_p: f32,
        top_k: usize,
        uniform: f32,
    },
}

pub struct RowRequest<'a> {
    pub row: usize,
    pub penalties: &'a [PenaltyEntry],
    /// Packed allowed-token bitmask (`ceil(V / 32)` words or more).
    pub mask: Option<&'a [u32]>,
    pub fetch: Fetch,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RowResult {
    Token(u32),
    Candidates(Vec<i32>, Vec<f32>),
}

/// Raw full-vocabulary target scores, prior to any sampler transforms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfidenceStats {
    pub self_certainty: f32,
    pub deepconf_top20: f32,
}

#[derive(Default)]
struct ConfidenceHistory {
    count: usize,
    sum: [f64; 2],
    window: VecDeque<[f64; 2]>,
    window_sum: [f64; 2],
    min_window: Option<[f64; 2]>,
}

impl ConfidenceHistory {
    fn push(&mut self, stats: ConfidenceStats) {
        let x = [stats.self_certainty as f64, stats.deepconf_top20 as f64];
        self.count += 1;
        if self.window.len() == 64 {
            let old = self.window.pop_front().unwrap();
            for i in 0..2 { self.window_sum[i] -= old[i]; }
        }
        self.window.push_back(x);
        for i in 0..2 { self.sum[i] += x[i]; self.window_sum[i] += x[i]; }
        if self.window.len() == 64 {
            let mean = self.window_sum.map(|s| s / 64.);
            self.min_window = Some(match self.min_window {
                None => mean, Some(old) => [old[0].min(mean[0]), old[1].min(mean[1])],
            });
        }
    }
    fn mean(&self, i: usize) -> Option<f64> {
        (self.count > 0).then(|| self.sum[i] / self.count as f64)
    }
    // Short completions use the whole trace; no emitted tokens means null.
    fn min_mean(&self, i: usize) -> Option<f64> {
        self.min_window.map(|w| w[i]).or_else(|| self.mean(i))
    }
}

#[derive(Default)]
struct SurpriseHistory {
    win16: VecDeque<f32>,
    win16_sum: f64,
    max_win16: f32,
    tail32: VecDeque<f32>,
    tail32_sum: f64,
}

impl SurpriseHistory {
    fn push(&mut self, s: f32) {
        if self.win16.len() == 16 {
            if let Some(old) = self.win16.pop_front() {
                self.win16_sum -= old as f64;
            }
        }
        self.win16.push_back(s);
        self.win16_sum += s as f64;
        if self.win16.len() == 16 {
            let m = (self.win16_sum / 16.0) as f32;
            if m > self.max_win16 {
                self.max_win16 = m;
            }
        }
        if self.tail32.len() == 32 {
            if let Some(old) = self.tail32.pop_front() {
                self.tail32_sum -= old as f64;
            }
        }
        self.tail32.push_back(s);
        self.tail32_sum += s as f64;
    }
    fn current_win16(&self) -> Option<f32> {
        (self.win16.len() == 16).then(|| (self.win16_sum / 16.0) as f32)
    }
    fn tail32_mean(&self) -> f32 {
        if self.tail32.is_empty() { 0.0 } else { (self.tail32_sum / self.tail32.len() as f64) as f32 }
    }
    fn reset_window(&mut self) {
        self.win16.clear();
        self.win16_sum = 0.0;
        self.tail32.clear();
        self.tail32_sum = 0.0;
    }
}

#[derive(Debug, Clone, Copy)]
struct RollbackCkpt {
    seq_len: usize,
    gen_len: usize,
    last_tok: u32,
    think_tokens: usize,
    pending_ncm_inject: bool,
    has_ncm_c_hat: bool,
}

/// Per-step NCM telemetry returned alongside sampling logits with zero extra GPU syncs.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NcmStepTelemetry {
    pub p_halt: f32,
    pub drift_energy: f32,
    pub conv_var: f32,
    pub surprise_energy: f32,
    pub ebm_energy: f32,
    pub cram_energy: f32,
}
/// `forward`/`mtp_*` and `process_logits`.
pub trait ModelRunner: PoolBackend {
    fn max_seqs(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    /// Physical KV blocks the backend allocated (the pool hands out ids `0..kv_blocks`).
    fn kv_blocks(&self) -> usize;
    /// Optional dedicated uncacheable auxiliary slot `(slot_id, block_base, num_blocks)` for
    /// 5-in-1 stateless endpoints so auxiliary calls never evict warm chat Radix KV pages.
    fn aux_slot_config(&self) -> Option<(usize, u32, usize)> {
        None
    }
    /// `(gpu, cpu)` radix checkpoint arena capacities.
    fn ckpt_capacity(&self) -> (usize, usize);
    fn vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> u32;
    fn max_tokens_per_step(&self) -> usize;
    fn max_logit_rows(&self) -> usize;
    fn max_loops(&self) -> usize;
    fn default_loops(&self) -> usize;
    fn has_mtp(&self) -> bool;
    /// Maximum speculative draft horizon supported by the runner (`EngineConfig::spec_draft`).
    fn max_spec_draft(&self) -> usize { SPEC_DRAFT }
    fn has_ncm(&self) -> bool { false }
    /// Effective NCM latent tree breadth `K <= 4` (`0` when NCM sidecar absent).
    fn ncm_breadth_k(&self) -> usize { usize::from(self.has_ncm()) }
    /// NCM-v2 EBM branch-pruning `(warmup_steps, energy_delta)` thresholds.
    fn ncm_ebm_prune_params(&self) -> (usize, f32) { (4, 1.25) }
    /// Read the current per-slot NCM latent concept vector `c_hat` (`dim` f32s) for LCU export.
    fn read_ncm_slot_concept(&mut self, _slot: usize) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
    /// Overwrite the per-slot NCM latent concept vector `c_hat` for LCU causal ablation / donor injection.
    fn write_ncm_slot_concept(&mut self, _slot: usize, _vec: &[f32]) -> Result<bool> {
        Ok(false)
    }
    fn can_snapshot(&self) -> bool;
    fn cacheable_prefix(&self, _opts: &StepOptions) -> bool { true }
    /// Radix prefix-cache partition key for `opts`. Distinct loop depths or
    /// gated-workspace halting/contrast configs produce distinct coda states
    /// and live in disjoint radix trees.
    fn prefix_cache_key(&self, opts: &StepOptions) -> u64 {
        opts.num_loops as u64
    }
    fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut>;
    fn forward_mm(&mut self, seqs: &[StepSeq<'_>], mm: &[Option<crate::model::mm::StepMm<'_>>], opts: &StepOptions) -> Result<ForwardOut> {
        let _ = mm;
        self.forward(seqs, opts)
    }
    fn forward_soft(&mut self, seqs: &[StepSeq<'_>], soft: &[Option<&[(u32, f32)]>], opts: &StepOptions) -> Result<ForwardOut> {
        let _ = soft;
        self.forward(seqs, opts)
    }
    fn forward_soft_ncm(
        &mut self,
        seqs: &[StepSeq<'_>],
        soft: &[Option<&[(u32, f32)]>],
        ncm_inject: &[bool],
        opts: &StepOptions,
    ) -> Result<ForwardOut> {
        let _ = ncm_inject;
        self.forward_soft(seqs, soft, opts)
    }
    fn reset_ncm_slot(&mut self, _slot: usize) -> Result<()> { Ok(()) }
    fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>>;
    fn process_logits_with_confidence(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<(RowResult, Option<ConfidenceStats>)>> {
        Ok(self.process_logits(src, reqs)?.into_iter().map(|r| (r, None)).collect())
    }
    fn process_logits_with_ncm(
        &mut self,
        src: LogitsSource,
        reqs: &[RowRequest<'_>],
        ncm_slots: &[Option<usize>],
    ) -> Result<Vec<(RowResult, Option<ConfidenceStats>, Option<f32>)>> {
        let _ = ncm_slots;
        Ok(self
            .process_logits_with_confidence(src, reqs)?
            .into_iter()
            .map(|(r, c)| (r, c, None))
            .collect())
    }
    fn process_logits_with_ncm_telemetry(
        &mut self,
        src: LogitsSource,
        reqs: &[RowRequest<'_>],
        ncm_slots: &[Option<usize>],
    ) -> Result<Vec<(RowResult, Option<ConfidenceStats>, Option<NcmStepTelemetry>)>> {
        Ok(self
            .process_logits_with_ncm(src, reqs, ncm_slots)?
            .into_iter()
            .map(|(r, c, ph)| {
                (r, c, ph.map(|p_halt| NcmStepTelemetry { p_halt, drift_energy: 0.0, conv_var: 0.0, surprise_energy: 0.0, ebm_energy: 0.0, cram_energy: 0.0 }))
            })
            .collect())
    }
    /// plus non-mutating NCM previews across `ncm_spans = [(slot, flat_start, flat_len)]` in ONE sync.
    fn process_logits_spec_ncm(
        &mut self,
        _reqs: &[RowRequest<'_>],
        _ncm_spans: &[(usize, usize, usize)],
    ) -> Result<Option<Vec<(RowResult, Option<ConfidenceStats>, Option<NcmStepTelemetry>)>>> {
        Ok(None)
    }
    /// Commit accepted NCM step counts per span after `process_logits_spec_ncm`.
    fn commit_ncm_spec_slots(&mut self, _commits: &[usize]) -> Result<()> {
        Ok(())
    }
    fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()>;
    /// Multimodal MTP prefill extension supplying 3D M-RoPE coordinates and vision/audio embeddings.
    fn mtp_extend_mm(
        &mut self,
        seqs: &[MtpSeq<'_>],
        _mm: &[Option<crate::model::mm::StepMm<'_>>],
    ) -> Result<()> {
        self.mtp_extend(seqs)
    }
    /// Set per-slot 1D decode RoPE offset (`rope_pos = pos + delta`) for post-prompt multimodal
    /// tokens so decode & speculative verify stay 100% CUDA-graphed (`pos_3d = null`).
    fn set_slot_rope_delta(&mut self, _slot: usize, _delta: i32) {}
    fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()>;
    /// Zero-sync device-chained greedy MTP drafting across `slots` (optional fast path).
    fn mtp_draft_greedy_batch(&mut self, _slots: &[usize], _step1_positions: &[usize], _draft_k: usize) -> Result<Option<Vec<Vec<u32>>>> {
        Ok(None)
    }
    /// Zero-sync device-chained stochastic MTP drafting across `slots` (optional fast path).
    /// `uniforms` holds `draft_k * slots.len()` uniform `[0, 1)` draws indexed as `j * slots.len() + s`.
    /// Returns `[slot][draft_step]` of `(token_id, sparse_draft_probs)`.
    fn mtp_draft_sampled_batch(
        &mut self,
        _slots: &[usize],
        _step1_positions: &[usize],
        _draft_k: usize,
        _params: &[DraftSampleParams],
        _uniforms: &[f32],
    ) -> Result<Option<Vec<Vec<(u32, Vec<(u32, f32)>)>>>> {
        Ok(None)
    }
    /// Whether an external DFlash-2 drafter is currently loaded on the backend.
    fn has_dflash2(&self) -> bool {
        false
    }
    /// Mission #44: Capture per-slot root MTP hidden state & draft distribution right after
    /// `mtp_extend` for live `SpecMode::TreeSpark` delayed-tree speculative decoding.
    fn treespark_capture_root(
        &mut self,
        _slot: usize,
        _params: &SamplingParams,
    ) -> Result<bool> {
        Ok(false)
    }
    /// Mission #45 Pillar 1: Batched capture of post-`mtp_extend` root MTP hidden states and
    /// top-k draft distributions for `slots.len() >= 1` concurrent `SpecMode::TreeSpark` streams.
    fn treespark_capture_roots(
        &mut self,
        slots: &[usize],
        params: &[&SamplingParams],
    ) -> Result<bool> {
        if slots.len() == 1 && params.len() == 1 {
            return self.treespark_capture_root(slots[0], params[0]);
        }
        Ok(false)
    }
    /// Mission #44: Execute one live `TVD = 0.0` TreeSpark delayed-tree speculative round
    /// (`N <= 8` nodes, 2 without-replacement siblings, M42 `TreeWY` GDN + `zf_attn_tree_paged`
    /// verify, zero-replay winning-path commit + native MTP advance).
    #[allow(clippy::too_many_arguments)]
    fn treespark_step(
        &mut self,
        _slot: usize,
        _anchor: u32,
        _base_pos: usize,
        _prev: &[u32],
        _tree_budget: usize,
        _eos: u32,
        _params: &SamplingParams,
        _rng: &mut SmallRng,
    ) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }
    /// Mission #45 Pillar 1: Batched multi-stream `TVD = 0.0` TreeSpark step packing `C >= 1`
    /// active streams into ONE CUDA-graphed 40-layer read-only tree verification pass.
    #[allow(clippy::too_many_arguments)]
    fn treespark_step_batch(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        base_positions: &[usize],
        prevs: &[&[u32]],
        tree_budget: usize,
        eos: u32,
        params: &[&SamplingParams],
        rngs: &mut [&mut SmallRng],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        if slots.len() == 1 {
            return Ok(self
                .treespark_step(slots[0], anchors[0], base_positions[0], prevs[0], tree_budget, eos, params[0], rngs[0])?
                .map(|v| vec![v]));
        }
        Ok(None)
    }
    /// Mission #46 Pillar 1: Number of isolated per-slot DFlash-2 SWA context rings (`1..=4`,
    /// `0` when no DFlash-2 drafter is loaded; `0 B` extra VRAM when `max_seqs == 1`).
    fn dflash2_ring_slots(&self) -> usize {
        usize::from(self.has_dflash2())
    }
    /// Mission #62: Effective DFlash-2 draft window `gamma = block_size - 1` used to reserve
    /// `gamma + 2` KV tokens in `ensure_room` and size decode chunks for `SpecMode::DFlash2`.
    fn dflash2_draft_k(&self) -> usize {
        if self.has_dflash2() { 7 } else { 0 }
    }
    /// Mission #45 + #62: Single-pass target prefill + DFlash-2 context-ring prime for
    /// live `SpecMode::DFlash2` and `SpecMode::DFlash2Tree` serving.
    fn dflash2_prefill_slot(
        &mut self,
        _slot: usize,
        _tokens: &[u32],
        _params: &SamplingParams,
        _rng: &mut SmallRng,
    ) -> Result<Option<u32>> {
        Ok(None)
    }
    /// Mission #45 Pillar 3: Execute one live `TVD = 0.0` `DFlash-2 + TreeSpark` delayed-tree
    /// speculative round (`N <= 8`, parallel CUDA-graphed DFlash-2 + Markov branching, TreeSpark
    /// CUDA-graphed verify with fused `PreAttnHcMixed` tap capture, zero-replay commit).
    #[allow(clippy::too_many_arguments)]
    fn dflash2_tree_step(
        &mut self,
        _slot: usize,
        _anchor: u32,
        _base_pos: usize,
        _prev: &[u32],
        _tree_budget: usize,
        _eos: u32,
        _params: &SamplingParams,
        _rng: &mut SmallRng,
    ) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }
    /// Mission #46 Pillar 1: Batched multi-stream `TVD = 0.0` `DFlash-2 + TreeSpark` step packing
    /// `C >= 1` concurrent streams (`slot < dflash2_ring_slots()`) into ONE CUDA-graphed 40L
    /// verify pass + CUDA-graphed zero-replay commit + per-slot ring tap update.
    #[allow(clippy::too_many_arguments)]
    fn dflash2_tree_step_batch(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        base_positions: &[usize],
        prevs: &[&[u32]],
        tree_budget: usize,
        eos: u32,
        params: &[&SamplingParams],
        rngs: &mut [&mut SmallRng],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        if slots.len() == 1 {
            return Ok(self
                .dflash2_tree_step(slots[0], anchors[0], base_positions[0], prevs[0], tree_budget, eos, params[0], rngs[0])?
                .map(|v| vec![v]));
        }
        Ok(None)
    }
    /// Mission #62 P0: Execute one live `TVD = 0.0` linear `SpecMode::DFlash2` step (`C >= 1`).
    /// On `slots == [0]`, unlocks the full `C = 1` fast path (`JetSpec++` + `HybridSpec` +
    /// `MF_PRUNE` + `OBV`); on `C >= 2` or `slot != 0`, drains foresight and runs isolated
    /// per-slot `dflash2_linear_step_batch`.
    #[allow(clippy::too_many_arguments)]
    fn dflash2_linear_step_serve(
        &mut self,
        _slots: &[usize],
        _anchors: &[u32],
        _base_positions: &[usize],
        _prevs: &[&[u32]],
        _eos: u32,
        _params: &[&SamplingParams],
        _rngs: &mut [&mut SmallRng],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        Ok(None)
    }
    /// Mission #62 P0: Drain/clear any in-flight `JetSpec++` foresight ticket for `slot` on
    /// request completion, preemption, or slot-0 handoff so zero foresight state leaks across tenants.
    fn dflash2_drain_foresight_slot(&mut self, _slot: usize) -> Result<()> {
        Ok(())
    }
    /// Discard speculative MTP cache writes after drafting.
    fn finish_mtp_drafts(&mut self, _slot: usize) -> Result<()> { Ok(()) }
    fn snapshot(&mut self, slot: usize) -> Result<()>;
    fn restore(&mut self, slot: usize) -> Result<()>;
    /// Save/restore live recurrent + SealKV tail + NCM slot state for U3 zero-verifier prefix rollback.
    fn save_rollback_snapshot(&mut self, _slot: usize) -> Result<()> { Ok(()) }
    fn restore_rollback_snapshot(&mut self, _slot: usize) -> Result<()> { Ok(()) }
    /// Commit a fully accepted speculative verification.
    fn commit_spec(&mut self, _slot: usize) {}
    /// Whether short all-logits forwards with these options are prefix-causal and support batched verification.
    fn can_batched_spec(&self, opts: &StepOptions) -> bool {
        self.can_restore_prefix(opts)
    }
    /// Whether short all-logits forwards with these options retain exact recurrent prefixes for zero-rerun rollback.
    fn can_restore_prefix(&self, _opts: &StepOptions) -> bool {
        false
    }
    /// verification, without changing its residual/logit rows.
    fn restore_prefix(&mut self, _slot: usize, _accepted_len: usize) -> Result<()> {
        bail!("speculative prefixes are not available")
    }
    fn restore_prefix_batch(&mut self, items: &[(usize, usize)]) -> Result<()> {
        for &(slot, acc) in items {
            self.restore_prefix(slot, acc)?;
        }
        Ok(())
    }
    fn apply_wsp(&mut self, state: &WspState) -> Result<()>;
    fn has_decision(&self) -> bool { false }
    fn run_decision(
        &mut self,
        _slot: usize,
        _encoded: &crate::model::decision::EncodedRecord,
    ) -> Result<crate::model::decision::DecisionOutput> {
        bail!("decision sidecar is not loaded")
    }
    fn run_spotlight(
        &mut self,
        _slot: usize,
        _req: &crate::model::spotlight::SpotlightRequest,
    ) -> Result<crate::model::spotlight::SpotlightOutput> {
        bail!("spotlight is not supported by this model runner")
    }
    fn run_embed(
        &mut self,
        _slot: usize,
        _req: &crate::model::spotlight::EmbedRequest,
    ) -> Result<crate::model::spotlight::EmbedOutput> {
        bail!("embeddings are not supported by this model runner")
    }
    fn run_action_predict(
        &mut self,
        _slot: usize,
        _req: &crate::model::action_predictor::ActionPredictRequest,
    ) -> Result<crate::model::action_predictor::ActionPredictorOutput> {
        bail!("action predictor sidecar is not loaded")
    }

    fn run_state_probe(
        &mut self,
        _slot: usize,
        _req: &crate::model::spotlight::StateProbeRequest,
    ) -> Result<crate::model::spotlight::StateProbeOutput> {
        bail!("state probe is not supported by this model runner")
    }
    fn run_plugin(
        &mut self,
        _slot: usize,
        _req: &crate::plugin::PluginInvokeRequest,
    ) -> Result<crate::plugin::PluginInvokeOutput> {
        bail!("C ABI plugins are not supported by this model runner")
    }
    fn info(&self) -> Value;
}

// ----------------------------------------------------------------------------------------------
// Requests / events
// ----------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct GenResult {
    pub generated_ids: Vec<u32>,
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub loops_executed: usize,
    pub halt_mode: String,
    pub spec_mode: String,
    pub ttft_s: f64,
    pub decode_s: f64,
    pub total_s: f64,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub cached_tokens: usize,
    pub new_prompt_tokens: usize,
    pub think_tokens_used: usize,
    pub think_budget_hit: bool,
    pub soft_thinking_steps: usize,
    pub soft_cold_stopped: bool,
    pub ncm_steps: usize,
    pub ncm_halted: bool,
    pub ncm_last_p_halt: f32,
    pub ncm_mean_drift_energy: f32,
    pub ncm_last_drift_energy: f32,
    pub ncm_last_conv_var: f32,
    pub ncm_inject_steps: usize,
    pub ncm_mean_surprise_energy: f32,
    pub ncm_last_surprise_energy: f32,
    pub ncm_max_win16_surprise_energy: f32,
    pub ncm_tail32_surprise_energy: f32,
    pub ncm_mean_ebm_energy: f32,
    pub ncm_last_ebm_energy: f32,
    pub ncm_tail32_ebm_energy: f32,
    pub ncm_mean_cram_energy: f32,
    pub ncm_last_cram_energy: f32,
    pub ncm_rollbacks: usize,
    pub ncm_breadth_k: usize,
    pub ncm_pruned_branches: usize,
    pub ncm_early_stopped: usize,
    pub latent_escalated: bool,
    pub latent_halt_reason: &'static str,
    pub captured_latent_dim: usize,
    pub captured_latent_vectors: Vec<f32>,
    pub hit_max_tokens: bool,
    /// True when answer-phase `hit_answer_periodic_loop` hard-stopped a runaway periodic tail.
    pub hit_hard_loop: bool,
    pub grammar_jump_tokens: usize,
    pub dry_penalized_steps: usize,
    pub spec_drafted: usize,
    pub spec_accepted: usize,
    pub pass_counts: [usize; 3],
    pub phase_latch_triggers: usize,
    pub phase_latched_tokens: usize,
    pub self_certainty_mean: Option<f64>,
    pub self_certainty_min_win64: Option<f64>,
    pub deepconf_mean: Option<f64>,
    pub deepconf_min_win64: Option<f64>,
}
impl GenResult {
    pub fn avg_passes(&self) -> f64 {
        let n: usize = self.pass_counts.iter().sum();
        (self.pass_counts[0] + 2*self.pass_counts[1] + 3*self.pass_counts[2]) as f64 / n.max(1) as f64
    }
    /// Mean tokens emitted per verification step (1.0 without speculation).
    pub fn mean_accepted(&self) -> f64 {
        if self.spec_drafted == 0 { 1.0 } else { 1.0 + self.spec_accepted as f64 / self.spec_drafted as f64 }
    }
}

#[derive(Debug)]
pub enum GenEvent {
    Token(u32),
    Done(Box<GenResult>),
    Error(String),
}

/// Decision from per-request adaptive latent halting / hybrid escalation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdaptiveLatentDecision {
    Continue,
    Halt { reason: &'static str },
    EscalateToThink,
}

/// Evaluate per-request adaptive latent halting (or hybrid `<think>` escalation at `max_steps`).
///
/// Halts early once `step >= min_steps` when the sidecar halt gate (`p_halt >= latent_halt_thresh`),
/// latent state convergence (`conv_var <= latent_conv_thresh`), `Self-Certainty`, EBM early stop,
/// or legacy `ncm_halt_streak` triggers. When `step >= max_steps` and `params.latent_hybrid` is
/// enabled with residual uncertainty (`p_halt < latent_escalate_thresh`), escalates into concise
/// discrete `<think>` instead of closing silently.
pub fn evaluate_adaptive_latent_step(
    params: &SamplingParams,
    step: usize,
    telemetry: Option<NcmStepTelemetry>,
    halt_streak: usize,
    early_stopped: usize,
    self_certainty: Option<f64>,
) -> AdaptiveLatentDecision {
    let max_steps = params.pure_latent_max_steps.max(1);
    let min_steps = params.pure_latent_min_steps.min(max_steps);
    if step >= min_steps {
        if early_stopped > 0 {
            return AdaptiveLatentDecision::Halt { reason: "ebm_early_stop" };
        }
        if params.adaptive_latent || params.latent_hybrid {
            if let Some(t) = telemetry {
                if params.latent_halt_thresh < 1.0 && t.p_halt >= params.latent_halt_thresh {
                    return AdaptiveLatentDecision::Halt { reason: "p_halt" };
                }
                if params.latent_conv_thresh > 0.0 && t.conv_var.is_finite() && t.conv_var <= params.latent_conv_thresh {
                    return AdaptiveLatentDecision::Halt { reason: "conv_var" };
                }
            }
            if params.latent_self_certainty_thresh > 0.0
                && self_certainty.is_some_and(|sc| sc.is_finite() && (sc as f32) >= params.latent_self_certainty_thresh)
            {
                return AdaptiveLatentDecision::Halt { reason: "self_certainty" };
            }
        }
        if params.ncm_halt_thresh < 1.0 && halt_streak >= NCM_HALT_MIN_STREAK {
            return AdaptiveLatentDecision::Halt { reason: "ncm_halt_streak" };
        }
    }
    if step >= max_steps {
        if params.latent_hybrid {
            let uncertain = telemetry.is_some_and(|t| t.p_halt < params.latent_escalate_thresh)
                || (telemetry.is_none()
                    && params.latent_self_certainty_thresh > 0.0
                    && self_certainty.is_some_and(|sc| (sc as f32) < params.latent_self_certainty_thresh));
            if uncertain {
                return AdaptiveLatentDecision::EscalateToThink;
            }
        }
        return AdaptiveLatentDecision::Halt { reason: "max_steps" };
    }
    AdaptiveLatentDecision::Continue
}

/// Update NCM-v2 latent tree breadth `K <= 4` and branch pruning / early-stop telemetry
/// from per-step EBM energy and drift-injection gating.
fn record_ncm_branch_step(
    state: &mut SamplingState,
    eff_k: usize,
    warmup: usize,
    delta: f32,
    ebm_energy: Option<f32>,
    drift_ok: bool,
) {
    let k = eff_k.clamp(1, crate::model::ncm::NCM_MAX_DIFFUSER_K);
    state.ncm_breadth_k = state.ncm_breadth_k.max(k);
    if k > 1
        && let Some(e) = ebm_energy
        && e.is_finite()
    {
        if !state.ncm_ebm_min_set {
            state.ncm_ebm_min_energy = e;
            state.ncm_ebm_min_set = true;
        } else if state.ncm_steps >= warmup && e - state.ncm_ebm_min_energy >= delta {
            state.ncm_pruned_branches += k - 1;
            state.ncm_early_stopped += 1;
        } else if e < state.ncm_ebm_min_energy {
            state.ncm_ebm_min_energy = e;
        }
    }
    if !drift_ok && state.ncm_steps > 0 {
        state.ncm_pruned_branches += 1;
    }
}

pub struct GenRequest {
    pub prompt_ids: Vec<u32>,
    /// Optional multimodal inputs (3D M-RoPE coordinates + BF16 vision/audio embedding overrides).
    pub mm: Option<Arc<crate::model::mm::MultimodalInputs>>,
    /// Optional page-aligned static prefix boundary (e.g. system+tools) to anchor in the radix cache.
    pub prefix_anchor: Option<usize>,
    pub starts_in_think: bool,
    pub num_loops: usize,
    pub halt_mode: HaltMode,
    pub tau_p1: f32,
    pub tau_p2: f32,
    pub loop_cd_omega: Option<f32>,
    pub phase_latch_warmup: usize,
    pub phase_latch_hard: usize,
    pub spec_mode: SpecMode,
    pub max_new_tokens: usize,
    pub params: SamplingParams,
    pub tool_matcher: Option<ToolCallMatcher>,
    /// Capture per-step NCM `c_hat` vectors during pure-latent steps for LCU export (zero overhead when false).
    pub collect_latent_scratchpad: bool,
    /// Optional donor latent concept trajectory for LCU (`arXiv:2612.28783`) shuffled-latent ablation.
    pub injected_latent_vectors: Option<Arc<Vec<Vec<f32>>>>,
    pub events: mpsc::UnboundedSender<GenEvent>,
    pub cancel: Arc<AtomicBool>,
}

enum WorkerMsg {
    Generate(Box<GenRequest>),
    Decide(
        Box<crate::model::decision::EncodedRecord>,
        oneshot::Sender<Result<crate::model::decision::DecisionOutput>>,
    ),
    Spotlight(
        Box<crate::model::spotlight::SpotlightRequest>,
        oneshot::Sender<Result<crate::model::spotlight::SpotlightOutput>>,
    ),
    Embed(
        Box<crate::model::spotlight::EmbedRequest>,
        oneshot::Sender<Result<crate::model::spotlight::EmbedOutput>>,
    ),
    ActionPredict(
        Box<crate::model::action_predictor::ActionPredictRequest>,
        oneshot::Sender<Result<crate::model::action_predictor::ActionPredictorOutput>>,
    ),

    StateProbe(
        Box<crate::model::spotlight::StateProbeRequest>,
        oneshot::Sender<Result<crate::model::spotlight::StateProbeOutput>>,
    ),
    InvokePlugin(
        Box<crate::plugin::PluginInvokeRequest>,
        oneshot::Sender<Result<crate::plugin::PluginInvokeOutput>>,
    ),
    Stats(oneshot::Sender<Value>),
    Stop,
}

#[derive(Debug, Clone)]
pub struct BatcherConfig {
    /// Prefill tokens per step while decode requests are active (smooth inter-token latency).
    pub prefill_chunk: usize,
    pub seed: Option<u64>,
}

impl Default for BatcherConfig {
    fn default() -> Self {
        Self { prefill_chunk: 256, seed: None }
    }
}

pub struct BatcherHandle {
    tx: Sender<WorkerMsg>,
    thread: Option<JoinHandle<()>>,
    /// `ModelRunner::info()` captured after load.
    pub info: Value,
    /// Whether the loaded `ModelRunner` carries a live P2 NCM sidecar.
    pub has_ncm: bool,
}

// ----------------------------------------------------------------------------------------------
// Worker
// ----------------------------------------------------------------------------------------------

struct ActiveReq {
    req: Box<GenRequest>,
    state: SamplingState,
    dry: DryConfig,
    rng: SmallRng,
    slot: usize,
    num_loops: usize,
    spec: SpecMode,
    /// Configured SpecDec mode to restore once `state.pure_latent_active` exits (Bug A fix).
    post_latent_spec: SpecMode,
    cached_tokens: usize,
    prefill_cursor: usize,
    /// Non-empty when this request was preempted mid-decode and must re-prefill `[prompt..., g_0..g_{k-2}]`.
    resume_tokens: Vec<u32>,
    generated: Vec<u32>,
    last_tok: u32,
    penalties: Vec<PenaltyEntry>,
    pending_soft: Vec<(u32, f32)>,
    used_soft_thinking: bool,
    pending_ncm_inject: bool,
    has_ncm_c_hat: bool,
    captured_latent_dim: usize,
    captured_latent_vectors: Vec<f32>,
    injected_latent_cursor: usize,
    drafts: Vec<u32>,
    /// Sparse normalized draft distributions `q_j` aligned with `drafts[j]` for lossless
    /// stochastic rejection sampling (`temperature > 0`). Empty for greedy/LoopMax/suffix drafts.
    draft_probs: Vec<Vec<(u32, f32)>>,
    /// Per-request adaptive MTP depth controller (Mission #38: isolated across concurrent streams).
    mtp_adaptive: Option<MtpAdaptiveController>,
    spec_drafted: usize,
    spec_accepted: usize,
    pass_counts: [usize; 3],
    phase_latched: bool,
    used_phase_latch: bool,
    phase_latch_triggers: usize,
    phase_latched_tokens: usize,
    confidence: ConfidenceHistory,
    pending_confidence: Option<ConfidenceStats>,
    surprise: SurpriseHistory,
    ebm_hist: SurpriseHistory,
    rollback_ckpt: Option<RollbackCkpt>,
    rollback_banned_toks: Vec<u32>,
    hit_hard_loop: bool,
    t_submit: Instant,
    t_first_tok: Option<Instant>,
    t_prefill_start: Option<Instant>,
    t_prefill_end: Option<Instant>,
}

impl ActiveReq {
    fn opts(&self) -> StepOptions {
        if self.req.halt_mode == HaltMode::PhaseLatch {
            if self.phase_latched && self.num_loops > 1 {
                StepOptions {
                    num_loops: self.num_loops,
                    halt_mode: HaltMode::Syndrome,
                    tau_p1: self.req.tau_p1,
                    tau_p2: self.req.tau_p2,
                    loop_cd_omega: self.req.loop_cd_omega,
                }
            } else {
                StepOptions {
                    num_loops: 1,
                    halt_mode: HaltMode::Off,
                    tau_p1: self.req.tau_p1,
                    tau_p2: self.req.tau_p2,
                    loop_cd_omega: None,
                }
            }
        } else {
            StepOptions {
                num_loops: self.num_loops,
                halt_mode: self.req.halt_mode,
                tau_p1: self.req.tau_p1,
                tau_p2: self.req.tau_p2,
                loop_cd_omega: self.req.loop_cd_omega,
            }
        }
    }
    fn update_phase_latch(&mut self) -> bool {
        if self.req.halt_mode != HaltMode::PhaseLatch || self.num_loops <= 1 {
            return false;
        }
        let prev = self.phase_latched;
        if !self.state.in_think {
            self.phase_latched = false;
        } else if !self.phase_latched {
            let hard = self.req.phase_latch_hard > 0 && self.state.think_tokens >= self.req.phase_latch_hard;
            let stag = self.state.think_tokens >= self.req.phase_latch_warmup && hit_early_think_stagnation(&self.generated);
            if hard || stag {
                self.phase_latched = true;
                self.used_phase_latch = true;
                self.phase_latch_triggers += 1;
            }
        }
        if self.phase_latched {
            self.phase_latched_tokens += 1;
        }
        self.phase_latched != prev
    }
    fn group_key(&self) -> (StepOptions, SpecMode) {
        (self.opts(), self.spec)
    }
    /// True when MTP KV cache must stay synchronized (either currently speculating or restoring MTP post-latent).
    fn wants_mtp(&self) -> bool {
        self.spec.uses_mtp() || (self.state.pure_latent_active && self.post_latent_spec.uses_mtp())
    }
    fn prefill_ids(&self) -> &[u32] {
        if self.resume_tokens.is_empty() { &self.req.prompt_ids } else { &self.resume_tokens }
    }
    fn radix_keys(&self) -> Option<&[u32]> {
        if self.resume_tokens.is_empty() {
            self.req.mm.as_ref().and_then(|m| m.cache_key_ids.as_deref())
        } else {
            None
        }
    }
    fn mm_uncacheable(&self) -> bool {
        self.req.mm.as_ref().is_some_and(|m| m.cache_key_ids.is_none())
    }
    fn rope_delta(&self) -> i32 {
        self.req.mm.as_ref().map_or(0, |m| m.rope_delta)
    }
    fn is_resuming(&self) -> bool {
        !self.resume_tokens.is_empty()
    }
    fn record_passes(&mut self, counts: [usize; 3]) {
        for (e, c) in self.pass_counts.iter_mut().zip(counts) { *e += c; }
    }
}
/// Exact periodic-tail circuit breaker: stop runaway 3x verbatim loops.
/// Used inside `<think>` (stagnation rescue -> graceful `</think>` close).
pub fn hit_periodic_loop(g: &[u32]) -> bool {
    let n = g.len();
    if n < 48 || (n & 7) != 0 {
        return false;
    }
    let max_p = 192.min(n / 3);
    (16..=max_p).any(|p| g[n - p..] == g[n - 2 * p..n - p] && g[n - p..] == g[n - 3 * p..n - 2 * p])
}

/// Strict answer-phase periodic-tail hard breaker: catches runaway verbatim loops spanning
/// at least `512` tokens (`>= 3` full periods for `p <= 340`, automatically `>= 32` repetitions
/// for short periods `p <= 16`).
///
/// Deliberately much stricter than [`hit_periodic_loop`] (which rescues `<think>` loops at `48`
/// tokens via `</think>`) so legitimate structured JSON/trajectory arrays with repeated tuples
/// (e.g. `door_mazes` `[0.25, 0.0], `) are never aborted mid-JSON.
pub fn hit_answer_periodic_loop(g: &[u32]) -> bool {
    const MIN_SPAN: usize = 512;
    const MAX_PERIOD: usize = 340;
    let n = g.len();
    if n < MIN_SPAN || (n & 7) != 0 {
        return false;
    }
    let max_p = MAX_PERIOD.min(n / 3);
    let last = g[n - 1];
    for p in 1..=max_p {
        if g[n - 1 - p] != last {
            continue;
        }
        let reps = MIN_SPAN.div_ceil(p).max(3);
        let span = reps * p;
        if span > n {
            continue;
        }
        let tail = &g[n - span..n];
        if tail[p..] == tail[..span - p] {
            return true;
        }
    }
    false
}

/// Minimum consecutive tokens with `p_halt >= ncm_halt_thresh` before requesting a graceful NCM `</think>` close.
const NCM_HALT_MIN_STREAK: usize = 8;
/// Max grace tokens after an NCM halt request while waiting for a clean sentence/clause boundary.
const NCM_HALT_GRACE_CAP: usize = 64;

fn window_stagnant_8gram(prev: &[u32], win: &[u32]) -> bool {
    if prev.len() < 8 || win.len() < 8 {
        return false;
    }
    let prev8: HashSet<[u32; 8]> = prev.windows(8).map(|w| [w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]).collect();
    let mut win8: HashMap<[u32; 8], usize> = HashMap::with_capacity(win.len());
    let mut ovlp_cnt = 0usize;
    let mut max_rep = 0usize;
    let mut total = 0usize;
    for w in win.windows(8) {
        let k = [w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]];
        total += 1;
        let c = win8.entry(k).or_insert(0);
        *c += 1;
        if *c > max_rep {
            max_rep = *c;
        }
        if prev8.contains(&k) {
            ovlp_cnt += 1;
        }
    }
    let uniq = win8.len() as f64 / total as f64;
    let ovlp = ovlp_cnt as f64 / total as f64;
    (uniq < 0.20 && ovlp > 0.85) || ovlp >= 0.96 || max_rep >= 12
}

/// Paraphrased / repetitive `<think>` spiral breaker calibrated for 32K–131K math/Lean/code traces.
/// Requires two consecutive 512-token windows with degenerate 8-gram collapse/repetition.
pub fn hit_think_stagnation(g: &[u32]) -> bool {
    let n = g.len();
    if n < 2048 || (n & 63) != 0 {
        return false;
    }
    let w1 = &g[n - 1024..n - 512];
    let p1 = &g[n - 2048..n - 1024];
    let w2 = &g[n - 512..n];
    let p2 = &g[n - 1536..n - 512];
    window_stagnant_8gram(p1, w1) && window_stagnant_8gram(p2, w2)
}

/// Earlier single-window stagnation trigger used by `HaltMode::PhaseLatch` to escalate depth
/// (`T=1 -> T=3`) before the hard `</think>` circuit breaker fires.
pub fn hit_early_think_stagnation(g: &[u32]) -> bool {
    if hit_periodic_loop(g) {
        return true;
    }
    let n = g.len();
    if n < 768 || (n & 31) != 0 {
        return false;
    }
    let win = &g[n - 256..n];
    let prev = &g[n - 768..n - 256];
    window_stagnant_8gram(prev, win)
}
/// Cross-turn `<think>` copy-paste breaker (catches >=512-token verbatim attractor loops across turns
/// without false-triggering on quoted compiler tracebacks, code snippets, or Lean goals).
pub fn hit_cross_turn_think_copy(history: &[u32], generated: &[u32]) -> bool {
    const COPY_LEN: usize = 512;
    const BASE: u64 = 0x9E37_79B9_7F4A_7C15;
    const BASE_POW_LEN: u64 = BASE.wrapping_pow(COPY_LEN as u32);

    if generated.len() < COPY_LEN || (generated.len() & 63) != 0 {
        return false;
    }
    let prompt_len = history.len().saturating_sub(generated.len());
    if prompt_len < COPY_LEN {
        return false;
    }
    let start = prompt_len.saturating_sub(65_536);
    let haystack = &history[start..prompt_len];
    let needle = &generated[generated.len() - COPY_LEN..];
    let mut needle_hash = 0u64;
    for &tok in needle {
        needle_hash = needle_hash.wrapping_mul(BASE).wrapping_add(u64::from(tok) + 1);
    }
    let mut h = 0u64;
    for &tok in &haystack[..COPY_LEN] {
        h = h.wrapping_mul(BASE).wrapping_add(u64::from(tok) + 1);
    }
    if h == needle_hash && &haystack[..COPY_LEN] == needle {
        return true;
    }
    for i in 0..(haystack.len() - COPY_LEN) {
        h = h
            .wrapping_mul(BASE)
            .wrapping_add(u64::from(haystack[i + COPY_LEN]) + 1)
            .wrapping_sub((u64::from(haystack[i]) + 1).wrapping_mul(BASE_POW_LEN));
        let pos = i + 1;
        if h == needle_hash && &haystack[pos..pos + COPY_LEN] == needle {
            return true;
        }
    }
    false
}

fn is_clean_think_boundary(tokenizer: &tokenizers::Tokenizer, tok: u32) -> bool {
    let Ok(s) = tokenizer.decode(&[tok], false) else {
        return false;
    };
    s.contains('\n') || matches!(s.trim_end().as_bytes().last(), Some(b'.' | b'!' | b'?' | b':' | b';'))
}

/// Compute continuous concept-token mixture `(anchor_tok, [(tok_id, prob)], entropy_nats)` from
/// sorted top-K candidate logits for Stage 1 Soft-Thinking.
pub fn compute_soft_distribution<R: Rng + ?Sized>(
    ids: &[i32],
    logits: &[f32],
    params: &SamplingParams,
    rng: &mut R,
) -> (u32, Vec<(u32, f32)>, f32) {
    let n = ids.len().min(logits.len());
    if n == 0 {
        return (0, Vec::new(), 0.0);
    }
    let temp = params.soft_temp.unwrap_or(params.temperature).max(1e-5);
    let max_l = logits[..n].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_l.is_finite() {
        let t0 = ids[0].max(0) as u32;
        return (t0, vec![(t0, 1.0)], 0.0);
    }
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(n);
    let mut sum = 0.0f32;
    for i in 0..n {
        let l = logits[i];
        if !l.is_finite() {
            continue;
        }
        let p = ((l - max_l) / temp).exp();
        if p > 0.0 && p.is_finite() {
            probs.push((ids[i].max(0) as u32, p));
            sum += p;
        }
    }
    if probs.is_empty() || sum <= 0.0 {
        let t0 = ids[0].max(0) as u32;
        return (t0, vec![(t0, 1.0)], 0.0);
    }
    for (_, p) in &mut probs {
        *p /= sum;
    }
    // Descending sort by probability; tie-break by lower token id for determinism.
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let max_k = params.soft_top_k.clamp(1, crate::model::engine::MAX_SOFT_K);
    let min_thresh = probs[0].1 * params.soft_min_p.clamp(0.0, 1.0);
    let top_p = params.top_p.clamp(1e-4, 1.0);
    let mut kept: Vec<(u32, f32)> = Vec::with_capacity(max_k);
    let mut cum = 0.0f32;
    for &(id, p) in &probs {
        if kept.len() >= max_k {
            break;
        }
        if !kept.is_empty() && p < min_thresh {
            break;
        }
        kept.push((id, p));
        cum += p;
        if cum >= top_p {
            break;
        }
    }
    let ksum: f32 = kept.iter().map(|&(_, p)| p).sum::<f32>().max(1e-12);
    let mut entropy = 0.0f32;
    for (_, p) in &mut kept {
        *p /= ksum;
        if *p > 1e-12 {
            entropy -= *p * p.ln();
        }
    }
    let anchor = if params.is_greedy() {
        kept[0].0
    } else {
        let mut draw = rng.random::<f32>();
        let mut chosen = kept[0].0;
        for &(id, p) in &kept {
            draw -= p;
            if draw <= 0.0 {
                chosen = id;
                break;
            }
        }
        chosen
    };
    (anchor, kept, entropy.max(0.0))
}

fn max_cacheable_prefix(a: &[u32], b: &[u32]) -> usize {
    let limit = a.len().min(b.len()).saturating_sub(1);
    let common = a[..limit].iter().zip(&b[..limit]).take_while(|(x, y)| x == y).count();
    (common / BLOCK_SIZE) * BLOCK_SIZE
}

/// Decision for one row before the device fetch.
enum RowPlan {
    Done(u32),
    Device {
        mask: Option<SimpleVob>,
        fetch: Fetch,
    },
    /// Full-vocabulary CPU fallback (top_n_sigma or top_k beyond the GPU candidate limit).
    Cpu,
}

struct Worker<R: ModelRunner> {
    pool: PagedSwarmPool<R>,
    tokenizer: Arc<tokenizers::Tokenizer>,
    specials: SpecialTokenIds,
    stop_ids: HashSet<u32>,
    cfg: BatcherConfig,
    wsp: Option<SharedWsp>,
    wsp_applied: u64,
    pending: VecDeque<(Box<GenRequest>, Instant)>,
    pending_decisions: VecDeque<(
        Box<crate::model::decision::EncodedRecord>,
        oneshot::Sender<Result<crate::model::decision::DecisionOutput>>,
    )>,
    pending_spotlights: VecDeque<(
        Box<crate::model::spotlight::SpotlightRequest>,
        oneshot::Sender<Result<crate::model::spotlight::SpotlightOutput>>,
    )>,
    pending_embeds: VecDeque<(
        Box<crate::model::spotlight::EmbedRequest>,
        oneshot::Sender<Result<crate::model::spotlight::EmbedOutput>>,
    )>,
    pending_action_predicts: VecDeque<(
        Box<crate::model::action_predictor::ActionPredictRequest>,
        oneshot::Sender<Result<crate::model::action_predictor::ActionPredictorOutput>>,
    )>,

    pending_probes: VecDeque<(
        Box<crate::model::spotlight::StateProbeRequest>,
        oneshot::Sender<Result<crate::model::spotlight::StateProbeOutput>>,
    )>,
    pending_plugins: VecDeque<(
        Box<crate::plugin::PluginInvokeRequest>,
        oneshot::Sender<Result<crate::plugin::PluginInvokeOutput>>,
    )>,
    preempted: VecDeque<ActiveReq>,
    prefilling: VecDeque<ActiveReq>,
    active: Vec<ActiveReq>,
    decode_work: Vec<ActiveReq>,
    cpu_logits: Vec<f32>,
    row_plans: Vec<RowPlan>,
    seed_counter: u64,
    peak_batch_size: usize,
    total_steps: u64,
    total_tokens_generated: u64,
    total_grammar_jump_tokens: u64,
    total_dry_penalized_steps: u64,
    total_spec_drafted: u64,
    total_spec_accepted: u64,
    total_preemptions: u64,
}
impl<R: ModelRunner> Worker<R> {
    fn runner(&mut self) -> &mut R {
        &mut self.pool.backend
    }

    fn spec_draft_k(&self, spec: SpecMode) -> usize {
        if spec == SpecMode::DFlash2 {
            let dk = self.pool.backend.dflash2_draft_k();
            if dk > 0 {
                return dk;
            }
        }
        let k = spec.default_draft_k();
        if k == 0 {
            0
        } else {
            k.min(self.pool.backend.max_spec_draft()).clamp(1, MAX_BATCHER_SPEC_DRAFT)
        }
    }

    fn new_active(&mut self, req: Box<GenRequest>, t_submit: Instant) -> ActiveReq {
        let rng = match self.cfg.seed {
            Some(s) => {
                self.seed_counter += 1;
                SmallRng::seed_from_u64(s ^ self.seed_counter.wrapping_mul(0x9E37_79B9_7F4A_7C15))
            }
            None => SmallRng::from_os_rng(),
        };
        let max_loops = self.pool.backend.max_loops();
        let num_loops = req.num_loops.clamp(1, max_loops);
        let can_spec = self.pool.backend.can_snapshot();
        let pure_latent_init =
            req.params.pure_latent && self.pool.backend.has_ncm() && req.params.ncm_enabled != Some(false);
        let base_spec = if req.params.soft_thinking {
            // Soft-Thinking feeds continuous mixtures throughout; keep discrete MTP off.
            SpecMode::Off
        } else {
            match req.spec_mode {
                SpecMode::Mtp if can_spec && self.pool.backend.has_mtp() => SpecMode::Mtp,
                SpecMode::MtpK4 if can_spec && self.pool.backend.has_mtp() => SpecMode::MtpK4,
                SpecMode::MtpK5 if can_spec && self.pool.backend.has_mtp() => SpecMode::MtpK5,
                SpecMode::MtpK6 if can_spec && self.pool.backend.has_mtp() => SpecMode::MtpK6,
                SpecMode::MtpAdaptive if can_spec && self.pool.backend.has_mtp() => SpecMode::MtpAdaptive,
                SpecMode::Amtp if can_spec && self.pool.backend.has_mtp() => SpecMode::Amtp,
                SpecMode::TreeSpark if can_spec && self.pool.backend.has_mtp() => SpecMode::TreeSpark,
                SpecMode::DFlash2Tree if can_spec && self.pool.backend.has_dflash2() => SpecMode::DFlash2Tree,
                SpecMode::DFlash2Tree if can_spec && self.pool.backend.has_mtp() => SpecMode::TreeSpark,
                SpecMode::DFlash2 if can_spec && self.pool.backend.has_dflash2() => SpecMode::DFlash2,
                SpecMode::DFlash2 if can_spec && self.pool.backend.has_mtp() => SpecMode::Mtp,
                SpecMode::LoopMax if can_spec && num_loops > 1 => SpecMode::LoopMax,
                _ => SpecMode::Off,
            }
        };
        // During silent pure-latent NCM steps, decode one continuous step at a time (`SpecMode::Off`),
        // while preserving `post_latent_spec` so visible post-latent tokens immediately restore full
        // MTP/AMTP/LoopMax speculative decoding (Bug A fix).
        let spec = if pure_latent_init { SpecMode::Off } else { base_spec };
        let post_latent_spec = if pure_latent_init { base_spec } else { spec };
        let draft_cap = self.spec_draft_k(base_spec).max(SPEC_DRAFT);
        let mtp_adaptive = (base_spec == SpecMode::MtpAdaptive).then(|| MtpAdaptiveController::from_env(draft_cap));
        let mut req = req;
        let matcher = req.tool_matcher.take();
        let mut state = SamplingState::new(req.starts_in_think && !pure_latent_init, matcher);
        state.pure_latent_active = pure_latent_init;
        ActiveReq {
            state,
            dry: DryConfig::from_params(&req.params, &self.specials),
            rng,
            slot: usize::MAX,
            num_loops,
            spec,
            post_latent_spec,
            cached_tokens: 0,
            prefill_cursor: 0,
            resume_tokens: Vec::new(),
            generated: Vec::with_capacity(req.max_new_tokens.min(8192)),
            last_tok: 0,
            penalties: Vec::new(),
            pending_soft: Vec::new(),
            used_soft_thinking: false,
            pending_ncm_inject: false,
            has_ncm_c_hat: false,
            captured_latent_dim: 0,
            captured_latent_vectors: Vec::new(),
            injected_latent_cursor: 0,
            drafts: Vec::with_capacity(draft_cap),
            draft_probs: Vec::with_capacity(draft_cap),
            mtp_adaptive,
            spec_drafted: 0,
            spec_accepted: 0,
            pass_counts: [0; 3],
            phase_latched: false,
            used_phase_latch: false,
            phase_latch_triggers: 0,
            phase_latched_tokens: 0,
            confidence: ConfidenceHistory::default(),
            pending_confidence: None,
            surprise: SurpriseHistory::default(),
            ebm_hist: SurpriseHistory::default(),
            rollback_ckpt: None,
            rollback_banned_toks: Vec::new(),
            hit_hard_loop: false,
            t_submit,
            t_first_tok: None,
            t_prefill_start: None,
            t_prefill_end: None,
            req,
        }
    }

    fn cancelled(a: &ActiveReq) -> bool {
        a.req.cancel.load(Ordering::Relaxed)
    }

    fn finish(&mut self, mut a: ActiveReq, err: Option<String>) {
        if a.slot != usize::MAX {
            if let Err(e) = self.pool.backend.dflash2_drain_foresight_slot(a.slot) {
                eprintln!("[zinfer] dflash2_drain_foresight_slot({}) failed: {e:#}", a.slot);
            }
            if let Err(e) = self.pool.release_slot(
                a.slot,
                err.is_none() && !a.used_soft_thinking && !a.used_phase_latch && !a.req.params.pure_latent,
            ) {
                eprintln!("[zinfer] release_slot({}) failed: {e:#}", a.slot);
            }
        }
        if let Some(e) = err {
            eprintln!("[zinfer] req error: {e}");
            let _ = a.req.events.send(GenEvent::Error(e));
            return;
        }
        let t_end = Instant::now();
        let n_gen = a.generated.len();
        let since = |t: Instant| t_end.duration_since(t).as_secs_f64();
        let ttft = a.t_first_tok.map_or_else(|| since(a.t_submit), |t| t.duration_since(a.t_submit).as_secs_f64());
        let dec_dt = a.t_first_tok.map_or_else(|| since(a.t_submit), since).max(1e-6);
        let pf_dt = match (a.t_prefill_start, a.t_prefill_end) {
            (Some(s), Some(e)) => e.duration_since(s).as_secs_f64().max(1e-6),
            _ => 1e-6,
        };
        let new_p = a.req.prompt_ids.len().saturating_sub(a.cached_tokens).max(1);
        let stopped = a.generated.last().is_some_and(|t| self.stop_ids.contains(t));
        let jumps = a.state.tool_matcher.as_ref().map_or(0, |m| m.forced_jump_tokens);
        self.total_grammar_jump_tokens += jumps as u64;
        self.total_dry_penalized_steps += a.state.dry_penalized_steps as u64;
        self.total_spec_drafted += a.spec_drafted as u64;
        self.total_spec_accepted += a.spec_accepted as u64;
        let total = since(a.t_submit);
        let res = GenResult {
            // Qwen4 marks <think> / <tool_call> as special tokens: keep them, drop only stop tokens.
            text: {
                let ids: Vec<u32> = a.generated.iter().copied().filter(|t| !self.stop_ids.contains(t)).collect();
                self.tokenizer.decode(&ids, false).unwrap_or_default()
            },
            completion_tokens: n_gen,
            prompt_tokens: a.req.prompt_ids.len(),
            loops_executed: a.num_loops,
            halt_mode: a.req.halt_mode.as_str().into(),
            spec_mode: a.spec.as_str().into(),
            ttft_s: ttft,
            decode_s: dec_dt,
            total_s: total,
            decode_tok_s: if n_gen > 1 { (n_gen - 1) as f64 / dec_dt } else { n_gen as f64 / total.max(1e-6) },
            prefill_tok_s: new_p as f64 / pf_dt,
            cached_tokens: a.cached_tokens,
            new_prompt_tokens: new_p,
            think_tokens_used: a.state.think_tokens,
            think_budget_hit: a.state.thinking_budget_forced,
            soft_thinking_steps: a.state.soft_steps,
            soft_cold_stopped: a.state.soft_cold_stopped,
            ncm_steps: a.state.ncm_steps,
            ncm_halted: a.state.ncm_halted,
            ncm_last_p_halt: a.state.ncm_last_p_halt,
            ncm_mean_drift_energy: a.state.ncm_mean_drift_energy,
            ncm_last_drift_energy: a.state.ncm_last_drift_energy,
            ncm_last_conv_var: a.state.ncm_last_conv_var,
            ncm_inject_steps: a.state.ncm_inject_steps,
            ncm_mean_surprise_energy: a.state.ncm_mean_surprise_energy,
            ncm_last_surprise_energy: a.state.ncm_last_surprise_energy,
            ncm_max_win16_surprise_energy: a.state.ncm_max_win16_surprise_energy,
            ncm_tail32_surprise_energy: a.state.ncm_tail32_surprise_energy,
            ncm_mean_ebm_energy: a.state.ncm_mean_ebm_energy,
            ncm_last_ebm_energy: a.state.ncm_last_ebm_energy,
            ncm_tail32_ebm_energy: a.state.ncm_tail32_ebm_energy,
            ncm_mean_cram_energy: a.state.ncm_mean_cram_energy,
            ncm_last_cram_energy: a.state.ncm_last_cram_energy,
            ncm_rollbacks: a.state.ncm_rollbacks,
            ncm_breadth_k: a.state.ncm_breadth_k,
            ncm_pruned_branches: a.state.ncm_pruned_branches,
            ncm_early_stopped: a.state.ncm_early_stopped,
            latent_escalated: a.state.latent_escalated,
            latent_halt_reason: a.state.latent_halt_reason,
            captured_latent_dim: a.captured_latent_dim,
            captured_latent_vectors: std::mem::take(&mut a.captured_latent_vectors),
            hit_max_tokens: !stopped && n_gen >= a.req.max_new_tokens,
            hit_hard_loop: a.hit_hard_loop,
            grammar_jump_tokens: jumps,
            dry_penalized_steps: a.state.dry_penalized_steps,
            spec_drafted: a.spec_drafted,
            spec_accepted: a.spec_accepted,
            pass_counts: a.pass_counts,
            phase_latch_triggers: a.phase_latch_triggers,
            phase_latched_tokens: a.phase_latched_tokens,
            self_certainty_mean: a.confidence.mean(0),
            self_certainty_min_win64: a.confidence.min_mean(0),
            deepconf_mean: a.confidence.mean(1),
            deepconf_min_win64: a.confidence.min_mean(1),
            generated_ids: std::mem::take(&mut a.generated),
        };
        let _ = a.req.events.send(GenEvent::Done(Box::new(res)));
    }

    /// Emit `tok`; returns false when the request is finished (stop token, budget, periodic loop).
    fn emit(&mut self, a: &mut ActiveReq, tok: u32) -> bool {
        if a.state.pure_latent_active {
            // Pure-Latent CoT (P2): keep silent continuous NCM steps (and the closing `</think>`
            // handoff when `req.starts_in_think`) out of visible tokens and `think_tokens` while
            // advancing `a.last_tok` for the next forward step.
            a.last_tok = tok;
            if a.state.pure_latent_closing {
                a.state.pure_latent_active = false;
                a.state.pure_latent_closing = false;
                if a.state.latent_escalated {
                    a.state.in_think = true;
                }
                if a.spec == SpecMode::Off && a.post_latent_spec != SpecMode::Off {
                    a.spec = a.post_latent_spec;
                }
            }
            return true;
        }
        if a.t_first_tok.is_none() {
            a.t_first_tok = Some(Instant::now());
        }
        a.generated.push(tok);
        if let Some(stats) = a.pending_confidence.take() { a.confidence.push(stats); }
        a.last_tok = tok;
        a.update_phase_latch();
        self.total_tokens_generated += 1;
        let _ = a.req.events.send(GenEvent::Token(tok));
        // Only hard-stop on a strict >=512-token periodic loop outside <think>; inside <think>,
        // plan_row forces </think> via hit_periodic_loop to rescue the turn.
        let is_stop = self.stop_ids.contains(&tok);
        let hard_loop = !is_stop
            && (!a.state.in_think || self.specials.think_end.is_none())
            && hit_answer_periodic_loop(&a.generated);
        if hard_loop {
            a.hit_hard_loop = true;
        }
        !(is_stop || a.generated.len() >= a.req.max_new_tokens || hard_loop)
    }
    // ------------------------------------------------------------------------------------
    // Sampling
    // ------------------------------------------------------------------------------------

    fn plan_row(&self, a: &mut ActiveReq) -> RowPlan {
        let p = &a.req.params;
        let v = self.pool.backend.vocab_size();
        if a.state.in_think && let Some(te) = self.specials.think_end.filter(|&t| (t as usize) < v) {
            let periodic = hit_periodic_loop(&a.generated);
            let copy = hit_cross_turn_think_copy(self.pool.slot(a.slot).tokens.as_slice(), &a.generated);
            let stag = hit_think_stagnation(&a.generated);
            let budget = p.thinking_budget > 0 && a.state.think_tokens >= p.thinking_budget;
            if periodic || copy || stag || budget {
                a.state.think_close_requested = true;
            }
            if a.state.think_close_requested || a.state.ncm_halt_requested {
                let clean = !a.generated.is_empty() && is_clean_think_boundary(&self.tokenizer, a.last_tok);
                if a.state.ncm_halt_requested && (a.state.ncm_halt_grace >= NCM_HALT_GRACE_CAP || clean) {
                    a.state.ncm_halted = true;
                    a.state.ncm_early_stopped += 1;
                    a.state.ncm_halt_requested = false;
                    a.state.ncm_halt_grace = 0;
                    a.state.ncm_halt_streak = 0;
                    a.state.think_close_requested = false;
                    a.state.think_close_grace = 0;
                    return RowPlan::Done(te);
                }
                if a.state.think_close_requested {
                    let grace_cap = if periodic || copy { 32 } else { 256 };
                    if a.state.think_close_grace >= grace_cap || clean {
                        a.state.thinking_budget_forced = true;
                        a.state.think_close_requested = false;
                        a.state.think_close_grace = 0;
                        a.state.ncm_halt_requested = false;
                        a.state.ncm_halt_grace = 0;
                        a.state.ncm_halt_streak = 0;
                        return RowPlan::Done(te);
                    }
                    a.state.think_close_grace += 1;
                }
                if a.state.ncm_halt_requested {
                    a.state.ncm_halt_grace += 1;
                }
            }
        }
        if p.top_n_sigma > 0.0 && !p.is_greedy() || p.top_k > MAX_GPU_TOPK as i64 {
            return RowPlan::Cpu;
        }
        let mut mask = None;
        if let Some(m) = a.state.tool_matcher.as_mut()
            && m.active
        {
            match m.compute_bitmask(v, self.specials.tool_call_end) {
                BitmaskOutcome::Inactive => {}
                BitmaskOutcome::Forced(t) => return RowPlan::Done(t),
                BitmaskOutcome::Mask(vob) => mask = Some(vob),
            }
        }
        let history = self.pool.slot(a.slot).tokens.as_slice();
        let penalties = &mut a.penalties;
        build_penalties(p, &a.state, history, &a.generated, &a.dry, penalties);
        if !penalties.is_empty() {
            let dry_on = effective_dry_multiplier(p, &a.state, history.len()) > 0.0;
            a.state.dry_penalized_steps += usize::from(dry_on && penalties.iter().any(|e| e.add != 0.0));
        }
        if !p.has_tools
            && p.block_tools_when_none
            && let Some(tcs) = self.specials.tool_call_start
        {
            match penalties.iter_mut().find(|e| e.id == tcs as i32) {
                Some(e) => e.add = f32::INFINITY,
                None => penalties.push(PenaltyEntry { id: tcs as i32, mul: 1.0, add: f32::INFINITY }),
            }
        }
        // Sabi-Noema-1.5 EOS guard: never emit EOS/im_end inside unclosed <think>, <tool_call>,
        // or active Pure-Latent NCM reasoning steps.
        if (p.eos_guard && (a.state.in_think || a.state.in_tool_call)) || a.state.pure_latent_active {
            for &eos_id in &self.stop_ids {
                if (eos_id as usize) < v {
                    match penalties.iter_mut().find(|e| e.id == eos_id as i32) {
                        Some(e) => e.add = f32::INFINITY,
                        None => penalties.push(PenaltyEntry { id: eos_id as i32, mul: 1.0, add: f32::INFINITY }),
                    }
                }
            }
        }
        // Pure-Latent CoT (P2): ban `<think>` for the entire request so the model cannot
        // re-enter discrete chain-of-thought after silent NCM steps close with `</think>`,
        // and ban `</think>` once `pure_latent_active` has closed so stray closing tags
        // cannot leak mid-answer.
        if p.pure_latent && !a.state.latent_escalated {
            if let Some(ts) = self.specials.think_start.filter(|&t| (t as usize) < v) {
                match penalties.iter_mut().find(|e| e.id == ts as i32) {
                    Some(e) => e.add = f32::INFINITY,
                    None => penalties.push(PenaltyEntry { id: ts as i32, mul: 1.0, add: f32::INFINITY }),
                }
            }
            if !a.state.pure_latent_active
                && let Some(te) = self.specials.think_end.filter(|&t| (t as usize) < v)
            {
                match penalties.iter_mut().find(|e| e.id == te as i32) {
                    Some(e) => e.add = f32::INFINITY,
                    None => penalties.push(PenaltyEntry { id: te as i32, mul: 1.0, add: f32::INFINITY }),
                }
            }
        }
        if let Some(ckpt) = a.rollback_ckpt
            && self.pool.slot(a.slot).seq_len == ckpt.seq_len
            && !a.rollback_banned_toks.is_empty()
        {
            for &bad in &a.rollback_banned_toks {
                match penalties.iter_mut().find(|e| e.id == bad as i32) {
                    Some(e) => e.add = f32::INFINITY,
                    None => penalties.push(PenaltyEntry { id: bad as i32, mul: 1.0, add: f32::INFINITY }),
                }
            }
        }
        let k = recommended_gpu_topk(p, &a.state);
        let use_soft = a.state.in_think && p.soft_thinking;
        let fetch = if use_soft {
            Fetch::TopK(k.max(p.soft_top_k).clamp(1, MAX_GPU_TOPK))
        } else if k <= 1 {
            Fetch::Argmax
        } else if mask.is_none() && p.code_temperature.is_none() && p.adaptive_target <= 0.0 {
            Fetch::Sample {
                k,
                temperature: p.temperature,
                top_p: p.top_p,
                min_p: p.min_p,
                top_k: if p.top_k > 0 { p.top_k as usize } else { k },
                uniform: a.rng.random::<f32>(),
            }
        } else {
            Fetch::TopK(k)
        };
        RowPlan::Device { mask, fetch }
    }

    /// Sample one token for each `(request, logits row)` pair and advance their sampling state.
    fn sample_rows(&mut self, src: LogitsSource, reqs: &mut [&mut ActiveReq], rows: &[usize]) -> Result<Vec<u32>> {
        Ok(self.sample_rows_inner(src, reqs, rows, None)?.into_iter().map(|(t, _)| t).collect())
    }

    /// Shared sampler supporting optional speculative rejection sampling against `drafts[di]` /
    /// `draft_probs[di]` (returns `(emitted_tok, draft_accepted)` per request).
    fn sample_rows_inner(
        &mut self,
        src: LogitsSource,
        reqs: &mut [&mut ActiveReq],
        rows: &[usize],
        spec_draft_idx: Option<usize>,
    ) -> Result<Vec<(u32, bool)>> {
        self.row_plans.clear();
        let mut use_rej = Vec::with_capacity(reqs.len());
        for a in reqs.iter_mut() {
            let mut plan = self.plan_row(a);
            let can_rej = src == LogitsSource::Main
                && spec_draft_idx.is_some_and(|di| di < a.drafts.len() && a.draft_probs.get(di).is_some_and(|q| !q.is_empty()))
                && a.req.params.adaptive_target <= 0.0
                && !(a.state.in_think && a.req.params.soft_thinking);
            if can_rej
                && let RowPlan::Device { mask, fetch: Fetch::Sample { k, .. } } = plan
            {
                plan = RowPlan::Device { mask, fetch: Fetch::TopK(k) };
            }
            use_rej.push(can_rej && matches!(plan, RowPlan::Device { fetch: Fetch::TopK(_), .. }));
            self.row_plans.push(plan);
        }
        let mut out = vec![(0u32, false); reqs.len()];
        let has_ncm = self.pool.backend.has_ncm();
        let ncm_for = |p: &SamplingParams| -> bool {
            has_ncm && match p.ncm_enabled { Some(b) => b, None => p.soft_thinking || p.pure_latent }
        };
        let mut row_reqs = Vec::new();
        let mut ncm_slots = Vec::new();
        for (i, plan) in self.row_plans.iter().enumerate() {
            match plan {
                RowPlan::Done(t) => {
                    out[i] = (*t, spec_draft_idx.is_some_and(|di| reqs[i].drafts.get(di) == Some(t)));
                    // Even forced tokens have a raw target distribution.
                    if src == LogitsSource::Main {
                        row_reqs.push(RowRequest { row: rows[i], penalties: &[], mask: None, fetch: Fetch::Argmax });
                        ncm_slots.push(None);
                    }
                }
                RowPlan::Device { mask, fetch } => {
                    row_reqs.push(RowRequest { row: rows[i], penalties: &reqs[i].penalties, mask: mask.as_ref().map(|v| v.as_slice()), fetch: *fetch });
                    let in_latent = reqs[i].state.in_think || reqs[i].state.pure_latent_active;
                    let ncm_slot = (src == LogitsSource::Main && in_latent && ncm_for(&reqs[i].req.params))
                        .then_some(reqs[i].slot);
                    ncm_slots.push(ncm_slot);
                }
                RowPlan::Cpu => {}
            }
        }
        let results = if row_reqs.is_empty() {
            Vec::new()
        } else {
            self.pool.backend.process_logits_with_ncm_telemetry(src, &row_reqs, &ncm_slots)?
        };
        drop(row_reqs);
        let mut target_probs: Vec<(u32, f32)> = Vec::new();
        let dev_idx = self.row_plans.iter().enumerate().filter_map(|(i, p)| (matches!(p, RowPlan::Device { .. }) || (src == LogitsSource::Main && matches!(p, RowPlan::Done(_)))).then_some(i));
        for (i, (r, confidence, ncm_telemetry_opt)) in dev_idx.zip(results) {
            let a = &mut *reqs[i];
            a.pending_confidence = confidence;
            if matches!(self.row_plans[i], RowPlan::Done(_)) {
                a.pending_soft.clear();
                a.pending_ncm_inject = false;
                continue;
            }
            let ncm_active = src == LogitsSource::Main
                && (a.state.in_think || a.state.pure_latent_active)
                && ncm_for(&a.req.params);
            if ncm_telemetry_opt.is_some() {
                a.has_ncm_c_hat = true;
            }
            let use_soft = src == LogitsSource::Main && a.state.in_think && a.req.params.soft_thinking;
            let (mut tok, mut spec_acc, soft_out) = match r {
                RowResult::Token(t) => (t, spec_draft_idx.is_some_and(|di| a.drafts.get(di) == Some(&t)), None),
                RowResult::Candidates(ids, vals) if use_soft => {
                    let (t, pairs, entropy) = compute_soft_distribution(&ids, &vals, &a.req.params, &mut a.rng);
                    (t, spec_draft_idx.is_some_and(|di| a.drafts.get(di) == Some(&t)), Some((pairs, entropy)))
                }
                RowResult::Candidates(ids, vals) if use_rej[i] => {
                    let di = spec_draft_idx.expect("spec_draft_idx present");
                    let (eff_temp, eff_min_p) = effective_temp_and_min_p(&a.req.params, &a.state);
                    let eff_top_k = if a.req.params.top_k > 0 { a.req.params.top_k as usize } else { ids.len() };
                    topk_candidates_to_probs(&ids, &vals, eff_temp, a.req.params.top_p, eff_min_p, eff_top_k, &mut target_probs);
                    let (t, acc) = rejection_sample_spec(&target_probs, a.drafts[di], &a.draft_probs[di], &mut a.rng);
                    (t, acc, None)
                }
                RowResult::Candidates(ids, vals) => {
                    let t = sample_from_topk_candidates(&ids, &vals, &a.req.params, &mut a.state, &mut a.rng);
                    (t, spec_draft_idx.is_some_and(|di| a.drafts.get(di) == Some(&t)), None)
                }
            };
            if use_soft || ncm_active {
                let mut force_close = false;
                if let Some(t) = ncm_telemetry_opt {
                    a.state.ncm_last_p_halt = t.p_halt;
                    a.state.ncm_last_drift_energy = t.drift_energy;
                    a.state.ncm_last_conv_var = t.conv_var;
                    a.state.ncm_drift_energy_sum += t.drift_energy as f64;
                    a.state.ncm_drift_energy_count += 1;
                    a.state.ncm_mean_drift_energy =
                        (a.state.ncm_drift_energy_sum / a.state.ncm_drift_energy_count as f64) as f32;
                    if a.state.ncm_steps > 0 {
                        a.state.ncm_last_surprise_energy = t.surprise_energy;
                        a.state.ncm_surprise_energy_sum += t.surprise_energy as f64;
                        a.state.ncm_surprise_energy_count += 1;
                        a.state.ncm_mean_surprise_energy =
                            (a.state.ncm_surprise_energy_sum / a.state.ncm_surprise_energy_count as f64) as f32;
                        a.surprise.push(t.surprise_energy);
                        a.state.ncm_max_win16_surprise_energy = a.surprise.max_win16;
                        a.state.ncm_tail32_surprise_energy = a.surprise.tail32_mean();
                    }
                    a.state.ncm_last_ebm_energy = t.ebm_energy;
                    a.state.ncm_ebm_energy_sum += t.ebm_energy as f64;
                    a.state.ncm_ebm_energy_count += 1;
                    a.state.ncm_mean_ebm_energy =
                        (a.state.ncm_ebm_energy_sum / a.state.ncm_ebm_energy_count as f64) as f32;
                    a.ebm_hist.push(t.ebm_energy);
                    a.state.ncm_tail32_ebm_energy = a.ebm_hist.tail32_mean();
                    a.state.ncm_last_cram_energy = t.cram_energy;
                    a.state.ncm_cram_energy_sum += t.cram_energy as f64;
                    a.state.ncm_cram_energy_count += 1;
                    a.state.ncm_mean_cram_energy =
                        (a.state.ncm_cram_energy_sum / a.state.ncm_cram_energy_count as f64) as f32;
                }
                if ncm_active && a.req.params.ncm_halt_thresh < 1.0 {
                    if let Some(t) = ncm_telemetry_opt {
                        if t.p_halt >= a.req.params.ncm_halt_thresh {
                            a.state.ncm_halt_streak += 1;
                        } else {
                            a.state.ncm_halt_streak = 0;
                        }
                        let conv_ok = a.req.params.ncm_conv_var_thresh >= 1.0
                            || t.conv_var <= a.req.params.ncm_conv_var_thresh;
                        let surp_ok = a.req.params.ncm_halt_surprise_thresh >= 2.0
                            || t.surprise_energy <= a.req.params.ncm_halt_surprise_thresh;
                        let ebm_ok = a.req.params.ncm_halt_ebm_max >= 1.0e8
                            || t.ebm_energy <= a.req.params.ncm_halt_ebm_max;
                        if !a.state.ncm_halt_requested
                            && a.state.ncm_halt_streak >= NCM_HALT_MIN_STREAK
                            && conv_ok
                            && surp_ok
                            && ebm_ok
                            && a.state.think_tokens >= a.req.params.ncm_min_think_tokens
                        {
                            a.state.ncm_halt_requested = true;
                            a.state.ncm_halt_grace = 0;
                        }
                    }
                } else {
                    if ncm_active {
                        // Observe-only mode (`ncm_halt_thresh >= 1.0`): never trigger an NCM halt.
                        a.state.ncm_halt_streak = 0;
                        a.state.ncm_halt_requested = false;
                        a.state.ncm_halt_grace = 0;
                    }
                    if let Some((_, entropy)) = &soft_out
                        && a.req.params.soft_cold_stop > 0
                        && a.req.params.soft_entropy_thresh > 0.0
                    {
                        if *entropy < a.req.params.soft_entropy_thresh {
                            a.state.soft_low_entropy_streak += 1;
                        } else {
                            a.state.soft_low_entropy_streak = 0;
                        }
                        if a.state.soft_low_entropy_streak >= a.req.params.soft_cold_stop && a.state.think_tokens >= 16 {
                            force_close = true;
                        }
                    }
                }
                if force_close && let Some(te) = self.specials.think_end {
                    tok = te;
                    spec_acc = spec_draft_idx.is_some_and(|di| a.drafts.get(di) == Some(&te));
                    a.state.soft_cold_stopped = true;
                    a.pending_soft.clear();
                    a.pending_ncm_inject = false;
                } else if self.specials.is(self.specials.think_end, tok) || self.stop_ids.contains(&tok) {
                    a.pending_soft.clear();
                    a.pending_ncm_inject = false;
                    if a.state.pure_latent_active {
                        if self.stop_ids.contains(&tok)
                            && a.req.starts_in_think
                            && let Some(te) = self.specials.think_end
                        {
                            tok = te;
                        }
                        a.state.ncm_halted = true;
                        a.state.pure_latent_closing = true;
                    }
                } else {
                    if let Some((pairs, _)) = soft_out {
                        a.pending_soft = pairs;
                        a.used_soft_thinking = true;
                        a.state.soft_steps += 1;
                    } else {
                        a.pending_soft.clear();
                    }
                    let drift_ok = a.req.params.ncm_drift_inject_thresh <= 0.0
                        || a.state.ncm_steps == 0
                        || ncm_telemetry_opt
                            .is_some_and(|t| t.drift_energy >= a.req.params.ncm_drift_inject_thresh);
                    a.pending_ncm_inject = ncm_active && a.has_ncm_c_hat && drift_ok;
                    if ncm_active {
                        let eff_k = self.pool.backend.ncm_breadth_k();
                        let (ebm_warmup, ebm_delta) = self.pool.backend.ncm_ebm_prune_params();
                        record_ncm_branch_step(
                            &mut a.state,
                            eff_k,
                            ebm_warmup,
                            ebm_delta,
                            ncm_telemetry_opt.map(|t| t.ebm_energy),
                            drift_ok,
                        );
                        a.state.ncm_steps += 1;
                        if a.pending_ncm_inject {
                            a.state.ncm_inject_steps += 1;
                        }
                        if a.req.collect_latent_scratchpad
                            && a.state.pure_latent_active
                            && let Ok(Some(c_vec)) = self.pool.backend.read_ncm_slot_concept(a.slot)
                            && !c_vec.is_empty()
                        {
                            if a.captured_latent_dim == 0 {
                                a.captured_latent_dim = c_vec.len();
                            }
                            if c_vec.len() == a.captured_latent_dim {
                                a.captured_latent_vectors.extend_from_slice(&c_vec);
                            }
                        }
                        if a.state.pure_latent_active {
                            let decision = evaluate_adaptive_latent_step(
                                &a.req.params,
                                a.state.ncm_steps,
                                ncm_telemetry_opt,
                                a.state.ncm_halt_streak,
                                a.state.ncm_early_stopped,
                                a.pending_confidence.map(|c| c.self_certainty as f64),
                            );
                            match decision {
                                AdaptiveLatentDecision::Continue => {}
                                AdaptiveLatentDecision::Halt { reason } => {
                                    if a.req.starts_in_think
                                        && let Some(te) = self.specials.think_end
                                    {
                                        tok = te;
                                    }
                                    a.state.pure_latent_closing = true;
                                    a.state.ncm_halted = true;
                                    a.state.latent_halt_reason = reason;
                                    a.pending_ncm_inject = false;
                                    a.pending_soft.clear();
                                }
                                AdaptiveLatentDecision::EscalateToThink => {
                                    a.state.latent_escalated = true;
                                    a.state.latent_halt_reason = "hybrid_escalated";
                                    a.state.pure_latent_closing = true;
                                    a.pending_ncm_inject = false;
                                    a.pending_soft.clear();
                                }
                            }
                        }
                    }
                }
            } else {
                a.pending_soft.clear();
                a.pending_ncm_inject = false;
            }
            out[i] = (tok, spec_acc);
        }
        for i in 0..self.row_plans.len() {
            if matches!(self.row_plans[i], RowPlan::Cpu) {
                reqs[i].pending_soft.clear();
                reqs[i].pending_ncm_inject = false;
                let tok = self.sample_cpu(src, reqs[i], rows[i])?;
                let acc = spec_draft_idx.is_some_and(|di| reqs[i].drafts.get(di) == Some(&tok));
                out[i] = (tok, acc);
            }
        }
        for (a, &(t, _)) in reqs.iter_mut().zip(&out) {
            let was_in_think = a.state.in_think;
            if !a.state.pure_latent_active {
                a.state.advance(t, &self.specials);
            }
            if !a.state.in_think && !a.state.pure_latent_active {
                a.pending_soft.clear();
                a.pending_ncm_inject = false;
            } else if a.state.in_think && !was_in_think {
                a.has_ncm_c_hat = false;
                a.pending_ncm_inject = false;
                if has_ncm {
                    self.pool.backend.reset_ncm_slot(a.slot)?;
                }
            }
        }
        self.row_plans.clear();
        Ok(out)
    }

    /// Full-vocabulary CPU fallback: fetch the raw row through a top-V device fetch, then mask + sample on the host.
    fn sample_cpu(&mut self, src: LogitsSource, a: &mut ActiveReq, row: usize) -> Result<u32> {
        let v = self.pool.backend.vocab_size().min(MAX_GPU_TOPK);
        let res = self.pool.backend.process_logits_with_confidence(src, &[RowRequest { row, penalties: &[], mask: None, fetch: Fetch::TopK(v) }])?;
        let (RowResult::Candidates(ids, vals), confidence) = res.into_iter().next().ok_or_else(|| anyhow!("no logits row"))? else {
            bail!("unexpected fetch result");
        };
        a.pending_confidence = confidence;
        let vocab = self.pool.backend.vocab_size();
        self.cpu_logits.resize(vocab, f32::NEG_INFINITY);
        self.cpu_logits.fill(f32::NEG_INFINITY);
        let logits = &mut self.cpu_logits;
        for (&id, &x) in ids.iter().zip(&vals) {
            logits[id as usize] = x;
        }
        if let Some(m) = a.state.tool_matcher.as_mut() {
            match m.apply(logits, self.specials.tool_call_end) {
                crate::sampling::MaskOutcome::Forced(t) => return Ok(t),
                crate::sampling::MaskOutcome::Inactive | crate::sampling::MaskOutcome::Masked => {}
            }
        }
        if a.req.params.eos_guard && (a.state.in_think || a.state.in_tool_call) {
            for &eos_id in &self.stop_ids {
                if let Some(slot) = logits.get_mut(eos_id as usize) {
                    *slot = f32::NEG_INFINITY;
                }
            }
        }
        let history = &self.pool.slot(a.slot).tokens;
        Ok(sample_next_token(logits, &a.req.params, &mut a.state, history, &a.generated, &a.dry, &mut a.rng))
    }

    // ------------------------------------------------------------------------------------
    // Admission and prefill
    // ------------------------------------------------------------------------------------

    fn kv_reserve_blocks(&self) -> usize {
        let running = self.active.len() + self.prefilling.len();
        (running * 2).min(self.pool.num_blocks / 4)
    }

    fn can_admit_kv(&self, prompt_len: usize) -> bool {
        if self.active.is_empty() && self.prefilling.is_empty() {
            return true;
        }
        let need = (prompt_len + SPEC_DRAFT + 2).div_ceil(BLOCK_SIZE);
        self.pool.available_blocks() >= need + self.kv_reserve_blocks()
    }

    /// Pause a running request under KV exhaustion by freeing its slot and blocks for recomputation resume.
    fn preempt(&mut self, mut a: ActiveReq) {
        if a.slot != usize::MAX {
            if a.t_first_tok.is_some() {
                let s = self.pool.slot(a.slot);
                a.resume_tokens.clear();
                a.resume_tokens.extend_from_slice(&s.tokens);
            }
            if let Err(e) = self.pool.backend.dflash2_drain_foresight_slot(a.slot) {
                eprintln!("[zinfer] preempt dflash2_drain_foresight_slot({}) failed: {e:#}", a.slot);
            }
            if let Err(e) = self.pool.release_slot(a.slot, false) {
                eprintln!("[zinfer] preempt release_slot({}) failed: {e:#}", a.slot);
            }
            a.slot = usize::MAX;
        }
        a.prefill_cursor = 0;
        a.cached_tokens = 0;
        a.pending_soft.clear();
        a.pending_ncm_inject = false;
        a.has_ncm_c_hat = false;
        a.phase_latched = false;
        a.used_phase_latch = false;
        a.drafts.clear();
        a.draft_probs.clear();
        self.total_preemptions += 1;
        self.preempted.push_back(a);
    }

    fn prefill_opts(&self, req: &GenRequest) -> StepOptions {
        if req.halt_mode == HaltMode::PhaseLatch {
            StepOptions {
                num_loops: 1,
                halt_mode: HaltMode::Off,
                tau_p1: req.tau_p1,
                tau_p2: req.tau_p2,
                loop_cd_omega: None,
            }
        } else {
            StepOptions {
                num_loops: req.num_loops.clamp(1, self.pool.backend.max_loops()),
                halt_mode: req.halt_mode,
                tau_p1: req.tau_p1,
                tau_p2: req.tau_p2,
                loop_cd_omega: req.loop_cd_omega,
            }
        }
    }

    fn admit_pending(&mut self) {
        // Resume preempted requests first so paused work finishes before admitting new arrivals.
        while let Some(mut a) = self.preempted.pop_front() {
            if Self::cancelled(&a) {
                self.finish(a, None);
                continue;
            }
            let prompt_len = a.prefill_ids().len();
            if !self.pool.has_available_slot() || !self.can_admit_kv(prompt_len) {
                self.preempted.push_front(a);
                return;
            }
            let eff_opts = a.opts();
            let uncacheable = a.mm_uncacheable() || !self.pool.backend.cacheable_prefix(&eff_opts);
            let cache_key = self.pool.backend.prefix_cache_key(&eff_opts);
            match self.pool.acquire_slot_with_keys(a.prefill_ids(), a.radix_keys(), cache_key, uncacheable) {
                Ok(Some((slot, matched))) => {
                    if self.pool.backend.has_ncm() {
                        let _ = self.pool.backend.reset_ncm_slot(slot);
                    }
                    self.pool.backend.set_slot_rope_delta(slot, a.rope_delta());
                    a.slot = slot;
                    a.cached_tokens = matched;
                    a.prefill_cursor = matched;
                    self.prefilling.push_back(a);
                }
                Ok(None) => {
                    self.preempted.push_front(a);
                    return;
                }
                Err(e) => self.finish(a, Some(format!("{e:#}"))),
            }
        }

        let mut deferred = 0;
        for _ in 0..self.pending.len() {
            let (req, t_submit) = self.pending.pop_front().expect("pending request");
            if req.cancel.load(Ordering::Relaxed) {
                let a = self.new_active(req, t_submit);
                self.finish(a, None);
                continue;
            }
            if !self.pool.has_available_slot() {
                self.pending.push_front((req, t_submit));
                break;
            }
            if req.prompt_ids.is_empty() || req.prompt_ids.len() + 1 >= self.pool.max_seq_len {
                let a = self.new_active(req, t_submit);
                let msg = format!("prompt length {} must be in [1, {})", a.req.prompt_ids.len(), self.pool.max_seq_len - 1);
                self.finish(a, Some(msg));
                continue;
            }
            if !self.can_admit_kv(req.prompt_ids.len()) {
                self.pending.push_front((req, t_submit));
                break;
            }
            let req_opts = self.prefill_opts(&req);
            let req_cacheable = req.mm.is_none() && self.pool.backend.cacheable_prefix(&req_opts);
            let req_cache_key = self.pool.backend.prefix_cache_key(&req_opts);
            let wait_for_leader = req_cacheable
                && self
                    .prefilling
                    .iter()
                    .any(|l| {
                        let s = self.pool.slot(l.slot);
                        l.req.mm.is_none()
                            && !s.is_multimodal
                            && s.cache_key == req_cache_key
                            && max_cacheable_prefix(l.prefill_ids(), &req.prompt_ids) > l.prefill_cursor
                    });
            if wait_for_leader {
                self.pending.push_back((req, t_submit));
                deferred += 1;
                continue;
            }
            let mut a = self.new_active(req, t_submit);
            let eff_opts = a.opts();
            let uncacheable = a.mm_uncacheable() || !self.pool.backend.cacheable_prefix(&eff_opts);
            let cache_key = self.pool.backend.prefix_cache_key(&eff_opts);
            match self.pool.acquire_slot_with_keys(a.prefill_ids(), a.radix_keys(), cache_key, uncacheable) {
                Ok(Some((slot, matched))) => {
                    if self.pool.backend.has_ncm() {
                        let _ = self.pool.backend.reset_ncm_slot(slot);
                    }
                    self.pool.backend.set_slot_rope_delta(slot, a.rope_delta());
                    a.slot = slot;
                    a.cached_tokens = matched;
                    a.prefill_cursor = matched;
                    a.t_prefill_start = Some(Instant::now());
                    self.prefilling.push_back(a);
                }
                Ok(None) => {
                    self.pending.push_front((a.req, t_submit));
                    break;
                }
                Err(e) => self.finish(a, Some(format!("{e:#}"))),
            }
        }
        self.pending.rotate_right(deferred);
    }
    /// One varlen prefill forward over as many same-option prefilling requests as fit the token
    /// budget. Chunks stop at the last full page so the prompt boundary gets a radix checkpoint.
    fn step_prefill(&mut self) -> bool {
        let mut i = 0;
        while i < self.prefilling.len() {
            if Self::cancelled(&self.prefilling[i]) {
                let a = self.prefilling.remove(i).expect("index in range");
                self.finish(a, None);
            } else {
                i += 1;
            }
        }
        let Some(first) = self.prefilling.front() else { return false };
        let opts = first.opts();
        let max_t = self.pool.backend.max_tokens_per_step();
        let budget = if self.active.is_empty() { max_t } else { self.cfg.prefill_chunk.min(max_t) };
        let max_seqs = self.pool.backend.max_logit_rows();

        let mut ready = Vec::new();
        let mut selected = 0;
        let mut used = 0;
        // Inspect each request once; rotate nonselected requests in place
        // instead of replacing the backing deque on each prefill iteration.
        for _ in 0..self.prefilling.len() {
            let a = self.prefilling.pop_front().expect("prefilling request");
            if a.opts() != opts || used >= budget || selected >= max_seqs {
                self.prefilling.push_back(a);
                continue;
            }
            let total = a.prefill_ids().len();
            let mut end = total.min(a.prefill_cursor + (budget - used));
            if !a.is_resuming()
                && let Some(anchor) = a.req.prefix_anchor.filter(|&x| x >= BLOCK_SIZE && x.is_multiple_of(BLOCK_SIZE))
                && a.prefill_cursor < anchor
                && anchor < end
            {
                end = anchor;
            }
            let aligned = (total / BLOCK_SIZE) * BLOCK_SIZE;
            if a.prefill_cursor < aligned && aligned < end {
                end = aligned;
            } else if end < total {
                // Keep intermediate prefill boundaries page-aligned even when an earlier sequence
                // in the same varlen batch finished with a non-page-aligned tail, otherwise
                // `end.is_multiple_of(BLOCK_SIZE)` stays false for the entire remaining prefill.
                let page_end = (end / BLOCK_SIZE) * BLOCK_SIZE;
                if page_end > a.prefill_cursor {
                    end = page_end;
                }
            }
            used += end - a.prefill_cursor;
            selected += 1;
            let pos0 = self.pool.slot(a.slot).seq_len;
            let extra = if a.spec.uses_mtp() { 1 } else { 0 };
            match self.pool.ensure_blocks(a.slot, pos0 + (end - a.prefill_cursor) + extra) {
                Ok(true) => ready.push((a, end)),
                Ok(false) => {
                    if !ready.is_empty() || !self.prefilling.is_empty() || !self.active.is_empty() {
                        self.preempt(a);
                    } else {
                        self.finish(a, Some(format!("KV pool exhausted during prefill (pos0={pos0})")));
                    }
                }
                Err(e) => self.finish(a, Some(format!("{e:#}"))),
            }
        }
        if ready.is_empty() {
            return true;
        }
        let any_mm = ready.iter().any(|(a, _)| a.req.mm.is_some());
        let ring_slots = self.pool.backend.dflash2_ring_slots();
        if !any_mm && ring_slots > 0 && self.pool.backend.has_dflash2() {
            let mut df2_idx = None;
            for (idx, (a, _end)) in ready.iter().enumerate() {
                let p = &a.req.params;
                // Do not require `*end == prompt_ids.len()`: the page-alignment split above trims
                // any prompt > 16 tokens to a multiple of `BLOCK_SIZE`, whereas `dflash2_prefill`
                // chunks arbitrary prompt lengths internally and primes the full SWA context ring.
                let eligible = matches!(a.spec, SpecMode::DFlash2 | SpecMode::DFlash2Tree)
                    && a.slot < ring_slots
                    && !a.is_resuming()
                    && a.prefill_cursor == 0
                    && self.pool.slot(a.slot).seq_len == 0
                    && !a.req.prompt_ids.is_empty()
                    && a.req.prompt_ids.len() <= self.pool.max_seq_len
                    && a.num_loops == 1
                    && p.temperature >= 0.6
                    && !p.has_any_penalty()
                    && !p.soft_thinking
                    && !p.pure_latent
                    && a.state.tool_matcher.is_none();
                if eligible {
                    df2_idx = Some(idx);
                    break;
                }
            }
            if let Some(idx) = df2_idx {
                let (mut a, end) = ready.remove(idx);
                let slot = a.slot;
                let full_len = a.req.prompt_ids.len();
                let room_ok = if full_len > end {
                    matches!(self.pool.ensure_blocks(slot, full_len), Ok(true))
                } else {
                    true
                };
                if !room_ok {
                    ready.insert(idx, (a, end));
                } else {
                    let _ = self.pool.backend.dflash2_drain_foresight_slot(slot);
                    let tok_res = self.pool.backend.dflash2_prefill_slot(
                        slot,
                        &a.req.prompt_ids,
                        &a.req.params,
                        &mut a.rng,
                    );
                    match tok_res {
                        Ok(Some(tok)) => {
                            {
                                let s = self.pool.slot_mut(slot);
                                s.tokens.clear();
                                s.tokens.extend_from_slice(&a.req.prompt_ids);
                                s.seq_len = full_len;
                            }
                            a.prefill_cursor = full_len;
                            a.t_prefill_end = Some(Instant::now());
                            if !self.emit(&mut a, tok) {
                                self.finish(a, None);
                            } else {
                                self.active.push(a);
                            }
                            // Return any remaining ready requests to `prefilling` for the next tick.
                            for (rem, _) in ready {
                                self.prefilling.push_back(rem);
                            }
                            return true;
                        }
                        Ok(None) => {
                            ready.insert(idx, (a, end));
                        }
                        Err(e) => {
                            self.finish(a, Some(format!("{e:#}")));
                            for (rem, _) in ready {
                                self.prefilling.push_back(rem);
                            }
                            return true;
                        }
                    }
                }
            }
        }
        let fwd = {
            let seqs: Vec<StepSeq<'_>> = ready
                .iter()
                .map(|(a, end)| {
                    let pids = a.prefill_ids();
                    StepSeq {
                        slot: a.slot,
                        tokens: &pids[a.prefill_cursor..*end],
                        start_pos: self.pool.slot(a.slot).seq_len,
                        prev: &pids[..a.prefill_cursor],
                        all_logits: false,
                    }
                })
                .collect();
            if any_mm {
                let owned: Vec<Option<(Vec<[i32; 3]>, Vec<i32>, Vec<u16>)>> = ready
                    .iter()
                    .map(|(a, end)| {
                        a.req.mm.as_ref().map(|m| {
                            let start = a.prefill_cursor;
                            let end = *end;
                            let mut pos_3d = Vec::with_capacity(end - start);
                            for p in start..end {
                                if p < m.pos_3d.len() {
                                    pos_3d.push(m.pos_3d[p]);
                                } else {
                                    pos_3d.push(m.decode_pos_3d(p));
                                }
                            }
                            let (rows, embeds) = if start < a.req.prompt_ids.len() {
                                m.slice_chunk(start, end.min(a.req.prompt_ids.len()))
                            } else {
                                (Vec::new(), Vec::new())
                            };
                            (pos_3d, rows, embeds)
                        })
                    })
                    .collect();
                let mm_slices: Vec<Option<crate::model::mm::StepMm<'_>>> = owned
                    .iter()
                    .map(|o| {
                        o.as_ref().map(|(pos_3d, rows, embeds)| crate::model::mm::StepMm {
                            pos_3d: pos_3d.as_slice(),
                            local_rows: rows.as_slice(),
                            embeds_bf16: embeds.as_slice(),
                        })
                    })
                    .collect();
                self.pool.backend.forward_mm(&seqs, &mm_slices, &opts)
            } else {
                self.pool.backend.forward(&seqs, &opts)
            }
        };
        let out = match fwd {
            Ok(o) => o,
            Err(e) => {
                let msg = format!("{e:#}");
                for (a, _) in ready {
                    self.finish(a, Some(msg.clone()));
                }
                return true;
            }
        };
        self.total_steps += 1;

        let mut done_rows = Vec::new();
        let mut ok = Vec::new();
        for (bi, (mut a, end)) in ready.into_iter().enumerate() {
            a.record_passes(out.pass_counts[bi]);
            let total = a.prefill_ids().len();
            {
                let chunk = &a.prefill_ids()[a.prefill_cursor..end];
                let s = self.pool.slot_mut(a.slot);
                s.seq_len += chunk.len();
                s.tokens.extend_from_slice(chunk);
            }
            let start_cursor = a.prefill_cursor;
            a.prefill_cursor = end;
            let aligned = (total / BLOCK_SIZE) * BLOCK_SIZE;
            let is_anchor = !a.is_resuming() && a.req.prefix_anchor == Some(end);
            if end.is_multiple_of(BLOCK_SIZE)
                && (is_anchor || end == aligned || end - self.pool.slot(a.slot).last_ckpt_tokens >= ckpt_interval_for(end))
            {
                let ck_res = if is_anchor {
                    self.pool.checkpoint_slot_anchor(a.slot)
                } else if !a.is_resuming() && end == aligned {
                    // Preserve the end-of-prefill turn boundary independently of decode rolling
                    // checkpoints so multi-turn agentic prompts reuse the prior turn's prompt
                    // prefix even when assistant decode tokens diverge on the next turn.
                    self.pool.checkpoint_slot_turn_boundary(a.slot)
                } else {
                    // Rolling checkpointing advances one tip per turn instead of burning ~75 LRU
                    // slots during a 150K prefill and evicting every other active agent's state.
                    self.pool.checkpoint_slot_rolling(a.slot)
                };
                if let Err(e) = ck_res {
                    self.finish(a, Some(format!("{e:#}")));
                    continue;
                }
            }
            if a.wants_mtp() && end < total {
                // Keep the MTP KV cache in step with the prompt: row j pairs with prompt token j + 1.
                let next: Vec<u32> = a.prefill_ids()[start_cursor + 1..end + 1].to_vec();
                if let Err(e) = self.mtp_extend_rows(&a, out.token_row0[bi], &next, start_cursor + 1) {
                    self.finish(a, Some(format!("{e:#}")));
                    continue;
                }
            }
            if end == total {
                if a.is_resuming() {
                    // Preempted decode request: resume_tokens ends at g_{k-2}, last_tok is already emitted g_{k-1}.
                    if a.wants_mtp() {
                        let mut next: Vec<u32> = a.resume_tokens[start_cursor + 1..].to_vec();
                        next.push(a.last_tok);
                        let start = start_cursor + 1;
                        let mtp_res = if a.spec == SpecMode::TreeSpark {
                            self.mtp_extend_rows(&a, out.token_row0[bi], &next, start)
                                .and_then(|_| {
                                    if self.pool.backend.treespark_capture_root(a.slot, &a.req.params)? {
                                        Ok(())
                                    } else {
                                        self.mtp_drafts(&mut a, start + next.len() - 1)
                                    }
                                })
                        } else if a.spec.uses_mtp() {
                            self.mtp_extend_rows(&a, out.token_row0[bi], &next, start)
                                .and_then(|_| self.mtp_drafts(&mut a, start + next.len() - 1))
                        } else {
                            self.mtp_extend_rows(&a, out.token_row0[bi], &next, start)
                        };
                        if let Err(e) = mtp_res
                        {
                            self.finish(a, Some(format!("{e:#}")));
                            continue;
                        }
                    }
                    a.resume_tokens.clear();
                    self.active.push(a);
                    continue;
                }
                a.t_prefill_end = Some(Instant::now());
                done_rows.push((ok.len(), out.logit_row0[bi], out.token_row0[bi], start_cursor));
            }
            ok.push(a);
        }
        if done_rows.is_empty() {
            for a in ok.into_iter().rev() {
                self.prefilling.push_front(a);
            }
            return true;
        }
        // Sample the first token of every request whose prompt is complete.
        let sampled = {
            let mut refs: Vec<&mut ActiveReq> = Vec::new();
            let mut rows = Vec::new();
            let mut it = ok.iter_mut().enumerate();
            for &(idx, row, _, _) in &done_rows {
                let a = it.find(|(i, _)| *i == idx).map(|(_, a)| a).expect("prefilled request");
                refs.push(a);
                rows.push(row);
            }
            self.sample_rows(LogitsSource::Main, &mut refs, &rows)
        };
        let sampled = match sampled {
            Ok(s) => s,
            Err(e) => {
                let msg = format!("{e:#}");
                for a in ok {
                    self.finish(a, Some(msg.clone()));
                }
                return true;
            }
        };
        let mut still_prefilling = 0;
        let mut next_done = 0;
        for (idx, mut a) in ok.into_iter().enumerate() {
            if next_done == done_rows.len() || done_rows[next_done].0 != idx {
                self.prefilling.push_back(a);
                still_prefilling += 1;
                continue;
            }
            let pos = next_done;
            next_done += 1;
            let tok = sampled[pos];
            let (_, _, token_row0, start_cursor) = done_rows[pos];
            if !self.emit(&mut a, tok) {
                self.finish(a, None);
                continue;
            }
            if a.wants_mtp() {
                let mut next: Vec<u32> = a.req.prompt_ids[start_cursor + 1..].to_vec();
                next.push(tok);
                let start = start_cursor + 1;
                let mtp_res = if a.spec == SpecMode::TreeSpark {
                    self.mtp_extend_rows(&a, token_row0, &next, start)
                        .and_then(|_| {
                            if self.pool.backend.treespark_capture_root(a.slot, &a.req.params)? {
                                Ok(())
                            } else {
                                self.mtp_drafts(&mut a, start + next.len() - 1)
                            }
                        })
                } else if a.spec.uses_mtp() {
                    self.mtp_extend_rows(&a, token_row0, &next, start).and_then(|_| self.mtp_drafts(&mut a, start + next.len() - 1))
                } else {
                    self.mtp_extend_rows(&a, token_row0, &next, start)
                };
                if let Err(e) = mtp_res
                {
                    self.finish(a, Some(format!("{e:#}")));
                    continue;
                }
            }
            self.active.push(a);
        }
        self.prefilling.rotate_right(still_prefilling);
        true
    }

    // ------------------------------------------------------------------------------------
    // MTP helpers
    // ------------------------------------------------------------------------------------

    fn mtp_extend_rows(&mut self, a: &ActiveReq, token_row0: usize, next: &[u32], start_pos: usize) -> Result<()> {
        let seqs = [MtpSeq { slot: a.slot, token_row0, next_tokens: next, start_pos }];
        if let Some(m) = &a.req.mm
            && start_pos < m.pos_3d.len()
        {
            let end = start_pos + next.len();
            let mut pos_3d = Vec::with_capacity(next.len());
            for p in start_pos..end {
                if p < m.pos_3d.len() {
                    pos_3d.push(m.pos_3d[p]);
                } else {
                    pos_3d.push(m.decode_pos_3d(p));
                }
            }
            let (rows, embeds) = m.slice_chunk(start_pos, end.min(m.pos_3d.len()));
            let mm = [Some(crate::model::mm::StepMm {
                pos_3d: pos_3d.as_slice(),
                local_rows: rows.as_slice(),
                embeds_bf16: embeds.as_slice(),
            })];
            return self.runner().mtp_extend_mm(&seqs, &mm);
        }
        self.runner().mtp_extend(&seqs)
    }

    /// Batched MTP / AMTP drafting across `indices` of `reqs` after ONE batched `mtp_extend`
    /// covering those exact requests in order. Amortizes `draft_lm_head` + MTP layer reads across
    /// all `B` concurrent streams (`B×` fewer memory reads and host syncs at concurrency!).
    fn mtp_drafts_batch(&mut self, reqs: &mut [ActiveReq], targets: &[(usize, usize)]) -> Result<()> {
        if targets.is_empty() {
            return Ok(());
        }
        let m = targets.len();
        let spec = reqs[targets[0].0].spec;
        for &(ri, _) in targets {
            reqs[ri].drafts.clear();
            reqs[ri].draft_probs.clear();
        }
        if spec == SpecMode::Amtp {
            let mut need_mtp = vec![true; m];
            let draft_params: Vec<DraftSampleParams> = targets
                .iter()
                .map(|&(ri, _)| {
                    let a = &reqs[ri];
                    let (t, min_p) = effective_temp_and_min_p(&a.req.params, &a.state);
                    let top_k = if t <= 0.0 {
                        8
                    } else if a.req.params.top_k > 0 {
                        (a.req.params.top_k as usize).max(8).min(MAX_DRAFT_TOPK)
                    } else {
                        MAX_DRAFT_TOPK
                    };
                    DraftSampleParams { temperature: t, top_p: a.req.params.top_p, min_p, top_k }
                })
                .collect();
            for (k, &(ri, _)) in targets.iter().enumerate() {
                let a = &mut reqs[ri];
                let (suffix_toks, mlen) = {
                    let s = self.pool.slot(a.slot);
                    SuffixDrafter::default().propose_with_last(&s.tokens, a.last_tok, SPEC_DRAFT)
                };
                if mlen >= 4 && suffix_toks.len() >= 2 {
                    let sampled = draft_params[k].temperature > 0.0;
                    for &tok in &suffix_toks {
                        a.drafts.push(tok);
                        if sampled {
                            // Deterministic suffix draft has q(tok)=1.0 -> exact Leviathan/Chen rejection sampling.
                            a.draft_probs.push(vec![(tok, 1.0)]);
                        }
                    }
                    need_mtp[k] = false;
                }
            }
            if !need_mtp.iter().any(|&x| x) {
                for &(ri, _) in targets {
                    self.runner().finish_mtp_drafts(reqs[ri].slot)?;
                }
                return Ok(());
            }
            let amtp = AmtpController { max_drafts: SPEC_DRAFT, ..Default::default() };
            let mut step_probs: Vec<Vec<f32>> = vec![Vec::with_capacity(SPEC_DRAFT); m];
            let mut cur_toks = vec![0u32; m];
            let mut want_more = need_mtp.clone();
            let row_reqs: Vec<RowRequest<'_>> = (0..m)
                .map(|r| RowRequest { row: r, penalties: &[], mask: None, fetch: Fetch::TopK(draft_params[r].top_k) })
                .collect();
            let res0 = self.runner().process_logits(LogitsSource::Draft, &row_reqs)?;
            for (k, r) in res0.into_iter().enumerate() {
                match r {
                    RowResult::Candidates(ids, logits) if !ids.is_empty() => {
                        let p = draft_params[k];
                        let a = &mut reqs[targets[k].0];
                        let (tok, probs_opt) = if p.temperature > 0.0 {
                            let eff_top_k = if a.req.params.top_k > 0 { a.req.params.top_k as usize } else { p.top_k };
                            let mut probs = Vec::new();
                            topk_candidates_to_probs(&ids, &logits, p.temperature, p.top_p, p.min_p, eff_top_k, &mut probs);
                            let t = sample_from_probs_with_u(&probs, a.rng.random::<f32>());
                            (t, Some(probs))
                        } else {
                            (ids[0] as u32, None)
                        };
                        cur_toks[k] = tok;
                        if need_mtp[k] {
                            a.drafts.push(tok);
                            if let Some(probs) = probs_opt {
                                a.draft_probs.push(probs);
                            }
                            step_probs[k].push(AmtpController::top1_prob_from_topk(&logits));
                        }
                    }
                    _ => bail!("AMTP draft top-k fetch failed"),
                }
            }
            let slots: Vec<usize> = targets.iter().map(|&(ri, _)| reqs[ri].slot).collect();
            for j in 1..SPEC_DRAFT {
                let mut any_want = false;
                let mut positions = Vec::with_capacity(m);
                for (k, &(ri, last_pos)) in targets.iter().enumerate() {
                    let pos = last_pos + j;
                    let ok_room = pos + 1 < self.pool.max_seq_len && self.pool.ensure_blocks(reqs[ri].slot, pos + 2)?;
                    if want_more[k] && ok_room && amtp.should_continue(&step_probs[k]) {
                        any_want = true;
                    } else {
                        want_more[k] = false;
                    }
                    positions.push(pos.min(self.pool.max_seq_len.saturating_sub(2)));
                }
                if !any_want {
                    break;
                }
                self.runner().mtp_step(&slots, &cur_toks, &positions)?;
                let resj = self.runner().process_logits(LogitsSource::Draft, &row_reqs)?;
                for (k, r) in resj.into_iter().enumerate() {
                    match r {
                        RowResult::Candidates(ids, logits) if !ids.is_empty() => {
                            let p = draft_params[k];
                            let a = &mut reqs[targets[k].0];
                            let (tok, probs_opt) = if p.temperature > 0.0 {
                                let eff_top_k = if a.req.params.top_k > 0 { a.req.params.top_k as usize } else { p.top_k };
                                let mut probs = Vec::new();
                                topk_candidates_to_probs(&ids, &logits, p.temperature, p.top_p, p.min_p, eff_top_k, &mut probs);
                                let t = sample_from_probs_with_u(&probs, a.rng.random::<f32>());
                                (t, Some(probs))
                            } else {
                                (ids[0] as u32, None)
                            };
                            cur_toks[k] = tok;
                            if want_more[k] {
                                a.drafts.push(tok);
                                if let Some(probs) = probs_opt {
                                    a.draft_probs.push(probs);
                                }
                                step_probs[k].push(AmtpController::top1_prob_from_topk(&logits));
                            }
                        }
                        _ => bail!("AMTP draft top-k fetch failed"),
                    }
                }
            }
            for &slot in &slots {
                self.runner().finish_mtp_drafts(slot)?;
            }
            return Ok(());
        }
        let max_spec_k = self.spec_draft_k(spec).max(1);
        let adaptive_batch_cap = if spec == SpecMode::MtpAdaptive && m >= 8 {
            2
        } else if spec == SpecMode::MtpAdaptive && m >= 5 {
            3
        } else {
            max_spec_k
        };
        let want_ks: Vec<usize> = targets
            .iter()
            .map(|&(ri, _)| {
                let a = &reqs[ri];
                let rem = a.req.max_new_tokens.saturating_sub(a.generated.len()).max(1);
                if spec == SpecMode::MtpAdaptive
                    && let Some(ref ctrl) = a.mtp_adaptive
                {
                    ctrl.next_draft_k(rem).min(max_spec_k).min(adaptive_batch_cap).max(1)
                } else {
                    max_spec_k
                }
            })
            .collect();
        let draft_k = want_ks.iter().copied().max().unwrap_or(max_spec_k).max(1);
        let slots: Vec<usize> = targets.iter().map(|&(ri, _)| reqs[ri].slot).collect();
        let mut all_room = true;
        let mut step1_pos = Vec::with_capacity(m);
        for &(ri, last_pos) in targets {
            let max_pos = last_pos + draft_k.saturating_sub(1);
            if max_pos + 1 < self.pool.max_seq_len && self.pool.ensure_blocks(reqs[ri].slot, max_pos + 2)? {
                step1_pos.push(last_pos + 1);
            } else {
                all_room = false;
                break;
            }
        }
        let any_sampled = targets.iter().any(|&(ri, _)| effective_temp_and_min_p(&reqs[ri].req.params, &reqs[ri].state).0 > 0.0);
        if any_sampled {
            let draft_params: Vec<DraftSampleParams> = targets
                .iter()
                .map(|&(ri, _)| {
                    let a = &reqs[ri];
                    let (t, min_p) = effective_temp_and_min_p(&a.req.params, &a.state);
                    let top_k = if t <= 0.0 {
                        1
                    } else if a.req.params.top_k > 0 {
                        (a.req.params.top_k as usize).min(MAX_DRAFT_TOPK)
                    } else {
                        MAX_DRAFT_TOPK
                    };
                    DraftSampleParams { temperature: t, top_p: a.req.params.top_p, min_p, top_k }
                })
                .collect();
            let mut uniforms = vec![0.0f32; draft_k * m];
            for j in 0..draft_k {
                for (k, &(ri, _)) in targets.iter().enumerate() {
                    uniforms[j * m + k] = reqs[ri].rng.random::<f32>();
                }
            }
            if all_room
                && let Some(drafted) = self.runner().mtp_draft_sampled_batch(&slots, &step1_pos, draft_k, &draft_params, &uniforms)?
            {
                for (k, steps) in drafted.into_iter().enumerate() {
                    let a = &mut reqs[targets[k].0];
                    let cap = want_ks[k].min(steps.len()).max(1);
                    let keep = if spec == SpecMode::MtpAdaptive
                        && let Some(ref mut ctrl) = a.mtp_adaptive
                        && ctrl.needs_draft_probs()
                    {
                        let top1: Vec<f32> = steps[..cap]
                            .iter()
                            .map(|(_, p)| p.first().map_or(0.0, |&(_, pr)| pr))
                            .collect();
                        ctrl.prune_draft_k(&top1).min(cap).max(1)
                    } else {
                        cap
                    };
                    for (tok, probs) in steps.into_iter().take(keep) {
                        a.drafts.push(tok);
                        a.draft_probs.push(probs);
                    }
                }
                return Ok(());
            }
            // Generic stochastic drafting fallback (near max_seq_len or mock runners).
            let row_reqs: Vec<RowRequest<'_>> = (0..m)
                .map(|r| RowRequest { row: r, penalties: &[], mask: None, fetch: Fetch::TopK(draft_params[r].top_k) })
                .collect();
            let res0 = self.runner().process_logits(LogitsSource::Draft, &row_reqs)?;
            let mut cur_toks = vec![0u32; m];
            for (k, r) in res0.into_iter().enumerate() {
                match r {
                    RowResult::Candidates(ids, vals) if !ids.is_empty() => {
                        let p = draft_params[k];
                        let mut probs = Vec::new();
                        topk_candidates_to_probs(&ids, &vals, p.temperature, p.top_p, p.min_p, p.top_k, &mut probs);
                        let tok = sample_from_probs_with_u(&probs, uniforms[k]);
                        cur_toks[k] = tok;
                        let a = &mut reqs[targets[k].0];
                        a.drafts.push(tok);
                        a.draft_probs.push(probs);
                    }
                    RowResult::Token(t) => {
                        cur_toks[k] = t;
                        let a = &mut reqs[targets[k].0];
                        a.drafts.push(t);
                        a.draft_probs.push(vec![(t, 1.0)]);
                    }
                    _ => bail!("MTP stochastic draft fetch failed"),
                }
            }
            let mut alive_step = vec![true; m];
            for j in 1..draft_k {
                let mut any_room = false;
                let mut positions = Vec::with_capacity(m);
                for (k, &(ri, last_pos)) in targets.iter().enumerate() {
                    let pos = last_pos + j;
                    let ok_room = alive_step[k]
                        && j < want_ks[k]
                        && pos + 1 < self.pool.max_seq_len
                        && self.pool.ensure_blocks(reqs[ri].slot, pos + 2)?;
                    if ok_room {
                        any_room = true;
                    } else {
                        alive_step[k] = false;
                    }
                    positions.push(pos.min(self.pool.max_seq_len.saturating_sub(2)));
                }
                if !any_room {
                    break;
                }
                self.runner().mtp_step(&slots, &cur_toks, &positions)?;
                let resj = self.runner().process_logits(LogitsSource::Draft, &row_reqs)?;
                for (k, r) in resj.into_iter().enumerate() {
                    match r {
                        RowResult::Candidates(ids, vals) if !ids.is_empty() => {
                            let p = draft_params[k];
                            let mut probs = Vec::new();
                            topk_candidates_to_probs(&ids, &vals, p.temperature, p.top_p, p.min_p, p.top_k, &mut probs);
                            let tok = sample_from_probs_with_u(&probs, uniforms[j * m + k]);
                            cur_toks[k] = tok;
                            if alive_step[k] {
                                let a = &mut reqs[targets[k].0];
                                a.drafts.push(tok);
                                a.draft_probs.push(probs);
                            }
                        }
                        RowResult::Token(t) => {
                            cur_toks[k] = t;
                            if alive_step[k] {
                                let a = &mut reqs[targets[k].0];
                                a.drafts.push(t);
                                a.draft_probs.push(vec![(t, 1.0)]);
                            }
                        }
                        _ => bail!("MTP stochastic draft fetch failed"),
                    }
                }
            }
            if spec == SpecMode::MtpAdaptive {
                for (k, &(ri, _)) in targets.iter().enumerate() {
                    let a = &mut reqs[ri];
                    let cap = want_ks[k].min(a.drafts.len()).max(1);
                    if let Some(ref mut ctrl) = a.mtp_adaptive {
                        let top1: Vec<f32> = a.draft_probs[..cap]
                            .iter()
                            .map(|p| p.first().map_or(0.0, |&(_, pr)| pr))
                            .collect();
                        let keep = ctrl.prune_draft_k(&top1).min(cap).max(1);
                        a.drafts.truncate(keep);
                        a.draft_probs.truncate(keep);
                    } else {
                        a.drafts.truncate(cap);
                        a.draft_probs.truncate(cap);
                    }
                }
            }
            for &slot in &slots {
                self.runner().finish_mtp_drafts(slot)?;
            }
            return Ok(());
        }
        if all_room && let Some(drafted) = self.runner().mtp_draft_greedy_batch(&slots, &step1_pos, draft_k)? {
            for (k, d) in drafted.into_iter().enumerate() {
                let cap = want_ks[k].min(d.len()).max(1);
                reqs[targets[k].0].drafts.extend_from_slice(&d[..cap]);
            }
            return Ok(());
        }
        let row_reqs: Vec<RowRequest<'_>> = (0..m)
            .map(|r| RowRequest { row: r, penalties: &[], mask: None, fetch: Fetch::Argmax })
            .collect();
        let res0 = self.runner().process_logits(LogitsSource::Draft, &row_reqs)?;
        let mut cur_toks = vec![0u32; m];
        for (k, r) in res0.into_iter().enumerate() {
            match r {
                RowResult::Token(t) => {
                    cur_toks[k] = t;
                    reqs[targets[k].0].drafts.push(t);
                }
                _ => bail!("MTP draft fetch failed"),
            }
        }
        let mut alive_step = vec![true; m];
        for j in 1..draft_k {
            let mut any_room = false;
            let mut positions = Vec::with_capacity(m);
            for (k, &(ri, last_pos)) in targets.iter().enumerate() {
                let pos = last_pos + j;
                let ok_room = alive_step[k] && pos + 1 < self.pool.max_seq_len && self.pool.ensure_blocks(reqs[ri].slot, pos + 2)?;
                if ok_room {
                    any_room = true;
                } else {
                    alive_step[k] = false;
                }
                positions.push(pos.min(self.pool.max_seq_len.saturating_sub(2)));
            }
            if !any_room {
                break;
            }
            self.runner().mtp_step(&slots, &cur_toks, &positions)?;
            let resj = self.runner().process_logits(LogitsSource::Draft, &row_reqs)?;
            for (k, r) in resj.into_iter().enumerate() {
                match r {
                    RowResult::Token(t) => {
                        cur_toks[k] = t;
                        if alive_step[k] {
                            reqs[targets[k].0].drafts.push(t);
                        }
                    }
                    _ => bail!("MTP draft fetch failed"),
                }
            }
        }
        for &slot in &slots {
            self.runner().finish_mtp_drafts(slot)?;
        }
        Ok(())
    }

    /// Single-request wrapper around [`Self::mtp_drafts_batch`] (used right after prefill).
    fn mtp_drafts(&mut self, a: &mut ActiveReq, last_pos: usize) -> Result<()> {
        self.mtp_drafts_batch(std::slice::from_mut(a), &[(0, last_pos)])
    }
    // ------------------------------------------------------------------------------------
    // Decode
    // ------------------------------------------------------------------------------------

    fn step_decode(&mut self) {
        if self.active.is_empty() {
            return;
        }
        // Reuse both backing buffers across decode iterations. Stable grouping
        // by first appearance preserves the previous scheduling/RNG order.
        let mut work = std::mem::take(&mut self.decode_work);
        std::mem::swap(&mut work, &mut self.active);
        let max_rows = self.pool.backend.max_logit_rows();
        let mut i = 0;
        while i < work.len() {
            if Self::cancelled(&work[i]) {
                self.finish(work.remove(i), None);
                continue;
            }
            let seq_len = self.pool.slot(work[i].slot).seq_len;
            let draft_k = self.spec_draft_k(work[i].spec);
            if work[i].spec != SpecMode::Off && seq_len + draft_k + 2 > self.pool.max_seq_len {
                // Drop speculation near max_seq_len so the final tokens finish cleanly in plain decode
                // instead of aborting the request with HTTP 500.
                work[i].spec = SpecMode::Off;
                work[i].drafts.clear();
                work[i].draft_probs.clear();
            }
            let extra = if work[i].spec == SpecMode::Off { 1 } else { draft_k + 2 };
            let need = seq_len + extra;
            if need > self.pool.max_seq_len {
                let mut a = work.remove(i);
                a.req.max_new_tokens = a.req.max_new_tokens.min(a.generated.len());
                self.finish(a, None);
                continue;
            }
            loop {
                match self.pool.ensure_blocks(work[i].slot, need) {
                    Ok(true) => { i += 1; break; }
                    Ok(false) => {
                        // Reclaim KV from prefilling requests first, then newest active sequence.
                        if let Some(v) = self.prefilling.pop_back() {
                            self.preempt(v);
                        } else if work.len() > i + 1 {
                            let v = work.pop().expect("victim after i");
                            self.preempt(v);
                        } else if !self.active.is_empty() {
                            let v = self.active.pop().expect("victim in active");
                            self.preempt(v);
                        } else if i > 0 {
                            let v = work.remove(i - 1);
                            i -= 1;
                            self.preempt(v);
                        } else {
                            let a = work.remove(i);
                            self.finish(a, Some(format!("KV pool exhausted at seq_len={need}")));
                            break;
                        }
                    }
                    Err(e) => {
                        let a = work.remove(i);
                        self.finish(a, Some(format!("{e:#}")));
                        break;
                    }
                }
            }
        }
        while !work.is_empty() {
            let key = work[0].group_key();
            let spec = key.1;
            let spec_k = self.spec_draft_k(spec).max(1);
            let per = if spec == SpecMode::Off { max_rows } else { (max_rows / (spec_k + 1)).max(1) };
            let mut group_len = 1;
            for i in 1..work.len() {
                if work[i].group_key() == key {
                    work[group_len..=i].rotate_right(1);
                    group_len += 1;
                }
            }
            while group_len > 0 {
                let n = group_len.min(per);
                let chunk = &mut work[..n];
                self.peak_batch_size = self.peak_batch_size.max(chunk.len());
                let res = match spec {
                    SpecMode::Off => self.decode_plain(chunk),
                    SpecMode::LoopMax
                    | SpecMode::Mtp
                    | SpecMode::MtpK4
                    | SpecMode::MtpK5
                    | SpecMode::MtpK6
                    | SpecMode::MtpAdaptive
                    | SpecMode::Amtp
                    | SpecMode::TreeSpark
                    | SpecMode::DFlash2
                    | SpecMode::DFlash2Tree => self.decode_spec(chunk, spec),
                };
                self.total_steps += 1;
                match res {
                    Err(e) => {
                        let msg = format!("{e:#}");
                        for a in work.drain(..n) {
                            self.finish(a, Some(msg.clone()));
                        }
                    }
                    Ok(alive) => {
                        for (a, keep) in work.drain(..n).zip(alive) {
                            if !keep {
                                self.finish(a, None);
                                continue;
                            }
                            self.active.push(a);
                        }
                    }
                }
                group_len -= n;
            }
        }
        self.decode_work = work;
    }

    fn ensure_room(&mut self, a: &ActiveReq, extra: usize) -> Result<()> {
        let need = self.pool.slot(a.slot).seq_len + extra;
        if need > self.pool.max_seq_len || !self.pool.ensure_blocks(a.slot, need)? {
            bail!("KV pool exhausted or max_seq_len reached at seq_len={need}");
        }
        Ok(())
    }

    /// One lockstep decode step; returns per request whether it continues.
    fn decode_plain(&mut self, reqs: &mut [ActiveReq]) -> Result<Vec<bool>> {
        for a in reqs.iter() {
            self.ensure_room(a, 1)?;
        }
        // LCU causal ablation: overwrite per-slot NCM `c_hat` with donor embeddings before pure-latent forward.
        for a in reqs.iter_mut() {
            if a.state.pure_latent_active
                && let Some(ref donor) = a.req.injected_latent_vectors
                && !donor.is_empty()
            {
                let idx = a.injected_latent_cursor % donor.len();
                if self.pool.backend.write_ncm_slot_concept(a.slot, &donor[idx])? {
                    a.has_ncm_c_hat = true;
                    a.pending_ncm_inject = true;
                    a.injected_latent_cursor += 1;
                }
            }
        }
        let was_pure_latent: Vec<bool> = reqs.iter().map(|a| a.state.pure_latent_active).collect();
        let opts = reqs[0].opts();
        let any_soft = reqs.iter().any(|a| !a.pending_soft.is_empty());
        let any_ncm = reqs.iter().any(|a| a.pending_ncm_inject);
        let out = {
            let seqs: Vec<StepSeq<'_>> = reqs
                .iter()
                .map(|a| {
                    let s = &self.pool.slots[a.slot];
                    StepSeq { slot: a.slot, tokens: std::slice::from_ref(&a.last_tok), start_pos: s.seq_len, prev: &s.tokens, all_logits: false }
                })
                .collect();
            if any_ncm {
                let soft: Vec<Option<&[(u32, f32)]>> = reqs
                    .iter()
                    .map(|a| (!a.pending_soft.is_empty()).then_some(a.pending_soft.as_slice()))
                    .collect();
                let ncm_inject: Vec<bool> = reqs.iter().map(|a| a.pending_ncm_inject).collect();
                self.pool.backend.forward_soft_ncm(&seqs, &soft, &ncm_inject, &opts)?
            } else if any_soft {
                let soft: Vec<Option<&[(u32, f32)]>> = reqs
                    .iter()
                    .map(|a| (!a.pending_soft.is_empty()).then_some(a.pending_soft.as_slice()))
                    .collect();
                self.pool.backend.forward_soft(&seqs, &soft, &opts)?
            } else {
                self.pool.backend.forward(&seqs, &opts)?
            }
        };
        for (a, counts) in reqs.iter_mut().zip(out.pass_counts.iter().copied()) {
            a.record_passes(counts);
            let should_ckpt = {
                let s = self.pool.slot_mut(a.slot);
                s.seq_len += 1;
                s.tokens.push(a.last_tok);
                !a.used_soft_thinking && !a.used_phase_latch && !a.req.params.pure_latent && s.seq_len >= BLOCK_SIZE && s.seq_len.is_multiple_of(BLOCK_SIZE)
            };
            if should_ckpt {
                self.pool.checkpoint_slot_rolling(a.slot)?;
            }
        }
        let mut refs: Vec<&mut ActiveReq> = reqs.iter_mut().collect();
        let sampled = self.sample_rows(LogitsSource::Main, &mut refs, &out.logit_row0)?;
        let alive: Vec<bool> = reqs.iter_mut().zip(sampled.iter().copied()).map(|(a, t)| self.emit(a, t)).collect();
        for (b, a) in reqs.iter_mut().enumerate() {
            let _ = self.maybe_u3_rollback_or_ckpt(a, alive[b])?;
            // Keep MTP KV cache warm across pure-latent steps and pre-populate the first SpecDec
            // drafts on the exact step that exits pure-latent and restores `a.spec` (Bug A fix).
            if alive[b] && (was_pure_latent[b] && a.post_latent_spec.uses_mtp()) {
                let pos = self.pool.slot(a.slot).seq_len;
                let draft_k = self.spec_draft_k(a.spec);
                if pos < self.pool.max_seq_len {
                    self.mtp_extend_rows(a, out.token_row0[b], &[sampled[b]], pos)?;
                    if a.spec.uses_mtp() && pos + draft_k + 2 <= self.pool.max_seq_len {
                        self.mtp_drafts(a, pos)?;
                    }
                }
            }
        }
        Ok(alive)
    }

    /// U3 Zero-Verifier JEPA Surprise Prefix Rollback / calm checkpoint advance.
    /// Returns `Ok(true)` if the slot was rolled back to its last calm snapshot.
    fn maybe_u3_rollback_or_ckpt(&mut self, a: &mut ActiveReq, alive: bool) -> Result<bool> {
        if !alive
            || !a.state.in_think
            || a.req.params.ncm_rollback_max == 0
            || a.req.params.ncm_rollback_thresh >= 2.0
            || !self.pool.backend.can_snapshot()
        {
            return Ok(false);
        }
        let cur_seq_len = self.pool.slot(a.slot).seq_len;
        if let Some(ckpt) = a.rollback_ckpt
            && a.state.ncm_rollbacks < a.req.params.ncm_rollback_max
            && cur_seq_len >= ckpt.seq_len + 16
            && a.surprise.current_win16().is_some_and(|w| w > a.req.params.ncm_rollback_thresh)
        {
            if let Some(&bad_tok) = a.generated.get(ckpt.gen_len)
                && !a.rollback_banned_toks.contains(&bad_tok)
            {
                a.rollback_banned_toks.push(bad_tok);
            }
            self.pool.backend.restore_rollback_snapshot(a.slot)?;
            {
                let s = self.pool.slot_mut(a.slot);
                s.seq_len = ckpt.seq_len;
                s.tokens.truncate(ckpt.seq_len);
            }
            a.generated.truncate(ckpt.gen_len);
            a.last_tok = ckpt.last_tok;
            a.state.think_tokens = ckpt.think_tokens;
            a.state.ncm_halt_streak = 0;
            a.state.ncm_halt_requested = false;
            a.state.ncm_halt_grace = 0;
            a.pending_ncm_inject = ckpt.pending_ncm_inject;
            a.has_ncm_c_hat = ckpt.has_ncm_c_hat;
            a.drafts.clear();
            a.draft_probs.clear();
            a.surprise.reset_window();
            a.state.ncm_rollbacks += 1;
            a.state.ncm_pruned_branches += 1;
            a.state.ncm_early_stopped += 1;
            return Ok(true);
        }
        let need_ckpt = match a.rollback_ckpt {
            None => a.state.think_tokens >= 16,
            Some(ckpt) => cur_seq_len >= ckpt.seq_len + 32,
        };
        let calm = a.surprise.current_win16().is_none_or(|w| w <= a.req.params.ncm_rollback_thresh * 0.90);
        if need_ckpt && calm {
            self.pool.backend.save_rollback_snapshot(a.slot)?;
            a.rollback_ckpt = Some(RollbackCkpt {
                seq_len: cur_seq_len,
                gen_len: a.generated.len(),
                last_tok: a.last_tok,
                think_tokens: a.state.think_tokens,
                pending_ncm_inject: a.pending_ncm_inject,
                has_ncm_c_hat: a.has_ncm_c_hat,
            });
            a.rollback_banned_toks.clear();
        }
        Ok(false)
    }

    /// Speculative step (MTP drafts carried from the previous step, or LoopMax `R = 1` drafts made
    /// now), verified in one `R = num_loops` forward. Rejections restore the captured prefix
    /// directly, or rerun it when the backend cannot retain exact prefixes.
    fn decode_spec(&mut self, reqs: &mut [ActiveReq], spec: SpecMode) -> Result<Vec<bool>> {
        let opts = reqs[0].opts();
        let draft_k = self.spec_draft_k(spec).max(1);
        for a in reqs.iter() {
            self.ensure_room(a, draft_k + 2)?;
        }
        // Mission #44 + #45 Pillar 1 & 3: Live batched `SpecMode::TreeSpark` (`C >= 1`) and
        // `SpecMode::DFlash2Tree` (`C == 1`) delayed-tree speculative step (`N <= 8`, CUDA-graphed
        // `TreeWY` GDN + `zf_attn_tree_paged_batch` verify, `TVD = 0.0`, zero-replay commit).
        // Requests with stateful penalties/grammar/NCM/sub-0.6 cleanly fall back to standard MTP / plain.
        if matches!(spec, SpecMode::TreeSpark | SpecMode::DFlash2 | SpecMode::DFlash2Tree) {
            let is_common_eligible = |a: &ActiveReq| -> bool {
                let p = &a.req.params;
                let has_ncm = self.pool.backend.has_ncm()
                    && match p.ncm_enabled {
                        Some(b) => b,
                        None => p.soft_thinking || p.pure_latent,
                    };
                a.num_loops == 1
                    && p.temperature >= 0.6
                    && !p.has_any_penalty()
                    && !p.soft_thinking
                    && !p.pure_latent
                    && !has_ncm
                    && p.top_n_sigma <= 0.0
                    && p.top_k <= MAX_GPU_TOPK as i64
                    && p.code_temperature.is_none()
                    && p.adaptive_target <= 0.0
                    && a.state.tool_matcher.is_none()
                    && !a.state.think_close_requested
                    && a.rollback_banned_toks.is_empty()
                    && a.drafts.is_empty()
            };
            let is_req_eligible = |a: &ActiveReq| -> bool {
                let p = &a.req.params;
                let tool_blocked = !p.has_tools && p.block_tools_when_none && self.specials.tool_call_start.is_some();
                let eos_blocked = p.eos_guard && (a.state.in_think || a.state.in_tool_call);
                is_common_eligible(a) && !tool_blocked && !eos_blocked
            };
            if spec == SpecMode::DFlash2 {
                // Match `dflash2_prefill_slot` eligibility: do NOT let default-on `block_tools_when_none`
                // / `eos_guard` (`env_flag` defaults to `true`) silently disable live `SpecMode::DFlash2`
                // on standard Thinking-ON / no-tools chat requests.
                let ring_slots = self.pool.backend.dflash2_ring_slots();
                if !reqs.is_empty()
                    && ring_slots > 0
                    && reqs.iter().all(|a| is_common_eligible(a) && a.slot < ring_slots)
                {
                    let eos_id = self.stop_ids.iter().copied().next().unwrap_or(u32::MAX);
                    let slots: Vec<usize> = reqs.iter().map(|a| a.slot).collect();
                    let anchors: Vec<u32> = reqs.iter().map(|a| a.last_tok).collect();
                    let bases: Vec<usize> = slots.iter().map(|&sl| self.pool.slots[sl].seq_len).collect();
                    let is_mms: Vec<bool> = slots.iter().map(|&sl| self.pool.slots[sl].is_multimodal).collect();
                    let params_owned: Vec<SamplingParams> = reqs.iter().map(|a| a.req.params.clone()).collect();
                    let params_refs: Vec<&SamplingParams> = params_owned.iter().collect();
                    if slots.len() != 1 || slots[0] != 0 {
                        let _ = self.pool.backend.dflash2_drain_foresight_slot(0);
                    }
                    let step_out = {
                        let prevs: Vec<&[u32]> = slots.iter().map(|&sl| self.pool.slots[sl].tokens.as_slice()).collect();
                        let mut rngs: Vec<&mut SmallRng> = reqs.iter_mut().map(|a| &mut a.rng).collect();
                        self.pool.backend.dflash2_linear_step_serve(
                            &slots,
                            &anchors,
                            &bases,
                            &prevs,
                            eos_id,
                            &params_refs,
                            &mut rngs,
                        )?
                    };
                    if let Some(emitted_batch) = step_out
                        && emitted_batch.len() == reqs.len()
                        && emitted_batch.iter().all(|e| !e.is_empty())
                    {
                        let mut alive = Vec::with_capacity(reqs.len());
                        for (bi, emitted) in emitted_batch.into_iter().enumerate() {
                            let slot = slots[bi];
                            let anchor = anchors[bi];
                            let base = bases[bi];
                            let acc = emitted.len().saturating_sub(1);
                            let new_seq_len = {
                                let s = self.pool.slot_mut(slot);
                                s.tokens.truncate(base);
                                s.tokens.push(anchor);
                                s.tokens.extend_from_slice(&emitted[..emitted.len() - 1]);
                                s.seq_len = base + emitted.len();
                                s.seq_len
                            };
                            reqs[bi].spec_drafted += 1;
                            reqs[bi].spec_accepted += acc;
                            reqs[bi].record_passes([1, 0, 0]);
                            let mut keep = true;
                            for &tok in &emitted {
                                keep = self.emit(&mut reqs[bi], tok);
                                if !keep {
                                    break;
                                }
                            }
                            if keep
                                && new_seq_len.is_multiple_of(BLOCK_SIZE)
                                && !is_mms[bi]
                                && !reqs[bi].used_soft_thinking
                                && !reqs[bi].used_phase_latch
                                && !reqs[bi].req.params.pure_latent
                            {
                                self.pool.checkpoint_slot_rolling(slot)?;
                            }
                            alive.push(keep);
                        }
                        return Ok(alive);
                    }
                }
                for a in reqs.iter() {
                    let _ = self.pool.backend.dflash2_drain_foresight_slot(a.slot);
                }
                return self.decode_plain(reqs);
            }
            if spec == SpecMode::DFlash2Tree {
                let ring_slots = self.pool.backend.dflash2_ring_slots();
                if !reqs.is_empty()
                    && ring_slots > 0
                    && reqs.iter().all(|a| is_req_eligible(a) && a.slot < ring_slots)
                {
                    let eos_id = self.stop_ids.iter().copied().next().unwrap_or(u32::MAX);
                    let slots: Vec<usize> = reqs.iter().map(|a| a.slot).collect();
                    let anchors: Vec<u32> = reqs.iter().map(|a| a.last_tok).collect();
                    let bases: Vec<usize> = slots.iter().map(|&sl| self.pool.slots[sl].seq_len).collect();
                    let is_mms: Vec<bool> = slots.iter().map(|&sl| self.pool.slots[sl].is_multimodal).collect();
                    let params_owned: Vec<SamplingParams> = reqs.iter().map(|a| a.req.params.clone()).collect();
                    let params_refs: Vec<&SamplingParams> = params_owned.iter().collect();
                    let step_out = {
                        let prevs: Vec<&[u32]> = slots.iter().map(|&sl| self.pool.slots[sl].tokens.as_slice()).collect();
                        let mut rngs: Vec<&mut SmallRng> = reqs.iter_mut().map(|a| &mut a.rng).collect();
                        self.pool.backend.dflash2_tree_step_batch(
                            &slots,
                            &anchors,
                            &bases,
                            &prevs,
                            draft_k,
                            eos_id,
                            &params_refs,
                            &mut rngs,
                        )?
                    };
                    if let Some(emitted_batch) = step_out
                        && emitted_batch.len() == reqs.len()
                        && emitted_batch.iter().all(|e| !e.is_empty())
                    {
                        let mut alive = Vec::with_capacity(reqs.len());
                        for (bi, emitted) in emitted_batch.into_iter().enumerate() {
                            let slot = slots[bi];
                            let anchor = anchors[bi];
                            let base = bases[bi];
                            let acc = emitted.len().saturating_sub(1);
                            let new_seq_len = {
                                let s = self.pool.slot_mut(slot);
                                s.tokens.truncate(base);
                                s.tokens.push(anchor);
                                s.tokens.extend_from_slice(&emitted[..emitted.len() - 1]);
                                s.seq_len = base + emitted.len();
                                s.seq_len
                            };
                            reqs[bi].spec_drafted += 1;
                            reqs[bi].spec_accepted += acc;
                            reqs[bi].record_passes([1, 0, 0]);
                            let mut keep = true;
                            for &tok in &emitted {
                                keep = self.emit(&mut reqs[bi], tok);
                                if !keep {
                                    break;
                                }
                            }
                            if keep
                                && new_seq_len.is_multiple_of(BLOCK_SIZE)
                                && !is_mms[bi]
                                && !reqs[bi].used_soft_thinking
                                && !reqs[bi].used_phase_latch
                                && !reqs[bi].req.params.pure_latent
                            {
                                self.pool.checkpoint_slot_rolling(slot)?;
                            }
                            alive.push(keep);
                        }
                        return Ok(alive);
                    }
                }
                return self.decode_plain(reqs);
            }
            if !reqs.is_empty() && reqs.iter().all(is_req_eligible) {
                let eos_id = self.stop_ids.iter().copied().next().unwrap_or(u32::MAX);
                let slots: Vec<usize> = reqs.iter().map(|a| a.slot).collect();
                let anchors: Vec<u32> = reqs.iter().map(|a| a.last_tok).collect();
                let bases: Vec<usize> = slots.iter().map(|&sl| self.pool.slots[sl].seq_len).collect();
                let is_mms: Vec<bool> = slots.iter().map(|&sl| self.pool.slots[sl].is_multimodal).collect();
                let params_owned: Vec<SamplingParams> = reqs.iter().map(|a| a.req.params.clone()).collect();
                let params_refs: Vec<&SamplingParams> = params_owned.iter().collect();
                let step_out = {
                    let prevs: Vec<&[u32]> = slots.iter().map(|&sl| self.pool.slots[sl].tokens.as_slice()).collect();
                    let mut rngs: Vec<&mut SmallRng> = reqs.iter_mut().map(|a| &mut a.rng).collect();
                    self.pool.backend.treespark_step_batch(
                        &slots,
                        &anchors,
                        &bases,
                        &prevs,
                        draft_k,
                        eos_id,
                        &params_refs,
                        &mut rngs,
                    )?
                };
                if let Some(emitted_batch) = step_out
                    && emitted_batch.len() == reqs.len()
                    && emitted_batch.iter().all(|e| !e.is_empty())
                {
                    let mut alive = Vec::with_capacity(reqs.len());
                    for (bi, emitted) in emitted_batch.into_iter().enumerate() {
                        let slot = slots[bi];
                        let anchor = anchors[bi];
                        let base = bases[bi];
                        let acc = emitted.len().saturating_sub(1);
                        let new_seq_len = {
                            let s = self.pool.slot_mut(slot);
                            s.tokens.truncate(base);
                            s.tokens.push(anchor);
                            s.tokens.extend_from_slice(&emitted[..emitted.len() - 1]);
                            s.seq_len = base + emitted.len();
                            s.seq_len
                        };
                        reqs[bi].spec_drafted += 1;
                        reqs[bi].spec_accepted += acc;
                        reqs[bi].record_passes([1, 0, 0]);
                        let mut keep = true;
                        for &tok in &emitted {
                            keep = self.emit(&mut reqs[bi], tok);
                            if !keep {
                                break;
                            }
                        }
                        if keep
                            && new_seq_len.is_multiple_of(BLOCK_SIZE)
                            && !is_mms[bi]
                            && !reqs[bi].used_soft_thinking
                            && !reqs[bi].used_phase_latch
                            && !reqs[bi].req.params.pure_latent
                        {
                            self.pool.checkpoint_slot_rolling(slot)?;
                        }
                        alive.push(keep);
                    }
                    return Ok(alive);
                }
            }
        }
        let batched = self.runner().can_batched_spec(&opts);
        let fast_prefix = self.runner().can_restore_prefix(&opts);
        if spec == SpecMode::LoopMax {
            for a in reqs.iter() {
                self.runner().snapshot(a.slot)?;
            }
        }
        if spec == SpecMode::LoopMax {
            self.loopmax_drafts(reqs, opts.halt_mode)?;
            for a in reqs.iter() {
                self.runner().restore(a.slot)?;
            }
        }
        if !batched {
            // CRAM and adaptive halting aggregate across a sequence. A
            // multi-row verification changes the target distribution even
            // when every draft is accepted.
            return self.decode_spec_serial(reqs, spec, &opts);
        }
        if !fast_prefix {
            for a in reqs.iter() {
                self.runner().snapshot(a.slot)?;
            }
        }
        let inputs: Vec<([u32; MAX_BATCHER_SPEC_DRAFT + 1], usize)> = reqs.iter().map(|a| {
            let mut tokens = [0; MAX_BATCHER_SPEC_DRAFT + 1];
            let take = a.drafts.len().min(MAX_BATCHER_SPEC_DRAFT);
            tokens[0] = a.last_tok;
            tokens[1..1 + take].copy_from_slice(&a.drafts[..take]);
            (tokens, 1 + take)
        }).collect();
        let ncm_inject: Vec<bool> = reqs.iter().map(|a| a.pending_ncm_inject).collect();
        let any_ncm = ncm_inject.iter().any(|&x| x);
        let out = {
            let seqs: Vec<StepSeq<'_>> = reqs
                .iter()
                .zip(&inputs)
                .map(|(a, (t, len))| {
                    let s = &self.pool.slots[a.slot];
                    StepSeq { slot: a.slot, tokens: &t[..*len], start_pos: s.seq_len, prev: &s.tokens, all_logits: true }
                })
                .collect();
            if any_ncm {
                let soft: Vec<Option<&[(u32, f32)]>> = vec![None; reqs.len()];
                self.pool.backend.forward_soft_ncm(&seqs, &soft, &ncm_inject, &opts)?
            } else {
                self.pool.backend.forward(&seqs, &opts)?
            }
        };
        for (a, counts) in reqs.iter_mut().zip(out.pass_counts.iter().copied()) { a.record_passes(counts); }
        // Continue with acceptance using the retained logits.
        let n = reqs.len();
        for a in reqs.iter() {
            let tok = a.last_tok;
            self.pool.slot_mut(a.slot).tokens.push(tok);
        }
        let mut emitted = vec![[0u32; MAX_BATCHER_SPEC_DRAFT + 1]; n];
        let mut emitted_len = vec![0usize; n];
        let mut alive = vec![true; n];

        // Fast path: when sampling penalties do not depend on accepted tokens within this step
        // (the common thinking/eval case), evaluate all verify rows + NCM previews in ONE GPU
        // call and ONE stream synchronization instead of (SPEC_DRAFT + 1) serial syncs.
        let v = self.pool.backend.vocab_size();
        let all_batchable = reqs.iter().all(|a| {
            let p = &a.req.params;
            !p.has_any_penalty()
                && !p.soft_thinking
                && p.top_n_sigma <= 0.0
                && p.top_k <= MAX_GPU_TOPK as i64
                && p.code_temperature.is_none()
                && p.adaptive_target <= 0.0
                && a.state.tool_matcher.is_none()
                && !a.state.think_close_requested
                && a.rollback_banned_toks.is_empty()
        });
        let mut used_batched = false;
        if all_batchable {
            let has_ncm = self.pool.backend.has_ncm();
            let ncm_for = |p: &SamplingParams| -> bool {
                has_ncm && match p.ncm_enabled { Some(b) => b, None => p.soft_thinking || p.pure_latent }
            };
            let mut flat_offsets = Vec::with_capacity(n);
            let mut total_rows = 0usize;
            for (b, a) in reqs.iter_mut().enumerate() {
                flat_offsets.push(total_rows);
                total_rows += inputs[b].1;
                a.penalties.clear();
                let p = &a.req.params;
                if !p.has_tools
                    && p.block_tools_when_none
                    && let Some(tcs) = self.specials.tool_call_start
                {
                    a.penalties.push(PenaltyEntry { id: tcs as i32, mul: 1.0, add: f32::INFINITY });
                }
                if p.eos_guard && (a.state.in_think || a.state.in_tool_call) {
                    for &eos_id in &self.stop_ids {
                        if (eos_id as usize) < v
                            && !a.penalties.iter().any(|e| e.id == eos_id as i32)
                        {
                            a.penalties.push(PenaltyEntry { id: eos_id as i32, mul: 1.0, add: f32::INFINITY });
                        }
                    }
                }
                if p.pure_latent && !a.state.latent_escalated {
                    if let Some(ts) = self.specials.think_start.filter(|&t| (t as usize) < v)
                        && !a.penalties.iter().any(|e| e.id == ts as i32)
                    {
                        a.penalties.push(PenaltyEntry { id: ts as i32, mul: 1.0, add: f32::INFINITY });
                    }
                    if !a.state.pure_latent_active
                        && let Some(te) = self.specials.think_end.filter(|&t| (t as usize) < v)
                        && !a.penalties.iter().any(|e| e.id == te as i32)
                    {
                        a.penalties.push(PenaltyEntry { id: te as i32, mul: 1.0, add: f32::INFINITY });
                    }
                }
            }
            // Mission #44 / #55: FP32 Bottom-Up Optimal Block Verification (`TVD=0.0`) is default ON
            // (opt-out via `ZINFER_OPT_BLOCK_VERIFY=0`). Compute per-sequence eligibility BEFORE
            // building `flat_reqs` so bonus row `len - 1` requests `Fetch::TopK(k)` and returns
            // `RowResult::Candidates` in the same single GPU sync (zero extra D2H traffic).
            let opt_block_verify = parse_opt_block_verify_env(std::env::var("ZINFER_OPT_BLOCK_VERIFY").ok().as_deref());
            let mut seq_obv_eligible = vec![false; n];
            let mut flat_reqs: Vec<RowRequest<'_>> = Vec::with_capacity(total_rows);
            let mut ncm_spans: Vec<(usize, usize, usize)> = Vec::new();
            let mut seq_ncm_span: Vec<Option<usize>> = vec![None; n];
            for (b, a) in reqs.iter_mut().enumerate() {
                let len = inputs[b].1;
                let start = flat_offsets[b];
                let k = recommended_gpu_topk(&a.req.params, &a.state);
                let p = &a.req.params;
                let (eff_temp, eff_min_p) = effective_temp_and_min_p(p, &a.state);
                let obv_ok = spec_seq_eligible_for_obv(
                    opt_block_verify,
                    k,
                    len,
                    &a.drafts,
                    &a.draft_probs,
                    &a.state,
                    p,
                    ncm_for(p),
                    &self.specials,
                );
                seq_obv_eligible[b] = obv_ok;
                for i in 0..len {
                    let has_draft_q = i < a.drafts.len() && a.draft_probs.get(i).is_some_and(|q| !q.is_empty());
                    let fetch = spec_row_fetch(k, has_draft_q, obv_ok, eff_temp, eff_min_p, p, &mut a.rng);
                    flat_reqs.push(RowRequest {
                        row: out.logit_row0[b] + i,
                        penalties: &a.penalties,
                        mask: None,
                        fetch,
                    });
                }
                if a.state.in_think && ncm_for(&a.req.params) {
                    seq_ncm_span[b] = Some(ncm_spans.len());
                    ncm_spans.push((a.slot, start, len));
                }
            }
            if let Some(flat_results) = self.pool.backend.process_logits_spec_ncm(&flat_reqs, &ncm_spans)? {
                drop(flat_reqs);
                used_batched = true;
                let mut ncm_commits = vec![0usize; ncm_spans.len()];
                let mut target_probs: Vec<(u32, f32)> = Vec::new();
                let think_end_valid = self.specials.think_end.filter(|&t| (t as usize) < v);
                for b in 0..n {
                    let base = flat_offsets[b];
                    let len = inputs[b].1;
                    // Mission #41 / #55: Exact bottom-up Optimal Block Verification (`arXiv:2505.12398`, TVD=0.0)
                    // on the batched speculative path (including inside `<think>`, where circuit breakers
                    // still evaluate on the emitted prefix and halt the block cleanly if triggered).
                    let opt_plan: Option<(usize, u32)> = if seq_obv_eligible[b]
                        && (0..len).all(|j| matches!(flat_results[base + j].0, RowResult::Candidates(..)))
                    {
                        let p = &reqs[b].req.params;
                        let (eff_temp, eff_min_p) = effective_temp_and_min_p(p, &reqs[b].state);
                        let mut t_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(len);
                        for j in 0..len {
                            if let RowResult::Candidates(ref ids, ref vals) = flat_results[base + j].0 {
                                let eff_top_k = if p.top_k > 0 { p.top_k as usize } else { ids.len() };
                                let mut dist = Vec::with_capacity(eff_top_k.min(ids.len()));
                                topk_candidates_to_probs(ids, vals, eff_temp, p.top_p, eff_min_p, eff_top_k, &mut dist);
                                t_dists.push(dist);
                            }
                        }
                        let t_refs: Vec<&[(u32, f32)]> = t_dists.iter().map(|d| d.as_slice()).collect();
                        let d_refs: Vec<&[(u32, f32)]> = reqs[b].draft_probs[..reqs[b].drafts.len()]
                            .iter()
                            .map(|d| d.as_slice())
                            .collect();
                        let eos_opt = reqs[b].drafts.iter().copied().find(|t| self.stop_ids.contains(t));
                        let drafts_slice = reqs[b].drafts.clone();
                        Some(optimal_block_verify_chain(&t_refs, &drafts_slice, &d_refs, eos_opt, &mut reqs[b].rng))
                    } else {
                        None
                    };
                    for i in 0..len {
                        if i > 0 {
                            let prev_tok = inputs[b].0[i];
                            self.pool.slot_mut(reqs[b].slot).tokens.push(prev_tok);
                        }
                        let (ref res, confidence, ncm_tel) = flat_results[base + i];
                        let a = &mut reqs[b];
                        a.pending_confidence = confidence;
                        // Check think-close circuit breakers matching plan_row semantics.
                        let mut forced_tok: Option<u32> = None;
                        if a.state.in_think && let Some(te) = think_end_valid {
                            let periodic = hit_periodic_loop(&a.generated);
                            let copy = hit_cross_turn_think_copy(self.pool.slot(a.slot).tokens.as_slice(), &a.generated);
                            let stag = hit_think_stagnation(&a.generated);
                            let budget = a.req.params.thinking_budget > 0 && a.state.think_tokens >= a.req.params.thinking_budget;
                            if periodic || copy || stag || budget {
                                a.state.think_close_requested = true;
                            }
                            if a.state.think_close_requested || a.state.ncm_halt_requested {
                                let clean = !a.generated.is_empty() && is_clean_think_boundary(&self.tokenizer, a.last_tok);
                                if a.state.ncm_halt_requested && (a.state.ncm_halt_grace >= NCM_HALT_GRACE_CAP || clean) {
                                    a.state.ncm_halted = true;
                                    a.state.ncm_early_stopped += 1;
                                    a.state.ncm_halt_requested = false;
                                    a.state.ncm_halt_grace = 0;
                                    a.state.ncm_halt_streak = 0;
                                    a.state.think_close_requested = false;
                                    a.state.think_close_grace = 0;
                                    forced_tok = Some(te);
                                } else {
                                    if a.state.think_close_requested {
                                        let grace_cap = if periodic || copy { 32 } else { 256 };
                                        if a.state.think_close_grace >= grace_cap || clean {
                                            a.state.thinking_budget_forced = true;
                                            a.state.think_close_requested = false;
                                            a.state.think_close_grace = 0;
                                            a.state.ncm_halt_requested = false;
                                            a.state.ncm_halt_grace = 0;
                                            a.state.ncm_halt_streak = 0;
                                            forced_tok = Some(te);
                                        } else {
                                            a.state.think_close_grace += 1;
                                        }
                                    }
                                    if forced_tok.is_none() && a.state.ncm_halt_requested {
                                        a.state.ncm_halt_grace += 1;
                                    }
                                }
                            }
                        }
                        let has_draft_q = i < a.drafts.len() && a.draft_probs.get(i).is_some_and(|q| !q.is_empty());
                        let (tok, rej_accepted) = if let Some(ft) = forced_tok {
                            a.pending_soft.clear();
                            a.pending_ncm_inject = false;
                            // When OBV is active, terminate the block at the forced circuit-breaker
                            // token so downstream coupled OBV tokens are never consumed after a
                            // deterministic `</think>` override.
                            (ft, opt_plan.is_none() && i < a.drafts.len() && a.drafts[i] == ft)
                        } else if let Some((n_acc, final_tok)) = opt_plan {
                            a.pending_soft.clear();
                            a.pending_ncm_inject = false;
                            if i < n_acc {
                                (a.drafts[i], true)
                            } else {
                                (final_tok, false)
                            }
                        } else {
                            let (t, spec_ok) = match res {
                                RowResult::Token(tok) => (*tok, i < a.drafts.len() && a.drafts[i] == *tok),
                                RowResult::Candidates(ids, vals) if has_draft_q => {
                                    let p = &a.req.params;
                                    let (eff_temp, eff_min_p) = effective_temp_and_min_p(p, &a.state);
                                    let eff_top_k = if p.top_k > 0 { p.top_k as usize } else { ids.len() };
                                    topk_candidates_to_probs(ids, vals, eff_temp, p.top_p, eff_min_p, eff_top_k, &mut target_probs);
                                    rejection_sample_spec(&target_probs, a.drafts[i], &a.draft_probs[i], &mut a.rng)
                                }
                                RowResult::Candidates(ids, vals) => {
                                    let t = sample_from_topk_candidates(ids, vals, &a.req.params, &mut a.state, &mut a.rng);
                                    (t, i < a.drafts.len() && a.drafts[i] == t)
                                }
                            };
                            let ncm_active = a.state.in_think && ncm_for(&a.req.params);
                            if ncm_active {
                                if let Some(span_idx) = seq_ncm_span[b] {
                                    ncm_commits[span_idx] += 1;
                                }
                                if ncm_tel.is_some() {
                                    a.has_ncm_c_hat = true;
                                }
                                if let Some(tel) = ncm_tel {
                                    a.state.ncm_last_p_halt = tel.p_halt;
                                    a.state.ncm_last_drift_energy = tel.drift_energy;
                                    a.state.ncm_last_conv_var = tel.conv_var;
                                    a.state.ncm_drift_energy_sum += tel.drift_energy as f64;
                                    a.state.ncm_drift_energy_count += 1;
                                    a.state.ncm_mean_drift_energy =
                                        (a.state.ncm_drift_energy_sum / a.state.ncm_drift_energy_count as f64) as f32;
                                    if a.state.ncm_steps > 0 {
                                        a.state.ncm_last_surprise_energy = tel.surprise_energy;
                                        a.state.ncm_surprise_energy_sum += tel.surprise_energy as f64;
                                        a.state.ncm_surprise_energy_count += 1;
                                        a.state.ncm_mean_surprise_energy =
                                            (a.state.ncm_surprise_energy_sum / a.state.ncm_surprise_energy_count as f64) as f32;
                                        a.surprise.push(tel.surprise_energy);
                                        a.state.ncm_max_win16_surprise_energy = a.surprise.max_win16;
                                        a.state.ncm_tail32_surprise_energy = a.surprise.tail32_mean();
                                    }
                                    a.state.ncm_last_ebm_energy = tel.ebm_energy;
                                    a.state.ncm_ebm_energy_sum += tel.ebm_energy as f64;
                                    a.state.ncm_ebm_energy_count += 1;
                                    a.state.ncm_mean_ebm_energy =
                                        (a.state.ncm_ebm_energy_sum / a.state.ncm_ebm_energy_count as f64) as f32;
                                    a.ebm_hist.push(tel.ebm_energy);
                                    a.state.ncm_tail32_ebm_energy = a.ebm_hist.tail32_mean();
                                    a.state.ncm_last_cram_energy = tel.cram_energy;
                                    a.state.ncm_cram_energy_sum += tel.cram_energy as f64;
                                    a.state.ncm_cram_energy_count += 1;
                                    a.state.ncm_mean_cram_energy =
                                        (a.state.ncm_cram_energy_sum / a.state.ncm_cram_energy_count as f64) as f32;
                                    if a.req.params.ncm_halt_thresh < 1.0 {
                                        if tel.p_halt >= a.req.params.ncm_halt_thresh {
                                            a.state.ncm_halt_streak += 1;
                                        } else {
                                            a.state.ncm_halt_streak = 0;
                                        }
                                        let conv_ok = a.req.params.ncm_conv_var_thresh >= 1.0
                                            || tel.conv_var <= a.req.params.ncm_conv_var_thresh;
                                        let surp_ok = a.req.params.ncm_halt_surprise_thresh >= 2.0
                                            || tel.surprise_energy <= a.req.params.ncm_halt_surprise_thresh;
                                        let ebm_ok = a.req.params.ncm_halt_ebm_max >= 1.0e8
                                            || tel.ebm_energy <= a.req.params.ncm_halt_ebm_max;
                                        if !a.state.ncm_halt_requested
                                            && a.state.ncm_halt_streak >= NCM_HALT_MIN_STREAK
                                            && conv_ok
                                            && surp_ok
                                            && ebm_ok
                                            && a.state.think_tokens >= a.req.params.ncm_min_think_tokens
                                        {
                                            a.state.ncm_halt_requested = true;
                                            a.state.ncm_halt_grace = 0;
                                        }
                                    } else {
                                        // Observe-only mode (`ncm_halt_thresh >= 1.0`): never trigger an NCM halt.
                                        a.state.ncm_halt_streak = 0;
                                        a.state.ncm_halt_requested = false;
                                        a.state.ncm_halt_grace = 0;
                                    }
                                }
                                if self.specials.is(self.specials.think_end, t) || self.stop_ids.contains(&t) {
                                    a.pending_soft.clear();
                                    a.pending_ncm_inject = false;
                                } else {
                                    a.pending_soft.clear();
                                    let drift_ok = a.req.params.ncm_drift_inject_thresh <= 0.0
                                        || a.state.ncm_steps == 0
                                        || ncm_tel.is_some_and(|tel| tel.drift_energy >= a.req.params.ncm_drift_inject_thresh);
                                    a.pending_ncm_inject = a.has_ncm_c_hat && drift_ok;
                                    let eff_k = self.pool.backend.ncm_breadth_k();
                                    let (ebm_warmup, ebm_delta) = self.pool.backend.ncm_ebm_prune_params();
                                    record_ncm_branch_step(
                                        &mut a.state,
                                        eff_k,
                                        ebm_warmup,
                                        ebm_delta,
                                        ncm_tel.map(|tel| tel.ebm_energy),
                                        drift_ok,
                                    );
                                    a.state.ncm_steps += 1;
                                    if a.pending_ncm_inject {
                                        a.state.ncm_inject_steps += 1;
                                    }
                                }
                            } else {
                                a.pending_soft.clear();
                                a.pending_ncm_inject = false;
                            }
                            (t, spec_ok)
                        };
                        let was_in_think = a.state.in_think;
                        let was_in_tool_call = a.state.in_tool_call;
                        a.state.advance(tok, &self.specials);
                        let entered_ncm_think = !was_in_think && a.state.in_think && ncm_for(&a.req.params);
                        let eos_guard_changed = a.req.params.eos_guard
                            && ((a.state.in_think || a.state.in_tool_call) != (was_in_think || was_in_tool_call));
                        if !a.state.in_think {
                            a.pending_soft.clear();
                            a.pending_ncm_inject = false;
                        } else if !was_in_think {
                            a.has_ncm_c_hat = false;
                            a.pending_ncm_inject = false;
                            if has_ncm {
                                self.pool.backend.reset_ncm_slot(a.slot)?;
                            }
                        }
                        emitted[b][emitted_len[b]] = tok;
                        emitted_len[b] += 1;
                        let was_latched = reqs[b].phase_latched;
                        alive[b] = self.emit(&mut reqs[b], tok);
                        let latch_changed = reqs[b].phase_latched != was_latched;
                        let ncm_state_changed = reqs[b].pending_ncm_inject != ncm_inject[b]
                            || (ncm_inject[b] && self.specials.is(self.specials.think_end, tok))
                            || entered_ncm_think;
                        let accepted = alive[b]
                            && !latch_changed
                            && !ncm_state_changed
                            && !eos_guard_changed
                            && rej_accepted;
                        if !accepted {
                            break;
                        }
                    }
                }
                if !ncm_spans.is_empty() {
                    self.pool.backend.commit_ncm_spec_slots(&ncm_commits)?;
                }
            }
        }
        if !used_batched {
            // Sequential fallback for history-dependent penalties, grammar masks, or mock runners.
            let mut open: Vec<bool> = vec![true; n];
            for i in 0..=draft_k {
                let idx: Vec<usize> = (0..n).filter(|&b| open[b] && i < inputs[b].1).collect();
                if idx.is_empty() {
                    break;
                }
                // The penalty history of row i includes the tokens accepted before it.
                for &b in &idx {
                    if i > 0 {
                        let tok = inputs[b].0[i];
                        let s = self.pool.slot_mut(reqs[b].slot);
                        s.tokens.push(tok);
                    }
                }
                let rows: Vec<usize> = idx.iter().map(|&b| out.logit_row0[b] + i).collect();
                let sampled = {
                    let mut refs: Vec<&mut ActiveReq> = reqs.iter_mut().enumerate().filter(|(b, _)| open[*b] && i < inputs[*b].1).map(|(_, a)| a).collect();
                    self.sample_rows_inner(LogitsSource::Main, &mut refs, &rows, Some(i))?
                };
                for (&b, &(tok, rej_ok)) in idx.iter().zip(&sampled) {
                    emitted[b][emitted_len[b]] = tok;
                    emitted_len[b] += 1;
                    let was_latched = reqs[b].phase_latched;
                    alive[b] = self.emit(&mut reqs[b], tok);
                    let latch_changed = reqs[b].phase_latched != was_latched;
                    // Stop accepting further drafts in this verify pass whenever NCM injection or
                    // PhaseLatch depth toggles so answer/stalled tokens immediately run at the new depth.
                    let ncm_state_changed = reqs[b].pending_ncm_inject != ncm_inject[b]
                        || (ncm_inject[b] && self.specials.is(self.specials.think_end, tok));
                    let accepted = alive[b] && !latch_changed && !ncm_state_changed && rej_ok;
                    if !accepted {
                        open[b] = false;
                    }
                }
            }
        }
        // `tokens` gained the accepted drafts above; bring seq_len / tokens to [last, d1..da].
        let mut replay_idx = Vec::new();
        let mut to_restore: Vec<(usize, usize)> = Vec::new();
        let mut post_restore_ckpts: Vec<(usize, bool)> = Vec::new();
        let mut direct_mtp: Vec<(usize, usize, usize)> = Vec::new();
        for (b, a) in reqs.iter_mut().enumerate() {
            let acc = emitted_len[b] - 1;
            let proposed = a.drafts.len();
            a.spec_drafted += 1;
            a.spec_accepted += acc;
            if let Some(ref mut ctrl) = a.mtp_adaptive
                && proposed > 0
            {
                ctrl.observe_round(proposed, acc);
            }
            let (base, new_seq_len, is_mm) = {
                let s = self.pool.slot_mut(a.slot);
                let base = s.seq_len;
                s.tokens.truncate(base);
                s.tokens.extend_from_slice(&inputs[b].0[..acc + 1]);
                s.seq_len += acc + 1;
                (base, s.seq_len, s.is_multimodal)
            };
            let old_page = base / BLOCK_SIZE;
            let new_page = new_seq_len / BLOCK_SIZE;
            if new_page > old_page && !is_mm && !a.used_soft_thinking && !a.used_phase_latch && !a.req.params.pure_latent {
                let boundary = new_page * BLOCK_SIZE;
                if boundary == new_seq_len {
                    post_restore_ckpts.push((a.slot, true));
                } else if fast_prefix {
                    // Speculative step hopped past a page boundary: capture the exact boundary prefix
                    // before commit_spec/restore_prefix_batch clears prefix_lens.
                    let boundary_acc = boundary - base - 1;
                    self.pool.checkpoint_slot_at(a.slot, boundary, Some(boundary_acc), true, false)?;
                }
            }
            if acc < a.drafts.len() && (alive[b] || (new_seq_len.is_multiple_of(BLOCK_SIZE) && !a.used_soft_thinking && !a.used_phase_latch && !a.req.params.pure_latent)) {
                if fast_prefix {
                    to_restore.push((a.slot, acc));
                } else {
                    self.runner().restore(a.slot)?;
                    replay_idx.push((b, acc, base));
                    continue;
                }
            } else {
                self.runner().commit_spec(a.slot);
            }
            if spec.uses_mtp() && alive[b] && new_seq_len + draft_k + 2 <= self.pool.max_seq_len {
                direct_mtp.push((b, out.token_row0[b], base));
            }
        }
        if !to_restore.is_empty() {
            self.runner().restore_prefix_batch(&to_restore)?;
        }
        for (slot, rolling) in post_restore_ckpts {
            if rolling {
                self.pool.checkpoint_slot_rolling(slot)?;
            } else {
                self.pool.checkpoint_slot(slot)?;
            }
        }
        let mut rolled_back = vec![false; n];
        for (b, a) in reqs.iter_mut().enumerate() {
            rolled_back[b] = self.maybe_u3_rollback_or_ckpt(a, alive[b])?;
        }
        if rolled_back.iter().any(|&r| r) {
            direct_mtp.retain(|&(b, _, _)| !rolled_back[b]);
        }
        if !direct_mtp.is_empty() {
            let ext_seqs: Vec<MtpSeq<'_>> = direct_mtp
                .iter()
                .map(|&(b, row0, base)| MtpSeq {
                    slot: reqs[b].slot,
                    token_row0: row0,
                    next_tokens: &emitted[b][..emitted_len[b]],
                    start_pos: base + 1,
                })
                .collect();
            self.runner().mtp_extend(&ext_seqs)?;
            if spec == SpecMode::TreeSpark {
                let ts_slots: Vec<usize> = direct_mtp.iter().map(|&(b, _, _)| reqs[b].slot).collect();
                let ts_params: Vec<&SamplingParams> = direct_mtp.iter().map(|&(b, _, _)| &reqs[b].req.params).collect();
                if self.pool.backend.treespark_capture_roots(&ts_slots, &ts_params)? {
                    for &(b, _, _) in &direct_mtp {
                        reqs[b].drafts.clear();
                        reqs[b].draft_probs.clear();
                    }
                } else {
                    let targets: Vec<(usize, usize)> = direct_mtp.iter().map(|&(b, _, base)| (b, base + emitted_len[b])).collect();
                    self.mtp_drafts_batch(reqs, &targets)?;
                }
            } else {
                let targets: Vec<(usize, usize)> = direct_mtp.iter().map(|&(b, _, base)| (b, base + emitted_len[b])).collect();
                self.mtp_drafts_batch(reqs, &targets)?;
            }
        }
        if !replay_idx.is_empty() {
            let replay_out = {
                let seqs: Vec<StepSeq<'_>> = replay_idx
                    .iter()
                    .map(|&(b, acc, base)| {
                        let s = &self.pool.slots[reqs[b].slot];
                        StepSeq { slot: reqs[b].slot, tokens: &inputs[b].0[..acc + 1], start_pos: base, prev: &s.tokens[..base], all_logits: false }
                    })
                    .collect();
                let replay_ncm: Vec<bool> = replay_idx.iter().map(|&(b, _, _)| ncm_inject[b]).collect();
                if replay_ncm.iter().any(|&x| x) {
                    let soft: Vec<Option<&[(u32, f32)]>> = vec![None; replay_idx.len()];
                    self.pool.backend.forward_soft_ncm(&seqs, &soft, &replay_ncm, &opts)?
                } else {
                    self.pool.backend.forward(&seqs, &opts)?
                }
            };
            let replay_mtp: Vec<(usize, usize, usize)> = replay_idx
                .iter()
                .enumerate()
                .filter_map(|(ri, &(b, _, base))| {
                    (spec.uses_mtp()
                        && alive[b]
                        && self.pool.slot(reqs[b].slot).seq_len + draft_k + 2 <= self.pool.max_seq_len)
                        .then_some((b, replay_out.token_row0[ri], base))
                })
                .collect();
            if !replay_mtp.is_empty() {
                let ext_seqs: Vec<MtpSeq<'_>> = replay_mtp
                    .iter()
                    .map(|&(b, row0, base)| MtpSeq {
                        slot: reqs[b].slot,
                        token_row0: row0,
                        next_tokens: &emitted[b][..emitted_len[b]],
                        start_pos: base + 1,
                    })
                    .collect();
                self.runner().mtp_extend(&ext_seqs)?;
                if spec == SpecMode::TreeSpark {
                    let ts_slots: Vec<usize> = replay_mtp.iter().map(|&(b, _, _)| reqs[b].slot).collect();
                    let ts_params: Vec<&SamplingParams> = replay_mtp.iter().map(|&(b, _, _)| &reqs[b].req.params).collect();
                    if self.pool.backend.treespark_capture_roots(&ts_slots, &ts_params)? {
                        for &(b, _, _) in &replay_mtp {
                            reqs[b].drafts.clear();
                            reqs[b].draft_probs.clear();
                        }
                    } else {
                        let targets: Vec<(usize, usize)> = replay_mtp.iter().map(|&(b, _, base)| (b, base + emitted_len[b])).collect();
                        self.mtp_drafts_batch(reqs, &targets)?;
                    }
                } else {
                    let targets: Vec<(usize, usize)> = replay_mtp.iter().map(|&(b, _, base)| (b, base + emitted_len[b])).collect();
                    self.mtp_drafts_batch(reqs, &targets)?;
                }
            }
        }
        Ok(alive)
    }
    /// Non-prefix-causal loop schedules must verify with ordinary one-token
    /// target forwards. Consume MTP residuals before the next target forward.
    fn decode_spec_serial(&mut self, reqs: &mut [ActiveReq], spec: SpecMode, opts: &StepOptions) -> Result<Vec<bool>> {
        let draft_k = reqs.iter().map(|a| a.drafts.len()).max().unwrap_or(0).max(self.spec_draft_k(spec)).max(1);
        let proposed_serial: Vec<usize> = reqs.iter().map(|a| a.drafts.len()).collect();
        let mut acc_serial = vec![0usize; reqs.len()];
        let mut observed_serial = vec![false; reqs.len()];
        let mut open = vec![true; reqs.len()];
        let mut alive = open.clone();
        for a in reqs.iter_mut() {
            a.spec_drafted += 1;
        }
        for i in 0..=draft_k {
            let idx: Vec<usize> = (0..reqs.len()).filter(|&b| open[b] && i <= proposed_serial[b]).collect();
            if idx.is_empty() { break; }
            let out = {
                let seqs: Vec<_> = idx.iter().map(|&b| {
                    let a = &reqs[b];
                    let s = &self.pool.slots[a.slot];
                    StepSeq { slot: a.slot, tokens: std::slice::from_ref(&a.last_tok), start_pos: s.seq_len, prev: &s.tokens, all_logits: false }
                }).collect();
                let serial_ncm: Vec<bool> = idx.iter().map(|&b| reqs[b].pending_ncm_inject).collect();
                if serial_ncm.iter().any(|&x| x) {
                    let soft: Vec<Option<&[(u32, f32)]>> = vec![None; idx.len()];
                    self.pool.backend.forward_soft_ncm(&seqs, &soft, &serial_ncm, opts)?
                } else {
                    self.pool.backend.forward(&seqs, opts)?
                }
            };
            for (j, &b) in idx.iter().enumerate() {
                let a = &mut reqs[b];
                a.record_passes(out.pass_counts[j]);
                let should_ckpt = {
                    let s = self.pool.slot_mut(a.slot);
                    s.tokens.push(a.last_tok);
                    s.seq_len += 1;
                    !a.used_soft_thinking && !a.used_phase_latch && s.seq_len >= BLOCK_SIZE && s.seq_len.is_multiple_of(BLOCK_SIZE)
                };
                if should_ckpt {
                    self.pool.checkpoint_slot_rolling(a.slot)?;
                }
            }
            let sampled = {
                let mut refs: Vec<_> = reqs.iter_mut().enumerate().filter(|(b, _)| open[*b] && i <= proposed_serial[*b]).map(|(_, a)| a).collect();
                self.sample_rows_inner(LogitsSource::Main, &mut refs, &out.logit_row0, Some(i))?
            };
            for (j, (&b, &(tok, rej_ok))) in idx.iter().zip(&sampled).enumerate() {
                let a = &mut reqs[b];
                let was_latched = a.phase_latched;
                alive[b] = self.emit(a, tok);
                let accept = alive[b] && a.phase_latched == was_latched && rej_ok && i < proposed_serial[b];
                if accept {
                    a.spec_accepted += 1;
                    acc_serial[b] += 1;
                }
                open[b] = accept;
                if !accept && !observed_serial[b] {
                    observed_serial[b] = true;
                    if let Some(ref mut ctrl) = a.mtp_adaptive
                        && proposed_serial[b] > 0
                    {
                        ctrl.observe_round(proposed_serial[b], acc_serial[b]);
                    }
                }
                if spec.uses_mtp() && alive[b] {
                    let pos = self.pool.slot(a.slot).seq_len;
                    if pos + draft_k + 2 <= self.pool.max_seq_len {
                        self.mtp_extend_rows(a, out.token_row0[j], &[tok], pos)?;
                        if !accept { self.mtp_drafts(a, pos)?; }
                    }
                }
            }
        }
        for (b, a) in reqs.iter_mut().enumerate() {
            if !observed_serial[b]
                && let Some(ref mut ctrl) = a.mtp_adaptive
                && proposed_serial[b] > 0
            {
                ctrl.observe_round(proposed_serial[b], acc_serial[b]);
            }
        }
        Ok(alive)
    }

    /// LoopMax drafting: `SPEC_DRAFT` single-token forwards at `R = 1` (stochastic when `T > 0`, populating `draft_probs`).
    fn loopmax_drafts(&mut self, reqs: &mut [ActiveReq], halt_mode: HaltMode) -> Result<()> {
        let fast = StepOptions { num_loops: 1, halt_mode, ..reqs[0].opts() };
        let mut cur: Vec<u32> = reqs.iter().map(|a| a.last_tok).collect();
        let draft_params: Vec<DraftSampleParams> = reqs
            .iter()
            .map(|a| {
                let (t, min_p) = effective_temp_and_min_p(&a.req.params, &a.state);
                let top_k = if t <= 0.0 {
                    1
                } else if a.req.params.top_k > 0 {
                    (a.req.params.top_k as usize).min(MAX_DRAFT_TOPK)
                } else {
                    MAX_DRAFT_TOPK
                };
                DraftSampleParams { temperature: t, top_p: a.req.params.top_p, min_p, top_k }
            })
            .collect();
        for a in reqs.iter_mut() {
            a.drafts.clear();
            a.draft_probs.clear();
        }
        // Draft history is exactly the current slot history plus each prior
        // draft input. Append in place, then restore the logical history even
        // if the backend reports an error.
        let result = (|| -> Result<()> {
            for j in 0..SPEC_DRAFT {
                let out = {
                    let seqs: Vec<StepSeq<'_>> = reqs
                        .iter()
                        .zip(&cur)
                        .map(|(a, t)| {
                            let s = &self.pool.slots[a.slot];
                            StepSeq { slot: a.slot, tokens: std::slice::from_ref(t), start_pos: s.seq_len + j, prev: &s.tokens, all_logits: false }
                        })
                        .collect();
                    self.pool.backend.forward(&seqs, &fast)?
                };
                let row_reqs: Vec<RowRequest<'_>> = out
                    .logit_row0
                    .iter()
                    .enumerate()
                    .map(|(idx, &row)| {
                        let p = draft_params[idx];
                        let fetch = if p.temperature > 0.0 { Fetch::TopK(p.top_k) } else { Fetch::Argmax };
                        RowRequest { row, penalties: &[], mask: None, fetch }
                    })
                    .collect();
                let res = self.pool.backend.process_logits(LogitsSource::Main, &row_reqs)?;
                for (((a, r), c), &p) in reqs.iter_mut().zip(res).zip(cur.iter_mut()).zip(&draft_params) {
                    let (t, probs_opt) = match r {
                        RowResult::Token(t) => (t, if p.temperature > 0.0 { Some(vec![(t, 1.0)]) } else { None }),
                        RowResult::Candidates(ids, vals) if !ids.is_empty() => {
                            let mut probs = Vec::new();
                            topk_candidates_to_probs(&ids, &vals, p.temperature, p.top_p, p.min_p, p.top_k, &mut probs);
                            let tok = sample_from_probs_with_u(&probs, a.rng.random::<f32>());
                            (tok, Some(probs))
                        }
                        _ => bail!("loopmax draft logit fetch failed"),
                    };
                    self.pool.slot_mut(a.slot).tokens.push(*c);
                    a.drafts.push(t);
                    if let Some(probs) = probs_opt {
                        a.draft_probs.push(probs);
                    }
                    *c = t;
                }
            }
            Ok(())
        })();
        for a in reqs {
            let s = self.pool.slot_mut(a.slot);
            s.tokens.truncate(s.seq_len);
        }
        result
    }

    fn sync_wsp(&mut self) {
        let Some(w) = &self.wsp else { return };
        let state = {
            let g = w.lock();
            if g.version() == self.wsp_applied {
                return;
            }
            g.state().clone()
        };
        match self.pool.backend.apply_wsp(&state) {
            Ok(()) => self.wsp_applied = state.version,
            Err(e) => {
                eprintln!("[zinfer] WSP upload of version {} failed: {e:#}", state.version);
                self.wsp_applied = state.version;
            }
        }
    }

    fn stats(&self) -> Value {
        json!({
            "active_seqs": self.active.len(),
            "prefilling_seqs": self.prefilling.len(),
            "preempted_reqs": self.preempted.len(),
            "queued_reqs": self.pending.len(),
            "peak_batch_size": self.peak_batch_size,
            "total_steps": self.total_steps,
            "total_tokens_generated": self.total_tokens_generated,
            "total_grammar_jump_tokens": self.total_grammar_jump_tokens,
            "total_dry_penalized_steps": self.total_dry_penalized_steps,
            "spec_drafted_steps": self.total_spec_drafted,
            "spec_accepted_tokens": self.total_spec_accepted,
            "total_preemptions": self.total_preemptions,
            "wsp_version": self.wsp_applied,
            "pool": self.pool.stats(),
            "engine": self.pool.backend.info(),
        })
    }

    /// Execute a stateless 5-in-1 auxiliary endpoint on the dedicated uncacheable `aux_slot` when
    /// configured (never evicting chat Radix KV and never blocking behind active chat streams),
    /// falling back to a transient chat slot only when `aux_slot` is disabled.
    /// Returns `None` if no slot is currently available (caller should re-queue and break).
    fn run_aux_endpoint<T>(
        &mut self,
        seed_tokens: &[u32],
        need_len: usize,
        label: &str,
        f: impl FnOnce(&mut R, usize) -> Result<T>,
    ) -> Option<Result<T>> {
        if self.pool.has_aux_slot() {
            return match self.pool.acquire_aux_slot(need_len) {
                Ok(Some(slot)) => {
                    let res = f(&mut self.pool.backend, slot);
                    let _ = self.pool.release_aux_slot();
                    Some(res)
                }
                Ok(None) => None,
                Err(e) => Some(Err(e)),
            };
        }
        match self.pool.acquire_slot(seed_tokens, 1, true) {
            Ok(Some((slot, _))) => {
                let res = match self.pool.ensure_blocks(slot, need_len) {
                    Ok(true) => f(&mut self.pool.backend, slot),
                    Ok(false) => Err(anyhow!("insufficient KV pool blocks for {label} length {need_len}")),
                    Err(e) => Err(e),
                };
                let _ = self.pool.release_slot(slot, false);
                Some(res)
            }
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }

    fn step_decisions(&mut self) {
        while let Some((encoded, reply)) = self.pending_decisions.pop_front() {
            if !self.pool.backend.has_decision() {
                let _ = reply.send(Err(anyhow!("decision sidecar is not loaded (start zinfer with --decision-sidecar)")));
                continue;
            }
            let need_len = encoded.input_ids.len();
            match self.run_aux_endpoint(&encoded.input_ids, need_len, "decision", |be, slot| be.run_decision(slot, &encoded)) {
                Some(res) => {
                    let _ = reply.send(res);
                }
                None => {
                    self.pending_decisions.push_front((encoded, reply));
                    break;
                }
            }
        }
    }

    fn step_spotlights(&mut self) {
        while let Some((req, reply)) = self.pending_spotlights.pop_front() {
            let max_q = req.queries.iter().map(|q| q.token_ids.len()).max().unwrap_or(0);
            let need_len = req.context_ids.len() + max_q;
            match self.run_aux_endpoint(&req.context_ids, need_len, "spotlight", |be, slot| be.run_spotlight(slot, &req)) {
                Some(res) => {
                    let _ = reply.send(res);
                }
                None => {
                    self.pending_spotlights.push_front((req, reply));
                    break;
                }
            }
        }
    }

    fn step_embeds(&mut self) {
        while let Some((req, reply)) = self.pending_embeds.pop_front() {
            let max_len = req.inputs.iter().map(Vec::len).max().unwrap_or(1);
            let first = req.inputs.first().map(Vec::as_slice).unwrap_or(&[]);
            match self.run_aux_endpoint(first, max_len, "embed", |be, slot| be.run_embed(slot, &req)) {
                Some(res) => {
                    let _ = reply.send(res);
                }
                None => {
                    self.pending_embeds.push_front((req, reply));
                    break;
                }
            }
        }
    }

    fn step_action_predicts(&mut self) {
        while let Some((req, reply)) = self.pending_action_predicts.pop_front() {
            let need_len = req.tokens.len().max(1);
            match self.run_aux_endpoint(&req.tokens, need_len, "action_predict", |be, slot| be.run_action_predict(slot, &req)) {
                Some(res) => {
                    let _ = reply.send(res);
                }
                None => {
                    self.pending_action_predicts.push_front((req, reply));
                    break;
                }
            }
        }
    }


    fn step_probes(&mut self) {
        while let Some((req, reply)) = self.pending_probes.pop_front() {
            let need_spot = req.spotlight.as_ref().map_or(0, |s| {
                s.context_ids.len() + s.queries.iter().map(|q| q.token_ids.len()).max().unwrap_or(0)
            });
            let need_dec = req.decision.as_ref().map_or(0, |d| d.input_ids.len());
            let need_raw = req.raw_tokens.as_ref().map_or(0, Vec::len);
            let need_len = need_spot.max(need_dec).max(need_raw).max(1);
            let seed_toks: &[u32] = req
                .spotlight
                .as_ref()
                .map(|s| s.context_ids.as_slice())
                .or_else(|| req.decision.as_ref().map(|d| d.input_ids.as_slice()))
                .or_else(|| req.raw_tokens.as_deref())
                .unwrap_or(&[]);
            match self.run_aux_endpoint(seed_toks, need_len, "state probe", |be, slot| be.run_state_probe(slot, &req)) {
                Some(res) => {
                    let _ = reply.send(res);
                }
                None => {
                    self.pending_probes.push_front((req, reply));
                    break;
                }
            }
        }
    }

    fn step_plugins(&mut self) {
        while let Some((req, reply)) = self.pending_plugins.pop_front() {
            let need_len = req
                .spotlight
                .as_ref()
                .map_or(req.context_ids.len(), |s| {
                    s.context_ids.len() + s.queries.iter().map(|q| q.token_ids.len()).max().unwrap_or(0)
                })
                .max(1);
            let seed = req.spotlight.as_ref().map_or(req.context_ids.as_slice(), |s| s.context_ids.as_slice());
            match self.run_aux_endpoint(seed, need_len, "plugin invoke", |be, slot| be.run_plugin(slot, &req)) {
                Some(res) => {
                    let _ = reply.send(res);
                }
                None => {
                    self.pending_plugins.push_front((req, reply));
                    break;
                }
            }
        }
    }

    fn handle_msg(&mut self, msg: WorkerMsg) -> bool {
        match msg {
            WorkerMsg::Generate(r) => self.pending.push_back((r, Instant::now())),
            WorkerMsg::Decide(enc, tx) => self.pending_decisions.push_back((enc, tx)),
            WorkerMsg::Spotlight(req, tx) => self.pending_spotlights.push_back((req, tx)),
            WorkerMsg::Embed(req, tx) => self.pending_embeds.push_back((req, tx)),
            WorkerMsg::ActionPredict(req, tx) => self.pending_action_predicts.push_back((req, tx)),

            WorkerMsg::StateProbe(req, tx) => self.pending_probes.push_back((req, tx)),
            WorkerMsg::InvokePlugin(req, tx) => self.pending_plugins.push_back((req, tx)),
            WorkerMsg::Stats(tx) => {
                let _ = tx.send(self.stats());
            }
            WorkerMsg::Stop => return false,
        }
        true
    }

    fn run(mut self, rx: Receiver<WorkerMsg>) {
        loop {
            if self.active.is_empty()
                && self.prefilling.is_empty()
                && self.preempted.is_empty()
                && self.pending.is_empty()
                && self.pending_decisions.is_empty()
                && self.pending_spotlights.is_empty()
                && self.pending_embeds.is_empty()
                && self.pending_action_predicts.is_empty()
                && self.pending_probes.is_empty()
                && self.pending_plugins.is_empty()
            {
                match rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(m) => {
                        if !self.handle_msg(m) {
                            return;
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        self.sync_wsp();
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            }
            while let Ok(m) = rx.try_recv() {
                if !self.handle_msg(m) {
                    return;
                }
            }
            self.sync_wsp();
            self.step_decisions();
            self.step_spotlights();
            self.step_embeds();
            self.step_action_predicts();
            self.step_probes();
            self.step_plugins();
            self.admit_pending();
            self.step_prefill();
            self.step_decode();
        }
    }
}

impl BatcherHandle {
    /// Spawn the GPU worker. `make_runner` runs on the worker thread (the CUDA context lives there).
    pub fn spawn<R, F>(
        make_runner: F,
        cfg: BatcherConfig,
        tokenizer: Arc<tokenizers::Tokenizer>,
        specials: SpecialTokenIds,
        stop_ids: HashSet<u32>,
        wsp: Option<SharedWsp>,
    ) -> Result<Self>
    where
        R: ModelRunner + 'static,
        F: FnOnce() -> Result<R> + Send + 'static,
    {
        let (tx, rx) = unbounded::<WorkerMsg>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<(Value, bool)>>();
        let thread = std::thread::Builder::new().name("zinfer-gpu-worker".into()).spawn(move || {
            let built = make_runner().map(|runner| {
                let (max_seqs, max_seq_len, blocks) = (runner.max_seqs(), runner.max_seq_len(), runner.kv_blocks());
                let (gpu_ckpts, cpu_ckpts) = runner.ckpt_capacity();
                let aux_cfg = runner.aux_slot_config();
                let mut pool = PagedSwarmPool::new(runner, max_seqs, blocks * BLOCK_SIZE, max_seq_len, gpu_ckpts, cpu_ckpts);
                if let Some((aux_slot_id, aux_block_base, aux_num_blocks)) = aux_cfg {
                    pool = pool.with_aux_slot(aux_slot_id, aux_block_base, aux_num_blocks);
                }
                Worker {
                    pool,
                    tokenizer,
                    specials,
                    stop_ids,
                    cfg,
                    wsp,
                    wsp_applied: 0,
                    pending: VecDeque::new(),
                    pending_decisions: VecDeque::new(),
                    pending_spotlights: VecDeque::new(),
                    pending_embeds: VecDeque::new(),
                    pending_action_predicts: VecDeque::new(),
                    pending_probes: VecDeque::new(),
                    pending_plugins: VecDeque::new(),
                    preempted: VecDeque::new(),
                    prefilling: VecDeque::new(),
                    active: Vec::with_capacity(max_seqs),
                    decode_work: Vec::with_capacity(max_seqs),
                    cpu_logits: Vec::new(),
                    row_plans: Vec::with_capacity(max_seqs),
                    seed_counter: 0,
                    peak_batch_size: 0,
                    total_steps: 0,
                    total_tokens_generated: 0,
                    total_grammar_jump_tokens: 0,
                    total_dry_penalized_steps: 0,
                    total_spec_drafted: 0,
                    total_spec_accepted: 0,
                    total_preemptions: 0,
                }
            });
            match built {
                Ok(mut w) => {
                    w.sync_wsp();
                    let _ = ready_tx.send(Ok((w.pool.backend.info(), w.pool.backend.has_ncm())));
                    w.run(rx);
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            }
        })?;
        let (info, has_ncm) = ready_rx.recv().map_err(|_| anyhow!("GPU worker exited during load"))??;
        Ok(Self { tx, thread: Some(thread), info, has_ncm })
    }

    pub fn submit(&self, req: GenRequest) -> Result<()> {
        self.tx.send(WorkerMsg::Generate(Box::new(req))).map_err(|_| anyhow!("GPU worker stopped"))
    }

    pub async fn decide(
        &self,
        encoded: crate::model::decision::EncodedRecord,
    ) -> Result<crate::model::decision::DecisionOutput> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::Decide(Box::new(encoded), tx))
            .map_err(|_| anyhow!("GPU worker stopped"))?;
        rx.await.map_err(|_| anyhow!("GPU worker dropped decision reply"))?
    }

    pub async fn spotlight(
        &self,
        req: crate::model::spotlight::SpotlightRequest,
    ) -> Result<crate::model::spotlight::SpotlightOutput> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::Spotlight(Box::new(req), tx))
            .map_err(|_| anyhow!("GPU worker stopped"))?;
        rx.await.map_err(|_| anyhow!("GPU worker dropped spotlight reply"))?
    }

    pub async fn embed(
        &self,
        req: crate::model::spotlight::EmbedRequest,
    ) -> Result<crate::model::spotlight::EmbedOutput> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::Embed(Box::new(req), tx))
            .map_err(|_| anyhow!("GPU worker stopped"))?;
        rx.await.map_err(|_| anyhow!("GPU worker dropped embed reply"))?
    }

    pub async fn action_predict(
        &self,
        req: crate::model::action_predictor::ActionPredictRequest,
    ) -> Result<crate::model::action_predictor::ActionPredictorOutput> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::ActionPredict(Box::new(req), tx))
            .map_err(|_| anyhow!("GPU worker stopped"))?;
        rx.await.map_err(|_| anyhow!("GPU worker dropped action_predict reply"))?
    }


    pub async fn state_probe(
        &self,
        req: crate::model::spotlight::StateProbeRequest,
    ) -> Result<crate::model::spotlight::StateProbeOutput> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::StateProbe(Box::new(req), tx))
            .map_err(|_| anyhow!("GPU worker stopped"))?;
        rx.await.map_err(|_| anyhow!("GPU worker dropped state probe reply"))?
    }

    pub async fn invoke_plugin(
        &self,
        req: crate::plugin::PluginInvokeRequest,
    ) -> Result<crate::plugin::PluginInvokeOutput> {
        let (tx, rx) = oneshot::channel();
        self.tx
            .send(WorkerMsg::InvokePlugin(Box::new(req), tx))
            .map_err(|_| anyhow!("GPU worker stopped"))?;
        rx.await.map_err(|_| anyhow!("GPU worker dropped plugin invoke reply"))?
    }
    pub async fn stats(&self) -> Value {
        let (tx, rx) = oneshot::channel();
        if self.tx.send(WorkerMsg::Stats(tx)).is_err() {
            return json!({"error": "worker stopped"});
        }
        rx.await.unwrap_or_else(|_| json!({"error": "worker stopped"}))
    }

    pub fn stop(&mut self) {
        let _ = self.tx.send(WorkerMsg::Stop);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for BatcherHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::{ConfidenceHistory, ConfidenceStats};

    #[test]
    fn confidence_window_tracks_independent_minima_and_short_trace() {
        let mut h = ConfidenceHistory::default();
        assert_eq!(h.mean(0), None);
        assert_eq!(h.min_mean(1), None);
        for i in 0..80 {
            h.push(ConfidenceStats { self_certainty: i as f32, deepconf_top20: (80-i) as f32 });
            if i == 2 {
                assert_eq!(h.min_mean(0), Some(1.));
                assert_eq!(h.min_mean(1), Some(79.));
            }
        }
        assert_eq!(h.mean(0), Some(39.5));
        assert_eq!(h.mean(1), Some(40.5));
        assert_eq!(h.min_mean(0), Some(31.5)); // first window
        assert_eq!(h.min_mean(1), Some(32.5)); // final window
    }

    #[test]
    fn soft_distribution_normalizes_filters_and_computes_entropy() {
        use super::compute_soft_distribution;
        use crate::sampling::SamplingParams;
        use rand::{SeedableRng, rngs::SmallRng};

        let mut rng = SmallRng::seed_from_u64(7);
        let p = SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            soft_thinking: true,
            soft_top_k: 4,
            soft_min_p: 0.05,
            ..SamplingParams::default()
        };
        // Equal logits for two tokens + tiny third token filtered out by min_p.
        let (anchor, pairs, ent) = compute_soft_distribution(&[10, 20, 30], &[5.0, 5.0, -5.0], &p, &mut rng);
        assert!(anchor == 10 || anchor == 20);
        assert_eq!(pairs.len(), 2);
        assert!((pairs[0].1 - 0.5).abs() < 1e-5 && (pairs[1].1 - 0.5).abs() < 1e-5);
        assert!((ent - 2.0f32.ln()).abs() < 1e-4, "expected ln(2), got {ent}");

        // Peaked single token -> near-zero entropy, greedy anchor picks top-1.
        let pg = SamplingParams { temperature: 0.0, soft_temp: Some(0.5), ..p };
        let (a2, pairs2, ent2) = compute_soft_distribution(&[42, 99], &[20.0, 0.0], &pg, &mut rng);
        assert_eq!(a2, 42);
        assert_eq!(pairs2.len(), 1);
        assert!((pairs2[0].1 - 1.0).abs() < 1e-6);
        assert!(ent2 < 1e-5);
    }

    #[test]
    fn phase_latch_escalates_in_stalled_think_and_unlatches_on_exit() {
        use super::{ActiveReq, ConfidenceHistory, GenRequest, SurpriseHistory};
        use crate::model::arch::{HaltMode, SpecMode};
        use crate::sampling::{DryConfig, SamplingParams, SamplingState, SpecialTokenIds};
        use rand::{SeedableRng, rngs::SmallRng};
        use std::sync::{Arc, atomic::AtomicBool};
        use std::time::Instant;
        use tokio::sync::mpsc;

        let (tx, _rx) = mpsc::unbounded_channel();
        let req = Box::new(GenRequest {
            prompt_ids: vec![1, 2, 3],
            mm: None,
            prefix_anchor: None,
            starts_in_think: true,
            num_loops: 3,
            halt_mode: HaltMode::PhaseLatch,
            tau_p1: 2.5,
            tau_p2: 2.6,
            loop_cd_omega: Some(0.15),
            phase_latch_warmup: 64,
            phase_latch_hard: 128,
            spec_mode: SpecMode::Off,
            max_new_tokens: 512,
            params: SamplingParams::default(),
            tool_matcher: None,
            collect_latent_scratchpad: false,
            injected_latent_vectors: None,
            events: tx,
            cancel: Arc::new(AtomicBool::new(false)),
        });
        let sp = SpecialTokenIds { think_start: Some(10), think_end: Some(11), ..Default::default() };
        let mut a = ActiveReq {
            state: SamplingState::new(true, None),
            dry: DryConfig::from_params(&req.params, &sp),
            rng: SmallRng::seed_from_u64(1),
            slot: 0,
            num_loops: 3,
            spec: SpecMode::Off,
            post_latent_spec: SpecMode::Off,
            cached_tokens: 0,
            prefill_cursor: 0,
            resume_tokens: Vec::new(),
            generated: Vec::new(),
            last_tok: 0,
            penalties: Vec::new(),
            pending_soft: Vec::new(),
            used_soft_thinking: false,
            pending_ncm_inject: false,
            has_ncm_c_hat: false,
            captured_latent_dim: 0,
            captured_latent_vectors: Vec::new(),
            injected_latent_cursor: 0,
            drafts: Vec::new(),
            draft_probs: Vec::new(),
            mtp_adaptive: None,
            spec_drafted: 0,
            spec_accepted: 0,
            pass_counts: [0; 3],
            phase_latched: false,
            used_phase_latch: false,
            phase_latch_triggers: 0,
            phase_latched_tokens: 0,
            confidence: ConfidenceHistory::default(),
            pending_confidence: None,
            surprise: SurpriseHistory::default(),
            ebm_hist: SurpriseHistory::default(),
            rollback_ckpt: None,
            rollback_banned_toks: Vec::new(),
            hit_hard_loop: false,
            t_submit: Instant::now(),
            t_first_tok: None,
            t_prefill_start: None,
            t_prefill_end: None,
            req,
        };
        // Prefill & warmup: bit-exact T=1, HaltMode::Off, no loop contrast.
        assert_eq!(a.opts().num_loops, 1);
        assert_eq!(a.opts().halt_mode, HaltMode::Off);
        assert_eq!(a.opts().loop_cd_omega, None);
        for i in 0..127 {
            a.state.advance(100 + i as u32, &sp);
            a.generated.push(100 + i as u32);
            assert!(!a.update_phase_latch());
            assert_eq!(a.opts().num_loops, 1);
        }
        // Crossing hard-latch step (128) latches into T=3 Syndrome with configured omega.
        a.state.advance(999, &sp);
        a.generated.push(999);
        assert!(a.update_phase_latch());
        assert!(a.phase_latched && a.used_phase_latch);
        assert_eq!(a.phase_latch_triggers, 1);
        assert_eq!(a.opts().num_loops, 3);
        assert_eq!(a.opts().halt_mode, HaltMode::Syndrome);
        assert_eq!(a.opts().loop_cd_omega, Some(0.15));
        // Closing </think> immediately unlatches back to bit-exact T=1 for answer/tool calls.
        a.state.advance(11, &sp);
        a.generated.push(11);
        assert!(a.update_phase_latch());
        assert!(!a.phase_latched);
        assert_eq!(a.opts().num_loops, 1);
        assert_eq!(a.opts().halt_mode, HaltMode::Off);
        assert_eq!(a.opts().loop_cd_omega, None);
    }

    #[test]
    fn obv_serve_request_building_fetches_topk_for_bonus_row_including_in_think() {
        use super::{
            Fetch, parse_opt_block_verify_env, spec_row_fetch, spec_seq_eligible_for_obv,
        };
        use crate::sampling::{SamplingParams, SamplingState, SpecialTokenIds, effective_temp_and_min_p, recommended_gpu_topk};
        use rand::{SeedableRng, rngs::SmallRng};

        assert!(parse_opt_block_verify_env(None));
        assert!(parse_opt_block_verify_env(Some("1")));
        assert!(!parse_opt_block_verify_env(Some("0")));
        assert!(!parse_opt_block_verify_env(Some("false")));
        assert!(!parse_opt_block_verify_env(Some("OFF")));

        // Official Qwen4 Thinking-ON sampling: T=1.0, top_p=0.95, top_k=20.
        let p = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            eos_guard: true,
            ..SamplingParams::default()
        };
        let sp = SpecialTokenIds {
            think_start: Some(151667),
            think_end: Some(151668),
            tool_call_start: Some(151657),
            tool_call_end: Some(151658),
            ..Default::default()
        };
        let state_in_think = SamplingState::new(true, None);
        let drafts = vec![101u32, 102, 103];
        let draft_probs = vec![
            vec![(101u32, 0.7f32), (201, 0.3)],
            vec![(102u32, 0.6f32), (202, 0.4)],
            vec![(103u32, 0.8f32), (203, 0.2)],
        ];
        let len = drafts.len() + 1;
        let k = recommended_gpu_topk(&p, &state_in_think);
        assert!(k > 1);
        let (eff_temp, eff_min_p) = effective_temp_and_min_p(&p, &state_in_think);

        // 1. OBV enabled inside `<think>` with `think_end` configured: MUST be eligible and
        //    request `Fetch::TopK(k)` on ALL rows `0..len`, including bonus row `len - 1`!
        let eligible_think = spec_seq_eligible_for_obv(
            true,
            k,
            len,
            &drafts,
            &draft_probs,
            &state_in_think,
            &p,
            false,
            &sp,
        );
        assert!(eligible_think, "OBV must activate inside <think> when circuit breaker has not fired");
        let mut rng = SmallRng::seed_from_u64(55);
        for i in 0..len {
            let has_draft_q = i < drafts.len();
            let fetch = spec_row_fetch(k, has_draft_q, eligible_think, eff_temp, eff_min_p, &p, &mut rng);
            assert!(
                matches!(fetch, Fetch::TopK(fk) if fk == k),
                "row {i} (bonus={}) must request Fetch::TopK({k}), got {fetch:?}",
                i == len - 1
            );
        }

        // 2. When `ZINFER_OPT_BLOCK_VERIFY=0`, bonus row `len - 1` falls back to `Fetch::Sample`.
        let eligible_off = spec_seq_eligible_for_obv(
            false,
            k,
            len,
            &drafts,
            &draft_probs,
            &state_in_think,
            &p,
            false,
            &sp,
        );
        assert!(!eligible_off);
        let bonus_fetch_off = spec_row_fetch(k, false, eligible_off, eff_temp, eff_min_p, &p, &mut rng);
        assert!(matches!(bonus_fetch_off, Fetch::Sample { .. }));

        // 3. When `eos_guard` is active and drafts contain `</think>`, defer OBV for that single
        //    boundary step so downstream penalty removal stays exact (`TVD = 0.0`).
        let drafts_closing = vec![101u32, 151668, 103];
        let eligible_eos_flip = spec_seq_eligible_for_obv(
            true,
            k,
            len,
            &drafts_closing,
            &draft_probs,
            &state_in_think,
            &p,
            false,
            &sp,
        );
        assert!(!eligible_eos_flip);

        // 4. When `think_close_requested` is already armed, OBV is disabled so circuit breaker runs directly.
        let mut state_closing = SamplingState::new(true, None);
        state_closing.think_close_requested = true;
        assert!(!spec_seq_eligible_for_obv(
            true,
            k,
            len,
            &drafts,
            &draft_probs,
            &state_closing,
            &p,
            false,
            &sp,
        ));
    }

    #[test]
    fn obv_live_serve_commit_activates_preserves_tvd_zero_and_honors_think_circuit_breaker() {
        use super::{
            ActiveReq, BatcherConfig, ConfidenceHistory, DraftSampleParams, Fetch, ForwardOut,
            GenEvent, GenRequest, LogitsSource, ModelRunner, MtpSeq, NcmStepTelemetry,
            PagedSwarmPool, PoolBackend, RowRequest, RowResult, StepOptions, StepSeq,
            SurpriseHistory, Worker,
        };
        use crate::model::arch::{HaltMode, SpecMode};
        use crate::sampling::{SamplingParams, SpecialTokenIds};
        use crate::scheduler::radix::CkptBackend;
        use anyhow::Result;
        use rand::{Rng, SeedableRng, rngs::SmallRng};
        use std::collections::{HashSet, VecDeque};
        use std::sync::{Arc, atomic::{AtomicBool, AtomicUsize, Ordering}};
        use tokio::sync::mpsc;

        // Deterministic CPU ModelRunner that records whether bonus row `len - 1` received
        // `Fetch::TopK` in `process_logits_spec_ncm`, emits a fixed target distribution with
        // a compensatory downstream boost (so OBV strictly outperforms token-by-token), and
        // supports verifying both `TVD = 0.0` marginals and `thinking_budget` forcing `</think>`.
        struct ObvSpyRunner {
            bonus_topk_hits: Arc<AtomicUsize>,
            bonus_sample_hits: Arc<AtomicUsize>,
            draft_rng: SmallRng,
        }

        impl CkptBackend for ObvSpyRunner {
            fn save_to_gpu(&mut self, _gpu_slot: usize, _seq_slot: usize) -> Result<()> { Ok(()) }
            fn demote_gpu_to_cpu(&mut self, _gpu_slot: usize, _cpu_slot: usize) -> Result<()> { Ok(()) }
            fn restore_from_gpu(&mut self, _gpu_slot: usize, _seq_slot: usize) -> Result<()> { Ok(()) }
            fn restore_from_cpu(&mut self, _cpu_slot: usize, _seq_slot: usize) -> Result<()> { Ok(()) }
            fn promote_from_seq(&mut self, _seq_slot: usize, _gpu_slot: usize) -> Result<()> { Ok(()) }
        }

        impl PoolBackend for ObvSpyRunner {
            fn set_block_table(&mut self, _slot: usize, _start: usize, _blocks: &[u32]) -> Result<()> { Ok(()) }
            fn zero_recurrent(&mut self, _slot: usize) -> Result<()> { Ok(()) }
        }

        impl ModelRunner for ObvSpyRunner {
            fn max_seqs(&self) -> usize { 2 }
            fn max_seq_len(&self) -> usize { 1024 }
            fn kv_blocks(&self) -> usize { 64 }
            fn ckpt_capacity(&self) -> (usize, usize) { (0, 0) }
            fn vocab_size(&self) -> usize { 64 }
            fn eos_token_id(&self) -> u32 { 16 }
            fn max_tokens_per_step(&self) -> usize { 128 }
            fn max_logit_rows(&self) -> usize { 128 }
            fn max_loops(&self) -> usize { 1 }
            fn default_loops(&self) -> usize { 1 }
            fn has_mtp(&self) -> bool { true }
            fn can_snapshot(&self) -> bool { true }
            fn can_restore_prefix(&self, _opts: &StepOptions) -> bool { true }
            fn restore_prefix(&mut self, _slot: usize, _accepted: usize) -> Result<()> { Ok(()) }
            fn forward(&mut self, seqs: &[StepSeq<'_>], _opts: &StepOptions) -> Result<ForwardOut> {
                let mut logit_row0 = Vec::with_capacity(seqs.len());
                let mut token_row0 = Vec::with_capacity(seqs.len());
                let mut off = 0usize;
                for s in seqs {
                    logit_row0.push(off);
                    token_row0.push(off);
                    off += s.tokens.len();
                }
                Ok(ForwardOut {
                    logit_row0,
                    token_row0,
                    pass_counts: vec![[1, 0, 0]; seqs.len()],
                })
            }
            fn process_logits(&mut self, _src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
                Ok(reqs
                    .iter()
                    .map(|r| match r.fetch {
                        Fetch::TopK(_) => RowResult::Candidates(vec![10, 11], vec![0.40f32.ln(), 0.60f32.ln()]),
                        Fetch::Argmax | Fetch::Sample { .. } => RowResult::Token(10),
                    })
                    .collect())
            }
            fn process_logits_spec_ncm(
                &mut self,
                reqs: &[RowRequest<'_>],
                _ncm_spans: &[(usize, usize, usize)],
            ) -> Result<Option<Vec<(RowResult, Option<ConfidenceStats>, Option<NcmStepTelemetry>)>>> {
                let len = reqs.len();
                if len >= 2 {
                    match reqs[len - 1].fetch {
                        Fetch::TopK(_) => { self.bonus_topk_hits.fetch_add(1, Ordering::Relaxed); }
                        Fetch::Sample { .. } => { self.bonus_sample_hits.fetch_add(1, Ordering::Relaxed); }
                        Fetch::Argmax => {}
                    }
                }
                let mut out = Vec::with_capacity(len);
                for (i, r) in reqs.iter().enumerate() {
                    let (ids, vals) = if i == 0 {
                        (vec![10, 11], vec![0.40f32.ln(), 0.60f32.ln()])
                    } else if i + 1 < len {
                        (vec![10, 11], vec![0.90f32.ln(), 0.10f32.ln()])
                    } else {
                        (vec![12, 10], vec![0.99f32.ln(), 0.01f32.ln()])
                    };
                    let res = match r.fetch {
                        Fetch::TopK(_) => RowResult::Candidates(ids, vals),
                        Fetch::Argmax | Fetch::Sample { .. } => RowResult::Token(ids[0] as u32),
                    };
                    out.push((res, None, None));
                }
                Ok(Some(out))
            }
            fn mtp_extend(&mut self, _seqs: &[MtpSeq<'_>]) -> Result<()> { Ok(()) }
            fn mtp_step(&mut self, _slots: &[usize], _tokens: &[u32], _positions: &[usize]) -> Result<()> { Ok(()) }
            fn mtp_draft_sampled_batch(
                &mut self,
                slots: &[usize],
                _step1_positions: &[usize],
                draft_k: usize,
                _params: &[DraftSampleParams],
                _uniforms: &[f32],
            ) -> Result<Option<Vec<Vec<(u32, Vec<(u32, f32)>)>>>> {
                let mut out = Vec::with_capacity(slots.len());
                for _ in slots {
                    let mut seq_drafts = Vec::with_capacity(draft_k);
                    for j in 0..draft_k {
                        let (p10, p11) = if j == 0 { (0.80f32, 0.20f32) } else { (0.50f32, 0.50f32) };
                        let tok = if self.draft_rng.random::<f32>() < p10 { 10 } else { 11 };
                        seq_drafts.push((tok, vec![(10, p10), (11, p11)]));
                    }
                    out.push(seq_drafts);
                }
                Ok(Some(out))
            }
            fn snapshot(&mut self, _slot: usize) -> Result<()> { Ok(()) }
            fn restore(&mut self, _slot: usize) -> Result<()> { Ok(()) }
            fn apply_wsp(&mut self, _state: &crate::model::wsp::WspState) -> Result<()> { Ok(()) }
            fn info(&self) -> serde_json::Value { serde_json::json!({}) }
        }

        // Build a lightweight tokenizer with `<|im_end|>` and `</think>` = 15 (clean boundary token).
        let tok_json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "a": 1, "b": 2, "c": 3, "t10": 10, "t11": 11, "t12": 12, ".": 13, "<think>": 14, "</think>": 15, "<|im_end|>": 16},
                "unk_token": "<unk>"
            }
        }"#;
        let tokenizer = Arc::new(tokenizers::Tokenizer::from_bytes(tok_json.as_bytes()).unwrap());
        let specials = SpecialTokenIds {
            think_start: Some(14),
            think_end: Some(15),
            ..Default::default()
        };
        let stop_ids: HashSet<u32> = [16u32].into_iter().collect();

        // 1. Live `serve` `decode_spec` inside `<think>` with `thinking_budget = 0`:
        //    proves bonus row receives `Fetch::TopK` (not `Fetch::Sample`) and OBV activates
        //    while preserving exact first-token marginal `p(10) = 0.40`.
        let topk_hits = Arc::new(AtomicUsize::new(0));
        let sample_hits = Arc::new(AtomicUsize::new(0));
        let runner = ObvSpyRunner {
            bonus_topk_hits: topk_hits.clone(),
            bonus_sample_hits: sample_hits.clone(),
            draft_rng: SmallRng::seed_from_u64(55_101),
        };
        let pool = PagedSwarmPool::new(runner, 2, 64 * super::BLOCK_SIZE, 1024, 0, 0);
        let mut batcher = Worker {
            pool,
            tokenizer: tokenizer.clone(),
            specials: specials.clone(),
            stop_ids,
            cfg: BatcherConfig::default(),
            wsp: None,
            wsp_applied: 0,
            pending: VecDeque::new(),
            pending_decisions: VecDeque::new(),
            pending_spotlights: VecDeque::new(),
            pending_embeds: VecDeque::new(),
            pending_action_predicts: VecDeque::new(),
            pending_probes: VecDeque::new(),
            pending_plugins: VecDeque::new(),
            preempted: VecDeque::new(),
            prefilling: VecDeque::new(),
            active: Vec::new(),
            decode_work: Vec::new(),
            cpu_logits: Vec::new(),
            row_plans: Vec::new(),
            seed_counter: 0,
            peak_batch_size: 0,
            total_steps: 0,
            total_tokens_generated: 0,
            total_grammar_jump_tokens: 0,
            total_dry_penalized_steps: 0,
            total_spec_drafted: 0,
            total_spec_accepted: 0,
            total_preemptions: 0,
        };
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            eos_guard: true,
            ..SamplingParams::default()
        };
        let n_steps = 400usize;
        let mut first_tok_10 = 0usize;
        let mut total_acc = 0usize;
        for step in 0..n_steps {
            let (step_tx, mut step_rx) = mpsc::unbounded_channel();
            let req = Box::new(GenRequest {
                prompt_ids: vec![1, 2, 3],
                mm: None,
                prefix_anchor: None,
                starts_in_think: true,
                num_loops: 1,
                halt_mode: HaltMode::Off,
                tau_p1: 2.5,
                tau_p2: 2.6,
                loop_cd_omega: None,
                phase_latch_warmup: 64,
                phase_latch_hard: 128,
                spec_mode: SpecMode::Mtp,
                max_new_tokens: 16,
                params: params.clone(),
                tool_matcher: None,
                collect_latent_scratchpad: false,
                injected_latent_vectors: None,
                events: step_tx,
                cancel: Arc::new(AtomicBool::new(false)),
            });
            let mut active = ActiveReq {
                state: crate::sampling::SamplingState::new(true, None),
                dry: crate::sampling::DryConfig::from_params(&req.params, &specials),
                rng: SmallRng::seed_from_u64(90_000 + step as u64),
                slot: 0,
                num_loops: 1,
                spec: SpecMode::Mtp,
                post_latent_spec: SpecMode::Mtp,
                cached_tokens: 0,
                prefill_cursor: 3,
                resume_tokens: Vec::new(),
                generated: Vec::new(),
                last_tok: 3,
                penalties: Vec::new(),
                pending_soft: Vec::new(),
                used_soft_thinking: false,
                pending_ncm_inject: false,
                has_ncm_c_hat: false,
                captured_latent_dim: 0,
                captured_latent_vectors: Vec::new(),
                injected_latent_cursor: 0,
                drafts: vec![10, 10, 10],
                draft_probs: vec![
                    vec![(10, 0.80), (11, 0.20)],
                    vec![(10, 0.50), (11, 0.50)],
                    vec![(10, 0.50), (11, 0.50)],
                ],
                mtp_adaptive: None,
                spec_drafted: 0,
                spec_accepted: 0,
                pass_counts: [0; 3],
                phase_latched: false,
                used_phase_latch: false,
                phase_latch_triggers: 0,
                phase_latched_tokens: 0,
                confidence: ConfidenceHistory::default(),
                pending_confidence: None,
                surprise: SurpriseHistory::default(),
                ebm_hist: SurpriseHistory::default(),
                rollback_ckpt: None,
                rollback_banned_toks: Vec::new(),
                hit_hard_loop: false,
                t_submit: std::time::Instant::now(),
                t_first_tok: None,
                t_prefill_start: None,
                t_prefill_end: None,
                req,
            };
            // Sample drafts from q so marginal distribution matches true target p!
            let mut d_rng = SmallRng::seed_from_u64(50_000 + step as u64);
            active.drafts[0] = if d_rng.random::<f32>() < 0.80 { 10 } else { 11 };
            active.drafts[1] = if d_rng.random::<f32>() < 0.50 { 10 } else { 11 };
            active.drafts[2] = if d_rng.random::<f32>() < 0.50 { 10 } else { 11 };
            batcher.pool.slot_mut(0).tokens = vec![1, 2, 3];
            batcher.pool.slot_mut(0).seq_len = 3;
            let mut slice = [active];
            let _ = batcher.decode_spec(&mut slice, SpecMode::Mtp).unwrap();
            total_acc += slice[0].spec_accepted;
            if let Ok(GenEvent::Token(id)) = step_rx.try_recv() && id == 10 {
                first_tok_10 += 1;
            }
        }
        assert_eq!(topk_hits.load(Ordering::Relaxed), n_steps, "every live serve step must request Fetch::TopK on bonus row");
        assert_eq!(sample_hits.load(Ordering::Relaxed), 0, "bonus row must never downgrade to Fetch::Sample when OBV is active");
        let emp_p10 = first_tok_10 as f64 / n_steps as f64;
        assert!(
            (emp_p10 - 0.40).abs() < 0.08,
            "live serve OBV tok0 marginal must match target p(10)=0.40 (got {emp_p10:.3})"
        );
        // Under Leviathan/Chen, expected accepted tokens is 0.50*0.80 + ... <= 1.2; under OBV it exceeds 1.5!
        let mean_acc = total_acc as f64 / n_steps as f64;
        assert!(
            mean_acc > 1.35,
            "live serve OBV inside <think> must lift mean accepted tokens (got {mean_acc:.3})"
        );

        // 2. Thinking circuit-breaker test: `thinking_budget = 1` triggers on emitted prefix `i = 1`
        //    when `last_tok = 13` (".", clean boundary) and forces `</think>` (15) while stopping
        //    the OBV block cleanly right at `</think>`!
        let mut budget_params = params;
        budget_params.thinking_budget = 1;
        let (btx, mut brx) = mpsc::unbounded_channel();
        let breq = Box::new(GenRequest {
            prompt_ids: vec![1, 2, 3],
            mm: None,
            prefix_anchor: None,
            starts_in_think: true,
            num_loops: 1,
            halt_mode: HaltMode::Off,
            tau_p1: 2.5,
            tau_p2: 2.6,
            loop_cd_omega: None,
            phase_latch_warmup: 64,
            phase_latch_hard: 128,
            spec_mode: SpecMode::Mtp,
            max_new_tokens: 16,
            params: budget_params,
            tool_matcher: None,
            collect_latent_scratchpad: false,
            injected_latent_vectors: None,
            events: btx,
            cancel: Arc::new(AtomicBool::new(false)),
        });
        let mut b_active = ActiveReq {
            state: crate::sampling::SamplingState::new(true, None),
            dry: crate::sampling::DryConfig::from_params(&breq.params, &specials),
            rng: SmallRng::seed_from_u64(777),
            slot: 0,
            num_loops: 1,
            spec: SpecMode::Mtp,
            post_latent_spec: SpecMode::Mtp,
            cached_tokens: 0,
            prefill_cursor: 3,
            resume_tokens: Vec::new(),
            generated: vec![13], // clean "." already emitted
            last_tok: 13,
            penalties: Vec::new(),
            pending_soft: Vec::new(),
            used_soft_thinking: false,
            pending_ncm_inject: false,
            has_ncm_c_hat: false,
            captured_latent_dim: 0,
            captured_latent_vectors: Vec::new(),
            injected_latent_cursor: 0,
            drafts: vec![10, 10, 10],
            draft_probs: vec![
                vec![(10, 0.40), (11, 0.60)],
                vec![(10, 0.90), (11, 0.10)],
                vec![(10, 0.90), (11, 0.10)],
            ],
            mtp_adaptive: None,
            spec_drafted: 0,
            spec_accepted: 0,
            pass_counts: [0; 3],
            phase_latched: false,
            used_phase_latch: false,
            phase_latch_triggers: 0,
            phase_latched_tokens: 0,
            confidence: ConfidenceHistory::default(),
            pending_confidence: None,
            surprise: SurpriseHistory::default(),
            ebm_hist: SurpriseHistory::default(),
            rollback_ckpt: None,
            rollback_banned_toks: Vec::new(),
            hit_hard_loop: false,
            t_submit: std::time::Instant::now(),
            t_first_tok: None,
            t_prefill_start: None,
            t_prefill_end: None,
            req: breq,
        };
        b_active.state.think_tokens = 1; // already at thinking_budget = 1, last_tok = 13 (".") -> immediate clean force at i=0!
        batcher.pool.slot_mut(0).tokens = vec![1, 2, 3, 13];
        batcher.pool.slot_mut(0).seq_len = 4;
        let mut b_slice = [b_active];
        let _ = batcher.decode_spec(&mut b_slice, SpecMode::Mtp).unwrap();
        let mut emitted_ids = Vec::new();
        while let Ok(ev) = brx.try_recv() {
            if let GenEvent::Token(id) = ev {
                emitted_ids.push(id);
            }
        }
        assert_eq!(emitted_ids, vec![15], "thinking circuit breaker must force </think> (15) and halt OBV block immediately");
        assert!(b_slice[0].state.thinking_budget_forced);
        assert!(!b_slice[0].state.in_think);
    }
}
