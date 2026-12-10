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
use crate::model::arch::{HaltMode, SpecMode};
use crate::model::wsp::{SharedWsp, WspState};
use crate::sampling::{
    BitmaskOutcome, DryConfig, MAX_GPU_TOPK, PenaltyEntry, SamplingParams, SamplingState, SpecialTokenIds, ToolCallMatcher,
    build_penalties, recommended_gpu_topk, sample_from_topk_candidates, sample_next_token,
};
use toktrie::SimpleVob;
use anyhow::{Result, anyhow, bail};
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, unbounded};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

/// Draft tokens per speculative step (MTP-3 / LoopMax k = 3).
pub const SPEC_DRAFT: usize = 3;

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

/// Everything the batcher needs from a model backend. Logits stay backend-resident between
/// `forward`/`mtp_*` and `process_logits`.
pub trait ModelRunner: PoolBackend {
    fn max_seqs(&self) -> usize;
    fn max_seq_len(&self) -> usize;
    /// Physical KV blocks the backend allocated (the pool hands out ids `0..kv_blocks`).
    fn kv_blocks(&self) -> usize;
    /// `(gpu, cpu)` radix checkpoint arena capacities.
    fn ckpt_capacity(&self) -> (usize, usize);
    fn vocab_size(&self) -> usize;
    fn eos_token_id(&self) -> u32;
    fn max_tokens_per_step(&self) -> usize;
    fn max_logit_rows(&self) -> usize;
    fn max_loops(&self) -> usize;
    fn default_loops(&self) -> usize;
    fn has_mtp(&self) -> bool;
    fn can_snapshot(&self) -> bool;
    fn cacheable_prefix(&self, _opts: &StepOptions) -> bool { true }
    fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut>;
    fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>>;
    fn process_logits_with_confidence(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<(RowResult, Option<ConfidenceStats>)>> {
        Ok(self.process_logits(src, reqs)?.into_iter().map(|r| (r, None)).collect())
    }
    fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()>;
    fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()>;
    /// Discard speculative MTP cache writes after drafting.
    fn finish_mtp_drafts(&mut self, _slot: usize) -> Result<()> { Ok(()) }
    fn snapshot(&mut self, slot: usize) -> Result<()>;
    fn restore(&mut self, slot: usize) -> Result<()>;
    /// Commit a fully accepted speculative verification.
    fn commit_spec(&mut self, _slot: usize) {}
    /// Whether short all-logits forwards with these options retain exact recurrent prefixes.
    fn can_restore_prefix(&self, _opts: &StepOptions) -> bool {
        false
    }
    /// Restore the recurrent state after `last` and `accepted_len` drafts from the latest
    /// verification, without changing its residual/logit rows.
    fn restore_prefix(&mut self, _slot: usize, _accepted_len: usize) -> Result<()> {
        bail!("speculative prefixes are not available")
    }
    fn apply_wsp(&mut self, state: &WspState) -> Result<()>;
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
    pub hit_max_tokens: bool,
    pub grammar_jump_tokens: usize,
    pub dry_penalized_steps: usize,
    pub spec_drafted: usize,
    pub spec_accepted: usize,
    pub pass_counts: [usize; 3],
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
        if self.spec_drafted == 0 { 1.0 } else { 1.0 + self.spec_accepted as f64 * SPEC_DRAFT as f64 / self.spec_drafted as f64 }
    }
}

#[derive(Debug)]
pub enum GenEvent {
    Token(u32),
    Done(Box<GenResult>),
    Error(String),
}

pub struct GenRequest {
    pub prompt_ids: Vec<u32>,
    pub starts_in_think: bool,
    pub num_loops: usize,
    pub halt_mode: HaltMode,
    pub tau_p1: f32,
    pub tau_p2: f32,
    pub loop_cd_omega: Option<f32>,
    pub spec_mode: SpecMode,
    pub max_new_tokens: usize,
    pub params: SamplingParams,
    pub tool_matcher: Option<ToolCallMatcher>,
    pub events: mpsc::UnboundedSender<GenEvent>,
    pub cancel: Arc<AtomicBool>,
}

enum WorkerMsg {
    Generate(Box<GenRequest>),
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
    cached_tokens: usize,
    prefill_cursor: usize,
    generated: Vec<u32>,
    last_tok: u32,
    penalties: Vec<PenaltyEntry>,
    drafts: Vec<u32>,
    spec_drafted: usize,
    spec_accepted: usize,
    pass_counts: [usize; 3],
    confidence: ConfidenceHistory,
    pending_confidence: Option<ConfidenceStats>,
    t_submit: Instant,
    t_first_tok: Option<Instant>,
    t_prefill_start: Option<Instant>,
    t_prefill_end: Option<Instant>,
}

impl ActiveReq {
    fn opts(&self) -> StepOptions {
        StepOptions { num_loops: self.num_loops, halt_mode: self.req.halt_mode, tau_p1: self.req.tau_p1, tau_p2: self.req.tau_p2, loop_cd_omega: self.req.loop_cd_omega }
    }
    fn group_key(&self) -> (StepOptions, SpecMode) {
        (self.opts(), self.spec)
    }
    fn record_passes(&mut self, counts: [usize; 3]) {
        for (e, c) in self.pass_counts.iter_mut().zip(counts) { *e += c; }
    }
}

/// Exact periodic-tail circuit breaker: stop runaway 3x verbatim loops.
pub fn hit_periodic_loop(g: &[u32]) -> bool {
    let n = g.len();
    if n < 48 || (n & 7) != 0 {
        return false;
    }
    let max_p = 192.min(n / 3);
    (16..=max_p).any(|p| g[n - p..] == g[n - 2 * p..n - p] && g[n - p..] == g[n - 3 * p..n - 2 * p])
}

/// Page-aligned shared prefix length cacheable in the radix tree (strictly `< min(a.len(), b.len())`).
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
}

impl<R: ModelRunner> Worker<R> {
    fn runner(&mut self) -> &mut R {
        &mut self.pool.backend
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
        let spec = match req.spec_mode {
            SpecMode::Mtp if can_spec && self.pool.backend.has_mtp() => SpecMode::Mtp,
            SpecMode::LoopMax if can_spec && num_loops > 1 => SpecMode::LoopMax,
            _ => SpecMode::Off,
        };
        let mut req = req;
        let matcher = req.tool_matcher.take();
        ActiveReq {
            state: SamplingState::new(req.starts_in_think, matcher),
            dry: DryConfig::from_params(&req.params, &self.specials),
            rng,
            slot: usize::MAX,
            num_loops,
            spec,
            cached_tokens: 0,
            prefill_cursor: 0,
            generated: Vec::with_capacity(req.max_new_tokens.min(8192)),
            last_tok: 0,
            penalties: Vec::new(),
            drafts: Vec::with_capacity(SPEC_DRAFT),
            spec_drafted: 0,
            spec_accepted: 0,
            pass_counts: [0; 3],
            confidence: ConfidenceHistory::default(),
            pending_confidence: None,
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
            if let Err(e) = self.pool.release_slot(a.slot, err.is_none()) {
                eprintln!("[zinfer] release_slot({}) failed: {e:#}", a.slot);
            }
            a.slot = usize::MAX;
        }
        if let Some(e) = err {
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
            hit_max_tokens: !stopped && n_gen >= a.req.max_new_tokens,
            grammar_jump_tokens: jumps,
            dry_penalized_steps: a.state.dry_penalized_steps,
            spec_drafted: a.spec_drafted,
            spec_accepted: a.spec_accepted,
            pass_counts: a.pass_counts,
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
        if a.t_first_tok.is_none() {
            a.t_first_tok = Some(Instant::now());
        }
        a.generated.push(tok);
        if let Some(stats) = a.pending_confidence.take() { a.confidence.push(stats); }
        a.last_tok = tok;
        self.total_tokens_generated += 1;
        let _ = a.req.events.send(GenEvent::Token(tok));
        !(self.stop_ids.contains(&tok) || a.generated.len() >= a.req.max_new_tokens || hit_periodic_loop(&a.generated))
    }

    // ------------------------------------------------------------------------------------
    // Sampling
    // ------------------------------------------------------------------------------------

    fn plan_row(&self, a: &mut ActiveReq) -> RowPlan {
        let p = &a.req.params;
        let v = self.pool.backend.vocab_size();
        if p.thinking_budget > 0
            && a.state.in_think
            && a.state.think_tokens >= p.thinking_budget
            && let Some(te) = self.specials.think_end.filter(|&t| (t as usize) < v)
        {
            a.state.thinking_budget_forced = true;
            return RowPlan::Done(te);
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
            a.state.dry_penalized_steps += usize::from(penalties.iter().any(|e| e.add != 0.0 && p.dry_multiplier > 0.0));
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
        let k = recommended_gpu_topk(p, &a.state);
        let fetch = if k <= 1 {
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
        self.row_plans.clear();
        for a in reqs.iter_mut() {
            let plan = self.plan_row(a);
            self.row_plans.push(plan);
        }
        let mut out = vec![0u32; reqs.len()];
        let mut row_reqs = Vec::new();
        for (i, plan) in self.row_plans.iter().enumerate() {
            match plan {
                RowPlan::Done(t) => {
                    out[i] = *t;
                    // Even forced tokens have a raw target distribution.
                    if src == LogitsSource::Main {
                        row_reqs.push(RowRequest { row: rows[i], penalties: &[], mask: None, fetch: Fetch::Argmax });
                    }
                }
                RowPlan::Device { mask, fetch } => {
                    row_reqs.push(RowRequest { row: rows[i], penalties: &reqs[i].penalties, mask: mask.as_ref().map(|v| v.as_slice()), fetch: *fetch });
                }
                RowPlan::Cpu => {}
            }
        }
        let results = if row_reqs.is_empty() { Vec::new() } else { self.pool.backend.process_logits_with_confidence(src, &row_reqs)? };
        drop(row_reqs);
        let dev_idx = self.row_plans.iter().enumerate().filter_map(|(i, p)| (matches!(p, RowPlan::Device { .. }) || (src == LogitsSource::Main && matches!(p, RowPlan::Done(_)))).then_some(i));
        for (i, (r, confidence)) in dev_idx.zip(results) {
            let a = &mut *reqs[i];
            a.pending_confidence = confidence;
            if matches!(self.row_plans[i], RowPlan::Done(_)) { continue; }
            out[i] = match r {
                RowResult::Token(t) => t,
                RowResult::Candidates(ids, vals) => sample_from_topk_candidates(&ids, &vals, &a.req.params, &mut a.state, &mut a.rng),
            };
        }
        for i in 0..self.row_plans.len() {
            if matches!(self.row_plans[i], RowPlan::Cpu) {
                out[i] = self.sample_cpu(src, reqs[i], rows[i])?;
            }
        }
        for (a, &t) in reqs.iter_mut().zip(&out) {
            a.state.advance(t, &self.specials);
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
        let history = &self.pool.slot(a.slot).tokens;
        Ok(sample_next_token(logits, &a.req.params, &mut a.state, history, &a.generated, &a.dry, &mut a.rng))
    }

    // ------------------------------------------------------------------------------------
    // Admission and prefill
    // ------------------------------------------------------------------------------------

    fn admit_pending(&mut self) {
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
            let num_loops = req.num_loops.clamp(1, self.pool.backend.max_loops());
            let wait_for_leader = self
                .prefilling
                .iter()
                .any(|l| l.num_loops == num_loops && max_cacheable_prefix(&l.req.prompt_ids, &req.prompt_ids) > l.prefill_cursor);
            if wait_for_leader {
                self.pending.push_back((req, t_submit));
                deferred += 1;
                continue;
            }
            if req.prompt_ids.is_empty() || req.prompt_ids.len() + 1 >= self.pool.max_seq_len {
                let a = self.new_active(req, t_submit);
                let msg = format!("prompt length {} must be in [1, {})", a.req.prompt_ids.len(), self.pool.max_seq_len - 1);
                self.finish(a, Some(msg));
                continue;
            }
            let mut a = self.new_active(req, t_submit);
            // A gated workspace chunk can have different coda states across
            // chunk boundaries or syndrome thresholds; don't reuse its radix cache.
            let uncacheable = !self.pool.backend.cacheable_prefix(&a.opts());
            match self.pool.acquire_slot(&a.req.prompt_ids, a.num_loops, uncacheable) {
                Ok(Some((slot, matched))) => {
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
            let total = a.req.prompt_ids.len();
            let mut end = total.min(a.prefill_cursor + (budget - used));
            let aligned = (total / BLOCK_SIZE) * BLOCK_SIZE;
            if a.prefill_cursor < aligned && aligned < end {
                end = aligned;
            }
            used += end - a.prefill_cursor;
            selected += 1;
            let pos0 = self.pool.slot(a.slot).seq_len;
            let extra = if a.spec == SpecMode::Mtp { 1 } else { 0 };
            match self.pool.ensure_blocks(a.slot, pos0 + (end - a.prefill_cursor) + extra) {
                Ok(true) => ready.push((a, end)),
                Ok(false) => self.finish(a, Some(format!("KV pool exhausted during prefill (pos0={pos0})"))),
                Err(e) => self.finish(a, Some(format!("{e:#}"))),
            }
        }
        if ready.is_empty() {
            return true;
        }
        let fwd = {
            let seqs: Vec<StepSeq<'_>> = ready
                .iter()
                .map(|(a, end)| StepSeq {
                    slot: a.slot,
                    tokens: &a.req.prompt_ids[a.prefill_cursor..*end],
                    start_pos: self.pool.slot(a.slot).seq_len,
                    prev: &a.req.prompt_ids[..a.prefill_cursor],
                    all_logits: false,
                })
                .collect();
            self.pool.backend.forward(&seqs, &opts)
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
            let chunk = &a.req.prompt_ids[a.prefill_cursor..end];
            {
                let s = self.pool.slot_mut(a.slot);
                s.seq_len += chunk.len();
                s.tokens.extend_from_slice(chunk);
            }
            let start_cursor = a.prefill_cursor;
            a.prefill_cursor = end;
            let total = a.req.prompt_ids.len();
            let aligned = (total / BLOCK_SIZE) * BLOCK_SIZE;
            if end.is_multiple_of(BLOCK_SIZE)
                && (end == aligned || end - self.pool.slot(a.slot).last_ckpt_tokens >= ckpt_interval_for(end))
                && let Err(e) = self.pool.checkpoint_slot(a.slot)
            {
                self.finish(a, Some(format!("{e:#}")));
                continue;
            }
            if a.spec == SpecMode::Mtp && end < total {
                // Keep the MTP KV cache in step with the prompt: row j pairs with prompt token j + 1.
                let r = self.mtp_extend_rows(&a, out.token_row0[bi], &a.req.prompt_ids[start_cursor + 1..end + 1], start_cursor + 1);
                if let Err(e) = r {
                    self.finish(a, Some(format!("{e:#}")));
                    continue;
                }
            }
            if end == total {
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
            if a.spec == SpecMode::Mtp {
                let mut next: Vec<u32> = a.req.prompt_ids[start_cursor + 1..].to_vec();
                next.push(tok);
                let start = start_cursor + 1;
                if let Err(e) =
                    self.mtp_extend_rows(&a, token_row0, &next, start).and_then(|_| self.mtp_drafts(&mut a, start + next.len() - 1))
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
        self.runner().mtp_extend(&seqs)
    }

    /// Greedy MTP drafts after an `mtp_extend` whose last next-token sits at `last_pos`:
    /// draft 1 from the extend's logits, then `SPEC_DRAFT - 1` autoregressive MTP steps.
    fn mtp_drafts(&mut self, a: &mut ActiveReq, last_pos: usize) -> Result<()> {
        a.drafts.clear();
        let argmax = |r: &mut R| -> Result<u32> {
            match r.process_logits(LogitsSource::Draft, &[RowRequest { row: 0, penalties: &[], mask: None, fetch: Fetch::Argmax }])?.pop() {
                Some(RowResult::Token(t)) => Ok(t),
                _ => bail!("MTP draft fetch failed"),
            }
        };
        let mut tok = argmax(self.runner())?;
        a.drafts.push(tok);
        for j in 1..SPEC_DRAFT {
            let pos = last_pos + j;
            if pos + 1 >= self.pool.max_seq_len || !self.pool.ensure_blocks(a.slot, pos + 2)? {
                break;
            }
            self.runner().mtp_step(&[a.slot], &[tok], &[pos])?;
            tok = argmax(self.runner())?;
            a.drafts.push(tok);
        }
        self.runner().finish_mtp_drafts(a.slot)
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
            } else {
                i += 1;
            }
        }
        while !work.is_empty() {
            let key = work[0].group_key();
            let spec = key.1;
            let per = if spec == SpecMode::Off { max_rows } else { (max_rows / (SPEC_DRAFT + 1)).max(1) };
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
                    SpecMode::LoopMax | SpecMode::Mtp => self.decode_spec(chunk, spec),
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
                            let s = self.pool.slot(a.slot);
                            if s.seq_len.is_multiple_of(64)
                                && let Err(e) = self.pool.checkpoint_slot(a.slot)
                            {
                                self.finish(a, Some(format!("{e:#}")));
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
        let opts = reqs[0].opts();
        let out = {
            let seqs: Vec<StepSeq<'_>> = reqs
                .iter()
                .map(|a| {
                    let s = &self.pool.slots[a.slot];
                    StepSeq { slot: a.slot, tokens: std::slice::from_ref(&a.last_tok), start_pos: s.seq_len, prev: &s.tokens, all_logits: false }
                })
                .collect();
            self.pool.backend.forward(&seqs, &opts)?
        };
        for (a, counts) in reqs.iter_mut().zip(out.pass_counts.iter().copied()) {
            a.record_passes(counts);
            let s = self.pool.slot_mut(a.slot);
            s.seq_len += 1;
            s.tokens.push(a.last_tok);
        }
        let mut refs: Vec<&mut ActiveReq> = reqs.iter_mut().collect();
        let sampled = self.sample_rows(LogitsSource::Main, &mut refs, &out.logit_row0)?;
        Ok(reqs.iter_mut().zip(sampled).map(|(a, t)| self.emit(a, t)).collect())
    }

    /// Speculative step (MTP drafts carried from the previous step, or LoopMax `R = 1` drafts made
    /// now), verified in one `R = num_loops` forward. Rejections restore the captured prefix
    /// directly, or rerun it when the backend cannot retain exact prefixes.
    fn decode_spec(&mut self, reqs: &mut [ActiveReq], spec: SpecMode) -> Result<Vec<bool>> {
        let opts = reqs[0].opts();
        for a in reqs.iter() {
            self.ensure_room(a, SPEC_DRAFT + 2)?;
        }
        let save_prefixes = self.runner().can_restore_prefix(&opts);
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
        if !save_prefixes {
            // CRAM and adaptive halting aggregate across a sequence. A
            // multi-row verification changes the target distribution even
            // when every draft is accepted.
            return self.decode_spec_serial(reqs, spec, &opts);
        }
        // Verify [last, d1..dk] for every sequence in one forward.
        let inputs: Vec<([u32; SPEC_DRAFT + 1], usize)> = reqs.iter().map(|a| {
            let mut tokens = [0; SPEC_DRAFT + 1];
            tokens[0] = a.last_tok;
            tokens[1..1 + a.drafts.len()].copy_from_slice(&a.drafts);
            (tokens, 1 + a.drafts.len())
        }).collect();
        let out = {
            let seqs: Vec<StepSeq<'_>> = reqs
                .iter()
                .zip(&inputs)
                .map(|(a, (t, len))| {
                    let s = &self.pool.slots[a.slot];
                    StepSeq { slot: a.slot, tokens: &t[..*len], start_pos: s.seq_len, prev: &s.tokens, all_logits: true }
                })
                .collect();
            self.pool.backend.forward(&seqs, &opts)?
        };
        for (a, counts) in reqs.iter_mut().zip(out.pass_counts.iter().copied()) { a.record_passes(counts); }
        // Continue with acceptance using the retained logits.
        // Sequential acceptance: sample the target at row i; accept draft i while it matches.
        let n = reqs.len();
        for a in reqs.iter() {
            let tok = a.last_tok;
            self.pool.slot_mut(a.slot).tokens.push(tok);
        }
        let mut emitted = vec![[0u32; SPEC_DRAFT + 1]; n];
        let mut emitted_len = vec![0usize; n];
        let mut open: Vec<bool> = vec![true; n];
        let mut alive = vec![true; n];
        for i in 0..=SPEC_DRAFT {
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
                self.sample_rows(LogitsSource::Main, &mut refs, &rows)?
            };
            for (&b, &tok) in idx.iter().zip(&sampled) {
                emitted[b][emitted_len[b]] = tok;
                emitted_len[b] += 1;
                alive[b] = self.emit(&mut reqs[b], tok);
                let accepted = alive[b] && i < reqs[b].drafts.len() && reqs[b].drafts[i] == tok;
                if !accepted {
                    open[b] = false;
                }
            }
        }
        // `tokens` gained the accepted drafts above; bring seq_len / tokens to [last, d1..da].
        for (b, a) in reqs.iter_mut().enumerate() {
            let acc = emitted_len[b] - 1;
            a.spec_drafted += 1;
            a.spec_accepted += acc;
            let s = self.pool.slot_mut(a.slot);
            let base = s.seq_len;
            s.tokens.truncate(base);
            s.tokens.extend_from_slice(&inputs[b].0[..acc + 1]);
            s.seq_len += acc + 1;
            if acc < a.drafts.len() {
                self.runner().restore_prefix(a.slot, acc)?;
            } else {
                self.runner().commit_spec(a.slot);
            }
            if spec == SpecMode::Mtp && alive[b] {
                let next = &emitted[b][..emitted_len[b]];
                self.mtp_extend_rows(a, out.token_row0[b], next, base + 1)?;
                self.mtp_drafts(a, base + next.len())?;
            }
        }
        Ok(alive)
    }

    /// Non-prefix-causal loop schedules must verify with ordinary one-token
    /// target forwards. Consume MTP residuals before the next target forward.
    fn decode_spec_serial(&mut self, reqs: &mut [ActiveReq], spec: SpecMode, opts: &StepOptions) -> Result<Vec<bool>> {
        let mut open = vec![true; reqs.len()];
        let mut alive = open.clone();
        for a in reqs.iter_mut() {
            a.spec_drafted += 1;
        }
        for i in 0..=SPEC_DRAFT {
            let idx: Vec<usize> = (0..reqs.len()).filter(|&b| open[b]).collect();
            if idx.is_empty() { break; }
            let out = {
                let seqs: Vec<_> = idx.iter().map(|&b| {
                    let a = &reqs[b];
                    let s = &self.pool.slots[a.slot];
                    StepSeq { slot: a.slot, tokens: std::slice::from_ref(&a.last_tok), start_pos: s.seq_len, prev: &s.tokens, all_logits: false }
                }).collect();
                self.pool.backend.forward(&seqs, opts)?
            };
            for (j, &b) in idx.iter().enumerate() {
                let a = &mut reqs[b];
                a.record_passes(out.pass_counts[j]);
                let s = self.pool.slot_mut(a.slot);
                s.tokens.push(a.last_tok);
                s.seq_len += 1;
            }
            let sampled = {
                let mut refs: Vec<_> = reqs.iter_mut().enumerate().filter(|(b, _)| open[*b]).map(|(_, a)| a).collect();
                self.sample_rows(LogitsSource::Main, &mut refs, &out.logit_row0)?
            };
            for (j, (&b, &tok)) in idx.iter().zip(&sampled).enumerate() {
                let a = &mut reqs[b];
                alive[b] = self.emit(a, tok);
                let accept = alive[b] && a.drafts.get(i) == Some(&tok);
                if accept { a.spec_accepted += 1; }
                open[b] = accept;
                if spec == SpecMode::Mtp && alive[b] {
                    let pos = self.pool.slot(a.slot).seq_len;
                    self.mtp_extend_rows(a, out.token_row0[j], &[tok], pos)?;
                    if !accept { self.mtp_drafts(a, pos)?; }
                }
            }
        }
        Ok(alive)
    }

    /// LoopMax drafting: `SPEC_DRAFT` greedy single-token forwards at `R = 1`.
    fn loopmax_drafts(&mut self, reqs: &mut [ActiveReq], halt_mode: HaltMode) -> Result<()> {
        let fast = StepOptions { num_loops: 1, halt_mode, ..reqs[0].opts() };
        let mut cur: Vec<u32> = reqs.iter().map(|a| a.last_tok).collect();
        for a in reqs.iter_mut() {
            a.drafts.clear();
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
                let row_reqs: Vec<RowRequest<'_>> =
                    out.logit_row0.iter().map(|&row| RowRequest { row, penalties: &[], mask: None, fetch: Fetch::Argmax }).collect();
                let res = self.pool.backend.process_logits(LogitsSource::Main, &row_reqs)?;
                for ((a, r), c) in reqs.iter_mut().zip(res).zip(cur.iter_mut()) {
                    let RowResult::Token(t) = r else { bail!("draft argmax returned candidates") };
                    self.pool.slot_mut(a.slot).tokens.push(*c);
                    a.drafts.push(t);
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
            "queued_reqs": self.pending.len(),
            "peak_batch_size": self.peak_batch_size,
            "total_steps": self.total_steps,
            "total_tokens_generated": self.total_tokens_generated,
            "total_grammar_jump_tokens": self.total_grammar_jump_tokens,
            "total_dry_penalized_steps": self.total_dry_penalized_steps,
            "spec_drafted_steps": self.total_spec_drafted,
            "spec_accepted_tokens": self.total_spec_accepted,
            "wsp_version": self.wsp_applied,
            "pool": self.pool.stats(),
            "engine": self.pool.backend.info(),
        })
    }

    fn handle_msg(&mut self, msg: WorkerMsg) -> bool {
        match msg {
            WorkerMsg::Generate(r) => self.pending.push_back((r, Instant::now())),
            WorkerMsg::Stats(tx) => {
                let _ = tx.send(self.stats());
            }
            WorkerMsg::Stop => return false,
        }
        true
    }

    fn run(mut self, rx: Receiver<WorkerMsg>) {
        loop {
            if self.active.is_empty() && self.prefilling.is_empty() && self.pending.is_empty() {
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
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<Value>>();
        let thread = std::thread::Builder::new().name("zinfer-gpu-worker".into()).spawn(move || {
            let built = make_runner().map(|runner| {
                let (max_seqs, max_seq_len, blocks) = (runner.max_seqs(), runner.max_seq_len(), runner.kv_blocks());
                let (gpu_ckpts, cpu_ckpts) = runner.ckpt_capacity();
                let pool = PagedSwarmPool::new(runner, max_seqs, blocks * BLOCK_SIZE, max_seq_len, gpu_ckpts, cpu_ckpts);
                Worker {
                    pool,
                    tokenizer,
                    specials,
                    stop_ids,
                    cfg,
                    wsp,
                    wsp_applied: 0,
                    pending: VecDeque::new(),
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
                }
            });
            match built {
                Ok(mut w) => {
                    w.sync_wsp();
                    let _ = ready_tx.send(Ok(w.pool.backend.info()));
                    w.run(rx);
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                }
            }
        })?;
        let info = ready_rx.recv().map_err(|_| anyhow!("GPU worker exited during load"))??;
        Ok(Self { tx, thread: Some(thread), info })
    }

    pub fn submit(&self, req: GenRequest) -> Result<()> {
        self.tx.send(WorkerMsg::Generate(Box::new(req))).map_err(|_| anyhow!("GPU worker stopped"))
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
}
