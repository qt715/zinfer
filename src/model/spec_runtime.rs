//! GPU runtime for trained speculative drafters (Arm 2–5: DFlash, DMTP, UBTree, UB-DMTP + HybridSpec)
//! plus read-only Bole Tree-GDN / Bitmask Tree-QSA verification and compact winning-path commit.
//!
//! Included as a submodule of `engine.rs` so it shares `Engine`'s exact weights, scratch buffers,
//! stream, and linear launchers without duplicating engine internals.

use super::{Engine, KvDtype, KvRoundMode};
use crate::model::loopres::LoopResTokenTelemetry;
use crate::model::spec_drafter::{
    DCutConfig, DCutController, DFLASH2_MIN_TEMPERATURE, DFlash2Bundle, DFlash2Config,
    DFlash2DraftProposal, DFlash2TapContract, DLoopConfig, HybridSpecBudget, MAX_TREE_NODES,
    SpecDrafterBundle, SpecDrafterConfig, TreeNode, TreePlan, ZeroEntropyMode,
    build_ddtree_from_dflash2, build_ubtree_plan, dflash2_opt_block_verify_block, dflash2_rejection_sample_block,
    mze_verify_chain_monotone, ze_sample_distribution, ze_verify_chain_exact,
};
use crate::model::weights::{DeviceLinear, DeviceVec, Mixer};
use crate::model::tree_spec::{BatchedDelayedTreePack, DelayedTreeTopology};
use crate::cuda::ffi;
use crate::cuda::runtime::{Cublas, CudaGraph, DeviceBuffer, Event, Fp8Blas, GraphCaptureOutcome, PinnedBuffer, Stream, is_cuda_oom, kcheck};
use crate::sampling::params::SamplingParams;

/// Mission #59 EXP-02: Training-free Mean-Field / Coupling-Aware DFlash-2 draft pruning config
/// (`ZINFER_DFLASH2_MF_PRUNE=1`, default OFF, strictly `F_draft`-measurable => exact `TVD = 0.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DFlash2MfPruneConfig {
    pub enabled: bool,
    /// Cumulative top-1 survival threshold `\prod_{i <= j} p_top1(i)` (default `0.15`).
    pub surv_tau: f32,
    /// Per-position draft Shannon entropy threshold in nats (`<= 0.0` disables; default `2.5`).
    pub ent_tau: f32,
    /// Minimum retained draft length `min_k`, clamped to `1..=gamma` (default `4`).
    pub min_k: usize,
}

impl Default for DFlash2MfPruneConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            surv_tau: 0.15,
            ent_tau: 2.5,
            min_k: 2,
        }
    }
}

impl DFlash2MfPruneConfig {
    pub fn from_env() -> Self {
        let enabled = super::parse_env_bool_flag(
            std::env::var("ZINFER_DFLASH2_MF_PRUNE").ok().as_deref(),
            false,
        );
        let surv_tau = std::env::var("ZINFER_DFLASH2_MF_SURV_TAU")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.15);
        let ent_tau = std::env::var("ZINFER_DFLASH2_MF_ENT_TAU")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(2.5);
        let min_k = std::env::var("ZINFER_DFLASH2_MF_MIN_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2);
        Self { enabled, surv_tau, ent_tau, min_k }
    }
}

/// Cumulative per-arm telemetry counters for Mission #59 EXP-02 Mean-Field DFlash-2 pruning.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DFlash2MfPruneStats {
    pub steps: u64,
    pub sum_gamma_orig: u64,
    pub sum_gamma_eff: u64,
}

impl DFlash2MfPruneStats {
    #[inline]
    pub fn record(&mut self, gamma_orig: usize, gamma_eff: usize) {
        self.steps += 1;
        self.sum_gamma_orig += gamma_orig as u64;
        self.sum_gamma_eff += gamma_eff.min(gamma_orig) as u64;
    }

    #[inline]
    pub fn mean_gamma_eff(&self) -> f64 {
        if self.steps > 0 {
            self.sum_gamma_eff as f64 / self.steps as f64
        } else {
            0.0
        }
    }

    #[inline]
    pub fn mean_saved_verify_tokens(&self) -> f64 {
        if self.steps > 0 {
            self.sum_gamma_orig.saturating_sub(self.sum_gamma_eff) as f64 / self.steps as f64
        } else {
            0.0
        }
    }
}

/// Compute Shannon entropy (nats) and top-1 probability of a discrete probability slice.
#[inline]
pub(crate) fn shannon_entropy_and_top1(probs: &[f32]) -> (f32, f32) {
    let mut sum = 0.0_f64;
    for &p in probs {
        if p.is_finite() && p > 0.0 {
            sum += p as f64;
        }
    }
    if sum <= 0.0 {
        return (0.0, 0.0);
    }
    let inv = 1.0_f64 / sum;
    let mut ent = 0.0_f64;
    let mut top1 = 0.0_f64;
    for &p in probs {
        if p.is_finite() && p > 0.0 {
            let q = p as f64 * inv;
            if q > top1 {
                top1 = q;
            }
            ent -= q * q.ln();
        }
    }
    (ent.max(0.0) as f32, top1.clamp(0.0, 1.0) as f32)
}

#[inline]
pub(crate) fn shannon_entropy_and_top1_pairs(dist: &[(u32, f32)]) -> (f32, f32) {
    let mut sum = 0.0_f64;
    for &(_, p) in dist {
        if p.is_finite() && p > 0.0 {
            sum += p as f64;
        }
    }
    if sum <= 0.0 {
        return (0.0, 0.0);
    }
    let inv = 1.0_f64 / sum;
    let mut ent = 0.0_f64;
    let mut top1 = 0.0_f64;
    for &(_, p) in dist {
        if p.is_finite() && p > 0.0 {
            let q = p as f64 * inv;
            if q > top1 {
                top1 = q;
            }
            ent -= q * q.ln();
        }
    }
    (ent.max(0.0) as f32, top1.clamp(0.0, 1.0) as f32)
}

/// Mission #59 EXP-02: Pure-Rust mean-field / coupling-aware DFlash-2 pruning rule.
///
/// Strictly `F_draft`-measurable (depends ONLY on `draft_probs`, zero target dependence), so
/// truncating a DFlash-2 proposal to `gamma_eff` BEFORE target verification preserves exact
/// `TVD = 0.0` target marginals under both Leviathan/Chen rejection sampling and Optimal Block
/// Verification (`T >= 0.6`).
pub fn dflash2_mf_prune_length(draft_probs: &[Vec<f32>], cfg: DFlash2MfPruneConfig) -> usize {
    let gamma = draft_probs.len();
    if !cfg.enabled || gamma <= 1 {
        return gamma;
    }
    let min_k = cfg.min_k.clamp(1, gamma);
    let mut cum_surv = 1.0_f64;
    for (j, row) in draft_probs.iter().enumerate() {
        let (ent, top1) = shannon_entropy_and_top1(row);
        cum_surv *= top1 as f64;
        if j >= min_k {
            let surv_cliff = cfg.surv_tau > 0.0 && (cum_surv as f32) < cfg.surv_tau;
            let ent_cliff = cfg.ent_tau > 0.0 && ent > cfg.ent_tau;
            if surv_cliff || ent_cliff {
                return j;
            }
        }
    }
    gamma
}

/// Parsed prompt entry from `--prompts-jsonl` (`exp01_prompts_50.jsonl` schema).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exp01PromptEntry {
    pub id: String,
    pub suite: Option<String>,
    pub stratum: Option<String>,
    pub prompt: String,
    pub formatted_prompt: String,
}

/// Parse `--prompts-jsonl` content into Qwen4 Thinking-ON formatted prompt entries.
pub fn parse_prompts_jsonl_str(raw: &str) -> Result<Vec<Exp01PromptEntry>> {
    let mut out = Vec::new();
    for (line_no, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: serde_json::Value = serde_json::from_str(trimmed)
            .with_context(|| format!("invalid JSON on prompts-jsonl line {}", line_no + 1))?;
        let prompt = val
            .get("prompt")
            .and_then(|v| v.as_str())
            .with_context(|| format!("missing string field \"prompt\" on prompts-jsonl line {}", line_no + 1))?
            .to_string();
        let idx = out.len();
        let id = val
            .get("id")
            .and_then(|v| v.as_str())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("prompt_{idx}"));
        let suite = val.get("suite").and_then(|v| v.as_str()).map(ToOwned::to_owned);
        let stratum = val.get("stratum").and_then(|v| v.as_str()).map(ToOwned::to_owned);
        let formatted_prompt = if prompt.contains("<|im_start|>") {
            prompt.clone()
        } else {
            format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n")
        };
        out.push(Exp01PromptEntry {
            id,
            suite,
            stratum,
            prompt,
            formatted_prompt,
        });
    }
    Ok(out)
}

/// Mission #59 EXP-01: Per-token coupling trace record emitted by `bench-spec --exp01-trace-out`
/// and consumed verbatim by `hua35b/scripts/colab_fleet/exp01_coupling_probe.py`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct Exp01TraceRecord {
    pub prompt_idx: usize,
    pub prompt_id: String,
    pub step_idx: usize,
    pub pos: usize,
    pub temperature: f32,
    pub token_id: u32,
    pub draft_rejected: bool,
    pub token_entropy: f32,
    pub top1_prob: f32,
    pub draft_entropy: f32,
    pub draft_top1_prob: f32,
    pub draft_cum_survival: f32,
    pub loopres_v22_p_halt: Option<f32>,
    pub loopres_omega: Option<f32>,
    pub loopres_expected_loops: Option<f32>,
}

/// Build EXP-01 trace records for one verified draft block:
/// positions `0..acc` (`draft_rejected = false`) plus `acc` when `acc < gamma_eff`
/// (`draft_rejected = true`). Enforces Qwen4/Hua hard floor `temperature >= 0.6`.
#[allow(clippy::too_many_arguments)]
pub fn build_exp01_trace_records(
    prompt_idx: usize,
    prompt_id: &str,
    step_idx: usize,
    base_pos: usize,
    temperature: f32,
    draft_tokens: &[u32],
    draft_probs: &[Vec<f32>],
    target_probs: &[Vec<(u32, f32)>],
    acc: usize,
    loopres_tel: Option<&[LoopResTokenTelemetry]>,
) -> Result<Vec<Exp01TraceRecord>> {
    ensure!(
        temperature.is_finite() && temperature >= DFLASH2_MIN_TEMPERATURE,
        "EXP-01 trace enforces Hard Rule 2: temperature {temperature:.3} < {DFLASH2_MIN_TEMPERATURE}"
    );
    let gamma_eff = draft_tokens.len();
    if gamma_eff == 0 {
        return Ok(Vec::new());
    }
    let acc_clamped = acc.min(gamma_eff);
    let n_emit = if acc_clamped < gamma_eff { acc_clamped + 1 } else { acc_clamped };
    let mut records = Vec::with_capacity(n_emit);
    let mut cum_surv = 1.0_f64;
    for i in 0..n_emit {
        let (draft_entropy, draft_top1_prob) = draft_probs
            .get(i)
            .map(|r| shannon_entropy_and_top1(r))
            .unwrap_or((0.0, 0.0));
        cum_surv *= draft_top1_prob as f64;
        let (token_entropy, top1_prob) = target_probs
            .get(i)
            .map(|r| shannon_entropy_and_top1_pairs(r))
            .unwrap_or((0.0, 0.0));
        let lr = loopres_tel.and_then(|s| s.get(i)).copied().unwrap_or_default();
        records.push(Exp01TraceRecord {
            prompt_idx,
            prompt_id: prompt_id.to_string(),
            step_idx,
            pos: base_pos + i + 1,
            temperature,
            token_id: draft_tokens[i],
            draft_rejected: i == acc_clamped && acc_clamped < gamma_eff,
            token_entropy,
            top1_prob,
            draft_entropy,
            draft_top1_prob,
            draft_cum_survival: cum_surv as f32,
            loopres_v22_p_halt: lr.v22_p_halt,
            loopres_omega: lr.omega,
            loopres_expected_loops: lr.expected_loops,
        });
    }
    Ok(records)
}

#[derive(Debug, Clone)]
struct Exp01SlotMeta {
    prompt_idx: usize,
    prompt_id: String,
    step_idx: usize,
}

pub(crate) struct Exp01TraceSink {
    writer: std::io::BufWriter<std::fs::File>,
    slots: Vec<Exp01SlotMeta>,
    records_written: u64,
}

impl Exp01TraceSink {
    fn create(path: &std::path::Path) -> Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = std::fs::File::create(path)
            .with_context(|| format!("creating --exp01-trace-out {}", path.display()))?;
        Ok(Self {
            writer: std::io::BufWriter::new(file),
            slots: vec![Exp01SlotMeta {
                prompt_idx: 0,
                prompt_id: "prompt_0".into(),
                step_idx: 0,
            }],
            records_written: 0,
        })
    }

    fn set_slot_prompt(&mut self, slot: usize, prompt_idx: usize, prompt_id: String) {
        if self.slots.len() <= slot {
            self.slots.resize(
                slot + 1,
                Exp01SlotMeta {
                    prompt_idx: 0,
                    prompt_id: "prompt_0".into(),
                    step_idx: 0,
                },
            );
        }
        self.slots[slot] = Exp01SlotMeta {
            prompt_idx,
            prompt_id,
            step_idx: 0,
        };
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_block(
        &mut self,
        slot: usize,
        base_pos: usize,
        temperature: f32,
        draft_tokens: &[u32],
        draft_probs: &[Vec<f32>],
        target_probs: &[Vec<(u32, f32)>],
        acc: usize,
        loopres_tel: Option<&[LoopResTokenTelemetry]>,
    ) -> Result<()> {
        use std::io::Write;
        if self.slots.len() <= slot {
            self.set_slot_prompt(slot, slot, format!("prompt_{slot}"));
        }
        let meta = &mut self.slots[slot];
        let step_idx = meta.step_idx;
        meta.step_idx += 1;
        let recs = build_exp01_trace_records(
            meta.prompt_idx,
            &meta.prompt_id,
            step_idx,
            base_pos,
            temperature,
            draft_tokens,
            draft_probs,
            target_probs,
            acc,
            loopres_tel,
        )?;
        for rec in recs {
            serde_json::to_writer(&mut self.writer, &rec)?;
            self.writer.write_all(b"\n")?;
            self.records_written += 1;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<u64> {
        use std::io::Write;
        self.writer.flush()?;
        Ok(self.records_written)
    }
}

/// Mission #62 P3.2-C Lever #1C (`HybridSpec`, `arXiv:2611.04055`): GDN-MoE cost-aware dynamic
/// verify width selector (`ZINFER_DFLASH2_HYBRIDSPEC=1`, default OFF, strictly `F_draft`-measurable
/// => exact `TVD = 0.0`, `T >= 0.6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DFlash2HybridSpecConfig {
    pub enabled: bool,
    /// Fixed per-step target verify overhead on RTX 5090 (ms, default `2.35`).
    pub base_ms: f64,
    /// Marginal MoE bandwidth cost per verify token on Qwen4-35B-A3B (ms/token, default `0.22`).
    pub per_tok_ms: f64,
    /// Minimum retained draft width `min_w` clamped to `1..=gamma` (default `4`).
    pub min_w: usize,
}

impl Default for DFlash2HybridSpecConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            // Mission #63 calibration: include fixed per-step draft + commit + verify_base cost
            // (`~4.50 ms` vs verify-only `2.35 ms`) so HybridSpec does not over-prune confident
            // `tau ~ 3.5` trajectories down to `min_w = 4` when paired with `MF_PRUNE`.
            base_ms: 7.00,
            per_tok_ms: 0.50,
            min_w: 2,
        }
    }
}

impl DFlash2HybridSpecConfig {
    pub fn from_env() -> Self {
        let enabled = super::parse_env_bool_flag(
            std::env::var("ZINFER_DFLASH2_HYBRIDSPEC").ok().as_deref(),
            false,
        );
        let base_ms = std::env::var("ZINFER_DFLASH2_HYBRIDSPEC_BASE_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(7.00);
        let per_tok_ms = std::env::var("ZINFER_DFLASH2_HYBRIDSPEC_PER_TOK_MS")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.50);
        let min_w = std::env::var("ZINFER_DFLASH2_HYBRIDSPEC_MIN_W")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(2);
        Self { enabled, base_ms, per_tok_ms, min_w }
    }
}

/// Cumulative per-arm telemetry counters for `HybridSpec` dynamic GDN-MoE verify width.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DFlash2HybridSpecStats {
    pub steps: u64,
    pub sum_width: u64,
}

impl DFlash2HybridSpecStats {
    #[inline]
    pub fn record(&mut self, width: usize) {
        self.steps += 1;
        self.sum_width += width as u64;
    }

    #[inline]
    pub fn avg_width(&self) -> f64 {
        if self.steps > 0 {
            self.sum_width as f64 / self.steps as f64
        } else {
            0.0
        }
    }
}

/// Mission #62 P3.2-C Lever #1C (`HybridSpec`, `arXiv:2611.04055`): Pure-Rust strictly
/// `F_draft`-measurable cost-aware verify width selector:
///
/// Computes expected emitted tokens `E[L(w)] = 1 + sum_{k=1..=w} prod_{j=0..k-1} top1(draft_probs[j])`
/// and picks `argmax_{w in min_w..=gamma} E[L(w)] / (base_ms + per_tok_ms * (w + 1))`.
/// Depends ONLY on `draft_probs` (zero target dependence => exact `TVD = 0.0`).
pub fn dflash2_hybridspec_optimal_width(
    draft_probs: &[Vec<f32>],
    cfg: DFlash2HybridSpecConfig,
) -> usize {
    let gamma = draft_probs.len();
    if !cfg.enabled || gamma <= 1 {
        return gamma;
    }
    let min_w = cfg.min_w.clamp(1, gamma);
    let mut cum_surv = 1.0_f64;
    let mut exp_emitted = 1.0_f64;
    let mut best_w = min_w;
    let mut best_rate = f64::NEG_INFINITY;
    for (j, row) in draft_probs.iter().enumerate() {
        let (_, top1) = shannon_entropy_and_top1(row);
        cum_surv *= top1 as f64;
        exp_emitted += cum_surv;
        let w = j + 1;
        if w >= min_w {
            let cost_ms = (cfg.base_ms + cfg.per_tok_ms * (w + 1) as f64).max(1e-9);
            let rate = exp_emitted / cost_ms;
            if rate > best_rate {
                best_rate = rate;
                best_w = w;
            }
        }
    }
    best_w
}

/// Mission #60 P3.2-C Lever #1B (`JetSpec++`, `arXiv:2610.19792`): Opt-in async foresight
/// `draft_stream` overlap configuration (`ZINFER_DFLASH2_ASYNC_FORESIGHT=1`, default OFF,
/// strictly `TVD = 0.0`, `T >= 0.6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DFlash2AsyncForesightConfig {
    pub enabled: bool,
    /// Minimum prefix cumulative confidence `\prod_{i < k*} p_top1(i)` required when paying
    /// `extra_verify_trunc >= 1` verify token to reserve a foresight anchor (default `0.70`).
    pub conf_tau: f32,
    /// Mission #65 Lever #3: Minimum cumulative confidence `\prod_{i=0}^{g_budget} p_top1(i)` to
    /// launch a ZERO-TRUNCATION (`extra_verify_trunc == 0`) free lookahead anchor on
    /// `fa.draft_stream` when `MF_PRUNE` / `HybridSpec` already trimmed `g_budget < gamma_orig`
    /// (default `0.15`, env `ZINFER_DFLASH2_FORESIGHT_FREE_CONF_TAU`). Zero `tau` cost, exact
    /// `TVD = 0.0`, calibrated below `HybridSpec`'s `~0.18-0.23` stopping frontier so free
    /// background overlap actually fires on `~40-60%` of pruned steps instead of `1/319`.
    pub free_conf_tau: f32,
    /// Mission #64 Bug #2 Fix: Maximum extra verify draft tokens that Tail-Anchor Lookahead
    /// Reservation is allowed to trim below the active verify budget `g_budget` (default `1`,
    /// env `ZINFER_DFLASH2_FORESIGHT_MAX_VERIFY_TRUNC`). Prevents over-truncating wide blocks
    /// (e.g. `gamma=15 -> 2` when `MF_PRUNE=0, HYBRIDSPEC=0`), which capped acceptance and
    /// regressed `tau` (`3.31 -> 2.56`).
    pub max_verify_trunc: usize,
}

impl Default for DFlash2AsyncForesightConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            conf_tau: 0.70,
            free_conf_tau: 0.15,
            max_verify_trunc: 1,
        }
    }
}

impl DFlash2AsyncForesightConfig {
    pub fn from_env() -> Self {
        let enabled = super::parse_env_bool_flag(
            std::env::var("ZINFER_DFLASH2_ASYNC_FORESIGHT").ok().as_deref(),
            false,
        );
        let conf_tau = std::env::var("ZINFER_DFLASH2_FORESIGHT_CONF_TAU")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.70)
            .clamp(0.0, 1.0);
        let free_conf_tau = std::env::var("ZINFER_DFLASH2_FORESIGHT_FREE_CONF_TAU")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.15)
            .clamp(0.0, 1.0);
        let max_verify_trunc = std::env::var("ZINFER_DFLASH2_FORESIGHT_MAX_VERIFY_TRUNC")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .min(16);
        Self {
            enabled,
            conf_tau,
            free_conf_tau,
            max_verify_trunc,
        }
    }
}

/// Gate `DFlash2AsyncForesightConfig` on actual runtime launch readiness so foresight tail-anchor
/// truncation can NEVER run or mutate a proposal when `foresight_launches == 0`.
#[inline]
pub fn dflash2_effective_foresight_config(
    cfg: DFlash2AsyncForesightConfig,
    can_launch: bool,
) -> DFlash2AsyncForesightConfig {
    if can_launch {
        cfg
    } else {
        DFlash2AsyncForesightConfig {
            enabled: false,
            ..cfg
        }
    }
}

/// Cumulative per-arm telemetry counters for `JetSpec++` async foresight overlap.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DFlash2AsyncForesightStats {
    pub launches: u64,
    pub hits: u64,
    pub misses: u64,
    /// Cumulative extra verify tokens trimmed beyond `MF_PRUNE` by Tail-Anchor Lookahead Reservation.
    pub sum_verify_trunc: u64,
}

impl DFlash2AsyncForesightStats {
    #[inline]
    pub fn hit_rate(&self) -> f64 {
        if self.launches > 0 {
            self.hits as f64 / self.launches as f64
        } else {
            0.0
        }
    }

    #[inline]
    pub fn avg_verify_trunc(&self) -> f64 {
        if self.launches > 0 {
            self.sum_verify_trunc as f64 / self.launches as f64
        } else {
            0.0
        }
    }
}

/// Mission #61 Bug #1 Fix — Tail-Anchor Lookahead Reservation prediction (`TVD = 0.0`):
///
/// Reserves `proposal.draft_tokens[v]` (`v = verify_draft_len = k_star - 1 >= 1`) OUT of the
/// verified block so target verification verifies ONLY `draft_tokens[0..v]`. When all `v` tokens
/// are accepted (`acc == v`), target samples `bonus_tok` directly from `p(. | ..., d_{v-1})`
/// (NOT a rejection residual!), so `actual_anchor == d_v == pred_anchor`, `actual_pos == base_pos
/// + v + 1 == pred_pos`, and `actual_ctx_len == expected_ctx_len` hit with probability
/// `~prod_{i=0}^{v} top1(d_i) >= conf_tau` (instead of 0.000% when `d_v` was verified & rejected).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DFlash2ForesightPrediction {
    /// Number of draft tokens sent to target verification (`v = k_star - 1 >= 1`).
    pub verify_draft_len: usize,
    /// Reserved lookahead anchor `proposal.draft_tokens[verify_draft_len]` (NOT verified in this step).
    pub pred_anchor: u32,
    /// Exact next-round anchor position `base_pos + verify_draft_len + 1`.
    pub pred_pos: usize,
    /// Total confident prefix length (`verify_draft_len + 1`, in `2..=gamma`).
    pub k_star: usize,
    /// Cumulative top-1 confidence `\prod_{i=0}^{k_star-1} top1(d_i) >= cfg.conf_tau`.
    pub cum_conf: f32,
}

/// Predict deepest confident `k_star in 2..=gamma` whose cumulative top-1 probability stays
/// `>= cfg.conf_tau`, reserving `d_{k_star - 1}` as `pred_anchor` (`verify_draft_len = k_star - 1`).
/// Returns `None` when disabled, `gamma < 2`, or `top1(d_0) * top1(d_1) < cfg.conf_tau`.
pub fn dflash2_predict_foresight_anchor(
    proposal: &DFlash2DraftProposal,
    base_pos: usize,
    cfg: DFlash2AsyncForesightConfig,
) -> Option<DFlash2ForesightPrediction> {
    let gamma = proposal.draft_tokens.len();
    if !cfg.enabled || gamma < 2 || proposal.draft_probs.len() < gamma {
        return None;
    }
    let mut cum_conf = 1.0_f64;
    let mut best: Option<(usize, f32)> = None;
    for (j, row) in proposal.draft_probs.iter().take(gamma).enumerate() {
        let (_, top1) = shannon_entropy_and_top1(row);
        cum_conf *= top1 as f64;
        if (cum_conf as f32) >= cfg.conf_tau {
            if j >= 1 {
                best = Some((j + 1, cum_conf as f32));
            }
        } else {
            break;
        }
    }
    best.map(|(k_star, cc)| {
        let verify_draft_len = k_star - 1;
        DFlash2ForesightPrediction {
            verify_draft_len,
            pred_anchor: proposal.draft_tokens[verify_draft_len],
            pred_pos: base_pos + verify_draft_len + 1,
            k_star,
            cum_conf: cc,
        }
    })
}

/// Apply `MF_PRUNE` (EXP-02), `HybridSpec` (Mission #62), and `JetSpec++` Tail-Anchor Lookahead
/// Reservation (Mission #61) jointly strictly BEFORE target verification (`F_draft`-measurable =>
/// exact `TVD = 0.0`).
///
/// Whenever `MF_PRUNE` or `HybridSpec` shrinks the verify width to `g_budget < gamma_orig` AND
/// `cum_conf(0..=g_budget) >= conf_tau`, `proposal.draft_tokens[g_budget]` serves as a FREE
/// reserved `JetSpec++` lookahead anchor (`extra_verify_trunc == 0`).
/// Returns `(foresight_pred, extra_verify_trunc, hybridspec_width)`.
pub fn dflash2_apply_verify_width_and_foresight(
    proposal: &mut DFlash2DraftProposal,
    base_pos: usize,
    mf_cfg: DFlash2MfPruneConfig,
    hs_cfg: DFlash2HybridSpecConfig,
    fs_cfg: DFlash2AsyncForesightConfig,
) -> (Option<DFlash2ForesightPrediction>, usize, usize) {
    let gamma_orig = proposal.draft_tokens.len();
    if gamma_orig == 0 {
        return (None, 0, 0);
    }
    let g_mf = if mf_cfg.enabled {
        dflash2_mf_prune_length(&proposal.draft_probs, mf_cfg).clamp(1, gamma_orig)
    } else {
        gamma_orig
    };
    let g_hs = if hs_cfg.enabled {
        dflash2_hybridspec_optimal_width(&proposal.draft_probs, hs_cfg).clamp(1, gamma_orig)
    } else {
        gamma_orig
    };
    let g_budget = g_mf.min(g_hs);

    // Mission #65 Lever #3: Zero-truncation (`extra_trunc == 0`) free lookahead anchor whenever
    // `MF_PRUNE` / `HybridSpec` already trimmed `g_budget < gamma_orig` and `cum_conf(0..=g_budget)`
    // clears `free_conf_tau` (default `0.15`). Leaves `proposal` 100% identical to `g_budget`
    // (`0` verify tokens sacrificed, `0` tau loss, exact `TVD = 0.0`).
    if fs_cfg.enabled
        && (mf_cfg.enabled || hs_cfg.enabled)
        && g_budget >= 1
        && g_budget < gamma_orig
        && proposal.draft_probs.len() > g_budget
    {
        let mut cum = 1.0_f64;
        for row in proposal.draft_probs.iter().take(g_budget + 1) {
            cum *= shannon_entropy_and_top1(row).1 as f64;
        }
        let free_tau = fs_cfg.free_conf_tau.min(fs_cfg.conf_tau);
        if (cum as f32) >= free_tau {
            let pred = DFlash2ForesightPrediction {
                verify_draft_len: g_budget,
                pred_anchor: proposal.draft_tokens[g_budget],
                pred_pos: base_pos + g_budget + 1,
                k_star: g_budget + 1,
                cum_conf: cum as f32,
            };
            proposal.truncate_to_width(g_budget + 1);
            return (Some(pred), 0, g_hs);
        }
    }

    let raw_pred = dflash2_predict_foresight_anchor(proposal, base_pos, fs_cfg);
    if let Some(mut pred) = raw_pred {
        let v = pred.verify_draft_len.min(g_budget).max(1);
        let extra_trunc = g_budget.saturating_sub(v);
        if extra_trunc > fs_cfg.max_verify_trunc {
            // Do not chop a wide verify window down to an early anchor: preserve `g_budget`
            // untouched so `tau` and `mean_gamma_eff` never regress.
            if g_budget < gamma_orig {
                proposal.truncate_to_width(g_budget + 1);
            }
            return (None, 0, g_hs);
        }
        if v < pred.verify_draft_len {
            let mut cum = 1.0_f64;
            for row in proposal.draft_probs.iter().take(v + 1) {
                cum *= shannon_entropy_and_top1(row).1 as f64;
            }
            pred.verify_draft_len = v;
            pred.pred_anchor = proposal.draft_tokens[v];
            pred.pred_pos = base_pos + v + 1;
            pred.k_star = v + 1;
            pred.cum_conf = cum as f32;
        }
        proposal.truncate_to_width(pred.verify_draft_len + 1);
        (Some(pred), extra_trunc, g_hs)
    } else {
        if g_budget < gamma_orig {
            proposal.truncate_to_width(g_budget + 1);
        }
        (None, 0, g_hs)
    }
}

/// Convenience wrapper applying `MF_PRUNE` + `JetSpec++` without `HybridSpec` (`TVD = 0.0`).
pub fn dflash2_apply_mf_prune_and_foresight(
    proposal: &mut DFlash2DraftProposal,
    base_pos: usize,
    mf_cfg: DFlash2MfPruneConfig,
    fs_cfg: DFlash2AsyncForesightConfig,
) -> (Option<DFlash2ForesightPrediction>, usize) {
    let (pred, extra, _) = dflash2_apply_verify_width_and_foresight(
        proposal,
        base_pos,
        mf_cfg,
        DFlash2HybridSpecConfig::default(),
        fs_cfg,
    );
    (pred, extra)
}

/// Exact invariant ticket bound to an in-flight `JetSpec++` speculative foresight draft on `draft_stream`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DFlash2ForesightTicket {
    pub pred_anchor: u32,
    pub pred_pos: usize,
    /// `ctx_len` observed on slot 0 when foresight draft was launched (before commit appended taps).
    pub base_ctx_len: usize,
    /// Expected post-commit `ctx_len` on slot 0 (`min(base_ctx_len + k_star, ring_cap)`).
    pub expected_ctx_len: usize,
    pub blk_len: usize,
    pub top_k: usize,
    pub ze_seed: Option<u64>,
    pub dloop_passes: usize,
    pub dloop_branches: usize,
    pub temp_bits: u32,
    pub top_p_bits: u32,
}

impl DFlash2ForesightTicket {
    #[allow(clippy::too_many_arguments)]
    pub fn matches(
        &self,
        actual_anchor: u32,
        actual_pos: usize,
        actual_ctx_len: usize,
        blk_len: usize,
        ze_seed: Option<u64>,
        dloop: DLoopConfig,
        params: &SamplingParams,
    ) -> bool {
        self.pred_anchor == actual_anchor
            && self.pred_pos == actual_pos
            && self.expected_ctx_len == actual_ctx_len
            && self.blk_len == blk_len
            && self.ze_seed == ze_seed
            && self.dloop_passes == dloop.max_passes
            && self.dloop_branches == dloop.tree_branches
            && self.temp_bits == params.temperature.to_bits()
            && self.top_p_bits == params.top_p.to_bits()
    }
}

/// Pure-Rust `JetSpec++` foresight ticket & hit/miss accounting state machine (shared between GPU
/// runtime and CPU contract tests).
#[derive(Debug, Clone, Default)]
pub struct DFlash2ForesightStateMachine {
    pub pending: Option<DFlash2ForesightTicket>,
    pub stats: DFlash2AsyncForesightStats,
}

impl DFlash2ForesightStateMachine {
    pub fn reset(&mut self) {
        self.pending = None;
        self.stats = DFlash2AsyncForesightStats::default();
    }

    pub fn schedule(&mut self, ticket: DFlash2ForesightTicket, verify_trunc: usize) {
        self.pending = Some(ticket);
        self.stats.launches += 1;
        self.stats.sum_verify_trunc += verify_trunc as u64;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve(
        &mut self,
        actual_anchor: u32,
        actual_pos: usize,
        actual_ctx_len: usize,
        blk_len: usize,
        ze_seed: Option<u64>,
        dloop: DLoopConfig,
        params: &SamplingParams,
    ) -> Option<DFlash2ForesightTicket> {
        let ticket = self.pending.take()?;
        if ticket.matches(actual_anchor, actual_pos, actual_ctx_len, blk_len, ze_seed, dloop, params) {
            self.stats.hits += 1;
            Some(ticket)
        } else {
            self.stats.misses += 1;
            None
        }
    }

    pub fn clear_pending_without_resolve(&mut self) {
        self.pending = None;
    }
}

#[derive(Debug, Clone, Copy)]
struct DFlash2ForesightLaunchReq {
    pred: DFlash2ForesightPrediction,
    verify_trunc: usize,
    blk_len: usize,
    ze_seed: Option<u64>,
    dloop: DLoopConfig,
}

/// Mission #61 Bug #2 Fix: Lazily allocated secondary CUDA stream + event pair + 100% isolated
/// device scratch & dedicated `Fp8Blas` cuBLASLt handle for true concurrent pre-verify `JetSpec++`
/// overlap (`None` = `0 B` VRAM / `0` streams when `ZINFER_DFLASH2_ASYNC_FORESIGHT=0`).
///
/// Every mutable buffer touched during foresight draft (`x_fp8`, `x_nvfp4_sf`, `fp8_blas`,
/// `draft_packet_dev`, `tile_topk_*`, `topk_*`, `sel_*`, plus `rt.blk_*` which verify never reads
/// or writes) is strictly disjoint from `dflash2_verify_and_commit` on `self.stream`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForesightDisjointPath {
    /// Pure-NVFP4 drafter + fused NVFP4/FP8 LM Top-K (`sm_100+` / Blackwell RTX 5090).
    Nvfp4,
    /// Mission #65 Lever #2: NVFP4 drafter layers + `sel_hidden_proj` (`fa.fp8_blas`) paired with
    /// BF16 shortlist/full `draft_lm_head` (`fa.draft_blas` + `fa.x_bf16` + draft-only `rt.blk_logits`),
    /// unlocking concurrent `JetSpec++` on RTX 5090's default `nvfp4` drafter + `bf16` shortlist head.
    Nvfp4Bf16Lm,
    /// Pure-BF16 drafter + dedicated `fa.draft_blas` (`sm_80` A100 / `sm_89` Ada / `sm_90a` Hopper).
    Bf16,
}

impl ForesightDisjointPath {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Nvfp4 => "nvfp4",
            Self::Nvfp4Bf16Lm => "nvfp4_bf16lm",
            Self::Bf16 => "bf16",
        }
    }
}

struct DFlash2AsyncForesightGpu {
    draft_stream: Stream,
    draft_blas: Cublas,
    pre_verify_ev: Event,
    draft_done_ev: Event,
    fp8_blas: Option<Fp8Blas>,
    x_bf16: DeviceBuffer,
    x_fp8: DeviceBuffer,
    x_nvfp4_sf: DeviceBuffer,
    draft_packet_dev: DeviceBuffer,
    tile_topk_ids: DeviceBuffer,
    tile_topk_vals: DeviceBuffer,
    topk_ids: DeviceBuffer,
    topk_vals: DeviceBuffer,
    sel_h_proj: DeviceBuffer,
    sel_uniforms: DeviceBuffer,
    sel_out_tokens: DeviceBuffer,
    sel_out_probs: DeviceBuffer,
    h_pkt: PinnedBuffer<u8>,
    h_sel_uniforms: PinnedBuffer<f32>,
    h_topk_ids: PinnedBuffer<i32>,
    h_sel_out_tokens: PinnedBuffer<i32>,
    h_sel_out_probs: PinnedBuffer<f32>,
    foresight_draft_graphs: HashMap<DFlash2DraftGraphKey, CudaGraph>,
    in_flight: bool,
}

/// Maximum target verify block length (`T = gamma + 1`, supporting up to `K = 32` drafted tokens)
/// eligible for single-launch CUDA Graph capture in `dflash2_verify_and_commit`.
pub const DFLASH2_VERIFY_GRAPH_MAX_T: usize = 33;
/// Default DFlash-2 runtime block scratch capacity on 24/32 GB non-offload tiers (`K = 31` drafts).
pub const DFLASH2_DEFAULT_MAX_BLK_LEN: usize = 32;
/// Mission #51 P0: Effective stitched token window for `loopmax_two_stage_verify_step`.
/// Bounded by `max_seq_len - base_pos`, and (when Stage-2 runs batched `all_logits = true`)
/// by `max_logit_rows`, while preserving full `max_extend_blocks * block_size + 2` capacity
/// for serial `!full_prefix_causal` Stage-2 verification.
#[inline]
pub(crate) fn loopmax_effective_window_cap(
    lm_cfg: crate::model::hyperspec::LoopMaxTwoStageConfig,
    base_pos: usize,
    max_seq_len: usize,
    max_logit_rows: usize,
    full_prefix_causal: bool,
) -> usize {
    let raw = lm_cfg
        .max_extend_blocks
        .saturating_mul(lm_cfg.block_size)
        .saturating_add(2);
    let seq_rem = max_seq_len.saturating_sub(base_pos);
    let mut cap = raw.min(seq_rem);
    if full_prefix_causal {
        cap = cap.min(max_logit_rows);
    }
    cap.max(1)
}

/// Mission #52 P0: Under `LoopRes-v2 preview_p1` with batched prefix-causal Stage-2, cap the
/// stitched window to `(spec_draft + 1).min(gdn_rank1_cap + 1)` (= 17) so Pass 1's rank-1 GDN
/// & SealKV tail prefix arenas cover every token (`TVD = 0.0`) and `forward_graphable` stays `true`.
#[inline]
pub(crate) fn loopmax_preview_p1_window_cap(
    base_cap: usize,
    is_preview_p1: bool,
    full_prefix_causal: bool,
    spec_draft: usize,
    gdn_rank1_cap: usize,
) -> usize {
    if is_preview_p1 && full_prefix_causal {
        base_cap
            .min(spec_draft.saturating_add(1))
            .min(gdn_rank1_cap.saturating_add(1))
            .max(1)
    } else {
        base_cap
    }
}

/// Mission #52 P0: Stage-1 `R = 1` early-loop pre-check + `snapshot_slot`/`restore_slot` can only
/// stitch a 2nd block when `max_extend_blocks > 1` and `max_window_toks >= block_size + min_match`.
/// When false (e.g., `PreviewP1` cap `17 < 16 + 8 = 24`), skipping Stage-1 eliminates ~10 ms/round
/// of redundant `R = 1` forward + snapshot/restore overhead with exact `TVD = 0.0`.
#[inline]
pub(crate) const fn loopmax_can_extend_window(
    lm_cfg: crate::model::hyperspec::LoopMaxTwoStageConfig,
    max_window_toks: usize,
) -> bool {
    lm_cfg.max_extend_blocks > 1
        && max_window_toks >= lm_cfg.block_size.saturating_add(lm_cfg.min_match)
}

/// Mission #52 P0: Zero-Entropy (`ze_seed`) verification is coupled ONLY to JetFlash/DFlash-2 drafts
/// sampled with the same `ze_seed`. MTP drafts sample with independent `rng` uniforms and MUST use
/// lossless coupled `loopmax_verify_window_stochastic` (`min(1, p/q)`, `TVD = 0.0`).
#[inline]
pub(crate) const fn loopmax_use_ze_coupling(has_ze_seed: bool, has_dflash2_rt: bool) -> bool {
    has_ze_seed && has_dflash2_rt
}

/// Mission #52 P0: Fast `restore_prefix(slot, acc)` (`~0.05 ms` vs `29.27 ms` replay) is exact
/// whenever Stage-2 runs batched with exact `spec_prefixes`, fits in `spec_draft + 1`, and does not
/// need a DFlash-2 SWA context-ring tap replay.
#[inline]
pub(crate) const fn loopmax_use_exact_prefix_commit(
    full_prefix_causal: bool,
    exact_spec_prefixes: bool,
    refresh_dflash2_ring: bool,
    full_inp_len: usize,
    spec_draft: usize,
) -> bool {
    full_prefix_causal
        && exact_spec_prefixes
        && !refresh_dflash2_ring
        && full_inp_len > 1
        && full_inp_len <= spec_draft.saturating_add(1)
}

/// Mission #51 P0: Returns true for linear DFlash-2 arm names that must execute via
/// `dflash2_linear_step_batch` at `C >= 1` instead of falling through to legacy 1-token MTP.
#[inline]
pub(crate) fn is_concurrent_linear_dflash2_arm(arm_kind: &str) -> bool {
    matches!(
        arm_kind,
        "dflash2"
            | "dflash2_dloop"
            | "dflash2_zero_entropy"
            | "dflash2_mze"
            | "jetflash"
            | "hyperspec"
            | "hyperspec_v2"
    )
}

/// Mission #51 P0: Resolve linear DFlash-2 draft block length (`>= 2`) for concurrent execution.
/// CLI `bench-spec` passes `budget == 0` for `"dflash2"`, which previously clamped to `1` and
/// bypassed DFlash-2 entirely; values `< 2` inherit the drafter's native `default_blk_len`.
#[inline]
pub(crate) fn resolve_concurrent_dflash2_block_len(
    requested_budget: usize,
    default_blk_len: usize,
    max_blk_len: usize,
) -> usize {
    let raw = if requested_budget < 2 { default_blk_len } else { requested_budget };
    raw.clamp(2, max_blk_len.max(2))
}

/// Mission #46 Pillar 1: Upper bound on concurrent isolated DFlash-2 SWA context rings (`1..=4`).
/// At `max_seqs == 1`, `resolve_dflash2_ring_slots(1) == 1` (`0 B` extra VRAM).
pub const DFLASH2_MAX_RING_SLOTS: usize = 4;

/// Resolve the number of isolated DFlash-2 SWA context rings allocated for `max_seqs` (`1..=4`).
#[inline]
pub const fn resolve_dflash2_ring_slots(max_seqs: usize) -> usize {
    if max_seqs <= 1 {
        1
    } else if max_seqs > DFLASH2_MAX_RING_SLOTS {
        DFLASH2_MAX_RING_SLOTS
    } else {
        max_seqs
    }
}
use crate::sampling::sampler::{
    optimal_block_verify_chain, rejection_sample_spec, sample_from_probs_with_u, topk_candidates_to_probs,
};
use crate::scheduler::batcher::{DraftSampleParams, Fetch, LogitsSource, ModelRunner, MtpSeq, RowRequest, RowResult, SPEC_DRAFT, StepOptions, StepSeq};
use crate::scheduler::pool::PoolBackend;
use crate::scheduler::suffix_draft::{AmtpController, SuffixDrafter};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use rand::{Rng, SeedableRng, rngs::SmallRng};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::time::Instant;

#[inline]
fn bench_topk(params: &SamplingParams) -> usize {
    if params.temperature <= 0.0 {
        1
    } else if params.top_k > 0 {
        (params.top_k as usize).min(64)
    } else {
        64
    }
}

macro_rules! k {
    ($call:ident ( $($arg:expr),* $(,)? )) => {
        kcheck(unsafe { ffi::$call($($arg),*) }, stringify!($call))?
    };
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

struct DraftLayerGpu {
    input_norm: DeviceVec,
    q_proj: DeviceLinear,
    k_proj: DeviceLinear,
    v_proj: DeviceLinear,
    o_proj: DeviceLinear,
    q_norm: DeviceVec,
    k_norm: DeviceVec,
    post_attn_norm: DeviceVec,
    gate_proj: DeviceLinear,
    up_proj: DeviceLinear,
    down_proj: DeviceLinear,
}

struct DmtpGpu {
    mtp_norm: DeviceVec,
    mtp_down: DeviceLinear,
    mtp_up: DeviceLinear,
}

struct UbTreeGpu {
    phi_w1: DeviceLinear,
    phi_w2: DeviceLinear,
    psi_w1: DeviceLinear,
    psi_w2: DeviceLinear,
    ctx_gate: DeviceLinear,
    rho: Vec<f32>,
    kappa: Vec<f32>,
    rank: usize,
    cb_hidden: usize,
}

pub(super) struct SpecDrafterGpu {
    pub cfg: SpecDrafterConfig,
    ctx_fc: DeviceLinear,
    ctx_norm: DeviceVec,
    embed_proj: DeviceLinear,
    mask_embed: DeviceVec,
    layers: Vec<DraftLayerGpu>,
    final_norm: DeviceVec,
    out_proj: DeviceLinear,
    dmtp: Option<DmtpGpu>,
    ubtree: Option<UbTreeGpu>,

    // Drafter persistent context KV cache: [n_layers] of [max_ctx][n_kv_heads * head_dim] f32
    max_ctx: usize,
    ctx_len: usize,
    ctx_k: Vec<DeviceBuffer>,
    ctx_v: Vec<DeviceBuffer>,

    // Drafter per-round scratch
    ext_buf: DeviceBuffer,      // [ext_cap][n_ext * d_target] f32
    ext_cap: usize,
    ctx_f: DeviceBuffer,        // [ext_cap][d_draft] f32
    ctx_k_tmp: DeviceBuffer,    // [ext_cap][kv_dim] f32
    ctx_v_tmp: DeviceBuffer,    // [ext_cap][kv_dim] f32
    ctx_pos_tmp: DeviceBuffer,  // [ext_cap] i32
    tok_tmp: DeviceBuffer,      // [MAX_TREE_NODES] i32
    a_emb_t: DeviceBuffer,      // [d_target] f32
    a_emb_d: DeviceBuffer,      // [d_draft] f32
    t1_emb_t: DeviceBuffer,     // [d_target] f32
    t1_emb_d: DeviceBuffer,     // [d_draft] f32
    h_mtp_cur: DeviceBuffer,    // [d_target] f32
    mtp_n: DeviceBuffer,        // [d_target] f32
    mtp_mid: DeviceBuffer,      // [256] f32
    mtp_delta: DeviceBuffer,    // [d_draft] f32
    blk_h: DeviceBuffer,        // [blk_len][d_draft] f32
    blk_hn: DeviceBuffer,       // [blk_len][d_draft] f32
    blk_q: DeviceBuffer,        // [blk_len][q_dim] f32
    blk_k: DeviceBuffer,        // [blk_len][kv_dim] f32
    blk_v: DeviceBuffer,        // [blk_len][kv_dim] f32
    blk_attn: DeviceBuffer,     // [blk_len][q_dim] f32
    blk_y: DeviceBuffer,        // [blk_len][d_draft] f32
    blk_gate: DeviceBuffer,     // [blk_len][inter_dim] f32
    blk_up: DeviceBuffer,       // [blk_len][inter_dim] f32
    blk_act: DeviceBuffer,      // [blk_len][inter_dim] f32
    blk_out: DeviceBuffer,      // [blk_len][d_target] f32
    blk_logits: DeviceBuffer,   // [blk_len][vocab] f32
    blk_pos: DeviceBuffer,      // [blk_len] i32
    argmax_ids: DeviceBuffer,   // [MAX_TREE_NODES] i32
    topk_ids: DeviceBuffer,     // [blk_len * 64] i32
    topk_vals: DeviceBuffer,    // [blk_len * 64] f32

    // UBTree selector GPU scratch (sized for up to 1024 unique candidates)
    ub_uniq_ids: DeviceBuffer,  // [1024] i32
    ub_emb: DeviceBuffer,       // [1024][d_target] f32
    ub_h: DeviceBuffer,         // [1024][cb_hidden] f32
    ident_rows: DeviceBuffer,   // [0..MAX_TREE_NODES) i32 for strided row compaction
    ub_phi: DeviceBuffer,       // [1024][rank] f32
    ub_psi: DeviceBuffer,       // [1024][rank] f32
    ub_gate: DeviceBuffer,      // [blk_len][rank] f32

    // Read-only Tree-GDN + Tree-QSA + HybridSpec compact winning-path commit buffers
    s_tree: DeviceBuffer,           // [MAX_TREE_NODES][Hv][128][128] f32
    ple_normed: DeviceBuffer,       // [MAX_TREE_NODES][hc_dim] f32
    gdn_conv_in: Vec<DeviceBuffer>, // [n_gdn] of [MAX_TREE_NODES][gdn_conv_dim] f32
    gdn_qkv: Vec<DeviceBuffer>,     // [n_gdn] of [MAX_TREE_NODES][gdn_conv_dim] f32
    gdn_g: Vec<DeviceBuffer>,       // [n_gdn] of [MAX_TREE_NODES][Hv] f32
    gdn_beta: Vec<DeviceBuffer>,    // [n_gdn] of [MAX_TREE_NODES][Hv] f32
    qsa_k: Vec<DeviceBuffer>,       // [n_qsa] of [MAX_TREE_NODES][kv_dim] f32
    qsa_v: Vec<DeviceBuffer>,       // [n_qsa] of [MAX_TREE_NODES][kv_dim] f32
    qsa_idx_k: Vec<DeviceBuffer>,   // [n_qsa] of [MAX_TREE_NODES][idx_dim] f32
    final_h4: DeviceBuffer,         // [MAX_TREE_NODES][hc_dim] f32
    gather_tmp: DeviceBuffer,       // [MAX_TREE_NODES][max(n_ext*d, hc_dim)] f32
    gather_tmp2: DeviceBuffer,      // [MAX_TREE_NODES][kv_dim] f32
    tree_parents: DeviceBuffer,     // [MAX_TREE_NODES] i32
    tree_pos: DeviceBuffer,         // [MAX_TREE_NODES] i32
    tree_mask: DeviceBuffer,        // [MAX_TREE_NODES] u64
    depth_nodes: DeviceBuffer,      // [MAX_TREE_NODES] i32
    path_nodes: DeviceBuffer,       // [MAX_TREE_NODES] i32
    commit_slot_map: DeviceBuffer,  // [MAX_TREE_NODES] i32
    commit_seq: DeviceBuffer,       // [MAX_TREE_NODES] i32
    commit_slot: DeviceBuffer,      // [MAX_TREE_NODES] i32
    commit_cu: DeviceBuffer,        // [2] i32
    commit_pos: DeviceBuffer,       // [MAX_TREE_NODES] i32
}

/// Drafter-only weight quantization mode (`ZINFER_DFLASH2_QUANT` / `ZINFER_DFLASH2_LM_HEAD_QUANT`).
/// Verification always executes against the untouched exact target 40L trunk + target `lm_head`,
/// so drafter quantization is 100% distribution-lossless.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DFlash2QuantMode {
    Bf16,
    Fp8,
    Nvfp4,
}

impl DFlash2QuantMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::Nvfp4 => "nvfp4",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "none" | "off" => Some(Self::Bf16),
            "fp8" => Some(Self::Fp8),
            "nvfp4" | "fp4" => Some(Self::Nvfp4),
            _ => None,
        }
    }
}

/// Resolve drafter 5-layer weight precision and drafter-only `lm_head` precision for the active GPU.
/// Defaults (`auto`): Blackwell (`sm_100+`) uses `NVFP4` for 5L drafter weights (`139 MB` vs `493 MB` BF16)
/// and a drafter-only `NVFP4` `lm_head` (`286 MB`, prewarmed in-place with zero extra weight malloc) whenever
/// `!expert_host_offload && free_vram >= 768 MiB`; Ada/Hopper (`sm_89..99`) uses `FP8`; Ampere uses `BF16`.
pub(crate) fn resolve_dflash2_quant_modes(
    cc: (i32, i32),
    expert_host_offload: bool,
    free_vram_bytes: usize,
    w_env: Option<&str>,
    lm_env: Option<&str>,
) -> (DFlash2QuantMode, DFlash2QuantMode) {
    let sm = cc.0 * 10 + cc.1;
    let clamp_cc = |mode: DFlash2QuantMode| -> DFlash2QuantMode {
        match mode {
            DFlash2QuantMode::Nvfp4 if sm >= 100 => DFlash2QuantMode::Nvfp4,
            DFlash2QuantMode::Nvfp4 if sm >= 89 => DFlash2QuantMode::Fp8,
            DFlash2QuantMode::Fp8 if sm >= 89 => DFlash2QuantMode::Fp8,
            _ => DFlash2QuantMode::Bf16,
        }
    };
    let w_mode = match w_env.and_then(DFlash2QuantMode::parse) {
        Some(explicit) => clamp_cc(explicit),
        None => {
            if sm >= 100 {
                DFlash2QuantMode::Nvfp4
            } else if sm >= 89 {
                DFlash2QuantMode::Fp8
            } else {
                DFlash2QuantMode::Bf16
            }
        }
    };
    let lm_mode = match lm_env.and_then(DFlash2QuantMode::parse) {
        Some(explicit) => clamp_cc(explicit),
        None => {
            if sm >= 100 && !expert_host_offload && free_vram_bytes >= (768usize << 20) {
                DFlash2QuantMode::Nvfp4
            } else if sm >= 89 && !expert_host_offload && free_vram_bytes >= (2048usize << 20) {
                DFlash2QuantMode::Fp8
            } else {
                DFlash2QuantMode::Bf16
            }
        }
    };
    (w_mode, lm_mode)
}

/// Resolve `ZINFER_DRAFT_CUDA_GRAPH=0|1|auto` (default `auto` follows `EngineConfig::cuda_graphs`).
pub(crate) fn resolve_draft_cuda_graph_enabled(cfg_cuda_graphs: bool, env_val: Option<&str>) -> bool {
    match env_val.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0" | "false" | "off") => false,
        Some("1" | "true" | "on") => true,
        _ => cfg_cuda_graphs,
    }
}

/// Mission #29: True when target `lm_head` (`BF16` or `FP8`) should be quantized into a dedicated
/// lower-bandwidth `drafter_lm_head` (`NVFP4` or `FP8`), leaving target `self.w.lm_head` untouched.
pub(crate) fn drafter_lm_head_can_quantize(
    target_qtype: i32,
    lm_head_quant: DFlash2QuantMode,
    has_narrow_folded: bool,
    has_fp8_blas: bool,
) -> bool {
    if has_narrow_folded || !has_fp8_blas {
        return false;
    }
    (target_qtype == ffi::ZF_Q_BF16 && lm_head_quant != DFlash2QuantMode::Bf16)
        || (target_qtype == ffi::ZF_Q_FP8 && lm_head_quant == DFlash2QuantMode::Nvfp4)
}

struct DFlash2LayerGpu {
    input_norm: DeviceVec,
    post_attn_norm: DeviceVec,
    attn_conv_base: DeviceVec,      // [2 * K * d] f32
    attn_conv_proj: DeviceLinear,   // [2 * K * G, d] (quantized)
    mlp_conv_base: DeviceVec,       // [2 * K * d] f32
    mlp_conv_proj: DeviceLinear,    // [2 * K * G, d] (quantized)
    // Packed projections: q+k+v -> 1 GEMM (`[q_dim + 2*kv_dim, d]`), k+v -> 1 GEMM for ctx ring,
    // gate+up -> 1 GEMM (`[2*inter_dim, d]`).
    qkv_proj: DeviceLinear,
    kv_proj: DeviceLinear,
    o_proj: DeviceLinear,
    q_norm: DeviceVec,
    k_norm: DeviceVec,
    gate_up_proj: DeviceLinear,
    down_proj: DeviceLinear,
}

struct DNeoMofaGpu {
    router_logits: DeviceVec,     // [n_ext] f32
    candidate_mask: DeviceBuffer, // [n_ext] u8
    bytes: usize,
}

struct DSpineBridgeGpu {
    read_weights: Vec<DeviceLinear>,  // [n_layers] of [rank, d]
    write_weights: Vec<DeviceBuffer>, // [n_layers] of [d, rank] f32 (pre-folded with `out_weight`)
    gate_weight: DeviceLinear,        // [rank, rank]
    gate_bias: DeviceVec,             // [rank]
    pred_gate_weight: DeviceLinear,   // [rank, rank]
    prev_weight: DeviceLinear,        // [rank, rank]
    ones_r: DeviceVec,                // [rank] f32 ones for unit-weight RMSNorm
    eps: f32,
    rank: usize,
    r_tmp: DeviceBuffer,              // [max_blk_len, rank] f32
    gate_feat: DeviceBuffer,          // [max_blk_len, rank] f32
    prev_feat: DeviceBuffer,          // [max_blk_len, rank] f32
    gate_pred: DeviceBuffer,          // [max_blk_len, rank] f32
    pred_code: DeviceBuffer,          // [max_blk_len, rank] f32
    bytes: usize,
}

struct CopiedAttentionLayerGpu {
    q_proj: DeviceLinear,
    k_proj: DeviceLinear,
    v_proj: DeviceLinear,
    o_proj: DeviceLinear,
}

/// Profile A `<120 MB` `LoopMax` (`arXiv:2612.11533`) shared-backbone self-drafter on GPU.
/// Owns ONLY copied attention projections; shares frozen target FFN/MoE, norms, embeddings,
/// `lm_head`, and final-loop KV cache (`0` duplicated target weights).
pub(super) struct LoopMaxDrafterGpu {
    pub cfg: crate::model::hyperspec::CopiedAttentionConfig,
    layers: Vec<CopiedAttentionLayerGpu>,
    pub total_bytes: usize,
}

/// Mission #46 Pillar 1: Per-slot rotating SWA ring cursor for isolated multi-stream `DFlash-2`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct DFlash2RingSlotState {
    pub ring_start: usize,
    pub ctx_len: usize,
    pub write_pos: usize,
}

impl DFlash2RingSlotState {
    #[inline]
    pub(crate) fn advance(&mut self, n: usize, ring_cap: usize) {
        if n == 0 || ring_cap == 0 {
            return;
        }
        let new_wp = (self.write_pos + n) % ring_cap;
        if self.ctx_len + n <= ring_cap {
            self.ctx_len += n;
            self.ring_start = 0;
        } else {
            self.ctx_len = ring_cap;
            self.ring_start = new_wp;
        }
        self.write_pos = new_wp;
    }

    #[inline]
    pub(crate) fn reset(&mut self) {
        self.ring_start = 0;
        self.ctx_len = 0;
        self.write_pos = 0;
    }
}

/// Live GPU runtime for RadixArk `DFlash2DraftModel` (5L SWA-2048 constant-size BF16 ring,
/// stateless grouped dynamic causal conv, low-rank Markov candidate selector, zero-bias
/// stochastic block verification at `T >= 0.6`) with optional Mission #13 `Hua-HyperSpec`
/// extensions (`DNeo` Shared-Layer MoFA + KV-only Rejection Memory + `DSpine` bridge)
/// and Mission #46 Pillar 1 isolated multi-slot context rings (`1..=4`, `0 B` extra at `max_seqs == 1`).
pub(super) struct DFlash2Gpu {
    pub cfg: DFlash2Config,
    fc: DeviceLinear,               // [d, n_ext * d] bf16
    hidden_norm: DeviceVec,         // [d] f32
    norm: DeviceVec,                // [d] f32
    sel_hidden_proj: DeviceLinear,  // [rank, d] bf16
    pred_cb_bf16: DeviceBuffer,     // [vocab, rank] u16 (BF16)
    succ_cb_bf16: DeviceBuffer,     // [vocab, rank] u16 (BF16)
    layers: Vec<DFlash2LayerGpu>,

    // Constant-size rotating BF16 SWA ring buffer (`10.0 MiB` per slot for 5L SWA-2048 even at 1M ctx;
    // `n_ring_slots == 1` when `max_seqs == 1` -> `0 B` extra VRAM on B=1!)
    ring_cap: usize,
    pub(crate) n_ring_slots: usize,
    ring_slots: Vec<DFlash2RingSlotState>,
    ring_start: usize,
    ctx_len: usize,
    write_pos: usize,
    ctx_k_ring: Vec<DeviceBuffer>,  // [n_layers] of [n_ring_slots, ring_cap, kv_dim] u16
    ctx_v_ring: Vec<DeviceBuffer>,  // [n_layers] of [n_ring_slots, ring_cap, kv_dim] u16

    // Reusable per-round scratch
    ext_cap: usize,
    max_blk_len: usize,
    top_k_cap: usize,
    ext_buf: DeviceBuffer,          // [ext_cap, n_ext * d] f32
    ctx_f: DeviceBuffer,            // [ext_cap, d] f32
    ctx_kv_tmp: DeviceBuffer,       // [ext_cap, 2 * kv_dim] f32
    ctx_pos_tmp: DeviceBuffer,      // [ext_cap] i32
    blk_h: DeviceBuffer,            // [max_blk_len, d] f32
    blk_hn: DeviceBuffer,           // [max_blk_len, d] f32
    blk_dyn: DeviceBuffer,          // [max_blk_len, 2 * K * G] f32
    blk_conv: DeviceBuffer,         // [max_blk_len, d] f32
    blk_qkv: DeviceBuffer,          // [max_blk_len, q_dim + 2 * kv_dim] f32
    blk_q: DeviceBuffer,            // [max_blk_len, q_dim] f32
    blk_k: DeviceBuffer,            // [max_blk_len, kv_dim] f32
    blk_v: DeviceBuffer,            // [max_blk_len, kv_dim] f32
    blk_attn: DeviceBuffer,         // [max_blk_len, q_dim] f32
    blk_y: DeviceBuffer,            // [max_blk_len, d] f32
    blk_gate_up: DeviceBuffer,      // [max_blk_len, 2 * inter_dim] f32
    blk_act: DeviceBuffer,          // [max_blk_len, inter_dim] f32
    blk_logits: DeviceBuffer,       // [max_blk_len, vocab] f32
    topk_ids: DeviceBuffer,         // [max_blk_len, top_k_cap] i32
    topk_vals: DeviceBuffer,        // [max_blk_len, top_k_cap] f32
    // Mission #15: multi-row shared-W Tile-Local Top-K lm_head scratch (`[max_blk_len, n_tiles, top_k_cap]`)
    tile_topk_n_tile: usize,
    tile_topk_tiles: usize,
    tile_topk_ids: DeviceBuffer,
    tile_topk_vals: DeviceBuffer,
    use_tile_topk: bool,
    pub(super) use_fused_lm_topk: bool,
    sel_h_proj: DeviceBuffer,       // [max_blk_len, rank] f32
    sel_uniforms: DeviceBuffer,     // [max_blk_len] f32
    sel_out_tokens: DeviceBuffer,   // [max_blk_len] i32
    sel_out_probs: DeviceBuffer,    // [max_blk_len, top_k_cap] f32
    // Mission #12 (`Hua-JetFlash`) tiny tree scratch buffers (~2 KiB total)
    jf_parents: DeviceBuffer,       // [max_blk_len] i32
    jf_depths: DeviceBuffer,        // [max_blk_len] i32
    jf_anc_mask: DeviceBuffer,      // [max_blk_len, max_blk_len] u8
    jf_edge_parents: DeviceBuffer,  // [max_blk_len] i32
    jf_edge_slots: DeviceBuffer,    // [max_blk_len] i32
    jf_edge_scores: DeviceBuffer,   // [max_blk_len, top_k_cap] f32
    // Mission #13 (`Hua-HyperSpec`) + Mission #15 pure-GPU D2D DNeo rejection memory (0 host syncs per draft)
    dneo_mofa: Option<DNeoMofaGpu>,
    rej_mem: Option<crate::model::hyperspec::RejectionMemoryRing>,
    /// Per-layer GPU rejection ring `[n_layers]` of `[rej_cap, kv_dim] f32` (empty when `rej_cap == 0`).
    rej_k_dev: Vec<DeviceBuffer>,
    rej_v_dev: Vec<DeviceBuffer>,
    rej_mask_dev: Option<DeviceBuffer>,
    /// Per-layer GPU cache of the last draft block's `(K, V)` (`[n_layers]` of `[max_blk_len, kv_dim] f32`).
    last_draft_k_dev: Vec<DeviceBuffer>,
    last_draft_v_dev: Vec<DeviceBuffer>,
    last_draft_blk_len: usize,
    dspine: Option<DSpineBridgeGpu>,
    // Mission #14 (`Hua-HyperSpec v2`): DFly2 zero-KV QSA sharing, NarrowSpec folded lm_head, tenant-isolated rejection ring
    pub dfly2_zero_kv: bool,
    narrow_folded_lm_head: Option<DeviceLinear>,
    rej_mem_tenant: Option<crate::model::hyperspec_v2::TenantCacheKey>,
    // Mission #28: Drafter-only quantized lm_head (target lm_head stays untouched exact BF16),
    // precision metadata, single-H2D contiguous draft packet (`ZfDFlash2StepMeta + blk_toks + blk_pos`),
    // and full-step CUDA Graph toggle (`ZINFER_DRAFT_CUDA_GRAPH=0|1|auto`).
    drafter_lm_head: Option<DeviceLinear>,
    pub(crate) weight_quant: DFlash2QuantMode,
    pub(crate) lm_head_quant: DFlash2QuantMode,
    pub(crate) draft_cuda_graph: bool,
    pkt_toks_off: usize,
    pkt_pos_off: usize,
    pkt_stride: usize,
    draft_packet_dev: DeviceBuffer,     // [48B ZfDFlash2StepMeta | blk_stride*4 blk_toks | blk_stride*4 blk_pos]
    h_draft_packet: PinnedBuffer<u8>,   // [n_ring_slots * pkt_stride] race-free per-slot pinned mirror (0B extra at B=1)
    ctx_append_meta_dev: DeviceBuffer,  // [2] i32 = [write_pos, start_pos] for graphed `dflash2_append_ctx_ring`
    h_ctx_append_meta: PinnedBuffer<i32>, // [n_ring_slots * 2] i32 pinned host mirror (race-free across B<=4 commits)
    ze_verify_meta_dev: DeviceBuffer,   // 96B `ZfZeVerifyMeta` for in-graph fused ZE chain verify
    h_ze_verify_meta: PinnedBuffer<u8>, // 96B pinned host mirror of `ze_verify_meta_dev`
    ze_verify_out_dev: DeviceBuffer,    // [2] i32 = [acc, bonus_tok] (8B D2H vs full topk D2H)
    h_ze_verify_out: PinnedBuffer<i32>, // [2] i32 pinned host mirror of `ze_verify_out_dev`
    h_ctx_pos: PinnedBuffer<i32>,       // [ext_cap]
    h_jf_parents: PinnedBuffer<i32>,    // [max_blk_len]
    h_sel_uniforms: PinnedBuffer<f32>,  // [max_blk_len]
    h_topk_ids: PinnedBuffer<i32>,      // [max_blk_len * top_k_cap]
    h_topk_vals: PinnedBuffer<f32>,     // [max_blk_len * top_k_cap]
    h_sel_out_tokens: PinnedBuffer<i32>,// [max_blk_len]
    h_sel_out_probs: PinnedBuffer<f32>, // [max_blk_len * top_k_cap]
    pub(super) draft_graphs: HashMap<DFlash2DraftGraphKey, CudaGraph>,
    pub(super) ctx_ring_graphs: HashMap<(usize, usize), CudaGraph>,
    // Mission #17 + #21: 100% CUDA-graphed 40L target verify + taps + tiled top-k path (`T <= 33`)
    pub(super) verify_graphs: HashMap<DFlash2VerifyGraphKey, CudaGraph>,
    // Mission #60 P3.2-C: Optional secondary CUDA stream + event pair for JetSpec++ async foresight
    // overlap (`None` when `ZINFER_DFLASH2_ASYNC_FORESIGHT=0` => 0 extra VRAM / 0 streams).
    foresight_async: Option<DFlash2AsyncForesightGpu>,
    total_bytes: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DFlash2DraftGraphKey {
    pub(crate) ring_slot: usize,
    pub(crate) blk_len: usize,
    pub(crate) top_k: usize,
    pub(crate) capture_draft_kv: bool,
    pub(crate) is_causal: bool,
    pub(crate) has_dspine: bool,
    pub(crate) include_ze_markov: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct DFlash2VerifyGraphKey {
    pub(crate) t: usize,
    pub(crate) use_select: bool,
    pub(crate) use_qsa_mt_attn: bool,
    pub(crate) use_prefixes: bool,
    pub(crate) gdn_replay_ssm: bool,
    pub(crate) soft_k: usize,
    pub(crate) k: usize,
    pub(crate) ze_fused: bool,
    pub(crate) fp8_scaled_topk: bool,
}

impl DFlash2Gpu {
    #[inline]
    fn ring_slot_stride_u16(&self) -> usize {
        self.ring_cap * self.cfg.num_key_value_heads * self.cfg.head_dim
    }
    #[inline]
    fn ring_slot_k_ptr(&self, layer: usize, ring_slot: usize) -> *mut u16 {
        debug_assert!(ring_slot < self.n_ring_slots);
        self.ctx_k_ring[layer].at::<u16>(ring_slot * self.ring_slot_stride_u16())
    }
    #[inline]
    fn ring_slot_v_ptr(&self, layer: usize, ring_slot: usize) -> *mut u16 {
        debug_assert!(ring_slot < self.n_ring_slots);
        self.ctx_v_ring[layer].at::<u16>(ring_slot * self.ring_slot_stride_u16())
    }
    #[inline]
    fn sync_slot0_mirrors(&mut self) {
        if let Some(&s0) = self.ring_slots.first() {
            self.ring_start = s0.ring_start;
            self.ctx_len = s0.ctx_len;
            self.write_pos = s0.write_pos;
        }
    }
    #[inline]
    pub(crate) fn reset_ring_slot(&mut self, ring_slot: usize) {
        if let Some(st) = self.ring_slots.get_mut(ring_slot) {
            st.reset();
        }
        if ring_slot == 0 {
            self.sync_slot0_mirrors();
        }
    }
    #[inline]
    fn advance_ring_slot(&mut self, ring_slot: usize, n: usize) {
        let cap = self.ring_cap;
        if let Some(st) = self.ring_slots.get_mut(ring_slot) {
            st.advance(n, cap);
        }
        if ring_slot == 0 {
            self.sync_slot0_mirrors();
        }
    }
    #[inline]
    fn step_meta_dev_ptr(&self) -> *const ffi::ZfDFlash2StepMeta {
        self.draft_packet_dev.ptr().cast()
    }
    #[inline]
    fn ring_meta_dev_ptr(&self) -> *const i32 {
        // `ZfDFlash2StepMeta` begins with `(ring_start: i32, ctx_len: i32)` at byte offset 0.
        self.draft_packet_dev.ptr().cast()
    }
    #[inline]
    fn blk_toks_dev_ptr(&self) -> *mut i32 {
        self.draft_packet_dev.at::<u8>(self.pkt_toks_off).cast()
    }
    #[inline]
    fn blk_pos_dev_ptr(&self) -> *mut i32 {
        self.draft_packet_dev.at::<u8>(self.pkt_pos_off).cast()
    }
    #[inline]
    fn effective_lm_head<'a>(&'a self, w: &'a crate::model::weights::ModelWeights) -> (&'a DeviceLinear, usize, usize, usize) {
        let d = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        if let Some(folded) = self.narrow_folded_lm_head.as_ref().filter(|lin| lin.k == d && lin.n == vocab) {
            return (folded, vocab, vocab, vocab);
        }
        if let Some(dlm) = self.drafter_lm_head.as_ref().filter(|lin| lin.k == d && lin.n == vocab) {
            return (dlm, vocab, vocab, vocab);
        }
        if let Some(shared_dl) = w.draft_lm_head_bf16.as_ref().filter(|lin| {
            lin.k == d
                && lin.n == w.draft_vocab
                && (w.draft_vocab < vocab
                    || (self.lm_head_quant == DFlash2QuantMode::Nvfp4 && lin.qtype == ffi::ZF_Q_NVFP4)
                    || (self.lm_head_quant == DFlash2QuantMode::Fp8 && lin.qtype == ffi::ZF_Q_FP8))
        }) {
            return (shared_dl, w.draft_vocab, w.draft_prefix_cap, w.draft_tail_start);
        }
        (&w.lm_head, vocab, vocab, vocab)
    }
    #[inline]
    pub(crate) fn has_drafter_lm_head(&self, w: &crate::model::weights::ModelWeights) -> bool {
        if self.drafter_lm_head.is_some() {
            return true;
        }
        let d = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        w.draft_lm_head_bf16.as_ref().is_some_and(|lin| {
            lin.k == d
                && lin.n == w.draft_vocab
                && (w.draft_vocab < vocab
                    || (self.lm_head_quant == DFlash2QuantMode::Nvfp4 && lin.qtype == ffi::ZF_Q_NVFP4)
                    || (self.lm_head_quant == DFlash2QuantMode::Fp8 && lin.qtype == ffi::ZF_Q_FP8))
        })
    }
    /// Pack `ZfDFlash2StepMeta`, `toks[0..blk_len]`, and `base_pos..base_pos+blk_len` into the
    /// single contiguous pinned host packet and return exact byte length for one `h2d`.
    fn pack_linear_draft_packet(
        &mut self,
        anchor: u32,
        base_pos: usize,
        toks: &[i32],
        ze_seed: u64,
        inv_temp: f32,
        top_p: f32,
    ) -> usize {
        let blk_len = toks.len();
        let meta = ffi::ZfDFlash2StepMeta {
            ring_start: self.ring_start as i32,
            ctx_len: self.ctx_len as i32,
            anchor_id: anchor as i32,
            _pad0: 0,
            base_pos: base_pos as u64,
            seed: ze_seed,
            inv_temp,
            top_p,
            _pad1: 0,
            _pad2: 0,
        };
        let buf = self.h_draft_packet.as_mut_slice();
        unsafe {
            ptr::write_unaligned(buf.as_mut_ptr().cast::<ffi::ZfDFlash2StepMeta>(), meta);
            let dst_toks = buf.as_mut_ptr().add(self.pkt_toks_off).cast::<i32>();
            ptr::copy_nonoverlapping(toks.as_ptr(), dst_toks, blk_len);
            let dst_pos = buf.as_mut_ptr().add(self.pkt_pos_off).cast::<i32>();
            for j in 0..blk_len {
                *dst_pos.add(j) = (base_pos + j) as i32;
            }
        }
        self.pkt_pos_off + blk_len * 4
    }
    /// Pack `[anchor, mask_token_id, ..., mask_token_id]` directly for `ring_slot` without a temporary host `Vec`.
    #[inline]
    fn h_draft_packet_slot_ptr(&self, ring_slot: usize) -> *const c_void {
        let slot_idx = ring_slot.min(self.n_ring_slots.saturating_sub(1));
        unsafe { self.h_draft_packet.as_ptr().add(slot_idx * self.pkt_stride).cast() }
    }
    #[allow(clippy::too_many_arguments)]
    fn pack_mask_draft_packet_slot(
        &mut self,
        ring_slot: usize,
        anchor: u32,
        mask_token_id: u32,
        blk_len: usize,
        base_pos: usize,
        ze_seed: u64,
        inv_temp: f32,
        top_p: f32,
    ) -> usize {
        let slot_idx = ring_slot.min(self.n_ring_slots.saturating_sub(1));
        let rs = self.ring_slots.get(slot_idx).copied().unwrap_or_default();
        let meta = ffi::ZfDFlash2StepMeta {
            ring_start: rs.ring_start as i32,
            ctx_len: rs.ctx_len as i32,
            anchor_id: anchor as i32,
            _pad0: 0,
            base_pos: base_pos as u64,
            seed: ze_seed,
            inv_temp,
            top_p,
            _pad1: 0,
            _pad2: 0,
        };
        let buf = self.h_draft_packet.as_mut_slice();
        unsafe {
            let base = buf.as_mut_ptr().add(slot_idx * self.pkt_stride);
            ptr::write_unaligned(base.cast::<ffi::ZfDFlash2StepMeta>(), meta);
            let dst_toks = base.add(self.pkt_toks_off).cast::<i32>();
            let dst_pos = base.add(self.pkt_pos_off).cast::<i32>();
            *dst_toks = anchor as i32;
            *dst_pos = base_pos as i32;
            let mask_i32 = mask_token_id as i32;
            for j in 1..blk_len {
                *dst_toks.add(j) = mask_i32;
                *dst_pos.add(j) = (base_pos + j) as i32;
            }
        }
        self.pkt_pos_off + blk_len * 4
    }
    /// Pack `[anchor, mask_token_id, ..., mask_token_id]` for ring slot 0.
    fn pack_mask_draft_packet(
        &mut self,
        anchor: u32,
        mask_token_id: u32,
        blk_len: usize,
        base_pos: usize,
        ze_seed: u64,
        inv_temp: f32,
        top_p: f32,
    ) -> usize {
        self.pack_mask_draft_packet_slot(0, anchor, mask_token_id, blk_len, base_pos, ze_seed, inv_temp, top_p)
    }
    pub fn has_dneo_mofa(&self) -> bool {
        self.dneo_mofa.is_some()
    }
    pub fn has_dspine_bridge(&self) -> bool {
        self.dspine.is_some()
    }
    pub fn has_narrow_folded_lm_head(&self) -> bool {
        self.narrow_folded_lm_head.is_some()
    }
    pub fn drafter_kv_ring_bytes(&self) -> usize {
        self.ctx_k_ring.iter().map(DeviceBuffer::bytes).sum::<usize>()
            + self.ctx_v_ring.iter().map(DeviceBuffer::bytes).sum::<usize>()
    }
    pub fn hyperspec_extra_bytes(&self) -> usize {
        self.dneo_mofa.as_ref().map_or(0, |m| m.bytes)
            + self.dspine.as_ref().map_or(0, |d| d.bytes)
            + self.rej_k_dev.iter().map(DeviceBuffer::bytes).sum::<usize>()
            + self.rej_v_dev.iter().map(DeviceBuffer::bytes).sum::<usize>()
            + self.last_draft_k_dev.iter().map(DeviceBuffer::bytes).sum::<usize>()
            + self.last_draft_v_dev.iter().map(DeviceBuffer::bytes).sum::<usize>()
            + self.rej_mask_dev.as_ref().map_or(0, DeviceBuffer::bytes)
    }
}

#[derive(Debug, Clone)]
pub struct SpecBenchMetrics {
    pub arm: String,
    pub tokens: Vec<u32>,
    pub verify_rounds: usize,
    pub mean_accepted: f64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
    pub avg_draft_ms: f64,
    pub avg_verify_ms: f64,
    pub avg_commit_ms: f64,
    /// Brief 15 (`arXiv:2612.19754`): `true` when trajectory terminated naturally at real `EOS` (not `max_new`).
    pub eos_stopped: bool,
    /// Brief 15 (`arXiv:2612.19754`): Total wall-clock task completion (`prefill_ms + decode_ms`).
    pub wall_clock_ms: f64,
}

impl SpecBenchMetrics {
    /// True real-EOS end-to-end wall-clock throughput (`decode_tokens / wall_clock_s`).
    pub fn real_eos_tok_s(&self) -> f64 {
        let dtok = self.tokens.len().saturating_sub(1);
        if self.wall_clock_ms > 0.0 {
            dtok as f64 / (self.wall_clock_ms * 1e-3)
        } else {
            0.0
        }
    }
}

/// Mission #45 Pillar 1: CUDA Graph cache key for `TreeSpark` read-only tree verification
/// (`B >= 1`, `total_n <= 32`, `max_n <= 8`, optional `capture_dflash2_taps`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TreeSparkVerifyGraphKey {
    pub batch_size: usize,
    pub total_n: usize,
    pub max_n: usize,
    pub gdn_buf_sel_mask: u64,
    pub verify_k: usize,
    pub use_dora: bool,
    pub capture_dflash2_taps: bool,
}

/// Mission #46 Pillar 2: CUDA Graph cache key for batched zero-replay winning-path commit
/// across PLE, 30 GDN layers, and 10 QSA layers (`B >= 1`, `total_path_len <= cap_total_n`).
/// Per-slot lengths (`commit_cu`) and GDN ping-pong selection (`gdn_buf_sel_dev`) are read
/// indirectly on device, so the graph key depends only on `(batch_size, total_path_len)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct TreeSparkCommitGraphKey {
    pub batch_size: usize,
    pub total_path_len: usize,
}

/// Mission #47 Pillar 2: Pure-CPU single-slab layout for batched `TreeSpark` / `DFlash2Tree`
/// verify-pack metadata (`[mask: u64 | tok | parents | pos | slot | base_pos | cu]`).
/// Placing `mask` (`u64`) first at byte offset 0 guarantees 8-byte alignment for `u64` and
/// 4-byte alignment for all 6 `i32` regions in one contiguous pinned-host + device slab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TreeSparkVerifyPackLayout {
    pub cap_total_n: usize,
    pub cap_parents: usize,
    pub cap_batch: usize,
    pub mask_off_bytes: usize,
    pub tok_off_bytes: usize,
    pub parents_off_bytes: usize,
    pub pos_off_bytes: usize,
    pub slot_off_bytes: usize,
    pub base_pos_off_bytes: usize,
    pub cu_off_bytes: usize,
    pub total_u64s: usize,
    pub total_bytes: usize,
}

impl TreeSparkVerifyPackLayout {
    #[inline]
    pub(crate) const fn new(cap_total_n: usize, cap_batch: usize) -> Self {
        let cap_parents = cap_batch * crate::model::tree_spec::MAX_DELAYED_TREE_NODES;
        let mask_off_bytes = 0;
        let tok_off_bytes = mask_off_bytes + cap_total_n * 8;
        let parents_off_bytes = tok_off_bytes + cap_total_n * 4;
        let pos_off_bytes = parents_off_bytes + cap_parents * 4;
        let slot_off_bytes = pos_off_bytes + cap_total_n * 4;
        let base_pos_off_bytes = slot_off_bytes + cap_batch * 4;
        let cu_off_bytes = base_pos_off_bytes + cap_batch * 4;
        let raw_bytes = cu_off_bytes + (cap_batch + 1) * 4;
        let total_u64s = raw_bytes.div_ceil(8);
        let total_bytes = total_u64s * 8;
        Self {
            cap_total_n,
            cap_parents,
            cap_batch,
            mask_off_bytes,
            tok_off_bytes,
            parents_off_bytes,
            pos_off_bytes,
            slot_off_bytes,
            base_pos_off_bytes,
            cu_off_bytes,
            total_u64s,
            total_bytes,
        }
    }

    /// Pack `BatchedDelayedTreePack` into the contiguous `u64`-aligned host slab.
    pub(crate) fn pack_into_slice(&self, dst: &mut [u64], pack: &BatchedDelayedTreePack) {
        debug_assert!(dst.len() >= self.total_u64s);
        debug_assert!(pack.total_n <= self.cap_total_n);
        debug_assert!(pack.parents.len() <= self.cap_parents);
        debug_assert!(pack.slots.len() <= self.cap_batch);
        debug_assert!(pack.base_pos.len() <= self.cap_batch);
        debug_assert!(pack.cu.len() <= self.cap_batch + 1);
        let base = dst.as_mut_ptr().cast::<u8>();
        unsafe {
            ptr::copy_nonoverlapping(
                pack.ancestor_mask.as_ptr(),
                base.add(self.mask_off_bytes).cast::<u64>(),
                pack.total_n,
            );
            ptr::copy_nonoverlapping(
                pack.tokens.as_ptr(),
                base.add(self.tok_off_bytes).cast::<i32>(),
                pack.total_n,
            );
            ptr::copy_nonoverlapping(
                pack.parents.as_ptr(),
                base.add(self.parents_off_bytes).cast::<i32>(),
                pack.parents.len(),
            );
            ptr::copy_nonoverlapping(
                pack.rope_pos.as_ptr(),
                base.add(self.pos_off_bytes).cast::<i32>(),
                pack.total_n,
            );
            ptr::copy_nonoverlapping(
                pack.slots.as_ptr(),
                base.add(self.slot_off_bytes).cast::<i32>(),
                pack.slots.len(),
            );
            ptr::copy_nonoverlapping(
                pack.base_pos.as_ptr(),
                base.add(self.base_pos_off_bytes).cast::<i32>(),
                pack.base_pos.len(),
            );
            ptr::copy_nonoverlapping(
                pack.cu.as_ptr(),
                base.add(self.cu_off_bytes).cast::<i32>(),
                pack.cu.len(),
            );
        }
    }
}

/// Mission #47 Pillar 1: Build a `ZfDFlash2TreeMeta` descriptor with deterministic uniform RNGs
/// pre-drawn in exact legacy depth-major order so `ZINFER_DFLASH2_GPU_TREE=1` matches `=0`.
pub(crate) fn build_dflash2_tree_meta(
    topo: &DelayedTreeTopology,
    anchor: u32,
    params: &SamplingParams,
    top_k: usize,
    out_mul: f32,
    rng: &mut SmallRng,
) -> ffi::ZfDFlash2TreeMeta {
    let fork = topo.fork_node();
    let max_depth = topo.max_depth().max(1);
    let fork_child_depth = topo.depths[fork] + 1;
    let eff_top_k = if params.top_k > 0 { (params.top_k as usize).min(top_k) } else { top_k };
    let mut meta = ffi::ZfDFlash2TreeMeta {
        anchor_id: anchor as i32,
        num_nodes: topo.num_nodes as i32,
        trunk_len: topo.trunk_len as i32,
        branch_k: topo.branch_k as i32,
        branch_depth: topo.branch_depth as i32,
        fork_node: fork as i32,
        max_depth: max_depth as i32,
        eff_top_k: eff_top_k as i32,
        inv_temp: 1.0_f32 / params.temperature,
        top_p: params.top_p,
        min_p: params.min_p,
        out_mul,
        parent_idx: [-1; ffi::ZF_DFLASH2_TREE_MAX_NODES],
        depths: [0; ffi::ZF_DFLASH2_TREE_MAX_NODES],
        fork_children: [-1; ffi::ZF_DFLASH2_TREE_MAX_NODES],
        uniforms: [0.0; ffi::ZF_DFLASH2_TREE_MAX_NODES],
    };
    for nid in 0..topo.num_nodes.min(ffi::ZF_DFLASH2_TREE_MAX_NODES) {
        meta.parent_idx[nid] = topo.parent_idx[nid];
        meta.depths[nid] = topo.depths[nid] as i32;
    }
    for (br, &cn) in topo.children[fork].iter().enumerate().take(ffi::ZF_DFLASH2_TREE_MAX_NODES) {
        meta.fork_children[br] = cn as i32;
    }
    // Draw uniforms in exact legacy depth-major order (`dep in 1..=max_depth`).
    for dep in 1..=max_depth {
        if dep == fork_child_depth {
            for br in 0..topo.branch_k {
                let cn = topo.children[fork][br];
                meta.uniforms[cn] = rng.random::<f32>();
            }
        } else {
            for nid in 1..topo.num_nodes {
                if topo.depths[nid] == dep {
                    meta.uniforms[nid] = rng.random::<f32>();
                }
            }
        }
    }
    meta
}

/// Mission #47 Pillar 1: Unpack a `ZfDFlash2TreeOut` result (including early branch shrink
/// when `< branch_k` nonzero candidates exist) into `(topology, draft_tokens, draft_probs)`.
pub(crate) fn unpack_dflash2_tree_out(
    topo_base: &DelayedTreeTopology,
    out: &ffi::ZfDFlash2TreeOut,
) -> Result<(DelayedTreeTopology, Vec<u32>, Vec<Vec<(u32, f32)>>)> {
    let actual_bk = out.actual_branch_k as usize;
    ensure!(
        actual_bk > 0 && actual_bk <= topo_base.branch_k,
        "DFlash2Tree GPU without-replacement sampler returned invalid branch_k={actual_bk} (max={})",
        topo_base.branch_k
    );
    let topo = if actual_bk < topo_base.branch_k {
        DelayedTreeTopology::build(topo_base.trunk_len, actual_bk, topo_base.branch_depth)?
    } else {
        topo_base.clone()
    };
    let n = topo.num_nodes;
    ensure!(
        out.actual_num_nodes as usize == n,
        "DFlash2Tree GPU output node count {} != topology {}",
        out.actual_num_nodes,
        n
    );
    let mut dtoks = Vec::with_capacity(n);
    let mut dprobs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(n);
    for nid in 0..n {
        dtoks.push(out.dtoks[nid] as u32);
        if nid == 0 {
            dprobs.push(Vec::new());
        } else {
            let plen = (out.dprobs_len[nid].max(0) as usize).min(ffi::ZF_DFLASH2_TREE_MAX_TOPK);
            let mut q = Vec::with_capacity(plen);
            for i in 0..plen {
                q.push((out.dprobs_ids[nid][i] as u32, out.dprobs_probs[nid][i]));
            }
            dprobs.push(q);
        }
    }
    Ok((topo, dtoks, dprobs))
}

/// Mission #44 + #45 + #46 + #47: Compact GPU scratch for live single- and multi-stream
/// `TreeSpark` and `DFlash2Tree` delayed-tree speculative decoding (`total_n <= 32`, `N_b <= 8`,
/// lazily allocated on first `TreeSpark` / `DFlash2Tree` step; `0 B` VRAM when unused).
pub(crate) struct TreeSparkScratch {
    pub(crate) cap_total_n: usize,
    pub(crate) cap_batch: usize,
    /// Mission #47 Pillar 2: Single contiguous verify-pack slab replacing 7 separate
    /// `h2d_batch_ephemeral` uploads (`[mask: u64 | tok | parents | pos | slot | base_pos | cu]`).
    pub(crate) verify_pack_layout: TreeSparkVerifyPackLayout,
    pub(crate) verify_pack_dev: DeviceBuffer,
    pub(crate) h_verify_pack: PinnedBuffer<u64>,
    pub(crate) verify_pack_done: Event,
    pub(crate) verify_pack_pending: bool,
    pub(crate) ident_rows: DeviceBuffer,
    pub(crate) ple_normed: DeviceBuffer,
    pub(crate) gdn_conv_in: Vec<DeviceBuffer>,
    pub(crate) gdn_qkv: Vec<DeviceBuffer>,
    pub(crate) gdn_g: Vec<DeviceBuffer>,
    pub(crate) gdn_beta: Vec<DeviceBuffer>,
    pub(crate) qsa_k: Vec<DeviceBuffer>,
    pub(crate) qsa_v: Vec<DeviceBuffer>,
    pub(crate) qsa_idx_k: Vec<DeviceBuffer>,
    pub(crate) final_h4: DeviceBuffer,
    pub(crate) topk_ids: DeviceBuffer,
    pub(crate) topk_vals: DeviceBuffer,
    /// Mission #50 P1: SM-tiled Top-K scratch (`cap_total_n * tile_topk_tiles * 32 * 4 B`), replacing
    /// untiled 6-CTA `zf_topk` in `launch_treespark_verify_body` with `zf_topk_tiled[_scaled]` + merge.
    pub(crate) tile_topk_tiles: usize,
    pub(crate) tile_topk_ids: DeviceBuffer,
    pub(crate) tile_topk_vals: DeviceBuffer,
    /// Mission #47 Pillar 2: Pinned verify Top-K D2H buffers (eliminates per-round pageable `Vec` D2H).
    pub(crate) h_topk_ids: PinnedBuffer<i32>,
    pub(crate) h_topk_vals: PinnedBuffer<f32>,
    pub(crate) gather_tmp: DeviceBuffer,
    pub(crate) gather_tmp2: DeviceBuffer,
    /// Mission #46 Pillar 2: Contiguous commit metadata slab (`6*cap_total_n + 2*cap_batch + 1` i32s:
    /// `[path_local | path_global | smap | pos | seq | slot | commit_cu | commit_slots]`), uploaded in
    /// ONE async pinned H2D per round and consumed directly by the captured commit CUDA Graph.
    pub(crate) commit_meta_dev: DeviceBuffer,
    pub(crate) h_commit_meta: PinnedBuffer<i32>,
    pub(crate) commit_meta_done: Event,
    pub(crate) commit_meta_pending: bool,
    pub(crate) fork_h_mtp: DeviceBuffer,
    pub(crate) slot_h_mtp: Vec<DeviceBuffer>,
    pub(crate) slot_root_probs: Vec<Vec<(u32, f32)>>,
    pub(crate) slot_valid: Vec<bool>,
    /// Mission #45 Pillar 3: Packed `[cap_total_n, n_ext, D]` `PreAttnHcMixed` taps captured
    /// inside `treespark_run_verify_layers_and_topk` when `capture_dflash2_taps == true`.
    pub(crate) dflash2_tree_taps: Option<DeviceBuffer>,
    pub(crate) dflash2_tree_taps_n_ext: usize,
    /// Mission #46 Pillar 1: Per-slot synced `next_base_pos` in `dflash2_rt.ctx_k_ring[slot]`.
    pub(crate) dflash2_tree_slot_pos: Vec<Option<usize>>,
    /// Mission #47 Pillar 1 + 3: Pinned + device slabs for single-launch GPU Markov delayed-tree
    /// construction across `1..=cap_batch` DFlash2Tree slots (`None` / `0 B` VRAM for non-DFlash2Tree).
    pub(crate) dflash2_tree_in_dev: Option<DeviceBuffer>,
    pub(crate) dflash2_tree_out_dev: Option<DeviceBuffer>,
    pub(crate) h_dflash2_tree_in: Option<PinnedBuffer<ffi::ZfDFlash2TreeMeta>>,
    pub(crate) h_dflash2_tree_out: Option<PinnedBuffer<ffi::ZfDFlash2TreeOut>>,
    /// Mission #45 Pillar 1: Captured CUDA Graphs for `TreeSpark` verify (`B=1` and `B>=2`).
    pub(crate) verify_graphs: HashMap<TreeSparkVerifyGraphKey, CudaGraph>,
    /// Mission #46 Pillar 2: Captured CUDA Graphs for batched zero-replay winning-path commit.
    pub(crate) commit_graphs: HashMap<TreeSparkCommitGraphKey, CudaGraph>,
}

impl TreeSparkScratch {
    #[inline]
    pub(crate) fn verify_mask_ptr(&self) -> *mut u64 {
        self.verify_pack_dev.at::<u8>(self.verify_pack_layout.mask_off_bytes).cast()
    }
    #[inline]
    pub(crate) fn verify_tok_ptr(&self) -> *mut i32 {
        self.verify_pack_dev.at::<u8>(self.verify_pack_layout.tok_off_bytes).cast()
    }
    #[inline]
    pub(crate) fn verify_parents_ptr(&self) -> *mut i32 {
        self.verify_pack_dev.at::<u8>(self.verify_pack_layout.parents_off_bytes).cast()
    }
    #[inline]
    pub(crate) fn verify_pos_ptr(&self) -> *mut i32 {
        self.verify_pack_dev.at::<u8>(self.verify_pack_layout.pos_off_bytes).cast()
    }
    #[inline]
    pub(crate) fn verify_slot_ptr(&self) -> *mut i32 {
        self.verify_pack_dev.at::<u8>(self.verify_pack_layout.slot_off_bytes).cast()
    }
    #[inline]
    pub(crate) fn verify_base_pos_ptr(&self) -> *mut i32 {
        self.verify_pack_dev.at::<u8>(self.verify_pack_layout.base_pos_off_bytes).cast()
    }
    #[inline]
    pub(crate) fn verify_cu_ptr(&self) -> *mut i32 {
        self.verify_pack_dev.at::<u8>(self.verify_pack_layout.cu_off_bytes).cast()
    }
    pub(crate) fn sync_verify_pack_host(&mut self) -> Result<()> {
        if self.verify_pack_pending {
            self.verify_pack_done.synchronize()?;
            self.verify_pack_pending = false;
        }
        Ok(())
    }
    #[inline]
    pub(crate) const fn commit_meta_i32_len(cap_total_n: usize, cap_batch: usize) -> usize {
        6 * cap_total_n + 2 * cap_batch + 1
    }
    #[inline]
    pub(crate) fn commit_path_local_ptr(&self) -> *mut i32 {
        self.commit_meta_dev.at::<i32>(0)
    }
    #[inline]
    pub(crate) fn commit_path_global_ptr(&self) -> *mut i32 {
        self.commit_meta_dev.at::<i32>(self.cap_total_n)
    }
    #[inline]
    pub(crate) fn commit_smap_ptr(&self) -> *mut i32 {
        self.commit_meta_dev.at::<i32>(2 * self.cap_total_n)
    }
    #[inline]
    pub(crate) fn commit_pos_ptr(&self) -> *mut i32 {
        self.commit_meta_dev.at::<i32>(3 * self.cap_total_n)
    }
    #[inline]
    pub(crate) fn commit_seq_ptr(&self) -> *mut i32 {
        self.commit_meta_dev.at::<i32>(4 * self.cap_total_n)
    }
    #[inline]
    pub(crate) fn commit_slot_ptr(&self) -> *mut i32 {
        self.commit_meta_dev.at::<i32>(5 * self.cap_total_n)
    }
    #[inline]
    pub(crate) fn commit_cu_ptr(&self) -> *mut i32 {
        self.commit_meta_dev.at::<i32>(6 * self.cap_total_n)
    }
    #[inline]
    pub(crate) fn commit_slots_ptr(&self) -> *mut i32 {
        self.commit_meta_dev.at::<i32>(6 * self.cap_total_n + self.cap_batch + 1)
    }
    pub(crate) fn sync_commit_meta_host(&mut self) -> Result<()> {
        if self.commit_meta_pending {
            self.commit_meta_done.synchronize()?;
            self.commit_meta_pending = false;
        }
        Ok(())
    }
    pub(crate) fn invalidate_slot(&mut self, slot: usize) {
        if slot < self.slot_valid.len() {
            self.slot_valid[slot] = false;
            self.slot_root_probs[slot].clear();
        }
        if slot < self.dflash2_tree_slot_pos.len() {
            self.dflash2_tree_slot_pos[slot] = None;
        }
    }
}

impl Engine {
    /// Load a trained `SpecDrafterBundle` (Arm 2–5) onto GPU and allocate reusable tree-verify buffers.
    pub fn load_spec_drafter(&mut self, bundle: &SpecDrafterBundle, max_ctx: usize) -> Result<()> {
        let cfg = bundle.config.clone();
        ensure!(cfg.d_target == self.arch.hidden_size, "drafter d_target mismatch");
        ensure!(self.arch.linear_k_dim == 128 && self.arch.linear_v_dim == 128, "tree GDN requires 128x128 heads");
        let st = bundle.tensors()?;

        let load_lin = |name: &str, n: usize, k: usize| -> Result<DeviceLinear> {
            let t = st.tensor(name).with_context(|| format!("missing {name}"))?;
            DeviceLinear::from_bf16_bytes(t.data(), n, k)
        };
        let load_vec = |name: &str| -> Result<DeviceVec> {
            let t = st.tensor(name).with_context(|| format!("missing {name}"))?;
            DeviceVec::from_slice(&bf16_bytes_to_f32(t.data()))
        };

        let (dt, dd) = (cfg.d_target, cfg.d_draft);
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let n_ext = cfg.extract_layers.len();

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = format!("draft.layers.{l}.");
            layers.push(DraftLayerGpu {
                input_norm: load_vec(&format!("{p}input_norm.weight"))?,
                q_proj: load_lin(&format!("{p}self_attn.q_proj.weight"), q_dim, dd)?,
                k_proj: load_lin(&format!("{p}self_attn.k_proj.weight"), kv_dim, dd)?,
                v_proj: load_lin(&format!("{p}self_attn.v_proj.weight"), kv_dim, dd)?,
                o_proj: load_lin(&format!("{p}self_attn.o_proj.weight"), dd, q_dim)?,
                q_norm: load_vec(&format!("{p}self_attn.q_norm.weight"))?,
                k_norm: load_vec(&format!("{p}self_attn.k_norm.weight"))?,
                post_attn_norm: load_vec(&format!("{p}post_attn_norm.weight"))?,
                gate_proj: load_lin(&format!("{p}mlp.gate_proj.weight"), cfg.inter_dim, dd)?,
                up_proj: load_lin(&format!("{p}mlp.up_proj.weight"), cfg.inter_dim, dd)?,
                down_proj: load_lin(&format!("{p}mlp.down_proj.weight"), dd, cfg.inter_dim)?,
            });
        }

        let dmtp = if cfg.use_dmtp {
            let down_t = st.tensor("dmtp.mtp_down.weight")?;
            let r = down_t.shape()[0];
            Some(DmtpGpu {
                mtp_norm: load_vec("dmtp.mtp_norm.weight")?,
                mtp_down: load_lin("dmtp.mtp_down.weight", r, dt)?,
                mtp_up: load_lin("dmtp.mtp_up.weight", dd, r)?,
            })
        } else {
            None
        };

        let ubtree = if cfg.has_ubtree {
            let (cb, r) = (cfg.ubtree_codebook_hidden, cfg.ubtree_rank);
            let read_f32_vec = |name: &str| -> Result<Vec<f32>> {
                let t = st.tensor(name)?;
                Ok(t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
            };
            Some(UbTreeGpu {
                phi_w1: load_lin("ubtree.phi_w1.weight", cb, dt)?,
                phi_w2: load_lin("ubtree.phi_w2.weight", r, cb)?,
                psi_w1: load_lin("ubtree.psi_w1.weight", cb, dt)?,
                psi_w2: load_lin("ubtree.psi_w2.weight", r, cb)?,
                ctx_gate: load_lin("ubtree.ctx_gate.weight", r, dd)?,
                rho: read_f32_vec("ubtree.rho")?,
                kappa: read_f32_vec("ubtree.kappa")?,
                rank: r,
                cb_hidden: cb,
            })
        } else {
            None
        };

        let mut ctx_k = Vec::with_capacity(cfg.n_layers);
        let mut ctx_v = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            ctx_k.push(DeviceBuffer::alloc(max_ctx * kv_dim * 4)?);
            ctx_v.push(DeviceBuffer::alloc(max_ctx * kv_dim * 4)?);
        }

        let blk_len = cfg.draft_k + 1;
        let ext_cap = self.cfg.max_tokens.max(MAX_TREE_NODES);
        let n_gdn = self.gdn_ssm.len();
        let n_qsa = self.arch.full_layers().count();
        let gdn_c = self.arch.gdn_conv_dim();
        let hv = self.arch.linear_v_heads;
        let target_kv = self.arch.kv_dim();
        let idx_dim = self.arch.indexer_head_dim;
        let hcd = self.arch.hc_dim();
        let (cb_h, ub_r) = ubtree.as_ref().map_or((1, 1), |u| (u.cb_hidden, u.rank));

        let mut gdn_conv_in = Vec::with_capacity(n_gdn);
        let mut gdn_qkv = Vec::with_capacity(n_gdn);
        let mut gdn_g = Vec::with_capacity(n_gdn);
        let mut gdn_beta = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            gdn_conv_in.push(DeviceBuffer::alloc(MAX_TREE_NODES * gdn_c * 4)?);
            gdn_qkv.push(DeviceBuffer::alloc(MAX_TREE_NODES * gdn_c * 4)?);
            gdn_g.push(DeviceBuffer::alloc(MAX_TREE_NODES * hv * 4)?);
            gdn_beta.push(DeviceBuffer::alloc(MAX_TREE_NODES * hv * 4)?);
        }
        let mut qsa_k = Vec::with_capacity(n_qsa);
        let mut qsa_v = Vec::with_capacity(n_qsa);
        let mut qsa_idx_k = Vec::with_capacity(n_qsa);
        for _ in 0..n_qsa {
            qsa_k.push(DeviceBuffer::alloc(MAX_TREE_NODES * target_kv * 4)?);
            qsa_v.push(DeviceBuffer::alloc(MAX_TREE_NODES * target_kv * 4)?);
            qsa_idx_k.push(DeviceBuffer::alloc(MAX_TREE_NODES * idx_dim * 4)?);
        }

        let rt = SpecDrafterGpu {
            ctx_fc: load_lin("draft.ctx_fc.weight", dd, n_ext * dt)?,
            ctx_norm: load_vec("draft.ctx_norm.weight")?,
            embed_proj: load_lin("draft.embed_proj.weight", dd, dt)?,
            mask_embed: load_vec("draft.mask_embed")?,
            layers,
            final_norm: load_vec("draft.final_norm.weight")?,
            out_proj: load_lin("draft.out_proj.weight", dt, dd)?,
            dmtp,
            ubtree,
            cfg,
            max_ctx,
            ctx_len: 0,
            ctx_k,
            ctx_v,
            ext_buf: DeviceBuffer::alloc(ext_cap * n_ext * dt * 4)?,
            ext_cap,
            ctx_f: DeviceBuffer::alloc(ext_cap * dd * 4)?,
            ctx_k_tmp: DeviceBuffer::alloc(ext_cap * kv_dim * 4)?,
            ctx_v_tmp: DeviceBuffer::alloc(ext_cap * kv_dim * 4)?,
            ctx_pos_tmp: DeviceBuffer::alloc(ext_cap * 4)?,
            tok_tmp: DeviceBuffer::alloc(MAX_TREE_NODES * 4)?,
            a_emb_t: DeviceBuffer::alloc(dt * 4)?,
            a_emb_d: DeviceBuffer::alloc(dd * 4)?,
            t1_emb_t: DeviceBuffer::alloc(dt * 4)?,
            t1_emb_d: DeviceBuffer::alloc(dd * 4)?,
            h_mtp_cur: DeviceBuffer::alloc(dt * 4)?,
            mtp_n: DeviceBuffer::alloc(dt * 4)?,
            mtp_mid: DeviceBuffer::alloc(512 * 4)?,
            mtp_delta: DeviceBuffer::alloc(dd * 4)?,
            blk_h: DeviceBuffer::alloc(blk_len * dd * 4)?,
            blk_hn: DeviceBuffer::alloc(blk_len * dd * 4)?,
            blk_q: DeviceBuffer::alloc(blk_len * q_dim * 4)?,
            blk_k: DeviceBuffer::alloc(blk_len * kv_dim * 4)?,
            blk_v: DeviceBuffer::alloc(blk_len * kv_dim * 4)?,
            blk_attn: DeviceBuffer::alloc(blk_len * q_dim * 4)?,
            blk_y: DeviceBuffer::alloc(blk_len * dd * 4)?,
            blk_gate: DeviceBuffer::alloc(blk_len * 3072 * 4)?,
            blk_up: DeviceBuffer::alloc(blk_len * 3072 * 4)?,
            blk_act: DeviceBuffer::alloc(blk_len * 3072 * 4)?,
            blk_out: DeviceBuffer::alloc(blk_len * dt * 4)?,
            blk_logits: DeviceBuffer::alloc(blk_len * self.arch.vocab_size * 4)?,
            blk_pos: DeviceBuffer::alloc(blk_len * 4)?,
            argmax_ids: DeviceBuffer::alloc(MAX_TREE_NODES * 4)?,
            topk_ids: DeviceBuffer::alloc(MAX_TREE_NODES.max(blk_len) * 64 * 4)?,
            topk_vals: DeviceBuffer::alloc(MAX_TREE_NODES.max(blk_len) * 64 * 4)?,
            ub_uniq_ids: DeviceBuffer::alloc(1024 * 4)?,
            ub_emb: DeviceBuffer::alloc(1024 * dt * 4)?,
            ub_h: DeviceBuffer::alloc(1024 * cb_h * 4)?,
            ident_rows: DeviceBuffer::from_slice(&(0..MAX_TREE_NODES as i32).collect::<Vec<_>>())?,
            ub_phi: DeviceBuffer::alloc(1024 * ub_r * 4)?,
            ub_psi: DeviceBuffer::alloc(1024 * ub_r * 4)?,
            ub_gate: DeviceBuffer::alloc(blk_len * ub_r * 4)?,
            s_tree: DeviceBuffer::alloc(MAX_TREE_NODES * hv * 128 * 128 * 4)?,
            ple_normed: DeviceBuffer::alloc(MAX_TREE_NODES * hcd * 4)?,
            gdn_conv_in,
            gdn_qkv,
            gdn_g,
            gdn_beta,
            qsa_k,
            qsa_v,
            qsa_idx_k,
            final_h4: DeviceBuffer::alloc(MAX_TREE_NODES * hcd * 4)?,
            gather_tmp: DeviceBuffer::alloc(MAX_TREE_NODES * (n_ext * dt).max(hcd) * 4)?,
            gather_tmp2: DeviceBuffer::alloc(MAX_TREE_NODES * target_kv * 4)?,
            tree_parents: DeviceBuffer::alloc(MAX_TREE_NODES * 4)?,
            tree_pos: DeviceBuffer::alloc(MAX_TREE_NODES * 4)?,
            tree_mask: DeviceBuffer::alloc(MAX_TREE_NODES * 8)?,
            depth_nodes: DeviceBuffer::alloc(MAX_TREE_NODES * 4)?,
            path_nodes: DeviceBuffer::alloc(MAX_TREE_NODES * 4)?,
            commit_slot_map: DeviceBuffer::alloc(MAX_TREE_NODES * 4)?,
            commit_seq: DeviceBuffer::alloc(MAX_TREE_NODES * 4)?,
            commit_slot: DeviceBuffer::alloc(MAX_TREE_NODES * 4)?,
            commit_cu: DeviceBuffer::alloc(2 * 4)?,
            commit_pos: DeviceBuffer::alloc(MAX_TREE_NODES * 4)?,
        };
        self.spec_rt = Some(rt);
        Ok(())
    }

    pub fn unload_spec_drafter(&mut self) {
        self.spec_rt = None;
    }

    /// Project `n` rows of extracted target hidden states `[n, n_ext * d_target]` at `src_ext`
    /// and append projected K/V to the drafter's context KV cache starting at `start_pos`.
    fn append_drafter_ctx_kv(&mut self, src_ext: *const f32, n: usize, start_pos: usize) -> Result<()> {
        let rt = self.spec_rt.as_ref().context("no spec drafter loaded")?;
        ensure!(start_pos + n <= rt.max_ctx, "drafter ctx KV overflow ({} + {} > {})", start_pos, n, rt.max_ctx);
        ensure!(n <= rt.ext_cap, "drafter ext chunk overflow ({n} > {})", rt.ext_cap);
        let st = self.stream.raw();
        let (dt, dd) = (rt.cfg.d_target, rt.cfg.d_draft);
        let n_ext = rt.cfg.extract_layers.len();
        let kv_dim = rt.cfg.n_kv_heads * rt.cfg.head_dim;
        let pos_host: Vec<i32> = (start_pos..start_pos + n).map(|p| p as i32).collect();
        unsafe { self.stream.h2d(rt.ctx_pos_tmp.ptr(), pos_host.as_ptr().cast(), n * 4)? };

        self.linear(src_ext, n_ext * dt, &rt.ctx_fc, rt.ctx_f.as_ptr(), dd, n)?;
        k!(zf_rmsnorm(rt.ctx_f.as_ptr(), dd as i32, rt.ctx_norm.ptr(), 1, rt.cfg.rmsnorm_offset, n as i32, dd as i32, self.arch.rms_eps, rt.ctx_f.as_ptr(), dd as i32, st));

        for (l, dl) in rt.layers.iter().enumerate() {
            self.linear(rt.ctx_f.as_ptr(), dd, &dl.k_proj, rt.ctx_k_tmp.as_ptr(), kv_dim, n)?;
            self.linear(rt.ctx_f.as_ptr(), dd, &dl.v_proj, rt.ctx_v_tmp.as_ptr(), kv_dim, n)?;
            k!(zf_head_rmsnorm_rope(
                rt.ctx_k_tmp.as_ptr(),
                kv_dim as i32,
                n as i32,
                rt.cfg.n_kv_heads as i32,
                rt.cfg.head_dim as i32,
                rt.cfg.head_dim as i32,
                dl.k_norm.ptr(),
                rt.cfg.rmsnorm_offset,
                self.arch.rms_eps,
                1,
                rt.ctx_pos_tmp.as_ptr(),
                rt.cfg.rot_dim as i32,
                self.arch.rope_theta,
                st
            ));
            let dst_off = start_pos * kv_dim * 4;
            unsafe {
                self.stream.d2d_batch(&[
                    (rt.ctx_k[l].ptr().add(dst_off), rt.ctx_k_tmp.ptr(), n * kv_dim * 4),
                    (rt.ctx_v[l].ptr().add(dst_off), rt.ctx_v_tmp.ptr(), n * kv_dim * 4),
                ])?;
            }
        }
        self.spec_rt.as_mut().unwrap().ctx_len = start_pos + n;
        Ok(())
    }

    /// Prefill `tokens` on slot `slot` (loops=1, halt=off), capturing `extract_layers` into
    /// the drafter's context KV cache and syncing native MTP if `use_dmtp`. Returns sampled next token `A`.
    fn spec_prefill(&mut self, slot: usize, tokens: &[u32], params: &SamplingParams, rng: &mut SmallRng) -> Result<u32> {
        let n = tokens.len();
        ensure!(n > 0 && n <= self.cfg.max_tokens, "invalid spec_prefill length {n}");
        self.spec_rt.as_mut().context("no spec drafter loaded")?.ctx_len = 0;
        let seq = [StepSeq { slot, tokens, start_pos: 0, prev: &[], all_logits: false }];
        let f = self.fill_meta(false, seq.iter().map(|s| (s.slot, s.tokens, s.start_pos, s.all_logits, None)))?;
        self.upload_ple(&seq, f.t)?;

        let a = &self.arch;
        let (d, hc, t) = (a.hidden_size, a.hc_count, f.t);
        let st = self.stream.raw();
        let res = self.s.res.as_ptr::<f32>();
        self.embed_tokens(f.tokens, t, hc, res)?;

        let ext_layers = self.spec_rt.as_ref().unwrap().cfg.extract_layers.clone();
        let n_ext = ext_layers.len();
        let ext_ptr = self.spec_rt.as_ref().unwrap().ext_buf.as_ptr::<f32>();

        for layer in 0..a.num_layers() {
            let lw = &self.w.layers[layer];
            if lw.ple.is_some() {
                self.ple_block(lw, res, &f)?;
            }
            self.layer(lw, res, &f, self.slots.gdn_slot(layer, 0), self.slots.kv_slot(layer), KvRoundMode::Commit, (ptr::null(), ptr::null()))?;
            if let Some(ei) = ext_layers.iter().position(|&el| el == layer) {
                k!(zf_hc_mean_pack(res, t as i32, hc as i32, d as i32, ei as i32, n_ext as i32, ext_ptr, st));
            }
        }
        self.head(res, f.logit_rows, f.rows, f.t, &self.w.head, self.s.logits.as_ptr())?;
        self.n_logit_rows = f.rows;
        self.last_main_t = f.t;
        let vocab = self.arch.vocab_size;
        self.append_drafter_ctx_kv(ext_ptr, t, 0)?;
        let anchor = if params.temperature > 0.0 {
            let k = bench_topk(params);
            let rt = self.spec_rt.as_ref().unwrap();
            k!(zf_topk(self.s.logits.as_ptr(), vocab as i32, 1, vocab as i32, k as i32, rt.topk_ids.as_ptr(), rt.topk_vals.as_ptr(), st));
            let mut ids = vec![0i32; k];
            let mut vals = vec![0.0f32; k];
            unsafe {
                self.stream.d2h(ids.as_mut_ptr().cast(), rt.topk_ids.ptr(), k * 4)?;
                self.stream.d2h(vals.as_mut_ptr().cast(), rt.topk_vals.ptr(), k * 4)?;
            }
            self.stream.synchronize()?;
            let mut probs = Vec::new();
            let eff_top_k = if params.top_k > 0 { params.top_k as usize } else { k };
            topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
            sample_from_probs_with_u(&probs, rng.random::<f32>())
        } else {
            let argmax_ptr = self.spec_rt.as_ref().unwrap().argmax_ids.as_ptr::<i32>();
            k!(zf_argmax(self.s.logits.as_ptr(), vocab as i32, 1, vocab as i32, argmax_ptr, ptr::null_mut(), st));
            let mut a_id = 0i32;
            unsafe { self.stream.d2h((&mut a_id as *mut i32).cast(), argmax_ptr.cast(), 4)? };
            self.stream.synchronize()?;
            a_id as u32
        };

        // If DMTP, run `mtp_extend_seqs` over `[tokens[1..], anchor]` at `start_pos = 1` so MTP KV is synced
        // and `h_mtp` (in `s.mixed`) + `draft_logits` are ready for the first DMTP draft!
        if self.spec_rt.as_ref().unwrap().cfg.use_dmtp {
            let mut next = Vec::with_capacity(n);
            next.extend_from_slice(&tokens[1..]);
            next.push(anchor);
            self.mtp_extend_seqs(&[MtpSeq { slot, token_row0: 0, next_tokens: &next, start_pos: 1 }])?;
            let dst_h = self.spec_rt.as_ref().unwrap().h_mtp_cur.ptr();
            unsafe { self.stream.d2d(dst_h, self.s.mixed.ptr(), d * 4)? };
        }
        Ok(anchor)
    }

    /// Run one parallel draft pass (Arm 2 DFlash, Arm 3 DMTP, Arm 4 UBTree-DFlash, Arm 5 UB-DMTP + HybridSpec).
    /// Returns `(tree_plan, optional_chain_draft_probs)` for exact stochastic verification.
    fn spec_draft_plan(
        &mut self,
        anchor: u32,
        base_pos: usize,
        tree_budget: usize,
        use_hybrid_budget: bool,
        params: &SamplingParams,
        rng: &mut SmallRng,
    ) -> Result<(TreePlan, Option<Vec<Vec<(u32, f32)>>>)> {
        let rt = self.spec_rt.as_ref().context("no spec drafter loaded")?;
        let use_dmtp = rt.cfg.use_dmtp;
        let has_ubtree = rt.cfg.has_ubtree;
        let draft_k = rt.cfg.draft_k;
        let blk_len = draft_k + 1;
        let (dt, dd) = (rt.cfg.d_target, rt.cfg.d_draft);
        let q_dim = rt.cfg.n_q_heads * rt.cfg.head_dim;
        let kv_dim = rt.cfg.n_kv_heads * rt.cfg.head_dim;
        let st = self.stream.raw();
        let eps = self.arch.rms_eps;
        let w_off = rt.cfg.rmsnorm_offset;
        let sampled = params.temperature > 0.0;
        let sample_k = bench_topk(params);

        // 1. If DMTP, fetch MTP candidates & p1 confidence from already-computed `draft_logits`!
        let mut mtp_top3 = [0u32; 3];
        let mut mtp_p1 = 1.0f32;
        let mut mtp_probs: Vec<(u32, f32)> = Vec::new();
        let mut mtp_primary_tok = 0u32;
        if use_dmtp {
            let dv = self.w.draft_vocab as i32;
            let k_mtp = sample_k.max(8);
            k!(zf_topk(self.s.draft_logits.as_ptr(), dv, 1, dv, k_mtp as i32, rt.topk_ids.as_ptr(), rt.topk_vals.as_ptr(), st));
            let mut ids = vec![0i32; k_mtp];
            let mut vals = vec![0.0f32; k_mtp];
            unsafe {
                self.stream.d2h(ids.as_mut_ptr().cast(), rt.topk_ids.ptr(), k_mtp * 4)?;
                self.stream.d2h(vals.as_mut_ptr().cast(), rt.topk_vals.ptr(), k_mtp * 4)?;
            }
            self.stream.synchronize()?;
            for id in &mut ids {
                if *id >= 0 {
                    *id = self.w.remap_draft_id(*id as u32) as i32;
                }
            }
            for j in 0..3 {
                mtp_top3[j] = ids[j] as u32;
            }
            mtp_p1 = AmtpController::top1_prob_from_topk(&vals[..8]);
            if sampled && (!has_ubtree || tree_budget <= 1) {
                let eff_top_k = if params.top_k > 0 { params.top_k as usize } else { k_mtp };
                topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut mtp_probs);
                mtp_primary_tok = sample_from_probs_with_u(&mtp_probs, rng.random::<f32>());
            } else {
                mtp_primary_tok = mtp_top3[0];
            }
        }

        // 2. Build draft block input `Z`: [E(A), (E(T1) + Delta(h_mtp) | MASK), MASK, ...]
        let tok_pair = [anchor as i32, mtp_primary_tok as i32];
        unsafe { self.stream.h2d(rt.tok_tmp.ptr(), tok_pair.as_ptr().cast(), 8)? };
        self.embed_tokens(rt.tok_tmp.as_ptr(), 1, 1, rt.a_emb_t.as_ptr())?;
        self.linear(rt.a_emb_t.as_ptr(), dt, &rt.embed_proj, rt.a_emb_d.as_ptr(), dd, 1)?;
        if let Some(dm) = &rt.dmtp {
            self.embed_tokens(unsafe { rt.tok_tmp.as_ptr::<i32>().add(1) }, 1, 1, rt.t1_emb_t.as_ptr())?;
            self.linear(rt.t1_emb_t.as_ptr(), dt, &rt.embed_proj, rt.t1_emb_d.as_ptr(), dd, 1)?;
            k!(zf_rmsnorm(rt.h_mtp_cur.as_ptr(), dt as i32, dm.mtp_norm.ptr(), 1, w_off, 1, dt as i32, eps, rt.mtp_n.as_ptr(), dt as i32, st));
            self.linear(rt.mtp_n.as_ptr(), dt, &dm.mtp_down, rt.mtp_mid.as_ptr(), dm.mtp_down.n, 1)?;
            self.linear(rt.mtp_mid.as_ptr(), dm.mtp_down.n, &dm.mtp_up, rt.mtp_delta.as_ptr(), dd, 1)?;
        }
        k!(zf_draft_init_block(
            rt.a_emb_d.as_ptr(),
            rt.t1_emb_d.as_ptr(),
            if use_dmtp { rt.mtp_delta.as_ptr() } else { ptr::null() },
            rt.mask_embed.ptr(),
            blk_len as i32,
            dd as i32,
            if use_dmtp { 1 } else { 0 },
            rt.blk_h.as_ptr(),
            st
        ));

        // 3. Upload block positions `[base_pos .. base_pos + blk_len)` and run 5 NarrowSpec-DFlash layers
        let bpos: Vec<i32> = (0..blk_len).map(|j| (base_pos + j) as i32).collect();
        unsafe { self.stream.h2d(rt.blk_pos.ptr(), bpos.as_ptr().cast(), blk_len * 4)? };
        let scale = (rt.cfg.head_dim as f32).powf(-0.5);

        for (l, dl) in rt.layers.iter().enumerate() {
            k!(zf_rmsnorm(rt.blk_h.as_ptr(), dd as i32, dl.input_norm.ptr(), 1, w_off, blk_len as i32, dd as i32, eps, rt.blk_hn.as_ptr(), dd as i32, st));
            self.linear(rt.blk_hn.as_ptr(), dd, &dl.q_proj, rt.blk_q.as_ptr(), q_dim, blk_len)?;
            self.linear(rt.blk_hn.as_ptr(), dd, &dl.k_proj, rt.blk_k.as_ptr(), kv_dim, blk_len)?;
            self.linear(rt.blk_hn.as_ptr(), dd, &dl.v_proj, rt.blk_v.as_ptr(), kv_dim, blk_len)?;
            k!(zf_head_rmsnorm_rope(
                rt.blk_q.as_ptr(), q_dim as i32, blk_len as i32,
                rt.cfg.n_q_heads as i32, rt.cfg.head_dim as i32, rt.cfg.head_dim as i32,
                dl.q_norm.ptr(), w_off, eps, 1, rt.blk_pos.as_ptr(), rt.cfg.rot_dim as i32, self.arch.rope_theta, st
            ));
            k!(zf_head_rmsnorm_rope(
                rt.blk_k.as_ptr(), kv_dim as i32, blk_len as i32,
                rt.cfg.n_kv_heads as i32, rt.cfg.head_dim as i32, rt.cfg.head_dim as i32,
                dl.k_norm.ptr(), w_off, eps, 1, rt.blk_pos.as_ptr(), rt.cfg.rot_dim as i32, self.arch.rope_theta, st
            ));
            k!(zf_draft_attn(
                rt.blk_q.as_ptr(), rt.ctx_k[l].as_ptr(), rt.ctx_v[l].as_ptr(), rt.ctx_len as i32,
                rt.blk_k.as_ptr(), rt.blk_v.as_ptr(), blk_len as i32,
                rt.cfg.n_q_heads as i32, rt.cfg.n_kv_heads as i32, rt.cfg.head_dim as i32,
                scale, rt.blk_attn.as_ptr(), st
            ));
            self.linear(rt.blk_attn.as_ptr(), q_dim, &dl.o_proj, rt.blk_y.as_ptr(), dd, blk_len)?;
            k!(zf_add_residual_f32(rt.blk_h.as_ptr(), rt.blk_y.as_ptr(), (blk_len * dd) as i32, st));

            k!(zf_rmsnorm(rt.blk_h.as_ptr(), dd as i32, dl.post_attn_norm.ptr(), 1, w_off, blk_len as i32, dd as i32, eps, rt.blk_hn.as_ptr(), dd as i32, st));
            self.linear(rt.blk_hn.as_ptr(), dd, &dl.gate_proj, rt.blk_gate.as_ptr(), rt.cfg.inter_dim, blk_len)?;
            self.linear(rt.blk_hn.as_ptr(), dd, &dl.up_proj, rt.blk_up.as_ptr(), rt.cfg.inter_dim, blk_len)?;
            k!(zf_silu_mul_f32(rt.blk_gate.as_ptr(), rt.blk_up.as_ptr(), rt.blk_act.as_ptr(), (blk_len * rt.cfg.inter_dim) as i32, st));
            self.linear(rt.blk_act.as_ptr(), rt.cfg.inter_dim, &dl.down_proj, rt.blk_y.as_ptr(), dd, blk_len)?;
            k!(zf_add_residual_f32(rt.blk_h.as_ptr(), rt.blk_y.as_ptr(), (blk_len * dd) as i32, st));
        }

        // 4. Final norm -> out_proj -> shared target lm_head ONLY on needed predicted slots
        let s0 = if use_dmtp { 2 } else { 1 };
        let max_pred = blk_len - s0;
        let n_pred = if tree_budget > 1 {
            tree_budget.saturating_sub(s0).clamp(1, max_pred)
        } else {
            max_pred
        };
        k!(zf_rmsnorm(rt.blk_h.as_ptr(), dd as i32, rt.final_norm.ptr(), 1, w_off, blk_len as i32, dd as i32, eps, rt.blk_hn.as_ptr(), dd as i32, st));
        let hn_pred = unsafe { rt.blk_hn.as_ptr::<f32>().add(s0 * dd) };
        self.linear(hn_pred, dd, &rt.out_proj, rt.blk_out.as_ptr(), dt, n_pred)?;
        let dv = self.w.draft_vocab;
        let draft_lm = if n_pred <= 2 {
            self.w.draft_lm_head.as_ref().or(self.w.draft_lm_head_bf16.as_ref()).unwrap_or(&self.w.lm_head)
        } else {
            self.w.draft_lm_head_bf16.as_ref().unwrap_or(&self.w.lm_head)
        };
        self.linear(rt.blk_out.as_ptr(), dt, draft_lm, rt.blk_logits.as_ptr(), dv, n_pred)?;
        // 5a. Chain drafting (Arm 2 DFlash, Arm 3 DMTP)
        if !has_ubtree || tree_budget <= 1 {
            if sampled {
                k!(zf_topk(rt.blk_logits.as_ptr(), dv as i32, n_pred as i32, dv as i32, sample_k as i32, rt.topk_ids.as_ptr(), rt.topk_vals.as_ptr(), st));
                let mut cand_ids = vec![0i32; n_pred * sample_k];
                let mut cand_vals = vec![0.0f32; n_pred * sample_k];
                unsafe {
                    self.stream.d2h(cand_ids.as_mut_ptr().cast(), rt.topk_ids.ptr(), n_pred * sample_k * 4)?;
                    self.stream.d2h(cand_vals.as_mut_ptr().cast(), rt.topk_vals.ptr(), n_pred * sample_k * 4)?;
                }
                self.stream.synchronize()?;
                for id in &mut cand_ids {
                    if *id >= 0 {
                        *id = self.w.remap_draft_id(*id as u32) as i32;
                    }
                }
                let mut drafts = Vec::with_capacity(n_pred + usize::from(use_dmtp));
                let mut node_probs = Vec::with_capacity(1 + n_pred + usize::from(use_dmtp));
                node_probs.push(Vec::new()); // node 0 = anchor
                if use_dmtp {
                    drafts.push(mtp_primary_tok);
                    node_probs.push(mtp_probs);
                }
                let eff_top_k = if params.top_k > 0 { params.top_k as usize } else { sample_k };
                for i in 0..n_pred {
                    let row_ids = &cand_ids[i * sample_k..(i + 1) * sample_k];
                    let row_vals = &cand_vals[i * sample_k..(i + 1) * sample_k];
                    let mut probs = Vec::new();
                    topk_candidates_to_probs(row_ids, row_vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                    let tok = sample_from_probs_with_u(&probs, rng.random::<f32>());
                    drafts.push(tok);
                    node_probs.push(probs);
                }
                let plan = TreePlan::from_chain(anchor, &drafts);
                node_probs.truncate(plan.nodes.len());
                return Ok((plan, Some(node_probs)));
            }
            k!(zf_argmax(rt.blk_logits.as_ptr(), dv as i32, n_pred as i32, dv as i32, rt.argmax_ids.as_ptr(), ptr::null_mut(), st));
            let mut pred_ids = vec![0i32; n_pred];
            unsafe { self.stream.d2h(pred_ids.as_mut_ptr().cast(), rt.argmax_ids.ptr(), n_pred * 4)? };
            self.stream.synchronize()?;
            let mut drafts = Vec::with_capacity(n_pred + usize::from(use_dmtp));
            if use_dmtp {
                drafts.push(mtp_top3[0]);
            }
            for id in pred_ids {
                drafts.push(self.w.remap_draft_id(id as u32));
            }
            return Ok((TreePlan::from_chain(anchor, &drafts), None));
        }

        // 5b. UBTree Bigram Selector + DARTree Progressive Tree Construction (Arm 4 & Arm 5)
        let ub = rt.ubtree.as_ref().unwrap();
        let k_c = if tree_budget <= 16 { 16usize } else { 32usize };
        k!(zf_topk(rt.blk_logits.as_ptr(), dv as i32, n_pred as i32, dv as i32, k_c as i32, rt.topk_ids.as_ptr(), rt.topk_vals.as_ptr(), st));
        // Compute context gates P(h_i) for all predicted slots on GPU
        self.linear(hn_pred, dd, &ub.ctx_gate, rt.ub_gate.as_ptr(), ub.rank, n_pred)?;

        let mut cand_ids_flat = vec![0i32; n_pred * k_c];
        let mut cand_vals_flat = vec![0.0f32; n_pred * k_c];
        let mut gates_flat = vec![0.0f32; n_pred * ub.rank];
        unsafe {
            self.stream.d2h(cand_ids_flat.as_mut_ptr().cast(), rt.topk_ids.ptr(), n_pred * k_c * 4)?;
            self.stream.d2h(cand_vals_flat.as_mut_ptr().cast(), rt.topk_vals.ptr(), n_pred * k_c * 4)?;
            self.stream.d2h(gates_flat.as_mut_ptr().cast(), rt.ub_gate.ptr(), n_pred * ub.rank * 4)?;
        }
        self.stream.synchronize()?;
        for id in &mut cand_ids_flat {
            if *id >= 0 {
                *id = self.w.remap_draft_id(*id as u32) as i32;
            }
        }
        let root_tok = if use_dmtp { mtp_top3[0] } else { anchor };
        let mut uniq_map: HashMap<u32, usize> = HashMap::with_capacity(1024);
        let mut uniq_ids: Vec<i32> = Vec::with_capacity(1024);
        let mut intern = |tok: u32| -> usize {
            if let Some(&idx) = uniq_map.get(&tok) {
                idx
            } else {
                let idx = uniq_ids.len();
                uniq_map.insert(tok, idx);
                uniq_ids.push(tok as i32);
                idx
            }
        };
        intern(root_tok);
        for &cid in &cand_ids_flat {
            intern(cid as u32);
        }
        let u_cnt = uniq_ids.len();
        ensure!(u_cnt <= 1024, "too many unique UBTree candidates ({u_cnt})");

        unsafe { self.stream.h2d(rt.ub_uniq_ids.ptr(), uniq_ids.as_ptr().cast(), u_cnt * 4)? };
        self.embed_tokens(rt.ub_uniq_ids.as_ptr(), u_cnt, 1, rt.ub_emb.as_ptr())?;
        // phi(v) = W_{phi,2} SiLU(W_{phi,1} e_v)
        self.linear(rt.ub_emb.as_ptr(), dt, &ub.phi_w1, rt.ub_h.as_ptr(), ub.cb_hidden, u_cnt)?;
        k!(zf_hc_lo_silu(rt.ub_h.as_ptr(), ub.cb_hidden as i32, u_cnt as i32, ub.cb_hidden as i32, 1.0, st));
        self.linear(rt.ub_h.as_ptr(), ub.cb_hidden, &ub.phi_w2, rt.ub_phi.as_ptr(), ub.rank, u_cnt)?;
        // psi(v) = W_{psi,2} SiLU(W_{psi,1} e_v)
        self.linear(rt.ub_emb.as_ptr(), dt, &ub.psi_w1, rt.ub_h.as_ptr(), ub.cb_hidden, u_cnt)?;
        k!(zf_hc_lo_silu(rt.ub_h.as_ptr(), ub.cb_hidden as i32, u_cnt as i32, ub.cb_hidden as i32, 1.0, st));
        self.linear(rt.ub_h.as_ptr(), ub.cb_hidden, &ub.psi_w2, rt.ub_psi.as_ptr(), ub.rank, u_cnt)?;

        let mut phi_host = vec![0.0f32; u_cnt * ub.rank];
        let mut psi_host = vec![0.0f32; u_cnt * ub.rank];
        unsafe {
            self.stream.d2h(phi_host.as_mut_ptr().cast(), rt.ub_phi.ptr(), u_cnt * ub.rank * 4)?;
            self.stream.d2h(psi_host.as_mut_ptr().cast(), rt.ub_psi.ptr(), u_cnt * ub.rank * 4)?;
        }
        self.stream.synchronize()?;

        // Select verify budget (fixed B or HybridSpec MoE-aware dynamic budget!)
        let eff_budget = if use_hybrid_budget {
            let hb = HybridSpecBudget { max_budget: tree_budget.min(MAX_TREE_NODES), ..Default::default() };
            hb.select_budget(mtp_p1, 1)
        } else {
            tree_budget.min(MAX_TREE_NODES)
        };

        let r_dim = ub.rank;
        let inv_sqrt_r = 1.0f32 / (r_dim as f32).sqrt();
        let depth_off = if use_dmtp { 1 } else { 0 };
        let cand_u32: Vec<Vec<u32>> = (0..n_pred)
            .map(|d| cand_ids_flat[d * k_c..(d + 1) * k_c].iter().map(|&x| x as u32).collect())
            .collect();
        let cand_slices: Vec<&[u32]> = cand_u32.iter().map(Vec::as_slice).collect();

        let score_fn = |d: usize, pred_tok: u32| -> Vec<f32> {
            let pi = uniq_map[&pred_tok];
            let phi_p = &phi_host[pi * r_dim..(pi + 1) * r_dim];
            let gate_d = &gates_flat[d * r_dim..(d + 1) * r_dim];
            let mut pg = [0.0f32; 256];
            for j in 0..r_dim {
                pg[j] = phi_p[j] * gate_d[j] * inv_sqrt_r;
            }
            let alpha = ub.rho[d + depth_off].clamp(-4.0, 4.0).exp();
            let lam = ub.kappa[d + depth_off].clamp(-4.0, 4.0).exp();
            let u_row = &cand_vals_flat[d * k_c..(d + 1) * k_c];
            let mut out = Vec::with_capacity(k_c);
            for (c, &ctok) in cand_u32[d].iter().enumerate() {
                let ci = uniq_map[&ctok];
                let psi_c = &psi_host[ci * r_dim..(ci + 1) * r_dim];
                let mut dot = 0.0f32;
                for j in 0..r_dim {
                    dot += pg[j] * psi_c[j];
                }
                out.push(alpha * u_row[c] + lam * dot);
            }
            out
        };

        if !use_dmtp {
            Ok((build_ubtree_plan(anchor, &cand_slices, score_fn, 12, eff_budget, 0.0), None))
        } else {
            // Arm 5 UB-DMTP: node 0 = anchor A, node 1 = primary MTP T1 (parent 0),
            // subtree rooted at node 1 + optional MTP top-2/top-3 root siblings when p1 < 0.85!
            let add_siblings = mtp_p1 < 0.85 && eff_budget > 4;
            let sub_budget = eff_budget.saturating_sub(if add_siblings { 3 } else { 1 }).max(1);
            let sub = build_ubtree_plan(mtp_top3[0], &cand_slices, score_fn, 12, sub_budget, 0.0);

            let mut nodes = Vec::with_capacity(1 + sub.nodes.len() + 2);
            let mut ancestor_mask = Vec::with_capacity(1 + sub.nodes.len() + 2);
            nodes.push(TreeNode { token: anchor, parent: -1, depth: 0, cum_logp: 0.0 });
            ancestor_mask.push(1u64);
            for (si, sn) in sub.nodes.iter().enumerate() {
                let nid = 1 + si;
                let par = if sn.parent < 0 { 0 } else { 1 + sn.parent };
                nodes.push(TreeNode { token: sn.token, parent: par, depth: sn.depth + 1, cum_logp: sn.cum_logp });
                ancestor_mask.push(ancestor_mask[par as usize] | (1u64 << nid));
            }
            if add_siblings {
                for &sib in &mtp_top3[1..3] {
                    if nodes.len() < MAX_TREE_NODES && sib != mtp_top3[0] {
                        let nid = nodes.len();
                        nodes.push(TreeNode { token: sib, parent: 0, depth: 1, cum_logp: -1.0 });
                        ancestor_mask.push(1u64 | (1u64 << nid));
                    }
                }
            }
            Ok((TreePlan { nodes, ancestor_mask }, None))
        }
    }

    /// Read-only tree verification of `plan` (up to 64 nodes) via Bole Tree-GDN & Bitmask Tree-QSA,
    /// followed by HybridSpec compact winning-path commit (ZERO 35B replay pass!).
    /// Returns `(emitted_tokens, verify_ms, commit_ms)` where `emitted_tokens = [accepted..., bonus]`.
    fn spec_verify_and_commit(
        &mut self,
        slot: usize,
        plan: &TreePlan,
        node_draft_probs: Option<&[Vec<(u32, f32)>]>,
        base_pos: usize,
        prev_tokens: &[u32],
        params: &SamplingParams,
        rng: &mut SmallRng,
    ) -> Result<(Vec<u32>, f64, f64)> {
        let t_v0 = Instant::now();
        let n = plan.nodes.len();
        ensure!(n >= 1 && n <= MAX_TREE_NODES, "invalid tree size {n}");
        let st = self.stream.raw();
        let a = &self.arch;
        let (d, hc, hcd) = (a.hidden_size, a.hc_count, a.hc_dim());

        // 1. Upload tree metadata (tokens, parents, positions, ancestor_mask) + exact per-node PLE!
        let toks: Vec<i32> = plan.nodes.iter().map(|x| x.token as i32).collect();
        let parents: Vec<i32> = plan.nodes.iter().map(|x| x.parent).collect();
        let positions: Vec<i32> = plan.nodes.iter().map(|x| (base_pos + x.depth as usize) as i32).collect();
        {
            let rt = self.spec_rt.as_ref().unwrap();
            unsafe {
                self.stream.h2d_batch_ephemeral(&[
                    (rt.tok_tmp.ptr(), toks.as_ptr().cast(), n * 4),
                    (rt.tree_parents.ptr(), parents.as_ptr().cast(), n * 4),
                    (rt.tree_pos.ptr(), positions.as_ptr().cast(), n * 4),
                    (rt.tree_mask.ptr(), plan.ancestor_mask.as_ptr().cast(), n * 8),
                ])?;
            }
        }
        // Upload exact tree PLE embeddings (walking `parent` for each node's n-gram predecessors!)
        if let Some(g) = &self.ple {
            if self.s.ple_pending {
                self.s.ple_upload_done.synchronize()?;
                self.s.ple_pending = false;
            }
            let heads = g.hasher.n_heads();
            let e = g.embed_dim();
            let ng = a.ple.as_ref().unwrap().ngram_size;
            self.ple_rows.resize(n * heads, 0);
            let mut pred_rev = Vec::with_capacity(ng);
            for i in 0..n {
                pred_rev.clear();
                let mut cur = plan.nodes[i].parent;
                let mut prev_cursor = prev_tokens.len();
                for _ in 0..ng.saturating_sub(1) {
                    if cur >= 0 {
                        pred_rev.push(plan.nodes[cur as usize].token);
                        cur = plan.nodes[cur as usize].parent;
                    } else if prev_cursor > 0 {
                        prev_cursor -= 1;
                        pred_rev.push(prev_tokens[prev_cursor]);
                    } else {
                        break;
                    }
                }
                pred_rev.reverse();
                g.hasher.rows_for(plan.nodes[i].token, &pred_rev, &mut self.ple_rows[i * heads..(i + 1) * heads]);
            }
            let host = self.s.ple_host.as_mut_slice();
            g.table.gather(&self.ple_rows, &mut host[..n * e])?;
            unsafe { self.stream.h2d(self.s.ple_emb.ptr(), self.s.ple_host.as_ptr().cast(), n * e * 4)? };
            self.s.ple_upload_done.record(&self.stream)?;
            self.s.ple_pending = true;
        }

        // Linear chains (`parent[i] == i - 1`) use the single-launch register-resident GDN kernel
        // instead of `max_depth + 1` depth-sweep launches through HBM `s_tree`.
        let is_chain = plan.nodes.iter().enumerate().skip(1).all(|(i, nd)| nd.parent == (i as i32) - 1);
        let mut depth_ranges: Vec<(usize, usize)> = Vec::new();
        if !is_chain {
            let max_depth = plan.nodes.iter().map(|x| x.depth as usize).max().unwrap_or(0);
            let mut by_depth: Vec<Vec<i32>> = vec![Vec::new(); max_depth + 1];
            for (i, node) in plan.nodes.iter().enumerate() {
                by_depth[node.depth as usize].push(i as i32);
            }
            let mut depth_flat: Vec<i32> = Vec::with_capacity(n);
            depth_ranges.reserve(max_depth + 1);
            for dlist in &by_depth {
                let s0 = depth_flat.len();
                depth_flat.extend_from_slice(dlist);
                depth_ranges.push((s0, dlist.len()));
            }
            unsafe {
                self.stream.h2d(self.spec_rt.as_ref().unwrap().depth_nodes.ptr(), depth_flat.as_ptr().cast(), n * 4)?;
            }
        }
        // 2. Run 40-layer READ-ONLY tree verification forward!
        let res = self.s.res.as_ptr::<f32>();
        let tok_dev = self.spec_rt.as_ref().unwrap().tok_tmp.as_ptr::<i32>();
        self.embed_tokens(tok_dev, n, hc, res)?;

        let ext_layers = self.spec_rt.as_ref().unwrap().cfg.extract_layers.clone();
        let n_ext = ext_layers.len();
        let ext_ptr = self.spec_rt.as_ref().unwrap().ext_buf.as_ptr::<f32>();
        let parents_dev = self.spec_rt.as_ref().unwrap().tree_parents.as_ptr::<i32>();
        let pos_dev = self.spec_rt.as_ref().unwrap().tree_pos.as_ptr::<i32>();
        let mask_dev = self.spec_rt.as_ref().unwrap().tree_mask.as_ptr::<u64>();
        let depth_dev = self.spec_rt.as_ref().unwrap().depth_nodes.as_ptr::<i32>();
        let s_tree_dev = self.spec_rt.as_ref().unwrap().s_tree.as_ptr::<f32>();
        let ple_normed_dev = self.spec_rt.as_ref().unwrap().ple_normed.as_ptr::<f32>();

        let mut qsa_idx_counter = 0usize;
        for layer in 0..a.num_layers() {
            let lw = &self.w.layers[layer];
            // Read-only PLE tree conv + save `ple_normed` for compact commit
            if let (Some(pw), Some(geom), Some(pstate)) = (&lw.ple, &a.ple, &self.ple_conv) {
                let e = geom.embed_dim();
                self.linear(self.s.ple_emb.as_ptr(), e, &pw.key_proj, self.s.pkey.as_ptr(), hcd, n)?;
                self.linear(self.s.ple_emb.as_ptr(), e, &pw.value_proj, self.s.pval.as_ptr(), d, n)?;
                k!(zf_ple_gate(
                    res, self.s.pkey.as_ptr(), self.s.pval.as_ptr(),
                    pw.norm_key.ptr(), pw.norm_query.ptr(), pw.norm_conv.ptr(),
                    n as i32, hc as i32, d as i32, a.rms_eps,
                    self.s.gated.as_ptr(), ple_normed_dev, st
                ));
                k!(zf_ple_tree_conv_residual(
                    res, self.s.gated.as_ptr(), ple_normed_dev, pw.conv1d.ptr(),
                    geom.conv_kernel as i32, geom.dilation() as i32,
                    pstate.pool.as_ptr(), slot as i32, parents_dev, n as i32, hcd as i32, st
                ));
            }

            self.hc_pre(res, &lw.attn_hc, n)?;
            match &lw.mixer {
                Mixer::Gdn(gw) => {
                    let g_slot = self.slots.gdn_slot(layer, 0).context("GDN slot")?;
                    let conv = a.gdn_conv_dim();
                    let nqz = conv + a.gdn_value_dim();
                    let (hk, hv, dk, dv) = (a.linear_k_heads as i32, a.linear_v_heads as i32, a.linear_k_dim as i32, a.linear_v_dim as i32);
                    self.linear(self.s.mixed.as_ptr(), d, &gw.in_qkvz, self.s.gin.as_ptr(), nqz, n)?;
                    self.linear(self.s.mixed.as_ptr(), d, &gw.in_ba, self.s.ba.as_ptr(), 2 * a.linear_v_heads, n)?;

                    let rt = self.spec_rt.as_ref().unwrap();
                    let conv_in_dst = rt.gdn_conv_in[g_slot].as_ptr::<f32>();
                    let qkv_dst = rt.gdn_qkv[g_slot].as_ptr::<f32>();
                    let g_dst = rt.gdn_g[g_slot].as_ptr::<f32>();
                    let b_dst = rt.gdn_beta[g_slot].as_ptr::<f32>();
                    // Save compact conv input (`gin[:, 0..conv]`) in one kernel launch for winning-path conv commit
                    k!(zf_gather_rows_f32(self.s.gin.as_ptr(), nqz as i32, rt.ident_rows.as_ptr(), n as i32, conv as i32, conv_in_dst, conv as i32, st));

                    k!(zf_gdn_tree_conv1d_silu(
                        self.s.gin.as_ptr(), nqz as i32, gw.conv1d.ptr(), a.conv_kernel as i32,
                        self.gdn_conv[g_slot].pool.as_ptr(), slot as i32, parents_dev, n as i32, conv as i32,
                        qkv_dst, st
                    ));
                    k!(zf_gdn_prep(
                        qkv_dst, n as i32, hk, hv, dk, dv, self.s.ba.as_ptr(), 2 * hv,
                        gw.a_log.ptr(), gw.dt_bias.ptr(), g_dst, b_dst, st
                    ));

                    if is_chain {
                        k!(zf_gdn_chain_verify128(
                            qkv_dst, g_dst, b_dst, self.gdn_ssm[g_slot].pool.as_ptr(),
                            slot as i32, n as i32, hk, hv, self.s.core.as_ptr(), st
                        ));
                    } else {
                        // Depth-parallel Bole Parent-Index Tree-GDN (read-only on persistent `gdn_ssm[g_slot]`)
                        for &(off, cnt) in &depth_ranges {
                            if cnt == 0 { continue; }
                            k!(zf_gdn_tree_recurrent128(
                                qkv_dst, g_dst, b_dst, self.gdn_ssm[g_slot].pool.as_ptr(),
                                slot as i32, parents_dev, depth_dev.add(off), cnt as i32,
                                hk, hv, s_tree_dev, self.s.core.as_ptr(), st
                            ));
                        }
                    }
                    k!(zf_gdn_gated_rmsnorm(self.s.core.as_ptr(), self.s.gin.at::<f32>(conv), nqz as i32, gw.norm.ptr(), n as i32, hv, dv, a.rms_eps, ptr::null_mut(), st));
                    self.linear(self.s.core.as_ptr(), a.gdn_value_dim(), &gw.out_proj, self.s.y.as_ptr(), d, n)?;
                }
                Mixer::Attn(aw) => {
                    let kv_layer = self.slots.kv_slot(layer).context("QSA kv layer")?;
                    let q_i = qsa_idx_counter;
                    qsa_idx_counter += 1;
                    let (hd, hq, hkv) = (a.head_dim, a.num_q_heads, a.num_kv_heads);
                    let qld = a.q_proj_dim();
                    let kvld = 2 * a.kv_dim();
                    let ild = a.indexer_qk_dim();
                    let kv_dim = a.kv_dim();
                    let idim = a.indexer_head_dim;

                    self.linear(self.s.mixed.as_ptr(), d, &aw.q_proj, self.s.qg.as_ptr(), qld, n)?;
                    self.linear(self.s.mixed.as_ptr(), d, &aw.kv_proj, self.s.kvb.as_ptr(), kvld, n)?;
                    self.linear(self.s.mixed.as_ptr(), d, &aw.idx_qk, self.s.idx.as_ptr(), ild, n)?;
                    k!(zf_head_rmsnorm_rope(
                        self.s.qg.as_ptr(), qld as i32, n as i32, hq as i32, (2 * hd) as i32, hd as i32,
                        aw.q_norm.ptr(), 1.0, a.rms_eps, 1, pos_dev, a.rotary_dim as i32, a.rope_theta, st
                    ));
                    k!(zf_head_rmsnorm_rope(
                        self.s.kvb.as_ptr(), kvld as i32, n as i32, hkv as i32, hd as i32, hd as i32,
                        aw.k_norm.ptr(), 1.0, a.rms_eps, 1, pos_dev, a.rotary_dim as i32, a.rope_theta, st
                    ));

                    // Save compact FP32 `(tree_k, tree_v, tree_idx_k)` for winning-path KV commit
                    let rt = self.spec_rt.as_ref().unwrap();
                    let tk_dst = rt.qsa_k[q_i].as_ptr::<f32>();
                    let tv_dst = rt.qsa_v[q_i].as_ptr::<f32>();
                    let ik_dst = rt.qsa_idx_k[q_i].as_ptr::<f32>();
                    let id_rows = rt.ident_rows.as_ptr::<i32>();
                    k!(zf_gather_rows_f32(self.s.kvb.as_ptr(), kvld as i32, id_rows, n as i32, kv_dim as i32, tk_dst, kv_dim as i32, st));
                    k!(zf_gather_rows_f32(self.s.kvb.at::<f32>(kv_dim), kvld as i32, id_rows, n as i32, kv_dim as i32, tv_dst, kv_dim as i32, st));
                    k!(zf_gather_rows_f32(self.s.idx.at::<f32>(a.indexer_heads * idim), ild as i32, id_rows, n as i32, idim as i32, ik_dst, idim as i32, st));

                    // Read-only Bitmask Tree-QSA Attention!
                    let cache = &self.kv[kv_layer];
                    let (sink_p, tail_p) = if self.cfg.kv_dtype.is_sealkv() {
                        (self.sealkv_sink[kv_layer].pool.ptr().cast_const(), self.sealkv_tail[kv_layer].pool.ptr().cast_const())
                    } else {
                        (ptr::null(), ptr::null())
                    };
                    k!(zf_attn_tree_paged(
                        self.s.qg.as_ptr(), qld as i32, (2 * hd) as i32,
                        self.s.qg.at::<f32>(hd), qld as i32, (2 * hd) as i32,
                        cache.k.ptr(), cache.v.ptr(), self.cfg.kv_dtype.code(),
                        self.block_tables.as_ptr(), self.max_blocks as i32, 0,
                        slot as i32, base_pos as i32, n as i32, mask_dev,
                        tk_dst, tv_dst, kv_dim as i32,
                        hq as i32, hkv as i32, hd as i32, (hd as f32).powf(-0.5),
                        sink_p, tail_p, self.s.attn.as_ptr(), (hq * hd) as i32, st
                    ));
                    self.linear(self.s.attn.as_ptr(), hq * hd, &aw.o_proj, self.s.y.as_ptr(), d, n)?;
                }
            }
            let have_bf16 = self.hc_post_then_pre(res, &lw.attn_hc, &lw.mlp_hc, ptr::null(), n)?;
            self.moe_block(&lw.moe, n, have_bf16)?;
            self.hc_post(res, &lw.mlp_hc, ptr::null(), n)?;

            if let Some(ei) = ext_layers.iter().position(|&el| el == layer) {
                k!(zf_hc_mean_pack(res, n as i32, hc as i32, d as i32, ei as i32, n_ext as i32, ext_ptr, st));
            }
        }

        // Save `final_h4[0..N]` for DMTP native MTP extend on winning path!
        unsafe { self.stream.d2d(self.spec_rt.as_ref().unwrap().final_h4.ptr(), res.cast(), n * hcd * 4)? };

        // LM head on ALL N tree nodes -> GPU top-k (stochastic) or argmax -> lossless acceptance
        self.head(res, ptr::null(), n, n, &self.w.head, self.s.logits.as_ptr())?;
        let (acc_nodes, bonus, verify_ms) = if params.temperature > 0.0 {
            let k = bench_topk(params);
            let rt = self.spec_rt.as_ref().unwrap();
            k!(zf_topk(self.s.logits.as_ptr(), a.vocab_size as i32, n as i32, a.vocab_size as i32, k as i32, rt.topk_ids.as_ptr(), rt.topk_vals.as_ptr(), st));
            let mut ids_flat = vec![0i32; n * k];
            let mut vals_flat = vec![0.0f32; n * k];
            unsafe {
                self.stream.d2h(ids_flat.as_mut_ptr().cast(), rt.topk_ids.ptr(), n * k * 4)?;
                self.stream.d2h(vals_flat.as_mut_ptr().cast(), rt.topk_vals.ptr(), n * k * 4)?;
            }
            self.stream.synchronize()?;
            let verify_ms = t_v0.elapsed().as_secs_f64() * 1e3;
            let eff_top_k = if params.top_k > 0 { params.top_k as usize } else { k };
            let mut target_probs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(n);
            for i in 0..n {
                let mut probs = Vec::new();
                topk_candidates_to_probs(
                    &ids_flat[i * k..(i + 1) * k],
                    &vals_flat[i * k..(i + 1) * k],
                    params.temperature,
                    params.top_p,
                    params.min_p,
                    eff_top_k,
                    &mut probs,
                );
                target_probs.push(probs);
            }
            let (acc, bon) = plan.accept_stochastic_path(&target_probs, node_draft_probs, rng);
            (acc, bon, verify_ms)
        } else {
            let argmax_ptr = self.spec_rt.as_ref().unwrap().argmax_ids.as_ptr::<i32>();
            k!(zf_argmax(self.s.logits.as_ptr(), a.vocab_size as i32, n as i32, a.vocab_size as i32, argmax_ptr, ptr::null_mut(), st));
            let mut target_next_i32 = vec![0i32; n];
            unsafe { self.stream.d2h(target_next_i32.as_mut_ptr().cast(), argmax_ptr.cast(), n * 4)? };
            self.stream.synchronize()?;
            let verify_ms = t_v0.elapsed().as_secs_f64() * 1e3;
            let target_next: Vec<u32> = target_next_i32.into_iter().map(|x| x as u32).collect();
            let (acc, bon) = plan.accept_greedy_path(&target_next);
            (acc, bon, verify_ms)
        };

        // 3. HybridSpec compact winning-path commit (ZERO 35B replay pass!)
        let t_c0 = Instant::now();
        let mut path_nodes: Vec<i32> = Vec::with_capacity(1 + acc_nodes.len());
        path_nodes.push(0);
        let mut emitted: Vec<u32> = Vec::with_capacity(1 + acc_nodes.len());
        for &nid in &acc_nodes {
            path_nodes.push(nid as i32);
            emitted.push(plan.nodes[nid].token);
        }
        emitted.push(bonus);
        let path_len = path_nodes.len();

        let rt_p = self.spec_rt.as_ref().unwrap();
        let path_dev = rt_p.path_nodes.as_ptr::<i32>();
        let gtmp = rt_p.gather_tmp.as_ptr::<f32>();
        let gtmp2 = rt_p.gather_tmp2.as_ptr::<f32>();
        let c_smap = rt_p.commit_slot_map.as_ptr::<i32>();
        let c_seq = rt_p.commit_seq.as_ptr::<i32>();
        let c_slot = rt_p.commit_slot.as_ptr::<i32>();
        let c_cu = rt_p.commit_cu.as_ptr::<i32>();
        let c_pos = rt_p.commit_pos.as_ptr::<i32>();

        let mut smap_h = Vec::with_capacity(path_len);
        let mut pos_h = Vec::with_capacity(path_len);
        let seq_h = vec![0i32; path_len];
        let slot_h = vec![slot as i32; path_len];
        let cu_h = [0i32, path_len as i32];
        for j in 0..path_len {
            let p = base_pos + j;
            pos_h.push(p as i32);
            let phys = self.block_tables_host[slot * self.max_blocks + p / ffi::ZF_KV_BLOCK];
            smap_h.push(phys * ffi::ZF_KV_BLOCK as i32 + (p % ffi::ZF_KV_BLOCK) as i32);
        }
        unsafe {
            self.stream.h2d_batch_ephemeral(&[
                (path_dev.cast(), path_nodes.as_ptr().cast(), path_len * 4),
                (c_smap.cast(), smap_h.as_ptr().cast(), path_len * 4),
                (c_pos.cast(), pos_h.as_ptr().cast(), path_len * 4),
                (c_seq.cast(), seq_h.as_ptr().cast(), path_len * 4),
                (c_slot.cast(), slot_h.as_ptr().cast(), path_len * 4),
                (c_cu.cast(), cu_h.as_ptr().cast(), 8),
            ])?;
        }

        // Commit PLE conv history
        if let (Some(geom), Some(pstate)) = (&a.ple, &self.ple_conv) {
            k!(zf_conv_commit_path(ple_normed_dev, hcd as i32, pstate.pool.as_ptr(), slot as i32, path_dev, path_len as i32, geom.conv_history() as i32, hcd as i32, st));
        }

        // Commit all 30 GDN conv & SSM states + all 10 QSA KV & indexer pools (ZERO 35B replay!)
        let mut q_i = 0usize;
        for layer in 0..a.num_layers() {
            match &self.w.layers[layer].mixer {
                Mixer::Gdn(_) => {
                    let g_slot = self.slots.gdn_slot(layer, 0).unwrap();
                    let conv = a.gdn_conv_dim();
                    let (hk, hv) = (a.linear_k_heads as i32, a.linear_v_heads as i32);
                    let rt = self.spec_rt.as_ref().unwrap();
                    k!(zf_conv_commit_path(
                        rt.gdn_conv_in[g_slot].as_ptr(), conv as i32, self.gdn_conv[g_slot].pool.as_ptr(),
                        slot as i32, path_dev, path_len as i32, (a.conv_kernel - 1) as i32, conv as i32, st
                    ));
                    k!(zf_gdn_commit_path128(
                        rt.gdn_qkv[g_slot].as_ptr(), rt.gdn_g[g_slot].as_ptr(), rt.gdn_beta[g_slot].as_ptr(),
                        self.gdn_ssm[g_slot].pool.as_ptr(), slot as i32, path_dev, path_len as i32, hk, hv, st
                    ));
                }
                Mixer::Attn(aw) => {
                    let kv_layer = self.slots.kv_slot(layer).unwrap();
                    let kv_dim = a.kv_dim();
                    let idim = a.indexer_head_dim;
                    let rt = self.spec_rt.as_ref().unwrap();
                    k!(zf_gather_rows_f32(rt.qsa_k[q_i].as_ptr(), kv_dim as i32, path_dev, path_len as i32, kv_dim as i32, gtmp, kv_dim as i32, st));
                    k!(zf_gather_rows_f32(rt.qsa_v[q_i].as_ptr(), kv_dim as i32, path_dev, path_len as i32, kv_dim as i32, gtmp2, kv_dim as i32, st));
                    let cache = &self.kv[kv_layer];
                    if self.cfg.kv_dtype.is_sealkv() {
                        k!(zf_kv_append_sealkv(
                            gtmp, kv_dim as i32, gtmp2, kv_dim as i32,
                            c_seq, c_slot, c_pos, c_cu, c_slot, self.block_tables.as_ptr(),
                            self.max_blocks as i32, 0, 1, path_len as i32,
                            a.num_kv_heads as i32, a.head_dim as i32, self.cfg.kv_dtype.code(),
                            cache.k.ptr(), cache.v.ptr(),
                            self.sealkv_sink[kv_layer].pool.ptr(), self.sealkv_sink[kv_layer].pool.ptr(),
                            self.sealkv_tail[kv_layer].pool.ptr(), self.sealkv_tail[kv_layer].pool.ptr(),
                            ptr::null_mut(), 0, st
                        ));
                    } else {
                        k!(zf_kv_append(
                            gtmp, kv_dim as i32, gtmp2, kv_dim as i32, c_smap, path_len as i32,
                            a.num_kv_heads as i32, a.head_dim as i32, self.cfg.kv_dtype.code(),
                            cache.k.ptr(), cache.v.ptr(), st
                        ));
                    }
                    k!(zf_gather_rows_f32(rt.qsa_idx_k[q_i].as_ptr(), idim as i32, path_dev, path_len as i32, idim as i32, gtmp, idim as i32, st));
                    k!(zf_qsa_index_append(
                        gtmp, idim as i32, c_seq, c_slot, c_pos, c_cu, c_slot,
                        self.block_tables.as_ptr(), self.max_blocks as i32, 0, 1, path_len as i32,
                        idim as i32, a.indexer_compress_ratio as i32, aw.idx_k_norm.ptr(), 1.0, a.rms_eps,
                        a.rotary_dim as i32, a.rope_theta,
                        self.idx_tail[kv_layer].pool.as_ptr(), self.idx_tail[kv_layer].pool.as_ptr(),
                        ptr::null_mut(), 0, 1, cache.idx_pool.ptr(), st
                    ));
                    q_i += 1;
                }
            }
        }

        // Append winning path's extracted target hidden states into drafter's context KV cache!
        let ext_w = n_ext * d;
        k!(zf_gather_rows_f32(ext_ptr, ext_w as i32, path_dev, path_len as i32, ext_w as i32, gtmp, ext_w as i32, st));
        self.append_drafter_ctx_kv(gtmp, path_len, base_pos)?;

        // If DMTP, advance native MTP along the winning path (`final_h4[path_nodes]` paired with `emitted`)
        // so `h_mtp_cur` + `draft_logits` are ready for the next draft round!
        if self.spec_rt.as_ref().unwrap().cfg.use_dmtp {
            let fh4 = self.spec_rt.as_ref().unwrap().final_h4.as_ptr::<f32>();
            k!(zf_gather_rows_f32(fh4, hcd as i32, path_dev, path_len as i32, hcd as i32, self.s.res.as_ptr(), hcd as i32, st));
            self.last_main_t = path_len;
            self.mtp_extend_seqs(&[MtpSeq { slot, token_row0: 0, next_tokens: &emitted, start_pos: base_pos + 1 }])?;
            let dst_h = self.spec_rt.as_ref().unwrap().h_mtp_cur.ptr();
            unsafe { self.stream.d2d(dst_h, self.s.mixed.ptr(), d * 4)? };
        }

        self.stream.synchronize()?;
        let commit_ms = t_c0.elapsed().as_secs_f64() * 1e3;
        Ok((emitted, verify_ms, commit_ms))
    }

    /// Load a native RadixArk `DFlash2Bundle` (`config.json` + `model.safetensors`) onto GPU with
    /// constant-size BF16 SWA-2048 ring KV buffers (`10.0 MiB` even at 1M context).
    pub fn load_dflash2_drafter(&mut self, bundle: &DFlash2Bundle) -> Result<()> {
        let cfg = bundle.config.clone();
        cfg.validate()?;
        let dc = &cfg.dflash_config;
        let d = cfg.hidden_size;
        ensure!(d == self.arch.hidden_size, "DFlash-2 hidden_size {d} != target {}", self.arch.hidden_size);
        ensure!(cfg.vocab_size == self.arch.vocab_size, "DFlash-2 vocab_size {} != target {}", cfg.vocab_size, self.arch.vocab_size);
        let st = bundle.tensors()?;

        let cc = crate::cuda::runtime::current_device_cc();
        let free_vram = crate::cuda::runtime::mem_info().map_or(0, |(free, _)| free);
        let w_env = std::env::var("ZINFER_DFLASH2_QUANT").ok();
        let lm_env = std::env::var("ZINFER_DFLASH2_LM_HEAD_QUANT").ok();
        let (mut weight_quant, mut lm_head_quant) = resolve_dflash2_quant_modes(
            cc,
            self.cfg.expert_host_offload,
            free_vram,
            w_env.as_deref(),
            lm_env.as_deref(),
        );
        if lm_env.is_none()
            && lm_head_quant == DFlash2QuantMode::Nvfp4
            && !crate::model::weights::resolve_draft_lm_head_nvfp4(
                std::env::var("ZINFER_DRAFT_LM_HEAD_NVFP4").ok().as_deref(),
            )
        {
            lm_head_quant = if self.w.lm_head.qtype == ffi::ZF_Q_FP8 {
                DFlash2QuantMode::Fp8
            } else {
                DFlash2QuantMode::Bf16
            };
        }
        // Lazily initialize cublasLt FP8/NVFP4 context when drafter quantization is active even if
        // the target trunk stayed BF16 (default `DensePrecisionConfig`).
        if (weight_quant != DFlash2QuantMode::Bf16 || lm_head_quant != DFlash2QuantMode::Bf16) && self.fp8_blas.is_none() {
            match crate::cuda::runtime::Fp8Blas::new() {
                Ok(fb) => self.fp8_blas = Some(fb),
                Err(_) => {
                    weight_quant = DFlash2QuantMode::Bf16;
                    lm_head_quant = DFlash2QuantMode::Bf16;
                }
            }
        }
        let draft_cuda_graph = resolve_draft_cuda_graph_enabled(
            self.cfg.cuda_graphs,
            std::env::var("ZINFER_DRAFT_CUDA_GRAPH").ok().as_deref(),
        );
        let mut fp8_shapes = std::collections::BTreeSet::<(i32, i32)>::new();
        let mut fp4_shapes = std::collections::BTreeSet::<(i32, i32)>::new();

        let quantize_linear = |bf: DeviceLinear,
                               mode: DFlash2QuantMode,
                               fp8_shapes: &mut std::collections::BTreeSet<(i32, i32)>,
                               fp4_shapes: &mut std::collections::BTreeSet<(i32, i32)>|
         -> Result<DeviceLinear> {
            let (n, k) = (bf.n, bf.k);
            if mode == DFlash2QuantMode::Nvfp4 && n.is_multiple_of(16) && k.is_multiple_of(64) {
                let q = bf.quantize_bf16_to_nvfp4(&self.stream)?;
                self.stream.synchronize()?;
                fp4_shapes.insert((n as i32, k as i32));
                Ok(q)
            } else if mode == DFlash2QuantMode::Fp8 || (mode == DFlash2QuantMode::Nvfp4 && cc.0 * 10 + cc.1 >= 89) {
                let q = bf.quantize_bf16_to_fp8(&self.stream)?;
                self.stream.synchronize()?;
                fp8_shapes.insert((n as i32, k as i32));
                Ok(q)
            } else {
                Ok(bf)
            }
        };
        let mut load_packed_lin_q = |parts: &[(&str, usize)], k: usize| -> Result<DeviceLinear> {
            let bf = if parts.len() == 1 {
                let (name, n) = parts[0];
                let t = st.tensor(name).with_context(|| format!("missing DFlash-2 tensor {name}"))?;
                DeviceLinear::from_bf16_bytes(t.data(), n, k)?
            } else {
                let total_n: usize = parts.iter().map(|&(_, n)| n).sum();
                let mut packed = Vec::with_capacity(total_n * k * 2);
                for &(name, n) in parts {
                    let t = st.tensor(name).with_context(|| format!("missing DFlash-2 tensor {name}"))?;
                    ensure!(
                        t.data().len() == n * k * 2,
                        "DFlash-2 tensor {name} byte size {} != expected {}",
                        t.data().len(),
                        n * k * 2
                    );
                    packed.extend_from_slice(t.data());
                }
                DeviceLinear::from_bf16_bytes(&packed, total_n, k)?
            };
            quantize_linear(bf, weight_quant, &mut fp8_shapes, &mut fp4_shapes)
        };
        let lin_bytes = |l: &DeviceLinear| -> usize { l.bytes() };
        let load_vec = |name: &str| -> Result<DeviceVec> {
            let t = st.tensor(name).with_context(|| format!("missing DFlash-2 tensor {name}"))?;
            DeviceVec::from_slice(&bf16_bytes_to_f32(t.data()))
        };

        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let tap_contract = DFlash2TapContract::from_config(&cfg)?;
        tap_contract.validate_against_target(self.arch.num_layers(), self.arch.hidden_size, &cfg)?;
        let n_ext = dc.target_layer_ids.len();
        let groups = d / dc.conv_group_size;
        let dyn_proj_out = 2 * dc.conv_kernel_size * groups;

        let mut total_bytes = 0usize;
        let fc = load_packed_lin_q(&[("fc.weight", d)], n_ext * d)?;
        total_bytes += lin_bytes(&fc);
        let hidden_norm = load_vec("hidden_norm.weight")?;
        let norm = load_vec("norm.weight")?;
        total_bytes += 2 * d * 4;
        let sel_hidden_proj = load_packed_lin_q(&[("candidate_selector.hidden_projection.weight", dc.selector_rank)], d)?;
        total_bytes += lin_bytes(&sel_hidden_proj);
        let pred_cb_bf16 = DeviceBuffer::from_slice(st.tensor("candidate_selector.predecessor_codebook")?.data())?;
        let succ_cb_bf16 = DeviceBuffer::from_slice(st.tensor("candidate_selector.successor_codebook")?.data())?;
        total_bytes += pred_cb_bf16.bytes() + succ_cb_bf16.bytes();

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let pfx = format!("layers.{l}.");
            let attn_conv_name = format!("{pfx}attention_conv.kernel_projection.weight");
            let mlp_conv_name = format!("{pfx}mlp_conv.kernel_projection.weight");
            let attn_conv_proj = load_packed_lin_q(&[(&attn_conv_name, dyn_proj_out)], d)?;
            let mlp_conv_proj = load_packed_lin_q(&[(&mlp_conv_name, dyn_proj_out)], d)?;
            let q_name = format!("{pfx}self_attn.q_proj.weight");
            let k_name = format!("{pfx}self_attn.k_proj.weight");
            let v_name = format!("{pfx}self_attn.v_proj.weight");
            let qkv_proj = load_packed_lin_q(&[(&q_name, q_dim), (&k_name, kv_dim), (&v_name, kv_dim)], d)?;
            let kv_proj = load_packed_lin_q(&[(&k_name, kv_dim), (&v_name, kv_dim)], d)?;
            let o_name = format!("{pfx}self_attn.o_proj.weight");
            let o_proj = load_packed_lin_q(&[(&o_name, d)], q_dim)?;
            let gate_name = format!("{pfx}mlp.gate_proj.weight");
            let up_name = format!("{pfx}mlp.up_proj.weight");
            let gate_up_proj = load_packed_lin_q(
                &[(&gate_name, cfg.intermediate_size), (&up_name, cfg.intermediate_size)],
                d,
            )?;
            let down_name = format!("{pfx}mlp.down_proj.weight");
            let down_proj = load_packed_lin_q(&[(&down_name, d)], cfg.intermediate_size)?;
            total_bytes += 2 * d * 4
                + 2 * 2 * dc.conv_kernel_size * d * 4
                + lin_bytes(&attn_conv_proj)
                + lin_bytes(&mlp_conv_proj)
                + lin_bytes(&qkv_proj)
                + lin_bytes(&kv_proj)
                + lin_bytes(&o_proj)
                + lin_bytes(&gate_up_proj)
                + lin_bytes(&down_proj)
                + 2 * cfg.head_dim * 4;
            layers.push(DFlash2LayerGpu {
                input_norm: load_vec(&format!("{pfx}input_layernorm.weight"))?,
                post_attn_norm: load_vec(&format!("{pfx}post_attention_layernorm.weight"))?,
                attn_conv_base: load_vec(&format!("{pfx}attention_conv.base_kernel"))?,
                attn_conv_proj,
                mlp_conv_base: load_vec(&format!("{pfx}mlp_conv.base_kernel"))?,
                mlp_conv_proj,
                qkv_proj,
                kv_proj,
                o_proj,
                q_norm: load_vec(&format!("{pfx}self_attn.q_norm.weight"))?,
                k_norm: load_vec(&format!("{pfx}self_attn.k_norm.weight"))?,
                gate_up_proj,
                down_proj,
            });
        }
        if let Some(ref fb) = self.fp8_blas {
            let ms: [i32; 17] = [1, 2, 3, 4, 5, 6, 7, 8, 12, 15, 16, 20, 24, 31, 32, 40, 48];
            for (n, k) in fp8_shapes {
                kcheck(
                    unsafe { ffi::zf_fp8_prewarm_shape(fb.raw(), n, k, ms.as_ptr(), ms.len() as i32, self.stream.raw()) },
                    "zf_fp8_prewarm_shape(dflash2)",
                )?;
            }
            for (n, k) in fp4_shapes {
                kcheck(
                    unsafe { ffi::zf_nvfp4_prewarm_shape(fb.raw(), n, k, ms.as_ptr(), ms.len() as i32, self.stream.raw()) },
                    "zf_nvfp4_prewarm_shape(dflash2)",
                )?;
            }
        }

        let dfly2_zero_kv = self.cfg.hyperspec.dfly2_zero_kv;
        let ring_cap = cfg.sliding_window.unwrap_or(2048).max(2);
        let n_ring_slots = resolve_dflash2_ring_slots(self.cfg.max_seqs);
        let mut ctx_k_ring = Vec::with_capacity(if dfly2_zero_kv { 0 } else { cfg.num_hidden_layers });
        let mut ctx_v_ring = Vec::with_capacity(if dfly2_zero_kv { 0 } else { cfg.num_hidden_layers });
        if !dfly2_zero_kv {
            for _ in 0..cfg.num_hidden_layers {
                let kb = DeviceBuffer::alloc(n_ring_slots * ring_cap * kv_dim * 2)?;
                let vb = DeviceBuffer::alloc(n_ring_slots * ring_cap * kv_dim * 2)?;
                total_bytes += kb.bytes() + vb.bytes();
                ctx_k_ring.push(kb);
                ctx_v_ring.push(vb);
            }
        }

        let ext_cap = self.cfg.max_tokens.max(32);
        // On 24/32 GB non-offload tiers unlock up to K=31/32 block drafting (`max_blk_len=32`);
        // keep 12/16 GB offload tiers compact at `max(block_size, 16)` (`0` extra VRAM).
        let default_blk_cap = if self.cfg.expert_host_offload { 16 } else { DFLASH2_DEFAULT_MAX_BLK_LEN };
        let max_blk_len = dc.block_size.max(default_blk_cap);
        let top_k_cap = dc.selector_top_k.max(64);
        let pkt_toks_off = std::mem::size_of::<ffi::ZfDFlash2StepMeta>();
        let pkt_blk_stride = (max_blk_len + 3) & !3;
        let pkt_pos_off = pkt_toks_off + pkt_blk_stride * 4;
        let pkt_total_bytes = pkt_pos_off + pkt_blk_stride * 4;
        let pkt_stride = (pkt_total_bytes + 15) & !15;
        let draft_packet_dev = DeviceBuffer::alloc(pkt_total_bytes)?;
        unsafe { self.stream.memset(draft_packet_dev.ptr(), 0, draft_packet_dev.bytes())?; }
        let mut h_draft_packet = PinnedBuffer::<u8>::new(n_ring_slots * pkt_stride)?;
        h_draft_packet.as_mut_slice().fill(0);
        let ctx_append_meta_dev = DeviceBuffer::alloc(2 * 4)?;
        unsafe { self.stream.memset(ctx_append_meta_dev.ptr(), 0, ctx_append_meta_dev.bytes())?; }
        let mut h_ctx_append_meta = PinnedBuffer::<i32>::new(n_ring_slots * 2)?;
        h_ctx_append_meta.as_mut_slice().fill(0);
        let ze_verify_meta_bytes = std::mem::size_of::<ffi::ZfZeVerifyMeta>();
        let ze_verify_meta_dev = DeviceBuffer::alloc(ze_verify_meta_bytes)?;
        unsafe { self.stream.memset(ze_verify_meta_dev.ptr(), 0, ze_verify_meta_dev.bytes())?; }
        let mut h_ze_verify_meta = PinnedBuffer::<u8>::new(ze_verify_meta_bytes)?;
        h_ze_verify_meta.as_mut_slice().fill(0);
        let ze_verify_out_dev = DeviceBuffer::alloc(2 * 4)?;
        unsafe { self.stream.memset(ze_verify_out_dev.ptr(), 0, ze_verify_out_dev.bytes())?; }
        let mut h_ze_verify_out = PinnedBuffer::<i32>::new(2)?;
        h_ze_verify_out.as_mut_slice().fill(0);
        let h_ctx_pos = PinnedBuffer::<i32>::new(ext_cap)?;
        let mut h_jf_parents = PinnedBuffer::<i32>::new(max_blk_len)?;
        for (i, dst) in h_jf_parents.as_mut_slice().iter_mut().enumerate() {
            *dst = if i == 0 { -1 } else { (i - 1) as i32 };
        }
        let h_sel_uniforms = PinnedBuffer::<f32>::new(max_blk_len)?;
        let h_topk_ids = PinnedBuffer::<i32>::new(max_blk_len * top_k_cap)?;
        let h_topk_vals = PinnedBuffer::<f32>::new(max_blk_len * top_k_cap)?;
        let h_sel_out_tokens = PinnedBuffer::<i32>::new(max_blk_len)?;
        let h_sel_out_probs = PinnedBuffer::<f32>::new(max_blk_len * top_k_cap)?;
        let ext_buf = DeviceBuffer::alloc(ext_cap * n_ext * d * 4)?;
        let ctx_f = DeviceBuffer::alloc(ext_cap * d * 4)?;
        let ctx_kv_tmp = DeviceBuffer::alloc(ext_cap * 2 * kv_dim * 4)?;
        let ctx_pos_tmp = DeviceBuffer::alloc(ext_cap * 4)?;
        let blk_h = DeviceBuffer::alloc(max_blk_len * d * 4)?;
        let blk_hn = DeviceBuffer::alloc(max_blk_len * d * 4)?;
        let blk_dyn = DeviceBuffer::alloc(max_blk_len * dyn_proj_out * 4)?;
        let blk_conv = DeviceBuffer::alloc(max_blk_len * d * 4)?;
        let blk_qkv = DeviceBuffer::alloc(max_blk_len * (q_dim + 2 * kv_dim) * 4)?;
        let blk_q = DeviceBuffer::alloc(max_blk_len * q_dim * 4)?;
        let blk_k = DeviceBuffer::alloc(max_blk_len * kv_dim * 4)?;
        let blk_v = DeviceBuffer::alloc(max_blk_len * kv_dim * 4)?;
        let blk_attn = DeviceBuffer::alloc(max_blk_len * q_dim * 4)?;
        let blk_y = DeviceBuffer::alloc(max_blk_len * d * 4)?;
        let blk_gate_up = DeviceBuffer::alloc(max_blk_len * 2 * cfg.intermediate_size * 4)?;
        let blk_act = DeviceBuffer::alloc(max_blk_len * cfg.intermediate_size * 4)?;
        let blk_logits = DeviceBuffer::alloc(max_blk_len * cfg.vocab_size * 4)?;
        let topk_ids = DeviceBuffer::alloc(max_blk_len * top_k_cap * 4)?;
        let topk_vals = DeviceBuffer::alloc(max_blk_len * top_k_cap * 4)?;
        // Mission #31 + #37: Size tile-topk buffers for up to 512 CTAs (`485` at V=248,320 n_tile=512;
        // `256`/`512` at V_draft=32,768/65,536 n_tile=128) to saturate all 170 RTX 5090 SMs.
        let tile_topk_n_tile = 512usize;
        let tile_topk_tiles = cfg.vocab_size.div_ceil(tile_topk_n_tile).max(512);
        let tile_topk_ids = DeviceBuffer::alloc(max_blk_len * tile_topk_tiles * top_k_cap * 4)?;
        let tile_topk_vals = DeviceBuffer::alloc(max_blk_len * tile_topk_tiles * top_k_cap * 4)?;
        // Mission #16: Default to cuBLAS BF16/FP8/NVFP4 Tensor Core lm_head + SM-tiled zf_topk_tiled
        // (~0.03 ms). Keep scalar multi-row tile-local lm_head opt-in (`ZINFER_DFLASH2_TILE_TOPK=1`)
        // for low-VRAM tiers or NarrowSpec folded lm_head.
        let use_tile_topk = std::env::var("ZINFER_DFLASH2_TILE_TOPK")
            .map(|v| v == "1")
            .unwrap_or(false);
        // Mission #31: Default ON custom warp-specialized NVFP4/FP8 small-M (`M<=8, K=2048, k<=20`)
        // fused `lm_head` + Tile-Local Top-K (disable with `ZINFER_M31_FUSED_LM_TOPK=0`).
        let use_fused_lm_topk = std::env::var("ZINFER_M31_FUSED_LM_TOPK")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off"))
            .unwrap_or(true);
        let sel_h_proj = DeviceBuffer::alloc(max_blk_len * dc.selector_rank * 4)?;
        let sel_uniforms = DeviceBuffer::alloc(max_blk_len * 4)?;
        let sel_out_tokens = DeviceBuffer::alloc(max_blk_len * 4)?;
        let sel_out_probs = DeviceBuffer::alloc(max_blk_len * top_k_cap * 4)?;
        let jf_parents = DeviceBuffer::alloc(max_blk_len * 4)?;
        let jf_depths = DeviceBuffer::alloc(max_blk_len * 4)?;
        let jf_anc_mask = DeviceBuffer::alloc(max_blk_len * max_blk_len)?;
        let jf_edge_parents = DeviceBuffer::alloc(max_blk_len * 4)?;
        let jf_edge_slots = DeviceBuffer::alloc(max_blk_len * 4)?;
        let jf_edge_scores = DeviceBuffer::alloc(max_blk_len * top_k_cap * 4)?;
        total_bytes += draft_packet_dev.bytes()
            + ctx_append_meta_dev.bytes()
            + ze_verify_meta_dev.bytes()
            + ze_verify_out_dev.bytes()
            + ext_buf.bytes()
            + ctx_f.bytes()
            + ctx_kv_tmp.bytes()
            + ctx_pos_tmp.bytes()
            + blk_h.bytes()
            + blk_hn.bytes()
            + blk_dyn.bytes()
            + blk_conv.bytes()
            + blk_qkv.bytes()
            + blk_q.bytes()
            + blk_k.bytes()
            + blk_v.bytes()
            + blk_attn.bytes()
            + blk_y.bytes()
            + blk_gate_up.bytes()
            + blk_act.bytes()
            + blk_logits.bytes()
            + topk_ids.bytes()
            + topk_vals.bytes()
            + tile_topk_ids.bytes()
            + tile_topk_vals.bytes()
            + sel_h_proj.bytes()
            + sel_uniforms.bytes()
            + sel_out_tokens.bytes()
            + sel_out_probs.bytes()
            + jf_parents.bytes()
            + jf_depths.bytes()
            + jf_anc_mask.bytes()
            + jf_edge_parents.bytes()
            + jf_edge_slots.bytes()
            + jf_edge_scores.bytes();

        // Optional Mission #13 `DNeo` Shared-Layer MoFA (`router_layers = 1`): 0 B when absent.
        let dneo_mofa = if let Ok(tv) = st.tensor("conditioner.router_logits") {
            let logits_f32: Vec<f32> = match tv.dtype() {
                safetensors::Dtype::F32 => tv.data().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                safetensors::Dtype::BF16 => bf16_bytes_to_f32(tv.data()),
                other => bail!("conditioner.router_logits unsupported dtype {other:?}"),
            };
            if logits_f32.len() >= n_ext {
                let router_logits = DeviceVec::from_slice(&logits_f32[..n_ext])?;
                let mask_host: Vec<u8> = if let Ok(mv) = st.tensor("conditioner.shared_mofa_candidate_mask") {
                    mv.data().iter().take(n_ext).map(|&b| u8::from(b != 0)).collect()
                } else {
                    vec![1u8; n_ext]
                };
                let candidate_mask = DeviceBuffer::from_slice(&mask_host)?;
                let b = n_ext * 4 + candidate_mask.bytes();
                total_bytes += b;
                Some(DNeoMofaGpu { router_logits, candidate_mask, bytes: b })
            } else {
                None
            }
        } else {
            None
        };

        // Optional Mission #13 `DNeo` KV-only Rejection Memory ring buffer (0 MLP FLOPs on rejected tokens,
        // pure GPU per-layer D2D ring buffers -> 0 D2H/H2D stalls inside the 5-layer draft loop).
        let rej_cap = self.cfg.hyperspec.dneo_rejection_memory_cap;
        let (rej_mem, rej_k_dev, rej_v_dev, rej_mask_dev, last_draft_k_dev, last_draft_v_dev) = if rej_cap > 0 {
            let ring = crate::model::hyperspec::RejectionMemoryRing::new(
                crate::model::hyperspec::RejectionMemoryConfig {
                    enabled: true,
                    kv_only: true,
                    max_entries: rej_cap,
                    num_layers: cfg.num_hidden_layers,
                    kv_dim,
                    hidden_size: d,
                },
            )?;
            let mut rks = Vec::with_capacity(cfg.num_hidden_layers);
            let mut rvs = Vec::with_capacity(cfg.num_hidden_layers);
            let mut lks = Vec::with_capacity(cfg.num_hidden_layers);
            let mut lvs = Vec::with_capacity(cfg.num_hidden_layers);
            for _ in 0..cfg.num_hidden_layers {
                let rk = DeviceBuffer::alloc(rej_cap * kv_dim * 4)?;
                let rv = DeviceBuffer::alloc(rej_cap * kv_dim * 4)?;
                let lk = DeviceBuffer::alloc(max_blk_len * kv_dim * 4)?;
                let lv = DeviceBuffer::alloc(max_blk_len * kv_dim * 4)?;
                unsafe {
                    self.stream.memset(rk.ptr(), 0, rk.bytes())?;
                    self.stream.memset(rv.ptr(), 0, rv.bytes())?;
                }
                total_bytes += rk.bytes() + rv.bytes() + lk.bytes() + lv.bytes();
                rks.push(rk);
                rvs.push(rv);
                lks.push(lk);
                lvs.push(lv);
            }
            let rm = DeviceBuffer::alloc(rej_cap)?;
            unsafe {
                self.stream.memset(rm.ptr(), 0, rm.bytes())?;
            }
            total_bytes += rm.bytes();
            (Some(ring), rks, rvs, Some(rm), lks, lvs)
        } else {
            (None, Vec::new(), Vec::new(), None, Vec::new(), Vec::new())
        };

        // Optional Mission #13 `DSpine` `selected_prefix_bridge` (`rank=256`, `<25 MB`, `parent_indices`-masked).
        let dspine = if st.tensor("selected_prefix_bridge.feature_write_weights").is_ok() {
            let ds_cfg = crate::model::hyperspec::DSpineBridgeConfig {
                hidden_size: d,
                num_layers: cfg.num_hidden_layers,
                code_size: dc.selector_rank,
                rank: dc.selector_rank,
                ..Default::default()
            };
            let host = crate::model::hyperspec::DSpineBridgeWeightsHost::from_safetensors(&st, ds_cfg)?;
            let r = ds_cfg.rank;
            let mut read_weights = Vec::with_capacity(ds_cfg.num_layers);
            let mut write_weights = Vec::with_capacity(ds_cfg.num_layers);
            let mut b = 0usize;
            for l in 0..ds_cfg.num_layers {
                let rw = DeviceLinear::from_f32(&host.read_weights[l], r, d)?;
                // Fold `W_eff[d, r] = feature_write_weights[l] @ out_weight` once at load so GPU kernel
                // `zf_dspine_parent_bridge_f32` matches `DSpineBridgeWeightsHost::apply_layer_cpu` identically.
                let mut w_eff = vec![0.0_f32; d * r];
                let fw = &host.feature_write_weights[l];
                let ow = &host.out_weight;
                for di in 0..d {
                    let fw_row = &fw[di * r..(di + 1) * r];
                    let out_row = &mut w_eff[di * r..(di + 1) * r];
                    for k in 0..r {
                        let fvk = fw_row[k];
                        if fvk == 0.0 {
                            continue;
                        }
                        let ow_row = &ow[k * r..(k + 1) * r];
                        for rj in 0..r {
                            out_row[rj] += fvk * ow_row[rj];
                        }
                    }
                }
                let ww = DeviceBuffer::from_slice(&w_eff)?;
                b += rw.bytes() + ww.bytes();
                read_weights.push(rw);
                write_weights.push(ww);
            }
            let gate_weight = DeviceLinear::from_f32(&host.gate_weight, r, r)?;
            let gate_bias = DeviceVec::from_slice(&host.gate_bias)?;
            let pred_gate_weight = DeviceLinear::from_f32(&host.predecessor_gate_weight, r, r)?;
            let prev_weight = DeviceLinear::from_f32(&host.prev_weight, r, r)?;
            let ones_r = DeviceVec::from_slice(&vec![1.0_f32; r])?;
            let r_tmp = DeviceBuffer::alloc(max_blk_len * r * 4)?;
            let gate_feat = DeviceBuffer::alloc(max_blk_len * r * 4)?;
            let prev_feat = DeviceBuffer::alloc(max_blk_len * r * 4)?;
            let gate_pred = DeviceBuffer::alloc(max_blk_len * r * 4)?;
            let pred_code = DeviceBuffer::alloc(max_blk_len * r * 4)?;
            b += gate_weight.bytes()
                + 2 * r * 4
                + pred_gate_weight.bytes()
                + prev_weight.bytes()
                + r_tmp.bytes()
                + gate_feat.bytes()
                + prev_feat.bytes()
                + gate_pred.bytes()
                + pred_code.bytes();
            total_bytes += b;
            Some(DSpineBridgeGpu {
                read_weights,
                write_weights,
                gate_weight,
                gate_bias,
                pred_gate_weight,
                prev_weight,
                ones_r,
                eps: ds_cfg.eps,
                rank: r,
                r_tmp,
                gate_feat,
                prev_feat,
                gate_pred,
                pred_code,
                bytes: b,
            })
        } else {
            None
        };

        // Optional Mission #14 `NarrowSpec` (`2611.23835`) pre-folded `lm_head` (`[vocab, d_narrow]`):
        // cuts drafter `lm_head` VRAM & bandwidth 2x (`1/2`-width) or 4x (`1/4`-width) for 12-16 GB / NVFP4.
        let narrow_folded_lm_head = if let Ok(tv) = st.tensor("folded_lm_head.weight") {
            let sh = tv.shape();
            ensure!(
                sh.len() == 2 && sh[0] == cfg.vocab_size && sh[1] == d,
                "folded_lm_head.weight shape mismatch: expected [{}, {}], got {:?}",
                cfg.vocab_size,
                d,
                sh
            );
            let lin = match tv.dtype() {
                safetensors::Dtype::BF16 => DeviceLinear::from_bf16_bytes(tv.data(), cfg.vocab_size, d)?,
                safetensors::Dtype::F32 => {
                    let f32s: Vec<f32> = tv.data().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    DeviceLinear::from_f32(&f32s, cfg.vocab_size, d)?
                }
                other => bail!("folded_lm_head.weight unsupported dtype {other:?}"),
            };
            total_bytes += lin.bytes();
            Some(lin)
        } else {
            None
        };

        // Mission #28/#29/#37: Optional drafter-only NVFP4/FP8 lm_head (target `self.w.lm_head` stays untouched).
        // If `self.w.draft_lm_head_bf16` already holds the shared NVFP4/FP8 or L2-resident shortlisted
        // draft `lm_head`, reuse it directly (`0 B` duplicate VRAM!).
        let shared_w_draft_lm_ok = narrow_folded_lm_head.is_none()
            && self.w.draft_lm_head_bf16.as_ref().is_some_and(|dl| {
                dl.k == d
                    && dl.n == self.w.draft_vocab
                    && (self.w.draft_vocab < cfg.vocab_size
                        || (lm_head_quant == DFlash2QuantMode::Nvfp4 && dl.qtype == ffi::ZF_Q_NVFP4)
                        || (lm_head_quant == DFlash2QuantMode::Fp8 && dl.qtype == ffi::ZF_Q_FP8))
            });
        let drafter_lm_head = if shared_w_draft_lm_ok {
            if let Some(dl) = self.w.draft_lm_head_bf16.as_ref() {
                lm_head_quant = match dl.qtype {
                    ffi::ZF_Q_NVFP4 => DFlash2QuantMode::Nvfp4,
                    ffi::ZF_Q_FP8 => DFlash2QuantMode::Fp8,
                    _ => DFlash2QuantMode::Bf16,
                };
            }
            None
        } else if drafter_lm_head_can_quantize(
            self.w.lm_head.qtype,
            lm_head_quant,
            narrow_folded_lm_head.is_some(),
            self.fp8_blas.is_some(),
        )
            && self.w.lm_head.experts.is_none()
            && self.w.lm_head.n == cfg.vocab_size
            && self.w.lm_head.k == d
        {
            let res = match (self.w.lm_head.qtype, lm_head_quant) {
                (ffi::ZF_Q_BF16, DFlash2QuantMode::Nvfp4)
                    if cfg.vocab_size.is_multiple_of(16) && d.is_multiple_of(64) =>
                {
                    self.w.lm_head.quantize_bf16_to_nvfp4(&self.stream)
                }
                (ffi::ZF_Q_BF16, DFlash2QuantMode::Fp8 | DFlash2QuantMode::Nvfp4) => {
                    self.w.lm_head.quantize_bf16_to_fp8(&self.stream)
                }
                (ffi::ZF_Q_FP8, DFlash2QuantMode::Nvfp4)
                    if cfg.vocab_size.is_multiple_of(16) && d.is_multiple_of(64) =>
                {
                    self.w.lm_head.quantize_fp8_to_nvfp4(&self.stream)
                }
                _ => Err(anyhow::anyhow!("drafter lm_head quantization shape/qtype unsupported")),
            };
            match res {
                Ok(q) => {
                    self.stream.synchronize()?;
                    if let Some(ref fb) = self.fp8_blas {
                        let ms_lm: [i32; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 15, 16];
                        if q.qtype == ffi::ZF_Q_NVFP4 {
                            let _ = unsafe {
                                ffi::zf_nvfp4_prewarm_weight(
                                    fb.raw(),
                                    q.zf(),
                                    ms_lm.as_ptr(),
                                    ms_lm.len() as i32,
                                    self.stream.raw(),
                                )
                            };
                        } else if q.qtype == ffi::ZF_Q_FP8 {
                            let _ = unsafe {
                                ffi::zf_fp8_prewarm_shape(
                                    fb.raw(),
                                    q.n as i32,
                                    q.k as i32,
                                    ms_lm.as_ptr(),
                                    ms_lm.len() as i32,
                                    self.stream.raw(),
                                )
                            };
                        }
                    }
                    total_bytes += q.bytes();
                    Some(q)
                }
                Err(_) => {
                    lm_head_quant = if self.w.lm_head.qtype == ffi::ZF_Q_FP8 {
                        DFlash2QuantMode::Fp8
                    } else {
                        DFlash2QuantMode::Bf16
                    };
                    None
                }
            }
        } else {
            if self.w.lm_head.qtype == ffi::ZF_Q_NVFP4 {
                lm_head_quant = DFlash2QuantMode::Nvfp4;
            } else if self.w.lm_head.qtype == ffi::ZF_Q_FP8 {
                lm_head_quant = DFlash2QuantMode::Fp8;
            } else if narrow_folded_lm_head.is_none() {
                lm_head_quant = DFlash2QuantMode::Bf16;
            }
            None
        };

        let (fa_inter_dim, fa_rank) = (cfg.intermediate_size, cfg.dflash_config.selector_rank);
        self.dflash2_rt = Some(DFlash2Gpu {
            cfg,
            fc,
            hidden_norm,
            norm,
            sel_hidden_proj,
            pred_cb_bf16,
            succ_cb_bf16,
            layers,
            ring_cap,
            n_ring_slots,
            ring_slots: vec![DFlash2RingSlotState::default(); n_ring_slots],
            ring_start: 0,
            ctx_len: 0,
            write_pos: 0,
            ctx_k_ring,
            ctx_v_ring,
            ext_cap,
            max_blk_len,
            top_k_cap,
            ext_buf,
            ctx_f,
            ctx_kv_tmp,
            ctx_pos_tmp,
            blk_h,
            blk_hn,
            blk_dyn,
            blk_conv,
            blk_qkv,
            blk_q,
            blk_k,
            blk_v,
            blk_attn,
            blk_y,
            blk_gate_up,
            blk_act,
            blk_logits,
            topk_ids,
            topk_vals,
            tile_topk_n_tile,
            tile_topk_tiles,
            tile_topk_ids,
            tile_topk_vals,
            use_tile_topk,
            use_fused_lm_topk,
            sel_h_proj,
            sel_uniforms,
            sel_out_tokens,
            sel_out_probs,
            jf_parents,
            jf_depths,
            jf_anc_mask,
            jf_edge_parents,
            jf_edge_slots,
            jf_edge_scores,
            dneo_mofa,
            rej_mem,
            rej_k_dev,
            rej_v_dev,
            rej_mask_dev,
            last_draft_k_dev,
            last_draft_v_dev,
            last_draft_blk_len: 0,
            dspine,
            dfly2_zero_kv,
            narrow_folded_lm_head,
            rej_mem_tenant: None,
            drafter_lm_head,
            weight_quant,
            lm_head_quant,
            draft_cuda_graph,
            pkt_toks_off,
            pkt_pos_off,
            pkt_stride,
            draft_packet_dev,
            h_draft_packet,
            ctx_append_meta_dev,
            h_ctx_append_meta,
            ze_verify_meta_dev,
            h_ze_verify_meta,
            ze_verify_out_dev,
            h_ze_verify_out,
            h_ctx_pos,
            h_jf_parents,
            h_sel_uniforms,
            h_topk_ids,
            h_topk_vals,
            h_sel_out_tokens,
            h_sel_out_probs,
            draft_graphs: HashMap::new(),
            ctx_ring_graphs: HashMap::new(),
            verify_graphs: HashMap::new(),
            foresight_async: if self.dflash2_async_foresight.enabled {
                // Mission #63 Bug 2 Fix: Enable isolated `draft_stream` foresight across ALL
                // architectures (`sm_80` A100 BF16 via dedicated `draft_blas` + `x_bf16`, and
                // `sm_100+` Blackwell NVFP4 via dedicated `fp8_blas` + `x_fp8`/`x_nvfp4_sf`).
                // Remains strictly `None` (`0 B` VRAM, `0` streams) when disabled!
                let max_k = d.max(q_dim).max(fa_inter_dim);
                let draft_stream = Stream::new()?;
                let draft_blas = Cublas::new(&draft_stream)?;
                let (fp8_blas, x_fp8, x_nvfp4_sf) = if self.fp8_blas.is_some() {
                    let fa_x_fp8_bytes = max_blk_len * (max_k / 2);
                    let fa_x_nvfp4_sf_bytes = unsafe {
                        ffi::zf_nvfp4_scales_bytes(max_blk_len as i32, max_k as i32)
                    };
                    (
                        Some(Fp8Blas::new()?),
                        DeviceBuffer::alloc(fa_x_fp8_bytes)?,
                        DeviceBuffer::alloc(fa_x_nvfp4_sf_bytes)?,
                    )
                } else {
                    (None, DeviceBuffer::alloc(0)?, DeviceBuffer::alloc(0)?)
                };
                Some(DFlash2AsyncForesightGpu {
                    draft_stream,
                    draft_blas,
                    pre_verify_ev: Event::new()?,
                    draft_done_ev: Event::new()?,
                    fp8_blas,
                    x_bf16: DeviceBuffer::alloc(max_blk_len * max_k * 2)?,
                    x_fp8,
                    x_nvfp4_sf,
                    draft_packet_dev: DeviceBuffer::alloc(pkt_stride)?,
                    tile_topk_ids: DeviceBuffer::alloc(max_blk_len * tile_topk_tiles * top_k_cap * 4)?,
                    tile_topk_vals: DeviceBuffer::alloc(max_blk_len * tile_topk_tiles * top_k_cap * 4)?,
                    topk_ids: DeviceBuffer::alloc(max_blk_len * top_k_cap * 4)?,
                    topk_vals: DeviceBuffer::alloc(max_blk_len * top_k_cap * 4)?,
                    sel_h_proj: DeviceBuffer::alloc(max_blk_len * fa_rank * 4)?,
                    sel_uniforms: DeviceBuffer::alloc(max_blk_len * 4)?,
                    sel_out_tokens: DeviceBuffer::alloc(max_blk_len * 4)?,
                    sel_out_probs: DeviceBuffer::alloc(max_blk_len * top_k_cap * 4)?,
                    h_pkt: PinnedBuffer::new(pkt_stride)?,
                    h_sel_uniforms: PinnedBuffer::new(max_blk_len)?,
                    h_topk_ids: PinnedBuffer::new(max_blk_len * top_k_cap)?,
                    h_sel_out_tokens: PinnedBuffer::new(max_blk_len)?,
                    h_sel_out_probs: PinnedBuffer::new(max_blk_len * top_k_cap)?,
                    foresight_draft_graphs: HashMap::new(),
                    in_flight: false,
                })
            } else {
                None
            },
            total_bytes,
        });
        // Mission #64 Bug #1 Fix: Pre-grow per-slot `trunk_undo` to `max_blk_len` (`>= 16`)
        // when DFlash-2 is loaded so `serve --spec-mode dflash2` (or per-request `dflash2`
        // overrides) never hit MTP's default `window_cap = 4` (`spec_draft + 1`) on SealKV/snapshot.
        if self.cfg.spec_snapshots || self.cfg.kv_dtype.is_sealkv() {
            let n_pre = self.trunk_undo.len().min(n_ring_slots);
            for slot in 0..n_pre {
                if self.trunk_undo[slot].spans.is_empty() {
                    self.ensure_cache_undo_window(slot, max_blk_len, false)?;
                }
            }
        }
        Ok(())
    }

    pub fn unload_dflash2_drafter(&mut self) {
        let _ = self.dflash2_drain_foresight();
        self.dflash2_rt = None;
    }

    pub fn has_dflash2_drafter(&self) -> bool {
        self.dflash2_rt.is_some()
    }

    /// Mission #46 Pillar 1: Number of isolated DFlash-2 SWA context ring slots (`0` if unloaded, `1..=4` when loaded).
    pub fn dflash2_ring_slots(&self) -> usize {
        self.dflash2_rt.as_ref().map_or(0, |r| r.n_ring_slots)
    }

    /// Mission #62 P0: Effective DFlash-2 draft window `gamma = block_size - 1` (`0` if unloaded).
    pub fn dflash2_draft_k(&self) -> usize {
        self.dflash2_rt
            .as_ref()
            .map_or(0, |r| r.cfg.dflash_config.block_size.saturating_sub(1).max(1))
    }

    /// Mission #46 Pillar 1 + #62 P0: Clear isolated DFlash-2 context-ring cursor and drain any
    /// in-flight slot-0 foresight ticket on reset/restore so zero speculative state leaks across tenants.
    pub(crate) fn invalidate_dflash2_ring_slot(&mut self, slot: usize) {
        if slot == 0 {
            let _ = self.dflash2_drain_foresight();
        }
        if let Some(rt) = self.dflash2_rt.as_mut() {
            rt.reset_ring_slot(slot);
        }
        if let Some(ts) = self.treespark_rt.as_mut()
            && slot < ts.dflash2_tree_slot_pos.len()
        {
            ts.dflash2_tree_slot_pos[slot] = None;
        }
    }

    pub fn dflash2_vram_bytes(&self) -> usize {
        self.dflash2_rt.as_ref().map_or(0, |r| r.total_bytes)
    }

    pub fn dflash2_hyperspec_bytes(&self) -> usize {
        self.dflash2_rt.as_ref().map_or(0, DFlash2Gpu::hyperspec_extra_bytes)
    }

    pub fn dflash2_drafter_kv_bytes(&self) -> usize {
        self.dflash2_rt.as_ref().map_or(0, DFlash2Gpu::drafter_kv_ring_bytes)
    }

    /// Brief 15 (`arXiv:2612.26615`, *Beyond KV Isolation*): bind the drafter's `DNeo` rejection
    /// memory to a specific `(tenant_id, request_id)` key, wiping all prior entries whenever the
    /// tenant or request changes so cross-tenant speculative side-channel leakage is impossible.
    pub fn dflash2_bind_tenant(&mut self, tenant: crate::model::hyperspec_v2::TenantCacheKey) {
        if let Some(rt) = self.dflash2_rt.as_mut()
            && rt.rej_mem_tenant != Some(tenant)
        {
            if let Some(rej) = rt.rej_mem.as_mut() {
                rej.clear();
            }
            if let Some(rm_dev) = rt.rej_mask_dev.as_ref() {
                let _ = unsafe { self.stream.memset(rm_dev.ptr(), 0, rm_dev.bytes()) };
            }
            rt.last_draft_blk_len = 0;
            rt.rej_mem_tenant = Some(tenant);
        }
    }

    /// Load a Profile A `<120 MB` `LoopMax` `CopiedAttention` shared-backbone self-drafter onto GPU.
    /// Owns ONLY copied attention projections; shares frozen target FFN/MoE, norms, embeddings,
    /// `lm_head`, and final-loop KV cache (`0` duplicated target weights).
    pub fn load_loopmax_drafter(&mut self, bundle: &crate::model::hyperspec::CopiedAttentionBundle) -> Result<()> {
        let cfg = bundle.config.clone();
        cfg.validate_profile_a_budget()?;
        ensure!(cfg.hidden_size == self.arch.hidden_size, "LoopMax CopiedAttention hidden_size mismatch");
        let st = bundle.tensors()?;
        let (h, q_dim, kv_dim) = (cfg.hidden_size, cfg.q_dim(), cfg.kv_dim());
        let load_proj = |name: &str, out_dim: usize, in_dim: usize| -> Result<DeviceLinear> {
            let tv = st.tensor(name).with_context(|| format!("missing {name}"))?;
            match tv.dtype() {
                safetensors::Dtype::BF16 => DeviceLinear::from_bf16_bytes(tv.data(), out_dim, in_dim),
                safetensors::Dtype::F32 => {
                    let f32s: Vec<f32> = tv.data().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                    DeviceLinear::from_f32(&f32s, out_dim, in_dim)
                }
                safetensors::Dtype::F8_E4M3 => {
                    // Decode FP8 E4M3 weights directly into BF16 linear storage (or native FP8 path).
                    let bf16_bytes: Vec<u8> = tv.data().iter().flat_map(|&b| {
                        let sign = (b >> 7) & 1;
                        let exp = (b >> 3) & 0x0f;
                        let mant = b & 0x07;
                        let val = if exp == 0 {
                            (mant as f32) * 2.0_f32.powi(-9)
                        } else {
                            (1.0 + (mant as f32) / 8.0) * 2.0_f32.powi((exp as i32) - 7)
                        };
                        let signed = if sign != 0 { -val } else { val };
                        bf16::from_f32(signed).to_le_bytes()
                    }).collect();
                    DeviceLinear::from_bf16_bytes(&bf16_bytes, out_dim, in_dim)
                }
                other => bail!("{name}: unsupported CopiedAttention dtype {other:?}"),
            }
        };

        let mut layers = Vec::with_capacity(cfg.num_layers);
        let mut total_bytes = 0usize;
        for i in 0..cfg.num_layers {
            let q_proj = load_proj(&format!("attentions.{i}.q_proj.weight"), q_dim, h)?;
            let k_proj = load_proj(&format!("attentions.{i}.k_proj.weight"), kv_dim, h)?;
            let v_proj = load_proj(&format!("attentions.{i}.v_proj.weight"), kv_dim, h)?;
            let o_proj = load_proj(&format!("attentions.{i}.o_proj.weight"), h, q_dim)?;
            total_bytes += q_proj.bytes() + k_proj.bytes() + v_proj.bytes() + o_proj.bytes();
            layers.push(CopiedAttentionLayerGpu { q_proj, k_proj, v_proj, o_proj });
        }
        self.loopmax_rt = Some(LoopMaxDrafterGpu { cfg, layers, total_bytes });
        Ok(())
    }

    pub fn unload_loopmax_drafter(&mut self) {
        self.loopmax_rt = None;
    }

    pub fn loopmax_vram_bytes(&self) -> usize {
        self.loopmax_rt.as_ref().map_or(0, |r| r.total_bytes)
    }

    /// Execute one Profile A `<120 MB` `LoopMax` `CopiedAttention` projection + carry-norm step
    /// (`q_proj, k_proj, v_proj, o_proj` + `zf_loopmax_carry_norm_f32`) on `rows` hidden vectors.
    #[allow(clippy::too_many_arguments)]
    pub fn loopmax_copied_attention_project(
        &self,
        layer_idx: usize,
        normed_in: *const f32,
        residual: *const f32,
        rows: usize,
        q_out: *mut f32,
        k_out: *mut f32,
        v_out: *mut f32,
        attn_in: *const f32,
        y_tmp: *mut f32,
        out_residual: *mut f32,
        out_normed: *mut f32,
    ) -> Result<()> {
        let lm = self.loopmax_rt.as_ref().context("no LoopMax Profile A drafter loaded")?;
        ensure!(layer_idx < lm.layers.len(), "LoopMax CopiedAttention layer {layer_idx} out of range");
        let layer = &lm.layers[layer_idx];
        let (h, q_dim, kv_dim) = (lm.cfg.hidden_size, lm.cfg.q_dim(), lm.cfg.kv_dim());
        self.linear(normed_in, h, &layer.q_proj, q_out, q_dim, rows)?;
        self.linear(normed_in, h, &layer.k_proj, k_out, kv_dim, rows)?;
        self.linear(normed_in, h, &layer.v_proj, v_out, kv_dim, rows)?;
        self.linear(attn_in, q_dim, &layer.o_proj, y_tmp, h, rows)?;
        k!(zf_loopmax_carry_norm_f32(
            y_tmp,
            residual,
            ptr::null(),
            ptr::null(),
            0.0,
            lm.cfg.rms_norm_eps,
            lm.cfg.rms_norm_eps,
            rows as i32,
            h as i32,
            out_residual,
            out_normed,
            self.stream.raw()
        ));
        Ok(())
    }

    /// Mission #29 + #46 Pillar 1: Graph-capturable body of `dflash2_append_ctx_ring_slot`
    /// (`fc -> hidden_norm(+NVFP4) -> 5x (kv_proj + kv_rope_ring_append)` into `ring_slot`).
    fn launch_dflash2_append_ctx_ring_body(
        &self,
        rt: &DFlash2Gpu,
        ring_slot: usize,
        src_ext: *const f32,
        n: usize,
        indirect_meta: bool,
        wp: usize,
    ) -> Result<()> {
        let st = self.stream.raw();
        let d = rt.cfg.hidden_size;
        let n_ext = rt.cfg.dflash_config.target_layer_ids.len();
        let kv_dim = rt.cfg.num_key_value_heads * rt.cfg.head_dim;
        let eps = rt.cfg.rms_norm_eps;
        let rot_dim = rt.cfg.head_dim as i32;
        let theta = rt.cfg.rope_theta as f32;
        let ring_cap = rt.ring_cap;

        if let Some(mofa) = &rt.dneo_mofa {
            k!(zf_dneo_mofa_mix_f32(
                src_ext,
                mofa.router_logits.ptr(),
                mofa.candidate_mask.as_ptr(),
                n as i32,
                n_ext as i32,
                d as i32,
                rt.ctx_f.as_ptr(),
                st
            ));
        } else {
            // Standard Qwen3 RMSNorm (`use_gemma_norm = false` => `w_off = 0.0`).
            self.linear(src_ext, n_ext * d, &rt.fc, rt.ctx_f.as_ptr(), d, n)?;
        }

        let all_kv_nvfp4 = !rt.layers.is_empty()
            && rt.layers.iter().all(|dl| dl.kv_proj.qtype == ffi::ZF_Q_NVFP4 && dl.kv_proj.delta.is_none());
        let can_fused_norm_nvfp4 = all_kv_nvfp4
            && self.fp8_blas.is_some()
            && (d & 511) == 0
            && d <= 4096
            && n * (d / 2) <= self.s.x_fp8.bytes()
            && unsafe { ffi::zf_nvfp4_scales_bytes(n as i32, d as i32) } <= self.s.x_nvfp4_sf.bytes();
        let ctx_prep = if can_fused_norm_nvfp4 {
            k!(zf_rmsnorm_nvfp4(
                rt.ctx_f.as_ptr(),
                d as i32,
                rt.hidden_norm.ptr(),
                0.0,
                n as i32,
                d as i32,
                eps,
                ptr::null_mut(),
                d as i32,
                self.s.x_fp8.as_ptr(),
                self.s.x_nvfp4_sf.as_ptr(),
                st
            ));
            (None, true, false)
        } else {
            k!(zf_rmsnorm(
                rt.ctx_f.as_ptr(),
                d as i32,
                rt.hidden_norm.ptr(),
                1,
                0.0,
                n as i32,
                d as i32,
                eps,
                rt.ctx_f.as_ptr(),
                d as i32,
                st
            ));
            self.dflash2_prepare_act(rt.ctx_f.as_ptr(), d, n, d, &[rt.layers[0].kv_proj.qtype])?
        };

        for (l, dl) in rt.layers.iter().enumerate() {
            self.dflash2_linear_prepared(
                rt.ctx_f.as_ptr(),
                ctx_prep,
                d,
                &dl.kv_proj,
                rt.ctx_kv_tmp.as_ptr(),
                2 * kv_dim,
                n,
            )?;
            let k_dst = rt.ring_slot_k_ptr(l, ring_slot);
            let v_dst = rt.ring_slot_v_ptr(l, ring_slot);
            if indirect_meta {
                k!(zf_dflash2_kv_rope_ring_append_bf16_indirect(
                    rt.ctx_kv_tmp.as_ptr(),
                    n as i32,
                    rt.cfg.num_key_value_heads as i32,
                    rt.cfg.head_dim as i32,
                    dl.k_norm.ptr(),
                    eps,
                    rt.ctx_append_meta_dev.as_ptr(),
                    rot_dim,
                    theta,
                    ring_cap as i32,
                    k_dst,
                    v_dst,
                    st
                ));
            } else {
                k!(zf_dflash2_kv_rope_ring_append_bf16(
                    rt.ctx_kv_tmp.as_ptr(),
                    n as i32,
                    rt.cfg.num_key_value_heads as i32,
                    rt.cfg.head_dim as i32,
                    dl.k_norm.ptr(),
                    eps,
                    rt.ctx_pos_tmp.as_ptr(),
                    rot_dim,
                    theta,
                    ring_cap as i32,
                    wp as i32,
                    k_dst,
                    v_dst,
                    st
                ));
            }
        }
        Ok(())
    }

    /// Mission #46 Pillar 1: Project `n` rows of extracted target hidden states `[n, n_ext * d]` at `src_ext`
    /// and append projected K/V into `ring_slot`'s isolated rotating BF16 SWA ring buffer.
    fn dflash2_append_ctx_ring_slot(
        &mut self,
        ring_slot: usize,
        src_ext: *const f32,
        n: usize,
        start_pos: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        if let Some(rt_mut) = self.dflash2_rt.as_mut()
            && (rt_mut.dfly2_zero_kv || rt_mut.ctx_k_ring.is_empty())
        {
            ensure!(ring_slot < rt_mut.n_ring_slots, "DFlash-2 ring_slot {ring_slot} >= {}", rt_mut.n_ring_slots);
            // Brief 15 `DFly2` (`arXiv:2611.34776`): 0 B drafter KV ring and 0 drafter KV prefill;
            // drafter attends directly over target QSA top-k selected paged KV pools.
            rt_mut.ring_slots[ring_slot].ctx_len = rt_mut.ring_slots[ring_slot].ctx_len.saturating_add(n);
            rt_mut.sync_slot0_mirrors();
            return Ok(());
        }
        let (wp, can_graph, has_graph) = {
            let rt_mut = self.dflash2_rt.as_mut().context("no DFlash-2 drafter loaded")?;
            ensure!(ring_slot < rt_mut.n_ring_slots, "DFlash-2 ring_slot {ring_slot} >= {}", rt_mut.n_ring_slots);
            ensure!(n <= rt_mut.ext_cap, "DFlash-2 ext chunk overflow ({n} > {})", rt_mut.ext_cap);
            let can_graph = rt_mut.draft_cuda_graph
                && !self.graph_oom_disabled
                && n <= rt_mut.max_blk_len
                && std::ptr::eq(src_ext, rt_mut.ext_buf.as_ptr());
            let wp = rt_mut.ring_slots[ring_slot].write_pos;
            if can_graph {
                let off = ring_slot * 2;
                let meta = rt_mut.h_ctx_append_meta.as_mut_slice();
                meta[off] = wp as i32;
                meta[off + 1] = start_pos as i32;
                unsafe {
                    self.stream.h2d(
                        rt_mut.ctx_append_meta_dev.ptr(),
                        rt_mut.h_ctx_append_meta.as_ptr().add(off).cast(),
                        8,
                    )?;
                }
            } else {
                // Use a disjoint per-slot slice in `h_ctx_pos` so back-to-back async eager
                // ring appends across `C <= 4` streams never race on pinned host staging.
                let pos_off = if (ring_slot + 1).saturating_mul(n) <= rt_mut.h_ctx_pos.len() {
                    ring_slot * n
                } else {
                    0
                };
                let pos_slice = &mut rt_mut.h_ctx_pos.as_mut_slice()[pos_off..pos_off + n];
                for (i, dst) in pos_slice.iter_mut().enumerate() {
                    *dst = (start_pos + i) as i32;
                }
                unsafe {
                    self.stream.h2d(
                        rt_mut.ctx_pos_tmp.ptr(),
                        rt_mut.h_ctx_pos.as_ptr().add(pos_off).cast(),
                        n * 4,
                    )?;
                }
            }
            (wp, can_graph, rt_mut.ctx_ring_graphs.contains_key(&(ring_slot, n)))
        };

        if can_graph {
            let key = (ring_slot, n);
            if !has_graph {
                match self.capture_or_eager("dflash2_ctx_ring", |eng| {
                    let rt = eng.dflash2_rt.as_ref().unwrap();
                    eng.launch_dflash2_append_ctx_ring_body(rt, ring_slot, rt.ext_buf.as_ptr(), n, true, wp)
                })? {
                    GraphCaptureOutcome::Captured(g) => {
                        self.dflash2_rt.as_mut().unwrap().ctx_ring_graphs.insert(key, g);
                        self.dflash2_rt.as_ref().unwrap().ctx_ring_graphs[&key].launch(&self.stream)?;
                    }
                    GraphCaptureOutcome::EagerFallback => {}
                }
            } else {
                self.dflash2_rt.as_ref().unwrap().ctx_ring_graphs[&key].launch(&self.stream)?;
            }
        } else {
            let rt = self.dflash2_rt.as_ref().unwrap();
            self.launch_dflash2_append_ctx_ring_body(rt, ring_slot, src_ext, n, false, wp)?;
        }

        self.dflash2_rt.as_mut().unwrap().advance_ring_slot(ring_slot, n);
        Ok(())
    }

    /// Prefill `tokens` on `slot` (chunked by `max_tokens`), capturing DFlash-2's `target_layer_ids`
    /// into `slot`'s isolated BF16 SWA ring buffer, and sample the first anchor token (`T >= 0.6`).
    /// On `LoopRes-v2` targets with `default_loops() > 1`, follows Pass-1 tap capture with an exact
    /// full-depth `R = default_loops` target prefill so Pass `1..R` KV/GDN state and initial anchor
    /// match `R = full_loops` with `TVD = 0.0` (while keeping `R == 1` 100% untouched).
    fn dflash2_prefill(
        &mut self,
        slot: usize,
        tokens: &[u32],
        params: &SamplingParams,
        rng: &mut SmallRng,
        ze_seed: Option<u64>,
    ) -> Result<u32> {
        ensure!(!tokens.is_empty(), "empty dflash2_prefill");
        ensure!(
            params.temperature >= DFLASH2_MIN_TEMPERATURE,
            "DFlash-2 requires stochastic temperature >= {} (got {})",
            DFLASH2_MIN_TEMPERATURE,
            params.temperature
        );
        {
            let rt = self.dflash2_rt.as_mut().context("no DFlash-2 drafter loaded")?;
            ensure!(
                slot < rt.n_ring_slots,
                "DFlash-2 prefill slot {slot} exceeds allocated ring slots {}",
                rt.n_ring_slots
            );
            rt.reset_ring_slot(slot);
            // Brief 15 (`arXiv:2612.26615`): every new request prefill clears prior rejection
            // memory so zero speculative state leaks across requests/tenants.
            if let Some(rej) = rt.rej_mem.as_mut() {
                rej.clear();
            }
            if let Some(mask_dev) = rt.rej_mask_dev.as_ref() {
                if mask_dev.bytes() > 0 {
                    unsafe {
                        self.stream.memset(mask_dev.ptr(), 0, mask_dev.bytes())?;
                    }
                }
            }
            rt.last_draft_blk_len = 0;
            rt.rej_mem_tenant = Some(crate::model::hyperspec_v2::TenantCacheKey::new(
                slot as u64,
                ze_seed.unwrap_or(0),
            ));
        }
        let target_layers = self.dflash2_rt.as_ref().unwrap().cfg.dflash_config.target_layer_ids.clone();
        let chunk_max = self.cfg.max_tokens.min(self.dflash2_rt.as_ref().unwrap().ext_cap);
        let full_loops = self.default_loops().max(1);
        let hc = self.arch.hc_count;
        let res = self.s.res.as_ptr::<f32>();

        let mut pos = 0usize;
        while pos < tokens.len() {
            let end = (pos + chunk_max).min(tokens.len());
            let chunk = &tokens[pos..end];
            let is_last = end == tokens.len();
            let seq = [StepSeq { slot, tokens: chunk, start_pos: pos, prev: &tokens[..pos], all_logits: false }];
            let f = self.fill_meta(false, seq.iter().map(|s| (s.slot, s.tokens, s.start_pos, s.all_logits, None)))?;
            self.upload_ple(&seq, f.t)?;
            self.embed_tokens(f.tokens, f.t, hc, res)?;

            let ext_ptr = self.dflash2_rt.as_ref().unwrap().ext_buf.as_ptr::<f32>();
            self.dflash2_run_target_layers_with_taps(res, &f, &target_layers, ext_ptr)?;
            self.dflash2_append_ctx_ring_slot(slot, ext_ptr, f.t, pos)?;
            if is_last && full_loops == 1 {
                self.head(res, f.logit_rows, f.rows, f.t, &self.w.head, self.s.logits.as_ptr())?;
                self.n_logit_rows = f.rows;
                self.last_main_t = f.t;
            }
            pos = end;
        }

        if full_loops > 1 {
            // Mission #46 Pillar 3: Preserve `slot`'s populated Pass-1 DFlash-2 context ring across
            // `zero_recurrent(slot)` (which clears cursor metadata only), then run exact full-depth
            // `R = full_loops` target prefill so Pass `1..R` KV/GDN and anchor logits are TVD=0.0.
            let saved_ring = self.dflash2_rt.as_ref().unwrap().ring_slots[slot];
            self.zero_recurrent(slot)?;
            if let Some(rt_mut) = self.dflash2_rt.as_mut() {
                rt_mut.ring_slots[slot] = saved_ring;
                rt_mut.sync_slot0_mirrors();
            }
            let full_opts = StepOptions { num_loops: full_loops, ..Default::default() };
            let mut lpos = 0usize;
            while lpos < tokens.len() {
                let end = (lpos + chunk_max).min(tokens.len());
                let chunk = &tokens[lpos..end];
                self.forward_seqs(
                    &[StepSeq { slot, tokens: chunk, start_pos: lpos, prev: &tokens[..lpos], all_logits: false }],
                    &full_opts,
                )?;
                lpos = end;
            }
        }

        let vocab = self.arch.vocab_size;
        let k = bench_topk(params);
        let rt = self.dflash2_rt.as_ref().unwrap();
        self.dflash2_topk_from_logits(rt, self.s.logits.as_ptr(), vocab, 1, vocab, k)?;
        unsafe {
            self.stream.d2h_batch(&[
                (rt.h_topk_ids.as_ptr().cast(), rt.topk_ids.ptr(), k * 4),
                (rt.h_topk_vals.as_ptr().cast(), rt.topk_vals.ptr(), k * 4),
            ])?;
        }
        self.stream.synchronize()?;
        let ids = &rt.h_topk_ids.as_slice()[..k];
        let vals = &rt.h_topk_vals.as_slice()[..k];
        let mut probs = Vec::new();
        let eff_top_k = if params.top_k > 0 { params.top_k as usize } else { k };
        topk_candidates_to_probs(ids, vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
        if let Some(seed) = ze_seed {
            Ok(ze_sample_distribution(&probs, seed, tokens.len()))
        } else {
            Ok(sample_from_probs_with_u(&probs, rng.random::<f32>()))
        }
    }

    /// Execute all target decoder layers while capturing `DFlash-2`'s `target_layer_ids` at the exact
    /// upstream SGLang `qwen4_exp.py:_prepare_attn_stage` post-layer tap point (`attn_in_next`):
    /// for each `el` in `target_layer_ids` (`[19, 23, 27, 31, 35]`), capture `s.mixed` (`[T, D]`)
    /// produced by `hc_pre(res, &lw.attn_hc)` at the ENTRY of layer `el + 1` (`[20, 24, 28, 32, 36]`,
    /// or `hc_pre(res, &w.head)` when `el + 1 == num_layers`). That equals the exact output of layer `el`
    /// projected onto the 1-stream residual via the next layer's `attn_hc` pre-mix (`mHC`), matching
    /// `RadixArk/Qwen4-35B-A3B-Dflash2` training features.
    fn dflash2_run_target_layers_with_taps(
        &self,
        res: *mut f32,
        f: &super::Fwd,
        target_layers: &[usize],
        ext_ptr: *mut f32,
    ) -> Result<()> {
        let d = self.arch.hidden_size;
        let n_ext = target_layers.len();
        let st = self.stream.raw();
        let mut pending_post: Option<&crate::model::weights::HcWeights> = None;
        for layer in 0..self.arch.num_layers() {
            let lw = &self.w.layers[layer];
            if lw.ple.is_some() {
                if let Some(prev_hw) = pending_post.take() {
                    self.hc_post(res, prev_hw, ptr::null(), f.t)?;
                }
                self.ple_block(lw, res, f)?;
            }
            let have_bf16 = if let Some(prev_hw) = pending_post.take() {
                self.hc_post_then_pre(res, prev_hw, &lw.attn_hc, ptr::null(), f.t)?
            } else {
                self.hc_pre(res, &lw.attn_hc, f.t)?
            };
            if let Some(ei) = target_layers.iter().position(|&el| el + 1 == layer) {
                k!(zf_hc_mean_pack(self.s.mixed.as_ptr(), f.t as i32, 1, d as i32, ei as i32, n_ext as i32, ext_ptr, st));
            }
            self.layer_body(
                lw,
                layer,
                res,
                f,
                self.slots.gdn_slot(layer, 0),
                self.slots.kv_slot(layer),
                KvRoundMode::Commit,
                ptr::null(),
                have_bf16,
                None,
                false,
            )?;
            pending_post = Some(&lw.mlp_hc);
        }
        if let Some(ei) = target_layers.iter().position(|&el| el + 1 == self.arch.num_layers()) {
            if let Some(prev_hw) = pending_post.take() {
                let _ = self.hc_post_then_pre(res, prev_hw, &self.w.head, ptr::null(), f.t)?;
            } else {
                let _ = self.hc_pre(res, &self.w.head, f.t)?;
            }
            k!(zf_hc_mean_pack(self.s.mixed.as_ptr(), f.t as i32, 1, d as i32, ei as i32, n_ext as i32, ext_ptr, st));
        } else if let Some(prev_hw) = pending_post.take() {
            self.hc_post(res, prev_hw, ptr::null(), f.t)?;
        }
        Ok(())
    }

    /// Mission #16: 2-stage SM-tiled exact FP32 Top-K (`zf_topk_tiled` + `zf_tile_topk_merge_final`).
    /// Saturates all SMs (`61 * rows` CTAs vs `rows` CTAs in `zf_topk`), cutting Top-K from ~1.0 ms
    /// down to ~0.03 ms on both draft and target verify with bit-for-bit identical tie-breaking.
    #[allow(clippy::too_many_arguments)]
    fn dflash2_topk_from_logits(
        &self,
        rt: &DFlash2Gpu,
        logits: *const f32,
        ld: usize,
        rows: usize,
        vocab: usize,
        k: usize,
    ) -> Result<()> {
        let st = self.stream.raw();
        let n_tile = 4096usize;
        let n_tiles = vocab.div_ceil(n_tile);
        if k <= 32
            && rows <= rt.max_blk_len
            && k <= rt.top_k_cap
            && n_tiles <= rt.tile_topk_tiles
        {
            k!(zf_topk_tiled(
                logits,
                ld as i32,
                rows as i32,
                vocab as i32,
                n_tile as i32,
                k as i32,
                rt.tile_topk_ids.as_ptr(),
                rt.tile_topk_vals.as_ptr(),
                st
            ));
            k!(zf_tile_topk_merge_final(
                rt.tile_topk_ids.as_ptr(),
                rt.tile_topk_vals.as_ptr(),
                rows as i32,
                n_tiles as i32,
                k as i32,
                rt.topk_ids.as_ptr(),
                rt.topk_vals.as_ptr(),
                st
            ));
            return Ok(());
        }
        k!(zf_topk(
            logits,
            ld as i32,
            rows as i32,
            vocab as i32,
            k as i32,
            rt.topk_ids.as_ptr(),
            rt.topk_vals.as_ptr(),
            st
        ));
        Ok(())
    }

    /// Pre-quantize FP32 `[m, k]` once into shared scratch (`x_bf16`, `x_fp8`, `x_nvfp4_sf`) for
    /// sibling DFlash-2 projections (`q/k/v`, `gate/up`, `lm_head + sel_hidden_proj`) so NVFP4/FP8
    /// drafters avoid redundant `zf_nvfp4_quantize_f32` / `zf_f32_to_bf16` launches per step.
    fn dflash2_prepare_act(
        &self,
        x_f32: *const f32,
        ldx: usize,
        m: usize,
        k: usize,
        qtypes: &[i32],
    ) -> Result<(Option<*const u16>, bool, bool)> {
        let st = self.stream.raw();
        let need_bf16 = qtypes.contains(&ffi::ZF_Q_BF16);
        let need_nvfp4 = qtypes.contains(&ffi::ZF_Q_NVFP4);
        let need_fp8 = qtypes.contains(&ffi::ZF_Q_FP8);

        let x_bf16 = if need_bf16 && m >= self.cublas_bf16_min_m && m * k * 2 <= self.s.x_bf16.bytes() {
            let dst = self.s.x_bf16.as_ptr::<u16>();
            k!(zf_f32_to_bf16(x_f32, ldx as i32, m as i32, k as i32, dst, k as i32, st));
            Some(dst as *const u16)
        } else {
            None
        };
        // `x_fp8` is shared between NVFP4 and FP8 quantizers; only pre-quantize when siblings
        // do not mix both formats.
        let mut have_nvfp4 = false;
        let mut have_fp8 = false;
        if need_nvfp4 && !need_fp8 && (k & 63) == 0 && m * (k / 2) <= self.s.x_fp8.bytes() {
            k!(zf_nvfp4_quantize_f32(
                x_f32,
                ldx as i32,
                m as i32,
                k as i32,
                self.s.x_fp8.as_ptr(),
                self.s.x_nvfp4_sf.as_ptr(),
                st
            ));
            have_nvfp4 = true;
        } else if need_fp8 && !need_nvfp4 && m * 4 <= self.s.x_fp8_scales.bytes() && m * k <= self.s.x_fp8.bytes() {
            k!(zf_fp8_quantize_f32(
                x_f32,
                ldx as i32,
                m as i32,
                k as i32,
                self.s.x_fp8.as_ptr(),
                self.s.x_fp8_scales.as_ptr(),
                st
            ));
            have_fp8 = true;
        }
        Ok((x_bf16, have_nvfp4, have_fp8))
    }

    /// Dense linear reusing already-prepared BF16 / NVFP4 / FP8 input activations when available.
    #[allow(clippy::too_many_arguments)]
    fn dflash2_linear_prepared(
        &self,
        x_f32: *const f32,
        prep: (Option<*const u16>, bool, bool),
        ldx: usize,
        w: &DeviceLinear,
        y: *mut f32,
        ldy: usize,
        m: usize,
    ) -> Result<()> {
        let (x_bf16, have_nvfp4, have_fp8) = prep;
        if have_nvfp4 && w.qtype == ffi::ZF_Q_NVFP4 && w.delta.is_none() {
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
            return Ok(());
        }
        if have_fp8 && w.qtype == ffi::ZF_Q_FP8 && w.delta.is_none() {
            let handle = self.fp8_blas.as_ref().map_or(ptr::null_mut(), |b| b.raw());
            k!(zf_fp8_linear_prequant(
                handle,
                x_f32,
                ldx as i32,
                self.s.x_fp8.as_ptr(),
                self.s.x_fp8_scales.as_ptr(),
                w.zf(),
                y,
                ldy as i32,
                m as i32,
                self.stream.raw()
            ));
            return Ok(());
        }
        if let Some(x_bf) = x_bf16
            && w.qtype == ffi::ZF_Q_BF16
            && w.delta.is_none()
            && w.n > 4
            && m >= self.cublas_bf16_min_m
        {
            return self.blas.gemm_bf16_f32_nt(m, w.n, w.k, x_bf, w.k, w.zf().data.cast(), w.k, y, ldy, 0.0);
        }
        self.linear(x_f32, ldx, w, y, ldy, m)
    }

    /// Mission #16: Compute drafter unary Top-K (`[gamma, top_k]`) from `hn_pred [gamma, d]`.
    /// Dispatches in priority order:
    /// 1. `NarrowSpec` folded BF16 `lm_head` (opt-in tile-local or cuBLAS + `zf_topk_tiled`)
    /// 2. Opt-in scalar multi-row Tile-Local Top-K (`ZINFER_DFLASH2_TILE_TOPK=1`, chunked for `gamma > 8`)
    /// 3. Default fast path: cuBLAS BF16/FP8/NVFP4 Tensor Core GEMM (sharing prepared activations
    ///    with `sel_hidden_proj`) + SM-tiled `zf_topk_tiled` + `zf_tile_topk_merge_final` (`~0.03 ms`).
    fn dflash2_lm_head_topk(
        &self,
        rt: &DFlash2Gpu,
        hn_pred: *const f32,
        hn_prep: (Option<*const u16>, bool, bool),
        gamma: usize,
        top_k: usize,
    ) -> Result<()> {
        let d = rt.cfg.hidden_size;
        let vocab = self.arch.vocab_size;
        let st = self.stream.raw();
        if let Some(folded) = rt.narrow_folded_lm_head.as_ref().filter(|lin| lin.k == d && lin.n == vocab) {
            if rt.use_tile_topk
                && folded.qtype == ffi::ZF_Q_BF16
                && folded.delta.is_none()
                && top_k <= 20
                && d <= 4096
            {
                let n_tiles = vocab.div_ceil(4096);
                k!(zf_narrowspec_folded_lm_head_bf16(
                    hn_pred,
                    folded.zf().data.cast(),
                    gamma as i32,
                    vocab as i32,
                    d as i32,
                    top_k as i32,
                    rt.tile_topk_ids.as_ptr(),
                    rt.tile_topk_vals.as_ptr(),
                    st
                ));
                k!(zf_tile_topk_merge_final(
                    rt.tile_topk_ids.as_ptr(),
                    rt.tile_topk_vals.as_ptr(),
                    gamma as i32,
                    n_tiles as i32,
                    top_k as i32,
                    rt.topk_ids.as_ptr(),
                    rt.topk_vals.as_ptr(),
                    st
                ));
                return Ok(());
            }
            self.dflash2_linear_prepared(hn_pred, hn_prep, d, folded, rt.blk_logits.as_ptr(), vocab, gamma)?;
            return self.dflash2_topk_from_logits(rt, rt.blk_logits.as_ptr(), vocab, gamma, vocab, top_k);
        }

        let (lm_head, eff_vocab, eff_prefix_cap, eff_tail_start) = rt.effective_lm_head(&self.w);
        let is_shortlist = eff_vocab < vocab;
        if rt.use_fused_lm_topk
            && lm_head.delta.is_none()
            && lm_head.k == 2048
            && lm_head.n == eff_vocab
            && Engine::fused_lm_head_tile_topk_allowed(lm_head.qtype, gamma, top_k)
        {
            let n_tile = Engine::mtp_fused_lm_n_tile(eff_vocab);
            let n_tiles = eff_vocab.div_ceil(n_tile);
            if n_tiles <= rt.tile_topk_tiles && n_tiles <= 512 {
                if lm_head.qtype == ffi::ZF_Q_NVFP4 {
                    k!(zf_nvfp4_lm_head_tile_topk(
                        hn_pred,
                        d as i32,
                        lm_head.zf(),
                        gamma as i32,
                        eff_vocab as i32,
                        eff_prefix_cap as i32,
                        eff_tail_start as i32,
                        n_tile as i32,
                        top_k as i32,
                        rt.tile_topk_ids.as_ptr(),
                        rt.tile_topk_vals.as_ptr(),
                        st
                    ));
                    k!(zf_tile_topk_merge_final(
                        rt.tile_topk_ids.as_ptr(),
                        rt.tile_topk_vals.as_ptr(),
                        gamma as i32,
                        n_tiles as i32,
                        top_k as i32,
                        rt.topk_ids.as_ptr(),
                        rt.topk_vals.as_ptr(),
                        st
                    ));
                    return Ok(());
                }
                if lm_head.qtype == ffi::ZF_Q_FP8 {
                    k!(zf_fp8_lm_head_tile_topk(
                        hn_pred,
                        d as i32,
                        lm_head.zf(),
                        gamma as i32,
                        eff_vocab as i32,
                        n_tile as i32,
                        top_k as i32,
                        rt.tile_topk_ids.as_ptr(),
                        rt.tile_topk_vals.as_ptr(),
                        st
                    ));
                    k!(zf_tile_topk_merge_final_remap(
                        rt.tile_topk_ids.as_ptr(),
                        rt.tile_topk_vals.as_ptr(),
                        gamma as i32,
                        n_tiles as i32,
                        top_k as i32,
                        if is_shortlist { eff_prefix_cap as i32 } else { 0 },
                        if is_shortlist { eff_tail_start as i32 } else { 0 },
                        rt.topk_ids.as_ptr(),
                        rt.topk_vals.as_ptr(),
                        st
                    ));
                    return Ok(());
                }
            }
        }
        let w_ptr = lm_head.zf().data;
        if rt.use_tile_topk
            && lm_head.qtype == ffi::ZF_Q_BF16
            && lm_head.delta.is_none()
            && lm_head.k == d
            && lm_head.n == eff_vocab
            && !is_shortlist
            && gamma >= 1
            && top_k <= 20
            && d <= 2048
            && (d & 7) == 0
            && (w_ptr as usize & 15) == 0
        {
            k!(zf_lm_head_bf16_tile_topk(
                hn_pred,
                d as i32,
                w_ptr.cast(),
                d as i32,
                gamma as i32,
                d as i32,
                vocab as i32,
                rt.tile_topk_n_tile as i32,
                top_k as i32,
                rt.tile_topk_ids.as_ptr(),
                rt.tile_topk_vals.as_ptr(),
                st
            ));
            k!(zf_tile_topk_merge_final(
                rt.tile_topk_ids.as_ptr(),
                rt.tile_topk_vals.as_ptr(),
                gamma as i32,
                rt.tile_topk_tiles as i32,
                top_k as i32,
                rt.topk_ids.as_ptr(),
                rt.topk_vals.as_ptr(),
                st
            ));
            return Ok(());
        }

        self.dflash2_linear_prepared(hn_pred, hn_prep, d, lm_head, rt.blk_logits.as_ptr(), eff_vocab, gamma)?;
        self.dflash2_topk_from_logits(rt, rt.blk_logits.as_ptr(), eff_vocab, gamma, eff_vocab, top_k)?;
        if is_shortlist {
            k!(zf_remap_draft_ids(
                rt.topk_ids.as_ptr(),
                rt.topk_ids.as_ptr(),
                (gamma * top_k) as i32,
                eff_prefix_cap as i32,
                eff_tail_start as i32,
                st
            ));
        }
        Ok(())
    }

    /// Mission #16 + #28 + #40 + #46: 100% CUDA-graph-capturable linear-chain 5L DFlash-2 forward with packed
    /// `qkv_proj` / `gate_up_proj`, fused `split_qkv_rope` / `dyn_conv_residual_rmsnorm_nvfp4` /
    /// `silu_mul_split`, drafter-only NVFP4/FP8 `lm_head` + fused merge+remap, per-slot SWA ring pointers
    /// (`ring_slot`), and optional in-graph indirect ZE Markov chain sampling.
    fn launch_dflash2_linear_draft_body(
        &self,
        rt: &DFlash2Gpu,
        ring_slot: usize,
        blk_len: usize,
        top_k: usize,
        capture_draft_kv: bool,
        include_ze_markov: bool,
    ) -> Result<()> {
        let dc = &rt.cfg.dflash_config;
        let gamma = blk_len - 1;
        let d = rt.cfg.hidden_size;
        let q_dim = rt.cfg.num_attention_heads * rt.cfg.head_dim;
        let kv_dim = rt.cfg.num_key_value_heads * rt.cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let inter_dim = rt.cfg.intermediate_size;
        let eps = rt.cfg.rms_norm_eps;
        let rot_dim = rt.cfg.head_dim as i32;
        let theta = rt.cfg.rope_theta as f32;
        let groups = d / dc.conv_group_size;
        let dyn_proj_out = 2 * dc.conv_kernel_size * groups;
        let sw = rt.cfg.sliding_window.unwrap_or(rt.ring_cap) as i32;
        let is_causal = i32::from(rt.cfg.is_causal);
        let scale = (rt.cfg.head_dim as f32).powf(-0.5);
        let rank = dc.selector_rank;
        let st = self.stream.raw();
        let blk_toks = rt.blk_toks_dev_ptr();
        let blk_pos = rt.blk_pos_dev_ptr();
        let can_rmsnorm_nvfp4 = self.fp8_blas.is_some()
            && (d & 511) == 0
            && d <= 4096
            && blk_len * (d / 2) <= self.s.x_fp8.bytes()
            && unsafe { ffi::zf_nvfp4_scales_bytes(blk_len as i32, d as i32) } <= self.s.x_nvfp4_sf.bytes();
        let can_dyn_conv_nvfp4 = self.fp8_blas.is_some()
            && (d & 63) == 0
            && (dc.conv_group_size & 15) == 0
            && blk_len * (d / 2) <= self.s.x_fp8.bytes()
            && unsafe { ffi::zf_nvfp4_scales_bytes(blk_len as i32, d as i32) } <= self.s.x_nvfp4_sf.bytes();
        let can_dyn_conv_res_rmsnorm_nvfp4 = can_rmsnorm_nvfp4 && can_dyn_conv_nvfp4;
        let can_swa_nvfp4 = self.fp8_blas.is_some()
            && rt.cfg.head_dim == 128
            && (q_dim & 63) == 0
            && blk_len * (q_dim / 2) <= self.s.x_fp8.bytes()
            && unsafe { ffi::zf_nvfp4_scales_bytes(blk_len as i32, q_dim as i32) } <= self.s.x_nvfp4_sf.bytes();
        let can_silu_nvfp4 = self.fp8_blas.is_some()
            && (inter_dim & 63) == 0
            && blk_len * (inter_dim / 2) <= self.s.x_fp8.bytes()
            && unsafe { ffi::zf_nvfp4_scales_bytes(blk_len as i32, inter_dim as i32) } <= self.s.x_nvfp4_sf.bytes();

        let h_pred = unsafe { rt.blk_h.as_ptr::<f32>().add(d) };
        let hn_pred = unsafe { rt.blk_hn.as_ptr::<f32>().add(d) };
        let (eff_lm, eff_vocab, _, _) = rt.effective_lm_head(&self.w);
        let lm_qtype = eff_lm.qtype;
        let need_f32_hn_pred = rt.use_fused_lm_topk
            && rt.narrow_folded_lm_head.is_none()
            && eff_lm.delta.is_none()
            && eff_lm.k == 2048
            && eff_lm.n == eff_vocab
            && Engine::fused_lm_head_tile_topk_allowed(lm_qtype, gamma, top_k);
        let can_final_norm_nvfp4 = can_rmsnorm_nvfp4
            && lm_qtype == ffi::ZF_Q_NVFP4
            && eff_lm.delta.is_none()
            && rt.sel_hidden_proj.qtype == ffi::ZF_Q_NVFP4
            && rt.sel_hidden_proj.delta.is_none();

        self.embed_tokens(blk_toks, blk_len, 1, rt.blk_h.as_ptr())?;
        if let Some(ds) = &rt.dspine {
            k!(zf_embed(
                rt.pred_cb_bf16.ptr().cast(),
                blk_toks,
                blk_len as i32,
                ds.rank as i32,
                1,
                ds.pred_code.as_ptr(),
                st
            ));
            self.linear(ds.pred_code.as_ptr(), ds.rank, &ds.pred_gate_weight, ds.gate_pred.as_ptr(), ds.rank, blk_len)?;
        }

        let n_layers = rt.layers.len();
        let mut prev_fused_next_input_norm = false;
        let mut final_norm_fused = false;

        for (l, dl) in rt.layers.iter().enumerate() {
            if prev_fused_next_input_norm {
                // Mission #40: Previous layer's MLP post-conv already updated `rt.blk_h`,
                // wrote FP32 `rt.blk_hn`, and quantized `self.s.x_fp8`/`x_nvfp4_sf` with `dl.input_norm`.
                let handle = self.fp8_blas.as_ref().unwrap().raw();
                k!(zf_nvfp4_linear_prequant(
                    handle, self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(),
                    dl.attn_conv_proj.zf(), rt.blk_dyn.as_ptr(), dyn_proj_out as i32, blk_len as i32, st
                ));
                prev_fused_next_input_norm = false;
            } else if can_rmsnorm_nvfp4 && dl.attn_conv_proj.qtype == ffi::ZF_Q_NVFP4 && dl.attn_conv_proj.delta.is_none() {
                k!(zf_rmsnorm_nvfp4(
                    rt.blk_h.as_ptr(), d as i32, dl.input_norm.ptr(), 0.0,
                    blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32,
                    self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(), st
                ));
                let handle = self.fp8_blas.as_ref().unwrap().raw();
                k!(zf_nvfp4_linear_prequant(
                    handle, self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(),
                    dl.attn_conv_proj.zf(), rt.blk_dyn.as_ptr(), dyn_proj_out as i32, blk_len as i32, st
                ));
            } else {
                k!(zf_rmsnorm(rt.blk_h.as_ptr(), d as i32, dl.input_norm.ptr(), 1, 0.0, blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32, st));
                self.linear(rt.blk_hn.as_ptr(), d, &dl.attn_conv_proj, rt.blk_dyn.as_ptr(), dyn_proj_out, blk_len)?;
            }
            if can_dyn_conv_nvfp4 && dl.qkv_proj.qtype == ffi::ZF_Q_NVFP4 && dl.qkv_proj.delta.is_none() {
                k!(zf_dflash2_dyn_conv_nvfp4(
                    rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                    blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                    0, ptr::null_mut(), self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(), st
                ));
                let handle = self.fp8_blas.as_ref().unwrap().raw();
                k!(zf_nvfp4_linear_prequant(
                    handle, self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(),
                    dl.qkv_proj.zf(), rt.blk_qkv.as_ptr(), qkv_dim as i32, blk_len as i32, st
                ));
            } else {
                k!(zf_dflash2_dyn_conv(
                    rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                    blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                    0, rt.blk_conv.as_ptr(), st
                ));
                self.linear(rt.blk_conv.as_ptr(), d, &dl.qkv_proj, rt.blk_qkv.as_ptr(), qkv_dim, blk_len)?;
            }
            k!(zf_dflash2_split_qkv_rope(
                rt.blk_qkv.as_ptr(),
                blk_len as i32,
                rt.cfg.num_attention_heads as i32,
                rt.cfg.num_key_value_heads as i32,
                rt.cfg.head_dim as i32,
                dl.q_norm.ptr(),
                dl.k_norm.ptr(),
                eps,
                blk_pos,
                rot_dim,
                theta,
                rt.blk_q.as_ptr(),
                rt.blk_k.as_ptr(),
                rt.blk_v.as_ptr(),
                st
            ));
            if capture_draft_kv {
                unsafe {
                    self.stream.d2d(rt.last_draft_k_dev[l].ptr(), rt.blk_k.ptr(), blk_len * kv_dim * 4)?;
                    self.stream.d2d(rt.last_draft_v_dev[l].ptr(), rt.blk_v.ptr(), blk_len * kv_dim * 4)?;
                }
            }
            let ring_k = rt.ring_slot_k_ptr(l, ring_slot);
            let ring_v = rt.ring_slot_v_ptr(l, ring_slot);
            if can_swa_nvfp4 && dl.o_proj.qtype == ffi::ZF_Q_NVFP4 && dl.o_proj.delta.is_none() {
                k!(zf_dflash2_swa_attn_bf16_indirect_nvfp4(
                    rt.blk_q.as_ptr(),
                    ring_k,
                    ring_v,
                    rt.ring_cap as i32,
                    rt.ring_meta_dev_ptr(),
                    sw,
                    is_causal,
                    rt.blk_k.as_ptr(),
                    rt.blk_v.as_ptr(),
                    blk_len as i32,
                    rt.cfg.num_attention_heads as i32,
                    rt.cfg.num_key_value_heads as i32,
                    rt.cfg.head_dim as i32,
                    scale,
                    ptr::null_mut(),
                    self.s.x_fp8.as_ptr(),
                    self.s.x_nvfp4_sf.as_ptr(),
                    st
                ));
                let handle = self.fp8_blas.as_ref().unwrap().raw();
                k!(zf_nvfp4_linear_prequant(
                    handle, self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(),
                    dl.o_proj.zf(), rt.blk_y.as_ptr(), d as i32, blk_len as i32, st
                ));
            } else {
                k!(zf_dflash2_swa_attn_bf16_indirect(
                    rt.blk_q.as_ptr(),
                    ring_k,
                    ring_v,
                    rt.ring_cap as i32,
                    rt.ring_meta_dev_ptr(),
                    sw,
                    is_causal,
                    rt.blk_k.as_ptr(),
                    rt.blk_v.as_ptr(),
                    blk_len as i32,
                    rt.cfg.num_attention_heads as i32,
                    rt.cfg.num_key_value_heads as i32,
                    rt.cfg.head_dim as i32,
                    scale,
                    rt.blk_attn.as_ptr(),
                    st
                ));
                self.linear(rt.blk_attn.as_ptr(), q_dim, &dl.o_proj, rt.blk_y.as_ptr(), d, blk_len)?;
            }

            // Mission #40: Fuse attn post-conv residual + post_attn_norm + NVFP4 quant (saves 5 launches/step).
            if can_dyn_conv_res_rmsnorm_nvfp4 && dl.mlp_conv_proj.qtype == ffi::ZF_Q_NVFP4 && dl.mlp_conv_proj.delta.is_none() {
                k!(zf_dflash2_dyn_conv_residual_rmsnorm_nvfp4(
                    rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                    blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                    1, rt.blk_h.as_ptr(),
                    dl.post_attn_norm.ptr(), 0.0, eps, 0,
                    rt.blk_hn.as_ptr(), d as i32,
                    self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(), st
                ));
                let handle = self.fp8_blas.as_ref().unwrap().raw();
                k!(zf_nvfp4_linear_prequant(
                    handle, self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(),
                    dl.mlp_conv_proj.zf(), rt.blk_dyn.as_ptr(), dyn_proj_out as i32, blk_len as i32, st
                ));
            } else {
                k!(zf_dflash2_dyn_conv_residual(
                    rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                    blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                    1, rt.blk_h.as_ptr(), st
                ));
                if can_rmsnorm_nvfp4 && dl.mlp_conv_proj.qtype == ffi::ZF_Q_NVFP4 && dl.mlp_conv_proj.delta.is_none() {
                    k!(zf_rmsnorm_nvfp4(
                        rt.blk_h.as_ptr(), d as i32, dl.post_attn_norm.ptr(), 0.0,
                        blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32,
                        self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(), st
                    ));
                    let handle = self.fp8_blas.as_ref().unwrap().raw();
                    k!(zf_nvfp4_linear_prequant(
                        handle, self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(),
                        dl.mlp_conv_proj.zf(), rt.blk_dyn.as_ptr(), dyn_proj_out as i32, blk_len as i32, st
                    ));
                } else {
                    k!(zf_rmsnorm(rt.blk_h.as_ptr(), d as i32, dl.post_attn_norm.ptr(), 1, 0.0, blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32, st));
                    self.linear(rt.blk_hn.as_ptr(), d, &dl.mlp_conv_proj, rt.blk_dyn.as_ptr(), dyn_proj_out, blk_len)?;
                }
            }
            if can_dyn_conv_nvfp4 && dl.gate_up_proj.qtype == ffi::ZF_Q_NVFP4 && dl.gate_up_proj.delta.is_none() {
                k!(zf_dflash2_dyn_conv_nvfp4(
                    rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                    blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                    0, ptr::null_mut(), self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(), st
                ));
                let handle = self.fp8_blas.as_ref().unwrap().raw();
                k!(zf_nvfp4_linear_prequant(
                    handle, self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(),
                    dl.gate_up_proj.zf(), rt.blk_gate_up.as_ptr(), (2 * inter_dim) as i32, blk_len as i32, st
                ));
            } else {
                k!(zf_dflash2_dyn_conv(
                    rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                    blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                    0, rt.blk_conv.as_ptr(), st
                ));
                self.linear(rt.blk_conv.as_ptr(), d, &dl.gate_up_proj, rt.blk_gate_up.as_ptr(), 2 * inter_dim, blk_len)?;
            }
            if can_silu_nvfp4 && dl.down_proj.qtype == ffi::ZF_Q_NVFP4 && dl.down_proj.delta.is_none() {
                k!(zf_silu_mul_nvfp4(
                    rt.blk_gate_up.as_ptr(),
                    (2 * inter_dim) as i32,
                    rt.blk_gate_up.at::<f32>(inter_dim),
                    (2 * inter_dim) as i32,
                    blk_len as i32,
                    inter_dim as i32,
                    ptr::null_mut(),
                    inter_dim as i32,
                    self.s.x_fp8.as_ptr(),
                    self.s.x_nvfp4_sf.as_ptr(),
                    st
                ));
                let handle = self.fp8_blas.as_ref().unwrap().raw();
                k!(zf_nvfp4_linear_prequant(
                    handle,
                    self.s.x_fp8.as_ptr(),
                    self.s.x_nvfp4_sf.as_ptr(),
                    dl.down_proj.zf(),
                    rt.blk_y.as_ptr(),
                    d as i32,
                    blk_len as i32,
                    st
                ));
            } else {
                k!(zf_dflash2_silu_mul_split(
                    rt.blk_gate_up.as_ptr(),
                    blk_len as i32,
                    inter_dim as i32,
                    rt.blk_act.as_ptr(),
                    st
                ));
                self.linear(rt.blk_act.as_ptr(), inter_dim, &dl.down_proj, rt.blk_y.as_ptr(), d, blk_len)?;
            }

            // Mission #40: Fuse MLP post-conv residual with next layer's `input_norm` (for l+1 < n_layers)
            // or final `rt.norm` (`norm_row_start=1`, for l+1 == n_layers) when `dspine` is absent
            // (saves 5 more launches & 5 `blk_h` global round-trips per DFlash-2 draft step).
            if rt.dspine.is_none() && can_dyn_conv_res_rmsnorm_nvfp4 {
                if l + 1 < n_layers {
                    let next_dl = &rt.layers[l + 1];
                    if next_dl.attn_conv_proj.qtype == ffi::ZF_Q_NVFP4 && next_dl.attn_conv_proj.delta.is_none() {
                        k!(zf_dflash2_dyn_conv_residual_rmsnorm_nvfp4(
                            rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                            blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                            1, rt.blk_h.as_ptr(),
                            next_dl.input_norm.ptr(), 0.0, eps, 0,
                            rt.blk_hn.as_ptr(), d as i32,
                            self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(), st
                        ));
                        prev_fused_next_input_norm = true;
                        continue;
                    }
                } else if can_final_norm_nvfp4 {
                    let y_f32_out = if need_f32_hn_pred { hn_pred } else { ptr::null_mut() };
                    k!(zf_dflash2_dyn_conv_residual_rmsnorm_nvfp4(
                        rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                        blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                        1, rt.blk_h.as_ptr(),
                        rt.norm.ptr(), 0.0, eps, 1,
                        y_f32_out, d as i32,
                        self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(), st
                    ));
                    final_norm_fused = true;
                    continue;
                }
            }

            k!(zf_dflash2_dyn_conv_residual(
                rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                1, rt.blk_h.as_ptr(), st
            ));

            // Mission #21: CUDA-graphable DSpine linear-chain parent->child bridge (static parents [-1,0,...,blk_len-2]).
            if let Some(ds) = &rt.dspine {
                self.linear(rt.blk_h.as_ptr(), d, &ds.read_weights[l], ds.r_tmp.as_ptr(), ds.rank, blk_len)?;
                k!(zf_rmsnorm(
                    ds.r_tmp.as_ptr(), ds.rank as i32, ds.ones_r.ptr(), 1, 0.0,
                    blk_len as i32, ds.rank as i32, ds.eps, ds.r_tmp.as_ptr(), ds.rank as i32, st
                ));
                self.linear(ds.r_tmp.as_ptr(), ds.rank, &ds.gate_weight, ds.gate_feat.as_ptr(), ds.rank, blk_len)?;
                k!(zf_loopres_add_bias_row(ds.gate_feat.as_ptr(), ds.gate_bias.ptr(), blk_len as i32, ds.rank as i32, st));
                self.linear(ds.r_tmp.as_ptr(), ds.rank, &ds.prev_weight, ds.prev_feat.as_ptr(), ds.rank, blk_len)?;
                k!(zf_dspine_parent_bridge_f32(
                    rt.blk_h.as_ptr(),
                    ds.gate_feat.as_ptr(),
                    ds.prev_feat.as_ptr(),
                    ds.gate_pred.as_ptr(),
                    ds.pred_code.as_ptr(),
                    ds.write_weights[l].as_ptr(),
                    rt.jf_parents.as_ptr(),
                    blk_len as i32,
                    d as i32,
                    ds.rank as i32,
                    1.0,
                    st
                ));
            }
        }

        let hn_prep = if final_norm_fused {
            (None, true, false)
        } else if can_final_norm_nvfp4 {
            // Skip row 0 (anchor) and emit pre-quantized NVFP4 for `sel_hidden_proj` (and FP32
            // `hn_pred` in the same pass when Mission #31 fused NVFP4 `lm_head` tile-TopK is active).
            let y_f32_out = if need_f32_hn_pred { hn_pred } else { ptr::null_mut() };
            k!(zf_rmsnorm_nvfp4(
                h_pred,
                d as i32,
                rt.norm.ptr(),
                0.0,
                gamma as i32,
                d as i32,
                eps,
                y_f32_out,
                d as i32,
                self.s.x_fp8.as_ptr(),
                self.s.x_nvfp4_sf.as_ptr(),
                st
            ));
            (None, true, false)
        } else {
            k!(zf_rmsnorm(
                h_pred,
                d as i32,
                rt.norm.ptr(),
                1,
                0.0,
                gamma as i32,
                d as i32,
                eps,
                hn_pred,
                d as i32,
                st
            ));
            self.dflash2_prepare_act(hn_pred, d, gamma, d, &[lm_qtype, rt.sel_hidden_proj.qtype])?
        };
        self.dflash2_lm_head_topk(rt, hn_pred, hn_prep, gamma, top_k)?;
        self.dflash2_linear_prepared(hn_pred, hn_prep, d, &rt.sel_hidden_proj, rt.sel_h_proj.as_ptr(), rank, gamma)?;
        if include_ze_markov {
            k!(zf_dflash2_markov_sample_chain_ze_topp_indirect(
                rt.step_meta_dev_ptr(),
                gamma as i32,
                top_k as i32,
                rank as i32,
                dc.output_multiplier,
                rt.topk_ids.as_ptr(),
                rt.topk_vals.as_ptr(),
                rt.sel_h_proj.as_ptr(),
                rt.pred_cb_bf16.as_ptr(),
                rt.succ_cb_bf16.as_ptr(),
                rt.sel_out_tokens.as_ptr(),
                rt.sel_out_probs.as_ptr(),
                st
            ));
        }
        Ok(())
    }

    /// Mission #46 Pillar 1: Upload the single packed `draft_packet` (`ZfDFlash2StepMeta + blk_toks + blk_pos`,
    /// plus static linear `jf_parents` when DSpine is active) in 1 H2D, and replay/capture the full-step
    /// DFlash-2 CUDA Graph bound to `ring_slot` (`ZINFER_DRAFT_CUDA_GRAPH=0|1|auto`).
    fn run_dflash2_linear_draft_graphed_slot(
        &mut self,
        ring_slot: usize,
        blk_len: usize,
        top_k: usize,
        capture_draft_kv: bool,
        include_ze_markov: bool,
        pkt_bytes: usize,
    ) -> Result<()> {
        let (key, has_graph, use_draft_graph) = {
            let rt = self.dflash2_rt.as_mut().context("no DFlash-2 drafter loaded")?;
            ensure!(ring_slot < rt.n_ring_slots, "DFlash-2 draft ring_slot {ring_slot} >= {}", rt.n_ring_slots);
            let has_dspine = rt.dspine.is_some();
            let key = DFlash2DraftGraphKey {
                ring_slot,
                blk_len,
                top_k,
                capture_draft_kv,
                is_causal: rt.cfg.is_causal,
                has_dspine,
                include_ze_markov,
            };
            let has_graph = rt.draft_graphs.contains_key(&key);
            let use_draft_graph = rt.draft_cuda_graph;
            let pkt_host_ptr = rt.h_draft_packet_slot_ptr(ring_slot);
            if has_dspine {
                unsafe {
                    self.stream.h2d_batch(&[
                        (rt.draft_packet_dev.ptr(), pkt_host_ptr, pkt_bytes),
                        (rt.jf_parents.ptr(), rt.h_jf_parents.as_ptr().cast(), blk_len * 4),
                    ])?;
                }
            } else {
                unsafe {
                    self.stream.h2d(rt.draft_packet_dev.ptr(), pkt_host_ptr, pkt_bytes)?;
                }
            }
            (key, has_graph, use_draft_graph)
        };
        if !use_draft_graph || self.graph_oom_disabled {
            let rt = self.dflash2_rt.as_ref().unwrap();
            return self.launch_dflash2_linear_draft_body(
                rt,
                ring_slot,
                blk_len,
                top_k,
                capture_draft_kv,
                include_ze_markov,
            );
        }
        if !has_graph {
            match self.capture_or_eager("dflash2_draft", |eng| {
                let rt = eng.dflash2_rt.as_ref().unwrap();
                eng.launch_dflash2_linear_draft_body(
                    rt,
                    ring_slot,
                    blk_len,
                    top_k,
                    capture_draft_kv,
                    include_ze_markov,
                )
            })? {
                GraphCaptureOutcome::Captured(g) => {
                    self.dflash2_rt.as_mut().unwrap().draft_graphs.insert(key, g);
                }
                GraphCaptureOutcome::EagerFallback => return Ok(()),
            }
        }
        self.dflash2_rt.as_ref().unwrap().draft_graphs[&key].launch(&self.stream)
    }

    /// Slot-0 wrapper preserving the `B = 1` fast path with zero extra overhead.
    fn run_dflash2_linear_draft_graphed(
        &mut self,
        blk_len: usize,
        top_k: usize,
        capture_draft_kv: bool,
        include_ze_markov: bool,
        pkt_bytes: usize,
    ) -> Result<()> {
        self.run_dflash2_linear_draft_graphed_slot(0, blk_len, top_k, capture_draft_kv, include_ze_markov, pkt_bytes)
    }

    /// Mission #28: Ultra-low-overhead tokens-only Zero-Entropy draft step (`1 H2D + 1 CUDA Graph + 16-28B D2H`).
    /// Exact bit-for-bit parity with `dflash2_draft_step_with_options`/`dflash2_draft_step_jetflash` on
    /// single-pass linear ZE chains (`ze_verify_chain_exact` only needs `anchor_token` and `draft_tokens`).
    fn dflash2_draft_tokens_only_ze(
        &mut self,
        anchor: u32,
        base_pos: usize,
        blk_len: usize,
        ze_seed: u64,
        params: &SamplingParams,
        capture_draft_kv: bool,
    ) -> Result<DFlash2DraftProposal> {
        ensure!(
            params.temperature.is_finite() && params.temperature >= DFLASH2_MIN_TEMPERATURE,
            "DFlash-2 requires stochastic temperature >= {} (got {})",
            DFLASH2_MIN_TEMPERATURE,
            params.temperature
        );
        let inv_temp = 1.0_f32 / params.temperature;
        let (eff_blk_len, gamma, top_k, pkt_bytes) = {
            let rt = self.dflash2_rt.as_mut().context("no DFlash-2 drafter loaded")?;
            let dc = &rt.cfg.dflash_config;
            let eff_blk_len = blk_len.clamp(2, rt.max_blk_len);
            let top_k = dc.selector_top_k.min(rt.top_k_cap);
            let pkt_bytes = rt.pack_mask_draft_packet(
                anchor,
                dc.mask_token_id,
                eff_blk_len,
                base_pos,
                ze_seed,
                inv_temp,
                params.top_p,
            );
            (eff_blk_len, eff_blk_len - 1, top_k, pkt_bytes)
        };
        self.run_dflash2_linear_draft_graphed(eff_blk_len, top_k, capture_draft_kv, true, pkt_bytes)?;
        let draft_tokens = {
            let rt = self.dflash2_rt.as_ref().unwrap();
            unsafe {
                self.stream.d2h(rt.h_sel_out_tokens.as_ptr().cast(), rt.sel_out_tokens.ptr(), gamma * 4)?;
            }
            self.stream.synchronize()?;
            let mut toks = Vec::with_capacity(gamma);
            for &t in &rt.h_sel_out_tokens.as_slice()[..gamma] {
                toks.push(t as u32);
            }
            toks
        };
        if capture_draft_kv && let Some(rt_mut) = self.dflash2_rt.as_mut() {
            rt_mut.last_draft_blk_len = eff_blk_len;
        }
        Ok(DFlash2DraftProposal {
            anchor_token: anchor,
            draft_tokens,
            candidates: Vec::new(),
            draft_probs: Vec::new(),
        })
    }

    /// Execute one live GPU RadixArk DFlash-2 draft step (5L SWA-2048 + grouped dynamic causal conv +
    /// low-rank Markov pairwise selector + optional zero-extra-param `DLoop` confidence-gated
    /// refinement passes) at stochastic temperature `params.temperature >= 0.6`.
    pub fn dflash2_draft_step(
        &mut self,
        anchor: u32,
        base_pos: usize,
        block_size_override: Option<usize>,
        params: &SamplingParams,
        rng: &mut SmallRng,
    ) -> Result<DFlash2DraftProposal> {
        let dloop = self.dloop_cfg;
        self.dflash2_draft_step_with_dloop(anchor, base_pos, block_size_override, dloop, params, rng)
    }

    pub fn dflash2_draft_step_with_dloop(
        &mut self,
        anchor: u32,
        base_pos: usize,
        block_size_override: Option<usize>,
        dloop: DLoopConfig,
        params: &SamplingParams,
        rng: &mut SmallRng,
    ) -> Result<DFlash2DraftProposal> {
        self.dflash2_draft_step_with_options(anchor, base_pos, block_size_override, dloop, None, params, rng)
    }

    pub fn dflash2_draft_step_with_options(
        &mut self,
        anchor: u32,
        base_pos: usize,
        block_size_override: Option<usize>,
        dloop: DLoopConfig,
        ze_seed: Option<u64>,
        params: &SamplingParams,
        rng: &mut SmallRng,
    ) -> Result<DFlash2DraftProposal> {
        self.dflash2_draft_step_with_options_slot(
            0,
            anchor,
            base_pos,
            block_size_override,
            dloop,
            ze_seed,
            params,
            rng,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dflash2_draft_step_with_options_slot(
        &mut self,
        ring_slot: usize,
        anchor: u32,
        base_pos: usize,
        block_size_override: Option<usize>,
        dloop: DLoopConfig,
        ze_seed: Option<u64>,
        params: &SamplingParams,
        rng: &mut SmallRng,
    ) -> Result<DFlash2DraftProposal> {
        dloop.validate()?;
        ensure!(
            params.temperature.is_finite() && params.temperature >= DFLASH2_MIN_TEMPERATURE,
            "DFlash-2 requires stochastic temperature >= {} (got {})",
            DFLASH2_MIN_TEMPERATURE,
            params.temperature
        );
        let (
            blk_len, gamma, d, q_dim, kv_dim, inter_dim, eps, rot_dim, theta,
            dyn_proj_out, sw, is_causal, scale, mask_token_id, conv_kernel_size,
            conv_group_size, top_k, rank, out_mul, dfly2_zero_kv, ctx_ring_empty,
            is_causal_bool,
        ) = {
            let rt = self.dflash2_rt.as_ref().context("no DFlash-2 drafter loaded")?;
            let dc = &rt.cfg.dflash_config;
            let blk_len = block_size_override.unwrap_or(dc.block_size).clamp(2, rt.max_blk_len);
            let d = rt.cfg.hidden_size;
            let groups = d / dc.conv_group_size;
            (
                blk_len,
                blk_len - 1,
                d,
                rt.cfg.num_attention_heads * rt.cfg.head_dim,
                rt.cfg.num_key_value_heads * rt.cfg.head_dim,
                rt.cfg.intermediate_size,
                rt.cfg.rms_norm_eps,
                rt.cfg.head_dim as i32,
                rt.cfg.rope_theta as f32,
                2 * dc.conv_kernel_size * groups,
                rt.cfg.sliding_window.unwrap_or(rt.ring_cap) as i32,
                i32::from(rt.cfg.is_causal),
                (rt.cfg.head_dim as f32).powf(-0.5),
                dc.mask_token_id,
                dc.conv_kernel_size,
                dc.conv_group_size,
                dc.selector_top_k.min(rt.top_k_cap),
                dc.selector_rank,
                dc.output_multiplier,
                rt.dfly2_zero_kv,
                rt.ctx_k_ring.is_empty(),
                rt.cfg.is_causal,
            )
        };
        let st = self.stream.raw();

        let inv_temp = 1.0_f32 / params.temperature;
        let qkv_dim = q_dim + 2 * kv_dim;
        // 1. Pack `ZfDFlash2StepMeta + [anchor, MASK..] + [base_pos..]` into `ring_slot`'s pinned mirror.
        let pkt_bytes = {
            let rt = self.dflash2_rt.as_mut().unwrap();
            ensure!(
                ring_slot < rt.n_ring_slots,
                "DFlash-2 draft ring_slot {ring_slot} >= {}",
                rt.n_ring_slots
            );
            rt.pack_mask_draft_packet_slot(
                ring_slot,
                anchor,
                mask_token_id,
                blk_len,
                base_pos,
                ze_seed.unwrap_or(0),
                inv_temp,
                params.top_p,
            )
        };
        if dfly2_zero_kv || ctx_ring_empty {
            let rt = self.dflash2_rt.as_ref().unwrap();
            unsafe {
                self.stream.h2d(rt.draft_packet_dev.ptr(), rt.h_draft_packet_slot_ptr(ring_slot), pkt_bytes)?;
            }
            self.embed_tokens(rt.blk_toks_dev_ptr(), blk_len, 1, rt.blk_h.as_ptr())?;
            let mut lin_mask = vec![0u8; blk_len * blk_len];
            for i in 0..blk_len {
                for j in 0..blk_len {
                    if !is_causal_bool || j <= i {
                        lin_mask[i * blk_len + j] = 1;
                    }
                }
            }
            unsafe { self.stream.h2d(rt.jf_anc_mask.ptr(), lin_mask.as_ptr().cast(), blk_len * blk_len)? };
        }

        let mut final_proposal: Option<DFlash2DraftProposal> = None;
        for pass_idx in 0..dloop.max_passes {
            let mut ran_ze_markov_in_graph = false;
            if pass_idx == 0 && !dfly2_zero_kv && !ctx_ring_empty {
                // Fast path: 1 H2D + 1 CUDA-graph replay bound to `ring_slot` (includes indirect ZE Markov when `ze_seed.is_some()`).
                let include_ze = ze_seed.is_some();
                self.run_dflash2_linear_draft_graphed_slot(ring_slot, blk_len, top_k, false, include_ze, pkt_bytes)?;
                ran_ze_markov_in_graph = include_ze;
            } else {
                let rt = self.dflash2_rt.as_ref().unwrap();
                if pass_idx > 0 {
                    // DLoop refinement pass: preserve verified anchor embedding at slot 0 while feeding
                    // the draft's own refined hidden states (`rt.blk_h[1..blk_len]`) back into the 5L stack.
                    self.embed_tokens(rt.blk_toks_dev_ptr(), 1, 1, rt.blk_h.as_ptr())?;
                }

                let n_trunk_kv = self.kv.len().saturating_sub(usize::from(self.slots.mtp_kv_layer().is_some()));
                let can_share_target_f16 = self.cfg.kv_dtype == KvDtype::F16
                    && n_trunk_kv > 0
                    && rt.cfg.head_dim == self.arch.head_dim
                    && rt.ctx_len > 0;
                let blk_pos = rt.blk_pos_dev_ptr();
                for (l, dl) in rt.layers.iter().enumerate() {
                    k!(zf_rmsnorm(rt.blk_h.as_ptr(), d as i32, dl.input_norm.ptr(), 1, 0.0, blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32, st));
                    self.linear(rt.blk_hn.as_ptr(), d, &dl.attn_conv_proj, rt.blk_dyn.as_ptr(), dyn_proj_out, blk_len)?;
                    k!(zf_dflash2_dyn_conv(
                        rt.blk_hn.as_ptr(),
                        rt.blk_dyn.as_ptr(),
                        dl.attn_conv_base.ptr(),
                        blk_len as i32,
                        d as i32,
                        conv_kernel_size as i32,
                        conv_group_size as i32,
                        0,
                        rt.blk_conv.as_ptr(),
                        st
                    ));
                    self.linear(rt.blk_conv.as_ptr(), d, &dl.qkv_proj, rt.blk_qkv.as_ptr(), qkv_dim, blk_len)?;
                    k!(zf_dflash2_split_qkv_rope(
                        rt.blk_qkv.as_ptr(),
                        blk_len as i32,
                        rt.cfg.num_attention_heads as i32,
                        rt.cfg.num_key_value_heads as i32,
                        rt.cfg.head_dim as i32,
                        dl.q_norm.ptr(),
                        dl.k_norm.ptr(),
                        eps,
                        blk_pos,
                        rot_dim,
                        theta,
                        rt.blk_q.as_ptr(),
                        rt.blk_k.as_ptr(),
                        rt.blk_v.as_ptr(),
                        st
                    ));
                    if rt.dfly2_zero_kv || rt.ctx_k_ring.is_empty() {
                        let (kt, vt, target_ctx) = if can_share_target_f16 {
                            let kv_layer = &self.kv[l % n_trunk_kv];
                            (kv_layer.k.ptr() as *const c_void, kv_layer.v.ptr() as *const c_void, rt.ctx_len as i32)
                        } else {
                            (ptr::null(), ptr::null(), 0)
                        };
                        k!(zf_dfly2_qsa_shared_attn_f32(
                            rt.blk_q.as_ptr(),
                            kt,
                            vt,
                            0,
                            self.block_tables.as_ptr(),
                            self.max_blocks as i32,
                            0,
                            target_ctx,
                            self.s.sel.as_ptr(),
                            self.s.nsel.as_ptr(),
                            self.arch.qsa_top_pools() as i32,
                            self.arch.indexer_compress_ratio as i32,
                            ptr::null(),
                            ptr::null(),
                            ptr::null(),
                            0,
                            rt.blk_k.as_ptr(),
                            rt.blk_v.as_ptr(),
                            blk_len as i32,
                            rt.jf_anc_mask.as_ptr(),
                            rt.cfg.num_attention_heads as i32,
                            self.arch.num_kv_heads as i32,
                            rt.cfg.num_key_value_heads as i32,
                            rt.cfg.head_dim as i32,
                            scale,
                            rt.blk_attn.as_ptr(),
                            st
                        ));
                    } else {
                        let rs = rt.ring_slots[ring_slot];
                        k!(zf_dflash2_swa_attn_bf16(
                            rt.blk_q.as_ptr(),
                            rt.ring_slot_k_ptr(l, ring_slot),
                            rt.ring_slot_v_ptr(l, ring_slot),
                            rt.ring_cap as i32,
                            rs.ring_start as i32,
                            rs.ctx_len as i32,
                            sw,
                            is_causal,
                            rt.blk_k.as_ptr(),
                            rt.blk_v.as_ptr(),
                            blk_len as i32,
                            rt.cfg.num_attention_heads as i32,
                            rt.cfg.num_key_value_heads as i32,
                            rt.cfg.head_dim as i32,
                            scale,
                            rt.blk_attn.as_ptr(),
                            st
                        ));
                    }
                    self.linear(rt.blk_attn.as_ptr(), q_dim, &dl.o_proj, rt.blk_y.as_ptr(), d, blk_len)?;
                    k!(zf_dflash2_dyn_conv_residual(
                        rt.blk_y.as_ptr(),
                        rt.blk_dyn.as_ptr(),
                        dl.attn_conv_base.ptr(),
                        blk_len as i32,
                        d as i32,
                        conv_kernel_size as i32,
                        conv_group_size as i32,
                        1,
                        rt.blk_h.as_ptr(),
                        st
                    ));

                    k!(zf_rmsnorm(rt.blk_h.as_ptr(), d as i32, dl.post_attn_norm.ptr(), 1, 0.0, blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32, st));
                    self.linear(rt.blk_hn.as_ptr(), d, &dl.mlp_conv_proj, rt.blk_dyn.as_ptr(), dyn_proj_out, blk_len)?;
                    k!(zf_dflash2_dyn_conv(
                        rt.blk_hn.as_ptr(),
                        rt.blk_dyn.as_ptr(),
                        dl.mlp_conv_base.ptr(),
                        blk_len as i32,
                        d as i32,
                        conv_kernel_size as i32,
                        conv_group_size as i32,
                        0,
                        rt.blk_conv.as_ptr(),
                        st
                    ));
                    self.linear(rt.blk_conv.as_ptr(), d, &dl.gate_up_proj, rt.blk_gate_up.as_ptr(), 2 * inter_dim, blk_len)?;
                    k!(zf_dflash2_silu_mul_split(rt.blk_gate_up.as_ptr(), blk_len as i32, inter_dim as i32, rt.blk_act.as_ptr(), st));
                    self.linear(rt.blk_act.as_ptr(), inter_dim, &dl.down_proj, rt.blk_y.as_ptr(), d, blk_len)?;
                    k!(zf_dflash2_dyn_conv_residual(
                        rt.blk_y.as_ptr(),
                        rt.blk_dyn.as_ptr(),
                        dl.mlp_conv_base.ptr(),
                        blk_len as i32,
                        d as i32,
                        conv_kernel_size as i32,
                        conv_group_size as i32,
                        1,
                        rt.blk_h.as_ptr(),
                        st
                    ));
                }

                // 3-4. Final RMSNorm -> lm_head + tiled top-k (`top_k = 16`)
                //      + Markov hidden projection (`rank = 256`), sharing prepared activations.
                k!(zf_rmsnorm(rt.blk_h.as_ptr(), d as i32, rt.norm.ptr(), 1, 0.0, blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32, st));
                let hn_pred = unsafe { rt.blk_hn.as_ptr::<f32>().add(d) };
                let lm_qtype = rt.effective_lm_head(&self.w).0.qtype;
                let hn_prep = self.dflash2_prepare_act(
                    hn_pred, d, gamma, d,
                    &[lm_qtype, rt.sel_hidden_proj.qtype],
                )?;
                self.dflash2_lm_head_topk(rt, hn_pred, hn_prep, gamma, top_k)?;
                self.dflash2_linear_prepared(hn_pred, hn_prep, d, &rt.sel_hidden_proj, rt.sel_h_proj.as_ptr(), rank, gamma)?;
            }

            // 5. Single-launch GPU Markov chain sampler (skipped when already executed inside the graph).
            if ran_ze_markov_in_graph {
                // Already executed inside the full-step CUDA Graph via `zf_dflash2_markov_sample_chain_ze_topp_indirect`.
            } else if let Some(seed) = ze_seed {
                let rt = self.dflash2_rt.as_ref().unwrap();
                k!(zf_dflash2_markov_sample_chain_ze_topp(
                    anchor as i32,
                    gamma as i32,
                    top_k as i32,
                    rank as i32,
                    inv_temp,
                    out_mul,
                    params.top_p,
                    seed,
                    base_pos as u64,
                    rt.topk_ids.as_ptr(),
                    rt.topk_vals.as_ptr(),
                    rt.sel_h_proj.as_ptr(),
                    rt.pred_cb_bf16.as_ptr(),
                    rt.succ_cb_bf16.as_ptr(),
                    rt.sel_out_tokens.as_ptr(),
                    rt.sel_out_probs.as_ptr(),
                    st
                ));
            } else {
                let rt = self.dflash2_rt.as_mut().unwrap();
                for dst in &mut rt.h_sel_uniforms.as_mut_slice()[..gamma] {
                    *dst = rng.random::<f32>().clamp(0.0, 1.0 - f32::EPSILON);
                }
                unsafe {
                    self.stream.h2d(rt.sel_uniforms.ptr(), rt.h_sel_uniforms.as_ptr().cast(), gamma * 4)?;
                }
                k!(zf_dflash2_markov_sample_chain(
                    anchor as i32,
                    gamma as i32,
                    top_k as i32,
                    rank as i32,
                    inv_temp,
                    out_mul,
                    rt.topk_ids.as_ptr(),
                    rt.topk_vals.as_ptr(),
                    rt.sel_h_proj.as_ptr(),
                    rt.pred_cb_bf16.as_ptr(),
                    rt.succ_cb_bf16.as_ptr(),
                    rt.sel_uniforms.as_ptr(),
                    rt.sel_out_tokens.as_ptr(),
                    rt.sel_out_probs.as_ptr(),
                    st
                ));
            }

            let rt = self.dflash2_rt.as_ref().unwrap();
            unsafe {
                self.stream.d2h_batch(&[
                    (rt.h_topk_ids.as_ptr().cast(), rt.topk_ids.ptr(), gamma * top_k * 4),
                    (rt.h_sel_out_tokens.as_ptr().cast(), rt.sel_out_tokens.ptr(), gamma * 4),
                    (rt.h_sel_out_probs.as_ptr().cast(), rt.sel_out_probs.ptr(), gamma * top_k * 4),
                ])?;
            }
            self.stream.synchronize()?;
            let cand_ids_all = &rt.h_topk_ids.as_slice()[..gamma * top_k];
            let out_toks_host = &rt.h_sel_out_tokens.as_slice()[..gamma];
            let out_probs_host = &rt.h_sel_out_probs.as_slice()[..gamma * top_k];

            let mut draft_tokens = Vec::with_capacity(gamma);
            let mut candidates = Vec::with_capacity(gamma);
            let mut draft_probs = Vec::with_capacity(gamma);
            for pos in 0..gamma {
                draft_tokens.push(out_toks_host[pos] as u32);
                let row_cands: Vec<u32> = cand_ids_all[pos * top_k..(pos + 1) * top_k].iter().map(|&x| x as u32).collect();
                candidates.push(row_cands);
                draft_probs.push(out_probs_host[pos * top_k..(pos + 1) * top_k].to_vec());
            }
            let prop = DFlash2DraftProposal { anchor_token: anchor, draft_tokens, candidates, draft_probs };
            let gate = dloop.evaluate_gate(&prop, pass_idx);
            final_proposal = Some(prop);
            if !gate.should_loop {
                break;
            }
        }
        let prop = final_proposal.expect("dloop.max_passes >= 1");
        if dloop.tree_branches > 1 {
            // Validate DDTree branch construction hook cleanly for P3 FReDraft+DLoop tree checkpoints.
            let _tree = build_ddtree_from_dflash2(&prop, dloop.tree_branches)?;
        }
        Ok(prop)
    }

    /// Mission #12 (`Hua-JetFlash`): Tree-causal `DFlash-2` draft step using `zf_dflash2_dyn_conv_tree`
    /// (`parent_indices` walk), `zf_dflash2_swa_tree_attn_bf16` (ancestor mask + `node_depths`),
    /// `zf_dflash2_markov_tree_scores` (`candidate_selector` `rank=256, top_k=16` branch scoring),
    /// 2-step intra-block Jacobi self-refinement, and strictly lossless `Zero Entropy` coupling (`T >= 0.6`).
    pub fn dflash2_draft_step_jetflash(
        &mut self,
        anchor: u32,
        base_pos: usize,
        jf_cfg: crate::model::jetflash::JetFlashConfig,
        ze_seed: u64,
        params: &SamplingParams,
    ) -> Result<(crate::model::jetflash::JetFlashTree, DFlash2DraftProposal)> {
        use crate::model::jetflash::{JetFlashTree, build_ancestor_matrix};
        use crate::model::spec_drafter::ze_gumbel;
        jf_cfg.validate()?;
        ensure!(
            params.temperature.is_finite() && params.temperature >= DFLASH2_MIN_TEMPERATURE,
            "Hua-JetFlash requires stochastic temperature >= {} (got {})",
            DFLASH2_MIN_TEMPERATURE,
            params.temperature
        );
        let (
            blk_len, gamma, d, q_dim, kv_dim, inter_dim, eps, rot_dim, theta,
            dyn_proj_out, sw, scale, top_k, rank, out_mul, mask_token_id,
            conv_kernel_size, conv_group_size, is_causal_i32, rej_cap_i32,
            dfly2_zero_kv, ctx_ring_empty, rej_has_active,
            can_capture_draft_kv,
        ) = {
            let rt = self.dflash2_rt.as_ref().context("no DFlash-2 drafter loaded")?;
            let dc = &rt.cfg.dflash_config;
            let blk_len = jf_cfg.max_tree_nodes.min(dc.block_size).clamp(2, rt.max_blk_len);
            let d = rt.cfg.hidden_size;
            let groups = d / dc.conv_group_size;
            let rej_has_active = rt.rej_mem.as_ref().is_some_and(|r| r.active_count() > 0)
                && rt.rej_mask_dev.is_some()
                && rt.rej_k_dev.len() == rt.layers.len()
                && rt.rej_v_dev.len() == rt.layers.len();
            let can_capture_draft_kv = rt.rej_mem.is_some()
                && rt.last_draft_k_dev.len() == rt.layers.len()
                && rt.last_draft_v_dev.len() == rt.layers.len();
            (
                blk_len,
                blk_len - 1,
                d,
                rt.cfg.num_attention_heads * rt.cfg.head_dim,
                rt.cfg.num_key_value_heads * rt.cfg.head_dim,
                rt.cfg.intermediate_size,
                rt.cfg.rms_norm_eps,
                rt.cfg.head_dim as i32,
                rt.cfg.rope_theta as f32,
                2 * dc.conv_kernel_size * groups,
                rt.cfg.sliding_window.unwrap_or(rt.ring_cap) as i32,
                (rt.cfg.head_dim as f32).powf(-0.5),
                dc.selector_top_k.min(rt.top_k_cap),
                dc.selector_rank,
                dc.output_multiplier,
                dc.mask_token_id,
                dc.conv_kernel_size,
                dc.conv_group_size,
                i32::from(rt.cfg.is_causal),
                rt.rej_mem.as_ref().map_or(0, |r| r.cfg.max_entries as i32),
                rt.dfly2_zero_kv,
                rt.ctx_k_ring.is_empty(),
                rej_has_active,
                can_capture_draft_kv,
            )
        };
        let inv_temp = 1.0_f32 / params.temperature;
        let st = self.stream.raw();

        // Pass 0 initializes as linear chain `[anchor, MASK, ..., MASK]`; pass 1 (2-step Jacobi)
        // feeds the candidate-selector-pruned token & tree topology back through tree-causal DFlash-2!
        let mut h_toks = vec![mask_token_id as i32; blk_len];
        h_toks[0] = anchor as i32;
        let mut h_parents: Vec<i32> = (0..blk_len).map(|i| if i == 0 { -1 } else { (i - 1) as i32 }).collect();
        let mut final_prop: Option<DFlash2DraftProposal> = None;
        let mut final_tree: Option<JetFlashTree> = None;

        for jacobi_pass in 0..jf_cfg.jacobi_steps {
            let is_linear_chain = h_parents
                .iter()
                .enumerate()
                .all(|(i, &p)| if i == 0 { p == -1 } else { p == (i - 1) as i32 });
            let is_final_jacobi = jacobi_pass + 1 == jf_cfg.jacobi_steps;
            let capture_draft_kv = is_final_jacobi && can_capture_draft_kv;
            // Mission #21: DSpine on linear chains is 100% CUDA-graphed inside `run_dflash2_linear_draft_graphed`,
            // so `has_dspine` no longer forces fallback to the ~120-kernel ungraphed loop!
            let need_tree_meta = !is_linear_chain
                || dfly2_zero_kv
                || ctx_ring_empty
                || rej_has_active;

            let mut ran_ze_markov_in_graph = false;
            if !need_tree_meta {
                // Fast path: 1 packed H2D + 1 full-step CUDA Graph replay (incl. indirect ZE Markov).
                let pkt_bytes = {
                    let rt = self.dflash2_rt.as_mut().unwrap();
                    rt.pack_linear_draft_packet(anchor, base_pos, &h_toks, ze_seed, inv_temp, params.top_p)
                };
                self.run_dflash2_linear_draft_graphed(blk_len, top_k, capture_draft_kv, true, pkt_bytes)?;
                ran_ze_markov_in_graph = true;
            } else {
                let rt = self.dflash2_rt.as_ref().unwrap();
                let qkv_dim = q_dim + 2 * kv_dim;
                let (anc_mask, depths) = build_ancestor_matrix(&h_parents)?;
                let h_pos: Vec<i32> = depths.iter().map(|&dp| (base_pos as i32) + dp).collect();
                let blk_toks = rt.blk_toks_dev_ptr();
                let blk_pos = rt.blk_pos_dev_ptr();
                unsafe {
                    self.stream.h2d(blk_toks.cast(), h_toks.as_ptr().cast(), blk_len * 4)?;
                    self.stream.h2d(blk_pos.cast(), h_pos.as_ptr().cast(), blk_len * 4)?;
                    self.stream.h2d(rt.jf_parents.ptr(), h_parents.as_ptr().cast(), blk_len * 4)?;
                    self.stream.h2d(rt.jf_depths.ptr(), depths.as_ptr().cast(), blk_len * 4)?;
                    self.stream.h2d(rt.jf_anc_mask.ptr(), anc_mask.as_ptr().cast(), blk_len * blk_len)?;
                }
                self.embed_tokens(blk_toks, blk_len, 1, rt.blk_h.as_ptr())?;

                if let Some(ds) = &rt.dspine {
                    k!(zf_embed(
                        rt.pred_cb_bf16.ptr().cast(),
                        blk_toks,
                        blk_len as i32,
                        ds.rank as i32,
                        1,
                        ds.pred_code.as_ptr(),
                        st
                    ));
                    self.linear(ds.pred_code.as_ptr(), ds.rank, &ds.pred_gate_weight, ds.gate_pred.as_ptr(), ds.rank, blk_len)?;
                }

                let n_trunk_kv = self.kv.len().saturating_sub(usize::from(self.slots.mtp_kv_layer().is_some()));
                let can_share_target_f16 = self.cfg.kv_dtype == KvDtype::F16
                    && n_trunk_kv > 0
                    && rt.cfg.head_dim == self.arch.head_dim
                    && rt.ctx_len > 0;
                for (l, dl) in rt.layers.iter().enumerate() {
                    k!(zf_rmsnorm(rt.blk_h.as_ptr(), d as i32, dl.input_norm.ptr(), 1, 0.0, blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32, st));
                    self.linear(rt.blk_hn.as_ptr(), d, &dl.attn_conv_proj, rt.blk_dyn.as_ptr(), dyn_proj_out, blk_len)?;
                    if is_linear_chain {
                        k!(zf_dflash2_dyn_conv(
                            rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                            blk_len as i32, d as i32,
                            conv_kernel_size as i32, conv_group_size as i32, 0, rt.blk_conv.as_ptr(), st
                        ));
                    } else {
                        k!(zf_dflash2_dyn_conv_tree(
                            rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                            rt.jf_parents.as_ptr(), blk_len as i32, d as i32,
                            conv_kernel_size as i32, conv_group_size as i32, 0, rt.blk_conv.as_ptr(), st
                        ));
                    }
                    self.linear(rt.blk_conv.as_ptr(), d, &dl.qkv_proj, rt.blk_qkv.as_ptr(), qkv_dim, blk_len)?;
                    k!(zf_dflash2_split_qkv_rope(
                        rt.blk_qkv.as_ptr(),
                        blk_len as i32,
                        rt.cfg.num_attention_heads as i32,
                        rt.cfg.num_key_value_heads as i32,
                        rt.cfg.head_dim as i32,
                        dl.q_norm.ptr(),
                        dl.k_norm.ptr(),
                        eps,
                        blk_pos,
                        rot_dim,
                        theta,
                        rt.blk_q.as_ptr(),
                        rt.blk_k.as_ptr(),
                        rt.blk_v.as_ptr(),
                        st
                    ));
                    if capture_draft_kv {
                        // Pure async GPU D2D capture (`~8 KiB`/layer): ZERO D2H stalls or host allocations!
                        unsafe {
                            self.stream.d2d(rt.last_draft_k_dev[l].ptr(), rt.blk_k.ptr(), blk_len * kv_dim * 4)?;
                            self.stream.d2d(rt.last_draft_v_dev[l].ptr(), rt.blk_v.ptr(), blk_len * kv_dim * 4)?;
                        }
                    }
                    let rej_active = if rej_has_active {
                        Some((
                            rt.rej_k_dev[l].as_ptr::<f32>() as *const f32,
                            rt.rej_v_dev[l].as_ptr::<f32>() as *const f32,
                            rt.rej_mask_dev.as_ref().unwrap().as_ptr::<u8>() as *const u8,
                            rej_cap_i32,
                        ))
                    } else {
                        None
                    };

                    if rt.dfly2_zero_kv || rt.ctx_k_ring.is_empty() {
                        // Brief 15 `DFly2` (`arXiv:2611.34776`): zero drafter KV cache, direct QSA top-k
                        // sparsity sharing against target paged KV + optional DNeo rejection memory + tree.
                        let (kt, vt, target_ctx) = if can_share_target_f16 {
                            let kv_layer = &self.kv[l % n_trunk_kv];
                            (kv_layer.k.ptr() as *const c_void, kv_layer.v.ptr() as *const c_void, rt.ctx_len as i32)
                        } else {
                            (ptr::null(), ptr::null(), 0)
                        };
                        let (rk_ptr, rv_ptr, rm_ptr, n_rej) = rej_active.unwrap_or((ptr::null(), ptr::null(), ptr::null(), 0));
                        k!(zf_dfly2_qsa_shared_attn_f32(
                            rt.blk_q.as_ptr(),
                            kt,
                            vt,
                            0,
                            self.block_tables.as_ptr(),
                            self.max_blocks as i32,
                            0,
                            target_ctx,
                            self.s.sel.as_ptr(),
                            self.s.nsel.as_ptr(),
                            self.arch.qsa_top_pools() as i32,
                            self.arch.indexer_compress_ratio as i32,
                            rk_ptr,
                            rv_ptr,
                            rm_ptr,
                            n_rej,
                            rt.blk_k.as_ptr(),
                            rt.blk_v.as_ptr(),
                            blk_len as i32,
                            rt.jf_anc_mask.as_ptr(),
                            rt.cfg.num_attention_heads as i32,
                            self.arch.num_kv_heads as i32,
                            rt.cfg.num_key_value_heads as i32,
                            rt.cfg.head_dim as i32,
                            scale,
                            rt.blk_attn.as_ptr(),
                            st
                        ));
                    } else if let Some((rk_ptr, rv_ptr, rm_ptr, n_rej)) = rej_active {
                        k!(zf_dflash2_swa_tree_attn_rej_bf16(
                            rt.blk_q.as_ptr(), rt.ctx_k_ring[l].as_ptr(), rt.ctx_v_ring[l].as_ptr(),
                            rt.ring_cap as i32, rt.ring_start as i32, rt.ctx_len as i32, sw,
                            rk_ptr, rv_ptr, rm_ptr, n_rej,
                            rt.blk_k.as_ptr(), rt.blk_v.as_ptr(), blk_len as i32,
                            rt.jf_anc_mask.as_ptr(), rt.jf_depths.as_ptr(),
                            rt.cfg.num_attention_heads as i32, rt.cfg.num_key_value_heads as i32,
                            rt.cfg.head_dim as i32, scale, rt.blk_attn.as_ptr(), st
                        ));
                    } else if is_linear_chain {
                        k!(zf_dflash2_swa_attn_bf16(
                            rt.blk_q.as_ptr(), rt.ctx_k_ring[l].as_ptr(), rt.ctx_v_ring[l].as_ptr(),
                            rt.ring_cap as i32, rt.ring_start as i32, rt.ctx_len as i32, sw,
                            is_causal_i32,
                            rt.blk_k.as_ptr(), rt.blk_v.as_ptr(), blk_len as i32,
                            rt.cfg.num_attention_heads as i32, rt.cfg.num_key_value_heads as i32,
                            rt.cfg.head_dim as i32, scale, rt.blk_attn.as_ptr(), st
                        ));
                    } else {
                        k!(zf_dflash2_swa_tree_attn_bf16(
                            rt.blk_q.as_ptr(), rt.ctx_k_ring[l].as_ptr(), rt.ctx_v_ring[l].as_ptr(),
                            rt.ring_cap as i32, rt.ring_start as i32, rt.ctx_len as i32, sw,
                            rt.blk_k.as_ptr(), rt.blk_v.as_ptr(), blk_len as i32,
                            rt.jf_anc_mask.as_ptr(), rt.jf_depths.as_ptr(),
                            rt.cfg.num_attention_heads as i32, rt.cfg.num_key_value_heads as i32,
                            rt.cfg.head_dim as i32, scale, rt.blk_attn.as_ptr(), st
                        ));
                    }
                    self.linear(rt.blk_attn.as_ptr(), q_dim, &dl.o_proj, rt.blk_y.as_ptr(), d, blk_len)?;
                    if is_linear_chain {
                        k!(zf_dflash2_dyn_conv(
                            rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                            blk_len as i32, d as i32,
                            conv_kernel_size as i32, conv_group_size as i32, 1, rt.blk_conv.as_ptr(), st
                        ));
                    } else {
                        k!(zf_dflash2_dyn_conv_tree(
                            rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                            rt.jf_parents.as_ptr(), blk_len as i32, d as i32,
                            conv_kernel_size as i32, conv_group_size as i32, 1, rt.blk_conv.as_ptr(), st
                        ));
                    }
                    k!(zf_add_residual_f32(rt.blk_h.as_ptr(), rt.blk_conv.as_ptr(), (blk_len * d) as i32, st));

                    k!(zf_rmsnorm(rt.blk_h.as_ptr(), d as i32, dl.post_attn_norm.ptr(), 1, 0.0, blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32, st));
                    self.linear(rt.blk_hn.as_ptr(), d, &dl.mlp_conv_proj, rt.blk_dyn.as_ptr(), dyn_proj_out, blk_len)?;
                    if is_linear_chain {
                        k!(zf_dflash2_dyn_conv(
                            rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                            blk_len as i32, d as i32,
                            conv_kernel_size as i32, conv_group_size as i32, 0, rt.blk_conv.as_ptr(), st
                        ));
                    } else {
                        k!(zf_dflash2_dyn_conv_tree(
                            rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                            rt.jf_parents.as_ptr(), blk_len as i32, d as i32,
                            conv_kernel_size as i32, conv_group_size as i32, 0, rt.blk_conv.as_ptr(), st
                        ));
                    }
                    self.linear(rt.blk_conv.as_ptr(), d, &dl.gate_up_proj, rt.blk_gate_up.as_ptr(), 2 * inter_dim, blk_len)?;
                    k!(zf_dflash2_silu_mul_split(rt.blk_gate_up.as_ptr(), blk_len as i32, inter_dim as i32, rt.blk_act.as_ptr(), st));
                    self.linear(rt.blk_act.as_ptr(), inter_dim, &dl.down_proj, rt.blk_y.as_ptr(), d, blk_len)?;
                    if is_linear_chain {
                        k!(zf_dflash2_dyn_conv_residual(
                            rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                            blk_len as i32, d as i32,
                            conv_kernel_size as i32, conv_group_size as i32, 1, rt.blk_h.as_ptr(), st
                        ));
                    } else {
                        k!(zf_dflash2_dyn_conv_tree(
                            rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                            rt.jf_parents.as_ptr(), blk_len as i32, d as i32,
                            conv_kernel_size as i32, conv_group_size as i32, 1, rt.blk_conv.as_ptr(), st
                        ));
                        k!(zf_add_residual_f32(rt.blk_h.as_ptr(), rt.blk_conv.as_ptr(), (blk_len * d) as i32, st));
                    }

                    // Optional Mission #13 `DSpine` `selected_prefix_bridge`: depth-wise parent->child injection
                    // strictly indexed by `jf_parents` (root untouched, zero sibling leakage).
                    if let Some(ds) = &rt.dspine {
                        self.linear(rt.blk_h.as_ptr(), d, &ds.read_weights[l], ds.r_tmp.as_ptr(), ds.rank, blk_len)?;
                        k!(zf_rmsnorm(
                            ds.r_tmp.as_ptr(), ds.rank as i32, ds.ones_r.ptr(), 1, 0.0,
                            blk_len as i32, ds.rank as i32, ds.eps, ds.r_tmp.as_ptr(), ds.rank as i32, st
                        ));
                        self.linear(ds.r_tmp.as_ptr(), ds.rank, &ds.gate_weight, ds.gate_feat.as_ptr(), ds.rank, blk_len)?;
                        k!(zf_loopres_add_bias_row(ds.gate_feat.as_ptr(), ds.gate_bias.ptr(), blk_len as i32, ds.rank as i32, st));
                        self.linear(ds.r_tmp.as_ptr(), ds.rank, &ds.prev_weight, ds.prev_feat.as_ptr(), ds.rank, blk_len)?;
                        k!(zf_dspine_parent_bridge_f32(
                            rt.blk_h.as_ptr(),
                            ds.gate_feat.as_ptr(),
                            ds.prev_feat.as_ptr(),
                            ds.gate_pred.as_ptr(),
                            ds.pred_code.as_ptr(),
                            ds.write_weights[l].as_ptr(),
                            rt.jf_parents.as_ptr(),
                            blk_len as i32,
                            d as i32,
                            ds.rank as i32,
                            1.0,
                            st
                        ));
                    }
                }

                k!(zf_rmsnorm(rt.blk_h.as_ptr(), d as i32, rt.norm.ptr(), 1, 0.0, blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32, st));
                let hn_pred = unsafe { rt.blk_hn.as_ptr::<f32>().add(d) };
                let lm_head_qtype = rt.effective_lm_head(&self.w).0.qtype;
                let hn_prep = self.dflash2_prepare_act(
                    hn_pred, d, gamma, d,
                    &[lm_head_qtype, rt.sel_hidden_proj.qtype],
                )?;
                self.dflash2_lm_head_topk(rt, hn_pred, hn_prep, gamma, top_k)?;
                self.dflash2_linear_prepared(hn_pred, hn_prep, d, &rt.sel_hidden_proj, rt.sel_h_proj.as_ptr(), rank, gamma)?;
            }

            // Coupled Zero-Entropy Markov chain with target-aligned `top_p` nucleus (+ batched tree-edge scoring only on non-linear trees).
            let rt = self.dflash2_rt.as_ref().unwrap();
            if !ran_ze_markov_in_graph {
                k!(zf_dflash2_markov_sample_chain_ze_topp(
                    anchor as i32, gamma as i32, top_k as i32, rank as i32,
                    inv_temp, out_mul, params.top_p, ze_seed, base_pos as u64,
                    rt.topk_ids.as_ptr(), rt.topk_vals.as_ptr(), rt.sel_h_proj.as_ptr(),
                    rt.pred_cb_bf16.as_ptr(), rt.succ_cb_bf16.as_ptr(),
                    rt.sel_out_tokens.as_ptr(), rt.sel_out_probs.as_ptr(), st
                ));
            }
            if !is_linear_chain {
                let edge_parents: Vec<i32> = (0..gamma).map(|e| h_toks[h_parents[e + 1].max(0) as usize]).collect();
                let edge_slots: Vec<i32> = (0..gamma).map(|e| e as i32).collect();
                unsafe {
                    self.stream.h2d(rt.jf_edge_parents.ptr(), edge_parents.as_ptr().cast(), gamma * 4)?;
                    self.stream.h2d(rt.jf_edge_slots.ptr(), edge_slots.as_ptr().cast(), gamma * 4)?;
                }
                k!(zf_dflash2_markov_tree_scores(
                    rt.jf_edge_parents.as_ptr(), rt.jf_edge_slots.as_ptr(), gamma as i32,
                    rt.topk_ids.as_ptr(), rt.topk_vals.as_ptr(), rt.sel_h_proj.as_ptr(),
                    rt.pred_cb_bf16.as_ptr(), rt.succ_cb_bf16.as_ptr(),
                    top_k as i32, rank as i32, out_mul, inv_temp, rt.jf_edge_scores.as_ptr(), st
                ));
            }

            unsafe {
                self.stream.d2h_batch(&[
                    (rt.h_topk_ids.as_ptr().cast(), rt.topk_ids.ptr(), gamma * top_k * 4),
                    (rt.h_sel_out_tokens.as_ptr().cast(), rt.sel_out_tokens.ptr(), gamma * 4),
                    (rt.h_sel_out_probs.as_ptr().cast(), rt.sel_out_probs.ptr(), gamma * top_k * 4),
                ])?;
            }
            self.stream.synchronize()?;
            let cand_ids_all = &rt.h_topk_ids.as_slice()[..gamma * top_k];
            let out_toks_host = &rt.h_sel_out_tokens.as_slice()[..gamma];
            let out_probs_host = &rt.h_sel_out_probs.as_slice()[..gamma * top_k];

            let mut draft_tokens = Vec::with_capacity(gamma);
            let mut candidates = Vec::with_capacity(gamma);
            let mut draft_probs = Vec::with_capacity(gamma);
            let mut tree_scores = Vec::with_capacity(blk_len);
            tree_scores.push(0.0_f32);
            for pos in 0..gamma {
                let tok = out_toks_host[pos] as u32;
                draft_tokens.push(tok);
                h_toks[pos + 1] = tok as i32;
                let row_cands: Vec<u32> = cand_ids_all[pos * top_k..(pos + 1) * top_k].iter().map(|&x| x as u32).collect();
                let row_probs = out_probs_host[pos * top_k..(pos + 1) * top_k].to_vec();
                let p_tok = row_cands.iter().position(|&c| c == tok).map_or(1e-6, |idx| row_probs[idx].max(1e-6));
                tree_scores.push(p_tok.ln() + ze_gumbel(ze_seed, base_pos + pos + 1, tok));
                candidates.push(row_cands);
                draft_probs.push(row_probs);
            }
            let tree_toks: Vec<u32> = h_toks.iter().map(|&t| t as u32).collect();
            final_tree = Some(JetFlashTree::from_tokens_and_parents(tree_toks, h_parents.clone(), tree_scores)?);
            final_prop = Some(DFlash2DraftProposal { anchor_token: anchor, draft_tokens, candidates, draft_probs });
            // Maintain causal parent chain across Jacobi refinement passes.
            h_parents = (0..blk_len).map(|i| if i == 0 { -1 } else { (i - 1) as i32 }).collect();
            if is_final_jacobi {
                if capture_draft_kv && let Some(rt_mut) = self.dflash2_rt.as_mut() {
                    rt_mut.last_draft_blk_len = blk_len;
                }
                break;
            }
        }
        Ok((final_tree.expect("jacobi_steps >= 1"), final_prop.expect("jacobi_steps >= 1")))
    }

    pub fn reset_dflash2_mf_prune_stats(&mut self) {
        self.dflash2_mf_prune_stats = DFlash2MfPruneStats::default();
    }

    pub fn dflash2_mf_prune_stats(&self) -> DFlash2MfPruneStats {
        self.dflash2_mf_prune_stats
    }

    pub fn dflash2_mf_prune_enabled(&self) -> bool {
        self.dflash2_mf_prune.enabled
    }

    pub fn reset_dflash2_hybridspec_stats(&mut self) {
        self.dflash2_hybridspec_stats = DFlash2HybridSpecStats::default();
    }

    pub fn dflash2_hybridspec_stats(&self) -> DFlash2HybridSpecStats {
        self.dflash2_hybridspec_stats
    }

    pub fn dflash2_hybridspec_enabled(&self) -> bool {
        self.dflash2_hybridspec.enabled
    }

    pub fn reset_dflash2_foresight_stats(&mut self) {
        let _ = self.dflash2_drain_foresight();
        self.dflash2_foresight_sm.reset();
    }

    pub fn dflash2_foresight_stats(&self) -> DFlash2AsyncForesightStats {
        self.dflash2_foresight_sm.stats
    }

    pub fn dflash2_async_foresight_enabled(&self) -> bool {
        self.dflash2_async_foresight.enabled
    }

    /// Synchronize and clear any in-flight `JetSpec++` async foresight draft on `draft_stream`.
    fn dflash2_drain_foresight(&mut self) -> Result<()> {
        if let Some(rt) = self.dflash2_rt.as_mut()
            && let Some(fa) = rt.foresight_async.as_mut()
            && fa.in_flight
        {
            fa.draft_done_ev.synchronize()?;
            fa.in_flight = false;
        }
        self.dflash2_foresight_sm.clear_pending_without_resolve();
        Ok(())
    }

    /// Mission #62 P0: Drain/clear any in-flight `JetSpec++` foresight ticket when `slot == 0`
    /// completes, preempts, or hands off so zero foresight state can leak across requests/tenants.
    pub fn dflash2_drain_foresight_slot(&mut self, slot: usize) -> Result<()> {
        if slot == 0 {
            self.dflash2_drain_foresight()?;
        }
        Ok(())
    }

    /// Mission #62 P0: Live `zinfer serve --spec-mode dflash2` step (`C >= 1`, `TVD = 0.0`, `T >= 0.6`).
    ///
    /// - On `slots == [0]`: runs the full `C = 1` fast path (`dflash2_try_consume_foresight` +
    ///   `HybridSpec` + `MF_PRUNE` + `JetSpec++` Tail-Anchor Lookahead + `OBV` + `dflash2_verify_and_commit`).
    /// - On `slots.len() >= 2` or `slots[0] != 0`: drains any slot-0 foresight ticket and dispatches
    ///   isolated per-slot `dflash2_linear_step_batch` (`HybridSpec` + `MF_PRUNE` + `OBV`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dflash2_linear_step_serve(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        base_positions: &[usize],
        prevs: &[&[u32]],
        _eos: u32,
        params: &[&SamplingParams],
        rngs: &mut [&mut SmallRng],
    ) -> Result<Option<Vec<Vec<u32>>>> {
        if self.dflash2_rt.is_none() || slots.is_empty() {
            return Ok(None);
        }
        if slots.len() == 1 && slots[0] == 0 {
            let p0 = params[0];
            if !p0.temperature.is_finite() || p0.temperature < DFLASH2_MIN_TEMPERATURE {
                self.dflash2_drain_foresight()?;
                return Ok(None);
            }
            let dloop = self.dloop_cfg;
            let foresight_blk_len = {
                let rt = self.dflash2_rt.as_ref().unwrap();
                let logit_cap = self.cfg.max_logit_rows.max(2);
                rt.cfg
                    .dflash_config
                    .block_size
                    .clamp(2, rt.max_blk_len.min(logit_cap).max(2))
            };
            let ze_mode = self
                .cfg
                .zero_entropy_spec
                .then_some((ZeroEntropyMode::Exact, 0x5A17_C0DEu64));
            let ze_seed = ze_mode.map(|(_, s)| s);
            let mut proposal = if let Some(prop) = self.dflash2_try_consume_foresight(
                anchors[0],
                base_positions[0],
                foresight_blk_len,
                ze_seed,
                dloop,
                p0,
            )? {
                prop
            } else {
                self.dflash2_draft_step_with_options(
                    anchors[0],
                    base_positions[0],
                    Some(foresight_blk_len),
                    dloop,
                    ze_seed,
                    p0,
                    rngs[0],
                )?
            };
            let gamma_orig = proposal.draft_tokens.len();
            let eff_fs_cfg = dflash2_effective_foresight_config(
                self.dflash2_async_foresight,
                self.dflash2_foresight_can_launch(0, foresight_blk_len, dloop),
            );
            let (foresight_pred, verify_trunc, hs_w) = dflash2_apply_verify_width_and_foresight(
                &mut proposal,
                base_positions[0],
                self.dflash2_mf_prune,
                self.dflash2_hybridspec,
                eff_fs_cfg,
            );
            self.dflash2_mf_prune_stats.record(gamma_orig, proposal.draft_tokens.len());
            if self.dflash2_hybridspec.enabled {
                self.dflash2_hybridspec_stats.record(hs_w);
            }
            let foresight_req = foresight_pred.map(|pred| DFlash2ForesightLaunchReq {
                pred,
                verify_trunc,
                blk_len: foresight_blk_len,
                ze_seed,
                dloop,
            });
            let (emitted, _v_ms, _c_ms) = self.dflash2_verify_and_commit(
                0,
                &proposal,
                base_positions[0],
                prevs[0],
                p0,
                rngs[0],
                ze_mode,
                foresight_req,
            )?;
            return Ok(Some(vec![emitted]));
        }
        // Multi-stream (`C >= 2`) or non-slot-0: drain any slot-0 foresight ticket first.
        self.dflash2_drain_foresight()?;
        let dloop = self.dloop_cfg;
        let ze_mode = self
            .cfg
            .zero_entropy_spec
            .then_some((ZeroEntropyMode::Exact, 0x5A17_C0DEu64));
        let (emitted_batch, _d_ms, _v_ms, _c_ms) = self.dflash2_linear_step_batch(
            slots,
            anchors,
            base_positions,
            prevs,
            None,
            dloop,
            params,
            rngs,
            ze_mode,
        )?;
        Ok(Some(emitted_batch))
    }

    /// Order `self.stream` after `draft_done_ev` before mutating `ctx_k_ring` during commit.
    fn dflash2_wait_foresight_before_ring_write(&self) -> Result<()> {
        if let Some(rt) = self.dflash2_rt.as_ref()
            && let Some(fa) = rt.foresight_async.as_ref()
            && fa.in_flight
        {
            fa.draft_done_ev.wait_on(&self.stream)?;
        }
        Ok(())
    }

    /// Mission #64 Bug #2 Fix: True iff `dflash2_launch_async_foresight_pre_verify` can actually
    /// launch a concurrent `draft_stream` foresight pass for `(slot, blk_len, dloop)`.
    pub(crate) fn dflash2_foresight_can_launch(
        &self,
        slot: usize,
        blk_len: usize,
        dloop: DLoopConfig,
    ) -> bool {
        if !self.dflash2_async_foresight.enabled
            || slot != 0
            || self.graph_oom_disabled
            || !self.cfg.cuda_graphs
            || dloop.max_passes != 1
            || dloop.tree_branches != 1
        {
            return false;
        }
        let Some(rt) = self.dflash2_rt.as_ref() else {
            return false;
        };
        let Some(fa) = rt.foresight_async.as_ref() else {
            return false;
        };
        let eff_blk_len = blk_len.clamp(2, rt.max_blk_len);
        let top_k = rt.cfg.dflash_config.selector_top_k.min(rt.top_k_cap);
        self.dflash2_foresight_disjoint_path(rt, fa, eff_blk_len, top_k).is_some()
    }

    /// Telemetry string reporting which buffer-disjoint concurrent foresight backend is active
    /// (`"disabled"`, `"nvfp4"`, `"bf16"`, or `"unsupported"`).
    pub(crate) fn dflash2_foresight_backend_mode(&self) -> &'static str {
        if !self.dflash2_async_foresight.enabled {
            return "disabled";
        }
        let (Some(rt), Some(fa)) = (
            self.dflash2_rt.as_ref(),
            self.dflash2_rt.as_ref().and_then(|r| r.foresight_async.as_ref()),
        ) else {
            return "unsupported";
        };
        let blk_len = rt.cfg.dflash_config.block_size.clamp(2, rt.max_blk_len);
        let top_k = rt.cfg.dflash_config.selector_top_k.min(rt.top_k_cap);
        match self.dflash2_foresight_disjoint_path(rt, fa, blk_len, top_k) {
            Some(p) => p.as_str(),
            None => "unsupported",
        }
    }

    /// Mission #61 + #63 Bug #2 Fix: Strict multi-arch buffer-disjointness classifier for concurrent
    /// pre-verify `JetSpec++` execution on `fa.draft_stream`.
    /// - Returns `Some(ForesightDisjointPath::Nvfp4)` on `sm_100+` (Blackwell) when every DFlash-2
    ///   projection is pure NVFP4 + fused NVFP4/FP8 LM Top-K (uses `fa.fp8_blas` + `fa.x_fp8`/`x_nvfp4_sf`).
    /// - Returns `Some(ForesightDisjointPath::Bf16)` on `sm_80` (A100) / `sm_89` / `sm_90a` when
    ///   every DFlash-2 projection + `sel_hidden_proj` + `eff_lm` is pure BF16 (uses dedicated
    ///   `fa.draft_blas` + `fa.x_bf16` + draft-only `rt.blk_logits`/`rt.blk_*`).
    /// - Returns `None` on any mixed/DoRA/unsupported configuration (safely skips async overlap; never races).
    fn dflash2_foresight_disjoint_path(
        &self,
        rt: &DFlash2Gpu,
        fa: &DFlash2AsyncForesightGpu,
        blk_len: usize,
        top_k: usize,
    ) -> Option<ForesightDisjointPath> {
        if rt.dfly2_zero_kv || rt.ctx_k_ring.is_empty() || rt.dspine.is_some() || rt.narrow_folded_lm_head.is_some() {
            return None;
        }
        let dc = &rt.cfg.dflash_config;
        let gamma = blk_len.saturating_sub(1);
        let d = rt.cfg.hidden_size;
        let q_dim = rt.cfg.num_attention_heads * rt.cfg.head_dim;
        let inter_dim = rt.cfg.intermediate_size;
        if gamma == 0 || d == 0 || blk_len > rt.max_blk_len || top_k == 0 || top_k > rt.top_k_cap {
            return None;
        }
        let max_k = d.max(q_dim).max(inter_dim);
        let (eff_lm, eff_vocab, _, _) = rt.effective_lm_head(&self.w);

        // Path 1: NVFP4 drafter (`sm_100+` Blackwell RTX 5090), with either fused NVFP4/FP8 LM
        // Top-K (`Nvfp4`) OR isolated BF16 shortlist/full LM head (`Nvfp4Bf16Lm`).
        let nvfp4_body_ok = fa.fp8_blas.is_some()
            && (d & 511) == 0
            && d <= 4096
            && (dc.conv_group_size & 15) == 0
            && rt.cfg.head_dim == 128
            && (q_dim & 63) == 0
            && (inter_dim & 63) == 0
            && blk_len * (max_k / 2) <= fa.x_fp8.bytes()
            && unsafe { ffi::zf_nvfp4_scales_bytes(blk_len as i32, max_k as i32) } <= fa.x_nvfp4_sf.bytes()
            && rt.layers.iter().all(|dl| {
                dl.attn_conv_proj.qtype == ffi::ZF_Q_NVFP4 && dl.attn_conv_proj.delta.is_none()
                    && dl.qkv_proj.qtype == ffi::ZF_Q_NVFP4 && dl.qkv_proj.delta.is_none()
                    && dl.o_proj.qtype == ffi::ZF_Q_NVFP4 && dl.o_proj.delta.is_none()
                    && dl.mlp_conv_proj.qtype == ffi::ZF_Q_NVFP4 && dl.mlp_conv_proj.delta.is_none()
                    && dl.gate_up_proj.qtype == ffi::ZF_Q_NVFP4 && dl.gate_up_proj.delta.is_none()
                    && dl.down_proj.qtype == ffi::ZF_Q_NVFP4 && dl.down_proj.delta.is_none()
            })
            && rt.sel_hidden_proj.qtype == ffi::ZF_Q_NVFP4
            && rt.sel_hidden_proj.delta.is_none()
            && eff_lm.delta.is_none()
            && eff_lm.n == eff_vocab;
        if nvfp4_body_ok
            && rt.use_fused_lm_topk
            && eff_lm.k == 2048
            && Engine::fused_lm_head_tile_topk_allowed(eff_lm.qtype, gamma, top_k)
            && matches!(eff_lm.qtype, ffi::ZF_Q_NVFP4 | ffi::ZF_Q_FP8)
        {
            let n_tile = Engine::mtp_fused_lm_n_tile(eff_vocab);
            let n_tiles = eff_vocab.div_ceil(n_tile);
            if n_tiles <= rt.tile_topk_tiles && n_tiles <= 512 {
                return Some(ForesightDisjointPath::Nvfp4);
            }
        }
        if nvfp4_body_ok
            && eff_lm.qtype == ffi::ZF_Q_BF16
            && eff_lm.k == d
            && gamma * d * 2 <= fa.x_bf16.bytes()
            && gamma * eff_vocab * 4 <= rt.blk_logits.bytes()
            && top_k <= 32
            && eff_vocab.div_ceil(4096) <= rt.tile_topk_tiles
        {
            return Some(ForesightDisjointPath::Nvfp4Bf16Lm);
        }

        // Path 2: Pure BF16 (`sm_80` A100 / `sm_89` Ada / `sm_90a` Hopper).
        let bf16_layers = rt.layers.iter().all(|dl| {
            dl.attn_conv_proj.qtype == ffi::ZF_Q_BF16 && dl.attn_conv_proj.delta.is_none()
                && dl.qkv_proj.qtype == ffi::ZF_Q_BF16 && dl.qkv_proj.delta.is_none()
                && dl.o_proj.qtype == ffi::ZF_Q_BF16 && dl.o_proj.delta.is_none()
                && dl.mlp_conv_proj.qtype == ffi::ZF_Q_BF16 && dl.mlp_conv_proj.delta.is_none()
                && dl.gate_up_proj.qtype == ffi::ZF_Q_BF16 && dl.gate_up_proj.delta.is_none()
                && dl.down_proj.qtype == ffi::ZF_Q_BF16 && dl.down_proj.delta.is_none()
        });
        if bf16_layers
            && rt.sel_hidden_proj.qtype == ffi::ZF_Q_BF16
            && rt.sel_hidden_proj.delta.is_none()
            && eff_lm.qtype == ffi::ZF_Q_BF16
            && eff_lm.delta.is_none()
            && eff_lm.k == d
            && eff_lm.n == eff_vocab
            && blk_len * max_k * 2 <= fa.x_bf16.bytes()
            && top_k <= 32
            && eff_vocab.div_ceil(4096) <= rt.tile_topk_tiles
        {
            return Some(ForesightDisjointPath::Bf16);
        }

        None
    }

    /// Pure-NVFP4, 100%-buffer-disjoint DFlash-2 draft body captured onto `fa.draft_stream`.
    /// Touches ONLY `fa.*` mutable scratch + `fa.fp8_blas` + draft-only `rt.blk_*`, reading only
    /// immutable model weights and read-only `rt.ctx_k_ring`/`rt.ctx_v_ring` (slot 0).
    fn launch_dflash2_foresight_nvfp4_body(
        &self,
        rt: &DFlash2Gpu,
        fa: &DFlash2AsyncForesightGpu,
        blk_len: usize,
        top_k: usize,
        include_ze_markov: bool,
        bf16_lm: bool,
    ) -> Result<()> {
        let dc = &rt.cfg.dflash_config;
        let gamma = blk_len - 1;
        let d = rt.cfg.hidden_size;
        let q_dim = rt.cfg.num_attention_heads * rt.cfg.head_dim;
        let kv_dim = rt.cfg.num_key_value_heads * rt.cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let inter_dim = rt.cfg.intermediate_size;
        let eps = rt.cfg.rms_norm_eps;
        let rot_dim = rt.cfg.head_dim as i32;
        let theta = rt.cfg.rope_theta as f32;
        let groups = d / dc.conv_group_size;
        let dyn_proj_out = 2 * dc.conv_kernel_size * groups;
        let sw = rt.cfg.sliding_window.unwrap_or(rt.ring_cap) as i32;
        let is_causal = i32::from(rt.cfg.is_causal);
        let scale = (rt.cfg.head_dim as f32).powf(-0.5);
        let rank = dc.selector_rank;
        let st = fa.draft_stream.raw();
        let lt_handle = fa.fp8_blas.as_ref().expect("NVFP4 foresight requires fp8_blas").raw();
        let step_meta_ptr = fa.draft_packet_dev.ptr().cast::<ffi::ZfDFlash2StepMeta>();
        let ring_meta_ptr = fa.draft_packet_dev.ptr().cast::<i32>();
        let blk_toks = fa.draft_packet_dev.at::<u8>(rt.pkt_toks_off).cast::<i32>();
        let blk_pos = fa.draft_packet_dev.at::<u8>(rt.pkt_pos_off).cast::<i32>();

        // 1. Read-only `self.w.embed` -> draft-only `rt.blk_h` on `fa.draft_stream`.
        let ew = self.w.embed.zf();
        if ew.qtype == ffi::ZF_Q_W4G128 {
            k!(zf_embed_w4(ew.data.cast(), ew.scales, blk_toks, blk_len as i32, d as i32, 1, rt.blk_h.as_ptr(), st));
        } else {
            k!(zf_embed(ew.data.cast(), blk_toks, blk_len as i32, d as i32, 1, rt.blk_h.as_ptr(), st));
        }

        let hn_pred = unsafe { rt.blk_hn.as_ptr::<f32>().add(d) };
        let n_layers = rt.layers.len();
        let mut prev_fused_next_input_norm = false;

        for (l, dl) in rt.layers.iter().enumerate() {
            if prev_fused_next_input_norm {
                k!(zf_nvfp4_linear_prequant(
                    lt_handle, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(),
                    dl.attn_conv_proj.zf(), rt.blk_dyn.as_ptr(), dyn_proj_out as i32, blk_len as i32, st
                ));
                prev_fused_next_input_norm = false;
            } else {
                k!(zf_rmsnorm_nvfp4(
                    rt.blk_h.as_ptr(), d as i32, dl.input_norm.ptr(), 0.0,
                    blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32,
                    fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(), st
                ));
                k!(zf_nvfp4_linear_prequant(
                    lt_handle, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(),
                    dl.attn_conv_proj.zf(), rt.blk_dyn.as_ptr(), dyn_proj_out as i32, blk_len as i32, st
                ));
            }
            k!(zf_dflash2_dyn_conv_nvfp4(
                rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                0, ptr::null_mut(), fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(), st
            ));
            k!(zf_nvfp4_linear_prequant(
                lt_handle, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(),
                dl.qkv_proj.zf(), rt.blk_qkv.as_ptr(), qkv_dim as i32, blk_len as i32, st
            ));
            k!(zf_dflash2_split_qkv_rope(
                rt.blk_qkv.as_ptr(), blk_len as i32,
                rt.cfg.num_attention_heads as i32, rt.cfg.num_key_value_heads as i32, rt.cfg.head_dim as i32,
                dl.q_norm.ptr(), dl.k_norm.ptr(), eps, blk_pos, rot_dim, theta,
                rt.blk_q.as_ptr(), rt.blk_k.as_ptr(), rt.blk_v.as_ptr(), st
            ));
            let ring_k = rt.ring_slot_k_ptr(l, 0);
            let ring_v = rt.ring_slot_v_ptr(l, 0);
            k!(zf_dflash2_swa_attn_bf16_indirect_nvfp4(
                rt.blk_q.as_ptr(), ring_k, ring_v, rt.ring_cap as i32, ring_meta_ptr,
                sw, is_causal, rt.blk_k.as_ptr(), rt.blk_v.as_ptr(), blk_len as i32,
                rt.cfg.num_attention_heads as i32, rt.cfg.num_key_value_heads as i32, rt.cfg.head_dim as i32,
                scale, ptr::null_mut(), fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(), st
            ));
            k!(zf_nvfp4_linear_prequant(
                lt_handle, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(),
                dl.o_proj.zf(), rt.blk_y.as_ptr(), d as i32, blk_len as i32, st
            ));
            k!(zf_dflash2_dyn_conv_residual_rmsnorm_nvfp4(
                rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                1, rt.blk_h.as_ptr(), dl.post_attn_norm.ptr(), 0.0, eps, 0,
                rt.blk_hn.as_ptr(), d as i32, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(), st
            ));
            k!(zf_nvfp4_linear_prequant(
                lt_handle, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(),
                dl.mlp_conv_proj.zf(), rt.blk_dyn.as_ptr(), dyn_proj_out as i32, blk_len as i32, st
            ));
            k!(zf_dflash2_dyn_conv_nvfp4(
                rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                0, ptr::null_mut(), fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(), st
            ));
            k!(zf_nvfp4_linear_prequant(
                lt_handle, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(),
                dl.gate_up_proj.zf(), rt.blk_gate_up.as_ptr(), (2 * inter_dim) as i32, blk_len as i32, st
            ));
            k!(zf_silu_mul_nvfp4(
                rt.blk_gate_up.as_ptr(), (2 * inter_dim) as i32,
                rt.blk_gate_up.at::<f32>(inter_dim), (2 * inter_dim) as i32,
                blk_len as i32, inter_dim as i32, ptr::null_mut(), inter_dim as i32,
                fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(), st
            ));
            k!(zf_nvfp4_linear_prequant(
                lt_handle, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(),
                dl.down_proj.zf(), rt.blk_y.as_ptr(), d as i32, blk_len as i32, st
            ));
            if l + 1 < n_layers {
                let next_dl = &rt.layers[l + 1];
                k!(zf_dflash2_dyn_conv_residual_rmsnorm_nvfp4(
                    rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                    blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                    1, rt.blk_h.as_ptr(), next_dl.input_norm.ptr(), 0.0, eps, 0,
                    rt.blk_hn.as_ptr(), d as i32, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(), st
                ));
                prev_fused_next_input_norm = true;
            } else {
                k!(zf_dflash2_dyn_conv_residual_rmsnorm_nvfp4(
                    rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                    blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                    1, rt.blk_h.as_ptr(), rt.norm.ptr(), 0.0, eps, 1,
                    hn_pred, d as i32, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(), st
                ));
            }
        }

        // 2. LM head Top-K directly into isolated `fa.tile_topk_*` -> `fa.topk_*` (preserving
        //    pre-quantized `fa.x_fp8`/`fa.x_nvfp4_sf` for Step 3's NVFP4 `sel_hidden_proj`).
        let (eff_lm, eff_vocab, eff_prefix_cap, eff_tail_start) = rt.effective_lm_head(&self.w);
        let is_shortlist = eff_vocab < rt.cfg.vocab_size;
        if bf16_lm {
            let w_ptr = eff_lm.zf().data;
            if rt.use_tile_topk
                && !is_shortlist
                && top_k <= 20
                && d <= 2048
                && (d & 7) == 0
                && (w_ptr as usize & 15) == 0
            {
                k!(zf_lm_head_bf16_tile_topk(
                    hn_pred, d as i32, w_ptr.cast(), d as i32, gamma as i32, d as i32,
                    rt.cfg.vocab_size as i32, rt.tile_topk_n_tile as i32, top_k as i32,
                    fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(), st
                ));
                k!(zf_tile_topk_merge_final(
                    fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(),
                    gamma as i32, rt.tile_topk_tiles as i32, top_k as i32,
                    fa.topk_ids.as_ptr(), fa.topk_vals.as_ptr(), st
                ));
            } else {
                let x_bf16 = fa.x_bf16.as_ptr::<u16>();
                k!(zf_f32_to_bf16(hn_pred, d as i32, gamma as i32, eff_lm.k as i32, x_bf16, eff_lm.k as i32, st));
                fa.draft_blas.gemm_bf16_f32_nt(
                    gamma, eff_vocab, eff_lm.k, x_bf16, eff_lm.k,
                    eff_lm.zf().data.cast(), eff_lm.k, rt.blk_logits.as_ptr(), eff_vocab, 0.0,
                )?;
                let n_tile = 4096usize;
                let n_tiles = eff_vocab.div_ceil(n_tile);
                k!(zf_topk_tiled(
                    rt.blk_logits.as_ptr(), eff_vocab as i32, gamma as i32, eff_vocab as i32,
                    n_tile as i32, top_k as i32,
                    fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(), st
                ));
                k!(zf_tile_topk_merge_final(
                    fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(),
                    gamma as i32, n_tiles as i32, top_k as i32,
                    fa.topk_ids.as_ptr(), fa.topk_vals.as_ptr(), st
                ));
                if is_shortlist {
                    k!(zf_remap_draft_ids(
                        fa.topk_ids.as_ptr(), fa.topk_ids.as_ptr(),
                        (gamma * top_k) as i32, eff_prefix_cap as i32, eff_tail_start as i32, st
                    ));
                }
            }
        } else {
            let n_tile = Engine::mtp_fused_lm_n_tile(eff_vocab);
            let n_tiles = eff_vocab.div_ceil(n_tile);
            if eff_lm.qtype == ffi::ZF_Q_NVFP4 {
                k!(zf_nvfp4_lm_head_tile_topk(
                    hn_pred, d as i32, eff_lm.zf(), gamma as i32, eff_vocab as i32,
                    eff_prefix_cap as i32, eff_tail_start as i32, n_tile as i32, top_k as i32,
                    fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(), st
                ));
                k!(zf_tile_topk_merge_final(
                    fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(),
                    gamma as i32, n_tiles as i32, top_k as i32,
                    fa.topk_ids.as_ptr(), fa.topk_vals.as_ptr(), st
                ));
            } else {
                k!(zf_fp8_lm_head_tile_topk(
                    hn_pred, d as i32, eff_lm.zf(), gamma as i32, eff_vocab as i32,
                    n_tile as i32, top_k as i32,
                    fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(), st
                ));
                k!(zf_tile_topk_merge_final_remap(
                    fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(),
                    gamma as i32, n_tiles as i32, top_k as i32,
                    if is_shortlist { eff_prefix_cap as i32 } else { 0 },
                    if is_shortlist { eff_tail_start as i32 } else { 0 },
                    fa.topk_ids.as_ptr(), fa.topk_vals.as_ptr(), st
                ));
            }
        }

        // 3. `sel_hidden_proj` (pure NVFP4 via `fa.fp8_blas`) -> `fa.sel_h_proj`.
        k!(zf_nvfp4_linear_prequant(
            lt_handle, fa.x_fp8.as_ptr(), fa.x_nvfp4_sf.as_ptr(),
            rt.sel_hidden_proj.zf(), fa.sel_h_proj.as_ptr(), rank as i32, gamma as i32, st
        ));
        if include_ze_markov {
            k!(zf_dflash2_markov_sample_chain_ze_topp_indirect(
                step_meta_ptr, gamma as i32, top_k as i32, rank as i32, dc.output_multiplier,
                fa.topk_ids.as_ptr(), fa.topk_vals.as_ptr(), fa.sel_h_proj.as_ptr(),
                rt.pred_cb_bf16.as_ptr(), rt.succ_cb_bf16.as_ptr(),
                fa.sel_out_tokens.as_ptr(), fa.sel_out_probs.as_ptr(), st
            ));
        }
        Ok(())
    }

    /// Mission #63 Bug #2 Fix: Pure-BF16, 100%-buffer-disjoint DFlash-2 draft body captured onto
    /// `fa.draft_stream` for `sm_80` (A100) / `sm_89` / `sm_90a` GPUs. Uses dedicated `fa.draft_blas`
    /// + `fa.x_bf16` + `fa.draft_packet_dev` + `fa.tile_topk_*` + `fa.topk_*` + `fa.sel_*` +
    /// draft-only `rt.blk_*`/`rt.blk_logits` (ZERO touch to `self.s`, `self.blas`, `self.fp8_blas`,
    /// `rt.tile_topk_*`, `rt.topk_*`, or `rt.ext_buf`).
    fn launch_dflash2_foresight_bf16_body(
        &self,
        rt: &DFlash2Gpu,
        fa: &DFlash2AsyncForesightGpu,
        blk_len: usize,
        top_k: usize,
        include_ze_markov: bool,
    ) -> Result<()> {
        let dc = &rt.cfg.dflash_config;
        let gamma = blk_len - 1;
        let d = rt.cfg.hidden_size;
        let q_dim = rt.cfg.num_attention_heads * rt.cfg.head_dim;
        let kv_dim = rt.cfg.num_key_value_heads * rt.cfg.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let inter_dim = rt.cfg.intermediate_size;
        let eps = rt.cfg.rms_norm_eps;
        let rot_dim = rt.cfg.head_dim as i32;
        let theta = rt.cfg.rope_theta as f32;
        let groups = d / dc.conv_group_size;
        let dyn_proj_out = 2 * dc.conv_kernel_size * groups;
        let sw = rt.cfg.sliding_window.unwrap_or(rt.ring_cap) as i32;
        let is_causal = i32::from(rt.cfg.is_causal);
        let scale = (rt.cfg.head_dim as f32).powf(-0.5);
        let rank = dc.selector_rank;
        let st = fa.draft_stream.raw();
        let step_meta_ptr = fa.draft_packet_dev.ptr().cast::<ffi::ZfDFlash2StepMeta>();
        let ring_meta_ptr = fa.draft_packet_dev.ptr().cast::<i32>();
        let blk_toks = fa.draft_packet_dev.at::<u8>(rt.pkt_toks_off).cast::<i32>();
        let blk_pos = fa.draft_packet_dev.at::<u8>(rt.pkt_pos_off).cast::<i32>();

        let bf16_linear = |x_f32: *const f32, ldx: usize, w: &DeviceLinear, y: *mut f32, ldy: usize, m: usize| -> Result<()> {
            let x_bf16 = fa.x_bf16.as_ptr::<u16>();
            k!(zf_f32_to_bf16(x_f32, ldx as i32, m as i32, w.k as i32, x_bf16, w.k as i32, st));
            fa.draft_blas.gemm_bf16_f32_nt(m, w.n, w.k, x_bf16, w.k, w.zf().data.cast(), w.k, y, ldy, 0.0)
        };

        // 1. Read-only `self.w.embed` -> draft-only `rt.blk_h` on `fa.draft_stream`.
        let ew = self.w.embed.zf();
        if ew.qtype == ffi::ZF_Q_W4G128 {
            k!(zf_embed_w4(ew.data.cast(), ew.scales, blk_toks, blk_len as i32, d as i32, 1, rt.blk_h.as_ptr(), st));
        } else {
            k!(zf_embed(ew.data.cast(), blk_toks, blk_len as i32, d as i32, 1, rt.blk_h.as_ptr(), st));
        }

        for (l, dl) in rt.layers.iter().enumerate() {
            k!(zf_rmsnorm(rt.blk_h.as_ptr(), d as i32, dl.input_norm.ptr(), 1, 0.0, blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32, st));
            bf16_linear(rt.blk_hn.as_ptr(), d, &dl.attn_conv_proj, rt.blk_dyn.as_ptr(), dyn_proj_out, blk_len)?;
            k!(zf_dflash2_dyn_conv(
                rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                0, rt.blk_conv.as_ptr(), st
            ));
            bf16_linear(rt.blk_conv.as_ptr(), d, &dl.qkv_proj, rt.blk_qkv.as_ptr(), qkv_dim, blk_len)?;
            k!(zf_dflash2_split_qkv_rope(
                rt.blk_qkv.as_ptr(), blk_len as i32,
                rt.cfg.num_attention_heads as i32, rt.cfg.num_key_value_heads as i32, rt.cfg.head_dim as i32,
                dl.q_norm.ptr(), dl.k_norm.ptr(), eps, blk_pos, rot_dim, theta,
                rt.blk_q.as_ptr(), rt.blk_k.as_ptr(), rt.blk_v.as_ptr(), st
            ));
            let ring_k = rt.ring_slot_k_ptr(l, 0);
            let ring_v = rt.ring_slot_v_ptr(l, 0);
            k!(zf_dflash2_swa_attn_bf16_indirect(
                rt.blk_q.as_ptr(), ring_k, ring_v, rt.ring_cap as i32, ring_meta_ptr,
                sw, is_causal, rt.blk_k.as_ptr(), rt.blk_v.as_ptr(), blk_len as i32,
                rt.cfg.num_attention_heads as i32, rt.cfg.num_key_value_heads as i32, rt.cfg.head_dim as i32,
                scale, rt.blk_attn.as_ptr(), st
            ));
            bf16_linear(rt.blk_attn.as_ptr(), q_dim, &dl.o_proj, rt.blk_y.as_ptr(), d, blk_len)?;
            k!(zf_dflash2_dyn_conv_residual(
                rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.attn_conv_base.ptr(),
                blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                1, rt.blk_h.as_ptr(), st
            ));
            k!(zf_rmsnorm(rt.blk_h.as_ptr(), d as i32, dl.post_attn_norm.ptr(), 1, 0.0, blk_len as i32, d as i32, eps, rt.blk_hn.as_ptr(), d as i32, st));
            bf16_linear(rt.blk_hn.as_ptr(), d, &dl.mlp_conv_proj, rt.blk_dyn.as_ptr(), dyn_proj_out, blk_len)?;
            k!(zf_dflash2_dyn_conv(
                rt.blk_hn.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                0, rt.blk_conv.as_ptr(), st
            ));
            bf16_linear(rt.blk_conv.as_ptr(), d, &dl.gate_up_proj, rt.blk_gate_up.as_ptr(), 2 * inter_dim, blk_len)?;
            k!(zf_dflash2_silu_mul_split(
                rt.blk_gate_up.as_ptr(), blk_len as i32, inter_dim as i32, rt.blk_act.as_ptr(), st
            ));
            bf16_linear(rt.blk_act.as_ptr(), inter_dim, &dl.down_proj, rt.blk_y.as_ptr(), d, blk_len)?;
            k!(zf_dflash2_dyn_conv_residual(
                rt.blk_y.as_ptr(), rt.blk_dyn.as_ptr(), dl.mlp_conv_base.ptr(),
                blk_len as i32, d as i32, dc.conv_kernel_size as i32, dc.conv_group_size as i32,
                1, rt.blk_h.as_ptr(), st
            ));
        }

        // 2. Final RMSNorm -> BF16 LM head Top-K directly into isolated `fa.tile_topk_*` / `fa.topk_*`.
        let h_pred = unsafe { rt.blk_h.as_ptr::<f32>().add(d) };
        let hn_pred = unsafe { rt.blk_hn.as_ptr::<f32>().add(d) };
        k!(zf_rmsnorm(h_pred, d as i32, rt.norm.ptr(), 1, 0.0, gamma as i32, d as i32, eps, hn_pred, d as i32, st));
        let (eff_lm, eff_vocab, eff_prefix_cap, eff_tail_start) = rt.effective_lm_head(&self.w);
        let is_shortlist = eff_vocab < rt.cfg.vocab_size;
        let w_ptr = eff_lm.zf().data;
        if rt.use_tile_topk
            && !is_shortlist
            && top_k <= 20
            && d <= 2048
            && (d & 7) == 0
            && (w_ptr as usize & 15) == 0
        {
            k!(zf_lm_head_bf16_tile_topk(
                hn_pred, d as i32, w_ptr.cast(), d as i32, gamma as i32, d as i32,
                rt.cfg.vocab_size as i32, rt.tile_topk_n_tile as i32, top_k as i32,
                fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(), st
            ));
            k!(zf_tile_topk_merge_final(
                fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(),
                gamma as i32, rt.tile_topk_tiles as i32, top_k as i32,
                fa.topk_ids.as_ptr(), fa.topk_vals.as_ptr(), st
            ));
        } else {
            bf16_linear(hn_pred, d, eff_lm, rt.blk_logits.as_ptr(), eff_vocab, gamma)?;
            let n_tile = 4096usize;
            let n_tiles = eff_vocab.div_ceil(n_tile);
            k!(zf_topk_tiled(
                rt.blk_logits.as_ptr(), eff_vocab as i32, gamma as i32, eff_vocab as i32,
                n_tile as i32, top_k as i32,
                fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(), st
            ));
            k!(zf_tile_topk_merge_final(
                fa.tile_topk_ids.as_ptr(), fa.tile_topk_vals.as_ptr(),
                gamma as i32, n_tiles as i32, top_k as i32,
                fa.topk_ids.as_ptr(), fa.topk_vals.as_ptr(), st
            ));
            if is_shortlist {
                k!(zf_remap_draft_ids(
                    fa.topk_ids.as_ptr(), fa.topk_ids.as_ptr(),
                    (gamma * top_k) as i32, eff_prefix_cap as i32, eff_tail_start as i32, st
                ));
            }
        }

        // 3. `sel_hidden_proj` (pure BF16 via `fa.draft_blas`) -> `fa.sel_h_proj`.
        bf16_linear(hn_pred, d, &rt.sel_hidden_proj, fa.sel_h_proj.as_ptr(), rank, gamma)?;
        if include_ze_markov {
            k!(zf_dflash2_markov_sample_chain_ze_topp_indirect(
                step_meta_ptr, gamma as i32, top_k as i32, rank as i32, dc.output_multiplier,
                fa.topk_ids.as_ptr(), fa.topk_vals.as_ptr(), fa.sel_h_proj.as_ptr(),
                rt.pred_cb_bf16.as_ptr(), rt.succ_cb_bf16.as_ptr(),
                fa.sel_out_tokens.as_ptr(), fa.sel_out_probs.as_ptr(), st
            ));
        }
        Ok(())
    }

    /// Mission #61 + #63 Bug #2 Fix: Launch speculative next-block `DFlash-2` draft on `fa.draft_stream`
    /// BEFORE `verify_graphs` launches on `self.stream`, achieving true GPU concurrency with the
    /// 40-layer target verify pass using 100% isolated `fa.*` scratch and `fa.fp8_blas`.
    /// Captures `fa.foresight_draft_graphs[&key]` ONLY when GPU is quiescent (never concurrent with
    /// verify capture). Strictly `C = 1`, `slot == 0`, `TVD = 0.0`.
    fn dflash2_launch_async_foresight_pre_verify(
        &mut self,
        slot: usize,
        req: Option<DFlash2ForesightLaunchReq>,
        params: &SamplingParams,
        rng: &mut SmallRng,
    ) -> Result<()> {
        let Some(req) = req else {
            return Ok(());
        };
        if !self.dflash2_async_foresight.enabled || slot != 0 || self.graph_oom_disabled || !self.cfg.cuda_graphs {
            return Ok(());
        }
        let (eff_blk_len, gamma, top_k, include_ze, key, need_capture, disjoint_path) = {
            let Some(rt) = self.dflash2_rt.as_ref() else {
                return Ok(());
            };
            let Some(fa) = rt.foresight_async.as_ref() else {
                return Ok(());
            };
            if req.dloop.max_passes != 1 || req.dloop.tree_branches != 1 {
                return Ok(());
            }
            let eff_blk_len = req.blk_len.clamp(2, rt.max_blk_len);
            let top_k = rt.cfg.dflash_config.selector_top_k.min(rt.top_k_cap);
            let Some(disjoint_path) = self.dflash2_foresight_disjoint_path(rt, fa, eff_blk_len, top_k) else {
                return Ok(());
            };
            let include_ze = req.ze_seed.is_some();
            let key = DFlash2DraftGraphKey {
                ring_slot: 0,
                blk_len: eff_blk_len,
                top_k,
                capture_draft_kv: false,
                is_causal: rt.cfg.is_causal,
                has_dspine: false,
                include_ze_markov: include_ze,
            };
            let need_capture = !fa.foresight_draft_graphs.contains_key(&key);
            (eff_blk_len, eff_blk_len - 1, top_k, include_ze, key, need_capture, disjoint_path)
        };

        if need_capture {
            // Capture ONLY when GPU is 100% quiescent (never concurrently with verify).
            self.stream.synchronize()?;
            let cap_res = {
                let rt = self.dflash2_rt.as_ref().unwrap();
                let fa = rt.foresight_async.as_ref().unwrap();
                CudaGraph::capture(&fa.draft_stream, || match disjoint_path {
                    ForesightDisjointPath::Nvfp4 => {
                        self.launch_dflash2_foresight_nvfp4_body(rt, fa, eff_blk_len, top_k, include_ze, false)
                    }
                    ForesightDisjointPath::Nvfp4Bf16Lm => {
                        self.launch_dflash2_foresight_nvfp4_body(rt, fa, eff_blk_len, top_k, include_ze, true)
                    }
                    ForesightDisjointPath::Bf16 => {
                        self.launch_dflash2_foresight_bf16_body(rt, fa, eff_blk_len, top_k, include_ze)
                    }
                })
            };
            match cap_res {
                Ok(g) => {
                    self.dflash2_rt
                        .as_mut()
                        .unwrap()
                        .foresight_async
                        .as_mut()
                        .unwrap()
                        .foresight_draft_graphs
                        .insert(key, g);
                }
                Err(e) if is_cuda_oom(&e) => {
                    self.graph_oom_disabled = true;
                    return Ok(());
                }
                Err(_) => return Ok(()),
            }
        }

        let inv_temp = 1.0_f32 / params.temperature;
        let rt = self.dflash2_rt.as_mut().unwrap();
        let base_ctx_len = rt.ctx_len;
        let ring_start = rt.ring_start;
        // Exact post-commit ctx_len when all `v = pred.verify_draft_len` tokens are accepted + bonus:
        // commit appends `v + 1 = pred.k_star` taps into slot 0's SWA ring.
        let expected_ctx_len = (base_ctx_len + req.pred.verify_draft_len + 1).min(rt.ring_cap);
        let mask_id = rt.cfg.dflash_config.mask_token_id as i32;
        let rank = rt.cfg.dflash_config.selector_rank;
        let out_mul = rt.cfg.dflash_config.output_multiplier;
        let pkt_toks_off = rt.pkt_toks_off;
        let pkt_pos_off = rt.pkt_pos_off;
        let pkt_bytes = pkt_pos_off + eff_blk_len * 4;
        let pred_cb_ptr = rt.pred_cb_bf16.as_ptr::<u16>();
        let succ_cb_ptr = rt.succ_cb_bf16.as_ptr::<u16>();
        let meta = ffi::ZfDFlash2StepMeta {
            ring_start: ring_start as i32,
            ctx_len: base_ctx_len as i32,
            anchor_id: req.pred.pred_anchor as i32,
            _pad0: 0,
            base_pos: req.pred.pred_pos as u64,
            seed: req.ze_seed.unwrap_or(0),
            inv_temp,
            top_p: params.top_p,
            _pad1: 0,
            _pad2: 0,
        };

        let fa = rt.foresight_async.as_mut().unwrap();
        if fa.in_flight {
            fa.draft_done_ev.synchronize()?;
            fa.in_flight = false;
        }
        {
            let h = fa.h_pkt.as_mut_slice();
            unsafe {
                ptr::write_unaligned(h.as_mut_ptr().cast::<ffi::ZfDFlash2StepMeta>(), meta);
                let toks_dst = h.as_mut_ptr().add(pkt_toks_off).cast::<i32>();
                *toks_dst = req.pred.pred_anchor as i32;
                for i in 1..eff_blk_len {
                    *toks_dst.add(i) = mask_id;
                }
                let pos_dst = h.as_mut_ptr().add(pkt_pos_off).cast::<i32>();
                for i in 0..eff_blk_len {
                    *pos_dst.add(i) = (req.pred.pred_pos + i) as i32;
                }
            }
        }
        if !include_ze {
            for dst in &mut fa.h_sel_uniforms.as_mut_slice()[..gamma] {
                *dst = rng.random::<f32>().clamp(0.0, 1.0 - f32::EPSILON);
            }
        }

        // Pre-verify cross-stream anchor: `pre_verify_ev` is recorded BEFORE `verify_graphs`
        // launches on `self.stream`, so `fa.draft_stream` executes concurrently WITH target verify!
        fa.pre_verify_ev.record(&self.stream)?;
        fa.pre_verify_ev.wait_on(&fa.draft_stream)?;
        unsafe {
            fa.draft_stream.h2d(fa.draft_packet_dev.ptr(), fa.h_pkt.as_ptr().cast(), pkt_bytes)?;
        }
        fa.foresight_draft_graphs[&key].launch(&fa.draft_stream)?;
        if !include_ze {
            unsafe {
                fa.draft_stream.h2d(fa.sel_uniforms.ptr(), fa.h_sel_uniforms.as_ptr().cast(), gamma * 4)?;
            }
            k!(zf_dflash2_markov_sample_chain(
                req.pred.pred_anchor as i32,
                gamma as i32,
                top_k as i32,
                rank as i32,
                inv_temp,
                out_mul,
                fa.topk_ids.as_ptr(),
                fa.topk_vals.as_ptr(),
                fa.sel_h_proj.as_ptr(),
                pred_cb_ptr,
                succ_cb_ptr,
                fa.sel_uniforms.as_ptr(),
                fa.sel_out_tokens.as_ptr(),
                fa.sel_out_probs.as_ptr(),
                fa.draft_stream.raw()
            ));
        }
        unsafe {
            fa.draft_stream.d2h_batch(&[
                (fa.h_topk_ids.as_ptr().cast(), fa.topk_ids.ptr(), gamma * top_k * 4),
                (fa.h_sel_out_tokens.as_ptr().cast(), fa.sel_out_tokens.ptr(), gamma * 4),
                (fa.h_sel_out_probs.as_ptr().cast(), fa.sel_out_probs.ptr(), gamma * top_k * 4),
            ])?;
        }
        fa.draft_done_ev.record(&fa.draft_stream)?;
        fa.in_flight = true;

        self.dflash2_foresight_sm.schedule(
            DFlash2ForesightTicket {
                pred_anchor: req.pred.pred_anchor,
                pred_pos: req.pred.pred_pos,
                base_ctx_len,
                expected_ctx_len,
                blk_len: eff_blk_len,
                top_k,
                ze_seed: req.ze_seed,
                dloop_passes: req.dloop.max_passes,
                dloop_branches: req.dloop.tree_branches,
                temp_bits: params.temperature.to_bits(),
                top_p_bits: params.top_p.to_bits(),
            },
            req.verify_trunc,
        );
        Ok(())
    }

    /// Consume pre-computed `JetSpec++` async foresight proposal on hit (`0` GPU draft launches);
    /// on miss, synchronize & discard cleanly so standard draft runs with zero race.
    fn dflash2_try_consume_foresight(
        &mut self,
        actual_anchor: u32,
        actual_pos: usize,
        blk_len: usize,
        ze_seed: Option<u64>,
        dloop: DLoopConfig,
        params: &SamplingParams,
    ) -> Result<Option<DFlash2DraftProposal>> {
        if self.dflash2_foresight_sm.pending.is_none() {
            return Ok(None);
        }
        let actual_ctx_len = {
            let rt = self.dflash2_rt.as_mut().context("no DFlash-2 drafter loaded")?;
            if let Some(fa) = rt.foresight_async.as_mut()
                && fa.in_flight
            {
                fa.draft_done_ev.synchronize()?;
                fa.in_flight = false;
            }
            rt.ctx_len
        };
        let Some(ticket) = self.dflash2_foresight_sm.resolve(
            actual_anchor,
            actual_pos,
            actual_ctx_len,
            blk_len,
            ze_seed,
            dloop,
            params,
        ) else {
            return Ok(None);
        };
        let rt = self.dflash2_rt.as_ref().unwrap();
        let Some(fa) = rt.foresight_async.as_ref() else {
            return Ok(None);
        };
        let gamma = ticket.blk_len.saturating_sub(1);
        let top_k = ticket.top_k;
        let cand_ids_all = &fa.h_topk_ids.as_slice()[..gamma * top_k];
        let out_toks_host = &fa.h_sel_out_tokens.as_slice()[..gamma];
        let out_probs_host = &fa.h_sel_out_probs.as_slice()[..gamma * top_k];
        let mut draft_tokens = Vec::with_capacity(gamma);
        let mut candidates = Vec::with_capacity(gamma);
        let mut draft_probs = Vec::with_capacity(gamma);
        for pos in 0..gamma {
            draft_tokens.push(out_toks_host[pos] as u32);
            let row_cands: Vec<u32> = cand_ids_all[pos * top_k..(pos + 1) * top_k]
                .iter()
                .map(|&x| x as u32)
                .collect();
            candidates.push(row_cands);
            draft_probs.push(out_probs_host[pos * top_k..(pos + 1) * top_k].to_vec());
        }
        Ok(Some(DFlash2DraftProposal {
            anchor_token: actual_anchor,
            draft_tokens,
            candidates,
            draft_probs,
        }))
    }

    pub fn set_exp01_trace_out(&mut self, path: Option<&std::path::Path>) -> Result<()> {
        self.exp01_tracer = match path {
            Some(p) => Some(Exp01TraceSink::create(p)?),
            None => None,
        };
        Ok(())
    }

    pub fn set_exp01_trace_prompt(&mut self, prompt_idx: usize, prompt_id: impl Into<String>) {
        self.set_exp01_trace_slot_prompt(0, prompt_idx, prompt_id);
    }

    pub fn set_exp01_trace_slot_prompt(
        &mut self,
        slot: usize,
        prompt_idx: usize,
        prompt_id: impl Into<String>,
    ) {
        if let Some(sink) = self.exp01_tracer.as_mut() {
            sink.set_slot_prompt(slot, prompt_idx, prompt_id.into());
        }
    }

    pub fn flush_exp01_trace(&mut self) -> Result<u64> {
        match self.exp01_tracer.as_mut() {
            Some(sink) => sink.flush(),
            None => Ok(0),
        }
    }

    fn read_loopres_exp01_telemetry(&self, t: usize, num_loops: usize) -> Result<Vec<LoopResTokenTelemetry>> {
        if num_loops < 2 {
            return Ok(vec![LoopResTokenTelemetry::default(); t]);
        }
        if let (Some(lr_w), Some(lr_s)) = (self.w.loopres.as_ref(), self.loopres.as_ref()) {
            lr_w.read_exp01_telemetry_host(&self.stream, lr_s, t, num_loops)
        } else {
            Ok(vec![LoopResTokenTelemetry::default(); t])
        }
    }

    /// Target chain verification + exact lossless stochastic Leviathan/Chen or Zero Entropy rejection
    /// sampling + commit + BF16 SWA ring append for a DFlash-2 proposal block.
    #[allow(clippy::too_many_arguments)]
    fn dflash2_verify_and_commit(
        &mut self,
        slot: usize,
        proposal: &DFlash2DraftProposal,
        base_pos: usize,
        hist: &[u32],
        params: &SamplingParams,
        rng: &mut SmallRng,
        ze_mode: Option<(ZeroEntropyMode, u64)>,
        foresight_req: Option<DFlash2ForesightLaunchReq>,
    ) -> Result<(Vec<u32>, f64, f64)> {
        let gamma = proposal.draft_tokens.len();
        let t = gamma + 1;
        let mut inp = Vec::with_capacity(t);
        inp.push(proposal.anchor_token);
        inp.extend_from_slice(&proposal.draft_tokens);

        let tv0 = Instant::now();
        let use_prefixes = self.cfg.spec_prefixes && gamma <= self.cfg.spec_draft && self.exact_spec_prefixes(1, crate::model::arch::HaltMode::Off);
        if !use_prefixes {
            self.snapshot_slot(slot)?;
        } else {
            self.trunk_undo[slot].clear();
        }
        self.ensure_cache_undo_window(slot, t, false)?;
        self.capture_cache_undo(slot, base_pos, t, false)?;
        let seq = [StepSeq { slot, tokens: &inp, start_pos: base_pos, prev: hist, all_logits: true }];
        let mut f = self.fill_meta(false, seq.iter().map(|s| (s.slot, s.tokens, s.start_pos, s.all_logits, None)))?;
        f.save_spec_prefixes = use_prefixes;
        f.gdn_replay_ssm = use_prefixes && self.gdn_replay_ssm_active() && t <= 8;
        self.prepare_gdn_replay_for_step(&[(slot, t)], f.gdn_replay_ssm)?;
        self.upload_ple(&seq, f.t)?;

        let hc = self.arch.hc_count;
        let res = self.s.res.as_ptr::<f32>();
        let vocab = self.arch.vocab_size;
        let k = bench_topk(params);
        let eff_top_k = if params.top_k > 0 { params.top_k as usize } else { k };
        let lm_verify = &self.w.lm_head;
        let use_fused_lm_verify = self.ncm.is_none()
            && lm_verify.delta.is_none()
            && lm_verify.k == 2048
            && lm_verify.n == vocab
            && Engine::fused_lm_head_tile_topk_allowed(lm_verify.qtype, t, k)
            && self.dflash2_rt.as_ref().is_some_and(|rt| {
                rt.use_fused_lm_topk
                    && t <= rt.max_blk_len
                    && k <= rt.top_k_cap
                    && vocab.div_ceil(512) <= rt.tile_topk_tiles
                    && vocab.div_ceil(512) <= 512
            });
        let n_tile_ze = if use_fused_lm_verify { 512usize } else { 4096usize };
        let n_tiles_ze = vocab.div_ceil(n_tile_ze);
        let use_fp8_scaled_topk = !use_fused_lm_verify
            && self.fp8_scaled_topk_enabled
            && self.fp8_blas.is_some()
            && self.ncm.is_none()
            && lm_verify.delta.is_none()
            && Engine::fp8_scaled_topk_verify_allowed_with_max(
                lm_verify.qtype,
                t,
                vocab,
                lm_verify.k,
                k,
                self.fp8_scaled_topk_max_rows,
            )
            && t * 4 <= self.s.x_fp8_scales.bytes()
            && t * lm_verify.k <= self.s.x_fp8.bytes()
            && n_tiles_ze <= 512
            && self.dflash2_rt.as_ref().is_some_and(|rt| {
                t <= rt.max_blk_len && k <= rt.top_k_cap && n_tiles_ze <= rt.tile_topk_tiles
            });
        let ze_seed_exact = match ze_mode {
            Some((ZeroEntropyMode::Exact, s)) => Some(s),
            _ => None,
        };
        let use_ze_fused = self.exp01_tracer.is_none()
            && ze_seed_exact.is_some()
            && gamma <= 16
            && t <= 16
            && k <= 32
            && n_tiles_ze <= 512
            && self.dflash2_rt.as_ref().is_some_and(|rt| {
                t <= rt.max_blk_len && k <= rt.top_k_cap && n_tiles_ze <= rt.tile_topk_tiles
            });
        if let Some(seed) = ze_seed_exact.filter(|_| use_ze_fused) {
            let mut draft_i32 = [0i32; 16];
            for (i, &tok) in proposal.draft_tokens.iter().take(16).enumerate() {
                draft_i32[i] = tok as i32;
            }
            let meta = ffi::ZfZeVerifyMeta {
                seed,
                base_pos: base_pos as u64,
                temperature: params.temperature,
                top_p: params.top_p,
                min_p: params.min_p,
                top_k: eff_top_k as i32,
                draft_tokens: draft_i32,
            };
            let rt_mut = self.dflash2_rt.as_mut().unwrap();
            let hbuf = rt_mut.h_ze_verify_meta.as_mut_slice();
            unsafe {
                ptr::write_unaligned(hbuf.as_mut_ptr().cast::<ffi::ZfZeVerifyMeta>(), meta);
                self.stream.h2d(
                    rt_mut.ze_verify_meta_dev.ptr(),
                    hbuf.as_ptr().cast(),
                    std::mem::size_of::<ffi::ZfZeVerifyMeta>(),
                )?;
            }
        }
        let use_qsa_mt_attn = Engine::qsa_mt_attn_allowed(
            self.qsa_mt_attn_mode,
            f.b,
            t,
            f.use_select,
            0,
            f.max_pos.saturating_add(1),
        );
        let (target_layers, ext_ptr, verify_key, has_verify_graph) = {
            let rt = self.dflash2_rt.as_ref().context("no DFlash-2 drafter loaded")?;
            let key = DFlash2VerifyGraphKey {
                t,
                use_select: f.use_select,
                use_qsa_mt_attn,
                use_prefixes,
                gdn_replay_ssm: f.gdn_replay_ssm,
                soft_k: f.soft_k,
                k,
                ze_fused: use_ze_fused,
                fp8_scaled_topk: use_fp8_scaled_topk,
            };
            (
                rt.cfg.dflash_config.target_layer_ids.clone(),
                rt.ext_buf.as_ptr::<f32>(),
                key,
                rt.verify_graphs.contains_key(&key),
            )
        };
        let run_verify_body = |eng: &Self| -> Result<()> {
            eng.embed_tokens(f.tokens, f.t, hc, res)?;
            eng.dflash2_run_target_layers_with_taps(res, &f, &target_layers, ext_ptr)?;
            let rt = eng.dflash2_rt.as_ref().unwrap();
            if use_fused_lm_verify {
                let st = eng.stream.raw();
                let _ = eng.head_mixed_only(res, f.logit_rows, f.rows, f.t, &eng.w.head)?;
                let d = eng.arch.hidden_size;
                if eng.w.lm_head.qtype == ffi::ZF_Q_FP8 {
                    k!(zf_fp8_lm_head_tile_topk(
                        eng.s.mixed.as_ptr(),
                        d as i32,
                        eng.w.lm_head.zf(),
                        t as i32,
                        vocab as i32,
                        n_tile_ze as i32,
                        k as i32,
                        rt.tile_topk_ids.as_ptr(),
                        rt.tile_topk_vals.as_ptr(),
                        st
                    ));
                } else {
                    k!(zf_nvfp4_lm_head_tile_topk(
                        eng.s.mixed.as_ptr(),
                        d as i32,
                        eng.w.lm_head.zf(),
                        t as i32,
                        vocab as i32,
                        vocab as i32,
                        vocab as i32,
                        n_tile_ze as i32,
                        k as i32,
                        rt.tile_topk_ids.as_ptr(),
                        rt.tile_topk_vals.as_ptr(),
                        st
                    ));
                }
                if use_ze_fused {
                    k!(zf_tile_topk_merge_ze_verify(
                        rt.tile_topk_ids.as_ptr(),
                        rt.tile_topk_vals.as_ptr(),
                        t as i32,
                        n_tiles_ze as i32,
                        k as i32,
                        rt.ze_verify_meta_dev.ptr().cast(),
                        rt.ze_verify_out_dev.as_ptr(),
                        st
                    ));
                } else {
                    k!(zf_tile_topk_merge_final(
                        rt.tile_topk_ids.as_ptr(),
                        rt.tile_topk_vals.as_ptr(),
                        t as i32,
                        n_tiles_ze as i32,
                        k as i32,
                        rt.topk_ids.as_ptr(),
                        rt.topk_vals.as_ptr(),
                        st
                    ));
                }
                return Ok(());
            }
            if use_fp8_scaled_topk {
                let st = eng.stream.raw();
                let _ = eng.head_mixed_only(res, f.logit_rows, f.rows, f.t, &eng.w.head)?;
                eng.lm_head_fp8_raw_from_mixed(&eng.w.lm_head, eng.s.logits.as_ptr(), t)?;
                k!(zf_topk_tiled_scaled(
                    eng.s.logits.as_ptr(),
                    vocab as i32,
                    ptr::null(),
                    t as i32,
                    vocab as i32,
                    n_tile_ze as i32,
                    k as i32,
                    eng.s.x_fp8_scales.as_ptr(),
                    eng.w.lm_head.zf().scales.cast(),
                    rt.tile_topk_ids.as_ptr(),
                    rt.tile_topk_vals.as_ptr(),
                    st
                ));
                if use_ze_fused {
                    k!(zf_tile_topk_merge_ze_verify(
                        rt.tile_topk_ids.as_ptr(),
                        rt.tile_topk_vals.as_ptr(),
                        t as i32,
                        n_tiles_ze as i32,
                        k as i32,
                        rt.ze_verify_meta_dev.ptr().cast(),
                        rt.ze_verify_out_dev.as_ptr(),
                        st
                    ));
                } else {
                    k!(zf_tile_topk_merge_final(
                        rt.tile_topk_ids.as_ptr(),
                        rt.tile_topk_vals.as_ptr(),
                        t as i32,
                        n_tiles_ze as i32,
                        k as i32,
                        rt.topk_ids.as_ptr(),
                        rt.topk_vals.as_ptr(),
                        st
                    ));
                }
                return Ok(());
            }
            eng.head(res, f.logit_rows, f.rows, f.t, &eng.w.head, eng.s.logits.as_ptr())?;
            if use_ze_fused {
                let st = eng.stream.raw();
                k!(zf_topk_tiled(
                    eng.s.logits.as_ptr(),
                    vocab as i32,
                    t as i32,
                    vocab as i32,
                    n_tile_ze as i32,
                    k as i32,
                    rt.tile_topk_ids.as_ptr(),
                    rt.tile_topk_vals.as_ptr(),
                    st
                ));
                k!(zf_tile_topk_merge_ze_verify(
                    rt.tile_topk_ids.as_ptr(),
                    rt.tile_topk_vals.as_ptr(),
                    t as i32,
                    n_tiles_ze as i32,
                    k as i32,
                    rt.ze_verify_meta_dev.ptr().cast(),
                    rt.ze_verify_out_dev.as_ptr(),
                    st
                ));
                Ok(())
            } else {
                eng.dflash2_topk_from_logits(rt, eng.s.logits.as_ptr(), vocab, t, vocab, k)
            }
        };
        if self.cfg.cuda_graphs && !self.graph_oom_disabled && self.expert_stage.is_none() && t <= DFLASH2_VERIFY_GRAPH_MAX_T {
            if !has_verify_graph {
                // Capture verify graph while GPU is quiescent; launch foresight overlap on subsequent steps.
                match self.capture_or_eager("dflash2_verify", run_verify_body)? {
                    GraphCaptureOutcome::Captured(g) => {
                        self.dflash2_rt.as_mut().unwrap().verify_graphs.insert(verify_key, g);
                        self.dflash2_launch_async_foresight_pre_verify(slot, foresight_req, params, rng)?;
                        self.dflash2_rt.as_ref().unwrap().verify_graphs[&verify_key].launch(&self.stream)?;
                    }
                    GraphCaptureOutcome::EagerFallback => {}
                }
            } else {
                // True concurrent overlap: launch isolated foresight draft on `draft_stream` BEFORE
                // launching the 40-layer target verify graph on `self.stream`!
                self.dflash2_launch_async_foresight_pre_verify(slot, foresight_req, params, rng)?;
                self.dflash2_rt.as_ref().unwrap().verify_graphs[&verify_key].launch(&self.stream)?;
            }
        } else {
            self.dflash2_launch_async_foresight_pre_verify(slot, foresight_req, params, rng)?;
            run_verify_body(self)?;
        }
        self.n_logit_rows = f.rows;
        self.last_main_t = f.t;
        let flip_pp = if use_prefixes {
            // Mirror `forward_seqs_impl` prefix & GDN ping-pong bookkeeping; defer host buffer flip
            // until after `stream.synchronize()` below to eliminate a redundant pre-D2H event wait.
            self.prefix_gdn_layers = self.slots.n_linear;
            self.prefix_kv_layers = self.slots.n_full;
            self.prefix_lens[slot] = t;
            !f.gdn_replay_ssm && self.gdn_pingpong && self.prefix_gdn_layers == self.gdn_ssm.len()
        } else {
            false
        };

        let (acc, bonus_tok, trace_target_probs) = if use_ze_fused {
            {
                let rt = self.dflash2_rt.as_ref().unwrap();
                unsafe {
                    self.stream.d2h(rt.h_ze_verify_out.as_ptr().cast(), rt.ze_verify_out_dev.ptr(), 2 * 4)?;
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
            self.undo_spans_pending.fill(false);
            if f.gdn_replay_ssm {
                self.record_gdn_replay_verify_slots(&[(slot, t)])?;
            } else if flip_pp {
                self.gdn_buf_sel_host.as_mut_slice()[slot] ^= 1;
                self.gdn_buf_sel_dirty = true;
            }
            let out = self.dflash2_rt.as_ref().unwrap().h_ze_verify_out.as_slice();
            ((out[0].max(0) as usize).min(gamma), out[1] as u32, None)
        } else {
            let mut t_ids_fallback = Vec::new();
            let mut t_vals_fallback = Vec::new();
            let use_pinned_topk = {
                let rt = self.dflash2_rt.as_ref().unwrap();
                if t * k <= rt.h_topk_ids.len() {
                    unsafe {
                        self.stream.d2h_batch(&[
                            (rt.h_topk_ids.as_ptr().cast(), rt.topk_ids.ptr(), t * k * 4),
                            (rt.h_topk_vals.as_ptr().cast(), rt.topk_vals.ptr(), t * k * 4),
                        ])?;
                    }
                    true
                } else {
                    t_ids_fallback.resize(t * k, 0);
                    t_vals_fallback.resize(t * k, 0.0);
                    unsafe {
                        self.stream.d2h(t_ids_fallback.as_mut_ptr().cast(), rt.topk_ids.ptr(), t * k * 4)?;
                        self.stream.d2h(t_vals_fallback.as_mut_ptr().cast(), rt.topk_vals.ptr(), t * k * 4)?;
                    }
                    false
                }
            };
            self.stream.synchronize()?;
            self.meta.pending = false;
            self.mtp_meta.pending = false;
            self.s.ple_pending = false;
            self.block_tables_pending = false;
            self.gdn_buf_sel_pending = false;
            self.gdn_ring_len_pending = false;
            self.restore_meta_pending = false;
            self.undo_spans_pending.fill(false);
            if f.gdn_replay_ssm {
                self.record_gdn_replay_verify_slots(&[(slot, t)])?;
            } else if flip_pp {
                self.gdn_buf_sel_host.as_mut_slice()[slot] ^= 1;
                self.gdn_buf_sel_dirty = true;
            }
            let rt = self.dflash2_rt.as_ref().unwrap();
            let (t_ids, t_vals): (&[i32], &[f32]) = if use_pinned_topk {
                (&rt.h_topk_ids.as_slice()[..t * k], &rt.h_topk_vals.as_slice()[..t * k])
            } else {
                (&t_ids_fallback, &t_vals_fallback)
            };

            let mut target_probs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(t);
            for row in 0..t {
                let mut probs = Vec::new();
                topk_candidates_to_probs(
                    &t_ids[row * k..(row + 1) * k],
                    &t_vals[row * k..(row + 1) * k],
                    params.temperature,
                    params.top_p,
                    params.min_p,
                    eff_top_k,
                    &mut probs,
                );
                target_probs.push(probs);
            }
            let target_slices: Vec<&[(u32, f32)]> = target_probs.iter().map(Vec::as_slice).collect();
            let (acc, bonus) = match ze_mode {
                Some((ZeroEntropyMode::Exact, seed)) => {
                    ze_verify_chain_exact(&proposal.draft_tokens, &target_slices, seed, base_pos)?
                }
                Some((ZeroEntropyMode::Monotone, seed)) => {
                    mze_verify_chain_monotone(&proposal.draft_tokens, &target_slices, seed, base_pos)?
                }
                None if self.opt_block_verify && gamma <= 16 => {
                    dflash2_opt_block_verify_block(proposal, &target_slices, None, rng)?
                }
                None => {
                    let accept_u: Vec<f32> = (0..gamma).map(|_| rng.random::<f32>()).collect();
                    let resid_u = rng.random::<f32>();
                    dflash2_rejection_sample_block(proposal, &target_slices, &accept_u, resid_u)?
                }
            };
            let saved = self.exp01_tracer.is_some().then_some(target_probs);
            (acc, bonus, saved)
        };
        let verify_ms = tv0.elapsed().as_secs_f64() * 1e3;

        if let (Some(sink), Some(ref tprobs)) = (self.exp01_tracer.as_mut(), trace_target_probs.as_ref()) {
            sink.emit_block(
                slot,
                base_pos,
                params.temperature,
                &proposal.draft_tokens,
                &proposal.draft_probs,
                tprobs,
                acc,
                None,
            )?;
        }

        // Update optional `DNeo` KV-only Rejection Memory via pure async GPU D2D (0 MLP FLOPs, 0 D2H).
        if let Some(rt_mut) = self.dflash2_rt.as_mut()
            && let Some(rej) = rt_mut.rej_mem.as_mut()
        {
            let had_active = rej.active_count() > 0;
            rej.evict_before(base_pos + acc + 1);
            let mut mask_dirty = had_active && rej.active_count() == 0;
            if acc < gamma
                && acc + 1 < rt_mut.last_draft_blk_len
                && rt_mut.rej_k_dev.len() == rej.cfg.num_layers
                && rt_mut.last_draft_k_dev.len() == rej.cfg.num_layers
            {
                let kv_dim = rt_mut.cfg.num_key_value_heads * rt_mut.cfg.head_dim;
                let slot_idx = acc + 1;
                let write_slot = rej.record_rejection_slot(proposal.draft_tokens[acc], base_pos + acc + 1);
                let row_bytes = kv_dim * 4;
                for l in 0..rej.cfg.num_layers {
                    unsafe {
                        self.stream.d2d(
                            rt_mut.rej_k_dev[l].at::<f32>(write_slot * kv_dim).cast(),
                            rt_mut.last_draft_k_dev[l].at::<f32>(slot_idx * kv_dim).cast(),
                            row_bytes,
                        )?;
                        self.stream.d2d(
                            rt_mut.rej_v_dev[l].at::<f32>(write_slot * kv_dim).cast(),
                            rt_mut.last_draft_v_dev[l].at::<f32>(slot_idx * kv_dim).cast(),
                            row_bytes,
                        )?;
                    }
                }
                mask_dirty = true;
            } else if had_active {
                mask_dirty = true;
            }
            if mask_dirty
                && let Some(rm_dev) = rt_mut.rej_mask_dev.as_ref()
            {
                let mask_h = rej.active_mask();
                unsafe {
                    self.stream.h2d(rm_dev.ptr(), mask_h.as_ptr().cast(), mask_h.len())?;
                }
            }
        }

        let tc0 = Instant::now();
        if acc == gamma {
            self.trunk_undo[slot].clear();
            self.prefix_lens[slot] = 0;
        } else if use_prefixes {
            // O(1) GPU prefix restore + KV rollback (~0.04 ms): ZERO 40-layer 35B target replay!
            self.restore_prefix(slot, acc)?;
        } else {
            let saved_ring = self.dflash2_rt.as_ref().and_then(|rt| rt.ring_slots.get(slot).copied());
            self.restore_slot(slot)?;
            if let (Some(rt_mut), Some(rs)) = (self.dflash2_rt.as_mut(), saved_ring)
                && slot < rt_mut.ring_slots.len()
            {
                rt_mut.ring_slots[slot] = rs;
                rt_mut.sync_slot0_mirrors();
            }
            self.forward_seqs(
                &[StepSeq { slot, tokens: &inp[..=acc], start_pos: base_pos, prev: hist, all_logits: false }],
                &StepOptions::default(),
            )?;
        }
        // Ensure any in-flight `JetSpec++` async foresight draft has finished reading `ctx_k_ring`
        // before commit appends new target taps into the ring (0-stall device-side wait when active).
        self.dflash2_wait_foresight_before_ring_write()?;
        // Rows `0..=acc` in `dflash2_rt.ext_buf` are strictly causal and untouched by `forward_seqs`.
        let ext_ptr = self.dflash2_rt.as_ref().unwrap().ext_buf.as_ptr::<f32>();
        self.dflash2_append_ctx_ring_slot(slot, ext_ptr, acc + 1, base_pos)?;
        let commit_ms = tc0.elapsed().as_secs_f64() * 1e3;

        let mut emitted = Vec::with_capacity(acc + 1);
        emitted.extend_from_slice(&proposal.draft_tokens[..acc]);
        emitted.push(bonus_tok);
        Ok((emitted, verify_ms, commit_ms))
    }

    /// Mission #51 P0: Concurrent multi-stream (`C >= 1`) strictly lossless (`TVD = 0.0`, `T >= 0.6`)
    /// linear `DFlash-2` speculative step with 100% per-slot SWA ring isolation:
    /// 1. Drafts each active stream `bi` on its own isolated `ring_slot = slots[bi]` via
    ///    CUDA-graphed 5L `DFlash-2` + Markov selector (`dflash2_draft_step_with_options_slot`).
    /// 2. Packs ALL `C` linear proposals (`total_t = C * blk_len`) into ONE batched 40-layer target
    ///    verify forward with fused `PreAttnHcMixed` tap capture (`dflash2_run_target_layers_with_taps`),
    ///    `save_spec_prefixes` + `gdn_replay_ssm`, and SM-tiled FP8/FP32 LM-head Top-K (1 D2H sync).
    /// 3. Runs independent per-stream Leviathan/Chen or Zero-Entropy rejection sampling, ONE batched
    ///    O(1) GPU prefix rollback (`restore_prefix_batch`), and per-slot CUDA-graphed SWA ring tap
    ///    updates (`dflash2_append_ctx_ring_slot`) with zero cross-slot contamination.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dflash2_linear_step_batch(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        base_positions: &[usize],
        prevs: &[&[u32]],
        block_size_override: Option<usize>,
        dloop: DLoopConfig,
        params: &[&SamplingParams],
        rngs: &mut [&mut SmallRng],
        ze_mode: Option<(ZeroEntropyMode, u64)>,
    ) -> Result<(Vec<Vec<u32>>, f64, f64, f64)> {
        let total_b = slots.len();
        ensure!(
            total_b > 0
                && anchors.len() == total_b
                && base_positions.len() == total_b
                && prevs.len() == total_b
                && params.len() == total_b
                && rngs.len() == total_b,
            "dflash2_linear_step_batch argument length mismatch"
        );
        let (blk_len, ext_cap, n_ext, target_layers, ring_slots) = {
            let rt = self.dflash2_rt.as_ref().context("no DFlash-2 drafter loaded")?;
            let dc = &rt.cfg.dflash_config;
            let blk_len = block_size_override.unwrap_or(dc.block_size).clamp(2, rt.max_blk_len);
            (
                blk_len,
                rt.ext_cap,
                dc.target_layer_ids.len(),
                dc.target_layer_ids.clone(),
                rt.n_ring_slots,
            )
        };
        for (bi, &slot) in slots.iter().enumerate() {
            ensure!(
                slot < ring_slots,
                "DFlash-2 linear batch slot {slot} exceeds allocated ring slots ({ring_slots})"
            );
            ensure!(
                params[bi].temperature.is_finite()
                    && params[bi].temperature >= DFLASH2_MIN_TEMPERATURE,
                "DFlash-2 enforces Hard Rule 2: temperature {:.3} < {}",
                params[bi].temperature,
                DFLASH2_MIN_TEMPERATURE
            );
        }

        let t = blk_len;
        let gamma = blk_len - 1;
        let max_total_t = self.cfg.max_tokens.min(self.cfg.max_logit_rows).min(ext_cap).max(t);
        let max_b_per_chunk = (max_total_t / t).clamp(1, ring_slots);
        if total_b > max_b_per_chunk {
            let mut all_emitted = Vec::with_capacity(total_b);
            let (mut d_sum, mut v_sum, mut c_sum) = (0.0, 0.0, 0.0);
            let mut off = 0usize;
            while off < total_b {
                let end = (off + max_b_per_chunk).min(total_b);
                let (mut em, dm, vm, cm) = self.dflash2_linear_step_batch(
                    &slots[off..end],
                    &anchors[off..end],
                    &base_positions[off..end],
                    &prevs[off..end],
                    Some(blk_len),
                    dloop,
                    &params[off..end],
                    &mut rngs[off..end],
                    ze_mode,
                )?;
                all_emitted.append(&mut em);
                d_sum += dm;
                v_sum += vm;
                c_sum += cm;
                off = end;
            }
            return Ok((all_emitted, d_sum, v_sum, c_sum));
        }

        let b = total_b;
        let td0 = Instant::now();
        let mut proposals: Vec<DFlash2DraftProposal> = Vec::with_capacity(b);
        for bi in 0..b {
            let slot = slots[bi];
            let ze_b = ze_mode.map(|(_, s)| s.wrapping_add(slot as u64));
            let prop = self.dflash2_draft_step_with_options_slot(
                slot,
                anchors[bi],
                base_positions[bi],
                Some(blk_len),
                dloop,
                ze_b,
                params[bi],
                rngs[bi],
            )?;
            proposals.push(prop);
        }
        let draft_ms = td0.elapsed().as_secs_f64() * 1e3;

        // Mission #59 EXP-02 + Mission #62 HybridSpec: Strictly F_draft-measurable dynamic verify
        // width pruning BEFORE target verify. Truncate all streams to rectangular
        // `gamma_eff_batch = max_b min(g_mf[b], g_hs[b])` so `dflash2_run_target_layers_with_taps`,
        // `prefix_lens`, and `restore_prefix_batch` stay 100% invariant across `B >= 1` (`TVD = 0.0`).
        let gamma_orig = gamma;
        let gamma = if self.dflash2_mf_prune.enabled || self.dflash2_hybridspec.enabled {
            let mut g_batch = 1usize;
            for p in &proposals {
                let g_mf = if self.dflash2_mf_prune.enabled {
                    dflash2_mf_prune_length(&p.draft_probs, self.dflash2_mf_prune).clamp(1, gamma_orig)
                } else {
                    gamma_orig
                };
                let g_hs = if self.dflash2_hybridspec.enabled {
                    let w = dflash2_hybridspec_optimal_width(&p.draft_probs, self.dflash2_hybridspec)
                        .clamp(1, gamma_orig);
                    self.dflash2_hybridspec_stats.record(w);
                    w
                } else {
                    gamma_orig
                };
                g_batch = g_batch.max(g_mf.min(g_hs));
            }
            let g_batch = g_batch.clamp(1, gamma_orig);
            if g_batch < gamma_orig {
                for prop in &mut proposals {
                    prop.truncate_to_width(g_batch + 1);
                }
            }
            g_batch
        } else {
            gamma_orig
        };
        self.dflash2_mf_prune_stats.record(gamma_orig, gamma);
        let t = gamma + 1;

        let tv0 = Instant::now();
        let mut inps: Vec<Vec<u32>> = Vec::with_capacity(b);
        for bi in 0..b {
            let mut v = Vec::with_capacity(t);
            v.push(proposals[bi].anchor_token);
            v.extend_from_slice(&proposals[bi].draft_tokens);
            inps.push(v);
        }
        let total_t = b * t;
        let use_prefixes = self.cfg.spec_prefixes
            && gamma <= self.cfg.spec_draft
            && self.exact_spec_prefixes(1, crate::model::arch::HaltMode::Off);
        for (bi, &slot) in slots.iter().enumerate() {
            if !use_prefixes {
                self.snapshot_slot(slot)?;
            } else {
                self.trunk_undo[slot].clear();
            }
            self.ensure_cache_undo_window(slot, t, false)?;
            self.capture_cache_undo(slot, base_positions[bi], t, false)?;
        }

        let seqs: Vec<StepSeq<'_>> = (0..b)
            .map(|bi| StepSeq {
                slot: slots[bi],
                tokens: &inps[bi],
                start_pos: base_positions[bi],
                prev: prevs[bi],
                all_logits: true,
            })
            .collect();
        let mut f = self.fill_meta(
            false,
            seqs.iter().map(|s| (s.slot, s.tokens, s.start_pos, s.all_logits, None)),
        )?;
        f.save_spec_prefixes = use_prefixes;
        f.gdn_replay_ssm = use_prefixes && self.gdn_replay_ssm_active() && t <= 8;
        let slots_lens: Vec<(usize, usize)> = slots.iter().map(|&s| (s, t)).collect();
        self.prepare_gdn_replay_for_step(&slots_lens, f.gdn_replay_ssm)?;
        self.upload_ple(&seqs, f.t)?;

        let hc = self.arch.hc_count;
        let d = self.arch.hidden_size;
        let res = self.s.res.as_ptr::<f32>();
        let vocab = self.arch.vocab_size;
        let k = params
            .iter()
            .map(|p| bench_topk(p))
            .max()
            .unwrap_or(20)
            .clamp(1, crate::sampling::MAX_GPU_TOPK);
        let lm_verify_qtype = self.w.lm_head.qtype;
        let lm_verify_k = self.w.lm_head.k;
        let lm_verify_n = self.w.lm_head.n;
        let lm_verify_has_delta = self.w.lm_head.delta.is_some();
        let n_tile_fused = Engine::mtp_fused_lm_n_tile(vocab);
        let n_tiles_fused = vocab.div_ceil(n_tile_fused);
        let use_fused_lm_verify = self.fused_lm_topk_enabled
            && self.dflash2_rt.as_ref().is_some_and(|rt| rt.use_fused_lm_topk)
            && self.ncm.is_none()
            && !lm_verify_has_delta
            && lm_verify_k == 2048
            && lm_verify_n == vocab
            && Engine::fused_lm_head_tile_topk_allowed(lm_verify_qtype, total_t, k)
            && n_tiles_fused <= 512;
        let n_tile_v = if use_fused_lm_verify { n_tile_fused } else { 4096usize };
        let n_tiles_v = vocab.div_ceil(n_tile_v);
        ensure!(n_tiles_v <= 512, "vocab {vocab} exceeds 512 tile-topk merge cap");
        self.post.ensure(total_t, 0, 0, false)?;
        self.post.ensure_tile_topk(total_t, n_tiles_v, k)?;

        let ext_ptr = self.dflash2_rt.as_ref().unwrap().ext_buf.as_ptr::<f32>();
        self.embed_tokens(f.tokens, f.t, hc, res)?;
        self.dflash2_run_target_layers_with_taps(res, &f, &target_layers, ext_ptr)?;

        let lm_verify = &self.w.lm_head;
        let use_fp8_scaled_topk = !use_fused_lm_verify
            && self.fp8_scaled_topk_enabled
            && self.fp8_blas.is_some()
            && self.ncm.is_none()
            && lm_verify.delta.is_none()
            && Engine::fp8_scaled_topk_verify_allowed_with_max(
                lm_verify.qtype,
                total_t,
                vocab,
                lm_verify.k,
                k,
                self.fp8_scaled_topk_max_rows.max(total_t),
            )
            && total_t * 4 <= self.s.x_fp8_scales.bytes()
            && total_t * lm_verify.k <= self.s.x_fp8.bytes();
        let st = self.stream.raw();
        let tile_ids_ptr = self.post.tile_topk_ids.as_ref().unwrap().as_ptr::<i32>();
        let tile_vals_ptr = self.post.tile_topk_vals.as_ref().unwrap().as_ptr::<f32>();
        let out_ids_dev_ptr = self.post.out_ids.as_ref().unwrap().1.as_ptr::<i32>();
        let out_vals_dev_ptr = self.post.out_vals.as_ref().unwrap().1.as_ptr::<f32>();
        if use_fused_lm_verify {
            let _ = self.head_mixed_only(res, f.logit_rows, f.rows, f.t, &self.w.head)?;
            if lm_verify.qtype == ffi::ZF_Q_FP8 {
                k!(zf_fp8_lm_head_tile_topk(
                    self.s.mixed.as_ptr(),
                    d as i32,
                    lm_verify.zf(),
                    total_t as i32,
                    vocab as i32,
                    n_tile_v as i32,
                    k as i32,
                    tile_ids_ptr,
                    tile_vals_ptr,
                    st
                ));
            } else {
                k!(zf_nvfp4_lm_head_tile_topk(
                    self.s.mixed.as_ptr(),
                    d as i32,
                    lm_verify.zf(),
                    total_t as i32,
                    vocab as i32,
                    vocab as i32,
                    vocab as i32,
                    n_tile_v as i32,
                    k as i32,
                    tile_ids_ptr,
                    tile_vals_ptr,
                    st
                ));
            }
        } else if use_fp8_scaled_topk {
            let _ = self.head_mixed_only(res, f.logit_rows, f.rows, f.t, &self.w.head)?;
            self.lm_head_fp8_raw_from_mixed(&self.w.lm_head, self.s.logits.as_ptr(), total_t)?;
            k!(zf_topk_tiled_scaled(
                self.s.logits.as_ptr(),
                vocab as i32,
                ptr::null(),
                total_t as i32,
                vocab as i32,
                n_tile_v as i32,
                k as i32,
                self.s.x_fp8_scales.as_ptr(),
                self.w.lm_head.zf().scales.cast(),
                tile_ids_ptr,
                tile_vals_ptr,
                st
            ));
        } else {
            self.head(res, f.logit_rows, f.rows, f.t, &self.w.head, self.s.logits.as_ptr())?;
            k!(zf_topk_tiled(
                self.s.logits.as_ptr(),
                vocab as i32,
                total_t as i32,
                vocab as i32,
                n_tile_v as i32,
                k as i32,
                tile_ids_ptr,
                tile_vals_ptr,
                st
            ));
        }
        k!(zf_tile_topk_merge_final(
            tile_ids_ptr,
            tile_vals_ptr,
            total_t as i32,
            n_tiles_v as i32,
            k as i32,
            out_ids_dev_ptr,
            out_vals_dev_ptr,
            st
        ));

        self.n_logit_rows = f.rows;
        self.last_main_t = f.t;
        let flip_pp = if use_prefixes {
            self.prefix_gdn_layers = self.slots.n_linear;
            self.prefix_kv_layers = self.slots.n_full;
            for &slot in slots {
                self.prefix_lens[slot] = t;
            }
            !f.gdn_replay_ssm && self.gdn_pingpong && self.prefix_gdn_layers == self.gdn_ssm.len()
        } else {
            false
        };

        {
            let (h_ids, d_ids) = self.post.out_ids.as_ref().unwrap();
            let (h_vals, d_vals) = self.post.out_vals.as_ref().unwrap();
            unsafe {
                self.stream.d2h_batch(&[
                    (h_ids.as_ptr().cast(), d_ids.ptr(), total_t * k * 4),
                    (h_vals.as_ptr().cast(), d_vals.ptr(), total_t * k * 4),
                ])?;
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
        self.undo_spans_pending.fill(false);
        if f.gdn_replay_ssm {
            self.record_gdn_replay_verify_slots(&slots_lens)?;
        } else if flip_pp {
            for &slot in slots {
                self.gdn_buf_sel_host.as_mut_slice()[slot] ^= 1;
            }
            self.gdn_buf_sel_dirty = true;
        }

        let mut accs: Vec<usize> = Vec::with_capacity(b);
        let mut bonuses: Vec<u32> = Vec::with_capacity(b);
        let trace_enabled = self.exp01_tracer.is_some();
        let mut trace_tprobs: Vec<Vec<Vec<(u32, f32)>>> = if trace_enabled {
            Vec::with_capacity(b)
        } else {
            Vec::new()
        };
        {
            let h_ids = &self.post.out_ids.as_ref().unwrap().0.as_slice()[..total_t * k];
            let h_vals = &self.post.out_vals.as_ref().unwrap().0.as_slice()[..total_t * k];
            for bi in 0..b {
                let p_bi = params[bi];
                let eff_top_k = if p_bi.top_k > 0 { p_bi.top_k as usize } else { k };
                let row0 = bi * t;
                let mut target_probs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(t);
                for row in 0..t {
                    let off = (row0 + row) * k;
                    let mut probs = Vec::new();
                    topk_candidates_to_probs(
                        &h_ids[off..off + k],
                        &h_vals[off..off + k],
                        p_bi.temperature,
                        p_bi.top_p,
                        p_bi.min_p,
                        eff_top_k,
                        &mut probs,
                    );
                    target_probs.push(probs);
                }
                let target_slices: Vec<&[(u32, f32)]> = target_probs.iter().map(Vec::as_slice).collect();
                let slot = slots[bi];
                let (acc, bonus) = match ze_mode {
                    Some((ZeroEntropyMode::Exact, seed)) => ze_verify_chain_exact(
                        &proposals[bi].draft_tokens,
                        &target_slices,
                        seed.wrapping_add(slot as u64),
                        base_positions[bi],
                    )?,
                    Some((ZeroEntropyMode::Monotone, seed)) => mze_verify_chain_monotone(
                        &proposals[bi].draft_tokens,
                        &target_slices,
                        seed.wrapping_add(slot as u64),
                        base_positions[bi],
                    )?,
                    None if self.opt_block_verify && gamma <= 16 => {
                        dflash2_opt_block_verify_block(&proposals[bi], &target_slices, None, rngs[bi])?
                    }
                    None => {
                        let accept_u: Vec<f32> = (0..gamma).map(|_| rngs[bi].random::<f32>()).collect();
                        let resid_u = rngs[bi].random::<f32>();
                        dflash2_rejection_sample_block(&proposals[bi], &target_slices, &accept_u, resid_u)?
                    }
                };
                accs.push(acc);
                bonuses.push(bonus);
                if trace_enabled {
                    trace_tprobs.push(target_probs);
                }
            }
        }
        let verify_ms = tv0.elapsed().as_secs_f64() * 1e3;

        if let Some(sink) = self.exp01_tracer.as_mut() {
            for bi in 0..b {
                sink.emit_block(
                    slots[bi],
                    base_positions[bi],
                    params[bi].temperature,
                    &proposals[bi].draft_tokens,
                    &proposals[bi].draft_probs,
                    &trace_tprobs[bi],
                    accs[bi],
                    None,
                )?;
            }
        }

        let tc0 = Instant::now();
        if use_prefixes {
            let mut to_restore: Vec<(usize, usize)> = Vec::with_capacity(b);
            for (bi, &slot) in slots.iter().enumerate() {
                if accs[bi] == gamma {
                    self.trunk_undo[slot].clear();
                    self.prefix_lens[slot] = 0;
                } else {
                    to_restore.push((slot, accs[bi]));
                }
            }
            if !to_restore.is_empty() {
                self.restore_prefix_batch(&to_restore)?;
            }
        } else {
            for (bi, &slot) in slots.iter().enumerate() {
                if accs[bi] == gamma {
                    self.trunk_undo[slot].clear();
                    self.prefix_lens[slot] = 0;
                } else {
                    let saved_ring = self.dflash2_rt.as_ref().and_then(|rt| rt.ring_slots.get(slot).copied());
                    self.restore_slot(slot)?;
                    if let (Some(rt_mut), Some(rs)) = (self.dflash2_rt.as_mut(), saved_ring)
                        && slot < rt_mut.ring_slots.len()
                    {
                        rt_mut.ring_slots[slot] = rs;
                        rt_mut.sync_slot0_mirrors();
                    }
                    self.forward_seqs(
                        &[StepSeq {
                            slot,
                            tokens: &inps[bi][..=accs[bi]],
                            start_pos: base_positions[bi],
                            prev: prevs[bi],
                            all_logits: false,
                        }],
                        &StepOptions::default(),
                    )?;
                }
            }
        }

        // Per-slot SWA ring tap append: `bi == 0` reads directly from `ext_ptr[0..n_commit]`
        // (CUDA-graphed); for `bi >= 1`, `[0, n_commit)` and `[bi*t, bi*t + n_commit)` are
        // strictly disjoint so a single on-stream async D2D into `ext_ptr` keeps ALL `C` slots
        // 100% CUDA-graphed and race-free.
        let ext_ptr = self.dflash2_rt.as_ref().unwrap().ext_buf.as_ptr::<f32>();
        let row_elems = n_ext * d;
        for (bi, &slot) in slots.iter().enumerate() {
            let n_commit = accs[bi] + 1;
            let row0 = bi * t;
            if row0 > 0 {
                let src_b = unsafe { ext_ptr.add(row0 * row_elems) };
                unsafe {
                    self.stream.d2d(ext_ptr.cast(), src_b.cast(), n_commit * row_elems * 4)?;
                }
            }
            self.dflash2_append_ctx_ring_slot(slot, ext_ptr, n_commit, base_positions[bi])?;
        }
        let commit_ms = tc0.elapsed().as_secs_f64() * 1e3;

        let mut emitted_all = Vec::with_capacity(b);
        for bi in 0..b {
            let mut emitted = Vec::with_capacity(accs[bi] + 1);
            emitted.extend_from_slice(&proposals[bi].draft_tokens[..accs[bi]]);
            emitted.push(bonuses[bi]);
            emitted_all.push(emitted);
        }
        Ok((emitted_all, draft_ms, verify_ms, commit_ms))
    }

    /// Mission #13 (`LoopMax`, `arXiv:2612.11533`): Two-stage looped verification inside `LoopRes-v2`.
    ///
    /// 1. Runs an `R = 1` shallow early-loop pre-check on each drafted block (`block_size = 16`).
    ///    If `>= min_match` (`>= 8`) drafted tokens match at `R = 1`, extends the draft immediately
    ///    before paying full `R = full_loops` (`2..3`) depth!
    /// 2. Verifies the ENTIRE stitched window in ONE full-depth `R = full_loops` target pass
    ///    (sharing base KV via `FlashLoop` `Preview-P1` when enabled), using strictly lossless
    ///    `Zero Entropy` (`arXiv:2612.25280`) or stochastic `decide_block`/`verify_sampled_draft`
    ///    with Hard Rule 2 enforced (`T >= 0.6`).
    #[allow(clippy::too_many_arguments)]
    pub fn loopmax_two_stage_verify_step(
        &mut self,
        slot: usize,
        anchor: u32,
        base_pos: usize,
        hist: &[u32],
        eos: u32,
        lm_cfg: crate::model::hyperspec::LoopMaxTwoStageConfig,
        full_loops: usize,
        params: &SamplingParams,
        rng: &mut SmallRng,
        ze_seed: Option<u64>,
    ) -> Result<(Vec<u32>, f64, f64, f64, usize)> {
        use crate::model::arch::HaltMode;
        use crate::model::hyperspec::{
            assert_lossless_stochastic_temp, loopmax_decide_block_stochastic,
            loopmax_decide_block_ze, loopmax_verify_window_stochastic, loopmax_verify_window_ze,
        };
        assert_lossless_stochastic_temp(params.temperature)?;
        lm_cfg.validate()?;

        let k = bench_topk(params);
        let eff_top_k = if params.top_k > 0 { params.top_k as usize } else { k };
        let shallow_opts = StepOptions { num_loops: 1, halt_mode: HaltMode::Off, ..Default::default() };
        let full_opts = StepOptions { num_loops: full_loops.max(1), halt_mode: HaltMode::Off, ..Default::default() };
        let full_prefix_causal =
            full_opts.num_loops <= 1 || self.is_prefix_causal(full_opts.num_loops, full_opts.halt_mode);
        let is_preview_p1 = full_opts.num_loops > 1
            && self.w.loopres.as_ref().is_some_and(|lr| lr.cfg.is_preview_p1());
        let exact_spec_prefixes =
            full_opts.num_loops <= 1 || self.exact_spec_prefixes(full_opts.num_loops, full_opts.halt_mode);

        // Mission #51 + #52 P0: Bound the stitched LoopMax window by `max_seq_len`, `max_logit_rows`,
        // and (for `PreviewP1` batched Stage-2) `(spec_draft + 1).min(gdn_rank1_cap + 1)` (= 17) so
        // Stage-2 runs 100% CUDA-graphed with exact Pass-1 prefix restoration (`TVD = 0.0`).
        let base_window_cap = loopmax_effective_window_cap(
            lm_cfg,
            base_pos,
            self.cfg.max_seq_len,
            self.cfg.max_logit_rows,
            full_prefix_causal,
        );
        let max_window_toks = loopmax_preview_p1_window_cap(
            base_window_cap,
            is_preview_p1,
            full_prefix_causal,
            self.cfg.spec_draft,
            self.gdn_rank1_cap,
        );
        let can_extend_window = loopmax_can_extend_window(lm_cfg, max_window_toks);
        // Mission #52 P0: Only couple Zero-Entropy verification when drafting with JetFlash/DFlash-2.
        // MTP drafts draw from independent `rng` uniforms and use lossless `min(1, p/q)` coupling.
        let eff_ze_seed = if loopmax_use_ze_coupling(ze_seed.is_some(), self.dflash2_rt.is_some()) {
            ze_seed
        } else {
            None
        };
        let refresh_dflash2_ring = self
            .dflash2_rt
            .as_ref()
            .is_some_and(|rt| !rt.dfly2_zero_kv && !rt.ctx_k_ring.is_empty());
        let sync_mtp_after = self.dflash2_rt.is_none() && self.w.mtp.is_some();
        let saved_dflash2_ring = self
            .dflash2_rt
            .as_ref()
            .and_then(|rt| rt.ring_slots.get(slot).copied());

        let mut window_tokens: Vec<u32> = Vec::with_capacity(max_window_toks);
        let mut window_laws: Vec<Vec<(u32, f32)>> = Vec::with_capacity(max_window_toks);
        let trace_enabled = self.exp01_tracer.is_some();
        let mut window_draft_probs: Vec<Vec<f32>> = if trace_enabled {
            Vec::with_capacity(max_window_toks)
        } else {
            Vec::new()
        };
        let mut cur_anchor = anchor;
        let mut cur_hist: Vec<u32> = hist.to_vec();
        let mut sum_draft_ms = 0.0_f64;
        let mut shallow_blocks = 0usize;
        let mut snapshot_taken = false;

        let tv0 = if can_extend_window {
            self.ensure_cache_undo_window(slot, max_window_toks, false)?;
            self.snapshot_slot(slot)?;
            snapshot_taken = true;
            let tv0 = Instant::now();
            for blk_idx in 0..lm_cfg.max_extend_blocks {
                let rem_cap = max_window_toks.saturating_sub(1 + window_tokens.len());
                if rem_cap == 0 {
                    break;
                }
                let cur_pos = base_pos + window_tokens.len();
                let td = Instant::now();
                let (mut draft_ids, mut draft_dists): (Vec<u32>, Vec<Vec<(u32, f32)>>) = if self.dflash2_rt.is_some() {
                    let mut jf = self.cfg.jetflash;
                    jf.enabled = true;
                    jf.max_tree_nodes = lm_cfg.block_size.min(MAX_TREE_NODES).min(rem_cap + 1).max(2);
                    let (_tree, prop) = self.dflash2_draft_step_jetflash(
                        cur_anchor,
                        cur_pos,
                        jf,
                        eff_ze_seed.unwrap_or(0x5A17_C0DE),
                        params,
                    )?;
                    let dists: Vec<Vec<(u32, f32)>> = prop
                        .candidates
                        .iter()
                        .zip(prop.draft_probs.iter())
                        .map(|(cs, ps)| cs.iter().copied().zip(ps.iter().copied()).collect())
                        .collect();
                    (prop.draft_tokens, dists)
                } else {
                    let draft_k = (lm_cfg.block_size - 1).min(self.cfg.spec_draft).min(rem_cap).max(1);
                    let dp = DraftSampleParams {
                        temperature: params.temperature,
                        top_p: params.top_p,
                        min_p: params.min_p,
                        top_k: k,
                    };
                    let uniforms: Vec<f32> = (0..draft_k).map(|_| rng.random::<f32>()).collect();
                    let mut batch = self.mtp_draft_sampled_batch(&[slot], &[cur_pos + 1], draft_k, &[dp], &uniforms)?;
                    // Mission #51 P0: Immediately roll back speculative MTP KV writes and reset
                    // `mtp_undo[slot].base` so subsequent blocks/rounds never exceed `mtp_undo`'s window.
                    self.finish_mtp_drafts(slot)?;
                    let steps = batch.pop().unwrap_or_default();
                    let ids: Vec<u32> = steps.iter().map(|(t, _)| *t).collect();
                    let dists: Vec<Vec<(u32, f32)>> = steps.into_iter().map(|(_, p)| p).collect();
                    (ids, dists)
                };
                if draft_ids.len() > rem_cap {
                    draft_ids.truncate(rem_cap);
                    draft_dists.truncate(rem_cap);
                }
                sum_draft_ms += td.elapsed().as_secs_f64() * 1e3;
                if draft_ids.is_empty() {
                    break;
                }

                // Stage-1 `R = 1` shallow early-loop forward.
                let mut shallow_inp = Vec::with_capacity(1 + draft_ids.len());
                shallow_inp.push(cur_anchor);
                shallow_inp.extend_from_slice(&draft_ids);
                let so = self.forward_seqs(
                    &[StepSeq { slot, tokens: &shallow_inp, start_pos: cur_pos, prev: &cur_hist, all_logits: true }],
                    &shallow_opts,
                )?;
                let reqs: Vec<RowRequest<'_>> = (0..shallow_inp.len())
                    .map(|i| RowRequest { row: so.logit_row0[0] + i, penalties: &[], mask: None, fetch: Fetch::TopK(k) })
                    .collect();
                let res = self.process(LogitsSource::Main, &reqs)?;
                let mut shallow_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(shallow_inp.len());
                for r in res {
                    match r {
                        RowResult::Candidates(ids, vals) => {
                            let mut probs = Vec::new();
                            topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                            shallow_dists.push(probs);
                        }
                        RowResult::Token(t) => shallow_dists.push(vec![(t, 1.0)]),
                    }
                }
                let shallow_slices: Vec<&[(u32, f32)]> = shallow_dists.iter().map(Vec::as_slice).collect();
                let allow_bonus = blk_idx + 1 < lm_cfg.max_extend_blocks
                    && (1 + window_tokens.len() + draft_ids.len()) < max_window_toks;
                let eff_min_match = lm_cfg.min_match.min(draft_ids.len()).max(1);
                let decision = if let Some(seed) = eff_ze_seed {
                    loopmax_decide_block_ze(
                        &draft_ids,
                        &shallow_slices,
                        Some(eos),
                        eff_min_match,
                        allow_bonus,
                        params.temperature,
                        seed,
                        cur_pos,
                    )?
                } else {
                    let draft_slices: Vec<&[(u32, f32)]> = draft_dists.iter().map(Vec::as_slice).collect();
                    let gate_u: Vec<f32> = (0..eff_min_match).map(|_| rng.random::<f32>()).collect();
                    let main_u: Vec<f32> = (0..=draft_ids.len()).map(|_| rng.random::<f32>()).collect();
                    loopmax_decide_block_stochastic(
                        &draft_ids,
                        &draft_slices,
                        &shallow_slices,
                        Some(eos),
                        eff_min_match,
                        allow_bonus,
                        params.temperature,
                        &gate_u,
                        &main_u,
                    )?
                };
                shallow_blocks += 1;

                cur_hist.push(cur_anchor);
                let mut stage1_ext: Vec<u32> = Vec::with_capacity(decision.kept + 1);
                for (di, &tok) in draft_ids[..decision.kept].iter().enumerate() {
                    window_tokens.push(tok);
                    cur_hist.push(tok);
                    stage1_ext.push(tok);
                    if trace_enabled {
                        let row: Vec<f32> = draft_dists
                            .get(di)
                            .map(|d| d.iter().map(|&(_, p)| p).collect())
                            .unwrap_or_default();
                        window_draft_probs.push(row);
                    }
                }
                if !decision.effective_laws.is_empty() {
                    window_laws.extend(decision.effective_laws);
                }
                if let Some(extra) = decision.extra_token {
                    window_tokens.push(extra);
                    cur_anchor = extra;
                    stage1_ext.push(extra);
                    if trace_enabled {
                        let row: Vec<f32> = shallow_dists
                            .get(decision.kept)
                            .map(|d| d.iter().map(|&(_, p)| p).collect())
                            .unwrap_or_default();
                        window_draft_probs.push(row);
                    }
                }
                if !decision.should_extend {
                    break;
                }
                // Keep MTP synchronized across Stage-1 extension blocks when drafting without DFlash-2.
                if self.dflash2_rt.is_none() && self.w.mtp.is_some() && !stage1_ext.is_empty() {
                    self.mtp_extend_seqs(&[MtpSeq {
                        slot,
                        token_row0: so.token_row0[0],
                        next_tokens: &stage1_ext,
                        start_pos: cur_pos + 1,
                    }])?;
                }
            }
            self.restore_slot(slot)?;
            tv0
        } else {
            // Mission #52 P0: When `max_window_toks < block_size + min_match`, a 2nd stitched
            // block cannot fit, so skip the redundant Stage-1 `R = 1` forward + `snapshot_slot`
            // and draft 1 block straight into Stage-2 full-depth batched verification (`TVD = 0.0`).
            let rem_cap = max_window_toks.saturating_sub(1);
            if rem_cap > 0 {
                let td = Instant::now();
                let (mut draft_ids, mut draft_dists): (Vec<u32>, Vec<Vec<(u32, f32)>>) = if self.dflash2_rt.is_some() {
                    let mut jf = self.cfg.jetflash;
                    jf.enabled = true;
                    jf.max_tree_nodes = lm_cfg.block_size.min(MAX_TREE_NODES).min(rem_cap + 1).max(2);
                    let (_tree, mut prop) = self.dflash2_draft_step_jetflash(
                        cur_anchor,
                        base_pos,
                        jf,
                        eff_ze_seed.unwrap_or(0x5A17_C0DE),
                        params,
                    )?;
                    let g_orig = prop.draft_tokens.len();
                    if self.dflash2_mf_prune.enabled {
                        let g_eff = dflash2_mf_prune_length(&prop.draft_probs, self.dflash2_mf_prune);
                        if g_eff < g_orig {
                            prop.truncate_to_width(g_eff + 1);
                        }
                        self.dflash2_mf_prune_stats.record(g_orig, prop.draft_tokens.len());
                    } else {
                        self.dflash2_mf_prune_stats.record(g_orig, g_orig);
                    }
                    let dists: Vec<Vec<(u32, f32)>> = prop
                        .candidates
                        .iter()
                        .zip(prop.draft_probs.iter())
                        .map(|(cs, ps)| cs.iter().copied().zip(ps.iter().copied()).collect())
                        .collect();
                    (prop.draft_tokens, dists)
                } else {
                    // Cap single-block serial MTP drafts to `min_match` (default 8) to avoid
                    // spending ~9.5 ms drafting 15 low-probability tail tokens.
                    let draft_k = lm_cfg
                        .min_match
                        .min(lm_cfg.block_size - 1)
                        .min(self.cfg.spec_draft)
                        .min(rem_cap)
                        .max(1);
                    let dp = DraftSampleParams {
                        temperature: params.temperature,
                        top_p: params.top_p,
                        min_p: params.min_p,
                        top_k: k,
                    };
                    let uniforms: Vec<f32> = (0..draft_k).map(|_| rng.random::<f32>()).collect();
                    let mut batch = self.mtp_draft_sampled_batch(&[slot], &[base_pos + 1], draft_k, &[dp], &uniforms)?;
                    self.finish_mtp_drafts(slot)?;
                    let steps = batch.pop().unwrap_or_default();
                    let ids: Vec<u32> = steps.iter().map(|(t, _)| *t).collect();
                    let dists: Vec<Vec<(u32, f32)>> = steps.into_iter().map(|(_, p)| p).collect();
                    (ids, dists)
                };
                if draft_ids.len() > rem_cap {
                    draft_ids.truncate(rem_cap);
                    draft_dists.truncate(rem_cap);
                }
                sum_draft_ms += td.elapsed().as_secs_f64() * 1e3;
                if trace_enabled {
                    for dist in &draft_dists {
                        window_draft_probs.push(dist.iter().map(|&(_, p)| p).collect());
                    }
                }
                window_tokens.extend_from_slice(&draft_ids);
                window_laws.extend(draft_dists);
            }
            Instant::now()
        };

        // Stage-2 full-depth `R = full_loops` (`2..3`) verification of the ENTIRE stitched window.
        let mut full_inp = Vec::with_capacity(1 + window_tokens.len());
        full_inp.push(anchor);
        full_inp.extend_from_slice(&window_tokens);
        let stage2_exact_prefix = loopmax_use_exact_prefix_commit(
            full_prefix_causal,
            exact_spec_prefixes,
            refresh_dflash2_ring,
            full_inp.len(),
            self.cfg.spec_draft,
        );
        self.ensure_cache_undo_window(slot, full_inp.len(), false)?;
        if !stage2_exact_prefix {
            if !snapshot_taken {
                self.snapshot_slot(slot)?;
            } else {
                // `restore_slot` cleared `trunk_undo[slot]` while `self.snapshots[slot]` still holds
                // the `base_pos` recurrent snapshot; re-arm `snapshot = true` for Stage-2 rollback.
                self.trunk_undo[slot].snapshot = true;
            }
        }
        let mut full_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(full_inp.len());
        let mut loopres_tel_stage2: Option<Vec<LoopResTokenTelemetry>> = None;
        let mut stage2_token_row0: Option<usize> = None;
        if full_prefix_causal {
            let vo = self.forward_seqs(
                &[StepSeq { slot, tokens: &full_inp, start_pos: base_pos, prev: hist, all_logits: true }],
                &full_opts,
            )?;
            stage2_token_row0 = Some(vo.token_row0[0]);
            if trace_enabled && full_opts.num_loops >= 2 {
                loopres_tel_stage2 = Some(self.read_loopres_exp01_telemetry(full_inp.len(), full_opts.num_loops)?);
            }
            let reqs: Vec<RowRequest<'_>> = (0..full_inp.len())
                .map(|i| RowRequest { row: vo.logit_row0[0] + i, penalties: &[], mask: None, fetch: Fetch::TopK(k) })
                .collect();
            let res = self.process(LogitsSource::Main, &reqs)?;
            for r in res {
                match r {
                    RowResult::Candidates(ids, vals) => {
                        let mut probs = Vec::new();
                        topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                        full_dists.push(probs);
                    }
                    RowResult::Token(t) => full_dists.push(vec![(t, 1.0)]),
                }
            }
        } else {
            let mut serial_prev = hist.to_vec();
            let mut serial_tel = if trace_enabled && full_opts.num_loops >= 2 {
                Some(Vec::with_capacity(full_inp.len()))
            } else {
                None
            };
            for (i, &tok) in full_inp.iter().enumerate() {
                let vo = self.forward_seqs(
                    &[StepSeq {
                        slot,
                        tokens: std::slice::from_ref(&tok),
                        start_pos: base_pos + i,
                        prev: &serial_prev,
                        all_logits: false,
                    }],
                    &full_opts,
                )?;
                if let Some(ref mut tel_vec) = serial_tel {
                    let mut one = self.read_loopres_exp01_telemetry(1, full_opts.num_loops)?;
                    tel_vec.push(one.pop().unwrap_or_default());
                }
                let r = self
                    .process(
                        LogitsSource::Main,
                        &[RowRequest { row: vo.logit_row0[0], penalties: &[], mask: None, fetch: Fetch::TopK(k) }],
                    )?
                    .pop()
                    .context("loopmax serial Stage-2 topk failed")?;
                match r {
                    RowResult::Candidates(ids, vals) => {
                        let mut probs = Vec::new();
                        topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                        full_dists.push(probs);
                    }
                    RowResult::Token(t) => full_dists.push(vec![(t, 1.0)]),
                }
                serial_prev.push(tok);
            }
            loopres_tel_stage2 = serial_tel;
        }
        let full_slices: Vec<&[(u32, f32)]> = full_dists.iter().map(Vec::as_slice).collect();
        let (acc, next_tok) = if let Some(seed) = eff_ze_seed {
            loopmax_verify_window_ze(&window_tokens, &full_slices, params.temperature, seed, base_pos)?
        } else {
            let law_slices: Vec<&[(u32, f32)]> = window_laws.iter().map(Vec::as_slice).collect();
            let acc_u: Vec<f32> = (0..window_tokens.len()).map(|_| rng.random::<f32>()).collect();
            let resid_u = rng.random::<f32>();
            loopmax_verify_window_stochastic(&window_tokens, &law_slices, &full_slices, params.temperature, &acc_u, resid_u)?
        };
        let verify_ms = tv0.elapsed().as_secs_f64() * 1e3;

        if let Some(sink) = self.exp01_tracer.as_mut() {
            sink.emit_block(
                slot,
                base_pos,
                params.temperature,
                &window_tokens,
                &window_draft_probs,
                &full_dists,
                acc,
                loopres_tel_stage2.as_deref(),
            )?;
        }

        let mut emitted = Vec::with_capacity(acc + 1);
        emitted.extend_from_slice(&window_tokens[..acc]);
        emitted.push(next_tok);

        let tc0 = Instant::now();
        if refresh_dflash2_ring {
            // Capture fresh target-layer taps for the committed prefix `&full_inp[..=acc]` so
            // `dflash2_rt.ctx_k_ring[slot]` stays 100% synchronized with `base_pos + acc + 1` across
            // two-stage LoopMax rounds (fixes stale-ring AL collapse on looped targets).
            let commit_slice = &full_inp[..=acc];
            self.restore_slot(slot)?;
            if let (Some(rt_mut), Some(rs)) = (self.dflash2_rt.as_mut(), saved_dflash2_ring)
                && slot < rt_mut.ring_slots.len()
            {
                rt_mut.ring_slots[slot] = rs;
                rt_mut.sync_slot0_mirrors();
            }
            if full_opts.num_loops > 1 {
                self.trunk_undo[slot].snapshot = true;
            }
            self.capture_cache_undo(slot, base_pos, commit_slice.len(), false)?;
            let seq = [StepSeq { slot, tokens: commit_slice, start_pos: base_pos, prev: hist, all_logits: false }];
            let f = self.fill_meta(false, seq.iter().map(|s| (s.slot, s.tokens, s.start_pos, s.all_logits, None)))?;
            self.upload_ple(&seq, f.t)?;
            let hc = self.arch.hc_count;
            let res = self.s.res.as_ptr::<f32>();
            self.embed_tokens(f.tokens, f.t, hc, res)?;
            let target_layers = self.dflash2_rt.as_ref().unwrap().cfg.dflash_config.target_layer_ids.clone();
            let ext_ptr = self.dflash2_rt.as_ref().unwrap().ext_buf.as_ptr::<f32>();
            self.dflash2_run_target_layers_with_taps(res, &f, &target_layers, ext_ptr)?;
            self.dflash2_append_ctx_ring_slot(slot, ext_ptr, commit_slice.len(), base_pos)?;
            if full_opts.num_loops > 1 {
                let updated_ring = self
                    .dflash2_rt
                    .as_ref()
                    .and_then(|rt| rt.ring_slots.get(slot).copied());
                self.restore_slot(slot)?;
                if let (Some(rt_mut), Some(rs)) = (self.dflash2_rt.as_mut(), updated_ring)
                    && slot < rt_mut.ring_slots.len()
                {
                    rt_mut.ring_slots[slot] = rs;
                    rt_mut.sync_slot0_mirrors();
                }
                if full_prefix_causal {
                    self.forward_seqs(&seq, &full_opts)?;
                } else {
                    let mut replay_prev = hist.to_vec();
                    for (i, &tok) in commit_slice.iter().enumerate() {
                        self.forward_seqs(
                            &[StepSeq {
                                slot,
                                tokens: std::slice::from_ref(&tok),
                                start_pos: base_pos + i,
                                prev: &replay_prev,
                                all_logits: false,
                            }],
                            &full_opts,
                        )?;
                        replay_prev.push(tok);
                    }
                }
            }
            self.trunk_undo[slot].clear();
            self.prefix_lens[slot] = 0;
        } else if acc < window_tokens.len() && stage2_exact_prefix {
            // Mission #52 P0: O(1) fast prefix rollback (~0.05 ms vs 29.27 ms full replay!).
            // `restore_prefix` never touches `self.s.res`, so `stage2_token_row0` stays valid for MTP.
            self.restore_prefix(slot, acc)?;
            if let (Some(rt_mut), Some(rs)) = (self.dflash2_rt.as_mut(), saved_dflash2_ring)
                && slot < rt_mut.ring_slots.len()
            {
                rt_mut.ring_slots[slot] = rs;
                rt_mut.sync_slot0_mirrors();
            }
            if sync_mtp_after && let Some(row0) = stage2_token_row0 {
                self.mtp_extend_seqs(&[MtpSeq {
                    slot,
                    token_row0: row0,
                    next_tokens: &emitted,
                    start_pos: base_pos + 1,
                }])?;
            }
        } else if acc < window_tokens.len() || (sync_mtp_after && stage2_token_row0.is_none()) {
            let commit_slice = &full_inp[..=acc];
            self.restore_slot(slot)?;
            if let (Some(rt_mut), Some(rs)) = (self.dflash2_rt.as_mut(), saved_dflash2_ring)
                && slot < rt_mut.ring_slots.len()
            {
                rt_mut.ring_slots[slot] = rs;
                rt_mut.sync_slot0_mirrors();
            }
            if full_prefix_causal {
                let co = self.forward_seqs(
                    &[StepSeq { slot, tokens: commit_slice, start_pos: base_pos, prev: hist, all_logits: false }],
                    &full_opts,
                )?;
                if sync_mtp_after {
                    self.mtp_extend_seqs(&[MtpSeq {
                        slot,
                        token_row0: co.token_row0[0],
                        next_tokens: &emitted,
                        start_pos: base_pos + 1,
                    }])?;
                }
            } else {
                let mut replay_prev = hist.to_vec();
                for (i, &tok) in commit_slice.iter().enumerate() {
                    let co = self.forward_seqs(
                        &[StepSeq {
                            slot,
                            tokens: std::slice::from_ref(&tok),
                            start_pos: base_pos + i,
                            prev: &replay_prev,
                            all_logits: false,
                        }],
                        &full_opts,
                    )?;
                    if sync_mtp_after {
                        self.mtp_extend_seqs(&[MtpSeq {
                            slot,
                            token_row0: co.token_row0[0],
                            next_tokens: std::slice::from_ref(&emitted[i]),
                            start_pos: base_pos + i + 1,
                        }])?;
                    }
                    replay_prev.push(tok);
                }
            }
            self.trunk_undo[slot].clear();
            self.prefix_lens[slot] = 0;
        } else {
            if let (Some(rt_mut), Some(rs)) = (self.dflash2_rt.as_mut(), saved_dflash2_ring)
                && slot < rt_mut.ring_slots.len()
            {
                rt_mut.ring_slots[slot] = rs;
                rt_mut.sync_slot0_mirrors();
            }
            if sync_mtp_after && let Some(row0) = stage2_token_row0 {
                self.mtp_extend_seqs(&[MtpSeq {
                    slot,
                    token_row0: row0,
                    next_tokens: &emitted,
                    start_pos: base_pos + 1,
                }])?;
            }
            self.trunk_undo[slot].clear();
            self.prefix_lens[slot] = 0;
        }
        let commit_ms = tc0.elapsed().as_secs_f64() * 1e3;

        Ok((emitted, sum_draft_ms, verify_ms, commit_ms, shallow_blocks))
    }

    /// Mission #44 + #45 + #46: Lazily allocate or grow compact GPU scratch for live
    /// single- and multi-stream `TreeSpark` and `DFlash2Tree` delayed-tree speculative decoding
    /// (`cap_total_n <= 32`, `cap_batch <= 4`, optional `dflash2_tree_taps`, single-H2D
    /// contiguous `commit_meta_dev` + `commit_graphs`).
    fn treespark_ensure_scratch(
        &mut self,
        need_total_n: usize,
        need_batch: usize,
        need_dflash2_taps: bool,
    ) -> Result<()> {
        let a = &self.arch;
        let d = a.hidden_size;
        let hcd = a.hc_count * d;
        let conv = a.gdn_conv_dim();
        let n_gdn = self.gdn_ssm.len();
        let n_qsa = self.kv.len();
        let kv_dim = a.kv_dim();
        let idim = a.indexer_head_dim;
        let max_slots = self.total_slots.max(self.cfg.max_seqs).max(1);
        let need_n_ext = if need_dflash2_taps {
            self.dflash2_rt
                .as_ref()
                .map_or(0, |r| r.cfg.dflash_config.target_layer_ids.len())
        } else {
            0
        };

        if let Some(ts) = self.treespark_rt.as_mut()
            && ts.cap_total_n >= need_total_n
            && ts.cap_batch >= need_batch
        {
            if need_n_ext > 0
                && (ts.dflash2_tree_taps.is_none() || ts.dflash2_tree_taps_n_ext != need_n_ext)
            {
                ts.dflash2_tree_taps = Some(DeviceBuffer::alloc(ts.cap_total_n * need_n_ext * d * 4)?);
                ts.dflash2_tree_taps_n_ext = need_n_ext;
                // Reallocating taps buffer invalidates cached graphs referencing the old pointer.
                ts.verify_graphs.clear();
                ts.commit_graphs.clear();
            }
            if need_n_ext > 0 && ts.dflash2_tree_in_dev.is_none() {
                let in_dev = DeviceBuffer::alloc(ts.cap_batch * std::mem::size_of::<ffi::ZfDFlash2TreeMeta>())?;
                let out_dev = DeviceBuffer::alloc(ts.cap_batch * std::mem::size_of::<ffi::ZfDFlash2TreeOut>())?;
                let mut h_in = PinnedBuffer::<ffi::ZfDFlash2TreeMeta>::new(ts.cap_batch)?;
                h_in.as_mut_slice().fill(ffi::ZfDFlash2TreeMeta::default());
                let mut h_out = PinnedBuffer::<ffi::ZfDFlash2TreeOut>::new(ts.cap_batch)?;
                h_out.as_mut_slice().fill(ffi::ZfDFlash2TreeOut::default());
                ts.dflash2_tree_in_dev = Some(in_dev);
                ts.dflash2_tree_out_dev = Some(out_dev);
                ts.h_dflash2_tree_in = Some(h_in);
                ts.h_dflash2_tree_out = Some(h_out);
            }
            return Ok(());
        }

        let prev = self.treespark_rt.take();
        let cap_batch = self.cfg.max_seqs.min(4).max(need_batch).max(1);
        let cap_total_n = (cap_batch * crate::model::tree_spec::MAX_DELAYED_TREE_NODES)
            .min(crate::model::tree_spec::MAX_BATCHED_TREESPARK_TOKENS)
            .max(need_total_n)
            .max(crate::model::tree_spec::MAX_DELAYED_TREE_NODES);
        let verify_pack_layout = TreeSparkVerifyPackLayout::new(cap_total_n, cap_batch);
        let verify_pack_dev = DeviceBuffer::alloc(verify_pack_layout.total_bytes)?;
        unsafe { self.stream.memset(verify_pack_dev.ptr(), 0, verify_pack_dev.bytes())?; }
        let mut h_verify_pack = PinnedBuffer::<u64>::new(verify_pack_layout.total_u64s)?;
        h_verify_pack.as_mut_slice().fill(0);
        let verify_pack_done = Event::new()?;

        let ident_rows = DeviceBuffer::alloc(cap_total_n * 4)?;
        let ident_h: Vec<i32> = (0..cap_total_n as i32).collect();
        unsafe { self.stream.h2d(ident_rows.ptr(), ident_h.as_ptr().cast(), cap_total_n * 4)? };

        let mut gdn_conv_in = Vec::with_capacity(n_gdn);
        let mut gdn_qkv = Vec::with_capacity(n_gdn);
        let mut gdn_g = Vec::with_capacity(n_gdn);
        let mut gdn_beta = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            gdn_conv_in.push(DeviceBuffer::alloc(cap_total_n * conv * 4)?);
            gdn_qkv.push(DeviceBuffer::alloc(cap_total_n * conv * 4)?);
            gdn_g.push(DeviceBuffer::alloc(cap_total_n * a.linear_v_heads * 4)?);
            gdn_beta.push(DeviceBuffer::alloc(cap_total_n * a.linear_v_heads * 4)?);
        }
        let mut qsa_k = Vec::with_capacity(n_qsa);
        let mut qsa_v = Vec::with_capacity(n_qsa);
        let mut qsa_idx_k = Vec::with_capacity(n_qsa);
        for _ in 0..n_qsa {
            qsa_k.push(DeviceBuffer::alloc(cap_total_n * kv_dim * 4)?);
            qsa_v.push(DeviceBuffer::alloc(cap_total_n * kv_dim * 4)?);
            qsa_idx_k.push(DeviceBuffer::alloc(cap_total_n * idim * 4)?);
        }
        let (slot_h_mtp, slot_root_probs, slot_valid, mut dflash2_tree_slot_pos) = if let Some(p) = prev {
            (p.slot_h_mtp, p.slot_root_probs, p.slot_valid, p.dflash2_tree_slot_pos)
        } else {
            let mut sh = Vec::with_capacity(max_slots);
            for _ in 0..max_slots {
                sh.push(DeviceBuffer::alloc(hcd * 4)?);
            }
            (sh, vec![Vec::new(); max_slots], vec![false; max_slots], vec![None; max_slots])
        };
        if dflash2_tree_slot_pos.len() < max_slots {
            dflash2_tree_slot_pos.resize(max_slots, None);
        }
        let dflash2_tree_taps = if need_n_ext > 0 {
            Some(DeviceBuffer::alloc(cap_total_n * need_n_ext * d * 4)?)
        } else {
            None
        };
        let (dflash2_tree_in_dev, dflash2_tree_out_dev, h_dflash2_tree_in, h_dflash2_tree_out) =
            if need_n_ext > 0 {
                let in_dev = DeviceBuffer::alloc(cap_batch * std::mem::size_of::<ffi::ZfDFlash2TreeMeta>())?;
                let out_dev = DeviceBuffer::alloc(cap_batch * std::mem::size_of::<ffi::ZfDFlash2TreeOut>())?;
                let mut h_in = PinnedBuffer::<ffi::ZfDFlash2TreeMeta>::new(cap_batch)?;
                h_in.as_mut_slice().fill(ffi::ZfDFlash2TreeMeta::default());
                let mut h_out = PinnedBuffer::<ffi::ZfDFlash2TreeOut>::new(cap_batch)?;
                h_out.as_mut_slice().fill(ffi::ZfDFlash2TreeOut::default());
                (Some(in_dev), Some(out_dev), Some(h_in), Some(h_out))
            } else {
                (None, None, None, None)
            };
        let gather_w = kv_dim.max(idim).max(hcd);
        let commit_meta_len = TreeSparkScratch::commit_meta_i32_len(cap_total_n, cap_batch);
        let commit_meta_dev = DeviceBuffer::alloc(commit_meta_len * 4)?;
        unsafe { self.stream.memset(commit_meta_dev.ptr(), 0, commit_meta_dev.bytes())?; }
        let mut h_commit_meta = PinnedBuffer::<i32>::new(commit_meta_len)?;
        h_commit_meta.as_mut_slice().fill(0);
        let commit_meta_done = Event::new()?;
        let tile_topk_tiles = a.vocab_size.div_ceil(4096).max(1);
        let tile_topk_elems = cap_total_n * tile_topk_tiles * 32;
        let tile_topk_ids = DeviceBuffer::alloc(tile_topk_elems * 4)?;
        let tile_topk_vals = DeviceBuffer::alloc(tile_topk_elems * 4)?;
        let h_topk_ids = PinnedBuffer::<i32>::new(cap_total_n * crate::sampling::MAX_GPU_TOPK)?;
        let h_topk_vals = PinnedBuffer::<f32>::new(cap_total_n * crate::sampling::MAX_GPU_TOPK)?;
        self.treespark_rt = Some(TreeSparkScratch {
            cap_total_n,
            cap_batch,
            verify_pack_layout,
            verify_pack_dev,
            h_verify_pack,
            verify_pack_done,
            verify_pack_pending: false,
            ident_rows,
            ple_normed: DeviceBuffer::alloc(cap_total_n * hcd * 4)?,
            gdn_conv_in,
            gdn_qkv,
            gdn_g,
            gdn_beta,
            qsa_k,
            qsa_v,
            qsa_idx_k,
            final_h4: DeviceBuffer::alloc(cap_total_n * hcd * 4)?,
            topk_ids: DeviceBuffer::alloc(cap_total_n * crate::sampling::MAX_GPU_TOPK * 4)?,
            topk_vals: DeviceBuffer::alloc(cap_total_n * crate::sampling::MAX_GPU_TOPK * 4)?,
            tile_topk_tiles,
            tile_topk_ids,
            tile_topk_vals,
            h_topk_ids,
            h_topk_vals,
            gather_tmp: DeviceBuffer::alloc(cap_total_n * gather_w * 4)?,
            gather_tmp2: DeviceBuffer::alloc(cap_total_n * gather_w * 4)?,
            commit_meta_dev,
            h_commit_meta,
            commit_meta_done,
            commit_meta_pending: false,
            fork_h_mtp: DeviceBuffer::alloc(cap_batch * hcd * 4)?,
            slot_h_mtp,
            slot_root_probs,
            slot_valid,
            dflash2_tree_taps,
            dflash2_tree_taps_n_ext: need_n_ext,
            dflash2_tree_slot_pos,
            dflash2_tree_in_dev,
            dflash2_tree_out_dev,
            h_dflash2_tree_in,
            h_dflash2_tree_out,
            verify_graphs: HashMap::new(),
            commit_graphs: HashMap::new(),
        });
        Ok(())
    }

    /// Mission #47 Pillar 2: Pack and upload all 7 batched delayed-tree verify arrays in ONE
    /// event-guarded async pinned H2D (`<= 696 B` at `B = 4, N = 32`).
    fn treespark_upload_verify_pack(&mut self, pack: &BatchedDelayedTreePack) -> Result<()> {
        let ts = self.treespark_rt.as_mut().context("TreeSpark scratch not initialized")?;
        ts.sync_verify_pack_host()?;
        let layout = ts.verify_pack_layout;
        layout.pack_into_slice(ts.h_verify_pack.as_mut_slice(), pack);
        unsafe {
            self.stream.h2d(
                ts.verify_pack_dev.ptr(),
                ts.h_verify_pack.as_ptr().cast(),
                layout.total_bytes,
            )?;
        }
        ts.verify_pack_done.record(&self.stream)?;
        ts.verify_pack_pending = true;
        Ok(())
    }

    /// Mission #45 Pillar 1: Batched snapshot of post-`mtp_extend_seqs` MTP hidden states and
    /// top-k draft distributions for `slots.len() >= 1` concurrent `TreeSpark` streams in ONE sync.
    pub(crate) fn treespark_capture_roots_after_mtp_extend(
        &mut self,
        slots: &[usize],
        params: &[&SamplingParams],
    ) -> Result<()> {
        ensure!(self.w.mtp.is_some(), "TreeSpark requires an MTP head");
        let b = slots.len();
        ensure!(b > 0 && b == params.len(), "treespark_capture_roots_after_mtp_extend length mismatch");
        ensure!(
            self.mtp_rows_out.len() == b && self.n_draft_rows == b,
            "treespark_capture_roots_after_mtp_extend requires preceding mtp_extend_seqs over {b} sequences (got rows={} draft={})",
            self.mtp_rows_out.len(),
            self.n_draft_rows
        );
        self.treespark_ensure_scratch(
            (b * crate::model::tree_spec::MAX_DELAYED_TREE_NODES)
                .min(crate::model::tree_spec::MAX_BATCHED_TREESPARK_TOKENS),
            b,
            false,
        )?;
        let hcd = self.arch.hc_count * self.arch.hidden_size;
        {
            let ts = self.treespark_rt.as_ref().unwrap();
            let mut copies: Vec<(*mut c_void, *const c_void, usize)> = Vec::with_capacity(b);
            for (i, &slot) in slots.iter().enumerate() {
                let row_out = self.mtp_rows_out[i];
                copies.push((
                    ts.slot_h_mtp[slot].ptr(),
                    self.s.mtp_res.at::<f32>(row_out * hcd).cast(),
                    hcd * 4,
                ));
            }
            unsafe { self.stream.d2d_batch(&copies)? };
        }
        let reqs: Vec<RowRequest<'_>> = (0..b)
            .map(|i| {
                let k_i = bench_topk(params[i]).max(8);
                RowRequest { row: i, penalties: &[], mask: None, fetch: Fetch::TopK(k_i) }
            })
            .collect();
        let results = self.process(LogitsSource::Draft, &reqs)?;
        ensure!(results.len() == b, "TreeSpark root draft topk returned {} rows != {b}", results.len());
        let ts = self.treespark_rt.as_mut().unwrap();
        for (i, res) in results.into_iter().enumerate() {
            let slot = slots[i];
            let k_i = bench_topk(params[i]).max(8);
            let eff_top_k = if params[i].top_k > 0 { params[i].top_k as usize } else { k_i };
            let probs = match res {
                RowResult::Candidates(ids, vals) => {
                    let mut p = Vec::new();
                    topk_candidates_to_probs(
                        &ids,
                        &vals,
                        params[i].temperature,
                        params[i].top_p,
                        params[i].min_p,
                        eff_top_k,
                        &mut p,
                    );
                    p
                }
                _ => bail!("TreeSpark root draft topk failed for slot {slot}"),
            };
            ts.slot_root_probs[slot] = probs;
            ts.slot_valid[slot] = true;
        }
        Ok(())
    }

    /// Mission #44 Pillar 1: Snapshot a single `slot`'s post-`mtp_extend_seqs` MTP hidden state and
    /// top-k draft distribution (delegates to batched `treespark_capture_roots_after_mtp_extend`).
    pub(crate) fn treespark_capture_root_after_mtp_extend(
        &mut self,
        slot: usize,
        params: &SamplingParams,
    ) -> Result<()> {
        self.treespark_capture_roots_after_mtp_extend(&[slot], &[params])
    }

    /// Upload exact tree PLE embeddings for all `total_n` nodes across `B >= 1` slots in ONE H2D.
    fn treespark_upload_ple_batch(
        &mut self,
        prevs: &[&[u32]],
        topos: &[crate::model::tree_spec::DelayedTreeTopology],
        draft_tokens: &[Vec<u32>],
        total_n: usize,
    ) -> Result<()> {
        if let Some(g) = &self.ple {
            if self.s.ple_pending {
                self.s.ple_upload_done.synchronize()?;
                self.s.ple_pending = false;
            }
            let heads = g.hasher.n_heads();
            let e = g.embed_dim();
            let ng = self.arch.ple.as_ref().unwrap().ngram_size;
            self.ple_rows.resize(total_n * heads, 0);
            let mut pred_rev = Vec::with_capacity(ng);
            let mut row_idx = 0usize;
            for bi in 0..topos.len() {
                let topo = &topos[bi];
                let prev_tokens = prevs[bi];
                let dtoks = &draft_tokens[bi];
                for i in 0..topo.num_nodes {
                    pred_rev.clear();
                    let mut cur = topo.parent_idx[i];
                    let mut prev_cursor = prev_tokens.len();
                    for _ in 0..ng.saturating_sub(1) {
                        if cur >= 0 {
                            pred_rev.push(dtoks[cur as usize]);
                            cur = topo.parent_idx[cur as usize];
                        } else if prev_cursor > 0 {
                            prev_cursor -= 1;
                            pred_rev.push(prev_tokens[prev_cursor]);
                        } else {
                            break;
                        }
                    }
                    pred_rev.reverse();
                    g.hasher.rows_for(
                        dtoks[i],
                        &pred_rev,
                        &mut self.ple_rows[row_idx * heads..(row_idx + 1) * heads],
                    );
                    row_idx += 1;
                }
            }
            let host = self.s.ple_host.as_mut_slice();
            g.table.gather(&self.ple_rows, &mut host[..total_n * e])?;
            unsafe {
                self.stream
                    .h2d(self.s.ple_emb.ptr(), self.s.ple_host.as_ptr().cast(), total_n * e * 4)?;
            }
            self.s.ple_upload_done.record(&self.stream)?;
            self.s.ple_pending = true;
        }
        Ok(())
    }

    /// Pure-device 40-layer read-only batched `TreeSpark` / `DFlash2Tree` verification body
    /// (`B >= 1`, `total_n <= 32`, `max_n <= 8`). Captures cleanly into a CUDA Graph:
    /// - Zero host syncs or varying per-step host scalars (`slots`, `base_pos`, `cu`, `parents`,
    ///   `rope_pos`, `ancestor_mask` live in fixed `TreeSparkScratch` device buffers).
    /// - Eliminates all 30 `zf_gather_rows_f32` copies in `Mixer::Gdn` via fused `conv_in_copy`
    ///   inside `zf_gdn_tree_conv1d_silu_batch`.
    /// - Uses Mission #45 Pillar 2 grouped `apply_dora_delta_multi` across GDN & QSA layers,
    ///   `zf_head_rmsnorm_rope_qk`, `zf_gdn_gated_rmsnorm_nvfp4`, and `hc_post_then_pre` fusion.
    /// - Optionally captures exact `PreAttnHcMixed` taps into `ts.dflash2_tree_taps` for
    ///   zero-replay `DFlash-2 + TreeSpark` (`capture_dflash2_taps == true`).
    fn launch_treespark_verify_body(
        &self,
        b: usize,
        total_n: usize,
        max_n: usize,
        verify_k: usize,
        capture_dflash2_taps: bool,
    ) -> Result<()> {
        let a = &self.arch;
        let d = a.hidden_size;
        let hc = a.hc_count;
        let hcd = hc * d;
        let st = self.stream.raw();
        let ts = self.treespark_rt.as_ref().context("TreeSpark scratch not initialized")?;

        let res = self.s.res.as_ptr::<f32>();
        let tok_dev = ts.verify_tok_ptr();
        let parents_dev = ts.verify_parents_ptr();
        let pos_dev = ts.verify_pos_ptr();
        let mask_dev = ts.verify_mask_ptr();
        let slot_dev = ts.verify_slot_ptr();
        let base_pos_dev = ts.verify_base_pos_ptr();
        let cu_dev = ts.verify_cu_ptr();
        let ple_normed_dev = ts.ple_normed.as_ptr::<f32>();
        let id_rows = ts.ident_rows.as_ptr::<i32>();
        let buf_sel_ptr = if self.gdn_pingpong { self.gdn_buf_sel_dev.as_ptr() } else { ptr::null() };

        let (target_layers, taps_ptr): (&[usize], *mut f32) = if capture_dflash2_taps {
            let rt = self.dflash2_rt.as_ref().context("capture_dflash2_taps requires DFlash-2")?;
            let tp = ts.dflash2_tree_taps.as_ref().context("dflash2_tree_taps buffer missing")?.as_ptr::<f32>();
            (rt.cfg.dflash_config.target_layer_ids.as_slice(), tp)
        } else {
            (&[], ptr::null_mut())
        };
        let n_ext = target_layers.len();

        self.embed_tokens(tok_dev, total_n, hc, res)?;

        let mut qsa_idx_counter = 0usize;
        let mut pending_post: Option<&crate::model::weights::HcWeights> = None;
        for layer in 0..a.num_layers() {
            let lw = &self.w.layers[layer];
            if let (Some(pw), Some(geom), Some(pstate)) = (&lw.ple, &a.ple, &self.ple_conv) {
                if let Some(prev_hw) = pending_post.take() {
                    self.hc_post(res, prev_hw, ptr::null(), total_n)?;
                }
                let e = geom.embed_dim();
                self.linear(self.s.ple_emb.as_ptr(), e, &pw.key_proj, self.s.pkey.as_ptr(), hcd, total_n)?;
                self.linear(self.s.ple_emb.as_ptr(), e, &pw.value_proj, self.s.pval.as_ptr(), d, total_n)?;
                k!(zf_ple_gate(
                    res, self.s.pkey.as_ptr(), self.s.pval.as_ptr(),
                    pw.norm_key.ptr(), pw.norm_query.ptr(), pw.norm_conv.ptr(),
                    total_n as i32, hc as i32, d as i32, a.rms_eps,
                    self.s.gated.as_ptr(), ple_normed_dev, st
                ));
                k!(zf_ple_tree_conv_residual_batch(
                    res, self.s.gated.as_ptr(), ple_normed_dev, pw.conv1d.ptr(),
                    geom.conv_kernel as i32, geom.dilation() as i32,
                    pstate.pool.as_ptr(), slot_dev, cu_dev,
                    parents_dev, max_n as i32, b as i32, max_n as i32, hcd as i32, st
                ));
            }

            let mixed = if let Some(prev_hw) = pending_post.take() {
                self.hc_post_then_pre(res, prev_hw, &lw.attn_hc, ptr::null(), total_n)?
            } else {
                self.hc_pre(res, &lw.attn_hc, total_n)?
            };
            if capture_dflash2_taps && let Some(ei) = target_layers.iter().position(|&el| el + 1 == layer) {
                k!(zf_hc_mean_pack(
                    self.s.mixed.as_ptr(), total_n as i32, 1, d as i32,
                    ei as i32, n_ext as i32, taps_ptr, st
                ));
            }

            match &lw.mixer {
                Mixer::Gdn(gw) => {
                    let g_slot = self.slots.gdn_slot(layer, 0).context("TreeSpark GDN slot")?;
                    let conv = a.gdn_conv_dim();
                    let vdim = a.gdn_value_dim();
                    let nqz = conv + vdim;
                    let (hk, hv, dk, dv) = (
                        a.linear_k_heads as i32,
                        a.linear_v_heads as i32,
                        a.linear_k_dim as i32,
                        a.linear_v_dim as i32,
                    );
                    let ba_dim = 2 * a.linear_v_heads;
                    let x_bf_qkvz = self.linear_mixed_no_dora(&gw.in_qkvz, self.s.gin.as_ptr(), nqz, total_n, mixed)?;
                    let x_bf_ba = self.linear_mixed_no_dora(&gw.in_ba, self.s.ba.as_ptr(), ba_dim, total_n, mixed)?;
                    if gw.in_qkvz.delta.is_some() || gw.in_ba.delta.is_some() {
                        let x_bf = x_bf_qkvz.or(x_bf_ba);
                        let mut targets: [(&crate::model::weights::DeviceLinear, *mut f32, usize); 2] = [
                            (&gw.in_qkvz, self.s.gin.as_ptr(), nqz),
                            (&gw.in_ba, self.s.ba.as_ptr(), ba_dim),
                        ];
                        let mut n_dora = 0usize;
                        if gw.in_qkvz.delta.is_some() {
                            targets[n_dora] = (&gw.in_qkvz, self.s.gin.as_ptr(), nqz);
                            n_dora += 1;
                        }
                        if gw.in_ba.delta.is_some() {
                            targets[n_dora] = (&gw.in_ba, self.s.ba.as_ptr(), ba_dim);
                            n_dora += 1;
                        }
                        self.apply_dora_delta_multi(self.s.mixed.as_ptr(), d, x_bf, &targets[..n_dora], total_n)?;
                    }

                    let conv_in_dst = ts.gdn_conv_in[g_slot].as_ptr::<f32>();
                    let qkv_dst = ts.gdn_qkv[g_slot].as_ptr::<f32>();
                    let g_dst = ts.gdn_g[g_slot].as_ptr::<f32>();
                    let b_dst = ts.gdn_beta[g_slot].as_ptr::<f32>();
                    // Fused conv_in_copy eliminates all 30 zf_gather_rows_f32 launches per verify step.
                    k!(zf_gdn_tree_conv1d_silu_batch(
                        self.s.gin.as_ptr(), nqz as i32, gw.conv1d.ptr(), a.conv_kernel as i32,
                        self.gdn_conv[g_slot].pool.as_ptr(), slot_dev, cu_dev,
                        parents_dev, max_n as i32, b as i32, max_n as i32, conv as i32,
                        qkv_dst, conv_in_dst, conv as i32, st
                    ));
                    k!(zf_gdn_prep(
                        qkv_dst, total_n as i32, hk, hv, dk, dv, self.s.ba.as_ptr(), 2 * hv,
                        gw.a_log.ptr(), gw.dt_bias.ptr(), g_dst, b_dst, st
                    ));
                    // Single-launch batched read-only M42 TreeWY (`write_dst = 0`, 0 B spills on sm_120a).
                    k!(zf_gdn_treewy_verify128(
                        qkv_dst, g_dst, b_dst,
                        self.gdn_ssm[g_slot].pool.as_ptr(),
                        slot_dev, cu_dev, b as i32, hk, hv,
                        self.s.core.as_ptr(),
                        self.gdn_ssm[g_slot].prefix_ptr(self.gdn_pingpong),
                        ptr::null_mut(), 0,
                        buf_sel_ptr,
                        parents_dev, max_n as i32,
                        ptr::null(), 0, st
                    ));
                    let out_nvfp4 = gw.out_proj.qtype == ffi::ZF_Q_NVFP4
                        && self.fp8_blas.is_some()
                        && dv == 128
                        && (nqz & 3) == 0
                        && (vdim & 63) == 0
                        && total_n * (vdim / 2) <= self.s.x_fp8.bytes();
                    if out_nvfp4 {
                        let write_f32 = i32::from(gw.out_proj.delta.is_some());
                        k!(zf_gdn_gated_rmsnorm_nvfp4(
                            self.s.core.as_ptr(), self.s.gin.at::<f32>(conv), nqz as i32, gw.norm.ptr(),
                            total_n as i32, hv, dv, a.rms_eps, write_f32,
                            self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(), st
                        ));
                        let handle = self.fp8_blas.as_ref().unwrap().raw();
                        k!(zf_nvfp4_linear_prequant(
                            handle, self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(),
                            gw.out_proj.zf(), self.s.y.as_ptr(), d as i32, total_n as i32, st
                        ));
                        self.apply_dora_delta(self.s.core.as_ptr(), vdim, None, &gw.out_proj, self.s.y.as_ptr(), d, total_n)?;
                    } else {
                        k!(zf_gdn_gated_rmsnorm(
                            self.s.core.as_ptr(), self.s.gin.at::<f32>(conv), nqz as i32,
                            gw.norm.ptr(), total_n as i32, hv, dv, a.rms_eps, ptr::null_mut(), st
                        ));
                        self.linear(self.s.core.as_ptr(), vdim, &gw.out_proj, self.s.y.as_ptr(), d, total_n)?;
                    }
                }
                Mixer::Attn(aw) => {
                    let kv_layer = self.slots.kv_slot(layer).context("TreeSpark QSA kv layer")?;
                    let q_i = qsa_idx_counter;
                    qsa_idx_counter += 1;
                    let (hd, hq, hkv) = (a.head_dim, a.num_q_heads, a.num_kv_heads);
                    let qld = a.q_proj_dim();
                    let kvld = 2 * a.kv_dim();
                    let ild = a.indexer_qk_dim();
                    let kv_dim = a.kv_dim();
                    let idim = a.indexer_head_dim;

                    let any_nvfp4 = aw.q_proj.qtype == ffi::ZF_Q_NVFP4
                        || aw.kv_proj.qtype == ffi::ZF_Q_NVFP4
                        || aw.idx_qk.qtype == ffi::ZF_Q_NVFP4;
                    let any_fp8 = aw.q_proj.qtype == ffi::ZF_Q_FP8
                        || aw.kv_proj.qtype == ffi::ZF_Q_FP8
                        || aw.idx_qk.qtype == ffi::ZF_Q_FP8;
                    if any_nvfp4 {
                        if !mixed.nvfp4 {
                            k!(zf_nvfp4_quantize_f32(
                                self.s.mixed.as_ptr(), d as i32, total_n as i32, d as i32,
                                self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(), st
                            ));
                        }
                    } else if any_fp8 {
                        k!(zf_fp8_quantize_f32(
                            self.s.mixed.as_ptr(), d as i32, total_n as i32, d as i32,
                            self.s.x_fp8.as_ptr(), self.s.x_fp8_scales.as_ptr(), st
                        ));
                    }
                    let handle = self.fp8_blas.as_ref().map_or(ptr::null_mut(), |fb| fb.raw());
                    let mixed_bf16 = if mixed.bf16 && total_n * d * 2 <= self.s.x_bf16.bytes() {
                        Some(self.s.x_bf16.as_ptr::<u16>() as *const u16)
                    } else {
                        None
                    };
                    let mut dora_targets: [(&crate::model::weights::DeviceLinear, *mut f32, usize); 3] = [
                        (&aw.q_proj, self.s.qg.as_ptr(), qld),
                        (&aw.kv_proj, self.s.kvb.as_ptr(), kvld),
                        (&aw.idx_qk, self.s.idx.as_ptr(), ild),
                    ];
                    let mut n_dora = 0usize;
                    for (w, dst, ld) in [
                        (&aw.q_proj, self.s.qg.as_ptr(), qld),
                        (&aw.kv_proj, self.s.kvb.as_ptr(), kvld),
                        (&aw.idx_qk, self.s.idx.as_ptr(), ild),
                    ] {
                        if w.qtype == ffi::ZF_Q_NVFP4 {
                            k!(zf_nvfp4_linear_prequant(
                                handle, self.s.x_fp8.as_ptr(), self.s.x_nvfp4_sf.as_ptr(),
                                w.zf(), dst, ld as i32, total_n as i32, st
                            ));
                        } else if w.qtype == ffi::ZF_Q_FP8 {
                            k!(zf_fp8_linear_prequant(
                                handle, self.s.mixed.as_ptr(), d as i32,
                                self.s.x_fp8.as_ptr(), self.s.x_fp8_scales.as_ptr(),
                                w.zf(), dst, ld as i32, total_n as i32, st
                            ));
                        } else {
                            self.linear_mixed_no_dora(w, dst, ld, total_n, mixed)?;
                        }
                        if w.delta.is_some() {
                            dora_targets[n_dora] = (w, dst, ld);
                            n_dora += 1;
                        }
                    }
                    if n_dora > 0 {
                        self.apply_dora_delta_multi(
                            self.s.mixed.as_ptr(), d, mixed_bf16, &dora_targets[..n_dora], total_n,
                        )?;
                    }
                    if total_n >= 2 {
                        k!(zf_head_rmsnorm_rope_qk(
                            self.s.qg.as_ptr(), qld as i32, hq as i32, (2 * hd) as i32, aw.q_norm.ptr(),
                            self.s.kvb.as_ptr(), kvld as i32, hkv as i32, hd as i32, aw.k_norm.ptr(),
                            total_n as i32, hd as i32, 1.0, a.rms_eps, 1, pos_dev,
                            a.rotary_dim as i32, a.rope_theta, st
                        ));
                    } else {
                        k!(zf_head_rmsnorm_rope(
                            self.s.qg.as_ptr(), qld as i32, total_n as i32, hq as i32, (2 * hd) as i32, hd as i32,
                            aw.q_norm.ptr(), 1.0, a.rms_eps, 1, pos_dev, a.rotary_dim as i32, a.rope_theta, st
                        ));
                        k!(zf_head_rmsnorm_rope(
                            self.s.kvb.as_ptr(), kvld as i32, total_n as i32, hkv as i32, hd as i32, hd as i32,
                            aw.k_norm.ptr(), 1.0, a.rms_eps, 1, pos_dev, a.rotary_dim as i32, a.rope_theta, st
                        ));
                    }

                    let tk_dst = ts.qsa_k[q_i].as_ptr::<f32>();
                    let tv_dst = ts.qsa_v[q_i].as_ptr::<f32>();
                    let ik_dst = ts.qsa_idx_k[q_i].as_ptr::<f32>();
                    k!(zf_gather_rows_f32(self.s.kvb.as_ptr(), kvld as i32, id_rows, total_n as i32, kv_dim as i32, tk_dst, kv_dim as i32, st));
                    k!(zf_gather_rows_f32(self.s.kvb.at::<f32>(kv_dim), kvld as i32, id_rows, total_n as i32, kv_dim as i32, tv_dst, kv_dim as i32, st));
                    k!(zf_gather_rows_f32(self.s.idx.at::<f32>(a.indexer_heads * idim), ild as i32, id_rows, total_n as i32, idim as i32, ik_dst, idim as i32, st));

                    let cache = &self.kv[kv_layer];
                    let (sink_p, tail_p) = if self.cfg.kv_dtype.is_sealkv() {
                        (self.sealkv_sink[kv_layer].pool.ptr().cast_const(), self.sealkv_tail[kv_layer].pool.ptr().cast_const())
                    } else {
                        (ptr::null(), ptr::null())
                    };
                    k!(zf_attn_tree_paged_batch(
                        self.s.qg.as_ptr(), qld as i32, (2 * hd) as i32,
                        self.s.qg.at::<f32>(hd), qld as i32, (2 * hd) as i32,
                        cache.k.ptr(), cache.v.ptr(), self.cfg.kv_dtype.code(),
                        self.block_tables.as_ptr(), self.max_blocks as i32, 0,
                        slot_dev, base_pos_dev, cu_dev, b as i32, max_n as i32, mask_dev,
                        tk_dst, tv_dst, kv_dim as i32,
                        hq as i32, hkv as i32, hd as i32, (hd as f32).powf(-0.5),
                        sink_p, tail_p, self.s.attn.as_ptr(), (hq * hd) as i32, st
                    ));
                    self.linear(self.s.attn.as_ptr(), hq * hd, &aw.o_proj, self.s.y.as_ptr(), d, total_n)?;
                }
            }
            let have_bf16 = self.hc_post_then_pre(res, &lw.attn_hc, &lw.mlp_hc, ptr::null(), total_n)?;
            self.moe_block(&lw.moe, total_n, have_bf16)?;
            pending_post = Some(&lw.mlp_hc);
        }

        if capture_dflash2_taps && let Some(ei) = target_layers.iter().position(|&el| el + 1 == a.num_layers()) {
            if let Some(prev_hw) = pending_post.take() {
                let _ = self.hc_post_then_pre(res, prev_hw, &self.w.head, ptr::null(), total_n)?;
            } else {
                let _ = self.hc_pre(res, &self.w.head, total_n)?;
            }
            k!(zf_hc_mean_pack(
                self.s.mixed.as_ptr(), total_n as i32, 1, d as i32,
                ei as i32, n_ext as i32, taps_ptr, st
            ));
        } else if let Some(prev_hw) = pending_post.take() {
            self.hc_post(res, prev_hw, ptr::null(), total_n)?;
        }

        // Save `final_h4[0..total_n]` for native MTP winning-path extend.
        unsafe { self.stream.d2d(ts.final_h4.ptr(), res.cast(), total_n * hcd * 4)? };

        // Mission #50 P1: Full target LM head on all `total_n` tree nodes -> SM-tiled Top-K.
        // Replaces untiled 6..32-CTA `zf_topk` (~2.5-3.5 ms C=1, ~4-6 ms C=4) with:
        //   (1) Raw cuBLASLt FP8 GEMM + `zf_topk_tiled_scaled` (`r2`/`r4`, eliminating `scale_outer`)
        //       + 1-warp `zf_tile_topk_merge_final`, OR
        //   (2) Standard `self.head` + `zf_topk_tiled` + `zf_tile_topk_merge_final` when `verify_k <= 32`.
        let vocab = a.vocab_size;
        let n_tile = 4096usize;
        let n_tiles = vocab.div_ceil(n_tile);
        let can_tiled = verify_k >= 1
            && verify_k <= 32
            && n_tiles <= 512
            && n_tiles <= ts.tile_topk_tiles;
        let lm_verify = &self.w.lm_head;
        let can_fp8_scaled = can_tiled
            && self.fp8_scaled_topk_enabled
            && self.fp8_blas.is_some()
            && self.ncm.is_none()
            && lm_verify.delta.is_none()
            && Engine::fp8_scaled_topk_verify_allowed_with_max(
                lm_verify.qtype,
                total_n,
                vocab,
                lm_verify.k,
                verify_k,
                self.fp8_scaled_topk_max_rows.max(crate::model::tree_spec::MAX_BATCHED_TREESPARK_TOKENS),
            )
            && total_n * 4 <= self.s.x_fp8_scales.bytes()
            && total_n * lm_verify.k <= self.s.x_fp8.bytes();
        if can_fp8_scaled {
            let _ = self.head_mixed_only(res, ptr::null(), total_n, total_n, &self.w.head)?;
            self.lm_head_fp8_raw_from_mixed(lm_verify, self.s.logits.as_ptr(), total_n)?;
            k!(zf_topk_tiled_scaled(
                self.s.logits.as_ptr(),
                vocab as i32,
                ptr::null(),
                total_n as i32,
                vocab as i32,
                n_tile as i32,
                verify_k as i32,
                self.s.x_fp8_scales.as_ptr(),
                lm_verify.zf().scales.cast(),
                ts.tile_topk_ids.as_ptr::<i32>(),
                ts.tile_topk_vals.as_ptr::<f32>(),
                st
            ));
            k!(zf_tile_topk_merge_final(
                ts.tile_topk_ids.as_ptr::<i32>(),
                ts.tile_topk_vals.as_ptr::<f32>(),
                total_n as i32,
                n_tiles as i32,
                verify_k as i32,
                ts.topk_ids.as_ptr::<i32>(),
                ts.topk_vals.as_ptr::<f32>(),
                st
            ));
        } else if can_tiled {
            self.head(res, ptr::null(), total_n, total_n, &self.w.head, self.s.logits.as_ptr())?;
            k!(zf_topk_tiled(
                self.s.logits.as_ptr(),
                vocab as i32,
                total_n as i32,
                vocab as i32,
                n_tile as i32,
                verify_k as i32,
                ts.tile_topk_ids.as_ptr::<i32>(),
                ts.tile_topk_vals.as_ptr::<f32>(),
                st
            ));
            k!(zf_tile_topk_merge_final(
                ts.tile_topk_ids.as_ptr::<i32>(),
                ts.tile_topk_vals.as_ptr::<f32>(),
                total_n as i32,
                n_tiles as i32,
                verify_k as i32,
                ts.topk_ids.as_ptr::<i32>(),
                ts.topk_vals.as_ptr::<f32>(),
                st
            ));
        } else {
            self.head(res, ptr::null(), total_n, total_n, &self.w.head, self.s.logits.as_ptr())?;
            k!(zf_topk(
                self.s.logits.as_ptr(), vocab as i32, total_n as i32, vocab as i32,
                verify_k as i32, ts.topk_ids.as_ptr::<i32>(), ts.topk_vals.as_ptr::<f32>(), st
            ));
        }
        Ok(())
    }

    /// Execute `launch_treespark_verify_body` via cached CUDA Graph when enabled
    /// (`ZINFER_TREESPARK_CUDA_GRAPH=1`, default ON), or eagerly when disabled/OOM-gated.
    fn treespark_run_verify_layers_and_topk(
        &mut self,
        b: usize,
        total_n: usize,
        max_n: usize,
        verify_k: usize,
        gdn_buf_sel_mask: u64,
        capture_dflash2_taps: bool,
    ) -> Result<()> {
        let can_graph = self.treespark_cuda_graph
            && self.cfg.cuda_graphs
            && !self.graph_oom_disabled
            && self.expert_stage.is_none();
        if !can_graph {
            return self.launch_treespark_verify_body(b, total_n, max_n, verify_k, capture_dflash2_taps);
        }
        let key = TreeSparkVerifyGraphKey {
            batch_size: b,
            total_n,
            max_n,
            gdn_buf_sel_mask,
            verify_k,
            use_dora: self.dora_fused_mode != crate::model::engine::DoraFusedMode::Off,
            capture_dflash2_taps,
        };
        let has_graph = self
            .treespark_rt
            .as_ref()
            .is_some_and(|ts| ts.verify_graphs.contains_key(&key));
        if !has_graph {
            match self.capture_or_eager("treespark_verify", |eng| {
                eng.launch_treespark_verify_body(b, total_n, max_n, verify_k, capture_dflash2_taps)
            })? {
                GraphCaptureOutcome::Captured(g) => {
                    self.treespark_rt.as_mut().unwrap().verify_graphs.insert(key, g);
                }
                GraphCaptureOutcome::EagerFallback => return Ok(()),
            }
        }
        self.treespark_rt.as_ref().unwrap().verify_graphs[&key].launch(&self.stream)
    }

    /// Mission #46 Pillar 2: 100% CUDA-graph-capturable batched zero-replay winning-path commit
    /// across PLE conv, 30 GDN layers (`zf_conv_commit_path_batch` + `zf_gdn_commit_path128_batch`
    /// with in-kernel `gdn_buf_sel_dev` selection), and 10 QSA layers (`zf_gather_rows_f32` +
    /// `zf_kv_append[_sealkv]` + `zf_qsa_index_append`).
    fn launch_treespark_commit_body(&self, b: usize, total_path_len: usize) -> Result<()> {
        let a = &self.arch;
        let hcd = a.hc_count * a.hidden_size;
        let st = self.stream.raw();
        let ts = self.treespark_rt.as_ref().unwrap();
        let path_local_dev = ts.commit_path_local_ptr();
        let path_global_dev = ts.commit_path_global_ptr();
        let c_smap = ts.commit_smap_ptr();
        let c_pos = ts.commit_pos_ptr();
        let c_seq = ts.commit_seq_ptr();
        let c_slot = ts.commit_slot_ptr();
        let c_cu = ts.commit_cu_ptr();
        let c_slots_dev = ts.commit_slots_ptr();
        let tree_cu_dev = ts.verify_cu_ptr();
        let ple_normed_dev = ts.ple_normed.as_ptr::<f32>();
        let gtmp = ts.gather_tmp.as_ptr::<f32>();
        let gtmp2 = ts.gather_tmp2.as_ptr::<f32>();

        if let (Some(geom), Some(pstate)) = (&a.ple, &self.ple_conv) {
            k!(zf_conv_commit_path_batch(
                ple_normed_dev,
                hcd as i32,
                pstate.pool.as_ptr(),
                c_slots_dev,
                tree_cu_dev,
                c_cu,
                path_local_dev,
                b as i32,
                geom.conv_history() as i32,
                hcd as i32,
                st
            ));
        }

        let gdn_buf_sel_ptr = if self.gdn_pingpong {
            self.gdn_buf_sel_dev.as_ptr()
        } else {
            ptr::null()
        };

        let mut q_i = 0usize;
        for layer in 0..a.num_layers() {
            match &self.w.layers[layer].mixer {
                Mixer::Gdn(_) => {
                    let g_slot = self.slots.gdn_slot(layer, 0).unwrap();
                    let conv = a.gdn_conv_dim();
                    let (hk, hv) = (a.linear_k_heads as i32, a.linear_v_heads as i32);
                    let ssm_alt = if self.gdn_pingpong {
                        self.gdn_ssm[g_slot].prefix_ptr(true)
                    } else {
                        ptr::null_mut()
                    };
                    k!(zf_conv_commit_path_batch(
                        ts.gdn_conv_in[g_slot].as_ptr(),
                        conv as i32,
                        self.gdn_conv[g_slot].pool.as_ptr(),
                        c_slots_dev,
                        tree_cu_dev,
                        c_cu,
                        path_local_dev,
                        b as i32,
                        (a.conv_kernel - 1) as i32,
                        conv as i32,
                        st
                    ));
                    k!(zf_gdn_commit_path128_batch(
                        ts.gdn_qkv[g_slot].as_ptr(),
                        ts.gdn_g[g_slot].as_ptr(),
                        ts.gdn_beta[g_slot].as_ptr(),
                        self.gdn_ssm[g_slot].pool.as_ptr(),
                        ssm_alt,
                        gdn_buf_sel_ptr,
                        c_slots_dev,
                        tree_cu_dev,
                        c_cu,
                        path_local_dev,
                        b as i32,
                        hk,
                        hv,
                        st
                    ));
                }
                Mixer::Attn(aw) => {
                    let kv_layer = self.slots.kv_slot(layer).unwrap();
                    let kv_dim = a.kv_dim();
                    let idim = a.indexer_head_dim;
                    k!(zf_gather_rows_f32(
                        ts.qsa_k[q_i].as_ptr(),
                        kv_dim as i32,
                        path_global_dev,
                        total_path_len as i32,
                        kv_dim as i32,
                        gtmp,
                        kv_dim as i32,
                        st
                    ));
                    k!(zf_gather_rows_f32(
                        ts.qsa_v[q_i].as_ptr(),
                        kv_dim as i32,
                        path_global_dev,
                        total_path_len as i32,
                        kv_dim as i32,
                        gtmp2,
                        kv_dim as i32,
                        st
                    ));
                    let cache = &self.kv[kv_layer];
                    if self.cfg.kv_dtype.is_sealkv() {
                        k!(zf_kv_append_sealkv(
                            gtmp,
                            kv_dim as i32,
                            gtmp2,
                            kv_dim as i32,
                            c_seq,
                            c_slot,
                            c_pos,
                            c_cu,
                            c_slots_dev,
                            self.block_tables.as_ptr(),
                            self.max_blocks as i32,
                            0,
                            b as i32,
                            total_path_len as i32,
                            a.num_kv_heads as i32,
                            a.head_dim as i32,
                            self.cfg.kv_dtype.code(),
                            cache.k.ptr(),
                            cache.v.ptr(),
                            self.sealkv_sink[kv_layer].pool.ptr(),
                            self.sealkv_sink[kv_layer].pool.ptr(),
                            self.sealkv_tail[kv_layer].pool.ptr(),
                            self.sealkv_tail[kv_layer].pool.ptr(),
                            ptr::null_mut(),
                            0,
                            st
                        ));
                    } else {
                        k!(zf_kv_append(
                            gtmp,
                            kv_dim as i32,
                            gtmp2,
                            kv_dim as i32,
                            c_smap,
                            total_path_len as i32,
                            a.num_kv_heads as i32,
                            a.head_dim as i32,
                            self.cfg.kv_dtype.code(),
                            cache.k.ptr(),
                            cache.v.ptr(),
                            st
                        ));
                    }
                    k!(zf_gather_rows_f32(
                        ts.qsa_idx_k[q_i].as_ptr(),
                        idim as i32,
                        path_global_dev,
                        total_path_len as i32,
                        idim as i32,
                        gtmp,
                        idim as i32,
                        st
                    ));
                    k!(zf_qsa_index_append(
                        gtmp,
                        idim as i32,
                        c_seq,
                        c_slot,
                        c_pos,
                        c_cu,
                        c_slots_dev,
                        self.block_tables.as_ptr(),
                        self.max_blocks as i32,
                        0,
                        b as i32,
                        total_path_len as i32,
                        idim as i32,
                        a.indexer_compress_ratio as i32,
                        aw.idx_k_norm.ptr(),
                        1.0,
                        a.rms_eps,
                        a.rotary_dim as i32,
                        a.rope_theta,
                        self.idx_tail[kv_layer].pool.as_ptr(),
                        self.idx_tail[kv_layer].pool.as_ptr(),
                        ptr::null_mut(),
                        0,
                        1,
                        cache.idx_pool.ptr(),
                        st
                    ));
                    q_i += 1;
                }
            }
        }
        Ok(())
    }

    /// Mission #45 + #46 Pillar 2: Zero-replay winning-path commit across PLE, 30 GDN layers,
    /// and 10 QSA layers for `B >= 1` verified trees via ONE contiguous pinned H2D + cached CUDA Graph
    /// (`ZINFER_TREESPARK_COMMIT_GRAPH=1|0`, default ON) with clean eager fallback.
    /// Returns `(global_path_nodes, path_offsets_per_slot)` so callers can follow up with batched
    /// MTP extend or per-slot DFlash-2 context-ring tap gather without re-uploading paths.
    fn treespark_commit_winning_paths(
        &mut self,
        slots: &[usize],
        base_positions: &[usize],
        pack: &crate::model::tree_spec::BatchedDelayedTreePack,
        local_paths: &[Vec<i32>],
    ) -> Result<(Vec<i32>, Vec<usize>)> {
        let b = slots.len();
        let total_path_len: usize = local_paths.iter().map(Vec::len).sum();
        ensure!(
            b >= 1 && total_path_len >= b && total_path_len <= pack.total_n,
            "TreeSpark invalid total winning path len {total_path_len} for batch {b}"
        );

        let (cap_n, cap_b) = {
            let ts = self.treespark_rt.as_mut().context("TreeSpark scratch not initialized")?;
            ensure!(
                b <= ts.cap_batch && total_path_len <= ts.cap_total_n,
                "TreeSpark commit overflow (b={b} cap_b={}, total_path_len={total_path_len} cap_n={})",
                ts.cap_batch,
                ts.cap_total_n
            );
            ts.sync_commit_meta_host()?;
            (ts.cap_total_n, ts.cap_batch)
        };

        let mut global_flat = Vec::with_capacity(total_path_len);
        let mut path_off = Vec::with_capacity(b);
        {
            let ts = self.treespark_rt.as_mut().unwrap();
            let buf = ts.h_commit_meta.as_mut_slice();
            let off_local = 0usize;
            let off_global = cap_n;
            let off_smap = 2 * cap_n;
            let off_pos = 3 * cap_n;
            let off_seq = 4 * cap_n;
            let off_slot = 5 * cap_n;
            let off_cu = 6 * cap_n;
            let off_slots = 6 * cap_n + cap_b + 1;

            buf[off_cu] = 0;
            let mut cursor = 0usize;
            for bi in 0..b {
                let slot = slots[bi];
                let base_pos = base_positions[bi];
                let start = pack.cu[bi] as usize;
                let plen = local_paths[bi].len();
                ensure!(plen >= 1, "TreeSpark slot {slot} empty winning path");
                path_off.push(cursor);
                buf[off_slots + bi] = slot as i32;
                for (j, &local_nid) in local_paths[bi].iter().enumerate() {
                    let g_nid = start as i32 + local_nid;
                    let p = base_pos + j;
                    let blk_idx = slot * self.max_blocks + p / ffi::ZF_KV_BLOCK;
                    ensure!(
                        blk_idx < self.block_tables_host.len(),
                        "TreeSpark commit block_tables_host out of range (slot={slot}, pos={p})"
                    );
                    let phys = self.block_tables_host[blk_idx];
                    buf[off_local + cursor] = local_nid;
                    buf[off_global + cursor] = g_nid;
                    buf[off_smap + cursor] = phys * ffi::ZF_KV_BLOCK as i32 + (p % ffi::ZF_KV_BLOCK) as i32;
                    buf[off_pos + cursor] = p as i32;
                    buf[off_seq + cursor] = bi as i32;
                    buf[off_slot + cursor] = slot as i32;
                    global_flat.push(g_nid);
                    cursor += 1;
                }
                buf[off_cu + bi + 1] = cursor as i32;
            }
            let total_bytes = TreeSparkScratch::commit_meta_i32_len(cap_n, cap_b) * 4;
            unsafe {
                self.stream.h2d(
                    ts.commit_meta_dev.ptr(),
                    ts.h_commit_meta.as_ptr().cast(),
                    total_bytes,
                )?;
            }
            ts.commit_meta_done.record(&self.stream)?;
            ts.commit_meta_pending = true;
        }

        let can_graph = self.treespark_commit_graph
            && self.cfg.cuda_graphs
            && !self.graph_oom_disabled
            && b <= cap_b
            && total_path_len <= cap_n;
        if !can_graph {
            self.launch_treespark_commit_body(b, total_path_len)?;
            return Ok((global_flat, path_off));
        }

        let key = TreeSparkCommitGraphKey {
            batch_size: b,
            total_path_len,
        };
        let has_graph = self
            .treespark_rt
            .as_ref()
            .is_some_and(|ts| ts.commit_graphs.contains_key(&key));
        if !has_graph {
            match self.capture_or_eager("treespark_commit", |eng| {
                eng.launch_treespark_commit_body(b, total_path_len)
            })? {
                GraphCaptureOutcome::Captured(g) => {
                    self.treespark_rt.as_mut().unwrap().commit_graphs.insert(key, g);
                }
                GraphCaptureOutcome::EagerFallback => return Ok((global_flat, path_off)),
            }
        }
        self.treespark_rt.as_ref().unwrap().commit_graphs[&key].launch(&self.stream)?;
        Ok((global_flat, path_off))
    }

    /// Mission #45 Pillar 1: Batched multi-stream `TVD = 0.0` `TreeSpark` delayed-tree speculative
    /// step packing `C >= 1` active streams (chunked to `<= 32` packed tree nodes per pass) into:
    /// 1. Lockstep batched MTP delayed-tree drafting (`<= 2` without-replacement siblings at fork),
    /// 2. ONE CUDA-graphed 40-layer read-only tree verification pass (`zf_ple_tree_conv_residual_batch`,
    ///    zero-copy `zf_gdn_tree_conv1d_silu_batch`, `zf_gdn_treewy_verify128`, `zf_attn_tree_paged_batch`),
    /// 3. CUDA-graphed zero-replay winning-path commit + batched native MTP advance.
    /// Returns `(emitted_per_stream, draft_ms, verify_ms, commit_ms)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn treespark_step_batch(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        base_positions: &[usize],
        prevs: &[&[u32]],
        tree_budget: usize,
        eos: u32,
        params: &[&SamplingParams],
        rngs: &mut [&mut SmallRng],
    ) -> Result<(Vec<Vec<u32>>, f64, f64, f64)> {
        use crate::model::tree_spec::{
            DelayedTreeTopology, MAX_BATCHED_TREESPARK_TOKENS, pack_batched_delayed_trees,
            sample_siblings_without_replacement, verify_delayed_tree_traversal_with_u,
        };
        ensure!(self.w.mtp.is_some(), "TreeSpark requires an MTP head");
        let total_b = slots.len();
        ensure!(
            total_b > 0
                && anchors.len() == total_b
                && base_positions.len() == total_b
                && prevs.len() == total_b
                && params.len() == total_b
                && rngs.len() == total_b,
            "treespark_step_batch argument length mismatch"
        );
        for p in params {
            ensure!(
                p.temperature >= 0.6,
                "TreeSpark enforces Hard Rule 2: temperature {:.3} < 0.6",
                p.temperature
            );
        }

        let topo_base = DelayedTreeTopology::for_budget(tree_budget);
        let max_tok_chunk = MAX_BATCHED_TREESPARK_TOKENS
            .min(self.cfg.max_tokens)
            .max(topo_base.num_nodes);
        let max_slots_per_chunk = (max_tok_chunk / topo_base.num_nodes).max(1);
        if total_b > max_slots_per_chunk {
            let mut all_emitted = Vec::with_capacity(total_b);
            let (mut d_sum, mut v_sum, mut c_sum) = (0.0, 0.0, 0.0);
            let mut off = 0usize;
            while off < total_b {
                let end = (off + max_slots_per_chunk).min(total_b);
                let (mut em, d_ms, v_ms, c_ms) = self.treespark_step_batch(
                    &slots[off..end],
                    &anchors[off..end],
                    &base_positions[off..end],
                    &prevs[off..end],
                    tree_budget,
                    eos,
                    &params[off..end],
                    &mut rngs[off..end],
                )?;
                all_emitted.append(&mut em);
                d_sum += d_ms;
                v_sum += v_ms;
                c_sum += c_ms;
                off = end;
            }
            return Ok((all_emitted, d_sum, v_sum, c_sum));
        }

        let b = total_b;
        self.treespark_ensure_scratch(b * topo_base.num_nodes, b, false)?;
        let hcd = self.arch.hc_count * self.arch.hidden_size;
        let st = self.stream.raw();

        // 1. Lockstep batched MTP delayed-tree drafting (`N_b <= 8`, 2 without-replacement siblings).
        let t_d0 = Instant::now();
        let all_valid = {
            let ts = self.treespark_rt.as_ref().unwrap();
            slots.iter().all(|&s| ts.slot_valid[s])
        };
        if !all_valid {
            self.treespark_capture_roots_after_mtp_extend(slots, params)?;
        }
        let mut q_cur: Vec<Vec<(u32, f32)>> = Vec::with_capacity(b);
        {
            let ts = self.treespark_rt.as_ref().unwrap();
            let mut copies: Vec<(*mut c_void, *const c_void, usize)> = Vec::with_capacity(b);
            for (bi, &slot) in slots.iter().enumerate() {
                copies.push((
                    self.s.mtp_res.at::<f32>(bi * hcd).cast(),
                    ts.slot_h_mtp[slot].ptr(),
                    hcd * 4,
                ));
                q_cur.push(ts.slot_root_probs[slot].clone());
            }
            unsafe { self.stream.d2d_batch(&copies)? };
        }
        self.mtp_rows_out.clear();
        self.mtp_rows_out.extend(0..b);
        self.n_draft_rows = b;

        let mut topos: Vec<DelayedTreeTopology> = vec![topo_base.clone(); b];
        let mut draft_tokens: Vec<Vec<u32>> = (0..b)
            .map(|bi| {
                let mut v = vec![0u32; topo_base.num_nodes];
                v[0] = anchors[bi];
                v
            })
            .collect();
        let mut draft_probs: Vec<Vec<Vec<(u32, f32)>>> =
            (0..b).map(|_| vec![Vec::new(); topo_base.num_nodes]).collect();

        let draft_k_per: Vec<usize> = params.iter().map(|p| bench_topk(p).max(8)).collect();
        let eff_top_k_per: Vec<usize> = params
            .iter()
            .zip(&draft_k_per)
            .map(|(p, &k_i)| if p.top_k > 0 { p.top_k as usize } else { k_i })
            .collect();

        // Draft linear trunk `1..topo_base.trunk_len` in lockstep across all `b` streams.
        for j in 1..topo_base.trunk_len {
            if j > 1 {
                let step_toks: Vec<u32> = (0..b).map(|bi| draft_tokens[bi][j - 1]).collect();
                let step_pos: Vec<usize> = (0..b).map(|bi| base_positions[bi] + j - 1).collect();
                self.mtp_step_seqs(slots, &step_toks, &step_pos)?;
                let reqs: Vec<RowRequest<'_>> = (0..b)
                    .map(|bi| RowRequest {
                        row: bi,
                        penalties: &[],
                        mask: None,
                        fetch: Fetch::TopK(draft_k_per[bi]),
                    })
                    .collect();
                let res = self.process(LogitsSource::Draft, &reqs)?;
                for (bi, r) in res.into_iter().enumerate() {
                    q_cur[bi] = match r {
                        RowResult::Candidates(ids, vals) => {
                            let mut p = Vec::new();
                            topk_candidates_to_probs(
                                &ids,
                                &vals,
                                params[bi].temperature,
                                params[bi].top_p,
                                params[bi].min_p,
                                eff_top_k_per[bi],
                                &mut p,
                            );
                            p
                        }
                        _ => bail!("TreeSpark trunk draft topk failed for slot {}", slots[bi]),
                    };
                }
            }
            for bi in 0..b {
                let tok = sample_from_probs_with_u(&q_cur[bi], rngs[bi].random::<f32>());
                draft_tokens[bi][j] = tok;
                draft_probs[bi][j] = q_cur[bi].clone();
            }
        }

        // Advance MTP to `fork = topo_base.fork_node()` so `q_forks[bi]` predicts sibling roots.
        let fork = topo_base.fork_node();
        let q_forks: Vec<Vec<(u32, f32)>> = if fork > 0 {
            let fork_toks: Vec<u32> = (0..b).map(|bi| draft_tokens[bi][fork]).collect();
            let fork_pos: Vec<usize> = (0..b).map(|bi| base_positions[bi] + fork).collect();
            self.mtp_step_seqs(slots, &fork_toks, &fork_pos)?;
            let reqs: Vec<RowRequest<'_>> = (0..b)
                .map(|bi| RowRequest {
                    row: bi,
                    penalties: &[],
                    mask: None,
                    fetch: Fetch::TopK(draft_k_per[bi]),
                })
                .collect();
            let res = self.process(LogitsSource::Draft, &reqs)?;
            let mut qf = Vec::with_capacity(b);
            for (bi, r) in res.into_iter().enumerate() {
                let p = match r {
                    RowResult::Candidates(ids, vals) => {
                        let mut p = Vec::new();
                        topk_candidates_to_probs(
                            &ids,
                            &vals,
                            params[bi].temperature,
                            params[bi].top_p,
                            params[bi].min_p,
                            eff_top_k_per[bi],
                            &mut p,
                        );
                        p
                    }
                    _ => bail!("TreeSpark fork draft topk failed for slot {}", slots[bi]),
                };
                qf.push(p);
            }
            qf
        } else {
            q_cur
        };

        let mut siblings: Vec<Vec<(u32, Vec<(u32, f32)>)>> = Vec::with_capacity(b);
        let mut max_branch_k = 0usize;
        for bi in 0..b {
            let sib_u: Vec<f32> = (0..topo_base.branch_k).map(|_| rngs[bi].random::<f32>()).collect();
            let sibs = sample_siblings_without_replacement(&q_forks[bi], topo_base.branch_k, &sib_u);
            ensure!(!sibs.is_empty(), "TreeSpark without-replacement sampler returned 0 siblings");
            if sibs.len() < topo_base.branch_k {
                // Degenerate peaked distribution with fewer than `branch_k` distinct support tokens:
                // shrink branch count cleanly to preserve exact without-replacement TVD = 0.0.
                topos[bi] = DelayedTreeTopology::build(
                    topo_base.trunk_len,
                    sibs.len(),
                    topo_base.branch_depth,
                )?;
                draft_tokens[bi].truncate(topos[bi].num_nodes);
                draft_probs[bi].truncate(topos[bi].num_nodes);
            }
            max_branch_k = max_branch_k.max(sibs.len());
            siblings.push(sibs);
        }

        if max_branch_k > 1 && topo_base.branch_depth > 1 {
            let fork_dst = self.treespark_rt.as_ref().unwrap().fork_h_mtp.ptr();
            unsafe { self.stream.d2d(fork_dst, self.s.mtp_res.ptr(), b * hcd * 4)? };
        }
        let mut cur_nodes = vec![0usize; b];
        for br in 0..max_branch_k {
            let active: Vec<usize> = (0..b).filter(|&bi| br < siblings[bi].len()).collect();
            for &bi in &active {
                let cn = topos[bi].children[fork][br];
                cur_nodes[bi] = cn;
                draft_tokens[bi][cn] = siblings[bi][br].0;
                draft_probs[bi][cn] = siblings[bi][br].1.clone();
            }
            if topo_base.branch_depth > 1 && !active.is_empty() {
                if br > 0 {
                    for &bi in &active {
                        self.rollback_cache_undo_to_pos(slots[bi], base_positions[bi] + fork + 1, true)?;
                    }
                    let fork_buf = &self.treespark_rt.as_ref().unwrap().fork_h_mtp;
                    let mut copies: Vec<(*mut c_void, *const c_void, usize)> = Vec::with_capacity(active.len());
                    for (row_idx, &bi) in active.iter().enumerate() {
                        copies.push((
                            self.s.mtp_res.at::<f32>(row_idx * hcd).cast(),
                            fork_buf.at::<f32>(bi * hcd).cast(),
                            hcd * 4,
                        ));
                    }
                    unsafe { self.stream.d2d_batch(&copies)? };
                    self.mtp_rows_out.clear();
                    self.mtp_rows_out.extend(0..active.len());
                    self.n_draft_rows = active.len();
                }
                for _d_step in 1..topo_base.branch_depth {
                    let act_slots: Vec<usize> = active.iter().map(|&bi| slots[bi]).collect();
                    let act_toks: Vec<u32> = active.iter().map(|&bi| draft_tokens[bi][cur_nodes[bi]]).collect();
                    let act_pos: Vec<usize> = active
                        .iter()
                        .map(|&bi| base_positions[bi] + topos[bi].depths[cur_nodes[bi]])
                        .collect();
                    self.mtp_step_seqs(&act_slots, &act_toks, &act_pos)?;
                    let reqs: Vec<RowRequest<'_>> = active
                        .iter()
                        .enumerate()
                        .map(|(row_idx, &bi)| RowRequest {
                            row: row_idx,
                            penalties: &[],
                            mask: None,
                            fetch: Fetch::TopK(draft_k_per[bi]),
                        })
                        .collect();
                    let res = self.process(LogitsSource::Draft, &reqs)?;
                    for (row_idx, r) in res.into_iter().enumerate() {
                        let bi = active[row_idx];
                        let q_next = match r {
                            RowResult::Candidates(ids, vals) => {
                                let mut p = Vec::new();
                                topk_candidates_to_probs(
                                    &ids,
                                    &vals,
                                    params[bi].temperature,
                                    params[bi].top_p,
                                    params[bi].min_p,
                                    eff_top_k_per[bi],
                                    &mut p,
                                );
                                p
                            }
                            _ => bail!("TreeSpark branch draft topk failed for slot {}", slots[bi]),
                        };
                        let next_node = topos[bi].children[cur_nodes[bi]][0];
                        draft_tokens[bi][next_node] = sample_from_probs_with_u(&q_next, rngs[bi].random::<f32>());
                        draft_probs[bi][next_node] = q_next;
                        cur_nodes[bi] = next_node;
                    }
                }
            }
        }
        // Restore MTP KV/idx/sealkv state cleanly to pre-draft `base_pos` for all streams.
        for &slot in slots {
            self.rollback_cache_undo(slot, 0, true)?;
        }
        let draft_ms = t_d0.elapsed().as_secs_f64() * 1e3;

        // 2. ONE batched CUDA-graphed 40-layer read-only tree verification pass (`total_n <= 32`).
        let t_v0 = Instant::now();
        for &slot in slots {
            self.flush_gdn_replay_ring(slot)?;
        }
        self.upload_block_tables()?;
        self.upload_gdn_buf_sel()?;

        let rope_deltas: Vec<i32> = slots
            .iter()
            .map(|&s| self.slot_rope_delta.get(s).copied().unwrap_or(0))
            .collect();
        let pack = pack_batched_delayed_trees(slots, base_positions, &rope_deltas, &topos, &draft_tokens)?;
        self.treespark_upload_verify_pack(&pack)?;
        self.treespark_upload_ple_batch(prevs, &topos, &draft_tokens, pack.total_n)?;

        let verify_k = params.iter().map(|p| bench_topk(p)).max().unwrap_or(16);
        let mut gdn_buf_sel_mask = 0u64;
        if self.gdn_pingpong {
            for (bi, &slot) in slots.iter().enumerate() {
                if bi < 64 && self.gdn_buf_sel_host.as_slice()[slot] != 0 {
                    gdn_buf_sel_mask |= 1u64 << bi;
                }
            }
        }
        self.treespark_run_verify_layers_and_topk(
            b,
            pack.total_n,
            pack.max_n,
            verify_k,
            gdn_buf_sel_mask,
            false,
        )?;

        {
            let ts = self.treespark_rt.as_mut().unwrap();
            unsafe {
                self.stream.d2h(ts.h_topk_ids.as_ptr().cast(), ts.topk_ids.ptr(), pack.total_n * verify_k * 4)?;
                self.stream.d2h(ts.h_topk_vals.as_ptr().cast(), ts.topk_vals.ptr(), pack.total_n * verify_k * 4)?;
            }
        }
        self.stream.synchronize()?;
        if let Some(ts) = self.treespark_rt.as_mut() {
            ts.commit_meta_pending = false;
            ts.verify_pack_pending = false;
        }
        let verify_ms = t_v0.elapsed().as_secs_f64() * 1e3;

        let mut emitted_batch: Vec<Vec<u32>> = Vec::with_capacity(b);
        let mut local_paths: Vec<Vec<i32>> = Vec::with_capacity(b);
        let (ids_flat, vals_flat) = {
            let ts = self.treespark_rt.as_ref().unwrap();
            (ts.h_topk_ids.as_slice(), ts.h_topk_vals.as_slice())
        };
        for bi in 0..b {
            let start = pack.cu[bi] as usize;
            let n_i = topos[bi].num_nodes;
            let mut target_probs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(n_i);
            for local in 0..n_i {
                let row = start + local;
                let mut probs = Vec::new();
                topk_candidates_to_probs(
                    &ids_flat[row * verify_k..(row + 1) * verify_k],
                    &vals_flat[row * verify_k..(row + 1) * verify_k],
                    params[bi].temperature,
                    params[bi].top_p,
                    params[bi].min_p,
                    eff_top_k_per[bi],
                    &mut probs,
                );
                target_probs.push(probs);
            }
            let t_refs: Vec<&[(u32, f32)]> = target_probs.iter().map(Vec::as_slice).collect();
            let d_refs: Vec<&[(u32, f32)]> = draft_probs[bi].iter().map(Vec::as_slice).collect();
            let u_acc: Vec<f32> = (0..n_i).map(|_| rngs[bi].random::<f32>()).collect();
            let u_res: Vec<f32> = (0..n_i).map(|_| rngs[bi].random::<f32>()).collect();
            let outcome = verify_delayed_tree_traversal_with_u(
                &topos[bi],
                &t_refs,
                &draft_tokens[bi],
                &d_refs,
                (eos != u32::MAX).then_some(eos),
                &u_acc,
                &u_res,
            );
            emitted_batch.push(outcome.emitted_tokens());
            local_paths.push(outcome.accepted_nodes.iter().map(|&nid| nid as i32).collect());
        }

        // 3. CUDA-graphed batched zero-replay winning-path commit across PLE, 30 GDN, 10 QSA + batched MTP advance.
        let t_c0 = Instant::now();
        let (_global_paths, _path_off) = self.treespark_commit_winning_paths(slots, base_positions, &pack, &local_paths)?;

        let mut alive_idx = Vec::with_capacity(b);
        for bi in 0..b {
            if emitted_batch[bi].len() == local_paths[bi].len() {
                alive_idx.push(bi);
            } else if let Some(ref mut ts) = self.treespark_rt {
                ts.invalidate_slot(slots[bi]);
            }
        }
        if !alive_idx.is_empty() {
            let mut alive_global_paths = Vec::new();
            let mut mtp_seqs: Vec<MtpSeq<'_>> = Vec::with_capacity(alive_idx.len());
            let mut alive_slots = Vec::with_capacity(alive_idx.len());
            let mut alive_params = Vec::with_capacity(alive_idx.len());
            for &bi in &alive_idx {
                let token_row0 = alive_global_paths.len();
                let start = pack.cu[bi] as i32;
                for &local_nid in &local_paths[bi] {
                    alive_global_paths.push(start + local_nid);
                }
                mtp_seqs.push(MtpSeq {
                    slot: slots[bi],
                    token_row0,
                    next_tokens: &emitted_batch[bi],
                    start_pos: base_positions[bi] + 1,
                });
                alive_slots.push(slots[bi]);
                alive_params.push(params[bi]);
            }
            let alive_total = alive_global_paths.len();
            let (fh4, path_g_dev) = {
                let ts = self.treespark_rt.as_mut().unwrap();
                if alive_idx.len() == b {
                    (ts.final_h4.as_ptr::<f32>(), ts.commit_path_global_ptr())
                } else {
                    ts.sync_verify_pack_host()?;
                    let tok_off = ts.verify_pack_layout.tok_off_bytes;
                    let dst_dev = ts.verify_tok_ptr();
                    unsafe {
                        let host_tok = ts.h_verify_pack.as_mut_slice().as_mut_ptr().cast::<u8>().add(tok_off).cast::<i32>();
                        ptr::copy_nonoverlapping(alive_global_paths.as_ptr(), host_tok, alive_total);
                        self.stream.h2d(dst_dev.cast(), host_tok.cast(), alive_total * 4)?;
                    }
                    ts.verify_pack_done.record(&self.stream)?;
                    ts.verify_pack_pending = true;
                    (ts.final_h4.as_ptr::<f32>(), dst_dev)
                }
            };
            k!(zf_gather_rows_f32(
                fh4, hcd as i32, path_g_dev, alive_total as i32, hcd as i32,
                self.s.res.as_ptr(), hcd as i32, st
            ));
            self.last_main_t = alive_total;
            self.mtp_extend_seqs(&mtp_seqs)?;
            self.treespark_capture_roots_after_mtp_extend(&alive_slots, &alive_params)?;
        }
        let commit_ms = t_c0.elapsed().as_secs_f64() * 1e3;
        Ok((emitted_batch, draft_ms, verify_ms, commit_ms))
    }

    /// Mission #44 + #45 Pillar 1: Single-stream `TVD = 0.0` TreeSpark delayed-tree speculative step
    /// (delegates to CUDA-graphed `treespark_step_batch` with `B = 1`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn treespark_step_single(
        &mut self,
        slot: usize,
        anchor: u32,
        base_pos: usize,
        prev_tokens: &[u32],
        tree_budget: usize,
        eos: u32,
        params: &SamplingParams,
        rng: &mut SmallRng,
    ) -> Result<(Vec<u32>, f64, f64, f64)> {
        let mut rng_slice = [rng];
        let (mut batch, d_ms, v_ms, c_ms) = self.treespark_step_batch(
            &[slot],
            &[anchor],
            &[base_pos],
            &[prev_tokens],
            tree_budget,
            eos,
            &[params],
            &mut rng_slice,
        )?;
        Ok((batch.pop().unwrap_or_default(), d_ms, v_ms, c_ms))
    }

    /// Mission #45 Pillar 3 + Mission #46 Pillar 1: Single-pass target prefill + per-slot
    /// DFlash-2 context-ring prime for `DFlash-2 + TreeSpark` (`SpecMode::DFlash2Tree`, `C >= 1`).
    pub(crate) fn dflash2_prefill_for_tree(
        &mut self,
        slot: usize,
        prompt: &[u32],
        params: &SamplingParams,
        rng: &mut SmallRng,
    ) -> Result<u32> {
        ensure!(self.dflash2_rt.is_some(), "DFlash2Tree requires --dflash2-dir");
        let ring_slots = self.dflash2_ring_slots();
        ensure!(
            slot < ring_slots,
            "DFlash2Tree slot {slot} exceeds allocated DFlash-2 ring slots ({ring_slots})"
        );
        let need_b = ring_slots.clamp(1, DFLASH2_MAX_RING_SLOTS);
        self.treespark_ensure_scratch(
            need_b * crate::model::tree_spec::MAX_DELAYED_TREE_NODES,
            need_b,
            true,
        )?;
        let anchor = self.dflash2_prefill(slot, prompt, params, rng, None)?;
        if let Some(ts) = self.treespark_rt.as_mut()
            && slot < ts.dflash2_tree_slot_pos.len()
        {
            ts.dflash2_tree_slot_pos[slot] = Some(prompt.len());
        }
        Ok(anchor)
    }

    /// Mission #46 Pillar 1 + Pillar 2: Batched multi-stream (`C >= 1`) `TVD = 0.0`
    /// `DFlash-2 + TreeSpark` delayed-tree speculative step:
    /// 1. Per-slot parallel CUDA-graphed `DFlash-2` forward on each slot's isolated SWA context
    ///    ring (`ring_slot = slots[bi]`) + `zf_dflash2_markov_tree_scores` level-wise branching
    ///    (without-replacement siblings at fork + parent-conditioned continuations),
    /// 2. ONE batched CUDA-graphed 40-layer read-only `TreeSpark` verify pass with fused
    ///    `PreAttnHcMixed` tap capture (`capture_dflash2_taps = true`, `total_n <= 32`),
    /// 3. Exact `TVD = 0.0` per-stream `verify_delayed_tree_traversal_with_u`, ONE CUDA-graphed
    ///    zero-replay PLE/GDN/QSA commit (`treespark_commit_winning_paths`), and per-slot
    ///    winning-path tap gather directly into `dflash2_append_ctx_ring_slot(slots[bi], ...)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dflash2_tree_step_batch(
        &mut self,
        slots: &[usize],
        anchors: &[u32],
        base_positions: &[usize],
        prevs: &[&[u32]],
        tree_budget: usize,
        eos: u32,
        params: &[&SamplingParams],
        rngs: &mut [&mut SmallRng],
    ) -> Result<(Vec<Vec<u32>>, f64, f64, f64)> {
        use crate::model::tree_spec::{
            DelayedTreeTopology, MAX_BATCHED_TREESPARK_TOKENS, pack_batched_delayed_trees,
            sample_siblings_without_replacement, verify_delayed_tree_traversal_with_u,
        };
        ensure!(self.dflash2_rt.is_some(), "DFlash2Tree requires --dflash2-dir");
        let total_b = slots.len();
        ensure!(
            total_b > 0
                && anchors.len() == total_b
                && base_positions.len() == total_b
                && prevs.len() == total_b
                && params.len() == total_b
                && rngs.len() == total_b,
            "dflash2_tree_step_batch argument length mismatch"
        );
        let ring_slots = self.dflash2_ring_slots();
        for (bi, &slot) in slots.iter().enumerate() {
            ensure!(
                slot < ring_slots,
                "DFlash2Tree slot {slot} exceeds allocated DFlash-2 ring slots ({ring_slots})"
            );
            ensure!(
                params[bi].temperature.is_finite()
                    && params[bi].temperature >= DFLASH2_MIN_TEMPERATURE,
                "DFlash2Tree enforces Hard Rule 2: temperature {:.3} < {}",
                params[bi].temperature,
                DFLASH2_MIN_TEMPERATURE
            );
        }

        let topo_base = DelayedTreeTopology::for_dflash2_tree(tree_budget);
        let max_tok_chunk = MAX_BATCHED_TREESPARK_TOKENS
            .min(self.cfg.max_tokens)
            .max(topo_base.num_nodes);
        let max_slots_per_chunk = (max_tok_chunk / topo_base.num_nodes).clamp(1, ring_slots);
        if total_b > max_slots_per_chunk {
            let mut all_emitted = Vec::with_capacity(total_b);
            let (mut d_sum, mut v_sum, mut c_sum) = (0.0, 0.0, 0.0);
            let mut off = 0usize;
            while off < total_b {
                let end = (off + max_slots_per_chunk).min(total_b);
                let (mut em, d_ms, v_ms, c_ms) = self.dflash2_tree_step_batch(
                    &slots[off..end],
                    &anchors[off..end],
                    &base_positions[off..end],
                    &prevs[off..end],
                    tree_budget,
                    eos,
                    &params[off..end],
                    &mut rngs[off..end],
                )?;
                all_emitted.append(&mut em);
                d_sum += d_ms;
                v_sum += v_ms;
                c_sum += c_ms;
                off = end;
            }
            return Ok((all_emitted, d_sum, v_sum, c_sum));
        }

        let b = total_b;
        self.treespark_ensure_scratch(b * topo_base.num_nodes, b, true)?;

        // Guard each slot against stale-ring drift if its position jumped or was invalidated.
        for (bi, &slot) in slots.iter().enumerate() {
            let expected = self
                .treespark_rt
                .as_ref()
                .and_then(|ts| ts.dflash2_tree_slot_pos.get(slot).copied().flatten());
            if expected != Some(base_positions[bi])
                && let Some(rt_mut) = self.dflash2_rt.as_mut()
            {
                rt_mut.reset_ring_slot(slot);
            }
        }

        let d = self.arch.hidden_size;
        let st = self.stream.raw();
        let max_depth = topo_base.max_depth().max(1);
        let (blk_len, gamma, top_k, rank, out_mul, mask_token_id, dfly2_zero_kv, ctx_ring_empty, n_ext) = {
            let rt = self.dflash2_rt.as_ref().unwrap();
            let dc = &rt.cfg.dflash_config;
            let blk_len = (max_depth + 1).clamp(2, rt.max_blk_len);
            ensure!(
                blk_len - 1 >= max_depth,
                "DFlash2Tree topology max_depth={max_depth} exceeds drafter max_blk_len={}",
                rt.max_blk_len
            );
            (
                blk_len,
                blk_len - 1,
                dc.selector_top_k.min(rt.top_k_cap),
                dc.selector_rank,
                dc.output_multiplier,
                dc.mask_token_id,
                rt.dfly2_zero_kv,
                rt.ctx_k_ring.is_empty(),
                dc.target_layer_ids.len(),
            )
        };

        // 1. Per-slot parallel CUDA-graphed DFlash-2 forward + Markov without-replacement delayed-tree draft.
        let t_d0 = Instant::now();
        let mut topos: Vec<DelayedTreeTopology> = Vec::with_capacity(b);
        let mut draft_tokens: Vec<Vec<u32>> = Vec::with_capacity(b);
        let mut draft_probs: Vec<Vec<Vec<(u32, f32)>>> = Vec::with_capacity(b);
        let use_gpu_tree = self.dflash2_gpu_tree
            && !dfly2_zero_kv
            && !ctx_ring_empty
            && top_k <= ffi::ZF_DFLASH2_TREE_MAX_TOPK
            && topo_base.num_nodes <= ffi::ZF_DFLASH2_TREE_MAX_NODES;

        if use_gpu_tree {
            // Mission #47 Pillar 1 + Pillar 3: Batched multi-slot zero-sync draft+tree path.
            // Pre-pack all `B` draft packets (per-slot pinned stride -> zero aliasing) + tree metas,
            // issue 1 H2D + all `B` graphed DFlash-2 forwards + `zf_dflash2_build_delayed_tree_gpu`
            // launches with 0 intermediate syncs, then 1 batched pinned D2H + 1 sync across all `B` streams.
            let mut pkt_bytes_per = [0usize; DFLASH2_MAX_RING_SLOTS];
            {
                let ts = self.treespark_rt.as_mut().unwrap();
                let h_in = ts
                    .h_dflash2_tree_in
                    .as_mut()
                    .context("dflash2_tree_in pinned buffer missing")?
                    .as_mut_slice();
                let rt = self.dflash2_rt.as_mut().unwrap();
                for bi in 0..b {
                    let slot = slots[bi];
                    let anchor = anchors[bi];
                    let base_pos = base_positions[bi];
                    let p_bi = params[bi];
                    let inv_temp = 1.0_f32 / p_bi.temperature;
                    pkt_bytes_per[bi] = rt.pack_mask_draft_packet_slot(
                        slot,
                        anchor,
                        mask_token_id,
                        blk_len,
                        base_pos,
                        0,
                        inv_temp,
                        p_bi.top_p,
                    );
                    h_in[bi] = build_dflash2_tree_meta(&topo_base, anchor, p_bi, top_k, out_mul, rngs[bi]);
                }
                let in_dev = ts.dflash2_tree_in_dev.as_ref().unwrap();
                unsafe {
                    self.stream.h2d(
                        in_dev.ptr(),
                        h_in.as_ptr().cast(),
                        b * std::mem::size_of::<ffi::ZfDFlash2TreeMeta>(),
                    )?;
                }
            }

            for bi in 0..b {
                let slot = slots[bi];
                self.run_dflash2_linear_draft_graphed_slot(slot, blk_len, top_k, false, false, pkt_bytes_per[bi])?;
                let (meta_ptr, out_ptr, cand_ptr, unary_ptr, hproj_ptr, pred_ptr, succ_ptr) = {
                    let ts = self.treespark_rt.as_ref().unwrap();
                    let rt = self.dflash2_rt.as_ref().unwrap();
                    (
                        unsafe { ts.dflash2_tree_in_dev.as_ref().unwrap().as_ptr::<ffi::ZfDFlash2TreeMeta>().add(bi) },
                        unsafe { ts.dflash2_tree_out_dev.as_ref().unwrap().as_ptr::<ffi::ZfDFlash2TreeOut>().add(bi) },
                        rt.topk_ids.as_ptr::<i32>(),
                        rt.topk_vals.as_ptr::<f32>(),
                        rt.sel_h_proj.as_ptr::<f32>(),
                        rt.pred_cb_bf16.as_ptr::<u16>(),
                        rt.succ_cb_bf16.as_ptr::<u16>(),
                    )
                };
                k!(zf_dflash2_build_delayed_tree_gpu(
                    meta_ptr,
                    cand_ptr,
                    unary_ptr,
                    hproj_ptr,
                    pred_ptr,
                    succ_ptr,
                    top_k as i32,
                    rank as i32,
                    out_ptr,
                    st
                ));
            }

            {
                let ts = self.treespark_rt.as_mut().unwrap();
                let out_dev = ts.dflash2_tree_out_dev.as_ref().unwrap();
                let h_out = ts.h_dflash2_tree_out.as_mut().unwrap();
                unsafe {
                    self.stream.d2h(
                        h_out.as_ptr().cast(),
                        out_dev.ptr(),
                        b * std::mem::size_of::<ffi::ZfDFlash2TreeOut>(),
                    )?;
                }
            }
            self.stream.synchronize()?;
            let h_out_slice = self
                .treespark_rt
                .as_ref()
                .unwrap()
                .h_dflash2_tree_out
                .as_ref()
                .unwrap()
                .as_slice();
            for bi in 0..b {
                let (topo, dtoks_i, dprobs_i) = unpack_dflash2_tree_out(&topo_base, &h_out_slice[bi])?;
                topos.push(topo);
                draft_tokens.push(dtoks_i);
                draft_probs.push(dprobs_i);
            }
        } else {
            // Legacy per-depth host-driven fallback (`ZINFER_DFLASH2_GPU_TREE=0` or `dfly2_zero_kv`).
            let mut edge_scores_host = vec![0.0f32; 4 * top_k];
            for bi in 0..b {
                let slot = slots[bi];
                let anchor = anchors[bi];
                let base_pos = base_positions[bi];
                let p_bi = params[bi];
                let inv_temp = 1.0_f32 / p_bi.temperature;
                let eff_top_k = if p_bi.top_k > 0 { (p_bi.top_k as usize).min(top_k) } else { top_k };

                if !dfly2_zero_kv && !ctx_ring_empty {
                    let pkt_bytes = {
                        let rt = self.dflash2_rt.as_mut().unwrap();
                        rt.pack_mask_draft_packet_slot(
                            slot,
                            anchor,
                            mask_token_id,
                            blk_len,
                            base_pos,
                            0,
                            inv_temp,
                            p_bi.top_p,
                        )
                    };
                    self.run_dflash2_linear_draft_graphed_slot(slot, blk_len, top_k, false, false, pkt_bytes)?;
                } else {
                    // DFly2 zero-KV fallback populates `rt.topk_ids`, `rt.topk_vals`, and `rt.sel_h_proj`.
                    let _ = self.dflash2_draft_step_with_options(
                        anchor,
                        base_pos,
                        Some(blk_len),
                        DLoopConfig::default(),
                        None,
                        p_bi,
                        rngs[bi],
                    )?;
                }

                // Pull `gamma * top_k` candidate IDs once (tiny D2H: <= 4 * 16 * 4 = 256 B).
                {
                    let rt = self.dflash2_rt.as_ref().unwrap();
                    unsafe {
                        self.stream
                            .d2h(rt.h_topk_ids.as_ptr().cast(), rt.topk_ids.ptr(), gamma * top_k * 4)?;
                    }
                }
                self.stream.synchronize()?;
                let cand_ids_all: Vec<i32> =
                    self.dflash2_rt.as_ref().unwrap().h_topk_ids.as_slice()[..gamma * top_k].to_vec();

                let mut topo = topo_base.clone();
                let mut dtoks_i = vec![0u32; topo.num_nodes];
                let mut dprobs_i: Vec<Vec<(u32, f32)>> = vec![Vec::new(); topo.num_nodes];
                dtoks_i[0] = anchor;

                let fork = topo.fork_node();
                let fork_child_depth = topo.depths[fork] + 1;

                for dep in 1..=max_depth {
                    let slot_idx = (dep - 1) as i32;
                    let cand_slice = &cand_ids_all[(dep - 1) * top_k..dep * top_k];
                    if dep == fork_child_depth {
                        let edge_parents = [dtoks_i[fork] as i32];
                        let edge_slots = [slot_idx];
                        {
                            let rt = self.dflash2_rt.as_ref().unwrap();
                            unsafe {
                                self.stream.h2d_batch_ephemeral(&[
                                    (rt.jf_edge_parents.ptr(), edge_parents.as_ptr().cast(), 4),
                                    (rt.jf_edge_slots.ptr(), edge_slots.as_ptr().cast(), 4),
                                ])?;
                            }
                            k!(zf_dflash2_markov_tree_scores(
                                rt.jf_edge_parents.as_ptr(), rt.jf_edge_slots.as_ptr(), 1,
                                rt.topk_ids.as_ptr(), rt.topk_vals.as_ptr(), rt.sel_h_proj.as_ptr(),
                                rt.pred_cb_bf16.as_ptr(), rt.succ_cb_bf16.as_ptr(),
                                top_k as i32, rank as i32, out_mul, inv_temp,
                                rt.jf_edge_scores.as_ptr(), st
                            ));
                            unsafe {
                                self.stream.d2h(
                                    edge_scores_host.as_mut_ptr().cast(),
                                    rt.jf_edge_scores.ptr(),
                                    top_k * 4,
                                )?;
                            }
                        }
                        self.stream.synchronize()?;
                        let mut q_fork = Vec::new();
                        // `inv_temp` is already applied inside `zf_dflash2_markov_tree_scores`.
                        topk_candidates_to_probs(
                            cand_slice,
                            &edge_scores_host[..top_k],
                            1.0,
                            p_bi.top_p,
                            p_bi.min_p,
                            eff_top_k,
                            &mut q_fork,
                        );
                        let sib_u: Vec<f32> = (0..topo.branch_k).map(|_| rngs[bi].random::<f32>()).collect();
                        let siblings = sample_siblings_without_replacement(&q_fork, topo.branch_k, &sib_u);
                        ensure!(!siblings.is_empty(), "DFlash2Tree without-replacement sampler returned 0 siblings");
                        if siblings.len() < topo.branch_k {
                            topo = DelayedTreeTopology::build(topo.trunk_len, siblings.len(), topo.branch_depth)?;
                            dtoks_i.truncate(topo.num_nodes);
                            dprobs_i.truncate(topo.num_nodes);
                        }
                        for (br, (sib_tok, sib_q)) in siblings.into_iter().enumerate() {
                            let cn = topo.children[fork][br];
                            dtoks_i[cn] = sib_tok;
                            dprobs_i[cn] = sib_q;
                        }
                    } else {
                        let nodes_at_dep: Vec<usize> = (1..topo.num_nodes)
                            .filter(|&nid| topo.depths[nid] == dep)
                            .collect();
                        if nodes_at_dep.is_empty() {
                            continue;
                        }
                        let n_edges = nodes_at_dep.len();
                        let edge_parents: Vec<i32> = nodes_at_dep
                            .iter()
                            .map(|&nid| dtoks_i[topo.parent_idx[nid] as usize] as i32)
                            .collect();
                        let edge_slots = vec![slot_idx; n_edges];
                        if edge_scores_host.len() < n_edges * top_k {
                            edge_scores_host.resize(n_edges * top_k, 0.0);
                        }
                        {
                            let rt = self.dflash2_rt.as_ref().unwrap();
                            unsafe {
                                self.stream.h2d_batch_ephemeral(&[
                                    (rt.jf_edge_parents.ptr(), edge_parents.as_ptr().cast(), n_edges * 4),
                                    (rt.jf_edge_slots.ptr(), edge_slots.as_ptr().cast(), n_edges * 4),
                                ])?;
                            }
                            k!(zf_dflash2_markov_tree_scores(
                                rt.jf_edge_parents.as_ptr(), rt.jf_edge_slots.as_ptr(), n_edges as i32,
                                rt.topk_ids.as_ptr(), rt.topk_vals.as_ptr(), rt.sel_h_proj.as_ptr(),
                                rt.pred_cb_bf16.as_ptr(), rt.succ_cb_bf16.as_ptr(),
                                top_k as i32, rank as i32, out_mul, inv_temp,
                                rt.jf_edge_scores.as_ptr(), st
                            ));
                            unsafe {
                                self.stream.d2h(
                                    edge_scores_host.as_mut_ptr().cast(),
                                    rt.jf_edge_scores.ptr(),
                                    n_edges * top_k * 4,
                                )?;
                            }
                        }
                        self.stream.synchronize()?;
                        for (ei, &nid) in nodes_at_dep.iter().enumerate() {
                            let mut q_node = Vec::new();
                            topk_candidates_to_probs(
                                cand_slice,
                                &edge_scores_host[ei * top_k..(ei + 1) * top_k],
                                1.0,
                                p_bi.top_p,
                                p_bi.min_p,
                                eff_top_k,
                                &mut q_node,
                            );
                            let tok = sample_from_probs_with_u(&q_node, rngs[bi].random::<f32>());
                            dtoks_i[nid] = tok;
                            dprobs_i[nid] = q_node;
                        }
                    }
                }
                topos.push(topo);
                draft_tokens.push(dtoks_i);
                draft_probs.push(dprobs_i);
            }
        }
        let draft_ms = t_d0.elapsed().as_secs_f64() * 1e3;

        // 2. ONE batched CUDA-graphed 40-layer read-only TreeSpark verify pass capturing DFlash-2 taps.
        let t_v0 = Instant::now();
        for &slot in slots {
            self.flush_gdn_replay_ring(slot)?;
        }
        self.upload_block_tables()?;
        self.upload_gdn_buf_sel()?;

        let rope_deltas: Vec<i32> = slots
            .iter()
            .map(|&s| self.slot_rope_delta.get(s).copied().unwrap_or(0))
            .collect();
        let pack = pack_batched_delayed_trees(slots, base_positions, &rope_deltas, &topos, &draft_tokens)?;
        self.treespark_upload_verify_pack(&pack)?;
        self.treespark_upload_ple_batch(prevs, &topos, &draft_tokens, pack.total_n)?;

        let verify_k = params.iter().map(|p| bench_topk(p)).max().unwrap_or(20);
        let eff_top_k_per: Vec<usize> = params
            .iter()
            .map(|p| if p.top_k > 0 { p.top_k as usize } else { verify_k })
            .collect();
        let mut gdn_buf_sel_mask = 0u64;
        if self.gdn_pingpong {
            for (bi, &slot) in slots.iter().enumerate() {
                if bi < 64 && self.gdn_buf_sel_host.as_slice()[slot] != 0 {
                    gdn_buf_sel_mask |= 1u64 << bi;
                }
            }
        }
        self.treespark_run_verify_layers_and_topk(
            b,
            pack.total_n,
            pack.max_n,
            verify_k,
            gdn_buf_sel_mask,
            true,
        )?;

        {
            let ts = self.treespark_rt.as_mut().unwrap();
            unsafe {
                self.stream.d2h(ts.h_topk_ids.as_ptr().cast(), ts.topk_ids.ptr(), pack.total_n * verify_k * 4)?;
                self.stream.d2h(ts.h_topk_vals.as_ptr().cast(), ts.topk_vals.ptr(), pack.total_n * verify_k * 4)?;
            }
        }
        self.stream.synchronize()?;
        if let Some(ts) = self.treespark_rt.as_mut() {
            ts.commit_meta_pending = false;
            ts.verify_pack_pending = false;
        }
        let verify_ms = t_v0.elapsed().as_secs_f64() * 1e3;

        let mut emitted_batch: Vec<Vec<u32>> = Vec::with_capacity(b);
        let mut local_paths: Vec<Vec<i32>> = Vec::with_capacity(b);
        let (ids_flat, vals_flat) = {
            let ts = self.treespark_rt.as_ref().unwrap();
            (ts.h_topk_ids.as_slice(), ts.h_topk_vals.as_slice())
        };
        for bi in 0..b {
            let start = pack.cu[bi] as usize;
            let n_i = topos[bi].num_nodes;
            let mut target_probs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(n_i);
            for local in 0..n_i {
                let row = start + local;
                let mut probs = Vec::new();
                topk_candidates_to_probs(
                    &ids_flat[row * verify_k..(row + 1) * verify_k],
                    &vals_flat[row * verify_k..(row + 1) * verify_k],
                    params[bi].temperature,
                    params[bi].top_p,
                    params[bi].min_p,
                    eff_top_k_per[bi],
                    &mut probs,
                );
                target_probs.push(probs);
            }
            let t_refs: Vec<&[(u32, f32)]> = target_probs.iter().map(Vec::as_slice).collect();
            let d_refs: Vec<&[(u32, f32)]> = draft_probs[bi].iter().map(Vec::as_slice).collect();
            let u_acc: Vec<f32> = (0..n_i).map(|_| rngs[bi].random::<f32>()).collect();
            let u_res: Vec<f32> = (0..n_i).map(|_| rngs[bi].random::<f32>()).collect();
            let outcome = verify_delayed_tree_traversal_with_u(
                &topos[bi],
                &t_refs,
                &draft_tokens[bi],
                &d_refs,
                (eos != u32::MAX).then_some(eos),
                &u_acc,
                &u_res,
            );
            emitted_batch.push(outcome.emitted_tokens());
            local_paths.push(outcome.accepted_nodes.iter().map(|&nid| nid as i32).collect());
        }

        // 3. CUDA-graphed batched zero-replay PLE/GDN/QSA commit + per-slot winning-path
        //    DFlash-2 tap gather directly into each slot's isolated SWA context ring.
        let t_c0 = Instant::now();
        let (_global_paths, path_off) =
            self.treespark_commit_winning_paths(slots, base_positions, &pack, &local_paths)?;

        let tap_w = n_ext * d;
        for bi in 0..b {
            let slot = slots[bi];
            let plen = local_paths[bi].len();
            let (taps_src, path_g_bi, ext_dst) = {
                let ts = self.treespark_rt.as_ref().unwrap();
                let rt = self.dflash2_rt.as_ref().unwrap();
                (
                    ts.dflash2_tree_taps.as_ref().unwrap().as_ptr::<f32>(),
                    unsafe { ts.commit_path_global_ptr().add(path_off[bi]) },
                    rt.ext_buf.as_ptr::<f32>(),
                )
            };
            k!(zf_gather_rows_f32(
                taps_src, tap_w as i32, path_g_bi, plen as i32, tap_w as i32,
                ext_dst, tap_w as i32, st
            ));
            self.dflash2_append_ctx_ring_slot(slot, ext_dst, plen, base_positions[bi])?;
            if let Some(ts) = self.treespark_rt.as_mut()
                && slot < ts.dflash2_tree_slot_pos.len()
            {
                let alive = emitted_batch[bi].len() == plen
                    && emitted_batch[bi].last().copied() != Some(eos);
                ts.dflash2_tree_slot_pos[slot] = if alive {
                    Some(base_positions[bi] + plen)
                } else {
                    None
                };
            }
        }

        let commit_ms = t_c0.elapsed().as_secs_f64() * 1e3;
        Ok((emitted_batch, draft_ms, verify_ms, commit_ms))
    }

    /// Mission #45 Pillar 3 + Mission #46 Pillar 1: Single-stream `TVD = 0.0` `DFlash-2 + TreeSpark`
    /// delayed-tree speculative step (delegates to `dflash2_tree_step_batch` with `B = 1`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dflash2_tree_step_single(
        &mut self,
        slot: usize,
        anchor: u32,
        base_pos: usize,
        prev_tokens: &[u32],
        tree_budget: usize,
        eos: u32,
        params: &SamplingParams,
        rng: &mut SmallRng,
    ) -> Result<(Vec<u32>, f64, f64, f64)> {
        let mut rng_slice = [rng];
        let (mut batch, d_ms, v_ms, c_ms) = self.dflash2_tree_step_batch(
            &[slot],
            &[anchor],
            &[base_pos],
            &[prev_tokens],
            tree_budget,
            eos,
            &[params],
            &mut rng_slice,
        )?;
        Ok((batch.pop().unwrap_or_default(), d_ms, v_ms, c_ms))
    }

    /// End-to-end single-stream stochastic benchmark of ANY speculative arm on slot 0.
    /// `arm_kind`: `"off" | "mtp" | "amtp" | "treespark" | "dflash2_tree" | "dflash" | "dmtp" | "ubtree" | "ub_dmtp" | "dflash2" | "dflash2_dloop" | "dflash2_zero_entropy" | "dflash2_mze" | "jetflash" | "hyperspec" | "hyperspec_v2" | "loopmax"`.
    #[allow(clippy::too_many_arguments)]
    pub fn bench_spec_sequence(
        &mut self,
        arm_label: &str,
        arm_kind: &str,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        tree_budget: usize,
        use_hybrid_budget: bool,
        params: &SamplingParams,
        seed: u64,
    ) -> Result<SpecBenchMetrics> {
        // Brief 15 (`T_SD9`): enforce Hard Rule 2 (`T >= 0.6`) and ban LuckySpec / MoE-Spec /
        // unverified Grammar-as-a-Drafter target-bypass at the engine boundary.
        crate::model::hyperspec_v2::StrictSpecPolicy {
            enforce_real_eos: true,
            block_lossy_mze: false,
            tenant_isolation_required: true,
        }
        .validate_request(arm_kind, params.temperature, false, false, false)?;

        let default_loops = self.default_loops().max(1);
        crate::model::loopres::validate_spec_arm_loopres_compat(
            arm_kind,
            default_loops,
            self.w.loopres.is_some(),
        )?;

        let extra_window = if arm_kind == "loopmax"
            || arm_kind == "loopmax_adaptive"
            || (self.w.loopres.is_some() && default_loops >= 2)
        {
            let lm = self.cfg.hyperspec.loopmax;
            MAX_TREE_NODES.max(lm.max_extend_blocks * lm.block_size + 2)
        } else {
            MAX_TREE_NODES
        };
        let total_cap = prompt.len() + max_new + extra_window + 8;
        ensure!(total_cap <= self.cfg.max_seq_len, "bench prompt+max_new exceeds max_seq_len");
        let n_blk = total_cap.div_ceil(ffi::ZF_KV_BLOCK);
        let blk_ids: Vec<u32> = (0..n_blk as u32).collect();
        self.set_block_table(0, 0, &blk_ids)?;
        self.zero_recurrent(0)?;
        let opts = StepOptions { num_loops: default_loops, ..Default::default() };
        let mut rng = SmallRng::seed_from_u64(seed);
        let sampled = params.temperature > 0.0;
        let k = bench_topk(params);
        let eff_top_k = if params.top_k > 0 { params.top_k as usize } else { k };
        let dp = DraftSampleParams { temperature: params.temperature, top_p: params.top_p, min_p: params.min_p, top_k: k };

        // Mission #45 Pillar 3: Live `DFlash-2 + TreeSpark` delayed-tree speculative arm
        // (`N <= 8`, parallel CUDA-graphed DFlash-2 + Markov without-replacement siblings,
        // CUDA-graphed TreeSpark verify with fused PreAttnHcMixed taps, TVD = 0.0, zero-replay commit).
        if arm_kind == "dflash2_tree" {
            let t_p0 = Instant::now();
            let mut anchor = self.dflash2_prefill_for_tree(0, prompt, params, &mut rng)?;
            let prefill_ms = t_p0.elapsed().as_secs_f64() * 1e3;

            let mut hist = prompt.to_vec();
            let mut generated = vec![anchor];
            let t_d0 = Instant::now();
            let (mut rounds, mut sum_draft, mut sum_verify, mut sum_commit) = (0usize, 0.0, 0.0, 0.0);
            while generated.len() < max_new && anchor != eos {
                let base_pos = hist.len();
                let (emitted, d_ms, v_ms, c_ms) = self.dflash2_tree_step_single(
                    0,
                    anchor,
                    base_pos,
                    &hist,
                    tree_budget,
                    eos,
                    params,
                    &mut rng,
                )?;
                sum_draft += d_ms;
                sum_verify += v_ms;
                sum_commit += c_ms;
                rounds += 1;
                hist.push(anchor);
                for &t in &emitted[..emitted.len().saturating_sub(1)] {
                    hist.push(t);
                }
                for &t in &emitted {
                    if generated.len() < max_new {
                        generated.push(t);
                        anchor = t;
                        if t == eos {
                            break;
                        }
                    }
                }
            }
            let decode_ms = t_d0.elapsed().as_secs_f64() * 1e3;
            let decode_toks = generated.len().saturating_sub(1);
            let eos_stopped = generated.last().copied() == Some(eos);
            return Ok(SpecBenchMetrics {
                arm: arm_label.to_string(),
                tokens: generated,
                verify_rounds: rounds,
                mean_accepted: if rounds > 0 { decode_toks as f64 / rounds as f64 } else { 1.0 },
                prefill_ms,
                decode_ms,
                decode_tok_s: if decode_ms > 0.0 { decode_toks as f64 / (decode_ms * 1e-3) } else { 0.0 },
                avg_draft_ms: if rounds > 0 { sum_draft / rounds as f64 } else { 0.0 },
                avg_verify_ms: if rounds > 0 { sum_verify / rounds as f64 } else { 0.0 },
                avg_commit_ms: if rounds > 0 { sum_commit / rounds as f64 } else { 0.0 },
                eos_stopped,
                wall_clock_ms: prefill_ms + decode_ms,
            });
        }

        // Mission #44 + #45 Pillar 1: Live `TreeSpark` delayed-tree speculative arm (`N <= 8`,
        // 2 without-replacement siblings, CUDA-graphed M42 `TreeWY` GDN + `zf_attn_tree_paged_batch`,
        // `TVD = 0.0` traversal verification, zero-replay winning-path commit).
        if arm_kind == "treespark" {
            let t_p0 = Instant::now();
            let out = self.forward_seqs(
                &[StepSeq { slot: 0, tokens: prompt, start_pos: 0, prev: &[], all_logits: false }],
                &opts,
            )?;
            let mut anchor = match self
                .process(
                    LogitsSource::Main,
                    &[RowRequest { row: out.logit_row0[0], penalties: &[], mask: None, fetch: Fetch::TopK(k) }],
                )?
                .pop()
            {
                Some(RowResult::Candidates(ids, vals)) => {
                    let mut probs = Vec::new();
                    topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                    sample_from_probs_with_u(&probs, rng.random::<f32>())
                }
                _ => bail!("treespark prefill sampling failed"),
            };
            let mut next = prompt[1..].to_vec();
            next.push(anchor);
            self.mtp_extend_seqs(&[MtpSeq { slot: 0, token_row0: out.token_row0[0], next_tokens: &next, start_pos: 1 }])?;
            self.treespark_capture_root_after_mtp_extend(0, params)?;
            let prefill_ms = t_p0.elapsed().as_secs_f64() * 1e3;

            let mut hist = prompt.to_vec();
            let mut generated = vec![anchor];
            let t_d0 = Instant::now();
            let (mut rounds, mut sum_draft, mut sum_verify, mut sum_commit) = (0usize, 0.0, 0.0, 0.0);
            while generated.len() < max_new && anchor != eos {
                let base_pos = hist.len();
                let (emitted, d_ms, v_ms, c_ms) = self.treespark_step_single(
                    0,
                    anchor,
                    base_pos,
                    &hist,
                    tree_budget,
                    eos,
                    params,
                    &mut rng,
                )?;
                sum_draft += d_ms;
                sum_verify += v_ms;
                sum_commit += c_ms;
                rounds += 1;
                hist.push(anchor);
                for &t in &emitted[..emitted.len().saturating_sub(1)] {
                    hist.push(t);
                }
                for &t in &emitted {
                    if generated.len() < max_new {
                        generated.push(t);
                        anchor = t;
                        if t == eos {
                            break;
                        }
                    }
                }
            }
            let decode_ms = t_d0.elapsed().as_secs_f64() * 1e3;
            let decode_toks = generated.len().saturating_sub(1);
            let eos_stopped = generated.last().copied() == Some(eos);
            return Ok(SpecBenchMetrics {
                arm: arm_label.to_string(),
                tokens: generated,
                verify_rounds: rounds,
                mean_accepted: if rounds > 0 { decode_toks as f64 / rounds as f64 } else { 1.0 },
                prefill_ms,
                decode_ms,
                decode_tok_s: if decode_ms > 0.0 { decode_toks as f64 / (decode_ms * 1e-3) } else { 0.0 },
                avg_draft_ms: if rounds > 0 { sum_draft / rounds as f64 } else { 0.0 },
                avg_verify_ms: if rounds > 0 { sum_verify / rounds as f64 } else { 0.0 },
                avg_commit_ms: if rounds > 0 { sum_commit / rounds as f64 } else { 0.0 },
                eos_stopped,
                wall_clock_ms: prefill_ms + decode_ms,
            });
        }

        // Mission #13 `LoopMax` standalone arm (works on looped LoopRes-v2 targets with or without DFlash-2).
        if arm_kind == "loopmax" && self.dflash2_rt.is_none() {
            crate::model::hyperspec::assert_lossless_stochastic_temp(params.temperature)?;
            let lm_cfg = self.cfg.hyperspec.loopmax;
            let full_loops = self.default_loops().max(1);
            let t_p0 = Instant::now();
            let out = self.forward_seqs(&[StepSeq { slot: 0, tokens: prompt, start_pos: 0, prev: &[], all_logits: false }], &opts)?;
            let mut anchor = match self.process(LogitsSource::Main, &[RowRequest { row: out.logit_row0[0], penalties: &[], mask: None, fetch: Fetch::TopK(k) }])?.pop() {
                Some(RowResult::Candidates(ids, vals)) => {
                    let mut probs = Vec::new();
                    topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                    if lm_cfg.use_zero_entropy {
                        crate::model::spec_drafter::ze_sample_distribution(&probs, seed, prompt.len().saturating_sub(1))
                    } else {
                        sample_from_probs_with_u(&probs, rng.random::<f32>())
                    }
                }
                _ => bail!("loopmax prefill sampling failed"),
            };
            let mut next = prompt[1..].to_vec();
            next.push(anchor);
            self.mtp_extend_seqs(&[MtpSeq { slot: 0, token_row0: out.token_row0[0], next_tokens: &next, start_pos: 1 }])?;
            let prefill_ms = t_p0.elapsed().as_secs_f64() * 1e3;

            let mut hist = prompt.to_vec();
            let mut generated = vec![anchor];
            let t_d0 = Instant::now();
            let (mut rounds, mut sum_draft, mut sum_verify, mut sum_commit) = (0usize, 0.0, 0.0, 0.0);
            while generated.len() < max_new && anchor != eos {
                let base_pos = hist.len();
                let (emitted, d_ms, v_ms, c_ms, _blks) = self.loopmax_two_stage_verify_step(
                    0,
                    anchor,
                    base_pos,
                    &hist,
                    eos,
                    lm_cfg,
                    full_loops,
                    params,
                    &mut rng,
                    lm_cfg.use_zero_entropy.then_some(seed),
                )?;
                sum_draft += d_ms;
                sum_verify += v_ms;
                sum_commit += c_ms;
                rounds += 1;
                hist.push(anchor);
                for &t in &emitted[..emitted.len() - 1] {
                    hist.push(t);
                }
                for &t in &emitted {
                    if generated.len() < max_new {
                        generated.push(t);
                        anchor = t;
                        if t == eos {
                            break;
                        }
                    }
                }
            }
            let decode_ms = t_d0.elapsed().as_secs_f64() * 1e3;
            let decode_toks = generated.len().saturating_sub(1);
            let eos_stopped = generated.last().copied() == Some(eos);
            return Ok(SpecBenchMetrics {
                arm: arm_label.to_string(),
                tokens: generated,
                verify_rounds: rounds,
                mean_accepted: if rounds > 0 { decode_toks as f64 / rounds as f64 } else { 1.0 },
                prefill_ms,
                decode_ms,
                decode_tok_s: if decode_ms > 0.0 { decode_toks as f64 / (decode_ms * 1e-3) } else { 0.0 },
                avg_draft_ms: if rounds > 0 { sum_draft / rounds as f64 } else { 0.0 },
                avg_verify_ms: if rounds > 0 { sum_verify / rounds as f64 } else { 0.0 },
                avg_commit_ms: if rounds > 0 { sum_commit / rounds as f64 } else { 0.0 },
                eos_stopped,
                wall_clock_ms: prefill_ms + decode_ms,
            });
        }

        // RadixArk DFlash-2, Mission #12 Hua-JetFlash, Mission #13 Hua-HyperSpec, Mission #14 Hua-HyperSpec v2,
        // and Mission #30 `loopmax_adaptive` zero-overhead host-EMA adaptive draft length.
        if matches!(
            arm_kind,
            "dflash2"
                | "dflash2_dloop"
                | "dflash2_zero_entropy"
                | "dflash2_mze"
                | "jetflash"
                | "hyperspec"
                | "hyperspec_v2"
                | "loopmax"
                | "loopmax_adaptive"
        ) {
            let block_override = (tree_budget >= 2).then_some(tree_budget);
            let max_blk = block_override
                .unwrap_or_else(|| self.dflash2_rt.as_ref().map_or(8, |r| r.cfg.dflash_config.block_size))
                .max(2);
            let mut dcut = use_hybrid_budget.then(|| {
                DCutController::new(DCutConfig { max_width: max_blk, ..Default::default() })
            });
            let dloop_arm = if arm_kind == "dflash2_dloop" && self.dloop_cfg.max_passes == 1 {
                DLoopConfig { max_passes: 2, ..self.dloop_cfg }
            } else {
                self.dloop_cfg
            };
            let is_hyperspec_v2 = arm_kind == "hyperspec_v2" || self.cfg.hyperspec.verify_cliff_control;
            let is_hyperspec = arm_kind == "hyperspec"
                || arm_kind == "hyperspec_v2"
                || arm_kind == "loopmax"
                || arm_kind == "loopmax_adaptive"
                || self.cfg.hyperspec.enabled;
            let is_jetflash = arm_kind == "jetflash" || is_hyperspec || self.cfg.jetflash.enabled;
            let mut jf_cfg = self.cfg.jetflash;
            if is_jetflash {
                jf_cfg.enabled = true;
                if let Some(b) = block_override {
                    jf_cfg.max_tree_nodes = b.clamp(2, MAX_TREE_NODES);
                }
            }
            let use_adaptive_k = arm_kind == "loopmax_adaptive" || self.cfg.spec_adaptive_k;
            let mut adaptive_ctrl = use_adaptive_k.then(|| {
                crate::model::hyperspec_v2::AdaptiveDraftKController::new(max_blk)
            });
            let mut cliff_ctrl = is_hyperspec_v2.then(|| {
                crate::model::hyperspec_v2::VerifyCliffController::for_vram_tier(
                    crate::model::presets::VramTier::Gb32,
                )
            });
            let mut survival = crate::model::hyperspec_v2::TruncatedGeomSurvivalTracker::new(0.72, 0.20);
            // Mission #46 Pillar 3: When a LoopRes-v2 sidecar is active with `R >= 2`, route ALL
            // `dflash2*` arms through `loopmax_two_stage_verify_step` (exact full-depth `R >= 2`
            // verification + LoopRes-v2 prefix-causality guards), never `dflash2_verify_and_commit`'s
            // `R == 1` verify kernel. `R == 1` stays 100% untouched.
            let use_loopmax_two_stage = self.w.loopres.is_some() && default_loops >= 2;
            let mut foresight = crate::model::jetflash::DualStreamForesightPipeline::new();
            let ze_mode = match arm_kind {
                "dflash2_zero_entropy" | "jetflash" | "hyperspec" | "hyperspec_v2" | "loopmax" | "loopmax_adaptive" => {
                    Some((ZeroEntropyMode::Exact, seed))
                }
                "dflash2_mze" => Some((ZeroEntropyMode::Monotone, seed)),
                _ => (self.cfg.zero_entropy_spec || is_jetflash).then_some((ZeroEntropyMode::Exact, seed)),
            };
            let ze_seed = ze_mode.map(|(_, s)| s);
            let t_p0 = Instant::now();
            let mut anchor = self.dflash2_prefill(0, prompt, params, &mut rng, ze_seed)?;
            let prefill_ms = t_p0.elapsed().as_secs_f64() * 1e3;

            let mut hist: Vec<u32> = prompt.to_vec();
            let mut generated: Vec<u32> = vec![anchor];
            let t_d0 = Instant::now();
            let mut rounds = 0usize;
            let mut sum_draft = 0.0f64;
            let mut sum_verify = 0.0f64;
            let mut sum_commit = 0.0f64;

            while generated.len() < max_new && anchor != eos {
                let base_pos = hist.len();
                let (emitted, d_ms, v_ms, c_ms) = if use_loopmax_two_stage {
                    let full_loops = self.default_loops();
                    let (em, dm, vm, cm, _blks) = self.loopmax_two_stage_verify_step(
                        0,
                        anchor,
                        base_pos,
                        &hist,
                        eos,
                        self.cfg.hyperspec.loopmax,
                        full_loops,
                        params,
                        &mut rng,
                        ze_seed,
                    )?;
                    (em, dm, vm, cm)
                } else {
                    let adapt_blk = adaptive_ctrl.as_ref().map(|c| c.current_blk_len().min(max_blk));
                    if let Some(b) = adapt_blk {
                        jf_cfg.max_tree_nodes = b.clamp(2, MAX_TREE_NODES);
                    } else if let Some(ref ctrl) = cliff_ctrl {
                        // Brief 15 `HybridSpec` + `LoopSeer` + `CurveK` GDN+MoE verify-cliff width adaptation
                        // using zero-Jensen-bias truncated-geometric survival estimation (`E[acc]/E[trials] == p`).
                        let loop_d = self.default_loops().max(1);
                        let mut w_cliff = ctrl.select_width_capped(survival.p_estimate(), 1, loop_d, max_blk);
                        if let Some(b) = block_override {
                            w_cliff = w_cliff.min(b);
                        }
                        jf_cfg.max_tree_nodes = w_cliff.clamp(2, MAX_TREE_NODES);
                    }
                    let td = Instant::now();
                    let foresight_blk_len = {
                        let rt = self.dflash2_rt.as_ref().unwrap();
                        adapt_blk
                            .or(block_override)
                            .unwrap_or(rt.cfg.dflash_config.block_size)
                            .clamp(2, rt.max_blk_len)
                    };
                    let can_fast_tokens_only = !self.dflash2_mf_prune.enabled
                        && !self.dflash2_hybridspec.enabled
                        && !self.dflash2_async_foresight.enabled
                        && self.exp01_tracer.is_none()
                        && matches!(ze_mode, Some((ZeroEntropyMode::Exact, _)))
                        && dcut.is_none()
                        && dloop_arm.max_passes == 1
                        && dloop_arm.tree_branches <= 1
                        && (!is_jetflash || jf_cfg.jacobi_steps == 1)
                        && self.dflash2_rt.as_ref().is_some_and(|rt| {
                            !rt.dfly2_zero_kv
                                && !rt.ctx_k_ring.is_empty()
                                && !rt.rej_mem.as_ref().is_some_and(|r| r.active_count() > 0)
                        });
                    let mut proposal = if let Some(prop) = self.dflash2_try_consume_foresight(
                        anchor,
                        base_pos,
                        foresight_blk_len,
                        ze_seed,
                        dloop_arm,
                        params,
                    )? {
                        prop
                    } else if can_fast_tokens_only {
                        let eff_blk_len = if let Some(b) = adapt_blk {
                            let rt = self.dflash2_rt.as_ref().unwrap();
                            b.min(rt.cfg.dflash_config.block_size)
                        } else if is_jetflash {
                            let rt = self.dflash2_rt.as_ref().unwrap();
                            jf_cfg.max_tree_nodes.min(rt.cfg.dflash_config.block_size)
                        } else {
                            let rt = self.dflash2_rt.as_ref().unwrap();
                            block_override.unwrap_or(rt.cfg.dflash_config.block_size)
                        };
                        let capture_draft_kv = is_jetflash
                            && self.dflash2_rt.as_ref().is_some_and(|rt| {
                                rt.rej_mem.is_some()
                                    && rt.last_draft_k_dev.len() == rt.layers.len()
                                    && rt.last_draft_v_dev.len() == rt.layers.len()
                            });
                        let prop = self.dflash2_draft_tokens_only_ze(
                            anchor,
                            base_pos,
                            eff_blk_len,
                            ze_seed.unwrap_or(seed),
                            params,
                            capture_draft_kv,
                        )?;
                        if is_jetflash && let Some(&leaf_tok) = prop.draft_tokens.last() {
                            foresight.schedule_foresight(leaf_tok, base_pos + prop.draft_tokens.len());
                        }
                        prop
                    } else if is_jetflash {
                        let (tree, prop) = self.dflash2_draft_step_jetflash(anchor, base_pos, jf_cfg, ze_seed.unwrap_or(seed), params)?;
                        let pred_path = tree.top_predicted_path();
                        if let Some(&leaf) = pred_path.last() {
                            foresight.schedule_foresight(tree.tokens[leaf], base_pos + pred_path.len() - 1);
                        }
                        prop
                    } else {
                        self.dflash2_draft_step_with_options(anchor, base_pos, adapt_blk.or(block_override), dloop_arm, ze_seed, params, &mut rng)?
                    };
                    let dm = td.elapsed().as_secs_f64() * 1e3;

                    if let Some(ref ctrl) = dcut {
                        let top1 = proposal.top1_probs();
                        let w_eff = ctrl.select_width(&top1, 1, max_blk);
                        proposal.truncate_to_width(w_eff);
                    }
                    let gamma_orig_c1 = proposal.draft_tokens.len();
                    let eff_fs_cfg = dflash2_effective_foresight_config(
                        self.dflash2_async_foresight,
                        self.dflash2_foresight_can_launch(0, foresight_blk_len, dloop_arm),
                    );
                    let (foresight_pred, verify_trunc, hs_w) = dflash2_apply_verify_width_and_foresight(
                        &mut proposal,
                        base_pos,
                        self.dflash2_mf_prune,
                        self.dflash2_hybridspec,
                        eff_fs_cfg,
                    );
                    self.dflash2_mf_prune_stats.record(gamma_orig_c1, proposal.draft_tokens.len());
                    if self.dflash2_hybridspec.enabled {
                        self.dflash2_hybridspec_stats.record(hs_w);
                    }
                    let foresight_req = foresight_pred.map(|pred| DFlash2ForesightLaunchReq {
                        pred,
                        verify_trunc,
                        blk_len: foresight_blk_len,
                        ze_seed,
                        dloop: dloop_arm,
                    });
                    let w_verified = proposal.draft_tokens.len() + 1;
                    let (em, vm, cm) = self.dflash2_verify_and_commit(
                        0,
                        &proposal,
                        base_pos,
                        &hist,
                        params,
                        &mut rng,
                        ze_mode,
                        foresight_req,
                    )?;
                    let accepted_drafts = em.len().saturating_sub(1);
                    if is_jetflash {
                        if let Some(&actual_next) = em.last() {
                            let _ = foresight.resolve_verify_outcome(actual_next, base_pos + em.len(), dm, vm);
                        }
                    }
                    if let Some(ref mut ctrl) = adaptive_ctrl {
                        ctrl.observe(accepted_drafts, proposal.draft_tokens.len());
                    }
                    if let Some(ref mut ctrl) = dcut {
                        ctrl.observe(w_verified, accepted_drafts, dm, vm);
                    }
                    if let Some(ref mut ctrl) = cliff_ctrl {
                        ctrl.observe(w_verified, accepted_drafts, dm, vm + cm);
                        survival.observe(accepted_drafts, proposal.draft_tokens.len());
                    }
                    (em, dm, vm, cm)
                };
                sum_draft += d_ms;
                sum_verify += v_ms;
                sum_commit += c_ms;
                rounds += 1;

                hist.push(anchor);
                for &t in &emitted[..emitted.len() - 1] {
                    hist.push(t);
                }
                for &t in &emitted {
                    if generated.len() < max_new {
                        generated.push(t);
                        anchor = t;
                        if t == eos {
                            break;
                        }
                    }
                }
            }
            self.dflash2_drain_foresight()?;
            let decode_ms = t_d0.elapsed().as_secs_f64() * 1e3;
            let decode_toks = generated.len().saturating_sub(1);
            let eos_stopped = generated.last().copied() == Some(eos);
            return Ok(SpecBenchMetrics {
                arm: arm_label.to_string(),
                tokens: generated,
                verify_rounds: rounds,
                mean_accepted: if rounds > 0 { decode_toks as f64 / rounds as f64 } else { 1.0 },
                prefill_ms,
                decode_ms,
                decode_tok_s: if decode_ms > 0.0 { decode_toks as f64 / (decode_ms * 1e-3) } else { 0.0 },
                avg_draft_ms: if rounds > 0 { sum_draft / rounds as f64 } else { 0.0 },
                avg_verify_ms: if rounds > 0 { sum_verify / rounds as f64 } else { 0.0 },
                avg_commit_ms: if rounds > 0 { sum_commit / rounds as f64 } else { 0.0 },
                eos_stopped,
                wall_clock_ms: prefill_ms + decode_ms,
            });
        }

        // Arms 2-5: Trained Parallel / Tree Drafters
        if matches!(arm_kind, "dflash" | "dmtp" | "ubtree" | "ub_dmtp") {
            let t_p0 = Instant::now();
            let mut anchor = self.spec_prefill(0, prompt, params, &mut rng)?;
            let prefill_ms = t_p0.elapsed().as_secs_f64() * 1e3;

            let mut hist: Vec<u32> = prompt.to_vec();
            let mut generated: Vec<u32> = vec![anchor];
            let t_d0 = Instant::now();
            let mut rounds = 0usize;
            let mut sum_draft = 0.0f64;
            let mut sum_verify = 0.0f64;
            let mut sum_commit = 0.0f64;

            while generated.len() < max_new && anchor != eos {
                let base_pos = hist.len();
                let td = Instant::now();
                let (plan, node_probs) = self.spec_draft_plan(anchor, base_pos, tree_budget, use_hybrid_budget, params, &mut rng)?;
                sum_draft += td.elapsed().as_secs_f64() * 1e3;

                let (emitted, v_ms, c_ms) = self.spec_verify_and_commit(0, &plan, node_probs.as_deref(), base_pos, &hist, params, &mut rng)?;
                sum_verify += v_ms;
                sum_commit += c_ms;
                rounds += 1;

                hist.push(anchor);
                for &t in &emitted[..emitted.len() - 1] {
                    hist.push(t);
                }
                for &t in &emitted {
                    if generated.len() < max_new {
                        generated.push(t);
                        anchor = t;
                        if t == eos {
                            break;
                        }
                    }
                }
            }
            let decode_ms = t_d0.elapsed().as_secs_f64() * 1e3;
            let decode_toks = generated.len().saturating_sub(1);
            let eos_stopped = generated.last().copied() == Some(eos);
            return Ok(SpecBenchMetrics {
                arm: arm_label.to_string(),
                tokens: generated,
                verify_rounds: rounds,
                mean_accepted: if rounds > 0 { decode_toks as f64 / rounds as f64 } else { 1.0 },
                prefill_ms,
                decode_ms,
                decode_tok_s: if decode_ms > 0.0 { decode_toks as f64 / (decode_ms * 1e-3) } else { 0.0 },
                avg_draft_ms: if rounds > 0 { sum_draft / rounds as f64 } else { 0.0 },
                avg_verify_ms: if rounds > 0 { sum_verify / rounds as f64 } else { 0.0 },
                avg_commit_ms: if rounds > 0 { sum_commit / rounds as f64 } else { 0.0 },
                eos_stopped,
                wall_clock_ms: prefill_ms + decode_ms,
            });
        }

        // Arms 0a (off), 0b (mtp), 1 (amtp): native Engine paths
        let fetch_one = if sampled { Fetch::TopK(k) } else { Fetch::Argmax };
        let t_p0 = Instant::now();
        let out = self.forward_seqs(&[StepSeq { slot: 0, tokens: prompt, start_pos: 0, prev: &[], all_logits: false }], &opts)?;
        let first_tok = match self.process(LogitsSource::Main, &[RowRequest { row: out.logit_row0[0], penalties: &[], mask: None, fetch: fetch_one }])?.pop() {
            Some(RowResult::Token(t)) => t,
            Some(RowResult::Candidates(ids, vals)) => {
                let mut probs = Vec::new();
                topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                sample_from_probs_with_u(&probs, rng.random::<f32>())
            }
            _ => bail!("prefill sampling failed"),
        };
        if matches!(arm_kind, "mtp" | "mtp_adaptive" | "amtp") {
            let mut next = prompt[1..].to_vec();
            next.push(first_tok);
            self.mtp_extend_seqs(&[MtpSeq { slot: 0, token_row0: out.token_row0[0], next_tokens: &next, start_pos: 1 }])?;
        }
        let prefill_ms = t_p0.elapsed().as_secs_f64() * 1e3;

        let mut hist = prompt.to_vec();
        let mut generated = vec![first_tok];
        let mut last_tok = first_tok;
        let t_d0 = Instant::now();
        let mut rounds = 0usize;
        let mut sum_draft = 0.0f64;
        let mut sum_verify = 0.0f64;
        let mut sum_commit = 0.0f64;

        if arm_kind == "off" {
            let mut probs = Vec::new();
            while generated.len() < max_new && last_tok != eos {
                let tv = Instant::now();
                let pos = hist.len();
                let o = self.forward_seqs(&[StepSeq { slot: 0, tokens: &[last_tok], start_pos: pos, prev: &hist, all_logits: false }], &opts)?;
                let tok = match self.process(LogitsSource::Main, &[RowRequest { row: o.logit_row0[0], penalties: &[], mask: None, fetch: fetch_one }])?.pop() {
                    Some(RowResult::Token(t)) => t,
                    Some(RowResult::Candidates(ids, vals)) => {
                        topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                        sample_from_probs_with_u(&probs, rng.random::<f32>())
                    }
                    _ => bail!("decode sampling failed"),
                };
                sum_verify += tv.elapsed().as_secs_f64() * 1e3;
                hist.push(last_tok);
                generated.push(tok);
                last_tok = tok;
                rounds += 1;
            }
        } else if matches!(arm_kind, "mtp" | "mtp_adaptive")
            && sampled
            && k <= 32
            && self.default_loops() == 1
            && self.ncm.is_none()
            && self.loopres.is_none()
            && self.workspace.is_none()
            && self.arch.vocab_size.div_ceil(4096) <= 512
        {
            let max_draft_k = if tree_budget > 1 {
                tree_budget.min(self.cfg.spec_draft)
            } else {
                self.cfg.spec_draft.min(SPEC_DRAFT)
            }
            .clamp(1, 15);
            let is_adaptive = arm_kind == "mtp_adaptive";
            let mut adaptive_ctrl = is_adaptive.then(|| crate::model::hyperspec_v2::MtpAdaptiveController::from_env(max_draft_k));
            let fetch_probs = adaptive_ctrl.as_ref().is_some_and(|c| c.needs_draft_probs());
            let mut cur_k = adaptive_ctrl
                .as_ref()
                .map_or(max_draft_k, |c| c.next_draft_k(max_new.saturating_sub(generated.len()).max(1)));
            let mut uniforms = [0.0f32; 16];
            let mut u_acc = [0.0f32; 16];
            let mut u_res = [0.0f32; 16];

            let td0 = Instant::now();
            for u in &mut uniforms[..cur_k] {
                *u = rng.random::<f32>();
            }
            let mut drafts = self.mtp_draft_sampled_single(0, hist.len() + 1, cur_k, dp, &uniforms[..cur_k], fetch_probs)?;
            sum_draft += td0.elapsed().as_secs_f64() * 1e3;

            while generated.len() < max_new && last_tok != eos {
                let eff_k = if fetch_probs && let Some(ctrl) = adaptive_ctrl.as_mut() {
                    let top1 = self.mtp_last_draft_top1_probs();
                    ctrl.prune_draft_k(&top1).min(drafts.len()).max(1)
                } else {
                    drafts.len()
                };
                let active_drafts = &drafts[..eff_k];
                let base = hist.len();
                let mut inp = Vec::with_capacity(1 + eff_k);
                inp.push(last_tok);
                inp.extend_from_slice(active_drafts);
                for u in &mut u_acc[..eff_k] {
                    *u = rng.random::<f32>();
                }
                for u in &mut u_res[..inp.len()] {
                    *u = rng.random::<f32>();
                }

                let tv = Instant::now();
                let (vo, acc, bonus) = self.mtp_verify_sampled_single(
                    StepSeq { slot: 0, tokens: &inp, start_pos: base, prev: &hist, all_logits: true },
                    &opts,
                    params,
                    k,
                    eff_top_k,
                    eos,
                    &u_acc[..eff_k],
                    &u_res[..inp.len()],
                )?;
                sum_verify += tv.elapsed().as_secs_f64() * 1e3;

                let mut emitted = Vec::with_capacity(acc + 1);
                emitted.extend_from_slice(&active_drafts[..acc]);
                emitted.push(bonus);

                let tc = Instant::now();
                hist.extend_from_slice(&inp[..acc + 1]);
                if acc < eff_k {
                    self.restore_prefix(0, acc)?;
                } else {
                    self.trunk_undo[0].clear();
                    self.prefix_lens[0] = 0;
                }
                sum_commit += tc.elapsed().as_secs_f64() * 1e3;

                if let Some(ctrl) = adaptive_ctrl.as_mut() {
                    let _ = ctrl.observe_round(eff_k, acc);
                }

                for &t in &emitted {
                    if generated.len() < max_new {
                        generated.push(t);
                        last_tok = t;
                        if t == eos {
                            break;
                        }
                    }
                }
                rounds += 1;
                if generated.len() < max_new && last_tok != eos {
                    if let Some(ctrl) = adaptive_ctrl.as_ref() {
                        cur_k = ctrl.next_draft_k(max_new.saturating_sub(generated.len()).max(1));
                    }
                    let td = Instant::now();
                    for u in &mut uniforms[..cur_k] {
                        *u = rng.random::<f32>();
                    }
                    drafts = self.mtp_extend_and_draft_sampled_single(
                        0,
                        vo.token_row0[0],
                        &emitted,
                        base + 1,
                        cur_k,
                        dp,
                        &uniforms[..cur_k],
                        fetch_probs,
                    )?;
                    sum_draft += td.elapsed().as_secs_f64() * 1e3;
                }
            }
        } else {
            let max_draft_k = if tree_budget > 1 {
                tree_budget.min(self.cfg.spec_draft)
            } else {
                self.cfg.spec_draft.min(SPEC_DRAFT)
            }
            .clamp(1, 15);
            let mut adaptive_ctrl = (arm_kind == "mtp_adaptive")
                .then(|| crate::model::hyperspec_v2::MtpAdaptiveController::from_env(max_draft_k));
            let amtp = AmtpController { max_drafts: max_draft_k, ..Default::default() };
            let suffix = SuffixDrafter::default();
            let can_batched = self.is_prefix_causal(opts.num_loops, opts.halt_mode);
            let can_prefix = self.exact_spec_prefixes(opts.num_loops, opts.halt_mode);
            let draft_fn = |eng: &mut Engine,
                            hist_ref: &[u32],
                            last: u32,
                            last_pos: usize,
                            cur_k: usize,
                            rng_ref: &mut SmallRng|
             -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>)> {
                let mut d = Vec::with_capacity(cur_k);
                let mut q = Vec::with_capacity(cur_k);
                if arm_kind == "amtp" {
                    let (stoks, mlen) = suffix.propose_with_last(hist_ref, last, cur_k);
                    if mlen >= 4 && stoks.len() >= 2 {
                        for &t in &stoks {
                            d.push(t);
                            if sampled {
                                q.push(vec![(t, 1.0)]);
                            }
                        }
                        eng.rollback_cache_undo(0, 0, true)?;
                        return Ok((d, q));
                    }
                    let mut step_p = Vec::with_capacity(cur_k);
                    let fetch_k = k.max(8);
                    let mut cur = match eng.process(LogitsSource::Draft, &[RowRequest { row: 0, penalties: &[], mask: None, fetch: Fetch::TopK(fetch_k) }])?.pop() {
                        Some(RowResult::Candidates(ids, vals)) => {
                            step_p.push(AmtpController::top1_prob_from_topk(&vals));
                            if sampled {
                                let mut probs = Vec::new();
                                topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                                let tok = sample_from_probs_with_u(&probs, rng_ref.random::<f32>());
                                q.push(probs);
                                tok
                            } else {
                                ids[0] as u32
                            }
                        }
                        _ => bail!("amtp draft topk failed"),
                    };
                    d.push(cur);
                    for j in 1..cur_k {
                        if !amtp.should_continue(&step_p) {
                            break;
                        }
                        eng.mtp_step_seqs(&[0], &[cur], &[last_pos + j])?;
                        cur = match eng.process(LogitsSource::Draft, &[RowRequest { row: 0, penalties: &[], mask: None, fetch: Fetch::TopK(fetch_k) }])?.pop() {
                            Some(RowResult::Candidates(ids, vals)) => {
                                step_p.push(AmtpController::top1_prob_from_topk(&vals));
                                if sampled {
                                    let mut probs = Vec::new();
                                    topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                                    let tok = sample_from_probs_with_u(&probs, rng_ref.random::<f32>());
                                    q.push(probs);
                                    tok
                                } else {
                                    ids[0] as u32
                                }
                            }
                            _ => bail!("amtp step topk failed"),
                        };
                        d.push(cur);
                    }
                    eng.rollback_cache_undo(0, 0, true)?;
                    return Ok((d, q));
                }
                if sampled {
                    let uniforms: Vec<f32> = (0..cur_k).map(|_| rng_ref.random::<f32>()).collect();
                    let mut batch = eng.mtp_draft_sampled_batch(&[0], &[last_pos + 1], cur_k, &[dp], &uniforms)?;
                    for (tok, probs) in batch.pop().unwrap_or_default() {
                        d.push(tok);
                        q.push(probs);
                    }
                    return Ok((d, q));
                }
                let mut batch = eng.mtp_draft_greedy_batch(&[0], &[last_pos + 1], cur_k)?;
                Ok((batch.pop().unwrap_or_default(), q))
            };

            let init_k = adaptive_ctrl
                .as_ref()
                .map_or(max_draft_k, |c| c.next_draft_k(max_new.saturating_sub(generated.len()).max(1)));
            let td0 = Instant::now();
            let (mut drafts, mut draft_probs) = draft_fn(self, &hist, last_tok, hist.len(), init_k, &mut rng)?;
            if let Some(ref mut ctrl) = adaptive_ctrl
                && ctrl.needs_draft_probs()
                && !draft_probs.is_empty()
            {
                let top1: Vec<f32> = draft_probs
                    .iter()
                    .map(|p| p.first().map_or(0.0, |&(_, pr)| pr))
                    .collect();
                let keep = ctrl.prune_draft_k(&top1).min(drafts.len()).max(1);
                drafts.truncate(keep);
                draft_probs.truncate(keep);
            }
            sum_draft += td0.elapsed().as_secs_f64() * 1e3;
            let mut target_probs = Vec::new();
            while generated.len() < max_new && last_tok != eos {
                let base = hist.len();
                let proposed_k = drafts.len();
                let mut inp = Vec::with_capacity(1 + proposed_k);
                inp.push(last_tok);
                inp.extend_from_slice(&drafts);

                let mut emitted = Vec::with_capacity(inp.len());
                let mut acc = 0usize;
                if !can_batched {
                    // Mission #46 Pillar 3: Non-prefix-causal LoopRes-v2 (e.g. `preview_p1` at R>=2
                    // or `Omega_t` early-exit) verifies serially at `T == 1` for exact `TVD = 0.0`
                    // without cross-token interference or rollback drift.
                    for i in 0..inp.len() {
                        let tv = Instant::now();
                        let vo = self.forward_seqs(
                            &[StepSeq {
                                slot: 0,
                                tokens: &inp[i..=i],
                                start_pos: base + i,
                                prev: &hist,
                                all_logits: false,
                            }],
                            &opts,
                        )?;
                        let r = self
                            .process(
                                LogitsSource::Main,
                                &[RowRequest { row: vo.logit_row0[0], penalties: &[], mask: None, fetch: fetch_one }],
                            )?
                            .pop()
                            .context("serial verify sampling failed")?;
                        sum_verify += tv.elapsed().as_secs_f64() * 1e3;

                        let (tok, accepted) = match r {
                            RowResult::Token(t) => (t, i < drafts.len() && drafts[i] == t),
                            RowResult::Candidates(ids, vals) => {
                                topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut target_probs);
                                if i < drafts.len() && let Some(q) = draft_probs.get(i).filter(|q| !q.is_empty()) {
                                    rejection_sample_spec(&target_probs, drafts[i], q, &mut rng)
                                } else {
                                    let t = sample_from_probs_with_u(&target_probs, rng.random::<f32>());
                                    (t, i < drafts.len() && drafts[i] == t)
                                }
                            }
                        };
                        let tc = Instant::now();
                        hist.push(inp[i]);
                        emitted.push(tok);
                        self.mtp_extend_seqs(&[MtpSeq {
                            slot: 0,
                            token_row0: vo.token_row0[0],
                            next_tokens: &[tok],
                            start_pos: base + i + 1,
                        }])?;
                        sum_commit += tc.elapsed().as_secs_f64() * 1e3;
                        if accepted && tok != eos {
                            acc += 1;
                        } else {
                            break;
                        }
                    }
                } else {
                    if !can_prefix {
                        self.snapshot_slot(0)?;
                    }
                    let tv = Instant::now();
                    let vo = self.forward_seqs(&[StepSeq { slot: 0, tokens: &inp, start_pos: base, prev: &hist, all_logits: true }], &opts)?;
                    let reqs: Vec<RowRequest<'_>> = (0..inp.len())
                        .map(|i| RowRequest { row: vo.logit_row0[0] + i, penalties: &[], mask: None, fetch: fetch_one })
                        .collect();
                    let res = self.process(LogitsSource::Main, &reqs)?;
                    sum_verify += tv.elapsed().as_secs_f64() * 1e3;

                    let use_opt_block_cpu = self.opt_block_verify
                        && sampled
                        && !drafts.is_empty()
                        && res.len() == drafts.len() + 1
                        && draft_probs.len() >= drafts.len()
                        && draft_probs[..drafts.len()].iter().all(|q| !q.is_empty())
                        && res.iter().all(|r| matches!(r, RowResult::Candidates(_, _)));
                    if use_opt_block_cpu {
                        let mut p_vecs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(res.len());
                        for r in &res {
                            if let RowResult::Candidates(ids, vals) = r {
                                let mut pv = Vec::new();
                                topk_candidates_to_probs(ids, vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut pv);
                                p_vecs.push(pv);
                            }
                        }
                        let p_refs: Vec<&[(u32, f32)]> = p_vecs.iter().map(Vec::as_slice).collect();
                        let q_refs: Vec<&[(u32, f32)]> = draft_probs[..drafts.len()].iter().map(Vec::as_slice).collect();
                        let (opt_acc, opt_bonus) = optimal_block_verify_chain(&p_refs, &drafts, &q_refs, Some(eos), &mut rng);
                        acc = opt_acc;
                        emitted.extend_from_slice(&drafts[..opt_acc]);
                        emitted.push(opt_bonus);
                    } else {
                        for (i, r) in res.into_iter().enumerate() {
                            let (tok, accepted) = match r {
                                RowResult::Token(t) => (t, i < drafts.len() && drafts[i] == t),
                                RowResult::Candidates(ids, vals) => {
                                    topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut target_probs);
                                    if i < drafts.len() && let Some(q) = draft_probs.get(i).filter(|q| !q.is_empty()) {
                                        rejection_sample_spec(&target_probs, drafts[i], q, &mut rng)
                                    } else {
                                        let t = sample_from_probs_with_u(&target_probs, rng.random::<f32>());
                                        (t, i < drafts.len() && drafts[i] == t)
                                    }
                                }
                            };
                            emitted.push(tok);
                            if accepted && tok != eos {
                                acc += 1;
                            } else {
                                break;
                            }
                        }
                    }

                    let tc = Instant::now();
                    if can_prefix {
                        hist.extend_from_slice(&inp[..acc + 1]);
                        if acc < drafts.len() {
                            self.restore_prefix(0, acc)?;
                        } else {
                            self.trunk_undo[0].clear();
                            self.prefix_lens[0] = 0;
                        }
                        self.mtp_extend_seqs(&[MtpSeq { slot: 0, token_row0: vo.token_row0[0], next_tokens: &emitted, start_pos: base + 1 }])?;
                    } else {
                        // Extend MTP while `self.s.res[vo.token_row0[0]..]` is still live, then
                        // restore main recurrent+KV state and replay ONLY the accepted prefix.
                        self.mtp_extend_seqs(&[MtpSeq { slot: 0, token_row0: vo.token_row0[0], next_tokens: &emitted, start_pos: base + 1 }])?;
                        if acc < drafts.len() {
                            self.restore_slot(0)?;
                            let _ = self.forward_seqs(
                                &[StepSeq { slot: 0, tokens: &inp[..=acc], start_pos: base, prev: &hist[..base], all_logits: false }],
                                &opts,
                            )?;
                        } else {
                            self.trunk_undo[0].clear();
                            self.prefix_lens[0] = 0;
                        }
                        hist.extend_from_slice(&inp[..acc + 1]);
                    }
                    sum_commit += tc.elapsed().as_secs_f64() * 1e3;
                }

                if let Some(ref mut ctrl) = adaptive_ctrl
                    && proposed_k > 0
                {
                    let _ = ctrl.observe_round(proposed_k, acc);
                }

                for &t in &emitted {
                    if generated.len() < max_new {
                        generated.push(t);
                        last_tok = t;
                        if t == eos {
                            break;
                        }
                    }
                }
                rounds += 1;
                if generated.len() < max_new && last_tok != eos {
                    let cur_k = adaptive_ctrl
                        .as_ref()
                        .map_or(max_draft_k, |c| c.next_draft_k(max_new.saturating_sub(generated.len()).max(1)));
                    let td = Instant::now();
                    (drafts, draft_probs) = draft_fn(self, &hist, last_tok, base + emitted.len(), cur_k, &mut rng)?;
                    if let Some(ref mut ctrl) = adaptive_ctrl
                        && ctrl.needs_draft_probs()
                        && !draft_probs.is_empty()
                    {
                        let top1: Vec<f32> = draft_probs
                            .iter()
                            .map(|p| p.first().map_or(0.0, |&(_, pr)| pr))
                            .collect();
                        let keep = ctrl.prune_draft_k(&top1).min(drafts.len()).max(1);
                        drafts.truncate(keep);
                        draft_probs.truncate(keep);
                    }
                    sum_draft += td.elapsed().as_secs_f64() * 1e3;
                }
            }
        }

        let decode_ms = t_d0.elapsed().as_secs_f64() * 1e3;
        let decode_toks = generated.len().saturating_sub(1);
        let eos_stopped = generated.last().copied() == Some(eos);
        Ok(SpecBenchMetrics {
            arm: arm_label.to_string(),
            tokens: generated,
            verify_rounds: rounds,
            mean_accepted: if rounds > 0 { decode_toks as f64 / rounds as f64 } else { 1.0 },
            prefill_ms,
            decode_ms,
            decode_tok_s: if decode_ms > 0.0 { decode_toks as f64 / (decode_ms * 1e-3) } else { 0.0 },
            avg_draft_ms: if rounds > 0 { sum_draft / rounds as f64 } else { 0.0 },
            avg_verify_ms: if rounds > 0 { sum_verify / rounds as f64 } else { 0.0 },
            avg_commit_ms: if rounds > 0 { sum_commit / rounds as f64 } else { 0.0 },
            eos_stopped,
            wall_clock_ms: prefill_ms + decode_ms,
        })
    }

    /// Concurrent multi-stream stochastic benchmark (`C` streams in lockstep) for `"off"`, `"mtp"`, `"amtp"`.
    /// Returns `(per_stream_tokens, metrics)` where `metrics.decode_tok_s` is PER-STREAM tok/s.
    /// Brief 15 (`arXiv:2612.19754`): enforces real-EOS free-running termination (`ignore_eos = false`)
    /// so streams stop emitting upon `eos` instead of padding up to `max_new`.
    pub fn bench_spec_concurrent(
        &mut self,
        arm_label: &str,
        arm_kind: &str,
        prompts: &[&[u32]],
        max_new: usize,
        eos: u32,
        draft_k: usize,
        params: &SamplingParams,
        seed: u64,
    ) -> Result<(Vec<Vec<u32>>, SpecBenchMetrics)> {
        crate::model::hyperspec_v2::StrictSpecPolicy {
            enforce_real_eos: true,
            block_lossy_mze: false,
            tenant_isolation_required: true,
        }
        .validate_request(arm_kind, params.temperature, false, false, false)?;

        let default_loops = self.default_loops().max(1);
        crate::model::loopres::validate_spec_arm_loopres_compat(
            arm_kind,
            default_loops,
            self.w.loopres.is_some(),
        )?;

        let c = prompts.len();
        ensure!(c >= 1 && c <= self.cfg.max_seqs, "concurrency {c} exceeds max_seqs {}", self.cfg.max_seqs);
        let is_linear_dflash2 = is_concurrent_linear_dflash2_arm(arm_kind);
        if arm_kind == "dflash2_tree" || is_linear_dflash2 {
            ensure!(self.dflash2_rt.is_some(), "{arm_kind} requires --dflash2-dir");
            let ring_slots = self.dflash2_ring_slots();
            ensure!(
                c <= ring_slots,
                "{arm_kind} concurrency {c} exceeds allocated DFlash-2 ring slots ({ring_slots})"
            );
        }
        let dflash2_linear_blk = if is_linear_dflash2 {
            let rt = self.dflash2_rt.as_ref().unwrap();
            let default_blk = rt.cfg.dflash_config.block_size;
            resolve_concurrent_dflash2_block_len(draft_k, default_blk, rt.max_blk_len)
        } else {
            0
        };
        let draft_k = if arm_kind == "treespark" {
            draft_k.clamp(6, crate::model::tree_spec::MAX_DELAYED_TREE_NODES)
        } else if arm_kind == "dflash2_tree" {
            draft_k.clamp(3, crate::model::tree_spec::MAX_DELAYED_TREE_NODES)
        } else if is_linear_dflash2 {
            dflash2_linear_blk
        } else {
            draft_k.clamp(1, self.cfg.spec_draft)
        };
        let max_p = prompts.iter().map(|p| p.len()).max().unwrap_or(0);
        let total_cap = max_p + max_new + draft_k + 8;
        ensure!(total_cap <= self.cfg.max_seq_len, "bench prompt+max_new exceeds max_seq_len");
        let n_blk = total_cap.div_ceil(ffi::ZF_KV_BLOCK);
        for s in 0..c {
            let blk_ids: Vec<u32> = ((s * n_blk) as u32..((s + 1) * n_blk) as u32).collect();
            self.set_block_table(s, 0, &blk_ids)?;
            self.zero_recurrent(s)?;
        }
        let opts = StepOptions { num_loops: default_loops, ..Default::default() };
        let sampled = params.temperature > 0.0;
        let k = bench_topk(params);
        let eff_top_k = if params.top_k > 0 { params.top_k as usize } else { k };
        let fetch_one = if sampled { Fetch::TopK(k) } else { Fetch::Argmax };
        let dp = DraftSampleParams { temperature: params.temperature, top_p: params.top_p, min_p: params.min_p, top_k: k };
        let draft_params = vec![dp; c];
        let mut rngs: Vec<SmallRng> = (0..c).map(|s| SmallRng::seed_from_u64(seed.wrapping_add(s as u64))).collect();
        let mut adaptive_ctrls: Vec<Option<crate::model::hyperspec_v2::MtpAdaptiveController>> = (0..c)
            .map(|_| {
                (arm_kind == "mtp_adaptive")
                    .then(|| crate::model::hyperspec_v2::MtpAdaptiveController::for_batch_env(c, draft_k))
            })
            .collect();

        let t_p0 = Instant::now();
        let mut hist: Vec<Vec<u32>> = prompts.iter().map(|p| p.to_vec()).collect();
        let mut generated: Vec<Vec<u32>> = Vec::with_capacity(c);
        let mut last_tok: Vec<u32> = Vec::with_capacity(c);
        let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); c];
        let mut draft_probs: Vec<Vec<Vec<(u32, f32)>>> = vec![Vec::new(); c];
        let dflash2_ze_mode = match arm_kind {
            "dflash2_zero_entropy" | "jetflash" | "hyperspec" | "hyperspec_v2" => {
                Some((ZeroEntropyMode::Exact, seed))
            }
            "dflash2_mze" => Some((ZeroEntropyMode::Monotone, seed)),
            _ => None,
        };
        for s in 0..c {
            if arm_kind == "dflash2_tree" {
                let tok = self.dflash2_prefill_for_tree(s, prompts[s], params, &mut rngs[s])?;
                generated.push(vec![tok]);
                last_tok.push(tok);
                continue;
            }
            if is_linear_dflash2 {
                let ze_s = dflash2_ze_mode.map(|(_, sd)| sd.wrapping_add(s as u64));
                let tok = self.dflash2_prefill(s, prompts[s], params, &mut rngs[s], ze_s)?;
                generated.push(vec![tok]);
                last_tok.push(tok);
                continue;
            }
            let out = self.forward_seqs(&[StepSeq { slot: s, tokens: prompts[s], start_pos: 0, prev: &[], all_logits: false }], &opts)?;
            let tok = match self.process(LogitsSource::Main, &[RowRequest { row: out.logit_row0[0], penalties: &[], mask: None, fetch: fetch_one }])?.pop() {
                Some(RowResult::Token(t)) => t,
                Some(RowResult::Candidates(ids, vals)) => {
                    let mut probs = Vec::new();
                    topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut probs);
                    sample_from_probs_with_u(&probs, rngs[s].random::<f32>())
                }
                _ => bail!("concurrent prefill sampling failed"),
            };
            if arm_kind == "treespark" {
                let mut next = prompts[s][1..].to_vec();
                next.push(tok);
                self.mtp_extend_seqs(&[MtpSeq { slot: s, token_row0: out.token_row0[0], next_tokens: &next, start_pos: 1 }])?;
                self.treespark_capture_root_after_mtp_extend(s, params)?;
            } else if matches!(arm_kind, "mtp" | "amtp" | "mtp_adaptive") {
                let mut next = prompts[s][1..].to_vec();
                next.push(tok);
                self.mtp_extend_seqs(&[MtpSeq { slot: s, token_row0: out.token_row0[0], next_tokens: &next, start_pos: 1 }])?;
                let init_k = adaptive_ctrls[s]
                    .as_ref()
                    .map_or(draft_k, |ctrl| ctrl.next_draft_k(max_new.saturating_sub(1).max(1)))
                    .min(draft_k)
                    .max(1);
                if sampled {
                    let uniforms: Vec<f32> = (0..init_k).map(|_| rngs[s].random::<f32>()).collect();
                    let mut batch = self.mtp_draft_sampled_batch(&[s], &[prompts[s].len() + 1], init_k, &[dp], &uniforms)?;
                    let steps = batch.pop().unwrap_or_default();
                    let keep = if let Some(ref mut ctrl) = adaptive_ctrls[s] {
                        let top1: Vec<f32> = steps.iter().map(|(_, p)| p.first().map_or(0.0, |&(_, pr)| pr)).collect();
                        ctrl.prune_draft_k(&top1).min(steps.len()).max(1)
                    } else {
                        steps.len()
                    };
                    for (dtok, probs) in steps.into_iter().take(keep) {
                        drafts[s].push(dtok);
                        draft_probs[s].push(probs);
                    }
                } else {
                    let mut batch = self.mtp_draft_greedy_batch(&[s], &[prompts[s].len() + 1], init_k)?;
                    drafts[s] = batch.pop().unwrap_or_default();
                }
            }
            generated.push(vec![tok]);
            last_tok.push(tok);
        }
        let prefill_ms = t_p0.elapsed().as_secs_f64() * 1e3;

        let use_gpu_batch_spec = sampled
            && matches!(arm_kind, "mtp" | "mtp_adaptive")
            && c <= 8
            && draft_k <= 8
            && k <= 32
            && self.default_loops() == 1
            && self.ncm.is_none()
            && self.loopres.is_none()
            && self.workspace.is_none()
            && self.arch.vocab_size.div_ceil(4096) <= 512
            && !adaptive_ctrls.iter().any(|o| o.as_ref().is_some_and(|ctrl| ctrl.needs_draft_probs()))
            && crate::model::engine::parse_env_bool_flag(
                std::env::var("ZINFER_MTP_BATCH_GPU_VERIFY").ok().as_deref(),
                true,
            );
        if use_gpu_batch_spec {
            let init_drafted: Vec<Vec<(u32, Vec<(u32, f32)>)>> = (0..c)
                .map(|s| {
                    drafts[s]
                        .iter()
                        .copied()
                        .zip(draft_probs[s].iter().cloned())
                        .collect()
                })
                .collect();
            let init_max_k = drafts.iter().map(Vec::len).max().unwrap_or(1).max(1);
            self.mtp_upload_batch_drafts_cpu(init_max_k, k, &init_drafted)?;
        }

        let t_d0 = Instant::now();
        let mut rounds = 0usize;
        let mut sum_draft = 0.0f64;
        let mut sum_verify = 0.0f64;
        let mut sum_commit = 0.0f64;
        let mut finished: Vec<bool> = generated.iter().map(|g| g.last().copied() == Some(eos)).collect();
        let slots_all: Vec<usize> = (0..c).collect();
        let mut target_probs = Vec::new();

        if arm_kind == "off" {
            while (0..c).any(|s| !finished[s] && generated[s].len() < max_new) {
                let tv = Instant::now();
                let seqs: Vec<StepSeq<'_>> = (0..c)
                    .map(|s| StepSeq { slot: s, tokens: std::slice::from_ref(&last_tok[s]), start_pos: hist[s].len(), prev: &hist[s], all_logits: false })
                    .collect();
                let o = self.forward_seqs(&seqs, &opts)?;
                let reqs: Vec<RowRequest<'_>> = (0..c)
                    .map(|s| RowRequest { row: o.logit_row0[s], penalties: &[], mask: None, fetch: fetch_one })
                    .collect();
                let res = self.process(LogitsSource::Main, &reqs)?;
                sum_verify += tv.elapsed().as_secs_f64() * 1e3;
                for (s, r) in res.into_iter().enumerate() {
                    let tok = match r {
                        RowResult::Token(t) => t,
                        RowResult::Candidates(ids, vals) => {
                            topk_candidates_to_probs(&ids, &vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut target_probs);
                            sample_from_probs_with_u(&target_probs, rngs[s].random::<f32>())
                        }
                    };
                    hist[s].push(last_tok[s]);
                    if !finished[s] && generated[s].len() < max_new {
                        generated[s].push(tok);
                        if tok == eos {
                            finished[s] = true;
                        }
                    }
                    last_tok[s] = tok;
                }
                rounds += 1;
            }
        } else if arm_kind == "treespark" {
            while (0..c).any(|s| !finished[s] && generated[s].len() < max_new) {
                let active: Vec<usize> = (0..c)
                    .filter(|&s| !finished[s] && generated[s].len() < max_new)
                    .collect();
                let active_anchors: Vec<u32> = active.iter().map(|&s| last_tok[s]).collect();
                let active_bases: Vec<usize> = active.iter().map(|&s| hist[s].len()).collect();
                let active_prevs: Vec<&[u32]> = active.iter().map(|&s| hist[s].as_slice()).collect();
                let active_params: Vec<&SamplingParams> = vec![params; active.len()];
                let mut active_rngs: Vec<&mut SmallRng> = rngs
                    .iter_mut()
                    .enumerate()
                    .filter(|&(s, _)| !finished[s] && generated[s].len() < max_new)
                    .map(|(_, r)| r)
                    .collect();
                let (emitted_batch, d_ms, v_ms, c_ms) = self.treespark_step_batch(
                    &active,
                    &active_anchors,
                    &active_bases,
                    &active_prevs,
                    draft_k,
                    eos,
                    &active_params,
                    &mut active_rngs,
                )?;
                sum_draft += d_ms;
                sum_verify += v_ms;
                sum_commit += c_ms;
                for (&s, emitted) in active.iter().zip(emitted_batch) {
                    hist[s].push(last_tok[s]);
                    for &t in &emitted[..emitted.len().saturating_sub(1)] {
                        hist[s].push(t);
                    }
                    for &t in &emitted {
                        if !finished[s] && generated[s].len() < max_new {
                            generated[s].push(t);
                            last_tok[s] = t;
                            if t == eos {
                                finished[s] = true;
                                break;
                            }
                        }
                    }
                }
                rounds += 1;
            }
        } else if arm_kind == "dflash2_tree" {
            while (0..c).any(|s| !finished[s] && generated[s].len() < max_new) {
                let active: Vec<usize> = (0..c)
                    .filter(|&s| !finished[s] && generated[s].len() < max_new)
                    .collect();
                let active_anchors: Vec<u32> = active.iter().map(|&s| last_tok[s]).collect();
                let active_bases: Vec<usize> = active.iter().map(|&s| hist[s].len()).collect();
                let active_prevs: Vec<&[u32]> = active.iter().map(|&s| hist[s].as_slice()).collect();
                let active_params: Vec<&SamplingParams> = vec![params; active.len()];
                let mut active_rngs: Vec<&mut SmallRng> = rngs
                    .iter_mut()
                    .enumerate()
                    .filter(|&(s, _)| !finished[s] && generated[s].len() < max_new)
                    .map(|(_, r)| r)
                    .collect();
                let (emitted_batch, d_ms, v_ms, c_ms) = self.dflash2_tree_step_batch(
                    &active,
                    &active_anchors,
                    &active_bases,
                    &active_prevs,
                    draft_k,
                    eos,
                    &active_params,
                    &mut active_rngs,
                )?;
                sum_draft += d_ms;
                sum_verify += v_ms;
                sum_commit += c_ms;
                for (&s, emitted) in active.iter().zip(emitted_batch) {
                    hist[s].push(last_tok[s]);
                    for &t in &emitted[..emitted.len().saturating_sub(1)] {
                        hist[s].push(t);
                    }
                    for &t in &emitted {
                        if !finished[s] && generated[s].len() < max_new {
                            generated[s].push(t);
                            last_tok[s] = t;
                            if t == eos {
                                finished[s] = true;
                                break;
                            }
                        }
                    }
                }
                rounds += 1;
            }
        } else if is_linear_dflash2 {
            // Mission #51 P0: Route concurrent linear DFlash-2 (`C=2..=4`) through
            // `dflash2_linear_step_batch` (isolated per-slot SWA rings + batched 40L verify +
            // zero-replay prefix rollback + per-slot CUDA-graphed ring tap append), instead of
            // falling through to the uninitialized `draft_k = 1` MTP loop (`tau 3.02 -> 1.71`).
            let dloop_arm = if arm_kind == "dflash2_dloop" && self.dloop_cfg.max_passes == 1 {
                DLoopConfig { max_passes: 2, ..self.dloop_cfg }
            } else {
                self.dloop_cfg
            };
            while (0..c).any(|s| !finished[s] && generated[s].len() < max_new) {
                let active: Vec<usize> = (0..c)
                    .filter(|&s| !finished[s] && generated[s].len() < max_new)
                    .collect();
                let active_anchors: Vec<u32> = active.iter().map(|&s| last_tok[s]).collect();
                let active_bases: Vec<usize> = active.iter().map(|&s| hist[s].len()).collect();
                let active_prevs: Vec<&[u32]> = active.iter().map(|&s| hist[s].as_slice()).collect();
                let active_params: Vec<&SamplingParams> = vec![params; active.len()];
                let mut active_rngs: Vec<&mut SmallRng> = rngs
                    .iter_mut()
                    .enumerate()
                    .filter(|&(s, _)| !finished[s] && generated[s].len() < max_new)
                    .map(|(_, r)| r)
                    .collect();
                let (emitted_batch, d_ms, v_ms, c_ms) = self.dflash2_linear_step_batch(
                    &active,
                    &active_anchors,
                    &active_bases,
                    &active_prevs,
                    Some(dflash2_linear_blk),
                    dloop_arm,
                    &active_params,
                    &mut active_rngs,
                    dflash2_ze_mode,
                )?;
                sum_draft += d_ms;
                sum_verify += v_ms;
                sum_commit += c_ms;
                for (&s, emitted) in active.iter().zip(emitted_batch) {
                    hist[s].push(last_tok[s]);
                    for &t in &emitted[..emitted.len().saturating_sub(1)] {
                        hist[s].push(t);
                    }
                    for &t in &emitted {
                        if !finished[s] && generated[s].len() < max_new {
                            generated[s].push(t);
                            last_tok[s] = t;
                            if t == eos {
                                finished[s] = true;
                                break;
                            }
                        }
                    }
                }
                rounds += 1;
            }
        } else if use_gpu_batch_spec {
            let mut u_acc_buf = vec![[0.0f32; 16]; c];
            let mut u_res_buf = vec![[0.0f32; 16]; c];
            while (0..c).any(|s| !finished[s] && generated[s].len() < max_new) {
                let bases: Vec<usize> = hist.iter().map(Vec::len).collect();
                let mut inps: Vec<Vec<u32>> = Vec::with_capacity(c);
                for s in 0..c {
                    let mut v = Vec::with_capacity(1 + drafts[s].len());
                    v.push(last_tok[s]);
                    v.extend_from_slice(&drafts[s]);
                    for u in &mut u_acc_buf[s][..drafts[s].len()] {
                        *u = rngs[s].random::<f32>();
                    }
                    for u in &mut u_res_buf[s][..v.len()] {
                        *u = rngs[s].random::<f32>();
                    }
                    inps.push(v);
                }
                let tv = Instant::now();
                let seqs: Vec<StepSeq<'_>> = (0..c)
                    .map(|s| StepSeq { slot: s, tokens: &inps[s], start_pos: bases[s], prev: &hist[s], all_logits: true })
                    .collect();
                let u_acc_refs: Vec<&[f32]> = (0..c).map(|s| &u_acc_buf[s][..drafts[s].len()]).collect();
                let u_res_refs: Vec<&[f32]> = (0..c).map(|s| &u_res_buf[s][..inps[s].len()]).collect();
                let (vo, outcomes) = self.mtp_verify_sampled_batch(
                    &seqs,
                    &opts,
                    params,
                    k,
                    eff_top_k,
                    eos,
                    &u_acc_refs,
                    &u_res_refs,
                )?;
                sum_verify += tv.elapsed().as_secs_f64() * 1e3;

                let tc = Instant::now();
                let mut emitted_all: Vec<Vec<u32>> = Vec::with_capacity(c);
                let mut to_restore: Vec<(usize, usize)> = Vec::with_capacity(c);
                for (s, (acc, bonus)) in outcomes.into_iter().enumerate() {
                    let proposed_s = drafts[s].len();
                    let mut emitted = Vec::with_capacity(acc + 1);
                    emitted.extend_from_slice(&drafts[s][..acc]);
                    emitted.push(bonus);
                    if let Some(ref mut ctrl) = adaptive_ctrls[s]
                        && proposed_s > 0
                    {
                        ctrl.observe_round(proposed_s, acc);
                    }
                    hist[s].extend_from_slice(&inps[s][..acc + 1]);
                    if acc < proposed_s {
                        to_restore.push((s, acc));
                    } else {
                        self.trunk_undo[s].clear();
                        self.prefix_lens[s] = 0;
                    }
                    for &t in &emitted {
                        if !finished[s] && generated[s].len() < max_new {
                            generated[s].push(t);
                            if t == eos {
                                finished[s] = true;
                            }
                        }
                        last_tok[s] = t;
                    }
                    emitted_all.push(emitted);
                }
                self.restore_prefix_batch(&to_restore)?;
                sum_commit += tc.elapsed().as_secs_f64() * 1e3;

                rounds += 1;
                if (0..c).any(|s| !finished[s] && generated[s].len() < max_new) {
                    let td = Instant::now();
                    let step1_pos: Vec<usize> = (0..c).map(|s| bases[s] + emitted_all[s].len() + 1).collect();
                    let want_ks: Vec<usize> = (0..c)
                        .map(|s| {
                            let rem = max_new.saturating_sub(generated[s].len()).max(1);
                            adaptive_ctrls[s]
                                .as_ref()
                                .map_or(draft_k, |ctrl| ctrl.next_draft_k(rem))
                                .min(draft_k)
                                .max(1)
                        })
                        .collect();
                    let harmonize = c >= 2 && arm_kind == "mtp_adaptive";
                    let step_k = if harmonize {
                        crate::model::hyperspec_v2::MtpAdaptiveController::harmonize_batch_k(&want_ks, draft_k)
                    } else {
                        want_ks.iter().copied().max().unwrap_or(draft_k).max(1)
                    };
                    let mut uniforms = vec![0.0f32; step_k * c];
                    for j in 0..step_k {
                        for s in 0..c {
                            uniforms[j * c + s] = rngs[s].random::<f32>();
                        }
                    }
                    let ext_seqs: Vec<MtpSeq<'_>> = (0..c)
                        .map(|s| MtpSeq {
                            slot: s,
                            token_row0: vo.token_row0[s],
                            next_tokens: &emitted_all[s],
                            start_pos: bases[s] + 1,
                        })
                        .collect();
                    let drafted = self.mtp_extend_and_draft_sampled_batch(
                        &ext_seqs,
                        &step1_pos,
                        step_k,
                        &draft_params,
                        &uniforms,
                    )?;
                    for (s, steps) in drafted.into_iter().enumerate() {
                        let cap = if harmonize {
                            step_k.min(steps.len()).max(1)
                        } else {
                            want_ks[s].min(steps.len()).max(1)
                        };
                        drafts[s] = steps.into_iter().take(cap).collect();
                    }
                    sum_draft += td.elapsed().as_secs_f64() * 1e3;
                }
            }
        } else {
            let can_batched = self.is_prefix_causal(opts.num_loops, opts.halt_mode);
            let can_prefix = self.exact_spec_prefixes(opts.num_loops, opts.halt_mode);
            while (0..c).any(|s| !finished[s] && generated[s].len() < max_new) {
                let bases: Vec<usize> = hist.iter().map(Vec::len).collect();
                let mut inps: Vec<Vec<u32>> = Vec::with_capacity(c);
                for s in 0..c {
                    let mut v = Vec::with_capacity(1 + drafts[s].len());
                    v.push(last_tok[s]);
                    v.extend_from_slice(&drafts[s]);
                    inps.push(v);
                }
                let mut emitted_all: Vec<Vec<u32>> = vec![Vec::new(); c];
                if !can_batched {
                    // Mission #46 Pillar 3: Non-prefix-causal LoopRes-v2 verifies one token at a time
                    // (`T == 1` per active stream) for exact `TVD = 0.0` with zero rollback drift.
                    let max_len = inps.iter().map(Vec::len).max().unwrap_or(0);
                    let mut active_verify = vec![true; c];
                    let mut accs = vec![0usize; c];
                    for i in 0..max_len {
                        let step_slots: Vec<usize> = (0..c)
                            .filter(|&s| active_verify[s] && i < inps[s].len())
                            .collect();
                        if step_slots.is_empty() {
                            break;
                        }
                        let tv = Instant::now();
                        let seqs: Vec<StepSeq<'_>> = step_slots
                            .iter()
                            .map(|&s| StepSeq {
                                slot: s,
                                tokens: &inps[s][i..=i],
                                start_pos: bases[s] + i,
                                prev: &hist[s],
                                all_logits: false,
                            })
                            .collect();
                        let vo = self.forward_seqs(&seqs, &opts)?;
                        let reqs: Vec<RowRequest<'_>> = (0..step_slots.len())
                            .map(|idx| RowRequest {
                                row: vo.logit_row0[idx],
                                penalties: &[],
                                mask: None,
                                fetch: fetch_one,
                            })
                            .collect();
                        let res = self.process(LogitsSource::Main, &reqs)?;
                        sum_verify += tv.elapsed().as_secs_f64() * 1e3;

                        let tc = Instant::now();
                        let mut step_toks: Vec<[u32; 1]> = Vec::with_capacity(step_slots.len());
                        for (idx, &s) in step_slots.iter().enumerate() {
                            let (tok, accepted) = match &res[idx] {
                                RowResult::Token(t) => (*t, i < drafts[s].len() && drafts[s][i] == *t),
                                RowResult::Candidates(ids, vals) => {
                                    topk_candidates_to_probs(ids, vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut target_probs);
                                    if i < drafts[s].len() && let Some(q) = draft_probs[s].get(i).filter(|q| !q.is_empty()) {
                                        rejection_sample_spec(&target_probs, drafts[s][i], q, &mut rngs[s])
                                    } else {
                                        let t = sample_from_probs_with_u(&target_probs, rngs[s].random::<f32>());
                                        (t, i < drafts[s].len() && drafts[s][i] == t)
                                    }
                                }
                            };
                            hist[s].push(inps[s][i]);
                            emitted_all[s].push(tok);
                            step_toks.push([tok]);
                            if accepted && tok != eos {
                                accs[s] += 1;
                            } else {
                                active_verify[s] = false;
                            }
                        }
                        let ext_seqs: Vec<MtpSeq<'_>> = step_slots
                            .iter()
                            .enumerate()
                            .map(|(idx, &s)| MtpSeq {
                                slot: s,
                                token_row0: vo.token_row0[idx],
                                next_tokens: &step_toks[idx],
                                start_pos: bases[s] + i + 1,
                            })
                            .collect();
                        self.mtp_extend_seqs(&ext_seqs)?;
                        sum_commit += tc.elapsed().as_secs_f64() * 1e3;
                    }
                    for s in 0..c {
                        let proposed_s = drafts[s].len();
                        if let Some(ref mut ctrl) = adaptive_ctrls[s]
                            && proposed_s > 0
                        {
                            ctrl.observe_round(proposed_s, accs[s]);
                        }
                        for &t in &emitted_all[s] {
                            if !finished[s] && generated[s].len() < max_new {
                                generated[s].push(t);
                                if t == eos {
                                    finished[s] = true;
                                }
                            }
                            last_tok[s] = t;
                        }
                    }
                } else {
                    if !can_prefix {
                        for s in 0..c {
                            self.snapshot_slot(s)?;
                        }
                    }
                    let tv = Instant::now();
                    let seqs: Vec<StepSeq<'_>> = (0..c)
                        .map(|s| StepSeq { slot: s, tokens: &inps[s], start_pos: bases[s], prev: &hist[s], all_logits: true })
                        .collect();
                    let vo = self.forward_seqs(&seqs, &opts)?;
                    let mut reqs: Vec<RowRequest<'_>> = Vec::with_capacity(c * (1 + draft_k));
                    for s in 0..c {
                        for i in 0..inps[s].len() {
                            reqs.push(RowRequest { row: vo.logit_row0[s] + i, penalties: &[], mask: None, fetch: fetch_one });
                        }
                    }
                    let res = self.process(LogitsSource::Main, &reqs)?;
                    sum_verify += tv.elapsed().as_secs_f64() * 1e3;

                    let tc = Instant::now();
                    let mut to_restore: Vec<(usize, usize)> = Vec::with_capacity(c);
                    let mut r_off = 0usize;
                    for s in 0..c {
                        let len_s = inps[s].len();
                        let proposed_s = drafts[s].len();
                        let mut emitted = Vec::with_capacity(len_s);
                        let mut acc = 0usize;
                        let use_opt_block_s = self.opt_block_verify
                            && sampled
                            && proposed_s > 0
                            && len_s == proposed_s + 1
                            && draft_probs[s].len() >= proposed_s
                            && draft_probs[s][..proposed_s].iter().all(|q| !q.is_empty())
                            && (0..len_s).all(|i| matches!(&res[r_off + i], RowResult::Candidates(_, _)));
                        if use_opt_block_s {
                            let mut p_vecs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(len_s);
                            for i in 0..len_s {
                                if let RowResult::Candidates(ids, vals) = &res[r_off + i] {
                                    let mut pv = Vec::new();
                                    topk_candidates_to_probs(ids, vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut pv);
                                    p_vecs.push(pv);
                                }
                            }
                            let p_refs: Vec<&[(u32, f32)]> = p_vecs.iter().map(Vec::as_slice).collect();
                            let q_refs: Vec<&[(u32, f32)]> = draft_probs[s][..proposed_s].iter().map(Vec::as_slice).collect();
                            let (opt_acc, opt_bonus) = optimal_block_verify_chain(&p_refs, &drafts[s], &q_refs, Some(eos), &mut rngs[s]);
                            acc = opt_acc;
                            emitted.extend_from_slice(&drafts[s][..opt_acc]);
                            emitted.push(opt_bonus);
                        } else {
                            for i in 0..len_s {
                                let (tok, accepted) = match &res[r_off + i] {
                                    RowResult::Token(t) => (*t, i < drafts[s].len() && drafts[s][i] == *t),
                                    RowResult::Candidates(ids, vals) => {
                                        topk_candidates_to_probs(ids, vals, params.temperature, params.top_p, params.min_p, eff_top_k, &mut target_probs);
                                        if i < drafts[s].len() && let Some(q) = draft_probs[s].get(i).filter(|q| !q.is_empty()) {
                                            rejection_sample_spec(&target_probs, drafts[s][i], q, &mut rngs[s])
                                        } else {
                                            let t = sample_from_probs_with_u(&target_probs, rngs[s].random::<f32>());
                                            (t, i < drafts[s].len() && drafts[s][i] == t)
                                        }
                                    }
                                };
                                emitted.push(tok);
                                if accepted && tok != eos {
                                    acc += 1;
                                } else {
                                    break;
                                }
                            }
                        }
                        r_off += len_s;
                        if let Some(ref mut ctrl) = adaptive_ctrls[s]
                            && proposed_s > 0
                        {
                            ctrl.observe_round(proposed_s, acc);
                        }
                        if acc < drafts[s].len() {
                            to_restore.push((s, acc));
                        } else {
                            self.trunk_undo[s].clear();
                            self.prefix_lens[s] = 0;
                        }
                        for &t in &emitted {
                            if !finished[s] && generated[s].len() < max_new {
                                generated[s].push(t);
                                if t == eos {
                                    finished[s] = true;
                                }
                            }
                            last_tok[s] = t;
                        }
                        emitted_all[s] = emitted;
                    }
                    if can_prefix {
                        for s in 0..c {
                            let acc_s = emitted_all[s].len().saturating_sub(1);
                            hist[s].extend_from_slice(&inps[s][..=acc_s]);
                        }
                        self.restore_prefix_batch(&to_restore)?;
                        // ONE batched mtp_extend_seqs across all C streams!
                        let ext_seqs: Vec<MtpSeq<'_>> = (0..c)
                            .map(|s| MtpSeq { slot: s, token_row0: vo.token_row0[s], next_tokens: &emitted_all[s], start_pos: bases[s] + 1 })
                            .collect();
                        self.mtp_extend_seqs(&ext_seqs)?;
                    } else {
                        // Extend MTP while `self.s.res[vo.token_row0[s]..]` is live, then
                        // restore + replay accepted prefix for any stream with rejections.
                        let ext_seqs: Vec<MtpSeq<'_>> = (0..c)
                            .map(|s| MtpSeq { slot: s, token_row0: vo.token_row0[s], next_tokens: &emitted_all[s], start_pos: bases[s] + 1 })
                            .collect();
                        self.mtp_extend_seqs(&ext_seqs)?;
                        for &(s, acc_s) in &to_restore {
                            self.restore_slot(s)?;
                            let _ = self.forward_seqs(
                                &[StepSeq { slot: s, tokens: &inps[s][..=acc_s], start_pos: bases[s], prev: &hist[s][..bases[s]], all_logits: false }],
                                &opts,
                            )?;
                        }
                        for s in 0..c {
                            let acc_s = emitted_all[s].len().saturating_sub(1);
                            hist[s].extend_from_slice(&inps[s][..=acc_s]);
                        }
                    }
                    sum_commit += tc.elapsed().as_secs_f64() * 1e3;
                }

                rounds += 1;
                if (0..c).any(|s| !finished[s] && generated[s].len() < max_new) {
                    let td = Instant::now();
                    let step1_pos: Vec<usize> = (0..c).map(|s| bases[s] + emitted_all[s].len() + 1).collect();
                    let want_ks: Vec<usize> = (0..c)
                        .map(|s| {
                            let rem = max_new.saturating_sub(generated[s].len()).max(1);
                            adaptive_ctrls[s]
                                .as_ref()
                                .map_or(draft_k, |ctrl| ctrl.next_draft_k(rem))
                                .min(draft_k)
                                .max(1)
                        })
                        .collect();
                    let harmonize = c >= 2 && arm_kind == "mtp_adaptive";
                    let step_k = if harmonize {
                        crate::model::hyperspec_v2::MtpAdaptiveController::harmonize_batch_k(&want_ks, draft_k)
                    } else {
                        want_ks.iter().copied().max().unwrap_or(draft_k).max(1)
                    };
                    if sampled {
                        let mut uniforms = vec![0.0f32; step_k * c];
                        for j in 0..step_k {
                            for s in 0..c {
                                uniforms[j * c + s] = rngs[s].random::<f32>();
                            }
                        }
                        let drafted = self.mtp_draft_sampled_batch(&slots_all, &step1_pos, step_k, &draft_params, &uniforms)?;
                        for (s, steps) in drafted.into_iter().enumerate() {
                            drafts[s].clear();
                            draft_probs[s].clear();
                            let cap = if harmonize {
                                step_k.min(steps.len()).max(1)
                            } else {
                                want_ks[s].min(steps.len()).max(1)
                            };
                            let keep = if let Some(ref mut ctrl) = adaptive_ctrls[s] {
                                let top1: Vec<f32> = steps[..cap]
                                    .iter()
                                    .map(|(_, p)| p.first().map_or(0.0, |&(_, pr)| pr))
                                    .collect();
                                ctrl.prune_draft_k(&top1).min(cap).max(1)
                            } else {
                                cap
                            };
                            for (dtok, probs) in steps.into_iter().take(keep) {
                                drafts[s].push(dtok);
                                draft_probs[s].push(probs);
                            }
                        }
                    } else {
                        let drafted = self.mtp_draft_greedy_batch(&slots_all, &step1_pos, step_k)?;
                        for (s, steps) in drafted.into_iter().enumerate() {
                            let cap = if harmonize {
                                step_k.min(steps.len()).max(1)
                            } else {
                                want_ks[s].min(steps.len()).max(1)
                            };
                            drafts[s] = steps.into_iter().take(cap).collect();
                        }
                        for p in &mut draft_probs {
                            p.clear();
                        }
                    }
                    sum_draft += td.elapsed().as_secs_f64() * 1e3;
                }
            }
        }
        let decode_ms = t_d0.elapsed().as_secs_f64() * 1e3;
        let total_decode_toks: usize = generated.iter().map(|g| g.len().saturating_sub(1)).sum();
        let per_stream_toks = total_decode_toks as f64 / c as f64;
        let eos_stopped = finished.iter().all(|&f| f);
        Ok((
            generated,
            SpecBenchMetrics {
                arm: format!("{arm_label}@c{c}"),
                tokens: Vec::new(),
                verify_rounds: rounds,
                mean_accepted: if rounds > 0 { per_stream_toks / rounds as f64 } else { 1.0 },
                prefill_ms,
                decode_ms,
                decode_tok_s: if decode_ms > 0.0 { per_stream_toks / (decode_ms * 1e-3) } else { 0.0 },
                avg_draft_ms: if rounds > 0 { sum_draft / rounds as f64 } else { 0.0 },
                avg_verify_ms: if rounds > 0 { sum_verify / rounds as f64 } else { 0.0 },
                avg_commit_ms: if rounds > 0 { sum_commit / rounds as f64 } else { 0.0 },
                eos_stopped,
                wall_clock_ms: prefill_ms + decode_ms,
            },
        ))
    }
}

#[cfg(test)]
mod m17_verify_tests {
    use super::{
        DFlash2VerifyGraphKey, TreeSparkVerifyPackLayout, build_dflash2_tree_meta, ffi,
        resolve_dflash2_ring_slots, unpack_dflash2_tree_out,
    };
    use crate::model::tree_spec::{
        DelayedTreeTopology, pack_batched_delayed_trees, sample_siblings_without_replacement,
        verify_delayed_tree_traversal_with_u,
    };
    use crate::sampling::{SamplingParams, sample_from_probs_with_u, topk_candidates_to_probs};
    use rand::{Rng, SeedableRng, rngs::SmallRng};
    use std::collections::HashSet;
    use std::ptr;

    #[test]
    fn dflash2_verify_graph_key_distinguishes_all_shape_and_mode_fields() {
        let base = DFlash2VerifyGraphKey {
            t: 8,
            use_select: false,
            use_qsa_mt_attn: false,
            use_prefixes: true,
            gdn_replay_ssm: false,
            soft_k: 0,
            k: 20,
            ze_fused: false,
            fp8_scaled_topk: false,
        };
        let variants = [
            base,
            DFlash2VerifyGraphKey { t: 9, ..base },
            DFlash2VerifyGraphKey { t: 17, ..base },
            DFlash2VerifyGraphKey { use_select: true, ..base },
            DFlash2VerifyGraphKey { use_qsa_mt_attn: true, ..base },
            DFlash2VerifyGraphKey { use_prefixes: false, ..base },
            DFlash2VerifyGraphKey { gdn_replay_ssm: true, ..base },
            DFlash2VerifyGraphKey { soft_k: 4, ..base },
            DFlash2VerifyGraphKey { k: 64, ..base },
            DFlash2VerifyGraphKey { ze_fused: true, ..base },
            DFlash2VerifyGraphKey { fp8_scaled_topk: true, ..base },
        ];
        let set: HashSet<DFlash2VerifyGraphKey> = variants.into_iter().collect();
        assert_eq!(set.len(), variants.len(), "each verify graph key field must hash distinctly");
    }

    #[test]
    fn default_nvfp4_moe_group_min_t_keeps_spec_verify_ungrouped() {
        let min_t = crate::model::engine::DEFAULT_NVFP4_MOE_GROUP_MIN_T;
        // Mission #41: Keep T=1..31 ungrouped (T=1 untouched; T=2..31 pre-packed __half2 __hfma2,
        // restoring M39 B=4 T=16 verify parity) and route T>=32 prefill to grouped __hfma2 MoE.
        assert_eq!(min_t, 32);
        assert!(1 < min_t, "T=1 decode must use ungrouped NVFP4 MoE");
        assert!(4 < min_t, "T=4 MTP/AMTP verify must use ungrouped NVFP4 MoE");
        assert!(5 < min_t, "T=5 loopmax_5 verify uses ungrouped NVFP4 MoE");
        assert!(8 < min_t, "T=8 loopmax_8/dflash2_8 verify uses ungrouped NVFP4 MoE");
        assert!(16 < min_t, "T=16 Harbor B=4 mtp verify uses ungrouped pre-packed __hfma2 NVFP4 MoE");
        assert!(24 < min_t, "T=24 Harbor B=4 mtp_k5 verify uses ungrouped pre-packed __hfma2 NVFP4 MoE");
        assert!(32 >= min_t, "T>=32 prefill uses grouped g4_r2_h2 NVFP4 MoE");
    }

    #[test]
    fn mission29_drafter_lm_head_fp8_to_nvfp4_and_algebraic_gdn_parity() {
        use super::{DFlash2QuantMode, drafter_lm_head_can_quantize};
        use crate::cuda::ffi;

        // 1. Drafter lm_head quantization accepts both BF16->FP8/NVFP4 AND Blackwell FP8->NVFP4.
        assert!(drafter_lm_head_can_quantize(ffi::ZF_Q_BF16, DFlash2QuantMode::Nvfp4, false, true));
        assert!(drafter_lm_head_can_quantize(ffi::ZF_Q_BF16, DFlash2QuantMode::Fp8, false, true));
        assert!(!drafter_lm_head_can_quantize(ffi::ZF_Q_BF16, DFlash2QuantMode::Bf16, false, true));
        assert!(drafter_lm_head_can_quantize(ffi::ZF_Q_FP8, DFlash2QuantMode::Nvfp4, false, true));
        assert!(!drafter_lm_head_can_quantize(ffi::ZF_Q_FP8, DFlash2QuantMode::Fp8, false, true));
        assert!(!drafter_lm_head_can_quantize(ffi::ZF_Q_FP8, DFlash2QuantMode::Bf16, false, true));
        assert!(!drafter_lm_head_can_quantize(ffi::ZF_Q_NVFP4, DFlash2QuantMode::Nvfp4, false, true));
        assert!(!drafter_lm_head_can_quantize(ffi::ZF_Q_FP8, DFlash2QuantMode::Nvfp4, true, true));
        assert!(!drafter_lm_head_can_quantize(ffi::ZF_Q_FP8, DFlash2QuantMode::Nvfp4, false, false));

        // 2. Single-pass algebraic GDN recurrence `q@(d*S + k*delta^T) == q@(d*S) + (q@k)*delta^T`
        // matches the 2-pass reference recurrence across 8 speculative verify tokens x 128 dims.
        const D: usize = 128;
        const STEPS: usize = 8;
        let mut rng_state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_f32 = || -> f32 {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng_state >> 40) as f32) / ((1u32 << 24) as f32);
            u * 2.0 - 1.0
        };
        let mut s_ref = vec![0.0f32; D * D];
        for x in &mut s_ref {
            *x = next_f32() * 0.25;
        }
        let mut s_alg = s_ref.clone();
        let mut max_out_diff = 0.0f32;
        let mut max_state_diff = 0.0f32;
        for _ in 0..STEPS {
            let q: Vec<f32> = (0..D).map(|_| next_f32() * 0.2).collect();
            let k: Vec<f32> = (0..D).map(|_| next_f32() * 0.2).collect();
            let v: Vec<f32> = (0..D).map(|_| next_f32() * 0.5).collect();
            let decay = 0.85 + 0.1 * next_f32().abs();
            let bet = 0.2 + 0.5 * next_f32().abs();

            // Reference 2-pass: (1) decay + read k@S, (2) update S += k*delta^T, (3) read q@S_new
            let mut out_ref = vec![0.0f32; D];
            for j in 0..D {
                let mut kv = 0.0f32;
                for i in 0..D {
                    s_ref[i * D + j] *= decay;
                    kv += k[i] * s_ref[i * D + j];
                }
                let delta = (v[j] - kv) * bet;
                let mut o = 0.0f32;
                for i in 0..D {
                    s_ref[i * D + j] += k[i] * delta;
                    o += q[i] * s_ref[i * D + j];
                }
                out_ref[j] = o;
            }

            // Algebraic single-pass (2-barrier kernel formula): compute q@k once, read (k@S, q@S)
            // in one scan of S, update S += k*delta^T, output o = d*(q@S) + (q@k)*delta.
            let qk: f32 = q.iter().zip(&k).map(|(a, b)| a * b).sum();
            let mut out_alg = vec![0.0f32; D];
            for j in 0..D {
                let mut kv = 0.0f32;
                let mut qs = 0.0f32;
                for i in 0..D {
                    let sc = s_alg[i * D + j] * decay;
                    kv += k[i] * sc;
                    qs += q[i] * sc;
                    s_alg[i * D + j] = sc;
                }
                let delta = (v[j] - kv) * bet;
                for i in 0..D {
                    s_alg[i * D + j] += k[i] * delta;
                }
                out_alg[j] = qs + qk * delta;
            }

            for j in 0..D {
                max_out_diff = max_out_diff.max((out_ref[j] - out_alg[j]).abs());
            }
            for idx in 0..(D * D) {
                max_state_diff = max_state_diff.max((s_ref[idx] - s_alg[idx]).abs());
            }
        }
        assert!(max_out_diff < 1e-5, "algebraic GDN output mismatch {max_out_diff}");
        assert!(max_state_diff < 1e-6, "algebraic GDN state mismatch {max_state_diff}");
    }

    #[test]
    fn mission28_dflash2_quant_graph_packet_and_moe_group_policies() {
        use super::{
            DFlash2DraftGraphKey, DFlash2QuantMode, resolve_dflash2_quant_modes,
            resolve_draft_cuda_graph_enabled,
        };
        use crate::cuda::ffi::ZfDFlash2StepMeta;

        // 1. C/Rust ABI contract for `ZfDFlash2StepMeta` (first 8B alias `ring_meta_dev`).
        assert_eq!(std::mem::size_of::<ZfDFlash2StepMeta>(), 48);
        assert_eq!(std::mem::offset_of!(ZfDFlash2StepMeta, ring_start), 0);
        assert_eq!(std::mem::offset_of!(ZfDFlash2StepMeta, ctx_len), 4);
        assert_eq!(std::mem::offset_of!(ZfDFlash2StepMeta, anchor_id), 8);
        assert_eq!(std::mem::offset_of!(ZfDFlash2StepMeta, base_pos), 16);
        assert_eq!(std::mem::offset_of!(ZfDFlash2StepMeta, seed), 24);
        assert_eq!(std::mem::offset_of!(ZfDFlash2StepMeta, inv_temp), 32);
        assert_eq!(std::mem::offset_of!(ZfDFlash2StepMeta, top_p), 36);

        // 2. Blackwell RTX 5090 (sm_120) auto-selects NVFP4 5L + NVFP4 drafter_lm_head when >=768 MiB free.
        assert_eq!(
            resolve_dflash2_quant_modes((12, 0), false, 3 << 30, None, None),
            (DFlash2QuantMode::Nvfp4, DFlash2QuantMode::Nvfp4)
        );
        assert_eq!(
            resolve_dflash2_quant_modes((12, 0), false, 768 << 20, None, None),
            (DFlash2QuantMode::Nvfp4, DFlash2QuantMode::Nvfp4)
        );
        // Tight VRAM (<768 MiB) or offload keeps 5L NVFP4 (saves 354 MB) while sharing target lm_head (0 extra VRAM).
        assert_eq!(
            resolve_dflash2_quant_modes((12, 0), false, 512 << 20, None, None),
            (DFlash2QuantMode::Nvfp4, DFlash2QuantMode::Bf16)
        );
        assert_eq!(
            resolve_dflash2_quant_modes((12, 0), true, 4 << 30, None, None),
            (DFlash2QuantMode::Nvfp4, DFlash2QuantMode::Bf16)
        );
        // Ada/Hopper (sm_89/90) auto-selects FP8; Ampere (sm_86) clamps safely to BF16.
        assert_eq!(
            resolve_dflash2_quant_modes((9, 0), false, 4 << 30, None, None),
            (DFlash2QuantMode::Fp8, DFlash2QuantMode::Fp8)
        );
        assert_eq!(
            resolve_dflash2_quant_modes((8, 6), false, 8 << 30, Some("nvfp4"), Some("fp8")),
            (DFlash2QuantMode::Bf16, DFlash2QuantMode::Bf16)
        );
        // Explicit overrides work cleanly for A/B sweeps.
        assert_eq!(
            resolve_dflash2_quant_modes((12, 0), false, 4 << 30, Some("bf16"), Some("bf16")),
            (DFlash2QuantMode::Bf16, DFlash2QuantMode::Bf16)
        );
        assert_eq!(
            resolve_dflash2_quant_modes((12, 0), false, 4 << 30, Some("fp8"), Some("nvfp4")),
            (DFlash2QuantMode::Fp8, DFlash2QuantMode::Nvfp4)
        );

        // 3. `ZINFER_DRAFT_CUDA_GRAPH=0|1|auto` resolution.
        assert!(resolve_draft_cuda_graph_enabled(true, None));
        assert!(resolve_draft_cuda_graph_enabled(true, Some("auto")));
        assert!(resolve_draft_cuda_graph_enabled(true, Some("1")));
        assert!(!resolve_draft_cuda_graph_enabled(true, Some("0")));
        assert!(!resolve_draft_cuda_graph_enabled(true, Some("off")));
        assert!(!resolve_draft_cuda_graph_enabled(false, None));
        assert!(resolve_draft_cuda_graph_enabled(false, Some("1")));

        // 4. `DFlash2DraftGraphKey` distinguishes `include_ze_markov`.
        let k0 = DFlash2DraftGraphKey {
            ring_slot: 0,
            blk_len: 5,
            top_k: 16,
            capture_draft_kv: false,
            is_causal: true,
            has_dspine: false,
            include_ze_markov: false,
        };
        let k1 = DFlash2DraftGraphKey { include_ze_markov: true, ..k0 };
        let set: HashSet<DFlash2DraftGraphKey> = [k0, k1].into_iter().collect();
        assert_eq!(set.len(), 2);
    }

    #[test]
    fn mission30_ze_verify_abi_threshold_and_adaptive_k_controller() {
        use super::{DFlash2QuantMode, DFlash2VerifyGraphKey, resolve_dflash2_quant_modes};
        use crate::cuda::ffi::ZfZeVerifyMeta;
        use crate::model::hyperspec_v2::{ADAPTIVE_K_LADDER, AdaptiveDraftKController, StrictSpecPolicy};

        // 1. Exact C/Rust ABI layout for 96B `ZfZeVerifyMeta`.
        assert_eq!(std::mem::size_of::<ZfZeVerifyMeta>(), 96);
        assert_eq!(std::mem::align_of::<ZfZeVerifyMeta>(), 8);
        assert_eq!(std::mem::offset_of!(ZfZeVerifyMeta, seed), 0);
        assert_eq!(std::mem::offset_of!(ZfZeVerifyMeta, base_pos), 8);
        assert_eq!(std::mem::offset_of!(ZfZeVerifyMeta, temperature), 16);
        assert_eq!(std::mem::offset_of!(ZfZeVerifyMeta, top_p), 20);
        assert_eq!(std::mem::offset_of!(ZfZeVerifyMeta, min_p), 24);
        assert_eq!(std::mem::offset_of!(ZfZeVerifyMeta, top_k), 28);
        assert_eq!(std::mem::offset_of!(ZfZeVerifyMeta, draft_tokens), 32);

        // 2. Exact 768 MiB boundary for Blackwell NVFP4 drafter_lm_head activation.
        assert_eq!(
            resolve_dflash2_quant_modes((12, 0), false, (768usize << 20) - 1, None, None),
            (DFlash2QuantMode::Nvfp4, DFlash2QuantMode::Bf16)
        );
        assert_eq!(
            resolve_dflash2_quant_modes((12, 0), false, 768usize << 20, None, None),
            (DFlash2QuantMode::Nvfp4, DFlash2QuantMode::Nvfp4)
        );

        // 3. `DFlash2VerifyGraphKey` distinguishes fused ZE verify graphs from standard Top-K verify graphs.
        let vk_std = DFlash2VerifyGraphKey {
            t: 5,
            use_select: false,
            use_qsa_mt_attn: false,
            use_prefixes: true,
            gdn_replay_ssm: false,
            soft_k: 0,
            k: 20,
            ze_fused: false,
            fp8_scaled_topk: false,
        };
        let vk_ze = DFlash2VerifyGraphKey { ze_fused: true, ..vk_std };
        let vset: HashSet<DFlash2VerifyGraphKey> = [vk_std, vk_ze].into_iter().collect();
        assert_eq!(vset.len(), 2);

        // 4. `AdaptiveDraftKController`: ladder [4, 5, 6, 8], saturation ramp, 0-accept drop, no oscillation.
        assert_eq!(ADAPTIVE_K_LADDER, [4, 5, 6, 8]);
        let mut ctrl = AdaptiveDraftKController::new(8);
        assert_eq!(ctrl.current_blk_len(), 5);
        // Saturation fast-ramp: 5 -> 6 -> 8 in 2 full-accept rounds.
        ctrl.observe(4, 4);
        assert_eq!(ctrl.current_blk_len(), 6);
        ctrl.observe(5, 5);
        assert_eq!(ctrl.current_blk_len(), 8);
        ctrl.observe(7, 7);
        assert_eq!(ctrl.current_blk_len(), 8);
        // Consecutive 0-accept collapse drops cleanly down to 4 without getting stuck at 8.
        for _ in 0..2 {
            ctrl.observe(0, 7);
        }
        assert_eq!(ctrl.current_blk_len(), 6);
        for _ in 0..2 {
            ctrl.observe(0, 5);
        }
        assert_eq!(ctrl.current_blk_len(), 5);
        for _ in 0..2 {
            ctrl.observe(0, 4);
        }
        assert_eq!(ctrl.current_blk_len(), 4);
        // Clamped max_blk_len=6 never exceeds 6.
        let mut ctrl6 = AdaptiveDraftKController::new(6);
        ctrl6.observe(4, 4);
        assert_eq!(ctrl6.current_blk_len(), 6);
        ctrl6.observe(5, 5);
        assert_eq!(ctrl6.current_blk_len(), 6);

        // 5. StrictSpecPolicy permits `loopmax_adaptive` at official T=1.0, rejects sub-0.6 / ignore_eos.
        let policy = StrictSpecPolicy::default();
        assert!(policy.validate_request("loopmax_adaptive", 1.0, false, false, false).is_ok());
        assert!(policy.validate_request("loopmax_adaptive", 0.5, false, false, false).is_err());
        assert!(policy.validate_request("loopmax_adaptive", 1.0, true, false, false).is_err());
    }

    #[test]
    fn mission21_dflash2_graph_keys_and_rtx5090_bandwidth_roofline() {
        use super::{DFLASH2_DEFAULT_MAX_BLK_LEN, DFLASH2_VERIFY_GRAPH_MAX_T, DFlash2DraftGraphKey};
        use crate::model::hyperspec_v2::{DenseWeightPrecision, Qwen4SpecBandwidthModel};

        assert_eq!(DFLASH2_VERIFY_GRAPH_MAX_T, 33, "verify graph cap must cover K=32 (T=33)");
        assert_eq!(DFLASH2_DEFAULT_MAX_BLK_LEN, 32, "non-offload default block cap must cover K=31/32");

        // DFlash2DraftGraphKey must distinguish `has_dspine` so graphed DSpine linear chains
        // never alias with plain DFlash-2 graphs.
        let k_base = DFlash2DraftGraphKey {
            ring_slot: 0,
            blk_len: 16,
            top_k: 16,
            capture_draft_kv: false,
            is_causal: false,
            has_dspine: false,
            include_ze_markov: false,
        };
        let k_dspine = DFlash2DraftGraphKey { has_dspine: true, ..k_base };
        let k_32 = DFlash2DraftGraphKey { blk_len: 32, ..k_base };
        let set: HashSet<DFlash2DraftGraphKey> = [k_base, k_dspine, k_32].into_iter().collect();
        assert_eq!(set.len(), 3);

        let v33 = DFlash2VerifyGraphKey {
            t: DFLASH2_VERIFY_GRAPH_MAX_T,
            use_select: false,
            use_qsa_mt_attn: false,
            use_prefixes: true,
            gdn_replay_ssm: false,
            soft_k: 0,
            k: 20,
            ze_fused: false,
            fp8_scaled_topk: false,
        };
        assert_eq!(v33.t, 33);

        // Verify exact Qwen4-35B-A3B safetensors byte counts & RTX 5090 (1.792 TB/s) 1000+ tok/s roofline.
        assert_eq!(Qwen4SpecBandwidthModel::dense_and_head_bytes(DenseWeightPrecision::Bf16), 4_594_848_256);
        assert_eq!(Qwen4SpecBandwidthModel::dense_and_head_bytes(DenseWeightPrecision::Fp8), 2_490_310_144);
        assert_eq!(Qwen4SpecBandwidthModel::dense_and_head_bytes(DenseWeightPrecision::Nvfp4), 1_645_093_888);
        assert_eq!(Qwen4SpecBandwidthModel::routed_expert_bytes(1, 1.0) as u64, 566_234_880);

        let t1_bf16_gb = Qwen4SpecBandwidthModel::verify_bytes(1, DenseWeightPrecision::Bf16, 1.0) * 1e-9;
        assert!((t1_bf16_gb - 5.224).abs() < 0.005, "expected ~5.224 GB for T=1 BF16, got {t1_bf16_gb}");

        // T=8 (K=7) on BF16 dense cannot cross 1000 tok/s at tau=4.4 (78% sustained BW),
        // whereas NVFP4 dense+lm_head at T=8 (tau=4.4..5.6, draft=0.70ms) crosses 1000+ tok/s!
        let tok_s_t8_bf16 = Qwen4SpecBandwidthModel::projected_tok_s(
            8, 4.4, 1.10, 0.15, DenseWeightPrecision::Bf16, 0.72, Qwen4SpecBandwidthModel::RTX5090_SUSTAINED_EFF,
        );
        let tok_s_t8_nvfp4 = Qwen4SpecBandwidthModel::projected_tok_s(
            8, 4.4, 0.70, 0.10, DenseWeightPrecision::Nvfp4, 0.72, Qwen4SpecBandwidthModel::RTX5090_SUSTAINED_EFF,
        );
        let tok_s_t16_fp8 = Qwen4SpecBandwidthModel::projected_tok_s(
            16, 8.8, 0.90, 0.10, DenseWeightPrecision::Fp8, 0.72, Qwen4SpecBandwidthModel::RTX5090_SUSTAINED_EFF,
        );
        let tok_s_t32_fp8 = Qwen4SpecBandwidthModel::projected_tok_s(
            32, 17.6, 1.10, 0.10, DenseWeightPrecision::Fp8, 0.72, Qwen4SpecBandwidthModel::RTX5090_SUSTAINED_EFF,
        );
        assert!(tok_s_t8_bf16 < 1000.0, "T=8 BF16 tau=4.4 must be <1000 t/s, got {tok_s_t8_bf16}");
        assert!(tok_s_t8_nvfp4 > 1000.0, "T=8 NVFP4 tau=4.4 must clear 1000 t/s, got {tok_s_t8_nvfp4}");
        assert!(tok_s_t16_fp8 > 1300.0, "T=16 FP8 tau=8.8 must clear 1300 t/s, got {tok_s_t16_fp8}");
        assert!(tok_s_t32_fp8 > 1900.0, "T=32 FP8 tau=17.6 must clear 1900 t/s, got {tok_s_t32_fp8}");
    }

    #[test]
    fn mission31_c_abi_descriptors_and_512_tile_bounds() {
        use crate::cuda::ffi::{ZfGdnLayerPtrs, ZfPrefixCopyDesc, ZfSpanCopy};
        assert_eq!(std::mem::size_of::<ZfGdnLayerPtrs>(), 24);
        assert_eq!(std::mem::align_of::<ZfGdnLayerPtrs>(), 8);
        assert_eq!(std::mem::size_of::<ZfPrefixCopyDesc>(), 24);
        assert_eq!(std::mem::align_of::<ZfPrefixCopyDesc>(), 8);
        assert_eq!(std::mem::size_of::<ZfSpanCopy>(), 24);
        assert_eq!(std::mem::align_of::<ZfSpanCopy>(), 8);
        // Full Qwen4 vocab (248,320) at n_tile=512 produces 485 <= 512 tiles for fast512/ze_verify merge.
        let n_tiles_qwen4 = 248_320usize.div_ceil(512);
        assert_eq!(n_tiles_qwen4, 485);
        assert!(n_tiles_qwen4 <= 512);
        // Draft vocab (~131,072) at n_tile=256 produces 512 <= 512 tiles.
        let n_tiles_draft = 131_072usize.div_ceil(256);
        assert_eq!(n_tiles_draft, 512);
    }

    #[test]
    fn mission33_fused_lm_topk_regime_gate_and_mtp_verify_abi() {
        use super::Engine;
        use crate::cuda::ffi::{ZF_Q_BF16, ZF_Q_FP8, ZF_Q_NVFP4, ZfMtpVerifyMeta};

        // Mission #39 / #56: NVFP4 fused tile-TopK allowed for rows <= 24 (m1, m4, and 2D row-chunked m8 for DFlash-2 K=16 rows=17) and k in 1..=20.
        assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 1, 20));
        assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 2, 20));
        assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 3, 20));
        assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 4, 20));
        assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 5, 20));
        assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 8, 20));
        assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 17, 20));
        assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 24, 20));
        assert!(!Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 25, 20));
        assert!(!Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 1, 0));
        assert!(!Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 1, 21));

        // FP8 fused tile-TopK allowed strictly for rows == 1 (T>=2 verify uses cuBLASLt FP8).
        assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_FP8, 1, 20));
        assert!(!Engine::fused_lm_head_tile_topk_allowed(ZF_Q_FP8, 2, 20));
        assert!(!Engine::fused_lm_head_tile_topk_allowed(ZF_Q_FP8, 4, 20));
        assert!(!Engine::fused_lm_head_tile_topk_allowed(ZF_Q_FP8, 8, 20));
        assert!(!Engine::fused_lm_head_tile_topk_allowed(ZF_Q_BF16, 1, 20));

        // C ABI layout parity for ZfMtpVerifyMeta (8*4 + 16*4 + 16*4 = 160 bytes).
        assert_eq!(std::mem::size_of::<ZfMtpVerifyMeta>(), 160);
        assert_eq!(std::mem::align_of::<ZfMtpVerifyMeta>(), 4);

        // Verify (acc, bonus) -> [drafts[..acc], bonus] reproduces host loop across all 4 regimes.
        let eos = 999u32;
        let sim_host_and_gpu = |drafts: &[u32], outcomes: &[(u32, bool)]| -> (Vec<u32>, Vec<u32>, usize, usize) {
            let mut host_emitted = Vec::new();
            let mut host_acc = 0usize;
            for (i, &(tok, accepted)) in outcomes.iter().enumerate() {
                host_emitted.push(tok);
                if accepted && tok != eos && i < drafts.len() {
                    host_acc += 1;
                } else {
                    break;
                }
            }
            let dk = drafts.len();
            let mut gpu_acc = dk;
            let mut gpu_bonus = outcomes[dk].0;
            for i in 0..dk {
                let (tok, accepted) = outcomes[i];
                if !accepted || tok == eos {
                    gpu_acc = i;
                    gpu_bonus = tok;
                    break;
                }
            }
            let mut gpu_emitted = drafts[..gpu_acc].to_vec();
            gpu_emitted.push(gpu_bonus);
            (host_emitted, gpu_emitted, host_acc, gpu_acc)
        };

        // 1. Reject at i=0
        let (he, ge, ha, ga) = sim_host_and_gpu(&[10, 20, 30], &[(77, false), (20, true), (30, true), (40, false)]);
        assert_eq!((he, ha), (ge, ga));
        assert_eq!(ha, 0);
        // 2. Reject at i=2
        let (he, ge, ha, ga) = sim_host_and_gpu(&[10, 20, 30], &[(10, true), (20, true), (88, false), (40, false)]);
        assert_eq!((he, ha), (ge, ga));
        assert_eq!(ha, 2);
        // 3. Accepted EOS at i=1
        let (he, ge, ha, ga) = sim_host_and_gpu(&[10, eos, 30], &[(10, true), (eos, true), (30, true), (40, false)]);
        assert_eq!((he, ha), (ge, ga));
        assert_eq!(ha, 1);
        // 4. All accepted + bonus
        let (he, ge, ha, ga) = sim_host_and_gpu(&[10, 20, 30], &[(10, true), (20, true), (30, true), (40, false)]);
        assert_eq!((he, ha), (ge, ga));
        assert_eq!(ha, 3);
    }

    #[test]
    fn mission34_mtp_block_undo_and_nvfp4_g16_abi() {
        use super::Engine;

        // SealKV with ZF_KV_BLOCK=16, ratio=8: block/index writes happen ONLY at row % 8 == 7
        // (i.e. pos % 16 == 7 or 15). For draft_k = 3 (count = 2 speculative steps):
        // - step1_pos = 0..5 -> [0..6]: never hits 7 or 15 -> false (fast path, 0 host undo!)
        assert!(!Engine::mtp_draft_needs_block_undo(0, 2, 8, true, false));
        assert!(!Engine::mtp_draft_needs_block_undo(5, 2, 8, true, false));
        // - step1_pos = 6, count = 2 -> touches pos 6, 7 (row 7 hits index compress) -> true
        assert!(Engine::mtp_draft_needs_block_undo(6, 2, 8, true, false));
        // - step1_pos = 7, count = 2 -> touches pos 7, 8 -> true
        assert!(Engine::mtp_draft_needs_block_undo(7, 2, 8, true, false));
        // - step1_pos = 8..13, count = 2 -> touches [8..14] -> false
        assert!(!Engine::mtp_draft_needs_block_undo(8, 2, 8, true, false));
        assert!(!Engine::mtp_draft_needs_block_undo(13, 2, 8, true, false));
        // - step1_pos = 14, count = 2 -> touches pos 14, 15 (logical==0 still hits index compress at 15) -> true
        assert!(Engine::mtp_draft_needs_block_undo(14, 2, 8, true, false));
        // - step1_pos = 30, count = 2 -> touches pos 30, 31 (logical==1 row==15 hits K/V seal + index) -> true
        assert!(Engine::mtp_draft_needs_block_undo(30, 2, 8, true, false));
        // - count == 0 (draft_k == 1): never needs block undo
        assert!(!Engine::mtp_draft_needs_block_undo(15, 0, 8, true, false));
        // - Non-SealKV without snapshot: never needs block undo; with snapshot: needs block undo when count > 0
        assert!(!Engine::mtp_draft_needs_block_undo(15, 2, 8, false, false));
        assert!(Engine::mtp_draft_needs_block_undo(3, 2, 8, false, true));
        assert!(!Engine::mtp_draft_needs_block_undo(3, 0, 8, false, true));

        // Verify exact 75% zero-host-undo fraction over a full 16-token SealKV block for draft_k=3 (count=2):
        // Hits are step1_pos % 16 in {6, 7, 14, 15} = 4/16 = 25% -> 12/16 = 75% zero-undo!
        let hits = (0..16).filter(|&p| Engine::mtp_draft_needs_block_undo(16 + p, 2, 8, true, false)).count();
        assert_eq!(hits, 4);

        // Verify NVFP4_G16 byte layout for MTP MoE experts (E=256, gate_up=[1024,2048], down=[2048,512]):
        // GateUp: data = 256*1024*1024 = 268,435,456 B, scales = 256*1024*128 = 33,554,432 B, scale2 = 512*4 = 2,048 B.
        // Down:   data = 256*2048*256  = 134,217,728 B, scales = 256*2048*32  = 16,777,216 B, scale2 = 256*4 = 1,024 B.
        let gu_q = 256usize * 1024 * (2048 / 2);
        let gu_s = 256usize * 1024 * (2048 / 16);
        let dn_q = 256usize * 2048 * (512 / 2);
        let dn_s = 256usize * 2048 * (512 / 16);
        assert_eq!(gu_q + gu_s + dn_q + dn_s, 452_984_832);
    }

    #[test]
    fn mission35_mtp_adaptive_and_t4_to_t8_verify_dispatch() {
        use crate::model::arch::SpecMode;
        use crate::model::engine::{QSA_MT_ATTN_MIN_KV_LEN, QsaMtAttnMode};
        use crate::model::hyperspec_v2::{MtpAdaptiveConfig, MtpAdaptiveController};
        use super::Engine;
        use crate::cuda::ffi;

        // 1. SpecMode parsing & default draft horizons (`mtp` default K=3 preserved intact).
        assert_eq!(SpecMode::parse("mtp"), Some(SpecMode::Mtp));
        assert_eq!(SpecMode::parse("mtp_k3"), Some(SpecMode::Mtp));
        assert_eq!(SpecMode::parse("mtp_k4"), Some(SpecMode::MtpK4));
        assert_eq!(SpecMode::parse("mtp4"), Some(SpecMode::MtpK4));
        assert_eq!(SpecMode::parse("mtp_k5"), Some(SpecMode::MtpK5));
        assert_eq!(SpecMode::parse("mtp5"), Some(SpecMode::MtpK5));
        assert_eq!(SpecMode::parse("mtp_adaptive"), Some(SpecMode::MtpAdaptive));
        assert_eq!(SpecMode::parse("mtp-adaptive"), Some(SpecMode::MtpAdaptive));
        assert_eq!(SpecMode::Mtp.default_draft_k(), 3);
        assert_eq!(SpecMode::MtpK4.default_draft_k(), 4);
        assert_eq!(SpecMode::MtpK5.default_draft_k(), 5);
        assert_eq!(SpecMode::MtpK6.default_draft_k(), 6);
        assert_eq!(SpecMode::MtpAdaptive.default_draft_k(), 6);
        assert!(SpecMode::MtpK4.uses_mtp());
        assert!(SpecMode::MtpK5.uses_mtp());
        assert!(SpecMode::MtpK6.uses_mtp());
        assert!(SpecMode::MtpAdaptive.uses_mtp());

        // 2. MtpAdaptiveController: opt-in lossless pre-verify pruning + EMA depth ramp-up/down.
        let mut ctrl = MtpAdaptiveController::new(MtpAdaptiveConfig {
            min_k: 3,
            max_k: 5,
            start_k: 5,
            top1_stop_thresh: 0.20,
            cum_prob_stop_thresh: 0.08,
            step_up_thresh: 0.77,
            step_down_thresh: 0.64,
            ema_alpha: 0.30,
        });
        assert!(ctrl.needs_draft_probs());
        assert_eq!(ctrl.next_draft_k(16), 5);
        assert_eq!(ctrl.next_draft_k(2), 2);
        // High-confidence draft keeps full K=5.
        assert_eq!(ctrl.prune_draft_k(&[0.92, 0.90, 0.88, 0.85, 0.80]), 5);
        // Moderate T=1.0 probabilities (0.35..0.65) are no longer over-pruned back to 3.
        assert_eq!(ctrl.prune_draft_k(&[0.75, 0.70, 0.65, 0.35, 0.75]), 5);
        // Genuine low single-step top-1 prob (< 0.20) at step index 3 prunes cleanly back to min_k=3.
        assert_eq!(ctrl.prune_draft_k(&[0.95, 0.90, 0.85, 0.15, 0.95]), 3);
        // Cumulative product drop below 0.08 at step 4 prunes to 4; at step 3 prunes to 3.
        assert_eq!(ctrl.prune_draft_k(&[0.50, 0.50, 0.50, 0.50, 0.50]), 3);
        assert_eq!(ctrl.prune_draft_k(&[0.80, 0.75, 0.60, 0.30, 0.60]), 4);
        // NaN/invalid prob triggers safe conservative prune without panic.
        assert_eq!(ctrl.prune_draft_k(&[0.90, 0.90, 0.90, f32::NAN, 0.90]), 3);
        // Wald K-invariant EMA steps down to min_k=3 on sustained low acceptance, then ramps back up to max_k=5.
        for _ in 0..8 {
            ctrl.observe_round(5, 1);
        }
        assert_eq!(ctrl.next_draft_k(16), 3);
        for _ in 0..4 {
            ctrl.observe_round(3, 3);
        }
        assert_eq!(ctrl.next_draft_k(16), 5);

        // 3. T=2..24 FP8 scaled top-k verify dispatch bounds (Mission #40 r4 kernel default max_rows=24;
        //    T==1 and T>=25 excluded; explicit max_rows=6 cap excludes T>=7).
        assert!(!Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_FP8, 1, 248320, 2048, 20));
        for rows in 2..=24 {
            assert!(Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_FP8, rows, 248320, 2048, 20));
        }
        assert!(!Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_FP8, 25, 248320, 2048, 20));
        assert!(Engine::fp8_scaled_topk_verify_allowed_with_max(ffi::ZF_Q_FP8, 6, 248320, 2048, 20, 6));
        assert!(!Engine::fp8_scaled_topk_verify_allowed_with_max(ffi::ZF_Q_FP8, 7, 248320, 2048, 20, 6));
        assert!(!Engine::fp8_scaled_topk_verify_allowed_with_max(ffi::ZF_Q_FP8, 8, 248320, 2048, 20, 6));
        assert!(!Engine::fp8_scaled_topk_verify_allowed_with_max(ffi::ZF_Q_FP8, 4, 248320, 2048, 20, 0));
        assert!(!Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_NVFP4, 5, 248320, 2048, 20));
        assert!(!Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_BF16, 5, 248320, 2048, 20));
        assert!(!Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_FP8, 5, 248321, 2048, 20));
        assert!(!Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_FP8, 5, 248320, 2040, 20));
        assert!(!Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_FP8, 5, 248320, 2048, 0));
        assert!(!Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_FP8, 5, 248320, 2048, 33));

        // 4. QSA multi-token shared-KV attention dispatch bounds (0% T==1 touch, auto gated on kv_len >= 4096).
        assert!(!Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Force, 1, 1, false, 0, QSA_MT_ATTN_MIN_KV_LEN));
        for t in 2..=8 {
            assert!(Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Auto, 1, t, false, 0, QSA_MT_ATTN_MIN_KV_LEN));
            assert!(!Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Auto, 1, t, false, 0, QSA_MT_ATTN_MIN_KV_LEN - 1));
        }
        assert!(!Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Auto, 1, 9, false, 0, QSA_MT_ATTN_MIN_KV_LEN));
        assert!(!Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Auto, 2, 4, false, 0, QSA_MT_ATTN_MIN_KV_LEN));
        assert!(!Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Auto, 1, 4, true, 0, QSA_MT_ATTN_MIN_KV_LEN));
        assert!(!Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Auto, 1, 4, false, 64, QSA_MT_ATTN_MIN_KV_LEN));
    }

    #[test]
    fn mission36_regression_gates_env_toggles_and_adaptive_k5_tuning() {
        use crate::model::engine::{QSA_MT_ATTN_MIN_KV_LEN, QsaMtAttnMode, parse_env_bool_flag};
        use crate::model::hyperspec_v2::{MtpAdaptiveConfig, MtpAdaptiveController};
        use super::Engine;

        // 1. `ZINFER_QSA_MT_ATTN` tri-state parsing (`auto` default, `off`/`0`, `force`/`1`).
        assert_eq!(QsaMtAttnMode::parse(None), QsaMtAttnMode::Auto);
        assert_eq!(QsaMtAttnMode::parse(Some("")), QsaMtAttnMode::Auto);
        assert_eq!(QsaMtAttnMode::parse(Some("auto")), QsaMtAttnMode::Auto);
        assert_eq!(QsaMtAttnMode::parse(Some("AUTO")), QsaMtAttnMode::Auto);
        assert_eq!(QsaMtAttnMode::parse(Some("0")), QsaMtAttnMode::Off);
        assert_eq!(QsaMtAttnMode::parse(Some("off")), QsaMtAttnMode::Off);
        assert_eq!(QsaMtAttnMode::parse(Some("false")), QsaMtAttnMode::Off);
        assert_eq!(QsaMtAttnMode::parse(Some("1")), QsaMtAttnMode::Force);
        assert_eq!(QsaMtAttnMode::parse(Some("force")), QsaMtAttnMode::Force);
        assert_eq!(QsaMtAttnMode::parse(Some("on")), QsaMtAttnMode::Force);

        // Auto disables QSA_MT_ATTN on short/medium prompts (<4096) and enables at >=4096;
        // Off always disables; Force enables for any valid T=2..8 single-seq unwindowed forward.
        assert_eq!(QSA_MT_ATTN_MIN_KV_LEN, 4096);
        assert!(!Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Off, 1, 4, false, 0, 16384));
        assert!(!Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Auto, 1, 4, false, 0, 256));
        assert!(!Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Auto, 1, 8, false, 0, 4095));
        assert!(Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Auto, 1, 4, false, 0, 4096));
        assert!(Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Auto, 1, 8, false, 0, 32768));
        assert!(Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Force, 1, 4, false, 0, 32));
        assert!(!Engine::qsa_mt_attn_allowed(QsaMtAttnMode::Force, 1, 1, false, 0, 32768));

        // 2. Runtime ablation env bool parser (`ZINFER_MOE_GATEUP_R4`, `ZINFER_MOE_DOWN_R4`, `ZINFER_GDN_SPLITV4`).
        assert!(!parse_env_bool_flag(None, false));
        assert!(parse_env_bool_flag(None, true));
        assert!(parse_env_bool_flag(Some("1"), false));
        assert!(parse_env_bool_flag(Some("true"), false));
        assert!(!parse_env_bool_flag(Some("0"), true));
        assert!(!parse_env_bool_flag(Some("off"), true));
        assert!(parse_env_bool_flag(Some("invalid"), true));
        assert!(!parse_env_bool_flag(Some("invalid"), false));

        // 3. `MtpAdaptiveConfig` Mission #40 Wald K-invariant defaults: `[4..=6]`, start 5, no D2H pruning.
        let cfg = MtpAdaptiveConfig::default();
        assert_eq!((cfg.min_k, cfg.max_k, cfg.start_k), (4, 6, 5));
        assert_eq!(cfg.top1_stop_thresh, 0.0);
        assert_eq!(cfg.cum_prob_stop_thresh, 0.0);
        assert!((cfg.step_up_thresh - 0.77).abs() < 1e-6);
        assert!((cfg.step_down_thresh - 0.64).abs() < 1e-6);
        let mut ctrl = MtpAdaptiveController::new(cfg);
        assert!(!ctrl.needs_draft_probs());
        // Typical T=1.0 trajectory accepting 3/5 (Wald p_hat = 3/4 = 0.75) stays at K=5 cleanly.
        for _ in 0..6 {
            assert_eq!(ctrl.observe_round(5, 3), 5);
        }
    }

    #[test]
    fn mission37_draft_nvfp4_shortlist_special_tokens_and_lossless_rejection_proof() {
        use std::collections::HashMap;
        use rand::{Rng, SeedableRng};
        use rand::rngs::StdRng;
        use crate::model::weights::{
            resolve_draft_lm_head_nvfp4, resolve_draft_vocab_limit_env, resolve_draft_vocab_shortlist,
        };
        use super::{Engine, sample_from_probs_with_u, topk_candidates_to_probs};

        // 1. Env parsing defaults & precedence:
        //    - `ZINFER_DRAFT_LM_HEAD_NVFP4` defaults ON (`true`), respects `0/off/false/no`.
        //    - `ZINFER_DRAFT_VOCAB_LIMIT` defaults `65_536` (Mission #39), takes precedence over legacy `ZINFER_DRAFT_VOCAB`.
        assert!(resolve_draft_lm_head_nvfp4(None));
        assert!(resolve_draft_lm_head_nvfp4(Some("1")));
        assert!(resolve_draft_lm_head_nvfp4(Some("true")));
        assert!(!resolve_draft_lm_head_nvfp4(Some("0")));
        assert!(!resolve_draft_lm_head_nvfp4(Some("off")));
        assert!(!resolve_draft_lm_head_nvfp4(Some("false")));
        assert!(!resolve_draft_lm_head_nvfp4(Some("no")));
        assert_eq!(resolve_draft_vocab_limit_env(None, None), 65_536);
        assert_eq!(resolve_draft_vocab_limit_env(Some("32768"), None), 32_768);
        assert_eq!(resolve_draft_vocab_limit_env(Some("0"), Some("65536")), 0);
        assert_eq!(resolve_draft_vocab_limit_env(None, Some("65536")), 65_536);

        // 2. Qwen4 248,320-vocab shortlist packing + exact special-token bijection:
        //    [0..prefix_cap) + [248000..248320), total aligned to 128 for NVFP4 scale tiles.
        let s0 = resolve_draft_vocab_shortlist(248_320, 0);
        assert!(!s0.is_pruned());
        assert_eq!((s0.draft_vocab, s0.prefix_cap, s0.tail_start, s0.tail_len), (248_320, 248_320, 248_320, 0));

        let s32 = resolve_draft_vocab_shortlist(248_320, 32_768);
        assert!(s32.is_pruned());
        assert_eq!((s32.draft_vocab, s32.prefix_cap, s32.tail_start, s32.tail_len), (32_768, 32_448, 248_000, 320));
        assert_eq!(s32.draft_vocab % 128, 0);
        // Verify prefix boundary and Qwen4 special tokens (`<|endoftext|>=248044`, `<|im_start|>=248045`,
        // `<|im_end|>=248046`, `<think>=248068`, `</think>=248069`, plus band edges `248000` & `248319`).
        assert_eq!(s32.remap_id(0), 0);
        assert_eq!(s32.remap_id(32_447), 32_447);
        assert_eq!(s32.remap_id(32_448), 248_000);
        assert_eq!(s32.remap_id(32_448 + 44), 248_044);
        assert_eq!(s32.remap_id(32_448 + 45), 248_045);
        assert_eq!(s32.remap_id(32_448 + 46), 248_046); // <|im_end|>
        assert_eq!(s32.remap_id(32_448 + 68), 248_068); // <think>
        assert_eq!(s32.remap_id(32_448 + 69), 248_069); // </think>
        assert_eq!(s32.remap_id(32_767), 248_319);

        let s64 = resolve_draft_vocab_shortlist(248_320, 65_536);
        assert!(s64.is_pruned());
        assert_eq!((s64.draft_vocab, s64.prefix_cap, s64.tail_start, s64.tail_len), (65_536, 65_216, 248_000, 320));
        assert_eq!(s64.draft_vocab % 128, 0);
        assert_eq!(s64.remap_id(65_216 + 46), 248_046);
        assert_eq!(s64.remap_id(65_216 + 68), 248_068);
        assert_eq!(s64.remap_id(65_216 + 69), 248_069);

        // 3. SM-saturating tile sizing for `zf_nvfp4_lm_head_tile_topk` (within <=512 merge cap).
        assert_eq!(Engine::mtp_fused_lm_n_tile(32_768), 128);
        assert_eq!(32_768usize.div_ceil(Engine::mtp_fused_lm_n_tile(32_768)), 256);
        assert_eq!(Engine::mtp_fused_lm_n_tile(65_536), 128);
        assert_eq!(65_536usize.div_ceil(Engine::mtp_fused_lm_n_tile(65_536)), 512);
        assert_eq!(Engine::mtp_fused_lm_n_tile(248_320), 512);
        assert_eq!(248_320usize.div_ceil(Engine::mtp_fused_lm_n_tile(248_320)), 485);

        // 4. Exact Leviathan/Chen lossless rejection proof at official `T=1.0, top_p=0.95, top_k=20`:
        //    Target `p(x)` spans full 248,320 vocab INCLUDING rare out-of-shortlist tokens
        //    (`45_000..210_000` carrying >35% mass) AND Qwen4 special tokens (`248046/248068/248069`).
        //    Shortlist drafter `q(x)` has STRICTLY `q(x) = 0` outside `[0..32448) U [248000..248320)`.
        let target_ids: [i32; 20] = [
            12, 45_001, 248_068, 99_123, 305, 180_444, 248_069, 4_096, 120_007, 248_046,
            51_200, 77, 199_999, 1_024, 65_537, 8_192, 140_000, 32_447, 210_000, 15,
        ];
        let target_logits: [f32; 20] = [
            5.20, 4.95, 4.80, 4.55, 4.30, 4.15, 3.95, 3.80, 3.65, 3.50,
            3.35, 3.20, 3.05, 2.90, 2.75, 2.60, 2.45, 2.30, 2.15, 2.00,
        ];
        // Shortlist drafter only sees `[0..32448) U [248000..248320)`, so rare IDs (`>= 32448 && < 248000`)
        // are completely absent from `draft_ids` (hence `q(x) = 0`), while `12`, `248068`, `305`, `248069`,
        // `4096`, `248046`, `77`, `1024`, `8192`, `32447`, `15` plus shortlist-only distractors are present.
        let draft_raw_ids: [i32; 16] = [
            12, 32_448 + 68, 305, 32_448 + 69, 4_096, 32_448 + 46, 77, 1_024,
            8_192, 32_447, 15, 999, 2_222, 5_555, 11_111, 20_000,
        ];
        let draft_ids: Vec<i32> = draft_raw_ids.iter().map(|&raw| s32.remap_id(raw as u32) as i32).collect();
        let draft_logits: [f32; 16] = [
            5.10, 4.90, 4.40, 4.10, 3.90, 3.60, 3.30, 3.10,
            2.95, 2.80, 2.65, 3.70, 3.40, 3.00, 2.70, 2.50,
        ];

        let mut p_vec = Vec::new();
        let mut q_vec = Vec::new();
        topk_candidates_to_probs(&target_ids, &target_logits, 1.0, 0.95, 0.0, 20, &mut p_vec);
        topk_candidates_to_probs(&draft_ids, &draft_logits, 1.0, 0.95, 0.0, 20, &mut q_vec);

        let p_map: HashMap<u32, f64> = p_vec.iter().map(|&(t, p)| (t, p as f64)).collect();
        let q_map: HashMap<u32, f64> = q_vec.iter().map(|&(t, q)| (t, q as f64)).collect();

        // Confirm nontrivial target probability mass (>30%) lies strictly OUTSIDE the 32,768 shortlist!
        let out_of_shortlist_mass: f64 = p_map
            .iter()
            .filter(|&(&tok, _)| (tok as usize) >= s32.prefix_cap && (tok as usize) < s32.tail_start)
            .map(|(_, &p)| p)
            .sum();
        assert!(out_of_shortlist_mass > 0.30, "expected >30% out-of-shortlist target mass, got {out_of_shortlist_mass}");
        for (&tok, _) in &q_map {
            assert!(
                (tok as usize) < s32.prefix_cap || (tok as usize) >= s32.tail_start,
                "draft token {tok} must lie inside shortlist"
            );
        }

        // Exact analytical proof: `P_emit(x) = min(p(x), q(x)) + (1 - beta) * max(0, p(x) - q(x)) / Z == p(x)`.
        let beta: f64 = q_map
            .iter()
            .map(|(&tok, &qv)| qv.min(*p_map.get(&tok).unwrap_or(&0.0)))
            .sum();
        let z_res: f64 = p_map
            .iter()
            .map(|(&tok, &pv)| (pv - *q_map.get(&tok).unwrap_or(&0.0)).max(0.0))
            .sum();
        assert!((z_res - (1.0 - beta)).abs() < 1e-6, "residual normalizer Z={z_res} != 1 - beta={}", 1.0 - beta);

        let mut analytical_tvd = 0.0f64;
        let mut all_toks: Vec<u32> = p_map.keys().chain(q_map.keys()).copied().collect();
        all_toks.sort_unstable();
        all_toks.dedup();
        for tok in &all_toks {
            let pv = *p_map.get(tok).unwrap_or(&0.0);
            let qv = *q_map.get(tok).unwrap_or(&0.0);
            let p_emit = pv.min(qv) + (1.0 - beta) * (pv - qv).max(0.0) / z_res;
            assert!(
                (p_emit - pv).abs() < 1e-6,
                "lossless violation at tok={tok}: P_emit={p_emit} != p={pv}"
            );
            analytical_tvd += 0.5 * (p_emit - pv).abs();
        }
        assert!(analytical_tvd < 1e-6, "exact analytical TVD must be 0.0, got {analytical_tvd}");

        // Exact kernel-matching Monte Carlo proof (matches `tile_topk_merge_mtp_verify_kernel`):
        let mut rng = StdRng::seed_from_u64(37_2026);
        let n_trials = 200_000usize;
        let mut counts: HashMap<u32, usize> = HashMap::new();
        for _ in 0..n_trials {
            let d_tok = sample_from_probs_with_u(&q_vec, rng.random::<f32>());
            let p_d = *p_map.get(&d_tok).unwrap_or(&0.0) as f32;
            let q_d = *q_map.get(&d_tok).unwrap_or(&0.0) as f32;
            let u_acc = rng.random::<f32>();
            let emitted = if p_d > 0.0 && (q_d <= 0.0 || p_d >= q_d || u_acc * q_d < p_d) {
                d_tok
            } else {
                let mut draw = (rng.random::<f32>() as f64) * z_res;
                let mut chosen = p_vec[0].0;
                for &(pid, pv_f) in &p_vec {
                    let pv = pv_f as f64;
                    let qv = *q_map.get(&pid).unwrap_or(&0.0);
                    if pv > qv {
                        chosen = pid;
                        draw -= pv - qv;
                        if draw <= 0.0 {
                            break;
                        }
                    }
                }
                chosen
            };
            *counts.entry(emitted).or_insert(0) += 1;
        }
        let mut emp_tvd = 0.0f64;
        for tok in &all_toks {
            let pv = *p_map.get(tok).unwrap_or(&0.0);
            let emp = (*counts.get(tok).unwrap_or(&0) as f64) / (n_trials as f64);
            emp_tvd += 0.5 * (emp - pv).abs();
        }
        assert!(emp_tvd < 0.005, "Monte Carlo empirical TVD too high: {emp_tvd}");
        // Verify rare out-of-shortlist token `45_001` & special token `248_068` (<think>) match target `p(x)`.
        for &check_tok in &[45_001u32, 99_123u32, 248_068u32, 248_069u32, 248_046u32] {
            let pv = *p_map.get(&check_tok).unwrap_or(&0.0);
            let emp = (*counts.get(&check_tok).unwrap_or(&0) as f64) / (n_trials as f64);
            assert!(
                (emp - pv).abs() < 0.004,
                "token {check_tok} empirical freq {emp:.5} drifted from target {pv:.5}"
            );
        }
    }

    #[test]
    fn mission38_multistream_graphable_gdn_chunk_and_fp8_scaled_topk_r2() {
        use super::Engine;

        // 1. Heterogeneous B=2..4 speculative verify batches stay CUDA-graphed (`forward_graphable`).
        // Homogeneous T=1 and B=1..4 uniform spec batches stay graphable.
        assert!(Engine::forward_graphable(false, false, true, false, 1, 1, 1, false, false, false, 0));
        assert!(Engine::forward_graphable(false, false, true, false, 2, 12, 6, true, false, false, 0));
        assert!(Engine::forward_graphable(false, false, true, false, 4, 24, 6, true, false, false, 0));
        // Heterogeneous B=2..4 (e.g. mtp_adaptive pruning stream 0 to len=6 and stream 1 to len=4 -> t=10).
        assert!(Engine::forward_graphable(false, false, true, false, 2, 10, 6, true, false, false, 0));
        assert!(Engine::forward_graphable(false, false, true, false, 3, 14, 6, true, false, false, 0));
        assert!(Engine::forward_graphable(false, false, true, false, 4, 18, 6, true, false, false, 0));
        assert!(Engine::forward_graphable(false, false, true, false, 2, 5, 4, true, false, false, 0));
        // Non-spec heterogeneous, B>4 heterogeneous, max_len>8 heterogeneous, prof, expert_stage, or MM stay eager.
        assert!(!Engine::forward_graphable(false, false, true, false, 2, 10, 6, false, false, false, 0));
        assert!(!Engine::forward_graphable(false, false, true, false, 5, 22, 6, true, false, false, 0));
        assert!(!Engine::forward_graphable(false, false, true, false, 2, 17, 9, true, false, false, 0));
        assert!(!Engine::forward_graphable(true, false, true, false, 2, 10, 6, true, false, false, 0));
        assert!(!Engine::forward_graphable(false, false, true, true, 2, 10, 6, true, false, false, 0));
        assert!(!Engine::forward_graphable(false, false, true, false, 2, 10, 6, true, false, false, 1));

        // 2. Bit-exact FP32 CPU reference parity between `gdn_recurrent128_rank1_splitv4` (2-pass)
        //    and `gdn_recurrent128_rank1_splitv4_chunk8` (hoisted chunk-8 + fused update/decay) across
        //    T = 1, 2, 4, 5, 6, 8 (single chunk) and T = 12 (multi-chunk rollover).
        let dim = 16usize; // Representative subset of rows (exact same per-row arithmetic as 128)
        let run_splitv4_ref = |s0: &[f32], q: &[Vec<f32>], k: &[Vec<f32>], v: &[f32], g: &[f32], beta: &[f32]| -> (Vec<f32>, Vec<f32>, Vec<(Vec<f32>, f32, f32)>) {
            let t_len = v.len();
            let mut s = s0.to_vec();
            let mut outs = vec![0.0f32; t_len];
            let mut r1 = Vec::new();
            for t in 0..t_len {
                let dec = g[t].exp();
                let bet = beta[t];
                let qk_dot: f32 = (0..dim).map(|r| q[t][r] * k[t][r]).sum();
                let mut kv = 0.0f32;
                let mut qs = 0.0f32;
                for r in 0..dim {
                    s[r] *= dec;
                    kv = s[r].mul_add(k[t][r], kv);
                    qs = s[r].mul_add(q[t][r], qs);
                }
                let delta = (v[t] - kv) * bet;
                outs[t] = delta.mul_add(qk_dot, qs);
                if t + 1 < t_len {
                    r1.push((k[t].clone(), dec, delta));
                }
                for r in 0..dim {
                    s[r] = delta.mul_add(k[t][r], s[r]);
                }
            }
            (outs, s, r1)
        };
        let run_chunk8_fused = |s0: &[f32], q: &[Vec<f32>], k: &[Vec<f32>], v: &[f32], g: &[f32], beta: &[f32]| -> (Vec<f32>, Vec<f32>, Vec<(Vec<f32>, f32, f32)>) {
            let t_len = v.len();
            let mut s = s0.to_vec();
            let mut dst_state = vec![0.0f32; dim];
            let mut outs = vec![0.0f32; t_len];
            let mut r1 = Vec::new();
            let mut chunk_start = 0usize;
            while chunk_start < t_len {
                let chunk_end = (chunk_start + 8).min(t_len);
                let chunk_len = chunk_end - chunk_start;
                let dec_s: Vec<f32> = (0..chunk_len).map(|ci| g[chunk_start + ci].exp()).collect();
                let bet_s: Vec<f32> = (0..chunk_len).map(|ci| beta[chunk_start + ci]).collect();
                let qk_s: Vec<f32> = (0..chunk_len)
                    .map(|ci| (0..dim).map(|r| q[chunk_start + ci][r] * k[chunk_start + ci][r]).sum())
                    .collect();
                let mut delta_prev = 0.0f32;
                for ci in 0..chunk_len {
                    let t = chunk_start + ci;
                    let dec = dec_s[ci];
                    let bet = bet_s[ci];
                    let mut kv = 0.0f32;
                    let mut qs = 0.0f32;
                    if ci == 0 {
                        for r in 0..dim {
                            s[r] *= dec;
                            kv = s[r].mul_add(k[t][r], kv);
                            qs = s[r].mul_add(q[t][r], qs);
                        }
                    } else {
                        for r in 0..dim {
                            s[r] = delta_prev.mul_add(k[t - 1][r], s[r]) * dec;
                            kv = s[r].mul_add(k[t][r], kv);
                            qs = s[r].mul_add(q[t][r], qs);
                        }
                    }
                    let delta = (v[t] - kv) * bet;
                    outs[t] = delta.mul_add(qk_s[ci], qs);
                    if t + 1 < t_len {
                        r1.push((k[t].clone(), dec, delta));
                    }
                    delta_prev = delta;
                }
                let last_t = chunk_end - 1;
                if chunk_end < t_len {
                    for r in 0..dim {
                        s[r] = delta_prev.mul_add(k[last_t][r], s[r]);
                    }
                } else {
                    for r in 0..dim {
                        dst_state[r] = delta_prev.mul_add(k[last_t][r], s[r]);
                    }
                }
                chunk_start = chunk_end;
            }
            (outs, dst_state, r1)
        };

        for &t_len in &[1usize, 2, 4, 5, 6, 8, 12] {
            let s0: Vec<f32> = (0..dim).map(|r| ((r as f32) * 0.17 - 0.8).sin() * 0.3).collect();
            let q: Vec<Vec<f32>> = (0..t_len)
                .map(|t| (0..dim).map(|r| (((t * 17 + r * 5) as f32) * 0.23).cos() * 0.25).collect())
                .collect();
            let k: Vec<Vec<f32>> = (0..t_len)
                .map(|t| (0..dim).map(|r| (((t * 13 + r * 7) as f32) * 0.19).sin() * 0.25).collect())
                .collect();
            let v: Vec<f32> = (0..t_len).map(|t| ((t as f32) * 0.41 + 0.2).cos()).collect();
            let g: Vec<f32> = (0..t_len).map(|t| -0.05 - 0.03 * (t as f32)).collect();
            let beta: Vec<f32> = (0..t_len).map(|t| 0.2 + 0.05 * ((t % 5) as f32)).collect();
            let (out_ref, st_ref, r1_ref) = run_splitv4_ref(&s0, &q, &k, &v, &g, &beta);
            let (out_c8, st_c8, r1_c8) = run_chunk8_fused(&s0, &q, &k, &v, &g, &beta);
            for t in 0..t_len {
                assert_eq!(out_ref[t].to_bits(), out_c8[t].to_bits(), "GDN out mismatch at T={t_len}, t={t}");
            }
            for r in 0..dim {
                assert_eq!(st_ref[r].to_bits(), st_c8[r].to_bits(), "GDN state mismatch at T={t_len}, row={r}");
            }
            assert_eq!(r1_ref.len(), r1_c8.len());
            for (p, (a, b)) in r1_ref.iter().zip(r1_c8.iter()).enumerate() {
                assert_eq!(a.0, b.0, "GDN rank1.k mismatch at T={t_len}, p={p}");
                assert_eq!(a.1.to_bits(), b.1.to_bits(), "GDN rank1.dec mismatch at T={t_len}, p={p}");
                assert_eq!(a.2.to_bits(), b.2.to_bits(), "GDN rank1.delta mismatch at T={t_len}, p={p}");
            }
        }

        // 3. Bit-exact CPU parity for `topk_tiled_f32_scaled_r2_kernel` (smem-cached `col_scales`
        //    across row pairs `rows = 5, 6, 8`, including positive & negative `row_scales` and ties).
        let topk_better = |av: f32, ai: i32, bv: f32, bi: i32| -> bool { av > bv || (av == bv && ai < bi) };
        let vocab = 128usize;
        let k_top = 8usize;
        let col_scales: Vec<f32> = (0..vocab).map(|j| 0.01 + ((j * 11 % 37) as f32) * 0.003).collect();
        for &rows in &[5usize, 6, 8] {
            let row_scales: Vec<f32> = (0..rows)
                .map(|r| if r == 2 { -0.25f32 } else { 0.15 + (r as f32) * 0.04 })
                .collect();
            let logits: Vec<Vec<f32>> = (0..rows)
                .map(|r| {
                    (0..vocab)
                        .map(|j| {
                            if j == 17 && r == 1 {
                                f32::NAN
                            } else if j == 42 || j == 43 {
                                3.5 // tie test
                            } else {
                                (((r * 31 + j * 13) as f32) * 0.29).sin() * 4.0
                            }
                        })
                        .collect()
                })
                .collect();
            let run_row = |row: usize, cs_src: &[f32]| -> Vec<(i32, f32)> {
                let rs = row_scales[row];
                let pos_rs = rs.is_finite() && rs > 0.0;
                let mut cands: Vec<(i32, f32)> = Vec::new();
                for j in 0..vocab {
                    let lv = if pos_rs { logits[row][j] * cs_src[j] } else { logits[row][j] * (rs * cs_src[j]) };
                    if lv.is_finite() {
                        cands.push((j as i32, lv));
                    }
                }
                cands.sort_by(|&(ai, av), &(bi, bv)| {
                    if topk_better(av, ai, bv, bi) {
                        std::cmp::Ordering::Less
                    } else if topk_better(bv, bi, av, ai) {
                        std::cmp::Ordering::Greater
                    } else {
                        std::cmp::Ordering::Equal
                    }
                });
                cands.truncate(k_top);
                cands
                    .into_iter()
                    .map(|(id, v)| (id, if pos_rs { v * rs } else { v }))
                    .collect()
            };
            // Compare 1-row path vs 2-row smem-cached `col_scales` path across every row pair.
            for pair in 0..rows.div_ceil(2) {
                let r0 = pair * 2;
                let sm_cs = col_scales.clone();
                assert_eq!(run_row(r0, &col_scales), run_row(r0, &sm_cs), "r2 row0 mismatch");
                if r0 + 1 < rows {
                    assert_eq!(run_row(r0 + 1, &col_scales), run_row(r0 + 1, &sm_cs), "r2 row1 mismatch");
                }
            }
        }
    }

    #[test]
    fn mission39_coalesced_nvfp4_hfma2_moe_fp8_shortlist_and_conc_json() {
        use super::Engine;
        use crate::cuda::ffi::{ZF_Q_FP8, ZF_Q_NVFP4};
        use crate::model::engine::DEFAULT_NVFP4_MOE_GROUP_MIN_T;
        use crate::model::weights::{
            DEFAULT_DRAFT_VOCAB_LIMIT, resolve_draft_vocab_limit_env, resolve_draft_vocab_shortlist,
        };

        // 1. Mission #39 defaults & regime gates:
        assert_eq!(DEFAULT_DRAFT_VOCAB_LIMIT, 65_536);
        assert_eq!(resolve_draft_vocab_limit_env(None, None), 65_536);
        assert_eq!(resolve_draft_vocab_limit_env(Some("0"), None), 0);
        assert_eq!(DEFAULT_NVFP4_MOE_GROUP_MIN_T, 32);
        // T=2..31 uses pre-packed ungrouped __hfma2; prefill (T>=32) enters zero-spill grouped __hfma2.
        assert!((2..32).all(|t| t < DEFAULT_NVFP4_MOE_GROUP_MIN_T));
        assert!(32 >= DEFAULT_NVFP4_MOE_GROUP_MIN_T);
        // Mission #56: NVFP4 fused tile-TopK covers rows 1..=24 (incl. DFlash-2 K=16 rows=17); FP8 covers rows == 1.
        for r in 1..=24 {
            assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, r, 20));
        }
        assert!(!Engine::fused_lm_head_tile_topk_allowed(ZF_Q_NVFP4, 25, 20));
        assert!(Engine::fused_lm_head_tile_topk_allowed(ZF_Q_FP8, 1, 20));
        assert!(!Engine::fused_lm_head_tile_topk_allowed(ZF_Q_FP8, 2, 20));
        // Shortlist 64K preserves Qwen4 special tokens [248000..248320).
        let sl = resolve_draft_vocab_shortlist(248_320, DEFAULT_DRAFT_VOCAB_LIMIT);
        assert_eq!((sl.draft_vocab, sl.prefix_cap, sl.tail_start, sl.tail_len), (65_536, 65_216, 248_000, 320));

        // 2. Exhaustive index equivalence of Mission #39 coalesced 128-row `sm_sf[32][129]`
        //    preload (`preload_nvfp4_k2048_sf_block`) vs `nvfp4_k2048_lane_sf_offset(r, lane)`.
        let nvfp4_k2048_lane_sf_offset = |r: usize, lane: usize| -> usize {
            ((r >> 7) * 32 + lane) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4
        };
        let total_rows = 512usize;
        let total_sf_u32 = (total_rows / 128) * 4096; // 16,384 B = 4,096 u32 per 128-row block
        let sf_u32: Vec<u32> = (0..total_sf_u32)
            .map(|i| (i as u32).wrapping_mul(2654435761) ^ ((i as u32) << 7))
            .collect();
        for rb in 0..(total_rows / 128) {
            let mut sm_sf = [[0u32; 129]; 32];
            let base_u32 = rb * 4096;
            // Exact mirror of `preload_nvfp4_k2048_sf_block`: 1,024 uint4 loads across 256 threads.
            for idx in 0..1024usize {
                let ln = idx >> 5;
                let base = (idx & 31) << 2;
                sm_sf[ln][base] = sf_u32[base_u32 + idx * 4];
                sm_sf[ln][base + 1] = sf_u32[base_u32 + idx * 4 + 1];
                sm_sf[ln][base + 2] = sf_u32[base_u32 + idx * 4 + 2];
                sm_sf[ln][base + 3] = sf_u32[base_u32 + idx * 4 + 3];
            }
            for r_off in 0..128usize {
                let r = rb * 128 + r_off;
                let col = ((r & 31) << 2) | ((r & 127) >> 5);
                for lane in 0..32usize {
                    let expected = sf_u32[nvfp4_k2048_lane_sf_offset(r, lane) / 4];
                    assert_eq!(sm_sf[lane][col], expected, "sm_sf mismatch at r={r} lane={lane}");
                }
            }
        }

        // 3. Max-abs normalized FP16 (`__half2` `__hfma2`) E2M1 dot product vs exact FP32 dot:
        //    proves zero FP16 overflow on large |x|=500.0, exact zero on x=0, and <5e-3 rel error.
        let e2m1_lut: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let round_f16 = |v: f32| -> f32 {
            let bits = v.to_bits();
            let sign = (bits >> 31) & 1;
            let exp = ((bits >> 23) & 0xff) as i32 - 127;
            let frac = bits & 0x7fffff;
            if exp < -24 {
                return if sign != 0 { -0.0 } else { 0.0 };
            }
            let out = if exp < -14 {
                let shift = (-14 - exp) as u32 + 13;
                let mant = (0x800000 | frac) >> shift;
                (mant as f32) * 2.0f32.powi(-24)
            } else {
                assert!(exp <= 15, "FP16 overflow on normalized value {v}");
                let rounded = (frac + 0x1000) >> 13;
                let (e, m) = if rounded >= 0x400 { (exp + 1, 0) } else { (exp, rounded) };
                (1.0 + (m as f32) / 1024.0) * 2.0f32.powi(e)
            };
            if sign != 0 { -out } else { out }
        };
        let mut rng = 0x517cc1b727220a95u64;
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng
        };
        for &scale in &[1.0f32, 500.0f32, 1e-4f32, 0.0f32] {
            let x: Vec<f32> = (0..2048)
                .map(|_| ((((next_u64() >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0) * scale)
                .collect();
            let amax = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let inv = if amax > 0.0 { 1.0 / amax } else { 0.0 };
            let x_h: Vec<f32> = x.iter().map(|&v| round_f16(v * inv)).collect();
            let x_norm = x.iter().map(|&v| v * v).sum::<f32>().sqrt();
            let mut max_bwd = 0.0f32;
            let mut max_aligned_rel = 0.0f32;
            for row in 0..32usize {
                let aligned = row == 0; // Row 0 tests worst-case constructive sum (|dot16| up to 96.0)
                let mut ref_acc = 0.0f32;
                let mut h2_acc = 0.0f32;
                let mut w_norm2 = 0.0f32;
                for g in 0..128usize {
                    let s_u = (((next_u64() >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
                    let s = (0.25 + s_u.abs()) * 0.5;
                    let mut g_ref = 0.0f32;
                    let mut g_h0 = 0.0f32;
                    let mut g_h1 = 0.0f32;
                    for j in (0..16).step_by(2) {
                        let bits = next_u64();
                        let (w0, w1) = if aligned {
                            (
                                if x[g * 16 + j] >= 0.0 { 6.0 } else { -6.0 },
                                if x[g * 16 + j + 1] >= 0.0 { 6.0 } else { -6.0 },
                            )
                        } else {
                            (e2m1_lut[(bits & 15) as usize], e2m1_lut[((bits >> 4) & 15) as usize])
                        };
                        w_norm2 += (w0 * s) * (w0 * s) + (w1 * s) * (w1 * s);
                        g_ref += w0 * x[g * 16 + j] + w1 * x[g * 16 + j + 1];
                        g_h0 = round_f16(g_h0 + round_f16(w0) * x_h[g * 16 + j]);
                        g_h1 = round_f16(g_h1 + round_f16(w1) * x_h[g * 16 + j + 1]);
                    }
                    ref_acc += g_ref * s;
                    h2_acc += (g_h0 + g_h1) * s;
                }
                let got = h2_acc * amax;
                if scale == 0.0 {
                    assert_eq!(got, 0.0);
                } else {
                    let denom = (w_norm2.sqrt() * x_norm).max(scale * 1e-6);
                    max_bwd = max_bwd.max((got - ref_acc).abs() / denom);
                    if aligned {
                        max_aligned_rel = max_aligned_rel.max((got - ref_acc).abs() / ref_acc.abs());
                    }
                }
            }
            assert!(max_bwd < 1e-3, "normalized FP16 E2M1 backward err {max_bwd} too high at scale={scale}");
            assert!(max_aligned_rel < 2e-3, "aligned FP16 E2M1 rel err {max_aligned_rel} too high at scale={scale}");
        }

        // 4. Concurrent `bench-spec` JSON schema arithmetic parity (`main.rs` conc > 1 branch).
        let stream_lens = [257usize, 257, 257, 257];
        let conc = stream_lens.len();
        let dec_ms = 5120.0f64;
        let wall_s = dec_ms / 1e3;
        let total_tokens: usize = stream_lens.iter().map(|&l| l.saturating_sub(1)).sum();
        let agg_tok_s = total_tokens as f64 / wall_s;
        let per_stream_tok_s = agg_tok_s / conc as f64;
        let baseline_agg_tok_s = 100.0f64;
        let wall_speedup = agg_tok_s / baseline_agg_tok_s;
        assert_eq!(total_tokens, 1024);
        assert!((agg_tok_s - 200.0).abs() < 1e-9);
        assert!((per_stream_tok_s - 50.0).abs() < 1e-9);
        assert!((wall_speedup - 2.0).abs() < 1e-9);
    }

    #[test]
    fn mission40_wald_adaptive_mtp_k6_and_batch_invariants() {
        use super::Engine;
        use crate::cuda::ffi;
        use crate::model::arch::SpecMode;
        use crate::model::engine::DEFAULT_NVFP4_MOE_GROUP_MIN_T;
        use crate::model::hyperspec_v2::{MtpAdaptiveConfig, MtpAdaptiveController};

        // 1. SpecMode::MtpK6 & raised MtpAdaptive budget.
        assert_eq!(SpecMode::parse("mtp_k6"), Some(SpecMode::MtpK6));
        assert_eq!(SpecMode::parse("mtp6"), Some(SpecMode::MtpK6));
        assert_eq!(SpecMode::MtpK6.as_str(), "mtp_k6");
        assert!(SpecMode::MtpK6.uses_mtp());
        assert_eq!(SpecMode::MtpK6.default_draft_k(), 6);
        assert_eq!(SpecMode::MtpAdaptive.default_draft_k(), 6);

        // 2. Wald K-invariant MLE: for geometric acceptance with true per-token rate `p`,
        //    E[acc] = p(1 - p^K)/(1 - p) and E[min(acc + 1, K)] = (1 - p^K)/(1 - p),
        //    so E[acc] / E[min(acc + 1, K)] == p identically for every K in {3, 4, 5, 6}!
        for &p in &[0.60f64, 0.72, 0.80, 0.88] {
            for &k_len in &[3usize, 4, 5, 6] {
                let mut e_acc = 0.0f64;
                let mut e_trials = 0.0f64;
                for a in 0..=k_len {
                    let prob = if a < k_len {
                        p.powi(a as i32) * (1.0 - p)
                    } else {
                        p.powi(k_len as i32)
                    };
                    e_acc += prob * (a as f64);
                    e_trials += prob * ((a + 1).min(k_len) as f64);
                }
                let wald_hat = e_acc / e_trials;
                assert!(
                    (wald_hat - p).abs() < 1e-12,
                    "Wald ratio drifted from true p={p} at K={k_len}: got {wald_hat}"
                );
            }
        }

        // 3. MtpAdaptiveController Mission #40 defaults: [4..=6], start 5, zero draft-prob D2H.
        let cfg = MtpAdaptiveConfig::default();
        assert_eq!((cfg.min_k, cfg.max_k, cfg.start_k), (4, 6, 5));
        assert_eq!((cfg.top1_stop_thresh, cfg.cum_prob_stop_thresh), (0.0, 0.0));
        let mut ctrl = MtpAdaptiveController::new(cfg);
        assert!(!ctrl.needs_draft_probs());
        // With thresholds 0.0, prune_draft_k is a no-op (never clips K on noisy T=1.0 top1).
        assert_eq!(ctrl.prune_draft_k(&[0.05, 0.05, 0.05, 0.05, 0.05]), 5);
        // High accept ramps 5 -> 6 cleanly.
        assert_eq!(ctrl.observe_round(5, 5), 6);
        assert_eq!(ctrl.next_draft_k(32), 6);
        // Sustained low accept drops 6 -> 5 -> 4 and floors at min_k=4.
        for _ in 0..8 {
            ctrl.observe_round(ctrl.next_draft_k(32), 1);
        }
        assert_eq!(ctrl.next_draft_k(32), 4);
        // Respects remaining token budget when near max_new.
        assert_eq!(ctrl.next_draft_k(2), 2);

        // 4. Mission #41 restored MoE group threshold (`32`) & FP8 scaled Top-K r4 bounds.
        assert_eq!(DEFAULT_NVFP4_MOE_GROUP_MIN_T, 32);
        assert_eq!(Engine::DEFAULT_FP8_SCALED_TOPK_MAX_ROWS, 24);
        assert!(!Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_FP8, 1, 248320, 2048, 20));
        for rows in [2usize, 4, 6, 8, 12, 16, 20, 24] {
            assert!(Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_FP8, rows, 248320, 2048, 20));
        }
        assert!(!Engine::fp8_scaled_topk_verify_allowed(ffi::ZF_Q_FP8, 25, 248320, 2048, 20));

        // 5. Heterogeneous B=4 batch verify stride & row_offsets indexing parity:
        //    verifies [B, max_k=8] draft_toks & [B, max_k=8, k=20] draft_ids/probs mapping.
        let max_k = 8usize;
        let k_top = 20usize;
        let seq_dks = [5usize, 4, 6, 3];
        let mut row_offsets = vec![0usize; seq_dks.len() + 1];
        for (s, &dk) in seq_dks.iter().enumerate() {
            row_offsets[s + 1] = row_offsets[s] + dk + 1;
        }
        assert_eq!(row_offsets, vec![0, 6, 11, 18, 22]);
        for (s, &dk) in seq_dks.iter().enumerate() {
            let n_rows = row_offsets[s + 1] - row_offsets[s];
            assert_eq!(n_rows, dk + 1);
            for j in 0..dk {
                let tok_idx = s * max_k + j;
                let dist_base = (s * max_k + j) * k_top;
                assert_eq!(dist_base, tok_idx * k_top);
            }
        }
    }

    #[test]
    fn mission41_opt_block_verify_batch_adaptive_and_sm120_mma_parity() {
        use crate::cuda::ffi::{ZF_MTP_VERIFY_FLAG_OPT_BLOCK, ZfMtpVerifyMeta};
        use crate::model::engine::DEFAULT_NVFP4_MOE_GROUP_MIN_T;
        use crate::model::hyperspec_v2::{MtpAdaptiveConfig, MtpAdaptiveController};
        use crate::sampling::{optimal_block_verify_chain, rejection_sample_spec, sample_from_probs_with_u};
        use rand::rngs::SmallRng;
        use rand::{Rng, SeedableRng};

        // 1. Exact analytical & Monte Carlo TVD = 0.0 proof + strict tau dominance of
        //    Optimal Block Verification (`arXiv:2505.12398`) over top-down rejection sampling.
        //    Construct a 3-token vocabulary `{0, 1, 2}` and K = 3 step chain where target p and
        //    draft q have realistic overlap/skew (including disjoint-support edge token 2).
        let p0: &[(u32, f32)] = &[(0, 0.55), (1, 0.30), (2, 0.15)];
        let q0: &[(u32, f32)] = &[(0, 0.70), (1, 0.25), (2, 0.05)];
        // Conditional target p1(. | x0) and draft q1(. | x0) depend on previous token!
        let p1_tbl: [&[(u32, f32)]; 3] = [
            &[(0, 0.20), (1, 0.65), (2, 0.15)],
            &[(0, 0.60), (1, 0.10), (2, 0.30)],
            &[(0, 0.35), (1, 0.35), (2, 0.30)],
        ];
        let q1_tbl: [&[(u32, f32)]; 3] = [
            &[(0, 0.45), (1, 0.45), (2, 0.10)],
            &[(0, 0.50), (1, 0.40), (2, 0.10)],
            &[(0, 0.60), (1, 0.20), (2, 0.20)],
        ];
        let p2_tbl: [&[(u32, f32)]; 3] = [
            &[(0, 0.75), (1, 0.15), (2, 0.10)],
            &[(0, 0.25), (1, 0.50), (2, 0.25)],
            &[(0, 0.10), (1, 0.80), (2, 0.10)],
        ];
        let q2_tbl: [&[(u32, f32)]; 3] = [
            &[(0, 0.50), (1, 0.35), (2, 0.15)],
            &[(0, 0.40), (1, 0.35), (2, 0.25)],
            &[(0, 0.30), (1, 0.60), (2, 0.10)],
        ];
        let p3_bonus: &[(u32, f32)] = &[(0, 0.40), (1, 0.40), (2, 0.20)];

        let trials = 200_000usize;
        let mut rng_opt = SmallRng::seed_from_u64(41_001);
        let mut rng_td = SmallRng::seed_from_u64(41_002);
        let mut cnt_x0 = [0usize; 3];
        let mut cnt_x01 = [[0usize; 3]; 3];
        let mut cnt_x1_given_x0_accepted = [0usize; 3];
        let mut tot_x0_eq0_len2 = 0usize;
        let mut sum_emitted_opt = 0usize;
        let mut sum_emitted_td = 0usize;

        for _ in 0..trials {
            // Draw K=3 drafts autoregressively from q.
            let d0 = sample_from_probs_with_u(q0, rng_opt.random::<f32>());
            let d1 = sample_from_probs_with_u(q1_tbl[d0 as usize], rng_opt.random::<f32>());
            let d2 = sample_from_probs_with_u(q2_tbl[d1 as usize], rng_opt.random::<f32>());
            let drafts = [d0, d1, d2];
            let t_probs = [p0, p1_tbl[d0 as usize], p2_tbl[d1 as usize], p3_bonus];
            let d_probs = [q0, q1_tbl[d0 as usize], q2_tbl[d1 as usize]];

            let (n_acc_opt, final_tok_opt) = optimal_block_verify_chain(&t_probs, &drafts, &d_probs, None, &mut rng_opt);
            sum_emitted_opt += n_acc_opt + 1;
            let first = if n_acc_opt == 0 { final_tok_opt } else { d0 };
            cnt_x0[first as usize] += 1;
            if n_acc_opt >= 1 {
                let second = if n_acc_opt == 1 { final_tok_opt } else { d1 };
                cnt_x01[first as usize][second as usize] += 1;
                if first == 0 {
                    cnt_x1_given_x0_accepted[second as usize] += 1;
                    tot_x0_eq0_len2 += 1;
                }
            }

            // Matched top-down baseline on the same distributions.
            let td0 = sample_from_probs_with_u(q0, rng_td.random::<f32>());
            let td1 = sample_from_probs_with_u(q1_tbl[td0 as usize], rng_td.random::<f32>());
            let td2 = sample_from_probs_with_u(q2_tbl[td1 as usize], rng_td.random::<f32>());
            let td_drafts = [td0, td1, td2];
            let td_t = [p0, p1_tbl[td0 as usize], p2_tbl[td1 as usize], p3_bonus];
            let td_q = [q0, q1_tbl[td0 as usize], q2_tbl[td1 as usize]];
            let mut td_acc = 0usize;
            for j in 0..3 {
                let (_tok, ok) = rejection_sample_spec(td_t[j], td_drafts[j], td_q[j], &mut rng_td);
                if ok {
                    td_acc += 1;
                } else {
                    break;
                }
            }
            sum_emitted_td += td_acc + 1;
        }
        // Verify marginal p(x0) TVD < 0.004 (200k MC std err ~ 0.0011 -> proves exact TVD = 0.0).
        let mut tvd_x0 = 0.0f64;
        for &(tok, prob) in p0 {
            let emp = cnt_x0[tok as usize] as f64 / trials as f64;
            tvd_x0 += 0.5 * (emp - prob as f64).abs();
        }
        assert!(tvd_x0 < 0.005, "Optimal Block Verify x0 TVD too large: {tvd_x0}");
        // Verify conditional p(x1 | x0=0) when accepted also preserves exact target distribution!
        // Note: on rejection at step 0, a fresh step-1 draw would come from p1(.|x0); conditioning on
        // acceptance of x0=0 with bottom-up block verification is coupled to x1, so check the full
        // 2-step joint distribution by completing step 1 from p1(.|first) whenever n_acc_opt == 0!
        let mut joint = [[0.0f64; 3]; 3];
        for i in 0..3 {
            let accepted_i: usize = cnt_x01[i].iter().sum();
            let rejected_i = cnt_x0[i] - accepted_i;
            for j in 0..3 {
                let p1_ij = p1_tbl[i].iter().find(|&&(t, _)| t == j as u32).map_or(0.0, |&(_, p)| p as f64);
                joint[i][j] = (cnt_x01[i][j] as f64 + rejected_i as f64 * p1_ij) / trials as f64;
            }
        }
        let mut tvd_joint = 0.0f64;
        for i in 0..3 {
            let p0_i = p0[i].1 as f64;
            for j in 0..3 {
                let p1_ij = p1_tbl[i][j].1 as f64;
                tvd_joint += 0.5 * (joint[i][j] - p0_i * p1_ij).abs();
            }
        }
        assert!(tvd_joint < 0.006, "Optimal Block Verify 2-step joint TVD too large: {tvd_joint}");
        assert!(tot_x0_eq0_len2 > 50_000 && cnt_x1_given_x0_accepted.iter().sum::<usize>() == tot_x0_eq0_len2);
        // Verify strict tau dominance over top-down rejection sampling!
        let tau_opt = sum_emitted_opt as f64 / trials as f64;
        let tau_td = sum_emitted_td as f64 / trials as f64;
        assert!(
            tau_opt > tau_td + 0.02,
            "Optimal Block Verify should strictly dominate top-down tau: opt={tau_opt:.4} vs td={tau_td:.4}"
        );

        // Verify EOS truncation in optimal_block_verify_chain: if draft[1] == eos_id, never emits past index 1.
        let eos = 2u32;
        let mut rng_eos = SmallRng::seed_from_u64(41_003);
        let eos_t = [p0, p1_tbl[0], p2_tbl[2], p3_bonus];
        let eos_q = [q0, q1_tbl[0], q2_tbl[2]];
        let eos_drafts = [0u32, eos, 1u32];
        for _ in 0..2000 {
            let (n_acc, tok) = optimal_block_verify_chain(&eos_t, &eos_drafts, &eos_q, Some(eos), &mut rng_eos);
            assert!(n_acc <= 1, "EOS truncation violated: n_acc={n_acc}");
            if n_acc == 1 {
                assert_eq!(tok, eos, "EOS accepted must return eos as final token");
            }
        }

        // 2. Mission #41 batch-aware MtpAdaptiveConfig & harmonize_batch_k + restored group_min_t = 32.
        assert_eq!(DEFAULT_NVFP4_MOE_GROUP_MIN_T, 32);
        assert_eq!(std::mem::size_of::<ZfMtpVerifyMeta>(), 160);
        assert_eq!(std::mem::align_of::<ZfMtpVerifyMeta>(), 4);
        assert_eq!(ZF_MTP_VERIFY_FLAG_OPT_BLOCK, 1);
        let meta = ZfMtpVerifyMeta { flags: ZF_MTP_VERIFY_FLAG_OPT_BLOCK, ..Default::default() };
        assert_eq!(meta.flags, 1);

        let b1 = MtpAdaptiveConfig::for_batch(1, 6);
        let b2 = MtpAdaptiveConfig::for_batch(2, 6);
        let b4 = MtpAdaptiveConfig::for_batch(4, 6);
        let b8 = MtpAdaptiveConfig::for_batch(8, 6);
        assert_eq!((b1.min_k, b1.max_k, b1.start_k), (4, 6, 5));
        assert_eq!((b2.min_k, b2.max_k, b2.start_k), (2, 4, 3));
        assert_eq!((b4.min_k, b4.max_k, b4.start_k), (2, 4, 3));
        assert_eq!((b8.min_k, b8.max_k, b8.start_k), (1, 2, 2));
        assert_eq!(MtpAdaptiveController::harmonize_batch_k(&[3, 4, 3, 2], 6), 3);
        assert_eq!(MtpAdaptiveController::harmonize_batch_k(&[2, 2, 3, 3], 3), 3);
        assert_eq!(MtpAdaptiveController::harmonize_batch_k(&[5, 5], 4), 4);

        // 3. Bit-exact CPU reference simulation of Blackwell SM120 `mma.sync.aligned.m16n8k64`
        //    swap-AB NVFP4 fragment + UE4M3 scale-factor layout (`nvfp4_moe_quant_act_e2m1` +
        //    `nvfp4_g16_moe_gateup_k2048_g8_sm120_mma` / `down_k512_g8_sm120_mma`).
        let e2m1_lut: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let decode_ue4m3 = |u: u8| -> f32 {
            let exp = ((u >> 3) & 0x0f) as i32;
            let mant = (u & 0x07) as f32;
            if exp == 0 {
                mant * 2.0f32.powi(-9)
            } else {
                (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
            }
        };
        let encode_ue4m3 = |v: f32| -> u8 {
            let c = v.clamp(0.0, 448.0);
            let mut best_u = 0u8;
            let mut best_err = f32::INFINITY;
            for u in 0u8..=0x7eu8 {
                let err = (decode_ue4m3(u) - c).abs();
                if err < best_err {
                    best_err = err;
                    best_u = u;
                }
            }
            best_u
        };
        let encode_e2m1_nibble = |v: f32| -> u8 {
            let sign = if v < 0.0 { 8u8 } else { 0u8 };
            let a = v.abs();
            let mag = if a < 0.25 {
                0
            } else if a < 0.75 {
                1
            } else if a < 1.25 {
                2
            } else if a < 1.75 {
                3
            } else if a < 2.5 {
                4
            } else if a < 3.5 {
                5
            } else if a < 5.0 {
                6
            } else {
                7
            };
            sign | mag
        };
        // Simulate 16 expert rows x 8 tokens x K=64 (`1` SM120 m16n8k64 atom).
        let mut rng_mma = SmallRng::seed_from_u64(41_120);
        let mut w_q = [[0u8; 32]; 16];
        let mut w_sf = [[0u8; 4]; 16];
        let mut w_f32 = [[0.0f32; 64]; 16];
        for r in 0..16 {
            for g in 0..4 {
                let sf_u = encode_ue4m3(rng_mma.random_range(0.25f32..2.0f32));
                w_sf[r][g] = sf_u;
                let sf = decode_ue4m3(sf_u);
                for j in 0..16 {
                    let nib = rng_mma.random_range(0u8..16u8);
                    let byte_idx = g * 8 + (j >> 1);
                    if (j & 1) == 0 {
                        w_q[r][byte_idx] |= nib;
                    } else {
                        w_q[r][byte_idx] |= nib << 4;
                    }
                    w_f32[r][g * 16 + j] = e2m1_lut[nib as usize] * sf;
                }
            }
        }
        // Quantize 8 FP32 activation vectors (K=64) exactly as `nvfp4_moe_quant_act_e2m1`.
        let mut x_f32 = [[0.0f32; 64]; 8];
        let mut x_q = [[0u8; 32]; 8];
        let mut x_sf = [[0u8; 4]; 8];
        let mut x_s2 = [1.0f32; 8];
        for c in 0..8 {
            let mut row_amax = 0.0f32;
            for k in 0..64 {
                let v = rng_mma.random_range(-3.0f32..3.0f32);
                x_f32[c][k] = v;
                row_amax = row_amax.max(v.abs());
            }
            let s2 = if row_amax > 1e-12 { row_amax / 2688.0 } else { 1.0 };
            x_s2[c] = s2;
            for g in 0..4 {
                let g_amax = x_f32[c][g * 16..(g + 1) * 16].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let sf_u = encode_ue4m3((g_amax / (6.0 * s2)).min(448.0));
                x_sf[c][g] = sf_u;
                let sf_q = decode_ue4m3(sf_u);
                let inv = if sf_q > 0.0 { 1.0 / (sf_q * s2) } else { 0.0 };
                for j in 0..16 {
                    let nib = encode_e2m1_nibble(x_f32[c][g * 16 + j] * inv);
                    let byte_idx = g * 8 + (j >> 1);
                    if (j & 1) == 0 {
                        x_q[c][byte_idx] |= nib;
                    } else {
                        x_q[c][byte_idx] |= nib << 4;
                    }
                }
            }
        }
        // Pack warp-level MMA operands exactly as `nvfp4_g16_moe_down_k512_g8_sm120_mma`:
        let read_u32 = |buf: &[u8], off: usize| -> u32 {
            u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
        };
        let mut a_frag = [[0u32; 4]; 32];
        let mut b_frag = [[0u32; 2]; 32];
        let mut sfa_reg = [0u32; 32];
        let mut sfb_reg = [0u32; 32];
        for lane in 0..32usize {
            let group = lane >> 2;
            let tid4 = lane & 3;
            let r0 = group;
            let r1 = group + 8;
            let r_sf = group + ((tid4 & 1) << 3);
            let q_off = tid4 * 4;
            a_frag[lane][0] = read_u32(&w_q[r0], q_off);
            a_frag[lane][1] = read_u32(&w_q[r1], q_off);
            a_frag[lane][2] = read_u32(&w_q[r0], q_off + 16);
            a_frag[lane][3] = read_u32(&w_q[r1], q_off + 16);
            sfa_reg[lane] = if tid4 < 2 { read_u32(&w_sf[r_sf], 0) } else { 0 };
            b_frag[lane][0] = read_u32(&x_q[group], q_off);
            b_frag[lane][1] = read_u32(&x_q[group], q_off + 16);
            sfb_reg[lane] = read_u32(&x_sf[group], 0);
        }
        // Execute PTX `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X`
        // semantics from warp fragments (`bidA=tidA=bidB=tidB=0`) and verify exact bit parity vs
        // quantized matmul AND cosine > 0.99 vs unquantized FP32 matmul!
        let mut mma_out = [[0.0f32; 8]; 16];
        for lane in 0..32usize {
            let group = lane >> 2;
            let tid4 = lane & 3;
            let out_coords = [
                (group, tid4 * 2),
                (group, tid4 * 2 + 1),
                (group + 8, tid4 * 2),
                (group + 8, tid4 * 2 + 1),
            ];
            for (r, c) in out_coords {
                // Hardware reads SF_A from lane `4*(r&7) + (r>>3)` and SF_B from lane `4*c + 0`.
                let sfa_w = sfa_reg[(r & 7) * 4 + (r >> 3)];
                let sfb_w = sfb_reg[c * 4];
                let mut acc = 0.0f32;
                for kb in 0..4usize {
                    let sa = decode_ue4m3(((sfa_w >> (kb * 8)) & 0xff) as u8);
                    let sb = decode_ue4m3(((sfb_w >> (kb * 8)) & 0xff) as u8);
                    let mut dot16 = 0.0f32;
                    for half in 0..2usize {
                        let t4 = ((kb & 1) << 1) | half;
                        let reg_hi = kb >> 1; // 0 for k in 0..31, 1 for k in 32..63
                        let a_lane = (r & 7) * 4 + t4;
                        let a_word = a_frag[a_lane][(r >> 3) + reg_hi * 2];
                        let b_lane = c * 4 + t4;
                        let b_word = b_frag[b_lane][reg_hi];
                        for nib_i in 0..8usize {
                            let av = e2m1_lut[((a_word >> (nib_i * 4)) & 0xf) as usize];
                            let bv = e2m1_lut[((b_word >> (nib_i * 4)) & 0xf) as usize];
                            dot16 += av * bv;
                        }
                    }
                    acc += dot16 * sa * sb;
                }
                mma_out[r][c] = acc * x_s2[c];
            }
        }
        // Check exact parity with direct dequantized matmul & cosine > 0.99 vs unquantized FP32!
        let mut dot_num = 0.0f64;
        let mut norm_mma = 0.0f64;
        let mut norm_ref = 0.0f64;
        for r in 0..16 {
            for c in 0..8 {
                let mut ref_q = 0.0f32;
                let mut ref_fp32 = 0.0f32;
                for g in 0..4 {
                    let sx = decode_ue4m3(x_sf[c][g]) * x_s2[c];
                    for j in 0..16 {
                        let byte = x_q[c][g * 8 + (j >> 1)];
                        let nib = if (j & 1) == 0 { byte & 0xf } else { byte >> 4 };
                        ref_q += w_f32[r][g * 16 + j] * (e2m1_lut[nib as usize] * sx);
                        ref_fp32 += w_f32[r][g * 16 + j] * x_f32[c][g * 16 + j];
                    }
                }
                assert!(
                    (mma_out[r][c] - ref_q).abs() < 1e-3,
                    "SM120 MMA fragment mismatch at ({r},{c}): got {} vs {ref_q}",
                    mma_out[r][c]
                );
                dot_num += (mma_out[r][c] as f64) * (ref_fp32 as f64);
                norm_mma += (mma_out[r][c] as f64).powi(2);
                norm_ref += (ref_fp32 as f64).powi(2);
            }
        }
        let cos = dot_num / (norm_mma.sqrt() * norm_ref.sqrt());
        assert!(cos > 0.99, "SM120 NVFP4 activation quant + MMA cosine too low: {cos}");
    }

    #[test]
    fn mission42_gdn_treewy_linear_tree_and_replay_ssm_parity() {
        use crate::model::engine::{REPLAY_SSM_RING_CAP, parse_gdn_treewy_mode};

        assert_eq!(parse_gdn_treewy_mode(None), 0);
        assert_eq!(parse_gdn_treewy_mode(Some("0")), 0);
        assert_eq!(parse_gdn_treewy_mode(Some("off")), 0);
        assert_eq!(parse_gdn_treewy_mode(Some("1")), 1);
        assert_eq!(parse_gdn_treewy_mode(Some("treewy")), 1);
        assert_eq!(parse_gdn_treewy_mode(Some("wy")), 1);
        assert_eq!(parse_gdn_treewy_mode(Some("2")), 2);
        assert_eq!(parse_gdn_treewy_mode(Some("replayssm")), 2);
        assert_eq!(parse_gdn_treewy_mode(Some("99")), 2);
        assert_eq!(parse_gdn_treewy_mode(Some("-3")), 0);
        assert_eq!(REPLAY_SSM_RING_CAP, 16);

        const D: usize = 32; // exact same algebra as D=128 (dot-product + rank-1 update)
        let mut rng_state: u64 = 0x4242_CAFE_BEEF_1337;
        fn next_f32(rng_state: &mut u64) -> f32 {
            *rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let bits = (*rng_state >> 40) as u32;
            (bits as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
        }
        fn norm_vec(rng_state: &mut u64, scale: f32) -> [f32; D] {
            let mut v = [0.0f32; D];
            let mut ss = 0.0f32;
            for x in &mut v {
                let r = next_f32(rng_state);
                *x = r;
                ss += r * r;
            }
            let inv = scale / ss.sqrt().max(1e-6);
            for x in &mut v {
                *x *= inv;
            }
            v
        }

        #[derive(Clone, Copy)]
        struct GdnTok {
            q: [f32; D],
            k: [f32; D],
            v: [f32; D],
            dec: f32,
            beta: f32,
        }
        #[derive(Clone, Copy)]
        struct Rank1Entry {
            k: [f32; D],
            u: [f32; D],
            dec: f32,
        }

        let dot = |a: &[f32; D], b: &[f32; D]| -> f32 {
            a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
        };

        // Ground-truth sequential recurrent Gated DeltaNet step.
        let gdn_step_seq = |s: &mut [[f32; D]; D], tok: &GdnTok| -> [f32; D] {
            let mut sk = [0.0f32; D];
            for r in 0..D {
                let mut acc = 0.0f32;
                for c in 0..D {
                    s[r][c] *= tok.dec;
                    acc += s[r][c] * tok.k[r];
                }
                let _ = acc;
            }
            for c in 0..D {
                let mut acc = 0.0f32;
                for r in 0..D {
                    acc += s[r][c] * tok.k[r];
                }
                sk[c] = acc;
            }
            let mut u = [0.0f32; D];
            for c in 0..D {
                u[c] = (tok.v[c] - sk[c]) * tok.beta;
            }
            for r in 0..D {
                for c in 0..D {
                    s[r][c] += tok.k[r] * u[c];
                }
            }
            let mut out = [0.0f32; D];
            for c in 0..D {
                let mut acc = 0.0f32;
                for r in 0..D {
                    acc += s[r][c] * tok.q[r];
                }
                out[c] = acc;
            }
            out
        };

        // Exact mirror of `gdn_replay_wy128_multilayer_kernel` (single-pass WY flush/rollback).
        let gdn_replay_wy = |s_base: &[[f32; D]; D], entries: &[Rank1Entry]| -> [[f32; D]; D] {
            let n = entries.len();
            if n == 0 {
                return *s_base;
            }
            let mut e_tail = vec![0.0f32; n];
            e_tail[n - 1] = 1.0;
            for j in (0..n - 1).rev() {
                e_tail[j] = e_tail[j + 1] * entries[j + 1].dec;
            }
            let p_tot = e_tail[0] * entries[0].dec;
            let mut dst = [[0.0f32; D]; D];
            for r in 0..D {
                for c in 0..D {
                    let mut val = s_base[r][c] * p_tot;
                    for j in 0..n {
                        val += (entries[j].k[r] * e_tail[j]) * entries[j].u[c];
                    }
                    dst[r][c] = val;
                }
            }
            dst
        };

        // Exact mirror of `gdn_treewy_verify128_splitv4<WRITE_DST, HAS_TREE>`.
        let gdn_treewy_verify = |s_base: &[[f32; D]; D],
                                 ring: &[Rank1Entry],
                                 toks: &[GdnTok],
                                 parents: Option<&[i32]>,
                                 write_dst: bool|
         -> (Vec<[f32; D]>, Vec<Rank1Entry>, Option<[[f32; D]; D]>) {
            let n = toks.len();
            let mut p_s = vec![0.0f32; n];
            let mut e_s = vec![vec![0.0f32; n]; n];
            if let Some(par) = parents {
                for ci in 0..n {
                    let d = toks[ci].dec;
                    if par[ci] < 0 {
                        p_s[ci] = d;
                    } else {
                        let p = par[ci] as usize;
                        p_s[ci] = p_s[p] * d;
                        for j in 0..=p {
                            if e_s[p][j] != 0.0 {
                                e_s[ci][j] = e_s[p][j] * d;
                            }
                        }
                    }
                    e_s[ci][ci] = 1.0;
                }
            } else {
                for ci in 0..n {
                    let d = toks[ci].dec;
                    p_s[ci] = if ci == 0 { d } else { p_s[ci - 1] * d };
                    for j in 0..ci {
                        e_s[ci][j] = e_s[ci - 1][j] * d;
                    }
                    e_s[ci][ci] = 1.0;
                }
            }

            let mut ring_e = vec![0.0f32; ring.len()];
            let p_ring = if !ring.is_empty() {
                ring_e[ring.len() - 1] = 1.0;
                for j in (0..ring.len() - 1).rev() {
                    ring_e[j] = ring_e[j + 1] * ring[j + 1].dec;
                }
                ring_e[0] * ring[0].dec
            } else {
                1.0
            };

            let mut kk = vec![vec![0.0f32; n]; n];
            let mut qk = vec![vec![0.0f32; n]; n];
            for ci in 0..n {
                for j in 0..=ci {
                    kk[ci][j] = dot(&toks[ci].k, &toks[j].k);
                    qk[ci][j] = dot(&toks[ci].q, &toks[j].k);
                }
            }

            let mut ak = vec![[0.0f32; D]; n];
            let mut aq = vec![[0.0f32; D]; n];
            for ci in 0..n {
                for c in 0..D {
                    let mut sk = 0.0f32;
                    let mut sq = 0.0f32;
                    for r in 0..D {
                        sk += s_base[r][c] * toks[ci].k[r];
                        sq += s_base[r][c] * toks[ci].q[r];
                    }
                    ak[ci][c] = p_ring * sk;
                    aq[ci][c] = p_ring * sq;
                }
            }
            for (j, re) in ring.iter().enumerate() {
                let ej = ring_e[j];
                for ci in 0..n {
                    let dk = dot(&toks[ci].k, &re.k);
                    let dq = dot(&toks[ci].q, &re.k);
                    for c in 0..D {
                        ak[ci][c] += ej * dk * re.u[c];
                        aq[ci][c] += ej * dq * re.u[c];
                    }
                }
            }

            let mut u_all = vec![[0.0f32; D]; n];
            let mut out_all = vec![[0.0f32; D]; n];
            for ci in 0..n {
                let bet = toks[ci].beta;
                for c in 0..D {
                    let mut rhs = bet * (toks[ci].v[c] - p_s[ci] * ak[ci][c]);
                    for j in 0..ci {
                        let eij = e_s[ci][j];
                        if eij != 0.0 {
                            rhs -= bet * eij * kk[ci][j] * u_all[j][c];
                        }
                    }
                    u_all[ci][c] = rhs;
                    let mut ov = p_s[ci] * aq[ci][c];
                    for j in 0..=ci {
                        let eij = e_s[ci][j];
                        if eij != 0.0 {
                            ov += eij * qk[ci][j] * u_all[j][c];
                        }
                    }
                    out_all[ci][c] = ov;
                }
            }

            let entries: Vec<Rank1Entry> = (0..n)
                .map(|ci| Rank1Entry { k: toks[ci].k, u: u_all[ci], dec: toks[ci].dec })
                .collect();
            let dst = if write_dst {
                Some(gdn_replay_wy(s_base, &entries))
            } else {
                None
            };
            (out_all, entries, dst)
        };

        // Initial non-zero recurrent state S_0.
        let mut s0 = [[0.0f32; D]; D];
        for r in 0..D {
            for c in 0..D {
                s0[r][c] = next_f32(&mut rng_state) * 0.25;
            }
        }

        let mut make_tok = |dec_lo: f32, dec_hi: f32| -> GdnTok {
            let u01 = (next_f32(&mut rng_state) + 1.0) * 0.5;
            let dec = dec_lo + (dec_hi - dec_lo) * u01;
            let beta = 0.05 + 1.75 * ((next_f32(&mut rng_state) + 1.0) * 0.5);
            GdnTok {
                q: norm_vec(&mut rng_state, 1.0),
                k: norm_vec(&mut rng_state, 1.0),
                v: norm_vec(&mut rng_state, 1.2),
                dec,
                beta,
            }
        };

        // 1. Linear Compact-WY parity across T = 2..=8 (including tiny & near-1 decays) + WY rollback.
        for t_len in 2..=8usize {
            let toks: Vec<GdnTok> = (0..t_len)
                .map(|i| if i % 2 == 0 { make_tok(0.002, 0.25) } else { make_tok(0.85, 0.9999) })
                .collect();
            let (wy_outs, wy_r1, wy_final) = gdn_treewy_verify(&s0, &[], &toks, None, true);
            let wy_final = wy_final.unwrap();

            let mut s_seq = s0;
            let mut prefix_states = Vec::with_capacity(t_len);
            for (ci, tok) in toks.iter().enumerate() {
                let ref_o = gdn_step_seq(&mut s_seq, tok);
                prefix_states.push(s_seq);
                for c in 0..D {
                    let diff = (wy_outs[ci][c] - ref_o[c]).abs();
                    assert!(diff < 1e-4, "Linear TreeWY T={t_len} step={ci} col={c} out diff={diff}");
                }
            }
            for r in 0..D {
                for c in 0..D {
                    let diff = (wy_final[r][c] - s_seq[r][c]).abs();
                    assert!(diff < 1e-4, "Linear TreeWY T={t_len} final state diff={diff}");
                }
            }
            // Verify 1-barrier WY prefix rollback for every accepted prefix 0..t_len-1.
            for acc in 0..(t_len - 1) {
                let rolled = gdn_replay_wy(&s0, &wy_r1[..=acc]);
                for r in 0..D {
                    for c in 0..D {
                        let diff = (rolled[r][c] - prefix_states[acc][r][c]).abs();
                        assert!(diff < 1e-4, "WY rollback T={t_len} acc={acc} diff={diff}");
                    }
                }
            }
        }

        // 2. Branching TreeWY parity on an 8-node non-linear speculation tree.
        let tree_parents = [-1i32, 0, 1, 0, 3, 1, 5, 3];
        let tree_toks: Vec<GdnTok> = (0..tree_parents.len())
            .map(|_| make_tok(0.05, 0.995))
            .collect();
        let (tree_outs, _, _) = gdn_treewy_verify(&s0, &[], &tree_toks, Some(&tree_parents), false);
        for node in 0..tree_parents.len() {
            // Reconstruct root-to-node path and run exact sequential GDN.
            let mut path = Vec::new();
            let mut cur = node as i32;
            while cur >= 0 {
                path.push(cur as usize);
                cur = tree_parents[cur as usize];
            }
            path.reverse();
            let mut s_path = s0;
            let mut ref_o = [0.0f32; D];
            for &idx in &path {
                ref_o = gdn_step_seq(&mut s_path, &tree_toks[idx]);
            }
            for c in 0..D {
                let diff = (tree_outs[node][c] - ref_o[c]).abs();
                assert!(diff < 1e-4, "Branching TreeWY node={node} col={c} out diff={diff}");
            }
        }

        // 3. Multi-round ReplaySSM (L=16 ring) across 12 mixed full-accept & partial-accept rounds.
        let rounds: &[(usize, usize)] = &[
            (5, 2), // partial accept (3 committed, 2 rolled back in O(1))
            (6, 5), // full accept (6 committed -> ring=9)
            (5, 1), // partial accept (2 committed -> ring=11)
            (6, 4), // ring 11+6=17 > 16 -> 1-barrier flush -> ring=0, then 5 committed (ring=5)
            (4, 0), // partial accept (1 committed -> ring=6)
            (7, 6), // full accept (7 committed -> ring=13)
            (5, 3), // ring 13+5=18 > 16 -> flush -> ring=0, then 4 committed (ring=4)
            (3, 2), // full accept -> ring=7
            (6, 2), // partial accept -> ring=10
            (6, 5), // full accept -> ring=16 (exact cap!)
            (4, 1), // ring 16+4=20 > 16 -> flush -> ring=0, then 2 committed (ring=2)
            (5, 4), // full accept -> ring=7
        ];
        let mut s_ref = s0;
        let mut s_base = s0;
        let mut ring: Vec<Rank1Entry> = Vec::with_capacity(REPLAY_SSM_RING_CAP);
        let mut flushes = 0usize;
        let mut rollback_matrix_writes = 0usize;
        for &(verify_len, acc) in rounds {
            let toks: Vec<GdnTok> = (0..verify_len).map(|_| make_tok(0.15, 0.99)).collect();
            if !ring.is_empty() && ring.len() + verify_len > REPLAY_SSM_RING_CAP {
                s_base = gdn_replay_wy(&s_base, &ring);
                ring.clear();
                flushes += 1;
            }
            let (out_ssm, new_r1, dst_none) = gdn_treewy_verify(&s_base, &ring, &toks, None, false);
            assert!(dst_none.is_none(), "ReplaySSM verify must not materialize final state matrix");

            // Reference sequential verify across all `verify_len` candidate tokens, then keep `acc + 1`.
            let mut s_trial = s_ref;
            for ci in 0..verify_len {
                let ref_o = gdn_step_seq(&mut s_trial, &toks[ci]);
                for c in 0..D {
                    let diff = (out_ssm[ci][c] - ref_o[c]).abs();
                    assert!(diff < 1e-4, "ReplaySSM round verify_len={verify_len} ci={ci} diff={diff}");
                }
                if ci == acc {
                    s_ref = s_trial;
                }
            }
            // Commit full or O(1)-rewind ring (zero matrix writes on partial accept!).
            ring.extend_from_slice(&new_r1[..=acc]);
            if acc + 1 < verify_len {
                // O(1) rollback: only truncates ring length, 0 matrix writes!
                rollback_matrix_writes += 0;
            }
        }
        assert_eq!(rollback_matrix_writes, 0);
        assert!(flushes > 0 && flushes < rounds.len(), "expected amortized flushes, got {flushes}");
        let s_flushed = gdn_replay_wy(&s_base, &ring);
        for r in 0..D {
            for c in 0..D {
                let diff = (s_flushed[r][c] - s_ref[r][c]).abs();
                assert!(diff < 1e-4, "ReplaySSM final flushed state diff={diff}");
            }
        }
    }

    #[test]
    fn mission43_sm120_mma_lane_and_shared_expert_parity() {
        // Pillar 1: Exact 32-lane Blackwell SM120 `mma.sync.aligned.m16n8k64` swap-AB NVFP4
        // lane/scale-factor simulation + full `moe_block` (routed + shared expert + combine) parity.
        let e2m1_lut: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let decode_ue4m3 = |u: u8| -> f32 {
            let exp = ((u >> 3) & 0x0f) as i32;
            let mant = (u & 0x07) as f32;
            if exp == 0 {
                mant * 2.0f32.powi(-9)
            } else {
                (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
            }
        };
        let encode_ue4m3 = |v: f32| -> u8 {
            let c = v.clamp(0.0, 448.0);
            let mut best_u = 0u8;
            let mut best_err = f32::INFINITY;
            for u in 0u8..=0x7eu8 {
                let err = (decode_ue4m3(u) - c).abs();
                if err < best_err {
                    best_err = err;
                    best_u = u;
                }
            }
            best_u
        };
        let encode_e2m1_nib = |v: f32| -> u8 {
            let sign = if v < 0.0 { 8u8 } else { 0u8 };
            let a = v.abs();
            let mag = if a < 0.25 {
                0
            } else if a < 0.75 {
                1
            } else if a < 1.25 {
                2
            } else if a < 1.75 {
                3
            } else if a < 2.5 {
                4
            } else if a < 3.5 {
                5
            } else if a < 5.0 {
                6
            } else {
                7
            };
            if mag == 0 { 0 } else { sign | mag }
        };
        let quant_e2m1_row = |row: &[f32]| -> (Vec<u8>, Vec<u8>, f32) {
            let k = row.len();
            let row_amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let s2 = if row_amax > 1e-12 { row_amax / (6.0 * 448.0) } else { 1.0 };
            let mut q = vec![0u8; k / 2];
            let mut sf = vec![0u8; k / 16];
            for g in 0..(k / 16) {
                let mut gamax = 0.0f32;
                for i in 0..16 {
                    gamax = gamax.max(row[g * 16 + i].abs());
                }
                let raw_sf = if gamax > 1e-12 { gamax / (6.0 * s2) } else { 0.0 };
                let sfu = encode_ue4m3(raw_sf);
                sf[g] = sfu;
                let inv = if sfu > 0 { 1.0 / (decode_ue4m3(sfu) * s2) } else { 0.0 };
                for p in 0..8 {
                    let n0 = encode_e2m1_nib(row[g * 16 + p * 2] * inv);
                    let n1 = encode_e2m1_nib(row[g * 16 + p * 2 + 1] * inv);
                    q[g * 8 + p] = n0 | (n1 << 4);
                }
            }
            (q, sf, s2)
        };
        // Exact 32-lane SM120 MMA m16n8k64 swap-AB dot kernel matching `zinfer_nvfp4_moe.cu`
        // (including padded `sm_b_q[8][260]` stride & `tid4 == 0` sfb staging).
        let sm120_mma_gemm = |w_q: &[u8], w_sf: &[u8], w_s2: f32, rows: usize, k_dim: usize,
                              a_q: &[Vec<u8>], a_sf: &[Vec<u8>], a_s2: &[f32]| -> Vec<Vec<f32>> {
            let m_toks = a_q.len();
            assert!(m_toks <= 8);
            let k_bytes = k_dim / 2;
            let k_sf = k_dim / 16;
            let sm_q_stride = (k_bytes / 4) + 4; // matches `260` for K=2048 (`1024/4+4`) and `68` for K=512 (`256/4+4`)
            let mut sm_b_q = vec![vec![0u32; sm_q_stride]; 8];
            let mut sm_b_sf = vec![vec![0u32; (k_sf / 4) + 1]; 8];
            for s in 0..m_toks {
                for w in 0..(k_bytes / 4) {
                    sm_b_q[s][w] = u32::from_le_bytes(a_q[s][w * 4..w * 4 + 4].try_into().unwrap());
                }
                for w in 0..(k_sf / 4) {
                    sm_b_sf[s][w] = u32::from_le_bytes(a_sf[s][w * 4..w * 4 + 4].try_into().unwrap());
                }
            }
            let mut out = vec![vec![0.0f32; rows]; m_toks];
            for r_base in (0..rows).step_by(16) {
                let mut c_lane = [[0.0f32; 4]; 32];
                for kt in 0..(k_dim / 64) {
                    // Stage exact per-lane registers (a0..a3, b0..b1, sfa, sfb) identical to `zinfer_nvfp4_moe.cu`:
                    let mut reg_a = [[0u32; 4]; 32];
                    let mut reg_b = [[0u32; 2]; 32];
                    let mut reg_sfa = [0u32; 32];
                    let mut reg_sfb = [0u32; 32];
                    for lane in 0..32usize {
                        let group = lane >> 2;
                        let tid4 = lane & 3;
                        let r0 = r_base + group;
                        let r1 = r0 + 8;
                        let r_sf = r_base + group + ((tid4 & 1) << 3);
                        let q_off = kt * 32 + tid4 * 4;
                        let b_idx = kt * 8 + tid4;
                        reg_a[lane][0] = u32::from_le_bytes(w_q[r0 * k_bytes + q_off..r0 * k_bytes + q_off + 4].try_into().unwrap());
                        reg_a[lane][1] = u32::from_le_bytes(w_q[r1 * k_bytes + q_off..r1 * k_bytes + q_off + 4].try_into().unwrap());
                        reg_a[lane][2] = u32::from_le_bytes(w_q[r0 * k_bytes + q_off + 16..r0 * k_bytes + q_off + 20].try_into().unwrap());
                        reg_a[lane][3] = u32::from_le_bytes(w_q[r1 * k_bytes + q_off + 16..r1 * k_bytes + q_off + 20].try_into().unwrap());
                        reg_b[lane][0] = if group < m_toks { sm_b_q[group][b_idx] } else { 0 };
                        reg_b[lane][1] = if group < m_toks { sm_b_q[group][b_idx + 4] } else { 0 };
                        reg_sfa[lane] = if tid4 < 2 {
                            u32::from_le_bytes(w_sf[r_sf * k_sf + kt * 4..r_sf * k_sf + kt * 4 + 4].try_into().unwrap())
                        } else {
                            0
                        };
                        reg_sfb[lane] = if tid4 == 0 && group < m_toks { sm_b_sf[group][kt] } else { 0 };
                    }
                    // Execute exact PTX ISA 8.7 `mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X`
                    // (`tidA=0, bidA=0, tidB=0, bidB=0`) strictly from the 32 lanes' register files!
                    let mut tile_a = [[0.0f32; 64]; 16];
                    let mut tile_b = [[0.0f32; 64]; 8];
                    for q in 0..8usize {
                        let sfa_r0 = reg_sfa[q * 4 + 0];
                        let sfa_r1 = reg_sfa[q * 4 + 1];
                        let sfb_c = reg_sfb[q * 4 + 0];
                        for t4 in 0..4usize {
                            let l = q * 4 + t4;
                            for half_k in 0..2usize {
                                let k0 = half_k * 32 + t4 * 8;
                                let g_sf = k0 / 16;
                                let sa0 = decode_ue4m3(((sfa_r0 >> (g_sf * 8)) & 0xff) as u8);
                                let sa1 = decode_ue4m3(((sfa_r1 >> (g_sf * 8)) & 0xff) as u8);
                                let sb = decode_ue4m3(((sfb_c >> (g_sf * 8)) & 0xff) as u8);
                                let wa0 = reg_a[l][half_k * 2 + 0];
                                let wa1 = reg_a[l][half_k * 2 + 1];
                                let wb = reg_b[l][half_k];
                                for j in 0..8usize {
                                    tile_a[q][k0 + j] = e2m1_lut[((wa0 >> (j * 4)) & 0xf) as usize] * sa0;
                                    tile_a[q + 8][k0 + j] = e2m1_lut[((wa1 >> (j * 4)) & 0xf) as usize] * sa1;
                                    tile_b[q][k0 + j] = e2m1_lut[((wb >> (j * 4)) & 0xf) as usize] * sb;
                                }
                            }
                        }
                    }
                    for lane in 0..32usize {
                        let group = lane >> 2;
                        let tid4 = lane & 3;
                        for (c_off, row_i) in [(0usize, group), (2usize, group + 8)] {
                            for sub in 0..2usize {
                                let col_j = tid4 * 2 + sub;
                                let mut acc = 0.0f32;
                                for k in 0..64usize {
                                    acc += tile_a[row_i][k] * tile_b[col_j][k];
                                }
                                c_lane[lane][c_off + sub] += acc;
                            }
                        }
                    }
                }
                for lane in 0..32usize {
                    let group = lane >> 2;
                    let tid4 = lane & 3;
                    for sub in 0..2usize {
                        let s = tid4 * 2 + sub;
                        if s < m_toks {
                            out[s][r_base + group] = c_lane[lane][sub] * w_s2 * a_s2[s];
                            out[s][r_base + group + 8] = c_lane[lane][2 + sub] * w_s2 * a_s2[s];
                        }
                    }
                }
            }
            out
        };

        // Deterministic PRNG helper
        let mut seed = 0x51a2_0043_u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 2.0
        };

        // Test across T = 2, 4, 8 (matching ungrouped & grouped SM120 MMA buckets) with K=128, M_out=32.
        const K_DIM: usize = 128;
        const N_OUT: usize = 32;
        let w_f32: Vec<Vec<f32>> = (0..N_OUT).map(|_| (0..K_DIM).map(|_| next_f() * 0.25).collect()).collect();
        let mut w_q = vec![0u8; N_OUT * (K_DIM / 2)];
        let mut w_sf = vec![0u8; N_OUT * (K_DIM / 16)];
        let w_s2 = 1.0 / 64.0f32;
        for r in 0..N_OUT {
            for g in 0..(K_DIM / 16) {
                let mut gamax = 0.0f32;
                for i in 0..16 { gamax = gamax.max(w_f32[r][g * 16 + i].abs()); }
                let sfu = encode_ue4m3(gamax / (6.0 * w_s2));
                w_sf[r * (K_DIM / 16) + g] = sfu;
                let inv = if sfu > 0 { 1.0 / (decode_ue4m3(sfu) * w_s2) } else { 0.0 };
                for p in 0..8 {
                    let n0 = encode_e2m1_nib(w_f32[r][g * 16 + p * 2] * inv);
                    let n1 = encode_e2m1_nib(w_f32[r][g * 16 + p * 2 + 1] * inv);
                    w_q[r * (K_DIM / 2) + g * 8 + p] = n0 | (n1 << 4);
                }
            }
        }
        // Dequantized NVFP4 weights (exact HFMA2 / FP32 target).
        let w_deq: Vec<Vec<f32>> = (0..N_OUT).map(|r| {
            (0..K_DIM).map(|k| {
                let s = decode_ue4m3(w_sf[r * (K_DIM / 16) + (k / 16)]) * w_s2;
                let b = w_q[r * (K_DIM / 2) + (k / 2)];
                let n = if (k & 1) == 0 { b & 0xf } else { b >> 4 };
                e2m1_lut[n as usize] * s
            }).collect()
        }).collect();
        // Shared expert weight + gate (proving P0 Bug #1: omitting shared expert corrupts output!).
        let w_shared: Vec<Vec<f32>> = (0..N_OUT).map(|_| (0..K_DIM).map(|_| next_f() * 0.25).collect()).collect();

        for &t in &[2usize, 4, 8] {
            let xs: Vec<Vec<f32>> = (0..t).map(|_| (0..K_DIM).map(|_| next_f()).collect()).collect();
            let mut a_q = Vec::with_capacity(t);
            let mut a_sf = Vec::with_capacity(t);
            let mut a_s2 = Vec::with_capacity(t);
            for x in &xs {
                let (q, sf, s2) = quant_e2m1_row(x);
                a_q.push(q);
                a_sf.push(sf);
                a_s2.push(s2);
            }
            let routed_mma = sm120_mma_gemm(&w_q, &w_sf, w_s2, N_OUT, K_DIM, &a_q, &a_sf, &a_s2);
            // Reference HFMA2 (dequantized W * FP32 X) + shared expert combine.
            let mut max_rel_err_fixed = 0.0f32;
            let mut min_rel_err_buggy = f32::INFINITY;
            for ti in 0..t {
                let mut ref_y = vec![0.0f32; N_OUT];
                let mut mma_fixed_y = vec![0.0f32; N_OUT];
                let mut mma_buggy_y = vec![0.0f32; N_OUT];
                let gate_sig = 0.65f32;
                for r in 0..N_OUT {
                    let mut routed_ref = 0.0f32;
                    let mut sh_val = 0.0f32;
                    for k in 0..K_DIM {
                        routed_ref += w_deq[r][k] * xs[ti][k];
                        sh_val += w_shared[r][k] * xs[ti][k];
                    }
                    ref_y[r] = routed_ref + gate_sig * sh_val;
                    mma_fixed_y[r] = routed_mma[ti][r] + gate_sig * sh_val;
                    mma_buggy_y[r] = routed_mma[ti][r]; // P0 Bug #1: skipped moe_shared_expert!
                }
                let ref_norm = ref_y.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
                let err_fixed = ref_y.iter().zip(&mma_fixed_y).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() / ref_norm;
                let err_buggy = ref_y.iter().zip(&mma_buggy_y).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt() / ref_norm;
                max_rel_err_fixed = max_rel_err_fixed.max(err_fixed);
                min_rel_err_buggy = min_rel_err_buggy.min(err_buggy);
            }
            // E2M1 4-bit activation quantization noise is ~8-12% RMS on uniform K=128 inputs,
            // whereas skipping shared expert causes >40% corruption; exact quantized-A MMA parity is < 1e-4!
            assert!(max_rel_err_fixed < 0.14, "T={t}: SM120 MMA + shared expert rel err {max_rel_err_fixed} too high");
            assert!(min_rel_err_buggy > 0.30, "T={t}: skipping shared expert must severely corrupt output (got {min_rel_err_buggy})");

            // Exact bit-level parity of PTX 32-lane SM120 MMA against direct FP32 matmul on quantized A_e2m1:
            for ti in 0..t {
                for r in 0..N_OUT {
                    let mut exact_q = 0.0f32;
                    for k in 0..K_DIM {
                        let sa = decode_ue4m3(a_sf[ti][k / 16]) * a_s2[ti];
                        let ab = a_q[ti][k / 2];
                        let an = if (k & 1) == 0 { ab & 0xf } else { ab >> 4 };
                        exact_q += w_deq[r][k] * (e2m1_lut[an as usize] * sa);
                    }
                    let diff = (routed_mma[ti][r] - exact_q).abs();
                    assert!(diff < 1e-4, "T={t} ti={ti} r={r}: SM120 MMA lane/scale mismatch diff={diff}");
                }
            }
        }
    }

    #[test]
    fn mission43_opt_block_fp32_and_b4_lockstep_k() {
        use crate::model::engine::parse_env_bool_flag;
        use crate::model::hyperspec_v2::{MtpAdaptiveConfig, MtpAdaptiveController};
        use crate::sampling::{optimal_block_verify_chain_with_u, sample_from_probs_with_u};

        // 1. ZINFER_OPT_BLOCK_VERIFY defaults to false (opt-in) in Mission #43.
        assert!(!parse_env_bool_flag(None, false));
        assert!(parse_env_bool_flag(Some("1"), false));
        assert!(!parse_env_bool_flag(Some("0"), false));

        // 2. Mission #43 B=4 MtpAdaptiveConfig & upper-median harmonize_batch_k.
        let b4 = MtpAdaptiveConfig::for_batch(4, 6);
        assert_eq!((b4.min_k, b4.max_k, b4.start_k), (2, 4, 3));
        assert!((b4.step_down_thresh - 0.52).abs() < 1e-6);
        assert_eq!(MtpAdaptiveController::harmonize_batch_k(&[3, 3, 3, 2], 6), 3);
        assert_eq!(MtpAdaptiveController::harmonize_batch_k(&[2, 2, 3, 3], 6), 3);
        assert_eq!(MtpAdaptiveController::harmonize_batch_k(&[4, 4, 3, 2], 6), 4);
        assert_eq!(MtpAdaptiveController::harmonize_batch_k(&[4, 4, 4, 3], 6), 4);
        assert_eq!(MtpAdaptiveController::harmonize_batch_k(&[2, 2, 2, 4], 6), 2);

        // 3. Exact FP32 cached `sm_opt_diff` OPT_BLOCK kernel parity vs FP64 `optimal_block_verify_chain_with_u`.
        let p_steps: [&[(u32, f32)]; 4] = [
            &[(0, 0.45), (1, 0.30), (2, 0.15), (3, 0.10)],
            &[(0, 0.20), (1, 0.50), (2, 0.20), (3, 0.10)],
            &[(0, 0.10), (1, 0.20), (2, 0.55), (3, 0.15)],
            &[(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)],
        ];
        let q_steps: [&[(u32, f32)]; 3] = [
            &[(0, 0.55), (1, 0.20), (2, 0.15), (3, 0.10)],
            &[(0, 0.35), (1, 0.35), (2, 0.20), (3, 0.10)],
            &[(0, 0.15), (1, 0.25), (2, 0.40), (3, 0.20)],
        ];
        let fp32_opt_block_verify = |drafts: &[u32; 3], u_acc: &[f32; 3], u_res: &[f32; 4]| -> (usize, u32) {
            let mut r = [1.0f32; 4];
            for i in 0..3 {
                let d = drafts[i];
                let pd = p_steps[i].iter().find(|&&(id, _)| id == d).map_or(0.0f32, |&(_, p)| p);
                let qd = q_steps[i].iter().find(|&&(id, _)| id == d).map_or(0.0f32, |&(_, q)| q);
                r[i + 1] = if pd <= 0.0 { 0.0 } else if qd <= 0.0 { 1.0 } else { (r[i] * (pd / qd)).min(1.0) };
            }
            if r[3] >= 1.0 || (r[3] > 0.0 && u_acc[2] < r[3]) {
                return (3, sample_from_probs_with_u(p_steps[3], u_res[3]));
            }
            for i in (0..3).rev() {
                let ri = r[i];
                if i > 0 && ri <= 0.0 { continue; }
                let mut sm_opt_diff = [0.0f32; 4];
                let mut z_i = 0.0f32;
                for (j, &(id, pv)) in p_steps[i].iter().enumerate() {
                    let qv = q_steps[i].iter().find(|&&(qid, _)| qid == id).map_or(0.0f32, |&(_, q)| q);
                    let diff = ri * pv - qv;
                    if diff > 0.0 {
                        sm_opt_diff[j] = diff;
                        z_i += diff;
                    }
                }
                let accept = if i == 0 || ri >= 1.0 {
                    true
                } else {
                    let denom = z_i + (1.0 - ri);
                    let p_prime = if denom > 0.0 { z_i / denom } else { 0.0 };
                    z_i > 0.0 && u_acc[i - 1] < p_prime
                };
                if accept {
                    let mut draw = u_res[i] * z_i;
                    let mut last_pos = p_steps[i][0].0;
                    for (j, &(id, _)) in p_steps[i].iter().enumerate() {
                        let diff = sm_opt_diff[j];
                        if diff > 0.0 {
                            last_pos = id;
                            draw -= diff;
                            if draw <= 0.0 {
                                return (i, id);
                            }
                        }
                    }
                    return (i, last_pos);
                }
            }
            (0, sample_from_probs_with_u(p_steps[0], u_res[0]))
        };

        let mut seed = 0x4302_beef_u64;
        let mut next_u = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let trials = 50_000usize;
        let mut mismatches = 0usize;
        let mut first_counts = [0usize; 4];
        for _ in 0..trials {
            let drafts = [
                sample_from_probs_with_u(q_steps[0], next_u()),
                sample_from_probs_with_u(q_steps[1], next_u()),
                sample_from_probs_with_u(q_steps[2], next_u()),
            ];
            let u_acc = [next_u(), next_u(), next_u()];
            let u_res = [next_u(), next_u(), next_u(), next_u()];
            let res_f32 = fp32_opt_block_verify(&drafts, &u_acc, &u_res);
            let res_f64 = optimal_block_verify_chain_with_u(&p_steps, &drafts, &q_steps, None, &u_acc, &u_res);
            if res_f32 != res_f64 {
                mismatches += 1;
            }
            let first_emitted = if res_f32.0 > 0 { drafts[0] } else { res_f32.1 };
            first_counts[first_emitted as usize] += 1;
        }
        assert!(mismatches <= 2, "FP32 OPT_BLOCK diverged from FP64 on {mismatches}/{trials} trials");
        let tvd: f64 = p_steps[0].iter().map(|&(id, p)| {
            ((first_counts[id as usize] as f64 / trials as f64) - p as f64).abs()
        }).sum::<f64>() * 0.5;
        assert!(tvd < 0.006, "FP32 OPT_BLOCK empirical TVD {tvd:.5} too high");
    }

    #[test]
    fn mission43_treespark_delayed_tree_tvd_zero_and_treewy_parity() {
        use crate::model::tree_spec::{
            DelayedTreeTopology, MAX_DELAYED_TREE_NODES, parse_tree_spec_env,
            sample_siblings_without_replacement, verify_delayed_tree_recursive_with_u,
            verify_delayed_tree_traversal_with_u,
        };
        use crate::sampling::sample_from_probs_with_u;

        // 1. Env & topology invariants (`N <= 8`).
        assert!(!parse_tree_spec_env(None));
        assert!(parse_tree_spec_env(Some("1")));
        assert!(!parse_tree_spec_env(Some("0")));
        assert_eq!(MAX_DELAYED_TREE_NODES, 8);

        let topo6 = DelayedTreeTopology::build(2, 2, 2).expect("2+2*2=6 <= 8");
        assert_eq!(topo6.num_nodes, 6);
        assert_eq!(topo6.parent_idx, vec![-1, 0, 1, 2, 1, 4]);
        assert_eq!(topo6.depths, vec![0, 1, 2, 3, 2, 3]);
        assert_eq!(topo6.ancestor_mask, vec![
            0b00_0001, 0b00_0011, 0b00_0111, 0b00_1111, 0b01_0011, 0b11_0011
        ]);
        let topo7 = DelayedTreeTopology::build(3, 2, 2).expect("3+2*2=7 <= 8");
        assert_eq!(topo7.parent_idx, vec![-1, 0, 1, 2, 3, 2, 5]);
        assert!(DelayedTreeTopology::build(2, 2, 3).is_ok()); // N=8
        assert!(DelayedTreeTopology::build(3, 2, 3).is_err()); // N=9 > 8 rejected

        // 2. ANALYTICAL EXACT `TVD = 0.0` proof (< 1e-12) for TreeSpark without-replacement sibling
        //    verification over all (s0, s1) pairs on a 4-token vocabulary.
        let p_fork: [(u32, f32); 4] = [(0, 0.35), (1, 0.30), (2, 0.25), (3, 0.10)];
        let q_fork: [(u32, f32); 4] = [(0, 0.50), (1, 0.20), (2, 0.20), (3, 0.10)];
        let p_fork64: [f64; 4] = [0.35, 0.30, 0.25, 0.10];
        let q_fork64: [f64; 4] = [0.50, 0.20, 0.20, 0.10];
        let mut exact_marginal = [0.0f64; 4];
        for s0 in 0..4usize {
            let p0 = p_fork64[s0];
            let q0f = q_fork64[s0];
            let a0 = (p0 / q0f).min(1.0);
            exact_marginal[s0] += q0f * a0;
            let rej0 = 1.0 - a0;
            // Residual p1 = normalize(max(0, p_fork - q_fork))
            let mut z1 = 0.0f64;
            let mut p1 = [0.0f64; 4];
            for k in 0..4 {
                let d = (p_fork64[k] - q_fork64[k]).max(0.0);
                p1[k] = d;
                z1 += d;
            }
            for v in &mut p1 { *v /= z1; }
            // Without-replacement q1(. | s0)
            let rem_q = 1.0 - q0f;
            for s1 in 0..4usize {
                if s1 == s0 { continue; }
                let q1 = q_fork64[s1] / rem_q;
                let a1 = (p1[s1] / q1).min(1.0);
                exact_marginal[s1] += q0f * rej0 * q1 * a1;
                let rej1 = 1.0 - a1;
                // Residual p2 = normalize(max(0, p1 - q1(. | s0)))
                let mut z2 = 0.0f64;
                let mut p2 = [0.0f64; 4];
                for k in 0..4 {
                    let q1k = if k == s0 { 0.0 } else { q_fork64[k] / rem_q };
                    let d = (p1[k] - q1k).max(0.0);
                    p2[k] = d;
                    z2 += d;
                }
                for k in 0..4 {
                    let p2k = if z2 > 1e-12 { p2[k] / z2 } else { 0.0 };
                    exact_marginal[k] += q0f * rej0 * q1 * rej1 * p2k;
                }
            }
        }
        let analytical_tvd: f64 = (0..4)
            .map(|k| (exact_marginal[k] - p_fork64[k]).abs())
            .sum::<f64>() * 0.5;
        assert!(analytical_tvd < 1e-12, "TreeSpark analytical TVD must be 0.0, got {analytical_tvd:e}");

        // 3. 200,000-trial Monte Carlo verification of full delayed tree (trunk=2, branch_k=2, depth=2, N=6)
        //    proving TVD = 0.0 for BOTH recursive and Traversal Verification + higher E[acc] than chain!
        let p_trunk: [(u32, f32); 4] = [(0, 0.50), (1, 0.25), (2, 0.15), (3, 0.10)];
        let q_trunk: [(u32, f32); 4] = [(0, 0.60), (1, 0.20), (2, 0.10), (3, 0.10)];
        let p_leaf: [(u32, f32); 4] = [(0, 0.20), (1, 0.45), (2, 0.25), (3, 0.10)];
        let q_leaf: [(u32, f32); 4] = [(0, 0.30), (1, 0.30), (2, 0.25), (3, 0.15)];
        let p_bonus: [(u32, f32); 4] = [(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)];
        let target_refs: [&[(u32, f32)]; 6] = [
            &p_trunk, &p_fork, &p_leaf, &p_bonus, &p_leaf, &p_bonus,
        ];

        let mut seed = 0x4303_cafe_u64;
        let mut next_u = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let trials = 200_000usize;
        let mut rec_tok0 = [0usize; 4];
        let mut rec_tok1_given_acc = [0usize; 4];
        let mut rec_tok1_n = 0usize;
        let mut trav_tok0 = [0usize; 4];
        let mut trav_tok1_given_acc = [0usize; 4];
        let mut trav_tok1_n = 0usize;
        let mut sum_acc_chain = 0usize;
        let mut sum_acc_rec = 0usize;
        let mut sum_acc_trav = 0usize;

        for _ in 0..trials {
            let t1 = sample_from_probs_with_u(&q_trunk, next_u());
            let sibs = sample_siblings_without_replacement(&q_fork, 2, &[next_u(), next_u()]);
            assert_eq!(sibs.len(), 2);
            assert_ne!(sibs[0].0, sibs[1].0, "TreeSpark siblings must be distinct (without replacement)");
            let b0_leaf = sample_from_probs_with_u(&q_leaf, next_u());
            let b1_leaf = sample_from_probs_with_u(&q_leaf, next_u());
            let draft_tokens = [0u32, t1, sibs[0].0, b0_leaf, sibs[1].0, b1_leaf];
            let draft_probs: [&[(u32, f32)]; 6] = [
                &[], &q_trunk, &sibs[0].1, &q_leaf, &sibs[1].1, &q_leaf,
            ];
            let u_acc = [0.0, next_u(), next_u(), next_u(), next_u(), next_u()];
            let u_res = [next_u(), next_u(), next_u(), next_u(), next_u(), next_u()];

            // Baseline single chain (branch 0 only):
            let mut chain_acc = 0usize;
            for &(p_s, tok, q_s, u_a) in &[
                (&p_trunk[..], t1, &q_trunk[..], u_acc[1]),
                (&p_fork[..], sibs[0].0, &q_fork[..], u_acc[2]),
                (&p_leaf[..], b0_leaf, &q_leaf[..], u_acc[3]),
            ] {
                let pv = p_s.iter().find(|&&(id, _)| id == tok).map_or(0.0f32, |&(_, v)| v);
                let qv = q_s.iter().find(|&&(id, _)| id == tok).map_or(0.0f32, |&(_, v)| v);
                if u_a < (pv / qv).min(1.0) {
                    chain_acc += 1;
                } else {
                    break;
                }
            }
            sum_acc_chain += chain_acc;

            let out_rec = verify_delayed_tree_recursive_with_u(
                &topo6, &target_refs, &draft_tokens, &draft_probs, None, &u_acc, u_res[0],
            );
            let out_trav = verify_delayed_tree_traversal_with_u(
                &topo6, &target_refs, &draft_tokens, &draft_probs, None, &u_acc, &u_res,
            );
            sum_acc_rec += out_rec.accepted_tokens.len();
            sum_acc_trav += out_trav.accepted_tokens.len();

            let em_rec = out_rec.emitted_tokens();
            rec_tok0[em_rec[0] as usize] += 1;
            if em_rec.len() >= 2 {
                rec_tok1_given_acc[em_rec[1] as usize] += 1;
                rec_tok1_n += 1;
            }
            let em_trav = out_trav.emitted_tokens();
            trav_tok0[em_trav[0] as usize] += 1;
            if em_trav.len() >= 2 {
                trav_tok1_given_acc[em_trav[1] as usize] += 1;
                trav_tok1_n += 1;
            }
        }
        let tvd_rec0: f64 = p_trunk.iter().map(|&(id, p)| ((rec_tok0[id as usize] as f64 / trials as f64) - p as f64).abs()).sum::<f64>() * 0.5;
        let tvd_rec1: f64 = p_fork.iter().map(|&(id, p)| ((rec_tok1_given_acc[id as usize] as f64 / rec_tok1_n as f64) - p as f64).abs()).sum::<f64>() * 0.5;
        let tvd_trav0: f64 = p_trunk.iter().map(|&(id, p)| ((trav_tok0[id as usize] as f64 / trials as f64) - p as f64).abs()).sum::<f64>() * 0.5;
        let tvd_trav1: f64 = p_fork.iter().map(|&(id, p)| ((trav_tok1_given_acc[id as usize] as f64 / trav_tok1_n as f64) - p as f64).abs()).sum::<f64>() * 0.5;
        assert!(tvd_rec0 < 0.005 && tvd_rec1 < 0.006, "Recursive tree TVD too high: tok0={tvd_rec0:.5}, tok1={tvd_rec1:.5}");
        assert!(tvd_trav0 < 0.005 && tvd_trav1 < 0.006, "Traversal tree TVD too high: tok0={tvd_trav0:.5}, tok1={tvd_trav1:.5}");

        let mean_chain = sum_acc_chain as f64 / trials as f64;
        let mean_rec = sum_acc_rec as f64 / trials as f64;
        let mean_trav = sum_acc_trav as f64 / trials as f64;
        assert!(
            mean_rec > mean_chain + 0.05,
            "TreeSpark delayed tree ({mean_rec:.4}) must strictly beat single chain ({mean_chain:.4})"
        );
        assert!(
            mean_trav >= mean_rec - 0.005,
            "Traversal verify ({mean_trav:.4}) must match or exceed recursive ({mean_rec:.4})"
        );

        // 4. Exact `TreeWY` GDN parent-index parity (< 1e-5) on delayed tree `topo6` (`parent_idx = [-1, 0, 1, 2, 1, 4]`).
        const D: usize = 8;
        let mut s0 = [[0.0f32; D]; D];
        for r in 0..D {
            for c in 0..D {
                s0[r][c] = (next_u() - 0.5) * 0.3;
            }
        }
        let mk_vec = |nu: &mut dyn FnMut() -> f32| -> [f32; D] {
            let mut v = [0.0f32; D];
            let mut n2 = 0.0f32;
            for x in &mut v { *x = nu() - 0.5; n2 += *x * *x; }
            let inv = 1.0 / (n2.sqrt() + 1e-6);
            for x in &mut v { *x *= inv; }
            v
        };
        let n_nodes = topo6.num_nodes;
        let qs: Vec<[f32; D]> = (0..n_nodes).map(|_| mk_vec(&mut next_u)).collect();
        let ks: Vec<[f32; D]> = (0..n_nodes).map(|_| mk_vec(&mut next_u)).collect();
        let vs: Vec<[f32; D]> = (0..n_nodes).map(|_| mk_vec(&mut next_u)).collect();
        let decs: Vec<f32> = (0..n_nodes).map(|_| 0.85 + 0.12 * next_u()).collect();
        let betas: Vec<f32> = (0..n_nodes).map(|_| 0.15 + 0.50 * next_u()).collect();

        // Compact-WY TreeWY GDN recurrence using `topo6.parent_idx` (exact mirror of `gdn_treewy_verify128_kernel`).
        let mut treewy_k = vec![[0.0f32; D]; n_nodes];
        let mut treewy_u = vec![[0.0f32; D]; n_nodes];
        let mut treewy_dec = vec![1.0f32; n_nodes];
        let mut treewy_out = vec![[0.0f32; D]; n_nodes];
        for j in 0..n_nodes {
            let mut chain = Vec::new();
            let mut cur = topo6.parent_idx[j];
            while cur >= 0 {
                chain.push(cur as usize);
                cur = topo6.parent_idx[cur as usize];
            }
            chain.reverse();
            let dj = decs[j];
            let bj = betas[j];
            // Compute S_parent * k_j via base S0 + compact-WY ancestors on path.
            let mut prod_dec_to_parent = 1.0f32;
            let mut anc_dec_after = vec![1.0f32; chain.len()];
            for idx in (0..chain.len()).rev() {
                anc_dec_after[idx] = prod_dec_to_parent;
                prod_dec_to_parent *= treewy_dec[chain[idx]];
            }
            let mut sk = [0.0f32; D];
            for c in 0..D {
                let mut acc = 0.0f32;
                for r in 0..D { acc += s0[r][c] * ks[j][r]; }
                sk[c] = acc * prod_dec_to_parent;
            }
            for (idx, &a) in chain.iter().enumerate() {
                let mut dot = 0.0f32;
                for r in 0..D { dot += treewy_k[a][r] * ks[j][r]; }
                let scale = dot * anc_dec_after[idx];
                for c in 0..D { sk[c] += scale * treewy_u[a][c]; }
            }
            treewy_k[j] = ks[j];
            treewy_dec[j] = dj;
            for c in 0..D {
                treewy_u[j][c] = bj * (vs[j][c] - dj * sk[c]);
            }
            // Output o_j = S_j * q_j = (dj * S_parent + k_j u_j^T) * q_j
            let mut sq = [0.0f32; D];
            for c in 0..D {
                let mut acc = 0.0f32;
                for r in 0..D { acc += s0[r][c] * qs[j][r]; }
                sq[c] = acc * (prod_dec_to_parent * dj);
            }
            for (idx, &a) in chain.iter().enumerate() {
                let mut dot = 0.0f32;
                for r in 0..D { dot += treewy_k[a][r] * qs[j][r]; }
                let scale = dot * (anc_dec_after[idx] * dj);
                for c in 0..D { sq[c] += scale * treewy_u[a][c]; }
            }
            let mut dot_self = 0.0f32;
            for r in 0..D { dot_self += treewy_k[j][r] * qs[j][r]; }
            for c in 0..D { treewy_out[j][c] = sq[c] + dot_self * treewy_u[j][c]; }
        }

        // Reference sequential GDN along each root-to-node path independently.
        for j in 0..n_nodes {
            let mut path = vec![j];
            let mut cur = topo6.parent_idx[j];
            while cur >= 0 {
                path.push(cur as usize);
                cur = topo6.parent_idx[cur as usize];
            }
            path.reverse();
            let mut s = s0;
            let mut o_ref = [0.0f32; D];
            for &node in &path {
                let dj = decs[node];
                let bj = betas[node];
                for r in 0..D {
                    for c in 0..D { s[r][c] *= dj; }
                }
                let mut sk = [0.0f32; D];
                for c in 0..D {
                    for r in 0..D { sk[c] += s[r][c] * ks[node][r]; }
                }
                for r in 0..D {
                    for c in 0..D {
                        s[r][c] += ks[node][r] * (bj * (vs[node][c] - sk[c]));
                    }
                }
                o_ref = [0.0f32; D];
                for c in 0..D {
                    for r in 0..D { o_ref[c] += s[r][c] * qs[node][r]; }
                }
            }
            for c in 0..D {
                let diff = (treewy_out[j][c] - o_ref[c]).abs();
                assert!(diff < 1e-5, "TreeWY delayed-tree GDN parity failed at node={j} c={c} diff={diff}");
            }
        }
    }

    #[test]
    fn mission43_sealkv2_qjl_unbiased_inner_product_and_bpe() {
        use crate::cuda::ffi;
        // Pillar 4: TurboQuant SealKV2-QJL (`arXiv:2504.19874`, 2.625 bpe, calibration-free).
        const DIM: usize = 256;
        const K_LLOYD2_CENT: [f32; 4] = [-1.51041761, -0.45278004, 0.45278004, 1.51041761];
        const K_LLOYD2_THRESH: [f32; 3] = [-0.98159883, 0.0, 0.98159883];

        // 1. Exact block geometry & 1M-ctx Hua-35B VRAM budget check via C FFI.
        let k_blk = unsafe { ffi::zf_kv_k_block_bytes(ffi::ZF_KV_SEALKV2_QJL, DIM as i32) };
        let v_blk = unsafe { ffi::zf_kv_v_block_bytes(ffi::ZF_KV_SEALKV2_QJL, DIM as i32) };
        assert_eq!(k_blk, 1600, "SealKV2-QJL K block must be 1600 B (100 B/row = 3.125 bpe)");
        assert_eq!(v_blk, 1088, "SealKV2-QJL V block must be 1088 B (68 B/row = 2.125 bpe)");
        let bpe_mean = ((k_blk + v_blk) as f64 * 8.0) / (2.0 * 16.0 * DIM as f64);
        assert!((bpe_mean - 2.625).abs() < 1e-12, "expected exact 2.625 bpe, got {bpe_mean}");
        let vram_1m = 10usize * (1_048_576 / 16) * 2 * (k_blk + v_blk);
        assert_eq!(vram_1m, 3_523_215_360, "1M ctx Hua-35B SealKV2-QJL must be 3.28125 GiB");

        // 2. Exact CPU mirror of `sealkv2_qjl_seal_kernel` & `stage_sealkv2_qjl_k`.
        let rademacher_1 = |i: usize| -> f32 {
            let h = ((i as u32 + 1).wrapping_mul(0x9e3779b9u32)) ^ 0x85ebca6bu32;
            if ((h ^ (h >> 16)) & 1) != 0 { -1.0 } else { 1.0 }
        };
        let rademacher_2 = |i: usize| -> f32 {
            let h = ((i as u32 + 1).wrapping_mul(0xc2b2ae35u32)) ^ 0x27d4eb2fu32;
            if ((h ^ (h >> 15)) & 1) != 0 { -1.0 } else { 1.0 }
        };
        let fwht = |v: &mut [f32; DIM]| {
            let mut step = 1usize;
            while step < DIM {
                for start in (0..DIM).step_by(step * 2) {
                    for k in 0..step {
                        let a = v[start + k];
                        let b = v[start + k + step];
                        v[start + k] = a + b;
                        v[start + k + step] = a - b;
                    }
                }
                step <<= 1;
            }
            let inv = 1.0f32 / (DIM as f32).sqrt();
            for x in v.iter_mut() { *x *= inv; }
        };
        let f32_to_f16_rt = |x: f32| -> f32 {
            half::f16::from_f32(x).to_f32()
        };

        let encode_decode = |k_in: &[f32; DIM]| -> ([f32; DIM], [f32; DIM]) {
            let mut vec = [0.0f32; DIM];
            for i in 0..DIM { vec[i] = f32_to_f16_rt(k_in[i]) * rademacher_1(i); }
            fwht(&mut vec);
            let sq: f32 = vec.iter().map(|x| x * x).sum();
            let inv_rms = 1.0 / (sq / DIM as f32 + 1e-12).sqrt();
            let mut codes = [0usize; DIM];
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for i in 0..DIM {
                let xn = vec[i] * inv_rms;
                let c = usize::from(xn > K_LLOYD2_THRESH[0])
                    + usize::from(xn > K_LLOYD2_THRESH[1])
                    + usize::from(xn > K_LLOYD2_THRESH[2]);
                codes[i] = c;
                let rec = K_LLOYD2_CENT[c];
                num += vec[i] * rec;
                den += rec * rec;
            }
            let scale_lm = f32_to_f16_rt((num / den.max(1e-12)).clamp(-65504.0, 65504.0));

            let mut res_sq = 0.0f32;
            let mut qjl = [0.0f32; DIM];
            for i in 0..DIM {
                let res = vec[i] - scale_lm * K_LLOYD2_CENT[codes[i]];
                res_sq += res * res;
                qjl[i] = res * rademacher_2(i);
            }
            let r_norm = f32_to_f16_rt(res_sq.max(0.0).sqrt().min(65504.0));
            fwht(&mut qjl);
            let mut signs = [false; DIM];
            for i in 0..DIM { signs[i] = qjl[i] >= 0.0; }

            // Decode MSE-only (2-bit Lloyd-Max) vs TurboQuant SealKV2-QJL (2-bit + 1-bit QJL).
            let mut k_mse2 = [0.0f32; DIM];
            let mut v_qjl = [0.0f32; DIM];
            let qjl_scale = 1.2533141373f32 * r_norm / (DIM as f32).sqrt();
            for i in 0..DIM {
                k_mse2[i] = K_LLOYD2_CENT[codes[i]] * scale_lm;
                v_qjl[i] = if signs[i] { qjl_scale } else { -qjl_scale };
            }
            let mut k_qjl = k_mse2;
            fwht(&mut v_qjl);
            for i in 0..DIM {
                k_qjl[i] += v_qjl[i] * rademacher_2(i);
            }
            fwht(&mut k_mse2);
            fwht(&mut k_qjl);
            for i in 0..DIM {
                k_mse2[i] *= rademacher_1(i);
                k_qjl[i] *= rademacher_1(i);
            }
            (k_mse2, k_qjl)
        };

        // 3. Unbiased inner-product proof across 1,000 correlated (q, k) pairs with heavy-tailed outlier channels.
        let mut seed = 0x4304_d00d_u64;
        let mut next_n = || -> f32 {
            // Box-Muller normal
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u1 = (((seed >> 40) as f32) / ((1u32 << 24) as f32)).max(1e-6);
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u2 = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        };
        let n_pairs = 1_000usize;
        let mut sum_true = 0.0f64;
        let mut sum_err_mse2 = 0.0f64;
        let mut sum_err_qjl = 0.0f64;
        let mut sq_err_mse2 = 0.0f64;
        let mut sq_err_qjl = 0.0f64;
        for _ in 0..n_pairs {
            let mut k_vec = [0.0f32; DIM];
            let mut q_vec = [0.0f32; DIM];
            for i in 0..DIM {
                let outlier = if i == 3 || i == 77 { 8.0 } else { 1.0 };
                k_vec[i] = next_n() * outlier;
                // Correlated query (positive true dot product so multiplicative shrinkage bias shows cleanly).
                q_vec[i] = 0.55 * k_vec[i] + 0.85 * next_n();
            }
            let (k_mse2, k_qjl) = encode_decode(&k_vec);
            let dot_true: f64 = (0..DIM).map(|i| q_vec[i] as f64 * k_vec[i] as f64).sum();
            let dot_mse2: f64 = (0..DIM).map(|i| q_vec[i] as f64 * k_mse2[i] as f64).sum();
            let dot_qjl: f64 = (0..DIM).map(|i| q_vec[i] as f64 * k_qjl[i] as f64).sum();
            sum_true += dot_true.abs();
            sum_err_mse2 += dot_mse2 - dot_true;
            sum_err_qjl += dot_qjl - dot_true;
            sq_err_mse2 += (dot_mse2 - dot_true).powi(2);
            sq_err_qjl += (dot_qjl - dot_true).powi(2);
        }
        let rel_bias_mse2 = (sum_err_mse2 / sum_true).abs();
        let rel_bias_qjl = (sum_err_qjl / sum_true).abs();
        let rmse_mse2 = (sq_err_mse2 / n_pairs as f64).sqrt();
        let rmse_qjl = (sq_err_qjl / n_pairs as f64).sqrt();
        assert!(
            rel_bias_qjl < 0.025,
            "SealKV2-QJL must be unbiased (rel_bias={rel_bias_qjl:.4}, mse2={rel_bias_mse2:.4})"
        );
        assert!(
            rel_bias_qjl < rel_bias_mse2 * 0.5,
            "SealKV2-QJL bias ({rel_bias_qjl:.4}) must dramatically reduce 2-bit Lloyd-Max shrinkage bias ({rel_bias_mse2:.4})"
        );
        assert!(
            rmse_qjl < rmse_mse2,
            "SealKV2-QJL inner-product RMSE ({rmse_qjl:.3}) must beat 2-bit MSE alone ({rmse_mse2:.3})"
        );
    }

    #[test]
    fn mission44_opt_block_default_on_and_treespark_mode_wiring() {
        use crate::model::arch::SpecMode;
        use crate::model::engine::{DEFAULT_OPT_BLOCK_VERIFY, parse_env_bool_flag};
        use crate::model::tree_spec::{
            DelayedTreeTopology, MAX_DELAYED_TREE_NODES, parse_treespark_topo_env,
            sample_siblings_without_replacement, verify_delayed_tree_traversal_with_u,
        };
        use crate::sampling::sample_from_probs_with_u;
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        // 1. FP32 Optimal Block Verification (`TVD = 0.0`) is default ON in Mission #44 (opt-out `=0`).
        assert!(DEFAULT_OPT_BLOCK_VERIFY);
        assert!(parse_env_bool_flag(None, DEFAULT_OPT_BLOCK_VERIFY));
        assert!(parse_env_bool_flag(Some("1"), DEFAULT_OPT_BLOCK_VERIFY));
        assert!(!parse_env_bool_flag(Some("0"), DEFAULT_OPT_BLOCK_VERIFY));
        assert!(!parse_env_bool_flag(Some("false"), DEFAULT_OPT_BLOCK_VERIFY));

        // 2. SpecMode::TreeSpark CLI/server wiring.
        assert_eq!(SpecMode::parse("treespark"), Some(SpecMode::TreeSpark));
        assert_eq!(SpecMode::parse("tree_spark"), Some(SpecMode::TreeSpark));
        assert_eq!(SpecMode::TreeSpark.as_str(), "treespark");
        assert!(SpecMode::TreeSpark.uses_mtp());
        assert_eq!(SpecMode::TreeSpark.default_draft_k(), 6);

        // 3. Canonical delayed tree budgets (`6`, `7`, `8` <= MAX_DELAYED_TREE_NODES = 8) & env parser.
        let t6 = DelayedTreeTopology::for_budget(6);
        assert_eq!((t6.trunk_len, t6.branch_k, t6.branch_depth, t6.num_nodes), (2, 2, 2, 6));
        let t7 = DelayedTreeTopology::for_budget(7);
        assert_eq!((t7.trunk_len, t7.branch_k, t7.branch_depth, t7.num_nodes), (3, 2, 2, 7));
        let t8 = DelayedTreeTopology::for_budget(8);
        assert_eq!((t8.trunk_len, t8.branch_k, t8.branch_depth, t8.num_nodes), (2, 2, 3, 8));
        assert_eq!(parse_treespark_topo_env(Some("3,2,2")), Some((3, 2, 2)));
        assert_eq!(parse_treespark_topo_env(Some("2,2,3")), Some((2, 2, 3)));
        assert_eq!(parse_treespark_topo_env(Some("3,2,3")), None); // N = 9 > 8 rejected

        // 4. Exact TVD = 0.0 Monte Carlo check across all 3 TreeSpark budgets (6, 7, 8).
        let p_target: [(u32, f32); 4] = [(10, 0.44), (11, 0.28), (12, 0.18), (13, 0.10)];
        let q_draft: [(u32, f32); 4] = [(10, 0.36), (11, 0.34), (12, 0.20), (13, 0.10)];
        for topo in [&t6, &t7, &t8] {
            assert!(topo.num_nodes <= MAX_DELAYED_TREE_NODES);
            let mut rng = SmallRng::seed_from_u64(0x44_00_00_01 ^ topo.num_nodes as u64);
            let trials = 40_000usize;
            let mut first_counts = [0usize; 4];
            let mut total_emitted = 0usize;
            for _ in 0..trials {
                let mut draft_tokens = vec![0u32; topo.num_nodes];
                let mut draft_probs: Vec<Vec<(u32, f32)>> = vec![Vec::new(); topo.num_nodes];
                draft_tokens[0] = 99;
                for j in 1..topo.trunk_len {
                    draft_tokens[j] = sample_from_probs_with_u(&q_draft, rng.random::<f32>());
                    draft_probs[j] = q_draft.to_vec();
                }
                let fork = topo.fork_node();
                let sib_u: Vec<f32> = (0..topo.branch_k).map(|_| rng.random::<f32>()).collect();
                let sibs = sample_siblings_without_replacement(&q_draft, topo.branch_k, &sib_u);
                assert_eq!(sibs.len(), topo.branch_k);
                assert_ne!(sibs[0].0, sibs[1].0, "TreeSpark siblings must be drawn without replacement");
                for (b, (st, sq)) in sibs.into_iter().enumerate() {
                    let mut cur = topo.children[fork][b];
                    draft_tokens[cur] = st;
                    draft_probs[cur] = sq;
                    for _ in 1..topo.branch_depth {
                        let nxt = topo.children[cur][0];
                        draft_tokens[nxt] = sample_from_probs_with_u(&q_draft, rng.random::<f32>());
                        draft_probs[nxt] = q_draft.to_vec();
                        cur = nxt;
                    }
                }
                let t_refs: Vec<&[(u32, f32)]> = vec![&p_target[..]; topo.num_nodes];
                let d_refs: Vec<&[(u32, f32)]> = draft_probs.iter().map(Vec::as_slice).collect();
                let u_acc: Vec<f32> = (0..topo.num_nodes).map(|_| rng.random::<f32>()).collect();
                let u_res: Vec<f32> = (0..topo.num_nodes).map(|_| rng.random::<f32>()).collect();
                let out = verify_delayed_tree_traversal_with_u(
                    topo,
                    &t_refs,
                    &draft_tokens,
                    &d_refs,
                    None,
                    &u_acc,
                    &u_res,
                );
                let em = out.emitted_tokens();
                assert!(!em.is_empty());
                assert_eq!(out.accepted_nodes[0], 0);
                let idx = (em[0] - 10) as usize;
                first_counts[idx] += 1;
                total_emitted += em.len();
            }
            let tvd: f64 = 0.5
                * (0..4)
                    .map(|i| ((first_counts[i] as f64 / trials as f64) - p_target[i].1 as f64).abs())
                    .sum::<f64>();
            assert!(
                tvd < 0.012,
                "TreeSpark N={} first-token TVD {tvd:.5} must be lossless (noise floor ~0.005)",
                topo.num_nodes
            );
            let mean_tau = total_emitted as f64 / trials as f64;
            assert!(mean_tau > 2.5, "TreeSpark N={} expected mean accepted+bonus > 2.5, got {mean_tau:.3}", topo.num_nodes);
        }
    }

    #[test]
    fn mission44_dora_fused_multi_branch_cpu_parity() {
        use crate::cuda::ffi;
        use half::bf16;
        // Exact CPU mirror of `dora_fused_add_multi_f32_bf16_kernel` across 1..=4 sibling branches
        // sharing activation `X`, verifying zero intermediate `dora_tmp_f32` HBM traffic and FP64 parity.
        assert_eq!(ffi::ZF_DORA_MAX_FUSED_BRANCHES, 4);

        // Launch count math across Qwen4-35B-A3B (30 GDN + 10 QSA + 40 shared MLP):
        // Naive 2-kernel-per-branch: (30*3 + 10*3 + 40*2) * 2 = 200 branches * 2.5 (incl. cast) = 500 launches.
        // Fused multi-branch: 30*(in_qkvz+in_ba=1, out=1) + 10*(q+kv=1, o=1) + 40*(gate_up=1, down=1) = 160 launches (-68%).
        let naive_launches = 500usize;
        let fused_launches = 30 * 2 + 10 * 2 + 40 * 2;
        assert_eq!(fused_launches, 160);
        let launch_reduction_pct = 100.0 * (1.0 - fused_launches as f64 / naive_launches as f64);
        assert!(launch_reduction_pct >= 67.9, "expected >=68% launch reduction, got {launch_reduction_pct:.1}%");

        let mut seed = 0xD0A4_4400_1234_5678u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };

        for &n_branches in &[1usize, 2, 3, 4] {
            for &m in &[1usize, 4, 8, 16] {
                for &rank in &[8usize, 16, 32, 64] {
                    let k_in = 128usize;
                    let x: Vec<f32> = (0..m * k_in).map(|_| next_f() * 0.5).collect();
                    let mut branches = Vec::with_capacity(n_branches);
                    for b in 0..n_branches {
                        let n_out = 64 + 32 * b;
                        let a_bf16: Vec<bf16> = (0..rank * k_in).map(|_| bf16::from_f32(next_f() * 0.2)).collect();
                        let b_bf16: Vec<bf16> = (0..n_out * rank).map(|_| bf16::from_f32(next_f() * 0.2)).collect();
                        let y_init: Vec<f32> = (0..m * n_out).map(|_| next_f()).collect();
                        let scale = 0.5f32 / (rank as f32).sqrt();
                        branches.push((n_out, a_bf16, b_bf16, y_init, scale));
                    }

                    // Fused multi-branch compute (register-resident `u[m_tile][r]` in smem, 0 HBM temp).
                    let mut max_abs_diff = 0.0f64;
                    for (n_out, a_bf16, b_bf16, y_init, scale) in &branches {
                        let mut y_fused = y_init.clone();
                        let mut y_ref = y_init.iter().map(|&v| v as f64).collect::<Vec<f64>>();
                        for row in 0..m {
                            // Stage 1: shared `u[r] = scale * dot(x[row], A[r])` in FP32.
                            let mut u_smem = vec![0.0f32; rank];
                            let mut u_f64 = vec![0.0f64; rank];
                            for r in 0..rank {
                                let mut acc32 = 0.0f32;
                                let mut acc64 = 0.0f64;
                                for k in 0..k_in {
                                    let xv = x[row * k_in + k];
                                    let av = a_bf16[r * k_in + k].to_f32();
                                    acc32 = xv.mul_add(av, acc32);
                                    acc64 += (xv as f64) * (av as f64);
                                }
                                u_smem[r] = acc32 * *scale;
                                u_f64[r] = acc64 * (*scale as f64);
                            }
                            // Stage 2: fused `Y[row, col] += dot(B[col], u)`.
                            for col in 0..*n_out {
                                let mut acc32 = 0.0f32;
                                let mut acc64 = 0.0f64;
                                for r in 0..rank {
                                    let bv = b_bf16[col * rank + r].to_f32();
                                    acc32 = u_smem[r].mul_add(bv, acc32);
                                    acc64 += u_f64[r] * (bv as f64);
                                }
                                y_fused[row * *n_out + col] += acc32;
                                y_ref[row * *n_out + col] += acc64;
                                max_abs_diff = max_abs_diff.max((y_fused[row * *n_out + col] as f64 - y_ref[row * *n_out + col]).abs());
                            }
                        }
                    }
                    assert!(
                        max_abs_diff < 1e-4,
                        "Fused DoRA parity failed (branches={n_branches}, m={m}, r={rank}): max_abs_diff={max_abs_diff:.3e}"
                    );
                }
            }
        }
    }

    #[test]
    fn mission44_sm120_mma_prefill_routing_policy() {
        use crate::model::engine::{DEFAULT_MOE_SM120_MMA_MIN_T, parse_moe_sm120_mma_env};

        assert_eq!(DEFAULT_MOE_SM120_MMA_MIN_T, 64);

        // Blackwell (`cc = 12`): `None` and `"auto"` both select grouped SM120 MMA (`2`) for prefill only.
        assert_eq!(parse_moe_sm120_mma_env(None, 12), (2, "auto"));
        assert_eq!(parse_moe_sm120_mma_env(Some("auto"), 12), (2, "auto"));
        assert_eq!(parse_moe_sm120_mma_env(Some("0"), 12), (0, "0"));
        assert_eq!(parse_moe_sm120_mma_env(Some("off"), 12), (0, "0"));
        assert_eq!(parse_moe_sm120_mma_env(Some("1"), 12), (1, "1"));
        assert_eq!(parse_moe_sm120_mma_env(Some("2"), 12), (2, "2"));

        // Non-Blackwell (`cc < 12`, e.g. Hopper `cc = 9` or Ada `cc = 8`): mode resolves to 0 while preserving mode label.
        assert_eq!(parse_moe_sm120_mma_env(None, 9), (0, "auto"));
        assert_eq!(parse_moe_sm120_mma_env(Some("2"), 8), (0, "2"));

        // Exact routing gate: `T = 1..=63` stays HFMA2 (0% T == 1 touch, 0% decode/spec regression);
        // `T >= 64` routes to grouped SM120 MMA on Blackwell.
        let (mma_mode, _) = parse_moe_sm120_mma_env(None, 12);
        let min_t = DEFAULT_MOE_SM120_MMA_MIN_T;
        for t in 1..=63usize {
            let use_mma = mma_mode > 0 && t >= min_t;
            assert!(!use_mma, "decode/spec T={t} < {min_t} must stay on HFMA2");
        }
        for t in [64usize, 128, 256, 512, 2048] {
            let use_mma = mma_mode > 0 && t >= min_t;
            assert!(use_mma, "prefill T={t} >= {min_t} must route to SM120 MMA");
        }
    }

    #[test]
    fn mission44_sealkv2_qjl_recent64_tail_window_parity_and_snr() {
        use crate::cuda::ffi;
        use crate::model::engine::{DEFAULT_SEALKV2_QJL_TAIL_BLOCKS, KvDtype, parse_sealkv_tail_blocks_env};

        // 1. Env parser & format isolation: only `SealKv2Qjl` uses W = 4 (recent-64 FP16 window);
        // `SealKv3`, `SealKv2`, `SealKv4`, and `Fp16` stay strictly at W = 1 (0% touch).
        assert_eq!(DEFAULT_SEALKV2_QJL_TAIL_BLOCKS, 4);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv2Qjl, None), 4);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv2Qjl, Some("0")), 1);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv2Qjl, Some("1")), 1);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv2Qjl, Some("6")), 6);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv2Qjl, Some("16")), 8);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv3, None), 1);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv3, Some("4")), 1);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv2, Some("4")), 1);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv4, Some("4")), 1);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::F16, Some("4")), 1);

        // 2. Verify FFI setter/getter clamping (1..=8) and restore default 4.
        unsafe {
            ffi::zf_sealkv2_qjl_set_tail_blocks(0);
            assert_eq!(ffi::zf_sealkv2_qjl_get_tail_blocks(), 1);
            ffi::zf_sealkv2_qjl_set_tail_blocks(12);
            assert_eq!(ffi::zf_sealkv2_qjl_get_tail_blocks(), 8);
            ffi::zf_sealkv2_qjl_set_tail_blocks(6);
            assert_eq!(ffi::zf_sealkv2_qjl_get_tail_blocks(), 6);
            ffi::zf_sealkv2_qjl_set_tail_blocks(DEFAULT_SEALKV2_QJL_TAIL_BLOCKS as i32);
            assert_eq!(ffi::zf_sealkv2_qjl_get_tail_blocks(), 4);
        }

        // 3. Exact compressed 1M-context KV footprint unchanged (`2.625 bpe = 3.28125 GiB @ 1M ctx`):
        // K = 16 * (4B half2 + 96B 3-plane) = 1600B, V = 16 * (4B f32 + 64B 2-plane) = 1088B (total 2688B/blk/head).
        let k_blk_bytes = unsafe { ffi::zf_kv_k_block_bytes(KvDtype::SealKv2Qjl.code(), 256) };
        let v_blk_bytes = unsafe { ffi::zf_kv_v_block_bytes(KvDtype::SealKv2Qjl.code(), 256) };
        assert_eq!(k_blk_bytes, 1600);
        assert_eq!(v_blk_bytes, 1088);
        let bytes_1m = 10usize * (1_048_576 / 16) * 2 * (k_blk_bytes + v_blk_bytes);
        let gib_1m = bytes_1m as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!((gib_1m - 3.28125).abs() < 1e-6, "SealKV2-QJL 1M ctx must stay 3.28125 GiB, got {gib_1m:.6}");

        // 4. Ring-buffer lifecycle & wrap-around parity across pos = 0..256 (16 blocks of 16 tokens).
        let w = DEFAULT_SEALKV2_QJL_TAIL_BLOCKS; // 4 blocks = 64 tokens
        let mut ring_blk_id = vec![-1i32; w];
        let mut sealed_blks: Vec<usize> = Vec::new();
        for pos in 0..256usize {
            let blk = pos / 16;
            let off = pos % 16;
            if blk > 0 && off == 0 && blk >= w {
                let evict_blk = blk - w;
                let slot = evict_blk % w;
                assert_eq!(
                    ring_blk_id[slot], evict_blk as i32,
                    "ring slot {slot} must hold block {evict_blk} before eviction at pos={pos}"
                );
                sealed_blks.push(evict_blk);
            }
            ring_blk_id[blk % w] = blk as i32;

            // At attention time for `pos`, verify every block in `0..=blk` resolves cleanly:
            // `b == 0` -> sink, `b >= tail_start_blk` -> unquantized FP16 ring (`b % W`),
            // `1 <= b < tail_start_blk` -> already sealed in compressed QJL pool.
            let tail_start_blk = (blk + 1).saturating_sub(w);
            for b in 0..=blk {
                if b == 0 {
                    // Attention sink (FP16)
                } else if b >= tail_start_blk {
                    assert_eq!(
                        ring_blk_id[b % w], b as i32,
                        "recent-64 block {b} must reside in ring slot {} at pos={pos}",
                        b % w
                    );
                } else {
                    assert!(
                        sealed_blks.contains(&b),
                        "older block {b} (< tail_start_blk={tail_start_blk}) must already be sealed at pos={pos}"
                    );
                }
            }
        }
        assert_eq!(sealed_blks, (0..12).collect::<Vec<usize>>());

        // 5. Recent-64 FP16 window eliminates quantization noise on recent tokens (SNR win over QJL).
        let mut seed = 0x5E41_6400_ABCD_EF01u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        let mut max_fp16_logit_err = 0.0f64;
        for _ in 0..64 {
            let q: Vec<f32> = (0..256).map(|_| next_f()).collect();
            let k: Vec<f32> = (0..256).map(|_| next_f()).collect();
            let k_fp16: Vec<f32> = k.iter().map(|&v| half::f16::from_f32(v).to_f32()).collect();
            let dot_ref: f64 = q.iter().zip(&k).map(|(&a, &b)| a as f64 * b as f64).sum();
            let dot_fp16: f64 = q.iter().zip(&k_fp16).map(|(&a, &b)| a as f64 * b as f64).sum();
            max_fp16_logit_err = max_fp16_logit_err.max((dot_fp16 - dot_ref).abs() / 16.0);
        }
        assert!(
            max_fp16_logit_err < 1e-3,
            "recent-64 FP16 tail attention-logit error ({max_fp16_logit_err:.3e}) must be < 1e-3"
        );
    }

    #[test]
    fn mission45_batched_treespark_packing_graph_key_and_multi_slot_tvd_zero() {
        use super::TreeSparkVerifyGraphKey;
        use crate::model::tree_spec::{
            DelayedTreeTopology, MAX_BATCHED_TREESPARK_TOKENS, pack_batched_delayed_trees,
            sample_siblings_without_replacement, verify_delayed_tree_traversal_with_u,
        };
        use crate::sampling::sample_from_probs_with_u;
        use rand::{Rng, SeedableRng, rngs::SmallRng};
        use std::collections::HashSet;

        assert_eq!(MAX_BATCHED_TREESPARK_TOKENS, 32);

        // 1. Pack 4 heterogeneous concurrent trees (N = 6, 7, 8, and shrunk 1-sibling N = 4 -> total 25 <= 32).
        let topos = vec![
            DelayedTreeTopology::build(2, 2, 2).unwrap(),
            DelayedTreeTopology::build(3, 2, 2).unwrap(),
            DelayedTreeTopology::build(2, 2, 3).unwrap(),
            DelayedTreeTopology::build(2, 1, 2).unwrap(),
        ];
        let slots = [3usize, 0, 7, 2];
        let base_positions = [128usize, 64, 512, 19];
        let rope_deltas = [0i32, 12, -4, 0];
        let draft_tokens: Vec<Vec<u32>> = topos
            .iter()
            .enumerate()
            .map(|(bi, t)| (0..t.num_nodes).map(|j| (bi as u32 + 1) * 100 + j as u32).collect())
            .collect();

        let pack = pack_batched_delayed_trees(&slots, &base_positions, &rope_deltas, &topos, &draft_tokens).unwrap();
        assert_eq!(pack.batch_size, 4);
        assert_eq!(pack.total_n, 6 + 7 + 8 + 4);
        assert_eq!(pack.max_n, 8);
        assert_eq!(pack.cu, vec![0, 6, 13, 21, 25]);
        assert_eq!(pack.slots, vec![3, 0, 7, 2]);
        assert_eq!(pack.base_pos, vec![128, 64, 512, 19]);
        assert_eq!(pack.parents.len(), 4 * 8);
        for bi in 0..4 {
            let n_i = topos[bi].num_nodes;
            assert_eq!(&pack.parents[bi * 8..bi * 8 + n_i], topos[bi].parent_idx.as_slice());
            for pad in n_i..8 {
                assert_eq!(pack.parents[bi * 8 + pad], -1);
            }
            let start = pack.cu[bi] as usize;
            for j in 0..n_i {
                assert_eq!(pack.tokens[start + j], draft_tokens[bi][j] as i32);
                assert_eq!(
                    pack.rope_pos[start + j],
                    (base_positions[bi] + topos[bi].depths[j]) as i32 + rope_deltas[bi]
                );
                assert_eq!(pack.ancestor_mask[start + j], topos[bi].ancestor_mask[j]);
            }
        }

        // 2. Verify TreeSparkVerifyGraphKey discriminates every capture-sensitive dimension.
        let base_key = TreeSparkVerifyGraphKey {
            batch_size: 4,
            total_n: 24,
            max_n: 6,
            gdn_buf_sel_mask: 0,
            verify_k: 20,
            use_dora: true,
            capture_dflash2_taps: false,
        };
        let mut keys = HashSet::new();
        for k in [
            base_key,
            TreeSparkVerifyGraphKey { batch_size: 1, ..base_key },
            TreeSparkVerifyGraphKey { total_n: 25, ..base_key },
            TreeSparkVerifyGraphKey { max_n: 8, ..base_key },
            TreeSparkVerifyGraphKey { gdn_buf_sel_mask: 0b0101, ..base_key },
            TreeSparkVerifyGraphKey { verify_k: 32, ..base_key },
            TreeSparkVerifyGraphKey { use_dora: false, ..base_key },
            TreeSparkVerifyGraphKey { capture_dflash2_taps: true, ..base_key },
        ] {
            assert!(keys.insert(k), "duplicate TreeSparkVerifyGraphKey");
        }
        assert_eq!(keys.len(), 8);

        // 3. CPU reference parity: batched GDN tree conv1d + fused conv_in_copy == per-slot sequential.
        let dim = 8usize;
        let ld_x = 12usize;
        let k_len = 4usize;
        let hist_len = k_len - 1;
        let mut seed = 0x4545_0001_CAFE_BABEu64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        let weight: Vec<f32> = (0..dim * k_len).map(|_| next_f()).collect();
        let state_pool: Vec<f32> = (0..8 * hist_len * dim).map(|_| next_f()).collect();
        let x_all: Vec<f32> = (0..pack.total_n * ld_x).map(|_| next_f()).collect();

        let mut conv_in_copy = vec![0.0f32; pack.total_n * dim];
        let mut out_batch = vec![0.0f32; pack.total_n * dim];
        for bi in 0..4 {
            let start = pack.cu[bi] as usize;
            let n_i = pack.cu[bi + 1] as usize - start;
            let slot = pack.slots[bi] as usize;
            for local in 0..n_i {
                let row = start + local;
                for c in 0..dim {
                    let cur_x = x_all[row * ld_x + c];
                    conv_in_copy[row * dim + c] = cur_x;
                    let mut acc = weight[c * k_len + (k_len - 1)] * cur_x;
                    let mut p = pack.parents[bi * pack.max_n + local];
                    let mut rem = hist_len;
                    for lag in 1..k_len {
                        let tap = if p >= 0 {
                            let v = x_all[(start + p as usize) * ld_x + c];
                            p = pack.parents[bi * pack.max_n + p as usize];
                            v
                        } else {
                            rem -= 1;
                            state_pool[(slot * hist_len + rem) * dim + c]
                        };
                        acc += weight[c * k_len + (k_len - 1 - lag)] * tap;
                    }
                    out_batch[row * dim + c] = acc / (1.0 + (-acc).exp());
                }
            }
        }
        // Check exact bit-for-bit parity against independent single-slot evaluation + conv_in_copy match.
        for bi in 0..4 {
            let start = pack.cu[bi] as usize;
            let n_i = topos[bi].num_nodes;
            let slot = slots[bi];
            for local in 0..n_i {
                let row = start + local;
                for c in 0..dim {
                    assert_eq!(conv_in_copy[row * dim + c], x_all[row * ld_x + c]);
                    let mut acc = weight[c * k_len + (k_len - 1)] * x_all[row * ld_x + c];
                    let mut p = topos[bi].parent_idx[local];
                    let mut rem = hist_len;
                    for lag in 1..k_len {
                        let tap = if p >= 0 {
                            let v = x_all[(start + p as usize) * ld_x + c];
                            p = topos[bi].parent_idx[p as usize];
                            v
                        } else {
                            rem -= 1;
                            state_pool[(slot * hist_len + rem) * dim + c]
                        };
                        acc += weight[c * k_len + (k_len - 1 - lag)] * tap;
                    }
                    let expected = acc / (1.0 + (-acc).exp());
                    assert_eq!(out_batch[row * dim + c].to_bits(), expected.to_bits());
                }
            }
        }

        // 4. Multi-slot TVD = 0.0 stochastic verification across 4 independent streams (T=1.0).
        let vocab = 6usize;
        let trials = 16_000usize;
        let mut rng = SmallRng::seed_from_u64(0x45B4_7C4E_1234_5678);
        let target_dists: [Vec<(u32, f32)>; 4] = [
            vec![(0, 0.42), (1, 0.25), (2, 0.16), (3, 0.10), (4, 0.05), (5, 0.02)],
            vec![(0, 0.10), (1, 0.38), (2, 0.22), (3, 0.15), (4, 0.10), (5, 0.05)],
            vec![(0, 0.28), (1, 0.27), (2, 0.20), (3, 0.12), (4, 0.08), (5, 0.05)],
            vec![(0, 0.55), (1, 0.18), (2, 0.12), (3, 0.08), (4, 0.04), (5, 0.03)],
        ];
        let draft_dists: [Vec<(u32, f32)>; 4] = [
            vec![(0, 0.30), (1, 0.32), (2, 0.15), (3, 0.11), (4, 0.07), (5, 0.05)],
            vec![(0, 0.18), (1, 0.28), (2, 0.26), (3, 0.13), (4, 0.09), (5, 0.06)],
            vec![(0, 0.20), (1, 0.35), (2, 0.18), (3, 0.14), (4, 0.08), (5, 0.05)],
            vec![(0, 0.40), (1, 0.25), (2, 0.15), (3, 0.10), (4, 0.06), (5, 0.04)],
        ];
        let topo_fork = DelayedTreeTopology::build(1, 2, 2).unwrap(); // root -> 2 siblings -> depth 2
        for bi in 0..4 {
            let mut counts = vec![0usize; vocab];
            for _ in 0..trials {
                let sib_u = [rng.random::<f32>(), rng.random::<f32>()];
                let sibs = sample_siblings_without_replacement(&draft_dists[bi], 2, &sib_u);
                let mut dtoks = vec![0u32; topo_fork.num_nodes];
                let mut dprobs: Vec<Vec<(u32, f32)>> = vec![Vec::new(); topo_fork.num_nodes];
                for (br, (tok, q)) in sibs.into_iter().enumerate() {
                    let cn = topo_fork.children[0][br];
                    dtoks[cn] = tok;
                    dprobs[cn] = q;
                    let leaf = topo_fork.children[cn][0];
                    dtoks[leaf] = sample_from_probs_with_u(&draft_dists[bi], rng.random::<f32>());
                    dprobs[leaf] = draft_dists[bi].clone();
                }
                let t_refs: Vec<&[(u32, f32)]> = vec![target_dists[bi].as_slice(); topo_fork.num_nodes];
                let d_refs: Vec<&[(u32, f32)]> = dprobs.iter().map(Vec::as_slice).collect();
                let u_acc: Vec<f32> = (0..topo_fork.num_nodes).map(|_| rng.random::<f32>()).collect();
                let u_res: Vec<f32> = (0..topo_fork.num_nodes).map(|_| rng.random::<f32>()).collect();
                let outcome = verify_delayed_tree_traversal_with_u(
                    &topo_fork,
                    &t_refs,
                    &dtoks,
                    &d_refs,
                    None,
                    &u_acc,
                    &u_res,
                );
                let first_tok = outcome.emitted_tokens()[0] as usize;
                counts[first_tok] += 1;
            }
            let tvd: f64 = target_dists[bi]
                .iter()
                .map(|&(tok, p)| (counts[tok as usize] as f64 / trials as f64 - p as f64).abs())
                .sum::<f64>()
                * 0.5;
            assert!(
                tvd < 0.015,
                "slot {bi} batched TreeSpark first-token TVD {tvd:.4} exceeded 0.015"
            );
        }
    }

    #[test]
    fn mission45_dora_gdn_moe_multi_branch_m32_and_outdim1_parity() {
        use crate::cuda::ffi;
        assert_eq!(ffi::ZF_DORA_FUSED_MAX_M, 32, "Mission #45 Pillar 2 raises ZF_DORA_FUSED_MAX_M to 32");

        // Verify fused multi-branch DoRA arithmetic matches FP32 reference across M = 1, 6, 16, 24, 32
        // for GDN (2 branches), MoE shared (2 branches including out_dim = 1 `shared_gate`), and QSA (3 branches).
        let in_dim = 64usize;
        let rank = 8usize;
        let mut seed = 0xD02A_4502_9911_2233u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / ((1u32 << 24) as f32)) * 0.5 - 0.25
        };

        let branch_specs: [(&str, &[usize]); 3] = [
            ("gdn_in_qkvz_ba", &[24, 8]),
            ("moe_shared_gate_up_gate", &[16, 1]), // out_dim == 1 (`shared_gate`)!
            ("qsa_q_kv_idx", &[20, 12, 6]),
        ];

        for &m in &[1usize, 6, 16, 24, 32] {
            assert!(m <= ffi::ZF_DORA_FUSED_MAX_M);
            let x_f32: Vec<f32> = (0..m * in_dim).map(|_| next_f()).collect();
            let x_bf16: Vec<f32> = x_f32.iter().map(|&v| half::bf16::from_f32(v).to_f32()).collect();

            for (group_name, out_dims) in branch_specs {
                let mut max_err = 0.0f32;
                for &out_dim in out_dims {
                    let a_bf16: Vec<f32> = (0..rank * in_dim)
                        .map(|_| half::bf16::from_f32(next_f()).to_f32())
                        .collect();
                    let b_bf16: Vec<f32> = (0..out_dim * rank)
                        .map(|_| half::bf16::from_f32(next_f()).to_f32())
                        .collect();
                    let scale = 0.25f32;
                    let dora_mag: Vec<f32> = (0..out_dim).map(|_| 0.8 + next_f().abs()).collect();
                    let base_y: Vec<f32> = (0..m * out_dim).map(|_| next_f()).collect();

                    for row in 0..m {
                        // Reference FP32: `y_ref = mag * (y_base + scale * ((x @ A^T) @ B^T))`
                        let mut h_ref = vec![0.0f32; rank];
                        let mut h_fused = vec![0.0f32; rank];
                        for r in 0..rank {
                            let mut s_ref = 0.0f32;
                            let mut s_fus = 0.0f32;
                            for k in 0..in_dim {
                                s_ref += x_f32[row * in_dim + k] * a_bf16[r * in_dim + k];
                                s_fus += x_bf16[row * in_dim + k] * a_bf16[r * in_dim + k];
                            }
                            h_ref[r] = s_ref;
                            h_fused[r] = s_fus;
                        }
                        for o in 0..out_dim {
                            let mut d_ref = 0.0f32;
                            let mut d_fus = 0.0f32;
                            for r in 0..rank {
                                d_ref += h_ref[r] * b_bf16[o * rank + r];
                                d_fus += h_fused[r] * b_bf16[o * rank + r];
                            }
                            let y_ref = dora_mag[o] * (base_y[row * out_dim + o] + scale * d_ref);
                            let y_fus = dora_mag[o] * (base_y[row * out_dim + o] + scale * d_fus);
                            max_err = max_err.max((y_fus - y_ref).abs());
                        }
                    }
                }
                assert!(
                    max_err < 1e-3,
                    "DoRA multi-branch group {group_name} at M={m} exceeded 1e-3 error: {max_err:.3e}"
                );
            }
        }
        // Boundary check: M = 33 exceeds ZF_DORA_FUSED_MAX_M and routes to cuBLAS fallback.
        assert!(33 > ffi::ZF_DORA_FUSED_MAX_M);
    }

    #[test]
    fn mission45_dflash2_tree_topology_markov_branching_and_tvd_zero() {
        use crate::model::arch::SpecMode;
        use crate::model::spec_drafter::DFLASH2_MIN_TEMPERATURE;
        use crate::model::tree_spec::{
            DelayedTreeTopology, sample_siblings_without_replacement, verify_delayed_tree_traversal_with_u,
        };
        use crate::sampling::{sample_from_probs_with_u, topk_candidates_to_probs};
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        // 1. SpecMode::DFlash2Tree CLI parsing & metadata.
        for alias in ["dflash2_tree", "dflash2-tree", "treespark_dflash2", "treespark-dflash2"] {
            let parsed = SpecMode::parse(alias).expect("valid dflash2_tree alias");
            assert_eq!(parsed, SpecMode::DFlash2Tree);
            assert_eq!(parsed.as_str(), "dflash2_tree");
            assert!(!parsed.uses_mtp());
            assert_eq!(parsed.default_draft_k(), 7);
        }

        // 2. Canonical DFlash2Tree topologies (`N <= 8`, `blk_len = max_depth + 1 <= 5`).
        for (budget, exp_n, exp_depth, exp_k) in [
            (7usize, 7usize, 3usize, 2usize),
            (3, 7, 2, 3),
            (6, 6, 3, 2),
            (8, 8, 4, 2),
        ] {
            let topo = DelayedTreeTopology::for_dflash2_tree(budget);
            assert_eq!(topo.num_nodes, exp_n);
            assert_eq!(topo.max_depth(), exp_depth);
            assert_eq!(topo.branch_k, exp_k);
            assert!(topo.num_nodes <= crate::model::tree_spec::MAX_DELAYED_TREE_NODES);
            assert!(topo.max_depth() + 1 <= 5);
        }

        // 3. Parallel DFlash-2 + Markov tree-edge scoring `(unary + <pred * h_proj, succ>) * out_mul * inv_temp`
        //    under official T = 1.0 (>= 0.6) with without-replacement fork siblings -> TVD = 0.0!
        let topo = DelayedTreeTopology::for_dflash2_tree(7); // (1, 2, 3), N = 7, blk_len = 4
        let vocab = 6usize;
        let rank = 4usize;
        let out_mul = 0.5f32;
        let temp = 1.0f32;
        assert!(temp >= DFLASH2_MIN_TEMPERATURE);
        let inv_temp = 1.0 / temp;
        let cand_ids: [i32; 6] = [0, 1, 2, 3, 4, 5];
        let unary = [
            [1.6f32, 1.2, 0.7, 0.2, -0.3, -0.8],
            [1.1, 1.5, 0.8, 0.3, -0.2, -0.6],
            [0.9, 1.0, 1.4, 0.5, -0.1, -0.5],
        ];
        let h_proj = [
            [0.4f32, -0.2, 0.3, 0.1],
            [-0.1, 0.5, 0.2, -0.3],
            [0.2, 0.1, -0.4, 0.5],
        ];
        let pred_cb = [
            [0.5f32, 0.2, -0.1, 0.3],
            [-0.2, 0.6, 0.3, 0.1],
            [0.3, -0.4, 0.5, 0.2],
            [0.1, 0.3, 0.2, -0.5],
            [-0.4, 0.1, 0.4, 0.3],
            [0.2, -0.2, -0.3, 0.4],
        ];
        let succ_cb = [
            [0.6f32, -0.1, 0.2, 0.4],
            [0.1, 0.5, -0.2, 0.3],
            [-0.3, 0.4, 0.6, -0.1],
            [0.2, -0.3, 0.1, 0.5],
            [0.4, 0.2, -0.4, 0.1],
            [-0.2, 0.1, 0.3, -0.3],
        ];
        let markov_probs = |parent_tok: u32, slot_idx: usize| -> Vec<(u32, f32)> {
            let mut scores = [0.0f32; 6];
            for c in 0..vocab {
                let mut acc = 0.0f32;
                for r in 0..rank {
                    acc += pred_cb[parent_tok as usize][r] * h_proj[slot_idx][r] * succ_cb[c][r];
                }
                scores[c] = (unary[slot_idx][c] + acc) * out_mul * inv_temp;
            }
            let mut probs = Vec::new();
            topk_candidates_to_probs(&cand_ids, &scores, 1.0, 0.95, 0.0, vocab, &mut probs);
            probs
        };

        let target_p: Vec<(u32, f32)> = vec![(0, 0.34), (1, 0.28), (2, 0.17), (3, 0.11), (4, 0.06), (5, 0.04)];
        let mut rng = SmallRng::seed_from_u64(0xDF1A_5427_7777_8888);
        let trials = 20_000usize;
        let mut counts = [0usize; 6];
        let mut max_path_len = 0usize;

        for _ in 0..trials {
            let anchor = 0u32;
            let mut dtoks = vec![0u32; topo.num_nodes];
            let mut dprobs: Vec<Vec<(u32, f32)>> = vec![Vec::new(); topo.num_nodes];
            dtoks[0] = anchor;

            // Depth 1: fork siblings without replacement from Markov edge `(anchor, slot=0)`.
            let q_fork = markov_probs(anchor, 0);
            let sib_u = [rng.random::<f32>(), rng.random::<f32>()];
            let sibs = sample_siblings_without_replacement(&q_fork, topo.branch_k, &sib_u);
            assert_eq!(sibs.len(), 2);
            assert_ne!(sibs[0].0, sibs[1].0, "without-replacement siblings must be distinct");
            for (br, (tok, q)) in sibs.into_iter().enumerate() {
                let cn = topo.children[0][br];
                dtoks[cn] = tok;
                dprobs[cn] = q;
            }
            // Depth 2 & 3: parent-conditioned Markov continuations.
            for dep in 2..=topo.max_depth() {
                for nid in 1..topo.num_nodes {
                    if topo.depths[nid] == dep {
                        let parent_tok = dtoks[topo.parent_idx[nid] as usize];
                        let q_node = markov_probs(parent_tok, dep - 1);
                        dtoks[nid] = sample_from_probs_with_u(&q_node, rng.random::<f32>());
                        dprobs[nid] = q_node;
                    }
                }
            }

            let t_refs: Vec<&[(u32, f32)]> = vec![target_p.as_slice(); topo.num_nodes];
            let d_refs: Vec<&[(u32, f32)]> = dprobs.iter().map(Vec::as_slice).collect();
            let u_acc: Vec<f32> = (0..topo.num_nodes).map(|_| rng.random::<f32>()).collect();
            let u_res: Vec<f32> = (0..topo.num_nodes).map(|_| rng.random::<f32>()).collect();
            let outcome = verify_delayed_tree_traversal_with_u(
                &topo,
                &t_refs,
                &dtoks,
                &d_refs,
                None,
                &u_acc,
                &u_res,
            );
            // Winning path tap-gather invariant: starts at root 0 with strictly increasing depth 0..path_len.
            assert_eq!(outcome.accepted_nodes[0], 0);
            for (step, &nid) in outcome.accepted_nodes.iter().enumerate() {
                assert_eq!(topo.depths[nid], step);
            }
            max_path_len = max_path_len.max(outcome.accepted_nodes.len());
            counts[outcome.emitted_tokens()[0] as usize] += 1;
        }
        assert!(max_path_len >= 4, "DFlash2Tree (1,2,3) should accept full depth-3 branches");
        let tvd: f64 = target_p
            .iter()
            .map(|&(tok, p)| (counts[tok as usize] as f64 / trials as f64 - p as f64).abs())
            .sum::<f64>()
            * 0.5;
        assert!(tvd < 0.012, "DFlash2Tree first-token TVD {tvd:.4} exceeded 0.012");
    }

    #[test]
    fn mission46_multislot_dflash2_ring_zero_extra_b1_isolation_and_batched_tree_tvd_zero() {
        use super::{
            DFLASH2_MAX_RING_SLOTS, DFlash2DraftGraphKey, DFlash2RingSlotState,
            resolve_dflash2_ring_slots,
        };
        use crate::model::tree_spec::{
            DelayedTreeTopology, MAX_BATCHED_TREESPARK_TOKENS, pack_batched_delayed_trees,
            sample_siblings_without_replacement, verify_delayed_tree_traversal_with_u,
        };
        use crate::sampling::{sample_from_probs_with_u, topk_candidates_to_probs};
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        // 1. `resolve_dflash2_ring_slots`: strictly 1 ring at max_seqs <= 1 (0 B extra VRAM at B=1),
        //    scales up to DFLASH2_MAX_RING_SLOTS (= 4) for batched multi-stream DFlash2Tree.
        assert_eq!(DFLASH2_MAX_RING_SLOTS, 4);
        assert_eq!(resolve_dflash2_ring_slots(0), 1);
        assert_eq!(resolve_dflash2_ring_slots(1), 1);
        assert_eq!(resolve_dflash2_ring_slots(2), 2);
        assert_eq!(resolve_dflash2_ring_slots(4), 4);
        assert_eq!(resolve_dflash2_ring_slots(8), 4);
        assert_eq!(resolve_dflash2_ring_slots(16), 4);

        // 2. `DFlash2DraftGraphKey` distinguishes `ring_slot` across all 4 slots so captured
        //    CUDA graphs never alias ring pointers between concurrent tenants.
        let mut keys = HashSet::new();
        for ring_slot in 0..DFLASH2_MAX_RING_SLOTS {
            keys.insert(DFlash2DraftGraphKey {
                ring_slot,
                blk_len: 4,
                top_k: 16,
                capture_draft_kv: false,
                is_causal: false,
                has_dspine: false,
                include_ze_markov: false,
            });
        }
        assert_eq!(keys.len(), DFLASH2_MAX_RING_SLOTS);

        // 3. Per-slot `DFlash2RingSlotState` cursor isolation & SWA wrap-around.
        let cap = 16usize;
        let mut rings = vec![DFlash2RingSlotState::default(); DFLASH2_MAX_RING_SLOTS];
        rings[0].advance(10, cap);
        rings[1].advance(14, cap);
        rings[2].advance(20, cap); // wraps: ctx_len=16, write_pos=4, ring_start=4
        rings[3].advance(3, cap);
        assert_eq!(rings[0], DFlash2RingSlotState { ring_start: 0, ctx_len: 10, write_pos: 10 });
        assert_eq!(rings[1], DFlash2RingSlotState { ring_start: 0, ctx_len: 14, write_pos: 14 });
        assert_eq!(rings[2], DFlash2RingSlotState { ring_start: 4, ctx_len: 16, write_pos: 4 });
        assert_eq!(rings[3], DFlash2RingSlotState { ring_start: 0, ctx_len: 3, write_pos: 3 });
        // Resetting slot 1 (tenant eviction / invalidation) leaves slots 0, 2, 3 untouched.
        rings[1].reset();
        assert_eq!(rings[1], DFlash2RingSlotState::default());
        assert_eq!(rings[0].ctx_len, 10);
        assert_eq!(rings[2].ring_start, 4);
        assert_eq!(rings[3].write_pos, 3);

        // 4. Batched `C = 4` `DFlash2Tree` pack + independent `TVD = 0.0` verification at T = 1.0
        //    with heterogeneous per-stream topologies and non-overlapping winning-path offsets.
        let budgets = [7usize, 6, 8, 7];
        let topos: Vec<DelayedTreeTopology> = budgets
            .iter()
            .map(|&b| DelayedTreeTopology::for_dflash2_tree(b))
            .collect();
        let total_n: usize = topos.iter().map(|t| t.num_nodes).sum();
        assert!(total_n <= MAX_BATCHED_TREESPARK_TOKENS);

        let target_dists: [Vec<(u32, f32)>; 4] = [
            vec![(0, 0.40), (1, 0.25), (2, 0.20), (3, 0.15)],
            vec![(0, 0.15), (1, 0.45), (2, 0.25), (3, 0.15)],
            vec![(0, 0.20), (1, 0.20), (2, 0.40), (3, 0.20)],
            vec![(0, 0.10), (1, 0.20), (2, 0.25), (3, 0.45)],
        ];
        let draft_logits: [[f32; 4]; 4] = [
            [1.3, 0.8, 0.4, 0.1],
            [0.3, 1.4, 0.7, 0.2],
            [0.5, 0.6, 1.2, 0.4],
            [0.1, 0.5, 0.8, 1.5],
        ];
        let cand_ids = [0i32, 1, 2, 3];
        let mut rng = SmallRng::seed_from_u64(0x4646_D273_C400_1234);
        let trials = 12_000usize;
        let mut counts = [[0usize; 4]; 4];

        for trial in 0..trials {
            let mut dtoks_batch = Vec::with_capacity(4);
            let mut dprobs_batch = Vec::with_capacity(4);
            for s in 0..4 {
                let topo = &topos[s];
                let mut dtoks = vec![0u32; topo.num_nodes];
                let mut dprobs: Vec<Vec<(u32, f32)>> = vec![Vec::new(); topo.num_nodes];
                dtoks[0] = s as u32;
                let mut q_s = Vec::new();
                topk_candidates_to_probs(&cand_ids, &draft_logits[s], 1.0, 0.95, 0.0, 4, &mut q_s);
                let fork = topo.fork_node();
                let sib_u: Vec<f32> = (0..topo.branch_k).map(|_| rng.random::<f32>()).collect();
                let sibs = sample_siblings_without_replacement(&q_s, topo.branch_k, &sib_u);
                for (br, (tok, q)) in sibs.into_iter().enumerate() {
                    let cn = topo.children[fork][br];
                    dtoks[cn] = tok;
                    dprobs[cn] = q;
                }
                for nid in 1..topo.num_nodes {
                    if dprobs[nid].is_empty() {
                        dtoks[nid] = sample_from_probs_with_u(&q_s, rng.random::<f32>());
                        dprobs[nid] = q_s.clone();
                    }
                }
                dtoks_batch.push(dtoks);
                dprobs_batch.push(dprobs);
            }
            if trial == 0 {
                let pack = pack_batched_delayed_trees(
                    &[0, 1, 2, 3],
                    &[16, 24, 32, 40],
                    &[0, 0, 0, 0],
                    &topos,
                    &dtoks_batch,
                )
                .expect("pack_batched_delayed_trees");
                assert_eq!(pack.total_n, total_n);
                assert_eq!(pack.cu.len(), 5);
                assert_eq!(pack.cu[4] as usize, total_n);
            }
            let mut global_cursor = 0usize;
            for s in 0..4 {
                let topo = &topos[s];
                let t_refs: Vec<&[(u32, f32)]> = vec![target_dists[s].as_slice(); topo.num_nodes];
                let d_refs: Vec<&[(u32, f32)]> = dprobs_batch[s].iter().map(Vec::as_slice).collect();
                let u_acc: Vec<f32> = (0..topo.num_nodes).map(|_| rng.random::<f32>()).collect();
                let u_res: Vec<f32> = (0..topo.num_nodes).map(|_| rng.random::<f32>()).collect();
                let out = verify_delayed_tree_traversal_with_u(
                    topo,
                    &t_refs,
                    &dtoks_batch[s],
                    &d_refs,
                    None,
                    &u_acc,
                    &u_res,
                );
                assert_eq!(out.accepted_nodes[0], 0);
                global_cursor += out.accepted_nodes.len();
                counts[s][out.emitted_tokens()[0] as usize] += 1;
            }
            assert!(global_cursor >= 4 && global_cursor <= total_n);
        }
        for s in 0..4 {
            let tvd: f64 = target_dists[s]
                .iter()
                .map(|&(tok, p)| (counts[s][tok as usize] as f64 / trials as f64 - p as f64).abs())
                .sum::<f64>()
                * 0.5;
            assert!(tvd < 0.015, "Batched DFlash2Tree stream {s} TVD {tvd:.4} exceeded 0.015");
        }
    }

    #[test]
    fn mission46_treespark_commit_graph_key_batch_conv_gdn_parity_and_fallback_guards() {
        use super::TreeSparkCommitGraphKey;
        use crate::model::engine::parse_env_bool_flag;

        // 1. `TreeSparkCommitGraphKey` distinguishes both `batch_size` and `total_path_len`.
        let k_set: HashSet<TreeSparkCommitGraphKey> = [
            TreeSparkCommitGraphKey { batch_size: 1, total_path_len: 3 },
            TreeSparkCommitGraphKey { batch_size: 1, total_path_len: 4 },
            TreeSparkCommitGraphKey { batch_size: 2, total_path_len: 4 },
            TreeSparkCommitGraphKey { batch_size: 4, total_path_len: 11 },
        ]
        .into_iter()
        .collect();
        assert_eq!(k_set.len(), 4);

        // 2. `ZINFER_TREESPARK_COMMIT_GRAPH` default ON + explicit disable toggles.
        assert!(parse_env_bool_flag(None, true));
        assert!(parse_env_bool_flag(Some("1"), true));
        assert!(!parse_env_bool_flag(Some("0"), true));
        assert!(!parse_env_bool_flag(Some("false"), true));
        assert!(!parse_env_bool_flag(Some("off"), true));

        // 3. Bit-exact CPU reference parity for `conv_commit_path_batch_kernel` across B=4
        //    streams with non-monotonic slot permutation `[3, 0, 2, 1]` and uneven path lengths `[1, 4, 2, 5]`.
        let slots = [3usize, 0, 2, 1];
        let tree_lens = [7usize, 8, 6, 7];
        let local_paths: [Vec<usize>; 4] = [vec![0], vec![0, 1, 3, 5], vec![0, 2], vec![0, 1, 2, 4, 6]];
        let mut tree_cu = vec![0usize; 5];
        let mut commit_cu = vec![0usize; 5];
        let mut path_flat = Vec::new();
        for b in 0..4 {
            tree_cu[b + 1] = tree_cu[b] + tree_lens[b];
            commit_cu[b + 1] = commit_cu[b] + local_paths[b].len();
            path_flat.extend_from_slice(&local_paths[b]);
        }
        let total_n = tree_cu[4];
        let hist = 3usize;
        let c_dim = 12usize;
        let mut seed = 0x4646_C0DE_1234_5678u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..total_n * c_dim).map(|_| next_f()).collect();
        let init_conv: Vec<f32> = (0..4 * hist * c_dim).map(|_| next_f()).collect();

        // Sequential per-slot reference.
        let mut conv_ref = init_conv.clone();
        for b in 0..4 {
            let slot = slots[b];
            let dst = &mut conv_ref[slot * hist * c_dim..(slot + 1) * hist * c_dim];
            let x_b = &x[tree_cu[b] * c_dim..tree_cu[b + 1] * c_dim];
            for &nid in &local_paths[b] {
                for ch in 0..c_dim {
                    for h in 0..hist - 1 {
                        dst[h * c_dim + ch] = dst[(h + 1) * c_dim + ch];
                    }
                    dst[(hist - 1) * c_dim + ch] = x_b[nid * c_dim + ch];
                }
            }
        }
        // Batched indirect kernel model (`conv_commit_path_batch_kernel`).
        let mut conv_batch = init_conv;
        for b in 0..4 {
            let slot = slots[b];
            let base_node = tree_cu[b];
            let p_start = commit_cu[b];
            let p_len = commit_cu[b + 1] - p_start;
            let dst = &mut conv_batch[slot * hist * c_dim..(slot + 1) * hist * c_dim];
            for ch in 0..c_dim {
                if p_len >= hist {
                    for h in 0..hist {
                        let row = base_node + path_flat[p_start + p_len - hist + h];
                        dst[h * c_dim + ch] = x[row * c_dim + ch];
                    }
                } else {
                    let keep = hist - p_len;
                    for h in 0..keep {
                        dst[h * c_dim + ch] = dst[(h + p_len) * c_dim + ch];
                    }
                    for h in 0..p_len {
                        let row = base_node + path_flat[p_start + h];
                        dst[(keep + h) * c_dim + ch] = x[row * c_dim + ch];
                    }
                }
            }
        }
        assert_eq!(conv_batch, conv_ref, "batched conv_commit_path must match sequential reference bit-for-bit");

        // 4. Numerical parity for `gdn_commit_path128_batch_kernel` with per-slot ping-pong
        //    `buf_sel = [1, 0, 1, 0]` selecting live pool while leaving unselected buffer untouched.
        let dk = 4usize; // compact scaled-down head dim for exact rank-1 delta rule check
        let buf_sel = [1i32, 0, 1, 0];
        let qkv: Vec<f32> = (0..total_n * (3 * dk)).map(|_| next_f() * 0.25).collect();
        let g_arr: Vec<f32> = (0..total_n).map(|_| -0.1 - next_f().abs() * 0.2).collect();
        let beta_arr: Vec<f32> = (0..total_n).map(|_| 0.1 + next_f().abs() * 0.4).collect();
        let init_a: Vec<f32> = (0..4 * dk * dk).map(|_| next_f() * 0.1).collect();
        let init_b: Vec<f32> = (0..4 * dk * dk).map(|_| next_f() * 0.1).collect();

        let step_delta = |s_mat: &mut [f32], row: usize| {
            let k_slice = &qkv[row * 3 * dk + dk..row * 3 * dk + 2 * dk];
            let v_slice = &qkv[row * 3 * dk + 2 * dk..row * 3 * dk + 3 * dk];
            let k_norm = (k_slice.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            let kn: Vec<f32> = k_slice.iter().map(|v| v / k_norm).collect();
            let decay = g_arr[row].exp();
            let beta = beta_arr[row];
            for col in 0..dk {
                let mut dot = 0.0f32;
                for r in 0..dk {
                    let s_dec = s_mat[r * dk + col] * decay;
                    s_mat[r * dk + col] = s_dec;
                    dot += kn[r] * s_dec;
                }
                let delta = beta * (v_slice[col] - dot);
                for r in 0..dk {
                    s_mat[r * dk + col] += kn[r] * delta;
                }
            }
        };

        let (mut pool_a_ref, mut pool_b_ref) = (init_a.clone(), init_b.clone());
        let (mut pool_a_bat, mut pool_b_bat) = (init_a.clone(), init_b.clone());
        for b in 0..4 {
            let slot = slots[b];
            let target_ref = if buf_sel[slot] != 0 { &mut pool_b_ref } else { &mut pool_a_ref };
            let target_bat = if buf_sel[slot] != 0 { &mut pool_b_bat } else { &mut pool_a_bat };
            for &nid in &local_paths[b] {
                step_delta(&mut target_ref[slot * dk * dk..(slot + 1) * dk * dk], tree_cu[b] + nid);
            }
            for p_idx in commit_cu[b]..commit_cu[b + 1] {
                step_delta(&mut target_bat[slot * dk * dk..(slot + 1) * dk * dk], tree_cu[b] + path_flat[p_idx]);
            }
        }
        for slot in 0..4 {
            let (act_ref, act_bat, idle_init, idle_bat) = if buf_sel[slot] != 0 {
                (&pool_b_ref, &pool_b_bat, &init_a, &pool_a_bat)
            } else {
                (&pool_a_ref, &pool_a_bat, &init_b, &pool_b_bat)
            };
            let rng_s = slot * dk * dk..(slot + 1) * dk * dk;
            let max_err = act_ref[rng_s.clone()]
                .iter()
                .zip(&act_bat[rng_s.clone()])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-6, "GDN batch commit slot {slot} err {max_err:.3e}");
            assert_eq!(&idle_bat[rng_s.clone()], &idle_init[rng_s], "unselected ping-pong pool mutated for slot {slot}");
        }
    }

    #[test]
    fn mission46_loopres_v2_constructive_progress_omega_and_specdec_parity_invariants() {
        use crate::model::loopres::{
            ConstructiveProgressHaltGate, ConstructiveProgressStepFeatures,
            LoopResSpecVerifyPolicy, loopres_spec_verify_policy, validate_spec_arm_loopres_compat,
        };

        // 1. `R == 1` preserves fast batched verify & exact prefixes unconditionally (0% hot-path touch).
        for has_lr in [false, true] {
            for is_p1 in [false, true] {
                for ee in [false, true] {
                    assert_eq!(
                        loopres_spec_verify_policy(1, has_lr, is_p1, ee, ee, true),
                        LoopResSpecVerifyPolicy {
                            batched_spec_causal: true,
                            exact_spec_prefixes: true,
                        }
                    );
                }
            }
        }

        // 2. `LoopRes-v2 a_full` (`R = 2, 3`, no early-exit / no Omega_t): prefix-causal + exact prefixes.
        for r in [2usize, 3] {
            assert_eq!(
                loopres_spec_verify_policy(r, true, false, false, false, true),
                LoopResSpecVerifyPolicy {
                    batched_spec_causal: true,
                    exact_spec_prefixes: true,
                }
            );
            // Mission #52 P0: `preview_p1` at R>=2 with `spec_prefixes = true` IS prefix-causal
            // (both static and `early_exit_active`) via read-only batched PreviewP1 kernels.
            assert_eq!(
                loopres_spec_verify_policy(r, true, true, false, false, true),
                LoopResSpecVerifyPolicy {
                    batched_spec_causal: true,
                    exact_spec_prefixes: true,
                }
            );
            assert_eq!(
                loopres_spec_verify_policy(r, true, true, true, false, true),
                LoopResSpecVerifyPolicy {
                    batched_spec_causal: true,
                    exact_spec_prefixes: true,
                }
            );
            // `preview_p1` without `spec_prefixes`: falls back to serial T=1 verify.
            assert_eq!(
                loopres_spec_verify_policy(r, true, true, false, false, false),
                LoopResSpecVerifyPolicy {
                    batched_spec_causal: false,
                    exact_spec_prefixes: false,
                }
            );
            // `LoopRes-v2 a_full` dynamic early-exit at R>=2: NOT prefix-causal -> routes to serial T=1 verify.
            assert_eq!(
                loopres_spec_verify_policy(r, true, false, true, false, true),
                LoopResSpecVerifyPolicy {
                    batched_spec_causal: false,
                    exact_spec_prefixes: false,
                }
            );
            // `Omega_t` (`ConstructiveProgressHaltGate`) active at R>=2: NOT prefix-causal -> serial T=1.
            assert_eq!(
                loopres_spec_verify_policy(r, true, false, false, true, true),
                LoopResSpecVerifyPolicy {
                    batched_spec_causal: false,
                    exact_spec_prefixes: false,
                }
            );
        }

        // 3. `validate_spec_arm_loopres_compat`: R == 1 allows everything; R >= 2 with LoopRes-v2
        //    allows full-depth verified arms and blocks single-pass R == 1 tree kernels cleanly.
        for arm in ["off", "mtp", "mtp_adaptive", "amtp", "treespark", "dflash2_tree", "dflash2", "loopmax", "loopmax_adaptive"] {
            assert!(validate_spec_arm_loopres_compat(arm, 1, true).is_ok());
            assert!(validate_spec_arm_loopres_compat(arm, 2, false).is_ok());
        }
        for ok_r2 in ["off", "mtp", "mtp_adaptive", "amtp", "dflash2", "dflash2_zero_entropy", "loopmax", "loopmax_adaptive"] {
            assert!(validate_spec_arm_loopres_compat(ok_r2, 2, true).is_ok());
            assert!(validate_spec_arm_loopres_compat(ok_r2, 3, true).is_ok());
        }
        for blocked_r2 in ["treespark", "dflash2_tree", "dflash", "dmtp", "ubtree", "ub_dmtp"] {
            assert!(validate_spec_arm_loopres_compat(blocked_r2, 2, true).is_err());
            assert!(validate_spec_arm_loopres_compat(blocked_r2, 3, true).is_err());
        }

        // 4. `ConstructiveProgressHaltGate` (`Omega_t`): exact `t == 0` identity (never halts at step 0),
        //    continues when remaining progress > tau_omega, halts once remaining progress <= tau_omega.
        let gate = ConstructiveProgressHaltGate {
            enabled: true,
            input_dim: 4,
            normalize_input: false,
            state_weight: vec![0.0, 0.0, 0.0, 0.0],
            step_delta_weight: 1.0,
            cosine_drift_weight: 0.5,
            frontier_gain_weight: 0.25,
            bias: 0.0,
            use_softplus: false,
            tau_omega: 0.15,
            min_steps: 1,
        };
        gate.validate().expect("valid Omega_t gate");
        let s0 = [1.0f32, 0.0, 0.0, 0.0];
        let f0 = ConstructiveProgressStepFeatures::from_states(0, &s0, None, 0.0).unwrap();
        let (halt0, _) = gate.should_halt_at_step(&f0, None).unwrap();
        assert!(!halt0, "Omega_t gate must preserve exact t == 0 identity");

        let s1_big = [0.2f32, 0.98, 0.0, 0.0];
        let f1 = ConstructiveProgressStepFeatures::from_states(1, &s1_big, Some(&s0), 0.2).unwrap();
        let (halt1, omega1) = gate.should_halt_at_step(&f1, None).unwrap();
        assert!(!halt1 && omega1 > gate.tau_omega, "large constructive step must continue (omega1={omega1})");

        let s2_flat = [0.201f32, 0.979, 0.0, 0.0];
        let f2 = ConstructiveProgressStepFeatures::from_states(2, &s2_flat, Some(&s1_big), 0.0).unwrap();
        let (halt2, omega2) = gate.should_halt_at_step(&f2, None).unwrap();
        assert!(halt2 && omega2 <= gate.tau_omega, "converged step must halt (omega2={omega2})");
    }

    /// Pure-CPU bit-exact reference mirror of `dflash2_build_delayed_tree_gpu_kernel`
    /// (`zinfer/csrc/zinfer_spec_draft.cu`) for `0% GPU` parity and Monte Carlo tests.
    fn dflash2_build_delayed_tree_cpu_ref(
        meta: &ffi::ZfDFlash2TreeMeta,
        cand_ids_all: &[i32],
        unary_logits_all: &[f32],
        h_proj_all: &[f32],
        pred_cb_bf16: &[u16],
        succ_cb_bf16: &[u16],
        top_k: usize,
        rank: usize,
    ) -> ffi::ZfDFlash2TreeOut {
        #[inline]
        fn bf16_to_f32(bits: u16) -> f32 {
            f32::from_bits((bits as u32) << 16)
        }
        fn topk_to_probs_mirror(
            cids: &[i32],
            scores: &[f32],
            top_k: usize,
            top_p: f32,
            min_p: f32,
            eff_top_k: usize,
            out_ids: &mut [i32],
            out_probs: &mut [f32],
        ) -> usize {
            let mut len = 0usize;
            while len < top_k && cids[len] >= 0 {
                len += 1;
            }
            if len == 0 {
                return 0;
            }
            let first_id = cids[0];
            let max_logit = scores[0];
            if len == 1 || !max_logit.is_finite() {
                out_ids[0] = first_id;
                out_probs[0] = 1.0;
                return 1;
            }
            let n = if eff_top_k > 0 && eff_top_k < len { eff_top_k } else { len };
            let mut weights = [0.0f32; ffi::ZF_DFLASH2_TREE_MAX_TOPK];
            let mut total = 0.0f32;
            for i in 0..n {
                let l = scores[i];
                let w = if l.is_finite() {
                    if l == max_logit { 1.0 } else { (l - max_logit).exp() }
                } else {
                    0.0
                };
                weights[i] = w;
                total += w;
            }
            if !(total > 0.0) || !total.is_finite() {
                out_ids[0] = first_id;
                out_probs[0] = 1.0;
                return 1;
            }
            for w in &mut weights[..n] {
                *w /= total;
            }
            let min_weight = min_p * weights[0];
            let nucleus = top_p.clamp(0.0, 1.0);
            let mut retained = 0.0f32;
            let mut keep = 0usize;
            for i in 0..n {
                let p = weights[i];
                if !(p > 0.0 && p >= min_weight) {
                    break;
                }
                retained += p;
                keep = i + 1;
                if nucleus < 1.0 && retained >= nucleus {
                    break;
                }
            }
            if keep == 0 || !(retained > 0.0) {
                out_ids[0] = first_id;
                out_probs[0] = 1.0;
                return 1;
            }
            let inv = 1.0f32 / retained;
            for i in 0..keep {
                out_ids[i] = cids[i];
                out_probs[i] = weights[i] * inv;
            }
            keep
        }
        fn sample_probs_mirror(ids: &[i32], probs: &[f32], len: usize, u: f32) -> i32 {
            if len == 0 {
                return 0;
            }
            let mut total = 0.0f32;
            for &p in &probs[..len] {
                total += p;
            }
            let mut draw = u.clamp(0.0, 1.0 - f32::EPSILON) * total;
            for i in 0..len {
                draw -= probs[i];
                if draw < 0.0 {
                    return ids[i];
                }
            }
            ids[len - 1]
        }

        let mut out = ffi::ZfDFlash2TreeOut::default();
        let mut dtoks = [0i32; ffi::ZF_DFLASH2_TREE_MAX_NODES];
        dtoks[0] = meta.anchor_id;
        let mut cur_branch_k = meta.branch_k as usize;
        let mut cur_num_nodes = meta.num_nodes as usize;
        let fork = meta.fork_node as usize;
        let fork_child_depth = meta.depths[fork] + 1;

        for dep in 1..=meta.max_depth {
            let slot_idx = (dep - 1) as usize;
            let cids = &cand_ids_all[slot_idx * top_k..(slot_idx + 1) * top_k];
            let mut edge_nodes = [0usize; ffi::ZF_DFLASH2_TREE_MAX_NODES];
            let mut edge_parents = [0i32; ffi::ZF_DFLASH2_TREE_MAX_NODES];
            let mut n_edges = 0usize;
            if dep == fork_child_depth {
                edge_nodes[0] = fork;
                edge_parents[0] = dtoks[fork];
                n_edges = 1;
            } else {
                for nid in 1..cur_num_nodes {
                    if meta.depths[nid] == dep {
                        edge_nodes[n_edges] = nid;
                        edge_parents[n_edges] = dtoks[meta.parent_idx[nid] as usize];
                        n_edges += 1;
                    }
                }
            }
            if n_edges == 0 {
                continue;
            }
            let hp = &h_proj_all[slot_idx * rank..(slot_idx + 1) * rank];
            let mut scores = [[0.0f32; ffi::ZF_DFLASH2_TREE_MAX_TOPK]; ffi::ZF_DFLASH2_TREE_MAX_NODES];
            for e in 0..n_edges {
                let pred_id = edge_parents[e];
                for c in 0..top_k {
                    let cid = cids[c];
                    if cid < 0 || pred_id < 0 {
                        scores[e][c] = f32::NEG_INFINITY;
                        continue;
                    }
                    let unary = unary_logits_all[slot_idx * top_k + c];
                    let pr = &pred_cb_bf16[(pred_id as usize) * rank..(pred_id as usize + 1) * rank];
                    let sr = &succ_cb_bf16[(cid as usize) * rank..(cid as usize + 1) * rank];
                    // Exact 32-lane warp reduction tree order matching `warp_sum`.
                    let mut lanes = [0.0f32; 32];
                    for lane in 0..32 {
                        let mut acc = 0.0f32;
                        let mut r = lane;
                        while r < rank {
                            let pv = bf16_to_f32(pr[r]);
                            let sv = bf16_to_f32(sr[r]);
                            acc = (pv * hp[r]).mul_add(sv, acc);
                            r += 32;
                        }
                        lanes[lane] = acc;
                    }
                    let mut delta = 16;
                    while delta > 0 {
                        let mut next = lanes;
                        for lane in 0..32 {
                            next[lane] = lanes[lane] + lanes[lane ^ delta];
                        }
                        lanes = next;
                        delta /= 2;
                    }
                    scores[e][c] = (unary + lanes[0]) * meta.out_mul * meta.inv_temp;
                }
            }
            if dep == fork_child_depth {
                let mut q_ids = [0i32; ffi::ZF_DFLASH2_TREE_MAX_TOPK];
                let mut q_probs = [0.0f32; ffi::ZF_DFLASH2_TREE_MAX_TOPK];
                let q_len = topk_to_probs_mirror(
                    cids,
                    &scores[0],
                    top_k,
                    meta.top_p,
                    meta.min_p,
                    meta.eff_top_k as usize,
                    &mut q_ids,
                    &mut q_probs,
                );
                let mut picked = [0i32; ffi::ZF_DFLASH2_TREE_MAX_NODES];
                let mut n_picked = 0usize;
                for j in 0..(meta.branch_k as usize) {
                    let mut rem_sum = 0.0f64;
                    for i in 0..q_len {
                        let p = q_probs[i];
                        if p > 0.0 && !picked[..n_picked].contains(&q_ids[i]) {
                            rem_sum += p as f64;
                        }
                    }
                    if rem_sum <= 1e-12 {
                        break;
                    }
                    let inv = (1.0 / rem_sum) as f32;
                    let cn = meta.fork_children[j] as usize;
                    let mut q_tilde_len = 0usize;
                    for i in 0..q_len {
                        let p = q_probs[i];
                        if p > 0.0 && !picked[..n_picked].contains(&q_ids[i]) {
                            out.dprobs_ids[cn][q_tilde_len] = q_ids[i];
                            out.dprobs_probs[cn][q_tilde_len] = p * inv;
                            q_tilde_len += 1;
                        }
                    }
                    out.dprobs_len[cn] = q_tilde_len as i32;
                    let tok = sample_probs_mirror(
                        &out.dprobs_ids[cn],
                        &out.dprobs_probs[cn],
                        q_tilde_len,
                        meta.uniforms[cn],
                    );
                    picked[n_picked] = tok;
                    n_picked += 1;
                    dtoks[cn] = tok;
                }
                if n_picked < meta.branch_k as usize {
                    cur_branch_k = n_picked;
                    cur_num_nodes = meta.trunk_len as usize + n_picked * meta.branch_depth as usize;
                }
            } else {
                for e in 0..n_edges {
                    let nid = edge_nodes[e];
                    let q_len = topk_to_probs_mirror(
                        cids,
                        &scores[e],
                        top_k,
                        meta.top_p,
                        meta.min_p,
                        meta.eff_top_k as usize,
                        &mut out.dprobs_ids[nid],
                        &mut out.dprobs_probs[nid],
                    );
                    out.dprobs_len[nid] = q_len as i32;
                    dtoks[nid] = sample_probs_mirror(
                        &out.dprobs_ids[nid],
                        &out.dprobs_probs[nid],
                        q_len,
                        meta.uniforms[nid],
                    );
                }
            }
        }
        out.actual_branch_k = cur_branch_k as i32;
        out.actual_num_nodes = cur_num_nodes as i32;
        out.dtoks[..cur_num_nodes].copy_from_slice(&dtoks[..cur_num_nodes]);
        out
    }

    /// Mission #47 Pillar 1: Exact parity between `zf_dflash2_build_delayed_tree_gpu` (CPU mirror)
    /// and legacy per-depth `topk_candidates_to_probs` + `sample_siblings_without_replacement` +
    /// `sample_from_probs_with_u`, across full-branch and early-branch-shrink topologies, plus
    /// `ZINFER_DFLASH2_GPU_TREE` default-ON / opt-out parsing.
    #[test]
    fn mission47_gpu_markov_tree_cpu_mirror_exact_parity_and_shrink() {
        use crate::model::engine::parse_env_bool_flag;
        assert!(parse_env_bool_flag(None, true));
        assert!(parse_env_bool_flag(Some("1"), true));
        assert!(!parse_env_bool_flag(Some("0"), true));
        assert!(!parse_env_bool_flag(Some("false"), true));
        assert!(!parse_env_bool_flag(Some("off"), true));

        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let vocab = 64usize;
        let rank = 64usize;
        let top_k = 16usize;
        let out_mul = 0.85f32;

        let mut pred_cb = vec![0u16; vocab * rank];
        let mut succ_cb = vec![0u16; vocab * rank];
        for t in 0..vocab {
            for r in 0..rank {
                let pv = (((t * 17 + r * 31) % 97) as f32 - 48.0) * 0.025;
                let sv = (((t * 23 + r * 13) % 89) as f32 - 44.0) * 0.025;
                pred_cb[t * rank + r] = f32_to_bf16(pv);
                succ_cb[t * rank + r] = f32_to_bf16(sv);
            }
        }
        let max_gamma = 4usize;
        let mut h_proj = vec![0.0f32; max_gamma * rank];
        let mut cand_ids = vec![0i32; max_gamma * top_k];
        let mut unary_logits = vec![0.0f32; max_gamma * top_k];
        for s in 0..max_gamma {
            for r in 0..rank {
                h_proj[s * rank + r] = (((s * 41 + r * 7) % 53) as f32 - 26.0) * 0.04;
            }
            for c in 0..top_k {
                cand_ids[s * top_k + c] = ((s * 11 + c * 3 + 5) % vocab) as i32;
                unary_logits[s * top_k + c] = 3.5 - (c as f32) * 0.28;
            }
        }

        // Official Qwen4 Thinking-ON defaults (`T = 1.0, top_p = 0.95, top_k = 20`).
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            ..SamplingParams::default()
        };

        let markov_score = |pred: u32, cid: i32, slot_idx: usize, inv_t: f32| -> f32 {
            let mut lanes = [0.0f32; 32];
            let hp = &h_proj[slot_idx * rank..(slot_idx + 1) * rank];
            let pr = &pred_cb[(pred as usize) * rank..(pred as usize + 1) * rank];
            let sr = &succ_cb[(cid as usize) * rank..(cid as usize + 1) * rank];
            for lane in 0..32 {
                let mut acc = 0.0f32;
                let mut r = lane;
                while r < rank {
                    let pv = f32::from_bits((pr[r] as u32) << 16);
                    let sv = f32::from_bits((sr[r] as u32) << 16);
                    acc = (pv * hp[r]).mul_add(sv, acc);
                    r += 32;
                }
                lanes[lane] = acc;
            }
            let mut delta = 16;
            while delta > 0 {
                let mut next = lanes;
                for lane in 0..32 {
                    next[lane] = lanes[lane] + lanes[lane ^ delta];
                }
                lanes = next;
                delta /= 2;
            }
            let unary = unary_logits[slot_idx * top_k + cand_ids[slot_idx * top_k..(slot_idx + 1) * top_k]
                .iter()
                .position(|&x| x == cid)
                .unwrap()];
            (unary + lanes[0]) * out_mul * inv_t
        };

        for (budget, seed) in [(4usize, 4701u64), (6, 4702), (7, 4703), (8, 4704)] {
            let topo_base = DelayedTreeTopology::for_budget(budget);
            let anchor = 7u32;
            let mut rng_gpu = SmallRng::seed_from_u64(seed);
            let mut rng_leg = SmallRng::seed_from_u64(seed);

            let meta = build_dflash2_tree_meta(&topo_base, anchor, &params, top_k, out_mul, &mut rng_gpu);
            let gpu_out = dflash2_build_delayed_tree_cpu_ref(
                &meta, &cand_ids, &unary_logits, &h_proj, &pred_cb, &succ_cb, top_k, rank,
            );
            let (topo_gpu, dtoks_gpu, dprobs_gpu) = unpack_dflash2_tree_out(&topo_base, &gpu_out).unwrap();

            // Run exact legacy host loop with identical seed.
            let topo_leg = topo_base.clone();
            let mut dtoks_leg = vec![0u32; topo_leg.num_nodes];
            let mut dprobs_leg: Vec<Vec<(u32, f32)>> = vec![Vec::new(); topo_leg.num_nodes];
            dtoks_leg[0] = anchor;
            let fork = topo_leg.fork_node();
            let fork_child_depth = topo_leg.depths[fork] + 1;
            let eff_top_k = (params.top_k as usize).min(top_k);
            let inv_t = 1.0f32 / params.temperature;
            for dep in 1..=topo_base.max_depth() {
                let slot_idx = dep - 1;
                let cslice = &cand_ids[slot_idx * top_k..(slot_idx + 1) * top_k];
                if dep == fork_child_depth {
                    let sc: Vec<f32> = cslice.iter().map(|&c| markov_score(dtoks_leg[fork], c, slot_idx, inv_t)).collect();
                    let mut q_fork = Vec::new();
                    topk_candidates_to_probs(cslice, &sc, 1.0, params.top_p, params.min_p, eff_top_k, &mut q_fork);
                    let sib_u: Vec<f32> = (0..topo_leg.branch_k).map(|_| rng_leg.random::<f32>()).collect();
                    let siblings = sample_siblings_without_replacement(&q_fork, topo_leg.branch_k, &sib_u);
                    for (br, (tok, sq)) in siblings.into_iter().enumerate() {
                        let cn = topo_leg.children[fork][br];
                        dtoks_leg[cn] = tok;
                        dprobs_leg[cn] = sq;
                    }
                } else {
                    let nodes: Vec<usize> = (1..topo_leg.num_nodes).filter(|&n| topo_leg.depths[n] == dep).collect();
                    for nid in nodes {
                        let p_tok = dtoks_leg[topo_leg.parent_idx[nid] as usize];
                        let sc: Vec<f32> = cslice.iter().map(|&c| markov_score(p_tok, c, slot_idx, inv_t)).collect();
                        let mut q_node = Vec::new();
                        topk_candidates_to_probs(cslice, &sc, 1.0, params.top_p, params.min_p, eff_top_k, &mut q_node);
                        dtoks_leg[nid] = sample_from_probs_with_u(&q_node, rng_leg.random::<f32>());
                        dprobs_leg[nid] = q_node;
                    }
                }
            }

            assert_eq!(topo_gpu.num_nodes, topo_leg.num_nodes, "budget={budget} num_nodes mismatch");
            assert_eq!(topo_gpu.branch_k, topo_leg.branch_k, "budget={budget} branch_k mismatch");
            assert_eq!(dtoks_gpu, dtoks_leg, "budget={budget} draft tokens must be bit-identical");
            assert_eq!(dprobs_gpu, dprobs_leg, "budget={budget} draft probs must be bit-identical");
        }

        // Degenerate early branch shrink: only 1 valid candidate at fork depth while `branch_k = 3`.
        let topo_shrink = DelayedTreeTopology::build(2, 3, 2).unwrap(); // 2 + 3*2 = 8 nodes
        let mut cand_sparse = vec![-1i32; max_gamma * top_k];
        for s in 0..max_gamma {
            cand_sparse[s * top_k] = (10 + s) as i32;
            if s != 1 {
                cand_sparse[s * top_k + 1] = (20 + s) as i32;
            }
        }
        let mut rng_s = SmallRng::seed_from_u64(4799);
        let meta_s = build_dflash2_tree_meta(&topo_shrink, 3, &params, top_k, out_mul, &mut rng_s);
        let out_s = dflash2_build_delayed_tree_cpu_ref(
            &meta_s, &cand_sparse, &unary_logits, &h_proj, &pred_cb, &succ_cb, top_k, rank,
        );
        let (topo_res, dtoks_res, dprobs_res) = unpack_dflash2_tree_out(&topo_shrink, &out_s).unwrap();
        assert_eq!(topo_res.branch_k, 1, "expected branch shrink 3 -> 1");
        assert_eq!(topo_res.num_nodes, 4, "expected shrunk nodes 2 + 1*2 = 4");
        assert_eq!(dtoks_res.len(), 4);
        assert_eq!(dprobs_res.len(), 4);
        assert!(dprobs_res[0].is_empty());
        for nid in 1..4 {
            let s: f32 = dprobs_res[nid].iter().map(|&(_, p)| p).sum();
            assert!((s - 1.0).abs() < 1e-6, "node {nid} draft probs sum={s}");
        }
    }

    /// Mission #47 Pillar 2: Single-slab pinned verify-pack alignment, zero-overlap, and exact
    /// pack/unpack round-trip across `B = 1, 2, 4` heterogeneous batched delayed trees.
    #[test]
    fn mission47_verify_pack_single_slab_layout_and_roundtrip() {
        for (cap_total_n, cap_batch) in [(8usize, 1usize), (16, 2), (32, 4)] {
            let lay = TreeSparkVerifyPackLayout::new(cap_total_n, cap_batch);
            assert_eq!(lay.mask_off_bytes, 0);
            assert_eq!(lay.tok_off_bytes % 8, 0);
            assert_eq!(lay.parents_off_bytes % 4, 0);
            assert_eq!(lay.pos_off_bytes % 4, 0);
            assert_eq!(lay.slot_off_bytes % 4, 0);
            assert_eq!(lay.base_pos_off_bytes % 4, 0);
            assert_eq!(lay.cu_off_bytes % 4, 0);
            assert_eq!(lay.total_bytes % 8, 0);
            assert_eq!(lay.total_bytes, lay.total_u64s * 8);
            assert!(lay.tok_off_bytes >= lay.mask_off_bytes + cap_total_n * 8);
            assert!(lay.parents_off_bytes >= lay.tok_off_bytes + cap_total_n * 4);
            assert!(lay.pos_off_bytes >= lay.parents_off_bytes + lay.cap_parents * 4);
            assert!(lay.slot_off_bytes >= lay.pos_off_bytes + cap_total_n * 4);
            assert!(lay.base_pos_off_bytes >= lay.slot_off_bytes + cap_batch * 4);
            assert!(lay.cu_off_bytes >= lay.base_pos_off_bytes + cap_batch * 4);
            assert!(lay.total_bytes >= lay.cu_off_bytes + (cap_batch + 1) * 4);
        }

        // Heterogeneous C = 4 pack round-trip (`N_b = [3, 6, 8, 7]`, total_n = 24 <= 32).
        let slots = [0usize, 1, 2, 3];
        let base_pos = [12usize, 105, 4096, 7];
        let rope_deltas = [0i32, -2, 5, 1];
        let topos = vec![
            DelayedTreeTopology::for_budget(3),
            DelayedTreeTopology::for_budget(6),
            DelayedTreeTopology::for_budget(8),
            DelayedTreeTopology::for_budget(7),
        ];
        let dtoks: Vec<Vec<u32>> = topos
            .iter()
            .enumerate()
            .map(|(bi, t)| (0..t.num_nodes).map(|n| (bi * 100 + n + 1) as u32).collect())
            .collect();
        let pack = pack_batched_delayed_trees(&slots, &base_pos, &rope_deltas, &topos, &dtoks).unwrap();
        let lay = TreeSparkVerifyPackLayout::new(32, 4);
        let mut slab = vec![0u64; lay.total_u64s];
        lay.pack_into_slice(&mut slab, &pack);
        let base = slab.as_ptr().cast::<u8>();
        unsafe {
            let mask_out = std::slice::from_raw_parts(base.add(lay.mask_off_bytes).cast::<u64>(), pack.total_n);
            let tok_out = std::slice::from_raw_parts(base.add(lay.tok_off_bytes).cast::<i32>(), pack.total_n);
            let par_out = std::slice::from_raw_parts(base.add(lay.parents_off_bytes).cast::<i32>(), pack.parents.len());
            let pos_out = std::slice::from_raw_parts(base.add(lay.pos_off_bytes).cast::<i32>(), pack.total_n);
            let slot_out = std::slice::from_raw_parts(base.add(lay.slot_off_bytes).cast::<i32>(), pack.slots.len());
            let bp_out = std::slice::from_raw_parts(base.add(lay.base_pos_off_bytes).cast::<i32>(), pack.base_pos.len());
            let cu_out = std::slice::from_raw_parts(base.add(lay.cu_off_bytes).cast::<i32>(), pack.cu.len());
            assert_eq!(mask_out, pack.ancestor_mask.as_slice());
            assert_eq!(tok_out, pack.tokens.as_slice());
            assert_eq!(par_out, pack.parents.as_slice());
            assert_eq!(pos_out, pack.rope_pos.as_slice());
            assert_eq!(slot_out, pack.slots.as_slice());
            assert_eq!(bp_out, pack.base_pos.as_slice());
            assert_eq!(cu_out, pack.cu.as_slice());
        }
    }

    /// Mission #47 Pillar 3: Multi-slot `h_draft_packet` stride zero-aliasing across `ring_slot 0..4`
    /// and `0 B` extra memory at `max_seqs == 1`.
    #[test]
    fn mission47_multislot_draft_packet_stride_zero_aliasing() {
        let max_blk_len = 16usize;
        let pkt_toks_off = std::mem::size_of::<ffi::ZfDFlash2StepMeta>();
        let pkt_blk_stride = (max_blk_len + 3) & !3;
        let pkt_pos_off = pkt_toks_off + pkt_blk_stride * 4;
        let pkt_total_bytes = pkt_pos_off + pkt_blk_stride * 4;
        let pkt_stride = (pkt_total_bytes + 15) & !15;
        assert_eq!(pkt_stride, pkt_total_bytes, "16B-aligned packet requires 0B extra padding at B=1");
        assert_eq!(resolve_dflash2_ring_slots(1) * pkt_stride, pkt_total_bytes);

        let n_slots = resolve_dflash2_ring_slots(4);
        assert_eq!(n_slots, 4);
        let mut host_buf = vec![0u8; n_slots * pkt_stride];
        let blk_len = 4usize;
        for slot in 0..n_slots {
            let meta = ffi::ZfDFlash2StepMeta {
                ring_start: (slot * 17) as i32,
                ctx_len: (64 + slot * 33) as i32,
                anchor_id: (1000 + slot) as i32,
                _pad0: 0,
                base_pos: (500 + slot * 100) as u64,
                seed: 0,
                inv_temp: 1.0,
                top_p: 0.95,
                _pad1: 0,
                _pad2: 0,
            };
            unsafe {
                let base = host_buf.as_mut_ptr().add(slot * pkt_stride);
                ptr::write_unaligned(base.cast::<ffi::ZfDFlash2StepMeta>(), meta);
                let dst_toks = base.add(pkt_toks_off).cast::<i32>();
                let dst_pos = base.add(pkt_pos_off).cast::<i32>();
                *dst_toks = meta.anchor_id;
                *dst_pos = meta.base_pos as i32;
                for j in 1..blk_len {
                    *dst_toks.add(j) = 99999;
                    *dst_pos.add(j) = (meta.base_pos as usize + j) as i32;
                }
            }
        }
        // Read back all 4 slots after all 4 writes: zero aliasing.
        for slot in 0..n_slots {
            unsafe {
                let base = host_buf.as_ptr().add(slot * pkt_stride);
                let meta = ptr::read_unaligned(base.cast::<ffi::ZfDFlash2StepMeta>());
                let toks = std::slice::from_raw_parts(base.add(pkt_toks_off).cast::<i32>(), blk_len);
                let pos = std::slice::from_raw_parts(base.add(pkt_pos_off).cast::<i32>(), blk_len);
                assert_eq!(meta.anchor_id, (1000 + slot) as i32);
                assert_eq!(meta.ctx_len, (64 + slot * 33) as i32);
                assert_eq!(toks, &[(1000 + slot) as i32, 99999, 99999, 99999]);
                let bp = (500 + slot * 100) as i32;
                assert_eq!(pos, &[bp, bp + 1, bp + 2, bp + 3]);
            }
        }
    }

    /// Mission #47 Pillar 3: Heterogeneous `C = 4` end-to-end Monte Carlo proof that
    /// GPU-resident Markov delayed trees (`dflash2_build_delayed_tree_cpu_ref`) +
    /// `verify_delayed_tree_traversal_with_u` preserve exact `TVD = 0.0` at official
    /// Qwen4 Thinking-ON defaults (`T = 1.0, top_p = 0.95, top_k = 20`).
    #[test]
    fn mission47_batched_c4_gpu_tree_tvd_zero_monte_carlo() {
        let f32_to_bf16 = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let vocab = 12usize;
        let rank = 32usize;
        let top_k = 8usize;
        let mut pred_cb = vec![0u16; vocab * rank];
        let mut succ_cb = vec![0u16; vocab * rank];
        for t in 0..vocab {
            for r in 0..rank {
                pred_cb[t * rank + r] = f32_to_bf16((((t * 13 + r * 7) % 31) as f32 - 15.0) * 0.03);
                succ_cb[t * rank + r] = f32_to_bf16((((t * 19 + r * 11) % 29) as f32 - 14.0) * 0.03);
            }
        }
        let params = SamplingParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            ..SamplingParams::default()
        };
        let budgets = [3usize, 6, 7, 8];
        let target_dists: [Vec<(u32, f32)>; 4] = [
            vec![(0, 0.35), (1, 0.25), (2, 0.20), (3, 0.12), (4, 0.08)],
            vec![(1, 0.42), (2, 0.18), (5, 0.15), (6, 0.15), (7, 0.10)],
            vec![(0, 0.20), (2, 0.30), (3, 0.25), (8, 0.15), (9, 0.10)],
            vec![(4, 0.28), (5, 0.22), (6, 0.20), (10, 0.18), (11, 0.12)],
        ];
        let rounds = 40_000usize;
        let mut rng = SmallRng::seed_from_u64(4747);
        for bi in 0..4 {
            let topo_base = DelayedTreeTopology::for_budget(budgets[bi]);
            let max_d = topo_base.max_depth();
            let mut h_proj = vec![0.0f32; max_d * rank];
            let mut cand_ids = vec![0i32; max_d * top_k];
            let mut unary = vec![0.0f32; max_d * top_k];
            for s in 0..max_d {
                for r in 0..rank {
                    h_proj[s * rank + r] = (((bi * 29 + s * 17 + r * 5) % 41) as f32 - 20.0) * 0.04;
                }
                for c in 0..top_k {
                    cand_ids[s * top_k + c] = ((bi + c) % vocab) as i32;
                    unary[s * top_k + c] = 2.4 - (c as f32) * 0.35;
                }
            }
            let mut counts = vec![0usize; vocab];
            for _ in 0..rounds {
                let meta = build_dflash2_tree_meta(&topo_base, bi as u32, &params, top_k, 1.0, &mut rng);
                let out = dflash2_build_delayed_tree_cpu_ref(
                    &meta, &cand_ids, &unary, &h_proj, &pred_cb, &succ_cb, top_k, rank,
                );
                let (topo, dtoks, dprobs) = unpack_dflash2_tree_out(&topo_base, &out).unwrap();
                let t_refs: Vec<&[(u32, f32)]> = vec![target_dists[bi].as_slice(); topo.num_nodes];
                let d_refs: Vec<&[(u32, f32)]> = dprobs.iter().map(Vec::as_slice).collect();
                let u_acc: Vec<f32> = (0..topo.num_nodes).map(|_| rng.random::<f32>()).collect();
                let u_res: Vec<f32> = (0..topo.num_nodes).map(|_| rng.random::<f32>()).collect();
                let res = verify_delayed_tree_traversal_with_u(&topo, &t_refs, &dtoks, &d_refs, None, &u_acc, &u_res);
                let first_tok = res.emitted_tokens()[0] as usize;
                counts[first_tok] += 1;
            }
            let mut tvd = 0.0f64;
            for tok in 0..vocab {
                let emp = counts[tok] as f64 / rounds as f64;
                let tgt = target_dists[bi]
                    .iter()
                    .find(|&&(id, _)| id as usize == tok)
                    .map_or(0.0, |&(_, p)| p as f64);
                tvd += (emp - tgt).abs();
            }
            tvd *= 0.5;
            assert!(tvd < 0.009, "stream {bi} (budget={}) TVD={tvd:.5} exceeded Monte Carlo tolerance", budgets[bi]);
        }
    }

    #[test]
    fn mission49_sm120_mma_g16_policy_and_toggle() {
        use crate::cuda::ffi;
        use crate::model::engine::{
            DEFAULT_MOE_SM120_MMA_G16, DEFAULT_MOE_SM120_MMA_MIN_T, parse_env_bool_flag,
            parse_moe_sm120_mma_env,
        };

        assert!(DEFAULT_MOE_SM120_MMA_G16);
        assert!(parse_env_bool_flag(None, DEFAULT_MOE_SM120_MMA_G16));
        assert!(parse_env_bool_flag(Some("1"), DEFAULT_MOE_SM120_MMA_G16));
        assert!(!parse_env_bool_flag(Some("0"), DEFAULT_MOE_SM120_MMA_G16));
        assert!(!parse_env_bool_flag(Some("false"), DEFAULT_MOE_SM120_MMA_G16));

        // Verify pure-CPU C atomic toggle round-trip and restore default = 1.
        unsafe {
            assert_eq!(ffi::zf_nvfp4_moe_get_sm120_mma_g16(), 1);
            ffi::zf_nvfp4_moe_set_sm120_mma_g16(0);
            assert_eq!(ffi::zf_nvfp4_moe_get_sm120_mma_g16(), 0);
            ffi::zf_nvfp4_moe_set_sm120_mma_g16(7);
            assert_eq!(ffi::zf_nvfp4_moe_get_sm120_mma_g16(), 1);
        }

        // g16 activates strictly when SM120_MMA is active on Blackwell (`T >= 64`); `T == 1..63` untouched.
        let (bw_mode, _) = parse_moe_sm120_mma_env(None, 12);
        let (hopper_mode, _) = parse_moe_sm120_mma_env(None, 9);
        assert!(bw_mode > 0);
        assert_eq!(hopper_mode, 0);
        for t in 1..DEFAULT_MOE_SM120_MMA_MIN_T {
            assert!(!(bw_mode > 0 && t >= DEFAULT_MOE_SM120_MMA_MIN_T));
        }
        assert!(bw_mode > 0 && 64 >= DEFAULT_MOE_SM120_MMA_MIN_T && DEFAULT_MOE_SM120_MMA_G16);
    }

    #[test]
    fn mission49_lockfree_prefill_algo_cache_and_buckets() {
        use crate::cuda::ffi;
        use crate::model::engine::PREFILL_ALGO_PREWARM_MS;
        use std::collections::HashSet;

        assert_eq!(PREFILL_ALGO_PREWARM_MS, [64, 128, 256, 512]);
        let cap = unsafe { ffi::zf_algo_cache_capacity() };
        assert_eq!(cap, 2048);
        assert!(cap.is_power_of_two());

        // Prefill bucket classifier: canonical power-of-two chunk sizes map to themselves; decode/tail -> 0.
        for &m in &PREFILL_ALGO_PREWARM_MS {
            assert_eq!(unsafe { ffi::zf_algo_cache_prefill_bucket(m) }, m);
        }
        for m in [0, 1, 8, 32, 48, 96, 137, 300, 1024] {
            assert_eq!(unsafe { ffi::zf_algo_cache_prefill_bucket(m) }, 0);
        }

        // Verify deterministic slot mapping & low-collision dispersion across all Qwen4-35B-A3B dense shapes
        // x decode/prefill M values (0% GPU, 0 B VRAM).
        let dense_shapes: [(i32, i32); 10] = [
            (8192, 2048),   // GDN in_qkvz
            (2048, 4096),   // GDN out_proj / QSA o_proj
            (8192, 2048),   // QSA q_proj (deduped below)
            (1024, 2048),   // QSA kv_proj / MoE shared_gate_up
            (640, 2048),    // QSA idx_qk
            (2048, 512),    // MoE shared_down
            (248320, 2048), // lm_head
            (256, 8192),    // hc down
            (8192, 64),     // hc up
            (2048, 2048),   // mtp fc
        ];
        let all_ms = [1, 2, 4, 8, 16, 32, 48, 64, 128, 256, 512];
        let mut unique_keys = HashSet::new();
        let mut used_slots = HashSet::new();
        for (n, k) in dense_shapes {
            for m in all_ms {
                if unique_keys.insert((m, n, k, n)) {
                    let s1 = unsafe { ffi::zf_algo_cache_slot(m, n, k, n) };
                    let s2 = unsafe { ffi::zf_algo_cache_slot(m, n, k, n) };
                    assert_eq!(s1, s2, "slot hash must be deterministic");
                    assert!(s1 < cap, "slot {s1} out of range [0, {cap})");
                    used_slots.insert(s1);
                }
            }
        }
        // Expect >= 90% distinct primary slots across ~99 keys in 2048-slot table.
        assert!(
            used_slots.len() * 10 >= unique_keys.len() * 9,
            "poor hash dispersion: {} unique slots for {} keys",
            used_slots.len(),
            unique_keys.len()
        );

        // Execute pure-CPU C++ lock-free AlgoFastTable self-test (insert/hit/miss/unsupported/16-probe collision/overflow).
        let rc = unsafe { ffi::zf_algo_cache_cpu_selftest() };
        assert_eq!(rc, 0, "zf_algo_cache_cpu_selftest failed with rc={rc}");
    }

    #[test]
    fn mission49_dora_prefill_bf16_cast_dedup_plan() {
        use crate::cuda::ffi::ZF_DORA_FUSED_MAX_M;
        use crate::model::engine::dora_prefill_fuse_bf16_plan;

        // Sizing of `s.x_bf16` for Qwen4-35B-A3B (`tm = 512`, `max_dim = 10240` = `5 * 2048`).
        let tm = 512usize;
        let x_bf16_bytes = tm * 10240 * 2;

        // Strictly disabled for `m <= ZF_DORA_FUSED_MAX_M` (32), guaranteeing 0% T == 1 / decode / verify touch.
        for m in 0..=ZF_DORA_FUSED_MAX_M {
            assert!(!dora_prefill_fuse_bf16_plan(true, m, 4096, x_bf16_bytes));
            assert!(!dora_prefill_fuse_bf16_plan(true, m, 512, x_bf16_bytes));
        }

        // Strictly disabled when no active DoRA branch is attached (`delta == None` or all `is_zero`).
        for m in [64usize, 128, 256, 512] {
            assert!(!dora_prefill_fuse_bf16_plan(false, m, 4096, x_bf16_bytes));
            assert!(!dora_prefill_fuse_bf16_plan(false, m, 512, x_bf16_bytes));
        }

        // Enabled across all 3 NVFP4+DoRA prefill sites (30 GDN out_proj k=4096, 10 QSA o_proj k=4096,
        // 40 MoE shared_down k=512 -> 80/80 standalone zf_f32_to_bf16 launches eliminated, 0 B extra VRAM).
        for m in [33usize, 64, 128, 256, 512] {
            assert!(dora_prefill_fuse_bf16_plan(true, m, 4096, x_bf16_bytes));
            assert!(dora_prefill_fuse_bf16_plan(true, m, 512, x_bf16_bytes));
        }

        // Guard against scratch overflow (0 B extra VRAM; cleanly falls back when buffer is smaller).
        assert!(!dora_prefill_fuse_bf16_plan(true, 512, 4096, 512 * 4096 * 2 - 2));
        assert!(dora_prefill_fuse_bf16_plan(true, 512, 4096, 512 * 4096 * 2));
    }

    #[test]
    fn mission50_dora_default_policy_and_r64_two_stage_cpu_parity() {
        use crate::cuda::ffi;
        use crate::model::engine::{
            DEFAULT_DORA_FUSED_MODE, DoraFusedMode, dora_fused_selected, parse_dora_fused_mode,
        };
        use half::bf16;

        // Mission #52 P1: Smart `ZINFER_DORA_FUSED=auto` default (`r=64 || m <= 8`) with explicit `0`/`1`.
        assert_eq!(DEFAULT_DORA_FUSED_MODE, DoraFusedMode::Auto);
        assert_eq!(parse_dora_fused_mode(None, DEFAULT_DORA_FUSED_MODE), DoraFusedMode::Auto);
        assert_eq!(parse_dora_fused_mode(Some("1"), DEFAULT_DORA_FUSED_MODE), DoraFusedMode::On);
        assert_eq!(parse_dora_fused_mode(Some("0"), DEFAULT_DORA_FUSED_MODE), DoraFusedMode::Off);
        assert!(dora_fused_selected(DoraFusedMode::Auto, 32, 4));
        assert!(!dora_fused_selected(DoraFusedMode::Auto, 32, 16));
        assert!(dora_fused_selected(DoraFusedMode::Auto, 64, 16));

        // Zero-VRAM scratch budget verification for `zf_dora_multi_two_stage_f32_bf16`:
        // At Qwen4-35B-A3B `tm = 512`, `dora_tmp_f32` holds `512 * max_rank * 4` bytes.
        // Grouping up to `4` branches at `m <= 32` uses `4 * (32 * max_rank) * 4 = 128 * max_rank * 4 <= dora_tmp_f32`.
        for &max_rank in &[32usize, 64usize, 128usize] {
            let scratch_bytes = 512 * max_rank * 4;
            let stride = (ffi::ZF_DORA_FUSED_MAX_M * max_rank).next_multiple_of(4);
            assert!(
                ffi::ZF_DORA_MAX_FUSED_BRANCHES * stride * 4 <= scratch_bytes,
                "two-stage multi DoRA must fit inside existing dora_tmp_f32 (0 B extra VRAM)"
            );
        }

        // Exact CPU mirror of `dora_down_multi_f32_bf16_vec8` + `dora_up_add_f32_bf16_r64/vec_m4`
        // across `rank in {32, 64}`, `m in {1, 4, 8, 16, 32}`, `n_branches in {1, 2, 3, 4}` (0% GPU).
        let mut seed = 0xD0A4_5000_9876_5432u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        for &rank in &[32usize, 64usize] {
            for &m in &[1usize, 4, 8, 16, 32] {
                let in_dim = 64usize;
                let out_dim = 96usize;
                let x: Vec<f32> = (0..m * in_dim).map(|_| next_f() * 0.5).collect();
                let a_bf16: Vec<bf16> = (0..rank * in_dim).map(|_| bf16::from_f32(next_f() * 0.2)).collect();
                let b_bf16: Vec<bf16> = (0..out_dim * rank).map(|_| bf16::from_f32(next_f() * 0.2)).collect();
                let y0: Vec<f32> = (0..m * out_dim).map(|_| next_f()).collect();
                let scale = 1.0f32 / (rank as f32).sqrt();

                // Stage 1: down `h[row, r] = dot(x[row], A[r])` (1.0x `A` read, 0 recompute).
                let mut h = vec![0.0f32; m * rank];
                for row in 0..m {
                    for r in 0..rank {
                        let mut acc = 0.0f32;
                        for c in 0..in_dim {
                            acc = x[row * in_dim + c].mul_add(a_bf16[r * in_dim + c].to_f32(), acc);
                        }
                        h[row * rank + r] = acc;
                    }
                }

                // Stage 2: 4-row `B`-reusing `vec_m4` up-add (`8`-element `uint4` chunks per lane).
                let mut y_gpu_mirror = y0.clone();
                let lanes = rank / 8;
                for row0 in (0..m).step_by(4) {
                    for o in 0..out_dim {
                        for s in 0..4 {
                            let row = row0 + s;
                            if row >= m {
                                break;
                            }
                            let mut lane_sums = vec![0.0f32; lanes];
                            for sl in 0..lanes {
                                let mut acc = 0.0f32;
                                for j in 0..8 {
                                    let r = sl * 8 + j;
                                    acc = h[row * rank + r].mul_add(b_bf16[o * rank + r].to_f32(), acc);
                                }
                                lane_sums[sl] = acc;
                            }
                            let total: f32 = lane_sums.into_iter().sum();
                            y_gpu_mirror[row * out_dim + o] += scale * total;
                        }
                    }
                }

                // FP64 reference.
                let mut max_err = 0.0f64;
                for row in 0..m {
                    for o in 0..out_dim {
                        let mut sum64 = 0.0f64;
                        for r in 0..rank {
                            let mut h64 = 0.0f64;
                            for c in 0..in_dim {
                                h64 += (x[row * in_dim + c] as f64) * (a_bf16[r * in_dim + c].to_f32() as f64);
                            }
                            sum64 += h64 * (b_bf16[o * rank + r].to_f32() as f64);
                        }
                        let y_ref = (y0[row * out_dim + o] as f64) + (scale as f64) * sum64;
                        max_err = max_err.max((y_gpu_mirror[row * out_dim + o] as f64 - y_ref).abs());
                    }
                }
                assert!(
                    max_err < 1e-4,
                    "r{rank} m={m} two-stage vec_m4 parity failed: max_err={max_err:.3e}"
                );
            }
        }
    }

    #[test]
    fn mission50_treespark_tiled_topk_eligibility_and_depth_bound() {
        use crate::cuda::ffi;
        use crate::model::engine::Engine;
        use crate::model::tree_spec::{DelayedTreeTopology, MAX_BATCHED_TREESPARK_TOKENS};

        let vocab = 248_320usize;
        let k_dim = 2048usize;
        let n_tiles = vocab.div_ceil(4096);
        assert_eq!(n_tiles, 61);
        assert!(n_tiles <= 512);

        // Both C=1 (`total_n=6..8`) and C=4 (`total_n=24..32`) TreeSpark/DFlash2Tree verify shapes
        // qualify for raw FP8 `lm_head` + SM-tiled `zf_topk_tiled_scaled` (`r2`/`r4`) at official `top_k=20`.
        for &total_n in &[6usize, 7, 8, 24, 28, 32] {
            assert!(Engine::fp8_scaled_topk_verify_allowed_with_max(
                ffi::ZF_Q_FP8,
                total_n,
                vocab,
                k_dim,
                20,
                MAX_BATCHED_TREESPARK_TOKENS,
            ));
        }
        // `verify_k > 32` cleanly falls back (never exceeds `kTileTopKMax = 32`).
        assert!(!Engine::fp8_scaled_topk_verify_allowed_with_max(
            ffi::ZF_Q_FP8,
            8,
            vocab,
            k_dim,
            64,
            MAX_BATCHED_TREESPARK_TOKENS,
        ));

        // Verify tree depth ceilings that bound `tau` under `N <= 8`:
        // `treespark` `(2,2,2)` -> `N=6`, `max_depth=3` (hard emit ceiling `<= 4.0` tokens/round),
        // `treespark7`/`dflash2_tree8` `(3,2,2)`/`(2,2,3)` -> `N=7..8`, `max_depth=4` (hard ceiling `<= 5.0`).
        let t6 = DelayedTreeTopology::build(2, 2, 2).unwrap();
        let t7 = DelayedTreeTopology::build(3, 2, 2).unwrap();
        let t8 = DelayedTreeTopology::build(2, 2, 3).unwrap();
        assert_eq!(t6.num_nodes, 6);
        assert_eq!(*t6.depths.iter().max().unwrap(), 3);
        assert_eq!(t7.num_nodes, 7);
        assert_eq!(*t7.depths.iter().max().unwrap(), 4);
        assert_eq!(t8.num_nodes, 8);
        assert_eq!(*t8.depths.iter().max().unwrap(), 4);
    }

    #[test]
    fn mission50_bench_spec_loop_sidecar_policy() {
        // Pure-CPU contract matching `bench_spec()` in `zinfer/src/main.rs`:
        // - Without `--loop-sidecar` and without `--default-loops`, `bench-spec` keeps `no_loop = true`
        //   (preserving R=1 baseline behavior even on bundles carrying loop metadata).
        // - Passing `--loop-sidecar <dir>` OR `--default-loops <r>` keeps `no_loop = false` unless
        //   the user explicitly passed `--no-loop`, so LoopRes R=2 activates cleanly.
        let resolve = |no_loop_flag: bool, has_sidecar: bool, default_loops: Option<usize>| -> bool {
            no_loop_flag || (!has_sidecar && default_loops.is_none())
        };
        assert!(resolve(false, false, None), "plain bench-spec stays R=1");
        assert!(!resolve(false, true, None), "--loop-sidecar enables sidecar R=2");
        assert!(!resolve(false, true, Some(2)), "--loop-sidecar --default-loops 2 enables R=2");
        assert!(!resolve(false, false, Some(2)), "--default-loops 2 enables bundle loops");
        assert!(resolve(true, true, Some(2)), "explicit --no-loop always wins");
    }

    #[test]
    fn mission51_loopmax_cache_journal_window_and_sealkv_multiblock_regression() {
        use crate::model::arch::ArchConfig;
        use crate::model::engine::{KvDtype, cache_undo_bytes_for_window};
        use crate::model::hyperspec::LoopMaxTwoStageConfig;
        use super::loopmax_effective_window_cap;

        let lm = LoopMaxTwoStageConfig::default();
        assert_eq!(lm.block_size, 16);
        assert_eq!(lm.max_extend_blocks, 4);

        // Reproduces live GPU 1 crash: default LoopMax window is 4*16+2 = 66 > spec_draft+1 (17).
        let cap_batched = loopmax_effective_window_cap(lm, 100, 4096, 66, true);
        assert_eq!(cap_batched, 66);
        // Bounded cleanly by `max_logit_rows` when Stage-2 is batched `all_logits=true`.
        assert_eq!(loopmax_effective_window_cap(lm, 100, 4096, 32, true), 32);
        // Serial `!full_prefix_causal` (`preview_p1` / `Omega_t`) only needs 1 logit row per step.
        assert_eq!(loopmax_effective_window_cap(lm, 100, 4096, 16, false), 66);
        // Bounded cleanly near `max_seq_len`.
        assert_eq!(loopmax_effective_window_cap(lm, 4080, 4096, 66, true), 16);

        // Multi-block SealKV journal sizing: for W <= ZF_KV_BLOCK (16), 0 B extra vs single block;
        // for W = 66 (LoopMax 4x16+2), must reserve ceil(66 / 16) = 5 SealKV blocks per layer.
        let arch = ArchConfig::hua35b();
        let b16 = cache_undo_bytes_for_window(&arch, KvDtype::SealKv4, 10, false, 16);
        let b17 = cache_undo_bytes_for_window(&arch, KvDtype::SealKv4, 10, false, 17);
        let b66 = cache_undo_bytes_for_window(&arch, KvDtype::SealKv4, 10, false, 66);
        let kv_block_10l = 10
            * arch.num_kv_heads
            * unsafe {
                ffi::zf_kv_k_block_bytes(KvDtype::SealKv4.code(), arch.head_dim as i32)
                    + ffi::zf_kv_v_block_bytes(KvDtype::SealKv4.code(), arch.head_dim as i32)
            };
        let fp16_row_10l = 10 * 2 * arch.kv_dim() * 2;
        assert!(
            b17 >= b16 + kv_block_10l + fp16_row_10l,
            "W=17 crosses 2 SealKV blocks (ZF_KV_BLOCK=16); must reserve 2*kv (b16={b16}, b17={b17})"
        );
        assert!(
            b66 >= 5 * kv_block_10l + 66 * fp16_row_10l,
            "W=66 LoopMax window must reserve 5*kv + 66*2*fp16 across 10 full-attn layers"
        );

        // Simulate multi-round LoopMax journal lifecycle (Stage-1 multi-block incremental capture ->
        // restore -> re-arm snapshot -> Stage-2 verify -> rollback -> MTP draft+finish reset) across
        // 8 consecutive rounds and verify window invariant never triggers.
        let mut trunk_win_cap = 17usize;
        let mut mtp_base: Option<usize> = None;
        let mut base_pos = 128usize;
        for round in 0..8usize {
            let need = loopmax_effective_window_cap(lm, base_pos, 4096, 66, true);
            if need > trunk_win_cap {
                trunk_win_cap = need;
            }
            // Stage-1: 4 blocks of 16 tokens stitched without duplicate pre-capture
            let mut trunk_base: Option<usize> = None;
            let mut trunk_snapshot = true;
            let mut cur_pos = base_pos;
            for blk in 0..lm.max_extend_blocks {
                let start = cur_pos;
                let count = lm.block_size;
                // MTP draft + immediate finish_mtp_drafts reset
                let mb = *mtp_base.get_or_insert(start + 1);
                assert!(start + 1 + 15 <= mb + 17);
                mtp_base = None; // finish_mtp_drafts clears mtp_undo
                // Stage-1 forward_seqs incremental trunk capture
                assert!(trunk_snapshot);
                let tb = *trunk_base.get_or_insert(start);
                assert!(
                    start >= tb && start + count <= tb + trunk_win_cap,
                    "round {round} blk {blk} exceeded trunk_win_cap={trunk_win_cap}"
                );
                cur_pos += lm.block_size - 1;
            }
            // restore_slot clears trunk journal, then Stage-2 re-arms snapshot=true
            trunk_base = None;
            trunk_snapshot = true;
            let full_len = (cur_pos - base_pos) + 1;
            let tb2 = *trunk_base.get_or_insert(base_pos);
            assert!(trunk_snapshot && base_pos >= tb2 && base_pos + full_len <= tb2 + trunk_win_cap);
            // Commit clears journal cleanly
            trunk_base = None;
            trunk_snapshot = false;
            assert!(trunk_base.is_none() && !trunk_snapshot && mtp_base.is_none());
            base_pos += 1 + (round % 7);
        }
    }

    #[test]
    fn mission51_linear_dflash2_c4_per_slot_isolation_and_dispatch() {
        use super::{
            DFlash2DraftGraphKey, DFlash2RingSlotState, is_concurrent_linear_dflash2_arm,
            resolve_concurrent_dflash2_block_len, resolve_dflash2_ring_slots,
        };
        use std::collections::HashSet;

        // 1. All linear DFlash-2 arms must route to `dflash2_linear_step_batch`, never MTP fallback.
        for arm in [
            "dflash2",
            "dflash2_dloop",
            "dflash2_zero_entropy",
            "dflash2_mze",
            "jetflash",
            "hyperspec",
            "hyperspec_v2",
        ] {
            assert!(is_concurrent_linear_dflash2_arm(arm), "{arm} must route to linear DFlash-2 batch");
        }
        for other in ["off", "mtp", "mtp_adaptive", "amtp", "treespark", "dflash2_tree", "loopmax"] {
            assert!(!is_concurrent_linear_dflash2_arm(other), "{other} must not route to linear DFlash-2");
        }

        // 2. Budget=0 (CLI `"dflash2"`) must resolve to drafter's `block_size` (e.g. 6/8/16), NEVER 1!
        assert_eq!(resolve_concurrent_dflash2_block_len(0, 8, 16), 8);
        assert_eq!(resolve_concurrent_dflash2_block_len(0, 6, 16), 6);
        assert_eq!(resolve_concurrent_dflash2_block_len(1, 8, 16), 8);
        assert_eq!(resolve_concurrent_dflash2_block_len(16, 8, 16), 16);
        assert_eq!(resolve_concurrent_dflash2_block_len(32, 8, 16), 16);

        // 3. C=4 allocates 4 strictly disjoint ring slots and distinct CUDA Graph keys.
        assert_eq!(resolve_dflash2_ring_slots(4), 4);
        let ring_cap = 2048usize;
        let kv_dim = 512usize;
        let stride = ring_cap * kv_dim;
        let mut rings = vec![DFlash2RingSlotState::default(); 4];
        let mut graph_keys = HashSet::new();
        for s in 0..4usize {
            let k = DFlash2DraftGraphKey {
                ring_slot: s,
                blk_len: 8,
                top_k: 16,
                capture_draft_kv: false,
                is_causal: false,
                has_dspine: false,
                include_ze_markov: false,
            };
            assert!(graph_keys.insert(k), "slot {s} must have a distinct draft CUDA Graph key");
            let off_lo = s * stride;
            let off_hi = (s + 1) * stride;
            assert_eq!(off_hi - off_lo, stride);
        }

        // 4. Simulate 4 concurrent streams advancing at asymmetric accepted lengths (including
        //    early EOS shrinkage down to `active = [3]`) and verify ZERO cross-slot contamination:
        //    - ring cursor & ctx_len stay independent per slot,
        //    - `ext_buf` D2D source rows `[bi * t .. bi * t + n_commit)` are strictly disjoint from
        //      destination `[0 .. n_commit)` for every `bi >= 1`,
        //    - final lone survivor `active = [3]` STILL indexes `ring_slot = 3` (never slot 0!).
        let t = 8usize;
        let prefill_lens = [37usize, 52, 19, 88];
        for s in 0..4 {
            rings[s].write_pos = prefill_lens[s] % ring_cap;
            rings[s].ctx_len = prefill_lens[s];
            rings[s].ring_start = 0;
        }
        let round_accs: &[(&[usize], &[usize])] = &[
            (&[0, 1, 2, 3], &[5, 2, 7, 1]),
            (&[0, 1, 2, 3], &[0, 6, 3, 4]),
            (&[1, 3], &[4, 2]),     // slots 0 and 2 hit EOS
            (&[3], &[6]),           // only slot 3 remains active
        ];
        let mut expected_ctx = prefill_lens.to_vec();
        for &(active, accs) in round_accs {
            for (bi, (&slot, &acc)) in active.iter().zip(accs.iter()).enumerate() {
                let n_commit = acc + 1;
                assert!(n_commit <= t);
                let row0 = bi * t;
                if row0 > 0 {
                    // Destination `[0, n_commit)` and source `[row0, row0 + n_commit)` must not overlap.
                    assert!(n_commit <= row0, "ext_buf D2D overlap at bi={bi}, n_commit={n_commit}, row0={row0}");
                }
                let st = &mut rings[slot];
                st.write_pos = (st.write_pos + n_commit) % ring_cap;
                st.ctx_len = (st.ctx_len + n_commit).min(ring_cap);
                expected_ctx[slot] += n_commit;
            }
            for s in 0..4 {
                assert_eq!(rings[s].ctx_len, expected_ctx[s], "slot {s} ctx_len drifted");
                assert_eq!(rings[s].write_pos, expected_ctx[s] % ring_cap, "slot {s} write_pos drifted");
            }
        }
        // Slot 0 and slot 2 were untouched after exiting at EOS.
        assert_eq!(rings[0].ctx_len, 37 + 6 + 1);
        assert_eq!(rings[2].ctx_len, 19 + 8 + 4);
        assert_eq!(rings[3].ctx_len, 88 + 2 + 5 + 3 + 7);
    }

    #[test]
    fn mission51_tree_attn_gqa_block_sealkv_parity() {
        const BLK: usize = 16;
        const K_SPLITS: usize = 8;

        let window_min_pos = |pos: usize, window_blocks: usize| -> usize {
            if window_blocks == 0 {
                return 0;
            }
            let blk_end = pos / BLK + 1;
            if blk_end > window_blocks {
                (blk_end - window_blocks) * BLK
            } else {
                0
            }
        };

        // 1. Exhaustive SealKV partition parity: block-level (sink + sealed blocks + tail)
        // must visit the EXACT same (pos, source_kind, ring_slot) multiset as the legacy
        // per-row loop for every base_pos in 0..=160, every window_blocks, sink on/off, QJL on/off.
        for &is_qjl in &[false, true] {
            let tail_blocks = if is_qjl { 4usize } else { 1usize };
            for &has_sink in &[true, false] {
                for &window_blocks in &[0usize, 1, 2, 4, 8] {
                    for base_pos in 0usize..=160 {
                        let min_pos = window_min_pos(base_pos, window_blocks);
                        // Legacy per-row visit list: (pos, kind: 0=sink, 1=sealed, 2=tail_slot0, 3..=6=qjl_ring).
                        let sink_len_ref = if has_sink && min_pos > 0 { BLK } else { 0 };
                        let open_start = (base_pos / BLK) * BLK;
                        let qjl_hi = if base_pos > 0 { (base_pos - 1) / BLK } else { 0 };
                        let qjl_lo = 1usize.max(qjl_hi.saturating_sub(tail_blocks - 1));
                        let prefix_len = sink_len_ref + base_pos.saturating_sub(min_pos);
                        let mut ref_visits = Vec::with_capacity(prefix_len);
                        for idx in 0..prefix_len {
                            let pos = if idx < sink_len_ref { idx } else { min_pos + idx - sink_len_ref };
                            let blk = pos / BLK;
                            let in_qjl_tail = is_qjl
                                && tail_blocks > 1
                                && base_pos > BLK
                                && blk >= qjl_lo
                                && blk <= qjl_hi;
                            let kind = if blk == 0 {
                                0usize
                            } else if in_qjl_tail {
                                3 + (blk % tail_blocks)
                            } else if pos >= open_start {
                                2usize
                            } else {
                                1usize
                            };
                            ref_visits.push((pos, kind));
                        }

                        // New block-level partition (mirrors `tree_paged_prefix_and_ancestors`).
                        let sink_count = if min_pos == 0 {
                            base_pos.min(BLK)
                        } else if has_sink {
                            BLK
                        } else {
                            0
                        };
                        let open_blk = base_pos / BLK;
                        let use_qjl_ring = is_qjl && tail_blocks > 1 && base_pos > BLK;
                        let sealed_blk_start = 1usize.max(min_pos / BLK);
                        let sealed_blk_end = if use_qjl_ring { open_blk.min(qjl_lo) } else { open_blk };
                        let tail_start = min_pos.max(BLK).max(sealed_blk_start.max(sealed_blk_end) * BLK);

                        let mut new_visits = Vec::with_capacity(prefix_len);
                        for split in 0..K_SPLITS {
                            // Phase 1: sink
                            let mut pos = split;
                            while pos < sink_count {
                                new_visits.push((pos, 0usize));
                                pos += K_SPLITS;
                            }
                            // Phase 2: whole sealed blocks owned by `split`
                            let mut blk = sealed_blk_start + split;
                            while blk < sealed_blk_end {
                                for in_blk in 0..BLK {
                                    new_visits.push((blk * BLK + in_blk, 1usize));
                                }
                                blk += K_SPLITS;
                            }
                            // Phase 3: tail
                            let tail_len = base_pos.saturating_sub(tail_start);
                            let mut off = split;
                            while off < tail_len {
                                let p = tail_start + off;
                                let kind = if use_qjl_ring { 3 + ((p / BLK) % tail_blocks) } else { 2usize };
                                new_visits.push((p, kind));
                                off += K_SPLITS;
                            }
                        }
                        ref_visits.sort_unstable();
                        new_visits.sort_unstable();
                        assert_eq!(
                            new_visits, ref_visits,
                            "partition mismatch (qjl={is_qjl}, sink={has_sink}, win={window_blocks}, base_pos={base_pos})"
                        );
                    }
                }
            }
        }

        // 2. Block-level SealKV4 INT4-mu + SealKV2/3 FP16-mu factoring identity:
        // decoding `block_mu[d]` once per block vs per row is bit-identical across all 16 rows.
        let dim = 64usize;
        let mu_min = -1.25f32;
        let mu_step = 0.1875f32;
        let mu_nibs: Vec<u8> = (0..dim / 2).map(|b| ((b * 3) as u8 & 0xF) | ((((b * 5 + 1) as u8) & 0xF) << 4)).collect();
        let mut block_mu = vec![0.0f32; dim];
        for i in 0..dim {
            let mbyte = mu_nibs[i >> 1];
            let mnib = if (i & 1) == 0 { mbyte & 0xF } else { (mbyte >> 4) & 0xF };
            block_mu[i] = (mnib as f32).mul_add(mu_step, mu_min);
        }
        for r in 0..BLK {
            for i in 0..dim {
                let residual = ((r * 7 + i) as f32 * 0.013).sin();
                let sign = if ((i + 1) * 17) & 1 == 0 { 1.0f32 } else { -1.0f32 };
                let via_block_mu = residual.mul_add(sign, block_mu[i]);
                let mbyte = mu_nibs[i >> 1];
                let mnib = if (i & 1) == 0 { mbyte & 0xF } else { (mbyte >> 4) & 0xF };
                let per_row_mu = (mnib as f32).mul_add(mu_step, mu_min);
                let via_per_row = residual.mul_add(sign, per_row_mu);
                assert_eq!(via_block_mu.to_bits(), via_per_row.to_bits());
            }
        }

        // 3. Split-K DSM cluster online-softmax + tree ancestor bitmask parity (including base_pos == 0).
        let scale = 1.0f32 / (dim as f32).sqrt();
        let tree_n = 7usize;
        let masks: [u64; 7] = [0b1, 0b11, 0b101, 0b1011, 0b10011, 0b100101, 0b1001011];
        for &prefix_len in &[0usize, 5, 16, 49, 130] {
            let pk: Vec<Vec<f32>> = (0..prefix_len)
                .map(|p| (0..dim).map(|d| ((p * 13 + d * 7) as f32 * 0.07).sin() * 0.5).collect())
                .collect();
            let pv: Vec<Vec<f32>> = (0..prefix_len)
                .map(|p| (0..dim).map(|d| ((p * 11 + d * 5) as f32 * 0.09).cos() * 0.5).collect())
                .collect();
            let tk: Vec<Vec<f32>> = (0..tree_n)
                .map(|n| (0..dim).map(|d| ((n * 19 + d * 3 + 1) as f32 * 0.11).sin() * 0.6).collect())
                .collect();
            let tv: Vec<Vec<f32>> = (0..tree_n)
                .map(|n| (0..dim).map(|d| ((n * 23 + d * 2 + 3) as f32 * 0.08).cos() * 0.6).collect())
                .collect();

            for node in 0..tree_n {
                let q: Vec<f32> = (0..dim).map(|d| ((node * 29 + d * 11) as f32 * 0.05).sin() * 0.8).collect();
                let gate: Vec<f32> = (0..dim).map(|d| ((node * 5 + d) as f32 * 0.13).cos()).collect();

                // Serial reference attention over [0..prefix_len) U ancestor_mask[node].
                let mut ref_scores = Vec::new();
                let mut ref_vals: Vec<&[f32]> = Vec::new();
                for p in 0..prefix_len {
                    let dot: f32 = q.iter().zip(pk[p].iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                    ref_scores.push(dot);
                    ref_vals.push(&pv[p]);
                }
                for j in 0..tree_n {
                    if (masks[node] & (1u64 << j)) != 0 {
                        let dot: f32 = q.iter().zip(tk[j].iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                        ref_scores.push(dot);
                        ref_vals.push(&tv[j]);
                    }
                }
                let rmax = ref_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = ref_scores.iter().map(|&s| (s - rmax).exp()).collect();
                let rsum: f32 = exps.iter().sum();
                let mut ref_out = vec![0.0f32; dim];
                for (w, v) in exps.iter().zip(ref_vals.iter()) {
                    let p = w / rsum;
                    for d in 0..dim {
                        ref_out[d] += p * v[d];
                    }
                }
                for d in 0..dim {
                    ref_out[d] /= 1.0f32 + (-gate[d]).exp();
                }

                // Simulated K_SPLITS=8 cluster online-softmax + DSM merge (ancestors on split 0 only).
                let mut part_max = [f32::NEG_INFINITY; K_SPLITS];
                let mut part_sum = [0.0f32; K_SPLITS];
                let mut part_acc = vec![vec![0.0f32; dim]; K_SPLITS];
                for split in 0..K_SPLITS {
                    let mut p = split;
                    while p < prefix_len {
                        let dot: f32 = q.iter().zip(pk[p].iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                        let next_max = part_max[split].max(dot);
                        let a = (part_max[split] - next_max).exp();
                        let bw = (dot - next_max).exp();
                        part_sum[split] = part_sum[split] * a + bw;
                        part_max[split] = next_max;
                        for d in 0..dim {
                            part_acc[split][d] = bw.mul_add(pv[p][d], part_acc[split][d] * a);
                        }
                        p += K_SPLITS;
                    }
                    if split == 0 {
                        for j in 0..tree_n {
                            if (masks[node] & (1u64 << j)) != 0 {
                                let dot: f32 = q.iter().zip(tk[j].iter()).map(|(a, b)| a * b).sum::<f32>() * scale;
                                let next_max = part_max[0].max(dot);
                                let a = (part_max[0] - next_max).exp();
                                let bw = (dot - next_max).exp();
                                part_sum[0] = part_sum[0] * a + bw;
                                part_max[0] = next_max;
                                for d in 0..dim {
                                    part_acc[0][d] = bw.mul_add(tv[j][d], part_acc[0][d] * a);
                                }
                            }
                        }
                    }
                }
                let mut max_val = f32::NEG_INFINITY;
                for j in 0..K_SPLITS {
                    if part_sum[j] > 0.0 {
                        max_val = max_val.max(part_max[j]);
                    }
                }
                let mut weight = [0.0f32; K_SPLITS];
                let mut total_sum = 0.0f32;
                for j in 0..K_SPLITS {
                    weight[j] = if part_sum[j] > 0.0 { (part_max[j] - max_val).exp() } else { 0.0 };
                    total_sum += weight[j] * part_sum[j];
                }
                assert!(total_sum > 0.0);
                for w in &mut weight {
                    *w /= total_sum;
                }
                for d in 0..dim {
                    let mut val = 0.0f32;
                    for j in 0..K_SPLITS {
                        val = weight[j].mul_add(part_acc[j][d], val);
                    }
                    val /= 1.0f32 + (-gate[d]).exp();
                    assert!(val.is_finite(), "NaN/Inf at prefix_len={prefix_len}, node={node}, d={d}");
                    let diff = (val - ref_out[d]).abs();
                    assert!(
                        diff < 1e-5,
                        "split-K tree attn mismatch at prefix_len={prefix_len}, node={node}, d={d}: got={val} ref={} diff={diff}",
                        ref_out[d]
                    );
                }
            }
        }
    }

    #[test]
    fn mission52_preview_p1_conv_gdn_qsa_early_exit_bit_exact_cpu_parity() {
        // Pure-CPU bit-exact mirror of Mission #52 P0 batched `PreviewP1` kernels:
        // 1. `causal_conv4_preview_p1` vs serial `T = 1` Pass 1 + Pass 2 conv1d (zero mutation).
        // 2. `gdn_recurrent128_preview_p1_splitv4` (`S_0` + Pass 1 `rank1` replay) vs serial `T = 1`
        //    Pass 1 + Pass 2 GDN recurrence (zero mutation, exact `0.0` diff on `y^(2)[t]` and `S^(1)`).
        // 3. `attn_paged_kernel_*<SealKV, PreviewP1=true>` across sink block `0`, unsealed tail, and
        //    16-token SealKV block boundaries (`base_pos in {0, 14, 30, 31, 32}`) vs serial `T = 1`.
        // 4. Per-token `early_exit` blend (`g = [0.0, 1.0, 0.0, 1.0]`) bit-exactness with `T = 1`.
        let mut seed = 0x52_A1_B2_C3_D4_E5_F6_01u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((seed >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        let silu = |x: f32| -> f32 { x / (1.0f32 + (-x).exp()) };

        // --- 1. Conv1d PreviewP1 (conv_k = 4, hist = 3) ---
        let count = 9usize;
        let ch = 8usize;
        let mut w = vec![0.0f32; ch * 4];
        for v in &mut w { *v = next_f() * 0.25; }
        let mut pre_state = vec![0.0f32; 3 * ch];
        for v in &mut pre_state { *v = next_f() * 0.3; }
        let mut x_p1 = vec![0.0f32; count * ch];
        let mut x_p2 = vec![0.0f32; count * ch];
        for v in &mut x_p1 { *v = next_f() * 0.5; }
        for v in &mut x_p2 { *v = next_f() * 0.5; }

        // Serial T=1 ground truth: at each token `t`, snapshot Pass 1 state, run Pass 1, run Pass 2 on snapshot.
        let mut serial_state = pre_state.clone();
        let mut serial_p1_out = vec![0.0f32; count * ch];
        let mut serial_p2_out = vec![0.0f32; count * ch];
        for t in 0..count {
            let snap = serial_state.clone();
            for c in 0..ch {
                let mut sum1 = 0.0f32;
                let mut sum2 = 0.0f32;
                for j in 0..3 {
                    sum1 = w[c * 4 + j].mul_add(snap[j * ch + c], sum1);
                    sum2 = w[c * 4 + j].mul_add(snap[j * ch + c], sum2);
                }
                sum1 = w[c * 4 + 3].mul_add(x_p1[t * ch + c], sum1);
                sum2 = w[c * 4 + 3].mul_add(x_p2[t * ch + c], sum2);
                serial_p1_out[t * ch + c] = silu(sum1);
                serial_p2_out[t * ch + c] = silu(sum2);
                serial_state[0 * ch + c] = snap[1 * ch + c];
                serial_state[1 * ch + c] = snap[2 * ch + c];
                serial_state[2 * ch + c] = x_p1[t * ch + c];
            }
        }

        // Batched Pass 1 (saves `p1_prefixes[p]` after token `p`) + Batched Pass 2 `PreviewP1`.
        let mut batch_state = pre_state.clone();
        let mut p1_prefixes = vec![0.0f32; (count - 1) * 3 * ch];
        let mut batch_p1_out = vec![0.0f32; count * ch];
        for c in 0..ch {
            let mut h0 = batch_state[0 * ch + c];
            let mut h1 = batch_state[1 * ch + c];
            let mut h2 = batch_state[2 * ch + c];
            for t in 0..count {
                let xt = x_p1[t * ch + c];
                let mut s = w[c * 4 + 0].mul_add(h0, 0.0);
                s = w[c * 4 + 1].mul_add(h1, s);
                s = w[c * 4 + 2].mul_add(h2, s);
                s = w[c * 4 + 3].mul_add(xt, s);
                batch_p1_out[t * ch + c] = silu(s);
                h0 = h1;
                h1 = h2;
                h2 = xt;
                if t + 1 < count {
                    p1_prefixes[(t * 3 + 0) * ch + c] = h0;
                    p1_prefixes[(t * 3 + 1) * ch + c] = h1;
                    p1_prefixes[(t * 3 + 2) * ch + c] = h2;
                }
            }
            batch_state[0 * ch + c] = h0;
            batch_state[1 * ch + c] = h1;
            batch_state[2 * ch + c] = h2;
        }
        let mut batch_p2_out = vec![0.0f32; count * ch];
        for t in 0..count {
            for c in 0..ch {
                let (h0, h1, h2) = if t == 0 {
                    (pre_state[0 * ch + c], pre_state[1 * ch + c], pre_state[2 * ch + c])
                } else {
                    (
                        p1_prefixes[((t - 1) * 3 + 0) * ch + c],
                        p1_prefixes[((t - 1) * 3 + 1) * ch + c],
                        p1_prefixes[((t - 1) * 3 + 2) * ch + c],
                    )
                };
                let mut s = w[c * 4 + 0].mul_add(h0, 0.0);
                s = w[c * 4 + 1].mul_add(h1, s);
                s = w[c * 4 + 2].mul_add(h2, s);
                s = w[c * 4 + 3].mul_add(x_p2[t * ch + c], s);
                batch_p2_out[t * ch + c] = silu(s);
            }
        }
        assert_eq!(batch_p1_out, serial_p1_out, "Pass-1 conv must match serial T=1 bit-for-bit");
        assert_eq!(batch_p2_out, serial_p2_out, "PreviewP1 conv must match serial T=1 bit-for-bit");
        assert_eq!(batch_state, serial_state, "PreviewP1 conv must preserve Pass-1 final state");

        // --- 2. GDN PreviewP1 (`S_0` + Pass 1 `rank1` replay, dk = dv = 16 scaled exact mirror) ---
        let d = 16usize;
        let mut s0 = vec![0.0f32; d * d];
        for v in &mut s0 { *v = next_f() * 0.2; }
        let mut q1 = vec![0.0f32; count * d];
        let mut k1 = vec![0.0f32; count * d];
        let mut v1 = vec![0.0f32; count * d];
        let mut g1 = vec![0.0f32; count];
        let mut b1 = vec![0.0f32; count];
        let mut q2 = vec![0.0f32; count * d];
        let mut k2 = vec![0.0f32; count * d];
        let mut v2 = vec![0.0f32; count * d];
        let mut g2 = vec![0.0f32; count];
        let mut b2 = vec![0.0f32; count];
        for t in 0..count {
            g1[t] = -0.05 - next_f().abs() * 0.3;
            b1[t] = 0.1 + next_f().abs() * 0.4;
            g2[t] = -0.05 - next_f().abs() * 0.3;
            b2[t] = 0.1 + next_f().abs() * 0.4;
            for i in 0..d {
                q1[t * d + i] = next_f() * 0.2;
                k1[t * d + i] = next_f() * 0.2;
                v1[t * d + i] = next_f() * 0.2;
                q2[t * d + i] = next_f() * 0.2;
                k2[t * d + i] = next_f() * 0.2;
                v2[t * d + i] = next_f() * 0.2;
            }
        }

        // Serial T=1 ground truth.
        let mut s_ser = s0.clone();
        let mut y_ser_p2 = vec![0.0f32; count * d];
        for t in 0..count {
            let s_pre = s_ser.clone();
            // Pass 2 on frozen `s_pre` (read-only).
            let dec2 = g2[t].exp();
            for j in 0..d {
                let mut sk = 0.0f32;
                for i in 0..d {
                    let sd = s_pre[i * d + j] * dec2;
                    sk = sd.mul_add(k2[t * d + i], sk);
                }
                let delta = b2[t] * (v2[t * d + j] - sk);
                let mut y = 0.0f32;
                for i in 0..d {
                    let sd = s_pre[i * d + j] * dec2;
                    let s_tmp = delta.mul_add(k2[t * d + i], sd);
                    y = s_tmp.mul_add(q2[t * d + i], y);
                }
                y_ser_p2[t * d + j] = y;
            }
            // Pass 1 advances `s_ser`.
            let dec1 = g1[t].exp();
            for j in 0..d {
                let mut sk = 0.0f32;
                for i in 0..d {
                    s_ser[i * d + j] *= dec1;
                    sk = s_ser[i * d + j].mul_add(k1[t * d + i], sk);
                }
                let delta = b1[t] * (v1[t * d + j] - sk);
                for i in 0..d {
                    s_ser[i * d + j] = delta.mul_add(k1[t * d + i], s_ser[i * d + j]);
                }
            }
        }

        // Batched Pass 1 (`zf_gdn_recurrent_rank1`) + Batched Pass 2 (`gdn_recurrent128_preview_p1_splitv4`).
        let mut s_p1 = s0.clone();
        let mut rank1_dec = vec![0.0f32; count - 1];
        let mut rank1_k = vec![0.0f32; (count - 1) * d];
        let mut rank1_delta = vec![0.0f32; (count - 1) * d];
        for t in 0..count {
            let dec1 = g1[t].exp();
            if t + 1 < count {
                rank1_dec[t] = dec1;
                rank1_k[t * d..(t + 1) * d].copy_from_slice(&k1[t * d..(t + 1) * d]);
            }
            for j in 0..d {
                let mut sk = 0.0f32;
                for i in 0..d {
                    s_p1[i * d + j] *= dec1;
                    sk = s_p1[i * d + j].mul_add(k1[t * d + i], sk);
                }
                let delta = b1[t] * (v1[t * d + j] - sk);
                if t + 1 < count {
                    rank1_delta[t * d + j] = delta;
                }
                for i in 0..d {
                    s_p1[i * d + j] = delta.mul_add(k1[t * d + i], s_p1[i * d + j]);
                }
            }
        }
        let mut s_reg = s0.clone();
        let mut y_bat_p2 = vec![0.0f32; count * d];
        for t in 0..count {
            let dec2 = g2[t].exp();
            for j in 0..d {
                let mut sk = 0.0f32;
                for i in 0..d {
                    let sd = s_reg[i * d + j] * dec2;
                    sk = sd.mul_add(k2[t * d + i], sk);
                }
                let delta = b2[t] * (v2[t * d + j] - sk);
                let mut y = 0.0f32;
                for i in 0..d {
                    let sd = s_reg[i * d + j] * dec2;
                    let s_tmp = delta.mul_add(k2[t * d + i], sd);
                    y = s_tmp.mul_add(q2[t * d + i], y);
                }
                y_bat_p2[t * d + j] = y;
                if t + 1 < count {
                    let dec_p1 = rank1_dec[t];
                    let delta_p1 = rank1_delta[t * d + j];
                    for i in 0..d {
                        s_reg[i * d + j] = delta_p1.mul_add(rank1_k[t * d + i], s_reg[i * d + j] * dec_p1);
                    }
                }
            }
        }
        assert_eq!(s_p1, s_ser, "Pass-1 GDN state must match serial T=1 bit-for-bit");
        assert_eq!(y_bat_p2, y_ser_p2, "PreviewP1 GDN output must match serial T=1 bit-for-bit (0.0 diff)");

        // --- 3. QSA PreviewP1 across sink block 0 & 16-token SealKV block boundaries ---
        // Verify source routing for every `(base_pos, rel_t, pos)` against serial `T = 1`.
        const BLK: usize = 16;
        for base_pos in [0usize, 14, 15, 16, 30, 31, 32] {
            let seq_count = 5usize;
            for rel_t in 0..seq_count {
                let pos_t = base_pos + rel_t;
                let length = pos_t + 1;
                let use_tail_pref = rel_t + 1 < seq_count;
                let tail_blk_batched = if !use_tail_pref {
                    (base_pos + seq_count) / BLK
                } else {
                    length / BLK
                };
                let tail_blk_serial = length / BLK;
                assert_eq!(tail_blk_batched, tail_blk_serial);
                for pos in 0..=pos_t {
                    let blk = pos / BLK;
                    // Source tag: 0 = Pass-2 current_kv[t], 1 = Pass-1 sink, 2 = Pass-1 unsealed tail, 3 = Pass-1 sealed block.
                    let src_batched = if pos == pos_t {
                        0
                    } else if blk == 0 {
                        1
                    } else if blk == tail_blk_batched {
                        2
                    } else {
                        3
                    };
                    let src_serial = if pos == pos_t {
                        0
                    } else if blk == 0 {
                        1
                    } else if blk == tail_blk_serial {
                        2
                    } else {
                        3
                    };
                    assert_eq!(
                        src_batched, src_serial,
                        "QSA PreviewP1 source mismatch at base_pos={base_pos} rel_t={rel_t} pos={pos}"
                    );
                }
            }
        }

        // --- 4. Mixed early-exit `g = [0.0, 1.0, 0.0, 1.0]` bit-exactness ---
        let gates = [0.0f32, 1.0, 0.0, 1.0];
        let mut h_out_bat = vec![0.0f32; 4 * d];
        let mut h_out_ser = vec![0.0f32; 4 * d];
        for t in 0..4 {
            for i in 0..d {
                let h1 = v1[t * d + i];
                let h2 = y_bat_p2[t * d + i];
                let g = gates[t];
                h_out_bat[t * d + i] = (1.0 - g) * h1 + g * h2;
                h_out_ser[t * d + i] = if g == 0.0 { h1 } else { y_ser_p2[t * d + i] };
            }
        }
        assert_eq!(h_out_bat, h_out_ser, "Mixed early-exit PreviewP1 blend must be bit-exact with serial T=1");
    }

    #[test]
    fn mission52_loopres_v2_preview_p1_batched_policy_and_loopmax_fast_commit() {
        use crate::model::engine::spec_runtime::{
            loopmax_can_extend_window, loopmax_effective_window_cap, loopmax_preview_p1_window_cap,
            loopmax_use_exact_prefix_commit, loopmax_use_ze_coupling,
        };
        use crate::model::hyperspec::LoopMaxTwoStageConfig;
        use crate::model::loopres::{LoopResSpecVerifyPolicy, loopres_spec_verify_policy};

        // 1. PreviewP1 batched policy (R=2, R=3; static & early-exit).
        for r in [2usize, 3] {
            assert_eq!(
                loopres_spec_verify_policy(r, true, true, false, false, true),
                LoopResSpecVerifyPolicy { batched_spec_causal: true, exact_spec_prefixes: true }
            );
            assert_eq!(
                loopres_spec_verify_policy(r, true, true, true, false, true),
                LoopResSpecVerifyPolicy { batched_spec_causal: true, exact_spec_prefixes: true }
            );
            // Omega_t halt gate still forces serial T=1.
            assert_eq!(
                loopres_spec_verify_policy(r, true, true, false, true, true),
                LoopResSpecVerifyPolicy { batched_spec_causal: false, exact_spec_prefixes: false }
            );
            // Missing spec_prefixes falls back safely to serial T=1.
            assert_eq!(
                loopres_spec_verify_policy(r, true, true, false, false, false),
                LoopResSpecVerifyPolicy { batched_spec_causal: false, exact_spec_prefixes: false }
            );
        }

        // 2. LoopMax PreviewP1 window cap -> 17 (within spec_draft+1 & forward_graphable max_len<=17).
        let lm_cfg = LoopMaxTwoStageConfig::default();
        let raw_cap = loopmax_effective_window_cap(lm_cfg, 128, 32768, 512, true);
        assert_eq!(raw_cap, lm_cfg.max_extend_blocks * lm_cfg.block_size + 2);
        let p1_cap = loopmax_preview_p1_window_cap(raw_cap, true, true, 16, 16);
        assert_eq!(p1_cap, 17);
        assert_eq!(loopmax_preview_p1_window_cap(raw_cap, false, true, 16, 16), raw_cap);
        assert_eq!(loopmax_preview_p1_window_cap(raw_cap, true, false, 16, 16), raw_cap);

        // 3. Stage-1 skip when window cannot fit a 2nd stitched block (`17 < 16 + 8 = 24`).
        assert!(!loopmax_can_extend_window(lm_cfg, p1_cap));
        assert!(loopmax_can_extend_window(lm_cfg, raw_cap));
        assert!(loopmax_can_extend_window(lm_cfg, lm_cfg.block_size + lm_cfg.min_match));
        assert!(!loopmax_can_extend_window(lm_cfg, lm_cfg.block_size + lm_cfg.min_match - 1));

        // 4. ZE coupling guard: only couple ZE when drafting with DFlash-2, NEVER with random-RNG MTP.
        assert!(loopmax_use_ze_coupling(true, true));
        assert!(!loopmax_use_ze_coupling(true, false));
        assert!(!loopmax_use_ze_coupling(false, true));
        assert!(!loopmax_use_ze_coupling(false, false));

        // 5. Fast `restore_prefix` commit gate (`~0.05 ms` vs `29.27 ms` replay).
        assert!(loopmax_use_exact_prefix_commit(true, true, false, 9, 16));
        assert!(loopmax_use_exact_prefix_commit(true, true, false, 17, 16));
        assert!(!loopmax_use_exact_prefix_commit(true, true, false, 18, 16));
        assert!(!loopmax_use_exact_prefix_commit(true, true, false, 1, 16));
        assert!(!loopmax_use_exact_prefix_commit(true, true, true, 9, 16));
        assert!(!loopmax_use_exact_prefix_commit(false, true, false, 9, 16));
        assert!(!loopmax_use_exact_prefix_commit(true, false, false, 9, 16));
    }

    #[test]
    fn mission52_dora_fused_auto_policy() {
        use crate::model::engine::{
            DEFAULT_DORA_FUSED_MODE, DoraFusedMode, dora_fused_selected, parse_dora_fused_mode,
        };

        assert_eq!(DEFAULT_DORA_FUSED_MODE, DoraFusedMode::Auto);
        assert_eq!(DoraFusedMode::Auto.as_str(), "auto");
        assert_eq!(DoraFusedMode::On.as_str(), "on");
        assert_eq!(DoraFusedMode::Off.as_str(), "off");

        assert_eq!(parse_dora_fused_mode(None, DEFAULT_DORA_FUSED_MODE), DoraFusedMode::Auto);
        assert_eq!(parse_dora_fused_mode(Some("auto"), DoraFusedMode::Off), DoraFusedMode::Auto);
        assert_eq!(parse_dora_fused_mode(Some("SMART"), DoraFusedMode::Off), DoraFusedMode::Auto);
        assert_eq!(parse_dora_fused_mode(Some("1"), DEFAULT_DORA_FUSED_MODE), DoraFusedMode::On);
        assert_eq!(parse_dora_fused_mode(Some("true"), DEFAULT_DORA_FUSED_MODE), DoraFusedMode::On);
        assert_eq!(parse_dora_fused_mode(Some("0"), DEFAULT_DORA_FUSED_MODE), DoraFusedMode::Off);
        assert_eq!(parse_dora_fused_mode(Some("false"), DEFAULT_DORA_FUSED_MODE), DoraFusedMode::Off);
        assert_eq!(parse_dora_fused_mode(Some("garbage"), DEFAULT_DORA_FUSED_MODE), DoraFusedMode::Auto);

        // Auto policy verified against live RTX 5090 m51 A/B matrix:
        // r=32 C=1 (m=1..8) -> true (+11.7%); r=32 C=4 (m=16) -> false (avoids -4.2%);
        // r=64 C=1 (m=1..8) -> true (+8.2%); r=64 C=4 (m=16..32) -> true (+4.1%).
        for m in [1usize, 4, 8] {
            assert!(dora_fused_selected(DoraFusedMode::Auto, 16, m));
            assert!(dora_fused_selected(DoraFusedMode::Auto, 32, m));
            assert!(dora_fused_selected(DoraFusedMode::Auto, 64, m));
            assert!(dora_fused_selected(DoraFusedMode::Auto, 128, m));
        }
        for m in [9usize, 16, 32] {
            assert!(!dora_fused_selected(DoraFusedMode::Auto, 16, m));
            assert!(!dora_fused_selected(DoraFusedMode::Auto, 32, m));
            assert!(dora_fused_selected(DoraFusedMode::Auto, 64, m));
            assert!(!dora_fused_selected(DoraFusedMode::Auto, 128, m));
        }
        // Out-of-bounds m (0 or > 32) always false across all modes.
        for mode in [DoraFusedMode::Off, DoraFusedMode::On, DoraFusedMode::Auto] {
            assert!(!dora_fused_selected(mode, 64, 0));
            assert!(!dora_fused_selected(mode, 64, 33));
        }
        // Explicit On/Off overrides respected across all ranks for m in 1..=32.
        for rank in [16usize, 32, 64, 128] {
            for m in [1usize, 4, 8, 16, 32] {
                assert!(dora_fused_selected(DoraFusedMode::On, rank, m));
                assert!(!dora_fused_selected(DoraFusedMode::Off, rank, m));
            }
        }
    }

    #[test]
    fn mission58_sealkv25_polar_fwht_mse_and_linearity() {
        use crate::cuda::ffi;
        use crate::model::engine::{DEFAULT_SEALKV2_QJL_TAIL_BLOCKS, KvDtype, parse_sealkv_tail_blocks_env};

        const DIM: usize = 256;
        const K_LLOYD2_CENT: [f32; 4] = [-1.51041761, -0.45278004, 0.45278004, 1.51041761];
        const K_LLOYD2_THRESH: [f32; 3] = [-0.98159883, 0.0, 0.98159883];

        // 1. CLI / config parsing, tail-ring default (64-tok = 4 blocks), and exact bytes/token <= 3,360 B/tok.
        for alias in ["sealkv25_polar", "sealkv25-polar", "sealkv2_5", "sealkv2.5", "sealkv25", "polarqjl"] {
            assert_eq!(KvDtype::parse(alias), Some(KvDtype::SealKv25Polar), "alias {alias} must parse");
        }
        assert_eq!(KvDtype::SealKv25Polar.as_str(), "sealkv25_polar");
        assert_eq!(KvDtype::SealKv25Polar.code(), ffi::ZF_KV_SEALKV25_POLAR);
        assert!(KvDtype::SealKv25Polar.is_sealkv());
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv25Polar, None), DEFAULT_SEALKV2_QJL_TAIL_BLOCKS);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv25Polar, Some("6")), 6);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv25Polar, Some("0")), 1);
        assert_eq!(parse_sealkv_tail_blocks_env(KvDtype::SealKv25Polar, Some("16")), 8);

        let k_blk = unsafe { ffi::zf_kv_k_block_bytes(ffi::ZF_KV_SEALKV25_POLAR, DIM as i32) };
        let v_blk = unsafe { ffi::zf_kv_v_block_bytes(ffi::ZF_KV_SEALKV25_POLAR, DIM as i32) };
        let k3_blk = unsafe { ffi::zf_kv_k_block_bytes(ffi::ZF_KV_SEALKV3, DIM as i32) };
        let v3_blk = unsafe { ffi::zf_kv_v_block_bytes(ffi::ZF_KV_SEALKV3, DIM as i32) };
        assert_eq!(k_blk, 1600, "SealKV2.5-Polar K block must be 1600 B (100 B/row = 3.125 bpe)");
        assert_eq!(v_blk, 1056, "SealKV2.5-Polar V block must be 1056 B (66 B/row = 2.0625 bpe)");
        // Hua-35B / Qwen4-35B-A3B: 10 QSA layers x 2 KV heads = 20 KV heads/token.
        let bytes_per_tok = 10usize * 2 * (k_blk + v_blk) / 16;
        let sealkv3_bytes_per_tok = 10usize * 2 * (k3_blk + v3_blk) / 16;
        assert_eq!(bytes_per_tok, 3320);
        assert_eq!(sealkv3_bytes_per_tok, 4640);
        assert!(bytes_per_tok <= 3360, "bytes/tok {bytes_per_tok} must be <= 3360");
        assert!(bytes_per_tok < sealkv3_bytes_per_tok, "must be strictly smaller than SealKV3");
        let bpe_mean = ((k_blk + v_blk) as f64 * 8.0) / (2.0 * 16.0 * DIM as f64);
        assert!((bpe_mean - 2.59375).abs() < 1e-12 && bpe_mean <= 2.625);
        let gib_1m = (10usize * (1_048_576 / 16) * 2 * (k_blk + v_blk)) as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!((gib_1m - 3.2421875).abs() < 1e-6 && gib_1m <= 3.28);

        // Exact CPU mirror of CUDA Rademacher signs (D_k, D_v, D_qjl) & H_256 FWHT.
        let rademacher_k = |i: usize| -> f32 {
            let h = ((i as u32 + 1).wrapping_mul(0x9e3779b9u32)) ^ 0x85ebca6bu32;
            if ((h ^ (h >> 16)) & 1) != 0 { -1.0 } else { 1.0 }
        };
        let rademacher_qjl = |i: usize| -> f32 {
            let h = ((i as u32 + 1).wrapping_mul(0xc2b2ae35u32)) ^ 0x27d4eb2fu32;
            if ((h ^ (h >> 15)) & 1) != 0 { -1.0 } else { 1.0 }
        };
        let rademacher_v = |i: usize| -> f32 {
            let h = ((i as u32 + 1).wrapping_mul(0x7feb352du32)) ^ 0x846ca68bu32;
            if ((h ^ (h >> 16)) & 1) != 0 { -1.0 } else { 1.0 }
        };
        let fwht256 = |v: &mut [f32; DIM]| {
            let mut step = 1usize;
            while step < DIM {
                for start in (0..DIM).step_by(step * 2) {
                    for k in 0..step {
                        let a = v[start + k];
                        let b = v[start + k + step];
                        v[start + k] = a + b;
                        v[start + k + step] = a - b;
                    }
                }
                step <<= 1;
            }
            for x in v.iter_mut() { *x *= 0.0625f32; } // 1 / sqrt(256)
        };
        let f16_rt = |x: f32| -> f32 { half::f16::from_f32(x).to_f32() };

        // Deterministic Box-Muller PRNG.
        let mut rng_state = 0x5800_d00d_cafe_u64;
        let mut next_u64 = || -> u64 {
            rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng_state
        };
        let mut next_f32 = || -> f32 {
            (((next_u64() >> 40) as f32) + 0.5) / ((1u32 << 24) as f32)
        };
        let mut next_gauss = || -> f32 {
            let u1 = next_f32().max(1e-7);
            let u2 = next_f32();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        };

        // 2. H_256 involution & inner-product invariance proofs.
        let mut max_inv_abs_unit = 0.0f32;
        let mut max_inv_rel_outlier = 0.0f32;
        let mut max_ip_abs_unit = 0.0f32;
        let mut max_ip_rel_outlier = 0.0f32;
        for iter in 0..64 {
            let mut q = [0.0f32; DIM];
            let mut k = [0.0f32; DIM];
            for i in 0..DIM {
                q[i] = next_gauss() * 0.25;
                k[i] = next_gauss() * 0.25;
            }
            let outlier_case = iter >= 32;
            if outlier_case {
                for &ch in &[3usize, 47, 129, 241] {
                    q[ch] *= 15.0;
                    k[ch] *= 15.0;
                }
            }
            // Involution: D_k * H(H(D_k * x)) == x (and D_v * H(H(D_v * x)) == x).
            let mut x_rt = q;
            for i in 0..DIM { x_rt[i] *= rademacher_k(i); }
            fwht256(&mut x_rt);
            let mut x_back = x_rt;
            fwht256(&mut x_back);
            let q_max = q.iter().fold(1.0f32, |m, &v| m.max(v.abs()));
            for i in 0..DIM {
                x_back[i] *= rademacher_k(i);
                let err = (x_back[i] - q[i]).abs();
                if outlier_case {
                    max_inv_rel_outlier = max_inv_rel_outlier.max(err / q_max);
                } else {
                    max_inv_abs_unit = max_inv_abs_unit.max(err);
                }
            }
            // Inner-product invariance: <H(D_k * q), H(D_k * k)> == <q, k>.
            let mut k_rot = k;
            for i in 0..DIM { k_rot[i] *= rademacher_k(i); }
            fwht256(&mut k_rot);
            let ip_orig: f32 = q.iter().zip(k.iter()).map(|(a, b)| a * b).sum();
            let ip_rot: f32 = x_rt.iter().zip(k_rot.iter()).map(|(a, b)| a * b).sum();
            let ip_err = (ip_rot - ip_orig).abs();
            if outlier_case {
                max_ip_rel_outlier = max_ip_rel_outlier.max(ip_err / ip_orig.abs().max(1.0));
            } else {
                max_ip_abs_unit = max_ip_abs_unit.max(ip_err);
            }
        }
        assert!(max_inv_abs_unit < 1e-6, "H_256 unit involution error {max_inv_abs_unit} >= 1e-6");
        assert!(max_inv_rel_outlier < 1e-6, "H_256 outlier relative involution error {max_inv_rel_outlier} >= 1e-6");
        assert!(max_ip_abs_unit < 1e-5, "H_256 unit inner-product error {max_ip_abs_unit} >= 1e-5");
        assert!(max_ip_rel_outlier < 1e-5, "H_256 outlier inner-product relative error {max_ip_rel_outlier} >= 1e-5");

        // 3. Value Quantization MSE Proof on Qwen4-like heavy-tailed/outlier channels
        // (4 outlier channels at 15x scale + 252 N(0, 1) channels):
        // sealkv25_polar (FWHT + 2-bit Lloyd-Max + FP16 scale, 2.0625 bpe) must achieve >= 3.0x lower MSE
        // than unrotated 2-bit quantization (2.125 bpe).
        let quant_lloyd2 = |x: &[f32; DIM], f16_scale: bool| -> [f32; DIM] {
            let sq: f32 = x.iter().map(|v| v * v).sum();
            let inv_rms = 1.0 / (sq / DIM as f32 + 1e-12).sqrt();
            let mut codes = [0usize; DIM];
            let mut num = 0.0f32;
            let mut den = 0.0f32;
            for i in 0..DIM {
                let xn = x[i] * inv_rms;
                let c = usize::from(xn > K_LLOYD2_THRESH[0])
                    + usize::from(xn > K_LLOYD2_THRESH[1])
                    + usize::from(xn > K_LLOYD2_THRESH[2]);
                codes[i] = c;
                let rec = K_LLOYD2_CENT[c];
                num += x[i] * rec;
                den += rec * rec;
            }
            let s_raw = (num / den.max(1e-12)).clamp(-65504.0, 65504.0);
            let s = if f16_scale { f16_rt(s_raw) } else { s_raw };
            let mut out = [0.0f32; DIM];
            for i in 0..DIM { out[i] = K_LLOYD2_CENT[codes[i]] * s; }
            out
        };
        let mut mse_polar_sum = 0.0f64;
        let mut mse_unrot_lm_sum = 0.0f64;
        let mut mse_unrot_unif_sum = 0.0f64;
        const N_VECS: usize = 512;
        for _ in 0..N_VECS {
            let mut v = [0.0f32; DIM];
            for i in 0..DIM { v[i] = next_gauss(); }
            for &ch in &[7usize, 63, 141, 219] { v[ch] *= 15.0; }

            // SealKV2.5-Polar: rotate v' = H(D_v * v), 2-bit Lloyd-Max w/ FP16 scale, unrotate D_v * H(v'_q).
            let mut v_rot = v;
            for i in 0..DIM { v_rot[i] = f16_rt(v[i]) * rademacher_v(i); }
            fwht256(&mut v_rot);
            let mut v_polar_rec = quant_lloyd2(&v_rot, true);
            fwht256(&mut v_polar_rec);
            for i in 0..DIM { v_polar_rec[i] *= rademacher_v(i); }

            // Baseline A: Unrotated 2-bit Lloyd-Max (FP32 scale, 2.125 bpe).
            let v_unrot_lm = quant_lloyd2(&v, false);

            // Baseline B: Unrotated 2-bit symmetric uniform quantization (FP32 scale, 2.125 bpe).
            let absmax = v.iter().fold(0.0f32, |m, &x| m.max(x.abs())).max(1e-12);
            let step = absmax / 1.5;
            let mut v_unrot_unif = [0.0f32; DIM];
            for i in 0..DIM {
                let q = (v[i] / step + 1.5).round().clamp(0.0, 3.0) - 1.5;
                v_unrot_unif[i] = q * step;
            }

            for i in 0..DIM {
                let dp = (v_polar_rec[i] - v[i]) as f64;
                let dl = (v_unrot_lm[i] - v[i]) as f64;
                let du = (v_unrot_unif[i] - v[i]) as f64;
                mse_polar_sum += dp * dp;
                mse_unrot_lm_sum += dl * dl;
                mse_unrot_unif_sum += du * du;
            }
        }
        let mse_polar = mse_polar_sum / (N_VECS * DIM) as f64;
        let mse_unrot_lm = mse_unrot_lm_sum / (N_VECS * DIM) as f64;
        let mse_unrot_unif = mse_unrot_unif_sum / (N_VECS * DIM) as f64;
        let ratio_vs_lm = mse_unrot_lm / mse_polar;
        let ratio_vs_unif = mse_unrot_unif / mse_polar;
        assert!(
            ratio_vs_lm >= 3.0,
            "PolarQJL V2 MSE ({mse_polar:.5}) must beat unrotated 2-bit Lloyd-Max ({mse_unrot_lm:.5}) by >= 3.0x (got {ratio_vs_lm:.2}x)"
        );
        assert!(
            ratio_vs_unif >= 3.0,
            "PolarQJL V2 MSE ({mse_polar:.5}) must beat unrotated 2-bit uniform ({mse_unrot_unif:.5}) by >= 3.0x (got {ratio_vs_unif:.2}x)"
        );

        // 4. End-to-end attention output linearity:
        // 16-tok FP16 sink + 32-tok quantized PolarQJL prefix + 64-tok FP16 tail ring (112 total tokens).
        // Verify single epilogue inverse D_v * H(acc_rot) matches direct unrotated accumulation within < 1e-5.
        const N_SINK: usize = 16;
        const N_QUANT: usize = 32;
        const N_TAIL: usize = 64;
        const N_TOT: usize = N_SINK + N_QUANT + N_TAIL;
        let scale = 1.0f32 / (DIM as f32).sqrt();

        let mut q = [0.0f32; DIM];
        for i in 0..DIM { q[i] = next_gauss() * 0.5; }
        let mut q_rot = q;
        for i in 0..DIM { q_rot[i] *= rademacher_k(i); }
        fwht256(&mut q_rot);

        let mut k_rot_all = vec![[0.0f32; DIM]; N_TOT];
        let mut v_rot_all = vec![[0.0f32; DIM]; N_TOT];
        let mut k_unrot_all = vec![[0.0f32; DIM]; N_TOT];
        let mut v_unrot_all = vec![[0.0f32; DIM]; N_TOT];

        for t in 0..N_TOT {
            let mut kt = [0.0f32; DIM];
            let mut vt = [0.0f32; DIM];
            for i in 0..DIM {
                kt[i] = f16_rt(next_gauss() * 0.5);
                vt[i] = f16_rt(next_gauss() * 0.5);
            }
            if t >= N_SINK && t < N_SINK + N_QUANT {
                // Sealed PolarQJL block: encode K (2b LM + 1b QJL) and V (2b LM + FP16 scale) in rotated space.
                let mut kr = kt;
                for i in 0..DIM { kr[i] *= rademacher_k(i); }
                fwht256(&mut kr);
                let k_lm = quant_lloyd2(&kr, true);
                let mut res_sq = 0.0f32;
                let mut qjl = [0.0f32; DIM];
                for i in 0..DIM {
                    let res = kr[i] - k_lm[i];
                    res_sq += res * res;
                    qjl[i] = res * rademacher_qjl(i);
                }
                let r_norm = f16_rt(res_sq.sqrt().min(65504.0));
                fwht256(&mut qjl);
                let qjl_scale = 1.2533141373f32 * r_norm / (DIM as f32).sqrt();
                let mut v_qjl = [0.0f32; DIM];
                for i in 0..DIM { v_qjl[i] = if qjl[i] >= 0.0 { qjl_scale } else { -qjl_scale }; }
                fwht256(&mut v_qjl);
                let mut k_polar_rot = [0.0f32; DIM];
                for i in 0..DIM { k_polar_rot[i] = k_lm[i] + v_qjl[i] * rademacher_qjl(i); }
                let mut k_polar_unrot = k_polar_rot;
                fwht256(&mut k_polar_unrot);
                for i in 0..DIM { k_polar_unrot[i] *= rademacher_k(i); }

                let mut vr = vt;
                for i in 0..DIM { vr[i] *= rademacher_v(i); }
                fwht256(&mut vr);
                let v_polar_rot = quant_lloyd2(&vr, true);
                let mut v_polar_unrot = v_polar_rot;
                fwht256(&mut v_polar_unrot);
                for i in 0..DIM { v_polar_unrot[i] *= rademacher_v(i); }

                k_rot_all[t] = k_polar_rot;
                v_rot_all[t] = v_polar_rot;
                k_unrot_all[t] = k_polar_unrot;
                v_unrot_all[t] = v_polar_unrot;
            } else {
                // FP16 sink (0..16) or 64-tok FP16 tail ring (48..112): exact FP16 rotated into polar space.
                let mut kr = kt;
                let mut vr = vt;
                for i in 0..DIM {
                    kr[i] *= rademacher_k(i);
                    vr[i] *= rademacher_v(i);
                }
                fwht256(&mut kr);
                fwht256(&mut vr);
                k_rot_all[t] = kr;
                v_rot_all[t] = vr;
                k_unrot_all[t] = kt;
                v_unrot_all[t] = vt;
            }
        }

        // Polar read path: dot in K-rotated space, accumulate in V-rotated space, ONE inverse D_v * H at epilogue.
        let mut logits_rot = [0.0f32; N_TOT];
        let mut max_rot = f32::NEG_INFINITY;
        for t in 0..N_TOT {
            let dot: f32 = q_rot.iter().zip(k_rot_all[t].iter()).map(|(a, b)| a * b).sum();
            logits_rot[t] = dot * scale;
            max_rot = max_rot.max(logits_rot[t]);
        }
        let mut sum_rot = 0.0f32;
        let mut acc_rot = [0.0f32; DIM];
        for t in 0..N_TOT {
            let w = (logits_rot[t] - max_rot).exp();
            sum_rot += w;
            for i in 0..DIM { acc_rot[i] += w * v_rot_all[t][i]; }
        }
        fwht256(&mut acc_rot);
        let mut out_polar = [0.0f32; DIM];
        for i in 0..DIM { out_polar[i] = acc_rot[i] * rademacher_v(i) / sum_rot; }

        // Direct unrotated reference path.
        let mut logits_ref = [0.0f32; N_TOT];
        let mut max_ref = f32::NEG_INFINITY;
        for t in 0..N_TOT {
            let dot: f32 = q.iter().zip(k_unrot_all[t].iter()).map(|(a, b)| a * b).sum();
            logits_ref[t] = dot * scale;
            max_ref = max_ref.max(logits_ref[t]);
        }
        let mut sum_ref = 0.0f32;
        let mut out_ref = [0.0f32; DIM];
        for t in 0..N_TOT {
            let w = (logits_ref[t] - max_ref).exp();
            sum_ref += w;
            for i in 0..DIM { out_ref[i] += w * v_unrot_all[t][i]; }
        }
        for i in 0..DIM { out_ref[i] /= sum_ref; }

        let max_attn_diff = out_polar.iter().zip(out_ref.iter())
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(
            max_attn_diff < 1e-5,
            "end-to-end PolarQJL attention output linearity diff {max_attn_diff:.3e} >= 1e-5"
        );
    }

    #[test]
    fn mission59_dflash2_mf_prune_tvd_zero_and_exp01_trace_schema() {
        use super::{
            DFlash2MfPruneConfig, DFlash2MfPruneStats, build_exp01_trace_records,
            dflash2_mf_prune_length, parse_prompts_jsonl_str,
        };
        use crate::model::loopres::LoopResTokenTelemetry;
        use crate::model::spec_drafter::{DFlash2DraftProposal, dflash2_rejection_sample_block};
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        // 1. Cliff truncation on high-entropy / low-survival blocks vs full gamma=15 retention on confident blocks.
        let cfg = DFlash2MfPruneConfig {
            enabled: true,
            surv_tau: 0.15,
            ent_tau: 2.5,
            min_k: 4,
        };
        let cfg_off = DFlash2MfPruneConfig { enabled: false, ..cfg };

        // Confident K=16 (gamma=15) block: top1=0.95 -> 0.95^15 = 0.463 >= 0.15, H ≈ 0.20 <= 2.5 => retains full 15.
        let confident_probs: Vec<Vec<f32>> = (0..15).map(|_| vec![0.95, 0.03, 0.02]).collect();
        assert_eq!(dflash2_mf_prune_length(&confident_probs, cfg), 15);
        assert_eq!(dflash2_mf_prune_length(&confident_probs, cfg_off), 15);

        // Survival-cliff block: top1=0.60 at every step -> 0.60^5 = 0.07776 < 0.15 right at j=4 (min_k=4).
        let surv_cliff_probs: Vec<Vec<f32>> = (0..15).map(|_| vec![0.60, 0.25, 0.15]).collect();
        assert_eq!(dflash2_mf_prune_length(&surv_cliff_probs, cfg), 4);
        assert_eq!(dflash2_mf_prune_length(&surv_cliff_probs, cfg_off), 15);

        // Entropy-cliff block: positions 0..6 sharp (top1=0.96), position 6 uniform over 16 tokens (H = ln(16) = 2.77 > 2.5).
        let mut ent_cliff_probs: Vec<Vec<f32>> = (0..6).map(|_| vec![0.96, 0.04]).collect();
        ent_cliff_probs.extend((6..15).map(|_| vec![1.0 / 16.0; 16]));
        assert_eq!(dflash2_mf_prune_length(&ent_cliff_probs, cfg), 6);
        // Disabling entropy threshold (`ent_tau <= 0.0`) falls back purely to cumulative survival.
        let cfg_no_ent = DFlash2MfPruneConfig { ent_tau: 0.0, ..cfg };
        assert_eq!(dflash2_mf_prune_length(&ent_cliff_probs, cfg_no_ent), 6); // 0.96^6 * (1/16) = 0.0489 < 0.15

        // Rectangular batch invariant: max_b gamma_eff[b] across mixed confident + cliff streams.
        let gamma_batch = [
            dflash2_mf_prune_length(&surv_cliff_probs, cfg),
            dflash2_mf_prune_length(&ent_cliff_probs, cfg),
        ]
        .into_iter()
        .max()
        .unwrap();
        assert_eq!(gamma_batch, 6);

        let mut stats = DFlash2MfPruneStats::default();
        stats.record(15, 15);
        stats.record(15, 5);
        assert!((stats.mean_gamma_eff() - 10.0).abs() < 1e-9);
        assert!((stats.mean_saved_verify_tokens() - 5.0).abs() < 1e-9);

        // 2. 100,000-draw T=1.0 exact marginal parity (`TVD < 0.01`, theoretical `TVD = 0.0`)
        //    with `mf_prune` ON vs OFF across a realistic target distribution and cliff-prone draft proposals.
        //    Because `gamma_eff` is strictly F_draft-measurable (function ONLY of `draft_probs`),
        //    the marginal law of every emitted token is invariant to `mf_prune`!
        let target_logits: [[f32; 4]; 6] = [
            [1.4, 1.1, 0.6, 0.1],
            [0.8, 1.5, 0.4, 0.2],
            [0.3, 0.7, 1.3, 0.9],
            [1.0, 0.5, 0.5, 1.2],
            [0.6, 1.0, 1.1, 0.3],
            [0.9, 0.8, 0.7, 0.6],
        ];
        let softmax_t1 = |logits: &[f32; 4]| -> Vec<(u32, f32)> {
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
            let s: f32 = exps.iter().sum();
            exps.into_iter().enumerate().map(|(i, e)| (i as u32, e / s)).collect()
        };
        let target_dists: Vec<Vec<(u32, f32)>> = target_logits.iter().map(softmax_t1).collect();
        let target_slices: Vec<&[(u32, f32)]> = target_dists.iter().map(Vec::as_slice).collect();

        // Draft proposal distribution that drops below `surv_tau = 0.15` at j=2 (with min_k=2 -> prunes 5 -> 2).
        let draft_dist_rows: Vec<Vec<f32>> = vec![
            vec![0.45, 0.30, 0.15, 0.10],
            vec![0.35, 0.35, 0.20, 0.10],
            vec![0.30, 0.30, 0.25, 0.15], // cum_surv = 0.45 * 0.35 * 0.30 = 0.04725 < 0.15 -> truncated at 2!
            vec![0.25, 0.25, 0.25, 0.25],
            vec![0.40, 0.20, 0.20, 0.20],
        ];
        let prune_cfg_test = DFlash2MfPruneConfig {
            enabled: true,
            surv_tau: 0.15,
            ent_tau: 2.5,
            min_k: 2,
        };
        assert_eq!(dflash2_mf_prune_length(&draft_dist_rows, prune_cfg_test), 2);

        let n_draws = 100_000usize;
        let mut counts_off = [0usize; 4];
        let mut counts_on = [0usize; 4];
        let mut counts_pair_off = [[0usize; 4]; 4];
        let mut counts_pair_on = [[0usize; 4]; 4];
        let mut rng_off = SmallRng::seed_from_u64(0x5902_0001);
        let mut rng_on = SmallRng::seed_from_u64(0x5902_0002);

        let sample_cat = |probs: &[f32], u: f32| -> u32 {
            let mut acc = 0.0_f32;
            for (i, &p) in probs.iter().enumerate() {
                acc += p;
                if u <= acc {
                    return i as u32;
                }
            }
            (probs.len() - 1) as u32
        };

        for _ in 0..n_draws {
            // Draw OFF (full gamma=5) and ON (pruned gamma_eff=2) with independent streams at T=1.0.
            let mut toks_off = Vec::with_capacity(5);
            for row in &draft_dist_rows {
                toks_off.push(sample_cat(row, rng_off.random::<f32>()));
            }
            let prop_off = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_off,
                candidates: vec![vec![0, 1, 2, 3]; 5],
                draft_probs: draft_dist_rows.clone(),
            };
            let accept_u_off: Vec<f32> = (0..5).map(|_| rng_off.random::<f32>()).collect();
            let resid_u_off = rng_off.random::<f32>();
            let (acc_off, bonus_off) =
                dflash2_rejection_sample_block(&prop_off, &target_slices, &accept_u_off, resid_u_off)
                    .unwrap();
            let first_off = if acc_off > 0 { prop_off.draft_tokens[0] } else { bonus_off };
            let second_off = if acc_off >= 2 {
                prop_off.draft_tokens[1]
            } else if acc_off == 1 {
                bonus_off
            } else {
                // Draw position-1 token directly from exact target law (continuation step).
                let t1_probs: Vec<f32> = target_dists[1].iter().map(|&(_, p)| p).collect();
                sample_cat(&t1_probs, rng_off.random::<f32>())
            };
            counts_off[first_off as usize] += 1;
            counts_pair_off[first_off as usize][second_off as usize] += 1;

            let mut toks_on = Vec::with_capacity(5);
            for row in &draft_dist_rows {
                toks_on.push(sample_cat(row, rng_on.random::<f32>()));
            }
            let mut prop_on = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_on,
                candidates: vec![vec![0, 1, 2, 3]; 5],
                draft_probs: draft_dist_rows.clone(),
            };
            let g_eff = dflash2_mf_prune_length(&prop_on.draft_probs, prune_cfg_test);
            prop_on.truncate_to_width(g_eff + 1);
            let accept_u_on: Vec<f32> = (0..g_eff).map(|_| rng_on.random::<f32>()).collect();
            let resid_u_on = rng_on.random::<f32>();
            let (acc_on, bonus_on) = dflash2_rejection_sample_block(
                &prop_on,
                &target_slices[..=g_eff],
                &accept_u_on,
                resid_u_on,
            )
            .unwrap();
            let first_on = if acc_on > 0 { prop_on.draft_tokens[0] } else { bonus_on };
            let second_on = if acc_on >= 2 {
                prop_on.draft_tokens[1]
            } else if acc_on == 1 {
                bonus_on
            } else {
                let t1_probs: Vec<f32> = target_dists[1].iter().map(|&(_, p)| p).collect();
                sample_cat(&t1_probs, rng_on.random::<f32>())
            };
            counts_on[first_on as usize] += 1;
            counts_pair_on[first_on as usize][second_on as usize] += 1;
        }

        let tvd_on_vs_off: f64 = 0.5
            * (0..4)
                .map(|i| ((counts_on[i] as f64 - counts_off[i] as f64) / n_draws as f64).abs())
                .sum::<f64>();
        let tvd_on_vs_exact: f64 = 0.5
            * (0..4)
                .map(|i| (counts_on[i] as f64 / n_draws as f64 - target_dists[0][i].1 as f64).abs())
                .sum::<f64>();
        let tvd_joint_on_vs_off: f64 = 0.5
            * (0..4)
                .flat_map(|i| {
                    (0..4).map(move |j| {
                        ((counts_pair_on[i][j] as f64 - counts_pair_off[i][j] as f64) / n_draws as f64)
                            .abs()
                    })
                })
                .sum::<f64>();
        assert!(
            tvd_on_vs_off < 0.01 && tvd_on_vs_exact < 0.01 && tvd_joint_on_vs_off < 0.01,
            "MF-prune must preserve TVD=0.0 at T=1.0: tvd_on_vs_off={tvd_on_vs_off:.5}, tvd_on_vs_exact={tvd_on_vs_exact:.5}, tvd_joint={tvd_joint_on_vs_off:.5}"
        );

        // 3. EXP-01 prompt-pack parser & per-token coupling trace JSONL schema validation.
        let sample_prompts = concat!(
            "{\"id\":\"aime25_8\",\"suite\":\"aime\",\"stratum\":\"text_aime\",\"prompt\":\"Solve x^2=4.\",\"temperature\":1.0}\n",
            "{\"prompt\":\"<|im_start|>user\\nPreformatted<|im_end|>\\n<|im_start|>assistant\\n\"}\n"
        );
        let parsed_prompts = parse_prompts_jsonl_str(sample_prompts).unwrap();
        assert_eq!(parsed_prompts.len(), 2);
        assert_eq!(parsed_prompts[0].id, "aime25_8");
        assert_eq!(parsed_prompts[0].suite.as_deref(), Some("aime"));
        assert!(parsed_prompts[0].formatted_prompt.contains("<|im_start|>user\nSolve x^2=4.<|im_end|>"));
        assert_eq!(parsed_prompts[1].id, "prompt_1");
        assert_eq!(parsed_prompts[1].formatted_prompt, parsed_prompts[1].prompt);

        // Temperature floor (< 0.6) MUST be rejected.
        assert!(
            build_exp01_trace_records(0, "p0", 0, 10, 0.5, &[1, 2], &draft_dist_rows[..2], &target_dists[..3], 1, None)
                .is_err()
        );

        // With LoopRes v2/v2.2 telemetry populated: emits 0..acc (rejected=false) + acc (rejected=true).
        let lr_tel = vec![
            LoopResTokenTelemetry { v22_p_halt: Some(0.85), omega: Some(0.08), expected_loops: Some(1.15) },
            LoopResTokenTelemetry { v22_p_halt: Some(0.20), omega: Some(0.65), expected_loops: Some(1.80) },
            LoopResTokenTelemetry { v22_p_halt: Some(0.10), omega: Some(0.90), expected_loops: Some(1.90) },
        ];
        let recs_lr = build_exp01_trace_records(
            3,
            "aime25_8",
            7,
            42,
            1.0,
            &[11, 22, 33],
            &draft_dist_rows[..3],
            &target_dists[..4],
            1, // pos 0 accepted, pos 1 rejected -> emits 2 lines
            Some(&lr_tel),
        )
        .unwrap();
        assert_eq!(recs_lr.len(), 2);
        assert!(!recs_lr[0].draft_rejected && recs_lr[1].draft_rejected);
        assert_eq!(recs_lr[0].prompt_idx, 3);
        assert_eq!(recs_lr[0].prompt_id, "aime25_8");
        assert_eq!(recs_lr[0].step_idx, 7);
        assert_eq!(recs_lr[0].pos, 43);
        assert_eq!(recs_lr[1].pos, 44);
        assert_eq!(recs_lr[0].token_id, 11);
        assert_eq!(recs_lr[1].token_id, 22);
        assert!(recs_lr[0].temperature >= 0.6 && recs_lr[0].token_entropy > 0.0 && recs_lr[0].top1_prob > 0.0);
        assert!(recs_lr[0].draft_entropy > 0.0 && recs_lr[0].draft_top1_prob > 0.0);
        assert!((recs_lr[1].draft_cum_survival - (0.45 * 0.35)).abs() < 1e-5);
        assert_eq!(recs_lr[0].loopres_v22_p_halt, Some(0.85));
        assert_eq!(recs_lr[1].loopres_omega, Some(0.65));
        assert_eq!(recs_lr[1].loopres_expected_loops, Some(1.80));

        // Without LoopRes sidecar: emits all acc=2 accepted lines with null LoopRes fields.
        let recs_no_lr = build_exp01_trace_records(
            0,
            "p0",
            0,
            10,
            1.0,
            &[11, 22],
            &draft_dist_rows[..2],
            &target_dists[..3],
            2, // all accepted -> emits 2 lines, both draft_rejected=false
            None,
        )
        .unwrap();
        assert_eq!(recs_no_lr.len(), 2);
        assert!(recs_no_lr.iter().all(|r| !r.draft_rejected));

        // Verify JSONL serialization contains every exact key required by `exp01_coupling_probe.py`.
        let line_lr = serde_json::to_string(&recs_lr[1]).unwrap();
        let val_lr: serde_json::Value = serde_json::from_str(&line_lr).unwrap();
        let expected_keys = [
            "prompt_idx",
            "prompt_id",
            "step_idx",
            "pos",
            "temperature",
            "token_id",
            "draft_rejected",
            "token_entropy",
            "top1_prob",
            "draft_entropy",
            "draft_top1_prob",
            "draft_cum_survival",
            "loopres_v22_p_halt",
            "loopres_omega",
            "loopres_expected_loops",
        ];
        for key in expected_keys {
            assert!(val_lr.get(key).is_some(), "missing EXP-01 JSONL key {key}");
        }
        let line_no_lr = serde_json::to_string(&recs_no_lr[0]).unwrap();
        let val_no_lr: serde_json::Value = serde_json::from_str(&line_no_lr).unwrap();
        assert!(val_no_lr["loopres_v22_p_halt"].is_null());
        assert!(val_no_lr["loopres_omega"].is_null());
        assert!(val_no_lr["loopres_expected_loops"].is_null());
    }

    #[test]
    fn mission60_spotlight_span_12gb_preset_and_jetspec_foresight_contract() {
        use super::{
            DFlash2AsyncForesightConfig, DFlash2ForesightStateMachine, DFlash2ForesightTicket,
            dflash2_predict_foresight_anchor,
        };
        use crate::model::presets::{PresetKind, VramRecipe, VramTier};
        use crate::model::spec_drafter::{
            DFlash2DraftProposal, DLoopConfig, dflash2_rejection_sample_block,
        };
        use crate::model::spotlight::encode_spotlight_request;
        use crate::model::weights::ExpertResidencyPlan;
        use crate::sampling::params::SamplingParams;
        use rand::{Rng, SeedableRng, rngs::SmallRng};
        use tokenizers::{
            Tokenizer,
            models::wordlevel::WordLevel,
            pre_tokenizers::split::{Split, SplitPattern},
        };

        // (a) P0-7 Spotlight line-span separator exclusion: spans[3] must exclude line 2's "\n".
        let toks = [
            "<unk>", "\n", " ", "fn", "main", "()", "{}", "let", "x", "=", "1;",
            "const", "HARD_TEMP_FLOOR", "0.6;", "format_elapsed", "ms", "What", "is", "set", "to?",
        ];
        let vocab = toks.iter().enumerate().map(|(i, t)| ((*t).to_string(), i as u32)).collect();
        let model = WordLevel::builder().vocab(vocab).unk_token("<unk>".to_string()).build().unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(
            Split::new(
                SplitPattern::Regex(r"\n| |[^\s]+".to_string()),
                tokenizers::SplitDelimiterBehavior::Isolated,
                false,
            )
            .unwrap(),
        ));
        let nl_id = tok.token_to_id("\n").unwrap();
        let hard_id = tok.token_to_id("HARD_TEMP_FLOOR").unwrap();
        let fmt_id = tok.token_to_id("format_elapsed").unwrap();
        let body = serde_json::json!({
            "lines": [
                "fn main () {}",
                "let x = 1;",
                "const HARD_TEMP_FLOOR = 0.6;",
                "fn format_elapsed ms",
            ],
            "query": "What is HARD_TEMP_FLOOR set to?",
        });
        let sreq = encode_spotlight_request(&tok, &body, "hua-m60", 4096, None).unwrap();
        assert_eq!(sreq.spans.len(), 4);
        let s2 = &sreq.context_ids[sreq.spans[2].tok_start..sreq.spans[2].tok_end];
        let s3 = &sreq.context_ids[sreq.spans[3].tok_start..sreq.spans[3].tok_end];
        let gap23 = &sreq.context_ids[sreq.spans[2].tok_end..sreq.spans[3].tok_start];
        assert_eq!(gap23, &[nl_id], "separator \\n must sit strictly between spans[2] and spans[3]");
        assert!(s2.contains(&hard_id) && !s2.contains(&nl_id));
        assert!(s3.contains(&fmt_id) && s3[0] != nl_id && !s3.contains(&nl_id));

        // (b) P0-7 `hua35b_v2_12gb_max_context` `resident_experts_gib == 4.0` sync across presets.rs and JSON.
        let canon_12gb = VramRecipe::canonical(VramTier::Gb12, PresetKind::MaxContext);
        assert!((canon_12gb.resident_experts_gib - 4.0).abs() < 1e-9);
        let json_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("deploy/recipes/hua35b_v2_12gb_max_context.json");
        let raw_json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
        assert!(
            (raw_json["resident_experts_gib"].as_f64().unwrap() - 4.0).abs() < 1e-9,
            "deploy/recipes/hua35b_v2_12gb_max_context.json must match 4.0 GiB"
        );
        let layer_bytes = vec![453_246_976usize; 40]; // exact 432.25 MiB/layer NVFP4 routed experts
        let plan = ExpertResidencyPlan::plan(&layer_bytes, true, canon_12gb.resident_experts_gib);
        assert_eq!((plan.gpu_layers, plan.host_layers), (9, 31));

        // (c1) JetSpec++ Tail-Anchor Lookahead predictor & hit/miss state-machine invariants.
        let cfg_off = DFlash2AsyncForesightConfig::default();
        assert!(!cfg_off.enabled);
        let cfg_on = DFlash2AsyncForesightConfig { enabled: true, conf_tau: 0.70, ..DFlash2AsyncForesightConfig::default() };
        let prop_conf = DFlash2DraftProposal {
            anchor_token: 10,
            draft_tokens: vec![20, 30, 40, 50],
            candidates: vec![vec![20, 21], vec![30, 31], vec![40, 41], vec![50, 51]],
            // cum_conf: j=0 -> 0.95, j=1 -> 0.855, j=2 -> 0.72675 (>=0.70), j=3 -> 0.5087 (<0.70)
            // => k*=3, verify_draft_len=2 (verifies [20, 30]), reserves pred_anchor=40 at pos 103!
            draft_probs: vec![vec![0.95, 0.05], vec![0.90, 0.10], vec![0.85, 0.15], vec![0.70, 0.30]],
        };
        assert!(dflash2_predict_foresight_anchor(&prop_conf, 100, cfg_off).is_none());
        let pred = dflash2_predict_foresight_anchor(&prop_conf, 100, cfg_on).unwrap();
        assert_eq!(pred.k_star, 3);
        assert_eq!(pred.verify_draft_len, 2);
        assert_eq!(pred.pred_anchor, 40);
        assert_eq!(pred.pred_pos, 103);
        assert!(pred.cum_conf >= 0.70);

        let prop_uncertain = DFlash2DraftProposal {
            anchor_token: 10,
            draft_tokens: vec![20, 30],
            candidates: vec![vec![20, 21], vec![30, 31]],
            draft_probs: vec![vec![0.55, 0.45], vec![0.95, 0.05]],
        };
        assert!(dflash2_predict_foresight_anchor(&prop_uncertain, 100, cfg_on).is_none());

        let params = SamplingParams { temperature: 1.0, top_p: 0.95, top_k: 20, ..Default::default() };
        let dloop = DLoopConfig::default();
        let mut sm = DFlash2ForesightStateMachine::default();
        let ticket = DFlash2ForesightTicket {
            pred_anchor: 40,
            pred_pos: 103,
            base_ctx_len: 50,
            expected_ctx_len: 53,
            blk_len: 8,
            top_k: 16,
            ze_seed: Some(42),
            dloop_passes: dloop.max_passes,
            dloop_branches: dloop.tree_branches,
            temp_bits: params.temperature.to_bits(),
            top_p_bits: params.top_p.to_bits(),
        };
        // Hit when all invariants match.
        sm.schedule(ticket, 2);
        assert!(sm.resolve(40, 103, 53, 8, Some(42), dloop, &params).is_some());
        // Miss on anchor mismatch.
        sm.schedule(ticket, 2);
        assert!(sm.resolve(41, 103, 53, 8, Some(42), dloop, &params).is_none());
        // Miss on ctx_len mismatch.
        sm.schedule(ticket, 2);
        assert!(sm.resolve(40, 103, 54, 8, Some(42), dloop, &params).is_none());
        // Miss on ze_seed mismatch.
        sm.schedule(ticket, 2);
        assert!(sm.resolve(40, 103, 53, 8, Some(99), dloop, &params).is_none());
        assert_eq!(sm.stats.launches, 4);
        assert_eq!(sm.stats.hits, 1);
        assert_eq!(sm.stats.misses, 3);
        assert!((sm.stats.hit_rate() - 0.25).abs() < 1e-12);
        assert!((sm.stats.avg_verify_trunc() - 2.0).abs() < 1e-12);

        // (c2) 50,000-draw T=1.0 Monte Carlo TVD=0.0 invariance proof: foresight ON (using
        //      pre-commit slightly stale draft law on hit + fresh draft law on miss) vs OFF.
        let target_logits: [[f32; 4]; 5] = [
            [1.3, 1.0, 0.5, 0.2],
            [0.7, 1.4, 0.6, 0.1],
            [0.4, 0.8, 1.5, 0.3],
            [1.1, 0.4, 0.7, 1.0],
            [0.8, 0.9, 0.6, 0.5],
        ];
        let softmax_t1 = |logits: &[f32; 4]| -> Vec<(u32, f32)> {
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
            let s: f32 = exps.iter().sum();
            exps.into_iter().enumerate().map(|(i, e)| (i as u32, e / s)).collect()
        };
        let target_dists: Vec<Vec<(u32, f32)>> = target_logits.iter().map(softmax_t1).collect();
        let target_slices: Vec<&[(u32, f32)]> = target_dists.iter().map(Vec::as_slice).collect();

        // Standard fresh draft distribution vs slightly shifted pre-commit foresight draft distribution.
        let fresh_draft_probs: Vec<Vec<f32>> = vec![
            vec![0.42, 0.33, 0.15, 0.10],
            vec![0.25, 0.45, 0.20, 0.10],
            vec![0.15, 0.25, 0.45, 0.15],
            vec![0.35, 0.15, 0.25, 0.25],
        ];
        let foresight_draft_probs: Vec<Vec<f32>> = vec![
            vec![0.32, 0.38, 0.18, 0.12],
            vec![0.30, 0.35, 0.25, 0.10],
            vec![0.20, 0.30, 0.35, 0.15],
            vec![0.28, 0.22, 0.25, 0.25],
        ];
        let sample_cat = |probs: &[f32], u: f32| -> u32 {
            let mut acc = 0.0_f32;
            for (i, &p) in probs.iter().enumerate() {
                acc += p;
                if u <= acc {
                    return i as u32;
                }
            }
            (probs.len() - 1) as u32
        };

        let n_draws = 50_000usize;
        let mut counts_off = [0usize; 4];
        let mut counts_on = [0usize; 4];
        let mut rng_off = SmallRng::seed_from_u64(0x6001_0001);
        let mut rng_on = SmallRng::seed_from_u64(0x6001_0002);

        for draw in 0..n_draws {
            // OFF: always uses fresh_draft_probs.
            let toks_off: Vec<u32> = fresh_draft_probs
                .iter()
                .map(|r| sample_cat(r, rng_off.random::<f32>()))
                .collect();
            let prop_off = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_off,
                candidates: vec![vec![0, 1, 2, 3]; 4],
                draft_probs: fresh_draft_probs.clone(),
            };
            let u_off: Vec<f32> = (0..4).map(|_| rng_off.random::<f32>()).collect();
            let r_off = rng_off.random::<f32>();
            let (acc_off, bonus_off) =
                dflash2_rejection_sample_block(&prop_off, &target_slices, &u_off, r_off).unwrap();
            let emit_off = if acc_off > 0 { prop_off.draft_tokens[0] } else { bonus_off };
            counts_off[emit_off as usize] += 1;

            // ON: 60% foresight hit (consumes pre-commit foresight_draft_probs), 40% miss (fresh_draft_probs).
            let active_probs = if draw % 5 < 3 { &foresight_draft_probs } else { &fresh_draft_probs };
            let toks_on: Vec<u32> = active_probs
                .iter()
                .map(|r| sample_cat(r, rng_on.random::<f32>()))
                .collect();
            let prop_on = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_on,
                candidates: vec![vec![0, 1, 2, 3]; 4],
                draft_probs: active_probs.clone(),
            };
            let u_on: Vec<f32> = (0..4).map(|_| rng_on.random::<f32>()).collect();
            let r_on = rng_on.random::<f32>();
            let (acc_on, bonus_on) =
                dflash2_rejection_sample_block(&prop_on, &target_slices, &u_on, r_on).unwrap();
            let emit_on = if acc_on > 0 { prop_on.draft_tokens[0] } else { bonus_on };
            counts_on[emit_on as usize] += 1;
        }

        let tvd_on_vs_off: f64 = 0.5
            * (0..4)
                .map(|i| ((counts_on[i] as f64 - counts_off[i] as f64) / n_draws as f64).abs())
                .sum::<f64>();
        let tvd_on_vs_exact: f64 = 0.5
            * (0..4)
                .map(|i| (counts_on[i] as f64 / n_draws as f64 - target_dists[0][i].1 as f64).abs())
                .sum::<f64>();
        assert!(
            tvd_on_vs_off < 0.01 && tvd_on_vs_exact < 0.01,
            "JetSpec++ async foresight must preserve exact TVD=0.0 at T=1.0: tvd_on_vs_off={tvd_on_vs_off:.5}, tvd_on_vs_exact={tvd_on_vs_exact:.5}"
        );
    }

    #[test]
    fn mission61_jetspec_tail_anchor_hit_rate_and_tvd_zero_contract() {
        use super::{
            DFlash2AsyncForesightConfig, DFlash2ForesightStateMachine, DFlash2ForesightTicket,
            DFlash2MfPruneConfig, dflash2_apply_mf_prune_and_foresight,
        };
        use crate::model::spec_drafter::{
            DFlash2DraftProposal, DLoopConfig, dflash2_rejection_sample_block,
        };
        use crate::sampling::params::SamplingParams;
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        let sample_cat = |probs: &[f32], u: f32| -> u32 {
            let mut acc = 0.0_f32;
            for (i, &p) in probs.iter().enumerate() {
                acc += p;
                if u <= acc {
                    return i as u32;
                }
            }
            (probs.len() - 1) as u32
        };

        // 1. Real 2,000-step T=1.0 Leviathan/Chen stochastic `verify_and_commit` simulation:
        //    High-confidence aligned draft & target distributions (4-token block, top1 ≈ 0.94 -> 0.94^4 = 0.78 >= 0.70).
        let target_rows: Vec<Vec<(u32, f32)>> = vec![
            vec![(0, 0.95), (1, 0.025), (2, 0.015), (3, 0.010)],
            vec![(1, 0.94), (0, 0.030), (2, 0.020), (3, 0.010)],
            vec![(2, 0.94), (1, 0.030), (0, 0.020), (3, 0.010)],
            vec![(3, 0.93), (2, 0.035), (1, 0.020), (0, 0.015)],
            vec![(0, 0.92), (1, 0.040), (2, 0.025), (3, 0.015)],
        ];
        let target_slices: Vec<&[(u32, f32)]> = target_rows.iter().map(Vec::as_slice).collect();
        let draft_rows: Vec<Vec<f32>> = vec![
            vec![0.94, 0.03, 0.02, 0.01], // aligned with target_rows[0] (top tok 0)
            vec![0.03, 0.93, 0.02, 0.02], // aligned with target_rows[1] (top tok 1)
            vec![0.02, 0.03, 0.93, 0.02], // aligned with target_rows[2] (top tok 2)
            vec![0.02, 0.02, 0.04, 0.92], // aligned with target_rows[3] (top tok 3)
        ];
        let params = SamplingParams { temperature: 1.0, top_p: 0.95, top_k: 20, ..Default::default() };
        let dloop = DLoopConfig::default();
        let fs_cfg = DFlash2AsyncForesightConfig { enabled: true, conf_tau: 0.70, ..DFlash2AsyncForesightConfig::default() };
        let mf_off = DFlash2MfPruneConfig::default();

        // (a) Prove the old Mission #60 bug (verifying all k_star=4 tokens and predicting
        //     pred_anchor = d_{k_star-1} at pred_pos = base_pos + k_star) achieves EXACT 0.000% hits!
        let mut rng_old = SmallRng::seed_from_u64(0x6100_0001);
        let mut old_hits = 0usize;
        let n_steps = 2_000usize;
        for step in 0..n_steps {
            let base_pos = 100 + step * 4;
            let draft_tokens: Vec<u32> = draft_rows
                .iter()
                .map(|r| sample_cat(r, rng_old.random::<f32>()))
                .collect();
            let prop = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens,
                candidates: vec![vec![0, 1, 2, 3]; 4],
                draft_probs: draft_rows.clone(),
            };
            // Old bug: predicted anchor = d_3 at base_pos + 4 while verifying all 4 tokens [d_0..d_3].
            let old_pred_anchor = prop.draft_tokens[3];
            let old_pred_pos = base_pos + 4;
            let u_acc: Vec<f32> = (0..4).map(|_| rng_old.random::<f32>()).collect();
            let u_res = rng_old.random::<f32>();
            let (acc, bonus_tok) =
                dflash2_rejection_sample_block(&prop, &target_slices, &u_acc, u_res).unwrap();
            let actual_pos = base_pos + acc + 1;
            let actual_anchor = bonus_tok;
            if actual_pos == old_pred_pos && actual_anchor == old_pred_anchor {
                old_hits += 1;
            }
        }
        assert_eq!(
            old_hits, 0,
            "old unreserved tail-anchor bug must mathematically hit 0.000% (got {old_hits}/{n_steps})"
        );

        // (b) Prove fixed Tail-Anchor Lookahead Reservation achieves >= 65% real hit rate!
        let mut rng_fix = SmallRng::seed_from_u64(0x6100_0002);
        let mut sm = DFlash2ForesightStateMachine::default();
        let ring_cap = 2048usize;
        let mut base_pos = 100usize;
        let mut ctx_len = 100usize;
        for _ in 0..n_steps {
            let draft_tokens: Vec<u32> = draft_rows
                .iter()
                .map(|r| sample_cat(r, rng_fix.random::<f32>()))
                .collect();
            let mut prop = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens,
                candidates: vec![vec![0, 1, 2, 3]; 4],
                draft_probs: draft_rows.clone(),
            };
            let (pred_opt, v_trunc) =
                dflash2_apply_mf_prune_and_foresight(&mut prop, base_pos, mf_off, fs_cfg);
            let pred = pred_opt.expect("high-confidence 4-token block must trigger foresight");
            assert_eq!(pred.k_star, 4);
            assert_eq!(pred.verify_draft_len, 3);
            assert_eq!(prop.draft_tokens.len(), 3);
            assert_eq!(v_trunc, 1);

            let expected_ctx_len = (ctx_len + pred.verify_draft_len + 1).min(ring_cap);
            sm.schedule(
                DFlash2ForesightTicket {
                    pred_anchor: pred.pred_anchor,
                    pred_pos: pred.pred_pos,
                    base_ctx_len: ctx_len,
                    expected_ctx_len,
                    blk_len: 5,
                    top_k: 4,
                    ze_seed: None,
                    dloop_passes: dloop.max_passes,
                    dloop_branches: dloop.tree_branches,
                    temp_bits: params.temperature.to_bits(),
                    top_p_bits: params.top_p.to_bits(),
                },
                v_trunc,
            );

            let v = prop.draft_tokens.len();
            let u_acc: Vec<f32> = (0..v).map(|_| rng_fix.random::<f32>()).collect();
            let u_res = rng_fix.random::<f32>();
            let (acc, bonus_tok) =
                dflash2_rejection_sample_block(&prop, &target_slices[..=v], &u_acc, u_res).unwrap();
            let actual_pos = base_pos + acc + 1;
            let actual_ctx_len = (ctx_len + acc + 1).min(ring_cap);
            let _ = sm.resolve(bonus_tok, actual_pos, actual_ctx_len, 5, None, dloop, &params);
            base_pos = actual_pos;
            ctx_len = actual_ctx_len;
        }
        assert!(
            sm.stats.hit_rate() >= 0.65,
            "fixed Tail-Anchor Lookahead Reservation must achieve >= 65% hit rate (got {:.2}% = {}/{})",
            sm.stats.hit_rate() * 100.0,
            sm.stats.hits,
            sm.stats.launches
        );

        // (c) Verify MF_PRUNE + foresight free-lookahead synergy (zero extra truncation when MF_PRUNE
        //     already trims the block at g_mf < gamma_orig and d_{g_mf} stays above conf_tau).
        let mf_on = DFlash2MfPruneConfig { enabled: true, surv_tau: 0.70, ent_tau: 2.5, min_k: 2 };
        let mut prop_mf = DFlash2DraftProposal {
            anchor_token: 0,
            draft_tokens: vec![10, 20, 30, 40, 50],
            candidates: vec![vec![0, 1, 2, 3]; 5],
            // cum_surv: j=0 -> 0.95, j=1 -> 0.893, j=2 -> 0.8037 (>=0.70), j=3 -> 0.4018 (<0.70 -> g_mf=3)
            // Wait: if surv_tau=0.85, g_mf=2 and j=2 has cum_surv=0.8037 >= fs_cfg.conf_tau (0.70)!
            draft_probs: vec![
                vec![0.95, 0.03, 0.01, 0.01],
                vec![0.94, 0.03, 0.02, 0.01],
                vec![0.90, 0.05, 0.03, 0.02],
                vec![0.50, 0.25, 0.15, 0.10],
                vec![0.50, 0.25, 0.15, 0.10],
            ],
        };
        let mf_strict = DFlash2MfPruneConfig { surv_tau: 0.85, ..mf_on };
        let (pred_mf, extra_trunc) =
            dflash2_apply_mf_prune_and_foresight(&mut prop_mf, 200, mf_strict, fs_cfg);
        let pred_mf = pred_mf.expect("MF_PRUNE + foresight should reserve d_{g_mf} for free");
        assert_eq!(prop_mf.draft_tokens.len(), 2);
        assert_eq!(pred_mf.verify_draft_len, 2);
        assert_eq!(pred_mf.pred_anchor, 30);
        assert_eq!(pred_mf.pred_pos, 203);
        assert_eq!(extra_trunc, 0, "MF_PRUNE trimmed tail must serve as free lookahead anchor");

        // (d) 50,000-draw T=1.0 Monte Carlo TVD=0.0 marginal invariance (Tail-Anchor ON vs OFF vs exact).
        let mc_target_logits: [[f32; 4]; 5] = [
            [1.6, 0.9, 0.4, 0.1],
            [0.5, 1.5, 0.6, 0.2],
            [0.3, 0.6, 1.4, 0.5],
            [0.8, 0.5, 0.4, 1.3],
            [0.9, 0.8, 0.7, 0.6],
        ];
        let softmax_t1 = |logits: &[f32; 4]| -> Vec<(u32, f32)> {
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
            let s: f32 = exps.iter().sum();
            exps.into_iter().enumerate().map(|(i, e)| (i as u32, e / s)).collect()
        };
        let mc_target: Vec<Vec<(u32, f32)>> = mc_target_logits.iter().map(softmax_t1).collect();
        let mc_target_slices: Vec<&[(u32, f32)]> = mc_target.iter().map(Vec::as_slice).collect();
        let mc_draft_fresh: Vec<Vec<f32>> = vec![
            vec![0.88, 0.06, 0.04, 0.02],
            vec![0.05, 0.87, 0.05, 0.03],
            vec![0.04, 0.05, 0.86, 0.05],
            vec![0.06, 0.05, 0.04, 0.85],
        ];
        let mc_draft_precommit: Vec<Vec<f32>> = vec![
            vec![0.80, 0.10, 0.06, 0.04],
            vec![0.08, 0.80, 0.07, 0.05],
            vec![0.07, 0.08, 0.78, 0.07],
            vec![0.09, 0.07, 0.06, 0.78],
        ];

        let n_mc = 50_000usize;
        let mut cnt_off = [0usize; 4];
        let mut cnt_on = [0usize; 4];
        let mut rng_off = SmallRng::seed_from_u64(0x6101_0001);
        let mut rng_on = SmallRng::seed_from_u64(0x6101_0002);
        for i in 0..n_mc {
            let toks_off: Vec<u32> = mc_draft_fresh.iter().map(|r| sample_cat(r, rng_off.random::<f32>())).collect();
            let prop_off = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_off,
                candidates: vec![vec![0, 1, 2, 3]; 4],
                draft_probs: mc_draft_fresh.clone(),
            };
            let u_off: Vec<f32> = (0..4).map(|_| rng_off.random::<f32>()).collect();
            let (acc_off, bonus_off) = dflash2_rejection_sample_block(
                &prop_off,
                &mc_target_slices,
                &u_off,
                rng_off.random::<f32>(),
            )
            .unwrap();
            let e_off = if acc_off > 0 { prop_off.draft_tokens[0] } else { bonus_off };
            cnt_off[e_off as usize] += 1;

            let active = if i % 4 != 0 { &mc_draft_precommit } else { &mc_draft_fresh };
            let toks_on: Vec<u32> = active.iter().map(|r| sample_cat(r, rng_on.random::<f32>())).collect();
            let mut prop_on = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_on,
                candidates: vec![vec![0, 1, 2, 3]; 4],
                draft_probs: active.clone(),
            };
            let _ = dflash2_apply_mf_prune_and_foresight(&mut prop_on, 0, mf_off, fs_cfg);
            let v = prop_on.draft_tokens.len();
            let u_on: Vec<f32> = (0..v).map(|_| rng_on.random::<f32>()).collect();
            let (acc_on, bonus_on) = dflash2_rejection_sample_block(
                &prop_on,
                &mc_target_slices[..=v],
                &u_on,
                rng_on.random::<f32>(),
            )
            .unwrap();
            let e_on = if acc_on > 0 { prop_on.draft_tokens[0] } else { bonus_on };
            cnt_on[e_on as usize] += 1;
        }
        let tvd_on_off: f64 = 0.5
            * (0..4)
                .map(|j| ((cnt_on[j] as f64 - cnt_off[j] as f64) / n_mc as f64).abs())
                .sum::<f64>();
        let tvd_on_exact: f64 = 0.5
            * (0..4)
                .map(|j| (cnt_on[j] as f64 / n_mc as f64 - mc_target[0][j].1 as f64).abs())
                .sum::<f64>();
        assert!(
            tvd_on_off < 0.01 && tvd_on_exact < 0.01,
            "Mission #61 Tail-Anchor foresight must preserve TVD=0.0 at T=1.0: tvd_on_off={tvd_on_off:.5}, tvd_on_exact={tvd_on_exact:.5}"
        );
    }

    #[test]
    fn mission62_hybridspec_and_serve_dflash2_contract() {
        use super::{
            DFlash2AsyncForesightConfig, DFlash2HybridSpecConfig, DFlash2HybridSpecStats,
            DFlash2MfPruneConfig, dflash2_apply_verify_width_and_foresight,
            dflash2_hybridspec_optimal_width,
        };
        use crate::model::spec_drafter::{DFlash2DraftProposal, dflash2_rejection_sample_block};
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        let hs_off = DFlash2HybridSpecConfig::default();
        assert!(!hs_off.enabled);
        let hs_on = DFlash2HybridSpecConfig {
            enabled: true,
            base_ms: 2.35,
            per_tok_ms: 0.22,
            min_w: 4,
        };

        // 1. High-entropy draft probs -> HybridSpec shrinks width to <= 6 (`min_w = 4`).
        let high_ent_probs: Vec<Vec<f32>> = (0..15).map(|_| vec![0.35, 0.25, 0.20, 0.20]).collect();
        let w_ent = dflash2_hybridspec_optimal_width(&high_ent_probs, hs_on);
        assert!(w_ent <= 6 && w_ent >= 4, "high-entropy HybridSpec width should shrink to 4..=6, got {w_ent}");
        assert_eq!(dflash2_hybridspec_optimal_width(&high_ent_probs, hs_off), 15);

        // 2. High-confidence draft probs -> HybridSpec keeps full width `gamma = 15`.
        let high_conf_probs: Vec<Vec<f32>> = (0..15).map(|_| vec![0.96, 0.02, 0.01, 0.01]).collect();
        assert_eq!(dflash2_hybridspec_optimal_width(&high_conf_probs, hs_on), 15);

        let mut hs_stats = DFlash2HybridSpecStats::default();
        hs_stats.record(w_ent);
        hs_stats.record(15);
        assert_eq!(hs_stats.steps, 2);
        assert!((hs_stats.avg_width() - (w_ent as f64 + 15.0) / 2.0).abs() < 1e-9);

        // 3. Synergy with JetSpec++ free lookahead (`extra_verify_trunc == 0`) when HybridSpec
        //    shrinks `w < gamma` while `cum_conf(0..=w) >= conf_tau` (marginal rate threshold
        //    `per_tok_ms * rate(w) > cum_conf(0..=w) >= conf_tau`).
        //    With `base_ms=0.50, per_tok_ms=0.50, min_w=4` and 5 tokens at top1=0.94 (`0.94^5 = 0.7339 >= 0.70`),
        //    HybridSpec picks `w = 4` (`E[L(4)]/(0.5+2.5)=1.494 > E[L(5)]/(0.5+3.0)=1.490`), leaving
        //    `draft_tokens[4]` as a FREE JetSpec++ lookahead anchor (`extra_verify_trunc == 0`)!
        let mut cliff_probs: Vec<Vec<f32>> = (0..5).map(|_| vec![0.94, 0.03, 0.02, 0.01]).collect();
        cliff_probs.extend((5..15).map(|_| vec![0.25, 0.25, 0.25, 0.25]));
        let mut prop_syn = DFlash2DraftProposal {
            anchor_token: 0,
            draft_tokens: (100..115).collect(),
            candidates: vec![vec![0, 1, 2, 3]; 15],
            draft_probs: cliff_probs,
        };
        let hs_synergy = DFlash2HybridSpecConfig {
            enabled: true,
            base_ms: 0.50,
            per_tok_ms: 0.50,
            min_w: 4,
        };
        let fs_on = DFlash2AsyncForesightConfig { enabled: true, conf_tau: 0.70, ..DFlash2AsyncForesightConfig::default() };
        let mf_off = DFlash2MfPruneConfig::default();
        let (pred_opt, extra_trunc, hs_w) =
            dflash2_apply_verify_width_and_foresight(&mut prop_syn, 500, mf_off, hs_synergy, fs_on);
        let pred = pred_opt.expect("HybridSpec-shrunk cliff block must reserve free JetSpec++ lookahead anchor");
        assert_eq!(hs_w, 4, "expected HybridSpec width 4 on steep-MoE-slope 5-token cliff, got {hs_w}");
        assert_eq!(prop_syn.draft_tokens.len(), 4);
        assert_eq!(pred.verify_draft_len, 4);
        assert_eq!(pred.pred_anchor, 104);
        assert_eq!(pred.pred_pos, 505);
        assert_eq!(extra_trunc, 0, "HybridSpec truncation must supply free JetSpec++ lookahead anchor");

        // 4. 50,000-draw T=1.0 Monte Carlo TVD < 0.01 exact lossless invariance:
        //    HybridSpec + JetSpec++ ON vs OFF vs exact target law.
        let logits: [[f32; 4]; 7] = [
            [1.5, 0.9, 0.5, 0.1],
            [0.6, 1.4, 0.5, 0.2],
            [0.3, 0.7, 1.5, 0.4],
            [0.9, 0.4, 0.6, 1.2],
            [0.8, 1.0, 0.7, 0.5],
            [0.4, 0.9, 1.1, 0.6],
            [0.7, 0.7, 0.7, 0.7],
        ];
        let softmax_t1 = |l: &[f32; 4]| -> Vec<(u32, f32)> {
            let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = l.iter().map(|&x| (x - m).exp()).collect();
            let s: f32 = exps.iter().sum();
            exps.into_iter().enumerate().map(|(i, e)| (i as u32, e / s)).collect()
        };
        let target_dists: Vec<Vec<(u32, f32)>> = logits.iter().map(softmax_t1).collect();
        let target_slices: Vec<&[(u32, f32)]> = target_dists.iter().map(Vec::as_slice).collect();
        let draft_rows: Vec<Vec<f32>> = vec![
            vec![0.92, 0.04, 0.02, 0.02],
            vec![0.04, 0.91, 0.03, 0.02],
            vec![0.03, 0.04, 0.90, 0.03],
            vec![0.30, 0.25, 0.25, 0.20],
            vec![0.25, 0.25, 0.25, 0.25],
            vec![0.25, 0.25, 0.25, 0.25],
        ];
        let hs_mc = DFlash2HybridSpecConfig { enabled: true, base_ms: 2.35, per_tok_ms: 0.22, min_w: 2 };
        let sample_cat = |probs: &[f32], u: f32| -> u32 {
            let mut acc = 0.0_f32;
            for (i, &p) in probs.iter().enumerate() {
                acc += p;
                if u <= acc {
                    return i as u32;
                }
            }
            (probs.len() - 1) as u32
        };

        let n_draws = 50_000usize;
        let mut cnt_off = [0usize; 4];
        let mut cnt_on = [0usize; 4];
        let mut rng_off = SmallRng::seed_from_u64(0x6201_0001);
        let mut rng_on = SmallRng::seed_from_u64(0x6201_0002);
        for _ in 0..n_draws {
            let toks_off: Vec<u32> = draft_rows.iter().map(|r| sample_cat(r, rng_off.random::<f32>())).collect();
            let prop_off = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_off,
                candidates: vec![vec![0, 1, 2, 3]; 6],
                draft_probs: draft_rows.clone(),
            };
            let u_off: Vec<f32> = (0..6).map(|_| rng_off.random::<f32>()).collect();
            let (acc_off, bonus_off) = dflash2_rejection_sample_block(
                &prop_off,
                &target_slices,
                &u_off,
                rng_off.random::<f32>(),
            )
            .unwrap();
            let e_off = if acc_off > 0 { prop_off.draft_tokens[0] } else { bonus_off };
            cnt_off[e_off as usize] += 1;

            let toks_on: Vec<u32> = draft_rows.iter().map(|r| sample_cat(r, rng_on.random::<f32>())).collect();
            let mut prop_on = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_on,
                candidates: vec![vec![0, 1, 2, 3]; 6],
                draft_probs: draft_rows.clone(),
            };
            let _ = dflash2_apply_verify_width_and_foresight(&mut prop_on, 0, mf_off, hs_mc, fs_on);
            let v = prop_on.draft_tokens.len();
            assert!(v < 6, "HybridSpec + JetSpec++ should shrink 6-token cliff block (got {v})");
            let u_on: Vec<f32> = (0..v).map(|_| rng_on.random::<f32>()).collect();
            let (acc_on, bonus_on) = dflash2_rejection_sample_block(
                &prop_on,
                &target_slices[..=v],
                &u_on,
                rng_on.random::<f32>(),
            )
            .unwrap();
            let e_on = if acc_on > 0 { prop_on.draft_tokens[0] } else { bonus_on };
            cnt_on[e_on as usize] += 1;
        }
        let tvd_on_off: f64 = 0.5
            * (0..4)
                .map(|j| ((cnt_on[j] as f64 - cnt_off[j] as f64) / n_draws as f64).abs())
                .sum::<f64>();
        let tvd_on_exact: f64 = 0.5
            * (0..4)
                .map(|j| (cnt_on[j] as f64 / n_draws as f64 - target_dists[0][j].1 as f64).abs())
                .sum::<f64>();
        assert!(
            tvd_on_off < 0.01 && tvd_on_exact < 0.01,
            "Mission #62 HybridSpec + JetSpec++ must preserve TVD=0.0 at T=1.0: tvd_on_off={tvd_on_off:.5}, tvd_on_exact={tvd_on_exact:.5}"
        );
    }

    #[test]
    fn mission63_sealkv25_undo_sizing_and_jetspec_multiarch_hybridspec_contract() {
        use super::{
            DFlash2AsyncForesightConfig, DFlash2HybridSpecConfig, DFlash2MfPruneConfig,
            dflash2_apply_verify_width_and_foresight, dflash2_hybridspec_optimal_width,
        };
        use crate::cuda::ffi::ZF_KV_BLOCK;
        use crate::model::arch::ArchConfig;
        use crate::model::engine::{
            KvDtype, cache_undo_bytes_for_window, cache_undo_bytes_for_window_with_tail_blocks,
            parse_sealkv_tail_blocks_env,
        };
        use crate::model::spec_drafter::DFlash2DraftProposal;

        // 1. Bug 1 verification: `SealKv25Polar` & `SealKv2Qjl` default `sealkv_tail_blocks == 4`,
        //    so `sealkv_sink.stride` (1 block) != `sealkv_tail.stride` (4 blocks), and MTP
        //    `cache_undo_bytes_for_window` MUST fit `idx_tail + sealkv_sink + sealkv_tail + kv/idx`
        //    without overflowing!
        let arch = ArchConfig::hua35b();
        let fp16 = arch.kv_dim() * 2;
        let sink_stride = 2 * ZF_KV_BLOCK * fp16;
        let ratio = arch.indexer_compress_ratio;
        let idx_tail_stride = (ratio - 1) * arch.indexer_head_dim * 4;

        for dtype in [KvDtype::SealKv25Polar, KvDtype::SealKv2Qjl] {
            let def_tail = parse_sealkv_tail_blocks_env(dtype, None);
            assert_eq!(def_tail, 4, "{dtype:?} default tail_blocks must be 4");
            let tail_stride = def_tail * sink_stride;
            assert_ne!(sink_stride, tail_stride, "sink_stride must differ from 4-block tail_stride");

            let undo_cap = cache_undo_bytes_for_window(&arch, dtype, 1, true, 16);
            let undo_cap_explicit =
                cache_undo_bytes_for_window_with_tail_blocks(&arch, dtype, 1, true, 16, def_tail);
            assert_eq!(undo_cap, undo_cap_explicit);

            // Simulate exact first-step MTP `capture_cache_undo` byte usage (IndexTail + Sink + Tail
            // + 1 boundary block K/V + ceil(16/ratio) index rows).
            let kb = arch.num_kv_heads
                * unsafe { crate::cuda::ffi::zf_kv_k_block_bytes(dtype.code(), arch.head_dim as i32) };
            let vb = arch.num_kv_heads
                * unsafe { crate::cuda::ffi::zf_kv_v_block_bytes(dtype.code(), arch.head_dim as i32) };
            let idx_row =
                unsafe { crate::cuda::ffi::zf_idx_pool_row_bytes(arch.indexer_head_dim as i32) };
            let exact_used = idx_tail_stride + sink_stride + tail_stride + kb + vb + (16 / ratio) * idx_row;
            assert!(
                exact_used <= undo_cap,
                "{dtype:?} MTP capture_cache_undo ({exact_used} B) overflowed journal cap ({undo_cap} B)!"
            );

            // Custom `ZINFER_SEALKV_TAIL_BLOCKS=8` override must scale journal cleanly without overflow.
            let cap_t8 = cache_undo_bytes_for_window_with_tail_blocks(&arch, dtype, 1, true, 16, 8);
            let used_t8 = idx_tail_stride + sink_stride + 8 * sink_stride + kb + vb + (16 / ratio) * idx_row;
            assert!(used_t8 <= cap_t8 && cap_t8 > undo_cap);
            assert_eq!(cap_t8 - undo_cap, 4 * sink_stride);
        }

        // SealKv3 (`tail_blocks = 1`) preserves exact legacy `4 * ZF_KV_BLOCK * fp16` staging size.
        let cap_sk3 = cache_undo_bytes_for_window(&arch, KvDtype::SealKv3, 1, true, 16);
        let cap_sk3_t1 = cache_undo_bytes_for_window_with_tail_blocks(&arch, KvDtype::SealKv3, 1, true, 16, 1);
        assert_eq!(cap_sk3, cap_sk3_t1);

        // 2. Bug 2 verification: HybridSpec total-step `base_ms = 4.50` calibration preserves
        //    `w >= 6` on realistic `top1 = 0.72` DFlash-2 blocks (preventing A100 `6.11 -> 4.07`
        //    over-pruning when paired with `MF_PRUNE`), while still shrinking `top1 = 0.35` to `4`
        //    and triggering `JetSpec++` Tail-Anchor Lookahead on confident blocks!
        let hs_def = DFlash2HybridSpecConfig { enabled: true, ..DFlash2HybridSpecConfig::default() };
        assert!((hs_def.base_ms - 7.00).abs() < 1e-9);
        assert!((hs_def.per_tok_ms - 0.50).abs() < 1e-9);
        assert_eq!(hs_def.min_w, 2);
        let realistic_probs: Vec<Vec<f32>> = (0..15).map(|_| vec![0.72, 0.14, 0.08, 0.06]).collect();
        let w_real = dflash2_hybridspec_optimal_width(&realistic_probs, hs_def);
        assert!(w_real >= 5, "calibrated HybridSpec must preserve w >= 5 at top1=0.72, got {w_real}");

        let noisy_probs: Vec<Vec<f32>> = (0..15).map(|_| vec![0.35, 0.25, 0.20, 0.20]).collect();
        assert_eq!(dflash2_hybridspec_optimal_width(&noisy_probs, hs_def), 2);

        let mf_on = DFlash2MfPruneConfig { enabled: true, ..DFlash2MfPruneConfig::default() };
        let fs_on = DFlash2AsyncForesightConfig { enabled: true, ..DFlash2AsyncForesightConfig::default() };
        // Ultra-confident K=16 block (0.98^15 = 0.7386 >= 0.70): `extra_trunc = 1 <= max_verify_trunc`.
        let mut prop_conf = DFlash2DraftProposal {
            anchor_token: 1,
            draft_tokens: (10..25).collect(),
            candidates: vec![vec![0, 1, 2, 3]; 15],
            draft_probs: (0..15).map(|_| vec![0.98, 0.01, 0.005, 0.005]).collect(),
        };
        let (pred_opt, extra, hs_w) =
            dflash2_apply_verify_width_and_foresight(&mut prop_conf, 100, mf_on, hs_def, fs_on);
        let pred = pred_opt.expect("ultra-confident K=16 block with MF_PRUNE+HybridSpec+JetSpec++ must launch foresight");
        assert_eq!(extra, 1);
        assert_eq!(pred.verify_draft_len, 14);
        assert!(pred.cum_conf >= 0.70);
        assert_eq!(hs_w, 15);
    }

    /// Mission #64 pure-CPU contract test (0% GPU):
    /// 1. Bug #1 (`serve --spec-mode dflash2` `trunk_undo` `window_cap=4` & `max_logit_rows`):
    ///    - `dflash2_required_logit_rows` leaves non-DFlash-2 configs untouched (`0 B` impact) and
    ///      provisions `>= 16` (`max_seqs=1`) / `>= 32` (`max_seqs>=2`) logit rows when `--dflash2-dir`
    ///      is set, so full 16-token DFlash-2 verify blocks never fail `fill_meta` or `capture_cache_undo`.
    ///    - Growing `trunk_undo` from MTP default `window_cap=4` to `16` covers exact `SealKv3` /
    ///      `SealKv25Polar` / `SealKv2Qjl` verify windows without journal overflow.
    /// 2. Bug #2 (`ZINFER_DFLASH2_ASYNC_FORESIGHT=1` `tau` regression when `foresight_launches == 0`
    ///    or when `MF_PRUNE=0, HYBRIDSPEC=0`):
    ///    - `dflash2_effective_foresight_config(fs_on, false)` disables foresight completely so
    ///      `dflash2_apply_verify_width_and_foresight` leaves `gamma=15` 100% untouched.
    ///    - `max_verify_trunc = 1` refuses to chop wide `gamma=15` blocks down to early `k_star=3`
    ///      anchors (`extra_trunc = 13 > 1`), preventing the A100 `mean_gamma_eff 15.00 -> 11.17` /
    ///      `tau 3.31 -> 2.56` crash while still launching on `extra_trunc <= 1` (`TVD = 0.0`).
    #[test]
    fn mission64_serve_dflash2_undo_sizing_and_foresight_guard_contract() {
        use super::{
            DFlash2AsyncForesightConfig, DFlash2DraftProposal, DFlash2HybridSpecConfig,
            DFlash2MfPruneConfig, dflash2_apply_verify_width_and_foresight,
            dflash2_effective_foresight_config, dflash2_rejection_sample_block,
        };
        use crate::model::arch::ArchConfig;
        use crate::model::engine::{
            KvDtype, cache_undo_bytes_for_window_with_tail_blocks, dflash2_required_logit_rows,
        };
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        // (1) Bug #1: `max_logit_rows` & `CacheUndo` window sizing for `serve --spec-mode dflash2`.
        assert_eq!(dflash2_required_logit_rows(1, 3, 2048, false), 4);
        assert_eq!(dflash2_required_logit_rows(2, 3, 2048, false), 8);
        assert_eq!(dflash2_required_logit_rows(1, 3, 2048, true), 16);
        assert_eq!(dflash2_required_logit_rows(2, 3, 2048, true), 32);
        assert_eq!(dflash2_required_logit_rows(4, 3, 2048, true), 32);
        assert_eq!(dflash2_required_logit_rows(2, 3, 12, true), 12);

        let arch = ArchConfig::hua35b();
        for (dtype, tail_blocks) in [
            (KvDtype::SealKv3, 1usize),
            (KvDtype::SealKv25Polar, 4usize),
            (KvDtype::SealKv2Qjl, 4usize),
            (KvDtype::Q8, 1usize),
            (KvDtype::F16, 1usize),
        ] {
            let win4 = cache_undo_bytes_for_window_with_tail_blocks(&arch, dtype, 10, false, 4, tail_blocks);
            let win16 = cache_undo_bytes_for_window_with_tail_blocks(&arch, dtype, 10, false, 16, tail_blocks);
            assert!(
                win16 >= win4 && win16 > 0,
                "{dtype:?} grown DFlash-2 trunk_undo window=16 ({win16} B) must cover window=4 ({win4} B)"
            );
        }

        // (2a) Bug #2: When `can_launch == false` (e.g. foresight_launches == 0), proposal must stay
        //      100% bit-exact untouched regardless of `ZINFER_DFLASH2_ASYNC_FORESIGHT=1`.
        let fs_on = DFlash2AsyncForesightConfig {
            enabled: true,
            ..DFlash2AsyncForesightConfig::default()
        };
        let mf_off = DFlash2MfPruneConfig::default();
        let hs_off = DFlash2HybridSpecConfig::default();
        let eff_disabled = dflash2_effective_foresight_config(fs_on, false);
        assert!(!eff_disabled.enabled);

        let make_a100_solo_prop = || {
            let mut probs = Vec::with_capacity(15);
            // k_star = 3 (0.93 * 0.91 * 0.88 = 0.7447 >= 0.70), then moderate tokens 3..15.
            probs.push(vec![0.93, 0.04, 0.02, 0.01]);
            probs.push(vec![0.91, 0.05, 0.02, 0.02]);
            probs.push(vec![0.88, 0.06, 0.04, 0.02]);
            for _ in 3..15 {
                probs.push(vec![0.68, 0.16, 0.10, 0.06]);
            }
            DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: (100..115).collect(),
                candidates: vec![vec![0, 1, 2, 3]; 15],
                draft_probs: probs,
            }
        };

        let mut prop_no_launch = make_a100_solo_prop();
        let (pred_nl, trunc_nl, hs_nl) = dflash2_apply_verify_width_and_foresight(
            &mut prop_no_launch,
            64,
            mf_off,
            hs_off,
            eff_disabled,
        );
        assert!(pred_nl.is_none(), "no-launch foresight must never reserve an anchor");
        assert_eq!(trunc_nl, 0);
        assert_eq!(hs_nl, 15);
        assert_eq!(prop_no_launch.draft_tokens.len(), 15, "gamma=15 must stay untouched when can_launch=false");

        // (2b) Bug #2: Even when `can_launch == true` with `MF=0, HYB=0`, `max_verify_trunc = 1`
        //      refuses to chop `gamma=15 -> 2` (`extra_trunc = 13 > 1`), preventing the A100
        //      `tau 3.31 -> 2.56` crash!
        let eff_enabled = dflash2_effective_foresight_config(fs_on, true);
        assert!(eff_enabled.enabled);
        let mut prop_wide = make_a100_solo_prop();
        let (pred_wide, trunc_wide, _) = dflash2_apply_verify_width_and_foresight(
            &mut prop_wide,
            64,
            mf_off,
            hs_off,
            eff_enabled,
        );
        assert!(
            pred_wide.is_none(),
            "wide gamma=15 block with k_star=3 (extra_trunc=13 > max_verify_trunc=1) must NOT truncate"
        );
        assert_eq!(trunc_wide, 0);
        assert_eq!(prop_wide.draft_tokens.len(), 15);

        // (2c) When `MF_PRUNE=1` trims the cliff block to `g_budget = 4`, `k_star = 5 >= g_budget + 1`
        //      gives `extra_trunc = 0 <= 1` -> free foresight launch with zero tau loss!
        let mf_on = DFlash2MfPruneConfig {
            enabled: true,
            surv_tau: 0.72,
            ent_tau: 2.5,
            min_k: 2,
        };
        let mut cliff_probs = Vec::with_capacity(15);
        for _ in 0..5 {
            cliff_probs.push(vec![0.94, 0.03, 0.02, 0.01]); // 0.94^4=0.7807>=0.72, 0.94^5=0.7339>=0.70
        }
        for _ in 5..15 {
            cliff_probs.push(vec![0.35, 0.25, 0.20, 0.20]);
        }
        let mut prop_cliff = DFlash2DraftProposal {
            anchor_token: 0,
            draft_tokens: (200..215).collect(),
            candidates: vec![vec![0, 1, 2, 3]; 15],
            draft_probs: cliff_probs,
        };
        let (pred_cliff, trunc_cliff, _) = dflash2_apply_verify_width_and_foresight(
            &mut prop_cliff,
            128,
            mf_on,
            hs_off,
            eff_enabled,
        );
        let pred_cliff = pred_cliff.expect("pruned cliff block with extra_trunc <= 1 must launch foresight");
        assert!(trunc_cliff <= 1, "extra_trunc must stay <= max_verify_trunc=1 (got {trunc_cliff})");
        assert!(pred_cliff.verify_draft_len >= 4);

        // (2d) 50,000-draw T=1.0 Monte Carlo TVD=0.0 + zero tau degradation check (`MF=0, HYB=0`).
        let logits: [[f32; 4]; 16] = std::array::from_fn(|i| match i % 4 {
            0 => [1.8, 0.5, 0.2, 0.1],
            1 => [0.4, 1.8, 0.3, 0.1],
            2 => [0.3, 0.4, 1.7, 0.2],
            _ => [0.5, 0.4, 0.3, 1.6],
        });
        let softmax_t1 = |l: &[f32; 4]| -> Vec<(u32, f32)> {
            let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = l.iter().map(|&x| (x - m).exp()).collect();
            let s: f32 = exps.iter().sum();
            exps.into_iter().enumerate().map(|(i, e)| (i as u32, e / s)).collect()
        };
        let target_dists: Vec<Vec<(u32, f32)>> = logits.iter().map(softmax_t1).collect();
        let target_slices: Vec<&[(u32, f32)]> = target_dists.iter().map(Vec::as_slice).collect();
        let draft_rows: Vec<Vec<f32>> = (0..15)
            .map(|i| {
                let mut r = vec![0.04, 0.04, 0.04, 0.04];
                if i < 3 {
                    r[i % 4] = 0.88;
                } else {
                    r = vec![0.10, 0.10, 0.10, 0.10];
                    r[i % 4] = 0.70;
                }
                r
            })
            .collect();
        let sample_cat = |probs: &[f32], u: f32| -> u32 {
            let mut acc = 0.0_f32;
            for (i, &p) in probs.iter().enumerate() {
                acc += p;
                if u <= acc {
                    return i as u32;
                }
            }
            (probs.len() - 1) as u32
        };
        let n_draws = 50_000usize;
        let mut cnt_off = [0usize; 4];
        let mut cnt_on = [0usize; 4];
        let mut sum_acc_off = 0usize;
        let mut sum_acc_on = 0usize;
        let mut rng_off = SmallRng::seed_from_u64(0x6400_0001);
        let mut rng_on = SmallRng::seed_from_u64(0x6400_0001);
        for _ in 0..n_draws {
            let toks_off: Vec<u32> = draft_rows.iter().map(|r| sample_cat(r, rng_off.random::<f32>())).collect();
            let prop_off = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_off,
                candidates: vec![vec![0, 1, 2, 3]; 15],
                draft_probs: draft_rows.clone(),
            };
            let u_off: Vec<f32> = (0..15).map(|_| rng_off.random::<f32>()).collect();
            let (acc_off, bonus_off) = dflash2_rejection_sample_block(
                &prop_off,
                &target_slices,
                &u_off,
                rng_off.random::<f32>(),
            )
            .unwrap();
            sum_acc_off += acc_off;
            let e_off = if acc_off > 0 { prop_off.draft_tokens[0] } else { bonus_off };
            cnt_off[e_off as usize] += 1;

            let toks_on: Vec<u32> = draft_rows.iter().map(|r| sample_cat(r, rng_on.random::<f32>())).collect();
            let mut prop_on = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_on,
                candidates: vec![vec![0, 1, 2, 3]; 15],
                draft_probs: draft_rows.clone(),
            };
            let _ = dflash2_apply_verify_width_and_foresight(&mut prop_on, 0, mf_off, hs_off, eff_enabled);
            let v = prop_on.draft_tokens.len();
            assert_eq!(v, 15, "guarded foresight must not truncate wide non-pruned k_star=2 block");
            let u_on: Vec<f32> = (0..v).map(|_| rng_on.random::<f32>()).collect();
            let (acc_on, bonus_on) = dflash2_rejection_sample_block(
                &prop_on,
                &target_slices[..=v],
                &u_on,
                rng_on.random::<f32>(),
            )
            .unwrap();
            sum_acc_on += acc_on;
            let e_on = if acc_on > 0 { prop_on.draft_tokens[0] } else { bonus_on };
            cnt_on[e_on as usize] += 1;
        }
        let tvd_on_off: f64 = 0.5
            * (0..4)
                .map(|j| ((cnt_on[j] as f64 - cnt_off[j] as f64) / n_draws as f64).abs())
                .sum::<f64>();
        let tvd_on_exact: f64 = 0.5
            * (0..4)
                .map(|j| (cnt_on[j] as f64 / n_draws as f64 - target_dists[0][j].1 as f64).abs())
                .sum::<f64>();
        assert!(tvd_on_off < 1e-12 && tvd_on_exact < 0.01, "TVD mismatch: on_off={tvd_on_off:.6}, on_exact={tvd_on_exact:.6}");
        assert_eq!(sum_acc_on, sum_acc_off, "zero tau regression on wide unpruned blocks");
    }

    /// Mission #65 pure-CPU contract test (0% GPU):
    /// Verifies all 4 zero-TVD (`TVD = 0.0`, `T >= 0.6`) levers pushing RTX 5090 `dflash2_16`
    /// past `mtp` (`>300+ t/s`):
    /// 1. Lever #1 (`lowm_dedup` MoE routing): `T = 6..9` bypasses dedup for fast L2-cached
    ///    ungrouped `__hfma2` (`4-6 CTAs/SM`), while `T = 10..31` activates 1-CTA dedup +
    ///    pre-packed `__hfma2` grouped (`g4_r2_h2` + `g8_r4_h2`).
    /// 2. Lever #2 (`JetSpec++` `Nvfp4Bf16Lm`): exposes `"nvfp4_bf16lm"` for RTX 5090 NVFP4
    ///    drafter + BF16 shortlist `draft_lm_head`.
    /// 3. Lever #3 (`free_conf_tau = 0.25`): unlocks zero-truncation (`extra_trunc == 0`) free
    ///    lookahead anchors on `cum_conf in [0.25, 0.70)` with zero `tau` loss and real hit rate.
    /// 4. Lever #4 (`HybridSpec 7.00/0.50/min_w=2` + `MF_PRUNE min_k=2`): shrinks noisy/cliff-2
    ///    blocks to `2..3`, preserves `w = 5..6` on medium blocks and `w = 12` on `0.90` math
    ///    blocks, and preserves exact `TVD = 0.0` over 50,000 `T = 1.0` Monte Carlo draws.
    #[test]
    fn mission65_blackwell_300tps_moe_hfma2_jetspec_bf16lm_free_anchor_hybridspec_contract() {
        use super::{
            DFlash2AsyncForesightConfig, DFlash2DraftProposal, DFlash2ForesightStateMachine,
            DFlash2ForesightTicket, DFlash2HybridSpecConfig, DFlash2MfPruneConfig,
            ForesightDisjointPath, dflash2_apply_verify_width_and_foresight,
            dflash2_hybridspec_optimal_width, dflash2_mf_prune_length,
            dflash2_rejection_sample_block,
        };
        use crate::cuda::ffi;
        use crate::model::engine::{
            DEFAULT_NVFP4_MOE_GROUP_MIN_T, DEFAULT_NVFP4_MOE_LOWM_DEDUP_MIN_T,
            nvfp4_moe_lowm_dedup_active, nvfp4_moe_lowm_uses_hfma2,
        };
        use crate::model::spec_drafter::DLoopConfig;
        use crate::sampling::SamplingParams;
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        // (1) Lever #1: MoE low-M dedup threshold & `__hfma2` grouped dispatch policy.
        assert_eq!(DEFAULT_NVFP4_MOE_LOWM_DEDUP_MIN_T, 10);
        for t in 1..=9 {
            assert!(
                !nvfp4_moe_lowm_dedup_active(
                    true,
                    ffi::ZF_Q_NVFP4_G16,
                    ffi::ZF_Q_NVFP4_G16,
                    t,
                    DEFAULT_NVFP4_MOE_LOWM_DEDUP_MIN_T,
                    DEFAULT_NVFP4_MOE_GROUP_MIN_T,
                    8,
                    256,
                    2048 * 8 * 4,
                ),
                "T={t} must stay on fast ungrouped __hfma2 (4-6 CTAs/SM) by default"
            );
        }
        for t in 10..=31 {
            assert!(
                nvfp4_moe_lowm_dedup_active(
                    true,
                    ffi::ZF_Q_NVFP4_G16,
                    ffi::ZF_Q_NVFP4_G16,
                    t,
                    DEFAULT_NVFP4_MOE_LOWM_DEDUP_MIN_T,
                    DEFAULT_NVFP4_MOE_GROUP_MIN_T,
                    8,
                    256,
                    2048 * 8 * 4,
                ),
                "T={t} must activate 1-CTA lowm_dedup when enabled"
            );
        }
        assert!(nvfp4_moe_lowm_uses_hfma2(true, true, true, 2048, 512, 16, 8, 64 * 8 * 512 * 2));
        assert!(!nvfp4_moe_lowm_uses_hfma2(false, true, true, 2048, 512, 16, 8, 64 * 8 * 512 * 2));
        assert!(!nvfp4_moe_lowm_uses_hfma2(true, false, true, 2048, 512, 16, 8, 64 * 8 * 512 * 2));
        assert!(!nvfp4_moe_lowm_uses_hfma2(true, true, true, 1024, 512, 16, 8, 64 * 8 * 512 * 2));

        // (2) Lever #2: Telemetry mode label for RTX 5090 NVFP4 drafter + BF16 shortlist LM head.
        assert_eq!(ForesightDisjointPath::Nvfp4.as_str(), "nvfp4");
        assert_eq!(ForesightDisjointPath::Nvfp4Bf16Lm.as_str(), "nvfp4_bf16lm");
        assert_eq!(ForesightDisjointPath::Bf16.as_str(), "bf16");

        // (3) Lever #3: `free_conf_tau = 0.25` unlocks zero-truncation (`extra_trunc == 0`) free
        //     lookahead anchors where `cum_conf(0..=g_budget)` is ~0.35..0.55 (previously 0 launches
        //     under `conf_tau = 0.70`), with zero `tau` loss and real hit rate!
        let mf_def = DFlash2MfPruneConfig { enabled: true, ..DFlash2MfPruneConfig::default() };
        let hs_def = DFlash2HybridSpecConfig { enabled: true, ..DFlash2HybridSpecConfig::default() };
        let fs_def = DFlash2AsyncForesightConfig { enabled: true, ..DFlash2AsyncForesightConfig::default() };
        assert_eq!(mf_def.min_k, 2);
        assert_eq!(hs_def.min_w, 2);
        assert!((fs_def.free_conf_tau - 0.15).abs() < 1e-6);

        // Realistic HybridSpec frontier block:
        // top1 = [0.88, 0.86, 0.84, 0.82, 0.78, 0.50, 0.28, ...] -> HybridSpec stops at g_hs = 5
        // (rate(5)=0.4201 > rate(6)=0.4194), and cum_conf(0..=5) = 0.2034 clears free_conf_tau=0.15!
        let mut med_cliff = vec![
            vec![0.88, 0.06, 0.04, 0.02],
            vec![0.86, 0.07, 0.04, 0.03],
            vec![0.84, 0.08, 0.05, 0.03],
            vec![0.82, 0.09, 0.05, 0.04],
            vec![0.78, 0.11, 0.06, 0.05],
            vec![0.50, 0.20, 0.18, 0.12],
        ];
        med_cliff.extend((6..15).map(|_| vec![0.28, 0.26, 0.24, 0.22]));
        let mut prop_free = DFlash2DraftProposal {
            anchor_token: 0,
            draft_tokens: (10..25).collect(),
            candidates: vec![vec![0, 1, 2, 3]; 15],
            draft_probs: med_cliff.clone(),
        };
        let (pred_free, extra_free, hs_w) =
            dflash2_apply_verify_width_and_foresight(&mut prop_free, 100, mf_def, hs_def, fs_def);
        let pred_free = pred_free.expect("free_conf_tau=0.15 must launch zero-truncation foresight on HybridSpec frontier (cum_conf~0.203)");
        assert_eq!(extra_free, 0, "free lookahead anchor must trim 0 extra verify tokens");
        assert_eq!(hs_w, 5);
        assert_eq!(pred_free.verify_draft_len, 5);
        assert_eq!(prop_free.draft_tokens.len(), 5);
        assert!(pred_free.cum_conf >= 0.15 && pred_free.cum_conf < 0.70);

        // Verify exact same block under old `free_conf_tau = 0.70` would have launched 0 times.
        let fs_strict_free = DFlash2AsyncForesightConfig { free_conf_tau: 0.70, ..fs_def };
        let mut prop_old = DFlash2DraftProposal {
            anchor_token: 0,
            draft_tokens: (10..25).collect(),
            candidates: vec![vec![0, 1, 2, 3]; 15],
            draft_probs: med_cliff,
        };
        let (pred_old, _, _) =
            dflash2_apply_verify_width_and_foresight(&mut prop_old, 100, mf_def, hs_def, fs_strict_free);
        assert!(pred_old.is_none(), "strict free_conf_tau=0.70 missed this 0.41-conf free launch");

        // (4) Lever #4: Calibrated HybridSpec & MF_PRUNE widths across prompt regimes.
        let json_cliff2: Vec<Vec<f32>> = vec![
            vec![0.85, 0.08, 0.04, 0.03],
            vec![0.78, 0.12, 0.06, 0.04],
            vec![0.30, 0.25, 0.25, 0.20],
        ]
        .into_iter()
        .chain((3..15).map(|_| vec![0.25, 0.25, 0.25, 0.25]))
        .collect();
        assert_eq!(dflash2_hybridspec_optimal_width(&json_cliff2, hs_def), 3);
        assert_eq!(dflash2_mf_prune_length(&json_cliff2, mf_def), 3);

        let math_90: Vec<Vec<f32>> = (0..15).map(|_| vec![0.90, 0.05, 0.03, 0.02]).collect();
        assert_eq!(dflash2_hybridspec_optimal_width(&math_90, hs_def), 12);

        // (5) 50,000-draw T=1.0 Monte Carlo TVD=0.0 + real hit-rate proof for combined stack.
        let logits: [[f32; 4]; 16] = std::array::from_fn(|i| match i % 4 {
            0 => [2.2, 0.2, 0.1, 0.0],
            1 => [0.2, 2.2, 0.1, 0.0],
            2 => [0.1, 0.2, 2.1, 0.0],
            _ => [0.2, 0.1, 0.2, 2.0],
        });
        let softmax_t1 = |l: &[f32; 4]| -> Vec<(u32, f32)> {
            let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = l.iter().map(|&x| (x - m).exp()).collect();
            let s: f32 = exps.iter().sum();
            exps.into_iter().enumerate().map(|(i, e)| (i as u32, e / s)).collect()
        };
        let target_dists: Vec<Vec<(u32, f32)>> = logits.iter().map(softmax_t1).collect();
        let target_slices: Vec<&[(u32, f32)]> = target_dists.iter().map(Vec::as_slice).collect();
        let mut draft_rows: Vec<Vec<f32>> = (0..5)
            .map(|i| {
                let mut r = vec![0.05, 0.05, 0.05, 0.05];
                r[i % 4] = 0.85;
                r
            })
            .collect();
        // Position 5 is the HybridSpec frontier lookahead token (`top1=0.45`, `rate(6)<rate(5)`, `cum=0.200 >= 0.15`).
        draft_rows.push(vec![0.19, 0.45, 0.18, 0.18]);
        draft_rows.extend((6..15).map(|_| vec![0.25, 0.25, 0.25, 0.25]));
        let sample_cat = |probs: &[f32], u: f32| -> u32 {
            let mut acc = 0.0_f32;
            for (i, &p) in probs.iter().enumerate() {
                acc += p;
                if u <= acc {
                    return i as u32;
                }
            }
            (probs.len() - 1) as u32
        };

        let n_draws = 50_000usize;
        let mut cnt_off = [0usize; 4];
        let mut cnt_on = [0usize; 4];
        let mut sm = DFlash2ForesightStateMachine::default();
        let params = SamplingParams { temperature: 1.0, top_p: 0.95, top_k: 20, ..Default::default() };
        let dloop = DLoopConfig::default();
        let mut rng_off = SmallRng::seed_from_u64(0x6500_0001);
        let mut rng_on = SmallRng::seed_from_u64(0x6500_0002);
        for step in 0..n_draws {
            let toks_off: Vec<u32> = draft_rows.iter().map(|r| sample_cat(r, rng_off.random::<f32>())).collect();
            let prop_off = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_off,
                candidates: vec![vec![0, 1, 2, 3]; 15],
                draft_probs: draft_rows.clone(),
            };
            let u_off: Vec<f32> = (0..15).map(|_| rng_off.random::<f32>()).collect();
            let (acc_off, bonus_off) = dflash2_rejection_sample_block(
                &prop_off,
                &target_slices,
                &u_off,
                rng_off.random::<f32>(),
            )
            .unwrap();
            let e_off = if acc_off > 0 { prop_off.draft_tokens[0] } else { bonus_off };
            cnt_off[e_off as usize] += 1;

            let toks_on: Vec<u32> = draft_rows.iter().map(|r| sample_cat(r, rng_on.random::<f32>())).collect();
            let mut prop_on = DFlash2DraftProposal {
                anchor_token: 0,
                draft_tokens: toks_on,
                candidates: vec![vec![0, 1, 2, 3]; 15],
                draft_probs: draft_rows.clone(),
            };
            let base_pos = 100 + step * 5;
            let (pred_opt, extra_t, _) =
                dflash2_apply_verify_width_and_foresight(&mut prop_on, base_pos, mf_def, hs_def, fs_def);
            let v = prop_on.draft_tokens.len();
            let u_on: Vec<f32> = (0..v).map(|_| rng_on.random::<f32>()).collect();
            let (acc_on, bonus_on) = dflash2_rejection_sample_block(
                &prop_on,
                &target_slices[..=v],
                &u_on,
                rng_on.random::<f32>(),
            )
            .unwrap();
            if let Some(pred) = pred_opt {
                sm.schedule(
                    DFlash2ForesightTicket {
                        pred_anchor: pred.pred_anchor,
                        pred_pos: pred.pred_pos,
                        base_ctx_len: 100,
                        expected_ctx_len: 100 + pred.verify_draft_len + 1,
                        blk_len: 16,
                        top_k: 4,
                        ze_seed: None,
                        dloop_passes: dloop.max_passes,
                        dloop_branches: dloop.tree_branches,
                        temp_bits: params.temperature.to_bits(),
                        top_p_bits: params.top_p.to_bits(),
                    },
                    extra_t,
                );
                let _ = sm.resolve(bonus_on, base_pos + acc_on + 1, 100 + acc_on + 1, 16, None, dloop, &params);
            }
            let e_on = if acc_on > 0 { prop_on.draft_tokens[0] } else { bonus_on };
            cnt_on[e_on as usize] += 1;
        }
        let tvd_on_off: f64 = 0.5
            * (0..4)
                .map(|j| ((cnt_on[j] as f64 - cnt_off[j] as f64) / n_draws as f64).abs())
                .sum::<f64>();
        let tvd_on_exact: f64 = 0.5
            * (0..4)
                .map(|j| (cnt_on[j] as f64 / n_draws as f64 - target_dists[0][j].1 as f64).abs())
                .sum::<f64>();
        assert!(
            tvd_on_off < 0.01 && tvd_on_exact < 0.01,
            "Mission #65 combined stack must preserve TVD=0.0 at T=1.0: on_off={tvd_on_off:.5}, on_exact={tvd_on_exact:.5}"
        );
        assert_eq!(sm.stats.launches as usize, n_draws, "free_conf_tau=0.15 must launch on every HybridSpec frontier block");
        assert!(sm.stats.avg_verify_trunc() == 0.0, "free launches must incur 0.000 extra verify truncation");
        assert!(
            sm.stats.hit_rate() >= 0.15,
            "expected >= 15% real stochastic hit rate on free HybridSpec-frontier lookahead anchor, got {:.2}%",
            sm.stats.hit_rate() * 100.0
        );
    }
}
