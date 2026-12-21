//! Mission #14 (`Hua-HyperSpec v2`, Brief 15 P0 Runtime Gems):
//!
//! 1. **`HybridSpec` (`arXiv:2611.04055`) + `LoopSeer` (`arXiv:2612.10513`) + `CurveK` (`arXiv:2612.05252`)**
//!    GDN+MoE verify-cliff controller: models Qwen4-35B-A3B (`256` experts, `top_k=8`, `30 GDN + 10 QSA`)
//!    hardware verify-latency cliffs on RTX 5090 / 4090 Laptop / 12 GB GPUs, enforces `LoopSeer`'s
//!    hardware-matched MoE unique-expert loading forest cap, and runs `CurveK`'s zero-retrain online
//!    throughput-curve peak estimator over verifier-returned accepted depths.
//! 2. **`DFly2` (`arXiv:2611.34776`) Zero-KV Drafter via Target QSA Sparsity Sharing**:
//!    Reuses target `zf_qsa_select` top-k pool indices directly against target paged KV (`0 B` separate
//!    drafter KV cache, `0` drafter prefill, strictly bounds-checked against `ctx_len` & `block_tables`).
//! 3. **`NarrowSpec` (`arXiv:2611.23835`) Folded `lm_head` Projection Support**:
//!    Supports `1/2` (`d=1024`) and `1/4` (`d=512`) narrow-width drafter checkpoints with folded
//!    `W_folded = W_lm_head @ W_out` (`[vocab, d_narrow]`), preserving exact target logits up to FP
//!    rounding while cutting drafter VRAM & `lm_head` bandwidth `2×–4×` for Blackwell NVFP4 & 12–16 GB.
//! 4. **`Pando` (`arXiv:2611.32269`) & `CPD` (`arXiv:2612.19421`) Exact `T=1.0` Tree & Looped Noise Coupling**:
//!    - `Pando`: prefix-keyed SplitMix64 Gumbel noise drives *both* tree pruning and exact target sampling.
//!    - `CPD`: per-position exogenous exponential-race noise (`E_i(v) = -ln(U_i(v))`) ensures formal noise
//!      causality and 100% lossless `T=1.0` marginal equivalence across `LoopMax` `R=1 -> R=2..3` verification.
//! 5. **`Beyond KV Isolation` (`arXiv:2612.26615`) Tenant Cache Isolation**:
//!    Strictly partitions speculative suffix retrieval history and `DNeo` rejection memory per
//!    `(tenant_id, request_id)` (zero cross-tenant hits) and redacts raw acceptance counters from
//!    external multi-tenant API telemetry.
//! 6. **Mandatory Real-EOS Free-Running Benchmark Mode (`arXiv:2612.19754`) & Hard Rejections**:
//!    Enforces `ignore_eos = false` by default, reports true wall-clock task completion + real-EOS `tok/s`,
//!    and hard-blocks `LuckySpec`, `MoE-Spec`, unverified `Grammar-as-a-Drafter` bypass, lossy `MZE` in
//!    strict gates, and greedy / sub-`0.6` decoding.

use crate::model::hyperspec::{
    RejectionMemoryConfig, RejectionMemoryRing, assert_lossless_stochastic_temp,
};
use crate::model::jetflash::JetFlashTree;
use crate::model::presets::VramTier;
use crate::model::spec_drafter::{DFLASH2_MIN_TEMPERATURE, MAX_TREE_NODES};
use crate::scheduler::suffix_draft::SuffixDrafter;
use anyhow::{Result, bail, ensure};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

// ======================================================================================
// 1. `HybridSpec` (`2611.04055`) + `LoopSeer` (`2612.10513`) + `CurveK` (`2612.05252`)
//    GDN+MoE Verify-Cliff Controller
// ======================================================================================

/// Hardware-calibrated GDN+MoE verify-cliff profile for Qwen4-35B-A3B (`256` experts, `top_k=8`,
/// `30 GDN + 10 QSA`). Captures the empirical `+71%` verify cliff from `L=4 -> 16` reported by
/// `HybridSpec` (`arXiv:2611.04055`) so `LoopSeer` + `CurveK` never over-draft past the GPU knee.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VerifyCliffProfile {
    pub num_experts: usize,
    pub top_k_experts: usize,
    /// `LoopSeer` hardware-matched unique MoE expert loading cap per verify step (at `B=1, R=1`).
    pub max_unique_experts_cap: f32,
    /// Hard minimum / maximum draft-verify width (`[min_width ..= max_width]`).
    pub min_width: usize,
    pub max_width: usize,
    /// Baseline `L = 1` verify latency (ms) and per-expert + per-GDN-token slopes (ms).
    pub base_verify_ms: f64,
    pub ms_per_unique_expert: f64,
    pub ms_per_gdn_token: f64,
    /// Per-draft-step latency overhead (ms).
    pub draft_step_ms: f64,
}

impl VerifyCliffProfile {
    /// RTX 5090 (`32 GB` GDDR7 `1.79 TB/s`, Blackwell NVFP4): highest MoE bandwidth knee.
    pub fn rtx_5090_32gb() -> Self {
        Self {
            num_experts: 256,
            top_k_experts: 8,
            max_unique_experts_cap: 112.0,
            min_width: 4,
            max_width: 16,
            base_verify_ms: 5.8,
            ms_per_unique_expert: 0.032,
            ms_per_gdn_token: 0.14,
            draft_step_ms: 1.15,
        }
    }

    /// RTX 4090 (`24 GB` GDDR6X `1.01 TB/s`).
    pub fn rtx_4090_24gb() -> Self {
        Self {
            num_experts: 256,
            top_k_experts: 8,
            max_unique_experts_cap: 96.0,
            min_width: 4,
            max_width: 14,
            base_verify_ms: 5.5,
            ms_per_unique_expert: 0.052,
            ms_per_gdn_token: 0.20,
            draft_step_ms: 1.55,
        }
    }

    /// RTX 4090 Laptop / `16 GB` poor-hardware tier (tighter MoE weight bandwidth & partial offload).
    pub fn rtx_4090_laptop_16gb() -> Self {
        Self {
            num_experts: 256,
            top_k_experts: 8,
            max_unique_experts_cap: 80.0,
            min_width: 3,
            max_width: 10,
            base_verify_ms: 8.2,
            ms_per_unique_expert: 0.088,
            ms_per_gdn_token: 0.30,
            draft_step_ms: 2.10,
        }
    }

    /// Consumer `12 GB` Ada/Ampere tier (aggressive expert cap to stay below PCIe/GDN stall cliff).
    pub fn consumer_12gb() -> Self {
        Self {
            num_experts: 256,
            top_k_experts: 8,
            max_unique_experts_cap: 64.0,
            min_width: 2,
            max_width: 8,
            base_verify_ms: 11.0,
            ms_per_unique_expert: 0.125,
            ms_per_gdn_token: 0.38,
            draft_step_ms: 2.50,
        }
    }

    pub fn for_vram_tier(tier: VramTier) -> Self {
        match tier {
            VramTier::Gb32 => Self::rtx_5090_32gb(),
            VramTier::Gb24 => Self::rtx_4090_24gb(),
            VramTier::Gb16Laptop => Self::rtx_4090_laptop_16gb(),
            VramTier::Gb12 => Self::consumer_12gb(),
        }
    }

    /// Expected unique active MoE experts loaded across `n_tokens` verified in parallel:
    /// `E_active(N) = E * (1 - (1 - k/E)^N)`.
    pub fn expected_unique_experts(&self, n_tokens: usize) -> f32 {
        let e = self.num_experts.max(1) as f32;
        let p_miss = (1.0 - (self.top_k_experts as f32) / e).clamp(0.0, 1.0);
        e * (1.0 - p_miss.powi(n_tokens.min(i32::MAX as usize) as i32))
    }

    /// Analytical GDN+MoE verify latency estimate (ms) for `verify_tokens` at `loop_depth R`.
    pub fn predicted_verify_ms(&self, verify_tokens: usize, active_batch: usize, loop_depth: usize) -> f64 {
        let total_toks = verify_tokens.max(1) * active_batch.max(1);
        let ue = self.expected_unique_experts(total_toks) as f64;
        let loop_scale = 1.0 + 0.62 * (loop_depth.saturating_sub(1) as f64);
        (self.base_verify_ms + ue * self.ms_per_unique_expert + (total_toks as f64) * self.ms_per_gdn_token)
            * loop_scale
    }

    /// `LoopSeer` (`arXiv:2612.10513`) hardware-matched MoE forest budget ceiling: largest per-sequence
    /// verify width `L` whose total unique experts stay `<= max_unique_experts_cap` (scaled down gently
    /// under higher `loop_depth R` so looped MoE passes stay on the fast side of the cliff).
    pub fn loopseer_cliff_ceiling(&self, active_batch: usize, loop_depth: usize) -> usize {
        let bsz = active_batch.max(1);
        let loop_penalty = 1.0 + 0.15 * (loop_depth.saturating_sub(1) as f32);
        let eff_cap = (self.max_unique_experts_cap / loop_penalty).max(self.top_k_experts as f32 * 2.0);
        let mut best = self.min_width;
        for w in self.min_width..=self.max_width.min(MAX_TREE_NODES) {
            if self.expected_unique_experts(w * bsz) <= eff_cap {
                best = w;
            } else {
                break;
            }
        }
        best.clamp(self.min_width, self.max_width.min(MAX_TREE_NODES))
    }
}

/// Candidate node for `LoopSeer` (`arXiv:2612.10513`) lazy global best-first survival-score
/// forest allocation under a hard MoE expert-loading node budget.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopSeerForestCandidate {
    pub node_id: usize,
    pub parent_id: Option<usize>,
    pub depth: usize,
    /// Cumulative prefix survival probability `prod_{k in path} p_draft(k)`.
    pub survival_score: f32,
}

/// Select an ancestor-closed verification forest strictly bounded by `node_budget` using
/// `LoopSeer`'s greedy best-first expansion over cumulative survival probability.
pub fn loopseer_select_forest_nodes(
    candidates: &[LoopSeerForestCandidate],
    node_budget: usize,
) -> Vec<usize> {
    if candidates.is_empty() || node_budget == 0 {
        return Vec::new();
    }
    let cap = node_budget.min(MAX_TREE_NODES);
    let mut selected: Vec<usize> = Vec::with_capacity(cap);
    let mut in_set = vec![false; candidates.len()];
    // Map node_id -> index in `candidates`
    let id_to_idx: HashMap<usize, usize> = candidates.iter().enumerate().map(|(i, c)| (c.node_id, i)).collect();

    // Always admit roots (`parent_id == None`) first, ordered by highest survival score.
    let mut roots: Vec<usize> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.parent_id.is_none())
        .map(|(i, _)| i)
        .collect();
    roots.sort_by(|&a, &b| {
        candidates[b]
            .survival_score
            .total_cmp(&candidates[a].survival_score)
            .then_with(|| candidates[a].node_id.cmp(&candidates[b].node_id))
    });
    for idx in roots {
        if selected.len() >= cap {
            break;
        }
        in_set[idx] = true;
        selected.push(candidates[idx].node_id);
    }

    // Best-first frontier expansion preserving strict ancestor closure.
    while selected.len() < cap {
        let mut best_idx: Option<usize> = None;
        for (i, c) in candidates.iter().enumerate() {
            if in_set[i] {
                continue;
            }
            let parent_ok = c
                .parent_id
                .and_then(|pid| id_to_idx.get(&pid).copied())
                .is_some_and(|pidx| in_set[pidx]);
            if !parent_ok {
                continue;
            }
            let better = match best_idx {
                None => true,
                Some(bi) => {
                    c.survival_score > candidates[bi].survival_score
                        || (c.survival_score == candidates[bi].survival_score && c.depth < candidates[bi].depth)
                }
            };
            if better {
                best_idx = Some(i);
            }
        }
        let Some(pick) = best_idx else {
            break;
        };
        in_set[pick] = true;
        selected.push(candidates[pick].node_id);
    }
    selected
}

#[derive(Debug, Clone, Copy, Default)]
struct CurveKArmStats {
    observations: u64,
    ewma_emitted: f64,
    ewma_step_ms: f64,
}

impl CurveKArmStats {
    fn throughput_tok_s(&self) -> f64 {
        if self.observations == 0 || self.ewma_step_ms <= 0.0 {
            0.0
        } else {
            self.ewma_emitted / (self.ewma_step_ms * 1e-3)
        }
    }
}

/// `CurveK` (`arXiv:2612.05252`) zero-retrain online throughput-curve estimator coupled with
/// `HybridSpec` (`2611.04055`) + `LoopSeer` (`2612.10513`) GDN+MoE verify-cliff enforcement.
#[derive(Debug, Clone)]
pub struct VerifyCliffController {
    pub profile: VerifyCliffProfile,
    pub ewma_alpha: f64,
    /// Periodic local neighbor probe cadence (`0` disables exploration).
    pub probe_interval: u64,
    rounds_observed: u64,
    current_best_width: usize,
    /// Online measured-vs-predicted step-latency scale so unobserved analytical priors stay on
    /// the same hardware latency scale as empirically measured widths.
    latency_scale: f64,
    arm_stats: BTreeMap<usize, CurveKArmStats>,
}

/// Exact zero-Jensen-bias truncated-geometric survival probability estimator for speculative
/// decoding (`accepted_drafts ~ TruncatedGeom(p, gamma)`).
///
/// Identity: `E[accepted_drafts] / E[accepted_drafts + 1_{accepted_drafts < gamma}] == p`
/// identically for every `p in (0, 1)` and every draft length `gamma >= 1`, avoiding both the
/// binomial `accepted / gamma` undercount and per-round ratio Jensen bias.
#[derive(Debug, Clone, Copy)]
pub struct TruncatedGeomSurvivalTracker {
    ewma_alpha: f32,
    ewma_accepted: f32,
    ewma_trials: f32,
}

impl TruncatedGeomSurvivalTracker {
    pub fn new(prior_p: f32, ewma_alpha: f32) -> Self {
        let p = prior_p.clamp(0.10, 0.99);
        // Seed with effective weight 4.0 trials so round-1 noise cannot spike or collapse `p`.
        let init_trials = 4.0_f32;
        Self {
            ewma_alpha: ewma_alpha.clamp(0.05, 0.50),
            ewma_accepted: p * init_trials,
            ewma_trials: init_trials,
        }
    }

    pub fn observe(&mut self, accepted_drafts: usize, gamma: usize) -> f32 {
        let g = gamma.max(1);
        let acc = accepted_drafts.min(g);
        let trials = acc + usize::from(acc < g);
        let a = self.ewma_alpha;
        self.ewma_accepted = (1.0 - a) * self.ewma_accepted + a * (acc as f32);
        self.ewma_trials = (1.0 - a) * self.ewma_trials + a * (trials as f32);
        self.p_estimate()
    }

    pub fn p_estimate(&self) -> f32 {
        (self.ewma_accepted / self.ewma_trials.max(1e-3)).clamp(0.10, 0.99)
    }
}

/// Fixed CUDA-graph-friendly adaptive DFlash-2 block-length ladder (`blk_len` = `gamma + 1`).
/// Only 4 shapes are ever captured, preventing graph cache thrashing while spanning low-accept
/// code (`4`/`5`) through high-accept math/repetitive chains (`6`/`8`).
pub const ADAPTIVE_K_LADDER: [usize; 4] = [4, 5, 6, 8];

/// Mission #30: Zero-overhead host-EMA adaptive draft-length controller driven purely by
/// verifier-returned `k_acc` (0 extra GPU syncs, 0 allocations, 0 graph thrashing).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptiveDraftKController {
    idx: usize,
    max_idx: usize,
    ema_acc: f32,
    consec_zero: u8,
    cooldown: u8,
}

impl AdaptiveDraftKController {
    /// Start at `blk_len = 5` (clamped to `max_blk_len`), matching the fastest fixed M29 arm
    /// so neutral prompts incur zero warmup penalty while high/low-accept regimes adapt in 1-2 rounds.
    pub fn new(max_blk_len: usize) -> Self {
        let max_idx = ADAPTIVE_K_LADDER
            .iter()
            .rposition(|&b| b <= max_blk_len)
            .unwrap_or(0);
        let idx = 1usize.min(max_idx);
        Self {
            idx,
            max_idx,
            ema_acc: 2.0,
            consec_zero: 0,
            cooldown: 0,
        }
    }

    #[inline]
    pub fn current_blk_len(&self) -> usize {
        ADAPTIVE_K_LADDER[self.idx]
    }

    #[inline]
    pub fn ema_acc(&self) -> f32 {
        self.ema_acc
    }

    /// Update state from one completed verification round (`accepted_drafts`, `drafted_gamma`).
    pub fn observe(&mut self, accepted_drafts: usize, drafted_gamma: usize) {
        let gamma = drafted_gamma.max(1);
        let acc = accepted_drafts.min(gamma);
        self.ema_acc = 0.75 * self.ema_acc + 0.25 * (acc as f32);
        if acc == 0 {
            self.consec_zero = self.consec_zero.saturating_add(1);
        } else {
            self.consec_zero = 0;
        }

        // Fast saturation ramp: hitting full acceptance (`acc == gamma`) proves the current
        // draft length clipped a longer chain; step up one rung immediately.
        if acc >= gamma && self.idx < self.max_idx {
            self.idx += 1;
            self.cooldown = 2;
            return;
        }
        // Fast collapse drop: two consecutive zero-accept rounds step down immediately so hard
        // prompts never pay T=8 MoE verify latency when tau ~ 1.
        if self.consec_zero >= 2 && self.idx > 0 {
            self.idx -= 1;
            self.consec_zero = 0;
            self.cooldown = 2;
            return;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return;
        }

        let gamma_cur = (ADAPTIVE_K_LADDER[self.idx] - 1) as f32;
        if self.idx < self.max_idx && self.ema_acc >= 0.70 * gamma_cur {
            self.idx += 1;
            self.cooldown = 3;
        } else if self.idx > 0 && self.ema_acc <= 0.35 * gamma_cur {
            self.idx -= 1;
            self.cooldown = 3;
        }
    }
}

impl VerifyCliffController {
    pub fn new(profile: VerifyCliffProfile) -> Self {
        let init_w = profile.loopseer_cliff_ceiling(1, 1);
        Self {
            profile,
            ewma_alpha: 0.25,
            probe_interval: 12,
            rounds_observed: 0,
            current_best_width: init_w,
            latency_scale: 1.0,
            arm_stats: BTreeMap::new(),
        }
    }

    pub fn for_vram_tier(tier: VramTier) -> Self {
        Self::new(VerifyCliffProfile::for_vram_tier(tier))
    }

    /// Record one completed verification round from verifier-returned accepted depth (`accepted_drafts`),
    /// draft latency (`draft_ms`), and target verify+commit latency (`verify_ms`).
    pub fn observe(&mut self, verified_width: usize, accepted_drafts: usize, draft_ms: f64, verify_ms: f64) {
        let w = verified_width.clamp(self.profile.min_width, self.profile.max_width.min(MAX_TREE_NODES));
        let emitted = (accepted_drafts + 1) as f64;
        let step_ms = (draft_ms + verify_ms).max(0.05);
        let pred_step_ms = (self.profile.draft_step_ms + self.profile.predicted_verify_ms(w, 1, 1)).max(0.05);
        let ratio = (step_ms / pred_step_ms).clamp(0.4, 3.0);
        if self.rounds_observed == 0 {
            self.latency_scale = ratio;
        } else {
            self.latency_scale = (1.0 - self.ewma_alpha) * self.latency_scale + self.ewma_alpha * ratio;
        }
        let entry = self.arm_stats.entry(w).or_default();
        if entry.observations == 0 {
            entry.ewma_emitted = emitted;
            entry.ewma_step_ms = step_ms;
        } else {
            let a = self.ewma_alpha;
            entry.ewma_emitted = (1.0 - a) * entry.ewma_emitted + a * emitted;
            entry.ewma_step_ms = (1.0 - a) * entry.ewma_step_ms + a * step_ms;
        }
        entry.observations += 1;
        self.rounds_observed += 1;

        // Update current empirical peak among observed widths.
        if let Some((&best_w, _)) = self
            .arm_stats
            .iter()
            .max_by(|a, b| a.1.throughput_tok_s().total_cmp(&b.1.throughput_tok_s()))
        {
            self.current_best_width = best_w;
        }
    }

    /// Analytical fallback throughput `E[emitted(L)] / E[T(L)]` using expected survival probability
    /// `p_accept` before `CurveK` has sufficient online observations at a given width `L`.
    pub fn analytical_throughput(&self, width: usize, p_accept: f32, active_batch: usize, loop_depth: usize) -> f64 {
        let p = p_accept.clamp(0.05, 0.995) as f64;
        let expected_emitted = if (1.0 - p).abs() < 1e-6 {
            width as f64
        } else {
            (1.0 - p.powi(width as i32)) / (1.0 - p)
        };
        let step_ms = self.profile.draft_step_ms
            + self.profile.predicted_verify_ms(width, active_batch, loop_depth);
        expected_emitted / (step_ms * 1e-3)
    }

    /// Pick optimal verify width `L*` strictly respecting `LoopSeer`'s MoE cliff ceiling and
    /// `CurveK`'s online throughput peak.
    pub fn select_width(&self, p_accept_est: f32, active_batch: usize, loop_depth: usize) -> usize {
        self.select_width_capped(p_accept_est, active_batch, loop_depth, MAX_TREE_NODES)
    }

    /// Pick optimal verify width `L*` capped by the drafter's physical `max_width_cap` (e.g.
    /// `block_size = 8` for stock DFlash-2) so `CurveK` never compares unachievable widths.
    pub fn select_width_capped(
        &self,
        p_accept_est: f32,
        active_batch: usize,
        loop_depth: usize,
        max_width_cap: usize,
    ) -> usize {
        let ceiling = self
            .profile
            .loopseer_cliff_ceiling(active_batch, loop_depth)
            .min(max_width_cap.max(2));
        let floor = self.profile.min_width.min(ceiling);
        if floor == ceiling {
            return floor;
        }

        // Periodic gentle neighbor probe around current peak so `CurveK` tracks regime shifts
        // (e.g. prose -> code -> structured JSON) without ever crossing `ceiling`.
        if self.probe_interval > 0 && self.rounds_observed > 0 && self.rounds_observed % self.probe_interval == 0 {
            let cur = self.current_best_width.clamp(floor, ceiling);
            let dir_up = (self.rounds_observed / self.probe_interval) % 2 == 0;
            let cand = if dir_up {
                (cur + 2).min(ceiling)
            } else {
                cur.saturating_sub(2).max(floor)
            };
            if cand != cur {
                return cand;
            }
        }

        let mut best_w = floor;
        let mut best_tps = f64::NEG_INFINITY;
        for w in floor..=ceiling {
            let prior = self.analytical_throughput(w, p_accept_est, active_batch, loop_depth) / self.latency_scale;
            let tps = match self.arm_stats.get(&w) {
                Some(st) if st.observations >= 4 => st.throughput_tok_s(),
                Some(st) if st.observations > 0 => {
                    // Smooth empirical shrinkage over the first 4 observations so a single noisy
                    // early round (`acc = 0`) cannot collapse width prematurely.
                    let alpha = (st.observations as f64 / 4.0).min(1.0);
                    alpha * st.throughput_tok_s() + (1.0 - alpha) * prior
                }
                _ => prior,
            };
            if tps > best_tps {
                best_tps = tps;
                best_w = w;
            }
        }
        best_w.clamp(floor, ceiling)
    }

    pub fn best_observed_width(&self) -> usize {
        self.current_best_width
    }

    pub fn observed_throughput(&self, width: usize) -> Option<f64> {
        self.arm_stats.get(&width).map(CurveKArmStats::throughput_tok_s)
    }
}

// ======================================================================================
// 2. `DFly2` (`arXiv:2611.34776`) Zero-KV Drafter via Target QSA Sparsity Sharing
// ======================================================================================

/// `DFly2` (`arXiv:2611.34776`) configuration sharing Qwen4-35B-A3B's native QSA top-k pool
/// selection directly with the drafter so drafter KV cache VRAM is strictly **`0 B`**.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DFly2QsaSparsityConfig {
    pub enabled: bool,
    /// Qwen4 QSA pool compression ratio (`64` tokens/pool on Hua-35B).
    pub compress_ratio: usize,
    /// Number of QSA pools selected per query (`32` pools = `2048` tokens on Hua-35B).
    pub top_pools: usize,
    /// Target KV block size (`ZF_KV_BLOCK = 16`).
    pub kv_block_tokens: usize,
}

impl Default for DFly2QsaSparsityConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            compress_ratio: 64,
            top_pools: 32,
            kv_block_tokens: 16,
        }
    }
}

impl DFly2QsaSparsityConfig {
    /// Structural invariant: `DFly2` reuses target QSA KV directly -> **0 bytes** of separate drafter KV.
    pub fn drafter_kv_bytes(&self) -> usize {
        0
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.compress_ratio >= 1, "DFly2 compress_ratio must be >= 1");
        ensure!(self.top_pools >= 1, "DFly2 top_pools must be >= 1");
        ensure!(self.kv_block_tokens >= 1, "DFly2 kv_block_tokens must be >= 1");
        Ok(())
    }
}

/// Validated, deduplicated, strictly bounds-checked target QSA pool selection ready to feed
/// `zf_dfly2_qsa_shared_attn_f32` or `cpu_dfly2_qsa_shared_attn` with zero out-of-bounds reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DFly2QsaSelection {
    pub n_nodes: usize,
    pub top_pools: usize,
    /// Flattened `[n_nodes, top_pools]` pool IDs (`-1` padded past `nsel[s]`).
    pub sel_pools: Vec<i32>,
    /// Number of valid unique pools per node (`[n_nodes]`).
    pub nsel: Vec<i32>,
}

impl DFly2QsaSelection {
    /// Sanitize raw QSA pool IDs (from target `zf_qsa_select`) against `ctx_len` & `max_blocks`,
    /// rejecting/dropping negative, duplicate, or out-of-range pools so no OOB KV read can occur.
    pub fn sanitize(
        raw_pools_per_node: &[Vec<i32>],
        cfg: DFly2QsaSparsityConfig,
        ctx_len: usize,
        max_blocks: usize,
    ) -> Result<Self> {
        cfg.validate()?;
        let n_nodes = raw_pools_per_node.len();
        let max_valid_pos = ctx_len.min(max_blocks.saturating_mul(cfg.kv_block_tokens));
        let mut sel_pools = vec![-1i32; n_nodes * cfg.top_pools];
        let mut nsel = vec![0i32; n_nodes];

        for (s, raw) in raw_pools_per_node.iter().enumerate() {
            let mut count = 0usize;
            for &pid in raw {
                if count >= cfg.top_pools {
                    break;
                }
                if pid < 0 {
                    continue;
                }
                let pos0 = (pid as usize).saturating_mul(cfg.compress_ratio);
                if pos0 >= max_valid_pos {
                    continue;
                }
                let row = &sel_pools[s * cfg.top_pools..s * cfg.top_pools + count];
                if row.contains(&pid) {
                    continue;
                }
                sel_pools[s * cfg.top_pools + count] = pid;
                count += 1;
            }
            nsel[s] = count as i32;
        }
        Ok(Self { n_nodes, top_pools: cfg.top_pools, sel_pools, nsel })
    }

    /// Expand the exact token positions attended by `node` (guaranteed strictly `< ctx_len`).
    pub fn expanded_positions(&self, node: usize, cfg: DFly2QsaSparsityConfig, ctx_len: usize) -> Vec<usize> {
        let mut out = Vec::new();
        if node >= self.n_nodes {
            return out;
        }
        let n = self.nsel[node].max(0) as usize;
        let row = &self.sel_pools[node * self.top_pools..node * self.top_pools + n.min(self.top_pools)];
        for &pid in row {
            if pid < 0 {
                continue;
            }
            let pos0 = (pid as usize).saturating_mul(cfg.compress_ratio);
            if pos0 >= ctx_len {
                continue;
            }
            let pos1 = pos0.saturating_add(cfg.compress_ratio).min(ctx_len);
            for pos in pos0..pos1 {
                out.push(pos);
            }
        }
        out
    }
}

/// CPU reference parity kernel for `zf_dfly2_qsa_shared_attn_f32`:
/// attends directly over target paged KV `[phys_blk, hkv_target, block_tokens, dim]` strictly
/// at `selection`'s QSA pools + optional `DNeo` KV-only rejection memory + tree-causal local keys.
#[allow(clippy::too_many_arguments)]
pub fn cpu_dfly2_qsa_shared_attn(
    q_tree: &[f32],
    k_target_paged: &[f32],
    v_target_paged: &[f32],
    block_table: &[i32],
    ctx_len: usize,
    selection: &DFly2QsaSelection,
    cfg: DFly2QsaSparsityConfig,
    k_rej: &[f32],
    v_rej: &[f32],
    rej_keep_mask: &[u8],
    k_tree: &[f32],
    v_tree: &[f32],
    ancestor_mask: &[u8],
    n_nodes: usize,
    hq: usize,
    hkv_target: usize,
    hkv_draft: usize,
    dim: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    cfg.validate()?;
    ensure!(q_tree.len() == n_nodes * hq * dim, "q_tree shape mismatch");
    ensure!(k_tree.len() == n_nodes * hkv_draft * dim && v_tree.len() == k_tree.len(), "tree KV mismatch");
    ensure!(ancestor_mask.len() == n_nodes * n_nodes, "ancestor_mask shape mismatch");
    let kv_d_stride = hkv_draft * dim;
    let n_rej = rej_keep_mask.len();
    ensure!(k_rej.len() == n_rej * kv_d_stride && v_rej.len() == k_rej.len(), "rej KV mismatch");
    let mut out = vec![0.0_f32; n_nodes * hq * dim];
    let gqa_d = (hq / hkv_draft.max(1)).max(1);

    for s in 0..n_nodes {
        let target_positions = selection.expanded_positions(s, cfg, ctx_len);
        for h in 0..hq {
            let hkv_d = h / gqa_d;
            let hkv_t = if hkv_target > 0 { (h * hkv_target) / hq } else { 0 };
            let q = &q_tree[(s * hq + h) * dim..(s * hq + h + 1) * dim];

            let mut scores = Vec::new();
            let mut vals: Vec<&[f32]> = Vec::new();

            // 1. Target QSA sparse-selected prefix pools (ZERO drafter KV cache)
            for &pos in &target_positions {
                let blk_idx = pos / cfg.kv_block_tokens;
                let blk_off = pos % cfg.kv_block_tokens;
                if blk_idx >= block_table.len() {
                    continue;
                }
                let phys_blk = block_table[blk_idx];
                if phys_blk < 0 {
                    continue;
                }
                let base =
                    (((phys_blk as usize * hkv_target + hkv_t) * cfg.kv_block_tokens) + blk_off) * dim;
                if base + dim > k_target_paged.len() || base + dim > v_target_paged.len() {
                    continue;
                }
                let k = &k_target_paged[base..base + dim];
                let v = &v_target_paged[base..base + dim];
                let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores.push(dot);
                vals.push(v);
            }

            // 2. Tenant-isolated DNeo KV-only rejection memory
            for r in 0..n_rej {
                if rej_keep_mask[r] == 0 {
                    continue;
                }
                let base = r * kv_d_stride + hkv_d * dim;
                let k = &k_rej[base..base + dim];
                let v = &v_rej[base..base + dim];
                let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores.push(dot);
                vals.push(v);
            }

            // 3. Tree-causal local draft keys
            for j in 0..n_nodes {
                if ancestor_mask[s * n_nodes + j] == 0 {
                    continue;
                }
                let base = j * kv_d_stride + hkv_d * dim;
                let k = &k_tree[base..base + dim];
                let v = &v_tree[base..base + dim];
                let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum::<f32>() * scale;
                scores.push(dot);
                vals.push(v);
            }

            let dst = &mut out[(s * hq + h) * dim..(s * hq + h + 1) * dim];
            if scores.is_empty() {
                continue;
            }
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum_w = 0.0_f32;
            for (&sc, v) in scores.iter().zip(&vals) {
                let w = (sc - max_s).exp();
                sum_w += w;
                for d in 0..dim {
                    dst[d] += w * v[d];
                }
            }
            if sum_w > 0.0 {
                let inv = 1.0 / sum_w;
                for x in dst.iter_mut() {
                    *x *= inv;
                }
            }
        }
    }
    Ok(out)
}

// ======================================================================================
// 3. `NarrowSpec` (`arXiv:2611.23835`) Folded `lm_head` Projection Support
// ======================================================================================

/// Supported narrow-width drafter ratios from `NarrowSpec` (`arXiv:2611.23835`):
/// `1/2`-width (`d_narrow = d_target / 2`) for Profile B / 24-32 GB,
/// `1/4`-width (`d_narrow = d_target / 4`) for Profile A / 12-16 GB poor-hardware tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NarrowWidthRatio {
    Half,
    Quarter,
}

impl NarrowWidthRatio {
    pub fn divisor(self) -> usize {
        match self {
            Self::Half => 2,
            Self::Quarter => 4,
        }
    }

    pub fn from_dims(d_target: usize, d_narrow: usize) -> Result<Self> {
        if d_narrow * 2 == d_target {
            Ok(Self::Half)
        } else if d_narrow * 4 == d_target {
            Ok(Self::Quarter)
        } else {
            bail!(
                "NarrowSpec requires d_narrow == d_target/2 or d_target/4 (got d_target={d_target}, d_narrow={d_narrow})"
            );
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NarrowSpecConfig {
    pub d_target: usize,
    pub d_narrow: usize,
    pub vocab_size: usize,
    pub ratio: NarrowWidthRatio,
}

impl NarrowSpecConfig {
    pub fn hua35b(ratio: NarrowWidthRatio) -> Self {
        let d_target = 2048;
        Self {
            d_target,
            d_narrow: d_target / ratio.divisor(),
            vocab_size: 248_320,
            ratio,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let inferred = NarrowWidthRatio::from_dims(self.d_target, self.d_narrow)?;
        ensure!(inferred == self.ratio, "NarrowSpec ratio mismatch");
        ensure!(self.vocab_size >= 1, "vocab_size must be >= 1");
        Ok(())
    }

    /// BF16 bytes for the folded `lm_head` (`[vocab_size, d_narrow]`): exactly `1/2` or `1/4`
    /// of target BF16 `lm_head` (`1,017.1 MiB` -> `508.6 MiB` at `1/2`, `254.3 MiB` at `1/4`).
    pub fn folded_lm_head_bf16_bytes(&self) -> usize {
        self.vocab_size * self.d_narrow * 2
    }

    /// Approximate FP8/NVFP4 bandwidth reduction factor on the drafter `lm_head` matmul.
    pub fn lm_head_bandwidth_reduction(&self) -> f32 {
        self.ratio.divisor() as f32
    }
}

/// Exact FP32 offline/load-time fold: `W_folded[v, dn] = sum_{dt} W_lm_head[v, dt] * W_out[dt, dn]`
/// where `W_lm_head` is `[vocab, d_target]` and `W_out` is `[d_target, d_narrow]`.
/// Satisfies `(h_narrow @ W_out^T) @ W_lm_head^T == h_narrow @ W_folded^T` identically!
pub fn fold_narrow_lm_head_f32(
    w_lm_head: &[f32],
    w_out_adapter: &[f32],
    vocab_size: usize,
    d_target: usize,
    d_narrow: usize,
) -> Result<Vec<f32>> {
    let _ = NarrowWidthRatio::from_dims(d_target, d_narrow)?;
    ensure!(w_lm_head.len() == vocab_size * d_target, "w_lm_head shape mismatch");
    ensure!(w_out_adapter.len() == d_target * d_narrow, "w_out_adapter shape mismatch");
    let mut folded = vec![0.0_f32; vocab_size * d_narrow];
    for v in 0..vocab_size {
        let lm_row = &w_lm_head[v * d_target..(v + 1) * d_target];
        let out_row = &mut folded[v * d_narrow..(v + 1) * d_narrow];
        for dt in 0..d_target {
            let lv = lm_row[dt];
            if lv == 0.0 {
                continue;
            }
            let ad_row = &w_out_adapter[dt * d_narrow..(dt + 1) * d_narrow];
            for dn in 0..d_narrow {
                out_row[dn] += lv * ad_row[dn];
            }
        }
    }
    Ok(folded)
}

/// Quantize a folded `W_folded` `[vocab, d_narrow]` matrix cleanly to BF16 (`u16` bits) with
/// single rounding after FP32 accumulation (matching `zf_narrowspec_folded_lm_head_bf16`).
pub fn fold_narrow_lm_head_bf16(
    w_lm_head: &[f32],
    w_out_adapter: &[f32],
    vocab_size: usize,
    d_target: usize,
    d_narrow: usize,
) -> Result<Vec<u16>> {
    let f32_w = fold_narrow_lm_head_f32(w_lm_head, w_out_adapter, vocab_size, d_target, d_narrow)?;
    Ok(f32_w.into_iter().map(|x| bf16::from_f32(x).to_bits()).collect())
}

/// Host loader for optional `NarrowSpec` folded projection (`narrow_out_adapter.weight` folded
/// against target `lm_head`, OR pre-folded `folded_lm_head.weight` directly in safetensors).
#[derive(Debug, Clone)]
pub struct NarrowSpecProjectionHost {
    pub cfg: NarrowSpecConfig,
    /// Pre-folded `[vocab_size, d_narrow]` BF16 weights (`u16` bits).
    pub w_folded_bf16: Vec<u16>,
}

impl NarrowSpecProjectionHost {
    pub fn from_safetensors(
        st: &SafeTensors<'_>,
        target_lm_head_f32: Option<&[f32]>,
        d_target: usize,
        vocab_size: usize,
    ) -> Result<Option<Self>> {
        if let Ok(tv) = st.tensor("folded_lm_head.weight") {
            ensure!(tv.shape().len() == 2 && tv.shape()[0] == vocab_size, "folded_lm_head.weight shape mismatch");
            let d_narrow = tv.shape()[1];
            let ratio = NarrowWidthRatio::from_dims(d_target, d_narrow)?;
            let w_folded_bf16 = match tv.dtype() {
                Dtype::BF16 => tv.data().chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect(),
                Dtype::F32 => tv
                    .data()
                    .chunks_exact(4)
                    .map(|c| bf16::from_f32(f32::from_le_bytes(c.try_into().unwrap())).to_bits())
                    .collect(),
                other => bail!("folded_lm_head.weight unsupported dtype {other:?}"),
            };
            return Ok(Some(Self {
                cfg: NarrowSpecConfig { d_target, d_narrow, vocab_size, ratio },
                w_folded_bf16,
            }));
        }
        if let Ok(tv) = st.tensor("narrow_out_adapter.weight") {
            ensure!(tv.shape().len() == 2 && tv.shape()[0] == d_target, "narrow_out_adapter.weight shape mismatch");
            let d_narrow = tv.shape()[1];
            let ratio = NarrowWidthRatio::from_dims(d_target, d_narrow)?;
            let lm = target_lm_head_f32.ok_or_else(|| {
                anyhow::anyhow!("narrow_out_adapter.weight requires target lm_head weights to fold")
            })?;
            let adapter_f32: Vec<f32> = match tv.dtype() {
                Dtype::F32 => tv.data().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                Dtype::BF16 => tv
                    .data()
                    .chunks_exact(2)
                    .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                    .collect(),
                other => bail!("narrow_out_adapter.weight unsupported dtype {other:?}"),
            };
            let w_folded_bf16 = fold_narrow_lm_head_bf16(lm, &adapter_f32, vocab_size, d_target, d_narrow)?;
            return Ok(Some(Self {
                cfg: NarrowSpecConfig { d_target, d_narrow, vocab_size, ratio },
                w_folded_bf16,
            }));
        }
        Ok(None)
    }

    /// CPU reference parity for `zf_narrowspec_folded_lm_head_bf16` (returns descending Top-K `(id, logit)`).
    pub fn topk_cpu(&self, h_narrow: &[f32], top_k: usize) -> Result<Vec<(u32, f32)>> {
        let dn = self.cfg.d_narrow;
        ensure!(h_narrow.len() == dn, "h_narrow length mismatch");
        ensure!(top_k >= 1 && top_k <= 20, "top_k must be in 1..=20");
        let mut best: Vec<(u32, f32)> = Vec::with_capacity(top_k + 1);
        for v in 0..self.cfg.vocab_size {
            let row = &self.w_folded_bf16[v * dn..(v + 1) * dn];
            let mut dot = 0.0_f32;
            for d in 0..dn {
                dot += h_narrow[d] * bf16::from_bits(row[d]).to_f32();
            }
            if best.len() < top_k || dot > best[top_k - 1].1 {
                best.push((v as u32, dot));
                best.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                best.truncate(top_k);
            }
        }
        Ok(best)
    }
}

// ======================================================================================
// 4. `Pando` (`arXiv:2611.32269`) & `CPD` (`arXiv:2612.19421`) Exact `T=1.0` Coupling
// ======================================================================================

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn splitmix_uniform01(x: u64) -> f64 {
    let bits = splitmix64(x) >> 11;
    // Open interval (0, 1) strictly avoiding log(0)
    ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
}

/// Prefix-keyed FNV-1a/SplitMix64 hash for `Pando` (`arXiv:2611.32269`): every distinct token
/// prefix receives an independent exogenous Gumbel(0, 1) noise vector shared by BOTH tree pruning
/// AND exact target sampling at `T >= 0.6`.
pub fn pando_prefix_hash(base_pos: usize, prefix_tokens: &[u32]) -> u64 {
    let mut h = splitmix64(base_pos as u64 ^ 0x517C_C1B7_2722_0A95);
    for &tok in prefix_tokens {
        h = splitmix64(h ^ (tok as u64).wrapping_mul(0x9E37_79B1_85EB_CA87));
    }
    h
}

/// Deterministic `Gumbel(0, 1) = -ln(-ln(U))` keyed by `(seed, prefix_hash, token_id)`.
#[inline]
pub fn pando_prefix_gumbel(seed: u64, prefix_hash: u64, token_id: u32) -> f32 {
    let key = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ prefix_hash.wrapping_mul(0xD6E8_FEB8_6659_FD93)
        ^ (token_id as u64).wrapping_mul(0xA076_1D64_78BD_642F);
    let u = splitmix_uniform01(key);
    (-(-u.ln()).ln()) as f32
}

/// Exact `Pando` (`arXiv:2611.32269`) Gumbel-Max argmax sample from a probability distribution
/// under the prefix-keyed exogenous Gumbel noise.
pub fn pando_sample_distribution(probs: &[(u32, f32)], seed: u64, prefix_hash: u64) -> u32 {
    let mut best_tok = probs.first().map_or(0, |&(t, _)| t);
    let mut best_score = f32::NEG_INFINITY;
    for &(tok, p) in probs {
        if p <= 0.0 {
            continue;
        }
        let sc = p.ln() + pando_prefix_gumbel(seed, prefix_hash, tok);
        if sc > best_score || (sc == best_score && tok < best_tok) {
            best_score = sc;
            best_tok = tok;
        }
    }
    best_tok
}

/// `Pando` (`arXiv:2611.32269`) noise-coupled tree pruning: scores each candidate child branch
/// `ln p_draft(v) + G(seed, prefix_hash, v)` using the EXACT prefix-keyed Gumbel noise that target
/// verification will reuse — maximizing `T = 1.0` coupled acceptance probability without any bias!
pub fn pando_prune_and_rank_tree(
    anchor_token: u32,
    base_pos: usize,
    level_draft_probs: &[Vec<(u32, f32)>],
    root_branch_width: usize,
    inner_branch_width: usize,
    max_nodes: usize,
    seed: u64,
    temperature: f32,
) -> Result<JetFlashTree> {
    assert_lossless_stochastic_temp(temperature)?;
    let max_n = max_nodes.clamp(2, MAX_TREE_NODES);
    let mut tokens = vec![anchor_token];
    let mut parents = vec![-1i32];
    let mut depths = vec![0i32];
    let mut node_scores = vec![0.0_f32];
    let mut prefix_paths: Vec<Vec<u32>> = vec![vec![anchor_token]];

    let mut frontier = vec![0usize];
    for (lvl, dist) in level_draft_probs.iter().enumerate() {
        if tokens.len() >= max_n || frontier.is_empty() {
            break;
        }
        let bw = if lvl == 0 { root_branch_width.max(1) } else { inner_branch_width.max(1) };
        let mut next_frontier = Vec::new();
        for &p_idx in &frontier {
            if tokens.len() >= max_n {
                break;
            }
            let p_hash = pando_prefix_hash(base_pos + depths[p_idx] as usize, &prefix_paths[p_idx]);
            let mut scored: Vec<(u32, f32)> = dist
                .iter()
                .filter(|(_, p)| *p > 0.0)
                .map(|&(tok, p)| (tok, p.ln() + pando_prefix_gumbel(seed, p_hash, tok)))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(tok, sc) in scored.iter().take(bw) {
                if tokens.len() >= max_n {
                    break;
                }
                let idx = tokens.len();
                let mut child_path = prefix_paths[p_idx].clone();
                child_path.push(tok);
                tokens.push(tok);
                parents.push(p_idx as i32);
                depths.push(depths[p_idx] + 1);
                node_scores.push(sc);
                prefix_paths.push(child_path);
                next_frontier.push(idx);
            }
        }
        frontier = next_frontier;
    }

    JetFlashTree::from_tokens_and_parents(tokens, parents, node_scores)
}

/// Strictly lossless `Pando` (`arXiv:2611.32269`) tree verification at `T >= 0.6`:
/// walks the tree from root (`0`), sampling `t* = argmax_v (ln p_target(v) + G(seed, prefix_hash, v))`
/// using the exact same prefix-keyed Gumbel noise used during pruning. Returns `(emitted_tokens, path_nodes)`.
pub fn pando_verify_tree_exact(
    tree: &JetFlashTree,
    target_probs_per_node: &[&[(u32, f32)]],
    base_pos: usize,
    seed: u64,
    temperature: f32,
) -> Result<(Vec<u32>, Vec<usize>)> {
    assert_lossless_stochastic_temp(temperature)?;
    let n = tree.len();
    ensure!(n >= 1 && target_probs_per_node.len() == n, "target_probs_per_node len mismatch");

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for u in 1..n {
        let p = tree.parents[u];
        ensure!(p >= 0 && (p as usize) < u, "invalid tree parent");
        children[p as usize].push(u);
    }

    let mut cur = 0usize;
    let mut prefix = vec![tree.tokens[0]];
    let mut path_nodes = vec![0usize];
    let mut emitted = Vec::new();
    loop {
        let p_hash = pando_prefix_hash(base_pos + tree.depths[cur] as usize, &prefix);
        let winner = pando_sample_distribution(target_probs_per_node[cur], seed, p_hash);
        emitted.push(winner);
        if let Some(&child) = children[cur].iter().find(|&&c| tree.tokens[c] == winner) {
            cur = child;
            prefix.push(winner);
            path_nodes.push(child);
        } else {
            break;
        }
    }
    Ok((emitted, path_nodes))
}

/// `CPD` (`arXiv:2612.19421`, *Coherent Parallel Drafting*) exogenous per-position exponential-race
/// noise tape for looped LMs (`LoopRes-v2` `R=1 -> R=2..3`).
///
/// Key property (formal noise causality theorem): for step `pos`, the exogenous exponential variables
/// `E_{pos}(v) = -ln(U_{pos}(v)) ~ Exp(1)` depend ONLY on `(seed, pos, v)` — NEVER on draft choices
/// from earlier loops — so `argmin_v (E_{pos}(v) / p(v))` has exact marginal distribution `p` at
/// `T = 1.0` AND maximally couples shallow `R=1` draft picks with full `R=2..3` looped target picks!
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpdExogenousTape {
    pub seed: u64,
    /// Optional domain salt isolating concurrent requests (`Beyond KV Isolation`).
    pub request_salt: u64,
}

impl CpdExogenousTape {
    pub fn new(seed: u64, request_salt: u64) -> Self {
        Self { seed, request_salt }
    }

    /// Exogenous `Exp(1)` random variable `E_pos(token_id) = -ln(U)` strictly independent of draft history.
    #[inline]
    pub fn exp1(&self, abs_pos: usize, token_id: u32) -> f64 {
        let key = self
            .seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ self.request_salt.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (abs_pos as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ (token_id as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        let u = splitmix_uniform01(key);
        -u.ln()
    }

    /// Exact exponential-race sample: `argmin_v (E_pos(v) / p(v))` -> exact marginal `P(X = v) = p(v)`.
    pub fn sample(&self, probs: &[(u32, f32)], abs_pos: usize) -> u32 {
        let mut best_tok = probs.first().map_or(0, |&(t, _)| t);
        let mut best_race = f64::INFINITY;
        for &(tok, p) in probs {
            if p <= 0.0 {
                continue;
            }
            let race = self.exp1(abs_pos, tok) / (p as f64);
            if race < best_race || (race == best_race && tok < best_tok) {
                best_race = race;
                best_tok = tok;
            }
        }
        best_tok
    }
}

/// Strictly lossless `CPD` (`arXiv:2612.19421`) block verification for looped LMs (`R=1` shallow
/// draft -> `R=2..3` deep target verify) using exogenous exponential-race noise coupling at `T >= 0.6`.
/// Returns `(accepted_draft_count, bonus_or_corrected_token)`.
pub fn cpd_verify_looped_block_exact(
    draft_tokens: &[u32],
    target_full_probs: &[&[(u32, f32)]],
    base_pos: usize,
    tape: CpdExogenousTape,
    temperature: f32,
) -> Result<(usize, u32)> {
    assert_lossless_stochastic_temp(temperature)?;
    let n = draft_tokens.len();
    ensure!(target_full_probs.len() == n + 1, "CPD verify expects n + 1 target distributions");
    let mut acc = 0usize;
    for i in 0..n {
        let sampled = tape.sample(target_full_probs[i], base_pos + i);
        if sampled == draft_tokens[i] {
            acc += 1;
        } else {
            return Ok((acc, sampled));
        }
    }
    let bonus = tape.sample(target_full_probs[n], base_pos + n);
    Ok((acc, bonus))
}

// ======================================================================================
// 5. `Beyond KV Isolation` (`arXiv:2612.26615`) Per-Tenant / Per-Request Cache Isolation
// ======================================================================================

/// Strict isolation key partitioning speculative suffix retrieval caches and `DNeo` rejection
/// memory per `(tenant_id, request_id)` so cross-tenant text leakage via speculative acceptance
/// side channels (`arXiv:2612.26615`) is structurally impossible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct TenantCacheKey {
    pub tenant_id: u64,
    pub request_id: u64,
}

impl TenantCacheKey {
    pub fn new(tenant_id: u64, request_id: u64) -> Self {
        Self { tenant_id, request_id }
    }
}

#[derive(Debug, Clone)]
struct TenantSpecEntry {
    suffix_history: Vec<u32>,
    rejection_memory: Option<RejectionMemoryRing>,
}

/// Tenant-isolated speculative retrieval & rejection-memory manager (`arXiv:2612.26615`).
///
/// Hard security invariants:
/// - `propose_suffix(key, ...)` reads ONLY `key`'s private history (`0` cross-tenant hits).
/// - `rejection_memory(key)` accesses ONLY `key`'s private `RejectionMemoryRing` (`0` cross-tenant reads).
/// - `evict_tenant(tenant_id)` wipes every request entry belonging to that tenant.
#[derive(Debug, Clone)]
pub struct TenantIsolatedSpecCache {
    suffix_drafter: SuffixDrafter,
    rej_cfg: Option<RejectionMemoryConfig>,
    entries: HashMap<TenantCacheKey, TenantSpecEntry>,
    pub cross_tenant_hits: u64,
}

impl TenantIsolatedSpecCache {
    pub fn new(suffix_drafter: SuffixDrafter, rej_cfg: Option<RejectionMemoryConfig>) -> Self {
        Self {
            suffix_drafter,
            rej_cfg,
            entries: HashMap::new(),
            cross_tenant_hits: 0,
        }
    }

    pub fn append_history(&mut self, key: TenantCacheKey, tokens: &[u32]) -> Result<()> {
        let entry = self.get_or_create(key)?;
        entry.suffix_history.extend_from_slice(tokens);
        Ok(())
    }

    /// Suffix n-gram proposal strictly scoped to `key`'s own private history (`0` cross-tenant visibility).
    pub fn propose_suffix(&self, key: TenantCacheKey, last_tok: u32, max_draft: usize) -> (Vec<u32>, usize) {
        let Some(entry) = self.entries.get(&key) else {
            return (Vec::new(), 0);
        };
        self.suffix_drafter.propose_with_last(&entry.suffix_history, last_tok, max_draft)
    }

    pub fn record_rejection(
        &mut self,
        key: TenantCacheKey,
        token_id: u32,
        position_id: usize,
        k_per_layer: Vec<Vec<f32>>,
        v_per_layer: Vec<Vec<f32>>,
    ) -> Result<()> {
        let entry = self.get_or_create(key)?;
        let Some(ring) = entry.rejection_memory.as_mut() else {
            bail!("rejection memory disabled on TenantIsolatedSpecCache");
        };
        ring.record_rejection(token_id, position_id, k_per_layer, v_per_layer)
    }

    pub fn rejection_memory(&self, key: TenantCacheKey) -> Option<&RejectionMemoryRing> {
        self.entries.get(&key).and_then(|e| e.rejection_memory.as_ref())
    }

    pub fn rejection_memory_mut(&mut self, key: TenantCacheKey) -> Option<&mut RejectionMemoryRing> {
        self.entries.get_mut(&key).and_then(|e| e.rejection_memory.as_mut())
    }

    pub fn evict_request(&mut self, key: TenantCacheKey) -> bool {
        self.entries.remove(&key).is_some()
    }

    pub fn evict_tenant(&mut self, tenant_id: u64) -> usize {
        let before = self.entries.len();
        self.entries.retain(|k, _| k.tenant_id != tenant_id);
        before - self.entries.len()
    }

    pub fn active_keys(&self) -> usize {
        self.entries.len()
    }

    fn get_or_create(&mut self, key: TenantCacheKey) -> Result<&mut TenantSpecEntry> {
        if !self.entries.contains_key(&key) {
            let ring = match self.rej_cfg {
                Some(cfg) if cfg.enabled => Some(RejectionMemoryRing::new(cfg)?),
                _ => None,
            };
            self.entries.insert(
                key,
                TenantSpecEntry { suffix_history: Vec::new(), rejection_memory: ring },
            );
        }
        Ok(self.entries.get_mut(&key).expect("just inserted"))
    }
}

/// External multi-tenant response sanitizer (`arXiv:2612.26615`, *Beyond KV Isolation*):
/// strips raw speculative acceptance counters from external JSON payloads so adversaries cannot
/// infer cross-tenant prompt contents via acceptance-count timing/counter side channels.
pub fn redact_external_spec_telemetry(payload: &mut Value) {
    const SENSITIVE_KEYS: &[&str] = &[
        "accepted_tokens",
        "draft_tokens",
        "acceptance_rate",
        "mean_accepted",
        "tau",
        "rejection_count",
        "spec_cache_hits",
        "suffix_match_len",
    ];
    match payload {
        Value::Object(map) => {
            for k in SENSITIVE_KEYS {
                map.remove(*k);
            }
            for v in map.values_mut() {
                redact_external_spec_telemetry(v);
            }
        }
        Value::Array(arr) => {
            for v in arr {
                redact_external_spec_telemetry(v);
            }
        }
        _ => {}
    }
}

// ======================================================================================
// 6. Mandatory Real-EOS Free-Running Benchmark Mode (`2612.19754`) & Hard Rejections
// ======================================================================================

/// Hard-rejection & official benchmark policy guard (`T_SD9`, Brief 15):
/// - **NEVER** allows `LuckySpec` (`2612.19204`) or `MoE-Spec` (`2602.16052`) verifier routing mutation.
/// - **NEVER** allows unverified `Grammar-as-a-Drafter` (`2611.28349`) target-bypass acceptance.
/// - **NEVER** allows greedy (`T=0`) or sub-`0.6` decoding on Qwen4/Hua-35B (Hard Rule 2).
/// - **NEVER** allows `ignore_eos = true` in official real-EOS throughput gates (`2612.19754`).
/// - **NEVER** allows lossy `MZE` (`dflash2_mze`) or relaxed `delta > 0` verification in strict gates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StrictSpecPolicy {
    pub enforce_real_eos: bool,
    pub block_lossy_mze: bool,
    pub tenant_isolation_required: bool,
}

impl Default for StrictSpecPolicy {
    fn default() -> Self {
        Self {
            enforce_real_eos: true,
            block_lossy_mze: true,
            tenant_isolation_required: true,
        }
    }
}

impl StrictSpecPolicy {
    /// Validate a requested speculative arm & runtime flags before execution.
    pub fn validate_request(
        &self,
        arm: &str,
        temperature: f32,
        ignore_eos: bool,
        allow_verifier_routing_mutation: bool,
        allow_unverified_grammar_bypass: bool,
    ) -> Result<()> {
        ensure!(
            temperature.is_finite() && temperature >= DFLASH2_MIN_TEMPERATURE,
            "Hard Rule 2: greedy/sub-0.6 temperature forbidden on Qwen4/Hua-35B (got {temperature}; minimum is {DFLASH2_MIN_TEMPERATURE}, official default 1.0)"
        );
        ensure!(
            !allow_verifier_routing_mutation,
            "Brief 15 hard rejection: LuckySpec / MoE-Spec verifier expert-routing mutation is strictly forbidden (breaks exact T=1.0 target equivalence)"
        );
        ensure!(
            !allow_unverified_grammar_bypass,
            "Brief 15 hard rejection: unverified Grammar-as-a-Drafter target-bypass commit is strictly forbidden (only grammar-constrained draft proposals passing exact target verify are permitted)"
        );
        if self.enforce_real_eos {
            ensure!(
                !ignore_eos,
                "Brief 15 (arXiv:2612.19754, When Step-Level Gains Vanish): ignore_eos=true is forbidden in official real-EOS benchmark gates"
            );
        }
        let lower = arm.to_ascii_lowercase();
        if lower.contains("luckyspec")
            || lower.contains("moe_spec")
            || lower.contains("moespec")
            || lower.contains("coprune")
        {
            bail!("Brief 15 hard rejection: arm {arm:?} mutates verifier MoE routing (LuckySpec/MoE-Spec banned)");
        }
        if lower.contains("grammar_bypass")
            || lower.contains("grammar_drafter_unverified")
            || lower.contains("grammar_accept")
        {
            bail!("Brief 15 hard rejection: arm {arm:?} bypasses target verification for grammar tokens (banned)");
        }
        if self.block_lossy_mze && (lower == "dflash2_mze" || lower.ends_with("_mze")) {
            bail!(
                "Brief 15 strict lossless gate: lossy arm {arm:?} (MZE) is blocked; use exact lossless `dflash2_zero_entropy`, `jetflash`, `hyperspec`, or `hyperspec_v2`"
            );
        }
        Ok(())
    }
}

/// Mission #40 (upgraded from Mission #35/#36): Lossless Wald-MLE adaptive depth controller for
/// single-graph sampled MTP (`mtp_adaptive`).
///
/// Chooses draft horizon `K in [min_k, max_k]` (default `4..=6`, start `5`) per round using
/// strictly lossless signals that NEVER alter target verification probabilities:
/// 1. **K-invariant Wald geometric per-token survival MLE (`observe_round`)**:
///    Every speculative verification round observes `trials = min(acc + 1, eff_k)` Bernoulli trials
///    with `acc` successes (`E[acc] / E[trials] == alpha` identically across every `K`, avoiding
///    M35/M36's `acc / eff_k` bias that penalized larger `K`). Smoothed `ema_acc / ema_trials`
///    ramps `cur_k` up to `max_k = 6` on high-acceptance spans (`>= 0.77` or full accept `acc == eff_k`)
///    and steps down to `min_k = 4` only on genuinely low-acceptance spans (`<= 0.64`).
/// 2. **Opt-in pre-verify confidence pruning (`prune_draft_k`)**: disabled by default at official
///    `T=1.0` (`top1_stop_thresh = 0.0`, `cum_prob_stop_thresh = 0.0`) so `mtp_adaptive` avoids
///    paying `fetch_probs` D2H overhead AND never discards already-drafted `T=1.0` tokens whose
///    cumulative top-1 product is naturally low even when stochastic acceptance is `~0.75`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MtpAdaptiveConfig {
    pub min_k: usize,
    pub max_k: usize,
    pub start_k: usize,
    pub top1_stop_thresh: f32,
    pub cum_prob_stop_thresh: f32,
    pub ema_alpha: f32,
    pub step_up_thresh: f32,
    pub step_down_thresh: f32,
}

impl Default for MtpAdaptiveConfig {
    fn default() -> Self {
        Self {
            min_k: 4,
            max_k: 6,
            start_k: 5,
            top1_stop_thresh: 0.0,
            cum_prob_stop_thresh: 0.0,
            ema_alpha: 0.25,
            step_up_thresh: 0.77,
            step_down_thresh: 0.64,
        }
    }
}

impl MtpAdaptiveConfig {
    /// Batch-aware default `MtpAdaptiveConfig` tuned on live RTX 5090 `v26` telemetry:
    /// - `B <= 1`: preserves M40 single-stream winner (`[4..=6], start=5`, `415.62/401.05 Real-EOS`).
    /// - `B == 2`: `[2..=4], start=3` (`T=6..10`), matching M40's `646.70 agg` `K=3` sweet spot and
    ///   preventing `T=14` verify cliff regressions.
    /// - `B == 3..=4`: `[2..=3], start=3` (`T=12..16`), keeping total verify rows safely inside
    ///   `fp8_scaled_topk_max_rows=24` and below the `T>=20` MoE/GDN verify cliff.
    /// - `B >= 5`: `[1..=2], start=2` (`T=10..24`), keeping high-concurrency verify latency flat.
    pub fn for_batch(batch_size: usize, max_k_cap: usize) -> Self {
        let cap = max_k_cap.clamp(1, 8);
        let mut cfg = match batch_size {
            0 | 1 => Self::default(),
            2 => Self {
                min_k: 2,
                max_k: 4,
                start_k: 3,
                top1_stop_thresh: 0.0,
                cum_prob_stop_thresh: 0.0,
                ema_alpha: 0.25,
                step_up_thresh: 0.80,
                step_down_thresh: 0.58,
            },
            3 | 4 => Self {
                min_k: 2,
                max_k: 4,
                start_k: 3,
                top1_stop_thresh: 0.0,
                cum_prob_stop_thresh: 0.0,
                ema_alpha: 0.25,
                step_up_thresh: 0.78,
                step_down_thresh: 0.52,
            },
            _ => Self {
                min_k: 1,
                max_k: 2,
                start_k: 2,
                top1_stop_thresh: 0.0,
                cum_prob_stop_thresh: 0.0,
                ema_alpha: 0.25,
                step_up_thresh: 0.85,
                step_down_thresh: 0.55,
            },
        };
        cfg.max_k = cfg.max_k.clamp(1, cap);
        cfg.min_k = cfg.min_k.clamp(1, cfg.max_k);
        cfg.start_k = cfg.start_k.clamp(cfg.min_k, cfg.max_k);
        cfg
    }

    pub fn from_env(max_k_cap: usize) -> Self {
        Self::for_batch_env(1, max_k_cap)
    }

    pub fn for_batch_env(batch_size: usize, max_k_cap: usize) -> Self {
        let mut cfg = Self::for_batch(batch_size, max_k_cap);
        let cap = max_k_cap.clamp(1, 8);
        cfg.max_k = std::env::var("ZINFER_MTP_ADAPTIVE_MAX_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(cfg.max_k)
            .clamp(1, cap);
        cfg.min_k = std::env::var("ZINFER_MTP_ADAPTIVE_MIN_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(cfg.min_k)
            .clamp(1, cfg.max_k);
        cfg.start_k = std::env::var("ZINFER_MTP_ADAPTIVE_START_K")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(cfg.start_k)
            .clamp(cfg.min_k, cfg.max_k);
        if let Some(v) = std::env::var("ZINFER_MTP_ADAPTIVE_TOP1_THRESH")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
        {
            cfg.top1_stop_thresh = v;
        }
        if let Some(v) = std::env::var("ZINFER_MTP_ADAPTIVE_CUM_THRESH")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0)
        {
            cfg.cum_prob_stop_thresh = v;
        }
        if let Some(v) = std::env::var("ZINFER_MTP_ADAPTIVE_UP_THRESH")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        {
            cfg.step_up_thresh = v;
        }
        if let Some(v) = std::env::var("ZINFER_MTP_ADAPTIVE_DOWN_THRESH")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0 && *v < cfg.step_up_thresh)
        {
            cfg.step_down_thresh = v;
        }
        cfg
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpAdaptiveController {
    pub cfg: MtpAdaptiveConfig,
    pub cur_k: usize,
    pub ema_acc: f32,
    pub ema_trials: f32,
    pub ema_acc_rate: f32,
    pub rounds: usize,
    pub pruned_steps_total: usize,
}

impl MtpAdaptiveController {
    pub fn new(mut cfg: MtpAdaptiveConfig) -> Self {
        cfg.max_k = cfg.max_k.max(1);
        cfg.min_k = cfg.min_k.clamp(1, cfg.max_k);
        cfg.start_k = cfg.start_k.clamp(cfg.min_k, cfg.max_k);
        // Seed prior with 4.0 effective geometric trials at alpha0 = 0.72 (neutral center of the
        // `[0.64, 0.77]` hysteresis band) so round-1 noise neither prematurely jumps nor collapses `cur_k`.
        let init_trials = 4.0f32;
        let init_alpha = 0.72f32;
        Self {
            cfg,
            cur_k: cfg.start_k,
            ema_acc: init_alpha * init_trials,
            ema_trials: init_trials,
            ema_acc_rate: init_alpha,
            rounds: 0,
            pruned_steps_total: 0,
        }
    }

    pub fn from_env(max_k_cap: usize) -> Self {
        Self::new(MtpAdaptiveConfig::from_env(max_k_cap))
    }

    pub fn for_batch_env(batch_size: usize, max_k_cap: usize) -> Self {
        Self::new(MtpAdaptiveConfig::for_batch_env(batch_size, max_k_cap))
    }

    /// Harmonize per-stream `want_ks` into a single uniform lockstep draft length for `B >= 2`
    /// GPU-batched verification using the upper-median (`sorted[n / 2]`, clamped to `[1, max_k]`).
    /// Prevents a single low-acceptance outlier stream (`[3, 3, 3, 2]`) from collapsing the whole
    /// batch to `K=2` while keeping CUDA Graph cache shapes bounded to `<= 2..3` uniform shapes.
    pub fn harmonize_batch_k(want_ks: &[usize], max_k: usize) -> usize {
        let cap = max_k.max(1);
        let n = want_ks.len();
        if n == 0 {
            return 1;
        }
        if n <= 16 {
            let mut buf = [0usize; 16];
            buf[..n].copy_from_slice(want_ks);
            buf[..n].sort_unstable();
            buf[n / 2].clamp(1, cap)
        } else {
            let mut v = want_ks.to_vec();
            v.sort_unstable();
            v[n / 2].clamp(1, cap)
        }
    }

    /// True only when opt-in confidence pruning is enabled (`top1_stop_thresh > 0 || cum_prob_stop_thresh > 0`).
    /// When false, single-stream MTP drafting skips the `fetch_probs` D2H copy completely.
    #[inline]
    pub fn needs_draft_probs(&self) -> bool {
        self.cfg.top1_stop_thresh > 0.0 || self.cfg.cum_prob_stop_thresh > 0.0
    }

    /// Current draft length `K` to request from the single-graph MTP drafter.
    pub fn next_draft_k(&self, remaining_budget: usize) -> usize {
        self.cur_k.min(remaining_budget.max(1)).min(self.cfg.max_k).max(1)
    }

    /// Strictly lossless pre-verify prefix pruning using only draft-side top-1 probabilities.
    /// Returns `eff_k in [min(min_k, n), n]` so verification only evaluates high-value tail steps.
    pub fn prune_draft_k(&mut self, top1_probs: &[f32]) -> usize {
        let n = top1_probs.len();
        if n <= 1 || !self.needs_draft_probs() {
            return n;
        }
        let floor_k = self.cfg.min_k.min(n);
        let mut cum = 1.0f32;
        let mut keep = 0usize;
        for (j, &p_raw) in top1_probs.iter().enumerate() {
            let p = if p_raw.is_finite() { p_raw.clamp(0.0, 1.0) } else { 0.0 };
            cum *= p;
            if j >= floor_k && (p < self.cfg.top1_stop_thresh || cum < self.cfg.cum_prob_stop_thresh) {
                break;
            }
            keep = j + 1;
        }
        let eff_k = keep.max(floor_k).min(n);
        self.pruned_steps_total += n.saturating_sub(eff_k);
        eff_k
    }

    /// Update K-invariant Wald geometric acceptance MLE (`trials = min(acc + 1, eff_k)`) and
    /// return next round's `cur_k`.
    pub fn observe_round(&mut self, eff_k: usize, acc: usize) -> usize {
        let ek = eff_k.max(1);
        let a = acc.min(ek);
        let trials = (a + 1).min(ek) as f32;
        let w = self.cfg.ema_alpha.clamp(0.05, 0.50);
        self.ema_acc = (1.0 - w) * self.ema_acc + w * (a as f32);
        self.ema_trials = (1.0 - w) * self.ema_trials + w * trials;
        self.ema_acc_rate = (self.ema_acc / self.ema_trials.max(1e-4)).clamp(0.0, 1.0);
        self.rounds += 1;
        if a >= ek || self.ema_acc_rate >= self.cfg.step_up_thresh {
            self.cur_k = (self.cur_k + 1).min(self.cfg.max_k);
        } else if self.ema_acc_rate <= self.cfg.step_down_thresh && a + 1 < ek {
            self.cur_k = self.cur_k.saturating_sub(1).max(self.cfg.min_k);
        }
        self.cur_k
    }
}

/// Real-EOS free-running benchmark aggregate (`arXiv:2612.19754`): captures true wall-clock task
/// completion (`prefill_ms + decode_ms`) and real-EOS throughput so step-level microbenchmarks
/// can never mask EOS/length regressions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RealEosBenchSummary {
    pub arm: String,
    pub ignore_eos: bool,
    pub prompts_total: usize,
    pub prompts_completed_eos: usize,
    pub total_decode_tokens: usize,
    pub total_prefill_ms: f64,
    pub total_decode_ms: f64,
    pub total_wall_clock_ms: f64,
    pub decode_tok_s: f64,
    pub real_eos_wall_tok_s: f64,
    pub unclosed_think_count: usize,
}

impl RealEosBenchSummary {
    pub fn from_trajectories(
        arm: &str,
        trajectories: &[(usize, bool, f64, f64, bool)], // (decode_toks, eos_stopped, prefill_ms, decode_ms, unclosed_think)
    ) -> Self {
        let prompts_total = trajectories.len();
        let mut prompts_completed_eos = 0usize;
        let mut total_decode_tokens = 0usize;
        let mut total_prefill_ms = 0.0f64;
        let mut total_decode_ms = 0.0f64;
        let mut unclosed_think_count = 0usize;
        for &(toks, eos_hit, p_ms, d_ms, unclosed) in trajectories {
            total_decode_tokens += toks;
            if eos_hit {
                prompts_completed_eos += 1;
            }
            total_prefill_ms += p_ms;
            total_decode_ms += d_ms;
            if unclosed {
                unclosed_think_count += 1;
            }
        }
        let total_wall_clock_ms = total_prefill_ms + total_decode_ms;
        let decode_tok_s = if total_decode_ms > 0.0 {
            total_decode_tokens as f64 / (total_decode_ms * 1e-3)
        } else {
            0.0
        };
        let real_eos_wall_tok_s = if total_wall_clock_ms > 0.0 {
            total_decode_tokens as f64 / (total_wall_clock_ms * 1e-3)
        } else {
            0.0
        };
        Self {
            arm: arm.to_string(),
            ignore_eos: false,
            prompts_total,
            prompts_completed_eos,
            total_decode_tokens,
            total_prefill_ms,
            total_decode_ms,
            total_wall_clock_ms,
            decode_tok_s,
            real_eos_wall_tok_s,
            unclosed_think_count,
        }
    }
}

/// Precision tier for Qwen4-35B-A3B dense trunk + `lm_head` weights (`40L` = `30` GDN + `10` QSA).
/// Routed MoE experts are always NVFP4 (`1,769,484 B` / expert, `40L x 256E = 18.120 GB`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseWeightPrecision {
    /// Current default (`ZINFER_DENSE_FP8=0`, `ZINFER_FP8_LM_HEAD=0`): `4.595 GB` dense+head.
    Bf16,
    /// FP8 E4M3 dense trunk + FP8 `lm_head`: `2.490 GB` (`-45.8%`).
    Fp8,
    /// NVFP4 (`4.5 bpp`) dense trunk + NVFP4 `lm_head`: `1.645 GB` (`-64.2%`).
    Nvfp4,
}

/// Exact P3.2 single-stream vs batch-verify HBM bandwidth & roofline model for
/// `Qwen4-35B-A3B-NVFP4` (`40L`, `E=256`, `top_k=8`, `V=248,320`) on RTX 5090 (`1,792 GB/s`).
#[derive(Debug, Clone, Copy)]
pub struct Qwen4SpecBandwidthModel;

impl Qwen4SpecBandwidthModel {
    pub const NUM_LAYERS: usize = 40;
    pub const NUM_EXPERTS: usize = 256;
    pub const TOP_K: usize = 8;
    /// Exact single routed NVFP4 expert (`gate_up` + `down` qweight + E4M3 scales + F32 scale2).
    pub const SINGLE_NVFP4_EXPERT_BYTES: u64 = 1_769_484;
    /// Exact BF16 dense trunk (GDN + QSA + HC + shared experts + routers, excl. `lm_head`).
    pub const DENSE_TRUNK_BF16_BYTES: u64 = 3_577_729_536;
    /// Exact BF16 `lm_head` (`[248320, 2048] x 2 B`).
    pub const LM_HEAD_BF16_BYTES: u64 = 1_017_118_720;
    pub const DENSE_TRUNK_FP8_BYTES: u64 = 1_981_750_784;
    pub const LM_HEAD_FP8_BYTES: u64 = 508_559_360;
    pub const DENSE_TRUNK_NVFP4_BYTES: u64 = 1_359_029_248;
    pub const LM_HEAD_NVFP4_BYTES: u64 = 286_064_640;
    /// `30` GDN layers x `32` V-heads x `128x128` BF16 state read + write (`62.91 MB`).
    pub const GDN_STATE_RW_BF16_BYTES: u64 = 62_914_560;
    pub const RTX5090_PEAK_GB_S: f64 = 1792.0;
    pub const RTX5090_SUSTAINED_EFF: f64 = 0.78;

    #[inline]
    pub const fn dense_and_head_bytes(prec: DenseWeightPrecision) -> u64 {
        match prec {
            DenseWeightPrecision::Bf16 => Self::DENSE_TRUNK_BF16_BYTES + Self::LM_HEAD_BF16_BYTES,
            DenseWeightPrecision::Fp8 => Self::DENSE_TRUNK_FP8_BYTES + Self::LM_HEAD_FP8_BYTES,
            DenseWeightPrecision::Nvfp4 => Self::DENSE_TRUNK_NVFP4_BYTES + Self::LM_HEAD_NVFP4_BYTES,
        }
    }

    /// Expected distinct routed experts touched per layer across `t` tokens in one verify pass.
    /// `locality_factor = 1.0` gives exact i.i.d. coupon-collector `E * (1 - ((E-k)/E)^t)`;
    /// `locality_factor ~ 0.72` captures real autoregressive temporal expert reuse for `t > 1`.
    pub fn expected_unique_experts(t: usize, locality_factor: f64) -> f64 {
        let t = t.max(1);
        let e = Self::NUM_EXPERTS as f64;
        let k = Self::TOP_K as f64;
        if t == 1 {
            return k;
        }
        let iid = e * (1.0 - ((e - k) / e).powi(t as i32));
        (iid * locality_factor.clamp(0.25, 1.0)).clamp(k, e)
    }

    /// Exact active routed NVFP4 expert bytes read across all 40 layers for a verify pass of `t` tokens.
    pub fn routed_expert_bytes(t: usize, locality_factor: f64) -> f64 {
        Self::expected_unique_experts(t, locality_factor)
            * (Self::NUM_LAYERS as f64)
            * (Self::SINGLE_NVFP4_EXPERT_BYTES as f64)
    }

    /// Total active HBM bytes (dense trunk + `lm_head` + routed NVFP4 experts + GDN state R+W)
    /// for one target forward pass verifying `t` tokens (`t = 1` for single-stream decode, `t = K + 1` for verify).
    pub fn verify_bytes(t: usize, prec: DenseWeightPrecision, locality_factor: f64) -> f64 {
        (Self::dense_and_head_bytes(prec) + Self::GDN_STATE_RW_BF16_BYTES) as f64
            + Self::routed_expert_bytes(t, locality_factor)
    }

    /// Hardware HBM-bandwidth verify latency floor in milliseconds (`eff = 1.0` peak, `0.78` sustained).
    pub fn verify_floor_ms(t: usize, prec: DenseWeightPrecision, locality_factor: f64, eff: f64) -> f64 {
        let bytes_gb = Self::verify_bytes(t, prec, locality_factor) * 1e-9;
        let bw_gb_s = Self::RTX5090_PEAK_GB_S * eff.clamp(0.1, 1.0);
        (bytes_gb / bw_gb_s) * 1e3
    }

    /// Projected single-stream speculative decode throughput (`tok/s`) given mean emitted tokens/round `tau`
    /// (`tau = 1 + mean_accepted_drafts`), drafter latency `draft_ms`, and commit/overhead `commit_ms`.
    pub fn projected_tok_s(
        t: usize,
        tau: f64,
        draft_ms: f64,
        commit_ms: f64,
        prec: DenseWeightPrecision,
        locality_factor: f64,
        eff: f64,
    ) -> f64 {
        let round_ms = Self::verify_floor_ms(t, prec, locality_factor, eff) + draft_ms + commit_ms;
        if round_ms <= 0.0 {
            0.0
        } else {
            tau / (round_ms * 1e-3)
        }
    }
}

