//! `Hua-HyperSpec` (`05c_2026_specdec_sota_hua_hyperspec.md` & `LOOPMAX_DNEO_DSPINE_AUDIT.md`):
//! Unified lossless speculative decoding runtime stacking:
//!   1. **`LoopMax` (`arXiv:2612.11533`) Two-Stage Looped Verification + `<120 MB` Profile A Self-Drafter:**
//!      - `R = 1` shallow early-loop pre-check inside `LoopRes-v2`: if `>= 8` drafted tokens match at `R = 1`,
//!        extend draft immediately before paying full `R = 2..3` depth, sharing final-loop KV.
//!      - **HARD RULE 2 ENFORCED:** NEVER ships the greedy-only SGLang plugin path (`loopmax/sglang`).
//!        Ports ONLY the lossless stochastic path (`loopmax/inference/sampling.py::decide_block` +
//!        `verify_sampled_draft`) AND couples it with exact `Zero Entropy` (`arXiv:2612.25280`)
//!        Gumbel-Max tape at `T = 1.0, top_p = 0.95, top_k = 20` (`T >= 0.6` floor).
//!      - Profile A `<120 MB` `CopiedAttention` shared-backbone self-drafter loader (`--spec-mode loopmax`)
//!        for 12/16 GB poor-hardware recipes (borrows frozen FFN/MoE, embeddings, norms, `lm_head`, and final-loop KV).
//!   2. **`DNeo` (`arXiv:2611.21925`) Shared-Layer MoFA (`router_layers = 1`) + KV-Only Rejection Memory:**
//!      - Single learned convex mixture over tapped target features (`PreAttnHcMixed` + `MTP` + `GDN`),
//!        zero coordinate mixing.
//!      - `rejection_memory_kv_only = true` ring buffer feeding rejected draft K/V directly into draft
//!        attention with **ZERO MLP FLOPs** so `T = 1.0` drafting stops re-proposing dead tokens.
//!   3. **`DSpine` (`arXiv:2609.36173`) `selected_prefix_bridge` (`rank = 256`, `<25 MB`, `parent_indices`-masked):**
//!      - Depth-wise gated parent->child injection across all 5 drafter layers sharing `DFlash-2`
//!        `candidate_selector` codebooks with strict `parent_indices[node]` masking (ZERO sibling leak!).

use crate::model::spec_drafter::{DFLASH2_MIN_TEMPERATURE, ze_sample_distribution};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

// ======================================================================================
// 1. LoopMax (`arXiv:2612.11533`) Two-Stage Looped Verification + `<120 MB` Profile A
// ======================================================================================

/// Canonical `LoopMax` draft block width (`loopmax/inference/generate.py::BLOCK_SIZE`).
pub const LOOPMAX_BLOCK_SIZE: usize = 16;
/// Canonical `LoopMax` `R = 1` shallow pre-check match threshold (`MIN_MATCH = 8`).
pub const LOOPMAX_MIN_MATCH: usize = 8;
/// Hard Profile A poor-hardware VRAM cap (`120 MB` = `120 * 1024 * 1024` bytes) for `CopiedAttention`.
pub const LOOPMAX_PROFILE_A_MAX_BYTES: usize = 120 * 1024 * 1024;
/// Hard `DSpine` `selected_prefix_bridge` incremental footprint cap (`25 MB`).
pub const DSPINE_MAX_OVERHEAD_BYTES: usize = 25 * 1024 * 1024;

/// Enforce workspace Hard Rule 2: NEVER allow greedy (`T = 0`) or sub-`0.6` decoding on Qwen4/Hua-35B.
#[inline]
pub fn assert_lossless_stochastic_temp(temperature: f32) -> Result<()> {
    ensure!(
        temperature.is_finite() && temperature >= DFLASH2_MIN_TEMPERATURE,
        "Hua-HyperSpec / LoopMax forbids greedy or sub-{} decoding (got temperature={}); use official T=1.0 (thinking ON) or T=0.7 (thinking OFF)",
        DFLASH2_MIN_TEMPERATURE,
        temperature
    );
    Ok(())
}

/// Configuration for `LoopMax` (`arXiv:2612.11533`) two-stage looped verification inside `LoopRes-v2`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoopMaxTwoStageConfig {
    /// Draft block size per shallow stage (default `16`, matching `LoopMax::BLOCK_SIZE`).
    pub block_size: usize,
    /// Minimum `R = 1` shallow matches required to extend the draft before `R = 2..3` full verify (default `8`).
    pub min_match: usize,
    /// Maximum number of consecutive shallow blocks stitched into one full-depth `R = 2..3` verify pass.
    pub max_extend_blocks: usize,
    /// Share final-loop KV cache across loops (matches `FlashLoop` `Preview-P1` / `ShareBase`).
    pub share_final_loop_kv: bool,
    /// Couple `LoopMax` two-stage verify with exact `Zero Entropy` (`arXiv:2612.25280`) Gumbel-Max tape.
    pub use_zero_entropy: bool,
}

impl Default for LoopMaxTwoStageConfig {
    fn default() -> Self {
        Self {
            block_size: LOOPMAX_BLOCK_SIZE,
            min_match: LOOPMAX_MIN_MATCH,
            max_extend_blocks: 4,
            share_final_loop_kv: true,
            use_zero_entropy: true,
        }
    }
}

impl LoopMaxTwoStageConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.block_size >= 2, "LoopMax block_size must be >= 2 (got {})", self.block_size);
        ensure!(
            self.min_match >= 1 && self.min_match < self.block_size,
            "LoopMax min_match ({}) must be in 1..{}",
            self.min_match,
            self.block_size
        );
        ensure!(
            self.max_extend_blocks >= 1 && self.max_extend_blocks <= 8,
            "LoopMax max_extend_blocks ({}) must be in 1..=8",
            self.max_extend_blocks
        );
        Ok(())
    }
}

/// Decision returned by `R = 1` shallow early-loop pre-check for one draft block.
#[derive(Debug, Clone, PartialEq)]
pub struct LoopMaxBlockDecision {
    /// Number of drafted tokens retained from this block (`<= draft_ids.len()`).
    pub kept: usize,
    /// Number of contiguous prefix tokens verified at `R = 1` shallow depth.
    pub shallow_matched: usize,
    /// True iff `>= min_match` tokens matched at `R = 1` and the caller should extend the draft
    /// immediately before paying full `R = 2..3` depth.
    pub should_extend: bool,
    /// Effective proposal distributions `[kept]` (or `[kept + 1]` when `extra.is_some()`) to pass
    /// into full-depth `R = 2..3` verification so the final verify remains 100% lossless!
    pub effective_laws: Vec<Vec<(u32, f32)>>,
    /// Optional `R = 1` correction or bonus token that seeds the next extended draft block.
    pub extra_token: Option<u32>,
}

#[inline]
fn lookup_prob(dist: &[(u32, f32)], tok: u32) -> f32 {
    dist.iter().find_map(|&(id, p)| (id == tok).then_some(p)).unwrap_or(0.0)
}

fn sample_sparse_dist(dist: &[(u32, f32)], u: f32) -> Result<u32> {
    ensure!(!dist.is_empty(), "cannot sample from empty sparse distribution");
    let total: f32 = dist.iter().map(|&(_, p)| p.max(0.0)).sum();
    ensure!(total > 0.0 && total.is_finite(), "non-positive sparse distribution mass {total}");
    let target = u.clamp(0.0, 1.0 - f32::EPSILON) * total;
    let mut cdf = 0.0_f32;
    for &(id, p) in dist {
        cdf += p.max(0.0);
        if target < cdf {
            return Ok(id);
        }
    }
    Ok(dist.last().unwrap().0)
}

fn sample_sparse_residual(target: &[(u32, f32)], draft: &[(u32, f32)], u: f32) -> Result<u32> {
    let mut resid: Vec<(u32, f32)> = Vec::with_capacity(target.len());
    let mut sum = 0.0_f32;
    for &(id, p) in target {
        let q = lookup_prob(draft, id);
        let r = (p - q).max(0.0);
        if r > 0.0 {
            resid.push((id, r));
            sum += r;
        }
    }
    if sum <= 1e-12 {
        return sample_sparse_dist(target, u);
    }
    sample_sparse_dist(&resid, u)
}

/// Exact lossless stochastic port of `loopmax/inference/sampling.py::decide_block` (`arXiv:2612.11533`).
///
/// - **Hard Rule 2:** Rejects greedy or `< 0.6` temperatures.
/// - **Statistical invariance:** The prefix gate inspects ONLY the first `threshold` tokens using
///   independent `gate_uniforms`. If the gate fails, the entire block passes unchanged with its
///   original proposal law `draft_dists` to full `R = 2..3` verification. If the gate passes
///   (`>= threshold` shallow matches), suffix positions `threshold..n` are tested against `R = 1`
///   shallow distributions using `main_uniforms`, updating their effective proposal laws to
///   `shallow_dists` so final `R = 2..3` verification (`loopmax_verify_window_stochastic`) remains
///   **100% lossless**!
#[allow(clippy::too_many_arguments)]
pub fn loopmax_decide_block_stochastic(
    draft_ids: &[u32],
    draft_dists: &[&[(u32, f32)]],
    shallow_dists: &[&[(u32, f32)]],
    eos_token_id: Option<u32>,
    threshold: usize,
    allow_bonus: bool,
    temperature: f32,
    gate_uniforms: &[f32],
    main_uniforms: &[f32],
) -> Result<LoopMaxBlockDecision> {
    assert_lossless_stochastic_temp(temperature)?;
    let n = draft_ids.len();
    ensure!(draft_dists.len() == n, "draft_dists len {} != draft_ids len {n}", draft_dists.len());
    ensure!(
        shallow_dists.len() == n + 1,
        "shallow_dists len {} must equal n + 1 ({})",
        shallow_dists.len(),
        n + 1
    );
    if n <= threshold {
        return Ok(LoopMaxBlockDecision {
            kept: n,
            shallow_matched: 0,
            should_extend: false,
            effective_laws: draft_dists.iter().map(|d| d.to_vec()).collect(),
            extra_token: None,
        });
    }
    ensure!(gate_uniforms.len() >= threshold, "need >= {threshold} gate_uniforms");
    ensure!(main_uniforms.len() >= n + 1, "need >= {} main_uniforms", n + 1);

    if let Some(eos) = eos_token_id {
        for (i, &tok) in draft_ids[..threshold].iter().enumerate() {
            if tok == eos {
                return Ok(LoopMaxBlockDecision {
                    kept: i + 1,
                    shallow_matched: i + 1,
                    should_extend: false,
                    effective_laws: draft_dists[..=i].iter().map(|d| d.to_vec()).collect(),
                    extra_token: None,
                });
            }
        }
    }

    // Prefix gate: checks ONLY positions `0..threshold` with independent `gate_uniforms`.
    for i in 0..threshold {
        let tok = draft_ids[i];
        let q = lookup_prob(draft_dists[i], tok);
        ensure!(q > 0.0, "draft token {tok} at pos {i} has zero proposal probability");
        let s = lookup_prob(shallow_dists[i], tok);
        let ratio = (s / q).min(1.0);
        if !(gate_uniforms[i] < ratio) {
            return Ok(LoopMaxBlockDecision {
                kept: n,
                shallow_matched: i,
                should_extend: false,
                effective_laws: draft_dists.iter().map(|d| d.to_vec()).collect(),
                extra_token: None,
            });
        }
    }

    // Gate passed (`>= threshold` shallow matches)! Walk suffix `threshold..n` with main uniforms.
    let mut laws: Vec<Vec<(u32, f32)>> = Vec::with_capacity(n + 1);
    for d in &draft_dists[..threshold] {
        laws.push(d.to_vec());
    }
    for i in threshold..n {
        let tok = draft_ids[i];
        let q = lookup_prob(draft_dists[i], tok);
        ensure!(q > 0.0, "draft token {tok} at suffix pos {i} has zero proposal probability");
        let s = lookup_prob(shallow_dists[i], tok);
        let ratio = (s / q).min(1.0);
        laws.push(shallow_dists[i].to_vec());
        if !(main_uniforms[i] < ratio) {
            let extra = sample_sparse_residual(shallow_dists[i], draft_dists[i], main_uniforms[n])?;
            let is_eos = eos_token_id == Some(extra);
            return Ok(LoopMaxBlockDecision {
                kept: i,
                shallow_matched: i,
                should_extend: !is_eos,
                effective_laws: laws,
                extra_token: Some(extra),
            });
        }
        if eos_token_id == Some(tok) {
            return Ok(LoopMaxBlockDecision {
                kept: i + 1,
                shallow_matched: i + 1,
                should_extend: false,
                effective_laws: laws,
                extra_token: None,
            });
        }
    }

    if allow_bonus {
        let bonus = sample_sparse_dist(shallow_dists[n], main_uniforms[n])?;
        laws.push(shallow_dists[n].to_vec());
        let is_eos = eos_token_id == Some(bonus);
        Ok(LoopMaxBlockDecision {
            kept: n,
            shallow_matched: n,
            should_extend: !is_eos,
            effective_laws: laws,
            extra_token: Some(bonus),
        })
    } else {
        Ok(LoopMaxBlockDecision {
            kept: n,
            shallow_matched: n,
            should_extend: false,
            effective_laws: laws,
            extra_token: None,
        })
    }
}

/// Exact lossless stochastic port of `loopmax/inference/sampling.py::verify_sampled_draft`.
///
/// Verifies an entire stitched multi-block window `(window_draft_ids, effective_laws)` against
/// ONE full-depth `R = 2..3` target forward `target_full_dists[0..=m]`.
/// Returns `(accepted_prefix_len, next_token)`.
pub fn loopmax_verify_window_stochastic(
    window_draft_ids: &[u32],
    effective_laws: &[&[(u32, f32)]],
    target_full_dists: &[&[(u32, f32)]],
    temperature: f32,
    accept_uniforms: &[f32],
    resid_uniform: f32,
) -> Result<(usize, u32)> {
    assert_lossless_stochastic_temp(temperature)?;
    let m = window_draft_ids.len();
    ensure!(effective_laws.len() == m, "effective_laws len {} != window len {m}", effective_laws.len());
    ensure!(
        target_full_dists.len() == m + 1,
        "target_full_dists len {} must equal window len + 1 ({})",
        target_full_dists.len(),
        m + 1
    );
    ensure!(accept_uniforms.len() >= m, "need >= {m} accept_uniforms");
    if m == 0 {
        return Ok((0, sample_sparse_dist(target_full_dists[0], resid_uniform)?));
    }
    for i in 0..m {
        let tok = window_draft_ids[i];
        let q = lookup_prob(effective_laws[i], tok);
        ensure!(q > 0.0, "window token {tok} at pos {i} has zero proposal probability");
        let p = lookup_prob(target_full_dists[i], tok);
        let ratio = (p / q).min(1.0);
        if !(accept_uniforms[i] < ratio) {
            let corr = sample_sparse_residual(target_full_dists[i], effective_laws[i], resid_uniform)?;
            return Ok((i, corr));
        }
    }
    let bonus = sample_sparse_dist(target_full_dists[m], resid_uniform)?;
    Ok((m, bonus))
}

/// `LoopMax` `R = 1` shallow early-loop pre-check coupled with exact `Zero Entropy`
/// (`arXiv:2612.25280`) SplitMix64 Gumbel-Max tape at `T >= 0.6` (default `T = 1.0`).
///
/// If `>= threshold` (`>= 8`) consecutive drafted tokens match the `R = 1` shallow ZE draws
/// (with no EOS hit), returns `should_extend = true` and the `R = 1` next anchor token so the
/// engine extends the draft immediately before paying full `R = 2..3` depth!
#[allow(clippy::too_many_arguments)]
pub fn loopmax_decide_block_ze(
    draft_ids: &[u32],
    shallow_dists: &[&[(u32, f32)]],
    eos_token_id: Option<u32>,
    threshold: usize,
    allow_bonus: bool,
    temperature: f32,
    ze_seed: u64,
    base_pos: usize,
) -> Result<LoopMaxBlockDecision> {
    assert_lossless_stochastic_temp(temperature)?;
    let n = draft_ids.len();
    ensure!(
        shallow_dists.len() == n + 1,
        "shallow_dists len {} must equal n + 1 ({})",
        shallow_dists.len(),
        n + 1
    );
    let mut matched = 0usize;
    let mut mismatch_corr = None;
    let mut hit_eos = false;
    for i in 0..n {
        let s_tok = ze_sample_distribution(shallow_dists[i], ze_seed, base_pos + i);
        if draft_ids[i] == s_tok {
            matched += 1;
            if eos_token_id == Some(s_tok) {
                hit_eos = true;
                break;
            }
        } else {
            mismatch_corr = Some(s_tok);
            break;
        }
    }
    if matched < threshold || hit_eos {
        return Ok(LoopMaxBlockDecision {
            kept: if hit_eos { matched } else { n },
            shallow_matched: matched,
            should_extend: false,
            effective_laws: Vec::new(),
            extra_token: None,
        });
    }
    let extra = if let Some(corr) = mismatch_corr {
        Some(corr)
    } else if allow_bonus {
        Some(ze_sample_distribution(shallow_dists[n], ze_seed, base_pos + n))
    } else {
        None
    };
    let should_extend = extra.is_some_and(|t| eos_token_id != Some(t));
    Ok(LoopMaxBlockDecision {
        kept: matched,
        shallow_matched: matched,
        should_extend,
        effective_laws: Vec::new(),
        extra_token: extra,
    })
}

/// Exact lossless `Zero Entropy` (`arXiv:2612.25280`) full-depth `R = 2..3` window verifier.
///
/// Regardless of how many `R = 1` shallow extensions occurred, verifying the concatenated window
/// `window_draft_ids[0..m]` against `target_full_dists[0..=m]` on tape `(ze_seed, base_pos + i)`
/// produces an output sequence **bit-for-bit identical** to pure autoregressive `R = 2..3` decoding!
pub fn loopmax_verify_window_ze(
    window_draft_ids: &[u32],
    target_full_dists: &[&[(u32, f32)]],
    temperature: f32,
    ze_seed: u64,
    base_pos: usize,
) -> Result<(usize, u32)> {
    assert_lossless_stochastic_temp(temperature)?;
    let m = window_draft_ids.len();
    ensure!(
        target_full_dists.len() == m + 1,
        "target_full_dists len {} must equal window len + 1 ({})",
        target_full_dists.len(),
        m + 1
    );
    for i in 0..m {
        let target_tok = ze_sample_distribution(target_full_dists[i], ze_seed, base_pos + i);
        if window_draft_ids[i] != target_tok {
            return Ok((i, target_tok));
        }
    }
    let bonus = ze_sample_distribution(target_full_dists[m], ze_seed, base_pos + m);
    Ok((m, bonus))
}

/// Weight precision for `LoopMax` Profile A `CopiedAttention` self-drafter (`<120 MB` VRAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CopiedAttentionDtype {
    Bf16,
    Fp8,
}

impl CopiedAttentionDtype {
    pub fn elem_bytes(self) -> usize {
        match self {
            Self::Bf16 => 2,
            Self::Fp8 => 1,
        }
    }
    pub fn expected_safetensor_dtype(self) -> Dtype {
        match self {
            Self::Bf16 => Dtype::BF16,
            Self::Fp8 => Dtype::F8_E4M3,
        }
    }
}

/// Profile A `<120 MB` `CopiedAttention` shared-backbone self-drafter configuration
/// (`LoopMax`, `loopmax/models/ouro.py::CopiedAttention` adapted to Hua-35B `H = 2048, GQA 16:2`).
///
/// Owns ONLY `q_proj, k_proj, v_proj, o_proj` across `num_layers` draft layers; borrows frozen
/// Hua-35B NVFP4 MoE/FFN, embeddings, RMSNorms, `lm_head`, and final-loop KV cache (`0` extra copy).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopiedAttentionConfig {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    /// Target decoder layer indices whose frozen FFN/MoE & norms are borrowed (length == `num_layers`).
    pub target_layer_ids: Vec<usize>,
    pub dtype: CopiedAttentionDtype,
    #[serde(default = "default_true_hs")]
    pub share_final_loop_kv: bool,
    #[serde(default = "default_loopmax_block")]
    pub block_size: usize,
    #[serde(default = "default_loopmax_min_match")]
    pub min_match: usize,
    #[serde(default = "default_rms_eps_hs")]
    pub rms_norm_eps: f32,
}

fn default_true_hs() -> bool { true }
fn default_loopmax_block() -> usize { LOOPMAX_BLOCK_SIZE }
fn default_loopmax_min_match() -> usize { LOOPMAX_MIN_MATCH }
fn default_rms_eps_hs() -> f32 { 1e-6 }

impl CopiedAttentionConfig {
    /// Canonical Hua-35B Profile A `<120 MB` configuration:
    /// `5` `CopiedAttention` layers (`H=2048, GQA 16:2, head_dim=128`, BF16) = `47.19M` params = **`94.37 MB` (`90.00 MiB`) < `120 MB`**!
    pub fn hua35b_profile_a_bf16() -> Self {
        Self {
            num_layers: 5,
            hidden_size: 2048,
            num_attention_heads: 16,
            num_key_value_heads: 2,
            head_dim: 128,
            target_layer_ids: vec![3, 11, 19, 27, 35],
            dtype: CopiedAttentionDtype::Bf16,
            share_final_loop_kv: true,
            block_size: LOOPMAX_BLOCK_SIZE,
            min_match: LOOPMAX_MIN_MATCH,
            rms_norm_eps: 1e-6,
        }
    }

    /// Full QSA `head_dim=256` FP8 Profile A configuration: `94.37M` params = **`94.37 MB` < `120 MB`**!
    pub fn hua35b_profile_a_fp8_hd256() -> Self {
        Self {
            head_dim: 256,
            dtype: CopiedAttentionDtype::Fp8,
            ..Self::hua35b_profile_a_bf16()
        }
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
    pub fn params_per_layer(&self) -> usize {
        // q_proj [q_dim, H] + k_proj [kv_dim, H] + v_proj [kv_dim, H] + o_proj [H, q_dim]
        2 * self.q_dim() * self.hidden_size + 2 * self.kv_dim() * self.hidden_size
    }
    pub fn total_params(&self) -> usize {
        self.num_layers * self.params_per_layer()
    }
    pub fn estimated_bytes(&self) -> usize {
        self.total_params() * self.dtype.elem_bytes()
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(self.num_layers >= 1, "CopiedAttention num_layers must be >= 1");
        ensure!(
            self.target_layer_ids.len() == self.num_layers,
            "target_layer_ids len {} != num_layers {}",
            self.target_layer_ids.len(),
            self.num_layers
        );
        ensure!(
            self.num_attention_heads >= self.num_key_value_heads
                && self.num_attention_heads.is_multiple_of(self.num_key_value_heads),
            "invalid GQA ratio {}:{}",
            self.num_attention_heads,
            self.num_key_value_heads
        );
        ensure!(self.block_size >= 2 && self.min_match >= 1 && self.min_match < self.block_size, "invalid block_size/min_match");
        Ok(())
    }
    /// Enforce the Profile A `<120 MB` VRAM budget for 12/16 GB poor-hardware recipes.
    pub fn validate_profile_a_budget(&self) -> Result<()> {
        self.validate()?;
        let bytes = self.estimated_bytes();
        ensure!(
            bytes <= LOOPMAX_PROFILE_A_MAX_BYTES,
            "LoopMax Profile A CopiedAttention exceeds 120 MB cap: {:.2} MB > {:.2} MB (use FP8 or head_dim=128)",
            bytes as f64 / (1024.0 * 1024.0),
            LOOPMAX_PROFILE_A_MAX_BYTES as f64 / (1024.0 * 1024.0),
        );
        Ok(())
    }
}

/// Validated memory-mapped `LoopMax` Profile A `CopiedAttention` self-drafter bundle
/// (`config.json` + `drafter.safetensors`, matching `loopmax/sglang/runtime/ouro_drafter.py` keys).
pub struct CopiedAttentionBundle {
    pub config: CopiedAttentionConfig,
    pub safetensors_path: PathBuf,
    pub total_weight_bytes: usize,
    mmap: Mmap,
}

impl CopiedAttentionBundle {
    pub fn open(path: impl AsRef<Path>, enforce_profile_a_cap: bool) -> Result<Self> {
        let p = path.as_ref();
        let (st_path, cfg_path) = if p.is_dir() {
            let primary = p.join("drafter.safetensors");
            let alt = p.join("loopmax_drafter.safetensors");
            let w = if primary.is_file() || !alt.is_file() { primary } else { alt };
            (w, p.join("config.json"))
        } else {
            ensure!(p.extension().is_some_and(|e| e == "safetensors"), "expected dir or drafter.safetensors");
            (p.to_path_buf(), p.with_file_name("config.json"))
        };
        let cfg_raw = fs::read(&cfg_path).with_context(|| format!("reading {}", cfg_path.display()))?;
        let config: CopiedAttentionConfig = serde_json::from_slice(&cfg_raw).with_context(|| format!("parsing {}", cfg_path.display()))?;
        if enforce_profile_a_cap {
            config.validate_profile_a_budget()?;
        } else {
            config.validate()?;
        }
        let file = File::open(&st_path).with_context(|| format!("opening {}", st_path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)?;

        let expected_dt = config.dtype.expected_safetensor_dtype();
        let (h, q_dim, kv_dim) = (config.hidden_size, config.q_dim(), config.kv_dim());
        let mut total_weight_bytes = 0usize;
        for i in 0..config.num_layers {
            let specs = [
                (format!("attentions.{i}.q_proj.weight"), [q_dim, h]),
                (format!("attentions.{i}.k_proj.weight"), [kv_dim, h]),
                (format!("attentions.{i}.v_proj.weight"), [kv_dim, h]),
                (format!("attentions.{i}.o_proj.weight"), [h, q_dim]),
            ];
            for (name, shape) in specs {
                let tv = st.tensor(&name).with_context(|| format!("missing CopiedAttention tensor {name}"))?;
                ensure!(tv.shape() == shape, "{name}: expected shape {shape:?}, got {:?}", tv.shape());
                ensure!(
                    tv.dtype() == expected_dt || tv.dtype() == Dtype::F32,
                    "{name}: expected dtype {expected_dt:?} (or F32), got {:?}",
                    tv.dtype()
                );
                total_weight_bytes += tv.data().len();
            }
        }
        if enforce_profile_a_cap {
            ensure!(
                total_weight_bytes <= LOOPMAX_PROFILE_A_MAX_BYTES,
                "CopiedAttention safetensors weight payload {} B exceeds 120 MB Profile A cap",
                total_weight_bytes
            );
        }
        Ok(Self { config, safetensors_path: st_path, total_weight_bytes, mmap })
    }

    pub fn tensors(&self) -> Result<SafeTensors<'_>> {
        Ok(SafeTensors::deserialize(&self.mmap)?)
    }
}

// ======================================================================================
// 2. DNeo (`arXiv:2611.21925`) Shared-Layer MoFA + KV-Only Rejection Memory
// ======================================================================================

/// Source tag for each target feature slot fed into `DNeo` Shared-Layer MoFA.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "layer", rename_all = "snake_case")]
pub enum DNeoFeatureSource {
    /// Target decoder layer `PreAttnHcMixed` tap (matching `DFlash-2` `target_layer_ids`).
    PreAttnHcMixed(usize),
    /// Native Qwen4/Hua-35B `MTP` residual hidden feature.
    MtpResidual,
    /// Post-`GDN` (Gated DeltaNet) recurrent mixer hidden feature at `layer`.
    PostGdnState(usize),
}

/// Configuration for `DNeo` (`arXiv:2611.21925`) Shared-Layer MoFA (`router_layers = 1`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DNeoMofaConfig {
    pub num_draft_layers: usize,
    pub hidden_size: usize,
    /// When `true` (`router_layers = 1`, `DNeo 0.1.0rc6+`), one learned convex mixture is shared
    /// across all 5 draft layers, KV heads, prefix projections, and rejection memory.
    #[serde(default = "default_true_hs")]
    pub shared_layer_mofa: bool,
    pub sources: Vec<DNeoFeatureSource>,
}

impl DNeoMofaConfig {
    /// Default Hua-35B `DNeo` MoFA over 5 `PreAttnHcMixed` taps + `MTP` residual + post-`GDN` feature (`7` taps).
    pub fn hua35b_default() -> Self {
        Self {
            num_draft_layers: 5,
            hidden_size: 2048,
            shared_layer_mofa: true,
            sources: vec![
                DNeoFeatureSource::PreAttnHcMixed(1),
                DNeoFeatureSource::PreAttnHcMixed(10),
                DNeoFeatureSource::PreAttnHcMixed(20),
                DNeoFeatureSource::PreAttnHcMixed(30),
                DNeoFeatureSource::PreAttnHcMixed(39),
                DNeoFeatureSource::MtpResidual,
                DNeoFeatureSource::PostGdnState(38),
            ],
        }
    }

    pub fn num_features(&self) -> usize {
        self.sources.len()
    }
    pub fn router_layers(&self) -> usize {
        if self.shared_layer_mofa { 1 } else { self.num_draft_layers }
    }
}

/// Learned `DNeo` MoFA router (`router_layers = 1` when `shared_layer_mofa = true`).
#[derive(Debug, Clone, PartialEq)]
pub struct DNeoMofaRouter {
    pub cfg: DNeoMofaConfig,
    /// `[router_layers, num_features]` FP32 logits.
    pub router_logits: Vec<f32>,
    /// `[num_features]` eligibility mask (`false` entries masked to `-inf` before softmax).
    pub candidate_mask: Vec<bool>,
}

impl DNeoMofaRouter {
    pub fn uniform(cfg: DNeoMofaConfig) -> Result<Self> {
        let l = cfg.num_features();
        ensure!(l >= 1 && l <= 64, "DNeo MoFA requires 1..=64 feature taps (got {l})");
        let rl = cfg.router_layers();
        Ok(Self {
            cfg,
            router_logits: vec![0.0; rl * l],
            candidate_mask: vec![true; l],
        })
    }

    pub fn from_params(cfg: DNeoMofaConfig, router_logits: Vec<f32>, candidate_mask: Vec<bool>) -> Result<Self> {
        let l = cfg.num_features();
        let rl = cfg.router_layers();
        ensure!(l >= 1 && l <= 64, "DNeo MoFA requires 1..=64 feature taps (got {l})");
        ensure!(router_logits.len() == rl * l, "router_logits len {} != {}", router_logits.len(), rl * l);
        ensure!(candidate_mask.len() == l, "candidate_mask len {} != {l}", candidate_mask.len());
        ensure!(candidate_mask.iter().any(|&b| b), "DNeo MoFA candidate_mask must enable at least 1 feature");
        Ok(Self { cfg, router_logits, candidate_mask })
    }

    pub fn from_safetensors(st: &SafeTensors<'_>, cfg: DNeoMofaConfig) -> Result<Self> {
        let l = cfg.num_features();
        let rl = cfg.router_layers();
        let tv = st.tensor("conditioner.router_logits").context("missing conditioner.router_logits")?;
        let logits = tensor_to_f32(&tv, "conditioner.router_logits")?;
        ensure!(logits.len() == rl * l, "conditioner.router_logits len {} != {}", logits.len(), rl * l);
        let mask = if let Ok(mv) = st.tensor("conditioner.shared_mofa_candidate_mask") {
            ensure!(mv.data().len() == l, "candidate_mask len {} != {l}", mv.data().len());
            mv.data().iter().map(|&b| b != 0).collect()
        } else {
            vec![true; l]
        };
        Self::from_params(cfg, logits, mask)
    }

    /// Masked FP32 softmax probabilities `[num_features]` for `draft_layer` (shared across all layers when `router_layers == 1`).
    pub fn routing_weights(&self, draft_layer: usize) -> Vec<f32> {
        let l = self.cfg.num_features();
        let row = if self.cfg.shared_layer_mofa { 0 } else { draft_layer.min(self.cfg.router_layers() - 1) };
        let logits = &self.router_logits[row * l..(row + 1) * l];
        let mut mx = f32::NEG_INFINITY;
        for i in 0..l {
            if self.candidate_mask[i] {
                mx = mx.max(logits[i]);
            }
        }
        let mut probs = vec![0.0_f32; l];
        let mut sum = 0.0_f32;
        for i in 0..l {
            if self.candidate_mask[i] {
                let e = (logits[i] - mx).exp();
                probs[i] = e;
                sum += e;
            }
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for p in &mut probs {
                *p *= inv;
            }
        }
        probs
    }

    /// Exact CPU reference for `zf_dneo_mofa_mix_f32`: convex combination across `L` feature taps
    /// `[n_tokens, L, D] -> [n_tokens, D]` with ZERO coordinate mixing!
    pub fn mix_cpu(&self, taps: &[f32], n_tokens: usize, draft_layer: usize) -> Result<Vec<f32>> {
        let l = self.cfg.num_features();
        let d = self.cfg.hidden_size;
        ensure!(taps.len() == n_tokens * l * d, "taps len {} != {}", taps.len(), n_tokens * l * d);
        let w = self.routing_weights(draft_layer);
        let mut out = vec![0.0_f32; n_tokens * d];
        for t in 0..n_tokens {
            let dst = &mut out[t * d..(t + 1) * d];
            for (li, &wl) in w.iter().enumerate() {
                if wl == 0.0 {
                    continue;
                }
                let src = &taps[(t * l + li) * d..(t * l + li + 1) * d];
                for di in 0..d {
                    dst[di] += wl * src[di];
                }
            }
        }
        Ok(out)
    }
}

/// One rejected draft token stored in `DNeo`'s KV-only rejection memory ring buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct RejectionMemoryEntry {
    pub token_id: u32,
    pub position_id: usize,
    pub active: bool,
    /// Per-draft-layer KV vectors (`[num_layers][kv_dim]`) — injected directly into attention K/V
    /// with **ZERO MLP FLOPs** (`rejection_memory_kv_only = true`).
    pub k_per_layer: Vec<Vec<f32>>,
    pub v_per_layer: Vec<Vec<f32>>,
}

/// Configuration for `DNeo` (`arXiv:2611.21925`) KV-only Rejection Memory ring buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RejectionMemoryConfig {
    pub enabled: bool,
    /// Must stay `true` in `Hua-HyperSpec`: rejected tokens enter attention K/V only (0 MLP FLOPs).
    pub kv_only: bool,
    pub max_entries: usize,
    pub num_layers: usize,
    pub kv_dim: usize,
    pub hidden_size: usize,
}

impl Default for RejectionMemoryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            kv_only: true,
            max_entries: 64,
            num_layers: 5,
            kv_dim: 256,
            hidden_size: 2048,
        }
    }
}

/// Ring buffer holding recently rejected draft proposals so `T = 1.0` drafting stops re-proposing
/// dead tokens while spending **zero MLP FLOPs** on rejected tokens (`rejection_memory_kv_only = true`).
#[derive(Debug, Clone)]
pub struct RejectionMemoryRing {
    pub cfg: RejectionMemoryConfig,
    /// Learned zero-init rejection source tag `[num_layers, hidden_size]` (`DNeo::DraftBackbone`).
    pub source_embeddings: Vec<f32>,
    entries: Vec<Option<RejectionMemoryEntry>>,
    write_cursor: usize,
    pub total_recorded: u64,
    /// Structural invariant counter: always `0` under `kv_only = true` (zero MLP FLOPs on rejected tokens).
    pub mlp_flops_on_rejected: u64,
}

impl RejectionMemoryRing {
    pub fn new(cfg: RejectionMemoryConfig) -> Result<Self> {
        ensure!(cfg.kv_only, "DNeo rejection memory in Hua-HyperSpec requires rejection_memory_kv_only=true (0 MLP FLOPs)");
        ensure!(cfg.max_entries >= 1 && cfg.max_entries <= 256, "rejection memory max_entries must be in 1..=256");
        Ok(Self {
            source_embeddings: vec![0.0_f32; cfg.num_layers * cfg.hidden_size],
            entries: vec![None; cfg.max_entries],
            write_cursor: 0,
            total_recorded: 0,
            mlp_flops_on_rejected: 0,
            cfg,
        })
    }

    pub fn clear(&mut self) {
        for slot in &mut self.entries {
            *slot = None;
        }
        self.write_cursor = 0;
    }

    /// Record a rejected draft token's pre-projected per-layer `(K, V)` directly into the ring
    /// buffer (zero MLP work). Deduplicates `(position_id, token_id)` in place.
    pub fn record_rejection(
        &mut self,
        token_id: u32,
        position_id: usize,
        k_per_layer: Vec<Vec<f32>>,
        v_per_layer: Vec<Vec<f32>>,
    ) -> Result<()> {
        ensure!(k_per_layer.len() == self.cfg.num_layers && v_per_layer.len() == self.cfg.num_layers, "layer count mismatch");
        for l in 0..self.cfg.num_layers {
            ensure!(k_per_layer[l].len() == self.cfg.kv_dim && v_per_layer[l].len() == self.cfg.kv_dim, "kv_dim mismatch");
        }
        for slot in &mut self.entries {
            if let Some(e) = slot {
                if e.active && e.position_id == position_id && e.token_id == token_id {
                    e.k_per_layer = k_per_layer;
                    e.v_per_layer = v_per_layer;
                    return Ok(());
                }
            }
        }
        let idx = self.write_cursor % self.cfg.max_entries;
        self.entries[idx] = Some(RejectionMemoryEntry {
            token_id,
            position_id,
            active: true,
            k_per_layer,
            v_per_layer,
        });
        self.write_cursor = (idx + 1) % self.cfg.max_entries;
        self.total_recorded += 1;
        Ok(())
    }

    /// Evict entries whose sequence position has already been committed (`position_id < committed_pos`).
    pub fn evict_before(&mut self, committed_pos: usize) {
        for slot in &mut self.entries {
            if let Some(e) = slot {
                if e.position_id < committed_pos {
                    e.active = false;
                }
            }
        }
    }

    pub fn active_count(&self) -> usize {
        self.entries.iter().filter(|s| s.as_ref().is_some_and(|e| e.active)).count()
    }

    pub fn is_rejected_at(&self, position_id: usize, token_id: u32) -> bool {
        self.entries
            .iter()
            .any(|s| s.as_ref().is_some_and(|e| e.active && e.position_id == position_id && e.token_id == token_id))
    }

    /// Suppress logits of already-rejected dead tokens at `position_id` during `T = 1.0` candidate
    /// drafting (strictly safe because target verification always verifies against unmodified target logits!).
    pub fn suppress_dead_candidates(&self, position_id: usize, cand_ids: &[u32], logits: &mut [f32], penalty: f32) {
        for (id, val) in cand_ids.iter().zip(logits.iter_mut()) {
            if self.is_rejected_at(position_id, *id) {
                *val -= penalty;
            }
        }
    }

    /// Record a rejected `(token_id, position_id)` slot without storing host K/V copies
    /// (for zero-D2H pure-GPU D2D rejection memory updates) and return the assigned ring index.
    pub fn record_rejection_slot(&mut self, token_id: u32, position_id: usize) -> usize {
        for (idx, slot) in self.entries.iter_mut().enumerate() {
            if let Some(e) = slot
                && e.active
                && e.position_id == position_id
                && e.token_id == token_id
            {
                return idx;
            }
        }
        let idx = self.write_cursor % self.cfg.max_entries;
        self.entries[idx] = Some(RejectionMemoryEntry {
            token_id,
            position_id,
            active: true,
            k_per_layer: Vec::new(),
            v_per_layer: Vec::new(),
        });
        self.write_cursor = (idx + 1) % self.cfg.max_entries;
        self.total_recorded += 1;
        idx
    }

    /// Return the fixed-size `[max_entries]` active mask (`1` = active, `0` = empty/evicted)
    /// matching slot indices returned by `record_rejection_slot`.
    pub fn active_mask(&self) -> Vec<u8> {
        self.entries
            .iter()
            .map(|s| u8::from(s.as_ref().is_some_and(|e| e.active)))
            .collect()
    }

    /// Pack contiguous `(k_rej, v_rej, keep_mask)` buffers for draft `layer` (`zf_dflash2_swa_tree_attn_rej_bf16`).
    pub fn pack_layer_kv(&self, layer: usize) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
        let mut k_out = Vec::new();
        let mut v_out = Vec::new();
        let mut mask = Vec::new();
        for slot in &self.entries {
            if let Some(e) = slot {
                k_out.extend_from_slice(&e.k_per_layer[layer]);
                v_out.extend_from_slice(&e.v_per_layer[layer]);
                mask.push(u8::from(e.active));
            }
        }
        (k_out, v_out, mask)
    }
}

/// Exact CPU reference for `zf_dflash2_swa_tree_attn_rej_bf16`:
/// attends over `(prefix_ctx, rejection_memory_kv [zero MLP], tree_local_kv)` with `node_depths`
/// SWA-2048 prefix visibility and dense `[N, N]` `ancestor_mask` tree causality.
#[allow(clippy::too_many_arguments)]
pub fn cpu_dflash2_swa_tree_attn_with_rejection_memory(
    q_tree: &[f32],
    k_ctx: &[f32],
    v_ctx: &[f32],
    ctx_len: usize,
    sliding_window: usize,
    k_rej: &[f32],
    v_rej: &[f32],
    rej_keep_mask: &[u8],
    k_tree: &[f32],
    v_tree: &[f32],
    n_nodes: usize,
    ancestor_mask: &[u8],
    node_depths: &[i32],
    hq: usize,
    hkv: usize,
    dim: usize,
    scale: f32,
) -> Result<Vec<f32>> {
    let q_stride = hq * dim;
    let kv_stride = hkv * dim;
    let n_rej = rej_keep_mask.len();
    ensure!(q_tree.len() == n_nodes * q_stride, "q_tree len mismatch");
    ensure!(k_ctx.len() == ctx_len * kv_stride && v_ctx.len() == ctx_len * kv_stride, "ctx kv len mismatch");
    ensure!(k_rej.len() == n_rej * kv_stride && v_rej.len() == n_rej * kv_stride, "rej kv len mismatch");
    ensure!(k_tree.len() == n_nodes * kv_stride && v_tree.len() == n_nodes * kv_stride, "tree kv len mismatch");
    ensure!(ancestor_mask.len() == n_nodes * n_nodes && node_depths.len() == n_nodes, "tree mask/depths len mismatch");

    let mut out = vec![0.0_f32; n_nodes * q_stride];
    for s in 0..n_nodes {
        let q_abs = ctx_len as i32 + node_depths[s];
        let ci_start = if sliding_window > 0 && q_abs >= sliding_window as i32 {
            (q_abs - sliding_window as i32 + 1) as usize
        } else {
            0
        };
        for hi in 0..hq {
            let hkv_i = hi / (hq / hkv);
            let q = &q_tree[s * q_stride + hi * dim..s * q_stride + (hi + 1) * dim];
            let mut scores = Vec::with_capacity((ctx_len - ci_start) + n_rej + n_nodes);
            let mut vals: Vec<&[f32]> = Vec::with_capacity((ctx_len - ci_start) + n_rej + n_nodes);

            for ci in ci_start..ctx_len {
                let k = &k_ctx[ci * kv_stride + hkv_i * dim..ci * kv_stride + (hkv_i + 1) * dim];
                let v = &v_ctx[ci * kv_stride + hkv_i * dim..ci * kv_stride + (hkv_i + 1) * dim];
                let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
                vals.push(v);
            }
            for r in 0..n_rej {
                if rej_keep_mask[r] == 0 {
                    continue;
                }
                let k = &k_rej[r * kv_stride + hkv_i * dim..r * kv_stride + (hkv_i + 1) * dim];
                let v = &v_rej[r * kv_stride + hkv_i * dim..r * kv_stride + (hkv_i + 1) * dim];
                let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
                vals.push(v);
            }
            for j in 0..n_nodes {
                if ancestor_mask[s * n_nodes + j] == 0 {
                    continue;
                }
                let k = &k_tree[j * kv_stride + hkv_i * dim..j * kv_stride + (hkv_i + 1) * dim];
                let v = &v_tree[j * kv_stride + hkv_i * dim..j * kv_stride + (hkv_i + 1) * dim];
                let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                scores.push(dot * scale);
                vals.push(v);
            }

            let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut exps = Vec::with_capacity(scores.len());
            let mut l_sum = 0.0_f32;
            for &sc in &scores {
                let e = (sc - mx).exp();
                exps.push(e);
                l_sum += e;
            }
            let dst = &mut out[s * q_stride + hi * dim..s * q_stride + (hi + 1) * dim];
            if l_sum > 0.0 {
                let inv = 1.0 / l_sum;
                for (w, v) in exps.into_iter().zip(vals) {
                    let p = w * inv;
                    for d in 0..dim {
                        dst[d] += p * v[d];
                    }
                }
            }
        }
    }
    Ok(out)
}

// ======================================================================================
// 3. DSpine (`arXiv:2609.36173`) `selected_prefix_bridge` (`rank=256`, `<25 MB`, `parent_indices`-masked)
// ======================================================================================

/// Configuration for `DSpine` (`arXiv:2609.36173`) `selected_prefix_bridge` adapted to Hua-35B
/// (`H = 2048, num_layers = 5, code_size = rank = 256`), reusing `DFlash-2`'s `candidate_selector`
/// codebooks so total incremental overhead stays `< 25 MB` (`~10.50 MiB` / `11.01 MB` BF16).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DSpineBridgeConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub code_size: usize,
    pub rank: usize,
    pub eps: f32,
    pub kappa: f32,
    pub draft_block_causal: bool,
    pub reuse_candidate_selector_codebook: bool,
}

impl Default for DSpineBridgeConfig {
    fn default() -> Self {
        Self {
            hidden_size: 2048,
            num_layers: 5,
            code_size: 256,
            rank: 256,
            eps: 1e-6,
            kappa: 10.0,
            draft_block_causal: true,
            reuse_candidate_selector_codebook: true,
        }
    }
}

impl DSpineBridgeConfig {
    /// Total incremental parameter count excluding the reused `DFlash-2` `candidate_selector` codebook.
    pub fn incremental_params(&self) -> usize {
        // early_read_weights [num_layers - 1, code_size, H] + read_weight [code_size, H] = num_layers * code_size * H
        let reads = self.num_layers * self.code_size * self.hidden_size;
        // feature_write_weights [num_layers, H, rank]
        let writes = self.num_layers * self.hidden_size * self.rank;
        // gate.weight [rank, code_size] + gate.bias [rank] + predecessor_gate [rank, code_size]
        // + prev [rank, code_size] + out [rank, rank]
        let gates = 3 * self.rank * self.code_size + self.rank + self.rank * self.rank;
        reads + writes + gates
    }

    /// Exact incremental BF16 byte footprint (`~11.01 MB` for Hua-35B default, strictly `< 25 MB`).
    pub fn estimated_bf16_bytes(&self) -> usize {
        self.incremental_params() * 2
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.num_layers >= 1 && self.hidden_size >= 1, "invalid DSpine geometry");
        ensure!(self.code_size == self.rank && self.rank >= 1 && self.rank <= 512, "DSpine requires 1 <= code_size == rank <= 512");
        ensure!(self.draft_block_causal, "DSpine requires draft_block_causal=true");
        ensure!(self.reuse_candidate_selector_codebook, "Hua-HyperSpec DSpine reuses DFlash-2 candidate_selector codebooks to stay <25 MB");
        let bytes = self.estimated_bf16_bytes();
        ensure!(
            bytes <= DSPINE_MAX_OVERHEAD_BYTES,
            "DSpine selected_prefix_bridge exceeds 25 MB budget: {:.2} MB > 25.00 MB",
            bytes as f64 / (1024.0 * 1024.0)
        );
        Ok(())
    }
}

/// Host weights for `DSpine` `selected_prefix_bridge` (`selected_prefix_bridge.*` tensors).
#[derive(Debug, Clone)]
pub struct DSpineBridgeWeightsHost {
    pub cfg: DSpineBridgeConfig,
    /// Per-layer read projection `[num_layers]` of `[code_size, hidden_size]` (`early_read_weights[0..L-1]` + `read_weight`).
    pub read_weights: Vec<Vec<f32>>,
    /// Per-layer write projection `[num_layers]` of `[hidden_size, rank]` (zero-init -> exact identity at step 0!).
    pub feature_write_weights: Vec<Vec<f32>>,
    pub gate_weight: Vec<f32>,             // [rank, code_size]
    pub gate_bias: Vec<f32>,               // [rank]
    pub predecessor_gate_weight: Vec<f32>, // [rank, code_size]
    pub prev_weight: Vec<f32>,             // [rank, code_size]
    pub out_weight: Vec<f32>,              // [rank, rank]
}

impl DSpineBridgeWeightsHost {
    /// Zero-initialized bridge (`feature_write_weights = 0` -> exact `0.0` residual perturbation at init).
    pub fn zero_init(cfg: DSpineBridgeConfig) -> Result<Self> {
        cfg.validate()?;
        let (h, c, r, l) = (cfg.hidden_size, cfg.code_size, cfg.rank, cfg.num_layers);
        let mut out_w = vec![0.0_f32; r * r];
        for i in 0..r {
            out_w[i * r + i] = 1.0;
        }
        Ok(Self {
            cfg,
            read_weights: vec![vec![0.0_f32; c * h]; l],
            feature_write_weights: vec![vec![0.0_f32; h * r]; l],
            gate_weight: vec![0.0_f32; r * c],
            gate_bias: vec![0.0_f32; r],
            predecessor_gate_weight: vec![0.0_f32; r * c],
            prev_weight: vec![0.0_f32; r * c],
            out_weight: out_w,
        })
    }

    /// Load `selected_prefix_bridge.*` tensors from a `.safetensors` checkpoint.
    pub fn from_safetensors(st: &SafeTensors<'_>, cfg: DSpineBridgeConfig) -> Result<Self> {
        cfg.validate()?;
        let (h, c, r, l) = (cfg.hidden_size, cfg.code_size, cfg.rank, cfg.num_layers);
        let mut read_weights = Vec::with_capacity(l);
        if l > 1 {
            let early = tensor_to_f32(&st.tensor("selected_prefix_bridge.early_read_weights")?, "early_read_weights")?;
            ensure!(early.len() == (l - 1) * c * h, "early_read_weights len mismatch");
            for i in 0..(l - 1) {
                read_weights.push(early[i * c * h..(i + 1) * c * h].to_vec());
            }
        }
        let last_read = tensor_to_f32(&st.tensor("selected_prefix_bridge.read_weight")?, "read_weight")?;
        ensure!(last_read.len() == c * h, "read_weight len mismatch");
        read_weights.push(last_read);

        let writes_flat = tensor_to_f32(&st.tensor("selected_prefix_bridge.feature_write_weights")?, "feature_write_weights")?;
        ensure!(writes_flat.len() == l * h * r, "feature_write_weights len mismatch");
        let mut feature_write_weights = Vec::with_capacity(l);
        for i in 0..l {
            feature_write_weights.push(writes_flat[i * h * r..(i + 1) * h * r].to_vec());
        }

        let gate_weight = tensor_to_f32(&st.tensor("selected_prefix_bridge.gate.weight")?, "gate.weight")?;
        let gate_bias = tensor_to_f32(&st.tensor("selected_prefix_bridge.gate.bias")?, "gate.bias")?;
        let predecessor_gate_weight =
            tensor_to_f32(&st.tensor("selected_prefix_bridge.predecessor_gate.weight")?, "predecessor_gate.weight")?;
        let prev_weight = tensor_to_f32(&st.tensor("selected_prefix_bridge.prev.weight")?, "prev.weight")?;
        let out_weight = tensor_to_f32(&st.tensor("selected_prefix_bridge.out.weight")?, "out.weight")?;
        ensure!(gate_weight.len() == r * c && gate_bias.len() == r, "gate shape mismatch");
        ensure!(predecessor_gate_weight.len() == r * c && prev_weight.len() == r * c, "pred/prev shape mismatch");
        ensure!(out_weight.len() == r * r, "out.weight shape mismatch");

        Ok(Self {
            cfg,
            read_weights,
            feature_write_weights,
            gate_weight,
            gate_bias,
            predecessor_gate_weight,
            prev_weight,
            out_weight,
        })
    }

    /// Depth-wise gated parent->child injection at draft `layer` (`0..num_layers`), strictly indexed
    /// by `parents[node]`!
    /// - Root (`parents[0] == -1`) is untouched.
    /// - Siblings (`parents[u1] == parents[u2] == p`) NEVER read each other (strictly ZERO sibling leak!).
    /// - Reuses `DFlash-2`'s `pred_codebook` (`[vocab, code_size]`).
    pub fn apply_layer_cpu(
        &self,
        layer: usize,
        h_nodes: &[f32],
        tokens: &[u32],
        parents: &[i32],
        pred_codebook: &[f32],
        scale: f32,
    ) -> Result<Vec<f32>> {
        let (h, c, r) = (self.cfg.hidden_size, self.cfg.code_size, self.cfg.rank);
        let n = parents.len();
        ensure!(layer < self.cfg.num_layers, "DSpine layer {layer} out of range");
        ensure!(h_nodes.len() == n * h && tokens.len() == n, "h_nodes/tokens len mismatch");
        ensure!(pred_codebook.len().is_multiple_of(c), "pred_codebook not divisible by code_size");
        let vocab = pred_codebook.len() / c;

        // Precompute parent-side `(gate_feat, prev_feat, gate_pred, pred_code)` for each node `p`.
        let mut gate_feat = vec![0.0_f32; n * r];
        let mut prev_feat = vec![0.0_f32; n * r];
        let mut gate_pred = vec![0.0_f32; n * r];
        let mut pred_code = vec![0.0_f32; n * r];

        let rw = &self.read_weights[layer];
        for p in 0..n {
            let hp = &h_nodes[p * h..(p + 1) * h];
            let mut rp = vec![0.0_f32; c];
            let mut sq = 0.0_f32;
            for ci in 0..c {
                let row = &rw[ci * h..(ci + 1) * h];
                let v: f32 = row.iter().zip(hp).map(|(a, b)| a * b).sum();
                rp[ci] = v;
                sq += v * v;
            }
            let rms_inv = 1.0 / (sq / c as f32 + self.cfg.eps).sqrt();
            for v in &mut rp {
                *v *= rms_inv;
            }
            let tok = tokens[p] as usize;
            ensure!(tok < vocab, "token id {tok} out of codebook vocab {vocab}");
            let cp = &pred_codebook[tok * c..(tok + 1) * c];

            for ri in 0..r {
                let gf: f32 = self.gate_weight[ri * c..(ri + 1) * c].iter().zip(&rp).map(|(a, b)| a * b).sum::<f32>()
                    + self.gate_bias[ri];
                let pf: f32 = self.prev_weight[ri * c..(ri + 1) * c].iter().zip(&rp).map(|(a, b)| a * b).sum();
                let gp: f32 = self.predecessor_gate_weight[ri * c..(ri + 1) * c].iter().zip(cp).map(|(a, b)| a * b).sum();
                gate_feat[p * r + ri] = gf;
                prev_feat[p * r + ri] = pf;
                gate_pred[p * r + ri] = gp;
                pred_code[p * r + ri] = cp[ri];
            }
        }

        // Parent->child gated write strictly via `p = parents[u]` (matches `zf_dspine_parent_bridge_f32`).
        let mut out = h_nodes.to_vec();
        let ww = &self.feature_write_weights[layer];
        let mut gated = vec![0.0_f32; r];
        let mut msg = vec![0.0_f32; r];
        for u in 0..n {
            let p_i32 = parents[u];
            if p_i32 < 0 {
                continue;
            }
            let p = p_i32 as usize;
            ensure!(p < u, "DSpine requires topological parent ordering (parents[{u}]={p_i32})");
            for ri in 0..r {
                let gf = 1.0 / (1.0 + (-gate_feat[p * r + ri]).exp());
                let gp = 1.0 / (1.0 + (-gate_pred[p * r + ri]).exp());
                gated[ri] = gf * prev_feat[p * r + ri] + gp * pred_code[p * r + ri];
            }
            for oi in 0..r {
                msg[oi] = self.out_weight[oi * r..(oi + 1) * r].iter().zip(&gated).map(|(a, b)| a * b).sum();
            }
            let hu = &mut out[u * h..(u + 1) * h];
            for d in 0..h {
                let acc: f32 = ww[d * r..(d + 1) * r].iter().zip(&msg).map(|(a, b)| a * b).sum();
                hu[d] += scale * acc;
            }
        }
        Ok(out)
    }
}

// ======================================================================================
// 4. Unified `HyperSpecConfig` wired into `EngineConfig`, `Engine`, `main.rs`
// ======================================================================================

/// Unified `Hua-HyperSpec` / `Hua-HyperSpec v2` runtime configuration stacking `LoopMax`
/// two-stage looped verify, `DNeo` Shared-Layer MoFA + KV-only Rejection Memory, `DSpine`
/// `selected_prefix_bridge`, `HybridSpec`/`LoopSeer`/`CurveK` GDN+MoE verify-cliff control,
/// `DFly2` zero-KV QSA sparsity sharing, `NarrowSpec` folded `lm_head`, `Pando`/`CPD` exact
/// `T=1.0` noise coupling, and `Beyond KV Isolation` tenant isolation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HyperSpecConfig {
    /// Master enable for full `Hua-HyperSpec` (`DNeo` + `DSpine` + `LoopMax` + `JetFlash`).
    pub enabled: bool,
    /// `LoopMax` (`arXiv:2612.11533`) `R = 1` shallow pre-check & window extension parameters.
    pub loopmax: LoopMaxTwoStageConfig,
    /// Enable `DNeo` (`arXiv:2611.21925`) shared-layer MoFA target feature fusion when present.
    pub dneo_mofa: bool,
    /// `DNeo` KV-only Rejection Memory ring capacity (`0` = disabled, default `64` when enabled).
    pub dneo_rejection_memory_cap: usize,
    /// Enable `DSpine` (`arXiv:2609.36173`) `parent_indices`-masked `selected_prefix_bridge` when present.
    pub dspine_bridge: bool,
    /// Mission #14 (`HybridSpec` + `LoopSeer` + `CurveK`): GDN+MoE verify-cliff width controller.
    #[serde(default)]
    pub verify_cliff_control: bool,
    /// Mission #14 (`DFly2`, `arXiv:2611.34776`): Zero-KV drafter sharing target QSA top-k pools (`0 B` drafter KV).
    #[serde(default)]
    pub dfly2_zero_kv: bool,
    /// Mission #14 (`NarrowSpec`, `arXiv:2611.23835`): Folded `lm_head` projection for `1/2` & `1/4` narrow drafters.
    #[serde(default)]
    pub narrowspec_folded: bool,
    /// Mission #14 (`Pando` + `CPD`): Exact `T=1.0` prefix-keyed tree Gumbel & looped exponential-race noise coupling.
    #[serde(default)]
    pub pando_cpd_coupling: bool,
    /// Mission #14 (`Beyond KV Isolation`, `arXiv:2612.26615`): Strict per-tenant / per-request cache isolation (default `true`).
    #[serde(default = "hyperspec_default_true")]
    pub tenant_isolation: bool,
}

fn hyperspec_default_true() -> bool {
    true
}

impl Default for HyperSpecConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            loopmax: LoopMaxTwoStageConfig::default(),
            dneo_mofa: false,
            dneo_rejection_memory_cap: 0,
            dspine_bridge: false,
            verify_cliff_control: false,
            dfly2_zero_kv: false,
            narrowspec_folded: false,
            pando_cpd_coupling: false,
            tenant_isolation: true,
        }
    }
}

impl HyperSpecConfig {
    pub fn full_profile_b() -> Self {
        Self {
            enabled: true,
            loopmax: LoopMaxTwoStageConfig::default(),
            dneo_mofa: true,
            dneo_rejection_memory_cap: 64,
            dspine_bridge: true,
            verify_cliff_control: true,
            dfly2_zero_kv: false,
            narrowspec_folded: true,
            pando_cpd_coupling: true,
            tenant_isolation: true,
        }
    }

    pub fn full_v2() -> Self {
        Self {
            dfly2_zero_kv: true,
            ..Self::full_profile_b()
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.loopmax.validate()?;
        ensure!(self.dneo_rejection_memory_cap <= 256, "dneo_rejection_memory_cap must be <= 256");
        ensure!(
            self.tenant_isolation,
            "Beyond KV Isolation (arXiv:2612.26615): cross-tenant speculative cache sharing is forbidden"
        );
        Ok(())
    }
}

fn tensor_to_f32(tv: &safetensors::tensor::TensorView<'_>, name: &str) -> Result<Vec<f32>> {
    match tv.dtype() {
        Dtype::F32 => Ok(tv.data().chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()),
        Dtype::BF16 => Ok(tv.data().chunks_exact(2).map(|x| bf16::from_bits(u16::from_le_bytes(x.try_into().unwrap())).to_f32()).collect()),
        other => bail!("{name}: unsupported dtype {other:?} (expected F32 or BF16)"),
    }
}
