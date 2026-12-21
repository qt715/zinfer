//! Superblock LoopRes (`arXiv:2611.31094` / `sabicap/sabi-noema-1.5` `ServingLoopResRouter`)
//! adapted to Qwen4 4-stream hyper-connections with `A_FULL` isolated per-pass KV & GDN slots.
//!
//! CUDA-graph-safe: pre-gathers per-site `(k_loop_g, rel_bias_g)` and static bank pointer tables
//! at engine load so forward execution performs zero host syncs or allocations.

use super::arch::{ArchConfig, HaltMode, LoopConfig, LoopMode};
use super::weights::{DeviceLinear, DeviceVec};
use crate::cuda::{
    ffi,
    runtime::{Cublas, DeviceBuffer, PinnedBuffer, Stream, kcheck},
};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinalLoopMixtureConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub gate_hidden: usize,
    #[serde(default)]
    pub gate_init_bias: f32,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_branch_scale")]
    pub branch_scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopResV22Config {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_v22_max_mem_slots")]
    pub max_mem_slots: usize,
    #[serde(default = "default_v22_mem_rank")]
    pub mem_rank: usize,
    #[serde(default = "default_v22_mem_num_heads")]
    pub mem_num_heads: usize,
    #[serde(default = "default_v22_halt_hidden")]
    pub halt_hidden: usize,
    #[serde(default = "default_v22_halt_tau")]
    pub halt_tau: f32,
    #[serde(default = "default_v22_halt_init_bias")]
    pub halt_init_bias: f32,
    #[serde(default = "default_v22_max_passes")]
    pub max_passes: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopResConfig {
    #[serde(default = "default_version")]
    pub version: usize,
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default)]
    pub cache_policy: Option<String>,
    pub core_start: usize,
    pub core_end: usize,
    #[serde(default = "default_num_loops")]
    pub num_loops: usize,
    #[serde(default = "default_max_loops")]
    pub max_loops: usize,
    pub hc_count: usize,
    pub hidden_size: usize,
    #[serde(default = "default_superblock_layers")]
    pub superblock_layers: usize,
    #[serde(default = "default_window")]
    pub loopres_window: usize,
    #[serde(default = "default_true")]
    pub loopres_include_prelude: bool,
    #[serde(default = "default_query_rank")]
    pub loopres_query_rank: usize,
    #[serde(default = "default_true")]
    pub loopres_exit_attn: bool,
    #[serde(default = "default_num_heads")]
    pub loopres_num_heads: usize,
    #[serde(default = "default_depth_gate_hidden")]
    pub depth_gate_hidden: usize,
    #[serde(default)]
    pub tau_loop: Vec<f32>,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub final_loop_mixture: Option<FinalLoopMixtureConfig>,
    #[serde(default)]
    pub loopres_v22: Option<LoopResV22Config>,
}

fn default_version() -> usize { 1 }
fn default_mode() -> String { "loopres".into() }
fn default_num_loops() -> usize { 2 }
fn default_max_loops() -> usize { 2 }
fn default_superblock_layers() -> usize { 4 }
fn default_window() -> usize { 2 }
fn default_true() -> bool { true }
fn default_query_rank() -> usize { 128 }
fn default_num_heads() -> usize { 32 }
fn default_depth_gate_hidden() -> usize { 128 }
fn default_rms_eps() -> f32 { 1e-6 }
fn default_branch_scale() -> f32 { 1.0 }
fn default_v22_max_mem_slots() -> usize { 4 }
fn default_v22_mem_rank() -> usize { 64 }
fn default_v22_mem_num_heads() -> usize { 4 }
fn default_v22_halt_hidden() -> usize { 64 }
fn default_v22_halt_tau() -> f32 { 0.5 }
fn default_v22_halt_init_bias() -> f32 { -2.0 }
fn default_v22_max_passes() -> usize { 4 }

impl LoopResConfig {
    pub fn is_v2_adaptive(&self) -> bool {
        self.mode == "loopres_v2_adaptive"
    }
    pub fn is_preview_p1(&self) -> bool {
        self.cache_policy.as_deref() == Some("preview_p1")
    }
    pub fn has_flm_enabled(&self) -> bool {
        self.final_loop_mixture.as_ref().is_some_and(|c| c.enabled)
    }
    pub fn has_v22_enabled(&self) -> bool {
        self.loopres_v22.as_ref().is_some_and(|c| c.enabled)
    }
    /// True when LoopRes-v2 adaptive hard-gated early-exit pass skipping is active.
    /// Only safe under `preview_p1` where skipping Pass `r >= 2` has exact 0.0 effect on
    /// future KV/GDN states.
    pub fn early_exit_active(&self, has_v2_adaptive: bool, early_exit_enabled: bool, num_loops: usize) -> bool {
        early_exit_enabled && num_loops > 1 && has_v2_adaptive && self.is_v2_adaptive() && self.is_preview_p1()
    }
    /// Resolved `info_json()["cache_policy"]` label. `preview_p1` takes precedence over
    /// FlashLoop / `a_full` because Pass `r >= 2` never mutates Pass 1's canonical KV/GDN state.
    pub fn cache_policy_label(&self, flashloop_shares_base_kv: bool) -> &'static str {
        if self.is_preview_p1() {
            "preview_p1"
        } else if flashloop_shares_base_kv {
            "flashloop_share_base"
        } else {
            "a_full"
        }
    }
    pub fn num_superblocks(&self) -> usize {
        (self.core_end - self.core_start) / self.superblock_layers
    }
    pub fn num_sites(&self) -> usize {
        self.num_superblocks() + usize::from(self.loopres_exit_attn)
    }
    pub fn num_pass_slots(&self) -> usize {
        self.max_loops.saturating_sub(1).max(1)
    }
    pub fn num_bank_slots(&self) -> usize {
        1 + self.max_loops * self.num_superblocks()
    }
    pub fn d_res(&self) -> usize {
        self.hc_count * self.hidden_size
    }
    pub fn head_dim(&self) -> usize {
        self.d_res() / self.loopres_num_heads
    }
    /// Bank index for pass `r` (1-indexed) and superblock `s` (0-indexed). Slot 0 is `"pre"`.
    #[inline]
    pub fn bank_slot(&self, pass_1based: usize, sb: usize) -> usize {
        1 + (pass_1based - 1) * self.num_superblocks() + sb
    }
}

/// Pure decision helper for LoopRes-v2 `preview_p1` hard-gated early-exit pass skipping.
///
/// `gates` holds hard-gated per-token values `{0.0, 1.0}` from `eval_depth_gate(..., hard_gating=true)`
/// for `pass_1based >= 2`. Returns `true` iff at least one token in the batch requires executing
/// `pass_1based` (updating `per_tok_passes[i] = pass_1based` for active tokens); returns `false`
/// when every token is below `tau_loop[pass_1based - 2]` so Pass `pass_1based..=num_loops` can be
/// skipped completely with exact 0.0 difference.
pub fn decide_loopres_v2_pass_skip(gates: &[f32], per_tok_passes: &mut [usize], pass_1based: usize) -> bool {
    let mut any_continue = false;
    for (dst, &g) in per_tok_passes.iter_mut().zip(gates.iter()) {
        if g > 0.0 {
            *dst = pass_1based;
            any_continue = true;
        }
    }
    any_continue
}

/// Aggregate per-token executed pass counts (`1..=3`) into per-sequence `[p1, p2, p3]` histograms.
pub fn aggregate_loopres_pass_counts(per_tok_passes: &[usize], seq_lens: &[usize]) -> Vec<[usize; 3]> {
    let mut out = Vec::with_capacity(seq_lens.len());
    let mut off = 0usize;
    for &len in seq_lens {
        let mut counts = [0usize; 3];
        let end = (off + len).min(per_tok_passes.len());
        for &p in &per_tok_passes[off..end] {
            counts[p.clamp(1, 3) - 1] += 1;
        }
        out.push(counts);
        off = end;
    }
    out
}

#[derive(Debug, Clone)]
pub struct SiteSources {
    /// Indices into `bank` / `norm_bank` (`0` = prelude, `1 + (r-1)*S + s` = superblock `(r, s)`).
    pub bank_slots: Vec<usize>,
    /// Indices into `k_loop` (`[num_key_ids, d_res]`).
    pub key_ids: Vec<usize>,
    /// Indices into `rel_bias[site, :, :]` (`[num_rel_slots]`).
    pub rel_ids: Vec<usize>,
}

/// Exact port of `ServingLoopResRouter._compute_static_sources(pass_idx, site_idx)`.
pub fn compute_site_sources(cfg: &LoopResConfig, pass_1based: usize, site_idx: usize) -> SiteSources {
    let s_cnt = cfg.num_superblocks();
    let max_id = cfg.num_bank_slots() - 1;
    let mut bank_slots = Vec::new();
    let mut key_ids = Vec::new();
    let mut rel_ids = Vec::new();

    if cfg.loopres_include_prelude {
        bank_slots.push(0);
        key_ids.push(0);
        rel_ids.push(0);
    }
    let r_start = if cfg.loopres_window == 0 {
        1
    } else {
        pass_1based.saturating_sub(cfg.loopres_window).max(1)
    };
    for r_prev in r_start..pass_1based {
        let lag = pass_1based - r_prev;
        for s_prev in 0..s_cnt {
            let slot = cfg.bank_slot(r_prev, s_prev);
            bank_slots.push(slot);
            key_ids.push(slot.min(max_id));
            rel_ids.push((1 + lag * s_cnt + s_prev).min(max_id));
        }
    }
    if site_idx > 0 {
        let s_upper = if site_idx >= s_cnt { s_cnt } else { site_idx };
        for s_cur in 0..s_upper {
            let slot = cfg.bank_slot(pass_1based, s_cur);
            bank_slots.push(slot);
            key_ids.push(slot.min(max_id));
            rel_ids.push((1 + s_cur).min(max_id));
        }
    }
    SiteSources { bank_slots, key_ids, rel_ids }
}

/// Locate `(safetensors_path, json_path)` if `path` points to a LoopRes sidecar (returns `Ok(None)`
/// if it is a `gated_workspace` sidecar instead).
///
/// Resolves symlinked `.safetensors` paths via `fs::canonicalize` so a symlink inside a sidecar
/// directory (e.g. `zinfer_sidecars/loopres_v2_sidecar.safetensors -> ../loopres_v2_sidecar.safetensors`)
/// finds its sibling `.json` metadata automatically.
pub fn detect_loopres_paths(path: &Path) -> Result<Option<(PathBuf, PathBuf)>> {
    let candidates = if path.is_dir() {
        let mut cands = vec![
            (path.join("loopres_v2_sidecar.safetensors"), path.join("loopres_v2_sidecar.json")),
            (path.join("loopres_sidecar.safetensors"), path.join("loopres_sidecar.json")),
            (path.join("adapter.safetensors"), path.join("adapter_config.json")),
            (path.join("loop_sidecar.safetensors"), path.join("loop_sidecar.json")),
        ];
        // Also follow symlinked sidecars inside `path` to their canonical sibling `.json`.
        let mut extra = Vec::new();
        for (tp, jp) in &cands {
            if !jp.is_file()
                && tp.is_file()
                && let Ok(canon) = fs::canonicalize(tp)
                && canon != *tp
            {
                extra.push((canon.clone(), canon.with_extension("json")));
                if canon.file_stem().and_then(|s| s.to_str()) == Some("adapter") {
                    extra.push((canon.clone(), canon.with_file_name("adapter_config.json")));
                }
            }
        }
        cands.extend(extra);
        cands
    } else {
        ensure!(path.extension().is_some_and(|e| e == "safetensors"), "expected a .safetensors file or directory");
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        let mut cands = vec![(path.to_owned(), path.with_extension("json"))];
        if stem == "adapter" {
            cands.push((path.to_owned(), path.with_file_name("adapter_config.json")));
        }
        if let Ok(canon) = fs::canonicalize(path)
            && canon != path
        {
            cands.push((canon.clone(), canon.with_extension("json")));
            if canon.file_stem().and_then(|s| s.to_str()) == Some("adapter") {
                cands.push((canon.clone(), canon.with_file_name("adapter_config.json")));
            }
        }
        cands
    };
    for (tp, jp) in candidates {
        if jp.is_file() {
            let raw = fs::read(&jp).with_context(|| jp.display().to_string())?;
            let v: serde_json::Value = serde_json::from_slice(&raw).with_context(|| jp.display().to_string())?;
            let is_loopres_mode = |m: Option<&str>| matches!(m, Some("loopres" | "loopres_v2_adaptive"));
            let is_loopres = is_loopres_mode(v.get("mode").and_then(|x| x.as_str()))
                || is_loopres_mode(v.get("mixer_type").and_then(|x| x.as_str()))
                || is_loopres_mode(v.get("loop_config").and_then(|c| c.get("mode")).and_then(|x| x.as_str()));
            if is_loopres {
                return Ok(Some((tp, jp)));
            }
            return Ok(None);
        }
    }
    Ok(None)
}

#[derive(Debug)]
pub struct LoopResSidecar {
    pub path: PathBuf,
    pub cfg: LoopResConfig,
}

impl LoopResSidecar {
    pub fn open(tensor_path: PathBuf, json_path: PathBuf, arch: &ArchConfig) -> Result<Self> {
        let raw = fs::read(&json_path).with_context(|| json_path.display().to_string())?;
        let val: serde_json::Value = serde_json::from_slice(&raw).with_context(|| json_path.display().to_string())?;
        let cfg_val = val.get("loop_config").unwrap_or(&val);
        let cfg: LoopResConfig = serde_json::from_value(cfg_val.clone()).with_context(|| json_path.display().to_string())?;
        ensure!(
            matches!(cfg.mode.as_str(), "loopres" | "loopres_v2_adaptive"),
            "expected mode=\"loopres\" or \"loopres_v2_adaptive\", got {:?}",
            cfg.mode
        );
        ensure!(cfg.core_start < cfg.core_end && cfg.core_end <= arch.num_layers(), "invalid LoopRes core [{}, {})", cfg.core_start, cfg.core_end);
        ensure!(cfg.superblock_layers >= 1 && (cfg.core_end - cfg.core_start).is_multiple_of(cfg.superblock_layers),
            "core length {} must be divisible by superblock_layers {}", cfg.core_end - cfg.core_start, cfg.superblock_layers);
        ensure!(cfg.num_loops >= 2 && cfg.num_loops <= cfg.max_loops, "num_loops {} must be in 2..={}", cfg.num_loops, cfg.max_loops);
        ensure!(cfg.hc_count == arch.hc_count && cfg.hidden_size == arch.hidden_size, "LoopRes geometry mismatch with bundle arch");
        ensure!(cfg.loopres_num_heads >= 1 && cfg.d_res().is_multiple_of(cfg.loopres_num_heads),
            "d_res {} must be divisible by loopres_num_heads {}", cfg.d_res(), cfg.loopres_num_heads);
        ensure!(tensor_path.is_file(), "missing {}", tensor_path.display());
        let sidecar = Self { path: tensor_path, cfg };
        sidecar.loop_config().validate(arch)?;
        Ok(sidecar)
    }

    pub fn loop_config(&self) -> LoopConfig {
        let mut lp = LoopConfig::hua35b();
        lp.mode = LoopMode::LoopRes;
        lp.core_start = self.cfg.core_start;
        lp.core_end = self.cfg.core_end;
        lp.loop_steps = self.cfg.num_loops;
        lp.max_loops = self.cfg.max_loops;
        // Mission #52 P0: Under `cache_policy = "preview_p1"`, Pass `r >= 2` attends read-only
        // to Pass 1's KV cache (+ Pass `r` current-token KV), so extra per-pass QSA KV layers
        // are unneeded and early-exit never leaves unwritten KV holes.
        lp.flashloop_share_base_kv = self.cfg.is_preview_p1();
        lp.cram_checkpoints.clear();
        lp.probformer = false;
        lp.halt_mode = HaltMode::Off;
        lp
    }
}

struct SiteDeviceWeights {
    pass_1based: usize,
    site_idx: usize,
    sources: SiteSources,
    k_loop_g: DeviceVec,   // [K * H * d_h]
    rel_bias_g: DeviceVec, // [H * K]
    w_pseudo: DeviceVec,   // [d_res]
}

struct QueryProj {
    a: DeviceLinear, // [rank, d_res] F32
    b: DeviceLinear, // [d_res, rank] F32
}

/// Mission #13 (`GDHCLoopBridge`, `arXiv:2612.29156`, ICLR 2027):
/// Optional zero-init `Decay + Rank-1 Write-Aligned Erase` (`alpha_r, beta_r, k_r`) across the
/// `hc`-stream hyper-connection residual at the `LoopRes-v2` loop-entry boundary (`pass >= 2`):
///   `H'[t, c, d] = alpha_r[c] * H[t, c, d] - beta_r * k_hat[c] * sum_j (k_hat[j] * H[t, j, d])`
///
/// Invariants:
/// - **Exact zero-init identity:** `alpha_r = 1.0` (or `alpha_decay = 0.0`), `beta_r = 0.0` -> `H' == H` bit-exact (`0.0` diff).
/// - **Exact no-op / 0 VRAM overhead when absent** from `loopres_v2_sidecar.safetensors`.
/// - **NEVER mutates frozen base `mHC` tensors:** operates solely on transient `res [T, hc, D]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GdhcLoopBridgeHost {
    pub num_pass_slots: usize,
    pub hc_count: usize,
    /// Per-pass retention vector `[num_pass_slots, hc]` in `[0.0, 1.0]` (`1.0` = full retention).
    pub alpha_r: Vec<f32>,
    /// Per-pass rank-1 erase strength `[num_pass_slots]` in `[0.0, 2.0]` (`0.0` = zero erase).
    pub beta_r: Vec<f32>,
    /// Per-pass unit-normalized write-aligned erase key `[num_pass_slots, hc]` (`0` when `||k_r|| <= 1e-8`).
    pub k_hat_r: Vec<f32>,
}

impl GdhcLoopBridgeHost {
    /// Zero-init identity bridge (`alpha_r = 1.0`, `beta_r = 0.0`, `k_hat_r = 0.0` -> exact `0.0` diff).
    pub fn zero_init(num_pass_slots: usize, hc_count: usize) -> Result<Self> {
        ensure!(num_pass_slots >= 1 && (1..=16).contains(&hc_count), "invalid GDHC geometry");
        Ok(Self {
            num_pass_slots,
            hc_count,
            alpha_r: vec![1.0_f32; num_pass_slots * hc_count],
            beta_r: vec![0.0_f32; num_pass_slots],
            k_hat_r: vec![0.0_f32; num_pass_slots * hc_count],
        })
    }

    pub fn from_raw(
        num_pass_slots: usize,
        hc_count: usize,
        alpha_r: Vec<f32>,
        beta_r: Vec<f32>,
        k_r: Vec<f32>,
    ) -> Result<Self> {
        ensure!(num_pass_slots >= 1 && (1..=16).contains(&hc_count), "invalid GDHC geometry");
        ensure!(alpha_r.len() == num_pass_slots * hc_count, "gdhc alpha_r len mismatch");
        ensure!(beta_r.len() == num_pass_slots, "gdhc beta_r len mismatch");
        ensure!(k_r.len() == num_pass_slots * hc_count, "gdhc k_r len mismatch");
        for &a in &alpha_r {
            ensure!(a.is_finite() && (0.0..=1.0).contains(&a), "gdhc alpha_r {a} must be in [0, 1]");
        }
        for &b in &beta_r {
            ensure!(b.is_finite() && (0.0..=2.0).contains(&b), "gdhc beta_r {b} must be in [0, 2]");
        }
        let mut k_hat_r = vec![0.0_f32; num_pass_slots * hc_count];
        for p in 0..num_pass_slots {
            let src = &k_r[p * hc_count..(p + 1) * hc_count];
            let dst = &mut k_hat_r[p * hc_count..(p + 1) * hc_count];
            let norm = src.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 1e-8 {
                let inv = 1.0 / norm;
                for c in 0..hc_count {
                    dst[c] = src[c] * inv;
                }
            }
        }
        Ok(Self { num_pass_slots, hc_count, alpha_r, beta_r, k_hat_r })
    }

    /// Optional loader from `loopres_v2_sidecar.safetensors`: returns `Ok(None)` with 0 overhead
    /// if neither `loopres.gdhc.alpha_r` nor `loopres.gdhc.alpha_decay` is present.
    pub fn from_safetensors_opt(st: &SafeTensors<'_>, num_pass_slots: usize, hc_count: usize) -> Result<Option<Self>> {
        let has_alpha_r = st.tensor("loopres.gdhc.alpha_r").is_ok();
        let has_alpha_decay = st.tensor("loopres.gdhc.alpha_decay").is_ok();
        if !has_alpha_r && !has_alpha_decay {
            return Ok(None);
        }
        let alpha_r = if has_alpha_r {
            read_f32_tensor(st, "loopres.gdhc.alpha_r", num_pass_slots * hc_count)?
        } else {
            read_f32_tensor(st, "loopres.gdhc.alpha_decay", num_pass_slots * hc_count)?
                .into_iter()
                .map(|d| (1.0 - d).clamp(0.0, 1.0))
                .collect()
        };
        let beta_r = read_f32_tensor(st, "loopres.gdhc.beta_r", num_pass_slots)?;
        let k_r = read_f32_tensor(st, "loopres.gdhc.k_r", num_pass_slots * hc_count)?;
        Ok(Some(Self::from_raw(num_pass_slots, hc_count, alpha_r, beta_r, k_r)?))
    }

    /// Load GDHC LoopBridge tensors embedded in `st`, or else from a sibling
    /// `loopres_gdhc_bridge.safetensors` alongside `sidecar_path` (or its canonical target).
    pub fn from_sidecar_or_sibling(
        sidecar_path: &Path,
        st: &SafeTensors<'_>,
        num_pass_slots: usize,
        hc_count: usize,
    ) -> Result<Option<Self>> {
        if let Some(host) = Self::from_safetensors_opt(st, num_pass_slots, hc_count)? {
            return Ok(Some(host));
        }
        let mut candidates = vec![sidecar_path.with_file_name("loopres_gdhc_bridge.safetensors")];
        if let Ok(canon) = fs::canonicalize(sidecar_path) {
            let c_sib = canon.with_file_name("loopres_gdhc_bridge.safetensors");
            if c_sib != candidates[0] {
                candidates.push(c_sib);
            }
        }
        for sib in candidates {
            if sib.is_file() {
                let bytes = fs::read(&sib)
                    .with_context(|| format!("reading sibling GDHC bridge {}", sib.display()))?;
                let sib_st = SafeTensors::deserialize(&bytes)
                    .with_context(|| format!("parsing sibling GDHC bridge {}", sib.display()))?;
                if let Some(host) = Self::from_safetensors_opt(&sib_st, num_pass_slots, hc_count)? {
                    return Ok(Some(host));
                }
            }
        }
        Ok(None)
    }

    pub fn is_identity(&self) -> bool {
        self.alpha_r.iter().all(|&a| (a - 1.0).abs() <= 1e-7) && self.beta_r.iter().all(|&b| b.abs() <= 1e-7)
    }

    /// Verify non-expansive spectral stability bound `0 <= beta_r <= 2 * min_c(alpha_r[c])` per pass.
    pub fn is_non_expansive(&self) -> bool {
        for p in 0..self.num_pass_slots {
            let a_min = self.alpha_r[p * self.hc_count..(p + 1) * self.hc_count]
                .iter()
                .copied()
                .fold(1.0_f32, f32::min);
            if self.beta_r[p] > 2.0 * a_min + 1e-6 {
                return false;
            }
        }
        true
    }

    /// Exact CPU reference matching `zf_loopres_gdhc_bridge_f32` in-place on `res [T, hc, D]`.
    pub fn apply_in_place(&self, pass_1based: usize, res: &mut [f32], t: usize, d: usize) -> Result<()> {
        ensure!(pass_1based >= 2, "GDHCLoopBridge applies only at loop-entry passes >= 2");
        let hc = self.hc_count;
        ensure!(res.len() == t * hc * d, "res len {} != {}", res.len(), t * hc * d);
        let p = (pass_1based - 2).min(self.num_pass_slots - 1);
        let alpha = &self.alpha_r[p * hc..(p + 1) * hc];
        let khat = &self.k_hat_r[p * hc..(p + 1) * hc];
        let beta = self.beta_r[p];
        let mut h_vals = [0.0_f32; 16];
        for ti in 0..t {
            for di in 0..d {
                let mut proj = 0.0_f32;
                for c in 0..hc {
                    let hv = res[(ti * hc + c) * d + di];
                    h_vals[c] = hv;
                    proj += khat[c] * hv;
                }
                let erase = beta * proj;
                for c in 0..hc {
                    res[(ti * hc + c) * d + di] = alpha[c] * h_vals[c] - erase * khat[c];
                }
            }
        }
        Ok(())
    }
}

struct GdhcPassDevice {
    alpha_r: DeviceVec, // [hc]
    k_hat_r: DeviceVec, // [hc]
    beta_r: f32,
}

struct GdhcLoopBridgeGpu {
    passes: Vec<GdhcPassDevice>,
    bytes: usize,
}

struct DepthGatePassDevice {
    w1_pre: DeviceLinear,   // [hid, d_res] F32
    w1_cur: DeviceLinear,   // [hid, d_res] F32
    w1_delta: DeviceLinear, // [hid, hc] F32
    b1: DeviceVec,          // [hid] F32
    w2: DeviceLinear,       // [1, hid] F32
    b2: f32,
    tau: f32,
}

struct LoopResV2AdaptiveGpu {
    norm_pre_scale: DeviceVec,       // [d_res] = 1.0 + depth_gate.norm_pre.weight
    norm_cur_scale: DeviceVec,       // [d_res] = 1.0 + depth_gate.norm_cur.weight
    tanh_exit_alpha: Vec<DeviceVec>, // [num_pass_slots] of [d_res]
    passes: Vec<DepthGatePassDevice>,
    hid: usize,
    bytes: usize,
}

struct FinalLoopMixtureGpu {
    delta_branch: DeviceVec,         // [D]
    norm_scale: DeviceVec,           // [D] = 1.0 + loopres.flm.norm.weight
    w_gate_in: Option<DeviceLinear>, // [gate_hidden, D] when gate_hidden > 0
    b_gate_in: Option<DeviceVec>,    // [gate_hidden] when gate_hidden > 0
    w_gate: DeviceLinear,            // [1, D or gate_hidden]
    b_gate: f32,
    gate_hidden: usize,
    branch_scale: f32,
    rms_norm_eps: f32,
    bytes: usize,
}

struct LoopResV22InputMixerGpu {
    alpha_tanh: Vec<f32>,  // [P_max] = tanh(alpha_raw)
    norm_scale: DeviceVec, // [D] = 1.0 + loopres.v22.mem.norm.weight
    w_q: DeviceLinear,     // [R, D]
    w_k: DeviceLinear,     // [R, D]
    w_v: DeviceLinear,     // [R, D]
    w_o: DeviceLinear,     // [D, R]
    slot_bias: DeviceVec,  // [H_m * M_max]
    w_out_gate: DeviceVec, // [R]
    b_out_gate: f32,
    max_mem_slots: usize,
    mem_rank: usize,
    mem_num_heads: usize,
    rms_norm_eps: f32,
    bytes: usize,
}

struct HaltGatePassDevice {
    w1: DeviceLinear, // [H_h, D]
    b1: DeviceVec,    // [H_h]
    w2: DeviceLinear, // [1, H_h]
    b2: f32,
}

struct LoopResV22HaltGateGpu {
    norm_scale: DeviceVec, // [D] = 1.0 + loopres.v22.halt.norm.weight
    passes: Vec<HaltGatePassDevice>,
    halt_hidden: usize,
    halt_tau: f32,
    rms_norm_eps: f32,
    bytes: usize,
}

pub struct LoopResWeights {
    pub cfg: LoopResConfig,
    norm_key_scale: DeviceVec,             // [hc * D] = 1.0 + norm_key.weight
    norm_query_scale: Option<DeviceVec>,   // [hc * D] = 1.0 + norm_query.weight
    query_projs: Vec<QueryProj>,           // [num_sites] (empty when query_rank == 0)
    sites: Vec<SiteDeviceWeights>,         // indexed by (pass - 2) * num_sites + site_idx
    gdhc: Option<GdhcLoopBridgeGpu>,       // None => 0 bytes VRAM & exact no-op
    v2_adaptive: Option<LoopResV2AdaptiveGpu>, // Some when `loopres.exit_alpha` present
    flm: Option<FinalLoopMixtureGpu>,          // None => 0 bytes VRAM & exact 0.0 bypass
    v22_mixer: Option<LoopResV22InputMixerGpu>,// None => 0 bytes VRAM & exact 0.0 bypass
    v22_halt: Option<LoopResV22HaltGateGpu>,   // None => 0 bytes VRAM & exact 0.0 bypass
    pub bytes: usize,
}

fn read_f32_tensor(st: &SafeTensors<'_>, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let t = st.tensor(name).with_context(|| name.to_owned())?;
    let got_len: usize = t.shape().iter().product();
    ensure!(got_len == expected_len, "{name}: expected {expected_len} elems, got {:?} ({got_len})", t.shape());
    match t.dtype() {
        Dtype::F32 => Ok(t.data().chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect()),
        Dtype::BF16 => Ok(t.data().chunks_exact(2).map(|x| bf16::from_bits(u16::from_le_bytes(x.try_into().unwrap())).to_f32()).collect()),
        other => bail!("{name}: unsupported dtype {other:?} (expected F32 or BF16)"),
    }
}

impl LoopResWeights {
    pub fn load(sidecar: &LoopResSidecar) -> Result<Self> {
        let raw = fs::read(&sidecar.path).with_context(|| sidecar.path.display().to_string())?;
        let st = SafeTensors::deserialize(&raw)?;
        let c = &sidecar.cfg;
        let d_res = c.d_res();
        let num_sites = c.num_sites();
        let num_pass_slots = c.num_pass_slots();
        let num_key_ids = c.num_bank_slots();
        let h = c.loopres_num_heads;
        let d_h = c.head_dim();
        let mut bytes = 0usize;

        let nk_raw = read_f32_tensor(&st, "loopres.norm_key.weight", d_res)?;
        let nk_scale: Vec<f32> = nk_raw.into_iter().map(|v| 1.0 + v).collect();
        let norm_key_scale = DeviceVec::from_slice(&nk_scale)?;
        bytes += d_res * 4;

        let (norm_query_scale, query_projs) = if c.loopres_query_rank > 0 {
            let nq_raw = read_f32_tensor(&st, "loopres.norm_query.weight", d_res)?;
            let nq_scale: Vec<f32> = nq_raw.into_iter().map(|v| 1.0 + v).collect();
            let nqs = DeviceVec::from_slice(&nq_scale)?;
            bytes += d_res * 4;
            let mut projs = Vec::with_capacity(num_sites);
            for s in 0..num_sites {
                let a_vals = read_f32_tensor(&st, &format!("loopres.A_q.{s}"), c.loopres_query_rank * d_res)?;
                let b_vals = read_f32_tensor(&st, &format!("loopres.B_q.{s}"), d_res * c.loopres_query_rank)?;
                let a = DeviceLinear::from_f32(&a_vals, c.loopres_query_rank, d_res)?;
                let b = DeviceLinear::from_f32(&b_vals, d_res, c.loopres_query_rank)?;
                bytes += a.bytes() + b.bytes();
                projs.push(QueryProj { a, b });
            }
            (Some(nqs), projs)
        } else {
            (None, Vec::new())
        };

        let k_loop_host = read_f32_tensor(&st, "loopres.k_loop", num_key_ids * d_res)?;
        let w_pseudo_host = read_f32_tensor(&st, "loopres.w_pseudo", num_pass_slots * num_sites * d_res)?;
        let rel_bias_host = read_f32_tensor(&st, "loopres.rel_bias", num_sites * h * num_key_ids)?;

        let mut sites = Vec::with_capacity(num_pass_slots * num_sites);
        for pass_1based in 2..=c.max_loops {
            let p_idx = (pass_1based - 2).min(num_pass_slots - 1);
            for site_idx in 0..num_sites {
                let src = compute_site_sources(c, pass_1based, site_idx);
                let k_cnt = src.bank_slots.len();
                let mut k_g = Vec::with_capacity(k_cnt * d_res);
                for &kid in &src.key_ids {
                    k_g.extend_from_slice(&k_loop_host[kid * d_res..(kid + 1) * d_res]);
                }
                let mut b_g = Vec::with_capacity(h * k_cnt);
                for hi in 0..h {
                    let row_base = (site_idx * h + hi) * num_key_ids;
                    for &rid in &src.rel_ids {
                        b_g.push(rel_bias_host[row_base + rid]);
                    }
                }
                let wp_base = (p_idx * num_sites + site_idx) * d_res;
                let w_pseudo = DeviceVec::from_slice(&w_pseudo_host[wp_base..wp_base + d_res])?;
                let k_loop_g = DeviceVec::from_slice(&k_g)?;
                let rel_bias_g = DeviceVec::from_slice(&b_g)?;
                bytes += (k_g.len() + b_g.len() + d_res) * 4;
                debug_assert_eq!(k_g.len(), k_cnt * h * d_h);
                sites.push(SiteDeviceWeights {
                    pass_1based,
                    site_idx,
                    sources: src,
                    k_loop_g,
                    rel_bias_g,
                    w_pseudo,
                });
            }
        }
        let gdhc = if let Some(host) =
            GdhcLoopBridgeHost::from_sidecar_or_sibling(&sidecar.path, &st, num_pass_slots, c.hc_count)?
        {
            let mut passes = Vec::with_capacity(num_pass_slots);
            let mut g_bytes = 0usize;
            for p in 0..num_pass_slots {
                let a_slice = &host.alpha_r[p * c.hc_count..(p + 1) * c.hc_count];
                let k_slice = &host.k_hat_r[p * c.hc_count..(p + 1) * c.hc_count];
                passes.push(GdhcPassDevice {
                    alpha_r: DeviceVec::from_slice(a_slice)?,
                    k_hat_r: DeviceVec::from_slice(k_slice)?,
                    beta_r: host.beta_r[p],
                });
                g_bytes += 2 * c.hc_count * 4;
            }
            bytes += g_bytes;
            Some(GdhcLoopBridgeGpu { passes, bytes: g_bytes })
        } else {
            None
        };

        // Mission #15: Exact LoopRes-v2 `AdaptiveDepthGate` + `tanh(exit_alpha)` exit blend.
        // Loaded whenever `loopres.exit_alpha` is present in the sidecar safetensors; v1 sidecars
        // (and legacy unit tests without `exit_alpha`) stay untouched at 0 extra VRAM.
        let v2_adaptive = if st.tensor("loopres.exit_alpha").is_ok() {
            let exit_alpha_all = read_f32_tensor(&st, "loopres.exit_alpha", num_pass_slots * d_res)?;
            let mut tanh_exit_alpha = Vec::with_capacity(num_pass_slots);
            let mut v2_bytes = 0usize;
            for p in 0..num_pass_slots {
                let ta: Vec<f32> = exit_alpha_all[p * d_res..(p + 1) * d_res]
                    .iter()
                    .map(|&v| v.tanh())
                    .collect();
                tanh_exit_alpha.push(DeviceVec::from_slice(&ta)?);
                v2_bytes += d_res * 4;
            }
            let np_scale: Vec<f32> = read_f32_tensor(&st, "loopres.depth_gate.norm_pre.weight", d_res)?
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let nc_scale: Vec<f32> = read_f32_tensor(&st, "loopres.depth_gate.norm_cur.weight", d_res)?
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let norm_pre_scale = DeviceVec::from_slice(&np_scale)?;
            let norm_cur_scale = DeviceVec::from_slice(&nc_scale)?;
            v2_bytes += 2 * d_res * 4;

            let hid = st
                .tensor("loopres.depth_gate.b1.0")
                .map(|t| t.shape().iter().product::<usize>())
                .unwrap_or(c.depth_gate_hidden);
            ensure!(hid >= 1, "loopres_v2 depth_gate_hidden must be >= 1");

            let mut passes = Vec::with_capacity(num_pass_slots);
            for p in 0..num_pass_slots {
                let w1_pre_h = read_f32_tensor(&st, &format!("loopres.depth_gate.w1_pre.{p}"), hid * d_res)?;
                let w1_cur_h = read_f32_tensor(&st, &format!("loopres.depth_gate.w1_cur.{p}"), hid * d_res)?;
                let w1_delta_h = read_f32_tensor(&st, &format!("loopres.depth_gate.w1_delta.{p}"), hid * c.hc_count)?;
                let b1_h = read_f32_tensor(&st, &format!("loopres.depth_gate.b1.{p}"), hid)?;
                let w2_h = read_f32_tensor(&st, &format!("loopres.depth_gate.w2.{p}"), hid)?;
                let b2_h = read_f32_tensor(&st, &format!("loopres.depth_gate.b2.{p}"), 1)?;

                let w1_pre = DeviceLinear::from_f32(&w1_pre_h, hid, d_res)?;
                let w1_cur = DeviceLinear::from_f32(&w1_cur_h, hid, d_res)?;
                let w1_delta = DeviceLinear::from_f32(&w1_delta_h, hid, c.hc_count)?;
                let b1 = DeviceVec::from_slice(&b1_h)?;
                let w2 = DeviceLinear::from_f32(&w2_h, 1, hid)?;
                let tau = c.tau_loop.get(p).copied().unwrap_or(0.5);
                v2_bytes += w1_pre.bytes() + w1_cur.bytes() + w1_delta.bytes() + hid * 4 + w2.bytes();
                passes.push(DepthGatePassDevice { w1_pre, w1_cur, w1_delta, b1, w2, b2: b2_h[0], tau });
            }
            bytes += v2_bytes;
            Some(LoopResV2AdaptiveGpu {
                norm_pre_scale,
                norm_cur_scale,
                tanh_exit_alpha,
                passes,
                hid,
                bytes: v2_bytes,
            })
        } else {
            None
        };

        let d = c.hidden_size;
        let flm = if let Some(flm_cfg) = c.final_loop_mixture.as_ref().filter(|x| x.enabled)
            && st.tensor("loopres.flm.delta_branch").is_ok()
        {
            let delta_h = read_f32_tensor(&st, "loopres.flm.delta_branch", d)?;
            let norm_h: Vec<f32> = read_f32_tensor(&st, "loopres.flm.norm.weight", d)?
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let b_gate_h = read_f32_tensor(&st, "loopres.flm.b_gate", 1)?;
            let gh = flm_cfg.gate_hidden;
            let (w_gate_in, b_gate_in, w_gate, flm_bytes) = if gh > 0 {
                let wgi_h = read_f32_tensor(&st, "loopres.flm.w_gate_in", gh * d)?;
                let bgi_h = read_f32_tensor(&st, "loopres.flm.b_gate_in", gh)?;
                let wg_h = read_f32_tensor(&st, "loopres.flm.w_gate", gh)?;
                let wgi = DeviceLinear::from_f32(&wgi_h, gh, d)?;
                let bgi = DeviceVec::from_slice(&bgi_h)?;
                let wg = DeviceLinear::from_f32(&wg_h, 1, gh)?;
                let b = d * 4 + d * 4 + wgi.bytes() + gh * 4 + wg.bytes();
                (Some(wgi), Some(bgi), wg, b)
            } else {
                let wg_h = read_f32_tensor(&st, "loopres.flm.w_gate", d)?;
                let wg = DeviceLinear::from_f32(&wg_h, 1, d)?;
                let b = d * 4 + d * 4 + wg.bytes();
                (None, None, wg, b)
            };
            bytes += flm_bytes;
            Some(FinalLoopMixtureGpu {
                delta_branch: DeviceVec::from_slice(&delta_h)?,
                norm_scale: DeviceVec::from_slice(&norm_h)?,
                w_gate_in,
                b_gate_in,
                w_gate,
                b_gate: b_gate_h[0],
                gate_hidden: gh,
                branch_scale: flm_cfg.branch_scale,
                rms_norm_eps: flm_cfg.rms_norm_eps,
                bytes: flm_bytes,
            })
        } else {
            None
        };

        let v22_mixer = if let Some(v22_cfg) = c.loopres_v22.as_ref().filter(|x| x.enabled)
            && st.tensor("loopres.v22.alpha_raw").is_ok()
        {
            ensure!(
                v22_cfg.max_mem_slots > 0 && v22_cfg.max_mem_slots <= 16
                    && v22_cfg.mem_num_heads > 0
                    && v22_cfg.mem_rank > 0
                    && v22_cfg.mem_rank % v22_cfg.mem_num_heads == 0
                    && v22_cfg.max_passes > 0,
                "invalid LoopResV22Config dimensions: {v22_cfg:?}"
            );
            let p_max = v22_cfg.max_passes;
            let r = v22_cfg.mem_rank;
            let h_m = v22_cfg.mem_num_heads;
            let m_max = v22_cfg.max_mem_slots;
            let alpha_tanh: Vec<f32> = read_f32_tensor(&st, "loopres.v22.alpha_raw", p_max)?
                .into_iter()
                .map(f32::tanh)
                .collect();
            let norm_h: Vec<f32> = read_f32_tensor(&st, "loopres.v22.mem.norm.weight", d)?
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let w_q = DeviceLinear::from_f32(&read_f32_tensor(&st, "loopres.v22.mem.w_q", r * d)?, r, d)?;
            let w_k = DeviceLinear::from_f32(&read_f32_tensor(&st, "loopres.v22.mem.w_k", r * d)?, r, d)?;
            let w_v = DeviceLinear::from_f32(&read_f32_tensor(&st, "loopres.v22.mem.w_v", r * d)?, r, d)?;
            let w_o = DeviceLinear::from_f32(&read_f32_tensor(&st, "loopres.v22.mem.w_o", d * r)?, d, r)?;
            let sb_h = read_f32_tensor(&st, "loopres.v22.mem.slot_bias", h_m * m_max)?;
            let wog_h = read_f32_tensor(&st, "loopres.v22.mem.w_out_gate", r)?;
            let bog_h = read_f32_tensor(&st, "loopres.v22.mem.b_out_gate", 1)?;
            let m_bytes = d * 4 + w_q.bytes() + w_k.bytes() + w_v.bytes() + w_o.bytes() + (h_m * m_max + r) * 4;
            bytes += m_bytes;
            Some(LoopResV22InputMixerGpu {
                alpha_tanh,
                norm_scale: DeviceVec::from_slice(&norm_h)?,
                w_q,
                w_k,
                w_v,
                w_o,
                slot_bias: DeviceVec::from_slice(&sb_h)?,
                w_out_gate: DeviceVec::from_slice(&wog_h)?,
                b_out_gate: bog_h[0],
                max_mem_slots: m_max,
                mem_rank: r,
                mem_num_heads: h_m,
                rms_norm_eps: v22_cfg.rms_norm_eps,
                bytes: m_bytes,
            })
        } else {
            None
        };

        let v22_halt = if let Some(v22_cfg) = c.loopres_v22.as_ref().filter(|x| x.enabled)
            && st.tensor("loopres.v22.halt.norm.weight").is_ok()
        {
            ensure!(v22_cfg.halt_hidden > 0 && v22_cfg.max_passes > 0, "invalid LoopResV22 halt config");
            let p_max = v22_cfg.max_passes;
            let h_h = v22_cfg.halt_hidden;
            let norm_h: Vec<f32> = read_f32_tensor(&st, "loopres.v22.halt.norm.weight", d)?
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let mut passes = Vec::with_capacity(p_max);
            let mut h_bytes = d * 4;
            for p in 0..p_max {
                let w1 = DeviceLinear::from_f32(&read_f32_tensor(&st, &format!("loopres.v22.halt.w1.{p}"), h_h * d)?, h_h, d)?;
                let b1 = DeviceVec::from_slice(&read_f32_tensor(&st, &format!("loopres.v22.halt.b1.{p}"), h_h)?)?;
                let w2 = DeviceLinear::from_f32(&read_f32_tensor(&st, &format!("loopres.v22.halt.w2.{p}"), h_h)?, 1, h_h)?;
                let b2 = read_f32_tensor(&st, &format!("loopres.v22.halt.b2.{p}"), 1)?[0];
                h_bytes += w1.bytes() + h_h * 4 + w2.bytes();
                passes.push(HaltGatePassDevice { w1, b1, w2, b2 });
            }
            bytes += h_bytes;
            Some(LoopResV22HaltGateGpu {
                norm_scale: DeviceVec::from_slice(&norm_h)?,
                passes,
                halt_hidden: h_h,
                halt_tau: v22_cfg.halt_tau,
                rms_norm_eps: v22_cfg.rms_norm_eps,
                bytes: h_bytes,
            })
        } else {
            None
        };

        Ok(Self {
            cfg: c.clone(),
            norm_key_scale,
            norm_query_scale,
            query_projs,
            sites,
            gdhc,
            v2_adaptive,
            flm,
            v22_mixer,
            v22_halt,
            bytes,
        })
    }

    pub fn scratch(&self, max_tokens: usize) -> Result<LoopResScratch> {
        let c = &self.cfg;
        let d = c.hidden_size;
        let d_res = c.d_res();
        let slot_bytes = max_tokens * d_res * 4;
        let n_slots = c.num_bank_slots();
        let mut bank = Vec::with_capacity(n_slots);
        let mut norm_bank = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            bank.push(DeviceBuffer::alloc(slot_bytes)?);
            norm_bank.push(DeviceBuffer::alloc(slot_bytes)?);
        }
        let mut site_v_ptrs = Vec::with_capacity(self.sites.len());
        let mut site_vn_ptrs = Vec::with_capacity(self.sites.len());
        for site in &self.sites {
            let vp: Vec<u64> = site.sources.bank_slots.iter().map(|&i| bank[i].ptr() as usize as u64).collect();
            let vnp: Vec<u64> = site.sources.bank_slots.iter().map(|&i| norm_bank[i].ptr() as usize as u64).collect();
            site_v_ptrs.push(DeviceBuffer::from_slice(&vp)?);
            site_vn_ptrs.push(DeviceBuffer::from_slice(&vnp)?);
        }
        let q_norm = DeviceBuffer::alloc(slot_bytes)?;
        let q_low = DeviceBuffer::alloc((max_tokens * c.loopres_query_rank.max(1)) * 4)?;
        let q = DeviceBuffer::alloc(slot_bytes)?;
        let v2_scratch = if let Some(v2) = &self.v2_adaptive {
            Some(LoopResV2Scratch {
                h_prev_out: DeviceBuffer::alloc(slot_bytes)?,
                dg_norm_pre: DeviceBuffer::alloc(slot_bytes)?,
                dg_norm_cur: DeviceBuffer::alloc(slot_bytes)?,
                dg_delta_rms: DeviceBuffer::alloc(max_tokens * c.hc_count * 4)?,
                dg_hid: DeviceBuffer::alloc(max_tokens * v2.hid * 4)?,
                dg_logits: DeviceBuffer::alloc(max_tokens * 4)?,
                dg_g: DeviceBuffer::alloc(max_tokens * 4)?,
                h_dg_g: PinnedBuffer::new(max_tokens)?,
            })
        } else {
            None
        };
        let flm_scratch = if let Some(flm) = &self.flm {
            Some(FinalLoopMixtureScratch {
                h_in: DeviceBuffer::alloc(slot_bytes)?,
                y_unshifted: DeviceBuffer::alloc(slot_bytes)?,
                norm_d: DeviceBuffer::alloc(max_tokens * d * 4)?,
                gate_hid: if flm.gate_hidden > 0 {
                    Some(DeviceBuffer::alloc(max_tokens * flm.gate_hidden * 4)?)
                } else {
                    None
                },
                gate_logits: DeviceBuffer::alloc(max_tokens * 4)?,
            })
        } else {
            None
        };
        let v22_mixer_scratch = if let Some(mx) = &self.v22_mixer {
            Some(LoopResV22InputMixerScratch {
                h_curr: DeviceBuffer::alloc(slot_bytes)?,
                norm_d: DeviceBuffer::alloc(max_tokens * d * 4)?,
                q: DeviceBuffer::alloc(max_tokens * mx.mem_rank * 4)?,
                k_ring: DeviceBuffer::alloc(mx.max_mem_slots * max_tokens * mx.mem_rank * 4)?,
                v_ring: DeviceBuffer::alloc(mx.max_mem_slots * max_tokens * mx.mem_rank * 4)?,
                ctx_gated: DeviceBuffer::alloc(max_tokens * mx.mem_rank * 4)?,
                delta_d: DeviceBuffer::alloc(max_tokens * d * 4)?,
                max_tokens,
            })
        } else {
            None
        };
        let v22_halt_scratch = if let Some(ht) = &self.v22_halt {
            Some(LoopResV22HaltGateScratch {
                frozen_out: DeviceBuffer::alloc(slot_bytes)?,
                norm_d: DeviceBuffer::alloc(max_tokens * d * 4)?,
                hid: DeviceBuffer::alloc(max_tokens * ht.halt_hidden * 4)?,
                logits: DeviceBuffer::alloc(max_tokens * 4)?,
                p_halt: DeviceBuffer::alloc(max_tokens * 4)?,
                active_mask: DeviceBuffer::alloc(max_tokens.max(1))?,
            })
        } else {
            None
        };
        Ok(LoopResScratch {
            bank,
            norm_bank,
            site_v_ptrs,
            site_vn_ptrs,
            q_norm,
            q_low,
            q,
            v2: v2_scratch,
            flm: flm_scratch,
            v22_mixer: v22_mixer_scratch,
            v22_halt: v22_halt_scratch,
        })
    }

    /// Store `src [T, hc, D]` into `bank[slot]` and precompute its per-stream RMSNorm into `norm_bank[slot]`.
    pub fn store_bank(
        &self,
        stream: &Stream,
        scratch: &LoopResScratch,
        slot: usize,
        src: *const f32,
        t: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let bytes = t * c.d_res() * 4;
        let dst = scratch.bank[slot].as_ptr::<f32>();
        let dst_norm = scratch.norm_bank[slot].as_ptr::<f32>();
        unsafe {
            stream.d2d(dst.cast(), src.cast(), bytes)?;
            kcheck(
                ffi::zf_loopres_rmsnorm_per_stream(
                    dst,
                    self.norm_key_scale.ptr(),
                    dst_norm,
                    t as i32,
                    c.hc_count as i32,
                    c.hidden_size as i32,
                    c.rms_norm_eps,
                    stream.raw(),
                ),
                "zf_loopres_rmsnorm_per_stream(key)",
            )?;
        }
        Ok(())
    }

    /// Execute LoopRes routing for `(pass_1based, site_idx)` and write result `[T, hc, D]` to `out`.
    pub fn route(
        &self,
        stream: &Stream,
        blas: &Cublas,
        scratch: &LoopResScratch,
        pass_1based: usize,
        site_idx: usize,
        out: *mut f32,
        t: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let num_sites = c.num_sites();
        let idx = (pass_1based - 2) * num_sites + site_idx;
        let site = &self.sites[idx];
        debug_assert_eq!((site.pass_1based, site.site_idx), (pass_1based, site_idx));
        let d_res = c.d_res();
        let q_ptr = scratch.q.as_ptr::<f32>();
        let st = stream.raw();

        if c.loopres_query_rank > 0 {
            let last_slot = *site.sources.bank_slots.last().expect("non-empty LoopRes sources");
            let h_curr = scratch.bank[last_slot].as_ptr::<f32>();
            let nqs = self.norm_query_scale.as_ref().expect("norm_query_scale");
            let proj = &self.query_projs[site_idx];
            let rank = c.loopres_query_rank;
            unsafe {
                kcheck(
                    ffi::zf_loopres_rmsnorm_per_stream(
                        h_curr,
                        nqs.ptr(),
                        scratch.q_norm.as_ptr(),
                        t as i32,
                        c.hc_count as i32,
                        c.hidden_size as i32,
                        c.rms_norm_eps,
                        st,
                    ),
                    "zf_loopres_rmsnorm_per_stream(query)",
                )?;
            }
            blas.gemm_f32_nt(
                t,
                rank,
                d_res,
                scratch.q_norm.as_ptr(),
                d_res,
                proj.a.zf().data.cast(),
                d_res,
                scratch.q_low.as_ptr(),
                rank,
                0.0,
            )?;
            unsafe {
                kcheck(ffi::zf_loopres_silu_inplace(scratch.q_low.as_ptr(), (t * rank) as i64, st), "zf_loopres_silu_inplace")?;
            }
            blas.gemm_f32_nt(
                t,
                d_res,
                rank,
                scratch.q_low.as_ptr(),
                rank,
                proj.b.zf().data.cast(),
                rank,
                q_ptr,
                d_res,
                0.0,
            )?;
            unsafe {
                kcheck(
                    ffi::zf_loopres_add_bias_row(q_ptr, site.w_pseudo.ptr(), t as i32, d_res as i32, st),
                    "zf_loopres_add_bias_row",
                )?;
            }
        } else {
            unsafe {
                stream.memset(q_ptr.cast(), 0, t * d_res * 4)?;
                kcheck(
                    ffi::zf_loopres_add_bias_row(q_ptr, site.w_pseudo.ptr(), t as i32, d_res as i32, st),
                    "zf_loopres_add_bias_row",
                )?;
            }
        }

        let k_cnt = site.sources.bank_slots.len();
        let h = c.loopres_num_heads;
        let d_h = c.head_dim();
        let scale = (d_h as f32).powf(-0.5);
        unsafe {
            kcheck(
                ffi::zf_loopres_depth_attn(
                    q_ptr,
                    scratch.site_v_ptrs[idx].as_ptr::<*const f32>(),
                    scratch.site_vn_ptrs[idx].as_ptr::<*const f32>(),
                    site.k_loop_g.ptr(),
                    site.rel_bias_g.ptr(),
                    out,
                    t as i32,
                    k_cnt as i32,
                    h as i32,
                    d_h as i32,
                    scale,
                    st,
                ),
                "zf_loopres_depth_attn",
            )?;
        }
        Ok(())
    }

    pub fn has_gdhc(&self) -> bool {
        self.gdhc.is_some()
    }

    pub fn gdhc_bytes(&self) -> usize {
        self.gdhc.as_ref().map_or(0, |g| g.bytes)
    }

    pub fn has_v2_adaptive(&self) -> bool {
        self.v2_adaptive.is_some()
    }

    pub fn v2_adaptive_bytes(&self) -> usize {
        self.v2_adaptive.as_ref().map_or(0, |v| v.bytes)
    }

    pub fn has_flm(&self) -> bool {
        self.flm.is_some()
    }

    pub fn flm_bytes(&self) -> usize {
        self.flm.as_ref().map_or(0, |f| f.bytes)
    }

    pub fn has_v22_input_mixer(&self) -> bool {
        self.v22_mixer.is_some()
    }

    pub fn v22_mixer_bytes(&self) -> usize {
        self.v22_mixer.as_ref().map_or(0, |m| m.bytes)
    }

    pub fn has_v22_halt_gate(&self) -> bool {
        self.v22_halt.is_some()
    }

    pub fn v22_halt_bytes(&self) -> usize {
        self.v22_halt.as_ref().map_or(0, |h| h.bytes)
    }

    /// Save current blended core output `src [T, hc, D]` into `scratch.v2.h_prev_out` for
    /// `AdaptiveDepthGate` evaluation and `exit_blend` on the next loop pass.
    pub fn save_prev_out(
        &self,
        stream: &Stream,
        scratch: &LoopResScratch,
        src: *const f32,
        t: usize,
    ) -> Result<()> {
        let Some(v2s) = scratch.v2.as_ref() else {
            return Ok(());
        };
        if t == 0 {
            return Ok(());
        }
        let bytes = t * self.cfg.d_res() * 4;
        unsafe {
            stream.d2d(v2s.h_prev_out.ptr(), src.cast(), bytes)?;
        }
        Ok(())
    }

    /// Exact GPU port of `AdaptiveDepthGate.forward(h_pre=bank[0], h_cur=h_prev_out, pass_slot)`
    /// (`hua35b/scripts/v2_loopres/loopres_v2_module.py:260-292`). Writes per-token gate `g_r [T]`
    /// into `scratch.v2.dg_g` with zero host syncs (CUDA-graph-safe).
    pub fn eval_depth_gate(
        &self,
        stream: &Stream,
        blas: &Cublas,
        scratch: &LoopResScratch,
        pass_1based: usize,
        t: usize,
        hard_gating: bool,
    ) -> Result<()> {
        let (Some(v2w), Some(v2s)) = (self.v2_adaptive.as_ref(), scratch.v2.as_ref()) else {
            return Ok(());
        };
        if pass_1based < 2 || t == 0 {
            return Ok(());
        }
        let c = &self.cfg;
        let d_res = c.d_res();
        let hc = c.hc_count;
        let d = c.hidden_size;
        let hid = v2w.hid;
        let p = (pass_1based - 2).min(v2w.passes.len() - 1);
        let gp = &v2w.passes[p];
        let st = stream.raw();
        let h_pre = scratch.bank[0].as_ptr::<f32>();
        let h_cur = v2s.h_prev_out.as_ptr::<f32>();

        unsafe {
            kcheck(
                ffi::zf_loopres_rmsnorm_per_stream(
                    h_pre,
                    v2w.norm_pre_scale.ptr(),
                    v2s.dg_norm_pre.as_ptr(),
                    t as i32,
                    hc as i32,
                    d as i32,
                    c.rms_norm_eps,
                    st,
                ),
                "zf_loopres_rmsnorm_per_stream(dg_pre)",
            )?;
            kcheck(
                ffi::zf_loopres_rmsnorm_per_stream(
                    h_cur,
                    v2w.norm_cur_scale.ptr(),
                    v2s.dg_norm_cur.as_ptr(),
                    t as i32,
                    hc as i32,
                    d as i32,
                    c.rms_norm_eps,
                    st,
                ),
                "zf_loopres_rmsnorm_per_stream(dg_cur)",
            )?;
            kcheck(
                ffi::zf_loopres_delta_rms_f32(
                    h_pre,
                    h_cur,
                    v2s.dg_delta_rms.as_ptr(),
                    t as i32,
                    hc as i32,
                    d as i32,
                    c.rms_norm_eps,
                    st,
                ),
                "zf_loopres_delta_rms_f32",
            )?;
        }

        blas.gemm_f32_nt(
            t,
            hid,
            d_res,
            v2s.dg_norm_pre.as_ptr(),
            d_res,
            gp.w1_pre.zf().data.cast(),
            d_res,
            v2s.dg_hid.as_ptr(),
            hid,
            0.0,
        )?;
        blas.gemm_f32_nt(
            t,
            hid,
            d_res,
            v2s.dg_norm_cur.as_ptr(),
            d_res,
            gp.w1_cur.zf().data.cast(),
            d_res,
            v2s.dg_hid.as_ptr(),
            hid,
            1.0,
        )?;
        blas.gemm_f32_nt(
            t,
            hid,
            hc,
            v2s.dg_delta_rms.as_ptr(),
            hc,
            gp.w1_delta.zf().data.cast(),
            hc,
            v2s.dg_hid.as_ptr(),
            hid,
            1.0,
        )?;
        unsafe {
            kcheck(
                ffi::zf_loopres_add_bias_silu_inplace(v2s.dg_hid.as_ptr(), gp.b1.ptr(), t as i32, hid as i32, st),
                "zf_loopres_add_bias_silu_inplace(dg_b1)",
            )?;
        }
        blas.gemm_f32_nt(
            t,
            1,
            hid,
            v2s.dg_hid.as_ptr(),
            hid,
            gp.w2.zf().data.cast(),
            hid,
            v2s.dg_logits.as_ptr(),
            1,
            0.0,
        )?;
        unsafe {
            kcheck(
                ffi::zf_loopres_depth_gate_sigmoid_f32(
                    v2s.dg_logits.as_ptr(),
                    gp.b2,
                    gp.tau,
                    i32::from(hard_gating),
                    v2s.dg_g.as_ptr(),
                    t as i32,
                    st,
                ),
                "zf_loopres_depth_gate_sigmoid_f32",
            )?;
        }
        Ok(())
    }

    /// Exact GPU port of `AdaptiveLoopResV2Sidecar.exit_blend` (`loopres_v2_module.py:546-565`):
    ///   `out = h_prev_out + g_depth * tanh(exit_alpha[p]) * (h_route - h_prev_out)`
    /// Safe in-place when `h_route_and_out` aliases both `h_route` and `out`.
    pub fn exit_blend(
        &self,
        stream: &Stream,
        scratch: &LoopResScratch,
        pass_1based: usize,
        h_route_and_out: *mut f32,
        t: usize,
    ) -> Result<()> {
        let (Some(v2w), Some(v2s)) = (self.v2_adaptive.as_ref(), scratch.v2.as_ref()) else {
            return Ok(());
        };
        if pass_1based < 2 || t == 0 {
            return Ok(());
        }
        let p = (pass_1based - 2).min(v2w.tanh_exit_alpha.len() - 1);
        unsafe {
            kcheck(
                ffi::zf_loopres_exit_blend_f32(
                    v2s.h_prev_out.as_ptr(),
                    h_route_and_out,
                    v2s.dg_g.as_ptr(),
                    v2w.tanh_exit_alpha[p].ptr(),
                    h_route_and_out,
                    t as i32,
                    self.cfg.d_res() as i32,
                    stream.raw(),
                ),
                "zf_loopres_exit_blend_f32",
            )?;
        }
        Ok(())
    }

    /// Mission #13 (`GDHCLoopBridge`, `arXiv:2612.29156`): apply optional `Decay + Rank-1 Write-Aligned Erase`
    /// in-place on transient residual buffer `res [T, hc, D]` at the `LoopRes-v2` loop-entry boundary
    /// (`pass_1based >= 2`, `sb == 0`). Exact no-op (0 kernel launches, 0 VRAM) when absent.
    pub fn apply_gdhc_entry(&self, stream: &Stream, pass_1based: usize, res: *mut f32, t: usize) -> Result<()> {
        let Some(gdhc) = &self.gdhc else {
            return Ok(());
        };
        if pass_1based < 2 || t == 0 {
            return Ok(());
        }
        let p = (pass_1based - 2).min(gdhc.passes.len() - 1);
        let gp = &gdhc.passes[p];
        let c = &self.cfg;
        unsafe {
            kcheck(
                ffi::zf_loopres_gdhc_bridge_f32(
                    res,
                    gp.alpha_r.ptr(),
                    gp.k_hat_r.ptr(),
                    gp.beta_r,
                    t as i32,
                    c.hc_count as i32,
                    c.hidden_size as i32,
                    stream.raw(),
                ),
                "zf_loopres_gdhc_bridge_f32",
            )?;
        }
        Ok(())
    }

    /// Copy `dg_g[0..t]` from device to pre-allocated pinned host staging, synchronize `stream`,
    /// and return the host slice `&[f32]` for early-exit pass-skipping checks.
    pub fn read_depth_gate_host<'a>(
        &self,
        stream: &Stream,
        scratch: &'a mut LoopResScratch,
        t: usize,
    ) -> Result<&'a [f32]> {
        let Some(v2s) = scratch.v2.as_mut() else {
            return Ok(&[]);
        };
        if t == 0 {
            return Ok(&[]);
        }
        ensure!(
            t <= v2s.h_dg_g.len(),
            "read_depth_gate_host t={t} exceeds pinned capacity {}",
            v2s.h_dg_g.len()
        );
        unsafe {
            stream.d2h(v2s.h_dg_g.as_ptr().cast(), v2s.dg_g.ptr(), t * 4)?;
        }
        stream.synchronize()?;
        Ok(&v2s.h_dg_g.as_slice()[..t])
    }

    // ---------------- Mission #56: GPU FLM + LoopMemAttn InputMixer + Monotonic Halt ----------------

    pub fn flm_save_h_in(&self, stream: &Stream, scratch: &LoopResScratch, src: *const f32, t: usize) -> Result<()> {
        let Some(flm_s) = scratch.flm.as_ref() else { return Ok(()); };
        if t == 0 { return Ok(()); }
        unsafe { stream.d2d(flm_s.h_in.ptr(), src.cast(), t * self.cfg.d_res() * 4)? };
        Ok(())
    }

    pub fn flm_save_y_unshifted(&self, stream: &Stream, scratch: &LoopResScratch, src: *const f32, t: usize) -> Result<()> {
        let Some(flm_s) = scratch.flm.as_ref() else { return Ok(()); };
        if t == 0 { return Ok(()); }
        unsafe { stream.d2d(flm_s.y_unshifted.ptr(), src.cast(), t * self.cfg.d_res() * 4)? };
        Ok(())
    }

    pub fn flm_apply_offset(&self, stream: &Stream, scratch: &LoopResScratch, out: *mut f32, t: usize) -> Result<()> {
        let (Some(flm), Some(flm_s)) = (self.flm.as_ref(), scratch.flm.as_ref()) else { return Ok(()); };
        if t == 0 { return Ok(()); }
        let c = &self.cfg;
        unsafe {
            kcheck(
                ffi::zf_loopres_flm_apply_offset_f32(
                    flm_s.h_in.as_ptr(),
                    flm.delta_branch.ptr(),
                    flm.branch_scale,
                    out,
                    t as i32,
                    c.hc_count as i32,
                    c.hidden_size as i32,
                    stream.raw(),
                ),
                "zf_loopres_flm_apply_offset_f32",
            )?;
        }
        Ok(())
    }

    pub fn flm_mix_branches(
        &self,
        stream: &Stream,
        blas: &Cublas,
        scratch: &LoopResScratch,
        h_pass1: *const f32,
        y_shifted_and_out: *mut f32,
        t: usize,
    ) -> Result<()> {
        let (Some(flm), Some(flm_s)) = (self.flm.as_ref(), scratch.flm.as_ref()) else { return Ok(()); };
        if t == 0 { return Ok(()); }
        let c = &self.cfg;
        let d = c.hidden_size;
        let st = stream.raw();
        unsafe {
            kcheck(
                ffi::zf_loopres_mean_hc_rmsnorm_f32(
                    h_pass1,
                    flm.norm_scale.ptr(),
                    flm_s.norm_d.as_ptr(),
                    t as i32,
                    c.hc_count as i32,
                    d as i32,
                    flm.rms_norm_eps,
                    st,
                ),
                "zf_loopres_mean_hc_rmsnorm_f32(flm)",
            )?;
        }
        if flm.gate_hidden > 0 {
            let gh = flm.gate_hidden;
            let wgi = flm.w_gate_in.as_ref().unwrap();
            let bgi = flm.b_gate_in.as_ref().unwrap();
            let hid_buf = flm_s.gate_hid.as_ref().unwrap();
            blas.gemm_f32_nt(t, gh, d, flm_s.norm_d.as_ptr(), d, wgi.zf().data.cast(), d, hid_buf.as_ptr(), gh, 0.0)?;
            unsafe {
                kcheck(
                    ffi::zf_loopres_add_bias_silu_inplace(hid_buf.as_ptr(), bgi.ptr(), t as i32, gh as i32, st),
                    "zf_loopres_add_bias_silu_inplace(flm)",
                )?;
            }
            blas.gemm_f32_nt(t, 1, gh, hid_buf.as_ptr(), gh, flm.w_gate.zf().data.cast(), gh, flm_s.gate_logits.as_ptr(), 1, 0.0)?;
        } else {
            blas.gemm_f32_nt(t, 1, d, flm_s.norm_d.as_ptr(), d, flm.w_gate.zf().data.cast(), d, flm_s.gate_logits.as_ptr(), 1, 0.0)?;
        }
        unsafe {
            kcheck(
                ffi::zf_loopres_flm_mix_f32(
                    flm_s.y_unshifted.as_ptr(),
                    y_shifted_and_out,
                    flm_s.gate_logits.as_ptr(),
                    flm.b_gate,
                    y_shifted_and_out,
                    t as i32,
                    c.d_res() as i32,
                    st,
                ),
                "zf_loopres_flm_mix_f32",
            )?;
        }
        Ok(())
    }

    pub fn v22_push_mem_state(
        &self,
        stream: &Stream,
        blas: &Cublas,
        scratch: &LoopResScratch,
        logical_idx: usize,
        src: *const f32,
        t: usize,
    ) -> Result<()> {
        let (Some(mx), Some(mxs)) = (self.v22_mixer.as_ref(), scratch.v22_mixer.as_ref()) else { return Ok(()); };
        if t == 0 { return Ok(()); }
        let c = &self.cfg;
        let d = c.hidden_size;
        let r = mx.mem_rank;
        let slot = logical_idx % mx.max_mem_slots;
        let ring_off = slot * mxs.max_tokens * r;
        let st = stream.raw();
        unsafe {
            stream.d2d(mxs.h_curr.ptr(), src.cast(), t * c.d_res() * 4)?;
            kcheck(
                ffi::zf_loopres_mean_hc_rmsnorm_f32(
                    src,
                    mx.norm_scale.ptr(),
                    mxs.norm_d.as_ptr(),
                    t as i32,
                    c.hc_count as i32,
                    d as i32,
                    mx.rms_norm_eps,
                    st,
                ),
                "zf_loopres_mean_hc_rmsnorm_f32(v22_mem_kv)",
            )?;
        }
        blas.gemm_f32_nt(t, r, d, mxs.norm_d.as_ptr(), d, mx.w_k.zf().data.cast(), d, mxs.k_ring.at::<f32>(ring_off), r, 0.0)?;
        blas.gemm_f32_nt(t, r, d, mxs.norm_d.as_ptr(), d, mx.w_v.zf().data.cast(), d, mxs.v_ring.at::<f32>(ring_off), r, 0.0)?;
        Ok(())
    }

    pub fn v22_input_mix(
        &self,
        stream: &Stream,
        blas: &Cublas,
        scratch: &LoopResScratch,
        pass_1based: usize,
        mem_count: usize,
        h0_and_out: *mut f32,
        t: usize,
    ) -> Result<()> {
        let (Some(mx), Some(mxs)) = (self.v22_mixer.as_ref(), scratch.v22_mixer.as_ref()) else { return Ok(()); };
        if t == 0 || mem_count == 0 { return Ok(()); }
        let slot_p = pass_1based.saturating_sub(1).min(mx.alpha_tanh.len() - 1);
        let alpha_t = mx.alpha_tanh[slot_p];
        if alpha_t == 0.0 {
            return Ok(());
        }
        let c = &self.cfg;
        let d = c.hidden_size;
        let r = mx.mem_rank;
        let h_m = mx.mem_num_heads;
        let dh = r / h_m;
        let m_cnt = mem_count.min(mx.max_mem_slots);
        let ring_start = mem_count.saturating_sub(mx.max_mem_slots) % mx.max_mem_slots;
        let st = stream.raw();
        unsafe {
            kcheck(
                ffi::zf_loopres_mean_hc_rmsnorm_f32(
                    mxs.h_curr.as_ptr(),
                    mx.norm_scale.ptr(),
                    mxs.norm_d.as_ptr(),
                    t as i32,
                    c.hc_count as i32,
                    d as i32,
                    mx.rms_norm_eps,
                    st,
                ),
                "zf_loopres_mean_hc_rmsnorm_f32(v22_mem_q)",
            )?;
        }
        blas.gemm_f32_nt(t, r, d, mxs.norm_d.as_ptr(), d, mx.w_q.zf().data.cast(), d, mxs.q.as_ptr(), r, 0.0)?;
        unsafe {
            kcheck(
                ffi::zf_loopres_v22_mem_attn_f32(
                    mxs.q.as_ptr(),
                    mxs.k_ring.as_ptr(),
                    mxs.v_ring.as_ptr(),
                    mx.slot_bias.ptr(),
                    mx.w_out_gate.ptr(),
                    mx.b_out_gate,
                    mxs.ctx_gated.as_ptr(),
                    t as i32,
                    m_cnt as i32,
                    mx.max_mem_slots as i32,
                    ring_start as i32,
                    mxs.max_tokens as i32,
                    h_m as i32,
                    dh as i32,
                    st,
                ),
                "zf_loopres_v22_mem_attn_f32",
            )?;
        }
        blas.gemm_f32_nt(t, d, r, mxs.ctx_gated.as_ptr(), r, mx.w_o.zf().data.cast(), r, mxs.delta_d.as_ptr(), d, 0.0)?;
        unsafe {
            kcheck(
                ffi::zf_loopres_v22_input_mix_f32(
                    h0_and_out,
                    mxs.h_curr.as_ptr(),
                    mxs.delta_d.as_ptr(),
                    alpha_t,
                    h0_and_out,
                    t as i32,
                    c.hc_count as i32,
                    d as i32,
                    st,
                ),
                "zf_loopres_v22_input_mix_f32",
            )?;
        }
        Ok(())
    }

    pub fn v22_halt_step(
        &self,
        stream: &Stream,
        blas: &Cublas,
        scratch: &LoopResScratch,
        pass_idx: usize,
        h_t: *const f32,
        t: usize,
        is_first_pass: bool,
    ) -> Result<()> {
        let (Some(ht), Some(hts)) = (self.v22_halt.as_ref(), scratch.v22_halt.as_ref()) else { return Ok(()); };
        if t == 0 { return Ok(()); }
        let c = &self.cfg;
        let d = c.hidden_size;
        let d_res = c.d_res();
        let h_h = ht.halt_hidden;
        let p = &ht.passes[pass_idx.min(ht.passes.len() - 1)];
        let st = stream.raw();
        unsafe {
            if is_first_pass {
                stream.memset(hts.active_mask.ptr(), 1, t)?;
                stream.d2d(hts.frozen_out.ptr(), h_t.cast(), t * d_res * 4)?;
            } else {
                kcheck(
                    ffi::zf_loopres_v22_halt_freeze_f32(
                        hts.active_mask.as_ptr(),
                        h_t,
                        hts.frozen_out.as_ptr(),
                        t as i32,
                        d_res as i32,
                        st,
                    ),
                    "zf_loopres_v22_halt_freeze_f32",
                )?;
            }
            kcheck(
                ffi::zf_loopres_mean_hc_rmsnorm_f32(
                    h_t,
                    ht.norm_scale.ptr(),
                    hts.norm_d.as_ptr(),
                    t as i32,
                    c.hc_count as i32,
                    d as i32,
                    ht.rms_norm_eps,
                    st,
                ),
                "zf_loopres_mean_hc_rmsnorm_f32(v22_halt)",
            )?;
        }
        blas.gemm_f32_nt(t, h_h, d, hts.norm_d.as_ptr(), d, p.w1.zf().data.cast(), d, hts.hid.as_ptr(), h_h, 0.0)?;
        unsafe {
            kcheck(
                ffi::zf_loopres_add_bias_silu_inplace(hts.hid.as_ptr(), p.b1.ptr(), t as i32, h_h as i32, st),
                "zf_loopres_add_bias_silu_inplace(v22_halt)",
            )?;
        }
        blas.gemm_f32_nt(t, 1, h_h, hts.hid.as_ptr(), h_h, p.w2.zf().data.cast(), h_h, hts.logits.as_ptr(), 1, 0.0)?;
        unsafe {
            kcheck(
                ffi::zf_loopres_v22_halt_update_mask_f32(
                    hts.logits.as_ptr(),
                    p.b2,
                    ht.halt_tau,
                    1,
                    hts.active_mask.as_ptr(),
                    hts.p_halt.as_ptr(),
                    t as i32,
                    st,
                ),
                "zf_loopres_v22_halt_update_mask_f32",
            )?;
        }
        Ok(())
    }

    pub fn v22_halt_finalize(&self, stream: &Stream, scratch: &LoopResScratch, out: *mut f32, t: usize) -> Result<()> {
        let Some(hts) = scratch.v22_halt.as_ref() else { return Ok(()); };
        if t == 0 { return Ok(()); }
        unsafe { stream.d2d(out.cast(), hts.frozen_out.ptr(), t * self.cfg.d_res() * 4)? };
        Ok(())
    }

    /// Mission #59 EXP-01: Read per-token LoopRes v2 / v2.2 coupling telemetry (`v22_p_halt`,
    /// `omega`, `expected_loops`) from GPU scratch after a `num_loops >= 2` forward pass.
    /// Never called unless `--exp01-trace-out` is active (zero overhead in normal serving/eval).
    pub fn read_exp01_telemetry_host(
        &self,
        stream: &Stream,
        scratch: &LoopResScratch,
        t: usize,
        num_loops: usize,
    ) -> Result<Vec<LoopResTokenTelemetry>> {
        if t == 0 || num_loops < 2 {
            return Ok(vec![LoopResTokenTelemetry::default(); t]);
        }
        let c = &self.cfg;
        let hc = c.hc_count.max(1);
        let mut p_halt_v22: Option<Vec<f32>> = None;
        let mut dg_g_host: Option<Vec<f32>> = None;
        let mut dg_delta_rms_host: Option<Vec<f32>> = None;

        if let Some(hts) = scratch.v22_halt.as_ref() {
            let mut buf = vec![0.0_f32; t];
            unsafe {
                stream.d2h(buf.as_mut_ptr().cast(), hts.p_halt.ptr(), t * 4)?;
            }
            p_halt_v22 = Some(buf);
        }
        if let Some(v2s) = scratch.v2.as_ref() {
            let mut g_buf = vec![0.0_f32; t];
            let mut d_buf = vec![0.0_f32; t * hc];
            unsafe {
                stream.d2h(g_buf.as_mut_ptr().cast(), v2s.dg_g.ptr(), t * 4)?;
                stream.d2h(d_buf.as_mut_ptr().cast(), v2s.dg_delta_rms.ptr(), t * hc * 4)?;
            }
            dg_g_host = Some(g_buf);
            dg_delta_rms_host = Some(d_buf);
        }

        // Fallback relative-L2 omega from bank(pass=1, last_sb) vs bank(pass=num_loops, last_sb)
        // when v2 AdaptiveDepthGate scratch is absent (e.g. plain LoopRes v1 / v2.2-only sidecar).
        let mut bank_p1: Option<Vec<f32>> = None;
        let mut bank_pr: Option<Vec<f32>> = None;
        if dg_delta_rms_host.is_none() && c.num_superblocks() > 0 {
            let last_sb = c.num_superblocks() - 1;
            let s1 = c.bank_slot(1, last_sb);
            let sr = c.bank_slot(num_loops.min(c.max_loops), last_sb);
            let d_res = c.d_res();
            if s1 < scratch.bank.len() && sr < scratch.bank.len() && s1 != sr {
                let mut b1 = vec![0.0_f32; t * d_res];
                let mut br = vec![0.0_f32; t * d_res];
                unsafe {
                    stream.d2h(b1.as_mut_ptr().cast(), scratch.bank[s1].ptr(), t * d_res * 4)?;
                    stream.d2h(br.as_mut_ptr().cast(), scratch.bank[sr].ptr(), t * d_res * 4)?;
                }
                bank_p1 = Some(b1);
                bank_pr = Some(br);
            }
        }
        stream.synchronize()?;

        let extra_loops = num_loops.saturating_sub(1) as f32;
        let d_res = c.d_res();
        let mut out = Vec::with_capacity(t);
        for ti in 0..t {
            let v22_p_halt = if let Some(ref ph) = p_halt_v22 {
                let v = ph[ti];
                v.is_finite().then_some(v.clamp(0.0, 1.0))
            } else if let Some(ref g) = dg_g_host {
                let v = 1.0_f32 - g[ti];
                v.is_finite().then_some(v.clamp(0.0, 1.0))
            } else {
                None
            };
            let omega = if let Some(ref drms) = dg_delta_rms_host {
                let mean = drms[ti * hc..(ti + 1) * hc].iter().copied().sum::<f32>() / hc as f32;
                mean.is_finite().then_some(mean.max(0.0))
            } else if let (Some(b1), Some(br)) = (bank_p1.as_ref(), bank_pr.as_ref()) {
                let mut diff_sq = 0.0_f64;
                let mut base_sq = 0.0_f64;
                let off = ti * d_res;
                for j in 0..d_res {
                    let a = b1[off + j] as f64;
                    let b = br[off + j] as f64;
                    let d = b - a;
                    diff_sq += d * d;
                    base_sq += a * a;
                }
                let rel = (diff_sq.sqrt() / (base_sq.sqrt() + 1e-6)) as f32;
                rel.is_finite().then_some(rel)
            } else {
                None
            };
            let expected_loops = if let Some(ph) = v22_p_halt {
                Some(1.0_f32 + (1.0_f32 - ph) * extra_loops)
            } else {
                Some(num_loops as f32)
            };
            out.push(LoopResTokenTelemetry {
                v22_p_halt,
                omega,
                expected_loops,
            });
        }
        Ok(out)
    }
}

/// Per-token LoopRes v2 / v2.2 coupling telemetry emitted by `bench-spec --exp01-trace-out`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LoopResTokenTelemetry {
    pub v22_p_halt: Option<f32>,
    pub omega: Option<f32>,
    pub expected_loops: Option<f32>,
}

struct LoopResV2Scratch {
    h_prev_out: DeviceBuffer,
    dg_norm_pre: DeviceBuffer,
    dg_norm_cur: DeviceBuffer,
    dg_delta_rms: DeviceBuffer,
    dg_hid: DeviceBuffer,
    dg_logits: DeviceBuffer,
    dg_g: DeviceBuffer,
    h_dg_g: PinnedBuffer<f32>,
}

struct FinalLoopMixtureScratch {
    h_in: DeviceBuffer,
    y_unshifted: DeviceBuffer,
    norm_d: DeviceBuffer,
    gate_hid: Option<DeviceBuffer>,
    gate_logits: DeviceBuffer,
}

struct LoopResV22InputMixerScratch {
    h_curr: DeviceBuffer,
    norm_d: DeviceBuffer,
    q: DeviceBuffer,
    k_ring: DeviceBuffer,
    v_ring: DeviceBuffer,
    ctx_gated: DeviceBuffer,
    delta_d: DeviceBuffer,
    max_tokens: usize,
}

struct LoopResV22HaltGateScratch {
    frozen_out: DeviceBuffer,
    norm_d: DeviceBuffer,
    hid: DeviceBuffer,
    logits: DeviceBuffer,
    p_halt: DeviceBuffer,
    active_mask: DeviceBuffer,
}

pub struct LoopResScratch {
    bank: Vec<DeviceBuffer>,
    norm_bank: Vec<DeviceBuffer>,
    site_v_ptrs: Vec<DeviceBuffer>,
    site_vn_ptrs: Vec<DeviceBuffer>,
    q_norm: DeviceBuffer,
    q_low: DeviceBuffer,
    q: DeviceBuffer,
    v2: Option<LoopResV2Scratch>,
    flm: Option<FinalLoopMixtureScratch>,
    v22_mixer: Option<LoopResV22InputMixerScratch>,
    v22_halt: Option<LoopResV22HaltGateScratch>,
}

impl LoopResScratch {
    #[inline]
    pub fn bank_ptr(&self, slot: usize) -> *const f32 {
        self.bank[slot].as_ptr::<f32>()
    }

    pub fn vram_bytes(cfg: &LoopResConfig, max_tokens: usize) -> usize {
        let d = cfg.hidden_size;
        let slot_bytes = max_tokens * cfg.d_res() * 4;
        let bank_bytes = 2 * cfg.num_bank_slots() * slot_bytes;
        let q_bytes = 2 * slot_bytes + max_tokens * cfg.loopres_query_rank.max(1) * 4;
        let v2_bytes = if cfg.is_v2_adaptive() {
            3 * slot_bytes + max_tokens * (cfg.hc_count + cfg.depth_gate_hidden + 2) * 4
        } else {
            0
        };
        let flm_bytes = if let Some(flm) = cfg.final_loop_mixture.as_ref().filter(|x| x.enabled) {
            2 * slot_bytes + max_tokens * (d + flm.gate_hidden + 1) * 4
        } else {
            0
        };
        let v22_bytes = if let Some(v22) = cfg.loopres_v22.as_ref().filter(|x| x.enabled) {
            let mix_b = slot_bytes
                + max_tokens * (2 * d + (2 + 2 * v22.max_mem_slots) * v22.mem_rank) * 4;
            let halt_b = slot_bytes + max_tokens * (d + v22.halt_hidden + 2) * 4 + max_tokens.max(1);
            mix_b + halt_b
        } else {
            0
        };
        bank_bytes + q_bytes + v2_bytes + flm_bytes + v22_bytes
    }
}

// ======================================================================================
// Mission #15: Pure-Rust CPU Reference (`LoopResV2Host`) for 0%-GPU Exact Parity Audits
// ======================================================================================

#[derive(Debug, Clone)]
pub struct DepthGatePassHost {
    pub w1_pre: Vec<f32>,   // [hid, d_res]
    pub w1_cur: Vec<f32>,   // [hid, d_res]
    pub w1_delta: Vec<f32>, // [hid, hc]
    pub b1: Vec<f32>,       // [hid]
    pub w2: Vec<f32>,       // [hid]
    pub b2: f32,
    pub tau: f32,
}

#[derive(Debug, Clone)]
pub struct FlmHost {
    pub delta_branch: Vec<f32>,        // [D]
    pub norm_scale: Vec<f32>,          // [D] = 1.0 + norm.weight
    pub w_gate_in: Option<Vec<f32>>,   // [gate_hidden * D]
    pub b_gate_in: Option<Vec<f32>>,   // [gate_hidden]
    pub w_gate: Vec<f32>,              // [D or gate_hidden]
    pub b_gate: f32,
    pub gate_hidden: usize,
    pub branch_scale: f32,
    pub rms_norm_eps: f32,
}

#[derive(Debug, Clone)]
pub struct LoopResV22InputMixerHost {
    pub alpha_raw: Vec<f32>,   // [P_max]
    pub norm_scale: Vec<f32>,  // [D] = 1.0 + mem.norm.weight
    pub w_q: Vec<f32>,         // [R * D]
    pub w_k: Vec<f32>,         // [R * D]
    pub w_v: Vec<f32>,         // [R * D]
    pub w_o: Vec<f32>,         // [D * R]
    pub slot_bias: Vec<f32>,   // [H_m * M_max]
    pub w_out_gate: Vec<f32>,  // [R]
    pub b_out_gate: f32,
    pub max_mem_slots: usize,
    pub mem_rank: usize,
    pub mem_num_heads: usize,
    pub rms_norm_eps: f32,
}

#[derive(Debug, Clone)]
pub struct HaltGatePassHost {
    pub w1: Vec<f32>, // [H_h * D]
    pub b1: Vec<f32>, // [H_h]
    pub w2: Vec<f32>, // [H_h]
    pub b2: f32,
}

#[derive(Debug, Clone)]
pub struct LoopResV22HaltGateHost {
    pub norm_scale: Vec<f32>, // [D] = 1.0 + halt.norm.weight
    pub passes: Vec<HaltGatePassHost>,
    pub halt_hidden: usize,
    pub halt_tau: f32,
    pub rms_norm_eps: f32,
}

#[derive(Debug, Clone)]
pub struct MonotonicHaltRolloutHost {
    pub frozen_out: Vec<f32>,        // [T * d_res]
    pub steps_used: Vec<usize>,      // [T]
    pub active_masks: Vec<Vec<bool>>,// [num_passes][T]
    pub p_halts: Vec<Vec<f32>>,      // [num_passes][T]
    pub logits: Vec<Vec<f32>>,       // [num_passes][T]
}

/// Pure-CPU host mirror of `LoopResWeights` + `LoopResV2AdaptiveGpu` + v2.2 FLM/Memory/Halt
/// for deterministic `0% GPU` parity testing directly against Python `AdaptiveLoopResV2Sidecar`.
#[derive(Debug, Clone)]
pub struct LoopResV2Host {
    pub cfg: LoopResConfig,
    pub norm_key_scale: Vec<f32>,
    pub norm_query_scale: Option<Vec<f32>>,
    pub a_q: Vec<Vec<f32>>, // [num_sites][rank * d_res]
    pub b_q: Vec<Vec<f32>>, // [num_sites][d_res * rank]
    pub k_loop: Vec<f32>,   // [num_key_ids * d_res]
    pub w_pseudo: Vec<f32>, // [num_pass_slots * num_sites * d_res]
    pub rel_bias: Vec<f32>, // [num_sites * h * num_key_ids]
    pub exit_alpha: Option<Vec<f32>>, // [num_pass_slots * d_res]
    pub dg_norm_pre_scale: Option<Vec<f32>>,
    pub dg_norm_cur_scale: Option<Vec<f32>>,
    pub dg_hid: usize,
    pub dg_passes: Vec<DepthGatePassHost>,
    pub flm: Option<FlmHost>,
    pub v22_mixer: Option<LoopResV22InputMixerHost>,
    pub v22_halt: Option<LoopResV22HaltGateHost>,
}

fn per_stream_rmsnorm_cpu(x: &[f32], scale: &[f32], t: usize, hc: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; t * hc * d];
    for ti in 0..t {
        for c in 0..hc {
            let base = (ti * hc + c) * d;
            let sbase = c * d;
            let mut ss = 0.0_f64;
            for di in 0..d {
                let v = x[base + di] as f64;
                ss += v * v;
            }
            let inv = (1.0_f64 / (ss / d as f64 + eps as f64).sqrt()) as f32;
            for di in 0..d {
                out[base + di] = x[base + di] * inv * scale[sbase + di];
            }
        }
    }
    out
}

impl LoopResV2Host {
    pub fn from_sidecar(tensor_path: &Path, json_path: &Path) -> Result<Self> {
        let raw_j = fs::read(json_path).with_context(|| json_path.display().to_string())?;
        let val: serde_json::Value = serde_json::from_slice(&raw_j).with_context(|| json_path.display().to_string())?;
        let cfg_val = val.get("loop_config").unwrap_or(&val);
        let cfg: LoopResConfig = serde_json::from_value(cfg_val.clone()).with_context(|| json_path.display().to_string())?;
        let raw_s = fs::read(tensor_path).with_context(|| tensor_path.display().to_string())?;
        let st = SafeTensors::deserialize(&raw_s)?;

        let d_res = cfg.d_res();
        let num_sites = cfg.num_sites();
        let num_pass_slots = cfg.num_pass_slots();
        let num_key_ids = cfg.num_bank_slots();
        let h = cfg.loopres_num_heads;

        let norm_key_scale: Vec<f32> = read_f32_tensor(&st, "loopres.norm_key.weight", d_res)?
            .into_iter()
            .map(|v| 1.0 + v)
            .collect();
        let (norm_query_scale, a_q, b_q) = if cfg.loopres_query_rank > 0 {
            let nqs: Vec<f32> = read_f32_tensor(&st, "loopres.norm_query.weight", d_res)?
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let mut aq = Vec::with_capacity(num_sites);
            let mut bq = Vec::with_capacity(num_sites);
            for s in 0..num_sites {
                aq.push(read_f32_tensor(&st, &format!("loopres.A_q.{s}"), cfg.loopres_query_rank * d_res)?);
                bq.push(read_f32_tensor(&st, &format!("loopres.B_q.{s}"), d_res * cfg.loopres_query_rank)?);
            }
            (Some(nqs), aq, bq)
        } else {
            (None, Vec::new(), Vec::new())
        };
        let k_loop = read_f32_tensor(&st, "loopres.k_loop", num_key_ids * d_res)?;
        let w_pseudo = read_f32_tensor(&st, "loopres.w_pseudo", num_pass_slots * num_sites * d_res)?;
        let rel_bias = read_f32_tensor(&st, "loopres.rel_bias", num_sites * h * num_key_ids)?;

        let (exit_alpha, dg_norm_pre_scale, dg_norm_cur_scale, dg_hid, dg_passes) =
            if st.tensor("loopres.exit_alpha").is_ok() {
                let ea = read_f32_tensor(&st, "loopres.exit_alpha", num_pass_slots * d_res)?;
                let nps: Vec<f32> = read_f32_tensor(&st, "loopres.depth_gate.norm_pre.weight", d_res)?
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect();
                let ncs: Vec<f32> = read_f32_tensor(&st, "loopres.depth_gate.norm_cur.weight", d_res)?
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect();
                let hid = st
                    .tensor("loopres.depth_gate.b1.0")
                    .map(|t| t.shape().iter().product::<usize>())
                    .unwrap_or(cfg.depth_gate_hidden);
                let mut passes = Vec::with_capacity(num_pass_slots);
                for p in 0..num_pass_slots {
                    passes.push(DepthGatePassHost {
                        w1_pre: read_f32_tensor(&st, &format!("loopres.depth_gate.w1_pre.{p}"), hid * d_res)?,
                        w1_cur: read_f32_tensor(&st, &format!("loopres.depth_gate.w1_cur.{p}"), hid * d_res)?,
                        w1_delta: read_f32_tensor(&st, &format!("loopres.depth_gate.w1_delta.{p}"), hid * cfg.hc_count)?,
                        b1: read_f32_tensor(&st, &format!("loopres.depth_gate.b1.{p}"), hid)?,
                        w2: read_f32_tensor(&st, &format!("loopres.depth_gate.w2.{p}"), hid)?,
                        b2: read_f32_tensor(&st, &format!("loopres.depth_gate.b2.{p}"), 1)?[0],
                        tau: cfg.tau_loop.get(p).copied().unwrap_or(0.5),
                    });
                }
                (Some(ea), Some(nps), Some(ncs), hid, passes)
            } else {
                (None, None, None, 0, Vec::new())
            };

        let d = cfg.hidden_size;
        let flm = if let Some(flm_cfg) = cfg.final_loop_mixture.as_ref().filter(|x| x.enabled)
            && st.tensor("loopres.flm.delta_branch").is_ok()
        {
            let delta_branch = read_f32_tensor(&st, "loopres.flm.delta_branch", d)?;
            let norm_scale: Vec<f32> = read_f32_tensor(&st, "loopres.flm.norm.weight", d)?
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let b_gate = read_f32_tensor(&st, "loopres.flm.b_gate", 1)?[0];
            let gh = flm_cfg.gate_hidden;
            let (w_gate_in, b_gate_in, w_gate) = if gh > 0 {
                (
                    Some(read_f32_tensor(&st, "loopres.flm.w_gate_in", gh * d)?),
                    Some(read_f32_tensor(&st, "loopres.flm.b_gate_in", gh)?),
                    read_f32_tensor(&st, "loopres.flm.w_gate", gh)?,
                )
            } else {
                (None, None, read_f32_tensor(&st, "loopres.flm.w_gate", d)?)
            };
            Some(FlmHost {
                delta_branch,
                norm_scale,
                w_gate_in,
                b_gate_in,
                w_gate,
                b_gate,
                gate_hidden: gh,
                branch_scale: flm_cfg.branch_scale,
                rms_norm_eps: flm_cfg.rms_norm_eps,
            })
        } else {
            None
        };

        let v22_mixer = if let Some(v22_cfg) = cfg.loopres_v22.as_ref().filter(|x| x.enabled)
            && st.tensor("loopres.v22.alpha_raw").is_ok()
        {
            let p_max = v22_cfg.max_passes;
            let r = v22_cfg.mem_rank;
            let h_m = v22_cfg.mem_num_heads;
            let m_max = v22_cfg.max_mem_slots;
            Some(LoopResV22InputMixerHost {
                alpha_raw: read_f32_tensor(&st, "loopres.v22.alpha_raw", p_max)?,
                norm_scale: read_f32_tensor(&st, "loopres.v22.mem.norm.weight", d)?
                    .into_iter()
                    .map(|v| 1.0 + v)
                    .collect(),
                w_q: read_f32_tensor(&st, "loopres.v22.mem.w_q", r * d)?,
                w_k: read_f32_tensor(&st, "loopres.v22.mem.w_k", r * d)?,
                w_v: read_f32_tensor(&st, "loopres.v22.mem.w_v", r * d)?,
                w_o: read_f32_tensor(&st, "loopres.v22.mem.w_o", d * r)?,
                slot_bias: read_f32_tensor(&st, "loopres.v22.mem.slot_bias", h_m * m_max)?,
                w_out_gate: read_f32_tensor(&st, "loopres.v22.mem.w_out_gate", r)?,
                b_out_gate: read_f32_tensor(&st, "loopres.v22.mem.b_out_gate", 1)?[0],
                max_mem_slots: m_max,
                mem_rank: r,
                mem_num_heads: h_m,
                rms_norm_eps: v22_cfg.rms_norm_eps,
            })
        } else {
            None
        };

        let v22_halt = if let Some(v22_cfg) = cfg.loopres_v22.as_ref().filter(|x| x.enabled)
            && st.tensor("loopres.v22.halt.norm.weight").is_ok()
        {
            let p_max = v22_cfg.max_passes;
            let h_h = v22_cfg.halt_hidden;
            let norm_scale: Vec<f32> = read_f32_tensor(&st, "loopres.v22.halt.norm.weight", d)?
                .into_iter()
                .map(|v| 1.0 + v)
                .collect();
            let mut passes = Vec::with_capacity(p_max);
            for p in 0..p_max {
                passes.push(HaltGatePassHost {
                    w1: read_f32_tensor(&st, &format!("loopres.v22.halt.w1.{p}"), h_h * d)?,
                    b1: read_f32_tensor(&st, &format!("loopres.v22.halt.b1.{p}"), h_h)?,
                    w2: read_f32_tensor(&st, &format!("loopres.v22.halt.w2.{p}"), h_h)?,
                    b2: read_f32_tensor(&st, &format!("loopres.v22.halt.b2.{p}"), 1)?[0],
                });
            }
            Some(LoopResV22HaltGateHost {
                norm_scale,
                passes,
                halt_hidden: h_h,
                halt_tau: v22_cfg.halt_tau,
                rms_norm_eps: v22_cfg.rms_norm_eps,
            })
        } else {
            None
        };

        Ok(Self {
            cfg,
            norm_key_scale,
            norm_query_scale,
            a_q,
            b_q,
            k_loop,
            w_pseudo,
            rel_bias,
            exit_alpha,
            dg_norm_pre_scale,
            dg_norm_cur_scale,
            dg_hid,
            dg_passes,
            flm,
            v22_mixer,
            v22_halt,
        })
    }

    pub fn has_v2_adaptive(&self) -> bool {
        self.exit_alpha.is_some()
    }

    pub fn has_flm(&self) -> bool {
        self.flm.is_some()
    }

    pub fn has_v22_input_mixer(&self) -> bool {
        self.v22_mixer.is_some()
    }

    pub fn has_v22_halt_gate(&self) -> bool {
        self.v22_halt.is_some()
    }

    /// Exact CPU reference for `LoopResWeights::route` (`[T, d_res]`).
    pub fn route_cpu(&self, bank: &[Vec<f32>], pass_1based: usize, site_idx: usize, t: usize) -> Result<Vec<f32>> {
        let c = &self.cfg;
        let d_res = c.d_res();
        let hc = c.hc_count;
        let d = c.hidden_size;
        let h = c.loopres_num_heads;
        let d_h = c.head_dim();
        let num_sites = c.num_sites();
        let num_pass_slots = c.num_pass_slots();
        let num_key_ids = c.num_bank_slots();
        let p_idx = (pass_1based - 2).min(num_pass_slots - 1);
        let src = compute_site_sources(c, pass_1based, site_idx);
        let k_cnt = src.bank_slots.len();

        let wp_base = (p_idx * num_sites + site_idx) * d_res;
        let wp = &self.w_pseudo[wp_base..wp_base + d_res];
        let mut q = vec![0.0_f32; t * d_res];
        if c.loopres_query_rank > 0 {
            let rank = c.loopres_query_rank;
            let last_slot = *src.bank_slots.last().context("empty site sources")?;
            let qn = per_stream_rmsnorm_cpu(
                &bank[last_slot],
                self.norm_query_scale.as_ref().unwrap(),
                t,
                hc,
                d,
                c.rms_norm_eps,
            );
            let a = &self.a_q[site_idx];
            let b = &self.b_q[site_idx];
            for ti in 0..t {
                let qn_row = &qn[ti * d_res..(ti + 1) * d_res];
                let mut low = vec![0.0_f32; rank];
                for r in 0..rank {
                    let a_row = &a[r * d_res..(r + 1) * d_res];
                    let mut acc = 0.0_f32;
                    for j in 0..d_res {
                        acc += qn_row[j] * a_row[j];
                    }
                    low[r] = acc / (1.0 + (-acc).exp());
                }
                let q_row = &mut q[ti * d_res..(ti + 1) * d_res];
                for i in 0..d_res {
                    let b_row = &b[i * rank..(i + 1) * rank];
                    let mut acc = wp[i];
                    for r in 0..rank {
                        acc += low[r] * b_row[r];
                    }
                    q_row[i] = acc;
                }
            }
        } else {
            for ti in 0..t {
                q[ti * d_res..(ti + 1) * d_res].copy_from_slice(wp);
            }
        }

        let norm_vals: Vec<Vec<f32>> = src
            .bank_slots
            .iter()
            .map(|&sl| per_stream_rmsnorm_cpu(&bank[sl], &self.norm_key_scale, t, hc, d, c.rms_norm_eps))
            .collect();

        let scale = (d_h as f32).powf(-0.5);
        let mut out = vec![0.0_f32; t * d_res];
        for ti in 0..t {
            for hi in 0..h {
                let q_h = &q[ti * d_res + hi * d_h..ti * d_res + (hi + 1) * d_h];
                let mut logits = vec![0.0_f32; k_cnt];
                let mut mx = f32::NEG_INFINITY;
                for ki in 0..k_cnt {
                    let vn_h = &norm_vals[ki][ti * d_res + hi * d_h..ti * d_res + (hi + 1) * d_h];
                    let kl_h = &self.k_loop[src.key_ids[ki] * d_res + hi * d_h..src.key_ids[ki] * d_res + (hi + 1) * d_h];
                    let mut dot = 0.0_f32;
                    for j in 0..d_h {
                        dot += q_h[j] * (vn_h[j] + kl_h[j]);
                    }
                    let rb = self.rel_bias[(site_idx * h + hi) * num_key_ids + src.rel_ids[ki]];
                    let val = dot * scale + rb;
                    logits[ki] = val;
                    if val > mx {
                        mx = val;
                    }
                }
                let mut denom = 0.0_f32;
                for l in &mut logits {
                    *l = (*l - mx).exp();
                    denom += *l;
                }
                let inv = 1.0 / denom;
                let out_h = &mut out[ti * d_res + hi * d_h..ti * d_res + (hi + 1) * d_h];
                for ki in 0..k_cnt {
                    let w = logits[ki] * inv;
                    let v_h = &bank[src.bank_slots[ki]][ti * d_res + hi * d_h..ti * d_res + (hi + 1) * d_h];
                    for j in 0..d_h {
                        out_h[j] += w * v_h[j];
                    }
                }
            }
        }
        Ok(out)
    }

    /// Exact CPU reference for `LoopResWeights::eval_depth_gate` (`AdaptiveDepthGate.forward`).
    /// Returns `(g_out [T], logits [T])`.
    pub fn eval_depth_gate_cpu(
        &self,
        h_pre: &[f32],
        h_cur: &[f32],
        pass_1based: usize,
        t: usize,
        hard_gating: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(self.has_v2_adaptive(), "LoopResV2Host has no v2 adaptive weights");
        ensure!(pass_1based >= 2, "pass_1based must be >= 2");
        let c = &self.cfg;
        let d_res = c.d_res();
        let hc = c.hc_count;
        let d = c.hidden_size;
        let p = (pass_1based - 2).min(self.dg_passes.len() - 1);
        let gp = &self.dg_passes[p];
        let hid = self.dg_hid;

        let h_pre_hat = per_stream_rmsnorm_cpu(h_pre, self.dg_norm_pre_scale.as_ref().unwrap(), t, hc, d, c.rms_norm_eps);
        let h_cur_hat = per_stream_rmsnorm_cpu(h_cur, self.dg_norm_cur_scale.as_ref().unwrap(), t, hc, d, c.rms_norm_eps);

        let mut g_out = vec![0.0_f32; t];
        let mut logits_out = vec![0.0_f32; t];
        for ti in 0..t {
            let mut delta_rms = vec![0.0_f32; hc];
            for ci in 0..hc {
                let base = (ti * hc + ci) * d;
                let mut ss = 0.0_f64;
                for di in 0..d {
                    let df = (h_cur[base + di] - h_pre[base + di]) as f64;
                    ss += df * df;
                }
                delta_rms[ci] = (ss / d as f64 + c.rms_norm_eps as f64).sqrt() as f32;
            }
            let pre_row = &h_pre_hat[ti * d_res..(ti + 1) * d_res];
            let cur_row = &h_cur_hat[ti * d_res..(ti + 1) * d_res];
            let mut logit = gp.b2;
            for hi in 0..hid {
                let mut acc = gp.b1[hi];
                let wp = &gp.w1_pre[hi * d_res..(hi + 1) * d_res];
                let wc = &gp.w1_cur[hi * d_res..(hi + 1) * d_res];
                let wd = &gp.w1_delta[hi * hc..(hi + 1) * hc];
                for j in 0..d_res {
                    acc += pre_row[j] * wp[j] + cur_row[j] * wc[j];
                }
                for ci in 0..hc {
                    acc += delta_rms[ci] * wd[ci];
                }
                let act = acc / (1.0 + (-acc).exp());
                logit += act * gp.w2[hi];
            }
            let g_soft = 1.0 / (1.0 + (-logit).exp());
            logits_out[ti] = logit;
            g_out[ti] = if hard_gating {
                if g_soft >= gp.tau { 1.0 } else { 0.0 }
            } else {
                g_soft
            };
        }
        Ok((g_out, logits_out))
    }

    /// Exact CPU reference for `LoopResWeights::exit_blend` (`AdaptiveLoopResV2Sidecar.exit_blend`).
    pub fn exit_blend_cpu(
        &self,
        h_prev_out: &[f32],
        h_route: &[f32],
        g_depth: &[f32],
        pass_1based: usize,
        t: usize,
    ) -> Result<Vec<f32>> {
        let ea = self.exit_alpha.as_ref().context("LoopResV2Host has no exit_alpha")?;
        ensure!(pass_1based >= 2, "pass_1based must be >= 2");
        let d_res = self.cfg.d_res();
        let p = (pass_1based - 2).min(self.cfg.num_pass_slots() - 1);
        let alpha_slice = &ea[p * d_res..(p + 1) * d_res];
        let mut out = vec![0.0_f32; t * d_res];
        for ti in 0..t {
            let g = g_depth[ti];
            for j in 0..d_res {
                let idx = ti * d_res + j;
                let prev = h_prev_out[idx];
                out[idx] = prev + (g * alpha_slice[j].tanh()) * (h_route[idx] - prev);
            }
        }
        Ok(out)
    }

    // ---------------- Mission #56: Pure-CPU Reference for FLM + LoopMemAttn + Monotonic Halt ----------------

    fn mean_hc_rmsnorm_cpu(x: &[f32], scale: &[f32], t: usize, hc: usize, d: usize, eps: f32) -> Vec<f32> {
        let mut out = vec![0.0_f32; t * d];
        let inv_hc = 1.0_f32 / hc as f32;
        for ti in 0..t {
            let base = ti * hc * d;
            let dst = &mut out[ti * d..(ti + 1) * d];
            let mut sq = 0.0_f32;
            for j in 0..d {
                let mut acc = 0.0_f32;
                for c in 0..hc {
                    acc += x[base + c * d + j];
                }
                let m = acc * inv_hc;
                dst[j] = m;
                sq += m * m;
            }
            let inv_rms = 1.0_f32 / (sq / d as f32 + eps).sqrt();
            for j in 0..d {
                dst[j] = dst[j] * inv_rms * scale[j];
            }
        }
        out
    }

    /// Exact CPU reference for `FinalLoopMixture.apply_offset(h_in)` (`[T, hc * D]`).
    /// Exact `0.0` bypass returning `h_in` untouched when FLM is absent/disabled.
    pub fn flm_apply_offset_cpu(&self, h_in: &[f32], t: usize) -> Result<Vec<f32>> {
        let d_res = self.cfg.d_res();
        ensure!(h_in.len() == t * d_res, "flm_apply_offset_cpu length mismatch");
        let Some(flm) = self.flm.as_ref() else {
            return Ok(h_in.to_vec());
        };
        let d = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let mut out = h_in.to_vec();
        if flm.branch_scale == 0.0 {
            return Ok(out);
        }
        for ti in 0..t {
            for c in 0..hc {
                let row = (ti * hc + c) * d;
                for j in 0..d {
                    out[row + j] += flm.branch_scale * flm.delta_branch[j];
                }
            }
        }
        Ok(out)
    }

    /// Exact CPU reference for `FinalLoopMixture.compute_gate(h_pass1)` -> `(gate [T], logits [T])`.
    pub fn flm_compute_gate_cpu(&self, h_pass1: &[f32], t: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let d_res = self.cfg.d_res();
        ensure!(h_pass1.len() == t * d_res, "flm_compute_gate_cpu length mismatch");
        let Some(flm) = self.flm.as_ref() else {
            return Ok((vec![0.0_f32; t], vec![0.0_f32; t]));
        };
        let d = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let xn = Self::mean_hc_rmsnorm_cpu(h_pass1, &flm.norm_scale, t, hc, d, flm.rms_norm_eps);
        let mut gate = vec![0.0_f32; t];
        let mut logits = vec![0.0_f32; t];
        for ti in 0..t {
            let row = &xn[ti * d..(ti + 1) * d];
            let logit = if flm.gate_hidden > 0 {
                let gh = flm.gate_hidden;
                let wgi = flm.w_gate_in.as_ref().unwrap();
                let bgi = flm.b_gate_in.as_ref().unwrap();
                let mut acc = flm.b_gate;
                for hi in 0..gh {
                    let mut z = bgi[hi];
                    let wrow = &wgi[hi * d..(hi + 1) * d];
                    for j in 0..d {
                        z += row[j] * wrow[j];
                    }
                    let act = z / (1.0 + (-z).exp());
                    acc += act * flm.w_gate[hi];
                }
                acc
            } else {
                let mut acc = flm.b_gate;
                for j in 0..d {
                    acc += row[j] * flm.w_gate[j];
                }
                acc
            };
            logits[ti] = logit;
            gate[ti] = 1.0 / (1.0 + (-logit).exp());
        }
        Ok((gate, logits))
    }

    /// Exact CPU reference for `FinalLoopMixture.mix_branches(h_pass1, y_unshifted, y_shifted)`.
    /// Exact `0.0` bypass returning `(y_unshifted, zeros)` when FLM is absent/disabled.
    pub fn flm_mix_branches_cpu(
        &self,
        h_pass1: &[f32],
        y_unshifted: &[f32],
        y_shifted: &[f32],
        t: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let d_res = self.cfg.d_res();
        ensure!(
            h_pass1.len() == t * d_res && y_unshifted.len() == t * d_res && y_shifted.len() == t * d_res,
            "flm_mix_branches_cpu length mismatch"
        );
        if self.flm.is_none() {
            return Ok((y_unshifted.to_vec(), vec![0.0_f32; t]));
        }
        let (gate, _) = self.flm_compute_gate_cpu(h_pass1, t)?;
        let mut out = vec![0.0_f32; t * d_res];
        for ti in 0..t {
            let g = gate[ti];
            let base = ti * d_res;
            for j in 0..d_res {
                let u = y_unshifted[base + j];
                out[base + j] = u + g * (y_shifted[base + j] - u);
            }
        }
        Ok((out, gate))
    }

    /// Exact CPU reference for `LoopMemAttn.forward(h_curr, mem_states)` -> `(mem_out [T*d_res], attn [T*H_m*M])`.
    /// Exact `0.0` bypass returning `(h_curr, empty)` when v2.2 InputMixer is absent/disabled.
    pub fn v22_mem_attn_cpu(
        &self,
        h_curr: &[f32],
        mem_states: &[&[f32]],
        t: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let d_res = self.cfg.d_res();
        ensure!(h_curr.len() == t * d_res, "v22_mem_attn_cpu h_curr length mismatch");
        let Some(mx) = self.v22_mixer.as_ref() else {
            return Ok((h_curr.to_vec(), Vec::new()));
        };
        ensure!(!mem_states.is_empty(), "v22_mem_attn_cpu requires at least 1 mem_state");
        let used = &mem_states[mem_states.len().saturating_sub(mx.max_mem_slots)..];
        let m_cnt = used.len();
        let d = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let r = mx.mem_rank;
        let h_m = mx.mem_num_heads;
        let dh = r / h_m;
        let scale = 1.0_f32 / (dh as f32).sqrt();

        let matvec_t = |x: &[f32], w: &[f32], out_dim: usize, in_dim: usize| -> Vec<f32> {
            let mut y = vec![0.0_f32; t * out_dim];
            for ti in 0..t {
                let xr = &x[ti * in_dim..(ti + 1) * in_dim];
                let yr = &mut y[ti * out_dim..(ti + 1) * out_dim];
                for o in 0..out_dim {
                    let wr = &w[o * in_dim..(o + 1) * in_dim];
                    let mut acc = 0.0_f32;
                    for j in 0..in_dim {
                        acc += xr[j] * wr[j];
                    }
                    yr[o] = acc;
                }
            }
            y
        };

        let q_norm = Self::mean_hc_rmsnorm_cpu(h_curr, &mx.norm_scale, t, hc, d, mx.rms_norm_eps);
        let q = matvec_t(&q_norm, &mx.w_q, r, d);
        let mut ks = Vec::with_capacity(m_cnt);
        let mut vs = Vec::with_capacity(m_cnt);
        for &st in used {
            ensure!(st.len() == t * d_res, "v22_mem_attn_cpu mem_state length mismatch");
            let sn = Self::mean_hc_rmsnorm_cpu(st, &mx.norm_scale, t, hc, d, mx.rms_norm_eps);
            ks.push(matvec_t(&sn, &mx.w_k, r, d));
            vs.push(matvec_t(&sn, &mx.w_v, r, d));
        }

        let mut attn_out = vec![0.0_f32; t * h_m * m_cnt];
        let mut ctx_gated = vec![0.0_f32; t * r];
        for ti in 0..t {
            let mut ctx = vec![0.0_f32; r];
            for hi in 0..h_m {
                let mut sc = vec![0.0_f32; m_cnt];
                let mut max_sc = f32::NEG_INFINITY;
                for m in 0..m_cnt {
                    let mut dot = 0.0_f32;
                    let off = ti * r + hi * dh;
                    for j in 0..dh {
                        dot += q[off + j] * ks[m][off + j];
                    }
                    let s = dot * scale + mx.slot_bias[hi * mx.max_mem_slots + m];
                    sc[m] = s;
                    if s > max_sc {
                        max_sc = s;
                    }
                }
                let mut sum_e = 0.0_f32;
                for m in 0..m_cnt {
                    sc[m] = (sc[m] - max_sc).exp();
                    sum_e += sc[m];
                }
                for m in 0..m_cnt {
                    let w = sc[m] / sum_e;
                    attn_out[(ti * h_m + hi) * m_cnt + m] = w;
                    let off = ti * r + hi * dh;
                    for j in 0..dh {
                        ctx[hi * dh + j] += w * vs[m][off + j];
                    }
                }
            }
            let mut g_dot = mx.b_out_gate;
            for j in 0..r {
                g_dot += ctx[j] * mx.w_out_gate[j];
            }
            let g = 1.0 / (1.0 + (-g_dot).exp());
            for j in 0..r {
                ctx_gated[ti * r + j] = ctx[j] * g;
            }
        }

        let delta_d = matvec_t(&ctx_gated, &mx.w_o, d, r);
        let mut out = h_curr.to_vec();
        for ti in 0..t {
            let dd = &delta_d[ti * d..(ti + 1) * d];
            for c in 0..hc {
                let row = (ti * hc + c) * d;
                for j in 0..d {
                    out[row + j] += dd[j];
                }
            }
        }
        Ok((out, attn_out))
    }

    /// Exact CPU reference for `LoopResV22InputMixer.forward(h0, mem_states, pass_1based)`.
    /// Exact `0.0` bypass returning `(h0, 0.0, empty)` when v2.2 InputMixer is absent/disabled.
    pub fn v22_input_mix_cpu(
        &self,
        h0: &[f32],
        mem_states: &[&[f32]],
        pass_1based: usize,
        t: usize,
    ) -> Result<(Vec<f32>, f32, Vec<f32>)> {
        let d_res = self.cfg.d_res();
        ensure!(h0.len() == t * d_res, "v22_input_mix_cpu h0 length mismatch");
        let Some(mx) = self.v22_mixer.as_ref() else {
            return Ok((h0.to_vec(), 0.0, Vec::new()));
        };
        ensure!(!mem_states.is_empty(), "v22_input_mix_cpu requires at least 1 mem_state");
        let h_curr = *mem_states.last().unwrap();
        let (mem_out, attn) = self.v22_mem_attn_cpu(h_curr, mem_states, t)?;
        let slot = pass_1based.saturating_sub(1).min(mx.alpha_raw.len() - 1);
        let alpha_t = mx.alpha_raw[slot].tanh();
        if alpha_t == 0.0 {
            return Ok((h0.to_vec(), 0.0, attn));
        }
        let mut out = vec![0.0_f32; t * d_res];
        for i in 0..out.len() {
            out[i] = h0[i] + alpha_t * (mem_out[i] - h0[i]);
        }
        Ok((out, alpha_t, attn))
    }

    /// Exact CPU reference for `DecoupledMonotonicHaltGate.predict_halt_prob(h_t, pass_idx)`.
    pub fn v22_predict_halt_prob_cpu(
        &self,
        h_t: &[f32],
        pass_idx: usize,
        t: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let d_res = self.cfg.d_res();
        ensure!(h_t.len() == t * d_res, "v22_predict_halt_prob_cpu length mismatch");
        let Some(ht) = self.v22_halt.as_ref() else {
            return Ok((vec![0.0_f32; t], vec![0.0_f32; t]));
        };
        let d = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let h_h = ht.halt_hidden;
        let p = &ht.passes[pass_idx.min(ht.passes.len() - 1)];
        let xn = Self::mean_hc_rmsnorm_cpu(h_t, &ht.norm_scale, t, hc, d, ht.rms_norm_eps);
        let mut p_halt = vec![0.0_f32; t];
        let mut logits = vec![0.0_f32; t];
        for ti in 0..t {
            let row = &xn[ti * d..(ti + 1) * d];
            let mut logit = p.b2;
            for hi in 0..h_h {
                let mut z = p.b1[hi];
                let wrow = &p.w1[hi * d..(hi + 1) * d];
                for j in 0..d {
                    z += row[j] * wrow[j];
                }
                let act = z / (1.0 + (-z).exp());
                logit += act * p.w2[hi];
            }
            logits[ti] = logit;
            p_halt[ti] = 1.0 / (1.0 + (-logit).exp());
        }
        Ok((p_halt, logits))
    }

    /// Exact CPU reference for `DecoupledMonotonicHaltGate.rollout_monotonic(h_states, tau, min_passes)`.
    /// Exact `0.0` bypass returning the last `h_state` untouched when v2.2 HaltGate is absent/disabled.
    pub fn v22_rollout_monotonic_cpu(
        &self,
        h_states: &[&[f32]],
        t: usize,
        tau_override: Option<f32>,
        min_passes: usize,
    ) -> Result<MonotonicHaltRolloutHost> {
        ensure!(!h_states.is_empty(), "v22_rollout_monotonic_cpu requires at least 1 state");
        let d_res = self.cfg.d_res();
        let Some(ht) = self.v22_halt.as_ref() else {
            let last = *h_states.last().unwrap();
            ensure!(last.len() == t * d_res, "v22_rollout_monotonic_cpu length mismatch");
            return Ok(MonotonicHaltRolloutHost {
                frozen_out: last.to_vec(),
                steps_used: vec![h_states.len(); t],
                active_masks: vec![vec![true; t]; h_states.len()],
                p_halts: vec![vec![0.0_f32; t]; h_states.len()],
                logits: vec![vec![0.0_f32; t]; h_states.len()],
            });
        };
        let eff_tau = tau_override.unwrap_or(ht.halt_tau);
        let eff_min = min_passes.clamp(1, h_states.len());
        let mut active = vec![true; t];
        let mut frozen_out = h_states[0].to_vec();
        let mut steps_used = vec![0usize; t];
        let mut active_masks = Vec::with_capacity(h_states.len());
        let mut p_halts = Vec::with_capacity(h_states.len());
        let mut logits = Vec::with_capacity(h_states.len());

        for (t_idx, &h_t) in h_states.iter().enumerate() {
            ensure!(h_t.len() == t * d_res, "v22_rollout_monotonic_cpu state {t_idx} length mismatch");
            for ti in 0..t {
                if active[ti] {
                    let base = ti * d_res;
                    frozen_out[base..base + d_res].copy_from_slice(&h_t[base..base + d_res]);
                    steps_used[ti] += 1;
                }
            }
            let (p_t, l_t) = self.v22_predict_halt_prob_cpu(h_t, t_idx, t)?;
            if (t_idx + 1) >= eff_min {
                for ti in 0..t {
                    active[ti] = active[ti] && (p_t[ti] < eff_tau);
                }
            }
            p_halts.push(p_t);
            logits.push(l_t);
            active_masks.push(active.clone());
        }

        Ok(MonotonicHaltRolloutHost {
            frozen_out,
            steps_used,
            active_masks,
            p_halts,
            logits,
        })
    }
}

// ======================================================================================
// Mission #10 (10c): FlashLoop (arXiv:2609.29812) Training-Free Looped Transformer Runtime
// ======================================================================================

/// Cross-loop QSA KV cache policy for `LoopRes` under `FlashLoop` (`arXiv:2609.29812`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FlashLoopKvPolicy {
    /// Exact `A_FULL` per-pass KV slots (`n_full + (R - 1) * n_core_full`); default when FlashLoop is off.
    Full,
    /// Cross-loop base-KV reuse (`n_extra_kv_slots == 0`): cuts QSA KV VRAM up to `1.8x` (`R=2`) / `3.4x` (`R=4`).
    ShareBaseKv,
    /// Quantized base KV + 4-bit cross-loop KV residual deltas for active tokens only (FlashLoop §4.3).
    ResidualQuantized4Bit,
}

impl FlashLoopKvPolicy {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().replace('_', "-").as_str() {
            "full" | "a-full" => Some(Self::Full),
            "share-base" | "share-base-kv" | "shared" => Some(Self::ShareBaseKv),
            "residual-4bit" | "residual" | "q4-residual" => Some(Self::ResidualQuantized4Bit),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::ShareBaseKv => "share-base",
            Self::ResidualQuantized4Bit => "residual-4bit",
        }
    }
}

/// Configuration for `FlashLoop` (`arXiv:2609.29812`): training-free cross-loop token-sparse
/// updates, loop-aware sparse attention with global probability mass caching, and 4-bit KV residuals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlashLoopConfig {
    pub enabled: bool,
    pub kv_policy: FlashLoopKvPolicy,
    /// Per-loop active token retention ratios for loops `r >= 2` (nested subsets, e.g. `[0.50, 0.25, 0.10]`).
    pub token_keep_ratios: Vec<f32>,
    /// Top-K attention key column retention ratio for sparse loops (default `0.15`; >= 10% preserves >90% attn).
    pub attn_col_keep_ratio: f32,
    /// Quantization bit-width for cross-loop KV residuals (`4` default per FlashLoop §5.3.3).
    pub residual_bits: u8,
}

impl Default for FlashLoopConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            kv_policy: FlashLoopKvPolicy::Full,
            token_keep_ratios: vec![0.50, 0.25, 0.10],
            attn_col_keep_ratio: 0.15,
            residual_bits: 4,
        }
    }
}

impl FlashLoopConfig {
    pub fn enabled_default(policy: FlashLoopKvPolicy) -> Self {
        Self {
            enabled: true,
            kv_policy: policy,
            ..Self::default()
        }
    }

    pub fn shares_base_kv(&self) -> bool {
        self.enabled && self.kv_policy == FlashLoopKvPolicy::ShareBaseKv
    }

    /// Expected QSA KV memory reduction ratio vs full `A_FULL` unrolled loop KV (`n_full + (R-1)*n_core_full`).
    pub fn estimated_kv_reduction_x(&self, num_loops: usize, n_full: usize, n_core_full: usize) -> f64 {
        let baseline_layers = (n_full + num_loops.saturating_sub(1) * n_core_full) as f64;
        if !self.enabled || num_loops <= 1 {
            return 1.0;
        }
        let eff_layers = match self.kv_policy {
            FlashLoopKvPolicy::Full => baseline_layers,
            FlashLoopKvPolicy::ShareBaseKv => n_full as f64,
            FlashLoopKvPolicy::ResidualQuantized4Bit => {
                // Base pass at full width + active-token 4-bit residuals (4/16 = 0.25x byte width vs BF16).
                let bit_scale = f64::from(self.residual_bits.clamp(2, 8)) / 16.0;
                let mut extra = 0.0_f64;
                for r in 2..=num_loops {
                    let keep = f64::from(
                        self.token_keep_ratios
                            .get(r - 2)
                            .copied()
                            .unwrap_or_else(|| *self.token_keep_ratios.last().unwrap_or(&0.25))
                            .clamp(0.05, 1.0),
                    );
                    extra += (n_core_full as f64) * keep * bit_scale;
                }
                (n_full as f64) + extra
            }
        };
        (baseline_layers / eff_layers.max(1.0)).max(1.0)
    }
}

/// FlashLoop §4.1 Cross-Loop Token-Sparse Updates:
/// Ranks previously active tokens by normalized hidden-state delta
/// `||h_i^(r) - h_i^(r-1)||_2 / (||h_i^(r-1)||_2 + eps)` and returns a sorted nested subset
/// retaining `ceil(keep_ratio * prev_active.len())` tokens (at least 1).
pub fn select_active_tokens_nested(
    prev_h: &[f32],
    cur_h: &[f32],
    hidden_dim: usize,
    prev_active: &[usize],
    keep_ratio: f32,
) -> Result<Vec<usize>> {
    ensure!(hidden_dim > 0 && prev_h.len() == cur_h.len(), "mismatched hidden buffers");
    let n_toks = prev_h.len() / hidden_dim;
    ensure!(prev_h.len() == n_toks * hidden_dim, "hidden buffer length not divisible by hidden_dim");
    if prev_active.is_empty() {
        return Ok(Vec::new());
    }
    let keep = ((prev_active.len() as f32) * keep_ratio.clamp(0.0, 1.0)).ceil() as usize;
    let keep = keep.clamp(1, prev_active.len());

    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(prev_active.len());
    for &ti in prev_active {
        ensure!(ti < n_toks, "active token index {ti} out of bounds ({n_toks})");
        let p = &prev_h[ti * hidden_dim..(ti + 1) * hidden_dim];
        let c = &cur_h[ti * hidden_dim..(ti + 1) * hidden_dim];
        let mut diff_sq = 0.0_f64;
        let mut base_sq = 0.0_f64;
        for d in 0..hidden_dim {
            let dv = f64::from(c[d] - p[d]);
            diff_sq += dv * dv;
            base_sq += f64::from(p[d]) * f64::from(p[d]);
        }
        let rel = (diff_sq.sqrt() / (base_sq.sqrt() + 1e-6)) as f32;
        scored.push((ti, rel));
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut active: Vec<usize> = scored.into_iter().take(keep).map(|(ti, _)| ti).collect();
    active.sort_unstable();
    Ok(active)
}

/// FlashLoop §4.2 Loop-Aware Sparse Attention update with cached global probability mass:
///   `m_S = sum_{j in S} prev_probs[j]`
///   `p_tilde = softmax(cur_scores_selected)`
///   `o^(r) = prev_out - sum_{j in S} prev_probs[j] * prev_v[j] + m_S * sum_{j in S} p_tilde[j] * cur_v[j]`.
/// When `selected_cols` covers all columns (`m_S == 1`), recovers exact full attention bit-for-bit!
pub fn flashloop_sparse_attn_update(
    prev_out: &[f32],
    prev_probs: &[f32],
    prev_v: &[&[f32]],
    cur_scores_selected: &[f32],
    cur_v_selected: &[&[f32]],
    selected_cols: &[usize],
) -> Result<Vec<f32>> {
    let dim = prev_out.len();
    let k = selected_cols.len();
    ensure!(cur_scores_selected.len() == k && cur_v_selected.len() == k, "selected col length mismatch");
    if k == 0 {
        return Ok(prev_out.to_vec());
    }

    let mut mass = 0.0_f64;
    for &col in selected_cols {
        ensure!(col < prev_probs.len() && col < prev_v.len(), "selected col {col} out of range");
        mass += f64::from(prev_probs[col]);
    }
    let max_s = cur_scores_selected.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut weights = Vec::with_capacity(k);
    let mut z = 0.0_f64;
    for &s in cur_scores_selected {
        let e = f64::from(s - max_s).exp();
        z += e;
        weights.push(e);
    }
    let inv_z = if z > 0.0 { 1.0 / z } else { 1.0 / (k as f64) };

    let mut out = prev_out.to_vec();
    for (idx, &col) in selected_cols.iter().enumerate() {
        let p_old = prev_probs[col];
        let p_new = (mass * weights[idx] * inv_z) as f32;
        let pv = prev_v[col];
        let cv = cur_v_selected[idx];
        ensure!(pv.len() == dim && cv.len() == dim, "value head dim mismatch");
        for d in 0..dim {
            out[d] = out[d] - p_old * pv[d] + p_new * cv[d];
        }
    }
    Ok(out)
}

/// Compact symmetric 4-bit quantized cross-loop KV residual (`[-7, +7]` signed int4 + FP32 scale).
#[derive(Debug, Clone)]
pub struct QuantizedKvResidual4 {
    pub scale: f32,
    pub q_i8: Vec<i8>,
}

/// FlashLoop §4.3 Cross-Loop KV Residual Quantization: quantize `delta = cur_kv - prev_recon`
/// into signed 4-bit symmetric levels (`[-7..=7]`) and reconstruct `prev_recon + dequant(delta)`.
pub fn quantize_kv_residual_4bit(prev_recon: &[f32], cur_kv: &[f32]) -> Result<QuantizedKvResidual4> {
    ensure!(prev_recon.len() == cur_kv.len(), "KV residual length mismatch");
    let mut max_abs = 0.0_f32;
    for (&p, &c) in prev_recon.iter().zip(cur_kv.iter()) {
        max_abs = max_abs.max((c - p).abs());
    }
    let scale = if max_abs > 1e-12 { max_abs / 7.0 } else { 0.0 };
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let q_i8: Vec<i8> = prev_recon
        .iter()
        .zip(cur_kv.iter())
        .map(|(&p, &c)| ((c - p) * inv).round().clamp(-7.0, 7.0) as i8)
        .collect();
    Ok(QuantizedKvResidual4 { scale, q_i8 })
}

pub fn reconstruct_kv_residual_4bit(prev_recon: &[f32], q: &QuantizedKvResidual4) -> Result<Vec<f32>> {
    ensure!(prev_recon.len() == q.q_i8.len(), "KV residual reconstruction length mismatch");
    Ok(prev_recon
        .iter()
        .zip(q.q_i8.iter())
        .map(|(&p, &qi)| p + f32::from(qi) * q.scale)
        .collect())
}

#[cfg(test)]
mod flashloop_tests {
    use super::*;

    #[test]
    fn flashloop_nested_tokens_sparse_attn_and_kv_residual_outperform_direct_quant() {
        // 1. Nested token selection retains highest relative-change tokens strictly inside prev_active.
        let prev = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let cur = vec![1.01, 0.0, 1.50, 0.20, 1.02, 0.0, 1.80, -0.30];
        let active1 = select_active_tokens_nested(&prev, &cur, 2, &[0, 1, 2, 3], 0.5).unwrap();
        assert_eq!(active1, vec![1, 3]);
        let active2 = select_active_tokens_nested(&prev, &cur, 2, &active1, 0.5).unwrap();
        assert_eq!(active2, vec![3]);

        // 2. Loop-aware sparse attention recovers exact full attention when all cols selected,
        //    and preserves global softmax scale when updating dominant columns only.
        let v0 = [1.0_f32, 0.0];
        let v1 = [0.0_f32, 2.0];
        let v2 = [3.0_f32, 1.0];
        let prev_v: [&[f32]; 3] = [&v0, &v1, &v2];
        let prev_p = [0.6_f32, 0.3, 0.1];
        let prev_out = [
            0.6 * v0[0] + 0.3 * v1[0] + 0.1 * v2[0],
            0.6 * v0[1] + 0.3 * v1[1] + 0.1 * v2[1],
        ];
        let v0_new = [1.2_f32, 0.1];
        let v1_new = [0.1_f32, 2.1];
        let out_sparse = flashloop_sparse_attn_update(
            &prev_out,
            &prev_p,
            &prev_v,
            &[0.6_f32.ln(), 0.3_f32.ln()],
            &[&v0_new, &v1_new],
            &[0, 1],
        )
        .unwrap();
        let expected = [
            0.6 * v0_new[0] + 0.3 * v1_new[0] + 0.1 * v2[0],
            0.6 * v0_new[1] + 0.3 * v1_new[1] + 0.1 * v2[1],
        ];
        assert!((out_sparse[0] - expected[0]).abs() < 1e-5);
        assert!((out_sparse[1] - expected[1]).abs() < 1e-5);

        // 3. 4-bit KV residual quantization achieves >10x lower MSE than direct 4-bit full-KV quant!
        let base_kv: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.25).collect();
        let next_kv: Vec<f32> = base_kv
            .iter()
            .enumerate()
            .map(|(i, &b)| b + 0.04 * ((i as f32) * 0.3).sin())
            .collect();
        let q_res = quantize_kv_residual_4bit(&base_kv, &next_kv).unwrap();
        let recon_res = reconstruct_kv_residual_4bit(&base_kv, &q_res).unwrap();
        let zeros = vec![0.0_f32; 64];
        let q_direct = quantize_kv_residual_4bit(&zeros, &next_kv).unwrap();
        let recon_direct = reconstruct_kv_residual_4bit(&zeros, &q_direct).unwrap();
        let mse = |a: &[f32], b: &[f32]| -> f32 {
            a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / (a.len() as f32)
        };
        let mse_res = mse(&recon_res, &next_kv);
        let mse_direct = mse(&recon_direct, &next_kv);
        assert!(mse_res * 100.0 < mse_direct, "residual MSE {mse_res} should be << direct MSE {mse_direct}");

        // 4. Qwen4-35B-A3B KV reduction estimate (`n_full = 8, n_core_full = 8`).
        let fl_share = FlashLoopConfig::enabled_default(FlashLoopKvPolicy::ShareBaseKv);
        assert!((fl_share.estimated_kv_reduction_x(2, 8, 8) - 2.0).abs() < 1e-6);
        assert!((fl_share.estimated_kv_reduction_x(4, 8, 8) - 4.0).abs() < 1e-6);
        let fl_res = FlashLoopConfig::enabled_default(FlashLoopKvPolicy::ResidualQuantized4Bit);
        assert!(fl_res.estimated_kv_reduction_x(4, 8, 8) > 3.0);
    }

    #[test]
    fn lite_halt_probe_exact_dot_json_and_safetensors_abi() {
        use safetensors::{Dtype, serialize_to_file, tensor::TensorView};

        assert_eq!(HaltProbeKind::parse("lite"), Some(HaltProbeKind::Lite));
        assert_eq!(HaltProbeKind::parse("ebm"), Some(HaltProbeKind::Ebm));
        assert_eq!(HaltProbeKind::parse("unknown"), None);

        let w = vec![1.5_f32, -2.0, 0.5, 1.0];
        let b = -0.25_f32;
        let probe = LiTeHaltProbe::from_weights(w.clone(), b, 0.70, false).unwrap();
        assert_eq!(probe.param_count(), 5);

        // Positive settling state -> logit = 1.5*1 - 2*(-1) + 0.5*2 + 1*0.5 - 0.25 = 4.75 -> p > 0.99 -> halt.
        let h_settle = [1.0_f32, -1.0, 2.0, 0.5];
        let logit = probe.stop_logit(&h_settle).unwrap();
        assert!((logit - 4.75).abs() < 1e-6);
        let (halt, prob) = probe.should_halt(&h_settle, None).unwrap();
        assert!(halt);
        assert!((prob - 1.0 / (1.0 + (-4.75_f32).exp())).abs() < 1e-6);

        // Unsettled state -> logit = -1.5 - 2.0 - 0.5 - 0.25 = -4.25 -> p < 0.02 -> continue.
        let h_cont = [-1.0_f32, 1.0, -1.0, 0.0];
        let (halt2, prob2) = probe.should_halt(&h_cont, None).unwrap();
        assert!(!halt2);
        assert!(prob2 < 0.02);

        // Normalized-input mode (`normalize_input = true`) scales state to unit L2 norm (eps=1e-8).
        let probe_norm = LiTeHaltProbe::from_weights(w.clone(), b, 0.50, true).unwrap();
        let l1 = probe_norm.stop_logit(&[2.0, 0.0, 0.0, 0.0]).unwrap();
        let l2 = probe_norm.stop_logit(&[200.0, 0.0, 0.0, 0.0]).unwrap();
        assert!((l1 - l2).abs() < 1e-5);
        assert!((l1 - (1.5 - 0.25)).abs() < 1e-5);

        // Exact `lite_halt_probe_v1` JSON round-trip matching `loopres_v2_module.py::LiTeHaltProbe.save_probe`.
        let dir = tempfile::tempdir().unwrap();
        let json_path = dir.path().join("lite_halt.json");
        probe.save_json(&json_path).unwrap();
        let loaded_json = LiTeHaltProbe::load_json(&json_path).unwrap();
        assert_eq!(loaded_json, probe);

        // Safetensors load round-trip (`lite_halt.linear.weight` [1, d] + `lite_halt.linear.bias` [1]).
        let st_path = dir.path().join("lite_halt.safetensors");
        let w_bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let b_bytes = b.to_le_bytes();
        serialize_to_file(
            [
                ("lite_halt.linear.weight", TensorView::new(Dtype::F32, vec![1, 4], &w_bytes).unwrap()),
                ("lite_halt.linear.bias", TensorView::new(Dtype::F32, vec![1], &b_bytes).unwrap()),
            ],
            None,
            &st_path,
        )
        .unwrap();
        let loaded_st = LiTeHaltProbe::load_safetensors(&st_path, 0.70, false).unwrap();
        assert_eq!(loaded_st, probe);
    }
}

// ======================================================================================
// Mission #11 (11b): LiTe Linear Halt Probe (`arXiv:2612.12575`) — `--halt-probe lite|ebm`
// ======================================================================================

/// Wire format identifier shared with `hua35b/scripts/v2_loopres/loopres_v2_module.py::LiTeHaltProbe`.
pub const LITE_HALT_PROBE_FORMAT: &str = "lite_halt_probe_v1";

/// Adaptive halting backend selected via `--halt-probe lite|ebm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HaltProbeKind {
    /// `LiTe` (`arXiv:2612.12575`): single `O(d)` dot-product logistic halt gate (`d + 1` FP32 params).
    #[default]
    Lite,
    /// Energy-Based Model / Concept-CRAM halt head (`P2` EBM energy threshold).
    Ebm,
}

impl HaltProbeKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "lite" | "linear" | "lite_probe" => Some(Self::Lite),
            "ebm" | "energy" | "cram" => Some(Self::Ebm),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Lite => "lite",
            Self::Ebm => "ebm",
        }
    }
}

// ======================================================================================
// Mission #42: Constructive-Progress Remaining-Gain Halting (`arXiv:2611.24001`, P1.2)
// ======================================================================================

/// Exact offline remaining constructive progress target (`arXiv:2611.24001`, Eqs. 1–2):
///   `Omega_t = max_{0 <= j < K} G_j - max_{0 <= j <= t} G_j >= 0`.
///
/// Properties:
/// - Non-negative (`Omega_t >= 0.0`) for all `t`,
/// - Monotone non-increasing (`Omega_{t+1} <= Omega_t`),
/// - Terminal zero (`Omega_{K-1} == 0.0`).
pub fn compute_remaining_constructive_progress(frontier_values: &[f32]) -> Vec<f32> {
    if frontier_values.is_empty() {
        return Vec::new();
    }
    let mut g_max = f32::NEG_INFINITY;
    for &g in frontier_values {
        if g.is_finite() && g > g_max {
            g_max = g;
        }
    }
    if !g_max.is_finite() {
        return vec![0.0_f32; frontier_values.len()];
    }
    let mut running_best = f32::NEG_INFINITY;
    let mut out = Vec::with_capacity(frontier_values.len());
    for &g in frontier_values {
        if g.is_finite() && g > running_best {
            running_best = g;
        }
        let omega = if running_best.is_finite() {
            (g_max - running_best).max(0.0_f32)
        } else {
            0.0_f32
        };
        out.push(omega);
    }
    if let Some(last) = out.last_mut() {
        *last = 0.0_f32;
    }
    out
}

/// Causal trajectory features observed at reasoning step `t` for remaining-progress estimation.
#[derive(Debug, Clone, Copy)]
pub struct ConstructiveProgressStepFeatures<'a> {
    /// Zero-indexed reasoning step `t` (`t == 0` is initial pass / exact identity step).
    pub step_index: usize,
    /// Current hidden/concept state `h_t` of length `input_dim`.
    pub state: &'a [f32],
    /// Short-range step displacement `||h_t - h_{t-1}||_2 >= 0` (`0.0` at `t == 0`).
    pub step_delta_l2: f32,
    /// Short-range angular drift `1 - cos(h_t, h_{t-1}) in [0, 2]` (`0.0` at `t == 0`).
    pub cosine_drift: f32,
    /// Causal marginal frontier gain (or negative entropy/margin delta) at step `t`.
    pub frontier_gain_delta: f32,
}

impl<'a> ConstructiveProgressStepFeatures<'a> {
    /// Compute causal step features directly from `cur_state` (`h_t`) and optional `prev_state` (`h_{t-1}`).
    pub fn from_states(
        step_index: usize,
        cur_state: &'a [f32],
        prev_state: Option<&[f32]>,
        frontier_gain_delta: f32,
    ) -> Result<Self> {
        ensure!(!cur_state.is_empty(), "ConstructiveProgressStepFeatures state must be non-empty");
        let (step_delta_l2, cosine_drift) = if step_index == 0 {
            (0.0_f32, 0.0_f32)
        } else if let Some(prev) = prev_state {
            ensure!(
                prev.len() == cur_state.len(),
                "prev_state dim {} != cur_state dim {}",
                prev.len(),
                cur_state.len()
            );
            let mut diff_sq = 0.0_f64;
            let mut dot = 0.0_f64;
            let mut na = 0.0_f64;
            let mut nb = 0.0_f64;
            for (&a, &b) in cur_state.iter().zip(prev.iter()) {
                let d = f64::from(a) - f64::from(b);
                diff_sq += d * d;
                dot += f64::from(a) * f64::from(b);
                na += f64::from(a) * f64::from(a);
                nb += f64::from(b) * f64::from(b);
            }
            let l2 = diff_sq.sqrt() as f32;
            let cos = (dot / (na.sqrt().max(1e-12) * nb.sqrt().max(1e-12))).clamp(-1.0, 1.0) as f32;
            (l2, (1.0 - cos).clamp(0.0, 2.0))
        } else {
            (0.0_f32, 0.0_f32)
        };
        Ok(Self {
            step_index,
            state: cur_state,
            step_delta_l2,
            cosine_drift,
            frontier_gain_delta: if frontier_gain_delta.is_finite() { frontier_gain_delta } else { 0.0 },
        })
    }
}

/// Opt-in causal remaining-progress halt head (`arXiv:2611.24001`):
/// predicts non-negative remaining constructive progress `Omega_hat_t >= 0` from causal
/// trajectory features `X_t` and halts online once `t >= max(min_steps, 1)` and `Omega_hat_t <= tau_omega`.
///
/// Default-OFF (`enabled == false` or `LiTeHaltProbe::progress_gate == None`): zero overhead and
/// exact `t == 0` identity preserved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstructiveProgressHaltGate {
    #[serde(default)]
    pub enabled: bool,
    pub input_dim: usize,
    #[serde(default)]
    pub normalize_input: bool,
    #[serde(default)]
    pub state_weight: Vec<f32>,
    #[serde(default)]
    pub step_delta_weight: f32,
    #[serde(default)]
    pub cosine_drift_weight: f32,
    #[serde(default)]
    pub frontier_gain_weight: f32,
    #[serde(default)]
    pub bias: f32,
    /// When `true`, maps raw linear score via `softplus(z) > 0`; otherwise `max(0.0, z) >= 0`.
    #[serde(default)]
    pub use_softplus: bool,
    /// Halt threshold `tau_omega >= 0`: halt once `Omega_hat_t <= tau_omega` (for `t >= min_steps.max(1)`).
    pub tau_omega: f32,
    /// Minimum step index before the progress gate may fire (clamped to `>= 1` to preserve exact `t == 0` identity).
    #[serde(default = "default_progress_min_steps")]
    pub min_steps: usize,
}

fn default_progress_min_steps() -> usize {
    1
}

impl ConstructiveProgressHaltGate {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.input_dim > 0, "ConstructiveProgressHaltGate input_dim must be > 0");
        ensure!(
            self.state_weight.is_empty() || self.state_weight.len() == self.input_dim,
            "ConstructiveProgressHaltGate state_weight len {} != input_dim {}",
            self.state_weight.len(),
            self.input_dim
        );
        ensure!(
            self.tau_omega.is_finite() && self.tau_omega >= 0.0,
            "ConstructiveProgressHaltGate tau_omega must be finite and >= 0, got {}",
            self.tau_omega
        );
        ensure!(
            self.step_delta_weight.is_finite()
                && self.cosine_drift_weight.is_finite()
                && self.frontier_gain_weight.is_finite()
                && self.bias.is_finite(),
            "ConstructiveProgressHaltGate weights/bias must be finite"
        );
        Ok(())
    }

    /// Predict causal non-negative remaining constructive progress `Omega_hat_t >= 0`.
    pub fn predict_remaining_progress(&self, features: &ConstructiveProgressStepFeatures<'_>) -> Result<f32> {
        ensure!(
            features.state.len() == self.input_dim,
            "ConstructiveProgressHaltGate state dim {} != input_dim {}",
            features.state.len(),
            self.input_dim
        );
        let mut raw = f64::from(self.bias)
            + f64::from(self.step_delta_weight) * f64::from(features.step_delta_l2.max(0.0))
            + f64::from(self.cosine_drift_weight) * f64::from(features.cosine_drift.max(0.0))
            + f64::from(self.frontier_gain_weight) * f64::from(features.frontier_gain_delta);
        if !self.state_weight.is_empty() {
            let inv_norm = if self.normalize_input {
                let mut sum_sq = 0.0_f64;
                for &v in features.state {
                    sum_sq += f64::from(v) * f64::from(v);
                }
                1.0 / sum_sq.sqrt().max(1e-8)
            } else {
                1.0
            };
            for (&w, &x) in self.state_weight.iter().zip(features.state.iter()) {
                raw += f64::from(w) * (f64::from(x) * inv_norm);
            }
        }
        let z = raw as f32;
        let omega_hat = if self.use_softplus {
            if z > 20.0 {
                z
            } else if z < -20.0 {
                z.exp()
            } else {
                (1.0_f32 + z.exp()).ln()
            }
        } else {
            z.max(0.0_f32)
        };
        Ok(omega_hat.max(0.0_f32))
    }

    /// Evaluate the remaining-progress halt condition at `features.step_index`.
    /// Strictly preserves exact `t == 0` identity: never halts at `step_index == 0` or `< min_steps.max(1)`.
    pub fn should_halt_at_step(
        &self,
        features: &ConstructiveProgressStepFeatures<'_>,
        tau_omega_override: Option<f32>,
    ) -> Result<(bool, f32)> {
        if !self.enabled {
            return Ok((false, f32::INFINITY));
        }
        let omega_hat = self.predict_remaining_progress(features)?;
        let min_t = self.min_steps.max(1);
        if features.step_index < min_t {
            return Ok((false, omega_hat));
        }
        let tau = tau_omega_override.unwrap_or(self.tau_omega);
        Ok((omega_hat <= tau, omega_hat))
    }
}

/// Stateful online tracker maintaining the causal monotone remaining-progress envelope
/// `tilde_Omega_t = min_{1 <= j <= t} Omega_hat_j` (non-increasing after `t >= 1`, exact `t == 0` identity).
#[derive(Debug, Clone, Copy, Default)]
pub struct ConstructiveProgressTracker {
    best_remaining: Option<f32>,
}

impl ConstructiveProgressTracker {
    pub fn new() -> Self {
        Self { best_remaining: None }
    }

    pub fn reset(&mut self) {
        self.best_remaining = None;
    }

    /// Record causal `omega_hat` at `step_index` and return the monotone causal envelope
    /// (at `step_index == 0`, returns `omega_hat` without clamping future steps to `0`).
    pub fn update(&mut self, step_index: usize, omega_hat: f32) -> f32 {
        let clamped = omega_hat.max(0.0_f32);
        if step_index == 0 {
            self.best_remaining = None;
            return clamped;
        }
        let next = match self.best_remaining {
            Some(prev) => prev.min(clamped),
            None => clamped,
        };
        self.best_remaining = Some(next);
        next
    }
}

/// Combined decision from `LiTeHaltProbe::should_halt_with_progress`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProgressHaltDecision {
    pub should_halt: bool,
    pub lite_stop_prob: f32,
    pub halted_by_lite: bool,
    pub omega_hat: Option<f32>,
    pub halted_by_progress: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LiTeHaltProbeJson {
    format: String,
    #[serde(default)]
    arxiv: String,
    input_dim: usize,
    default_threshold: f32,
    #[serde(default)]
    normalize_input: bool,
    weight: Vec<f32>,
    bias: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    progress_gate: Option<ConstructiveProgressHaltGate>,
}

/// `LiTe` (`arXiv:2612.12575`, Linear Thought Exit) plug-and-play halting gate (`d + 1` FP32 params),
/// with optional opt-in Constructive-Progress Remaining-Gain halt head (`arXiv:2611.24001`, default `None`).
///
/// Exact mirror of `hua35b/scripts/v2_loopres/loopres_v2_module.py::LiTeHaltProbe`:
///   `stop_prob(h) = sigmoid(w^T x + b)` where `x = h` (or `h / max(||h||_2, 1e-8)` if `normalize_input`).
#[derive(Debug, Clone, PartialEq)]
pub struct LiTeHaltProbe {
    pub input_dim: usize,
    pub default_threshold: f32,
    pub normalize_input: bool,
    pub weight: Vec<f32>,
    pub bias: f32,
    /// Optional opt-in remaining-progress gate (`arXiv:2611.24001`). `None` -> zero overhead.
    pub progress_gate: Option<ConstructiveProgressHaltGate>,
}

impl LiTeHaltProbe {
    pub fn from_weights(weight: Vec<f32>, bias: f32, default_threshold: f32, normalize_input: bool) -> Result<Self> {
        ensure!(!weight.is_empty(), "LiTeHaltProbe weight must be non-empty");
        ensure!(bias.is_finite(), "LiTeHaltProbe bias must be finite");
        ensure!(
            default_threshold.is_finite() && (0.0..=1.0).contains(&default_threshold),
            "LiTeHaltProbe default_threshold must be in [0, 1], got {default_threshold}"
        );
        Ok(Self {
            input_dim: weight.len(),
            default_threshold,
            normalize_input,
            weight,
            bias,
            progress_gate: None,
        })
    }

    pub fn with_progress_gate(mut self, gate: ConstructiveProgressHaltGate) -> Result<Self> {
        gate.validate()?;
        ensure!(
            gate.input_dim == self.input_dim,
            "ConstructiveProgressHaltGate input_dim {} != LiTeHaltProbe input_dim {}",
            gate.input_dim,
            self.input_dim
        );
        self.progress_gate = Some(gate);
        Ok(self)
    }

    pub fn has_active_progress_gate(&self) -> bool {
        self.progress_gate.as_ref().is_some_and(|g| g.enabled)
    }

    pub fn param_count(&self) -> usize {
        self.input_dim + 1
    }

    /// Single `O(d)` dot-product halt logit `w^T x + b` matching `LiTeHaltProbe.stop_logit`.
    pub fn stop_logit(&self, state: &[f32]) -> Result<f32> {
        ensure!(
            state.len() == self.input_dim,
            "LiTeHaltProbe state dim {} != input_dim {}",
            state.len(),
            self.input_dim
        );
        let inv_norm = if self.normalize_input {
            let mut sum_sq = 0.0_f64;
            for &v in state {
                sum_sq += f64::from(v) * f64::from(v);
            }
            (1.0 / sum_sq.sqrt().max(1e-8)) as f32
        } else {
            1.0_f32
        };
        let mut dot = 0.0_f64;
        for (&w, &x) in self.weight.iter().zip(state.iter()) {
            dot += f64::from(w) * f64::from(x * inv_norm);
        }
        Ok(dot as f32 + self.bias)
    }

    pub fn stop_prob(&self, state: &[f32]) -> Result<f32> {
        let logit = self.stop_logit(state)?;
        Ok(1.0_f32 / (1.0_f32 + (-logit).exp()))
    }

    /// Returns `(should_halt, stop_prob)` — halts when `stop_prob >= threshold`.
    pub fn should_halt(&self, state: &[f32], threshold: Option<f32>) -> Result<(bool, f32)> {
        let tau = threshold.unwrap_or(self.default_threshold);
        let prob = self.stop_prob(state)?;
        Ok((prob >= tau, prob))
    }

    /// Evaluate LiTe linear halt probe + optional causal remaining-progress gate (`arXiv:2611.24001`).
    ///
    /// When `progress_gate` is `None` or disabled, performs zero progress-gate work and returns the
    /// exact legacy `LiTeHaltProbe::should_halt` decision. When enabled, strictly preserves `t == 0`
    /// identity (the progress gate never halts at `step_index == 0`).
    pub fn should_halt_with_progress(
        &self,
        features: &ConstructiveProgressStepFeatures<'_>,
        lite_threshold: Option<f32>,
        tau_omega_override: Option<f32>,
        tracker: Option<&mut ConstructiveProgressTracker>,
    ) -> Result<ProgressHaltDecision> {
        let (halted_by_lite, lite_stop_prob) = self.should_halt(features.state, lite_threshold)?;
        let Some(gate) = self.progress_gate.as_ref().filter(|g| g.enabled) else {
            return Ok(ProgressHaltDecision {
                should_halt: halted_by_lite,
                lite_stop_prob,
                halted_by_lite,
                omega_hat: None,
                halted_by_progress: false,
            });
        };
        let raw_omega = gate.predict_remaining_progress(features)?;
        let omega = match tracker {
            Some(tr) => tr.update(features.step_index, raw_omega),
            None => raw_omega,
        };
        let min_t = gate.min_steps.max(1);
        let tau_omega = tau_omega_override.unwrap_or(gate.tau_omega);
        let halted_by_progress = features.step_index >= min_t && omega <= tau_omega;
        Ok(ProgressHaltDecision {
            should_halt: halted_by_lite || halted_by_progress,
            lite_stop_prob,
            halted_by_lite,
            omega_hat: Some(omega),
            halted_by_progress,
        })
    }

    pub fn save_json(&self, path: &Path) -> Result<()> {
        let payload = LiTeHaltProbeJson {
            format: LITE_HALT_PROBE_FORMAT.to_string(),
            arxiv: "2612.12575".to_string(),
            input_dim: self.input_dim,
            default_threshold: self.default_threshold,
            normalize_input: self.normalize_input,
            weight: self.weight.clone(),
            bias: self.bias,
            progress_gate: self.progress_gate.clone(),
        };
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
        }
        let text = serde_json::to_string_pretty(&payload)? + "\n";
        fs::write(path, text).with_context(|| format!("writing LiTe halt probe {}", path.display()))
    }

    /// Load a `lite_halt_probe_v1` JSON exported by `loopres_v2_module.py::LiTeHaltProbe.save_probe`.
    pub fn load_json(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).with_context(|| format!("reading LiTe halt probe {}", path.display()))?;
        let obj: LiTeHaltProbeJson =
            serde_json::from_str(&text).with_context(|| format!("parsing LiTe halt probe {}", path.display()))?;
        ensure!(
            obj.format == LITE_HALT_PROBE_FORMAT,
            "unsupported LiTe halt probe format {:?} (expected {:?})",
            obj.format,
            LITE_HALT_PROBE_FORMAT
        );
        ensure!(
            obj.weight.len() == obj.input_dim,
            "LiTe weight len {} != input_dim {}",
            obj.weight.len(),
            obj.input_dim
        );
        let probe = Self::from_weights(obj.weight, obj.bias, obj.default_threshold, obj.normalize_input)?;
        match obj.progress_gate {
            Some(gate) => probe.with_progress_gate(gate),
            None => Ok(probe),
        }
    }

    /// Load a LiTe linear halt probe from `.safetensors` (`lite_halt.linear.weight`/`.bias` or `linear.weight`/`.bias`).
    pub fn load_safetensors(path: &Path, default_threshold: f32, normalize_input: bool) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("reading LiTe safetensors {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes).with_context(|| format!("parsing {}", path.display()))?;
        let (w_name, b_name) = if st.tensor("lite_halt.linear.weight").is_ok() {
            ("lite_halt.linear.weight", "lite_halt.linear.bias")
        } else {
            ("linear.weight", "linear.bias")
        };
        let w_view = st.tensor(w_name).with_context(|| format!("missing {w_name} in {}", path.display()))?;
        let b_view = st.tensor(b_name).with_context(|| format!("missing {b_name} in {}", path.display()))?;
        let read_vec = |view: &safetensors::tensor::TensorView<'_>, name: &str| -> Result<Vec<f32>> {
            let raw = view.data();
            match view.dtype() {
                Dtype::F32 => Ok(raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()),
                Dtype::BF16 => Ok(raw
                    .chunks_exact(2)
                    .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                    .collect()),
                other => bail!("unsupported dtype {other:?} for LiTe tensor {name:?}"),
            }
        };
        let weight = read_vec(&w_view, w_name)?;
        let bias_v = read_vec(&b_view, b_name)?;
        ensure!(bias_v.len() == 1, "LiTe bias must have 1 element, got {}", bias_v.len());
        Self::from_weights(weight, bias_v[0], default_threshold, normalize_input)
    }

    /// Auto-detect `.json` (`lite_halt_probe_v1`) vs `.safetensors`.
    pub fn load_auto(path: &Path) -> Result<Self> {
        if path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("json")) {
            Self::load_json(path)
        } else {
            Self::load_safetensors(path, 0.50, false)
        }
    }
}

/// Mission #46 Pillar 3: Exact speculative-decoding verification policy under `LoopRes-v2` (`R=1/2/3`)
/// and optional `ConstructiveProgressHaltGate` (`Omega_t`, `arXiv:2611.24001`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopResSpecVerifyPolicy {
    /// True iff multi-token (`T > 1`) speculative verification produces the exact same target
    /// distribution as `T = 1` sequential decode (`TVD = 0.0`).
    pub batched_spec_causal: bool,
    /// True iff exact recurrent prefix snapshots can be captured and replayed without rerun.
    pub exact_spec_prefixes: bool,
}

/// Determine whether batched multi-token speculative verification is mathematically prefix-causal
/// under the active `LoopRes-v2` cache policy (`a_full` vs `preview_p1`) and `Omega_t` halt gate.
///
/// Invariants:
/// - `num_loops <= 1`: always preserves `R == 1` hot paths (`batched_spec_causal = true`,
///   `exact_spec_prefixes = spec_prefixes`).
/// - `LoopRes-v2 preview_p1` (`has_loopres && is_preview_p1 && !omega_gate_active`): Mission #52 P0
///   batched read-only `PreviewP1` Conv1d + GDN + QSA kernels evaluate every token `t` in Pass `r >= 2`
///   strictly against Pass 1's pre-token prefix `(conv_p1[t-1], S^(1)_{t-1}, KV^(1)[0..t-1])` plus
///   Pass `r`'s own `(k_t^(r), v_t^(r))` with zero state mutation, and `exit_blend` is per-token.
///   Therefore batched multi-token verification (both static and `early_exit_active`) is bit-exact
///   with serial `T = 1` decode (`TVD = 0.0`) whenever `spec_prefixes` is enabled.
/// - `LoopRes-v2 a_full` (`has_loopres && !is_preview_p1 && !early_exit_active && !omega_gate_active`):
///   every pass `r >= 2` owns isolated persistent KV & GDN state across steps -> 100% prefix-causal.
/// - `a_full` with dynamic early-exit or `Omega_t` halt gate: routes to serial `T = 1` verification.
pub const fn loopres_spec_verify_policy(
    num_loops: usize,
    has_loopres: bool,
    is_preview_p1: bool,
    early_exit_active: bool,
    omega_gate_active: bool,
    spec_prefixes: bool,
) -> LoopResSpecVerifyPolicy {
    if num_loops <= 1 {
        return LoopResSpecVerifyPolicy {
            batched_spec_causal: true,
            exact_spec_prefixes: spec_prefixes,
        };
    }
    if omega_gate_active {
        return LoopResSpecVerifyPolicy {
            batched_spec_causal: false,
            exact_spec_prefixes: false,
        };
    }
    if has_loopres && is_preview_p1 {
        return LoopResSpecVerifyPolicy {
            batched_spec_causal: spec_prefixes,
            exact_spec_prefixes: spec_prefixes,
        };
    }
    let non_causal = has_loopres && early_exit_active;
    LoopResSpecVerifyPolicy {
        batched_spec_causal: !non_causal,
        exact_spec_prefixes: spec_prefixes && !non_causal,
    }
}

/// Guard speculative benchmark arms against silent `R = 1` target-depth bypass when `LoopRes-v2`
/// (`num_loops >= 2`) is active. Single-pass `TreeSpark` / `DFlash2Tree` kernels run `R == 1`
/// exclusively; when `num_loops >= 2`, users must verify with `mtp`, `mtp_adaptive`, `loopmax`,
/// or `dflash2` (two-stage `R = num_loops` full-depth verify), or pass `--default-loops 1` / `--no-loop`.
pub fn validate_spec_arm_loopres_compat(arm_kind: &str, num_loops: usize, has_loopres: bool) -> Result<()> {
    if num_loops <= 1 || !has_loopres {
        return Ok(());
    }
    if matches!(arm_kind, "treespark" | "dflash2_tree" | "dflash" | "dmtp" | "ubtree" | "ub_dmtp") {
        bail!(
            "spec arm {arm_kind:?} uses single-pass R=1 tree verification kernels and cannot run at LoopRes-v2 R={num_loops} without violating TVD=0.0; use mtp, mtp_adaptive, loopmax, or dflash2 for R={num_loops}, or pass --default-loops 1 / --no-loop"
        );
    }
    Ok(())
}



