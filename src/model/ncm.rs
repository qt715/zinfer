//! Stage-2 NCM Latent Thinking sidecar (`predictor`, `projector`, `halt_head`, Option A).
//!
//! Matches `hua35b/scripts/hua35b_v12/ncm_latent_module.py` (`NcmLatentSidecar`):
//! - `predictor`: `c_hat = L2Norm(SwiGLU(h_t))` (`d_model -> d_mid -> d_concept`)
//! - `projector`: `e_lat = e_soft + tanh(alpha) * RMSNorm(SwiGLU(c_hat)) * rms(e_soft)`
//!   (`d_concept -> d_mid -> d_model`, exact bitwise no-op when `alpha == 0.0` or `row_scale == 0.0`)
//! - `halt_head`: `logit = fc2(SiLU(fc1([RMSNorm(h_t), c_hat])))`, `p_halt = sigmoid(logit)`

use super::arch::ArchConfig;
use super::weights::{DeviceLinear, DeviceVec};
use crate::cuda::ffi;
use crate::cuda::runtime::{Cublas, DeviceBuffer, Event, PinnedBuffer, Stream, kcheck};
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;

fn d_model_default() -> usize { 2048 }
fn d_concept_default() -> usize { 512 }
fn d_mid_default() -> usize { 1024 }
fn halt_hidden_default() -> usize { 256 }
fn rms_eps_default() -> f32 { 1e-6 }
fn min_span_default() -> usize { 4 }
fn max_span_default() -> usize { 24 }
fn spike_z_default() -> f32 { 0.75 }
fn entropy_floor_default() -> f32 { 0.80 }
fn entropy_window_default() -> usize { 16 }
fn soft_top_k_default() -> usize { 10 }
fn soft_min_p_default() -> f32 { 0.01 }
fn soft_top_p_default() -> f32 { 0.95 }
fn soft_temp_default() -> f32 { 1.0 }
fn cram_slots_default() -> usize { 16 }
fn cram_classes_default() -> usize { 8 }
fn cram_steps_default() -> usize { 6 }
fn cram_step_size_default() -> f32 { 0.25 }
fn cram_eps_de_default() -> f32 { 1e-4 }
fn cram_tau_s_default() -> f32 { 1e-3 }
fn ebm_hidden_default() -> usize { 256 }
fn diffuser_horizons_default() -> usize { 4 }
fn diffuser_steps_default() -> usize { 4 }
fn diffuser_attn_dim_default() -> usize { 256 }
fn schema_version_default() -> u32 { 1 }
fn ebm_prune_warmup_default() -> usize { 4 }
fn ebm_prune_delta_default() -> f32 { 1.25 }

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NcmConfig {
    /// Sidecar tensor schema version: `1` = legacy Stage-2/v12 (`predictor.net.*`, `halt_head.fc*`),
    /// `2` = P2 pure-latent JEPA tree (`jepa.enc_swiglu.w_*`, `projector.net.w_*`, `ebm.net.*`, `halt_head.net.*`).
    #[serde(default = "schema_version_default", alias = "version")]
    pub schema_version: u32,
    #[serde(default = "d_model_default")]
    pub d_model: usize,
    #[serde(default = "d_concept_default")]
    pub d_concept: usize,
    #[serde(default = "d_mid_default")]
    pub d_mid: usize,
    #[serde(default = "halt_hidden_default")]
    pub halt_hidden: usize,
    #[serde(default = "rms_eps_default", alias = "rms_norm_eps")]
    pub rms_eps: f32,
    #[serde(default = "min_span_default")]
    pub min_span: usize,
    #[serde(default = "max_span_default")]
    pub max_span: usize,
    #[serde(default = "spike_z_default")]
    pub spike_z: f32,
    #[serde(default = "entropy_floor_default")]
    pub entropy_floor: f32,
    #[serde(default = "entropy_window_default")]
    pub entropy_window: usize,
    #[serde(default = "soft_top_k_default")]
    pub soft_top_k: usize,
    #[serde(default = "soft_min_p_default")]
    pub soft_min_p: f32,
    #[serde(default = "soft_top_p_default")]
    pub soft_top_p: f32,
    #[serde(default = "soft_temp_default")]
    pub soft_temp: f32,
    #[serde(default)]
    pub inject_boundaries_only: bool,
    #[serde(default)]
    pub cram_enabled: bool,
    #[serde(default = "cram_slots_default")]
    pub cram_slots: usize,
    #[serde(default = "cram_classes_default")]
    pub cram_classes: usize,
    #[serde(default = "cram_steps_default")]
    pub cram_steps: usize,
    #[serde(default = "cram_step_size_default")]
    pub cram_step_size: f32,
    /// Explicit damped Potts CRAM free-energy solver toggle.
    /// `None` auto-enables damped Potts (`K=8`, Hoover early-stop, monotonic accept) when `cram.beta == 0.0`
    /// (decoupled read-only CRAM checkpoints) and preserves legacy undamped CRAM when `cram.beta != 0.0`.
    #[serde(default)]
    pub cram_damped: Option<bool>,
    /// Optional override for damped Potts damping rate `eta` (defaults to `cram_step_size`).
    #[serde(default)]
    pub cram_eta: Option<f32>,
    /// Enable Hoover monotonic early-stop (`de > -eps_de * M || max|ds| < tau_s`). Defaults to `damped_potts`.
    #[serde(default)]
    pub cram_hoover_early_stop: Option<bool>,
    /// Enable monotonic acceptance with 1 half-step backtrack. Defaults to `damped_potts`.
    #[serde(default)]
    pub cram_monotonic_accept: Option<bool>,
    #[serde(default = "cram_eps_de_default")]
    pub cram_eps_de: f32,
    #[serde(default = "cram_tau_s_default")]
    pub cram_tau_s: f32,
    #[serde(default)]
    pub ebm_enabled: bool,
    #[serde(default = "ebm_hidden_default")]
    pub ebm_hidden: usize,
    #[serde(default)]
    pub diffuser_enabled: bool,
    #[serde(default = "diffuser_horizons_default")]
    pub diffuser_horizons: usize,
    #[serde(default = "diffuser_steps_default")]
    pub diffuser_steps: usize,
    #[serde(default = "diffuser_attn_dim_default")]
    pub diffuser_attn_dim: usize,
    /// NCM-v2 latent tree breadth cap `K <= 4` (`0` = unspecified, falls back to diffuser/1).
    #[serde(default, alias = "breadth_k")]
    pub max_breadth_k: usize,
    /// Minimum latent steps before EBM branch pruning activates.
    #[serde(default = "ebm_prune_warmup_default")]
    pub ebm_prune_warmup: usize,
    /// EBM energy delta above running minimum that triggers sibling branch pruning.
    #[serde(default = "ebm_prune_delta_default")]
    pub ebm_prune_delta: f32,
}

impl Default for NcmConfig {
    fn default() -> Self {
        Self {
            schema_version: schema_version_default(),
            d_model: d_model_default(),
            d_concept: d_concept_default(),
            d_mid: d_mid_default(),
            halt_hidden: halt_hidden_default(),
            rms_eps: rms_eps_default(),
            min_span: min_span_default(),
            max_span: max_span_default(),
            spike_z: spike_z_default(),
            entropy_floor: entropy_floor_default(),
            entropy_window: entropy_window_default(),
            soft_top_k: soft_top_k_default(),
            soft_min_p: soft_min_p_default(),
            soft_top_p: soft_top_p_default(),
            soft_temp: soft_temp_default(),
            inject_boundaries_only: false,
            cram_enabled: false,
            cram_slots: cram_slots_default(),
            cram_classes: cram_classes_default(),
            cram_steps: cram_steps_default(),
            cram_step_size: cram_step_size_default(),
            cram_damped: None,
            cram_eta: None,
            cram_hoover_early_stop: None,
            cram_monotonic_accept: None,
            cram_eps_de: cram_eps_de_default(),
            cram_tau_s: cram_tau_s_default(),
            ebm_enabled: false,
            ebm_hidden: ebm_hidden_default(),
            diffuser_enabled: false,
            diffuser_horizons: diffuser_horizons_default(),
            diffuser_steps: diffuser_steps_default(),
            diffuser_attn_dim: diffuser_attn_dim_default(),
            max_breadth_k: 0,
            ebm_prune_warmup: ebm_prune_warmup_default(),
            ebm_prune_delta: ebm_prune_delta_default(),
        }
    }
}

impl NcmConfig {
    pub fn validate(&self, arch: &ArchConfig) -> Result<()> {
        ensure!(
            self.d_model == arch.hidden_size,
            "NCM sidecar d_model ({}) != model hidden_size ({})",
            self.d_model,
            arch.hidden_size
        );
        ensure!(self.d_model > 0 && self.d_concept > 0 && self.d_mid > 0 && self.halt_hidden > 0, "NCM dimensions must be > 0");
        ensure!(
            self.d_model.is_multiple_of(4) && self.d_concept.is_multiple_of(4) && self.d_mid.is_multiple_of(4),
            "NCM dimensions (d_model={}, d_concept={}, d_mid={}) must be multiples of 4",
            self.d_model,
            self.d_concept,
            self.d_mid
        );
        ensure!(self.rms_eps.is_finite() && self.rms_eps > 0.0, "NCM rms_eps must be finite positive");
        Ok(())
    }

    pub fn halt_in_dim(&self) -> usize {
        if self.schema_version >= 2 {
            2 * self.d_concept + 2
        } else {
            self.d_model + self.d_concept
        }
    }

    pub fn ebm_in_dim(&self) -> usize {
        if self.schema_version >= 2 {
            2 * self.d_concept + 1
        } else {
            self.d_model + self.d_concept + 4
        }
    }

    /// Resolve effective latent tree breadth `K` in `1..=NCM_MAX_DIFFUSER_K`.
    pub fn effective_breadth_k(&self, diffuser_k: Option<usize>) -> usize {
        if let Some(k) = diffuser_k {
            k.clamp(1, NCM_MAX_DIFFUSER_K)
        } else if self.max_breadth_k > 0 {
            self.max_breadth_k.clamp(1, NCM_MAX_DIFFUSER_K)
        } else {
            1
        }
    }
}

#[derive(Debug, Deserialize)]
struct WrappedNcmConfig {
    config: NcmConfig,
}

fn parse_ncm_config_json(raw: &str) -> Result<NcmConfig> {
    if let Ok(wrapped) = serde_json::from_str::<WrappedNcmConfig>(raw) {
        return Ok(wrapped.config);
    }
    serde_json::from_str::<NcmConfig>(raw).context("parsing NcmConfig JSON")
}

/// Default EMA decay beta for concept-stream convergence tracking:
/// `c_ema_t = (1 - beta) * c_ema_{t-1} + beta * c_hat_t`.
pub const NCM_EMA_BETA: f32 = 0.25;
pub const NCM_STEP_STRIDE: usize = 6;
pub const NCM_MAX_DIFFUSER_K: usize = 4;

/// Per-row raw output from `NcmSidecar::enqueue_predict_and_halt` / `predict_and_halt_stats`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NcmStepRaw {
    pub halt_logit: f32,
    pub drift_energy: f32,
    pub conv_var: f32,
    pub surprise_energy: f32,
    pub ebm_energy: f32,
    pub cram_energy: f32,
}

/// Optional runtime/CLI overrides for Concept-CRAM relaxation parameters.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct NcmCramOverrides {
    pub damped: Option<bool>,
    pub steps: Option<usize>,
    pub eta: Option<f32>,
    pub hoover_early_stop: Option<bool>,
    pub monotonic_accept: Option<bool>,
    pub eps_de: Option<f32>,
    pub tau_s: Option<f32>,
}

/// Host-side result from direct `NcmSidecar::eval_cram_host` evaluation.
#[derive(Debug, Clone)]
pub struct CramEvalResult {
    pub c_out: Vec<f32>,
    pub cram_e: Vec<f32>,
    pub cram_de: Vec<f32>,
    pub s_star: Vec<f32>,
    pub steps_used: Vec<i32>,
}
#[inline]
pub fn ncm_sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
pub struct SwiGluWeights {
    pub norm: Option<DeviceVec>,
    pub gate: DeviceLinear,
    pub up: DeviceLinear,
    pub down: DeviceLinear,
    pub d_in: usize,
    pub d_mid: usize,
    pub d_out: usize,
}

impl SwiGluWeights {
    pub fn bytes(&self) -> usize {
        self.norm.as_ref().map_or(0, |n| n.len * 4) + self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
}

pub struct ProjectorWeights {
    pub net: SwiGluWeights,
    pub alpha: f32,
    pub alpha_tanh: f32,
}

impl ProjectorWeights {
    pub fn bytes(&self) -> usize {
        self.net.bytes() + 4
    }
}

pub struct HaltHeadWeights {
    pub fc1: DeviceLinear,
    pub fc1_bias: DeviceVec,
    pub fc2_w: DeviceVec,
    pub fc2_bias: f32,
}

impl HaltHeadWeights {
    pub fn bytes(&self) -> usize {
        self.fc1.bytes() + self.fc1_bias.len * 4 + self.fc2_w.len * 4 + 4
    }
}

pub struct CramWeights {
    pub obs_w: DeviceVec,
    pub mem_w: DeviceVec,
    pub obs_b: DeviceVec,
    pub k_eff: DeviceVec,
    pub b_vec: DeviceVec,
    pub prototypes: DeviceVec,
    pub beta: f32,
    pub beta_tanh: f32,
    pub m_slots: usize,
    pub c_cls: usize,
    pub k_steps: usize,
    pub step_size: f32,
    pub damped_potts: bool,
    pub hoover_early_stop: bool,
    pub monotonic_accept: bool,
    pub eps_de: f32,
    pub tau_s: f32,
}
impl CramWeights {
    pub fn bytes(&self) -> usize {
        (self.obs_w.len + self.mem_w.len + self.obs_b.len + self.k_eff.len + self.b_vec.len + self.prototypes.len) * 4 + 4
    }
}

pub struct DiffuserWeights {
    pub cond_fc: DeviceLinear,
    pub cond_bias: DeviceVec,
    pub time_embs: Vec<DeviceVec>,
    pub pos_emb: DeviceVec,
    pub q_proj: DeviceLinear,
    pub k_proj: DeviceLinear,
    pub v_proj: DeviceLinear,
    pub o_proj: DeviceLinear,
    pub vel_ffn: SwiGluWeights,
    pub gamma: f32,
    pub gamma_tanh: f32,
    pub horizons: usize,
    pub steps: usize,
    pub attn_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
}

impl DiffuserWeights {
    pub fn bytes(&self) -> usize {
        self.cond_fc.bytes()
            + self.cond_bias.len * 4
            + self.time_embs.iter().map(|v| v.len * 4).sum::<usize>()
            + self.pos_emb.len * 4
            + self.q_proj.bytes()
            + self.k_proj.bytes()
            + self.v_proj.bytes()
            + self.o_proj.bytes()
            + self.vel_ffn.bytes()
            + 4
    }
}

pub struct NcmWeights {
    pub predictor: SwiGluWeights,
    pub projector: ProjectorWeights,
    pub halt_head: HaltHeadWeights,
    pub target_encoder: Option<SwiGluWeights>,
    pub cram: Option<CramWeights>,
    pub ebm_head: Option<HaltHeadWeights>,
    pub diffuser: Option<DiffuserWeights>,
    pub bytes: usize,
}

struct NcmU4Scratch {
    c_ema_prev: DeviceBuffer,
    c_raw_saved: DeviceBuffer,
    c_cand: DeviceBuffer,
    c_cram: DeviceBuffer,
    cram_e: DeviceBuffer,
    cram_de: DeviceBuffer,
    ebm_in: DeviceBuffer,
    ebm_hid: DeviceBuffer,
    ebm_cand: DeviceBuffer,
    diff_cond_in: DeviceBuffer,
    diff_cond: DeviceBuffer,
    diff_block: DeviceBuffer,
    diff_x: DeviceBuffer,
    diff_q: DeviceBuffer,
    diff_k: DeviceBuffer,
    diff_v: DeviceBuffer,
    diff_ctx: DeviceBuffer,
    diff_o: DeviceBuffer,
    diff_vel: DeviceBuffer,
    bytes: usize,
}

impl NcmU4Scratch {
    fn alloc(cfg: &NcmConfig, cap_rows: usize, k_max: usize, has_diff: bool, has_ebm: bool) -> Result<Self> {
        let r = cap_rows.max(1);
        let k = k_max.max(1);
        let c = cfg.d_concept;
        let h = cfg.diffuser_horizons.max(1);
        let d_a = cfg.diffuser_attn_dim.max(4);
        let ebm_in_dim = cfg.ebm_in_dim();
        let ebm_hid_dim = cfg.ebm_hidden.max(1);

        let c_ema_prev = DeviceBuffer::alloc(r * c * 4)?;
        let c_raw_saved = DeviceBuffer::alloc(r * c * 4)?;
        let c_cand = DeviceBuffer::alloc(r * k * c * 4)?;
        let c_cram = DeviceBuffer::alloc(r * k * c * 4)?;
        let cram_e = DeviceBuffer::alloc(r * k * 4)?;
        let cram_de = DeviceBuffer::alloc(r * k * 4)?;
        let ebm_in = DeviceBuffer::alloc(if has_ebm { r * k * ebm_in_dim * 4 } else { 4 })?;
        let ebm_hid = DeviceBuffer::alloc(if has_ebm { r * k * ebm_hid_dim * 4 } else { 4 })?;
        let ebm_cand = DeviceBuffer::alloc(if has_ebm { r * k * 4 } else { 4 })?;
        let n_blk = if has_diff { r * k * h } else { 1 };
        let diff_cond_in = DeviceBuffer::alloc(if has_diff { r * 2 * c * 4 } else { 4 })?;
        let diff_cond = DeviceBuffer::alloc(if has_diff { r * c * 4 } else { 4 })?;
        let diff_block = DeviceBuffer::alloc(if has_diff { n_blk * c * 4 } else { 4 })?;
        let diff_x = DeviceBuffer::alloc(if has_diff { n_blk * c * 4 } else { 4 })?;
        let diff_q = DeviceBuffer::alloc(if has_diff { n_blk * d_a * 4 } else { 4 })?;
        let diff_k = DeviceBuffer::alloc(if has_diff { n_blk * d_a * 4 } else { 4 })?;
        let diff_v = DeviceBuffer::alloc(if has_diff { n_blk * d_a * 4 } else { 4 })?;
        let diff_ctx = DeviceBuffer::alloc(if has_diff { n_blk * d_a * 4 } else { 4 })?;
        let diff_o = DeviceBuffer::alloc(if has_diff { n_blk * c * 4 } else { 4 })?;
        let diff_vel = DeviceBuffer::alloc(if has_diff { n_blk * c * 4 } else { 4 })?;

        let bytes = c_ema_prev.bytes()
            + c_raw_saved.bytes()
            + c_cand.bytes()
            + c_cram.bytes()
            + cram_e.bytes()
            + cram_de.bytes()
            + ebm_in.bytes()
            + ebm_hid.bytes()
            + ebm_cand.bytes()
            + diff_cond_in.bytes()
            + diff_cond.bytes()
            + diff_block.bytes()
            + diff_x.bytes()
            + diff_q.bytes()
            + diff_k.bytes()
            + diff_v.bytes()
            + diff_ctx.bytes()
            + diff_o.bytes()
            + diff_vel.bytes();
        Ok(Self {
            c_ema_prev, c_raw_saved, c_cand, c_cram, cram_e, cram_de,
            ebm_in, ebm_hid, ebm_cand,
            diff_cond_in, diff_cond, diff_block, diff_x,
            diff_q, diff_k, diff_v, diff_ctx, diff_o, diff_vel,
            bytes,
        })
    }
}

pub struct NcmScratch {
    h_tmp: DeviceBuffer,
    xn: DeviceBuffer,
    gate: DeviceBuffer,
    up: DeviceBuffer,
    delta: DeviceBuffer,
    c_tmp: DeviceBuffer,
    c_real: Option<DeviceBuffer>,
    halt_in: DeviceBuffer,
    halt_hid: DeviceBuffer,
    x_bf16: DeviceBuffer,
    u4: Option<NcmU4Scratch>,
    pub bytes: usize,
}

impl NcmScratch {
    fn alloc(cfg: &NcmConfig, cap_rows: usize, has_target: bool, has_u4: bool, has_diff: bool, has_ebm: bool, k_max: usize) -> Result<Self> {
        let r = cap_rows.max(1);
        let d = cfg.d_model;
        let c = cfg.d_concept;
        let m = cfg.d_mid;
        let h_in = cfg.halt_in_dim();
        let h_hid = cfg.halt_hidden;
        let ebm_in_dim = cfg.ebm_in_dim();
        let n_diff_blk = if has_diff { r * k_max.max(1) * cfg.diffuser_horizons.max(1) } else { 0 };
        let bf_elems = (r * h_in.max(d).max(m).max(c))
            .max(if has_ebm { r * k_max.max(1) * ebm_in_dim } else { 0 })
            .max(if has_diff { n_diff_blk * c.max(cfg.diffuser_attn_dim) } else { 0 })
            .max(if has_diff { r * 2 * c } else { 0 });

        let h_tmp = DeviceBuffer::alloc(r * d * 4)?;
        let xn = DeviceBuffer::alloc((r * d.max(c)).max(n_diff_blk * c) * 4)?;
        let gate = DeviceBuffer::alloc((r * m).max(n_diff_blk * c) * 4)?;
        let up = DeviceBuffer::alloc((r * m).max(n_diff_blk * c) * 4)?;
        let delta = DeviceBuffer::alloc(r * d * 4)?;
        let c_tmp = DeviceBuffer::alloc(r * c * 4)?;
        let c_real = if has_target { Some(DeviceBuffer::alloc(r * c * 4)?) } else { None };
        let halt_in = DeviceBuffer::alloc(r * h_in * 4)?;
        let halt_hid = DeviceBuffer::alloc(r * h_hid * 4)?;
        let x_bf16 = DeviceBuffer::alloc(bf_elems * 2)?;
        let u4 = if has_u4 { Some(NcmU4Scratch::alloc(cfg, cap_rows, k_max, has_diff, has_ebm)?) } else { None };

        let bytes = h_tmp.bytes()
            + xn.bytes()
            + gate.bytes()
            + up.bytes()
            + delta.bytes()
            + c_tmp.bytes()
            + c_real.as_ref().map_or(0, DeviceBuffer::bytes)
            + halt_in.bytes()
            + halt_hid.bytes()
            + x_bf16.bytes()
            + u4.as_ref().map_or(0, |u| u.bytes);
        Ok(Self { h_tmp, xn, gate, up, delta, c_tmp, c_real, halt_in, halt_hid, x_bf16, u4, bytes })
    }
}

fn read_f32_vec(st: &SafeTensors<'_>, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let t = st.tensor(name).with_context(|| format!("missing NCM tensor {name}"))?;
    let elem_count: usize = t.shape().iter().product();
    ensure!(
        elem_count == expected_len,
        "NCM tensor {name} has shape {:?} ({elem_count} elems), expected {expected_len}",
        t.shape()
    );
    match t.dtype() {
        Dtype::F32 => Ok(t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()),
        Dtype::BF16 => Ok(t.data().chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect()),
        Dtype::F16 => Ok(t.data().chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect()),
        other => bail!("NCM tensor {name}: unsupported dtype {other:?} (expected F32/BF16/F16)"),
    }
}

fn load_linear(st: &SafeTensors<'_>, name: &str, n: usize, k: usize, force_bf16: bool) -> Result<DeviceLinear> {
    let t = st.tensor(name).with_context(|| format!("missing NCM tensor {name}"))?;
    ensure!(
        t.shape() == [n, k],
        "NCM tensor {name} has shape {:?}, expected [{n}, {k}]",
        t.shape()
    );
    match t.dtype() {
        Dtype::BF16 => DeviceLinear::from_bf16_bytes(t.data(), n, k),
        Dtype::F32 => {
            if force_bf16 {
                let mut buf = Vec::with_capacity(n * k * 2);
                for chunk in t.data().chunks_exact(4) {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
                DeviceLinear::from_bf16_bytes(&buf, n, k)
            } else {
                let vals: Vec<f32> = t
                    .data()
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                DeviceLinear::from_f32(&vals, n, k)
            }
        }
        Dtype::F16 => {
            let mut buf = Vec::with_capacity(n * k * 2);
            for chunk in t.data().chunks_exact(2) {
                let v = f16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                buf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            DeviceLinear::from_bf16_bytes(&buf, n, k)
        }
        other => bail!("NCM linear {name}: unsupported dtype {other:?} (expected BF16/F32/F16)"),
    }
}

fn load_swiglu(st: &SafeTensors<'_>, prefix: &str, d_in: usize, d_mid: usize, d_out: usize, force_bf16: bool) -> Result<SwiGluWeights> {
    let norm = Some(DeviceVec::from_slice(&read_f32_vec(st, &format!("{prefix}.norm_weight"), d_in)?)?);
    let gate = load_linear(st, &format!("{prefix}.gate_proj.weight"), d_mid, d_in, force_bf16)?;
    let up = load_linear(st, &format!("{prefix}.up_proj.weight"), d_mid, d_in, force_bf16)?;
    let down = load_linear(st, &format!("{prefix}.down_proj.weight"), d_out, d_mid, force_bf16)?;
    Ok(SwiGluWeights { norm, gate, up, down, d_in, d_mid, d_out })
}

/// P2 v2 SwiGLUBlock (`w_gate.weight`, `w_up.weight`, `w_down.weight`, no pre-RMSNorm).
fn load_swiglu_v2(st: &SafeTensors<'_>, prefix: &str, d_in: usize, d_mid: usize, d_out: usize, force_bf16: bool) -> Result<SwiGluWeights> {
    let gate = load_linear(st, &format!("{prefix}.w_gate.weight"), d_mid, d_in, force_bf16)?;
    let up = load_linear(st, &format!("{prefix}.w_up.weight"), d_mid, d_in, force_bf16)?;
    let down = load_linear(st, &format!("{prefix}.w_down.weight"), d_out, d_mid, force_bf16)?;
    Ok(SwiGluWeights { norm: None, gate, up, down, d_in, d_mid, d_out })
}

fn staged<T: Copy>(n: usize) -> Result<(PinnedBuffer<T>, DeviceBuffer)> {
    let cap = n.max(1);
    Ok((PinnedBuffer::new(cap)?, DeviceBuffer::alloc(cap * std::mem::size_of::<T>())?))
}

/// GPU-resident Stage-2 / P2-v2 NCM latent thinking sidecar (`predictor` + `projector` + `ebm` + `halt_head`).
pub struct NcmSidecar {
    pub path: PathBuf,
    pub cfg: NcmConfig,
    pub weights: NcmWeights,
    scratch: NcmScratch,
    pub slot_c_hat: DeviceBuffer,
    pub slot_c_ema: DeviceBuffer,
    pub slot_step_count: DeviceBuffer,
    slot_c_hat_ckpt: DeviceBuffer,
    slot_c_ema_ckpt: DeviceBuffer,
    slot_step_count_ckpt: DeviceBuffer,
    row_scale: (PinnedBuffer<f32>, DeviceBuffer),
    row_scale_done: Event,
    row_scale_pending: bool,
    pred_src_rows: (PinnedBuffer<i32>, DeviceBuffer),
    pred_dst_slots: (PinnedBuffer<i32>, DeviceBuffer),
    spec_seq_offsets: (PinnedBuffer<i32>, DeviceBuffer),
    spec_seq_slots: (PinnedBuffer<i32>, DeviceBuffer),
    spec_seq_commits: (PinnedBuffer<i32>, DeviceBuffer),
    spec_n_seqs: usize,
    pred_upload_done: Event,
    pred_pending: bool,
    /// Interleaved `[cap_rows, NCM_STEP_STRIDE]` buffer holding
    /// `[halt_logit, drift_energy, conv_var, surprise_energy, ebm_energy, cram_energy]`.
    step_results: (PinnedBuffer<f32>, DeviceBuffer),
    diffuser_k: usize,
    max_seqs: usize,
    cap_rows: usize,
    state_bytes: usize,
}
impl NcmSidecar {
    /// Host-only metadata open & geometry validation (no CUDA context needed).
    ///
    /// Accepts either:
    /// - a single `.safetensors` file (including symlinks such as `zlc1_ncm_v2_tree.safetensors`), or
    /// - a directory containing `ncm_v2_tree_sidecar.safetensors`, `zlc1_ncm_v2_tree.safetensors`,
    ///   `ncm_latent_sidecar.safetensors`, or `ncm.safetensors`.
    ///
    /// Config resolution order:
    /// 1. `__metadata__["ncm_config"]` inside the safetensors header,
    /// 2. `<tensor_path_stem>.json` or sibling `ncm_config.json`,
    /// 3. canonicalized target `<stem>.json` or sibling `ncm_config.json` (handles symlinks),
    /// 4. direct shape inference for P2 v2 checkpoints (`jepa.enc_swiglu.w_gate.weight`).
    pub fn open_config(path: &Path, arch: &ArchConfig) -> Result<(PathBuf, NcmConfig)> {
        let tensor_path = if path.is_dir() {
            let candidates = [
                "ncm_v2_tree_sidecar.safetensors",
                "zlc1_ncm_v2_tree.safetensors",
                "ncm_latent_sidecar.safetensors",
                "ncm.safetensors",
            ];
            let tp = candidates
                .iter()
                .map(|name| path.join(name))
                .find(|p| p.is_file())
                .unwrap_or_else(|| path.join("ncm_latent_sidecar.safetensors"));
            ensure!(tp.is_file(), "missing NCM safetensors in directory {}", path.display());
            tp
        } else {
            ensure!(
                path.is_file() && path.extension().is_some_and(|e| e == "safetensors"),
                "expected an NCM .safetensors file or directory, got {}",
                path.display()
            );
            path.to_owned()
        };

        let raw = fs::read(&tensor_path).with_context(|| format!("reading {}", tensor_path.display()))?;
        let (_, meta) = SafeTensors::read_metadata(&raw).with_context(|| format!("reading metadata from {}", tensor_path.display()))?;
        let tensors = meta.tensors();
        let is_p2_v2 = tensors.contains_key("jepa.enc_swiglu.w_gate.weight");

        let mut json_candidates = vec![
            tensor_path.with_extension("json"),
            tensor_path.with_file_name("ncm_config.json"),
        ];
        if let Ok(canon) = fs::canonicalize(&tensor_path) {
            for p in [canon.with_extension("json"), canon.with_file_name("ncm_config.json")] {
                if !json_candidates.contains(&p) {
                    json_candidates.push(p);
                }
            }
        }

        let mut cfg = if let Some(cfg_str) = meta.metadata().as_ref().and_then(|m| m.get("ncm_config")) {
            parse_ncm_config_json(cfg_str).with_context(|| format!("parsing __metadata__[\"ncm_config\"] in {}", tensor_path.display()))?
        } else if let Some(json_p) = json_candidates.iter().find(|p| p.is_file()) {
            let s = fs::read_to_string(json_p).with_context(|| format!("reading {}", json_p.display()))?;
            parse_ncm_config_json(&s).with_context(|| format!("parsing {}", json_p.display()))?
        } else if is_p2_v2 {
            // Shape-inferred P2 v2 config when no companion JSON is present.
            let enc_gate = &tensors["jepa.enc_swiglu.w_gate.weight"];
            let enc_down = tensors
                .get("jepa.enc_swiglu.w_down.weight")
                .context("P2 v2 NCM missing jepa.enc_swiglu.w_down.weight")?;
            ensure!(enc_gate.shape.len() == 2 && enc_down.shape.len() == 2, "P2 v2 encoder weights must be 2D");
            NcmConfig {
                schema_version: 2,
                d_model: enc_gate.shape[1],
                d_mid: enc_gate.shape[0],
                d_concept: enc_down.shape[0],
                ..NcmConfig::default()
            }
        } else {
            bail!(
                "NCM sidecar {} has neither __metadata__[\"ncm_config\"] nor sibling JSON config",
                tensor_path.display()
            );
        };

        if is_p2_v2 {
            cfg.schema_version = 2;
            if let Some(h0) = tensors.get("halt_head.net.0.weight")
                && h0.shape.len() == 2
            {
                cfg.halt_hidden = h0.shape[0];
            }
            if let Some(e0) = tensors.get("ebm.net.0.weight")
                && e0.shape.len() == 2
            {
                cfg.ebm_enabled = true;
                cfg.ebm_hidden = e0.shape[0];
            }
        }
        cfg.validate(arch)?;
        Ok((tensor_path, cfg))
    }

    /// Host-only full tensor-schema validation (0% GPU) returning `(NcmConfig, estimated_weight_bytes)`.
    /// Confirms every inference tensor matches expected shape/dtype and that P2 v2 training-only
    /// heads (`jepa.step_decoder.*`, `jepa.world_predictor.*`) are excluded from GPU weight allocation.
    pub fn validate_safetensors_schema(path: &Path, arch: &ArchConfig, force_bf16: bool) -> Result<(NcmConfig, usize)> {
        let (tensor_path, cfg) = Self::open_config(path, arch)?;
        let raw = fs::read(&tensor_path).with_context(|| format!("reading {}", tensor_path.display()))?;
        let st = SafeTensors::deserialize(&raw).with_context(|| format!("deserializing {}", tensor_path.display()))?;
        let lin_bytes = |name: &str, n: usize, k: usize| -> Result<usize> {
            let t = st.tensor(name).with_context(|| format!("missing NCM tensor {name}"))?;
            ensure!(t.shape() == [n, k], "NCM tensor {name} has shape {:?}, expected [{n}, {k}]", t.shape());
            let bpe = match t.dtype() {
                Dtype::BF16 | Dtype::F16 => 2usize,
                Dtype::F32 => if force_bf16 { 2 } else { 4 },
                other => bail!("NCM linear {name}: unsupported dtype {other:?}"),
            };
            Ok(n * k * bpe)
        };
        let vec_bytes = |name: &str, expected_len: usize| -> Result<usize> {
            let vals = read_f32_vec(&st, name, expected_len)?;
            ensure!(vals.iter().all(|v| v.is_finite()), "NCM tensor {name} contains non-finite values");
            Ok(expected_len * 4)
        };
        let mut bytes = 0usize;
        if cfg.schema_version >= 2 {
            // P2 v2 predictor (no pre-norm)
            bytes += lin_bytes("jepa.enc_swiglu.w_gate.weight", cfg.d_mid, cfg.d_model)?;
            bytes += lin_bytes("jepa.enc_swiglu.w_up.weight", cfg.d_mid, cfg.d_model)?;
            bytes += lin_bytes("jepa.enc_swiglu.w_down.weight", cfg.d_concept, cfg.d_mid)?;
            // P2 v2 projector (no pre-norm) + alpha
            bytes += lin_bytes("projector.net.w_gate.weight", cfg.d_mid, cfg.d_concept)?;
            bytes += lin_bytes("projector.net.w_up.weight", cfg.d_mid, cfg.d_concept)?;
            bytes += lin_bytes("projector.net.w_down.weight", cfg.d_model, cfg.d_mid)?;
            if st.tensor("transition.alpha_lat").is_ok() {
                bytes += vec_bytes("transition.alpha_lat", 1)?;
            } else if st.tensor("projector.alpha").is_ok() {
                bytes += vec_bytes("projector.alpha", 1)?;
            } else {
                bytes += 4;
            }
            // P2 v2 halt_head (`[z, c_hat, u, energy]` -> dim 2*C + 2)
            bytes += lin_bytes("halt_head.net.0.weight", cfg.halt_hidden, cfg.halt_in_dim())?;
            bytes += vec_bytes("halt_head.net.0.bias", cfg.halt_hidden)?;
            bytes += vec_bytes("halt_head.net.2.weight", cfg.halt_hidden)?;
            bytes += vec_bytes("halt_head.net.2.bias", 1)?;
            // Optional P2 v2 EBM (`[z, c_hat, u]` -> dim 2*C + 1)
            if st.tensor("ebm.net.0.weight").is_ok() {
                bytes += lin_bytes("ebm.net.0.weight", cfg.ebm_hidden, cfg.ebm_in_dim())?;
                bytes += vec_bytes("ebm.net.0.bias", cfg.ebm_hidden)?;
                bytes += vec_bytes("ebm.net.2.weight", cfg.ebm_hidden)?;
                bytes += vec_bytes("ebm.net.2.bias", 1)?;
            }
        } else {
            // Legacy v1/v12 schema
            for (pfx, di, dm, do_) in [
                ("predictor.net", cfg.d_model, cfg.d_mid, cfg.d_concept),
                ("projector.net", cfg.d_concept, cfg.d_mid, cfg.d_model),
            ] {
                bytes += vec_bytes(&format!("{pfx}.norm_weight"), di)?;
                bytes += lin_bytes(&format!("{pfx}.gate_proj.weight"), dm, di)?;
                bytes += lin_bytes(&format!("{pfx}.up_proj.weight"), dm, di)?;
                bytes += lin_bytes(&format!("{pfx}.down_proj.weight"), do_, dm)?;
            }
            bytes += vec_bytes("projector.alpha", 1)?;
            bytes += lin_bytes("halt_head.fc1.weight", cfg.halt_hidden, cfg.halt_in_dim())?;
            bytes += vec_bytes("halt_head.fc1.bias", cfg.halt_hidden)?;
            bytes += vec_bytes("halt_head.fc2.weight", cfg.halt_hidden)?;
            bytes += vec_bytes("halt_head.fc2.bias", 1)?;
        }
        Ok((cfg, bytes))
    }

    /// Load Option A weights (`predictor`, `projector`, `halt_head`) onto GPU, preserving on-disk BF16 or F32
    /// precision for 2D linears while keeping norms, biases, `alpha`, and `fc2.weight` in FP32.
    pub fn load(
        path: &Path,
        arch: &ArchConfig,
        max_seqs: usize,
        max_logit_rows: usize,
        stream: &Stream,
    ) -> Result<Self> {
        Self::load_with_precision(path, arch, max_seqs, max_logit_rows, stream, false)
    }

    /// Load Option A weights with optional F32->BF16 linear conversion on load.
    pub fn load_with_precision(
        path: &Path,
        arch: &ArchConfig,
        max_seqs: usize,
        max_logit_rows: usize,
        stream: &Stream,
        force_bf16: bool,
    ) -> Result<Self> {
        Self::load_with_overrides(path, arch, max_seqs, max_logit_rows, stream, force_bf16, NcmCramOverrides::default())
    }

    /// Load Option A/U4/P2-v2 weights with optional F32->BF16 conversion and CRAM solver overrides.
    pub fn load_with_overrides(
        path: &Path,
        arch: &ArchConfig,
        max_seqs: usize,
        max_logit_rows: usize,
        stream: &Stream,
        force_bf16: bool,
        cram_ov: NcmCramOverrides,
    ) -> Result<Self> {
        let (tensor_path, cfg) = Self::open_config(path, arch)?;
        let raw = fs::read(&tensor_path).with_context(|| format!("reading {}", tensor_path.display()))?;
        let st = SafeTensors::deserialize(&raw).with_context(|| format!("deserializing {}", tensor_path.display()))?;

        let (predictor, projector, halt_head, target_encoder, ebm_head) = if cfg.schema_version >= 2 {
            // P2 v2 pure-latent JEPA tree schema: skip training-only `jepa.step_decoder.*` (~254M params)
            // and `jepa.world_predictor.*` so GPU sidecar footprint stays ~18-36 MiB.
            let predictor = load_swiglu_v2(&st, "jepa.enc_swiglu", cfg.d_model, cfg.d_mid, cfg.d_concept, force_bf16)?;
            let proj_net = load_swiglu_v2(&st, "projector.net", cfg.d_concept, cfg.d_mid, cfg.d_model, force_bf16)?;
            let alpha = if st.tensor("transition.alpha_lat").is_ok() {
                read_f32_vec(&st, "transition.alpha_lat", 1)?[0]
            } else if st.tensor("projector.alpha").is_ok() {
                read_f32_vec(&st, "projector.alpha", 1)?[0]
            } else {
                0.0
            };
            ensure!(alpha.is_finite(), "NCM P2 v2 projector alpha must be finite");
            let alpha_tanh = if alpha == 0.0 { 0.0 } else { alpha.tanh() };
            let projector = ProjectorWeights { net: proj_net, alpha, alpha_tanh };

            let h_in = cfg.halt_in_dim();
            let fc1 = load_linear(&st, "halt_head.net.0.weight", cfg.halt_hidden, h_in, force_bf16)?;
            let fc1_bias = DeviceVec::from_slice(&read_f32_vec(&st, "halt_head.net.0.bias", cfg.halt_hidden)?)?;
            let fc2_w = DeviceVec::from_slice(&read_f32_vec(&st, "halt_head.net.2.weight", cfg.halt_hidden)?)?;
            let fc2_bias = read_f32_vec(&st, "halt_head.net.2.bias", 1)?[0];
            ensure!(fc2_bias.is_finite(), "NCM P2 v2 halt_head.net.2.bias must be finite");
            let halt_head = HaltHeadWeights { fc1, fc1_bias, fc2_w, fc2_bias };

            let ebm_head = if st.tensor("ebm.net.0.weight").is_ok() {
                let e_in = cfg.ebm_in_dim();
                let e_hid = cfg.ebm_hidden;
                let e_fc1 = load_linear(&st, "ebm.net.0.weight", e_hid, e_in, force_bf16)?;
                let e_fc1_bias = DeviceVec::from_slice(&read_f32_vec(&st, "ebm.net.0.bias", e_hid)?)?;
                let e_fc2_w = DeviceVec::from_slice(&read_f32_vec(&st, "ebm.net.2.weight", e_hid)?)?;
                let e_fc2_bias = read_f32_vec(&st, "ebm.net.2.bias", 1)?[0];
                ensure!(e_fc2_bias.is_finite(), "NCM P2 v2 ebm.net.2.bias must be finite");
                Some(HaltHeadWeights { fc1: e_fc1, fc1_bias: e_fc1_bias, fc2_w: e_fc2_w, fc2_bias: e_fc2_bias })
            } else {
                None
            };
            (predictor, projector, halt_head, None, ebm_head)
        } else {
            let predictor = load_swiglu(&st, "predictor.net", cfg.d_model, cfg.d_mid, cfg.d_concept, force_bf16)?;
            let proj_net = load_swiglu(&st, "projector.net", cfg.d_concept, cfg.d_mid, cfg.d_model, force_bf16)?;
            let alpha_vec = read_f32_vec(&st, "projector.alpha", 1)?;
            let alpha = alpha_vec[0];
            ensure!(alpha.is_finite(), "NCM projector.alpha must be finite");
            let alpha_tanh = if alpha == 0.0 { 0.0 } else { alpha.tanh() };
            let projector = ProjectorWeights { net: proj_net, alpha, alpha_tanh };

            let h_in = cfg.halt_in_dim();
            let fc1 = load_linear(&st, "halt_head.fc1.weight", cfg.halt_hidden, h_in, force_bf16)?;
            let fc1_bias = DeviceVec::from_slice(&read_f32_vec(&st, "halt_head.fc1.bias", cfg.halt_hidden)?)?;
            let fc2_w = DeviceVec::from_slice(&read_f32_vec(&st, "halt_head.fc2.weight", cfg.halt_hidden)?)?;
            let fc2_bias = read_f32_vec(&st, "halt_head.fc2.bias", 1)?[0];
            ensure!(fc2_bias.is_finite(), "NCM halt_head.fc2.bias must be finite");
            let halt_head = HaltHeadWeights { fc1, fc1_bias, fc2_w, fc2_bias };
            let target_encoder = if st.tensor("target_encoder.proj.norm_weight").is_ok() {
                Some(load_swiglu(&st, "target_encoder.proj", cfg.d_model, cfg.d_mid, cfg.d_concept, force_bf16)?)
            } else {
                None
            };
            let ebm_head = if st.tensor("ebm_head.fc1.weight").is_ok() {
                let e_in = cfg.ebm_in_dim();
                let e_hid = cfg.ebm_hidden;
                let fc1 = load_linear(&st, "ebm_head.fc1.weight", e_hid, e_in, force_bf16)?;
                let fc1_bias = DeviceVec::from_slice(&read_f32_vec(&st, "ebm_head.fc1.bias", e_hid)?)?;
                let fc2_w = DeviceVec::from_slice(&read_f32_vec(&st, "ebm_head.fc2.weight", e_hid)?)?;
                let fc2_bias = read_f32_vec(&st, "ebm_head.fc2.bias", 1)?[0];
                ensure!(fc2_bias.is_finite(), "NCM ebm_head.fc2.bias must be finite");
                Some(HaltHeadWeights { fc1, fc1_bias, fc2_w, fc2_bias })
            } else {
                None
            };
            (predictor, projector, halt_head, target_encoder, ebm_head)
        };
        let cram = if st.tensor("cram.K_eff").is_ok() {
            let m_slots = cfg.cram_slots.max(1);
            let c_cls = cfg.cram_classes.max(1);
            let n_cram = m_slots * c_cls;
            ensure!(n_cram <= 256, "Concept-CRAM M*C={n_cram} > 256 CUDA limit");
            ensure!(cfg.d_concept <= 1024, "Concept-CRAM d_concept={} > 1024 CUDA limit", cfg.d_concept);
            let obs_w = DeviceVec::from_slice(&read_f32_vec(&st, "cram.obs_w", n_cram * cfg.d_concept)?)?;
            let mem_w = DeviceVec::from_slice(&read_f32_vec(&st, "cram.mem_w", n_cram * cfg.d_concept)?)?;
            let obs_b = DeviceVec::from_slice(&read_f32_vec(&st, "cram.obs_b", n_cram)?)?;
            let k_eff = DeviceVec::from_slice(&read_f32_vec(&st, "cram.K_eff", n_cram * n_cram)?)?;
            let b_vec = DeviceVec::from_slice(&read_f32_vec(&st, "cram.B", n_cram)?)?;
            let prototypes = DeviceVec::from_slice(&read_f32_vec(&st, "cram.prototypes", n_cram * cfg.d_concept)?)?;
            let beta = read_f32_vec(&st, "cram.beta", 1)?[0];
            ensure!(beta.is_finite(), "NCM cram.beta must be finite");
            let beta_tanh = if beta == 0.0 { 0.0 } else { beta.tanh() };
            let damped_potts = cram_ov.damped.or(cfg.cram_damped).unwrap_or(beta == 0.0);
            let auto_decoupled_k8 = cram_ov.steps.is_none()
                && cfg.cram_damped.is_none()
                && damped_potts
                && beta == 0.0
                && cfg.cram_steps == cram_steps_default();
            let k_steps = if let Some(s) = cram_ov.steps {
                s
            } else if auto_decoupled_k8 {
                8
            } else if damped_potts {
                cfg.cram_steps
            } else {
                cfg.cram_steps.max(1)
            };
            let step_size = cram_ov.eta.or(cfg.cram_eta).unwrap_or(cfg.cram_step_size);
            ensure!(step_size.is_finite() && step_size > 0.0, "NCM cram step_size/eta must be finite positive");
            let hoover_early_stop = cram_ov.hoover_early_stop.or(cfg.cram_hoover_early_stop).unwrap_or(damped_potts);
            let monotonic_accept = cram_ov.monotonic_accept.or(cfg.cram_monotonic_accept).unwrap_or(damped_potts);
            let eps_de = cram_ov.eps_de.unwrap_or(cfg.cram_eps_de);
            let tau_s = cram_ov.tau_s.unwrap_or(cfg.cram_tau_s);
            Some(CramWeights {
                obs_w, mem_w, obs_b, k_eff, b_vec, prototypes,
                beta, beta_tanh, m_slots, c_cls,
                k_steps,
                step_size,
                damped_potts,
                hoover_early_stop,
                monotonic_accept,
                eps_de,
                tau_s,
            })
        } else {
            None
        };
        let diffuser = if st.tensor("diffuser.cond_fc.weight").is_ok() {
            let dc = cfg.d_concept;
            let h = cfg.diffuser_horizons.max(1);
            let steps = cfg.diffuser_steps.max(1);
            let d_a = cfg.diffuser_attn_dim;
            let num_heads = 4usize;
            ensure!(h <= 8 && dc <= 1024 && d_a.is_multiple_of(num_heads), "Invalid LatentConceptDiffuser dims");
            let head_dim = d_a / num_heads;
            let cond_fc = load_linear(&st, "diffuser.cond_fc.weight", dc, 2 * dc, force_bf16)?;
            let cond_bias = DeviceVec::from_slice(&read_f32_vec(&st, "diffuser.cond_fc.bias", dc)?)?;
            // Precompute SiLU(time_fc(sin/cos(t_i))) for every Rectified-Flow Euler step on host once!
            let time_w = read_f32_vec(&st, "diffuser.time_fc.weight", dc * 64)?;
            let time_b = read_f32_vec(&st, "diffuser.time_fc.bias", dc)?;
            let mut freqs = [0.0f32; 32];
            let log_1000 = 1000.0f32.ln();
            for i in 0..32 {
                freqs[i] = ((i as f32 / 31.0) * log_1000).exp() * (2.0 * std::f32::consts::PI);
            }
            let dt = 1.0f32 / (steps as f32);
            let mut time_embs = Vec::with_capacity(steps);
            for step_i in 0..steps {
                let t_val = (step_i as f32) * dt;
                let mut sin_cos = [0.0f32; 64];
                for i in 0..32 {
                    let ang = t_val * freqs[i];
                    sin_cos[i] = ang.cos();
                    sin_cos[32 + i] = ang.sin();
                }
                let mut emb = vec![0.0f32; dc];
                for r in 0..dc {
                    let mut acc = time_b[r];
                    let row_off = r * 64;
                    for c_i in 0..64 {
                        acc += time_w[row_off + c_i] * sin_cos[c_i];
                    }
                    emb[r] = acc / (1.0 + (-acc).exp());
                }
                time_embs.push(DeviceVec::from_slice(&emb)?);
            }
            let pos_emb = DeviceVec::from_slice(&read_f32_vec(&st, "diffuser.pos_emb", h * dc)?)?;
            let q_proj = load_linear(&st, "diffuser.q_proj.weight", d_a, dc, force_bf16)?;
            let k_proj = load_linear(&st, "diffuser.k_proj.weight", d_a, dc, force_bf16)?;
            let v_proj = load_linear(&st, "diffuser.v_proj.weight", d_a, dc, force_bf16)?;
            let o_proj = load_linear(&st, "diffuser.o_proj.weight", dc, d_a, force_bf16)?;
            let vel_ffn = load_swiglu(&st, "diffuser.vel_ffn", dc, dc, dc, force_bf16)?;
            let gamma = read_f32_vec(&st, "diffuser.gamma", 1)?[0];
            ensure!(gamma.is_finite(), "NCM diffuser.gamma must be finite");
            let gamma_tanh = if gamma == 0.0 { 0.0 } else { gamma.tanh() };
            Some(DiffuserWeights {
                cond_fc, cond_bias, time_embs, pos_emb,
                q_proj, k_proj, v_proj, o_proj, vel_ffn,
                gamma, gamma_tanh, horizons: h, steps, attn_dim: d_a, num_heads, head_dim,
            })
        } else {
            None
        };

        let env_k = std::env::var("ZINFER_NCM_DIFFUSER_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, NCM_MAX_DIFFUSER_K);
        let diffuser_k = if diffuser.is_some() { env_k } else { 1 };
        let has_u4 = cram.is_some() || ebm_head.is_some() || diffuser.is_some() || cfg.schema_version >= 2;
        let has_diff = diffuser.is_some();
        let has_ebm = ebm_head.is_some();
        let k_alloc = if has_diff { NCM_MAX_DIFFUSER_K } else { 1 };

        let w_bytes = predictor.bytes()
            + projector.bytes()
            + halt_head.bytes()
            + target_encoder.as_ref().map_or(0, SwiGluWeights::bytes)
            + cram.as_ref().map_or(0, CramWeights::bytes)
            + ebm_head.as_ref().map_or(0, HaltHeadWeights::bytes)
            + diffuser.as_ref().map_or(0, DiffuserWeights::bytes);
        let has_target = target_encoder.is_some();
        let weights = NcmWeights { predictor, projector, halt_head, target_encoder, cram, ebm_head, diffuser, bytes: w_bytes };

        let cap_rows = max_seqs.max(max_logit_rows).max(1);
        let slots = max_seqs.max(1);
        let scratch = NcmScratch::alloc(&cfg, cap_rows, has_target, has_u4, has_diff, has_ebm, k_alloc)?;
        let slot_c_hat = DeviceBuffer::zeroed(slots * cfg.d_concept * 4, stream)?;
        let slot_c_ema = DeviceBuffer::zeroed(slots * cfg.d_concept * 4, stream)?;
        let slot_step_count = DeviceBuffer::zeroed(slots * 4, stream)?;
        let slot_c_hat_ckpt = DeviceBuffer::zeroed(slots * cfg.d_concept * 4, stream)?;
        let slot_c_ema_ckpt = DeviceBuffer::zeroed(slots * cfg.d_concept * 4, stream)?;
        let slot_step_count_ckpt = DeviceBuffer::zeroed(slots * 4, stream)?;
        let row_scale = staged::<f32>(cap_rows)?;
        let pred_src_rows = staged::<i32>(cap_rows)?;
        let pred_dst_slots = staged::<i32>(cap_rows)?;
        let spec_seq_offsets = staged::<i32>(slots + 1)?;
        let spec_seq_slots = staged::<i32>(slots)?;
        let spec_seq_commits = staged::<i32>(slots)?;
        let step_results = staged::<f32>(cap_rows * NCM_STEP_STRIDE)?;

        let state_bytes = slot_c_hat.bytes()
            + slot_c_ema.bytes()
            + slot_step_count.bytes()
            + slot_c_hat_ckpt.bytes()
            + slot_c_ema_ckpt.bytes()
            + slot_step_count_ckpt.bytes()
            + row_scale.1.bytes()
            + pred_src_rows.1.bytes()
            + pred_dst_slots.1.bytes()
            + spec_seq_offsets.1.bytes()
            + spec_seq_slots.1.bytes()
            + spec_seq_commits.1.bytes()
            + step_results.1.bytes();

        Ok(Self {
            path: tensor_path,
            cfg,
            weights,
            scratch,
            slot_c_hat,
            slot_c_ema,
            slot_step_count,
            slot_c_hat_ckpt,
            slot_c_ema_ckpt,
            slot_step_count_ckpt,
            row_scale,
            row_scale_done: Event::new()?,
            row_scale_pending: false,
            pred_src_rows,
            pred_dst_slots,
            spec_seq_offsets,
            spec_seq_slots,
            spec_seq_commits,
            spec_n_seqs: 0,
            pred_upload_done: Event::new()?,
            pred_pending: false,
            step_results,
            diffuser_k,
            max_seqs: slots,
            cap_rows,
            state_bytes,
        })
    }

    pub fn has_target_encoder(&self) -> bool {
        self.weights.target_encoder.is_some()
    }

    pub fn d_concept(&self) -> usize {
        self.cfg.d_concept
    }

    /// Project host FP32 hidden rows `[rows, d_model]` into L2-normalized `d_concept` vectors
    /// on the unit hypersphere (`target_encoder` when present and requested, else `predictor`).
    pub fn encode_concept_host(
        &self,
        hidden: &[f32],
        rows: usize,
        prefer_target_encoder: bool,
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<(Vec<f32>, &'static str)> {
        let d = self.cfg.d_model;
        let c = self.cfg.d_concept;
        ensure!(hidden.len() == rows * d, "NCM concept encode hidden len {} != {rows}*{d}", hidden.len());
        let (w, label) = if prefer_target_encoder {
            match &self.weights.target_encoder {
                Some(t) => (t, "ncm_target_encoder"),
                None => (&self.weights.predictor, "ncm_predictor"),
            }
        } else {
            (&self.weights.predictor, "ncm_predictor")
        };
        let mut out = vec![0.0f32; rows * c];
        let mut off = 0usize;
        while off < rows {
            let chunk = (rows - off).min(self.cap_rows);
            unsafe {
                stream.h2d(
                    self.scratch.h_tmp.ptr(),
                    hidden[off * d..(off + chunk) * d].as_ptr().cast(),
                    chunk * d * 4,
                )?;
            }
            self.swiglu(self.scratch.h_tmp.as_ptr(), d, chunk, w, self.scratch.c_tmp.as_ptr(), c, stream, blas)?;
            unsafe {
                stream.d2h(out[off * c..(off + chunk) * c].as_mut_ptr().cast(), self.scratch.c_tmp.ptr(), chunk * c * 4)?;
            }
            stream.synchronize()?;
            for r in 0..chunk {
                let row = &mut out[(off + r) * c..(off + r + 1) * c];
                let norm = row.iter().map(|&v| v * v).sum::<f32>().sqrt();
                if norm > 1e-12 && norm.is_finite() {
                    let inv = 1.0 / norm;
                    for v in row.iter_mut() {
                        *v *= inv;
                    }
                }
            }
            off += chunk;
        }
        Ok((out, label))
    }

    /// Evaluate single-row NCM actionability/halt/energy signals from a host FP32 hidden state
    /// without mutating long-lived decode slots (uses `slot` temporarily and resets it).
    pub fn probe_hidden_signals(
        &mut self,
        hidden_row: &[f32],
        slot: usize,
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<super::spotlight::LatentActionabilitySignals> {
        let d = self.cfg.d_model;
        ensure!(hidden_row.len() == d, "NCM probe_hidden_signals len {} != {d}", hidden_row.len());
        self.reset_slot(slot, stream)?;
        unsafe {
            stream.h2d(self.scratch.h_tmp.ptr(), hidden_row.as_ptr().cast(), d * 4)?;
        }
        let stats = self.predict_and_halt_stats(self.scratch.h_tmp.as_ptr(), &[(0, slot)], stream, blas)?;
        self.reset_slot(slot, stream)?;
        let s = stats.first().copied().ok_or_else(|| anyhow::anyhow!("NCM probe returned empty stats"))?;
        let halt_prob = 1.0 / (1.0 + (-s.halt_logit).exp());
        Ok(super::spotlight::LatentActionabilitySignals {
            halt_logit: s.halt_logit,
            halt_prob,
            drift_energy: s.drift_energy,
            surprise_energy: s.surprise_energy,
            ebm_energy: s.ebm_energy,
            cram_energy: s.cram_energy,
        })
    }
    pub fn has_cram(&self) -> bool {
        self.weights.cram.is_some()
    }
    pub fn has_ebm(&self) -> bool {
        self.weights.ebm_head.is_some()
    }
    pub fn has_diffuser(&self) -> bool {
        self.weights.diffuser.is_some()
    }
    pub fn diffuser_k(&self) -> usize {
        self.diffuser_k
    }
    /// Effective NCM latent tree breadth `K <= 4`: diffuser K when present, else `max_breadth_k` (NCM-v2), else `1`.
    pub fn breadth_k(&self) -> usize {
        if self.weights.diffuser.is_some() {
            self.diffuser_k.clamp(1, NCM_MAX_DIFFUSER_K)
        } else if self.cfg.max_breadth_k > 0 {
            self.cfg.max_breadth_k.clamp(1, NCM_MAX_DIFFUSER_K)
        } else {
            1
        }
    }
    pub fn ebm_prune_warmup(&self) -> usize {
        self.cfg.ebm_prune_warmup
    }
    pub fn ebm_prune_delta(&self) -> f32 {
        self.cfg.ebm_prune_delta
    }
    pub fn set_diffuser_k(&mut self, k: usize) {
        self.diffuser_k = if self.weights.diffuser.is_some() { k.clamp(1, NCM_MAX_DIFFUSER_K) } else { 1 };
    }
    pub fn save_rollback_slot(&self, slot: usize, stream: &Stream) -> Result<()> {
        ensure!(slot < self.max_seqs, "NCM slot {slot} out of range (max_seqs={})", self.max_seqs);
        let bytes = self.cfg.d_concept * 4;
        unsafe {
            stream.d2d_batch(&[
                (self.slot_c_hat_ckpt.at::<u8>(slot * bytes).cast(), self.slot_c_hat.at::<u8>(slot * bytes).cast(), bytes),
                (self.slot_c_ema_ckpt.at::<u8>(slot * bytes).cast(), self.slot_c_ema.at::<u8>(slot * bytes).cast(), bytes),
                (self.slot_step_count_ckpt.at::<u8>(slot * 4).cast(), self.slot_step_count.at::<u8>(slot * 4).cast(), 4),
            ])
        }
    }

    pub fn restore_rollback_slot(&self, slot: usize, stream: &Stream) -> Result<()> {
        ensure!(slot < self.max_seqs, "NCM slot {slot} out of range (max_seqs={})", self.max_seqs);
        let bytes = self.cfg.d_concept * 4;
        unsafe {
            stream.d2d_batch(&[
                (self.slot_c_hat.at::<u8>(slot * bytes).cast(), self.slot_c_hat_ckpt.at::<u8>(slot * bytes).cast(), bytes),
                (self.slot_c_ema.at::<u8>(slot * bytes).cast(), self.slot_c_ema_ckpt.at::<u8>(slot * bytes).cast(), bytes),
                (self.slot_step_count.at::<u8>(slot * 4).cast(), self.slot_step_count_ckpt.at::<u8>(slot * 4).cast(), 4),
            ])
        }
    }

    pub fn weights_bytes(&self) -> usize {
        self.weights.bytes
    }

    pub fn total_bytes(&self) -> usize {
        self.weights.bytes + self.scratch.bytes + self.state_bytes
    }

    pub fn alpha(&self) -> f32 {
        self.weights.projector.alpha
    }

    pub fn alpha_tanh(&self) -> f32 {
        self.weights.projector.alpha_tanh
    }

    pub fn cap_rows(&self) -> usize {
        self.cap_rows
    }

    pub fn mark_synced(&mut self) {
        self.row_scale_pending = false;
        self.pred_pending = false;
    }

    pub fn reset_slot(&mut self, slot: usize, stream: &Stream) -> Result<()> {
        ensure!(slot < self.max_seqs, "NCM slot {slot} out of range (max_seqs={})", self.max_seqs);
        let bytes = self.cfg.d_concept * 4;
        unsafe {
            stream.memset(self.slot_c_hat.at::<u8>(slot * bytes).cast(), 0, bytes)?;
            stream.memset(self.slot_c_ema.at::<u8>(slot * bytes).cast(), 0, bytes)?;
            stream.memset(self.slot_step_count.at::<u8>(slot * 4).cast(), 0, 4)?;
        }
        Ok(())
    }

    /// Read the current per-slot concept vector `c_hat[slot]` (`d_concept` f32s) for opt-in
    /// LCU (`arXiv:2612.28783`) latent scratchpad export. Never called unless explicitly requested.
    pub fn read_slot_c_hat(&self, slot: usize, stream: &Stream) -> Result<Vec<f32>> {
        ensure!(slot < self.max_seqs, "NCM slot {slot} out of range (max_seqs={})", self.max_seqs);
        let d = self.cfg.d_concept;
        let mut out = vec![0.0f32; d];
        let bytes = d * 4;
        unsafe {
            stream.d2h(out.as_mut_ptr().cast(), self.slot_c_hat.at::<u8>(slot * bytes).cast(), bytes)?;
        }
        stream.synchronize()?;
        Ok(out)
    }

    /// Overwrite `slot_c_hat[slot]` with a donor concept vector (`d_concept` f32s) for opt-in
    /// LCU (`arXiv:2612.28783`) shuffled-scratchpad causal ablation.
    pub fn write_slot_c_hat(&mut self, slot: usize, vec: &[f32], stream: &Stream) -> Result<()> {
        ensure!(slot < self.max_seqs, "NCM slot {slot} out of range (max_seqs={})", self.max_seqs);
        ensure!(
            vec.len() == self.cfg.d_concept,
            "NCM slot concept vector len {} != d_concept {}",
            vec.len(),
            self.cfg.d_concept
        );
        let bytes = self.cfg.d_concept * 4;
        unsafe {
            stream.h2d(self.slot_c_hat.at::<u8>(slot * bytes).cast(), vec.as_ptr().cast(), bytes)?;
        }
        Ok(())
    }

    /// Stage per-row injection scales (`1.0` where NCM injects, `0.0` otherwise) via async H2D
    /// before launching the trunk / CUDA graph.
    pub fn stage_row_scale(&mut self, scales: &[f32], stream: &Stream) -> Result<()> {
        ensure!(scales.len() <= self.cap_rows, "NCM row_scale len {} > cap_rows {}", scales.len(), self.cap_rows);
        if self.row_scale_pending {
            self.row_scale_done.synchronize()?;
            self.row_scale_pending = false;
        }
        let n = scales.len();
        self.row_scale.0.as_mut_slice()[..n].copy_from_slice(scales);
        unsafe {
            stream.h2d(self.row_scale.1.ptr(), self.row_scale.0.as_ptr().cast(), n * 4)?;
        }
        self.row_scale_done.record(stream)?;
        self.row_scale_pending = true;
        Ok(())
    }

    fn linear_ncm(
        &self,
        x: *const f32,
        ldx: usize,
        w: &DeviceLinear,
        y: *mut f32,
        ldy: usize,
        rows: usize,
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<()> {
        match w.qtype {
            ffi::ZF_Q_BF16 => {
                let x_bf = self.scratch.x_bf16.as_ptr::<u16>();
                kcheck(
                    unsafe { ffi::zf_f32_to_bf16(x, ldx as i32, rows as i32, w.k as i32, x_bf, w.k as i32, stream.raw()) },
                    "zf_f32_to_bf16(ncm)",
                )?;
                blas.gemm_bf16_f32_nt(rows, w.n, w.k, x_bf, w.k, w.zf().data.cast(), w.k, y, ldy, 0.0)
            }
            ffi::ZF_Q_F32 => blas.gemm_f32_nt(rows, w.n, w.k, x, ldx, w.zf().data.cast(), w.k, y, ldy, 0.0),
            other => bail!("unsupported NCM linear qtype {other}"),
        }
    }

    fn swiglu(
        &self,
        x: *const f32,
        ldx: usize,
        rows: usize,
        w: &SwiGluWeights,
        out: *mut f32,
        ldo: usize,
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<()> {
        let st = stream.raw();
        let xn = self.scratch.xn.as_ptr::<f32>();
        let gate = self.scratch.gate.as_ptr::<f32>();
        let up = self.scratch.up.as_ptr::<f32>();
        let x_bf = self.scratch.x_bf16.as_ptr::<u16>();
        let (x_in, ldx_in) = if let Some(norm) = &w.norm {
            // Raw gamma (init ones), NOT Qwen4 zero-centered (+1.0)!
            kcheck(
                unsafe {
                    ffi::zf_rmsnorm(
                        x,
                        ldx as i32,
                        norm.ptr(),
                        1,
                        0.0,
                        rows as i32,
                        w.d_in as i32,
                        self.cfg.rms_eps,
                        xn,
                        w.d_in as i32,
                        st,
                    )
                },
                "zf_rmsnorm(ncm)",
            )?;
            (xn as *const f32, w.d_in)
        } else {
            (x, ldx)
        };
        if w.gate.qtype == ffi::ZF_Q_BF16 && w.up.qtype == ffi::ZF_Q_BF16 {
            kcheck(
                unsafe { ffi::zf_f32_to_bf16(x_in, ldx_in as i32, rows as i32, w.d_in as i32, x_bf, w.d_in as i32, st) },
                "zf_f32_to_bf16(ncm_swiglu)",
            )?;
            blas.gemm_bf16_f32_nt(rows, w.d_mid, w.d_in, x_bf, w.d_in, w.gate.zf().data.cast(), w.d_in, gate, w.d_mid, 0.0)?;
            blas.gemm_bf16_f32_nt(rows, w.d_mid, w.d_in, x_bf, w.d_in, w.up.zf().data.cast(), w.d_in, up, w.d_mid, 0.0)?;
        } else {
            self.linear_ncm(x_in, ldx_in, &w.gate, gate, w.d_mid, rows, stream, blas)?;
            self.linear_ncm(x_in, ldx_in, &w.up, up, w.d_mid, rows, stream, blas)?;
        }
        let down_bf16 = w.down.qtype == ffi::ZF_Q_BF16;
        kcheck(
            unsafe {
                ffi::zf_silu_mul(
                    gate,
                    w.d_mid as i32,
                    up,
                    w.d_mid as i32,
                    rows as i32,
                    w.d_mid as i32,
                    gate,
                    w.d_mid as i32,
                    if down_bf16 { x_bf } else { ptr::null_mut() },
                    st,
                )
            },
            "zf_silu_mul(ncm)",
        )?;
        if down_bf16 {
            blas.gemm_bf16_f32_nt(rows, w.d_out, w.d_mid, x_bf, w.d_mid, w.down.zf().data.cast(), w.d_mid, out, ldo, 0.0)
        } else {
            self.linear_ncm(gate, w.d_mid, &w.down, out, ldo, rows, stream, blas)
        }
    }

    /// CUDA-graph-capturable projector injection into 4-stream HC residual `res[t, hc, d_model]`.
    /// Exact bitwise no-op when `alpha_tanh == 0.0` (returns immediately without launching kernels)
    /// or for any token `ti` whose `row_scale[ti] == 0.0`.
    pub fn inject_latent(
        &self,
        res: *mut f32,
        token_slot: *const i32,
        t: usize,
        hc: usize,
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<()> {
        if t == 0 || self.weights.projector.alpha_tanh == 0.0 {
            return Ok(());
        }
        ensure!(t <= self.cap_rows, "NCM inject_latent t={t} > cap_rows {}", self.cap_rows);
        let st = stream.raw();
        let c = self.cfg.d_concept;
        let d = self.cfg.d_model;
        let c_tmp = self.scratch.c_tmp.as_ptr::<f32>();
        let delta = self.scratch.delta.as_ptr::<f32>();
        kcheck(
            unsafe {
                ffi::zf_gather_rows(
                    self.slot_c_hat.as_ptr(),
                    c as i32,
                    token_slot,
                    t as i32,
                    c as i32,
                    c_tmp,
                    c as i32,
                    st,
                )
            },
            "zf_gather_rows(ncm_c_hat)",
        )?;
        self.swiglu(c_tmp, c, t, &self.weights.projector.net, delta, d, stream, blas)?;
        kcheck(
            unsafe {
                ffi::zf_ncm_projector_inject(
                    res,
                    delta,
                    d as i32,
                    self.row_scale.1.as_ptr(),
                    self.weights.projector.alpha_tanh,
                    t as i32,
                    hc as i32,
                    d as i32,
                    self.cfg.rms_eps,
                    st,
                )
            },
            "zf_ncm_projector_inject",
        )
    }
    /// Execute Stage-3 U4 refinement (`Latent-DFlash K-seed diffuser` -> `Concept-CRAM` ->
    /// `Contrastive Trajectory EBM` -> `min-energy branch selection`) in-place on `c_tmp`.
    fn run_u4_refinement(
        &self,
        m: usize,
        dst_slots: *const i32,
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<()> {
        let Some(u4) = &self.scratch.u4 else {
            return Ok(());
        };
        let st = stream.raw();
        let d = self.cfg.d_model;
        let c = self.cfg.d_concept;
        let h_tmp = self.scratch.h_tmp.as_ptr::<f32>();
        let c_tmp = self.scratch.c_tmp.as_ptr::<f32>();
        let c_ema_prev = u4.c_ema_prev.as_ptr::<f32>();

        // In spec mode (dst_slots == null), save unrefined c_raw so commit_spec_slots updates slot_c_ema cleanly.
        if dst_slots.is_null() {
            unsafe {
                stream.d2d(u4.c_raw_saved.ptr(), self.scratch.c_tmp.ptr(), m * c * 4)?;
            }
        }
        // P2 v2 EBM runs after drift via `enqueue_ebm_and_halt` (`[z, c_hat, u]` -> dim 2*C+1).
        if self.cfg.schema_version >= 2 && self.weights.cram.is_none() && self.weights.diffuser.is_none() {
            return Ok(());
        }

        let mut k_eff = 1usize;
        let mut c_cur: *const f32 = c_tmp;

        // 1. Latent-DFlash Bidirectional Block Concept Diffuser (K parallel seeds x H=4 horizons x S=4 Euler steps)
        if let Some(diff) = &self.weights.diffuser {
            k_eff = self.diffuser_k.clamp(1, NCM_MAX_DIFFUSER_K);
            let h = diff.horizons;
            let n_seq = m * k_eff;
            let n_blk = n_seq * h;
            let d_a = diff.attn_dim;

            kcheck(
                unsafe {
                    ffi::zf_ncm_diffuser_pack_cond(c_tmp, c_ema_prev, c as i32, m as i32, c as i32, u4.diff_cond_in.as_ptr(), st)
                },
                "zf_ncm_diffuser_pack_cond",
            )?;
            self.linear_ncm(u4.diff_cond_in.as_ptr(), 2 * c, &diff.cond_fc, u4.diff_cond.as_ptr(), c, m, stream, blas)?;
            kcheck(
                unsafe { ffi::zf_ncm_silu_bias_inplace(u4.diff_cond.as_ptr(), diff.cond_bias.ptr(), m as i32, c as i32, st) },
                "zf_ncm_silu_bias_inplace",
            )?;
            let noise_scale = if k_eff > 1 { 0.5f32 } else { 0.0f32 };
            kcheck(
                unsafe {
                    ffi::zf_ncm_diffuser_init_seeds(
                        u4.diff_block.as_ptr(), m as i32, k_eff as i32, h as i32, c as i32, noise_scale, st,
                    )
                },
                "zf_ncm_diffuser_init_seeds",
            )?;
            let dt = 1.0f32 / (diff.steps as f32);
            for step_i in 0..diff.steps {
                kcheck(
                    unsafe {
                        ffi::zf_ncm_diffuser_prep_x(
                            u4.diff_block.as_ptr(),
                            diff.pos_emb.ptr(),
                            u4.diff_cond.as_ptr(),
                            diff.time_embs[step_i].ptr(),
                            m as i32, k_eff as i32, h as i32, c as i32, self.cfg.rms_eps,
                            u4.diff_x.as_ptr(), st,
                        )
                    },
                    "zf_ncm_diffuser_prep_x",
                )?;
                self.linear_ncm(u4.diff_x.as_ptr(), c, &diff.q_proj, u4.diff_q.as_ptr(), d_a, n_blk, stream, blas)?;
                self.linear_ncm(u4.diff_x.as_ptr(), c, &diff.k_proj, u4.diff_k.as_ptr(), d_a, n_blk, stream, blas)?;
                self.linear_ncm(u4.diff_x.as_ptr(), c, &diff.v_proj, u4.diff_v.as_ptr(), d_a, n_blk, stream, blas)?;
                kcheck(
                    unsafe {
                        ffi::zf_ncm_diffuser_attn(
                            u4.diff_q.as_ptr(), u4.diff_k.as_ptr(), u4.diff_v.as_ptr(), u4.diff_ctx.as_ptr(),
                            n_seq as i32, h as i32, diff.num_heads as i32, diff.head_dim as i32, st,
                        )
                    },
                    "zf_ncm_diffuser_attn",
                )?;
                self.linear_ncm(u4.diff_ctx.as_ptr(), d_a, &diff.o_proj, u4.diff_o.as_ptr(), c, n_blk, stream, blas)?;
                kcheck(
                    unsafe { ffi::zf_ncm_axpy_inplace(u4.diff_x.as_ptr(), u4.diff_o.as_ptr(), 1.0, (n_blk * c) as i32, st) },
                    "zf_ncm_axpy_inplace(diff_x)",
                )?;
                self.swiglu(u4.diff_x.as_ptr(), c, n_blk, &diff.vel_ffn, u4.diff_vel.as_ptr(), c, stream, blas)?;
                kcheck(
                    unsafe { ffi::zf_ncm_axpy_inplace(u4.diff_block.as_ptr(), u4.diff_vel.as_ptr(), dt, (n_blk * c) as i32, st) },
                    "zf_ncm_axpy_inplace(diff_euler)",
                )?;
            }
            kcheck(
                unsafe {
                    ffi::zf_ncm_diffuser_blend(
                        c_tmp, u4.diff_block.as_ptr(), m as i32, k_eff as i32, h as i32, c as i32,
                        diff.gamma_tanh, self.cfg.rms_eps, u4.c_cand.as_ptr(), st,
                    )
                },
                "zf_ncm_diffuser_blend",
            )?;
            c_cur = u4.c_cand.as_ptr();
        }

        // 2. Concept-CRAM Hopfield-Tank Associative Refinement across all m * k_eff candidates
        let mut cram_e_ptr: *const f32 = ptr::null();
        let mut cram_de_ptr: *const f32 = ptr::null();
        if let Some(cram) = &self.weights.cram {
            kcheck(
                unsafe {
                    ffi::zf_ncm_cram_step_potts(
                        c_cur, c_ema_prev, c as i32, m as i32, k_eff as i32,
                        cram.obs_w.ptr(), cram.mem_w.ptr(), cram.obs_b.ptr(),
                        cram.k_eff.ptr(), cram.b_vec.ptr(), cram.prototypes.ptr(),
                        cram.beta_tanh, cram.m_slots as i32, cram.c_cls as i32, cram.k_steps as i32,
                        cram.step_size,
                        cram.damped_potts as i32,
                        cram.hoover_early_stop as i32,
                        cram.monotonic_accept as i32,
                        cram.eps_de,
                        cram.tau_s,
                        c as i32, self.cfg.rms_eps,
                        u4.c_cram.as_ptr(), u4.cram_e.as_ptr(), u4.cram_de.as_ptr(),
                        ptr::null_mut(), ptr::null_mut(), st,
                    )
                },
                "zf_ncm_cram_step_potts",
            )?;
            c_cur = u4.c_cram.as_ptr();
            cram_e_ptr = u4.cram_e.as_ptr();
            cram_de_ptr = u4.cram_de.as_ptr();
        }

        // 3. Contrastive Trajectory EBM scoring across all m * k_eff candidates
        let mut ebm_cand_ptr: *const f32 = ptr::null();
        if let Some(ebm) = &self.weights.ebm_head {
            let e_in_dim = d + c + 4;
            let e_hid_dim = self.cfg.ebm_hidden;
            let n_cand = m * k_eff;
            kcheck(
                unsafe {
                    ffi::zf_ncm_pack_ebm_in(
                        h_tmp, d as i32, c_cur, c as i32,
                        self.step_results.1.as_ptr(), NCM_STEP_STRIDE as i32,
                        cram_e_ptr, cram_de_ptr,
                        m as i32, k_eff as i32, d as i32, c as i32, self.cfg.rms_eps,
                        u4.ebm_in.as_ptr(), e_in_dim as i32, st,
                    )
                },
                "zf_ncm_pack_ebm_in",
            )?;
            self.linear_ncm(u4.ebm_in.as_ptr(), e_in_dim, &ebm.fc1, u4.ebm_hid.as_ptr(), e_hid_dim, n_cand, stream, blas)?;
            kcheck(
                unsafe {
                    ffi::zf_ncm_halt_finish(
                        u4.ebm_hid.as_ptr(), e_hid_dim as i32,
                        ebm.fc1_bias.ptr(), ebm.fc2_w.ptr(), ebm.fc2_bias,
                        n_cand as i32, e_hid_dim as i32,
                        u4.ebm_cand.as_ptr(), 1, st,
                    )
                },
                "zf_ncm_ebm_finish",
            )?;
            ebm_cand_ptr = u4.ebm_cand.as_ptr();
        }

        // 4. Min-energy branch selection -> writes winning c* to c_tmp (+ slot_c_hat in non-spec mode)
        //    and stores winning (ebm_energy, cram_energy) into step_results[r * 6 + 4..6].
        kcheck(
            unsafe {
                ffi::zf_ncm_select_best_candidate(
                    c_cur, ebm_cand_ptr, cram_e_ptr,
                    m as i32, k_eff as i32, c as i32,
                    c_tmp, self.step_results.1.as_ptr(), NCM_STEP_STRIDE as i32,
                    dst_slots, self.slot_c_hat.as_ptr(), st,
                )
            },
            "zf_ncm_select_best_candidate",
        )
    }

    /// Enqueue `predictor(h_t) -> [U4 Diffuser/CRAM/EBM] -> slot_c_hat[slot]` and `halt_head(h_t, c_hat)`
    /// plus async D2H of `step_results` on `stream` without synchronizing.
    ///
    /// `items` is a slice of `(logit_row, slot)` pairs indexing into `last_hidden[logit_row, d_model]`.
    pub fn enqueue_predict_and_halt(
        &mut self,
        last_hidden: *const f32,
        items: &[(usize, usize)],
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        let m = items.len();
        ensure!(m <= self.cap_rows, "NCM predict_and_halt rows {m} > cap_rows {}", self.cap_rows);
        if self.pred_pending {
            self.pred_upload_done.synchronize()?;
            self.pred_pending = false;
        }
        {
            let src_h = self.pred_src_rows.0.as_mut_slice();
            let dst_h = self.pred_dst_slots.0.as_mut_slice();
            for (i, &(row, slot)) in items.iter().enumerate() {
                ensure!(slot < self.max_seqs, "NCM slot {slot} out of range (max_seqs={})", self.max_seqs);
                src_h[i] = row as i32;
                dst_h[i] = slot as i32;
            }
        }
        unsafe {
            stream.h2d_batch(&[
                (self.pred_src_rows.1.ptr(), self.pred_src_rows.0.as_ptr().cast(), m * 4),
                (self.pred_dst_slots.1.ptr(), self.pred_dst_slots.0.as_ptr().cast(), m * 4),
            ])?;
        }
        self.pred_upload_done.record(stream)?;
        self.pred_pending = true;

        let st = stream.raw();
        let d = self.cfg.d_model;
        let c = self.cfg.d_concept;

        let h_tmp = self.scratch.h_tmp.as_ptr::<f32>();
        let c_tmp = self.scratch.c_tmp.as_ptr::<f32>();

        // 1. Gather active hidden states [m, d_model]
        kcheck(
            unsafe {
                ffi::zf_gather_rows(
                    last_hidden,
                    d as i32,
                    self.pred_src_rows.1.as_ptr(),
                    m as i32,
                    d as i32,
                    h_tmp,
                    d as i32,
                    st,
                )
            },
            "zf_gather_rows(ncm_last_hidden)",
        )?;

        // 2. NextConceptPredictor (+ optional U3 EMA target_encoder realized concept):
        //    c_hat = L2Norm(predictor.net(h_t)), fused with slot_c_hat/slot_c_ema update and
        //    (drift_energy, conv_var, surprise_energy) calculation.
        self.swiglu(h_tmp, d, m, &self.weights.predictor, c_tmp, c, stream, blas)?;
        let c_real_ptr: *const f32 = if let (Some(tgt), Some(buf)) = (&self.weights.target_encoder, &self.scratch.c_real) {
            let ptr = buf.as_ptr::<f32>();
            self.swiglu(h_tmp, d, m, tgt, ptr, c, stream, blas)?;
            ptr
        } else {
            ptr::null()
        };
        let c_ema_prev_out: *mut f32 = self.scratch.u4.as_ref().map_or(ptr::null_mut(), |u| u.c_ema_prev.as_ptr());
        kcheck(
            unsafe {
                ffi::zf_ncm_l2_norm_drift(
                    c_tmp,
                    c as i32,
                    c_real_ptr,
                    c as i32,
                    self.pred_dst_slots.1.as_ptr(),
                    m as i32,
                    c as i32,
                    self.cfg.rms_eps,
                    NCM_EMA_BETA,
                    self.slot_c_hat.as_ptr(),
                    self.slot_c_ema.as_ptr(),
                    self.slot_step_count.as_ptr(),
                    self.step_results.1.as_ptr(),
                    NCM_STEP_STRIDE as i32,
                    c_ema_prev_out,
                    st,
                )
            },
            "zf_ncm_l2_norm_drift",
        )?;
        // 2b. Stage-3 U4 refinement (Latent-DFlash Diffuser -> Concept-CRAM -> EBM -> min-energy select)
        self.run_u4_refinement(m, self.pred_dst_slots.1.as_ptr(), stream, blas)?;
        // 3. EBM (P2 v2) + ConceptHaltHead
        self.enqueue_ebm_and_halt(m, stream, blas)?;
        // 4. Async D2H of [m, NCM_STEP_STRIDE] floats; host reads after stream.synchronize().
        unsafe {
            stream.d2h(self.step_results.0.as_ptr().cast(), self.step_results.1.ptr(), m * NCM_STEP_STRIDE * 4)?;
        }
        Ok(())
    }

    /// Run P2 v2 EBM + HaltHead (`[z, c_hat, u]` -> `ebm_energy` in slot 4; `[z, c_hat, u, e]` -> `halt_logit` in slot 0)
    /// or legacy v1 HaltHead (`[rms_norm(h_t), c_hat]` -> `halt_logit` in slot 0).
    fn enqueue_ebm_and_halt(&self, m: usize, stream: &Stream, blas: &Cublas) -> Result<()> {
        let st = stream.raw();
        let d = self.cfg.d_model;
        let c = self.cfg.d_concept;
        let h_in_dim = self.cfg.halt_in_dim();
        let h_hid_dim = self.cfg.halt_hidden;
        let h_tmp = self.scratch.h_tmp.as_ptr::<f32>();
        let c_tmp = self.scratch.c_tmp.as_ptr::<f32>();
        let halt_in = self.scratch.halt_in.as_ptr::<f32>();
        let halt_hid = self.scratch.halt_hid.as_ptr::<f32>();

        if self.cfg.schema_version >= 2 {
            let u4 = self.scratch.u4.as_ref().expect("P2 v2 NCM allocates u4 scratch for c_ema_prev");
            let c_ema_prev = u4.c_ema_prev.as_ptr::<f32>();
            if let Some(ebm) = &self.weights.ebm_head {
                let e_in_dim = self.cfg.ebm_in_dim();
                let e_hid_dim = self.cfg.ebm_hidden;
                let ebm_in = u4.ebm_in.as_ptr::<f32>();
                let ebm_hid = u4.ebm_hid.as_ptr::<f32>();
                kcheck(
                    unsafe {
                        ffi::zf_ncm_pack_p2_ebm_in(
                            c_tmp,
                            c_ema_prev,
                            c as i32,
                            self.step_results.1.as_ptr(),
                            NCM_STEP_STRIDE as i32,
                            m as i32,
                            c as i32,
                            ebm_in,
                            e_in_dim as i32,
                            st,
                        )
                    },
                    "zf_ncm_pack_p2_ebm_in",
                )?;
                self.linear_ncm(ebm_in, e_in_dim, &ebm.fc1, ebm_hid, e_hid_dim, m, stream, blas)?;
                kcheck(
                    unsafe {
                        ffi::zf_ncm_halt_finish(
                            ebm_hid,
                            e_hid_dim as i32,
                            ebm.fc1_bias.ptr(),
                            ebm.fc2_w.ptr(),
                            ebm.fc2_bias,
                            m as i32,
                            e_hid_dim as i32,
                            self.step_results.1.at::<f32>(4),
                            NCM_STEP_STRIDE as i32,
                            st,
                        )
                    },
                    "zf_ncm_halt_finish(p2_ebm)",
                )?;
            }
            kcheck(
                unsafe {
                    ffi::zf_ncm_pack_p2_halt_in(
                        c_tmp,
                        c_ema_prev,
                        c as i32,
                        self.step_results.1.as_ptr(),
                        NCM_STEP_STRIDE as i32,
                        m as i32,
                        c as i32,
                        halt_in,
                        h_in_dim as i32,
                        st,
                    )
                },
                "zf_ncm_pack_p2_halt_in",
            )?;
        } else {
            kcheck(
                unsafe {
                    ffi::zf_ncm_pack_halt_in(
                        h_tmp,
                        d as i32,
                        c_tmp,
                        c as i32,
                        m as i32,
                        d as i32,
                        c as i32,
                        self.cfg.rms_eps,
                        halt_in,
                        h_in_dim as i32,
                        st,
                    )
                },
                "zf_ncm_pack_halt_in",
            )?;
        }
        self.linear_ncm(halt_in, h_in_dim, &self.weights.halt_head.fc1, halt_hid, h_hid_dim, m, stream, blas)?;
        kcheck(
            unsafe {
                ffi::zf_ncm_halt_finish(
                    halt_hid,
                    h_hid_dim as i32,
                    self.weights.halt_head.fc1_bias.ptr(),
                    self.weights.halt_head.fc2_w.ptr(),
                    self.weights.halt_head.fc2_bias,
                    m as i32,
                    h_hid_dim as i32,
                    self.step_results.1.as_ptr(),
                    NCM_STEP_STRIDE as i32,
                    st,
                )
            },
            "zf_ncm_halt_finish",
        )
    }

    /// Batched speculative preview: runs `predictor` + `halt_head` over all `src_rows` grouped by
    /// `seq_spans = [(slot, start, len)]` in ONE GEMM pass without mutating persistent slot state.
    /// Caller reads `[halt_logit, drift_energy, conv_var]` via `read_step_result` after stream sync,
    /// then calls `commit_spec_slots` with the exact number of accepted NCM steps per sequence.
    pub fn enqueue_predict_and_halt_spec(
        &mut self,
        last_hidden: *const f32,
        src_rows: &[usize],
        seq_spans: &[(usize, usize, usize)],
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<()> {
        let m = src_rows.len();
        let n_seqs = seq_spans.len();
        self.spec_n_seqs = n_seqs;
        if m == 0 || n_seqs == 0 {
            return Ok(());
        }
        ensure!(m <= self.cap_rows, "NCM spec predict rows {m} > cap_rows {}", self.cap_rows);
        ensure!(n_seqs <= self.max_seqs, "NCM spec seqs {n_seqs} > max_seqs {}", self.max_seqs);
        if self.pred_pending {
            self.pred_upload_done.synchronize()?;
            self.pred_pending = false;
        }
        {
            let src_h = self.pred_src_rows.0.as_mut_slice();
            for (i, &row) in src_rows.iter().enumerate() {
                src_h[i] = row as i32;
            }
            let off_h = self.spec_seq_offsets.0.as_mut_slice();
            let sl_h = self.spec_seq_slots.0.as_mut_slice();
            for (s, &(slot, start, len)) in seq_spans.iter().enumerate() {
                ensure!(slot < self.max_seqs, "NCM slot {slot} out of range (max_seqs={})", self.max_seqs);
                ensure!(start + len <= m, "NCM spec span {start}..{} > {m}", start + len);
                off_h[s] = start as i32;
                sl_h[s] = slot as i32;
            }
            off_h[n_seqs] = m as i32;
        }
        unsafe {
            stream.h2d_batch(&[
                (self.pred_src_rows.1.ptr(), self.pred_src_rows.0.as_ptr().cast(), m * 4),
                (self.spec_seq_offsets.1.ptr(), self.spec_seq_offsets.0.as_ptr().cast(), (n_seqs + 1) * 4),
                (self.spec_seq_slots.1.ptr(), self.spec_seq_slots.0.as_ptr().cast(), n_seqs * 4),
            ])?;
        }
        self.pred_upload_done.record(stream)?;
        self.pred_pending = true;

        let st = stream.raw();
        let d = self.cfg.d_model;
        let c = self.cfg.d_concept;

        let h_tmp = self.scratch.h_tmp.as_ptr::<f32>();
        let c_tmp = self.scratch.c_tmp.as_ptr::<f32>();

        kcheck(
            unsafe {
                ffi::zf_gather_rows(
                    last_hidden,
                    d as i32,
                    self.pred_src_rows.1.as_ptr(),
                    m as i32,
                    d as i32,
                    h_tmp,
                    d as i32,
                    st,
                )
            },
            "zf_gather_rows(ncm_spec_last_hidden)",
        )?;
        self.swiglu(h_tmp, d, m, &self.weights.predictor, c_tmp, c, stream, blas)?;
        let c_real_ptr: *const f32 = if let (Some(tgt), Some(buf)) = (&self.weights.target_encoder, &self.scratch.c_real) {
            let ptr = buf.as_ptr::<f32>();
            self.swiglu(h_tmp, d, m, tgt, ptr, c, stream, blas)?;
            ptr
        } else {
            ptr::null()
        };
        let c_ema_prev_out: *mut f32 = self.scratch.u4.as_ref().map_or(ptr::null_mut(), |u| u.c_ema_prev.as_ptr());
        kcheck(
            unsafe {
                ffi::zf_ncm_l2_norm_drift_spec(
                    c_tmp,
                    c as i32,
                    c_real_ptr,
                    c as i32,
                    self.spec_seq_offsets.1.as_ptr(),
                    self.spec_seq_slots.1.as_ptr(),
                    n_seqs as i32,
                    c as i32,
                    self.cfg.rms_eps,
                    NCM_EMA_BETA,
                    self.slot_c_hat.as_ptr(),
                    self.slot_c_ema.as_ptr(),
                    self.slot_step_count.as_ptr(),
                    self.step_results.1.as_ptr(),
                    NCM_STEP_STRIDE as i32,
                    c_ema_prev_out,
                    st,
                )
            },
            "zf_ncm_l2_norm_drift_spec",
        )?;
        self.run_u4_refinement(m, ptr::null(), stream, blas)?;
        self.enqueue_ebm_and_halt(m, stream, blas)?;
        unsafe {
            stream.d2h(self.step_results.0.as_ptr().cast(), self.step_results.1.ptr(), m * NCM_STEP_STRIDE * 4)?;
        }
        Ok(())
    }

    /// Commit the exact accepted NCM step counts per sequence from the preceding
    /// `enqueue_predict_and_halt_spec` call asynchronously on `stream` (zero host syncs).
    pub fn commit_spec_slots(&mut self, commits: &[usize], stream: &Stream) -> Result<()> {
        let n_seqs = self.spec_n_seqs;
        ensure!(commits.len() == n_seqs, "NCM spec commits len {} != {n_seqs}", commits.len());
        if n_seqs == 0 || commits.iter().all(|&c| c == 0) {
            return Ok(());
        }
        if self.pred_pending {
            self.pred_upload_done.synchronize()?;
            self.pred_pending = false;
        }
        {
            let ch = self.spec_seq_commits.0.as_mut_slice();
            for (s, &c) in commits.iter().enumerate() {
                ch[s] = c as i32;
            }
        }
        unsafe {
            stream.h2d(self.spec_seq_commits.1.ptr(), self.spec_seq_commits.0.as_ptr().cast(), n_seqs * 4)?;
        }
        self.pred_upload_done.record(stream)?;
        self.pred_pending = true;
        let c_raw_ptr: *const f32 = self.scratch.u4.as_ref().map_or(ptr::null(), |u| u.c_raw_saved.as_ptr());
        kcheck(
            unsafe {
                ffi::zf_ncm_commit_spec_slots(
                    self.scratch.c_tmp.as_ptr(),
                    c_raw_ptr,
                    self.cfg.d_concept as i32,
                    self.spec_seq_offsets.1.as_ptr(),
                    self.spec_seq_slots.1.as_ptr(),
                    self.spec_seq_commits.1.as_ptr(),
                    n_seqs as i32,
                    self.cfg.d_concept as i32,
                    NCM_EMA_BETA,
                    self.slot_c_hat.as_ptr(),
                    self.slot_c_ema.as_ptr(),
                    self.slot_step_count.as_ptr(),
                    stream.raw(),
                )
            },
            "zf_ncm_commit_spec_slots",
        )
    }
    /// Read `[halt_logit, drift_energy, conv_var, surprise_energy, ebm_energy, cram_energy]`
    /// for row `idx` staged by `enqueue_predict_and_halt` AFTER `stream.synchronize()`.
    #[inline]
    pub fn read_step_result(&self, idx: usize) -> NcmStepRaw {
        let s = self.step_results.0.as_slice();
        let base = idx * NCM_STEP_STRIDE;
        NcmStepRaw {
            halt_logit: s[base],
            drift_energy: s[base + 1],
            conv_var: s[base + 2],
            surprise_energy: s[base + 3],
            ebm_energy: s[base + 4],
            cram_energy: s[base + 5],
        }
    }
    /// Synchronous helper for direct GPU parity tests: runs `enqueue_predict_and_halt`, syncs `stream`,
    /// and returns `[halt_logit, drift_energy, conv_var]` for each item.
    pub fn predict_and_halt_stats(
        &mut self,
        last_hidden: *const f32,
        items: &[(usize, usize)],
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<Vec<NcmStepRaw>> {
        self.enqueue_predict_and_halt(last_hidden, items, stream, blas)?;
        stream.synchronize()?;
        self.mark_synced();
        Ok((0..items.len()).map(|i| self.read_step_result(i)).collect())
    }

    /// Synchronous helper returning raw halt logits `[items.len()]`.
    pub fn predict_and_halt(
        &mut self,
        last_hidden: *const f32,
        items: &[(usize, usize)],
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<Vec<f32>> {
        Ok(self
            .predict_and_halt_stats(last_hidden, items, stream, blas)?
            .into_iter()
            .map(|r| r.halt_logit)
            .collect())
    }

    /// Copy one slot's current `c_hat [d_concept]` to host (for GPU parity tests).
    pub fn slot_c_hat_to_host(&self, slot: usize, stream: &Stream) -> Result<Vec<f32>> {
        ensure!(slot < self.max_seqs, "NCM slot {slot} out of range");
        let c = self.cfg.d_concept;
        let mut out = vec![0.0f32; c];
        unsafe {
            stream.d2h(out.as_mut_ptr().cast(), self.slot_c_hat.at::<f32>(slot * c).cast(), c * 4)?;
        }
        stream.synchronize()?;
        Ok(out)
    }

    /// Copy one slot's current `c_ema [d_concept]` to host (for GPU parity tests).
    pub fn slot_c_ema_to_host(&self, slot: usize, stream: &Stream) -> Result<Vec<f32>> {
        ensure!(slot < self.max_seqs, "NCM slot {slot} out of range");
        let c = self.cfg.d_concept;
        let mut out = vec![0.0f32; c];
        unsafe {
            stream.d2h(out.as_mut_ptr().cast(), self.slot_c_ema.at::<f32>(slot * c).cast(), c * 4)?;
        }
        stream.synchronize()?;
        Ok(out)
    }

    /// Overwrite one slot's `c_hat [d_concept]` from host (for GPU parity tests).
    pub fn set_slot_c_hat_from_host(&self, slot: usize, values: &[f32]) -> Result<()> {
        ensure!(slot < self.max_seqs, "NCM slot {slot} out of range");
        ensure!(values.len() == self.cfg.d_concept, "c_hat length mismatch");
        self.slot_c_hat.copy_from_host_sync(slot * self.cfg.d_concept, values)
    }

    /// Direct host-driven Concept-CRAM evaluation returning `c_out`, `cram_e`, `cram_de`,
    /// relaxed Potts state `s_star [rows, M*C]`, and Hoover `steps_used [rows]`.
    pub fn eval_cram_host(
        &self,
        c_in: &[f32],
        c_ema_prev: &[f32],
        stream: &Stream,
    ) -> Result<CramEvalResult> {
        let cram = self.weights.cram.as_ref().context("NCM sidecar has no CRAM weights")?;
        let d = self.cfg.d_concept;
        ensure!(c_in.len() % d == 0 && !c_in.is_empty(), "c_in len {} not positive multiple of d_concept={d}", c_in.len());
        ensure!(c_ema_prev.len() == c_in.len(), "c_ema_prev len {} != c_in len {}", c_ema_prev.len(), c_in.len());
        let rows = c_in.len() / d;
        let n_cram = cram.m_slots * cram.c_cls;

        let d_in = DeviceVec::from_slice(c_in)?;
        let d_ema = DeviceVec::from_slice(c_ema_prev)?;
        let d_out = DeviceBuffer::alloc(rows * d * 4)?;
        let d_e = DeviceBuffer::alloc(rows * 4)?;
        let d_de = DeviceBuffer::alloc(rows * 4)?;
        let d_s = DeviceBuffer::alloc(rows * n_cram * 4)?;
        let d_steps = DeviceBuffer::alloc(rows * 4)?;

        kcheck(
            unsafe {
                ffi::zf_ncm_cram_step_potts(
                    d_in.ptr(), d_ema.ptr(), d as i32, rows as i32, 1,
                    cram.obs_w.ptr(), cram.mem_w.ptr(), cram.obs_b.ptr(),
                    cram.k_eff.ptr(), cram.b_vec.ptr(), cram.prototypes.ptr(),
                    cram.beta_tanh, cram.m_slots as i32, cram.c_cls as i32, cram.k_steps as i32,
                    cram.step_size,
                    cram.damped_potts as i32,
                    cram.hoover_early_stop as i32,
                    cram.monotonic_accept as i32,
                    cram.eps_de,
                    cram.tau_s,
                    d as i32, self.cfg.rms_eps,
                    d_out.as_ptr(), d_e.as_ptr(), d_de.as_ptr(),
                    d_s.as_ptr(), d_steps.as_ptr(), stream.raw(),
                )
            },
            "zf_ncm_cram_step_potts(eval_cram_host)",
        )?;
        stream.synchronize()?;

        let mut c_out = vec![0.0f32; rows * d];
        let mut cram_e = vec![0.0f32; rows];
        let mut cram_de = vec![0.0f32; rows];
        let mut s_star = vec![0.0f32; rows * n_cram];
        let mut steps_used = vec![0i32; rows];
        d_out.copy_to_host_sync(0, &mut c_out)?;
        d_e.copy_to_host_sync(0, &mut cram_e)?;
        d_de.copy_to_host_sync(0, &mut cram_de)?;
        d_s.copy_to_host_sync(0, &mut s_star)?;
        d_steps.copy_to_host_sync(0, &mut steps_used)?;
        Ok(CramEvalResult { c_out, cram_e, cram_de, s_star, steps_used })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::bundle::synthetic;
    use safetensors::tensor::{TensorView, serialize_to_file};
    use std::collections::HashMap;

    fn write_dummy_safetensors(path: &Path, metadata: Option<HashMap<String, String>>) {
        let data = 0.0f32.to_le_bytes();
        let tv = TensorView::new(Dtype::F32, vec![1], &data).unwrap();
        let tensors = vec![("projector.alpha", tv)];
        serialize_to_file(tensors, metadata, path).unwrap();
    }

    #[test]
    fn open_config_from_safetensors_metadata() {
        let dir = tempfile::tempdir().unwrap();
        let st_path = dir.path().join("ncm.safetensors");
        let arch = synthetic::tiny_arch();
        let cfg = NcmConfig { d_model: arch.hidden_size, d_concept: 32, d_mid: 64, halt_hidden: 32, ..Default::default() };
        let mut meta = HashMap::new();
        meta.insert("ncm_config".to_string(), serde_json::to_string(&cfg).unwrap());
        meta.insert("architecture".to_string(), "Hua35BNcmLatentSidecar".to_string());
        write_dummy_safetensors(&st_path, Some(meta));

        let (resolved, got) = NcmSidecar::open_config(&st_path, &arch).unwrap();
        assert_eq!(resolved, st_path);
        assert_eq!(got, cfg);
    }

    #[test]
    fn open_config_directory_fallback_to_ncm_config_json() {
        let dir = tempfile::tempdir().unwrap();
        let st_path = dir.path().join("ncm_latent_sidecar.safetensors");
        let arch = synthetic::tiny_arch();
        write_dummy_safetensors(&st_path, None);
        let wrapped = serde_json::json!({
            "architecture": "Hua35BNcmLatentSidecar",
            "version": 1,
            "inference_only": true,
            "config": {
                "d_model": arch.hidden_size,
                "d_concept": 32,
                "d_mid": 64,
                "halt_hidden": 48,
                "rms_eps": 1e-6,
                "ema_decay": 0.99
            }
        });
        fs::write(dir.path().join("ncm_config.json"), serde_json::to_string_pretty(&wrapped).unwrap()).unwrap();

        let (resolved, got) = NcmSidecar::open_config(dir.path(), &arch).unwrap();
        assert_eq!(resolved, st_path);
        assert_eq!(got.d_model, arch.hidden_size);
        assert_eq!(got.d_concept, 32);
        assert_eq!(got.d_mid, 64);
        assert_eq!(got.halt_hidden, 48);
    }

    #[test]
    fn open_config_rejects_d_model_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let st_path = dir.path().join("bad.safetensors");
        let arch = synthetic::tiny_arch();
        let cfg = NcmConfig { d_model: arch.hidden_size + 64, d_concept: 32, d_mid: 64, ..Default::default() };
        let mut meta = HashMap::new();
        meta.insert("ncm_config".to_string(), serde_json::to_string(&cfg).unwrap());
        write_dummy_safetensors(&st_path, Some(meta));

        let err = NcmSidecar::open_config(&st_path, &arch).unwrap_err();
        assert!(format!("{err:#}").contains("d_model"), "unexpected err: {err:#}");
    }

    #[test]
    fn ncm_sigmoid_bounds() {
        assert!((ncm_sigmoid(0.0) - 0.5).abs() < 1e-6);
        assert!(ncm_sigmoid(-2.5) < 0.08 && ncm_sigmoid(-2.5) > 0.07);
        assert!(ncm_sigmoid(10.0) > 0.9999);
    }
}
