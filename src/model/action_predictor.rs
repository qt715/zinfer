//! Native WAM v2.6 / V-JEPA 2 Action Predictor Sidecar (`--action-predictor <PATH>`).
//!
//! Mirrors `reference_c_abi_forward()` from `hua35b/scripts/v2_omni/train_action_predictor_v2.py`:
//! - Strict startup validation: `schema_version == "zinfer_action_predictor_v2"`,
//!   `zf_abi_version == "1"`, `base_model_sha` parity against the loaded bundle,
//!   file size <= `32 MiB`, and tensor count `34` (legacy) or `75` (WAM v2.6).
//! - Zero VRAM (`0 B`) when `--action-predictor` is omitted; ~`30.3 MiB` VRAM when loaded.
//! - Supports both pure-CPU reference evaluation (`ActionPredictorCpu`, 0% GPU) and GPU-resident
//!   BF16 cuBLAS GEMM evaluation (`ActionPredictorSidecar`).
//! - Maintains a bounded per-`session_id` ProWAM ring state `(z_prev [512], prev_action_id,
//!   prev_control [4])` so multi-turn episodes track real progress instead of cold-start zeros.
//! - Enforces hard stochastic sampling temperature floor `temperature >= 0.6` (default `1.0`).

use super::arch::ArchConfig;
use super::dora_delta::sha256_hex;
use super::weights::DeviceLinear;
use crate::cuda::runtime::{Cublas, DeviceBuffer, Stream};
use anyhow::{Context, Result, anyhow, bail, ensure};
use half::{bf16, f16};
use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};

pub const ACTION_PREDICTOR_SCHEMA_VERSION: &str = "zinfer_action_predictor_v2";
pub const ACTION_PREDICTOR_ABI_VERSION: i32 = 1;
pub const ACTION_PREDICTOR_PREFERRED_STOP_LAYER: usize = 27;
pub const ACTION_PREDICTOR_MAX_BYTES: usize = 32 * 1024 * 1024;
pub const ACTION_PREDICTOR_TENSOR_COUNT_LEGACY: usize = 34;
pub const ACTION_PREDICTOR_TENSOR_COUNT_WAM_V26: usize = 75;
pub const WAM_FLOW_TIME_DIM: usize = 32;
pub const MIN_SAMPLING_TEMPERATURE: f32 = 0.6;
pub const DEFAULT_SAMPLING_TEMPERATURE: f32 = 1.0;
pub const DEFAULT_SESSION_RING_CAP: usize = 256;

fn default_d_model() -> usize { 2048 }
fn default_d_vision() -> usize { 1024 }
fn default_d_latent() -> usize { 512 }
fn default_d_mid() -> usize { 1024 }
fn default_n_pred_blocks() -> usize { 2 }
fn default_n_actions() -> usize { 24 }
fn default_n_domains() -> usize { 3 }
fn default_control_dim() -> usize { 4 }
fn default_hotspot_dim() -> usize { 8 }
fn default_rms_eps() -> f32 { 1e-6 }
fn default_preferred_stop_layer() -> usize { ACTION_PREDICTOR_PREFERRED_STOP_LAYER }
fn default_zf_abi_version() -> i32 { ACTION_PREDICTOR_ABI_VERSION }
fn default_export_dtype() -> String { "bf16".to_string() }
fn default_min_temp() -> f32 { MIN_SAMPLING_TEMPERATURE }
fn default_temp() -> f32 { DEFAULT_SAMPLING_TEMPERATURE }
fn default_d_latent_action() -> usize { 64 }
fn default_d_wam_mid() -> usize { 256 }
fn default_action_chunk_horizon() -> usize { 6 }
fn default_wam_grid_hw() -> usize { 4 }
fn default_wam_grid_attn_dim() -> usize { 256 }
fn default_wam_grid_num_heads() -> usize { 4 }
fn default_wam_grid_coord_freqs() -> usize { 4 }
fn default_wam_grid_delta_dim() -> usize { 64 }
fn default_wam_subgoal_horizons() -> Vec<usize> { vec![1, 4, 16] }
fn default_wam_prog_mid() -> usize { 128 }
fn default_wam_flow_horizon() -> usize { 6 }
fn default_wam_receding_exec_steps() -> usize { 2 }
fn default_wam_flow_steps() -> usize { 4 }
fn default_wam_flow_mid() -> usize { 256 }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionPredictorConfig {
    #[serde(default = "default_d_model")]
    pub d_model: usize,
    #[serde(default = "default_d_vision")]
    pub d_vision: usize,
    #[serde(default = "default_d_latent")]
    pub d_latent: usize,
    #[serde(default = "default_d_mid")]
    pub d_enc_mid: usize,
    #[serde(default = "default_d_mid")]
    pub d_pred_mid: usize,
    #[serde(default = "default_d_mid")]
    pub d_pol_mid: usize,
    #[serde(default = "default_n_pred_blocks")]
    pub n_pred_blocks: usize,
    #[serde(default = "default_n_actions")]
    pub n_actions: usize,
    #[serde(default = "default_n_domains")]
    pub n_domains: usize,
    #[serde(default = "default_control_dim")]
    pub control_dim: usize,
    #[serde(default = "default_hotspot_dim")]
    pub hotspot_dim: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_eps: f32,
    #[serde(default = "default_preferred_stop_layer")]
    pub preferred_stop_layer: usize,
    #[serde(default = "default_zf_abi_version")]
    pub zf_abi_version: i32,
    #[serde(default = "default_export_dtype")]
    pub export_dtype: String,
    #[serde(default = "default_min_temp")]
    pub min_sampling_temp: f32,
    #[serde(default = "default_temp")]
    pub default_sampling_temp: f32,
    #[serde(default)]
    pub enable_wam_v25: bool,
    #[serde(default = "default_d_latent_action")]
    pub d_latent_action: usize,
    #[serde(default = "default_d_wam_mid")]
    pub d_wam_mid: usize,
    #[serde(default = "default_action_chunk_horizon")]
    pub action_chunk_horizon: usize,
    #[serde(default)]
    pub enable_wam_spatial_grid: bool,
    #[serde(default = "default_wam_grid_hw")]
    pub wam_grid_h: usize,
    #[serde(default = "default_wam_grid_hw")]
    pub wam_grid_w: usize,
    #[serde(default = "default_wam_grid_attn_dim")]
    pub wam_grid_attn_dim: usize,
    #[serde(default = "default_wam_grid_num_heads")]
    pub wam_grid_num_heads: usize,
    #[serde(default = "default_wam_grid_coord_freqs")]
    pub wam_grid_coord_freqs: usize,
    #[serde(default = "default_wam_grid_delta_dim")]
    pub wam_grid_delta_dim: usize,
    #[serde(default)]
    pub enable_wam_progressive_subgoals: bool,
    #[serde(default = "default_wam_subgoal_horizons")]
    pub wam_subgoal_horizons: Vec<usize>,
    #[serde(default = "default_wam_prog_mid")]
    pub wam_prog_mid: usize,
    #[serde(default)]
    pub enable_wam_flow_control: bool,
    #[serde(default = "default_wam_flow_horizon")]
    pub wam_flow_horizon: usize,
    #[serde(default = "default_wam_receding_exec_steps")]
    pub wam_receding_exec_steps: usize,
    #[serde(default = "default_wam_flow_steps")]
    pub wam_flow_steps: usize,
    #[serde(default = "default_wam_flow_mid")]
    pub wam_flow_mid: usize,
    #[serde(default)]
    pub action_names: Vec<String>,
    #[serde(default)]
    pub domain_names: Vec<String>,
}

/// Validated safetensors header metadata for an action predictor sidecar.
#[derive(Debug, Clone)]
pub struct ActionPredictorMeta {
    pub path: PathBuf,
    pub schema_version: String,
    pub zf_abi_version: i32,
    pub base_model_sha: String,
    pub size_bytes: usize,
    pub tensor_count: usize,
    pub cfg: ActionPredictorConfig,
}

/// Enforce the hard Qwen4 / Hua-35B stochastic sampling floor (`temperature >= 0.6`, default `1.0`).
pub fn validate_sampling_temperature(temperature: Option<f32>) -> Result<f32> {
    let t = temperature.unwrap_or(DEFAULT_SAMPLING_TEMPERATURE);
    ensure!(
        t.is_finite() && t >= MIN_SAMPLING_TEMPERATURE,
        "temperature={t} violates minimum stochastic sampling floor {MIN_SAMPLING_TEMPERATURE} (official default is {DEFAULT_SAMPLING_TEMPERATURE}; greedy 0.0 is forbidden)"
    );
    Ok(t)
}

/// Recursively sort all JSON object keys to match Python `json.dumps(..., sort_keys=True, separators=(",", ":"))`.
/// Needed because `serde_json` is built with `preserve_order` in `zinfer/Cargo.toml`.
fn sort_json_value(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, Value> = map.iter().map(|(k, val)| (k, sort_json_value(val))).collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, val) in sorted {
                out.insert(k.clone(), val);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_value).collect()),
        other => other.clone(),
    }
}

/// Deterministic base bundle SHA-256 prefix (12 lowercase hex chars) matching Python
/// `compose_v2_checkpoints.compute_base_bundle_sha()` / `merge_p1_dora_to_zinfer.compute_base_bundle_sha()`.
pub fn compute_base_bundle_sha(bundle_dir: &Path) -> Result<String> {
    let meta_path = bundle_dir.join("zinfer_meta.json");
    if meta_path.is_file() {
        let raw = fs::read_to_string(&meta_path).with_context(|| format!("reading {}", meta_path.display()))?;
        if let Ok(v) = serde_json::from_str::<Value>(&raw)
            && let Some(s) = v.get("base_model_sha").and_then(Value::as_str).filter(|s| !s.is_empty())
        {
            return Ok(s.to_string());
        }
    }

    let mut hash_input = Vec::<u8>::with_capacity(64 * 1024);
    for rel in ["zinfer_meta.json", "config.json", "hf_quant_config.json"] {
        let p = bundle_dir.join(rel);
        if p.is_file() {
            hash_input.extend_from_slice(rel.as_bytes());
            hash_input.extend_from_slice(&fs::read(&p).with_context(|| format!("reading {}", p.display()))?);
        }
    }

    let mut shards: Vec<(String, PathBuf)> = Vec::new();
    if bundle_dir.is_dir() {
        for entry in fs::read_dir(bundle_dir).with_context(|| format!("reading dir {}", bundle_dir.display()))? {
            let entry = entry?;
            let fname = entry.file_name().to_string_lossy().to_string();
            if fname.starts_with("weights-") && fname.ends_with(".safetensors") && entry.path().is_file() {
                shards.push((fname, entry.path()));
            }
        }
    }
    shards.sort_by(|a, b| a.0.cmp(&b.0));

    for (fname, sp) in shards {
        let mut f = fs::File::open(&sp).with_context(|| format!("opening {}", sp.display()))?;
        use std::io::Read;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).with_context(|| format!("reading safetensors header length {}", sp.display()))?;
        let hdr_len = u64::from_le_bytes(len_buf) as usize;
        let mut hdr_bytes = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_bytes).with_context(|| format!("reading safetensors header {}", sp.display()))?;
        let hdr_val: Value = serde_json::from_slice(&hdr_bytes)
            .with_context(|| format!("parsing safetensors JSON header {}", sp.display()))?;
        let canonical = serde_json::to_string(&sort_json_value(&hdr_val))?;
        hash_input.extend_from_slice(fname.as_bytes());
        hash_input.extend_from_slice(canonical.as_bytes());
    }

    let full = sha256_hex(&hash_input);
    Ok(full[..12].to_string())
}

/// Resolve `.safetensors` file path and optional sibling `action_predictor_config.json` path.
pub fn resolve_action_predictor_paths(path: &Path) -> Result<(PathBuf, PathBuf)> {
    if path.is_dir() {
        let primary = path.join("action_predictor_v2.safetensors");
        let alt = path.join("action_predictor.safetensors");
        let st_path = if primary.is_file() { primary } else { alt };
        ensure!(
            st_path.is_file(),
            "action predictor safetensors not found in directory {}",
            path.display()
        );
        Ok((st_path, path.join("action_predictor_config.json")))
    } else {
        ensure!(path.is_file(), "action predictor sidecar not found: {}", path.display());
        Ok((path.to_path_buf(), path.with_file_name("action_predictor_config.json")))
    }
}

/// Validate action predictor `.safetensors` header, size budget, ABI version, tensor count,
/// `base_model_sha` parity, and config compatibility without allocating GPU memory.
pub fn validate_action_predictor(
    path: &Path,
    expected_base_model_sha: Option<&str>,
    arch: Option<&ArchConfig>,
) -> Result<(ActionPredictorMeta, Vec<u8>)> {
    let (st_path, cfg_fb) = resolve_action_predictor_paths(path)?;
    let raw = fs::read(&st_path).with_context(|| format!("reading action predictor {}", st_path.display()))?;
    let size_bytes = raw.len();
    ensure!(
        size_bytes <= ACTION_PREDICTOR_MAX_BYTES,
        "action predictor {} size {} B ({:.2} MiB) exceeds 32 MiB budget ({} B)",
        st_path.display(),
        size_bytes,
        size_bytes as f64 / (1024.0 * 1024.0),
        ACTION_PREDICTOR_MAX_BYTES
    );

    let (_, header) = SafeTensors::read_metadata(&raw)
        .with_context(|| format!("parsing safetensors metadata {}", st_path.display()))?;
    let meta = header
        .metadata()
        .as_ref()
        .ok_or_else(|| anyhow!("action predictor {} missing __metadata__ header", st_path.display()))?;

    let schema_version = meta
        .get("schema_version")
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    ensure!(
        schema_version == ACTION_PREDICTOR_SCHEMA_VERSION,
        "action predictor schema_version mismatch: got {schema_version:?}, expected {ACTION_PREDICTOR_SCHEMA_VERSION:?}"
    );

    let zf_abi_str = meta.get("zf_abi_version").map(|s| s.trim()).unwrap_or("");
    let zf_abi_version = zf_abi_str
        .parse::<i32>()
        .with_context(|| format!("invalid action predictor zf_abi_version={zf_abi_str:?}"))?;
    ensure!(
        zf_abi_version == ACTION_PREDICTOR_ABI_VERSION,
        "action predictor zf_abi_version mismatch: got {zf_abi_version}, expected {ACTION_PREDICTOR_ABI_VERSION}"
    );

    let base_model_sha = meta
        .get("base_model_sha")
        .map(|s| s.trim().to_string())
        .unwrap_or_default();
    if let Some(exp_sha) = expected_base_model_sha.filter(|s| !s.is_empty()) {
        ensure!(
            !base_model_sha.is_empty() && base_model_sha == exp_sha,
            "action predictor base_model_sha mismatch: sidecar={base_model_sha:?}, bundle={exp_sha:?}"
        );
    }

    let tensor_count = header.tensors().len();
    ensure!(
        tensor_count == ACTION_PREDICTOR_TENSOR_COUNT_LEGACY
            || tensor_count == ACTION_PREDICTOR_TENSOR_COUNT_WAM_V26,
        "action predictor tensor count {tensor_count} invalid: expected {} (legacy) or {} (WAM v2.6)",
        ACTION_PREDICTOR_TENSOR_COUNT_LEGACY,
        ACTION_PREDICTOR_TENSOR_COUNT_WAM_V26
    );

    let mut cfg: ActionPredictorConfig = if let Some(cfg_json) = meta.get("action_predictor_config") {
        serde_json::from_str(cfg_json).context("parsing __metadata__[\"action_predictor_config\"]")?
    } else if cfg_fb.is_file() {
        let s = fs::read_to_string(&cfg_fb).with_context(|| format!("reading {}", cfg_fb.display()))?;
        serde_json::from_str(&s).with_context(|| format!("parsing {}", cfg_fb.display()))?
    } else {
        bail!(
            "action predictor {} missing __metadata__[\"action_predictor_config\"] and companion {}",
            st_path.display(),
            cfg_fb.display()
        );
    };

    // Gate optional WAM v2.5 / v2.6 sub-modules by config flags AND tensor presence so
    // minimal configs or tensor-present checkpoints stay consistent.
    let tensors_map = header.tensors();
    let key_set: HashSet<&str> = tensors_map.keys().map(String::as_str).collect();
    if key_set.contains("wam.subgoal_norm") {
        cfg.enable_wam_v25 = true;
    }
    if key_set.contains("enc.grid_q_norm") {
        cfg.enable_wam_spatial_grid = true;
    }
    if key_set.contains("wam.psg_norm") {
        cfg.enable_wam_progressive_subgoals = true;
    }
    if key_set.contains("wam.flow_norm") {
        cfg.enable_wam_flow_control = true;
    }

    if let Some(a) = arch {
        ensure!(
            cfg.d_model == a.hidden_size,
            "action predictor d_model={} != arch.hidden_size={}",
            cfg.d_model,
            a.hidden_size
        );
        ensure!(
            cfg.preferred_stop_layer < a.num_layers(),
            "action predictor preferred_stop_layer={} out of range for num_layers={}",
            cfg.preferred_stop_layer,
            a.num_layers()
        );
    }

    validate_sampling_temperature(Some(cfg.min_sampling_temp))
        .context("validating action_predictor_config.min_sampling_temp")?;
    validate_sampling_temperature(Some(cfg.default_sampling_temp))
        .context("validating action_predictor_config.default_sampling_temp")?;

    Ok((
        ActionPredictorMeta {
            path: st_path,
            schema_version,
            zf_abi_version,
            base_model_sha,
            size_bytes,
            tensor_count,
            cfg,
        },
        raw,
    ))
}

fn read_tensor_f32(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let tv = st
        .tensor(name)
        .with_context(|| format!("missing tensor {name:?} in action predictor safetensors"))?;
    ensure!(
        tv.shape() == expected_shape,
        "action predictor tensor {name:?} shape {:?} != expected {expected_shape:?}",
        tv.shape()
    );
    let n: usize = expected_shape.iter().product();
    let mut out = Vec::with_capacity(n);
    match tv.dtype() {
        Dtype::F32 => {
            for c in tv.data().chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                ensure!(v.is_finite(), "action predictor tensor {name:?} contains non-finite value");
                out.push(v);
            }
        }
        Dtype::BF16 => {
            for c in tv.data().chunks_exact(2) {
                let v = bf16::from_le_bytes([c[0], c[1]]).to_f32();
                ensure!(v.is_finite(), "action predictor tensor {name:?} contains non-finite value");
                out.push(v);
            }
        }
        Dtype::F16 => {
            for c in tv.data().chunks_exact(2) {
                let v = f16::from_le_bytes([c[0], c[1]]).to_f32();
                ensure!(v.is_finite(), "action predictor tensor {name:?} contains non-finite value");
                out.push(v);
            }
        }
        other => bail!("unsupported dtype {other:?} for action predictor tensor {name:?}"),
    }
    Ok(out)
}

fn read_tensor_linear_gpu(st: &SafeTensors<'_>, name: &str, n_out: usize, k_in: usize) -> Result<DeviceLinear> {
    let tv = st
        .tensor(name)
        .with_context(|| format!("missing linear tensor {name:?} in action predictor safetensors"))?;
    ensure!(
        tv.shape() == [n_out, k_in],
        "action predictor linear {name:?} shape {:?} != expected [{n_out}, {k_in}]",
        tv.shape()
    );
    match tv.dtype() {
        Dtype::BF16 => DeviceLinear::from_bf16_bytes(tv.data(), n_out, k_in),
        Dtype::F32 => {
            let mut bf = Vec::with_capacity(n_out * k_in * 2);
            for c in tv.data().chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                ensure!(v.is_finite(), "action predictor linear {name:?} contains non-finite value");
                bf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            DeviceLinear::from_bf16_bytes(&bf, n_out, k_in)
        }
        Dtype::F16 => {
            let mut bf = Vec::with_capacity(n_out * k_in * 2);
            for c in tv.data().chunks_exact(2) {
                let v = f16::from_le_bytes([c[0], c[1]]).to_f32();
                ensure!(v.is_finite(), "action predictor linear {name:?} contains non-finite value");
                bf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            DeviceLinear::from_bf16_bytes(&bf, n_out, k_in)
        }
        other => bail!("unsupported dtype {other:?} for action predictor linear {name:?}"),
    }
}

// ======================================================================================
// Pure-FP32 math primitives matching `reference_c_abi_forward()`
// ======================================================================================

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), w.len());
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0f32 / (mean_sq + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&xi, &wi)| xi * inv * wi).collect()
}

#[inline]
fn silu(x: f32) -> f32 {
    let xc = x.clamp(-40.0, 40.0);
    x / (1.0f32 + (-xc).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    let xc = x.clamp(-40.0, 40.0);
    1.0f32 / (1.0f32 + (-xc).exp())
}

fn l2norm(x: &[f32]) -> Vec<f32> {
    let norm = x.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12f32);
    x.iter().map(|&v| v / norm).collect()
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let max_v = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = x.iter().map(|&v| (v - max_v).exp()).collect();
    let sum: f32 = exps.iter().sum::<f32>().max(1e-30);
    exps.into_iter().map(|e| e / sum).collect()
}

/// Matrix-vector product `y = x @ W^T`, where `W` is row-major `[n_out, k_in]` and `x` is `[k_in]`.
fn matvec_f32(x: &[f32], w: &[f32], n_out: usize, k_in: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), k_in);
    debug_assert_eq!(w.len(), n_out * k_in);
    let mut out = vec![0.0f32; n_out];
    for o in 0..n_out {
        let row = &w[o * k_in..(o + 1) * k_in];
        let mut acc = 0.0f32;
        for (&xi, &wi) in x.iter().zip(row.iter()) {
            acc = xi.mul_add(wi, acc);
        }
        out[o] = acc;
    }
    out
}

fn fourier_2d_coords(grid_h: usize, grid_w: usize, num_freqs: usize) -> Vec<Vec<f32>> {
    let mut freqs = Vec::with_capacity(num_freqs);
    for f in 0..num_freqs {
        freqs.push((2.0f32.powi(f as i32)) * (0.5 * std::f32::consts::PI));
    }
    let mut patches = Vec::with_capacity(grid_h * grid_w);
    for iy in 0..grid_h {
        let y = (2.0 * (iy as f32 + 0.5) / (grid_h as f32)) - 1.0;
        for ix in 0..grid_w {
            let x = (2.0 * (ix as f32 + 0.5) / (grid_w as f32)) - 1.0;
            let mut pe = Vec::with_capacity(4 * num_freqs);
            for &fr in &freqs { pe.push((y * fr).sin()); }
            for &fr in &freqs { pe.push((y * fr).cos()); }
            for &fr in &freqs { pe.push((x * fr).sin()); }
            for &fr in &freqs { pe.push((x * fr).cos()); }
            patches.push(pe);
        }
    }
    patches
}

fn flow_time_embedding(tau: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let denom = (half.saturating_sub(1)).max(1) as f32;
    let log1000 = 1000.0f32.ln();
    let mut out = Vec::with_capacity(dim);
    let mut angles = Vec::with_capacity(half);
    for i in 0..half {
        let freq = (-log1000 * (i as f32) / denom).exp();
        angles.push(2.0 * std::f32::consts::PI * tau * freq);
    }
    for &a in &angles { out.push(a.sin()); }
    for &a in &angles { out.push(a.cos()); }
    out
}

/// Anti-LASI zero-mean, unit-RMS normalization over `[H_flow, control_dim]` matching Python `_np_normalize_anti_lasi_noise`.
fn normalize_anti_lasi_noise(noise: &[f32], h_flow: usize, cdim: usize, eps: f64) -> Vec<f32> {
    debug_assert_eq!(noise.len(), h_flow * cdim);
    let mut col_mean = vec![0.0f64; cdim];
    for t in 0..h_flow {
        for c in 0..cdim {
            col_mean[c] += f64::from(noise[t * cdim + c]);
        }
    }
    for m in &mut col_mean {
        *m /= h_flow as f64;
    }
    let mut centered = vec![0.0f64; h_flow * cdim];
    let mut sq_sum = 0.0f64;
    for t in 0..h_flow {
        for c in 0..cdim {
            let v = f64::from(noise[t * cdim + c]) - col_mean[c];
            centered[t * cdim + c] = v;
            sq_sum += v * v;
        }
    }
    let rms = (sq_sum / ((h_flow * cdim) as f64) + eps).sqrt();
    centered.into_iter().map(|v| (v / rms) as f32).collect()
}

fn sample_standard_normal_noise(n: usize, seed: Option<u64>) -> Vec<f32> {
    let mut rng = match seed {
        Some(s) => SmallRng::seed_from_u64(s),
        None => SmallRng::from_os_rng(),
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = rng.random::<f32>().clamp(1e-7, 1.0 - 1e-7);
        let u2 = rng.random::<f32>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        out.push(r * theta.cos());
        if out.len() < n {
            out.push(r * theta.sin());
        }
    }
    out
}

// ======================================================================================
// Bounded Per-Session ProWAM Ring State
// ======================================================================================

#[derive(Debug, Clone)]
pub struct SessionTurnState {
    pub z_prev: Vec<f32>,
    pub prev_action_id: Option<usize>,
    pub prev_control: Option<Vec<f32>>,
    pub turn_count: u64,
}

/// Bounded FIFO/LRU per-`session_id` ring buffer holding `(z_prev [512], prev_action_id, prev_control [4])`
/// so W2 ProWAM tracks real multi-turn episode progress instead of saturating at cold-start zeros.
#[derive(Debug, Clone)]
pub struct ActionSessionRing {
    cap: usize,
    order: VecDeque<String>,
    entries: HashMap<String, SessionTurnState>,
}

impl ActionSessionRing {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn capacity(&self) -> usize {
        self.cap
    }

    pub fn get(&self, session_id: &str) -> Option<&SessionTurnState> {
        self.entries.get(session_id)
    }

    pub fn update(
        &mut self,
        session_id: &str,
        z_t: Vec<f32>,
        action_id: Option<usize>,
        control: Option<Vec<f32>>,
    ) -> u64 {
        let turn_count = self
            .entries
            .get(session_id)
            .map_or(1, |prev| prev.turn_count.saturating_add(1));

        if let Some(pos) = self.order.iter().position(|s| s == session_id) {
            self.order.remove(pos);
        } else if self.entries.len() >= self.cap
            && let Some(evicted) = self.order.pop_front()
        {
            self.entries.remove(&evicted);
        }
        self.order.push_back(session_id.to_string());
        self.entries.insert(
            session_id.to_string(),
            SessionTurnState {
                z_prev: z_t,
                prev_action_id: action_id,
                prev_control: control,
                turn_count,
            },
        );
        turn_count
    }
}

impl Default for ActionSessionRing {
    fn default() -> Self {
        Self::new(DEFAULT_SESSION_RING_CAP)
    }
}

// ======================================================================================
// Request / Forward I/O Structs
// ======================================================================================

#[derive(Debug, Clone)]
pub struct ActionPredictRequest {
    pub tokens: Vec<u32>,
    /// Optional multimodal inputs (e.g. encoded ViT/audio embeddings + 3D M-RoPE `pos_3d`)
    /// extracted from OpenAI `messages` containing `image_url` / `video_url` / `input_audio` parts.
    pub mm: Option<std::sync::Arc<crate::model::mm::MultimodalInputs>>,
    pub action_id: Option<usize>,
    pub control: Option<Vec<f32>>,
    pub candidate_actions: Option<Vec<usize>>,
    pub candidate_controls: Option<Vec<Vec<f32>>>,
    pub z_goal: Option<Vec<f32>>,
    pub session_id: Option<String>,
    pub prev_action_id: Option<usize>,
    pub prev_control: Option<Vec<f32>>,
    pub vision_state: Option<Vec<f32>>,
    pub vision_grid: Option<Vec<f32>>,
    pub hotspot: Option<Vec<f32>>,
    pub flow_noise: Option<Vec<f32>>,
    pub temperature: f32,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone)]
pub struct ActionPredictorForwardInput<'a> {
    pub hidden: &'a [f32],
    pub action_id: Option<usize>,
    pub control: Option<&'a [f32]>,
    pub vision_state: Option<&'a [f32]>,
    pub vision_grid: Option<&'a [f32]>,
    pub hotspot: Option<&'a [f32]>,
    pub z_prev: Option<&'a [f32]>,
    pub prev_action_id: Option<usize>,
    pub prev_control: Option<&'a [f32]>,
    pub candidate_actions: Option<&'a [usize]>,
    pub candidate_controls: Option<&'a [Vec<f32>]>,
    pub z_goal: Option<&'a [f32]>,
    pub flow_noise: Option<&'a [f32]>,
    pub temperature: f32,
    pub seed: Option<u64>,
    pub generate_flow_if_no_noise: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActionPredictorOutput {
    pub z_t: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z_next: Option<Vec<f32>>,
    pub action_logits: Vec<f32>,
    pub control_pred: Vec<f32>,
    pub domain_logits: Vec<f32>,
    pub value_conf: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fast_jepa_scores: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z_subgoal: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action_chunk_logits: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_chunk_pred: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z_act_latent: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z_next_lawm: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spatial_delta_pred: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progressive_subgoals: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress_horizon_weights: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub z_prog_subgoal: Option<Vec<f32>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub flow_control_chunk: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub receding_control_chunk: Option<Vec<Vec<f32>>>,
    pub session_turn: u64,
    pub stop_layer: usize,
    pub input_tokens: usize,
    pub prefill_ms: f64,
    pub head_ms: f64,
}

// ======================================================================================
// Pure-CPU Reference Evaluator (0% GPU)
// ======================================================================================

struct PredBlockCpu {
    norm_weight: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
}

struct WamV25Cpu {
    idm_norm: Vec<f32>,
    idm_in: Vec<f32>,
    idm_out: Vec<f32>,
    lawm_act_proj: Vec<f32>,
    subgoal_norm: Vec<f32>,
    subgoal_down: Vec<f32>,
    subgoal_up: Vec<f32>,
    foresight_proj: Vec<f32>,
    foresight_gate: f32,
    chunk_action_head: Vec<f32>,
    chunk_action_bias: Vec<f32>,
    chunk_control_head: Vec<f32>,
    chunk_control_bias: Vec<f32>,
}

struct WamGridCpu {
    grid_q_norm: Vec<f32>,
    grid_vis_norm: Vec<f32>,
    grid_q_proj: Vec<f32>,
    grid_kv_proj: Vec<f32>,
    grid_out_proj: Vec<f32>,
    grid_gate: f32,
    grid_delta_norm: Vec<f32>,
    grid_delta_in: Vec<f32>,
    grid_delta_out: Vec<f32>,
}

struct WamPsgCpu {
    psg_norm: Vec<f32>,
    psg_down: Vec<f32>,
    psg_up: Vec<f32>,
    prog_norm: Vec<f32>,
    prog_in: Vec<f32>,
    prog_out: Vec<f32>,
    prog_bias: f32,
    prog_horizon_scale: Vec<f32>,
    prog_horizon_bias: Vec<f32>,
    psg_proj: Vec<f32>,
    psg_gate: f32,
}

struct WamFlowCpu {
    flow_norm: Vec<f32>,
    flow_in: Vec<f32>,
    flow_hid: Vec<f32>,
    flow_out: Vec<f32>,
    flow_out_bias: Vec<f32>,
}

/// Standalone pure-CPU evaluator mirroring `reference_c_abi_forward()` with 0% GPU dependency.
pub struct ActionPredictorCpu {
    pub meta: ActionPredictorMeta,
    enc_norm: Vec<f32>,
    enc_gate: Vec<f32>,
    enc_up: Vec<f32>,
    enc_down: Vec<f32>,
    enc_vis_norm: Vec<f32>,
    enc_vis_proj: Vec<f32>,
    enc_vis_gate: f32,
    enc_hotspot_proj: Vec<f32>,
    enc_hotspot_gate: f32,
    pred_act_embed: Vec<f32>,
    pred_act_cont_proj: Vec<f32>,
    pred_blocks: Vec<PredBlockCpu>,
    pred_out_norm: Vec<f32>,
    pred_out_proj: Vec<f32>,
    pol_norm: Vec<f32>,
    pol_gate: Vec<f32>,
    pol_up: Vec<f32>,
    pol_down: Vec<f32>,
    pol_out_norm: Vec<f32>,
    pol_action_head: Vec<f32>,
    pol_action_bias: Vec<f32>,
    pol_control_head: Vec<f32>,
    pol_control_bias: Vec<f32>,
    pol_domain_head: Vec<f32>,
    pol_domain_bias: Vec<f32>,
    pol_value_head: Vec<f32>,
    pol_value_bias: f32,
    wam_v25: Option<WamV25Cpu>,
    wam_grid: Option<WamGridCpu>,
    wam_psg: Option<WamPsgCpu>,
    wam_flow: Option<WamFlowCpu>,
}

impl ActionPredictorCpu {
    pub fn load(
        path: &Path,
        expected_base_model_sha: Option<&str>,
        arch: Option<&ArchConfig>,
    ) -> Result<Self> {
        let (meta, raw) = validate_action_predictor(path, expected_base_model_sha, arch)?;
        let st = SafeTensors::deserialize(&raw)
            .with_context(|| format!("deserializing action predictor {}", meta.path.display()))?;
        let c = &meta.cfg;

        let mut pred_blocks = Vec::with_capacity(c.n_pred_blocks);
        for i in 0..c.n_pred_blocks {
            pred_blocks.push(PredBlockCpu {
                norm_weight: read_tensor_f32(&st, &format!("pred.blocks.{i}.norm_weight"), &[2 * c.d_latent])?,
                gate_proj: read_tensor_f32(&st, &format!("pred.blocks.{i}.gate_proj"), &[c.d_pred_mid, 2 * c.d_latent])?,
                up_proj: read_tensor_f32(&st, &format!("pred.blocks.{i}.up_proj"), &[c.d_pred_mid, 2 * c.d_latent])?,
                down_proj: read_tensor_f32(&st, &format!("pred.blocks.{i}.down_proj"), &[c.d_latent, c.d_pred_mid])?,
            });
        }

        let wam_v25 = if c.enable_wam_v25 {
            let h = c.action_chunk_horizon;
            // Validate presence of latent_to_act / latent_to_ctrl as part of full schema check.
            let _ = read_tensor_f32(&st, "wam.latent_to_act", &[c.n_actions, c.d_latent_action])?;
            let _ = read_tensor_f32(&st, "wam.latent_to_ctrl", &[c.control_dim, c.d_latent_action])?;
            Some(WamV25Cpu {
                idm_norm: read_tensor_f32(&st, "wam.idm_norm", &[2 * c.d_latent])?,
                idm_in: read_tensor_f32(&st, "wam.idm_in", &[c.d_wam_mid, 2 * c.d_latent])?,
                idm_out: read_tensor_f32(&st, "wam.idm_out", &[c.d_latent_action, c.d_wam_mid])?,
                lawm_act_proj: read_tensor_f32(&st, "wam.lawm_act_proj", &[c.d_latent, c.d_latent_action])?,
                subgoal_norm: read_tensor_f32(&st, "wam.subgoal_norm", &[c.d_latent])?,
                subgoal_down: read_tensor_f32(&st, "wam.subgoal_down", &[c.d_wam_mid, c.d_latent])?,
                subgoal_up: read_tensor_f32(&st, "wam.subgoal_up", &[c.d_latent, c.d_wam_mid])?,
                foresight_proj: read_tensor_f32(&st, "wam.foresight_proj", &[c.d_latent, c.d_latent])?,
                foresight_gate: read_tensor_f32(&st, "wam.foresight_gate", &[1])?[0],
                chunk_action_head: read_tensor_f32(&st, "wam.chunk_action_head", &[h * c.n_actions, c.d_latent])?,
                chunk_action_bias: read_tensor_f32(&st, "wam.chunk_action_bias", &[h * c.n_actions])?,
                chunk_control_head: read_tensor_f32(&st, "wam.chunk_control_head", &[h * c.control_dim, c.d_latent])?,
                chunk_control_bias: read_tensor_f32(&st, "wam.chunk_control_bias", &[h * c.control_dim])?,
            })
        } else {
            None
        };

        let wam_grid = if c.enable_wam_spatial_grid {
            let n_patches = c.wam_grid_h * c.wam_grid_w;
            let d_grid_in = c.d_vision + 4 * c.wam_grid_coord_freqs;
            let _ = read_tensor_f32(&st, "enc.grid_patch_proj", &[c.wam_grid_delta_dim, d_grid_in])?;
            Some(WamGridCpu {
                grid_q_norm: read_tensor_f32(&st, "enc.grid_q_norm", &[c.d_latent])?,
                grid_vis_norm: read_tensor_f32(&st, "enc.grid_vis_norm", &[c.d_vision])?,
                grid_q_proj: read_tensor_f32(&st, "enc.grid_q_proj", &[c.wam_grid_attn_dim, c.d_latent])?,
                grid_kv_proj: read_tensor_f32(&st, "enc.grid_kv_proj", &[2 * c.wam_grid_attn_dim, d_grid_in])?,
                grid_out_proj: read_tensor_f32(&st, "enc.grid_out_proj", &[c.d_latent, c.wam_grid_attn_dim])?,
                grid_gate: read_tensor_f32(&st, "enc.grid_gate", &[1])?[0],
                grid_delta_norm: read_tensor_f32(&st, "wam.grid_delta_norm", &[2 * c.d_latent])?,
                grid_delta_in: read_tensor_f32(&st, "wam.grid_delta_in", &[c.wam_grid_attn_dim, 2 * c.d_latent])?,
                grid_delta_out: read_tensor_f32(
                    &st,
                    "wam.grid_delta_out",
                    &[n_patches * c.wam_grid_delta_dim, c.wam_grid_attn_dim],
                )?,
            })
        } else {
            None
        };

        let wam_psg = if c.enable_wam_progressive_subgoals {
            let n_k = c.wam_subgoal_horizons.len();
            ensure!(n_k > 0, "wam_subgoal_horizons must be non-empty");
            Some(WamPsgCpu {
                psg_norm: read_tensor_f32(&st, "wam.psg_norm", &[c.d_latent])?,
                psg_down: read_tensor_f32(&st, "wam.psg_down", &[c.d_wam_mid, c.d_latent])?,
                psg_up: read_tensor_f32(&st, "wam.psg_up", &[n_k * c.d_latent, c.d_wam_mid])?,
                prog_norm: read_tensor_f32(&st, "wam.prog_norm", &[3 * c.d_latent])?,
                prog_in: read_tensor_f32(&st, "wam.prog_in", &[c.wam_prog_mid, 3 * c.d_latent])?,
                prog_out: read_tensor_f32(&st, "wam.prog_out", &[1, c.wam_prog_mid])?,
                prog_bias: read_tensor_f32(&st, "wam.prog_bias", &[1])?[0],
                prog_horizon_scale: read_tensor_f32(&st, "wam.prog_horizon_scale", &[n_k])?,
                prog_horizon_bias: read_tensor_f32(&st, "wam.prog_horizon_bias", &[n_k])?,
                psg_proj: read_tensor_f32(&st, "wam.psg_proj", &[c.d_latent, c.d_latent])?,
                psg_gate: read_tensor_f32(&st, "wam.psg_gate", &[1])?[0],
            })
        } else {
            None
        };

        let wam_flow = if c.enable_wam_flow_control {
            let d_chunk = c.wam_flow_horizon * c.control_dim;
            let d_flow_in = c.d_latent + d_chunk + WAM_FLOW_TIME_DIM;
            Some(WamFlowCpu {
                flow_norm: read_tensor_f32(&st, "wam.flow_norm", &[d_flow_in])?,
                flow_in: read_tensor_f32(&st, "wam.flow_in", &[c.wam_flow_mid, d_flow_in])?,
                flow_hid: read_tensor_f32(&st, "wam.flow_hid", &[c.wam_flow_mid, c.wam_flow_mid])?,
                flow_out: read_tensor_f32(&st, "wam.flow_out", &[d_chunk, c.wam_flow_mid])?,
                flow_out_bias: read_tensor_f32(&st, "wam.flow_out_bias", &[d_chunk])?,
            })
        } else {
            None
        };

        Ok(Self {
            enc_norm: read_tensor_f32(&st, "enc.norm_weight", &[c.d_model])?,
            enc_gate: read_tensor_f32(&st, "enc.gate_proj", &[c.d_enc_mid, c.d_model])?,
            enc_up: read_tensor_f32(&st, "enc.up_proj", &[c.d_enc_mid, c.d_model])?,
            enc_down: read_tensor_f32(&st, "enc.down_proj", &[c.d_latent, c.d_enc_mid])?,
            enc_vis_norm: read_tensor_f32(&st, "enc.vis_norm_weight", &[c.d_vision])?,
            enc_vis_proj: read_tensor_f32(&st, "enc.vis_proj", &[c.d_latent, c.d_vision])?,
            enc_vis_gate: read_tensor_f32(&st, "enc.vis_gate", &[1])?[0],
            enc_hotspot_proj: read_tensor_f32(&st, "enc.hotspot_proj", &[c.d_latent, c.hotspot_dim])?,
            enc_hotspot_gate: read_tensor_f32(&st, "enc.hotspot_gate", &[1])?[0],
            pred_act_embed: read_tensor_f32(&st, "pred.act_embed", &[c.n_actions, c.d_latent])?,
            pred_act_cont_proj: read_tensor_f32(&st, "pred.act_cont_proj", &[c.d_latent, c.control_dim])?,
            pred_blocks,
            pred_out_norm: read_tensor_f32(&st, "pred.out_norm_weight", &[c.d_latent])?,
            pred_out_proj: read_tensor_f32(&st, "pred.out_proj", &[c.d_latent, c.d_latent])?,
            pol_norm: read_tensor_f32(&st, "pol.norm_weight", &[c.d_latent])?,
            pol_gate: read_tensor_f32(&st, "pol.gate_proj", &[c.d_pol_mid, c.d_latent])?,
            pol_up: read_tensor_f32(&st, "pol.up_proj", &[c.d_pol_mid, c.d_latent])?,
            pol_down: read_tensor_f32(&st, "pol.down_proj", &[c.d_latent, c.d_pol_mid])?,
            pol_out_norm: read_tensor_f32(&st, "pol.out_norm_weight", &[c.d_latent])?,
            pol_action_head: read_tensor_f32(&st, "pol.action_head", &[c.n_actions, c.d_latent])?,
            pol_action_bias: read_tensor_f32(&st, "pol.action_bias", &[c.n_actions])?,
            pol_control_head: read_tensor_f32(&st, "pol.control_head", &[c.control_dim, c.d_latent])?,
            pol_control_bias: read_tensor_f32(&st, "pol.control_bias", &[c.control_dim])?,
            pol_domain_head: read_tensor_f32(&st, "pol.domain_head", &[c.n_domains, c.d_latent])?,
            pol_domain_bias: read_tensor_f32(&st, "pol.domain_bias", &[c.n_domains])?,
            pol_value_head: read_tensor_f32(&st, "pol.value_head", &[1, c.d_latent])?,
            pol_value_bias: read_tensor_f32(&st, "pol.value_bias", &[1])?[0],
            wam_v25,
            wam_grid,
            wam_psg,
            wam_flow,
            meta,
        })
    }

    pub fn cfg(&self) -> &ActionPredictorConfig {
        &self.meta.cfg
    }

    fn action_embedding(&self, action_id: usize, control: Option<&[f32]>) -> Result<Vec<f32>> {
        let c = self.cfg();
        ensure!(action_id < c.n_actions, "action_id {action_id} out of range 0..{}", c.n_actions);
        let mut emb = self.pred_act_embed[action_id * c.d_latent..(action_id + 1) * c.d_latent].to_vec();
        if let Some(ctrl) = control {
            ensure!(ctrl.len() == c.control_dim, "control len {} != {}", ctrl.len(), c.control_dim);
            let add = matvec_f32(ctrl, &self.pred_act_cont_proj, c.d_latent, c.control_dim);
            for (e, a) in emb.iter_mut().zip(add.iter()) {
                *e += *a;
            }
        }
        Ok(emb)
    }

    fn run_pred_blocks(&self, z_t: &[f32], a_emb: &[f32]) -> Vec<f32> {
        let c = self.cfg();
        let mut cur = z_t.to_vec();
        let mut cat = Vec::with_capacity(2 * c.d_latent);
        for blk in &self.pred_blocks {
            cat.clear();
            cat.extend_from_slice(&cur);
            cat.extend_from_slice(a_emb);
            let bn = rmsnorm(&cat, &blk.norm_weight, c.rms_eps);
            let bg = matvec_f32(&bn, &blk.gate_proj, c.d_pred_mid, 2 * c.d_latent);
            let bu = matvec_f32(&bn, &blk.up_proj, c.d_pred_mid, 2 * c.d_latent);
            let bmid: Vec<f32> = bg.into_iter().zip(bu.into_iter()).map(|(g, u)| silu(g) * u).collect();
            let delta = matvec_f32(&bmid, &blk.down_proj, c.d_latent, c.d_pred_mid);
            for (x, d) in cur.iter_mut().zip(delta.iter()) {
                *x += *d;
            }
        }
        let on = rmsnorm(&cur, &self.pred_out_norm, c.rms_eps);
        let out = matvec_f32(&on, &self.pred_out_proj, c.d_latent, c.d_latent);
        l2norm(&out)
    }

    pub fn predict_next_state(
        &self,
        z_t: &[f32],
        action_id: usize,
        control: Option<&[f32]>,
    ) -> Result<Vec<f32>> {
        let a_emb = self.action_embedding(action_id, control)?;
        Ok(self.run_pred_blocks(z_t, &a_emb))
    }

    pub fn score_candidates_fast_jepa(
        &self,
        z_t: &[f32],
        z_goal: &[f32],
        candidate_actions: &[usize],
        candidate_controls: Option<&[Vec<f32>]>,
    ) -> Result<(Vec<f32>, Vec<Vec<f32>>)> {
        let c = self.cfg();
        ensure!(z_t.len() == c.d_latent && z_goal.len() == c.d_latent, "latent dim mismatch");
        if let Some(ctrls) = candidate_controls {
            ensure!(
                ctrls.len() == candidate_actions.len(),
                "candidate_controls len {} != candidate_actions len {}",
                ctrls.len(),
                candidate_actions.len()
            );
        }
        let g_u = l2norm(z_goal);
        let mut scores = Vec::with_capacity(candidate_actions.len());
        let mut z_nexts = Vec::with_capacity(candidate_actions.len());
        for (i, &aid) in candidate_actions.iter().enumerate() {
            let ctrl = candidate_controls.map(|v| v[i].as_slice());
            let zn = self.predict_next_state(z_t, aid, ctrl)?;
            let dot: f32 = zn.iter().zip(g_u.iter()).map(|(&a, &b)| a * b).sum();
            scores.push(dot);
            z_nexts.push(zn);
        }
        Ok((scores, z_nexts))
    }

    pub fn forward(&self, inp: &ActionPredictorForwardInput<'_>) -> Result<ActionPredictorOutput> {
        let t0 = std::time::Instant::now();
        let c = self.cfg();
        let temp = validate_sampling_temperature(Some(inp.temperature))?;
        ensure!(
            inp.hidden.len() == c.d_model,
            "hidden len {} != d_model {}",
            inp.hidden.len(),
            c.d_model
        );

        // 1. State encoder
        let xn = rmsnorm(inp.hidden, &self.enc_norm, c.rms_eps);
        let g = matvec_f32(&xn, &self.enc_gate, c.d_enc_mid, c.d_model);
        let u = matvec_f32(&xn, &self.enc_up, c.d_enc_mid, c.d_model);
        let mid: Vec<f32> = g.into_iter().zip(u.into_iter()).map(|(gi, ui)| silu(gi) * ui).collect();
        let mut z = matvec_f32(&mid, &self.enc_down, c.d_latent, c.d_enc_mid);

        if let Some(vs) = inp.vision_state {
            ensure!(vs.len() == c.d_vision, "vision_state len {} != d_vision {}", vs.len(), c.d_vision);
            let vn = rmsnorm(vs, &self.enc_vis_norm, c.rms_eps);
            let vp = matvec_f32(&vn, &self.enc_vis_proj, c.d_latent, c.d_vision);
            let gate = self.enc_vis_gate.tanh();
            for (zi, vpi) in z.iter_mut().zip(vp.iter()) {
                *zi += gate * *vpi;
            }
        }
        if let Some(hs) = inp.hotspot {
            ensure!(hs.len() == c.hotspot_dim, "hotspot len {} != hotspot_dim {}", hs.len(), c.hotspot_dim);
            let hp = matvec_f32(hs, &self.enc_hotspot_proj, c.d_latent, c.hotspot_dim);
            let gate = self.enc_hotspot_gate.tanh();
            for (zi, hpi) in z.iter_mut().zip(hp.iter()) {
                *zi += gate * *hpi;
            }
        }
        if let Some(vg) = inp.vision_grid {
            let wg = self
                .wam_grid
                .as_ref()
                .ok_or_else(|| anyhow!("vision_grid requires enable_wam_spatial_grid=true"))?;
            let n_patches = c.wam_grid_h * c.wam_grid_w;
            ensure!(
                vg.len() == n_patches * c.d_vision,
                "vision_grid len {} != {}*{}",
                vg.len(),
                n_patches,
                c.d_vision
            );
            let pe = fourier_2d_coords(c.wam_grid_h, c.wam_grid_w, c.wam_grid_coord_freqs);
            let d_grid_in = c.d_vision + 4 * c.wam_grid_coord_freqs;
            let n_heads = c.wam_grid_num_heads;
            let d_attn = c.wam_grid_attn_dim;
            let d_head = d_attn / n_heads;

            let qn = rmsnorm(&z, &wg.grid_q_norm, c.rms_eps);
            let q = matvec_f32(&qn, &wg.grid_q_proj, d_attn, c.d_latent);
            let mut ks = Vec::with_capacity(n_patches);
            let mut vs = Vec::with_capacity(n_patches);
            for p in 0..n_patches {
                let gn = rmsnorm(&vg[p * c.d_vision..(p + 1) * c.d_vision], &wg.grid_vis_norm, c.rms_eps);
                let mut kv_in = Vec::with_capacity(d_grid_in);
                kv_in.extend_from_slice(&gn);
                kv_in.extend_from_slice(&pe[p]);
                let kv = matvec_f32(&kv_in, &wg.grid_kv_proj, 2 * d_attn, d_grid_in);
                ks.push(kv[..d_attn].to_vec());
                vs.push(kv[d_attn..].to_vec());
            }
            let scale = (d_head as f32).powf(-0.5);
            let mut ctx = vec![0.0f32; d_attn];
            for h in 0..n_heads {
                let h_off = h * d_head;
                let mut scores = Vec::with_capacity(n_patches);
                for p in 0..n_patches {
                    let dot: f32 = (0..d_head).map(|d| q[h_off + d] * ks[p][h_off + d]).sum();
                    scores.push(dot * scale);
                }
                let attn = softmax(&scores);
                for d in 0..d_head {
                    let mut sum = 0.0f32;
                    for p in 0..n_patches {
                        sum += attn[p] * vs[p][h_off + d];
                    }
                    ctx[h_off + d] = sum;
                }
            }
            let delta = matvec_f32(&ctx, &wg.grid_out_proj, c.d_latent, d_attn);
            let gate = wg.grid_gate.tanh();
            for (zi, di) in z.iter_mut().zip(delta.iter()) {
                *zi += gate * *di;
            }
        }
        let z_t = l2norm(&z);

        // 2. Policy head (+ optional WAM v2.5 foresight + WAM v2.6 ProWAM progressive subgoals)
        let mut z_pol = z_t.clone();
        let mut z_subgoal: Option<Vec<f32>> = None;
        if let Some(ref w25) = self.wam_v25 {
            let sn = rmsnorm(&z_t, &w25.subgoal_norm, c.rms_eps);
            let sh: Vec<f32> = matvec_f32(&sn, &w25.subgoal_down, c.d_wam_mid, c.d_latent)
                .into_iter()
                .map(silu)
                .collect();
            let su = matvec_f32(&sh, &w25.subgoal_up, c.d_latent, c.d_wam_mid);
            let sg_raw: Vec<f32> = z_t.iter().zip(su.iter()).map(|(&a, &b)| a + b).collect();
            let sg = l2norm(&sg_raw);
            let fp = matvec_f32(&sg, &w25.foresight_proj, c.d_latent, c.d_latent);
            let gate = w25.foresight_gate.tanh();
            for (zp, fpi) in z_pol.iter_mut().zip(fp.iter()) {
                *zp += gate * *fpi;
            }
            z_subgoal = Some(sg);
        }

        let mut progressive_subgoals: Option<Vec<Vec<f32>>> = None;
        let mut progress_p: Option<f32> = None;
        let mut progress_horizon_weights: Option<Vec<f32>> = None;
        let mut z_prog_subgoal: Option<Vec<f32>> = None;
        if let Some(ref wpsg) = self.wam_psg {
            let n_k = c.wam_subgoal_horizons.len();
            let psn = rmsnorm(&z_t, &wpsg.psg_norm, c.rms_eps);
            let psh: Vec<f32> = matvec_f32(&psn, &wpsg.psg_down, c.d_wam_mid, c.d_latent)
                .into_iter()
                .map(silu)
                .collect();
            let deltas = matvec_f32(&psh, &wpsg.psg_up, n_k * c.d_latent, c.d_wam_mid);
            let mut z_psg = Vec::with_capacity(n_k);
            for k in 0..n_k {
                let d_slice = &deltas[k * c.d_latent..(k + 1) * c.d_latent];
                let sum: Vec<f32> = z_t.iter().zip(d_slice.iter()).map(|(&a, &b)| a + b).collect();
                z_psg.push(l2norm(&sum));
            }
            let z_prev_use: &[f32] = match inp.z_prev {
                Some(zp) => {
                    ensure!(zp.len() == c.d_latent, "z_prev len {} != d_latent {}", zp.len(), c.d_latent);
                    zp
                }
                None => &z_t,
            };
            let a_prev_emb = match inp.prev_action_id {
                Some(aid) => self.action_embedding(aid, inp.prev_control)?,
                None => vec![0.0f32; c.d_latent],
            };
            let mut prog_in = Vec::with_capacity(3 * c.d_latent);
            prog_in.extend_from_slice(&z_t);
            prog_in.extend_from_slice(z_prev_use);
            prog_in.extend_from_slice(&a_prev_emb);
            let prn = rmsnorm(&prog_in, &wpsg.prog_norm, c.rms_eps);
            let prh: Vec<f32> = matvec_f32(&prn, &wpsg.prog_in, c.wam_prog_mid, 3 * c.d_latent)
                .into_iter()
                .map(silu)
                .collect();
            let pr_lin = matvec_f32(&prh, &wpsg.prog_out, 1, c.wam_prog_mid)[0] + wpsg.prog_bias;
            let p_val = sigmoid(pr_lin);
            let h_logits: Vec<f32> = (0..n_k)
                .map(|k| p_val * wpsg.prog_horizon_scale[k] + wpsg.prog_horizon_bias[k])
                .collect();
            let hw = softmax(&h_logits);
            let mut fused_raw = vec![0.0f32; c.d_latent];
            for k in 0..n_k {
                for d in 0..c.d_latent {
                    fused_raw[d] += hw[k] * z_psg[k][d];
                }
            }
            let z_psg_fused = l2norm(&fused_raw);
            let psg_p = matvec_f32(&z_psg_fused, &wpsg.psg_proj, c.d_latent, c.d_latent);
            let gate = wpsg.psg_gate.tanh();
            for (zp, pi) in z_pol.iter_mut().zip(psg_p.iter()) {
                *zp += gate * *pi;
            }
            progressive_subgoals = Some(z_psg);
            progress_p = Some(p_val);
            progress_horizon_weights = Some(hw);
            z_prog_subgoal = Some(z_psg_fused);
        }

        let pn = rmsnorm(&z_pol, &self.pol_norm, c.rms_eps);
        let pg = matvec_f32(&pn, &self.pol_gate, c.d_pol_mid, c.d_latent);
        let pu = matvec_f32(&pn, &self.pol_up, c.d_pol_mid, c.d_latent);
        let pmid: Vec<f32> = pg.into_iter().zip(pu.into_iter()).map(|(gi, ui)| silu(gi) * ui).collect();
        let ph_raw = matvec_f32(&pmid, &self.pol_down, c.d_latent, c.d_pol_mid);
        let ph = rmsnorm(&ph_raw, &self.pol_out_norm, c.rms_eps);

        let action_logits: Vec<f32> = matvec_f32(&ph, &self.pol_action_head, c.n_actions, c.d_latent)
            .into_iter()
            .zip(self.pol_action_bias.iter())
            .map(|(v, &b)| v + b)
            .collect();
        let control_pred: Vec<f32> = matvec_f32(&ph, &self.pol_control_head, c.control_dim, c.d_latent)
            .into_iter()
            .zip(self.pol_control_bias.iter())
            .map(|(v, &b)| (v + b).tanh())
            .collect();
        let domain_logits: Vec<f32> = matvec_f32(&ph, &self.pol_domain_head, c.n_domains, c.d_latent)
            .into_iter()
            .zip(self.pol_domain_bias.iter())
            .map(|(v, &b)| v + b)
            .collect();
        let v_lin = matvec_f32(&ph, &self.pol_value_head, 1, c.d_latent)[0] + self.pol_value_bias;
        let value_conf = sigmoid(v_lin);

        // 3. Action-conditioned next-state predictor
        let eff_action_id = inp.action_id.unwrap_or_else(|| argmax_idx(&action_logits));
        let eff_control: Option<&[f32]> = if inp.action_id.is_some() {
            inp.control
        } else {
            inp.control.or(Some(control_pred.as_slice()))
        };
        let z_next = self.predict_next_state(&z_t, eff_action_id, eff_control)?;

        // 4. Optional WAM v2.5 chunk heads + IDM/LAWM
        let mut action_chunk_logits: Option<Vec<Vec<f32>>> = None;
        let mut control_chunk_pred: Option<Vec<Vec<f32>>> = None;
        let mut z_act_latent: Option<Vec<f32>> = None;
        let mut z_next_lawm: Option<Vec<f32>> = None;
        if let Some(ref w25) = self.wam_v25 {
            let h = c.action_chunk_horizon;
            let flat_act: Vec<f32> = matvec_f32(&ph, &w25.chunk_action_head, h * c.n_actions, c.d_latent)
                .into_iter()
                .zip(w25.chunk_action_bias.iter())
                .map(|(v, &b)| v + b)
                .collect();
            action_chunk_logits = Some(
                flat_act.chunks_exact(c.n_actions).map(|ch| ch.to_vec()).collect(),
            );
            let flat_ctrl: Vec<f32> = matvec_f32(&ph, &w25.chunk_control_head, h * c.control_dim, c.d_latent)
                .into_iter()
                .zip(w25.chunk_control_bias.iter())
                .map(|(v, &b)| (v + b).tanh())
                .collect();
            control_chunk_pred = Some(
                flat_ctrl.chunks_exact(c.control_dim).map(|ch| ch.to_vec()).collect(),
            );
            let mut pair = Vec::with_capacity(2 * c.d_latent);
            pair.extend_from_slice(&z_t);
            pair.extend_from_slice(&z_next);
            let idmn = rmsnorm(&pair, &w25.idm_norm, c.rms_eps);
            let idmh: Vec<f32> = matvec_f32(&idmn, &w25.idm_in, c.d_wam_mid, 2 * c.d_latent)
                .into_iter()
                .map(silu)
                .collect();
            let za: Vec<f32> = matvec_f32(&idmh, &w25.idm_out, c.d_latent_action, c.d_wam_mid)
                .into_iter()
                .map(f32::tanh)
                .collect();
            let la_emb = matvec_f32(&za, &w25.lawm_act_proj, c.d_latent, c.d_latent_action);
            let zn_la = self.run_pred_blocks(&z_t, &la_emb);
            z_act_latent = Some(za);
            z_next_lawm = Some(zn_la);
        }

        // 5. Optional WAM v2.6 spatial grid delta head
        let mut spatial_delta_pred: Option<Vec<Vec<f32>>> = None;
        if let Some(ref wg) = self.wam_grid {
            let n_patches = c.wam_grid_h * c.wam_grid_w;
            let mut dpair = Vec::with_capacity(2 * c.d_latent);
            dpair.extend_from_slice(&z_t);
            dpair.extend_from_slice(&z_next);
            let dn = rmsnorm(&dpair, &wg.grid_delta_norm, c.rms_eps);
            let dh: Vec<f32> = matvec_f32(&dn, &wg.grid_delta_in, c.wam_grid_attn_dim, 2 * c.d_latent)
                .into_iter()
                .map(silu)
                .collect();
            let flat = matvec_f32(&dh, &wg.grid_delta_out, n_patches * c.wam_grid_delta_dim, c.wam_grid_attn_dim);
            spatial_delta_pred = Some(
                flat.chunks_exact(c.wam_grid_delta_dim).map(|ch| ch.to_vec()).collect(),
            );
        }

        // 6. Optional WAM v2.6 Rectified Flow Control (4-step Euler ODE, anti-LASI normalized noise)
        let mut flow_control_chunk: Option<Vec<Vec<f32>>> = None;
        let mut receding_control_chunk: Option<Vec<Vec<f32>>> = None;
        if let Some(ref wflow) = self.wam_flow {
            let h_flow = c.wam_flow_horizon;
            let cdim = c.control_dim;
            let d_chunk = h_flow * cdim;
            let noise_vec: Option<Vec<f32>> = if let Some(n) = inp.flow_noise {
                ensure!(n.len() == d_chunk, "flow_noise len {} != {}", n.len(), d_chunk);
                Some(n.to_vec())
            } else if inp.generate_flow_if_no_noise {
                Some(sample_standard_normal_noise(d_chunk, inp.seed))
            } else {
                None
            };
            if let Some(raw_noise) = noise_vec {
                let scale = temp.sqrt();
                let mut x: Vec<f32> = normalize_anti_lasi_noise(&raw_noise, h_flow, cdim, 1e-6)
                    .into_iter()
                    .map(|v| v * scale)
                    .collect();
                let n_steps = c.wam_flow_steps.max(1);
                let dt = 1.0f32 / (n_steps as f32);
                let d_flow_in = c.d_latent + d_chunk + WAM_FLOW_TIME_DIM;
                let mut f_in = Vec::with_capacity(d_flow_in);
                for s in 0..n_steps {
                    let tau = (s as f32) * dt;
                    let t_emb = flow_time_embedding(tau, WAM_FLOW_TIME_DIM);
                    f_in.clear();
                    f_in.extend_from_slice(&ph);
                    f_in.extend_from_slice(&x);
                    f_in.extend_from_slice(&t_emb);
                    let fn_v = rmsnorm(&f_in, &wflow.flow_norm, c.rms_eps);
                    let u1: Vec<f32> = matvec_f32(&fn_v, &wflow.flow_in, c.wam_flow_mid, d_flow_in)
                        .into_iter()
                        .map(silu)
                        .collect();
                    let u1_h: Vec<f32> = matvec_f32(&u1, &wflow.flow_hid, c.wam_flow_mid, c.wam_flow_mid)
                        .into_iter()
                        .map(silu)
                        .collect();
                    let u2: Vec<f32> = u1.iter().zip(u1_h.iter()).map(|(&a, &b)| a + b).collect();
                    let vel: Vec<f32> = matvec_f32(&u2, &wflow.flow_out, d_chunk, c.wam_flow_mid)
                        .into_iter()
                        .zip(wflow.flow_out_bias.iter())
                        .map(|(v, &b)| v + b)
                        .collect();
                    for (xi, vi) in x.iter_mut().zip(vel.iter()) {
                        *xi += dt * *vi;
                    }
                }
                for xi in &mut x {
                    *xi = xi.clamp(-1.0, 1.0);
                }
                let full_chunk: Vec<Vec<f32>> = x.chunks_exact(cdim).map(|ch| ch.to_vec()).collect();
                let rec_steps = c.wam_receding_exec_steps.min(full_chunk.len());
                receding_control_chunk = Some(full_chunk[..rec_steps].to_vec());
                flow_control_chunk = Some(full_chunk);
            }
        }

        // 7. Optional Fast-JEPA candidate scoring
        let fast_jepa_scores = if let Some(cands) = inp.candidate_actions {
            if cands.is_empty() {
                Some(Vec::new())
            } else {
                let goal_ref: &[f32] = inp
                    .z_goal
                    .or(z_prog_subgoal.as_deref())
                    .or(z_subgoal.as_deref())
                    .unwrap_or(&z_t);
                let (scores, _) = self.score_candidates_fast_jepa(&z_t, goal_ref, cands, inp.candidate_controls)?;
                Some(scores)
            }
        } else {
            None
        };

        Ok(ActionPredictorOutput {
            z_t,
            z_next: Some(z_next),
            action_logits,
            control_pred,
            domain_logits,
            value_conf,
            fast_jepa_scores,
            z_subgoal,
            action_chunk_logits,
            control_chunk_pred,
            z_act_latent,
            z_next_lawm,
            spatial_delta_pred,
            progressive_subgoals,
            progress_p,
            progress_horizon_weights,
            z_prog_subgoal,
            flow_control_chunk,
            receding_control_chunk,
            session_turn: 0,
            stop_layer: c.preferred_stop_layer,
            input_tokens: 0,
            prefill_ms: 0.0,
            head_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}

pub fn argmax_idx(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i)
}

// ======================================================================================
// GPU-Resident Sidecar (~30.3 MiB VRAM, cuBLAS BF16 GEMMs + bounded session ring)
// ======================================================================================

struct PredBlockGpu {
    norm_weight: Vec<f32>,
    gate_proj: DeviceLinear,
    up_proj: DeviceLinear,
    down_proj: DeviceLinear,
}

struct WamV25Gpu {
    idm_norm: Vec<f32>,
    idm_in: DeviceLinear,
    idm_out: DeviceLinear,
    lawm_act_proj: DeviceLinear,
    subgoal_norm: Vec<f32>,
    subgoal_down: DeviceLinear,
    subgoal_up: DeviceLinear,
    foresight_proj: DeviceLinear,
    foresight_gate: f32,
    chunk_action_head: DeviceLinear,
    chunk_action_bias: Vec<f32>,
    chunk_control_head: DeviceLinear,
    chunk_control_bias: Vec<f32>,
}

struct WamGridGpu {
    grid_q_norm: Vec<f32>,
    grid_vis_norm: Vec<f32>,
    grid_q_proj: DeviceLinear,
    grid_kv_proj: DeviceLinear,
    grid_out_proj: DeviceLinear,
    grid_gate: f32,
    grid_delta_norm: Vec<f32>,
    grid_delta_in: DeviceLinear,
    grid_delta_out: DeviceLinear,
}

struct WamPsgGpu {
    psg_norm: Vec<f32>,
    psg_down: DeviceLinear,
    psg_up: DeviceLinear,
    prog_norm: Vec<f32>,
    prog_in: DeviceLinear,
    prog_out: DeviceLinear,
    prog_bias: f32,
    prog_horizon_scale: Vec<f32>,
    prog_horizon_bias: Vec<f32>,
    psg_proj: DeviceLinear,
    psg_gate: f32,
}

struct WamFlowGpu {
    flow_norm: Vec<f32>,
    flow_in: DeviceLinear,
    flow_hid: DeviceLinear,
    flow_out: DeviceLinear,
    flow_out_bias: Vec<f32>,
}

/// GPU-resident WAM v2.6 Action Predictor sidecar (~30.3 MiB VRAM when loaded).
pub struct ActionPredictorSidecar {
    pub meta: ActionPredictorMeta,
    pub vram_bytes: usize,
    enc_norm: Vec<f32>,
    enc_gate: DeviceLinear,
    enc_up: DeviceLinear,
    enc_down: DeviceLinear,
    enc_vis_norm: Vec<f32>,
    enc_vis_proj: DeviceLinear,
    enc_vis_gate: f32,
    enc_hotspot_proj: DeviceLinear,
    enc_hotspot_gate: f32,
    pred_act_embed: Vec<f32>,
    pred_act_cont_proj: Vec<f32>,
    pred_blocks: Vec<PredBlockGpu>,
    pred_out_norm: Vec<f32>,
    pred_out_proj: DeviceLinear,
    pol_norm: Vec<f32>,
    pol_gate: DeviceLinear,
    pol_up: DeviceLinear,
    pol_down: DeviceLinear,
    pol_out_norm: Vec<f32>,
    pol_action_head: DeviceLinear,
    pol_action_bias: Vec<f32>,
    pol_control_head: DeviceLinear,
    pol_control_bias: Vec<f32>,
    pol_domain_head: DeviceLinear,
    pol_domain_bias: Vec<f32>,
    pol_value_head: DeviceLinear,
    pol_value_bias: f32,
    wam_v25: Option<WamV25Gpu>,
    wam_grid: Option<WamGridGpu>,
    wam_psg: Option<WamPsgGpu>,
    wam_flow: Option<WamFlowGpu>,
    scratch_in_bf16: DeviceBuffer,
    scratch_out_f32: DeviceBuffer,
    pub sessions: ActionSessionRing,
}

impl ActionPredictorSidecar {
    pub fn load(
        path: &Path,
        expected_base_model_sha: Option<&str>,
        arch: &ArchConfig,
    ) -> Result<Self> {
        let (meta, raw) = validate_action_predictor(path, expected_base_model_sha, Some(arch))?;
        let st = SafeTensors::deserialize(&raw)
            .with_context(|| format!("deserializing action predictor {}", meta.path.display()))?;
        let c = &meta.cfg;

        let mut vram_bytes = 0usize;
        let mut load_lin = |name: &str, n_out: usize, k_in: usize| -> Result<DeviceLinear> {
            let l = read_tensor_linear_gpu(&st, name, n_out, k_in)?;
            vram_bytes += l.bytes();
            Ok(l)
        };

        let enc_gate = load_lin("enc.gate_proj", c.d_enc_mid, c.d_model)?;
        let enc_up = load_lin("enc.up_proj", c.d_enc_mid, c.d_model)?;
        let enc_down = load_lin("enc.down_proj", c.d_latent, c.d_enc_mid)?;
        let enc_vis_proj = load_lin("enc.vis_proj", c.d_latent, c.d_vision)?;
        let enc_hotspot_proj = load_lin("enc.hotspot_proj", c.d_latent, c.hotspot_dim)?;

        let mut pred_blocks = Vec::with_capacity(c.n_pred_blocks);
        for i in 0..c.n_pred_blocks {
            pred_blocks.push(PredBlockGpu {
                norm_weight: read_tensor_f32(&st, &format!("pred.blocks.{i}.norm_weight"), &[2 * c.d_latent])?,
                gate_proj: load_lin(&format!("pred.blocks.{i}.gate_proj"), c.d_pred_mid, 2 * c.d_latent)?,
                up_proj: load_lin(&format!("pred.blocks.{i}.up_proj"), c.d_pred_mid, 2 * c.d_latent)?,
                down_proj: load_lin(&format!("pred.blocks.{i}.down_proj"), c.d_latent, c.d_pred_mid)?,
            });
        }
        let pred_out_proj = load_lin("pred.out_proj", c.d_latent, c.d_latent)?;

        let pol_gate = load_lin("pol.gate_proj", c.d_pol_mid, c.d_latent)?;
        let pol_up = load_lin("pol.up_proj", c.d_pol_mid, c.d_latent)?;
        let pol_down = load_lin("pol.down_proj", c.d_latent, c.d_pol_mid)?;
        let pol_action_head = load_lin("pol.action_head", c.n_actions, c.d_latent)?;
        let pol_control_head = load_lin("pol.control_head", c.control_dim, c.d_latent)?;
        let pol_domain_head = load_lin("pol.domain_head", c.n_domains, c.d_latent)?;
        let pol_value_head = load_lin("pol.value_head", 1, c.d_latent)?;

        let wam_v25 = if c.enable_wam_v25 {
            let h = c.action_chunk_horizon;
            let _ = read_tensor_f32(&st, "wam.latent_to_act", &[c.n_actions, c.d_latent_action])?;
            let _ = read_tensor_f32(&st, "wam.latent_to_ctrl", &[c.control_dim, c.d_latent_action])?;
            Some(WamV25Gpu {
                idm_norm: read_tensor_f32(&st, "wam.idm_norm", &[2 * c.d_latent])?,
                idm_in: load_lin("wam.idm_in", c.d_wam_mid, 2 * c.d_latent)?,
                idm_out: load_lin("wam.idm_out", c.d_latent_action, c.d_wam_mid)?,
                lawm_act_proj: load_lin("wam.lawm_act_proj", c.d_latent, c.d_latent_action)?,
                subgoal_norm: read_tensor_f32(&st, "wam.subgoal_norm", &[c.d_latent])?,
                subgoal_down: load_lin("wam.subgoal_down", c.d_wam_mid, c.d_latent)?,
                subgoal_up: load_lin("wam.subgoal_up", c.d_latent, c.d_wam_mid)?,
                foresight_proj: load_lin("wam.foresight_proj", c.d_latent, c.d_latent)?,
                foresight_gate: read_tensor_f32(&st, "wam.foresight_gate", &[1])?[0],
                chunk_action_head: load_lin("wam.chunk_action_head", h * c.n_actions, c.d_latent)?,
                chunk_action_bias: read_tensor_f32(&st, "wam.chunk_action_bias", &[h * c.n_actions])?,
                chunk_control_head: load_lin("wam.chunk_control_head", h * c.control_dim, c.d_latent)?,
                chunk_control_bias: read_tensor_f32(&st, "wam.chunk_control_bias", &[h * c.control_dim])?,
            })
        } else {
            None
        };

        let wam_grid = if c.enable_wam_spatial_grid {
            let n_patches = c.wam_grid_h * c.wam_grid_w;
            let d_grid_in = c.d_vision + 4 * c.wam_grid_coord_freqs;
            let _ = read_tensor_f32(&st, "enc.grid_patch_proj", &[c.wam_grid_delta_dim, d_grid_in])?;
            Some(WamGridGpu {
                grid_q_norm: read_tensor_f32(&st, "enc.grid_q_norm", &[c.d_latent])?,
                grid_vis_norm: read_tensor_f32(&st, "enc.grid_vis_norm", &[c.d_vision])?,
                grid_q_proj: load_lin("enc.grid_q_proj", c.wam_grid_attn_dim, c.d_latent)?,
                grid_kv_proj: load_lin("enc.grid_kv_proj", 2 * c.wam_grid_attn_dim, d_grid_in)?,
                grid_out_proj: load_lin("enc.grid_out_proj", c.d_latent, c.wam_grid_attn_dim)?,
                grid_gate: read_tensor_f32(&st, "enc.grid_gate", &[1])?[0],
                grid_delta_norm: read_tensor_f32(&st, "wam.grid_delta_norm", &[2 * c.d_latent])?,
                grid_delta_in: load_lin("wam.grid_delta_in", c.wam_grid_attn_dim, 2 * c.d_latent)?,
                grid_delta_out: load_lin(
                    "wam.grid_delta_out",
                    n_patches * c.wam_grid_delta_dim,
                    c.wam_grid_attn_dim,
                )?,
            })
        } else {
            None
        };

        let wam_psg = if c.enable_wam_progressive_subgoals {
            let n_k = c.wam_subgoal_horizons.len();
            ensure!(n_k > 0, "wam_subgoal_horizons must be non-empty");
            Some(WamPsgGpu {
                psg_norm: read_tensor_f32(&st, "wam.psg_norm", &[c.d_latent])?,
                psg_down: load_lin("wam.psg_down", c.d_wam_mid, c.d_latent)?,
                psg_up: load_lin("wam.psg_up", n_k * c.d_latent, c.d_wam_mid)?,
                prog_norm: read_tensor_f32(&st, "wam.prog_norm", &[3 * c.d_latent])?,
                prog_in: load_lin("wam.prog_in", c.wam_prog_mid, 3 * c.d_latent)?,
                prog_out: load_lin("wam.prog_out", 1, c.wam_prog_mid)?,
                prog_bias: read_tensor_f32(&st, "wam.prog_bias", &[1])?[0],
                prog_horizon_scale: read_tensor_f32(&st, "wam.prog_horizon_scale", &[n_k])?,
                prog_horizon_bias: read_tensor_f32(&st, "wam.prog_horizon_bias", &[n_k])?,
                psg_proj: load_lin("wam.psg_proj", c.d_latent, c.d_latent)?,
                psg_gate: read_tensor_f32(&st, "wam.psg_gate", &[1])?[0],
            })
        } else {
            None
        };

        let wam_flow = if c.enable_wam_flow_control {
            let d_chunk = c.wam_flow_horizon * c.control_dim;
            let d_flow_in = c.d_latent + d_chunk + WAM_FLOW_TIME_DIM;
            Some(WamFlowGpu {
                flow_norm: read_tensor_f32(&st, "wam.flow_norm", &[d_flow_in])?,
                flow_in: load_lin("wam.flow_in", c.wam_flow_mid, d_flow_in)?,
                flow_hid: load_lin("wam.flow_hid", c.wam_flow_mid, c.wam_flow_mid)?,
                flow_out: load_lin("wam.flow_out", d_chunk, c.wam_flow_mid)?,
                flow_out_bias: read_tensor_f32(&st, "wam.flow_out_bias", &[d_chunk])?,
            })
        } else {
            None
        };

        let max_in = c.d_model.max(3 * c.d_latent).max(c.d_vision + 4 * c.wam_grid_coord_freqs).max(2048);
        let max_out = c
            .d_enc_mid
            .max(c.d_pred_mid)
            .max(c.d_pol_mid)
            .max(c.wam_subgoal_horizons.len().max(1) * c.d_latent)
            .max(c.wam_grid_h * c.wam_grid_w * c.wam_grid_delta_dim)
            .max(c.action_chunk_horizon * c.n_actions)
            .max(2048);
        let scratch_in_bf16 = DeviceBuffer::alloc(max_in * 2)?;
        let scratch_out_f32 = DeviceBuffer::alloc(max_out * 4)?;
        vram_bytes += scratch_in_bf16.bytes() + scratch_out_f32.bytes();

        Ok(Self {
            enc_norm: read_tensor_f32(&st, "enc.norm_weight", &[c.d_model])?,
            enc_gate,
            enc_up,
            enc_down,
            enc_vis_norm: read_tensor_f32(&st, "enc.vis_norm_weight", &[c.d_vision])?,
            enc_vis_proj,
            enc_vis_gate: read_tensor_f32(&st, "enc.vis_gate", &[1])?[0],
            enc_hotspot_proj,
            enc_hotspot_gate: read_tensor_f32(&st, "enc.hotspot_gate", &[1])?[0],
            pred_act_embed: read_tensor_f32(&st, "pred.act_embed", &[c.n_actions, c.d_latent])?,
            pred_act_cont_proj: read_tensor_f32(&st, "pred.act_cont_proj", &[c.d_latent, c.control_dim])?,
            pred_blocks,
            pred_out_norm: read_tensor_f32(&st, "pred.out_norm_weight", &[c.d_latent])?,
            pred_out_proj,
            pol_norm: read_tensor_f32(&st, "pol.norm_weight", &[c.d_latent])?,
            pol_gate,
            pol_up,
            pol_down,
            pol_out_norm: read_tensor_f32(&st, "pol.out_norm_weight", &[c.d_latent])?,
            pol_action_head,
            pol_action_bias: read_tensor_f32(&st, "pol.action_bias", &[c.n_actions])?,
            pol_control_head,
            pol_control_bias: read_tensor_f32(&st, "pol.control_bias", &[c.control_dim])?,
            pol_domain_head,
            pol_domain_bias: read_tensor_f32(&st, "pol.domain_bias", &[c.n_domains])?,
            pol_value_head,
            pol_value_bias: read_tensor_f32(&st, "pol.value_bias", &[1])?[0],
            wam_v25,
            wam_grid,
            wam_psg,
            wam_flow,
            scratch_in_bf16,
            scratch_out_f32,
            sessions: ActionSessionRing::default(),
            meta,
            vram_bytes,
        })
    }

    pub fn cfg(&self) -> &ActionPredictorConfig {
        &self.meta.cfg
    }

    fn matvec_gpu(
        &self,
        x: &[f32],
        w: &DeviceLinear,
        n_out: usize,
        k_in: usize,
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<Vec<f32>> {
        debug_assert_eq!(x.len(), k_in);
        let mut x_bf16 = Vec::with_capacity(k_in * 2);
        for &v in x {
            x_bf16.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        unsafe {
            stream.h2d(self.scratch_in_bf16.ptr(), x_bf16.as_ptr().cast(), x_bf16.len())?;
        }
        blas.gemm_bf16_f32_nt(
            1,
            n_out,
            k_in,
            self.scratch_in_bf16.as_ptr(),
            k_in,
            w.zf().data.cast(),
            k_in,
            self.scratch_out_f32.as_ptr(),
            n_out,
            0.0,
        )?;
        let mut out = vec![0.0f32; n_out];
        unsafe {
            stream.d2h(out.as_mut_ptr().cast(), self.scratch_out_f32.ptr(), n_out * 4)?;
        }
        stream.synchronize()?;
        Ok(out)
    }

    fn action_embedding(&self, action_id: usize, control: Option<&[f32]>) -> Result<Vec<f32>> {
        let c = self.cfg();
        ensure!(action_id < c.n_actions, "action_id {action_id} out of range 0..{}", c.n_actions);
        let mut emb = self.pred_act_embed[action_id * c.d_latent..(action_id + 1) * c.d_latent].to_vec();
        if let Some(ctrl) = control {
            ensure!(ctrl.len() == c.control_dim, "control len {} != {}", ctrl.len(), c.control_dim);
            let add = matvec_f32(ctrl, &self.pred_act_cont_proj, c.d_latent, c.control_dim);
            for (e, a) in emb.iter_mut().zip(add.iter()) {
                *e += *a;
            }
        }
        Ok(emb)
    }

    fn run_pred_blocks_gpu(
        &self,
        z_t: &[f32],
        a_emb: &[f32],
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<Vec<f32>> {
        let c = self.cfg();
        let mut cur = z_t.to_vec();
        let mut cat = Vec::with_capacity(2 * c.d_latent);
        for blk in &self.pred_blocks {
            cat.clear();
            cat.extend_from_slice(&cur);
            cat.extend_from_slice(a_emb);
            let bn = rmsnorm(&cat, &blk.norm_weight, c.rms_eps);
            let bg = self.matvec_gpu(&bn, &blk.gate_proj, c.d_pred_mid, 2 * c.d_latent, stream, blas)?;
            let bu = self.matvec_gpu(&bn, &blk.up_proj, c.d_pred_mid, 2 * c.d_latent, stream, blas)?;
            let bmid: Vec<f32> = bg.into_iter().zip(bu.into_iter()).map(|(g, u)| silu(g) * u).collect();
            let delta = self.matvec_gpu(&bmid, &blk.down_proj, c.d_latent, c.d_pred_mid, stream, blas)?;
            for (x, d) in cur.iter_mut().zip(delta.iter()) {
                *x += *d;
            }
        }
        let on = rmsnorm(&cur, &self.pred_out_norm, c.rms_eps);
        let out = self.matvec_gpu(&on, &self.pred_out_proj, c.d_latent, c.d_latent, stream, blas)?;
        Ok(l2norm(&out))
    }

    /// Execute full WAM v2.6 forward on pooled layer-27 FP32 `hidden [2048]` and update the
    /// bounded per-`session_id` ProWAM ring state when `session_id` is supplied.
    pub fn predict_with_session(
        &mut self,
        hidden: &[f32],
        req: &ActionPredictRequest,
        stream: &Stream,
        blas: &Cublas,
    ) -> Result<ActionPredictorOutput> {
        let t0 = std::time::Instant::now();
        let c = self.cfg().clone();
        let temp = validate_sampling_temperature(Some(req.temperature))?;
        ensure!(hidden.len() == c.d_model, "hidden len {} != d_model {}", hidden.len(), c.d_model);

        let prior = req.session_id.as_deref().and_then(|sid| self.sessions.get(sid).cloned());
        let z_prev_opt = prior.as_ref().map(|p| p.z_prev.as_slice());
        let eff_prev_action_id = req.prev_action_id.or_else(|| prior.as_ref().and_then(|p| p.prev_action_id));
        let eff_prev_control = req
            .prev_control
            .as_deref()
            .or_else(|| prior.as_ref().and_then(|p| p.prev_control.as_deref()));

        // 1. State encoder
        let xn = rmsnorm(hidden, &self.enc_norm, c.rms_eps);
        let g = self.matvec_gpu(&xn, &self.enc_gate, c.d_enc_mid, c.d_model, stream, blas)?;
        let u = self.matvec_gpu(&xn, &self.enc_up, c.d_enc_mid, c.d_model, stream, blas)?;
        let mid: Vec<f32> = g.into_iter().zip(u.into_iter()).map(|(gi, ui)| silu(gi) * ui).collect();
        let mut z = self.matvec_gpu(&mid, &self.enc_down, c.d_latent, c.d_enc_mid, stream, blas)?;

        if let Some(vs) = req.vision_state.as_deref() {
            ensure!(vs.len() == c.d_vision, "vision_state len {} != d_vision {}", vs.len(), c.d_vision);
            let vn = rmsnorm(vs, &self.enc_vis_norm, c.rms_eps);
            let vp = self.matvec_gpu(&vn, &self.enc_vis_proj, c.d_latent, c.d_vision, stream, blas)?;
            let gate = self.enc_vis_gate.tanh();
            for (zi, vpi) in z.iter_mut().zip(vp.iter()) {
                *zi += gate * *vpi;
            }
        }
        if let Some(hs) = req.hotspot.as_deref() {
            ensure!(hs.len() == c.hotspot_dim, "hotspot len {} != hotspot_dim {}", hs.len(), c.hotspot_dim);
            let hp = self.matvec_gpu(hs, &self.enc_hotspot_proj, c.d_latent, c.hotspot_dim, stream, blas)?;
            let gate = self.enc_hotspot_gate.tanh();
            for (zi, hpi) in z.iter_mut().zip(hp.iter()) {
                *zi += gate * *hpi;
            }
        }
        if let Some(vg) = req.vision_grid.as_deref() {
            let wg = self
                .wam_grid
                .as_ref()
                .ok_or_else(|| anyhow!("vision_grid requires enable_wam_spatial_grid=true"))?;
            let n_patches = c.wam_grid_h * c.wam_grid_w;
            ensure!(vg.len() == n_patches * c.d_vision, "vision_grid len {} != {}*{}", vg.len(), n_patches, c.d_vision);
            let pe = fourier_2d_coords(c.wam_grid_h, c.wam_grid_w, c.wam_grid_coord_freqs);
            let d_grid_in = c.d_vision + 4 * c.wam_grid_coord_freqs;
            let n_heads = c.wam_grid_num_heads;
            let d_attn = c.wam_grid_attn_dim;
            let d_head = d_attn / n_heads;
            let qn = rmsnorm(&z, &wg.grid_q_norm, c.rms_eps);
            let q = self.matvec_gpu(&qn, &wg.grid_q_proj, d_attn, c.d_latent, stream, blas)?;
            let mut ks = Vec::with_capacity(n_patches);
            let mut vs = Vec::with_capacity(n_patches);
            for p in 0..n_patches {
                let gn = rmsnorm(&vg[p * c.d_vision..(p + 1) * c.d_vision], &wg.grid_vis_norm, c.rms_eps);
                let mut kv_in = Vec::with_capacity(d_grid_in);
                kv_in.extend_from_slice(&gn);
                kv_in.extend_from_slice(&pe[p]);
                let kv = self.matvec_gpu(&kv_in, &wg.grid_kv_proj, 2 * d_attn, d_grid_in, stream, blas)?;
                ks.push(kv[..d_attn].to_vec());
                vs.push(kv[d_attn..].to_vec());
            }
            let scale = (d_head as f32).powf(-0.5);
            let mut ctx = vec![0.0f32; d_attn];
            for h in 0..n_heads {
                let h_off = h * d_head;
                let mut scores = Vec::with_capacity(n_patches);
                for p in 0..n_patches {
                    let dot: f32 = (0..d_head).map(|d| q[h_off + d] * ks[p][h_off + d]).sum();
                    scores.push(dot * scale);
                }
                let attn = softmax(&scores);
                for d in 0..d_head {
                    let mut sum = 0.0f32;
                    for p in 0..n_patches {
                        sum += attn[p] * vs[p][h_off + d];
                    }
                    ctx[h_off + d] = sum;
                }
            }
            let delta = self.matvec_gpu(&ctx, &wg.grid_out_proj, c.d_latent, d_attn, stream, blas)?;
            let gate = wg.grid_gate.tanh();
            for (zi, di) in z.iter_mut().zip(delta.iter()) {
                *zi += gate * *di;
            }
        }
        let z_t = l2norm(&z);

        // 2. Policy head + WAM v2.5 foresight + WAM v2.6 ProWAM
        let mut z_pol = z_t.clone();
        let mut z_subgoal: Option<Vec<f32>> = None;
        if let Some(ref w25) = self.wam_v25 {
            let sn = rmsnorm(&z_t, &w25.subgoal_norm, c.rms_eps);
            let sh: Vec<f32> = self
                .matvec_gpu(&sn, &w25.subgoal_down, c.d_wam_mid, c.d_latent, stream, blas)?
                .into_iter()
                .map(silu)
                .collect();
            let su = self.matvec_gpu(&sh, &w25.subgoal_up, c.d_latent, c.d_wam_mid, stream, blas)?;
            let sg_raw: Vec<f32> = z_t.iter().zip(su.iter()).map(|(&a, &b)| a + b).collect();
            let sg = l2norm(&sg_raw);
            let fp = self.matvec_gpu(&sg, &w25.foresight_proj, c.d_latent, c.d_latent, stream, blas)?;
            let gate = w25.foresight_gate.tanh();
            for (zp, fpi) in z_pol.iter_mut().zip(fp.iter()) {
                *zp += gate * *fpi;
            }
            z_subgoal = Some(sg);
        }

        let mut progressive_subgoals: Option<Vec<Vec<f32>>> = None;
        let mut progress_p: Option<f32> = None;
        let mut progress_horizon_weights: Option<Vec<f32>> = None;
        let mut z_prog_subgoal: Option<Vec<f32>> = None;
        if let Some(ref wpsg) = self.wam_psg {
            let n_k = c.wam_subgoal_horizons.len();
            let psn = rmsnorm(&z_t, &wpsg.psg_norm, c.rms_eps);
            let psh: Vec<f32> = self
                .matvec_gpu(&psn, &wpsg.psg_down, c.d_wam_mid, c.d_latent, stream, blas)?
                .into_iter()
                .map(silu)
                .collect();
            let deltas = self.matvec_gpu(&psh, &wpsg.psg_up, n_k * c.d_latent, c.d_wam_mid, stream, blas)?;
            let mut z_psg = Vec::with_capacity(n_k);
            for k in 0..n_k {
                let d_slice = &deltas[k * c.d_latent..(k + 1) * c.d_latent];
                let sum: Vec<f32> = z_t.iter().zip(d_slice.iter()).map(|(&a, &b)| a + b).collect();
                z_psg.push(l2norm(&sum));
            }
            let z_prev_use: &[f32] = z_prev_opt.unwrap_or(&z_t);
            let a_prev_emb = match eff_prev_action_id {
                Some(aid) => self.action_embedding(aid, eff_prev_control)?,
                None => vec![0.0f32; c.d_latent],
            };
            let mut prog_in = Vec::with_capacity(3 * c.d_latent);
            prog_in.extend_from_slice(&z_t);
            prog_in.extend_from_slice(z_prev_use);
            prog_in.extend_from_slice(&a_prev_emb);
            let prn = rmsnorm(&prog_in, &wpsg.prog_norm, c.rms_eps);
            let prh: Vec<f32> = self
                .matvec_gpu(&prn, &wpsg.prog_in, c.wam_prog_mid, 3 * c.d_latent, stream, blas)?
                .into_iter()
                .map(silu)
                .collect();
            let pr_lin = self.matvec_gpu(&prh, &wpsg.prog_out, 1, c.wam_prog_mid, stream, blas)?[0] + wpsg.prog_bias;
            let p_val = sigmoid(pr_lin);
            let h_logits: Vec<f32> = (0..n_k)
                .map(|k| p_val * wpsg.prog_horizon_scale[k] + wpsg.prog_horizon_bias[k])
                .collect();
            let hw = softmax(&h_logits);
            let mut fused_raw = vec![0.0f32; c.d_latent];
            for k in 0..n_k {
                for d in 0..c.d_latent {
                    fused_raw[d] += hw[k] * z_psg[k][d];
                }
            }
            let z_psg_fused = l2norm(&fused_raw);
            let psg_p = self.matvec_gpu(&z_psg_fused, &wpsg.psg_proj, c.d_latent, c.d_latent, stream, blas)?;
            let gate = wpsg.psg_gate.tanh();
            for (zp, pi) in z_pol.iter_mut().zip(psg_p.iter()) {
                *zp += gate * *pi;
            }
            progressive_subgoals = Some(z_psg);
            progress_p = Some(p_val);
            progress_horizon_weights = Some(hw);
            z_prog_subgoal = Some(z_psg_fused);
        }

        let pn = rmsnorm(&z_pol, &self.pol_norm, c.rms_eps);
        let pg = self.matvec_gpu(&pn, &self.pol_gate, c.d_pol_mid, c.d_latent, stream, blas)?;
        let pu = self.matvec_gpu(&pn, &self.pol_up, c.d_pol_mid, c.d_latent, stream, blas)?;
        let pmid: Vec<f32> = pg.into_iter().zip(pu.into_iter()).map(|(gi, ui)| silu(gi) * ui).collect();
        let ph_raw = self.matvec_gpu(&pmid, &self.pol_down, c.d_latent, c.d_pol_mid, stream, blas)?;
        let ph = rmsnorm(&ph_raw, &self.pol_out_norm, c.rms_eps);

        let action_logits: Vec<f32> = self
            .matvec_gpu(&ph, &self.pol_action_head, c.n_actions, c.d_latent, stream, blas)?
            .into_iter()
            .zip(self.pol_action_bias.iter())
            .map(|(v, &b)| v + b)
            .collect();
        let control_pred: Vec<f32> = self
            .matvec_gpu(&ph, &self.pol_control_head, c.control_dim, c.d_latent, stream, blas)?
            .into_iter()
            .zip(self.pol_control_bias.iter())
            .map(|(v, &b)| (v + b).tanh())
            .collect();
        let domain_logits: Vec<f32> = self
            .matvec_gpu(&ph, &self.pol_domain_head, c.n_domains, c.d_latent, stream, blas)?
            .into_iter()
            .zip(self.pol_domain_bias.iter())
            .map(|(v, &b)| v + b)
            .collect();
        let v_lin = self.matvec_gpu(&ph, &self.pol_value_head, 1, c.d_latent, stream, blas)?[0] + self.pol_value_bias;
        let value_conf = sigmoid(v_lin);

        // 3. Action-conditioned next-state predictor
        let eff_action_id = req.action_id.unwrap_or_else(|| argmax_idx(&action_logits));
        let eff_control: Option<&[f32]> = if req.action_id.is_some() {
            req.control.as_deref()
        } else {
            req.control.as_deref().or(Some(control_pred.as_slice()))
        };
        let a_emb = self.action_embedding(eff_action_id, eff_control)?;
        let z_next = self.run_pred_blocks_gpu(&z_t, &a_emb, stream, blas)?;

        // 4. Optional WAM v2.5 chunk heads + IDM/LAWM
        let mut action_chunk_logits: Option<Vec<Vec<f32>>> = None;
        let mut control_chunk_pred: Option<Vec<Vec<f32>>> = None;
        let mut z_act_latent: Option<Vec<f32>> = None;
        let mut z_next_lawm: Option<Vec<f32>> = None;
        if let Some(ref w25) = self.wam_v25 {
            let h = c.action_chunk_horizon;
            let flat_act: Vec<f32> = self
                .matvec_gpu(&ph, &w25.chunk_action_head, h * c.n_actions, c.d_latent, stream, blas)?
                .into_iter()
                .zip(w25.chunk_action_bias.iter())
                .map(|(v, &b)| v + b)
                .collect();
            action_chunk_logits = Some(flat_act.chunks_exact(c.n_actions).map(|ch| ch.to_vec()).collect());
            let flat_ctrl: Vec<f32> = self
                .matvec_gpu(&ph, &w25.chunk_control_head, h * c.control_dim, c.d_latent, stream, blas)?
                .into_iter()
                .zip(w25.chunk_control_bias.iter())
                .map(|(v, &b)| (v + b).tanh())
                .collect();
            control_chunk_pred = Some(flat_ctrl.chunks_exact(c.control_dim).map(|ch| ch.to_vec()).collect());
            let mut pair = Vec::with_capacity(2 * c.d_latent);
            pair.extend_from_slice(&z_t);
            pair.extend_from_slice(&z_next);
            let idmn = rmsnorm(&pair, &w25.idm_norm, c.rms_eps);
            let idmh: Vec<f32> = self
                .matvec_gpu(&idmn, &w25.idm_in, c.d_wam_mid, 2 * c.d_latent, stream, blas)?
                .into_iter()
                .map(silu)
                .collect();
            let za: Vec<f32> = self
                .matvec_gpu(&idmh, &w25.idm_out, c.d_latent_action, c.d_wam_mid, stream, blas)?
                .into_iter()
                .map(f32::tanh)
                .collect();
            let la_emb = self.matvec_gpu(&za, &w25.lawm_act_proj, c.d_latent, c.d_latent_action, stream, blas)?;
            let zn_la = self.run_pred_blocks_gpu(&z_t, &la_emb, stream, blas)?;
            z_act_latent = Some(za);
            z_next_lawm = Some(zn_la);
        }

        // 5. Optional WAM v2.6 spatial grid delta head
        let mut spatial_delta_pred: Option<Vec<Vec<f32>>> = None;
        if let Some(ref wg) = self.wam_grid {
            let n_patches = c.wam_grid_h * c.wam_grid_w;
            let mut dpair = Vec::with_capacity(2 * c.d_latent);
            dpair.extend_from_slice(&z_t);
            dpair.extend_from_slice(&z_next);
            let dn = rmsnorm(&dpair, &wg.grid_delta_norm, c.rms_eps);
            let dh: Vec<f32> = self
                .matvec_gpu(&dn, &wg.grid_delta_in, c.wam_grid_attn_dim, 2 * c.d_latent, stream, blas)?
                .into_iter()
                .map(silu)
                .collect();
            let flat = self.matvec_gpu(
                &dh,
                &wg.grid_delta_out,
                n_patches * c.wam_grid_delta_dim,
                c.wam_grid_attn_dim,
                stream,
                blas,
            )?;
            spatial_delta_pred = Some(flat.chunks_exact(c.wam_grid_delta_dim).map(|ch| ch.to_vec()).collect());
        }

        // 6. Optional WAM v2.6 Rectified Flow Control
        let mut flow_control_chunk: Option<Vec<Vec<f32>>> = None;
        let mut receding_control_chunk: Option<Vec<Vec<f32>>> = None;
        if let Some(ref wflow) = self.wam_flow {
            let h_flow = c.wam_flow_horizon;
            let cdim = c.control_dim;
            let d_chunk = h_flow * cdim;
            let raw_noise = match req.flow_noise.as_deref() {
                Some(n) => {
                    ensure!(n.len() == d_chunk, "flow_noise len {} != {}", n.len(), d_chunk);
                    n.to_vec()
                }
                None => sample_standard_normal_noise(d_chunk, req.seed),
            };
            let scale = temp.sqrt();
            let mut x: Vec<f32> = normalize_anti_lasi_noise(&raw_noise, h_flow, cdim, 1e-6)
                .into_iter()
                .map(|v| v * scale)
                .collect();
            let n_steps = c.wam_flow_steps.max(1);
            let dt = 1.0f32 / (n_steps as f32);
            let d_flow_in = c.d_latent + d_chunk + WAM_FLOW_TIME_DIM;
            let mut f_in = Vec::with_capacity(d_flow_in);
            for s in 0..n_steps {
                let tau = (s as f32) * dt;
                let t_emb = flow_time_embedding(tau, WAM_FLOW_TIME_DIM);
                f_in.clear();
                f_in.extend_from_slice(&ph);
                f_in.extend_from_slice(&x);
                f_in.extend_from_slice(&t_emb);
                let fn_v = rmsnorm(&f_in, &wflow.flow_norm, c.rms_eps);
                let u1: Vec<f32> = self
                    .matvec_gpu(&fn_v, &wflow.flow_in, c.wam_flow_mid, d_flow_in, stream, blas)?
                    .into_iter()
                    .map(silu)
                    .collect();
                let u1_h: Vec<f32> = self
                    .matvec_gpu(&u1, &wflow.flow_hid, c.wam_flow_mid, c.wam_flow_mid, stream, blas)?
                    .into_iter()
                    .map(silu)
                    .collect();
                let u2: Vec<f32> = u1.iter().zip(u1_h.iter()).map(|(&a, &b)| a + b).collect();
                let vel: Vec<f32> = self
                    .matvec_gpu(&u2, &wflow.flow_out, d_chunk, c.wam_flow_mid, stream, blas)?
                    .into_iter()
                    .zip(wflow.flow_out_bias.iter())
                    .map(|(v, &b)| v + b)
                    .collect();
                for (xi, vi) in x.iter_mut().zip(vel.iter()) {
                    *xi += dt * *vi;
                }
            }
            for xi in &mut x {
                *xi = xi.clamp(-1.0, 1.0);
            }
            let full_chunk: Vec<Vec<f32>> = x.chunks_exact(cdim).map(|ch| ch.to_vec()).collect();
            let rec_steps = c.wam_receding_exec_steps.min(full_chunk.len());
            receding_control_chunk = Some(full_chunk[..rec_steps].to_vec());
            flow_control_chunk = Some(full_chunk);
        }

        // 7. Optional Fast-JEPA candidate scoring
        let fast_jepa_scores = if let Some(cands) = req.candidate_actions.as_deref() {
            if cands.is_empty() {
                Some(Vec::new())
            } else {
                if let Some(ctrls) = req.candidate_controls.as_deref() {
                    ensure!(
                        ctrls.len() == cands.len(),
                        "candidate_controls len {} != candidate_actions len {}",
                        ctrls.len(),
                        cands.len()
                    );
                }
                let goal_ref: &[f32] = req
                    .z_goal
                    .as_deref()
                    .or(z_prog_subgoal.as_deref())
                    .or(z_subgoal.as_deref())
                    .unwrap_or(&z_t);
                ensure!(goal_ref.len() == c.d_latent, "z_goal len {} != d_latent {}", goal_ref.len(), c.d_latent);
                let g_u = l2norm(goal_ref);
                let mut scores = Vec::with_capacity(cands.len());
                for (i, &aid) in cands.iter().enumerate() {
                    let ctrl = req.candidate_controls.as_deref().map(|v| v[i].as_slice());
                    let cand_emb = self.action_embedding(aid, ctrl)?;
                    let zn = self.run_pred_blocks_gpu(&z_t, &cand_emb, stream, blas)?;
                    scores.push(zn.iter().zip(g_u.iter()).map(|(&a, &b)| a * b).sum());
                }
                Some(scores)
            }
        } else {
            None
        };

        // 8. Persist bounded per-session ProWAM state for next turn
        let session_turn = if let Some(sid) = req.session_id.as_deref().filter(|s| !s.is_empty()) {
            self.sessions.update(
                sid,
                z_t.clone(),
                Some(eff_action_id),
                Some(eff_control.map(|s| s.to_vec()).unwrap_or_else(|| control_pred.clone())),
            )
        } else {
            0
        };

        Ok(ActionPredictorOutput {
            z_t,
            z_next: Some(z_next),
            action_logits,
            control_pred,
            domain_logits,
            value_conf,
            fast_jepa_scores,
            z_subgoal,
            action_chunk_logits,
            control_chunk_pred,
            z_act_latent,
            z_next_lawm,
            spatial_delta_pred,
            progressive_subgoals,
            progress_p,
            progress_horizon_weights,
            z_prog_subgoal,
            flow_control_chunk,
            receding_control_chunk,
            session_turn,
            stop_layer: c.preferred_stop_layer,
            input_tokens: req.tokens.len(),
            prefill_ms: 0.0,
            head_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
