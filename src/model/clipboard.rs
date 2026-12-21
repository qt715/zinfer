//! Learned Latent Clipboard (`ZLC1`): compact quantized latent-state wire format,
//! orthogonal Rademacher Walsh-Hadamard (`Q4+RHT`) codec, content-addressed Radix
//! cache keys, and zero-iFWHT RHT-domain cosine scoring for Hybrid BM25 + Latent retrieval.
//!
//! Design invariants:
//! - Concept vectors live on the unit hypersphere `S^{d-1}` (`d` power of 2, multiple of 64;
//!   default `d = 512` matching `NcmConfig::d_concept`).
//! - `Q4+RHT` applies a deterministic orthogonal transform `U = (1/sqrt(d)) H_d diag(s)` before
//!   group-64 symmetric 4-bit quantization (`272 B/slot` @ `d=512`, cosine `> 0.996`).
//! - Because `U^T U = I`, inner products `<q, c> == <U q, U c>` are evaluated directly in the
//!   RHT domain during retrieval: one FWHT on the query, zero inverse FWHTs on stored slots.
//! - Content hashes (`lc_<24 hex>`) map each slot to deterministic synthetic `u32` token IDs
//!   in `0x8000_0000..=0xFFFF_FFFF` (disjoint from Qwen4 vocab `0..248,320`) so RadixAttention
//!   prefix caches hit across multi-turn chats without float-ULP jitter.
use anyhow::{Context, Result, bail, ensure};
use base64::Engine as _;
use half::{bf16, f16};
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub const CLIPBOARD_WIRE_VERSION: u32 = 1;
/// Portable multi-turn latent scratchpad wire version (`P2_LATENT_TREE_JEPA_RFC.md` §2.2 / §8.1).
pub const SCRATCHPAD_WIRE_VERSION: &str = "zlc1_scratchpad_v1";
pub const DEFAULT_CONCEPT_DIM: usize = 512;

pub const Q4_GROUP_SIZE: usize = 64;
/// Synthetic Radix cache key namespace for latent clipboard slots (disjoint from Qwen4 vocab).
pub const LATENT_RADIX_TOKEN_BASE: u32 = 0x8000_0000;
/// Fixed SplitMix64 seed ("HUA35BLC") for deterministic Rademacher signs (shared with Python codec).
pub const RHT_SEED: u64 = 0x4855_4133_3542_4C43;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClipboardFormat {
    /// 4-bit symmetric group-64 quantization in the orthonormal Rademacher-Hadamard domain (`272 B/slot` @ `d=512`).
    Q4rht,
    /// Per-slot FP16-scaled symmetric INT8 on the unit sphere (`514 B/slot` @ `d=512`).
    Int8,
    /// Unit-normalized IEEE BF16 (`1024 B/slot` @ `d=512`).
    Bf16,
}

impl ClipboardFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Q4rht => "q4rht",
            Self::Int8 => "int8",
            Self::Bf16 => "bf16",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "q4rht" | "q4_rht" => Ok(Self::Q4rht),
            "int8" | "q8" => Ok(Self::Int8),
            "bf16" => Ok(Self::Bf16),
            other => bail!("unsupported clipboard format {other:?}; expected q4rht, int8, or bf16"),
        }
    }

    /// Exact byte stride of a single slot for `dim`.
    pub fn slot_bytes(self, dim: usize) -> Result<usize> {
        validate_dim(self, dim)?;
        Ok(match self {
            Self::Q4rht => (dim / Q4_GROUP_SIZE) * 2 + dim / 2,
            Self::Int8 => 2 + dim,
            Self::Bf16 => dim * 2,
        })
    }
}

pub fn validate_dim(fmt: ClipboardFormat, dim: usize) -> Result<()> {
    ensure!(dim > 0 && dim <= 8192, "clipboard dim={dim} out of range 1..=8192");
    if fmt == ClipboardFormat::Q4rht {
        ensure!(
            dim.is_power_of_two() && dim >= Q4_GROUP_SIZE,
            "q4rht requires power-of-two dim >= {Q4_GROUP_SIZE}, got {dim}"
        );
    }
    Ok(())
}

fn default_verifier_confidence() -> f32 {
    1.0
}

fn is_default_verifier_confidence(v: &f32) -> bool {
    (*v - 1.0).abs() <= 1e-7
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

fn is_zero_i8(v: &i8) -> bool {
    *v == 0
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

/// Accept JSON string, integer, or null for `repo_state_hash` (1:1 parity with Python `str | int | None`).
fn deserialize_opt_string_or_int<'de, D>(deserializer: D) -> std::result::Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let val = Option::<serde_json::Value>::deserialize(deserializer)?;
    match val {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(serde_json::Value::String(s)) => {
            if s.is_empty() { Ok(None) } else { Ok(Some(s)) }
        }
        Some(serde_json::Value::Number(n)) => Ok(Some(n.to_string())),
        Some(other) => Err(serde::de::Error::custom(format!(
            "repo_state_hash must be string, integer, or null, got {other}"
        ))),
    }
}

/// Optional MemTrace (`arXiv:2610.04838`) + MemGuard (`arXiv:2608.21867`) provenance and
/// persisted verifier metadata attached to a `ZLC1` clipboard entry.
///
/// Mirrors `hua35b/scripts/v2_latent/latent_tree_jepa.py::ZLC1ClipboardItem`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipboardProvenance {
    #[serde(default, deserialize_with = "deserialize_opt_string_or_int", skip_serializing_if = "Option::is_none")]
    pub repo_state_hash: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entity_keys: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub verifier_reward: f32,
    #[serde(default = "default_verifier_confidence", skip_serializing_if = "is_default_verifier_confidence")]
    pub verifier_confidence: f32,
    /// `+1` verified pass, `0` neutral/legacy, `-1` verified failure guard (`S^-`).
    #[serde(default, skip_serializing_if = "is_zero_i8")]
    pub verifier_label: i8,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub verified_step: u32,
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub reuse_wins: u32,
}

impl Default for ClipboardProvenance {
    fn default() -> Self {
        Self {
            repo_state_hash: None,
            entity_keys: Vec::new(),
            superseded_by: None,
            verifier_reward: 0.0,
            verifier_confidence: 1.0,
            verifier_label: 0,
            verified_step: 0,
            reuse_wins: 0,
        }
    }
}

/// Versioned wire envelope exchanged between `zinfer` and clients.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClipboardBlob {
    pub v: u32,
    pub id: String,
    pub space_id: String,
    pub fmt: ClipboardFormat,
    pub dim: usize,
    pub n_slots: usize,
    /// Base64-encoded deterministic quantized bytes (omitted when handle-only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub gloss: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub symbols: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    /// MemTrace (`arXiv:2610.04838`): repo/environment state hash at write time.
    #[serde(default, deserialize_with = "deserialize_opt_string_or_int", skip_serializing_if = "Option::is_none")]
    pub repo_state_hash: Option<String>,
    /// MemTrace: workspace entity keys (files, symbols, tests) linked to this memory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub entity_keys: Vec<String>,
    /// MemTrace: ID of a newer entry that invalidates/supersedes this memory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    /// MemGuard (`arXiv:2608.21867`): scalar verifier reward `R_m`.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub verifier_reward: f32,
    /// MemGuard: verifier confidence `c_m in [0, 1]` (defaults to `1.0`).
    #[serde(default = "default_verifier_confidence", skip_serializing_if = "is_default_verifier_confidence")]
    pub verifier_confidence: f32,
    /// MemGuard: `+1` verified pass, `0` neutral/legacy, `-1` verified failure guard (`S^-`).
    #[serde(default, skip_serializing_if = "is_zero_i8")]
    pub verifier_label: i8,
    /// MemGuard: logical step when verification occurred.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub verified_step: u32,
    /// MemGuard: verified downstream reuse win count `nu_m`.
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub reuse_wins: u32,
}

/// Decoded binary clipboard payload ready for storage, retrieval, or `mm_embeds` projection.
#[derive(Debug, Clone, PartialEq)]
pub struct ClipboardEntry {
    pub id: String,
    pub session_id: String,
    pub space_id: String,
    pub fmt: ClipboardFormat,
    pub dim: usize,
    pub n_slots: usize,
    pub data: Vec<u8>,
    pub gloss: String,
    pub tags: Vec<String>,
    pub symbols: Vec<String>,
    pub created_at: f64,
    // MemTrace (arXiv:2610.04838) optional provenance fields
    pub repo_state_hash: Option<String>,
    pub entity_keys: Vec<String>,
    pub superseded_by: Option<String>,
    // MemGuard (arXiv:2608.21867) persisted verifier descriptor d_m = (R_m, c_m, ell_m, nu_m)
    pub verifier_reward: f32,
    pub verifier_confidence: f32,
    pub verifier_label: i8,
    pub verified_step: u32,
    pub reuse_wins: u32,
}

impl ClipboardEntry {
    /// Construct a `ClipboardEntry` with legacy MemTrace/MemGuard defaults (`label=0`, `conf=1.0`).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        id: String,
        session_id: String,
        space_id: String,
        fmt: ClipboardFormat,
        dim: usize,
        n_slots: usize,
        data: Vec<u8>,
        gloss: String,
        tags: Vec<String>,
        symbols: Vec<String>,
        created_at: f64,
    ) -> Self {
        Self {
            id,
            session_id,
            space_id,
            fmt,
            dim,
            n_slots,
            data,
            gloss,
            tags,
            symbols,
            created_at,
            repo_state_hash: None,
            entity_keys: Vec::new(),
            superseded_by: None,
            verifier_reward: 0.0,
            verifier_confidence: 1.0,
            verifier_label: 0,
            verified_step: 0,
            reuse_wins: 0,
        }
    }

    pub fn with_provenance(mut self, meta: &ClipboardProvenance) -> Self {
        self.repo_state_hash = meta.repo_state_hash.clone();
        self.entity_keys = meta.entity_keys.clone();
        self.superseded_by = meta.superseded_by.clone();
        self.verifier_reward = meta.verifier_reward;
        self.verifier_confidence = meta.verifier_confidence;
        self.verifier_label = meta.verifier_label;
        self.verified_step = meta.verified_step;
        self.reuse_wins = meta.reuse_wins;
        self
    }

    /// Deterministic synthetic Radix cache keys for every slot in this clipboard entry.
    pub fn radix_slot_ids(&self) -> Vec<u32> {
        radix_slot_token_ids(&self.space_id, &self.id, self.n_slots)
    }

    pub fn is_failure_guard(&self) -> bool {
        self.verifier_label < 0
    }

    /// MemTrace (`arXiv:2610.04838`, Eq. 2): `aligned(m, s_t)` checks repo-state hash match and
    /// entity-key validity (no overlap with invalidated keys; overlap with required keys when bound).
    pub fn is_aligned(
        &self,
        current_repo_state_hash: Option<&str>,
        invalidated_entity_keys: &[&str],
        required_entity_keys: &[&str],
        allow_unbound_legacy: bool,
    ) -> bool {
        if let Some(cur) = current_repo_state_hash {
            match self.repo_state_hash.as_deref() {
                None => {
                    if !allow_unbound_legacy {
                        return false;
                    }
                }
                Some(h) if h != cur => return false,
                Some(_) => {}
            }
        }
        if !invalidated_entity_keys.is_empty() && !self.entity_keys.is_empty() {
            if self.entity_keys.iter().any(|k| invalidated_entity_keys.iter().any(|inv| inv == k)) {
                return false;
            }
        }
        if !required_entity_keys.is_empty() && !self.entity_keys.is_empty() {
            if !self.entity_keys.iter().any(|k| required_entity_keys.iter().any(|req| req == k)) {
                return false;
            }
        }
        true
    }

    /// MemTrace (`arXiv:2610.04838`, Eq. 2): `superseded(m)`.
    pub fn is_superseded(&self, superseded_ids: Option<&std::collections::HashSet<String>>) -> bool {
        if self.superseded_by.is_some() {
            return true;
        }
        superseded_ids.is_some_and(|set| set.contains(&self.id))
    }

    /// MemTrace (`arXiv:2610.04838`, Eq. 2): `applies(m, s_t) <=> aligned(m, s_t) AND NOT superseded(m)`.
    pub fn applies(
        &self,
        current_repo_state_hash: Option<&str>,
        invalidated_entity_keys: &[&str],
        required_entity_keys: &[&str],
        superseded_ids: Option<&std::collections::HashSet<String>>,
        allow_unbound_legacy: bool,
    ) -> bool {
        !self.is_superseded(superseded_ids)
            && self.is_aligned(
                current_repo_state_hash,
                invalidated_entity_keys,
                required_entity_keys,
                allow_unbound_legacy,
            )
    }

    pub fn to_wire(&self, include_data: bool) -> ClipboardBlob {
        ClipboardBlob {
            v: CLIPBOARD_WIRE_VERSION,
            id: self.id.clone(),
            space_id: self.space_id.clone(),
            fmt: self.fmt,
            dim: self.dim,
            n_slots: self.n_slots,
            data: include_data.then(|| base64::engine::general_purpose::STANDARD.encode(&self.data)),
            gloss: self.gloss.clone(),
            tags: self.tags.clone(),
            symbols: self.symbols.clone(),
            session_id: (!self.session_id.is_empty()).then(|| self.session_id.clone()),
            repo_state_hash: self.repo_state_hash.clone(),
            entity_keys: self.entity_keys.clone(),
            superseded_by: self.superseded_by.clone(),
            verifier_reward: self.verifier_reward,
            verifier_confidence: self.verifier_confidence,
            verifier_label: self.verifier_label,
            verified_step: self.verified_step,
            reuse_wins: self.reuse_wins,
        }
    }
}

#[inline]
fn sigmoid_clamped(x: f32) -> f32 {
    let xc = x.clamp(-20.0, 20.0);
    1.0 / (1.0 + (-xc).exp())
}

/// MemGuard (`arXiv:2608.21867`, Eq. 3): positive guidance score `S^+(m | q)`.
///
/// Exact mirror of `hua35b/scripts/v2_latent/latent_tree_jepa.py::memguard_score_positive`:
///   `S^+(m | q) = 0.50*r + 0.25*q + 0.15*p + 0.05*b_rec + 0.05*b_use - 0.10*h_stale - 0.15*h_ver`
/// Returns `f32::NEG_INFINITY` for failure-guard entries (`verifier_label < 0`), unaligned entries,
/// or superseded entries.
pub fn memguard_score_positive(
    entry: &ClipboardEntry,
    cosine: f32,
    current_step: Option<u32>,
    aligned: bool,
    recency_tau: f32,
) -> f32 {
    if entry.verifier_label < 0 || !aligned || entry.is_superseded(None) {
        return f32::NEG_INFINITY;
    }
    let r = cosine.clamp(0.0, 1.0);
    let conf = entry.verifier_confidence.clamp(0.0, 1.0);
    let q = if entry.verifier_label > 0 {
        sigmoid_clamped(entry.verifier_reward) * conf
    } else {
        0.5 * conf
    };
    let p = 1.0_f32;
    let (b_rec, h_stale) = match current_step {
        Some(step) => {
            let age = step.saturating_sub(entry.verified_step) as f32;
            let rec = (-age / recency_tau.max(1.0)).exp();
            (rec, 1.0 - rec)
        }
        None => (1.0, 0.0),
    };
    let b_use = (0.25 * (entry.reuse_wins as f32)).tanh();
    let h_ver = 1.0 - conf;
    0.50 * r + 0.25 * q + 0.15 * p + 0.05 * b_rec + 0.05 * b_use - 0.10 * h_stale - 0.15 * h_ver
}

/// MemGuard (`arXiv:2608.21867`, Eq. 4): negative failure-guard score `S^-(m | q)`.
///
/// Exact mirror of `hua35b/scripts/v2_latent/latent_tree_jepa.py::memguard_score_failure_guard`:
///   `S^-(m | q) = 0.55*r + 0.35*s_fail + 0.10*b_rec - 0.15*h_ovr`
/// Returns `f32::NEG_INFINITY` for non-failure entries (`verifier_label >= 0`), unaligned entries,
/// or superseded entries.
pub fn memguard_score_failure_guard(
    entry: &ClipboardEntry,
    cosine: f32,
    current_step: Option<u32>,
    aligned: bool,
    recency_tau: f32,
) -> f32 {
    if entry.verifier_label >= 0 || !aligned || entry.is_superseded(None) {
        return f32::NEG_INFINITY;
    }
    let r = cosine.clamp(0.0, 1.0);
    let conf = entry.verifier_confidence.clamp(0.0, 1.0);
    let s_fail = conf * sigmoid_clamped(-entry.verifier_reward);
    let b_rec = match current_step {
        Some(step) => {
            let age = step.saturating_sub(entry.verified_step) as f32;
            (-age / recency_tau.max(1.0)).exp()
        }
        None => 1.0,
    };
    let h_ovr = if entry.entity_keys.len() > 8 {
        ((entry.entity_keys.len() - 8) as f32 / 8.0).min(1.0)
    } else {
        0.0
    };
    0.55 * r + 0.35 * s_fail + 0.10 * b_rec - 0.15 * h_ovr
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClipboardSearchHit {
    pub id: String,
    pub session_id: String,
    pub space_id: String,
    pub fmt: ClipboardFormat,
    pub dim: usize,
    pub n_slots: usize,
    pub gloss: String,
    pub tags: Vec<String>,
    pub symbols: Vec<String>,
    pub bm25_score: Option<f32>,
    pub latent_cosine: Option<f32>,
    pub fused_score: f32,
    pub radix_slot_ids: Vec<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
}

// ----------------------------------------------------------------------------------------------
// Deterministic Rademacher Walsh-Hadamard Transform (orthogonal, self-matched with Python)
// ----------------------------------------------------------------------------------------------

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub fn rht_sign(idx: usize) -> f32 {
    if (splitmix64(RHT_SEED.wrapping_add(idx as u64)) & 1) == 0 { 1.0 } else { -1.0 }
}

/// In-place orthonormal Fast Walsh-Hadamard Transform (`(1/sqrt(n)) * H_n * x`).
pub fn fwht_orthonormal_inplace(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let a = x[j];
                let b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
    let inv_sqrt = (n as f32).sqrt().recip();
    for v in x.iter_mut() {
        *v *= inv_sqrt;
    }
}

/// Forward orthogonal RHT: `y = (1/sqrt(d)) H_d (s * x)`.
pub fn rht_forward_inplace(x: &mut [f32]) {
    for (i, v) in x.iter_mut().enumerate() {
        *v *= rht_sign(i);
    }
    fwht_orthonormal_inplace(x);
}

/// Inverse orthogonal RHT: `x = s * ((1/sqrt(d)) H_d y)`.
pub fn rht_inverse_inplace(y: &mut [f32]) {
    fwht_orthonormal_inplace(y);
    for (i, v) in y.iter_mut().enumerate() {
        *v *= rht_sign(i);
    }
}

pub fn l2_normalize_into(src: &[f32], dst: &mut [f32]) -> Result<()> {
    ensure!(src.len() == dst.len(), "dimension mismatch: {} vs {}", src.len(), dst.len());
    let mut norm_sq = 0.0_f64;
    for &v in src {
        ensure!(v.is_finite(), "clipboard vector contains non-finite value");
        norm_sq += f64::from(v) * f64::from(v);
    }
    let norm = norm_sq.sqrt();
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = s * inv;
        }
    } else {
        dst.fill(0.0);
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------
// Encode / Decode
// ----------------------------------------------------------------------------------------------

/// Encode `n_slots` contiguous `dim`-d vectors (`vectors.len() == n_slots * dim`) into `fmt`.
pub fn encode_slots(vectors: &[f32], dim: usize, fmt: ClipboardFormat) -> Result<Vec<u8>> {
    validate_dim(fmt, dim)?;
    ensure!(vectors.len().is_multiple_of(dim), "vectors.len()={} not divisible by dim={dim}", vectors.len());
    let n_slots = vectors.len() / dim;
    ensure!(n_slots > 0, "clipboard requires at least 1 slot");
    let stride = fmt.slot_bytes(dim)?;
    let mut out = Vec::with_capacity(n_slots * stride);
    let mut buf = vec![0.0_f32; dim];

    for s in 0..n_slots {
        let src = &vectors[s * dim..(s + 1) * dim];
        l2_normalize_into(src, &mut buf)?;
        match fmt {
            ClipboardFormat::Q4rht => {
                rht_forward_inplace(&mut buf);
                let n_groups = dim / Q4_GROUP_SIZE;
                let scale_base = out.len();
                out.resize(scale_base + stride, 0);
                let (scales_bytes, nibbles) = out[scale_base..].split_at_mut(n_groups * 2);
                for g in 0..n_groups {
                    let grp = &buf[g * Q4_GROUP_SIZE..(g + 1) * Q4_GROUP_SIZE];
                    let amax = grp.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                    let scale_f16 = f16::from_f32(amax / 7.0);
                    scales_bytes[g * 2..g * 2 + 2].copy_from_slice(&scale_f16.to_le_bytes());
                    let scale = scale_f16.to_f32();
                    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    let nib_off = g * (Q4_GROUP_SIZE / 2);
                    for p in 0..(Q4_GROUP_SIZE / 2) {
                        let q0 = (grp[p * 2] * inv).round().clamp(-7.0, 7.0) as i8;
                        let q1 = (grp[p * 2 + 1] * inv).round().clamp(-7.0, 7.0) as i8;
                        nibbles[nib_off + p] = ((q0 + 8) as u8) | (((q1 + 8) as u8) << 4);
                    }
                }
            }
            ClipboardFormat::Int8 => {
                let amax = buf.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
                let scale_f16 = f16::from_f32(amax / 127.0);
                out.extend_from_slice(&scale_f16.to_le_bytes());
                let scale = scale_f16.to_f32();
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                for &v in &buf {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
            ClipboardFormat::Bf16 => {
                for &v in &buf {
                    out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}

/// Decode `n_slots` quantized clipboard slots back into unit-sphere `f32` vectors (`[n_slots * dim]`).
pub fn decode_slots(data: &[u8], dim: usize, n_slots: usize, fmt: ClipboardFormat) -> Result<Vec<f32>> {
    validate_dim(fmt, dim)?;
    ensure!(n_slots > 0, "n_slots must be > 0");
    let stride = fmt.slot_bytes(dim)?;
    ensure!(
        data.len() == n_slots * stride,
        "clipboard payload length {} != expected {} ({n_slots} slots * {stride} bytes)",
        data.len(),
        n_slots * stride
    );
    let mut out = vec![0.0_f32; n_slots * dim];
    for s in 0..n_slots {
        let raw = &data[s * stride..(s + 1) * stride];
        let dst = &mut out[s * dim..(s + 1) * dim];
        match fmt {
            ClipboardFormat::Q4rht => {
                let n_groups = dim / Q4_GROUP_SIZE;
                let (scales_bytes, nibbles) = raw.split_at(n_groups * 2);
                for g in 0..n_groups {
                    let scale = f16::from_le_bytes([scales_bytes[g * 2], scales_bytes[g * 2 + 1]]).to_f32();
                    let nib_off = g * (Q4_GROUP_SIZE / 2);
                    let grp = &mut dst[g * Q4_GROUP_SIZE..(g + 1) * Q4_GROUP_SIZE];
                    for p in 0..(Q4_GROUP_SIZE / 2) {
                        let byte = nibbles[nib_off + p];
                        let q0 = ((byte & 0x0F) as i32) - 8;
                        let q1 = (((byte >> 4) & 0x0F) as i32) - 8;
                        grp[p * 2] = (q0 as f32) * scale;
                        grp[p * 2 + 1] = (q1 as f32) * scale;
                    }
                }
                rht_inverse_inplace(dst);
            }
            ClipboardFormat::Int8 => {
                let scale = f16::from_le_bytes([raw[0], raw[1]]).to_f32();
                for (d, &b) in dst.iter_mut().zip(&raw[2..]) {
                    *d = ((b as i8) as f32) * scale;
                }
            }
            ClipboardFormat::Bf16 => {
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = bf16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]).to_f32();
                }
            }
        }
    }
    Ok(out)
}

/// Pre-prepared unit-sphere query vector for fast zero-allocation clipboard scanning.
/// Holds both the original unit vector (for `Int8`/`Bf16`) and its orthogonal RHT image (for `Q4rht`).
pub struct PreparedLatentQuery {
    pub dim: usize,
    pub unit: Vec<f32>,
    pub rht: Option<Vec<f32>>,
}

impl PreparedLatentQuery {
    pub fn new(query: &[f32]) -> Result<Self> {
        let dim = query.len();
        ensure!(dim > 0 && dim <= 8192, "query dim={dim} out of range 1..=8192");
        let mut unit = vec![0.0_f32; dim];
        l2_normalize_into(query, &mut unit)?;
        let rht = if dim.is_power_of_two() && dim >= Q4_GROUP_SIZE {
            let mut r = unit.clone();
            rht_forward_inplace(&mut r);
            Some(r)
        } else {
            None
        };
        Ok(Self { dim, unit, rht })
    }

    /// MaxSim cosine similarity across all `n_slots` in `data` (zero heap allocation, zero iFWHT for `Q4rht`).
    pub fn max_cosine(&self, data: &[u8], dim: usize, n_slots: usize, fmt: ClipboardFormat) -> Result<f32> {
        ensure!(dim == self.dim, "query dim {} != entry dim {dim}", self.dim);
        let stride = fmt.slot_bytes(dim)?;
        ensure!(data.len() == n_slots * stride, "corrupt clipboard blob length");
        let mut best = f32::NEG_INFINITY;
        for s in 0..n_slots {
            let raw = &data[s * stride..(s + 1) * stride];
            let dot = match fmt {
                ClipboardFormat::Q4rht => {
                    let q = self.rht.as_ref().context("query dim incompatible with q4rht")?;
                    let n_groups = dim / Q4_GROUP_SIZE;
                    let (scales_bytes, nibbles) = raw.split_at(n_groups * 2);
                    let mut total = 0.0_f32;
                    for g in 0..n_groups {
                        let scale = f16::from_le_bytes([scales_bytes[g * 2], scales_bytes[g * 2 + 1]]).to_f32();
                        let nib_off = g * (Q4_GROUP_SIZE / 2);
                        let q_grp = &q[g * Q4_GROUP_SIZE..(g + 1) * Q4_GROUP_SIZE];
                        let mut acc = 0.0_f32;
                        for p in 0..(Q4_GROUP_SIZE / 2) {
                            let byte = nibbles[nib_off + p];
                            let q0 = ((byte & 0x0F) as i32) - 8;
                            let q1 = (((byte >> 4) & 0x0F) as i32) - 8;
                            acc += q_grp[p * 2] * (q0 as f32) + q_grp[p * 2 + 1] * (q1 as f32);
                        }
                        total += acc * scale;
                    }
                    total
                }
                ClipboardFormat::Int8 => {
                    let scale = f16::from_le_bytes([raw[0], raw[1]]).to_f32();
                    let mut acc = 0.0_f32;
                    for (&qv, &b) in self.unit.iter().zip(&raw[2..]) {
                        acc += qv * ((b as i8) as f32);
                    }
                    acc * scale
                }
                ClipboardFormat::Bf16 => {
                    let mut acc = 0.0_f32;
                    for (i, &qv) in self.unit.iter().enumerate() {
                        let v = bf16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]).to_f32();
                        acc += qv * v;
                    }
                    acc
                }
            };
            if dot > best {
                best = dot;
            }
        }
        Ok(best.clamp(-1.0, 1.0))
    }
}

// ----------------------------------------------------------------------------------------------
// Content-addressed IDs, Radix synthetic slot tokens, & Hybrid BM25 + Latent RRF fusion
// ----------------------------------------------------------------------------------------------

/// Compute deterministic `lc_<24 hex>` handle from `(space_id, fmt, dim, n_slots, raw_bytes)`.
pub fn content_address(space_id: &str, fmt: ClipboardFormat, dim: usize, n_slots: usize, raw: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(b"ZLC1");
    h.update(space_id.as_bytes());
    h.update(&[0u8]);
    h.update(fmt.as_str().as_bytes());
    h.update(&[0u8]);
    h.update(&(dim as u32).to_le_bytes());
    h.update(&(n_slots as u32).to_le_bytes());
    h.update(raw);
    let digest = h.finalize();
    let mut id = String::with_capacity(3 + 24);
    id.push_str("lc_");
    for &b in &digest[..12] {
        use std::fmt::Write;
        let _ = write!(&mut id, "{b:02x}");
    }
    id
}

/// Deterministic synthetic `u32` token IDs in `0x8000_0000..=0xFFFF_FFFF` for RadixAttention prefix matching.
pub fn radix_slot_token_ids(space_id: &str, blob_id: &str, n_slots: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(n_slots);
    for slot in 0..n_slots {
        let mut h = Sha256::new();
        h.update(b"ZLC1_SLOT");
        h.update(space_id.as_bytes());
        h.update(&[0u8]);
        h.update(blob_id.as_bytes());
        h.update(&(slot as u32).to_le_bytes());
        let d = h.finalize();
        let low31 = u32::from_le_bytes([d[0], d[1], d[2], d[3]]) & 0x7FFF_FFFF;
        ids.push(LATENT_RADIX_TOKEN_BASE | low31);
    }
    ids
}

/// Sanitize a free-text query for SQLite FTS5 `MATCH` (preserves code symbols, paths, and flags;
/// never throws FTS5 syntax errors on quotes, operators, or punctuation).
pub fn sanitize_fts5_query(query: &str) -> Option<String> {
    let mut terms = Vec::new();
    for raw in query.split_whitespace() {
        let cleaned: String = raw
            .chars()
            .filter(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '/' | ':' | '-'))
            .collect();
        let trimmed = cleaned.trim_matches(|c: char| matches!(c, '-' | ':' | '.'));
        if !trimmed.is_empty() {
            let escaped = trimmed.replace('"', "\"\"");
            terms.push(format!("\"{escaped}\""));
        }
    }
    if terms.is_empty() { None } else { Some(terms.join(" OR ")) }
}

/// Fuse BM25 lexical rankings (`(id, positive_bm25_score)` sorted best-first) and latent cosine
/// rankings (`(id, cosine_sim)` sorted best-first) using weighted Reciprocal Rank Fusion.
pub fn fuse_bm25_and_latent(
    bm25_ranked: &[(String, f32)],
    latent_ranked: &[(String, f32)],
    bm25_weight: f32,
    latent_weight: f32,
    rrf_k: f32,
) -> Vec<(String, Option<f32>, Option<f32>, f32)> {
    let k = rrf_k.max(1.0);
    let mut acc: HashMap<&str, (Option<f32>, Option<f32>, f32)> = HashMap::new();
    for (rank, (id, score)) in bm25_ranked.iter().enumerate() {
        let e = acc.entry(id.as_str()).or_insert((None, None, 0.0));
        e.0 = Some(*score);
        e.2 += bm25_weight / (k + (rank as f32) + 1.0);
    }
    for (rank, (id, cos)) in latent_ranked.iter().enumerate() {
        let e = acc.entry(id.as_str()).or_insert((None, None, 0.0));
        e.1 = Some(*cos);
        // Tiny cosine tie-break inside RRF preserves ordering when ranks match across single-channel queries.
        e.2 += latent_weight / (k + (rank as f32) + 1.0) + 1e-4 * latent_weight * cos.max(0.0);
    }
    let mut out: Vec<_> = acc.into_iter().map(|(id, (b, l, f))| (id.to_string(), b, l, f)).collect();
    out.sort_by(|a, b| b.3.total_cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
    out
}

// ----------------------------------------------------------------------------------------------
// CPU SwiGLU ClipboardProjector (`d_concept -> d_mid -> d_model` BF16) + MultimodalInputs injection
// ----------------------------------------------------------------------------------------------

/// Lightweight CPU-resident projector (~12.6 MB @ 512->1024->2048) that decodes `ZLC1` concept
/// vectors into trunk-space BF16 embeddings (`target_rms`-matched to `embed_tokens`) for zero-VRAM
/// `MultimodalInputs` (`mm_embeds`) injection.
#[derive(Debug, Clone)]
pub struct ClipboardProjector {
    pub space_id: String,
    pub d_concept: usize,
    pub d_mid: usize,
    pub d_model: usize,
    pub target_rms: f32,
    pub rms_eps: f32,
    /// Row-major `[d_mid, d_concept]`.
    w_gate: Vec<f32>,
    /// Row-major `[d_mid, d_concept]`.
    w_up: Vec<f32>,
    /// Row-major `[d_model, d_mid]`.
    w_down: Vec<f32>,
}

fn read_st_f32(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let t = st.tensor(name).with_context(|| format!("missing tensor {name:?} in clipboard sidecar"))?;
    ensure!(t.shape() == expected_shape, "tensor {name:?} shape {:?} != expected {expected_shape:?}", t.shape());
    let raw = t.data();
    let n: usize = expected_shape.iter().product();
    let mut out = Vec::with_capacity(n);
    match t.dtype() {
        Dtype::F32 => {
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        Dtype::BF16 => {
            for c in raw.chunks_exact(2) {
                out.push(bf16::from_le_bytes([c[0], c[1]]).to_f32());
            }
        }
        Dtype::F16 => {
            for c in raw.chunks_exact(2) {
                out.push(f16::from_le_bytes([c[0], c[1]]).to_f32());
            }
        }
        other => bail!("unsupported dtype {other:?} for clipboard tensor {name:?}"),
    }
    Ok(out)
}

impl ClipboardProjector {
    #[allow(clippy::too_many_arguments)]
    pub fn from_weights(
        space_id: impl Into<String>,
        d_concept: usize,
        d_mid: usize,
        d_model: usize,
        target_rms: f32,
        w_gate: Vec<f32>,
        w_up: Vec<f32>,
        w_down: Vec<f32>,
    ) -> Result<Self> {
        ensure!(w_gate.len() == d_mid * d_concept, "w_gate len mismatch");
        ensure!(w_up.len() == d_mid * d_concept, "w_up len mismatch");
        ensure!(w_down.len() == d_model * d_mid, "w_down len mismatch");
        ensure!(target_rms.is_finite() && target_rms > 0.0, "target_rms must be finite positive");
        Ok(Self {
            space_id: space_id.into(),
            d_concept,
            d_mid,
            d_model,
            target_rms,
            rms_eps: 1e-6,
            w_gate,
            w_up,
            w_down,
        })
    }

    /// Load from a `.safetensors` clipboard sidecar (or compatible NCM sidecar with `projector.net.*`).
    pub fn load_safetensors(path: &Path, space_id_override: Option<&str>) -> Result<Self> {
        let bytes = fs::read(path).with_context(|| format!("reading clipboard sidecar {}", path.display()))?;
        let st = SafeTensors::deserialize(&bytes).with_context(|| format!("parsing safetensors {}", path.display()))?;
        let gate_view = st.tensor("projector.net.w_gate.weight").context("missing projector.net.w_gate.weight")?;
        let down_view = st.tensor("projector.net.w_down.weight").context("missing projector.net.w_down.weight")?;
        ensure!(gate_view.shape().len() == 2 && down_view.shape().len() == 2, "projector weights must be 2D");
        let (d_mid, d_concept) = (gate_view.shape()[0], gate_view.shape()[1]);
        let (d_model, d_mid2) = (down_view.shape()[0], down_view.shape()[1]);
        ensure!(d_mid == d_mid2, "projector w_gate/w_down inner dim mismatch: {d_mid} vs {d_mid2}");
        let w_gate = read_st_f32(&st, "projector.net.w_gate.weight", &[d_mid, d_concept])?;
        let w_up = read_st_f32(&st, "projector.net.w_up.weight", &[d_mid, d_concept])?;
        let w_down = read_st_f32(&st, "projector.net.w_down.weight", &[d_model, d_mid])?;
        let target_rms = st
            .tensor("projector.target_rms")
            .ok()
            .and_then(|t| {
                let shape = t.shape();
                if shape == &[1] || shape.is_empty() {
                    read_st_f32(&st, "projector.target_rms", shape).ok().and_then(|v| v.first().copied())
                } else {
                    None
                }
            })
            .unwrap_or(0.0125);
        let space_id = space_id_override.map(String::from).unwrap_or_else(|| {
            let mut candidates = vec![path.with_extension("json")];
            if let Ok(canon) = fs::canonicalize(path) {
                let canon_json = canon.with_extension("json");
                if canon_json != candidates[0] {
                    candidates.push(canon_json);
                }
            }
            candidates
                .into_iter()
                .find_map(|cfg_p| {
                    fs::read_to_string(&cfg_p)
                        .ok()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                        .and_then(|v| v.get("space_id").and_then(|x| x.as_str()).map(String::from))
                })
                .unwrap_or_else(|| format!("hua35b-c{d_concept}-s1"))
        });
        Self::from_weights(space_id, d_concept, d_mid, d_model, target_rms, w_gate, w_up, w_down)
    }

    /// Project `n_slots` unit-sphere `d_concept` vectors to RMS-matched `[n_slots * d_model]` BF16 bits.
    pub fn project_slots_bf16(&self, concept_f32: &[f32], n_slots: usize) -> Result<Vec<u16>> {
        ensure!(concept_f32.len() == n_slots * self.d_concept, "concept_f32 len mismatch");
        let mut mid = vec![0.0_f32; self.d_mid];
        let mut hid = vec![0.0_f32; self.d_model];
        let mut out_bf16 = Vec::with_capacity(n_slots * self.d_model);
        for s in 0..n_slots {
            let x = &concept_f32[s * self.d_concept..(s + 1) * self.d_concept];
            for i in 0..self.d_mid {
                let row_g = &self.w_gate[i * self.d_concept..(i + 1) * self.d_concept];
                let row_u = &self.w_up[i * self.d_concept..(i + 1) * self.d_concept];
                let mut g = 0.0_f32;
                let mut u = 0.0_f32;
                for j in 0..self.d_concept {
                    let xv = x[j];
                    g += row_g[j] * xv;
                    u += row_u[j] * xv;
                }
                let silu_g = g / (1.0 + (-g).exp());
                mid[i] = silu_g * u;
            }
            let mut sum_sq = 0.0_f64;
            for o in 0..self.d_model {
                let row_d = &self.w_down[o * self.d_mid..(o + 1) * self.d_mid];
                let mut acc = 0.0_f32;
                for j in 0..self.d_mid {
                    acc += row_d[j] * mid[j];
                }
                hid[o] = acc;
                sum_sq += f64::from(acc) * f64::from(acc);
            }
            let rms = ((sum_sq / self.d_model as f64) + f64::from(self.rms_eps)).sqrt() as f32;
            let scale = self.target_rms / rms;
            for &v in &hid {
                out_bf16.push(bf16::from_f32(v * scale).to_bits());
            }
        }
        Ok(out_bf16)
    }
}

/// Inject content-addressed Latent Clipboard entries into `prompt_ids` as `MultimodalInputs` spans
/// right at `insert_at`, preserving `rope_delta = 0` (full MTP-3 + CUDA-graph decode compatibility)
/// and populating deterministic `cache_key_ids` for RadixAttention KV + GDN checkpoint hits when
/// no non-cacheable image/video/audio media is present.
///
/// Entries whose `space_id != projector.space_id` are safely skipped so checkpoint upgrades never
/// inject rotated vectors into the trunk residual stream.
pub fn inject_clipboard_into_prompt(
    prompt_ids: &[u32],
    existing_mm: Option<super::mm::MultimodalInputs>,
    entries: &[ClipboardEntry],
    projector: &ClipboardProjector,
    insert_at: usize,
) -> Result<(Vec<u32>, Option<super::mm::MultimodalInputs>, usize)> {
    let insert_at = insert_at.min(prompt_ids.len());
    let matching: Vec<&ClipboardEntry> = entries
        .iter()
        .filter(|e| e.space_id == projector.space_id && e.dim == projector.d_concept && e.n_slots > 0)
        .collect();
    if matching.is_empty() {
        return Ok((prompt_ids.to_vec(), existing_mm, 0));
    }

    let mut slot_embeds_bf16 = Vec::new();
    let mut slot_radix_keys = Vec::new();
    let mut total_slots = 0usize;
    for entry in &matching {
        let concept_f32 = decode_slots(&entry.data, entry.dim, entry.n_slots, entry.fmt)?;
        let emb = projector.project_slots_bf16(&concept_f32, entry.n_slots)?;
        slot_embeds_bf16.extend_from_slice(&emb);
        slot_radix_keys.extend(entry.radix_slot_ids());
        total_slots += entry.n_slots;
    }

    let mut new_ids = Vec::with_capacity(prompt_ids.len() + total_slots);
    new_ids.extend_from_slice(&prompt_ids[..insert_at]);
    new_ids.resize(insert_at + total_slots, super::mm::IMAGE_PAD_ID);
    new_ids.extend_from_slice(&prompt_ids[insert_at..]);

    let mm = if let Some(mut prev) = existing_mm {
        ensure!(prev.hidden_size == projector.d_model, "MM hidden_size mismatch with clipboard projector");
        let embed_row_offset = prev.embeds_bf16.len() / prev.hidden_size;
        prev.embeds_bf16.extend_from_slice(&slot_embeds_bf16);
        for sp in &mut prev.spans {
            if sp.tok_start >= insert_at {
                sp.tok_start += total_slots;
            }
        }
        prev.spans.push(super::mm::MmSpan { tok_start: insert_at, len: total_slots, embed_row_offset });
        prev.spans.sort_by_key(|s| s.tok_start);
        let base_pos = if insert_at > 0 { prev.pos_3d[insert_at - 1][0] + 1 } else { 0 };
        let mut new_pos = Vec::with_capacity(new_ids.len());
        new_pos.extend_from_slice(&prev.pos_3d[..insert_at]);
        for k in 0..total_slots {
            let p = base_pos + k as i32;
            new_pos.push([p, p, p]);
        }
        for &[t, h, w] in &prev.pos_3d[insert_at..] {
            let delta = total_slots as i32;
            new_pos.push([t + delta, h + delta, w + delta]);
        }
        prev.pos_3d = new_pos;
        if let Some(prev_keys) = prev.cache_key_ids.as_mut() {
            let mut k = Vec::with_capacity(new_ids.len());
            k.extend_from_slice(&prev_keys[..insert_at]);
            k.extend_from_slice(&slot_radix_keys);
            k.extend_from_slice(&prev_keys[insert_at..]);
            *prev_keys = k;
        }
        prev
    } else {
        let pos_3d: Vec<[i32; 3]> = (0..new_ids.len()).map(|p| [p as i32; 3]).collect();
        let mut cache_keys = Vec::with_capacity(new_ids.len());
        cache_keys.extend_from_slice(&prompt_ids[..insert_at]);
        cache_keys.extend_from_slice(&slot_radix_keys);
        cache_keys.extend_from_slice(&prompt_ids[insert_at..]);
        super::mm::MultimodalInputs {
            hidden_size: projector.d_model,
            pos_3d,
            rope_delta: 0,
            spans: vec![super::mm::MmSpan { tok_start: insert_at, len: total_slots, embed_row_offset: 0 }],
            embeds_bf16: slot_embeds_bf16,
            cache_key_ids: Some(cache_keys),
            vision_frames: 0,
            audio_chunks: 0,
        }
    };
    Ok((new_ids, Some(mm), total_slots))
}

// ----------------------------------------------------------------------------------------------
// Portable Multi-Turn `ZLC1` Latent Scratchpad Wire Format (`P2` zero-`<think>` multi-turn API)
// ----------------------------------------------------------------------------------------------

fn default_scratchpad_version() -> String {
    SCRATCHPAD_WIRE_VERSION.to_string()
}

fn default_scratchpad_encoding() -> String {
    "zlc1_q4_rht_b64".to_string()
}

/// Portable assistant-turn latent scratchpad payload carried in `choices[0].message.latent_scratchpad`
/// and replayed in `messages[].latent_scratchpad` across multi-turn agentic loops.
///
/// Supports both:
/// - **Fast local handle lookup** (`handles: ["lc_..."]` -> O(1) SQLite `Store` hit, zero base64 decode)
/// - **Stateless cross-replica replay** (`latent_scratchpad_embeddings` base64 `ZLC1 Q4+RHT` bytes ->
///   exact bit-identical `content_address` & `radix_slot_token_ids` for 100% Radix KV cache hits).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatentScratchpadWire {
    #[serde(default = "default_scratchpad_version")]
    pub version: String,
    #[serde(default = "default_scratchpad_encoding")]
    pub encoding: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub space_id: Option<String>,
    pub dim: usize,
    pub slots_exported: usize,
    #[serde(default)]
    pub handles: Vec<String>,
    #[serde(default)]
    pub latent_scratchpad_embeddings: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub debug_decoded_steps: Option<Vec<String>>,
}

impl LatentScratchpadWire {
    pub fn encoding_for(fmt: ClipboardFormat) -> &'static str {
        match fmt {
            ClipboardFormat::Q4rht => "zlc1_q4_rht_b64",
            ClipboardFormat::Int8 => "zlc1_int8_b64",
            ClipboardFormat::Bf16 => "zlc1_bf16_b64",
        }
    }

    pub fn format(&self) -> Result<ClipboardFormat> {
        match self.encoding.trim().to_ascii_lowercase().as_str() {
            "zlc1_q4_rht_b64" | "q4_rht_b64" => Ok(ClipboardFormat::Q4rht),
            "zlc1_int8_b64" | "int8_b64" => Ok(ClipboardFormat::Int8),
            "zlc1_bf16_b64" | "bf16_b64" => Ok(ClipboardFormat::Bf16),
            other => ClipboardFormat::parse(other),
        }
    }

    /// Encode contiguous `f32` concept vectors (`n_slots * dim`) into both a portable
    /// `LatentScratchpadWire` and its content-addressed `ClipboardEntry`.
    pub fn from_vectors(
        space_id: impl Into<String>,
        vectors: &[f32],
        dim: usize,
        fmt: ClipboardFormat,
        debug_decoded_steps: Option<Vec<String>>,
    ) -> Result<(Self, ClipboardEntry)> {
        let space_id = space_id.into();
        ensure!(!space_id.is_empty(), "scratchpad space_id must be non-empty");
        let raw = encode_slots(vectors, dim, fmt)?;
        let n_slots = vectors.len() / dim;
        let id = content_address(&space_id, fmt, dim, n_slots, &raw);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&raw);
        let wire = Self {
            version: SCRATCHPAD_WIRE_VERSION.to_string(),
            encoding: Self::encoding_for(fmt).to_string(),
            space_id: Some(space_id.clone()),
            dim,
            slots_exported: n_slots,
            handles: vec![id.clone()],
            latent_scratchpad_embeddings: b64,
            debug_decoded_steps,
        };
        let entry = ClipboardEntry::new(
            id,
            String::new(),
            space_id,
            fmt,
            dim,
            n_slots,
            raw,
            String::new(),
            vec!["latent_scratchpad".into()],
            Vec::new(),
            0.0,
        );
        Ok((wire, entry))
    }

    /// Pack one or more same-space/same-format `ClipboardEntry` blobs into a single portable wire payload.
    pub fn from_entries(entries: &[ClipboardEntry], debug_decoded_steps: Option<Vec<String>>) -> Result<Self> {
        ensure!(!entries.is_empty(), "cannot export empty latent scratchpad");
        let first = &entries[0];
        let mut raw = Vec::new();
        let mut handles = Vec::with_capacity(entries.len());
        let mut total_slots = 0usize;
        for e in entries {
            ensure!(e.space_id == first.space_id, "mixed space_id in latent scratchpad export");
            ensure!(e.fmt == first.fmt && e.dim == first.dim, "mixed format/dim in latent scratchpad export");
            ensure!(e.n_slots > 0, "empty clipboard entry in latent scratchpad export");
            let stride = e.fmt.slot_bytes(e.dim)?;
            ensure!(e.data.len() == e.n_slots * stride, "corrupt entry byte length in latent scratchpad export");
            raw.extend_from_slice(&e.data);
            handles.push(e.id.clone());
            total_slots += e.n_slots;
        }
        let b64 = base64::engine::general_purpose::STANDARD.encode(&raw);
        Ok(Self {
            version: SCRATCHPAD_WIRE_VERSION.to_string(),
            encoding: Self::encoding_for(first.fmt).to_string(),
            space_id: Some(first.space_id.clone()),
            dim: first.dim,
            slots_exported: total_slots,
            handles,
            latent_scratchpad_embeddings: b64,
            debug_decoded_steps,
        })
    }

    /// Statelessly decode `latent_scratchpad_embeddings` base64 bytes into a content-addressed `ClipboardEntry`.
    pub fn decode_stateless(&self, fallback_space_id: &str) -> Result<ClipboardEntry> {
        ensure!(
            self.version == SCRATCHPAD_WIRE_VERSION,
            "unsupported latent_scratchpad version {:?} (expected {:?})",
            self.version,
            SCRATCHPAD_WIRE_VERSION
        );
        let fmt = self.format()?;
        validate_dim(fmt, self.dim)?;
        ensure!(self.slots_exported > 0, "latent_scratchpad slots_exported must be > 0");
        ensure!(
            !self.latent_scratchpad_embeddings.trim().is_empty(),
            "latent_scratchpad_embeddings is empty and handles could not be resolved locally"
        );
        let raw = base64::engine::general_purpose::STANDARD
            .decode(self.latent_scratchpad_embeddings.trim())
            .context("invalid base64 in latent_scratchpad_embeddings")?;
        let stride = fmt.slot_bytes(self.dim)?;
        let expected_len = self.slots_exported * stride;
        ensure!(
            raw.len() == expected_len,
            "latent_scratchpad_embeddings decoded length {} != expected {} ({} slots * {} B)",
            raw.len(),
            expected_len,
            self.slots_exported,
            stride
        );
        let space_id = self
            .space_id
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(fallback_space_id)
            .to_string();
        ensure!(!space_id.is_empty(), "latent_scratchpad requires a non-empty space_id");
        let id = content_address(&space_id, fmt, self.dim, self.slots_exported, &raw);
        Ok(ClipboardEntry::new(
            id,
            String::new(),
            space_id,
            fmt,
            self.dim,
            self.slots_exported,
            raw,
            String::new(),
            vec!["latent_scratchpad".into()],
            Vec::new(),
            0.0,
        ))
    }

    /// Resolve a portable scratchpad payload for multi-turn replay:
    /// 1. Fast path: look up every handle in `self.handles` via `lookup` (0 base64 decode).
    /// 2. Stateless fallback: decode `self.latent_scratchpad_embeddings` when any handle is absent.
    ///
    /// Returns `(entries, used_handle_hit)`.
    pub fn resolve_entries<F>(&self, expected_space_id: &str, mut lookup: F) -> Result<(Vec<ClipboardEntry>, bool)>
    where
        F: FnMut(&str) -> Option<ClipboardEntry>,
    {
        ensure!(
            self.version == SCRATCHPAD_WIRE_VERSION,
            "unsupported latent_scratchpad version {:?} (expected {:?})",
            self.version,
            SCRATCHPAD_WIRE_VERSION
        );
        if let Some(sp) = self.space_id.as_deref().filter(|s| !s.is_empty())
            && !expected_space_id.is_empty()
        {
            ensure!(
                sp == expected_space_id,
                "latent_scratchpad space_id={sp:?} does not match expected {expected_space_id:?}"
            );
        }
        if !self.handles.is_empty() {
            let mut found = Vec::with_capacity(self.handles.len());
            let mut all_hit = true;
            for h in &self.handles {
                if let Some(e) = lookup(h)
                    && (expected_space_id.is_empty() || e.space_id == expected_space_id)
                    && e.dim == self.dim
                {
                    found.push(e);
                } else {
                    all_hit = false;
                    break;
                }
            }
            if all_hit && !found.is_empty() {
                return Ok((found, true));
            }
        }
        let entry = self.decode_stateless(expected_space_id)?;
        Ok((vec![entry], false))
    }
}

// ----------------------------------------------------------------------------------------------
// Mission #11 (11b): P2 Hyperspherical S^{d-1} Geometry + Bounded `LatentClipboardNotepad`
// ----------------------------------------------------------------------------------------------

/// Official Qwen4-35B-A3B `embed_tokens` RMS radius matched by P2 latent replay (`latent_tree_jepa.py`).
pub const P2_TARGET_EMB_RMS: f32 = 0.0125;
pub const P2_RMS_NORM_EPS: f32 = 1e-6;

/// Project a latent vector onto the unit hypersphere `S^{d-1}` (`F.normalize(v, p=2, eps=1e-12)`).
pub fn l2_normalize_sphere(v: &[f32]) -> Result<Vec<f32>> {
    ensure!(!v.is_empty(), "cannot L2-normalize an empty vector onto S^{{d-1}}");
    let mut sum_sq = 0.0_f64;
    for &x in v {
        ensure!(x.is_finite(), "non-finite component in hyperspherical vector");
        sum_sq += f64::from(x) * f64::from(x);
    }
    let denom = sum_sq.sqrt().max(1e-12);
    Ok(v.iter().map(|&x| (f64::from(x) / denom) as f32).collect())
}

/// RMSNorm radius matching (`v / sqrt(mean(v^2) + eps) * target_rms`) matching `ZLC1ReplayProjector`
/// and `PureLatentCoTTransition` (`target_emb_rms = 0.0125`, `eps = 1e-6`).
pub fn rms_radius_match(v: &[f32], target_rms: f32, eps: f32) -> Result<Vec<f32>> {
    ensure!(!v.is_empty(), "cannot RMS-match an empty vector");
    ensure!(target_rms.is_finite() && target_rms > 0.0, "target_rms must be finite and > 0");
    let mut sum_sq = 0.0_f64;
    for &x in v {
        ensure!(x.is_finite(), "non-finite component in RMS radius match");
        sum_sq += f64::from(x) * f64::from(x);
    }
    let rms = ((sum_sq / v.len() as f64) + f64::from(eps.max(0.0))).sqrt();
    let scale = f64::from(target_rms) / rms.max(1e-12);
    Ok(v.iter().map(|&x| (f64::from(x) * scale) as f32).collect())
}

#[derive(Debug, Clone, PartialEq)]
pub struct NotepadRecallHit {
    pub blob_id: String,
    pub cosine: f32,
    pub decoded_slot_cosine: f32,
    pub n_slots: usize,
    pub bytes: usize,
    pub gloss: String,
    pub tags: Vec<String>,
    pub recalled_slot: Vec<f32>,
}

/// MemTrace + MemGuard dual-path recall query options (mirrors `InMemoryZLC1Clipboard.query_dual_memguard`).
#[derive(Debug, Clone)]
pub struct MemGuardQueryOptions<'a> {
    pub top_k_pos: usize,
    pub top_k_guard: usize,
    pub min_cos_pos: f32,
    pub min_cos_guard: f32,
    pub current_repo_state_hash: Option<&'a str>,
    pub invalidated_entity_keys: &'a [&'a str],
    pub required_entity_keys: &'a [&'a str],
    pub superseded_ids: Option<&'a std::collections::HashSet<String>>,
    pub allow_unbound_legacy: bool,
    pub current_step: Option<u32>,
    pub recency_tau_pos: f32,
    pub recency_tau_guard: f32,
    /// When `true`, injects recalled positive (`S^+`) slots into working memory; failure guards
    /// (`S^-`) are strictly isolated and NEVER injected into positive working memory.
    pub inject_positive_into_working: bool,
}

impl Default for MemGuardQueryOptions<'_> {
    fn default() -> Self {
        Self {
            top_k_pos: 2,
            top_k_guard: 2,
            min_cos_pos: 0.25,
            min_cos_guard: 0.30,
            current_repo_state_hash: None,
            invalidated_entity_keys: &[],
            required_entity_keys: &[],
            superseded_ids: None,
            allow_unbound_legacy: true,
            current_step: None,
            recency_tau_pos: 16.0,
            recency_tau_guard: 24.0,
            inject_positive_into_working: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemGuardRecallHit {
    pub hit: NotepadRecallHit,
    pub memguard_score: f32,
    pub verifier_label: i8,
    pub verifier_reward: f32,
    pub verifier_confidence: f32,
    pub verified_step: u32,
    pub reuse_wins: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DualMemGuardRecall {
    /// Verified/neutral positive guidance hits (`S^+`, `verifier_label >= 0`).
    pub positive: Vec<MemGuardRecallHit>,
    /// Verified failure-guard warnings (`S^-`, `verifier_label < 0`, strictly isolated from `positive`).
    pub guards: Vec<MemGuardRecallHit>,
    /// Entries rejected by MemTrace (`!applies`: stale repo hash, invalidated entity key, or superseded).
    pub rejected_stale_or_superseded: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotepadStats {
    pub working_slots_used: usize,
    pub max_working_slots: usize,
    pub clipboard_entries: usize,
    pub exports_count: usize,
    pub retrievals_count: usize,
    pub bytes_exported: usize,
}

/// Bounded `W`-slot hyperspherical `S^{d-1}` latent working memory + `ZLC1` notepad export +
/// zero-iFWHT RHT-domain Self-RAG recall.
///
/// Exact Rust runtime mirror of `hua35b/scripts/v2_latent/latent_tree_jepa.py::LatentClipboardNotepad`.
#[derive(Debug, Clone)]
pub struct LatentClipboardNotepad {
    pub dim: usize,
    pub max_working_slots: usize,
    pub space_id: String,
    working: Vec<Vec<f32>>,
    working_glosses: Vec<String>,
    entries: Vec<ClipboardEntry>,
    exports_count: usize,
    retrievals_count: usize,
    bytes_exported: usize,
}

impl LatentClipboardNotepad {
    pub fn new(dim: usize, max_working_slots: usize, space_id: impl Into<String>) -> Result<Self> {
        validate_dim(ClipboardFormat::Q4rht, dim)?;
        ensure!(max_working_slots >= 2, "max_working_slots must be >= 2, got {max_working_slots}");
        let space_id = space_id.into();
        ensure!(!space_id.is_empty(), "notepad space_id must be non-empty");
        Ok(Self {
            dim,
            max_working_slots,
            space_id,
            working: Vec::with_capacity(max_working_slots),
            working_glosses: Vec::with_capacity(max_working_slots),
            entries: Vec::new(),
            exports_count: 0,
            retrievals_count: 0,
            bytes_exported: 0,
        })
    }

    fn export_slots_with_meta(
        &mut self,
        slots: &[Vec<f32>],
        gloss: String,
        tags: Vec<String>,
        meta: Option<&ClipboardProvenance>,
    ) -> Result<ClipboardEntry> {
        let n_slots = slots.len();
        let mut flat = Vec::with_capacity(n_slots * self.dim);
        for s in slots {
            flat.extend_from_slice(s);
        }
        let raw = encode_slots(&flat, self.dim, ClipboardFormat::Q4rht)?;
        let id = content_address(&self.space_id, ClipboardFormat::Q4rht, self.dim, n_slots, &raw);
        let raw_len = raw.len();
        let mut entry = ClipboardEntry::new(
            id,
            String::new(),
            self.space_id.clone(),
            ClipboardFormat::Q4rht,
            self.dim,
            n_slots,
            raw,
            gloss,
            tags,
            Vec::new(),
            0.0,
        );
        if let Some(m) = meta {
            entry = entry.with_provenance(m);
        }
        self.entries.push(entry.clone());
        self.exports_count += 1;
        self.bytes_exported += raw_len;
        Ok(entry)
    }

    fn export_slots(&mut self, slots: &[Vec<f32>], gloss: String, tags: Vec<String>) -> Result<ClipboardEntry> {
        self.export_slots_with_meta(slots, gloss, tags, None)
    }

    fn mean_anchor(&self, slots: &[Vec<f32>]) -> Result<Vec<f32>> {
        let mut mean = vec![0.0_f32; self.dim];
        let inv = 1.0_f32 / (slots.len().max(1) as f32);
        for s in slots {
            for (m, &v) in mean.iter_mut().zip(s.iter()) {
                *m += v * inv;
            }
        }
        l2_normalize_sphere(&mean)
    }

    /// Push one unit-norm latent thought onto `S^{d-1}`; auto-flush oldest `W - 1` slots to a
    /// `ZLC1` (`272 B/slot` @ `d=512`) notepad entry and keep 1 L2-normalized summary anchor on overflow.
    pub fn push_thought(
        &mut self,
        z_vec: &[f32],
        gloss: &str,
        tags: &[&str],
    ) -> Result<Option<ClipboardEntry>> {
        ensure!(z_vec.len() == self.dim, "thought dim {} != notepad dim {}", z_vec.len(), self.dim);
        let z_u = l2_normalize_sphere(z_vec)?;
        let mut exported = None;
        if self.working.len() >= self.max_working_slots {
            let flush_n = (self.max_working_slots - 1).max(1);
            let to_flush: Vec<Vec<f32>> = self.working[..flush_n].to_vec();
            let auto_gloss = if !gloss.is_empty() {
                gloss.to_string()
            } else {
                let joined: String = self.working_glosses[..flush_n]
                    .iter()
                    .filter(|g| !g.is_empty())
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("; ");
                if joined.is_empty() {
                    format!("auto_flush_{}", self.exports_count + 1)
                } else {
                    joined.chars().take(160).collect()
                }
            };
            let flush_tags = if tags.is_empty() {
                vec!["auto_overflow".to_string()]
            } else {
                tags.iter().map(|s| (*s).to_string()).collect()
            };
            let item = self.export_slots(&to_flush, auto_gloss, flush_tags)?;
            let anchor = self.mean_anchor(&to_flush)?;
            let mut next_working = Vec::with_capacity(self.max_working_slots);
            next_working.push(anchor);
            next_working.extend_from_slice(&self.working[flush_n..]);
            let mut next_glosses = Vec::with_capacity(self.max_working_slots);
            next_glosses.push(format!("anchor:{}", item.id));
            next_glosses.extend_from_slice(&self.working_glosses[flush_n..]);
            self.working = next_working;
            self.working_glosses = next_glosses;
            exported = Some(item);
        }
        self.working.push(z_u);
        self.working_glosses.push(gloss.to_string());
        debug_assert!(self.working.len() <= self.max_working_slots);
        Ok(exported)
    }

    /// Push a thought with MemTrace/MemGuard provenance.
    ///
    /// **Failure-guard isolation (`verifier_label < 0`):** negative verifier entries are exported
    /// directly as isolated `S^-` failure guards in `entries` and NEVER pushed into positive
    /// `working` slots or blended into the positive working summary anchor.
    pub fn push_thought_with_meta(
        &mut self,
        z_vec: &[f32],
        gloss: &str,
        tags: &[&str],
        meta: &ClipboardProvenance,
    ) -> Result<Option<ClipboardEntry>> {
        ensure!(z_vec.len() == self.dim, "thought dim {} != notepad dim {}", z_vec.len(), self.dim);
        let z_u = l2_normalize_sphere(z_vec)?;
        if meta.verifier_label < 0 {
            let guard_gloss = if !gloss.is_empty() {
                gloss.to_string()
            } else {
                format!("failure_guard_{}", self.exports_count + 1)
            };
            let guard_tags = if tags.is_empty() {
                vec!["failure_guard".to_string()]
            } else {
                tags.iter().map(|s| (*s).to_string()).collect()
            };
            let item = self.export_slots_with_meta(&[z_u], guard_gloss, guard_tags, Some(meta))?;
            return Ok(Some(item));
        }
        let mut exported = None;
        if self.working.len() >= self.max_working_slots {
            let flush_n = (self.max_working_slots - 1).max(1);
            let to_flush: Vec<Vec<f32>> = self.working[..flush_n].to_vec();
            let auto_gloss = if !gloss.is_empty() {
                gloss.to_string()
            } else {
                let joined: String = self.working_glosses[..flush_n]
                    .iter()
                    .filter(|g| !g.is_empty())
                    .cloned()
                    .collect::<Vec<_>>()
                    .join("; ");
                if joined.is_empty() {
                    format!("auto_flush_{}", self.exports_count + 1)
                } else {
                    joined.chars().take(160).collect()
                }
            };
            let flush_tags = if tags.is_empty() {
                vec!["auto_overflow".to_string()]
            } else {
                tags.iter().map(|s| (*s).to_string()).collect()
            };
            let item = self.export_slots_with_meta(&to_flush, auto_gloss, flush_tags, Some(meta))?;
            let anchor = self.mean_anchor(&to_flush)?;
            let mut next_working = Vec::with_capacity(self.max_working_slots);
            next_working.push(anchor);
            next_working.extend_from_slice(&self.working[flush_n..]);
            let mut next_glosses = Vec::with_capacity(self.max_working_slots);
            next_glosses.push(format!("anchor:{}", item.id));
            next_glosses.extend_from_slice(&self.working_glosses[flush_n..]);
            self.working = next_working;
            self.working_glosses = next_glosses;
            exported = Some(item);
        }
        self.working.push(z_u);
        self.working_glosses.push(gloss.to_string());
        debug_assert!(self.working.len() <= self.max_working_slots);
        Ok(exported)
    }

    /// Explicitly conclude the current sub-plan: flush all working slots to `ZLC1`, retain 1 anchor.
    pub fn conclude_subplan(&mut self, gloss: &str, tags: &[&str]) -> Result<Option<ClipboardEntry>> {
        self.conclude_subplan_with_meta(gloss, tags, None)
    }

    /// Conclude the current sub-plan with optional MemTrace/MemGuard provenance.
    /// When `meta.verifier_label < 0`, exports an isolated `S^-` failure guard and clears positive
    /// working memory rather than retaining a poisoned positive summary anchor.
    pub fn conclude_subplan_with_meta(
        &mut self,
        gloss: &str,
        tags: &[&str],
        meta: Option<&ClipboardProvenance>,
    ) -> Result<Option<ClipboardEntry>> {
        if self.working.is_empty() {
            return Ok(None);
        }
        let sub_gloss = if !gloss.is_empty() {
            gloss.to_string()
        } else {
            let joined: String = self
                .working_glosses
                .iter()
                .filter(|g| !g.is_empty())
                .cloned()
                .collect::<Vec<_>>()
                .join("; ");
            if joined.is_empty() {
                format!("subplan_{}", self.exports_count + 1)
            } else {
                joined.chars().take(160).collect()
            }
        };
        let is_guard = meta.is_some_and(|m| m.verifier_label < 0);
        let sub_tags = if tags.is_empty() {
            vec![if is_guard { "failure_guard" } else { "subplan" }.to_string()]
        } else {
            tags.iter().map(|s| (*s).to_string()).collect()
        };
        let cur = self.working.clone();
        let item = self.export_slots_with_meta(&cur, sub_gloss, sub_tags, meta)?;
        if is_guard {
            self.working.clear();
            self.working_glosses.clear();
        } else {
            let anchor = self.mean_anchor(&cur)?;
            self.working = vec![anchor];
            self.working_glosses = vec![format!("anchor:{}", item.id)];
        }
        Ok(Some(item))
    }

    /// MemTrace supersession: mark an existing entry `old_id` as superseded by `new_id`.
    pub fn mark_superseded(&mut self, old_id: &str, new_id: &str) -> bool {
        let mut updated = false;
        for e in &mut self.entries {
            if e.id == old_id {
                e.superseded_by = Some(new_id.to_string());
                updated = true;
            }
        }
        updated
    }

    /// MemGuard reuse feedback: increment `reuse_wins` (`nu_m`) on entry `id` after verified reuse.
    pub fn record_reuse_win(&mut self, id: &str) -> bool {
        let mut updated = false;
        for e in &mut self.entries {
            if e.id == id {
                e.reuse_wins = e.reuse_wins.saturating_add(1);
                updated = true;
            }
        }
        updated
    }

    fn decode_best_slot(&self, item: &ClipboardEntry, q_u: &[f32]) -> Result<(f32, Vec<f32>)> {
        let decoded = decode_slots(&item.data, item.dim, item.n_slots, item.fmt)?;
        let mut best_slot_cos = f32::NEG_INFINITY;
        let mut best_vec = Vec::new();
        for s in 0..item.n_slots {
            let slot = l2_normalize_sphere(&decoded[s * self.dim..(s + 1) * self.dim])?;
            let sc: f32 = slot.iter().zip(q_u.iter()).map(|(&a, &b)| a * b).sum();
            if sc > best_slot_cos {
                best_slot_cos = sc;
                best_vec = slot;
            }
        }
        Ok((best_slot_cos, best_vec))
    }

    /// Zero-iFWHT RHT-domain Self-RAG retrieval across exported `ZLC1` notepad entries.
    pub fn self_rag_retrieve(
        &mut self,
        query_z: &[f32],
        top_k: usize,
        min_cos: f32,
        inject_into_working: bool,
    ) -> Result<Vec<NotepadRecallHit>> {
        ensure!(query_z.len() == self.dim, "query dim {} != notepad dim {}", query_z.len(), self.dim);
        if self.entries.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }
        let q_u = l2_normalize_sphere(query_z)?;
        let pq = PreparedLatentQuery::new(&q_u)?;
        let mut scored: Vec<(usize, f32)> = Vec::with_capacity(self.entries.len());
        for (idx, e) in self.entries.iter().enumerate() {
            let cos = pq.max_cosine(&e.data, e.dim, e.n_slots, e.fmt)?;
            scored.push((idx, cos));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut recalled = Vec::new();
        for (idx, cos) in scored.into_iter().take(top_k) {
            if cos < min_cos {
                continue;
            }
            let item = &self.entries[idx];
            let (best_slot_cos, best_vec) = self.decode_best_slot(item, &q_u)?;
            if inject_into_working {
                while self.working.len() >= self.max_working_slots {
                    self.working.remove(0);
                    self.working_glosses.remove(0);
                }
                self.working.push(best_vec.clone());
                self.working_glosses.push(format!("recalled:{}", item.id));
            }
            recalled.push(NotepadRecallHit {
                blob_id: item.id.clone(),
                cosine: cos,
                decoded_slot_cosine: best_slot_cos,
                n_slots: item.n_slots,
                bytes: item.data.len(),
                gloss: item.gloss.clone(),
                tags: item.tags.clone(),
                recalled_slot: best_vec,
            });
        }
        if !recalled.is_empty() {
            self.retrievals_count += 1;
        }
        Ok(recalled)
    }

    /// MemTrace validated restoration (`applies <=> aligned AND NOT superseded`) + MemGuard dual
    /// positive (`S^+`, `verifier_label >= 0`) vs failure-guard (`S^-`, `verifier_label < 0`) recall.
    ///
    /// Exact Rust mirror of `hua35b/scripts/v2_latent/latent_tree_jepa.py::InMemoryZLC1Clipboard.query_dual_memguard`.
    pub fn self_rag_retrieve_dual(
        &mut self,
        query_z: &[f32],
        opts: &MemGuardQueryOptions<'_>,
    ) -> Result<DualMemGuardRecall> {
        ensure!(query_z.len() == self.dim, "query dim {} != notepad dim {}", query_z.len(), self.dim);
        if self.entries.is_empty() {
            return Ok(DualMemGuardRecall {
                positive: Vec::new(),
                guards: Vec::new(),
                rejected_stale_or_superseded: 0,
            });
        }
        let q_u = l2_normalize_sphere(query_z)?;
        let pq = PreparedLatentQuery::new(&q_u)?;

        let mut pos_scored: Vec<(usize, f32, f32)> = Vec::new();
        let mut guard_scored: Vec<(usize, f32, f32)> = Vec::new();
        let mut rejected = 0usize;

        for (idx, e) in self.entries.iter().enumerate() {
            if !e.applies(
                opts.current_repo_state_hash,
                opts.invalidated_entity_keys,
                opts.required_entity_keys,
                opts.superseded_ids,
                opts.allow_unbound_legacy,
            ) {
                rejected += 1;
                continue;
            }
            let cos = pq.max_cosine(&e.data, e.dim, e.n_slots, e.fmt)?;
            if e.verifier_label < 0 {
                if cos >= opts.min_cos_guard {
                    let s_minus = memguard_score_failure_guard(e, cos, opts.current_step, true, opts.recency_tau_guard);
                    if s_minus.is_finite() {
                        guard_scored.push((idx, cos, s_minus));
                    }
                }
            } else if cos >= opts.min_cos_pos {
                let s_plus = memguard_score_positive(e, cos, opts.current_step, true, opts.recency_tau_pos);
                if s_plus.is_finite() {
                    pos_scored.push((idx, cos, s_plus));
                }
            }
        }

        pos_scored.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| self.entries[a.0].id.cmp(&self.entries[b.0].id))
        });
        guard_scored.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| self.entries[a.0].id.cmp(&self.entries[b.0].id))
        });

        let mut positive = Vec::new();
        for (idx, cos, score) in pos_scored.into_iter().take(opts.top_k_pos) {
            let item = &self.entries[idx];
            let (best_slot_cos, best_vec) = self.decode_best_slot(item, &q_u)?;
            if opts.inject_positive_into_working {
                while self.working.len() >= self.max_working_slots {
                    self.working.remove(0);
                    self.working_glosses.remove(0);
                }
                self.working.push(best_vec.clone());
                self.working_glosses.push(format!("recalled:{}", item.id));
            }
            positive.push(MemGuardRecallHit {
                hit: NotepadRecallHit {
                    blob_id: item.id.clone(),
                    cosine: cos,
                    decoded_slot_cosine: best_slot_cos,
                    n_slots: item.n_slots,
                    bytes: item.data.len(),
                    gloss: item.gloss.clone(),
                    tags: item.tags.clone(),
                    recalled_slot: best_vec,
                },
                memguard_score: score,
                verifier_label: item.verifier_label,
                verifier_reward: item.verifier_reward,
                verifier_confidence: item.verifier_confidence,
                verified_step: item.verified_step,
                reuse_wins: item.reuse_wins,
            });
        }

        let mut guards = Vec::new();
        for (idx, cos, score) in guard_scored.into_iter().take(opts.top_k_guard) {
            let item = &self.entries[idx];
            let (best_slot_cos, best_vec) = self.decode_best_slot(item, &q_u)?;
            guards.push(MemGuardRecallHit {
                hit: NotepadRecallHit {
                    blob_id: item.id.clone(),
                    cosine: cos,
                    decoded_slot_cosine: best_slot_cos,
                    n_slots: item.n_slots,
                    bytes: item.data.len(),
                    gloss: item.gloss.clone(),
                    tags: item.tags.clone(),
                    recalled_slot: best_vec,
                },
                memguard_score: score,
                verifier_label: item.verifier_label,
                verifier_reward: item.verifier_reward,
                verifier_confidence: item.verifier_confidence,
                verified_step: item.verified_step,
                reuse_wins: item.reuse_wins,
            });
        }

        if !positive.is_empty() || !guards.is_empty() {
            self.retrievals_count += 1;
        }
        Ok(DualMemGuardRecall {
            positive,
            guards,
            rejected_stale_or_superseded: rejected,
        })
    }

    /// Export all persisted notepad entries (or current working slots if none flushed) as a portable
    /// `LatentScratchpadWire` carrying `latent_scratchpad_embeddings` (base64 `ZLC1 Q4+RHT`).
    pub fn export_wire(&self, debug_decoded_steps: Option<Vec<String>>) -> Result<LatentScratchpadWire> {
        if !self.entries.is_empty() {
            LatentScratchpadWire::from_entries(&self.entries, debug_decoded_steps)
        } else {
            ensure!(!self.working.is_empty(), "cannot export empty LatentClipboardNotepad");
            let mut flat = Vec::with_capacity(self.working.len() * self.dim);
            for s in &self.working {
                flat.extend_from_slice(s);
            }
            let (wire, _) = LatentScratchpadWire::from_vectors(
                self.space_id.clone(),
                &flat,
                self.dim,
                ClipboardFormat::Q4rht,
                debug_decoded_steps,
            )?;
            Ok(wire)
        }
    }

    pub fn working_slots(&self) -> &[Vec<f32>] {
        &self.working
    }

    pub fn entries(&self) -> &[ClipboardEntry] {
        &self.entries
    }

    pub fn stats(&self) -> NotepadStats {
        NotepadStats {
            working_slots_used: self.working.len(),
            max_working_slots: self.max_working_slots,
            clipboard_entries: self.entries.len(),
            exports_count: self.exports_count,
            retrievals_count: self.retrievals_count,
            bytes_exported: self.bytes_exported,
        }
    }
}

// ----------------------------------------------------------------------------------------------
// Zero-dependency RFC 6234 SHA-256
// ----------------------------------------------------------------------------------------------

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[i * 4], block[i * 4 + 1], block[i * 4 + 2], block[i * 4 + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *dst = dst.wrapping_add(add);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }
}
