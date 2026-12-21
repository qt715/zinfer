//! Brief 12 #4 — `KV-Surgeon` (`arXiv:2610.25933`): Compensation-Aware Offline KV-Cache Compaction
//! & Sidecar Loader for pinned `omp` system/repo context on `12–16 GB` Preset A (`max-context`).
//!
//! Offline compaction selects high-importance QSA KV entries using attention-mass + softmax-coupling
//! sensitivity, then absorbs removed entries' attention mass and values into their nearest retained
//! keys via closed-form compensation:
//! - Log-mass softmax bias: `log_beta[j, h] = ln(1 + sum_{r -> j} w[r, h] / w[j, h])`
//! - Compensated value: `v_comp[j, h] = (w[j, h] * v[j, h] + sum_{r -> j} w[r, h] * v[r, h]) / (w[j, h] + sum_{r -> j} w[r, h])`
//!
//! This preserves the softmax partition function and minimizes attention output MSE at `5x–50x`
//! compaction without touching backbone weights or adding runtime allocation overhead.

use anyhow::{Context, Result, ensure};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub const KV_SURGEON_FORMAT: &str = "zinfer_kv_surgeon_v1";

/// Configuration for offline `KV-Surgeon` pinned-prefix compaction.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct KvSurgeonConfig {
    /// Target number of retained KV slots per QSA layer (clamped to `1..=orig_tokens`).
    pub target_kept_tokens: usize,
    /// Number of initial sink tokens always preserved verbatim (default `4`).
    pub min_sink_tokens: usize,
    /// Numerical floor for attention mass accumulation.
    pub mass_eps: f32,
}

impl Default for KvSurgeonConfig {
    fn default() -> Self {
        Self {
            target_kept_tokens: 64,
            min_sink_tokens: 4,
            mass_eps: 1e-8,
        }
    }
}

/// Metadata header stored in `__metadata__` of a `KV-Surgeon` `.safetensors` sidecar.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvSurgeonHeader {
    pub format: String,
    pub base_model_sha: String,
    pub prefix_token_hash: u64,
    pub orig_tokens: usize,
    pub compacted_tokens: usize,
    pub num_qsa_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

/// Compacted QSA KV state for a single full-attention layer.
#[derive(Debug, Clone)]
pub struct KvSurgeonLayerData {
    pub layer_idx: usize,
    /// Original token positions `[K]` in ascending order.
    pub kept_positions: Vec<u32>,
    /// Retained keys `[K * n_kv_heads * head_dim]` (FP32 in-memory, serialized as BF16).
    pub keys: Vec<f32>,
    /// Compensation-aware values `[K * n_kv_heads * head_dim]` (FP32 in-memory, serialized as BF16).
    pub values_comp: Vec<f32>,
    /// Softmax log-mass compensation bias `[K * n_kv_heads]` added to attention logits `q·k/sqrt(d) + log_beta`.
    pub log_beta: Vec<f32>,
    pub n_kv_heads: usize,
    pub head_dim: usize,
}

/// Complete offline compacted pinned-prefix KV sidecar across all QSA layers.
#[derive(Debug, Clone)]
pub struct KvSurgeonSidecar {
    pub header: KvSurgeonHeader,
    pub layers: Vec<KvSurgeonLayerData>,
}

/// Compact one QSA layer's `(K, V)` (`[orig_tokens, n_kv_heads, head_dim]`) against reference queries
/// `q_ref` (`[n_queries, n_kv_heads, head_dim]`) using KV-Surgeon closed-form mass + value compensation.
pub fn compact_qsa_layer(
    layer_idx: usize,
    orig_tokens: usize,
    n_kv_heads: usize,
    head_dim: usize,
    keys: &[f32],
    values: &[f32],
    q_ref: &[f32],
    n_queries: usize,
    cfg: KvSurgeonConfig,
) -> Result<KvSurgeonLayerData> {
    let kv_stride = n_kv_heads * head_dim;
    ensure!(orig_tokens >= 1 && n_kv_heads >= 1 && head_dim >= 1, "invalid KV-Surgeon layer dims");
    ensure!(keys.len() == orig_tokens * kv_stride, "keys len mismatch");
    ensure!(values.len() == orig_tokens * kv_stride, "values len mismatch");
    ensure!(n_queries >= 1 && q_ref.len() == n_queries * kv_stride, "q_ref len mismatch");

    let keep_k = cfg.target_kept_tokens.clamp(1, orig_tokens);
    let sink_k = cfg.min_sink_tokens.min(keep_k);
    let inv_sqrt_d = (head_dim as f32).powf(-0.5);

    // 1. Compute per-token, per-head mean attention mass `w[t, h]` and quadratic output-perturbation
    //    score `score[t] = sum_h (w[t, h] * ||v[t, h]||_2)^2` across reference queries.
    let mut mass = vec![0.0_f64; orig_tokens * n_kv_heads];
    let mut logits = vec![0.0_f32; orig_tokens];
    for q in 0..n_queries {
        for h in 0..n_kv_heads {
            let q_row = &q_ref[q * kv_stride + h * head_dim..q * kv_stride + (h + 1) * head_dim];
            let mut max_l = f32::NEG_INFINITY;
            for t in 0..orig_tokens {
                let k_row = &keys[t * kv_stride + h * head_dim..t * kv_stride + (h + 1) * head_dim];
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += q_row[d] * k_row[d];
                }
                let l = dot * inv_sqrt_d;
                logits[t] = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let mut z = 0.0_f64;
            for t in 0..orig_tokens {
                let e = f64::from(logits[t] - max_l).exp();
                logits[t] = e as f32;
                z += e;
            }
            let inv_z = if z > 0.0 { 1.0 / z } else { 1.0 / (orig_tokens as f64) };
            for t in 0..orig_tokens {
                mass[t * n_kv_heads + h] += f64::from(logits[t]) * inv_z;
            }
        }
    }
    let inv_nq = 1.0 / (n_queries as f64);
    for m in &mut mass {
        *m = (*m * inv_nq).max(f64::from(cfg.mass_eps));
    }

    let mut token_scores: Vec<(usize, f64)> = (0..orig_tokens)
        .map(|t| {
            let mut s = 0.0_f64;
            for h in 0..n_kv_heads {
                let v_row = &values[t * kv_stride + h * head_dim..t * kv_stride + (h + 1) * head_dim];
                let v_norm2: f64 = v_row.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
                let w = mass[t * n_kv_heads + h];
                s += w * w * (v_norm2 + 1e-6);
            }
            (t, s)
        })
        .collect();

    // 2. Select `sink_k` attention sinks + top `(keep_k - sink_k)` tokens by quadratic coupling score.
    let mut is_kept = vec![false; orig_tokens];
    for t in 0..sink_k {
        is_kept[t] = true;
    }
    let mut candidates: Vec<(usize, f64)> = token_scores.drain(sink_k..).collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for &(t, _) in candidates.iter().take(keep_k.saturating_sub(sink_k)) {
        is_kept[t] = true;
    }
    let kept_positions: Vec<u32> = (0..orig_tokens).filter(|&t| is_kept[t]).map(|t| t as u32).collect();
    debug_assert_eq!(kept_positions.len(), keep_k);

    // 3. Precompute unit-normalized retained keys for fast nearest-neighbor mass/value absorption.
    let mut out_keys = vec![0.0_f32; keep_k * kv_stride];
    let mut kept_knorms = vec![1.0_f32; keep_k * n_kv_heads];
    let mut acc_mass = vec![0.0_f64; keep_k * n_kv_heads];
    let mut orig_kept_mass = vec![0.0_f64; keep_k * n_kv_heads];
    let mut acc_v = vec![0.0_f64; keep_k * kv_stride];

    for (j, &pos_u32) in kept_positions.iter().enumerate() {
        let pos = pos_u32 as usize;
        out_keys[j * kv_stride..(j + 1) * kv_stride].copy_from_slice(&keys[pos * kv_stride..(pos + 1) * kv_stride]);
        for h in 0..n_kv_heads {
            let k_row = &out_keys[j * kv_stride + h * head_dim..j * kv_stride + (h + 1) * head_dim];
            let kn = k_row.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
            kept_knorms[j * n_kv_heads + h] = kn;
            let w = mass[pos * n_kv_heads + h];
            orig_kept_mass[j * n_kv_heads + h] = w;
            acc_mass[j * n_kv_heads + h] = w;
            let v_src = &values[pos * kv_stride + h * head_dim..pos * kv_stride + (h + 1) * head_dim];
            let v_dst = &mut acc_v[j * kv_stride + h * head_dim..j * kv_stride + (h + 1) * head_dim];
            for d in 0..head_dim {
                v_dst[d] = w * f64::from(v_src[d]);
            }
        }
    }

    // 4. Closed-form compensation: absorb each pruned entry `(t, h)` into its highest-cosine kept key `j*`.
    for t in 0..orig_tokens {
        if is_kept[t] {
            continue;
        }
        for h in 0..n_kv_heads {
            let k_rem = &keys[t * kv_stride + h * head_dim..t * kv_stride + (h + 1) * head_dim];
            let kr_norm = k_rem.iter().map(|&x| x * x).sum::<f32>().sqrt().max(1e-6);
            let mut best_j = 0usize;
            let mut best_cos = f32::NEG_INFINITY;
            for j in 0..keep_k {
                let k_kept = &out_keys[j * kv_stride + h * head_dim..j * kv_stride + (h + 1) * head_dim];
                let mut dot = 0.0_f32;
                for d in 0..head_dim {
                    dot += k_rem[d] * k_kept[d];
                }
                let cos = dot / (kr_norm * kept_knorms[j * n_kv_heads + h]);
                if cos > best_cos {
                    best_cos = cos;
                    best_j = j;
                }
            }
            let w_rem = mass[t * n_kv_heads + h];
            acc_mass[best_j * n_kv_heads + h] += w_rem;
            let v_rem = &values[t * kv_stride + h * head_dim..t * kv_stride + (h + 1) * head_dim];
            let v_dst = &mut acc_v[best_j * kv_stride + h * head_dim..best_j * kv_stride + (h + 1) * head_dim];
            for d in 0..head_dim {
                v_dst[d] += w_rem * f64::from(v_rem[d]);
            }
        }
    }

    let mut out_values_comp = vec![0.0_f32; keep_k * kv_stride];
    let mut out_log_beta = vec![0.0_f32; keep_k * n_kv_heads];
    for j in 0..keep_k {
        for h in 0..n_kv_heads {
            let total_w = acc_mass[j * n_kv_heads + h].max(f64::from(cfg.mass_eps));
            let base_w = orig_kept_mass[j * n_kv_heads + h].max(f64::from(cfg.mass_eps));
            out_log_beta[j * n_kv_heads + h] = (total_w / base_w).ln() as f32;
            let inv_w = 1.0 / total_w;
            let v_src = &acc_v[j * kv_stride + h * head_dim..j * kv_stride + (h + 1) * head_dim];
            let v_dst = &mut out_values_comp[j * kv_stride + h * head_dim..j * kv_stride + (h + 1) * head_dim];
            for d in 0..head_dim {
                v_dst[d] = (v_src[d] * inv_w) as f32;
            }
        }
    }

    Ok(KvSurgeonLayerData {
        layer_idx,
        kept_positions,
        keys: out_keys,
        values_comp: out_values_comp,
        log_beta: out_log_beta,
        n_kv_heads,
        head_dim,
    })
}

/// Evaluate mean squared attention output error between exact `(K_full, V_full)` and a compacted
/// `(K_comp, V_comp, log_beta)` cache over `q_eval` (`[n_queries, n_kv_heads, head_dim]`).
pub fn eval_compacted_attention_mse(
    q_eval: &[f32],
    n_queries: usize,
    n_kv_heads: usize,
    head_dim: usize,
    k_full: &[f32],
    v_full: &[f32],
    orig_tokens: usize,
    k_comp: &[f32],
    v_comp: &[f32],
    log_beta: Option<&[f32]>,
    comp_tokens: usize,
) -> f64 {
    let kv_stride = n_kv_heads * head_dim;
    let inv_sqrt_d = (head_dim as f32).powf(-0.5);
    let attn_one = |q_row: &[f32], k_buf: &[f32], v_buf: &[f32], beta: Option<&[f32]>, n: usize, h: usize| -> Vec<f32> {
        let mut sc = vec![0.0_f32; n];
        let mut max_s = f32::NEG_INFINITY;
        for t in 0..n {
            let kr = &k_buf[t * kv_stride + h * head_dim..t * kv_stride + (h + 1) * head_dim];
            let mut dot = 0.0_f32;
            for d in 0..head_dim {
                dot += q_row[d] * kr[d];
            }
            let b = beta.map_or(0.0, |bb| bb[t * n_kv_heads + h]);
            let s = dot * inv_sqrt_d + b;
            sc[t] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut z = 0.0_f64;
        for s in &mut sc {
            let e = f64::from(*s - max_s).exp();
            *s = e as f32;
            z += e;
        }
        let inv_z = (1.0 / z.max(1e-30)) as f32;
        let mut out = vec![0.0_f32; head_dim];
        for t in 0..n {
            let w = sc[t] * inv_z;
            let vr = &v_buf[t * kv_stride + h * head_dim..t * kv_stride + (h + 1) * head_dim];
            for d in 0..head_dim {
                out[d] += w * vr[d];
            }
        }
        out
    };

    let mut sq_err = 0.0_f64;
    let mut count = 0usize;
    for q in 0..n_queries {
        for h in 0..n_kv_heads {
            let qr = &q_eval[q * kv_stride + h * head_dim..q * kv_stride + (h + 1) * head_dim];
            let o_ref = attn_one(qr, k_full, v_full, None, orig_tokens, h);
            let o_cmp = attn_one(qr, k_comp, v_comp, log_beta, comp_tokens, h);
            for d in 0..head_dim {
                let diff = f64::from(o_ref[d] - o_cmp[d]);
                sq_err += diff * diff;
                count += 1;
            }
        }
    }
    sq_err / (count.max(1) as f64)
}

impl KvSurgeonSidecar {
    pub fn compression_ratio(&self) -> f64 {
        if self.header.compacted_tokens == 0 {
            1.0
        } else {
            self.header.orig_tokens as f64 / self.header.compacted_tokens as f64
        }
    }

    /// Resident BF16 KV + FP32 log-beta byte footprint across all QSA layers.
    pub fn compacted_vram_bytes(&self) -> usize {
        let k = self.header.compacted_tokens;
        let h = self.header.n_kv_heads;
        let d = self.header.head_dim;
        self.header.num_qsa_layers * (2 * k * h * d * 2 + k * h * 4)
    }

    pub fn validate_against_model(
        &self,
        expected_qsa_layers: usize,
        expected_kv_heads: usize,
        expected_head_dim: usize,
        expected_base_sha: Option<&str>,
    ) -> Result<()> {
        ensure!(
            self.header.format == KV_SURGEON_FORMAT,
            "unsupported KV-Surgeon format {:?} (expected {:?})",
            self.header.format,
            KV_SURGEON_FORMAT
        );
        ensure!(
            self.header.num_qsa_layers == expected_qsa_layers,
            "KV-Surgeon num_qsa_layers {} != model {}",
            self.header.num_qsa_layers,
            expected_qsa_layers
        );
        ensure!(
            self.header.n_kv_heads == expected_kv_heads && self.header.head_dim == expected_head_dim,
            "KV-Surgeon KV geometry ({}, {}) != model ({}, {})",
            self.header.n_kv_heads,
            self.header.head_dim,
            expected_kv_heads,
            expected_head_dim
        );
        ensure!(
            self.layers.len() == self.header.num_qsa_layers,
            "KV-Surgeon layer count {} != header {}",
            self.layers.len(),
            self.header.num_qsa_layers
        );
        if let Some(sha) = expected_base_sha {
            if !sha.is_empty() && !self.header.base_model_sha.is_empty() {
                ensure!(
                    self.header.base_model_sha == sha,
                    "KV-Surgeon base_model_sha mismatch: sidecar={} model={}",
                    self.header.base_model_sha,
                    sha
                );
            }
        }
        Ok(())
    }

    /// Serialize to standard HuggingFace `.safetensors` format (BF16 K/V_comp + F32 log_beta + U32 positions).
    pub fn save_safetensors(&self, path: impl AsRef<Path>) -> Result<()> {
        let mut header_map = serde_json::Map::new();
        let mut meta = serde_json::Map::new();
        meta.insert("format".into(), serde_json::Value::String(self.header.format.clone()));
        meta.insert("base_model_sha".into(), serde_json::Value::String(self.header.base_model_sha.clone()));
        meta.insert("prefix_token_hash".into(), serde_json::Value::String(self.header.prefix_token_hash.to_string()));
        meta.insert("orig_tokens".into(), serde_json::Value::String(self.header.orig_tokens.to_string()));
        meta.insert("compacted_tokens".into(), serde_json::Value::String(self.header.compacted_tokens.to_string()));
        meta.insert("num_qsa_layers".into(), serde_json::Value::String(self.header.num_qsa_layers.to_string()));
        meta.insert("n_kv_heads".into(), serde_json::Value::String(self.header.n_kv_heads.to_string()));
        meta.insert("head_dim".into(), serde_json::Value::String(self.header.head_dim.to_string()));
        header_map.insert("__metadata__".into(), serde_json::Value::Object(meta));

        let mut payload: Vec<u8> = Vec::new();
        let mut push_tensor = |name: String, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            header_map.insert(
                name,
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        };

        for layer in &self.layers {
            let k = layer.kept_positions.len();
            let pos_bytes: Vec<u8> = layer.kept_positions.iter().flat_map(|v| v.to_le_bytes()).collect();
            let k_bytes: Vec<u8> = layer.keys.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
            let v_bytes: Vec<u8> = layer.values_comp.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect();
            let b_bytes: Vec<u8> = layer.log_beta.iter().flat_map(|v| v.to_le_bytes()).collect();
            let l = layer.layer_idx;
            push_tensor(format!("layers.{l}.kept_positions"), "U32", vec![k], &pos_bytes);
            push_tensor(format!("layers.{l}.k"), "BF16", vec![k, layer.n_kv_heads, layer.head_dim], &k_bytes);
            push_tensor(format!("layers.{l}.v_comp"), "BF16", vec![k, layer.n_kv_heads, layer.head_dim], &v_bytes);
            push_tensor(format!("layers.{l}.log_beta"), "F32", vec![k, layer.n_kv_heads], &b_bytes);
        }

        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        std::fs::write(path.as_ref(), out)
            .with_context(|| format!("writing KV-Surgeon sidecar {}", path.as_ref().display()))
    }

    /// Load and validate a `KV-Surgeon` `.safetensors` sidecar produced by Rust or `tools/kv_surgeon_compact.py`.
    pub fn load_safetensors(path: impl AsRef<Path>) -> Result<Self> {
        let raw = std::fs::read(path.as_ref())
            .with_context(|| format!("reading KV-Surgeon sidecar {}", path.as_ref().display()))?;
        let (_, meta_hdr) = SafeTensors::read_metadata(&raw).context("parsing KV-Surgeon safetensors metadata")?;
        let meta: BTreeMap<String, String> = meta_hdr
            .metadata()
            .as_ref()
            .map(|m| m.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
            .unwrap_or_default();
        let get_str = |k: &str| -> Result<String> {
            meta.get(k).cloned().with_context(|| format!("missing KV-Surgeon metadata key {k:?}"))
        };
        let get_usize = |k: &str| -> Result<usize> {
            get_str(k)?.parse::<usize>().with_context(|| format!("invalid usize metadata {k:?}"))
        };
        let header = KvSurgeonHeader {
            format: get_str("format")?,
            base_model_sha: meta.get("base_model_sha").cloned().unwrap_or_default(),
            prefix_token_hash: get_str("prefix_token_hash")?.parse::<u64>().context("invalid prefix_token_hash")?,
            orig_tokens: get_usize("orig_tokens")?,
            compacted_tokens: get_usize("compacted_tokens")?,
            num_qsa_layers: get_usize("num_qsa_layers")?,
            n_kv_heads: get_usize("n_kv_heads")?,
            head_dim: get_usize("head_dim")?,
        };
        ensure!(header.format == KV_SURGEON_FORMAT, "unsupported KV-Surgeon format {:?}", header.format);
        ensure!(header.compacted_tokens > 0 && header.compacted_tokens <= header.orig_tokens, "invalid KV-Surgeon token counts");

        let st = SafeTensors::deserialize(&raw).context("deserializing KV-Surgeon safetensors")?;
        let mut layers = Vec::with_capacity(header.num_qsa_layers);
        for l in 0..header.num_qsa_layers {
            let t_pos = st.tensor(&format!("layers.{l}.kept_positions"))?;
            let t_k = st.tensor(&format!("layers.{l}.k"))?;
            let t_v = st.tensor(&format!("layers.{l}.v_comp"))?;
            let t_b = st.tensor(&format!("layers.{l}.log_beta"))?;
            ensure!(t_pos.dtype() == Dtype::U32, "layers.{l}.kept_positions must be U32");
            ensure!(t_k.dtype() == Dtype::BF16 && t_v.dtype() == Dtype::BF16, "layers.{l}.k/v_comp must be BF16");
            ensure!(t_b.dtype() == Dtype::F32, "layers.{l}.log_beta must be F32");
            let k = header.compacted_tokens;
            ensure!(t_pos.shape() == [k], "layers.{l}.kept_positions shape mismatch");
            ensure!(t_k.shape() == [k, header.n_kv_heads, header.head_dim], "layers.{l}.k shape mismatch");
            ensure!(t_v.shape() == [k, header.n_kv_heads, header.head_dim], "layers.{l}.v_comp shape mismatch");
            ensure!(t_b.shape() == [k, header.n_kv_heads], "layers.{l}.log_beta shape mismatch");

            let kept_positions: Vec<u32> = t_pos
                .data()
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let keys: Vec<f32> = t_k
                .data()
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            let values_comp: Vec<f32> = t_v
                .data()
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect();
            let log_beta: Vec<f32> = t_b
                .data()
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            layers.push(KvSurgeonLayerData {
                layer_idx: l,
                kept_positions,
                keys,
                values_comp,
                log_beta,
                n_kv_heads: header.n_kv_heads,
                head_dim: header.head_dim,
            });
        }
        Ok(Self { header, layers })
    }
}
