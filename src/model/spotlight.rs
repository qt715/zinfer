//! Zero-Decode Internal-State Runtime (`Spotlight`, `Rerank`, `Embeddings`, `StateProbe`).
//!
//! Shares the single loaded `Hua-35B` (`Qwen4-35B-A3B`) backbone and paged KV/GDN/QSA caches in
//! `zinfer` with **zero generated output tokens**:
//!
//! 1. **Spotlight (`POST /v1/spotlight`)**: Stencil/Whiskers-style early-exit attention
//!    highlighting (`low=L11`, `med=L19`, `high=L27`, `max=L35`, skipping `L39` and `lm_head`).
//!    Reads dense query-to-context attention probabilities across full-attention GQA heads and/or
//!    Qwen4's native QSA lightning indexer over the entire context (not truncated to top-2048),
//!    pooling token scores onto lines, chunks, conversation turns, or 2D vision patch grids for
//!    zero-decode CUA spatial grounding.
//! 2. **Rerank (`POST /v1/rerank`)**: Cohere/Jina-compatible one-pass cross-chunk reranker built
//!    directly on Spotlight (0 MB extra weights, relative calibration across all candidates in
//!    one forward pass).
//! 3. **Embeddings (`POST /v1/embeddings`)**: OpenAI-compatible + Latent Self-RAG embeddings on
//!    shared weights via (a) `NcmSidecar` `target_encoder`/`predictor` (`512-d` $S^{511}$ +
//!    optional `ZLC1` `Q4+RHT` clipboard blob), (b) optional frozen-backbone `--embed-sidecar`
//!    contrastive SwiGLU projector, or (c) explicit last/mean hidden-state pooling.
//! 4. **Unified State Probe (`POST /v1/state/probe`)**: Single-pass composite zero-decode call
//!    returning any combination of Spotlight (text + spatial vision `(x, y)` hotspots),
//!    Embeddings/`ZLC1`, NCM latent actionability energies, and SystemOne `DecisionHead` answers.

use super::arch::{ArchConfig, LayerKind};
use super::clipboard::{
    CLIPBOARD_WIRE_VERSION, ClipboardBlob, ClipboardFormat, content_address, encode_slots, l2_normalize_into,
};
use super::decision::{DecisionOutput, EncodedRecord};
use super::mm::{MultimodalInputs, QWEN4_SPATIAL_MERGE_SIZE};
use super::weights::{DeviceLinear, DeviceVec};
use crate::cuda::ffi;
use crate::cuda::runtime::{Cublas, DeviceBuffer, Stream, kcheck};
use anyhow::{Context, Result, anyhow, bail, ensure};
use base64::Engine as _;
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

pub const DEFAULT_SPOTLIGHT_QUERY: &str = "Identify the most important and actionable lines.";

// ======================================================================================
// Depth, Signal, Pooling, and Calibrated Head Profile
// ======================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpotlightDepth {
    Low,
    Med,
    High,
    Max,
    Full,
    Layer(usize),
}

impl Default for SpotlightDepth {
    fn default() -> Self {
        Self::Low
    }
}

impl SpotlightDepth {
    pub fn parse_value(v: &Value) -> Result<Self> {
        if let Some(n) = v.as_u64() {
            return Ok(Self::Layer(n as usize));
        }
        let s = v.as_str().ok_or_else(|| anyhow!("depth must be a string (low|med|high|max|full) or integer layer"))?;
        match s.trim().to_ascii_lowercase().as_str() {
            "low" | "fast" | "12" | "12l" => Ok(Self::Low),
            "med" | "medium" | "20" | "20l" => Ok(Self::Med),
            "high" | "28" | "28l" => Ok(Self::High),
            "max" | "36" | "36l" => Ok(Self::Max),
            "full" | "all" | "40" | "40l" => Ok(Self::Full),
            other => {
                if let Ok(layer) = other.parse::<usize>() {
                    Ok(Self::Layer(layer))
                } else {
                    bail!("unsupported spotlight depth {other:?}; expected low, med, high, max, full, or layer index")
                }
            }
        }
    }

    pub fn as_label(self) -> String {
        match self {
            Self::Low => "low".to_string(),
            Self::Med => "med".to_string(),
            Self::High => "high".to_string(),
            Self::Max => "max".to_string(),
            Self::Full => "full".to_string(),
            Self::Layer(l) => format!("layer_{l}"),
        }
    }

    /// Resolve inclusive physical stop layer index (`0..arch.num_layers()`).
    /// On 40-layer Qwen4/Hua-35B matches exact Whiskers exits: `11 / 19 / 27 / 35 / 39`.
    /// On smaller synthetic test bundles, selects a proportional full-attention layer.
    pub fn resolve_stop_layer(self, arch: &ArchConfig) -> usize {
        let n = arch.num_layers();
        let last = n.saturating_sub(1);
        let full_layers: Vec<usize> = (0..n).filter(|&l| arch.kind(l) == LayerKind::Full).collect();
        let pick_ratio = |num: usize, den: usize| -> usize {
            if full_layers.is_empty() {
                return ((n * num).div_ceil(den)).saturating_sub(1).min(last);
            }
            let target = ((n * num) / den).saturating_sub(1).min(last);
            full_layers.iter().copied().find(|&l| l >= target).unwrap_or(*full_layers.last().unwrap())
        };
        if n == 40 {
            match self {
                Self::Low => 11,
                Self::Med => 19,
                Self::High => 27,
                Self::Max => 35,
                Self::Full => 39,
                Self::Layer(l) => l.min(last),
            }
        } else {
            match self {
                Self::Low => pick_ratio(3, 10),
                Self::Med => pick_ratio(5, 10),
                Self::High => pick_ratio(7, 10),
                Self::Max => pick_ratio(9, 10),
                Self::Full => last,
                Self::Layer(l) => l.min(last),
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpotlightSignal {
    Attn,
    Qsa,
    Hybrid { attn_weight: f32, qsa_weight: f32 },
}

impl Default for SpotlightSignal {
    fn default() -> Self {
        Self::Attn
    }
}

impl SpotlightSignal {
    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "attn" | "gqa" | "attention" => Ok(Self::Attn),
            "qsa" | "indexer" => Ok(Self::Qsa),
            "hybrid" | "fused" | "both" => Ok(Self::Hybrid { attn_weight: 0.75, qsa_weight: 0.25 }),
            other => bail!("unsupported spotlight signal {other:?}; expected attn, qsa, or hybrid"),
        }
    }

    pub fn attn_scale(self) -> f32 {
        match self {
            Self::Attn => 1.0,
            Self::Qsa => 0.0,
            Self::Hybrid { attn_weight, .. } => attn_weight,
        }
    }

    pub fn qsa_scale(self) -> f32 {
        match self {
            Self::Attn => 0.0,
            Self::Qsa => 1.0,
            Self::Hybrid { qsa_weight, .. } => qsa_weight,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Attn => "attn",
            Self::Qsa => "qsa",
            Self::Hybrid { .. } => "hybrid",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanPoolMode {
    Max,
    Mean,
    TopKMean(usize),
    MaxPlusMean,
}

impl Default for SpanPoolMode {
    fn default() -> Self {
        Self::MaxPlusMean
    }
}

impl SpanPoolMode {
    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "max" => Ok(Self::Max),
            "mean" | "avg" => Ok(Self::Mean),
            "top3" | "top3_mean" | "topk" => Ok(Self::TopKMean(3)),
            "max_plus_mean" | "blend" | "default" => Ok(Self::MaxPlusMean),
            other => bail!("unsupported pool mode {other:?}; expected max, mean, top3_mean, or max_plus_mean"),
        }
    }
}

/// Calibrated per-(layer, head) weights for Spotlight attention aggregation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpotlightHeadProfile {
    pub name: String,
    /// Map from physical layer index (`3, 7, 11, ...`) to `[num_q_heads]` non-negative weights.
    pub layers: BTreeMap<usize, Vec<f32>>,
    /// Map from physical layer index to QSA lightning-indexer weight.
    #[serde(default)]
    pub qsa_layers: BTreeMap<usize, f32>,
}

impl SpotlightHeadProfile {
    /// Default architecture-aware retrieval-head prior.
    /// For 40L/16H Qwen4/Hua-35B, weights follow the empirically measured retrieval heads
    /// (`L11 H11/H2/H7/H15`, `L07 H11/H15/H6/H14`, `L03 H5/H11/H14/H6`) with a non-zero floor
    /// across deeper full-attention layers (`L15..L35`) so `med`/`high`/`max` work out of the box.
    pub fn default_for_arch(arch: &ArchConfig) -> Self {
        let mut layers = BTreeMap::new();
        let mut qsa_layers = BTreeMap::new();
        let hq = arch.num_q_heads;
        let is_qwen4_40l = arch.num_layers() == 40 && hq == 16;

        for l in 0..arch.num_layers() {
            if arch.kind(l) != LayerKind::Full {
                continue;
            }
            if is_qwen4_40l {
                let mut w = vec![0.15f32; hq];
                match l {
                    3 => {
                        w[5] = 0.55;
                        w[11] = 0.53;
                        w[14] = 0.41;
                        w[6] = 0.38;
                        qsa_layers.insert(l, 0.55);
                    }
                    7 => {
                        w[11] = 0.79;
                        w[15] = 0.64;
                        w[6] = 0.50;
                        w[14] = 0.42;
                        qsa_layers.insert(l, 0.80);
                    }
                    11 => {
                        w[11] = 1.00;
                        w[2] = 0.99;
                        w[7] = 0.67;
                        w[15] = 0.55;
                        w[0] = 0.30;
                        w[1] = 0.17;
                        qsa_layers.insert(l, 1.00);
                    }
                    15 | 19 | 23 | 27 | 31 | 35 => {
                        w.fill(0.45);
                        qsa_layers.insert(l, 0.65);
                    }
                    39 => {
                        w.fill(0.25);
                        qsa_layers.insert(l, 0.25);
                    }
                    _ => {
                        w.fill(0.25);
                        qsa_layers.insert(l, 0.50);
                    }
                }
                layers.insert(l, w);
            } else {
                layers.insert(l, vec![1.0f32; hq]);
                qsa_layers.insert(l, 1.0f32);
            }
        }
        Self {
            name: if is_qwen4_40l { "qwen4_hua35b_default".into() } else { "uniform_default".into() },
            layers,
            qsa_layers,
        }
    }

    pub fn load(path: &Path, arch: &ArchConfig) -> Result<Self> {
        let raw = fs::read_to_string(path).with_context(|| format!("reading spotlight profile {}", path.display()))?;
        let prof: Self = serde_json::from_str(&raw).with_context(|| format!("parsing spotlight profile {}", path.display()))?;
        prof.validate(arch)?;
        Ok(prof)
    }

    pub fn validate(&self, arch: &ArchConfig) -> Result<()> {
        ensure!(!self.layers.is_empty(), "spotlight profile has no layer weights");
        for (&layer, w) in &self.layers {
            ensure!(layer < arch.num_layers(), "spotlight profile layer {layer} >= num_layers {}", arch.num_layers());
            ensure!(arch.kind(layer) == LayerKind::Full, "spotlight profile layer {layer} is not full_attention");
            ensure!(
                w.len() == arch.num_q_heads,
                "spotlight profile layer {layer} has {} heads, expected {}",
                w.len(),
                arch.num_q_heads
            );
            for &x in w {
                ensure!(x.is_finite() && x >= 0.0, "spotlight profile weight {x} must be finite and >= 0");
            }
        }
        for (&layer, &qw) in &self.qsa_layers {
            ensure!(layer < arch.num_layers() && arch.kind(layer) == LayerKind::Full, "invalid QSA layer {layer}");
            ensure!(qw.is_finite() && qw >= 0.0, "QSA layer weight {qw} must be finite and >= 0");
        }
        Ok(())
    }

    /// Return normalized per-head weights for active full-attention layers `<= stop_layer` so the
    /// sum of all active head weights across active layers equals `attn_scale`.
    pub fn normalized_layer_weights(&self, arch: &ArchConfig, stop_layer: usize, attn_scale: f32) -> BTreeMap<usize, Vec<f32>> {
        let mut out = BTreeMap::new();
        if attn_scale <= 0.0 {
            return out;
        }
        let mut total = 0.0f64;
        for l in 0..=stop_layer.min(arch.num_layers().saturating_sub(1)) {
            if arch.kind(l) != LayerKind::Full {
                continue;
            }
            if let Some(w) = self.layers.get(&l) {
                total += w.iter().map(|&x| f64::from(x.max(0.0))).sum::<f64>();
                out.insert(l, w.clone());
            }
        }
        if total > 0.0 {
            let inv = (f64::from(attn_scale) / total) as f32;
            for w in out.values_mut() {
                for x in w.iter_mut() {
                    *x *= inv;
                }
            }
        }
        out
    }

    /// Return normalized QSA weights for active full-attention layers `<= stop_layer`.
    pub fn normalized_qsa_weights(&self, arch: &ArchConfig, stop_layer: usize, qsa_scale: f32) -> BTreeMap<usize, f32> {
        let mut out = BTreeMap::new();
        if qsa_scale <= 0.0 {
            return out;
        }
        let mut total = 0.0f64;
        for l in 0..=stop_layer.min(arch.num_layers().saturating_sub(1)) {
            if arch.kind(l) != LayerKind::Full {
                continue;
            }
            let w = self.qsa_layers.get(&l).copied().unwrap_or(1.0).max(0.0);
            if w > 0.0 {
                total += f64::from(w);
                out.insert(l, w);
            }
        }
        if total > 0.0 {
            let inv = (f64::from(qsa_scale) / total) as f32;
            for w in out.values_mut() {
                *w *= inv;
            }
        }
        out
    }
}

// ======================================================================================
// Spotlight / Rerank Request & Output Types
// ======================================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpotlightSpan {
    pub index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Inclusive start position in `context_ids`.
    pub tok_start: usize,
    /// Exclusive end position in `context_ids`.
    pub tok_end: usize,
    /// Optional 1-based line number (set for line-oriented text inputs).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub line_no: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct VisionGridSpec {
    pub image_index: usize,
    pub tok_start: usize,
    pub tok_end: usize,
    pub grid_t: usize,
    pub grid_h: usize,
    pub grid_w: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpatialHotspot {
    /// Normalized `[0.0, 1.0]` center X coordinate (left=0, right=1).
    pub x: f32,
    /// Normalized `[0.0, 1.0]` center Y coordinate (top=0, bottom=1).
    pub y: f32,
    /// Normalized patch bounding box `[x1, y1, x2, y2]` in `[0.0, 1.0]`.
    pub box_xyxy: [f32; 4],
    pub row: usize,
    pub col: usize,
    pub score: f32,
    pub raw_score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VisionHeatmap {
    pub image_index: usize,
    pub grid_h: usize,
    pub grid_w: usize,
    /// Row-major `[grid_h * grid_w]` normalized `[0, 1]` attention scores.
    pub scores: Vec<f32>,
    /// Top-K spatial click targets ordered by descending attention score.
    pub top_points: Vec<SpatialHotspot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldedRange {
    pub start_index: usize,
    pub end_index: usize,
    pub count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FoldedOutput {
    pub kept_indices: Vec<usize>,
    pub folded_ranges: Vec<FoldedRange>,
    pub kept_tokens: usize,
    pub total_tokens: usize,
    pub reduction_pct: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerHeadLayerScores {
    pub layer: usize,
    pub num_heads: usize,
    /// Per-head pooled span scores: `[num_heads][n_spans]`.
    pub head_span_scores: Vec<Vec<f32>>,
}

#[derive(Debug, Clone)]
pub struct SpotlightQuery {
    pub query: String,
    pub token_ids: Vec<u32>,
    /// Row offset inside `token_ids` where semantic query tokens start (skips boilerplate framing).
    pub score_row_offset: usize,
}

#[derive(Debug, Clone)]
pub struct SpotlightRequest {
    pub model_name: String,
    pub context_ids: Vec<u32>,
    /// Context token range `[ctx_start, ctx_end)` inside `context_ids` (excludes framing/sink).
    pub ctx_start: usize,
    pub ctx_end: usize,
    pub spans: Vec<SpotlightSpan>,
    pub vision_grids: Vec<VisionGridSpec>,
    pub mm: Option<MultimodalInputs>,
    pub queries: Vec<SpotlightQuery>,
    pub depth: SpotlightDepth,
    pub signal: SpotlightSignal,
    pub pool: SpanPoolMode,
    pub fold_budget_tokens: Option<usize>,
    pub context_lines: usize,
    pub top_k_vision_points: usize,
    pub return_token_scores: bool,
    pub return_per_head: bool,
    pub custom_profile: Option<SpotlightHeadProfile>,
}

#[derive(Debug, Clone)]
pub struct SpotlightOutput {
    /// `[n_queries][n_spans]` normalized `[0, 1]` scores.
    pub query_scores: Vec<Vec<f32>>,
    /// `[n_queries][n_spans]` raw unnormalized attention mass.
    pub query_raw_scores: Vec<Vec<f32>>,
    /// `[n_queries][n_images]` 2D spatial vision heatmaps (empty if no images).
    pub vision_heatmaps: Vec<Vec<VisionHeatmap>>,
    /// Optional token-budget folding summary (computed for query 0 or max-over-queries).
    pub folded: Option<FoldedOutput>,
    /// Optional raw per-token scores `[n_queries][ctx_len]`.
    pub token_scores: Option<Vec<Vec<f32>>>,
    /// Optional per-(layer, head) pooled span scores for head calibration (query 0).
    pub per_head_scores: Option<Vec<PerHeadLayerScores>>,
    pub layers_run: usize,
    pub total_layers: usize,
    pub input_tokens: usize,
    pub context_tokens: usize,
    pub prefill_ms: f64,
    pub score_ms: f64,
}

// ======================================================================================
// Pure-Rust Pooling, Normalization, Folding, and Spatial Grounding Helpers
// ======================================================================================

pub fn pool_span(tok_scores: &[f32], ctx_start: usize, tok_start: usize, tok_end: usize, mode: SpanPoolMode) -> f32 {
    let s = tok_start.saturating_sub(ctx_start).min(tok_scores.len());
    let e = tok_end.saturating_sub(ctx_start).min(tok_scores.len());
    if s >= e {
        return 0.0;
    }
    let slice = &tok_scores[s..e];
    match mode {
        SpanPoolMode::Max => slice.iter().copied().fold(0.0f32, f32::max),
        SpanPoolMode::Mean => slice.iter().copied().sum::<f32>() / (slice.len() as f32),
        SpanPoolMode::TopKMean(k) => {
            let k = k.max(1).min(slice.len());
            let mut vals: Vec<f32> = slice.to_vec();
            vals.sort_by(|a, b| b.total_cmp(a));
            vals[..k].iter().copied().sum::<f32>() / (k as f32)
        }
        SpanPoolMode::MaxPlusMean => {
            let mx = slice.iter().copied().fold(0.0f32, f32::max);
            let k = 3usize.min(slice.len());
            let mut vals: Vec<f32> = slice.to_vec();
            vals.sort_by(|a, b| b.total_cmp(a));
            let topk = vals[..k].iter().copied().sum::<f32>() / (k as f32);
            0.7 * mx + 0.3 * topk
        }
    }
}

pub fn pool_all_spans(tok_scores: &[f32], ctx_start: usize, spans: &[SpotlightSpan], mode: SpanPoolMode) -> Vec<f32> {
    spans.iter().map(|sp| pool_span(tok_scores, ctx_start, sp.tok_start, sp.tok_end, mode)).collect()
}

pub fn normalize_scores(raw: &[f32]) -> Vec<f32> {
    let peak = raw.iter().copied().fold(0.0f32, f32::max);
    if peak <= 1e-12 || !peak.is_finite() {
        return vec![0.0; raw.len()];
    }
    raw.iter().map(|&v| (v.max(0.0) / peak).clamp(0.0, 1.0)).collect()
}

/// Select the highest-scoring spans (+ `context_lines` neighboring spans) fitting inside `budget_tokens`.
pub fn fold_spans_to_budget(
    spans: &[SpotlightSpan],
    scores: &[f32],
    budget_tokens: usize,
    context_lines: usize,
) -> FoldedOutput {
    let total_tokens: usize = spans.iter().map(|s| s.tok_end.saturating_sub(s.tok_start)).sum();
    if spans.is_empty() || budget_tokens == 0 {
        return FoldedOutput {
            kept_indices: Vec::new(),
            folded_ranges: if spans.is_empty() {
                Vec::new()
            } else {
                vec![FoldedRange { start_index: 0, end_index: spans.len() - 1, count: spans.len() }]
            },
            kept_tokens: 0,
            total_tokens,
            reduction_pct: if total_tokens > 0 { 100.0 } else { 0.0 },
        };
    }

    let mut order: Vec<usize> = (0..spans.len()).collect();
    order.sort_by(|&a, &b| {
        scores
            .get(b)
            .copied()
            .unwrap_or(0.0)
            .total_cmp(&scores.get(a).copied().unwrap_or(0.0))
            .then_with(|| a.cmp(&b))
    });

    let mut kept = BTreeSet::new();
    let mut kept_tokens = 0usize;
    for idx in order {
        let lo = idx.saturating_sub(context_lines);
        let hi = (idx + context_lines).min(spans.len() - 1);
        let mut add_toks = 0usize;
        for j in lo..=hi {
            if !kept.contains(&j) {
                add_toks += spans[j].tok_end.saturating_sub(spans[j].tok_start);
            }
        }
        if kept_tokens + add_toks <= budget_tokens || kept.is_empty() {
            for j in lo..=hi {
                if kept.insert(j) {
                    kept_tokens += spans[j].tok_end.saturating_sub(spans[j].tok_start);
                }
            }
        }
        if kept_tokens >= budget_tokens {
            break;
        }
    }

    let kept_indices: Vec<usize> = kept.iter().copied().collect();
    let mut folded_ranges = Vec::new();
    let mut cur_start: Option<usize> = None;
    for i in 0..spans.len() {
        if kept.contains(&i) {
            if let Some(s) = cur_start.take() {
                folded_ranges.push(FoldedRange { start_index: s, end_index: i - 1, count: i - s });
            }
        } else if cur_start.is_none() {
            cur_start = Some(i);
        }
    }
    if let Some(s) = cur_start {
        folded_ranges.push(FoldedRange { start_index: s, end_index: spans.len() - 1, count: spans.len() - s });
    }
    let reduction_pct = if total_tokens > 0 {
        ((1.0 - (kept_tokens as f64 / total_tokens as f64)) * 100.0).clamp(0.0, 100.0) as f32
    } else {
        0.0
    };
    FoldedOutput { kept_indices, folded_ranges, kept_tokens, total_tokens, reduction_pct }
}

/// Map vision-token attention scores onto a 2D `[grid_h, grid_w]` spatial heatmap + normalized
/// `(x, y)` click targets for zero-decode CUA grounding.
pub fn build_vision_heatmap(
    tok_scores: &[f32],
    ctx_start: usize,
    spec: &VisionGridSpec,
    top_k: usize,
) -> VisionHeatmap {
    let cells = spec.grid_h * spec.grid_w;
    let mut raw = vec![0.0f32; cells];
    let n_frames = spec.grid_t.max(1);
    for t in 0..n_frames {
        for idx in 0..cells {
            let pos = spec.tok_start + t * cells + idx;
            if pos >= ctx_start && pos < spec.tok_end {
                let rel = pos - ctx_start;
                if let Some(&v) = tok_scores.get(rel) {
                    if v > raw[idx] {
                        raw[idx] = v;
                    }
                }
            }
        }
    }
    let scores = normalize_scores(&raw);
    let mut order: Vec<usize> = (0..cells).collect();
    order.sort_by(|&a, &b| raw[b].total_cmp(&raw[a]).then_with(|| a.cmp(&b)));

    let gw = spec.grid_w.max(1) as f32;
    let gh = spec.grid_h.max(1) as f32;
    let top_points = order
        .into_iter()
        .take(top_k.max(1).min(cells))
        .map(|idx| {
            let row = idx / spec.grid_w.max(1);
            let col = idx % spec.grid_w.max(1);
            let x1 = (col as f32) / gw;
            let y1 = (row as f32) / gh;
            let x2 = ((col + 1) as f32) / gw;
            let y2 = ((row + 1) as f32) / gh;
            SpatialHotspot {
                x: 0.5 * (x1 + x2),
                y: 0.5 * (y1 + y2),
                box_xyxy: [x1, y1, x2, y2],
                row,
                col,
                score: scores[idx],
                raw_score: raw[idx],
            }
        })
        .collect();
    VisionHeatmap {
        image_index: spec.image_index,
        grid_h: spec.grid_h,
        grid_w: spec.grid_w,
        scores,
        top_points,
    }
}

// ======================================================================================
// Request Encoders (`POST /v1/spotlight`, `POST /v1/rerank`)
// ======================================================================================

fn encode_piece(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let enc = tok.encode(text, false).map_err(|e| anyhow!("tokenize spotlight piece: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

fn encode_query_suffix(tok: &Tokenizer, query: &str) -> Result<SpotlightQuery> {
    let prefix = "\n\nQuestion: ";
    let p_ids = encode_piece(tok, prefix)?;
    let q_ids = encode_piece(tok, query)?;
    let tail_ids = encode_piece(tok, "<|im_end|>\n<|im_start|>assistant\n")?;
    let mut token_ids = Vec::with_capacity(p_ids.len() + q_ids.len() + tail_ids.len());
    token_ids.extend_from_slice(&p_ids);
    let score_row_offset = token_ids.len();
    token_ids.extend_from_slice(&q_ids);
    token_ids.extend_from_slice(&tail_ids);
    ensure!(token_ids.len() > score_row_offset, "spotlight query tokenized to empty suffix");
    Ok(SpotlightQuery { query: query.to_string(), token_ids, score_row_offset })
}

/// Parse and tokenize a `POST /v1/spotlight` JSON request (supports `lines`, `text`, `chunks`,
/// `documents`, `turns`, single `query` or `queries`, optional `mm` / `vision_grids`, depth/signal/pool/fold).
pub fn encode_spotlight_request(
    tok: &Tokenizer,
    body: &Value,
    default_model: &str,
    max_ctx: usize,
    mm_preencoded: Option<(MultimodalInputs, Vec<u32>, Vec<VisionGridSpec>)>,
) -> Result<SpotlightRequest> {
    let obj = body.as_object().ok_or_else(|| anyhow!("spotlight request body must be a JSON object"))?;
    let model_name = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model)
        .to_string();
    let depth = match obj.get("depth") {
        Some(v) => SpotlightDepth::parse_value(v)?,
        None => SpotlightDepth::Low,
    };
    let signal = match obj.get("signal").and_then(Value::as_str) {
        Some(s) => SpotlightSignal::parse_str(s)?,
        None => SpotlightSignal::Attn,
    };
    let pool = match obj.get("pool").and_then(Value::as_str) {
        Some(s) => SpanPoolMode::parse_str(s)?,
        None => SpanPoolMode::MaxPlusMean,
    };
    let fold_budget_tokens = obj.get("fold_budget_tokens").and_then(Value::as_u64).map(|v| v as usize);
    let context_lines = obj.get("context_lines").and_then(Value::as_u64).unwrap_or(1) as usize;
    let top_k_vision_points = obj.get("top_k_vision_points").and_then(Value::as_u64).unwrap_or(5) as usize;
    let return_token_scores = obj.get("return_token_scores").and_then(Value::as_bool).unwrap_or(false);
    let return_per_head = obj.get("return_per_head").and_then(Value::as_bool).unwrap_or(false);
    let name = obj.get("name").and_then(Value::as_str).unwrap_or("context");

    let mut raw_queries: Vec<String> = Vec::new();
    if let Some(arr) = obj.get("queries").and_then(Value::as_array) {
        for q in arr {
            let s = q.as_str().ok_or_else(|| anyhow!("queries[] elements must be strings"))?;
            raw_queries.push(s.to_string());
        }
    } else if let Some(q) = obj.get("query").and_then(Value::as_str) {
        raw_queries.push(q.to_string());
    } else {
        raw_queries.push(DEFAULT_SPOTLIGHT_QUERY.to_string());
    }
    ensure!(!raw_queries.is_empty(), "spotlight requires at least one query");
    let queries: Vec<SpotlightQuery> = raw_queries
        .iter()
        .map(|q| encode_query_suffix(tok, q))
        .collect::<Result<Vec<_>>>()?;
    let max_q_len = queries.iter().map(|q| q.token_ids.len()).max().unwrap_or(0);

    let header = format!(
        "<|im_start|>system\nYou are reading {name}. Focus on the exact parts relevant to the question.<|im_end|>\n<|im_start|>user\n"
    );
    let mut context_ids = encode_piece(tok, &header)?;
    let ctx_start = context_ids.len();

    let mut spans: Vec<SpotlightSpan> = Vec::new();
    let mut vision_grids: Vec<VisionGridSpec> = Vec::new();
    let mut mm_out: Option<MultimodalInputs> = None;

    if let Some((mut mm, mm_toks, mut grids)) = mm_preencoded {
        let shift = context_ids.len();
        for sp in &mut mm.spans {
            sp.tok_start += shift;
        }
        for g in &mut grids {
            g.tok_start += shift;
            g.tok_end += shift;
        }
        let mut full_pos_3d: Vec<[i32; 3]> = (0..shift as i32).map(|p| [p, p, p]).collect();
        for p in &mm.pos_3d {
            full_pos_3d.push([p[0] + shift as i32, p[1] + shift as i32, p[2] + shift as i32]);
        }
        mm.pos_3d = full_pos_3d;
        context_ids.extend_from_slice(&mm_toks);
        vision_grids = grids;
        mm_out = Some(mm);
    }

    let mut push_span = |index: usize, label: Option<String>, line_no: Option<usize>, content: &str, sep: &str| -> Result<()> {
        // Tokenize `sep` separately between spans rather than prepending it to `content`:
        // prepending `"\n"` puts line `i-1`'s newline terminator inside `spans[i].tok_start`,
        // which absorbs causal summary attention mass from line `i-1` into `spans[i]` (P0-7).
        if !(index == 0 && vision_grids.is_empty()) && !sep.is_empty() {
            let sep_ids = encode_piece(tok, sep)?;
            context_ids.extend_from_slice(&sep_ids);
        }
        let ids = encode_piece(tok, content)?;
        let tok_start = context_ids.len();
        context_ids.extend_from_slice(&ids);
        let tok_end = context_ids.len();
        spans.push(SpotlightSpan { index, label, tok_start, tok_end, line_no });
        Ok(())
    };

    if let Some(lines) = obj.get("lines").and_then(Value::as_array) {
        for (i, item) in lines.iter().enumerate() {
            let s = item.as_str().ok_or_else(|| anyhow!("lines[{i}] must be a string"))?;
            push_span(i, None, Some(i + 1), s, "\n")?;
        }
    } else if let Some(text) = obj.get("text").and_then(Value::as_str) {
        for (i, line) in text.split('\n').enumerate() {
            push_span(i, None, Some(i + 1), line, "\n")?;
        }
    } else if let Some(chunks) = obj.get("chunks").or_else(|| obj.get("documents")).and_then(Value::as_array) {
        for (i, item) in chunks.iter().enumerate() {
            let (label, content) = if let Some(s) = item.as_str() {
                (Some(format!("doc_{i}")), s.to_string())
            } else if let Some(m) = item.as_object() {
                let txt = m
                    .get("text")
                    .or_else(|| m.get("content"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| anyhow!("chunks[{i}] object missing text/content"))?;
                let lbl = m.get("id").or_else(|| m.get("title")).and_then(Value::as_str).map(ToString::to_string);
                (lbl.or_else(|| Some(format!("doc_{i}"))), txt.to_string())
            } else {
                bail!("chunks[{i}] must be a string or object with text/content");
            };
            let formatted = format!("[{i}] {content}");
            push_span(i, label, None, &formatted, "\n---\n")?;
        }
    } else if let Some(turns) = obj.get("turns").and_then(Value::as_array) {
        for (i, item) in turns.iter().enumerate() {
            let m = item.as_object().ok_or_else(|| anyhow!("turns[{i}] must be an object"))?;
            let role = m.get("role").and_then(Value::as_str).unwrap_or("turn");
            let content = m.get("content").and_then(Value::as_str).unwrap_or("");
            let formatted = format!("[T{i} {role}] {content}");
            push_span(i, Some(format!("T{i}")), None, &formatted, "\n")?;
        }
    } else if vision_grids.is_empty() {
        bail!("spotlight requires one of: lines, text, chunks, documents, turns, or image/images");
    }

    let ctx_end = context_ids.len();
    ensure!(ctx_end > ctx_start, "spotlight context tokenized to 0 tokens");
    ensure!(
        ctx_end + max_q_len <= max_ctx,
        "spotlight total tokens {} exceeds max_ctx {max_ctx}",
        ctx_end + max_q_len
    );

    if let Some(ref mut mm) = mm_out {
        let mut next_p = mm
            .pos_3d
            .iter()
            .flat_map(|p| p.iter().copied())
            .max()
            .map_or(0, |m| m + 1);
        while mm.pos_3d.len() < context_ids.len() {
            mm.pos_3d.push([next_p, next_p, next_p]);
            next_p += 1;
        }
        mm.rope_delta = next_p - context_ids.len() as i32;
    }

    Ok(SpotlightRequest {
        model_name,
        context_ids,
        ctx_start,
        ctx_end,
        spans,
        vision_grids,
        mm: mm_out,
        queries,
        depth,
        signal,
        pool,
        fold_budget_tokens,
        context_lines,
        top_k_vision_points,
        return_token_scores,
        return_per_head,
        custom_profile: None,
    })
}

/// Translate Cohere/Jina-compatible `POST /v1/rerank` JSON into a single-pass `SpotlightRequest`.
pub fn encode_rerank_request(
    tok: &Tokenizer,
    body: &Value,
    default_model: &str,
    max_ctx: usize,
) -> Result<(SpotlightRequest, Vec<String>, Option<usize>, bool)> {
    let obj = body.as_object().ok_or_else(|| anyhow!("rerank body must be a JSON object"))?;
    let query = obj
        .get("query")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("rerank requires non-empty string `query`"))?;
    let docs_val = obj
        .get("documents")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("rerank requires array `documents`"))?;
    ensure!(!docs_val.is_empty(), "rerank `documents` must be non-empty");
    let mut docs = Vec::with_capacity(docs_val.len());
    for (i, d) in docs_val.iter().enumerate() {
        if let Some(s) = d.as_str() {
            docs.push(s.to_string());
        } else if let Some(s) = d.as_object().and_then(|m| m.get("text").or_else(|| m.get("content"))).and_then(Value::as_str) {
            docs.push(s.to_string());
        } else {
            bail!("documents[{i}] must be a string or object with `text`");
        }
    }
    let top_n = obj.get("top_n").and_then(Value::as_u64).map(|v| v as usize);
    let return_documents = obj.get("return_documents").and_then(Value::as_bool).unwrap_or(false);

    let mut spot_body = Map::new();
    if let Some(m) = obj.get("model") {
        spot_body.insert("model".into(), m.clone());
    }
    spot_body.insert("name".into(), json!("documents"));
    spot_body.insert("query".into(), json!(query));
    spot_body.insert("documents".into(), Value::Array(docs.iter().map(|s| json!(s)).collect()));
    if let Some(d) = obj.get("depth") {
        spot_body.insert("depth".into(), d.clone());
    }
    if let Some(s) = obj.get("signal") {
        spot_body.insert("signal".into(), s.clone());
    }
    if let Some(p) = obj.get("pool") {
        spot_body.insert("pool".into(), p.clone());
    }
    let req = encode_spotlight_request(tok, &Value::Object(spot_body), default_model, max_ctx, None)?;
    Ok((req, docs, top_n, return_documents))
}

/// Filtering and output-budget options for `POST /v1/spotlight/lines` (Mission #10d tool-output line scorer).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpotlightLinesOptions {
    pub top_k: Option<usize>,
    pub min_score: f32,
    pub max_chars: Option<usize>,
    pub max_lines: Option<usize>,
    pub context_lines: usize,
    pub line_numbers: bool,
}

impl Default for SpotlightLinesOptions {
    fn default() -> Self {
        Self {
            top_k: None,
            min_score: 0.0,
            max_chars: None,
            max_lines: None,
            context_lines: 1,
            line_numbers: true,
        }
    }
}

/// Parse and tokenize `POST /v1/spotlight/lines` JSON into a single-pass `SpotlightRequest`
/// defaulting to `depth="low"` (L11 = 12/40 layers on dedicated uncacheable `aux_slot`).
pub fn encode_spotlight_lines_request(
    tok: &Tokenizer,
    body: &Value,
    default_model: &str,
    max_ctx: usize,
) -> Result<(SpotlightRequest, Vec<String>, SpotlightLinesOptions)> {
    let obj = body.as_object().ok_or_else(|| anyhow!("spotlight/lines body must be a JSON object"))?;
    let lines: Vec<String> = if let Some(arr) = obj.get("lines").and_then(Value::as_array) {
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let s = item.as_str().ok_or_else(|| anyhow!("lines[{i}] must be a string"))?;
            out.push(s.to_string());
        }
        out
    } else if let Some(text) = obj.get("text").and_then(Value::as_str) {
        text.split('\n').map(ToString::to_string).collect()
    } else {
        bail!("spotlight/lines requires `text` or `lines`");
    };
    ensure!(!lines.is_empty(), "spotlight/lines input must contain at least one line");

    let top_k = obj.get("top_k").and_then(Value::as_u64).map(|v| v as usize);
    let min_score = obj.get("min_score").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    ensure!(min_score.is_finite() && (0.0..=1.0).contains(&min_score), "min_score must be in [0.0, 1.0]");
    let max_chars = obj.get("max_chars").and_then(Value::as_u64).map(|v| v as usize);
    let max_lines = obj.get("max_lines").and_then(Value::as_u64).map(|v| v as usize);
    let context_lines = obj.get("context_lines").and_then(Value::as_u64).unwrap_or(1) as usize;
    let line_numbers = obj.get("line_numbers").and_then(Value::as_bool).unwrap_or(true);

    let mut spot_body = Map::new();
    if let Some(m) = obj.get("model") {
        spot_body.insert("model".into(), m.clone());
    }
    spot_body.insert(
        "name".into(),
        obj.get("name").cloned().unwrap_or_else(|| json!("tool_output")),
    );
    spot_body.insert("lines".into(), Value::Array(lines.iter().map(|s| json!(s)).collect()));
    if let Some(qs) = obj.get("queries") {
        spot_body.insert("queries".into(), qs.clone());
    } else if let Some(q) = obj.get("query") {
        spot_body.insert("query".into(), q.clone());
    } else {
        spot_body.insert("query".into(), json!(DEFAULT_SPOTLIGHT_QUERY));
    }
    spot_body.insert("depth".into(), obj.get("depth").cloned().unwrap_or_else(|| json!("low")));
    if let Some(sig) = obj.get("signal") {
        spot_body.insert("signal".into(), sig.clone());
    }
    if let Some(pool) = obj.get("pool") {
        spot_body.insert("pool".into(), pool.clone());
    }
    spot_body.insert("context_lines".into(), json!(context_lines));

    let req = encode_spotlight_request(tok, &Value::Object(spot_body), default_model, max_ctx, None)?;
    let opts = SpotlightLinesOptions {
        top_k,
        min_score,
        max_chars,
        max_lines,
        context_lines,
        line_numbers,
    };
    Ok((req, lines, opts))
}

/// Format ranked + budget-filtered tool-output lines for `POST /v1/spotlight/lines`.
pub fn format_spotlight_lines_json(
    lines: &[String],
    req: &SpotlightRequest,
    out: &SpotlightOutput,
    opts: &SpotlightLinesOptions,
) -> Value {
    let n = lines.len();
    let mut scores = vec![0.0_f32; n];
    let mut raw_scores = vec![0.0_f32; n];
    for q_sc in &out.query_scores {
        for (i, &v) in q_sc.iter().enumerate().take(n) {
            if v > scores[i] {
                scores[i] = v;
            }
        }
    }
    for q_raw in &out.query_raw_scores {
        for (i, &v) in q_raw.iter().enumerate().take(n) {
            if v > raw_scores[i] {
                raw_scores[i] = v;
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

    let seeds: Vec<usize> = order
        .iter()
        .copied()
        .filter(|&idx| scores[idx] >= opts.min_score)
        .take(opts.top_k.unwrap_or(n))
        .collect();

    let fmt_line_len = |idx: usize| -> usize {
        let base = lines[idx].len();
        if opts.line_numbers {
            // "{line_no}: {text}"
            let digits = ((idx + 1).max(1) as f64).log10().floor() as usize + 1;
            digits + 2 + base
        } else {
            base
        }
    };

    let mut selected = BTreeSet::new();
    let mut used_chars = 0usize;
    let max_lines = opts.max_lines.unwrap_or(n);
    let max_chars = opts.max_chars.unwrap_or(usize::MAX);

    for seed in seeds {
        if selected.len() >= max_lines {
            break;
        }
        let lo = seed.saturating_sub(opts.context_lines);
        let hi = (seed + opts.context_lines).min(n.saturating_sub(1));
        let mut add_lines = 0usize;
        let mut add_chars = 0usize;
        for j in lo..=hi {
            if !selected.contains(&j) {
                add_lines += 1;
                add_chars += fmt_line_len(j) + usize::from(!selected.is_empty() || add_lines > 1);
            }
        }
        if selected.len() + add_lines <= max_lines && used_chars + add_chars <= max_chars {
            for j in lo..=hi {
                if selected.insert(j) {
                    used_chars += fmt_line_len(j) + usize::from(selected.len() > 1);
                }
            }
        } else if !selected.contains(&seed) {
            let single_chars = fmt_line_len(seed) + usize::from(!selected.is_empty());
            if (selected.len() + 1 <= max_lines && used_chars + single_chars <= max_chars) || selected.is_empty() {
                selected.insert(seed);
                used_chars += single_chars;
            }
        }
    }

    let selected_indices: Vec<usize> = selected.iter().copied().collect();
    let selected_lines: Vec<usize> = selected_indices.iter().map(|&i| i + 1).collect();

    let mut filtered_parts: Vec<String> = Vec::new();
    let mut prev_idx: Option<usize> = None;
    for &idx in &selected_indices {
        if let Some(p) = prev_idx {
            let gap = idx.saturating_sub(p + 1);
            if gap > 0 {
                filtered_parts.push(format!("... ({gap} lines omitted) ..."));
            }
        } else if idx > 0 {
            filtered_parts.push(format!("... ({idx} lines omitted) ..."));
        }
        if opts.line_numbers {
            filtered_parts.push(format!("{}: {}", idx + 1, lines[idx]));
        } else {
            filtered_parts.push(lines[idx].clone());
        }
        prev_idx = Some(idx);
    }
    if let Some(last) = prev_idx {
        let tail_gap = n.saturating_sub(last + 1);
        if tail_gap > 0 {
            filtered_parts.push(format!("... ({tail_gap} lines omitted) ..."));
        }
    }
    let filtered_text = filtered_parts.join("\n");

    let original_chars: usize = lines.iter().map(String::len).sum::<usize>() + n.saturating_sub(1);
    let filtered_chars = filtered_text.len();
    let compression_ratio = if original_chars > 0 {
        (filtered_chars as f64 / original_chars as f64) as f32
    } else {
        1.0
    };

    let rank_limit = opts.top_k.unwrap_or(n).min(n);
    let ranked_lines: Vec<Value> = order[..rank_limit]
        .iter()
        .map(|&idx| {
            json!({
                "index": idx,
                "line": idx + 1,
                "score": (f64::from(scores[idx]) * 10000.0).round() / 10000.0,
                "raw_score": raw_scores[idx],
                "selected": selected.contains(&idx),
                "text": lines[idx],
            })
        })
        .collect();

    json!({
        "object": "spotlight_lines",
        "model": req.model_name,
        "depth": req.depth.as_label(),
        "signal": req.signal.as_str(),
        "layers_run": out.layers_run,
        "total_layers": out.total_layers,
        "ranked_lines": ranked_lines,
        "selected_indices": selected_indices,
        "selected_lines": selected_lines,
        "filtered_text": filtered_text,
        "stats": {
            "total_lines": n,
            "kept_lines": selected_indices.len(),
            "omitted_lines": n.saturating_sub(selected_indices.len()),
            "original_chars": original_chars,
            "filtered_chars": filtered_chars,
            "compression_ratio": (f64::from(compression_ratio) * 10000.0).round() / 10000.0,
            "layers_run": out.layers_run,
            "total_layers": out.total_layers,
            "prefill_ms": (out.prefill_ms * 100.0).round() / 100.0,
            "score_ms": (out.score_ms * 100.0).round() / 100.0,
        },
        "usage": {
            "input_tokens": out.input_tokens,
            "context_tokens": out.context_tokens,
            "output_tokens": 0,
        }
    })
}

/// Build `VisionGridSpec` list from `MmSpan`s and `EncodedMedia` metadata.
pub fn build_vision_grids(spans: &[super::mm::MmSpan], grids_thw: &[Option<[i32; 3]>]) -> Vec<VisionGridSpec> {
    let mut out = Vec::new();
    let mut img_idx = 0usize;
    for (sp, g_opt) in spans.iter().zip(grids_thw.iter()) {
        if let Some([t, h, w]) = g_opt {
            let gh = (*h / QWEN4_SPATIAL_MERGE_SIZE).max(1) as usize;
            let gw = (*w / QWEN4_SPATIAL_MERGE_SIZE).max(1) as usize;
            let gt = (*t).max(1) as usize;
            if gt * gh * gw <= sp.len {
                out.push(VisionGridSpec {
                    image_index: img_idx,
                    tok_start: sp.tok_start,
                    tok_end: sp.tok_start + gt * gh * gw,
                    grid_t: gt,
                    grid_h: gh,
                    grid_w: gw,
                });
                img_idx += 1;
            }
        }
    }
    out
}

// ======================================================================================
// Shared-Backbone Embeddings (`POST /v1/embeddings`) + Optional Frozen-Backbone Sidecar
// ======================================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmbedMode {
    /// Prefer `--embed-sidecar` if loaded, else `NcmSidecar` (`concept`), else `HiddenLast`.
    Auto,
    /// Project through loaded `NcmSidecar` (`target_encoder` or `predictor`) into `512-d` $S^{511}$.
    Concept,
    /// Project through dedicated frozen-backbone `--embed-sidecar` contrastive head.
    Sidecar,
    /// L2-normalized last-token hidden state at `stop_layer` (explicit causal-LLM fallback).
    HiddenLast,
    /// L2-normalized mean-pooled hidden state at `stop_layer`.
    HiddenMean,
}

impl Default for EmbedMode {
    fn default() -> Self {
        Self::Auto
    }
}

impl EmbedMode {
    pub fn parse_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "concept" | "ncm" | "latent" | "self_rag" => Ok(Self::Concept),
            "sidecar" | "contrastive" | "embed_sidecar" => Ok(Self::Sidecar),
            "hidden_last" | "last" | "eos" => Ok(Self::HiddenLast),
            "hidden_mean" | "mean" => Ok(Self::HiddenMean),
            other => bail!("unsupported embedding mode {other:?}; expected auto, concept, sidecar, hidden_last, or hidden_mean"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedSidecarConfig {
    pub d_model: usize,
    pub d_mid: usize,
    pub d_embed: usize,
    #[serde(default = "default_embed_eps")]
    pub rms_eps: f32,
    #[serde(default)]
    pub stop_layer: Option<usize>,
    #[serde(default = "default_space_id")]
    pub space_id: String,
    #[serde(default = "default_pool_last")]
    pub pool: String,
}

fn default_embed_eps() -> f32 { 1e-6 }
fn default_space_id() -> String { "hua35b_embed_v1".to_string() }
fn default_pool_last() -> String { "last".to_string() }

/// Lightweight frozen-backbone contrastive embedding projector (`RMSNorm + SwiGLU -> L2Norm`).
/// Fits in ~10–25 MB BF16 alongside the shared `Hua-35B` trunk.
pub struct EmbedSidecar {
    pub cfg: EmbedSidecarConfig,
    norm: DeviceVec,
    gate: DeviceLinear,
    up: DeviceLinear,
    down: DeviceLinear,
    scratch_xn: DeviceBuffer,
    scratch_gate: DeviceBuffer,
    scratch_up: DeviceBuffer,
    scratch_out: DeviceBuffer,
    scratch_bf16: DeviceBuffer,
    cap_rows: usize,
    pub bytes: usize,
}

fn read_st_f32_vec(st: &SafeTensors<'_>, name: &str, expected: usize) -> Result<Vec<f32>> {
    let t = st.tensor(name).with_context(|| format!("missing tensor {name} in embed sidecar"))?;
    let n: usize = t.shape().iter().product();
    ensure!(n == expected, "embed sidecar {name} len {n} != expected {expected}");
    let mut out = Vec::with_capacity(n);
    match t.dtype() {
        Dtype::F32 => {
            for c in t.data().chunks_exact(4) {
                out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
        }
        Dtype::BF16 => {
            for c in t.data().chunks_exact(2) {
                out.push(bf16::from_le_bytes([c[0], c[1]]).to_f32());
            }
        }
        other => bail!("unsupported dtype {other:?} for {name}"),
    }
    Ok(out)
}

fn load_st_linear(st: &SafeTensors<'_>, name: &str, n_out: usize, k_in: usize) -> Result<DeviceLinear> {
    let t = st.tensor(name).with_context(|| format!("missing linear {name} in embed sidecar"))?;
    ensure!(t.shape() == [n_out, k_in], "embed sidecar {name} shape {:?} != [{n_out}, {k_in}]", t.shape());
    match t.dtype() {
        Dtype::BF16 => DeviceLinear::from_bf16_bytes(t.data(), n_out, k_in),
        Dtype::F32 => {
            let mut bf = Vec::with_capacity(n_out * k_in * 2);
            for c in t.data().chunks_exact(4) {
                let v = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                bf.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            DeviceLinear::from_bf16_bytes(&bf, n_out, k_in)
        }
        other => bail!("unsupported dtype {other:?} for embed linear {name}"),
    }
}

impl EmbedSidecar {
    pub fn open_config(path: &Path, arch: &ArchConfig) -> Result<(PathBuf, EmbedSidecarConfig)> {
        let (tp, json_fb) = if path.is_dir() {
            let primary = path.join("embed_sidecar.safetensors");
            let alt = path.join("embed.safetensors");
            let p = if primary.is_file() { primary } else { alt };
            ensure!(p.is_file(), "missing embed_sidecar.safetensors in {}", path.display());
            (p, path.join("embed_config.json"))
        } else {
            ensure!(path.is_file(), "embed sidecar not found: {}", path.display());
            (path.to_owned(), path.with_file_name("embed_config.json"))
        };
        let raw = fs::read(&tp).with_context(|| format!("reading {}", tp.display()))?;
        let (_, meta) = SafeTensors::read_metadata(&raw)?;
        let cfg: EmbedSidecarConfig = if let Some(s) = meta.metadata().as_ref().and_then(|m| m.get("embed_config")) {
            serde_json::from_str(s).context("parsing __metadata__[\"embed_config\"]")?
        } else if json_fb.is_file() {
            serde_json::from_str(&fs::read_to_string(&json_fb)?).context("parsing embed_config.json")?
        } else {
            bail!("embed sidecar {} missing embed_config metadata or embed_config.json", tp.display());
        };
        ensure!(cfg.d_model == arch.hidden_size, "embed sidecar d_model {} != arch hidden_size {}", cfg.d_model, arch.hidden_size);
        ensure!(cfg.d_mid > 0 && cfg.d_embed > 0, "embed sidecar dims must be > 0");
        Ok((tp, cfg))
    }

    pub fn load(path: &Path, arch: &ArchConfig, max_rows: usize) -> Result<Self> {
        let (tp, cfg) = Self::open_config(path, arch)?;
        let raw = fs::read(&tp)?;
        let st = SafeTensors::deserialize(&raw)?;
        let norm_v = read_st_f32_vec(&st, "proj.norm_weight", cfg.d_model)?;
        let norm = DeviceVec::from_slice(&norm_v)?;
        let gate = load_st_linear(&st, "proj.gate_proj", cfg.d_mid, cfg.d_model)?;
        let up = load_st_linear(&st, "proj.up_proj", cfg.d_mid, cfg.d_model)?;
        let down = load_st_linear(&st, "proj.down_proj", cfg.d_embed, cfg.d_mid)?;
        let cap_rows = max_rows.max(1);
        let bytes = norm.buf.bytes() + gate.bytes() + up.bytes() + down.bytes();
        Ok(Self {
            scratch_xn: DeviceBuffer::alloc(cap_rows * cfg.d_model * 4)?,
            scratch_gate: DeviceBuffer::alloc(cap_rows * cfg.d_mid * 4)?,
            scratch_up: DeviceBuffer::alloc(cap_rows * cfg.d_mid * 4)?,
            scratch_out: DeviceBuffer::alloc(cap_rows * cfg.d_embed * 4)?,
            scratch_bf16: DeviceBuffer::alloc(cap_rows * cfg.d_model.max(cfg.d_mid) * 2)?,
            cfg,
            norm,
            gate,
            up,
            down,
            cap_rows,
            bytes,
        })
    }

    /// Project host FP32 hidden rows `[rows, d_model]` into L2-normalized `[rows, d_embed]`.
    pub fn project_host(&self, hidden: &[f32], rows: usize, stream: &Stream, blas: &Cublas) -> Result<Vec<f32>> {
        let d = self.cfg.d_model;
        let m = self.cfg.d_mid;
        let e = self.cfg.d_embed;
        ensure!(hidden.len() == rows * d, "hidden len {} != rows({rows}) * d({d})", hidden.len());
        let mut out = vec![0.0f32; rows * e];
        let mut off = 0usize;
        while off < rows {
            let chunk = (rows - off).min(self.cap_rows);
            unsafe {
                stream.h2d(
                    self.scratch_xn.ptr(),
                    hidden[off * d..(off + chunk) * d].as_ptr().cast(),
                    chunk * d * 4,
                )?;
            }
            let st = stream.raw();
            kcheck(
                unsafe {
                    ffi::zf_rmsnorm(
                        self.scratch_xn.as_ptr(),
                        d as i32,
                        self.norm.ptr(),
                        1,
                        0.0,
                        chunk as i32,
                        d as i32,
                        self.cfg.rms_eps,
                        self.scratch_xn.as_ptr(),
                        d as i32,
                        st,
                    )
                },
                "zf_rmsnorm(embed_sidecar)",
            )?;
            kcheck(
                unsafe {
                    ffi::zf_f32_to_bf16(
                        self.scratch_xn.as_ptr(),
                        d as i32,
                        chunk as i32,
                        d as i32,
                        self.scratch_bf16.as_ptr(),
                        d as i32,
                        st,
                    )
                },
                "zf_f32_to_bf16(embed_sidecar)",
            )?;
            blas.gemm_bf16_f32_nt(chunk, m, d, self.scratch_bf16.as_ptr(), d, self.gate.zf().data.cast(), d, self.scratch_gate.as_ptr(), m, 0.0)?;
            blas.gemm_bf16_f32_nt(chunk, m, d, self.scratch_bf16.as_ptr(), d, self.up.zf().data.cast(), d, self.scratch_up.as_ptr(), m, 0.0)?;
            kcheck(
                unsafe {
                    ffi::zf_silu_mul(
                        self.scratch_gate.as_ptr(),
                        m as i32,
                        self.scratch_up.as_ptr(),
                        m as i32,
                        chunk as i32,
                        m as i32,
                        self.scratch_gate.as_ptr(),
                        m as i32,
                        self.scratch_bf16.as_ptr(),
                        st,
                    )
                },
                "zf_silu_mul(embed_sidecar)",
            )?;
            blas.gemm_bf16_f32_nt(chunk, e, m, self.scratch_bf16.as_ptr(), m, self.down.zf().data.cast(), m, self.scratch_out.as_ptr(), e, 0.0)?;
            unsafe {
                stream.d2h(out[off * e..(off + chunk) * e].as_mut_ptr().cast(), self.scratch_out.ptr(), chunk * e * 4)?;
            }
            stream.synchronize()?;
            for r in 0..chunk {
                let row = &mut out[(off + r) * e..(off + r + 1) * e];
                let mut norm_buf = vec![0.0f32; e];
                if l2_normalize_into(row, &mut norm_buf).is_ok() {
                    row.copy_from_slice(&norm_buf);
                }
            }
            off += chunk;
        }
        Ok(out)
    }
}

#[derive(Debug, Clone)]
pub struct EmbedRequest {
    pub model_name: String,
    pub inputs: Vec<Vec<u32>>,
    pub mode: EmbedMode,
    pub stop_layer: Option<usize>,
    /// Optional `RDR` (Recursive Dense Retrieval, Brief 11) `LoopRes` recurrence depth (`R=1..4`).
    /// `None` / `Some(1)` uses fast `stop_layer` early-exit for doc indexing; `Some(2..=4)` executes
    /// full `LoopRes` (`loopres_exit_attn` + Coda + `hc_pre`) before `embed_sidecar` pooling.
    pub loop_steps: Option<usize>,
    pub dimensions: Option<usize>,
    pub return_zlc1: bool,
    pub zlc1_format: ClipboardFormat,
}

/// Resolved trunk execution plan for `run_embed`, separating fast `R=1` early-exit doc indexing
/// from `R=2..4` `RDR` post-`LoopRes` multi-hop query refinement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbedExecutionPlan {
    pub stop_layer: Option<usize>,
    pub num_loops: usize,
    pub layers_run: usize,
}

/// Resolve `(stop_layer, num_loops, layers_run)` for an `EmbedRequest`.
/// When `req_loop_steps >= 2` and a `LoopRes` sidecar is active (`max_loop_steps >= 2`),
/// early-exit `stop_layer` is cleared (`None`) so `launch_loopres(skip_lm=true)` executes
/// `loopres_exit_attn` + Coda + `hc_pre` into `s.mixed` before `embed_sidecar` pooling.
pub fn resolve_embed_plan(
    req_stop_layer: Option<usize>,
    req_loop_steps: Option<usize>,
    sidecar_stop_layer: Option<usize>,
    last_layer: usize,
    max_loop_steps: usize,
) -> EmbedExecutionPlan {
    let requested_r = req_loop_steps.unwrap_or(1).max(1);
    if requested_r >= 2 && max_loop_steps >= 2 {
        let r = requested_r.min(max_loop_steps);
        return EmbedExecutionPlan {
            stop_layer: None,
            num_loops: r,
            layers_run: last_layer + 1,
        };
    }
    let stop = req_stop_layer.or(sidecar_stop_layer).unwrap_or(last_layer).min(last_layer);
    EmbedExecutionPlan {
        stop_layer: Some(stop),
        num_loops: 1,
        layers_run: stop + 1,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedItemOutput {
    pub index: usize,
    pub embedding: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zlc1: Option<ClipboardBlob>,
}

#[derive(Debug, Clone)]
pub struct EmbedOutput {
    pub items: Vec<EmbedItemOutput>,
    pub resolved_mode: String,
    pub space_id: String,
    pub dimensions: usize,
    pub layers_run: usize,
    pub loop_steps_used: usize,
    pub input_tokens: usize,
    pub prefill_ms: f64,
}

/// Normalize + optionally Matryoshka-truncate an embedding vector and optionally wrap in `ZLC1`.
pub fn finalize_embedding(
    raw: &[f32],
    dimensions: Option<usize>,
    space_id: &str,
    return_zlc1: bool,
    zlc1_format: ClipboardFormat,
) -> Result<(Vec<f32>, Option<ClipboardBlob>)> {
    let dim = dimensions.map_or(raw.len(), |d| d.min(raw.len())).max(1);
    let mut unit = vec![0.0f32; dim];
    if l2_normalize_into(&raw[..dim], &mut unit).is_err() {
        unit.fill(0.0);
        unit[0] = 1.0;
    }
    let zlc1 = if return_zlc1 {
        let can_q4 = dim.is_power_of_two() && dim >= super::clipboard::Q4_GROUP_SIZE;
        let fmt = if zlc1_format == ClipboardFormat::Q4rht && !can_q4 {
            ClipboardFormat::Bf16
        } else {
            zlc1_format
        };
        let bytes = encode_slots(&unit, dim, fmt)?;
        let id = content_address(space_id, fmt, dim, 1, &bytes);
        Some(ClipboardBlob {
            v: CLIPBOARD_WIRE_VERSION,
            id,
            space_id: space_id.to_string(),
            fmt,
            dim,
            n_slots: 1,
            data: Some(base64::engine::general_purpose::STANDARD.encode(&bytes)),
            gloss: String::new(),
            tags: Vec::new(),
            symbols: Vec::new(),
            session_id: None,
            repo_state_hash: None,
            entity_keys: Vec::new(),
            superseded_by: None,
            verifier_reward: 0.0,
            verifier_confidence: 1.0,
            verifier_label: 0,
            verified_step: 0,
            reuse_wins: 0,
        })
    } else {
        None
    };
    Ok((unit, zlc1))
}

// ======================================================================================
// Unified Zero-Decode State Probe (`POST /v1/state/probe`)
// ======================================================================================

/// Continuous latent-space actionability & uncertainty signals read from `NcmSidecar` (0 decode).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentActionabilitySignals {
    pub halt_logit: f32,
    pub halt_prob: f32,
    pub drift_energy: f32,
    pub surprise_energy: f32,
    pub ebm_energy: f32,
    pub cram_energy: f32,
}

#[derive(Debug, Clone)]
pub struct StateProbeRequest {
    pub model_name: String,
    pub spotlight: Option<SpotlightRequest>,
    pub decision: Option<EncodedRecord>,
    pub include_embedding: bool,
    pub embed_mode: EmbedMode,
    pub embed_dimensions: Option<usize>,
    pub return_zlc1: bool,
    pub include_latent_signals: bool,
    /// Optional fallback tokens when `spotlight` and `decision` are both omitted.
    pub raw_tokens: Option<Vec<u32>>,
    pub depth: SpotlightDepth,
    /// Optional loaded C ABI plugins to invoke inside this single pass (`["*"]` = all loaded plugins).
    pub plugins: Vec<String>,
    /// Optional JSON params passed verbatim into `zf_plugin_ctx_t::params_json`.
    pub plugin_params_json: Option<String>,
}

#[derive(Debug, Clone)]
pub struct StateProbeOutput {
    pub spotlight: Option<SpotlightOutput>,
    pub decision: Option<DecisionOutput>,
    pub embedding: Option<EmbedItemOutput>,
    pub embedding_space: Option<String>,
    pub latent_signals: Option<LatentActionabilitySignals>,
    pub plugins: BTreeMap<String, crate::plugin::PluginInvokeOutput>,
    pub layers_run: usize,
    pub total_layers: usize,
    pub input_tokens: usize,
    pub prefill_ms: f64,
    pub total_ms: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{
        Tokenizer,
        models::wordlevel::WordLevel,
        pre_tokenizers::split::{Split, SplitPattern},
    };

    fn make_line_test_tokenizer() -> Tokenizer {
        let toks = [
            "<unk>", "\n", " ", "fn", "main", "()", "{}", "let", "x", "=", "1;",
            "const", "HARD_TEMP_FLOOR", "0.6;", "format_elapsed", "ms", "What", "is", "set", "to?",
        ];
        let vocab = toks
            .iter()
            .enumerate()
            .map(|(i, t)| ((*t).to_string(), i as u32))
            .collect();
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("<unk>".to_string())
            .build()
            .unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_pre_tokenizer(Some(
            Split::new(
                SplitPattern::Regex(r"\n| |[^\s]+".to_string()),
                tokenizers::SplitDelimiterBehavior::Isolated,
                false,
            )
            .unwrap(),
        ));
        tok
    }

    #[test]
    fn p0_7_spotlight_spans_exclude_preceding_newline_separator() {
        let tok = make_line_test_tokenizer();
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

        let req = encode_spotlight_request(&tok, &body, "hua-test", 4096, None).unwrap();
        assert_eq!(req.spans.len(), 4);

        // Separator "\n" sits strictly between adjacent spans and is never attributed to spans[i].
        for i in 0..4 {
            let s = &req.spans[i];
            let slice = &req.context_ids[s.tok_start..s.tok_end];
            assert!(!slice.is_empty(), "span[{i}] must be non-empty");
            assert_ne!(slice[0], nl_id, "span[{i}] must not start with preceding newline separator");
            assert!(!slice.contains(&nl_id), "span[{i}] must not include newline separator tokens");
            if i > 0 {
                let prev = &req.spans[i - 1];
                let gap = &req.context_ids[prev.tok_end..s.tok_start];
                assert_eq!(gap, &[nl_id], "gap between span[{}] and span[{i}] must be exactly [\\n]", i - 1);
            }
        }

        // spans[2] aligns strictly to line 2's content tokens; spans[3] excludes line 2's "\n".
        let s2 = &req.context_ids[req.spans[2].tok_start..req.spans[2].tok_end];
        let s3 = &req.context_ids[req.spans[3].tok_start..req.spans[3].tok_end];
        assert!(s2.contains(&hard_id), "spans[2] must contain HARD_TEMP_FLOOR");
        assert!(!s2.contains(&fmt_id));
        assert!(s3.contains(&fmt_id), "spans[3] must contain format_elapsed");
        assert_ne!(s3[0], nl_id, "spans[3] must not start with line 2's trailing newline");
    }
}
