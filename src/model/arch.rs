//! Hua-35B (`Qwen4-35B-A3B-UpLoop`) architecture: exact constants, the bundle geometry
//! (`zinfer_meta.json` -> [`ArchConfig`]), the Hua loop configuration (`loop_config.json` ->
//! [`LoopConfig`]), the recurrent/KV cache slot maps and the per-request layer schedule.
//!
//! Every dimension the engine and the kernels use comes from [`ArchConfig`]; the `HUA35B_*`
//! constants are the production values (`ArchConfig::hua35b()`), verified 1:1 against
//! `models/Qwen4-35B-A3B/config.json`. Smaller self-consistent geometries (unit-test bundles) go
//! through the same validation.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

pub const HUA35B_HIDDEN: usize = 2048;
pub const HUA35B_HC_COUNT: usize = 4;
pub const HUA35B_HC_LOW_RANK: usize = 256;
pub const HUA35B_NUM_LAYERS: usize = 40;
pub const HUA35B_VOCAB: usize = 248_320;
pub const HUA35B_RMS_EPS: f32 = 1e-6;
pub const HUA35B_ROPE_THETA: f32 = 10_000_000.0;
pub const HUA35B_ROTARY_DIM: usize = 64;
pub const HUA35B_HEAD_DIM: usize = 256;
pub const HUA35B_Q_HEADS: usize = 16;
pub const HUA35B_KV_HEADS: usize = 2;
pub const HUA35B_INDEXER_HEADS: usize = 4;
pub const HUA35B_INDEXER_HEAD_DIM: usize = 128;
pub const HUA35B_INDEXER_RATIO: usize = 4;
pub const HUA35B_INDEXER_BUDGET: usize = 2048;
pub const HUA35B_GDN_K_HEADS: usize = 16;
pub const HUA35B_GDN_V_HEADS: usize = 32;
pub const HUA35B_GDN_HEAD_DIM: usize = 128;
pub const HUA35B_CONV_KERNEL: usize = 4;
pub const HUA35B_EXPERTS: usize = 256;
pub const HUA35B_TOP_K: usize = 8;
pub const HUA35B_MOE_INTER: usize = 512;
pub const HUA35B_SHARED_INTER: usize = 512;
pub const HUA35B_FULL_ATTN_INTERVAL: usize = 4;
pub const HUA35B_PLE_LAYER: usize = 1;
pub const HUA35B_PLE_NGRAM: usize = 3;
pub const HUA35B_PLE_HEADS_PER_NGRAM: usize = 8;
pub const HUA35B_PLE_HEAD_DIM: usize = 128;
pub const HUA35B_PLE_CONV_KERNEL: usize = 4;
pub const HUA35B_PLE_ROWS: u64 = 160_003_584;
pub const HUA35B_PLE_SHARDS: usize = 128;
pub const HUA35B_PLE_MULTIPLIERS: [u64; 3] = [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];
pub const HUA35B_PLE_HEAD_OFFSETS: [u64; 16] = [
    0,
    10_000_019,
    20_000_098,
    30_000_201,
    40_000_322,
    50_000_461,
    60_000_602,
    70_000_771,
    80_000_960,
    90_001_183,
    100_001_412,
    110_001_659,
    120_001_912,
    130_002_173,
    140_002_444,
    150_002_747,
];
pub const HUA35B_PLE_HEAD_VOCAB: [u64; 16] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189, 10_000_223, 10_000_229, 10_000_247,
    10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
];
pub const HUA35B_EOS: u32 = 248_044;
pub const HUA35B_IM_END: u32 = 248_046;
pub const HUA35B_IMAGE_TOKEN: u32 = 248_056;
pub const QWEN4_DEFAULT_MAX_POSITION_EMBEDDINGS: usize = 1_048_576;
/// Official Qwen4-35B-A3B default output token budget (README.md: 131,072 final output within 1M context).
pub const QWEN4_DEFAULT_MAX_TOKENS: usize = 131_072;
/// Official Qwen4-35B-A3B reasoning output token budget (README.md: 262,144 reasoning tokens).
pub const QWEN4_DEFAULT_REASONING_MAX_TOKENS: usize = 262_144;
pub const HUA35B_CORE_START: usize = 16;
pub const HUA35B_CORE_END: usize = 36;
pub const HUA35B_MAX_LOOPS: usize = 3;
pub const CRAM_SLOTS: usize = 16;
pub const CRAM_CLASSES: usize = 8;
pub const CRAM_DESCENT_STEPS: usize = 6;
pub const CRAM_STEP_SIZE: f32 = 0.25;
pub const ENERGY_HIDDEN: usize = 512;
pub const HALT_EMB_DIM: usize = 16;
/// Hard ceiling on `num_loops` the runtime accepts (`extra_body.num_loops`).
pub const MAX_LOOPS_LIMIT: usize = 6;

/// Kind of one physical decoder layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayerKind {
    /// Gated DeltaNet (`linear_attention`).
    #[serde(rename = "linear_attention")]
    Linear,
    /// Full-GQA attention with the native QSA indexer (`full_attention`).
    #[serde(rename = "full_attention")]
    Full,
}

/// PLE / Engram n-gram hash geometry (layer `ple_layer` only).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleGeometry {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    /// Width of one table row (128); a token gathers `n_heads()` rows -> `n_heads() * head_dim` = `hidden`.
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub rows: u64,
    pub shards: usize,
}

impl PleGeometry {
    pub fn hua35b() -> Self {
        Self {
            ngram_size: HUA35B_PLE_NGRAM,
            heads_per_ngram: HUA35B_PLE_HEADS_PER_NGRAM,
            head_dim: HUA35B_PLE_HEAD_DIM,
            conv_kernel: HUA35B_PLE_CONV_KERNEL,
            multipliers: HUA35B_PLE_MULTIPLIERS.to_vec(),
            head_offsets: HUA35B_PLE_HEAD_OFFSETS.to_vec(),
            head_vocab_sizes: HUA35B_PLE_HEAD_VOCAB.to_vec(),
            rows: HUA35B_PLE_ROWS,
            shards: HUA35B_PLE_SHARDS,
        }
    }

    /// Hash heads per token: `(ngram_size - 1) * heads_per_ngram` (16).
    pub fn n_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Gathered embedding width per token (`n_heads * head_dim`).
    pub fn embed_dim(&self) -> usize {
        self.n_heads() * self.head_dim
    }

    /// Causal conv dilation (the n-gram size).
    pub fn dilation(&self) -> usize {
        self.ngram_size
    }

    /// Conv history rows kept per sequence: `(conv_kernel - 1) * dilation`.
    pub fn conv_history(&self) -> usize {
        (self.conv_kernel - 1) * self.dilation()
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.ngram_size >= 2, "ple.ngram_size must be >= 2");
        ensure!(self.multipliers.len() == self.ngram_size, "ple.multipliers needs {} entries", self.ngram_size);
        ensure!(self.head_offsets.len() == self.n_heads(), "ple.head_offsets needs {} entries", self.n_heads());
        ensure!(self.head_vocab_sizes.len() == self.n_heads(), "ple.head_vocab_sizes needs {} entries", self.n_heads());
        ensure!(self.conv_kernel >= 1 && self.head_dim > 0 && self.shards > 0, "ple: conv_kernel, head_dim and shards must be > 0");
        for (h, (&off, &vs)) in self.head_offsets.iter().zip(&self.head_vocab_sizes).enumerate() {
            ensure!(vs > 0, "ple head {h} has an empty vocabulary");
            ensure!(off + vs <= self.rows, "ple head {h} range [{off}, {}) exceeds the {} table rows", off + vs, self.rows);
        }
        Ok(())
    }
}

/// Model geometry (`zinfer_meta.json` -> `arch`). All fields are required in the JSON so a bundle
/// is never silently interpreted with defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchConfig {
    pub hidden_size: usize,
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub vocab_size: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub rotary_dim: usize,
    pub head_dim: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_budget: usize,
    pub linear_k_heads: usize,
    pub linear_v_heads: usize,
    pub linear_k_dim: usize,
    pub linear_v_dim: usize,
    pub conv_kernel: usize,
    pub num_experts: usize,
    pub experts_per_tok: usize,
    pub moe_intermediate: usize,
    pub shared_intermediate: usize,
    pub layer_types: Vec<LayerKind>,
    pub ple_layer: Option<usize>,
    pub ple: Option<PleGeometry>,
    pub mtp_layers: usize,
    pub eos_token_id: u32,
    pub image_token_id: Option<u32>,
}

impl ArchConfig {
    /// The production Hua-35B / Qwen4-35B-A3B geometry.
    pub fn hua35b() -> Self {
        Self {
            hidden_size: HUA35B_HIDDEN,
            hc_count: HUA35B_HC_COUNT,
            hc_low_rank: HUA35B_HC_LOW_RANK,
            vocab_size: HUA35B_VOCAB,
            rms_eps: HUA35B_RMS_EPS,
            rope_theta: HUA35B_ROPE_THETA,
            rotary_dim: HUA35B_ROTARY_DIM,
            head_dim: HUA35B_HEAD_DIM,
            num_q_heads: HUA35B_Q_HEADS,
            num_kv_heads: HUA35B_KV_HEADS,
            indexer_heads: HUA35B_INDEXER_HEADS,
            indexer_head_dim: HUA35B_INDEXER_HEAD_DIM,
            indexer_compress_ratio: HUA35B_INDEXER_RATIO,
            indexer_budget: HUA35B_INDEXER_BUDGET,
            linear_k_heads: HUA35B_GDN_K_HEADS,
            linear_v_heads: HUA35B_GDN_V_HEADS,
            linear_k_dim: HUA35B_GDN_HEAD_DIM,
            linear_v_dim: HUA35B_GDN_HEAD_DIM,
            conv_kernel: HUA35B_CONV_KERNEL,
            num_experts: HUA35B_EXPERTS,
            experts_per_tok: HUA35B_TOP_K,
            moe_intermediate: HUA35B_MOE_INTER,
            shared_intermediate: HUA35B_SHARED_INTER,
            layer_types: (0..HUA35B_NUM_LAYERS)
                .map(|i| if (i + 1) % HUA35B_FULL_ATTN_INTERVAL == 0 { LayerKind::Full } else { LayerKind::Linear })
                .collect(),
            ple_layer: Some(HUA35B_PLE_LAYER),
            ple: Some(PleGeometry::hua35b()),
            mtp_layers: 1,
            eos_token_id: HUA35B_EOS,
            image_token_id: Some(HUA35B_IMAGE_TOKEN),
        }
    }

    pub fn num_layers(&self) -> usize {
        self.layer_types.len()
    }
    /// Concatenated hyper-connection width `hc_count * hidden_size` (8192).
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }
    /// Gated DeltaNet conv channels `[q | k | v]` (8192).
    pub fn gdn_conv_dim(&self) -> usize {
        2 * self.linear_k_heads * self.linear_k_dim + self.linear_v_heads * self.linear_v_dim
    }
    /// Gated DeltaNet value width (`z`, core output): 4096.
    pub fn gdn_value_dim(&self) -> usize {
        self.linear_v_heads * self.linear_v_dim
    }
    /// Query projection width: q and its sigmoid output gate interleaved per head (8192).
    pub fn q_proj_dim(&self) -> usize {
        2 * self.num_q_heads * self.head_dim
    }
    /// Attention output width before `o_proj` (4096).
    pub fn attn_out_dim(&self) -> usize {
        self.num_q_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.num_kv_heads * self.head_dim
    }
    /// QSA indexer projection rows: `indexer_heads * indexer_head_dim` queries + one key (640).
    pub fn indexer_qk_dim(&self) -> usize {
        (self.indexer_heads + 1) * self.indexer_head_dim
    }
    /// QSA blocks selected per query (`budget / compress_ratio` = 512).
    pub fn qsa_top_pools(&self) -> usize {
        self.indexer_budget / self.indexer_compress_ratio
    }
    pub fn kind(&self, layer: usize) -> LayerKind {
        self.layer_types[layer]
    }
    pub fn is_ple_layer(&self, layer: usize) -> bool {
        self.ple_layer == Some(layer)
    }
    pub fn linear_layers(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.num_layers()).filter(|&i| self.layer_types[i] == LayerKind::Linear)
    }
    pub fn full_layers(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.num_layers()).filter(|&i| self.layer_types[i] == LayerKind::Full)
    }
    /// Partial-RoPE inverse frequencies `theta^(-2i/rotary_dim)`, `i < rotary_dim / 2`.
    pub fn rope_inv_freq(&self) -> Vec<f32> {
        rope_inv_freq(self.rotary_dim, self.rope_theta)
    }

    /// Structural consistency checks shared by the production geometry and test bundles.
    pub fn validate(&self) -> Result<()> {
        let d = self.hidden_size;
        ensure!(d > 0 && d.is_multiple_of(128), "hidden_size {d} must be a positive multiple of 128 (group-128 quantisation)");
        ensure!(self.hc_count >= 2, "hc_count must be >= 2 (hyper-connections)");
        ensure!(self.hc_low_rank > 0 && self.hc_low_rank.is_multiple_of(128), "hc_low_rank must be a positive multiple of 128");
        ensure!(self.num_layers() > 0, "layer_types is empty");
        ensure!(self.vocab_size > 0, "vocab_size must be > 0");
        ensure!(self.head_dim > 0 && self.head_dim <= 256 && self.head_dim.is_multiple_of(32), "head_dim must be a multiple of 32 <= 256");
        ensure!(self.rotary_dim.is_multiple_of(2) && self.rotary_dim <= self.head_dim, "rotary_dim must be even and <= head_dim");
        ensure!(self.rotary_dim <= self.indexer_head_dim, "rotary_dim must fit the indexer head");
        ensure!(
            self.num_kv_heads > 0 && self.num_q_heads.is_multiple_of(self.num_kv_heads),
            "num_q_heads must be a multiple of num_kv_heads"
        );
        ensure!(self.indexer_compress_ratio >= 2, "indexer_compress_ratio must be >= 2");
        ensure!(
            crate::cuda::ffi::ZF_KV_BLOCK.is_multiple_of(self.indexer_compress_ratio),
            "indexer_compress_ratio must divide the KV block size {}",
            crate::cuda::ffi::ZF_KV_BLOCK
        );
        ensure!(self.indexer_budget.is_multiple_of(self.indexer_compress_ratio), "indexer_budget must be a multiple of the compress ratio");
        ensure!(
            self.indexer_head_dim.is_multiple_of(32) && self.indexer_head_dim <= 256,
            "indexer_head_dim must be a multiple of 32 <= 256"
        );
        ensure!(
            self.linear_k_heads > 0 && self.linear_v_heads.is_multiple_of(self.linear_k_heads),
            "linear_v_heads must be a multiple of linear_k_heads"
        );
        ensure!(self.linear_k_dim <= 128 && self.linear_v_dim <= 128, "Gated DeltaNet head dims must be <= 128");
        ensure!(self.conv_kernel >= 2, "conv_kernel must be >= 2");
        ensure!(self.experts_per_tok > 0 && self.experts_per_tok <= self.num_experts, "experts_per_tok must be in [1, num_experts]");
        for (what, k) in [
            ("hc_dim", self.hc_dim()),
            ("gdn value dim", self.gdn_value_dim()),
            ("attention output dim", self.attn_out_dim()),
            ("moe_intermediate", self.moe_intermediate),
            ("shared_intermediate", self.shared_intermediate),
        ] {
            ensure!(k.is_multiple_of(128), "{what} ({k}) must be a multiple of 128 (it is a GEMM reduction dim)");
        }
        match (self.ple_layer, &self.ple) {
            (Some(l), Some(ple)) => {
                ensure!(l < self.num_layers(), "ple_layer {l} out of range");
                ensure!(self.layer_types[l] == LayerKind::Linear, "PLE layer {l} must be a linear-attention layer");
                ensure!(ple.embed_dim() % 128 == 0, "PLE embed dim must be a multiple of 128");
                ple.validate()?;
            }
            (None, None) => {}
            _ => bail!("ple_layer and ple must be set together"),
        }
        ensure!(self.mtp_layers <= 1, "zinfer supports at most one MTP layer");
        ensure!((self.eos_token_id as usize) < self.vocab_size, "eos_token_id out of vocabulary");
        Ok(())
    }
}

/// Partial-RoPE inverse frequencies `theta^(-2i/rot_dim)` for `i < rot_dim / 2`.
pub fn rope_inv_freq(rot_dim: usize, theta: f32) -> Vec<f32> {
    (0..rot_dim / 2).map(|i| 1.0 / (theta as f64).powf(2.0 * i as f64 / rot_dim as f64) as f32).collect()
}

/// Group-128 weight quantisation recipe of a bundle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantRecipe {
    /// Every large linear / expert weight is W4 group-128.
    #[serde(rename = "w4_g128")]
    W4G128,
    /// DuoRate: routed-expert `down` and mid-stack expert `gate_up` W3 group-128, the rest W4.
    #[serde(rename = "duorate_w3_w4")]
    DuoRateW3W4,
    /// DuoRate-22GB: W4 on `mlp.experts.down`, attn, GDN, shared, `lm_head`, MTP; BF16 on HC/PLE; W3 on mid `[4..36)` `gate_up`.
    #[serde(rename = "duorate_22gb")]
    DuoRate22Gb,
    /// DuoRate HQ: BF16 dense attention, mixers, shared experts and MTP; W3/W4 routed experts.
    #[serde(rename = "duorate_hq_bf16")]
    DuoRateHqBf16,
    /// HQ dense BF16 with exclusively W4 group-128 routed experts.
    #[serde(rename = "duorate_w4_hq")]
    DuoRateW4Hq,
    /// GSQ-RCO 12 GiB VRAM recipe: W2/W3 routed experts, W4 dense + W4 embed/lm_head (~9.6 GiB weights).
    #[serde(rename = "duorate_12gb")]
    DuoRate12Gb,
    /// GSQ-RCO 16 GiB VRAM recipe: W2/W3/W4 routed experts, W4 dense + FP8/BF16 lm_head (~12.6 GiB weights).
    #[serde(rename = "duorate_16gb")]
    DuoRate16Gb,
    /// GSQ-RCO 24 GiB VRAM recipe: W3/W4 routed experts, W4/FP8 dense (~16.9 GiB weights, 1M SealKV-3).
    #[serde(rename = "duorate_24gb")]
    DuoRate24Gb,
    /// GSQ-RCO 32 GiB VRAM recipe: W4 routed experts, BF16/FP8 dense (~22.4 GiB BF16 / ~19.5 GiB FP8).
    #[serde(rename = "duorate_32gb")]
    DuoRate32Gb,
    /// Native NVIDIA ModelOpt NVFP4 (group-16 E2M1 + FP8 E4M3 + FP32 scale2 routed experts, BF16 dense, FP8 PLE).
    #[serde(rename = "nvfp4")]
    Nvfp4,
}

/// Looped-core execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LoopMode {
    /// UpLoop layerwise gated recurrence: every core layer runs `R` rounds before the next layer.
    #[default]
    #[serde(rename = "uploop")]
    UpLoop,
    /// Block loop (`HyperConnectionLoopAttnRes`): the whole core block runs `R` passes.
    #[serde(rename = "block")]
    Block,
    /// Gated workspace super-period; only the anchor pass commits cache state.
    #[serde(rename = "gated_workspace")]
    GatedWorkspace,
    /// Superblock LoopRes (arXiv:2611.31094 / Sabi-Noema-1.5) with A_FULL per-pass KV + GDN states.
    #[serde(rename = "loopres")]
    LoopRes,
}

/// Default warmup and hard-latch token thresholds inside `<think>` for [`HaltMode::PhaseLatch`].
pub const PHASE_LATCH_WARMUP: usize = 768;
pub const PHASE_LATCH_HARD: usize = 2048;

/// Adaptive per-layer halting (`extra_body.halt_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum HaltMode {
    #[default]
    #[serde(rename = "off")]
    Off,
    /// Blend `(1 - p) h_prev + p h_next` with `p = P(continue)`; static control flow (CUDA-Graph safe).
    #[serde(rename = "soft")]
    Soft,
    /// Hard `p >= threshold` blend; a layer stops looping once every sequence has halted.
    #[serde(rename = "early_exit")]
    EarlyExit,
    /// Zero-parameter four-stream HC residual syndrome.
    #[serde(rename = "syndrome", alias = "auto")]
    Syndrome,
    /// Zero-drift phase-gated escalation: bit-exact `T=1` during prefill, fast `<think>` warmup,
    /// and all non-`<think>` output (`<tool_call>`, answers), latching to `Syndrome` multi-pass
    /// depth only when `<think>` stalls or exceeds the hard-latch token threshold.
    #[serde(rename = "phase_latch")]
    PhaseLatch,
    /// Learned Layer-28 linear entropy probe (`entropy_probe.weight` + `entropy_probe.bias`).
    /// Halts when predicted T=1 output entropy (nats) <= tau; set tau_p2 < 0 for binary T=1/T=3.
    #[serde(rename = "entropy_probe", alias = "entropy")]
    EntropyProbe,
}

impl HaltMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "soft" => Some(Self::Soft),
            "early_exit" | "early-exit" | "hard" => Some(Self::EarlyExit),
            "syndrome" | "auto" => Some(Self::Syndrome),
            "phase_latch" | "phase-latch" | "latch" => Some(Self::PhaseLatch),
            "entropy_probe" | "entropy-probe" | "entropy" => Some(Self::EntropyProbe),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Soft => "soft",
            Self::EarlyExit => "early_exit",
            Self::Syndrome => "syndrome",
            Self::PhaseLatch => "phase_latch",
            Self::EntropyProbe => "entropy_probe",
        }
    }
}

/// Speculative decoding mode (`extra_body.spec_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SpecMode {
    #[default]
    #[serde(rename = "off")]
    Off,
    /// Native MTP-3 drafter (the MTP QSA layer, 3 draft tokens).
    #[serde(rename = "mtp")]
    Mtp,
    /// Native MTP-4 drafter (4 draft tokens, T=5 verify).
    #[serde(rename = "mtp_k4")]
    MtpK4,
    /// Native MTP-5 drafter (5 draft tokens, T=6 verify).
    #[serde(rename = "mtp_k5")]
    MtpK5,
    /// Native MTP-6 drafter (6 draft tokens, T=7 verify).
    #[serde(rename = "mtp_k6")]
    MtpK6,
    /// Wald-MLE lossless adaptive MTP drafter (K in [4, 6]).
    #[serde(rename = "mtp_adaptive")]
    MtpAdaptive,
    /// Zero-train Adaptive MTP (arXiv:2610.28619) + prompt/history suffix n-gram lookup.
    #[serde(rename = "amtp")]
    Amtp,
    /// LoopMax self-speculation: draft at `R = 1`, verify all drafts in one `R = num_loops` pass.
    #[serde(rename = "loopmax")]
    LoopMax,
    /// RadixArk DFlash-2 block-diffusion drafter (5L SWA-2048 BF16 KV + dynamic conv2 + Markov selector).
    #[serde(rename = "dflash2")]
    DFlash2,
    /// Mission #44: Delayed TreeSpark (arXiv:2610.17118) without-replacement speculative tree (`N <= 8`)
    /// verified in one pass via M42 `zf_gdn_treewy_verify128` + `zf_attn_tree_paged` (`TVD = 0.0`).
    #[serde(rename = "treespark")]
    TreeSpark,
    /// Mission #45 Pillar 3: Parallel CUDA-graphed DFlash-2 + Markov delayed-tree draft (`N <= 8`)
    /// verified in one pass via TreeSpark CUDA-graphed `TreeWY` GDN + `Tree-QSA` (`TVD = 0.0`).
    #[serde(rename = "dflash2_tree")]
    DFlash2Tree,
}

impl SpecMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Some(Self::Off),
            "mtp" | "mtp3" | "mtp_k3" => Some(Self::Mtp),
            "mtp_k4" | "mtp4" => Some(Self::MtpK4),
            "mtp_k5" | "mtp5" => Some(Self::MtpK5),
            "mtp_k6" | "mtp6" => Some(Self::MtpK6),
            "mtp_adaptive" | "mtp-adaptive" => Some(Self::MtpAdaptive),
            "amtp" | "suffix" | "amtp_suffix" => Some(Self::Amtp),
            "loopmax" | "loop_max" | "self" => Some(Self::LoopMax),
            "dflash2" | "dflash_2" | "radixark_dflash2" => Some(Self::DFlash2),
            "treespark" | "tree_spark" | "tree-spark" | "tree" => Some(Self::TreeSpark),
            "dflash2_tree" | "dflash2-tree" | "treespark_dflash2" | "treespark-dflash2" => Some(Self::DFlash2Tree),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Mtp => "mtp",
            Self::MtpK4 => "mtp_k4",
            Self::MtpK5 => "mtp_k5",
            Self::MtpK6 => "mtp_k6",
            Self::MtpAdaptive => "mtp_adaptive",
            Self::Amtp => "amtp",
            Self::LoopMax => "loopmax",
            Self::DFlash2 => "dflash2",
            Self::TreeSpark => "treespark",
            Self::DFlash2Tree => "dflash2_tree",
        }
    }

    /// True for any speculative mode that keeps the native MTP KV cache synced.
    pub fn uses_mtp(self) -> bool {
        matches!(
            self,
            Self::Mtp | Self::MtpK4 | Self::MtpK5 | Self::MtpK6 | Self::MtpAdaptive | Self::Amtp | Self::TreeSpark
        )
    }

    /// Default per-step MTP draft budget `K` required by this mode (`0` when non-MTP).
    pub fn default_draft_k(self) -> usize {
        match self {
            Self::Off | Self::DFlash2 => 0,
            Self::Mtp | Self::Amtp | Self::LoopMax => 3,
            Self::MtpK4 => 4,
            Self::MtpK5 => 5,
            Self::MtpK6 | Self::MtpAdaptive | Self::TreeSpark => 6,
            Self::DFlash2Tree => 7,
        }
    }
}

/// Hua loop configuration (`loop_config.json`, trainer format), resolved against an [`ArchConfig`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoopConfig {
    pub mode: LoopMode,
    /// Default rounds/passes `R` (per-request `num_loops` overrides, capped by `max_loops`).
    pub loop_steps: usize,
    /// Rounds the cache slot map is provisioned for (`>= loop_steps`).
    pub max_loops: usize,
    pub core_start: usize,
    pub core_end: usize,
    /// UpLoop gate logit scale `s` in `g = sigmoid(s * theta)`.
    pub logit_scale: f32,
    pub cram_checkpoints: Vec<usize>,
    pub cram_slots: usize,
    pub cram_classes: usize,
    pub cram_steps: usize,
    pub cram_step_size: f32,
    pub energy_hidden: usize,
    pub probformer: bool,
    pub halt_mode: HaltMode,
    pub halt_threshold: f32,
    /// EBR 1-step latent refinement step size at CRAM checkpoints (0 = disabled).
    pub ebr_refine_eta: f32,
    /// FlashLoop (`arXiv:2609.29812`): reuse base-loop QSA KV slots across loops instead of
    /// allocating `(max_loops - 1) * n_core_full` extra `A_FULL` KV layers (default `false`).
    pub flashloop_share_base_kv: bool,
}

impl LoopConfig {
    /// Hua-35B UpLoop defaults: core `[16, 36)`, `R = 3`, CRAM at `[21, 27, 33, 35]`.
    pub fn hua35b() -> Self {
        let mut c = Self {
            mode: LoopMode::UpLoop,
            loop_steps: HUA35B_MAX_LOOPS,
            max_loops: HUA35B_MAX_LOOPS,
            core_start: HUA35B_CORE_START,
            core_end: HUA35B_CORE_END,
            logit_scale: 8.0,
            cram_checkpoints: Vec::new(),
            cram_slots: CRAM_SLOTS,
            cram_classes: CRAM_CLASSES,
            cram_steps: CRAM_DESCENT_STEPS,
            cram_step_size: CRAM_STEP_SIZE,
            energy_hidden: ENERGY_HIDDEN,
            probformer: true,
            halt_mode: HaltMode::Off,
            halt_threshold: 0.5,
            ebr_refine_eta: 0.0,
            flashloop_share_base_kv: false,
        };
        c.cram_checkpoints = default_cram_checkpoints(c.core_start, c.core_end);
        c
    }

    /// Parse the trainer's `loop_config.json` (nested `uploop` / `cram` / `energy_head` /
    /// `probformer` sections) or the flat llama.cpp spelling of the same keys. Missing keys keep
    /// the Hua-35B defaults; unknown keys are ignored.
    pub fn from_json(v: &Value) -> Result<Self> {
        let obj = v.as_object().context("loop_config must be a JSON object")?;
        let mut c = Self::hua35b();
        let find = |key: &str| -> Option<&Value> {
            obj.get(key).or_else(|| {
                ["uploop", "cram", "energy_head", "probformer", "halting", "loopmax"]
                    .iter()
                    .find_map(|sec| obj.get(*sec).and_then(|s| s.get(key)))
            })
        };
        let num = |key: &str| -> Result<Option<f64>> {
            match find(key) {
                None | Some(Value::Null) => Ok(None),
                Some(x) => x.as_f64().map(Some).with_context(|| format!("loop_config.{key} must be a number")),
            }
        };
        let uint = |key: &str| -> Result<Option<usize>> {
            match num(key)? {
                None => Ok(None),
                Some(x) if x >= 0.0 && x.fract() == 0.0 => Ok(Some(x as usize)),
                Some(x) => bail!("loop_config.{key} must be a non-negative integer, got {x}"),
            }
        };
        if let Some(m) = find("loop_mode").and_then(|m| m.as_str()) {
            c.mode = match m {
                "uploop" => LoopMode::UpLoop,
                "block" | "block_loop" => LoopMode::Block,
                "gated_workspace" => LoopMode::GatedWorkspace,
                "loopres" => LoopMode::LoopRes,
                other => bail!("unknown loop_mode {other:?}"),
            };
        }
        if let Some(x) = uint("loop_steps")? {
            c.loop_steps = x;
        }
        c.max_loops = uint("max_loops")?.unwrap_or(c.loop_steps.max(HUA35B_MAX_LOOPS));
        if let Some(x) = uint("core_start")? {
            c.core_start = x;
        }
        if let Some(x) = uint("core_end")? {
            c.core_end = x;
        }
        if let Some(x) = num("logit_scale")? {
            c.logit_scale = x as f32;
        }
        if let Some(x) = uint("num_slots")? {
            c.cram_slots = x;
        }
        if let Some(x) = uint("slot_classes")? {
            c.cram_classes = x;
        }
        if let Some(x) = uint("descent_steps")? {
            c.cram_steps = x;
        }
        if let Some(x) = num("step_size")? {
            c.cram_step_size = x as f32;
        }
        if let Some(x) = uint("hidden_dim")? {
            c.energy_hidden = x;
        }
        if let Some(p) = obj.get("probformer") {
            c.probformer = match p {
                Value::Bool(b) => *b,
                Value::Object(o) => o.get("enabled").and_then(|e| e.as_bool()).unwrap_or(true),
                _ => bail!("loop_config.probformer must be a bool or an object"),
            };
        }
        if let Some(h) = find("halt_mode").and_then(|h| h.as_str()) {
            c.halt_mode = HaltMode::parse(h).with_context(|| format!("unknown halt_mode {h:?}"))?;
        }
        if let Some(x) = num("halt_threshold")? {
            c.halt_threshold = x as f32;
        }
        if let Some(x) = num("ebr_refine_eta")? {
            c.ebr_refine_eta = x as f32;
        }
        c.cram_checkpoints = match find("cram_checkpoints") {
            Some(Value::Array(a)) => a
                .iter()
                .map(|x| x.as_u64().map(|u| u as usize).context("cram_checkpoints entries must be layer indices"))
                .collect::<Result<_>>()?,
            Some(Value::Null) | None => default_cram_checkpoints(c.core_start, c.core_end),
            Some(_) => bail!("loop_config.cram_checkpoints must be an array"),
        };
        Ok(c)
    }

    /// Number of core layers (`core_end - core_start`).
    pub fn core_len(&self) -> usize {
        self.core_end - self.core_start
    }
    pub fn is_core(&self, layer: usize) -> bool {
        (self.core_start..self.core_end).contains(&layer)
    }
    pub fn is_cram_checkpoint(&self, layer: usize) -> bool {
        self.cram_checkpoints.contains(&layer)
    }

    pub fn validate(&self, arch: &ArchConfig) -> Result<()> {
        ensure!(self.core_start < self.core_end, "loop core [{}, {}) is empty", self.core_start, self.core_end);
        ensure!(self.core_end <= arch.num_layers(), "loop core_end {} exceeds {} layers", self.core_end, arch.num_layers());
        ensure!(
            self.loop_steps >= 1 && self.loop_steps <= self.max_loops,
            "loop_steps {} must be in [1, max_loops {}]",
            self.loop_steps,
            self.max_loops
        );
        ensure!(self.max_loops <= MAX_LOOPS_LIMIT, "max_loops {} exceeds {MAX_LOOPS_LIMIT}", self.max_loops);
        ensure!(self.cram_slots > 0 && self.cram_classes > 0, "CRAM needs >= 1 slot and class");
        ensure!(self.cram_slots * self.cram_classes <= 1024, "CRAM M*C must be <= 1024");
        ensure!(self.energy_hidden >= 2 && self.energy_hidden.is_multiple_of(2), "energy_head.hidden_dim must be even");
        ensure!((0.0..=1.0).contains(&self.halt_threshold), "halt_threshold must be in [0, 1]");
        for &c in &self.cram_checkpoints {
            ensure!(self.is_core(c), "cram checkpoint {c} lies outside the loop core");
        }
        Ok(())
    }
}

/// Trainer rule: every `max(1, n/3)`-th core layer plus the last core layer (`[21, 27, 33, 35]`).
pub fn default_cram_checkpoints(core_start: usize, core_end: usize) -> Vec<usize> {
    if core_end <= core_start {
        return Vec::new();
    }
    let step = ((core_end - core_start) / 3).max(1);
    let mut v: Vec<usize> = (core_start + step - 1..core_end).step_by(step).collect();
    v.push(core_end - 1);
    v.sort_unstable();
    v.dedup();
    v
}

/// Cache slot layout: which recurrent (GDN) cache layer and which KV cache layer every
/// `(physical layer, round)` uses.
///
/// - GDN layers own cache layers `0..n_linear` for round 0 (in physical order). Core GDN layers get
///   one isolated extra cache layer per extra round: `n_linear + (r - 1) * n_core_linear + j`.
///   Gated-workspace `commit_p1` uses only the round-0 cache; previews write to scratch.
/// - Full-attention layers own KV cache layers `0..n_full` for round 0. Under `LoopMode::LoopRes`
///   (`A_FULL`), core full-attention layers get isolated per-pass KV cache layers
///   `n_full + (round - 1) * n_core_full + j`. Other loop modes reuse the round-0 KV slot.
///   The MTP layer (if any) sits at `n_trunk_kv_layers()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotMap {
    pub n_linear: usize,
    pub n_full: usize,
    pub n_core_linear: usize,
    pub n_core_full: usize,
    pub max_loops: usize,
    linear_index: Vec<Option<usize>>,
    core_linear_index: Vec<Option<usize>>,
    full_index: Vec<Option<usize>>,
    core_full_index: Vec<Option<usize>>,
    has_mtp: bool,
    commit_p1: bool,
    a_full_kv: bool,
}

impl SlotMap {
    pub fn new(arch: &ArchConfig, lp: Option<&LoopConfig>) -> Self {
        let n = arch.num_layers();
        let mut linear_index = vec![None; n];
        let mut full_index = vec![None; n];
        let mut core_linear_index = vec![None; n];
        let mut core_full_index = vec![None; n];
        let (mut nl, mut nf, mut ncl, mut ncf) = (0, 0, 0, 0);
        for i in 0..n {
            match arch.kind(i) {
                LayerKind::Linear => {
                    linear_index[i] = Some(nl);
                    nl += 1;
                    if lp.is_some_and(|l| l.is_core(i)) {
                        core_linear_index[i] = Some(ncl);
                        ncl += 1;
                    }
                }
                LayerKind::Full => {
                    full_index[i] = Some(nf);
                    nf += 1;
                    if lp.is_some_and(|l| l.is_core(i)) {
                        core_full_index[i] = Some(ncf);
                        ncf += 1;
                    }
                }
            }
        }
        Self {
            n_linear: nl,
            n_full: nf,
            n_core_linear: ncl,
            n_core_full: ncf,
            max_loops: lp.map_or(1, |l| l.max_loops),
            linear_index,
            core_linear_index,
            full_index,
            core_full_index,
            has_mtp: arch.mtp_layers > 0,
            commit_p1: lp.is_some_and(|l| l.mode == LoopMode::GatedWorkspace),
            a_full_kv: lp.is_some_and(|l| l.mode == LoopMode::LoopRes && !l.flashloop_share_base_kv),
        }
    }

    pub fn a_full_kv(&self) -> bool {
        self.a_full_kv
    }
    /// Total recurrent cache layers (`n_linear + (max_loops - 1) * n_core_linear`): 60 for Hua-35B R=3.
    pub fn n_gdn_cache_layers(&self) -> usize {
        self.n_linear + self.n_extra_gdn_slots()
    }
    /// Isolated extra GDN slots added by looping (30 for Hua-35B R=3).
    pub fn n_extra_gdn_slots(&self) -> usize {
        if self.commit_p1 { 0 } else { (self.max_loops - 1) * self.n_core_linear }
    }
    /// Isolated extra QSA KV slots added by `LoopMode::LoopRes` (`A_FULL`).
    pub fn n_extra_kv_slots(&self) -> usize {
        if self.a_full_kv { (self.max_loops - 1) * self.n_core_full } else { 0 }
    }
    /// Total trunk KV cache layers (`n_full + n_extra_kv_slots()`).
    pub fn n_trunk_kv_layers(&self) -> usize {
        self.n_full + self.n_extra_kv_slots()
    }
    /// Total KV cache layers (`n_trunk_kv_layers()` + MTP).
    pub fn n_kv_cache_layers(&self) -> usize {
        self.n_trunk_kv_layers() + usize::from(self.has_mtp)
    }
    /// KV cache layer of the MTP head.
    pub fn mtp_kv_layer(&self) -> Option<usize> {
        self.has_mtp.then_some(self.n_trunk_kv_layers())
    }

    /// Recurrent cache layer of GDN `layer` in `round` (None for attention layers).
    pub fn gdn_slot(&self, layer: usize, round: usize) -> Option<usize> {
        let base = self.linear_index[layer]?;
        if round == 0 {
            return Some(base);
        }
        let j = self.core_linear_index[layer].expect("looped round of a non-core layer");
        assert!(round < self.max_loops, "round {round} exceeds the provisioned max_loops {}", self.max_loops);
        if self.commit_p1 { return Some(base); }
        Some(self.n_linear + (round - 1) * self.n_core_linear + j)
    }

    /// KV cache layer of full-attention `layer` in round 0.
    pub fn kv_slot(&self, layer: usize) -> Option<usize> {
        self.kv_slot_round(layer, 0)
    }

    /// KV cache layer of full-attention `layer` in `round` (isolated per pass under `LoopMode::LoopRes`).
    pub fn kv_slot_round(&self, layer: usize, round: usize) -> Option<usize> {
        let base = self.full_index[layer]?;
        if round == 0 || !self.a_full_kv {
            return Some(base);
        }
        let j = self.core_full_index[layer].expect("looped round of a non-core attention layer");
        assert!(round < self.max_loops, "round {round} exceeds the provisioned max_loops {}", self.max_loops);
        Some(self.n_full + (round - 1) * self.n_core_full + j)
    }
}

/// One executed `(layer, round)` step of a forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerStep {
    pub layer: usize,
    pub round: usize,
    /// Index into the UpLoop gate tables (`layer - core_start`) when the step is gated (`round >= 1`, UpLoop).
    pub gate_index: Option<usize>,
    /// Run CRAM (+ ProbFormer) after the last round of this layer.
    pub cram_after: bool,
}

/// Static layer schedule for `num_loops` rounds (UpLoop) or passes (block): prelude once, core
/// `num_loops` times, coda once. Block mode marks only the last core layer of each pass with
/// `cram_after`. `num_loops == 1` without a loop config is the plain 40-layer stack.
pub fn layer_schedule(arch: &ArchConfig, lp: Option<&LoopConfig>, num_loops: usize) -> Vec<LayerStep> {
    let n = arch.num_layers();
    let Some(lp) = lp else {
        return (0..n).map(|layer| LayerStep { layer, round: 0, gate_index: None, cram_after: false }).collect();
    };
    let r = num_loops.clamp(1, lp.max_loops);
    let mut steps = Vec::with_capacity(n + (r - 1) * lp.core_len());
    steps.extend((0..lp.core_start).map(|layer| LayerStep { layer, round: 0, gate_index: None, cram_after: false }));
    match lp.mode {
        LoopMode::UpLoop => {
            for layer in lp.core_start..lp.core_end {
                for round in 0..r {
                    steps.push(LayerStep {
                        layer,
                        round,
                        gate_index: (round > 0).then_some(layer - lp.core_start),
                        cram_after: round == r - 1 && lp.is_cram_checkpoint(layer),
                    });
                }
            }
        }
        LoopMode::Block => {
            for round in 0..r {
                for layer in lp.core_start..lp.core_end {
                    steps.push(LayerStep { layer, round, gate_index: None, cram_after: layer == lp.core_end - 1 });
                }
            }
        }
        LoopMode::GatedWorkspace | LoopMode::LoopRes => {
            for round in 0..r {
                steps.extend((lp.core_start..lp.core_end).map(|layer| LayerStep { layer, round, gate_index: None, cram_after: false }));
            }
        }
    }
    steps.extend((lp.core_end..n).map(|layer| LayerStep { layer, round: 0, gate_index: None, cram_after: false }));
    steps
}

/// Layered generation/runtime defaults:
/// Qwen4 upstream (`config.json` + `generation_config.json` + safetensors `__metadata__`)
/// -> Hua-35B bundle overlay (`zinfer_meta.json` `generation_defaults` / `hua_config.json`)
/// -> process env (`ZINFER_DEFAULT_*`) -> per-request OpenAI overrides.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct GenerationDefaults {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_position_embeddings: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_output_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repetition_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_multiplier: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_base: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_allowed_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_penalty_last_n: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preserve_thinking: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eos_token_ids: Option<Vec<u32>>,
}

impl GenerationDefaults {
    /// Official Qwen4-35B-A3B Thinking-ON defaults from `config.json`, `generation_config.json`, and model card.
    pub fn qwen4_base() -> Self {
        Self {
            max_position_embeddings: Some(QWEN4_DEFAULT_MAX_POSITION_EMBEDDINGS),
            default_max_tokens: Some(QWEN4_DEFAULT_MAX_TOKENS),
            max_output_tokens: Some(QWEN4_DEFAULT_REASONING_MAX_TOKENS),
            temperature: Some(1.0),
            top_p: Some(0.95),
            top_k: Some(20),
            min_p: Some(0.0),
            presence_penalty: Some(0.0),
            repetition_penalty: Some(1.0),
            dry_multiplier: Some(0.0),
            dry_base: Some(1.75),
            dry_allowed_length: Some(24),
            dry_penalty_last_n: Some(4096),
            reasoning_effort: Some("high".to_string()),
            preserve_thinking: Some(true),
            eos_token_ids: Some(vec![HUA35B_IM_END, HUA35B_EOS]),
        }
    }

    /// Official Qwen4-35B-A3B Thinking-OFF defaults from model card (`T=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5`).
    pub fn qwen4_non_thinking() -> Self {
        Self {
            max_position_embeddings: Some(QWEN4_DEFAULT_MAX_POSITION_EMBEDDINGS),
            default_max_tokens: Some(QWEN4_DEFAULT_MAX_TOKENS),
            max_output_tokens: Some(QWEN4_DEFAULT_REASONING_MAX_TOKENS),
            temperature: Some(0.7),
            top_p: Some(0.80),
            top_k: Some(20),
            min_p: Some(0.0),
            presence_penalty: Some(1.5),
            repetition_penalty: Some(1.0),
            dry_multiplier: Some(0.0),
            dry_base: Some(1.75),
            dry_allowed_length: Some(24),
            dry_penalty_last_n: Some(4096),
            reasoning_effort: Some("none".to_string()),
            preserve_thinking: Some(false),
            eos_token_ids: Some(vec![HUA35B_IM_END, HUA35B_EOS]),
        }
    }

    /// Resolve effective defaults for Thinking-ON vs Thinking-OFF while preserving structural bundle budgets/EOS IDs.
    pub fn for_thinking_mode(&self, thinking_enabled: bool) -> Self {
        if thinking_enabled {
            return self.clone();
        }
        let mut off = Self::qwen4_non_thinking();
        off.max_position_embeddings = self.max_position_embeddings.or(off.max_position_embeddings);
        off.default_max_tokens = self.default_max_tokens.or(off.default_max_tokens);
        off.max_output_tokens = self.max_output_tokens.or(off.max_output_tokens);
        off.eos_token_ids = self.eos_token_ids.clone().or(off.eos_token_ids);
        off.dry_base = self.dry_base.or(off.dry_base);
        off.dry_allowed_length = self.dry_allowed_length.or(off.dry_allowed_length);
        off.dry_penalty_last_n = self.dry_penalty_last_n.or(off.dry_penalty_last_n);
        off
    }

    /// Stack `top` (e.g. Hua-35B bundle overrides) on top of `self` (e.g. Qwen4 base defaults).
    pub fn overlay(&self, top: &Self) -> Self {
        Self {
            max_position_embeddings: top.max_position_embeddings.or(self.max_position_embeddings),
            default_max_tokens: top.default_max_tokens.or(self.default_max_tokens),
            max_output_tokens: top.max_output_tokens.or(self.max_output_tokens),
            temperature: top.temperature.or(self.temperature),
            top_p: top.top_p.or(self.top_p),
            top_k: top.top_k.or(self.top_k),
            min_p: top.min_p.or(self.min_p),
            presence_penalty: top.presence_penalty.or(self.presence_penalty),
            repetition_penalty: top.repetition_penalty.or(self.repetition_penalty),
            dry_multiplier: top.dry_multiplier.or(self.dry_multiplier),
            dry_base: top.dry_base.or(self.dry_base),
            dry_allowed_length: top.dry_allowed_length.or(self.dry_allowed_length),
            dry_penalty_last_n: top.dry_penalty_last_n.or(self.dry_penalty_last_n),
            reasoning_effort: top.reasoning_effort.clone().or_else(|| self.reasoning_effort.clone()),
            preserve_thinking: top.preserve_thinking.or(self.preserve_thinking),
            eos_token_ids: top.eos_token_ids.clone().or_else(|| self.eos_token_ids.clone()),
        }
    }

    /// Parse defaults from HF `config.json`, `generation_config.json`, and safetensors `__metadata__`.
    pub fn from_hf_sources(
        config_json: Option<&Value>,
        generation_config_json: Option<&Value>,
        safetensors_meta: Option<&HashMap<String, String>>,
    ) -> Self {
        let mut out = Self::default();
        if let Some(cfg) = config_json {
            let tc = cfg.get("text_config").unwrap_or(cfg);
            if let Some(v) = tc.get("max_position_embeddings").and_then(Value::as_u64).filter(|&n| n > 0) {
                out.max_position_embeddings = Some(v as usize);
            }
            if let Some(v) = tc.get("max_new_tokens").or_else(|| cfg.get("max_new_tokens")).and_then(Value::as_u64).filter(|&n| n > 0) {
                out.default_max_tokens = Some(v as usize);
            }
        }
        if let Some(gc) = generation_config_json {
            if let Some(v) = gc.get("max_new_tokens").and_then(Value::as_u64).filter(|&n| n > 0) {
                out.default_max_tokens = Some(v as usize);
            }
            if let Some(v) = gc.get("temperature").and_then(Value::as_f64) {
                out.temperature = Some(v as f32);
            }
            if let Some(v) = gc.get("top_p").and_then(Value::as_f64) {
                out.top_p = Some(v as f32);
            }
            if let Some(v) = gc.get("top_k").and_then(Value::as_i64) {
                out.top_k = Some(v);
            }
            if let Some(v) = gc.get("min_p").and_then(Value::as_f64) {
                out.min_p = Some(v as f32);
            }
            if let Some(v) = gc.get("presence_penalty").and_then(Value::as_f64) {
                out.presence_penalty = Some(v as f32);
            }
            if let Some(v) = gc.get("repetition_penalty").and_then(Value::as_f64) {
                out.repetition_penalty = Some(v as f32);
            }
            match gc.get("eos_token_id") {
                Some(Value::Number(n)) => {
                    if let Some(id) = n.as_u64() {
                        out.eos_token_ids = Some(vec![id as u32]);
                    }
                }
                Some(Value::Array(arr)) => {
                    let ids: Vec<u32> = arr.iter().filter_map(|x| x.as_u64().map(|v| v as u32)).collect();
                    if !ids.is_empty() {
                        out.eos_token_ids = Some(ids);
                    }
                }
                _ => {}
            }
        }
        if let Some(meta) = safetensors_meta {
            for key in ["qwen4_defaults", "generation_defaults", "hua35b_defaults", "hua_defaults"] {
                if let Some(raw) = meta.get(key)
                    && let Ok(parsed) = serde_json::from_str::<Self>(raw)
                {
                    out = out.overlay(&parsed);
                }
            }
        }
        out
    }

    pub fn effective_max_position_embeddings(&self) -> usize {
        self.max_position_embeddings.unwrap_or(QWEN4_DEFAULT_MAX_POSITION_EMBEDDINGS).max(1)
    }

    pub fn effective_default_max_tokens(&self, max_ctx: usize) -> usize {
        self.default_max_tokens
            .unwrap_or(QWEN4_DEFAULT_MAX_TOKENS)
            .min(max_ctx.max(1))
            .max(1)
    }

    pub fn effective_max_output_tokens(&self, max_ctx: usize) -> usize {
        let cap = self
            .max_output_tokens
            .unwrap_or(QWEN4_DEFAULT_REASONING_MAX_TOKENS)
            .max(self.default_max_tokens.unwrap_or(QWEN4_DEFAULT_MAX_TOKENS));
        cap.min(max_ctx.max(1)).max(1)
    }
}

/// Bundle descriptor (`zinfer_meta.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZinferMeta {
    /// `"zinfer-bundle"` or the legacy `"zenfer-bundle"`.
    pub format: String,
    pub version: u32,
    pub model_name: String,
    pub arch: ArchConfig,
    pub quant: QuantSpec,
    /// Weight shard file names (relative to the bundle directory), in load order.
    pub weights: Vec<String>,
    #[serde(default)]
    pub sidecars: Sidecars,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation_defaults: Option<GenerationDefaults>,
    /// True when BF16 dense projections have been permanently folded in FP32 with a DoRA/LoRA delta.
    /// Runtime `--dora-delta` MUST refuse loading onto a bundle with `dora_folded == true`.
    #[serde(default)]
    pub dora_folded: bool,
    /// Optional SHA-256 hash pin of the base NVFP4 checkpoint (for DoRA delta compatibility validation).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_model_sha: Option<String>,
    /// Optional SHA-256 hash of the folded DoRA delta sidecar (recorded when `dora_folded == true`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dora_delta_sha: Option<String>,
}

pub const META_FORMAT: &str = "zinfer-bundle";
pub const META_VERSION: u32 = 1;
pub const META_FILE: &str = "zinfer_meta.json";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantSpec {
    pub recipe: QuantRecipe,
    pub group_size: usize,
}

/// Optional sidecar paths (relative to the bundle directory); `None` = absent.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct Sidecars {
    #[serde(default)]
    pub loop_modules: Option<String>,
    #[serde(default)]
    pub loop_config: Option<String>,
    #[serde(default)]
    pub ple_engram: Option<String>,
    #[serde(default)]
    pub mtp: Option<String>,
    #[serde(default)]
    pub vision: Option<String>,
    #[serde(default)]
    pub overrefusal: Option<String>,
    #[serde(default)]
    pub tokenizer: Option<String>,
}

impl ZinferMeta {
    pub fn validate(&self) -> Result<()> {
        ensure!(matches!(self.format.as_str(), META_FORMAT | "zenfer-bundle"), "not a zinfer bundle (format {:?})", self.format);
        ensure!(self.version == META_VERSION, "unsupported zinfer bundle version {}", self.version);
        let expected_gs = if self.quant.recipe == QuantRecipe::Nvfp4 { 16 } else { 128 };
        ensure!(
            self.quant.group_size == expected_gs,
            "recipe {:?} requires group_size {expected_gs}, got {}",
            self.quant.recipe,
            self.quant.group_size
        );
        ensure!(!self.weights.is_empty(), "bundle lists no weight shards");
        self.arch.validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hua35b_geometry_is_valid() {
        let a = ArchConfig::hua35b();
        a.validate().unwrap();
        assert_eq!(a.linear_layers().count(), 30);
        assert_eq!(a.full_layers().collect::<Vec<_>>(), vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
        assert_eq!(a.gdn_conv_dim(), 8192);
        assert_eq!(a.q_proj_dim(), 8192);
        assert_eq!(a.indexer_qk_dim(), 640);
        assert_eq!(a.qsa_top_pools(), 512);
        assert_eq!(a.ple.as_ref().unwrap().embed_dim(), a.hidden_size);
    }

    #[test]
    fn generation_defaults_layers_qwen4_then_hua35b() {
        let base = GenerationDefaults::qwen4_base();
        assert_eq!(base.effective_max_position_embeddings(), 1_048_576);
        assert_eq!(base.effective_default_max_tokens(1_048_576), 131_072);
        assert_eq!(base.temperature, Some(1.0));
        assert_eq!(base.top_p, Some(0.95));
        assert_eq!(base.top_k, Some(20));

        let cfg = serde_json::json!({"text_config": {"max_position_embeddings": 1_048_576}});
        let gen_cfg = serde_json::json!({"temperature": 1.0, "top_p": 0.95, "top_k": 20, "eos_token_id": [248046, 248044]});
        let mut st_meta = HashMap::new();
        st_meta.insert(
            "hua35b_defaults".to_string(),
            r#"{"presence_penalty": 0.15, "dry_multiplier": 0.35}"#.to_string(),
        );
        let from_hf = GenerationDefaults::from_hf_sources(Some(&cfg), Some(&gen_cfg), Some(&st_meta));
        let hua_overlay = GenerationDefaults {
            dry_allowed_length: Some(4),
            ..Default::default()
        };
        let stacked = base.overlay(&from_hf).overlay(&hua_overlay);
        assert_eq!(stacked.effective_default_max_tokens(1_048_576), 131_072);
        assert_eq!(stacked.temperature, Some(1.0));
        assert_eq!(stacked.top_k, Some(20));
        assert_eq!(stacked.presence_penalty, Some(0.15));
        assert_eq!(stacked.dry_multiplier, Some(0.35));
        assert_eq!(stacked.dry_allowed_length, Some(4));
    }
}
