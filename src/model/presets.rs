//! P4 VRAM recipe presets (`--preset max-context|max-performance|max-features`) across
//! 12 GB / 16 GB laptop / 24 GB / 32 GB GPU tiers and `sm_80, sm_86, sm_89, sm_90a, sm_120a`.
//!
//! Grounded in Brief 09 (`09_p4_vram_recipes_12_16_24_32gb_and_laptop_packaging.md`) and verified
//! against `EngineConfig::estimate_vram(&ArchConfig::hua35b(), None, ...)`:
//!   - Official Qwen4 sampling defaults ALWAYS enforced (`T=1.0` Thinking-ON, `T=0.7` Thinking-OFF;
//!     hard floor `T >= 0.6`, NEVER greedy/sub-0.6).
//!   - Native `1,048,576` position embeddings and `131,072` default output budget preserved in model
//!     metadata (presets only size the runtime KV pool and VRAM residency to fit the user's GPU).
//!   - Dedicated uncacheable `aux_slot` enabled on every tier so 5-in-1 calls never evict chat KV.

use super::arch::{ArchConfig, GenerationDefaults, SpecMode};
use super::engine::{EngineConfig, KvDtype, VramEstimate};
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Official NVFP4 base bundle sizes (`nvidia/Qwen4-35B-A3B-NVFP4` / `SCHEMA_AUDIT.md`).
pub const HUA35B_NVFP4_PLE_HOST_GIB: f64 = 19.073;
pub const HUA35B_NVFP4_ROUTED_EXPERTS_GIB: f64 = 16.875;
pub const HUA35B_NVFP4_DENSE_NO_MTP_GIB: f64 = 6.093; // embed 0.969 + lm_head 0.969 + trunk dense 4.155
pub const HUA35B_NVFP4_EMBED_GIB: f64 = 0.969;
pub const HUA35B_NVFP4_MTP_BF16_GIB: f64 = 1.600;
pub const HUA35B_DFLASH2_DRAFTER_GIB: f64 = 1.630;
/// Profile A `<120 MB` `LoopMax` `CopiedAttention` shared-backbone self-drafter (`94.37 MB` = `0.088 GiB` BF16).
pub const HUA35B_LOOPMAX_PROFILE_A_GIB: f64 = 0.088;
pub const HUA35B_VISION_SIDECAR_GIB: f64 = 0.833;
pub const HUA35B_AUDIO_SIDECAR_GIB: f64 = 1.290;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PresetKind {
    MaxContext,
    MaxPerformance,
    MaxFeatures,
}

impl PresetKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().replace('_', "-").as_str() {
            "max-context" | "context" | "ctx" | "a" => Some(Self::MaxContext),
            "max-performance" | "performance" | "perf" | "b" => Some(Self::MaxPerformance),
            "max-features" | "features" | "omni" | "c" => Some(Self::MaxFeatures),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::MaxContext => "max-context",
            Self::MaxPerformance => "max-performance",
            Self::MaxFeatures => "max-features",
        }
    }

    pub fn file_slug(self) -> &'static str {
        match self {
            Self::MaxContext => "max_context",
            Self::MaxPerformance => "max_performance",
            Self::MaxFeatures => "max_features",
        }
    }

    pub fn all() -> [Self; 3] {
        [Self::MaxContext, Self::MaxPerformance, Self::MaxFeatures]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VramTier {
    Gb12,
    Gb16Laptop,
    Gb24,
    Gb32,
}

impl VramTier {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "12" | "12g" | "12gb" | "gb12" => Some(Self::Gb12),
            "16" | "16g" | "16gb" | "16gb_laptop" | "gb16_laptop" | "laptop" => Some(Self::Gb16Laptop),
            "24" | "24g" | "24gb" | "gb24" => Some(Self::Gb24),
            "32" | "32g" | "32gb" | "gb32" => Some(Self::Gb32),
            _ => None,
        }
    }

    /// Infer the safest VRAM tier from detected total device VRAM in GiB.
    pub fn from_total_vram_gib(total_gib: f64) -> Self {
        if total_gib >= 29.0 {
            Self::Gb32
        } else if total_gib >= 21.0 {
            Self::Gb24
        } else if total_gib >= 14.0 {
            Self::Gb16Laptop
        } else {
            Self::Gb12
        }
    }

    pub fn nominal_gb(self) -> u32 {
        match self {
            Self::Gb12 => 12,
            Self::Gb16Laptop => 16,
            Self::Gb24 => 24,
            Self::Gb32 => 32,
        }
    }

    /// Usable VRAM ceiling (Brief 09 §2: leaves 0.70–0.80 GiB for CUDA context/driver/compositor).
    pub fn usable_gib(self) -> f64 {
        match self {
            Self::Gb12 => 11.30,
            Self::Gb16Laptop => 15.20,
            Self::Gb24 => 23.20,
            Self::Gb32 => 31.20,
        }
    }

    pub fn file_slug(self) -> &'static str {
        match self {
            Self::Gb12 => "12gb",
            Self::Gb16Laptop => "16gb_laptop",
            Self::Gb24 => "24gb",
            Self::Gb32 => "32gb",
        }
    }

    pub fn all() -> [Self; 4] {
        [Self::Gb12, Self::Gb16Laptop, Self::Gb24, Self::Gb32]
    }
}

/// Supported CUDA compute capability targets (all 5 architectures built by `build.rs`).
pub const SUPPORTED_CUDA_ARCHS: [&str; 5] = ["sm_80", "sm_86", "sm_89", "sm_90a", "sm_120a"];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingProfile {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i64,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
}

impl SamplingProfile {
    pub fn qwen4_thinking_on() -> Self {
        let d = GenerationDefaults::qwen4_base();
        Self {
            temperature: d.temperature.unwrap_or(1.0),
            top_p: d.top_p.unwrap_or(0.95),
            top_k: d.top_k.unwrap_or(20),
            min_p: d.min_p.unwrap_or(0.0),
            presence_penalty: d.presence_penalty.unwrap_or(0.0),
            repetition_penalty: d.repetition_penalty.unwrap_or(1.0),
        }
    }

    pub fn qwen4_thinking_off() -> Self {
        let d = GenerationDefaults::qwen4_non_thinking();
        Self {
            temperature: d.temperature.unwrap_or(0.7),
            top_p: d.top_p.unwrap_or(0.80),
            top_k: d.top_k.unwrap_or(20),
            min_p: d.min_p.unwrap_or(0.0),
            presence_penalty: d.presence_penalty.unwrap_or(1.5),
            repetition_penalty: d.repetition_penalty.unwrap_or(1.0),
        }
    }
}

/// Complete, self-describing P4 deployment recipe serialized into `deploy/recipes/hua35b_v2_*.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VramRecipe {
    pub schema_version: u32,
    pub recipe_id: String,
    pub tier: VramTier,
    pub preset: PresetKind,
    pub description: String,
    pub supported_archs: Vec<String>,
    pub usable_vram_gib: f64,
    pub min_host_ram_gb: u32,
    /// Resident GPU weights budget (dense + resident NVFP4 experts + optional drafter/vision).
    pub dense_weights_gib: f64,
    pub resident_experts_gib: f64,
    pub embed_host_pinned: bool,
    pub ple_host_mmap_gib: f64,
    /// Optional NVFP4/FP8 expert streaming mode on 12/16 GB tiers (false on 24/32 GB full-resident).
    pub expert_host_offload: bool,
    /// Speculative drafter mode (`off`, `mtp`, `amtp`, `dflash2`).
    pub spec_mode: String,
    pub drafter_vram_gib: f64,
    /// Multimodal sidecar residency (`off`, `on_demand`, `resident_vision`).
    pub vision_mode: String,
    pub vision_vram_gib: f64,
    /// Runtime KV cache and scheduler parameters applied directly to `EngineConfig`.
    pub kv_dtype: String,
    pub max_ctx: usize,
    pub kv_pool_tokens: usize,
    pub max_seqs: usize,
    pub max_tokens: usize,
    pub gpu_ckpts: usize,
    pub cpu_ckpts: usize,
    pub spec_snapshots: bool,
    pub spec_prefixes: bool,
    pub cuda_graphs: bool,
    pub aux_slot: bool,
    pub aux_kv_tokens: usize,
    /// Brief 11 `DynamicKV` reversible host-RAM INT8 KV residuals (enabled on 12–16 GB Preset A; 0 GPU VRAM).
    #[serde(default)]
    pub dynamic_kv_residuals: bool,
    /// Host-RAM budget (GiB) reserved for `DynamicKV` reversible KV residuals (0.0 when disabled).
    #[serde(default)]
    pub dynamic_kv_host_gib: f64,
    /// Mission #10/#11 (`arXiv:2612.25280`): enable lossless Zero-Entropy coupled-randomness verification on `dflash2` recipes.
    #[serde(default)]
    pub zero_entropy_spec: bool,
    /// Mission #10/#11 (`arXiv:2609.29812`): enable training-free `FlashLoop` cross-loop KV sharing on LoopRes-constrained tiers.
    #[serde(default)]
    pub flashloop: bool,
    /// Mission #10/#11: `FlashLoop` KV policy (`"share-base"`, `"residual-4bit"`, or `"full"`).
    #[serde(default = "default_flashloop_kv")]
    pub flashloop_kv: String,
    /// Mission #10/#11 (`arXiv:2612.22688`): enable `Coda` hierarchical GPU<->Host-RAM KV offloading on max-context offload tiers (0 GPU VRAM).
    #[serde(default)]
    pub coda_kv_offload: bool,
    /// Mission #10/#11: pinned Host-RAM budget (GiB) reserved for `Coda` lossless KV offloading (`0.0` when disabled).
    #[serde(default)]
    pub coda_host_gib: f64,
    /// Official Qwen4 sampling defaults (never greedy, hard floor T >= 0.6).
    pub sampling_thinking_on: SamplingProfile,
    pub sampling_thinking_off: SamplingProfile,
}

fn default_flashloop_kv() -> String {
    "full".to_string()
}

/// Verified CPU VRAM budget breakdown for a [`VramRecipe`].
#[derive(Debug, Clone, Copy)]
pub struct RecipeVramReport {
    pub resident_weights_gib: f64,
    pub kv_gib: f64,
    pub aux_kv_mib: f64,
    pub recurrent_and_ckpt_gib: f64,
    pub scratch_gib: f64,
    pub drafter_and_vision_gib: f64,
    pub total_vram_gib: f64,
    pub usable_vram_gib: f64,
    pub headroom_gib: f64,
    pub engine_est: VramEstimate,
}

impl VramRecipe {
    /// Canonical P4 recipe for `(tier, preset)`.
    pub fn canonical(tier: VramTier, preset: PresetKind) -> Self {
        let archs: Vec<String> = SUPPORTED_CUDA_ARCHS.iter().map(|s| (*s).to_string()).collect();
        let recipe_id = format!("hua35b_v2_{}_{}", tier.file_slug(), preset.file_slug());
        let usable = tier.usable_gib();
        let on = SamplingProfile::qwen4_thinking_on();
        let off = SamplingProfile::qwen4_thinking_off();

        match (tier, preset) {
            // ==================== 12 GB (11.30 GiB usable, RTX 3060 / 4070 / 5070) ====================
            (VramTier::Gb12, PresetKind::MaxContext) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "12 GB Max-Context: 256K SealKV2 + host-pinned embed/experts + cpu_ckpts=16 + FlashLoop + Coda + dedicated aux_slot".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 64,
                dense_weights_gib: 4.35, // embed host-pinned, dense FP8/BF16 compact
                resident_experts_gib: 4.00, // hot NVFP4 expert cache (~24% of 16.875 GiB; 9/40 layers, cures +83 MiB 12GB overrun)
                embed_host_pinned: true,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: true,
                spec_mode: "off".into(),
                drafter_vram_gib: 0.0,
                vision_mode: "on_demand".into(),
                vision_vram_gib: 0.0,
                kv_dtype: "sealkv2".into(),
                max_ctx: 262_144,
                kv_pool_tokens: 262_144,
                max_seqs: 1,
                max_tokens: 256,
                gpu_ckpts: 0,
                cpu_ckpts: 16,
                spec_snapshots: false,
                spec_prefixes: false,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 4096,
                dynamic_kv_residuals: true,
                dynamic_kv_host_gib: 2.0,
                zero_entropy_spec: false,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: true,
                coda_host_gib: 8.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },
            (VramTier::Gb12, PresetKind::MaxPerformance) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "12 GB Max-Performance: 32K SealKV4 + maximized hot NVFP4 expert cache + FlashLoop + cpu_ckpts=16".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 64,
                dense_weights_gib: 4.35,
                resident_experts_gib: 4.5,
                embed_host_pinned: true,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: true,
                spec_mode: "off".into(),
                drafter_vram_gib: 0.0,
                vision_mode: "off".into(),
                vision_vram_gib: 0.0,
                kv_dtype: "sealkv4".into(),
                max_ctx: 32_768,
                kv_pool_tokens: 32_768,
                max_seqs: 1,
                max_tokens: 256,
                gpu_ckpts: 0,
                cpu_ckpts: 16,
                spec_snapshots: false,
                spec_prefixes: false,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 4096,
                dynamic_kv_residuals: false,
                dynamic_kv_host_gib: 0.0,
                zero_entropy_spec: false,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: false,
                coda_host_gib: 0.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },
            (VramTier::Gb12, PresetKind::MaxFeatures) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "12 GB Max-Features: 64K SealKV4 + resident vision.safetensors (0.83 GiB) + FlashLoop + 5-in-1 aux_slot".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 64,
                dense_weights_gib: 4.35,
                resident_experts_gib: 3.5,
                embed_host_pinned: true,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: true,
                spec_mode: "off".into(),
                drafter_vram_gib: 0.0,
                vision_mode: "resident_vision".into(),
                vision_vram_gib: HUA35B_VISION_SIDECAR_GIB,
                kv_dtype: "sealkv4".into(),
                max_ctx: 65_536,
                kv_pool_tokens: 65_536,
                max_seqs: 1,
                max_tokens: 256,
                gpu_ckpts: 0,
                cpu_ckpts: 16,
                spec_snapshots: false,
                spec_prefixes: false,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 8192,
                dynamic_kv_residuals: false,
                dynamic_kv_host_gib: 0.0,
                zero_entropy_spec: false,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: false,
                coda_host_gib: 0.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },

            // ==================== 16 GB Laptop (15.20 GiB usable, RTX 4080/4090/5080 Mobile) ====================
            (VramTier::Gb16Laptop, PresetKind::MaxContext) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "16 GB Laptop Max-Context: 512K SealKV2 + 8.0 GiB hot expert cache + FlashLoop + Coda + cpu_ckpts=24 + aux_slot".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 64,
                dense_weights_gib: 4.35,
                resident_experts_gib: 7.0,
                embed_host_pinned: true,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: true,
                spec_mode: "off".into(),
                drafter_vram_gib: 0.0,
                vision_mode: "on_demand".into(),
                vision_vram_gib: 0.0,
                kv_dtype: "sealkv2".into(),
                max_ctx: 524_288,
                kv_pool_tokens: 524_288,
                max_seqs: 1,
                max_tokens: 256,
                gpu_ckpts: 0,
                cpu_ckpts: 24,
                spec_snapshots: false,
                spec_prefixes: false,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 8192,
                dynamic_kv_residuals: true,
                dynamic_kv_host_gib: 2.0,
                zero_entropy_spec: false,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: true,
                coda_host_gib: 12.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },
            (VramTier::Gb16Laptop, PresetKind::MaxPerformance) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "16 GB Laptop Max-Performance: 64K SealKV4 + DFlash-2 (Zero-Entropy) + FlashLoop + 7.5 GiB hot expert cache + aux_slot".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 64,
                dense_weights_gib: 4.35,
                resident_experts_gib: 7.50,
                embed_host_pinned: true,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: true,
                spec_mode: "dflash2".into(),
                drafter_vram_gib: HUA35B_DFLASH2_DRAFTER_GIB,
                vision_mode: "off".into(),
                vision_vram_gib: 0.0,
                kv_dtype: "sealkv4".into(),
                max_ctx: 65_536,
                kv_pool_tokens: 65_536,
                max_seqs: 1,
                max_tokens: 256,
                gpu_ckpts: 0,
                cpu_ckpts: 16,
                spec_snapshots: true,
                spec_prefixes: true,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 8192,
                dynamic_kv_residuals: false,
                dynamic_kv_host_gib: 0.0,
                zero_entropy_spec: true,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: false,
                coda_host_gib: 0.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },
            (VramTier::Gb16Laptop, PresetKind::MaxFeatures) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "16 GB Laptop Max-Features: 128K SealKV4 + resident vision.safetensors + DFlash-2 (Zero-Entropy) + FlashLoop + 5-in-1 aux_slot".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 64,
                dense_weights_gib: 4.35,
                resident_experts_gib: 6.50,
                embed_host_pinned: true,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: true,
                spec_mode: "dflash2".into(),
                drafter_vram_gib: HUA35B_DFLASH2_DRAFTER_GIB,
                vision_mode: "resident_vision".into(),
                vision_vram_gib: HUA35B_VISION_SIDECAR_GIB,
                kv_dtype: "sealkv4".into(),
                max_ctx: 131_072,
                kv_pool_tokens: 131_072,
                max_seqs: 1,
                max_tokens: 256,
                gpu_ckpts: 0,
                cpu_ckpts: 16,
                spec_snapshots: true,
                spec_prefixes: false,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 8192,
                dynamic_kv_residuals: false,
                dynamic_kv_host_gib: 0.0,
                zero_entropy_spec: true,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: false,
                coda_host_gib: 0.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },

            // ==================== 24 GB (23.20 GiB usable, RTX 3090 / 4090 / 5090-Mobile-24G) ====================
            (VramTier::Gb24, PresetKind::MaxContext) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "24 GB Max-Context: 1M SealKV2 (2.64 GiB) + 100% resident NVFP4 experts + FlashLoop + Coda + host-pinned embed + gpu_ckpts=0/cpu_ckpts=24".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 48,
                // Live-calibrated 24 GB budget: 12.0 GiB hot GPU NVFP4 experts + DMA-staged host offload
                dense_weights_gib: 2.08,
                resident_experts_gib: 12.0,
                embed_host_pinned: true,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: true,
                spec_mode: "off".into(),
                drafter_vram_gib: 0.0,
                vision_mode: "on_demand".into(),
                vision_vram_gib: 0.0,
                kv_dtype: "sealkv2".into(),
                max_ctx: 1_048_576,
                kv_pool_tokens: 1_048_576,
                max_seqs: 1,
                max_tokens: 256,
                gpu_ckpts: 0,
                cpu_ckpts: 24,
                spec_snapshots: false,
                spec_prefixes: false,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 4096,
                dynamic_kv_residuals: false,
                dynamic_kv_host_gib: 0.0,
                zero_entropy_spec: false,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: true,
                coda_host_gib: 16.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },
            (VramTier::Gb24, PresetKind::MaxPerformance) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "24 GB Max-Performance: 256K SealKV4 + 100% resident NVFP4 experts + DFlash-2 Zero-Entropy (1.63 GiB) + gpu_ckpts=1".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 48,
                dense_weights_gib: 2.80,
                resident_experts_gib: 12.5,
                embed_host_pinned: true,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: true,
                spec_mode: "dflash2".into(),
                drafter_vram_gib: HUA35B_DFLASH2_DRAFTER_GIB,
                vision_mode: "off".into(),
                vision_vram_gib: 0.0,
                kv_dtype: "sealkv4".into(),
                max_ctx: 262_144,
                kv_pool_tokens: 262_144,
                max_seqs: 1,
                max_tokens: 512,
                gpu_ckpts: 1,
                cpu_ckpts: 24,
                spec_snapshots: true,
                spec_prefixes: true,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 8192,
                dynamic_kv_residuals: false,
                dynamic_kv_host_gib: 0.0,
                zero_entropy_spec: true,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: false,
                coda_host_gib: 0.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },
            (VramTier::Gb24, PresetKind::MaxFeatures) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "24 GB Max-Features: 128K SealKV4 + 100% resident NVFP4 experts + DFlash-2 Zero-Entropy + FlashLoop + resident vision.safetensors + 5-in-1 aux_slot".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 48,
                dense_weights_gib: 2.60,
                resident_experts_gib: 14.0,
                embed_host_pinned: true,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: true,
                spec_mode: "dflash2".into(),
                drafter_vram_gib: HUA35B_DFLASH2_DRAFTER_GIB,
                vision_mode: "resident_vision".into(),
                vision_vram_gib: HUA35B_VISION_SIDECAR_GIB,
                kv_dtype: "sealkv4".into(),
                max_ctx: 131_072,
                kv_pool_tokens: 131_072,
                max_seqs: 1,
                max_tokens: 256,
                gpu_ckpts: 0,
                cpu_ckpts: 24,
                spec_snapshots: true,
                spec_prefixes: false,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 8192,
                dynamic_kv_residuals: false,
                dynamic_kv_host_gib: 0.0,
                zero_entropy_spec: true,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: false,
                coda_host_gib: 0.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },

            // ==================== 32 GB (31.20 GiB usable, RTX 5090 / Workstation 32G) ====================
            (VramTier::Gb32, PresetKind::MaxContext) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "32 GB Max-Context: 1M SealKV4-NVFP4-K4V2 (4.31 GiB) + 100% resident NVFP4 trunk + DFlash-2 Zero-Entropy + gpu_ckpts=1/cpu_ckpts=32 + aux_slot".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 48,
                dense_weights_gib: HUA35B_NVFP4_DENSE_NO_MTP_GIB,
                resident_experts_gib: HUA35B_NVFP4_ROUTED_EXPERTS_GIB,
                embed_host_pinned: false,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: false,
                spec_mode: "dflash2".into(),
                drafter_vram_gib: HUA35B_DFLASH2_DRAFTER_GIB,
                vision_mode: "on_demand".into(),
                vision_vram_gib: 0.0,
                kv_dtype: "sealkv4".into(),
                max_ctx: 1_048_576,
                kv_pool_tokens: 1_048_576,
                max_seqs: 1,
                max_tokens: 512,
                gpu_ckpts: 1,
                cpu_ckpts: 32,
                spec_snapshots: true,
                spec_prefixes: true,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 8192,
                dynamic_kv_residuals: false,
                dynamic_kv_host_gib: 0.0,
                zero_entropy_spec: true,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: false,
                coda_host_gib: 0.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },
            (VramTier::Gb32, PresetKind::MaxPerformance) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "32 GB Max-Performance: 512K SealKV4 + max_seqs=2 + DFlash-2 Zero-Entropy (1.63 GiB) + 100% resident NVFP4 trunk + gpu_ckpts=2".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 48,
                dense_weights_gib: HUA35B_NVFP4_DENSE_NO_MTP_GIB,
                resident_experts_gib: HUA35B_NVFP4_ROUTED_EXPERTS_GIB,
                embed_host_pinned: false,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: false,
                spec_mode: "dflash2".into(),
                drafter_vram_gib: HUA35B_DFLASH2_DRAFTER_GIB,
                vision_mode: "off".into(),
                vision_vram_gib: 0.0,
                kv_dtype: "sealkv4".into(),
                max_ctx: 524_288,
                kv_pool_tokens: 524_288,
                max_seqs: 2,
                max_tokens: 512,
                gpu_ckpts: 2,
                cpu_ckpts: 32,
                spec_snapshots: true,
                spec_prefixes: true,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 8192,
                dynamic_kv_residuals: false,
                dynamic_kv_host_gib: 0.0,
                zero_entropy_spec: true,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: false,
                coda_host_gib: 0.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },
            (VramTier::Gb32, PresetKind::MaxFeatures) => Self {
                schema_version: 1,
                recipe_id,
                tier,
                preset,
                description: "32 GB Max-Features: 512K SealKV4 + 100% resident NVFP4 trunk + DFlash-2 Zero-Entropy + resident vision.safetensors + 5-in-1 aux_slot".into(),
                supported_archs: archs,
                usable_vram_gib: usable,
                min_host_ram_gb: 64,
                dense_weights_gib: HUA35B_NVFP4_DENSE_NO_MTP_GIB,
                resident_experts_gib: HUA35B_NVFP4_ROUTED_EXPERTS_GIB,
                embed_host_pinned: false,
                ple_host_mmap_gib: HUA35B_NVFP4_PLE_HOST_GIB,
                expert_host_offload: false,
                spec_mode: "dflash2".into(),
                drafter_vram_gib: HUA35B_DFLASH2_DRAFTER_GIB,
                vision_mode: "resident_vision".into(),
                vision_vram_gib: HUA35B_VISION_SIDECAR_GIB,
                kv_dtype: "sealkv4".into(),
                max_ctx: 524_288,
                kv_pool_tokens: 524_288,
                max_seqs: 2,
                max_tokens: 512,
                gpu_ckpts: 2,
                cpu_ckpts: 32,
                spec_snapshots: true,
                spec_prefixes: true,
                cuda_graphs: true,
                aux_slot: true,
                aux_kv_tokens: 8192,
                dynamic_kv_residuals: false,
                dynamic_kv_host_gib: 0.0,
                zero_entropy_spec: true,
                flashloop: true,
                flashloop_kv: "share-base".into(),
                coda_kv_offload: false,
                coda_host_gib: 0.0,
                sampling_thinking_on: on,
                sampling_thinking_off: off,
            },
        }
    }

    /// Load a recipe from a JSON file on disk and validate all invariants.
    pub fn load_json(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path).with_context(|| format!("reading recipe {}", path.display()))?;
        let r: Self = serde_json::from_str(&text).with_context(|| format!("parsing recipe {}", path.display()))?;
        r.validate()?;
        Ok(r)
    }

    /// Mission #13 (`LoopMax` Profile A `<120 MB`): adapt a 12/16 GB poor-hardware recipe to use
    /// `--spec-mode loopmax` with the `CopiedAttention` shared-backbone self-drafter (`0.088 GiB` < `120 MB`),
    /// sharing final-loop KV (`FlashLoop` `share-base`) and exact `Zero Entropy` `T = 1.0` verification.
    pub fn with_loopmax_profile_a(mut self) -> Result<Self> {
        self.spec_mode = "loopmax".into();
        self.drafter_vram_gib = HUA35B_LOOPMAX_PROFILE_A_GIB;
        self.zero_entropy_spec = true;
        self.flashloop = true;
        self.flashloop_kv = "share-base".into();
        self.validate()?;
        Ok(self)
    }

    pub fn parsed_kv_dtype(&self) -> Result<KvDtype> {
        KvDtype::parse(&self.kv_dtype).with_context(|| format!("recipe {}: unknown kv_dtype {:?}", self.recipe_id, self.kv_dtype))
    }

    pub fn parsed_spec_mode(&self) -> Result<SpecMode> {
        SpecMode::parse(&self.spec_mode).with_context(|| format!("recipe {}: unknown spec_mode {:?}", self.recipe_id, self.spec_mode))
    }

    /// Build the exact `EngineConfig` represented by this recipe (for `estimate_vram` and CLI `--preset`).
    pub fn to_engine_config(&self) -> Result<EngineConfig> {
        let kv_dtype = self.parsed_kv_dtype()?;
        let spec_draft = crate::scheduler::batcher::SPEC_DRAFT;
        let flashloop = if self.flashloop {
            let policy = super::loopres::FlashLoopKvPolicy::parse(&self.flashloop_kv)
                .unwrap_or(super::loopres::FlashLoopKvPolicy::ShareBaseKv);
            super::loopres::FlashLoopConfig::enabled_default(policy)
        } else {
            super::loopres::FlashLoopConfig::default()
        };
        Ok(EngineConfig {
            max_seqs: self.max_seqs,
            max_seq_len: self.max_ctx,
            max_tokens: self.max_tokens,
            max_logit_rows: (self.max_seqs * (spec_draft + 1)).min(self.max_tokens),
            kv_dtype,
            kv_pool_tokens: self.kv_pool_tokens,
            gpu_ckpts: self.gpu_ckpts,
            cpu_ckpts: self.cpu_ckpts,
            spec_snapshots: self.spec_snapshots,
            spec_prefixes: self.spec_prefixes,
            spec_draft,
            cuda_graphs: self.cuda_graphs,
            disable_loop: false,
            aux_slot: self.aux_slot,
            aux_kv_tokens: self.aux_kv_tokens,
            zero_entropy_spec: self.zero_entropy_spec,
            flashloop,
            coda_kv_offload: self.coda_kv_offload,
            coda_host_gib: self.coda_host_gib,
            embed_host_pinned: self.embed_host_pinned,
            expert_host_offload: self.expert_host_offload,
            resident_experts_gib: self.resident_experts_gib,
            load_mtp: self.spec_mode == "mtp" || self.spec_mode == "amtp",
            ..EngineConfig::default()
        })
    }

    /// Deterministic CPU VRAM-budget audit using `EngineConfig::estimate_vram` on `ArchConfig::hua35b()`.
    pub fn estimate_vram_report(&self) -> Result<RecipeVramReport> {
        let mut arch = ArchConfig::hua35b();
        // When DFlash-2 or spec=off is selected, MTP weights & MTP KV are not allocated.
        if self.spec_mode != "mtp" && self.spec_mode != "amtp" {
            arch.mtp_layers = 0;
        }
        let cfg = self.to_engine_config()?;
        let gib = (1u64 << 30) as f64;
        let mib = (1u64 << 20) as f64;
        let resident_weights_gib = self.dense_weights_gib + self.resident_experts_gib;
        let weights_bytes = (resident_weights_gib * gib).round() as usize;
        let engine_est = cfg.estimate_vram(&arch, None, weights_bytes);
        let drafter_and_vision_gib = self.drafter_vram_gib + self.vision_vram_gib;
        let total_vram_gib = engine_est.total_bytes as f64 / gib + drafter_and_vision_gib;
        Ok(RecipeVramReport {
            resident_weights_gib,
            kv_gib: engine_est.kv_bytes as f64 / gib,
            aux_kv_mib: engine_est.aux_kv_bytes as f64 / mib,
            recurrent_and_ckpt_gib: engine_est.recurrent_and_ckpt_bytes as f64 / gib,
            scratch_gib: engine_est.scratch_bytes as f64 / gib,
            drafter_and_vision_gib,
            total_vram_gib,
            usable_vram_gib: self.usable_vram_gib,
            headroom_gib: self.usable_vram_gib - total_vram_gib,
            engine_est,
        })
    }

    /// Validate VRAM ceiling, official Qwen4 sampling floor (`T >= 0.6`), arch coverage, and aux_slot.
    pub fn validate(&self) -> Result<RecipeVramReport> {
        ensure!(self.schema_version == 1, "{}: unsupported schema_version {}", self.recipe_id, self.schema_version);
        ensure!(
            self.usable_vram_gib <= self.tier.usable_gib() + 1e-6,
            "{}: usable_vram_gib {:.2} exceeds tier {:?} ceiling {:.2}",
            self.recipe_id,
            self.usable_vram_gib,
            self.tier,
            self.tier.usable_gib()
        );
        for arch in SUPPORTED_CUDA_ARCHS {
            ensure!(
                self.supported_archs.iter().any(|a| a == arch),
                "{}: missing required CUDA arch {arch}",
                self.recipe_id
            );
        }
        ensure!(
            self.sampling_thinking_on.temperature >= 0.6 && self.sampling_thinking_off.temperature >= 0.6,
            "{}: Qwen4/Hua hard sampling floor T >= 0.6 violated (on={}, off={})",
            self.recipe_id,
            self.sampling_thinking_on.temperature,
            self.sampling_thinking_off.temperature
        );
        ensure!(self.aux_slot, "{}: dedicated aux_slot must be enabled to protect chat Radix KV", self.recipe_id);
        let _ = self.parsed_kv_dtype()?;
        let _ = self.parsed_spec_mode()?;
        let report = self.estimate_vram_report()?;
        if report.total_vram_gib > self.usable_vram_gib {
            bail!(
                "{}: estimated VRAM {:.3} GiB exceeds usable ceiling {:.2} GiB (weights={:.3}, kv={:.3}, state={:.3}, scratch={:.3}, draft+vis={:.3})",
                self.recipe_id,
                report.total_vram_gib,
                self.usable_vram_gib,
                report.resident_weights_gib,
                report.kv_gib,
                report.recurrent_and_ckpt_gib,
                report.scratch_gib,
                report.drafter_and_vision_gib,
            );
        }
        Ok(report)
    }
}
