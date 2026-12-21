//! `zinfer` CLI: `serve` (OpenAI-compatible daemon), `dump-logits` (parity tooling) and
//! `inspect` (bundle validation / geometry report).

use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use zinfer::cuda::runtime::select_device;
use zinfer::model::arch::{HaltMode, SlotMap, SpecMode, layer_schedule};
use zinfer::model::bundle::Bundle;
use zinfer::model::engine::{Engine, EngineConfig, KvDtype};
use zinfer::model::presets::{PresetKind, VramRecipe, VramTier};
use zinfer::model::spec_drafter::{DFlash2Bundle, SpecDrafterBundle};
use zinfer::model::wsp::{SharedWsp, WspEngine, WspGuard, WspState, k_eff_from_raw};
use zinfer::sampling::{ToolGrammarRegistry, build_tok_env};
use zinfer::scheduler::batcher::{BatcherConfig, BatcherHandle, StepOptions, StepSeq};
use zinfer::server::persistence::Store;
use zinfer::server::{self, ServerConfig};

#[derive(Parser)]
#[command(name = "zinfer", version, about = "Native Rust + CUDA inference engine for Hua-35B (Qwen4-35B-A3B-UpLoop)")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Serve the OpenAI-compatible HTTP/SSE API.
    Serve(ServeArgs),
    /// Prefill a token list and write its logits as a float32 `.npy` (parity tooling).
    DumpLogits(DumpArgs),
    /// Validate a bundle and print its geometry, loop schedule and cache slot map.
    Inspect {
        #[arg(long)]
        bundle: PathBuf,
    },
    /// Benchmark all speculative decoding arms (off, mtp, amtp, dflash, dmtp, ubtree, ub_dmtp, dflash2) head-to-head.
    BenchSpec(BenchSpecArgs),
    /// Benchmark and dump embeddings from opt-in native Rust+CUDA vision/audio encoders (`--native-mm`).
    BenchMm(BenchMmArgs),
}

#[derive(Args)]
struct BenchMmArgs {
    #[arg(long, default_value_t = 0, env = "ZINFER_GPU")]
    gpu: i32,
    #[arg(long)]
    vision_sidecar: Option<PathBuf>,
    #[arg(long)]
    audio_sidecar: Option<PathBuf>,
    /// Raw f32 patches file `[N * 1536]` for exact PyTorch parity check.
    #[arg(long)]
    patches_f32: Option<PathBuf>,
    /// Grid `T,H,W` corresponding to `--patches-f32`.
    #[arg(long, value_delimiter = ',')]
    grid_thw: Vec<i32>,
    /// Optional output path for raw f32 vision embeddings `[N/4, 2048]`.
    #[arg(long)]
    vision_out_f32: Option<PathBuf>,
    /// Raw f32 mel file `[128 * mel_len]` for exact PyTorch AuT+Bridge parity check.
    #[arg(long)]
    mel_f32: Option<PathBuf>,
    /// Mel length corresponding to `--mel-f32`.
    #[arg(long, default_value_t = 0)]
    mel_len: usize,
    /// Optional output path for raw f32 audio embeddings `[T_65hz, 2048]`.
    #[arg(long)]
    audio_out_f32: Option<PathBuf>,
    /// Optional local image/video/audio file paths for end-to-end timing.
    #[arg(long)]
    image_path: Option<PathBuf>,
    #[arg(long)]
    video_path: Option<PathBuf>,
    #[arg(long)]
    audio_path: Option<PathBuf>,
    #[arg(long, default_value_t = 3)]
    iters: usize,
}

#[derive(Args)]
struct BenchSpecArgs {
    #[command(flatten)]
    engine: EngineArgs,
    /// Directory containing arm2_dflash_narrow / arm3_dmtp_narrow / arm4_ubtree_dflash / arm5_ub_dmtp .safetensors
    #[arg(long)]
    drafter_dir: Option<PathBuf>,
    /// Max new tokens generated per prompt
    #[arg(long, default_value_t = 256)]
    max_new: usize,
    /// Number of concurrent streams (1 = serial single-stream; 2/4/8 = lockstep concurrent batch)
    #[arg(long, alias = "conc", default_value_t = 1)]
    concurrency: usize,
    /// Comma-separated arms: off,mtp,mtp_k4,mtp_k5,mtp_k6,mtp_adaptive,mtp3..mtp7,amtp,amtp3..amtp7,dflash,dmtp,ubtree16,ubdmtp8..48,ubdmtp_hybrid,dflash2,dflash2_8,dflash2_16
    #[arg(long, default_value = "off,mtp,amtp,dflash,dmtp,ubtree16,ubtree32,ubdmtp32,ubdmtp_hybrid")]
    arms: String,
    /// Optional JSON output path for benchmark summary
    #[arg(long)]
    out_json: Option<PathBuf>,
    /// Stochastic sampling temperature (official Qwen4 Thinking-ON default: 1.0; must be >= 0.6).
    #[arg(long, default_value_t = 1.0)]
    temperature: f32,
    /// Nucleus top-p (official Qwen4 Thinking-ON default: 0.95).
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    /// Top-k cutoff (official Qwen4 Thinking-ON default: 20).
    #[arg(long, default_value_t = 20)]
    top_k: i64,
    /// Deterministic RNG seed for reproducible stochastic speculative verification.
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Brief 15 (`arXiv:2612.19754`): Real-EOS free-running trajectories are mandatory (`false` default; `true` rejected in official gates).
    #[arg(long, default_value_t = false)]
    ignore_eos: bool,
    /// Diagnostic-only override permitting `dflash2_mze` outside strict gates (NEVER unlocks LuckySpec/MoE-Spec/Grammar-bypass/T<0.6).
    #[arg(long, default_value_t = false)]
    allow_non_official_lossy: bool,
    /// Optional loop count override (e.g. `--default-loops 2` for LoopRes R=2; defaults to sidecar `loop_steps` when `--loop-sidecar` is provided).
    #[arg(long)]
    default_loops: Option<usize>,
    /// Mission #59 EXP-01: Optional JSONL prompt pack (`{"prompt": "...", "id": "...", "suite": "...", "stratum": "..."}`).
    #[arg(long)]
    prompts_jsonl: Option<PathBuf>,
    /// Mission #59 EXP-01: Optional per-token coupling trace JSONL output path (zero overhead when omitted).
    #[arg(long)]
    exp01_trace_out: Option<PathBuf>,
}
#[derive(Args, Clone)]
struct EngineArgs {
    #[arg(long, env = "ZINFER_BUNDLE")]
    bundle: PathBuf,
    /// RapidMLX v3 gated workspace sidecar directory or tensors file.
    #[arg(long)]
    loop_sidecar: Option<PathBuf>,
    /// Stage-2 NCM latent thinking sidecar `.safetensors` file or directory.
    #[arg(long, env = "ZINFER_NCM_SIDECAR")]
    ncm_sidecar: Option<PathBuf>,
    /// Clef-2 JointSchemaHead decision sidecar directory or `.safetensors` file for `POST /v1/systemone`.
    #[arg(long, env = "ZINFER_DECISION_SIDECAR")]
    decision_sidecar: Option<PathBuf>,
    /// Calibrated JSON head-weight profile for Zero-Decode Spotlight (`POST /v1/spotlight`, `/v1/rerank`).
    #[arg(long, env = "ZINFER_SPOTLIGHT_PROFILE")]
    spotlight_profile: Option<PathBuf>,
    /// Frozen-backbone contrastive embedding projector sidecar (`.safetensors` or dir) for `POST /v1/embeddings`.
    #[arg(long, env = "ZINFER_EMBED_SIDECAR")]
    embed_sidecar: Option<PathBuf>,
    /// Mission #53: Native WAM v2.6 / V-JEPA 2 action predictor sidecar (`.safetensors` or dir) for `POST /v1/action_predict` (`None` -> 0 B VRAM).
    #[arg(long, env = "ZINFER_ACTION_PREDICTOR")]
    action_predictor: Option<PathBuf>,

    /// Runtime fused BF16 DoRA/LoRA delta sidecar `.safetensors` targeting the 250 dense linears (zero touch to NVFP4 experts).
    #[arg(long, env = "ZINFER_DORA_DELTA")]
    dora_delta: Option<PathBuf>,
    /// Brief 12 #1 (`DLoop`): max confidence-gated DFlash-2 refinement passes (`1..=3`, default `1` = off).
    #[arg(long, default_value_t = 1, env = "ZINFER_DLOOP_PASSES")]
    dloop_passes: usize,
    /// Brief 12 #1 (`DLoop`): summed log-prob confidence gate threshold (`<= gate` triggers extra pass; default `-0.5`).
    #[arg(long, default_value_t = -0.5, allow_hyphen_values = true, env = "ZINFER_DLOOP_GATE")]
    dloop_gate: f32,
    /// Brief 12 #1 (`DDTree`): candidate tree branches per step (`1..=4`, default `1` = linear chain).
    #[arg(long, default_value_t = 1, env = "ZINFER_DDTREE_BRANCHES")]
    ddtree_branches: usize,
    /// Brief 12 #4 (`KV-Surgeon`): offline compacted pinned-prefix `.safetensors` sidecar for 12-16 GB Preset A.
    #[arg(long, env = "ZINFER_KV_SURGEON_SIDECAR")]
    kv_surgeon_sidecar: Option<PathBuf>,
    /// Mission #10 (10a): Enable Zero Entropy Speculative Decoding (`arXiv:2612.25280`) coupled randomness for DFlash-2.
    #[arg(long, default_value_t = false, env = "ZINFER_ZERO_ENTROPY_SPEC")]
    zero_entropy_spec: bool,
    /// Mission #12 (`Hua-JetFlash`): Enable `JetSpec` + `JetSpec++` tree-causal DFlash-2 with 2-step Jacobi & foresight overlap.
    #[arg(long, default_value_t = false, env = "ZINFER_JETFLASH")]
    jetflash: bool,
    /// Mission #12 (`Hua-JetFlash`): Intra-block Jacobi refinement passes (`1..=2`, default `1`; opt-in `2` for Jacobi-trained checkpoints).
    #[arg(long, default_value_t = 1, env = "ZINFER_JETFLASH_JACOBI_STEPS")]
    jetflash_jacobi_steps: usize,
    /// Mission #12 (`Hua-JetFlash`): Maximum speculative tree nodes (`2..=16`, default `16`).
    #[arg(long, default_value_t = 16, env = "ZINFER_JETFLASH_MAX_NODES")]
    jetflash_max_nodes: usize,
    /// Mission #13 (`Hua-HyperSpec`): Enable full `LoopMax` two-stage + `DNeo` MoFA/rejection-KV + `DSpine` + `JetFlash` stack.
    #[arg(long, default_value_t = false, env = "ZINFER_HYPERSPEC")]
    hyperspec: bool,
    /// Mission #14 (`Hua-HyperSpec v2`): Enable full Brief 15 v2 stack (`VerifyCliffController` + `DFly2` zero-KV QSA sharing + `NarrowSpec` folded `lm_head` + `Pando`/`CPD` exact `T=1.0` coupling + tenant isolation).
    #[arg(long, default_value_t = false, env = "ZINFER_HYPERSPEC_V2")]
    hyperspec_v2: bool,
    /// Mission #14 (`DFly2`): Enable zero-KV drafter sharing target QSA top-k pools (`0 B` separate drafter KV cache).
    #[arg(long, default_value_t = false, env = "ZINFER_DFLY2_ZERO_KV")]
    dfly2_zero_kv: bool,
    /// Mission #13 (`LoopMax` Profile A `<120 MB`): Optional `CopiedAttention` shared-backbone self-drafter dir or `drafter.safetensors` (`--spec-mode loopmax`).
    #[arg(long, env = "ZINFER_LOOPMAX_DRAFTER")]
    loopmax_drafter: Option<PathBuf>,
    /// Directory (or `model.safetensors`) of a native RadixArk DFlash-2 checkpoint (shared across `serve` and `bench-spec`).
    #[arg(long, env = "ZINFER_DFLASH2_DIR")]
    dflash2_dir: Option<PathBuf>,
    /// Mission #30: Enable zero-overhead host-EMA adaptive DFlash-2 draft length (`[4, 5, 6, 8]`).
    #[arg(long, default_value_t = false, env = "ZINFER_SPEC_ADAPTIVE_K")]
    spec_adaptive_k: bool,
    /// Mission #13 (`LoopMax`): `R=1` shallow pre-check match threshold to extend draft before `R=2..3` depth (default `8`).
    #[arg(long, default_value_t = zinfer::model::hyperspec::LOOPMAX_MIN_MATCH, env = "ZINFER_LOOPMAX_MIN_MATCH")]
    loopmax_min_match: usize,
    /// Mission #13 (`DNeo`): KV-only rejection memory ring capacity (`0` = off unless `--hyperspec`, which defaults to `64`).
    #[arg(long, default_value_t = 0, env = "ZINFER_DNEO_REJ_MEM_CAP")]
    dneo_rej_mem_cap: usize,
    /// Mission #10 (10c): Enable FlashLoop (`arXiv:2609.29812`) training-free cross-loop token/KV sparsity for LoopRes.
    #[arg(long, default_value_t = false, env = "ZINFER_FLASHLOOP")]
    flashloop: bool,
    /// Mission #10 (10c): FlashLoop KV policy (`full`, `share-base`, `residual-4bit`; default `share-base` when `--flashloop` is set).
    #[arg(long, env = "ZINFER_FLASHLOOP_KV")]
    flashloop_kv: Option<String>,
    /// Mission #22: LoopRes-v2 `preview_p1` hard-gated early-exit pass skipping (defaults ON for `v2_adaptive + preview_p1`).
    #[arg(long, num_args = 0..=1, default_missing_value = "true", env = "ZINFER_LOOPRES_EARLY_EXIT")]
    loopres_early_exit: Option<bool>,
    /// Mission #22: Disable LoopRes-v2 early-exit pass skipping (run all `num_loops` passes with soft gating).
    #[arg(long, default_value_t = false)]
    no_loopres_early_exit: bool,
    /// Mission #11 (11b): Adaptive halt probe backend (`lite` = LiTe linear probe `arXiv:2612.12575`, `ebm` = Concept-CRAM EBM).
    #[arg(long, default_value = "lite", env = "ZINFER_HALT_PROBE", value_parser = parse_halt_probe)]
    halt_probe: zinfer::model::loopres::HaltProbeKind,
    /// Mission #11 (11b): Optional path to calibrated `LiTeHaltProbe` (`.json` `lite_halt_probe_v1` or `.safetensors`).
    #[arg(long, env = "ZINFER_LITE_HALT_PROBE")]
    lite_halt_probe: Option<PathBuf>,
    /// Mission #11 (11c): Enable Coda (`arXiv:2612.22688`) lossless GPU<->Host-RAM KV offloading (0 extra GPU VRAM).
    #[arg(long, default_value_t = false, env = "ZINFER_CODA")]
    coda: bool,
    /// Mission #11 (11c): Pinned Host-RAM budget (GiB) reserved for Coda KV offloading (default `8.0` when `--coda` is set).
    #[arg(long, env = "ZINFER_CODA_HOST_GIB")]
    coda_host_gib: Option<f64>,
    /// Mission #19: Allocate `embed_tokens` in zero-copy pinned host RAM (`cudaHostAllocMapped`, saves ~0.95 GiB VRAM).
    #[arg(long, default_value_t = false, env = "ZINFER_EMBED_HOST_PINNED")]
    embed_host_pinned: bool,
    /// Mission #19: Offload routed MoE expert layers exceeding `--resident-experts-gib` to zero-copy pinned host RAM.
    #[arg(long, default_value_t = false, env = "ZINFER_EXPERT_HOST_OFFLOAD")]
    expert_host_offload: bool,
    /// Mission #19: GPU VRAM budget (GiB) for GPU-resident routed expert layers when `--expert-host-offload` is enabled.
    #[arg(long, env = "ZINFER_RESIDENT_EXPERTS_GIB")]
    resident_experts_gib: Option<f64>,
    /// P4 VRAM recipe preset (`max-context`, `max-performance`, `max-features`) auto-sized to GPU VRAM tier.
    #[arg(long, env = "ZINFER_PRESET", value_parser = parse_preset)]
    preset: Option<PresetKind>,
    /// Optional explicit VRAM tier override for `--preset` (`12`, `16`, `24`, `32`).
    #[arg(long, env = "ZINFER_VRAM_TIER", value_parser = parse_vram_tier)]
    vram_tier: Option<VramTier>,
    /// Optional JSON recipe file path (`deploy/recipes/hua35b_v2_*.json`) overriding `--preset`.
    #[arg(long, env = "ZINFER_RECIPE")]
    recipe: Option<PathBuf>,
    /// Repeatable C ABI zero-decode plugin `.so` (`path.so` or `path.so:{config_json}`).
    #[arg(long = "plugin", value_name = "SO_PATH[:CONFIG_JSON]")]
    plugins: Vec<String>,
    /// Override Concept-CRAM damped Potts solver (`true` = damped Potts + Hoover early-stop, `false` = legacy undamped).
    #[arg(long, env = "ZINFER_NCM_CRAM_DAMPED")]
    ncm_cram_damped: Option<bool>,
    /// Override Concept-CRAM relaxation steps K (default: 8 for decoupled damped Potts, else checkpoint config).
    #[arg(long, env = "ZINFER_NCM_CRAM_STEPS")]
    ncm_cram_steps: Option<usize>,
    /// Override Concept-CRAM damping rate eta (default: checkpoint cram_eta / cram_step_size).
    #[arg(long, env = "ZINFER_NCM_CRAM_ETA")]
    ncm_cram_eta: Option<f32>,
    #[arg(long, default_value_t = zinfer::model::workspace::TAU_P1, allow_hyphen_values = true)]
    tau_p1: f32,
    #[arg(long, default_value_t = zinfer::model::workspace::TAU_P2, allow_hyphen_values = true)]
    tau_p2: f32,
    #[arg(long, default_value_t = 0, env = "ZINFER_GPU")]
    gpu: i32,
    /// Refuse to start unless the GPU sits on this PCI bus id.
    #[arg(long)]
    require_pci: Option<String>,
    #[arg(long, default_value = "sealkv3", value_parser = parse_kv)]
    kv_dtype: KvDtype,
    #[arg(long, default_value_t = 1)]
    max_seqs: usize,
    #[arg(long, default_value_t = 1_048_576)]
    max_ctx: usize,
    /// Tokens per forward (prefill chunk).
    #[arg(long, default_value_t = 512)]
    max_tokens: usize,
    #[arg(long, default_value_t = 1_048_576)]
    kv_pool_tokens: usize,
    /// GPU Radix checkpoint slots (`0` saves checkpoints directly to pinned CPU RAM, saving 63.55 MiB/slot).
    #[arg(long, default_value_t = 1)]
    gpu_ckpts: usize,
    #[arg(long, default_value_t = 16)]
    cpu_ckpts: usize,
    /// Dedicated KV tokens reserved for the uncacheable 5-in-1 `aux_slot` (default 8192 = ~24 MiB in SealKV4).
    #[arg(long, default_value_t = 8192)]
    aux_kv_tokens: usize,
    /// Disable the dedicated uncacheable 5-in-1 `aux_slot` (auxiliary endpoints share chat Radix KV pool).
    #[arg(long)]
    no_aux_slot: bool,
    #[arg(long)]
    no_cuda_graphs: bool,
    /// Skip per-slot speculative prefix buffers (-72.56 MiB/stream with rank-1 GDN); keeps batched MTP verify via snapshot+replay on reject.
    #[arg(long)]
    no_spec_prefixes: bool,
    /// Ignore the UpLoop / CRAM sidecars and run the plain 40-layer stack.
    #[arg(long)]
    no_loop: bool,
}
#[derive(Args)]
struct ServeArgs {
    #[command(flatten)]
    engine: EngineArgs,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8000)]
    port: u16,
    #[arg(long, default_value = "hua-35b")]
    model_name: String,
    /// Tokenizer override (default: the bundle's tokenizer sidecar).
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// SQLite store for preferences, playbook and the WSP audit log.
    #[arg(long, env = "ZINFER_DB")]
    db: Option<PathBuf>,
    #[arg(long)]
    default_loops: Option<usize>,
    #[arg(long, value_parser = parse_halt)]
    halt_mode: Option<HaltMode>,
    #[arg(long, default_value = "mtp", value_parser = parse_spec)]
    spec_mode: SpecMode,
    /// Default max output tokens when a request omits `max_tokens` (default: Qwen4/bundle layered config, 131072).
    #[arg(long, env = "ZINFER_DEFAULT_MAX_TOKENS")]
    default_max_tokens: Option<usize>,
    #[arg(long, default_value_t = 256)]
    prefill_chunk: usize,
    /// Skip the per-slot recurrent snapshots (saves VRAM; disables MTP / LoopMax speculation).
    #[arg(long)]
    no_spec: bool,
    /// Deterministic sampling seed (per-request streams derive from it).
    #[arg(long)]
    seed: Option<u64>,
    /// Optional multimodal encoder sidecar URL (e.g. http://127.0.0.1:8094) for native image/video/audio.
    #[arg(long, env = "ZINFER_MM_SIDECAR_URL")]
    mm_sidecar_url: Option<String>,
    /// Opt-in native Rust+CUDA vision/audio encoders inside zinfer (OFF by default; zero VRAM when off).
    #[arg(long, default_value_t = false, env = "ZINFER_NATIVE_MM")]
    native_mm: bool,
    /// Path to `vision.safetensors` for `--native-mm` (`Qwen4MoeVisionModel`, ~853 MiB BF16).
    #[arg(long, env = "ZINFER_VISION_SIDECAR")]
    vision_sidecar: Option<PathBuf>,
    /// Path to `audio.safetensors` for `--native-mm` (`AuT` + `AuT65HzBridge`, ~1.29 GiB BF16).
    #[arg(long, env = "ZINFER_AUDIO_SIDECAR")]
    audio_sidecar: Option<PathBuf>,
    /// Optional `ZLC1` Latent Clipboard projector `.safetensors` (or compatible NCM sidecar) for `clipboard_refs` injection.
    #[arg(long, env = "ZINFER_CLIPBOARD_SIDECAR")]
    clipboard_sidecar: Option<PathBuf>,
}
#[derive(Args)]
struct DumpArgs {
    #[command(flatten)]
    engine: EngineArgs,
    /// Comma-separated token ids.
    #[arg(long, value_delimiter = ',')]
    tokens: Vec<u32>,
    #[arg(long)]
    out: PathBuf,
    /// Logits for every token instead of only the last one.
    #[arg(long)]
    all_rows: bool,
    #[arg(long)]
    num_loops: Option<usize>,
    #[arg(long, default_value = "off", value_parser = parse_halt)]
    halt_mode: HaltMode,
}

fn parse_kv(s: &str) -> Result<KvDtype, String> {
    KvDtype::parse(s).ok_or_else(|| format!("unknown kv dtype {s:?} (f16, q8, q4, sealkv3, sealkv2, sealkv4, sealkv2_qjl, sealkv25_polar)"))
}
fn parse_halt(s: &str) -> Result<HaltMode, String> {
    HaltMode::parse(s).ok_or_else(|| format!("unknown halt mode {s:?} (off, soft, early_exit, syndrome/auto, phase_latch, entropy_probe)"))
}
fn parse_halt_probe(s: &str) -> Result<zinfer::model::loopres::HaltProbeKind, String> {
    zinfer::model::loopres::HaltProbeKind::parse(s).ok_or_else(|| format!("unknown halt probe {s:?} (lite, ebm)"))
}
fn parse_spec(s: &str) -> Result<SpecMode, String> {
    SpecMode::parse(s).ok_or_else(|| format!("unknown spec mode {s:?} (off, mtp, mtp_k4, mtp_k5, mtp_k6, mtp_adaptive, amtp, loopmax, dflash2, treespark, dflash2_tree)"))
}
fn parse_preset(s: &str) -> Result<PresetKind, String> {
    PresetKind::parse(s).ok_or_else(|| format!("unknown preset {s:?} (max-context, max-performance, max-features)"))
}
fn parse_vram_tier(s: &str) -> Result<VramTier, String> {
    VramTier::parse(s).ok_or_else(|| format!("unknown vram tier {s:?} (12, 16, 24, 32)"))
}


impl EngineArgs {
    fn resolve_recipe(&self, total_vram_gib: Option<f64>) -> Result<Option<VramRecipe>> {
        if let Some(path) = self.recipe.as_deref() {
            return Ok(Some(VramRecipe::load_json(path)?));
        }
        if let Some(preset) = self.preset {
            let tier = self.vram_tier.unwrap_or_else(|| {
                total_vram_gib.map(VramTier::from_total_vram_gib).unwrap_or(VramTier::Gb32)
            });
            let r = VramRecipe::canonical(tier, preset);
            r.validate()?;
            return Ok(Some(r));
        }
        Ok(None)
    }

    fn engine_config_with_recipe(&self, spec: bool, recipe: Option<&VramRecipe>) -> Result<EngineConfig> {
        self.engine_config_with_recipe_and_min_draft(spec, recipe, 0)
    }

    fn engine_config_with_recipe_and_min_draft(
        &self,
        spec: bool,
        recipe: Option<&VramRecipe>,
        min_spec_draft: usize,
    ) -> Result<EngineConfig> {
        let env_spec_draft = std::env::var("ZINFER_SPEC_DRAFT")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(zinfer::scheduler::batcher::SPEC_DRAFT);
        let spec_draft = env_spec_draft.max(min_spec_draft).clamp(1, 32);
        let has_dflash2 = self.dflash2_dir.is_some();
        let mut cfg = if let Some(r) = recipe {
            let mut c = r.to_engine_config()?;
            c.spec_draft = spec_draft;
            c.max_logit_rows = zinfer::model::engine::dflash2_required_logit_rows(
                c.max_seqs,
                spec_draft,
                c.max_tokens,
                has_dflash2,
            );
            if !spec {
                c.spec_snapshots = false;
                c.spec_prefixes = false;
            }
            if self.no_spec_prefixes {
                c.spec_prefixes = false;
            }
            if self.no_cuda_graphs {
                c.cuda_graphs = false;
            }
            if self.no_aux_slot {
                c.aux_slot = false;
            }
            c.disable_loop = self.no_loop;
            c
        } else {
            EngineConfig {
                max_seqs: self.max_seqs,
                max_seq_len: self.max_ctx,
                max_tokens: self.max_tokens,
                max_logit_rows: zinfer::model::engine::dflash2_required_logit_rows(
                    self.max_seqs,
                    spec_draft,
                    self.max_tokens,
                    has_dflash2,
                ),
                kv_dtype: self.kv_dtype,
                kv_pool_tokens: self.kv_pool_tokens,
                gpu_ckpts: self.gpu_ckpts,
                cpu_ckpts: self.cpu_ckpts,
                spec_snapshots: spec,
                spec_prefixes: spec && !self.no_spec_prefixes,
                spec_draft,
                cuda_graphs: !self.no_cuda_graphs,
                disable_loop: self.no_loop,
                aux_slot: !self.no_aux_slot,
                aux_kv_tokens: self.aux_kv_tokens,
                ..EngineConfig::default()
            }
        };
        cfg.tau_p1 = self.tau_p1;
        cfg.tau_p2 = self.tau_p2;
        cfg.ncm_sidecar = self.ncm_sidecar.clone();
        cfg.ncm_cram = zinfer::model::ncm::NcmCramOverrides {
            damped: self.ncm_cram_damped,
            steps: self.ncm_cram_steps,
            eta: self.ncm_cram_eta,
            ..Default::default()
        };
        cfg.decision_sidecar = self.decision_sidecar.clone();
        cfg.spotlight_profile = self.spotlight_profile.clone();
        cfg.embed_sidecar = self.embed_sidecar.clone();
        cfg.action_predictor = self.action_predictor.clone();

        cfg.dora_delta = self.dora_delta.clone();
        cfg.dloop_passes = self.dloop_passes;
        cfg.dloop_gate = self.dloop_gate;
        cfg.ddtree_branches = self.ddtree_branches;
        cfg.kv_surgeon_sidecar = self.kv_surgeon_sidecar.clone();
        cfg.zero_entropy_spec |= self.zero_entropy_spec;
        cfg.spec_adaptive_k |= self.spec_adaptive_k;
        if self.jetflash || self.jetflash_jacobi_steps != 1 || self.jetflash_max_nodes != 16 {
            cfg.jetflash.enabled |= self.jetflash;
            cfg.jetflash.jacobi_steps = self.jetflash_jacobi_steps;
            cfg.jetflash.max_tree_nodes = self.jetflash_max_nodes;
            cfg.jetflash.validate()?;
            if cfg.jetflash.enabled {
                cfg.zero_entropy_spec = true;
            }
        }
        cfg.loopmax_drafter = self.loopmax_drafter.clone();
        cfg.dflash2_dir = self.dflash2_dir.clone();
        if self.hyperspec_v2 {
            cfg.hyperspec = zinfer::model::hyperspec::HyperSpecConfig::full_v2();
            cfg.jetflash.enabled = true;
            cfg.zero_entropy_spec = true;
        } else if self.hyperspec {
            cfg.hyperspec = zinfer::model::hyperspec::HyperSpecConfig::full_profile_b();
            cfg.jetflash.enabled = true;
            cfg.zero_entropy_spec = true;
        }
        if self.dfly2_zero_kv {
            cfg.hyperspec.dfly2_zero_kv = true;
        }
        if self.loopmax_min_match != zinfer::model::hyperspec::LOOPMAX_MIN_MATCH {
            cfg.hyperspec.loopmax.min_match = self.loopmax_min_match;
        }
        if self.dneo_rej_mem_cap > 0 {
            cfg.hyperspec.dneo_rejection_memory_cap = self.dneo_rej_mem_cap;
        }
        cfg.hyperspec.validate()?;
        if self.flashloop || self.flashloop_kv.is_some() {
            let policy = match self.flashloop_kv.as_deref() {
                Some(s) => zinfer::model::loopres::FlashLoopKvPolicy::parse(s)
                    .ok_or_else(|| anyhow::anyhow!("unknown --flashloop-kv policy {s:?} (expected full, share-base, residual-4bit)"))?,
                None => zinfer::model::loopres::FlashLoopKvPolicy::ShareBaseKv,
            };
            cfg.flashloop = zinfer::model::loopres::FlashLoopConfig::enabled_default(policy);
        }
        if self.no_loopres_early_exit {
            cfg.loopres_early_exit = false;
        } else if let Some(ee) = self.loopres_early_exit {
            cfg.loopres_early_exit = ee;
        }
        cfg.halt_probe = self.halt_probe;
        cfg.lite_halt_probe = self.lite_halt_probe.clone();
        cfg.coda_kv_offload |= self.coda || self.coda_host_gib.is_some();
        if let Some(g) = self.coda_host_gib {
            cfg.coda_host_gib = g;
        } else if self.coda && cfg.coda_host_gib <= 0.0 {
            cfg.coda_host_gib = 8.0;
        }
        cfg.embed_host_pinned |= self.embed_host_pinned;
        cfg.expert_host_offload |= self.expert_host_offload || self.resident_experts_gib.is_some();
        if let Some(g) = self.resident_experts_gib {
            cfg.resident_experts_gib = g;
        }
        cfg.plugins = self.plugins.iter().map(|s| zinfer::plugin::parse_plugin_spec(s)).collect();
        Ok(cfg)
    }

    fn engine_config(&self, spec: bool) -> EngineConfig {
        self.engine_config_with_recipe(spec, None).expect("engine_config without recipe is infallible")
    }

    fn load_with_min_spec_draft(&self, spec: bool, min_spec_draft: usize) -> Result<Engine> {
        let dev = select_device(self.gpu, self.require_pci.as_deref())?;
        let total_gib = dev.total_mem as f64 / (1u64 << 30) as f64;
        eprintln!(
            "[zinfer] GPU {} ({}, sm_{}{} {}, {} SMs, {:.1}/{:.1} GiB free/total, fp8={} pdl={} nvfp4={}, built=[{}])",
            dev.index,
            dev.pci_bus_id,
            dev.cc_major,
            dev.cc_minor,
            dev.arch_family(),
            dev.sm_count,
            dev.free_mem as f64 / (1u64 << 30) as f64,
            total_gib,
            dev.supports_fp8(),
            dev.supports_pdl(),
            dev.supports_nvfp4(),
            option_env!("ZINFER_COMPILED_CUDA_ARCHS").unwrap_or("unknown"),
        );
        let recipe = self.resolve_recipe(Some(total_gib))?;
        if let Some(ref r) = recipe {
            let rep = r.estimate_vram_report()?;
            eprintln!(
                "[zinfer] P4 recipe={} ({}) | est={:.2}/{:.2} GiB (headroom={:.2} GiB, kv={} {}, aux_slot={}, gpu_ckpts={}, cpu_ckpts={})",
                r.recipe_id,
                r.preset.as_str(),
                rep.total_vram_gib,
                rep.usable_vram_gib,
                rep.headroom_gib,
                r.kv_dtype,
                r.kv_pool_tokens,
                r.aux_slot,
                r.gpu_ckpts,
                r.cpu_ckpts,
            );
        }
        let cfg = self.engine_config_with_recipe_and_min_draft(spec, recipe.as_ref(), min_spec_draft)?;
        let bundle = Bundle::open_with_sidecar(&self.bundle, self.loop_sidecar.as_deref()).with_context(|| format!("opening bundle {}", self.bundle.display()))?;
        Engine::load(&bundle, cfg)
    }
}

fn wsp_from_bundle(bundle: &Bundle) -> Result<Option<SharedWsp>> {
    if bundle.workspace.is_some() || bundle.loopres.is_some() { return Ok(None); }
    let Some(lp) = bundle.loop_cfg.as_ref().filter(|_| bundle.has_loop_modules()) else { return Ok(None) };
    let (m, c, d) = (lp.cram_slots, lp.cram_classes, bundle.arch().hidden_size);
    let k_raw = bundle.loop_f32("cram.K_raw")?;
    let b = bundle.loop_f32("cram.B")?;
    let state = WspState { m, c, d, k_eff: k_eff_from_raw(&k_raw, m, c), b, steer: None, version: 0 };
    let guard = WspGuard { max_abs: 100.0, max_rel_change: 0.5, max_rank: 64, max_alpha: 4.0, max_snapshots: 32 };
    Ok(Some(Arc::new(parking_lot::Mutex::new(WspEngine::new(state, guard)))))
}

fn tokenizer_path(args: &ServeArgs, bundle: &Bundle) -> Result<PathBuf> {
    args.tokenizer
        .clone()
        .or_else(|| bundle.tokenizer_path())
        .context("no tokenizer: pass --tokenizer or add tokenizer/tokenizer.json to the bundle")
}

fn serve(args: ServeArgs) -> Result<()> {
    // CPU-side metadata (tokenizer, WSP initial state) comes from a host-only bundle open; the GPU
    // worker opens it again on its own thread, where the CUDA context lives.
    let bundle = Bundle::open_with_sidecar(&args.engine.bundle, args.engine.loop_sidecar.as_deref())?;
    let arch = bundle.arch().clone();
    if let Some(ncm_path) = args.engine.ncm_sidecar.as_deref() {
        let (resolved, ncm_cfg) = zinfer::model::ncm::NcmSidecar::open_config(ncm_path, &arch)
            .with_context(|| format!("opening NCM sidecar {}", ncm_path.display()))?;
        eprintln!(
            "[zinfer] NCM sidecar validated: {} (d_model={}, d_concept={}, d_mid={}, halt_hidden={})",
            resolved.display(),
            ncm_cfg.d_model,
            ncm_cfg.d_concept,
            ncm_cfg.d_mid,
            ncm_cfg.halt_hidden
        );
    }
    if let Some(ap_path) = args.engine.action_predictor.as_deref() {
        let expected_sha = bundle
            .meta
            .base_model_sha
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| zinfer::model::action_predictor::compute_base_bundle_sha(&bundle.dir).ok());
        let (ap_meta, _) = zinfer::model::action_predictor::validate_action_predictor(
            ap_path,
            expected_sha.as_deref(),
            Some(&arch),
        )
        .with_context(|| format!("validating action predictor sidecar {}", ap_path.display()))?;
        eprintln!(
            "[zinfer] action predictor validated: {} (schema={}, abi={}, base_sha={}, tensors={}, size={:.2} MiB, stop_layer={})",
            ap_meta.path.display(),
            ap_meta.schema_version,
            ap_meta.zf_abi_version,
            ap_meta.base_model_sha,
            ap_meta.tensor_count,
            ap_meta.size_bytes as f64 / (1024.0 * 1024.0),
            ap_meta.cfg.preferred_stop_layer,
        );
    }

    let tok_path = tokenizer_path(&args, &bundle)?;
    let tokenizer =
        Arc::new(tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| anyhow::anyhow!("loading {}: {e}", tok_path.display()))?);
    let specials = zinfer::sampling::SpecialTokenIds::from_tokenizer(&tokenizer);
    let registry = match specials.tool_call_end {
        Some(tce) => {
            let env = build_tok_env((*tokenizer).clone(), tce, arch.vocab_size)?;
            Some(Arc::new(ToolGrammarRegistry::new(env, tce)?))
        }
        None => None,
    };
    let wsp = wsp_from_bundle(&bundle)?;
    let gen_defaults = bundle.generation_defaults.clone();
    let max_loops = bundle.loop_cfg.as_ref().filter(|_| !args.engine.no_loop).map_or(1, |l| l.max_loops);
    let default_loops =
        args.default_loops.unwrap_or_else(|| bundle.loop_cfg.as_ref().filter(|_| !args.engine.no_loop).map_or(1, |l| l.loop_steps));
    let default_halt = args.halt_mode.unwrap_or(if !args.engine.no_loop && bundle.workspace.is_some() { HaltMode::Syndrome } else { HaltMode::Off });
    drop(bundle);

    let store = args.db.as_deref().map(Store::open).transpose()?.map(Arc::new);
    let engine_args = args.engine.clone();
    let spec = !args.no_spec;
    let min_spec_draft = if spec { args.spec_mode.default_draft_k() } else { 0 };
    let mut stop_ids = server::stop_token_ids(&tokenizer, arch.eos_token_id);
    if let Some(eos_ids) = &gen_defaults.eos_token_ids {
        stop_ids.extend(eos_ids.iter().copied());
    }
    let batcher = BatcherHandle::spawn(
        move || engine_args.load_with_min_spec_draft(spec, min_spec_draft),
        BatcherConfig { prefill_chunk: args.prefill_chunk, seed: args.seed },
        tokenizer.clone(),
        specials,
        stop_ids,
        wsp.clone(),
    )?;
    eprintln!("[zinfer] engine ready: {}", batcher.info);
    let allow_local_media = matches!(args.host.as_str(), "127.0.0.1" | "localhost" | "::1");
    let mm_encoder = if args.native_mm {
        let auto_vision = args.vision_sidecar.clone().or_else(|| {
            let candidate = args.engine.bundle.join("vision.safetensors");
            candidate.is_file().then_some(candidate)
        });
        let native = zinfer::model::mm::NativeMmEngine::load(
            args.engine.gpu,
            auto_vision.as_deref(),
            args.audio_sidecar.as_deref(),
        )?;
        eprintln!(
            "[zinfer] native Rust+CUDA multimodal enabled: vram={:.1} MiB (vision={}, audio={}, image_pixels={}..={}, allow_local_media={allow_local_media})",
            native.vram_mib(),
            native.vision.is_some(),
            native.audio.is_some(),
            native.image_min_pixels,
            native.image_max_pixels,
        );
        Some(Arc::new(zinfer::model::mm::MmEncoder::NativeCuda {
            engine: parking_lot::Mutex::new(native),
            hidden_size: arch.hidden_size,
        }))
    } else {
        args.mm_sidecar_url.as_ref().map(|url| {
            eprintln!("[zinfer] multimodal sidecar enabled: {url} (allow_local_media={allow_local_media})");
            Arc::new(zinfer::model::mm::MmEncoder::SidecarHttp {
                url: url.clone(),
                hidden_size: arch.hidden_size,
            })
        })
    };
    let effective_max_ctx = batcher
        .info
        .get("max_seq_len")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .unwrap_or(args.engine.max_ctx);
    let default_max_tokens = args
        .default_max_tokens
        .unwrap_or_else(|| gen_defaults.effective_default_max_tokens(effective_max_ctx))
        .clamp(1, effective_max_ctx.max(1));
    let cfg = ServerConfig {
        model_name: args.model_name.clone(),
        max_ctx: effective_max_ctx,
        default_max_tokens,
        generation_defaults: gen_defaults,
        default_loops: default_loops.clamp(1, max_loops),
        max_loops,
        default_halt,
        tau_p1: args.engine.tau_p1,
        tau_p2: args.engine.tau_p2,
        default_spec: args.spec_mode,
        allow_local_media,
    };
    let clipboard_projector = args
        .clipboard_sidecar
        .as_deref()
        .map(|p| -> Result<Arc<zinfer::model::clipboard::ClipboardProjector>> {
            let proj = zinfer::model::clipboard::ClipboardProjector::load_safetensors(p, None)?;
            eprintln!(
                "[zinfer] latent clipboard projector loaded: {} (space_id={}, {}->{}->{}, target_rms={:.4})",
                p.display(),
                proj.space_id,
                proj.d_concept,
                proj.d_mid,
                proj.d_model,
                proj.target_rms
            );
            Ok(Arc::new(proj))
        })
        .transpose()?;
    let state = server::app_state_with_clipboard(
        cfg,
        batcher,
        tokenizer,
        registry,
        store,
        wsp,
        mm_encoder,
        clipboard_projector,
        arch.eos_token_id,
    );
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move {
        let addr = format!("{}:{}", args.host, args.port);
        let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("binding {addr}"))?;
        eprintln!("[zinfer] listening on http://{addr}");
        axum::serve(listener, server::router(state))
            .with_graceful_shutdown(async {
                let _ = tokio::signal::ctrl_c().await;
            })
            .await?;
        Ok(())
    })
}

/// Minimal `.npy` (v1.0, little-endian float32, C order) writer.
fn write_npy(path: &Path, shape: &[usize], data: &[f32]) -> Result<()> {
    let dims = shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ");
    let dims = if shape.len() == 1 { format!("{dims},") } else { dims };
    let mut header = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({dims}), }}");
    let total = 10 + header.len() + 1;
    header.push_str(&" ".repeat((64 - total % 64) % 64));
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for x in data {
        out.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

fn dump_logits(args: DumpArgs) -> Result<()> {
    if args.tokens.is_empty() {
        bail!("--tokens is empty");
    }
    let mut ea = args.engine.clone();
    ea.max_seqs = 1;
    ea.max_tokens = ea.max_tokens.max(args.tokens.len());
    ea.kv_pool_tokens = ea.kv_pool_tokens.min(ea.max_ctx.max(args.tokens.len() + 16));
    ea.gpu_ckpts = 1;
    ea.cpu_ckpts = 0;
    ea.no_cuda_graphs = true;
    let mut cfg = ea.engine_config(false);
    cfg.max_seq_len = cfg.max_seq_len.max(args.tokens.len() + 16);
    cfg.max_logit_rows = if args.all_rows { args.tokens.len() } else { 1 };
    let dev = select_device(ea.gpu, ea.require_pci.as_deref())?;
    eprintln!("[zinfer] GPU {} ({})", dev.index, dev.pci_bus_id);
    let bundle = Bundle::open_with_sidecar(&ea.bundle, ea.loop_sidecar.as_deref())?;
    let mut engine = Engine::load(&bundle, cfg)?;
    let blocks: Vec<u32> = (0..(args.tokens.len().div_ceil(16)) as u32).collect();
    zinfer::scheduler::pool::PoolBackend::set_block_table(&mut engine, 0, 0, &blocks)?;
    zinfer::scheduler::pool::PoolBackend::zero_recurrent(&mut engine, 0)?;
    let num_loops = args.num_loops.unwrap_or_else(|| engine.loop_cfg.as_ref().map_or(1, |l| l.loop_steps));
    let seqs = [StepSeq { slot: 0, tokens: &args.tokens, start_pos: 0, prev: &[], all_logits: args.all_rows }];
    engine.forward_seqs(&seqs, &StepOptions { num_loops, halt_mode: args.halt_mode, tau_p1: ea.tau_p1, tau_p2: ea.tau_p2, ..Default::default() })?;
    let logits = engine.logits_to_host()?;
    let rows = if args.all_rows { args.tokens.len() } else { 1 };
    write_npy(&args.out, &[rows, engine.arch.vocab_size], &logits)?;
    eprintln!("[zinfer] wrote {} ([{rows}, {}] float32)", args.out.display(), engine.arch.vocab_size);
    Ok(())
}

fn inspect(dir: &Path) -> Result<()> {
    let b = Bundle::open(dir)?;
    b.validate()?;
    let a = b.arch();
    let slots = SlotMap::new(a, b.loop_cfg.as_ref());
    let r = b.loop_cfg.as_ref().map_or(1, |l| l.loop_steps);
    let steps = layer_schedule(a, b.loop_cfg.as_ref(), r);
    let report = serde_json::json!({
        "model_name": b.meta.model_name,
        "quant": b.meta.quant,
        "layers": a.num_layers(),
        "linear_layers": a.linear_layers().count(),
        "full_layers": a.full_layers().collect::<Vec<_>>(),
        "hidden": a.hidden_size,
        "hc_count": a.hc_count,
        "vocab": a.vocab_size,
        "ple_layer": a.ple_layer,
        "mtp_layers": a.mtp_layers,
        "loop": b.loop_cfg,
        "effective_layers": steps.len(),
        "gdn_cache_layers": slots.n_gdn_cache_layers(),
        "extra_gdn_slots": slots.n_extra_gdn_slots(),
        "kv_cache_layers": slots.n_kv_cache_layers(),
        "loop_modules": b.has_loop_modules(),
        "ple_engram": b.ple_dir(),
        "tokenizer": b.tokenizer_path(),
        "overrefusal": b.overrefusal()?.is_some(),
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
fn bench_spec(args: BenchSpecArgs) -> Result<()> {
    let strict_policy = zinfer::model::hyperspec_v2::StrictSpecPolicy {
        enforce_real_eos: true,
        block_lossy_mze: !args.allow_non_official_lossy,
        tenant_isolation_required: true,
    };
    let arms: Vec<&str> = args.arms.split(',').map(str::trim).filter(|s| !s.is_empty()).collect();
    for &arm in &arms {
        strict_policy.validate_request(arm, args.temperature, args.ignore_eos, false, false)?;
    }
    let sample_params = zinfer::sampling::params::SamplingParams {
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        min_p: 0.0,
        presence_penalty: 0.0,
        repetition_penalty: 1.0,
        ..Default::default()
    };
    let conc = args.concurrency.max(1);
    let mut ea = args.engine.clone();
    ea.max_seqs = conc;
    let max_ctx_cap = if args.prompts_jsonl.is_some() {
        4096usize.max(args.max_new.saturating_add(2048))
    } else {
        4096usize
    };
    ea.max_ctx = ea.max_ctx.min(max_ctx_cap).max(2048);
    ea.max_tokens = ea.max_tokens.max(512);
    ea.kv_pool_tokens = ea.max_ctx * conc;
    ea.gpu_ckpts = 1;
    ea.cpu_ckpts = 0;
    // Mission #50 P2: Preserve R=1 baseline when neither `--loop-sidecar` nor `--default-loops`
    // is passed, while honoring `--loop-sidecar` / `--default-loops` unless `--no-loop` was set.
    if !ea.no_loop && ea.loop_sidecar.is_none() && args.default_loops.is_none() {
        ea.no_loop = true;
    }
    let max_arm_k = arms.iter().copied().fold(7usize, |acc, a| {
        let need = match a {
            "ubtree48" | "ubdmtp48" => 48,
            "ubtree32" | "ubdmtp32" => 32,
            "dflash" | "dflash16" | "dmtp" | "dmtp16" | "ubtree16" | "ubdmtp16" | "ubdmtp_hybrid"
            | "dflash2_16" | "jetflash_16" | "hyperspec_16" | "hyperspec_v2_16" | "loopmax" => 16,
            "ubtree12" | "ubdmtp12" => 12,
            _ => 8,
        };
        acc.max(need)
    });
    let mut cfg = ea.engine_config(true);
    // `bench-spec` loads/unloads drafters per arm so `off` runs cleanly and consecutive DFlash-2/LoopMax arms reuse the loaded drafter.
    cfg.dflash2_dir = None;
    cfg.spec_draft = cfg.spec_draft.max(max_arm_k);
    let spec_draft_window = cfg.spec_draft;
    let loopmax_rows = if arms.iter().any(|a| a.starts_with("loopmax")) || ea.loop_sidecar.is_some() {
        let lm = zinfer::model::hyperspec::LoopMaxTwoStageConfig::default();
        lm.max_extend_blocks * lm.block_size + 2
    } else {
        0
    };
    cfg.max_logit_rows = cfg.max_logit_rows
        .max(zinfer::model::spec_drafter::MAX_TREE_NODES)
        .max(conc * (cfg.spec_draft + 1))
        .max(loopmax_rows);
    let dev = select_device(ea.gpu, ea.require_pci.as_deref())?;
    eprintln!(
        "[bench-spec] GPU {} ({}) | conc={} | kv={:?} | max_new={} | real_eos=true (ignore_eos=false) | T={:.2} top_p={:.2} top_k={} seed={}",
        dev.index, dev.pci_bus_id, conc, ea.kv_dtype, args.max_new, args.temperature, args.top_p, args.top_k, args.seed
    );
    let bundle = Bundle::open_with_sidecar(&ea.bundle, ea.loop_sidecar.as_deref())?;
    let tok_path = bundle.tokenizer_path().context("bundle missing tokenizer.json")?;
    let tokenizer = tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| anyhow::anyhow!("tokenizer load: {e}"))?;
    let mut engine = Engine::load(&bundle, cfg)?;
    if let Some(r) = args.default_loops {
        if let Some(ref mut lc) = engine.loop_cfg {
            lc.loop_steps = r.clamp(1, lc.max_loops);
        } else {
            anyhow::bail!("--default-loops {r} requested, but bundle/sidecar has no active loop modules (pass --loop-sidecar and omit --no-loop)");
        }
    }
    let active_loops = engine.loop_cfg.as_ref().map_or(1, |lc| lc.loop_steps);
    eprintln!(
        "[bench-spec] active_loops={} (loop_sidecar={}, loopres_early_exit={})",
        active_loops,
        ea.loop_sidecar.as_deref().map_or("none".to_string(), |p| p.display().to_string()),
        engine.cfg.loopres_early_exit
    );
    let eos = engine.arch.eos_token_id;

    let loaded_prompts: Vec<(String, String)> = if let Some(ref ppath) = args.prompts_jsonl {
        let raw = std::fs::read_to_string(ppath)
            .with_context(|| format!("reading --prompts-jsonl {}", ppath.display()))?;
        let entries = zinfer::model::engine::parse_prompts_jsonl_str(&raw)?;
        anyhow::ensure!(!entries.is_empty(), "--prompts-jsonl {} contains zero prompts", ppath.display());
        eprintln!("[bench-spec] loaded {} prompts from {}", entries.len(), ppath.display());
        entries.into_iter().map(|e| (e.id, e.formatted_prompt)).collect()
    } else {
        vec![
            ("rust_spsc".into(), "<|im_start|>user\nImplement a lock-free single-producer single-consumer ring buffer in Rust using AtomicUsize with Acquire/Release ordering, cache-line padding, and a complete unit test.<|im_end|>\n<|im_start|>assistant\n<think>\n".into()),
            ("math_num".into(), "<|im_start|>user\nFind the smallest positive integer n such that 2^n + 3^n is divisible by 13 and prove your answer step by step.<|im_end|>\n<|im_start|>assistant\n<think>\n".into()),
            ("json_schema".into(), "<|im_start|>user\nGenerate a detailed OpenAPI 3.1 JSON schema for a distributed task scheduler with endpoints for submit, cancel, status, worker heartbeat, and structured error codes.<|im_end|>\n<|im_start|>assistant\n".into()),
            ("code_edit".into(), "<|im_start|>user\nRefactor this Python cache class to add thread-safe LRU eviction, TTL expiration, and hit/miss counters:\n```python\nclass Cache:\n    def __init__(self):\n        self.data = {}\n    def get(self, k):\n        return self.data.get(k)\n    def set(self, k, v):\n        self.data[k] = v\n```\n<|im_end|>\n<|im_start|>assistant\n".into()),
        ]
    };
    let enc_prompts: Vec<(String, Vec<u32>)> = loaded_prompts
        .iter()
        .map(|(name, txt)| {
            let enc = tokenizer.encode(txt.as_str(), false).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
            Ok((name.clone(), enc.get_ids().to_vec()))
        })
        .collect::<Result<_>>()?;

    // Warmup 1 short step so CUDA lazy init / cuBLAS handles don't bias arm 0
    let _ = engine.bench_spec_sequence("warmup", "off", &enc_prompts[0].1, 8, eos, 1, false, &sample_params, args.seed)?;
    if let Some(ref tpath) = args.exp01_trace_out {
        engine.set_exp01_trace_out(Some(tpath.as_path()))?;
    }

    let mut baseline_tok_s = 0.0f64;
    let mut baseline_wall_tok_s = 0.0f64;
    let mut json_arms = Vec::new();

    if conc == 1 {
        println!(
            "\n{:<16} | {:>9} | {:>10} | {:>7} | {:>6} | {:>8} | {:>8} | {:>8} | {:>10}",
            "Arm", "Decode t/s", "RealEOS t/s", "Speedup", "Tau", "Wall ms", "Verify ms", "Commit ms", "VerifyMode"
        );
        println!("{}", "-".repeat(103));
    } else {
        println!(
            "\n{:<16} | {:>10} | {:>9} | {:>7} | {:>6} | {:>8} | {:>8} | {:>8} | {:>10}",
            "Arm", "PerStr t/s", "Agg t/s", "Speedup", "Tau", "Wall ms", "Verify ms", "Commit ms", "VerifyMode"
        );
        println!("{}", "-".repeat(102));
    }

    for arm in arms {
        let (kind, fname, budget, hybrid): (&str, Option<&str>, usize, bool) = match arm {
            "off" => ("off", None, 1, false),
            "mtp" | "mtp3" | "mtp_k3" => ("mtp", None, 3, false),
            "mtp4" | "mtp_k4" => ("mtp", None, 4, false),
            "mtp5" | "mtp_k5" => ("mtp", None, 5, false),
            "mtp6" | "mtp_k6" => ("mtp", None, 6, false),
            "mtp7" => ("mtp", None, 7, false),
            "mtp_adaptive" | "mtp-adaptive" => ("mtp_adaptive", None, 6, false),
            "amtp" | "amtp3" => ("amtp", None, 3, false),
            "amtp4" => ("amtp", None, 4, false),
            "amtp5" => ("amtp", None, 5, false),
            "amtp6" => ("amtp", None, 6, false),
            "amtp7" => ("amtp", None, 7, false),
            "dflash6" => ("dflash", Some("arm2_dflash_narrow.safetensors"), 6, false),
            "dflash8" => ("dflash", Some("arm2_dflash_narrow.safetensors"), 8, false),
            "dflash" | "dflash16" => ("dflash", Some("arm2_dflash_narrow.safetensors"), 16, false),
            "dmtp4" => ("dmtp", Some("arm3_dmtp_narrow.safetensors"), 4, false),
            "dmtp6" => ("dmtp", Some("arm3_dmtp_narrow.safetensors"), 6, false),
            "dmtp8" => ("dmtp", Some("arm3_dmtp_narrow.safetensors"), 8, false),
            "dmtp" | "dmtp16" => ("dmtp", Some("arm3_dmtp_narrow.safetensors"), 16, false),
            "ubtree8" => ("ubtree", Some("arm4_ubtree_dflash.safetensors"), 8, false),
            "ubtree12" => ("ubtree", Some("arm4_ubtree_dflash.safetensors"), 12, false),
            "ubtree16" => ("ubtree", Some("arm4_ubtree_dflash.safetensors"), 16, false),
            "ubtree32" => ("ubtree", Some("arm4_ubtree_dflash.safetensors"), 32, false),
            "ubtree48" => ("ubtree", Some("arm4_ubtree_dflash.safetensors"), 48, false),
            "ubdmtp8" => ("ub_dmtp", Some("arm5_ub_dmtp.safetensors"), 8, false),
            "ubdmtp12" => ("ub_dmtp", Some("arm5_ub_dmtp.safetensors"), 12, false),
            "ubdmtp16" => ("ub_dmtp", Some("arm5_ub_dmtp.safetensors"), 16, false),
            "ubdmtp32" => ("ub_dmtp", Some("arm5_ub_dmtp.safetensors"), 32, false),
            "ubdmtp48" => ("ub_dmtp", Some("arm5_ub_dmtp.safetensors"), 48, false),
            "ubdmtp_hybrid" => ("ub_dmtp", Some("arm5_ub_dmtp.safetensors"), 16, true),
            "dflash2" => ("dflash2", None, 0, false),
            "dflash2_4" => ("dflash2", None, 4, false),
            "dflash2_5" => ("dflash2", None, 5, false),
            "dflash2_6" => ("dflash2", None, 6, false),
            "dflash2_8" => ("dflash2", None, 8, false),
            "dflash2_16" => ("dflash2", None, 16, false),
            "dflash2_dcut" => ("dflash2", None, 0, true),
            "dflash2_dloop" => ("dflash2_dloop", None, 0, false),
            "dflash2_zero_entropy" | "dflash2_ze" => ("dflash2_zero_entropy", None, 0, false),
            "dflash2_zero_entropy_4" | "dflash2_ze_4" => ("dflash2_zero_entropy", None, 4, false),
            "dflash2_zero_entropy_5" | "dflash2_ze_5" => ("dflash2_zero_entropy", None, 5, false),
            "dflash2_zero_entropy_6" | "dflash2_ze_6" => ("dflash2_zero_entropy", None, 6, false),
            "dflash2_zero_entropy_8" | "dflash2_ze_8" => ("dflash2_zero_entropy", None, 8, false),
            "dflash2_zero_entropy_16" | "dflash2_ze_16" => ("dflash2_zero_entropy", None, 16, false),
            "dflash2_mze" => ("dflash2_mze", None, 0, false),
            "jetflash" => ("jetflash", None, 0, false),
            "jetflash_8" => ("jetflash", None, 8, false),
            "jetflash_16" => ("jetflash", None, 16, false),
            "hyperspec" => ("hyperspec", None, 0, false),
            "hyperspec_8" => ("hyperspec", None, 8, false),
            "hyperspec_16" => ("hyperspec", None, 16, false),
            "hyperspec_v2" => ("hyperspec_v2", None, 0, true),
            "hyperspec_v2_5" => ("hyperspec_v2", None, 5, true),
            "hyperspec_v2_6" => ("hyperspec_v2", None, 6, true),
            "hyperspec_v2_8" => ("hyperspec_v2", None, 8, true),
            "hyperspec_v2_16" => ("hyperspec_v2", None, 16, true),
            "loopmax" => ("loopmax", None, 0, false),
            "loopmax_4" => ("loopmax", None, 4, false),
            "loopmax_5" => ("loopmax", None, 5, false),
            "loopmax_6" => ("loopmax", None, 6, false),
            "loopmax_8" => ("loopmax", None, 8, false),
            "loopmax_16" => ("loopmax", None, 16, false),
            "loopmax_adaptive" => ("loopmax_adaptive", None, 8, false),
            "treespark" | "tree_spark" | "tree-spark" | "treespark6" => ("treespark", None, 6, false),
            "treespark7" | "tree_spark_7" => ("treespark", None, 7, false),
            "treespark8" | "tree_spark_8" => ("treespark", None, 8, false),
            "dflash2_tree" | "dflash2-tree" | "treespark_dflash2" | "treespark-dflash2" | "dflash2_tree7" => {
                ("dflash2_tree", None, 7, false)
            }
            "dflash2_tree3" => ("dflash2_tree", None, 3, false),
            "dflash2_tree6" => ("dflash2_tree", None, 6, false),
            "dflash2_tree8" => ("dflash2_tree", None, 8, false),
            other => bail!("unknown bench-spec arm {other:?}"),
        };
        if matches!(
            kind,
            "dflash2"
                | "dflash2_dloop"
                | "dflash2_zero_entropy"
                | "dflash2_mze"
                | "dflash2_tree"
                | "jetflash"
                | "hyperspec"
                | "hyperspec_v2"
        ) {
            let dir = args.engine.dflash2_dir.as_ref().context("--dflash2-dir required for dflash2/dflash2_tree/jetflash/hyperspec arms")?;
            engine.unload_spec_drafter();
            if !engine.has_dflash2_drafter() {
                let db = DFlash2Bundle::open(dir)?;
                engine.load_dflash2_drafter(&db)?;
            }
        } else if matches!(kind, "loopmax" | "loopmax_adaptive") {
            engine.unload_spec_drafter();
            if let Some(dir) = args.engine.dflash2_dir.as_ref() {
                if !engine.has_dflash2_drafter() {
                    let db = DFlash2Bundle::open(dir)?;
                    engine.load_dflash2_drafter(&db)?;
                }
            } else {
                engine.unload_dflash2_drafter();
            }
        } else if let Some(f) = fname {
            let dir = args.drafter_dir.as_ref().context("--drafter-dir required for trained drafter arms")?;
            let db = SpecDrafterBundle::open(dir.join(f))?;
            engine.unload_dflash2_drafter();
            engine.load_spec_drafter(&db, ea.max_ctx)?;
        } else {
            engine.unload_spec_drafter();
            engine.unload_dflash2_drafter();
        }
        engine.reset_dflash2_mf_prune_stats();
        engine.reset_dflash2_hybridspec_stats();
        engine.reset_dflash2_foresight_stats();
        if conc > 1 {
            for s in 0..conc {
                let pi = s % enc_prompts.len();
                engine.set_exp01_trace_slot_prompt(s, pi, enc_prompts[pi].0.as_str());
            }
            let batch_prompts: Vec<&[u32]> = (0..conc).map(|i| enc_prompts[i % enc_prompts.len()].1.as_slice()).collect();
            let (streams, m) = engine.bench_spec_concurrent(arm, kind, &batch_prompts, args.max_new, eos, budget, &sample_params, args.seed)?;
            let total_decode_toks: usize = streams.iter().map(|g| g.len().saturating_sub(1)).sum();
            let per_stream_real_eos_tok_s = if m.wall_clock_ms > 0.0 {
                (total_decode_toks as f64 / conc as f64) / (m.wall_clock_ms * 1e-3)
            } else {
                0.0
            };
            let agg_real_eos_tok_s = per_stream_real_eos_tok_s * conc as f64;
            if arm == "off" {
                baseline_tok_s = m.decode_tok_s;
                baseline_wall_tok_s = per_stream_real_eos_tok_s;
            }
            let speedup = if baseline_tok_s > 0.0 { m.decode_tok_s / baseline_tok_s } else { 1.0 };
            let wall_speedup = if baseline_wall_tok_s > 0.0 { per_stream_real_eos_tok_s / baseline_wall_tok_s } else { 1.0 };
            let agg = m.decode_tok_s * conc as f64;
            println!(
                "{:<16} | {:>10.2} | {:>9.2} | {:>6.2}x | {:>6.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>10}",
                arm, m.decode_tok_s, agg, speedup, m.mean_accepted, m.wall_clock_ms, m.avg_verify_ms, m.avg_commit_ms, "STOCHASTIC"
            );
            json_arms.push(serde_json::json!({
                "arm": arm, "concurrency": conc,
                "ignore_eos": false, "eos_stopped": m.eos_stopped,
                "wall_clock_ms": m.wall_clock_ms, "prefill_ms": m.prefill_ms, "decode_ms": m.decode_ms,
                "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "seed": args.seed,
                "decode_tok_s": m.decode_tok_s,
                "real_eos_tok_s": per_stream_real_eos_tok_s,
                "per_stream_tok_s": m.decode_tok_s,
                "per_stream_real_eos_tok_s": per_stream_real_eos_tok_s,
                "agg_tok_s": agg,
                "agg_real_eos_tok_s": agg_real_eos_tok_s,
                "speedup": speedup,
                "wall_speedup": wall_speedup,
                "total_tokens": total_decode_toks,
                "rounds": m.verify_rounds,
                "tau": m.mean_accepted, "avg_draft_ms": m.avg_draft_ms,
                "avg_verify_ms": m.avg_verify_ms, "avg_commit_ms": m.avg_commit_ms,
                "mf_prune_enabled": engine.dflash2_mf_prune_enabled(),
                "mean_gamma_eff": engine.dflash2_mf_prune_stats().mean_gamma_eff(),
                "mean_saved_verify_tokens": engine.dflash2_mf_prune_stats().mean_saved_verify_tokens(),
                "foresight_enabled": engine.dflash2_async_foresight_enabled(),
                "foresight_launches": engine.dflash2_foresight_stats().launches,
                "foresight_hits": engine.dflash2_foresight_stats().hits,
                "foresight_misses": engine.dflash2_foresight_stats().misses,
                "foresight_hit_rate": engine.dflash2_foresight_stats().hit_rate(),
                "foresight_avg_verify_trunc": engine.dflash2_foresight_stats().avg_verify_trunc(),
                "hybridspec_enabled": engine.dflash2_hybridspec_enabled(),
                "hybridspec_steps": engine.dflash2_hybridspec_stats().steps,
                "hybridspec_avg_width": engine.dflash2_hybridspec_stats().avg_width(),
                "dflash2_telemetry": engine.dflash2_telemetry_json(),
                "stochastic_lossless": true, "hard_rejections_enforced": true,
            }));
            continue;
        }

        let mut total_toks = 0usize;
        let mut total_rounds = 0usize;
        let mut total_ms = 0.0f64;
        let mut total_wall_ms = 0.0f64;
        let mut eos_completed = 0usize;
        let mut sum_d = 0.0f64;
        let mut sum_v = 0.0f64;
        let mut sum_c = 0.0f64;
        let mut per_prompt = Vec::new();

        for (pi, (pname, pids)) in enc_prompts.iter().enumerate() {
            engine.set_exp01_trace_prompt(pi, pname.as_str());
            let m = engine.bench_spec_sequence(arm, kind, pids, args.max_new, eos, budget, hybrid, &sample_params, args.seed.wrapping_add(pi as u64))?;
            let dtok = m.tokens.len().saturating_sub(1);
            total_toks += dtok;
            total_rounds += m.verify_rounds;
            total_ms += m.decode_ms;
            total_wall_ms += m.wall_clock_ms;
            if m.eos_stopped {
                eos_completed += 1;
            }
            sum_d += m.avg_draft_ms * m.verify_rounds as f64;
            sum_v += m.avg_verify_ms * m.verify_rounds as f64;
            sum_c += m.avg_commit_ms * m.verify_rounds as f64;
            per_prompt.push(serde_json::json!({
                "prompt": pname, "decode_tok_s": m.decode_tok_s, "real_eos_tok_s": m.real_eos_tok_s(),
                "wall_clock_ms": m.wall_clock_ms, "eos_stopped": m.eos_stopped, "tau": m.mean_accepted,
                "rounds": m.verify_rounds, "tokens": dtok,
                "draft_ms": m.avg_draft_ms, "verify_ms": m.avg_verify_ms, "commit_ms": m.avg_commit_ms,
            }));
        }
        let agg_tok_s = if total_ms > 0.0 { total_toks as f64 / (total_ms * 1e-3) } else { 0.0 };
        let real_eos_tok_s = if total_wall_ms > 0.0 { total_toks as f64 / (total_wall_ms * 1e-3) } else { 0.0 };
        if arm == "off" {
            baseline_tok_s = agg_tok_s;
            baseline_wall_tok_s = real_eos_tok_s;
        }
        let speedup = if baseline_tok_s > 0.0 { agg_tok_s / baseline_tok_s } else { 1.0 };
        let wall_speedup = if baseline_wall_tok_s > 0.0 { real_eos_tok_s / baseline_wall_tok_s } else { 1.0 };
        let tau = if total_rounds > 0 { total_toks as f64 / total_rounds as f64 } else { 1.0 };
        let ad = if total_rounds > 0 { sum_d / total_rounds as f64 } else { 0.0 };
        let av = if total_rounds > 0 { sum_v / total_rounds as f64 } else { 0.0 };
        let ac = if total_rounds > 0 { sum_c / total_rounds as f64 } else { 0.0 };
        println!(
            "{:<16} | {:>9.2} | {:>10.2} | {:>6.2}x | {:>6.2} | {:>8.2} | {:>8.2} | {:>8.2} | {:>10}",
            arm, agg_tok_s, real_eos_tok_s, wall_speedup, tau, total_wall_ms, av, ac, "STOCHASTIC"
        );
        json_arms.push(serde_json::json!({
            "arm": arm,
            "ignore_eos": false,
            "eos_completed_prompts": eos_completed,
            "prompts_total": enc_prompts.len(),
            "temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k, "seed": args.seed,
            "decode_tok_s": agg_tok_s, "real_eos_tok_s": real_eos_tok_s,
            "wall_clock_ms": total_wall_ms, "speedup": speedup, "wall_speedup": wall_speedup, "tau": tau,
            "avg_draft_ms": ad, "avg_verify_ms": av, "avg_commit_ms": ac,
            "mf_prune_enabled": engine.dflash2_mf_prune_enabled(),
            "mean_gamma_eff": engine.dflash2_mf_prune_stats().mean_gamma_eff(),
            "mean_saved_verify_tokens": engine.dflash2_mf_prune_stats().mean_saved_verify_tokens(),
            "foresight_enabled": engine.dflash2_async_foresight_enabled(),
            "foresight_launches": engine.dflash2_foresight_stats().launches,
            "foresight_hits": engine.dflash2_foresight_stats().hits,
            "foresight_misses": engine.dflash2_foresight_stats().misses,
            "foresight_hit_rate": engine.dflash2_foresight_stats().hit_rate(),
            "foresight_avg_verify_trunc": engine.dflash2_foresight_stats().avg_verify_trunc(),
            "hybridspec_enabled": engine.dflash2_hybridspec_enabled(),
            "hybridspec_steps": engine.dflash2_hybridspec_stats().steps,
            "hybridspec_avg_width": engine.dflash2_hybridspec_stats().avg_width(),
            "dflash2_telemetry": engine.dflash2_telemetry_json(),
            "stochastic_lossless": true, "hard_rejections_enforced": true, "per_prompt": per_prompt,
        }));
    }
    if let Some(ref tpath) = args.exp01_trace_out {
        let written = engine.flush_exp01_trace()?;
        eprintln!("[bench-spec] wrote {written} EXP-01 trace records to {}", tpath.display());
    }
    if let Some(out) = args.out_json {
        let prec = zinfer::cuda::runtime::DensePrecisionConfig::resolve_for_current_device(false);
        let moe_group_min_t: usize = std::env::var("ZINFER_NVFP4_MOE_GROUP_MIN_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(zinfer::model::engine::DEFAULT_NVFP4_MOE_GROUP_MIN_T);
        std::fs::write(
            &out,
            serde_json::to_string_pretty(&serde_json::json!({
                "ignore_eos": false,
                "hard_rejections_enforced": true,
                "spec_draft_window": spec_draft_window,
                "dense_precision": {
                    "dense_fp8": prec.dense_fp8,
                    "dense_nvfp4": prec.dense_nvfp4,
                    "fp8_hc": prec.fp8_hc,
                    "fp8_lm_head": prec.fp8_lm_head,
                    "nvfp4_lm_head": prec.nvfp4_lm_head,
                    "shared_expert_nvfp4": prec.shared_expert_nvfp4,
                },
                "nvfp4_moe_group_min_t": moe_group_min_t,
                "dflash2_telemetry": engine.dflash2_telemetry_json(),
                "arms": json_arms,
            }))?,
        )?;
        eprintln!("[bench-spec] wrote {}", out.display());
    }
    Ok(())
}

fn read_f32_bin(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    anyhow::ensure!(bytes.len() % 4 == 0, "f32 bin length not multiple of 4");
    Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn write_bf16_as_f32_bin(path: &Path, bf16: &[u16]) -> Result<()> {
    let mut out = Vec::with_capacity(bf16.len() * 4);
    for &b in bf16 {
        out.extend_from_slice(&half::bf16::from_bits(b).to_f32().to_le_bytes());
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

fn bench_mm(args: BenchMmArgs) -> Result<()> {
    let dev = select_device(args.gpu, None)?;
    eprintln!("[bench-mm] GPU {} ({})", dev.index, dev.pci_bus_id);
    let t_load = std::time::Instant::now();
    let mut eng = zinfer::model::mm::NativeMmEngine::load(
        args.gpu,
        args.vision_sidecar.as_deref(),
        args.audio_sidecar.as_deref(),
    )?;
    eprintln!(
        "[bench-mm] loaded native encoders in {:.2}s | vram={:.1} MiB (vision={}, audio={})",
        t_load.elapsed().as_secs_f64(),
        eng.vram_mib(),
        eng.vision.is_some(),
        eng.audio.is_some()
    );

    if let (Some(vis), Some(pf)) = (eng.vision.as_mut(), args.patches_f32.as_deref()) {
        anyhow::ensure!(args.grid_thw.len() == 3, "--grid-thw must have 3 ints T,H,W");
        let grid = [args.grid_thw[0], args.grid_thw[1], args.grid_thw[2]];
        let patches = read_f32_bin(pf)?;
        // Warmup + timed iters
        let emb = vis.encode_patches_bf16(&patches, grid)?;
        let mut times_ms = Vec::new();
        for _ in 0..args.iters.max(1) {
            let t0 = std::time::Instant::now();
            let _ = vis.encode_patches_bf16(&patches, grid)?;
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let avg = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
        eprintln!("[bench-mm] vision raw patches grid={grid:?} -> {} tokens | avg={avg:.2} ms (iters={times_ms:.2?})", emb.len() / 2048);
        if let Some(outp) = args.vision_out_f32.as_deref() {
            write_bf16_as_f32_bin(outp, &emb)?;
        }
    }

    if let (Some(aud), Some(mf)) = (eng.audio.as_mut(), args.mel_f32.as_deref()) {
        anyhow::ensure!(args.mel_len > 0, "--mel-len required with --mel-f32");
        let mel = read_f32_bin(mf)?;
        let (t65, emb) = aud.encode_mel_bf16(&mel, args.mel_len)?;
        let mut times_ms = Vec::new();
        for _ in 0..args.iters.max(1) {
            let t0 = std::time::Instant::now();
            let _ = aud.encode_mel_bf16(&mel, args.mel_len)?;
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let avg = times_ms.iter().sum::<f64>() / times_ms.len() as f64;
        eprintln!("[bench-mm] audio raw mel_len={} -> {} tokens (6.5Hz) | avg={avg:.2} ms (iters={times_ms:.2?})", args.mel_len, t65);
        if let Some(outp) = args.audio_out_f32.as_deref() {
            write_bf16_as_f32_bin(outp, &emb)?;
        }
    }

    if let (Some(vis), Some(ip)) = (eng.vision.as_mut(), args.image_path.as_deref()) {
        let t0 = std::time::Instant::now();
        let (grid, emb) = vis.encode_image_path(ip, eng.image_min_pixels, eng.image_max_pixels)?;
        eprintln!("[bench-mm] e2e image {} -> grid={grid:?} ({} toks) in {:.2} ms", ip.display(), emb.len() / 2048, t0.elapsed().as_secs_f64() * 1000.0);
    }
    if let (Some(vis), Some(vp)) = (eng.vision.as_mut(), args.video_path.as_deref()) {
        let t0 = std::time::Instant::now();
        let (grid, emb) = vis.encode_video_path(vp, eng.video_fps, eng.max_video_frames, eng.video_max_side)?;
        eprintln!("[bench-mm] e2e video {} -> grid={grid:?} ({} toks) in {:.2} ms", vp.display(), emb.len() / 2048, t0.elapsed().as_secs_f64() * 1000.0);
    }
    if let (Some(aud), Some(ap)) = (eng.audio.as_mut(), args.audio_path.as_deref()) {
        let t0 = std::time::Instant::now();
        let (n, _) = aud.encode_audio_path(ap, 120.0)?;
        eprintln!("[bench-mm] e2e audio {} -> {} toks (6.5Hz) in {:.2} ms", ap.display(), n, t0.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Command::Serve(a) => serve(a),
        Command::DumpLogits(a) => dump_logits(a),
        Command::Inspect { bundle } => inspect(&bundle),
        Command::BenchSpec(a) => bench_spec(a),
        Command::BenchMm(a) => bench_mm(a),
    }
}
