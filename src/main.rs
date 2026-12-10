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
}

#[derive(Args, Clone)]
struct EngineArgs {
    #[arg(long, env = "ZINFER_BUNDLE")]
    bundle: PathBuf,
    /// RapidMLX v3 gated workspace sidecar directory or tensors file.
    #[arg(long)]
    loop_sidecar: Option<PathBuf>,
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
    #[arg(long, default_value_t = 1)]
    gpu_ckpts: usize,
    #[arg(long, default_value_t = 16)]
    cpu_ckpts: usize,
    #[arg(long)]
    no_cuda_graphs: bool,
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
    #[arg(long, default_value_t = 256)]
    prefill_chunk: usize,
    /// Skip the per-slot recurrent snapshots (saves VRAM; disables MTP / LoopMax speculation).
    #[arg(long)]
    no_spec: bool,
    /// Deterministic sampling seed (per-request streams derive from it).
    #[arg(long)]
    seed: Option<u64>,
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
    KvDtype::parse(s).ok_or_else(|| format!("unknown kv dtype {s:?} (f16, q8, q4, sealkv3, sealkv2)"))
}
fn parse_halt(s: &str) -> Result<HaltMode, String> {
    HaltMode::parse(s).ok_or_else(|| format!("unknown halt mode {s:?} (off, soft, early_exit, syndrome/auto)"))
}
fn parse_spec(s: &str) -> Result<SpecMode, String> {
    SpecMode::parse(s).ok_or_else(|| format!("unknown spec mode {s:?} (off, mtp, loopmax)"))
}

impl EngineArgs {
    fn engine_config(&self, spec: bool) -> EngineConfig {
        EngineConfig {
            max_seqs: self.max_seqs,
            max_seq_len: self.max_ctx,
            max_tokens: self.max_tokens,
            max_logit_rows: (self.max_seqs * (zinfer::scheduler::batcher::SPEC_DRAFT + 1)).min(self.max_tokens),
            kv_dtype: self.kv_dtype,
            kv_pool_tokens: self.kv_pool_tokens,
            gpu_ckpts: self.gpu_ckpts.max(1),
            cpu_ckpts: self.cpu_ckpts,
            spec_snapshots: spec,
            cuda_graphs: !self.no_cuda_graphs,
            disable_loop: self.no_loop,
            tau_p1: self.tau_p1,
            tau_p2: self.tau_p2,
        }
    }

    fn load(&self, spec: bool) -> Result<Engine> {
        let dev = select_device(self.gpu, self.require_pci.as_deref())?;
        eprintln!(
            "[zinfer] GPU {} ({}, {} SMs, {:.1} GiB free)",
            dev.index,
            dev.pci_bus_id,
            dev.sm_count,
            dev.free_mem as f64 / (1u64 << 30) as f64
        );
        let bundle = Bundle::open_with_sidecar(&self.bundle, self.loop_sidecar.as_deref()).with_context(|| format!("opening bundle {}", self.bundle.display()))?;
        Engine::load(&bundle, self.engine_config(spec))
    }
}

fn wsp_from_bundle(bundle: &Bundle) -> Result<Option<SharedWsp>> {
    if bundle.workspace.is_some() { return Ok(None); }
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
    let max_loops = bundle.loop_cfg.as_ref().filter(|_| !args.engine.no_loop).map_or(1, |l| l.max_loops);
    let default_loops =
        args.default_loops.unwrap_or_else(|| bundle.loop_cfg.as_ref().filter(|_| !args.engine.no_loop).map_or(1, |l| l.loop_steps));
    let default_halt = args.halt_mode.unwrap_or(if !args.engine.no_loop && bundle.workspace.is_some() { HaltMode::Syndrome } else { HaltMode::Off });
    drop(bundle);

    let store = args.db.as_deref().map(Store::open).transpose()?.map(Arc::new);
    let engine_args = args.engine.clone();
    let spec = !args.no_spec;
    let stop_ids = server::stop_token_ids(&tokenizer, arch.eos_token_id);
    let batcher = BatcherHandle::spawn(
        move || engine_args.load(spec),
        BatcherConfig { prefill_chunk: args.prefill_chunk, seed: args.seed },
        tokenizer.clone(),
        specials,
        stop_ids,
        wsp.clone(),
    )?;
    eprintln!("[zinfer] engine ready: {}", batcher.info);
    let cfg = ServerConfig {
        model_name: args.model_name.clone(),
        max_ctx: args.engine.max_ctx,
        default_loops: default_loops.clamp(1, max_loops),
        max_loops,
        default_halt,
        tau_p1: args.engine.tau_p1,
        tau_p2: args.engine.tau_p2,
        default_spec: args.spec_mode,
    };
    let state = server::app_state(cfg, batcher, tokenizer, registry, store, wsp, arch.eos_token_id);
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

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Command::Serve(a) => serve(a),
        Command::DumpLogits(a) => dump_logits(a),
        Command::Inspect { bundle } => inspect(&bundle),
    }
}
