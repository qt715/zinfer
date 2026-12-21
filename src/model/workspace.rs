//! RapidMLX v3 gated-workspace sidecar: pre-fold conditioning slots, share FP32 projections.
use super::arch::{ArchConfig, HaltMode, LoopConfig, LoopMode};
use super::weights::{DeviceLinear, DeviceVec};
use crate::cuda::{ffi, runtime::{Cublas, DeviceBuffer, Stream, kcheck}};
use anyhow::{Context, Result, ensure};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;
use std::{fs, path::{Path, PathBuf}, ptr};

pub const TAU_P1: f32 = 2.536153;
pub const TAU_P2: f32 = 2.607781;

#[derive(Debug, Deserialize)]
struct Metadata {
    version: usize,
    #[serde(rename = "T_max")]
    t_max: usize,
    loop_config: WorkspaceConfig,
}
#[derive(Debug, Deserialize)]
struct WorkspaceConfig {
    mode: LoopMode,
    core_start: usize,
    core_end: usize,
    num_passes: usize,
    max_passes: usize,
    max_trained_passes: usize,
    hc_count: usize,
    hidden_size: usize,
    entry_rank: usize,
    mixer_rank: usize,
    per_pass_conditioning: bool,
    delta_rms_match: bool,
    mixer_layers: Vec<usize>,
    mixer_source: String,
    s_hat_mode: String,
    lora_rank: usize,
    coda_lora_rank: usize,
    loop_cd_omega: f32,
    #[serde(default = "first")]
    loop_cd_ref: String,
    #[serde(default = "enabled")]
    loop_cd_rms_match: bool,
    #[serde(default = "per_stream")]
    loop_cd_rms_mode: String,
    lora_moe_router: bool,
}

fn first() -> String { "first".into() }
fn enabled() -> bool { true }
fn per_stream() -> String { "per_stream".into() }

#[derive(Debug)]
pub struct WorkspaceSidecar {
    path: PathBuf,
    cfg: WorkspaceConfig,
}
impl WorkspaceSidecar {
    pub fn open(path: &Path, arch: &ArchConfig) -> Result<Self> {
        let (tensor_path, json) = if path.is_dir() {
            (path.join("loop_sidecar.safetensors"), path.join("loop_sidecar.json"))
        } else {
            ensure!(path.extension().is_some_and(|e| e == "safetensors"), "expected a .safetensors file or directory");
            (path.to_owned(), path.with_file_name("loop_sidecar.json"))
        };
        let m: Metadata = serde_json::from_slice(&fs::read(&json).with_context(|| json.display().to_string())?)?;
        let c = m.loop_config;
        ensure!(m.version == 3 && c.mode == LoopMode::GatedWorkspace, "expected v3 gated_workspace sidecar");
        ensure!(m.t_max == c.max_passes && c.num_passes <= c.max_passes && c.max_passes == 3 && c.max_trained_passes == 3, "expected three trained workspace passes");
        ensure!(c.hc_count == 4 && c.hc_count == arch.hc_count && c.hidden_size == arch.hidden_size, "workspace geometry differs from model");
        ensure!(c.entry_rank > 0 && c.mixer_rank > 0 && c.entry_rank <= arch.hc_dim() && c.mixer_rank <= arch.hc_dim(), "invalid workspace ranks");
        ensure!(c.per_pass_conditioning && c.delta_rms_match && c.mixer_source == "core_exit" && c.s_hat_mode == "rms_match", "unsupported workspace math configuration");
        ensure!(c.lora_rank == 0 && c.coda_lora_rank == 0 && !c.lora_moe_router, "workspace adapters unsupported");
        ensure!(c.loop_cd_omega.is_finite(), "loop_cd_omega must be finite");
        ensure!(c.loop_cd_ref == "first" && c.loop_cd_rms_match && c.loop_cd_rms_mode == "per_stream", "unsupported latent contrast configuration");
        ensure!(c.mixer_layers.windows(2).all(|p| p[0] < p[1]) && c.mixer_layers.iter().all(|&i| (c.core_start..c.core_end).contains(&i)), "invalid workspace mixer indices");
        let sidecar = Self { path: tensor_path, cfg: c };
        sidecar.loop_config().validate(arch)?;
        ensure!(sidecar.path.is_file(), "missing {}", sidecar.path.display());
        Ok(sidecar)
    }
    pub fn loop_cd_omega(&self) -> f32 { self.cfg.loop_cd_omega }
    pub fn loop_config(&self) -> LoopConfig {
        let mut lp = LoopConfig::hua35b();
        lp.mode = LoopMode::GatedWorkspace;
        lp.core_start = self.cfg.core_start;
        lp.core_end = self.cfg.core_end;
        lp.loop_steps = self.cfg.num_passes;
        lp.max_loops = self.cfg.max_passes;
        lp.cram_checkpoints.clear();
        lp.probformer = false;
        lp.halt_mode = HaltMode::Syndrome;
        lp
    }
}

struct FoldedGates { g: DeviceVec, k: DeviceVec }
struct Projection {
    norm: DeviceVec,
    norm_anchor: Option<DeviceVec>,
    a: DeviceLinear,
    b: DeviceLinear,
    // Only legal (p_idx, rem_idx) pairs are (0,0), (0,1), (1,0).
    slots: [FoldedGates; 3],
}
pub struct WorkspaceWeights {
    entry: Projection,
    mixers: Vec<(usize, Projection)>,
    entropy_probe: Option<(DeviceVec, f32)>,
    pub bytes: usize,
}
fn values(st: &SafeTensors<'_>, name: &str, shape: &[usize], dtype: Dtype) -> Result<Vec<f32>> {
    let t = st.tensor(name).with_context(|| name.to_owned())?;
    ensure!(t.shape() == shape && t.dtype() == dtype, "{name}: expected {dtype:?} {shape:?}, got {:?} {:?}", t.dtype(), t.shape());
    Ok(match dtype {
        Dtype::F32 => t.data().chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect(),
        Dtype::BF16 => t.data().chunks_exact(2).map(|x| bf16::from_bits(u16::from_le_bytes(x.try_into().unwrap())).to_f32()).collect(),
        _ => unreachable!(),
    })
}
impl WorkspaceWeights {
    pub fn load(sidecar: &WorkspaceSidecar) -> Result<Self> {
        let raw = fs::read(&sidecar.path)?;
        let st = SafeTensors::deserialize(&raw)?;
        let c = &sidecar.cfg;
        let base_tensors = 10 + 9 * c.mixer_layers.len();
        let has_probe = st.tensor("entropy_probe.weight").is_ok();
        ensure!(
            st.len() == base_tensors + if has_probe { 2 } else { 0 },
            "unexpected v3 tensor count"
        );
        let (hc, d) = (c.hc_count, c.hidden_size);
        let dim = hc * d;
        let mut bytes = 0;
        let mut projection = |pfx: &str, entry: bool, r: usize| -> Result<Projection> {
            let tensor = |name: &str, shape: &[usize], dtype: Dtype| values(&st, &format!("{pfx}.{name}"), shape, dtype);
            let norm = DeviceVec::from_slice(&tensor(if entry { "norm_s.weight" } else { "norm.weight" }, &[hc,d], Dtype::F32)?)?;
            let norm_anchor = if entry { Some(DeviceVec::from_slice(&tensor("norm_a.weight", &[hc,d], Dtype::F32)?)?) } else { None };
            let cols = dim * if entry { 2 } else { 1 };
            let a = DeviceLinear::from_f32(&tensor(if entry { "entry_a" } else { "mix_a" }, &[r,cols], Dtype::BF16)?, r, cols)?;
            let b = DeviceLinear::from_f32(&tensor(if entry { "entry_b" } else { "mix_b" }, &[dim,r], Dtype::BF16)?, dim, r)?;
            let fold = |base: &str, pass: &str, rem: &str| -> Result<[DeviceVec; 3]> {
                let b = tensor(base, &[hc,d], Dtype::F32)?;
                let p = tensor(pass, &[2,hc,d], Dtype::F32)?;
                let r = tensor(rem, &[2,hc,d], Dtype::F32)?;
                let slot = |pi: usize, ri: usize| DeviceVec::from_slice(&(0..dim).map(|i| (b[i] + p[pi*dim+i] + r[ri*dim+i]).tanh()).collect::<Vec<_>>());
                Ok([slot(0,0)?, slot(0,1)?, slot(1,0)?])
            };
            let [g0,g1,g2] = if entry { fold("g_state_base", "g_state_pass", "g_state_rem")? } else { fold("gamma", "gamma_pass", "gamma_rem")? };
            let [k0,k1,k2] = if entry { fold("g_mix_base", "g_mix_pass", "g_mix_rem")? } else { fold("delta_kappa", "dkappa_pass", "dkappa_rem")? };
            bytes += a.bytes() + b.bytes() + (7 + usize::from(entry))*dim*4;
            Ok(Projection { norm, norm_anchor, a, b, slots: [FoldedGates{g:g0,k:k0},FoldedGates{g:g1,k:k1},FoldedGates{g:g2,k:k2}] })
        };
        let entry = projection("workspace_entry", true, c.entry_rank)?;
        let mixers = c.mixer_layers.iter().map(|&i| Ok((i, projection(&format!("cross_pass_mixers.{i}"), false, c.mixer_rank)?))).collect::<Result<_>>()?;
        let entropy_probe = if has_probe {
            let w = DeviceVec::from_slice(&values(&st, "entropy_probe.weight", &[d], Dtype::F32)?)?;
            let b = values(&st, "entropy_probe.bias", &[1], Dtype::F32)?[0];
            bytes += d * 4;
            Some((w, b))
        } else {
            None
        };
        Ok(Self { entry, mixers, entropy_probe, bytes })
    }
    pub fn has_entropy_probe(&self) -> bool { self.entropy_probe.is_some() }
    pub fn entropy_probe(&self, arch: &ArchConfig, stream: &Stream, x: *const f32, t: usize, out: *mut f32) -> Result<()> {
        let (w, b) = self.entropy_probe.as_ref().context("halt_mode=entropy_probe requires entropy_probe.weight/bias in loop_sidecar.safetensors")?;
        unsafe {
            kcheck(ffi::zf_workspace_entropy_probe(x, w.ptr(), *b, t as i32, arch.hc_count as i32, arch.hidden_size as i32, out, stream.raw()), "workspace_entropy_probe")?;
        }
        Ok(())
    }
    pub fn scratch(&self, tokens: usize, arch: &ArchConfig) -> Result<WorkspaceScratch> {
        let dim = arch.hc_dim();
        let r = self.mixers.iter().map(|(_,m)| m.a.n).chain([self.entry.a.n]).max().unwrap();
        Ok(WorkspaceScratch { norm: DeviceBuffer::alloc(tokens * 2 * dim * 4)?, low: DeviceBuffer::alloc(tokens * r * 4)?, delta: DeviceBuffer::alloc(tokens * dim * 4)? })
    }
    pub fn entry(&self, arch: &ArchConfig, stream: &Stream, blas: &Cublas, scratch: &WorkspaceScratch, out: *mut f32, anchor: *const f32, prev: *const f32, t: usize, p: usize, total: usize) -> Result<()> {
        self.entry.run(arch, stream, blas, scratch, out, anchor, prev, t, p, total)
    }
    pub fn mix(&self, arch: &ArchConfig, stream: &Stream, blas: &Cublas, scratch: &WorkspaceScratch, layer: usize, x: *mut f32, prev: *const f32, t: usize, p: usize, total: usize) -> Result<()> {
        if let Some((_, m)) = self.mixers.iter().find(|(i,_)| *i == layer) {
            m.run(arch, stream, blas, scratch, x, x, prev, t, p, total)?;
        }
        Ok(())
    }
}
pub struct WorkspaceScratch { norm: DeviceBuffer, low: DeviceBuffer, delta: DeviceBuffer }
impl Projection {
    fn run(&self, arch: &ArchConfig, stream: &Stream, blas: &Cublas, scratch: &WorkspaceScratch, out: *mut f32, x: *const f32, prev: *const f32, t: usize, p: usize, total: usize) -> Result<()> {
        let dim = arch.hc_dim();
        let (hc, d) = (arch.hc_count as i32, arch.hidden_size as i32);
        let cols = self.a.k;
        let norm = scratch.norm.as_ptr::<f32>();
        let st = stream.raw();
        let eps = arch.rms_eps;
        let gate = &self.slots[match (p, total) { (1,2) => 0, (1,3) => 1, (2,3) => 2, _ => unreachable!() }];
        unsafe {
            kcheck(ffi::zf_workspace_norm(prev, self.norm.ptr(), t as i32, hc, d, cols as i32, 0, eps, norm, st), "workspace_norm")?;
            if let Some(w) = &self.norm_anchor { kcheck(ffi::zf_workspace_norm(x, w.ptr(), t as i32, hc, d, cols as i32, dim as i32, eps, norm, st), "workspace_norm")?; }
        }
        blas.gemm_f32_nt(t, self.a.n, cols, norm, cols, self.a.zf().data.cast(), cols, scratch.low.as_ptr(), self.a.n, 0.0)?;
        blas.gemm_f32_nt(t, dim, self.a.n, scratch.low.as_ptr(), self.a.n, self.b.zf().data.cast(), self.a.n, scratch.delta.as_ptr(), dim, 0.0)?;
        unsafe { kcheck(ffi::zf_workspace_finish(out, x, if self.norm_anchor.is_some() { norm } else { ptr::null() }, scratch.delta.as_ptr(), gate.g.ptr(), gate.k.ptr(), t as i32, hc, d, eps, i32::from(self.norm_anchor.is_some()), st), "workspace_finish") }
    }
}
