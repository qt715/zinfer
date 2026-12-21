use super::arch::*;
use crate::cuda::ffi;
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::{
    collections::HashMap,
    fs::File,
    path::{Path, PathBuf},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDtype {
    F32,
    F16,
    BF16,
    F8E4M3,
    U8,
    I8,
    U32,
    I32,
    I64,
}
impl TryFrom<Dtype> for TensorDtype {
    type Error = anyhow::Error;
    fn try_from(d: Dtype) -> Result<Self> {
        Ok(match d {
            Dtype::F32 => Self::F32,
            Dtype::F16 => Self::F16,
            Dtype::BF16 => Self::BF16,
            Dtype::F8_E4M3 => Self::F8E4M3,
            Dtype::U8 => Self::U8,
            Dtype::I8 => Self::I8,
            Dtype::U32 => Self::U32,
            Dtype::I32 => Self::I32,
            Dtype::I64 => Self::I64,
            _ => bail!("unsupported dtype {d:?}"),
        })
    }
}
#[derive(Debug)]
pub struct TensorView<'a> {
    pub name: &'a str,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}
impl TensorView<'_> {
    fn floats(&self) -> Result<Vec<f32>> {
        Ok(match self.dtype {
            TensorDtype::F32 => self.bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            TensorDtype::BF16 => {
                self.bytes.chunks_exact(2).map(|b| bf16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32()).collect()
            }
            TensorDtype::F16 => {
                self.bytes.chunks_exact(2).map(|b| f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32()).collect()
            }
            d => bail!("{}: expected floating-point tensor, got {d:?}", self.name),
        })
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantKind {
    F32,
    BF16,
    W4G128,
    W3G128,
    W2G128,
    Nvfp4G16,
}
impl QuantKind {
    pub fn qtype(self) -> i32 {
        match self {
            Self::F32 => ffi::ZF_Q_F32,
            Self::BF16 => ffi::ZF_Q_BF16,
            Self::W4G128 => ffi::ZF_Q_W4G128,
            Self::W3G128 => ffi::ZF_Q_W3G128,
            Self::W2G128 => ffi::ZF_Q_W2G128,
            Self::Nvfp4G16 => ffi::ZF_Q_NVFP4_G16,
        }
    }
}
#[derive(Debug)]
pub struct LinearView<'a> {
    pub kind: QuantKind,
    pub experts: Option<usize>,
    pub n: usize,
    pub k: usize,
    pub data: &'a [u8],
    pub scales: Option<&'a [u8]>,
    pub scale2: Option<&'a [u8]>,
}
#[derive(Debug)]
struct Entry {
    shard: usize,
    dtype: Dtype,
    shape: Vec<usize>,
    start: usize,
    len: usize,
}
#[derive(Debug, Default)]
struct TensorFiles {
    maps: Vec<Mmap>,
    index: HashMap<String, Entry>,
    metadata: HashMap<String, String>,
}
impl TensorFiles {
    fn add(&mut self, path: &Path) -> Result<()> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // Bundles are immutable for the lifetime of their mappings.
        let map = unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?;
        let st = SafeTensors::deserialize(&map).with_context(|| format!("parsing {}", path.display()))?;
        if let Ok((_, meta)) = SafeTensors::read_metadata(&map)
            && let Some(kv) = meta.metadata()
        {
            self.metadata.extend(kv.iter().map(|(k, v)| (k.clone(), v.clone())));
        }
        for (name, view) in st.tensors() {
            ensure!(!self.index.contains_key(&name), "duplicate tensor {name}");
            self.index.insert(
                name,
                Entry {
                    shard: self.maps.len(),
                    dtype: view.dtype(),
                    shape: view.shape().to_vec(),
                    start: view.data().as_ptr() as usize - map.as_ptr() as usize,
                    len: view.data().len(),
                },
            );
        }
        self.maps.push(map);
        Ok(())
    }
    fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let (name, e) = self.index.get_key_value(name).with_context(|| format!("missing tensor {name}"))?;
        Ok(TensorView {
            name,
            dtype: TensorDtype::try_from(e.dtype).with_context(|| name.clone())?,
            shape: e.shape.clone(),
            bytes: &self.maps[e.shard][e.start..e.start + e.len],
        })
    }
}

#[derive(Debug)]
pub struct Bundle {
    pub dir: PathBuf,
    pub meta: ZinferMeta,
    pub generation_defaults: GenerationDefaults,
    pub loop_cfg: Option<LoopConfig>,
    pub workspace: Option<super::workspace::WorkspaceSidecar>,
    pub loopres: Option<super::loopres::LoopResSidecar>,
    main: TensorFiles,
    loops: TensorFiles,
    refusal: TensorFiles,
    _aux: TensorFiles,
}

fn read_optional_json(paths: &[PathBuf]) -> Option<serde_json::Value> {
    paths.iter().find_map(|p| {
        let raw = std::fs::read(p).ok()?;
        serde_json::from_slice(&raw).ok()
    })
}

impl Bundle {
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_with_sidecar(dir, None)
    }
    pub fn open_with_sidecar(dir: &Path, sidecar: Option<&Path>) -> Result<Self> {
        let mut meta_path = dir.join(META_FILE);
        let file = match File::open(&meta_path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                meta_path = dir.join("zenfer_meta.json");
                File::open(&meta_path)
            }
            result => result,
        }.with_context(|| format!("opening {}", meta_path.display()))?;
        let meta: ZinferMeta = serde_json::from_reader(file)
            .with_context(|| format!("reading {}", meta_path.display()))?;
        meta.validate()?;
        let mut main = TensorFiles::default();
        for file in &meta.weights {
            main.add(&dir.join(file))?;
        }
        if let Some(file) = &meta.sidecars.mtp {
            main.add(&dir.join(file))?;
        }
        let mut loops = TensorFiles::default();
        if let Some(file) = &meta.sidecars.loop_modules {
            loops.add(&dir.join(file))?;
        }
        let loop_cfg = if let Some(file) = &meta.sidecars.loop_config {
            Some(
                LoopConfig::from_json(&serde_json::from_reader(File::open(dir.join(file)).with_context(|| file.clone())?)?)
                    .with_context(|| file.clone())?,
            )
        } else {
            None
        };
        let mut refusal = TensorFiles::default();
        if let Some(file) = &meta.sidecars.overrefusal {
            refusal.add(&dir.join(file))?;
        }
        let mut aux = TensorFiles::default();
        if let Some(file) = &meta.sidecars.vision {
            aux.add(&dir.join(file))?;
        }
        let auto_loopres = dir.join("loopres_sidecar.safetensors");
        let auto_loopres_adapter = dir.join("loopres_adapter/adapter.safetensors");
        let auto_workspace = dir.join("loop_sidecar.safetensors");
        let chosen_sidecar = sidecar
            .or_else(|| (auto_loopres.is_file() && dir.join("loopres_sidecar.json").is_file()).then_some(auto_loopres.as_path()))
            .or_else(|| (auto_loopres_adapter.is_file() && dir.join("loopres_adapter/adapter_config.json").is_file()).then_some(auto_loopres_adapter.as_path()))
            .or_else(|| (auto_workspace.is_file() && dir.join("loop_sidecar.json").is_file()).then_some(auto_workspace.as_path()));
        let (workspace, loopres) = if let Some(p) = chosen_sidecar {
            if let Some((tp, jp)) = super::loopres::detect_loopres_paths(p)? {
                (None, Some(super::loopres::LoopResSidecar::open(tp, jp, &meta.arch)?))
            } else {
                (Some(super::workspace::WorkspaceSidecar::open(p, &meta.arch)?), None)
            }
        } else {
            (None, None)
        };
        let loop_cfg = loopres
            .as_ref()
            .map(|lr| lr.loop_config())
            .or_else(|| workspace.as_ref().map(|w| w.loop_config()))
            .or(loop_cfg);

        // Layered defaults: Qwen4 upstream (config.json + generation_config.json + safetensors __metadata__)
        // -> zinfer_meta.json generation_defaults -> optional bundle-local hua_config.json overlay.
        let hf_cfg = read_optional_json(&[dir.join("config.json"), dir.join("tokenizer/config.json")]);
        let hf_gen_cfg = read_optional_json(&[dir.join("generation_config.json"), dir.join("tokenizer/generation_config.json")]);
        let mut generation_defaults = GenerationDefaults::qwen4_base().overlay(&GenerationDefaults::from_hf_sources(
            hf_cfg.as_ref(),
            hf_gen_cfg.as_ref(),
            Some(&main.metadata),
        ));
        if let Some(meta_defaults) = &meta.generation_defaults {
            generation_defaults = generation_defaults.overlay(meta_defaults);
        }
        if let Some(hua_raw) = read_optional_json(&[dir.join("hua_config.json")])
            && let Ok(hua_defaults) = serde_json::from_value::<GenerationDefaults>(hua_raw)
        {
            generation_defaults = generation_defaults.overlay(&hua_defaults);
        }

        let b = Self { dir: dir.into(), meta, generation_defaults, loop_cfg, workspace, loopres, main, loops, refusal, _aux: aux };
        b.validate()?;
        Ok(b)
    }
    pub fn arch(&self) -> &ArchConfig {
        &self.meta.arch
    }
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        self.main.tensor(name)
    }
    pub fn has(&self, name: &str) -> bool {
        self.main.index.contains_key(name)
    }
    pub fn linear(&self, name: &str) -> Result<LinearView<'_>> {
        let dense = format!("{name}.weight");
        let packed = format!("{name}.qweight");
        let scale = format!("{name}.scales");
        let scale2_name = format!("{name}.scale2");
        let (w, kind, s, s2) = if self.has(&dense) {
            ensure!(!self.has(&packed) && !self.has(&scale), "{name}: both dense and quantized encodings");
            let w = self.tensor(&dense)?;
            let kind = match w.dtype {
                TensorDtype::F32 => QuantKind::F32,
                TensorDtype::BF16 => QuantKind::BF16,
                d => bail!("{dense}: invalid linear dtype {d:?}"),
            };
            (w, kind, None, None)
        } else {
            let w = self.tensor(&packed)?;
            let sc = self.tensor(&scale)?;
            let kind = match (w.dtype, sc.dtype) {
                (TensorDtype::U8, TensorDtype::F8E4M3) => QuantKind::Nvfp4G16,
                (TensorDtype::U8, TensorDtype::F16) => QuantKind::W4G128,
                (TensorDtype::U32, TensorDtype::F16) => QuantKind::W3G128,
                (TensorDtype::I8, TensorDtype::F16) => QuantKind::W2G128,
                (wd, sd) => bail!("{packed}: invalid quantized dtype pair ({wd:?}, scales={sd:?})"),
            };
            let s2 = if self.has(&scale2_name) { Some(self.tensor(&scale2_name)?) } else { None };
            (w, kind, Some(sc), s2)
        };
        let (experts, n, width) = match w.shape.as_slice() {
            [n, k] => (None, *n, *k),
            [e, n, k] => (Some(*e), *n, *k),
            _ => bail!("{}: expected rank 2 or 3, got {:?}", w.name, w.shape),
        };
        ensure!(n > 0 && width > 0 && experts != Some(0), "{}: zero linear dimension", w.name);
        let k = match kind {
            QuantKind::F32 | QuantKind::BF16 => width,
            QuantKind::W4G128 | QuantKind::Nvfp4G16 => width * 2,
            QuantKind::W2G128 => width * 4,
            QuantKind::W3G128 => {
                ensure!(width.is_multiple_of(3), "{packed}: W3 width not divisible by 3");
                width / 3 * 32
            }
        };
        if let Some(s) = &s {
            if kind == QuantKind::Nvfp4G16 {
                ensure!(k.is_multiple_of(16), "{packed}: NVFP4 k must be divisible by 16");
                let mut expected = w.shape.clone();
                *expected.last_mut().unwrap() = k / 16;
                check(s, TensorDtype::F8E4M3, &expected)?;
            } else {
                ensure!(k.is_multiple_of(128), "{packed}: quantized k must be divisible by 128");
                let mut expected = w.shape.clone();
                *expected.last_mut().unwrap() = k / 128;
                check(s, TensorDtype::F16, &expected)?;
            }
        }
        if let Some(s2) = &s2 {
            ensure!(kind == QuantKind::Nvfp4G16, "{scale2_name}: scale2 is only valid for NVFP4 tensors");
            ensure!(s2.dtype == TensorDtype::F32, "{scale2_name}: expected F32, got {:?}", s2.dtype);
            match experts {
                None => ensure!(s2.shape == [1] || s2.shape.is_empty(), "{scale2_name}: expected [1] or [], got {:?}", s2.shape),
                Some(e) => ensure!(
                    s2.shape == [e] || s2.shape == [e, 2],
                    "{scale2_name}: expected [{e}] or [{e}, 2], got {:?}",
                    s2.shape
                ),
            }
        }
        Ok(LinearView {
            kind,
            experts,
            n,
            k,
            data: w.bytes,
            scales: s.map(|s| s.bytes),
            scale2: s2.map(|s2| s2.bytes),
        })
    }
    pub fn f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        self.tensor(name)?.floats()
    }
    pub fn loop_tensor(&self, name: &str) -> Result<TensorView<'_>> {
        self.loops.tensor(name)
    }
    pub fn loop_f32(&self, name: &str) -> Result<Vec<f32>> {
        self.loop_tensor(name)?.floats()
    }
    pub fn has_loop_modules(&self) -> bool {
        self.loopres.is_some() || self.workspace.is_some() || self.meta.sidecars.loop_modules.is_some()
    }
    pub fn overrefusal(&self) -> Result<Option<(Vec<f32>, Vec<f32>)>> {
        if self.meta.sidecars.overrefusal.is_none() {
            return Ok(None);
        }
        Ok(Some((self.refusal.tensor("directions")?.floats()?, self.refusal.tensor("strength")?.floats()?)))
    }
    pub fn ple_dir(&self) -> Option<PathBuf> {
        self.meta.sidecars.ple_engram.as_ref().map(|p| self.dir.join(p))
    }
    pub fn tokenizer_path(&self) -> Option<PathBuf> {
        self.meta.sidecars.tokenizer.as_ref().map(|p| self.dir.join(p))
    }
    pub fn validate(&self) -> Result<()> {
        self.meta.validate()?;
        let a = self.arch();
        for (name, e, n, k) in expected_linears(a) {
            let w = self.linear(&name)?;
            ensure!((w.experts, w.n, w.k) == (e, n, k), "{name}: expected ({e:?}, {n}, {k}), got ({:?}, {}, {})", w.experts, w.n, w.k);
        }
        for (name, dtype, shape) in expected_dense(a) {
            check(&self.tensor(&name)?, dtype, &shape)?;
        }
        if let Some(lr) = &self.loopres {
            lr.loop_config().validate(a)?;
        } else if let Some(w) = &self.workspace {
            w.loop_config().validate(a)?;
        } else { match (&self.loop_cfg, self.has_loop_modules()) {
            (Some(lp), true) => {
                lp.validate(a)?;
                for (name, shape) in loop_shapes(a, lp, false) {
                    check(&self.loop_tensor(name)?, TensorDtype::F32, &shape)?;
                }
                if lp.mode == LoopMode::Block || self.loops.index.keys().any(|k| k.starts_with("loop_attn_res.")) {
                    let q = self.loop_tensor("loop_attn_res.loop_queries")?;
                    let ar_loops = q.shape.first().copied().unwrap_or(0);
                    ensure!(
                        ar_loops >= lp.max_loops,
                        "loop_attn_res.loop_queries holds {ar_loops} passes, need at least max_loops {}",
                        lp.max_loops
                    );
                    for (name, shape) in loop_attn_res_shapes(a, ar_loops) {
                        check(&self.loop_tensor(name)?, TensorDtype::F32, &shape)?;
                    }
                }
            }
            (None, false) => {}
            _ => bail!("loop_config and loop_modules sidecars must be supplied together"),
        }
        }
        match (&a.ple, self.ple_dir()) {
            (Some(g), Some(p)) => {
                super::ple::EngramTable::open(&p, g).context("ple_engram")?;
            }
            (None, None) => {}
            _ => bail!("ple_engram sidecar must match arch.ple"),
        }
        if self.meta.sidecars.overrefusal.is_some() {
            check(&self.refusal.tensor("directions")?, TensorDtype::F32, &[a.num_layers(), a.hidden_size])?;
            check(&self.refusal.tensor("strength")?, TensorDtype::F32, &[a.num_layers()])?;
        }
        if let Some(p) = self.tokenizer_path() {
            ensure!(p.is_file(), "missing tokenizer {}", p.display());
        }
        Ok(())
    }
}
fn check(t: &TensorView<'_>, dtype: TensorDtype, shape: &[usize]) -> Result<()> {
    ensure!(t.dtype == dtype && t.shape == shape, "{}: expected {:?} {:?}, got {:?} {:?}", t.name, dtype, shape, t.dtype, t.shape);
    Ok(())
}

type LinearSpec = (String, Option<usize>, usize, usize);
fn layer_linears(a: &ArchConfig, p: &str, kind: LayerKind, out: &mut Vec<LinearSpec>) {
    let (d, h, r, e, i, s) = (a.hidden_size, a.hc_dim(), a.hc_low_rank, a.num_experts, a.moe_intermediate, a.shared_intermediate);
    let mut add = |suffix: &str, ex, n, k| out.push((format!("{p}.{suffix}"), ex, n, k));
    for hc in ["attn_hc", "mlp_hc"] {
        add(&format!("{hc}.down_inject"), None, r + a.hc_count, h);
        add(&format!("{hc}.up"), None, h, r);
    }
    add("mlp.router", None, e, d);
    add("mlp.experts.gate_up", Some(e), 2 * i, d);
    add("mlp.experts.down", Some(e), d, i);
    add("mlp.shared.gate_up", None, 2 * s, d);
    add("mlp.shared.down", None, d, s);
    add("mlp.shared_gate", None, 1, d);
    match kind {
        LayerKind::Linear => {
            add("linear_attn.in_qkvz", None, a.gdn_conv_dim() + a.gdn_value_dim(), d);
            add("linear_attn.in_ba", None, 2 * a.linear_v_heads, d);
            add("linear_attn.out_proj", None, d, a.gdn_value_dim());
        }
        LayerKind::Full => {
            add("self_attn.q_proj", None, a.q_proj_dim(), d);
            add("self_attn.kv_proj", None, 2 * a.kv_dim(), d);
            add("self_attn.o_proj", None, d, a.attn_out_dim());
            add("self_attn.indexer.qk_proj", None, a.indexer_qk_dim(), d);
        }
    }
}
pub fn expected_linears(a: &ArchConfig) -> Vec<LinearSpec> {
    let (d, h, r) = (a.hidden_size, a.hc_dim(), a.hc_low_rank);
    let mut v = vec![
        ("embed_tokens".into(), None, a.vocab_size, d),
        ("lm_head".into(), None, a.vocab_size, d),
        ("hc_head.down".into(), None, r, h),
        ("hc_head.up".into(), None, h, r),
    ];
    for (l, &kind) in a.layer_types.iter().enumerate() {
        let p = format!("layers.{l}");
        layer_linears(a, &p, kind, &mut v);
        if let Some(g) = a.ple.as_ref().filter(|_| a.is_ple_layer(l)) {
            v.push((format!("{p}.ple.key_proj"), None, h, g.embed_dim()));
            v.push((format!("{p}.ple.value_proj"), None, d, g.embed_dim()));
        }
    }
    if a.mtp_layers > 0 {
        v.extend([
            ("mtp.fc_embedding".into(), None, d, d),
            ("mtp.fc_hidden".into(), None, d, d),
            ("mtp.hc_head.down".into(), None, r, h),
            ("mtp.hc_head.up".into(), None, h, r),
        ]);
        layer_linears(a, "mtp.layer", LayerKind::Full, &mut v);
    }
    v
}
type DenseSpec = (String, TensorDtype, Vec<usize>);
fn dense_layer(a: &ArchConfig, p: &str, kind: LayerKind, out: &mut Vec<DenseSpec>) {
    let mut add = |suffix: &str, shape| out.push((format!("{p}.{suffix}.weight"), TensorDtype::F32, shape));
    add("attn_hc.norm", vec![a.hc_dim()]);
    add("mlp_hc.norm", vec![a.hc_dim()]);
    match kind {
        LayerKind::Linear => {
            add("linear_attn.conv1d", vec![a.gdn_conv_dim(), a.conv_kernel]);
            add("linear_attn.A_log", vec![a.linear_v_heads]);
            add("linear_attn.dt_bias", vec![a.linear_v_heads]);
            add("linear_attn.norm", vec![a.linear_v_dim]);
        }
        LayerKind::Full => {
            add("self_attn.q_norm", vec![a.head_dim]);
            add("self_attn.k_norm", vec![a.head_dim]);
            add("self_attn.indexer.q_norm", vec![a.indexer_head_dim]);
            add("self_attn.indexer.k_norm", vec![a.indexer_head_dim]);
        }
    }
}
fn expected_dense(a: &ArchConfig) -> Vec<DenseSpec> {
    use TensorDtype::*;
    let mut v = vec![
        ("hc_head.norm.weight".into(), F32, vec![a.hc_dim()]),
    ];
    for (l, &kind) in a.layer_types.iter().enumerate() {
        let p = format!("layers.{l}");
        dense_layer(a, &p, kind, &mut v);
        if let Some(g) = a.ple.as_ref().filter(|_| a.is_ple_layer(l)) {
            for n in ["norm_key", "norm_query", "norm_conv"] {
                v.push((format!("{p}.ple.{n}.weight"), F32, vec![a.hc_dim()]));
            }
            v.push((format!("{p}.ple.conv1d.weight"), F32, vec![a.hc_dim(), g.conv_kernel]));
        }
    }
    if a.mtp_layers > 0 {
        v.extend([
            ("mtp.pre_fc_norm_embedding.weight".into(), F32, vec![a.hidden_size]),
            ("mtp.pre_fc_norm_hidden.weight".into(), F32, vec![a.hc_dim()]),
            ("mtp.hc_head.norm.weight".into(), F32, vec![a.hc_dim()]),
        ]);
        dense_layer(a, "mtp.layer", LayerKind::Full, &mut v);
    }
    v
}
fn loop_attn_res_shapes(a: &ArchConfig, r: usize) -> Vec<(&'static str, Vec<usize>)> {
    let (d, hc) = (a.hidden_size, a.hc_count);
    vec![
        ("loop_attn_res.depth_norm_w", vec![d]),
        ("loop_attn_res.depth_norm_b", vec![d]),
        ("loop_attn_res.loop_queries", vec![r, hc, d]),
        ("loop_attn_res.loop_depth_bias", vec![r, r + 1, hc]),
        ("loop_attn_res.coda_query", vec![hc, d]),
        ("loop_attn_res.coda_depth_bias", vec![r + 1, hc]),
    ]
}
fn loop_shapes(a: &ArchConfig, lp: &LoopConfig, depth: bool) -> Vec<(&'static str, Vec<usize>)> {
    if depth {
        return loop_attn_res_shapes(a, lp.max_loops);
    }
    let (d, m, c, h, r, l) = (a.hidden_size, lp.cram_slots, lp.cram_classes, lp.energy_hidden, lp.max_loops, lp.core_len());
    vec![
        ("uploop.theta_attn", vec![l, r.saturating_sub(1).max(1), d]),
        ("uploop.theta_mlp", vec![l, r.saturating_sub(1).max(1), d]),
        ("uploop.logit_scale", vec![]),
        ("cram.slot_queries", vec![m, d]),
        ("cram.obs_to_logits_w", vec![c, d]),
        ("cram.obs_to_logits_b", vec![c]),
        ("cram.K_raw", vec![m * c, m * c]),
        ("cram.B", vec![m, c]),
        ("cram.class_prototypes", vec![m, c, d]),
        ("cram.out_proj_w", vec![d, d]),
        ("cram.out_norm_w", vec![d]),
        ("cram.out_norm_b", vec![d]),
        ("cram.residual_scale", vec![]),
        ("energy_head.pool_query_w", vec![1, d]),
        ("energy_head.pool_query_b", vec![1]),
        ("energy_head.ln_w", vec![2 * d]),
        ("energy_head.ln_b", vec![2 * d]),
        ("energy_head.fc1_w", vec![h, 2 * d]),
        ("energy_head.fc1_b", vec![h]),
        ("energy_head.fc2_w", vec![h / 2, h]),
        ("energy_head.fc2_b", vec![h / 2]),
        ("energy_head.fc3_w", vec![1, h / 2]),
        ("energy_head.fc3_b", vec![1]),
        ("halt_router.layer_emb", vec![l, 16]),
        ("halt_router.round_emb", vec![r, 16]),
        ("halt_router.full_w", vec![1, d + 35]),
        ("halt_router.full_b", vec![1]),
        ("halt_router.plain_w", vec![1, d + 32]),
        ("halt_router.plain_b", vec![1]),
    ]
}

pub mod quant {
    use half::f16;
    fn quantize(w: &[f32], n: usize, k: usize, max: f32, mut emit: impl FnMut(usize, i32)) -> Vec<f16> {
        assert!(k.is_multiple_of(128) && w.len() == n * k);
        let mut scales = Vec::with_capacity(n * k / 128);
        for (g, group) in w.chunks_exact(128).enumerate() {
            let scale = group.iter().map(|x| x.abs()).fold(0., f32::max) / max;
            scales.push(f16::from_f32(scale));
            for (j, &x) in group.iter().enumerate() {
                let q = if scale == 0. { 0 } else { (x / scale).round_ties_even().clamp(-max - 1., max) as i32 };
                emit(g * 128 + j, q);
            }
        }
        scales
    }
    pub fn quantize_w4g128(w: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f16>) {
        let mut q = vec![0; n * k / 2];
        let s = quantize(w, n, k, 7., |i, v| q[i / 2] |= ((v & 15) as u8) << ((i % 2) * 4));
        (q, s)
    }
    pub fn quantize_w3g128(w: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f16>) {
        let mut q = vec![0; n * k / 32 * 3];
        let s = quantize(w, n, k, 3., |i, v| {
            let bit = i * 3;
            let word = bit / 32;
            let off = bit % 32;
            let v = (v + 4) as u32;
            q[word] |= v << off;
            if off > 29 {
                q[word + 1] |= v >> (32 - off);
            }
        });
        (q, s)
    }
    pub fn dequantize_w4g128(q: &[u8], s: &[f16], n: usize, k: usize) -> Vec<f32> {
        assert!(k.is_multiple_of(128) && q.len() == n * k / 2 && s.len() == n * k / 128);
        (0..n * k)
            .map(|i| {
                let z = ((q[i / 2] >> ((i % 2) * 4)) & 15) as i32;
                ((z ^ 8) - 8) as f32 * s[i / 128].to_f32()
            })
            .collect()
    }
    pub fn dequantize_w3g128(q: &[u32], s: &[f16], n: usize, k: usize) -> Vec<f32> {
        assert!(k.is_multiple_of(128) && q.len() == n * k / 32 * 3 && s.len() == n * k / 128);
        (0..n * k)
            .map(|i| {
                let bit = i * 3;
                let word = bit / 32;
                let off = bit % 32;
                let mut z = q[word] >> off;
                if off > 29 {
                    z |= q[word + 1] << (32 - off);
                }
                ((z & 7) as i32 - 4) as f32 * s[i / 128].to_f32()
            })
            .collect()
    }
    /// Centered symmetric odd-integer 2-bit group-128 quantization: u in {0..3} -> q = 2u - 3 in {-3,-1,+1,+3}.
    pub fn quantize_w2g128(w: &[f32], n: usize, k: usize) -> (Vec<u8>, Vec<f16>) {
        assert!(k.is_multiple_of(128) && w.len() == n * k);
        let mut q = vec![0u8; n * k / 4];
        let mut scales = Vec::with_capacity(n * k / 128);
        for (g, chunk) in w.chunks_exact(128).enumerate() {
            let max = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let mut s = if max == 0.0 { 1.0 } else { max / 3.0 };
            let mut codes = [0u8; 128];
            for _ in 0..4 {
                let inv = if s > 0.0 { 1.0 / s } else { 0.0 };
                let (mut num, mut den) = (0.0f32, 0.0f32);
                for (i, &v) in chunk.iter().enumerate() {
                    let u = ((v * inv + 3.0) * 0.5).round().clamp(0.0, 3.0) as u8;
                    codes[i] = u;
                    let qv = (u as i32 * 2 - 3) as f32;
                    num += v * qv;
                    den += qv * qv;
                }
                if den > 0.0 && num > 0.0 {
                    s = f16::from_f32(num / den).to_f32();
                }
            }
            scales.push(f16::from_f32(if max == 0.0 { 0.0 } else { s }));
            let base = g * 32;
            for i in 0..128 {
                q[base + (i >> 2)] |= (codes[i] & 3) << ((i & 3) * 2);
            }
        }
        (q, scales)
    }
    pub fn dequantize_w2g128(q: &[u8], s: &[f16], n: usize, k: usize) -> Vec<f32> {
        assert!(k.is_multiple_of(128) && q.len() == n * k / 4 && s.len() == n * k / 128);
        (0..n * k)
            .map(|i| {
                let u = ((q[i >> 2] >> ((i & 3) * 2)) & 3) as i32;
                (u * 2 - 3) as f32 * s[i / 128].to_f32()
            })
            .collect()
    }
}

pub mod synthetic {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::SmallRng};
    use safetensors::tensor::{TensorView as StView, serialize_to_file};
    use std::fs;
    type Owned = (String, Dtype, Vec<usize>, Vec<u8>);
    fn save(path: &Path, tensors: &[Owned]) -> Result<()> {
        let views = tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| Ok((name.as_str(), StView::new(*dtype, shape.clone(), bytes)?)))
            .collect::<Result<Vec<_>>>()?;
        serialize_to_file(views, None, path)?;
        Ok(())
    }
    fn put(t: &mut Vec<Owned>, name: String, shape: Vec<usize>, dtype: Dtype, values: &[f32]) {
        let data = match dtype {
            Dtype::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            Dtype::BF16 => values.iter().flat_map(|&v| bf16::from_f32(v).to_bits().to_le_bytes()).collect(),
            _ => unreachable!(),
        };
        t.push((name, dtype, shape, data));
    }
    fn random(rng: &mut SmallRng, count: usize, scale: f32, bias: f32) -> Vec<f32> {
        (0..count)
            .map(|_| {
                let u = rng.random_range(-1.0f32..1.0);
                bias + u * scale * 3.0f32.sqrt()
            })
            .collect()
    }
    pub fn write_bundle(dir: &Path, a: &ArchConfig, lp: Option<&LoopConfig>, recipe: QuantRecipe, seed: u64) -> Result<()> {
        a.validate()?;
        if let Some(lp) = lp {
            lp.validate(a)?;
        }
        fs::create_dir_all(dir)?;
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut tensors = Vec::new();
        for (name, dtype, shape) in expected_dense(a) {
            let scale = if name.ends_with("conv1d.weight") { 0.2 } else { 0.1 };
            let bias = if name.ends_with("linear_attn.norm.weight") {
                1.
            } else if name.ends_with("A_log.weight") {
                -0.25
            } else {
                0.
            };
            let values = random(&mut rng, shape.iter().product(), scale, bias);
            put(&mut tensors, name, shape, if dtype == TensorDtype::BF16 { Dtype::BF16 } else { Dtype::F32 }, &values);
        }
        for (name, e, n, k) in expected_linears(a) {
            let rows = e.unwrap_or(1) * n;
            let values = random(&mut rng, rows * k, 1. / (k as f32).sqrt(), 0.);
            let mut shape = e.into_iter().collect::<Vec<_>>();
            shape.extend([n, k]);
            let keep_embed_bf16 = name == "embed_tokens" && !matches!(recipe, QuantRecipe::DuoRate12Gb | QuantRecipe::DuoRate16Gb);
            let keep_lm_bf16 = name == "lm_head" && !matches!(recipe, QuantRecipe::DuoRate12Gb);
            let hq_dense = matches!(recipe, QuantRecipe::DuoRateHqBf16 | QuantRecipe::DuoRateW4Hq | QuantRecipe::DuoRate32Gb | QuantRecipe::Nvfp4) && (name.starts_with("mtp.") || !name.contains(".mlp.experts."));
            let is_nvfp4 = recipe == QuantRecipe::Nvfp4;
            let k_align = if is_nvfp4 { 16 } else { 128 };
            let min_n = if is_nvfp4 { 16 } else { 128 };
            let eligible = !keep_embed_bf16 && !keep_lm_bf16 && !hq_dense && k.is_multiple_of(k_align) && n >= min_n && !name.ends_with("mlp.router");
            if !eligible {
                put(&mut tensors, format!("{name}.weight"), shape, Dtype::BF16, &values);
                continue;
            }
            if is_nvfp4 {
                // Pack synthetic E2M1 nibbles (lo = even, hi = odd) + valid FP8 E4M3 scales + F32 scale2.
                let mut q = vec![0u8; rows * (k / 2)];
                for b in &mut q {
                    let lo = rng.random_range(0u8..16);
                    let hi = rng.random_range(0u8..16);
                    *b = (lo & 0x0F) | (hi << 4);
                }
                // Positive normal FP8 E4M3 bytes in [0x20..0x48] (0.125 .. 4.0) — strictly finite, nonzero.
                let mut sc = vec![0u8; rows * (k / 16)];
                for s in &mut sc {
                    *s = rng.random_range(0x20u8..0x48u8);
                }
                let mut q_shape = shape.clone();
                *q_shape.last_mut().unwrap() = k / 2;
                tensors.push((format!("{name}.qweight"), Dtype::U8, q_shape, q));
                let mut s_shape = shape.clone();
                *s_shape.last_mut().unwrap() = k / 16;
                tensors.push((format!("{name}.scales"), Dtype::F8_E4M3, s_shape, sc));
                let (s2_shape, s2_len) = match e {
                    Some(ne) if name.ends_with("mlp.experts.gate_up") => (vec![ne, 2], ne * 2),
                    Some(ne) => (vec![ne], ne),
                    None => (vec![1], 1),
                };
                let s2_vals: Vec<f32> = (0..s2_len).map(|_| rng.random_range(0.005f32..0.05f32)).collect();
                put(&mut tensors, format!("{name}.scale2"), s2_shape, Dtype::F32, &s2_vals);
                continue;
            }
            let mid_gate_up = name.ends_with("mlp.experts.gate_up")
                && name.split('.').nth(1).and_then(|x| x.parse::<usize>().ok()).is_some_and(|i| (4..36).contains(&i));
            let w2 = match recipe {
                QuantRecipe::DuoRate12Gb => name.ends_with("mlp.experts.gate_up") || name.ends_with("mlp.experts.down"),
                QuantRecipe::DuoRate16Gb => mid_gate_up,
                _ => false,
            };
            let w3 = !w2 && match recipe {
                QuantRecipe::DuoRateW3W4 => name.ends_with("mlp.experts.down") || mid_gate_up,
                QuantRecipe::DuoRate22Gb | QuantRecipe::DuoRate24Gb | QuantRecipe::DuoRateHqBf16 => mid_gate_up,
                QuantRecipe::DuoRate16Gb => name.ends_with("mlp.experts.down") || name.ends_with("mlp.experts.gate_up"),
                QuantRecipe::W4G128 | QuantRecipe::DuoRateW4Hq | QuantRecipe::DuoRate32Gb | QuantRecipe::DuoRate12Gb | QuantRecipe::Nvfp4 => false,
            };
            let (dtype, data, s) = if w2 {
                let (q, s) = quant::quantize_w2g128(&values, rows, k);
                *shape.last_mut().unwrap() = k / 4;
                (Dtype::I8, q, s)
            } else if w3 {
                let (q, s) = quant::quantize_w3g128(&values, rows, k);
                *shape.last_mut().unwrap() = k / 32 * 3;
                (Dtype::U32, q.into_iter().flat_map(u32::to_le_bytes).collect(), s)
            } else {
                let (q, s) = quant::quantize_w4g128(&values, rows, k);
                *shape.last_mut().unwrap() = k / 2;
                (Dtype::U8, q, s)
            };
            tensors.push((format!("{name}.qweight"), dtype, shape.clone(), data));
            *shape.last_mut().unwrap() = k / 128;
            tensors.push((format!("{name}.scales"), Dtype::F16, shape, s.into_iter().flat_map(|v| v.to_bits().to_le_bytes()).collect()));
        }
        let file = "zinfer_weights-00001-of-00001.safetensors";
        save(&dir.join(file), &tensors)?;
        drop(tensors);
        let mut sidecars = Sidecars::default();
        if let Some(lp) = lp {
            let mut weights = Vec::new();
            for (name, shape) in loop_shapes(a, lp, false).into_iter().chain(loop_shapes(a, lp, true)) {
                let mut values = random(&mut rng, shape.iter().product(), 0.05, 0.);
                match name {
                    "uploop.logit_scale" => values[0] = lp.logit_scale,
                    "cram.residual_scale" => values[0] = 0.1,
                    "cram.out_norm_w" | "energy_head.ln_w" | "loop_attn_res.depth_norm_w" => values.fill(1.),
                    _ => {}
                }
                put(&mut weights, name.into(), shape, Dtype::F32, &values);
            }
            let file = "hua35b_loop_modules.safetensors";
            save(&dir.join(file), &weights)?;
            sidecars.loop_modules = Some(file.into());
            let cfg = serde_json::json!({"loop_mode":lp.mode,"loop_steps":lp.loop_steps,"max_loops":lp.max_loops,"core_start":lp.core_start,"core_end":lp.core_end,"logit_scale":lp.logit_scale,"cram_checkpoints":lp.cram_checkpoints,"num_slots":lp.cram_slots,"slot_classes":lp.cram_classes,"descent_steps":lp.cram_steps,"step_size":lp.cram_step_size,"hidden_dim":lp.energy_hidden,"probformer":lp.probformer,"halt_mode":lp.halt_mode,"halt_threshold":lp.halt_threshold,"ebr_refine_eta":lp.ebr_refine_eta});
            fs::write(dir.join("loop_config.json"), serde_json::to_vec_pretty(&cfg)?)?;
            sidecars.loop_config = Some("loop_config.json".into());
        }
        if let Some(g) = &a.ple {
            let table = random(&mut rng, g.rows as usize * g.head_dim, 0.1, 0.);
            super::super::ple::EngramTable::write(&dir.join("ple_engram"), &table, g.head_dim, g.shards)?;
            sidecars.ple_engram = Some("ple_engram".into());
        }
        let mut refusal = Vec::new();
        put(&mut refusal, "directions".into(), vec![a.num_layers(), a.hidden_size], Dtype::F32, &vec![0.; a.num_layers() * a.hidden_size]);
        put(&mut refusal, "strength".into(), vec![a.num_layers()], Dtype::F32, &vec![0.; a.num_layers()]);
        save(&dir.join("overrefusal.safetensors"), &refusal)?;
        sidecars.overrefusal = Some("overrefusal.safetensors".into());
        if dir.join("tokenizer/tokenizer.json").is_file() {
            sidecars.tokenizer = Some("tokenizer/tokenizer.json".into());
        }
        let meta = ZinferMeta {
            format: META_FORMAT.into(),
            version: META_VERSION,
            model_name: "synthetic".into(),
            arch: a.clone(),
            quant: QuantSpec { recipe, group_size: if recipe == QuantRecipe::Nvfp4 { 16 } else { 128 } },
            weights: vec![file.into()],
            sidecars,
            generation_defaults: None,
            dora_folded: false,
            base_model_sha: None,
            dora_delta_sha: None,
        };
        fs::write(dir.join(META_FILE), serde_json::to_vec_pretty(&meta)?)?;
        Ok(())
    }
    /// Nonzero v3 workspace fixture for testing the same loader and transaction
    /// path on a small model, without requiring the production 35B bundle.
    pub fn write_workspace_sidecar(dir: &Path, a: &ArchConfig, core: std::ops::Range<usize>, seed: u64) -> Result<()> {
        fs::create_dir_all(dir)?;
        let (hc, d, rank) = (a.hc_count, a.hidden_size, 16);
        let dim = hc*d;
        let layers = vec![core.end-1];
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut tensors = Vec::new();
        let mut add = |name: String, shape: Vec<usize>, dtype, scale| {
            let values = random(&mut rng, shape.iter().product(), scale, 0.);
            put(&mut tensors, name, shape, dtype, &values);
        };
        for name in ["norm_s.weight","norm_a.weight","g_state_base","g_mix_base"] {
            add(format!("workspace_entry.{name}"),vec![hc,d],Dtype::F32,0.1);
        }
        for name in ["g_state_pass","g_state_rem","g_mix_pass","g_mix_rem"] {
            add(format!("workspace_entry.{name}"),vec![2,hc,d],Dtype::F32,0.1);
        }
        add("workspace_entry.entry_a".into(),vec![rank,2*dim],Dtype::BF16,0.05);
        add("workspace_entry.entry_b".into(),vec![dim,rank],Dtype::BF16,0.05);
        for layer in &layers {
            for name in ["norm.weight","gamma","delta_kappa"] {
                add(format!("cross_pass_mixers.{layer}.{name}"),vec![hc,d],Dtype::F32,0.1);
            }
            for name in ["gamma_pass","gamma_rem","dkappa_pass","dkappa_rem"] {
                add(format!("cross_pass_mixers.{layer}.{name}"),vec![2,hc,d],Dtype::F32,0.1);
            }
            add(format!("cross_pass_mixers.{layer}.mix_a"),vec![rank,dim],Dtype::BF16,0.05);
            add(format!("cross_pass_mixers.{layer}.mix_b"),vec![dim,rank],Dtype::BF16,0.05);
        }
        save(&dir.join("loop_sidecar.safetensors"), &tensors)?;
        let cfg = serde_json::json!({"version":3,"T_max":3,"loop_config":{
            "mode":"gated_workspace","core_start":core.start,"core_end":core.end,
            "num_passes":3,"max_passes":3,"max_trained_passes":3,"hc_count":hc,"hidden_size":d,
            "entry_rank":rank,"mixer_rank":rank,"per_pass_conditioning":true,"delta_rms_match":true,
            "mixer_layers":layers,"mixer_source":"core_exit","s_hat_mode":"rms_match",
            "lora_rank":0,"coda_lora_rank":0,"loop_cd_omega":0,"lora_moe_router":false
        }});
        fs::write(dir.join("loop_sidecar.json"),serde_json::to_vec(&cfg)?)?;
        Ok(())
    }

    pub fn tiny_arch() -> ArchConfig {
        ArchConfig {
            hidden_size: 128,
            hc_count: 4,
            hc_low_rank: 128,
            vocab_size: 512,
            rms_eps: 1e-6,
            rope_theta: 10000.,
            rotary_dim: 16,
            head_dim: 64,
            num_q_heads: 4,
            num_kv_heads: 1,
            indexer_heads: 2,
            indexer_head_dim: 64,
            indexer_compress_ratio: 4,
            indexer_budget: 16,
            linear_k_heads: 2,
            linear_v_heads: 4,
            linear_k_dim: 32,
            linear_v_dim: 32,
            conv_kernel: 4,
            num_experts: 8,
            experts_per_tok: 2,
            moe_intermediate: 128,
            shared_intermediate: 128,
            layer_types: vec![
                LayerKind::Linear,
                LayerKind::Linear,
                LayerKind::Linear,
                LayerKind::Full,
                LayerKind::Linear,
                LayerKind::Linear,
                LayerKind::Linear,
                LayerKind::Full,
            ],
            ple_layer: Some(1),
            ple: Some(PleGeometry {
                ngram_size: 3,
                heads_per_ngram: 2,
                head_dim: 32,
                conv_kernel: 4,
                multipliers: vec![1_000_003, 999_983, 999_979],
                head_offsets: vec![0, 1021, 2040, 3053],
                head_vocab_sizes: vec![1021, 1019, 1013, 1009],
                rows: 4096,
                shards: 2,
            }),
            mtp_layers: 1,
            eos_token_id: 510,
            image_token_id: None,
        }
    }
    pub fn tiny_loop() -> LoopConfig {
        LoopConfig {
            core_start: 2,
            core_end: 6,
            cram_slots: 4,
            cram_classes: 4,
            energy_hidden: 32,
            cram_checkpoints: vec![3, 5],
            ..LoopConfig::hua35b()
        }
    }
}
