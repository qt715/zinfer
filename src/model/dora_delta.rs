//! Runtime fused BF16 DoRA / LoRA delta sidecar (`--dora-delta <path.safetensors>`).
//!
//! Covers strictly the 250 BF16 dense linear projections of Hua-35B / Qwen4-35B-A3B:
//!   - 10 QSA layers: `self_attn.{q,k,v,o}_proj` (40 unfused -> `q_proj`, `kv_proj`, `o_proj`)
//!   - 30 GDN layers: `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` (90 unfused -> `in_qkvz`, `out_proj`)
//!   - 40 layers:     `mlp.shared_expert.{gate,up,down}_proj` (120 unfused -> `shared.gate_up`, `shared.down`)
//!
//! HARD INVARIANTS (Brief 10):
//!   1. ZERO touch to the 10,240 NVFP4 routed experts (`16.875 GiB`, `mlp.experts.*`).
//!   2. Refuse loading onto a bundle whose `zinfer_meta.json` has `dora_folded == true`.
//!   3. Hash-pin compatibility: if both sidecar and bundle declare `base_model_sha`, require exact match.
//!   4. `t=0` identity invariant: `scale == 0.0` (or identically zero `B`) produces exact `0.0` delta
//!      with zero GPU epilogue launches.

use super::arch::{ArchConfig, LayerKind, ZinferMeta};
use anyhow::{Context, Result, bail, ensure};
use half::bf16;
use safetensors::{Dtype, SafeTensors};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Which dense linear weight inside `ModelWeights` receives a delta branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DenseTarget {
    AttnQ(usize),
    AttnKv(usize),
    AttnO(usize),
    GdnInQkvz(usize),
    GdnOut(usize),
    SharedGateUp(usize),
    SharedDown(usize),
}

/// One additive low-rank BF16 branch `y[:, row_offset..row_offset+out_dim] += scale * ((x @ A^T) @ B^T)`.
#[derive(Debug, Clone)]
pub struct DoraBranchHost {
    pub module_name: String,
    pub target: DenseTarget,
    /// Starting output row in the target (fused) `DeviceLinear` matrix.
    pub row_offset: usize,
    /// Output rows of this branch (`B.shape[0]`).
    pub out_dim: usize,
    /// Input width of this branch (`A.shape[1]`).
    pub in_dim: usize,
    /// Low-rank bottleneck (`A.shape[0] == B.shape[1]`).
    pub rank: usize,
    /// Effective multiplicative scale (`alpha / rank` or explicit scalar, default `1.0`).
    pub scale: f32,
    /// Raw little-endian BF16 bytes of `lora_A` `[rank, in_dim]`.
    pub a_bf16: Vec<u8>,
    /// Raw little-endian BF16 bytes of `lora_B` `[out_dim, rank]`.
    pub b_bf16: Vec<u8>,
    /// True iff `scale == 0.0` or `b_bf16` is identically zero (exact `t=0` identity fast-skip).
    pub is_zero: bool,
}

impl DoraBranchHost {
    /// Exact FP32 CPU reference `out[:, row_offset..row_offset+out_dim] += scale * ((x @ A^T) @ B^T)`.
    /// `x` is `[m, in_dim]`, `out` is `[m, total_out_dim]`.
    pub fn apply_cpu_f32(&self, x: &[f32], m: usize, out: &mut [f32], total_out_dim: usize) -> Result<()> {
        ensure!(x.len() == m * self.in_dim, "x shape mismatch");
        ensure!(out.len() == m * total_out_dim, "out shape mismatch");
        ensure!(self.row_offset + self.out_dim <= total_out_dim, "row_offset out of range");
        if self.is_zero {
            return Ok(());
        }
        let a_f32 = bf16_bytes_to_f32(&self.a_bf16);
        let b_f32 = bf16_bytes_to_f32(&self.b_bf16);
        let mut tmp = vec![0.0f32; self.rank];
        for row in 0..m {
            let xr = &x[row * self.in_dim..(row + 1) * self.in_dim];
            for r in 0..self.rank {
                let ar = &a_f32[r * self.in_dim..(r + 1) * self.in_dim];
                let mut acc = 0.0f32;
                for c in 0..self.in_dim {
                    acc += xr[c] * ar[c];
                }
                tmp[r] = acc;
            }
            let yr = &mut out[row * total_out_dim + self.row_offset..row * total_out_dim + self.row_offset + self.out_dim];
            for o in 0..self.out_dim {
                let bo = &b_f32[o * self.rank..(o + 1) * self.rank];
                let mut acc = 0.0f32;
                for r in 0..self.rank {
                    acc += tmp[r] * bo[r];
                }
                yr[o] += self.scale * acc;
            }
        }
        Ok(())
    }

    /// Exact FP32 dense fold into a base weight matrix `w0 [total_out_dim, in_dim]` (row-major).
    pub fn fold_into_f32(&self, w0: &mut [f32], total_out_dim: usize) -> Result<()> {
        ensure!(w0.len() == total_out_dim * self.in_dim, "base weight shape mismatch");
        ensure!(self.row_offset + self.out_dim <= total_out_dim, "row_offset out of range");
        if self.is_zero {
            return Ok(());
        }
        let a_f32 = bf16_bytes_to_f32(&self.a_bf16);
        let b_f32 = bf16_bytes_to_f32(&self.b_bf16);
        for o in 0..self.out_dim {
            let dst = &mut w0[(self.row_offset + o) * self.in_dim..(self.row_offset + o + 1) * self.in_dim];
            let bo = &b_f32[o * self.rank..(o + 1) * self.rank];
            for r in 0..self.rank {
                let s = self.scale * bo[r];
                if s == 0.0 {
                    continue;
                }
                let ar = &a_f32[r * self.in_dim..(r + 1) * self.in_dim];
                for c in 0..self.in_dim {
                    dst[c] += s * ar[c];
                }
            }
        }
        Ok(())
    }
}

/// Parsed, validated host-side DoRA / LoRA BF16 delta sidecar ready to upload onto `ModelWeights`.
#[derive(Debug, Clone)]
pub struct DoraDeltaSidecar {
    pub path: PathBuf,
    /// Lowercase hex SHA-256 of the raw `.safetensors` file.
    pub sha256: String,
    /// Optional declared base model hash from safetensors `__metadata__["base_model_sha"]`.
    pub base_model_sha: Option<String>,
    /// Maximum rank across all loaded branches (sizes the reusable `[tm, max_rank]` GPU scratch).
    pub max_rank: usize,
    /// Total BF16 parameter bytes across all loaded branches.
    pub total_bytes: usize,
    /// All validated branches grouped by target dense linear.
    pub branches: Vec<DoraBranchHost>,
}

impl DoraDeltaSidecar {
    /// Open and validate a BF16 low-rank delta sidecar `.safetensors` against `(arch, meta)`.
    pub fn open(path: impl AsRef<Path>, arch: &ArchConfig, meta: &ZinferMeta) -> Result<Self> {
        let path = path.as_ref();
        ensure!(
            !meta.dora_folded,
            "refusing to load --dora-delta {}: bundle {:?} already has dora_folded=true (double-application guard)",
            path.display(),
            meta.model_name
        );
        let raw = std::fs::read(path).with_context(|| format!("reading DoRA delta sidecar {}", path.display()))?;
        let sha256 = sha256_hex(&raw);

        let (_, header) = SafeTensors::read_metadata(&raw)
            .with_context(|| format!("parsing safetensors header {}", path.display()))?;
        let st_meta = header.metadata().as_ref();
        let base_model_sha = st_meta
            .and_then(|m| m.get("base_model_sha"))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        if let (Some(sidecar_sha), Some(bundle_sha)) = (base_model_sha.as_deref(), meta.base_model_sha.as_deref()) {
            ensure!(
                sidecar_sha == bundle_sha,
                "DoRA delta base_model_sha mismatch: sidecar expects {sidecar_sha:?}, bundle has {bundle_sha:?}"
            );
        }
        let global_scale: Option<f32> = st_meta
            .and_then(|m| m.get("scale").or_else(|| m.get("lora_scale")))
            .and_then(|s| s.parse::<f32>().ok());
        let global_alpha: Option<f32> = st_meta
            .and_then(|m| m.get("lora_alpha").or_else(|| m.get("alpha")))
            .and_then(|s| s.parse::<f32>().ok());

        let st = SafeTensors::deserialize(&raw)
            .with_context(|| format!("deserializing safetensors {}", path.display()))?;

        #[derive(Default)]
        struct Pair<'a> {
            a: Option<safetensors::tensor::TensorView<'a>>,
            b: Option<safetensors::tensor::TensorView<'a>>,
            scale: Option<f32>,
        }
        let mut pairs: BTreeMap<String, Pair<'_>> = BTreeMap::new();

        for name in st.names() {
            let norm = strip_model_prefix(name);
            if norm.contains(".mlp.experts.") || norm.contains("experts.gate_up") || norm.contains("experts.down") {
                bail!(
                    "DoRA delta sidecar {} touches NVFP4 routed experts ({name:?}); Brief 10 strictly restricts deltas to the 250 BF16 dense linears",
                    path.display()
                );
            }
            if norm.ends_with(".lora_magnitude_vector")
                || norm.ends_with(".dora_scale")
                || norm.ends_with(".dora_mag")
                || norm.ends_with(".weight_m_wdecomp")
            {
                bail!(
                    "DoRA delta sidecar {} contains raw DoRA magnitude tensor {name:?}; factorize exact FP32 (W_eff - W_0) into additive BF16 (lora_A, lora_B) for zero-overhead runtime or fold via export_nvfp4_bundle.py --dora-delta",
                    path.display()
                );
            }
            let view = st.tensor(name)?;
            if let Some(module) = strip_suffix_any(norm, &[".lora_A.weight", ".lora_a.weight", ".lora_A", ".lora_a"]) {
                pairs.entry(module.to_string()).or_default().a = Some(view);
            } else if let Some(module) = strip_suffix_any(norm, &[".lora_B.weight", ".lora_b.weight", ".lora_B", ".lora_b"]) {
                pairs.entry(module.to_string()).or_default().b = Some(view);
            } else if let Some(module) = strip_suffix_any(norm, &[".scale", ".lora_scale"]) {
                let s = scalar_f32(&view, name)?;
                pairs.entry(module.to_string()).or_default().scale = Some(s);
            } else {
                bail!("unexpected tensor {name:?} in DoRA delta sidecar {}", path.display());
            }
        }

        ensure!(!pairs.is_empty(), "DoRA delta sidecar {} contains no (lora_A, lora_B) modules", path.display());

        let mut branches = Vec::with_capacity(pairs.len());
        let mut max_rank = 0usize;
        let mut total_bytes = 0usize;

        for (module, pair) in pairs {
            let a_view = pair.a.with_context(|| format!("{module}: missing lora_A tensor"))?;
            let b_view = pair.b.with_context(|| format!("{module}: missing lora_B tensor"))?;
            let (target, row_offset, exp_out, exp_in) = resolve_dense_target(&module, arch)?;

            ensure!(a_view.shape().len() == 2, "{module}.lora_A must be 2-D, got {:?}", a_view.shape());
            ensure!(b_view.shape().len() == 2, "{module}.lora_B must be 2-D, got {:?}", b_view.shape());
            let (rank_a, in_dim) = (a_view.shape()[0], a_view.shape()[1]);
            let (out_dim, rank_b) = (b_view.shape()[0], b_view.shape()[1]);
            ensure!(rank_a > 0 && rank_a == rank_b, "{module}: rank mismatch A={:?}, B={:?}", a_view.shape(), b_view.shape());
            ensure!(
                in_dim == exp_in && out_dim == exp_out,
                "{module}: expected delta shape [{exp_out}, {exp_in}], got B=[{out_dim}, {rank_b}] x A=[{rank_a}, {in_dim}]"
            );

            let scale = pair
                .scale
                .or(global_scale)
                .or_else(|| global_alpha.map(|alpha| alpha / rank_a as f32))
                .unwrap_or(1.0);
            ensure!(scale.is_finite(), "{module}: non-finite delta scale {scale}");

            let a_bf16 = tensor_to_bf16_bytes(&a_view, &format!("{module}.lora_A"))?;
            let b_bf16 = tensor_to_bf16_bytes(&b_view, &format!("{module}.lora_B"))?;
            let is_zero = scale == 0.0 || bf16_all_zero(&b_bf16);

            max_rank = max_rank.max(rank_a);
            total_bytes += a_bf16.len() + b_bf16.len();
            branches.push(DoraBranchHost {
                module_name: module,
                target,
                row_offset,
                out_dim,
                in_dim,
                rank: rank_a,
                scale,
                a_bf16,
                b_bf16,
                is_zero,
            });
        }

        Ok(Self {
            path: path.to_path_buf(),
            sha256,
            base_model_sha,
            max_rank,
            total_bytes,
            branches,
        })
    }

    /// 64-bit hash mixed into `Engine::prefix_cache_key` so hot-swapping adapters cleanly isolates
    /// Radix KV prefix trees. Guaranteed non-zero whenever a sidecar is loaded.
    pub fn radix_key_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for b in self.sha256.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x100000001b3);
        }
        if h == 0 { 1 } else { h }
    }

    /// Count of branches that have non-zero effective delta (used for telemetry and `t=0` identity checks).
    pub fn active_branch_count(&self) -> usize {
        self.branches.iter().filter(|b| !b.is_zero).count()
    }
}

/// Map a normalized module path (`layers.{i}.<subpath>`) onto the exact target `DeviceLinear`,
/// output row offset inside fused projections, and `(expected_out, expected_in)`.
pub fn resolve_dense_target(module: &str, arch: &ArchConfig) -> Result<(DenseTarget, usize, usize, usize)> {
    let rest = module
        .strip_prefix("layers.")
        .with_context(|| format!("DoRA target {module:?} must start with 'layers.<idx>.'"))?;
    let (idx_str, sub) = rest
        .split_once('.')
        .with_context(|| format!("malformed DoRA target {module:?}"))?;
    let layer: usize = idx_str
        .parse()
        .with_context(|| format!("invalid layer index in DoRA target {module:?}"))?;
    ensure!(layer < arch.num_layers(), "DoRA target layer {layer} >= num_layers {}", arch.num_layers());

    let d = arch.hidden_size;
    let kind = arch.kind(layer);
    match sub {
        // 10 QSA attention layers (40 unfused modules)
        "self_attn.q_proj" => {
            ensure!(kind == LayerKind::Full, "layers.{layer} is GDN, not QSA full attention ({module:?})");
            Ok((DenseTarget::AttnQ(layer), 0, arch.q_proj_dim(), d))
        }
        "self_attn.k_proj" => {
            ensure!(kind == LayerKind::Full, "layers.{layer} is GDN, not QSA full attention ({module:?})");
            Ok((DenseTarget::AttnKv(layer), 0, arch.kv_dim(), d))
        }
        "self_attn.v_proj" => {
            ensure!(kind == LayerKind::Full, "layers.{layer} is GDN, not QSA full attention ({module:?})");
            Ok((DenseTarget::AttnKv(layer), arch.kv_dim(), arch.kv_dim(), d))
        }
        "self_attn.kv_proj" => {
            ensure!(kind == LayerKind::Full, "layers.{layer} is GDN, not QSA full attention ({module:?})");
            Ok((DenseTarget::AttnKv(layer), 0, 2 * arch.kv_dim(), d))
        }
        "self_attn.o_proj" => {
            ensure!(kind == LayerKind::Full, "layers.{layer} is GDN, not QSA full attention ({module:?})");
            Ok((DenseTarget::AttnO(layer), 0, d, arch.attn_out_dim()))
        }
        // 30 GDN linear attention layers (90 unfused modules)
        "linear_attn.in_proj_qkv" => {
            ensure!(kind == LayerKind::Linear, "layers.{layer} is QSA, not GDN linear attention ({module:?})");
            Ok((DenseTarget::GdnInQkvz(layer), 0, arch.gdn_conv_dim(), d))
        }
        "linear_attn.in_proj_z" => {
            ensure!(kind == LayerKind::Linear, "layers.{layer} is QSA, not GDN linear attention ({module:?})");
            Ok((DenseTarget::GdnInQkvz(layer), arch.gdn_conv_dim(), arch.gdn_value_dim(), d))
        }
        "linear_attn.in_qkvz" => {
            ensure!(kind == LayerKind::Linear, "layers.{layer} is QSA, not GDN linear attention ({module:?})");
            Ok((DenseTarget::GdnInQkvz(layer), 0, arch.gdn_conv_dim() + arch.gdn_value_dim(), d))
        }
        "linear_attn.out_proj" => {
            ensure!(kind == LayerKind::Linear, "layers.{layer} is QSA, not GDN linear attention ({module:?})");
            Ok((DenseTarget::GdnOut(layer), 0, d, arch.gdn_value_dim()))
        }
        // 40 MoE shared expert dense projections (120 unfused modules)
        "mlp.shared_expert.gate_proj" => Ok((DenseTarget::SharedGateUp(layer), 0, arch.shared_intermediate, d)),
        "mlp.shared_expert.up_proj" => Ok((
            DenseTarget::SharedGateUp(layer),
            arch.shared_intermediate,
            arch.shared_intermediate,
            d,
        )),
        "mlp.shared.gate_up" => Ok((DenseTarget::SharedGateUp(layer), 0, 2 * arch.shared_intermediate, d)),
        "mlp.shared_expert.down_proj" | "mlp.shared.down" => Ok((DenseTarget::SharedDown(layer), 0, d, arch.shared_intermediate)),
        _ => bail!(
            "unsupported DoRA target {module:?}; only the 250 BF16 dense linears (self_attn.{{q,k,v,o}}_proj, linear_attn.{{in_proj_qkv,in_proj_z,out_proj}}, mlp.shared_expert.{{gate,up,down}}_proj) are permitted"
        ),
    }
}

/// Enumerate all 250 canonical HF unfused dense linear module names for `arch`.
pub fn canonical_dense_module_names(arch: &ArchConfig) -> Vec<String> {
    let mut out = Vec::with_capacity(250);
    for l in 0..arch.num_layers() {
        match arch.kind(l) {
            LayerKind::Full => {
                for s in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"] {
                    out.push(format!("layers.{l}.{s}"));
                }
            }
            LayerKind::Linear => {
                for s in ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"] {
                    out.push(format!("layers.{l}.{s}"));
                }
            }
        }
        for s in ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"] {
            out.push(format!("layers.{l}.{s}"));
        }
    }
    out
}

fn strip_model_prefix(mut s: &str) -> &str {
    for p in ["base_model.model.", "model.language_model.", "language_model.", "model."] {
        if let Some(rest) = s.strip_prefix(p) {
            s = rest;
        }
    }
    s
}

fn strip_suffix_any<'a>(s: &'a str, suffixes: &[&str]) -> Option<&'a str> {
    for suf in suffixes {
        if let Some(base) = s.strip_suffix(suf) {
            return Some(base);
        }
    }
    None
}

fn scalar_f32(view: &safetensors::tensor::TensorView<'_>, name: &str) -> Result<f32> {
    let n_elem: usize = view.shape().iter().product();
    ensure!(n_elem == 1, "{name}: expected scalar, got shape {:?}", view.shape());
    match view.dtype() {
        Dtype::F32 => Ok(f32::from_le_bytes(view.data()[..4].try_into().unwrap())),
        Dtype::BF16 => Ok(bf16::from_le_bytes(view.data()[..2].try_into().unwrap()).to_f32()),
        dt => bail!("{name}: unsupported scalar dtype {dt:?}"),
    }
}

fn tensor_to_bf16_bytes(view: &safetensors::tensor::TensorView<'_>, name: &str) -> Result<Vec<u8>> {
    match view.dtype() {
        Dtype::BF16 => Ok(view.data().to_vec()),
        Dtype::F32 => {
            let mut out = Vec::with_capacity(view.data().len() / 2);
            for chunk in view.data().chunks_exact(4) {
                let v = f32::from_le_bytes(chunk.try_into().unwrap());
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        dt => bail!("{name}: expected BF16 or F32 tensor, got {dt:?}"),
    }
}

fn bf16_all_zero(bytes: &[u8]) -> bool {
    bytes.chunks_exact(2).all(|c| {
        let bits = u16::from_le_bytes([c[0], c[1]]);
        (bits & 0x7fff) == 0
    })
}

fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

/// Pure-Rust FIPS 180-4 SHA-256 returning lowercase 64-hex-char digest.
pub fn sha256_hex(data: &[u8]) -> String {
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
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = data.to_vec();
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for block in msg.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}
