//! Device-resident Hua-35B weights uploaded from a memory-mapped [`Bundle`]: W4/W3 group-128
//! linears and expert stacks, FP32 norms, BF16 embedding / LM head, the 4-stream Hyper-Connection
//! mixers, Gated DeltaNet, Full-GQA + QSA indexer, PLE, MTP head, UpLoop gates, CRAM, EBR energy
//! head, halting router, block-loop depth mixer, ProbFormer probe and over-refusal directions.

use super::arch::{ArchConfig, LayerKind, LoopConfig, LoopMode};
use super::bundle::{Bundle, LinearView};
use crate::cuda::ffi::{self, ZfExpertWeight, ZfWeight};
use crate::cuda::runtime::{DeviceBuffer, Stream, kcheck};
use anyhow::{Context, Result, bail, ensure};
use std::ptr;

/// One `[n, k]` linear (or a stack of `experts` of them) in any `ZfQType`.
pub struct DeviceLinear {
    data: DeviceBuffer,
    scales: Option<DeviceBuffer>,
    pub qtype: i32,
    pub experts: Option<usize>,
    pub n: usize,
    pub k: usize,
}

impl DeviceLinear {
    pub fn upload(view: &LinearView<'_>) -> Result<Self> {
        let scales = view.scales.map(DeviceBuffer::from_slice).transpose()?;
        Ok(Self {
            data: DeviceBuffer::from_slice(view.data)?,
            scales,
            qtype: view.kind.qtype(),
            experts: view.experts,
            n: view.n,
            k: view.k,
        })
    }

    /// Dense FP32 `[n, k]` from host values (loop-module projections).
    pub fn from_f32(values: &[f32], n: usize, k: usize) -> Result<Self> {
        ensure!(values.len() == n * k, "dense f32 linear expects {} values, got {}", n * k, values.len());
        Ok(Self { data: DeviceBuffer::from_slice(values)?, scales: None, qtype: ffi::ZF_Q_F32, experts: None, n, k })
    }

    pub fn bytes(&self) -> usize {
        self.data.bytes() + self.scales.as_ref().map_or(0, |s| s.bytes())
    }

    pub fn zf(&self) -> ZfWeight {
        debug_assert!(self.experts.is_none(), "expert stack used as a plain linear");
        ZfWeight {
            data: self.data.ptr(),
            scales: self.scales.as_ref().map_or(ptr::null(), |s| s.ptr()),
            qtype: self.qtype,
            n: self.n as i32,
            k: self.k as i32,
            _pad: 0,
        }
    }

    pub fn zf_experts(&self) -> ZfExpertWeight {
        let e = self.experts.expect("plain linear used as an expert stack");
        ZfExpertWeight {
            data: self.data.ptr(),
            scales: self.scales.as_ref().map_or(ptr::null(), |s| s.ptr()),
            qtype: self.qtype,
            n_experts: e as i32,
            n: self.n as i32,
            k: self.k as i32,
        }
    }
}

/// Device FP32 vector.
pub struct DeviceVec {
    pub buf: DeviceBuffer,
    pub len: usize,
}

impl DeviceVec {
    pub fn from_slice(v: &[f32]) -> Result<Self> {
        Ok(Self { buf: DeviceBuffer::from_slice(v)?, len: v.len() })
    }
    #[inline]
    pub fn ptr(&self) -> *const f32 {
        self.buf.as_ptr::<f32>()
    }
    #[inline]
    pub fn mut_ptr(&self) -> *mut f32 {
        self.buf.as_ptr::<f32>()
    }
    #[inline]
    pub fn at(&self, i: usize) -> *const f32 {
        assert!(i <= self.len);
        self.buf.at::<f32>(i)
    }
}

/// Hyper-connection GatedResidual mixer (`attn_hc` / `mlp_hc`, with inject rows) or the final head mixer.
pub struct HcWeights {
    pub norm: DeviceVec,
    /// `[low_rank (+ hc inject rows), hc*D]`.
    pub down: DeviceLinear,
    pub up: DeviceLinear,
    pub has_inject: bool,
}

pub struct MoeWeights {
    pub router: DeviceLinear,
    pub gate_up: DeviceLinear,
    pub down: DeviceLinear,
    pub shared_gate_up: DeviceLinear,
    pub shared_down: DeviceLinear,
    pub shared_gate: DeviceLinear,
}

pub struct GdnWeights {
    pub in_qkvz: DeviceLinear,
    pub in_ba: DeviceLinear,
    pub conv1d: DeviceVec,
    pub a_log: DeviceVec,
    pub dt_bias: DeviceVec,
    pub norm: DeviceVec,
    pub out_proj: DeviceLinear,
}

pub struct AttnWeights {
    pub q_proj: DeviceLinear,
    pub kv_proj: DeviceLinear,
    pub o_proj: DeviceLinear,
    pub q_norm: DeviceVec,
    pub k_norm: DeviceVec,
    pub idx_qk: DeviceLinear,
    pub idx_q_norm: DeviceVec,
    pub idx_k_norm: DeviceVec,
}

pub struct PleWeights {
    pub key_proj: DeviceLinear,
    pub value_proj: DeviceLinear,
    pub norm_key: DeviceVec,
    pub norm_query: DeviceVec,
    pub norm_conv: DeviceVec,
    pub conv1d: DeviceVec,
}

pub enum Mixer {
    Gdn(GdnWeights),
    Attn(AttnWeights),
}

pub struct LayerWeights {
    pub attn_hc: HcWeights,
    pub mlp_hc: HcWeights,
    pub mixer: Mixer,
    pub moe: MoeWeights,
    pub ple: Option<PleWeights>,
}

impl LayerWeights {
    pub fn attn(&self) -> &AttnWeights {
        match &self.mixer {
            Mixer::Attn(a) => a,
            Mixer::Gdn(_) => panic!("layer is not a full-attention layer"),
        }
    }
}

pub struct MtpWeights {
    pub fc_embedding: DeviceLinear,
    pub fc_hidden: DeviceLinear,
    pub norm_embedding: DeviceVec,
    pub norm_hidden: DeviceVec,
    pub head: HcWeights,
    pub layer: LayerWeights,
}

pub struct CramWeights {
    pub m: usize,
    pub c: usize,
    pub slot_q: DeviceVec,
    pub obs_w: DeviceVec,
    pub obs_b: DeviceVec,
    /// Static bias `B [M, C]` (hot-patchable by WSP).
    pub bias: DeviceVec,
    /// Symmetrised, block-diagonal-zeroed `K_eff [MC, MC]` (hot-patchable by WSP).
    pub k_eff: DeviceVec,
    pub proto: DeviceVec,
    pub out_proj: DeviceLinear,
    pub out_norm_w: DeviceVec,
    pub out_norm_b: DeviceVec,
    pub residual_scale: f32,
}

pub struct EnergyWeights {
    pub pq_w: DeviceVec,
    pub pq_b: f32,
    pub ln_w: DeviceVec,
    pub ln_b: DeviceVec,
    pub fc1_w: DeviceVec,
    pub fc1_b: DeviceVec,
    pub fc2_w: DeviceVec,
    pub fc2_b: DeviceVec,
    pub fc3_w: DeviceVec,
    pub fc3_b: f32,
    pub h1: usize,
    pub h2: usize,
}

pub struct HaltWeights {
    pub layer_emb: DeviceVec,
    pub round_emb: DeviceVec,
    pub n_rounds: usize,
    pub emb_dim: usize,
    pub full_w: DeviceVec,
    pub full_b: f32,
}

/// Block-loop `HyperConnectionLoopAttnRes` parameters (host copies of the small bias tables).
pub struct AttnResWeights {
    pub norm_w: DeviceVec,
    pub norm_b: DeviceVec,
    /// `[max_loops, hc, D]`.
    pub loop_queries: DeviceVec,
    /// `[max_loops][max_loops + 1][hc]`.
    pub loop_depth_bias: Vec<f32>,
    pub coda_query: DeviceVec,
    /// `[max_loops + 1][hc]`.
    pub coda_depth_bias: Vec<f32>,
    pub max_loops: usize,
}

/// ProbFormer probe: `(1 + w)` gamma of the last core layer's MLP mixer (first stream) and the
/// element-wise squared shared-expert weights of that layer (FP32).
pub struct ProbeWeights {
    pub norm_w: DeviceVec,
    pub gate: DeviceLinear,
    pub up: DeviceLinear,
    pub down: DeviceLinear,
    pub gate_sq: DeviceLinear,
    pub up_sq: DeviceLinear,
    pub down_sq: DeviceLinear,
}

pub struct LoopWeights {
    /// Pre-sigmoided UpLoop gates `[n_core, extra_r, D]`.
    pub gate_attn: DeviceVec,
    pub gate_mlp: DeviceVec,
    pub extra_r: usize,
    pub cram: CramWeights,
    pub energy: EnergyWeights,
    pub halt: Option<HaltWeights>,
    pub attn_res: Option<AttnResWeights>,
    pub probe: ProbeWeights,
}

impl LoopWeights {
    /// UpLoop channel gate pointers for `(core layer offset, round >= 1)`; rounds past the trained
    /// table reuse its last entry (llama.cpp `min(r - 1, extra_r - 1)`).
    pub fn gates(&self, loc: usize, round: usize, d: usize) -> (*const f32, *const f32) {
        let r = (round - 1).min(self.extra_r - 1);
        let off = (loc * self.extra_r + r) * d;
        (self.gate_attn.at(off), self.gate_mlp.at(off))
    }
}

pub struct OverrefusalWeights {
    /// `[num_layers, D]` unit directions.
    pub directions: DeviceVec,
    pub strength: Vec<f32>,
}

pub struct ModelWeights {
    /// BF16 `[V, D]`.
    pub embed: DeviceBuffer,
    pub lm_head: DeviceLinear,
    pub head: HcWeights,
    pub layers: Vec<LayerWeights>,
    pub mtp: Option<MtpWeights>,
    pub loop_w: Option<LoopWeights>,
    pub workspace: Option<super::workspace::WorkspaceWeights>,
    pub overrefusal: Option<OverrefusalWeights>,
    pub bytes: usize,
}

struct Loader<'a> {
    b: &'a Bundle,
    arch: &'a ArchConfig,
    bytes: usize,
}

impl Loader<'_> {
    fn linear(&mut self, name: &str, n: usize, k: usize) -> Result<DeviceLinear> {
        let v = self.b.linear(name)?;
        ensure!(
            v.experts.is_none() && v.n == n && v.k == k,
            "{name}: expected linear [{n}, {k}], got {:?} x [{}, {}]",
            v.experts,
            v.n,
            v.k
        );
        let l = DeviceLinear::upload(&v).with_context(|| format!("uploading {name}"))?;
        self.bytes += l.bytes();
        Ok(l)
    }

    fn experts(&mut self, name: &str, e: usize, n: usize, k: usize) -> Result<DeviceLinear> {
        let v = self.b.linear(name)?;
        ensure!(
            v.experts == Some(e) && v.n == n && v.k == k,
            "{name}: expected experts [{e}, {n}, {k}], got {:?} x [{}, {}]",
            v.experts,
            v.n,
            v.k
        );
        let l = DeviceLinear::upload(&v).with_context(|| format!("uploading {name}"))?;
        self.bytes += l.bytes();
        Ok(l)
    }

    fn vec(&mut self, name: &str, len: usize) -> Result<DeviceVec> {
        let v = self.b.f32_vec(name)?;
        ensure!(v.len() == len, "{name}: expected {len} values, got {}", v.len());
        self.bytes += len * 4;
        DeviceVec::from_slice(&v)
    }

    fn hc(&mut self, prefix: &str, inject: bool) -> Result<HcWeights> {
        let a = self.arch;
        let rows = a.hc_low_rank + if inject { a.hc_count } else { 0 };
        Ok(HcWeights {
            norm: self.vec(&format!("{prefix}.norm.weight"), a.hc_dim())?,
            down: self.linear(&format!("{prefix}.{}", if inject { "down_inject" } else { "down" }), rows, a.hc_dim())?,
            up: self.linear(&format!("{prefix}.up"), a.hc_dim(), a.hc_low_rank)?,
            has_inject: inject,
        })
    }

    fn moe(&mut self, p: &str) -> Result<MoeWeights> {
        let a = self.arch;
        let (d, e, i, is) = (a.hidden_size, a.num_experts, a.moe_intermediate, a.shared_intermediate);
        Ok(MoeWeights {
            router: self.linear(&format!("{p}.mlp.router"), e, d)?,
            gate_up: self.experts(&format!("{p}.mlp.experts.gate_up"), e, 2 * i, d)?,
            down: self.experts(&format!("{p}.mlp.experts.down"), e, d, i)?,
            shared_gate_up: self.linear(&format!("{p}.mlp.shared.gate_up"), 2 * is, d)?,
            shared_down: self.linear(&format!("{p}.mlp.shared.down"), d, is)?,
            shared_gate: self.linear(&format!("{p}.mlp.shared_gate"), 1, d)?,
        })
    }

    fn attn(&mut self, p: &str) -> Result<AttnWeights> {
        let a = self.arch;
        let d = a.hidden_size;
        Ok(AttnWeights {
            q_proj: self.linear(&format!("{p}.self_attn.q_proj"), a.q_proj_dim(), d)?,
            kv_proj: self.linear(&format!("{p}.self_attn.kv_proj"), 2 * a.kv_dim(), d)?,
            o_proj: self.linear(&format!("{p}.self_attn.o_proj"), d, a.attn_out_dim())?,
            q_norm: self.vec(&format!("{p}.self_attn.q_norm.weight"), a.head_dim)?,
            k_norm: self.vec(&format!("{p}.self_attn.k_norm.weight"), a.head_dim)?,
            idx_qk: self.linear(&format!("{p}.self_attn.indexer.qk_proj"), a.indexer_qk_dim(), d)?,
            idx_q_norm: self.vec(&format!("{p}.self_attn.indexer.q_norm.weight"), a.indexer_head_dim)?,
            idx_k_norm: self.vec(&format!("{p}.self_attn.indexer.k_norm.weight"), a.indexer_head_dim)?,
        })
    }

    fn gdn(&mut self, p: &str) -> Result<GdnWeights> {
        let a = self.arch;
        let d = a.hidden_size;
        Ok(GdnWeights {
            in_qkvz: self.linear(&format!("{p}.linear_attn.in_qkvz"), a.gdn_conv_dim() + a.gdn_value_dim(), d)?,
            in_ba: self.linear(&format!("{p}.linear_attn.in_ba"), 2 * a.linear_v_heads, d)?,
            conv1d: self.vec(&format!("{p}.linear_attn.conv1d.weight"), a.gdn_conv_dim() * a.conv_kernel)?,
            a_log: self.vec(&format!("{p}.linear_attn.A_log.weight"), a.linear_v_heads)?,
            dt_bias: self.vec(&format!("{p}.linear_attn.dt_bias.weight"), a.linear_v_heads)?,
            norm: self.vec(&format!("{p}.linear_attn.norm.weight"), a.linear_v_dim)?,
            out_proj: self.linear(&format!("{p}.linear_attn.out_proj"), d, a.gdn_value_dim())?,
        })
    }

    fn ple(&mut self, p: &str) -> Result<PleWeights> {
        let a = self.arch;
        let ple = a.ple.as_ref().context("PLE layer without PLE geometry")?;
        let e = ple.embed_dim();
        Ok(PleWeights {
            key_proj: self.linear(&format!("{p}.ple.key_proj"), a.hc_dim(), e)?,
            value_proj: self.linear(&format!("{p}.ple.value_proj"), a.hidden_size, e)?,
            norm_key: self.vec(&format!("{p}.ple.norm_key.weight"), a.hc_dim())?,
            norm_query: self.vec(&format!("{p}.ple.norm_query.weight"), a.hc_dim())?,
            norm_conv: self.vec(&format!("{p}.ple.norm_conv.weight"), a.hc_dim())?,
            conv1d: self.vec(&format!("{p}.ple.conv1d.weight"), a.hc_dim() * ple.conv_kernel)?,
        })
    }

    fn layer(&mut self, p: &str, kind: LayerKind, ple: bool) -> Result<LayerWeights> {
        Ok(LayerWeights {
            attn_hc: self.hc(&format!("{p}.attn_hc"), true)?,
            mlp_hc: self.hc(&format!("{p}.mlp_hc"), true)?,
            mixer: match kind {
                LayerKind::Linear => Mixer::Gdn(self.gdn(p)?),
                LayerKind::Full => Mixer::Attn(self.attn(p)?),
            },
            moe: self.moe(p)?,
            ple: if ple { Some(self.ple(p)?) } else { None },
        })
    }

    fn loop_vec(&mut self, name: &str, len: usize) -> Result<DeviceVec> {
        let v = self.b.loop_f32(name)?;
        ensure!(v.len() == len, "loop module {name}: expected {len} values, got {}", v.len());
        self.bytes += len * 4;
        DeviceVec::from_slice(&v)
    }

    fn loop_scalar(&self, name: &str) -> Result<f32> {
        let v = self.b.loop_f32(name)?;
        ensure!(v.len() == 1, "loop module {name} must be a scalar");
        Ok(v[0])
    }
}

/// Dequantise a (possibly row-sliced) linear to FP32 on the device and square it element-wise.
fn squared_f32(src: &DeviceLinear, stream: &Stream) -> Result<DeviceLinear> {
    let out = DeviceBuffer::alloc(src.n * src.k * 4)?;
    unsafe {
        kcheck(ffi::zf_dequant_weight(src.zf(), out.as_ptr(), stream.raw()), "zf_dequant_weight")?;
        kcheck(ffi::zf_square(out.as_ptr(), (src.n * src.k) as i64, out.as_ptr(), stream.raw()), "zf_square")?;
    }
    Ok(DeviceLinear { data: out, scales: None, qtype: ffi::ZF_Q_F32, experts: None, n: src.n, k: src.k })
}

fn sigmoid_gates(theta: &[f32], s: f32, stream: &Stream) -> Result<DeviceVec> {
    let raw = DeviceVec::from_slice(theta)?;
    let out = DeviceVec::from_slice(&vec![0.0f32; theta.len()])?;
    unsafe { kcheck(ffi::zf_sigmoid_scale(raw.ptr(), theta.len() as i64, s, out.mut_ptr(), stream.raw()), "zf_sigmoid_scale")? };
    stream.synchronize()?;
    Ok(out)
}

impl ModelWeights {
    pub fn load(b: &Bundle, stream: &Stream) -> Result<Self> {
        let arch = b.arch();
        let mut ld = Loader { b, arch, bytes: 0 };
        let d = arch.hidden_size;

        let embed_view = b.tensor("embed_tokens.weight")?;
        ensure!(embed_view.shape == [arch.vocab_size, d], "embed_tokens.weight must be [{}, {d}]", arch.vocab_size);
        ensure!(matches!(embed_view.dtype, super::bundle::TensorDtype::BF16), "embed_tokens.weight must be BF16");
        let embed = DeviceBuffer::from_slice(embed_view.bytes)?;
        ld.bytes += embed.bytes();
        let lm_head = ld.linear("lm_head", arch.vocab_size, d)?;
        let head = ld.hc("hc_head", false)?;

        let mut layers = Vec::with_capacity(arch.num_layers());
        for i in 0..arch.num_layers() {
            layers.push(ld.layer(&format!("layers.{i}"), arch.kind(i), arch.is_ple_layer(i))?);
        }

        let mtp = if arch.mtp_layers > 0 {
            Some(MtpWeights {
                fc_embedding: ld.linear("mtp.fc_embedding", d, d)?,
                fc_hidden: ld.linear("mtp.fc_hidden", d, d)?,
                norm_embedding: ld.vec("mtp.pre_fc_norm_embedding.weight", d)?,
                norm_hidden: ld.vec("mtp.pre_fc_norm_hidden.weight", arch.hc_dim())?,
                head: ld.hc("mtp.hc_head", false)?,
                layer: ld.layer("mtp.layer", LayerKind::Full, false)?,
            })
        } else {
            None
        };

        let loop_w = match &b.loop_cfg {
            Some(lp) if lp.mode == LoopMode::GatedWorkspace => None,
            Some(lp) if b.has_loop_modules() => Some(load_loop(&mut ld, lp, &layers, stream)?),
            Some(_) => bail!("bundle has a loop_config but no hua35b_loop_modules sidecar"),
            None => None,
        };
        let workspace = b.workspace.as_ref().map(super::workspace::WorkspaceWeights::load).transpose()?;
        ld.bytes += workspace.as_ref().map_or(0, |w| w.bytes);

        let overrefusal = match b.overrefusal()? {
            Some((dirs, strength)) => {
                ensure!(dirs.len() == arch.num_layers() * d && strength.len() == arch.num_layers(), "overrefusal sidecar shape mismatch");
                ld.bytes += dirs.len() * 4;
                Some(OverrefusalWeights { directions: DeviceVec::from_slice(&dirs)?, strength })
            }
            None => None,
        };
        stream.synchronize()?;
        Ok(Self { embed, lm_head, head, layers, mtp, loop_w, workspace, overrefusal, bytes: ld.bytes })
    }
}

fn load_loop(ld: &mut Loader<'_>, lp: &LoopConfig, layers: &[LayerWeights], stream: &Stream) -> Result<LoopWeights> {
    let arch = ld.arch;
    let d = arch.hidden_size;
    let n_core = lp.core_len();

    let theta_view = ld.b.loop_tensor("uploop.theta_attn")?;
    ensure!(
        theta_view.shape.len() == 3 && theta_view.shape[0] == n_core && theta_view.shape[2] == d,
        "uploop.theta_attn must be [{n_core}, extra_r, {d}], got {:?}",
        theta_view.shape
    );
    let extra_r = theta_view.shape[1];
    ensure!(extra_r >= 1, "uploop.theta_attn has no rounds");
    let s = ld.b.loop_f32("uploop.logit_scale").ok().and_then(|v| v.first().copied()).unwrap_or(lp.logit_scale);
    let gate_attn = sigmoid_gates(&ld.b.loop_f32("uploop.theta_attn")?, s, stream)?;
    let gate_mlp = sigmoid_gates(&ld.b.loop_f32("uploop.theta_mlp")?, s, stream)?;
    ensure!(gate_mlp.len == gate_attn.len, "uploop.theta_mlp shape differs from theta_attn");
    ld.bytes += 2 * gate_attn.len * 4;

    let (m, c) = (lp.cram_slots, lp.cram_classes);
    let k_raw = ld.b.loop_f32("cram.K_raw")?;
    ensure!(k_raw.len() == m * c * m * c, "cram.K_raw must be [{0}, {0}]", m * c);
    let k_eff = crate::model::wsp::k_eff_from_raw(&k_raw, m, c);
    let out_proj_w = ld.b.loop_f32("cram.out_proj_w")?;
    ensure!(out_proj_w.len() == d * d, "cram.out_proj_w must be [{d}, {d}]");
    let cram = CramWeights {
        m,
        c,
        slot_q: ld.loop_vec("cram.slot_queries", m * d)?,
        obs_w: ld.loop_vec("cram.obs_to_logits_w", c * d)?,
        obs_b: ld.loop_vec("cram.obs_to_logits_b", c)?,
        bias: ld.loop_vec("cram.B", m * c)?,
        k_eff: DeviceVec::from_slice(&k_eff)?,
        proto: ld.loop_vec("cram.class_prototypes", m * c * d)?,
        out_proj: DeviceLinear::from_f32(&out_proj_w, d, d)?,
        out_norm_w: ld.loop_vec("cram.out_norm_w", d)?,
        out_norm_b: ld.loop_vec("cram.out_norm_b", d)?,
        residual_scale: ld.loop_scalar("cram.residual_scale")?,
    };
    ld.bytes += (k_eff.len() + out_proj_w.len()) * 4;

    let h1 = lp.energy_hidden;
    let h2 = h1 / 2;
    let energy = EnergyWeights {
        pq_w: ld.loop_vec("energy_head.pool_query_w", d)?,
        pq_b: ld.loop_scalar("energy_head.pool_query_b")?,
        ln_w: ld.loop_vec("energy_head.ln_w", 2 * d)?,
        ln_b: ld.loop_vec("energy_head.ln_b", 2 * d)?,
        fc1_w: ld.loop_vec("energy_head.fc1_w", h1 * 2 * d)?,
        fc1_b: ld.loop_vec("energy_head.fc1_b", h1)?,
        fc2_w: ld.loop_vec("energy_head.fc2_w", h2 * h1)?,
        fc2_b: ld.loop_vec("energy_head.fc2_b", h2)?,
        fc3_w: ld.loop_vec("energy_head.fc3_w", h2)?,
        fc3_b: ld.loop_scalar("energy_head.fc3_b")?,
        h1,
        h2,
    };

    let halt = if ld.b.loop_tensor("halt_router.full_w").is_ok() {
        let re = ld.b.loop_tensor("halt_router.round_emb")?;
        ensure!(re.shape.len() == 2, "halt_router.round_emb must be 2-D");
        let (n_rounds, emb_dim) = (re.shape[0], re.shape[1]);
        Some(HaltWeights {
            layer_emb: ld.loop_vec("halt_router.layer_emb", n_core * emb_dim)?,
            round_emb: ld.loop_vec("halt_router.round_emb", n_rounds * emb_dim)?,
            n_rounds,
            emb_dim,
            full_w: ld.loop_vec("halt_router.full_w", d + 2 * emb_dim + 3)?,
            full_b: ld.loop_scalar("halt_router.full_b")?,
        })
    } else {
        None
    };

    let attn_res = if lp.mode == LoopMode::Block {
        let q = ld.b.loop_tensor("loop_attn_res.loop_queries").context("block loop mode needs loop_attn_res.* tensors")?;
        ensure!(q.shape.len() == 3 && q.shape[1] == arch.hc_count && q.shape[2] == d, "loop_attn_res.loop_queries must be [L, hc, D]");
        let max_loops = q.shape[0];
        let hc = arch.hc_count;
        let ldb = ld.b.loop_f32("loop_attn_res.loop_depth_bias")?;
        ensure!(ldb.len() == max_loops * (max_loops + 1) * hc, "loop_attn_res.loop_depth_bias must be [L, L+1, hc]");
        let cdb = ld.b.loop_f32("loop_attn_res.coda_depth_bias")?;
        ensure!(cdb.len() == (max_loops + 1) * hc, "loop_attn_res.coda_depth_bias must be [L+1, hc]");
        ensure!(lp.max_loops <= max_loops, "block loop provisions {} passes but loop_attn_res holds {max_loops}", lp.max_loops);
        Some(AttnResWeights {
            norm_w: ld.loop_vec("loop_attn_res.depth_norm_w", d)?,
            norm_b: ld.loop_vec("loop_attn_res.depth_norm_b", d)?,
            loop_queries: ld.loop_vec("loop_attn_res.loop_queries", max_loops * hc * d)?,
            loop_depth_bias: ldb,
            coda_query: ld.loop_vec("loop_attn_res.coda_query", hc * d)?,
            coda_depth_bias: cdb,
            max_loops,
        })
    } else {
        None
    };

    // ProbFormer probe: last core layer's MLP mixer gamma + its shared expert.
    let probe_layer = &layers[lp.core_end - 1];
    let norm_all = ld.b.f32_vec(&format!("layers.{}.mlp_hc.norm.weight", lp.core_end - 1))?;
    let is = arch.shared_intermediate;
    let gate_up_f32 = dequant_host_rows(&probe_layer.moe.shared_gate_up, stream)?;
    let gate = DeviceLinear::from_f32(&gate_up_f32[..is * d], is, d)?;
    let up = DeviceLinear::from_f32(&gate_up_f32[is * d..], is, d)?;
    let down = DeviceLinear::from_f32(&dequant_host_rows(&probe_layer.moe.shared_down, stream)?, d, is)?;
    let probe = ProbeWeights {
        norm_w: DeviceVec::from_slice(&norm_all[..d])?,
        gate_sq: squared_f32(&gate, stream)?,
        up_sq: squared_f32(&up, stream)?,
        down_sq: squared_f32(&down, stream)?,
        gate,
        up,
        down,
    };
    ld.bytes += 6 * is * d * 4;
    stream.synchronize()?;
    Ok(LoopWeights { gate_attn, gate_mlp, extra_r, cram, energy, halt, attn_res, probe })
}

/// Dequantise a device linear to host FP32 (load-time only).
fn dequant_host_rows(w: &DeviceLinear, stream: &Stream) -> Result<Vec<f32>> {
    let out = DeviceBuffer::alloc(w.n * w.k * 4)?;
    unsafe { kcheck(ffi::zf_dequant_weight(w.zf(), out.as_ptr(), stream.raw()), "zf_dequant_weight")? };
    stream.synchronize()?;
    let mut host = vec![0.0f32; w.n * w.k];
    out.copy_to_host_sync(0, &mut host)?;
    Ok(host)
}
