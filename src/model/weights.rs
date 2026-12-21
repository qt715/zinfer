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

/// One GPU-resident BF16 low-rank delta branch attached to a dense `DeviceLinear` projection:
/// `y[:, row_offset..row_offset+b.n] += scale * ((x @ a^T) @ b^T)`.
pub struct LoraBranchGpu {
    pub row_offset: usize,
    /// BF16 `[rank, in_dim]`.
    pub a: DeviceBuffer,
    /// BF16 `[out_dim, rank]`.
    pub b: DeviceBuffer,
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub scale: f32,
    pub is_zero: bool,
}

impl LoraBranchGpu {
    pub fn bytes(&self) -> usize {
        self.a.bytes() + self.b.bytes()
    }
}

/// One `[n, k]` linear (or a stack of `experts` of them) in any `ZfQType`.
pub struct DeviceLinear {
    data: DeviceBuffer,
    scales: Option<DeviceBuffer>,
    scale2: Option<DeviceBuffer>,
    /// Tiny CPU copy of `scale2` (<= 2 KiB per expert stack) retained ONLY for host-mapped
    /// offloaded experts so Copy-Engine DMA staging packs active `scale2` entries with zero D2H.
    host_scale2: Option<Vec<f32>>,
    pub qtype: i32,
    pub experts: Option<usize>,
    pub n: usize,
    pub k: usize,
    /// Optional fused BF16 DoRA/LoRA delta branches (ONLY attached to the 250 dense linears;
    /// NEVER attached to NVFP4 routed experts).
    pub delta: Option<Box<Vec<LoraBranchGpu>>>,
}

impl DeviceLinear {
    pub fn upload(view: &LinearView<'_>) -> Result<Self> {
        let scales = view.scales.map(DeviceBuffer::from_slice).transpose()?;
        let scale2 = view.scale2.map(DeviceBuffer::from_slice).transpose()?;
        Ok(Self {
            data: DeviceBuffer::from_slice(view.data)?,
            scales,
            scale2,
            host_scale2: None,
            qtype: view.kind.qtype(),
            experts: view.experts,
            n: view.n,
            k: view.k,
            delta: None,
        })
    }

    /// Allocate `data` and `scales` in page-locked zero-copy host RAM (`0` GPU VRAM, accessible
    /// both for Copy-Engine H2D DMA staging via `host_ptr()` and as a zero-copy fallback).
    /// `scale2` is tiny (<= 2 KiB per expert stack) so it stays GPU-resident with a host mirror.
    pub fn upload_host_mapped(view: &LinearView<'_>) -> Result<Self> {
        let scales = view.scales.map(DeviceBuffer::from_slice_host_mapped).transpose()?;
        let scale2 = view.scale2.map(DeviceBuffer::from_slice).transpose()?;
        let host_scale2 = view.scale2.map(|bytes| {
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<f32>>()
        });
        Ok(Self {
            data: DeviceBuffer::from_slice_host_mapped(view.data)?,
            scales,
            scale2,
            host_scale2,
            qtype: view.kind.qtype(),
            experts: view.experts,
            n: view.n,
            k: view.k,
            delta: None,
        })
    }

    /// Dense FP32 `[n, k]` from host values (loop-module projections).
    pub fn from_f32(values: &[f32], n: usize, k: usize) -> Result<Self> {
        ensure!(values.len() == n * k, "dense f32 linear expects {} values, got {}", n * k, values.len());
        Ok(Self { data: DeviceBuffer::from_slice(values)?, scales: None, scale2: None, host_scale2: None, qtype: ffi::ZF_Q_F32, experts: None, n, k, delta: None })
    }

    /// Dense BF16 `[n, k]` uploaded verbatim from raw safetensors bytes (2 bytes/elem).
    pub fn from_bf16_bytes(bytes: &[u8], n: usize, k: usize) -> Result<Self> {
        ensure!(bytes.len() == n * k * 2, "bf16 linear expects {} bytes, got {}", n * k * 2, bytes.len());
        Ok(Self { data: DeviceBuffer::from_slice(bytes)?, scales: None, scale2: None, host_scale2: None, qtype: ffi::ZF_Q_BF16, experts: None, n, k, delta: None })
    }

    /// Attach a validated BF16 delta branch to this dense linear (refuses routed expert stacks).
    pub fn push_delta(&mut self, br: LoraBranchGpu) -> Result<()> {
        ensure!(self.experts.is_none(), "refusing to attach DoRA delta onto an expert stack");
        ensure!(br.in_dim == self.k && br.row_offset + br.out_dim <= self.n, "DoRA branch shape exceeds target DeviceLinear");
        self.delta.get_or_insert_with(|| Box::new(Vec::new())).push(br);
        Ok(())
    }

    /// On-load GPU symmetric group-128 W4 quantization of a BF16 linear or expert stack.
    pub fn quantize_bf16_to_w4g128(&self, stream: &Stream) -> Result<Self> {
        ensure!(self.qtype == ffi::ZF_Q_BF16, "quantize_bf16_to_w4g128 requires BF16 source");
        ensure!(self.k % 128 == 0, "quantize_bf16_to_w4g128 requires k % 128 == 0, got {}", self.k);
        let total_rows = self.experts.unwrap_or(1) * self.n;
        let q_bytes = total_rows * (self.k / 2);
        let s_bytes = total_rows * (self.k / 128) * 2;
        let data = DeviceBuffer::alloc(q_bytes)?;
        let scales = DeviceBuffer::alloc(s_bytes)?;
        kcheck(
            unsafe {
                ffi::zf_quantize_bf16_to_w4g128(
                    self.data.as_ptr(),
                    total_rows as i32,
                    self.k as i32,
                    data.as_ptr(),
                    scales.as_ptr(),
                    stream.raw(),
                )
            },
            "zf_quantize_bf16_to_w4g128",
        )?;
        Ok(Self {
            data,
            scales: Some(scales),
            scale2: None,
            host_scale2: None,
            qtype: ffi::ZF_Q_W4G128,
            experts: self.experts,
            n: self.n,
            k: self.k,
            delta: None,
        })
    }

    /// Mission #34: On-load GPU ModelOpt NVFP4_G16 (FP4 E2M1 + per-16 FP8 E4M3 + per-segment FP32
    /// scale2) quantization of a BF16 linear or expert stack (used for `mtp.layer` MoE experts on
    /// Blackwell so MTP drafts execute on native PDL NVFP4 MoE kernels instead of legacy W4G128).
    pub fn quantize_bf16_to_nvfp4_g16(&self, split_half: bool, stream: &Stream) -> Result<Self> {
        ensure!(self.qtype == ffi::ZF_Q_BF16, "quantize_bf16_to_nvfp4_g16 requires BF16 source");
        ensure!(self.k % 16 == 0, "quantize_bf16_to_nvfp4_g16 requires k % 16 == 0, got {}", self.k);
        ensure!(!split_half || self.n % 2 == 0, "quantize_bf16_to_nvfp4_g16 split_half requires even n, got {}", self.n);
        let n_experts = self.experts.unwrap_or(1);
        let total_rows = n_experts * self.n;
        let q_bytes = total_rows * (self.k / 2);
        let s_bytes = total_rows * (self.k / 16);
        let n_segments = if split_half { n_experts * 2 } else { n_experts };
        let data = DeviceBuffer::alloc(q_bytes)?;
        let scales = DeviceBuffer::alloc(s_bytes)?;
        let scale2 = DeviceBuffer::alloc(n_segments * 4)?;
        kcheck(
            unsafe {
                ffi::zf_quantize_bf16_to_nvfp4_g16(
                    self.data.as_ptr(),
                    n_experts as i32,
                    self.n as i32,
                    self.k as i32,
                    i32::from(split_half),
                    data.as_ptr(),
                    scales.as_ptr(),
                    scale2.as_ptr(),
                    stream.raw(),
                )
            },
            "zf_quantize_bf16_to_nvfp4_g16",
        )?;
        Ok(Self {
            data,
            scales: Some(scales),
            scale2: Some(scale2),
            host_scale2: None,
            qtype: ffi::ZF_Q_NVFP4_G16,
            experts: self.experts,
            n: self.n,
            k: self.k,
            delta: None,
        })
    }

    /// Copy `[0..prefix_cap)` + `[tail_start..tail_start+tail_len)` rows of a BF16 linear into a
    /// compact GPU BF16 matrix for pruned speculative draft logits (keeps common tokens + special tokens).
    pub fn slice_bf16_with_tail(&self, prefix_cap: usize, tail_start: usize, tail_len: usize, stream: &Stream) -> Result<Self> {
        ensure!(self.qtype == ffi::ZF_Q_BF16 && self.experts.is_none(), "slice_bf16_with_tail requires plain BF16 linear");
        ensure!(prefix_cap <= self.n && tail_start + tail_len <= self.n && prefix_cap <= tail_start, "invalid draft vocab slice");
        let new_n = prefix_cap + tail_len;
        let row_bytes = self.k * 2;
        let data = DeviceBuffer::alloc(new_n * row_bytes)?;
        unsafe {
            stream.d2d(data.ptr(), self.data.ptr(), prefix_cap * row_bytes)?;
            if tail_len > 0 {
                stream.d2d(
                    (data.ptr() as *mut u8).add(prefix_cap * row_bytes) as *mut _,
                    (self.data.ptr() as *const u8).add(tail_start * row_bytes) as *const _,
                    tail_len * row_bytes,
                )?;
            }
        }
        Ok(Self { data, scales: None, scale2: None, host_scale2: None, qtype: ffi::ZF_Q_BF16, experts: None, n: new_n, k: self.k, delta: None })
    }

    /// Copy `[0..prefix_cap)` + `[tail_start..tail_start+tail_len)` rows of a W4G128 linear for pruned draft logits.
    pub fn slice_w4g128_with_tail(&self, prefix_cap: usize, tail_start: usize, tail_len: usize, stream: &Stream) -> Result<Self> {
        ensure!(self.qtype == ffi::ZF_Q_W4G128 && self.experts.is_none(), "slice_w4g128_with_tail requires plain W4G128 linear");
        ensure!(prefix_cap <= self.n && tail_start + tail_len <= self.n && prefix_cap <= tail_start, "invalid draft vocab slice");
        let new_n = prefix_cap + tail_len;
        let q_row = self.k / 2;
        let s_row = (self.k / 128) * 2;
        let data = DeviceBuffer::alloc(new_n * q_row)?;
        let scales = DeviceBuffer::alloc(new_n * s_row)?;
        let src_s = self.scales.as_ref().expect("W4G128 scales");
        unsafe {
            stream.d2d(data.ptr(), self.data.ptr(), prefix_cap * q_row)?;
            stream.d2d(scales.ptr(), src_s.ptr(), prefix_cap * s_row)?;
            if tail_len > 0 {
                stream.d2d(
                    (data.ptr() as *mut u8).add(prefix_cap * q_row) as *mut _,
                    (self.data.ptr() as *const u8).add(tail_start * q_row) as *const _,
                    tail_len * q_row,
                )?;
                stream.d2d(
                    (scales.ptr() as *mut u8).add(prefix_cap * s_row) as *mut _,
                    (src_s.ptr() as *const u8).add(tail_start * s_row) as *const _,
                    tail_len * s_row,
                )?;
            }
        }
        Ok(Self { data, scales: Some(scales), scale2: None, host_scale2: None, qtype: ffi::ZF_Q_W4G128, experts: None, n: new_n, k: self.k, delta: None })
    }

    /// Copy `[0..prefix_cap)` + `[tail_start..tail_start+tail_len)` rows of a rowwise FP8 linear
    /// (`data`: `u8[n, k]`, `scales`: `f32[n]`) for pruned speculative draft logits.
    pub fn slice_fp8_with_tail(&self, prefix_cap: usize, tail_start: usize, tail_len: usize, stream: &Stream) -> Result<Self> {
        ensure!(self.qtype == ffi::ZF_Q_FP8 && self.scales.is_some() && self.experts.is_none(), "slice_fp8_with_tail requires plain rowwise FP8 linear");
        ensure!(prefix_cap <= self.n && tail_start + tail_len <= self.n && prefix_cap <= tail_start, "invalid draft vocab slice");
        let new_n = prefix_cap + tail_len;
        let row_bytes = self.k;
        let data = DeviceBuffer::alloc(new_n * row_bytes)?;
        let scales = DeviceBuffer::alloc(new_n * 4)?;
        let src_s = self.scales.as_ref().expect("FP8 scales");
        unsafe {
            stream.d2d(data.ptr(), self.data.ptr(), prefix_cap * row_bytes)?;
            stream.d2d(scales.ptr(), src_s.ptr(), prefix_cap * 4)?;
            if tail_len > 0 {
                stream.d2d(
                    (data.ptr() as *mut u8).add(prefix_cap * row_bytes) as *mut _,
                    (self.data.ptr() as *const u8).add(tail_start * row_bytes) as *const _,
                    tail_len * row_bytes,
                )?;
                stream.d2d(
                    (scales.ptr() as *mut u8).add(prefix_cap * 4) as *mut _,
                    (src_s.ptr() as *const u8).add(tail_start * 4) as *const _,
                    tail_len * 4,
                )?;
            }
        }
        Ok(Self { data, scales: Some(scales), scale2: None, host_scale2: None, qtype: ffi::ZF_Q_FP8, experts: None, n: new_n, k: self.k, delta: None })
    }

    /// On-load GPU per-row FP8 E4M3 quantization of a plain BF16 dense linear (`scales` = `float[n]`).
    pub fn quantize_bf16_to_fp8(&self, stream: &Stream) -> Result<Self> {
        ensure!(self.qtype == ffi::ZF_Q_BF16 && self.experts.is_none(), "quantize_bf16_to_fp8 requires plain BF16 linear");
        let data = DeviceBuffer::alloc(self.n * self.k)?;
        let scales = DeviceBuffer::alloc(self.n * 4)?;
        kcheck(
            unsafe {
                ffi::zf_quantize_bf16_to_fp8_rowwise(
                    self.data.as_ptr(),
                    self.n as i32,
                    self.k as i32,
                    data.as_ptr(),
                    scales.as_ptr(),
                    stream.raw(),
                )
            },
            "zf_quantize_bf16_to_fp8_rowwise",
        )?;
        Ok(Self { data, scales: Some(scales), scale2: None, host_scale2: None, qtype: ffi::ZF_Q_FP8, experts: None, n: self.n, k: self.k, delta: None })
    }

    /// On-load GPU per-row FP8 E4M3 quantization with zero-padded tail rows up to `padded_n`
    /// (16-aligned for cuBLASLt FP8 GEMM on matrices such as `hc.down` where active rows = 260 -> 272).
    /// Only rows `0..self.n` are quantized; rows `self.n..padded_n` stay exact 0.0 in both data and scales.
    pub fn quantize_bf16_to_fp8_padded(&self, padded_n: usize, stream: &Stream) -> Result<Self> {
        ensure!(
            self.qtype == ffi::ZF_Q_BF16 && self.experts.is_none() && padded_n >= self.n && padded_n % 16 == 0,
            "quantize_bf16_to_fp8_padded requires plain BF16 linear and 16-aligned padded_n >= n"
        );
        if padded_n == self.n {
            return self.quantize_bf16_to_fp8(stream);
        }
        let data = DeviceBuffer::zeroed(padded_n * self.k, stream)?;
        let scales = DeviceBuffer::zeroed(padded_n * 4, stream)?;
        kcheck(
            unsafe {
                ffi::zf_quantize_bf16_to_fp8_rowwise(
                    self.data.as_ptr(),
                    self.n as i32,
                    self.k as i32,
                    data.as_ptr(),
                    scales.as_ptr(),
                    stream.raw(),
                )
            },
            "zf_quantize_bf16_to_fp8_rowwise",
        )?;
        Ok(Self { data, scales: Some(scales), scale2: None, host_scale2: None, qtype: ffi::ZF_Q_FP8, experts: None, n: padded_n, k: self.k, delta: None })
    }

    /// On-load GPU Blackwell NVFP4 (E2M1 + swizzled VEC16_UE4M3 + d_alpha tail) quantization of a BF16 linear.
    pub fn quantize_bf16_to_nvfp4(&self, stream: &Stream) -> Result<Self> {
        ensure!(
            self.qtype == ffi::ZF_Q_BF16 && self.experts.is_none() && self.n % 16 == 0 && self.k % 64 == 0,
            "quantize_bf16_to_nvfp4 requires plain BF16 linear with n%16==0, k%64==0"
        );
        let data = DeviceBuffer::alloc(self.n * (self.k / 2))?;
        let sf_bytes = unsafe { ffi::zf_nvfp4_scales_bytes(self.n as i32, self.k as i32) };
        let scales = DeviceBuffer::alloc(sf_bytes)?;
        kcheck(
            unsafe {
                ffi::zf_quantize_bf16_to_nvfp4(
                    self.data.as_ptr(),
                    self.n as i32,
                    self.k as i32,
                    data.as_ptr(),
                    scales.as_ptr(),
                    stream.raw(),
                )
            },
            "zf_quantize_bf16_to_nvfp4",
        )?;
        Ok(Self { data, scales: Some(scales), scale2: None, host_scale2: None, qtype: ffi::ZF_Q_NVFP4, experts: None, n: self.n, k: self.k, delta: None })
    }

    /// On-load GPU Blackwell NVFP4 (E2M1 + swizzled VEC16_UE4M3 + d_alpha tail) quantization of a rowwise FP8 linear.
    pub fn quantize_fp8_to_nvfp4(&self, stream: &Stream) -> Result<Self> {
        ensure!(
            self.qtype == ffi::ZF_Q_FP8 && self.scales.is_some() && self.experts.is_none() && self.n % 16 == 0 && self.k % 64 == 0,
            "quantize_fp8_to_nvfp4 requires plain rowwise FP8 linear with n%16==0, k%64==0"
        );
        let data = DeviceBuffer::alloc(self.n * (self.k / 2))?;
        let sf_bytes = unsafe { ffi::zf_nvfp4_scales_bytes(self.n as i32, self.k as i32) };
        let scales = DeviceBuffer::alloc(sf_bytes)?;
        let src_scales = self.scales.as_ref().unwrap();
        kcheck(
            unsafe {
                ffi::zf_quantize_fp8_to_nvfp4(
                    self.data.as_ptr(),
                    src_scales.as_ptr(),
                    self.n as i32,
                    self.k as i32,
                    data.as_ptr(),
                    scales.as_ptr(),
                    stream.raw(),
                )
            },
            "zf_quantize_fp8_to_nvfp4",
        )?;
        Ok(Self { data, scales: Some(scales), scale2: None, host_scale2: None, qtype: ffi::ZF_Q_NVFP4, experts: None, n: self.n, k: self.k, delta: None })
    }

    pub fn bytes(&self) -> usize {
        self.data.bytes()
            + self.scales.as_ref().map_or(0, |s| s.bytes())
            + self.scale2.as_ref().map_or(0, |s| s.bytes())
            + self.delta.as_ref().map_or(0, |v| v.iter().map(LoraBranchGpu::bytes).sum())
    }

    pub fn vram_bytes(&self) -> usize {
        self.data.vram_bytes()
            + self.scales.as_ref().map_or(0, |s| s.vram_bytes())
            + self.scale2.as_ref().map_or(0, |s| s.vram_bytes())
            + self.delta.as_ref().map_or(0, |v| v.iter().map(LoraBranchGpu::bytes).sum())
    }

    pub fn host_bytes(&self) -> usize {
        self.data.host_bytes()
            + self.scales.as_ref().map_or(0, |s| s.host_bytes())
            + self.scale2.as_ref().map_or(0, |s| s.host_bytes())
    }

    pub fn is_host_mapped(&self) -> bool {
        self.data.is_host_mapped()
    }

    /// Pinned host pointer to `data` (non-null iff `is_host_mapped()`).
    #[inline]
    pub fn data_host_ptr(&self) -> *const std::ffi::c_void {
        self.data.host_ptr().cast_const()
    }

    /// Pinned host pointer to `scales` (non-null iff `scales` is present and host-mapped).
    #[inline]
    pub fn scales_host_ptr(&self) -> *const std::ffi::c_void {
        self.scales.as_ref().map_or(ptr::null(), |s| s.host_ptr().cast_const())
    }

    /// Byte stride of one expert slice inside `data` (0 for non-expert linears).
    #[inline]
    pub fn expert_data_bytes(&self) -> usize {
        self.experts.filter(|&e| e > 0).map_or(0, |e| self.data.bytes() / e)
    }

    /// Byte stride of one expert slice inside `scales` (0 if no scales or non-expert linear).
    #[inline]
    pub fn expert_scales_bytes(&self) -> usize {
        self.experts.filter(|&e| e > 0).map_or(0, |e| self.scales.as_ref().map_or(0, |s| s.bytes() / e))
    }

    /// Host mirror of `scale2` floats (populated for host-mapped offloaded expert stacks).
    #[inline]
    pub fn host_scale2(&self) -> Option<&[f32]> {
        self.host_scale2.as_deref()
    }

    pub fn zf(&self) -> ZfWeight {
        debug_assert!(self.experts.is_none(), "expert stack used as a plain linear");
        ZfWeight {
            data: self.data.ptr(),
            scales: self.scales.as_ref().map_or(ptr::null(), |s| s.ptr()),
            scale2: self.scale2.as_ref().map_or(ptr::null(), |s| s.as_ptr::<f32>() as *const f32),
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
            scale2: self.scale2.as_ref().map_or(ptr::null(), |s| s.as_ptr::<f32>() as *const f32),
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

/// 16-aligned row count for FP8 `hc.down` (e.g. `260 -> 272` when `inject=true`, `256 -> 256` when `inject=false`).
#[inline]
pub const fn hc_down_padded_rows(rows: usize) -> usize {
    rows.div_ceil(16) * 16
}

/// Hyper-connection GatedResidual mixer (`attn_hc` / `mlp_hc`, with inject rows) or the final head mixer.
pub struct HcWeights {
    pub norm: DeviceVec,
    /// `[low_rank (+ hc inject rows), hc*D]` (row-padded to 16-alignment when `ZINFER_FP8_HC=1`).
    pub down: DeviceLinear,
    /// Active unpadded row count of `down` (`hc_low_rank + (hc_count if has_inject else 0)`).
    pub down_active_rows: usize,
    pub up: DeviceLinear,
    /// Pre-transposed BF16 `[low_rank, hc*D]` for coalesced fused `zf_hc_up_mix_t`.
    pub up_t: Option<DeviceBuffer>,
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
    /// BF16 or W4G128 `[V, D]`.
    pub embed: DeviceLinear,
    pub lm_head: DeviceLinear,
    /// Optional W4G128 (optionally vocab-pruned) copy of `lm_head` for small-batch speculative drafts.
    pub draft_lm_head: Option<DeviceLinear>,
    /// Optional vocab-pruned BF16 copy of `lm_head` for multi-stream cuBLAS speculative drafts.
    pub draft_lm_head_bf16: Option<DeviceLinear>,
    /// Effective draft vocabulary size (`lm_head.n` when unpruned; `draft_prefix_cap + tail` when pruned).
    pub draft_vocab: usize,
    pub draft_prefix_cap: usize,
    pub draft_tail_start: usize,
    pub head: HcWeights,
    pub layers: Vec<LayerWeights>,
    pub mtp: Option<MtpWeights>,
    pub loop_w: Option<LoopWeights>,
    pub workspace: Option<super::workspace::WorkspaceWeights>,
    pub loopres: Option<super::loopres::LoopResWeights>,
    pub overrefusal: Option<OverrefusalWeights>,
    pub dora_delta_sha: Option<String>,
    pub dora_radix_hash: u64,
    pub dora_max_rank: usize,
    pub dora_active_branches: usize,
    pub dora_bytes: usize,
    /// GPU VRAM bytes consumed by model weights (excludes zero-copy host-mapped buffers).
    pub bytes: usize,
    /// Zero-copy pinned host RAM bytes mapped into GPU space (`0` GPU VRAM).
    pub host_mapped_bytes: usize,
    pub embed_host_mapped: bool,
    pub gpu_expert_layers: usize,
    pub host_expert_layers: usize,
    pub gpu_expert_bytes: usize,
    pub host_expert_bytes: usize,
}

/// Zero-copy pinned-host weight offload policy (`cudaHostAllocMapped`, `0` GPU VRAM for offloaded weights).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeightOffloadPolicy {
    /// Allocate `embed_tokens` in zero-copy pinned host memory (~0.95 GiB VRAM saved).
    pub embed_host_pinned: bool,
    /// Offload routed MoE expert stacks (`layers.*.mlp.experts.{gate_up,down}`) exceeding
    /// `resident_experts_gib` to zero-copy pinned host memory.
    pub expert_host_offload: bool,
    /// GPU VRAM budget (GiB) for GPU-resident routed expert layers when `expert_host_offload == true`.
    pub resident_experts_gib: f64,
    /// Whether to load `mtp.layer` weights (false on P4 recipes with `spec_mode != mtp|amtp`).
    pub load_mtp: bool,
}

impl Default for WeightOffloadPolicy {
    fn default() -> Self {
        Self {
            embed_host_pinned: false,
            expert_host_offload: false,
            resident_experts_gib: 0.0,
            load_mtp: true,
        }
    }
}

/// Deterministic CPU-verifiable per-layer residency split for routed MoE expert stacks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertResidencyPlan {
    pub layer_on_gpu: Vec<bool>,
    pub gpu_layers: usize,
    pub host_layers: usize,
    pub gpu_bytes: usize,
    pub host_bytes: usize,
    pub budget_bytes: usize,
}

impl ExpertResidencyPlan {
    /// Partition `layer_expert_bytes` greedily into GPU-resident layers fitting inside
    /// `resident_experts_gib`, offloading remaining layers to zero-copy host-mapped pinned RAM.
    /// When `expert_host_offload == false`, all layers stay GPU-resident (zero hot-path change).
    pub fn plan(layer_expert_bytes: &[usize], expert_host_offload: bool, resident_experts_gib: f64) -> Self {
        let budget_bytes = if !expert_host_offload {
            usize::MAX
        } else if !resident_experts_gib.is_finite() || resident_experts_gib <= 0.0 {
            0
        } else {
            let scaled = resident_experts_gib * (1u64 << 30) as f64;
            if scaled >= usize::MAX as f64 { usize::MAX } else { scaled.floor() as usize }
        };
        let mut layer_on_gpu = Vec::with_capacity(layer_expert_bytes.len());
        let mut gpu_layers = 0usize;
        let mut host_layers = 0usize;
        let mut gpu_bytes = 0usize;
        let mut host_bytes = 0usize;
        for &b in layer_expert_bytes {
            let on_gpu = !expert_host_offload || gpu_bytes.saturating_add(b) <= budget_bytes;
            layer_on_gpu.push(on_gpu);
            if on_gpu {
                gpu_layers += 1;
                gpu_bytes = gpu_bytes.saturating_add(b);
            } else {
                host_layers += 1;
                host_bytes = host_bytes.saturating_add(b);
            }
        }
        Self { layer_on_gpu, gpu_layers, host_layers, gpu_bytes, host_bytes, budget_bytes }
    }
}

/// Hua-35B / Qwen4-35B-A3B routed expert parameter count: `gate_proj + up_proj + down_proj`
/// (`3 * 2048 * 512 = 3,145,728` parameters per expert).
pub const HUA35B_PARAMS_PER_EXPERT: usize = 3 * 2048 * 512;
pub const HUA35B_NUM_LAYERS: usize = 40;
pub const HUA35B_EXPERTS_PER_LAYER: usize = 256;

/// Mission #61 (Research Sprint #8): Mixed-precision Hot/Cold per-expert quantization recipe.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PerExpertQuantMix {
    /// Fraction of experts per layer kept in high-precision hot format (`0.20` = top 20% hot).
    pub hot_fraction: f64,
    /// Bits per weight for hot experts (`4.50` bpw for NVFP4).
    pub hot_bpw: f64,
    /// Bits per weight for cold experts (`2.75` or `3.00` bpw under MoEQuant/HOBBIT).
    pub cold_bpw: f64,
    /// Parameters per routed expert (`3,145,728` on Hua-35B).
    pub params_per_expert: usize,
}

impl PerExpertQuantMix {
    /// Research Sprint #8 Recipe P4-1/P4-2 canonical mixed-bit profile:
    /// Hot 20% NVFP4 (`4.50 bpw`) + Cold 80% `2.75 bpw` (`3.10 bpw` mean = `11.625 GiB` total).
    pub const fn hua35b_mixed_p4() -> Self {
        Self {
            hot_fraction: 0.20,
            hot_bpw: 4.50,
            cold_bpw: 2.75,
            params_per_expert: HUA35B_PARAMS_PER_EXPERT,
        }
    }

    /// Mixed-bit conservative profile with `3.00 bpw` cold experts (`3.30 bpw` mean).
    pub const fn hua35b_mixed_3bpw() -> Self {
        Self {
            hot_fraction: 0.20,
            hot_bpw: 4.50,
            cold_bpw: 3.00,
            params_per_expert: HUA35B_PARAMS_PER_EXPERT,
        }
    }

    /// Uniform NVFP4 (`4.50 bpw` = `16.875 GiB` total on Hua-35B).
    pub const fn hua35b_nvfp4_uniform() -> Self {
        Self {
            hot_fraction: 1.0,
            hot_bpw: 4.50,
            cold_bpw: 4.50,
            params_per_expert: HUA35B_PARAMS_PER_EXPERT,
        }
    }

    #[inline]
    pub fn hot_expert_bytes(&self) -> usize {
        ((self.params_per_expert as f64) * self.hot_bpw / 8.0).ceil() as usize
    }

    #[inline]
    pub fn cold_expert_bytes(&self) -> usize {
        ((self.params_per_expert as f64) * self.cold_bpw / 8.0).ceil() as usize
    }

    #[inline]
    pub fn mean_bpw(&self) -> f64 {
        let hf = self.hot_fraction.clamp(0.0, 1.0);
        hf * self.hot_bpw + (1.0 - hf) * self.cold_bpw
    }
}

/// Mission #61 (Research Sprint #8): Pure-Rust per-expert VRAM slot cache planner with
/// shallow-favoring `Fate` weighting (`layers 0..L/3` prioritized) and mixed-bit byte accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct PerExpertSlotCachePlan {
    pub num_layers: usize,
    pub experts_per_layer: usize,
    /// Per-layer resident expert slot count `C_l in 0..=experts_per_layer`.
    pub slots_per_layer: Vec<usize>,
    /// Per-layer hot (pinned NVFP4) expert count `H_l <= C_l`.
    pub hot_slots_per_layer: Vec<usize>,
    pub total_slots: usize,
    pub total_experts: usize,
    pub resident_fraction: f64,
    pub gpu_bytes: usize,
    pub host_bytes: usize,
    pub total_model_expert_bytes: usize,
    pub budget_bytes: usize,
    pub mean_bpw: f64,
    pub is_fully_resident: bool,
}

impl PerExpertSlotCachePlan {
    /// Compute per-layer resident expert slot counts `C_l in 0..=experts_per_layer` under
    /// `vram_budget_gib` with `Fate` shallow-layer priority (`l < L/3` weighted by
    /// `shallow_weight >= 1.0`, default `1.5`).
    pub fn plan(
        num_layers: usize,
        experts_per_layer: usize,
        vram_budget_gib: f64,
        quant_mix: PerExpertQuantMix,
        shallow_weight: f64,
    ) -> Self {
        let total_experts = num_layers.saturating_mul(experts_per_layer);
        let budget_bytes = if !vram_budget_gib.is_finite() || vram_budget_gib <= 0.0 {
            0usize
        } else {
            let scaled = vram_budget_gib * (1u64 << 30) as f64;
            if scaled >= usize::MAX as f64 { usize::MAX } else { scaled.floor() as usize }
        };
        if num_layers == 0 || experts_per_layer == 0 {
            return Self {
                num_layers,
                experts_per_layer,
                slots_per_layer: vec![0; num_layers],
                hot_slots_per_layer: vec![0; num_layers],
                total_slots: 0,
                total_experts,
                resident_fraction: 0.0,
                gpu_bytes: 0,
                host_bytes: 0,
                total_model_expert_bytes: 0,
                budget_bytes,
                mean_bpw: quant_mix.mean_bpw(),
                is_fully_resident: true,
            };
        }

        let hf = quant_mix.hot_fraction.clamp(0.0, 1.0);
        let target_hot_per_layer = ((experts_per_layer as f64) * hf).round() as usize;
        let target_hot_per_layer = target_hot_per_layer.min(experts_per_layer);
        let cold_per_layer = experts_per_layer - target_hot_per_layer;
        let hot_b = quant_mix.hot_expert_bytes().max(1);
        let cold_b = quant_mix.cold_expert_bytes().max(1);
        let total_model_expert_bytes = num_layers
            .saturating_mul(target_hot_per_layer.saturating_mul(hot_b).saturating_add(cold_per_layer.saturating_mul(cold_b)));

        let mut slots_per_layer = vec![0usize; num_layers];
        let mut hot_slots_per_layer = vec![0usize; num_layers];
        let mut gpu_bytes = 0usize;

        // Shallow-first priority ordering (`0..L/3` prioritized per Fate).
        let shallow_end = (num_layers / 3).max(1).min(num_layers);
        let sw = shallow_weight.max(1.0);
        let layer_weights: Vec<f64> = (0..num_layers)
            .map(|l| if l < shallow_end { sw } else { 1.0 })
            .collect();

        // Phase 1: Allocate hot NVFP4 slots across layers (shallow layers first if budget is tight).
        for l in 0..num_layers {
            let max_fit = budget_bytes.saturating_sub(gpu_bytes) / hot_b;
            let h = target_hot_per_layer.min(max_fit);
            hot_slots_per_layer[l] = h;
            slots_per_layer[l] = h;
            gpu_bytes = gpu_bytes.saturating_add(h.saturating_mul(hot_b));
        }

        // Phase 2: Distribute remaining VRAM budget into cold resident cache slots (`cold_b` each)
        // weighted by Fate shallow priority (`0..L/3` gets `shallow_weight` share).
        let mut rem_cold_slots = budget_bytes.saturating_sub(gpu_bytes) / cold_b;
        let max_total_cold = num_layers.saturating_mul(cold_per_layer);
        rem_cold_slots = rem_cold_slots.min(max_total_cold);

        // Iterative water-filling respecting `experts_per_layer` cap and shallow priority.
        while rem_cold_slots > 0 {
            let weight_sum: f64 = (0..num_layers)
                .filter(|&l| slots_per_layer[l] < experts_per_layer)
                .map(|l| layer_weights[l])
                .sum();
            if weight_sum <= 0.0 {
                break;
            }
            let mut allocated_round = 0usize;
            for l in 0..num_layers {
                let cap_left = experts_per_layer.saturating_sub(slots_per_layer[l]);
                if cap_left == 0 || rem_cold_slots == 0 {
                    continue;
                }
                let share = ((rem_cold_slots as f64) * (layer_weights[l] / weight_sum)).floor() as usize;
                let add = share.min(cap_left).min(rem_cold_slots);
                if add > 0 {
                    slots_per_layer[l] += add;
                    gpu_bytes = gpu_bytes.saturating_add(add.saturating_mul(cold_b));
                    rem_cold_slots -= add;
                    allocated_round += add;
                }
            }
            if allocated_round == 0 {
                // Distribute residual 1 slot at a time starting from shallow layers (`0..L`).
                let mut any = false;
                for l in 0..num_layers {
                    if rem_cold_slots == 0 {
                        break;
                    }
                    if slots_per_layer[l] < experts_per_layer {
                        slots_per_layer[l] += 1;
                        gpu_bytes = gpu_bytes.saturating_add(cold_b);
                        rem_cold_slots -= 1;
                        any = true;
                    }
                }
                if !any {
                    break;
                }
            }
        }

        let total_slots: usize = slots_per_layer.iter().sum();
        let host_bytes = total_model_expert_bytes.saturating_sub(gpu_bytes);
        let resident_fraction = if total_experts > 0 {
            total_slots as f64 / total_experts as f64
        } else {
            1.0
        };
        Self {
            num_layers,
            experts_per_layer,
            slots_per_layer,
            hot_slots_per_layer,
            total_slots,
            total_experts,
            resident_fraction,
            gpu_bytes,
            host_bytes,
            total_model_expert_bytes,
            budget_bytes,
            mean_bpw: quant_mix.mean_bpw(),
            is_fully_resident: total_slots == total_experts,
        }
    }

    /// Estimate total serving VRAM (GiB) combining resident experts + non-expert overhead
    /// (e.g. `1.284 GiB` NVFP4 HC/shared/head + `0.34 GiB` DFlash-2 + KV/runtime).
    pub fn total_vram_gib(&self, non_expert_gib: f64) -> f64 {
        (self.gpu_bytes as f64) / (1u64 << 30) as f64 + non_expert_gib
    }
}

/// Eviction policy for cold per-expert VRAM cache slots (`C_l - H_l`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionPolicy {
    Lru,
    Lfu,
}

/// Deterministic per-layer Hot+Cold expert slot cache simulator (`LRU` or `LFU` eviction on cold slots).
#[derive(Debug, Clone)]
pub struct ColdExpertCacheSimulator {
    policy: EvictionPolicy,
    capacity: usize,
    pinned_hot: std::collections::BTreeSet<usize>,
    /// Map `cold_expert_id -> (last_tick, freq)` for currently resident cold experts.
    cold_slots: std::collections::BTreeMap<usize, (u64, u64)>,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
}

impl ColdExpertCacheSimulator {
    pub fn new(capacity: usize, pinned_hot_ids: &[usize], policy: EvictionPolicy) -> Self {
        let mut pinned_hot = std::collections::BTreeSet::new();
        for &id in pinned_hot_ids.iter().take(capacity) {
            pinned_hot.insert(id);
        }
        Self {
            policy,
            capacity,
            pinned_hot,
            cold_slots: std::collections::BTreeMap::new(),
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    #[inline]
    pub fn cold_capacity(&self) -> usize {
        self.capacity.saturating_sub(self.pinned_hot.len())
    }

    #[inline]
    pub fn is_resident(&self, expert_id: usize) -> bool {
        self.pinned_hot.contains(&expert_id) || self.cold_slots.contains_key(&expert_id)
    }

    /// Access `expert_id`; returns `(hit, evicted_expert_id)`.
    pub fn access(&mut self, expert_id: usize) -> (bool, Option<usize>) {
        self.tick += 1;
        if self.pinned_hot.contains(&expert_id) {
            self.hits += 1;
            return (true, None);
        }
        if let Some(entry) = self.cold_slots.get_mut(&expert_id) {
            entry.0 = self.tick;
            entry.1 += 1;
            self.hits += 1;
            return (true, None);
        }
        self.misses += 1;
        let ccap = self.cold_capacity();
        if ccap == 0 {
            return (false, None);
        }
        let mut evicted = None;
        if self.cold_slots.len() >= ccap {
            let victim = match self.policy {
                EvictionPolicy::Lru => self
                    .cold_slots
                    .iter()
                    .min_by_key(|&(&id, &(last_tick, _))| (last_tick, id))
                    .map(|(&id, _)| id),
                EvictionPolicy::Lfu => self
                    .cold_slots
                    .iter()
                    .min_by_key(|&(&id, &(last_tick, freq))| (freq, last_tick, id))
                    .map(|(&id, _)| id),
            };
            if let Some(vid) = victim {
                self.cold_slots.remove(&vid);
                self.evictions += 1;
                evicted = Some(vid);
            }
        }
        self.cold_slots.insert(expert_id, (self.tick, 1));
        (false, evicted)
    }

    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot > 0 { self.hits as f64 / tot as f64 } else { 0.0 }
    }
}

/// Host interconnect tier for `SP-MoE` SpecDec lookahead prefetch planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcieGen {
    Gen4,
    Gen5,
    VramResident,
}

/// One deduplicated `(layer, expert_id)` DMA prefetch item for `ExpertStageScratch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpMoePrefetchOp {
    pub layer: usize,
    pub expert_id: usize,
    pub first_step: usize,
}

/// Mission #61 (`SP-MoE`, `arXiv:2510.10302` / `Fate`, `arXiv:2502.12224`): Pure-Rust SpecDec
/// lookahead async expert prefetch planner and `K`-cap policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpMoePrefetchPlan {
    pub pcie_gen: PcieGen,
    pub vram_tier_gb: usize,
    pub recommended_max_k: usize,
    pub stage_cap_per_layer: usize,
}

impl SpMoePrefetchPlan {
    /// Canonical `K`-cap recommendation:
    /// - PCIe Gen4 12 GB (host-offloaded): `K <= 5` (avoids PCIe cold-expert stall inflation)
    /// - PCIe Gen5 12 GB (host-offloaded): `K <= 8`
    /// - 16 GB+ 100% VRAM-resident: `K <= 16`
    pub const fn for_tier(pcie_gen: PcieGen, vram_tier_gb: usize, is_fully_resident: bool, stage_cap_per_layer: usize) -> Self {
        let recommended_max_k = if is_fully_resident || matches!(pcie_gen, PcieGen::VramResident) {
            16
        } else {
            match pcie_gen {
                PcieGen::Gen4 => 5,
                PcieGen::Gen5 => 8,
                PcieGen::VramResident => 16,
            }
        };
        Self {
            pcie_gen,
            vram_tier_gb,
            recommended_max_k,
            stage_cap_per_layer,
        }
    }

    /// Build a deduplicated, layer-ordered, earliest-step-prioritized prefetch queue from
    /// SpecDec lookahead predictions `predicted[layer][step] = &[expert_ids]`, skipping experts
    /// already present in `resident_per_layer[layer]` and respecting `stage_cap_per_layer`.
    pub fn build_prefetch_queue(
        &self,
        predicted: &[Vec<Vec<usize>>],
        resident_per_layer: &[std::collections::BTreeSet<usize>],
    ) -> Vec<SpMoePrefetchOp> {
        let mut queue = Vec::new();
        for (layer, steps) in predicted.iter().enumerate() {
            let resident = resident_per_layer.get(layer);
            let mut seen = std::collections::BTreeSet::new();
            let mut layer_count = 0usize;
            for (step_idx, experts) in steps.iter().take(self.recommended_max_k).enumerate() {
                for &eid in experts {
                    if layer_count >= self.stage_cap_per_layer {
                        break;
                    }
                    if resident.is_some_and(|r| r.contains(&eid)) {
                        continue;
                    }
                    if seen.insert(eid) {
                        queue.push(SpMoePrefetchOp {
                            layer,
                            expert_id: eid,
                            first_step: step_idx,
                        });
                        layer_count += 1;
                    }
                }
            }
        }
        queue
    }
}

/// Mission #37: Exact Qwen4-safe draft vocabulary shortlist layout.
/// Packs `[0..prefix_cap)` (highest-frequency BPE tokens) + `[tail_start..tail_start+tail_len)`
/// (Qwen4 special tokens `[248000..248320)`, covering `<|endoftext|>=248044`, `<|im_start|>=248045`,
/// `<|im_end|>=248046`, `<think>=248068`, `</think>=248069`) with total `draft_vocab` aligned to 128
/// for NVFP4 scale-factor tiles. Target verify always runs on full `full_vocab` (`100%` lossless).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DraftVocabShortlist {
    pub full_vocab: usize,
    pub draft_vocab: usize,
    pub prefix_cap: usize,
    pub tail_start: usize,
    pub tail_len: usize,
}

impl DraftVocabShortlist {
    #[inline]
    pub(crate) const fn is_pruned(&self) -> bool {
        self.draft_vocab < self.full_vocab
    }

    #[inline]
    pub(crate) const fn remap_raw(idx: u32, prefix_cap: usize, tail_start: usize) -> u32 {
        let i = idx as usize;
        if i < prefix_cap {
            idx
        } else {
            (tail_start + (i - prefix_cap)) as u32
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) const fn remap_id(&self, idx: u32) -> u32 {
        Self::remap_raw(idx, self.prefix_cap, self.tail_start)
    }
}

/// Resolve Mission #37 `ZINFER_DRAFT_LM_HEAD_NVFP4=0|1` (default `true` on Blackwell).
pub(crate) fn resolve_draft_lm_head_nvfp4(env_val: Option<&str>) -> bool {
    match env_val.map(str::trim) {
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("no") => false,
        _ => true,
    }
}

/// Mission #39 default L2-resident lossless draft vocabulary shortlist (`65,536`: `[0..65216)` +
/// Qwen4 specials `[248000..248320)`, `75.5 MB` NVFP4 / `134.2 MB` FP8; target `lm_head` untouched
/// full `248,320` for `TVD = 0.0`). Override via `ZINFER_DRAFT_VOCAB_LIMIT=0|32768|65536`.
pub const DEFAULT_DRAFT_VOCAB_LIMIT: usize = 65_536;

/// Resolve Mission #37 / #39 `ZINFER_DRAFT_VOCAB_LIMIT=0|32768|65536` (default `65536`),
/// falling back to legacy `ZINFER_DRAFT_VOCAB` only when explicitly set.
pub(crate) fn resolve_draft_vocab_limit_env(limit_env: Option<&str>, legacy_env: Option<&str>) -> usize {
    if let Some(v) = limit_env.and_then(|s| s.trim().parse::<usize>().ok()) {
        return v;
    }
    if let Some(v) = legacy_env.and_then(|s| s.trim().parse::<usize>().ok()) {
        return v;
    }
    DEFAULT_DRAFT_VOCAB_LIMIT
}

/// Resolve exact 128-aligned draft vocabulary shortlist preserving Qwen4 `[248000..vocab)` specials.
pub(crate) fn resolve_draft_vocab_shortlist(vocab: usize, limit: usize) -> DraftVocabShortlist {
    let unpruned = DraftVocabShortlist {
        full_vocab: vocab,
        draft_vocab: vocab,
        prefix_cap: vocab,
        tail_start: vocab,
        tail_len: 0,
    };
    if limit == 0 || vocab < 16_384 || limit >= vocab {
        return unpruned;
    }
    let (tail_start, tail_len) = if vocab >= 248_000 {
        (248_000usize, vocab - 248_000usize)
    } else {
        (vocab, 0usize)
    };
    let target_n = (limit / 128) * 128;
    if target_n <= tail_len || target_n >= vocab {
        return unpruned;
    }
    let prefix_cap = target_n - tail_len;
    if prefix_cap == 0 || prefix_cap > tail_start {
        return unpruned;
    }
    DraftVocabShortlist {
        full_vocab: vocab,
        draft_vocab: prefix_cap + tail_len,
        prefix_cap,
        tail_start,
        tail_len,
    }
}

impl ModelWeights {
    #[inline]
    pub fn remap_draft_id(&self, idx: u32) -> u32 {
        DraftVocabShortlist::remap_raw(idx, self.draft_prefix_cap, self.draft_tail_start)
    }

    #[inline]
    pub fn draft_lm_head_qtype_name(&self) -> &'static str {
        match self.draft_lm_head_bf16.as_ref().map(|l| l.qtype) {
            Some(ffi::ZF_Q_NVFP4) => "nvfp4",
            Some(ffi::ZF_Q_FP8) => "fp8",
            Some(ffi::ZF_Q_BF16) => "bf16",
            Some(ffi::ZF_Q_W4G128) => "w4g128",
            Some(_) => "other",
            None => "shared_target",
        }
    }

    /// Upload and attach a validated [`super::dora_delta::DoraDeltaSidecar`] onto the 250 BF16
    /// dense linear weights with ZERO touch to NVFP4 routed experts (`gate_up` / `down`).
    pub fn attach_dora_delta(&mut self, sidecar: &super::dora_delta::DoraDeltaSidecar) -> Result<()> {
        use super::dora_delta::DenseTarget;
        let mut added_bytes = 0usize;
        for br in &sidecar.branches {
            let gpu_br = LoraBranchGpu {
                row_offset: br.row_offset,
                a: DeviceBuffer::from_slice(&br.a_bf16)?,
                b: DeviceBuffer::from_slice(&br.b_bf16)?,
                out_dim: br.out_dim,
                in_dim: br.in_dim,
                rank: br.rank,
                scale: br.scale,
                is_zero: br.is_zero,
            };
            added_bytes += gpu_br.bytes();
            let dst: &mut DeviceLinear = match br.target {
                DenseTarget::AttnQ(l) => match &mut self.layers[l].mixer {
                    Mixer::Attn(a) => &mut a.q_proj,
                    Mixer::Gdn(_) => bail!("layer {l} mismatch: expected Attn for q_proj"),
                },
                DenseTarget::AttnKv(l) => match &mut self.layers[l].mixer {
                    Mixer::Attn(a) => &mut a.kv_proj,
                    Mixer::Gdn(_) => bail!("layer {l} mismatch: expected Attn for kv_proj"),
                },
                DenseTarget::AttnO(l) => match &mut self.layers[l].mixer {
                    Mixer::Attn(a) => &mut a.o_proj,
                    Mixer::Gdn(_) => bail!("layer {l} mismatch: expected Attn for o_proj"),
                },
                DenseTarget::GdnInQkvz(l) => match &mut self.layers[l].mixer {
                    Mixer::Gdn(g) => &mut g.in_qkvz,
                    Mixer::Attn(_) => bail!("layer {l} mismatch: expected Gdn for in_qkvz"),
                },
                DenseTarget::GdnOut(l) => match &mut self.layers[l].mixer {
                    Mixer::Gdn(g) => &mut g.out_proj,
                    Mixer::Attn(_) => bail!("layer {l} mismatch: expected Gdn for out_proj"),
                },
                DenseTarget::SharedGateUp(l) => &mut self.layers[l].moe.shared_gate_up,
                DenseTarget::SharedDown(l) => &mut self.layers[l].moe.shared_down,
            };
            dst.push_delta(gpu_br)?;
        }
        self.dora_delta_sha = Some(sidecar.sha256.clone());
        self.dora_radix_hash = sidecar.radix_key_hash();
        self.dora_max_rank = self.dora_max_rank.max(sidecar.max_rank);
        self.dora_active_branches += sidecar.active_branch_count();
        self.dora_bytes += added_bytes;
        self.bytes += added_bytes;
        Ok(())
    }
}
struct Loader<'a> {
    b: &'a Bundle,
    arch: &'a ArchConfig,
    stream: &'a Stream,
    dense_fp8: bool,
    dense_nvfp4: bool,
    fp8_hc: bool,
    shared_expert_nvfp4: bool,
    policy: WeightOffloadPolicy,
    expert_budget_bytes: usize,
    bytes: usize,
    host_mapped_bytes: usize,
    embed_host_mapped: bool,
    gpu_expert_layers: usize,
    host_expert_layers: usize,
    gpu_expert_bytes: usize,
    host_expert_bytes: usize,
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

    /// Upload a large dense projection, optionally quantizing BF16 -> per-row FP8 E4M3 on GPU
    /// when `ZINFER_DENSE_FP8=1` (keeps small/sensitive matrices like router, HC, in_ba in BF16).
    fn linear_dense(&mut self, name: &str, n: usize, k: usize) -> Result<DeviceLinear> {
        let l = self.linear(name, n, k)?;
        let min_elems: usize = std::env::var("ZINFER_FP8_MIN_ELEMS").ok().and_then(|v| v.parse().ok()).unwrap_or(4_000_000);
        if self.dense_nvfp4 && l.qtype == ffi::ZF_Q_BF16 && n >= 512 && k >= 512 && n * k >= min_elems && n % 16 == 0 && k % 64 == 0 {
            let old = l.bytes();
            let q = l.quantize_bf16_to_nvfp4(self.stream)?;
            self.stream.synchronize()?;
            self.bytes = self.bytes.saturating_sub(old) + q.bytes();
            Ok(q)
        } else if self.dense_fp8 && l.qtype == ffi::ZF_Q_BF16 && n >= 512 && k >= 512 && n * k >= min_elems && n % 16 == 0 && k % 16 == 0 {
            let old = l.bytes();
            let q = l.quantize_bf16_to_fp8(self.stream)?;
            self.stream.synchronize()?;
            self.bytes = self.bytes.saturating_sub(old) + q.bytes();
            Ok(q)
        } else {
            Ok(l)
        }
    }

    /// Upload a shared-expert projection (`shared.gate_up` / `shared.down`). When opt-in
    /// `ZINFER_SHARED_EXPERT_NVFP4=1` is active (on `sm_100+`), quantizes BF16 shared experts
    /// directly to NVFP4 at load time without affecting QSA `kv_proj`/`idx_qk` or global `ZINFER_FP8_MIN_ELEMS`.
    fn linear_shared_expert(&mut self, name: &str, n: usize, k: usize) -> Result<DeviceLinear> {
        let l = self.linear_dense(name, n, k)?;
        if self.shared_expert_nvfp4 && l.qtype == ffi::ZF_Q_BF16 && n % 16 == 0 && k % 64 == 0 {
            let old = l.bytes();
            let q = l.quantize_bf16_to_nvfp4(self.stream)?;
            self.stream.synchronize()?;
            self.bytes = self.bytes.saturating_sub(old) + q.bytes();
            Ok(q)
        } else {
            Ok(l)
        }
    }

    fn linear_host_mapped(&mut self, name: &str, n: usize, k: usize) -> Result<DeviceLinear> {
        let v = self.b.linear(name)?;
        ensure!(
            v.experts.is_none() && v.n == n && v.k == k,
            "{name}: expected linear [{n}, {k}], got {:?} x [{}, {}]",
            v.experts,
            v.n,
            v.k
        );
        let l = DeviceLinear::upload_host_mapped(&v).with_context(|| format!("host-mapping {name}"))?;
        self.host_mapped_bytes += l.host_bytes();
        Ok(l)
    }

    fn experts_with_placement(&mut self, name: &str, e: usize, n: usize, k: usize, host_mapped: bool) -> Result<DeviceLinear> {
        let v = self.b.linear(name)?;
        ensure!(
            v.experts == Some(e) && v.n == n && v.k == k,
            "{name}: expected experts [{e}, {n}, {k}], got {:?} x [{}, {}]",
            v.experts,
            v.n,
            v.k
        );
        let l = if host_mapped {
            DeviceLinear::upload_host_mapped(&v).with_context(|| format!("host-mapping {name}"))?
        } else {
            DeviceLinear::upload(&v).with_context(|| format!("uploading {name}"))?
        };
        self.bytes += l.vram_bytes();
        self.host_mapped_bytes += l.host_bytes();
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
        let mut up = self.linear(&format!("{prefix}.up"), a.hc_dim(), a.hc_low_rank)?;
        let up_t = if up.qtype == ffi::ZF_Q_BF16 && a.hc_count == 4 && a.hc_low_rank <= 64 {
            let buf = DeviceBuffer::alloc(up.n * up.k * 2)?;
            unsafe {
                kcheck(
                    ffi::zf_transpose_bf16(up.zf().data.cast(), buf.as_ptr(), up.n as i32, up.k as i32, self.stream.raw()),
                    "zf_transpose_bf16",
                )?;
            }
            self.bytes += buf.bytes();
            Some(buf)
        } else {
            None
        };
        if self.fp8_hc && up_t.is_none() && up.qtype == ffi::ZF_Q_BF16 && up.n % 16 == 0 && up.k % 16 == 0 {
            let old = up.bytes();
            let q = up.quantize_bf16_to_fp8(self.stream)?;
            self.stream.synchronize()?;
            self.bytes = self.bytes.saturating_sub(old) + q.bytes();
            up = q;
        }
        let mut down = self.linear(&format!("{prefix}.{}", if inject { "down_inject" } else { "down" }), rows, a.hc_dim())?;
        if self.fp8_hc && down.qtype == ffi::ZF_Q_BF16 && down.k % 16 == 0 {
            let padded_rows = hc_down_padded_rows(down.n);
            let old = down.bytes();
            let q = down.quantize_bf16_to_fp8_padded(padded_rows, self.stream)?;
            self.stream.synchronize()?;
            self.bytes = self.bytes.saturating_sub(old) + q.bytes();
            down = q;
        }
        Ok(HcWeights {
            norm: self.vec(&format!("{prefix}.norm.weight"), a.hc_dim())?,
            down,
            down_active_rows: rows,
            up,
            up_t,
            has_inject: inject,
        })
    }

    fn moe(&mut self, p: &str, is_trunk_layer: bool) -> Result<MoeWeights> {
        let a = self.arch;
        let (d, e, i, is) = (a.hidden_size, a.num_experts, a.moe_intermediate, a.shared_intermediate);
        let gu_name = format!("{p}.mlp.experts.gate_up");
        let dn_name = format!("{p}.mlp.experts.down");
        let layer_expert_bytes = if is_trunk_layer {
            let gu_v = self.b.linear(&gu_name)?;
            let dn_v = self.b.linear(&dn_name)?;
            gu_v.data.len()
                + gu_v.scales.map_or(0, |s| s.len())
                + gu_v.scale2.map_or(0, |s| s.len())
                + dn_v.data.len()
                + dn_v.scales.map_or(0, |s| s.len())
                + dn_v.scale2.map_or(0, |s| s.len())
        } else {
            0
        };
        let offload_this_layer = is_trunk_layer
            && self.policy.expert_host_offload
            && self.gpu_expert_bytes.saturating_add(layer_expert_bytes) > self.expert_budget_bytes;
        let router = self.linear(&format!("{p}.mlp.router"), e, d)?;
        let gate_up = self.experts_with_placement(&gu_name, e, 2 * i, d, offload_this_layer)?;
        let down = self.experts_with_placement(&dn_name, e, d, i, offload_this_layer)?;
        if is_trunk_layer {
            let actual = gate_up.bytes() + down.bytes();
            if offload_this_layer {
                self.host_expert_layers += 1;
                self.host_expert_bytes += actual;
            } else {
                self.gpu_expert_layers += 1;
                self.gpu_expert_bytes += actual;
            }
        }
        Ok(MoeWeights {
            router,
            gate_up,
            down,
            shared_gate_up: self.linear_shared_expert(&format!("{p}.mlp.shared.gate_up"), 2 * is, d)?,
            shared_down: self.linear_shared_expert(&format!("{p}.mlp.shared.down"), d, is)?,
            shared_gate: self.linear(&format!("{p}.mlp.shared_gate"), 1, d)?,
        })
    }

    fn attn(&mut self, p: &str) -> Result<AttnWeights> {
        let a = self.arch;
        let d = a.hidden_size;
        Ok(AttnWeights {
            q_proj: self.linear_dense(&format!("{p}.self_attn.q_proj"), a.q_proj_dim(), d)?,
            kv_proj: self.linear_dense(&format!("{p}.self_attn.kv_proj"), 2 * a.kv_dim(), d)?,
            o_proj: self.linear_dense(&format!("{p}.self_attn.o_proj"), d, a.attn_out_dim())?,
            q_norm: self.vec(&format!("{p}.self_attn.q_norm.weight"), a.head_dim)?,
            k_norm: self.vec(&format!("{p}.self_attn.k_norm.weight"), a.head_dim)?,
            idx_qk: self.linear_dense(&format!("{p}.self_attn.indexer.qk_proj"), a.indexer_qk_dim(), d)?,
            idx_q_norm: self.vec(&format!("{p}.self_attn.indexer.q_norm.weight"), a.indexer_head_dim)?,
            idx_k_norm: self.vec(&format!("{p}.self_attn.indexer.k_norm.weight"), a.indexer_head_dim)?,
        })
    }

    fn gdn(&mut self, p: &str) -> Result<GdnWeights> {
        let a = self.arch;
        let d = a.hidden_size;
        Ok(GdnWeights {
            in_qkvz: self.linear_dense(&format!("{p}.linear_attn.in_qkvz"), a.gdn_conv_dim() + a.gdn_value_dim(), d)?,
            in_ba: self.linear(&format!("{p}.linear_attn.in_ba"), 2 * a.linear_v_heads, d)?,
            conv1d: self.vec(&format!("{p}.linear_attn.conv1d.weight"), a.gdn_conv_dim() * a.conv_kernel)?,
            a_log: self.vec(&format!("{p}.linear_attn.A_log.weight"), a.linear_v_heads)?,
            dt_bias: self.vec(&format!("{p}.linear_attn.dt_bias.weight"), a.linear_v_heads)?,
            norm: self.vec(&format!("{p}.linear_attn.norm.weight"), a.linear_v_dim)?,
            out_proj: self.linear_dense(&format!("{p}.linear_attn.out_proj"), d, a.gdn_value_dim())?,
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

    fn layer(&mut self, p: &str, kind: LayerKind, ple: bool, is_trunk_layer: bool) -> Result<LayerWeights> {
        Ok(LayerWeights {
            attn_hc: self.hc(&format!("{p}.attn_hc"), true)?,
            mlp_hc: self.hc(&format!("{p}.mlp_hc"), true)?,
            mixer: match kind {
                LayerKind::Linear => Mixer::Gdn(self.gdn(p)?),
                LayerKind::Full => Mixer::Attn(self.attn(p)?),
            },
            moe: self.moe(p, is_trunk_layer)?,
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
    Ok(DeviceLinear { data: out, scales: None, scale2: None, host_scale2: None, qtype: ffi::ZF_Q_F32, experts: None, n: src.n, k: src.k, delta: None })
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
        Self::load_with_policy(b, stream, WeightOffloadPolicy::default())
    }

    pub fn load_with_policy(b: &Bundle, stream: &Stream, policy: WeightOffloadPolicy) -> Result<Self> {
        let arch = b.arch();
        let prec = crate::cuda::runtime::DensePrecisionConfig::resolve_for_current_device(true);
        let dense_nvfp4 = prec.dense_nvfp4;
        let dense_fp8 = prec.dense_fp8;
        let fp8_hc = prec.fp8_hc;
        let nvfp4_lm_head = prec.nvfp4_lm_head;
        let fp8_lm_head = prec.fp8_lm_head;
        let shared_expert_nvfp4 = prec.shared_expert_nvfp4;
        let expert_budget_bytes = ExpertResidencyPlan::plan(&[], policy.expert_host_offload, policy.resident_experts_gib).budget_bytes;
        let mut ld = Loader {
            b,
            arch,
            stream,
            dense_fp8,
            dense_nvfp4,
            fp8_hc,
            shared_expert_nvfp4,
            policy,
            expert_budget_bytes,
            bytes: 0,
            host_mapped_bytes: 0,
            embed_host_mapped: false,
            gpu_expert_layers: 0,
            host_expert_layers: 0,
            gpu_expert_bytes: 0,
            host_expert_bytes: 0,
        };
        let d = arch.hidden_size;
        let embed = if policy.embed_host_pinned {
            ld.embed_host_mapped = true;
            ld.linear_host_mapped("embed_tokens", arch.vocab_size, d)?
        } else {
            ld.linear("embed_tokens", arch.vocab_size, d)?
        };
        ensure!(embed.qtype == ffi::ZF_Q_BF16 || embed.qtype == ffi::ZF_Q_W4G128, "embed_tokens must be BF16 or W4G128");
        let mut lm_head = ld.linear("lm_head", arch.vocab_size, d)?;
        let head = ld.hc("hc_head", false)?;

        let mut layers = Vec::with_capacity(arch.num_layers());
        for i in 0..arch.num_layers() {
            layers.push(ld.layer(&format!("layers.{i}"), arch.kind(i), arch.is_ple_layer(i), true)?);
        }

        let draft_w4 = std::env::var("ZINFER_DRAFT_W4").map_or(true, |v| v != "0");
        let mtp_nvfp4_moe = std::env::var("ZINFER_MTP_NVFP4_MOE").map_or(true, |v| v != "0");
        let mtp = if arch.mtp_layers > 0 && policy.load_mtp {
            let mut layer = ld.layer("mtp.layer", LayerKind::Full, false, false)?;
            if dense_nvfp4
                && draft_w4
                && mtp_nvfp4_moe
                && layer.moe.gate_up.qtype == ffi::ZF_Q_BF16
                && layer.moe.gate_up.k % 16 == 0
                && layer.moe.down.k % 16 == 0
            {
                let old_bytes = layer.moe.gate_up.bytes() + layer.moe.down.bytes();
                let new_gu = layer.moe.gate_up.quantize_bf16_to_nvfp4_g16(true, stream)?;
                let new_dn = layer.moe.down.quantize_bf16_to_nvfp4_g16(false, stream)?;
                stream.synchronize()?;
                layer.moe.gate_up = new_gu;
                layer.moe.down = new_dn;
                let new_bytes = layer.moe.gate_up.bytes() + layer.moe.down.bytes();
                ld.bytes = ld.bytes.saturating_sub(old_bytes) + new_bytes;
            } else if draft_w4
                && layer.moe.gate_up.qtype == ffi::ZF_Q_BF16
                && layer.moe.gate_up.k % 128 == 0
                && layer.moe.down.k % 128 == 0
            {
                let old_bytes = layer.moe.gate_up.bytes() + layer.moe.down.bytes();
                let new_gu = layer.moe.gate_up.quantize_bf16_to_w4g128(stream)?;
                let new_dn = layer.moe.down.quantize_bf16_to_w4g128(stream)?;
                stream.synchronize()?;
                layer.moe.gate_up = new_gu;
                layer.moe.down = new_dn;
                let new_bytes = layer.moe.gate_up.bytes() + layer.moe.down.bytes();
                ld.bytes = ld.bytes.saturating_sub(old_bytes) + new_bytes;
            }
            if dense_nvfp4 {
                let mut quant_small = |w: &mut DeviceLinear| -> Result<()> {
                    if w.qtype == ffi::ZF_Q_BF16 && w.n % 16 == 0 && w.k % 64 == 0 {
                        let old_b = w.bytes();
                        let q = w.quantize_bf16_to_nvfp4(stream)?;
                        stream.synchronize()?;
                        *w = q;
                        ld.bytes = ld.bytes.saturating_sub(old_b) + w.bytes();
                    }
                    Ok(())
                };
                if let Mixer::Attn(aw) = &mut layer.mixer {
                    quant_small(&mut aw.kv_proj)?;
                    quant_small(&mut aw.idx_qk)?;
                }
                quant_small(&mut layer.moe.shared_gate_up)?;
                quant_small(&mut layer.moe.shared_down)?;
            }
            Some(MtpWeights {
                fc_embedding: ld.linear_dense("mtp.fc_embedding", d, d)?,
                fc_hidden: ld.linear_dense("mtp.fc_hidden", d, d)?,
                norm_embedding: ld.vec("mtp.pre_fc_norm_embedding.weight", d)?,
                norm_hidden: ld.vec("mtp.pre_fc_norm_hidden.weight", arch.hc_dim())?,
                head: ld.hc("mtp.hc_head", false)?,
                layer,
            })
        } else {
            None
        };

        // Mission #37 Pillars 1 & 2:
        // - Pillar 1 (`ZINFER_DRAFT_LM_HEAD_NVFP4=0|1`, default `1`): quantize a draft-only NVFP4 copy
        //   of `lm_head` (~286 MB vs 508.6 MB FP8, -44% HBM traffic per draft step, unlocks fused
        //   `zf_nvfp4_lm_head_tile_topk` in MTP & DFlash-2 draft). Target `lm_head` stays 100% untouched.
        // - Pillar 2 (`ZINFER_DRAFT_VOCAB_LIMIT=0|32768|65536`, default `0` for A/B safety): 128-aligned
        //   L2-resident shortlist `[0..prefix_cap) + [248000..248320)` (~37.7 MB at 32K in NVFP4) preserving
        //   all Qwen4 special tokens (`<|im_end|>=248046`, `<think>=248068`, `</think>=248069`).
        // On offload tiers with MTP disabled (`!load_mtp && expert_host_offload`), skip duplicate copies.
        let skip_draft_lm_head = policy.expert_host_offload && !policy.load_mtp;
        let draft_lm_head_nvfp4 = resolve_draft_lm_head_nvfp4(
            std::env::var("ZINFER_DRAFT_LM_HEAD_NVFP4").ok().as_deref(),
        );
        let req_draft_vocab: usize = if skip_draft_lm_head {
            0
        } else {
            resolve_draft_vocab_limit_env(
                std::env::var("ZINFER_DRAFT_VOCAB_LIMIT").ok().as_deref(),
                std::env::var("ZINFER_DRAFT_VOCAB").ok().as_deref(),
            )
        };
        let shortlist = resolve_draft_vocab_shortlist(lm_head.n, req_draft_vocab);
        let can_slice_lm = lm_head.qtype == ffi::ZF_Q_BF16
            || lm_head.qtype == ffi::ZF_Q_W4G128
            || (lm_head.qtype == ffi::ZF_Q_FP8 && lm_head.scales.is_some());
        let (mut draft_lm_head_bf16, draft_prefix_cap, draft_tail_start, draft_vocab) =
            if !skip_draft_lm_head && shortlist.is_pruned() && can_slice_lm && lm_head.experts.is_none() {
                let sliced = if lm_head.qtype == ffi::ZF_Q_BF16 {
                    lm_head.slice_bf16_with_tail(shortlist.prefix_cap, shortlist.tail_start, shortlist.tail_len, stream)?
                } else if lm_head.qtype == ffi::ZF_Q_FP8 {
                    lm_head.slice_fp8_with_tail(shortlist.prefix_cap, shortlist.tail_start, shortlist.tail_len, stream)?
                } else {
                    lm_head.slice_w4g128_with_tail(shortlist.prefix_cap, shortlist.tail_start, shortlist.tail_len, stream)?
                };
                let dv = sliced.n;
                ld.bytes += sliced.bytes();
                (Some(sliced), shortlist.prefix_cap, shortlist.tail_start, dv)
            } else {
                (None, lm_head.n, lm_head.n, lm_head.n)
            };

        // On Blackwell NVFP4/FP8, `draft_lm_head_bf16` is quantized to `ZF_Q_NVFP4` (default) or
        // `ZF_Q_FP8` (`ZINFER_DRAFT_LM_HEAD_NVFP4=0`), making the legacy `W4G128` duplicate redundant
        // unless `ZINFER_DRAFT_W4=force`.
        let force_draft_w4 = std::env::var("ZINFER_DRAFT_W4").is_ok_and(|v| v.eq_ignore_ascii_case("force"));
        let nvfp4_draft_lm = !skip_draft_lm_head
            && dense_nvfp4
            && draft_lm_head_nvfp4
            && lm_head.experts.is_none()
            && lm_head.k % 64 == 0
            && draft_vocab % 16 == 0
            && (lm_head.qtype == ffi::ZF_Q_BF16 || (lm_head.qtype == ffi::ZF_Q_FP8 && lm_head.scales.is_some()));
        let fp8_draft_lm = !skip_draft_lm_head
            && !nvfp4_draft_lm
            && (dense_fp8 || fp8_lm_head)
            && lm_head.experts.is_none()
            && lm_head.k % 16 == 0
            && draft_vocab % 16 == 0
            && (lm_head.qtype == ffi::ZF_Q_BF16 || (lm_head.qtype == ffi::ZF_Q_FP8 && lm_head.scales.is_some()));
        let draft_lm_head = if !skip_draft_lm_head
            && draft_w4
            && (force_draft_w4 || (!nvfp4_draft_lm && !fp8_draft_lm))
            && lm_head.qtype == ffi::ZF_Q_BF16
            && lm_head.k % 128 == 0
            && lm_head.n >= 4096
        {
            let src = draft_lm_head_bf16.as_ref().unwrap_or(&lm_head);
            let q = src.quantize_bf16_to_w4g128(stream)?;
            ld.bytes += q.bytes();
            Some(q)
        } else {
            None
        };

        // Quantize draft-only `lm_head` (pruned shortlist or full-vocab NVFP4 copy from FP8/BF16,
        // or pruned FP8 shortlist when `ZINFER_DRAFT_LM_HEAD_NVFP4=0`) and target `lm_head`.
        if dense_nvfp4 || dense_fp8 || fp8_lm_head || nvfp4_lm_head {
            if nvfp4_draft_lm {
                if let Some(ref dl) = draft_lm_head_bf16 {
                    if dl.n % 16 == 0 {
                        let q_opt = if dl.qtype == ffi::ZF_Q_BF16 {
                            Some(dl.quantize_bf16_to_nvfp4(stream)?)
                        } else if dl.qtype == ffi::ZF_Q_FP8 && dl.scales.is_some() {
                            Some(dl.quantize_fp8_to_nvfp4(stream)?)
                        } else {
                            None
                        };
                        if let Some(q) = q_opt {
                            let old = dl.bytes();
                            stream.synchronize()?;
                            ld.bytes = ld.bytes.saturating_sub(old) + q.bytes();
                            draft_lm_head_bf16 = Some(q);
                        }
                    }
                } else if lm_head.experts.is_none() && lm_head.n % 16 == 0 {
                    // Full-vocab draft-only NVFP4 `lm_head` (286.1 MB vs 508.6 MB FP8 / 1017 MB BF16).
                    // Target `lm_head` remains untouched exact FP8/BF16 unless `ZINFER_NVFP4_LM_HEAD=1`.
                    let q_opt = if lm_head.qtype == ffi::ZF_Q_FP8 && lm_head.scales.is_some() && !nvfp4_lm_head {
                        Some(lm_head.quantize_fp8_to_nvfp4(stream)?)
                    } else if lm_head.qtype == ffi::ZF_Q_BF16 && !nvfp4_lm_head {
                        Some(lm_head.quantize_bf16_to_nvfp4(stream)?)
                    } else {
                        None
                    };
                    if let Some(q) = q_opt {
                        stream.synchronize()?;
                        ld.bytes += q.bytes();
                        draft_lm_head_bf16 = Some(q);
                    }
                }
            } else if fp8_draft_lm {
                if let Some(ref dl) = draft_lm_head_bf16
                    && dl.qtype == ffi::ZF_Q_BF16
                    && dl.n % 16 == 0
                    && dl.k % 16 == 0
                {
                    let old = dl.bytes();
                    let q = dl.quantize_bf16_to_fp8(stream)?;
                    stream.synchronize()?;
                    ld.bytes = ld.bytes.saturating_sub(old) + q.bytes();
                    draft_lm_head_bf16 = Some(q);
                }
            }
            if nvfp4_lm_head && lm_head.n >= 512 && lm_head.k >= 512 && lm_head.n % 16 == 0 && lm_head.k % 64 == 0 {
                let q_opt = if lm_head.qtype == ffi::ZF_Q_BF16 {
                    Some(lm_head.quantize_bf16_to_nvfp4(stream)?)
                } else if lm_head.qtype == ffi::ZF_Q_FP8 && lm_head.scales.is_some() {
                    Some(lm_head.quantize_fp8_to_nvfp4(stream)?)
                } else {
                    None
                };
                if let Some(q) = q_opt {
                    let old = lm_head.bytes();
                    stream.synchronize()?;
                    ld.bytes = ld.bytes.saturating_sub(old) + q.bytes();
                    lm_head = q;
                }
            } else if fp8_lm_head && lm_head.qtype == ffi::ZF_Q_BF16 && lm_head.n >= 512 && lm_head.k >= 512 && lm_head.n % 16 == 0 && lm_head.k % 16 == 0 {
                let old = lm_head.bytes();
                let q = lm_head.quantize_bf16_to_fp8(stream)?;
                stream.synchronize()?;
                ld.bytes = ld.bytes.saturating_sub(old) + q.bytes();
                lm_head = q;
            }
        }
        let loop_w = match &b.loop_cfg {
            Some(lp) if matches!(lp.mode, LoopMode::GatedWorkspace | LoopMode::LoopRes) => None,
            Some(lp) if b.has_loop_modules() => Some(load_loop(&mut ld, lp, &layers, stream)?),
            Some(_) => bail!("bundle has a loop_config but no hua35b_loop_modules sidecar"),
            None => None,
        };
        let workspace = b.workspace.as_ref().map(super::workspace::WorkspaceWeights::load).transpose()?;
        ld.bytes += workspace.as_ref().map_or(0, |w| w.bytes);
        let loopres = b.loopres.as_ref().map(super::loopres::LoopResWeights::load).transpose()?;
        ld.bytes += loopres.as_ref().map_or(0, |w| w.bytes);

        let overrefusal = match b.overrefusal()? {
            Some((dirs, strength)) => {
                ensure!(dirs.len() == arch.num_layers() * d && strength.len() == arch.num_layers(), "overrefusal sidecar shape mismatch");
                ld.bytes += dirs.len() * 4;
                Some(OverrefusalWeights { directions: DeviceVec::from_slice(&dirs)?, strength })
            }
            None => None,
        };
        stream.synchronize()?;
        Ok(Self {
            embed,
            lm_head,
            draft_lm_head,
            draft_lm_head_bf16,
            draft_vocab,
            draft_prefix_cap,
            draft_tail_start,
            head,
            layers,
            mtp,
            loop_w,
            workspace,
            loopres,
            overrefusal,
            dora_delta_sha: None,
            dora_radix_hash: 0,
            dora_max_rank: 0,
            dora_active_branches: 0,
            dora_bytes: 0,
            bytes: ld.bytes,
            host_mapped_bytes: ld.host_mapped_bytes,
            embed_host_mapped: ld.embed_host_mapped,
            gpu_expert_layers: ld.gpu_expert_layers,
            host_expert_layers: ld.host_expert_layers,
            gpu_expert_bytes: ld.gpu_expert_bytes,
            host_expert_bytes: ld.host_expert_bytes,
        })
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

#[cfg(test)]
mod mission56_tests {
    use super::{
        ColdExpertCacheSimulator, EvictionPolicy, HUA35B_EXPERTS_PER_LAYER, HUA35B_NUM_LAYERS,
        PcieGen, PerExpertQuantMix, PerExpertSlotCachePlan, SpMoePrefetchPlan, hc_down_padded_rows,
    };
    use std::collections::BTreeSet;

    #[test]
    fn hc_down_row_padding_16_aligned() {
        assert_eq!(hc_down_padded_rows(256), 256);
        assert_eq!(hc_down_padded_rows(260), 272);
        assert_eq!(hc_down_padded_rows(257), 272);
        assert_eq!(hc_down_padded_rows(272), 272);
    }

    #[test]
    fn mission61_consumer_per_expert_slot_cache_and_spmoe_prefetch_plan() {
        let mix_p4 = PerExpertQuantMix::hua35b_mixed_p4();
        assert!((mix_p4.mean_bpw() - 3.10).abs() < 1e-9);

        // 1. 16 GB tier (Recipe P4-1): 100% VRAM-resident mixed-bit experts (`11.625 GiB`) +
        //    non-expert stack (`1.284` dense/HC/head + `0.34` DFlash-2 + `1.10` KV/runtime = `2.724 GiB`)
        //    fits comfortably under `14.5 GiB` total (`~14.35 GiB`).
        let plan_16gb = PerExpertSlotCachePlan::plan(
            HUA35B_NUM_LAYERS,
            HUA35B_EXPERTS_PER_LAYER,
            12.0, // expert VRAM budget on 16 GB card (usable ~15.2 GiB)
            mix_p4,
            1.5,
        );
        assert!(plan_16gb.is_fully_resident);
        assert_eq!(plan_16gb.total_slots, HUA35B_NUM_LAYERS * HUA35B_EXPERTS_PER_LAYER);
        assert_eq!(plan_16gb.host_bytes, 0);
        let total_16gb_gib = plan_16gb.total_vram_gib(1.284 + 0.34 + 1.10);
        assert!(
            total_16gb_gib <= 14.5,
            "16 GB Recipe P4-1 must fit <= 14.5 GiB total, got {total_16gb_gib:.3} GiB"
        );

        // 2. 12 GB tier (Recipe P4-2): >= 70% resident slot budget (`~72.5%+`) with Fate shallow
        //    layers `0..L/3` strictly prioritized over deeper layers `L/3..L`.
        let plan_12gb = PerExpertSlotCachePlan::plan(
            HUA35B_NUM_LAYERS,
            HUA35B_EXPERTS_PER_LAYER,
            8.75, // ~8.75 GiB expert budget on 12 GB card (usable 11.30 GiB)
            mix_p4,
            1.5,
        );
        assert!(!plan_12gb.is_fully_resident);
        assert!(
            plan_12gb.resident_fraction >= 0.70,
            "12 GB slot cache must keep >= 70% resident, got {:.3}",
            plan_12gb.resident_fraction
        );
        assert!(plan_12gb.gpu_bytes <= plan_12gb.budget_bytes);
        let shallow_end = HUA35B_NUM_LAYERS / 3;
        let shallow_min = *plan_12gb.slots_per_layer[..shallow_end].iter().min().unwrap();
        let deep_max = *plan_12gb.slots_per_layer[shallow_end..].iter().max().unwrap();
        assert!(
            shallow_min >= deep_max,
            "Fate shallow weighting must prioritize layers 0..{shallow_end}: shallow_min={shallow_min} < deep_max={deep_max}"
        );

        // 3. 24 GB tier: 100% resident even under uniform NVFP4 (`4.50 bpw`, `16.875 GiB`).
        let plan_24gb = PerExpertSlotCachePlan::plan(
            HUA35B_NUM_LAYERS,
            HUA35B_EXPERTS_PER_LAYER,
            17.5,
            PerExpertQuantMix::hua35b_nvfp4_uniform(),
            1.5,
        );
        assert!(plan_24gb.is_fully_resident);
        assert_eq!(plan_24gb.host_bytes, 0);

        // 4. Deterministic LRU & LFU cold-slot eviction simulator (hot experts stay pinned).
        let mut lru = ColdExpertCacheSimulator::new(4, &[0, 1], EvictionPolicy::Lru);
        assert_eq!(lru.cold_capacity(), 2);
        assert_eq!(lru.access(0), (true, None)); // pinned hot hit
        assert_eq!(lru.access(10), (false, None)); // cold insert [10]
        assert_eq!(lru.access(20), (false, None)); // cold insert [10, 20]
        assert_eq!(lru.access(10), (true, None)); // refresh 10 -> 20 is LRU
        assert_eq!(lru.access(30), (false, Some(20))); // evicts 20
        assert!(lru.is_resident(0) && lru.is_resident(10) && lru.is_resident(30) && !lru.is_resident(20));
        assert_eq!(lru.evictions, 1);

        let mut lfu = ColdExpertCacheSimulator::new(4, &[0, 1], EvictionPolicy::Lfu);
        assert_eq!(lfu.access(10), (false, None));
        assert_eq!(lfu.access(10), (true, None)); // freq(10)=2
        assert_eq!(lfu.access(20), (false, None)); // freq(20)=1 (newer tick, lower freq)
        assert_eq!(lfu.access(30), (false, Some(20))); // LFU evicts 20 despite newer tick!
        assert!(lfu.is_resident(10) && lfu.is_resident(30) && !lfu.is_resident(20));

        // 5. SP-MoE K-cap recommendations & deduplicated lookahead prefetch queue.
        let sp_pcie4 = SpMoePrefetchPlan::for_tier(PcieGen::Gen4, 12, false, 4);
        let sp_pcie5 = SpMoePrefetchPlan::for_tier(PcieGen::Gen5, 12, false, 4);
        let sp_16gb = SpMoePrefetchPlan::for_tier(PcieGen::VramResident, 16, true, 16);
        assert_eq!(sp_pcie4.recommended_max_k, 5);
        assert_eq!(sp_pcie5.recommended_max_k, 8);
        assert_eq!(sp_16gb.recommended_max_k, 16);

        let resident_sets = vec![BTreeSet::from([0usize, 1usize, 5usize])];
        let predicted = vec![vec![
            vec![0, 10, 11],       // step 0: 0 resident, prefetch 10, 11
            vec![10, 12],          // step 1: 10 duplicate, prefetch 12
            vec![5, 13, 14],       // step 2: 5 resident, prefetch 13 (14 capped by stage_cap=4)
            vec![15],              // step 3: capped
            vec![16],              // step 4: capped
            vec![99],              // step 5: beyond recommended_max_k=5
        ]];
        let q = sp_pcie4.build_prefetch_queue(&predicted, &resident_sets);
        let eids: Vec<usize> = q.iter().map(|op| op.expert_id).collect();
        assert_eq!(eids, vec![10, 11, 12, 13]);
        assert_eq!(q[0].first_step, 0);
        assert_eq!(q[2].first_step, 1);
        assert_eq!(q[3].first_step, 2);
    }
}
