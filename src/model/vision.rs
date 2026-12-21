//! Opt-in native Rust + CUDA `Qwen4MoeVisionModel` (27L ViT + 3D Conv patch embed +
//! 4-tap bilinear pos_embed + 2D axial RoPE + 2x2 PatchMerger).
//! Off by default — loaded only when `--native-mm --vision-sidecar <path>` is passed.

use crate::cuda::ffi;
use crate::cuda::runtime::{Cublas, DeviceBuffer, Stream, kcheck};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::fs::File;
use std::path::Path;
use std::process::Command;

const VIS_DEPTH: usize = 27;
const VIS_DIM: usize = 1152;
const VIS_HEADS: usize = 16;
const VIS_HEAD_DIM: usize = 72; // 1152 / 16
const VIS_MLP_DIM: usize = 4304;
const VIS_PATCH_DIM: usize = 3 * 2 * 16 * 16; // 1536
const VIS_MERGE: usize = 2;
const VIS_MERGED_DIM: usize = VIS_DIM * VIS_MERGE * VIS_MERGE; // 4608
const VIS_OUT_DIM: usize = 2048;
const VIS_GRID_SIDE: usize = 48; // sqrt(2304)
const VIS_EPS: f32 = 1e-6;
const VIS_ROPE_THETA: f32 = 10000.0;

/// Official Qwen4 image `preprocessor_config.json` `size.shortest_edge = 65536` (`256×256`),
/// distinct from `video_preprocessor_config.json` `shortest_edge = 4096`.
pub const DEFAULT_IMAGE_MIN_PIXELS: usize = 65_536;
pub const MIN_IMAGE_MIN_PIXELS: usize = 4_096;

/// Parse an optional `ZINFER_IMAGE_MIN_PIXELS` value and clamp to `4096..=max_pixels`.
pub fn parse_image_min_pixels(raw: Option<&str>, max_pixels: usize) -> usize {
    let hi = max_pixels.max(MIN_IMAGE_MIN_PIXELS);
    raw.and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_IMAGE_MIN_PIXELS)
        .clamp(MIN_IMAGE_MIN_PIXELS, hi)
}

/// Resolve `image_min_pixels` from `ZINFER_IMAGE_MIN_PIXELS` (default `65_536`), clamped to `4096..=max_pixels`.
pub fn resolve_image_min_pixels(max_pixels: usize) -> usize {
    let raw = std::env::var("ZINFER_IMAGE_MIN_PIXELS").ok();
    parse_image_min_pixels(raw.as_deref(), max_pixels)
}

struct VisionBlockWeights {
    norm1_w: DeviceBuffer,
    norm1_b: DeviceBuffer,
    qkv_w: DeviceBuffer, // BF16 [3*1152, 1152]
    qkv_b: DeviceBuffer, // FP32 [3*1152]
    proj_w: DeviceBuffer, // BF16 [1152, 1152]
    proj_b: DeviceBuffer, // FP32 [1152]
    norm2_w: DeviceBuffer,
    norm2_b: DeviceBuffer,
    fc1_w: DeviceBuffer, // BF16 [4304, 1152]
    fc1_b: DeviceBuffer, // FP32 [4304]
    fc2_w: DeviceBuffer, // BF16 [1152, 4304]
    fc2_b: DeviceBuffer, // FP32 [1152]
}

/// Host-only structural validation report for a `vision.safetensors` sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VisionSafetensorsInfo {
    pub tensor_count: usize,
    pub total_vram_bytes: usize,
    pub depth: usize,
}

pub struct NativeVisionEngine {
    stream: Stream,
    blas: Cublas,
    patch_w: DeviceBuffer, // BF16 [1152, 1536]
    patch_b: DeviceBuffer, // FP32 [1152]
    pos_embed: DeviceBuffer, // BF16 [2304, 1152]
    blocks: Vec<VisionBlockWeights>,
    merger_norm_w: DeviceBuffer, // FP32 [1152]
    merger_norm_b: DeviceBuffer, // FP32 [1152]
    merger_fc1_w: DeviceBuffer, // BF16 [4608, 4608]
    merger_fc1_b: DeviceBuffer, // FP32 [4608]
    merger_fc2_w: DeviceBuffer, // BF16 [2048, 4608]
    merger_fc2_b: DeviceBuffer, // FP32 [2048]
    pub vram_bytes: usize,
}

fn load_bf16_buf(st: &SafeTensors<'_>, name: &str, total: &mut usize) -> Result<DeviceBuffer> {
    let t = st.tensor(name).with_context(|| format!("missing vision tensor {name}"))?;
    let bytes = match t.dtype() {
        Dtype::BF16 => t.data().to_vec(),
        Dtype::F32 => {
            let mut out = Vec::with_capacity(t.data().len() / 2);
            for ch in t.data().chunks_exact(4) {
                let f = f32::from_le_bytes(ch.try_into().unwrap());
                let bf = half::bf16::from_f32(f).to_bits();
                out.extend_from_slice(&bf.to_le_bytes());
            }
            out
        }
        other => anyhow::bail!("vision tensor {name} unexpected dtype {other:?}"),
    };
    *total += bytes.len();
    DeviceBuffer::from_slice(&bytes)
}

fn load_f32_buf(st: &SafeTensors<'_>, name: &str, total: &mut usize) -> Result<DeviceBuffer> {
    let t = st.tensor(name).with_context(|| format!("missing vision tensor {name}"))?;
    let vals: Vec<f32> = match t.dtype() {
        Dtype::F32 => t
            .data()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        Dtype::BF16 => t
            .data()
            .chunks_exact(2)
            .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
            .collect(),
        other => anyhow::bail!("vision tensor {name} unexpected dtype {other:?}"),
    };
    *total += vals.len() * 4;
    DeviceBuffer::from_slice(&vals)
}

impl NativeVisionEngine {
    /// Validate `vision.safetensors` tensor names, dtypes, shapes, and finiteness on CPU (0 GPU usage).
    pub fn validate_safetensors(path: &Path) -> Result<VisionSafetensorsInfo> {
        let file = File::open(path).with_context(|| format!("opening vision sidecar {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap).context("deserializing vision.safetensors")?;

        let mut total_vram = 0usize;
        let check_bf16 = |name: &str, expected_elems: usize, total: &mut usize| -> Result<()> {
            let t = st.tensor(name).with_context(|| format!("missing vision tensor {name}"))?;
            let elems: usize = t.shape().iter().product();
            ensure!(elems == expected_elems, "vision tensor {name} elems {elems} != {expected_elems} (shape {:?})", t.shape());
            ensure!(matches!(t.dtype(), Dtype::BF16 | Dtype::F32), "vision tensor {name} unexpected dtype {:?}", t.dtype());
            *total += elems * 2;
            Ok(())
        };
        let check_f32 = |name: &str, expected_elems: usize, total: &mut usize| -> Result<()> {
            let t = st.tensor(name).with_context(|| format!("missing vision tensor {name}"))?;
            let elems: usize = t.shape().iter().product();
            ensure!(elems == expected_elems, "vision tensor {name} elems {elems} != {expected_elems} (shape {:?})", t.shape());
            match t.dtype() {
                Dtype::F32 => {
                    for ch in t.data().chunks_exact(4) {
                        let v = f32::from_le_bytes(ch.try_into().unwrap());
                        ensure!(v.is_finite(), "non-finite value in vision tensor {name}");
                    }
                }
                Dtype::BF16 => {
                    for ch in t.data().chunks_exact(2) {
                        let v = half::bf16::from_bits(u16::from_le_bytes([ch[0], ch[1]])).to_f32();
                        ensure!(v.is_finite(), "non-finite value in vision tensor {name}");
                    }
                }
                other => anyhow::bail!("vision tensor {name} unexpected dtype {other:?}"),
            }
            *total += elems * 4;
            Ok(())
        };

        check_bf16("patch_embed.proj.weight", VIS_DIM * VIS_PATCH_DIM, &mut total_vram)?;
        check_f32("patch_embed.proj.bias", VIS_DIM, &mut total_vram)?;
        check_bf16("pos_embed.weight", VIS_GRID_SIDE * VIS_GRID_SIDE * VIS_DIM, &mut total_vram)?;
        for i in 0..VIS_DEPTH {
            let p = format!("blocks.{i}");
            check_f32(&format!("{p}.norm1.weight"), VIS_DIM, &mut total_vram)?;
            check_f32(&format!("{p}.norm1.bias"), VIS_DIM, &mut total_vram)?;
            check_bf16(&format!("{p}.attn.qkv.weight"), 3 * VIS_DIM * VIS_DIM, &mut total_vram)?;
            check_f32(&format!("{p}.attn.qkv.bias"), 3 * VIS_DIM, &mut total_vram)?;
            check_bf16(&format!("{p}.attn.proj.weight"), VIS_DIM * VIS_DIM, &mut total_vram)?;
            check_f32(&format!("{p}.attn.proj.bias"), VIS_DIM, &mut total_vram)?;
            check_f32(&format!("{p}.norm2.weight"), VIS_DIM, &mut total_vram)?;
            check_f32(&format!("{p}.norm2.bias"), VIS_DIM, &mut total_vram)?;
            check_bf16(&format!("{p}.mlp.linear_fc1.weight"), VIS_MLP_DIM * VIS_DIM, &mut total_vram)?;
            check_f32(&format!("{p}.mlp.linear_fc1.bias"), VIS_MLP_DIM, &mut total_vram)?;
            check_bf16(&format!("{p}.mlp.linear_fc2.weight"), VIS_DIM * VIS_MLP_DIM, &mut total_vram)?;
            check_f32(&format!("{p}.mlp.linear_fc2.bias"), VIS_DIM, &mut total_vram)?;
        }
        check_f32("merger.norm.weight", VIS_DIM, &mut total_vram)?;
        check_f32("merger.norm.bias", VIS_DIM, &mut total_vram)?;
        check_bf16("merger.linear_fc1.weight", VIS_MERGED_DIM * VIS_MERGED_DIM, &mut total_vram)?;
        check_f32("merger.linear_fc1.bias", VIS_MERGED_DIM, &mut total_vram)?;
        check_bf16("merger.linear_fc2.weight", VIS_OUT_DIM * VIS_MERGED_DIM, &mut total_vram)?;
        check_f32("merger.linear_fc2.bias", VIS_OUT_DIM, &mut total_vram)?;

        Ok(VisionSafetensorsInfo {
            tensor_count: st.len(),
            total_vram_bytes: total_vram,
            depth: VIS_DEPTH,
        })
    }

    pub fn load(path: &Path) -> Result<Self> {
        Self::validate_safetensors(path)?;
        let file = File::open(path).with_context(|| format!("opening vision sidecar {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap).context("deserializing vision.safetensors")?;

        let stream = Stream::new()?;
        let blas = Cublas::new(&stream)?;
        let mut vram = 0usize;

        let patch_w = load_bf16_buf(&st, "patch_embed.proj.weight", &mut vram)?;
        let patch_b = load_f32_buf(&st, "patch_embed.proj.bias", &mut vram)?;
        let pos_embed = load_bf16_buf(&st, "pos_embed.weight", &mut vram)?;

        let mut blocks = Vec::with_capacity(VIS_DEPTH);
        for i in 0..VIS_DEPTH {
            let p = format!("blocks.{i}");
            blocks.push(VisionBlockWeights {
                norm1_w: load_f32_buf(&st, &format!("{p}.norm1.weight"), &mut vram)?,
                norm1_b: load_f32_buf(&st, &format!("{p}.norm1.bias"), &mut vram)?,
                qkv_w: load_bf16_buf(&st, &format!("{p}.attn.qkv.weight"), &mut vram)?,
                qkv_b: load_f32_buf(&st, &format!("{p}.attn.qkv.bias"), &mut vram)?,
                proj_w: load_bf16_buf(&st, &format!("{p}.attn.proj.weight"), &mut vram)?,
                proj_b: load_f32_buf(&st, &format!("{p}.attn.proj.bias"), &mut vram)?,
                norm2_w: load_f32_buf(&st, &format!("{p}.norm2.weight"), &mut vram)?,
                norm2_b: load_f32_buf(&st, &format!("{p}.norm2.bias"), &mut vram)?,
                fc1_w: load_bf16_buf(&st, &format!("{p}.mlp.linear_fc1.weight"), &mut vram)?,
                fc1_b: load_f32_buf(&st, &format!("{p}.mlp.linear_fc1.bias"), &mut vram)?,
                fc2_w: load_bf16_buf(&st, &format!("{p}.mlp.linear_fc2.weight"), &mut vram)?,
                fc2_b: load_f32_buf(&st, &format!("{p}.mlp.linear_fc2.bias"), &mut vram)?,
            });
        }

        let merger_norm_w = load_f32_buf(&st, "merger.norm.weight", &mut vram)?;
        let merger_norm_b = load_f32_buf(&st, "merger.norm.bias", &mut vram)?;
        let merger_fc1_w = load_bf16_buf(&st, "merger.linear_fc1.weight", &mut vram)?;
        let merger_fc1_b = load_f32_buf(&st, "merger.linear_fc1.bias", &mut vram)?;
        let merger_fc2_w = load_bf16_buf(&st, "merger.linear_fc2.weight", &mut vram)?;
        let merger_fc2_b = load_f32_buf(&st, "merger.linear_fc2.bias", &mut vram)?;
        stream.synchronize()?;

        Ok(Self {
            stream,
            blas,
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
            vram_bytes: vram,
        })
    }

    /// Run exact `Qwen4MoeVisionModel` forward pass on pre-packed `[N, 1536]` patches and `grid_thw = [T, H, W]`.
    /// Returns `[N / 4 * 2048]` BF16 embeddings (`u16` bits).
    pub fn encode_patches_bf16(&mut self, patches_f32: &[f32], grid_thw: [i32; 3]) -> Result<Vec<u16>> {
        let (t, h, w) = (grid_thw[0] as usize, grid_thw[1] as usize, grid_thw[2] as usize);
        ensure!(t > 0 && h > 0 && w > 0 && h % VIS_MERGE == 0 && w % VIS_MERGE == 0, "invalid grid_thw {grid_thw:?}");
        let n = t * h * w;
        ensure!(patches_f32.len() == n * VIS_PATCH_DIM, "patches len {} != {}", patches_f32.len(), n * VIS_PATCH_DIM);
        let n_merged = n / (VIS_MERGE * VIS_MERGE);

        let (idx4_h, w4_h, cos_h, sin_h, seg_bounds_h) = build_vision_geometry(t, h, w);
        let patches_bf16: Vec<u16> = patches_f32.iter().map(|&v| half::bf16::from_f32(v).to_bits()).collect();
        let d_patches = DeviceBuffer::from_slice(&patches_bf16)?;
        let d_idx4 = DeviceBuffer::from_slice(&idx4_h)?;
        let d_w4 = DeviceBuffer::from_slice(&w4_h)?;
        let d_cos = DeviceBuffer::from_slice(&cos_h)?;
        let d_sin = DeviceBuffer::from_slice(&sin_h)?;
        let d_seg = DeviceBuffer::from_slice(&seg_bounds_h)?;

        // Single contiguous GPU scratch slab (1 cudaMalloc/cudaFree instead of 15;
        // 0 bytes persistent activation VRAM between calls).
        let align256 = |x: usize| (x + 255) & !255;
        let sz_x = align256(n * VIS_DIM * 4);
        let sz_norm = align256(n * VIS_DIM * 2);
        let sz_qkv = align256(n * 3 * VIS_DIM * 4);
        let sz_q = align256(n * VIS_DIM * 4);
        let sz_k = align256(n * VIS_DIM * 4);
        let sz_v = align256(n * VIS_DIM * 4);
        let sz_attn = align256(n * VIS_DIM * 4);
        let sz_proj = align256(n * VIS_DIM * 4);
        let sz_mlp = align256((n * VIS_MLP_DIM * 4).max(n_merged * VIS_MERGED_DIM * 4));
        let sz_mlp_bf16 = align256((n * VIS_MLP_DIM * 2).max(n_merged * VIS_MERGED_DIM * 2));
        let sz_out = align256(n_merged * VIS_OUT_DIM * 4);
        let sz_out_bf16 = align256(n_merged * VIS_OUT_DIM * 2);
        let mut off = 0usize;
        let mut take = |sz: usize| -> usize { let o = off; off += sz; o };
        let o_x = take(sz_x);
        let o_norm = take(sz_norm);
        let o_qkv = take(sz_qkv);
        let o_q = take(sz_q);
        let o_k = take(sz_k);
        let o_v = take(sz_v);
        let o_attn = take(sz_attn);
        let o_proj = take(sz_proj);
        let o_mlp = take(sz_mlp);
        let o_mlp_bf16 = take(sz_mlp_bf16);
        let o_out = take(sz_out);
        let o_out_bf16 = take(sz_out_bf16);
        let slab = DeviceBuffer::alloc(off)?;
        let ptr_f = |o: usize| unsafe { (slab.ptr() as *mut u8).add(o) as *mut f32 };
        let ptr_u = |o: usize| unsafe { (slab.ptr() as *mut u8).add(o) as *mut u16 };
        let (p_x, p_norm, p_qkv, p_q, p_k, p_v, p_attn, p_proj, p_mlp, p_mlp_bf16, p_out, p_out_bf16) = (
            ptr_f(o_x), ptr_u(o_norm), ptr_f(o_qkv), ptr_f(o_q), ptr_f(o_k), ptr_f(o_v),
            ptr_f(o_attn), ptr_f(o_proj), ptr_f(o_mlp), ptr_u(o_mlp_bf16), ptr_f(o_out), ptr_u(o_out_bf16),
        );

        let st = self.stream.raw();
        let scale = 1.0f32 / (VIS_HEAD_DIM as f32).sqrt();

        // 1. PatchEmbed Conv3d == GEMM [N, 1536] @ [1152, 1536]^T + bias
        self.blas.gemm_bf16_f32_nt(
            n, VIS_DIM, VIS_PATCH_DIM,
            d_patches.as_ptr(), VIS_PATCH_DIM,
            self.patch_w.as_ptr(), VIS_PATCH_DIM,
            p_x, VIS_DIM, 0.0,
        )?;
        kcheck(unsafe { ffi::zf_mm_bias_add(p_x, self.patch_b.as_ptr(), n as i32, VIS_DIM as i32, st) }, "patch bias")?;

        // 2. Add 4-tap bilinear interpolated learned pos_embed
        kcheck(
            unsafe {
                ffi::zf_mm_vision_pos_embed_add(
                    p_x, self.pos_embed.as_ptr(), d_idx4.as_ptr(), d_w4.as_ptr(),
                    n as i32, VIS_DIM as i32, st,
                )
            },
            "vision pos_embed",
        )?;

        // 3. 27 ViT blocks
        for blk in &self.blocks {
            kcheck(
                unsafe {
                    ffi::zf_mm_layernorm_bf16(
                        p_x, blk.norm1_w.as_ptr(), blk.norm1_b.as_ptr(),
                        n as i32, VIS_DIM as i32, VIS_EPS, p_norm, st,
                    )
                },
                "vis norm1",
            )?;
            self.blas.gemm_bf16_f32_nt(
                n, 3 * VIS_DIM, VIS_DIM,
                p_norm, VIS_DIM,
                blk.qkv_w.as_ptr(), VIS_DIM,
                p_qkv, 3 * VIS_DIM, 0.0,
            )?;
            kcheck(
                unsafe {
                    ffi::zf_mm_vision_qkv_rope_split(
                        p_qkv, blk.qkv_b.as_ptr(), d_cos.as_ptr(), d_sin.as_ptr(),
                        n as i32, VIS_HEADS as i32, VIS_HEAD_DIM as i32,
                        p_q, p_k, p_v, st,
                    )
                },
                "vis qkv rope",
            )?;
            kcheck(
                unsafe {
                    ffi::zf_mm_varlen_mha_bidir(
                        p_q, p_k, p_v, d_seg.as_ptr(),
                        n as i32, VIS_HEADS as i32, VIS_HEAD_DIM as i32, scale, p_attn, st,
                    )
                },
                "vis mha",
            )?;
            kcheck(unsafe { ffi::zf_mm_f32_to_bf16(p_attn, p_norm, (n * VIS_DIM) as i64, st) }, "vis attn bf16")?;
            self.blas.gemm_bf16_f32_nt(
                n, VIS_DIM, VIS_DIM,
                p_norm, VIS_DIM,
                blk.proj_w.as_ptr(), VIS_DIM,
                p_proj, VIS_DIM, 0.0,
            )?;
            kcheck(
                unsafe {
                    ffi::zf_mm_residual_add_bias(p_x, p_proj, blk.proj_b.as_ptr(), n as i32, VIS_DIM as i32, st)
                },
                "vis attn res",
            )?;
            kcheck(
                unsafe {
                    ffi::zf_mm_layernorm_bf16(
                        p_x, blk.norm2_w.as_ptr(), blk.norm2_b.as_ptr(),
                        n as i32, VIS_DIM as i32, VIS_EPS, p_norm, st,
                    )
                },
                "vis norm2",
            )?;
            self.blas.gemm_bf16_f32_nt(
                n, VIS_MLP_DIM, VIS_DIM,
                p_norm, VIS_DIM,
                blk.fc1_w.as_ptr(), VIS_DIM,
                p_mlp, VIS_MLP_DIM, 0.0,
            )?;
            kcheck(
                unsafe {
                    ffi::zf_mm_gelu_bias_to_bf16(
                        p_mlp, blk.fc1_b.as_ptr(), n as i32, VIS_MLP_DIM as i32, 1,
                        p_mlp_bf16, st,
                    )
                },
                "vis mlp gelu",
            )?;
            self.blas.gemm_bf16_f32_nt(
                n, VIS_DIM, VIS_MLP_DIM,
                p_mlp_bf16, VIS_MLP_DIM,
                blk.fc2_w.as_ptr(), VIS_MLP_DIM,
                p_proj, VIS_DIM, 0.0,
            )?;
            kcheck(
                unsafe {
                    ffi::zf_mm_residual_add_bias(p_x, p_proj, blk.fc2_b.as_ptr(), n as i32, VIS_DIM as i32, st)
                },
                "vis mlp res",
            )?;
        }

        // 4. PatchMerger: LayerNorm(1152) per patch -> view [n_merged, 4608] -> fc1 -> exact GELU -> fc2 -> BF16 [n_merged, 2048]
        kcheck(
            unsafe {
                ffi::zf_mm_layernorm_bf16(
                    p_x, self.merger_norm_w.as_ptr(), self.merger_norm_b.as_ptr(),
                    n as i32, VIS_DIM as i32, VIS_EPS, p_norm, st,
                )
            },
            "vis merger norm",
        )?;
        self.blas.gemm_bf16_f32_nt(
            n_merged, VIS_MERGED_DIM, VIS_MERGED_DIM,
            p_norm, VIS_MERGED_DIM,
            self.merger_fc1_w.as_ptr(), VIS_MERGED_DIM,
            p_mlp, VIS_MERGED_DIM, 0.0,
        )?;
        kcheck(
            unsafe {
                ffi::zf_mm_gelu_bias_to_bf16(
                    p_mlp, self.merger_fc1_b.as_ptr(), n_merged as i32, VIS_MERGED_DIM as i32, 0,
                    p_mlp_bf16, st,
                )
            },
            "vis merger gelu",
        )?;
        self.blas.gemm_bf16_f32_nt(
            n_merged, VIS_OUT_DIM, VIS_MERGED_DIM,
            p_mlp_bf16, VIS_MERGED_DIM,
            self.merger_fc2_w.as_ptr(), VIS_MERGED_DIM,
            p_out, VIS_OUT_DIM, 0.0,
        )?;
        kcheck(
            unsafe { ffi::zf_mm_bias_add(p_out, self.merger_fc2_b.as_ptr(), n_merged as i32, VIS_OUT_DIM as i32, st) },
            "vis merger fc2 bias",
        )?;
        kcheck(
            unsafe { ffi::zf_mm_f32_to_bf16(p_out, p_out_bf16, (n_merged * VIS_OUT_DIM) as i64, st) },
            "vis out bf16",
        )?;

        let mut host_bf16 = vec![0u16; n_merged * VIS_OUT_DIM];
        unsafe { self.stream.d2h(host_bf16.as_mut_ptr().cast(), p_out_bf16.cast(), host_bf16.len() * 2)? };
        self.stream.synchronize()?;
        drop(slab);
        Ok(host_bf16)
    }

    /// Decode a local image file via ffmpeg, smart-resize to multiples of 32, pack patches, and encode natively on GPU.
    pub fn encode_image_path(&mut self, path: &Path, min_pixels: usize, max_pixels: usize) -> Result<([i32; 3], Vec<u16>)> {
        let (orig_w, orig_h) = probe_dimensions(path)?;
        let eff_min = min_pixels.clamp(MIN_IMAGE_MIN_PIXELS, max_pixels.max(MIN_IMAGE_MIN_PIXELS));
        let (rw, rh) = smart_resize(orig_w, orig_h, 32, eff_min, max_pixels);
        let rgb = decode_single_frame_rgb24(path, rw, rh)?;
        // Single image: replicate frame twice for temporal_patch_size=2 -> grid_thw = [1, rh/16, rw/16]
        let frames = [&rgb[..], &rgb[..]];
        let (patches, grid) = pack_rgb_frames_to_patches(&frames, rw, rh);
        let emb = self.encode_patches_bf16(&patches, grid)?;
        Ok((grid, emb))
    }

    /// Decode a local video file via ffmpeg (adaptive FPS, bounded frame count), pack 3D temporal patches, and encode natively.
    pub fn encode_video_path(&mut self, path: &Path, fps: f32, max_frames: usize, max_side: usize) -> Result<([i32; 3], Vec<u16>)> {
        let (orig_w, orig_h, duration) = probe_video_dims_duration(path)?;
        let mut eff_fps = fps;
        if duration > 0.0 && (duration as f32) * eff_fps > max_frames as f32 {
            eff_fps = (max_frames as f32 / duration as f32).max(0.1);
        }
        let scale = (max_side as f64 / orig_w.max(orig_h).max(1) as f64).min(1.0);
        let rw = (((orig_w as f64 * scale).round() as usize).max(32) / 32) * 32;
        let rh = (((orig_h as f64 * scale).round() as usize).max(32) / 32) * 32;
        let mut raw_frames = decode_video_rgb24(path, eff_fps, max_frames, rw, rh)?;
        ensure!(!raw_frames.is_empty(), "ffmpeg decoded 0 video frames from {}", path.display());
        if raw_frames.len() % 2 == 1 {
            let last = raw_frames.last().unwrap().clone();
            raw_frames.push(last);
        }
        let refs: Vec<&[u8]> = raw_frames.iter().map(|v| v.as_slice()).collect();
        let (patches, grid) = pack_rgb_frames_to_patches(&refs, rw, rh);
        let emb = self.encode_patches_bf16(&patches, grid)?;
        Ok((grid, emb))
    }
}

/// Exact Qwen4 vision geometry: 4-tap bilinear align_corners=True pos_embed indices/weights,
/// axial 2D RoPE cos/sin `[N, 72]`, and per-frame bidirectional segment bounds `[N, 2]`.
fn build_vision_geometry(t: usize, h: usize, w: usize) -> (Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<i32>) {
    let n = t * h * w;
    let frame_tokens = h * w;
    let blocks_w = w / VIS_MERGE;

    let mut idx4 = Vec::with_capacity(n * 4);
    let mut w4 = Vec::with_capacity(n * 4);
    let mut cos = Vec::with_capacity(n * VIS_HEAD_DIM);
    let mut sin = Vec::with_capacity(n * VIS_HEAD_DIM);
    let mut seg = Vec::with_capacity(n * 2);

    // Precompute axial RoPE inv_freq: spatial_dim = VIS_HEAD_DIM / 2 = 36 -> 18 freqs each for H and W.
    let spatial_dim = VIS_HEAD_DIM / 2; // 36
    let n_freq = spatial_dim / 2; // 18
    let inv_freq: Vec<f32> = (0..n_freq)
        .map(|i| 1.0f32 / VIS_ROPE_THETA.powf((2 * i) as f32 / (spatial_dim as f32)))
        .collect();

    let axis_taps = |coord: usize, dim_len: usize| -> ([usize; 2], [f32; 2]) {
        // Bilinear align_corners=True mapping [0..dim_len-1] -> [0..VIS_GRID_SIDE-1]
        let pos = if dim_len <= 1 {
            0.0f64
        } else {
            (coord as f64) * ((VIS_GRID_SIDE - 1) as f64) / ((dim_len - 1) as f64)
        };
        let lo = (pos.floor() as usize).min(VIS_GRID_SIDE - 1);
        let hi = (lo + 1).min(VIS_GRID_SIDE - 1);
        let frac = (pos - lo as f64) as f32;
        ([lo, hi], [1.0 - frac, frac])
    };

    for ti in 0..t {
        let seg_start = (ti * frame_tokens) as i32;
        let seg_end = ((ti + 1) * frame_tokens) as i32;
        for within in 0..frame_tokens {
            // Spatial-merge-block order (block_row, block_col, in_row, in_col)
            let in_col = within % VIS_MERGE;
            let in_row = (within / VIS_MERGE) % VIS_MERGE;
            let block_col = (within / (VIS_MERGE * VIS_MERGE)) % blocks_w;
            let block_row = within / (VIS_MERGE * VIS_MERGE * blocks_w);
            let row = block_row * VIS_MERGE + in_row;
            let col = block_col * VIS_MERGE + in_col;

            let (ht, hw) = axis_taps(row, h);
            let (wt, ww) = axis_taps(col, w);
            for hi in 0..2 {
                for wi in 0..2 {
                    idx4.push((ht[hi] * VIS_GRID_SIDE + wt[wi]) as i32);
                    w4.push(hw[hi] * ww[wi]);
                }
            }

            // Axial 2D RoPE: [h_freqs (18), w_freqs (18), h_freqs (18), w_freqs (18)] = 72
            let mut c_half = [0.0f32; 36];
            let mut s_half = [0.0f32; 36];
            for (k, &inv) in inv_freq.iter().enumerate() {
                let ah = (row as f32) * inv;
                let aw = (col as f32) * inv;
                c_half[k] = ah.cos();
                s_half[k] = ah.sin();
                c_half[n_freq + k] = aw.cos();
                s_half[n_freq + k] = aw.sin();
            }
            cos.extend_from_slice(&c_half);
            cos.extend_from_slice(&c_half);
            sin.extend_from_slice(&s_half);
            sin.extend_from_slice(&s_half);

            seg.push(seg_start);
            seg.push(seg_end);
        }
    }
    (idx4, w4, cos, sin, seg)
}

/// Pack even number of RGB24 frames `(rw, rh)` (multiples of 32) into exact Qwen4 spatial-merge-block
/// patch order `[T * grid_h * grid_w, 3 * 2 * 16 * 16]` with `(x/255 - 0.5)/0.5` normalization.
pub fn pack_rgb_frames_to_patches(frames: &[&[u8]], rw: usize, rh: usize) -> (Vec<f32>, [i32; 3]) {
    let grid_t = frames.len() / 2;
    let grid_h = rh / 16;
    let grid_w = rw / 16;
    let blocks_h = grid_h / VIS_MERGE;
    let blocks_w = grid_w / VIS_MERGE;
    let n_patches = grid_t * grid_h * grid_w;
    let mut out = vec![0.0f32; n_patches * VIS_PATCH_DIM];
    let mut p_idx = 0usize;
    for gt in 0..grid_t {
        let f0 = frames[gt * 2];
        let f1 = frames[gt * 2 + 1];
        for bh in 0..blocks_h {
            for bw in 0..blocks_w {
                for mh in 0..VIS_MERGE {
                    for mw in 0..VIS_MERGE {
                        let py0 = (bh * VIS_MERGE + mh) * 16;
                        let px0 = (bw * VIS_MERGE + mw) * 16;
                        let dst = &mut out[p_idx * VIS_PATCH_DIM..(p_idx + 1) * VIS_PATCH_DIM];
                        let mut k = 0usize;
                        for c in 0..3 {
                            for f in [f0, f1] {
                                for dy in 0..16 {
                                    let row_off = (py0 + dy) * rw;
                                    for dx in 0..16 {
                                        let px = f[(row_off + px0 + dx) * 3 + c];
                                        dst[k] = (px as f32) * (2.0 / 255.0) - 1.0;
                                        k += 1;
                                    }
                                }
                            }
                        }
                        p_idx += 1;
                    }
                }
            }
        }
    }
    (out, [grid_t as i32, grid_h as i32, grid_w as i32])
}

fn smart_resize(w: usize, h: usize, factor: usize, min_pixels: usize, max_pixels: usize) -> (usize, usize) {
    let mut rw = ((w + factor / 2) / factor).max(1) * factor;
    let mut rh = ((h + factor / 2) / factor).max(1) * factor;
    if rw * rh > max_pixels {
        let beta = ((w * h) as f64 / max_pixels as f64).sqrt();
        rw = ((w as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
        rh = ((h as f64 / beta / factor as f64).floor() as usize).max(1) * factor;
    } else if rw * rh < min_pixels {
        let beta = (min_pixels as f64 / (w * h).max(1) as f64).sqrt();
        rw = ((w as f64 * beta / factor as f64).ceil() as usize).max(1) * factor;
        rh = ((h as f64 * beta / factor as f64).ceil() as usize).max(1) * factor;
    }
    (rw, rh)
}

fn probe_dimensions(path: &Path) -> Result<(usize, usize)> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x"])
        .arg(path)
        .output()
        .context("running ffprobe")?;
    ensure!(out.status.success(), "ffprobe failed on {}", path.display());
    let s = String::from_utf8_lossy(&out.stdout);
    let (ws, hs) = s.trim().split_once('x').context("unexpected ffprobe dimensions")?;
    Ok((ws.parse()?, hs.parse()?))
}

fn probe_video_dims_duration(path: &Path) -> Result<(usize, usize, f64)> {
    let (w, h) = probe_dimensions(path)?;
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1"])
        .arg(path)
        .output()
        .context("running ffprobe duration")?;
    let dur = String::from_utf8_lossy(&out.stdout).trim().parse::<f64>().unwrap_or(0.0);
    Ok((w, h, dur))
}

// Match HF `Qwen2VLImageProcessorFast` default `Resampling.BICUBIC` rather than nearest/lanczos
// so upscaled small images preserve exact upstream patch distribution (`cos=0.99988` vs HF fast).
fn decode_single_frame_rgb24(path: &Path, rw: usize, rh: usize) -> Result<Vec<u8>> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-vf", &format!("scale={rw}:{rh}:flags=bicubic"), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()
        .context("running ffmpeg image decode")?;
    ensure!(out.status.success(), "ffmpeg image decode failed");
    ensure!(out.stdout.len() == rw * rh * 3, "decoded rgb24 byte count mismatch");
    Ok(out.stdout)
}

fn decode_video_rgb24(path: &Path, fps: f32, max_frames: usize, rw: usize, rh: usize) -> Result<Vec<Vec<u8>>> {
    let vf = format!("fps={fps:.4},scale={rw}:{rh}:flags=bicubic");
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-vf", &vf, "-frames:v", &max_frames.to_string(), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .output()
        .context("running ffmpeg video decode")?;
    ensure!(out.status.success(), "ffmpeg video decode failed");
    let frame_bytes = rw * rh * 3;
    let n = out.stdout.len() / frame_bytes;
    let mut frames = Vec::with_capacity(n);
    for i in 0..n {
        frames.push(out.stdout[i * frame_bytes..(i + 1) * frame_bytes].to_vec());
    }
    Ok(frames)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mission32_smart_resize_small_normal_and_min_pixels_override() {
        let default_max = 2048 * 28 * 28; // 1_605_632

        // 1. Official Qwen4 image shortest_edge = 65536 upscales 64x64 -> 256x256
        //    -> grid_thw = [1, 16, 16] -> 64 merged visual tokens (16x spatial resolution vs 4 tokens).
        let (rw, rh) = smart_resize(64, 64, 32, DEFAULT_IMAGE_MIN_PIXELS, default_max);
        assert_eq!((rw, rh), (256, 256));
        let rgb = vec![128u8; rw * rh * 3];
        let (patches, grid) = pack_rgb_frames_to_patches(&[&rgb[..], &rgb[..]], rw, rh);
        assert_eq!(grid, [1, 16, 16]);
        let merged_tokens = (grid[0] as usize) * ((grid[1] as usize) / VIS_MERGE) * ((grid[2] as usize) / VIS_MERGE);
        assert_eq!(merged_tokens, 64);
        assert_eq!(patches.len(), (grid[0] * grid[1] * grid[2]) as usize * VIS_PATCH_DIM);

        // 2. Normal-resolution images (within [min_pixels, max_pixels]) stay unchanged at 32px alignment.
        assert_eq!(smart_resize(1024, 768, 32, DEFAULT_IMAGE_MIN_PIXELS, default_max), (1024, 768));
        assert_eq!(smart_resize(640, 480, 32, DEFAULT_IMAGE_MIN_PIXELS, default_max), (640, 480));
        // Oversized images still downscale under max_pixels.
        let (lw, lh) = smart_resize(4096, 4096, 32, DEFAULT_IMAGE_MIN_PIXELS, default_max);
        assert!(lw * lh <= default_max && lw % 32 == 0 && lh % 32 == 0);
        assert_eq!((lw, lh), (1248, 1248));

        // 3. Pure parser clamping for ZINFER_IMAGE_MIN_PIXELS (4096..=image_max_pixels).
        assert_eq!(parse_image_min_pixels(None, default_max), 65_536);
        assert_eq!(parse_image_min_pixels(Some("invalid"), default_max), 65_536);
        assert_eq!(parse_image_min_pixels(Some("512"), default_max), 4_096);
        assert_eq!(parse_image_min_pixels(Some("4096"), default_max), 4_096);
        assert_eq!(parse_image_min_pixels(Some("16384"), default_max), 16_384);
        assert_eq!(parse_image_min_pixels(Some("99999999"), default_max), default_max);

        // 4. Live ZINFER_IMAGE_MIN_PIXELS env override with RAII restore guard.
        struct EnvGuard(Option<String>);
        impl Drop for EnvGuard {
            fn drop(&mut self) {
                // SAFETY: Single test in the workspace touching `ZINFER_IMAGE_MIN_PIXELS`.
                unsafe {
                    match &self.0 {
                        Some(v) => std::env::set_var("ZINFER_IMAGE_MIN_PIXELS", v),
                        None => std::env::remove_var("ZINFER_IMAGE_MIN_PIXELS"),
                    }
                }
            }
        }
        let _guard = EnvGuard(std::env::var("ZINFER_IMAGE_MIN_PIXELS").ok());

        unsafe { std::env::remove_var("ZINFER_IMAGE_MIN_PIXELS") };
        assert_eq!(resolve_image_min_pixels(default_max), 65_536);

        unsafe { std::env::set_var("ZINFER_IMAGE_MIN_PIXELS", "4096") };
        let min_override = resolve_image_min_pixels(default_max);
        assert_eq!(min_override, 4_096);
        assert_eq!(smart_resize(64, 64, 32, min_override, default_max), (64, 64));

        unsafe { std::env::set_var("ZINFER_IMAGE_MIN_PIXELS", "1024") };
        assert_eq!(resolve_image_min_pixels(default_max), 4_096);

        unsafe { std::env::set_var("ZINFER_IMAGE_MIN_PIXELS", "999999999") };
        assert_eq!(resolve_image_min_pixels(default_max), default_max);
    }
}
