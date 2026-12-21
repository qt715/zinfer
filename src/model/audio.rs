//! Opt-in native Rust + CUDA `Qwen3OmniMoeAudioEncoder` (AuT 32L + 3x Conv2d TensorCore stem)
//! + `AuT65HzBridge` (13 Hz -> 6.5 Hz residual downsampler + SwiGLU).
//! Off by default — loaded only when `--native-mm --audio-sidecar <path>` is passed.

use crate::cuda::ffi;
use crate::cuda::runtime::{Cublas, DeviceBuffer, Stream, kcheck};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use std::f64::consts::PI;
use std::fs::File;
use std::path::Path;
use std::process::Command;

const AUT_MEL_BINS: usize = 128;
const AUT_N_FFT: usize = 400;
const AUT_HOP: usize = 160;
const AUT_SAMPLE_RATE: usize = 16000;
const AUT_MAX_CHUNK_SAMPLES: usize = 30 * AUT_SAMPLE_RATE;
const AUT_CONV_C: usize = 480;
const AUT_D_MODEL: usize = 1280;
const AUT_HEADS: usize = 20;
const AUT_HEAD_DIM: usize = 64; // 1280 / 20
const AUT_FFN_DIM: usize = 5120;
const AUT_LAYERS: usize = 32;
const AUT_N_WINDOW: usize = 50;
const AUT_N_WINDOW_INFER: usize = 800;
const AUT_MAX_POS: usize = 1500;
const AUT_OUT_DIM: usize = 2048;
const BRIDGE_MID_DIM: usize = 4096;
const AUT_LN_EPS: f32 = 1e-5;
const BRIDGE_EPS: f32 = 1e-6;

struct AutLayerWeights {
    ln1_w: DeviceBuffer,
    ln1_b: DeviceBuffer,
    q_w: DeviceBuffer,
    q_b: DeviceBuffer,
    k_w: DeviceBuffer,
    k_b: DeviceBuffer,
    v_w: DeviceBuffer,
    v_b: DeviceBuffer,
    out_w: DeviceBuffer,
    out_b: DeviceBuffer,
    ln2_w: DeviceBuffer,
    ln2_b: DeviceBuffer,
    fc1_w: DeviceBuffer,
    fc1_b: DeviceBuffer,
    fc2_w: DeviceBuffer,
    fc2_b: DeviceBuffer,
}

struct BridgeWeights {
    ds_norm_w: DeviceBuffer,
    ds_dwconv_w: DeviceBuffer, // BF16 [2048, 1, 5]
    ds_pwproj_w: DeviceBuffer, // BF16 [2048, 2048]
    ds_gate: DeviceBuffer,     // FP32 [2048]
    norm_w: DeviceBuffer,      // FP32 [2048]
    gate_proj_w: DeviceBuffer, // BF16 [4096, 2048]
    up_proj_w: DeviceBuffer,   // BF16 [4096, 2048]
    down_proj_w: DeviceBuffer, // BF16 [2048, 4096]
    residual_gate: f32,
}

pub struct NativeAudioEngine {
    stream: Stream,
    blas: Cublas,
    mel_filters: Vec<f32>, // [201, 128] row-major
    sin_pos: DeviceBuffer, // FP32 [1500, 1280]
    conv1_w: DeviceBuffer, // BF16 [480, 9]
    conv1_b: DeviceBuffer, // FP32 [480]
    conv2_w: DeviceBuffer, // BF16 [480, 480*9]
    conv2_b: DeviceBuffer, // FP32 [480]
    conv3_w: DeviceBuffer, // BF16 [480, 480*9]
    conv3_b: DeviceBuffer, // FP32 [480]
    conv_out_w: DeviceBuffer, // BF16 [1280, 7680]
    layers: Vec<AutLayerWeights>,
    ln_post_w: DeviceBuffer,
    ln_post_b: DeviceBuffer,
    proj1_w: DeviceBuffer,
    proj1_b: DeviceBuffer,
    proj2_w: DeviceBuffer,
    proj2_b: DeviceBuffer,
    bridge: BridgeWeights,
    pub vram_bytes: usize,
}

fn load_bf16(st: &SafeTensors<'_>, name: &str, total: &mut usize) -> Result<DeviceBuffer> {
    let t = st.tensor(name).with_context(|| format!("missing audio tensor {name}"))?;
    let bytes = match t.dtype() {
        Dtype::BF16 => t.data().to_vec(),
        Dtype::F32 => {
            let mut out = Vec::with_capacity(t.data().len() / 2);
            for ch in t.data().chunks_exact(4) {
                let bf = half::bf16::from_f32(f32::from_le_bytes(ch.try_into().unwrap())).to_bits();
                out.extend_from_slice(&bf.to_le_bytes());
            }
            out
        }
        other => anyhow::bail!("audio tensor {name} unexpected dtype {other:?}"),
    };
    *total += bytes.len();
    DeviceBuffer::from_slice(&bytes)
}

fn load_f32_vec(st: &SafeTensors<'_>, name: &str) -> Result<Vec<f32>> {
    let t = st.tensor(name).with_context(|| format!("missing audio tensor {name}"))?;
    Ok(match t.dtype() {
        Dtype::F32 => t.data().chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        Dtype::BF16 => t.data().chunks_exact(2).map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect(),
        other => anyhow::bail!("audio tensor {name} unexpected dtype {other:?}"),
    })
}

fn load_f32_buf(st: &SafeTensors<'_>, name: &str, total: &mut usize) -> Result<DeviceBuffer> {
    let v = load_f32_vec(st, name)?;
    *total += v.len() * 4;
    DeviceBuffer::from_slice(&v)
}

fn build_sinusoids(length: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    let log_inc = (10000.0f64).ln() / ((half - 1) as f64);
    let inv_ts: Vec<f64> = (0..half).map(|i| (-log_inc * (i as f64)).exp()).collect();
    let mut out = vec![0.0f32; length * channels];
    for t in 0..length {
        let row = &mut out[t * channels..(t + 1) * channels];
        for i in 0..half {
            let ang = (t as f64) * inv_ts[i];
            row[i] = ang.sin() as f32;
            row[half + i] = ang.cos() as f32;
        }
    }
    out
}

fn aut_after_cnn_len(input_len: usize, n_window: usize) -> usize {
    let chunk_len = n_window * 2;
    let leave = input_len % chunk_len;
    let tail = if leave == 0 {
        0
    } else {
        let f1 = (leave - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        (f2 - 1) / 2 + 1
    };
    (input_len / chunk_len) * 13 + tail
}

impl NativeAudioEngine {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening audio sidecar {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap).context("deserializing audio.safetensors")?;

        let stream = Stream::new()?;
        let blas = Cublas::new(&stream)?;
        let mut vram = 0usize;

        let mel_filters = load_f32_vec(&st, "mel_filters")?;
        ensure!(mel_filters.len() == (AUT_N_FFT / 2 + 1) * AUT_MEL_BINS, "unexpected mel_filters len {}", mel_filters.len());

        let sin_vec = build_sinusoids(AUT_MAX_POS, AUT_D_MODEL);
        vram += sin_vec.len() * 4;
        let sin_pos = DeviceBuffer::from_slice(&sin_vec)?;

        let conv1_w = load_bf16(&st, "aut.conv2d1.weight", &mut vram)?;
        let conv1_b = load_f32_buf(&st, "aut.conv2d1.bias", &mut vram)?;
        let conv2_w = load_bf16(&st, "aut.conv2d2.weight", &mut vram)?;
        let conv2_b = load_f32_buf(&st, "aut.conv2d2.bias", &mut vram)?;
        let conv3_w = load_bf16(&st, "aut.conv2d3.weight", &mut vram)?;
        let conv3_b = load_f32_buf(&st, "aut.conv2d3.bias", &mut vram)?;
        let conv_out_w = load_bf16(&st, "aut.conv_out.weight", &mut vram)?;

        let mut layers = Vec::with_capacity(AUT_LAYERS);
        for i in 0..AUT_LAYERS {
            let p = format!("aut.layers.{i}");
            layers.push(AutLayerWeights {
                ln1_w: load_f32_buf(&st, &format!("{p}.self_attn_layer_norm.weight"), &mut vram)?,
                ln1_b: load_f32_buf(&st, &format!("{p}.self_attn_layer_norm.bias"), &mut vram)?,
                q_w: load_bf16(&st, &format!("{p}.self_attn.q_proj.weight"), &mut vram)?,
                q_b: load_f32_buf(&st, &format!("{p}.self_attn.q_proj.bias"), &mut vram)?,
                k_w: load_bf16(&st, &format!("{p}.self_attn.k_proj.weight"), &mut vram)?,
                k_b: load_f32_buf(&st, &format!("{p}.self_attn.k_proj.bias"), &mut vram)?,
                v_w: load_bf16(&st, &format!("{p}.self_attn.v_proj.weight"), &mut vram)?,
                v_b: load_f32_buf(&st, &format!("{p}.self_attn.v_proj.bias"), &mut vram)?,
                out_w: load_bf16(&st, &format!("{p}.self_attn.out_proj.weight"), &mut vram)?,
                out_b: load_f32_buf(&st, &format!("{p}.self_attn.out_proj.bias"), &mut vram)?,
                ln2_w: load_f32_buf(&st, &format!("{p}.final_layer_norm.weight"), &mut vram)?,
                ln2_b: load_f32_buf(&st, &format!("{p}.final_layer_norm.bias"), &mut vram)?,
                fc1_w: load_bf16(&st, &format!("{p}.fc1.weight"), &mut vram)?,
                fc1_b: load_f32_buf(&st, &format!("{p}.fc1.bias"), &mut vram)?,
                fc2_w: load_bf16(&st, &format!("{p}.fc2.weight"), &mut vram)?,
                fc2_b: load_f32_buf(&st, &format!("{p}.fc2.bias"), &mut vram)?,
            });
        }

        let ln_post_w = load_f32_buf(&st, "aut.ln_post.weight", &mut vram)?;
        let ln_post_b = load_f32_buf(&st, "aut.ln_post.bias", &mut vram)?;
        let proj1_w = load_bf16(&st, "aut.proj1.weight", &mut vram)?;
        let proj1_b = load_f32_buf(&st, "aut.proj1.bias", &mut vram)?;
        let proj2_w = load_bf16(&st, "aut.proj2.weight", &mut vram)?;
        let proj2_b = load_f32_buf(&st, "aut.proj2.bias", &mut vram)?;

        let rg_vec = load_f32_vec(&st, "bridge.residual_gate")?;
        ensure!(rg_vec.len() == 1, "bridge.residual_gate must be scalar");
        let bridge = BridgeWeights {
            ds_norm_w: load_f32_buf(&st, "bridge.ds_norm.weight", &mut vram)?,
            ds_dwconv_w: load_bf16(&st, "bridge.ds_dwconv.weight", &mut vram)?,
            ds_pwproj_w: load_bf16(&st, "bridge.ds_pwproj.weight", &mut vram)?,
            ds_gate: load_f32_buf(&st, "bridge.ds_gate", &mut vram)?,
            norm_w: load_f32_buf(&st, "bridge.norm.weight", &mut vram)?,
            gate_proj_w: load_bf16(&st, "bridge.gate_proj.weight", &mut vram)?,
            up_proj_w: load_bf16(&st, "bridge.up_proj.weight", &mut vram)?,
            down_proj_w: load_bf16(&st, "bridge.down_proj.weight", &mut vram)?,
            residual_gate: rg_vec[0],
        };
        stream.synchronize()?;

        Ok(Self {
            stream,
            blas,
            mel_filters,
            sin_pos,
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            conv3_w,
            conv3_b,
            conv_out_w,
            layers,
            ln_post_w,
            ln_post_b,
            proj1_w,
            proj1_b,
            proj2_w,
            proj2_b,
            bridge,
            vram_bytes: vram,
        })
    }

    /// Exact Whisper 128-bin log-mel spectrogram matching `WhisperFeatureExtractor(chunk_length=30)`.
    /// Input: 16 kHz mono float32 waveform (<= 30s). Returns `(mel [128, real_len], real_len)`.
    pub fn compute_whisper_mel(&self, wav: &[f32]) -> (Vec<f32>, usize) {
        let max_samples = AUT_MAX_CHUNK_SAMPLES;
        let real_frames = (wav.len().min(max_samples) / AUT_HOP).clamp(50, 3000);
        // Pad waveform to full 30s (480,000 samples) like WhisperFeatureExtractor(padding="max_length"),
        // then slice the first `real_frames` mel frames (matches build_stage1b_audio_corpus.py!).
        let pad_len = AUT_N_FFT / 2; // 200
        let total_padded = max_samples + 2 * pad_len;
        let mut sig = vec![0.0f32; total_padded];
        let copy_n = wav.len().min(max_samples);
        sig[pad_len..pad_len + copy_n].copy_from_slice(&wav[..copy_n]);
        // Reflect padding at start (and end if full-length)
        for i in 0..pad_len {
            let src = (pad_len - i).min(max_samples - 1);
            sig[i] = sig[pad_len + src];
            let src_end = (max_samples - 2).saturating_sub(i);
            sig[pad_len + max_samples + i] = sig[pad_len + src_end];
        }

        // Periodic Hann window of length 400
        let win: Vec<f32> = (0..AUT_N_FFT)
            .map(|n| 0.5 * (1.0 - (2.0 * PI * (n as f64) / (AUT_N_FFT as f64)).cos()) as f32)
            .collect();

        // Precompute DFT basis cos/sin [201, 400] for exact n_fft=400 STFT (fast enough: ~10ms on CPU for 2s!)
        let n_bins = AUT_N_FFT / 2 + 1; // 201
        let mut cos_b = vec![0.0f32; n_bins * AUT_N_FFT];
        let mut sin_b = vec![0.0f32; n_bins * AUT_N_FFT];
        for k in 0..n_bins {
            let w_k = 2.0 * PI * (k as f64) / (AUT_N_FFT as f64);
            for n in 0..AUT_N_FFT {
                let a = w_k * (n as f64);
                cos_b[k * AUT_N_FFT + n] = a.cos() as f32 * win[n];
                sin_b[k * AUT_N_FFT + n] = -a.sin() as f32 * win[n];
            }
        }

        // Compute log-mel over ALL 3000 frames? Only active frames + global max over 3000 frames:
        // Wait: padded trailing silence is 0.0 -> power=0 -> log10(1e-10) = -10, never exceeds active max!
        // So computing only `real_frames` gives the EXACT same global max_val!
        let mut mel = vec![0.0f32; AUT_MEL_BINS * real_frames];
        let mut power = vec![0.0f32; n_bins];
        let mut max_log = f32::NEG_INFINITY;
        for f in 0..real_frames {
            let base = f * AUT_HOP;
            let frame = &sig[base..base + AUT_N_FFT];
            for k in 0..n_bins {
                let cb = &cos_b[k * AUT_N_FFT..(k + 1) * AUT_N_FFT];
                let sb = &sin_b[k * AUT_N_FFT..(k + 1) * AUT_N_FFT];
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for n in 0..AUT_N_FFT {
                    let x = frame[n];
                    re += x * cb[n];
                    im += x * sb[n];
                }
                power[k] = re * re + im * im;
            }
            for m in 0..AUT_MEL_BINS {
                let mut s = 0.0f32;
                for k in 0..n_bins {
                    s += power[k] * self.mel_filters[k * AUT_MEL_BINS + m];
                }
                let lv = s.max(1e-10).log10();
                if lv > max_log {
                    max_log = lv;
                }
                mel[m * real_frames + f] = lv;
            }
        }
        let floor_val = max_log - 8.0;
        for v in &mut mel {
            *v = (v.max(floor_val) + 4.0) / 4.0;
        }
        (mel, real_frames)
    }

    /// Run exact AuT 13 Hz encoder on `[128, mel_len]` row-major mel features -> FP32 `[T_13hz, 2048]` on GPU.
    fn encode_mel_13hz_gpu(&mut self, mel: &[f32], mel_len: usize) -> Result<(DeviceBuffer, usize)> {
        ensure!(mel.len() == AUT_MEL_BINS * mel_len && mel_len > 0, "invalid mel shape");
        let chunk_len = AUT_N_WINDOW * 2; // 100
        let n_chunks = mel_len.div_ceil(chunk_len);
        let chunk_lens: Vec<usize> = (0..n_chunks)
            .map(|c| if c + 1 == n_chunks && mel_len % chunk_len != 0 { mel_len % chunk_len } else { chunk_len })
            .collect();
        let max_c = *chunk_lens.iter().max().unwrap();

        // Pack padded chunks into NHWC [B, H=128, W=max_c, C=1]
        let mut padded_nhwc = vec![0.0f32; n_chunks * AUT_MEL_BINS * max_c];
        for (ci, &cl) in chunk_lens.iter().enumerate() {
            let t0 = ci * chunk_len;
            for f in 0..AUT_MEL_BINS {
                let src = &mel[f * mel_len + t0..f * mel_len + t0 + cl];
                let dst = &mut padded_nhwc[(ci * AUT_MEL_BINS + f) * max_c..(ci * AUT_MEL_BINS + f) * max_c + cl];
                dst.copy_from_slice(src);
            }
        }

        let (h1, w1) = ((AUT_MEL_BINS + 1) / 2, (max_c + 1) / 2); // 64, 50
        let (h2, w2) = ((h1 + 1) / 2, (w1 + 1) / 2);             // 32, 25
        let (h3, w3) = ((h2 + 1) / 2, (w2 + 1) / 2);             // 16, 13
        let st = self.stream.raw();

        // 3x Conv2d via im2col + Blackwell BF16 Tensor Core GEMM + GELU
        let d_in0 = DeviceBuffer::from_slice(&padded_nhwc)?;
        let d_col1 = DeviceBuffer::alloc(n_chunks * h1 * w1 * 9 * 2)?;
        let d_c1 = DeviceBuffer::alloc(n_chunks * h1 * w1 * AUT_CONV_C * 4)?;
        kcheck(unsafe { ffi::zf_mm_im2col_3x3_s2_bf16(d_in0.as_ptr(), n_chunks as i32, AUT_MEL_BINS as i32, max_c as i32, 1, h1 as i32, w1 as i32, d_col1.as_ptr(), st) }, "aut im2col1")?;
        self.blas.gemm_bf16_f32_nt(n_chunks * h1 * w1, AUT_CONV_C, 9, d_col1.as_ptr(), 9, self.conv1_w.as_ptr(), 9, d_c1.as_ptr(), AUT_CONV_C, 0.0)?;
        kcheck(unsafe { ffi::zf_mm_gelu_bias_inplace(d_c1.as_ptr(), self.conv1_b.as_ptr(), (n_chunks * h1 * w1) as i32, AUT_CONV_C as i32, st) }, "aut conv1 gelu")?;
        drop(d_in0);
        drop(d_col1);

        let d_col2 = DeviceBuffer::alloc(n_chunks * h2 * w2 * (AUT_CONV_C * 9) * 2)?;
        let d_c2 = DeviceBuffer::alloc(n_chunks * h2 * w2 * AUT_CONV_C * 4)?;
        kcheck(unsafe { ffi::zf_mm_im2col_3x3_s2_bf16(d_c1.as_ptr(), n_chunks as i32, h1 as i32, w1 as i32, AUT_CONV_C as i32, h2 as i32, w2 as i32, d_col2.as_ptr(), st) }, "aut im2col2")?;
        self.blas.gemm_bf16_f32_nt(n_chunks * h2 * w2, AUT_CONV_C, AUT_CONV_C * 9, d_col2.as_ptr(), AUT_CONV_C * 9, self.conv2_w.as_ptr(), AUT_CONV_C * 9, d_c2.as_ptr(), AUT_CONV_C, 0.0)?;
        kcheck(unsafe { ffi::zf_mm_gelu_bias_inplace(d_c2.as_ptr(), self.conv2_b.as_ptr(), (n_chunks * h2 * w2) as i32, AUT_CONV_C as i32, st) }, "aut conv2 gelu")?;
        drop(d_c1);
        drop(d_col2);

        let d_col3 = DeviceBuffer::alloc(n_chunks * h3 * w3 * (AUT_CONV_C * 9) * 2)?;
        let d_c3 = DeviceBuffer::alloc(n_chunks * h3 * w3 * AUT_CONV_C * 4)?;
        kcheck(unsafe { ffi::zf_mm_im2col_3x3_s2_bf16(d_c2.as_ptr(), n_chunks as i32, h2 as i32, w2 as i32, AUT_CONV_C as i32, h3 as i32, w3 as i32, d_col3.as_ptr(), st) }, "aut im2col3")?;
        self.blas.gemm_bf16_f32_nt(n_chunks * h3 * w3, AUT_CONV_C, AUT_CONV_C * 9, d_col3.as_ptr(), AUT_CONV_C * 9, self.conv3_w.as_ptr(), AUT_CONV_C * 9, d_c3.as_ptr(), AUT_CONV_C, 0.0)?;
        kcheck(unsafe { ffi::zf_mm_gelu_bias_inplace(d_c3.as_ptr(), self.conv3_b.as_ptr(), (n_chunks * h3 * w3) as i32, AUT_CONV_C as i32, st) }, "aut conv3 gelu")?;
        drop(d_c2);
        drop(d_col3);

        // Permute [B, F=16, T=w3, C=480] -> [B*w3, C*F=7680] BF16 -> conv_out [B*w3, 1280]
        let flat_in_dim = AUT_CONV_C * h3;
        let d_postconv_bf16 = DeviceBuffer::alloc(n_chunks * w3 * flat_in_dim * 2)?;
        let d_padded_emb = DeviceBuffer::alloc(n_chunks * w3 * AUT_D_MODEL * 4)?;
        kcheck(unsafe { ffi::zf_mm_aut_postconv_pack_bf16(d_c3.as_ptr(), n_chunks as i32, h3 as i32, w3 as i32, AUT_CONV_C as i32, d_postconv_bf16.as_ptr(), st) }, "aut postconv pack")?;
        drop(d_c3);
        self.blas.gemm_bf16_f32_nt(n_chunks * w3, AUT_D_MODEL, flat_in_dim, d_postconv_bf16.as_ptr(), flat_in_dim, self.conv_out_w.as_ptr(), flat_in_dim, d_padded_emb.as_ptr(), AUT_D_MODEL, 0.0)?;
        drop(d_postconv_bf16);

        // Valid indices + sinusoidal pos_embed + gather
        let mut valid_idx = Vec::new();
        for (ci, &cl) in chunk_lens.iter().enumerate() {
            let valid_t = aut_after_cnn_len(cl, AUT_N_WINDOW);
            for t_i in 0..valid_t {
                valid_idx.push((ci * w3 + t_i) as i32);
            }
        }
        let n_valid = valid_idx.len();
        let d_valid = DeviceBuffer::from_slice(&valid_idx)?;
        let d_x = DeviceBuffer::alloc(n_valid * AUT_D_MODEL * 4)?;
        kcheck(unsafe { ffi::zf_mm_aut_pos_gather(d_padded_emb.as_ptr(), self.sin_pos.as_ptr(), d_valid.as_ptr(), n_valid as i32, w3 as i32, AUT_D_MODEL as i32, d_x.as_ptr(), st) }, "aut pos gather")?;
        drop(d_padded_emb);

        // Windowed bidirectional segment bounds (`n_window_infer = 800`, ratio = 8 -> window = w3 * 8)
        let win_after = w3 * (AUT_N_WINDOW_INFER / (AUT_N_WINDOW * 2));
        let mut seg_bounds = Vec::with_capacity(n_valid * 2);
        let mut cur = 0usize;
        while cur < n_valid {
            let end = (cur + win_after).min(n_valid);
            for _ in cur..end {
                seg_bounds.push(cur as i32);
                seg_bounds.push(end as i32);
            }
            cur = end;
        }
        let d_seg = DeviceBuffer::from_slice(&seg_bounds)?;

        // 32 AuT Transformer layers
        let d_norm_bf16 = DeviceBuffer::alloc(n_valid * AUT_D_MODEL * 2)?;
        let d_q = DeviceBuffer::alloc(n_valid * AUT_D_MODEL * 4)?;
        let d_k = DeviceBuffer::alloc(n_valid * AUT_D_MODEL * 4)?;
        let d_v = DeviceBuffer::alloc(n_valid * AUT_D_MODEL * 4)?;
        let d_attn = DeviceBuffer::alloc(n_valid * AUT_D_MODEL * 4)?;
        let d_attn_bf16 = DeviceBuffer::alloc(n_valid * AUT_D_MODEL * 2)?;
        let d_proj = DeviceBuffer::alloc(n_valid * AUT_D_MODEL * 4)?;
        let d_ffn = DeviceBuffer::alloc(n_valid * AUT_FFN_DIM * 4)?;
        let d_ffn_bf16 = DeviceBuffer::alloc(n_valid * AUT_FFN_DIM * 2)?;
        let scale = 1.0f32 / (AUT_HEAD_DIM as f32).sqrt();

        for l in &self.layers {
            kcheck(unsafe { ffi::zf_mm_layernorm_bf16(d_x.as_ptr(), l.ln1_w.as_ptr(), l.ln1_b.as_ptr(), n_valid as i32, AUT_D_MODEL as i32, AUT_LN_EPS, d_norm_bf16.as_ptr(), st) }, "aut ln1")?;
            self.blas.gemm_bf16_f32_nt(n_valid, AUT_D_MODEL, AUT_D_MODEL, d_norm_bf16.as_ptr(), AUT_D_MODEL, l.q_w.as_ptr(), AUT_D_MODEL, d_q.as_ptr(), AUT_D_MODEL, 0.0)?;
            kcheck(unsafe { ffi::zf_mm_bias_add(d_q.as_ptr(), l.q_b.as_ptr(), n_valid as i32, AUT_D_MODEL as i32, st) }, "aut q bias")?;
            self.blas.gemm_bf16_f32_nt(n_valid, AUT_D_MODEL, AUT_D_MODEL, d_norm_bf16.as_ptr(), AUT_D_MODEL, l.k_w.as_ptr(), AUT_D_MODEL, d_k.as_ptr(), AUT_D_MODEL, 0.0)?;
            kcheck(unsafe { ffi::zf_mm_bias_add(d_k.as_ptr(), l.k_b.as_ptr(), n_valid as i32, AUT_D_MODEL as i32, st) }, "aut k bias")?;
            self.blas.gemm_bf16_f32_nt(n_valid, AUT_D_MODEL, AUT_D_MODEL, d_norm_bf16.as_ptr(), AUT_D_MODEL, l.v_w.as_ptr(), AUT_D_MODEL, d_v.as_ptr(), AUT_D_MODEL, 0.0)?;
            kcheck(unsafe { ffi::zf_mm_bias_add(d_v.as_ptr(), l.v_b.as_ptr(), n_valid as i32, AUT_D_MODEL as i32, st) }, "aut v bias")?;
            kcheck(unsafe { ffi::zf_mm_varlen_mha_bidir(d_q.as_ptr(), d_k.as_ptr(), d_v.as_ptr(), d_seg.as_ptr(), n_valid as i32, AUT_HEADS as i32, AUT_HEAD_DIM as i32, scale, d_attn.as_ptr(), st) }, "aut mha")?;
            kcheck(unsafe { ffi::zf_mm_f32_to_bf16(d_attn.as_ptr(), d_attn_bf16.as_ptr(), (n_valid * AUT_D_MODEL) as i64, st) }, "aut attn bf16")?;
            self.blas.gemm_bf16_f32_nt(n_valid, AUT_D_MODEL, AUT_D_MODEL, d_attn_bf16.as_ptr(), AUT_D_MODEL, l.out_w.as_ptr(), AUT_D_MODEL, d_proj.as_ptr(), AUT_D_MODEL, 0.0)?;
            kcheck(unsafe { ffi::zf_mm_residual_add_bias(d_x.as_ptr(), d_proj.as_ptr(), l.out_b.as_ptr(), n_valid as i32, AUT_D_MODEL as i32, st) }, "aut attn res")?;

            kcheck(unsafe { ffi::zf_mm_layernorm_bf16(d_x.as_ptr(), l.ln2_w.as_ptr(), l.ln2_b.as_ptr(), n_valid as i32, AUT_D_MODEL as i32, AUT_LN_EPS, d_norm_bf16.as_ptr(), st) }, "aut ln2")?;
            self.blas.gemm_bf16_f32_nt(n_valid, AUT_FFN_DIM, AUT_D_MODEL, d_norm_bf16.as_ptr(), AUT_D_MODEL, l.fc1_w.as_ptr(), AUT_D_MODEL, d_ffn.as_ptr(), AUT_FFN_DIM, 0.0)?;
            kcheck(unsafe { ffi::zf_mm_gelu_bias_to_bf16(d_ffn.as_ptr(), l.fc1_b.as_ptr(), n_valid as i32, AUT_FFN_DIM as i32, 0, d_ffn_bf16.as_ptr(), st) }, "aut ffn gelu")?;
            self.blas.gemm_bf16_f32_nt(n_valid, AUT_D_MODEL, AUT_FFN_DIM, d_ffn_bf16.as_ptr(), AUT_FFN_DIM, l.fc2_w.as_ptr(), AUT_FFN_DIM, d_proj.as_ptr(), AUT_D_MODEL, 0.0)?;
            kcheck(unsafe { ffi::zf_mm_residual_add_bias(d_x.as_ptr(), d_proj.as_ptr(), l.fc2_b.as_ptr(), n_valid as i32, AUT_D_MODEL as i32, st) }, "aut ffn res")?;
        }

        // ln_post -> proj1 -> GELU -> proj2 [n_valid, 2048]
        kcheck(unsafe { ffi::zf_mm_layernorm_bf16(d_x.as_ptr(), self.ln_post_w.as_ptr(), self.ln_post_b.as_ptr(), n_valid as i32, AUT_D_MODEL as i32, AUT_LN_EPS, d_norm_bf16.as_ptr(), st) }, "aut ln_post")?;
        self.blas.gemm_bf16_f32_nt(n_valid, AUT_D_MODEL, AUT_D_MODEL, d_norm_bf16.as_ptr(), AUT_D_MODEL, self.proj1_w.as_ptr(), AUT_D_MODEL, d_proj.as_ptr(), AUT_D_MODEL, 0.0)?;
        kcheck(unsafe { ffi::zf_mm_gelu_bias_to_bf16(d_proj.as_ptr(), self.proj1_b.as_ptr(), n_valid as i32, AUT_D_MODEL as i32, 0, d_norm_bf16.as_ptr(), st) }, "aut proj1 gelu")?;
        let d_out13 = DeviceBuffer::alloc(n_valid * AUT_OUT_DIM * 4)?;
        self.blas.gemm_bf16_f32_nt(n_valid, AUT_OUT_DIM, AUT_D_MODEL, d_norm_bf16.as_ptr(), AUT_D_MODEL, self.proj2_w.as_ptr(), AUT_D_MODEL, d_out13.as_ptr(), AUT_OUT_DIM, 0.0)?;
        kcheck(unsafe { ffi::zf_mm_bias_add(d_out13.as_ptr(), self.proj2_b.as_ptr(), n_valid as i32, AUT_OUT_DIM as i32, st) }, "aut proj2 bias")?;
        Ok((d_out13, n_valid))
    }

    /// Apply `AuT65HzBridge` (13 Hz -> 6.5 Hz residual downsampler + SwiGLU) to `[t13, 2048]` FP32 on GPU.
    fn run_bridge_65hz_bf16(&mut self, d_x13: &DeviceBuffer, t13: usize) -> Result<(usize, Vec<u16>)> {
        let t_pad = if t13 % 2 == 1 { t13 + 1 } else { t13 };
        let t_out = t_pad / 2;
        let st = self.stream.raw();
        let br = &self.bridge;

        let d_norm_pad = DeviceBuffer::alloc(t_pad * AUT_OUT_DIM * 4)?;
        let d_dw_bf16 = DeviceBuffer::alloc(t_out * AUT_OUT_DIM * 2)?;
        let d_skip = DeviceBuffer::alloc(t_out * AUT_OUT_DIM * 4)?;
        let d_pw = DeviceBuffer::alloc(t_out * AUT_OUT_DIM * 4)?;
        kcheck(
            unsafe {
                ffi::zf_mm_aut_bridge_downsample(
                    d_x13.as_ptr(), br.ds_norm_w.as_ptr(), br.ds_dwconv_w.as_ptr(), BRIDGE_EPS,
                    t13 as i32, AUT_OUT_DIM as i32, d_norm_pad.as_ptr(), d_dw_bf16.as_ptr(), d_skip.as_ptr(), st,
                )
            },
            "bridge downsample",
        )?;
        self.blas.gemm_bf16_f32_nt(t_out, AUT_OUT_DIM, AUT_OUT_DIM, d_dw_bf16.as_ptr(), AUT_OUT_DIM, br.ds_pwproj_w.as_ptr(), AUT_OUT_DIM, d_pw.as_ptr(), AUT_OUT_DIM, 0.0)?;
        kcheck(unsafe { ffi::zf_mm_aut_bridge_gate_add(d_skip.as_ptr(), d_pw.as_ptr(), br.ds_gate.as_ptr(), t_out as i32, AUT_OUT_DIM as i32, st) }, "bridge gate add")?;

        // SwiGLU residual: xn = RMSNorm_fp32(h); out = xn + residual_gate * down_proj(silu(gate_proj(xn)) * up_proj(xn))
        let d_xn = DeviceBuffer::alloc(t_out * AUT_OUT_DIM * 4)?;
        let d_xn_bf16 = DeviceBuffer::alloc(t_out * AUT_OUT_DIM * 2)?;
        kcheck(
            unsafe {
                ffi::zf_rmsnorm_f32_bf16(
                    d_skip.as_ptr(), AUT_OUT_DIM as i32, br.norm_w.as_ptr(), 1, 0.0,
                    t_out as i32, AUT_OUT_DIM as i32, BRIDGE_EPS,
                    d_xn.as_ptr(), AUT_OUT_DIM as i32, d_xn_bf16.as_ptr(), AUT_OUT_DIM as i32, st,
                )
            },
            "bridge rmsnorm",
        )?;
        let d_gate = DeviceBuffer::alloc(t_out * BRIDGE_MID_DIM * 4)?;
        let d_up = DeviceBuffer::alloc(t_out * BRIDGE_MID_DIM * 4)?;
        let d_mid = DeviceBuffer::alloc(t_out * BRIDGE_MID_DIM * 4)?;
        let d_mid_bf16 = DeviceBuffer::alloc(t_out * BRIDGE_MID_DIM * 2)?;
        self.blas.gemm_bf16_f32_nt(t_out, BRIDGE_MID_DIM, AUT_OUT_DIM, d_xn_bf16.as_ptr(), AUT_OUT_DIM, br.gate_proj_w.as_ptr(), AUT_OUT_DIM, d_gate.as_ptr(), BRIDGE_MID_DIM, 0.0)?;
        self.blas.gemm_bf16_f32_nt(t_out, BRIDGE_MID_DIM, AUT_OUT_DIM, d_xn_bf16.as_ptr(), AUT_OUT_DIM, br.up_proj_w.as_ptr(), AUT_OUT_DIM, d_up.as_ptr(), BRIDGE_MID_DIM, 0.0)?;
        kcheck(
            unsafe {
                ffi::zf_silu_mul(
                    d_gate.as_ptr(), BRIDGE_MID_DIM as i32, d_up.as_ptr(), BRIDGE_MID_DIM as i32,
                    t_out as i32, BRIDGE_MID_DIM as i32, d_mid.as_ptr(), BRIDGE_MID_DIM as i32,
                    d_mid_bf16.as_ptr(), st,
                )
            },
            "bridge silu_mul",
        )?;
        let d_down = DeviceBuffer::alloc(t_out * AUT_OUT_DIM * 4)?;
        self.blas.gemm_bf16_f32_nt(t_out, AUT_OUT_DIM, BRIDGE_MID_DIM, d_mid_bf16.as_ptr(), BRIDGE_MID_DIM, br.down_proj_w.as_ptr(), BRIDGE_MID_DIM, d_down.as_ptr(), AUT_OUT_DIM, 0.0)?;
        kcheck(
            unsafe { ffi::zf_axpy(d_xn.as_ptr(), d_down.as_ptr(), br.residual_gate, (t_out * AUT_OUT_DIM) as i64, d_xn.as_ptr(), st) },
            "bridge residual axpy",
        )?;
        let d_out_bf16 = DeviceBuffer::alloc(t_out * AUT_OUT_DIM * 2)?;
        kcheck(unsafe { ffi::zf_mm_f32_to_bf16(d_xn.as_ptr(), d_out_bf16.as_ptr(), (t_out * AUT_OUT_DIM) as i64, st) }, "bridge out bf16")?;

        let mut host = vec![0u16; t_out * AUT_OUT_DIM];
        unsafe { self.stream.d2h(host.as_mut_ptr().cast(), d_out_bf16.ptr(), host.len() * 2)? };
        self.stream.synchronize()?;
        Ok((t_out, host))
    }

    /// Encode precomputed `[128, mel_len]` Whisper log-mel directly through AuT + AuT65HzBridge.
    pub fn encode_mel_bf16(&mut self, mel: &[f32], mel_len: usize) -> Result<(usize, Vec<u16>)> {
        let (d_13, t13) = self.encode_mel_13hz_gpu(mel, mel_len)?;
        self.run_bridge_65hz_bf16(&d_13, t13)
    }

    /// Encode 16 kHz mono float32 waveform (chunked in 30s windows) into 6.5 Hz `[T_65hz, 2048]` BF16 embeddings.
    pub fn encode_waveform_bf16(&mut self, wav: &[f32]) -> Result<(usize, Vec<u16>)> {
        if wav.len() < 400 {
            return Ok((0, Vec::new()));
        }
        let mut all_13_host: Vec<f32> = Vec::new();
        let mut total_13 = 0usize;
        let mut off = 0usize;
        while off < wav.len() {
            let end = (off + AUT_MAX_CHUNK_SAMPLES).min(wav.len());
            let seg = &wav[off..end];
            if seg.len() < 400 {
                break;
            }
            let (mel, real_len) = self.compute_whisper_mel(seg);
            let (d_13, t13) = self.encode_mel_13hz_gpu(&mel, real_len)?;
            if off == 0 && end == wav.len() {
                // Fast single-chunk path: zero host round-trip before bridge!
                return self.run_bridge_65hz_bf16(&d_13, t13);
            }
            let mut chunk_host = vec![0.0f32; t13 * AUT_OUT_DIM];
            unsafe { self.stream.d2h(chunk_host.as_mut_ptr().cast(), d_13.ptr(), chunk_host.len() * 4)? };
            self.stream.synchronize()?;
            all_13_host.extend_from_slice(&chunk_host);
            total_13 += t13;
            off = end;
        }
        if total_13 == 0 {
            return Ok((0, Vec::new()));
        }
        let d_all = DeviceBuffer::from_slice(&all_13_host)?;
        self.run_bridge_65hz_bf16(&d_all, total_13)
    }

    /// Decode any audio/video container to 16 kHz mono float32 PCM via ffmpeg and encode natively on GPU.
    pub fn encode_audio_path(&mut self, path: &Path, max_secs: f32) -> Result<(usize, Vec<u16>)> {
        let wav = decode_audio_pcm16k(path, max_secs)?;
        self.encode_waveform_bf16(&wav)
    }
}

pub fn has_audio_stream(path: &Path) -> bool {
    let Ok(out) = Command::new("ffprobe")
        .args(["-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_type", "-of", "csv=p=0"])
        .arg(path)
        .output()
    else {
        return false;
    };
    out.status.success() && String::from_utf8_lossy(&out.stdout).trim() == "audio"
}

fn decode_audio_pcm16k(path: &Path, max_secs: f32) -> Result<Vec<f32>> {
    let out = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-vn", "-ac", "1", "-ar", &AUT_SAMPLE_RATE.to_string(), "-t", &format!("{max_secs:.2}"), "-f", "f32le", "pipe:1"])
        .output()
        .context("running ffmpeg audio decode")?;
    ensure!(out.status.success(), "ffmpeg audio decode failed on {}", path.display());
    Ok(out
        .stdout
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}
