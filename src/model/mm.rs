//! Multimodal inputs (images, video, audio), Qwen4 3D interleaved M-RoPE position calculation,
//! and encoder backend dispatch (Option 1 HTTP sidecar via `--mm-sidecar-url`, and Option 2
//! opt-in native Rust+CUDA vision/audio encoders via `--native-mm`).

use anyhow::{Context, Result, bail, ensure};
use base64::Engine as _;
use serde_json::{Value, json};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

/// Qwen4-35B-A3B multimodal special token IDs (`tokenizer.json`).
pub const VISION_START_ID: u32 = 248053;
pub const VISION_END_ID: u32 = 248054;
pub const IMAGE_PAD_ID: u32 = 248056;
pub const VIDEO_PAD_ID: u32 = 248057;
pub const AUDIO_START_ID: u32 = 248070;
pub const AUDIO_END_ID: u32 = 248071;
pub const AUDIO_PAD_ID: u32 = 248076;

/// Qwen4-35B-A3B interleaved M-RoPE section sizes (`[T, H, W]` summing to `rot_dim / 2 = 32`).
pub const QWEN4_MROPE_SECTION: [i32; 3] = [11, 11, 10];
pub const QWEN4_SPATIAL_MERGE_SIZE: i32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
    Audio,
}

impl MediaKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Image),
            1 => Ok(Self::Video),
            2 => Ok(Self::Audio),
            _ => bail!("unknown ZMM1 media kind byte {v}"),
        }
    }
}

#[derive(Debug, Clone)]
pub enum MediaSource {
    Bytes { mime: String, data: Vec<u8> },
    LocalPath { path: String },
}

#[derive(Debug, Clone)]
pub struct MediaItem {
    pub kind: MediaKind,
    pub source: MediaSource,
}

/// Output of encoding one image, video, or audio clip into trunk-space BF16 embeddings.
#[derive(Debug, Clone)]
pub struct EncodedMedia {
    pub kind: MediaKind,
    /// Pre-spatial-merge `(T, H, W)` grid for vision items (`n_tokens == T * (H/2) * (W/2)`).
    pub grid_thw: Option<[i32; 3]>,
    pub n_tokens: usize,
    /// Row-major `[n_tokens, hidden_size]` stored as raw IEEE/BF16 `u16` bits.
    pub embeds_bf16: Vec<u16>,
    /// Optional extracted audio track attached to a video clip.
    pub extra_audio: Option<Box<EncodedMedia>>,
}

/// One contiguous span of multimodal pad tokens inside an expanded prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MmSpan {
    /// Start index in `prompt_ids`.
    pub tok_start: usize,
    /// Number of pad tokens in this span.
    pub len: usize,
    /// Start row offset inside `MultimodalInputs::embeds_bf16` (in units of `hidden_size`).
    pub embed_row_offset: usize,
}

/// Complete multimodal state attached to one `GenRequest`.
#[derive(Debug, Clone)]
pub struct MultimodalInputs {
    pub hidden_size: usize,
    /// Full 3D M-RoPE coordinates `[prompt_ids.len()]` (`[t, h, w]`).
    pub pos_3d: Vec<[i32; 3]>,
    /// `max(pos_3d) + 1 - prompt_ids.len() as i32`; added to decode logical positions so
    /// post-prompt tokens continue smoothly after the 3D vision grid.
    pub rope_delta: i32,
    /// Sorted, non-overlapping spans of replaced embeddings inside `prompt_ids`.
    pub spans: Vec<MmSpan>,
    /// Concatenated `[total_mm_tokens, hidden_size]` BF16 embeddings.
    pub embeds_bf16: Vec<u16>,
    /// Optional deterministic per-position Radix cache keys (`len == prompt_ids.len()`).
    /// `None` for image/video/audio (keeps uncacheable); `Some` for content-addressed Latent Clipboard slots.
    pub cache_key_ids: Option<Vec<u32>>,
    pub vision_frames: usize,
    pub audio_chunks: usize,
}

impl MultimodalInputs {
    /// Extract the local row indices and contiguous BF16 embedding payload for prefill chunk `[start..end)`.
    pub fn slice_chunk(&self, start: usize, end: usize) -> (Vec<i32>, Vec<u16>) {
        let mut rows = Vec::new();
        let mut embeds = Vec::new();
        let d = self.hidden_size;
        for sp in &self.spans {
            let s0 = sp.tok_start.max(start);
            let s1 = (sp.tok_start + sp.len).min(end);
            if s0 >= s1 {
                continue;
            }
            let local_off = s0 - sp.tok_start;
            let count = s1 - s0;
            rows.reserve(count);
            embeds.reserve(count * d);
            for k in 0..count {
                rows.push((s0 - start + k) as i32);
            }
            let row0 = sp.embed_row_offset + local_off;
            embeds.extend_from_slice(&self.embeds_bf16[row0 * d..(row0 + count) * d]);
        }
        (rows, embeds)
    }

    /// 3D RoPE position for a decode token at logical position `pos >= prompt_len`.
    #[inline]
    pub fn decode_pos_3d(&self, pos: usize) -> [i32; 3] {
        let p = (pos as i32) + self.rope_delta;
        [p, p, p]
    }
}

/// Borrowed multimodal override slice for one sequence inside a `ModelRunner::forward_mm` call.
#[derive(Debug, Clone, Copy)]
pub struct StepMm<'a> {
    /// Exact 3D M-RoPE coordinates `[seq.tokens.len()]`.
    pub pos_3d: &'a [[i32; 3]],
    /// Token offsets inside `seq.tokens` whose embeddings should be replaced.
    pub local_rows: &'a [i32],
    /// Contiguous BF16 embeddings `[local_rows.len() * hidden_size]`.
    pub embeds_bf16: &'a [u16],
}

/// Expand single `<|image_pad|>` / `<|video_pad|>` / `<|audio_pad|>` placeholders in `prompt_ids`
/// to the exact encoded embedding counts and compute Qwen4 3D M-RoPE coordinates (`pos_3d`, `rope_delta`).
pub fn expand_and_build_mm_inputs(
    prompt_ids: &[u32],
    encoded: &[EncodedMedia],
    hidden_size: usize,
    spatial_merge_size: i32,
) -> Result<(Vec<u32>, MultimodalInputs)> {
    ensure!(hidden_size > 0 && spatial_merge_size > 0, "invalid hidden_size or spatial_merge_size");
    let mut vis_iter = encoded.iter().filter(|m| matches!(m.kind, MediaKind::Image | MediaKind::Video));
    let mut aud_iter = encoded.iter().filter(|m| matches!(m.kind, MediaKind::Audio));

    let mut out_ids = Vec::with_capacity(prompt_ids.len() + encoded.iter().map(|m| m.n_tokens).sum::<usize>());
    let mut spans = Vec::new();
    let mut embeds_bf16 = Vec::new();
    let mut vision_blocks: Vec<(usize, usize, [i32; 3])> = Vec::new();
    let mut pending_video_audio: Option<&EncodedMedia> = None;
    let mut vision_frames = 0usize;
    let mut audio_chunks = 0usize;

    let push_span = |tok_start: usize,
                     n_tokens: usize,
                     src_bf16: &[u16],
                     spans: &mut Vec<MmSpan>,
                     embeds_bf16: &mut Vec<u16>|
     -> Result<()> {
        ensure!(
            src_bf16.len() == n_tokens * hidden_size,
            "multimodal embedding size mismatch: got {} u16s for {} tokens x hidden {}",
            src_bf16.len(),
            n_tokens,
            hidden_size
        );
        let embed_row_offset = embeds_bf16.len() / hidden_size;
        embeds_bf16.extend_from_slice(src_bf16);
        spans.push(MmSpan { tok_start, len: n_tokens, embed_row_offset });
        Ok(())
    };

    for &tok in prompt_ids {
        if tok == IMAGE_PAD_ID || tok == VIDEO_PAD_ID {
            let Some(item) = vis_iter.next() else {
                out_ids.push(tok);
                continue;
            };
            let grid = item.grid_thw.context("vision encoded item missing grid_thw")?;
            ensure!(
                grid[0] > 0 && grid[1] > 0 && grid[2] > 0 && grid[1] % spatial_merge_size == 0 && grid[2] % spatial_merge_size == 0,
                "invalid vision grid_thw {grid:?} for spatial_merge_size={spatial_merge_size}"
            );
            let expected = (grid[0] as usize) * ((grid[1] / spatial_merge_size) as usize) * ((grid[2] / spatial_merge_size) as usize);
            ensure!(
                item.n_tokens == expected,
                "vision token count {} != grid_thw {:?} merged count {}",
                item.n_tokens,
                grid,
                expected
            );
            let tok_start = out_ids.len();
            let pad_id = if item.kind == MediaKind::Video { VIDEO_PAD_ID } else { IMAGE_PAD_ID };
            out_ids.resize(tok_start + item.n_tokens, pad_id);
            push_span(tok_start, item.n_tokens, &item.embeds_bf16, &mut spans, &mut embeds_bf16)?;
            vision_blocks.push((tok_start, tok_start + item.n_tokens, grid));
            vision_frames += grid[0] as usize;
            if let Some(extra) = item.extra_audio.as_deref()
                && extra.n_tokens > 0
            {
                pending_video_audio = Some(extra);
            }
        } else if tok == VISION_END_ID {
            out_ids.push(tok);
            if let Some(extra) = pending_video_audio.take() {
                out_ids.push(AUDIO_START_ID);
                let tok_start = out_ids.len();
                out_ids.resize(tok_start + extra.n_tokens, AUDIO_PAD_ID);
                push_span(tok_start, extra.n_tokens, &extra.embeds_bf16, &mut spans, &mut embeds_bf16)?;
                out_ids.push(AUDIO_END_ID);
                audio_chunks += 1;
            }
        } else if tok == AUDIO_PAD_ID {
            let Some(item) = aud_iter.next() else {
                out_ids.push(tok);
                continue;
            };
            if item.n_tokens == 0 {
                out_ids.push(tok);
                continue;
            }
            let tok_start = out_ids.len();
            out_ids.resize(tok_start + item.n_tokens, AUDIO_PAD_ID);
            push_span(tok_start, item.n_tokens, &item.embeds_bf16, &mut spans, &mut embeds_bf16)?;
            audio_chunks += 1;
        } else {
            out_ids.push(tok);
        }
    }

    // Flush any video extra-audio if the template omitted `<|vision_end|>`.
    if let Some(extra) = pending_video_audio.take() {
        out_ids.push(AUDIO_START_ID);
        let tok_start = out_ids.len();
        out_ids.resize(tok_start + extra.n_tokens, AUDIO_PAD_ID);
        push_span(tok_start, extra.n_tokens, &extra.embeds_bf16, &mut spans, &mut embeds_bf16)?;
        out_ids.push(AUDIO_END_ID);
        audio_chunks += 1;
    }

    // Build exact Qwen4 3D M-RoPE coordinates (matches `Qwen4MoeModel::get_rope_index`).
    let mut pos_3d = Vec::with_capacity(out_ids.len());
    let mut cursor = 0usize;
    let mut current_pos = 0i32;
    let mut max_3d = -1i32;

    for (v_start, v_end, grid) in vision_blocks {
        while cursor < v_start {
            pos_3d.push([current_pos, current_pos, current_pos]);
            max_3d = max_3d.max(current_pos);
            current_pos += 1;
            cursor += 1;
        }
        let gt = grid[0];
        let gh = grid[1] / spatial_merge_size;
        let gw = grid[2] / spatial_merge_size;
        for ti in 0..gt {
            for hi in 0..gh {
                for wi in 0..gw {
                    let p = [current_pos + ti, current_pos + hi, current_pos + wi];
                    max_3d = max_3d.max(p[0]).max(p[1]).max(p[2]);
                    pos_3d.push(p);
                }
            }
        }
        current_pos += gt.max(gh).max(gw);
        cursor = v_end;
    }
    while cursor < out_ids.len() {
        pos_3d.push([current_pos, current_pos, current_pos]);
        max_3d = max_3d.max(current_pos);
        current_pos += 1;
        cursor += 1;
    }
    debug_assert_eq!(pos_3d.len(), out_ids.len());

    let rope_delta = if out_ids.is_empty() { 0 } else { (max_3d + 1) - (out_ids.len() as i32) };

    Ok((
        out_ids,
        MultimodalInputs {
            hidden_size,
            pos_3d,
            rope_delta,
            spans,
            embeds_bf16,
            cache_key_ids: None,
            vision_frames,
            audio_chunks,
        },
    ))
}

/// Opt-in native Rust + CUDA multimodal encoder state (off by default; loaded only with `--native-mm`).
pub struct NativeMmEngine {
    pub gpu: i32,
    pub vision: Option<super::vision::NativeVisionEngine>,
    pub audio: Option<super::audio::NativeAudioEngine>,
    pub max_video_frames: usize,
    pub video_fps: f32,
    pub video_max_side: usize,
    pub image_min_pixels: usize,
    pub image_max_pixels: usize,
}

impl NativeMmEngine {
    pub fn load(gpu: i32, vision_path: Option<&std::path::Path>, audio_path: Option<&std::path::Path>) -> Result<Self> {
        ensure!(vision_path.is_some() || audio_path.is_some(), "--native-mm requires --vision-sidecar and/or --audio-sidecar");
        crate::cuda::runtime::select_device(gpu, None)?;
        let vision = vision_path
            .map(super::vision::NativeVisionEngine::load)
            .transpose()?;
        let audio = audio_path
            .map(super::audio::NativeAudioEngine::load)
            .transpose()?;
        let image_max_pixels = std::env::var("ZINFER_IMAGE_MAX_PIXELS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2048 * 28 * 28)
            .clamp(65_536, 16_777_216);
        let image_min_pixels = super::vision::resolve_image_min_pixels(image_max_pixels);
        Ok(Self {
            gpu,
            vision,
            audio,
            max_video_frames: 32,
            video_fps: 1.0,
            video_max_side: 448,
            image_min_pixels,
            image_max_pixels,
        })
    }

    pub fn vram_mib(&self) -> f64 {
        let v = self.vision.as_ref().map_or(0, |e| e.vram_bytes);
        let a = self.audio.as_ref().map_or(0, |e| e.vram_bytes);
        (v + a) as f64 / (1024.0 * 1024.0)
    }

    pub fn encode(&mut self, items: &[MediaItem]) -> Result<Vec<EncodedMedia>> {
        crate::cuda::runtime::select_device(self.gpu, None)?;
        let mut out = Vec::with_capacity(items.len());
        for (idx, item) in items.iter().enumerate() {
            let (path_buf, temp_guard): (std::path::PathBuf, Option<std::path::PathBuf>) = match &item.source {
                MediaSource::LocalPath { path } => (std::path::PathBuf::from(path), None),
                MediaSource::Bytes { mime, data } => {
                    let ext = match item.kind {
                        MediaKind::Image => if mime.contains("png") { "png" } else { "jpg" },
                        MediaKind::Video => "mp4",
                        MediaKind::Audio => if mime.contains("wav") { "wav" } else { "bin" },
                    };
                    let p = std::env::temp_dir().join(format!("zinfer_mm_{}_{idx}.{ext}", std::process::id()));
                    std::fs::write(&p, data)?;
                    (p.clone(), Some(p))
                }
            };
            let res = (|| -> Result<EncodedMedia> {
                match item.kind {
                    MediaKind::Image => {
                        let vis = self.vision.as_mut().context("native vision sidecar not loaded (--vision-sidecar)")?;
                        let (grid, embeds_bf16) = vis.encode_image_path(&path_buf, self.image_min_pixels, self.image_max_pixels)?;
                        let n_tokens = (grid[0] as usize) * ((grid[1] / QWEN4_SPATIAL_MERGE_SIZE) as usize) * ((grid[2] / QWEN4_SPATIAL_MERGE_SIZE) as usize);
                        Ok(EncodedMedia { kind: MediaKind::Image, grid_thw: Some(grid), n_tokens, embeds_bf16, extra_audio: None })
                    }
                    MediaKind::Video => {
                        let vis = self.vision.as_mut().context("native vision sidecar not loaded (--vision-sidecar)")?;
                        let (grid, embeds_bf16) = vis.encode_video_path(&path_buf, self.video_fps, self.max_video_frames, self.video_max_side)?;
                        let n_tokens = (grid[0] as usize) * ((grid[1] / QWEN4_SPATIAL_MERGE_SIZE) as usize) * ((grid[2] / QWEN4_SPATIAL_MERGE_SIZE) as usize);
                        let extra_audio = if let Some(aud) = self.audio.as_mut()
                            && super::audio::has_audio_stream(&path_buf)
                        {
                            let (aud_tok, aud_emb) = aud.encode_audio_path(&path_buf, 120.0)?;
                            (aud_tok > 0).then(|| {
                                Box::new(EncodedMedia {
                                    kind: MediaKind::Audio,
                                    grid_thw: None,
                                    n_tokens: aud_tok,
                                    embeds_bf16: aud_emb,
                                    extra_audio: None,
                                })
                            })
                        } else {
                            None
                        };
                        Ok(EncodedMedia { kind: MediaKind::Video, grid_thw: Some(grid), n_tokens, embeds_bf16, extra_audio })
                    }
                    MediaKind::Audio => {
                        let aud = self.audio.as_mut().context("native audio sidecar not loaded (--audio-sidecar)")?;
                        let (n_tokens, embeds_bf16) = aud.encode_audio_path(&path_buf, 120.0)?;
                        Ok(EncodedMedia { kind: MediaKind::Audio, grid_thw: None, n_tokens, embeds_bf16, extra_audio: None })
                    }
                }
            })();
            if let Some(tp) = temp_guard {
                let _ = std::fs::remove_file(tp);
            }
            out.push(res?);
        }
        Ok(out)
    }
}

/// Active multimodal encoder backend. Default is `None` (off; zero extra VRAM).
pub enum MmEncoder {
    SidecarHttp { url: String, hidden_size: usize },
    NativeCuda { engine: parking_lot::Mutex<NativeMmEngine>, hidden_size: usize },
}

impl MmEncoder {
    pub fn mode_name(&self) -> &'static str {
        match self {
            Self::SidecarHttp { .. } => "sidecar",
            Self::NativeCuda { .. } => "native-cuda",
        }
    }

    pub fn hidden_size(&self) -> usize {
        match self {
            Self::SidecarHttp { hidden_size, .. } | Self::NativeCuda { hidden_size, .. } => *hidden_size,
        }
    }

    pub fn encode(&self, items: &[MediaItem]) -> Result<Vec<EncodedMedia>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        match self {
            Self::SidecarHttp { url, hidden_size } => encode_via_sidecar_http(url, items, *hidden_size),
            Self::NativeCuda { engine, .. } => engine.lock().encode(items),
        }
    }
}
/// Parse `ZMM1` binary payload returned by the multimodal sidecar.
pub fn parse_zmm1_response(buf: &[u8], expected_hidden: usize) -> Result<Vec<EncodedMedia>> {
    ensure!(buf.len() >= 12, "ZMM1 response too short ({} bytes)", buf.len());
    ensure!(&buf[0..4] == b"ZMM1", "invalid ZMM1 magic header");
    let mut off = 4usize;
    let read_u32 = |buf: &[u8], off: &mut usize| -> Result<u32> {
        ensure!(*off + 4 <= buf.len(), "truncated ZMM1 u32 at offset {}", *off);
        let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
        *off += 4;
        Ok(v)
    };
    let read_i32 = |buf: &[u8], off: &mut usize| -> Result<i32> {
        ensure!(*off + 4 <= buf.len(), "truncated ZMM1 i32 at offset {}", *off);
        let v = i32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
        *off += 4;
        Ok(v)
    };
    let read_bf16 = |buf: &[u8], off: &mut usize, n_elems: usize| -> Result<Vec<u16>> {
        let n_bytes = n_elems.checked_mul(2).context("ZMM1 bf16 size overflow")?;
        ensure!(*off + n_bytes <= buf.len(), "truncated ZMM1 bf16 payload: need {} bytes at offset {}", n_bytes, *off);
        let mut out = Vec::with_capacity(n_elems);
        for chunk in buf[*off..*off + n_bytes].chunks_exact(2) {
            out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        *off += n_bytes;
        Ok(out)
    };

    let hidden = read_u32(buf, &mut off)? as usize;
    ensure!(hidden == expected_hidden, "ZMM1 hidden_size mismatch: sidecar={hidden}, engine={expected_hidden}");
    let n_items = read_u32(buf, &mut off)? as usize;
    let mut out = Vec::with_capacity(n_items);
    for _ in 0..n_items {
        ensure!(off + 4 <= buf.len(), "truncated ZMM1 item header at offset {off}");
        let kind = MediaKind::from_u8(buf[off])?;
        let has_grid = buf[off + 1] != 0;
        let has_extra_audio = buf[off + 2] != 0;
        off += 4;
        let gt = read_i32(buf, &mut off)?;
        let gh = read_i32(buf, &mut off)?;
        let gw = read_i32(buf, &mut off)?;
        let n_tokens = read_u32(buf, &mut off)? as usize;
        let embeds_bf16 = read_bf16(buf, &mut off, n_tokens * hidden)?;
        let extra_audio = if has_extra_audio {
            let aud_tokens = read_u32(buf, &mut off)? as usize;
            let aud_embeds = read_bf16(buf, &mut off, aud_tokens * hidden)?;
            Some(Box::new(EncodedMedia {
                kind: MediaKind::Audio,
                grid_thw: None,
                n_tokens: aud_tokens,
                embeds_bf16: aud_embeds,
                extra_audio: None,
            }))
        } else {
            None
        };
        out.push(EncodedMedia {
            kind,
            grid_thw: has_grid.then_some([gt, gh, gw]),
            n_tokens,
            embeds_bf16,
            extra_audio,
        });
    }
    Ok(out)
}

fn parse_http_url(url: &str) -> Result<(String, String)> {
    let rest = url.strip_prefix("http://").context("mm sidecar URL must start with http://")?;
    let (host_port, path) = match rest.split_once('/') {
        Some((hp, p)) => (hp.to_string(), format!("/{}", p.trim_end_matches('/'))),
        None => (rest.to_string(), String::new()),
    };
    let endpoint = if path.is_empty() || path == "/" {
        "/encode".to_string()
    } else if path.ends_with("/encode") {
        path
    } else {
        format!("{path}/encode")
    };
    Ok((host_port, endpoint))
}

/// Zero-dependency HTTP/1.1 loopback client for `POST {url}/encode` returning raw `ZMM1` binary.
fn encode_via_sidecar_http(url: &str, items: &[MediaItem], expected_hidden: usize) -> Result<Vec<EncodedMedia>> {
    let (host_port, endpoint) = parse_http_url(url)?;
    let mut payload_items: Vec<Value> = Vec::with_capacity(items.len());
    for item in items {
        let obj = match &item.source {
            MediaSource::LocalPath { path } => json!({
                "kind": item.kind.as_str(),
                "path": path,
            }),
            MediaSource::Bytes { mime, data } => json!({
                "kind": item.kind.as_str(),
                "mime": mime,
                "b64": base64::engine::general_purpose::STANDARD.encode(data),
            }),
        };
        payload_items.push(obj);
    }
    let body = serde_json::to_vec(&json!({
        "items": payload_items,
        "include_video_audio": true,
    }))?;

    let mut stream = TcpStream::connect(&host_port)
        .with_context(|| format!("failed to connect to mm sidecar at {host_port}"))?;
    stream.set_read_timeout(Some(Duration::from_secs(120)))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let header = format!(
        "POST {endpoint} HTTP/1.1\r\nHost: {host_port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(&body)?;
    stream.flush()?;

    let mut resp = Vec::new();
    stream.read_to_end(&mut resp)?;
    let split = resp
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .context("malformed HTTP response from mm sidecar")?;
    let head = std::str::from_utf8(&resp[..split]).context("non-UTF8 HTTP headers from mm sidecar")?;
    let status_line = head.lines().next().unwrap_or("");
    let status_code: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let body_bytes = &resp[split + 4..];
    if status_code != 200 {
        let msg = String::from_utf8_lossy(body_bytes);
        bail!("mm sidecar HTTP {status_code}: {msg}");
    }
    parse_zmm1_response(body_bytes, expected_hidden)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_image_video_audio_and_mrope_exact() {
        let hidden = 4;
        // Prompt: [10, VISION_START, IMAGE_PAD, VISION_END, 11, VISION_START, VIDEO_PAD, VISION_END, 12, AUDIO_START, AUDIO_PAD, AUDIO_END, 13]
        let prompt = vec![
            10,
            VISION_START_ID,
            IMAGE_PAD_ID,
            VISION_END_ID,
            11,
            VISION_START_ID,
            VIDEO_PAD_ID,
            VISION_END_ID,
            12,
            AUDIO_START_ID,
            AUDIO_PAD_ID,
            AUDIO_END_ID,
            13,
        ];
        // Image: grid [1, 4, 6] -> merged 1 * 2 * 3 = 6 tokens
        let img = EncodedMedia {
            kind: MediaKind::Image,
            grid_thw: Some([1, 4, 6]),
            n_tokens: 6,
            embeds_bf16: vec![100u16; 6 * hidden],
            extra_audio: None,
        };
        // Video: grid [2, 2, 4] -> merged 2 * 1 * 2 = 4 tokens, plus 2 extra audio tokens
        let vid = EncodedMedia {
            kind: MediaKind::Video,
            grid_thw: Some([2, 2, 4]),
            n_tokens: 4,
            embeds_bf16: vec![200u16; 4 * hidden],
            extra_audio: Some(Box::new(EncodedMedia {
                kind: MediaKind::Audio,
                grid_thw: None,
                n_tokens: 2,
                embeds_bf16: vec![250u16; 2 * hidden],
                extra_audio: None,
            })),
        };
        // Standalone audio: 3 tokens
        let aud = EncodedMedia {
            kind: MediaKind::Audio,
            grid_thw: None,
            n_tokens: 3,
            embeds_bf16: vec![300u16; 3 * hidden],
            extra_audio: None,
        };

        let (ids, mm) = expand_and_build_mm_inputs(&prompt, &[img, vid, aud], hidden, 2).unwrap();
        // Original 13 - 3 single pads + 6 img + 4 vid + (1+2+1) extra audio + 3 audio = 27
        assert_eq!(ids.len(), 27);
        assert_eq!(mm.pos_3d.len(), 27);
        assert_eq!(mm.spans.len(), 4);
        assert_eq!(mm.vision_frames, 3);
        assert_eq!(mm.audio_chunks, 2);

        // Text before image: pos 0, 1
        assert_eq!(mm.pos_3d[0], [0, 0, 0]);
        assert_eq!(mm.pos_3d[1], [1, 1, 1]);
        // Image (start_pos = 2, gt=1, gh=2, gw=3):
        assert_eq!(mm.pos_3d[2], [2, 2, 2]);
        assert_eq!(mm.pos_3d[3], [2, 2, 3]);
        assert_eq!(mm.pos_3d[4], [2, 2, 4]);
        assert_eq!(mm.pos_3d[5], [2, 3, 2]);
        assert_eq!(mm.pos_3d[6], [2, 3, 3]);
        assert_eq!(mm.pos_3d[7], [2, 3, 4]);
        // VISION_END at pos 2 + max(1, 2, 3) = 5
        assert_eq!(mm.pos_3d[8], [5, 5, 5]);
        // Token 11 at 6, VISION_START at 7
        assert_eq!(mm.pos_3d[9], [6, 6, 6]);
        assert_eq!(mm.pos_3d[10], [7, 7, 7]);
        // Video (start_pos = 8, gt=2, gh=1, gw=2):
        assert_eq!(mm.pos_3d[11], [8, 8, 8]);
        assert_eq!(mm.pos_3d[12], [8, 8, 9]);
        assert_eq!(mm.pos_3d[13], [9, 8, 8]);
        assert_eq!(mm.pos_3d[14], [9, 8, 9]);
        // VISION_END at 8 + max(2, 1, 2) = 10
        assert_eq!(mm.pos_3d[15], [10, 10, 10]);
        // Extra audio block injected right after VISION_END:
        assert_eq!(ids[16], AUDIO_START_ID);
        assert_eq!(ids[17], AUDIO_PAD_ID);
        assert_eq!(ids[18], AUDIO_PAD_ID);
        assert_eq!(ids[19], AUDIO_END_ID);
        assert_eq!(mm.pos_3d[16], [11, 11, 11]);
        assert_eq!(mm.pos_3d[19], [14, 14, 14]);
        // Final token 13 at index 26 -> pos 21 -> rope_delta = 22 - 27 = -5
        assert_eq!(mm.pos_3d[26], [21, 21, 21]);
        assert_eq!(mm.rope_delta, -5);
        assert_eq!(mm.decode_pos_3d(27), [22, 22, 22]);

        // Verify chunk slicing across image boundary
        let (rows, emb) = mm.slice_chunk(4, 13);
        assert_eq!(rows, vec![0, 1, 2, 3, 7, 8]);
        assert_eq!(emb.len(), 6 * hidden);
        assert_eq!(&emb[0..4], &[100u16; 4]);
        assert_eq!(&emb[4 * hidden..5 * hidden], &[200u16; 4]);
    }

    #[test]
    fn zmm1_binary_roundtrip() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"ZMM1");
        buf.extend_from_slice(&4u32.to_le_bytes()); // hidden
        buf.extend_from_slice(&1u32.to_le_bytes()); // n_items
        buf.extend_from_slice(&[1u8, 1u8, 1u8, 0u8]); // video, has_grid, has_extra_audio
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&2i32.to_le_bytes());
        buf.extend_from_slice(&2i32.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes()); // 1 video token
        for v in [0x3f80u16, 0x4000, 0x4040, 0x4080] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&2u32.to_le_bytes()); // 2 audio tokens
        for _ in 0..8 {
            buf.extend_from_slice(&0x3f00u16.to_le_bytes());
        }
        let items = parse_zmm1_response(&buf, 4).unwrap();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].kind, MediaKind::Video);
        assert_eq!(items[0].grid_thw, Some([1, 2, 2]));
        assert_eq!(items[0].embeds_bf16, vec![0x3f80, 0x4000, 0x4040, 0x4080]);
        let aud = items[0].extra_audio.as_ref().unwrap();
        assert_eq!(aud.n_tokens, 2);
        assert_eq!(aud.embeds_bf16.len(), 8);
    }
}
