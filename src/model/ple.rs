use super::arch::PleGeometry;
use anyhow::{Context, Result, ensure};
use half::f16;
use memmap2::{Advice, Mmap};
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize_to_file};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

thread_local! {
    // The inference worker writes directly into its pinned PLE host buffer.
    static ROW_SCRATCH: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
    // Scratch buffer for deduplicating 4 KiB page prefetch keys in `EngramTable::gather`.
    static ADVISE_SCRATCH: RefCell<Vec<(u32, usize)>> = const { RefCell::new(Vec::new()) };
}

/// Minimum PLE table size (16 MiB) before `ZINFER_PLE_PRELOAD=auto` spawns a background warmer,
/// keeping small unit-test tables zero-overhead.
const PLE_AUTO_PRELOAD_MIN_BYTES: usize = 16 << 20;
/// Host RAM headroom (24 GiB) that `ZINFER_PLE_PRELOAD=auto` leaves untouched so 16-32 GB laptops
/// never experience swap pressure from warming the 20 GB PLE table.
const PLE_AUTO_PRELOAD_HEADROOM_BYTES: usize = 24usize << 30;
/// Minimum batch row count before issuing batched `MADV_WILLNEED` prefetches (1 token = 16 heads;
/// multi-token verify = 64..128 heads).
const PLE_BATCH_ADVISE_MIN_ROWS: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlePreloadMode {
    Off,
    Background,
    Sync,
}

/// Parse `ZINFER_PLE_MMAP` (`1|true|yes|on`, default `false`).
/// When enabled, keeps PLE shards strictly as read-only file-backed `mmap` (`MADV_RANDOM`)
/// with zero upfront RAM preloading/copying so 32 GB consumer hosts never hit OOM/swap pressure.
pub fn parse_ple_mmap_env(env_val: Option<&str>) -> bool {
    matches!(
        env_val.map(str::trim).map(str::to_ascii_lowercase).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Decide whether to warm the mmap'd PLE shards into the OS page cache based on
/// `ZINFER_PLE_PRELOAD` (`0|off|auto|1|bg|sync`), table size, and Linux `MemAvailable`.
pub fn resolve_ple_preload_mode(
    env_val: Option<&str>,
    total_ple_bytes: usize,
    mem_available_bytes: Option<usize>,
) -> PlePreloadMode {
    match env_val.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
        Some("0" | "false" | "no" | "off") => PlePreloadMode::Off,
        Some("sync" | "block" | "blocking") => PlePreloadMode::Sync,
        Some("1" | "true" | "yes" | "on" | "bg" | "async") => PlePreloadMode::Background,
        None | Some("") | Some("auto") => {
            if total_ple_bytes >= PLE_AUTO_PRELOAD_MIN_BYTES
                && mem_available_bytes.is_some_and(|avail| {
                    avail >= total_ple_bytes.saturating_add(PLE_AUTO_PRELOAD_HEADROOM_BYTES)
                })
            {
                PlePreloadMode::Background
            } else {
                PlePreloadMode::Off
            }
        }
        Some(_) => PlePreloadMode::Off,
    }
}

/// Parse `MemAvailable:` (in bytes) from Linux `/proc/meminfo` text.
pub fn parse_proc_meminfo_available(text: &str) -> Option<usize> {
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb = rest.split_whitespace().next()?.parse::<usize>().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

fn host_mem_available_bytes() -> Option<usize> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    parse_proc_meminfo_available(&text)
}

#[derive(Clone, Debug)]
pub struct PleHasher {
    geom: PleGeometry,
    eos: u32,
}

impl PleHasher {
    pub fn new(geom: &PleGeometry, eos: u32) -> Self {
        Self { geom: geom.clone(), eos }
    }

    pub fn n_heads(&self) -> usize {
        self.geom.n_heads()
    }

    fn hash<I: Iterator<Item = u32>>(&self, tok: u32, predecessors: I, out: &mut [u32]) {
        let g = &self.geom;
        let mut mixed = (tok as u64).wrapping_mul(g.multipliers[0]);
        let mut predecessors = predecessors.chain(std::iter::repeat(self.eos));
        let mut cut = false;
        for (s, heads) in out.chunks_exact_mut(g.heads_per_ngram).enumerate() {
            let id = if cut { self.eos } else { predecessors.next().unwrap() };
            cut |= id == self.eos;
            mixed ^= (id as u64).wrapping_mul(g.multipliers[s + 1]);
            for (i, row) in heads.iter_mut().enumerate() {
                let h = s * g.heads_per_ngram + i;
                *row = (mixed % g.head_vocab_sizes[h] + g.head_offsets[h]) as u32;
            }
        }
    }

    /// `prev` is in chronological order, with the most recent predecessor last.
    pub fn rows_for(&self, tok: u32, prev: &[u32], out: &mut [u32]) {
        assert_eq!(out.len(), self.n_heads());
        self.hash(tok, prev.iter().rev().copied(), out);
    }

    pub fn rows_for_seq(&self, prev: &[u32], tokens: &[u32], out: &mut Vec<u32>) {
        let heads = self.n_heads();
        out.resize(tokens.len() * heads, 0);
        for (i, &tok) in tokens.iter().enumerate() {
            self.hash(tok, tokens[..i].iter().rev().chain(prev.iter().rev()).copied(), &mut out[i * heads..(i + 1) * heads]);
        }
    }
}

#[derive(Serialize, Deserialize)]
struct TableMeta {
    rows: u64,
    head_dim: usize,
    #[serde(default)]
    dtype: Option<String>,
    #[serde(default)]
    weight_scale: Option<f32>,
    shards: Vec<ShardMeta>,
}

#[derive(Serialize, Deserialize)]
struct ShardMeta {
    file: String,
    rows: u64,
}

/// Exact IEEE FP8 E4M3FN (1 sign, 4 exponent bias=7, 3 mantissa, 0x7F/0xFF = NaN) decode to f32.
#[inline]
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let man = (b & 0x07) as i32;
    if exp == 15 && man == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        // Subnormal: (-1)^s * 2^-6 * (man / 8) = man * 2^-9
        sign * (man as f32) * (1.0f32 / 512.0f32)
    } else {
        // Normal: (-1)^s * 2^(exp - 7) * (1 + man / 8)
        let mant = 1.0f32 + (man as f32) * 0.125f32;
        sign * mant * 2.0f32.powi(exp - 7)
    }
}

struct Shard {
    map: Mmap,
    end_row: u64,
    q: Range<usize>,
    scale: Option<Range<usize>>,
}

pub struct EngramTable {
    rows: u64,
    head_dim: usize,
    shards: Vec<Shard>,
    /// Precomputed 256-entry `fp8_e4m3_to_f32(b) * weight_scale` LUT when dtype == "f8_e4m3".
    fp8_lut: Option<Box<[f32; 256]>>,
    /// True once a sequential page-cache preload pass has completed (skips per-batch `MADV_WILLNEED`).
    preloaded: Arc<AtomicBool>,
    /// Flipped on drop so an in-flight background preload exits promptly.
    preload_cancel: Arc<AtomicBool>,
    /// Issue batched `MADV_WILLNEED` before random multi-row gathers when not yet preloaded.
    batch_advise: bool,
    /// True when strict read-only file-backed `mmap` mode (`ZINFER_PLE_MMAP=1`) is active.
    mmap_only: bool,
}

impl Drop for EngramTable {
    fn drop(&mut self) {
        self.preload_cancel.store(true, Ordering::Release);
    }
}

fn preload_shard_files(paths: &[PathBuf], cancel: &AtomicBool, done: &AtomicBool, total_bytes: usize) {
    let t0 = Instant::now();
    let mut buf = vec![0u8; 1 << 20];
    for p in paths {
        if cancel.load(Ordering::Acquire) {
            return;
        }
        let Ok(mut f) = File::open(p) else {
            return;
        };
        loop {
            if cancel.load(Ordering::Acquire) {
                return;
            }
            match f.read(&mut buf) {
                Ok(0) => break,
                Ok(_) => continue,
                Err(_) => return,
            }
        }
    }
    done.store(true, Ordering::Release);
    if total_bytes >= PLE_AUTO_PRELOAD_MIN_BYTES {
        eprintln!(
            "[zinfer] PLE RAM preload complete ({:.2} GiB in {:.2}s)",
            total_bytes as f64 / (1u64 << 30) as f64,
            t0.elapsed().as_secs_f64()
        );
    }
}

impl EngramTable {
    pub fn open(dir: &Path, geom: &PleGeometry) -> Result<Self> {
        let mmap_only = parse_ple_mmap_env(std::env::var("ZINFER_PLE_MMAP").ok().as_deref());
        Self::open_with_options(dir, geom, mmap_only, None)
    }

    pub fn open_with_options(
        dir: &Path,
        geom: &PleGeometry,
        mmap_only: bool,
        preload_override: Option<PlePreloadMode>,
    ) -> Result<Self> {
        geom.validate()?;
        ensure!(geom.rows <= u32::MAX as u64 + 1, "PLE table exceeds the u32 row index space");
        let meta: TableMeta = serde_json::from_slice(&fs::read(dir.join("ple_meta.json"))?).context("parse ple_meta.json")?;
        ensure!(meta.rows == geom.rows && meta.head_dim == geom.head_dim, "PLE table geometry differs from model geometry");
        ensure!(meta.shards.len() == geom.shards, "PLE table shard count differs from model geometry");
        let is_fp8 = match meta.dtype.as_deref() {
            None | Some("i8") => false,
            Some("f8_e4m3") | Some("fp8_e4m3") => true,
            Some(other) => anyhow::bail!("unsupported PLE table dtype {other:?}"),
        };
        let fp8_lut = if is_fp8 {
            let ws = meta.weight_scale.context("FP8 PLE table missing weight_scale in ple_meta.json")?;
            ensure!(ws.is_finite() && ws > 0.0, "invalid FP8 PLE weight_scale {ws}");
            let mut lut = Box::new([0.0f32; 256]);
            for (i, slot) in lut.iter_mut().enumerate() {
                let v = fp8_e4m3_to_f32(i as u8);
                *slot = if v.is_finite() { v * ws } else { 0.0 };
            }
            Some(lut)
        } else {
            None
        };
        let mut shards = Vec::with_capacity(meta.shards.len());
        let mut shard_paths = Vec::with_capacity(meta.shards.len());
        let mut total_bytes = 0usize;
        let mut end_row = 0u64;
        for sh in meta.shards {
            let path = dir.join(&sh.file);
            let file = File::open(&path).with_context(|| format!("open PLE shard {}", path.display()))?;
            // The bundle is immutable for the lifetime of the table; random n-gram lookups must disable OS readahead.
            let map = unsafe { Mmap::map(&file)? };
            let _ = map.advise(Advice::Random);
            total_bytes = total_bytes.saturating_add(map.len());
            let st = SafeTensors::deserialize(&map).with_context(|| format!("read PLE shard {}", path.display()))?;
            let q = st.tensor("q")?;
            let rows = usize::try_from(sh.rows)?;
            ensure!(rows > 0, "empty PLE shard {}", path.display());
            // Retain byte ranges rather than self-referential TensorViews; reads borrow the mmap directly.
            let range = |bytes: &[u8]| {
                let start = bytes.as_ptr() as usize - map.as_ptr() as usize;
                start..start + bytes.len()
            };
            let (q_range, scale_range) = if is_fp8 {
                ensure!(
                    matches!(q.dtype(), Dtype::F8_E4M3 | Dtype::U8) && q.shape() == [rows, meta.head_dim],
                    "invalid FP8 PLE q in {}",
                    path.display()
                );
                (range(q.data()), None)
            } else {
                let scale = st.tensor("scale")?;
                ensure!(q.dtype() == Dtype::I8 && q.shape() == [rows, meta.head_dim], "invalid PLE q in {}", path.display());
                ensure!(scale.dtype() == Dtype::F16 && scale.shape() == [rows], "invalid PLE scale in {}", path.display());
                (range(q.data()), Some(range(scale.data())))
            };
            end_row = end_row.checked_add(sh.rows).context("PLE shard row count overflow")?;
            ensure!(end_row <= meta.rows, "PLE shards exceed total row count");
            shards.push(Shard { map, end_row, q: q_range, scale: scale_range });
            shard_paths.push(path);
        }
        ensure!(end_row == meta.rows, "PLE shard rows do not sum to total row count");
        let preloaded = Arc::new(AtomicBool::new(false));
        let preload_cancel = Arc::new(AtomicBool::new(false));
        let batch_advise = std::env::var("ZINFER_PLE_BATCH_ADVISE")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
            .unwrap_or(true);
        let preload_mode = if mmap_only {
            // Strict read-only file-backed mmap (`MADV_RANDOM`): never copy/fault the 19.11 GiB
            // table into RAM up front; gather only active token rows into the small bounce buffer.
            PlePreloadMode::Off
        } else if let Some(mode) = preload_override {
            mode
        } else {
            let env_preload = std::env::var("ZINFER_PLE_PRELOAD").ok();
            resolve_ple_preload_mode(env_preload.as_deref(), total_bytes, host_mem_available_bytes())
        };
        match preload_mode {
            PlePreloadMode::Off => {}
            PlePreloadMode::Sync => {
                preload_shard_files(&shard_paths, &preload_cancel, &preloaded, total_bytes);
            }
            PlePreloadMode::Background => {
                let cancel = Arc::clone(&preload_cancel);
                let done = Arc::clone(&preloaded);
                let _ = std::thread::Builder::new()
                    .name("zinfer-ple-preload".into())
                    .spawn(move || preload_shard_files(&shard_paths, &cancel, &done, total_bytes));
            }
        }
        Ok(Self {
            rows: meta.rows,
            head_dim: meta.head_dim,
            shards,
            fp8_lut,
            preloaded,
            preload_cancel,
            batch_advise,
            mmap_only,
        })
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn is_preloaded(&self) -> bool {
        self.preloaded.load(Ordering::Acquire)
    }

    pub fn is_mmap_only(&self) -> bool {
        self.mmap_only
    }

    pub fn gather(&self, rows: &[u32], out: &mut [f32]) -> Result<()> {
        ensure!(rows.len().checked_mul(self.head_dim) == Some(out.len()), "PLE gather output has incorrect size");
        // Mission #26: When gathering a multi-row batch (e.g. 8 verify tokens x 16 heads = 128
        // random 64-byte lookups across 20 GB) against a cold page cache, issue MADV_WILLNEED
        // across all unique 4 KiB pages up front so Linux submits NVMe reads concurrently instead
        // of blocking serially on ~100 individual 45 us page faults (~4.5 ms -> ~0.3 ms).
        if self.batch_advise && rows.len() >= PLE_BATCH_ADVISE_MIN_ROWS && !self.preloaded.load(Ordering::Acquire) {
            const PAGE: usize = 4096;
            ADVISE_SCRATCH.with_borrow_mut(|pages| {
                pages.clear();
                pages.reserve(rows.len());
                for &row_u32 in rows {
                    let row = u64::from(row_u32);
                    if row >= self.rows {
                        continue;
                    }
                    let i = self.shards.partition_point(|sh| sh.end_row <= row);
                    let start_row = if i == 0 { 0 } else { self.shards[i - 1].end_row };
                    let sh = &self.shards[i];
                    let local = (row - start_row) as usize;
                    let q_off = sh.q.start + local * self.head_dim;
                    pages.push((i as u32, q_off & !(PAGE - 1)));
                    let q_end_page = (q_off + self.head_dim.saturating_sub(1)) & !(PAGE - 1);
                    if q_end_page != (q_off & !(PAGE - 1)) {
                        pages.push((i as u32, q_end_page));
                    }
                    if let Some(ref sc) = sh.scale {
                        let s_off = sc.start + local * 2;
                        pages.push((i as u32, s_off & !(PAGE - 1)));
                    }
                }
                pages.sort_unstable();
                pages.dedup();
                for &(shard_idx, page_off) in pages.iter() {
                    let map = &self.shards[shard_idx as usize].map;
                    let len = PAGE.min(map.len().saturating_sub(page_off));
                    if len > 0 {
                        let _ = map.advise_range(Advice::WillNeed, page_off, len);
                    }
                }
            });
        }
        for (&row, dst) in rows.iter().zip(out.chunks_exact_mut(self.head_dim)) {
            let row = u64::from(row);
            ensure!(row < self.rows, "PLE row {row} out of bounds");
            let i = self.shards.partition_point(|sh| sh.end_row <= row);
            let start_row = if i == 0 { 0 } else { self.shards[i - 1].end_row };
            let sh = &self.shards[i];
            let local = (row - start_row) as usize;
            let q_offset = sh.q.start + local * self.head_dim;
            let src = &sh.map[q_offset..q_offset + self.head_dim];
            if let Some(ref lut) = self.fp8_lut {
                for (&b, y) in src.iter().zip(dst.iter_mut()) {
                    *y = lut[b as usize];
                }
            } else {
                let sc = sh.scale.as_ref().expect("I8 PLE shard missing per-row scale");
                let scale_offset = sc.start + local * 2;
                let scale = f16::from_le_bytes([sh.map[scale_offset], sh.map[scale_offset + 1]]).to_f32();
                dequantize_row(src, scale, dst);
            }
        }
        Ok(())
    }

    pub fn write(dir: &Path, table: &[f32], head_dim: usize, n_shards: usize) -> Result<()> {
        ensure!(head_dim > 0 && table.len().is_multiple_of(head_dim), "invalid PLE table shape");
        let rows = table.len() / head_dim;
        ensure!((1..=rows).contains(&n_shards), "invalid number of PLE shards");
        ensure!(rows as u64 <= u32::MAX as u64 + 1, "PLE table exceeds the u32 row index space");
        fs::create_dir_all(dir)?;
        let mut meta = TableMeta {
            rows: rows as u64,
            head_dim,
            dtype: None,
            weight_scale: None,
            shards: Vec::with_capacity(n_shards),
        };
        let mut start = 0;
        for i in 0..n_shards {
            let n = rows / n_shards + usize::from(i < rows % n_shards);
            let mut q = Vec::with_capacity(n * head_dim);
            let mut scales = Vec::with_capacity(n * 2);
            for row in table[start * head_dim..(start + n) * head_dim].chunks_exact(head_dim) {
                ensure!(row.iter().all(|x| x.is_finite()), "non-finite PLE table value");
                let absmax = row.iter().fold(0f32, |max, x| max.max(x.abs()));
                let scale = f16::from_f32(absmax / 127.0);
                ensure!(scale.is_finite(), "PLE row scale exceeds F16 range");
                scales.extend_from_slice(&scale.to_le_bytes());
                // Quantise against the scale that will actually be stored and used at lookup.
                let s = scale.to_f32();
                if s == 0.0 {
                    q.resize(q.len() + head_dim, 0);
                } else {
                    q.extend(row.iter().map(|x| (x / s).round().clamp(-127.0, 127.0) as i8 as u8));
                }
            }
            let file = format!("shard_{i:03}.safetensors");
            let q_view = TensorView::new(Dtype::I8, vec![n, head_dim], &q)?;
            let s_view = TensorView::new(Dtype::F16, vec![n], &scales)?;
            serialize_to_file([("q", q_view), ("scale", s_view)], None, &dir.join(&file))?;
            meta.shards.push(ShardMeta { file, rows: n as u64 });
            start += n;
        }
        fs::write(dir.join("ple_meta.json"), serde_json::to_vec_pretty(&meta)?)?;
        Ok(())
    }
}

// AVX2 handles eight signed bytes per vector; no alignment assumptions on
// safetensor data or caller-owned output. Keep the scalar tail for other geometries.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn dequantize_avx2(src: &[u8], scale: f32, dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let s = _mm256_set1_ps(scale);
    let n = src.len() / 8 * 8;
    for i in (0..n).step_by(8) {
        // SAFETY: both buffers cover i..i+8; unaligned loads/stores are intentional.
        unsafe {
            let q = _mm_loadl_epi64(src.as_ptr().add(i).cast());
            let f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_mul_ps(f, s));
        }
    }
    for (v, &q) in dst[n..].iter_mut().zip(&src[n..]) {
        *v = q as i8 as f32 * scale;
    }
}

#[inline]
fn dequantize_row(src: &[u8], scale: f32, dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime feature check above.
        unsafe { dequantize_avx2(src, scale, dst) };
        return;
    }
    for (v, &q) in dst.iter_mut().zip(src) {
        *v = q as i8 as f32 * scale;
    }
}

pub struct PleGatherer {
    pub hasher: PleHasher,
    pub table: EngramTable,
}

impl PleGatherer {
    pub fn new(hasher: PleHasher, table: EngramTable) -> Self {
        Self { hasher, table }
    }

    pub fn embed_dim(&self) -> usize {
        self.hasher.n_heads() * self.table.head_dim()
    }

    pub fn gather_segment(&self, prev: &[u32], tokens: &[u32], out: &mut [f32]) -> Result<()> {
        ensure!(tokens.len().checked_mul(self.embed_dim()) == Some(out.len()), "PLE segment output has incorrect size");
        ROW_SCRATCH.with_borrow_mut(|rows| {
            self.hasher.rows_for_seq(prev, tokens, rows);
            self.table.gather(rows, out)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_ple_geom(rows: u64, head_dim: usize, shards: usize) -> PleGeometry {
        PleGeometry {
            ngram_size: 3,
            heads_per_ngram: 2,
            head_dim,
            conv_kernel: 4,
            multipliers: vec![1315423911, 2654435761, 2246822519],
            head_vocab_sizes: vec![rows / 4; 4],
            head_offsets: vec![0, rows / 4, rows / 2, (rows / 4) * 3],
            rows,
            shards,
        }
    }

    #[test]
    fn ple_mmap_env_parser_defaults_off() {
        assert!(!parse_ple_mmap_env(None));
        assert!(!parse_ple_mmap_env(Some("")));
        assert!(!parse_ple_mmap_env(Some("0")));
        assert!(!parse_ple_mmap_env(Some("false")));
        assert!(!parse_ple_mmap_env(Some("off")));
        assert!(parse_ple_mmap_env(Some("1")));
        assert!(parse_ple_mmap_env(Some("true")));
        assert!(parse_ple_mmap_env(Some("YES")));
        assert!(parse_ple_mmap_env(Some(" on ")));
    }

    #[test]
    fn ple_mmap_mode_exact_row_lookup_parity_with_in_ram_mode() {
        let rows = 64u64;
        let head_dim = 16usize;
        let shards = 3usize;
        let geom = synthetic_ple_geom(rows, head_dim, shards);
        let dir = std::env::temp_dir().join(format!(
            "zinfer_m57_ple_mmap_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let mut table = Vec::with_capacity(rows as usize * head_dim);
        for r in 0..rows as usize {
            for c in 0..head_dim {
                let v = ((r * 17 + c * 7) as i32 % 41 - 20) as f32 * 0.125;
                table.push(v);
            }
        }
        EngramTable::write(&dir, &table, head_dim, shards).expect("write synthetic PLE shards");

        let mmap_tbl = EngramTable::open_with_options(&dir, &geom, true, Some(PlePreloadMode::Sync))
            .expect("open mmap_only PLE table");
        let ram_tbl = EngramTable::open_with_options(&dir, &geom, false, Some(PlePreloadMode::Sync))
            .expect("open preloaded PLE table");

        assert!(mmap_tbl.is_mmap_only());
        assert!(!mmap_tbl.is_preloaded(), "mmap_only mode must never preload shards into RAM");
        assert!(!ram_tbl.is_mmap_only());
        assert!(ram_tbl.is_preloaded(), "sync preload mode must complete preloading");

        // Verify single-row and multi-row (>= 8 rows, exercising MADV_WILLNEED batch advise)
        // gathers across all shard boundaries produce bit-exact identical output.
        let single = [0u32, 21, 43, 63];
        let mut out_mmap = vec![0.0f32; single.len() * head_dim];
        let mut out_ram = vec![0.0f32; single.len() * head_dim];
        mmap_tbl.gather(&single, &mut out_mmap).expect("mmap single gather");
        ram_tbl.gather(&single, &mut out_ram).expect("ram single gather");
        assert_eq!(out_mmap, out_ram);

        let batch: Vec<u32> = (0..24).map(|i| ((i * 11 + 5) % rows as usize) as u32).collect();
        let mut out_mmap_b = vec![0.0f32; batch.len() * head_dim];
        let mut out_ram_b = vec![0.0f32; batch.len() * head_dim];
        mmap_tbl.gather(&batch, &mut out_mmap_b).expect("mmap batch gather");
        ram_tbl.gather(&batch, &mut out_ram_b).expect("ram batch gather");
        assert_eq!(out_mmap_b, out_ram_b);

        // Also verify full PleGatherer sequence gather parity.
        let g_mmap = PleGatherer::new(PleHasher::new(&geom, 1), mmap_tbl);
        let g_ram = PleGatherer::new(PleHasher::new(&geom, 1), ram_tbl);
        let prev = [10u32, 20, 30];
        let toks = [42u32, 7, 99, 13, 5];
        let mut seg_mmap = vec![0.0f32; toks.len() * g_mmap.embed_dim()];
        let mut seg_ram = vec![0.0f32; toks.len() * g_ram.embed_dim()];
        g_mmap.gather_segment(&prev, &toks, &mut seg_mmap).expect("mmap segment");
        g_ram.gather_segment(&prev, &toks, &mut seg_ram).expect("ram segment");
        assert_eq!(seg_mmap, seg_ram);

        let _ = fs::remove_dir_all(&dir);
    }
}
