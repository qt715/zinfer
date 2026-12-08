use super::arch::PleGeometry;
use anyhow::{Context, Result, ensure};
use half::f16;
use memmap2::{Advice, Mmap};
use safetensors::tensor::{Dtype, SafeTensors, TensorView, serialize_to_file};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::ops::Range;
use std::path::Path;
use std::cell::RefCell;

thread_local! {
    // The inference worker writes directly into its pinned PLE host buffer.
    static ROW_SCRATCH: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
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
    shards: Vec<ShardMeta>,
}

#[derive(Serialize, Deserialize)]
struct ShardMeta {
    file: String,
    rows: u64,
}

struct Shard {
    map: Mmap,
    end_row: u64,
    q: Range<usize>,
    scale: Range<usize>,
}

pub struct EngramTable {
    rows: u64,
    head_dim: usize,
    shards: Vec<Shard>,
}

impl EngramTable {
    pub fn open(dir: &Path, geom: &PleGeometry) -> Result<Self> {
        geom.validate()?;
        ensure!(geom.rows <= u32::MAX as u64 + 1, "PLE table exceeds the u32 row index space");
        let meta: TableMeta = serde_json::from_slice(&fs::read(dir.join("ple_meta.json"))?).context("parse ple_meta.json")?;
        ensure!(meta.rows == geom.rows && meta.head_dim == geom.head_dim, "PLE table geometry differs from model geometry");
        ensure!(meta.shards.len() == geom.shards, "PLE table shard count differs from model geometry");
        let mut shards = Vec::with_capacity(meta.shards.len());
        let mut end_row = 0u64;
        for sh in meta.shards {
            let path = dir.join(&sh.file);
            let file = File::open(&path).with_context(|| format!("open PLE shard {}", path.display()))?;
            // The bundle is immutable for the lifetime of the table; random n-gram lookups must disable OS readahead.
            let map = unsafe { Mmap::map(&file)? };
            let _ = map.advise(Advice::Random);
            let st = SafeTensors::deserialize(&map).with_context(|| format!("read PLE shard {}", path.display()))?;
            let q = st.tensor("q")?;
            let scale = st.tensor("scale")?;
            let rows = usize::try_from(sh.rows)?;
            ensure!(rows > 0, "empty PLE shard {}", path.display());
            ensure!(q.dtype() == Dtype::I8 && q.shape() == [rows, meta.head_dim], "invalid PLE q in {}", path.display());
            ensure!(scale.dtype() == Dtype::F16 && scale.shape() == [rows], "invalid PLE scale in {}", path.display());
            end_row = end_row.checked_add(sh.rows).context("PLE shard row count overflow")?;
            ensure!(end_row <= meta.rows, "PLE shards exceed total row count");
            // Retain byte ranges rather than self-referential TensorViews; reads borrow the mmap directly.
            let range = |bytes: &[u8]| {
                let start = bytes.as_ptr() as usize - map.as_ptr() as usize;
                start..start + bytes.len()
            };
            let q = range(q.data());
            let scale = range(scale.data());
            shards.push(Shard { map, end_row, q, scale });
        }
        ensure!(end_row == meta.rows, "PLE shard rows do not sum to total row count");
        Ok(Self { rows: meta.rows, head_dim: meta.head_dim, shards })
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn gather(&self, rows: &[u32], out: &mut [f32]) -> Result<()> {
        ensure!(rows.len().checked_mul(self.head_dim) == Some(out.len()), "PLE gather output has incorrect size");
        for (&row, dst) in rows.iter().zip(out.chunks_exact_mut(self.head_dim)) {
            let row = u64::from(row);
            ensure!(row < self.rows, "PLE row {row} out of bounds");
            let i = self.shards.partition_point(|sh| sh.end_row <= row);
            let start_row = if i == 0 { 0 } else { self.shards[i - 1].end_row };
            let sh = &self.shards[i];
            let local = (row - start_row) as usize;
            let scale_offset = sh.scale.start + local * 2;
            let scale = f16::from_le_bytes([sh.map[scale_offset], sh.map[scale_offset + 1]]).to_f32();
            let q_offset = sh.q.start + local * self.head_dim;
            let src = &sh.map[q_offset..q_offset + self.head_dim];
            dequantize_row(src, scale, dst);
        }
        Ok(())
    }

    pub fn write(dir: &Path, table: &[f32], head_dim: usize, n_shards: usize) -> Result<()> {
        ensure!(head_dim > 0 && table.len().is_multiple_of(head_dim), "invalid PLE table shape");
        let rows = table.len() / head_dim;
        ensure!((1..=rows).contains(&n_shards), "invalid number of PLE shards");
        ensure!(rows as u64 <= u32::MAX as u64 + 1, "PLE table exceeds the u32 row index space");
        fs::create_dir_all(dir)?;
        let mut meta = TableMeta { rows: rows as u64, head_dim, shards: Vec::with_capacity(n_shards) };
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
