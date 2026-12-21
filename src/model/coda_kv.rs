//! Coda (`arXiv:2612.22688`): Lossless Long-Context Hierarchical GPU↔Host-RAM KV Offloading
//! Co-Designed with Sparse/Speculative Drafting (`DFlash-2` / self-speculative) for Qwen4-35B-A3B.
//!
//! Decouples fine-grained sparse-attention / QSA KV pages (`ZF_KV_BLOCK = 16` tokens) from
//! coarse-grained, page-aligned DMA transfer segments (`256` tokens = `16` pages -> `64 KiB–1 MiB`
//! contiguous PCIe4/PCIe5 transfers), paired with:
//! 1. **Log-Structured GPU KV Segment Pool (`CodaSegmentPool`)**: `free`, `full`, and `partial`
//!    (`BTreeSet<(free_pages, seg_id)>`) segment lists; packs allocations into the *most utilized*
//!    partial segment first to preserve free segments for coalesced DMA, and recycles/compacts
//!    from the *least utilized* partial segment first.
//! 2. **Bandwidth-Aware Mixed Draft-Verify Scheduler (`CodaScheduler`)**: Longest-Processing-Time-First
//!    (LPT) bin packing across `gamma + 1` steps so host-RAM verification fetches spread smoothly
//!    across steps instead of stalling PCIe in bursts.
//! 3. **Layer-Pipelined Double-Buffered Prefetch Plan (`CodaPipelinePlan`)**: Reserves free GPU
//!    segments for only `2` QSA layers at a time (`2` out of `8` Qwen4 QSA layers = `4x` smaller
//!    prefetch buffer than step-level prefetch) while recycling the completed layer's segments.

use crate::cuda::ffi::ZF_KV_BLOCK;
use crate::model::arch::ArchConfig;
use crate::model::engine::KvDtype;
use crate::model::presets::VramTier;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeSet, HashMap};

/// Default fine-grained KV page size matching `zinfer`'s `ZF_KV_BLOCK` (`16` tokens).
pub const CODA_DEFAULT_PAGE_TOKENS: usize = ZF_KV_BLOCK;
/// Default coarse-grained page-aligned DMA segment size (`256` tokens = `16` pages, Coda §3.2).
pub const CODA_DEFAULT_SEGMENT_PAGES: usize = 16;

/// Configuration for Coda hierarchical GPU↔Host-RAM KV cache management.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodaConfig {
    /// Tokens per fine-grained KV page (`ZF_KV_BLOCK = 16`).
    pub page_tokens: usize,
    /// Pages packed contiguously inside one DMA-aligned segment (`16` -> `256` tokens/segment).
    pub segment_pages: usize,
    /// Total GPU-resident segments across the KV pool.
    pub gpu_segments: usize,
    /// Total pinned Host-RAM segments for lossless full-context KV backing.
    pub host_segments: usize,
    /// Trigger background compaction when free segments drop below this fraction (`0.02` = 2%).
    pub bg_compact_free_frac: f32,
    /// Target free segment fraction after background compaction (`0.03` = 3%).
    pub bg_compact_target_frac: f32,
    /// Max GPU page utilization before stop-the-world compaction refuses (`0.95` = 95%).
    pub stw_utilization_limit: f32,
    /// Unidirectional Host->GPU interconnect bandwidth in GB/s (PCIe4x16 ~26, PCIe5x16 ~57).
    pub interconnect_bw_gb_s: f64,
    /// Sparse GPU-resident KV retention ratio kept during drafting (e.g. `0.33`).
    pub draft_sparsity_ratio: f32,
    /// Number of double-buffered layers for layer-pipelined KV prefetching (always `2`).
    pub pipeline_buffer_layers: usize,
}

impl Default for CodaConfig {
    fn default() -> Self {
        Self {
            page_tokens: CODA_DEFAULT_PAGE_TOKENS,
            segment_pages: CODA_DEFAULT_SEGMENT_PAGES,
            gpu_segments: 128,
            host_segments: 4096,
            bg_compact_free_frac: 0.02,
            bg_compact_target_frac: 0.03,
            stw_utilization_limit: 0.95,
            interconnect_bw_gb_s: 57.0,
            draft_sparsity_ratio: 0.33,
            pipeline_buffer_layers: 2,
        }
    }
}

impl CodaConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.page_tokens > 0 && self.segment_pages > 0, "Coda page/segment sizes must be > 0");
        ensure!(self.gpu_segments >= 4, "Coda requires >= 4 GPU segments (got {})", self.gpu_segments);
        ensure!(self.host_segments >= self.gpu_segments, "host_segments must be >= gpu_segments");
        ensure!(self.interconnect_bw_gb_s > 0.0, "interconnect_bw_gb_s must be > 0");
        ensure!(
            self.draft_sparsity_ratio > 0.0 && self.draft_sparsity_ratio <= 1.0,
            "draft_sparsity_ratio must be in (0, 1]"
        );
        ensure!(self.pipeline_buffer_layers >= 2, "layer-pipelined prefetch requires >= 2 buffers");
        Ok(())
    }

    pub fn tokens_per_segment(&self) -> usize {
        self.page_tokens * self.segment_pages
    }

    /// Recommended Coda hierarchical offload configuration for a P4 GPU VRAM tier on Qwen4-35B-A3B.
    pub fn for_p4_tier(tier: VramTier, kv_dtype: KvDtype, host_ram_kv_gib: f64) -> Self {
        let arch = ArchConfig::hua35b();
        let bytes_per_tok_all_qsa = qwen4_kv_bytes_per_token_all_layers(&arch, kv_dtype).max(1);
        let seg_toks = CODA_DEFAULT_PAGE_TOKENS * CODA_DEFAULT_SEGMENT_PAGES;
        let seg_bytes_all = seg_toks * bytes_per_tok_all_qsa;
        let gpu_tokens = match tier {
            VramTier::Gb12 => 32_768,
            VramTier::Gb16Laptop => 65_536,
            VramTier::Gb24 => 131_072,
            VramTier::Gb32 => 262_144,
        };
        let gpu_segments = (gpu_tokens / seg_toks).max(16);
        let host_bytes = (host_ram_kv_gib.max(2.0) * (1u64 << 30) as f64) as usize;
        let host_segments = (host_bytes / seg_bytes_all).max(gpu_segments * 2);
        let pcie_bw = match tier {
            VramTier::Gb12 | VramTier::Gb16Laptop => 26.0, // PCIe4x16 / mobile PCIe
            VramTier::Gb24 => 32.0,
            VramTier::Gb32 => 57.0, // RTX 5090 PCIe5x16
        };
        Self {
            gpu_segments,
            host_segments,
            interconnect_bw_gb_s: pcie_bw,
            ..Self::default()
        }
    }
}

/// Approximate per-token KV bytes across all QSA full-attention layers (`8` on Qwen4-35B-A3B).
pub fn qwen4_kv_bytes_per_token_all_layers(arch: &ArchConfig, kv_dtype: KvDtype) -> usize {
    let n_qsa = arch.full_layers().count();
    let k_blk = unsafe { crate::cuda::ffi::zf_kv_k_block_bytes(kv_dtype.code(), arch.head_dim as i32) };
    let v_blk = unsafe { crate::cuda::ffi::zf_kv_v_block_bytes(kv_dtype.code(), arch.head_dim as i32) };
    let per_layer_blk = arch.num_kv_heads * (k_blk + v_blk);
    (n_qsa * per_layer_blk) / ZF_KV_BLOCK.max(1)
}

/// Physical location of a single KV page inside a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CodaPageId {
    pub segment_id: usize,
    pub page_offset: usize,
}

impl CodaPageId {
    #[inline]
    pub fn flat_index(self, segment_pages: usize) -> usize {
        self.segment_id * segment_pages + self.page_offset
    }
}

#[derive(Debug, Clone)]
struct SegmentMeta {
    free_bitmap: u64, // bit i == 1 means page i is free (supports up to 64 pages/segment)
    free_count: usize,
    total_pages: usize,
}

/// Result of one coalesced Host->GPU DMA transfer plan over contiguous evicted pages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescedDmaRun {
    pub host_start_page: usize,
    pub num_pages: usize,
    pub transfer_bytes: usize,
}

/// Coda §3.2 Log-Structured GPU KV Segment Pool.
///
/// Maintains `free_segments`, `full_segments`, and an ordered `partial_segments` tree
/// (`BTreeSet<(free_pages, segment_id)>`) enabling O(log S) lookup of:
/// - **Most-utilized partial segment** (`first()`) for page allocation -> minimizes fragmentation.
/// - **Least-utilized partial segment** (`last()`) for compaction -> maximizes freed segments per copy.
#[derive(Debug, Clone)]
pub struct CodaSegmentPool {
    cfg: CodaConfig,
    segments: Vec<SegmentMeta>,
    free_segments: Vec<usize>,
    full_segments: BTreeSet<usize>,
    /// Ordered by `(free_count, segment_id)`: `first()` = most utilized, `last()` = least utilized.
    partial_segments: BTreeSet<(usize, usize)>,
    /// Logical key `(req_id, layer_idx, logical_page)` -> physical GPU `CodaPageId`.
    page_tables: HashMap<(u64, usize, usize), CodaPageId>,
    /// Reverse lookup `flat_page -> logical key` for exact O(1) segment recycling/migration.
    reverse_map: Vec<Option<(u64, usize, usize)>>,
    pub migrations_total: usize,
    pub compactions_total: usize,
}

impl CodaSegmentPool {
    pub fn new(cfg: CodaConfig) -> Result<Self> {
        cfg.validate()?;
        ensure!(cfg.segment_pages <= 64, "CodaSegmentPool bitmap supports <= 64 pages/segment");
        let full_mask = if cfg.segment_pages == 64 { u64::MAX } else { (1u64 << cfg.segment_pages) - 1 };
        let mut segments = Vec::with_capacity(cfg.gpu_segments);
        let mut free_segments = Vec::with_capacity(cfg.gpu_segments);
        for sid in 0..cfg.gpu_segments {
            segments.push(SegmentMeta {
                free_bitmap: full_mask,
                free_count: cfg.segment_pages,
                total_pages: cfg.segment_pages,
            });
            free_segments.push(cfg.gpu_segments - 1 - sid);
        }
        let reverse_map = vec![None; cfg.gpu_segments * cfg.segment_pages];
        Ok(Self {
            cfg,
            segments,
            free_segments,
            full_segments: BTreeSet::new(),
            partial_segments: BTreeSet::new(),
            page_tables: HashMap::new(),
            reverse_map,
            migrations_total: 0,
            compactions_total: 0,
        })
    }

    pub fn free_segment_count(&self) -> usize {
        self.free_segments.len()
    }

    pub fn partial_segment_count(&self) -> usize {
        self.partial_segments.len()
    }

    pub fn full_segment_count(&self) -> usize {
        self.full_segments.len()
    }

    pub fn allocated_pages(&self) -> usize {
        self.page_tables.len()
    }

    pub fn total_pages(&self) -> usize {
        self.cfg.gpu_segments * self.cfg.segment_pages
    }

    pub fn utilization(&self) -> f32 {
        self.allocated_pages() as f32 / self.total_pages().max(1) as f32
    }

    pub fn needs_bg_compaction(&self) -> bool {
        let thresh = ((self.cfg.gpu_segments as f32) * self.cfg.bg_compact_free_frac).ceil() as usize;
        self.free_segments.len() < thresh.max(1)
    }

    /// Allocate one fine-grained KV page by packing into the **most utilized** partial segment first
    /// (preserving whole free segments for coalesced Host->GPU DMA transfers).
    pub fn alloc_page(&mut self, req_id: u64, layer_idx: usize, logical_page: usize) -> Result<CodaPageId> {
        let key = (req_id, layer_idx, logical_page);
        if let Some(&existing) = self.page_tables.get(&key) {
            return Ok(existing);
        }

        let sid = if let Some(&(free_c, sid)) = self.partial_segments.first() {
            self.partial_segments.remove(&(free_c, sid));
            sid
        } else {
            self.alloc_segment_internal()?
        };

        let meta = &mut self.segments[sid];
        let off = meta.free_bitmap.trailing_zeros() as usize;
        ensure!(off < meta.total_pages, "corrupt segment bitmap on segment {sid}");
        meta.free_bitmap &= !(1u64 << off);
        meta.free_count -= 1;

        if meta.free_count == 0 {
            self.full_segments.insert(sid);
        } else {
            self.partial_segments.insert((meta.free_count, sid));
        }

        let pid = CodaPageId { segment_id: sid, page_offset: off };
        self.page_tables.insert(key, pid);
        self.reverse_map[pid.flat_index(self.cfg.segment_pages)] = Some(key);
        Ok(pid)
    }

    /// Allocate a whole contiguous free GPU segment for coalesced Host->GPU DMA prefetching.
    /// Automatically compacts fragmented partial segments if the free list is empty and
    /// utilization is below `stw_utilization_limit`.
    pub fn alloc_whole_segment(&mut self) -> Result<usize> {
        if self.free_segments.is_empty() && self.utilization() < self.cfg.stw_utilization_limit {
            let target = ((self.cfg.gpu_segments as f32) * self.cfg.bg_compact_target_frac).ceil().max(1.0) as usize;
            let _ = self.compact_to_free_target(target);
        }
        self.alloc_segment_internal()
    }

    fn alloc_segment_internal(&mut self) -> Result<usize> {
        let sid = self.free_segments.pop().ok_or_else(|| anyhow::anyhow!("Coda GPU KV pool exhausted"))?;
        debug_assert_eq!(self.segments[sid].free_count, self.cfg.segment_pages);
        Ok(sid)
    }

    /// Free one logical KV page and update its segment's free/partial/full state.
    pub fn free_page(&mut self, req_id: u64, layer_idx: usize, logical_page: usize) -> bool {
        let key = (req_id, layer_idx, logical_page);
        let Some(pid) = self.page_tables.remove(&key) else {
            return false;
        };
        self.reverse_map[pid.flat_index(self.cfg.segment_pages)] = None;
        let sid = pid.segment_id;
        let old_free = self.segments[sid].free_count;
        if old_free == 0 {
            self.full_segments.remove(&sid);
        } else {
            self.partial_segments.remove(&(old_free, sid));
        }
        let meta = &mut self.segments[sid];
        meta.free_bitmap |= 1u64 << pid.page_offset;
        meta.free_count += 1;
        if meta.free_count == meta.total_pages {
            self.free_segments.push(sid);
        } else {
            self.partial_segments.insert((meta.free_count, sid));
        }
        true
    }

    /// Lookup physical GPU page for `(req_id, layer_idx, logical_page)`.
    pub fn lookup_page(&self, req_id: u64, layer_idx: usize, logical_page: usize) -> Option<CodaPageId> {
        self.page_tables.get(&(req_id, layer_idx, logical_page)).copied()
    }

    /// Coda §3.2 Segment Recycling: migrate all valid pages out of `src_sid` into other most-utilized
    /// segments, atomically updating page tables, and return `src_sid` to `free_segments`.
    pub fn recycle_segment(&mut self, src_sid: usize) -> Result<usize> {
        ensure!(src_sid < self.segments.len(), "invalid segment id {src_sid}");
        let seg_pages = self.cfg.segment_pages;
        let old_free = self.segments[src_sid].free_count;
        if old_free == seg_pages {
            return Ok(0);
        }

        // Remove `src_sid` from active allocation pools so destination pages never land back inside it.
        if old_free == 0 {
            self.full_segments.remove(&src_sid);
        } else {
            self.partial_segments.remove(&(old_free, src_sid));
        }

        let mut valid_keys = Vec::new();
        for off in 0..seg_pages {
            let flat = src_sid * seg_pages + off;
            if let Some(key) = self.reverse_map[flat].take() {
                valid_keys.push(key);
                self.page_tables.remove(&key);
            }
        }

        // Migrate valid pages into other segments (packing most-utilized partial segments first).
        let mut migrated = 0usize;
        for key in valid_keys {
            let new_pid = self.alloc_page(key.0, key.1, key.2)?;
            debug_assert_ne!(new_pid.segment_id, src_sid);
            migrated += 1;
        }
        self.migrations_total += migrated;

        let full_mask = if seg_pages == 64 { u64::MAX } else { (1u64 << seg_pages) - 1 };
        self.segments[src_sid].free_bitmap = full_mask;
        self.segments[src_sid].free_count = seg_pages;
        self.free_segments.push(src_sid);
        Ok(migrated)
    }

    /// Coda §3.2 Segment Compaction: compact least-utilized partial segments until at least
    /// `target_free_segments` whole free segments exist. Returns number of segments reclaimed.
    pub fn compact_to_free_target(&mut self, target_free_segments: usize) -> Result<usize> {
        let mut reclaimed = 0usize;
        while self.free_segments.len() < target_free_segments {
            // Least utilized partial segment has the LARGEST `free_count` -> `partial_segments.last()`.
            let Some(&(_free_c, cand_sid)) = self.partial_segments.last() else {
                break;
            };
            // Ensure remaining partial/free capacity outside `cand_sid` can absorb its live pages.
            let live_in_cand = self.cfg.segment_pages - self.segments[cand_sid].free_count;
            let free_elsewhere = (self.total_pages() - self.allocated_pages()) - self.segments[cand_sid].free_count;
            if live_in_cand > free_elsewhere {
                break;
            }
            self.recycle_segment(cand_sid)?;
            reclaimed += 1;
            self.compactions_total += 1;
        }
        Ok(reclaimed)
    }

    /// Coalesce a sorted list of evicted host KV page indices into contiguous segment-bounded DMA
    /// transfer runs (Coda §3.2 Host KV chunk coalescing).
    pub fn coalesce_host_dma_runs(&self, sorted_host_pages: &[usize], page_bytes: usize) -> Vec<CoalescedDmaRun> {
        if sorted_host_pages.is_empty() {
            return Vec::new();
        }
        let seg_pages = self.cfg.segment_pages;
        let mut runs = Vec::new();
        let mut start = sorted_host_pages[0];
        let mut prev = start;
        let mut count = 1usize;
        for &p in &sorted_host_pages[1..] {
            let same_chunk = (p / seg_pages) == (start / seg_pages);
            if p == prev + 1 && same_chunk {
                count += 1;
                prev = p;
            } else {
                runs.push(CoalescedDmaRun {
                    host_start_page: start,
                    num_pages: count,
                    transfer_bytes: count * page_bytes,
                });
                start = p;
                prev = p;
                count = 1;
            }
        }
        runs.push(CoalescedDmaRun {
            host_start_page: start,
            num_pages: count,
            transfer_bytes: count * page_bytes,
        });
        runs
    }
}

/// One in-flight long-context request scheduled by `CodaScheduler`.
#[derive(Debug, Clone, Copy)]
pub struct CodaRequestLoad {
    pub req_id: u64,
    pub context_tokens: usize,
    /// Fraction of KV pages evicted to host RAM (`1.0 - draft_sparsity_ratio`).
    pub offloaded_frac: f32,
    /// Estimated KV fetch time over PCIe/NVLink-C2C (ms).
    pub kv_fetch_ms: f64,
    /// Extra GPU verification compute time relative to a single draft step (ms).
    pub extra_verify_compute_ms: f64,
}

impl CodaRequestLoad {
    /// Net exposed fetch time `max(0, kv_fetch_ms - extra_verify_compute_ms)` (Coda §3.3).
    #[inline]
    pub fn net_fetch_ms(&self) -> f64 {
        (self.kv_fetch_ms - self.extra_verify_compute_ms).max(0.0)
    }
}

/// Resulting mixed draft-verify schedule across `gamma + 1` steps.
#[derive(Debug, Clone)]
pub struct CodaMixedSchedule {
    pub gamma: usize,
    /// `verify_step_assignments[step]` lists `req_id`s verifying in `step in 0..=gamma`.
    pub verify_step_assignments: Vec<Vec<u64>>,
    /// Total net exposed KV fetch load (ms) assigned to each step.
    pub step_net_fetch_ms: Vec<f64>,
    /// Peak step load across the `gamma + 1` steps vs bursty all-at-once verification load.
    pub peak_step_load_ms: f64,
    pub bursty_load_ms: f64,
}

/// Coda §3.3 Bandwidth-Aware Mixed Draft-Verify LPT Scheduler.
pub struct CodaScheduler;

impl CodaScheduler {
    /// Schedule each request's single verification pass into one of `gamma + 1` mixed steps via
    /// Longest-Processing-Time-First (LPT) bin packing to eliminate bursty PCIe stalls.
    pub fn schedule_lpt(requests: &[CodaRequestLoad], gamma: usize) -> CodaMixedSchedule {
        let n_steps = gamma + 1;
        let mut sorted: Vec<CodaRequestLoad> = requests.to_vec();
        sorted.sort_by(|a, b| b.net_fetch_ms().total_cmp(&a.net_fetch_ms()).then_with(|| a.req_id.cmp(&b.req_id)));

        let mut verify_step_assignments = vec![Vec::new(); n_steps];
        let mut step_net_fetch_ms = vec![0.0_f64; n_steps];
        let bursty_load_ms: f64 = sorted.iter().map(CodaRequestLoad::net_fetch_ms).sum();

        for req in sorted {
            let (best_step, _) = step_net_fetch_ms
                .iter()
                .enumerate()
                .min_by(|a, b| a.1.total_cmp(b.1).then_with(|| a.0.cmp(&b.0)))
                .unwrap();
            verify_step_assignments[best_step].push(req.req_id);
            step_net_fetch_ms[best_step] += req.net_fetch_ms();
        }

        let peak_step_load_ms = step_net_fetch_ms.iter().copied().fold(0.0_f64, f64::max);
        CodaMixedSchedule {
            gamma,
            verify_step_assignments,
            step_net_fetch_ms,
            peak_step_load_ms,
            bursty_load_ms,
        }
    }
}

/// Coda §3.4 Layer-Pipelined Double-Buffered Prefetch Memory & Bandwidth Plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodaPipelinePlan {
    pub n_qsa_layers: usize,
    pub pipeline_buffer_layers: usize,
    pub per_layer_prefetch_bytes: usize,
    pub layer_pipelined_buffer_bytes: usize,
    pub step_level_buffer_bytes: usize,
    pub buffer_memory_reduction_x: f64,
    pub estimated_verify_fetch_ms: f64,
}

impl CodaPipelinePlan {
    /// Compute exact double-buffered layer-pipelined prefetch VRAM vs naive all-layer prefetch
    /// for a verifying batch with `offloaded_tokens` evicted QSA tokens.
    pub fn compute(arch: &ArchConfig, kv_dtype: KvDtype, cfg: &CodaConfig, offloaded_tokens: usize) -> Self {
        let n_qsa = arch.full_layers().count().max(1);
        let all_layer_bytes = offloaded_tokens * qwen4_kv_bytes_per_token_all_layers(arch, kv_dtype);
        let per_layer_bytes = all_layer_bytes / n_qsa;
        let pipe_layers = cfg.pipeline_buffer_layers.min(n_qsa);
        let pipe_bytes = per_layer_bytes * pipe_layers;
        let reduction = if pipe_bytes > 0 { all_layer_bytes as f64 / pipe_bytes as f64 } else { 1.0 };
        let bw_bytes_per_ms = cfg.interconnect_bw_gb_s * 1e6; // GB/s -> bytes/ms
        let fetch_ms = if bw_bytes_per_ms > 0.0 { all_layer_bytes as f64 / bw_bytes_per_ms } else { 0.0 };
        Self {
            n_qsa_layers: n_qsa,
            pipeline_buffer_layers: pipe_layers,
            per_layer_prefetch_bytes: per_layer_bytes,
            layer_pipelined_buffer_bytes: pipe_bytes,
            step_level_buffer_bytes: all_layer_bytes,
            buffer_memory_reduction_x: reduction,
            estimated_verify_fetch_ms: fetch_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coda_log_structured_pool_packs_compacts_and_coalesces_dma() {
        let cfg = CodaConfig {
            page_tokens: 16,
            segment_pages: 8,
            gpu_segments: 6,
            host_segments: 32,
            ..CodaConfig::default()
        };
        let mut pool = CodaSegmentPool::new(cfg).unwrap();
        assert_eq!(pool.free_segment_count(), 6);

        // Allocate 16 pages across 2 segments -> packs into 2 full segments, 4 whole segments stay free!
        for lp in 0..16 {
            pool.alloc_page(1, 0, lp).unwrap();
        }
        assert_eq!(pool.full_segment_count(), 2);
        assert_eq!(pool.partial_segment_count(), 0);
        assert_eq!(pool.free_segment_count(), 4);

        // Free 6 pages from segment A and 6 from segment B -> 2 fragmented partial segments (2 live pages each).
        for lp in 0..6 {
            assert!(pool.free_page(1, 0, lp));
            assert!(pool.free_page(1, 0, 8 + lp));
        }
        assert_eq!(pool.partial_segment_count(), 2);
        assert_eq!(pool.free_segment_count(), 4);

        // Compaction migrates the 2 live pages from one partial segment into the other, reclaiming a whole free segment!
        let reclaimed = pool.compact_to_free_target(5).unwrap();
        assert_eq!(reclaimed, 1);
        assert_eq!(pool.free_segment_count(), 5);
        assert_eq!(pool.allocated_pages(), 4);
        // Every surviving logical page remains intact and addressable!
        for lp in [6usize, 7, 14, 15] {
            assert!(pool.lookup_page(1, 0, lp).is_some(), "missing logical page {lp} after recycle");
        }

        // Coalesce contiguous evicted host pages within each 8-page host chunk into large DMA runs.
        let runs = pool.coalesce_host_dma_runs(&[0, 1, 2, 3, 5, 6, 8, 9, 10], 8192);
        assert_eq!(runs.len(), 3);
        assert_eq!(runs[0], CoalescedDmaRun { host_start_page: 0, num_pages: 4, transfer_bytes: 32_768 });
        assert_eq!(runs[1], CoalescedDmaRun { host_start_page: 5, num_pages: 2, transfer_bytes: 16_384 });
        assert_eq!(runs[2], CoalescedDmaRun { host_start_page: 8, num_pages: 3, transfer_bytes: 24_576 });
    }

    #[test]
    fn coda_lpt_scheduler_and_layer_pipeline_eliminate_bursts() {
        let reqs = [
            CodaRequestLoad { req_id: 1, context_tokens: 131_072, offloaded_frac: 0.67, kv_fetch_ms: 12.0, extra_verify_compute_ms: 2.0 },
            CodaRequestLoad { req_id: 2, context_tokens: 131_072, offloaded_frac: 0.67, kv_fetch_ms: 10.0, extra_verify_compute_ms: 2.0 },
            CodaRequestLoad { req_id: 3, context_tokens: 65_536, offloaded_frac: 0.67, kv_fetch_ms: 6.0, extra_verify_compute_ms: 1.0 },
            CodaRequestLoad { req_id: 4, context_tokens: 65_536, offloaded_frac: 0.67, kv_fetch_ms: 5.0, extra_verify_compute_ms: 1.0 },
        ];
        let sched = CodaScheduler::schedule_lpt(&reqs, 3); // 4 mixed steps
        assert_eq!(sched.verify_step_assignments.len(), 4);
        assert!((sched.bursty_load_ms - 27.0).abs() < 1e-6);
        assert!((sched.peak_step_load_ms - 10.0).abs() < 1e-6); // 2.7x lower peak fetch stall!

        // Layer-pipelined prefetch on Qwen4-35B-A3B (10 QSA layers, 2 double-buffered layers) gives 5x smaller buffer!
        let arch = ArchConfig::hua35b();
        let cfg = CodaConfig::for_p4_tier(VramTier::Gb16Laptop, KvDtype::SealKv4, 16.0);
        let plan = CodaPipelinePlan::compute(&arch, KvDtype::SealKv4, &cfg, 100_000);
        assert_eq!(plan.n_qsa_layers, 10);
        assert_eq!(plan.pipeline_buffer_layers, 2);
        assert!((plan.buffer_memory_reduction_x - 5.0).abs() < 1e-6);
    }
}
