//! `DynamicKV` Reversible Host-RAM KV Residuals (Brief 11, ICLR 2027 `iclr2027-15829`).
//!
//! Complements `SealKV4-NVFP4-K4V2` / `SealKV2` on memory-constrained `12–16 GB` laptop Preset A
//! (`max-context`) with **zero extra GPU VRAM**:
//!   - GPU holds the compact low-bit quantized KV blocks (`4,624 B/tok` in SealKV4 or `2,672 B/tok`
//!     in SealKV2).
//!   - Host RAM holds compact per-head symmetric INT8 quantization residuals `R = X_fp16 - X_lowbit`
//!     for cached KV blocks under a strict bounded LRU host-RAM budget (`max_host_bytes`).
//!   - When attention weights spike on specific historical KV blocks (`attn_score >= spike_threshold`),
//!     the scheduler restores those blocks reversibly (`X_restored = X_lowbit + dequant(R)`) back to
//!     near-FP16 fidelity (`cos > 0.9995`, >25x MSE reduction vs bare low-bit V).

use anyhow::{Result, ensure};
use std::collections::{HashMap, VecDeque};

/// Key identifying a paged KV cache block across layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvBlockKey {
    pub layer_idx: u16,
    pub block_id: u32,
}

/// Configuration for `DynamicKV` reversible host-RAM KV residuals.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicKvConfig {
    /// Strict ceiling on host RAM consumed by packed INT8 residuals (bytes).
    pub max_host_bytes: usize,
    /// Minimum attention mass on a KV block required to trigger reversible residual restore.
    pub spike_threshold: f32,
    /// Maximum number of blocks restored per query step to bound PCIe H2D bandwidth.
    pub max_restore_blocks: usize,
}

impl Default for DynamicKvConfig {
    fn default() -> Self {
        Self {
            // Default 2.0 GiB host-RAM residual budget for 12–16 GB Preset A (0 extra GPU VRAM).
            max_host_bytes: 2 * 1024 * 1024 * 1024,
            spike_threshold: 0.08,
            max_restore_blocks: 8,
        }
    }
}

/// Compact symmetric INT8 residual tensor (`scale` per token-head row + `i8` payload).
#[derive(Debug, Clone)]
pub struct PackedInt8Residual {
    pub rows: usize,
    pub cols: usize,
    /// One positive FP32 scale per row (`max_abs / 127.0`).
    pub row_scales: Vec<f32>,
    /// Quantized INT8 residual values `[rows * cols]`.
    pub q_data: Vec<i8>,
}

impl PackedInt8Residual {
    /// Quantize `orig - lowbit` (`[rows, cols]`) into symmetric per-row INT8 residual.
    pub fn pack(orig: &[f32], lowbit: &[f32], rows: usize, cols: usize) -> Result<Self> {
        let n = rows.checked_mul(cols).ok_or_else(|| anyhow::anyhow!("residual size overflow"))?;
        ensure!(
            orig.len() == n && lowbit.len() == n,
            "residual pack length mismatch: orig={} lowbit={} expected={n}",
            orig.len(),
            lowbit.len()
        );
        let mut row_scales = Vec::with_capacity(rows);
        let mut q_data = vec![0i8; n];
        for r in 0..rows {
            let off = r * cols;
            let mut max_abs = 0.0_f32;
            for c in 0..cols {
                let d = (orig[off + c] - lowbit[off + c]).abs();
                if d > max_abs {
                    max_abs = d;
                }
            }
            if max_abs <= 1e-12 {
                row_scales.push(0.0);
                continue;
            }
            let scale = max_abs / 127.0_f32;
            let inv = 127.0_f32 / max_abs;
            row_scales.push(scale);
            for c in 0..cols {
                let q = ((orig[off + c] - lowbit[off + c]) * inv).round().clamp(-127.0, 127.0) as i8;
                q_data[off + c] = q;
            }
        }
        Ok(Self { rows, cols, row_scales, q_data })
    }

    /// Reversibly restore `dst = lowbit + dequant(residual)` in-place on `dst` (initially holding `lowbit`).
    pub fn apply_add_inplace(&self, dst: &mut [f32]) -> Result<()> {
        let n = self.rows * self.cols;
        ensure!(dst.len() == n, "residual apply length mismatch: {} != {n}", dst.len());
        for r in 0..self.rows {
            let s = self.row_scales[r];
            if s == 0.0 {
                continue;
            }
            let off = r * self.cols;
            for c in 0..self.cols {
                dst[off + c] += f32::from(self.q_data[off + c]) * s;
            }
        }
        Ok(())
    }

    pub fn host_bytes(&self) -> usize {
        self.row_scales.len() * std::mem::size_of::<f32>() + self.q_data.len()
    }
}

/// Host-RAM reversible residual payload for one paged KV block (`K` + `V`).
#[derive(Debug, Clone)]
pub struct DynamicKvBlockResidual {
    pub key_res: PackedInt8Residual,
    pub val_res: PackedInt8Residual,
    last_epoch: u64,
}

impl DynamicKvBlockResidual {
    pub fn host_bytes(&self) -> usize {
        self.key_res.host_bytes() + self.val_res.host_bytes()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DynamicKvStats {
    pub stored_blocks: usize,
    pub host_bytes: usize,
    pub gpu_vram_bytes: usize, // Always 0: DynamicKV residuals reside strictly in host RAM.
    pub total_inserted: u64,
    pub total_evicted: u64,
    pub total_spike_restores: u64,
}

/// Bounded-RAM LRU store of reversible host-RAM KV residuals for 12–16 GB Preset A.
pub struct DynamicKvResidualStore {
    cfg: DynamicKvConfig,
    entries: HashMap<KvBlockKey, DynamicKvBlockResidual>,
    lru_queue: VecDeque<(KvBlockKey, u64)>,
    epoch: u64,
    host_bytes: usize,
    total_inserted: u64,
    total_evicted: u64,
    total_spike_restores: u64,
}

impl DynamicKvResidualStore {
    pub fn new(cfg: DynamicKvConfig) -> Self {
        Self {
            cfg,
            entries: HashMap::new(),
            lru_queue: VecDeque::new(),
            epoch: 0,
            host_bytes: 0,
            total_inserted: 0,
            total_evicted: 0,
            total_spike_restores: 0,
        }
    }

    pub fn config(&self) -> DynamicKvConfig {
        self.cfg
    }

    pub fn stats(&self) -> DynamicKvStats {
        DynamicKvStats {
            stored_blocks: self.entries.len(),
            host_bytes: self.host_bytes,
            gpu_vram_bytes: 0,
            total_inserted: self.total_inserted,
            total_evicted: self.total_evicted,
            total_spike_restores: self.total_spike_restores,
        }
    }

    pub fn contains(&self, key: KvBlockKey) -> bool {
        self.entries.contains_key(&key)
    }

    /// Pack and store the `(K, V)` quantization residuals for a single KV block, evicting the
    /// oldest host-RAM entries first if needed to strictly uphold `host_bytes <= max_host_bytes`.
    pub fn store_block(
        &mut self,
        key: KvBlockKey,
        orig_k: &[f32],
        lowbit_k: &[f32],
        orig_v: &[f32],
        lowbit_v: &[f32],
        rows: usize,
        cols: usize,
    ) -> Result<bool> {
        let key_res = PackedInt8Residual::pack(orig_k, lowbit_k, rows, cols)?;
        let val_res = PackedInt8Residual::pack(orig_v, lowbit_v, rows, cols)?;
        let item_bytes = key_res.host_bytes() + val_res.host_bytes();
        if item_bytes > self.cfg.max_host_bytes {
            return Ok(false);
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.host_bytes = self.host_bytes.saturating_sub(prev.host_bytes());
        }
        while self.host_bytes + item_bytes > self.cfg.max_host_bytes {
            if !self.evict_one_lru() {
                break;
            }
        }
        if self.host_bytes + item_bytes > self.cfg.max_host_bytes {
            return Ok(false);
        }
        self.epoch += 1;
        let ep = self.epoch;
        self.entries.insert(key, DynamicKvBlockResidual { key_res, val_res, last_epoch: ep });
        self.lru_queue.push_back((key, ep));
        self.host_bytes += item_bytes;
        self.total_inserted += 1;
        Ok(true)
    }

    /// Select up to `max_restore_blocks` historical blocks whose attention score meets or exceeds
    /// `spike_threshold` and currently have a resident host-RAM residual, ordered by descending score.
    pub fn select_spike_blocks(&self, layer_idx: u16, block_scores: &[(u32, f32)]) -> Vec<u32> {
        let mut hits: Vec<(u32, f32)> = block_scores
            .iter()
            .copied()
            .filter(|&(bid, score)| {
                score.is_finite()
                    && score >= self.cfg.spike_threshold
                    && self.entries.contains_key(&KvBlockKey { layer_idx, block_id: bid })
            })
            .collect();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        hits.truncate(self.cfg.max_restore_blocks);
        hits.into_iter().map(|(bid, _)| bid).collect()
    }

    /// Reversibly restore `(lowbit_k, lowbit_v)` in-place using the host-RAM residual for `key`.
    /// Returns `Ok(true)` if restored, `Ok(false)` on host-cache miss (cold block already evicted).
    pub fn restore_block_inplace(
        &mut self,
        key: KvBlockKey,
        k_buf: &mut [f32],
        v_buf: &mut [f32],
    ) -> Result<bool> {
        let Some(entry) = self.entries.get_mut(&key) else {
            return Ok(false);
        };
        entry.key_res.apply_add_inplace(k_buf)?;
        entry.val_res.apply_add_inplace(v_buf)?;
        self.epoch += 1;
        entry.last_epoch = self.epoch;
        self.lru_queue.push_back((key, self.epoch));
        self.total_spike_restores += 1;
        Ok(true)
    }

    /// Drop residual when a GPU KV block is freed or overwritten.
    pub fn remove_block(&mut self, key: KvBlockKey) -> bool {
        if let Some(prev) = self.entries.remove(&key) {
            self.host_bytes = self.host_bytes.saturating_sub(prev.host_bytes());
            true
        } else {
            false
        }
    }

    fn evict_one_lru(&mut self) -> bool {
        while let Some((k, ep)) = self.lru_queue.pop_front() {
            let is_live = self.entries.get(&k).is_some_and(|e| e.last_epoch == ep);
            if is_live {
                if let Some(prev) = self.entries.remove(&k) {
                    self.host_bytes = self.host_bytes.saturating_sub(prev.host_bytes());
                    self.total_evicted += 1;
                    return true;
                }
            }
        }
        false
    }
}
