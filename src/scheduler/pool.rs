use super::radix::{BLOCK_SIZE, CkptBackend, CkptSource, HybridRadixCache, NodeId};
use anyhow::Result;
use serde_json::{Value, json};

/// Device hooks the pool needs besides checkpoint movement.
pub trait PoolBackend: CkptBackend {
    /// Write `blocks` into `block_tables[slot, start..start+len]`.
    fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()>;
    /// Zero every GDN recurrent and convolution state and the PLE convolution history of `slot`.
    fn zero_recurrent(&mut self, slot: usize) -> Result<()>;
}

#[derive(Debug, Clone, Default)]
pub struct SlotMeta {
    pub slot_id: usize,
    pub active: bool,
    pub tokens: Vec<u32>,
    /// Sparse `(pos, synthetic_radix_key)` overrides for content-addressed Latent Clipboard slots.
    /// Keeps `tokens` pure vocab IDs for PLE/Engram/penalties while keying Radix pages on content hashes.
    pub radix_overrides: Vec<(usize, u32)>,
    pub cache_key: u64,
    pub blocks: Vec<u32>,
    pub seq_len: usize,
    pub is_multimodal: bool,
    pub radix_node: Option<NodeId>,
    pub decode_ckpt_node: Option<NodeId>,
    pub radix_shared_blocks: usize,
    pub last_ckpt_tokens: usize,
}
/// Dedicated uncacheable auxiliary slot for 5-in-1 stateless endpoints (`/v1/embeddings`,
/// `/v1/rerank`, `/v1/spotlight`, `/v1/decisions`, state probes, plugins). Uses its own reserved
/// block slice `[block_base .. block_base + num_blocks)` and borrows only already-free chat blocks
/// if a call exceeds its dedicated slice—NEVER evicting warm chat Radix KV pages.
#[derive(Debug, Clone)]
pub struct AuxSlot {
    pub slot_id: usize,
    pub block_base: u32,
    pub num_blocks: usize,
    pub active: bool,
    pub borrowed_blocks: Vec<u32>,
    pub calls: u64,
    pub blocks_reused: u64,
    pub evictions_prevented: u64,
}

pub struct PagedSwarmPool<B: PoolBackend> {
    pub max_seqs: usize,
    pub max_seq_len: usize,
    pub max_blocks_per_seq: usize,
    pub num_blocks: usize,
    pub pool_tokens: usize,
    pub free_blocks: Vec<u32>,
    pub slots: Vec<SlotMeta>,
    pub aux_slot: Option<AuxSlot>,
    pub radix: HybridRadixCache,
    pub backend: B,
    pub dn_dtype: &'static str,
    canonical_scratch: Vec<u32>,
    duplicate_scratch: Vec<u32>,
}

/// Python: 512-token checkpoints up to 4K tokens, 2048-token checkpoints beyond.
pub fn ckpt_interval_for(seq_len: usize) -> usize {
    if seq_len <= 4096 { 512 } else { 2048 }
}

impl<B: PoolBackend> PagedSwarmPool<B> {
    pub fn new(backend: B, max_seqs: usize, pool_tokens: usize, max_seq_len: usize, max_gpu_ckpts: usize, max_cpu_ckpts: usize) -> Self {
        let num_blocks = (pool_tokens / BLOCK_SIZE).max(64);
        Self {
            max_seqs,
            max_seq_len,
            max_blocks_per_seq: max_seq_len.div_ceil(BLOCK_SIZE),
            num_blocks,
            pool_tokens: num_blocks * BLOCK_SIZE,
            free_blocks: (0..num_blocks as u32).rev().collect(),
            slots: (0..max_seqs).map(|i| SlotMeta { slot_id: i, cache_key: 3, ..Default::default() }).collect(),
            aux_slot: None,
            radix: HybridRadixCache::new(max_gpu_ckpts, max_cpu_ckpts),
            backend,
            dn_dtype: "float32",
            canonical_scratch: Vec::new(),
            duplicate_scratch: Vec::new(),
        }
    }

    /// Attach a dedicated uncacheable auxiliary slot (`slot_id >= max_seqs`, reserved KV blocks
    /// `[block_base .. block_base + num_blocks)` outside the chat Radix pool).
    pub fn with_aux_slot(mut self, slot_id: usize, block_base: u32, num_blocks: usize) -> Self {
        self.aux_slot = Some(AuxSlot {
            slot_id,
            block_base,
            num_blocks,
            active: false,
            borrowed_blocks: Vec::new(),
            calls: 0,
            blocks_reused: 0,
            evictions_prevented: 0,
        });
        self
    }

    pub fn block_table(&self, slot: usize) -> &[u32] {
        &self.slots[slot].blocks
    }

    pub fn slot(&self, slot: usize) -> &SlotMeta {
        &self.slots[slot]
    }

    pub fn slot_mut(&mut self, slot: usize) -> &mut SlotMeta {
        &mut self.slots[slot]
    }

    pub fn has_available_slot(&self) -> bool {
        self.slots.iter().any(|s| !s.active)
    }

    /// Free blocks immediately available plus unlocked radix blocks `ensure_blocks` can evict.
    pub fn available_blocks(&self) -> usize {
        self.free_blocks.len() + self.radix.evictable_blocks()
    }

    /// Acquire a free slot, restoring the deepest checkpointed radix prefix when available.
    /// Returns `(slot_id, matched_tokens)`.
    pub fn acquire_slot(&mut self, prompt: &[u32], cache_key: u64, is_multimodal: bool) -> Result<Option<(usize, usize)>> {
        self.acquire_slot_with_keys(prompt, None, cache_key, is_multimodal)
    }

    /// Acquire a free slot using optional `radix_keys` (`len == prompt.len()`) for Radix lookup/commit
    /// while keeping `SlotMeta::tokens` pure vocab IDs for PLE/Engram consistency.
    pub fn acquire_slot_with_keys(
        &mut self,
        prompt: &[u32],
        radix_keys: Option<&[u32]>,
        cache_key: u64,
        is_multimodal: bool,
    ) -> Result<Option<(usize, usize)>> {
        let Some(sid) = self.slots.iter().position(|s| !s.active) else { return Ok(None) };
        {
            let s = &mut self.slots[sid];
            s.active = true;
            s.cache_key = cache_key;
            s.is_multimodal = is_multimodal;
            s.radix_overrides.clear();
            if let Some(keys) = radix_keys {
                for (pos, (&tok, &key)) in prompt.iter().zip(keys.iter()).enumerate() {
                    if tok != key {
                        s.radix_overrides.push((pos, key));
                    }
                }
            }
            s.radix_node = None;
            s.decode_ckpt_node = None;
            s.radix_shared_blocks = 0;
            s.last_ckpt_tokens = 0;
            s.seq_len = 0;
        }
        let lookup = radix_keys.unwrap_or(prompt);
        if !is_multimodal
            && lookup.len() > BLOCK_SIZE
            && let Some((node, matched)) = self.radix.match_prefix_into(lookup, cache_key, &mut self.slots[sid].blocks)
        {
            if self.radix.restore_checkpoint(node, sid, &mut self.backend)? {
                let s = &mut self.slots[sid];
                s.radix_node = Some(node);
                s.radix_shared_blocks = s.blocks.len();
                s.tokens.extend_from_slice(&prompt[..matched]);
                s.seq_len = matched;
                s.last_ckpt_tokens = matched;
                self.backend.set_block_table(sid, 0, &s.blocks)?;
                return Ok(Some((sid, matched)));
            }
            self.slots[sid].blocks.clear();
            self.radix.dec_lock(Some(node));
        }
        self.backend.zero_recurrent(sid)?;
        Ok(Some((sid, 0)))
    }

    /// Insert `len` tokens (page-aligned) of `slot` into the radix tree and snapshot its recurrent state.
    /// When `rolling` is true, any previous in-turn decode checkpoint for this slot is dropped so a long
    /// assistant turn consumes at most one checkpoint slot instead of thrashing LRU.
    pub fn checkpoint_slot_at(
        &mut self,
        slot_id: usize,
        len: usize,
        prefix_idx: Option<usize>,
        rolling: bool,
        is_anchor: bool,
    ) -> Result<()> {
        let s = &self.slots[slot_id];
        if s.is_multimodal || len < BLOCK_SIZE || !len.is_multiple_of(BLOCK_SIZE) || len <= s.last_ckpt_tokens {
            return Ok(());
        }
        let n_pages = len / BLOCK_SIZE;
        if s.blocks.len() < n_pages || s.tokens.len() < len {
            return Ok(());
        }
        let prev_rolling = if rolling { s.decode_ckpt_node } else { None };
        let (cache_key, shared, old_node) = (s.cache_key, s.radix_shared_blocks, s.radix_node);
        if let Some(prev) = prev_rolling {
            // Free the slot's prior rolling checkpoint BEFORE saving the replacement so `save()`
            // reuses its GPU slot directly instead of demoting it to CPU and evicting another
            // conversation's checkpoint. Anchors, branch points, and shared-locked nodes are kept.
            self.radix.drop_node_checkpoint(prev);
        }
        let s = &self.slots[slot_id];
        let src = match prefix_idx {
            Some(idx) => CkptSource::Prefix(idx),
            None => CkptSource::Live,
        };
        let keyed_buf: Option<Vec<u32>> = if s.radix_overrides.is_empty() {
            None
        } else {
            let mut buf = s.tokens[..len].to_vec();
            for &(pos, key) in &s.radix_overrides {
                if pos < len {
                    buf[pos] = key;
                }
            }
            Some(buf)
        };
        let radix_slice = keyed_buf.as_deref().unwrap_or(&s.tokens[..len]);
        let new_node = self.radix.insert_prefix_with_source_into(
            radix_slice, &s.blocks[..n_pages], cache_key, slot_id, shared, src, &mut self.backend,
            &mut self.canonical_scratch, &mut self.duplicate_scratch,
        )?;
        self.free_blocks.extend_from_slice(&self.duplicate_scratch);
        if let Some(nn) = new_node {
            self.radix.inc_lock(Some(nn));
            if old_node.is_some() {
                self.radix.dec_lock(old_node);
            }
            if is_anchor {
                self.radix.mark_anchor(nn);
            }
            let s = &mut self.slots[slot_id];
            s.radix_node = Some(nn);
            let canonical = &self.canonical_scratch;
            s.radix_shared_blocks = canonical.len();
            s.blocks[..canonical.len()].copy_from_slice(canonical);
            s.last_ckpt_tokens = len;
            if rolling {
                s.decode_ckpt_node = Some(nn);
            }
            self.backend.set_block_table(slot_id, 0, canonical)?;
        }
        Ok(())
    }

    /// Insert every full page of `slot` into the radix tree and snapshot its recurrent state.
    pub fn checkpoint_slot(&mut self, slot_id: usize) -> Result<()> {
        let len = self.slots[slot_id].seq_len;
        self.checkpoint_slot_at(slot_id, len, None, false, false)
    }

    /// Rolling decode checkpoint: replaces the slot's previous in-turn decode checkpoint in-place.
    pub fn checkpoint_slot_rolling(&mut self, slot_id: usize) -> Result<()> {
        let len = self.slots[slot_id].seq_len;
        self.checkpoint_slot_at(slot_id, len, None, true, false)
    }

    /// High-priority prefix anchor checkpoint (e.g. system prompt + tools boundary).
    pub fn checkpoint_slot_anchor(&mut self, slot_id: usize) -> Result<()> {
        let len = self.slots[slot_id].seq_len;
        self.checkpoint_slot_at(slot_id, len, None, false, true)
    }

    /// End-of-prefill turn-boundary checkpoint: drops any intermediate prefill rolling checkpoint
    /// in-place so a long prefill consumes at most one checkpoint slot, then saves a non-rolling
    /// checkpoint (`decode_ckpt_node = None`) so subsequent rolling decode checkpoints advance
    /// independently without deleting the turn-boundary reuse point for the next agent turn.
    pub fn checkpoint_slot_turn_boundary(&mut self, slot_id: usize) -> Result<()> {
        let s = &self.slots[slot_id];
        let len = s.seq_len;
        if s.is_multimodal
            || len < BLOCK_SIZE
            || !len.is_multiple_of(BLOCK_SIZE)
            || len <= s.last_ckpt_tokens
            || s.blocks.len() < len / BLOCK_SIZE
            || s.tokens.len() < len
        {
            return Ok(());
        }
        if let Some(prev) = self.slots[slot_id].decode_ckpt_node.take() {
            self.radix.drop_node_checkpoint(prev);
        }
        self.checkpoint_slot_at(slot_id, len, None, false, false)
    }
    /// Ensure `slot` owns enough pages for `target_seq_len`, evicting radix leaves if needed.
    pub fn ensure_blocks(&mut self, slot_id: usize, target_seq_len: usize) -> Result<bool> {
        let need = target_seq_len.div_ceil(BLOCK_SIZE);
        if need > self.max_blocks_per_seq {
            return Ok(false);
        }
        let have = self.slots[slot_id].blocks.len();
        if have >= need {
            return Ok(true);
        }
        let need_new = need - have;
        if self.free_blocks.len() < need_new {
            self.radix.evict_into(need_new - self.free_blocks.len(), &mut self.free_blocks);
        }
        if self.free_blocks.len() < need_new {
            return Ok(false);
        }
        let s = &mut self.slots[slot_id];
        s.blocks.extend(self.free_blocks.drain(self.free_blocks.len() - need_new..).rev());
        self.backend.set_block_table(slot_id, have, &s.blocks[have..])?;
        Ok(true)
    }

    pub fn release_slot(&mut self, slot_id: usize, keep_warm: bool) -> Result<()> {
        {
            let s = &self.slots[slot_id];
            if keep_warm && !s.is_multimodal && s.seq_len >= BLOCK_SIZE && s.seq_len.is_multiple_of(BLOCK_SIZE) {
                self.checkpoint_slot_rolling(slot_id)?;
            }
        }
        let s = &mut self.slots[slot_id];
        if s.blocks.len() > s.radix_shared_blocks {
            self.free_blocks.extend_from_slice(&s.blocks[s.radix_shared_blocks..]);
        }
        let node = s.radix_node.take();
        s.decode_ckpt_node = None;
        s.radix_shared_blocks = 0;
        s.last_ckpt_tokens = 0;
        s.blocks.clear();
        s.tokens.clear();
        s.radix_overrides.clear();
        s.seq_len = 0;
        s.active = false;
        if node.is_some() {
            self.radix.dec_lock(node);
        }
        self.backend.zero_recurrent(slot_id)
    }

    pub fn clear_radix_cache(&mut self) -> usize {
        self.radix.evict_into(self.radix.total_cached_blocks + 1, &mut self.free_blocks)
    }

    pub fn has_aux_slot(&self) -> bool {
        self.aux_slot.is_some()
    }

    /// Acquire the dedicated uncacheable auxiliary slot for a 5-in-1 stateless call (`target_seq_len`
    /// tokens). Uses reserved blocks `[block_base .. block_base + num_blocks)` first and borrows
    /// only already-free chat blocks for any overflow—NEVER evicting warm chat Radix KV pages.
    /// Returns `Ok(None)` if no aux slot is configured or it is currently busy.
    pub fn acquire_aux_slot(&mut self, target_seq_len: usize) -> Result<Option<usize>> {
        let Some(aux) = self.aux_slot.as_mut() else { return Ok(None) };
        if aux.active {
            return Ok(None);
        }
        let need = target_seq_len.max(1).div_ceil(BLOCK_SIZE);
        if need > self.max_blocks_per_seq {
            anyhow::bail!(
                "aux call length {target_seq_len} ({need} blocks) exceeds max_seq_len {}",
                self.max_seq_len
            );
        }
        let dedicated = need.min(aux.num_blocks);
        let extra = need - dedicated;
        if extra > self.free_blocks.len() {
            anyhow::bail!(
                "aux call length {target_seq_len} needs {extra} overflow blocks beyond dedicated aux pool ({} free); refusing to evict chat Radix KV",
                self.free_blocks.len()
            );
        }
        let slot_id = aux.slot_id;
        let base = aux.block_base;
        let mut blocks = Vec::with_capacity(need);
        for i in 0..dedicated {
            blocks.push(base + i as u32);
        }
        aux.borrowed_blocks.clear();
        if extra > 0 {
            let start = self.free_blocks.len() - extra;
            for b in self.free_blocks.drain(start..).rev() {
                aux.borrowed_blocks.push(b);
                blocks.push(b);
            }
        }
        if self.free_blocks.len() < dedicated && self.radix.total_cached_blocks > 0 {
            aux.evictions_prevented += (dedicated - self.free_blocks.len()) as u64;
        }
        if let Err(e) = self.backend.set_block_table(slot_id, 0, &blocks).and_then(|()| self.backend.zero_recurrent(slot_id)) {
            self.free_blocks.extend(aux.borrowed_blocks.drain(..));
            return Err(e);
        }
        aux.active = true;
        aux.calls += 1;
        aux.blocks_reused += dedicated as u64;
        Ok(Some(slot_id))
    }

    /// Release the dedicated uncacheable auxiliary slot, returning any borrowed chat blocks and
    /// zeroing its recurrent state without inserting anything into the Radix tree.
    pub fn release_aux_slot(&mut self) -> Result<()> {
        let Some(aux) = self.aux_slot.as_mut() else { return Ok(()) };
        if !aux.active {
            return Ok(());
        }
        let slot_id = aux.slot_id;
        self.free_blocks.extend(aux.borrowed_blocks.drain(..));
        aux.active = false;
        self.backend.zero_recurrent(slot_id)
    }

    pub fn stats(&self) -> Value {
        let active = self.slots.iter().filter(|s| s.active).count();
        json!({
            "max_seqs": self.max_seqs,
            "dn_dtype": self.dn_dtype,
            "active_slots": active,
            "free_slots": self.max_seqs - active,
            "free_blocks": self.free_blocks.len(),
            "total_blocks": self.num_blocks,
            "pool_tokens": self.pool_tokens,
            "used_tokens": (self.num_blocks - self.free_blocks.len()) * BLOCK_SIZE,
            "aux_slot": self.aux_slot.as_ref().map(|a| json!({
                "slot_id": a.slot_id,
                "block_base": a.block_base,
                "num_blocks": a.num_blocks,
                "tokens": a.num_blocks * BLOCK_SIZE,
                "active": a.active,
                "calls": a.calls,
                "blocks_reused": a.blocks_reused,
                "evictions_prevented": a.evictions_prevented,
            })),
            "radix": self.radix.stats(),
        })
    }
}
