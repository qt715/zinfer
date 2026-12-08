use super::radix::{BLOCK_SIZE, CkptBackend, HybridRadixCache, NodeId};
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
    pub num_loops: usize,
    pub blocks: Vec<u32>,
    pub seq_len: usize,
    pub is_multimodal: bool,
    pub radix_node: Option<NodeId>,
    pub radix_shared_blocks: usize,
    pub last_ckpt_tokens: usize,
}

pub struct PagedSwarmPool<B: PoolBackend> {
    pub max_seqs: usize,
    pub max_seq_len: usize,
    pub max_blocks_per_seq: usize,
    pub num_blocks: usize,
    pub pool_tokens: usize,
    pub free_blocks: Vec<u32>,
    pub slots: Vec<SlotMeta>,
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
            slots: (0..max_seqs).map(|i| SlotMeta { slot_id: i, num_loops: 3, ..Default::default() }).collect(),
            radix: HybridRadixCache::new(max_gpu_ckpts, max_cpu_ckpts),
            backend,
            dn_dtype: "float32",
            canonical_scratch: Vec::new(),
            duplicate_scratch: Vec::new(),
        }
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

    /// Acquire a free slot, restoring the deepest checkpointed radix prefix when available.
    /// Returns `(slot_id, matched_tokens)`.
    pub fn acquire_slot(&mut self, prompt: &[u32], num_loops: usize, is_multimodal: bool) -> Result<Option<(usize, usize)>> {
        let Some(sid) = self.slots.iter().position(|s| !s.active) else { return Ok(None) };
        {
            let s = &mut self.slots[sid];
            s.active = true;
            s.num_loops = num_loops;
            s.is_multimodal = is_multimodal;
            s.radix_node = None;
            s.radix_shared_blocks = 0;
            s.last_ckpt_tokens = 0;
            s.blocks.clear();
            s.tokens.clear();
            s.seq_len = 0;
        }
        if !is_multimodal
            && prompt.len() > BLOCK_SIZE
            && let Some((node, matched)) = self.radix.match_prefix_into(prompt, num_loops, &mut self.slots[sid].blocks)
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

    /// Insert every full page of `slot` into the radix tree and snapshot its recurrent state.
    pub fn checkpoint_slot(&mut self, slot_id: usize) -> Result<()> {
        let s = &self.slots[slot_id];
        if s.is_multimodal || s.seq_len < BLOCK_SIZE || !s.seq_len.is_multiple_of(BLOCK_SIZE) || s.seq_len <= s.last_ckpt_tokens {
            return Ok(());
        }
        let n_pages = s.seq_len / BLOCK_SIZE;
        if s.blocks.len() < n_pages || s.tokens.len() < s.seq_len {
            return Ok(());
        }
        let (num_loops, shared, old_node) = (s.num_loops, s.radix_shared_blocks, s.radix_node);
        let new_node = self.radix.insert_prefix_into(
            &s.tokens[..s.seq_len], &s.blocks[..n_pages], num_loops, slot_id, shared, &mut self.backend,
            &mut self.canonical_scratch, &mut self.duplicate_scratch,
        )?;
        self.free_blocks.extend_from_slice(&self.duplicate_scratch);
        if let Some(nn) = new_node {
            self.radix.inc_lock(Some(nn));
            if old_node.is_some() {
                self.radix.dec_lock(old_node);
            }
            let s = &mut self.slots[slot_id];
            s.radix_node = Some(nn);
            let canonical = &self.canonical_scratch;
            s.radix_shared_blocks = canonical.len();
            s.blocks[..canonical.len()].copy_from_slice(canonical);
            s.last_ckpt_tokens = s.seq_len;
            self.backend.set_block_table(slot_id, 0, canonical)?;
        }
        Ok(())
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
                self.checkpoint_slot(slot_id)?;
            }
        }
        let s = &mut self.slots[slot_id];
        if s.blocks.len() > s.radix_shared_blocks {
            self.free_blocks.extend_from_slice(&s.blocks[s.radix_shared_blocks..]);
        }
        let node = s.radix_node.take();
        s.radix_shared_blocks = 0;
        s.last_ckpt_tokens = 0;
        s.blocks.clear();
        s.tokens.clear();
        s.seq_len = 0;
        s.is_multimodal = false;
        s.active = false;
        if node.is_some() {
            self.radix.dec_lock(node);
        }
        self.backend.zero_recurrent(slot_id)
    }

    pub fn clear_radix_cache(&mut self) -> usize {
        self.radix.evict_into(self.radix.total_cached_blocks + 1, &mut self.free_blocks)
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
            "radix": self.radix.stats(),
        })
    }
}
