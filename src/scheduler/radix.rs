//!
//! The data movement of checkpoints is delegated to a [`CkptBackend`] (GPU copies in the daemon,
//! an in-memory model in the CPU test-suite); all tree / LRU / pinning logic lives here.

use anyhow::Result;
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, VecDeque};

pub const BLOCK_SIZE: usize = crate::cuda::ffi::ZF_KV_BLOCK;
pub type Page = [u32; BLOCK_SIZE];
pub type NodeId = usize;

/// Checkpoint data movement. `gpu_slot`/`cpu_slot` index fixed-capacity arenas; `seq_slot` is an
/// active sequence slot of the paged pool (all GDN recurrent and convolution states, plus PLE convolution history).
/// Source of recurrent state when inserting a prefix checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CkptSource {
    Live,
    Prefix(usize),
}

pub trait CkptBackend {
    fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()>;
    /// Save the exact speculative verification prefix `prefix_idx` of `seq_slot` without disturbing live state.
    fn save_prefix_to_gpu(&mut self, _gpu_slot: usize, _seq_slot: usize, _prefix_idx: usize) -> Result<()> {
        anyhow::bail!("save_prefix_to_gpu not supported by this backend")
    }
    /// Save `seq_slot`'s live recurrent state directly to a CPU pinned checkpoint slot (used when `max_gpu == 0`).
    fn save_to_cpu(&mut self, _cpu_slot: usize, _seq_slot: usize) -> Result<()> {
        anyhow::bail!("save_to_cpu not supported by this backend")
    }
    /// Save the exact speculative verification prefix `prefix_idx` of `seq_slot` directly to a CPU slot.
    fn save_prefix_to_cpu(&mut self, _cpu_slot: usize, _seq_slot: usize, _prefix_idx: usize) -> Result<()> {
        anyhow::bail!("save_prefix_to_cpu not supported by this backend")
    }
    fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> Result<()>;
    fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()>;
    fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()>;
    /// After a CPU-tier hit: snapshot the (now restored) sequence slot into a GPU arena slot.
    fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> Result<()>;
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tier {
    Gpu,
    Cpu,
}

#[derive(Debug, Clone)]
struct Ckpt {
    id: u64,
    node: NodeId,
    tier: Tier,
    slot: usize,
}

/// Two-tier LRU checkpoint store (`RecurrentCheckpointStore`).
pub struct RecurrentCheckpointStore {
    pub max_gpu: usize,
    pub max_cpu: usize,
    next_id: u64,
    // LRU order: index 0 = oldest.
    gpu: VecDeque<Ckpt>,
    cpu: VecDeque<Ckpt>,
    free_gpu: Vec<usize>,
    free_cpu: Vec<usize>,
    pub gpu_hits: u64,
    pub cpu_hits: u64,
    pub stores: u64,
}

impl RecurrentCheckpointStore {
    pub fn new(max_gpu: usize, max_cpu: usize) -> Self {
        Self {
            max_gpu,
            max_cpu,
            next_id: 1,
            gpu: VecDeque::with_capacity(max_gpu),
            cpu: VecDeque::with_capacity(max_cpu),
            free_gpu: (0..max_gpu).rev().collect(),
            free_cpu: (0..max_cpu).rev().collect(),
            gpu_hits: 0,
            cpu_hits: 0,
            stores: 0,
        }
    }

    pub fn has(&self, id: Option<u64>) -> bool {
        id.is_some_and(|id| self.gpu.iter().any(|c| c.id == id) || self.cpu.iter().any(|c| c.id == id))
    }

    pub fn gpu_len(&self) -> usize {
        self.gpu.len()
    }
    pub fn cpu_len(&self) -> usize {
        self.cpu.len()
    }

    /// Select the oldest non-anchor, non-branch checkpoint in `queue`, falling back to index 0 (oldest LRU).
    fn pick_victim(queue: &VecDeque<Ckpt>, nodes: &[RadixNode]) -> usize {
        queue
            .iter()
            .position(|c| {
                let n = &nodes[c.node];
                !n.is_anchor && n.children.len() <= 1
            })
            .unwrap_or(0)
    }

    /// Make room in the CPU tier by dropping the oldest non-protected CPU checkpoint.
    fn make_cpu_room(&mut self, nodes: &mut [RadixNode]) {
        while self.cpu.len() >= self.max_cpu {
            let ci = Self::pick_victim(&self.cpu, nodes);
            let drop = self.cpu.remove(ci).expect("cpu tier full");
            if nodes[drop.node].ckpt_id == Some(drop.id) {
                nodes[drop.node].ckpt_id = None;
            }
            self.free_cpu.push(drop.slot);
        }
    }

    /// Make room in the hot tier by demoting the oldest non-protected GPU checkpoint (or dropping it).
    fn make_gpu_room<B: CkptBackend>(&mut self, nodes: &mut [RadixNode], be: &mut B) -> Result<()> {
        while self.gpu.len() >= self.max_gpu {
            let gi = Self::pick_victim(&self.gpu, nodes);
            let old = self.gpu.remove(gi).expect("gpu tier full");
            if self.max_cpu > 0 {
                self.make_cpu_room(nodes);
                let cslot = self.free_cpu.pop().expect("cpu arena slot");
                be.demote_gpu_to_cpu(old.slot, cslot)?;
                self.free_gpu.push(old.slot);
                self.cpu.push_back(Ckpt { tier: Tier::Cpu, slot: cslot, ..old });
            } else {
                if nodes[old.node].ckpt_id == Some(old.id) {
                    nodes[old.node].ckpt_id = None;
                }
                self.free_gpu.push(old.slot);
            }
        }
        Ok(())
    }

    fn save<B: CkptBackend>(&mut self, nodes: &mut [RadixNode], node: NodeId, seq_slot: usize, src: CkptSource, be: &mut B) -> Result<u64> {
        if let Some(old) = nodes[node].ckpt_id {
            self.delete(nodes, Some(old));
        }
        if self.max_gpu == 0 {
            if self.max_cpu == 0 {
                return Ok(0);
            }
            self.make_cpu_room(nodes);
            let cid = self.next_id;
            self.next_id += 1;
            let cslot = self.free_cpu.pop().expect("cpu arena slot");
            let save_res = match src {
                CkptSource::Live => be.save_to_cpu(cslot, seq_slot),
                CkptSource::Prefix(idx) => be.save_prefix_to_cpu(cslot, seq_slot, idx),
            };
            if let Err(e) = save_res {
                self.free_cpu.push(cslot);
                return Err(e);
            }
            self.cpu.push_back(Ckpt { id: cid, node, tier: Tier::Cpu, slot: cslot });
            nodes[node].ckpt_id = Some(cid);
            self.stores += 1;
            return Ok(cid);
        }
        self.make_gpu_room(nodes, be)?;
        let cid = self.next_id;
        self.next_id += 1;
        let gslot = self.free_gpu.pop().expect("gpu arena slot");
        let save_res = match src {
            CkptSource::Live => be.save_to_gpu(gslot, seq_slot),
            CkptSource::Prefix(idx) => be.save_prefix_to_gpu(gslot, seq_slot, idx),
        };
        if let Err(e) = save_res {
            self.free_gpu.push(gslot);
            return Err(e);
        }
        self.gpu.push_back(Ckpt { id: cid, node, tier: Tier::Gpu, slot: gslot });
        nodes[node].ckpt_id = Some(cid);
        self.stores += 1;
        Ok(cid)
    }
    fn restore_into<B: CkptBackend>(&mut self, nodes: &mut [RadixNode], id: u64, seq_slot: usize, be: &mut B) -> Result<bool> {
        if let Some(pos) = self.gpu.iter().position(|c| c.id == id) {
            let ck = self.gpu.remove(pos).expect("GPU checkpoint position");
            be.restore_from_gpu(ck.slot, seq_slot)?;
            self.gpu.push_back(ck);
            self.gpu_hits += 1;
            return Ok(true);
        }
        if let Some(pos) = self.cpu.iter().position(|c| c.id == id) {
            let ck = self.cpu.remove(pos).expect("CPU checkpoint position");
            be.restore_from_cpu(ck.slot, seq_slot)?;
            if self.max_gpu > 0 {
                self.free_cpu.push(ck.slot);
                self.make_gpu_room(nodes, be)?;
                let gslot = self.free_gpu.pop().expect("gpu arena slot");
                be.promote_from_seq(seq_slot, gslot)?;
                debug_assert_eq!(ck.tier, Tier::Cpu);
                self.gpu.push_back(Ckpt { tier: Tier::Gpu, slot: gslot, ..ck });
            } else {
                // Keep directly in CPU tier (MRU position) when VRAM GPU checkpoints are disabled (`gpu_ckpts=0`).
                self.cpu.push_back(ck);
            }
            self.cpu_hits += 1;
            return Ok(true);
        }
        Ok(false)
    }

    fn delete(&mut self, nodes: &mut [RadixNode], id: Option<u64>) {
        let Some(id) = id else { return };
        let ck = if let Some(p) = self.gpu.iter().position(|c| c.id == id) {
            let c = self.gpu.remove(p).expect("GPU checkpoint position");
            self.free_gpu.push(c.slot);
            Some(c)
        } else if let Some(p) = self.cpu.iter().position(|c| c.id == id) {
            let c = self.cpu.remove(p).expect("CPU checkpoint position");
            self.free_cpu.push(c.slot);
            Some(c)
        } else {
            None
        };
        if let Some(c) = ck
            && nodes[c.node].ckpt_id == Some(id)
        {
            nodes[c.node].ckpt_id = None;
        }
    }

    pub fn stats(&self) -> Value {
        json!({
            "gpu_ckpts": self.gpu.len(),
            "cpu_ckpts": self.cpu.len(),
            "max_gpu_ckpts": self.max_gpu,
            "max_cpu_ckpts": self.max_cpu,
            "gpu_hits": self.gpu_hits,
            "cpu_hits": self.cpu_hits,
            "stores": self.stores,
        })
    }
}

#[derive(Debug, Clone)]
pub struct RadixNode {
    pub uid: u64,
    pub cache_key: u64,
    pub key: Vec<u32>,
    pub blocks: Vec<u32>,
    pub parent: Option<NodeId>,
    pub children: HashMap<Page, NodeId>,
    pub depth: usize,
    pub lock_ref: i64,
    pub last_access: u64,
    pub ckpt_id: Option<u64>,
    pub is_anchor: bool,
    alive: bool,
}

#[inline]
fn page(tokens: &[u32]) -> Page {
    let mut p = [0u32; BLOCK_SIZE];
    p.copy_from_slice(&tokens[..BLOCK_SIZE]);
    p
}

/// Outcome of [`HybridRadixCache::match_prefix`]: the pinned node, its shared blocks, matched tokens.
#[derive(Debug, Clone)]
pub struct PrefixMatch {
    pub node: NodeId,
    pub blocks: Vec<u32>,
    pub matched_tokens: usize,
}

/// Brief 12 #3 — `CatchUp` (`OpenReview #15833`) configuration for hybrid GDN + QSA prefix recovery.
/// When QSA KV pages match past the deepest live GDN recurrent checkpoint, replays ONLY a short
/// tail (`replay_fraction in [0.10, 0.50]`) through pre-first-QSA GDN layers (`0..first_qsa_layer`),
/// reusing all matched QSA KV blocks and deeper GDN checkpoint states.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatchUpConfig {
    pub enabled: bool,
    /// Fraction of the checkpoint gap `[ckpt_tokens .. kv_tokens)` to replay through pre-QSA GDN layers (`0.10..=0.50`).
    pub replay_fraction: f32,
    /// Minimum gap in tokens before CatchUp activates (default `BLOCK_SIZE = 16`).
    pub min_gap_tokens: usize,
}

impl Default for CatchUpConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            replay_fraction: 0.25,
            min_gap_tokens: BLOCK_SIZE,
        }
    }
}

/// Outcome of [`HybridRadixCache::match_prefix_catchup`]: reuses all matched QSA KV blocks up to
/// `kv_tokens`, restores `ckpt_node` if present, and replays only `[replay_start .. kv_tokens)`
/// through pre-first-QSA GDN layers (`0..first_qsa_layer`).
#[derive(Debug, Clone)]
pub struct CatchUpPlan {
    pub ckpt_node: Option<NodeId>,
    pub ckpt_tokens: usize,
    pub kv_node: NodeId,
    pub kv_tokens: usize,
    pub kv_blocks: Vec<u32>,
    pub replay_start: usize,
    pub replay_len: usize,
}

impl CatchUpPlan {
    /// Gap between deepest live GDN checkpoint and deepest matched QSA KV page.
    pub fn gap_tokens(&self) -> usize {
        self.kv_tokens.saturating_sub(self.ckpt_tokens)
    }

    /// Fraction of full-model prefill layer-token work performed by CatchUp on the gap:
    /// `(replay_len * first_qsa_layer) / (gap_tokens * total_layers)`.
    pub fn gap_compute_ratio(&self, total_layers: usize, first_qsa_layer: usize) -> f64 {
        let gap = self.gap_tokens();
        if gap == 0 || total_layers == 0 {
            return 0.0;
        }
        (self.replay_len as f64 * first_qsa_layer as f64) / (gap as f64 * total_layers as f64)
    }
}

pub struct HybridRadixCache {
    nodes: Vec<RadixNode>,
    free_nodes: Vec<NodeId>,
    next_uid: u64,
    clock: u64,
    roots: HashMap<u64, NodeId>,
    eviction_heap: BinaryHeap<Reverse<(u8, u8, u64, u64, NodeId)>>,
    eviction_stack: Vec<NodeId>,
    pub ckpts: RecurrentCheckpointStore,
    pub total_cached_blocks: usize,
    pub total_matches: u64,
    pub total_matched_tokens: u64,
    pub total_prompt_tokens: u64,
    pub total_evicted_blocks: u64,
}

impl HybridRadixCache {
    pub fn new(max_gpu_ckpts: usize, max_cpu_ckpts: usize) -> Self {
        Self {
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            next_uid: 1,
            clock: 0,
            roots: HashMap::new(),
            eviction_heap: BinaryHeap::new(),
            eviction_stack: Vec::new(),
            ckpts: RecurrentCheckpointStore::new(max_gpu_ckpts, max_cpu_ckpts),
            total_cached_blocks: 0,
            total_matches: 0,
            total_matched_tokens: 0,
            total_prompt_tokens: 0,
            total_evicted_blocks: 0,
        }
    }

    #[inline]
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    pub fn node(&self, id: NodeId) -> &RadixNode {
        &self.nodes[id]
    }

    fn alloc_node(&mut self, n: RadixNode) -> NodeId {
        if let Some(id) = self.free_nodes.pop() {
            self.nodes[id] = n;
            id
        } else {
            self.nodes.push(n);
            self.nodes.len() - 1
        }
    }

    fn get_root(&mut self, cache_key: u64) -> NodeId {
        if let Some(&r) = self.roots.get(&cache_key) {
            return r;
        }
        let now = self.tick();
        let r = self.alloc_node(RadixNode {
            uid: 0,
            cache_key,
            key: Vec::new(),
            blocks: Vec::new(),
            parent: None,
            children: HashMap::new(),
            depth: 0,
            lock_ref: 1,
            last_access: now,
            ckpt_id: None,
            is_anchor: false,
            alive: true,
        });
        self.roots.insert(cache_key, r);
        r
    }

    fn new_node(&mut self, cache_key: u64, key: Vec<u32>, blocks: Vec<u32>, parent: NodeId, now: u64) -> NodeId {
        let uid = self.next_uid;
        self.next_uid += 1;
        let depth = self.nodes[parent].depth + key.len();
        self.alloc_node(RadixNode {
            uid,
            cache_key,
            key,
            blocks,
            parent: Some(parent),
            children: HashMap::new(),
            depth,
            lock_ref: 0,
            last_access: now,
            ckpt_id: None,
            is_anchor: false,
            alive: true,
        })
    }

    /// Split `node` after `split_pages` pages; returns the new prefix node.
    fn split_node(&mut self, node: NodeId, split_pages: usize, now: u64) -> NodeId {
        let split_toks = split_pages * BLOCK_SIZE;
        let parent = self.nodes[node].parent.expect("split of root");
        let n = &mut self.nodes[node];
        let suffix_key = n.key.split_off(split_toks);
        let suffix_blocks = n.blocks.split_off(split_pages);
        let prefix_key = std::mem::replace(&mut n.key, suffix_key);
        let prefix_blocks = std::mem::replace(&mut n.blocks, suffix_blocks);
        let (cache_key, lock_ref, last_access) = (n.cache_key, n.lock_ref, n.last_access);
        let _ = now;
        let first_prefix = page(&prefix_key);
        let first_suffix = page(&n.key);
        let mid = self.new_node(cache_key, prefix_key, prefix_blocks, parent, last_access);
        self.nodes[mid].lock_ref = lock_ref;
        self.nodes[mid].last_access = last_access;
        {
            self.nodes[node].parent = Some(mid);
        }
        self.nodes[mid].children.insert(first_suffix, node);
        self.nodes[parent].children.insert(first_prefix, mid);
        mid
    }

    /// Pin `node` and every ancestor below the root.
    pub fn inc_lock(&mut self, node: Option<NodeId>) {
        let now = self.tick();
        let mut cur = node;
        while let Some(c) = cur {
            let Some(p) = self.nodes[c].parent else { break };
            self.nodes[c].lock_ref += 1;
            self.nodes[c].last_access = now;
            cur = Some(p);
        }
    }

    pub fn dec_lock(&mut self, node: Option<NodeId>) {
        let now = self.tick();
        let mut cur = node;
        while let Some(c) = cur {
            let Some(p) = self.nodes[c].parent else { break };
            self.nodes[c].lock_ref = (self.nodes[c].lock_ref - 1).max(0);
            self.nodes[c].last_access = now;
            cur = Some(p);
        }
    }

    /// Physical block ids from the root down to `node`.
    pub fn collect_blocks(&self, node: Option<NodeId>) -> Vec<u32> {
        let mut blocks = Vec::new();
        self.collect_blocks_into(node, &mut blocks);
        blocks
    }

    fn collect_blocks_into(&self, node: Option<NodeId>, blocks: &mut Vec<u32>) {
        let mut end = node.map_or(0, |n| self.nodes[n].depth / BLOCK_SIZE);
        blocks.resize(end, 0);
        let mut cur = node;
        while let Some(c) = cur {
            let n = &self.nodes[c];
            let start = end - n.blocks.len();
            blocks[start..end].copy_from_slice(&n.blocks);
            end = start;
            cur = n.parent;
        }
    }

    /// Deepest checkpointed node matching `prompt` (always leaving >= 1 token uncached);
    /// the returned node is pinned (`inc_lock`).
    pub fn match_prefix(&mut self, prompt: &[u32], cache_key: u64) -> Option<PrefixMatch> {
        let mut blocks = Vec::new();
        let (node, matched_tokens) = self.match_prefix_into(prompt, cache_key, &mut blocks)?;
        Some(PrefixMatch { node, blocks, matched_tokens })
    }

    /// `CatchUp` hybrid prefix match (`OpenReview #15833`): walks the Radix tree tracking BOTH the
    /// deepest node with a live GDN checkpoint (`best_ckpt`) AND the deepest node matching QSA KV
    /// pages (`deepest_kv`, even if its GDN checkpoint was evicted or never saved under tight
    /// `gpu_ckpts=0` laptop budgets). Pins `kv_node` (`inc_lock`) and returns a [`CatchUpPlan`]
    /// specifying the short GDN-only replay tail `[replay_start .. kv_tokens)`.
    pub fn match_prefix_catchup(&mut self, prompt: &[u32], cache_key: u64, cfg: &CatchUpConfig) -> Option<CatchUpPlan> {
        let l = prompt.len();
        self.total_prompt_tokens += l as u64;
        let max_pages = l.saturating_sub(1) / BLOCK_SIZE;
        if max_pages == 0 {
            return None;
        }
        let root = self.get_root(cache_key);
        let now = self.tick();
        let mut cur = root;
        let mut page_idx = 0;
        let mut best_ckpt: Option<NodeId> = None;
        let mut deepest_kv: Option<NodeId> = None;
        while page_idx < max_pages {
            let off = page_idx * BLOCK_SIZE;
            let first: &Page = prompt[off..off + BLOCK_SIZE].try_into().expect("full page");
            let Some(&child) = self.nodes[cur].children.get(first) else { break };
            self.nodes[child].last_access = now;
            let child_pages = self.nodes[child].blocks.len();
            let limit = child_pages.min(max_pages - page_idx);
            let mut m = 1;
            while m < limit {
                let p_off = (page_idx + m) * BLOCK_SIZE;
                let e_off = m * BLOCK_SIZE;
                if prompt[p_off..p_off + BLOCK_SIZE] != self.nodes[child].key[e_off..e_off + BLOCK_SIZE] {
                    break;
                }
                m += 1;
            }
            page_idx += m;
            if m == child_pages {
                cur = child;
                deepest_kv = Some(cur);
                if self.nodes[cur].ckpt_id.is_some() && self.ckpts.has(self.nodes[cur].ckpt_id) {
                    best_ckpt = Some(cur);
                }
            } else {
                break;
            }
        }

        let kv_node = deepest_kv?;
        let kv_tokens = self.nodes[kv_node].depth;
        let ckpt_tokens = best_ckpt.map_or(0, |n| self.nodes[n].depth);
        let gap = kv_tokens.saturating_sub(ckpt_tokens);

        // If CatchUp is disabled or gap < min_gap_tokens, fall back to exact checkpoint match.
        if !cfg.enabled || gap < cfg.min_gap_tokens.max(1) {
            let exact = best_ckpt?;
            self.inc_lock(Some(exact));
            let kv_blocks = self.collect_blocks(Some(exact));
            let matched = self.nodes[exact].depth;
            self.total_matches += 1;
            self.total_matched_tokens += matched as u64;
            return Some(CatchUpPlan {
                ckpt_node: Some(exact),
                ckpt_tokens: matched,
                kv_node: exact,
                kv_tokens: matched,
                kv_blocks,
                replay_start: matched,
                replay_len: 0,
            });
        }

        // CatchUp active: pin `kv_node` (which also protects ancestor `best_ckpt`), reuse all QSA KV
        // blocks up to `kv_tokens`, and replay only the last `10%..=50%` of the gap through GDN layers `0..first_qsa`.
        self.inc_lock(Some(kv_node));
        let kv_blocks = self.collect_blocks(Some(kv_node));
        let frac = f64::from(cfg.replay_fraction.clamp(0.10, 0.50));
        let replay_len = ((gap as f64) * frac).ceil().clamp(1.0, gap as f64) as usize;
        let replay_start = kv_tokens - replay_len;
        self.total_matches += 1;
        self.total_matched_tokens += kv_tokens as u64;
        Some(CatchUpPlan {
            ckpt_node: best_ckpt,
            ckpt_tokens,
            kv_node,
            kv_tokens,
            kv_blocks,
            replay_start,
            replay_len,
        })
    }

    pub(super) fn match_prefix_into(&mut self, prompt: &[u32], cache_key: u64, blocks: &mut Vec<u32>) -> Option<(NodeId, usize)> {
        let l = prompt.len();
        self.total_prompt_tokens += l as u64;
        let max_pages = l.saturating_sub(1) / BLOCK_SIZE;
        if max_pages == 0 {
            return None;
        }
        let root = self.get_root(cache_key);
        let now = self.tick();
        let mut cur = root;
        let mut page_idx = 0;
        let mut best: Option<NodeId> = None;
        while page_idx < max_pages {
            let off = page_idx * BLOCK_SIZE;
            let first: &Page = prompt[off..off + BLOCK_SIZE].try_into().expect("full page");
            let Some(&child) = self.nodes[cur].children.get(first) else { break };
            self.nodes[child].last_access = now;
            let child_pages = self.nodes[child].blocks.len();
            let limit = child_pages.min(max_pages - page_idx);
            let mut m = 1;
            while m < limit {
                let p_off = (page_idx + m) * BLOCK_SIZE;
                let e_off = m * BLOCK_SIZE;
                if prompt[p_off..p_off + BLOCK_SIZE] != self.nodes[child].key[e_off..e_off + BLOCK_SIZE] {
                    break;
                }
                m += 1;
            }
            page_idx += m;
            if m == child_pages {
                cur = child;
                if self.nodes[cur].ckpt_id.is_some() && self.ckpts.has(self.nodes[cur].ckpt_id) {
                    best = Some(cur);
                }
            } else {
                break;
            }
        }
        let best = best?;
        self.inc_lock(Some(best));
        self.collect_blocks_into(Some(best), blocks);
        let matched = self.nodes[best].depth;
        debug_assert_eq!(blocks.len() * BLOCK_SIZE, matched);
        self.total_matches += 1;
        self.total_matched_tokens += matched as u64;
        Some((best, matched))
    }

    /// Mark a radix node as a high-priority shared prefix anchor (e.g. system+tools boundary).
    pub fn mark_anchor(&mut self, node: NodeId) {
        if let Some(n) = self.nodes.get_mut(node)
            && n.alive
        {
            n.is_anchor = true;
        }
    }

    /// Drop an intermediate non-anchor linear node's recurrent checkpoint to avoid LRU thrashing during decode.
    pub fn drop_node_checkpoint(&mut self, node: NodeId) {
        let Some(n) = self.nodes.get(node) else { return };
        if !n.alive || n.is_anchor || n.children.len() > 1 || n.lock_ref > 1 {
            return;
        }
        let ckpt = n.ckpt_id;
        if ckpt.is_some() {
            self.ckpts.delete(&mut self.nodes, ckpt);
        }
    }

    /// Restore a matched node's checkpoint into `seq_slot`.
    pub fn restore_checkpoint<B: CkptBackend>(&mut self, node: NodeId, seq_slot: usize, be: &mut B) -> Result<bool> {
        let Some(id) = self.nodes[node].ckpt_id else { return Ok(false) };
        self.ckpts.restore_into(&mut self.nodes, id, seq_slot, be)
    }

    /// Insert all full pages of `tokens` and checkpoint `seq_slot`'s recurrent state at the leaf.
    /// Returns `(leaf, canonical_blocks, duplicate_private_blocks_to_free)`; the leaf is NOT locked.
    pub fn insert_prefix<B: CkptBackend>(
        &mut self,
        tokens: &[u32],
        blocks: &[u32],
        cache_key: u64,
        seq_slot: usize,
        already_shared_blocks: usize,
        be: &mut B,
    ) -> Result<(Option<NodeId>, Vec<u32>, Vec<u32>)> {
        let mut canonical = Vec::new();
        let mut dup = Vec::new();
        let node = self.insert_prefix_into(tokens, blocks, cache_key, seq_slot, already_shared_blocks, be, &mut canonical, &mut dup)?;
        Ok((node, canonical, dup))
    }

    pub(super) fn insert_prefix_into<B: CkptBackend>(
        &mut self,
        tokens: &[u32],
        blocks: &[u32],
        cache_key: u64,
        seq_slot: usize,
        already_shared_blocks: usize,
        be: &mut B,
        canonical: &mut Vec<u32>,
        dup: &mut Vec<u32>,
    ) -> Result<Option<NodeId>> {
        self.insert_prefix_with_source_into(tokens, blocks, cache_key, seq_slot, already_shared_blocks, CkptSource::Live, be, canonical, dup)
    }

    pub(super) fn insert_prefix_with_source_into<B: CkptBackend>(
        &mut self,
        tokens: &[u32],
        blocks: &[u32],
        cache_key: u64,
        seq_slot: usize,
        already_shared_blocks: usize,
        src: CkptSource,
        be: &mut B,
        canonical: &mut Vec<u32>,
        dup: &mut Vec<u32>,
    ) -> Result<Option<NodeId>> {
        canonical.clear();
        dup.clear();
        let n_pages = (tokens.len() / BLOCK_SIZE).min(blocks.len());
        if n_pages == 0 {
            return Ok(None);
        }
        let root = self.get_root(cache_key);
        let now = self.tick();
        let mut cur = root;
        let mut page_idx = 0;
        while page_idx < n_pages {
            let off = page_idx * BLOCK_SIZE;
            let first: &Page = tokens[off..off + BLOCK_SIZE].try_into().expect("full page");
            let Some(&child) = self.nodes[cur].children.get(first) else {
                let rem_toks = tokens[off..n_pages * BLOCK_SIZE].to_vec();
                let rem_blocks = blocks[page_idx..n_pages].to_vec();
                let nb = rem_blocks.len();
                let nn = self.new_node(cache_key, rem_toks, rem_blocks, cur, now);
                self.nodes[cur].children.insert(*first, nn);
                self.total_cached_blocks += nb;
                cur = nn;
                break;
            };
            self.nodes[child].last_access = now;
            let child_pages = self.nodes[child].blocks.len();
            let limit = child_pages.min(n_pages - page_idx);
            let mut m = 1;
            while m < limit {
                let p_off = (page_idx + m) * BLOCK_SIZE;
                let e_off = m * BLOCK_SIZE;
                if tokens[p_off..p_off + BLOCK_SIZE] != self.nodes[child].key[e_off..e_off + BLOCK_SIZE] {
                    break;
                }
                m += 1;
            }
            for k in 0..m {
                let abs_p = page_idx + k;
                if abs_p >= already_shared_blocks && blocks[abs_p] != self.nodes[child].blocks[k] {
                    dup.push(blocks[abs_p]);
                }
            }
            if m < child_pages {
                cur = self.split_node(child, m, now);
                page_idx += m;
            } else {
                cur = child;
                page_idx += child_pages;
            }
        }
        self.ckpts.save(&mut self.nodes, cur, seq_slot, src, be)?;
        self.collect_blocks_into(Some(cur), canonical);
        debug_assert_eq!(canonical.len(), n_pages);
        Ok(Some(cur))
    }

    /// HybridRadixTree V2 eviction: unlocked leaves whose checkpoint is already gone first,
    /// then live-checkpoint leaves, each class oldest-first.
    pub fn evict(&mut self, num_blocks_needed: usize) -> Vec<u32> {
        let mut freed = Vec::new();
        self.evict_into(num_blocks_needed, &mut freed);
        freed
    }

    pub(super) fn evict_into(&mut self, num_blocks_needed: usize, freed: &mut Vec<u32>) -> usize {
        if num_blocks_needed == 0 {
            return 0;
        }
        let mut heap = std::mem::take(&mut self.eviction_heap);
        let stack = &mut self.eviction_stack;
        for &r in self.roots.values() {
            stack.extend(self.nodes[r].children.values().copied());
        }
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            if !node.children.is_empty() {
                stack.extend(node.children.values().copied());
            } else if node.lock_ref == 0 {
                let live = u8::from(self.ckpts.has(node.ckpt_id));
                heap.push(Reverse((u8::from(node.is_anchor), live, node.last_access, node.uid, n)));
            }
        }
        let start = freed.len();
        while freed.len() - start < num_blocks_needed {
            let Some(Reverse((_, _, _, _, leaf))) = heap.pop() else { break };
            let ln = &self.nodes[leaf];
            if !ln.alive || ln.lock_ref > 0 || !ln.children.is_empty() || ln.parent.is_none() {
                continue;
            }
            let parent = ln.parent.unwrap();
            let first = page(&ln.key);
            if self.nodes[parent].children.get(&first) == Some(&leaf) {
                self.nodes[parent].children.remove(&first);
            }
            let ckpt = self.nodes[leaf].ckpt_id;
            if ckpt.is_some() {
                self.ckpts.delete(&mut self.nodes, ckpt);
            }
            let blocks = &mut self.nodes[leaf].blocks;
            self.total_cached_blocks -= blocks.len();
            self.total_evicted_blocks += blocks.len() as u64;
            freed.append(blocks);
            {
                let n = &mut self.nodes[leaf];
                n.parent = None;
                n.alive = false;
                n.children.clear();
                n.key.clear();
            }
            self.free_nodes.push(leaf);
            let p = &self.nodes[parent];
            if p.parent.is_some() && p.children.is_empty() && p.lock_ref == 0 {
                heap.push(Reverse((u8::from(p.is_anchor), self.live(parent), p.last_access, p.uid, parent)));
            }
        }
        heap.clear();
        self.eviction_heap = heap;
        freed.len() - start
    }

    fn live(&self, n: NodeId) -> u8 {
        u8::from(self.nodes[n].ckpt_id.is_some() && self.ckpts.has(self.nodes[n].ckpt_id))
    }
    /// Exact count of cached blocks belonging to unlocked subtrees that `evict_into` can reclaim.
    pub fn evictable_blocks(&self) -> usize {
        fn walk(nodes: &[RadixNode], n: NodeId) -> (bool, usize) {
            let node = &nodes[n];
            let mut all_unlocked = node.lock_ref == 0;
            let mut count = 0usize;
            for &child in node.children.values() {
                let (c_unlocked, c_blocks) = walk(nodes, child);
                all_unlocked &= c_unlocked;
                count += c_blocks;
            }
            if all_unlocked && node.parent.is_some() {
                count += node.blocks.len();
            }
            (all_unlocked, count)
        }
        let mut total = 0usize;
        for &r in self.roots.values() {
            for &child in self.nodes[r].children.values() {
                total += walk(&self.nodes, child).1;
            }
        }
        total
    }

    pub fn clear(&mut self) -> Vec<u32> {
        self.evict(self.total_cached_blocks + 1)
    }
    pub fn stats(&self) -> Value {
        let mut node_count = 0;
        let mut pinned = 0;
        for &r in self.roots.values() {
            let mut stack: Vec<NodeId> = self.nodes[r].children.values().copied().collect();
            while let Some(n) = stack.pop() {
                node_count += 1;
                if self.nodes[n].lock_ref > 0 {
                    pinned += self.nodes[n].blocks.len();
                }
                stack.extend(self.nodes[n].children.values().copied());
            }
        }
        let hit_rate = if self.total_prompt_tokens > 0 { self.total_matched_tokens as f64 / self.total_prompt_tokens as f64 } else { 0.0 };
        json!({
            "nodes": node_count,
            "cached_blocks": self.total_cached_blocks,
            "cached_tokens": self.total_cached_blocks * BLOCK_SIZE,
            "pinned_blocks": pinned,
            "evicted_blocks": self.total_evicted_blocks,
            "prefix_matches": self.total_matches,
            "prefix_hit_rate": (hit_rate * 10000.0).round() / 10000.0,
            "checkpoints": self.ckpts.stats(),
        })
    }
}
