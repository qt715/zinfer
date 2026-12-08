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
pub trait CkptBackend {
    fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()>;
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
        let max_gpu = max_gpu.max(1);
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

    /// Make room in the hot tier by demoting the oldest GPU checkpoint (or dropping it).
    fn make_gpu_room<B: CkptBackend>(&mut self, nodes: &mut [RadixNode], be: &mut B) -> Result<()> {
        while self.gpu.len() >= self.max_gpu {
            let old = self.gpu.pop_front().expect("gpu tier full");
            if self.max_cpu > 0 {
                while self.cpu.len() >= self.max_cpu {
                    let drop = self.cpu.pop_front().expect("cpu tier full");
                    if nodes[drop.node].ckpt_id == Some(drop.id) {
                        nodes[drop.node].ckpt_id = None;
                    }
                    self.free_cpu.push(drop.slot);
                }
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

    fn save<B: CkptBackend>(&mut self, nodes: &mut [RadixNode], node: NodeId, seq_slot: usize, be: &mut B) -> Result<u64> {
        if let Some(old) = nodes[node].ckpt_id {
            self.delete(nodes, Some(old));
        }
        self.make_gpu_room(nodes, be)?;
        let cid = self.next_id;
        self.next_id += 1;
        let gslot = self.free_gpu.pop().expect("gpu arena slot");
        be.save_to_gpu(gslot, seq_slot)?;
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
            self.free_cpu.push(ck.slot);
            self.make_gpu_room(nodes, be)?;
            let gslot = self.free_gpu.pop().expect("gpu arena slot");
            be.promote_from_seq(seq_slot, gslot)?;
            debug_assert_eq!(ck.tier, Tier::Cpu);
            self.gpu.push_back(Ckpt { tier: Tier::Gpu, slot: gslot, ..ck });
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
    pub num_loops: usize,
    pub key: Vec<u32>,
    pub blocks: Vec<u32>,
    pub parent: Option<NodeId>,
    pub children: HashMap<Page, NodeId>,
    pub depth: usize,
    pub lock_ref: i64,
    pub last_access: u64,
    pub ckpt_id: Option<u64>,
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

pub struct HybridRadixCache {
    nodes: Vec<RadixNode>,
    free_nodes: Vec<NodeId>,
    next_uid: u64,
    clock: u64,
    roots: HashMap<usize, NodeId>,
    eviction_heap: BinaryHeap<Reverse<(u8, u64, u64, NodeId)>>,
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

    fn get_root(&mut self, num_loops: usize) -> NodeId {
        if let Some(&r) = self.roots.get(&num_loops) {
            return r;
        }
        let now = self.tick();
        let r = self.alloc_node(RadixNode {
            uid: 0,
            num_loops,
            key: Vec::new(),
            blocks: Vec::new(),
            parent: None,
            children: HashMap::new(),
            depth: 0,
            lock_ref: 1,
            last_access: now,
            ckpt_id: None,
            alive: true,
        });
        self.roots.insert(num_loops, r);
        r
    }

    fn new_node(&mut self, num_loops: usize, key: Vec<u32>, blocks: Vec<u32>, parent: NodeId, now: u64) -> NodeId {
        let uid = self.next_uid;
        self.next_uid += 1;
        let depth = self.nodes[parent].depth + key.len();
        self.alloc_node(RadixNode {
            uid,
            num_loops,
            key,
            blocks,
            parent: Some(parent),
            children: HashMap::new(),
            depth,
            lock_ref: 0,
            last_access: now,
            ckpt_id: None,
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
        let (num_loops, lock_ref, last_access) = (n.num_loops, n.lock_ref, n.last_access);
        let _ = now;
        let first_prefix = page(&prefix_key);
        let first_suffix = page(&n.key);
        let mid = self.new_node(num_loops, prefix_key, prefix_blocks, parent, last_access);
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
    pub fn match_prefix(&mut self, prompt: &[u32], num_loops: usize) -> Option<PrefixMatch> {
        let mut blocks = Vec::new();
        let (node, matched_tokens) = self.match_prefix_into(prompt, num_loops, &mut blocks)?;
        Some(PrefixMatch { node, blocks, matched_tokens })
    }

    pub(super) fn match_prefix_into(&mut self, prompt: &[u32], num_loops: usize, blocks: &mut Vec<u32>) -> Option<(NodeId, usize)> {
        let l = prompt.len();
        self.total_prompt_tokens += l as u64;
        let max_pages = l.saturating_sub(1) / BLOCK_SIZE;
        if max_pages == 0 {
            return None;
        }
        let root = self.get_root(num_loops);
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
        num_loops: usize,
        seq_slot: usize,
        already_shared_blocks: usize,
        be: &mut B,
    ) -> Result<(Option<NodeId>, Vec<u32>, Vec<u32>)> {
        let mut canonical = Vec::new();
        let mut dup = Vec::new();
        let node = self.insert_prefix_into(tokens, blocks, num_loops, seq_slot, already_shared_blocks, be, &mut canonical, &mut dup)?;
        Ok((node, canonical, dup))
    }

    pub(super) fn insert_prefix_into<B: CkptBackend>(
        &mut self,
        tokens: &[u32],
        blocks: &[u32],
        num_loops: usize,
        seq_slot: usize,
        already_shared_blocks: usize,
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
        let root = self.get_root(num_loops);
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
                let nn = self.new_node(num_loops, rem_toks, rem_blocks, cur, now);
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
        self.ckpts.save(&mut self.nodes, cur, seq_slot, be)?;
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
                heap.push(Reverse((live, node.last_access, node.uid, n)));
            }
        }
        let start = freed.len();
        while freed.len() - start < num_blocks_needed {
            let Some(Reverse((_, _, _, leaf))) = heap.pop() else { break };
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
                heap.push(Reverse((self.live(parent), p.last_access, p.uid, parent)));
            }
        }
        heap.clear();
        self.eviction_heap = heap;
        freed.len() - start
    }

    fn live(&self, n: NodeId) -> u8 {
        u8::from(self.nodes[n].ckpt_id.is_some() && self.ckpts.has(self.nodes[n].ckpt_id))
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
