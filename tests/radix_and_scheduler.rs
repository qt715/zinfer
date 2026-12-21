mod radix_pool {

    use anyhow::Result;
    use std::collections::{HashMap, HashSet};
    use zinfer::scheduler::pool::{PagedSwarmPool, PoolBackend};
    use zinfer::scheduler::radix::{BLOCK_SIZE, CkptBackend, HybridRadixCache};

    /// Recurrent state of each sequence slot is modelled as one fingerprint value.
    #[derive(Default)]
    struct Mock {
        seq: HashMap<usize, u64>,
        gpu: HashMap<usize, u64>,
        cpu: HashMap<usize, u64>,
        block_tables: HashMap<(usize, usize), u32>,
        log: Vec<&'static str>,
    }

    impl CkptBackend for Mock {
        fn save_to_gpu(&mut self, g: usize, s: usize) -> Result<()> {
            self.gpu.insert(g, *self.seq.get(&s).unwrap_or(&0));
            self.log.push("save");
            Ok(())
        }
        fn demote_gpu_to_cpu(&mut self, g: usize, c: usize) -> Result<()> {
            let v = self.gpu.remove(&g).unwrap();
            self.cpu.insert(c, v);
            self.log.push("demote");
            Ok(())
        }
        fn restore_from_gpu(&mut self, g: usize, s: usize) -> Result<()> {
            self.seq.insert(s, self.gpu[&g]);
            self.log.push("restore_gpu");
            Ok(())
        }
        fn restore_from_cpu(&mut self, c: usize, s: usize) -> Result<()> {
            self.seq.insert(s, self.cpu.remove(&c).unwrap());
            self.log.push("restore_cpu");
            Ok(())
        }
        fn promote_from_seq(&mut self, s: usize, g: usize) -> Result<()> {
            self.gpu.insert(g, self.seq[&s]);
            self.log.push("promote");
            Ok(())
        }
        fn save_to_cpu(&mut self, c: usize, s: usize) -> Result<()> {
            self.cpu.insert(c, *self.seq.get(&s).unwrap_or(&0));
            self.log.push("save_cpu");
            Ok(())
        }
    }

    impl PoolBackend for Mock {
        fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> {
            for (i, &b) in blocks.iter().enumerate() {
                self.block_tables.insert((slot, start + i), b);
            }
            Ok(())
        }
        fn zero_recurrent(&mut self, slot: usize) -> Result<()> {
            self.seq.insert(slot, 0);
            Ok(())
        }
    }

    fn toks(seed: u32, n: usize) -> Vec<u32> {
        (0..n as u32).map(|i| seed * 100_000 + i).collect()
    }

    #[test]
    fn prefix_sharing_and_checkpoint_restore() {
        let mut be = Mock::default();
        let mut rc = HybridRadixCache::new(8, 8);
        let a = toks(1, 48);
        be.seq.insert(0, 0xA);
        let (leaf, canon, dup) = rc.insert_prefix(&a, &[10, 11, 12], 3, 0, 0, &mut be).unwrap();
        assert!(leaf.is_some());
        assert_eq!(canon, vec![10, 11, 12]);
        assert!(dup.is_empty());

        // A longer prompt sharing all 3 pages hits the checkpoint at depth 48.
        let mut prompt = a.clone();
        prompt.extend(toks(9, 5));
        let m = rc.match_prefix(&prompt, 3).expect("prefix hit");
        assert_eq!(m.matched_tokens, 48);
        assert_eq!(m.blocks, vec![10, 11, 12]);
        assert_eq!(rc.node(m.node).lock_ref, 1, "match pins the node");
        assert!(rc.restore_checkpoint(m.node, 5, &mut be).unwrap());
        assert_eq!(be.seq[&5], 0xA);

        // Exactly-cached prompt leaves >= 1 token uncached: no full-depth hit at 48 tokens.
        assert!(rc.match_prefix(&a, 3).is_none());
        // Different loop depth T uses a separate tree.
        assert!(rc.match_prefix(&prompt, 1).is_none());
        rc.dec_lock(Some(m.node));
    }

    #[test]
    fn divergent_insert_splits_edge_and_dedups_blocks() {
        let mut be = Mock::default();
        let mut rc = HybridRadixCache::new(8, 8);
        let a = toks(1, 48);
        be.seq.insert(0, 1);
        rc.insert_prefix(&a, &[10, 11, 12], 3, 0, 0, &mut be).unwrap();
        // B shares 2 pages then diverges; its private copies of the shared pages are duplicates.
        let mut b = a[..32].to_vec();
        b.extend(toks(2, 16));
        be.seq.insert(1, 2);
        let (leaf, canon, dup) = rc.insert_prefix(&b, &[20, 21, 22], 3, 1, 0, &mut be).unwrap();
        assert_eq!(canon, vec![10, 11, 22]);
        assert_eq!(dup, vec![20, 21]);
        let leaf = leaf.unwrap();
        assert_eq!(rc.node(leaf).depth, 48);
        assert_eq!(rc.total_cached_blocks, 4, "10, 11, 12, 22");

        // The split mid node (depth 32) has no checkpoint: a prompt sharing only the 2 pages misses.
        let mut c = a[..32].to_vec();
        c.extend(toks(3, 20));
        assert!(rc.match_prefix(&c, 3).is_none());
        // Both branches are individually resumable.
        let mut pa = a.clone();
        pa.push(7);
        let mut pb = b.clone();
        pb.push(7);
        assert_eq!(rc.match_prefix(&pa, 3).unwrap().blocks, vec![10, 11, 12]);
        assert_eq!(rc.match_prefix(&pb, 3).unwrap().blocks, vec![10, 11, 22]);
        let stats = rc.stats();
        assert_eq!(stats["nodes"], 3);
    }

    #[test]
    fn v2_evicts_dead_checkpoint_leaves_first() {
        let mut be = Mock::default();
        // One hot slot and no warm tier: saving a second checkpoint drops the first (dead leaf).
        let mut rc = HybridRadixCache::new(1, 0);
        let a = toks(1, 32);
        let b = toks(2, 32);
        be.seq.insert(0, 1);
        rc.insert_prefix(&a, &[1, 2], 3, 0, 0, &mut be).unwrap();
        rc.insert_prefix(&b, &[3, 4], 3, 0, 0, &mut be).unwrap();
        // Touch A's path so it is the most recently used leaf.
        let mut pa = a.clone();
        pa.push(0);
        assert!(rc.match_prefix(&pa, 3).is_none(), "A's checkpoint was dropped");
        // Plain LRU would evict B (older); V2 evicts the unresumable A first.
        let freed = rc.evict(1);
        assert_eq!(freed, vec![1, 2]);
        assert_eq!(rc.total_evicted_blocks, 2);
        let freed = rc.evict(1);
        assert_eq!(freed, vec![3, 4]);
        assert_eq!(rc.total_cached_blocks, 0);
    }

    #[test]
    fn lru_order_and_lock_pinning() {
        let mut be = Mock::default();
        let mut rc = HybridRadixCache::new(8, 8);
        let a = toks(1, 16);
        let b = toks(2, 16);
        rc.insert_prefix(&a, &[1], 3, 0, 0, &mut be).unwrap();
        rc.insert_prefix(&b, &[2], 3, 0, 0, &mut be).unwrap();
        let mut pa = a.clone();
        pa.push(0);
        let m = rc.match_prefix(&pa, 3).unwrap(); // pins A and makes it most recent
        assert_eq!(rc.evict(10), vec![2], "pinned A survives; B evicted");
        rc.dec_lock(Some(m.node));
        assert_eq!(rc.evict(10), vec![1]);
        // Parent nodes become evictable once their children are gone.
        let mut be2 = Mock::default();
        let mut rc2 = HybridRadixCache::new(8, 8);
        let x = toks(5, 32);
        let mut y = x[..16].to_vec();
        y.extend(toks(6, 16));
        rc2.insert_prefix(&x, &[1, 2], 3, 0, 0, &mut be2).unwrap();
        rc2.insert_prefix(&y, &[1, 3], 3, 0, 0, &mut be2).unwrap();
        let mut freed = rc2.clear();
        freed.sort();
        assert_eq!(freed, vec![1, 2, 3]);
    }

    #[test]
    fn two_tier_checkpoint_demotion_and_promotion() {
        let mut be = Mock::default();
        let mut rc = HybridRadixCache::new(1, 1);
        let a = toks(1, 16);
        let b = toks(2, 16);
        be.seq.insert(0, 0xA);
        rc.insert_prefix(&a, &[1], 3, 0, 0, &mut be).unwrap();
        be.seq.insert(0, 0xB);
        rc.insert_prefix(&b, &[2], 3, 0, 0, &mut be).unwrap();
        assert_eq!(rc.ckpts.gpu_len(), 1);
        assert_eq!(rc.ckpts.cpu_len(), 1, "A demoted to the warm CPU tier");
        let mut pa = a.clone();
        pa.push(0);
        let m = rc.match_prefix(&pa, 3).unwrap();
        assert!(rc.restore_checkpoint(m.node, 3, &mut be).unwrap());
        assert_eq!(be.seq[&3], 0xA);
        assert_eq!(rc.ckpts.cpu_hits, 1);
        assert_eq!(rc.ckpts.gpu_len(), 1);
        assert_eq!(rc.ckpts.cpu_len(), 1, "B demoted while A was promoted back to GPU");
        let mut pb = b.clone();
        pb.push(0);
        let mb = rc.match_prefix(&pb, 3).unwrap();
        assert!(rc.restore_checkpoint(mb.node, 4, &mut be).unwrap());
        assert_eq!(be.seq[&4], 0xB);
        assert_eq!(rc.ckpts.cpu_hits, 2);
        assert!(be.log.contains(&"promote") && be.log.contains(&"demote"));
    }

    fn assert_block_invariant(pool: &PagedSwarmPool<Mock>) {
        // Every physical block is in exactly one of: free list, a slot's private suffix, the radix tree.
        let mut seen = HashSet::new();
        for &b in &pool.free_blocks {
            assert!(seen.insert(b), "block {b} duplicated in free list");
        }
        let mut shared = HashSet::new();
        for s in pool.slots.iter().filter(|s| s.active) {
            assert_eq!(pool.radix.collect_blocks(s.radix_node), s.blocks[..s.radix_shared_blocks]);
            for (i, &b) in pool.block_table(s.slot_id).iter().enumerate() {
                assert_eq!(pool.backend.block_tables[&(s.slot_id, i)], b);
                assert!((b as usize) < pool.num_blocks);
                if i < s.radix_shared_blocks {
                    shared.insert(b);
                } else {
                    assert!(seen.insert(b), "private block {b} also free or private elsewhere");
                }
            }
        }
        for b in shared {
            assert!(!seen.contains(&b), "shared block {b} also free or private");
        }
        assert_eq!(seen.len() + pool.radix.total_cached_blocks, pool.num_blocks, "blocks leaked or double counted");
    }

    #[test]
    fn pool_reuses_prefix_across_turns_and_evicts_under_pressure() {
        let mut pool = PagedSwarmPool::new(Mock::default(), 2, 64 * BLOCK_SIZE, 64 * BLOCK_SIZE, 4, 4);
        assert_eq!(pool.num_blocks, 64);
        // Turn 1: 40-token prompt + 8 decoded tokens = 48 tokens (3 pages), released warm.
        let prompt1 = toks(1, 40);
        let (slot, matched) = pool.acquire_slot(&prompt1, 3, false).unwrap().unwrap();
        assert_eq!(matched, 0);
        assert!(pool.ensure_blocks(slot, 48).unwrap());
        pool.backend.seq.insert(slot, 0x1234);
        let s = &mut pool.slots[slot];
        s.tokens = toks(1, 48);
        s.seq_len = 48;
        assert_block_invariant(&pool);
        pool.release_slot(slot, true).unwrap();
        assert_eq!(pool.radix.total_cached_blocks, 3);
        assert_eq!(pool.backend.seq[&slot], 0, "released slot state is zeroed");
        assert_block_invariant(&pool);

        // Turn 2 extends the same conversation: 3 pages are reused, state restored.
        let mut prompt2 = toks(1, 48);
        prompt2.extend(toks(7, 30));
        let (slot2, matched2) = pool.acquire_slot(&prompt2, 3, false).unwrap().unwrap();
        assert_eq!(matched2, 48);
        assert_eq!(pool.backend.seq[&slot2], 0x1234);
        assert_eq!(pool.slots[slot2].radix_shared_blocks, 3);
        let shared: Vec<u32> = (0..3).map(|i| pool.backend.block_tables[&(slot2, i)]).collect();
        assert_eq!(shared, pool.slots[slot2].blocks);
        assert!(pool.ensure_blocks(slot2, 78).unwrap());
        assert_block_invariant(&pool);

        // Pressure: a second sequence needing every remaining block forces radix eviction of
        // unpinned leaves only (slot2 pins the shared prefix).
        let other = toks(3, 20);
        let (slot3, _) = pool.acquire_slot(&other, 3, false).unwrap().unwrap();
        let free_now = pool.free_blocks.len();
        assert!(pool.ensure_blocks(slot3, free_now * BLOCK_SIZE).unwrap());
        assert!(!pool.ensure_blocks(slot3, (free_now + 1) * BLOCK_SIZE).unwrap(), "pinned prefix must not be evicted");
        assert_block_invariant(&pool);
        pool.release_slot(slot3, false).unwrap();
        pool.release_slot(slot2, false).unwrap();
        assert_block_invariant(&pool);
        assert!(!pool.has_available_slot() || pool.slots.iter().all(|s| !s.active));
        let stats = pool.stats();
        assert_eq!(stats["active_slots"], 0);
        assert!(stats["radix"]["prefix_matches"].as_u64().unwrap() >= 1);
    }

    #[test]
    fn periodic_checkpoints_keep_canonical_blocks() {
        let mut pool = PagedSwarmPool::new(Mock::default(), 2, 64 * BLOCK_SIZE, 64 * BLOCK_SIZE, 4, 4);
        let (slot, _) = pool.acquire_slot(&toks(4, 100), 3, false).unwrap().unwrap();
        assert!(pool.ensure_blocks(slot, 96).unwrap());
        let s = &mut pool.slots[slot];
        s.tokens = toks(4, 64);
        s.seq_len = 64;
        pool.checkpoint_slot(slot).unwrap();
        assert_eq!(pool.slots[slot].radix_shared_blocks, 4);
        let s = &mut pool.slots[slot];
        s.tokens = toks(4, 96);
        s.seq_len = 96;
        pool.checkpoint_slot(slot).unwrap();
        assert_eq!(pool.slots[slot].radix_shared_blocks, 6);
        assert_eq!(pool.radix.total_cached_blocks, 6);
        assert_block_invariant(&pool);
        pool.release_slot(slot, true).unwrap();
        assert_block_invariant(&pool);
        assert_eq!(pool.radix.ckpts.stores, 2);
    }

    #[test]
    fn rolling_prefill_preserves_other_agents_and_avoids_spurious_demotions() {
        // 1 GPU + 3 CPU ckpt slots: shared anchor + 3 concurrent agents' tips must all survive
        // even when one agent rolls through 20+ intermediate checkpoints in a long prefill.
        let mut pool = PagedSwarmPool::new(Mock::default(), 2, 256 * BLOCK_SIZE, 256 * BLOCK_SIZE, 1, 3);
        let sys = toks(1, 2 * BLOCK_SIZE);

        // Agent A: anchor at 32 tokens, then rolls through 20 checkpoints up to 352 tokens.
        let mut agent_a = sys.clone();
        agent_a.extend(toks(2, 20 * BLOCK_SIZE));
        let (sa, hit) = pool.acquire_slot(&agent_a, 1, false).unwrap().unwrap();
        assert_eq!(hit, 0);
        assert!(pool.ensure_blocks(sa, agent_a.len()).unwrap());
        {
            let s = pool.slot_mut(sa);
            s.tokens.extend_from_slice(&sys);
            s.seq_len = sys.len();
        }
        pool.backend.seq.insert(sa, 0xAAAA_0000);
        pool.checkpoint_slot_anchor(sa).unwrap();
        for step in 1..=20 {
            let end = (2 + step) * BLOCK_SIZE;
            let prev = (2 + step - 1) * BLOCK_SIZE;
            let s = pool.slot_mut(sa);
            s.tokens.extend_from_slice(&agent_a[prev..end]);
            s.seq_len = end;
            pool.backend.seq.insert(sa, 0xAAAA_0000 + step as u64);
            pool.checkpoint_slot_rolling(sa).unwrap();
        }
        pool.release_slot(sa, true).unwrap();
        // Rolling must occupy at most 2 slots total (anchor + final tip), not 21.
        assert_eq!(pool.radix.ckpts.gpu_len() + pool.radix.ckpts.cpu_len(), 2);

        // Agent B shares anchor, diverges, and rolls through 20 checkpoints.
        let mut agent_b = sys.clone();
        agent_b.extend(toks(3, 20 * BLOCK_SIZE));
        let (sb, hit_b) = pool.acquire_slot(&agent_b, 1, false).unwrap().unwrap();
        assert_eq!(hit_b, sys.len());
        assert!(pool.ensure_blocks(sb, agent_b.len()).unwrap());
        let demotes_before = pool.backend.log.iter().filter(|&&x| x == "demote").count();
        for step in 1..=20 {
            let end = (2 + step) * BLOCK_SIZE;
            let prev = (2 + step - 1) * BLOCK_SIZE;
            let s = pool.slot_mut(sb);
            s.tokens.extend_from_slice(&agent_b[prev..end]);
            s.seq_len = end;
            pool.backend.seq.insert(sb, 0xBBBB_0000 + step as u64);
            pool.checkpoint_slot_rolling(sb).unwrap();
        }
        let demotes_after = pool.backend.log.iter().filter(|&&x| x == "demote").count();
        // Only the very first rolling checkpoint may demote the anchor; the 19 replacements reuse
        // the freed GPU slot in place with zero extra GPU->CPU demotions.
        assert!(demotes_after - demotes_before <= 1, "spurious demotions during rolling prefill: {}", demotes_after - demotes_before);
        pool.release_slot(sb, true).unwrap();
        assert_eq!(pool.radix.ckpts.gpu_len() + pool.radix.ckpts.cpu_len(), 3);

        // Agent A's next turn must hit its full 352-token tip, NOT fall back to the 32-token anchor!
        let mut agent_a_turn2 = agent_a.clone();
        agent_a_turn2.push(999);
        let (sa2, hit_a2) = pool.acquire_slot(&agent_a_turn2, 1, false).unwrap().unwrap();
        assert_eq!(hit_a2, agent_a.len(), "Agent A's tip checkpoint must survive Agent B's long prefill");
        assert_eq!(pool.backend.seq[&sa2], 0xAAAA_0000 + 20);
        pool.release_slot(sa2, false).unwrap();
        assert_block_invariant(&pool);
    }
    #[test]
    fn loop_variants_restore_independent_states_and_pages() {
        let mut pool = PagedSwarmPool::new(Mock::default(), 2, 64 * BLOCK_SIZE, 64 * BLOCK_SIZE, 4, 4);
        let mut prompt = toks(1, BLOCK_SIZE);
        for loops in [1, 3] {
            let (sid, hit) = pool.acquire_slot(&prompt, loops, false).unwrap().unwrap();
            assert_eq!(hit, 0);
            assert!(pool.ensure_blocks(sid, prompt.len()).unwrap());
            pool.backend.seq.insert(sid, loops as u64);
            let s = pool.slot_mut(sid);
            s.tokens.clone_from(&prompt);
            s.seq_len = prompt.len();
            pool.release_slot(sid, true).unwrap();
        }
        prompt.push(0);
        let (s1, hit1) = pool.acquire_slot(&prompt, 1, false).unwrap().unwrap();
        let (s3, hit3) = pool.acquire_slot(&prompt, 3, false).unwrap().unwrap();
        assert_eq!((hit1, hit3), (BLOCK_SIZE, BLOCK_SIZE));
        assert_eq!(pool.backend.seq[&s1], 1);
        assert_eq!(pool.backend.seq[&s3], 3);
        assert_ne!(pool.block_table(s1), pool.block_table(s3));
        assert!(pool.acquire_slot(&prompt, 1, false).unwrap().is_none());
        assert_block_invariant(&pool);
    }

    fn fingerprint(tokens: &[u32], cache_key: u64) -> u64 {
        tokens.iter().fold(cache_key, |h, &t| h.wrapping_mul(0x100_0000_01B3) ^ u64::from(t))
    }

    #[test]
    fn randomized_pool_lifecycle_balances_blocks() {
        use rand::{Rng, SeedableRng, rngs::SmallRng};
        let mut rng = SmallRng::seed_from_u64(0x2026_1208);
        let mut pool = PagedSwarmPool::new(Mock::default(), 4, 64 * BLOCK_SIZE, 32 * BLOCK_SIZE, 3, 4);
        let mut pending = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for i in 0..4000 {
            let sid = rng.random_range(0..pool.max_seqs);
            if !pool.slot(sid).active {
                let prefix = rng.random_range(1..=4);
                let branch = rng.random_range(5..=8);
                let mut prompt = toks(prefix, 3 * BLOCK_SIZE);
                prompt.extend(toks(branch, rng.random_range(1..20) * BLOCK_SIZE));
                let loops = rng.random_range(1..=3);
                let multimodal = rng.random_bool(0.05);
                let (slot, hit) = pool.acquire_slot(&prompt, loops, multimodal).unwrap().unwrap();
                if hit > 0 {
                    assert_eq!(pool.backend.seq[&slot], fingerprint(&prompt[..hit], loops));
                    assert!(!multimodal);
                } else {
                    assert_eq!(pool.backend.seq[&slot], 0);
                }
                assert_eq!(pool.slot(slot).tokens, prompt[..hit]);
                pending[slot] = prompt;
            } else if rng.random_bool(0.3) || pool.slot(sid).seq_len == pending[sid].len() {
                pool.release_slot(sid, rng.random_bool(0.8)).unwrap();
            } else {
                let s = pool.slot(sid);
                let target = (s.seq_len + rng.random_range(1..=5) * BLOCK_SIZE).min(pending[sid].len());
                if pool.ensure_blocks(sid, target).unwrap() {
                    let s = pool.slot_mut(sid);
                    s.tokens.extend_from_slice(&pending[sid][s.seq_len..target]);
                    s.seq_len = target;
                    let state = fingerprint(&pending[sid][..target], s.cache_key);
                    pool.backend.seq.insert(sid, state);
                    if rng.random_bool(0.4) {
                        pool.checkpoint_slot(sid).unwrap();
                    }
                } else {
                    pool.release_slot(sid, false).unwrap();
                }
            }
            assert_block_invariant(&pool);
            if i % 200 == 199 || i == 3999 {
                for sid in 0..pool.max_seqs {
                    if pool.slot(sid).active {
                        pool.release_slot(sid, true).unwrap();
                    }
                }
                pool.clear_radix_cache();
                assert_eq!(pool.radix.total_cached_blocks, 0);
                assert_block_invariant(&pool);
                let mut free = pool.free_blocks.clone();
                free.sort_unstable();
                assert_eq!(free, (0..pool.num_blocks as u32).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn gpu_ckpts_zero_direct_cpu_radix_checkpoints() {
        let mut be = Mock::default();
        let mut rc = HybridRadixCache::new(0, 8);
        let a = toks(11, 32);
        let b = toks(22, 32);
        be.seq.insert(0, 0xCAFE_0001);
        rc.insert_prefix(&a, &[1, 2], 1, 0, 0, &mut be).unwrap();
        be.seq.insert(0, 0xCAFE_0002);
        rc.insert_prefix(&b, &[3, 4], 1, 0, 0, &mut be).unwrap();

        assert_eq!(rc.ckpts.gpu_len(), 0);
        assert_eq!(rc.ckpts.cpu_len(), 2);
        assert!(!be.log.contains(&"save"), "gpu_ckpts=0 must never invoke save_to_gpu");
        assert!(be.log.iter().filter(|&&x| x == "save_cpu").count() == 2);

        let mut pa = a.clone();
        pa.push(7);
        let m = rc.match_prefix(&pa, 1).expect("prefix hit from direct CPU checkpoint");
        assert_eq!(m.matched_tokens, 32);
        assert!(rc.restore_checkpoint(m.node, 3, &mut be).unwrap());
        assert_eq!(be.seq[&3], 0xCAFE_0001);
        assert_eq!(rc.ckpts.gpu_len(), 0);
        assert_eq!(rc.ckpts.cpu_hits, 1);
        assert!(!be.log.contains(&"promote"), "gpu_ckpts=0 must not attempt GPU promotion");
        rc.dec_lock(Some(m.node));
    }

    #[test]
    fn aux_slot_prevents_radix_evictions_under_chat_saturation() {
        // 64 chat blocks + 16 dedicated aux blocks at [64..80) on aux_slot = max_seqs (2).
        let mut pool = PagedSwarmPool::new(Mock::default(), 2, 64 * BLOCK_SIZE, 64 * BLOCK_SIZE, 2, 8)
            .with_aux_slot(2, 64, 16);
        assert!(pool.has_aux_slot());

        // Fill all 64 chat KV blocks into warm Radix cache (0 free chat blocks left).
        let p1 = toks(1, 32 * BLOCK_SIZE);
        let (s1, _) = pool.acquire_slot(&p1, 1, false).unwrap().unwrap();
        assert!(pool.ensure_blocks(s1, p1.len()).unwrap());
        pool.backend.seq.insert(s1, 0x1111);
        pool.slot_mut(s1).tokens = p1.clone();
        pool.slot_mut(s1).seq_len = p1.len();
        pool.release_slot(s1, true).unwrap();

        let p2 = toks(2, 32 * BLOCK_SIZE);
        let (s2, _) = pool.acquire_slot(&p2, 1, false).unwrap().unwrap();
        assert!(pool.ensure_blocks(s2, p2.len()).unwrap());
        pool.backend.seq.insert(s2, 0x2222);
        pool.slot_mut(s2).tokens = p2.clone();
        pool.slot_mut(s2).seq_len = p2.len();
        pool.release_slot(s2, true).unwrap();

        assert_eq!(pool.free_blocks.len(), 0);
        assert_eq!(pool.radix.total_cached_blocks, 64);
        assert_eq!(pool.radix.total_evicted_blocks, 0);

        // Run repeated 5-in-1 auxiliary calls (/embeddings, /rerank, /spotlight, /decisions) up to 256 tokens (16 blocks).
        for call_idx in 0..8 {
            let aux_sid = pool.acquire_aux_slot(240).unwrap().expect("aux slot available");
            assert_eq!(aux_sid, 2);
            // Concurrent acquire while active returns None.
            assert!(pool.acquire_aux_slot(64).unwrap().is_none());
            // Block table for aux slot must exclusively map to dedicated blocks [64..79).
            for b_i in 0..15 {
                assert_eq!(pool.backend.block_tables[&(aux_sid, b_i)], 64 + b_i as u32);
            }
            pool.backend.seq.insert(aux_sid, 0xDEAD_0000 + call_idx);
            pool.release_aux_slot().unwrap();
            assert_eq!(pool.backend.seq[&aux_sid], 0, "aux slot recurrent state zeroed on release");
        }

        // Chat Radix cache must be 100% untouched: 0 evictions, all 64 cached blocks intact.
        assert_eq!(pool.radix.total_evicted_blocks, 0);
        assert_eq!(pool.radix.total_cached_blocks, 64);
        assert_block_invariant(&pool);

        // Overflow beyond dedicated aux pool while chat pool has 0 free blocks MUST fail instead of evicting chat KV!
        assert!(pool.acquire_aux_slot(17 * BLOCK_SIZE).is_err());
        assert_eq!(pool.radix.total_evicted_blocks, 0);

        // Verify both warm chat prefixes still hit 100%.
        let mut p1_next = p1.clone();
        p1_next.push(999);
        let (s1_hit, matched1) = pool.acquire_slot(&p1_next, 1, false).unwrap().unwrap();
        assert_eq!(matched1, p1.len());
        assert_eq!(pool.backend.seq[&s1_hit], 0x1111);
        pool.release_slot(s1_hit, false).unwrap();

        let st = pool.stats();
        assert_eq!(st["aux_slot"]["calls"], 8);
        assert!(st["aux_slot"]["evictions_prevented"].as_u64().unwrap() > 0);
    }

    #[test]
    fn catchup_recovers_qsa_kv_past_evicted_gdn_checkpoint() {
        use zinfer::scheduler::radix::CatchUpConfig;

        // Tiny checkpoint capacity (0 GPU, 1 CPU) so inserting a second prefix evicts the first prefix's
        // GDN checkpoint while all QSA KV pages remain live in the radix tree.
        let mut be = Mock::default();
        let mut rc = HybridRadixCache::new(0, 1);

        // 16 pages = 256 tokens on prefix A, with checkpoint at 4 pages (64 tokens) and 16 pages (256 tokens).
        let a_full = toks(10, 16 * BLOCK_SIZE);
        let a_blocks: Vec<u32> = (0..16u32).collect();
        be.seq.insert(0, 0xAAAA_0004);
        rc.insert_prefix(&a_full[..4 * BLOCK_SIZE], &a_blocks[..4], 1, 0, 0, &mut be).unwrap();
        // Now insert a longer continuation to 16 pages: with cpu_cap=1, the 4-page ckpt is evicted,
        // leaving only the 16-page ckpt. Then insert an unrelated prefix B so the 16-page ckpt is ALSO evicted,
        // while A's 16 QSA KV pages stay intact in the radix tree!
        be.seq.insert(0, 0xAAAA_0016);
        rc.insert_prefix(&a_full, &a_blocks, 1, 0, 0, &mut be).unwrap();

        let b_full = toks(99, 2 * BLOCK_SIZE);
        let b_blocks: Vec<u32> = vec![100, 101];
        be.seq.insert(1, 0xBBBB_0002);
        rc.insert_prefix(&b_full, &b_blocks, 1, 1, 0, &mut be).unwrap();

        // Standard match_prefix finds 0 tokens on A (since A's GDN checkpoint was evicted),
        // even though all 16 QSA KV pages (256 tokens) are still live in the radix tree!
        let mut query_a = a_full.clone();
        query_a.push(777);
        assert!(rc.match_prefix(&query_a, 1).is_none());

        // CatchUp with replay_fraction=0.25 recovers ALL 256 QSA KV tokens by scheduling a 25% (64-token)
        // GDN-only pre-first-QSA tail replay [192..256)!
        let cfg25 = CatchUpConfig {
            enabled: true,
            replay_fraction: 0.25,
            min_gap_tokens: BLOCK_SIZE,
        };
        let plan = rc.match_prefix_catchup(&query_a, 1, &cfg25).expect("CatchUp must recover live QSA KV");
        assert!(plan.ckpt_node.is_none());
        assert_eq!(plan.ckpt_tokens, 0);
        assert_eq!(plan.kv_tokens, 256);
        assert_eq!(plan.kv_blocks, a_blocks);
        assert_eq!(plan.gap_tokens(), 256);
        assert_eq!(plan.replay_len, 64, "25% of 256-token gap = 64 tokens");
        assert_eq!(plan.replay_start, 192);
        // On Qwen4-35B-A3B (40 layers, first_qsa_layer=3): 25% replay * 3/40 = 1.875% of full prefill!
        assert!((plan.gap_compute_ratio(40, 3) - 0.01875).abs() < 1e-9);
        rc.dec_lock(Some(plan.kv_node));

        // Verify 10% and 50% bounds (Brief 12 #3: 10%-50% replay fraction clamped cleanly).
        let cfg10 = CatchUpConfig { enabled: true, replay_fraction: 0.10, min_gap_tokens: BLOCK_SIZE };
        let p10 = rc.match_prefix_catchup(&query_a, 1, &cfg10).unwrap();
        assert_eq!(p10.replay_len, 26); // ceil(256 * 0.10) = 26
        assert!((p10.gap_compute_ratio(40, 3) - (26.0 / 256.0) * (3.0 / 40.0)).abs() < 1e-9);
        rc.dec_lock(Some(p10.kv_node));

        let cfg50 = CatchUpConfig { enabled: true, replay_fraction: 0.50, min_gap_tokens: BLOCK_SIZE };
        let p50 = rc.match_prefix_catchup(&query_a, 1, &cfg50).unwrap();
        assert_eq!(p50.replay_len, 128);
        assert!((p50.gap_compute_ratio(40, 3) - 0.0375).abs() < 1e-9);
        rc.dec_lock(Some(p50.kv_node));

        // When the leaf HAS a live GDN checkpoint (prefix B), CatchUp returns replay_len == 0 (zero work).
        let mut query_b = b_full.clone();
        query_b.push(888);
        let pb = rc.match_prefix_catchup(&query_b, 1, &cfg25).unwrap();
        assert_eq!(pb.ckpt_tokens, 32);
        assert_eq!(pb.kv_tokens, 32);
        assert_eq!(pb.replay_len, 0);
        assert_eq!(pb.ckpt_node, Some(pb.kv_node));
        rc.dec_lock(Some(pb.kv_node));

        // Disabled CatchUp returns None when GDN checkpoint is missing.
        let cfg_off = CatchUpConfig { enabled: false, ..cfg25 };
        assert!(rc.match_prefix_catchup(&query_a, 1, &cfg_off).is_none());
    }

    #[test]
    fn mission48_multiturn_turn_boundary_survives_rolling_decode_across_4_turns() {
        use zinfer::scheduler::pool::ckpt_interval_for;

        // Matches live Wake config (`max_seqs=2, gpu_ckpts=1, cpu_ckpts=16`) and observed turn sizes.
        let mut pool = PagedSwarmPool::new(Mock::default(), 2, 32_768, 16_384, 1, 16);
        let anchor_len = 144usize;
        let turn_lens = [562usize, 1301, 3257, 5502];

        // Build 4 monotonically extending multi-turn prompts where each turn's assistant output
        // in the next prompt diverges immediately after the prior turn's prompt (e.g. stripped
        // `<think>` or client-reformatted tool call history).
        let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(turn_lens.len());
        let mut base = toks(1, turn_lens[0]);
        prompts.push(base.clone());
        for (ti, &target_len) in turn_lens.iter().enumerate().skip(1) {
            let extra = target_len - base.len();
            base.extend(toks(10 + ti as u32, extra));
            prompts.push(base.clone());
        }

        let mut prev_aligned = 0usize;
        let mut prev_fp = 0u64;
        for (turn, prompt) in prompts.iter().enumerate() {
            let aligned = (prompt.len() / BLOCK_SIZE) * BLOCK_SIZE;
            let (sid, matched) = pool.acquire_slot(prompt, 1, false).unwrap().unwrap();
            assert_eq!(
                matched, prev_aligned,
                "turn {}: expected cached prefix == prior turn's aligned boundary {} (not collapsed to anchor 144), got {}",
                turn + 1,
                prev_aligned,
                matched
            );
            if prev_aligned > 0 {
                assert_eq!(
                    pool.backend.seq[&sid], prev_fp,
                    "turn {}: restored GDN recurrent state must match prior turn boundary",
                    turn + 1
                );
            }

            // Simulate chunked prefill from `matched` to `prompt.len()` mirroring `batcher.rs:step_prefill`.
            let mut cursor = matched;
            let turn_boundary_fp = 0x4800_0000u64 | ((turn as u64 + 1) << 16) | (aligned as u64);
            while cursor < prompt.len() {
                let mut end = (cursor + 256).min(prompt.len());
                if turn == 0 && cursor < anchor_len && anchor_len < end {
                    end = anchor_len;
                }
                if cursor < aligned && aligned < end {
                    end = aligned;
                }
                assert!(pool.ensure_blocks(sid, end).unwrap());
                {
                    let s = pool.slot_mut(sid);
                    s.tokens.extend_from_slice(&prompt[cursor..end]);
                    s.seq_len = end;
                }
                let fp = if end == aligned {
                    turn_boundary_fp
                } else {
                    0x1000_0000u64 | ((turn as u64 + 1) << 16) | (end as u64)
                };
                pool.backend.seq.insert(sid, fp);
                let is_anchor = turn == 0 && end == anchor_len;
                if end.is_multiple_of(BLOCK_SIZE)
                    && (is_anchor || end == aligned || end - pool.slot(sid).last_ckpt_tokens >= ckpt_interval_for(end))
                {
                    if is_anchor {
                        pool.checkpoint_slot_anchor(sid).unwrap();
                    } else if end == aligned {
                        pool.checkpoint_slot_turn_boundary(sid).unwrap();
                    } else {
                        pool.checkpoint_slot_rolling(sid).unwrap();
                    }
                }
                cursor = end;
            }

            // Simulate 96 tokens of assistant decode that diverge from the next turn's prompt,
            // firing 6 rolling decode checkpoints along the way.
            let decode_start = prompt.len();
            let decode_tokens = toks(100 + turn as u32, 96);
            for (di, &tok) in decode_tokens.iter().enumerate() {
                let new_len = decode_start + di + 1;
                assert!(pool.ensure_blocks(sid, new_len).unwrap());
                {
                    let s = pool.slot_mut(sid);
                    s.tokens.push(tok);
                    s.seq_len = new_len;
                }
                pool.backend.seq.insert(sid, 0xD000_0000u64 | ((turn as u64 + 1) << 16) | (new_len as u64));
                if new_len.is_multiple_of(BLOCK_SIZE) {
                    pool.checkpoint_slot_rolling(sid).unwrap();
                }
            }
            pool.release_slot(sid, true).unwrap();

            prev_aligned = aligned;
            prev_fp = turn_boundary_fp;
        }

        // Every prior turn boundary must remain intact and total live checkpoints must stay bounded.
        let ck = pool.radix.stats()["checkpoints"].clone();
        let total_ckpts = ck["gpu_ckpts"].as_u64().unwrap() + ck["cpu_ckpts"].as_u64().unwrap();
        assert!(
            total_ckpts <= 9,
            "checkpoints must stay bounded (anchor + 4 turn boundaries + rolling tips), got {ck}"
        );
    }

    #[test]
    fn mission48_long_multichunk_prefill_drops_intermediate_rolling_leaves_one_turn_boundary() {
        use zinfer::scheduler::pool::ckpt_interval_for;

        let mut pool = PagedSwarmPool::new(Mock::default(), 2, 32_768, 16_384, 1, 16);
        let anchor_len = 144usize;
        let prompt_len = 4660usize;
        let aligned = (prompt_len / BLOCK_SIZE) * BLOCK_SIZE; // 4656
        let prompt = toks(7, prompt_len);

        let (sid, matched) = pool.acquire_slot(&prompt, 1, false).unwrap().unwrap();
        assert_eq!(matched, 0);

        let mut cursor = 0usize;
        let mut intermediate_rollings = 0usize;
        while cursor < prompt_len {
            let mut end = (cursor + 256).min(prompt_len);
            if cursor < anchor_len && anchor_len < end {
                end = anchor_len;
            }
            if cursor < aligned && aligned < end {
                end = aligned;
            }
            assert!(pool.ensure_blocks(sid, end).unwrap());
            {
                let s = pool.slot_mut(sid);
                s.tokens.extend_from_slice(&prompt[cursor..end]);
                s.seq_len = end;
            }
            pool.backend.seq.insert(sid, if end == aligned { 0x4656 } else { end as u64 });
            let is_anchor = end == anchor_len;
            if end.is_multiple_of(BLOCK_SIZE)
                && (is_anchor || end == aligned || end - pool.slot(sid).last_ckpt_tokens >= ckpt_interval_for(end))
            {
                if is_anchor {
                    pool.checkpoint_slot_anchor(sid).unwrap();
                } else if end == aligned {
                    pool.checkpoint_slot_turn_boundary(sid).unwrap();
                } else {
                    intermediate_rollings += 1;
                    pool.checkpoint_slot_rolling(sid).unwrap();
                }
            }
            cursor = end;
        }

        // Long prefill (> 4096) fired multiple intermediate rolling checkpoints, yet at prefill end
        // only 2 checkpoints exist (anchor 144 in CPU + single turn boundary 4656 in GPU), and
        // replacing the last intermediate rolling checkpoint with the turn boundary caused 0 extra demotions.
        assert!(intermediate_rollings >= 6, "expected >=6 intermediate prefill rollings, got {intermediate_rollings}");
        let ck = pool.radix.stats()["checkpoints"].clone();
        assert_eq!(ck["gpu_ckpts"].as_u64().unwrap(), 1, "turn boundary occupies the single GPU slot: {ck}");
        assert_eq!(ck["cpu_ckpts"].as_u64().unwrap(), 1, "only anchor 144 was demoted to CPU: {ck}");
        let demotes = pool.backend.log.iter().filter(|&&e| e == "demote").count();
        assert_eq!(demotes, 1, "expected exactly 1 GPU->CPU demotion (anchor 144), got {demotes}");
        assert!(pool.slot(sid).decode_ckpt_node.is_none(), "turn boundary must clear decode_ckpt_node");

        // Now run 80 tokens of diverging decode with 5 rolling checkpoints + release.
        let decode_toks = toks(88, 80);
        for (i, &t) in decode_toks.iter().enumerate() {
            let new_len = prompt_len + i + 1;
            assert!(pool.ensure_blocks(sid, new_len).unwrap());
            {
                let s = pool.slot_mut(sid);
                s.tokens.push(t);
                s.seq_len = new_len;
            }
            pool.backend.seq.insert(sid, 0xDEAD_0000 + new_len as u64);
            if new_len.is_multiple_of(BLOCK_SIZE) {
                pool.checkpoint_slot_rolling(sid).unwrap();
            }
        }
        pool.release_slot(sid, true).unwrap();

        // Turn 2 diverges immediately after `aligned = 4656` and still hits 4656 (99.9% cached).
        let mut turn2 = prompt[..aligned].to_vec();
        turn2.extend(toks(99, 64));
        let (sid2, matched2) = pool.acquire_slot(&turn2, 1, false).unwrap().unwrap();
        assert_eq!(matched2, aligned);
        assert_eq!(pool.backend.seq[&sid2], 0x4656);
        pool.release_slot(sid2, false).unwrap();
    }
}

mod ple {
    use half::f16;
    use rand::{Rng, SeedableRng, rngs::SmallRng};
    use zinfer::model::arch::{HUA35B_EOS, HUA35B_VOCAB, PleGeometry};
    use zinfer::model::ple::{EngramTable, PleGatherer, PleHasher};

    fn reference(geom: &PleGeometry, eos: u32, tok: u32, prev: &[u32]) -> Vec<u32> {
        let mut context = vec![tok];
        let start = prev.iter().rposition(|&p| p == eos).map_or(0, |i| i + 1);
        for i in 0..geom.ngram_size - 1 {
            context.push(prev[start..].iter().rev().nth(i).copied().unwrap_or(eos));
        }
        (0..geom.n_heads())
            .map(|h| {
                let n = 2 + h / geom.heads_per_ngram;
                let hash = (0..n).map(|i| (u128::from(context[i]) * u128::from(geom.multipliers[i])) as u64).fold(0, |a, b| a ^ b);
                (hash % geom.head_vocab_sizes[h] + geom.head_offsets[h]) as u32
            })
            .collect()
    }

    #[test]
    fn hashes_match_reference_for_hua35b_and_split_histories() {
        let g = PleGeometry::hua35b();
        let h = PleHasher::new(&g, HUA35B_EOS);
        let mut rng = SmallRng::seed_from_u64(88);
        let mut tokens = Vec::new();
        for _ in 0..400 {
            let t = if rng.random_bool(0.15) { HUA35B_EOS } else { rng.random_range(0..HUA35B_VOCAB as u32) };
            let mut rows = vec![0; h.n_heads()];
            h.rows_for(t, &tokens, &mut rows);
            assert_eq!(rows, reference(&g, HUA35B_EOS, t, &tokens));
            tokens.push(t);
        }
        // Products that exceed u64 still wrap before XOR and modulus.
        let prev = [u32::MAX, u32::MAX - 1];
        let mut rows = vec![0; h.n_heads()];
        h.rows_for(u32::MAX - 2, &prev, &mut rows);
        assert_eq!(rows, reference(&g, HUA35B_EOS, u32::MAX - 2, &prev));

        let mut batch = vec![42; 9000];
        let split = 135;
        h.rows_for_seq(&tokens[..split], &tokens[split..], &mut batch);
        let expected = (split..tokens.len()).flat_map(|i| reference(&g, HUA35B_EOS, tokens[i], &tokens[..i])).collect::<Vec<_>>();
        assert_eq!(batch, expected);
        h.rows_for_seq(&tokens, &[], &mut batch);
        assert!(batch.is_empty());
    }

    #[test]
    fn eos_cuts_predecessors_but_not_its_own_history() {
        let g = PleGeometry::hua35b();
        let h = PleHasher::new(&g, HUA35B_EOS);
        let eos = HUA35B_EOS;
        let hash = |tok, prev: &[u32]| {
            let mut rows = vec![0; h.n_heads()];
            h.rows_for(tok, prev, &mut rows);
            rows
        };
        assert_eq!(hash(55, &[17, eos]), hash(55, &[]));
        assert_eq!(hash(55, &[17, eos, 18]), hash(55, &[18]));
        assert_eq!(hash(55, &[17, 19, 18]), hash(55, &[19, 18]));
        assert_ne!(hash(eos, &[18, 19]), hash(eos, &[]));
        assert_eq!(hash(eos, &[18, 19]), reference(&g, eos, eos, &[18, 19]));
    }

    fn tiny_geom() -> PleGeometry {
        PleGeometry {
            ngram_size: 3,
            heads_per_ngram: 2,
            head_dim: 8,
            conv_kernel: 4,
            multipliers: vec![1_000_003, 999_983, 999_979],
            head_offsets: vec![0, 5, 10, 15],
            head_vocab_sizes: vec![5, 5, 5, 5],
            rows: 20,
            shards: 3,
        }
    }

    #[test]
    fn mmap_table_roundtrip_and_segment_gather() {
        let g = tiny_geom();
        let mut rng = SmallRng::seed_from_u64(91);
        let mut table: Vec<f32> = (0..g.rows as usize * g.head_dim).map(|_| rng.random_range(-2.0..2.0)).collect();
        table[..g.head_dim].fill(0.0);
        let dir = tempfile::tempdir().unwrap();
        EngramTable::write(dir.path(), &table, g.head_dim, g.shards).unwrap();
        let mmap = EngramTable::open(dir.path(), &g).unwrap();
        assert_eq!(mmap.rows(), g.rows);
        assert_eq!(mmap.head_dim(), g.head_dim);
        let mut rows: Vec<u32> = (0..g.rows as u32).rev().collect();
        rows.extend([0, 7, 14, 7, 19]);
        let mut got = vec![0.0; rows.len() * g.head_dim];
        mmap.gather(&rows, &mut got).unwrap();
        for (&r, actual) in rows.iter().zip(got.chunks_exact(g.head_dim)) {
            let orig = &table[r as usize * g.head_dim..(r as usize + 1) * g.head_dim];
            let scale = f16::from_f32(orig.iter().fold(0.0f32, |m, x| m.max(x.abs())) / 127.0).to_f32();
            for (&x, &y) in orig.iter().zip(actual) {
                assert!((x - y).abs() <= scale * 0.5 + 1e-7, "row {r}: x={x} y={y} scale={scale}");
            }
        }
        assert!(mmap.gather(&[g.rows as u32], &mut got[..g.head_dim]).is_err());
        assert!(mmap.gather(&[1], &mut []).is_err());
        let mut invalid = g.clone();
        invalid.head_dim += 1;
        assert!(EngramTable::open(dir.path(), &invalid).is_err());

        let eos = 0;
        let gatherer = PleGatherer::new(PleHasher::new(&g, eos), mmap);
        let prev = [32, 9, 71];
        let tokens = [8, 5, eos, 15, 99];
        assert_eq!(gatherer.embed_dim(), g.embed_dim());
        let mut expected = Vec::new();
        let mut history = prev.to_vec();
        for &t in &tokens {
            for r in reference(&g, eos, t, &history) {
                expected
                    .extend_from_slice(&got[(g.rows as usize - 1 - r as usize) * g.head_dim..(g.rows as usize - r as usize) * g.head_dim]);
            }
            history.push(t);
        }
        std::thread::scope(|s| {
            let gatherer = &gatherer;
            let expected = &expected;
            for _ in 0..2 {
                s.spawn(move || {
                    let mut segment = vec![0.0; expected.len()];
                    gatherer.gather_segment(&prev, &tokens, &mut segment).unwrap();
                    assert_eq!(&segment, expected);
                });
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Swarm batcher (CPU mock runner: every forward checks positions, PLE history and KV blocks)
// ---------------------------------------------------------------------------------------------
mod common;

mod batcher {
    use super::common::{self, MockLog, MockRunner};
    use parking_lot::Mutex;
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;
    use tokio::sync::mpsc;
    use zinfer::model::arch::{HaltMode, SpecMode};
    use zinfer::sampling::{SamplingOverrides, SamplingParams, SpecialTokenIds};
    use zinfer::scheduler::batcher::{BatcherConfig, BatcherHandle, GenEvent, GenRequest, GenResult, hit_answer_periodic_loop, hit_cross_turn_think_copy, hit_periodic_loop, hit_think_stagnation};

    const REPLY: &str = "Zinfer streams tokens quickly";

    fn reply_ids() -> Vec<u32> {
        common::encode(REPLY)
    }

    fn im_end() -> u32 {
        common::tokenizer().token_to_id("<|im_end|>").unwrap()
    }

    fn spawn(max_tokens: usize, wrong_every: usize, prefix_supported: bool) -> (BatcherHandle, Arc<Mutex<MockLog>>) {
        let (mut runner, log) = MockRunner::new(&reply_ids(), im_end(), max_tokens, 4);
        runner.wrong_every = wrong_every;
        runner.prefix_supported = prefix_supported;
        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops: HashSet<u32> = [im_end()].into_iter().collect();
        let h = BatcherHandle::spawn(move || Ok(runner), BatcherConfig { prefill_chunk: 64, seed: Some(1) }, tok, specials, stops, None)
            .unwrap();
        (h, log)
    }

    fn greedy() -> SamplingParams {
        let o = SamplingOverrides { temperature: Some(0.0), ..Default::default() };
        SamplingParams::from_env_defaults(&o, &[("ZINFER_DEFAULT_DRY_MULTIPLIER", "0.35")])
    }

    fn request(prompt: Vec<u32>, spec: SpecMode, loops: usize, max_new: usize) -> (GenRequest, mpsc::UnboundedReceiver<GenEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let req = GenRequest {
            prompt_ids: prompt,
            mm: None,
            prefix_anchor: None,
            starts_in_think: false,
            num_loops: loops,
            halt_mode: HaltMode::Off,
            tau_p1: zinfer::model::workspace::TAU_P1,
            tau_p2: zinfer::model::workspace::TAU_P2,
            loop_cd_omega: None,
            phase_latch_warmup: zinfer::model::arch::PHASE_LATCH_WARMUP,
            phase_latch_hard: zinfer::model::arch::PHASE_LATCH_HARD,
            spec_mode: spec,
            max_new_tokens: max_new,
            params: greedy(),
            tool_matcher: None,
            collect_latent_scratchpad: false,
            injected_latent_vectors: None,
            events: tx,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        (req, rx)
    }

    fn wait(mut rx: mpsc::UnboundedReceiver<GenEvent>) -> (Vec<u32>, GenResult) {
        let mut streamed = Vec::new();
        loop {
            match rx.blocking_recv().expect("worker dropped the request") {
                GenEvent::Token(t) => streamed.push(t),
                GenEvent::Done(r) => return (streamed, *r),
                GenEvent::Error(e) => panic!("generation failed: {e}"),
            }
        }
    }

    fn prompt(n: usize, salt: u32) -> Vec<u32> {
        (0..n as u32).map(|i| 1000 + (i * 13 + salt) % 5000).collect()
    }

    fn expected() -> Vec<u32> {
        let mut v = reply_ids();
        v.push(im_end());
        v
    }

    #[test]
    fn plain_and_speculative_decoding_emit_identical_tokens() {
        for (spec, wrong_every, prefixes) in [
            (SpecMode::Off, 0, true),
            (SpecMode::Mtp, 0, true),
            (SpecMode::Mtp, 3, true),
            (SpecMode::Mtp, 1, true),
            (SpecMode::Mtp, 3, false),
            (SpecMode::Amtp, 0, true),
            (SpecMode::Amtp, 3, true),
            (SpecMode::Amtp, 1, true),
            (SpecMode::LoopMax, 0, true),
        ] {
            let (h, log) = spawn(64, wrong_every, prefixes);
            let (req, rx) = request(prompt(90, 1), spec, 3, 64);
            h.submit(req).unwrap();
            let (streamed, res) = wait(rx);
            assert_eq!(streamed, expected(), "{spec:?}/{wrong_every}: wrong token stream");
            assert_eq!(res.generated_ids, expected());
            assert_eq!(res.text, REPLY);
            assert!(!res.hit_max_tokens);
            assert_eq!(res.spec_mode, spec.as_str());
            let log = log.lock();
            if spec != SpecMode::Off && wrong_every != 1 {
                assert!(res.spec_accepted > 0, "{spec:?}: no draft was accepted");
                assert!(res.mean_accepted() > 1.0);
            }
            if spec == SpecMode::Mtp && prefixes {
                assert_eq!(log.restores, 0, "no snapshot/rerun on the exact prefix path");
                if wrong_every == 1 {
                    assert_eq!(res.spec_accepted, 0);
                    assert!(!log.prefix_restores.is_empty());
                    assert!(log.prefix_restores.iter().all(|&n| n == 0));
                } else if wrong_every == 3 {
                    assert!(log.prefix_restores.iter().any(|&n| n > 0));
                }
            } else if !prefixes {
                // Non-causal verification must still match ordinary decoding.
                // The mock deliberately changes earlier logits in multi-row forwards.
                assert!(log.prefix_restores.is_empty());
            }
            if spec == SpecMode::LoopMax {
                assert!(log.loops_seen.contains(&1) && log.loops_seen.contains(&3), "LoopMax drafts at R=1 and verifies at R=3");
            }
        }
    }

    #[test]
    fn concurrent_requests_share_forwards_and_reuse_the_radix_prefix() {
        let (h, log) = spawn(64, 0, true);
        let rxs: Vec<_> = (0..4)
            .map(|i| {
                let (req, rx) = request(prompt(40 + i * 7, i as u32), SpecMode::Off, 1 + (i % 2), 64);
                h.submit(req).unwrap();
                rx
            })
            .collect();
        for rx in rxs {
            let (_, res) = wait(rx);
            assert_eq!(res.generated_ids, expected());
        }
        assert!(log.lock().max_seqs_in_forward >= 2, "requests were never batched together");
        assert!(log.lock().max_batch_tokens <= 64);

        // A follow-up turn extending an 80-token prompt restores its page-aligned radix checkpoint.
        let p = prompt(80, 9);
        let (req, rx) = request(p.clone(), SpecMode::Off, 3, 64);
        h.submit(req).unwrap();
        assert_eq!(wait(rx).1.cached_tokens, 0);
        let mut turn2 = p;
        turn2.extend(prompt(12, 77));
        let (req, rx) = request(turn2, SpecMode::Off, 3, 64);
        h.submit(req).unwrap();
        let (_, res) = wait(rx);
        assert_eq!(res.cached_tokens, 80, "expected a radix hit");
        assert_eq!(res.generated_ids, expected());
        let stats = tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(h.stats());
        assert!(stats["pool"]["radix"]["prefix_matches"].as_u64().unwrap() >= 1);
    }

    #[test]
    fn max_tokens_cancellation_and_bad_prompts() {
        let (h, _) = spawn(32, 0, true);
        let (req, rx) = request(prompt(20, 2), SpecMode::Off, 1, 2);
        h.submit(req).unwrap();
        let (_, res) = wait(rx);
        assert_eq!(res.completion_tokens, 2);
        assert!(res.hit_max_tokens);

        let (req, rx) = request(prompt(20, 3), SpecMode::Off, 1, 64);
        req.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        h.submit(req).unwrap();
        let (streamed, res) = wait(rx);
        assert!(streamed.is_empty() && res.completion_tokens == 0);

        let (req, mut rx) = request(Vec::new(), SpecMode::Off, 1, 4);
        h.submit(req).unwrap();
        assert!(matches!(rx.blocking_recv(), Some(GenEvent::Error(_))));
    }

    #[test]
    fn periodic_loop_breaker() {
        let pat: Vec<u32> = (0..16).collect();
        let g: Vec<u32> = pat.iter().cycle().take(48).copied().collect();
        assert!(hit_periodic_loop(&g));
        let mut h = g.clone();
        h[40] = 99;
        assert!(!hit_periodic_loop(&h));
    }

    #[test]
    fn mission22_answer_periodic_loop_preserves_door_mazes_and_catches_runaway() {
        // 1. Realistic 200-step `door_mazes` JSON array containing repeated `[0.25, 0.0], ` tuples
        //    across corridor runs (up to 35 consecutive identical tuples) + turns.
        let mut maze_json = String::from("[");
        let segments: &[(&str, usize)] = &[
            ("[0.25, 0.0]", 35),
            ("[0.0, 0.25]", 25),
            ("[0.25, 0.0]", 30),
            ("[-0.25, 0.0]", 20),
            ("[0.0, -0.25]", 25),
            ("[0.25, 0.0]", 35),
            ("[0.0, 0.25]", 30),
        ];
        assert_eq!(segments.iter().map(|(_, c)| *c).sum::<usize>(), 200);
        let mut step_idx = 0usize;
        for &(tuple_s, count) in segments {
            for _ in 0..count {
                if step_idx > 0 {
                    maze_json.push_str(", ");
                }
                maze_json.push_str(tuple_s);
                step_idx += 1;
            }
        }
        maze_json.push(']');

        let maze_ids = common::encode(&maze_json);
        // Confirm the old 48-token `hit_periodic_loop` WOULD have aborted this JSON mid-stream,
        // while `hit_answer_periodic_loop` NEVER false-triggers on any prefix.
        let mut old_would_abort = false;
        for prefix_len in 1..=maze_ids.len() {
            if hit_periodic_loop(&maze_ids[..prefix_len]) {
                old_would_abort = true;
            }
            assert!(
                !hit_answer_periodic_loop(&maze_ids[..prefix_len]),
                "door_mazes 200-step JSON must not trigger answer periodic loop at len={prefix_len}"
            );
        }
        assert!(old_would_abort, "expected legacy hit_periodic_loop to false-fire on repeated [0.25, 0.0], tuples");

        // Pure repeated `[0.25, 0.0], ` 8-token unit up to 60 tuples (480 tokens < 512) must NOT fire.
        let tuple_pat: Vec<u32> = (100..108).collect();
        let short_array: Vec<u32> = tuple_pat.iter().cycle().take(480).copied().collect();
        assert!(!hit_answer_periodic_loop(&short_array));
        assert!(hit_periodic_loop(&short_array[..48]));

        // 2. End-to-end BatcherHandle test on the 200-step `door_mazes` JSON array: completes cleanly
        //    with `hit_hard_loop == false` and intact closing bracket `]`.
        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops: HashSet<u32> = [im_end()].into_iter().collect();
        let (runner_ok, _) = MockRunner::new(&maze_ids, im_end(), 4096, 4);
        let h_ok = BatcherHandle::spawn(
            move || Ok(runner_ok),
            BatcherConfig { prefill_chunk: 64, seed: Some(1) },
            tok.clone(),
            specials.clone(),
            stops.clone(),
            None,
        )
        .unwrap();
        let (req_ok, rx_ok) = request(prompt(16, 1), SpecMode::Off, 1, maze_ids.len() + 64);
        h_ok.submit(req_ok).unwrap();
        let (_, res_ok) = wait(rx_ok);
        assert!(!res_ok.hit_hard_loop, "legitimate 200-step door_mazes JSON must set hit_hard_loop=false");
        assert!(!res_ok.hit_max_tokens);
        assert_eq!(res_ok.text, maze_json);

        // 3. 1024-token runaway periodic loops across short (p=8), medium (p=32), and long (p=256)
        //    periods MUST all be caught by `hit_answer_periodic_loop`.
        for p in [8usize, 32, 256] {
            let pat: Vec<u32> = (500..500 + p as u32).collect();
            let runaway: Vec<u32> = pat.iter().cycle().take(1024).copied().collect();
            assert!(
                hit_answer_periodic_loop(&runaway),
                "1024-token runaway loop (p={p}) must be caught"
            );
        }

        // 4. End-to-end BatcherHandle test on a 1024-token runaway loop: hard-stopped early with
        //    explicit `hit_hard_loop == true` and `hit_max_tokens == false`.
        let runaway_ids: Vec<u32> = tuple_pat.iter().cycle().take(1024).copied().collect();
        let (runner_bad, _) = MockRunner::new(&runaway_ids, im_end(), 4096, 4);
        let h_bad = BatcherHandle::spawn(
            move || Ok(runner_bad),
            BatcherConfig { prefill_chunk: 64, seed: Some(1) },
            tok,
            specials,
            stops,
            None,
        )
        .unwrap();
        let (req_bad, rx_bad) = request(prompt(16, 2), SpecMode::Off, 1, 2048);
        h_bad.submit(req_bad).unwrap();
        let (_, res_bad) = wait(rx_bad);
        assert!(res_bad.hit_hard_loop, "1024-token runaway loop must set hit_hard_loop=true");
        assert!(!res_bad.hit_max_tokens);
        assert_eq!(res_bad.completion_tokens, 512, "runaway p=8 loop should halt at 512-token span");
    }

    #[test]
    fn no_spec_prefixes_uses_batched_verify_with_snapshot_replay() {
        for wrong_every in [0usize, 3, 1] {
            let (mut runner, log) = MockRunner::new(&reply_ids(), im_end(), 64, 4);
            runner.wrong_every = wrong_every;
            runner.prefix_supported = false;
            runner.batched_spec_supported = Some(true);
            let tok = common::tokenizer();
            let specials = SpecialTokenIds::from_tokenizer(&tok);
            let stops: HashSet<u32> = [im_end()].into_iter().collect();
            let h = BatcherHandle::spawn(move || Ok(runner), BatcherConfig { prefill_chunk: 64, seed: Some(1) }, tok, specials, stops, None)
                .unwrap();
            let (req, rx) = request(prompt(64, 5), SpecMode::Mtp, 1, 64);
            h.submit(req).unwrap();
            let (streamed, res) = wait(rx);
            assert_eq!(streamed, expected(), "wrong_every={wrong_every}: token stream mismatch");
            assert_eq!(res.generated_ids, expected());
            let log = log.lock();
            assert!(log.prefix_restores.is_empty(), "must not call restore_prefix when spec_prefixes=false");
            if wrong_every == 0 {
                assert!(log.restores <= 1, "full accepts must skip snapshot restore/replay (except EOS page boundary)");
                assert!(res.spec_accepted > 0);
            } else {
                assert!(log.restores > 0, "rejections must restore snapshot and replay accepted prefix");
            }
        }
    }

    #[test]
    fn kv_pressure_defers_and_preempts_without_errors() {
        // 4 slots, 1024-token prompts not needed: use a tight 64-block (1024-tok) pool and 4x 300-tok prompts
        // so all 4 streams cannot simultaneously fit (4 * 20 blocks = 80 > 64) and must defer / preempt cleanly.
        for spec in [SpecMode::Off, SpecMode::Mtp] {
            let (mut runner, _) = MockRunner::new(&reply_ids(), im_end(), 128, 4);
            runner.kv_blocks = 64;
            let tok = common::tokenizer();
            let specials = SpecialTokenIds::from_tokenizer(&tok);
            let stops: HashSet<u32> = [im_end()].into_iter().collect();
            let h = BatcherHandle::spawn(move || Ok(runner), BatcherConfig { prefill_chunk: 64, seed: Some(7) }, tok, specials, stops, None)
                .unwrap();
            let rxs: Vec<_> = (0..4)
                .map(|i| {
                    let (req, rx) = request(prompt(300, i as u32 + 10), spec, 1, 64);
                    h.submit(req).unwrap();
                    rx
                })
                .collect();
            for (i, rx) in rxs.into_iter().enumerate() {
                let (streamed, res) = wait(rx);
                assert_eq!(streamed, expected(), "{spec:?} req {i}: wrong streamed tokens under KV pressure");
                assert_eq!(res.generated_ids, expected(), "{spec:?} req {i}: wrong final tokens");
                assert_eq!(res.prompt_tokens, 300);
            }
        }
    }

    #[test]
    fn mid_decode_preemption_resumes_exact_continuation() {
        // Two concurrent requests whose prompts fit together (2 * 30 = 60 blocks <= 64),
        // then decoding pushes total > 64 blocks so one MUST preempt mid-decode and resume identically.
        let long_reply: Vec<u32> = (0..80u32).map(|i| 500 + i).collect();
        let end = im_end();
        let mut want = long_reply.clone();
        want.push(end);
        for spec in [SpecMode::Off, SpecMode::Mtp] {
            let (mut runner, _) = MockRunner::new(&long_reply, end, 128, 2);
            runner.kv_blocks = 64;
            let tok = common::tokenizer();
            let specials = SpecialTokenIds::from_tokenizer(&tok);
            let stops: HashSet<u32> = [end].into_iter().collect();
            let h = BatcherHandle::spawn(move || Ok(runner), BatcherConfig { prefill_chunk: 128, seed: Some(11) }, tok, specials, stops, None)
                .unwrap();
            let (r1, rx1) = request(prompt(460, 1), spec, 1, 128);
            let (r2, rx2) = request(prompt(460, 2), spec, 1, 128);
            h.submit(r1).unwrap();
            h.submit(r2).unwrap();
            let (s1, res1) = wait(rx1);
            let (s2, res2) = wait(rx2);
            assert_eq!(s1, want, "{spec:?} req1 stream mismatch after mid-decode preemption");
            assert_eq!(s2, want, "{spec:?} req2 stream mismatch after mid-decode preemption");
            assert_eq!(res1.generated_ids, want);
            assert_eq!(res2.generated_ids, want);
            let stats = tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(h.stats());
            assert!(stats["total_preemptions"].as_u64().unwrap() >= 1, "{spec:?}: expected at least 1 preemption");
        }
    }

    #[test]
    fn agent_loop_rolling_mtp_and_anchor_cache_hit_rate() {
        // Simulate an 8-turn agent loop under MTP where every assistant turn ends at a non-multiple-of-16
        // length, followed by a fresh branched sub-query sharing only the system+tools anchor.
        let reply: Vec<u32> = (0..37u32).map(|i| 600 + i).collect(); // 38 tokens with im_end (not % 16)
        let end = im_end();
        let (mut runner, _) = MockRunner::new(&reply, end, 256, 2);
        runner.kv_blocks = 512;
        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops: HashSet<u32> = [end].into_iter().collect();
        let h = BatcherHandle::spawn(move || Ok(runner), BatcherConfig { prefill_chunk: 128, seed: Some(13) }, tok, specials, stops, None)
            .unwrap();

        let sys_prefix = prompt(160, 1); // 10 full pages = system+tools anchor
        let anchor = Some(160usize);
        let mut conv = sys_prefix.clone();
        conv.extend(prompt(23, 2)); // Turn 1 user prompt (non-aligned)

        let mut total_prompt = 0usize;
        let mut total_cached = 0usize;
        for turn in 0..8usize {
            let (mut req, rx) = request(conv.clone(), SpecMode::Mtp, 1, 64);
            req.prefix_anchor = anchor;
            h.submit(req).unwrap();
            let (_streamed, res) = wait(rx);
            assert_eq!(res.generated_ids.len(), 38);
            if turn > 0 {
                let bs = zinfer::scheduler::radix::BLOCK_SIZE;
                let prev_aligned = (conv.len().saturating_sub(19) / bs) * bs;
                assert_eq!(
                    res.cached_tokens, prev_aligned,
                    "turn {turn}: expected full previous assistant turn cached up to page boundary"
                );
                total_prompt += res.prompt_tokens;
                total_cached += res.cached_tokens;
            }
            // Append assistant reply + 19-token tool result (non-aligned) for next turn.
            conv.extend_from_slice(&res.generated_ids);
            conv.extend(prompt(19, 100 + turn as u32));
        }
        let hit_rate = total_cached as f64 / total_prompt as f64;
        assert!(hit_rate > 0.90, "expected >90% multi-turn cache hit rate, got {:.2}%", hit_rate * 100.0);

        // Fresh sub-query sharing ONLY the 160-token system+tools anchor must still hit all 160 tokens!
        let mut branch = sys_prefix.clone();
        branch.extend(prompt(27, 999));
        let (mut breq, brx) = request(branch, SpecMode::Mtp, 1, 64);
        breq.prefix_anchor = anchor;
        h.submit(breq).unwrap();
        let (_bs, bres) = wait(brx);
        assert_eq!(bres.cached_tokens, 160, "system+tools anchor must survive rolling decode turns");
    }

    #[test]
    fn think_stagnation_and_cross_turn_copy_detectors() {
        let diverse: Vec<u32> = (0..2048u32).map(|i| 100 + i).collect();
        assert!(!hit_think_stagnation(&diverse));

        // Structured Lean 4 / code boilerplate with repeating 4-gram prefixes but distinct 8-grams must NOT trigger.
        let mut lean_like = Vec::with_capacity(2048);
        for step in 0..256u32 {
            lean_like.extend_from_slice(&[700, 701, 702, 703, 10_000 + step, 704, 705, 20_000 + step]);
        }
        assert!(!hit_think_stagnation(&lean_like));

        // Single-window echo (only the last 512 tokens repeat a prior block) must NOT trigger; needs 2 consecutive windows.
        let mut single_win_echo: Vec<u32> = (0..1536u32).map(|i| 100 + i).collect();
        single_win_echo.extend_from_slice(&single_win_echo[512..1024].to_vec());
        assert_eq!(single_win_echo.len(), 2048);
        assert!(!hit_think_stagnation(&single_win_echo));

        // Sustained degenerate loop across two consecutive 512-token windows MUST trigger.
        let phrase: Vec<u32> = (500..540u32).collect();
        let mut stag2: Vec<u32> = (0..900u32).map(|i| 300 + i).collect();
        while stag2.len() < 2048 {
            stag2.extend_from_slice(&phrase);
        }
        stag2.truncate(2048);
        assert!(hit_think_stagnation(&stag2));

        // Cross-turn copy: short 160-token quote (e.g. compiler traceback) must NOT trigger; >=512-token verbatim copy MUST.
        let prompt_hist: Vec<u32> = (1000..2200u32).collect();
        let short_quote: Vec<u32> = (1100..1260u32).collect();
        let mut h_short = prompt_hist.clone();
        h_short.extend_from_slice(&short_quote);
        assert!(!hit_cross_turn_think_copy(&h_short, &short_quote));

        let copied_512: Vec<u32> = (1200..1712u32).collect();
        let mut h_copy = prompt_hist.clone();
        h_copy.extend_from_slice(&copied_512);
        assert!(hit_cross_turn_think_copy(&h_copy, &copied_512));

        let novel_512: Vec<u32> = (5000..5512u32).collect();
        let mut h_novel = prompt_hist;
        h_novel.extend_from_slice(&novel_512);
        assert!(!hit_cross_turn_think_copy(&h_novel, &novel_512));
    }

    #[test]
    fn graceful_thinking_budget_closes_at_sentence_boundary() {
        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let te = specials.think_end.unwrap();
        let end = im_end();
        let body = common::encode("alpha beta gamma delta epsilon. Zeta eta theta");
        assert!(body.len() >= 8);
        let period_pos = body.iter().position(|&id| tok.decode(&[id], false).is_ok_and(|s| s.contains('.'))).unwrap();
        let (runner, _) = MockRunner::new(&body, end, 128, 2);
        let stops: HashSet<u32> = [end].into_iter().collect();
        let h = BatcherHandle::spawn(move || Ok(runner), BatcherConfig { prefill_chunk: 64, seed: Some(7) }, tok, specials, stops.clone(), None)
            .unwrap();
        let (mut req, rx) = request(prompt(32, 9), SpecMode::Off, 1, 32);
        req.starts_in_think = true;
        req.params.thinking_budget = 2; // triggers before period, closes right at period instead of mid-clause
        h.submit(req).unwrap();
        let (_streamed, res) = wait(rx);
        assert!(res.think_budget_hit);
        let te_idx = res.generated_ids.iter().position(|&t| t == te).expect("expected forced </think>");
        assert_eq!(te_idx, period_pos + 1, "expected </think> right after sentence period, got {:?}", res.generated_ids);

        // Without any sentence boundary, hard grace cap (256) must force </think>.
        let no_punct = common::encode(&"alpha beta ".repeat(180));
        let (runner2, _) = MockRunner::new(&no_punct, end, 512, 2);
        let h2 = BatcherHandle::spawn(
            move || Ok(runner2),
            BatcherConfig { prefill_chunk: 64, seed: Some(8) },
            common::tokenizer(),
            SpecialTokenIds::from_tokenizer(&common::tokenizer()),
            stops,
            None,
        )
        .unwrap();
        let (mut req2, rx2) = request(prompt(32, 10), SpecMode::Off, 1, 320);
        req2.starts_in_think = true;
        req2.params.thinking_budget = 4;
        h2.submit(req2).unwrap();
        let (_s2, res2) = wait(rx2);
        assert!(res2.think_budget_hit);
        let te_idx2 = res2.generated_ids.iter().position(|&t| t == te).expect("expected forced </think> at grace cap");
        assert!(te_idx2 > 4 && te_idx2 <= 265, "expected close within 256-tok grace cap, got {te_idx2}");
    }

    #[test]
    fn ncm_halt_hysteresis_boundary_grace_observe_only_and_radix_cache() {
        use anyhow::Result;
        use serde_json::Value;
        use zinfer::model::wsp::WspState;
        use zinfer::scheduler::batcher::{
            ConfidenceStats, ForwardOut, LogitsSource, ModelRunner, MtpSeq, NcmStepTelemetry,
            RowRequest, RowResult, StepOptions, StepSeq,
        };
        use zinfer::scheduler::pool::PoolBackend;
        use zinfer::scheduler::radix::CkptBackend;

        struct SchedNcmMock {
            inner: MockRunner,
            p_halts: Vec<f32>,
            step: usize,
        }
        impl CkptBackend for SchedNcmMock {
            fn save_to_gpu(&mut self, g: usize, s: usize) -> Result<()> { self.inner.save_to_gpu(g, s) }
            fn save_prefix_to_gpu(&mut self, g: usize, s: usize, p: usize) -> Result<()> { self.inner.save_prefix_to_gpu(g, s, p) }
            fn demote_gpu_to_cpu(&mut self, g: usize, c: usize) -> Result<()> { self.inner.demote_gpu_to_cpu(g, c) }
            fn restore_from_gpu(&mut self, g: usize, s: usize) -> Result<()> { self.inner.restore_from_gpu(g, s) }
            fn restore_from_cpu(&mut self, c: usize, s: usize) -> Result<()> { self.inner.restore_from_cpu(c, s) }
            fn promote_from_seq(&mut self, s: usize, g: usize) -> Result<()> { self.inner.promote_from_seq(s, g) }
        }
        impl PoolBackend for SchedNcmMock {
            fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> { self.inner.set_block_table(slot, start, blocks) }
            fn zero_recurrent(&mut self, slot: usize) -> Result<()> { self.inner.zero_recurrent(slot) }
        }
        impl ModelRunner for SchedNcmMock {
            fn max_seqs(&self) -> usize { self.inner.max_seqs() }
            fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
            fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
            fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
            fn vocab_size(&self) -> usize { self.inner.vocab_size() }
            fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
            fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
            fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
            fn max_loops(&self) -> usize { self.inner.max_loops() }
            fn default_loops(&self) -> usize { self.inner.default_loops() }
            fn has_mtp(&self) -> bool { self.inner.has_mtp() }
            fn has_ncm(&self) -> bool { true }
            fn can_snapshot(&self) -> bool { self.inner.can_snapshot() }
            fn reset_ncm_slot(&mut self, _slot: usize) -> Result<()> { Ok(()) }
            fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> { self.inner.forward(seqs, opts) }
            fn forward_soft(&mut self, seqs: &[StepSeq<'_>], soft: &[Option<&[(u32, f32)]>], opts: &StepOptions) -> Result<ForwardOut> {
                self.inner.forward_soft(seqs, soft, opts)
            }
            fn forward_soft_ncm(&mut self, seqs: &[StepSeq<'_>], soft: &[Option<&[(u32, f32)]>], ncm_inject: &[bool], opts: &StepOptions) -> Result<ForwardOut> {
                self.inner.forward_soft_ncm(seqs, soft, ncm_inject, opts)
            }
            fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
                self.inner.process_logits(src, reqs)
            }
            fn process_logits_with_ncm_telemetry(
                &mut self,
                src: LogitsSource,
                reqs: &[RowRequest<'_>],
                ncm_slots: &[Option<usize>],
            ) -> Result<Vec<(RowResult, Option<ConfidenceStats>, Option<NcmStepTelemetry>)>> {
                let base = self.inner.process_logits_with_confidence(src, reqs)?;
                let mut out = Vec::with_capacity(base.len());
                for ((r, c), slot_opt) in base.into_iter().zip(ncm_slots.iter()) {
                    let tel = slot_opt.map(|_| {
                        let idx = self.step.min(self.p_halts.len() - 1);
                        self.step += 1;
                        NcmStepTelemetry {
                            p_halt: self.p_halts[idx],
                            drift_energy: 0.1,
                            conv_var: 0.05,
                            surprise_energy: 0.05,
                            ebm_energy: 0.0,
                            cram_energy: 0.0,
                        }
                    });
                    out.push((r, c, tel));
                }
                Ok(out)
            }
            fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()> { self.inner.mtp_extend(seqs) }
            fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> { self.inner.mtp_step(slots, tokens, positions) }
            fn snapshot(&mut self, slot: usize) -> Result<()> { self.inner.snapshot(slot) }
            fn restore(&mut self, slot: usize) -> Result<()> { self.inner.restore(slot) }
            fn apply_wsp(&mut self, state: &WspState) -> Result<()> { self.inner.apply_wsp(state) }
            fn info(&self) -> Value { self.inner.info() }
        }

        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let te = specials.think_end.unwrap();
        let end = im_end();
        let stops: HashSet<u32> = [end].into_iter().collect();

        // 1. Observe-only mode (`ncm_halt_thresh = 1.0`): even with p_halt = 1.0 every token, NEVER halts
        //    AND crisp discrete NCM preserves multi-turn radix prefix caching.
        let body_obs = common::encode("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi");
        let (inner1, _) = MockRunner::new(&body_obs, end, 256, 4);
        let mock1 = SchedNcmMock { inner: inner1, p_halts: vec![1.0], step: 0 };
        let h1 = BatcherHandle::spawn(
            move || Ok(mock1),
            BatcherConfig { prefill_chunk: 64, seed: Some(11) },
            tok.clone(),
            specials.clone(),
            stops.clone(),
            None,
        )
        .unwrap();
        let p1 = prompt(64, 31);
        let (mut req1, rx1) = request(p1.clone(), SpecMode::Off, 1, 64);
        req1.starts_in_think = true;
        req1.params.ncm_enabled = Some(true);
        req1.params.soft_thinking = false;
        req1.params.ncm_halt_thresh = 1.0;
        req1.params.ncm_min_think_tokens = 1;
        h1.submit(req1).unwrap();
        let (_s1, res1) = wait(rx1);
        assert!(!res1.ncm_halted, "ncm_halt_thresh=1.0 must be observe-only and never halt");
        assert!(!res1.generated_ids.contains(&te), "observe-only NCM must not inject </think>");
        assert!((res1.ncm_last_p_halt - 1.0).abs() < 1e-5);
        // Turn 2 extending turn 1 prompt + generated tokens must hit radix cache (used_soft_thinking stays false).
        let mut p2 = p1;
        p2.extend_from_slice(&res1.generated_ids);
        p2.extend(prompt(12, 32));
        let (mut req1b, rx1b) = request(p2, SpecMode::Off, 1, 16);
        req1b.params.ncm_enabled = Some(true);
        req1b.params.soft_thinking = false;
        req1b.params.ncm_halt_thresh = 1.0;
        h1.submit(req1b).unwrap();
        let (_s1b, res1b) = wait(rx1b);
        assert!(res1b.cached_tokens >= 64, "discrete NCM must preserve radix caching, got cached={}", res1b.cached_tokens);

        // 1b. Pure-Latent CoT (`pure_latent = true, starts_in_think = false`): executes silent continuous
        //     NCM reasoning steps before emitting visible answer tokens, with think_tokens_used == 0.
        let (inner_pl, _) = MockRunner::new(&body_obs, end, 256, 4);
        let mock_pl = SchedNcmMock { inner: inner_pl, p_halts: vec![0.10], step: 0 };
        let h_pl = BatcherHandle::spawn(
            move || Ok(mock_pl),
            BatcherConfig { prefill_chunk: 64, seed: Some(111) },
            tok.clone(),
            specials.clone(),
            stops.clone(),
            None,
        )
        .unwrap();
        let (mut req_pl, rx_pl) = request(prompt(32, 39), SpecMode::Mtp, 1, 64);
        req_pl.starts_in_think = false;
        req_pl.params.pure_latent = true;
        req_pl.params.pure_latent_max_steps = 4;
        req_pl.params.ncm_enabled = Some(true);
        req_pl.params.ncm_halt_thresh = 1.0;
        h_pl.submit(req_pl).unwrap();
        let (streamed_pl, res_pl) = wait(rx_pl);
        assert_eq!(res_pl.think_tokens_used, 0, "pure-latent CoT must emit 0 <think> tokens");
        assert_eq!(res_pl.ncm_steps, 4, "pure-latent CoT must run configured silent NCM steps");
        assert!(res_pl.ncm_inject_steps >= 3, "pure-latent CoT must inject continuous c_hat vectors, got {}", res_pl.ncm_inject_steps);
        assert!(res_pl.ncm_halted, "pure-latent CoT must mark ncm_halted after silent phase");
        assert!(res_pl.ncm_breadth_k >= 1, "pure-latent CoT must report breadth_k >= 1");
        assert_eq!(streamed_pl.len(), res_pl.completion_tokens, "streamed tokens must match visible completion_tokens");
        assert!(res_pl.completion_tokens > 0 && res_pl.completion_tokens < body_obs.len(),
            "silent latent steps must be suppressed from visible output (got {} vs body {})",
            res_pl.completion_tokens, body_obs.len());

        // 1c. Pure-Latent CoT (`pure_latent = true, starts_in_think = true`): runs silent continuous
        //     NCM steps inside `<think>\n`, silently feeds `</think>` on step `pure_latent_max_steps`
        //     without emitting it, and emits visible answer tokens with `think_tokens_used == 0`.
        let (inner_pl2, _log_pl2) = MockRunner::new(&body_obs, end, 256, 4);
        let mock_pl2 = SchedNcmMock { inner: inner_pl2, p_halts: vec![0.10], step: 0 };
        let h_pl2 = BatcherHandle::spawn(
            move || Ok(mock_pl2),
            BatcherConfig { prefill_chunk: 64, seed: Some(112) },
            tok.clone(),
            specials.clone(),
            stops.clone(),
            None,
        )
        .unwrap();
        assert!(h_pl2.has_ncm, "BatcherHandle must expose has_ncm=true when runner has NCM");
        let (mut req_pl2, rx_pl2) = request(prompt(32, 41), SpecMode::Mtp, 1, 64);
        req_pl2.starts_in_think = true;
        req_pl2.params.pure_latent = true;
        req_pl2.params.pure_latent_max_steps = 4;
        req_pl2.params.ncm_enabled = Some(true);
        req_pl2.params.ncm_halt_thresh = 1.0;
        h_pl2.submit(req_pl2).unwrap();
        let (streamed_pl2, res_pl2) = wait(rx_pl2);
        assert_eq!(res_pl2.think_tokens_used, 0, "starts_in_think pure-latent CoT must emit 0 <think> tokens");
        assert_eq!(res_pl2.ncm_steps, 4, "starts_in_think pure-latent CoT must run configured silent NCM steps");
        assert!(res_pl2.ncm_halted, "starts_in_think pure-latent CoT must mark ncm_halted");
        assert_eq!(streamed_pl2.len(), res_pl2.completion_tokens);
        let te = specials.think_end.expect("tokenizer must define </think>");
        assert!(!streamed_pl2.contains(&te), "silent closing </think> must not leak into visible output");
        assert_eq!(
            res_pl2.completion_tokens,
            body_obs.len() + 1,
            "silent closing </think> must reset into full visible answer (body + im_end) with zero swallowed tokens (got {} vs body+1 {})",
            res_pl2.completion_tokens,
            body_obs.len() + 1
        );

        // 1d. Pure-Latent CoT `<think>` leak guard: even if the model peaks on `<think>` right after
        //     silent NCM steps close with `</think>`, `plan_row` bans `think_start` (`+INF`) so
        //     `think_tokens_used == 0` and `<think>` never leaks into visible output.
        let ts = specials.think_start.expect("tokenizer must define <think>");
        let leak_body = vec![ts, 101, 102, 103];
        let (inner_pl3, _) = MockRunner::new(&leak_body, end, 256, 4);
        let mock_pl3 = SchedNcmMock { inner: inner_pl3, p_halts: vec![0.10], step: 0 };
        let h_pl3 = BatcherHandle::spawn(
            move || Ok(mock_pl3),
            BatcherConfig { prefill_chunk: 64, seed: Some(113) },
            tok.clone(),
            specials.clone(),
            stops.clone(),
            None,
        )
        .unwrap();
        let (mut req_pl3, rx_pl3) = request(prompt(32, 42), SpecMode::Mtp, 1, 8);
        req_pl3.starts_in_think = true;
        req_pl3.params.pure_latent = true;
        req_pl3.params.pure_latent_max_steps = 4;
        req_pl3.params.ncm_enabled = Some(true);
        req_pl3.params.ncm_halt_thresh = 1.0;
        h_pl3.submit(req_pl3).unwrap();
        let (streamed_pl3, res_pl3) = wait(rx_pl3);
        assert_eq!(res_pl3.completion_tokens, 8, "visible answer should continue after suppressing <think>");
        assert_eq!(res_pl3.think_tokens_used, 0, "pure-latent CoT must ban <think> leaks so think_tokens_used == 0");
        assert!(!streamed_pl3.contains(&ts), "pure-latent CoT must never emit <think> token {ts} into visible output");

        // 2. Hysteresis streak reset: 7 tokens >= thresh, 1 token < thresh, 7 tokens >= thresh, 1 token < thresh -> NEVER halts.
        let mut p_broken = vec![0.95; 7];
        p_broken.push(0.20);
        p_broken.extend(std::iter::repeat_n(0.95, 7));
        p_broken.push(0.20);
        let (inner2, _) = MockRunner::new(&body_obs, end, 256, 4);
        let mock2 = SchedNcmMock { inner: inner2, p_halts: p_broken, step: 0 };
        let h2 = BatcherHandle::spawn(
            move || Ok(mock2),
            BatcherConfig { prefill_chunk: 64, seed: Some(12) },
            tok.clone(),
            specials.clone(),
            stops.clone(),
            None,
        )
        .unwrap();
        let (mut req2, rx2) = request(prompt(32, 33), SpecMode::Off, 1, 64);
        req2.starts_in_think = true;
        req2.params.ncm_enabled = Some(true);
        req2.params.ncm_halt_thresh = 0.75;
        req2.params.ncm_min_think_tokens = 2;
        h2.submit(req2).unwrap();
        let (_s2, res2) = wait(rx2);
        assert!(!res2.ncm_halted, "interrupted <8 streak must reset and never halt");

        // 3. >=8 consecutive tokens >= thresh after a reset waits for `;` clause boundary instead of mid-clause amputation.
        let body_semi = common::encode("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen; nineteen twenty");
        let semi_pos = body_semi.iter().position(|&id| tok.decode(&[id], false).is_ok_and(|s| s.contains(';'))).unwrap();
        assert!(semi_pos >= 16, "expected semicolon after streak completes, got {semi_pos}");
        let mut p_streak = vec![0.95; 7];
        p_streak.push(0.10); // resets streak at step 7
        p_streak.extend(std::iter::repeat_n(0.95, 32)); // reaches 8 consecutive at step 15 -> waits for `;`
        let (inner3, _) = MockRunner::new(&body_semi, end, 256, 4);
        let mock3 = SchedNcmMock { inner: inner3, p_halts: p_streak, step: 0 };
        let h3 = BatcherHandle::spawn(
            move || Ok(mock3),
            BatcherConfig { prefill_chunk: 64, seed: Some(13) },
            tok.clone(),
            specials.clone(),
            stops.clone(),
            None,
        )
        .unwrap();
        let (mut req3, rx3) = request(prompt(32, 34), SpecMode::Off, 1, 64);
        req3.starts_in_think = true;
        req3.params.ncm_enabled = Some(true);
        req3.params.ncm_halt_thresh = 0.75;
        req3.params.ncm_min_think_tokens = 2;
        h3.submit(req3).unwrap();
        let (_s3, res3) = wait(rx3);
        assert!(res3.ncm_halted, "expected NCM halt after >=8 consecutive tokens + `;` boundary");
        assert!(!res3.think_budget_hit);
        let te_idx3 = res3.generated_ids.iter().position(|&t| t == te).expect("expected forced </think>");
        assert_eq!(te_idx3, semi_pos + 1, "expected </think> right after `;` clause boundary");

        // 4. Without any clean boundary, NCM grace cap (+64 tokens after streak completion) forces </think>.
        let no_punct_text = (0..120).map(|i| format!("word{i}")).collect::<Vec<_>>().join(" ");
        let no_punct = common::encode(&no_punct_text);
        let (inner4, _) = MockRunner::new(&no_punct, end, 256, 4);
        let mock4 = SchedNcmMock { inner: inner4, p_halts: vec![0.95], step: 0 };
        let h4 = BatcherHandle::spawn(
            move || Ok(mock4),
            BatcherConfig { prefill_chunk: 64, seed: Some(14) },
            tok,
            specials,
            stops,
            None,
        )
        .unwrap();
        let (mut req4, rx4) = request(prompt(32, 35), SpecMode::Off, 1, 128);
        req4.starts_in_think = true;
        req4.params.ncm_enabled = Some(true);
        req4.params.ncm_halt_thresh = 0.75;
        req4.params.ncm_min_think_tokens = 2;
        h4.submit(req4).unwrap();
        let (_s4, res4) = wait(rx4);
        assert!(res4.ncm_halted, "expected NCM halt at +64 grace cap without punctuation");
        let te_idx4 = res4.generated_ids.iter().position(|&t| t == te).expect("expected forced </think> at grace cap");
        assert_eq!(te_idx4, 8 + 64, "expected exact 8-token streak + 64-token grace cap, got {te_idx4}");
    }

    #[test]
    fn spec_decode_finishes_cleanly_at_exact_max_seq_len() {
        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let end = specials.im_end.unwrap();
        let stops: HashSet<u32> = [end].into_iter().collect();
        let body: Vec<u32> = (100..260).collect();
        let (mock, _) = MockRunner::new(&body, end, 64, 4);
        let h = BatcherHandle::spawn(
            move || Ok(mock),
            BatcherConfig { prefill_chunk: 64, seed: Some(42) },
            tok,
            specials,
            stops,
            None,
        )
        .unwrap();
        // Test every offset mod 4 near max_seq_len=64 so MTP hits seq_len in [max_seq_len-4..max_seq_len-1].
        for p_len in [16usize, 17, 18, 19] {
            let max_new = 64 - p_len;
            let (req, rx) = request(prompt(p_len, 100 + p_len as u32), SpecMode::Mtp, 1, max_new);
            h.submit(req).unwrap();
            let (_streamed, res) = wait(rx);
            assert_eq!(res.completion_tokens, max_new, "p_len={p_len} should finish exact max_new={max_new}");
            assert!(res.hit_max_tokens, "p_len={p_len} should report hit_max_tokens=true");
        }
    }

    #[test]
    fn stochastic_mtp_rejection_sampling_achieves_full_acceptance_at_temp_1() {
        use zinfer::scheduler::batcher::{
            ConfidenceStats, ForwardOut, LogitsSource, ModelRunner, MtpSeq, RowRequest, RowResult, SPEC_DRAFT, StepOptions, StepSeq,
        };
        use zinfer::scheduler::pool::PoolBackend;
        use zinfer::scheduler::radix::CkptBackend;

        // High-entropy flat 4-token distribution (each p=0.25 at temp=1.0) on BOTH target and draft.
        // Naive exact-match accepts only ~25% per draft; stochastic rejection sampling must accept 100%.
        struct FlatEntropyMock {
            inner: MockRunner,
            batched: bool,
        }
        impl CkptBackend for FlatEntropyMock {
            fn save_to_gpu(&mut self, g: usize, s: usize) -> anyhow::Result<()> { self.inner.save_to_gpu(g, s) }
            fn save_prefix_to_gpu(&mut self, g: usize, s: usize, p: usize) -> anyhow::Result<()> { self.inner.save_prefix_to_gpu(g, s, p) }
            fn demote_gpu_to_cpu(&mut self, g: usize, c: usize) -> anyhow::Result<()> { self.inner.demote_gpu_to_cpu(g, c) }
            fn restore_from_gpu(&mut self, g: usize, s: usize) -> anyhow::Result<()> { self.inner.restore_from_gpu(g, s) }
            fn restore_from_cpu(&mut self, c: usize, s: usize) -> anyhow::Result<()> { self.inner.restore_from_cpu(c, s) }
            fn promote_from_seq(&mut self, s: usize, g: usize) -> anyhow::Result<()> { self.inner.promote_from_seq(s, g) }
        }
        impl PoolBackend for FlatEntropyMock {
            fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> anyhow::Result<()> {
                self.inner.set_block_table(slot, start, blocks)
            }
            fn zero_recurrent(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.zero_recurrent(slot) }
        }
        impl ModelRunner for FlatEntropyMock {
            fn max_seqs(&self) -> usize { self.inner.max_seqs() }
            fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
            fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
            fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
            fn vocab_size(&self) -> usize { self.inner.vocab_size() }
            fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
            fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
            fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
            fn max_loops(&self) -> usize { self.inner.max_loops() }
            fn default_loops(&self) -> usize { self.inner.default_loops() }
            fn has_mtp(&self) -> bool { true }
            fn can_snapshot(&self) -> bool { true }
            fn can_restore_prefix(&self, opts: &StepOptions) -> bool { self.inner.can_restore_prefix(opts) }
            fn restore_prefix(&mut self, slot: usize, accepted: usize) -> anyhow::Result<()> { self.inner.restore_prefix(slot, accepted) }
            fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> anyhow::Result<ForwardOut> { self.inner.forward(seqs, opts) }
            fn process_logits(&mut self, _src: LogitsSource, reqs: &[RowRequest<'_>]) -> anyhow::Result<Vec<RowResult>> {
                Ok(reqs
                    .iter()
                    .map(|_| RowResult::Candidates(vec![101, 102, 103, 104], vec![2.0, 2.0, 2.0, 2.0]))
                    .collect())
            }
            fn process_logits_with_confidence(
                &mut self,
                src: LogitsSource,
                reqs: &[RowRequest<'_>],
            ) -> anyhow::Result<Vec<(RowResult, Option<ConfidenceStats>)>> {
                Ok(self.process_logits(src, reqs)?.into_iter().map(|r| (r, None)).collect())
            }
            fn process_logits_spec_ncm(
                &mut self,
                reqs: &[RowRequest<'_>],
                _ncm_spans: &[(usize, usize, usize)],
            ) -> anyhow::Result<Option<Vec<(RowResult, Option<ConfidenceStats>, Option<zinfer::scheduler::batcher::NcmStepTelemetry>)>>> {
                if !self.batched {
                    return Ok(None);
                }
                Ok(Some(self.process_logits(LogitsSource::Main, reqs)?.into_iter().map(|r| (r, None, None)).collect()))
            }
            fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> anyhow::Result<()> { self.inner.mtp_extend(seqs) }
            fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> anyhow::Result<()> {
                self.inner.mtp_step(slots, tokens, positions)
            }
            fn snapshot(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.snapshot(slot) }
            fn restore(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.restore(slot) }
            fn apply_wsp(&mut self, state: &zinfer::model::wsp::WspState) -> anyhow::Result<()> { self.inner.apply_wsp(state) }
            fn info(&self) -> serde_json::Value { self.inner.info() }
        }

        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let end = specials.im_end.unwrap();
        let stops: HashSet<u32> = [end].into_iter().collect();
        let body: Vec<u32> = (100..260).collect();
        for batched in [true, false] {
            let (inner, _) = MockRunner::new(&body, end, 256, 4);
            let mock = FlatEntropyMock { inner, batched };
            let h = BatcherHandle::spawn(
                move || Ok(mock),
                BatcherConfig { prefill_chunk: 64, seed: Some(77) },
                tok.clone(),
                specials.clone(),
                stops.clone(),
                None,
            )
            .unwrap();
            let (mut req, rx) = request(prompt(16, 50), SpecMode::Mtp, 1, 41);
            req.params.temperature = 1.0;
            req.params.top_p = 0.95;
            req.params.top_k = 20;
            req.params.dry_multiplier = 0.0;
            req.params.presence_penalty = 0.0;
            h.submit(req).unwrap();
            let (_s, res) = wait(rx);
            assert_eq!(res.completion_tokens, 41, "batched={batched}");
            // 1 prefill token + 10 steps * (1 + 3 accepted drafts) = 41 tokens => 30 accepted / 10 steps = 3.00!
            assert_eq!(res.spec_drafted, 10, "batched={batched}: expected 10 verify steps for 40 decode tokens");
            assert_eq!(
                res.spec_accepted,
                10 * SPEC_DRAFT,
                "batched={batched}: expected 100% stochastic rejection acceptance when p == q at temp=1.0"
            );
            let unique: HashSet<u32> = res.generated_ids.iter().copied().collect();
            assert_eq!(unique.len(), 4, "batched={batched}: expected all 4 flat-entropy tokens sampled, got {unique:?}");
        }
    }

    #[test]
    fn multimodal_batched_specdec_and_dflash2_fallback_keep_cuda_graphs() {
        use std::sync::{Arc, Mutex};
        use zinfer::model::mm::{MmSpan, MultimodalInputs, StepMm};
        use zinfer::scheduler::batcher::{
            ConfidenceStats, ForwardOut, LogitsSource, ModelRunner, MtpSeq, RowRequest, RowResult, SPEC_DRAFT, StepOptions, StepSeq,
        };
        use zinfer::scheduler::pool::PoolBackend;
        use zinfer::scheduler::radix::CkptBackend;

        #[derive(Default)]
        struct SpyStats {
            slot_deltas: std::collections::HashMap<usize, i32>,
            forward_mm_decode_calls: usize,
            mtp_extend_mm_calls: usize,
            mtp_extend_plain_calls: usize,
            prompt_lens: std::collections::HashMap<usize, usize>,
        }

        struct MmSpecSpyMock {
            inner: MockRunner,
            stats: Arc<Mutex<SpyStats>>,
        }
        impl CkptBackend for MmSpecSpyMock {
            fn save_to_gpu(&mut self, g: usize, s: usize) -> anyhow::Result<()> { self.inner.save_to_gpu(g, s) }
            fn save_prefix_to_gpu(&mut self, g: usize, s: usize, p: usize) -> anyhow::Result<()> { self.inner.save_prefix_to_gpu(g, s, p) }
            fn demote_gpu_to_cpu(&mut self, g: usize, c: usize) -> anyhow::Result<()> { self.inner.demote_gpu_to_cpu(g, c) }
            fn restore_from_gpu(&mut self, g: usize, s: usize) -> anyhow::Result<()> { self.inner.restore_from_gpu(g, s) }
            fn restore_from_cpu(&mut self, c: usize, s: usize) -> anyhow::Result<()> { self.inner.restore_from_cpu(c, s) }
            fn promote_from_seq(&mut self, s: usize, g: usize) -> anyhow::Result<()> { self.inner.promote_from_seq(s, g) }
        }
        impl PoolBackend for MmSpecSpyMock {
            fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> anyhow::Result<()> {
                self.inner.set_block_table(slot, start, blocks)
            }
            fn zero_recurrent(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.zero_recurrent(slot) }
        }
        impl ModelRunner for MmSpecSpyMock {
            fn max_seqs(&self) -> usize { self.inner.max_seqs() }
            fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
            fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
            fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
            fn vocab_size(&self) -> usize { self.inner.vocab_size() }
            fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
            fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
            fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
            fn max_loops(&self) -> usize { self.inner.max_loops() }
            fn default_loops(&self) -> usize { self.inner.default_loops() }
            fn has_mtp(&self) -> bool { true }
            fn can_snapshot(&self) -> bool { true }
            fn can_restore_prefix(&self, opts: &StepOptions) -> bool { self.inner.can_restore_prefix(opts) }
            fn restore_prefix(&mut self, slot: usize, accepted: usize) -> anyhow::Result<()> { self.inner.restore_prefix(slot, accepted) }
            fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> anyhow::Result<ForwardOut> {
                self.inner.forward(seqs, opts)
            }
            fn forward_mm(&mut self, seqs: &[StepSeq<'_>], mm: &[Option<StepMm<'_>>], opts: &StepOptions) -> anyhow::Result<ForwardOut> {
                let mut st = self.stats.lock().unwrap();
                for (s, m) in seqs.iter().zip(mm.iter()) {
                    if let Some(step_mm) = m {
                        assert_eq!(step_mm.pos_3d.len(), s.tokens.len());
                    }
                    if let Some(&plen) = st.prompt_lens.get(&s.slot)
                        && s.start_pos >= plen
                    {
                        st.forward_mm_decode_calls += 1;
                    }
                }
                drop(st);
                self.inner.forward(seqs, opts)
            }
            fn set_slot_rope_delta(&mut self, slot: usize, delta: i32) {
                self.stats.lock().unwrap().slot_deltas.insert(slot, delta);
            }
            fn process_logits(&mut self, _src: LogitsSource, reqs: &[RowRequest<'_>]) -> anyhow::Result<Vec<RowResult>> {
                // Identical non-degenerate 4-token stochastic target & draft distribution (p_max ~ 0.89 at T=1.0)
                // so MTP, AMTP (confidence-gated), and DFlash2-fallback all draft full SPEC_DRAFT and accept 100%.
                Ok(reqs
                    .iter()
                    .map(|_| RowResult::Candidates(vec![101, 102, 103, 104], vec![5.0, 2.5, 1.5, 0.5]))
                    .collect())
            }
            fn process_logits_with_confidence(
                &mut self,
                src: LogitsSource,
                reqs: &[RowRequest<'_>],
            ) -> anyhow::Result<Vec<(RowResult, Option<ConfidenceStats>)>> {
                Ok(self.process_logits(src, reqs)?.into_iter().map(|r| (r, None)).collect())
            }
            fn process_logits_spec_ncm(
                &mut self,
                reqs: &[RowRequest<'_>],
                _ncm_spans: &[(usize, usize, usize)],
            ) -> anyhow::Result<Option<Vec<(RowResult, Option<ConfidenceStats>, Option<zinfer::scheduler::batcher::NcmStepTelemetry>)>>> {
                Ok(Some(self.process_logits(LogitsSource::Main, reqs)?.into_iter().map(|r| (r, None, None)).collect()))
            }
            fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> anyhow::Result<()> {
                self.stats.lock().unwrap().mtp_extend_plain_calls += 1;
                self.inner.mtp_extend(seqs)
            }
            fn mtp_extend_mm(&mut self, seqs: &[MtpSeq<'_>], mm: &[Option<StepMm<'_>>]) -> anyhow::Result<()> {
                for (s, m) in seqs.iter().zip(mm.iter()) {
                    if let Some(step_mm) = m {
                        assert_eq!(step_mm.pos_3d.len(), s.next_tokens.len());
                    }
                }
                self.stats.lock().unwrap().mtp_extend_mm_calls += 1;
                self.inner.mtp_extend(seqs)
            }
            fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> anyhow::Result<()> {
                self.inner.mtp_step(slots, tokens, positions)
            }
            fn snapshot(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.snapshot(slot) }
            fn restore(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.restore(slot) }
            fn apply_wsp(&mut self, state: &zinfer::model::wsp::WspState) -> anyhow::Result<()> { self.inner.apply_wsp(state) }
            fn info(&self) -> serde_json::Value { self.inner.info() }
        }

        let make_vision_mm = |prompt_len: usize, rope_delta: i32| -> MultimodalInputs {
            let hidden = 8usize;
            let span_len = 8usize;
            let mut pos_3d = Vec::with_capacity(prompt_len);
            for i in 0..prompt_len {
                if (4..4 + span_len).contains(&i) {
                    let k = (i - 4) as i32;
                    pos_3d.push([4, 4 + k / 4, 4 + k % 4]);
                } else {
                    let p = i as i32;
                    pos_3d.push([p, p, p]);
                }
            }
            MultimodalInputs {
                hidden_size: hidden,
                pos_3d,
                rope_delta,
                spans: vec![MmSpan { tok_start: 4, len: span_len, embed_row_offset: 0 }],
                embeds_bf16: vec![0x3c00u16; span_len * hidden],
                cache_key_ids: None,
                vision_frames: 1,
                audio_chunks: 0,
            }
        };

        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let end = specials.im_end.unwrap();
        let stops: HashSet<u32> = [end].into_iter().collect();
        let body: Vec<u32> = (100..260).collect();

        // 1. Single-stream vision (rope_delta = -48) across MTP, AMTP, and DFlash2-fallback at T=1.0.
        for mode in [SpecMode::Mtp, SpecMode::Amtp, SpecMode::DFlash2] {
            let stats = Arc::new(Mutex::new(SpyStats::default()));
            stats.lock().unwrap().prompt_lens.insert(0, 20);
            let (inner, _) = MockRunner::new(&body, end, 256, 4);
            let mock = MmSpecSpyMock { inner, stats: stats.clone() };
            let h = BatcherHandle::spawn(
                move || Ok(mock),
                BatcherConfig { prefill_chunk: 64, seed: Some(1801) },
                tok.clone(),
                specials.clone(),
                stops.clone(),
                None,
            )
            .unwrap();
            let (mut req, rx) = request(prompt(20, 40), mode, 1, 21);
            req.mm = Some(Arc::new(make_vision_mm(20, -48)));
            req.params.temperature = 1.0;
            req.params.top_p = 0.95;
            req.params.top_k = 20;
            req.params.dry_multiplier = 0.0;
            req.params.presence_penalty = 0.0;
            h.submit(req).unwrap();
            let (_s, res) = wait(rx);
            assert_eq!(res.completion_tokens, 21, "mode={mode:?}");
            assert!(res.spec_drafted >= 5, "mode={mode:?}: expected active SpecDec on vision request");
            if mode == SpecMode::Amtp {
                // AMTP adaptively shortens draft length when stochastic T=1.0 sampling picks a lower-prob token,
                // while still accepting 100% of drafted tokens (completion_tokens == 1 + rounds + accepted).
                assert_eq!(
                    res.completion_tokens,
                    1 + res.spec_drafted + res.spec_accepted,
                    "mode={mode:?}: expected 0 rejections on matched target/draft distribution"
                );
                assert!(
                    res.spec_accepted >= res.spec_drafted * 2,
                    "mode={mode:?}: expected >=2.0 accepted/step on vision request (got {}/{})",
                    res.spec_accepted,
                    res.spec_drafted
                );
            } else {
                assert_eq!(
                    res.spec_accepted,
                    res.spec_drafted * SPEC_DRAFT,
                    "mode={mode:?}: expected full lossless stochastic acceptance on vision request"
                );
            }
            let st = stats.lock().unwrap();
            assert_eq!(st.slot_deltas.get(&0).copied(), Some(-48), "mode={mode:?}: slot 0 rope_delta must be -48");
            assert!(st.mtp_extend_mm_calls >= 1, "mode={mode:?}: prefill must use mtp_extend_mm");
            assert!(st.mtp_extend_plain_calls >= 4, "mode={mode:?}: decode must use CUDA-graphed mtp_extend");
            assert_eq!(st.forward_mm_decode_calls, 0, "mode={mode:?}: vision decode must NOT fall back to eager forward_mm");
        }

        // 2. Concurrent B=4 mixed batch: 2 vision (deltas -48, -32) + 2 text (delta 0) at T=1.0.
        let stats = Arc::new(Mutex::new(SpyStats::default()));
        for slot in 0..4 {
            stats.lock().unwrap().prompt_lens.insert(slot, 20);
        }
        let (inner, _) = MockRunner::new(&body, end, 256, 4);
        let mock = MmSpecSpyMock { inner, stats: stats.clone() };
        let h = BatcherHandle::spawn(
            move || Ok(mock),
            BatcherConfig { prefill_chunk: 64, seed: Some(1802) },
            tok,
            specials,
            stops,
            None,
        )
        .unwrap();
        let deltas = [Some(-48), None, Some(-32), None];
        let mut rxs = Vec::new();
        for (i, d) in deltas.into_iter().enumerate() {
            let (mut req, rx) = request(prompt(20, 60 + i as u32 * 5), SpecMode::Mtp, 1, 21);
            if let Some(delta) = d {
                req.mm = Some(Arc::new(make_vision_mm(20, delta)));
            }
            req.params.temperature = 1.0;
            req.params.top_p = 0.95;
            req.params.top_k = 20;
            req.params.dry_multiplier = 0.0;
            req.params.presence_penalty = 0.0;
            h.submit(req).unwrap();
            rxs.push(rx);
        }
        for (i, rx) in rxs.into_iter().enumerate() {
            let (_s, res) = wait(rx);
            assert_eq!(res.completion_tokens, 21, "batch item {i}");
            assert!(res.spec_accepted > 0 && res.spec_drafted > 0, "batch item {i} must accept spec tokens");
            assert_eq!(res.spec_accepted, res.spec_drafted * SPEC_DRAFT, "batch item {i}");
        }
        let st = stats.lock().unwrap();
        let seen_deltas: HashSet<i32> = st.slot_deltas.values().copied().collect();
        assert!(seen_deltas.contains(&-48) && seen_deltas.contains(&-32) && seen_deltas.contains(&0));
        assert_eq!(st.forward_mm_decode_calls, 0, "mixed B=4 decode must stay 100% CUDA-graphed");
    }

    #[test]
    fn mission26_pure_latent_bans_stray_think_end_mid_answer() {
        use zinfer::scheduler::batcher::{ForwardOut, LogitsSource, ModelRunner, MtpSeq, RowRequest, RowResult, StepOptions, StepSeq};
        use zinfer::scheduler::pool::PoolBackend;
        use zinfer::scheduler::radix::CkptBackend;

        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let ts = specials.think_start.expect("tokenizer has <think>");
        let te = specials.think_end.expect("tokenizer has </think>");
        let end = specials.im_end.expect("tokenizer has <|im_end|>");
        let stops: HashSet<u32> = [end].into_iter().collect();

        // Custom mock whose logits strongly prefer `</think>` on step 1 unless banned by penalties.
        // Without Mission #26's fix, `</think>` would leak mid-answer when `pure_latent=true` and
        // `pure_latent_active=false`.
        struct StrayThinkEndMock {
            inner: MockRunner,
            te: u32,
            ts: u32,
            answer: Vec<u32>,
            step: usize,
            saw_te_banned: Arc<AtomicBool>,
            saw_ts_banned: Arc<AtomicBool>,
        }
        impl PoolBackend for StrayThinkEndMock {
            fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> anyhow::Result<()> {
                self.inner.set_block_table(slot, start, blocks)
            }
            fn zero_recurrent(&mut self, slot: usize) -> anyhow::Result<()> {
                self.inner.zero_recurrent(slot)
            }
        }
        impl CkptBackend for StrayThinkEndMock {
            fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> anyhow::Result<()> {
                self.inner.save_to_gpu(gpu_slot, seq_slot)
            }
            fn save_prefix_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize, prefix_idx: usize) -> anyhow::Result<()> {
                self.inner.save_prefix_to_gpu(gpu_slot, seq_slot, prefix_idx)
            }
            fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> anyhow::Result<()> {
                self.inner.demote_gpu_to_cpu(gpu_slot, cpu_slot)
            }
            fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> anyhow::Result<()> {
                self.inner.restore_from_gpu(gpu_slot, seq_slot)
            }
            fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> anyhow::Result<()> {
                self.inner.restore_from_cpu(cpu_slot, seq_slot)
            }
            fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> anyhow::Result<()> {
                self.inner.promote_from_seq(seq_slot, gpu_slot)
            }
        }
        impl ModelRunner for StrayThinkEndMock {
            fn max_seqs(&self) -> usize { self.inner.max_seqs() }
            fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
            fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
            fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
            fn vocab_size(&self) -> usize { self.inner.vocab_size() }
            fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
            fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
            fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
            fn max_loops(&self) -> usize { self.inner.max_loops() }
            fn default_loops(&self) -> usize { self.inner.default_loops() }
            fn has_mtp(&self) -> bool { false }
            fn has_ncm(&self) -> bool { false }
            fn can_snapshot(&self) -> bool { false }
            fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> anyhow::Result<ForwardOut> {
                self.inner.forward(seqs, opts)
            }
            fn process_logits(&mut self, _src: LogitsSource, reqs: &[RowRequest<'_>]) -> anyhow::Result<Vec<RowResult>> {
                let mut out = Vec::with_capacity(reqs.len());
                for r in reqs {
                    let te_banned = r.penalties.iter().any(|e| e.id == self.te as i32 && e.add.is_infinite() && e.add.is_sign_positive());
                    let ts_banned = r.penalties.iter().any(|e| e.id == self.ts as i32 && e.add.is_infinite() && e.add.is_sign_positive());
                    if te_banned {
                        self.saw_te_banned.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                    if ts_banned {
                        self.saw_ts_banned.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                    let chosen = if self.step == 1 && !te_banned {
                        self.te
                    } else {
                        self.answer[self.step.min(self.answer.len() - 1)]
                    };
                    self.step += 1;
                    out.push(RowResult::Token(chosen));
                }
                Ok(out)
            }
            fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> anyhow::Result<()> { self.inner.mtp_extend(seqs) }
            fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> anyhow::Result<()> {
                self.inner.mtp_step(slots, tokens, positions)
            }
            fn snapshot(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.snapshot(slot) }
            fn restore(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.restore(slot) }
            fn apply_wsp(&mut self, state: &zinfer::model::wsp::WspState) -> anyhow::Result<()> { self.inner.apply_wsp(state) }
            fn info(&self) -> serde_json::Value { self.inner.info() }
        }

        let mut answer = common::encode("Final answer: 42");
        answer.push(end);
        let (inner, _) = MockRunner::new(&answer, end, 64, 4);
        let saw_te_banned = Arc::new(AtomicBool::new(false));
        let saw_ts_banned = Arc::new(AtomicBool::new(false));
        let mock = StrayThinkEndMock {
            inner,
            te,
            ts,
            answer: answer.clone(),
            step: 0,
            saw_te_banned: saw_te_banned.clone(),
            saw_ts_banned: saw_ts_banned.clone(),
        };
        let h = BatcherHandle::spawn(
            move || Ok(mock),
            BatcherConfig { prefill_chunk: 64, seed: Some(2601) },
            tok,
            specials,
            stops,
            None,
        )
        .unwrap();

        let (mut req, rx) = request(prompt(16, 9), SpecMode::Off, 1, 32);
        req.params.pure_latent = true;
        req.params.temperature = 1.0;
        req.params.top_p = 0.95;
        req.params.top_k = 20;
        req.params.dry_multiplier = 0.0;
        req.params.presence_penalty = 0.0;
        h.submit(req).unwrap();
        let (_streamed, res) = wait(rx);

        assert!(saw_ts_banned.load(std::sync::atomic::Ordering::SeqCst), "pure_latent must ban <think>");
        assert!(saw_te_banned.load(std::sync::atomic::Ordering::SeqCst), "pure_latent must ban </think> once inactive");
        assert!(!res.generated_ids.contains(&te), "stray </think> leaked into pure_latent answer: {:?}", res.generated_ids);
        assert!(!res.generated_ids.contains(&ts), "stray <think> leaked into pure_latent answer");
        assert_eq!(res.think_tokens_used, 0);
        assert_eq!(res.text, "Final answer: 42");
    }

    #[test]
    fn mission26_ple_preload_policy_and_batch_advise_gather() {
        use zinfer::model::ple::{EngramTable, PlePreloadMode, parse_proc_meminfo_available, resolve_ple_preload_mode};
        use zinfer::model::arch::PleGeometry;

        // 1. Preload policy respects explicit overrides and 24 GiB workstation headroom on auto.
        let ple_20g = 20usize << 30;
        assert_eq!(resolve_ple_preload_mode(Some("0"), ple_20g, Some(100usize << 30)), PlePreloadMode::Off);
        assert_eq!(resolve_ple_preload_mode(Some("off"), ple_20g, Some(100usize << 30)), PlePreloadMode::Off);
        assert_eq!(resolve_ple_preload_mode(Some("1"), ple_20g, Some(8usize << 30)), PlePreloadMode::Background);
        assert_eq!(resolve_ple_preload_mode(Some("sync"), ple_20g, Some(8usize << 30)), PlePreloadMode::Sync);
        // 16 GB / 32 GB laptops stay Off on auto (20 GiB + 24 GiB = 44 GiB needed).
        assert_eq!(resolve_ple_preload_mode(None, ple_20g, Some(28usize << 30)), PlePreloadMode::Off);
        assert_eq!(resolve_ple_preload_mode(Some("auto"), ple_20g, Some(43usize << 30)), PlePreloadMode::Off);
        // 64-128 GB workstations enable async background RAM preload on auto.
        assert_eq!(resolve_ple_preload_mode(None, ple_20g, Some(76usize << 30)), PlePreloadMode::Background);
        // Tiny test tables (<16 MiB) never spawn a background thread on auto.
        assert_eq!(resolve_ple_preload_mode(None, 4096, Some(100usize << 30)), PlePreloadMode::Off);

        let sample_meminfo = "MemTotal:       128974848 kB\nMemFree:        10485760 kB\nMemAvailable:   79691776 kB\n";
        assert_eq!(parse_proc_meminfo_available(sample_meminfo), Some(79_691_776usize * 1024));
        assert_eq!(parse_proc_meminfo_available("MemTotal: 1000 kB\n"), None);

        // 2. Multi-row gather (>= 8 rows triggers batch MADV_WILLNEED pre-pass) preserves exact values.
        let dir = tempfile::tempdir().unwrap();
        let head_dim = 16usize;
        let rows_total = 64usize;
        let mut table_f32 = vec![0.0f32; rows_total * head_dim];
        for r in 0..rows_total {
            for c in 0..head_dim {
                table_f32[r * head_dim + c] = ((r as f32 * 0.25) - 8.0) * (1.0 + (c as f32) * 0.05);
            }
        }
        EngramTable::write(dir.path(), &table_f32, head_dim, 4).unwrap();
        let geom = PleGeometry {
            ngram_size: 2,
            heads_per_ngram: 1,
            head_dim,
            conv_kernel: 4,
            shards: 4,
            multipliers: vec![1, 3],
            head_vocab_sizes: vec![rows_total as u64],
            head_offsets: vec![0],
            rows: rows_total as u64,
        };
        let tbl = EngramTable::open(dir.path(), &geom).unwrap();
        let query_rows: Vec<u32> = (0..32u32).map(|i| (i * 7 + 3) % (rows_total as u32)).collect();
        let mut out_batch = vec![0.0f32; query_rows.len() * head_dim];
        tbl.gather(&query_rows, &mut out_batch).unwrap();
        for (idx, &r) in query_rows.iter().enumerate() {
            let mut single = vec![0.0f32; head_dim];
            tbl.gather(&[r], &mut single).unwrap();
            assert_eq!(&out_batch[idx * head_dim..(idx + 1) * head_dim], &single[..]);
        }
    }

    /// Reusable mock runner supporting NCM-v2 telemetry, LCU concept read/write, MTP SpecDec,
    /// and penalty inspection for Mission #27 CPU tests (0% GPU).
    use zinfer::scheduler::batcher::{
        ForwardOut, LogitsSource, ModelRunner, MtpSeq, RowRequest, RowResult, StepOptions, StepSeq,
    };
    struct Mission27Mock {
        inner: MockRunner,
        te: u32,
        ts: u32,
        latent_fill: u32,
        think_tokens: Vec<u32>,
        answer: Vec<u32>,
        p_halt_schedule: Vec<f32>,
        conv_var_schedule: Vec<f32>,
        ncm_step: usize,
        think_cursor: usize,
        ans_cursor: usize,
        in_escalated_think: bool,
        concept_dim: usize,
        current_concept: Vec<f32>,
        written_concepts: Arc<Mutex<Vec<Vec<f32>>>>,
        mtp_extend_log: Arc<Mutex<Vec<(usize, usize)>>>,
        mtp_step_count: Arc<std::sync::atomic::AtomicUsize>,
        spec_saw_ts_banned: Arc<AtomicBool>,
        spec_saw_te_banned: Arc<AtomicBool>,
        last_drafts: Vec<u32>,
        mtp_cursor: usize,
    }

    impl Mission27Mock {
        fn new(
            te: u32,
            ts: u32,
            latent_fill: u32,
            think_tokens: Vec<u32>,
            answer: Vec<u32>,
            p_halt_schedule: Vec<f32>,
            conv_var_schedule: Vec<f32>,
            end: u32,
        ) -> Self {
            let (inner, _) = MockRunner::new(&answer, end, 128, 4);
            Self {
                inner,
                te,
                ts,
                latent_fill,
                think_tokens,
                answer,
                p_halt_schedule,
                conv_var_schedule,
                ncm_step: 0,
                think_cursor: 0,
                ans_cursor: 0,
                in_escalated_think: false,
                concept_dim: 64,
                current_concept: vec![0.0; 64],
                written_concepts: Arc::new(Mutex::new(Vec::new())),
                mtp_extend_log: Arc::new(Mutex::new(Vec::new())),
                mtp_step_count: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                spec_saw_ts_banned: Arc::new(AtomicBool::new(false)),
                spec_saw_te_banned: Arc::new(AtomicBool::new(false)),
                last_drafts: Vec::new(),
                mtp_cursor: 0,
            }
        }
        fn next_visible_token(&mut self) -> u32 {
            if self.in_escalated_think && self.think_cursor < self.think_tokens.len() {
                let t = self.think_tokens[self.think_cursor];
                self.think_cursor += 1;
                if t == self.te {
                    self.in_escalated_think = false;
                }
                return t;
            }
            let idx = self.ans_cursor.min(self.answer.len().saturating_sub(1));
            self.ans_cursor += 1;
            self.answer[idx]
        }
        fn peek_visible_at(&self, offset: usize) -> u32 {
            let rem_think = if self.in_escalated_think {
                self.think_tokens.len().saturating_sub(self.think_cursor)
            } else {
                0
            };
            if offset < rem_think {
                self.think_tokens[self.think_cursor + offset]
            } else {
                let a_off = self.ans_cursor + (offset - rem_think);
                self.answer[a_off.min(self.answer.len().saturating_sub(1))]
            }
        }
    }

    impl zinfer::scheduler::pool::PoolBackend for Mission27Mock {
        fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> anyhow::Result<()> {
            self.inner.set_block_table(slot, start, blocks)
        }
        fn zero_recurrent(&mut self, slot: usize) -> anyhow::Result<()> {
            self.inner.zero_recurrent(slot)
        }
    }
    impl zinfer::scheduler::radix::CkptBackend for Mission27Mock {
        fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> anyhow::Result<()> {
            self.inner.save_to_gpu(gpu_slot, seq_slot)
        }
        fn save_prefix_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize, prefix_idx: usize) -> anyhow::Result<()> {
            self.inner.save_prefix_to_gpu(gpu_slot, seq_slot, prefix_idx)
        }
        fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> anyhow::Result<()> {
            self.inner.demote_gpu_to_cpu(gpu_slot, cpu_slot)
        }
        fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> anyhow::Result<()> {
            self.inner.restore_from_gpu(gpu_slot, seq_slot)
        }
        fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> anyhow::Result<()> {
            self.inner.restore_from_cpu(cpu_slot, seq_slot)
        }
        fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> anyhow::Result<()> {
            self.inner.promote_from_seq(seq_slot, gpu_slot)
        }
    }
    impl ModelRunner for Mission27Mock {
        fn max_seqs(&self) -> usize { self.inner.max_seqs() }
        fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
        fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
        fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
        fn vocab_size(&self) -> usize { self.inner.vocab_size() }
        fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
        fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
        fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
        fn max_loops(&self) -> usize { self.inner.max_loops() }
        fn default_loops(&self) -> usize { self.inner.default_loops() }
        fn has_mtp(&self) -> bool { true }
        fn has_ncm(&self) -> bool { true }
        fn ncm_breadth_k(&self) -> usize { 4 }
        fn can_snapshot(&self) -> bool { true }
        fn can_restore_prefix(&self, _opts: &StepOptions) -> bool { true }
        fn read_ncm_slot_concept(&mut self, _slot: usize) -> anyhow::Result<Option<Vec<f32>>> {
            Ok(Some(self.current_concept.clone()))
        }
        fn write_ncm_slot_concept(&mut self, _slot: usize, vec: &[f32]) -> anyhow::Result<bool> {
            self.current_concept = vec.to_vec();
            self.written_concepts.lock().push(vec.to_vec());
            Ok(true)
        }
        fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> anyhow::Result<ForwardOut> {
            self.inner.forward(seqs, opts)
        }
        fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> anyhow::Result<Vec<RowResult>> {
            if src == LogitsSource::Draft {
                let mut out = Vec::with_capacity(reqs.len());
                for _ in reqs {
                    let t = self.peek_visible_at(self.mtp_cursor);
                    self.mtp_cursor += 1;
                    self.last_drafts.push(t);
                    out.push(RowResult::Token(t));
                }
                return Ok(out);
            }
            let mut out = Vec::with_capacity(reqs.len());
            for _ in reqs {
                out.push(RowResult::Token(self.next_visible_token()));
            }
            Ok(out)
        }
        fn process_logits_with_ncm_telemetry(
            &mut self,
            src: LogitsSource,
            reqs: &[RowRequest<'_>],
            ncm_slots: &[Option<usize>],
        ) -> anyhow::Result<Vec<(RowResult, Option<zinfer::scheduler::batcher::ConfidenceStats>, Option<zinfer::scheduler::batcher::NcmStepTelemetry>)>> {
            let mut out = Vec::with_capacity(reqs.len());
            for (idx, _r) in reqs.iter().enumerate() {
                if src == LogitsSource::Main && ncm_slots.get(idx).and_then(|s| *s).is_some() {
                    let s = self.ncm_step;
                    self.ncm_step += 1;
                    // Deterministic unit-ish concept vector unique to step `s`.
                    for d in 0..self.concept_dim {
                        let angle = (s as f32 + 1.0) * 0.37 + (d as f32) * 0.19;
                        self.current_concept[d] = angle.sin() * 0.5 + angle.cos() * 0.25;
                    }
                    let p_halt = *self
                        .p_halt_schedule
                        .get(s)
                        .or_else(|| self.p_halt_schedule.last())
                        .unwrap_or(&0.1);
                    let conv_var = *self
                        .conv_var_schedule
                        .get(s)
                        .or_else(|| self.conv_var_schedule.last())
                        .unwrap_or(&0.5);
                    let tel = zinfer::scheduler::batcher::NcmStepTelemetry {
                        p_halt,
                        drift_energy: 0.2,
                        conv_var,
                        surprise_energy: 0.1,
                        ebm_energy: 0.05,
                        cram_energy: 0.0,
                    };
                    let tok = if self.in_escalated_think {
                        self.next_visible_token()
                    } else {
                        self.latent_fill
                    };
                    out.push((RowResult::Token(tok), None, Some(tel)));
                } else {
                    let tok = self.next_visible_token();
                    out.push((RowResult::Token(tok), None, None));
                }
            }
            Ok(out)
        }
        fn process_logits_spec_ncm(
            &mut self,
            reqs: &[RowRequest<'_>],
            _ncm_spans: &[(usize, usize, usize)],
        ) -> anyhow::Result<Option<Vec<(RowResult, Option<zinfer::scheduler::batcher::ConfidenceStats>, Option<zinfer::scheduler::batcher::NcmStepTelemetry>)>>> {
            let mut out = Vec::with_capacity(reqs.len());
            for r in reqs {
                if r.penalties.iter().any(|e| e.id == self.ts as i32 && e.add.is_infinite() && e.add.is_sign_positive()) {
                    self.spec_saw_ts_banned.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                if r.penalties.iter().any(|e| e.id == self.te as i32 && e.add.is_infinite() && e.add.is_sign_positive()) {
                    self.spec_saw_te_banned.store(true, std::sync::atomic::Ordering::SeqCst);
                }
                let tok = self.next_visible_token();
                let tel = if self.in_escalated_think {
                    Some(zinfer::scheduler::batcher::NcmStepTelemetry { p_halt: 0.1, conv_var: 0.5, ..Default::default() })
                } else {
                    None
                };
                out.push((RowResult::Token(tok), None, tel));
            }
            Ok(Some(out))
        }
        fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> anyhow::Result<()> {
            for s in seqs {
                self.mtp_extend_log.lock().push((s.start_pos, s.next_tokens.len()));
            }
            self.mtp_cursor = 0;
            self.last_drafts.clear();
            // If pure-latent just escalated without emitting `</think>`, mark escalated think active.
            if !self.think_tokens.is_empty()
                && self.think_cursor == 0
                && seqs.iter().any(|s| s.next_tokens.last() == Some(&self.latent_fill))
                && self.ncm_step >= self.p_halt_schedule.len()
            {
                self.in_escalated_think = true;
            }
            self.inner.mtp_extend(seqs)
        }
        fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> anyhow::Result<()> {
            self.mtp_step_count.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.mtp_step(slots, tokens, positions)
        }
        fn snapshot(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.snapshot(slot) }
        fn restore(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.restore(slot) }
        fn restore_prefix_batch(&mut self, items: &[(usize, usize)]) -> anyhow::Result<()> {
            self.inner.restore_prefix_batch(items)
        }
        fn commit_spec(&mut self, slot: usize) { self.inner.commit_spec(slot) }
        fn apply_wsp(&mut self, state: &zinfer::model::wsp::WspState) -> anyhow::Result<()> { self.inner.apply_wsp(state) }
        fn info(&self) -> serde_json::Value { self.inner.info() }
    }

    #[test]
    fn mission27_pure_latent_restores_spec_mode_and_syncs_mtp() {
        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let ts = specials.think_start.expect("tokenizer has <think>");
        let te = specials.think_end.expect("tokenizer has </think>");
        let end = specials.im_end.expect("tokenizer has <|im_end|>");
        let stops: HashSet<u32> = [end].into_iter().collect();
        let latent_fill = common::encode("ok")[0];
        let mut answer = common::encode("Final answer with restored MTP speculative decoding!");
        answer.push(end);

        let mock = Mission27Mock::new(
            te,
            ts,
            latent_fill,
            Vec::new(),
            answer.clone(),
            vec![0.1, 0.2, 0.3, 0.4],
            vec![0.5, 0.5, 0.5, 0.5],
            end,
        );
        let mtp_log = mock.mtp_extend_log.clone();
        let mtp_steps = mock.mtp_step_count.clone();
        let spec_ts_ban = mock.spec_saw_ts_banned.clone();
        let spec_te_ban = mock.spec_saw_te_banned.clone();

        let h = BatcherHandle::spawn(
            move || Ok(mock),
            BatcherConfig { prefill_chunk: 64, seed: Some(2701) },
            tok,
            specials,
            stops,
            None,
        )
        .unwrap();

        let (mut req, rx) = request(prompt(16, 11), SpecMode::Mtp, 1, 64);
        req.starts_in_think = true;
        req.params.pure_latent = true;
        req.params.pure_latent_min_steps = 4;
        req.params.pure_latent_max_steps = 4;
        req.params.adaptive_latent = false;
        req.params.temperature = 0.0;
        req.params.dry_multiplier = 0.0;
        req.params.presence_penalty = 0.0;
        req.params.repetition_penalty = 1.0;
        req.params.frequency_penalty = 0.0;
        h.submit(req).unwrap();
        let (_streamed, res) = wait(rx);

        assert_eq!(res.ncm_steps, 4);
        assert_eq!(res.spec_mode, "mtp", "Bug A: post-latent decode must restore SpecMode::Mtp");
        assert!(res.spec_drafted > 0, "post-latent SpecDec must verify drafts");
        assert!(res.spec_accepted > 0, "post-latent MTP drafts must be accepted");
        assert!(mtp_steps.load(std::sync::atomic::Ordering::SeqCst) > 0, "MTP draft steps must run post-latent");
        assert!(spec_ts_ban.load(std::sync::atomic::Ordering::SeqCst), "decode_spec fast path must ban <think>");
        assert!(spec_te_ban.load(std::sync::atomic::Ordering::SeqCst), "decode_spec fast path must ban </think>");
        assert_eq!(res.think_tokens_used, 0);
        assert_eq!(res.text, "Final answer with restored MTP speculative decoding!");

        // Verify MTP KV cache stayed strictly contiguous from pos=1 through prefill + all 4 pure-latent steps.
        let ext = mtp_log.lock();
        assert!(ext.len() >= 4, "MTP KV must extend across prefill + pure-latent steps: {ext:?}");
        assert_eq!(ext[0], (1, 16), "prefill MTP extend must cover 1..=16");
        assert_eq!(ext[1], (17, 1), "pure-latent step 2 MTP extend at pos 17");
        assert_eq!(ext[2], (18, 1), "pure-latent step 3 MTP extend at pos 18");
        assert_eq!(ext[3], (19, 1), "pure-latent exit step 4 MTP extend at pos 19");
    }

    #[test]
    fn mission27_adaptive_latent_variable_steps_and_hybrid_escalation() {
        use zinfer::scheduler::batcher::{AdaptiveLatentDecision, NcmStepTelemetry, evaluate_adaptive_latent_step};

        // 1. Direct unit check of adaptive halt + hybrid escalation decision function.
        let mut hp = SamplingParams::default();
        hp.pure_latent = true;
        hp.adaptive_latent = true;
        hp.latent_hybrid = true;
        hp.pure_latent_min_steps = 2;
        hp.pure_latent_max_steps = 6;
        hp.latent_halt_thresh = 0.65;
        hp.latent_conv_thresh = 0.05;
        hp.latent_escalate_thresh = 0.50;

        assert_eq!(
            evaluate_adaptive_latent_step(&hp, 1, Some(NcmStepTelemetry { p_halt: 0.99, conv_var: 0.0, ..Default::default() }), 0, 0, None),
            AdaptiveLatentDecision::Continue,
            "must honor pure_latent_min_steps=2"
        );
        assert_eq!(
            evaluate_adaptive_latent_step(&hp, 2, Some(NcmStepTelemetry { p_halt: 0.72, conv_var: 0.4, ..Default::default() }), 0, 0, None),
            AdaptiveLatentDecision::Halt { reason: "p_halt" }
        );
        assert_eq!(
            evaluate_adaptive_latent_step(&hp, 4, Some(NcmStepTelemetry { p_halt: 0.30, conv_var: 0.03, ..Default::default() }), 0, 0, None),
            AdaptiveLatentDecision::Halt { reason: "conv_var" }
        );
        assert_eq!(
            evaluate_adaptive_latent_step(&hp, 6, Some(NcmStepTelemetry { p_halt: 0.25, conv_var: 0.4, ..Default::default() }), 0, 0, None),
            AdaptiveLatentDecision::EscalateToThink
        );
        assert_eq!(
            evaluate_adaptive_latent_step(&hp, 6, Some(NcmStepTelemetry { p_halt: 0.58, conv_var: 0.4, ..Default::default() }), 0, 0, None),
            AdaptiveLatentDecision::Halt { reason: "max_steps" }
        );

        // 2. End-to-end variable steps across easy (2), medium (5), and hybrid-escalated hard (6 + <think>).
        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let ts = specials.think_start.unwrap();
        let te = specials.think_end.unwrap();
        let end = specials.im_end.unwrap();
        let stops: HashSet<u32> = [end].into_iter().collect();
        let latent_fill = common::encode("ok")[0];

        let run_case = |p_sched: Vec<f32>, c_sched: Vec<f32>, hybrid: bool, think_txt: &str, ans_txt: &str| {
            let mut think_ids = if think_txt.is_empty() { Vec::new() } else { common::encode(think_txt) };
            if !think_ids.is_empty() {
                think_ids.push(te);
            }
            let mut ans_ids = common::encode(ans_txt);
            ans_ids.push(end);
            let mock = Mission27Mock::new(te, ts, latent_fill, think_ids, ans_ids, p_sched, c_sched, end);
            let h = BatcherHandle::spawn(
                move || Ok(mock),
                BatcherConfig { prefill_chunk: 64, seed: Some(2702) },
                tok.clone(),
                specials.clone(),
                stops.clone(),
                None,
            )
            .unwrap();
            let (mut req, rx) = request(prompt(12, 5), SpecMode::Mtp, 1, 64);
            req.starts_in_think = true;
            req.params.pure_latent = true;
            req.params.adaptive_latent = true;
            req.params.latent_hybrid = hybrid;
            req.params.pure_latent_min_steps = 2;
            req.params.pure_latent_max_steps = 6;
            req.params.latent_halt_thresh = 0.65;
            req.params.latent_conv_thresh = 0.05;
            req.params.latent_escalate_thresh = 0.50;
            req.params.temperature = 0.0;
            req.params.dry_multiplier = 0.0;
            req.params.presence_penalty = 0.0;
            req.params.repetition_penalty = 1.0;
            req.params.frequency_penalty = 0.0;
            h.submit(req).unwrap();
            wait(rx).1
        };

        let easy = run_case(vec![0.3, 0.82], vec![0.5, 0.5], false, "", "Easy 42");
        let med = run_case(vec![0.1, 0.2, 0.3, 0.4, 0.4], vec![0.5, 0.4, 0.3, 0.2, 0.02], false, "", "Medium 99");
        let hard = run_case(vec![0.1, 0.1, 0.2, 0.2, 0.2, 0.25], vec![0.5; 6], true, "check edge case", "Hard 7");
        let conf_max = run_case(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.60], vec![0.5; 6], true, "", "Confident max");

        assert_eq!(easy.ncm_steps, 2);
        assert_eq!(easy.latent_halt_reason, "p_halt");
        assert!(!easy.latent_escalated);
        assert_eq!(easy.think_tokens_used, 0);
        assert_eq!(easy.spec_mode, "mtp");

        assert_eq!(med.ncm_steps, 5);
        assert_eq!(med.latent_halt_reason, "conv_var");
        assert!(!med.latent_escalated);
        assert_eq!(med.think_tokens_used, 0);

        assert!(
            hard.ncm_steps >= 6,
            "hybrid-escalated request runs 6 silent latent steps plus discrete-think NCM steps: {}",
            hard.ncm_steps
        );
        assert_eq!(hard.latent_halt_reason, "hybrid_escalated");
        assert!(hard.latent_escalated);
        assert!(hard.think_tokens_used > 0, "hybrid escalation must permit concise <think>");
        assert_eq!(hard.spec_mode, "mtp");

        assert_eq!(conf_max.ncm_steps, 6);
        assert_eq!(conf_max.latent_halt_reason, "max_steps");
        assert!(!conf_max.latent_escalated);
        assert_eq!(conf_max.think_tokens_used, 0);

        let unique_steps: HashSet<usize> = [easy.ncm_steps, med.ncm_steps, conf_max.ncm_steps].into_iter().collect();
        assert_eq!(unique_steps.len(), 3, "adaptive latent must produce variable per-request steps: {unique_steps:?}");
    }

    #[test]
    fn mission27_lcu_scratchpad_export_and_shuffled_injection_roundtrip() {
        use zinfer::model::clipboard::{ClipboardFormat, LatentScratchpadWire};
        use zinfer::server::openai::{parse_extra_body, parse_injected_latent_embeddings};

        // 1. ExtraBody parses all LCU aliases and ablation knobs.
        let parsed = parse_extra_body(&serde_json::json!({
            "extra_body": {
                "latent_mode": "hybrid",
                "return_latent_scratchpad": true,
                "latent_steps": 6,
                "zero_latent_conditioning": false,
                "shuffled_latent_donor_id": "item_0042"
            }
        }))
        .unwrap();
        assert_eq!(parsed.latent_scratchpad_mode.as_deref(), Some("hybrid"));
        assert_eq!(parsed.export_latent_scratchpad, Some(true));
        assert_eq!(parsed.latent_steps, Some(6));
        assert_eq!(parsed.zero_latent_conditioning, Some(false));
        assert_eq!(parsed.shuffled_latent_donor_id.as_deref(), Some("item_0042"));

        // 2. Capture live NCM `c_hat` trajectory when `collect_latent_scratchpad == true`.
        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let ts = specials.think_start.unwrap();
        let te = specials.think_end.unwrap();
        let end = specials.im_end.unwrap();
        let stops: HashSet<u32> = [end].into_iter().collect();
        let latent_fill = common::encode("ok")[0];
        let mut ans = common::encode("Donor answer");
        ans.push(end);

        let mock_live = Mission27Mock::new(te, ts, latent_fill, Vec::new(), ans.clone(), vec![0.1, 0.2, 0.3], vec![0.5; 3], end);
        let h_live = BatcherHandle::spawn(
            move || Ok(mock_live),
            BatcherConfig { prefill_chunk: 64, seed: Some(2703) },
            tok.clone(),
            specials.clone(),
            stops.clone(),
            None,
        )
        .unwrap();
        let (mut req_live, rx_live) = request(prompt(10, 1), SpecMode::Off, 1, 32);
        req_live.starts_in_think = true;
        req_live.params.pure_latent = true;
        req_live.params.pure_latent_min_steps = 3;
        req_live.params.pure_latent_max_steps = 3;
        req_live.collect_latent_scratchpad = true;
        h_live.submit(req_live).unwrap();
        let (_, res_live) = wait(rx_live);

        assert_eq!(res_live.ncm_steps, 3);
        assert_eq!(res_live.captured_latent_dim, 64);
        assert_eq!(res_live.captured_latent_vectors.len(), 3 * 64);

        // 3. Encode to portable ZLC1 wire and verify all 4 parse_injected_latent_embeddings input forms.
        let (wire, entry) = LatentScratchpadWire::from_vectors(
            "ncm_live_c_hat",
            &res_live.captured_latent_vectors,
            64,
            ClipboardFormat::Q4rht,
            None,
        )
        .unwrap();
        assert!(entry.data.len() > 0);

        let (d_b64, v_b64) = parse_injected_latent_embeddings(&serde_json::json!(wire.latent_scratchpad_embeddings), Some(64)).unwrap();
        assert_eq!(d_b64, 64);
        assert_eq!(v_b64.len(), 3);

        let (d_wire, v_wire) = parse_injected_latent_embeddings(&serde_json::json!(wire), None).unwrap();
        assert_eq!(d_wire, 64);
        assert_eq!(v_wire.len(), 3);

        let (d_2d, v_2d) = parse_injected_latent_embeddings(&serde_json::json!(v_wire), None).unwrap();
        assert_eq!(d_2d, 64);
        assert_eq!(v_2d.len(), 3);

        let (d_1d, v_1d) = parse_injected_latent_embeddings(&serde_json::json!(res_live.captured_latent_vectors), Some(64)).unwrap();
        assert_eq!(d_1d, 64);
        assert_eq!(v_1d.len(), 3);

        // 4. Shuffled donor injection overwrites NCM `c_hat` on each pure-latent decode step.
        let mock_shuf = Mission27Mock::new(te, ts, latent_fill, Vec::new(), ans, vec![0.1, 0.2, 0.3], vec![0.5; 3], end);
        let written = mock_shuf.written_concepts.clone();
        let h_shuf = BatcherHandle::spawn(
            move || Ok(mock_shuf),
            BatcherConfig { prefill_chunk: 64, seed: Some(2704) },
            tok,
            specials,
            stops,
            None,
        )
        .unwrap();
        let (mut req_shuf, rx_shuf) = request(prompt(10, 2), SpecMode::Off, 1, 32);
        req_shuf.starts_in_think = true;
        req_shuf.params.pure_latent = true;
        req_shuf.params.pure_latent_min_steps = 3;
        req_shuf.params.pure_latent_max_steps = 3;
        req_shuf.injected_latent_vectors = Some(Arc::new(v_b64.clone()));
        h_shuf.submit(req_shuf).unwrap();
        let (_, res_shuf) = wait(rx_shuf);
        assert_eq!(res_shuf.ncm_steps, 3);
        let w = written.lock();
        assert!(w.len() >= 2, "donor trajectory must be written into NCM slot during pure-latent decode: len={}", w.len());
        assert_eq!(w[0], v_b64[0]);
    }

    #[test]
    fn mission27_bug_b_suppress_think_split_prevents_stray_close_tag_hijack() {
        use zinfer::server::openai::{Delta, ThinkAndToolStreamParser, split_response_text};

        // Non-streaming: when thinking is suppressed, stray `</think>` stays inside `content`.
        let stray = "Step 1: compute 2+2=4</think>Done";
        let (r_off, c_off) = split_response_text(stray, false, false);
        assert!(r_off.is_empty(), "suppressed mode must never emit reasoning_content: {r_off:?}");
        assert_eq!(c_off, stray);

        // Escalated hybrid mode (`allow_think_split == true, starts_in_think == true`) splits cleanly.
        let (r_hyb, c_hyb) = split_response_text("Quick check</think>42", true, true);
        assert_eq!(r_hyb, "Quick check");
        assert_eq!(c_hyb, "42");

        // Streaming: `new_with_think_split(false, false)` never emits Delta::Reasoning on stray tags.
        let mut sp = ThinkAndToolStreamParser::new_with_think_split(false, false);
        let mut deltas = sp.feed("Visible ");
        deltas.extend(sp.feed("</th"));
        deltas.extend(sp.feed("ink> tail"));
        deltas.extend(sp.flush());
        assert!(
            deltas.iter().all(|d| !matches!(d, Delta::Reasoning(_))),
            "suppressed stream parser must emit zero reasoning deltas: {deltas:?}"
        );
        let content: String = deltas
            .into_iter()
            .filter_map(|d| match d {
                Delta::Content(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(content, "Visible </think> tail");
    }

    #[test]
    fn mission27_vit_fa2_tiled_bf16_parity_vs_fp32_reference() {
        use half::bf16;
        use rand::{Rng, SeedableRng, rngs::SmallRng};

        fn round_bf16(x: f32) -> f32 {
            bf16::from_f32(x).to_f32()
        }

        // Exact scalar FP32 reference matching `k_varlen_mha_bidir_scalar`.
        fn ref_varlen_mha(q: &[f32], k: &[f32], v: &[f32], bounds: &[usize], n: usize, h: usize, hd: usize, scale: f32) -> Vec<f32> {
            let mut out = vec![0.0f32; n * h * hd];
            for seg in 0..bounds.len() - 1 {
                let s0 = bounds[seg];
                let s1 = bounds[seg + 1];
                for qi in s0..s1 {
                    for hi in 0..h {
                        let q_off = (qi * h + hi) * hd;
                        let mut m = f32::NEG_INFINITY;
                        let mut l = 0.0f32;
                        let mut acc = vec![0.0f32; hd];
                        for ki in s0..s1 {
                            let k_off = (ki * h + hi) * hd;
                            let mut dot = 0.0f32;
                            for d in 0..hd {
                                dot += q[q_off + d] * k[k_off + d];
                            }
                            let s = dot * scale;
                            let m_new = m.max(s);
                            let alpha = (m - m_new).exp();
                            let p = (s - m_new).exp();
                            l = l * alpha + p;
                            for d in 0..hd {
                                acc[d] = acc[d] * alpha + p * v[k_off + d];
                            }
                            m = m_new;
                        }
                        let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                        for d in 0..hd {
                            out[q_off + d] = acc[d] * inv_l;
                        }
                    }
                }
            }
            out
        }

        // Bit-faithful CPU model of `k_varlen_mha_bidir_fa2_tc` (`Br=64, Bc=64, m16n8k16`, BF16 Q/K/P/V + FP32 accum).
        fn fa2_tc_model(q: &[f32], k: &[f32], v: &[f32], bounds: &[usize], n: usize, h: usize, hd: usize, hd_pad: usize, scale: f32) -> Vec<f32> {
            const BR: usize = 64;
            const BC: usize = 64;
            let mut out = vec![0.0f32; n * h * hd];
            let n_tiles = n.div_ceil(BR);
            for hi in 0..h {
                for tile in 0..n_tiles {
                    let q0 = tile * BR;
                    let q1 = (q0 + BR).min(n);
                    // Exact segment span covered by this Br=64 tile (matches binary search in zinfer_mm.cu).
                    let seg_of = |pos: usize| -> (usize, usize) {
                        let mut lo = 0usize;
                        let mut hi_s = bounds.len() - 1;
                        while lo + 1 < hi_s {
                            let mid = (lo + hi_s) >> 1;
                            if bounds[mid] <= pos { lo = mid; } else { hi_s = mid; }
                        }
                        (bounds[lo], bounds[lo + 1])
                    };
                    let (s_first_lo, s_first_hi) = seg_of(q0);
                    let (_, s_last_hi) = seg_of(q1 - 1);
                    let uniform_seg = q1 <= s_first_hi;

                    let mut m_arr = vec![f32::NEG_INFINITY; q1 - q0];
                    let mut l_arr = vec![0.0f32; q1 - q0];
                    let mut o_arr = vec![vec![0.0f32; hd_pad]; q1 - q0];

                    let mut k_tile = s_first_lo;
                    while k_tile < s_last_hi {
                        let k_end = (k_tile + BC).min(s_last_hi);
                        for r in 0..(q1 - q0) {
                            let qi = q0 + r;
                            let (row_s0, row_s1) = if uniform_seg { (s_first_lo, s_first_hi) } else { seg_of(qi) };
                            if k_tile >= row_s1 || k_end <= row_s0 {
                                continue;
                            }
                            let mut s_row = [f32::NEG_INFINITY; BC];
                            let mut m_tile = f32::NEG_INFINITY;
                            for c in 0..(k_end - k_tile) {
                                let ki = k_tile + c;
                                if ki < row_s0 || ki >= row_s1 {
                                    continue;
                                }
                                let mut acc = 0.0f32;
                                for d in 0..hd {
                                    let q_bf = round_bf16(q[(qi * h + hi) * hd + d]);
                                    let k_bf = round_bf16(k[(ki * h + hi) * hd + d]);
                                    acc += q_bf * k_bf;
                                }
                                let sc = acc * scale;
                                s_row[c] = sc;
                                m_tile = m_tile.max(sc);
                            }
                            if !m_tile.is_finite() {
                                continue;
                            }
                            let m_new = m_arr[r].max(m_tile);
                            let alpha = if m_arr[r].is_finite() { (m_arr[r] - m_new).exp() } else { 0.0 };
                            for d in 0..hd_pad {
                                o_arr[r][d] *= alpha;
                            }
                            let mut l_tile = 0.0f32;
                            let mut p_bf = [0.0f32; BC];
                            for c in 0..(k_end - k_tile) {
                                if s_row[c].is_finite() {
                                    let p = (s_row[c] - m_new).exp();
                                    l_tile += p;
                                    p_bf[c] = round_bf16(p);
                                }
                            }
                            l_arr[r] = l_arr[r] * alpha + l_tile;
                            m_arr[r] = m_new;
                            for d in 0..hd {
                                let mut pv = 0.0f32;
                                for c in 0..(k_end - k_tile) {
                                    let ki = k_tile + c;
                                    let v_bf = round_bf16(v[(ki * h + hi) * hd + d]);
                                    pv += p_bf[c] * v_bf;
                                }
                                o_arr[r][d] += pv;
                            }
                        }
                        k_tile += BC;
                    }
                    for r in 0..(q1 - q0) {
                        let qi = q0 + r;
                        let inv_l = if l_arr[r] > 0.0 { 1.0 / l_arr[r] } else { 0.0 };
                        for d in 0..hd {
                            out[(qi * h + hi) * hd + d] = round_bf16(o_arr[r][d] * inv_l);
                        }
                    }
                }
            }
            out
        }

        let mut rng = SmallRng::seed_from_u64(2705);
        let cases: &[(usize, usize, usize, usize, &[usize])] = &[
            // Vision fast path (HD=72 -> HD_PAD=80) with straddling multi-segment bounds & non-64-aligned N
            (137, 2, 72, 80, &[0, 41, 100, 137]),
            // AuT fast path (HD=64 -> HD_PAD=64) with 2 segments
            (100, 2, 64, 64, &[0, 50, 100]),
            // Generic path (HD=96 -> HD_PAD=96)
            (70, 1, 96, 96, &[0, 70]),
        ];
        for &(n, h, hd, hd_pad, bounds) in cases {
            let len = n * h * hd;
            let q: Vec<f32> = (0..len).map(|_| round_bf16(rng.random_range(-1.0f32..1.0f32))).collect();
            let k: Vec<f32> = (0..len).map(|_| round_bf16(rng.random_range(-1.0f32..1.0f32))).collect();
            let v: Vec<f32> = (0..len).map(|_| round_bf16(rng.random_range(-1.0f32..1.0f32))).collect();
            let scale = (hd as f32).recip().sqrt();
            let r = ref_varlen_mha(&q, &k, &v, bounds, n, h, hd, scale);
            let f = fa2_tc_model(&q, &k, &v, bounds, n, h, hd, hd_pad, scale);
            let max_err = r.iter().zip(&f).fold(0.0f32, |mx, (&a, &b)| {
                assert!(b.is_finite(), "FA2 produced non-finite output");
                mx.max((a - b).abs())
            });
            assert!(
                max_err < 1e-2,
                "ViT FA2 BF16 parity failed for N={n}, H={h}, HD={hd}: max_abs_err={max_err}"
            );
        }
    }

    #[test]
    fn mission38_multistream_b2_b4_mtp_adaptive_heterogeneous_and_shortlist_isolation() {
        use parking_lot::Mutex;
        use std::collections::HashMap;
        use std::sync::Arc;
        use zinfer::scheduler::batcher::{DraftSampleParams, Fetch};
        use zinfer::scheduler::pool::PoolBackend;
        use zinfer::scheduler::radix::CkptBackend;

        // Deterministic multi-stream runner exercising:
        // - `B = 2` (Harbor `bs=2`) and `B = 4` concurrent `SpecMode::MtpAdaptive` streams
        // - Official stochastic temperature (`T = 1.0, top_p = 0.95, top_k = 20`)
        // - 32K lossless draft shortlist remapping (`prefix_cap = 32_448`, `tail_start = 248_000`)
        // - Rare out-of-shortlist target token recovery (`45_001` in `[32_448..248_000)`)
        // - Heterogeneous per-stream draft confidence & acceptance lengths so `forward` receives
        //   heterogeneous `lens` (e.g. `[6, 4]` -> `t=10`) with isolated per-stream `MtpAdaptiveController`.
        const VOCAB: usize = 248_320;
        const PREFIX_CAP: u32 = 32_448;
        const TAIL_START: u32 = 248_000;
        const RARE_OOS_TOK: u32 = 45_001;

        fn remap_shortlist_32k(raw: u32) -> u32 {
            if raw < PREFIX_CAP {
                raw
            } else {
                TAIL_START + (raw - PREFIX_CAP)
            }
        }
        fn encode_shortlist_32k(tok: u32) -> Option<u32> {
            if tok < PREFIX_CAP {
                Some(tok)
            } else if tok >= TAIL_START && (tok as usize) < VOCAB {
                Some(PREFIX_CAP + (tok - TAIL_START))
            } else {
                None
            }
        }

        struct MultiStreamSpecMock {
            max_seqs: usize,
            eos: u32,
            /// Maps each request's unique prompt tag token (`prompt[0]`) -> (target_seq, is_low_conf_stream).
            by_tag: HashMap<u32, (Vec<u32>, bool)>,
            /// Active slot -> (target_seq, is_low_conf_stream, next_pos_in_target).
            slot_state: HashMap<usize, (Vec<u32>, bool, usize)>,
            /// Snapshot of `next_pos_in_target` before a verify step for prefix restore.
            slot_base_pos: HashMap<usize, usize>,
            /// Logit rows staged by the most recent `forward` call: row -> (target_tok, alt_tok).
            staged_rows: Vec<(u32, u32)>,
            /// Recorded batched verify shapes `(b, lens, t)`.
            verify_shapes: Arc<Mutex<Vec<(usize, Vec<usize>, usize)>>>,
            /// Recorded `mtp_draft_sampled_batch` calls `(slots, draft_k)`.
            draft_calls: Arc<Mutex<Vec<(Vec<usize>, usize)>>>,
            /// Recorded `restore_prefix_batch` calls.
            restore_calls: Arc<Mutex<Vec<Vec<(usize, usize)>>>>,
        }

        impl CkptBackend for MultiStreamSpecMock {
            fn save_to_gpu(&mut self, _g: usize, _s: usize) -> anyhow::Result<()> { Ok(()) }
            fn save_prefix_to_gpu(&mut self, _g: usize, _s: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
            fn save_to_cpu(&mut self, _c: usize, _s: usize) -> anyhow::Result<()> { Ok(()) }
            fn demote_gpu_to_cpu(&mut self, _g: usize, _c: usize) -> anyhow::Result<()> { Ok(()) }
            fn restore_from_gpu(&mut self, _g: usize, _s: usize) -> anyhow::Result<()> { Ok(()) }
            fn restore_from_cpu(&mut self, _c: usize, _s: usize) -> anyhow::Result<()> { Ok(()) }
            fn promote_from_seq(&mut self, _s: usize, _g: usize) -> anyhow::Result<()> { Ok(()) }
        }
        impl PoolBackend for MultiStreamSpecMock {
            fn set_block_table(&mut self, _slot: usize, _start: usize, _blocks: &[u32]) -> anyhow::Result<()> { Ok(()) }
            fn zero_recurrent(&mut self, slot: usize) -> anyhow::Result<()> {
                self.slot_state.remove(&slot);
                self.slot_base_pos.remove(&slot);
                Ok(())
            }
        }
        impl ModelRunner for MultiStreamSpecMock {
            fn max_seqs(&self) -> usize { self.max_seqs }
            fn max_seq_len(&self) -> usize { 1024 }
            fn kv_blocks(&self) -> usize { 256 }
            fn ckpt_capacity(&self) -> (usize, usize) { (8, 8) }
            fn vocab_size(&self) -> usize { VOCAB }
            fn eos_token_id(&self) -> u32 { self.eos }
            fn max_tokens_per_step(&self) -> usize { 256 }
            fn max_logit_rows(&self) -> usize { 256 }
            fn max_loops(&self) -> usize { 1 }
            fn default_loops(&self) -> usize { 1 }
            fn has_mtp(&self) -> bool { true }
            fn max_spec_draft(&self) -> usize { 5 }
            fn can_snapshot(&self) -> bool { true }
            fn can_restore_prefix(&self, _opts: &StepOptions) -> bool { true }

            fn forward(&mut self, seqs: &[StepSeq<'_>], _opts: &StepOptions) -> anyhow::Result<ForwardOut> {
                self.staged_rows.clear();
                let mut logit_row0 = Vec::with_capacity(seqs.len());
                let mut token_row0 = Vec::with_capacity(seqs.len());
                let mut tok_off = 0usize;
                let mut lens = Vec::with_capacity(seqs.len());
                let any_all_logits = seqs.iter().any(|s| s.all_logits);

                for s in seqs {
                    if !self.slot_state.contains_key(&s.slot) {
                        let tag = s.prev.first().copied().or_else(|| s.tokens.first().copied()).unwrap_or(0);
                        let (seq_toks, low_conf) = self.by_tag[&tag].clone();
                        self.slot_state.insert(s.slot, (seq_toks, low_conf, 0));
                    }
                    let (seq_toks, _low_conf, cursor) = self.slot_state.get_mut(&s.slot).unwrap();
                    self.slot_base_pos.insert(s.slot, *cursor);
                    token_row0.push(tok_off);
                    tok_off += s.tokens.len();
                    lens.push(s.tokens.len());
                    logit_row0.push(self.staged_rows.len());
                    if s.all_logits {
                        // Spec verify pass: produce peaked target logit for each position `cursor + i`.
                        for i in 0..s.tokens.len() {
                            let target = *seq_toks.get(*cursor + i).unwrap_or(&self.eos);
                            let alt = if target == 7 { 8 } else { 7 };
                            self.staged_rows.push((target, alt));
                        }
                        *cursor += s.tokens.len();
                    } else {
                        // Prefill / single-token decode: emit logit for current cursor only on final chunk.
                        let target = *seq_toks.get(*cursor).unwrap_or(&self.eos);
                        let alt = if target == 7 { 8 } else { 7 };
                        self.staged_rows.push((target, alt));
                        *cursor += 1;
                    }
                }
                if any_all_logits {
                    self.verify_shapes.lock().push((seqs.len(), lens, tok_off));
                }
                Ok(ForwardOut {
                    logit_row0,
                    token_row0,
                    pass_counts: seqs.iter().map(|s| [s.tokens.len(), 0, 0]).collect(),
                })
            }

            fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> anyhow::Result<Vec<RowResult>> {
                assert_eq!(src, LogitsSource::Main, "fast mtp_draft_sampled_batch should handle all draft calls");
                let mut out = Vec::with_capacity(reqs.len());
                for r in reqs {
                    let (target, alt) = self.staged_rows[r.row];
                    match r.fetch {
                        Fetch::TopK(_) | Fetch::Sample { .. } => {
                            // Sharp target distribution (`p(target) ~ 1.0`, `p(alt) ~ 0.0`) so exact
                            // lossless stochastic verification MUST emit `target` deterministically at T=1.0!
                            out.push(RowResult::Candidates(vec![target as i32, alt as i32], vec![40.0, -40.0]));
                        }
                        Fetch::Argmax => out.push(RowResult::Token(target)),
                    }
                }
                Ok(out)
            }

            fn mtp_extend(&mut self, _seqs: &[MtpSeq<'_>]) -> anyhow::Result<()> { Ok(()) }
            fn mtp_step(&mut self, _slots: &[usize], _tokens: &[u32], _positions: &[usize]) -> anyhow::Result<()> { Ok(()) }

            fn mtp_draft_sampled_batch(
                &mut self,
                slots: &[usize],
                _step1_positions: &[usize],
                draft_k: usize,
                _params: &[DraftSampleParams],
                _uniforms: &[f32],
            ) -> anyhow::Result<Option<Vec<Vec<(u32, Vec<(u32, f32)>)>>>> {
                self.draft_calls.lock().push((slots.to_vec(), draft_k));
                let mut per_slot = Vec::with_capacity(slots.len());
                for &slot in slots {
                    let (seq_toks, low_conf, cursor) = &self.slot_state[&slot];
                    let mut steps = Vec::with_capacity(draft_k);
                    for j in 0..draft_k {
                        let true_tok = *seq_toks.get(*cursor + j).unwrap_or(&self.eos);
                        // Simulate 32K lossless shortlist draft head: tokens in `[32_448..248_000)`
                        // cannot be proposed by the shortlist head -> propose fallback prefix token `19`
                        // and let lossless rejection sampling recover `true_tok` from full-vocab target!
                        let raw_idx = if *low_conf && j >= 1 {
                            // Low-confidence stream misses from draft step 1 onward and drops top-1 prob
                            // below `top1_stop_thresh` on step 3+ so its MtpAdaptiveController prunes to K=3.
                            23u32
                        } else {
                            encode_shortlist_32k(true_tok).unwrap_or(19u32)
                        };
                        let remapped = remap_shortlist_32k(raw_idx);
                        if encode_shortlist_32k(true_tok).is_some() && !(*low_conf && j >= 1) {
                            assert_eq!(remapped, true_tok, "32K shortlist remap must be lossless on prefix + tail");
                        }
                        let (p1, p2) = if *low_conf && j >= 2 {
                            (0.32f32, 0.68f32)
                        } else {
                            (0.96f32, 0.04f32)
                        };
                        let alt = if remapped == 29 { 30 } else { 29 };
                        steps.push((remapped, vec![(remapped, p1), (alt, p2)]));
                    }
                    per_slot.push(steps);
                }
                Ok(Some(per_slot))
            }

            fn snapshot(&mut self, _slot: usize) -> anyhow::Result<()> { Ok(()) }
            fn restore(&mut self, _slot: usize) -> anyhow::Result<()> { Ok(()) }
            fn restore_prefix_batch(&mut self, items: &[(usize, usize)]) -> anyhow::Result<()> {
                self.restore_calls.lock().push(items.to_vec());
                for &(slot, acc) in items {
                    if let (Some(&base), Some((_, _, cursor))) = (self.slot_base_pos.get(&slot), self.slot_state.get_mut(&slot)) {
                        *cursor = base + acc + 1;
                    }
                }
                Ok(())
            }
            fn commit_spec(&mut self, _slot: usize) {}
            fn apply_wsp(&mut self, _state: &zinfer::model::wsp::WspState) -> anyhow::Result<()> { Ok(()) }
            fn info(&self) -> serde_json::Value { serde_json::json!({"mock": "m38_multistream"}) }
        }

        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let eos = specials.im_end.expect("tokenizer has <|im_end|>");
        assert!(eos >= TAIL_START, "EOS token {eos} must lie in preserved special tail [{TAIL_START}..{VOCAB})");
        let stops: HashSet<u32> = [eos].into_iter().collect();

        for &batch_size in &[2usize, 4usize] {
            let mut by_tag: HashMap<u32, (Vec<u32>, bool)> = HashMap::new();
            let mut prompts: Vec<Vec<u32>> = Vec::with_capacity(batch_size);
            let mut expected: Vec<Vec<u32>> = Vec::with_capacity(batch_size);

            for s in 0..batch_size {
                let tag = 500 + (s as u32) * 100;
                let mut p = vec![tag];
                for i in 1..12u32 {
                    p.push(tag + i);
                }
                let mut seq: Vec<u32> = (0..32u32).map(|i| 1000 + (s as u32) * 100 + i).collect();
                // Inject rare out-of-shortlist token (`45_001`) on stream 0 (B=2) / stream 3 (B=4)
                // to prove exact lossless stochastic recovery under 32K draft shortlist!
                if s == batch_size - 1 {
                    seq[7] = RARE_OOS_TOK;
                }
                seq.push(eos);
                let low_conf = (s % 2) == 1;
                by_tag.insert(tag, (seq.clone(), low_conf));
                prompts.push(p);
                expected.push(seq);
            }

            let verify_shapes = Arc::new(Mutex::new(Vec::new()));
            let draft_calls = Arc::new(Mutex::new(Vec::new()));
            let restore_calls = Arc::new(Mutex::new(Vec::new()));
            let mock = MultiStreamSpecMock {
                max_seqs: batch_size,
                eos,
                by_tag,
                slot_state: HashMap::new(),
                slot_base_pos: HashMap::new(),
                staged_rows: Vec::new(),
                verify_shapes: verify_shapes.clone(),
                draft_calls: draft_calls.clone(),
                restore_calls: restore_calls.clone(),
            };

            let h = BatcherHandle::spawn(
                move || Ok(mock),
                BatcherConfig { prefill_chunk: 64, seed: Some(3800 + batch_size as u64) },
                tok.clone(),
                specials.clone(),
                stops.clone(),
                None,
            )
            .unwrap();

            // Submit all `B` concurrent requests immediately so the batcher runs them together.
            let mut rxs = Vec::with_capacity(batch_size);
            for p in prompts {
                let (mut req, rx) = request(p, SpecMode::MtpAdaptive, 1, 64);
                req.params.temperature = 1.0;
                req.params.top_p = 0.95;
                req.params.top_k = 20;
                req.params.min_p = 0.0;
                req.params.dry_multiplier = 0.0;
                req.params.presence_penalty = 0.0;
                req.params.repetition_penalty = 1.0;
                req.params.frequency_penalty = 0.0;
                h.submit(req).unwrap();
                rxs.push(rx);
            }

            let mut results = Vec::with_capacity(batch_size);
            for rx in rxs {
                let (_streamed, res) = wait(rx);
                results.push(res);
            }

            // 1. Exact lossless token parity on every stream (zero cross-stream corruption, including RARE_OOS_TOK & EOS).
            for s in 0..batch_size {
                let got = &results[s].generated_ids;
                let want = &expected[s]; // `generated_ids` includes the terminal EOS stop token
                assert_eq!(got, want, "B={batch_size} stream {s} token mismatch (shortlist/isolation corruption)");
                assert_eq!(results[s].spec_mode, "mtp_adaptive");
                assert!(results[s].spec_drafted > 0);
            }
            // 2. Per-stream MtpAdaptiveController isolation: `spec_drafted` counts verify rounds, so
            //    `spec_accepted / spec_drafted` is mean accepted draft tokens per round: easy stream 0
            //    ramps up to K=5 (`>= 4.0`), while hard stream 1 prunes down & rejects early (`<= 1.5`).
            let avg_acc_easy = results[0].spec_accepted as f64 / results[0].spec_drafted as f64;
            let avg_acc_hard = results[1].spec_accepted as f64 / results[1].spec_drafted as f64;
            assert!(
                avg_acc_easy >= 4.0 && avg_acc_hard <= 1.5,
                "B={batch_size} expected isolated per-stream adaptive acceptance (easy>=4.0, hard<=1.5), got easy={avg_acc_easy:.2} ({}/{}), hard={avg_acc_hard:.2} ({}/{})",
                results[0].spec_accepted, results[0].spec_drafted,
                results[1].spec_accepted, results[1].spec_drafted,
            );
            // 3. Verify heterogeneous multi-stream verify batches actually occurred AND that batched
            //    drafting + prefix restore executed cleanly.
            let shapes = verify_shapes.lock();
            let saw_heterogeneous = shapes.iter().any(|(b, lens, _)| {
                *b >= 2 && lens.iter().min() != lens.iter().max()
            });
            assert!(
                saw_heterogeneous,
                "B={batch_size} expected heterogeneous multi-stream verify lengths under MtpAdaptive, saw shapes={:?}",
                *shapes
            );
            assert!(!draft_calls.lock().is_empty(), "expected fast mtp_draft_sampled_batch calls");
            assert!(!restore_calls.lock().is_empty(), "expected restore_prefix_batch calls on partial accepts");
        }
    }

    #[test]
    fn mission48_batcher_end_to_end_multiturn_preserves_prefill_turn_boundary() {
        // Long reply (40 distinct tokens) ensures decode crosses multiple BLOCK_SIZE=16 boundaries
        // and triggers `checkpoint_slot_rolling` repeatedly on every turn.
        let long_reply: Vec<u32> = (40_000u32..40_040u32).collect();
        let (runner, _log) = MockRunner::new(&long_reply, im_end(), 256, 2);
        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops: HashSet<u32> = [im_end()].into_iter().collect();
        let h = BatcherHandle::spawn(
            move || Ok(runner),
            BatcherConfig { prefill_chunk: 64, seed: Some(4848) },
            tok,
            specials,
            stops,
            None,
        )
        .unwrap();

        // Build 4 turns where each subsequent prompt shares the previous turn's full prompt prefix
        // and then diverges immediately after (e.g. client stripped `<think>` or reformatted history).
        let anchor = 64usize;
        let mut p1 = prompt(200, 1); // aligned = 192
        let mut p2 = p1.clone();
        p2.extend(prompt(160, 2)); // total = 360, aligned = 352
        let mut p3 = p2.clone();
        p3.extend(prompt(160, 3)); // total = 520, aligned = 512
        let mut p4 = p3.clone();
        p4.extend(prompt(80, 4)); // total = 600, aligned = 592
        // Ensure Turn 1..4 extensions never collide with `long_reply` (40_000..40_040).
        assert!(p1.iter().all(|&t| t < 10_000));
        let _ = &mut p1;

        let turns = [
            (p1, 0usize),
            (p2, 192usize),
            (p3, 352usize),
            (p4, 512usize),
        ];
        for (ti, (p, expected_cached)) in turns.into_iter().enumerate() {
            let (mut req, rx) = request(p, SpecMode::Off, 1, 48);
            req.prefix_anchor = Some(anchor);
            // Official Qwen4 Thinking-ON defaults (strict >= 0.6 floor, never greedy).
            req.params.temperature = 1.0;
            req.params.top_p = 0.95;
            req.params.top_k = 20;
            req.params.min_p = 0.0;
            req.params.dry_multiplier = 0.0;
            req.params.presence_penalty = 0.0;
            req.params.repetition_penalty = 1.0;
            req.params.frequency_penalty = 0.0;
            h.submit(req).unwrap();
            let (_streamed, res) = wait(rx);
            assert!(
                res.completion_tokens >= 32,
                "turn {}: expected >=32 decode tokens so rolling decode checkpoints fire, got {}",
                ti + 1,
                res.completion_tokens
            );
            assert_eq!(
                res.cached_tokens, expected_cached,
                "turn {}: expected cached_tokens == prior turn's aligned prefill boundary {} (not collapsed to anchor 64), got {}",
                ti + 1,
                expected_cached,
                res.cached_tokens
            );
        }
    }

    #[test]
    fn mission62_serve_spec_mode_dflash2_first_class_fallback_and_foresight_drain() {
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex};
        use zinfer::sampling::SamplingParams;
        use zinfer::scheduler::batcher::{
            ForwardOut, LogitsSource, ModelRunner, MtpSeq, RowRequest, RowResult, StepOptions, StepSeq,
        };
        use zinfer::scheduler::pool::PoolBackend;
        use zinfer::scheduler::radix::CkptBackend;

        #[derive(Default, Debug)]
        struct Df2SpyState {
            prefill_slots: Vec<usize>,
            linear_serve_calls: usize,
            linear_serve_slots: Vec<Vec<usize>>,
            drain_calls: Vec<usize>,
            plain_forward_calls: usize,
        }

        struct Df2ServeMock {
            inner: MockRunner,
            enable_dflash2: bool,
            enable_mtp: bool,
            draft_k: usize,
            ring_slots: usize,
            reply_tokens: Vec<u32>,
            cursors: HashMap<usize, usize>,
            spy: Arc<Mutex<Df2SpyState>>,
        }

        impl CkptBackend for Df2ServeMock {
            fn save_to_gpu(&mut self, g: usize, s: usize) -> anyhow::Result<()> { self.inner.save_to_gpu(g, s) }
            fn save_prefix_to_gpu(&mut self, g: usize, s: usize, p: usize) -> anyhow::Result<()> { self.inner.save_prefix_to_gpu(g, s, p) }
            fn demote_gpu_to_cpu(&mut self, g: usize, c: usize) -> anyhow::Result<()> { self.inner.demote_gpu_to_cpu(g, c) }
            fn restore_from_gpu(&mut self, g: usize, s: usize) -> anyhow::Result<()> { self.inner.restore_from_gpu(g, s) }
            fn restore_from_cpu(&mut self, c: usize, s: usize) -> anyhow::Result<()> { self.inner.restore_from_cpu(c, s) }
            fn promote_from_seq(&mut self, s: usize, g: usize) -> anyhow::Result<()> { self.inner.promote_from_seq(s, g) }
        }
        impl PoolBackend for Df2ServeMock {
            fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> anyhow::Result<()> {
                self.inner.set_block_table(slot, start, blocks)
            }
            fn zero_recurrent(&mut self, slot: usize) -> anyhow::Result<()> {
                self.cursors.remove(&slot);
                self.inner.zero_recurrent(slot)
            }
        }
        impl ModelRunner for Df2ServeMock {
            fn max_seqs(&self) -> usize { self.inner.max_seqs() }
            fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
            fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
            fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
            fn vocab_size(&self) -> usize { self.inner.vocab_size() }
            fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
            fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
            fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
            fn max_loops(&self) -> usize { self.inner.max_loops() }
            fn default_loops(&self) -> usize { self.inner.default_loops() }
            fn has_mtp(&self) -> bool { self.enable_mtp }
            fn has_dflash2(&self) -> bool { self.enable_dflash2 }
            fn dflash2_ring_slots(&self) -> usize { if self.enable_dflash2 { self.ring_slots } else { 0 } }
            fn dflash2_draft_k(&self) -> usize { if self.enable_dflash2 { self.draft_k } else { 0 } }
            fn can_snapshot(&self) -> bool { self.inner.can_snapshot() }
            fn can_restore_prefix(&self, opts: &StepOptions) -> bool { self.inner.can_restore_prefix(opts) }
            fn restore_prefix(&mut self, slot: usize, accepted: usize) -> anyhow::Result<()> {
                self.inner.restore_prefix(slot, accepted)
            }
            fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> anyhow::Result<ForwardOut> {
                if seqs.iter().all(|s| s.tokens.len() == 1) {
                    self.spy.lock().unwrap().plain_forward_calls += 1;
                }
                self.inner.forward(seqs, opts)
            }
            fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> anyhow::Result<Vec<RowResult>> {
                self.inner.process_logits(src, reqs)
            }
            fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> anyhow::Result<()> { self.inner.mtp_extend(seqs) }
            fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> anyhow::Result<()> {
                self.inner.mtp_step(slots, tokens, positions)
            }
            fn snapshot(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.snapshot(slot) }
            fn restore(&mut self, slot: usize) -> anyhow::Result<()> { self.inner.restore(slot) }
            fn apply_wsp(&mut self, state: &zinfer::model::wsp::WspState) -> anyhow::Result<()> {
                self.inner.apply_wsp(state)
            }
            fn info(&self) -> serde_json::Value { self.inner.info() }
            fn dflash2_prefill_slot(
                &mut self,
                slot: usize,
                _tokens: &[u32],
                _params: &SamplingParams,
                _rng: &mut rand::rngs::SmallRng,
            ) -> anyhow::Result<Option<u32>> {
                if !self.enable_dflash2 {
                    return Ok(None);
                }
                self.spy.lock().unwrap().prefill_slots.push(slot);
                let first = self.reply_tokens[0];
                self.cursors.insert(slot, 1);
                Ok(Some(first))
            }
            fn dflash2_linear_step_serve(
                &mut self,
                slots: &[usize],
                _anchors: &[u32],
                _base_positions: &[usize],
                _prevs: &[&[u32]],
                eos: u32,
                _params: &[&SamplingParams],
                _rngs: &mut [&mut rand::rngs::SmallRng],
            ) -> anyhow::Result<Option<Vec<Vec<u32>>>> {
                if !self.enable_dflash2 {
                    return Ok(None);
                }
                {
                    let mut st = self.spy.lock().unwrap();
                    st.linear_serve_calls += 1;
                    st.linear_serve_slots.push(slots.to_vec());
                }
                let mut out = Vec::with_capacity(slots.len());
                for &slot in slots {
                    let cur = self.cursors.get(&slot).copied().unwrap_or(0);
                    let mut chunk = Vec::new();
                    // Emit up to 4 tokens per DFlash-2 verify round (acc = 3 + 1 bonus).
                    for step in 0..4usize {
                        let tok = self.reply_tokens.get(cur + step).copied().unwrap_or(eos);
                        chunk.push(tok);
                        if tok == eos {
                            break;
                        }
                    }
                    self.cursors.insert(slot, cur + chunk.len());
                    out.push(chunk);
                }
                Ok(Some(out))
            }
            fn dflash2_drain_foresight_slot(&mut self, slot: usize) -> anyhow::Result<()> {
                self.spy.lock().unwrap().drain_calls.push(slot);
                Ok(())
            }
        }

        let tok = common::tokenizer();
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let end = im_end();
        let stops: HashSet<u32> = [end].into_iter().collect();
        let reply: Vec<u32> = (500u32..516u32).chain(std::iter::once(end)).collect();

        // 1. First-class SpecMode::DFlash2 with has_dflash2() == true (even when has_mtp() == false!):
        //    stays SpecMode::DFlash2, primes via dflash2_prefill_slot, steps via dflash2_linear_step_serve,
        //    records spec_accepted > 0, and drains foresight on finish (0 cross-request leakage).
        {
            let spy = Arc::new(Mutex::new(Df2SpyState::default()));
            let (inner, _) = MockRunner::new(&reply, end, 256, 2);
            let mock = Df2ServeMock {
                inner,
                enable_dflash2: true,
                enable_mtp: false,
                draft_k: 15, // K=16 DFlash-2 (> MAX_BATCHER_SPEC_DRAFT=6!)
                ring_slots: 2,
                reply_tokens: reply.clone(),
                cursors: HashMap::new(),
                spy: spy.clone(),
            };
            let h = BatcherHandle::spawn(
                move || Ok(mock),
                BatcherConfig { prefill_chunk: 64, seed: Some(6201) },
                tok.clone(),
                specials.clone(),
                stops.clone(),
                None,
            )
            .unwrap();
            let (mut req, rx) = request(prompt(20, 7), SpecMode::DFlash2, 1, 32);
            req.params.temperature = 1.0;
            req.params.top_p = 0.95;
            req.params.top_k = 20;
            req.params.dry_multiplier = 0.0;
            req.params.presence_penalty = 0.0;
            h.submit(req).unwrap();
            let (_s, res) = wait(rx);
            assert_eq!(res.spec_mode, "dflash2", "SpecMode::DFlash2 must NOT downgrade to mtp/off");
            assert!(res.spec_drafted >= 1 && res.spec_accepted >= 3, "expected DFlash-2 accepted tokens, got {}/{}", res.spec_accepted, res.spec_drafted);
            let st = spy.lock().unwrap();
            assert_eq!(st.prefill_slots, vec![0], "expected dflash2_prefill_slot priming on slot 0");
            assert!(st.linear_serve_calls >= 1, "expected dflash2_linear_step_serve calls");
            assert!(st.drain_calls.contains(&0), "expected dflash2_drain_foresight_slot(0) on finish");
        }

        // 2. Clean fallback to SpecMode::Mtp when has_dflash2() == false && has_mtp() == true.
        {
            let spy = Arc::new(Mutex::new(Df2SpyState::default()));
            let (inner, _) = MockRunner::new(&reply, end, 256, 2);
            let mock = Df2ServeMock {
                inner,
                enable_dflash2: false,
                enable_mtp: true,
                draft_k: 0,
                ring_slots: 0,
                reply_tokens: reply.clone(),
                cursors: HashMap::new(),
                spy: spy.clone(),
            };
            let h = BatcherHandle::spawn(
                move || Ok(mock),
                BatcherConfig { prefill_chunk: 64, seed: Some(6202) },
                tok.clone(),
                specials.clone(),
                stops.clone(),
                None,
            )
            .unwrap();
            let (mut req, rx) = request(prompt(20, 9), SpecMode::DFlash2, 1, 16);
            req.params.temperature = 1.0;
            req.params.top_p = 0.95;
            req.params.top_k = 20;
            req.params.dry_multiplier = 0.0;
            req.params.presence_penalty = 0.0;
            h.submit(req).unwrap();
            let (_s, res) = wait(rx);
            assert_eq!(res.spec_mode, "mtp", "expected SpecMode::DFlash2 -> SpecMode::Mtp fallback when !has_dflash2");
            assert_eq!(spy.lock().unwrap().linear_serve_calls, 0);
        }

        // 3. Penalty-bearing request with SpecMode::DFlash2 cleanly falls back to plain decode without crashing.
        {
            let spy = Arc::new(Mutex::new(Df2SpyState::default()));
            let (inner, _) = MockRunner::new(&reply, end, 256, 2);
            let mock = Df2ServeMock {
                inner,
                enable_dflash2: true,
                enable_mtp: false,
                draft_k: 7,
                ring_slots: 2,
                reply_tokens: reply.clone(),
                cursors: HashMap::new(),
                spy: spy.clone(),
            };
            let h = BatcherHandle::spawn(
                move || Ok(mock),
                BatcherConfig { prefill_chunk: 64, seed: Some(6203) },
                tok,
                specials,
                stops,
                None,
            )
            .unwrap();
            let (mut req, rx) = request(prompt(20, 11), SpecMode::DFlash2, 1, 10);
            req.params.temperature = 1.0;
            req.params.top_p = 0.95;
            req.params.top_k = 20;
            req.params.presence_penalty = 1.5; // ineligible for DFlash-2 fast path -> clean decode_plain fallback
            req.params.dry_multiplier = 0.0;
            h.submit(req).unwrap();
            let (_s, res) = wait(rx);
            assert!(res.completion_tokens > 0);
            let st = spy.lock().unwrap();
            assert_eq!(st.linear_serve_calls, 0, "penalty request must fall back to plain decode");
            assert!(st.plain_forward_calls >= 1, "expected plain forward fallback calls");
            assert!(st.drain_calls.contains(&0), "expected foresight drain on fallback/finish");
        }
    }
}
