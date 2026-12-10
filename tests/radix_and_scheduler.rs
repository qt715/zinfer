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

    fn fingerprint(tokens: &[u32], loops: usize) -> u64 {
        tokens.iter().fold(loops as u64, |h, &t| h.wrapping_mul(0x100_0000_01B3) ^ u64::from(t))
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
                    let state = fingerprint(&pending[sid][..target], s.num_loops);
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
    use zinfer::scheduler::batcher::{BatcherConfig, BatcherHandle, GenEvent, GenRequest, GenResult, hit_periodic_loop};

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
            starts_in_think: false,
            num_loops: loops,
            halt_mode: HaltMode::Off,
            tau_p1: zinfer::model::workspace::TAU_P1,
            tau_p2: zinfer::model::workspace::TAU_P2,
            loop_cd_omega: None,
            spec_mode: spec,
            max_new_tokens: max_new,
            params: greedy(),
            tool_matcher: None,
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
}
