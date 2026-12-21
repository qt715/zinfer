//! GPU engine contract tests on synthetic tiny bundles (requires a CUDA device; `ZINFER_TEST_GPU`
//! selects it, default 0): chunked/batched/decoded forwards agree, CUDA-graph replay equals eager
//! execution, snapshots restore recurrent state exactly, KV quantisation stays close to F16, the
//! looped stack (UpLoop + CRAM + ProbFormer + halting) runs deterministically, MTP drafts exist and
//! the device logits post-processing matches a host reference.

use std::path::Path;
use std::sync::Mutex;
use zinfer::cuda::runtime::select_device;
use zinfer::model::arch::{HaltMode, LoopMode, QuantRecipe};
use zinfer::model::bundle::{Bundle, synthetic};
use zinfer::model::engine::{Engine, EngineConfig, KvDtype};
use zinfer::sampling::PenaltyEntry;
use zinfer::scheduler::batcher::{Fetch, LogitsSource, ModelRunner, MtpSeq, RowRequest, RowResult, StepOptions, StepSeq};
use zinfer::scheduler::pool::PoolBackend;

/// CUDA contexts are per thread and the engines are large relative to the shared GPU: one at a time.
static GPU: Mutex<()> = Mutex::new(());

fn gpu() -> i32 {
    std::env::var("ZINFER_TEST_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn write_tiny(dir: &Path, with_loop: bool, recipe: QuantRecipe, mode: LoopMode) {
    let arch = synthetic::tiny_arch();
    let mut lp = synthetic::tiny_loop();
    lp.mode = mode;
    if mode == LoopMode::Block {
        lp.cram_checkpoints = Vec::new();
    }
    synthetic::write_bundle(dir, &arch, with_loop.then_some(&lp), recipe, 7).unwrap();
}

fn config(kv: KvDtype, graphs: bool, disable_loop: bool) -> EngineConfig {
    EngineConfig {
        max_seqs: 4,
        max_seq_len: 256,
        max_tokens: 128,
        max_logit_rows: 128,
        kv_dtype: kv,
        kv_pool_tokens: 4 * 256,
        gpu_ckpts: 2,
        cpu_ckpts: 2,
        spec_snapshots: true,
        cuda_graphs: graphs,
        disable_loop,
        ..EngineConfig::default()
    }
}

fn load(dir: &Path, cfg: EngineConfig) -> Engine {
    select_device(gpu(), None).unwrap();
    let b = Bundle::open(dir).unwrap();
    let mut e = Engine::load(&b, cfg).unwrap();
    for slot in 0..4u32 {
        // Interleave physical blocks across slots so paging is non-contiguous.
        let blocks: Vec<u32> = (0..16u32).map(|j| j * 4 + (3 - slot)).collect();
        e.set_block_table(slot as usize, 0, &blocks).unwrap();
        e.zero_recurrent(slot as usize).unwrap();
    }
    e
}

fn prompt(n: usize, salt: u32) -> Vec<u32> {
    // Avoid the EOS id (510) so PLE windows are not cut.
    (0..n as u32).map(|i| (i * 37 + salt * 101 + 11) % 500).collect()
}

fn opts(num_loops: usize) -> StepOptions {
    StepOptions { num_loops, halt_mode: HaltMode::Off, ..Default::default() }
}

fn forward_logits(e: &mut Engine, slot: usize, tokens: &[u32], start: usize, prev: &[u32], all: bool, o: StepOptions) -> Vec<f32> {
    let seqs = [StepSeq { slot, tokens, start_pos: start, prev, all_logits: all }];
    e.forward_seqs(&seqs, &o).unwrap();
    e.logits_to_host().unwrap()
}

fn max_rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let scale = a.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-3);
    a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / scale
}

fn last_row(l: &[f32], v: usize) -> &[f32] {
    &l[l.len() - v..]
}

#[test]
fn chunked_prefill_and_decode_match_single_shot() {
    let _g = GPU.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), false, QuantRecipe::W4G128, LoopMode::UpLoop);
    let mut e = load(dir.path(), config(KvDtype::F16, false, false));
    let v = e.arch.vocab_size;
    // 72 tokens: crosses the QSA budget (16 tokens = 4 pools), so block selection is exercised.
    let toks = prompt(72, 1);
    let full = forward_logits(&mut e, 0, &toks, 0, &[], true, opts(1));
    assert!(full.iter().all(|x| x.is_finite()));

    // Same prompt on slot 1: three chunks then token-by-token decode of the tail.
    let mut got = Vec::new();
    for (a, b) in [(0, 30), (30, 50)] {
        forward_logits(&mut e, 1, &toks[a..b], a, &toks[..a], false, opts(1));
    }
    for p in 50..72 {
        let row = forward_logits(&mut e, 1, &toks[p..p + 1], p, &toks[..p], false, opts(1));
        got.push(row);
    }
    for (i, p) in (50..72).enumerate() {
        let r = max_rel(&got[i], &full[p * v..(p + 1) * v]);
        assert!(r < 2e-3, "position {p}: chunked/decoded logits deviate by {r}");
    }
}

#[test]
fn batched_sequences_match_individual_forwards() {
    let _g = GPU.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), false, QuantRecipe::DuoRateW3W4, LoopMode::UpLoop);
    let mut e = load(dir.path(), config(KvDtype::F16, false, false));
    let v = e.arch.vocab_size;
    let (a, b) = (prompt(23, 2), prompt(41, 3));
    let la = forward_logits(&mut e, 0, &a, 0, &[], false, opts(1));
    let lb = forward_logits(&mut e, 1, &b, 0, &[], false, opts(1));
    e.zero_recurrent(0).unwrap();
    e.zero_recurrent(1).unwrap();
    let seqs = [
        StepSeq { slot: 0, tokens: &a, start_pos: 0, prev: &[], all_logits: false },
        StepSeq { slot: 1, tokens: &b, start_pos: 0, prev: &[], all_logits: false },
    ];
    let out = e.forward_seqs(&seqs, &opts(1)).unwrap();
    assert_eq!(out.logit_row0, vec![0, 1]);
    assert_eq!(out.token_row0, vec![0, 23]);
    let both = e.logits_to_host().unwrap();
    assert!(max_rel(&both[..v], &la) < 1e-4);
    assert!(max_rel(&both[v..], &lb) < 1e-4);
}

#[test]
fn cuda_graph_decode_matches_eager_and_snapshots_restore() {
    let _g = GPU.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), true, QuantRecipe::W4G128, LoopMode::UpLoop);
    let toks = prompt(30, 4);
    let mut runs = Vec::new();
    for graphs in [false, true] {
        let mut e = load(dir.path(), config(KvDtype::F16, graphs, false));
        forward_logits(&mut e, 2, &toks[..29], 0, &[], false, opts(3));
        let mut rows = Vec::new();
        for step in 0..3 {
            // Decode steps 1 and 2 replay the graph captured at step 0 when graphs are on.
            let p = 29 + step;
            let t = [toks[29] + step as u32];
            rows.push(forward_logits(&mut e, 2, &t, p, &toks[..29], false, StepOptions { num_loops: 3, halt_mode: HaltMode::Soft, ..Default::default() }));
        }
        e.snapshot_slot(2).unwrap();
        let a = forward_logits(&mut e, 2, &[7], 32, &toks, false, opts(3));
        e.restore_slot(2).unwrap();
        let b = forward_logits(&mut e, 2, &[7], 32, &toks, false, opts(3));
        assert_eq!(a, b, "restore_slot must reproduce the snapshotted recurrent state exactly");
        runs.push(rows);
    }
    for (x, y) in runs[0].iter().zip(&runs[1]) {
        assert!(x.iter().all(|v| v.is_finite()));
        assert!(max_rel(x, y) < 1e-5, "graph replay deviates from eager execution");
    }
}

#[test]
fn speculative_prefix_restore_matches_rerun_including_loop_rounds() {
    let _g = GPU.lock().unwrap();
    for (loops, state_dim) in [(1, 32), (3, 128)] {
        let dir = tempfile::tempdir().unwrap();
        let mut arch = synthetic::tiny_arch();
        arch.linear_k_dim = state_dim;
        arch.linear_v_dim = state_dim;
        let mut lp = synthetic::tiny_loop();
        lp.cram_checkpoints.clear();
        synthetic::write_bundle(dir.path(), &arch, (loops > 1).then_some(&lp), QuantRecipe::W4G128, 7).unwrap();
        let mut e = load(dir.path(), config(KvDtype::F16, true, false));
        let o = opts(loops);
        assert!(e.can_restore_prefix(&o));
        let toks = prompt(24, 6);
        let base = 15; // Verification crosses a physical KV block and an indexer pool.
        for accepted in 0..3 {
            for slot in 0..4 {
                e.zero_recurrent(slot).unwrap();
                forward_logits(&mut e, slot, &toks[..base], 0, &[], false, o);
            }
            // Reuse the same captured verify graph with slots in non-monotonic order.
            let verify = [
                StepSeq { slot: 2, tokens: &toks[base..base + 4], start_pos: base, prev: &toks[..base], all_logits: true },
                StepSeq { slot: 0, tokens: &toks[base..base + 4], start_pos: base, prev: &toks[..base], all_logits: true },
            ];
            e.forward_seqs(&verify, &o).unwrap();
            e.restore_prefix(2, accepted).unwrap();
            e.restore_prefix(0, 2 - accepted).unwrap();
            for (slot, reference, prefix) in [(2, 3, accepted + 1), (0, 1, 3 - accepted)] {
                let pos = base + prefix;
                forward_logits(&mut e, reference, &toks[base..pos], base, &toks[..base], false, o);
                // Overwrite the rejected suffix with a different token, then continue.
                let mut context = toks[..pos].to_vec();
                for tok in [501, 502] {
                    let p = context.len();
                    let got = forward_logits(&mut e, slot, &[tok], p, &context, false, o);
                    let expected = forward_logits(&mut e, reference, &[tok], p, &context, false, o);
                    assert!(max_rel(&got, &expected) < 2e-4, "R={loops}, prefix={prefix}, position={p}");
                    context.push(tok);
                }
            }
        }
    }
}

#[test]
fn looped_stack_is_deterministic_and_depth_dependent() {
    let _g = GPU.lock().unwrap();
    for mode in [LoopMode::UpLoop, LoopMode::Block] {
        let dir = tempfile::tempdir().unwrap();
        write_tiny(dir.path(), true, QuantRecipe::W4G128, mode);
        let mut e = load(dir.path(), config(KvDtype::Q8, false, false));
        let v = e.arch.vocab_size;
        let toks = prompt(40, 5);
        let mut results = Vec::new();
        for (loops, halt) in [(3, HaltMode::Off), (3, HaltMode::Off), (1, HaltMode::Off), (3, HaltMode::Soft), (3, HaltMode::EarlyExit)] {
            e.zero_recurrent(0).unwrap();
            let l = forward_logits(&mut e, 0, &toks, 0, &[], false, StepOptions { num_loops: loops, halt_mode: halt, ..Default::default() });
            assert!(l.iter().all(|x| x.is_finite()), "{mode:?} R={loops} {halt:?} produced non-finite logits");
            results.push(last_row(&l, v).to_vec());
        }
        assert_eq!(results[0], results[1], "{mode:?}: identical inputs must give identical logits");
        assert!(max_rel(&results[0], &results[2]) > 1e-4, "{mode:?}: R=1 and R=3 must differ");
    }
}

#[test]
fn quantised_kv_tracks_f16() {
    let _g = GPU.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), false, QuantRecipe::W4G128, LoopMode::UpLoop);
    let toks = prompt(48, 6);
    let mut last = Vec::new();
    for kv in [KvDtype::F16, KvDtype::Q8, KvDtype::Q4, KvDtype::SealKv3, KvDtype::SealKv2] {
        let mut e = load(dir.path(), config(kv, false, false));
        let est = e.cfg.estimate_vram(&e.arch, e.loop_cfg.as_ref(), e.weights_bytes());
        assert_eq!(e.kv_bytes(), est.kv_bytes, "exact kv_bytes mismatch for {kv:?}");
        assert_eq!(e.slot_state_bytes(), est.slot_state_bytes, "exact slot_state_bytes mismatch for {kv:?}");
        let v = e.arch.vocab_size;
        let l = forward_logits(&mut e, 0, &toks, 0, &[], false, opts(1));
        last.push(last_row(&l, v).to_vec());
    }
    let r_q8 = max_rel(&last[0], &last[1]);
    let r_q4 = max_rel(&last[0], &last[2]);
    let r_s3 = max_rel(&last[0], &last[3]);
    let r_s2 = max_rel(&last[0], &last[4]);
    eprintln!("[quantised_kv_tracks_f16] max_rel vs F16: q8={r_q8:.4} q4={r_q4:.4} sealkv3={r_s3:.4} sealkv2={r_s2:.4}");
    assert!(r_q8 < 0.05, "Q8 KV drifted: {r_q8}");
    assert!(r_q4 < 0.25, "Q4 KV drifted: {r_q4}");
    assert!(r_s3 < 0.25, "SealKv3 KV drifted: {r_s3}");
    assert!(r_s2 < 0.35, "SealKv2 KV drifted: {r_s2}");
}
#[test]
fn mtp_drafts_and_logits_processing() {
    let _g = GPU.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), true, QuantRecipe::W4G128, LoopMode::UpLoop);
    let mut e = load(dir.path(), config(KvDtype::F16, false, false));
    let v = e.arch.vocab_size;
    let toks = prompt(20, 8);
    let out = e.forward_seqs(&[StepSeq { slot: 0, tokens: &toks, start_pos: 0, prev: &[], all_logits: true }], &opts(3)).unwrap();
    let host = e.logits_to_host().unwrap();

    // Argmax / top-k / penalties / masks against the host copy (row 5).
    let row = &host[5 * v..6 * v];
    let host_arg = row.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) }).0;
    let res = e.process(LogitsSource::Main, &[RowRequest { row: 5, penalties: &[], mask: None, fetch: Fetch::Argmax }]).unwrap();
    assert_eq!(res, vec![RowResult::Token(host_arg as u32)]);
    let res = e.process(LogitsSource::Main, &[RowRequest { row: 6, penalties: &[], mask: None, fetch: Fetch::TopK(8) }]).unwrap();
    let RowResult::Candidates(ids, vals) = &res[0] else { panic!("expected candidates") };
    let row6 = &host[6 * v..7 * v];
    let mut order: Vec<usize> = (0..v).collect();
    order.sort_by(|&a, &b| row6[b].total_cmp(&row6[a]).then(a.cmp(&b)));
    assert_eq!(ids.iter().map(|&i| i as usize).collect::<Vec<_>>(), order[..8].to_vec());
    assert_eq!(vals[0], row6[order[0]]);
    // Ban the row-7 argmax via penalty and allow only even ids through the mask.
    let row7 = &host[7 * v..8 * v];
    let top7 = row7.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) }).0;
    let pen = [PenaltyEntry { id: top7 as i32, mul: 1.0, add: f32::INFINITY }];
    let mask: Vec<u32> = vec![0x5555_5555; v.div_ceil(32)];
    let res = e.process_logits_with_confidence(LogitsSource::Main, &[RowRequest { row: 7, penalties: &pen, mask: Some(&mask), fetch: Fetch::Argmax }]).unwrap();
    let expect = (0..v).filter(|&i| i % 2 == 0 && i != top7).max_by(|&a, &b| row7[a].total_cmp(&row7[b]).then(b.cmp(&a))).unwrap();
    assert_eq!(res[0].0, RowResult::Token(expect as u32));
    let stats = res[0].1.unwrap();
    let mut raw = row7.iter().map(|&x| x as f64).collect::<Vec<_>>();
    raw.sort_by(|a,b| b.total_cmp(a));
    let m = raw[0];
    let lse = m + raw.iter().map(|x| (x-m).exp()).sum::<f64>().ln();
    let kl_u_p = lse - raw.iter().sum::<f64>()/v as f64 - (v as f64).ln();
    // Positive mean surprisal, not mean log probability.
    let deepconf = lse - raw[..20].iter().sum::<f64>()/20.;
    assert!((stats.self_certainty as f64-kl_u_p).abs()<1e-5);
    assert!((stats.deepconf_top20 as f64-deepconf).abs()<1e-5);
    assert!(stats.deepconf_top20 > 0.);
    let res = e
        .process(
            LogitsSource::Main,
            &[RowRequest {
                row: 8,
                penalties: &[],
                mask: None,
                fetch: Fetch::Sample { k: 4, temperature: 0.0, top_p: 1.0, min_p: 0.0, top_k: 4, uniform: 0.3 },
            }],
        )
        .unwrap();
    let row8 = &host[8 * v..9 * v];
    let arg8 = row8.iter().enumerate().fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &x)| if x > bv { (i, x) } else { (bi, bv) }).0;
    assert_eq!(res, vec![RowResult::Token(arg8 as u32)], "temperature 0 sampling is greedy");
    let plan = [RowRequest { row: 9, penalties: &[], mask: None,
        fetch: Fetch::Sample { k: 20, temperature: 0.75, top_p: 0.93, min_p: 0.01, top_k: 20, uniform: 0.37 } }];
    let without = e.process(LogitsSource::Main, &plan).unwrap();
    let with = e.process_logits_with_confidence(LogitsSource::Main, &plan).unwrap();
    assert_eq!(without[0], with[0].0);

    // MTP: extend over the prompt rows (each paired with its next token), then two draft steps.
    let next: Vec<u32> = toks[1..].iter().copied().chain([3]).collect();
    e.mtp_extend_seqs(&[MtpSeq { slot: 0, token_row0: out.token_row0[0], next_tokens: &next, start_pos: 1 }]).unwrap();
    let mut drafts = Vec::new();
    let mut pos = 20;
    for _ in 0..3 {
        let r = e.process_logits_with_confidence(LogitsSource::Draft, &[RowRequest { row: 0, penalties: &[], mask: None, fetch: Fetch::Argmax }]).unwrap();
        assert_eq!(r[0].1, None);
        let RowResult::Token(t) = r[0].0 else { panic!("expected a token") };
        assert!((t as usize) < v);
        drafts.push(t);
        pos += 1;
        e.mtp_step_seqs(&[0], &[t], &[pos]).unwrap();
    }
    assert_eq!(drafts.len(), 3);
}

#[test]
fn full_vocab_confidence_matches_f64_reference() {
    use zinfer::cuda::{ffi, runtime::{DeviceBuffer, Stream, kcheck}};
    let _g = GPU.lock().unwrap();
    select_device(gpu(), None).unwrap();
    let stream = Stream::new().unwrap();
    let v = 248_320;
    let mut raw = vec![3f32;v];
    let logits = DeviceBuffer::alloc(v*4).unwrap();
    let ids = DeviceBuffer::alloc(20*4).unwrap();
    let vals = DeviceBuffer::alloc(20*4).unwrap();
    let out = DeviceBuffer::alloc(8).unwrap();
    for peaked in [false,true] {
        if peaked {
            for (i, x) in raw.iter_mut().enumerate() { *x = (i % 313) as f32 / 25. - 5.; }
            for i in 0..19 { raw[i] = 14. + i as f32 / 4.; }
        }
        logits.copy_from_host_sync(0,&raw).unwrap();
        kcheck(unsafe { ffi::zf_confidence(logits.as_ptr(),v as i32,ids.as_ptr(),vals.as_ptr(),out.as_ptr(),stream.raw()) },"confidence").unwrap();
        stream.synchronize().unwrap();
        let mut got = [0f32;2];
        out.copy_to_host_sync(0,&mut got).unwrap();
        let mut sorted: Vec<_> = raw.iter().map(|&x| f64::from(x)).collect();
        sorted.sort_unstable_by(|a,b| b.total_cmp(a));
        let m = sorted[0];
        let lse = m + sorted.iter().map(|x| (x-m).exp()).sum::<f64>().ln();
        let expected = [lse-sorted.iter().sum::<f64>()/v as f64-(v as f64).ln(),lse-sorted[..20].iter().sum::<f64>()/20.];
        for i in 0..2 { assert!((got[i] as f64-expected[i]).abs()<2e-5, "{got:?} vs {expected:?}"); }
    }
}

/// Production head / GDN / HC widths (hidden 2048, 4 streams, head_dim 256, GDN 16k/32v x 128 so the
/// chunked WY prefill runs) on a 4-layer stack: a 100-token single-shot prefill must match chunked +
/// decoded processing of the same tokens, and the looped stack must run at full width.
#[test]
fn hua_width_layers_chunk_prefill_matches_decode() {
    let _g = GPU.lock().unwrap();
    use zinfer::model::arch::{ArchConfig, LayerKind, LoopConfig, PleGeometry};
    let mut arch = ArchConfig::hua35b();
    arch.layer_types = vec![LayerKind::Linear, LayerKind::Linear, LayerKind::Linear, LayerKind::Full];
    arch.vocab_size = 2048;
    arch.num_experts = 16;
    arch.eos_token_id = 2047;
    arch.image_token_id = None;
    arch.ple = Some(PleGeometry {
        multipliers: vec![1_000_003, 999_983, 999_979],
        head_offsets: (0..16).map(|h| h * 256).collect(),
        head_vocab_sizes: vec![251; 16],
        rows: 4096,
        shards: 2,
        ..PleGeometry::hua35b()
    });
    let lp = LoopConfig { core_start: 1, core_end: 3, cram_checkpoints: vec![2], ..LoopConfig::hua35b() };
    let dir = tempfile::tempdir().unwrap();
    synthetic::write_bundle(dir.path(), &arch, Some(&lp), QuantRecipe::W4G128, 11).unwrap();

    let mut e = load(dir.path(), config(KvDtype::F16, false, true));
    let v = e.arch.vocab_size;
    let toks: Vec<u32> = (0..100u32).map(|i| (i * 53 + 17) % 2000).collect();
    let full = forward_logits(&mut e, 0, &toks, 0, &[], true, opts(1));
    assert!(full.iter().all(|x| x.is_finite()));
    forward_logits(&mut e, 1, &toks[..40], 0, &[], false, opts(1));
    forward_logits(&mut e, 1, &toks[40..90], 40, &toks[..40], false, opts(1));
    for p in 90..100 {
        let row = forward_logits(&mut e, 1, &toks[p..p + 1], p, &toks[..p], false, opts(1));
        let r = max_rel(&row, &full[p * v..(p + 1) * v]);
        assert!(r < 2e-3, "position {p}: deviates by {r}");
    }

    drop(e);
    let mut e = load(dir.path(), config(KvDtype::Q8, true, false));
    for halt in [HaltMode::Off, HaltMode::Soft] {
        e.zero_recurrent(2).unwrap();
        let l = forward_logits(&mut e, 2, &toks[..70], 0, &[], false, StepOptions { num_loops: 3, halt_mode: halt, ..Default::default() });
        assert!(l.iter().all(|x| x.is_finite()), "looped Hua-width stack produced non-finite logits ({halt:?})");
        let d = forward_logits(&mut e, 2, &toks[70..71], 70, &toks[..70], false, StepOptions { num_loops: 3, halt_mode: halt, ..Default::default() });
        assert!(d.iter().all(|x| x.is_finite()));
    }
}

/// Deterministic PRNG helper for kernel-level attention parity benchmarks (xorshift64* -> Box-Muller).
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / ((1u64 << 24) as f32)
    }
    fn normal(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12)) as f32
}

fn l2_rel_err(ref_v: &[f32], got: &[f32]) -> f32 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&r, &g) in ref_v.iter().zip(got) {
        let d = (r - g) as f64;
        num += d * d;
        den += (r as f64) * (r as f64);
    }
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

/// CPU naive uniform symmetric per-token quantization WITHOUT block-mean subtraction.
fn naive_uniform_attn(q: &[f32], k: &[f32], v: &[f32], l: usize, hq: usize, hkv: usize, dim: usize, bits: u32) -> Vec<f32> {
    let quant_vec = |src: &[f32]| -> Vec<f32> {
        let absmax = src.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        if absmax == 0.0 {
            return vec![0.0; src.len()];
        }
        let (lo, hi, denom) = if bits == 3 { (-4i32, 3i32, 3.0f32) } else { (-2i32, 1i32, 1.5f32) };
        let scale = absmax / denom;
        src.iter().map(|&x| (x / scale).round().clamp(lo as f32, hi as f32) * scale).collect()
    };
    // Quantize blocks >= 1 identically (sink block 0 stays full precision for fair comparison!).
    let mut kq = k.to_vec();
    let mut vq = v.to_vec();
    for t in 16..l {
        for h in 0..hkv {
            let off = (t * hkv + h) * dim;
            kq[off..off + dim].copy_from_slice(&quant_vec(&k[off..off + dim]));
            vq[off..off + dim].copy_from_slice(&quant_vec(&v[off..off + dim]));
        }
    }
    let scale = 1.0 / (dim as f32).sqrt();
    let g = hq / hkv;
    let mut out = vec![0.0f32; hq * dim];
    for h in 0..hq {
        let kh = h / g;
        let qh = &q[h * dim..(h + 1) * dim];
        let mut logits = vec![0.0f32; l];
        let mut mx = f32::NEG_INFINITY;
        for t in 0..l {
            let kh_vec = &kq[(t * hkv + kh) * dim..(t * hkv + kh + 1) * dim];
            let dot: f32 = qh.iter().zip(kh_vec).map(|(&a, &b)| a * b).sum::<f32>() * scale;
            logits[t] = dot;
            mx = mx.max(dot);
        }
        let mut sum = 0.0f32;
        for x in &mut logits {
            *x = (*x - mx).exp();
            sum += *x;
        }
        for t in 0..l {
            let w = logits[t] / sum;
            let vh_vec = &vq[(t * hkv + kh) * dim..(t * hkv + kh + 1) * dim];
            for d in 0..dim {
                out[h * dim + d] += w * vh_vec[d];
            }
        }
    }
    out
}

/// Direct CUDA kernel verification of SealKV BMS-16 (`sealkv3` and `sealkv2`) vs `f16` on
/// Qwen4-style 75% NoPE keys with per-channel DC bias (H=16, Hkv=2, D=256, L=96 = 6 blocks).
/// Proves SealKV closely tracks F16 and strictly beats naive uniform 3-bit / 2-bit without BMS.
#[test]
fn sealkv_bms_attention_parity_and_beats_naive_uniform() {
    use zinfer::cuda::ffi;
    use zinfer::cuda::runtime::{DeviceBuffer, Stream};
    let _g = GPU.lock().unwrap();
    select_device(gpu(), None).unwrap();
    let stream = Stream::new().unwrap();

    let (l, hq, hkv, dim) = (96usize, 16usize, 2usize, 256usize);
    let n_blocks = l / ffi::ZF_KV_BLOCK;
    let mut rng = Rng(0x2026_1208_beef_cafe);

    // Per-block DC bias on 75% NoPE dims (64..256), zero-mean on 25% RoPE dims (0..64).
    let mut k_host = vec![0.0f32; l * hkv * dim];
    let mut v_host = vec![0.0f32; l * hkv * dim];
    for blk in 0..n_blocks {
        for h in 0..hkv {
            let mut dc = vec![0.0f32; dim];
            for d in 64..dim {
                dc[d] = rng.normal() * 2.5;
            }
            for r in 0..ffi::ZF_KV_BLOCK {
                let t = blk * ffi::ZF_KV_BLOCK + r;
                let off = (t * hkv + h) * dim;
                for d in 0..dim {
                    k_host[off + d] = dc[d] + rng.normal() * if d < 64 { 0.8 } else { 0.35 };
                    v_host[off + d] = rng.normal() * 0.7;
                }
            }
        }
    }
    let q_host: Vec<f32> = (0..hq * dim).map(|_| rng.normal() * 0.6).collect();

    let q_dev = DeviceBuffer::from_slice(&q_host).unwrap();
    let k_dev = DeviceBuffer::from_slice(&k_host).unwrap();
    let v_dev = DeviceBuffer::from_slice(&v_host).unwrap();
    let block_table: Vec<i32> = (0..n_blocks as i32).rev().collect();
    let bt_dev = DeviceBuffer::from_slice(&block_table).unwrap();
    let slot_map: Vec<i32> = (0..l).map(|p| block_table[p / 16] * 16 + (p % 16) as i32).collect();
    let sm_dev = DeviceBuffer::from_slice(&slot_map).unwrap();
    let token_seq = DeviceBuffer::from_slice(&vec![0i32; l]).unwrap();
    let token_slot = DeviceBuffer::from_slice(&vec![0i32; l]).unwrap();
    let positions: Vec<i32> = (0..l as i32).collect();
    let pos_dev = DeviceBuffer::from_slice(&positions).unwrap();
    let cu_all = DeviceBuffer::from_slice(&[0i32, l as i32]).unwrap();
    let slot_ids = DeviceBuffer::from_slice(&[0i32]).unwrap();
    let q_pos = DeviceBuffer::from_slice(&[(l - 1) as i32]).unwrap();
    let q_seq = DeviceBuffer::from_slice(&[0i32]).unwrap();
    let q_cu = DeviceBuffer::from_slice(&[0i32, 1i32]).unwrap();
    let out_dev = DeviceBuffer::alloc(hq * dim * 4).unwrap();

    let run_kv = |dtype: KvDtype| -> Vec<f32> {
        let kb = unsafe { ffi::zf_kv_k_block_bytes(dtype.code(), dim as i32) };
        let vb = unsafe { ffi::zf_kv_v_block_bytes(dtype.code(), dim as i32) };
        let k_cache = DeviceBuffer::zeroed(n_blocks * hkv * kb, &stream).unwrap();
        let v_cache = DeviceBuffer::zeroed(n_blocks * hkv * vb, &stream).unwrap();
        let stage_bytes = 2 * ffi::ZF_KV_BLOCK * hkv * dim * 2;
        let sink = DeviceBuffer::zeroed(stage_bytes, &stream).unwrap();
        let tail = DeviceBuffer::zeroed(stage_bytes, &stream).unwrap();
        if dtype.is_sealkv() {
            let rc = unsafe {
                ffi::zf_kv_append_sealkv(
                    k_dev.as_ptr(), (hkv * dim) as i32, v_dev.as_ptr(), (hkv * dim) as i32,
                    token_seq.as_ptr(), token_slot.as_ptr(), pos_dev.as_ptr(), cu_all.as_ptr(),
                    slot_ids.as_ptr(), bt_dev.as_ptr(), n_blocks as i32, 0, 1, l as i32,
                    hkv as i32, dim as i32, dtype.code(), k_cache.ptr(), v_cache.ptr(),
                    sink.ptr(), sink.ptr(), tail.ptr(), tail.ptr(), std::ptr::null_mut(), 0, stream.raw(),
                )
            };
            assert_eq!(rc, 0);
        } else {
            let rc = unsafe {
                ffi::zf_kv_append(
                    k_dev.as_ptr(), (hkv * dim) as i32, v_dev.as_ptr(), (hkv * dim) as i32,
                    sm_dev.as_ptr(), l as i32, hkv as i32, dim as i32, dtype.code(),
                    k_cache.ptr(), v_cache.ptr(), stream.raw(),
                )
            };
            assert_eq!(rc, 0);
        }
        let rc = unsafe {
            ffi::zf_attn_paged(
                q_dev.as_ptr(), (hq * dim) as i32, dim as i32, std::ptr::null(), 0, 0,
                k_cache.ptr(), v_cache.ptr(), dtype.code(), bt_dev.as_ptr(), n_blocks as i32, 0,
                q_seq.as_ptr(), q_seq.as_ptr(), q_cu.as_ptr(), q_pos.as_ptr(),
                std::ptr::null(), std::ptr::null(), 0, 4, 1, hq as i32, hkv as i32, dim as i32,
                1.0 / (dim as f32).sqrt(), sink.ptr(), tail.ptr(), std::ptr::null(), std::ptr::null(), 0,
                out_dev.as_ptr(), (hq * dim) as i32, stream.raw(),
            )
        };
        assert_eq!(rc, 0);
        let mut host = vec![0.0f32; hq * dim];
        unsafe { stream.d2h(host.as_mut_ptr().cast(), out_dev.ptr(), host.len() * 4).unwrap() };
        stream.synchronize().unwrap();
        host
    };

    let out_f16 = run_kv(KvDtype::F16);
    let out_seal3 = run_kv(KvDtype::SealKv3);
    let out_seal2 = run_kv(KvDtype::SealKv2);
    let out_naive3 = naive_uniform_attn(&q_host, &k_host, &v_host, l, hq, hkv, dim, 3);
    let out_naive2 = naive_uniform_attn(&q_host, &k_host, &v_host, l, hq, hkv, dim, 2);

    let err_seal3 = l2_rel_err(&out_f16, &out_seal3);
    let err_seal2 = l2_rel_err(&out_f16, &out_seal2);
    let err_naive3 = l2_rel_err(&out_f16, &out_naive3);
    let err_naive2 = l2_rel_err(&out_f16, &out_naive2);
    let cos_seal3 = cosine_sim(&out_f16, &out_seal3);
    let cos_seal2 = cosine_sim(&out_f16, &out_seal2);
    let cos_naive3 = cosine_sim(&out_f16, &out_naive3);
    let cos_naive2 = cosine_sim(&out_f16, &out_naive2);
    eprintln!(
        "[sealkv_bms_attention_parity] L2 rel err vs F16: sealkv3={err_seal3:.4} (cos={cos_seal3:.5}) vs naive3={err_naive3:.4} (cos={cos_naive3:.5}); \
         sealkv2={err_seal2:.4} (cos={cos_seal2:.5}) vs naive2={err_naive2:.4} (cos={cos_naive2:.5})"
    );
    assert!(err_seal3 < err_naive3 * 0.5, "SealKv3 ({err_seal3}) must strictly beat naive 3-bit ({err_naive3})");
    assert!(err_seal2 < err_naive2 * 0.5, "SealKv2 ({err_seal2}) must strictly beat naive 2-bit ({err_naive2})");
    assert!(cos_seal3 > 0.98, "SealKv3 cosine too low: {cos_seal3}");
    assert!(cos_seal2 > 0.94, "SealKv2 cosine too low: {cos_seal2}");
}

/// End-to-end SealKV3/SealKV2 + zero-idx_raw Q8 idx_pool verification:
/// block-aligned chunked prefill + decode matches single-shot with QSA selection, UpLoop R=3
/// (Off/Soft/EarlyExit), and speculative prefix rollback crossing pool and seal boundaries.
#[test]
fn sealkv_chunked_qsa_uploop_and_spec_rollback() {
    let _g = GPU.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), true, QuantRecipe::W4G128, LoopMode::UpLoop);
    let toks = prompt(72, 13);

    for kv in [KvDtype::SealKv3, KvDtype::SealKv2] {
        let mut e = load(dir.path(), config(kv, true, true));
        let v = e.arch.vocab_size;
        // Single-shot vs block-aligned chunks + decode across QSA budget (72 > 16) and sealed blocks (1..3) + FP16 tail (4).
        let full = forward_logits(&mut e, 0, &toks, 0, &[], true, opts(1));
        assert!(full.iter().all(|x| x.is_finite()));
        forward_logits(&mut e, 1, &toks[..32], 0, &[], false, opts(1));
        forward_logits(&mut e, 1, &toks[32..48], 32, &toks[..32], false, opts(1));
        forward_logits(&mut e, 1, &toks[48..64], 48, &toks[..48], false, opts(1));
        for p in 64..72 {
            let row = forward_logits(&mut e, 1, &toks[p..p + 1], p, &toks[..p], false, opts(1));
            let r = max_rel(&row, &full[p * v..(p + 1) * v]);
            assert!(r < 2e-3, "{kv:?} pos {p}: block-aligned chunked/decode deviated from single-shot by {r}");
        }

        // Reject a draft that closes a block (29/30), accept the closing
        // token (31), and cross the sink/index boundary (13).
        for base in [13usize, 29usize, 30usize, 31usize] {
            for accepted in [0usize, 1usize, 2usize] {
                for slot in 0..2 {
                    e.zero_recurrent(slot).unwrap();
                    forward_logits(&mut e, slot, &toks[..base], 0, &[], false, opts(1));
                }
                let verify = [StepSeq { slot: 0, tokens: &toks[base..base + 4], start_pos: base, prev: &toks[..base], all_logits: true }];
                e.forward_seqs(&verify, &opts(1)).unwrap();
                let verified = e.logits_to_host().unwrap();
                e.restore_prefix(0, accepted).unwrap();
                let pos = base + accepted + 1;
                for p in base..pos {
                    let row = forward_logits(&mut e, 1, &toks[p..p + 1], p, &toks[..p], false, opts(1));
                    let r = max_rel(&row, &verified[(p - base) * v..(p - base + 1) * v]);
                    assert!(r < 2e-3, "{kv:?} base={base} verify pos={p}: a later draft changed the target logits by {r}");
                }
                let mut ctx = toks[..pos].to_vec();
                for tok in [491u32, 492, 493, 494] {
                    let p = ctx.len();
                    let got = forward_logits(&mut e, 0, &[tok], p, &ctx, false, opts(1));
                    let exp = forward_logits(&mut e, 1, &[tok], p, &ctx, false, opts(1));
                    let r = max_rel(&got, &exp);
                    assert!(r < 2e-3, "{kv:?} base={base} acc={accepted} pos={p}: prefix rollback deviated by {r}");
                    ctx.push(tok);
                }
            }
        }
        drop(e);

        // UpLoop R=3 (Off / Soft / EarlyExit) with SealKV.
        let mut e = load(dir.path(), config(kv, false, false));
        for halt in [HaltMode::Off, HaltMode::Soft, HaltMode::EarlyExit] {
            e.zero_recurrent(0).unwrap();
            let l = forward_logits(&mut e, 0, &toks[..40], 0, &[], false, StepOptions { num_loops: 3, halt_mode: halt, ..Default::default() });
            assert!(l.iter().all(|x| x.is_finite()), "{kv:?} R=3 {halt:?} non-finite");
            let d = forward_logits(&mut e, 0, &toks[40..41], 40, &toks[..40], false, StepOptions { num_loops: 3, halt_mode: halt, ..Default::default() });
            assert!(d.iter().all(|x| x.is_finite()), "{kv:?} R=3 {halt:?} decode non-finite");
        }
    }
}

/// Verify bounded MTP sliding-window KV (`MTP_KV_WINDOW = 4096`) allocates exact bounded VRAM
/// and handles positions wrapping past 4096 cleanly under both F16 and SealKV.
#[test]
fn windowed_mtp_kv_wraps_past_4096_cleanly() {
    use zinfer::model::engine::MTP_KV_WINDOW;
    let _g = GPU.lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), false, QuantRecipe::W4G128, LoopMode::UpLoop);

    for kv in [KvDtype::F16, KvDtype::SealKv3, KvDtype::SealKv2] {
        let cfg = EngineConfig {
            max_seqs: 2,
            max_seq_len: MTP_KV_WINDOW + 128,
            max_tokens: 64,
            max_logit_rows: 64,
            kv_dtype: kv,
            kv_pool_tokens: MTP_KV_WINDOW + 128,
            gpu_ckpts: 1,
            cpu_ckpts: 1,
            spec_snapshots: false,
            cuda_graphs: true,
            disable_loop: true,
            ..EngineConfig::default()
        };
        select_device(gpu(), None).unwrap();
        let b = Bundle::open(dir.path()).unwrap();
        let mut e = Engine::load(&b, cfg.clone()).unwrap();
        let est = cfg.estimate_vram(&e.arch, e.loop_cfg.as_ref(), e.weights_bytes());
        assert_eq!(e.kv_bytes(), est.kv_bytes, "{kv:?}: kv_bytes must match estimate_vram");
        assert_eq!(e.info_json()["mtp_kv_window"], serde_json::json!(MTP_KV_WINDOW));

        let n_blk = cfg.max_seq_len.div_ceil(16);
        let blocks: Vec<u32> = (0..n_blk as u32).collect();
        e.set_block_table(0, 0, &blocks).unwrap();
        e.zero_recurrent(0).unwrap();

        // Step MTP directly across the 4096 wrap boundary (positions 4088..4116).
        let start = MTP_KV_WINDOW - 8;
        let chunk = prompt(24, 99);
        let out = e
            .forward_seqs(&[StepSeq { slot: 0, tokens: &chunk, start_pos: start, prev: &[], all_logits: false }], &opts(1))
            .unwrap();
        let next: Vec<u32> = chunk[1..].iter().copied().chain([7]).collect();
        e.mtp_extend_seqs(&[MtpSeq { slot: 0, token_row0: out.token_row0[0], next_tokens: &next, start_pos: start + 1 }]).unwrap();
        for j in 0..4 {
            let r = e.process(LogitsSource::Draft, &[RowRequest { row: 0, penalties: &[], mask: None, fetch: Fetch::Argmax }]).unwrap();
            let RowResult::Token(tok) = r[0] else { panic!("expected draft token") };
            assert!((tok as usize) < e.arch.vocab_size);
            e.mtp_step_seqs(&[0], &[tok], &[start + chunk.len() + 1 + j]).unwrap();
        }
    }
}

/// Verify Blackwell FP16x2 SIMD W2G128 & W3G128 MoE kernels (both ungrouped and grouped),
/// odd-width W3G128 deadlock safety, generalized `linear_w4_f162` (k=2048 & k=4096, m=1..17),
/// `zf_embed_w4`, and end-to-end `DuoRate12Gb` engine execution.
#[test]
fn blackwell_w2_w3_moe_and_w4_embed_linear_parity() {
    use zinfer::cuda::ffi;
    use zinfer::cuda::runtime::{DeviceBuffer, Stream};
    use zinfer::model::bundle::quant::{dequantize_w2g128, dequantize_w3g128, dequantize_w4g128, quantize_w2g128, quantize_w3g128, quantize_w4g128};
    let _g = GPU.lock().unwrap();
    select_device(gpu(), None).unwrap();
    let stream = Stream::new().unwrap();
    let mut rng = Rng(0x2026_1210_cafe_babe);
    let read_f32 = |buf: &DeviceBuffer, len: usize| -> Vec<f32> {
        let mut host = vec![0.0f32; len];
        unsafe { stream.d2h(host.as_mut_ptr().cast(), buf.ptr(), len * 4).unwrap() };
        stream.synchronize().unwrap();
        host
    };

    // 1. zf_embed_w4 parity (D=2048, n_streams=4)
    let (vocab, d, streams) = (32usize, 2048usize, 4usize);
    let emb_f: Vec<f32> = (0..vocab * d).map(|_| rng.normal() * 0.5).collect();
    let (emb_q, emb_s) = quantize_w4g128(&emb_f, vocab, d);
    let emb_dq = dequantize_w4g128(&emb_q, &emb_s, vocab, d);
    let toks = [3i32, 17, 0, 31];
    let d_eq = DeviceBuffer::from_slice(&emb_q).unwrap();
    let d_es = DeviceBuffer::from_slice(&emb_s).unwrap();
    let d_toks = DeviceBuffer::from_slice(&toks).unwrap();
    let d_out = DeviceBuffer::alloc(toks.len() * streams * d * 4).unwrap();
    assert_eq!(unsafe { ffi::zf_embed_w4(d_eq.as_ptr(), d_es.as_ptr(), d_toks.as_ptr(), toks.len() as i32, d as i32, streams as i32, d_out.as_ptr(), stream.raw()) }, 0);
    let got_emb = read_f32(&d_out, toks.len() * streams * d);
    for (ti, &tok) in toks.iter().enumerate() {
        let ref_row = &emb_dq[tok as usize * d..(tok as usize + 1) * d];
        for s in 0..streams {
            let off = (ti * streams + s) * d;
            let err = l2_rel_err(ref_row, &got_emb[off..off + d]);
            assert!(err < 1e-5, "zf_embed_w4 rel err {err}");
        }
    }

    // 2. W4G128 dense linear (linear_w4_k512_f162, linear_w4_f162<2/4>, linear_w4_tc_kernel<1,4,*> & <4,1,*>)
    for &(n, k, ms) in &[
        (513usize, 512usize, &[1usize, 2, 5, 12, 37][..]),
        (513usize, 2048usize, &[1usize, 2, 8, 17, 37][..]),
        (513usize, 4096usize, &[1usize, 5, 17][..]),
        (4112usize, 2048usize, &[2usize, 12, 35][..]),
        (16400usize, 512usize, &[5usize, 12, 35][..]),
    ] {
        let w_f: Vec<f32> = (0..n * k).map(|_| rng.normal() * 0.05).collect();
        let (wq, ws) = quantize_w4g128(&w_f, n, k);
        let w_dq = dequantize_w4g128(&wq, &ws, n, k);
        let d_wq = DeviceBuffer::from_slice(&wq).unwrap();
        let d_ws = DeviceBuffer::from_slice(&ws).unwrap();
        let zw = ffi::ZfWeight { data: d_wq.as_ptr(), scales: d_ws.as_ptr(), scale2: std::ptr::null(), qtype: ffi::ZF_Q_W4G128, n: n as i32, k: k as i32, _pad: 0 };
        for &m in ms {
            let x_f: Vec<f32> = (0..m * k).map(|_| rng.normal() * 0.5).collect();
            let d_x = DeviceBuffer::from_slice(&x_f).unwrap();
            let d_y = DeviceBuffer::alloc(m * n * 4).unwrap();
            assert_eq!(unsafe { ffi::zf_linear(d_x.as_ptr(), k as i32, zw, d_y.as_ptr(), n as i32, m as i32, 0, stream.raw()) }, 0);
            let got = read_f32(&d_y, m * n);
            let mut ref_y = vec![0.0f32; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f32;
                    for j in 0..k { acc += x_f[r * k + j] * w_dq[c * k + j]; }
                    ref_y[r * n + c] = acc;
                }
            }
            let err = l2_rel_err(&ref_y, &got);
            assert!(err < 5e-3, "zf_linear W4 n={n} k={k} m={m} rel err {err}");
        }
    }

    // 3. W2G128 & W3G128 Blackwell FP16x2 MoE kernels (ungrouped + grouped, gate_up k=2048 & down k=512 w/ odd width=515)
    let (n_exp, top_k) = (8usize, 2usize);
    for &(qtype, label) in &[(ffi::ZF_Q_W2G128, "W2G128"), (ffi::ZF_Q_W3G128, "W3G128")] {
        let (gu_w, gu_k, dn_w, dn_k) = (512usize, 2048usize, 515usize, 512usize);
        let gu_f: Vec<f32> = (0..n_exp * 2 * gu_w * gu_k).map(|_| rng.normal() * 0.05).collect();
        let dn_f: Vec<f32> = (0..n_exp * dn_w * dn_k).map(|_| rng.normal() * 0.05).collect();
        let (gu_dq, d_gu_q, d_gu_s) = if qtype == ffi::ZF_Q_W2G128 {
            let (q, s) = quantize_w2g128(&gu_f, n_exp * 2 * gu_w, gu_k);
            let dq = dequantize_w2g128(&q, &s, n_exp * 2 * gu_w, gu_k);
            (dq, DeviceBuffer::from_slice(&q).unwrap(), DeviceBuffer::from_slice(&s).unwrap())
        } else {
            let (q, s) = quantize_w3g128(&gu_f, n_exp * 2 * gu_w, gu_k);
            let dq = dequantize_w3g128(&q, &s, n_exp * 2 * gu_w, gu_k);
            (dq, DeviceBuffer::from_slice(&q).unwrap(), DeviceBuffer::from_slice(&s).unwrap())
        };
        let (dn_dq, d_dn_q, d_dn_s) = if qtype == ffi::ZF_Q_W2G128 {
            let (q, s) = quantize_w2g128(&dn_f, n_exp * dn_w, dn_k);
            let dq = dequantize_w2g128(&q, &s, n_exp * dn_w, dn_k);
            (dq, DeviceBuffer::from_slice(&q).unwrap(), DeviceBuffer::from_slice(&s).unwrap())
        } else {
            let (q, s) = quantize_w3g128(&dn_f, n_exp * dn_w, dn_k);
            let dq = dequantize_w3g128(&q, &s, n_exp * dn_w, dn_k);
            (dq, DeviceBuffer::from_slice(&q).unwrap(), DeviceBuffer::from_slice(&s).unwrap())
        };
        let w_gu = ffi::ZfExpertWeight { data: d_gu_q.as_ptr(), scales: d_gu_s.as_ptr(), scale2: std::ptr::null(), qtype, n_experts: n_exp as i32, n: (2 * gu_w) as i32, k: gu_k as i32 };
        let w_dn = ffi::ZfExpertWeight { data: d_dn_q.as_ptr(), scales: d_dn_s.as_ptr(), scale2: std::ptr::null(), qtype, n_experts: n_exp as i32, n: dn_w as i32, k: dn_k as i32 };
        let t = 6usize;
        let pairs = t * top_k;
        let x_f: Vec<f32> = (0..t * gu_k).map(|_| rng.normal() * 0.6).collect();
        let topk_idx: Vec<i32> = (0..pairs).map(|i| ((i * 3 + 1) % n_exp) as i32).collect();
        let d_x = DeviceBuffer::from_slice(&x_f).unwrap();
        let d_idx = DeviceBuffer::from_slice(&topk_idx).unwrap();
        let d_act_u = DeviceBuffer::alloc(pairs * gu_w * 4).unwrap();
        let d_act_g = DeviceBuffer::alloc(pairs * gu_w * 4).unwrap();
        let d_out_u = DeviceBuffer::alloc(pairs * dn_w * 4).unwrap();
        let d_out_g = DeviceBuffer::alloc(pairs * dn_w * 4).unwrap();
        let u_exp = DeviceBuffer::alloc(n_exp * 4).unwrap();
        let u_off = DeviceBuffer::alloc(n_exp * 4).unwrap();
        let u_cnt = DeviceBuffer::alloc(n_exp * 4).unwrap();
        let u_pairs = DeviceBuffer::alloc(pairs * 4).unwrap();
        let u_num = DeviceBuffer::alloc(4).unwrap();
        let d_act_gp = DeviceBuffer::alloc(pairs * gu_w * 4).unwrap();
        let d_out_gp = DeviceBuffer::alloc(pairs * dn_w * 4).unwrap();
        let d_h2 = DeviceBuffer::alloc((pairs * dn_k * 2).max(t * gu_k * 2)).unwrap();
        let d_sc = DeviceBuffer::alloc(pairs.max(t) * 4).unwrap();
        assert_eq!(unsafe { ffi::zf_moe_gate_up_swiglu(d_x.as_ptr(), gu_k as i32, t as i32, d_idx.as_ptr(), top_k as i32, w_gu, d_act_u.as_ptr(), stream.raw()) }, 0);
        assert_eq!(unsafe { ffi::zf_moe_down(d_act_u.as_ptr(), t as i32, d_idx.as_ptr(), top_k as i32, w_dn, d_out_u.as_ptr(), stream.raw()) }, 0);
        assert_eq!(unsafe { ffi::zf_moe_group_experts(d_idx.as_ptr(), pairs as i32, n_exp as i32, u_exp.as_ptr(), u_off.as_ptr(), u_cnt.as_ptr(), u_pairs.as_ptr(), u_num.as_ptr(), stream.raw()) }, 0);
        assert_eq!(unsafe { ffi::zf_moe_gate_up_swiglu_grouped(d_x.as_ptr(), gu_k as i32, std::ptr::null(), std::ptr::null(), t as i32, top_k as i32, w_gu, u_exp.as_ptr(), u_off.as_ptr(), u_cnt.as_ptr(), u_pairs.as_ptr(), u_num.as_ptr(), d_act_g.as_ptr(), stream.raw()) }, 0);
        assert_eq!(unsafe { ffi::zf_moe_down_grouped(d_act_g.as_ptr(), std::ptr::null(), std::ptr::null(), t as i32, top_k as i32, w_dn, u_exp.as_ptr(), u_off.as_ptr(), u_cnt.as_ptr(), u_pairs.as_ptr(), u_num.as_ptr(), d_out_g.as_ptr(), stream.raw()) }, 0);
        assert_eq!(unsafe { ffi::zf_pack_moe_act_f32_to_h2(qtype, d_x.as_ptr(), gu_k as i32, t as i32, gu_k as i32, d_h2.as_ptr(), d_sc.as_ptr(), stream.raw()) }, 0);
        assert_eq!(unsafe { ffi::zf_moe_gate_up_swiglu_grouped(d_x.as_ptr(), gu_k as i32, d_h2.as_ptr(), d_sc.as_ptr(), t as i32, top_k as i32, w_gu, u_exp.as_ptr(), u_off.as_ptr(), u_cnt.as_ptr(), u_pairs.as_ptr(), u_num.as_ptr(), d_act_gp.as_ptr(), stream.raw()) }, 0);
        assert_eq!(unsafe { ffi::zf_pack_moe_act_f32_to_h2(qtype, d_act_gp.as_ptr(), dn_k as i32, pairs as i32, dn_k as i32, d_h2.as_ptr(), d_sc.as_ptr(), stream.raw()) }, 0);
        assert_eq!(unsafe { ffi::zf_moe_down_grouped(d_act_gp.as_ptr(), d_h2.as_ptr(), d_sc.as_ptr(), t as i32, top_k as i32, w_dn, u_exp.as_ptr(), u_off.as_ptr(), u_cnt.as_ptr(), u_pairs.as_ptr(), u_num.as_ptr(), d_out_gp.as_ptr(), stream.raw()) }, 0);

        let act_u = read_f32(&d_act_u, pairs * gu_w);
        let act_g = read_f32(&d_act_g, pairs * gu_w);
        let act_gp = read_f32(&d_act_gp, pairs * gu_w);
        let out_u = read_f32(&d_out_u, pairs * dn_w);
        let out_g = read_f32(&d_out_g, pairs * dn_w);
        let out_gp = read_f32(&d_out_gp, pairs * dn_w);
        let mut ref_act = vec![0.0f32; pairs * gu_w];
        for p in 0..pairs {
            let tok = p / top_k;
            let exp = topk_idx[p] as usize;
            for r in 0..gu_w {
                let (mut g, mut u) = (0.0f32, 0.0f32);
                let gb = (exp * 2 * gu_w + r) * gu_k;
                let ub = (exp * 2 * gu_w + gu_w + r) * gu_k;
                for j in 0..gu_k {
                    let xv = x_f[tok * gu_k + j];
                    g += xv * gu_dq[gb + j];
                    u += xv * gu_dq[ub + j];
                }
                ref_act[p * gu_w + r] = (g / (1.0 + (-g).exp())) * u;
            }
        }
        let mut ref_out = vec![0.0f32; pairs * dn_w];
        for p in 0..pairs {
            let exp = topk_idx[p] as usize;
            for r in 0..dn_w {
                let mut acc = 0.0f32;
                let rb = (exp * dn_w + r) * dn_k;
                for j in 0..dn_k { acc += ref_act[p * dn_k + j] * dn_dq[rb + j]; }
                ref_out[p * dn_w + r] = acc;
            }
        }
        assert!(l2_rel_err(&ref_act, &act_u) < 4e-3, "{label} gate_up ungrouped err {}", l2_rel_err(&ref_act, &act_u));
        assert!(l2_rel_err(&ref_act, &act_g) < 4e-3, "{label} gate_up grouped err {}", l2_rel_err(&ref_act, &act_g));
        assert!(l2_rel_err(&ref_act, &act_gp) < 4e-3, "{label} gate_up grouped_packed err {}", l2_rel_err(&ref_act, &act_gp));
        assert!(l2_rel_err(&ref_out, &out_u) < 5e-3, "{label} down ungrouped err {}", l2_rel_err(&ref_out, &out_u));
        assert!(l2_rel_err(&ref_out, &out_g) < 5e-3, "{label} down grouped err {}", l2_rel_err(&ref_out, &out_g));
        assert!(l2_rel_err(&ref_out, &out_gp) < 5e-3, "{label} down grouped_packed err {}", l2_rel_err(&ref_out, &out_gp));
    }

    // 4. End-to-end DuoRate12Gb synthetic engine load + forward + MTP step
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), false, QuantRecipe::DuoRate12Gb, LoopMode::UpLoop);
    let b = Bundle::open(dir.path()).unwrap();
    let ecfg = EngineConfig {
        max_seqs: 2,
        max_seq_len: 128,
        max_tokens: 64,
        max_logit_rows: 64,
        kv_dtype: KvDtype::SealKv3,
        kv_pool_tokens: 128,
        gpu_ckpts: 1,
        cpu_ckpts: 1,
        spec_snapshots: false,
        cuda_graphs: true,
        disable_loop: true,
        ..EngineConfig::default()
    };
    let mut e = Engine::load(&b, ecfg).unwrap();
    let blocks: Vec<u32> = (0..8).collect();
    e.set_block_table(0, 0, &blocks).unwrap();
    e.zero_recurrent(0).unwrap();
    let p = prompt(12, 11);
    let lg = forward_logits(&mut e, 0, &p, 0, &[], false, opts(1));
    assert!(lg.iter().all(|x| x.is_finite()), "DuoRate12Gb logits non-finite");
    let out = e.forward_seqs(&[StepSeq { slot: 0, tokens: &p, start_pos: 0, prev: &[], all_logits: false }], &opts(1)).unwrap();
    let next: Vec<u32> = p[1..].iter().copied().chain([5]).collect();
    e.mtp_extend_seqs(&[MtpSeq { slot: 0, token_row0: out.token_row0[0], next_tokens: &next, start_pos: 1 }]).unwrap();
}

#[test]
fn soft_thinking_embed_matches_discrete_and_convex_mix_on_bf16_and_w4() {
    let _g = GPU.lock().unwrap();
    for recipe in [QuantRecipe::DuoRate24Gb, QuantRecipe::DuoRate12Gb] {
        let dir = tempfile::tempdir().unwrap();
        write_tiny(dir.path(), false, recipe, LoopMode::UpLoop);
        let b = Bundle::open(dir.path()).unwrap();
        let ecfg = EngineConfig {
            max_seqs: 2,
            max_seq_len: 128,
            max_tokens: 64,
            max_logit_rows: 16,
            kv_pool_tokens: 256,
            kv_dtype: KvDtype::F16,
            gpu_ckpts: 1,
            cpu_ckpts: 1,
            spec_snapshots: false,
            cuda_graphs: true,
            disable_loop: true,
            ..EngineConfig::default()
        };
        let mut e = Engine::load(&b, ecfg).unwrap();
        let blocks0: Vec<u32> = (0..8).collect();
        let blocks1: Vec<u32> = (8..16).collect();
        e.set_block_table(0, 0, &blocks0).unwrap();
        e.set_block_table(1, 0, &blocks1).unwrap();
        e.zero_recurrent(0).unwrap();
        e.zero_recurrent(1).unwrap();

        let p = prompt(10, 5);
        let _ = forward_logits(&mut e, 0, &p, 0, &[], false, opts(1));
        let _ = forward_logits(&mut e, 1, &p, 0, &[], false, opts(1));

        // Slot 0: discrete token 7; Slot 1: 1-hot soft embed [(7, 1.0)] -> must match identically.
        let lg_disc = forward_logits(&mut e, 0, &[7], p.len(), &p, false, opts(1));
        e.forward_seqs_soft(
            &[StepSeq { slot: 1, tokens: &[7], start_pos: p.len(), prev: &p, all_logits: false }],
            &[Some(&[(7u32, 1.0f32)][..])],
            &opts(1),
        )
        .unwrap();
        let lg_soft = e.logits_to_host().unwrap();
        let max_diff = lg_disc.iter().zip(&lg_soft).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "{recipe:?} 1-hot soft embed diverged from discrete: max_diff={max_diff}");

        // Next step: genuine convex mix [(3, 0.6), (9, 0.4)] must produce finite, distinct logits.
        let mut p1 = p.clone();
        p1.push(7);
        let lg_t3 = forward_logits(&mut e, 0, &[3], p1.len(), &p1, false, opts(1));
        e.forward_seqs_soft(
            &[StepSeq { slot: 1, tokens: &[3], start_pos: p1.len(), prev: &p1, all_logits: false }],
            &[Some(&[(3u32, 0.6f32), (9u32, 0.4f32)][..])],
            &opts(1),
        )
        .unwrap();
        let lg_mix = e.logits_to_host().unwrap();
        assert!(lg_mix.iter().all(|x| x.is_finite()), "{recipe:?} soft mix logits non-finite");
        let mix_diff = lg_t3.iter().zip(&lg_mix).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(mix_diff > 1e-4, "{recipe:?} soft mix had no effect: mix_diff={mix_diff}");
    }
}

#[test]
fn ncm_sidecar_matches_pytorch_reference_and_step0_identity() {
    use half::bf16;
    use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
    use std::collections::HashMap;
    use zinfer::cuda::runtime::{Cublas, DeviceBuffer, Stream};
    use zinfer::model::ncm::{NCM_EMA_BETA, NcmConfig, NcmSidecar, ncm_sigmoid};

    let _g = GPU.lock().unwrap();
    select_device(gpu(), None).unwrap();

    let arch = synthetic::tiny_arch();
    let cfg = NcmConfig {
        d_model: arch.hidden_size, // 128
        d_concept: 32,
        d_mid: 64,
        halt_hidden: 32,
        rms_eps: 1e-6,
        ..Default::default()
    };

    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((self.0 >> 33) as f32) / ((1u64 << 31) as f32);
            (u * 2.0 - 1.0) * scale
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.next_f32(scale)).collect()
        }
    }

    struct RefNcm {
        cfg: NcmConfig,
        pred_norm: Vec<f32>,
        pred_gate: Vec<f32>,
        pred_up: Vec<f32>,
        pred_down: Vec<f32>,
        proj_norm: Vec<f32>,
        proj_gate: Vec<f32>,
        proj_up: Vec<f32>,
        proj_down: Vec<f32>,
        alpha: f32,
        fc1_w: Vec<f32>,
        fc1_b: Vec<f32>,
        fc2_w: Vec<f32>,
        fc2_b: f32,
    }

    fn ref_rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
        let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        x.iter().map(|&v| v * inv).collect()
    }
    fn ref_matvec(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
        (0..out_dim)
            .map(|r| {
                let row = &w[r * in_dim..(r + 1) * in_dim];
                row.iter().zip(x).map(|(&a, &b)| a * b).sum::<f32>()
            })
            .collect()
    }
    fn ref_silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }
    fn ref_swiglu(x: &[f32], norm: &[f32], gate: &[f32], up: &[f32], down: &[f32], d_in: usize, d_mid: usize, d_out: usize, eps: f32) -> Vec<f32> {
        let xn: Vec<f32> = ref_rms_norm(x, eps).into_iter().zip(norm).map(|(a, &b)| a * b).collect();
        let g = ref_matvec(&xn, gate, d_mid, d_in);
        let u = ref_matvec(&xn, up, d_mid, d_in);
        let mid: Vec<f32> = g.into_iter().zip(u).map(|(gv, uv)| ref_silu(gv) * uv).collect();
        ref_matvec(&mid, down, d_out, d_mid)
    }

    impl RefNcm {
        fn predictor(&self, h: &[f32]) -> Vec<f32> {
            let y = ref_swiglu(
                h,
                &self.pred_norm,
                &self.pred_gate,
                &self.pred_up,
                &self.pred_down,
                self.cfg.d_model,
                self.cfg.d_mid,
                self.cfg.d_concept,
                self.cfg.rms_eps,
            );
            let norm = y.iter().map(|&v| v * v).sum::<f32>().sqrt().max(self.cfg.rms_eps);
            y.into_iter().map(|v| v / norm).collect()
        }
        fn projector(&self, e_soft: &[f32], c_hat: &[f32]) -> Vec<f32> {
            let gate = self.alpha.tanh();
            if gate == 0.0 {
                return e_soft.to_vec();
            }
            let delta = ref_swiglu(
                c_hat,
                &self.proj_norm,
                &self.proj_gate,
                &self.proj_up,
                &self.proj_down,
                self.cfg.d_concept,
                self.cfg.d_mid,
                self.cfg.d_model,
                self.cfg.rms_eps,
            );
            let delta_unit = ref_rms_norm(&delta, self.cfg.rms_eps);
            let target_rms = (e_soft.iter().map(|&v| v * v).sum::<f32>() / e_soft.len() as f32 + 1e-8).sqrt();
            e_soft
                .iter()
                .zip(&delta_unit)
                .map(|(&e, &du)| e + gate * du * target_rms)
                .collect()
        }
        fn halt_logit(&self, h: &[f32], c_hat: &[f32]) -> f32 {
            let mut x = ref_rms_norm(h, self.cfg.rms_eps);
            x.extend_from_slice(c_hat);
            let fc1 = ref_matvec(&x, &self.fc1_w, self.cfg.halt_hidden, self.cfg.halt_in_dim());
            let act: Vec<f32> = fc1.iter().zip(&self.fc1_b).map(|(&v, &b)| ref_silu(v + b)).collect();
            act.iter().zip(&self.fc2_w).map(|(&a, &w)| a * w).sum::<f32>() + self.fc2_b
        }
        fn write_safetensors(&self, path: &Path, bf16_linears: bool, include_extra_ignored: bool) {
            let f32_bytes = |v: &[f32]| -> Vec<u8> {
                let mut out = Vec::with_capacity(v.len() * 4);
                for &x in v {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                out
            };
            let lin_bytes = |v: &[f32]| -> (Dtype, Vec<u8>) {
                if bf16_linears {
                    let mut out = Vec::with_capacity(v.len() * 2);
                    for &x in v {
                        out.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
                    }
                    (Dtype::BF16, out)
                } else {
                    (Dtype::F32, f32_bytes(v))
                }
            };
            let d = self.cfg.d_model;
            let c = self.cfg.d_concept;
            let m = self.cfg.d_mid;
            let h = self.cfg.halt_hidden;
            let h_in = self.cfg.halt_in_dim();

            let mut entries: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)> = vec![
                ("predictor.net.norm_weight", Dtype::F32, vec![d], f32_bytes(&self.pred_norm)),
                ("projector.net.norm_weight", Dtype::F32, vec![c], f32_bytes(&self.proj_norm)),
                ("projector.alpha", Dtype::F32, vec![1], f32_bytes(&[self.alpha])),
                ("halt_head.fc1.bias", Dtype::F32, vec![h], f32_bytes(&self.fc1_b)),
                ("halt_head.fc2.weight", Dtype::F32, vec![1, h], f32_bytes(&self.fc2_w)),
                ("halt_head.fc2.bias", Dtype::F32, vec![1], f32_bytes(&[self.fc2_b])),
            ];
            for (name, shape, data) in [
                ("predictor.net.gate_proj.weight", vec![m, d], &self.pred_gate),
                ("predictor.net.up_proj.weight", vec![m, d], &self.pred_up),
                ("predictor.net.down_proj.weight", vec![c, m], &self.pred_down),
                ("projector.net.gate_proj.weight", vec![m, c], &self.proj_gate),
                ("projector.net.up_proj.weight", vec![m, c], &self.proj_up),
                ("projector.net.down_proj.weight", vec![d, m], &self.proj_down),
                ("halt_head.fc1.weight", vec![h, h_in], &self.fc1_w),
            ] {
                let (dt, bytes) = lin_bytes(data);
                entries.push((name, dt, shape, bytes));
            }
            if include_extra_ignored {
                // Ensure training-only keys (target_encoder.*, online_encoder.*) are silently skipped.
                entries.push(("target_encoder.proj.norm_weight", Dtype::F32, vec![d], f32_bytes(&vec![1.0; d])));
                entries.push(("online_encoder.attn_score.bias", Dtype::F32, vec![1], f32_bytes(&[0.0])));
            }
            let views: Vec<(&str, TensorView<'_>)> = entries
                .iter()
                .map(|(k, dt, sh, b)| (*k, TensorView::new(*dt, sh.clone(), b).unwrap()))
                .collect();
            let mut meta = HashMap::new();
            meta.insert("ncm_config".to_string(), serde_json::to_string(&self.cfg).unwrap());
            meta.insert("architecture".to_string(), "Hua35BNcmLatentSidecar".to_string());
            serialize_to_file(views, Some(meta), path).unwrap();
        }
    }

    let mut rng = Lcg(12345);
    let d = cfg.d_model;
    let c = cfg.d_concept;
    let m = cfg.d_mid;
    let h = cfg.halt_hidden;
    let h_in = cfg.halt_in_dim();
    let mut ref_ncm = RefNcm {
        cfg: cfg.clone(),
        pred_norm: (0..d).map(|i| 0.8 + 0.4 * ((i % 7) as f32 / 6.0)).collect(),
        pred_gate: rng.vec(m * d, 0.15),
        pred_up: rng.vec(m * d, 0.15),
        pred_down: rng.vec(c * m, 0.15),
        proj_norm: (0..c).map(|i| 0.9 + 0.2 * ((i % 5) as f32 / 4.0)).collect(),
        proj_gate: rng.vec(m * c, 0.15),
        proj_up: rng.vec(m * c, 0.15),
        proj_down: rng.vec(d * m, 0.15),
        alpha: 0.35,
        fc1_w: rng.vec(h * h_in, 0.12),
        fc1_b: rng.vec(h, 0.1),
        fc2_w: rng.vec(h, 0.15),
        fc2_b: -0.4,
    };

    let dir = tempfile::tempdir().unwrap();
    let p_f32 = dir.path().join("ncm_f32.safetensors");
    let p_bf16 = dir.path().join("ncm_bf16.safetensors");
    let p_alpha0 = dir.path().join("ncm_alpha0.safetensors");
    ref_ncm.write_safetensors(&p_f32, false, true);
    ref_ncm.write_safetensors(&p_bf16, true, false);
    ref_ncm.alpha = 0.0;
    ref_ncm.write_safetensors(&p_alpha0, true, false);
    ref_ncm.alpha = 0.35;

    let max_abs = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
    };

    // 1. Direct NcmSidecar kernel parity (F32 < 1e-4, BF16 < 1e-2, F32->BF16 on load < 1e-2) + mixed row_scale masking.
    {
        let stream = Stream::new().unwrap();
        let blas = Cublas::new(&stream).unwrap();
        let h_in_rows = [rng.vec(d, 0.8), rng.vec(d, 0.8)];
        let mut h_flat = Vec::with_capacity(2 * d);
        h_flat.extend_from_slice(&h_in_rows[0]);
        h_flat.extend_from_slice(&h_in_rows[1]);
        let h_dev = DeviceBuffer::from_slice(&h_flat).unwrap();

        let ref_c0 = ref_ncm.predictor(&h_in_rows[0]);
        let ref_c1 = ref_ncm.predictor(&h_in_rows[1]);
        let ref_hl0 = ref_ncm.halt_logit(&h_in_rows[0], &ref_c0);
        let ref_hl1 = ref_ncm.halt_logit(&h_in_rows[1], &ref_c1);

        let e_soft_rows = [rng.vec(d, 0.7), rng.vec(d, 0.7)];
        let ref_elat0 = ref_ncm.projector(&e_soft_rows[0], &ref_c0);
        let hc = arch.hc_count;
        let mut res_init = vec![0.0f32; 2 * hc * d];
        for row in 0..2 {
            for s_i in 0..hc {
                res_init[(row * hc + s_i) * d..(row * hc + s_i + 1) * d].copy_from_slice(&e_soft_rows[row]);
            }
        }
        let token_slots = DeviceBuffer::from_slice(&[0i32, 1i32]).unwrap();

        for &(label, path, force_bf16, tol) in &[
            ("f32", &p_f32, false, 1e-4f32),
            ("bf16", &p_bf16, false, 1e-2f32),
            ("f32_to_bf16", &p_f32, true, 1e-2f32),
        ] {
            let mut sidecar = NcmSidecar::load_with_precision(path, &arch, 4, 8, &stream, force_bf16).unwrap();
            let stats0 = sidecar.predict_and_halt_stats(h_dev.as_ptr(), &[(0, 0), (1, 1)], &stream, &blas).unwrap();
            let got_c0 = sidecar.slot_c_hat_to_host(0, &stream).unwrap();
            let got_c1 = sidecar.slot_c_hat_to_host(1, &stream).unwrap();
            let got_ema0 = sidecar.slot_c_ema_to_host(0, &stream).unwrap();
            let err_c0 = max_abs(&got_c0, &ref_c0);
            let err_c1 = max_abs(&got_c1, &ref_c1);
            assert!(err_c0 < tol, "{label} predictor slot 0 err={err_c0} >= {tol}");
            assert!(err_c1 < tol, "{label} predictor slot 1 err={err_c1} >= {tol}");
            assert!(max_abs(&got_ema0, &got_c0) < 1e-6, "{label} step-0 c_ema must equal c_hat");
            let norm0 = got_c0.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((norm0 - 1.0).abs() < 1e-4, "{label} c_hat not unit-norm: {norm0}");
            assert!((stats0[0].halt_logit - ref_hl0).abs() < tol, "{label} halt logit 0: got={} ref={ref_hl0}", stats0[0].halt_logit);
            assert!((stats0[1].halt_logit - ref_hl1).abs() < tol, "{label} halt logit 1: got={} ref={ref_hl1}", stats0[1].halt_logit);
            assert_eq!(stats0[0].drift_energy, 0.0, "{label} step-0 slot 0 drift_energy must be 0");
            assert_eq!(stats0[0].conv_var, 1.0, "{label} step-0 slot 0 conv_var must be 1");
            assert_eq!(stats0[1].drift_energy, 0.0, "{label} step-0 slot 1 drift_energy must be 0");
            assert_eq!(stats0[1].conv_var, 1.0, "{label} step-0 slot 1 conv_var must be 1");

            let res_dev = DeviceBuffer::from_slice(&res_init).unwrap();
            sidecar.stage_row_scale(&[1.0, 0.0], &stream).unwrap();
            sidecar.inject_latent(res_dev.as_ptr(), token_slots.as_ptr(), 2, hc, &stream, &blas).unwrap();
            stream.synchronize().unwrap();
            let mut res_out = vec![0.0f32; res_init.len()];
            res_dev.copy_to_host_sync(0, &mut res_out).unwrap();
            for s_i in 0..hc {
                let got0 = &res_out[s_i * d..(s_i + 1) * d];
                let err = max_abs(got0, &ref_elat0);
                assert!(err < tol, "{label} projector row 0 stream {s_i} err={err} >= {tol}");
                let got1 = &res_out[(hc + s_i) * d..(hc + s_i + 1) * d];
                let exp1 = &e_soft_rows[1];
                assert!(
                    got1.iter().zip(exp1).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "{label} row_scale=0.0 modified row 1 stream {s_i}!"
                );
            }

            // U2 step-1 drift_energy & conv_var parity: swap inputs so slot 0 sees c0->c1 and slot 1 sees c1->c0.
            let dot = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
            let l2 = |a: &[f32]| -> f32 { a.iter().map(|x| x * x).sum::<f32>().sqrt() };
            let stats1 = sidecar.predict_and_halt_stats(h_dev.as_ptr(), &[(1, 0), (0, 1)], &stream, &blas).unwrap();
            let exp_drift_0 = (1.0 - dot(&got_c0, &got_c1)).clamp(0.0, 2.0);
            let exp_ema_0: Vec<f32> = got_c0
                .iter()
                .zip(&got_c1)
                .map(|(&prev, &cur)| (1.0 - NCM_EMA_BETA) * prev + NCM_EMA_BETA * cur)
                .collect();
            let exp_conv_0 = (1.0 - l2(&exp_ema_0)).clamp(0.0, 1.0);
            let exp_ema_1: Vec<f32> = got_c1
                .iter()
                .zip(&got_c0)
                .map(|(&prev, &cur)| (1.0 - NCM_EMA_BETA) * prev + NCM_EMA_BETA * cur)
                .collect();
            let exp_conv_1 = (1.0 - l2(&exp_ema_1)).clamp(0.0, 1.0);
            assert!(
                (stats1[0].drift_energy - exp_drift_0).abs() < 1e-5,
                "{label} step-1 slot 0 drift mismatch: got={} exp={exp_drift_0}",
                stats1[0].drift_energy
            );
            assert!(
                (stats1[0].conv_var - exp_conv_0).abs() < 1e-5,
                "{label} step-1 slot 0 conv_var mismatch: got={} exp={exp_conv_0}",
                stats1[0].conv_var
            );
            assert!(
                (stats1[1].drift_energy - exp_drift_0).abs() < 1e-5,
                "{label} step-1 slot 1 drift mismatch: got={} exp={exp_drift_0}",
                stats1[1].drift_energy
            );
            assert!(
                (stats1[1].conv_var - exp_conv_1).abs() < 1e-5,
                "{label} step-1 slot 1 conv_var mismatch: got={} exp={exp_conv_1}",
                stats1[1].conv_var
            );
            let got_ema1 = sidecar.slot_c_ema_to_host(0, &stream).unwrap();
            assert!(max_abs(&got_ema1, &exp_ema_0) < 1e-5, "{label} step-1 slot 0 c_ema mismatch");

            // U2 repeated-concept convergence on slot 0: drift -> 0.0; with beta=0.25, step 2 sits near
            // the 50/50 midpoint (0.5625*c0 + 0.4375*c1) where ||c_ema||_2 dips, then for steps >= 3
            // conv_var matches CPU reference and monotonically decreases toward 0.0.
            let mut ref_ema = exp_ema_0;
            let mut prev_conv = stats1[0].conv_var;
            for rep in 2..=10usize {
                let st_rep = sidecar.predict_and_halt_stats(h_dev.as_ptr(), &[(1, 0)], &stream, &blas).unwrap();
                for (e, &cur) in ref_ema.iter_mut().zip(&got_c1) {
                    *e = (1.0 - NCM_EMA_BETA) * *e + NCM_EMA_BETA * cur;
                }
                let exp_conv = (1.0 - l2(&ref_ema)).clamp(0.0, 1.0);
                assert!(st_rep[0].drift_energy < 1e-5, "{label} step-{rep} repeat drift should be ~0, got {}", st_rep[0].drift_energy);
                assert!(
                    (st_rep[0].conv_var - exp_conv).abs() < 1e-5,
                    "{label} step-{rep} conv_var mismatch: got={} exp={exp_conv}",
                    st_rep[0].conv_var
                );
                if rep >= 3 {
                    assert!(
                        st_rep[0].conv_var <= prev_conv + 1e-5,
                        "{label} step-{rep} conv_var should decrease past midpoint: got={} prev={prev_conv}",
                        st_rep[0].conv_var
                    );
                }
                prev_conv = st_rep[0].conv_var;
            }
            assert!(
                prev_conv < stats1[0].conv_var,
                "{label} conv_var should converge below step-1 after repeated concept: final={prev_conv} step1={}",
                stats1[0].conv_var
            );
            // Reset slot 0 must zero step_count & c_ema so the next step reports step-0 semantics again.
            sidecar.reset_slot(0, &stream).unwrap();
            let stats_reset = sidecar.predict_and_halt_stats(h_dev.as_ptr(), &[(0, 0)], &stream, &blas).unwrap();
            assert_eq!(stats_reset[0].drift_energy, 0.0, "{label} post-reset drift_energy must be 0");
            assert_eq!(stats_reset[0].conv_var, 1.0, "{label} post-reset conv_var must be 1");
        }
    }

    // 2. Full Engine integration: step-0 alpha=0 bitwise identity vs soft_thinking,
    //    non-zero alpha CUDA graph vs eager parity, halt_head via process_logits_with_ncm,
    //    and mixed-batch masking (slot 0 ncm_inject=true, slot 1 ncm_inject=false).
    let bundle_dir = dir.path().join("bundle");
    write_tiny(&bundle_dir, false, QuantRecipe::DuoRate24Gb, LoopMode::UpLoop);

    let make_cfg = |graphs: bool, sidecar: Option<&Path>| EngineConfig {
        spec_snapshots: false,
        ncm_sidecar: sidecar.map(Path::to_path_buf),
        ..config(KvDtype::F16, graphs, true)
    };

    let mut e_base = load(&bundle_dir, make_cfg(true, None));
    let mut e_alpha0 = load(&bundle_dir, make_cfg(true, Some(&p_alpha0)));
    let mut e_eager = load(&bundle_dir, make_cfg(false, Some(&p_bf16)));
    let mut e_graph = load(&bundle_dir, make_cfg(true, Some(&p_bf16)));

    let p = prompt(10, 17);
    let soft_mix = [(3u32, 0.6f32), (9u32, 0.4f32)];

    // Prefill slot 0 and slot 1 identically on all engines.
    for slot in [0usize, 1usize] {
        let seq = [StepSeq { slot, tokens: &p, start_pos: 0, prev: &p[..0], all_logits: false }];
        e_base.forward_seqs(&seq, &opts(1)).unwrap();
        e_alpha0.forward_seqs(&seq, &opts(1)).unwrap();
        e_eager.forward_seqs(&seq, &opts(1)).unwrap();
        e_graph.forward_seqs(&seq, &opts(1)).unwrap();
    }

    // Populate slot_c_hat[0] on e_alpha0 and verify step-0 alpha=0 bitwise identity vs soft_thinking.
    let _ = e_alpha0.predict_and_halt_ncm(&[(0, 0)]).unwrap();
    let mut hist0 = p.clone();
    for step in 0..3usize {
        let pos = hist0.len();
        let seq = [StepSeq { slot: 0, tokens: &[3], start_pos: pos, prev: &hist0, all_logits: false }];
        e_base.forward_seqs_soft(&seq, &[Some(&soft_mix[..])], &opts(1)).unwrap();
        e_alpha0.forward_seqs_soft_ncm(&seq, &[Some(&soft_mix[..])], &[true], &opts(1)).unwrap();
        let lg_soft = e_base.logits_to_host().unwrap();
        let lg_ncm0 = e_alpha0.logits_to_host().unwrap();
        assert!(
            lg_soft.iter().zip(&lg_ncm0).all(|(a, b)| a.to_bits() == b.to_bits()),
            "step {step}: alpha=0 NCM diverged from soft_thinking (max_abs={})",
            max_abs(&lg_soft, &lg_ncm0)
        );
        let _ = e_alpha0.predict_and_halt_ncm(&[(0, 0)]).unwrap();
        hist0.push(3);
    }

    // Reset slot 0 on e_base for clean comparison against non-zero alpha, and verify halt_head via process_logits_with_ncm.
    let h_last_eager = e_eager.last_hidden_to_host().unwrap();
    let ref_c = ref_ncm.predictor(&h_last_eager[..d]);
    let ref_p_halt = ncm_sigmoid(ref_ncm.halt_logit(&h_last_eager[..d], &ref_c));
    let row_req = [RowRequest { row: 0, penalties: &[], mask: None, fetch: Fetch::Argmax }];
    let res_eager = e_eager.process_logits_with_ncm_telemetry(LogitsSource::Main, &row_req, &[Some(0)]).unwrap();
    let res_graph = e_graph.process_logits_with_ncm_telemetry(LogitsSource::Main, &row_req, &[Some(0)]).unwrap();
    let t_eager = res_eager[0].2.expect("expected telemetry from process_logits_with_ncm_telemetry");
    let t_graph = res_graph[0].2.expect("expected telemetry from process_logits_with_ncm_telemetry");
    assert!(
        (t_eager.p_halt - ref_p_halt).abs() < 1e-2,
        "process_logits_with_ncm_telemetry p_halt mismatch: got={} ref={ref_p_halt}",
        t_eager.p_halt
    );
    assert!((t_eager.p_halt - t_graph.p_halt).abs() < 1e-4, "graph vs eager p_halt mismatch");
    assert_eq!(t_eager.drift_energy, 0.0, "step-0 engine drift_energy must be 0");
    assert_eq!(t_eager.conv_var, 1.0, "step-0 engine conv_var must be 1");
    assert_eq!(t_graph.drift_energy, 0.0, "step-0 graph drift_energy must be 0");
    assert_eq!(t_graph.conv_var, 1.0, "step-0 graph conv_var must be 1");
    // Mixed batch decode: slot 0 = soft + ncm_inject=true, slot 1 = discrete + ncm_inject=false.
    let v = arch.vocab_size;
    let mut hist_s0 = p.clone();
    let mut hist_s1 = p.clone();
    for step in 0..3usize {
        let seq_mixed = [
            StepSeq { slot: 0, tokens: &[3], start_pos: hist_s0.len(), prev: &hist_s0, all_logits: false },
            StepSeq { slot: 1, tokens: &[7], start_pos: hist_s1.len(), prev: &hist_s1, all_logits: false },
        ];
        let soft_mixed = [Some(&soft_mix[..]), None];
        let ncm_mixed = [true, false];
        e_eager.forward_seqs_soft_ncm(&seq_mixed, &soft_mixed, &ncm_mixed, &opts(1)).unwrap();
        e_graph.forward_seqs_soft_ncm(&seq_mixed, &soft_mixed, &ncm_mixed, &opts(1)).unwrap();
        let lg_eager = e_eager.logits_to_host().unwrap();
        let lg_graph = e_graph.logits_to_host().unwrap();
        assert!(lg_graph.iter().all(|x| x.is_finite()), "step {step}: non-finite NCM graph logits");
        let ge_rel = max_rel(&lg_eager, &lg_graph);
        assert!(ge_rel < 1e-4, "step {step}: NCM CUDA graph vs eager rel={ge_rel}");

        // Slot 1 (ncm_inject=false) must match solo discrete forward on e_base!
        let lg_disc1 = forward_logits(&mut e_base, 1, &[7], hist_s1.len(), &hist_s1, false, opts(1));
        let slot1_rel = max_rel(&lg_graph[v..2 * v], &lg_disc1);
        assert!(slot1_rel < 1e-4, "step {step}: mixed-batch discrete slot 1 contaminated by slot 0 NCM (rel={slot1_rel})");

        // Slot 0 (ncm_inject=true, alpha=0.35) must visibly differ from slot 0 at alpha=0 on step 0.
        if step == 0 {
            let seq0 = [StepSeq { slot: 0, tokens: &[3], start_pos: p.len(), prev: &p, all_logits: false }];
            // Compare against alpha=0 step 0 using a fresh slot 2 on e_base.
            e_base.forward_seqs(&[StepSeq { slot: 2, tokens: &p, start_pos: 0, prev: &[], all_logits: false }], &opts(1)).unwrap();
            e_base.forward_seqs_soft(&[StepSeq { slot: 2, ..seq0[0] }], &[Some(&soft_mix[..])], &opts(1)).unwrap();
            let lg_soft0 = e_base.logits_to_host().unwrap();
            let diff = max_abs(&lg_graph[..v], &lg_soft0);
            assert!(diff > 1e-3, "non-zero alpha=0.35 NCM injection had no observable effect (diff={diff})");
        }

        // Advance c_hat for slot 0 only via process_logits_with_ncm.
        let reqs = [
            RowRequest { row: 0, penalties: &[], mask: None, fetch: Fetch::Argmax },
            RowRequest { row: 1, penalties: &[], mask: None, fetch: Fetch::Argmax },
        ];
        let r_e = e_eager.process_logits_with_ncm_telemetry(LogitsSource::Main, &reqs, &[Some(0), None]).unwrap();
        let r_g = e_graph.process_logits_with_ncm_telemetry(LogitsSource::Main, &reqs, &[Some(0), None]).unwrap();
        let te = r_e[0].2.expect("eager slot 0 telemetry");
        let tg = r_g[0].2.expect("graph slot 0 telemetry");
        assert!(r_e[1].2.is_none() && r_g[1].2.is_none());
        assert!((0.0..=2.0).contains(&te.drift_energy) && (0.0..=1.0).contains(&te.conv_var));
        assert!((te.drift_energy - tg.drift_energy).abs() < 1e-3, "step {step}: eager vs graph drift mismatch");
        assert!((te.conv_var - tg.conv_var).abs() < 1e-3, "step {step}: eager vs graph conv_var mismatch");
        hist_s0.push(3);
        hist_s1.push(7);
    }
}

#[test]
fn nvfp4_g16_cuda_kernels_and_engine_parity() {
    use zinfer::cuda::ffi::{
        ZF_Q_NVFP4_G16, ZfExpertWeight, ZfWeight, zf_dequant_weight, zf_linear, zf_moe_down,
        zf_moe_down_grouped, zf_moe_gate_up_swiglu, zf_moe_gate_up_swiglu_grouped,
        zf_moe_group_experts,
    };
    use zinfer::cuda::runtime::{DeviceBuffer, Stream};
    use zinfer::model::ple::fp8_e4m3_to_f32;

    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    select_device(gpu(), None).unwrap();
    let stream = Stream::new().unwrap();

    // Exact E2M1 LUT matching hardware cvt.rn.f16x2.e2m1x2 (sign bit 3, exp bits 2:1, man bit 0).
    const E2M1: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let dequant_nvfp4_row = |qrow: &[u8], srow: &[u8], s2: f32, k: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; k];
        for g in 0..(k / 16) {
            let sc = fp8_e4m3_to_f32(srow[g]) * s2;
            for j in 0..8 {
                let b = qrow[g * 8 + j];
                out[g * 16 + 2 * j] = E2M1[(b & 0x0F) as usize] * sc;
                out[g * 16 + 2 * j + 1] = E2M1[(b >> 4) as usize] * sc;
            }
        }
        out
    };

    // Exercise exact Qwen4-35B-A3B-NVFP4 fast-path dimensions: D=2048, I=512, E=4, T=5, topk=2.
    let (e_cnt, d_dim, i_dim, t_toks, topk) = (4usize, 2048usize, 512usize, 5usize, 2usize);
    let pairs = t_toks * topk;
    let mut seed: u64 = 0x517cc1b727220a95;
    let mut next_u32 = || -> u32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 32) as u32
    };
    let mut make_q_s = |rows: usize, k: usize| -> (Vec<u8>, Vec<u8>) {
        let mut q = vec![0u8; rows * (k / 2)];
        for b in &mut q {
            *b = (next_u32() & 0xFF) as u8;
        }
        let mut s = vec![0u8; rows * (k / 16)];
        for sc in &mut s {
            // Normal positive FP8 E4M3 values in [0x20..0x48] (0.125 .. 4.0)
            *sc = 0x20 + ((next_u32() % 40) as u8);
        }
        (q, s)
    };

    // 1. zf_dequant_weight (FP32) + zf_linear parity (N=64, K=2048)
    let (lin_n, lin_k) = (64usize, 2048usize);
    let (lin_q, lin_s) = make_q_s(lin_n, lin_k);
    let lin_s2 = [0.0137f32];
    let x_host: Vec<f32> = (0..t_toks * lin_k).map(|idx| ((idx * 17 % 41) as f32 - 20.0) * 0.03).collect();

    let d_lin_q = DeviceBuffer::from_slice(&lin_q).unwrap();
    let d_lin_s = DeviceBuffer::from_slice(&lin_s).unwrap();
    let d_lin_s2 = DeviceBuffer::from_slice(&lin_s2).unwrap();
    let d_x = DeviceBuffer::from_slice(&x_host).unwrap();
    let d_deq = DeviceBuffer::alloc(lin_n * lin_k * 4).unwrap();
    let d_y = DeviceBuffer::alloc(t_toks * lin_n * 4).unwrap();

    let w_lin = ZfWeight {
        data: d_lin_q.ptr(),
        scales: d_lin_s.ptr(),
        scale2: d_lin_s2.as_ptr(),
        qtype: ZF_Q_NVFP4_G16,
        n: lin_n as i32,
        k: lin_k as i32,
        _pad: 0,
    };
    unsafe {
        assert_eq!(zf_dequant_weight(w_lin, d_deq.as_ptr(), stream.raw()), 0);
        assert_eq!(zf_linear(d_x.as_ptr(), lin_k as i32, w_lin, d_y.as_ptr(), lin_n as i32, t_toks as i32, 0, stream.raw()), 0);
    }
    let mut deq_f32 = vec![0.0f32; lin_n * lin_k];
    let mut y_got = vec![0.0f32; t_toks * lin_n];
    unsafe {
        stream.d2h(deq_f32.as_mut_ptr().cast(), d_deq.ptr(), deq_f32.len() * 4).unwrap();
        stream.d2h(y_got.as_mut_ptr().cast(), d_y.ptr(), y_got.len() * 4).unwrap();
    }
    stream.synchronize().unwrap();

    let mut w_ref = vec![0.0f32; lin_n * lin_k];
    let mut max_deq_err = 0.0f32;
    for r in 0..lin_n {
        let row = dequant_nvfp4_row(&lin_q[r * (lin_k / 2)..(r + 1) * (lin_k / 2)], &lin_s[r * (lin_k / 16)..(r + 1) * (lin_k / 16)], lin_s2[0], lin_k);
        for c in 0..lin_k {
            let expected = row[c];
            w_ref[r * lin_k + c] = expected;
            max_deq_err = max_deq_err.max((deq_f32[r * lin_k + c] - expected).abs());
        }
    }
    assert!(max_deq_err < 1e-6, "NVFP4 FP32 dequant max error too high: {max_deq_err}");

    let mut y_ref = vec![0.0f32; t_toks * lin_n];
    for t in 0..t_toks {
        for r in 0..lin_n {
            let mut acc = 0.0f32;
            for c in 0..lin_k {
                acc += x_host[t * lin_k + c] * w_ref[r * lin_k + c];
            }
            y_ref[t * lin_n + r] = acc;
        }
    }
    assert!(max_rel(&y_ref, &y_got) < 5e-4, "NVFP4 zf_linear rel err = {}", max_rel(&y_ref, &y_got));

    // 2. MoE gate_up_swiglu (K=2048, I=512, distinct gate vs up scale2[2*e+0] != scale2[2*e+1]) + down (K=512, D=2048)
    let (gu_q, gu_s) = make_q_s(e_cnt * 2 * i_dim, d_dim);
    let gu_s2: Vec<f32> = (0..e_cnt).flat_map(|e| [0.007 + e as f32 * 0.002, 0.023 + e as f32 * 0.003]).collect();
    let (dn_q, dn_s) = make_q_s(e_cnt * d_dim, i_dim);
    let dn_s2: Vec<f32> = (0..e_cnt).map(|e| 0.011 + e as f32 * 0.004).collect();

    let experts_host: Vec<i32> = vec![0, 2, 1, 0, 3, 1, 2, 3, 0, 1]; // T=5, topk=2
    let d_gu_q = DeviceBuffer::from_slice(&gu_q).unwrap();
    let d_gu_s = DeviceBuffer::from_slice(&gu_s).unwrap();
    let d_gu_s2 = DeviceBuffer::from_slice(&gu_s2).unwrap();
    let d_dn_q = DeviceBuffer::from_slice(&dn_q).unwrap();
    let d_dn_s = DeviceBuffer::from_slice(&dn_s).unwrap();
    let d_dn_s2 = DeviceBuffer::from_slice(&dn_s2).unwrap();
    let d_exp = DeviceBuffer::from_slice(&experts_host).unwrap();

    let d_u_exp = DeviceBuffer::alloc(e_cnt * 4).unwrap();
    let d_u_off = DeviceBuffer::alloc(e_cnt * 4).unwrap();
    let d_u_cnt = DeviceBuffer::alloc(e_cnt * 4).unwrap();
    let d_u_pairs = DeviceBuffer::alloc(pairs * 4).unwrap();
    let d_u_num = DeviceBuffer::alloc(4).unwrap();

    let d_mid_u = DeviceBuffer::alloc(pairs * i_dim * 4).unwrap();
    let d_mid_g = DeviceBuffer::alloc(pairs * i_dim * 4).unwrap();
    let d_out_u = DeviceBuffer::alloc(pairs * d_dim * 4).unwrap();
    let d_out_g = DeviceBuffer::alloc(pairs * d_dim * 4).unwrap();

    let w_gu = ZfExpertWeight {
        data: d_gu_q.ptr(),
        scales: d_gu_s.ptr(),
        scale2: d_gu_s2.as_ptr(),
        qtype: ZF_Q_NVFP4_G16,
        n_experts: e_cnt as i32,
        n: (2 * i_dim) as i32,
        k: d_dim as i32,
    };
    let w_dn = ZfExpertWeight {
        data: d_dn_q.ptr(),
        scales: d_dn_s.ptr(),
        scale2: d_dn_s2.as_ptr(),
        qtype: ZF_Q_NVFP4_G16,
        n_experts: e_cnt as i32,
        n: d_dim as i32,
        k: i_dim as i32,
    };
    unsafe {
        assert_eq!(
            zf_moe_group_experts(
                d_exp.as_ptr(), pairs as i32, e_cnt as i32,
                d_u_exp.as_ptr(), d_u_off.as_ptr(), d_u_cnt.as_ptr(), d_u_pairs.as_ptr(), d_u_num.as_ptr(),
                stream.raw(),
            ),
            0
        );
        assert_eq!(zf_moe_gate_up_swiglu(d_x.as_ptr(), d_dim as i32, t_toks as i32, d_exp.as_ptr(), topk as i32, w_gu, d_mid_u.as_ptr(), stream.raw()), 0);
        assert_eq!(
            zf_moe_gate_up_swiglu_grouped(
                d_x.as_ptr(), d_dim as i32, std::ptr::null(), std::ptr::null(),
                t_toks as i32, topk as i32, w_gu,
                d_u_exp.as_ptr(), d_u_off.as_ptr(), d_u_cnt.as_ptr(), d_u_pairs.as_ptr(), d_u_num.as_ptr(),
                d_mid_g.as_ptr(), stream.raw(),
            ),
            0
        );
        assert_eq!(zf_moe_down(d_mid_u.as_ptr(), t_toks as i32, d_exp.as_ptr(), topk as i32, w_dn, d_out_u.as_ptr(), stream.raw()), 0);
        assert_eq!(
            zf_moe_down_grouped(
                d_mid_g.as_ptr(), std::ptr::null(), std::ptr::null(),
                t_toks as i32, topk as i32, w_dn,
                d_u_exp.as_ptr(), d_u_off.as_ptr(), d_u_cnt.as_ptr(), d_u_pairs.as_ptr(), d_u_num.as_ptr(),
                d_out_g.as_ptr(), stream.raw(),
            ),
            0
        );
    }

    let mut mid_u = vec![0.0f32; pairs * i_dim];
    let mut mid_g = vec![0.0f32; pairs * i_dim];
    let mut out_u = vec![0.0f32; pairs * d_dim];
    let mut out_g = vec![0.0f32; pairs * d_dim];
    unsafe {
        stream.d2h(mid_u.as_mut_ptr().cast(), d_mid_u.ptr(), mid_u.len() * 4).unwrap();
        stream.d2h(mid_g.as_mut_ptr().cast(), d_mid_g.ptr(), mid_g.len() * 4).unwrap();
        stream.d2h(out_u.as_mut_ptr().cast(), d_out_u.ptr(), out_u.len() * 4).unwrap();
        stream.d2h(out_g.as_mut_ptr().cast(), d_out_g.ptr(), out_g.len() * 4).unwrap();
    }
    stream.synchronize().unwrap();

    // CPU exact reference for SwiGLU gate_up + down (per-pair)
    let mut mid_ref = vec![0.0f32; pairs * i_dim];
    for t in 0..t_toks {
        for s in 0..topk {
            let p = t * topk + s;
            let e = experts_host[p] as usize;
            let s2_g = gu_s2[2 * e];
            let s2_u = gu_s2[2 * e + 1];
            for r in 0..i_dim {
                let row_g = (e * 2 * i_dim) + r;
                let row_u = (e * 2 * i_dim) + i_dim + r;
                let wg = dequant_nvfp4_row(&gu_q[row_g * (d_dim / 2)..(row_g + 1) * (d_dim / 2)], &gu_s[row_g * (d_dim / 16)..(row_g + 1) * (d_dim / 16)], s2_g, d_dim);
                let wu = dequant_nvfp4_row(&gu_q[row_u * (d_dim / 2)..(row_u + 1) * (d_dim / 2)], &gu_s[row_u * (d_dim / 16)..(row_u + 1) * (d_dim / 16)], s2_u, d_dim);
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for c in 0..d_dim {
                    let xv = x_host[t * d_dim + c];
                    g += xv * wg[c];
                    u += xv * wu[c];
                }
                let silu = g / (1.0 + (-g).exp());
                mid_ref[p * i_dim + r] = silu * u;
            }
        }
    }
    assert!(max_rel(&mid_ref, &mid_u) < 5e-4, "NVFP4 gate_up ungrouped rel err = {}", max_rel(&mid_ref, &mid_u));
    assert!(max_rel(&mid_ref, &mid_g) < 5e-4, "NVFP4 gate_up grouped (fast K=2048) rel err = {}", max_rel(&mid_ref, &mid_g));

    let mut out_ref = vec![0.0f32; pairs * d_dim];
    for p in 0..pairs {
        let e = experts_host[p] as usize;
        for r in 0..d_dim {
            let row = e * d_dim + r;
            let wd = dequant_nvfp4_row(&dn_q[row * (i_dim / 2)..(row + 1) * (i_dim / 2)], &dn_s[row * (i_dim / 16)..(row + 1) * (i_dim / 16)], dn_s2[e], i_dim);
            let mut acc = 0.0f32;
            for c in 0..i_dim {
                acc += mid_ref[p * i_dim + c] * wd[c];
            }
            out_ref[p * d_dim + r] = acc;
        }
    }
    assert!(max_rel(&out_ref, &out_u) < 5e-4, "NVFP4 down ungrouped rel err = {}", max_rel(&out_ref, &out_u));
    assert!(max_rel(&out_ref, &out_g) < 5e-4, "NVFP4 down grouped (fast K=512) rel err = {}", max_rel(&out_ref, &out_g));

    // 3. Full synthetic NVFP4 Engine forward: single-shot vs chunked decode + CUDA graph parity.
    let dir = tempfile::tempdir().unwrap();
    write_tiny(dir.path(), false, QuantRecipe::Nvfp4, LoopMode::UpLoop);
    let mut e_eager = load(dir.path(), config(KvDtype::SealKv3, false, true));
    let mut e_graph = load(dir.path(), config(KvDtype::SealKv3, true, true));
    let toks = prompt(40, 29);
    let full = forward_logits(&mut e_eager, 0, &toks, 0, &[], false, opts(1));
    assert!(full.iter().all(|x| x.is_finite()));
    let _ = forward_logits(&mut e_graph, 0, &toks[..39], 0, &[], false, opts(1));
    let step = forward_logits(&mut e_graph, 0, &toks[39..40], 39, &toks[..39], false, opts(1));
    assert!(step.iter().all(|x| x.is_finite()));
    assert!(max_rel(last_row(&full, e_eager.arch.vocab_size), &step) < 5e-3, "NVFP4 Engine eager vs CUDA-graph decode mismatch");
}

