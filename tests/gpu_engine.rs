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
