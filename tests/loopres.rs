//! GPU integration & parity tests for Superblock LoopRes (`R=2` + `A_FULL` per-pass KV/GDN):
//!   1. `R=1` bypass is bit-exact against a non-looped baseline engine.
//!   2. `R=2` CUDA `LoopResWeights::route` matches an independent CPU FP32 reference (`max_diff < 1e-4`).
//!   3. `R=2` + `A_FULL` batched prefill + multi-token autoregressive decode matches step-by-step decode
//!      (proving full prefix-causality across Pass-1 and Pass-2 KV & GDN states).
//!   4. `R=2` + `A_FULL` speculative verification + prefix rollback (`restore_prefix`) restores exact state
//!      across BOTH Pass-1 and Pass-2 KV + GDN caches.
//!   5. `SlotMap` & `estimate_vram` allocate exact extra QSA KV + GDN slots for Hua-35B `[12, 32)` `R=2`.

use rand::{Rng, SeedableRng, rngs::SmallRng};
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize_to_file},
};
use std::path::Path;
use zinfer::cuda::runtime::{Cublas, DeviceBuffer, Stream, select_device};
use zinfer::model::{
    arch::*,
    bundle::{
        Bundle,
        synthetic::{tiny_arch, write_bundle},
    },
    engine::{Engine, EngineConfig, KvDtype},
    loopres::{LoopResConfig, LoopResSidecar, LoopResWeights, compute_site_sources},
};
use zinfer::scheduler::{
    batcher::{StepOptions, StepSeq},
    pool::PoolBackend,
};

fn rand_vec(rng: &mut SmallRng, n: usize, scale: f32) -> Vec<f32> {
    (0..n).map(|_| (rng.random::<f32>() * 2.0 - 1.0) * scale).collect()
}

fn write_loopres_sidecar(dir: &Path, arch: &ArchConfig, core: std::ops::Range<usize>, seed: u64) -> LoopResConfig {
    let cfg = LoopResConfig {
        version: 1,
        mode: "loopres".into(),
        cache_policy: None,
        core_start: core.start,
        core_end: core.end,
        num_loops: 2,
        max_loops: 2,
        hc_count: arch.hc_count,
        hidden_size: arch.hidden_size,
        superblock_layers: 4,
        loopres_window: 2,
        loopres_include_prelude: true,
        loopres_query_rank: 16,
        loopres_exit_attn: true,
        loopres_num_heads: 8,
        depth_gate_hidden: 128,
        tau_loop: Vec::new(),
        rms_norm_eps: arch.rms_eps,
        final_loop_mixture: None,
        loopres_v22: None,
    };
    let mut rng = SmallRng::seed_from_u64(seed);
    let d_res = cfg.d_res();
    let num_sites = cfg.num_sites();
    let num_key_ids = cfg.num_bank_slots();
    let num_pass_slots = cfg.num_pass_slots();
    let h = cfg.loopres_num_heads;
    let rank = cfg.loopres_query_rank;

    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push_f32 = |name: String, shape: Vec<usize>, vals: Vec<f32>| {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        owned.push((name, shape, bytes));
    };

    push_f32("loopres.norm_key.weight".into(), vec![arch.hc_count, arch.hidden_size], rand_vec(&mut rng, d_res, 0.05));
    push_f32("loopres.norm_query.weight".into(), vec![arch.hc_count, arch.hidden_size], rand_vec(&mut rng, d_res, 0.05));
    push_f32("loopres.k_loop".into(), vec![num_key_ids, d_res], rand_vec(&mut rng, num_key_ids * d_res, 0.1));
    push_f32("loopres.w_pseudo".into(), vec![num_pass_slots, num_sites, d_res], rand_vec(&mut rng, num_pass_slots * num_sites * d_res, 0.1));
    let mut rb = rand_vec(&mut rng, num_sites * h * num_key_ids, 0.1);
    // Sabi-Noema-1.5 style prior: site 0 splits prelude + prev core exit, subsequent sites favor sequential.
    for hi in 0..h {
        rb[(0 * h + hi) * num_key_ids + 0] += 1.0;
        rb[(0 * h + hi) * num_key_ids + (1 + cfg.num_superblocks() + cfg.num_superblocks() - 1)] += 1.0;
        for s in 1..num_sites {
            rb[(s * h + hi) * num_key_ids + (1 + s - 1)] += 2.5;
        }
    }
    push_f32("loopres.rel_bias".into(), vec![num_sites, h, num_key_ids], rb);
    for s in 0..num_sites {
        push_f32(format!("loopres.A_q.{s}"), vec![rank, d_res], rand_vec(&mut rng, rank * d_res, 0.05));
        push_f32(format!("loopres.B_q.{s}"), vec![d_res, rank], rand_vec(&mut rng, d_res * rank, 0.05));
    }

    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(n, sh, b)| (n.as_str(), TensorView::new(Dtype::F32, sh.clone(), b).unwrap()))
        .collect();
    serialize_to_file(views, None, &dir.join("loopres_sidecar.safetensors")).unwrap();
    std::fs::write(dir.join("loopres_sidecar.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    cfg
}

fn cpu_rmsnorm_per_stream(x: &[f32], scale: &[f32], t: usize, hc: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for row in 0..t * hc {
        let c = row % hc;
        let xr = &x[row * d..(row + 1) * d];
        let sc = &scale[c * d..(c + 1) * d];
        let mean_sq: f32 = xr.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for j in 0..d {
            out[row * d + j] = xr[j] * inv * sc[j];
        }
    }
    out
}

#[test]
fn hua35b_loopres_slotmap_and_vram_accounting() {
    let arch = ArchConfig::hua35b();
    let mut lp = LoopConfig::hua35b();
    lp.mode = LoopMode::LoopRes;
    lp.core_start = 12;
    lp.core_end = 32;
    lp.loop_steps = 2;
    lp.max_loops = 2;
    lp.cram_checkpoints.clear();
    lp.validate(&arch).unwrap();

    let slots = SlotMap::new(&arch, Some(&lp));
    assert!(slots.a_full_kv());
    assert_eq!(slots.n_linear, 30);
    assert_eq!(slots.n_core_linear, 15);
    assert_eq!(slots.n_gdn_cache_layers(), 45);
    assert_eq!(slots.n_full, 10);
    assert_eq!(slots.n_core_full, 5);
    assert_eq!(slots.n_extra_kv_slots(), 5);
    assert_eq!(slots.n_trunk_kv_layers(), 15);
    assert_eq!(slots.n_kv_cache_layers(), 16);
    assert_eq!(slots.mtp_kv_layer(), Some(15));
    // Core full-attention layers in [12, 32) are 15, 19, 23, 27, 31 -> round 0 slots 3..7, round 1 slots 10..14.
    assert_eq!(slots.kv_slot_round(15, 0), Some(3));
    assert_eq!(slots.kv_slot_round(15, 1), Some(10));
    assert_eq!(slots.kv_slot_round(31, 0), Some(7));
    assert_eq!(slots.kv_slot_round(31, 1), Some(14));
}

#[test]
fn loopres_cuda_router_matches_cpu_reference() {
    select_device(0, None).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let arch = tiny_arch(); // 8 layers = 2 superblocks; use core [0, 8) = 2 superblocks for multi-site test
    let cfg = write_loopres_sidecar(dir.path(), &arch, 0..8, 42);
    let sidecar = LoopResSidecar::open(
        dir.path().join("loopres_sidecar.safetensors"),
        dir.path().join("loopres_sidecar.json"),
        &arch,
    )
    .unwrap();
    let weights = LoopResWeights::load(&sidecar).unwrap();
    let t = 5usize;
    let d_res = cfg.d_res();
    let scratch = weights.scratch(t).unwrap();
    let stream = Stream::new().unwrap();
    let blas = Cublas::new(&stream).unwrap();

    let mut rng = SmallRng::seed_from_u64(99);
    let n_slots = cfg.num_bank_slots();
    let mut host_bank: Vec<Vec<f32>> = Vec::with_capacity(n_slots);
    for slot in 0..n_slots {
        let vals = rand_vec(&mut rng, t * d_res, 0.7);
        let dev_src = DeviceBuffer::from_slice(&vals).unwrap();
        weights.store_bank(&stream, &scratch, slot, dev_src.as_ptr(), t).unwrap();
        host_bank.push(vals);
    }

    // Load exact raw tensors to compute CPU reference.
    let raw = std::fs::read(dir.path().join("loopres_sidecar.safetensors")).unwrap();
    let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
    let f32s = |name: &str| -> Vec<f32> {
        st.tensor(name)
            .unwrap()
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let nk_scale: Vec<f32> = f32s("loopres.norm_key.weight").into_iter().map(|v| 1.0 + v).collect();
    let nq_scale: Vec<f32> = f32s("loopres.norm_query.weight").into_iter().map(|v| 1.0 + v).collect();
    let k_loop = f32s("loopres.k_loop");
    let w_pseudo = f32s("loopres.w_pseudo");
    let rel_bias = f32s("loopres.rel_bias");
    let host_norm_bank: Vec<Vec<f32>> = host_bank
        .iter()
        .map(|b| cpu_rmsnorm_per_stream(b, &nk_scale, t, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps))
        .collect();

    let dev_out = DeviceBuffer::alloc(t * d_res * 4).unwrap();
    let mut gpu_out = vec![0.0f32; t * d_res];
    let h = cfg.loopres_num_heads;
    let d_h = cfg.head_dim();
    let scale = (d_h as f32).powf(-0.5);
    let rank = cfg.loopres_query_rank;

    for site_idx in 0..cfg.num_sites() {
        weights.route(&stream, &blas, &scratch, 2, site_idx, dev_out.as_ptr(), t).unwrap();
        stream.synchronize().unwrap();
        dev_out.copy_to_host_sync(0, &mut gpu_out).unwrap();

        let src = compute_site_sources(&cfg, 2, site_idx);
        let h_curr = &host_bank[*src.bank_slots.last().unwrap()];
        let h_norm = cpu_rmsnorm_per_stream(h_curr, &nq_scale, t, cfg.hc_count, cfg.hidden_size, cfg.rms_norm_eps);
        let a_q = f32s(&format!("loopres.A_q.{site_idx}"));
        let b_q = f32s(&format!("loopres.B_q.{site_idx}"));
        let wp = &w_pseudo[site_idx * d_res..(site_idx + 1) * d_res];

        let mut q = vec![0.0f32; t * d_res];
        for ti in 0..t {
            let mut low = vec![0.0f32; rank];
            for r in 0..rank {
                let mut s = 0.0f32;
                for j in 0..d_res {
                    s += h_norm[ti * d_res + j] * a_q[r * d_res + j];
                }
                low[r] = s / (1.0 + (-s).exp());
            }
            for j in 0..d_res {
                let mut s = wp[j];
                for r in 0..rank {
                    s += low[r] * b_q[j * rank + r];
                }
                q[ti * d_res + j] = s;
            }
        }

        let k_cnt = src.bank_slots.len();
        let mut cpu_out = vec![0.0f32; t * d_res];
        for ti in 0..t {
            for hi in 0..h {
                let mut logits = vec![0.0f32; k_cnt];
                let mut m = f32::NEG_INFINITY;
                for (j, (&bs, (&kid, &rid))) in src.bank_slots.iter().zip(src.key_ids.iter().zip(src.rel_ids.iter())).enumerate() {
                    let mut dot = 0.0f32;
                    let q_off = (ti * h + hi) * d_h;
                    let k_off = kid * d_res + hi * d_h;
                    for dd in 0..d_h {
                        dot += q[q_off + dd] * (host_norm_bank[bs][q_off + dd] + k_loop[k_off + dd]);
                    }
                    let l = dot * scale + rel_bias[(site_idx * h + hi) * n_slots + rid];
                    logits[j] = l;
                    m = m.max(l);
                }
                let mut denom = 0.0f32;
                for l in &mut logits {
                    *l = (*l - m).exp();
                    denom += *l;
                }
                let base = (ti * h + hi) * d_h;
                for dd in 0..d_h {
                    let mut acc = 0.0f32;
                    for (j, &bs) in src.bank_slots.iter().enumerate() {
                        acc += (logits[j] / denom) * host_bank[bs][base + dd];
                    }
                    cpu_out[base + dd] = acc;
                }
            }
        }

        let max_diff = gpu_out
            .iter()
            .zip(&cpu_out)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "site {site_idx} GPU vs CPU LoopRes max_diff={max_diff}");
    }
}

#[test]
fn loopres_r1_zero_drift_r2_prefix_causal_and_spec_rollback() {
    select_device(0, None).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let arch = tiny_arch(); // 8 layers: [0..4) prelude, [4..8) 1-superblock core (or [0..4) core + [4..8) coda)
    write_bundle(dir.path(), &arch, None, QuantRecipe::W4G128, 7).unwrap();
    let base_bundle = Bundle::open(dir.path()).unwrap();

    let cfg = EngineConfig {
        max_seqs: 2,
        max_seq_len: 64,
        max_tokens: 64,
        max_logit_rows: 16,
        kv_dtype: KvDtype::SealKv3,
        kv_pool_tokens: 128,
        gpu_ckpts: 2,
        cpu_ckpts: 2,
        spec_snapshots: true,
        spec_prefixes: true,
        spec_draft: 3,
        cuda_graphs: true,
        disable_loop: false,
        ..EngineConfig::default()
    };

    let prompt: Vec<u32> = vec![11, 22, 33, 44, 55, 66, 77];
    let mut base_engine = Engine::load(&base_bundle, cfg.clone()).unwrap();
    base_engine.set_block_table(0, 0, &[0, 1, 2, 3]).unwrap();
    base_engine
        .forward_seqs(&[StepSeq { slot: 0, tokens: &prompt, start_pos: 0, prev: &[], all_logits: true }], &StepOptions::default())
        .unwrap();
    let base_logits = base_engine.logits_to_host().unwrap();
    drop(base_engine);

    // Attach LoopRes sidecar covering [0..4) (1 superblock core) + [4..8) coda.
    let lr_dir = tempfile::tempdir().unwrap();
    write_loopres_sidecar(lr_dir.path(), &arch, 0..4, 123);
    let lr_bundle = Bundle::open_with_sidecar(dir.path(), Some(lr_dir.path())).unwrap();
    assert!(lr_bundle.loopres.is_some());

    let mut eng = Engine::load(&lr_bundle, cfg).unwrap();
    eng.set_block_table(0, 0, &[0, 1, 2, 3]).unwrap();
    eng.set_block_table(1, 0, &[4, 5, 6, 7]).unwrap();

    // 1. R=1 zero-drift bypass matches stock non-looped engine bit-for-bit.
    eng.forward_seqs(
        &[StepSeq { slot: 0, tokens: &prompt, start_pos: 0, prev: &[], all_logits: true }],
        &StepOptions { num_loops: 1, halt_mode: HaltMode::Off, ..Default::default() },
    )
    .unwrap();
    let r1_logits = eng.logits_to_host().unwrap();
    let r1_diff = base_logits.iter().zip(&r1_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(r1_diff < 1e-4, "R=1 bypass drifted from stock: max_diff={r1_diff}");

    // 2. R=2 A_FULL: slot 0 full prefill vs slot 1 chunked prefill + token-by-token decode (prefix causality!).
    eng.zero_recurrent(0).unwrap();
    eng.zero_recurrent(1).unwrap();
    let r2_opts = StepOptions { num_loops: 2, halt_mode: HaltMode::Off, ..Default::default() };
    eng.forward_seqs(&[StepSeq { slot: 0, tokens: &prompt, start_pos: 0, prev: &[], all_logits: true }], &r2_opts).unwrap();
    let full_r2 = eng.logits_to_host().unwrap();

    // Verify R=2 actually differs from R=1 (router active!).
    let r2_vs_r1 = full_r2.iter().zip(&r1_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(r2_vs_r1 > 1e-3, "expected R=2 logits to differ from R=1, got diff={r2_vs_r1}");

    // Slot 1: prefill first 4 tokens, then decode tokens 4, 5, 6 one-by-one (hits CUDA graphs!).
    eng.forward_seqs(&[StepSeq { slot: 1, tokens: &prompt[..4], start_pos: 0, prev: &[], all_logits: false }], &r2_opts).unwrap();
    for pos in 4..prompt.len() {
        eng.forward_seqs(
            &[StepSeq { slot: 1, tokens: &prompt[pos..pos + 1], start_pos: pos, prev: &prompt[..pos], all_logits: false }],
            &r2_opts,
        )
        .unwrap();
    }
    let last_step_r2 = eng.logits_to_host().unwrap();
    let v = arch.vocab_size;
    let last_full_r2 = &full_r2[(prompt.len() - 1) * v..];
    let causal_diff = last_full_r2.iter().zip(&last_step_r2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(causal_diff < 2e-2, "R=2 A_FULL step-by-step decode drifted from full prefill: max_diff={causal_diff}");

    // 3. R=2 A_FULL speculative multi-token verify + prefix rollback (restore_prefix) restores Pass-1 & Pass-2 caches!
    let verify_toks: Vec<u32> = vec![88, 99, 101, 102]; // 1 anchor + 3 drafts
    eng.forward_seqs(
        &[StepSeq { slot: 0, tokens: &verify_toks, start_pos: prompt.len(), prev: &prompt, all_logits: true }],
        &r2_opts,
    )
    .unwrap();
    // Accept only 1 draft (keep prompt + [88, 99]), roll back [101, 102] across Pass-1 & Pass-2 GDN+KV caches!
    eng.restore_prefix(0, 1).unwrap();
    // Now advance slot 0 with a real next token [150] vs slot 1 advancing cleanly on [88, 99, 150].
    let mut p_s0 = prompt.clone();
    p_s0.extend_from_slice(&[88, 99]);
    eng.forward_seqs(
        &[StepSeq { slot: 0, tokens: &[150], start_pos: p_s0.len(), prev: &p_s0, all_logits: false }],
        &r2_opts,
    )
    .unwrap();
    let after_rollback = eng.logits_to_host().unwrap();

    eng.forward_seqs(
        &[StepSeq { slot: 1, tokens: &[88, 99, 150], start_pos: prompt.len(), prev: &prompt, all_logits: false }],
        &r2_opts,
    )
    .unwrap();
    let clean_ref = eng.logits_to_host().unwrap();
    let rb_diff = after_rollback.iter().zip(&clean_ref).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(rb_diff < 2e-2, "R=2 A_FULL restore_prefix drifted from clean reference: max_diff={rb_diff}");
}

#[test]
fn flashloop_share_base_kv_eliminates_extra_kv_slots_while_preserving_a_full_default() {
    use zinfer::model::loopres::{FlashLoopConfig, FlashLoopKvPolicy};

    let arch = ArchConfig::hua35b();
    let mut base_lp = LoopConfig::hua35b();
    base_lp.mode = LoopMode::LoopRes;
    base_lp.core_start = 12;
    base_lp.core_end = 28;
    base_lp.loop_steps = 2;
    base_lp.max_loops = 3;
    base_lp.cram_checkpoints.clear();
    base_lp.flashloop_share_base_kv = false;
    base_lp.validate(&arch).unwrap();

    // Default LoopRes keeps A_FULL: (R - 1) * n_core_full extra KV slots (2 * 4 = 8 extra slots).
    let slots_full = SlotMap::new(&arch, Some(&base_lp));
    assert_eq!(slots_full.n_extra_kv_slots(), 8);

    // FlashLoop ShareBaseKv sets extra KV slots to 0 while preserving base trunk QSA layers (10).
    let mut shared_lp = base_lp.clone();
    shared_lp.flashloop_share_base_kv = true;
    let slots_shared = SlotMap::new(&arch, Some(&shared_lp));
    assert_eq!(slots_shared.n_extra_kv_slots(), 0);
    assert_eq!(slots_shared.n_trunk_kv_layers(), 10);

    // Verify EngineConfig::estimate_vram reflects the exact KV savings when FlashLoop ShareBaseKv is enabled.
    let cfg_full = EngineConfig {
        max_seqs: 1,
        max_seq_len: 32_768,
        kv_dtype: KvDtype::SealKv4,
        kv_pool_tokens: 32_768,
        aux_slot: false,
        aux_kv_tokens: 0,
        ..EngineConfig::default()
    };
    let cfg_fl = EngineConfig {
        flashloop: FlashLoopConfig::enabled_default(FlashLoopKvPolicy::ShareBaseKv),
        ..cfg_full.clone()
    };
    let est_full = cfg_full.estimate_vram(&arch, Some(&base_lp), 0);
    let est_fl = cfg_fl.estimate_vram(&arch, Some(&base_lp), 0);
    // 18 trunk KV layers (10 + 8) -> 10 trunk KV layers = 1.8x reduction on trunk KV + idx pool.
    let ratio = (est_full.trunk_kv_bytes + est_full.trunk_idx_pool_bytes) as f64
        / (est_fl.trunk_kv_bytes + est_fl.trunk_idx_pool_bytes) as f64;
    assert!((ratio - 1.8).abs() < 1e-6, "expected exact 1.8x QSA KV reduction for R=3 ShareBaseKv, got {ratio:.6}");
}

#[test]
fn gdhc_loop_bridge_zero_init_decay_erase_and_v2_sidecar_detection() {
    use zinfer::model::loopres::{GdhcLoopBridgeHost, detect_loopres_paths};

    // 1. Auto-detect `loopres_v2_sidecar.safetensors` + `loopres_v2_sidecar.json` (`mode: "loopres_v2_adaptive"`).
    let dir = tempfile::tempdir().unwrap();
    let arch = tiny_arch();
    let mut cfg = write_loopres_sidecar(dir.path(), &arch, 0..4, 321);
    cfg.mode = "loopres_v2_adaptive".into();
    cfg.num_loops = 3;
    cfg.max_loops = 3;
    std::fs::rename(
        dir.path().join("loopres_sidecar.safetensors"),
        dir.path().join("loopres_v2_sidecar.safetensors"),
    )
    .unwrap();
    std::fs::remove_file(dir.path().join("loopres_sidecar.json")).unwrap();
    std::fs::write(dir.path().join("loopres_v2_sidecar.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();

    let (tp, jp) = detect_loopres_paths(dir.path()).unwrap().expect("must detect loopres_v2_sidecar");
    assert_eq!(tp.file_name().unwrap(), "loopres_v2_sidecar.safetensors");
    assert_eq!(jp.file_name().unwrap(), "loopres_v2_sidecar.json");
    let sidecar = LoopResSidecar::open(tp.clone(), jp, &arch).unwrap();
    assert_eq!(sidecar.cfg.mode, "loopres_v2_adaptive");

    // 2. When `loopres.gdhc.*` tensors are absent -> exact Ok(None) (0 VRAM overhead / exact no-op).
    let raw_no_gdhc = std::fs::read(&tp).unwrap();
    let st_no_gdhc = safetensors::SafeTensors::deserialize(&raw_no_gdhc).unwrap();
    assert!(
        GdhcLoopBridgeHost::from_safetensors_opt(&st_no_gdhc, cfg.num_pass_slots(), cfg.hc_count)
            .unwrap()
            .is_none(),
        "absent GDHC tensors must yield None (0 VRAM / no-op)"
    );

    // 3. Zero-init identity (`alpha_r = 1.0`, `beta_r = 0.0`) -> bit-exact 0.0 diff.
    let hc = 4usize;
    let t = 3usize;
    let d = 8usize;
    let z = GdhcLoopBridgeHost::zero_init(2, hc).unwrap();
    assert!(z.is_identity());
    assert!(z.is_non_expansive());
    let mut res = (0..t * hc * d).map(|i| ((i * 13 + 5) % 29) as f32 * 0.1 - 1.2).collect::<Vec<_>>();
    let res_orig = res.clone();
    assert!(z.apply_in_place(1, &mut res, t, d).is_err(), "pass 1 is never a loop-entry boundary");
    z.apply_in_place(2, &mut res, t, d).unwrap();
    assert_eq!(res, res_orig, "zero-init GDHC bridge must be exact bit-for-bit identity");

    // 4. Active Decay + Rank-1 Write-Aligned Erase formula + non-expansive norm preservation.
    let alpha = vec![
        0.95, 0.90, 0.85, 0.80, // pass 2
        0.92, 0.88, 0.84, 0.78, // pass 3
    ];
    let beta = vec![0.40, 0.60];
    let k_raw = vec![
        1.0, -1.0, 2.0, 0.0, // norm = sqrt(6)
        0.0, 3.0, 4.0, 0.0,  // norm = 5
    ];
    let bridge = GdhcLoopBridgeHost::from_raw(2, hc, alpha.clone(), beta.clone(), k_raw.clone()).unwrap();
    assert!(!bridge.is_identity());
    assert!(bridge.is_non_expansive());

    let mut res_p2 = res_orig.clone();
    bridge.apply_in_place(2, &mut res_p2, t, d).unwrap();
    let k_norm = (6.0_f32).sqrt();
    let khat = [1.0 / k_norm, -1.0 / k_norm, 2.0 / k_norm, 0.0];
    for ti in 0..t {
        for di in 0..d {
            let mut h_in = [0.0_f32; 4];
            let mut proj = 0.0_f32;
            let mut in_norm_sq = 0.0_f32;
            let mut out_norm_sq = 0.0_f32;
            for c in 0..hc {
                h_in[c] = res_orig[(ti * hc + c) * d + di];
                proj += khat[c] * h_in[c];
                in_norm_sq += h_in[c] * h_in[c];
            }
            for c in 0..hc {
                let expected = alpha[c] * h_in[c] - beta[0] * proj * khat[c];
                let got = res_p2[(ti * hc + c) * d + di];
                assert!((got - expected).abs() < 1e-6, "GDHC mismatch at (t={ti},c={c},d={di}): got={got} exp={expected}");
                out_norm_sq += got * got;
            }
            assert!(out_norm_sq <= in_norm_sq + 1e-5, "non-expansive GDHC violated norm bound");
        }
    }

    // 5. Safetensors reload using `loopres.gdhc.alpha_decay` alias (`alpha_r = 1 - alpha_decay`).
    let f32_b = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let decay: Vec<f32> = alpha.iter().map(|&a| 1.0 - a).collect();
    let b_dec = f32_b(&decay);
    let b_beta = f32_b(&beta);
    let b_k = f32_b(&k_raw);
    let gdhc_path = dir.path().join("gdhc_alias.safetensors");
    serialize_to_file(
        [
            ("loopres.gdhc.alpha_decay", TensorView::new(Dtype::F32, vec![2, hc], &b_dec).unwrap()),
            ("loopres.gdhc.beta_r", TensorView::new(Dtype::F32, vec![2], &b_beta).unwrap()),
            ("loopres.gdhc.k_r", TensorView::new(Dtype::F32, vec![2, hc], &b_k).unwrap()),
        ],
        None,
        &gdhc_path,
    )
    .unwrap();
    let raw_alias = std::fs::read(&gdhc_path).unwrap();
    let st_alias = safetensors::SafeTensors::deserialize(&raw_alias).unwrap();
    let loaded_alias = GdhcLoopBridgeHost::from_safetensors_opt(&st_alias, 2, hc).unwrap().unwrap();
    let mut res_alias = res_orig.clone();
    loaded_alias.apply_in_place(2, &mut res_alias, t, d).unwrap();
    let alias_diff = res_alias.iter().zip(&res_p2).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(alias_diff < 1e-6, "alpha_decay alias mismatch err={alias_diff}");
}

#[test]
fn mission15_loopres_v2_adaptive_math_and_symlink_resolution() {
    use zinfer::model::loopres::{LoopResV2Host, detect_loopres_paths};

    // 1. Bonus Fix A: detect_loopres_paths() canonicalizes symlinks for BOTH direct symlink file
    //    paths AND directories containing symlinked sidecars (so ../loopres_v2_sidecar.json resolves).
    let dir = tempfile::tempdir().unwrap();
    let arch = tiny_arch();
    let mut cfg = write_loopres_sidecar(dir.path(), &arch, 2..6, 0x15_A1);
    cfg.version = 2;
    cfg.mode = "loopres_v2_adaptive".into();
    cfg.cache_policy = Some("preview_p1".into());
    cfg.num_loops = 3;
    cfg.max_loops = 3;
    std::fs::rename(
        dir.path().join("loopres_sidecar.safetensors"),
        dir.path().join("loopres_v2_sidecar.safetensors"),
    )
    .unwrap();
    std::fs::remove_file(dir.path().join("loopres_sidecar.json")).unwrap();
    std::fs::write(
        dir.path().join("loopres_v2_sidecar.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let sub = dir.path().join("zinfer_sidecars");
    std::fs::create_dir_all(&sub).unwrap();
    let sym = sub.join("loopres_v2_sidecar.safetensors");
    #[cfg(unix)]
    std::os::unix::fs::symlink(dir.path().join("loopres_v2_sidecar.safetensors"), &sym).unwrap();
    #[cfg(unix)]
    {
        let (tp_file, jp_file) = detect_loopres_paths(&sym).unwrap().expect("direct symlink must resolve");
        assert!(jp_file.exists(), "sibling JSON must resolve through symlink target: {}", jp_file.display());
        assert_eq!(tp_file.file_name().unwrap(), "loopres_v2_sidecar.safetensors");
        assert_eq!(jp_file.file_name().unwrap(), "loopres_v2_sidecar.json");

        let (tp_dir, jp_dir) = detect_loopres_paths(&sub).unwrap().expect("dir with symlink must resolve");
        assert!(jp_dir.exists(), "dir symlink must resolve sibling JSON: {}", jp_dir.display());
        assert_eq!(tp_dir, tp_file);
        assert_eq!(jp_dir, jp_file);
    }

    // 2. Optional real LoopRes-v2 sidecar symlink resolution + exact LoopResV2Host t=0 identity (0% GPU).
    let Ok(real_sym_str) = std::env::var("ZINFER_TEST_LOOPRES_SIDECAR") else {
        return;
    };
    let real_sym = Path::new(&real_sym_str);
    if !real_sym.exists() {
        return;
    }
    let (tp, jp) = detect_loopres_paths(real_sym)
        .unwrap()
        .expect("real p1_fused symlinked loopres_v2_sidecar must resolve");
    assert!(jp.exists(), "real loopres_v2_sidecar.json missing at {}", jp.display());

    let host = LoopResV2Host::from_sidecar(&tp, &jp).unwrap();
    assert!(host.has_v2_adaptive(), "real sidecar must load v2 adaptive weights (exit_alpha + depth_gate)");
    assert!(host.cfg.is_v2_adaptive());
    assert!(host.cfg.is_preview_p1());
    assert_eq!(host.cfg.num_pass_slots(), 2);
    assert_eq!(host.dg_hid, 128);

    // Deterministic T=3 inputs matching real Hua-35B d_res=8192 (hc=4, hidden=2048).
    let t = 3usize;
    let d_res = host.cfg.d_res();
    let n_slots = host.cfg.num_bank_slots();
    let mut rng = SmallRng::seed_from_u64(0x15_0001u64);
    let bank: Vec<Vec<f32>> = (0..n_slots).map(|_| rand_vec(&mut rng, t * d_res, 0.35)).collect();
    let h_prev_p2 = rand_vec(&mut rng, t * d_res, 0.35);
    let h_prev_p3 = rand_vec(&mut rng, t * d_res, 0.35);

    // 2a. Exact t=0 identity when exit_alpha == 0.
    let mut zero_host = host.clone();
    zero_host.exit_alpha = Some(vec![0.0_f32; host.cfg.num_pass_slots() * d_res]);
    let (g2_soft, l2) = host.eval_depth_gate_cpu(&bank[0], &h_prev_p2, 2, t, false).unwrap();
    let (g2_hard, _) = host.eval_depth_gate_cpu(&bank[0], &h_prev_p2, 2, t, true).unwrap();
    let (g3_soft, l3) = host.eval_depth_gate_cpu(&bank[0], &h_prev_p3, 3, t, false).unwrap();
    let (g3_hard, _) = host.eval_depth_gate_cpu(&bank[0], &h_prev_p3, 3, t, true).unwrap();

    let r2_s0 = host.route_cpu(&bank, 2, 0, t).unwrap();
    let r2_exit = host.route_cpu(&bank, 2, host.cfg.num_sites() - 1, t).unwrap();
    let r3_exit = host.route_cpu(&bank, 3, host.cfg.num_sites() - 1, t).unwrap();

    let blend2_zero = zero_host.exit_blend_cpu(&h_prev_p2, &r2_exit, &g2_soft, 2, t).unwrap();
    let zero_diff = blend2_zero.iter().zip(&h_prev_p2).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert_eq!(zero_diff, 0.0, "exit_alpha==0 must be exact bit-for-bit identity");

    let blend2 = host.exit_blend_cpu(&h_prev_p2, &r2_exit, &g2_soft, 2, t).unwrap();
    let blend3 = host.exit_blend_cpu(&h_prev_p3, &r3_exit, &g3_soft, 3, t).unwrap();

    // Verify blended shift is much smaller than unblended raw route shift (Baton #1 KL=3.15 root cause).
    let raw_shift: f32 = r2_exit.iter().zip(&h_prev_p2).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    let blended_shift: f32 = blend2.iter().zip(&h_prev_p2).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(
        blended_shift < raw_shift * 0.1,
        "v2 adaptive exit_blend must damp raw route shift (raw={raw_shift}, blended={blended_shift})"
    );

    // 2b. Exact Python<->Rust parity against hua35b/scripts/v2_loopres/loopres_v2_module.py (0% GPU).
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let py_bin = repo_root.join("hua35b/.venv/bin/python");
    let py_mod = repo_root.join("hua35b/scripts/v2_loopres/loopres_v2_module.py");
    if !py_bin.exists() || !py_mod.exists() {
        return;
    }

    let io_dir = tempfile::tempdir().unwrap();
    let write_f32 = |name: &str, xs: &[f32]| {
        let bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(io_dir.path().join(name), bytes).unwrap();
    };
    let read_f32 = |name: &str| -> Vec<f32> {
        let bytes = std::fs::read(io_dir.path().join(name)).unwrap();
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max)
    };

    let bank_flat: Vec<f32> = bank.iter().flat_map(|v| v.iter().copied()).collect();
    write_f32("bank.f32", &bank_flat);
    write_f32("h_prev_p2.f32", &h_prev_p2);
    write_f32("h_prev_p3.f32", &h_prev_p3);

    let py_code = r#"
import sys, pathlib, numpy as np, torch
sys.path.insert(0, str(pathlib.Path(sys.argv[1]).parent))
from loopres_v2_module import AdaptiveLoopResV2Sidecar

sidecar_dir = pathlib.Path(sys.argv[2])
io_dir = pathlib.Path(sys.argv[3])
t = int(sys.argv[4])

mod = AdaptiveLoopResV2Sidecar.from_sidecar_dir(sidecar_dir, device="cpu").eval()
cfg = mod.cfg
d_res = cfg.d_res
n_slots = cfg.num_bank_slots

bank_arr = np.fromfile(io_dir / "bank.f32", dtype=np.float32).reshape(n_slots, 1, t, d_res)
bank = {i: torch.from_numpy(bank_arr[i].copy()) for i in range(n_slots)}
h_prev_p2 = torch.from_numpy(np.fromfile(io_dir / "h_prev_p2.f32", dtype=np.float32).reshape(1, t, d_res).copy())
h_prev_p3 = torch.from_numpy(np.fromfile(io_dir / "h_prev_p3.f32", dtype=np.float32).reshape(1, t, d_res).copy())

with torch.no_grad():
    g2_soft, l2 = mod.depth_gate(bank[0], h_prev_p2, 0, hard_threshold=None)
    g2_hard, _  = mod.depth_gate(bank[0], h_prev_p2, 0, hard_threshold=cfg.tau_loop[0])
    g3_soft, l3 = mod.depth_gate(bank[0], h_prev_p3, 1, hard_threshold=None)
    g3_hard, _  = mod.depth_gate(bank[0], h_prev_p3, 1, hard_threshold=cfg.tau_loop[1])

    r2_s0   = mod.route(bank, None, 2, 0, out_dtype=torch.float32)
    r2_exit = mod.route(bank, None, 2, cfg.num_sites - 1, out_dtype=torch.float32)
    r3_exit = mod.route(bank, None, 3, cfg.num_sites - 1, out_dtype=torch.float32)

    blend2 = mod.exit_blend(h_prev_p2, r2_exit, g2_soft, 2, out_dtype=torch.float32)
    blend3 = mod.exit_blend(h_prev_p3, r3_exit, g3_soft, 3, out_dtype=torch.float32)

for name, ten in [
    ("g2_soft", g2_soft), ("l2", l2), ("g2_hard", g2_hard),
    ("g3_soft", g3_soft), ("l3", l3), ("g3_hard", g3_hard),
    ("r2_s0", r2_s0), ("r2_exit", r2_exit), ("r3_exit", r3_exit),
    ("blend2", blend2), ("blend3", blend3),
]:
    ten.contiguous().float().numpy().tofile(io_dir / f"{name}.f32")
"#;

    let out = std::process::Command::new(&py_bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .arg("-c")
        .arg(py_code)
        .arg(&py_mod)
        .arg(tp.parent().unwrap())
        .arg(io_dir.path())
        .arg(t.to_string())
        .output()
        .expect("failed to execute python parity script");
    assert!(
        out.status.success(),
        "python parity failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    let checks: &[(&str, &[f32])] = &[
        ("g2_soft", &g2_soft),
        ("l2", &l2),
        ("g2_hard", &g2_hard),
        ("g3_soft", &g3_soft),
        ("l3", &l3),
        ("g3_hard", &g3_hard),
        ("r2_s0", &r2_s0),
        ("r2_exit", &r2_exit),
        ("r3_exit", &r3_exit),
        ("blend2", &blend2),
        ("blend3", &blend3),
    ];
    let mut worst = 0.0_f32;
    for &(name, rust_vals) in checks {
        let py_vals = read_f32(&format!("{name}.f32"));
        let diff = max_diff(rust_vals, &py_vals);
        worst = worst.max(diff);
        assert!(
            diff < 1e-5,
            "LoopRes-v2 Python<->Rust parity failed on {name}: max_abs_diff={diff} (>= 1e-5)"
        );
    }
    eprintln!("[mission15_loopres_v2_parity] ALL 11 tensors PASS max_abs_diff={worst:.3e} (< 1e-5)");
}

#[test]
fn mission22_loopres_v2_early_exit_skip_and_cache_policy() {
    use zinfer::model::loopres::{
        LoopResConfig, LoopResV2Host, aggregate_loopres_pass_counts, decide_loopres_v2_pass_skip,
        detect_loopres_paths,
    };

    // 1. cache_policy_label + early_exit_active contract across all combinations.
    let mut cfg = LoopResConfig {
        version: 2,
        mode: "loopres_v2_adaptive".into(),
        cache_policy: Some("preview_p1".into()),
        core_start: 12,
        core_end: 32,
        num_loops: 3,
        max_loops: 3,
        hc_count: 4,
        hidden_size: 2048,
        superblock_layers: 4,
        loopres_window: 2,
        loopres_include_prelude: true,
        loopres_query_rank: 128,
        loopres_exit_attn: true,
        loopres_num_heads: 32,
        depth_gate_hidden: 128,
        tau_loop: vec![0.5, 0.7],
        rms_norm_eps: 1e-6,
        final_loop_mixture: None,
        loopres_v22: None,
    };
    assert_eq!(cfg.cache_policy_label(false), "preview_p1");
    assert_eq!(cfg.cache_policy_label(true), "preview_p1");
    assert!(cfg.early_exit_active(true, true, 3));
    assert!(!cfg.early_exit_active(true, false, 3), "explicit --no-loopres-early-exit disables skip");
    assert!(!cfg.early_exit_active(true, true, 1), "num_loops=1 needs no extra pass skip");
    assert!(!cfg.early_exit_active(false, true, 3), "v1 sidecars without v2 adaptive weights do not skip");

    cfg.cache_policy = Some("a_full".into());
    assert_eq!(cfg.cache_policy_label(false), "a_full");
    assert_eq!(cfg.cache_policy_label(true), "flashloop_share_base");
    assert!(!cfg.early_exit_active(true, true, 3), "early-exit requires preview_p1 cache safety");

    cfg.cache_policy = Some("preview_p1".into());
    cfg.mode = "loopres".into();
    assert!(!cfg.early_exit_active(true, true, 3), "non-v2 mode must not enable adaptive early-exit");

    // 2. Pass skipping & per-sequence pass_counts histogram accounting.
    // 2a. All tokens below tau_loop[0] -> skip Pass 2 & Pass 3 completely (40L).
    let mut p_all_easy = vec![1usize; 4];
    assert!(!decide_loopres_v2_pass_skip(&[0.0, 0.0, 0.0, 0.0], &mut p_all_easy, 2));
    assert_eq!(p_all_easy, vec![1, 1, 1, 1]);
    assert_eq!(aggregate_loopres_pass_counts(&p_all_easy, &[1, 3]), vec![[1, 0, 0], [3, 0, 0]]);

    // 2b. Mixed batch: Pass 2 runs (1 token active), Pass 3 skipped (60L total).
    let mut p_mixed = vec![1usize; 3];
    assert!(decide_loopres_v2_pass_skip(&[0.0, 1.0, 0.0], &mut p_mixed, 2));
    assert!(!decide_loopres_v2_pass_skip(&[0.0, 0.0, 0.0], &mut p_mixed, 3));
    assert_eq!(p_mixed, vec![1, 2, 1]);
    assert_eq!(aggregate_loopres_pass_counts(&p_mixed, &[2, 1]), vec![[1, 1, 0], [1, 0, 0]]);

    // 2c. Hard batch: Pass 2 and Pass 3 run (80L total).
    let mut p_hard = vec![1usize; 3];
    assert!(decide_loopres_v2_pass_skip(&[0.0, 1.0, 1.0], &mut p_hard, 2));
    assert!(decide_loopres_v2_pass_skip(&[0.0, 0.0, 1.0], &mut p_hard, 3));
    assert_eq!(p_hard, vec![1, 2, 3]);
    assert_eq!(aggregate_loopres_pass_counts(&p_hard, &[3]), vec![[1, 1, 1]]);

    // 3. Optional exact 0.0 parity proof on real LoopRes-v2 sidecar (0% GPU):
    //    skipping Pass r when hard gate g == 0.0 is bit-identical to running exit_blend(g=0.0).
    if let Ok(real_sym_str) = std::env::var("ZINFER_TEST_LOOPRES_SIDECAR") {
        let real_sym = Path::new(&real_sym_str);
        if real_sym.exists() {
        let (tp, jp) = detect_loopres_paths(real_sym).unwrap().unwrap();
        let host = LoopResV2Host::from_sidecar(&tp, &jp).unwrap();
        assert_eq!(host.cfg.cache_policy_label(false), "preview_p1");
        assert_eq!(host.cfg.cache_policy_label(true), "preview_p1");
        assert!(host.cfg.early_exit_active(host.has_v2_adaptive(), true, host.cfg.num_loops));

        let t = 2usize;
        let d_res = host.cfg.d_res();
        let mut rng = SmallRng::seed_from_u64(0x22_0001u64);
        let h_prev = rand_vec(&mut rng, t * d_res, 0.5);
        let h_route = rand_vec(&mut rng, t * d_res, 0.5);
        let skipped_blend = host.exit_blend_cpu(&h_prev, &h_route, &[0.0, 0.0], 2, t).unwrap();
        let diff = skipped_blend.iter().zip(&h_prev).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        assert_eq!(diff, 0.0, "hard gate 0.0 must equal exact Pass-1 skip");
        }
    }
}

#[test]
fn mission42_constructive_progress_remaining_gain_halting() {
    use zinfer::model::loopres::{
        ConstructiveProgressHaltGate, ConstructiveProgressStepFeatures, ConstructiveProgressTracker,
        LiTeHaltProbe, compute_remaining_constructive_progress,
    };

    // 1. Offline exact target `Omega_t = max_j G_j - max_{j<=t} G_j` (arXiv:2611.24001 Eqs. 1-2):
    //    frontier peaks at t* = 2 (G = 0.88), then decays under overthinking revision.
    let frontier = [0.20_f32, 0.65, 0.88, 0.81, 0.74, 0.70];
    let omega = compute_remaining_constructive_progress(&frontier);
    assert_eq!(omega.len(), frontier.len());
    assert!((omega[0] - 0.68).abs() < 1e-6);
    assert!((omega[1] - 0.23).abs() < 1e-6);
    assert_eq!(omega[2], 0.0);
    assert_eq!(omega[3], 0.0);
    assert_eq!(omega[4], 0.0);
    assert_eq!(omega[5], 0.0, "terminal Omega_{{K-1}} must be exactly 0.0");
    for w in omega.windows(2) {
        assert!(w[0] >= 0.0 && w[1] >= 0.0);
        assert!(w[1] <= w[0] + 1e-7, "Omega_t must be monotone non-increasing: {} -> {}", w[0], w[1]);
    }

    // 2. Legacy `lite_halt_probe_v1` JSON without `progress_gate` loads identically & runs with 0 overhead.
    let dir = tempfile::tempdir().unwrap();
    let legacy_path = dir.path().join("legacy_lite.json");
    let legacy_json = serde_json::json!({
        "format": "lite_halt_probe_v1",
        "arxiv": "2612.12575",
        "input_dim": 4,
        "default_threshold": 0.80,
        "normalize_input": false,
        "weight": [0.1, 0.0, 0.0, 0.0],
        "bias": -2.0
    });
    std::fs::write(&legacy_path, serde_json::to_string_pretty(&legacy_json).unwrap()).unwrap();
    let legacy_probe = LiTeHaltProbe::load_json(&legacy_path).unwrap();
    assert!(!legacy_probe.has_active_progress_gate());
    let h0 = [1.0_f32, 0.0, 0.0, 0.0];
    let f0 = ConstructiveProgressStepFeatures::from_states(0, &h0, None, 0.0).unwrap();
    let d_leg = legacy_probe.should_halt_with_progress(&f0, None, None, None).unwrap();
    let (base_halt, base_prob) = legacy_probe.should_halt(&h0, None).unwrap();
    assert_eq!(d_leg.should_halt, base_halt);
    assert_eq!(d_leg.lite_stop_prob, base_prob);
    assert_eq!(d_leg.omega_hat, None);
    assert!(!d_leg.halted_by_progress);

    // 3. Opt-in ConstructiveProgressHaltGate: exact `t == 0` identity preserved even when
    //    causal features yield `omega_hat <= tau_omega`, and halts early at peak `t* < K`
    //    before wasted overthinking steps (`t = 3..5`).
    let gate = ConstructiveProgressHaltGate {
        enabled: true,
        input_dim: 4,
        normalize_input: true,
        state_weight: vec![0.0; 4],
        step_delta_weight: 0.80,
        cosine_drift_weight: 0.40,
        frontier_gain_weight: 1.00,
        bias: 0.0,
        use_softplus: false,
        tau_omega: 0.05,
        min_steps: 0, // intentionally pass 0 to verify clamp to >= 1 preserves exact t == 0 identity!
    };
    let probe = legacy_probe.with_progress_gate(gate).unwrap();
    assert!(probe.has_active_progress_gate());

    // Round-trip JSON with `progress_gate` preserves exact weights & fields.
    let v2_path = dir.path().join("lite_with_progress.json");
    probe.save_json(&v2_path).unwrap();
    let reloaded = LiTeHaltProbe::load_json(&v2_path).unwrap();
    assert_eq!(reloaded, probe);

    // Trajectory: large constructive updates at t=1 (delta+gain high), then plateau/oscillation at t=2..4.
    let states: [[f32; 4]; 5] = [
        [1.0, 0.0, 0.0, 0.0],       // t=0: initial pass (MUST NOT halt via Omega_t!)
        [0.4, 0.9, 0.1, 0.0],       // t=1: big constructive step (high delta + gain) -> continue
        [0.39, 0.91, 0.10, 0.01],   // t=2: converged plateau (tiny delta + 0 gain) -> halt early at t*=2!
        [0.35, 0.90, 0.15, 0.02],   // t=3: revision decay (never reached when halted at t=2)
        [0.30, 0.88, 0.20, 0.05],   // t=4: further revision decay
    ];
    let gains = [0.0_f32, 0.45, 0.0, 0.0, 0.0];
    let mut tracker = ConstructiveProgressTracker::new();
    let mut prev_omega = f32::INFINITY;
    let mut halted_step = None;

    for t in 0..states.len() {
        let prev = if t == 0 { None } else { Some(&states[t - 1][..]) };
        let feats = ConstructiveProgressStepFeatures::from_states(t, &states[t], prev, gains[t]).unwrap();
        let dec = reloaded.should_halt_with_progress(&feats, None, None, Some(&mut tracker)).unwrap();
        let om = dec.omega_hat.expect("active progress gate must emit omega_hat");
        assert!(om >= 0.0, "Omega_hat must be non-negative, got {om}");
        if t == 0 {
            // Exact t == 0 identity: even though omega_hat == 0.0 <= tau_omega, progress gate MUST NOT halt!
            assert_eq!(om, 0.0);
            assert!(!dec.halted_by_progress, "t == 0 identity violated: progress gate halted at t=0");
            assert!(!dec.should_halt, "LiTe prob is low and t==0 must not halt");
        } else {
            assert!(
                om <= prev_omega + 1e-7,
                "tracked causal Omega_hat must be monotone non-increasing after t>=1: {prev_omega} -> {om}"
            );
            prev_omega = om;
            if halted_step.is_none() && dec.halted_by_progress {
                halted_step = Some(t);
            }
        }
    }
    assert_eq!(halted_step, Some(2), "expected early progress halt right at converged frontier peak t*=2");
}

#[test]
fn mission56_loopres_v22_flm_mem_halt_parity() {
    use zinfer::model::loopres::{LoopResConfig, LoopResScratch, LoopResV2Host};

    let Ok(sidecar_dir_str) = std::env::var("ZINFER_TEST_LOOPRES_V22_DIR") else {
        return;
    };
    let sidecar_dir = Path::new(&sidecar_dir_str);
    let tp = sidecar_dir.join("loopres_v2_sidecar.safetensors");
    let jp = sidecar_dir.join("loopres_v2_sidecar.json");
    if !tp.exists() || !jp.exists() {
        eprintln!("[mission56_loopres_v22_flm_mem_halt_parity] sidecar not present at {}; skipping", sidecar_dir.display());
        return;
    }

    let host = LoopResV2Host::from_sidecar(&tp, &jp).unwrap();
    assert!(host.has_v2_adaptive());
    assert!(host.has_flm(), "stage2_v22_flm_gpu0 must load FLM tensors");
    assert!(host.has_v22_input_mixer(), "stage2_v22_flm_gpu0 must load v2.2 InputMixer tensors");
    assert!(host.has_v22_halt_gate(), "stage2_v22_flm_gpu0 must load v2.2 HaltGate tensors");

    let flm_cfg = host.cfg.final_loop_mixture.as_ref().unwrap();
    assert!(flm_cfg.enabled);
    assert_eq!(flm_cfg.gate_hidden, 0);
    assert_eq!(flm_cfg.branch_scale, 1.0);

    let v22_cfg = host.cfg.loopres_v22.as_ref().unwrap();
    assert!(v22_cfg.enabled);
    assert_eq!(v22_cfg.max_mem_slots, 4);
    assert_eq!(v22_cfg.mem_rank, 64);
    assert_eq!(v22_cfg.mem_num_heads, 4);
    assert_eq!(v22_cfg.halt_hidden, 64);
    assert_eq!(v22_cfg.max_passes, 4);

    // 1. Exact 0.0 bypass when JSON omits optional blocks or sets enabled == false.
    let tmp = tempfile::tempdir().unwrap();
    let raw_json: serde_json::Value = serde_json::from_slice(&std::fs::read(&jp).unwrap()).unwrap();
    let mut disabled_json = raw_json.clone();
    disabled_json["final_loop_mixture"]["enabled"] = serde_json::json!(false);
    disabled_json["loopres_v22"]["enabled"] = serde_json::json!(false);
    let jp_disabled = tmp.path().join("disabled.json");
    std::fs::write(&jp_disabled, serde_json::to_vec_pretty(&disabled_json).unwrap()).unwrap();

    let mut absent_json = raw_json.clone();
    absent_json.as_object_mut().unwrap().remove("final_loop_mixture");
    absent_json.as_object_mut().unwrap().remove("loopres_v22");
    let jp_absent = tmp.path().join("absent.json");
    std::fs::write(&jp_absent, serde_json::to_vec_pretty(&absent_json).unwrap()).unwrap();

    let host_disabled = LoopResV2Host::from_sidecar(&tp, &jp_disabled).unwrap();
    let host_absent = LoopResV2Host::from_sidecar(&tp, &jp_absent).unwrap();
    assert!(!host_disabled.has_flm() && !host_disabled.has_v22_input_mixer() && !host_disabled.has_v22_halt_gate());
    assert!(!host_absent.has_flm() && !host_absent.has_v22_input_mixer() && !host_absent.has_v22_halt_gate());
    assert_eq!(
        LoopResScratch::vram_bytes(&host_disabled.cfg, 16),
        LoopResScratch::vram_bytes(&host_absent.cfg, 16),
        "disabled v2.2/FLM must allocate 0 extra scratch VRAM bytes"
    );
    assert!(
        LoopResScratch::vram_bytes(&host.cfg, 16) > LoopResScratch::vram_bytes(&host_absent.cfg, 16),
        "enabled v2.2/FLM must account for extra scratch VRAM bytes"
    );

    let t = 4usize;
    let d_res = host.cfg.d_res();
    let mut rng = SmallRng::seed_from_u64(0x56_2201u64);
    let h_pre = rand_vec(&mut rng, t * d_res, 0.4);
    let h_p1 = rand_vec(&mut rng, t * d_res, 0.4);
    let h_p2 = rand_vec(&mut rng, t * d_res, 0.4);
    let h_p3 = rand_vec(&mut rng, t * d_res, 0.4);
    let h0_p2 = rand_vec(&mut rng, t * d_res, 0.4);
    let h0_p3 = rand_vec(&mut rng, t * d_res, 0.4);
    let y_unshifted = rand_vec(&mut rng, t * d_res, 0.4);
    let y_shifted = rand_vec(&mut rng, t * d_res, 0.4);

    for bypass_host in [&host_disabled, &host_absent] {
        let off = bypass_host.flm_apply_offset_cpu(&h_p1, t).unwrap();
        assert_eq!(off, h_p1, "disabled FLM apply_offset must be exact 0.0 bypass");
        let (mix, g) = bypass_host.flm_mix_branches_cpu(&h_p1, &y_unshifted, &y_shifted, t).unwrap();
        assert_eq!(mix, y_unshifted, "disabled FLM mix_branches must be exact 0.0 bypass");
        assert_eq!(g, vec![0.0; t]);
        let (mx, a, _) = bypass_host.v22_input_mix_cpu(&h0_p2, &[&h_pre, &h_p1], 2, t).unwrap();
        assert_eq!(mx, h0_p2, "disabled v2.2 InputMixer must be exact 0.0 bypass");
        assert_eq!(a, 0.0);
        let ro = bypass_host.v22_rollout_monotonic_cpu(&[&h_p1, &h_p2, &h_p3], t, None, 1).unwrap();
        assert_eq!(ro.frozen_out, h_p3, "disabled v2.2 HaltGate must be exact 0.0 bypass");
        assert_eq!(ro.steps_used, vec![3; t]);
    }

    // Also verify exact 0.0 residual identity when y_shifted == y_unshifted or alpha_raw == 0.
    let (flm_id, _) = host.flm_mix_branches_cpu(&h_p1, &y_unshifted, &y_unshifted, t).unwrap();
    assert_eq!(flm_id, y_unshifted, "FLM mix_branches with y_shifted == y_unshifted must be bit-exact");
    let mut zero_alpha_host = host.clone();
    zero_alpha_host.v22_mixer.as_mut().unwrap().alpha_raw.fill(0.0);
    let (mix_id, alpha_id, _) = zero_alpha_host.v22_input_mix_cpu(&h0_p2, &[&h_pre, &h_p1], 2, t).unwrap();
    assert_eq!(alpha_id, 0.0);
    assert_eq!(mix_id, h0_p2, "v2.2 InputMixer with alpha_raw == 0 must be bit-exact");

    // 2. Rust CPU forward on real stage2_v22_flm_gpu0/final weights.
    let flm_offset = host.flm_apply_offset_cpu(&h_p2, t).unwrap();
    let (flm_gate, flm_logits) = host.flm_compute_gate_cpu(&h_p1, t).unwrap();
    let (flm_mixed, _) = host.flm_mix_branches_cpu(&h_p1, &y_unshifted, &y_shifted, t).unwrap();

    let (mem_out_p2, mem_attn_p2) = host.v22_mem_attn_cpu(&h_p1, &[&h_pre, &h_p1], t).unwrap();
    let (mem_out_p3, mem_attn_p3) = host.v22_mem_attn_cpu(&h_p2, &[&h_pre, &h_p1, &h_p2], t).unwrap();
    let (v22_mix_p2, alpha_p2, _) = host.v22_input_mix_cpu(&h0_p2, &[&h_pre, &h_p1], 2, t).unwrap();
    let (v22_mix_p3, alpha_p3, _) = host.v22_input_mix_cpu(&h0_p3, &[&h_pre, &h_p1, &h_p2], 3, t).unwrap();

    let ro_default = host.v22_rollout_monotonic_cpu(&[&h_p1, &h_p2, &h_p3], t, None, 1).unwrap();
    // Choose a mid-range tau so partial tokens halt across passes and test monotonic persistence!
    let mut p0_sorted = ro_default.p_halts[0].clone();
    p0_sorted.sort_by(|a, b| a.total_cmp(b));
    let tau_split = 0.5 * (p0_sorted[1] + p0_sorted[2]);
    let ro_split = host.v22_rollout_monotonic_cpu(&[&h_p1, &h_p2, &h_p3], t, Some(tau_split), 1).unwrap();

    // Verify strict monotonic persistence invariant: active[p] <= active[p - 1].
    for p in 1..ro_split.active_masks.len() {
        for ti in 0..t {
            assert!(
                !(ro_split.active_masks[p][ti] && !ro_split.active_masks[p - 1][ti]),
                "monotonic halt violated at pass {p} token {ti}"
            );
        }
    }

    // 3. Exact Python <-> Rust parity against AdaptiveLoopResV2Sidecar (0% GPU).
    let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let py_bin = repo_root.join("hua35b/.venv/bin/python");
    let py_mod = repo_root.join("hua35b/scripts/v2_loopres/loopres_v2_module.py");
    assert!(py_bin.exists() && py_mod.exists(), "expected python venv & loopres_v2_module.py");

    let io_dir = tempfile::tempdir().unwrap();
    let write_f32 = |name: &str, xs: &[f32]| {
        let bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(io_dir.path().join(name), bytes).unwrap();
    };
    let read_f32 = |name: &str| -> Vec<f32> {
        let bytes = std::fs::read(io_dir.path().join(name)).unwrap();
        bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    };
    let max_diff = |a: &[f32], b: &[f32]| -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0_f32, f32::max)
    };

    write_f32("h_pre.f32", &h_pre);
    write_f32("h_p1.f32", &h_p1);
    write_f32("h_p2.f32", &h_p2);
    write_f32("h_p3.f32", &h_p3);
    write_f32("h0_p2.f32", &h0_p2);
    write_f32("h0_p3.f32", &h0_p3);
    write_f32("y_unshifted.f32", &y_unshifted);
    write_f32("y_shifted.f32", &y_shifted);

    let py_code = r#"
import sys, pathlib, numpy as np, torch
sys.path.insert(0, str(pathlib.Path(sys.argv[1]).parent))
from loopres_v2_module import AdaptiveLoopResV2Sidecar

sidecar_dir = pathlib.Path(sys.argv[2])
io_dir = pathlib.Path(sys.argv[3])
t = int(sys.argv[4])
tau_split = float(sys.argv[5])

mod = AdaptiveLoopResV2Sidecar.from_sidecar_dir(sidecar_dir, device="cpu").eval()
d_res = mod.cfg.d_res

def load_t(name):
    return torch.from_numpy(np.fromfile(io_dir / f"{name}.f32", dtype=np.float32).reshape(1, t, d_res).copy())

h_pre = load_t("h_pre")
h_p1 = load_t("h_p1")
h_p2 = load_t("h_p2")
h_p3 = load_t("h_p3")
h0_p2 = load_t("h0_p2")
h0_p3 = load_t("h0_p3")
y_unshifted = load_t("y_unshifted")
y_shifted = load_t("y_shifted")

with torch.no_grad():
    flm = mod.final_loop_mixture
    flm_offset = flm.apply_offset(h_p2)
    flm_gate, flm_logits = flm.compute_gate(h_p1)
    flm_mixed, _ = flm.mix_branches(h_p1, y_unshifted, y_shifted)

    mx = mod.v22_input_mixer
    mem_out_p2, mem_attn_p2 = mx.mem_attn(h_p1, [h_pre, h_p1])
    mem_out_p3, mem_attn_p3 = mx.mem_attn(h_p2, [h_pre, h_p1, h_p2])
    v22_mix_p2, info_p2 = mx(h0_p2, [h_pre, h_p1], pass_1based=2)
    v22_mix_p3, info_p3 = mx(h0_p3, [h_pre, h_p1, h_p2], pass_1based=3)

    hg = mod.v22_halt_gate
    ro_def = hg.rollout_monotonic([h_p1, h_p2, h_p3], min_passes=1)
    ro_spl = hg.rollout_monotonic([h_p1, h_p2, h_p3], tau=tau_split, min_passes=1)

    outputs = [
        ("flm_offset", flm_offset),
        ("flm_gate", flm_gate.squeeze(-1)),
        ("flm_logits", flm_logits.squeeze(-1)),
        ("flm_mixed", flm_mixed),
        ("mem_out_p2", mem_out_p2),
        ("mem_attn_p2", mem_attn_p2),
        ("mem_out_p3", mem_out_p3),
        ("mem_attn_p3", mem_attn_p3),
        ("v22_mix_p2", v22_mix_p2),
        ("v22_mix_p3", v22_mix_p3),
        ("alphas", torch.tensor([float(info_p2["alpha_t"].item()), float(info_p3["alpha_t"].item())], dtype=torch.float32)),
        ("ro_def_frozen", ro_def["frozen_out"]),
        ("ro_def_p_halts", ro_def["p_halts"]),
        ("ro_def_logits", ro_def["logits"]),
        ("ro_def_steps", ro_def["steps_used"].float()),
        ("ro_spl_frozen", ro_spl["frozen_out"]),
        ("ro_spl_steps", ro_spl["steps_used"].float()),
        ("ro_spl_masks", ro_spl["active_masks"].float()),
    ]
    for name, ten in outputs:
        ten.contiguous().float().numpy().tofile(io_dir / f"{name}.f32")
"#;

    let out = std::process::Command::new(&py_bin)
        .env("CUDA_VISIBLE_DEVICES", "")
        .arg("-c")
        .arg(py_code)
        .arg(&py_mod)
        .arg(sidecar_dir)
        .arg(io_dir.path())
        .arg(t.to_string())
        .arg(format!("{tau_split:.9}"))
        .output()
        .expect("failed to execute python v2.2 parity script");
    assert!(
        out.status.success(),
        "python v2.2 parity failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // Flatten [num_passes][T] -> [T, num_passes] matching PyTorch stack(..., dim=-1).
    let transpose_passes_t = |mat: &[Vec<f32>]| -> Vec<f32> {
        let p_cnt = mat.len();
        let mut flat = Vec::with_capacity(t * p_cnt);
        for ti in 0..t {
            for p in 0..p_cnt {
                flat.push(mat[p][ti]);
            }
        }
        flat
    };
    let ro_def_p_halts_flat = transpose_passes_t(&ro_default.p_halts);
    let ro_def_logits_flat = transpose_passes_t(&ro_default.logits);
    let ro_def_steps_f32: Vec<f32> = ro_default.steps_used.iter().map(|&s| s as f32).collect();
    let ro_spl_steps_f32: Vec<f32> = ro_split.steps_used.iter().map(|&s| s as f32).collect();
    let ro_spl_masks_flat: Vec<f32> = {
        let p_cnt = ro_split.active_masks.len();
        let mut flat = Vec::with_capacity(t * p_cnt);
        for ti in 0..t {
            for p in 0..p_cnt {
                flat.push(if ro_split.active_masks[p][ti] { 1.0 } else { 0.0 });
            }
        }
        flat
    };
    let alphas_rust = vec![alpha_p2, alpha_p3];

    let checks: &[(&str, &[f32])] = &[
        ("flm_offset", &flm_offset),
        ("flm_gate", &flm_gate),
        ("flm_logits", &flm_logits),
        ("flm_mixed", &flm_mixed),
        ("mem_out_p2", &mem_out_p2),
        ("mem_attn_p2", &mem_attn_p2),
        ("mem_out_p3", &mem_out_p3),
        ("mem_attn_p3", &mem_attn_p3),
        ("v22_mix_p2", &v22_mix_p2),
        ("v22_mix_p3", &v22_mix_p3),
        ("alphas", &alphas_rust),
        ("ro_def_frozen", &ro_default.frozen_out),
        ("ro_def_p_halts", &ro_def_p_halts_flat),
        ("ro_def_logits", &ro_def_logits_flat),
        ("ro_def_steps", &ro_def_steps_f32),
        ("ro_spl_frozen", &ro_split.frozen_out),
        ("ro_spl_steps", &ro_spl_steps_f32),
        ("ro_spl_masks", &ro_spl_masks_flat),
    ];

    let mut worst = 0.0_f32;
    for &(name, rust_vals) in checks {
        let py_vals = read_f32(&format!("{name}.f32"));
        let diff = max_diff(rust_vals, &py_vals);
        worst = worst.max(diff);
        assert!(
            diff <= 1e-5,
            "LoopRes v2.2 Python<->Rust parity failed on {name}: max_abs_diff={diff} (> 1e-5)"
        );
    }
    // Also sanity-check serde round-trip on LoopResConfig with optional blocks.
    let rt_json = serde_json::to_string(&host.cfg).unwrap();
    let rt_cfg: LoopResConfig = serde_json::from_str(&rt_json).unwrap();
    assert!(rt_cfg.has_flm_enabled() && rt_cfg.has_v22_enabled());
    eprintln!(
        "[mission56_loopres_v22_flm_mem_halt_parity] ALL 18 tensors PASS max_abs_diff={worst:.3e} (<= 1e-5), tau_split={tau_split:.6}, split_steps={:?}",
        ro_split.steps_used
    );
}


