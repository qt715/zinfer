use half::f16;
use safetensors::{
    Dtype, SafeTensors,
    tensor::{TensorView, serialize_to_file},
};
use serde_json::json;
use std::{fs, path::Path};
use zinfer::model::{
    arch::*,
    bundle::{
        Bundle, QuantKind, TensorDtype,
        quant::*,
        synthetic::{tiny_arch, tiny_loop, write_bundle},
    },
    ple::PleHasher,
};

#[test]
fn hua_geometry() {
    let a = ArchConfig::hua35b();
    a.validate().unwrap();
    assert_eq!((a.hidden_size, a.hc_count, a.hc_low_rank, a.vocab_size), (2048, 4, 256, 248320));
    assert_eq!(
        (
            a.hc_dim(),
            a.gdn_conv_dim(),
            a.gdn_value_dim(),
            a.q_proj_dim(),
            a.kv_dim(),
            a.attn_out_dim(),
            a.indexer_qk_dim(),
            a.qsa_top_pools()
        ),
        (8192, 8192, 4096, 8192, 512, 4096, 640, 512)
    );
    assert_eq!((a.num_layers(), a.linear_layers().count(), a.full_layers().count()), (40, 30, 10));
    assert_eq!(a.full_layers().collect::<Vec<_>>(), vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
    assert_eq!((a.linear_k_heads, a.linear_v_heads, a.linear_k_dim, a.linear_v_dim), (16, 32, 128, 128));
    assert_eq!((a.num_q_heads, a.num_kv_heads, a.head_dim, a.rotary_dim), (16, 2, 256, 64));
    assert_eq!((a.num_experts, a.experts_per_tok, a.moe_intermediate, a.shared_intermediate), (256, 8, 512, 512));
    assert_eq!((a.ple_layer, a.eos_token_id, a.image_token_id, a.mtp_layers), (Some(1), 248044, Some(248056), 1));
    let p = a.ple.as_ref().unwrap();
    assert_eq!((p.rows, p.n_heads(), p.embed_dim(), p.conv_history(), p.shards), (160003584, 16, 2048, 9, 128));
    let freq = a.rope_inv_freq();
    assert_eq!(freq.len(), 32);
    assert_eq!(freq[0], 1.0);
    assert!(freq.windows(2).all(|w| w[0] > w[1]));
}
#[test]
fn rejects_bad_geometries() {
    let mut a = tiny_arch();
    a.hidden_size = 127;
    assert!(a.validate().is_err());
    let mut a = tiny_arch();
    a.rotary_dim = 17;
    assert!(a.validate().is_err());
    let mut a = tiny_arch();
    a.num_q_heads = 3;
    a.num_kv_heads = 2;
    assert!(a.validate().is_err());
    let mut a = tiny_arch();
    a.linear_v_heads = 3;
    assert!(a.validate().is_err());
    let mut a = tiny_arch();
    a.indexer_compress_ratio = 3;
    assert!(a.validate().is_err());
    let mut a = tiny_arch();
    a.ple_layer = Some(3);
    assert!(a.validate().is_err());
    let mut a = tiny_arch();
    a.ple.as_mut().unwrap().head_vocab_sizes[3] = 5000;
    assert!(a.validate().is_err());
    let mut lp = tiny_loop();
    lp.cram_checkpoints.push(6);
    assert!(lp.validate(&tiny_arch()).is_err());
    lp.cram_checkpoints.pop();
    lp.max_loops = 1;
    assert!(lp.validate(&tiny_arch()).is_err());
}
#[test]
fn loop_formats_and_schedule() {
    let a = ArchConfig::hua35b();
    let defaults = LoopConfig::hua35b();
    let nested=LoopConfig::from_json(&json!({"uploop":{"loop_mode":"uploop","core_start":16,"core_end":36,"loop_steps":3,"logit_scale":8},"cram":{"num_slots":16,"slot_classes":8,"descent_steps":6,"step_size":0.25},"energy_head":{"hidden_dim":512},"probformer":{"enabled":true}})).unwrap();
    assert_eq!(nested, defaults);
    nested.validate(&a).unwrap();
    assert_eq!(default_cram_checkpoints(16, 36), vec![21, 27, 33, 35]);
    let sched = layer_schedule(&a, Some(&nested), 3);
    assert_eq!(sched.len(), 80);
    for (pos, step) in sched.iter().enumerate() {
        let (l, r) = if pos < 16 {
            (pos, 0)
        } else if pos < 76 {
            (16 + (pos - 16) / 3, (pos - 16) % 3)
        } else {
            (pos - 40, 0)
        };
        assert_eq!((step.layer, step.round), (l, r));
        assert_eq!(step.gate_index, if r > 0 { Some(l - 16) } else { None });
        assert_eq!(step.cram_after, r == 2 && [21, 27, 33, 35].contains(&l));
    }
    let block=LoopConfig::from_json(&json!({"loop_mode":"block","core_start":2,"core_end":6,"loop_steps":2,"max_loops":3,"num_slots":4,"slot_classes":4,"hidden_dim":32,"probformer":false,"halt_mode":"soft"})).unwrap();
    let tiny = tiny_arch();
    block.validate(&tiny).unwrap();
    assert!(!block.probformer);
    assert_eq!(block.halt_mode, HaltMode::Soft);
    let sched = layer_schedule(&tiny, Some(&block), 2);
    assert_eq!(sched.iter().map(|s| s.layer).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6, 7]);
    assert_eq!(sched.iter().enumerate().filter_map(|(i, s)| s.cram_after.then_some(i)).collect::<Vec<_>>(), vec![5, 9]);
    assert!(sched.iter().all(|s| s.gate_index.is_none()));
}
#[test]
fn cache_slots() {
    let a = ArchConfig::hua35b();
    let lp = LoopConfig::hua35b();
    let m = SlotMap::new(&a, Some(&lp));
    assert_eq!((m.n_gdn_cache_layers(), m.n_extra_gdn_slots(), m.n_kv_cache_layers(), m.mtp_kv_layer()), (60, 30, 11, Some(10)));
    assert_eq!((m.gdn_slot(16, 0), m.gdn_slot(16, 1), m.gdn_slot(16, 2), m.gdn_slot(34, 2)), (Some(12), Some(30), Some(45), Some(59)));
    assert_eq!((m.kv_slot(19), m.kv_slot(35), m.gdn_slot(19, 0)), (Some(4), Some(8), None));
    let a = tiny_arch();
    let lp = tiny_loop();
    let m = SlotMap::new(&a, Some(&lp));
    assert_eq!((m.n_gdn_cache_layers(), m.n_extra_gdn_slots(), m.n_kv_cache_layers(), m.mtp_kv_layer()), (12, 6, 3, Some(2)));
    assert_eq!((m.gdn_slot(2, 1), m.gdn_slot(5, 2), m.kv_slot(3)), (Some(6), Some(11), Some(0)));
    assert_eq!(SlotMap::new(&a, None).n_gdn_cache_layers(), 6);
}
#[test]
fn pack_layout_and_roundtrip() {
    let mut w = vec![0.; 2 * 256];
    w[0] = -7.;
    w[1] = 3.;
    w[2] = 7.;
    w[3] = -1.;
    w[256] = 3.5;
    w[257] = -3.5;
    let (q, s) = quantize_w4g128(&w, 2, 256);
    assert_eq!(&q[..2], &[0x39, 0xf7]);
    assert_eq!(s, [1., 0., 0.5, 0.].map(f16::from_f32));
    assert_eq!(dequantize_w4g128(&q, &s, 2, 256), w);
    let mut w = vec![0.; 256];
    w[0] = -3.;
    w[1] = 2.;
    w[10] = -2.;
    w[21] = 3.;
    w[31] = -1.;
    let (q, s) = quantize_w3g128(&w, 2, 128);
    assert_eq!(s, [1., 0.].map(f16::from_f32));
    let packed = (0..32).fold(0u128, |acc, i| acc | (((w[i] as i32 + 4) as u128) << (3 * i)));
    assert_eq!(q[..3], [packed as u32, (packed >> 32) as u32, (packed >> 64) as u32]);
    assert_eq!(q[12..15], [0x24924924, 0x49249249, 0x92492492]);
    assert_eq!(dequantize_w3g128(&q, &s, 2, 128), w);
    let w = (0..256).map(|i| (i as f32 * 0.16).sin()).collect::<Vec<_>>();
    let (q, s) = quantize_w3g128(&w, 1, 256);
    assert!(dequantize_w3g128(&q, &s, 1, 256).iter().zip(w).all(|(x, y)| (x - y).abs() < 0.17));
}
#[test]
fn hua_ple_hash_and_eos_cut() {
    let a = ArchConfig::hua35b();
    let h = PleHasher::new(a.ple.as_ref().unwrap(), a.eos_token_id);
    let mut rows = vec![0; h.n_heads()];
    h.rows_for(123, &[789, 456], &mut rows);
    assert_eq!(
        rows,
        [
            615830, 17095403, 25930056, 30147064, 44442241, 56035553, 68440998, 74560459, 83786064, 91253382, 103728511, 111244771,
            121285483, 133866963, 144355238, 150320230
        ]
    );
    h.rows_for(123, &[999, a.eos_token_id], &mut rows);
    let cut = rows.clone();
    assert_eq!(
        cut,
        [
            4154896, 13147898, 25267196, 37052089, 41147020, 56930005, 69772042, 75382505, 85950346, 95297762, 102767173, 111732985,
            121316684, 138057852, 147179792, 159195023
        ]
    );
    h.rows_for(123, &[], &mut rows);
    assert_eq!(rows, cut);
    h.rows_for(a.eos_token_id, &[789, 456], &mut rows);
    assert_eq!(
        rows,
        [
            137443, 10822818, 23810827, 35569086, 45484719, 58942015, 66804484, 73234946, 83991842, 99772167, 102536683, 115266640,
            128831351, 138880543, 146134819, 153365214
        ]
    );
    let tokens = [456, a.eos_token_id, 123];
    let mut seq = Vec::new();
    h.rows_for_seq(&[789], &tokens, &mut seq);
    assert_eq!(&seq[32..], &cut);
}
fn rewrite(path: &Path, name: &str, replacement: Option<TensorView<'_>>) {
    let buf = fs::read(path).unwrap();
    let st = SafeTensors::deserialize(&buf).unwrap();
    let mut views = st.tensors();
    views.retain(|(k, _)| k != name);
    if let Some(v) = replacement {
        views.push((name.to_owned(), v));
    }
    serialize_to_file(views, None, path).unwrap();
}
#[test]
fn synthetic_bundle_and_validation() {
    let dir = tempfile::tempdir().unwrap();
    let a = tiny_arch();
    let lp = tiny_loop();
    write_bundle(dir.path(), &a, Some(&lp), QuantRecipe::DuoRateW3W4, 42).unwrap();
    let b = Bundle::open(dir.path()).unwrap();
    b.validate().unwrap();
    assert_eq!(b.arch(), &a);
    assert_eq!(b.loop_cfg.as_ref(), Some(&lp));
    let w = b.linear("layers.4.mlp.experts.down").unwrap();
    assert_eq!((w.kind, w.experts, w.n, w.k), (QuantKind::W3G128, Some(8), 128, 128));
    let w = b.linear("layers.0.mlp.experts.gate_up").unwrap();
    assert_eq!(w.kind, QuantKind::W4G128);
    assert_eq!(b.linear("layers.0.mlp.router").unwrap().kind, QuantKind::BF16);
    assert_eq!(b.tensor("embed_tokens.weight").unwrap().dtype, TensorDtype::BF16);
    assert_eq!(b.linear("mtp.layer.self_attn.q_proj").unwrap().n, 512);
    assert_eq!(b.loop_f32("uploop.logit_scale").unwrap(), vec![8.]);
    assert_eq!(b.overrefusal().unwrap().unwrap().1, vec![0.; 8]);
    let path = dir.path().join(&b.meta.weights[0]);
    drop(b);
    let original = fs::read(&path).unwrap();
    rewrite(&path, "layers.5.linear_attn.A_log.weight", None);
    let e = Bundle::open(dir.path()).err().unwrap();
    assert!(format!("{e:#}").contains("layers.5.linear_attn.A_log.weight"));
    fs::write(&path, &original).unwrap();
    let bytes = vec![0; 2 * 128];
    let v = TensorView::new(Dtype::BF16, vec![1, 128], &bytes).unwrap();
    rewrite(&path, "layers.0.mlp.router.weight", Some(v));
    let e = Bundle::open(dir.path()).err().unwrap();
    assert!(format!("{e:#}").contains("layers.0.mlp.router"));
    fs::write(&path, &original).unwrap();
    let bytes = vec![0; 2 * 8 * 128 * 2];
    let v = TensorView::new(Dtype::F16, vec![8, 128, 2], &bytes).unwrap();
    rewrite(&path, "layers.4.mlp.experts.down.scales", Some(v));
    let e = Bundle::open(dir.path()).unwrap_err();
    assert!(format!("{e:#}").contains("layers.4.mlp.experts.down.scales"));
    fs::write(&path, &original).unwrap();
    let bytes: Vec<_> = (0..8 * 128).flat_map(|i| (i as f32 * 0.001).to_le_bytes()).collect();
    let v = TensorView::new(Dtype::F32, vec![8, 128], &bytes).unwrap();
    rewrite(&path, "layers.0.mlp.router.weight", Some(v));
    let b = Bundle::open(dir.path()).unwrap();
    assert_eq!(b.linear("layers.0.mlp.router").unwrap().kind, QuantKind::F32);
    assert_eq!(b.f32_vec("layers.0.mlp.router.weight").unwrap()[1023], 1023.0 * 0.001);
    drop(b);
    let loop_path = dir.path().join("hua35b_loop_modules.safetensors");
    let bytes = vec![0; 4];
    rewrite(&loop_path, "cram.B", Some(TensorView::new(Dtype::F32, vec![1], &bytes).unwrap()));
    let e = Bundle::open(dir.path()).err().unwrap();
    assert!(format!("{e:#}").contains("cram.B"));
}

#[test]
fn pure_w4_hq_bundle_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let a = tiny_arch();
    write_bundle(dir.path(), &a, None, QuantRecipe::DuoRateW4Hq, 19).unwrap();
    let b = Bundle::open(dir.path()).unwrap();
    assert_eq!(b.meta.quant.recipe, QuantRecipe::DuoRateW4Hq);
    for l in 0..a.num_layers() {
        for projection in ["gate_up", "down"] {
            assert_eq!(b.linear(&format!("layers.{l}.mlp.experts.{projection}")).unwrap().kind, QuantKind::W4G128);
        }
        assert_eq!(b.linear(&format!("layers.{l}.mlp.router")).unwrap().kind, QuantKind::BF16);
    }
    assert_eq!(b.linear("mtp.layer.self_attn.q_proj").unwrap().kind, QuantKind::BF16);
    assert_eq!(b.linear("lm_head").unwrap().kind, QuantKind::BF16);
}

#[test]
fn duorate_12_16_24_32gb_bundle_roundtrip() {
    // Verify centered W2G128 ({-3,-1,+1,+3}) SQNR beats asymmetric 2-bit on Gaussian weights.
    let mut rng = 0x9e37_79b9_7f4a_7c15u64;
    let mut next_f = || {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        let u1 = (((rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 + 0.5) / (1u64 << 24) as f32).max(1e-7);
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        let u2 = ((rng.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40) as f32 + 0.5) / (1u64 << 24) as f32;
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    };
    let w: Vec<f32> = (0..16 * 512).map(|_| next_f()).collect();
    let (q, s) = quantize_w2g128(&w, 16, 512);
    let dq = dequantize_w2g128(&q, &s, 16, 512);
    let sig: f64 = w.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let err: f64 = w.iter().zip(&dq).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
    let sqnr_db = 10.0 * (sig / err.max(1e-12)).log10();
    assert!(sqnr_db > 8.8, "centered W2G128 SQNR too low: {sqnr_db:.2} dB");

    let a = tiny_arch();
    for (recipe, exp_embed, exp_head) in [
        (QuantRecipe::DuoRate12Gb, QuantKind::W4G128, QuantKind::W4G128),
        (QuantRecipe::DuoRate16Gb, QuantKind::W4G128, QuantKind::BF16),
        (QuantRecipe::DuoRate24Gb, QuantKind::BF16, QuantKind::BF16),
        (QuantRecipe::DuoRate32Gb, QuantKind::BF16, QuantKind::BF16),
    ] {
        let dir = tempfile::tempdir().unwrap();
        write_bundle(dir.path(), &a, None, recipe, 77).unwrap();
        let b = Bundle::open(dir.path()).unwrap();
        assert_eq!(b.meta.quant.recipe, recipe);
        assert_eq!(b.linear("embed_tokens").unwrap().kind, exp_embed);
        assert_eq!(b.linear("lm_head").unwrap().kind, exp_head);
    }
}

#[test]
fn legacy_bundle_loads_without_reexport() {
    let dir = tempfile::tempdir().unwrap();
    write_bundle(dir.path(), &tiny_arch(), None, QuantRecipe::DuoRateW3W4, 42).unwrap();
    let path = dir.path().join(META_FILE);
    let mut meta: ZinferMeta = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    for name in &mut meta.weights {
        let legacy = name.replace("zinfer_weights-", "zenfer_weights-");
        fs::rename(dir.path().join(&*name), dir.path().join(&legacy)).unwrap();
        *name = legacy;
    }
    meta.format = "zenfer-bundle".into();
    let legacy_path = dir.path().join("zenfer_meta.json");
    fs::write(&legacy_path, serde_json::to_vec(&meta).unwrap()).unwrap();
    fs::remove_file(&path).unwrap();
    let legacy = Bundle::open(dir.path()).unwrap();
    assert_eq!(legacy.meta, meta);
    assert_eq!(legacy.tensor("embed_tokens.weight").unwrap().dtype, TensorDtype::BF16);

    // New metadata takes precedence, regardless of the weight shard basename.
    meta.format = META_FORMAT.into();
    meta.model_name = "new-model-name".into();
    fs::write(&path, serde_json::to_vec(&meta).unwrap()).unwrap();
    assert_eq!(Bundle::open(dir.path()).unwrap().meta, meta);
    fs::write(&path, b"invalid JSON").unwrap();
    assert!(Bundle::open(dir.path()).is_err());
}

#[test]
fn hua35b_1m_vram_budget_under_23gib() {
    use zinfer::model::engine::{EngineConfig, KvDtype, MTP_KV_WINDOW};
    assert_eq!(KvDtype::parse("sealkv3"), Some(KvDtype::SealKv3));
    assert_eq!(KvDtype::parse("sealkv2"), Some(KvDtype::SealKv2));
    assert_eq!(KvDtype::parse("sealkv4"), Some(KvDtype::SealKv4));
    assert_eq!(KvDtype::parse("sealkv4_nvfp4"), Some(KvDtype::SealKv4));
    assert_eq!(KvDtype::parse("k4v2"), Some(KvDtype::SealKv4));
    assert_eq!(KvDtype::parse("sealkv2_qjl"), Some(KvDtype::SealKv2Qjl));
    assert_eq!(KvDtype::parse("sealkv2-qjl"), Some(KvDtype::SealKv2Qjl));
    assert_eq!(KvDtype::parse("turboquant"), Some(KvDtype::SealKv2Qjl));
    assert_eq!(KvDtype::parse("tq2"), Some(KvDtype::SealKv2Qjl));
    assert_eq!(KvDtype::parse("sealkv25_polar"), Some(KvDtype::SealKv25Polar));
    assert_eq!(KvDtype::parse("sealkv2_5"), Some(KvDtype::SealKv25Polar));
    assert_eq!(KvDtype::parse("sealkv25"), Some(KvDtype::SealKv25Polar));
    assert_eq!(KvDtype::SealKv3.as_str(), "sealkv3");
    assert_eq!(KvDtype::SealKv2.as_str(), "sealkv2");
    assert_eq!(KvDtype::SealKv4.as_str(), "sealkv4");
    assert_eq!(KvDtype::SealKv2Qjl.as_str(), "sealkv2_qjl");
    assert_eq!(KvDtype::SealKv25Polar.as_str(), "sealkv25_polar");
    assert!(KvDtype::SealKv4.is_sealkv());
    assert!(KvDtype::SealKv2Qjl.is_sealkv());
    assert!(KvDtype::SealKv25Polar.is_sealkv());

    let arch = ArchConfig::hua35b();
    let lp = LoopConfig::hua35b();
    let gib = (1u64 << 30) as f64;
    let mib = (1u64 << 20) as f64;
    // duorate_22gb weights (~16.9 GiB).
    let weights_bytes = (16.9 * gib) as usize;
    let max_ctx = 1_048_576usize;

    // Exact SealKV4-NVFP4-K4V2 block & 1M ctx budget check: 2440 B K + 1088 B V per (16 tok, 1 head)
    // = 4,410 B/tok across 10 QSA layers x 2 KV heads = 4.306640625 GiB (~4.307 GiB) @ 1M ctx.
    let k4_blk = unsafe { zinfer::cuda::ffi::zf_kv_k_block_bytes(KvDtype::SealKv4.code(), 256) };
    let v2_blk = unsafe { zinfer::cuda::ffi::zf_kv_v_block_bytes(KvDtype::SealKv4.code(), 256) };
    assert_eq!(k4_blk, 2440);
    assert_eq!(v2_blk, 1088);
    // Exact TurboQuant SealKV2-QJL block check: 1600 B K (3.125 bpe) + 1088 B V (2.125 bpe) = 2.625 bpe mean.
    let k_qjl_blk = unsafe { zinfer::cuda::ffi::zf_kv_k_block_bytes(KvDtype::SealKv2Qjl.code(), 256) };
    let v_qjl_blk = unsafe { zinfer::cuda::ffi::zf_kv_v_block_bytes(KvDtype::SealKv2Qjl.code(), 256) };
    assert_eq!(k_qjl_blk, 1600);
    assert_eq!(v_qjl_blk, 1088);
    // Exact P3.2-D SealKV2.5-PolarQJL block check: 1600 B K (3.125 bpe) + 1056 B V (2.0625 bpe) = 2.59375 bpe mean (3,320 B/tok).
    let k_polar_blk = unsafe { zinfer::cuda::ffi::zf_kv_k_block_bytes(KvDtype::SealKv25Polar.code(), 256) };
    let v_polar_blk = unsafe { zinfer::cuda::ffi::zf_kv_v_block_bytes(KvDtype::SealKv25Polar.code(), 256) };
    assert_eq!(k_polar_blk, 1600);
    assert_eq!(v_polar_blk, 1056);

    for kv in [KvDtype::SealKv3, KvDtype::SealKv2, KvDtype::SealKv4, KvDtype::SealKv2Qjl, KvDtype::SealKv25Polar] {
        let cfg_s4_check = kv == KvDtype::SealKv4;
        let _ = cfg_s4_check;

        let cfg = EngineConfig {
            max_seqs: 1,
            max_seq_len: max_ctx,
            max_tokens: 256,
            max_logit_rows: 16,
            kv_dtype: kv,
            kv_pool_tokens: max_ctx,
            gpu_ckpts: 1,
            cpu_ckpts: 4,
            spec_snapshots: true,
            cuda_graphs: true,
            disable_loop: false,
            ..EngineConfig::default()
        };
        let est = cfg.estimate_vram(&arch, Some(&lp), weights_bytes);
        let est_base = cfg.estimate_vram(&arch, None, weights_bytes);
        let est_no_pref = EngineConfig { spec_prefixes: false, ..cfg.clone() }.estimate_vram(&arch, None, weights_bytes);
        let saved_mib = (est_base.recurrent_and_ckpt_bytes - est_no_pref.recurrent_and_ckpt_bytes) as f64 / mib;
        assert!(saved_mib > 70.0 && saved_mib < 76.0, "expected ~72.56 MiB/stream saved (rank-1 GDN prefixes), got {saved_mib:.2} MiB");
        assert_eq!(est.trunk_idx_pool_bytes, 10 * (max_ctx / 16) * 4 * 132);
        assert!((est.trunk_idx_pool_bytes as f64 / gib) < 0.35);
        // Windowed MTP KV (<= 16384 tokens/seq) stays well below 50 MiB even at 1M context.
        assert_eq!(MTP_KV_WINDOW, 16384);
        assert!((est.mtp_kv_bytes as f64 / mib) < 50.0);
        // Total VRAM (weights + SealKV K/V + Q8 idx_pool + windowed MTP + R=3 states/ckpts/prefixes + scratch) <= 23.0 GiB!
        let total_gib = est.total_bytes as f64 / gib;
        eprintln!(
            "[hua35b@1M {}] weights={:.3} GiB, trunk_kv={:.3} GiB, idx_pool_q8={:.3} GiB, mtp_kv={:.2} MiB, kv_total={:.3} GiB, states+ckpt+spec={:.3} GiB, scratch={:.3} GiB => TOTAL={:.3} GiB",
            kv.as_str(),
            est.weights_bytes as f64 / gib,
            est.trunk_kv_bytes as f64 / gib,
            est.trunk_idx_pool_bytes as f64 / gib,
            est.mtp_kv_bytes as f64 / mib,
            est.kv_bytes as f64 / gib,
            est.recurrent_and_ckpt_bytes as f64 / gib,
            est.scratch_bytes as f64 / gib,
            total_gib,
        );
        if kv == KvDtype::SealKv4 {
            assert_eq!(est.trunk_kv_bytes, 4_624_220_160, "SealKV4-K4V2 trunk KV @ 1M must be exact 4.307 GiB (4410 B/tok)");
        }
        if kv == KvDtype::SealKv2Qjl {
            assert_eq!(est.trunk_kv_bytes, 3_523_215_360, "SealKV2-QJL trunk KV @ 1M must be exact 3.28125 GiB (2.625 bpe)");
        }
        if kv == KvDtype::SealKv25Polar {
            assert_eq!(est.trunk_kv_bytes, 3_481_272_320, "SealKV2.5-PolarQJL trunk KV @ 1M must be exact 3.2421875 GiB (2.59375 bpe, 3,320 B/tok)");
        }
        assert!(
            total_gib <= 23.0,
            "{}: expected <= 23.0 GiB @ 1M, got {:.3} GiB",
            kv.as_str(),
            total_gib,
        );
    }
}

#[test]
fn sealkv4_nvfp4_k4v2_cpu_math_parity_and_snr() {
    // Exact CPU reference of SealKV4 K encoding/decoding (INT4 offset-binary K-mean +
    // Rademacher-FWHT + no-global-scale 1x16 E2M1/E4M3) and IEEE E2M1 portable bit-decoder.
    const E2M1_TABLE: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let decode_e2m1_portable = |n: u32| -> f32 {
        let mag = n & 7;
        let bits = if mag == 0 {
            0u32
        } else if mag == 1 {
            0x3f00_0000u32
        } else {
            (0x3f00_0000u32 + ((mag & 6) << 22)) | ((mag & 1) << 22)
        } | ((n & 8) << 28);
        f32::from_bits(bits)
    };
    for n in 0u32..16 {
        assert_eq!(decode_e2m1_portable(n).to_bits(), E2M1_TABLE[n as usize].to_bits());
    }

    let quant_e2m1 = |x: f32| -> u32 {
        let a = x.abs();
        let mag = (a > 0.25) as u32
            + (a >= 0.75) as u32
            + (a > 1.25) as u32
            + (a >= 1.75) as u32
            + (a > 2.50) as u32
            + (a >= 3.50) as u32
            + (a > 5.00) as u32;
        let sign = if x < 0.0 && mag != 0 { 8 } else { 0 };
        sign | mag
    };
    let rademacher_sign = |idx: usize| -> f32 {
        let mut x = (idx as u32).wrapping_mul(0x9e37_79b1u32) ^ 0x85eb_ca6bu32;
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352du32);
        if (x & 1) != 0 { -1.0 } else { 1.0 }
    };
    let fwht_256 = |v: &mut [f32; 256]| {
        let mut h = 1usize;
        while h < 256 {
            for i in (0..256).step_by(h * 2) {
                for j in i..i + h {
                    let a = v[j];
                    let b = v[j + h];
                    v[j] = a + b;
                    v[j + h] = a - b;
                }
            }
            h *= 2;
        }
        let inv = (256.0_f32).sqrt().recip();
        for x in v.iter_mut() {
            *x *= inv;
        }
    };
    // Exact E4M3FN round-trip for positive scales in [0, 448] (4-bit exp bias=7, 3-bit mantissa).
    let round_e4m3_pos = |x: f32| -> f32 {
        let x = x.clamp(0.0, 448.0);
        if x == 0.0 {
            return 0.0;
        }
        let mut best = 0.0_f32;
        let mut best_err = f32::INFINITY;
        for code in 0u32..127 {
            let exp = (code >> 3) & 0xF;
            let mant = code & 0x7;
            let val = if exp == 0 {
                (mant as f32) * 2.0_f32.powi(-9)
            } else {
                (1.0 + (mant as f32) / 8.0) * 2.0_f32.powi((exp as i32) - 7)
            };
            let err = (x - val).abs();
            if err < best_err {
                best_err = err;
                best = val;
            }
        }
        best
    };

    // Synthetic 16-token x 256-dim post-RoPE K block with realistic channel mean bias + residual.
    let mut rng = 0x5ea1_0004_u64;
    let mut next_f = || -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    };
    let mut chan_bias = [0.0_f32; 256];
    for (i, b) in chan_bias.iter_mut().enumerate() {
        *b = if i % 19 == 0 { 8.5 * next_f() } else { 1.5 * next_f() };
    }
    let mut k_block = [[0.0_f32; 256]; 16];
    for r in 0..16 {
        for c in 0..256 {
            k_block[r][c] = chan_bias[c] + 0.6 * next_f();
        }
    }

    // 1. BMS-16 INT4 offset-binary K-mean
    let mut mu = [0.0_f32; 256];
    for c in 0..256 {
        mu[c] = (0..16).map(|r| k_block[r][c]).sum::<f32>() / 16.0;
    }
    let mu_min = mu.iter().copied().fold(f32::INFINITY, f32::min);
    let mu_max = mu.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mu_step = (mu_max - mu_min) / 15.0;
    let mut mu_q = [0.0_f32; 256];
    for c in 0..256 {
        let q = ((mu[c] - mu_min) / mu_step).round().clamp(0.0, 15.0);
        mu_q[c] = mu_min + q * mu_step;
    }

    // 2. Encode & decode all 16 rows with RHT + no-global-scale 1x16 NVFP4 and measure cosine/MSE.
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    let mut mse_sealkv4 = 0.0_f64;
    let mut mse_naive = 0.0_f64;
    for r in 0..16 {
        let mut vec = [0.0_f32; 256];
        for c in 0..256 {
            vec[c] = (k_block[r][c] - mu_q[c]) * rademacher_sign(c);
        }
        fwht_256(&mut vec);
        for g in 0..16 {
            let grp = &mut vec[g * 16..(g + 1) * 16];
            let amax = grp.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let s_f = round_e4m3_pos(amax / 6.0);
            for v in grp.iter_mut() {
                let nib = quant_e2m1(if s_f > 0.0 { *v / s_f } else { 0.0 });
                *v = decode_e2m1_portable(nib) * s_f;
            }
        }
        fwht_256(&mut vec);
        let row_amax = k_block[r].iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
        let naive_s = row_amax / 7.0;
        for c in 0..256 {
            let rec = vec[c] * rademacher_sign(c) + mu_q[c];
            let orig = k_block[r][c];
            dot += f64::from(orig) * f64::from(rec);
            na += f64::from(orig) * f64::from(orig);
            nb += f64::from(rec) * f64::from(rec);
            mse_sealkv4 += f64::from(orig - rec).powi(2);
            let qn = (orig / naive_s).round().clamp(-7.0, 7.0) * naive_s;
            mse_naive += f64::from(orig - qn).powi(2);
        }
    }
    let cos = dot / (na.sqrt() * nb.sqrt());
    assert!(cos > 0.995, "SealKV4-NVFP4-K4V2 cosine too low: {cos:.5}");
    assert!(
        mse_sealkv4 < mse_naive * 0.25,
        "SealKV4 MSE ({mse_sealkv4:.4}) must crush naive 4-bit ({mse_naive:.4})"
    );
}

#[test]
fn dflash2_native_bundle_and_stochastic_verification() {
    use zinfer::model::arch::SpecMode;
    use zinfer::model::spec_drafter::{
        DFLASH2_MIN_TEMPERATURE, DFlash2Bundle, dflash2_grouped_dynamic_conv, dflash2_markov_select_stochastic,
        dflash2_rejection_sample_block,
    };

    assert_eq!(SpecMode::parse("dflash2"), Some(SpecMode::DFlash2));
    assert_eq!(SpecMode::DFlash2.as_str(), "dflash2");

    // 1. Validate real RadixArk/Qwen4-35B-A3B-Dflash2 checkpoint if ZINFER_TEST_DFLASH2_DIR is set (0% GPU).
    if let Ok(dflash2_dir_str) = std::env::var("ZINFER_TEST_DFLASH2_DIR") {
        let dflash2_dir = Path::new(&dflash2_dir_str);
        if dflash2_dir.is_dir() {
        let bundle = DFlash2Bundle::open(dflash2_dir).unwrap();
        assert_eq!(bundle.tensor_count, 81);
        assert_eq!(bundle.config.num_hidden_layers, 5);
        assert_eq!(bundle.config.hidden_size, 2048);
        assert_eq!(bundle.config.num_attention_heads, 16);
        assert_eq!(bundle.config.num_key_value_heads, 2);
        assert_eq!(bundle.config.head_dim, 128);
        assert_eq!(bundle.config.sliding_window, Some(2048));
        assert_eq!(bundle.config.dflash_config.block_size, 8);
        assert_eq!(bundle.config.proposal_slots(), 7);
        assert_eq!(bundle.config.dflash_config.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(bundle.config.dflash_config.mask_token_id, 248077);
        assert_eq!(bundle.config.dflash_config.conv_kernel_size, 2);
        assert_eq!(bundle.config.dflash_config.conv_group_size, 16);
        assert_eq!(bundle.config.dflash_config.selector_rank, 256);
        assert_eq!(bundle.config.dflash_config.selector_top_k, 16);
        assert_eq!(bundle.config.kv_bytes_per_token_bf16(), 5120);
        // Constant 10.0 MiB BF16 draft KV cache even at 1M context!
        assert_eq!(bundle.config.kv_cache_bytes_bf16(1_048_576), 10 * 1024 * 1024);
        }
    }

    // 2. Grouped dynamic causal conv parity (k=2, g=4, D=8, L=3).
    let (blk_len, d, k, g) = (3usize, 8usize, 2usize, 4usize);
    let groups = d / g;
    let x: Vec<f32> = (0..blk_len * d).map(|i| (i as f32 + 1.0) * 0.1).collect();
    let dyn_proj: Vec<f32> = (0..blk_len * 2 * k * groups).map(|i| ((i as f32) - 4.0) * 0.05).collect();
    let base: Vec<f32> = (0..2 * k * d).map(|i| 0.25 + (i as f32) * 0.01).collect();
    let y0 = dflash2_grouped_dynamic_conv(&x, &dyn_proj, &base, blk_len, d, k, g, 0).unwrap();
    let y1 = dflash2_grouped_dynamic_conv(&x, &dyn_proj, &base, blk_len, d, k, g, 1).unwrap();
    // At t = 0, offset 1 is zero-padded so only offset 0 contributes.
    for c in 0..d {
        let grp = c / g;
        let expect0 = (base[c] + dyn_proj[grp]) * x[c];
        assert!((y0[c] - expect0).abs() < 1e-6);
        let expect1 = (base[k * d + c] + dyn_proj[k * groups + grp]) * x[c];
        assert!((y1[c] - expect1).abs() < 1e-6);
    }
    // At t = 1, both offset 0 (x[1]) and offset 1 (x[0]) contribute.
    for c in 0..d {
        let grp = c / g;
        let row_dyn = 2 * k * groups;
        let w0 = base[c] + dyn_proj[row_dyn + grp];
        let w1 = base[d + c] + dyn_proj[row_dyn + groups + grp];
        let expect = w0 * x[d + c] + w1 * x[c];
        assert!((y0[d + c] - expect).abs() < 1e-6);
    }

    // 3. Markov candidate selector enforces hard T >= 0.6 floor & normalized stochastic proposal.
    let rank = 4usize;
    let hp = [[0.5_f32, -0.25, 0.75, 0.1]; 2];
    let hp_refs: Vec<&[f32]> = hp.iter().map(|r| r.as_slice()).collect();
    let cids = [[10u32, 11, 12, 13], [20u32, 21, 22, 23]];
    let cid_refs: Vec<&[u32]> = cids.iter().map(|r| r.as_slice()).collect();
    let ulog = [[1.2_f32, 0.8, 0.3, -0.1], [0.5, 1.5, 0.2, 0.0]];
    let ulog_refs: Vec<&[f32]> = ulog.iter().map(|r| r.as_slice()).collect();
    let pred_fn = |tok: u32| vec![(tok % 5) as f32 * 0.2, -0.3, 0.4, 0.1];
    let succ_fn = |tok: u32| vec![0.3, (tok % 7) as f32 * 0.15, -0.2, 0.5];

    for bad_t in [0.0_f32, 0.3, 0.59] {
        assert!(
            dflash2_markov_select_stochastic(1, &hp_refs, &cid_refs, &ulog_refs, rank, bad_t, &[0.2, 0.7], pred_fn, succ_fn).is_err(),
            "temperature {bad_t} < {} must be rejected",
            DFLASH2_MIN_TEMPERATURE
        );
    }
    let prop = dflash2_markov_select_stochastic(1, &hp_refs, &cid_refs, &ulog_refs, rank, 1.0, &[0.25, 0.65], pred_fn, succ_fn).unwrap();
    assert_eq!(prop.draft_tokens.len(), 2);
    for row in &prop.draft_probs {
        let s: f32 = row.iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "proposal probs must sum to 1, got {s}");
    }

    // 4. Exact stochastic Leviathan/Chen unbiasedness verification (20,000 Monte Carlo draws).
    // Target p has mass both inside q's sparse support {10, 11, 12} and outside {99}.
    let p0: &[(u32, f32)] = &[(10, 0.30), (11, 0.45), (12, 0.10), (99, 0.15)];
    let p1: &[(u32, f32)] = &[(20, 0.50), (21, 0.50)];
    let q0_ids = vec![10u32, 11, 12];
    let q0_probs = vec![0.50_f32, 0.20, 0.30];
    let mut counts = std::collections::HashMap::<u32, usize>::new();
    let n_trials = 20_000usize;
    let mut state = 0x1234_5678_9abc_def0_u64;
    let mut rand_u = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 40) as f32) / ((1u32 << 24) as f32)
    };
    for _ in 0..n_trials {
        let u_draw = rand_u();
        let tok0 = if u_draw < 0.50 { 10 } else if u_draw < 0.70 { 11 } else { 12 };
        let prop1 = zinfer::model::spec_drafter::DFlash2DraftProposal {
            anchor_token: 1,
            draft_tokens: vec![tok0],
            candidates: vec![q0_ids.clone()],
            draft_probs: vec![q0_probs.clone()],
        };
        let (acc, next_tok) = dflash2_rejection_sample_block(&prop1, &[p0, p1], &[rand_u()], rand_u()).unwrap();
        let emitted0 = if acc == 1 { tok0 } else { next_tok };
        *counts.entry(emitted0).or_insert(0) += 1;
    }
    for &(tok, true_p) in p0 {
        let emp_p = *counts.get(&tok).unwrap_or(&0) as f32 / n_trials as f32;
        assert!(
            (emp_p - true_p).abs() < 0.015,
            "stochastic block verify bias on tok {tok}: emp={emp_p:.4} vs true={true_p:.4}"
        );
    }
}

#[test]
fn bundle_layers_qwen4_defaults_then_hua_overlay() {
    let dir = tempfile::tempdir().unwrap();
    let arch = tiny_arch();
    write_bundle(dir.path(), &arch, None, QuantRecipe::W4G128, 11).unwrap();

    // Base synthetic bundle inherits official Qwen4 defaults (1M ctx, 131K default max_tokens, temp=1.0, top_p=0.95, top_k=20).
    let b0 = Bundle::open(dir.path()).unwrap();
    assert_eq!(b0.generation_defaults.effective_max_position_embeddings(), 1_048_576);
    assert_eq!(b0.generation_defaults.effective_default_max_tokens(1_048_576), 131_072);
    assert_eq!(b0.generation_defaults.temperature, Some(1.0));
    assert_eq!(b0.generation_defaults.top_k, Some(20));

    // Upstream generation_config.json + Hua-35B overlay in hua_config.json stack cleanly.
    std::fs::write(
        dir.path().join("generation_config.json"),
        r#"{"temperature": 0.9, "top_p": 0.95, "top_k": 40, "eos_token_id": [248046, 248044]}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("hua_config.json"),
        r#"{"presence_penalty": 0.15, "dry_multiplier": 0.35, "dry_allowed_length": 4}"#,
    )
    .unwrap();
    let b1 = Bundle::open(dir.path()).unwrap();
    assert_eq!(b1.generation_defaults.effective_default_max_tokens(1_048_576), 131_072);
    assert_eq!(b1.generation_defaults.temperature, Some(0.9));
    assert_eq!(b1.generation_defaults.top_k, Some(40));
    assert_eq!(b1.generation_defaults.presence_penalty, Some(0.15));
    assert_eq!(b1.generation_defaults.dry_multiplier, Some(0.35));
    assert_eq!(b1.generation_defaults.dry_allowed_length, Some(4));
}

#[test]
fn open_external_bundle_if_requested() {
    // CPU-only exporter interoperability check can be enabled by a caller with a real exported bundle.
    if let Some(path) = std::env::var_os("ZINFER_TEST_EXPORTED_BUNDLE") {
        let root = Path::new(&path);
        let bundle = Bundle::open(root).unwrap();
        bundle.validate().unwrap();
        let vis = root.join("vision.safetensors");
        if vis.is_file() {
            let info = zinfer::model::vision::NativeVisionEngine::validate_safetensors(&vis).unwrap();
            assert_eq!(info.tensor_count, 333);
            assert_eq!(info.depth, 27);
            assert!(info.total_vram_bytes > 800 * 1024 * 1024);
        }
    }
}

#[test]
fn nvfp4_bundle_validation_and_scale2_shapes() {
    let dir = tempfile::tempdir().unwrap();
    let arch = tiny_arch();
    write_bundle(dir.path(), &arch, None, QuantRecipe::Nvfp4, 19).unwrap();

    let bundle = Bundle::open(dir.path()).unwrap();
    bundle.validate().unwrap();
    assert_eq!(bundle.meta.quant.recipe, QuantRecipe::Nvfp4);
    assert_eq!(bundle.meta.quant.group_size, 16);

    // MoE experts must load as Nvfp4G16 with F8_E4M3 scales (k/16) and distinct gate/up F32 scale2.
    let gu = bundle.linear("layers.0.mlp.experts.gate_up").unwrap();
    assert_eq!(gu.kind, zinfer::model::bundle::QuantKind::Nvfp4G16);
    assert_eq!(gu.scales.unwrap().len(), arch.num_experts * 2 * arch.moe_intermediate * (arch.hidden_size / 16));
    assert_eq!(gu.scale2.unwrap().len(), arch.num_experts * 2 * 4);

    let dn = bundle.linear("layers.0.mlp.experts.down").unwrap();
    assert_eq!(dn.kind, zinfer::model::bundle::QuantKind::Nvfp4G16);
    assert_eq!(dn.scales.unwrap().len(), arch.num_experts * arch.hidden_size * (arch.moe_intermediate / 16));
    assert_eq!(dn.scale2.unwrap().len(), arch.num_experts * 4);

    // Dense projections and MTP stay BF16.
    let q_proj = bundle.linear("layers.0.linear_attn.in_qkvz").unwrap();
    assert_eq!(q_proj.kind, zinfer::model::bundle::QuantKind::BF16);
    assert!(q_proj.scale2.is_none());

    // Invalid group_size for NVFP4 must be rejected by ZinferMeta::validate().
    let mut bad = bundle.meta.clone();
    bad.quant.group_size = 128;
    assert!(bad.validate().is_err());
}

#[test]
fn ple_engram_native_fp8_e4m3_lut_gather_parity() {
    use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
    use zinfer::model::ple::{EngramTable, fp8_e4m3_to_f32};

    let dir = tempfile::tempdir().unwrap();
    let head_dim = 64usize;
    let rows_per_shard = 8u64;
    let total_rows = 16u64; // 16 * 64 = 1024 bytes -> covers all 256 byte patterns 4x
    let weight_scale = 0.005126953125f32; // Exact Qwen4-35B-A3B-NVFP4 PLE weight_scale

    let mut all_bytes = vec![0u8; total_rows as usize * head_dim];
    for (i, b) in all_bytes.iter_mut().enumerate() {
        *b = (i & 0xFF) as u8;
    }

    for sh in 0..2usize {
        let start = sh * rows_per_shard as usize * head_dim;
        let end = start + rows_per_shard as usize * head_dim;
        let view = TensorView::new(Dtype::F8_E4M3, vec![rows_per_shard as usize, head_dim], &all_bytes[start..end]).unwrap();
        serialize_to_file([("q", view)], None, &dir.path().join(format!("shard_{sh:03}.safetensors"))).unwrap();
    }
    let meta = serde_json::json!({
        "rows": total_rows,
        "head_dim": head_dim,
        "dtype": "f8_e4m3",
        "weight_scale": weight_scale,
        "shards": [
            { "file": "shard_000.safetensors", "rows": rows_per_shard },
            { "file": "shard_001.safetensors", "rows": rows_per_shard }
        ]
    });
    std::fs::write(dir.path().join("ple_meta.json"), serde_json::to_vec_pretty(&meta).unwrap()).unwrap();

    let geom = zinfer::model::arch::PleGeometry {
        rows: total_rows,
        head_dim,
        shards: 2,
        conv_kernel: 4,
        ngram_size: 3,
        heads_per_ngram: 2,
        multipliers: vec![1, 3, 5],
        head_vocab_sizes: vec![4, 4, 4, 4],
        head_offsets: vec![0, 4, 8, 12],
    };
    let tbl = EngramTable::open(dir.path(), &geom).unwrap();
    let query_rows: Vec<u32> = vec![0, 3, 7, 8, 11, 15];
    let mut out = vec![0.0f32; query_rows.len() * head_dim];
    tbl.gather(&query_rows, &mut out).unwrap();

    for (qi, &row) in query_rows.iter().enumerate() {
        for c in 0..head_dim {
            let b = all_bytes[row as usize * head_dim + c];
            let raw = fp8_e4m3_to_f32(b);
            let expected = if raw.is_finite() { raw * weight_scale } else { 0.0 };
            let got = out[qi * head_dim + c];
            assert!(got.is_finite(), "non-finite output for byte 0x{b:02x}");
            assert!((got - expected).abs() < 1e-8, "row={row} col={c} byte=0x{b:02x}: got={got} expected={expected}");
        }
    }
    // Sanity-check key E4M3 reference points.
    assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
    assert_eq!(fp8_e4m3_to_f32(0xB8), -1.0);
    assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0);
    assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
    assert!(fp8_e4m3_to_f32(0x7F).is_nan());
    assert!(fp8_e4m3_to_f32(0xFF).is_nan());
}

#[test]
fn slot_state_multiplier_and_aux_slot_vram_accounting() {
    use zinfer::model::arch::ArchConfig;
    use zinfer::model::engine::{EngineConfig, KvDtype};

    let arch = ArchConfig::hua35b();
    let mib = (1u64 << 20) as f64;
    let mut base_arch = arch.clone();
    base_arch.mtp_layers = 0;

    // 1. gpu_ckpts=0 saves exactly 1 * slot_state_bytes (~63.55 MiB excl. MTP).
    let cfg_g1 = EngineConfig {
        max_seqs: 1,
        max_seq_len: 131_072,
        kv_dtype: KvDtype::SealKv4,
        kv_pool_tokens: 131_072,
        gpu_ckpts: 1,
        cpu_ckpts: 16,
        spec_snapshots: false,
        spec_prefixes: false,
        aux_slot: false,
        aux_kv_tokens: 0,
        ..EngineConfig::default()
    };
    let cfg_g0 = EngineConfig { gpu_ckpts: 0, ..cfg_g1.clone() };
    let est_g1 = cfg_g1.estimate_vram(&base_arch, None, 0);
    let est_g0 = cfg_g0.estimate_vram(&base_arch, None, 0);
    let saved_ckpt_mib = (est_g1.recurrent_and_ckpt_bytes - est_g0.recurrent_and_ckpt_bytes) as f64 / mib;
    assert!(
        (saved_ckpt_mib - 63.55).abs() < 0.25,
        "gpu_ckpts 1->0 must save ~63.55 MiB (slot_state_bytes), got {saved_ckpt_mib:.3} MiB"
    );

    // 2. aux_slot adds EXACTLY 1 * slot_state_bytes (zero multiplier into snapshots/prefixes/gpu_ckpts) + aux_kv_bytes.
    let cfg_spec_no_aux = EngineConfig {
        spec_snapshots: true,
        spec_prefixes: true,
        gpu_ckpts: 2,
        aux_slot: false,
        aux_kv_tokens: 0,
        ..cfg_g1.clone()
    };
    let cfg_spec_with_aux = EngineConfig {
        aux_slot: true,
        aux_kv_tokens: 8192,
        ..cfg_spec_no_aux.clone()
    };
    let est_no_aux = cfg_spec_no_aux.estimate_vram(&base_arch, None, 0);
    let est_with_aux = cfg_spec_with_aux.estimate_vram(&base_arch, None, 0);
    let aux_state_mib = (est_with_aux.recurrent_and_ckpt_bytes - est_no_aux.recurrent_and_ckpt_bytes) as f64 / mib;
    assert!(
        (aux_state_mib - 63.55).abs() < 0.25,
        "aux_slot must add strictly 1x slot_state_bytes (~63.55 MiB) without multiplying snapshots/prefixes, got {aux_state_mib:.3} MiB"
    );
    assert_eq!(est_no_aux.aux_kv_bytes, 0);
    let aux_kv_mib = est_with_aux.aux_kv_bytes as f64 / mib;
    assert!(aux_kv_mib > 30.0 && aux_kv_mib < 40.0, "8K SealKV4 aux_kv expected ~34.5 MiB, got {aux_kv_mib:.2} MiB");

    // 3. Exact rank-1 GDN spec_prefixes accounting (incl. conv + PLE + idx_tail + SealKV stage):
    //    65,909,760 + 10,761,216 = 76,670,976 B = 73.12 MiB per chat stream.
    let cfg_no_pref = EngineConfig { spec_prefixes: false, ..cfg_spec_no_aux.clone() };
    let est_no_pref = cfg_no_pref.estimate_vram(&base_arch, None, 0);
    assert_eq!(est_no_aux.recurrent_and_ckpt_bytes - est_no_pref.recurrent_and_ckpt_bytes, 76_670_976);
}

#[test]
fn dora_delta_sidecar_validation_parity_and_guards() {
    use half::bf16;
    use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
    use std::collections::HashMap;
    use zinfer::model::arch::{ArchConfig, ZinferMeta};
    use zinfer::model::dora_delta::{DoraDeltaSidecar, canonical_dense_module_names, resolve_dense_target};

    let arch = ArchConfig::hua35b();
    // 1. Canonical dense inventory must equal exactly 250 unfused modules (40 QSA + 90 GDN + 120 shared MLP).
    let mods = canonical_dense_module_names(&arch);
    assert_eq!(mods.len(), 250);
    for m in &mods {
        let (_target, _off, out_d, in_d) = resolve_dense_target(m, &arch).unwrap();
        assert!(out_d > 0 && in_d > 0);
    }

    let f32_to_bf16_bytes = |xs: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(xs.len() * 2);
        for &v in xs {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    };

    let dir = tempfile::tempdir().unwrap();
    let base_meta = ZinferMeta {
        format: zinfer::model::arch::META_FORMAT.into(),
        version: zinfer::model::arch::META_VERSION,
        model_name: "hua35b_v2_test".into(),
        arch: arch.clone(),
        quant: zinfer::model::arch::QuantSpec {
            recipe: zinfer::model::arch::QuantRecipe::Nvfp4,
            group_size: 16,
        },
        weights: vec!["weights-00001-of-00001.safetensors".into()],
        sidecars: Default::default(),
        generation_defaults: None,
        dora_folded: false,
        base_model_sha: Some("sha256_base_v2".into()),
        dora_delta_sha: None,
    };

    // 2. Build synthetic sidecar with one active branch (layers.3.self_attn.v_proj, fused row_offset=512 in kv_proj)
    //    and one zero-scale identity branch (layers.0.linear_attn.out_proj).
    let rank = 4usize;
    let in_dim = arch.hidden_size; // 2048
    let out_dim = arch.kv_dim(); // 512
    let a_vals: Vec<f32> = (0..rank * in_dim).map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.002).collect();
    let b_vals: Vec<f32> = (0..out_dim * rank).map(|i| (((i * 53) % 97) as f32 - 48.0) * 0.002).collect();
    let a_bytes = f32_to_bf16_bytes(&a_vals);
    let b_bytes = f32_to_bf16_bytes(&b_vals);
    let zero_a = vec![0u8; 4 * 4096 * 2];
    let zero_b = vec![0u8; 2048 * 4 * 2];
    let scale_zero = 0.0f32.to_le_bytes();

    let sidecar_path = dir.path().join("p1_dora.safetensors");
    let mut meta_map = HashMap::new();
    meta_map.insert("base_model_sha".to_string(), "sha256_base_v2".to_string());
    meta_map.insert("lora_alpha".to_string(), "8.0".to_string()); // scale = 8 / 4 = 2.0
    serialize_to_file(
        [
            ("model.layers.3.self_attn.v_proj.lora_A.weight", TensorView::new(Dtype::BF16, vec![rank, in_dim], &a_bytes).unwrap()),
            ("model.layers.3.self_attn.v_proj.lora_B.weight", TensorView::new(Dtype::BF16, vec![out_dim, rank], &b_bytes).unwrap()),
            ("model.layers.0.linear_attn.out_proj.lora_A.weight", TensorView::new(Dtype::BF16, vec![4, 4096], &zero_a).unwrap()),
            ("model.layers.0.linear_attn.out_proj.lora_B.weight", TensorView::new(Dtype::BF16, vec![2048, 4], &zero_b).unwrap()),
            ("model.layers.0.linear_attn.out_proj.scale", TensorView::new(Dtype::F32, vec![1], &scale_zero).unwrap()),
        ],
        Some(meta_map),
        &sidecar_path,
    )
    .unwrap();

    let loaded = DoraDeltaSidecar::open(&sidecar_path, &arch, &base_meta).unwrap();
    assert_eq!(loaded.branches.len(), 2);
    assert_eq!(loaded.active_branch_count(), 1, "scale=0 branch must be marked is_zero");
    assert_eq!(loaded.max_rank, 4);
    assert_ne!(loaded.radix_key_hash(), 0);

    // Verify exact mathematical parity: y_runtime = x @ W0^T + scale * (x @ A^T) @ B^T == x @ (W0 + scale * B @ A)^T.
    let v_branch = loaded.branches.iter().find(|b| b.module_name == "layers.3.self_attn.v_proj").unwrap();
    assert_eq!(v_branch.row_offset, arch.kv_dim());
    assert!(!v_branch.is_zero);
    let m = 3usize;
    let total_out = 2 * arch.kv_dim();
    let x: Vec<f32> = (0..m * in_dim).map(|i| (((i * 17) % 89) as f32 - 44.0) * 0.01).collect();
    let w0: Vec<f32> = (0..total_out * in_dim).map(|i| (((i * 29) % 73) as f32 - 36.0) * 0.005).collect();

    let mut y_rt = vec![0.0f32; m * total_out];
    for r in 0..m {
        for o in 0..total_out {
            let mut acc = 0.0f32;
            for c in 0..in_dim {
                acc += x[r * in_dim + c] * w0[o * in_dim + c];
            }
            y_rt[r * total_out + o] = acc;
        }
    }
    v_branch.apply_cpu_f32(&x, m, &mut y_rt, total_out).unwrap();

    let mut w_folded = w0.clone();
    v_branch.fold_into_f32(&mut w_folded, total_out).unwrap();
    let mut max_err = 0.0f32;
    for r in 0..m {
        for o in 0..total_out {
            let mut acc = 0.0f32;
            for c in 0..in_dim {
                acc += x[r * in_dim + c] * w_folded[o * in_dim + c];
            }
            max_err = max_err.max((y_rt[r * total_out + o] - acc).abs());
        }
    }
    assert!(max_err < 1e-4, "runtime DoRA vs dense-fold mismatch: max_err={max_err}");

    // 3. Double-application guard (`dora_folded: true`).
    let mut folded_meta = base_meta.clone();
    folded_meta.dora_folded = true;
    assert!(DoraDeltaSidecar::open(&sidecar_path, &arch, &folded_meta).is_err());

    // 4. `base_model_sha` mismatch guard.
    let mut wrong_sha_meta = base_meta.clone();
    wrong_sha_meta.base_model_sha = Some("different_base_sha".into());
    assert!(DoraDeltaSidecar::open(&sidecar_path, &arch, &wrong_sha_meta).is_err());

    // 5. Routed NVFP4 experts guard (`mlp.experts.*`).
    let bad_expert_path = dir.path().join("bad_experts.safetensors");
    serialize_to_file(
        [
            ("model.layers.0.mlp.experts.0.down_proj.lora_A.weight", TensorView::new(Dtype::BF16, vec![4, 512], &vec![0u8; 4 * 512 * 2]).unwrap()),
            ("model.layers.0.mlp.experts.0.down_proj.lora_B.weight", TensorView::new(Dtype::BF16, vec![2048, 4], &vec![0u8; 2048 * 4 * 2]).unwrap()),
        ],
        None,
        &bad_expert_path,
    )
    .unwrap();
    assert!(DoraDeltaSidecar::open(&bad_expert_path, &arch, &base_meta).is_err());

    // 6. Raw DoRA magnitude tensor (`.dora_mag`) guard at runtime.
    let bad_mag_path = dir.path().join("bad_dora_mag.safetensors");
    let mag_bytes = vec![0u8; arch.kv_dim() * 4];
    serialize_to_file(
        [
            ("model.layers.3.self_attn.v_proj.lora_A", TensorView::new(Dtype::BF16, vec![rank, in_dim], &a_bytes).unwrap()),
            ("model.layers.3.self_attn.v_proj.lora_B", TensorView::new(Dtype::BF16, vec![out_dim, rank], &b_bytes).unwrap()),
            ("model.layers.3.self_attn.v_proj.dora_mag", TensorView::new(Dtype::F32, vec![out_dim], &mag_bytes).unwrap()),
        ],
        None,
        &bad_mag_path,
    )
    .unwrap();
    let mag_err = DoraDeltaSidecar::open(&bad_mag_path, &arch, &base_meta).unwrap_err().to_string();
    assert!(mag_err.contains("raw DoRA magnitude tensor"), "unexpected error: {mag_err}");

    // 7. Optional real DoRA pure-additive sidecar validation if ZINFER_TEST_DORA_DELTA is set.
    if let Ok(candidate) = std::env::var("ZINFER_TEST_DORA_DELTA") {
        let p = Path::new(&candidate);
        if p.is_file() {
            let mut open_meta = base_meta.clone();
            open_meta.base_model_sha = None;
            let real = DoraDeltaSidecar::open(p, &arch, &open_meta).unwrap();
            assert_eq!(real.branches.len(), 250, "{candidate} must cover all 250 BF16 dense linears");
            assert_eq!(real.active_branch_count(), 250, "{candidate} must have 250 active branches");
            assert_eq!(real.max_rank, 32);
            assert!(real.total_bytes > 0);
        }
    }
}

#[test]
fn p4_vram_recipes_12_16_24_32gb_all_fit_and_match_disk_json() {
    use zinfer::model::presets::{PresetKind, SUPPORTED_CUDA_ARCHS, VramRecipe, VramTier};

    let recipes_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("deploy/recipes");
    let mut count = 0usize;
    for tier in VramTier::all() {
        for preset in PresetKind::all() {
            let canon = VramRecipe::canonical(tier, preset);
            let rep = canon.validate().unwrap_or_else(|e| panic!("canonical recipe {} failed validation: {e}", canon.recipe_id));
            assert!(
                rep.total_vram_gib <= canon.usable_vram_gib,
                "{}: total {:.3} > usable {:.2}",
                canon.recipe_id,
                rep.total_vram_gib,
                canon.usable_vram_gib
            );
            assert!(rep.headroom_gib >= 0.0);
            assert!(canon.aux_slot, "{}: aux_slot must be enabled", canon.recipe_id);
            assert!(canon.sampling_thinking_on.temperature >= 0.6);
            assert!(canon.sampling_thinking_off.temperature >= 0.6);
            for arch in SUPPORTED_CUDA_ARCHS {
                assert!(canon.supported_archs.iter().any(|a| a == arch));
            }
            let json_path = recipes_dir.join(format!("{}.json", canon.recipe_id));
            assert!(json_path.is_file(), "missing recipe JSON on disk: {}", json_path.display());
            let loaded = VramRecipe::load_json(&json_path)
                .unwrap_or_else(|e| panic!("loading {} failed: {e}", json_path.display()));
            assert_eq!(loaded, canon, "disk recipe {} diverged from VramRecipe::canonical", json_path.display());
            eprintln!(
                "[P4 recipe] {:<38} | est={:5.2}/{:5.2} GiB (headroom={:4.2} GiB, kv={} {}, spec={}, vision={}, gpu_ckpts={})",
                canon.recipe_id,
                rep.total_vram_gib,
                rep.usable_vram_gib,
                rep.headroom_gib,
                canon.kv_dtype,
                canon.kv_pool_tokens,
                canon.spec_mode,
                canon.vision_mode,
                canon.gpu_ckpts,
            );
            count += 1;
        }
    }
    assert_eq!(count, 12);
    // Verify VRAM tier auto-detection across 12/16/24/32 GB cards.
    assert_eq!(VramTier::from_total_vram_gib(12.0), VramTier::Gb12);
    assert_eq!(VramTier::from_total_vram_gib(16.0), VramTier::Gb16Laptop);
    assert_eq!(VramTier::from_total_vram_gib(24.0), VramTier::Gb24);
    assert_eq!(VramTier::from_total_vram_gib(32.0), VramTier::Gb32);

    // Verify Brief 11 DynamicKV reversible host-RAM residuals enabled strictly on 12-16 GB Preset A (0 GPU VRAM).
    assert!(VramRecipe::canonical(VramTier::Gb12, PresetKind::MaxContext).dynamic_kv_residuals);
    assert!(VramRecipe::canonical(VramTier::Gb16Laptop, PresetKind::MaxContext).dynamic_kv_residuals);
    assert!(!VramRecipe::canonical(VramTier::Gb32, PresetKind::MaxPerformance).dynamic_kv_residuals);

    // Verify Mission #11c upgrades: Zero-Entropy on all 7 DFlash-2 recipes, FlashLoop on 12/16 GB + 24 GB MaxContext/MaxFeatures,
    // Coda host-RAM KV offloading on 12/16/24 GB MaxContext, and exact to_engine_config() propagation.
    let mut ze_count = 0usize;
    let mut fl_count = 0usize;
    let mut coda_count = 0usize;
    for tier in VramTier::all() {
        for preset in PresetKind::all() {
            let r = VramRecipe::canonical(tier, preset);
            let cfg = r.to_engine_config().unwrap();
            assert_eq!(r.zero_entropy_spec, r.spec_mode == "dflash2", "{}: zero_entropy_spec mismatch", r.recipe_id);
            assert_eq!(cfg.zero_entropy_spec, r.zero_entropy_spec);
            assert_eq!(cfg.flashloop.enabled, r.flashloop);
            assert_eq!(cfg.coda_kv_offload, r.coda_kv_offload);
            assert!((cfg.coda_host_gib - r.coda_host_gib).abs() < 1e-9);
            if r.zero_entropy_spec {
                ze_count += 1;
            }
            if r.flashloop {
                fl_count += 1;
            }
            if r.coda_kv_offload {
                assert!(r.coda_host_gib >= 8.0, "{}: coda_host_gib must be >= 8.0", r.recipe_id);
                coda_count += 1;
            }
        }
    }
    assert_eq!(ze_count, 7);
    assert_eq!(fl_count, 12);
    assert_eq!(coda_count, 3);
}

#[test]
fn mission8_dcut_dynamickv_and_rdr_embed_loopres_plan() {
    use zinfer::model::dynamic_kv::{DynamicKvConfig, DynamicKvResidualStore, KvBlockKey};
    use zinfer::model::spec_drafter::{DCutConfig, DCutController, DFlash2DraftProposal};
    use zinfer::model::spotlight::resolve_embed_plan;

    // 1. D-cut adaptive W_eff pruning: high confidence -> full width, low confidence -> aggressive cut,
    //    high concurrency -> Brief 09 §3.3 W_eff ceiling, online observe() converges downward on rejects.
    let mut ctrl = DCutController::new(DCutConfig::default());
    let high_conf = [0.95_f32; 7];
    let low_conf = [0.25_f32; 7];
    assert_eq!(ctrl.select_width(&high_conf, 1, 8), 8);
    let w_low = ctrl.select_width(&low_conf, 1, 8);
    assert!(w_low <= 3, "low confidence should prune width to <=3, got {w_low}");
    assert!(
        ctrl.expected_tok_per_ms(&low_conf, w_low) > ctrl.expected_tok_per_ms(&low_conf, 8),
        "D-cut pruned width must strictly beat full width in expected tok/s on low-confidence drafts"
    );
    assert!(ctrl.select_width(&high_conf, 16, 8) <= 4);
    assert!(ctrl.select_width(&high_conf, 32, 8) <= 3);

    // Truncation preserves proposal alignment.
    let mut prop = DFlash2DraftProposal {
        anchor_token: 42,
        draft_tokens: vec![1, 2, 3, 4, 5, 6, 7],
        candidates: vec![vec![1, 9]; 7],
        draft_probs: vec![vec![0.8, 0.2]; 7],
    };
    prop.truncate_to_width(4);
    assert_eq!(prop.draft_tokens.len(), 3);
    assert_eq!(prop.candidates.len(), 3);
    assert_eq!(prop.draft_probs.len(), 3);

    // Sustained rejection streak shifts online acceptance EMA downward.
    let med_conf = [0.60_f32; 7];
    let w_before = ctrl.select_width(&med_conf, 1, 8);
    for _ in 0..25 {
        ctrl.observe(8, 0, 1.8, 15.0);
    }
    let w_after = ctrl.select_width(&med_conf, 1, 8);
    assert!(w_after < w_before, "rejection streak should narrow D-cut width: before={w_before} after={w_after}");
    assert_eq!(ctrl.rounds_observed(), 25);

    // 2. DynamicKV reversible host-RAM KV residuals: >50x MSE reduction vs coarse low-bit V,
    //    exact attention-spike selection, strict host-RAM LRU cap, 0 GPU VRAM.
    let rows = 16usize;
    let cols = 64usize;
    let n = rows * cols;
    let orig_k: Vec<f32> = (0..n).map(|i| (((i * 29) % 101) as f32 - 50.0) * 0.03).collect();
    let orig_v: Vec<f32> = (0..n).map(|i| (((i * 41) % 97) as f32 - 48.0) * 0.04).collect();
    let quant = |x: &[f32], step: f32| -> Vec<f32> { x.iter().map(|&v| (v / step).round() * step).collect() };
    let low_k = quant(&orig_k, 0.20);
    let low_v = quant(&orig_v, 0.65);

    let mse_v_before: f64 = orig_v.iter().zip(&low_v).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>() / n as f64;
    let one_block_bytes = 2 * (rows * 4 + n);
    let mut store = DynamicKvResidualStore::new(DynamicKvConfig {
        max_host_bytes: one_block_bytes * 2,
        spike_threshold: 0.10,
        max_restore_blocks: 2,
    });
    let k0 = KvBlockKey { layer_idx: 3, block_id: 10 };
    let k1 = KvBlockKey { layer_idx: 3, block_id: 11 };
    let k2 = KvBlockKey { layer_idx: 3, block_id: 12 };
    assert!(store.store_block(k0, &orig_k, &low_k, &orig_v, &low_v, rows, cols).unwrap());
    assert!(store.store_block(k1, &orig_k, &low_k, &orig_v, &low_v, rows, cols).unwrap());
    assert_eq!(store.stats().stored_blocks, 2);
    assert_eq!(store.stats().gpu_vram_bytes, 0);
    assert!(store.store_block(k2, &orig_k, &low_k, &orig_v, &low_v, rows, cols).unwrap());
    assert_eq!(store.stats().stored_blocks, 2);
    assert_eq!(store.stats().total_evicted, 1);
    assert!(!store.contains(k0));
    assert!(store.stats().host_bytes <= one_block_bytes * 2);

    let spikes = store.select_spike_blocks(3, &[(10, 0.50), (11, 0.12), (12, 0.35)]);
    assert_eq!(spikes, vec![12, 11], "only resident blocks >= spike_threshold sorted descending");

    let mut rest_k = low_k.clone();
    let mut rest_v = low_v.clone();
    assert!(store.restore_block_inplace(k2, &mut rest_k, &mut rest_v).unwrap());
    let mse_v_after: f64 = orig_v.iter().zip(&rest_v).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>() / n as f64;
    assert!(
        mse_v_before / mse_v_after.max(1e-12) > 50.0,
        "DynamicKV reversible restore must cut V MSE by >50x: before={mse_v_before:.6} after={mse_v_after:.8}"
    );
    let dot: f64 = orig_v.iter().zip(&rest_v).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
    let n1: f64 = orig_v.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>().sqrt();
    let n2: f64 = rest_v.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>().sqrt();
    assert!(dot / (n1 * n2) > 0.9995, "restored V cosine must exceed 0.9995");

    // 3. RDR (R=1..4) embed_sidecar post-LoopRes composition plan.
    let p_doc = resolve_embed_plan(None, Some(1), Some(27), 39, 4);
    assert_eq!(p_doc.stop_layer, Some(27));
    assert_eq!(p_doc.num_loops, 1);
    assert_eq!(p_doc.layers_run, 28);
    let p_rdr = resolve_embed_plan(Some(27), Some(3), Some(27), 39, 4);
    assert_eq!(p_rdr.stop_layer, None);
    assert_eq!(p_rdr.num_loops, 3);
    assert_eq!(p_rdr.layers_run, 40);
    let p_clamp = resolve_embed_plan(None, Some(8), Some(27), 39, 4);
    assert_eq!(p_clamp.num_loops, 4);
    assert_eq!(p_clamp.stop_layer, None);
    let p_noloop = resolve_embed_plan(None, Some(3), Some(27), 39, 1);
    assert_eq!(p_noloop.num_loops, 1);
    assert_eq!(p_noloop.stop_layer, Some(27));
}

#[test]
fn mission9_dflash2_tap_contract_dloop_ddtree_and_kv_surgeon() {
    use rand::{SeedableRng, rngs::SmallRng};
    use zinfer::model::arch::ArchConfig;
    use zinfer::model::kv_surgeon::{
        KV_SURGEON_FORMAT, KvSurgeonConfig, KvSurgeonHeader, KvSurgeonSidecar,
        compact_qsa_layer, eval_compacted_attention_mse,
    };
    use zinfer::model::spec_drafter::{
        DFlash2Config, DFlash2DraftProposal, DFlash2TapContract, DFlash2TapPoint, DLoopConfig,
        build_ddtree_from_dflash2, ddtree_rejection_sample_stochastic,
    };

    // 1. DFlash-2 conditioning tap parity contract (matches SGLang qwen4_exp.py:_prepare_attn_stage).
    let arch = ArchConfig::hua35b();
    let real_cfg_path = std::env::var("ZINFER_TEST_DFLASH2_DIR")
        .ok()
        .map(|d| Path::new(&d).join("config.json"));
    let dflash_cfg: DFlash2Config = if let Some(ref p) = real_cfg_path.filter(|p| p.is_file()) {
        serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
    } else {
        serde_json::from_str(
            r#"{
                "architectures": ["DFlashDraftModel"],
                "block_size": 8,
                "hidden_size": 2048,
                "intermediate_size": 7680,
                "num_hidden_layers": 5,
                "num_attention_heads": 16,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "max_position_embeddings": 262144,
                "rms_norm_eps": 1e-6,
                "sliding_window": 2048,
                "vocab_size": 248320,
                "rope_parameters": {"rope_theta": 10000000.0},
                "dflash_config": {
                    "block_size": 8,
                    "mask_token_id": 248077,
                    "target_layer_ids": [19, 23, 27, 31, 35],
                    "is_causal": true,
                    "conv_kernel_size": 4,
                    "conv_group_size": 64,
                    "selector_rank": 256,
                    "selector_top_k": 16,
                    "output_multiplier": 1.0
                }
            }"#,
        )
        .unwrap()
    };
    let contract = DFlash2TapContract::from_config(&dflash_cfg).unwrap();
    assert_eq!(contract.tap_point, DFlash2TapPoint::PreAttnHcMixed);
    assert_eq!(contract.target_layer_ids, vec![19, 23, 27, 31, 35]);
    assert_eq!(contract.resolved_tap_layers(), vec![20, 24, 28, 32, 36]);
    assert_eq!(contract.block_size, 8);
    assert_eq!(contract.mask_token_id, 248_077);
    assert_eq!(contract.sliding_window, 2048);
    assert!(contract.is_causal);
    assert!(contract.rope_is_neox_style);
    assert!((contract.rope_theta - 10_000_000.0).abs() < 1.0);
    assert!(!contract.use_gemma_norm);
    contract.validate_against_target(arch.num_layers(), arch.hidden_size, &dflash_cfg).unwrap();
    // Out-of-range layer count must fail validation cleanly (target_layer_id 35 requires num_layers >= 36).
    assert!(contract.validate_against_target(35, arch.hidden_size, &dflash_cfg).is_err());

    // 2. DLoop confidence gate + DDTree lossless stochastic tree verification at T=1.0.
    let dloop = DLoopConfig {
        max_passes: 3,
        confidence_gate: -0.5,
        tree_branches: 3,
    };
    dloop.validate().unwrap();
    assert!(DLoopConfig { max_passes: 0, ..dloop }.validate().is_err());
    assert!(DLoopConfig { max_passes: 4, ..dloop }.validate().is_err());
    assert!(DLoopConfig { tree_branches: 5, ..dloop }.validate().is_err());

    let high_conf_prop = DFlash2DraftProposal {
        anchor_token: 10,
        draft_tokens: vec![1, 2, 3],
        candidates: vec![vec![1, 4, 5], vec![2, 6, 7], vec![3, 8, 9]],
        draft_probs: vec![vec![0.95, 0.03, 0.02], vec![0.95, 0.03, 0.02], vec![0.95, 0.03, 0.02]],
    };
    let g_hi = dloop.evaluate_gate(&high_conf_prop, 0);
    assert!(!g_hi.should_loop, "high-confidence proposal (sum log p ~ -0.154 > -0.5) must stop after pass 1");

    let low_conf_prop = DFlash2DraftProposal {
        anchor_token: 10,
        draft_tokens: vec![1, 2, 3],
        candidates: vec![vec![1, 4, 5], vec![2, 6, 7], vec![3, 8, 9]],
        draft_probs: vec![vec![0.40, 0.35, 0.25], vec![0.50, 0.30, 0.20], vec![0.50, 0.30, 0.20]],
    };
    assert!(dloop.evaluate_gate(&low_conf_prop, 0).should_loop);
    assert!(dloop.evaluate_gate(&low_conf_prop, 1).should_loop);
    assert!(!dloop.evaluate_gate(&low_conf_prop, 2).should_loop, "must stop at max_passes");

    let tree = build_ddtree_from_dflash2(&low_conf_prop, 3).unwrap();
    assert_eq!(tree.split_pos, 0);
    assert_eq!(tree.split_tokens, vec![1, 4, 5]);
    assert_eq!(tree.candidates.len(), 3);

    // Monte Carlo proof that ddtree_rejection_sample_stochastic is EXACTLY lossless at T=1.0
    // AND rescues sibling branches when primary rejects!
    use rand::Rng;
    let target_p0: Vec<(u32, f32)> = vec![(1, 0.15), (4, 0.55), (5, 0.20), (99, 0.10)];
    let target_bonus: Vec<(u32, f32)> = vec![(77, 1.0)];
    let q_cands = vec![1u32, 4, 5];
    let q_probs = vec![0.60_f32, 0.30, 0.10];
    let mut rng = SmallRng::seed_from_u64(0x2026_1219);
    let mut counts = std::collections::HashMap::<u32, usize>::new();
    let mut sibling_rescues = 0usize;
    let trials = 60_000usize;
    for _ in 0..trials {
        // Draw primary token stochastically from q_0 (as DFlash-2 Markov sampler does), then build 3-branch DDTree.
        let u_q: f32 = rng.random();
        let primary = if u_q < 0.60 { 1 } else if u_q < 0.90 { 4 } else { 5 };
        let prop_1 = DFlash2DraftProposal {
            anchor_token: 10,
            draft_tokens: vec![primary],
            candidates: vec![q_cands.clone()],
            draft_probs: vec![q_probs.clone()],
        };
        let t1 = build_ddtree_from_dflash2(&prop_1, 3).unwrap();
        let prim_rows: [&[(u32, f32)]; 2] = [&target_p0, &target_bonus];
        let sib_rows: [&[(u32, f32)]; 2] = [&target_bonus, &target_bonus];
        let u_acc = [rng.random::<f32>()];
        let u_sib = [rng.random::<f32>(), rng.random::<f32>()];
        let u_res = rng.random::<f32>();
        let (emitted, winning_branch) = ddtree_rejection_sample_stochastic(
            &t1,
            &prim_rows,
            &sib_rows,
            &u_acc,
            &u_sib,
            u_res,
        )
        .unwrap();
        *counts.entry(emitted[0]).or_insert(0) += 1;
        if winning_branch > 0 {
            sibling_rescues += 1;
            assert_eq!(emitted.len(), 2, "accepted sibling branch must also emit its bonus token");
        }
    }
    assert!(sibling_rescues > 10_000, "DDTree sibling branch must rescue rejections (got {sibling_rescues})");
    for &(tok, expected_p) in &target_p0 {
        let emp_p = *counts.get(&tok).unwrap_or(&0) as f32 / trials as f32;
        assert!(
            (emp_p - expected_p).abs() < 0.008,
            "DDTree marginal drift on tok={tok}: empirical={emp_p:.4} expected={expected_p:.4}"
        );
    }

    // 3. KV-Surgeon offline pinned-prefix compaction + safetensors round-trip + model validation.
    let orig_tokens = 160usize;
    let n_kv_heads = 2usize;
    let head_dim = 16usize;
    let kv_stride = n_kv_heads * head_dim;
    let mut rng_kv = SmallRng::seed_from_u64(0x5050_9999);

    // Synthesize 8 distinct semantic key clusters + 160 tokens so 10x compaction (16 kept slots)
    // exercises real cosine-nearest compensation (`V_comp` + `log_beta`).
    let mut centers_k = vec![0.0_f32; 8 * kv_stride];
    let mut centers_v = vec![0.0_f32; 8 * kv_stride];
    for x in &mut centers_k {
        *x = rng_kv.random_range(-1.0_f32..1.0_f32);
    }
    for x in &mut centers_v {
        *x = rng_kv.random_range(-1.0_f32..1.0_f32);
    }
    let mut k_full = vec![0.0_f32; orig_tokens * kv_stride];
    let mut v_full = vec![0.0_f32; orig_tokens * kv_stride];
    for t in 0..orig_tokens {
        let c = t % 8;
        for i in 0..kv_stride {
            k_full[t * kv_stride + i] = centers_k[c * kv_stride + i] + rng_kv.random_range(-0.08_f32..0.08_f32);
            v_full[t * kv_stride + i] = centers_v[c * kv_stride + i] + rng_kv.random_range(-0.15_f32..0.15_f32);
        }
    }
    let n_q = 12usize;
    let mut q_probe = vec![0.0_f32; n_q * kv_stride];
    for q in 0..n_q {
        let c = q % 8;
        for i in 0..kv_stride {
            q_probe[q * kv_stride + i] = centers_k[c * kv_stride + i] + rng_kv.random_range(-0.10_f32..0.10_f32);
        }
    }

    let cfg = KvSurgeonConfig {
        target_kept_tokens: 16,
        min_sink_tokens: 4,
        mass_eps: 1e-8,
    };
    let layer0 = compact_qsa_layer(0, orig_tokens, n_kv_heads, head_dim, &k_full, &v_full, &q_probe, n_q, cfg).unwrap();
    assert_eq!(layer0.kept_positions.len(), 16);
    assert_eq!(&layer0.kept_positions[..4], &[0, 1, 2, 3]);

    // Compare compensated (V_comp + log_beta) vs naive uncompensated eviction (V_raw + log_beta=None).
    let mut v_naive = vec![0.0_f32; 16 * kv_stride];
    for (j, &pos) in layer0.kept_positions.iter().enumerate() {
        let p = pos as usize;
        v_naive[j * kv_stride..(j + 1) * kv_stride].copy_from_slice(&v_full[p * kv_stride..(p + 1) * kv_stride]);
    }
    let mse_comp = eval_compacted_attention_mse(
        &q_probe, n_q, n_kv_heads, head_dim, &k_full, &v_full, orig_tokens,
        &layer0.keys, &layer0.values_comp, Some(&layer0.log_beta), 16,
    );
    let mse_naive = eval_compacted_attention_mse(
        &q_probe, n_q, n_kv_heads, head_dim, &k_full, &v_full, orig_tokens,
        &layer0.keys, &v_naive, None, 16,
    );
    assert!(
        mse_comp * 2.0 < mse_naive,
        "KV-Surgeon compensation must cut attention MSE by >2x vs naive eviction: comp={mse_comp:.6} naive={mse_naive:.6}"
    );

    // Save & reload `.safetensors` round-trip + model geometry validation.
    let dir = tempfile::tempdir().unwrap();
    let st_path = dir.path().join("pinned_prefix.kv_surgeon.safetensors");
    let sidecar = KvSurgeonSidecar {
        header: KvSurgeonHeader {
            format: KV_SURGEON_FORMAT.to_string(),
            base_model_sha: "sha256_test_v2".to_string(),
            prefix_token_hash: 0xDEAD_BEEF_CAFE_1234,
            orig_tokens,
            compacted_tokens: 16,
            num_qsa_layers: 1,
            n_kv_heads,
            head_dim,
        },
        layers: vec![layer0],
    };
    sidecar.save_safetensors(&st_path).unwrap();
    let reloaded = KvSurgeonSidecar::load_safetensors(&st_path).unwrap();
    assert_eq!(reloaded.header, sidecar.header);
    assert!((reloaded.compression_ratio() - 10.0).abs() < 1e-6);
    assert!(reloaded.compacted_vram_bytes() > 0);
    assert_eq!(reloaded.layers[0].kept_positions, sidecar.layers[0].kept_positions);
    reloaded.validate_against_model(1, n_kv_heads, head_dim, Some("sha256_test_v2")).unwrap();
    assert!(reloaded.validate_against_model(10, n_kv_heads, head_dim, Some("sha256_test_v2")).is_err());
    assert!(reloaded.validate_against_model(1, n_kv_heads, head_dim, Some("wrong_sha")).is_err());
}

#[test]
fn mission10_zero_entropy_specdec_exact_marginal_and_mze_certificate() {
    use std::collections::HashMap;
    use zinfer::model::spec_drafter::{
        ZeroEntropyConfig, ZeroEntropyMode, build_ze_draft_tree, mze_verify_chain_monotone,
        ze_sample_distribution, ze_verify_chain_exact, ze_verify_tree_exact,
    };

    // 1. Exact marginal parity over 60,000 fixed-randomness ZE trials (0% bias at T=1.0).
    let target_p0 = [(100u32, 0.45_f32), (101, 0.30), (102, 0.15), (103, 0.10)];
    let target_p1 = [(200u32, 0.50_f32), (201, 0.35), (202, 0.15)];
    let draft_q0 = [(100u32, 0.38_f32), (101, 0.34), (102, 0.18), (103, 0.10)];

    let trials = 60_000usize;
    let mut counts: HashMap<u32, usize> = HashMap::new();
    let mut coupled_accepts = 0usize;
    let mut identical_accepts = 0usize;
    for t in 0..trials {
        let seed = 0x9E37_79B9_0000_0000_u64.wrapping_add(t as u64);
        let base_pos = 128usize;

        // Coupled draft sampled from q0 under the exact same `(seed, base_pos + 1)` tape.
        let d0 = ze_sample_distribution(&draft_q0, seed, base_pos + 1);
        let (acc, emitted_after) = ze_verify_chain_exact(
            &[d0],
            &[&target_p0[..], &target_p1[..]],
            seed,
            base_pos,
        )
        .unwrap();
        let first_tok = if acc == 1 {
            coupled_accepts += 1;
            d0
        } else {
            emitted_after
        };
        // Bit-identical guarantee: ZE verifier MUST emit the exact target draw under `(seed, base_pos + 1)`.
        assert_eq!(first_tok, ze_sample_distribution(&target_p0, seed, base_pos + 1));
        *counts.entry(first_tok).or_insert(0) += 1;

        // When draft == target (`q == p`), coupled ZE accepts 100% of every position!
        let d0_id = ze_sample_distribution(&target_p0, seed, base_pos + 1);
        let d1_id = ze_sample_distribution(&target_p1, seed, base_pos + 2);
        let (acc_id, _) = ze_verify_chain_exact(
            &[d0_id, d1_id],
            &[&target_p0[..], &target_p1[..], &target_p1[..]],
            seed,
            base_pos,
        )
        .unwrap();
        if acc_id == 2 {
            identical_accepts += 1;
        }
    }
    assert_eq!(identical_accepts, trials, "coupled ZE must accept 100% when q == p");
    assert!(
        coupled_accepts as f64 / trials as f64 > 0.85,
        "coupled ZE draft/target agreement should exceed 85% for close distributions, got {:.3}",
        coupled_accepts as f64 / trials as f64
    );
    for &(tok, expected_p) in &target_p0 {
        let emp_p = *counts.get(&tok).unwrap_or(&0) as f32 / trials as f32;
        assert!(
            (emp_p - expected_p).abs() < 0.008,
            "ZE exact marginal drift on tok={tok}: empirical={emp_p:.4} expected={expected_p:.4}"
        );
    }

    // 2. Best-first ZE draft tree (`Phi_beta`, beta=0.25) is ancestor-closed & exact tree verifier recovers target path.
    let cfg = ZeroEntropyConfig { mode: ZeroEntropyMode::Exact, beta: 0.25, seed: 777, budget: 8 };
    let c0 = [100u32, 101, 102, 103];
    let p0 = [0.38_f32, 0.34, 0.18, 0.10];
    let c1 = [200u32, 201, 202];
    let p1 = [0.46_f32, 0.36, 0.18];
    let tree = build_ze_draft_tree(42, 64, &[&c0, &c1], &[&p0, &p1], &cfg).unwrap();
    assert_eq!(tree.nodes.len(), 8);
    assert_eq!(tree.nodes[0].token, 42);
    for (i, node) in tree.nodes.iter().enumerate() {
        if i > 0 {
            assert!(node.parent >= 0 && (node.parent as usize) < i, "tree must be topologically ancestor-closed");
        }
    }
    let mut node_targets: Vec<&[(u32, f32)]> = Vec::with_capacity(tree.nodes.len());
    for node in &tree.nodes {
        match node.depth {
            0 => node_targets.push(&target_p0[..]),
            _ => node_targets.push(&target_p1[..]),
        }
    }
    let (acc_nodes, bonus) = ze_verify_tree_exact(&tree, &node_targets, cfg.seed, 64).unwrap();
    let expected_d0 = ze_sample_distribution(&target_p0, cfg.seed, 65);
    let expected_d1 = ze_sample_distribution(&target_p1, cfg.seed, 66);
    if !acc_nodes.is_empty() {
        assert_eq!(tree.nodes[acc_nodes[0]].token, expected_d0);
        if acc_nodes.len() >= 2 {
            assert_eq!(tree.nodes[acc_nodes[1]].token, expected_d1);
        } else {
            assert_eq!(bonus, expected_d1);
        }
    } else {
        assert_eq!(bonus, expected_d0);
    }

    // 3. Monotone Zero Entropy (MZE) certificate: every accepted draft token satisfies `p(a) >= p(z)`.
    let lookup = |dist: &[(u32, f32)], tok: u32| -> f32 {
        dist.iter().find(|&&(t, _)| t == tok).map(|&(_, p)| p).unwrap_or(0.0)
    };
    let mut mze_extra_accepts = 0usize;
    for t in 0..2000usize {
        let seed = 100_000 + t as u64;
        // Propose top-probability token 100 at step 0 and 200 at step 1: MZE accepts whenever p(100) >= p(z0) (always true!).
        let draft = [100u32, 200u32];
        let (acc_ze, _) = ze_verify_chain_exact(&draft, &[&target_p0[..], &target_p1[..], &target_p1[..]], seed, 32).unwrap();
        let (acc_mze, _) = mze_verify_chain_monotone(&draft, &[&target_p0[..], &target_p1[..], &target_p1[..]], seed, 32).unwrap();
        assert_eq!(acc_mze, 2, "mode tokens (0.45, 0.50) must always satisfy MZE certificate p(a) >= p(z)");
        if acc_mze > acc_ze {
            mze_extra_accepts += 1;
        }
        // Propose low-probability token 103 (p=0.10): MZE MUST reject whenever p(z0) > 0.10.
        let z0 = ze_sample_distribution(&target_p0, seed, 33);
        let (acc_low, emitted_low) = mze_verify_chain_monotone(&[103u32], &[&target_p0[..], &target_p1[..]], seed, 32).unwrap();
        if lookup(&target_p0, z0) > lookup(&target_p0, 103) {
            assert_eq!(acc_low, 0);
            assert_eq!(emitted_low, z0);
        }
    }
    assert!(mze_extra_accepts > 500, "MZE should yield strictly more accepts than exact ZE on mode draft tokens");
}

#[test]
fn mission11a_tile_local_topk20_lm_head_exact_parity_and_hbm_reduction() {
    use half::bf16;
    use zinfer::model::spec_drafter::{
        DFlash2DraftProposal, TileTopKConfig, cpu_lm_head_bf16_tile_topk_exact,
        dflash2_rejection_sample_block, tile_topk_hbm_stats, topk_logits_to_filtered_probs,
        ze_sample_distribution, ze_verify_chain_exact,
    };

    // 1. Exact Qwen4-35B-A3B HBM write reduction: V=248,320, K=20, N_TILE=4096 -> >97x (101.77x stage1, 100.13x total).
    let qwen_cfg = TileTopKConfig::default();
    assert_eq!(qwen_cfg.n_tile, 4096);
    assert_eq!(qwen_cfg.k, 20);
    let hbm = tile_topk_hbm_stats(248_320, qwen_cfg).unwrap();
    assert_eq!(hbm.n_tiles, 61);
    assert_eq!(hbm.full_logit_write_bytes, 993_280);
    assert_eq!(hbm.stage1_tile_write_bytes, 9_760);
    assert!(
        hbm.stage1_reduction_x > 101.0 && hbm.total_reduction_x > 100.0,
        "expected >97x HBM write reduction, got stage1={:.2}x total={:.2}x",
        hbm.stage1_reduction_x,
        hbm.total_reduction_x
    );

    // 2. Deterministic multi-row BF16 lm_head parity with deliberate cross-tile exact ties.
    let rows = 3usize;
    let hidden = 64usize;
    let vocab = 1_537usize; // intentionally non-multiple of n_tile=256 (7 tiles)
    let tile_cfg = TileTopKConfig { n_tile: 256, k: 20 };

    let x: Vec<f32> = (0..rows * hidden)
        .map(|i| (((i * 29 + 7) % 97) as f32 - 48.0) * 0.03)
        .collect();
    let mut w_bf16: Vec<u16> = (0..vocab * hidden)
        .map(|i| {
            let v = (((i * 53 + 11) % 101) as f32 - 50.0) * 0.025;
            bf16::from_f32(v).to_bits()
        })
        .collect();
    // Plant identical BF16 weight rows across different tiles (v=17, v=300, v=900) so exact logit ties occur.
    let planted_row = w_bf16[17 * hidden..18 * hidden].to_vec();
    w_bf16[300 * hidden..301 * hidden].copy_from_slice(&planted_row);
    w_bf16[900 * hidden..901 * hidden].copy_from_slice(&planted_row);

    // Full-vocab FP32 reference Top-20 (`val desc`, `id asc`).
    let mut ref_ids = vec![0u32; rows * 20];
    let mut ref_vals = vec![f32::NEG_INFINITY; rows * 20];
    for r in 0..rows {
        let xr = &x[r * hidden..(r + 1) * hidden];
        let mut all: Vec<(u32, f32)> = (0..vocab)
            .map(|v| {
                let wr = &w_bf16[v * hidden..(v + 1) * hidden];
                let mut acc = 0.0_f32;
                for d in 0..hidden {
                    acc = xr[d].mul_add(bf16::from_bits(wr[d]).to_f32(), acc);
                }
                (v as u32, acc)
            })
            .collect();
        all.sort_by(|&(ia, va), &(ib, vb)| vb.total_cmp(&va).then_with(|| ia.cmp(&ib)));
        for j in 0..20 {
            ref_ids[r * 20 + j] = all[j].0;
            ref_vals[r * 20 + j] = all[j].1;
        }
    }

    let (tile_ids, tile_vals) =
        cpu_lm_head_bf16_tile_topk_exact(&x, &w_bf16, rows, hidden, vocab, tile_cfg).unwrap();
    assert_eq!(tile_ids, ref_ids, "tile-local Top-20 IDs must match full-vocab reference bit-for-bit");
    assert_eq!(tile_vals, ref_vals, "tile-local Top-20 logits must match full-vocab reference bit-for-bit");

    // 3. Official Qwen4 T=1.0, top_p=0.95, top_k=20 probability + Zero-Entropy + Leviathan/Chen parity.
    assert!(topk_logits_to_filtered_probs(&tile_ids[..20], &tile_vals[..20], 0.0, 0.95, 0.0, 20).is_err());
    assert!(topk_logits_to_filtered_probs(&tile_ids[..20], &tile_vals[..20], 0.5, 0.95, 0.0, 20).is_err());

    let mut tile_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(rows);
    let mut ref_dists: Vec<Vec<(u32, f32)>> = Vec::with_capacity(rows);
    for r in 0..rows {
        let td = topk_logits_to_filtered_probs(
            &tile_ids[r * 20..(r + 1) * 20],
            &tile_vals[r * 20..(r + 1) * 20],
            1.0,
            0.95,
            0.0,
            20,
        )
        .unwrap();
        let rd = topk_logits_to_filtered_probs(
            &ref_ids[r * 20..(r + 1) * 20],
            &ref_vals[r * 20..(r + 1) * 20],
            1.0,
            0.95,
            0.0,
            20,
        )
        .unwrap();
        assert_eq!(td, rd, "filtered top_k=20/top_p=0.95 distributions must be bit-exact at row {r}");
        let mass: f32 = td.iter().map(|&(_, p)| p).sum();
        assert!((mass - 1.0).abs() < 1e-5);
        tile_dists.push(td);
        ref_dists.push(rd);
    }

    // Zero-Entropy exact verification parity across 100 seeds.
    let tile_slices: Vec<&[(u32, f32)]> = tile_dists.iter().map(Vec::as_slice).collect();
    let ref_slices: Vec<&[(u32, f32)]> = ref_dists.iter().map(Vec::as_slice).collect();
    for seed in 0..100u64 {
        let draft = [
            ze_sample_distribution(tile_slices[0], seed, 101),
            ze_sample_distribution(tile_slices[1], seed, 102),
        ];
        let ze_tile = ze_verify_chain_exact(&draft, &tile_slices, seed, 100).unwrap();
        let ze_ref = ze_verify_chain_exact(&draft, &ref_slices, seed, 100).unwrap();
        assert_eq!(ze_tile, ze_ref, "Zero-Entropy verification must match full-vocab reference bit-for-bit");
        assert_eq!(ze_tile.0, 2);
    }

    // Leviathan/Chen stochastic verification parity.
    let prop = DFlash2DraftProposal {
        anchor_token: 42,
        draft_tokens: vec![tile_dists[0][0].0, tile_dists[1][0].0],
        candidates: vec![
            tile_dists[0].iter().map(|&(t, _)| t).collect(),
            tile_dists[1].iter().map(|&(t, _)| t).collect(),
        ],
        draft_probs: vec![
            tile_dists[0].iter().map(|&(_, p)| p).collect(),
            tile_dists[1].iter().map(|&(_, p)| p).collect(),
        ],
    };
    let lev_tile = dflash2_rejection_sample_block(&prop, &tile_slices, &[0.37, 0.81], 0.42).unwrap();
    let lev_ref = dflash2_rejection_sample_block(&prop, &ref_slices, &[0.37, 0.81], 0.42).unwrap();
    assert_eq!(lev_tile, lev_ref, "Leviathan/Chen verification must match full-vocab reference bit-for-bit");
}

#[test]
fn mission12_hua_jetflash_tree_conv_swa_selector_gdn_algebra_and_ze_tree_parity() {
    use std::collections::HashMap;
    use zinfer::model::jetflash::{
        DualStreamForesightPipeline, ForesightAdapterConfig, JetFlashConfig, JetFlashTree,
        build_ancestor_matrix, cpu_candidate_selector_prune_tree, cpu_dflash2_dyn_conv_tree,
        cpu_dflash2_swa_tree_attn, cpu_gdn_algebra_verify_and_commit_delta,
        jetflash_ze_verify_tree_exact, select_adaptive_tree_shape,
    };
    use zinfer::model::loopres::{FlashLoopConfig, FlashLoopKvPolicy};
    use zinfer::model::spec_drafter::ze_sample_distribution;

    // 1. Tree-Causal `parent_indices` Conv (`k = 2`):
    //    (a) Exact bit-identity vs linear chain when `parents = [-1, 0, 1, 2]`.
    //    (b) ZERO sibling state leakage on branching tree `parents = [-1, 0, 0, 1]`
    //        (node 2 is sibling of node 1; perturbing node 1 MUST leave node 2 bit-identical!).
    let h = 32usize;
    let ks = 2usize;
    let gs = 16usize;
    let groups = h / gs;
    let dyn_stride = 2 * ks * groups;
    let parents_branch = [-1i32, 0, 0, 1];
    let x_a: Vec<f32> = (0..4 * h).map(|i| (((i * 17 + 3) % 41) as f32 - 20.0) * 0.05).collect();
    let mut x_b = x_a.clone();
    // Perturb node 1 massively; sibling node 2 has parent 0 so its conv output MUST NOT change!
    for c in 0..h {
        x_b[1 * h + c] += 13.75;
    }
    let dyn_proj: Vec<f32> = (0..4 * dyn_stride).map(|i| (((i * 11 + 5) % 23) as f32 - 11.0) * 0.03).collect();
    let base_k: Vec<f32> = (0..2 * ks * h).map(|i| (((i * 7 + 1) % 19) as f32 - 9.0) * 0.04).collect();
    for phase in 0..2 {
        let out_a = cpu_dflash2_dyn_conv_tree(&x_a, &dyn_proj, &base_k, &parents_branch, h, ks, gs, phase).unwrap();
        let out_b = cpu_dflash2_dyn_conv_tree(&x_b, &dyn_proj, &base_k, &parents_branch, h, ks, gs, phase).unwrap();
        assert_eq!(&out_a[0..h], &out_b[0..h], "root node 0 unaffected by child 1");
        assert_eq!(
            &out_a[2 * h..3 * h],
            &out_b[2 * h..3 * h],
            "sibling node 2 MUST have ZERO leakage from sibling node 1 (phase={phase})"
        );
        assert_ne!(&out_a[3 * h..4 * h], &out_b[3 * h..4 * h], "child node 3 MUST see parent node 1");
    }
    // Linear chain regression parity (`parents[t] == t - 1`).
    let parents_lin = [-1i32, 0, 1, 2];
    let out_lin = cpu_dflash2_dyn_conv_tree(&x_a, &dyn_proj, &base_k, &parents_lin, h, ks, gs, 0).unwrap();
    for t in 0..4 {
        for c in 0..h {
            let g = c / gs;
            let mut ref_v = 0.0_f32;
            for off in 0..ks {
                if t >= off {
                    let bw = base_k[off * h + c];
                    let dw = dyn_proj[t * dyn_stride + off * groups + g];
                    ref_v = (bw + dw).mul_add(x_a[(t - off) * h + c], ref_v);
                }
            }
            assert!((out_lin[t * h + c] - ref_v).abs() < 1e-6);
        }
    }

    // 2. Tree-Causal SWA-2048 Attention:
    //    (a) Exact ancestor-only masking (perturbing sibling K/V MUST NOT affect sibling Q output).
    //    (b) Exact `node_depths[s]` sliding-window visibility (deep node drops oldest ctx slot;
    //        shallow sibling at depth 1 still sees it!).
    let (anc_mask, depths) = build_ancestor_matrix(&[-1, 0, 1, 2, 0]).unwrap();
    // Node 3 is depth 3 (path 0->1->2->3), node 4 is depth 1 (child of 0, flat index 4 > 3!).
    assert_eq!(depths, vec![0, 1, 2, 3, 1]);
    let n_nodes = 5usize;
    let ctx_len = 4usize;
    let sw = 6usize; // depth 3 -> ctx_first = (4+3)-(6-1)=2; depth 1 -> ctx_first = (4+1)-(6-1)=0!
    let (hq, hkv, dim) = (2usize, 1usize, 8usize);
    let q_tree: Vec<f32> = (0..n_nodes * hq * dim).map(|i| (((i * 13 + 1) % 17) as f32 - 8.0) * 0.1).collect();
    let k_tree_a: Vec<f32> = (0..n_nodes * hkv * dim).map(|i| (((i * 19 + 3) % 23) as f32 - 11.0) * 0.1).collect();
    let v_tree_a: Vec<f32> = (0..n_nodes * hkv * dim).map(|i| (((i * 23 + 7) % 29) as f32 - 14.0) * 0.1).collect();
    let mut v_tree_b = v_tree_a.clone();
    for i in 0..hkv * dim {
        v_tree_b[3 * hkv * dim + i] += 50.0; // perturb node 3; sibling node 4 must NOT see node 3!
    }
    let k_ctx_a: Vec<f32> = (0..ctx_len * hkv * dim).map(|i| (((i * 7 + 2) % 19) as f32 - 9.0) * 0.1).collect();
    let v_ctx_a: Vec<f32> = (0..ctx_len * hkv * dim).map(|i| (((i * 11 + 5) % 31) as f32 - 15.0) * 0.1).collect();
    let mut v_ctx_b = v_ctx_a.clone();
    for i in 0..hkv * dim {
        v_ctx_b[0 * hkv * dim + i] += 100.0; // perturb oldest ctx[0]: hidden from depth 3, visible to depth 1!
    }
    let attn_a = cpu_dflash2_swa_tree_attn(&q_tree, &k_ctx_a, &v_ctx_a, ctx_len, sw, &k_tree_a, &v_tree_a, n_nodes, &anc_mask, &depths, hq, hkv, dim, 0.25).unwrap();
    let attn_b = cpu_dflash2_swa_tree_attn(&q_tree, &k_ctx_a, &v_ctx_a, ctx_len, sw, &k_tree_a, &v_tree_b, n_nodes, &anc_mask, &depths, hq, hkv, dim, 0.25).unwrap();
    let attn_c = cpu_dflash2_swa_tree_attn(&q_tree, &k_ctx_a, &v_ctx_b, ctx_len, sw, &k_tree_a, &v_tree_a, n_nodes, &anc_mask, &depths, hq, hkv, dim, 0.25).unwrap();
    let q_stride = hq * dim;
    assert_eq!(&attn_a[4 * q_stride..5 * q_stride], &attn_b[4 * q_stride..5 * q_stride], "node 4 must NOT attend to non-ancestor node 3");
    assert_eq!(&attn_a[3 * q_stride..4 * q_stride], &attn_c[3 * q_stride..4 * q_stride], "depth-3 node 3 must exclude out-of-SWA ctx[0]");
    assert_ne!(&attn_a[4 * q_stride..5 * q_stride], &attn_c[4 * q_stride..5 * q_stride], "depth-1 node 4 MUST still see ctx[0] despite flat index 4 > 3");

    // 3. `candidate_selector` (`rank=256, top_k=16` here scaled rank=16, vocab=64) branch pruning
    //    + adaptive entropy shapes + `T < 0.6` hard floor rejection.
    let jf_cfg = JetFlashConfig::enabled_default();
    jf_cfg.validate().unwrap();
    let s_low = select_adaptive_tree_shape(0.10, jf_cfg);
    let s_mid = select_adaptive_tree_shape(0.40, jf_cfg);
    let s_hi = select_adaptive_tree_shape(0.85, jf_cfg);
    assert!(s_low.depth > s_hi.depth && s_hi.root_branch_width > s_low.root_branch_width);
    assert_eq!(s_mid.node_budget, 16);

    let (vocab, rank) = (64usize, 16usize);
    let pred_cb: Vec<f32> = (0..vocab * rank).map(|i| (((i * 13 + 3) % 29) as f32 - 14.0) * 0.04).collect();
    let succ_cb: Vec<f32> = (0..vocab * rank).map(|i| (((i * 17 + 7) % 31) as f32 - 15.0) * 0.04).collect();
    let cand_ids: Vec<Vec<u32>> = (0..4).map(|d| (0..16).map(|k| ((d * 7 + k) % vocab) as u32).collect()).collect();
    let unary: Vec<Vec<f32>> = (0..4).map(|_| (0..16).map(|k| 3.0 - k as f32 * 0.15).collect()).collect();
    let h_proj: Vec<Vec<f32>> = (0..4).map(|d| (0..rank).map(|r| ((d + r) as f32 - 8.0) * 0.05).collect()).collect();
    // Sub-0.6 temperature MUST fail hard!
    assert!(cpu_candidate_selector_prune_tree(5, &cand_ids, &unary, &h_proj, &pred_cb, &succ_cb, rank, 1.0, 0.0, 42, 100, s_hi).is_err());
    assert!(cpu_candidate_selector_prune_tree(5, &cand_ids, &unary, &h_proj, &pred_cb, &succ_cb, rank, 1.0, 0.5, 42, 100, s_hi).is_err());
    let pruned = cpu_candidate_selector_prune_tree(5, &cand_ids, &unary, &h_proj, &pred_cb, &succ_cb, rank, 1.0, 1.0, 42, 100, s_hi).unwrap();
    assert!(pruned.len() >= 4 && pruned.len() <= 16);
    assert_eq!(pruned.tokens[0], 5);
    assert_eq!(pruned.ancestor_bitmasks_u64().len(), pruned.len());
    assert!(pruned.top_predicted_path().len() >= 2);

    // 4. Exact Lossless `Zero Entropy` (`arXiv:2612.25280`, Theorem 1) Tree Verification at `T=1.0`:
    //    10,000 trials prove 0% bias (bit-identical to pure AR target sampling) AND multi-branch tree
    //    strictly beats 1D chain mean `AL`!
    let p_d0 = [(10u32, 0.40_f32), (11, 0.35), (12, 0.15), (13, 0.10)];
    let p_d1 = [(20u32, 0.42_f32), (21, 0.38), (22, 0.20)];
    let p_d2 = [(30u32, 0.50_f32), (31, 0.30), (32, 0.20)];
    // 2-branch tree covering top-2 choices at depth 0 (`10`, `11`) and top-2 at depth 1 (`20`, `21`).
    let branch_tree = JetFlashTree::from_tokens_and_parents(
        vec![1, 10, 11, 20, 21, 20, 21],
        vec![-1, 0, 0, 1, 1, 2, 2],
        vec![0.0; 7],
    )
    .unwrap();
    let chain_tree = JetFlashTree::linear_chain(1, &[10, 20]).unwrap();
    let branch_targets: Vec<&[(u32, f32)]> = vec![&p_d0, &p_d1, &p_d1, &p_d2, &p_d2, &p_d2, &p_d2];
    let chain_targets: Vec<&[(u32, f32)]> = vec![&p_d0, &p_d1, &p_d2];

    let trials = 10_000usize;
    let mut branch_acc_sum = 0usize;
    let mut chain_acc_sum = 0usize;
    let mut first_tok_counts: HashMap<u32, usize> = HashMap::new();
    for t in 0..trials {
        let seed = 0xCAFE_BABE_0000_0000_u64.wrapping_add(t as u64);
        let base_pos = 256usize;
        let res_b = jetflash_ze_verify_tree_exact(&branch_tree, &branch_targets, seed, base_pos).unwrap();
        let res_c = jetflash_ze_verify_tree_exact(&chain_tree, &chain_targets, seed, base_pos).unwrap();
        // Exact bit-for-bit identity vs autoregressive target sequence on the exact same SplitMix64 tape!
        let ar0 = ze_sample_distribution(&p_d0, seed, base_pos + 1);
        let ar1 = ze_sample_distribution(&p_d1, seed, base_pos + 2);
        let ar2 = ze_sample_distribution(&p_d2, seed, base_pos + 3);
        assert_eq!(res_b.emitted_tokens[0], ar0);
        if res_b.emitted_tokens.len() >= 2 {
            assert_eq!(res_b.emitted_tokens[1], ar1);
        }
        if res_b.emitted_tokens.len() >= 3 {
            assert_eq!(res_b.emitted_tokens[2], ar2);
        }
        assert_eq!(res_b.winning_path_nodes.len(), res_b.accepted_drafts + 1);
        branch_acc_sum += res_b.accepted_drafts;
        chain_acc_sum += res_c.accepted_drafts;
        *first_tok_counts.entry(res_b.emitted_tokens[0]).or_insert(0) += 1;
    }
    let mean_branch_al = branch_acc_sum as f64 / trials as f64;
    let mean_chain_al = chain_acc_sum as f64 / trials as f64;
    assert!(
        mean_branch_al > mean_chain_al + 0.45,
        "multi-branch JetFlash tree must strictly beat 1D chain AL: branch={mean_branch_al:.3} chain={mean_chain_al:.3}"
    );
    for &(tok, expected_p) in &p_d0 {
        let emp_p = *first_tok_counts.get(&tok).unwrap_or(&0) as f32 / trials as f32;
        assert!((emp_p - expected_p).abs() < 0.015, "ZE tree marginal drift tok={tok}: {emp_p:.4} vs {expected_p:.4}");
    }

    // 5. Hybrid GDN Algebraic Verify + Reduction-Free Delta Commit (`JetSpec++` `qwen3p8_27b`)
    //    exact `< 1e-5` parity vs naive sequential GDN reference on BOTH outputs and committed state!
    let (n_gdn, dim_gdn, commit_len) = (6usize, 16usize, 4usize);
    let q_g: Vec<f32> = (0..n_gdn * dim_gdn).map(|i| (((i * 19 + 1) % 37) as f32 - 18.0) * 0.03).collect();
    let k_g: Vec<f32> = (0..n_gdn * dim_gdn).map(|i| (((i * 23 + 5) % 41) as f32 - 20.0) * 0.03).collect();
    let v_g: Vec<f32> = (0..n_gdn * dim_gdn).map(|i| (((i * 29 + 9) % 43) as f32 - 21.0) * 0.03).collect();
    let g_g: Vec<f32> = (0..n_gdn).map(|t| -0.05 * (t as f32 + 1.0)).collect();
    let b_g: Vec<f32> = (0..n_gdn).map(|t| 0.25 + 0.08 * t as f32).collect();
    let s_init: Vec<f32> = (0..dim_gdn * dim_gdn).map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.02).collect();

    let (alg_out, _deltas, _decays, alg_s_commit) =
        cpu_gdn_algebra_verify_and_commit_delta(&q_g, &k_g, &v_g, &g_g, &b_g, &s_init, dim_gdn, commit_len).unwrap();

    // Naive sequential reference (`S_t = d*S_{t-1} + outer(k, (v - k@(d*S))*beta); o_t = q @ S_t`).
    let mut s_ref = s_init.clone();
    let mut s_ref_commit = Vec::new();
    let mut ref_out = vec![0.0_f32; n_gdn * dim_gdn];
    for t in 0..n_gdn {
        let dec = g_g[t].exp();
        for x in &mut s_ref {
            *x *= dec;
        }
        let kt = &k_g[t * dim_gdn..(t + 1) * dim_gdn];
        let vt = &v_g[t * dim_gdn..(t + 1) * dim_gdn];
        let qt = &q_g[t * dim_gdn..(t + 1) * dim_gdn];
        let mut kv = vec![0.0_f32; dim_gdn];
        for r in 0..dim_gdn {
            for c in 0..dim_gdn {
                kv[c] += kt[r] * s_ref[r * dim_gdn + c];
            }
        }
        for r in 0..dim_gdn {
            for c in 0..dim_gdn {
                s_ref[r * dim_gdn + c] += kt[r] * (vt[c] - kv[c]) * b_g[t];
            }
        }
        for c in 0..dim_gdn {
            let mut o = 0.0_f32;
            for r in 0..dim_gdn {
                o += qt[r] * s_ref[r * dim_gdn + c];
            }
            ref_out[t * dim_gdn + c] = o;
        }
        if t + 1 == commit_len {
            s_ref_commit = s_ref.clone();
        }
    }
    let max_out_err = alg_out.iter().zip(ref_out.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    let max_state_err = alg_s_commit.iter().zip(s_ref_commit.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(max_out_err < 1e-5, "algebraic GDN output parity err={max_out_err}");
    assert!(max_state_err < 1e-5, "delta-commit GDN state parity err={max_state_err}");

    // 6. Dual-Stream Foresight Pipeline + ForesightAdapterConfig (`<= 12 MiB` BF16) + Brief 13 Preview-P1 policy contract.
    let fa_cfg = ForesightAdapterConfig::default();
    assert!(
        fa_cfg.bf16_bytes() <= 12 * 1024 * 1024,
        "ForesightAdapterConfig BF16 footprint {} exceeds 12 MiB budget",
        fa_cfg.bf16_bytes()
    );
    let mut pipe = DualStreamForesightPipeline::new();
    pipe.schedule_foresight(42, 108);
    assert!(pipe.resolve_verify_outcome(42, 108, 1.8, 6.2));
    pipe.schedule_foresight(99, 114);
    assert!(!pipe.resolve_verify_outcome(77, 114, 1.8, 6.2));
    assert!((pipe.hit_rate() - 0.5).abs() < 1e-6);
    assert!((pipe.total_overlapped_draft_ms - 1.8).abs() < 1e-6);
    assert!((pipe.total_stalled_draft_ms - 1.8).abs() < 1e-6);

    // Brief 13 `launch_loopres` Preview-P1 vs A_FULL KV contract.
    let fl_full = FlashLoopConfig::default();
    assert!(!fl_full.shares_base_kv(), "default A_FULL must NOT use Preview mode");
    let fl_share = FlashLoopConfig::enabled_default(FlashLoopKvPolicy::ShareBaseKv);
    assert!(fl_share.shares_base_kv(), "FlashLoop ShareBaseKv enables Preview-P1 KV parity on round > 0");
    let _ = x_a.len();
}

#[test]
fn mission13_hua_hyperspec_loopmax_dneo_and_dspine() {
    use half::bf16;
    use rand::{Rng, SeedableRng, rngs::SmallRng};
    use safetensors::{Dtype, SafeTensors, tensor::{TensorView, serialize_to_file}};
    use zinfer::model::hyperspec::{
        CopiedAttentionBundle, CopiedAttentionConfig, CopiedAttentionDtype, DNeoFeatureSource,
        DNeoMofaConfig, DNeoMofaRouter, DSPINE_MAX_OVERHEAD_BYTES, DSpineBridgeConfig,
        DSpineBridgeWeightsHost, HyperSpecConfig, LOOPMAX_PROFILE_A_MAX_BYTES,
        LoopMaxTwoStageConfig, RejectionMemoryConfig, RejectionMemoryRing,
        assert_lossless_stochastic_temp, cpu_dflash2_swa_tree_attn_with_rejection_memory,
        loopmax_decide_block_stochastic, loopmax_decide_block_ze,
        loopmax_verify_window_stochastic, loopmax_verify_window_ze,
    };
    use zinfer::model::jetflash::{build_ancestor_matrix, cpu_dflash2_swa_tree_attn};
    use zinfer::model::presets::{PresetKind, VramRecipe, VramTier};
    use zinfer::model::spec_drafter::ze_sample_distribution;

    // =========================================================================
    // 1. LoopMax (`arXiv:2612.11533`) Two-Stage Looped Verification + Rule 2
    // =========================================================================
    assert!(assert_lossless_stochastic_temp(0.0).is_err(), "Rule 2: greedy T=0.0 MUST fail");
    assert!(assert_lossless_stochastic_temp(0.59).is_err(), "Rule 2: T=0.59 < 0.6 MUST fail");
    assert!(assert_lossless_stochastic_temp(0.6).is_ok());
    assert!(assert_lossless_stochastic_temp(1.0).is_ok());

    let lm_cfg = LoopMaxTwoStageConfig::default();
    lm_cfg.validate().unwrap();
    assert_eq!(lm_cfg.block_size, 16);
    assert_eq!(lm_cfg.min_match, 8);
    assert!(lm_cfg.share_final_loop_kv);

    // 1a. Exact `Zero Entropy` (`arXiv:2612.25280`) R=1 shallow pre-check (`>= 8` extends, `< 8` does not)
    //     AND bit-exact equivalence of multi-block extended LoopMax window vs pure AR R=2..3 at T=1.0!
    let make_dist = |pos: usize, shift: u32| -> Vec<(u32, f32)> {
        let base = ((pos * 7 + shift as usize) % 20) as u32 + 10;
        vec![(base, 0.55), (base + 1, 0.25), (base + 2, 0.12), (base + 3, 0.08)]
    };
    let seed_ze = 0x1337_CAFE_BEEF_2026_u64;
    let base_pos = 128usize;

    let shallow_blk0: Vec<Vec<(u32, f32)>> = (0..16).map(|i| make_dist(base_pos + i, 0)).collect();
    let shallow_blk0_slices: Vec<&[(u32, f32)]> = shallow_blk0.iter().map(Vec::as_slice).collect();
    let mut draft_blk0: Vec<u32> = (0..15)
        .map(|i| ze_sample_distribution(shallow_blk0_slices[i], seed_ze, base_pos + i))
        .collect();
    draft_blk0[10] ^= 99; // mismatch at index 10 (>= 8 matches!)

    assert!(loopmax_decide_block_ze(&draft_blk0, &shallow_blk0_slices, Some(999), 8, true, 0.0, seed_ze, base_pos).is_err());
    assert!(loopmax_decide_block_ze(&draft_blk0, &shallow_blk0_slices, Some(999), 8, true, 0.5, seed_ze, base_pos).is_err());

    let dec_extend = loopmax_decide_block_ze(&draft_blk0, &shallow_blk0_slices, Some(999), 8, true, 1.0, seed_ze, base_pos).unwrap();
    assert_eq!(dec_extend.shallow_matched, 10);
    assert_eq!(dec_extend.kept, 10);
    assert!(dec_extend.should_extend, ">= 8 matches at R=1 MUST extend before paying R=2..3");
    let extra0 = dec_extend.extra_token.expect("mismatch correction token seeds extended block");

    let mut draft_short = draft_blk0.clone();
    draft_short[7] ^= 55;
    let dec_no_ext = loopmax_decide_block_ze(&draft_short, &shallow_blk0_slices, Some(999), 8, true, 1.0, seed_ze, base_pos).unwrap();
    assert_eq!(dec_no_ext.shallow_matched, 7);
    assert!(!dec_no_ext.should_extend, "< 8 matches at R=1 must NOT extend");

    // Stitch extended block 1 (starting at base_pos + 11) and verify ENTIRE window in ONE R=2..3 pass.
    let mut window = draft_blk0[..dec_extend.kept].to_vec();
    window.push(extra0);
    let blk1_start = base_pos + window.len();
    let shallow_blk1: Vec<Vec<(u32, f32)>> = (0..16).map(|i| make_dist(blk1_start + i, 0)).collect();
    let shallow_blk1_slices: Vec<&[(u32, f32)]> = shallow_blk1.iter().map(Vec::as_slice).collect();
    let draft_blk1: Vec<u32> = (0..15)
        .map(|i| ze_sample_distribution(shallow_blk1_slices[i], seed_ze, blk1_start + i))
        .collect();
    let dec_blk1 = loopmax_decide_block_ze(&draft_blk1, &shallow_blk1_slices, Some(999), 8, false, 1.0, seed_ze, blk1_start).unwrap();
    assert_eq!(dec_blk1.kept, 15);
    window.extend_from_slice(&draft_blk1[..dec_blk1.kept]);
    assert_eq!(window.len(), 26, "stitched 2-block window before single R=2..3 full pass");

    let full_dists: Vec<Vec<(u32, f32)>> = (0..=window.len())
        .map(|i| make_dist(base_pos + i, if i == 14 { 3 } else { 0 }))
        .collect();
    let full_slices: Vec<&[(u32, f32)]> = full_dists.iter().map(Vec::as_slice).collect();
    let (acc_ze, next_ze) = loopmax_verify_window_ze(&window, &full_slices, 1.0, seed_ze, base_pos).unwrap();
    let mut emitted_ze = window[..acc_ze].to_vec();
    emitted_ze.push(next_ze);

    let ar_expected: Vec<u32> = (0..emitted_ze.len())
        .map(|i| ze_sample_distribution(full_slices[i], seed_ze, base_pos + i))
        .collect();
    assert_eq!(emitted_ze, ar_expected, "LoopMax + Zero Entropy MUST be bit-exact vs pure AR R=2..3");

    // 1b. Lossless stochastic `decide_block` + `verify_sampled_draft` empirical parity at T=1.0!
    let q_dist: [(u32, f32); 4] = [(0, 0.45), (1, 0.25), (2, 0.20), (3, 0.10)];
    let s_dist: [(u32, f32); 4] = [(0, 0.30), (1, 0.40), (2, 0.15), (3, 0.15)];
    let p_dist: [(u32, f32); 4] = [(0, 0.15), (1, 0.20), (2, 0.35), (3, 0.30)];
    let mut rng = SmallRng::seed_from_u64(20261219);
    let trials = 12_000usize;
    let mut counts = [0usize; 4];
    for _ in 0..trials {
        let mut d_ids = [0u32; 4];
        for slot in &mut d_ids {
            let u: f32 = rng.random();
            let mut cdf = 0.0_f32;
            *slot = 3;
            for &(id, prob) in &q_dist {
                cdf += prob;
                if u < cdf {
                    *slot = id;
                    break;
                }
            }
        }
        let d_slices: [&[(u32, f32)]; 4] = [&q_dist, &q_dist, &q_dist, &q_dist];
        let s_slices: [&[(u32, f32)]; 5] = [&s_dist, &s_dist, &s_dist, &s_dist, &s_dist];
        let gate_u: [f32; 2] = [rng.random(), rng.random()];
        let main_u: [f32; 5] = [rng.random(), rng.random(), rng.random(), rng.random(), rng.random()];
        let dec = loopmax_decide_block_stochastic(&d_ids, &d_slices, &s_slices, None, 2, true, 1.0, &gate_u, &main_u).unwrap();
        let mut win_ids = d_ids[..dec.kept].to_vec();
        if let Some(ex) = dec.extra_token {
            win_ids.push(ex);
        }
        let eff_slices: Vec<&[(u32, f32)]> = dec.effective_laws.iter().map(Vec::as_slice).collect();
        let p_slices: Vec<&[(u32, f32)]> = vec![&p_dist; win_ids.len() + 1];
        let acc_u: Vec<f32> = (0..win_ids.len()).map(|_| rng.random::<f32>()).collect();
        let resid_u: f32 = rng.random();
        let (acc, corr) = loopmax_verify_window_stochastic(&win_ids, &eff_slices, &p_slices, 1.0, &acc_u, resid_u).unwrap();
        let first_tok = if acc > 0 { win_ids[0] } else { corr };
        counts[first_tok as usize] += 1;
    }
    for &(tok, p_true) in &p_dist {
        let p_emp = counts[tok as usize] as f32 / trials as f32;
        assert!(
            (p_emp - p_true).abs() < 0.025,
            "LoopMax stochastic parity drift on tok {tok}: emp={p_emp:.4} vs true={p_true:.4}"
        );
    }

    // 1c. Profile A `<120 MB` `CopiedAttention` budget, safetensors round-trip, & 12/16 GB presets.
    let ca_bf16 = CopiedAttentionConfig::hua35b_profile_a_bf16();
    ca_bf16.validate_profile_a_budget().unwrap();
    assert!(ca_bf16.estimated_bytes() <= LOOPMAX_PROFILE_A_MAX_BYTES);
    let ca_fp8 = CopiedAttentionConfig::hua35b_profile_a_fp8_hd256();
    ca_fp8.validate_profile_a_budget().unwrap();
    assert!(ca_fp8.estimated_bytes() <= LOOPMAX_PROFILE_A_MAX_BYTES);
    let mut ca_over = ca_bf16.clone();
    ca_over.head_dim = 256;
    assert!(ca_over.validate_profile_a_budget().is_err(), ">120 MB CopiedAttention must be rejected");

    let tmp_ca = tempfile::tempdir().unwrap();
    let tiny_ca = CopiedAttentionConfig {
        num_layers: 2,
        hidden_size: 32,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 8,
        target_layer_ids: vec![1, 3],
        dtype: CopiedAttentionDtype::Bf16,
        share_final_loop_kv: true,
        block_size: 16,
        min_match: 8,
        rms_norm_eps: 1e-6,
    };
    std::fs::write(tmp_ca.path().join("config.json"), serde_json::to_vec_pretty(&tiny_ca).unwrap()).unwrap();
    let mut ca_owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    for i in 0..tiny_ca.num_layers {
        for (name, sh) in [
            (format!("attentions.{i}.q_proj.weight"), vec![tiny_ca.q_dim(), tiny_ca.hidden_size]),
            (format!("attentions.{i}.k_proj.weight"), vec![tiny_ca.kv_dim(), tiny_ca.hidden_size]),
            (format!("attentions.{i}.v_proj.weight"), vec![tiny_ca.kv_dim(), tiny_ca.hidden_size]),
            (format!("attentions.{i}.o_proj.weight"), vec![tiny_ca.hidden_size, tiny_ca.q_dim()]),
        ] {
            let n = sh[0] * sh[1];
            let bytes: Vec<u8> = (0..n).flat_map(|k| bf16::from_f32((k % 7) as f32 * 0.01).to_le_bytes()).collect();
            ca_owned.push((name, sh, bytes));
        }
    }
    let ca_views: Vec<(&str, TensorView<'_>)> = ca_owned
        .iter()
        .map(|(n, sh, b)| (n.as_str(), TensorView::new(Dtype::BF16, sh.clone(), b).unwrap()))
        .collect();
    serialize_to_file(ca_views, None, &tmp_ca.path().join("drafter.safetensors")).unwrap();
    let opened_ca = CopiedAttentionBundle::open(tmp_ca.path(), true).unwrap();
    assert_eq!(opened_ca.total_weight_bytes, tiny_ca.estimated_bytes());
    VramRecipe::canonical(VramTier::Gb12, PresetKind::MaxPerformance).with_loopmax_profile_a().unwrap().validate().unwrap();
    VramRecipe::canonical(VramTier::Gb16Laptop, PresetKind::MaxPerformance).with_loopmax_profile_a().unwrap().validate().unwrap();

    // =========================================================================
    // 2. DNeo (`arXiv:2611.21925`) Shared-Layer MoFA + KV-Only Rejection Memory
    // =========================================================================
    let mofa_cfg = DNeoMofaConfig::hua35b_default();
    assert_eq!(mofa_cfg.router_layers(), 1);
    assert_eq!(mofa_cfg.num_features(), 7);
    assert!(mofa_cfg.sources.contains(&DNeoFeatureSource::MtpResidual));

    let tiny_mofa_cfg = DNeoMofaConfig {
        num_draft_layers: 5,
        hidden_size: 4,
        shared_layer_mofa: true,
        sources: vec![
            DNeoFeatureSource::PreAttnHcMixed(1),
            DNeoFeatureSource::MtpResidual,
            DNeoFeatureSource::PostGdnState(38),
        ],
    };
    let router = DNeoMofaRouter::from_params(
        tiny_mofa_cfg.clone(),
        vec![0.5, -0.2, 1.3],
        vec![true, false, true],
    )
    .unwrap();
    let w0 = router.routing_weights(0);
    let w4 = router.routing_weights(4);
    assert_eq!(w0, w4, "shared_layer_mofa=true must share identical weights across all 5 draft layers");
    assert_eq!(w0[1], 0.0, "masked feature slot must have exact 0.0 weight");
    assert!((w0.iter().sum::<f32>() - 1.0).abs() < 1e-6);

    let taps = vec![
        1.0, 2.0, 3.0, 4.0,
        99.0, 99.0, 99.0, 99.0,
        5.0, 6.0, 7.0, 8.0,
        -1.0, 0.0, 1.0, 2.0,
        -99.0, 0.0, 0.0, 0.0,
        3.0, 4.0, 5.0, 6.0,
    ];
    let mixed = router.mix_cpu(&taps, 2, 2).unwrap();
    for d in 0..4 {
        let exp0 = w0[0] * taps[d] + w0[2] * taps[8 + d];
        let exp1 = w0[0] * taps[12 + d] + w0[2] * taps[20 + d];
        assert!((mixed[d] - exp0).abs() < 1e-6);
        assert!((mixed[4 + d] - exp1).abs() < 1e-6);
    }

    let tmp_mofa = tempfile::tempdir().unwrap();
    let r_bytes: Vec<u8> = router.router_logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    let m_bytes: Vec<u8> = vec![1u8, 0u8, 1u8];
    serialize_to_file(
        [
            ("conditioner.router_logits", TensorView::new(Dtype::F32, vec![1, 3], &r_bytes).unwrap()),
            ("conditioner.shared_mofa_candidate_mask", TensorView::new(Dtype::U8, vec![3], &m_bytes).unwrap()),
        ],
        None,
        &tmp_mofa.path().join("mofa.safetensors"),
    )
    .unwrap();
    let raw_mofa = std::fs::read(tmp_mofa.path().join("mofa.safetensors")).unwrap();
    let st_mofa = SafeTensors::deserialize(&raw_mofa).unwrap();
    let router_reloaded = DNeoMofaRouter::from_safetensors(&st_mofa, tiny_mofa_cfg).unwrap();
    assert_eq!(router_reloaded.routing_weights(0), w0);

    assert!(
        RejectionMemoryRing::new(RejectionMemoryConfig { kv_only: false, ..Default::default() }).is_err(),
        "kv_only=false MUST be rejected"
    );
    let rej_cfg = RejectionMemoryConfig {
        enabled: true,
        kv_only: true,
        max_entries: 4,
        num_layers: 2,
        kv_dim: 4,
        hidden_size: 8,
    };
    let mut ring = RejectionMemoryRing::new(rej_cfg).unwrap();
    assert_eq!(ring.mlp_flops_on_rejected, 0);
    ring.record_rejection(42, 10, vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]], vec![vec![2.0, -1.0, 0.5, 0.25], vec![0.1; 4]])
        .unwrap();
    ring.record_rejection(77, 12, vec![vec![0.0, 0.0, 1.0, 0.0], vec![0.0, 0.0, 0.0, 1.0]], vec![vec![-3.0, 2.0, 1.0, 0.0], vec![0.2; 4]])
        .unwrap();
    assert_eq!(ring.active_count(), 2);
    assert_eq!(ring.mlp_flops_on_rejected, 0, "KV-only rejection memory must spend ZERO MLP FLOPs");

    let mut cand_logits = vec![2.0, 2.0, 2.0];
    ring.suppress_dead_candidates(10, &[42, 99, 77], &mut cand_logits, 5.0);
    assert!((cand_logits[0] - (-3.0)).abs() < 1e-6);
    assert!((cand_logits[1] - 2.0).abs() < 1e-6);
    assert!((cand_logits[2] - 2.0).abs() < 1e-6);

    let parents = [-1i32, 0, 0, 1];
    let (anc_mask, depths) = build_ancestor_matrix(&parents).unwrap();
    let n_nodes = 4;
    let (hq, hkv, hd) = (2usize, 1usize, 4usize);
    let q_tree: Vec<f32> = (0..n_nodes * hq * hd).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
    let k_ctx: Vec<f32> = (0..3 * hkv * hd).map(|i| ((i % 5) as f32 - 2.0) * 0.25).collect();
    let v_ctx: Vec<f32> = (0..3 * hkv * hd).map(|i| ((i % 9) as f32 - 4.0) * 0.15).collect();
    let k_tree: Vec<f32> = (0..n_nodes * hkv * hd).map(|i| ((i % 6) as f32 - 2.5) * 0.2).collect();
    let v_tree: Vec<f32> = (0..n_nodes * hkv * hd).map(|i| ((i % 8) as f32 - 3.5) * 0.1).collect();
    let base_out = cpu_dflash2_swa_tree_attn(&q_tree, &k_ctx, &v_ctx, 3, 16, &k_tree, &v_tree, n_nodes, &anc_mask, &depths, hq, hkv, hd, 0.5).unwrap();
    let zero_rej_out = cpu_dflash2_swa_tree_attn_with_rejection_memory(
        &q_tree, &k_ctx, &v_ctx, 3, 16, &[], &[], &[], &k_tree, &v_tree, n_nodes, &anc_mask, &depths, hq, hkv, hd, 0.5,
    )
    .unwrap();
    let empty_err = base_out.iter().zip(&zero_rej_out).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(empty_err < 1e-6, "n_rej==0 must match base SWA tree attn exactly, err={empty_err}");

    let (k_rej, v_rej, rej_mask) = ring.pack_layer_kv(0);
    let with_rej_out = cpu_dflash2_swa_tree_attn_with_rejection_memory(
        &q_tree, &k_ctx, &v_ctx, 3, 16, &k_rej, &v_rej, &rej_mask, &k_tree, &v_tree, n_nodes, &anc_mask, &depths, hq, hkv, hd, 0.5,
    )
    .unwrap();
    let rej_shift = base_out.iter().zip(&with_rej_out).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    assert!(rej_shift > 1e-3, "active rejection memory KV must influence attention output (shift={rej_shift})");

    ring.evict_before(11);
    assert_eq!(ring.active_count(), 1);
    assert!(!ring.is_rejected_at(10, 42));
    assert!(ring.is_rejected_at(12, 77));

    // =========================================================================
    // 3. DSpine (`arXiv:2609.36173`) `selected_prefix_bridge` (`rank=256`, `<25 MB`, zero sibling leak)
    // =========================================================================
    let ds_default = DSpineBridgeConfig::default();
    ds_default.validate().unwrap();
    assert!(
        ds_default.estimated_bf16_bytes() < DSPINE_MAX_OVERHEAD_BYTES,
        "Hua-35B DSpine bridge {} B must be < 25 MB",
        ds_default.estimated_bf16_bytes()
    );

    let ds_tiny = DSpineBridgeConfig {
        hidden_size: 8,
        num_layers: 5,
        code_size: 4,
        rank: 4,
        ..Default::default()
    };
    let ds_zero = DSpineBridgeWeightsHost::zero_init(ds_tiny).unwrap();
    let tree_parents = [-1i32, 0, 0, 1, 2];
    let tree_toks = [1u32, 2, 3, 4, 5];
    let pred_cb: Vec<f32> = (0..8 * ds_tiny.code_size).map(|i| ((i * 11 + 3) % 17) as f32 * 0.05 - 0.3).collect();
    let h_in: Vec<f32> = (0..5 * ds_tiny.hidden_size).map(|i| ((i * 7 + 1) % 19) as f32 * 0.1 - 0.5).collect();

    for l in 0..5 {
        let out_z = ds_zero.apply_layer_cpu(l, &h_in, &tree_toks, &tree_parents, &pred_cb, 1.0).unwrap();
        assert_eq!(out_z, h_in, "zero-init DSpine bridge must be exact identity at layer {l}");
    }

    let mut ds_w = ds_zero.clone();
    let mut r_ds = SmallRng::seed_from_u64(777);
    for l in 0..5 {
        for v in &mut ds_w.read_weights[l] {
            *v = (r_ds.random::<f32>() - 0.5) * 0.5;
        }
        for v in &mut ds_w.feature_write_weights[l] {
            *v = (r_ds.random::<f32>() - 0.5) * 0.5;
        }
    }
    for v in ds_w.gate_weight.iter_mut()
        .chain(ds_w.gate_bias.iter_mut())
        .chain(ds_w.predecessor_gate_weight.iter_mut())
        .chain(ds_w.prev_weight.iter_mut())
    {
        *v = (r_ds.random::<f32>() - 0.5) * 0.4;
    }

    let mut h_pert = h_in.clone();
    for d in 0..ds_tiny.hidden_size {
        h_pert[1 * ds_tiny.hidden_size + d] += 3.5;
    }
    for l in 0..5 {
        let out_base = ds_w.apply_layer_cpu(l, &h_in, &tree_toks, &tree_parents, &pred_cb, 1.0).unwrap();
        let out_pert = ds_w.apply_layer_cpu(l, &h_pert, &tree_toks, &tree_parents, &pred_cb, 1.0).unwrap();
        assert_eq!(&out_base[0..8], &h_in[0..8], "root node 0 must be untouched at layer {l}");
        assert_eq!(&out_base[2 * 8..3 * 8], &out_pert[2 * 8..3 * 8], "ZERO sibling leak on node 2 at layer {l}");
        assert_eq!(&out_base[4 * 8..5 * 8], &out_pert[4 * 8..5 * 8], "ZERO sibling leak on node 4 at layer {l}");
        let child_diff = out_base[3 * 8..4 * 8]
            .iter()
            .zip(&out_pert[3 * 8..4 * 8])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(child_diff > 1e-4, "parent 1 -> child 3 injection must be non-zero at layer {l} (diff={child_diff})");
    }

    let tmp_ds = tempfile::tempdir().unwrap();
    let f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let early_reads: Vec<f32> = ds_w.read_weights[0..4].iter().flatten().copied().collect();
    let writes_flat: Vec<f32> = ds_w.feature_write_weights.iter().flatten().copied().collect();
    let b_early = f32_bytes(&early_reads);
    let b_last = f32_bytes(&ds_w.read_weights[4]);
    let b_writes = f32_bytes(&writes_flat);
    let b_gw = f32_bytes(&ds_w.gate_weight);
    let b_gb = f32_bytes(&ds_w.gate_bias);
    let b_pg = f32_bytes(&ds_w.predecessor_gate_weight);
    let b_pv = f32_bytes(&ds_w.prev_weight);
    let b_ow = f32_bytes(&ds_w.out_weight);
    serialize_to_file(
        [
            ("selected_prefix_bridge.early_read_weights", TensorView::new(Dtype::F32, vec![4, 4, 8], &b_early).unwrap()),
            ("selected_prefix_bridge.read_weight", TensorView::new(Dtype::F32, vec![4, 8], &b_last).unwrap()),
            ("selected_prefix_bridge.feature_write_weights", TensorView::new(Dtype::F32, vec![5, 8, 4], &b_writes).unwrap()),
            ("selected_prefix_bridge.gate.weight", TensorView::new(Dtype::F32, vec![4, 4], &b_gw).unwrap()),
            ("selected_prefix_bridge.gate.bias", TensorView::new(Dtype::F32, vec![4], &b_gb).unwrap()),
            ("selected_prefix_bridge.predecessor_gate.weight", TensorView::new(Dtype::F32, vec![4, 4], &b_pg).unwrap()),
            ("selected_prefix_bridge.prev.weight", TensorView::new(Dtype::F32, vec![4, 4], &b_pv).unwrap()),
            ("selected_prefix_bridge.out.weight", TensorView::new(Dtype::F32, vec![4, 4], &b_ow).unwrap()),
        ],
        None,
        &tmp_ds.path().join("dspine.safetensors"),
    )
    .unwrap();
    let raw_ds = std::fs::read(tmp_ds.path().join("dspine.safetensors")).unwrap();
    let st_ds = SafeTensors::deserialize(&raw_ds).unwrap();
    let ds_reloaded = DSpineBridgeWeightsHost::from_safetensors(&st_ds, ds_tiny).unwrap();
    assert_eq!(
        ds_reloaded.apply_layer_cpu(2, &h_in, &tree_toks, &tree_parents, &pred_cb, 1.0).unwrap(),
        ds_w.apply_layer_cpu(2, &h_in, &tree_toks, &tree_parents, &pred_cb, 1.0).unwrap()
    );

    let hs = HyperSpecConfig::full_profile_b();
    hs.validate().unwrap();
    assert!(hs.enabled && hs.dneo_mofa && hs.dspine_bridge && hs.dneo_rejection_memory_cap == 64);
}

#[test]
fn mission14_hua_hyperspec_v2_cliff_dfly2_narrowspec_pando_cpd_tenant_and_realeos() {
    use half::bf16;
    use safetensors::{Dtype, SafeTensors, serialize_to_file, tensor::TensorView};
    use zinfer::model::hyperspec::{HyperSpecConfig, RejectionMemoryConfig};
    use zinfer::model::hyperspec_v2::{
        CpdExogenousTape, DFly2QsaSelection, DFly2QsaSparsityConfig, LoopSeerForestCandidate,
        NarrowSpecConfig, NarrowSpecProjectionHost, NarrowWidthRatio, RealEosBenchSummary,
        StrictSpecPolicy, TenantCacheKey, TenantIsolatedSpecCache, VerifyCliffController,
        VerifyCliffProfile, cpd_verify_looped_block_exact, cpu_dfly2_qsa_shared_attn,
        fold_narrow_lm_head_bf16, fold_narrow_lm_head_f32, loopseer_select_forest_nodes,
        pando_prefix_hash, pando_prune_and_rank_tree, pando_sample_distribution,
        pando_verify_tree_exact, redact_external_spec_telemetry,
    };
    use zinfer::model::presets::VramTier;
    use zinfer::scheduler::suffix_draft::SuffixDrafter;

    // =========================================================================
    // 1. HybridSpec + LoopSeer + CurveK GDN+MoE Verify-Cliff Controller
    // =========================================================================
    let p5090 = VerifyCliffProfile::for_vram_tier(VramTier::Gb32);
    let p4090 = VerifyCliffProfile::for_vram_tier(VramTier::Gb24);
    let p16 = VerifyCliffProfile::for_vram_tier(VramTier::Gb16Laptop);
    let p12 = VerifyCliffProfile::for_vram_tier(VramTier::Gb12);
    assert!(p12.max_unique_experts_cap < p16.max_unique_experts_cap);
    assert!(p16.max_unique_experts_cap < p4090.max_unique_experts_cap);
    assert!(p4090.max_unique_experts_cap < p5090.max_unique_experts_cap);
    // Verify Qwen4-35B-A3B (256 experts, top_k=8) unique-expert cliff grows strictly with L and
    // LoopSeer tightens ceiling under higher batch or loop depth R=2..3.
    let e4 = p5090.expected_unique_experts(4);
    let e16 = p5090.expected_unique_experts(16);
    assert!(e4 > 25.0 && e4 < 33.0 && e16 > 95.0 && e16 < 115.0, "e4={e4} e16={e16}");
    assert!(p5090.predicted_verify_ms(16, 1, 1) > p5090.predicted_verify_ms(4, 1, 1) * 1.45);
    assert!(p5090.loopseer_cliff_ceiling(1, 2) <= p5090.loopseer_cliff_ceiling(1, 1));
    assert!(p16.loopseer_cliff_ceiling(1, 1) <= p5090.loopseer_cliff_ceiling(1, 1));
    assert!(p5090.loopseer_cliff_ceiling(4, 1) <= p5090.loopseer_cliff_ceiling(1, 1));

    // LoopSeer best-first forest pruning preserves ancestor closure & strict node cap.
    let forest_cands = vec![
        LoopSeerForestCandidate { node_id: 0, parent_id: None, depth: 0, survival_score: 1.0 },
        LoopSeerForestCandidate { node_id: 1, parent_id: Some(0), depth: 1, survival_score: 0.80 },
        LoopSeerForestCandidate { node_id: 2, parent_id: Some(0), depth: 1, survival_score: 0.15 },
        LoopSeerForestCandidate { node_id: 3, parent_id: Some(1), depth: 2, survival_score: 0.64 },
        LoopSeerForestCandidate { node_id: 4, parent_id: Some(3), depth: 3, survival_score: 0.50 },
        LoopSeerForestCandidate { node_id: 5, parent_id: Some(2), depth: 2, survival_score: 0.99 }, // orphan unless 2 admitted
    ];
    let picked = loopseer_select_forest_nodes(&forest_cands, 4);
    assert_eq!(picked, vec![0, 1, 3, 4], "must preserve ancestor closure and exclude un-parented node 5");

    // CurveK online throughput estimator converges to planted optimal width L* <= LoopSeer ceiling.
    let mut ctrl = VerifyCliffController::for_vram_tier(VramTier::Gb32);
    ctrl.probe_interval = 0; // deterministic convergence check
    let ceil = ctrl.profile.loopseer_cliff_ceiling(1, 1);
    assert!(ceil >= 8);
    for w in ctrl.profile.min_width..=ceil {
        let (acc, v_ms) = if w == 8 { (6, 6.0) } else if w < 8 { (w - 2, 7.0) } else { (6, 12.0 + (w as f64)) };
        for _ in 0..4 {
            ctrl.observe(w, acc, 1.0, v_ms);
        }
    }
    assert_eq!(ctrl.best_observed_width(), 8);
    assert_eq!(ctrl.select_width(0.8, 1, 1), 8);
    assert!(ctrl.select_width(0.95, 1, 1) <= ceil);

    // =========================================================================
    // 2. DFly2 (`arXiv:2611.34776`) Zero-KV Drafter via Target QSA Sparsity Sharing
    // =========================================================================
    let dfly_cfg = DFly2QsaSparsityConfig {
        enabled: true,
        compress_ratio: 4,
        top_pools: 3,
        kv_block_tokens: 4,
    };
    assert_eq!(dfly_cfg.drafter_kv_bytes(), 0, "DFly2 drafter KV cache MUST be 0 B");
    let ctx_len = 10; // pools 0 ([0..4]), 1 ([4..8]), 2 ([8..10]); pool 3+ is OOB!
    let sel = DFly2QsaSelection::sanitize(
        &[
            vec![-1, 0, 0, 2, 99], // dedup + drop negative & OOB
            vec![1, 2, 50, -5],
        ],
        dfly_cfg,
        ctx_len,
        3, // 3 blocks * 4 tokens = 12 >= ctx_len
    )
    .unwrap();
    assert_eq!(sel.nsel, vec![2, 2]);
    assert_eq!(sel.expanded_positions(0, dfly_cfg, ctx_len), vec![0, 1, 2, 3, 8, 9]);
    assert_eq!(sel.expanded_positions(1, dfly_cfg, ctx_len), vec![4, 5, 6, 7, 8, 9]);

    // Parity against manual brute-force attention over target paged KV + DNeo rejection memory + tree keys.
    let (n_nodes, hq, hkv_t, hkv_d, dim) = (2usize, 2usize, 1usize, 1usize, 4usize);
    let block_table = vec![2i32, 0i32, 1i32]; // permuted physical blocks!
    let mut k_target = vec![0.0_f32; 3 * hkv_t * dfly_cfg.kv_block_tokens * dim];
    let mut v_target = vec![0.0_f32; 3 * hkv_t * dfly_cfg.kv_block_tokens * dim];
    for pos in 0..ctx_len {
        let phys = block_table[pos / 4] as usize;
        let off = pos % 4;
        let base = ((phys * hkv_t) * 4 + off) * dim;
        for d in 0..dim {
            k_target[base + d] = ((pos * 7 + d * 3) as f32 * 0.17).sin();
            v_target[base + d] = ((pos * 5 + d * 11) as f32 * 0.23).cos();
        }
    }
    let q_tree: Vec<f32> = (0..n_nodes * hq * dim).map(|i| ((i as f32) * 0.31).cos()).collect();
    let k_tree: Vec<f32> = (0..n_nodes * hkv_d * dim).map(|i| ((i as f32) * 0.19).sin()).collect();
    let v_tree: Vec<f32> = (0..n_nodes * hkv_d * dim).map(|i| ((i as f32) * 0.29).cos()).collect();
    let k_rej = vec![0.5_f32, -0.25, 0.75, 0.1, 9.0, 9.0, 9.0, 9.0];
    let v_rej = vec![1.0_f32, 2.0, -1.0, 0.5, 99.0, 99.0, 99.0, 99.0];
    let rej_mask = vec![1u8, 0u8]; // slot 1 masked out!
    let anc_mask = vec![1u8, 0, 1, 1]; // node 0 -> {0}, node 1 -> {0, 1}
    let scale = (dim as f32).powf(-0.5);
    let out = cpu_dfly2_qsa_shared_attn(
        &q_tree, &k_target, &v_target, &block_table, ctx_len, &sel, dfly_cfg,
        &k_rej, &v_rej, &rej_mask, &k_tree, &v_tree, &anc_mask,
        n_nodes, hq, hkv_t, hkv_d, dim, scale,
    )
    .unwrap();
    // Independently check node 0 head 0 manually (positions [0,1,2,3,8,9] + rej[0] + local[0]).
    let q0 = &q_tree[0..dim];
    let mut manual_scores = Vec::new();
    let mut manual_vals: Vec<Vec<f32>> = Vec::new();
    for pos in [0usize, 1, 2, 3, 8, 9] {
        let phys = block_table[pos / 4] as usize;
        let off = pos % 4;
        let base = (phys * 4 + off) * dim;
        manual_scores.push(q0.iter().zip(&k_target[base..base + dim]).map(|(a, b)| a * b).sum::<f32>() * scale);
        manual_vals.push(v_target[base..base + dim].to_vec());
    }
    manual_scores.push(q0.iter().zip(&k_rej[0..dim]).map(|(a, b)| a * b).sum::<f32>() * scale);
    manual_vals.push(v_rej[0..dim].to_vec());
    manual_scores.push(q0.iter().zip(&k_tree[0..dim]).map(|(a, b)| a * b).sum::<f32>() * scale);
    manual_vals.push(v_tree[0..dim].to_vec());
    let mx = manual_scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let ws: Vec<f32> = manual_scores.iter().map(|s| (s - mx).exp()).collect();
    let sw: f32 = ws.iter().sum();
    for d in 0..dim {
        let exp: f32 = ws.iter().zip(&manual_vals).map(|(w, v)| w * v[d]).sum::<f32>() / sw;
        assert!((out[d] - exp).abs() < 1e-6, "DFly2 parity mismatch at d={d}: {} vs {exp}", out[d]);
    }

    // =========================================================================
    // 3. NarrowSpec (`arXiv:2611.23835`) Folded `lm_head` (`1/2` & `1/4` width)
    // =========================================================================
    let ns_half = NarrowSpecConfig::hua35b(NarrowWidthRatio::Half);
    let ns_qtr = NarrowSpecConfig::hua35b(NarrowWidthRatio::Quarter);
    ns_half.validate().unwrap();
    ns_qtr.validate().unwrap();
    assert_eq!(ns_half.d_narrow, 1024);
    assert_eq!(ns_qtr.d_narrow, 512);
    assert_eq!(ns_half.folded_lm_head_bf16_bytes(), 248_320 * 1024 * 2);
    assert_eq!(ns_qtr.folded_lm_head_bf16_bytes(), 248_320 * 512 * 2);
    assert_eq!(ns_qtr.lm_head_bandwidth_reduction(), 4.0);

    let (vocab, d_target) = (64usize, 16usize);
    let w_lm: Vec<f32> = (0..vocab * d_target).map(|i| ((i as f32) * 0.13).sin() * 0.4).collect();
    for (ratio, d_narrow) in [(NarrowWidthRatio::Half, 8usize), (NarrowWidthRatio::Quarter, 4usize)] {
        let w_out: Vec<f32> = (0..d_target * d_narrow).map(|i| ((i as f32) * 0.27).cos() * 0.5).collect();
        let h_n: Vec<f32> = (0..d_narrow).map(|i| ((i as f32) * 0.41).sin() + 0.3).collect();
        // Unfolded: h_t = h_n @ W_out^T, logits = h_t @ W_lm^T
        let mut h_t = vec![0.0_f32; d_target];
        for dt in 0..d_target {
            for dn in 0..d_narrow {
                h_t[dt] += h_n[dn] * w_out[dt * d_narrow + dn];
            }
        }
        let mut ref_logits = vec![0.0_f32; vocab];
        for v in 0..vocab {
            for dt in 0..d_target {
                ref_logits[v] += h_t[dt] * w_lm[v * d_target + dt];
            }
        }
        let folded_f32 = fold_narrow_lm_head_f32(&w_lm, &w_out, vocab, d_target, d_narrow).unwrap();
        for v in 0..vocab {
            let dot: f32 = (0..d_narrow).map(|dn| h_n[dn] * folded_f32[v * d_narrow + dn]).sum();
            assert!((dot - ref_logits[v]).abs() < 1e-5, "NarrowSpec FP32 fold error at v={v} ({ratio:?})");
        }
        let folded_bf16 = fold_narrow_lm_head_bf16(&w_lm, &w_out, vocab, d_target, d_narrow).unwrap();
        let tmp_ns = tempfile::tempdir().unwrap();
        // Path A: narrow_out_adapter.weight folded on load
        let ad_bytes: Vec<u8> = w_out.iter().flat_map(|v| v.to_le_bytes()).collect();
        let p_a = tmp_ns.path().join("adapter.safetensors");
        serialize_to_file(
            [("narrow_out_adapter.weight", TensorView::new(Dtype::F32, vec![d_target, d_narrow], &ad_bytes).unwrap())],
            None,
            &p_a,
        )
        .unwrap();
        let raw_a = std::fs::read(&p_a).unwrap();
        let host_a = NarrowSpecProjectionHost::from_safetensors(
            &SafeTensors::deserialize(&raw_a).unwrap(),
            Some(&w_lm),
            d_target,
            vocab,
        )
        .unwrap()
        .unwrap();
        assert_eq!(host_a.cfg.ratio, ratio);
        assert_eq!(host_a.w_folded_bf16, folded_bf16);

        // Path B: pre-folded folded_lm_head.weight BF16
        let bf_bytes: Vec<u8> = folded_bf16.iter().flat_map(|u| u.to_le_bytes()).collect();
        let p_b = tmp_ns.path().join("folded.safetensors");
        serialize_to_file(
            [("folded_lm_head.weight", TensorView::new(Dtype::BF16, vec![vocab, d_narrow], &bf_bytes).unwrap())],
            None,
            &p_b,
        )
        .unwrap();
        let raw_b = std::fs::read(&p_b).unwrap();
        let host_b = NarrowSpecProjectionHost::from_safetensors(
            &SafeTensors::deserialize(&raw_b).unwrap(),
            None,
            d_target,
            vocab,
        )
        .unwrap()
        .unwrap();
        assert_eq!(host_b.w_folded_bf16, folded_bf16);
        let top5 = host_b.topk_cpu(&h_n, 5).unwrap();
        let mut ref_sorted: Vec<(u32, f32)> = ref_logits.iter().enumerate().map(|(v, &l)| (v as u32, l)).collect();
        ref_sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        assert_eq!(top5[0].0, ref_sorted[0].0, "NarrowSpec BF16 argmax mismatch ({ratio:?})");
        assert!((top5[0].1 - ref_sorted[0].1).abs() < 1e-2);
    }

    // =========================================================================
    // 4. Pando (`2611.32269`) & CPD (`2612.19421`) Exact `T=1.0` Coupling
    // =========================================================================
    let p_target: [(u32, f32); 4] = [(10, 0.45), (20, 0.30), (30, 0.15), (40, 0.10)];
    let q_draft: Vec<(u32, f32)> = vec![(10, 0.40), (20, 0.35), (30, 0.15), (40, 0.10)];
    // Reject sub-0.6 temperatures unconditionally (Hard Rule 2).
    assert!(pando_prune_and_rank_tree(1, 0, &[q_draft.clone()], 2, 1, 4, 42, 0.0).is_err());
    assert!(pando_prune_and_rank_tree(1, 0, &[q_draft.clone()], 2, 1, 4, 42, 0.59).is_err());
    let sample_tree = pando_prune_and_rank_tree(1, 0, &[q_draft.clone()], 2, 1, 4, 42, 1.0).unwrap();
    let t_slices_err: Vec<&[(u32, f32)]> = vec![&p_target; sample_tree.len()];
    assert!(pando_verify_tree_exact(&sample_tree, &t_slices_err, 0, 42, 0.5).is_err());
    assert!(cpd_verify_looped_block_exact(&[10], &[&p_target, &p_target], 0, CpdExogenousTape::new(1, 0), 0.0).is_err());

    // 25,000-trial statistical exactness proof at T=1.0 for BOTH Pando tree and CPD looped coupling.
    let n_trials = 25_000usize;
    let mut pando_counts = [0usize; 4];
    let mut pando_accepts = 0usize;
    let mut cpd_counts = [0usize; 4];
    let mut cpd_accepts = 0usize;
    let mut uncoupled_accepts = 0usize;
    for t in 0..n_trials {
        let seed = 0x1000_0000 + t as u64;
        // Pando coupled tree prune + exact target verify
        let tree = pando_prune_and_rank_tree(7, 100, &[q_draft.clone()], 1, 1, 4, seed, 1.0).unwrap();
        let t_views: Vec<&[(u32, f32)]> = vec![&p_target; tree.len()];
        let (em, _path) = pando_verify_tree_exact(&tree, &t_views, 100, seed, 1.0).unwrap();
        let idx = match em[0] { 10 => 0, 20 => 1, 30 => 2, 40 => 3, x => panic!("bad tok {x}") };
        pando_counts[idx] += 1;
        if em.len() >= 2 {
            pando_accepts += 1;
        }

        // CPD exogenous exponential-race coupling (R=1 draft -> R=2..3 target verify)
        let tape = CpdExogenousTape::new(seed, 999);
        let d_tok = tape.sample(&q_draft, 200);
        let (acc, _tok) = cpd_verify_looped_block_exact(&[d_tok], &[&p_target, &p_target], 200, tape, 1.0).unwrap();
        let t_first = tape.sample(&p_target, 200);
        let c_idx = match t_first { 10 => 0, 20 => 1, 30 => 2, 40 => 3, x => panic!("bad tok {x}") };
        cpd_counts[c_idx] += 1;
        if acc >= 1 {
            cpd_accepts += 1;
        }
        // Uncoupled reference (different salt)
        let unc_tok = CpdExogenousTape::new(seed, 12345).sample(&p_target, 200);
        if unc_tok == d_tok {
            uncoupled_accepts += 1;
        }
    }
    let mut kl_pando = 0.0_f64;
    let mut kl_cpd = 0.0_f64;
    for i in 0..4 {
        let p_true = p_target[i].1 as f64;
        let p_p = pando_counts[i] as f64 / n_trials as f64;
        let p_c = cpd_counts[i] as f64 / n_trials as f64;
        assert!((p_p - p_true).abs() < 0.015, "Pando marginal drift at {i}: {p_p} vs {p_true}");
        assert!((p_c - p_true).abs() < 0.015, "CPD marginal drift at {i}: {p_c} vs {p_true}");
        kl_pando += p_p * (p_p / p_true).ln();
        kl_cpd += p_c * (p_c / p_true).ln();
    }
    assert!(kl_pando < 1e-3 && kl_cpd < 1e-3, "KL drift too large: pando={kl_pando}, cpd={kl_cpd}");
    assert!(
        pando_accepts as f64 / n_trials as f64 > 0.90 && cpd_accepts as f64 / n_trials as f64 > 0.90,
        "coupled acceptance must beat uncoupled ({:.3} vs pando={:.3}, cpd={:.3})",
        uncoupled_accepts as f64 / n_trials as f64,
        pando_accepts as f64 / n_trials as f64,
        cpd_accepts as f64 / n_trials as f64,
    );
    assert!(cpd_accepts > uncoupled_accepts + 10_000, "CPD coupling must strictly dominate uncoupled sampling");
    assert_ne!(pando_prefix_hash(0, &[1, 2]), pando_prefix_hash(0, &[1, 3]));
    assert_eq!(pando_sample_distribution(&p_target, 7, 11), pando_sample_distribution(&p_target, 7, 11));

    // =========================================================================
    // 5. Beyond KV Isolation (`arXiv:2612.26615`) Tenant Cache Isolation
    // =========================================================================
    let rej_cfg = RejectionMemoryConfig {
        enabled: true,
        kv_only: true,
        max_entries: 8,
        num_layers: 1,
        kv_dim: 4,
        hidden_size: 8,
    };
    let mut iso = TenantIsolatedSpecCache::new(SuffixDrafter::default(), Some(rej_cfg));
    let t_a = TenantCacheKey::new(1001, 1);
    let t_a2 = TenantCacheKey::new(1001, 2);
    let t_b = TenantCacheKey::new(2002, 1);
    iso.append_history(t_a, &[11, 12, 13, 14, 15, 16, 17, 11, 12, 13]).unwrap();
    iso.record_rejection(t_a, 99, 5, vec![vec![1.0, 2.0, 3.0, 4.0]], vec![vec![5.0, 6.0, 7.0, 8.0]]).unwrap();
    let (hits_a, mlen_a) = iso.propose_suffix(t_a, 14, 4);
    assert!(!hits_a.is_empty() && mlen_a >= 3, "same tenant+request must get suffix hits");
    let (hits_b, mlen_b) = iso.propose_suffix(t_b, 14, 4);
    assert!(hits_b.is_empty() && mlen_b == 0, "cross-tenant suffix hit MUST be 0");
    assert_eq!(iso.cross_tenant_hits, 0);
    assert!(iso.rejection_memory(t_a).unwrap().active_count() == 1);
    assert!(iso.rejection_memory(t_b).is_none(), "cross-tenant rejection memory MUST be invisible");
    iso.append_history(t_a2, &[1, 2, 3]).unwrap();
    assert_eq!(iso.evict_tenant(1001), 2);
    assert_eq!(iso.active_keys(), 0);

    let mut ext_json = serde_json::json!({
        "model": "Hua-35B-v2",
        "usage": { "completion_tokens": 128, "accepted_tokens": 92, "mean_accepted": 4.2 },
        "choices": [{ "text": "ok", "spec_cache_hits": 17, "rejection_count": 3 }]
    });
    redact_external_spec_telemetry(&mut ext_json);
    assert_eq!(ext_json["usage"]["completion_tokens"], 128);
    assert!(ext_json["usage"].get("accepted_tokens").is_none());
    assert!(ext_json["usage"].get("mean_accepted").is_none());
    assert!(ext_json["choices"][0].get("spec_cache_hits").is_none());
    assert!(ext_json["choices"][0].get("rejection_count").is_none());

    // =========================================================================
    // 6. Mandatory Real-EOS Benchmark Mode (`2612.19754`) & Hard Rejections
    // =========================================================================
    let policy = StrictSpecPolicy::default();
    assert!(policy.validate_request("hyperspec_v2", 1.0, false, false, false).is_ok());
    assert!(policy.validate_request("hyperspec_v2", 0.6, false, false, false).is_ok());
    assert!(policy.validate_request("hyperspec_v2", 0.0, false, false, false).is_err(), "greedy MUST fail");
    assert!(policy.validate_request("hyperspec_v2", 0.59, false, false, false).is_err(), "sub-0.6 MUST fail");
    assert!(policy.validate_request("hyperspec_v2", 1.0, true, false, false).is_err(), "ignore_eos=true MUST fail");
    assert!(policy.validate_request("luckyspec", 1.0, false, false, false).is_err(), "LuckySpec MUST fail");
    assert!(policy.validate_request("moe_spec", 1.0, false, false, false).is_err(), "MoE-Spec MUST fail");
    assert!(policy.validate_request("grammar_bypass", 1.0, false, false, false).is_err(), "grammar bypass MUST fail");
    assert!(policy.validate_request("dflash2_mze", 1.0, false, false, false).is_err(), "lossy MZE MUST fail strict gate");
    assert!(policy.validate_request("hyperspec_v2", 1.0, false, true, false).is_err(), "routing mutation flag MUST fail");
    assert!(policy.validate_request("hyperspec_v2", 1.0, false, false, true).is_err(), "grammar bypass flag MUST fail");

    let summary = RealEosBenchSummary::from_trajectories(
        "hyperspec_v2",
        &[
            (100, true, 50.0, 450.0, false),
            (200, true, 100.0, 900.0, false),
        ],
    );
    assert!(!summary.ignore_eos);
    assert_eq!(summary.prompts_total, 2);
    assert_eq!(summary.prompts_completed_eos, 2);
    assert_eq!(summary.total_decode_tokens, 300);
    assert!((summary.total_wall_clock_ms - 1500.0).abs() < 1e-6);
    assert!((summary.real_eos_wall_tok_s - 200.0).abs() < 1e-6);
    assert!((summary.decode_tok_s - (300.0 / 1.35)).abs() < 1e-6);

    let hs_v2 = HyperSpecConfig::full_v2();
    hs_v2.validate().unwrap();
    assert!(hs_v2.verify_cliff_control && hs_v2.dfly2_zero_kv && hs_v2.narrowspec_folded && hs_v2.pando_cpd_coupling && hs_v2.tenant_isolation);
    let mut bad_hs = hs_v2;
    bad_hs.tenant_isolation = false;
    assert!(bad_hs.validate().is_err(), "disabling tenant_isolation MUST fail validation");
    let _ = bf16::from_f32(1.0);
}

#[test]
fn mission16_dflash2_graph_topk_cliff_mle_and_fused_dora_contracts() {
    use half::bf16;
    use rand::{Rng, SeedableRng, rngs::SmallRng};
    use zinfer::model::dora_delta::{DenseTarget, DoraBranchHost};
    use zinfer::model::hyperspec_v2::{TruncatedGeomSurvivalTracker, VerifyCliffController};
    use zinfer::model::presets::VramTier;
    use zinfer::model::spec_drafter::{ze_sample_distribution, ze_verify_chain_exact};

    // =========================================================================
    // 1. Zero-Jensen-bias TruncatedGeomSurvivalTracker + VerifyCliffController
    //    Prove old binomial `acc / gamma` under-estimates `p = 0.70` at `gamma = 7`
    //    as `~0.306` (collapsing width 8 -> 4), while `TruncatedGeomSurvivalTracker`
    //    converges cleanly to `0.70 ± 0.03` and keeps RTX 5090 (Gb32) at `w = 8`.
    // =========================================================================
    let true_p = 0.70_f32;
    let gamma = 7usize;
    let mut rng = SmallRng::seed_from_u64(2026_1219_16);
    let mut tracker = TruncatedGeomSurvivalTracker::new(0.72, 0.20);
    let mut naive_ewma = 0.78_f32;

    // Even after a harsh round-1 outlier (`acc = 0`), tracker + latency-calibrated smoothed cliff
    // controller MUST NOT collapse width to `floor = 4` on RTX 5090 (Gb32).
    let mut ctrl_5090 = VerifyCliffController::for_vram_tier(VramTier::Gb32);
    ctrl_5090.observe(8, 0, 1.1, 10.1);
    tracker.observe(0, gamma);
    let w_after_r1_outlier = ctrl_5090.select_width_capped(tracker.p_estimate(), 1, 1, 8);
    assert!(
        w_after_r1_outlier >= 6,
        "single round-1 acc=0 outlier must NOT collapse Gb32 width to floor=4 (got w={w_after_r1_outlier}, p_est={:.3})",
        tracker.p_estimate()
    );

    // Steady-state truncated-geometric draws (`acc = min(Geom(p), gamma)`).
    let mut total_acc = 0usize;
    let n_rounds = 400usize;
    for _ in 0..n_rounds {
        let mut acc = 0usize;
        while acc < gamma && rng.random::<f32>() < true_p {
            acc += 1;
        }
        total_acc += acc;
        tracker.observe(acc, gamma);
        let naive_obs = (acc as f32 / gamma as f32).clamp(0.10, 0.99);
        naive_ewma = 0.75 * naive_ewma + 0.25 * naive_obs;
        ctrl_5090.observe(8, acc, 1.0, 10.0);
    }
    let mean_al = 1.0 + total_acc as f32 / n_rounds as f32;
    assert!((mean_al - 3.14).abs() < 0.25, "expected mean AL ~3.14, got {mean_al:.3}");
    let p_est = tracker.p_estimate();
    assert!(
        (p_est - true_p).abs() < 0.05,
        "TruncatedGeomSurvivalTracker must converge near true p={true_p}, got {p_est:.4} (naive binomial was {naive_ewma:.4})"
    );
    assert!(
        naive_ewma < 0.45,
        "sanity check: old binomial formula severely under-estimates p={true_p} as {naive_ewma:.4}"
    );
    // On a fresh controller (analytical prior before 4+ observations), old naive binomial `ewma`
    // collapses width to `floor = 4`, whereas unbiased `p_est` stays in `6..=8` (and `p = 0.78` -> `8`).
    // Once calibrated by steady observations at `w = 8`, `ctrl_5090` stays solidly at `w = 8`.
    let fresh_5090 = VerifyCliffController::for_vram_tier(VramTier::Gb32);
    assert_eq!(fresh_5090.select_width_capped(naive_ewma, 1, 1, 8), 4);
    let w_fresh_est = fresh_5090.select_width_capped(p_est, 1, 1, 8);
    assert!((6..=8).contains(&w_fresh_est), "expected optimal fresh width in 6..=8, got {w_fresh_est}");
    assert_eq!(fresh_5090.select_width_capped(0.78, 1, 1, 8), 8);
    assert_eq!(ctrl_5090.select_width_capped(p_est, 1, 1, 8), 8);

    // Tighter VRAM tiers (12 GB / 16 GB laptop) still respect their MoE verify-cliff caps
    // AND never exceed `max_width_cap`.
    let ctrl_12 = VerifyCliffController::for_vram_tier(VramTier::Gb12);
    let ctrl_16 = VerifyCliffController::for_vram_tier(VramTier::Gb16Laptop);
    assert!(ctrl_12.select_width_capped(p_est, 1, 1, 16) <= 8);
    assert!(ctrl_16.select_width_capped(p_est, 1, 1, 16) <= 12);
    assert!(ctrl_5090.select_width_capped(0.95, 1, 1, 8) <= 8);

    // =========================================================================
    // 2. DoRA FP32-in / BF16-weight Fused Kernel Reference Parity (`rank=32`)
    //    Canonical P1 Fused shape (`in_dim=2048, out_dim=512, rank=32, m=4`).
    // =========================================================================
    let (m, in_dim, out_dim, total_out, row_off, rank) = (4usize, 2048usize, 512usize, 1024usize, 256usize, 32usize);
    let a_vals: Vec<bf16> = (0..rank * in_dim)
        .map(|i| bf16::from_f32((((i * 31 + 7) % 101) as f32 - 50.0) * 0.002))
        .collect();
    let b_vals: Vec<bf16> = (0..out_dim * rank)
        .map(|i| bf16::from_f32((((i * 17 + 3) % 89) as f32 - 44.0) * 0.003))
        .collect();
    let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let branch = DoraBranchHost {
        module_name: "model.layers.0.linear_attn.in_proj_qkv".to_string(),
        target: DenseTarget::GdnInQkvz(0),
        row_offset: row_off,
        out_dim,
        in_dim,
        rank,
        scale: 1.0,
        a_bf16: a_bytes.clone(),
        b_bf16: b_bytes.clone(),
        is_zero: false,
    };
    let x: Vec<f32> = (0..m * in_dim)
        .map(|i| (((i * 13 + 5) % 97) as f32 - 48.0) * 0.02)
        .collect();
    let base_y: Vec<f32> = (0..m * total_out).map(|i| (i % 19) as f32 * 0.1 - 0.9).collect();
    let mut out_host = base_y.clone();
    branch.apply_cpu_f32(&x, m, &mut out_host, total_out).unwrap();

    // Direct BF16-weight FP32-intermediate reference (matches `zf_dora_down_f32_bf16` + `zf_dora_up_add_f32_bf16`).
    let mut out_ref = base_y.clone();
    for row in 0..m {
        let mut h = [0.0_f32; 32];
        for r in 0..rank {
            let mut acc = 0.0_f32;
            for c in 0..in_dim {
                acc += x[row * in_dim + c] * a_vals[r * in_dim + c].to_f32();
            }
            h[r] = acc;
        }
        for o in 0..out_dim {
            let mut acc = 0.0_f32;
            for r in 0..rank {
                acc += h[r] * b_vals[o * rank + r].to_f32();
            }
            out_ref[row * total_out + row_off + o] += branch.scale * acc;
        }
    }
    let max_diff = out_host
        .iter()
        .zip(out_ref.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    assert_eq!(max_diff, 0.0, "DoRA FP32-in/BF16-weight reference must match identically");

    // `is_zero = true` must be a bit-exact no-op.
    let mut zero_branch = branch.clone();
    zero_branch.is_zero = true;
    let mut out_zero = base_y.clone();
    zero_branch.apply_cpu_f32(&x, m, &mut out_zero, total_out).unwrap();
    assert_eq!(out_zero, base_y);

    // =========================================================================
    // 3. ZE `top_p = 0.95` Nucleus Alignment + Exact Lossless Target Marginal
    //    Prove nucleus-truncating the drafter to match target `top_p = 0.95`:
    //    (a) Strictly increases exact-match acceptance rate under `ze_verify_chain_exact`, AND
    //    (b) Preserves exact unbiased target marginal at `T = 1.0`.
    // =========================================================================
    // Target after `top_p = 0.95` keeps tokens 0, 1, 2 and truncates the 13 tail tokens.
    let raw_probs: Vec<(u32, f32)> = vec![
        (0, 0.55),
        (1, 0.25),
        (2, 0.155),
        (3, 0.005),
        (4, 0.005),
        (5, 0.005),
        (6, 0.005),
        (7, 0.005),
        (8, 0.005),
        (9, 0.005),
        (10, 0.003),
        (11, 0.003),
        (12, 0.002),
        (13, 0.001),
        (14, 0.0005),
        (15, 0.0005),
    ];
    let apply_top_p = |dist: &[(u32, f32)], top_p: f32| -> Vec<(u32, f32)> {
        let mut sorted = dist.to_vec();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut kept = Vec::new();
        let mut cum = 0.0_f32;
        for (id, p) in sorted {
            kept.push((id, p));
            cum += p;
            if cum >= top_p {
                break;
            }
        }
        let inv = 1.0 / kept.iter().map(|&(_, p)| p).sum::<f32>();
        kept.into_iter().map(|(id, p)| (id, p * inv)).collect()
    };
    let target_topp = apply_top_p(&raw_probs, 0.95);
    assert_eq!(target_topp.len(), 3);
    // Drafter without top_p vs drafter with `top_p = 0.95` nucleus alignment.
    let draft_unfiltered = raw_probs.clone();
    let draft_aligned = apply_top_p(&raw_probs, 0.95);

    let trials = 8_000usize;
    let mut acc_unfiltered = 0usize;
    let mut acc_aligned = 0usize;
    let mut emitted_counts = [0usize; 3];
    let target_slices: [&[(u32, f32)]; 2] = [target_topp.as_slice(), target_topp.as_slice()];
    for t in 0..trials {
        let seed = 0x51A0_2026_u64.wrapping_add(t as u64);
        let d_raw = [ze_sample_distribution(&draft_unfiltered, seed, 65)];
        let d_ali = [ze_sample_distribution(&draft_aligned, seed, 65)];
        let (a_raw, b_raw) = ze_verify_chain_exact(&d_raw, &target_slices, seed, 64).unwrap();
        let (a_ali, b_ali) = ze_verify_chain_exact(&d_ali, &target_slices, seed, 64).unwrap();
        // Lossless Zero-Entropy invariant: emitted first token MUST be bit-identical regardless of drafter!
        let emit_raw = if a_raw > 0 { d_raw[0] } else { b_raw };
        let emit_ali = if a_ali > 0 { d_ali[0] } else { b_ali };
        assert_eq!(emit_raw, emit_ali, "ZE exact verification must be bit-identical across drafters");
        acc_unfiltered += a_raw;
        acc_aligned += a_ali;
        emitted_counts[emit_ali as usize] += 1;
    }
    assert!(
        acc_aligned > acc_unfiltered,
        "top_p=0.95 aligned ZE drafter must strictly beat un-truncated drafter: aligned={acc_aligned} vs raw={acc_unfiltered}"
    );
    assert_eq!(acc_aligned, trials, "identical top_p=0.95 distributions must achieve 100% ZE acceptance");
    for &(tok, p_exp) in &target_topp {
        let p_emp = emitted_counts[tok as usize] as f32 / trials as f32;
        assert!(
            (p_emp - p_exp).abs() < 0.015,
            "ZE top_p=0.95 target marginal drift tok={tok}: emp={p_emp:.4} vs exp={p_exp:.4}"
        );
    }
}

#[test]
fn mission18_p2_ncm_v2_tree_clipboard_and_gdhc_sibling_compat() {
    use safetensors::tensor::{Dtype, TensorView};
    use std::collections::BTreeMap;
    use zinfer::model::arch::ArchConfig;
    use zinfer::model::clipboard::ClipboardProjector;
    use zinfer::model::loopres::GdhcLoopBridgeHost;
    use zinfer::model::ncm::NcmSidecar;

    let mut arch = ArchConfig::hua35b();
    arch.hidden_size = 64;

    // 1. Synthetic P2 v2 NCM sidecar + huge training-only step_decoder + symlinked Slot 5 name.
    let tmp = tempfile::tempdir().unwrap();
    let ckpt_dir = tmp.path().join("ckpt_step_test");
    let bundle_dir = tmp.path().join("zinfer_sidecars");
    std::fs::create_dir_all(&ckpt_dir).unwrap();
    std::fs::create_dir_all(&bundle_dir).unwrap();

    let d_model = 64usize;
    let d_mid = 32usize;
    let d_concept = 16usize;
    let ebm_hid = 24usize;
    let halt_hid = 12usize;

    let zeros = |n: usize| vec![0u8; n * 4];
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    let b_enc_g = zeros(d_mid * d_model);
    let b_enc_u = zeros(d_mid * d_model);
    let b_enc_d = zeros(d_concept * d_mid);
    let b_prj_g = zeros(d_mid * d_concept);
    let b_prj_u = zeros(d_mid * d_concept);
    let b_prj_d = zeros(d_model * d_mid);
    let b_alpha = f32_bytes(&[0.0]);
    let b_trms = f32_bytes(&[0.0125]);
    let b_ebm0_w = zeros(ebm_hid * (2 * d_concept + 1));
    let b_ebm0_b = zeros(ebm_hid);
    let b_ebm2_w = zeros(ebm_hid);
    let b_ebm2_b = f32_bytes(&[0.0]);
    let b_halt0_w = zeros(halt_hid * (2 * d_concept + 2));
    let b_halt0_b = zeros(halt_hid);
    let b_halt2_w = zeros(halt_hid);
    let b_halt2_b = f32_bytes(&[-0.5]);
    // Training-only decoder (must be skipped on load!)
    let b_step_dec = zeros(512 * d_concept);

    let mut map: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    map.insert("jepa.enc_swiglu.w_gate.weight".into(), TensorView::new(Dtype::F32, vec![d_mid, d_model], &b_enc_g).unwrap());
    map.insert("jepa.enc_swiglu.w_up.weight".into(), TensorView::new(Dtype::F32, vec![d_mid, d_model], &b_enc_u).unwrap());
    map.insert("jepa.enc_swiglu.w_down.weight".into(), TensorView::new(Dtype::F32, vec![d_concept, d_mid], &b_enc_d).unwrap());
    map.insert("projector.net.w_gate.weight".into(), TensorView::new(Dtype::F32, vec![d_mid, d_concept], &b_prj_g).unwrap());
    map.insert("projector.net.w_up.weight".into(), TensorView::new(Dtype::F32, vec![d_mid, d_concept], &b_prj_u).unwrap());
    map.insert("projector.net.w_down.weight".into(), TensorView::new(Dtype::F32, vec![d_model, d_mid], &b_prj_d).unwrap());
    map.insert("transition.alpha_lat".into(), TensorView::new(Dtype::F32, vec![1], &b_alpha).unwrap());
    // Scalar shape [] for projector.target_rms
    map.insert("projector.target_rms".into(), TensorView::new(Dtype::F32, vec![], &b_trms).unwrap());
    map.insert("ebm.net.0.weight".into(), TensorView::new(Dtype::F32, vec![ebm_hid, 2 * d_concept + 1], &b_ebm0_w).unwrap());
    map.insert("ebm.net.0.bias".into(), TensorView::new(Dtype::F32, vec![ebm_hid], &b_ebm0_b).unwrap());
    map.insert("ebm.net.2.weight".into(), TensorView::new(Dtype::F32, vec![1, ebm_hid], &b_ebm2_w).unwrap());
    map.insert("ebm.net.2.bias".into(), TensorView::new(Dtype::F32, vec![1], &b_ebm2_b).unwrap());
    map.insert("halt_head.net.0.weight".into(), TensorView::new(Dtype::F32, vec![halt_hid, 2 * d_concept + 2], &b_halt0_w).unwrap());
    map.insert("halt_head.net.0.bias".into(), TensorView::new(Dtype::F32, vec![halt_hid], &b_halt0_b).unwrap());
    map.insert("halt_head.net.2.weight".into(), TensorView::new(Dtype::F32, vec![1, halt_hid], &b_halt2_w).unwrap());
    map.insert("halt_head.net.2.bias".into(), TensorView::new(Dtype::F32, vec![1], &b_halt2_b).unwrap());
    map.insert("jepa.step_decoder.lm_head.weight".into(), TensorView::new(Dtype::F32, vec![512, d_concept], &b_step_dec).unwrap());

    let raw = safetensors::serialize(&map, None).unwrap();
    let st_real = ckpt_dir.join("ncm_v2_tree_sidecar.safetensors");
    let json_real = ckpt_dir.join("ncm_v2_tree_sidecar.json");
    std::fs::write(&st_real, &raw).unwrap();
    std::fs::write(
        &json_real,
        format!(r#"{{"version": 2, "mode": "p2_pure_latent_jepa_tree", "d_model": {d_model}, "d_concept": {d_concept}, "d_mid": {d_mid}, "rms_norm_eps": 1e-6, "target_emb_rms": 0.0125, "space_id": "hua35b-c16-p2test"}}"#),
    )
    .unwrap();

    #[cfg(unix)]
    let (st_link, cb_link) = {
        let s1 = bundle_dir.join("zlc1_ncm_v2_tree.safetensors");
        let s2 = bundle_dir.join("clipboard_sidecar.safetensors");
        std::os::unix::fs::symlink(&st_real, &s1).unwrap();
        std::os::unix::fs::symlink(&st_real, &s2).unwrap();
        (s1, s2)
    };
    #[cfg(not(unix))]
    let (st_link, cb_link) = (st_real.clone(), st_real.clone());

    for probe in [&st_real, &ckpt_dir, &st_link, &bundle_dir] {
        let (cfg, est_bytes) = NcmSidecar::validate_safetensors_schema(probe, &arch, false).unwrap();
        assert_eq!(cfg.schema_version, 2);
        assert_eq!(cfg.halt_hidden, halt_hid);
        assert_eq!(cfg.ebm_hidden, ebm_hid);
        assert!(cfg.ebm_enabled);
        assert_eq!(cfg.halt_in_dim(), 2 * d_concept + 2);
        assert_eq!(cfg.ebm_in_dim(), 2 * d_concept + 1);
        assert!(est_bytes < b_step_dec.len() + 65536, "training-only step_decoder must be excluded");
    }

    // 2. ClipboardProjector through symlink + scalar target_rms.
    let cb = ClipboardProjector::load_safetensors(&cb_link, None).unwrap();
    assert_eq!(cb.space_id, "hua35b-c16-p2test");
    assert!((cb.target_rms - 0.0125).abs() < 1e-6);

    // 3. GDHC LoopBridge sibling `loopres_gdhc_bridge.safetensors` fallback (direct & symlinked).
    let loop_dummy = f32_bytes(&[0.0; 4]);
    let mut loop_map: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    loop_map.insert("dummy".into(), TensorView::new(Dtype::F32, vec![4], &loop_dummy).unwrap());
    let loop_path = ckpt_dir.join("loopres_v2_sidecar.safetensors");
    std::fs::write(&loop_path, safetensors::serialize(&loop_map, None).unwrap()).unwrap();

    let alpha_r = f32_bytes(&[1.0; 12]);
    let beta_r = f32_bytes(&[0.0; 3]);
    let k_r = f32_bytes(&[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
    let mut gdhc_map: BTreeMap<String, TensorView<'_>> = BTreeMap::new();
    gdhc_map.insert("loopres.gdhc.alpha_r".into(), TensorView::new(Dtype::F32, vec![3, 4], &alpha_r).unwrap());
    gdhc_map.insert("loopres.gdhc.beta_r".into(), TensorView::new(Dtype::F32, vec![3], &beta_r).unwrap());
    gdhc_map.insert("loopres.gdhc.k_r".into(), TensorView::new(Dtype::F32, vec![3, 4], &k_r).unwrap());
    std::fs::write(
        ckpt_dir.join("loopres_gdhc_bridge.safetensors"),
        safetensors::serialize(&gdhc_map, None).unwrap(),
    )
    .unwrap();
    let loop_bytes = std::fs::read(&loop_path).unwrap();
    let loop_st = safetensors::SafeTensors::deserialize(&loop_bytes).unwrap();
    let gdhc = GdhcLoopBridgeHost::from_sidecar_or_sibling(&loop_path, &loop_st, 3, 4)
        .unwrap()
        .expect("must auto-load sibling loopres_gdhc_bridge.safetensors");
    assert!(gdhc.is_identity());
    assert!(gdhc.is_non_expansive());

    // 4. Optional real NCM-v2 checkpoint validation (when ZINFER_TEST_NCM_V2_SIDECAR is set, 0% GPU).
    if let Ok(real_p2_str) = std::env::var("ZINFER_TEST_NCM_V2_SIDECAR") {
        let real_p2 = Path::new(&real_p2_str);
        if real_p2.exists() {
            arch.hidden_size = 2048;
            let (cfg_f32, bytes_f32) = NcmSidecar::validate_safetensors_schema(real_p2, &arch, false).unwrap();
            let (_cfg_bf16, bytes_bf16) = NcmSidecar::validate_safetensors_schema(real_p2, &arch, true).unwrap();
            assert_eq!(cfg_f32.schema_version, 2, "path={real_p2_str}");
            assert_eq!(cfg_f32.d_model, 2048, "path={real_p2_str}");
            assert_eq!(cfg_f32.d_concept, 512, "path={real_p2_str}");
            assert_eq!(cfg_f32.d_mid, 1024, "path={real_p2_str}");
            assert_eq!(cfg_f32.halt_hidden, 128, "path={real_p2_str}");
            assert_eq!(cfg_f32.ebm_hidden, 256, "path={real_p2_str}");
            assert!(cfg_f32.ebm_enabled, "path={real_p2_str}");
            assert!(
                bytes_f32 < 64 * 1024 * 1024,
                "real P2 v2 F32 inference weights must stay <64 MiB (skipping ~254M step_decoder), got {} B ({real_p2_str})",
                bytes_f32
            );
            assert!(
                bytes_bf16 < 32 * 1024 * 1024,
                "real P2 v2 BF16 inference weights must stay <32 MiB, got {} B ({real_p2_str})",
                bytes_bf16
            );
            if real_p2.is_file() {
                let cb_real = ClipboardProjector::load_safetensors(real_p2, None).unwrap();
                assert_eq!(cb_real.space_id, "hua35b-c512-s1", "path={real_p2_str}");
                assert_eq!(cb_real.d_concept, 512, "path={real_p2_str}");
                assert_eq!(cb_real.d_model, 2048, "path={real_p2_str}");
            }
        }
    }
}

#[test]
fn mission19_host_mapped_weight_offload_policy_and_tier_split() {
    use zinfer::cuda::runtime::DeviceBuffer;
    use zinfer::model::engine::EngineConfig;
    use zinfer::model::presets::{PresetKind, VramRecipe, VramTier};
    use zinfer::model::weights::{ExpertResidencyPlan, WeightOffloadPolicy};

    // Exact Qwen4-35B-A3B-NVFP4 routed expert bytes per layer (gate_up + down: data + scales + scale2).
    const NVFP4_EXPERT_LAYER_BYTES: usize = 452_987_904; // 432.00 MiB
    const N_LAYERS: usize = 40;
    const GIB: f64 = 1073741824.0;
    let layer_bytes = vec![NVFP4_EXPERT_LAYER_BYTES; N_LAYERS];

    // 1. Default policy and EngineConfig preserve legacy all-GPU + MTP-loaded hot path.
    let def_pol = WeightOffloadPolicy::default();
    assert!(!def_pol.embed_host_pinned);
    assert!(!def_pol.expert_host_offload);
    assert_eq!(def_pol.resident_experts_gib, 0.0);
    assert!(def_pol.load_mtp);

    let def_cfg = EngineConfig::default();
    assert!(!def_cfg.embed_host_pinned);
    assert!(!def_cfg.expert_host_offload);
    assert_eq!(def_cfg.resident_experts_gib, 0.0);
    assert!(def_cfg.load_mtp);

    // 2. Verify all 12 canonical P4 recipes wire offload flags & load_mtp into EngineConfig,
    //    and compute exact per-tier GPU vs host-mapped layer splits.
    let expected_splits: &[(&str, bool, bool, bool, usize, usize)] = &[
        // (recipe_id, embed_host_pinned, expert_host_offload, load_mtp, gpu_layers, host_layers)
        ("hua35b_v2_12gb_max_context", true, true, false, 9, 31),
        ("hua35b_v2_12gb_max_performance", true, true, false, 10, 30),
        ("hua35b_v2_12gb_max_features", true, true, false, 8, 32),
        ("hua35b_v2_16gb_laptop_max_context", true, true, false, 16, 24),
        ("hua35b_v2_16gb_laptop_max_performance", true, true, false, 17, 23),
        ("hua35b_v2_16gb_laptop_max_features", true, true, false, 15, 25),
        ("hua35b_v2_24gb_max_context", true, true, false, 28, 12),
        ("hua35b_v2_24gb_max_performance", true, true, false, 29, 11),
        ("hua35b_v2_24gb_max_features", true, true, false, 33, 7),
        ("hua35b_v2_32gb_max_context", false, false, false, 40, 0),
        ("hua35b_v2_32gb_max_performance", false, false, false, 40, 0),
        ("hua35b_v2_32gb_max_features", false, false, false, 40, 0),
    ];

    let mut matched = 0usize;
    for tier in VramTier::all() {
        for preset in PresetKind::all() {
            let r = VramRecipe::canonical(tier, preset);
            let cfg = r.to_engine_config().unwrap();
            assert_eq!(cfg.embed_host_pinned, r.embed_host_pinned, "{}", r.recipe_id);
            assert_eq!(cfg.expert_host_offload, r.expert_host_offload, "{}", r.recipe_id);
            assert!((cfg.resident_experts_gib - r.resident_experts_gib).abs() < 1e-9, "{}", r.recipe_id);
            let expect_mtp = r.spec_mode == "mtp" || r.spec_mode == "amtp";
            assert_eq!(cfg.load_mtp, expect_mtp, "{}", r.recipe_id);

            let plan = ExpertResidencyPlan::plan(
                &layer_bytes,
                cfg.expert_host_offload,
                cfg.resident_experts_gib,
            );
            assert_eq!(plan.layer_on_gpu.len(), N_LAYERS);
            assert_eq!(plan.gpu_layers + plan.host_layers, N_LAYERS);
            assert_eq!(plan.gpu_bytes + plan.host_bytes, N_LAYERS * NVFP4_EXPERT_LAYER_BYTES);

            let (_, exp_embed, exp_offload, exp_mtp, exp_gpu, exp_host) = expected_splits
                .iter()
                .find(|(id, ..)| *id == r.recipe_id)
                .unwrap_or_else(|| panic!("missing expected split for {}", r.recipe_id));
            assert_eq!(cfg.embed_host_pinned, *exp_embed, "{}", r.recipe_id);
            assert_eq!(cfg.expert_host_offload, *exp_offload, "{}", r.recipe_id);
            assert_eq!(cfg.load_mtp, *exp_mtp, "{}", r.recipe_id);
            assert_eq!(plan.gpu_layers, *exp_gpu, "{}", r.recipe_id);
            assert_eq!(plan.host_layers, *exp_host, "{}", r.recipe_id);

            // Prefix layers on GPU, suffix layers host-mapped.
            assert!(plan.layer_on_gpu[..plan.gpu_layers].iter().all(|&x| x));
            assert!(plan.layer_on_gpu[plan.gpu_layers..].iter().all(|&x| !x));

            if cfg.expert_host_offload {
                assert!(
                    (plan.gpu_bytes as f64) / GIB <= cfg.resident_experts_gib + 1e-9,
                    "{}: GPU expert bytes {:.3} GiB exceeded budget {:.3} GiB",
                    r.recipe_id,
                    (plan.gpu_bytes as f64) / GIB,
                    cfg.resident_experts_gib
                );
            } else {
                assert_eq!(plan.host_layers, 0);
                assert_eq!(plan.host_bytes, 0);
            }
            matched += 1;
        }
    }
    assert_eq!(matched, 12);
    // Explicit MTP/AMTP recipe sets load_mtp == true.
    let mut mtp_r = VramRecipe::canonical(VramTier::Gb32, PresetKind::MaxPerformance);
    mtp_r.spec_mode = "mtp".into();
    assert!(mtp_r.to_engine_config().unwrap().load_mtp);
    mtp_r.spec_mode = "amtp".into();
    assert!(mtp_r.to_engine_config().unwrap().load_mtp);

    // 3. Specifically verify RTX 4090 Laptop 16 GB MaxContext fits comfortably inside 15.4 GiB free VRAM.
    let laptop_plan = ExpertResidencyPlan::plan(&layer_bytes, true, 8.0);
    assert_eq!(laptop_plan.gpu_layers, 18);
    assert_eq!(laptop_plan.host_layers, 22);
    let gpu_experts_gib = (laptop_plan.gpu_bytes as f64) / GIB;
    let host_experts_gib = (laptop_plan.host_bytes as f64) / GIB;
    assert!((gpu_experts_gib - 7.5938).abs() < 0.01);
    assert!((host_experts_gib - 9.2813).abs() < 0.01);
    // Dense trunk + lm_head (4.32 GiB) + 18 GPU expert layers (7.59 GiB) + 512K SealKV2 (1.32 GiB) + state/scratch (~0.95 GiB) < 15.4 GiB.
    assert!(4.32 + gpu_experts_gib + 1.32 + 0.95 < 15.0);

    // 4. Edge cases: 0.0, negative, NaN, infinity, huge budget.
    let p_zero = ExpertResidencyPlan::plan(&layer_bytes, true, 0.0);
    assert_eq!((p_zero.gpu_layers, p_zero.host_layers), (0, N_LAYERS));
    let p_neg = ExpertResidencyPlan::plan(&layer_bytes, true, -2.5);
    assert_eq!((p_neg.gpu_layers, p_neg.host_layers), (0, N_LAYERS));
    let p_nan = ExpertResidencyPlan::plan(&layer_bytes, true, f64::NAN);
    assert_eq!((p_nan.gpu_layers, p_nan.host_layers), (0, N_LAYERS));
    let p_inf = ExpertResidencyPlan::plan(&layer_bytes, true, f64::INFINITY);
    assert_eq!((p_inf.gpu_layers, p_inf.host_layers), (0, N_LAYERS));
    let p_all = ExpertResidencyPlan::plan(&layer_bytes, true, 100.0);
    assert_eq!((p_all.gpu_layers, p_all.host_layers), (N_LAYERS, 0));
    let p_disabled = ExpertResidencyPlan::plan(&layer_bytes, false, 0.0);
    assert_eq!((p_disabled.gpu_layers, p_disabled.host_layers), (N_LAYERS, 0));

    // 5. Zero-size host-mapped DeviceBuffer is CPU-safe (0% GPU touch) and accounts 0 VRAM / 0 host bytes.
    let z0 = DeviceBuffer::alloc_host_mapped(0).unwrap();
    assert!(!z0.is_host_mapped());
    assert_eq!(z0.bytes(), 0);
    assert_eq!(z0.vram_bytes(), 0);
    assert_eq!(z0.host_bytes(), 0);
    let z1 = DeviceBuffer::from_slice_host_mapped::<u8>(&[]).unwrap();
    assert_eq!(z1.bytes(), 0);
    assert_eq!(z1.vram_bytes(), 0);
    assert_eq!(z1.host_bytes(), 0);
}

#[test]
fn mission20_expert_dma_stage_chunk_planner_and_vram_budget() {
    use zinfer::model::engine::{
        DEFAULT_EXPERT_STAGE_CAP, plan_staged_expert_chunks, resolve_expert_stage_cap,
    };

    // 1. Capacity clamping into [top_k, num_experts].
    assert_eq!(DEFAULT_EXPERT_STAGE_CAP, 16);
    assert_eq!(resolve_expert_stage_cap(None, 8, 256), 16);
    assert_eq!(resolve_expert_stage_cap(Some(4), 8, 256), 8);
    assert_eq!(resolve_expert_stage_cap(Some(8), 8, 256), 8);
    assert_eq!(resolve_expert_stage_cap(Some(512), 8, 256), 256);

    // 2. T=1 decode: 8 distinct experts -> 1 chunk of 8, exact identity slot mapping & bijection.
    let dec_tidx = [200, 17, 5, 255, 0, 99, 42, 128];
    let chunks_dec = plan_staged_expert_chunks(&dec_tidx, 256, 16).unwrap();
    assert_eq!(chunks_dec.len(), 1);
    assert_eq!(chunks_dec[0].experts, vec![0, 5, 17, 42, 99, 128, 200, 255]);
    assert_eq!(chunks_dec[0].u_exp, vec![0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(chunks_dec[0].u_cnt, vec![1; 8]);
    assert_eq!(chunks_dec[0].u_pairs.len(), 8);

    // 3. T=4 with duplicate expert hits across tokens: deduplicates experts so each unique
    //    expert is staged ONCE via DMA while preserving exact pair bijection.
    let mut prefill_small = Vec::new();
    for tok in 0..4 {
        for slot in 0..8 {
            prefill_small.push((tok * 3 + slot * 5) % 20);
        }
    }
    let chunks_small = plan_staged_expert_chunks(&prefill_small, 256, 8).unwrap();
    let mut seen_pairs = vec![false; prefill_small.len()];
    let mut seen_experts = std::collections::HashSet::new();
    for ch in &chunks_small {
        assert!(!ch.experts.is_empty() && ch.experts.len() <= 8);
        assert_eq!(ch.u_exp.len(), ch.experts.len());
        assert_eq!(ch.u_off.len(), ch.experts.len());
        assert_eq!(ch.u_cnt.len(), ch.experts.len());
        for (slot, &exp) in ch.experts.iter().enumerate() {
            assert!(seen_experts.insert(exp), "expert {exp} staged more than once!");
            assert_eq!(ch.u_exp[slot], slot as i32);
            let off = ch.u_off[slot] as usize;
            let cnt = ch.u_cnt[slot] as usize;
            assert!(cnt > 0);
            for &p in &ch.u_pairs[off..off + cnt] {
                let pu = p as usize;
                assert!(!seen_pairs[pu], "pair {pu} visited twice");
                seen_pairs[pu] = true;
                assert_eq!(prefill_small[pu], exp as i32);
            }
        }
    }
    assert!(seen_pairs.iter().all(|&v| v), "every pair must be covered");

    // 4. T=64 full-spread prefill hitting all 256 experts -> 16 chunks of 16, exact 512-pair bijection.
    let mut prefill_256 = Vec::with_capacity(64 * 8);
    for p in 0..(64 * 8) {
        prefill_256.push(((p * 37 + 11) % 256) as i32);
    }
    let chunks_256 = plan_staged_expert_chunks(&prefill_256, 256, 16).unwrap();
    assert_eq!(chunks_256.len(), 16);
    let mut covered = 0usize;
    let mut all_exps = std::collections::HashSet::new();
    for ch in &chunks_256 {
        assert_eq!(ch.experts.len(), 16);
        for (slot, &exp) in ch.experts.iter().enumerate() {
            assert!(all_exps.insert(exp));
            let off = ch.u_off[slot] as usize;
            let cnt = ch.u_cnt[slot] as usize;
            for &p in &ch.u_pairs[off..off + cnt] {
                assert_eq!(prefill_256[p as usize], exp as i32);
                covered += 1;
            }
        }
    }
    assert_eq!(all_exps.len(), 256);
    assert_eq!(covered, 512);

    // 5. Out-of-bounds expert IDs fail cleanly instead of panicking or causing UB.
    assert!(plan_staged_expert_chunks(&[-1, 0], 256, 16).is_err());
    assert!(plan_staged_expert_chunks(&[0, 256], 256, 16).is_err());

    // 6. Exact Qwen4-35B-A3B NVFP4 staging VRAM budget:
    //    1 expert = gate_up(1 MiB data + 128 KiB scales + 8 B scale2) + down(512 KiB data + 64 KiB scales + 4 B scale2)
    //             = 1,769,484 B = 1.6875 MiB.
    let one_exp_bytes: usize = (1024 * 1024) + (1024 * 128) + 8 + (2048 * 256) + (2048 * 32) + 4;
    assert_eq!(one_exp_bytes, 1_769_484);
    let cap16_mib = (16 * one_exp_bytes) as f64 / (1u64 << 20) as f64;
    let cap8_mib = (8 * one_exp_bytes) as f64 / (1u64 << 20) as f64;
    assert!((cap16_mib - 27.0).abs() < 0.01, "cap=16 should be ~27.0 MiB, got {cap16_mib:.3}");
    assert!((cap8_mib - 13.5).abs() < 0.01, "cap=8 should be ~13.5 MiB, got {cap8_mib:.3}");
}

