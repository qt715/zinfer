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
    assert_eq!(b.tensor("lm_head.weight").unwrap().dtype, TensorDtype::BF16);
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
    assert_eq!(KvDtype::SealKv3.as_str(), "sealkv3");
    assert_eq!(KvDtype::SealKv2.as_str(), "sealkv2");

    let arch = ArchConfig::hua35b();
    let lp = LoopConfig::hua35b();
    let gib = (1u64 << 30) as f64;
    let mib = (1u64 << 20) as f64;
    // duorate_22gb weights (~16.9 GiB).
    let weights_bytes = (16.9 * gib) as usize;
    let max_ctx = 1_048_576usize;

    for kv in [KvDtype::SealKv3, KvDtype::SealKv2] {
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
        // Exact Q8 idx_pool across 10 trunk layers: 10 * 65536 blocks * 4 pools * 132 B = 346,030,080 B (~0.322 GiB).
        assert_eq!(est.trunk_idx_pool_bytes, 10 * (max_ctx / 16) * 4 * 132);
        assert!((est.trunk_idx_pool_bytes as f64 / gib) < 0.35);
        // Windowed MTP KV (<= 4096 tokens/seq) stays well below 50 MiB even at 1M context.
        assert_eq!(MTP_KV_WINDOW, 4096);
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
        assert!(
            total_gib <= 23.0,
            "{}: expected <= 23.0 GiB @ 1M, got {:.3} GiB",
            kv.as_str(),
            total_gib,
        );
    }
}

#[test]
fn open_external_bundle_if_requested() {
    // CPU-only exporter interoperability check can be enabled by a caller with a real exported bundle.
    if let Some(path) = std::env::var_os("ZINFER_TEST_EXPORTED_BUNDLE") {
        let bundle = Bundle::open(Path::new(&path)).unwrap();
        bundle.validate().unwrap();
    }
}
