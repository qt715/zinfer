mod common;

use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use std::sync::Arc;
use tower::ServiceExt;
use zinfer::model::arch::{HaltMode, SpecMode};
use zinfer::model::clipboard::{
    ClipboardEntry, ClipboardFormat, ClipboardProjector, DEFAULT_CONCEPT_DIM, LATENT_RADIX_TOKEN_BASE, PreparedLatentQuery,
    content_address, decode_slots, encode_slots, inject_clipboard_into_prompt, radix_slot_token_ids, rht_forward_inplace,
    rht_inverse_inplace, sanitize_fts5_query,
};
use zinfer::sampling::SpecialTokenIds;
use zinfer::scheduler::batcher::{BatcherConfig, BatcherHandle};
use zinfer::server::persistence::Store;
use zinfer::server::{self, ServerConfig};
fn det_vec(seed: u64, dim: usize) -> Vec<f32> {
    let mut s = seed ^ 0xA5A5_5A5A_1234_5678;
    let mut out = Vec::with_capacity(dim);
    for _ in 0..dim {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) - 1.0;
        out.push(u);
    }
    let norm = out.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    for x in &mut out {
        *x /= norm;
    }
    out
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-12);
    dot / (na * nb)
}

#[test]
fn q4rht_roundtrip_fidelity_and_zero_ifwht_inner_product_parity() {
    let dim = DEFAULT_CONCEPT_DIM;
    // Include an adversarial spiky outlier vector to verify RHT spreads energy cleanly.
    let mut v0 = det_vec(1, dim);
    v0[7] = 12.0;
    let n0 = v0.iter().map(|x| x * x).sum::<f32>().sqrt();
    for x in &mut v0 {
        *x /= n0;
    }
    let v1 = det_vec(2, dim);
    let mut flat = Vec::with_capacity(dim * 2);
    flat.extend_from_slice(&v0);
    flat.extend_from_slice(&v1);

    // Exact orthogonality of RHT
    let mut r = v0.clone();
    rht_forward_inplace(&mut r);
    rht_inverse_inplace(&mut r);
    assert!(cosine(&v0, &r) > 0.999_999);

    let encoded = encode_slots(&flat, dim, ClipboardFormat::Q4rht).unwrap();
    assert_eq!(encoded.len(), 2 * 272);

    let decoded = decode_slots(&encoded, dim, 2, ClipboardFormat::Q4rht).unwrap();
    let c0 = cosine(&v0, &decoded[..dim]);
    let c1 = cosine(&v1, &decoded[dim..]);
    assert!(c0 > 0.990, "spiky outlier Q4+RHT cosine too low: {c0}");
    assert!(c1 > 0.992, "dense vector Q4+RHT cosine too low: {c1}");

    // Zero-iFWHT RHT-domain dot product must match decoded-space dot product within f32 rounding.
    let q = det_vec(99, dim);
    let pq = PreparedLatentQuery::new(&q).unwrap();
    let fast_max = pq.max_cosine(&encoded, dim, 2, ClipboardFormat::Q4rht).unwrap();
    let slow_max = (q.iter().zip(&decoded[..dim]).map(|(a, b)| a * b).sum::<f32>())
        .max(q.iter().zip(&decoded[dim..]).map(|(a, b)| a * b).sum::<f32>());
    assert!((fast_max - slow_max).abs() < 1e-4, "RHT-domain fast dot {fast_max} != decoded dot {slow_max}");
}

#[test]
fn int8_and_bf16_formats_and_radix_keys_are_deterministic_and_disjoint() {
    let dim = 512;
    let v = det_vec(42, dim);
    for (fmt, expected_bytes, min_cos) in [
        (ClipboardFormat::Q4rht, 272, 0.992),
        (ClipboardFormat::Int8, 514, 0.9998),
        (ClipboardFormat::Bf16, 1024, 0.9999),
    ] {
        let enc = encode_slots(&v, dim, fmt).unwrap();
        assert_eq!(enc.len(), expected_bytes);
        let dec = decode_slots(&enc, dim, 1, fmt).unwrap();
        let c = cosine(&v, &dec);
        assert!(c >= min_cos, "{fmt:?} cosine {c} < {min_cos}");
        let id1 = content_address("hua35b-c512-s1", fmt, dim, 1, &enc);
        let id2 = content_address("hua35b-c512-s1", fmt, dim, 1, &enc);
        let id_other_space = content_address("hua35b-c512-s2", fmt, dim, 1, &enc);
        assert_eq!(id1, id2);
        assert_ne!(id1, id_other_space);
        assert!(id1.starts_with("lc_") && id1.len() == 27);

        let slots = radix_slot_token_ids("hua35b-c512-s1", &id1, 4);
        assert_eq!(slots.len(), 4);
        for &tid in &slots {
            assert!(tid >= LATENT_RADIX_TOKEN_BASE, "synthetic slot token {tid:#x} overlaps vocab");
        }
        // Exact byte-for-byte parity against `hua35b/scripts/hua35b_b2/latent_clipboard_codec.py`.
        let (py_id, py_r0, py_r1) = match fmt {
            ClipboardFormat::Q4rht => ("lc_45f89bb9f7a4b36723371254", 0x8c63_1f96_u32, 0xdb74_1508_u32),
            ClipboardFormat::Int8 => ("lc_f045ffe9a4e0679c471b1f33", 0xebb3_01a0_u32, 0xe760_eee0_u32),
            ClipboardFormat::Bf16 => ("lc_faa69d1ff1f12165d5e28cad", 0xec67_930f_u32, 0x9fd3_c2ca_u32),
        };
        assert_eq!(id1, py_id, "Rust/Python byte parity mismatch for {fmt:?}");
        assert_eq!(slots[0], py_r0);
        assert_eq!(slots[1], py_r1);
    }
}

#[test]
fn hybrid_bm25_and_latent_cosine_search_combines_exact_symbols_and_semantic_state() {
    let store = Store::in_memory().unwrap();
    let dim = 512;
    let v_radix = det_vec(100, dim);
    let v_gdn = det_vec(200, dim);
    let v_sealkv = det_vec(300, dim);

    let add = |session: &str, vec: &[f32], gloss: &str, tags: &[&str], symbols: &[&str]| {
        let data = encode_slots(vec, dim, ClipboardFormat::Q4rht).unwrap();
        let id = content_address("hua35b-c512-s1", ClipboardFormat::Q4rht, dim, 1, &data);
        let e = ClipboardEntry::new(
            id.clone(),
            session.into(),
            "hua35b-c512-s1".into(),
            ClipboardFormat::Q4rht,
            dim,
            1,
            data,
            gloss.into(),
            tags.iter().map(|s| (*s).into()).collect(),
            symbols.iter().map(|s| (*s).into()).collect(),
            0.0,
        );
        store.put_clipboard(&e).unwrap();
        id
    };

    let id_radix = add(
        "sess_a",
        &v_radix,
        "Verified radix prefix block key hashing avoids float ULP drift",
        &["prefix-cache", "performance"],
        &["src/scheduler/radix.rs", "RecurrentCheckpointStore", "ZF_KV_BLOCK"],
    );
    let id_gdn = add(
        "sess_a",
        &v_gdn,
        "Register-resident Gated DeltaNet recurrent prefix restore for MTP-3",
        &["deltanet", "mtp"],
        &["csrc/zinfer_deltanet.cu", "restore_prefix"],
    );
    let id_sealkv = add(
        "sess_b",
        &v_sealkv,
        "SealKV BMS-16 FWHT 3-bit Lloyd-Max compression fits 1M context in 22.4 GiB",
        &["sealkv3", "vram"],
        &["csrc/zinfer_attn_qsa.cu", "sealkv3"],
    );

    // 1. Pure BM25 exact code symbol/path query (even with punctuation)
    assert!(sanitize_fts5_query("src/scheduler/radix.rs \"E0382\" --halt-mode").is_some());
    let bm25_hits = store
        .search_clipboard_hybrid(Some("src/scheduler/radix.rs RecurrentCheckpointStore"), None, Some("hua35b-c512-s1"), None, 5, 1.0, 1.0, false)
        .unwrap();
    assert_eq!(bm25_hits[0].id, id_radix);
    assert!(bm25_hits[0].bm25_score.unwrap() > 0.0);
    assert!(bm25_hits[0].latent_cosine.is_none());

    // 2. Pure Latent Cosine query (no text!)
    let mut noisy_gdn = v_gdn.clone();
    noisy_gdn[0] += 0.05;
    let lat_hits = store
        .search_clipboard_hybrid(None, Some(&noisy_gdn), Some("hua35b-c512-s1"), None, 5, 1.0, 1.0, true)
        .unwrap();
    assert_eq!(lat_hits[0].id, id_gdn);
    assert!(lat_hits[0].latent_cosine.unwrap() > 0.98);
    assert!(lat_hits[0].data.is_some());

    // 3. Hybrid BM25 + Latent Cosine fusion + session scoping
    let hyb_hits = store
        .search_clipboard_hybrid(
            Some("SealKV csrc/zinfer_attn_qsa.cu"),
            Some(&v_sealkv),
            Some("hua35b-c512-s1"),
            Some("sess_b"),
            5,
            1.0,
            1.0,
            false,
        )
        .unwrap();
    assert_eq!(hyb_hits.len(), 1);
    assert_eq!(hyb_hits[0].id, id_sealkv);
    assert!(hyb_hits[0].bm25_score.unwrap() > 0.0);
    assert!(hyb_hits[0].latent_cosine.unwrap() > 0.99);
}

#[tokio::test]
async fn http_clipboard_put_get_list_and_hybrid_search_end_to_end() {
    let tok = common::tokenizer();
    let im_end = tok.token_to_id("<|im_end|>").unwrap();
    let (runner, _log) = common::MockRunner::new(&common::encode("ok"), im_end, 256, 4);
    let specials = SpecialTokenIds::from_tokenizer(&tok);
    let stops = server::stop_token_ids(&tok, 248_044);
    let batcher = BatcherHandle::spawn(
        move || Ok(runner),
        BatcherConfig { prefill_chunk: 128, seed: Some(1) },
        tok.clone(),
        specials,
        stops,
        None,
    )
    .unwrap();
    let cfg = ServerConfig {
        model_name: "hua-35b".into(),
        max_ctx: 4096,
        default_loops: 1,
        max_loops: 3,
        default_halt: HaltMode::Off,
        default_spec: SpecMode::Off,
        tau_p1: zinfer::model::workspace::TAU_P1,
        tau_p2: zinfer::model::workspace::TAU_P2,
        allow_local_media: false,
        ..ServerConfig::default()
    };
    let store = Arc::new(Store::in_memory().unwrap());
    let st = server::app_state(cfg, batcher, tok, None, Some(store), None, None, 248_044);

    let call = |method: &'static str, uri: String, body: Option<Value>| {
        let st = st.clone();
        async move {
            let req = Request::builder().method(method).uri(uri).header("content-type", "application/json");
            let req = req.body(body.map_or_else(Body::empty, |b| Body::from(b.to_string()))).unwrap();
            let resp = server::router(st).oneshot(req).await.unwrap();
            let status = resp.status();
            let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            (status, serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null))
        }
    };

    let v1 = det_vec(777, DEFAULT_CONCEPT_DIM);
    let v2 = det_vec(888, DEFAULT_CONCEPT_DIM);
    let (s, put_res) = call(
        "POST",
        "/v1/clipboard".into(),
        Some(json!({
            "space_id": "hua35b-c512-s1",
            "session_id": "turn-42",
            "fmt": "q4rht",
            "vectors": [v1, v2],
            "gloss": "Hybrid BM25 + Q4+RHT latent clipboard eliminates float ULP radix misses",
            "tags": ["clipboard", "bm25", "q4rht"],
            "symbols": ["src/model/clipboard.rs", "PreparedLatentQuery"],
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "put_clipboard failed: {put_res}");
    assert_eq!(put_res["ok"], true);
    assert_eq!(put_res["bytes"], 2 * 272);
    let id = put_res["id"].as_str().unwrap().to_string();
    assert_eq!(put_res["radix_slot_ids"].as_array().unwrap().len(), 2);

    let (s, get_res) = call("GET", format!("/v1/clipboard/{id}?include_data=false"), None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(get_res["blob"]["id"], id);
    assert!(get_res["blob"].get("data").is_none());

    let (s, search_res) = call(
        "POST",
        "/v1/clipboard/search".into(),
        Some(json!({
            "query": "PreparedLatentQuery src/model/clipboard.rs",
            "query_vector": det_vec(777, DEFAULT_CONCEPT_DIM),
            "space_id": "hua35b-c512-s1",
            "top_k": 4,
            "include_data": true,
        })),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "search_clipboard failed: {search_res}");
    assert_eq!(search_res["count"], 1);
    assert_eq!(search_res["hits"][0]["id"], id);
    assert!(search_res["hits"][0]["bm25_score"].as_f64().unwrap() > 0.0);
    assert!(search_res["hits"][0]["latent_cosine"].as_f64().unwrap() > 0.99);
    assert!(search_res["hits"][0]["data"].as_str().is_some());
}

#[tokio::test]
async fn clipboard_projector_injection_preserves_rms_and_hits_radix_cache_on_reuse() {
    let (dc, dm, d_model) = (64usize, 32usize, 128usize);
    let w_gate: Vec<f32> = (0..dm * dc).map(|i| (((i * 17) % 29) as f32 - 14.0) * 0.02).collect();
    let w_up: Vec<f32> = (0..dm * dc).map(|i| (((i * 13) % 23) as f32 - 11.0) * 0.02).collect();
    let w_down: Vec<f32> = (0..d_model * dm).map(|i| (((i * 19) % 31) as f32 - 15.0) * 0.02).collect();
    let proj = Arc::new(ClipboardProjector::from_weights("hua35b-c64-test", dc, dm, d_model, 0.0125, w_gate, w_up, w_down).unwrap());

    // 1. Direct projection RMS check + space_id mismatch isolation
    let mut slots_a = Vec::new();
    for k in 0..8 {
        slots_a.extend_from_slice(&det_vec(1000 + k, dc));
    }
    let data_a = encode_slots(&slots_a, dc, ClipboardFormat::Q4rht).unwrap();
    let id_a = content_address("hua35b-c64-test", ClipboardFormat::Q4rht, dc, 8, &data_a);
    let entry_a = ClipboardEntry::new(
        id_a.clone(),
        "s1".into(),
        "hua35b-c64-test".into(),
        ClipboardFormat::Q4rht,
        dc,
        8,
        data_a,
        "slot A".into(),
        vec![],
        vec![],
        0.0,
    );
    let mut entry_stale = entry_a.clone();
    entry_stale.space_id = "hua35b-c64-OLD".into();

    let (ids_inj, mm_opt, n_inj) = inject_clipboard_into_prompt(&[1, 2, 3, 4], None, &[entry_a.clone(), entry_stale], &proj, 4).unwrap();
    assert_eq!(n_inj, 8, "stale space_id entry must be safely skipped");
    assert_eq!(ids_inj.len(), 12);
    let mm = mm_opt.unwrap();
    assert_eq!(mm.rope_delta, 0, "clipboard injection must preserve rope_delta=0 for MTP-3 & CUDA graphs");
    assert_eq!(mm.spans.len(), 1);
    assert_eq!(mm.spans[0].len, 8);
    let rms = (mm.embeds_bf16[..d_model]
        .iter()
        .map(|&b| f64::from(half::bf16::from_bits(b).to_f32()).powi(2))
        .sum::<f64>()
        / d_model as f64)
        .sqrt();
    assert!((rms - 0.0125).abs() < 0.001, "projected BF16 RMS {rms} drifted from target 0.0125");
    assert!(mm.cache_key_ids.as_ref().unwrap()[4..12].iter().all(|&k| k >= LATENT_RADIX_TOKEN_BASE));

    // 2. End-to-end /v1/chat/completions with clipboard_refs hits Radix cache on repeat turn
    let tok = common::tokenizer();
    let im_end = tok.token_to_id("<|im_end|>").unwrap();
    let (runner, _log) = common::MockRunner::new(&common::encode("done"), im_end, 512, 4);
    let specials = SpecialTokenIds::from_tokenizer(&tok);
    let stops = server::stop_token_ids(&tok, 248_044);
    let batcher = BatcherHandle::spawn(
        move || Ok(runner),
        BatcherConfig { prefill_chunk: 128, seed: Some(2) },
        tok.clone(),
        specials,
        stops,
        None,
    )
    .unwrap();
    let cfg = ServerConfig {
        model_name: "hua-35b".into(),
        max_ctx: 4096,
        default_loops: 1,
        max_loops: 3,
        default_halt: HaltMode::Off,
        default_spec: SpecMode::Off,
        tau_p1: zinfer::model::workspace::TAU_P1,
        tau_p2: zinfer::model::workspace::TAU_P2,
        allow_local_media: false,
        ..ServerConfig::default()
    };
    let store = Arc::new(Store::in_memory().unwrap());
    store.put_clipboard(&entry_a).unwrap();
    let st = server::app_state_with_clipboard(cfg, batcher, tok, None, Some(store), None, None, Some(proj), 248_044);

    let chat_req = |body: Value| {
        let st = st.clone();
        async move {
            let req = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let resp = server::router(st).oneshot(req).await.unwrap();
            let status = resp.status();
            let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            (status, serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null))
        }
    };

    let prompt_body = json!({
        "model": "hua-35b",
        "messages": [{"role": "user", "content": "Continue debugging the radix cache slot key lookup using prior latent clipboard state."}],
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": false},
        "extra_body": {"clipboard_refs": [id_a], "clipboard_space_id": "hua35b-c64-test"},
    });
    let (s1, r1) = chat_req(prompt_body.clone()).await;
    assert_eq!(s1, StatusCode::OK, "turn 1 failed: {r1}");
    let cached1 = r1["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    let ptoks1 = r1["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(cached1, 0);
    assert!(ptoks1 >= 24, "expected prompt + 8 clipboard slots, got {ptoks1}");
    let (s2, r2) = chat_req(prompt_body).await;
    assert_eq!(s2, StatusCode::OK, "turn 2 failed: {r2}");
    let cached2 = r2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(cached2 >= 16, "expected Radix prefix-cache hit across clipboard slots on turn 2, got cached_tokens={cached2}");

    // 3. Single-call BM25 auto-retrieval (`clipboard_query`) resolves `entry_a` and hits the EXACT same Radix cache!
    let bm25_body = json!({
        "model": "hua-35b",
        "messages": [{"role": "user", "content": "Continue debugging the radix cache slot key lookup using prior latent clipboard state."}],
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": false},
        "extra_body": {"clipboard_query": "slot A", "clipboard_top_k": 2},
    });
    let (s3, r3) = chat_req(bm25_body).await;
    assert_eq!(s3, StatusCode::OK, "turn 3 BM25 auto-inject failed: {r3}");
    assert_eq!(r3["usage"]["prompt_tokens"].as_u64().unwrap(), ptoks1);
    assert!(r3["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap() >= 16);
}

#[tokio::test]
async fn portable_zlc1_latent_scratchpad_roundtrip_and_multiturn_api() {
    use zinfer::model::clipboard::{LatentScratchpadWire, SCRATCHPAD_WIRE_VERSION};

    // 1. Portable ZLC1 Q4+RHT wire codec round-trip (dim=512, 4 slots = 1,088 B raw, cosine > 0.992).
    let (dim, n_slots) = (512usize, 4usize);
    let mut vecs = Vec::with_capacity(n_slots * dim);
    for s in 0..n_slots {
        let v = det_vec(0x51a7_c412_u64 + s as u64, dim);
        vecs.extend_from_slice(&v);
    }
    let (wire, entry) = LatentScratchpadWire::from_vectors(
        "hua35b-c512-s1",
        &vecs,
        dim,
        ClipboardFormat::Q4rht,
        Some(vec!["step 1: verify radix key".into()]),
    )
    .unwrap();
    assert_eq!(wire.version, SCRATCHPAD_WIRE_VERSION);
    assert_eq!(wire.encoding, "zlc1_q4_rht_b64");
    assert_eq!(wire.dim, 512);
    assert_eq!(wire.slots_exported, 4);
    assert_eq!(wire.handles, vec![entry.id.clone()]);
    assert_eq!(entry.data.len(), 4 * 272);

    // Handle-hit path vs stateless base64 fallback MUST yield bit-identical IDs & Radix prefix keys!
    let (hit_entries, used_hit) = wire.resolve_entries("hua35b-c512-s1", |cid| {
        (cid == entry.id).then(|| entry.clone())
    })
    .unwrap();
    assert!(used_hit);
    let (fb_entries, used_hit_fb) = wire.resolve_entries("hua35b-c512-s1", |_| None).unwrap();
    assert!(!used_hit_fb);
    assert_eq!(hit_entries[0].id, fb_entries[0].id);
    assert_eq!(hit_entries[0].radix_slot_ids(), fb_entries[0].radix_slot_ids());

    let decoded = decode_slots(&fb_entries[0].data, dim, n_slots, ClipboardFormat::Q4rht).unwrap();
    for s in 0..n_slots {
        let c = cosine(&vecs[s * dim..(s + 1) * dim], &decoded[s * dim..(s + 1) * dim]);
        assert!(c > 0.992, "slot {s} cosine {c} < 0.992");
    }

    // 2. End-to-end /v1/chat/completions multi-turn replay (stateless fallback -> export -> local handle Radix hit).
    let (d_c, d_mid, d_model) = (64usize, 128usize, 256usize);
    let mut ps = 0x2233_4455_u64;
    let mut mk = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                ps = ps.wrapping_mul(6364136223846793005).wrapping_add(1);
                (((ps >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * 0.05
            })
            .collect()
    };
    let proj = ClipboardProjector::from_weights(
        "hua35b-c64-p2",
        d_c,
        d_mid,
        d_model,
        0.0125,
        mk(d_mid * d_c),
        mk(d_mid * d_c),
        mk(d_model * d_mid),
    )
    .unwrap();
    let mut sp_vecs = Vec::with_capacity(8 * d_c);
    for s in 0..8 {
        sp_vecs.extend_from_slice(&det_vec(0x9988_7766_u64 + s as u64, d_c));
    }
    let (mut sp_wire, _sp_entry) =
        LatentScratchpadWire::from_vectors("hua35b-c64-p2", &sp_vecs, d_c, ClipboardFormat::Q4rht, None).unwrap();
    // Simulate cross-replica miss by giving an unknown handle while carrying portable base64 embeddings.
    let canonical_id = sp_wire.handles[0].clone();
    sp_wire.handles = vec!["lc_000000000000000000000000".into()];

    let tok = common::tokenizer();
    let im_end = tok.token_to_id("<|im_end|>").unwrap();
    let (runner, _log) = common::MockRunner::new(&common::encode("42"), im_end, 512, 4);
    let specials = SpecialTokenIds::from_tokenizer(&tok);
    let stops = server::stop_token_ids(&tok, 248_044);
    let batcher = BatcherHandle::spawn(
        move || Ok(runner),
        BatcherConfig { prefill_chunk: 128, seed: Some(7) },
        tok.clone(),
        specials,
        stops,
        None,
    )
    .unwrap();
    let cfg = ServerConfig {
        model_name: "hua-35b".into(),
        max_ctx: 4096,
        default_loops: 1,
        max_loops: 3,
        default_halt: HaltMode::Off,
        default_spec: SpecMode::Off,
        tau_p1: zinfer::model::workspace::TAU_P1,
        tau_p2: zinfer::model::workspace::TAU_P2,
        allow_local_media: false,
        ..ServerConfig::default()
    };
    let store = Arc::new(Store::in_memory().unwrap());
    let st = server::app_state_with_clipboard(cfg, batcher, tok, None, Some(store.clone()), None, None, Some(Arc::new(proj)), 248_044);

    let post_chat = |body: Value| {
        let st = st.clone();
        async move {
            let req = Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let resp = server::router(st).oneshot(req).await.unwrap();
            let status = resp.status();
            let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
            (status, serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null))
        }
    };

    // Turn 1: stateless base64 fallback resolves the 8 slots, persists them under canonical content address,
    // injects into prompt, and exports portable `message.latent_scratchpad` + P2 usage telemetry.
    let turn1 = json!({
        "model": "hua-35b",
        "messages": [
            {"role": "user", "content": "Solve multi-turn task via latent scratchpad."},
            {"role": "assistant", "content": "Step 1.", "latent_scratchpad": sp_wire},
            {"role": "user", "content": "Finalize answer."}
        ],
        "temperature": 1.0,
        "chat_template_kwargs": {"enable_thinking": false},
        "extra_body": {"export_latent_scratchpad": true}
    });
    let (s1, r1) = post_chat(turn1).await;
    assert_eq!(s1, StatusCode::OK, "turn 1 failed: {r1}");
    let exported = &r1["choices"][0]["message"]["latent_scratchpad"];
    assert_eq!(exported["version"], SCRATCHPAD_WIRE_VERSION);
    assert_eq!(exported["encoding"], "zlc1_q4_rht_b64");
    assert_eq!(exported["slots_exported"], 8);
    assert_eq!(exported["handles"][0], canonical_id);
    assert_eq!(r1["usage"]["think_tokens"], 0);
    assert_eq!(r1["usage"]["latent_scratchpad_slots_exported"], 8);
    assert_eq!(r1["usage"]["latent_embedding_slots_used"], 16);
    assert!(store.get_clipboard(&canonical_id).unwrap().is_some(), "stateless fallback must warm local store");
    let ptoks1 = r1["usage"]["prompt_tokens"].as_u64().unwrap();

    // Turn 2: replay the exact exported `latent_scratchpad` handle (local store hit!) -> Radix prefix cache hit!
    let turn2 = json!({
        "model": "hua-35b",
        "messages": [
            {"role": "user", "content": "Solve multi-turn task via latent scratchpad."},
            {"role": "assistant", "content": "Step 1.", "latent_scratchpad": exported},
            {"role": "user", "content": "Finalize answer."}
        ],
        "temperature": 1.0,
        "chat_template_kwargs": {"enable_thinking": false}
    });
    let (s2, r2) = post_chat(turn2).await;
    assert_eq!(s2, StatusCode::OK, "turn 2 failed: {r2}");
    assert_eq!(r2["usage"]["prompt_tokens"].as_u64().unwrap(), ptoks1);
    assert_eq!(r2["usage"]["think_tokens"], 0);
    assert_eq!(r2["usage"]["latent_embedding_slots_used"], 8);
    assert_eq!(r2["usage"]["latent_scratchpad_slots_exported"], 0);
    let cached2 = r2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    assert!(cached2 >= 32, "expected Radix KV prefix hit across replayed latent_scratchpad, got {cached2}");

    // Turn 3: invalid latent_scratchpad version -> clean 422.
    let bad = json!({
        "model": "hua-35b",
        "messages": [
            {"role": "assistant", "content": "x", "latent_scratchpad": {"version": "bad_v99", "dim": 64, "slots_exported": 1}}
        ]
    });
    let (s3, _) = post_chat(bad).await;
    assert_eq!(s3, StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn mission11b_hyperspherical_zlc1_notepad_lite_halt_probe_and_p2_pure_latent_api() {
    use zinfer::model::clipboard::{
        LatentClipboardNotepad, LatentScratchpadWire, P2_RMS_NORM_EPS, P2_TARGET_EMB_RMS,
        SCRATCHPAD_WIRE_VERSION, l2_normalize_sphere, rms_radius_match,
    };
    use zinfer::model::loopres::{HaltProbeKind, LiTeHaltProbe};

    // 1. Hyperspherical S^{d-1} L2-unit normalization + RMSNorm radius matching (target_emb_rms = 0.0125).
    let raw_v: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.13).sin() * 3.7).collect();
    let u = l2_normalize_sphere(&raw_v).unwrap();
    let u_norm = u.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>().sqrt();
    assert!((u_norm - 1.0).abs() < 1e-6, "S^{{d-1}} unit norm violated: {u_norm}");

    let emb_matched = rms_radius_match(&raw_v, P2_TARGET_EMB_RMS, P2_RMS_NORM_EPS).unwrap();
    let rms = (emb_matched.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / emb_matched.len() as f64).sqrt();
    assert!(
        (rms - f64::from(P2_TARGET_EMB_RMS)).abs() < 1e-5,
        "RMSNorm radius mismatch: got {rms}, expected {P2_TARGET_EMB_RMS}"
    );

    // 2. Bounded `LatentClipboardNotepad` (W=4, d=512, 272 B/slot): push_thought overflow -> ZLC1 export,
    //    conclude_subplan, zero-iFWHT RHT-domain Self-RAG recall, and portable wire export.
    let mut pad = LatentClipboardNotepad::new(512, 4, "hua35b-c512-s1").unwrap();
    let mut planted = vec![0.0_f32; 512];
    for (i, v) in planted.iter_mut().enumerate() {
        *v = if i % 2 == 0 { 1.0 } else { -0.5 };
    }
    let planted_u = l2_normalize_sphere(&planted).unwrap();

    assert!(pad.push_thought(&planted_u, "plan_root", &["p2"]).unwrap().is_none());
    for step in 1..4usize {
        let v: Vec<f32> = (0..512).map(|i| (((i * 19 + step * 37) % 101) as f32 - 50.0) * 0.05).collect();
        assert!(pad.push_thought(&v, &format!("step_{step}"), &[]).unwrap().is_none());
    }
    assert_eq!(pad.working_slots().len(), 4);
    // 5th push triggers bounded overflow flush (W-1 = 3 slots -> 3 * 272 = 816 B ZLC1 blob, keeps 1 anchor).
    let v5: Vec<f32> = (0..512).map(|i| (((i * 23 + 7) % 89) as f32 - 44.0) * 0.05).collect();
    let flushed = pad.push_thought(&v5, "step_4", &["overflow"]).unwrap().expect("expected overflow export");
    assert_eq!(flushed.n_slots, 3);
    assert_eq!(flushed.data.len(), 3 * 272);
    assert!(pad.working_slots().len() <= 4);
    // Anchor slot at index 0 must lie on S^{d-1}.
    let anchor_norm = pad.working_slots()[0]
        .iter()
        .map(|&x| f64::from(x) * f64::from(x))
        .sum::<f64>()
        .sqrt();
    assert!((anchor_norm - 1.0).abs() < 1e-5);

    // Conclude subplan -> exports remaining working slots & retains 1 anchor.
    let sub = pad.conclude_subplan("subplan_done", &["subplan"]).unwrap().expect("expected subplan export");
    assert_eq!(sub.data.len(), sub.n_slots * 272);
    assert_eq!(pad.working_slots().len(), 1);

    // Zero-iFWHT RHT Self-RAG query recovers the planted thought with >0.99 cosine.
    let hits = pad.self_rag_retrieve(&planted_u, 2, 0.50, true).unwrap();
    assert!(!hits.is_empty(), "expected RHT Self-RAG hit for planted thought");
    assert_eq!(hits[0].blob_id, flushed.id);
    assert!(hits[0].cosine > 0.99, "expected >0.99 RHT cosine, got {}", hits[0].cosine);
    assert!(hits[0].decoded_slot_cosine > 0.99);
    assert_eq!(pad.stats().retrievals_count, 1);

    let wire = pad.export_wire(None).unwrap();
    assert_eq!(wire.version, SCRATCHPAD_WIRE_VERSION);
    assert_eq!(wire.dim, 512);
    assert!(!wire.latent_scratchpad_embeddings.is_empty());

    // 3. `LiTe` linear halt probe (`arXiv:2612.12575`) exact dot-product check on 512-dim concept state.
    assert_eq!(HaltProbeKind::parse("lite"), Some(HaltProbeKind::Lite));
    let lite = LiTeHaltProbe::from_weights(planted_u.clone(), -0.5, 0.60, false).unwrap();
    let (should_halt, p_halt) = lite.should_halt(&planted_u, None).unwrap();
    assert!(should_halt, "aligned concept state must trigger LiTe halt (p={p_halt})");
    assert!((p_halt - 1.0 / (1.0 + (-0.5_f32).exp())).abs() < 1e-5);

    // 4. P2 pure-latent HTTP API contract (`latent_scratchpad_mode: "pure"` -> thinking_tokens == 0,
    //    think_tokens == 0, and top-level `latent_scratchpad_embeddings` base64 exported on message).
    let (d_c, d_mid, d_model) = (64usize, 32usize, 128usize);
    let sp_vecs: Vec<f32> = (0..4 * d_c).map(|i| (((i * 29 + 3) % 97) as f32 - 48.0) * 0.02).collect();
    let (sp_wire, _) =
        LatentScratchpadWire::from_vectors("hua35b-c64-p2-pure", &sp_vecs, d_c, ClipboardFormat::Q4rht, None).unwrap();
    let proj = ClipboardProjector::from_weights(
        "hua35b-c64-p2-pure",
        d_c,
        d_mid,
        d_model,
        P2_TARGET_EMB_RMS,
        vec![0.02; d_mid * d_c],
        vec![0.02; d_mid * d_c],
        vec![0.02; d_model * d_mid],
    )
    .unwrap();
    let tok = common::tokenizer();
    let im_end = tok.token_to_id("<|im_end|>").unwrap();
    let (runner, _log) = common::MockRunner::new(&common::encode("42"), im_end, 512, 4);
    let specials = SpecialTokenIds::from_tokenizer(&tok);
    let stops = server::stop_token_ids(&tok, 248_044);
    let batcher = BatcherHandle::spawn(
        move || Ok(runner),
        BatcherConfig { prefill_chunk: 128, seed: Some(7) },
        tok.clone(),
        specials,
        stops,
        None,
    )
    .unwrap();
    let cfg = ServerConfig {
        model_name: "hua-35b".into(),
        max_ctx: 4096,
        default_loops: 1,
        max_loops: 3,
        default_halt: HaltMode::Off,
        default_spec: SpecMode::Off,
        tau_p1: zinfer::model::workspace::TAU_P1,
        tau_p2: zinfer::model::workspace::TAU_P2,
        allow_local_media: false,
        ..ServerConfig::default()
    };
    let store = Arc::new(Store::in_memory().unwrap());
    let st = server::app_state_with_clipboard(cfg, batcher, tok, None, Some(store), None, None, Some(Arc::new(proj)), 248_044);

    let body = json!({
        "model": "hua-35b",
        "messages": [
            {"role": "user", "content": "Compute directly in P2 pure-latent mode."},
            {"role": "assistant", "content": "Done.", "latent_scratchpad": sp_wire},
            {"role": "user", "content": "Final result."}
        ],
        "temperature": 1.0,
        "extra_body": {
            "latent_scratchpad_mode": "pure",
            "export_latent_scratchpad": true
        }
    });
    let req = Request::builder()
        .method("POST")
        .uri("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = server::router(st).oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
    let v: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(v["usage"]["thinking_tokens"], 0, "P2 pure-latent mode must emit thinking_tokens == 0");
    assert_eq!(v["usage"]["think_tokens"], 0);
    let msg = &v["choices"][0]["message"];
    assert_eq!(
        msg["latent_scratchpad_embeddings"],
        msg["latent_scratchpad"]["latent_scratchpad_embeddings"],
        "message.latent_scratchpad_embeddings must match ZLC1 wire base64"
    );
    assert!(!msg["latent_scratchpad_embeddings"].as_str().unwrap().is_empty());
    assert!(msg.get("reasoning_content").is_none(), "P2 pure-latent mode must not emit <think> reasoning_content");
}

#[test]
fn mission42_memtrace_memguard_backcompat_validation_and_dual_isolation() {
    use std::collections::HashSet;
    use zinfer::model::clipboard::{
        ClipboardBlob, ClipboardProvenance, LatentClipboardNotepad, MemGuardQueryOptions,
        memguard_score_failure_guard, memguard_score_positive,
    };

    // 1. 100% backwards-compatible JSON deserialization for legacy ZLC1 blobs (missing all 8 new fields),
    //    plus integer or string `repo_state_hash` tolerance matching Python `latent_tree_jepa.py`.
    let legacy_json = json!({
        "v": 1,
        "id": "legacy_blob_001",
        "session_id": "sess_legacy",
        "space_id": "hua35b-c512-s1",
        "fmt": "q4rht",
        "dim": 512,
        "n_slots": 1,
        "gloss": "Legacy ZLC1 entry without MemTrace/MemGuard metadata",
        "tags": ["legacy"],
        "symbols": ["src/model/clipboard.rs"],
        "radix_slot_ids": [0x8000_0001u32],
        "created_at": 100.0
    });
    let parsed_legacy: ClipboardBlob = serde_json::from_value(legacy_json).unwrap();
    assert!(parsed_legacy.repo_state_hash.is_none());
    assert!(parsed_legacy.entity_keys.is_empty());
    assert!(parsed_legacy.superseded_by.is_none());
    assert_eq!(parsed_legacy.verifier_reward, 0.0);
    assert_eq!(parsed_legacy.verifier_confidence, 1.0);
    assert_eq!(parsed_legacy.verifier_label, 0);
    assert_eq!(parsed_legacy.verified_step, 0);
    assert_eq!(parsed_legacy.reuse_wins, 0);

    let int_hash_json = json!({
        "v": 1,
        "id": "blob_int_hash",
        "session_id": "s1",
        "space_id": "hua35b-c512-s1",
        "fmt": "q4rht",
        "dim": 512,
        "n_slots": 1,
        "gloss": "Integer repo_state_hash",
        "tags": [],
        "symbols": [],
        "radix_slot_ids": [0x8000_0002u32],
        "created_at": 101.0,
        "repo_state_hash": 987654321u64,
        "entity_keys": ["src/model/clipboard.rs"],
        "verifier_reward": 0.9,
        "verifier_confidence": 0.95,
        "verifier_label": 1,
        "verified_step": 12,
        "reuse_wins": 3
    });
    let parsed_int: ClipboardBlob = serde_json::from_value(int_hash_json).unwrap();
    assert_eq!(parsed_int.repo_state_hash.as_deref(), Some("987654321"));
    assert_eq!(parsed_int.verifier_label, 1);
    assert_eq!(parsed_int.reuse_wins, 3);

    // 2. MemTrace validated restoration (`applies <=> aligned AND NOT superseded`) + MemGuard S^+/S^- formulas.
    let dim = 64usize;
    let v_pos_win = det_vec(4201, dim);
    let v_pos_stale = det_vec(4202, dim);
    let v_pos_superseded = det_vec(4203, dim);
    let v_guard_fail = det_vec(4204, dim);
    let v_legacy = det_vec(4205, dim);

    let mut notepad = LatentClipboardNotepad::new(dim, 3, "hua35b-c64-m42").unwrap();

    // Positive verified entry (aligned with repo_state_hash = "commit_v2", entity = "engine.rs").
    let meta_pos = ClipboardProvenance {
        repo_state_hash: Some("commit_v2".into()),
        entity_keys: vec!["zinfer/src/model/engine.rs".into()],
        superseded_by: None,
        verifier_reward: 0.92,
        verifier_confidence: 0.96,
        verifier_label: 1,
        verified_step: 10,
        reuse_wins: 2,
    };
    notepad.push_thought(&v_pos_win, "treewy parity pass", &["gdn"]).unwrap();
    let e_pos = notepad
        .conclude_subplan_with_meta("Verified TreeWY linear & tree parity", &["gdn"], Some(&meta_pos))
        .unwrap()
        .unwrap();
    assert!(!e_pos.is_failure_guard());
    assert_eq!(e_pos.verifier_label, 1);
    assert_eq!(e_pos.reuse_wins, 2);
    assert_eq!(notepad.working_slots().len(), 1, "positive subplan retains 1 summary anchor");

    // Record a reuse win and verify MemGuard S^+ increases monotonically.
    let s_plus_before = memguard_score_positive(&e_pos, 0.95, Some(12), true, 16.0);
    assert!(notepad.record_reuse_win(&e_pos.id));
    let mut e_pos_bumped = e_pos.clone();
    e_pos_bumped.reuse_wins += 1;
    let s_plus_after = memguard_score_positive(&e_pos_bumped, 0.95, Some(12), true, 16.0);
    assert!(s_plus_after > s_plus_before, "reuse_wins must boost MemGuard S^+");

    // Stale entry (old repo_state_hash = "commit_v1").
    let meta_stale = ClipboardProvenance {
        repo_state_hash: Some("commit_v1".into()),
        entity_keys: vec!["zinfer/src/model/engine.rs".into()],
        verifier_reward: 1.0,
        verifier_confidence: 1.0,
        verifier_label: 1,
        verified_step: 4,
        ..ClipboardProvenance::default()
    };
    notepad.push_thought(&v_pos_stale, "stale commit plan", &["gdn"]).unwrap();
    let e_stale = notepad
        .conclude_subplan_with_meta("Stale commit_v1 plan", &["gdn"], Some(&meta_stale))
        .unwrap()
        .unwrap();
    assert!(!e_stale.is_aligned(Some("commit_v2"), &[], &[], true));

    // Superseded entry (aligned hash, but superseded_by = Some(e_pos.id)).
    let meta_sup = ClipboardProvenance {
        repo_state_hash: Some("commit_v2".into()),
        entity_keys: vec!["zinfer/src/model/engine.rs".into()],
        verifier_reward: 0.85,
        verifier_confidence: 0.9,
        verifier_label: 1,
        verified_step: 8,
        ..ClipboardProvenance::default()
    };
    notepad.push_thought(&v_pos_superseded, "old heuristic", &["gdn"]).unwrap();
    let e_sup = notepad
        .conclude_subplan_with_meta("Old heuristic superseded by e_pos", &["gdn"], Some(&meta_sup))
        .unwrap()
        .unwrap();
    assert!(notepad.mark_superseded(&e_sup.id, &e_pos.id));

    // Unbound legacy entry (no repo_state_hash, no entity_keys, label=0).
    notepad.push_thought(&v_legacy, "unbound legacy note", &["legacy"]).unwrap();
    let e_legacy = notepad.conclude_subplan("Legacy unbound note", &["legacy"]).unwrap().unwrap();
    assert!(e_legacy.applies(Some("commit_v2"), &[], &[], None, true));
    assert!(!e_legacy.applies(Some("commit_v2"), &[], &[], None, false));

    // 3. Strict S^- failure-guard isolation: pushing a verifier_label = -1 guard MUST NOT pollute
    //    positive `working_slots()`, and concluding with verifier_label = -1 clears working memory.
    let working_before_guard = notepad.working_slots().to_vec();
    let meta_guard = ClipboardProvenance {
        repo_state_hash: Some("commit_v2".into()),
        entity_keys: vec!["zinfer/src/model/engine.rs".into()],
        superseded_by: None,
        verifier_reward: -0.95,
        verifier_confidence: 0.98,
        verifier_label: -1,
        verified_step: 11,
        reuse_wins: 0,
    };
    let e_guard = notepad
        .push_thought_with_meta(
            &v_guard_fail,
            "AVOID: flipping gdn_buf_sel during ReplaySSM corrupts S_base",
            &["failure_guard"],
            &meta_guard,
        )
        .unwrap()
        .expect("failure guard must immediately export to isolated clipboard entry");
    assert!(e_guard.is_failure_guard());
    assert_eq!(
        notepad.working_slots(),
        working_before_guard.as_slice(),
        "failure guard push MUST NEVER enter or mutate positive working_slots()"
    );
    // Exact MemGuard S^- polarity check: positive entry scores -inf on S^-, guard scores finite positive!
    assert!(memguard_score_failure_guard(&e_pos, 0.95, Some(12), true, 24.0).is_infinite());
    assert!(memguard_score_positive(&e_guard, 0.95, Some(12), true, 16.0).is_infinite());
    assert!(memguard_score_failure_guard(&e_guard, 0.95, Some(12), true, 24.0) > 0.0);

    // Dual recall near `v_pos_win` + `v_guard_fail` blended query:
    // - `e_stale` & `e_sup` MUST be rejected (`rejected_stale_or_superseded >= 2`)
    // - `e_legacy` rejected when `allow_unbound_legacy = false`
    // - `e_pos` returned strictly in `positive`
    // - `e_guard` returned strictly in `guards` and NEVER injected into working memory even when
    //   `inject_positive_into_working = true`!
    let mut blended_q = vec![0.0f32; dim];
    for i in 0..dim {
        blended_q[i] = 0.72 * v_pos_win[i] + 0.69 * v_guard_fail[i];
    }
    let sup_set: HashSet<String> = HashSet::new();
    let opts = MemGuardQueryOptions {
        top_k_pos: 4,
        top_k_guard: 4,
        min_cos_pos: 0.20,
        min_cos_guard: 0.20,
        current_repo_state_hash: Some("commit_v2"),
        invalidated_entity_keys: &["zinfer/src/model/deleted.rs"],
        required_entity_keys: &["zinfer/src/model/engine.rs"],
        superseded_ids: Some(&sup_set),
        allow_unbound_legacy: false,
        current_step: Some(12),
        recency_tau_pos: 16.0,
        recency_tau_guard: 24.0,
        inject_positive_into_working: true,
    };
    let recall = notepad.self_rag_retrieve_dual(&blended_q, &opts).unwrap();
    assert_eq!(recall.rejected_stale_or_superseded, 3, "stale + superseded + unbound legacy must be rejected");
    assert_eq!(recall.positive.len(), 1);
    assert_eq!(recall.positive[0].hit.blob_id, e_pos.id);
    assert_eq!(recall.positive[0].verifier_label, 1);
    assert_eq!(recall.guards.len(), 1);
    assert_eq!(recall.guards[0].hit.blob_id, e_guard.id);
    assert_eq!(recall.guards[0].verifier_label, -1);
    assert!(
        recall.positive.iter().all(|h| h.verifier_label >= 0),
        "positive channel must never contain failure guards"
    );
    assert!(
        recall.guards.iter().all(|h| h.verifier_label < 0),
        "guard channel must only contain failure guards"
    );

    // Invalidating `zinfer/src/model/engine.rs` rejects ALL entries bound to that entity key!
    let opts_inv = MemGuardQueryOptions {
        invalidated_entity_keys: &["zinfer/src/model/engine.rs"],
        ..opts
    };
    let recall_inv = notepad.self_rag_retrieve_dual(&blended_q, &opts_inv).unwrap();
    assert!(recall_inv.positive.is_empty());
    assert!(recall_inv.guards.is_empty());
    assert_eq!(recall_inv.rejected_stale_or_superseded, 5);

    // Concluding an active working trajectory as a failure guard must clear positive working memory.
    assert!(!notepad.working_slots().is_empty());
    let e_guard2 = notepad
        .conclude_subplan_with_meta("Aborted dead-end branch", &[], Some(&meta_guard))
        .unwrap()
        .unwrap();
    assert!(e_guard2.is_failure_guard());
    assert!(notepad.working_slots().is_empty(), "failure-guard subplan conclusion must clear working slots");
}


