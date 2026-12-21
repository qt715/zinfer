//! Zero-Decode Internal-State Engine tests (Spotlight, Rerank, Shared-Backbone Embeddings,
//! EmbedSidecar, Vision Spatial Grounding, StateProbe, and live HTTP server routes).

use half::bf16;
use safetensors::tensor::{Dtype, TensorView};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};
use zinfer::cuda::runtime::select_device;
use zinfer::model::arch::{ArchConfig, QuantRecipe};
use zinfer::model::bundle::{Bundle, synthetic};
use zinfer::model::clipboard::{ClipboardFormat, decode_slots};
use zinfer::model::engine::{Engine, EngineConfig, KvDtype};
use zinfer::model::mm::{MmSpan, MultimodalInputs};
use zinfer::model::spotlight::{
    EmbedMode, EmbedRequest, SpanPoolMode, SpotlightDepth, SpotlightHeadProfile, SpotlightQuery,
    SpotlightRequest, SpotlightSignal, SpotlightSpan, StateProbeRequest, VisionGridSpec,
    build_vision_heatmap, fold_spans_to_budget, normalize_scores, pool_all_spans,
};
use zinfer::scheduler::pool::PoolBackend;

static GPU: Mutex<()> = Mutex::new(());

fn gpu() -> i32 {
    std::env::var("ZINFER_TEST_GPU").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn write_tiny_bundle(dir: &Path) -> ArchConfig {
    let arch = synthetic::tiny_arch();
    synthetic::write_bundle(dir, &arch, None, QuantRecipe::W4G128, 17).unwrap();
    arch
}

fn write_synthetic_embed_sidecar(dir: &Path, d_model: usize, d_mid: usize, d_embed: usize) -> std::path::PathBuf {
    let norm: Vec<u8> = (0..d_model).flat_map(|_| 1.0f32.to_le_bytes()).collect();
    let make_bf16 = |rows: usize, cols: usize, salt: usize| -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 31 + c * 17 + salt) % 29) as f32 - 14.0) * 0.02;
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
        }
        out
    };
    let gate = make_bf16(d_mid, d_model, 3);
    let up = make_bf16(d_mid, d_model, 11);
    let down = make_bf16(d_embed, d_mid, 23);

    let cfg_json = serde_json::json!({
        "d_model": d_model,
        "d_mid": d_mid,
        "d_embed": d_embed,
        "rms_eps": 1e-6,
        "space_id": "test_contrastive_v1",
        "pool": "last"
    })
    .to_string();
    let mut meta = HashMap::new();
    meta.insert("embed_config".to_string(), cfg_json);

    let tensors = [
        ("proj.norm_weight", TensorView::new(Dtype::F32, vec![d_model], &norm).unwrap()),
        ("proj.gate_proj", TensorView::new(Dtype::BF16, vec![d_mid, d_model], &gate).unwrap()),
        ("proj.up_proj", TensorView::new(Dtype::BF16, vec![d_mid, d_model], &up).unwrap()),
        ("proj.down_proj", TensorView::new(Dtype::BF16, vec![d_embed, d_mid], &down).unwrap()),
    ];
    let bytes = safetensors::serialize(tensors, Some(meta)).unwrap();
    let path = dir.join("embed_sidecar.safetensors");
    std::fs::write(&path, bytes).unwrap();
    path
}

fn load_engine(dir: &Path, kv: KvDtype, embed_sidecar: Option<std::path::PathBuf>) -> Engine {
    select_device(gpu(), None).unwrap();
    let b = Bundle::open(dir).unwrap();
    let cfg = EngineConfig {
        max_seqs: 2,
        max_seq_len: 256,
        max_tokens: 64,
        max_logit_rows: 64,
        kv_dtype: kv,
        kv_pool_tokens: 2 * 256,
        gpu_ckpts: 1,
        cpu_ckpts: 1,
        spec_snapshots: true,
        cuda_graphs: false,
        disable_loop: true,
        embed_sidecar,
        ..EngineConfig::default()
    };
    let mut e = Engine::load(&b, cfg).unwrap();
    for slot in 0..2u32 {
        let blocks: Vec<u32> = (0..16u32).map(|j| j * 2 + (1 - slot)).collect();
        e.set_block_table(slot as usize, 0, &blocks).unwrap();
        e.zero_recurrent(slot as usize).unwrap();
    }
    e
}

fn make_tokens(n: usize, salt: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 29 + salt * 83 + 7) % 450).collect()
}

fn make_spotlight_req(
    ctx_tokens: Vec<u32>,
    ctx_start: usize,
    queries: Vec<Vec<u32>>,
    depth: SpotlightDepth,
    signal: SpotlightSignal,
) -> SpotlightRequest {
    let ctx_end = ctx_tokens.len();
    let span_len = 6usize;
    let mut spans = Vec::new();
    let mut pos = ctx_start;
    let mut idx = 0usize;
    while pos < ctx_end {
        let end = (pos + span_len).min(ctx_end);
        spans.push(SpotlightSpan { index: idx, label: None, tok_start: pos, tok_end: end, line_no: Some(idx + 1) });
        pos = end;
        idx += 1;
    }
    let qs = queries
        .into_iter()
        .enumerate()
        .map(|(i, token_ids)| SpotlightQuery { query: format!("q{i}"), token_ids, score_row_offset: 1 })
        .collect();
    SpotlightRequest {
        model_name: "tiny-test".into(),
        context_ids: ctx_tokens,
        ctx_start,
        ctx_end,
        spans,
        vision_grids: Vec::new(),
        mm: None,
        queries: qs,
        depth,
        signal,
        pool: SpanPoolMode::MaxPlusMean,
        fold_budget_tokens: Some(18),
        context_lines: 1,
        top_k_vision_points: 3,
        return_token_scores: true,
        return_per_head: false,
        custom_profile: None,
    }
}

#[test]
fn pure_cpu_spotlight_helpers_and_profiles() {
    let hua = ArchConfig::hua35b();
    assert_eq!(SpotlightDepth::Low.resolve_stop_layer(&hua), 11);
    assert_eq!(SpotlightDepth::Med.resolve_stop_layer(&hua), 19);
    assert_eq!(SpotlightDepth::High.resolve_stop_layer(&hua), 27);
    assert_eq!(SpotlightDepth::Max.resolve_stop_layer(&hua), 35);
    assert_eq!(SpotlightDepth::Full.resolve_stop_layer(&hua), 39);

    let prof = SpotlightHeadProfile::default_for_arch(&hua);
    prof.validate(&hua).unwrap();
    let w_low = prof.normalized_layer_weights(&hua, 11, 1.0);
    assert_eq!(w_low.keys().copied().collect::<Vec<_>>(), vec![3, 7, 11]);
    let sum: f32 = w_low.values().flat_map(|v| v.iter()).sum();
    assert!((sum - 1.0).abs() < 1e-5, "normalized weights sum={sum}");
    // Strongest head L11 H11 should outweigh L11 H1
    assert!(w_low[&11][11] > w_low[&11][1] * 4.0);

    // Span pooling + folding
    let spans = vec![
        SpotlightSpan { index: 0, label: None, tok_start: 4, tok_end: 8, line_no: Some(1) },
        SpotlightSpan { index: 1, label: None, tok_start: 8, tok_end: 12, line_no: Some(2) },
        SpotlightSpan { index: 2, label: None, tok_start: 12, tok_end: 16, line_no: Some(3) },
        SpotlightSpan { index: 3, label: None, tok_start: 16, tok_end: 20, line_no: Some(4) },
        SpotlightSpan { index: 4, label: None, tok_start: 20, tok_end: 24, line_no: Some(5) },
    ];
    let tok_scores = vec![
        0.01, 0.01, 0.01, 0.01, // span 0
        0.02, 0.02, 0.02, 0.02, // span 1
        0.01, 0.95, 0.40, 0.10, // span 2 (hottest)
        0.02, 0.02, 0.02, 0.02, // span 3
        0.01, 0.01, 0.01, 0.01, // span 4
    ];
    let raw = pool_all_spans(&tok_scores, 4, &spans, SpanPoolMode::MaxPlusMean);
    let norm = normalize_scores(&raw);
    assert!((norm[2] - 1.0).abs() < 1e-6);
    let folded = fold_spans_to_budget(&spans, &norm, 12, 1);
    assert_eq!(folded.kept_indices, vec![1, 2, 3]);
    assert_eq!(folded.folded_ranges.len(), 2);
    assert_eq!(folded.folded_ranges[0].start_index, 0);
    assert_eq!(folded.folded_ranges[1].start_index, 4);

    // Spatial vision heatmap (4x4 grid, hottest at row=2, col=3 -> x=0.875, y=0.625)
    let mut vtok = vec![0.01f32; 16];
    vtok[2 * 4 + 3] = 0.80;
    let hm = build_vision_heatmap(
        &vtok,
        10,
        &VisionGridSpec { image_index: 0, tok_start: 10, tok_end: 26, grid_t: 1, grid_h: 4, grid_w: 4 },
        3,
    );
    assert_eq!(hm.top_points[0].row, 2);
    assert_eq!(hm.top_points[0].col, 3);
    assert!((hm.top_points[0].x - 0.875).abs() < 1e-6);
    assert!((hm.top_points[0].y - 0.625).abs() < 1e-6);
    assert!((hm.top_points[0].score - 1.0).abs() < 1e-6);
}

#[test]
fn gpu_spotlight_sealkv3_f16_multiquery_qsa_and_per_head_parity() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let arch = write_tiny_bundle(dir.path());

    // 44 context tokens (> 2 SealKV 16-token blocks + partial tail!) and 2 distinct queries.
    let ctx = make_tokens(44, 1);
    let q0 = make_tokens(10, 5);
    let q1 = make_tokens(12, 9);

    for kv in [KvDtype::F16, KvDtype::Q8, KvDtype::SealKv3] {
        let mut engine = load_engine(dir.path(), kv, None);

        // Single-query runs (reference)
        let r0 = make_spotlight_req(ctx.clone(), 4, vec![q0.clone()], SpotlightDepth::Full, SpotlightSignal::Attn);
        let out0 = engine.run_spotlight(0, &r0).unwrap();
        let r1 = make_spotlight_req(ctx.clone(), 4, vec![q1.clone()], SpotlightDepth::Full, SpotlightSignal::Attn);
        let out1 = engine.run_spotlight(0, &r1).unwrap();

        // Multi-query shared-context run MUST match the independent single-query runs!
        let rm = make_spotlight_req(ctx.clone(), 4, vec![q0.clone(), q1.clone()], SpotlightDepth::Full, SpotlightSignal::Attn);
        let outm = engine.run_spotlight(0, &rm).unwrap();

        let ts0 = &out0.token_scores.as_ref().unwrap()[0];
        let ts1 = &out1.token_scores.as_ref().unwrap()[0];
        let tsm0 = &outm.token_scores.as_ref().unwrap()[0];
        let tsm1 = &outm.token_scores.as_ref().unwrap()[1];

        assert_eq!(ts0.len(), 40);
        // Attention probabilities must be strictly non-negative and total mass over non-sink tokens <= 1.0.
        let sum0: f32 = ts0.iter().sum();
        assert!(sum0 > 0.05 && sum0 <= 1.001, "kv={kv:?} mass={sum0}");
        for (a, b) in ts0.iter().zip(tsm0.iter()) {
            assert!((a - b).abs() < 1e-5, "kv={kv:?} q0 multi-query mismatch: {a} vs {b}");
        }
        for (a, b) in ts1.iter().zip(tsm1.iter()) {
            assert!((a - b).abs() < 1e-5, "kv={kv:?} q1 multi-query mismatch: {a} vs {b}");
        }
        assert!(outm.folded.is_some());

        // Per-head weighted sum MUST match out_scores on Attn mode!
        let mut rph = make_spotlight_req(ctx.clone(), 4, vec![q0.clone()], SpotlightDepth::Low, SpotlightSignal::Attn);
        rph.return_per_head = true;
        rph.pool = SpanPoolMode::Mean;
        let out_ph = engine.run_spotlight(0, &rph).unwrap();
        assert!(out_ph.layers_run <= arch.num_layers());
        let ph = out_ph.per_head_scores.as_ref().unwrap();
        assert!(!ph.is_empty());
        // With uniform default profile on synthetic arch, averaging across all active (layer, head) equals raw_scores!
        let total_heads: usize = ph.iter().map(|l| l.num_heads).sum();
        for s_idx in 0..rph.spans.len() {
            let mut avg = 0.0f32;
            for l in ph {
                for h in 0..l.num_heads {
                    avg += l.head_span_scores[h][s_idx];
                }
            }
            avg /= total_heads as f32;
            let got = out_ph.query_raw_scores[0][s_idx];
            assert!((avg - got).abs() < 1e-4, "kv={kv:?} per-head avg {avg} != fused {got} at span {s_idx}");
        }

        // QSA and Hybrid signals must also produce valid probability mass.
        let rqsa = make_spotlight_req(ctx.clone(), 4, vec![q0.clone()], SpotlightDepth::Full, SpotlightSignal::Qsa);
        let out_qsa = engine.run_spotlight(0, &rqsa).unwrap();
        let qsa_sum: f32 = out_qsa.token_scores.as_ref().unwrap()[0].iter().sum();
        assert!(qsa_sum > 0.05 && qsa_sum <= 4.05, "kv={kv:?} qsa_sum={qsa_sum}");

        let rhyb = make_spotlight_req(
            ctx.clone(),
            4,
            vec![q0.clone()],
            SpotlightDepth::Full,
            SpotlightSignal::Hybrid { attn_weight: 0.75, qsa_weight: 0.25 },
        );
        let out_hyb = engine.run_spotlight(0, &rhyb).unwrap();
        assert_eq!(out_hyb.query_scores[0].len(), rhyb.spans.len());
    }
}

#[test]
fn gpu_embed_sidecar_zlc1_vision_spotlight_and_state_probe() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let arch = write_tiny_bundle(dir.path());
    let d_embed = 512usize;
    let sc_path = write_synthetic_embed_sidecar(dir.path(), arch.hidden_size, 128, d_embed);
    let mut engine = load_engine(dir.path(), KvDtype::SealKv3, Some(sc_path));

    assert!(engine.has_embed_sidecar());
    assert_eq!(engine.default_embed_mode_label(), "sidecar");

    // 1. Embeddings with sidecar + ZLC1 Q4+RHT round-trip
    let t1 = make_tokens(20, 2);
    let t2 = make_tokens(28, 7);
    let emb_out = engine
        .run_embed(
            0,
            &EmbedRequest {
                model_name: "tiny".into(),
                inputs: vec![t1.clone(), t2.clone()],
                mode: EmbedMode::Auto,
                stop_layer: None,
                loop_steps: None,
                dimensions: None,
                return_zlc1: true,
                zlc1_format: ClipboardFormat::Q4rht,
            },
        )
        .unwrap();
    assert_eq!(emb_out.resolved_mode, "sidecar");
    assert_eq!(emb_out.space_id, "test_contrastive_v1");
    assert_eq!(emb_out.items.len(), 2);
    for it in &emb_out.items {
        assert_eq!(it.embedding.len(), d_embed);
        let norm: f32 = it.embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "embedding norm={norm}");
        let blob = it.zlc1.as_ref().expect("zlc1 blob missing");
        let raw_bytes = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, blob.data.as_ref().unwrap()).unwrap();
        let dec = decode_slots(&raw_bytes, d_embed, 1, ClipboardFormat::Q4rht).unwrap();
        let cos: f32 = it.embedding.iter().zip(dec.iter()).map(|(a, b)| a * b).sum();
        assert!(cos > 0.985, "ZLC1 Q4+RHT cosine={cos}");
    }

    // 2. HiddenMean early-exit + Matryoshka truncation
    let emb_early = engine
        .run_embed(
            0,
            &EmbedRequest {
                model_name: "tiny".into(),
                inputs: vec![t1.clone()],
                mode: EmbedMode::HiddenMean,
                stop_layer: Some(1),
                loop_steps: None,
                dimensions: Some(32),
                return_zlc1: false,
                zlc1_format: ClipboardFormat::Q4rht,
            },
        )
        .unwrap();
    assert_eq!(emb_early.layers_run, 2);
    assert_eq!(emb_early.items[0].embedding.len(), 32);

    // 3. Unified StateProbe with synthetic Vision Spatial Spotlight + Embedding + ZLC1 in ONE pass!
    let mut spot = make_spotlight_req(make_tokens(30, 3), 4, vec![make_tokens(8, 12)], SpotlightDepth::Full, SpotlightSignal::Attn);
    // Mark tokens 4..20 as a 4x4 vision patch grid with synthetic BF16 vision embeddings.
    let n_vis = 16usize;
    let vis_embeds: Vec<u16> = (0..n_vis * arch.hidden_size)
        .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.05).to_bits())
        .collect();
    let mut pos_3d = Vec::with_capacity(spot.context_ids.len());
    for p in 0..4i32 {
        pos_3d.push([p, p, p]);
    }
    for r in 0..4i32 {
        for c in 0..4i32 {
            pos_3d.push([4, 4 + r, 4 + c]);
        }
    }
    for k in 0..(spot.context_ids.len() - 20) as i32 {
        pos_3d.push([8 + k, 8 + k, 8 + k]);
    }
    spot.mm = Some(MultimodalInputs {
        hidden_size: arch.hidden_size,
        pos_3d,
        rope_delta: -12,
        spans: vec![MmSpan { tok_start: 4, len: n_vis, embed_row_offset: 0 }],
        embeds_bf16: vis_embeds,
        cache_key_ids: None,
        vision_frames: 1,
        audio_chunks: 0,
    });
    spot.vision_grids = vec![VisionGridSpec { image_index: 0, tok_start: 4, tok_end: 20, grid_t: 1, grid_h: 4, grid_w: 4 }];

    let probe_out = engine
        .run_state_probe(
            0,
            &StateProbeRequest {
                model_name: "tiny".into(),
                spotlight: Some(spot),
                decision: None,
                include_embedding: true,
                embed_mode: EmbedMode::Auto,
                embed_dimensions: None,
                return_zlc1: true,
                include_latent_signals: false,
                raw_tokens: None,
                depth: SpotlightDepth::Full,
                plugins: Vec::new(),
                plugin_params_json: None,
            },
        )
        .unwrap();
    let sp = probe_out.spotlight.as_ref().expect("spotlight missing");
    assert_eq!(sp.vision_heatmaps[0].len(), 1);
    let hm = &sp.vision_heatmaps[0][0];
    assert_eq!(hm.scores.len(), 16);
    assert!(!hm.top_points.is_empty());
    assert!((0.0..=1.0).contains(&hm.top_points[0].x) && (0.0..=1.0).contains(&hm.top_points[0].y));
    let emb = probe_out.embedding.as_ref().expect("probe embedding missing");
    assert_eq!(emb.embedding.len(), d_embed);
    assert!(emb.zlc1.is_some());
}

#[test]
fn http_zero_decode_routes_end_to_end() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let arch = write_tiny_bundle(dir.path());
    let sc_path = write_synthetic_embed_sidecar(dir.path(), arch.hidden_size, 128, 64);

    // Build a minimal WordLevel tokenizer matching tiny vocab 0..512
    let mut vocab = serde_json::Map::new();
    for i in 0..512u32 {
        vocab.insert(format!("t{i}"), serde_json::json!(i));
    }
    vocab.insert("<unk>".into(), serde_json::json!(0));
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" },
        "pre_tokenizer": { "type": "Whitespace" }
    });
    let tok = Arc::new(tokenizers::Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap());

    let dir_path = dir.path().to_path_buf();
    let g = gpu();
    let batcher = zinfer::scheduler::batcher::BatcherHandle::spawn(
        move || {
            select_device(g, None)?;
            let b = Bundle::open(&dir_path)?;
            let e = Engine::load(
                &b,
                EngineConfig {
                    max_seqs: 2,
                    max_seq_len: 256,
                    max_tokens: 64,
                    max_logit_rows: 64,
                    kv_dtype: KvDtype::SealKv3,
                    kv_pool_tokens: 2 * 256,
                    gpu_ckpts: 1,
                    cpu_ckpts: 1,
                    spec_snapshots: true,
                    cuda_graphs: false,
                    disable_loop: true,
                    embed_sidecar: Some(sc_path.clone()),
                    ..EngineConfig::default()
                },
            )?;
            Ok(e)
        },
        zinfer::scheduler::batcher::BatcherConfig::default(),
        tok.clone(),
        zinfer::sampling::SpecialTokenIds::default(),
        std::collections::HashSet::new(),
        None,
    )
    .unwrap();

    let state = Arc::new(zinfer::server::AppState {
        cfg: zinfer::server::ServerConfig {
            model_name: "hua-tiny".into(),
            max_ctx: 256,
            ..Default::default()
        },
        batcher,
        tokenizer: tok,
        registry: None,
        specials: zinfer::sampling::SpecialTokenIds::default(),
        stop_ids: std::collections::HashSet::new(),
        store: None,
        wsp: None,
        mm_encoder: None,
        clipboard_projector: None,
        metrics: zinfer::server::Metrics::default(),
        started: std::time::Instant::now(),
    });
    let app = zinfer::server::router(state);

    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let post_json = |path: &str, body: serde_json::Value| -> serde_json::Value {
            let mut stream = std::net::TcpStream::connect(addr).unwrap();
            let payload = body.to_string();
            let req = format!(
                "POST {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                payload.len()
            );
            use std::io::{Read, Write};
            stream.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            stream.read_to_string(&mut resp).unwrap();
            let (head, body_str) = resp.split_once("\r\n\r\n").unwrap();
            assert!(head.contains("200 OK"), "POST {path} failed: {head}\n{body_str}");
            serde_json::from_str(body_str).unwrap()
        };

        // 1. POST /v1/spotlight
        let spot = post_json(
            "/v1/spotlight",
            serde_json::json!({
                "lines": ["t10 t11 t12 t13", "t20 t21 t22 t23", "t30 t31 t32 t33"],
                "queries": ["t20 t21", "t30 t31"],
                "depth": "low",
                "fold_budget_tokens": 8
            }),
        );
        assert_eq!(spot["object"], "spotlight");
        assert_eq!(spot["usage"]["output_tokens"], 0);
        assert_eq!(spot["results"].as_array().unwrap().len(), 2);
        assert_eq!(spot["scores"].as_array().unwrap().len(), 3);
        assert!(spot["folded"].is_object());

        // 2. POST /v1/rerank
        let rr = post_json(
            "/v1/rerank",
            serde_json::json!({
                "query": "t20 t21",
                "documents": ["t10 t11 t12", "t20 t21 t22", "t30 t31 t32"],
                "top_n": 2,
                "return_documents": true
            }),
        );
        assert_eq!(rr["object"], "list");
        assert_eq!(rr["usage"]["output_tokens"], 0);
        assert_eq!(rr["results"].as_array().unwrap().len(), 2);
        assert!(rr["results"][0]["document"]["text"].is_string());

        // 3. POST /v1/embeddings
        let emb = post_json(
            "/v1/embeddings",
            serde_json::json!({
                "input": ["t10 t11 t12", "t20 t21 t22"],
                "return_zlc1": true
            }),
        );
        assert_eq!(emb["mode"], "sidecar");
        assert_eq!(emb["dimensions"], 64);
        assert_eq!(emb["data"].as_array().unwrap().len(), 2);
        assert!(emb["data"][0]["zlc1"]["data"].is_string());

        // 4. POST /v1/state/probe
        let pr = post_json(
            "/v1/state/probe",
            serde_json::json!({
                "lines": ["t10 t11 t12", "t20 t21 t22"],
                "query": "t20",
                "include_embedding": true,
                "return_zlc1": true,
                "depth": "full"
            }),
        );
        assert_eq!(pr["object"], "state_probe");
        assert_eq!(pr["usage"]["output_tokens"], 0);
        assert!(pr["spotlight"]["scores"].is_array());
        assert_eq!(pr["embedding"]["dimensions"], 64);

        srv.abort();
    });
}

#[test]
fn c_abi_plugin_dynamic_load_gpu_pointers_and_http_routes() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let _arch = write_tiny_bundle(dir.path());

    // Compile the real C11 reference plugin against include/zinfer.h with system `cc`.
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let plugin_so = dir.path().join("libcua_actionability.so");
    let status = std::process::Command::new("cc")
        .args(["-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", "-I"])
        .arg(manifest.join("include"))
        .arg(manifest.join("examples/c_plugin_actionability.c"))
        .arg("-o")
        .arg(&plugin_so)
        .arg("-lm")
        .status()
        .expect("cc must be installed to compile C ABI plugin test");
    assert!(status.success(), "cc failed compiling c_plugin_actionability.c");

    let mut vocab = serde_json::Map::new();
    for i in 0..512u32 {
        vocab.insert(format!("t{i}"), serde_json::json!(i));
    }
    vocab.insert("<unk>".into(), serde_json::json!(0));
    let tok_json = serde_json::json!({
        "version": "1.0",
        "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" },
        "pre_tokenizer": { "type": "Whitespace" }
    });
    let tok = Arc::new(tokenizers::Tokenizer::from_bytes(tok_json.to_string().as_bytes()).unwrap());

    let dir_path = dir.path().to_path_buf();
    let p_so = plugin_so.clone();
    let g = gpu();
    let batcher = zinfer::scheduler::batcher::BatcherHandle::spawn(
        move || {
            select_device(g, None)?;
            let b = Bundle::open(&dir_path)?;
            Engine::load(
                &b,
                EngineConfig {
                    max_seqs: 2,
                    max_seq_len: 256,
                    max_tokens: 64,
                    max_logit_rows: 64,
                    kv_dtype: KvDtype::SealKv3,
                    kv_pool_tokens: 2 * 256,
                    gpu_ckpts: 1,
                    cpu_ckpts: 1,
                    spec_snapshots: false,
                    cuda_graphs: false,
                    disable_loop: true,
                    plugins: vec![(p_so.clone(), Some("{\"min_peak\":0.005}".into()))],
                    ..EngineConfig::default()
                },
            )
        },
        zinfer::scheduler::batcher::BatcherConfig::default(),
        tok.clone(),
        zinfer::sampling::SpecialTokenIds::default(),
        std::collections::HashSet::new(),
        None,
    )
    .unwrap();

    let state = Arc::new(zinfer::server::AppState {
        cfg: zinfer::server::ServerConfig { model_name: "hua-tiny".into(), max_ctx: 256, ..Default::default() },
        batcher,
        tokenizer: tok,
        registry: None,
        specials: zinfer::sampling::SpecialTokenIds::default(),
        stop_ids: std::collections::HashSet::new(),
        store: None,
        wsp: None,
        mm_encoder: None,
        clipboard_projector: None,
        metrics: zinfer::server::Metrics::default(),
        started: std::time::Instant::now(),
    });
    let app = zinfer::server::router(state);

    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async move {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let http_json = |method: &str, path: &str, body: Option<serde_json::Value>| -> serde_json::Value {
            let mut stream = std::net::TcpStream::connect(addr).unwrap();
            let payload = body.map(|b| b.to_string()).unwrap_or_default();
            let req = if method == "GET" {
                format!("GET {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
            } else {
                format!(
                    "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                    payload.len()
                )
            };
            use std::io::{Read, Write};
            stream.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            stream.read_to_string(&mut resp).unwrap();
            let (head, body_str) = resp.split_once("\r\n\r\n").unwrap();
            assert!(head.contains("200 OK"), "{method} {path} failed: {head}\n{body_str}");
            serde_json::from_str(body_str).unwrap()
        };

        // 1. GET /v1/plugins lists the loaded C ABI plugin
        let plist = http_json("GET", "/v1/plugins", None);
        assert_eq!(plist["c_abi_version"], 1);
        assert_eq!(plist["plugins"][0]["name"], "cua_actionability");

        // 2. POST /v1/plugins/cua_actionability runs Spotlight + direct GPU D2H inside the C plugin
        let pres = http_json(
            "POST",
            "/v1/plugins/cua_actionability",
            Some(serde_json::json!({
                "lines": ["t10 t11 t12 t13", "t20 t21 t22 t23", "t30 t31 t32 t33"],
                "query": "t20 t21",
                "depth": "full",
                "include_hidden": true,
                "include_embedding": true
            })),
        );
        assert_eq!(pres["plugin"], "cua_actionability");
        assert_eq!(pres["usage"]["output_tokens"], 0);
        assert_eq!(pres["values"].as_array().unwrap().len(), 4);
        assert_eq!(pres["output"]["d2h_hidden"], true);
        assert_eq!(pres["output"]["d2h_scores"], true);
        assert!(pres["output"]["hidden_l2"].as_f64().unwrap() > 0.0);

        // 3. POST /v1/state/probe with plugins:["*"] invokes the C plugin inside the SAME GPU pass!
        let pr = http_json(
            "POST",
            "/v1/state/probe",
            Some(serde_json::json!({
                "lines": ["t10 t11 t12 t13", "t20 t21 t22 t23"],
                "query": "t20",
                "depth": "full",
                "include_embedding": true,
                "plugins": ["*"]
            })),
        );
        assert_eq!(pr["plugins"]["cua_actionability"]["output"]["d2h_hidden"], true);
        assert_eq!(pr["plugins"]["cua_actionability"]["output"]["d2h_scores"], true);
        assert_eq!(pr["plugins"]["cua_actionability"]["values"].as_array().unwrap().len(), 4);

        srv.abort();
    });

    // 4. Compile and run the standalone C11 host program `examples/c_embedder_demo.c` linking
    //    directly against `target/debug/libzinfer.so` + our compiled C11 plugin `.so`.
    let target_debug = manifest.join("target/debug");
    let libzinfer_so = target_debug.join("libzinfer.so");
    if libzinfer_so.is_file() {
        let embedder_bin = dir.path().join("c_embedder_demo");
        let st_cc = std::process::Command::new("cc")
            .args(["-O2", "-Wall", "-Wextra", "-Werror", "-I"])
            .arg(manifest.join("include"))
            .arg(manifest.join("examples/c_embedder_demo.c"))
            .arg("-L")
            .arg(&target_debug)
            .arg("-lzinfer")
            .arg(format!("-Wl,-rpath,{}", target_debug.display()))
            .arg("-lm")
            .arg("-o")
            .arg(&embedder_bin)
            .status()
            .expect("cc must be installed");
        assert!(st_cc.success(), "cc failed compiling c_embedder_demo.c");

        let out = std::process::Command::new(&embedder_bin)
            .arg(dir.path())
            .arg(&plugin_so)
            .arg(gpu().to_string())
            .output()
            .expect("failed running c_embedder_demo");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            out.status.success() && stdout.contains("C_ABI_EMBEDDER_OK"),
            "c_embedder_demo failed:\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
        );
    }
}

#[test]
fn gpu_spotlight_ragged_multichunk_query_exact_equivalence() {
    let _g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let _arch = write_tiny_bundle(dir.path());

    // 32 context tokens + 15-token query (score_row_offset=1 => 14 scored query rows).
    // With max_tokens=64 the query runs in 1 chunk; with max_tokens=10 it splits into two ragged
    // chunks (9 scored rows in chunk 1 + 5 scored rows in chunk 2). Both MUST match identically!
    let ctx = make_tokens(32, 3);
    let q = make_tokens(15, 11);

    let load_with_chunk = |max_tokens: usize| -> Engine {
        select_device(gpu(), None).unwrap();
        let b = Bundle::open(dir.path()).unwrap();
        let mut e = Engine::load(
            &b,
            EngineConfig {
                max_seqs: 1,
                max_seq_len: 128,
                max_tokens,
                max_logit_rows: max_tokens,
                kv_dtype: KvDtype::SealKv3,
                kv_pool_tokens: 128,
                gpu_ckpts: 1,
                cpu_ckpts: 1,
                spec_snapshots: true,
                cuda_graphs: false,
                disable_loop: true,
                ..EngineConfig::default()
            },
        )
        .unwrap();
        let blocks: Vec<u32> = (0..8u32).collect();
        e.set_block_table(0, 0, &blocks).unwrap();
        e.zero_recurrent(0).unwrap();
        e
    };

    let mut e_single = load_with_chunk(64);
    let mut e_ragged = load_with_chunk(10);

    for sig in [SpotlightSignal::Attn, SpotlightSignal::Qsa] {
        let mut req = make_spotlight_req(ctx.clone(), 4, vec![q.clone()], SpotlightDepth::Full, sig);
        req.return_per_head = matches!(sig, SpotlightSignal::Attn);
        let r_single = e_single.run_spotlight(0, &req).unwrap();
        let r_ragged = e_ragged.run_spotlight(0, &req).unwrap();

        let ts_s = &r_single.token_scores.as_ref().unwrap()[0];
        let ts_r = &r_ragged.token_scores.as_ref().unwrap()[0];
        assert_eq!(ts_s.len(), ts_r.len());
        for (i, (a, b)) in ts_s.iter().zip(ts_r.iter()).enumerate() {
            assert!((a - b).abs() < 1e-5, "sig={sig:?} tok[{i}] single={a} vs ragged={b}");
        }
        if matches!(sig, SpotlightSignal::Attn) {
            let ph_s = r_single.per_head_scores.as_ref().unwrap();
            let ph_r = r_ragged.per_head_scores.as_ref().unwrap();
            assert_eq!(ph_s.len(), ph_r.len());
            for (ls, lr) in ph_s.iter().zip(ph_r.iter()) {
                assert_eq!(ls.layer, lr.layer);
                assert_eq!(ls.head_span_scores.len(), lr.head_span_scores.len());
                for (hs, hr) in ls.head_span_scores.iter().zip(lr.head_span_scores.iter()) {
                    for (i, (a, b)) in hs.iter().zip(hr.iter()).enumerate() {
                        assert!((a - b).abs() < 1e-5, "per_head L{} span[{i}] single={a} vs ragged={b}", ls.layer);
                    }
                }
            }
        }
    }
}

