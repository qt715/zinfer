//! OpenAI-compatible `tokio` + `axum` HTTP/SSE server: `/health`, `/metrics`, `/v1/models`,
//! `/v1/chat/completions` (non-streaming + SSE, per-request `num_loops` / `halt_mode` /
//! `spec_mode`), the live WSP runtime (`/v1/wsp/inspect|patch|rollback`), user preferences and
//! the playbook store.

pub mod chat_template;
pub mod openai;
pub mod persistence;

use crate::model::arch::{
    GenerationDefaults, HaltMode, QWEN4_DEFAULT_MAX_POSITION_EMBEDDINGS, QWEN4_DEFAULT_MAX_TOKENS, SpecMode,
};
use crate::model::wsp::{SharedWsp, WspError};
use crate::sampling::{ProcessEnv, SamplingOverrides, SamplingParams, SpecialTokenIds, ToolCallMatcher, ToolGrammarRegistry};
use crate::scheduler::batcher::{BatcherHandle, GenEvent, GenRequest, GenResult};
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use chat_template::TemplateOptions;
use openai::{
    Delta, MODEL_ALIASES, ThinkAndToolStreamParser, format_timings, parse_extra_body, parse_qwen_tool_calls,
};
use persistence::Store;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model_name: String,
    pub max_ctx: usize,
    pub default_max_tokens: usize,
    pub generation_defaults: GenerationDefaults,
    pub default_loops: usize,
    pub max_loops: usize,
    pub default_halt: HaltMode,
    pub default_spec: SpecMode,
    pub tau_p1: f32,
    pub tau_p2: f32,
    pub allow_local_media: bool,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_name: "hua-35b".to_string(),
            max_ctx: QWEN4_DEFAULT_MAX_POSITION_EMBEDDINGS,
            default_max_tokens: QWEN4_DEFAULT_MAX_TOKENS,
            generation_defaults: GenerationDefaults::qwen4_base(),
            default_loops: 1,
            max_loops: 1,
            default_halt: HaltMode::Off,
            default_spec: SpecMode::Mtp,
            tau_p1: crate::model::workspace::TAU_P1,
            tau_p2: crate::model::workspace::TAU_P2,
            allow_local_media: false,
        }
    }
}

#[derive(Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub errors: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub completion_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub wsp_patches: AtomicU64,
    pub wsp_rollbacks: AtomicU64,
}

pub struct AppState {
    pub cfg: ServerConfig,
    pub batcher: BatcherHandle,
    pub tokenizer: Arc<tokenizers::Tokenizer>,
    pub registry: Option<Arc<ToolGrammarRegistry>>,
    pub specials: SpecialTokenIds,
    pub stop_ids: HashSet<u32>,
    pub store: Option<Arc<Store>>,
    pub wsp: Option<SharedWsp>,
    pub mm_encoder: Option<Arc<crate::model::mm::MmEncoder>>,
    pub clipboard_projector: Option<Arc<crate::model::clipboard::ClipboardProjector>>,
    pub metrics: Metrics,
    pub started: Instant,
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn detail(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, axum::Json(json!({"detail": msg.into()}))).into_response()
}

fn random_hex(n: usize) -> String {
    use rand::Rng;
    let mut rng = rand::rng();
    (0..n).map(|_| char::from_digit(rng.random_range(0..16), 16).expect("hex digit")).collect()
}

fn r2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/info", get(info))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/systemone", post(systemone))
        .route("/v1/decisions", post(decisions))
        .route("/decisions", post(decisions))
        .route("/v1/spotlight", post(spotlight))
        .route("/v1/spotlight/lines", post(spotlight_lines))
        .route("/v1/rerank", post(rerank))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/action_predict", post(action_predict))
        .route("/v1/state/probe", post(state_probe))
        .route("/v1/plugins", get(list_plugins))
        .route("/v1/plugins/{name}", post(invoke_plugin))
        .route("/v1/wsp/inspect", get(wsp_inspect))
        .route("/v1/wsp/patch", post(wsp_patch))
        .route("/v1/wsp/rollback", post(wsp_rollback))
        .route("/preferences", get(get_preferences).post(add_preference))
        .route("/v1/playbook", get(search_playbook).post(add_playbook))
        .route("/v1/clipboard", get(list_clipboard).post(put_clipboard))
        .route("/v1/clipboard/search", post(search_clipboard))
        .route("/v1/clipboard/{id}", get(get_clipboard))
        .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(tower_http::cors::CorsLayer::very_permissive())
        .with_state(state)
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    let stats = st.batcher.stats().await;
    axum::Json(json!({
        "status": "ok",
        "model": st.cfg.model_name,
        "engine": "zinfer-native-rust-cuda",
        "max_ctx": st.cfg.max_ctx,
        "default_max_tokens": st.cfg.default_max_tokens,
        "max_output_tokens": st.cfg.generation_defaults.effective_max_output_tokens(st.cfg.max_ctx),
        "generation_defaults": st.cfg.generation_defaults,
        "default_loops": st.cfg.default_loops,
        "max_loops": st.cfg.max_loops,
        "default_halt_mode": st.cfg.default_halt.as_str(),
        "halt_probe": st.batcher.info.get("halt_probe").cloned().unwrap_or(json!("lite")),
        "loop_mode": st.batcher.info.get("loop_mode"),
        "ncm_sidecar": st.batcher.info.get("ncm_sidecar"),
        "decision_sidecar": st.batcher.info.get("decision_sidecar"),
        "spotlight": st.batcher.info.get("spotlight").cloned().unwrap_or(json!(true)),
        "spotlight_profile": st.batcher.info.get("spotlight_profile"),
        "rerank": st.batcher.info.get("rerank").cloned().unwrap_or(json!(true)),
        "embed_sidecar": st.batcher.info.get("embed_sidecar"),
        "embed_mode": st.batcher.info.get("embed_mode"),
        "action_predictor_loaded": st.batcher.info.get("action_predictor_loaded").cloned().unwrap_or(json!(false)),

        "state_probe": st.batcher.info.get("state_probe").cloned().unwrap_or(json!(true)),
        "c_abi_version": st.batcher.info.get("c_abi_version").cloned().unwrap_or(json!(crate::plugin::ZF_ABI_VERSION)),
        "plugins": st.batcher.info.get("plugins").cloned().unwrap_or_else(|| json!([])),
        "tau_p1": st.cfg.tau_p1,
        "tau_p2": st.cfg.tau_p2,
        "default_spec_mode": st.cfg.default_spec.as_str(),
        "strict_tools_llguidance": st.registry.is_some(),
        "multimodal": st.mm_encoder.as_ref().map_or("off", |e| e.mode_name()),
        "latent_clipboard": st.clipboard_projector.as_ref().map(|p| p.space_id.as_str()).unwrap_or("store_only"),
        "wsp_enabled": st.wsp.is_some(),
        "wsp_version": st.wsp.as_ref().map(|w| w.lock().version()),
        "persistence": st.store.is_some(),
        "uptime_s": r2(st.started.elapsed().as_secs_f64()),
        "engine_info": st.batcher.info,
        "batcher": stats,
    }))
    .into_response()
}

async fn info(State(st): State<Arc<AppState>>) -> Response {
    let mut out = st.batcher.info.clone();
    if let Some(obj) = out.as_object_mut()
        && !obj.contains_key("action_predictor_loaded")
    {
        obj.insert("action_predictor_loaded".to_string(), json!(false));
    }
    axum::Json(out).into_response()
}

async fn metrics(State(st): State<Arc<AppState>>) -> Response {
    let m = &st.metrics;
    let stats = st.batcher.stats().await;
    let num = |v: &Value, k: &str| v.get(k).and_then(Value::as_f64).unwrap_or(0.0);
    let mut out = String::new();
    let mut line = |name: &str, help: &str, kind: &str, v: f64| {
        out.push_str(&format!("# HELP zinfer_{name} {help}\n# TYPE zinfer_{name} {kind}\nzinfer_{name} {v}\n"));
    };
    let ld = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64;
    line("requests_total", "Chat completion requests", "counter", ld(&m.requests));
    line("request_errors_total", "Failed chat completion requests", "counter", ld(&m.errors));
    line("prompt_tokens_total", "Prompt tokens processed", "counter", ld(&m.prompt_tokens));
    line("completion_tokens_total", "Completion tokens generated", "counter", ld(&m.completion_tokens));
    line("cached_tokens_total", "Prompt tokens served from the radix cache", "counter", ld(&m.cached_tokens));
    line("wsp_patches_total", "Accepted WSP patches", "counter", ld(&m.wsp_patches));
    line("wsp_rollbacks_total", "WSP rollbacks", "counter", ld(&m.wsp_rollbacks));
    line("active_sequences", "Sequences decoding", "gauge", num(&stats, "active_seqs"));
    line("prefilling_sequences", "Sequences prefilling", "gauge", num(&stats, "prefilling_seqs"));
    line("queued_requests", "Requests waiting for a slot", "gauge", num(&stats, "queued_reqs"));
    line("batched_steps_total", "Batched forward steps", "counter", num(&stats, "total_steps"));
    line("spec_accepted_tokens_total", "Accepted speculative draft tokens", "counter", num(&stats, "spec_accepted_tokens"));
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], out).into_response()
}

async fn list_models(State(st): State<Arc<AppState>>) -> Response {
    let now = now_unix();
    let mut ids: Vec<String> = MODEL_ALIASES.iter().map(|m| m.id.to_string()).collect();
    if !ids.contains(&st.cfg.model_name) {
        ids.insert(0, st.cfg.model_name.clone());
    }
    let data: Vec<Value> = ids
        .iter()
        .map(|id| {
            json!({
                "id": id,
                "object": "model",
                "created": now,
                "owned_by": "zinfer",
                "context_window": st.cfg.max_ctx,
                "max_tokens": st.cfg.default_max_tokens,
            })
        })
        .collect();
    axum::Json(json!({"object": "list", "data": data})).into_response()
}

async fn systemone(State(st): State<Arc<AppState>>, axum::Json(body): axum::Json<Value>) -> Response {
    if st.batcher.info.get("decision_sidecar").and_then(Value::as_bool) != Some(true) {
        return detail(StatusCode::SERVICE_UNAVAILABLE, "decision sidecar not loaded (pass --decision-sidecar)");
    }
    let max_len = st.cfg.max_ctx.min(65_536);
    let encoded = match crate::model::decision::encode_systemone_request(&st.tokenizer, &body, max_len) {
        Ok(e) => e,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    };
    let model_name = encoded.model_name.clone();
    match st.batcher.decide(encoded).await {
        Ok(out) => axum::Json(json!({
            "model": model_name,
            "answers": out.answers,
            "usage": {
                "input_tokens": out.input_tokens,
                "output_tokens": 0,
            },
            "timings": {
                "prefill_ms": r2(out.prefill_ms),
                "head_ms": r2(out.head_ms),
            }
        }))
        .into_response(),
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn decisions(State(st): State<Arc<AppState>>, axum::Json(body): axum::Json<Value>) -> Response {
    if st.batcher.info.get("decision_sidecar").and_then(Value::as_bool) != Some(true) {
        return detail(StatusCode::SERVICE_UNAVAILABLE, "decision sidecar not loaded (pass --decision-sidecar)");
    }
    // OpenRouter Decisions sends SystemOne `{ state, questions: { ... } }` to `/decisions`;
    // OpenAI Decisions (OMP `openai-decisions`) sends `{ input, questions: [ ... ] }` to `/v1/decisions`.
    if body.get("questions").is_some_and(Value::is_object) {
        return systemone(State(st), axum::Json(body)).await;
    }
    let (sys_body, order) = match crate::model::decision::translate_decisions_to_systemone(&body, &st.cfg.model_name) {
        Ok(v) => v,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    };
    let max_len = st.cfg.max_ctx.min(65_536);
    let encoded = match crate::model::decision::encode_systemone_request(&st.tokenizer, &sys_body, max_len) {
        Ok(e) => e,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    };
    let model_name = encoded.model_name.clone();
    match st.batcher.decide(encoded).await {
        Ok(out) => {
            let answers = crate::model::decision::format_decisions_answers(&order, &out.answers);
            axum::Json(json!({
                "object": "decisions",
                "model": model_name,
                "answers": answers,
                "usage": {
                    "input_tokens": out.input_tokens,
                    "output_tokens": 0,
                },
                "timings": {
                    "prefill_ms": r2(out.prefill_ms),
                    "head_ms": r2(out.head_ms),
                }
            }))
            .into_response()
        }
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

fn parse_spotlight_image_item(v: &Value, allow_local: bool) -> anyhow::Result<crate::model::mm::MediaItem> {
    use base64::Engine as _;
    use crate::model::mm::{MediaItem, MediaKind, MediaSource};
    let s = if let Some(s) = v.as_str() {
        s
    } else if let Some(u) = v.get("url").or_else(|| v.get("image_url").and_then(|x| x.get("url"))).and_then(Value::as_str) {
        u
    } else if let Some(p) = v.get("path").and_then(Value::as_str) {
        p
    } else {
        anyhow::bail!("image entry must be a data URI, base64 string, local path, or {{url|path}} object");
    };
    if let Some(rest) = s.strip_prefix("data:") {
        let (meta, payload) = rest.split_once(',').ok_or_else(|| anyhow::anyhow!("malformed data URI"))?;
        let mime = meta.split(';').next().unwrap_or("image/png").to_string();
        let data = base64::engine::general_purpose::STANDARD
            .decode(payload.trim())
            .map_err(|e| anyhow::anyhow!("invalid base64 image data URI: {e}"))?;
        return Ok(MediaItem { kind: MediaKind::Image, source: MediaSource::Bytes { mime, data } });
    }
    if s.starts_with('/') || s.starts_with("file://") {
        let path = s.strip_prefix("file://").unwrap_or(s).to_string();
        anyhow::ensure!(allow_local, "local image paths require --allow-local-media");
        return Ok(MediaItem { kind: MediaKind::Image, source: MediaSource::LocalPath { path } });
    }
    let data = base64::engine::general_purpose::STANDARD
        .decode(s.trim())
        .map_err(|e| anyhow::anyhow!("image string must be data URI, base64, or allowed local path: {e}"))?;
    Ok(MediaItem { kind: MediaKind::Image, source: MediaSource::Bytes { mime: "image/png".into(), data } })
}

async fn maybe_encode_spotlight_mm(
    st: &Arc<AppState>,
    body: &Value,
) -> anyhow::Result<Option<(crate::model::mm::MultimodalInputs, Vec<u32>, Vec<crate::model::spotlight::VisionGridSpec>)>> {
    let mut items = Vec::new();
    if let Some(img) = body.get("image") {
        items.push(parse_spotlight_image_item(img, st.cfg.allow_local_media)?);
    }
    if let Some(arr) = body.get("images").and_then(Value::as_array) {
        for item in arr {
            items.push(parse_spotlight_image_item(item, st.cfg.allow_local_media)?);
        }
    }
    if items.is_empty() {
        return Ok(None);
    }
    let enc = st
        .mm_encoder
        .clone()
        .ok_or_else(|| anyhow::anyhow!("image spotlight requires multimodal encoder (--native-mm or --mm-sidecar-url)"))?;
    tokio::task::spawn_blocking(move || {
        let encoded = enc.encode(&items)?;
        let grids_thw: Vec<Option<[i32; 3]>> = encoded.iter().map(|e| e.grid_thw).collect();
        let mut placeholder_ids = Vec::with_capacity(encoded.len() * 3);
        for _ in &encoded {
            placeholder_ids.push(crate::model::mm::VISION_START_ID);
            placeholder_ids.push(crate::model::mm::IMAGE_PAD_ID);
            placeholder_ids.push(crate::model::mm::VISION_END_ID);
        }
        let (expanded_ids, mm) = crate::model::mm::expand_and_build_mm_inputs(
            &placeholder_ids,
            &encoded,
            enc.hidden_size(),
            crate::model::mm::QWEN4_SPATIAL_MERGE_SIZE,
        )?;
        let grids = crate::model::spotlight::build_vision_grids(&mm.spans, &grids_thw);
        Ok(Some((mm, expanded_ids, grids)))
    })
    .await
    .map_err(|e| anyhow::anyhow!("mm spotlight encode join error: {e}"))?
}

fn format_spotlight_json(
    req: &crate::model::spotlight::SpotlightRequest,
    out: &crate::model::spotlight::SpotlightOutput,
) -> Value {
    let span_meta: Vec<Value> = req
        .spans
        .iter()
        .map(|s| {
            let mut m = Map::new();
            m.insert("index".into(), json!(s.index));
            if let Some(ref lbl) = s.label {
                m.insert("label".into(), json!(lbl));
            }
            if let Some(ln) = s.line_no {
                m.insert("line".into(), json!(ln));
            }
            m.insert("tokens".into(), json!(s.tok_end.saturating_sub(s.tok_start)));
            Value::Object(m)
        })
        .collect();
    let results: Vec<Value> = req
        .queries
        .iter()
        .enumerate()
        .map(|(qi, q)| {
            let scores = out.query_scores.get(qi).cloned().unwrap_or_default();
            let raw = out.query_raw_scores.get(qi).cloned().unwrap_or_default();
            let mut ranked: Vec<usize> = (0..scores.len()).collect();
            ranked.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
            let top_k: Vec<Value> = ranked
                .iter()
                .take(10)
                .map(|&idx| {
                    let mut entry = json!({
                        "index": idx,
                        "score": (f64::from(scores[idx]) * 10000.0).round() / 10000.0,
                        "raw_score": raw.get(idx).copied().unwrap_or(0.0),
                    });
                    if let Some(sp) = req.spans.get(idx) {
                        if let Some(ln) = sp.line_no {
                            entry["line"] = json!(ln);
                        }
                        if let Some(ref lbl) = sp.label {
                            entry["label"] = json!(lbl);
                        }
                    }
                    entry
                })
                .collect();
            let mut item = json!({
                "query_index": qi,
                "query": q.query,
                "scores": scores,
                "raw_scores": raw,
                "top_k": top_k,
            });
            if let Some(vh) = out.vision_heatmaps.get(qi)
                && !vh.is_empty()
            {
                item["vision_heatmaps"] = json!(vh);
            }
            if let Some(ref ts) = out.token_scores
                && let Some(tvec) = ts.get(qi)
            {
                item["token_scores"] = json!(tvec);
            }
            item
        })
        .collect();
    let mut payload = json!({
        "object": "spotlight",
        "model": req.model_name,
        "depth": req.depth.as_label(),
        "signal": req.signal.as_str(),
        "layers_run": out.layers_run,
        "total_layers": out.total_layers,
        "scores": out.query_scores.first().cloned().unwrap_or_default(),
        "raw_scores": out.query_raw_scores.first().cloned().unwrap_or_default(),
        "results": results,
        "spans": span_meta,
        "usage": {
            "input_tokens": out.input_tokens,
            "context_tokens": out.context_tokens,
            "output_tokens": 0,
        },
        "timings": {
            "prefill_ms": r2(out.prefill_ms),
            "score_ms": r2(out.score_ms),
        }
    });
    if let Some(vh0) = out.vision_heatmaps.first()
        && !vh0.is_empty()
    {
        payload["vision_heatmaps"] = json!(vh0);
    }
    if let Some(ref folded) = out.folded {
        payload["folded"] = json!(folded);
    }
    if let Some(ref ph) = out.per_head_scores {
        payload["per_head_scores"] = json!(ph);
    }
    payload
}

async fn spotlight(State(st): State<Arc<AppState>>, axum::Json(body): axum::Json<Value>) -> Response {
    let mm_pre = match maybe_encode_spotlight_mm(&st, &body).await {
        Ok(v) => v,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    };
    let req = match crate::model::spotlight::encode_spotlight_request(
        &st.tokenizer,
        &body,
        &st.cfg.model_name,
        st.cfg.max_ctx,
        mm_pre,
    ) {
        Ok(r) => r,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    };
    let req_for_fmt = req.clone();
    match st.batcher.spotlight(req).await {
        Ok(out) => axum::Json(format_spotlight_json(&req_for_fmt, &out)).into_response(),
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn spotlight_lines(State(st): State<Arc<AppState>>, axum::Json(body): axum::Json<Value>) -> Response {
    let (req, lines, opts) = match crate::model::spotlight::encode_spotlight_lines_request(
        &st.tokenizer,
        &body,
        &st.cfg.model_name,
        st.cfg.max_ctx,
    ) {
        Ok(v) => v,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    };
    let req_for_fmt = req.clone();
    match st.batcher.spotlight(req).await {
        Ok(out) => axum::Json(crate::model::spotlight::format_spotlight_lines_json(&lines, &req_for_fmt, &out, &opts)).into_response(),
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn rerank(State(st): State<Arc<AppState>>, axum::Json(body): axum::Json<Value>) -> Response {
    let (req, docs, top_n, return_documents) = match crate::model::spotlight::encode_rerank_request(
        &st.tokenizer,
        &body,
        &st.cfg.model_name,
        st.cfg.max_ctx,
    ) {
        Ok(v) => v,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
    };
    let model = req.model_name.clone();
    let depth_lbl = req.depth.as_label();
    let sig_lbl = req.signal.as_str();
    match st.batcher.spotlight(req).await {
        Ok(out) => {
            let scores = out.query_scores.first().cloned().unwrap_or_default();
            let raw = out.query_raw_scores.first().cloned().unwrap_or_default();
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));
            let limit = top_n.unwrap_or(order.len()).min(order.len());
            let results: Vec<Value> = order[..limit]
                .iter()
                .map(|&idx| {
                    let mut item = json!({
                        "index": idx,
                        "relevance_score": scores[idx],
                        "raw_score": raw.get(idx).copied().unwrap_or(0.0),
                    });
                    if return_documents
                        && let Some(doc) = docs.get(idx)
                    {
                        item["document"] = json!({"text": doc});
                    }
                    item
                })
                .collect();
            axum::Json(json!({
                "object": "list",
                "model": model,
                "depth": depth_lbl,
                "signal": sig_lbl,
                "layers_run": out.layers_run,
                "total_layers": out.total_layers,
                "results": results,
                "usage": {
                    "input_tokens": out.input_tokens,
                    "output_tokens": 0,
                },
                "timings": {
                    "prefill_ms": r2(out.prefill_ms),
                    "score_ms": r2(out.score_ms),
                }
            }))
            .into_response()
        }
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn embeddings(State(st): State<Arc<AppState>>, axum::Json(body): axum::Json<Value>) -> Response {
    let obj = match body.as_object() {
        Some(m) => m,
        None => return detail(StatusCode::UNPROCESSABLE_ENTITY, "embeddings request body must be a JSON object"),
    };
    let model_name = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&st.cfg.model_name)
        .to_string();
    let mode = match obj.get("mode").and_then(Value::as_str) {
        Some(s) => match crate::model::spotlight::EmbedMode::parse_str(s) {
            Ok(m) => m,
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        None => crate::model::spotlight::EmbedMode::Auto,
    };
    let stop_layer = obj.get("stop_layer").and_then(Value::as_u64).map(|v| v as usize);
    let loop_steps = obj
        .get("loop_steps")
        .or_else(|| obj.get("rdr_loops"))
        .and_then(Value::as_u64)
        .map(|v| v as usize);
    let dimensions = obj.get("dimensions").and_then(Value::as_u64).map(|v| v as usize);
    let return_zlc1 = obj.get("return_zlc1").and_then(Value::as_bool).unwrap_or(false);
    let zlc1_format = match obj.get("zlc1_format").and_then(Value::as_str) {
        Some(s) => match crate::model::clipboard::ClipboardFormat::parse(s) {
            Ok(f) => f,
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        None => crate::model::clipboard::ClipboardFormat::Q4rht,
    };

    let input_val = match obj.get("input") {
        Some(v) => v,
        None => return detail(StatusCode::UNPROCESSABLE_ENTITY, "missing required field `input`"),
    };
    let mut texts: Vec<String> = Vec::new();
    let mut pretokenized: Vec<Vec<u32>> = Vec::new();
    if let Some(s) = input_val.as_str() {
        texts.push(s.to_string());
    } else if let Some(arr) = input_val.as_array() {
        if arr.is_empty() {
            return detail(StatusCode::UNPROCESSABLE_ENTITY, "`input` array must be non-empty");
        }
        if arr.iter().all(Value::is_u64) {
            pretokenized.push(arr.iter().filter_map(Value::as_u64).map(|x| x as u32).collect());
        } else {
            for (i, item) in arr.iter().enumerate() {
                if let Some(s) = item.as_str() {
                    texts.push(s.to_string());
                } else {
                    return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("input[{i}] must be a string"));
                }
            }
        }
    } else {
        return detail(StatusCode::UNPROCESSABLE_ENTITY, "`input` must be a string, string[], or token id[]");
    }

    let mut inputs = pretokenized;
    for t in &texts {
        match st.tokenizer.encode(t.as_str(), false) {
            Ok(enc) => {
                let ids = enc.get_ids().to_vec();
                if ids.is_empty() || ids.len() > st.cfg.max_ctx {
                    return detail(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        format!("input token length {} out of 1..={}", ids.len(), st.cfg.max_ctx),
                    );
                }
                inputs.push(ids);
            }
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("tokenize error: {e}")),
        }
    }

    let req = crate::model::spotlight::EmbedRequest {
        model_name: model_name.clone(),
        inputs,
        mode,
        stop_layer,
        loop_steps,
        dimensions,
        return_zlc1,
        zlc1_format,
    };
    match st.batcher.embed(req).await {
        Ok(out) => {
            let data: Vec<Value> = out
                .items
                .into_iter()
                .map(|it| {
                    let mut entry = json!({
                        "object": "embedding",
                        "index": it.index,
                        "embedding": it.embedding,
                    });
                    if let Some(z) = it.zlc1 {
                        entry["zlc1"] = json!(z);
                    }
                    entry
                })
                .collect();
            axum::Json(json!({
                "object": "list",
                "model": model_name,
                "mode": out.resolved_mode,
                "space_id": out.space_id,
                "dimensions": out.dimensions,
                "layers_run": out.layers_run,
                "loop_steps_used": out.loop_steps_used,
                "data": data,
                "usage": {
                    "prompt_tokens": out.input_tokens,
                    "total_tokens": out.input_tokens,
                    "output_tokens": 0,
                },
                "timings": {
                    "prefill_ms": r2(out.prefill_ms),
                }
            }))
            .into_response()
        }
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

fn parse_f32_vec(v: &Value, field: &str) -> Result<Vec<f32>, String> {
    let arr = v.as_array().ok_or_else(|| format!("{field} must be an array of numbers"))?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let f = item
            .as_f64()
            .ok_or_else(|| format!("{field}[{i}] must be a number"))? as f32;
        if !f.is_finite() {
            return Err(format!("{field}[{i}] must be finite"));
        }
        out.push(f);
    }
    Ok(out)
}

async fn action_predict(State(st): State<Arc<AppState>>, axum::Json(body): axum::Json<Value>) -> Response {
    let obj = match body.as_object() {
        Some(m) => m,
        None => return detail(StatusCode::BAD_REQUEST, "action_predict request body must be a JSON object"),
    };

    // Enforce hard Qwen4/Hua-35B stochastic sampling floor: temperature >= 0.6 (default 1.0, NEVER greedy 0.0).
    let raw_temp: Option<f32> = match obj.get("temperature") {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => match n.as_f64() {
            Some(x) if x.is_finite() => Some(x as f32),
            _ => return detail(StatusCode::BAD_REQUEST, "temperature must be a finite number >= 0.6"),
        },
        _ => return detail(StatusCode::BAD_REQUEST, "temperature must be a number >= 0.6"),
    };
    let temperature = match crate::model::action_predictor::validate_sampling_temperature(raw_temp) {
        Ok(t) => t,
        Err(e) => return detail(StatusCode::BAD_REQUEST, e.to_string()),
    };

    // Extract prompt or messages -> (token IDs, optional multimodal ViT/audio inputs).
    // Mission #64 P1: When `messages` includes `image_url` / `video_url` / `input_audio` parts
    // and `--native-mm` (or `--mm-sidecar-url`) is enabled, run the exact same multimodal
    // extraction + ViT/audio encoding + pad-expansion pipeline as `/v1/chat/completions`.
    let (tokens, mm): (Vec<u32>, Option<Arc<crate::model::mm::MultimodalInputs>>) =
        if let Some(msgs_val) = obj.get("messages").filter(|v| !v.is_null()) {
            let raw_msgs = match msgs_val.as_array() {
                Some(a) if !a.is_empty() => a,
                _ => return detail(StatusCode::BAD_REQUEST, "`messages` must be a non-empty array"),
            };
            let extracted = openai::extract_multimodal_messages(raw_msgs);
            if !st.cfg.allow_local_media
                && extracted
                    .media
                    .iter()
                    .any(|m| matches!(m.source, crate::model::mm::MediaSource::LocalPath { .. }))
            {
                return detail(
                    StatusCode::BAD_REQUEST,
                    "file:// media URLs are only permitted on loopback servers",
                );
            }
            let st2 = st.clone();
            let msgs = extracted.messages;
            let media_items = extracted.media;
            let opts = TemplateOptions {
                add_generation_prompt: true,
                ..Default::default()
            };
            match tokio::task::spawn_blocking(
                move || -> anyhow::Result<(Vec<u32>, Option<Arc<crate::model::mm::MultimodalInputs>>)> {
                    let rendered = chat_template::render(&msgs, None, &opts)
                        .map_err(|e| anyhow::anyhow!("chat_template error: {e}"))?;
                    let mut ids = st2
                        .tokenizer
                        .encode(rendered.as_str(), false)
                        .map_err(|e| anyhow::anyhow!("tokenize error: {e}"))?
                        .get_ids()
                        .to_vec();
                    let mut mm_opt: Option<crate::model::mm::MultimodalInputs> = None;
                    if !media_items.is_empty()
                        && let Some(enc) = &st2.mm_encoder
                    {
                        let encoded = enc.encode(&media_items)?;
                        let (expanded_ids, mm_in) = crate::model::mm::expand_and_build_mm_inputs(
                            &ids,
                            &encoded,
                            enc.hidden_size(),
                            crate::model::mm::QWEN4_SPATIAL_MERGE_SIZE,
                        )?;
                        ids = expanded_ids;
                        mm_opt = Some(mm_in);
                    }
                    Ok((ids, mm_opt.map(Arc::new)))
                },
            )
            .await
            {
                Ok(Ok(pair)) => pair,
                Ok(Err(e)) => return detail(StatusCode::BAD_REQUEST, e.to_string()),
                Err(e) => return detail(StatusCode::INTERNAL_SERVER_ERROR, format!("action_predict encode join error: {e}")),
            }
        } else if let Some(prompt_val) = obj.get("prompt").filter(|v| !v.is_null()) {
            let ids = if let Some(s) = prompt_val.as_str() {
                match st.tokenizer.encode(s, false) {
                    Ok(enc) => enc.get_ids().to_vec(),
                    Err(e) => return detail(StatusCode::BAD_REQUEST, format!("tokenize error: {e}")),
                }
            } else if let Some(arr) = prompt_val.as_array() {
                if arr.is_empty() || !arr.iter().all(Value::is_u64) {
                    return detail(StatusCode::BAD_REQUEST, "`prompt` token array must be non-empty unsigned integers");
                }
                arr.iter().filter_map(Value::as_u64).map(|x| x as u32).collect()
            } else {
                return detail(StatusCode::BAD_REQUEST, "`prompt` must be a string or token id array");
            };
            (ids, None)
        } else {
            return detail(StatusCode::BAD_REQUEST, "missing required field `prompt` or `messages`");
        };

    if tokens.is_empty() || tokens.len() > st.cfg.max_ctx {
        return detail(
            StatusCode::BAD_REQUEST,
            format!("input token length {} out of 1..={}", tokens.len(), st.cfg.max_ctx),
        );
    }

    let action_id = match obj.get("action_id") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_u64() {
            Some(u) => Some(u as usize),
            None => return detail(StatusCode::BAD_REQUEST, "`action_id` must be a non-negative integer"),
        },
    };
    let control = match obj.get("control").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match parse_f32_vec(v, "control") {
            Ok(c) => Some(c),
            Err(e) => return detail(StatusCode::BAD_REQUEST, e),
        },
    };
    let candidate_actions = match obj.get("candidate_actions").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match v.as_array() {
            Some(arr) => {
                let mut cands = Vec::with_capacity(arr.len());
                for (i, item) in arr.iter().enumerate() {
                    match item.as_u64() {
                        Some(u) => cands.push(u as usize),
                        None => return detail(StatusCode::BAD_REQUEST, format!("candidate_actions[{i}] must be a non-negative integer")),
                    }
                }
                Some(cands)
            }
            None => return detail(StatusCode::BAD_REQUEST, "`candidate_actions` must be an array of integers"),
        },
    };
    let candidate_controls = match obj.get("candidate_controls").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match v.as_array() {
            Some(arr) => {
                let mut ctrls = Vec::with_capacity(arr.len());
                for (i, item) in arr.iter().enumerate() {
                    match parse_f32_vec(item, &format!("candidate_controls[{i}]")) {
                        Ok(c) => ctrls.push(c),
                        Err(e) => return detail(StatusCode::BAD_REQUEST, e),
                    }
                }
                Some(ctrls)
            }
            None => return detail(StatusCode::BAD_REQUEST, "`candidate_controls` must be an array of float arrays"),
        },
    };
    let z_goal = match obj.get("z_goal").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match parse_f32_vec(v, "z_goal") {
            Ok(g) => Some(g),
            Err(e) => return detail(StatusCode::BAD_REQUEST, e),
        },
    };
    let session_id = obj
        .get("session_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let prev_action_id = match obj.get("prev_action_id") {
        None | Some(Value::Null) => None,
        Some(v) => match v.as_u64() {
            Some(u) => Some(u as usize),
            None => return detail(StatusCode::BAD_REQUEST, "`prev_action_id` must be a non-negative integer"),
        },
    };
    let prev_control = match obj.get("prev_control").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match parse_f32_vec(v, "prev_control") {
            Ok(c) => Some(c),
            Err(e) => return detail(StatusCode::BAD_REQUEST, e),
        },
    };
    let vision_state = match obj.get("vision_state").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match parse_f32_vec(v, "vision_state") {
            Ok(vs) => Some(vs),
            Err(e) => return detail(StatusCode::BAD_REQUEST, e),
        },
    };
    let vision_grid = match obj.get("vision_grid").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match parse_f32_vec(v, "vision_grid") {
            Ok(vg) => Some(vg),
            Err(e) => return detail(StatusCode::BAD_REQUEST, e),
        },
    };
    let hotspot = match obj.get("hotspot").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match parse_f32_vec(v, "hotspot") {
            Ok(h) => Some(h),
            Err(e) => return detail(StatusCode::BAD_REQUEST, e),
        },
    };
    let flow_noise = match obj.get("flow_noise").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => match parse_f32_vec(v, "flow_noise") {
            Ok(n) => Some(n),
            Err(e) => return detail(StatusCode::BAD_REQUEST, e),
        },
    };
    let seed = obj.get("seed").and_then(Value::as_u64);

    let req = crate::model::action_predictor::ActionPredictRequest {
        tokens,
        mm,
        action_id,
        control,
        candidate_actions,
        candidate_controls,
        z_goal,
        session_id,
        prev_action_id,
        prev_control,
        vision_state,
        vision_grid,
        hotspot,
        flow_noise,
        temperature,
        seed,
    };

    match st.batcher.action_predict(req).await {
        Ok(out) => axum::Json(out).into_response(),
        Err(e) => {
            let msg = e.to_string();
            let status = if msg.contains("not loaded") {
                StatusCode::SERVICE_UNAVAILABLE
            } else if msg.contains("out of range") || msg.contains("len ") || msg.contains("temperature") {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            detail(status, msg)
        }
    }
}

async fn state_probe(State(st): State<Arc<AppState>>, axum::Json(body): axum::Json<Value>) -> Response {
    let obj = match body.as_object() {
        Some(m) => m,
        None => return detail(StatusCode::UNPROCESSABLE_ENTITY, "state/probe body must be a JSON object"),
    };
    let model_name = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&st.cfg.model_name)
        .to_string();
    let depth = match obj.get("depth") {
        Some(v) => match crate::model::spotlight::SpotlightDepth::parse_value(v) {
            Ok(d) => d,
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        None => crate::model::spotlight::SpotlightDepth::Low,
    };
    let include_embedding = obj.get("include_embedding").and_then(Value::as_bool).unwrap_or(false);
    let embed_mode = match obj.get("embed_mode").and_then(Value::as_str) {
        Some(s) => match crate::model::spotlight::EmbedMode::parse_str(s) {
            Ok(m) => m,
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        None => crate::model::spotlight::EmbedMode::Auto,
    };
    let embed_dimensions = obj.get("embed_dimensions").and_then(Value::as_u64).map(|v| v as usize);
    let return_zlc1 = obj.get("return_zlc1").and_then(Value::as_bool).unwrap_or(false);
    let include_latent_signals = obj.get("include_latent_signals").and_then(Value::as_bool).unwrap_or(true);

    let has_spotlight_inputs = obj.contains_key("lines")
        || obj.contains_key("text")
        || obj.contains_key("chunks")
        || obj.contains_key("documents")
        || obj.contains_key("turns")
        || obj.contains_key("image")
        || obj.contains_key("images");

    let spotlight_req = if has_spotlight_inputs {
        let mm_pre = match maybe_encode_spotlight_mm(&st, &body).await {
            Ok(v) => v,
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        };
        match crate::model::spotlight::encode_spotlight_request(&st.tokenizer, &body, &model_name, st.cfg.max_ctx, mm_pre) {
            Ok(r) => Some(r),
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        }
    } else {
        None
    };

    let mut decision_order: Option<Vec<String>> = None;
    let decision_rec = if let Some(qs) = obj.get("questions") {
        if st.batcher.info.get("decision_sidecar").and_then(Value::as_bool) != Some(true) {
            return detail(StatusCode::SERVICE_UNAVAILABLE, "questions requested on state/probe but decision sidecar not loaded");
        }
        let max_len = st.cfg.max_ctx.min(65_536);
        if qs.is_object() {
            let dec_body = json!({
                "model": model_name,
                "state": obj.get("state").cloned().unwrap_or_else(|| {
                    obj.get("text").cloned().unwrap_or_else(|| json!(""))
                }),
                "questions": qs,
            });
            match crate::model::decision::encode_systemone_request(&st.tokenizer, &dec_body, max_len) {
                Ok(e) => Some(e),
                Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
            }
        } else {
            let dec_body = json!({
                "model": model_name,
                "input": obj.get("input").or_else(|| obj.get("state")).or_else(|| obj.get("text")).cloned().unwrap_or_else(|| json!("")),
                "questions": qs,
            });
            match crate::model::decision::translate_decisions_to_systemone(&dec_body, &model_name) {
                Ok((sys_b, ord)) => {
                    decision_order = Some(ord);
                    match crate::model::decision::encode_systemone_request(&st.tokenizer, &sys_b, max_len) {
                        Ok(e) => Some(e),
                        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
                    }
                }
                Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
            }
        }
    } else {
        None
    };

    let raw_tokens = if spotlight_req.is_none() && decision_rec.is_none() {
        let s = obj
            .get("input")
            .or_else(|| obj.get("state"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if s.is_empty() {
            return detail(StatusCode::UNPROCESSABLE_ENTITY, "state/probe requires spotlight inputs, questions, or input/state text");
        }
        match st.tokenizer.encode(s, false) {
            Ok(enc) => Some(enc.get_ids().to_vec()),
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("tokenize error: {e}")),
        }
    } else {
        None
    };

    let plugins: Vec<String> = obj
        .get("plugins")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).map(ToString::to_string).collect())
        .unwrap_or_default();
    let plugin_params_json = obj.get("plugin_params").map(|v| {
        if let Some(s) = v.as_str() { s.to_string() } else { v.to_string() }
    });
    let spot_for_fmt = spotlight_req.clone();
    let req = crate::model::spotlight::StateProbeRequest {
        model_name: model_name.clone(),
        spotlight: spotlight_req,
        decision: decision_rec,
        include_embedding,
        embed_mode,
        embed_dimensions,
        return_zlc1,
        include_latent_signals,
        raw_tokens,
        depth,
        plugins,
        plugin_params_json,
    };

    match st.batcher.state_probe(req).await {
        Ok(out) => {
            let mut resp = json!({
                "object": "state_probe",
                "model": model_name,
                "layers_run": out.layers_run,
                "total_layers": out.total_layers,
                "usage": {
                    "input_tokens": out.input_tokens,
                    "output_tokens": 0,
                },
                "timings": {
                    "prefill_ms": r2(out.prefill_ms),
                    "total_ms": r2(out.total_ms),
                }
            });
            if let (Some(sreq), Some(sout)) = (&spot_for_fmt, &out.spotlight) {
                resp["spotlight"] = format_spotlight_json(sreq, sout);
            }
            if let Some(dout) = out.decision {
                let answers = if let Some(ord) = decision_order {
                    json!(crate::model::decision::format_decisions_answers(&ord, &dout.answers))
                } else {
                    Value::Object(dout.answers)
                };
                resp["decision"] = json!({
                    "answers": answers,
                    "timings": { "prefill_ms": r2(dout.prefill_ms), "head_ms": r2(dout.head_ms) }
                });
            }
            if let Some(emb) = out.embedding {
                resp["embedding"] = json!({
                    "space_id": out.embedding_space,
                    "dimensions": emb.embedding.len(),
                    "vector": emb.embedding,
                    "zlc1": emb.zlc1,
                });
            }
            if let Some(sig) = out.latent_signals {
                resp["latent_signals"] = json!(sig);
            }
            if !out.plugins.is_empty() {
                resp["plugins"] = json!(out.plugins);
            }
            axum::Json(resp).into_response()
        }
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn list_plugins(State(st): State<Arc<AppState>>) -> Response {
    axum::Json(json!({
        "object": "list",
        "c_abi_version": crate::plugin::ZF_ABI_VERSION,
        "plugins": st.batcher.info.get("plugins").cloned().unwrap_or_else(|| json!([])),
    }))
    .into_response()
}

async fn invoke_plugin(
    State(st): State<Arc<AppState>>,
    AxumPath(name): AxumPath<String>,
    axum::Json(body): axum::Json<Value>,
) -> Response {
    let obj = match body.as_object() {
        Some(m) => m,
        None => return detail(StatusCode::UNPROCESSABLE_ENTITY, "plugin invoke body must be a JSON object"),
    };
    let depth = match obj.get("depth") {
        Some(v) => match crate::model::spotlight::SpotlightDepth::parse_value(v) {
            Ok(d) => d,
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        None => crate::model::spotlight::SpotlightDepth::Low,
    };
    let explicit_stop_layer = obj.get("stop_layer").and_then(Value::as_u64).map(|v| v as usize);
    let include_hidden = obj.get("include_hidden").and_then(Value::as_bool).unwrap_or(true);
    let include_embedding = obj.get("include_embedding").and_then(Value::as_bool).unwrap_or(false);
    let embed_mode = match obj.get("embed_mode").and_then(Value::as_str) {
        Some(s) => match crate::model::spotlight::EmbedMode::parse_str(s) {
            Ok(m) => m,
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        },
        None => crate::model::spotlight::EmbedMode::Auto,
    };
    let include_latent_signals = obj.get("include_latent_signals").and_then(Value::as_bool).unwrap_or(true);
    let params_json = obj.get("params").map(|v| if let Some(s) = v.as_str() { s.to_string() } else { v.to_string() });

    let has_spotlight = obj.contains_key("query")
        || obj.contains_key("queries")
        || obj.contains_key("image")
        || obj.contains_key("images")
        || obj.contains_key("lines")
        || obj.contains_key("chunks")
        || obj.contains_key("turns");
    let (spotlight, context_ids) = if has_spotlight {
        let mm_pre = match maybe_encode_spotlight_mm(&st, &body).await {
            Ok(v) => v,
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        };
        match crate::model::spotlight::encode_spotlight_request(
            &st.tokenizer,
            &body,
            &st.cfg.model_name,
            st.cfg.max_ctx,
            mm_pre,
        ) {
            Ok(sreq) => {
                let ids = sreq.context_ids.clone();
                (Some(sreq), ids)
            }
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()),
        }
    } else if let Some(toks) = obj.get("tokens").and_then(Value::as_array) {
        let ids: Vec<u32> = toks.iter().filter_map(Value::as_u64).map(|x| x as u32).collect();
        if ids.is_empty() {
            return detail(StatusCode::UNPROCESSABLE_ENTITY, "`tokens` must be non-empty");
        }
        (None, ids)
    } else if let Some(txt) = obj.get("text").or_else(|| obj.get("input")).and_then(Value::as_str) {
        match st.tokenizer.encode(txt, false) {
            Ok(enc) => {
                let ids = enc.get_ids().to_vec();
                if ids.is_empty() {
                    return detail(StatusCode::UNPROCESSABLE_ENTITY, "text tokenized to 0 tokens");
                }
                (None, ids)
            }
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("tokenize error: {e}")),
        }
    } else {
        return detail(StatusCode::UNPROCESSABLE_ENTITY, "plugin invoke requires text/input/tokens/lines/image");
    };

    let req = crate::plugin::PluginInvokeRequest {
        plugin_name: name,
        context_ids,
        spotlight,
        depth,
        explicit_stop_layer,
        include_hidden,
        include_embedding,
        embed_mode,
        include_latent_signals,
        params_json,
    };
    match st.batcher.invoke_plugin(req).await {
        Ok(out) => axum::Json(json!({
            "object": "plugin_result",
            "plugin": out.plugin_name,
            "values": out.values,
            "output": out.output,
            "layers_run": out.layers_run,
            "usage": { "output_tokens": 0 },
            "timings": {
                "prefill_ms": r2(out.prefill_ms),
                "plugin_ms": r2(out.plugin_ms),
            }
        }))
        .into_response(),
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}
// ------------------------------------------------------------------------------------------
// WSP runtime
// ------------------------------------------------------------------------------------------

fn wsp_error(e: WspError) -> Response {
    let status = match e {
        WspError::Invalid(_) => StatusCode::UNPROCESSABLE_ENTITY,
        WspError::Guard(_) => StatusCode::CONFLICT,
        WspError::NotFound(_) => StatusCode::NOT_FOUND,
    };
    detail(status, e.to_string())
}

fn json_body(body: &Bytes) -> Result<Value, Response> {
    if body.is_empty() {
        return Ok(json!({}));
    }
    serde_json::from_slice(body).map_err(|e| detail(StatusCode::UNPROCESSABLE_ENTITY, format!("invalid JSON: {e}")))
}

async fn wsp_inspect(State(st): State<Arc<AppState>>) -> Response {
    let Some(w) = &st.wsp else { return detail(StatusCode::NOT_FOUND, "WSP runtime disabled (bundle has no CRAM loop modules)") };
    let mut v = w.lock().inspect();
    if let (Some(store), Some(o)) = (&st.store, v.as_object_mut()) {
        o.insert("persisted_audit".into(), json!(store.wsp_audit(16).unwrap_or_default()));
    }
    axum::Json(v).into_response()
}

async fn wsp_patch(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let Some(w) = &st.wsp else { return detail(StatusCode::NOT_FOUND, "WSP runtime disabled (bundle has no CRAM loop modules)") };
    let v = match json_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let res = w.lock().apply_patch(&v);
    match res {
        Ok(out) => {
            if !out.dry_run {
                st.metrics.wsp_patches.fetch_add(1, Ordering::Relaxed);
                if let Some(store) = &st.store {
                    let _ = store.log_wsp_event(out.version, "patch", &v);
                }
            }
            axum::Json(json!({"ok": true, "outcome": out})).into_response()
        }
        Err(e) => wsp_error(e),
    }
}

async fn wsp_rollback(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let Some(w) = &st.wsp else { return detail(StatusCode::NOT_FOUND, "WSP runtime disabled (bundle has no CRAM loop modules)") };
    let v = match json_body(&body) {
        Ok(v) => v,
        Err(r) => return r,
    };
    let res = w.lock().rollback(&v);
    match res {
        Ok(version) => {
            st.metrics.wsp_rollbacks.fetch_add(1, Ordering::Relaxed);
            if let Some(store) = &st.store {
                let _ = store.log_wsp_event(version, "rollback", &v);
            }
            axum::Json(json!({"ok": true, "version": version})).into_response()
        }
        Err(e) => wsp_error(e),
    }
}

// ------------------------------------------------------------------------------------------
// Preferences / playbook
// ------------------------------------------------------------------------------------------

async fn get_preferences(State(st): State<Arc<AppState>>) -> Response {
    let prefs = st.store.as_ref().map(|s| s.list_preferences().unwrap_or_default()).unwrap_or_default();
    axum::Json(json!({"preferences": prefs})).into_response()
}

async fn add_preference(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let Ok(v) = serde_json::from_slice::<Value>(&body) else { return detail(StatusCode::UNPROCESSABLE_ENTITY, "invalid JSON body") };
    let Some(store) = &st.store else { return detail(StatusCode::BAD_REQUEST, "persistence disabled (--db)") };
    let g = |k: &str, d: &str| v.get(k).and_then(Value::as_str).unwrap_or(d).to_string();
    let Some(pattern) = v.get("pattern").and_then(Value::as_str) else {
        return detail(StatusCode::UNPROCESSABLE_ENTITY, "field required: pattern");
    };
    match store.add_preference(&g("category", "workflow"), pattern, &g("policy", "allow"), &g("note", "")) {
        Ok(id) => axum::Json(json!({"id": id, "ok": true})).into_response(),
        Err(e) => detail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

async fn search_playbook(State(st): State<Arc<AppState>>, Query(q): Query<HashMap<String, String>>) -> Response {
    let Some(store) = &st.store else { return detail(StatusCode::BAD_REQUEST, "persistence disabled (--db)") };
    let limit = q.get("limit").and_then(|l| l.parse().ok()).unwrap_or(20);
    let res = match q.get("q").filter(|s| !s.trim().is_empty()) {
        Some(query) => store.search_playbook(query, limit),
        None => store.list_playbook(),
    };
    match res {
        Ok(entries) => axum::Json(json!({"entries": entries})).into_response(),
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    }
}

async fn add_playbook(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let Ok(v) = serde_json::from_slice::<Value>(&body) else { return detail(StatusCode::UNPROCESSABLE_ENTITY, "invalid JSON body") };
    let Some(store) = &st.store else { return detail(StatusCode::BAD_REQUEST, "persistence disabled (--db)") };
    let (Some(title), Some(text)) = (v.get("title").and_then(Value::as_str), v.get("body").and_then(Value::as_str)) else {
        return detail(StatusCode::UNPROCESSABLE_ENTITY, "fields required: title, body");
    };
    let tags: Vec<String> = v
        .get("tags")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|t| t.as_str().map(String::from)).collect())
        .unwrap_or_default();
    match store.add_playbook_entry(title, text, &tags) {
        Ok(id) => axum::Json(json!({"id": id, "ok": true})).into_response(),
        Err(e) => detail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

async fn list_clipboard(State(st): State<Arc<AppState>>, Query(q): Query<HashMap<String, String>>) -> Response {
    let Some(store) = &st.store else { return detail(StatusCode::BAD_REQUEST, "persistence disabled (--db)") };
    let limit = q.get("limit").and_then(|l| l.parse().ok()).unwrap_or(50);
    let include_data = q.get("include_data").map(|v| v != "false" && v != "0").unwrap_or(false);
    let session_id = q.get("session_id").filter(|s| !s.is_empty()).map(String::as_str);
    let space_id = q.get("space_id").filter(|s| !s.is_empty()).map(String::as_str);
    match store.list_clipboard(session_id, space_id, limit) {
        Ok(entries) => {
            let items: Vec<Value> = entries
                .iter()
                .map(|e| json!({"blob": e.to_wire(include_data), "bytes": e.data.len(), "radix_slot_ids": e.radix_slot_ids()}))
                .collect();
            axum::Json(json!({"entries": items, "count": items.len()})).into_response()
        }
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    }
}

async fn get_clipboard(
    State(st): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
    Query(q): Query<HashMap<String, String>>,
) -> Response {
    let Some(store) = &st.store else { return detail(StatusCode::BAD_REQUEST, "persistence disabled (--db)") };
    let include_data = q.get("include_data").map(|v| v != "false" && v != "0").unwrap_or(true);
    match store.get_clipboard(&id) {
        Ok(Some(e)) => axum::Json(json!({
            "blob": e.to_wire(include_data),
            "bytes": e.data.len(),
            "radix_slot_ids": e.radix_slot_ids(),
        }))
        .into_response(),
        Ok(None) => detail(StatusCode::NOT_FOUND, format!("clipboard id not found: {id}")),
        Err(e) => detail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    }
}

async fn put_clipboard(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    use crate::model::clipboard::{
        CLIPBOARD_WIRE_VERSION, ClipboardEntry, ClipboardFormat, DEFAULT_CONCEPT_DIM, content_address, encode_slots,
    };
    use base64::Engine as _;

    let Ok(v) = serde_json::from_slice::<Value>(&body) else { return detail(StatusCode::UNPROCESSABLE_ENTITY, "invalid JSON body") };
    let Some(store) = &st.store else { return detail(StatusCode::BAD_REQUEST, "persistence disabled (--db)") };

    let space_id = v.get("space_id").and_then(Value::as_str).unwrap_or("hua35b-c512-s1").to_string();
    let session_id = v.get("session_id").and_then(Value::as_str).unwrap_or("").to_string();
    let gloss = v.get("gloss").and_then(Value::as_str).unwrap_or("").to_string();
    let str_vec = |k: &str| -> Vec<String> {
        v.get(k).and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
    };
    let tags = str_vec("tags");
    let symbols = str_vec("symbols");
    let fmt = match v.get("fmt").and_then(Value::as_str) {
        Some(s) => match ClipboardFormat::parse(s) {
            Ok(f) => f,
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("{e:#}")),
        },
        None => ClipboardFormat::Q4rht,
    };

    let (dim, n_slots, raw_bytes) = if let Some(vecs) = v.get("vectors").and_then(Value::as_array) {
        if vecs.is_empty() {
            return detail(StatusCode::UNPROCESSABLE_ENTITY, "vectors must be non-empty");
        }
        let mut flat = Vec::new();
        let mut inferred_dim = None;
        for row in vecs {
            let Some(arr) = row.as_array() else {
                return detail(StatusCode::UNPROCESSABLE_ENTITY, "each vector must be an array of numbers");
            };
            let d = arr.len();
            if let Some(prev) = inferred_dim {
                if prev != d {
                    return detail(StatusCode::UNPROCESSABLE_ENTITY, "all vectors must have identical dimension");
                }
            } else {
                inferred_dim = Some(d);
            }
            for x in arr {
                let Some(f) = x.as_f64() else {
                    return detail(StatusCode::UNPROCESSABLE_ENTITY, "vector elements must be numbers");
                };
                flat.push(f as f32);
            }
        }
        let dim = inferred_dim.unwrap_or(DEFAULT_CONCEPT_DIM);
        match encode_slots(&flat, dim, fmt) {
            Ok(bytes) => (dim, vecs.len(), bytes),
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("{e:#}")),
        }
    } else if let Some(b64) = v.get("data").and_then(Value::as_str) {
        let Ok(bytes) = base64::engine::general_purpose::STANDARD.decode(b64) else {
            return detail(StatusCode::UNPROCESSABLE_ENTITY, "data must be valid base64");
        };
        let dim = v.get("dim").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(DEFAULT_CONCEPT_DIM);
        let stride = match fmt.slot_bytes(dim) {
            Ok(s) => s,
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("{e:#}")),
        };
        if bytes.is_empty() || !bytes.len().is_multiple_of(stride) {
            return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("data byte length {} not a multiple of slot stride {stride}", bytes.len()));
        }
        let n_slots = v.get("n_slots").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(bytes.len() / stride);
        if n_slots * stride != bytes.len() {
            return detail(StatusCode::UNPROCESSABLE_ENTITY, "n_slots does not match data byte length");
        }
        (dim, n_slots, bytes)
    } else {
        return detail(StatusCode::UNPROCESSABLE_ENTITY, "either vectors (float[][]) or data (base64) is required");
    };

    let id = content_address(&space_id, fmt, dim, n_slots, &raw_bytes);
    let provenance = crate::model::clipboard::ClipboardProvenance {
        repo_state_hash: v.get("repo_state_hash").and_then(|val| match val {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            Value::Number(n) => Some(n.to_string()),
            _ => None,
        }),
        entity_keys: v
            .get("entity_keys")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect())
            .unwrap_or_default(),
        superseded_by: v
            .get("superseded_by")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(String::from),
        verifier_reward: v.get("verifier_reward").and_then(Value::as_f64).unwrap_or(0.0) as f32,
        verifier_confidence: v.get("verifier_confidence").and_then(Value::as_f64).unwrap_or(1.0) as f32,
        verifier_label: v.get("verifier_label").and_then(Value::as_i64).unwrap_or(0).clamp(-1, 1) as i8,
        verified_step: v.get("verified_step").and_then(Value::as_u64).unwrap_or(0).min(u32::MAX as u64) as u32,
        reuse_wins: v.get("reuse_wins").and_then(Value::as_u64).unwrap_or(0).min(u32::MAX as u64) as u32,
    };
    let entry = ClipboardEntry::new(
        id.clone(),
        session_id,
        space_id.clone(),
        fmt,
        dim,
        n_slots,
        raw_bytes,
        gloss,
        tags,
        symbols,
        0.0,
    )
    .with_provenance(&provenance);
    if let Err(e) = store.put_clipboard(&entry) {
        return detail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}"));
    }
    let include_data = v.get("return_data").and_then(Value::as_bool).unwrap_or(true);
    axum::Json(json!({
        "ok": true,
        "v": CLIPBOARD_WIRE_VERSION,
        "id": id,
        "bytes": entry.data.len(),
        "radix_slot_ids": entry.radix_slot_ids(),
        "blob": entry.to_wire(include_data),
    }))
    .into_response()
}

async fn search_clipboard(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    let Ok(v) = serde_json::from_slice::<Value>(&body) else { return detail(StatusCode::UNPROCESSABLE_ENTITY, "invalid JSON body") };
    let Some(store) = &st.store else { return detail(StatusCode::BAD_REQUEST, "persistence disabled (--db)") };
    let text_query = v.get("query").and_then(Value::as_str).filter(|s| !s.trim().is_empty());
    let space_id = v.get("space_id").and_then(Value::as_str).filter(|s| !s.is_empty());
    let session_id = v.get("session_id").and_then(Value::as_str).filter(|s| !s.is_empty());
    let top_k = v.get("top_k").and_then(Value::as_u64).map(|n| n as usize).unwrap_or(8);
    let bm25_weight = v.get("bm25_weight").and_then(Value::as_f64).map(|x| x as f32).unwrap_or(1.0);
    let latent_weight = v.get("latent_weight").and_then(Value::as_f64).map(|x| x as f32).unwrap_or(1.0);
    let include_data = v.get("include_data").and_then(Value::as_bool).unwrap_or(false);

    let latent_query: Option<Vec<f32>> = match v.get("query_vector") {
        Some(Value::Array(arr)) => {
            let mut q = Vec::with_capacity(arr.len());
            for x in arr {
                let Some(f) = x.as_f64() else {
                    return detail(StatusCode::UNPROCESSABLE_ENTITY, "query_vector elements must be numbers");
                };
                q.push(f as f32);
            }
            Some(q)
        }
        Some(Value::Null) | None => None,
        _ => return detail(StatusCode::UNPROCESSABLE_ENTITY, "query_vector must be an array of numbers"),
    };

    match store.search_clipboard_hybrid(
        text_query,
        latent_query.as_deref(),
        space_id,
        session_id,
        top_k,
        bm25_weight,
        latent_weight,
        include_data,
    ) {
        Ok(hits) => axum::Json(json!({"hits": hits, "count": hits.len()})).into_response(),
        Err(e) => detail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    }
}

// ------------------------------------------------------------------------------------------
// Chat completions
// ------------------------------------------------------------------------------------------

/// Parsed + validated chat completion request.
struct ChatReq {
    model: String,
    messages: Vec<Value>,
    max_tokens: Option<usize>,
    overrides: SamplingOverrides,
    stream: bool,
    return_token_ids: bool,
    tools: Option<Vec<Value>>,
    reasoning_effort: Option<String>,
    enable_thinking: Option<bool>,
    preserve_thinking: Option<bool>,
    extra: openai::ExtraBody,
}
fn parse_chat_request(v: &Value) -> Result<ChatReq, String> {
    let obj = v.as_object().ok_or("request body must be a JSON object")?;
    let num = |k: &str, lo: f64, hi: f64, lo_incl: bool| -> Result<Option<f64>, String> {
        match obj.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Number(n)) => {
                let x = n.as_f64().unwrap_or(f64::NAN);
                let ok_lo = if lo_incl { x >= lo } else { x > lo };
                if !(ok_lo && x <= hi) {
                    return Err(format!("{k}: value {x} out of range [{lo}, {hi}]"));
                }
                Ok(Some(x))
            }
            _ => Err(format!("{k}: not a number")),
        }
    };
    let int = |k: &str, lo: f64, hi: f64| -> Result<Option<i64>, String> {
        match num(k, lo, hi, true)? {
            Some(f) if f.fract() != 0.0 => Err(format!("{k}: must be an integer")),
            other => Ok(other.map(|f| f as i64)),
        }
    };
    let boolean = |k: &str| -> Result<Option<bool>, String> {
        match obj.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            _ => Err(format!("{k}: not a boolean")),
        }
    };
    let messages: Vec<Value> = match obj.get("messages") {
        Some(Value::Array(a)) if !a.is_empty() => a
            .iter()
            .map(|m| {
                let mo = m.as_object().ok_or("messages[]: must be objects")?;
                mo.get("role").and_then(Value::as_str).ok_or("messages[].role: field required")?;
                Ok(m.clone())
            })
            .collect::<Result<_, &str>>()
            .map_err(str::to_string)?,
        _ => return Err("messages: field required (non-empty list)".into()),
    };
    let max_ctx_hi = QWEN4_DEFAULT_MAX_POSITION_EMBEDDINGS as f64;
    let max_tokens = int("max_tokens", 1.0, max_ctx_hi)?;
    let max_completion = int("max_completion_tokens", 1.0, max_ctx_hi)?;
    let f32o = |x: Option<f64>| x.map(|v| v as f32);
    let overrides = SamplingOverrides {
        temperature: f32o(num("temperature", 0.0, 2.0, true)?),
        code_temperature: f32o(num("code_temperature", 0.0, 2.0, true)?),
        top_p: f32o(num("top_p", 0.0, 1.0, false)?),
        top_k: int("top_k", 0.0, 250_000.0)?,
        min_p: f32o(num("min_p", 0.0, 1.0, true)?),
        top_n_sigma: f32o(num("top_n_sigma", -1.0, 20.0, true)?),
        adaptive_target: f32o(num("adaptive_target", -1.0, 1.0, true)?),
        adaptive_decay: f32o(num("adaptive_decay", 0.0, 0.999, true)?),
        presence_penalty: f32o(num("presence_penalty", -2.0, 2.0, true)?),
        frequency_penalty: f32o(num("frequency_penalty", -2.0, 2.0, true)?),
        repetition_penalty: f32o(num("repetition_penalty", 0.5, 2.0, true)?),
        penalty_window: int("penalty_window", 0.0, 16384.0)?.map(|x| x as usize),
        dry_multiplier: f32o(num("dry_multiplier", 0.0, 5.0, true)?),
        dry_base: f32o(num("dry_base", 1.0, 4.0, true)?),
        dry_allowed_length: int("dry_allowed_length", 1.0, 128.0)?.map(|x| x as usize),
        dry_penalty_last_n: int("dry_penalty_last_n", 0.0, 16384.0)?.map(|x| x as usize),
        ctx_penalty_midpoint: int("ctx_penalty_midpoint", 0.0, 262_144.0)?.map(|x| x as usize),
        ctx_penalty_scale: f32o(num("ctx_penalty_scale", 1.0, 262_144.0, true)?),
        ctx_dry_boost: f32o(num("ctx_dry_boost", 0.0, 5.0, true)?),
        ctx_rep_boost: f32o(num("ctx_rep_boost", 0.0, 1.0, true)?),
        ctx_presence_boost: f32o(num("ctx_presence_boost", 0.0, 2.0, true)?),
        thinking_budget: int("thinking_budget", 0.0, max_ctx_hi)?.map(|x| x as usize),
        soft_thinking: boolean("soft_thinking")?,
        soft_top_k: int("soft_top_k", 1.0, 16.0)?.map(|x| x as usize),
        soft_min_p: f32o(num("soft_min_p", 0.0, 1.0, true)?),
        soft_entropy_thresh: f32o(num("soft_entropy_thresh", 0.0, 10.0, true)?),
        soft_cold_stop: int("soft_cold_stop", 0.0, 256.0)?.map(|x| x as usize),
        soft_temp: f32o(num("soft_temp", 0.01, 2.0, true)?),
        ncm_enabled: boolean("ncm_enabled")?,
        pure_latent: boolean("pure_latent")?,
        adaptive_latent: boolean("adaptive_latent")?,
        latent_hybrid: boolean("latent_hybrid")?,
        pure_latent_min_steps: int("pure_latent_min_steps", 0.0, 64.0)?.map(|x| x as usize),
        pure_latent_max_steps: int("pure_latent_max_steps", 0.0, 64.0)?.map(|x| x as usize),
        latent_halt_thresh: f32o(num("latent_halt_thresh", 0.0, 2.0, true)?),
        latent_conv_thresh: f32o(num("latent_conv_thresh", 0.0, 1.0, true)?),
        latent_self_certainty_thresh: f32o(num("latent_self_certainty_thresh", 0.0, 20.0, true)?),
        latent_escalate_thresh: f32o(num("latent_escalate_thresh", 0.0, 2.0, true)?),
        ncm_halt_thresh: f32o(num("ncm_halt_thresh", 0.0, 2.0, true)?),
        ncm_min_think_tokens: int("ncm_min_think_tokens", 0.0, max_ctx_hi)?.map(|x| x as usize),
        ncm_drift_inject_thresh: f32o(num("ncm_drift_inject_thresh", 0.0, 2.0, true)?),
        ncm_conv_var_thresh: f32o(num("ncm_conv_var_thresh", 0.0, 1.0, true)?),
        ncm_halt_surprise_thresh: f32o(num("ncm_halt_surprise_thresh", 0.0, 2.0, true)?),
        ncm_halt_ebm_max: f32o(num("ncm_halt_ebm_max", -1.0e6, 1.0e9, true)?),
        ncm_rollback_thresh: f32o(num("ncm_rollback_thresh", 0.0, 2.0, true)?),
        ncm_rollback_max: int("ncm_rollback_max", 0.0, 16.0)?.map(|x| x as usize),
        strict_tools: boolean("strict_tools")?,
        eos_guard: boolean("eos_guard")?.or(boolean("loopres_eos_guard")?),
        has_tools: false,
    };
    let tools = match obj.get("tools") {
        None | Some(Value::Null) => None,
        Some(Value::Array(a)) => Some(a.clone()),
        _ => return Err("tools: must be a list".into()),
    };
    let ctk = match obj.get("chat_template_kwargs") {
        None | Some(Value::Null) => None,
        Some(Value::Object(o)) => Some(o.clone()),
        _ => return Err("chat_template_kwargs: must be an object".into()),
    };
    let enable_thinking = ctk.as_ref().and_then(|o| o.get("enable_thinking")).and_then(Value::as_bool);
    let preserve_thinking = ctk.as_ref().and_then(|o| o.get("preserve_thinking")).and_then(Value::as_bool);
    let reasoning_effort = obj
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .or_else(|| ctk.as_ref().and_then(|o| o.get("reasoning_effort")).and_then(Value::as_str))
        .map(str::to_string);
    Ok(ChatReq {
        model: obj.get("model").and_then(Value::as_str).unwrap_or("hua-35b").to_string(),
        messages,
        max_tokens: max_completion.or(max_tokens).map(|v| v as usize),
        overrides,
        stream: boolean("stream")?.unwrap_or(false),
        return_token_ids: boolean("return_token_ids")?.unwrap_or(false),
        tools,
        reasoning_effort,
        enable_thinking,
        preserve_thinking,
        extra: parse_extra_body(v)?,
    })
}

/// Template reasoning effort for a request effort (`none`/`minimal` -> off, `medium` -> high).
fn template_effort(e: Option<&str>) -> Option<String> {
    e.map(|e| match e.trim().to_ascii_lowercase().as_str() {
        "none" | "minimal" | "off" => "off".to_string(),
        "medium" | "high" => "high".to_string(),
        other => other.to_string(),
    })
}

fn clamp_max_new_tokens(requested: usize, max_ctx: usize, prompt_len: usize) -> usize {
    requested.min(max_ctx.saturating_sub(prompt_len).max(1)).max(1)
}

fn finish_reason(hit_max_tokens: bool, has_tool_calls: bool) -> &'static str {
    if hit_max_tokens {
        "length"
    } else if has_tool_calls {
        "tool_calls"
    } else {
        "stop"
    }
}

fn usage_json(
    res: &GenResult,
    replayed_latent_slots: usize,
    exported_latent_slots: usize,
    exported_latent_bytes: usize,
) -> Value {
    let latent_embedding_slots_used =
        replayed_latent_slots + res.soft_thinking_steps + res.ncm_steps + exported_latent_slots;
    json!({
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "total_tokens": res.prompt_tokens + res.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": res.cached_tokens},
        "think_tokens": res.think_tokens_used,
        "thinking_tokens": res.think_tokens_used,
        "latent_steps": res.ncm_steps,
        "breadth_k": res.ncm_breadth_k,
        "latent_escalated": res.latent_escalated,
        "latent_embedding_slots_used": latent_embedding_slots_used,
        "latent_scratchpad_slots_exported": exported_latent_slots,
        "latent_scratchpad_bytes": exported_latent_bytes,
    })
}


fn zinfer_metrics(res: &GenResult) -> Value {
    json!({
        "loops_executed": res.loops_executed,
        "pass_counts": res.pass_counts,
        "avg_passes": res.avg_passes(),
        "halt_mode": res.halt_mode,
        "phase_latch_triggers": res.phase_latch_triggers,
        "phase_latched_tokens": res.phase_latched_tokens,
        "spec_mode": res.spec_mode,
        "spec_accepted_tokens": res.spec_accepted,
        "ttft_ms": r2(res.ttft_s * 1000.0),
        "decode_tok_s": r2(res.decode_tok_s),
        "prefill_tok_s": r2(res.prefill_tok_s),
        "cached_tokens": res.cached_tokens,
        "cache_hit_rate": if res.prompt_tokens > 0 { r2(100.0 * res.cached_tokens as f64 / res.prompt_tokens as f64) } else { 0.0 },
        "new_prompt_tokens": res.new_prompt_tokens,
        "think_tokens_used": res.think_tokens_used,
        "think_budget_hit": res.think_budget_hit,
        "soft_thinking_steps": res.soft_thinking_steps,
        "soft_cold_stopped": res.soft_cold_stopped,
        "ncm_steps": res.ncm_steps,
        "latent_steps": res.ncm_steps,
        "latent_escalated": res.latent_escalated,
        "latent_halt_reason": res.latent_halt_reason,
        "ncm_halted": res.ncm_halted,
        "ncm_last_p_halt": res.ncm_last_p_halt,
        "ncm_mean_drift_energy": res.ncm_mean_drift_energy,
        "ncm_last_drift_energy": res.ncm_last_drift_energy,
        "ncm_last_conv_var": res.ncm_last_conv_var,
        "ncm_inject_steps": res.ncm_inject_steps,
        "ncm_mean_surprise_energy": res.ncm_mean_surprise_energy,
        "ncm_last_surprise_energy": res.ncm_last_surprise_energy,
        "ncm_max_win16_surprise_energy": res.ncm_max_win16_surprise_energy,
        "ncm_tail32_surprise_energy": res.ncm_tail32_surprise_energy,
        "ncm_mean_ebm_energy": res.ncm_mean_ebm_energy,
        "ncm_last_ebm_energy": res.ncm_last_ebm_energy,
        "ncm_tail32_ebm_energy": res.ncm_tail32_ebm_energy,
        "ncm_mean_cram_energy": res.ncm_mean_cram_energy,
        "ncm_last_cram_energy": res.ncm_last_cram_energy,
        "ncm_rollbacks": res.ncm_rollbacks,
        "breadth_k": res.ncm_breadth_k,
        "ncm_pruned_branches": res.ncm_pruned_branches,
        "ncm_early_stopped": res.ncm_early_stopped,
        "hit_hard_loop": res.hit_hard_loop,
        "grammar_jump_tokens": res.grammar_jump_tokens,
        "self_certainty_mean": res.self_certainty_mean,
        "self_certainty_min_win64": res.self_certainty_min_win64,
        "deepconf_mean": res.deepconf_mean,
        "deepconf_min_win64": res.deepconf_min_win64,
    })
}

/// Disconnect guard: flags the in-flight generation as cancelled when the response is dropped.
struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// Remembered-preference injection into the last user message.
fn inject_preferences(store: &Store, msgs: &mut [Value]) {
    let Some(last) = msgs.last_mut() else { return };
    if last.get("role").and_then(Value::as_str) != Some("user") {
        return;
    }
    let Some(text) = last.get("content").and_then(Value::as_str).map(str::to_string) else { return };
    let Ok(matched) = store.match_preferences(&text) else { return };
    if matched.is_empty() {
        return;
    }
    let block = format!(
        "Remembered user preferences:\n{}",
        matched.iter().map(|p| format!("- [{}] {}: {}", p.policy, p.pattern, p.note)).collect::<Vec<_>>().join("\n")
    );
    if let Some(o) = last.as_object_mut() {
        o.insert("content".into(), Value::String(format!("{block}\n\n{text}")));
    }
}

struct Prepared {
    ids: Vec<u32>,
    prefix_anchor: Option<usize>,
    starts_in_think: bool,
    matcher: Option<ToolCallMatcher>,
}

fn prepare(st: &AppState, opts: &TemplateOptions, tools: Option<&[Value]>, msgs: &[Value], strict: bool) -> anyhow::Result<Prepared> {
    let text = chat_template::render(msgs, tools, opts)?;
    let enc = st.tokenizer.encode(text.as_str(), false).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let ids = enc.get_ids().to_vec();
    let prefix_anchor = chat_template::render_system_prefix(msgs, tools, opts).ok().and_then(|sys| {
        let sys_enc = st.tokenizer.encode(sys.as_str(), false).ok()?;
        let sys_ids = sys_enc.get_ids();
        let anchor = (sys_ids.len() / crate::scheduler::radix::BLOCK_SIZE) * crate::scheduler::radix::BLOCK_SIZE;
        (anchor >= crate::scheduler::radix::BLOCK_SIZE && anchor < ids.len() && ids.starts_with(&sys_ids[..anchor])).then_some(anchor)
    });
    let matcher = match (strict, tools, st.registry.as_ref()) {
        (true, Some(t), Some(reg)) if !t.is_empty() => reg.get_matcher(t)?,
        _ => None,
    };
    Ok(Prepared { ids, prefix_anchor, starts_in_think: text.trim_end().ends_with("<think>"), matcher })
}
async fn chat_completions(State(st): State<Arc<AppState>>, body: Bytes) -> Response {
    st.metrics.requests.fetch_add(1, Ordering::Relaxed);
    let resp = chat_inner(st.clone(), body).await;
    if !resp.status().is_success() {
        st.metrics.errors.fetch_add(1, Ordering::Relaxed);
    }
    resp
}

async fn chat_inner(st: Arc<AppState>, body: Bytes) -> Response {
    let raw: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("invalid JSON: {e}")),
    };
    let req = match parse_chat_request(&raw) {
        Ok(r) => r,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    let msg_scratchpads = match openai::extract_message_latent_scratchpads(&req.messages) {
        Ok(v) => v,
        Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e),
    };
    let extracted = openai::extract_multimodal_messages(&req.messages);

    if !st.cfg.allow_local_media
        && extracted.media.iter().any(|m| matches!(m.source, crate::model::mm::MediaSource::LocalPath { .. }))
    {
        return detail(StatusCode::BAD_REQUEST, "file:// media URLs are only permitted on loopback servers");
    }
    let mut msgs = extracted.messages;
    let media_items = extracted.media;
    if let Some(store) = &st.store {
        inject_preferences(store, &mut msgs);
    }
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let mut ov = req.overrides.clone();
    ov.has_tools = has_tools;
    // Split LCU zero-latent ablation (`zero_latent_conditioning=true` or `latent_steps=0`, which
    // forces thinking OFF for controlled ablation) from `latent_scratchpad_mode="off"` (which
    // disables NCM/latent scratchpad while preserving the caller's verbal `enable_thinking` and
    // `reasoning_effort` settings).
    let zero_latent_ablation = req.extra.zero_latent_conditioning == Some(true)
        || req.extra.latent_steps == Some(0);
    let latent_off = req.extra.latent_scratchpad_mode.as_deref() == Some("off");
    let disable_latent = zero_latent_ablation || latent_off;
    let hybrid_latent_mode = !disable_latent && req.extra.latent_scratchpad_mode.as_deref() == Some("hybrid");
    let adaptive_latent_mode = !disable_latent && req.extra.latent_scratchpad_mode.as_deref() == Some("adaptive");
    let pure_latent_mode = !disable_latent
        && (req.extra.latent_scratchpad_mode.as_deref() == Some("pure")
            || hybrid_latent_mode
            || adaptive_latent_mode
            || ov.pure_latent == Some(true)
            || req.extra.latent_steps.is_some_and(|n| n > 0));
    let pure_latent_ncm = pure_latent_mode && st.batcher.has_ncm;
    if disable_latent {
        ov.pure_latent = Some(false);
        ov.adaptive_latent = Some(false);
        ov.latent_hybrid = Some(false);
        ov.ncm_enabled = Some(false);
    } else if pure_latent_mode {
        ov.pure_latent = Some(true);
        if ov.ncm_enabled.is_none() {
            ov.ncm_enabled = Some(true);
        }
        if adaptive_latent_mode {
            ov.adaptive_latent = Some(true);
        }
        if hybrid_latent_mode {
            ov.latent_hybrid = Some(true);
            ov.adaptive_latent = Some(true);
        }
        if let Some(steps) = req.extra.latent_steps {
            ov.pure_latent_max_steps = Some(steps);
            if ov.adaptive_latent != Some(true) && ov.latent_hybrid != Some(true) {
                ov.pure_latent_min_steps = Some(steps);
            }
        }
    }
    let injected_latent_vectors: Option<Arc<Vec<Vec<f32>>>> = if disable_latent {
        None
    } else if let Some(ref raw_inj) = req.extra.inject_latent_scratchpad_embeddings {
        match openai::parse_injected_latent_embeddings(raw_inj, None) {
            Ok((_dim, vecs)) => Some(Arc::new(vecs)),
            Err(e) => return detail(StatusCode::UNPROCESSABLE_ENTITY, e),
        }
    } else {
        None
    };
    // When a live NCM sidecar is loaded, open `<think>\n` so Pure-Latent CoT runs silent continuous
    // NCM+K=4 steps inside the native reasoning manifold and silently injects `</think>` on exit
    // (zero swallowed answer tokens, `think_tokens == 0`). Without NCM, keep thinking disabled in
    // the chat template so `thinking_tokens == 0` still holds.
    let eff_enable_thinking = if pure_latent_ncm {
        Some(true)
    } else if pure_latent_mode || zero_latent_ablation {
        Some(false)
    } else {
        req.enable_thinking
    };
    let thinking_disabled = eff_enable_thinking == Some(false)
        || req
            .reasoning_effort
            .as_deref()
            .is_some_and(|e| matches!(e.trim().to_ascii_lowercase().as_str(), "off" | "none" | "minimal" | "0" | "false"));
    let eff_defaults = st.cfg.generation_defaults.for_thinking_mode(!thinking_disabled);
    let params = SamplingParams::from_defaults_and_env(&eff_defaults, &ov, &ProcessEnv);
    let num_loops =
        openai::resolve_num_loops(&req.model, req.reasoning_effort.as_deref(), req.extra.num_loops, st.cfg.default_loops, st.cfg.max_loops);
    let halt_mode = req.extra.halt_mode.unwrap_or(st.cfg.default_halt);
    let spec_mode = req.extra.spec_mode.unwrap_or(st.cfg.default_spec);
    let req_id = format!("chatcmpl-{}", random_hex(24));
    let created = now_unix();

    let eff_effort = match (req.reasoning_effort.as_deref(), eff_enable_thinking) {
        (Some(explicit), _) => Some(explicit),
        // Do not inject default `reasoning_effort="high"` when caller explicitly disabled thinking or selected pure-latent P2 mode.
        (None, Some(false)) => None,
        (None, _) => st.cfg.generation_defaults.reasoning_effort.as_deref(),
    };
    let eff_preserve = req.preserve_thinking.or(st.cfg.generation_defaults.preserve_thinking);

    // Template rendering, tokenisation and grammar compilation are CPU-heavy: keep them off the reactor.
    let opts = TemplateOptions {
        enable_thinking: eff_enable_thinking,
        add_generation_prompt: true,
        reasoning_effort: template_effort(eff_effort),
        preserve_thinking: eff_preserve,
        ..Default::default()
    };
    let (st2, tools, strict, clip_refs, clip_space, clip_query, clip_top_k, export_scratchpad) = (
        st.clone(),
        req.tools.clone(),
        params.strict_tools,
        req.extra.clipboard_refs.clone(),
        req.extra.clipboard_space_id.clone(),
        req.extra.clipboard_query.clone(),
        req.extra.clipboard_top_k.unwrap_or(4),
        req.extra.export_latent_scratchpad.unwrap_or(false),
    );
    let (prep, mm_inputs, replayed_latent_slots, exported_scratchpad) = match tokio::task::spawn_blocking(
        move || -> anyhow::Result<(
            Prepared,
            Option<Arc<crate::model::mm::MultimodalInputs>>,
            usize,
            Option<crate::model::clipboard::LatentScratchpadWire>,
        )> {
            let mut p = prepare(&st2, &opts, tools.as_deref(), &msgs, strict)?;
            let mut mm_opt: Option<crate::model::mm::MultimodalInputs> = None;
            if !media_items.is_empty()
                && let Some(enc) = &st2.mm_encoder
            {
                let encoded = enc.encode(&media_items)?;
                let (expanded_ids, mm) = crate::model::mm::expand_and_build_mm_inputs(
                    &p.ids,
                    &encoded,
                    enc.hidden_size(),
                    crate::model::mm::QWEN4_SPATIAL_MERGE_SIZE,
                )?;
                p.ids = expanded_ids;
                p.prefix_anchor = None;
                mm_opt = Some(mm);
            }
            let mut seen = HashSet::new();
            let mut entries = Vec::with_capacity(msg_scratchpads.len() + clip_refs.len() + clip_top_k);
            let mut replayed_slots = 0usize;
            let expected_space = clip_space
                .as_deref()
                .or_else(|| st2.clipboard_projector.as_ref().map(|proj| proj.space_id.as_str()))
                .unwrap_or("");
            if let (Some(req_space), Some(proj)) = (clip_space.as_deref(), st2.clipboard_projector.as_ref()) {
                anyhow::ensure!(
                    req_space == proj.space_id,
                    "clipboard_space_id={req_space:?} does not match loaded projector space_id={:?}",
                    proj.space_id
                );
            }
            // 1. Resolve multi-turn `messages[].latent_scratchpad` (local handle fast path -> stateless base64 fallback).
            for (_msg_idx, sp) in &msg_scratchpads {
                let (resolved, used_handle_hit) = sp.resolve_entries(expected_space, |cid| {
                    st2.store.as_ref().and_then(|store| store.get_clipboard(cid).ok().flatten())
                })?;
                for entry in resolved {
                    if !used_handle_hit
                        && let Some(store) = &st2.store
                    {
                        let _ = store.put_clipboard(&entry);
                    }
                    if seen.insert(entry.id.clone()) {
                        replayed_slots += entry.n_slots;
                        entries.push(entry);
                    }
                }
            }
            // 2. Resolve explicit `clipboard_refs` and BM25 `clipboard_query` from local `Store`.
            if (!clip_refs.is_empty() || clip_query.is_some())
                && let Some(store) = &st2.store
            {
                for cid in &clip_refs {
                    if seen.insert(cid.clone())
                        && let Some(entry) = store.get_clipboard(cid)?
                    {
                        replayed_slots += entry.n_slots;
                        entries.push(entry);
                    }
                }
                if let Some(q) = clip_query.as_deref() {
                    let space_filter = st2.clipboard_projector.as_ref().map(|proj| proj.space_id.as_str());
                    let hits = store.search_clipboard_hybrid(Some(q), None, space_filter, None, clip_top_k, 1.0, 0.0, false)?;
                    for h in hits {
                        if seen.insert(h.id.clone())
                            && let Some(entry) = store.get_clipboard(&h.id)?
                        {
                            replayed_slots += entry.n_slots;
                            entries.push(entry);
                        }
                    }
                }
            }
            if !entries.is_empty()
                && let Some(proj) = &st2.clipboard_projector
            {
                let last_im_start = st2
                    .tokenizer
                    .token_to_id("<|im_start|>")
                    .and_then(|im_start| p.ids.iter().rposition(|&t| t == im_start));
                // Insert right after `<think>` inside the assistant generation prompt when present so
                // frozen attention heads read clipboard/scratchpad slots from the native reasoning span.
                let insert_at = last_im_start
                    .and_then(|im_pos| {
                        st2.tokenizer.token_to_id("<think>").and_then(|think_id| {
                            p.ids[im_pos..].iter().position(|&t| t == think_id).map(|rel| im_pos + rel + 1)
                        })
                    })
                    .or(last_im_start)
                    .unwrap_or(p.ids.len());
                let (expanded_ids, mm2, n_inj) =
                    crate::model::clipboard::inject_clipboard_into_prompt(&p.ids, mm_opt, &entries, proj, insert_at)?;
                p.ids = expanded_ids;
                mm_opt = mm2;
                if n_inj > 0 {
                    p.prefix_anchor = None;
                }
            }
            let exported_sp = if export_scratchpad && !entries.is_empty() {
                Some(crate::model::clipboard::LatentScratchpadWire::from_entries(&entries, None)?)
            } else {
                None
            };
            Ok((p, mm_opt.map(Arc::new), replayed_slots, exported_sp))
        },
    )
    .await
    {
        Ok(Ok(res)) => res,
        Ok(Err(e)) => return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("{e:#}")),
        Err(e) => return detail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e}")),
    };
    let export_scratchpad_flag = req.extra.export_latent_scratchpad.unwrap_or(false);

    if prep.ids.len() + 16 >= st.cfg.max_ctx {
        return detail(StatusCode::BAD_REQUEST, format!("Prompt length {} exceeds max_ctx {}", prep.ids.len(), st.cfg.max_ctx));
    }

    let (tx, mut rx) = mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let prompt_len = prep.ids.len();
    let saved_prompt_ids = if req.return_token_ids && !req.stream { Some(prep.ids.clone()) } else { None };
    let gen_req = GenRequest {
        prompt_ids: prep.ids,
        mm: mm_inputs,
        prefix_anchor: prep.prefix_anchor,
        starts_in_think: prep.starts_in_think,
        num_loops,
        halt_mode,
        tau_p1: req.extra.tau_p1.unwrap_or(st.cfg.tau_p1),
        tau_p2: req.extra.tau_p2.unwrap_or(st.cfg.tau_p2),
        loop_cd_omega: req.extra.loop_cd_omega,
        phase_latch_warmup: req.extra.phase_latch_warmup.unwrap_or(crate::model::arch::PHASE_LATCH_WARMUP),
        phase_latch_hard: req.extra.phase_latch_hard.unwrap_or(crate::model::arch::PHASE_LATCH_HARD),
        spec_mode,
        max_new_tokens: clamp_max_new_tokens(req.max_tokens.unwrap_or(st.cfg.default_max_tokens), st.cfg.max_ctx, prompt_len),
        params,
        tool_matcher: prep.matcher,
        collect_latent_scratchpad: export_scratchpad_flag && pure_latent_ncm,
        injected_latent_vectors,
        events: tx,
        cancel: cancel.clone(),
    };
    if let Err(e) = st.batcher.submit(gen_req) {
        return detail(StatusCode::SERVICE_UNAVAILABLE, format!("{e:#}"));
    }

    if !req.stream {
        let _guard = CancelOnDrop(cancel);
        let res = loop {
            match rx.recv().await {
                Some(GenEvent::Token(_)) => continue,
                Some(GenEvent::Done(r)) => break r,
                Some(GenEvent::Error(e)) => return detail(StatusCode::INTERNAL_SERVER_ERROR, e),
                None => return detail(StatusCode::INTERNAL_SERVER_ERROR, "generation aborted"),
            }
        };
        record_usage(&st, &res);
        let visible_starts_in_think = (prep.starts_in_think && !pure_latent_ncm) || res.latent_escalated;
        let allow_think_split = (!thinking_disabled && !pure_latent_mode) || res.latent_escalated;
        let (reasoning, content) = openai::split_response_text(&res.text, visible_starts_in_think, allow_think_split);
        let (content, calls) = parse_qwen_tool_calls(&content);
        let (exported_sp_json, exported_latent_slots, exported_latent_bytes) =
            build_exported_latent_scratchpad(&st, export_scratchpad_flag, exported_scratchpad.as_ref(), &res);
        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        msg.insert("content".into(), json!(content));
        if !reasoning.is_empty() {
            msg.insert("reasoning_content".into(), json!(reasoning));
        }
        if !calls.is_empty() {
            msg.insert("tool_calls".into(), Value::Array(calls.iter().map(|t| t.to_json()).collect()));
        }
        if let Some(ref sp) = exported_sp_json {
            msg.insert("latent_scratchpad".into(), json!(sp));
            if let Some(b64) = sp.get("latent_scratchpad_embeddings") {
                msg.insert("latent_scratchpad_embeddings".into(), b64.clone());
            }
        }
        let mut body = json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "message": Value::Object(msg), "finish_reason": finish_reason(res.hit_max_tokens, !calls.is_empty())}],
            "usage": usage_json(&res, replayed_latent_slots, exported_latent_slots, exported_latent_bytes),
            "timings": format_timings(res.prompt_tokens, res.completion_tokens, res.ttft_s * 1000.0, res.decode_tok_s, res.prefill_tok_s, res.cached_tokens),
            "zinfer_metrics": zinfer_metrics(&res),
        });

        if let Some(p_ids) = saved_prompt_ids {
            let obj = body.as_object_mut().unwrap();
            obj.insert("prompt_token_ids".into(), json!(p_ids));
            obj.insert("completion_token_ids".into(), json!(res.generated_ids));
        }
        return axum::Json(body).into_response();
    }

    let tokenizer = st.tokenizer.clone();
    let stop_ids = st.stop_ids.clone();
    let model = req.model.clone();
    let starts_in_think = prep.starts_in_think && !pure_latent_ncm;
    let allow_stream_think_split = (!thinking_disabled && !pure_latent_mode) || hybrid_latent_mode;
    let st3 = st.clone();
    let (out_tx, out_rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(256);
    tokio::spawn(async move {
        let _guard = CancelOnDrop(cancel);
        let mut parser = ThinkAndToolStreamParser::new_with_think_split(starts_in_think, allow_stream_think_split);
        let mut decoder = IncrementalDecoder::default();
        let mut sent_role = false;
        let chunk = |delta: Map<String, Value>, finish: Value| -> String {
            let c = json!({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": finish}],
            });
            format!("data: {c}\n\n")
        };
        let emit = |deltas: Vec<Delta>, sent_role: &mut bool| -> String {
            let mut s = String::new();
            for d in deltas {
                let mut m = d.to_json();
                if !*sent_role {
                    let mut with_role = Map::new();
                    with_role.insert("role".into(), json!("assistant"));
                    with_role.extend(m);
                    m = with_role;
                    *sent_role = true;
                }
                s.push_str(&chunk(m, Value::Null));
            }
            s
        };
        loop {
            let ev = match tokio::time::timeout(Duration::from_secs(1), rx.recv()).await {
                Err(_) => {
                    if out_tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                        return;
                    }
                    continue;
                }
                Ok(None) => return,
                Ok(Some(ev)) => ev,
            };
            match ev {
                GenEvent::Token(tid) => {
                    if stop_ids.contains(&tid) {
                        continue;
                    }
                    let piece = decoder.push(&tokenizer, tid);
                    let s = emit(parser.feed(&piece), &mut sent_role);
                    if !s.is_empty() && out_tx.send(Ok(Bytes::from(s))).await.is_err() {
                        return;
                    }
                }
                GenEvent::Done(res) => {
                    record_usage(&st3, &res);
                    let mut s = emit(parser.feed(&decoder.finish(&tokenizer)), &mut sent_role);
                    s.push_str(&emit(parser.flush(), &mut sent_role));
                    let (exported_sp_json, exported_latent_slots, exported_latent_bytes) =
                        build_exported_latent_scratchpad(&st3, export_scratchpad_flag, exported_scratchpad.as_ref(), &res);
                    let mut final_delta = Map::new();
                    if let Some(ref sp) = exported_sp_json {
                        final_delta.insert("latent_scratchpad".into(), json!(sp));
                        if let Some(b64) = sp.get("latent_scratchpad_embeddings") {
                            final_delta.insert("latent_scratchpad_embeddings".into(), b64.clone());
                        }
                    }
                    let end = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": Value::Object(final_delta), "finish_reason": finish_reason(res.hit_max_tokens, !parser.emitted_tool_calls.is_empty())}],
                        "usage": usage_json(&res, replayed_latent_slots, exported_latent_slots, exported_latent_bytes),
                        "zinfer_metrics": zinfer_metrics(&res),
                    });
                    s.push_str(&format!("data: {end}\n\ndata: [DONE]\n\n"));
                    let _ = out_tx.send(Ok(Bytes::from(s))).await;
                    return;
                }
                GenEvent::Error(e) => {
                    let s = format!("data: {}\n\ndata: [DONE]\n\n", json!({"error": {"message": e}}));
                    let _ = out_tx.send(Ok(Bytes::from(s))).await;
                    return;
                }
            }
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-accel-buffering", "no")
        .body(Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(out_rx)))
        .expect("static response parts")
}

/// Build the portable `choices[0].message.latent_scratchpad` JSON payload for LCU
/// (`arXiv:2612.28783`) and multi-turn latent replay when `export_latent_scratchpad` /
/// `return_latent_scratchpad` is enabled.
///
/// Prefers live NCM `c_hat` concept vectors captured during this request's pure-latent steps;
/// falls back to replayed clipboard entries if present. Returns `(payload, n_slots, raw_bytes)`.
fn build_exported_latent_scratchpad(
    st: &AppState,
    export_requested: bool,
    replayed_wire: Option<&crate::model::clipboard::LatentScratchpadWire>,
    res: &GenResult,
) -> (Option<Value>, usize, usize) {
    if !export_requested {
        return (None, 0, 0);
    }
    use base64::Engine as _;
    use crate::model::clipboard::{ClipboardFormat, LatentScratchpadWire};
    let wire_opt: Option<(LatentScratchpadWire, usize)> = if res.captured_latent_dim > 0
        && !res.captured_latent_vectors.is_empty()
        && res.captured_latent_vectors.len().is_multiple_of(res.captured_latent_dim)
    {
        let space_id = st
            .clipboard_projector
            .as_ref()
            .map(|p| p.space_id.clone())
            .unwrap_or_else(|| "ncm_live_c_hat".to_string());
        let fmt = if res.captured_latent_dim.is_power_of_two()
            && res.captured_latent_dim >= crate::model::clipboard::Q4_GROUP_SIZE
        {
            ClipboardFormat::Q4rht
        } else {
            ClipboardFormat::Bf16
        };
        LatentScratchpadWire::from_vectors(space_id, &res.captured_latent_vectors, res.captured_latent_dim, fmt, None)
            .ok()
            .map(|(wire, entry)| (wire, entry.data.len()))
    } else if let Some(w) = replayed_wire {
        let raw_bytes = base64::engine::general_purpose::STANDARD
            .decode(&w.latent_scratchpad_embeddings)
            .map(|b| b.len())
            .unwrap_or(0);
        Some((w.clone(), raw_bytes))
    } else {
        None
    };
    let Some((wire, raw_bytes)) = wire_opt else {
        return (None, 0, 0);
    };
    let slots = wire.slots_exported;
    let mut val = json!(wire);
    if let Some(obj) = val.as_object_mut() {
        obj.insert("latent_steps".into(), json!(res.ncm_steps.max(slots)));
        obj.insert("latent_embedding_slots".into(), json!(slots));
        obj.insert("latent_scratchpad_bytes".into(), json!(raw_bytes));
        obj.insert("breadth_k".into(), json!(res.ncm_breadth_k));
    }
    (Some(val), slots, raw_bytes)
}

fn record_usage(st: &AppState, res: &GenResult) {
    st.metrics.prompt_tokens.fetch_add(res.prompt_tokens as u64, Ordering::Relaxed);
    st.metrics.completion_tokens.fetch_add(res.completion_tokens as u64, Ordering::Relaxed);
    st.metrics.cached_tokens.fetch_add(res.cached_tokens as u64, Ordering::Relaxed);
    let hit_pct = if res.prompt_tokens > 0 { 100.0 * res.cached_tokens as f64 / res.prompt_tokens as f64 } else { 0.0 };
    eprintln!(
        "[zinfer] req prompt={} cached={} ({hit_pct:.1}%) new={} gen={} ttft={:.1}ms dec={:.1}t/s spec={:.2}x",
        res.prompt_tokens,
        res.cached_tokens,
        res.new_prompt_tokens,
        res.completion_tokens,
        res.ttft_s * 1000.0,
        res.decode_tok_s,
        res.mean_accepted(),
    );
}
/// Streaming detokenizer. Only an incomplete UTF-8 suffix may be withheld by
/// ByteLevel; malformed bytes and literal U+FFFD are ordinary output.
#[derive(Default)]
pub struct IncrementalDecoder {
    bytes: Vec<u8>,
    pending: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

fn byte_level_char(c: char) -> Option<u8> {
    // The GPT-2 byte alphabet leaves printable Latin-1 unchanged and
    // maps the 68 remaining bytes consecutively starting at U+0100.
    match c as u32 {
        n @ (0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) => Some(n as u8),
        n @ 0x100..=0x120 => Some((n - 0x100) as u8),
        n @ 0x121..=0x142 => Some((n - 0x121 + 0x7f) as u8),
        0x143 => Some(0xad),
        _ => None,
    }
}

fn byte_fallback_token(token: &str) -> bool {
    token.len() == 6 && token.starts_with("<0x") && token.ends_with('>')
        && u8::from_str_radix(&token[3..5], 16).is_ok()
}

fn has_byte_fallback(decoder: &tokenizers::decoders::DecoderWrapper) -> bool {
    use tokenizers::decoders::DecoderWrapper;
    match decoder {
        DecoderWrapper::ByteFallback(_) => true,
        DecoderWrapper::Sequence(seq) => seq.get_decoders().iter().any(has_byte_fallback),
        _ => false,
    }
}

impl IncrementalDecoder {
    pub fn push(&mut self, tok: &tokenizers::Tokenizer, tid: u32) -> String {
        use tokenizers::decoders::DecoderWrapper;
        match tok.get_decoder() {
            Some(DecoderWrapper::ByteLevel(_)) => {
                let Some(token) = tok.id_to_token(tid) else { return String::new() };
                let start = self.bytes.len();
                for c in token.chars() {
                    if let Some(b) = byte_level_char(c) {
                        self.bytes.push(b);
                    } else {
                        // ByteLevel treats a token containing any unmapped
                        // character as literal UTF-8 in its entirety.
                        self.bytes.truncate(start);
                        self.bytes.extend_from_slice(token.as_bytes());
                        break;
                    }
                }
                let mut end = 0;
                while end < self.bytes.len() {
                    match std::str::from_utf8(&self.bytes[end..]) {
                        Ok(_) => { end = self.bytes.len(); break; }
                        Err(e) => {
                            end += e.valid_up_to();
                            if let Some(n) = e.error_len() { end += n; } else { break; }
                        }
                    }
                }
                let text = String::from_utf8_lossy(&self.bytes[..end]).into_owned();
                self.bytes.drain(..end);
                text
            }
            Some(DecoderWrapper::ByteFallback(_)) => {
                let Some(token) = tok.id_to_token(tid) else { return String::new() };
                // ByteFallback decodes a contiguous run atomically (an invalid
                // run emits one replacement per byte), so wait for its boundary.
                self.pending.push(tid);
                if byte_fallback_token(&token) {
                    String::new()
                } else {
                    self.finish(tok)
                }
            }
            Some(decoder @ DecoderWrapper::Sequence(_))
                if has_byte_fallback(decoder) && tok.id_to_token(tid).is_some_and(|t| byte_fallback_token(&t)) =>
            {
                // Keep the whole byte run together even in a composite
                // decoder (e.g. ByteFallback + Fuse + Strip).
                self.pending.push(tid);
                String::new()
            }
            _ => tokenizers::tokenizer::step_decode_stream(
                tok, tid, false, &mut self.pending, &mut self.prefix, &mut self.prefix_index,
            ).ok().flatten().unwrap_or_default(),
        }
    }

    pub fn finish(&mut self, tok: &tokenizers::Tokenizer) -> String {
        let mut text = String::from_utf8_lossy(&self.bytes).into_owned();
        self.bytes.clear();
        let pending = tok.decode(&self.pending, false).unwrap_or_default();
        text.push_str(pending.strip_prefix(&self.prefix).unwrap_or(&pending));
        self.pending.clear();
        self.prefix.clear();
        self.prefix_index = 0;
        text
    }
}

#[cfg(test)]
mod incremental_decoder_tests {
    use super::IncrementalDecoder;
    use tokenizers::{Tokenizer, decoders::{DecoderWrapper, byte_level::ByteLevel, byte_fallback::ByteFallback}, models::wordlevel::WordLevel};

    fn tokenizer(tokens: &[&str], decoder: impl Into<DecoderWrapper>) -> Tokenizer {
        let model = WordLevel::builder()
            .vocab(tokens.iter().enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect())
            .build().unwrap();
        let mut tok = Tokenizer::new(model);
        tok.with_decoder(Some(decoder));
        tok
    }

    #[test]
    fn byte_level_flushes_only_incomplete_utf8() {
        let tok = tokenizer(&["a", "ð", "Ł", "ĺ", "Ģ", "�", "Z", "ÿ", "Ġ"], ByteLevel::default());
        let mut dec = IncrementalDecoder::default();
        let ids = [0, 1, 2, 3, 4, 5, 7, 8, 6, 1, 2];
        let chunks: Vec<_> = ids.iter().map(|&id| dec.push(&tok, id)).collect();
        assert_eq!(&chunks[..5], &["a", "", "", "", "😀"]);
        assert_eq!(&chunks[5..9], &["�", "�", " ", "Z"]);
        let end = dec.finish(&tok);
        assert_eq!(end, "�");
        assert_eq!(chunks.concat() + &end, tok.decode(&ids, false).unwrap());
    }

    #[test]
    fn chat_request_defaults_to_qwen4_131k_and_accepts_262k() {
        let cfg = super::ServerConfig::default();
        assert_eq!(cfg.max_ctx, 1_048_576);
        assert_eq!(cfg.default_max_tokens, 131_072);

        let omitted = super::parse_chat_request(&serde_json::json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        assert_eq!(omitted.max_tokens, None);
        assert_eq!(
            super::clamp_max_new_tokens(omitted.max_tokens.unwrap_or(cfg.default_max_tokens), cfg.max_ctx, 1024),
            131_072
        );

        let reasoning_262k = super::parse_chat_request(&serde_json::json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 262_144
        }))
        .unwrap();
        assert_eq!(reasoning_262k.max_tokens, Some(262_144));
        assert_eq!(
            super::clamp_max_new_tokens(reasoning_262k.max_tokens.unwrap(), cfg.max_ctx, 1024),
            262_144
        );

        // Exceeding Qwen4's 1M native context is still rejected cleanly.
        assert!(
            super::parse_chat_request(&serde_json::json!({
                "model": "hua-35b",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1_048_577
            }))
            .is_err()
        );
    }

    #[test]
    fn byte_fallback_matches_invalid_byte_runs_and_stream_end() {
        use tokenizers::decoders::{fuse::Fuse, sequence::Sequence};
        for decoder in [
            DecoderWrapper::from(ByteFallback::new()),
            Sequence::new(vec![ByteFallback::new().into(), Fuse::new().into()]).into(),
        ] {
            let tok = tokenizer(&["<0xF0>", "<0x9F>", "<0x98>", "<0x80>", "<0x61>", "!", "�"], decoder);
            for ids in [vec![0, 1, 2, 3, 5, 6], vec![4, 0, 1, 5, 6, 0], vec![4; 12], vec![5, 0, 1, 2, 3, 0, 5, 4]] {
                let mut dec = IncrementalDecoder::default();
                let chunks: String = ids.iter().map(|&id| dec.push(&tok, id)).collect();
                assert_eq!(chunks + &dec.finish(&tok), tok.decode(&ids, false).unwrap());
            }
        }
    }
}

/// Stop tokens: EOS plus `<|im_end|>` / `<|endoftext|>` when the tokenizer knows them.
pub fn stop_token_ids(tok: &tokenizers::Tokenizer, eos: u32) -> HashSet<u32> {
    let mut s: HashSet<u32> = ["<|im_end|>", "<|endoftext|>"].iter().filter_map(|t| tok.token_to_id(t)).collect();
    s.insert(eos);
    s
}

/// Build the shared application state.
#[allow(clippy::too_many_arguments)]
pub fn app_state(
    cfg: ServerConfig,
    batcher: BatcherHandle,
    tokenizer: Arc<tokenizers::Tokenizer>,
    registry: Option<Arc<ToolGrammarRegistry>>,
    store: Option<Arc<Store>>,
    wsp: Option<SharedWsp>,
    mm_encoder: Option<Arc<crate::model::mm::MmEncoder>>,
    eos: u32,
) -> Arc<AppState> {
    let specials = SpecialTokenIds::from_tokenizer(&tokenizer);
    let stop_ids = stop_token_ids(&tokenizer, eos);
    Arc::new(AppState {
        cfg,
        batcher,
        tokenizer,
        registry,
        specials,
        stop_ids,
        store,
        wsp,
        mm_encoder,
        clipboard_projector: None,
        metrics: Metrics::default(),
        started: Instant::now(),
    })
}

/// Build shared application state with an optional loaded Latent Clipboard projector.
#[allow(clippy::too_many_arguments)]
pub fn app_state_with_clipboard(
    cfg: ServerConfig,
    batcher: BatcherHandle,
    tokenizer: Arc<tokenizers::Tokenizer>,
    registry: Option<Arc<ToolGrammarRegistry>>,
    store: Option<Arc<Store>>,
    wsp: Option<SharedWsp>,
    mm_encoder: Option<Arc<crate::model::mm::MmEncoder>>,
    clipboard_projector: Option<Arc<crate::model::clipboard::ClipboardProjector>>,
    eos: u32,
) -> Arc<AppState> {
    let specials = SpecialTokenIds::from_tokenizer(&tokenizer);
    let stop_ids = stop_token_ids(&tokenizer, eos);
    Arc::new(AppState {
        cfg,
        batcher,
        tokenizer,
        registry,
        specials,
        stop_ids,
        store,
        wsp,
        mm_encoder,
        clipboard_projector,
        metrics: Metrics::default(),
        started: Instant::now(),
    })
}
