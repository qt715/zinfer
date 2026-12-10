//! OpenAI-compatible `tokio` + `axum` HTTP/SSE server: `/health`, `/metrics`, `/v1/models`,
//! `/v1/chat/completions` (non-streaming + SSE, per-request `num_loops` / `halt_mode` /
//! `spec_mode`), the live WSP runtime (`/v1/wsp/inspect|patch|rollback`), user preferences and
//! the playbook store.

pub mod chat_template;
pub mod openai;
pub mod persistence;

use crate::model::arch::{HaltMode, SpecMode};
use crate::model::wsp::{SharedWsp, WspError};
use crate::sampling::{ProcessEnv, SamplingOverrides, SamplingParams, SpecialTokenIds, ToolCallMatcher, ToolGrammarRegistry};
use crate::scheduler::batcher::{BatcherHandle, GenEvent, GenRequest, GenResult};
use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use chat_template::TemplateOptions;
use openai::{
    Delta, MODEL_ALIASES, ThinkAndToolStreamParser, format_timings, parse_extra_body, parse_qwen_tool_calls, split_think_and_content,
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
    pub default_loops: usize,
    pub max_loops: usize,
    pub default_halt: HaltMode,
    pub default_spec: SpecMode,
    pub tau_p1: f32,
    pub tau_p2: f32,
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
        .route("/metrics", get(metrics))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/wsp/inspect", get(wsp_inspect))
        .route("/v1/wsp/patch", post(wsp_patch))
        .route("/v1/wsp/rollback", post(wsp_rollback))
        .route("/preferences", get(get_preferences).post(add_preference))
        .route("/v1/playbook", get(search_playbook).post(add_playbook))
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
        "default_loops": st.cfg.default_loops,
        "max_loops": st.cfg.max_loops,
        "default_halt_mode": st.cfg.default_halt.as_str(),
        "loop_mode": st.batcher.info.get("loop_mode"),
        "tau_p1": st.cfg.tau_p1,
        "tau_p2": st.cfg.tau_p2,
        "default_spec_mode": st.cfg.default_spec.as_str(),
        "strict_tools_llguidance": st.registry.is_some(),
        "wsp_enabled": st.wsp.is_some(),
        "wsp_version": st.wsp.as_ref().map(|w| w.lock().version()),
        "persistence": st.store.is_some(),
        "uptime_s": r2(st.started.elapsed().as_secs_f64()),
        "engine_info": st.batcher.info,
        "batcher": stats,
    }))
    .into_response()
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
    let data: Vec<Value> = ids.iter().map(|id| json!({"id": id, "object": "model", "created": now, "owned_by": "zinfer"})).collect();
    axum::Json(json!({"object": "list", "data": data})).into_response()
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

// ------------------------------------------------------------------------------------------
// Chat completions
// ------------------------------------------------------------------------------------------

/// Parsed + validated chat completion request.
struct ChatReq {
    model: String,
    messages: Vec<Value>,
    max_tokens: usize,
    overrides: SamplingOverrides,
    stream: bool,
    tools: Option<Vec<Value>>,
    reasoning_effort: Option<String>,
    enable_thinking: Option<bool>,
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
    let max_tokens = int("max_tokens", 1.0, 131_072.0)?;
    let max_completion = int("max_completion_tokens", 1.0, 131_072.0)?;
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
        dry_multiplier: f32o(num("dry_multiplier", 0.0, 5.0, true)?),
        dry_base: f32o(num("dry_base", 1.0, 4.0, true)?),
        dry_allowed_length: int("dry_allowed_length", 1.0, 16.0)?.map(|x| x as usize),
        dry_penalty_last_n: int("dry_penalty_last_n", 0.0, 8192.0)?.map(|x| x as usize),
        thinking_budget: int("thinking_budget", 0.0, 65_536.0)?.map(|x| x as usize),
        strict_tools: boolean("strict_tools")?,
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
    Ok(ChatReq {
        model: obj.get("model").and_then(Value::as_str).unwrap_or("hua-35b").to_string(),
        messages,
        max_tokens: max_completion.or(max_tokens).unwrap_or(16_384) as usize,
        overrides,
        stream: boolean("stream")?.unwrap_or(false),
        tools,
        reasoning_effort: obj.get("reasoning_effort").and_then(Value::as_str).map(str::to_string),
        enable_thinking,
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
    requested.min(max_ctx.saturating_sub(prompt_len).max(1)).clamp(1, 131_072)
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

fn usage_json(res: &GenResult) -> Value {
    json!({
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "total_tokens": res.prompt_tokens + res.completion_tokens,
        "prompt_tokens_details": {"cached_tokens": res.cached_tokens},
    })
}

fn zinfer_metrics(res: &GenResult) -> Value {
    json!({
        "loops_executed": res.loops_executed,
        "pass_counts": res.pass_counts,
        "avg_passes": res.avg_passes(),
        "halt_mode": res.halt_mode,
        "spec_mode": res.spec_mode,
        "mean_accepted": r2(res.mean_accepted()),
        "spec_accepted_tokens": res.spec_accepted,
        "ttft_ms": r2(res.ttft_s * 1000.0),
        "decode_tok_s": r2(res.decode_tok_s),
        "prefill_tok_s": r2(res.prefill_tok_s),
        "cached_tokens": res.cached_tokens,
        "new_prompt_tokens": res.new_prompt_tokens,
        "think_tokens_used": res.think_tokens_used,
        "think_budget_hit": res.think_budget_hit,
        "grammar_jump_tokens": res.grammar_jump_tokens,
        "dry_penalized_steps": res.dry_penalized_steps,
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
    starts_in_think: bool,
    matcher: Option<ToolCallMatcher>,
}

fn prepare(st: &AppState, opts: &TemplateOptions, tools: Option<&[Value]>, msgs: &[Value], strict: bool) -> anyhow::Result<Prepared> {
    let text = chat_template::render(msgs, tools, opts)?;
    let enc = st.tokenizer.encode(text.as_str(), false).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let matcher = match (strict, tools, st.registry.as_ref()) {
        (true, Some(t), Some(reg)) if !t.is_empty() => reg.get_matcher(t)?,
        _ => None,
    };
    Ok(Prepared { ids: enc.get_ids().to_vec(), starts_in_think: text.trim_end().ends_with("<think>"), matcher })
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
    let mut msgs = openai::extract_multimodal_messages(&req.messages).messages;
    if let Some(store) = &st.store {
        inject_preferences(store, &mut msgs);
    }
    let has_tools = req.tools.as_ref().is_some_and(|t| !t.is_empty());
    let mut ov = req.overrides.clone();
    ov.has_tools = has_tools;
    let params = SamplingParams::from_env_defaults(&ov, &ProcessEnv);
    let num_loops =
        openai::resolve_num_loops(&req.model, req.reasoning_effort.as_deref(), req.extra.num_loops, st.cfg.default_loops, st.cfg.max_loops);
    let halt_mode = req.extra.halt_mode.unwrap_or(st.cfg.default_halt);
    let spec_mode = req.extra.spec_mode.unwrap_or(st.cfg.default_spec);
    let req_id = format!("chatcmpl-{}", random_hex(24));
    let created = now_unix();

    // Template rendering, tokenisation and grammar compilation are CPU-heavy: keep them off the reactor.
    let opts = TemplateOptions {
        enable_thinking: req.enable_thinking,
        add_generation_prompt: true,
        reasoning_effort: template_effort(req.reasoning_effort.as_deref()),
        ..Default::default()
    };
    let (st2, tools, strict) = (st.clone(), req.tools.clone(), params.strict_tools);
    let prep = match tokio::task::spawn_blocking(move || prepare(&st2, &opts, tools.as_deref(), &msgs, strict)).await {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return detail(StatusCode::UNPROCESSABLE_ENTITY, format!("{e:#}")),
        Err(e) => return detail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e}")),
    };
    if prep.ids.len() + 16 >= st.cfg.max_ctx {
        return detail(StatusCode::BAD_REQUEST, format!("Prompt length {} exceeds max_ctx {}", prep.ids.len(), st.cfg.max_ctx));
    }

    let (tx, mut rx) = mpsc::unbounded_channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let prompt_len = prep.ids.len();
    let gen_req = GenRequest {
        prompt_ids: prep.ids,
        starts_in_think: prep.starts_in_think,
        num_loops,
        halt_mode,
        tau_p1: req.extra.tau_p1.unwrap_or(st.cfg.tau_p1),
        tau_p2: req.extra.tau_p2.unwrap_or(st.cfg.tau_p2),
        loop_cd_omega: req.extra.loop_cd_omega,
        spec_mode,
        max_new_tokens: clamp_max_new_tokens(req.max_tokens, st.cfg.max_ctx, prompt_len),
        params,
        tool_matcher: prep.matcher,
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
        let (reasoning, content) = if prep.starts_in_think && !res.text.contains("</think>") && !res.text.contains("<tool_call>") {
            // The prompt opened <think> and generation stopped before closing it: all of it is reasoning.
            (res.text.trim().to_string(), String::new())
        } else if prep.starts_in_think && !res.text.starts_with("<think>") {
            split_think_and_content(&format!("<think>{}", res.text))
        } else {
            split_think_and_content(&res.text)
        };
        let (content, calls) = parse_qwen_tool_calls(&content);
        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        msg.insert("content".into(), json!(content));
        if !reasoning.is_empty() {
            msg.insert("reasoning_content".into(), json!(reasoning));
        }
        if !calls.is_empty() {
            msg.insert("tool_calls".into(), Value::Array(calls.iter().map(|t| t.to_json()).collect()));
        }
        return axum::Json(json!({
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": req.model,
            "choices": [{"index": 0, "message": Value::Object(msg), "finish_reason": finish_reason(res.hit_max_tokens, !calls.is_empty())}],
            "usage": usage_json(&res),
            "timings": format_timings(res.prompt_tokens, res.completion_tokens, res.ttft_s * 1000.0, res.decode_tok_s, res.prefill_tok_s, res.cached_tokens),
            "zinfer_metrics": zinfer_metrics(&res),
        }))
        .into_response();
    }

    let tokenizer = st.tokenizer.clone();
    let stop_ids = st.stop_ids.clone();
    let model = req.model.clone();
    let starts_in_think = prep.starts_in_think;
    let st3 = st.clone();
    let (out_tx, out_rx) = mpsc::channel::<Result<Bytes, std::convert::Infallible>>(256);
    tokio::spawn(async move {
        let _guard = CancelOnDrop(cancel);
        let mut parser = ThinkAndToolStreamParser::new(starts_in_think);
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
                    let end = json!({
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason(res.hit_max_tokens, !parser.emitted_tool_calls.is_empty())}],
                        "usage": usage_json(&res),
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

fn record_usage(st: &AppState, res: &GenResult) {
    st.metrics.prompt_tokens.fetch_add(res.prompt_tokens as u64, Ordering::Relaxed);
    st.metrics.completion_tokens.fetch_add(res.completion_tokens as u64, Ordering::Relaxed);
    st.metrics.cached_tokens.fetch_add(res.cached_tokens as u64, Ordering::Relaxed);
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
        metrics: Metrics::default(),
        started: Instant::now(),
    })
}
