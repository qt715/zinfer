//! Embeddable Engine C ABI (`libzinfer.so`, declared in `include/zinfer.h`).
//!
//! All `extern "C"` entrypoints catch Rust panics, record thread-local diagnostics retrievable via
//! `zf_last_error()`, and manage returned buffers with explicit paired `zf_*_free()` destructors.

use crate::cuda::runtime::select_device;
use crate::model::bundle::Bundle;
use crate::model::clipboard::ClipboardFormat;
use crate::model::engine::{Engine, EngineConfig, KvDtype};
use crate::model::spotlight::{
    EmbedMode, EmbedRequest, SpanPoolMode, SpotlightDepth, SpotlightQuery, SpotlightRequest,
    SpotlightSignal, SpotlightSpan,
};
use crate::plugin::{
    PluginInvokeRequest, ZF_ABI_VERSION, ZF_ERR_ABI_MISMATCH, ZF_ERR_INVALID_ARG, ZF_ERR_RUNTIME,
    ZF_OK, ZfSpan,
};
use crate::scheduler::pool::PoolBackend;
use anyhow::{Result, anyhow, bail, ensure};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::ptr;

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_error(msg: impl AsRef<str>) {
    let clean: String = msg.as_ref().chars().map(|c| if c == '\0' { ' ' } else { c }).collect();
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new(clean).unwrap_or_else(|_| CString::new("zinfer error").unwrap());
    });
}

fn clear_error() {
    set_error("");
}

fn c_guard<F: FnOnce() -> Result<()>>(f: F) -> i32 {
    clear_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => ZF_OK,
        Ok(Err(e)) => {
            set_error(format!("{e:#}"));
            ZF_ERR_RUNTIME
        }
        Err(_) => {
            set_error("panic across zinfer C ABI boundary");
            ZF_ERR_RUNTIME
        }
    }
}

unsafe fn opt_cstr(p: *const c_char) -> Result<Option<String>> {
    if p.is_null() {
        return Ok(None);
    }
    let s = unsafe { CStr::from_ptr(p) }.to_str()?.to_string();
    Ok(if s.is_empty() { None } else { Some(s) })
}

fn vec_to_raw_f32(v: Vec<f32>) -> (*mut f32, usize) {
    if v.is_empty() {
        return (ptr::null_mut(), 0);
    }
    let boxed: Box<[f32]> = v.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut f32;
    (ptr, len)
}

unsafe fn free_raw_f32(ptr: *mut f32, len: usize) {
    if !ptr.is_null() && len > 0 {
        let slice_ptr = ptr::slice_from_raw_parts_mut(ptr, len);
        drop(unsafe { Box::from_raw(slice_ptr) });
    }
}

fn decode_kv_dtype(code: i32) -> Result<KvDtype> {
    match code {
        0 => Ok(KvDtype::F16),
        1 => Ok(KvDtype::Q8),
        2 => Ok(KvDtype::Q4),
        3 => Ok(KvDtype::SealKv3),
        4 => Ok(KvDtype::SealKv2),
        5 => Ok(KvDtype::SealKv4),
        6 => Ok(KvDtype::SealKv2Qjl),
        7 => Ok(KvDtype::SealKv25Polar),
        other => bail!("invalid zf_kv_dtype {other}"),

    }
}

fn decode_depth(code: i32, explicit_stop_layer: i32) -> Result<SpotlightDepth> {
    if explicit_stop_layer >= 0 {
        return Ok(SpotlightDepth::Layer(explicit_stop_layer as usize));
    }
    match code {
        0 => Ok(SpotlightDepth::Low),
        1 => Ok(SpotlightDepth::Med),
        2 => Ok(SpotlightDepth::High),
        3 => Ok(SpotlightDepth::Max),
        4 => Ok(SpotlightDepth::Full),
        other => bail!("invalid zf_spotlight_depth {other}"),
    }
}

fn decode_signal(code: i32) -> Result<SpotlightSignal> {
    match code {
        0 => Ok(SpotlightSignal::Attn),
        1 => Ok(SpotlightSignal::Qsa),
        2 => Ok(SpotlightSignal::Hybrid { attn_weight: 0.75, qsa_weight: 0.25 }),
        other => bail!("invalid zf_spotlight_signal {other}"),
    }
}

fn decode_pool(code: i32) -> Result<SpanPoolMode> {
    match code {
        0 => Ok(SpanPoolMode::Max),
        1 => Ok(SpanPoolMode::Mean),
        2 => Ok(SpanPoolMode::TopKMean(3)),
        3 => Ok(SpanPoolMode::MaxPlusMean),
        other => bail!("invalid zf_span_pool {other}"),
    }
}

fn decode_embed_mode(code: i32) -> Result<EmbedMode> {
    match code {
        0 => Ok(EmbedMode::Auto),
        1 => Ok(EmbedMode::Concept),
        2 => Ok(EmbedMode::Sidecar),
        3 => Ok(EmbedMode::HiddenLast),
        4 => Ok(EmbedMode::HiddenMean),
        other => bail!("invalid zf_embed_mode {other}"),
    }
}

// ======================================================================================
// Exact C11 ABI Structs (Part B of include/zinfer.h)
// ======================================================================================

pub struct ZfEngine {
    engine: Engine,
}

#[repr(C)]
pub struct ZfEngineConfig {
    pub struct_size: u32,
    pub bundle_dir: *const c_char,
    pub gpu_device: i32,
    pub kv_dtype: i32,
    pub max_seqs: u32,
    pub max_seq_len: u32,
    pub max_tokens: u32,
    pub kv_pool_tokens: u32,
    pub cuda_graphs: i32,
    pub disable_loop: i32,
    pub ncm_sidecar: *const c_char,
    pub decision_sidecar: *const c_char,
    pub spotlight_profile: *const c_char,
    pub embed_sidecar: *const c_char,
}

#[repr(C)]
pub struct ZfSpotlightReq {
    pub struct_size: u32,
    pub context_ids: *const u32,
    pub context_len: usize,
    pub ctx_start: u32,
    pub ctx_end: u32,
    pub query_ids: *const u32,
    pub query_len: usize,
    pub query_score_offset: u32,
    pub spans: *const ZfSpan,
    pub n_spans: usize,
    pub depth: i32,
    pub explicit_stop_layer: i32,
    pub signal: i32,
    pub pool: i32,
    pub return_token_scores: i32,
}

#[repr(C)]
pub struct ZfSpotlightRes {
    pub span_scores: *mut f32,
    pub span_raw_scores: *mut f32,
    pub n_spans: usize,
    pub token_scores: *mut f32,
    pub n_tokens: usize,
    pub layers_run: i32,
    pub total_layers: i32,
    pub prefill_ms: f64,
    pub score_ms: f64,
}

#[repr(C)]
pub struct ZfEmbedReq {
    pub struct_size: u32,
    pub token_ids: *const u32,
    pub n_tokens: usize,
    pub mode: i32,
    pub explicit_stop_layer: i32,
    pub dimensions: u32,
}

#[repr(C)]
pub struct ZfEmbedRes {
    pub vector: *mut f32,
    pub dimensions: usize,
    pub layers_run: i32,
    pub prefill_ms: f64,
}

#[repr(C)]
pub struct ZfPluginCall {
    pub struct_size: u32,
    pub context_ids: *const u32,
    pub context_len: usize,
    pub ctx_start: u32,
    pub ctx_end: u32,
    pub query_ids: *const u32,
    pub query_len: usize,
    pub query_score_offset: u32,
    pub spans: *const ZfSpan,
    pub n_spans: usize,
    pub depth: i32,
    pub explicit_stop_layer: i32,
    pub signal: i32,
    pub include_hidden: i32,
    pub include_embedding: i32,
    pub embed_mode: i32,
    pub params_json: *const c_char,
}

#[repr(C)]
pub struct ZfPluginCallRes {
    pub values: *mut f32,
    pub n_values: usize,
    pub json: *mut c_char,
    pub json_len: usize,
    pub layers_run: i32,
    pub prefill_ms: f64,
    pub plugin_ms: f64,
}

// ======================================================================================
// Exported `extern "C"` Functions
// ======================================================================================

#[unsafe(no_mangle)]
pub extern "C" fn zf_abi_version() -> u32 {
    ZF_ABI_VERSION
}

#[unsafe(no_mangle)]
pub extern "C" fn zf_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_engine_config_default(out: *mut ZfEngineConfig) {
    if out.is_null() {
        return;
    }
    unsafe {
        *out = ZfEngineConfig {
            struct_size: std::mem::size_of::<ZfEngineConfig>() as u32,
            bundle_dir: ptr::null(),
            gpu_device: 0,
            kv_dtype: 3, // ZF_KV_DTYPE_SEALKV3
            max_seqs: 1,
            max_seq_len: 131_072,
            max_tokens: 512,
            kv_pool_tokens: 131_072,
            cuda_graphs: 0,
            disable_loop: 0,
            ncm_sidecar: ptr::null(),
            decision_sidecar: ptr::null(),
            spotlight_profile: ptr::null(),
            embed_sidecar: ptr::null(),
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_engine_open(cfg: *const ZfEngineConfig, out: *mut *mut ZfEngine) -> i32 {
    if cfg.is_null() || out.is_null() {
        set_error("zf_engine_open: cfg or out is NULL");
        return ZF_ERR_INVALID_ARG;
    }
    let c = unsafe { &*cfg };
    if c.struct_size != std::mem::size_of::<ZfEngineConfig>() as u32 {
        set_error(format!(
            "zf_engine_open: struct_size mismatch ({} != {})",
            c.struct_size,
            std::mem::size_of::<ZfEngineConfig>()
        ));
        return ZF_ERR_ABI_MISMATCH;
    }
    c_guard(|| {
        let bundle_path = unsafe { opt_cstr(c.bundle_dir)? }
            .map(PathBuf::from)
            .ok_or_else(|| anyhow!("zf_engine_open: bundle_dir is required"))?;
        select_device(c.gpu_device, None)?;
        let bundle = Bundle::open(&bundle_path)?;
        let max_seqs = c.max_seqs.max(1) as usize;
        let max_seq_len = c.max_seq_len.max(64) as usize;
        let max_tokens = (c.max_tokens.max(16) as usize).min(max_seq_len);
        let kv_pool_tokens = c.kv_pool_tokens.max(max_seq_len as u32) as usize;
        let eng_cfg = EngineConfig {
            max_seqs,
            max_seq_len,
            max_tokens,
            max_logit_rows: max_tokens.min(64),
            kv_dtype: decode_kv_dtype(c.kv_dtype)?,
            kv_pool_tokens,
            gpu_ckpts: 1,
            cpu_ckpts: 1,
            spec_snapshots: false,
            spec_prefixes: false,
            cuda_graphs: c.cuda_graphs != 0,
            disable_loop: c.disable_loop != 0,
            ncm_sidecar: unsafe { opt_cstr(c.ncm_sidecar)? }.map(PathBuf::from),
            decision_sidecar: unsafe { opt_cstr(c.decision_sidecar)? }.map(PathBuf::from),
            spotlight_profile: unsafe { opt_cstr(c.spotlight_profile)? }.map(PathBuf::from),
            embed_sidecar: unsafe { opt_cstr(c.embed_sidecar)? }.map(PathBuf::from),
            ..EngineConfig::default()
        };
        let mut engine = Engine::load(&bundle, eng_cfg)?;
        // Bind contiguous KV blocks for standalone embedded calls (slot 0..max_seqs).
        let blocks_per_slot = max_seq_len.div_ceil(crate::cuda::ffi::ZF_KV_BLOCK);
        let total_blocks = kv_pool_tokens / crate::cuda::ffi::ZF_KV_BLOCK;
        let usable = blocks_per_slot.min(total_blocks / max_seqs.max(1));
        for slot in 0..max_seqs {
            let base = (slot * usable) as u32;
            let table: Vec<u32> = (0..usable as u32).map(|j| base + j).collect();
            engine.set_block_table(slot, 0, &table)?;
            engine.zero_recurrent(slot)?;
        }
        unsafe {
            *out = Box::into_raw(Box::new(ZfEngine { engine }));
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_engine_close(eng: *mut ZfEngine) {
    if !eng.is_null() {
        drop(unsafe { Box::from_raw(eng) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_engine_info_json(eng: *const ZfEngine, out_json: *mut *mut c_char) -> i32 {
    if eng.is_null() || out_json.is_null() {
        set_error("zf_engine_info_json: NULL pointer");
        return ZF_ERR_INVALID_ARG;
    }
    c_guard(|| {
        let e = unsafe { &*eng };
        let s = e.engine.info_json().to_string();
        let cs = CString::new(s)?;
        unsafe { *out_json = cs.into_raw() };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_engine_load_plugin(
    eng: *mut ZfEngine,
    so_path: *const c_char,
    config_json: *const c_char,
) -> i32 {
    if eng.is_null() || so_path.is_null() {
        set_error("zf_engine_load_plugin: NULL pointer");
        return ZF_ERR_INVALID_ARG;
    }
    c_guard(|| {
        let e = unsafe { &mut *eng };
        let path = PathBuf::from(unsafe { opt_cstr(so_path)? }.ok_or_else(|| anyhow!("empty so_path"))?);
        let cfg = unsafe { opt_cstr(config_json)? };
        e.engine.load_plugin(&path, cfg.as_deref())?;
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_engine_list_plugins(eng: *const ZfEngine, out_json: *mut *mut c_char) -> i32 {
    if eng.is_null() || out_json.is_null() {
        set_error("zf_engine_list_plugins: NULL pointer");
        return ZF_ERR_INVALID_ARG;
    }
    c_guard(|| {
        let e = unsafe { &*eng };
        let s = serde_json::to_string(&e.engine.list_plugins())?;
        let cs = CString::new(s)?;
        unsafe { *out_json = cs.into_raw() };
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_spotlight_tokens(
    eng: *mut ZfEngine,
    req: *const ZfSpotlightReq,
    out: *mut ZfSpotlightRes,
) -> i32 {
    if eng.is_null() || req.is_null() || out.is_null() {
        set_error("zf_spotlight_tokens: NULL pointer");
        return ZF_ERR_INVALID_ARG;
    }
    let r = unsafe { &*req };
    if r.struct_size != std::mem::size_of::<ZfSpotlightReq>() as u32 {
        set_error("zf_spotlight_tokens: struct_size mismatch");
        return ZF_ERR_ABI_MISMATCH;
    }
    c_guard(|| {
        ensure!(!r.context_ids.is_null() && r.context_len > 0, "context_ids required");
        ensure!(!r.query_ids.is_null() && r.query_len > 0, "query_ids required");
        let e = unsafe { &mut *eng };
        let ctx_ids = unsafe { std::slice::from_raw_parts(r.context_ids, r.context_len) }.to_vec();
        let q_ids = unsafe { std::slice::from_raw_parts(r.query_ids, r.query_len) }.to_vec();
        let ctx_start = r.ctx_start as usize;
        let ctx_end = if r.ctx_end == 0 { ctx_ids.len() } else { r.ctx_end as usize };
        let spans = if !r.spans.is_null() && r.n_spans > 0 {
            unsafe { std::slice::from_raw_parts(r.spans, r.n_spans) }
                .iter()
                .enumerate()
                .map(|(i, s)| SpotlightSpan {
                    index: i,
                    label: None,
                    tok_start: s.tok_start as usize,
                    tok_end: s.tok_end as usize,
                    line_no: None,
                })
                .collect()
        } else {
            Vec::new()
        };
        let sreq = SpotlightRequest {
            model_name: "capi".into(),
            context_ids: ctx_ids,
            ctx_start,
            ctx_end,
            spans,
            vision_grids: Vec::new(),
            mm: None,
            queries: vec![SpotlightQuery {
                query: String::new(),
                token_ids: q_ids,
                score_row_offset: (r.query_score_offset as usize).min(r.query_len.saturating_sub(1)),
            }],
            depth: decode_depth(r.depth, r.explicit_stop_layer)?,
            signal: decode_signal(r.signal)?,
            pool: decode_pool(r.pool)?,
            fold_budget_tokens: None,
            context_lines: 0,
            top_k_vision_points: 0,
            return_token_scores: r.return_token_scores != 0,
            return_per_head: false,
            custom_profile: None,
        };
        let res = e.engine.run_spotlight(0, &sreq)?;
        let (span_scores, n_spans) = vec_to_raw_f32(res.query_scores.into_iter().next().unwrap_or_default());
        let (span_raw_scores, _) = vec_to_raw_f32(res.query_raw_scores.into_iter().next().unwrap_or_default());
        let (token_scores, n_tokens) = vec_to_raw_f32(
            res.token_scores
                .and_then(|v| v.into_iter().next())
                .unwrap_or_default(),
        );
        unsafe {
            *out = ZfSpotlightRes {
                span_scores,
                span_raw_scores,
                n_spans,
                token_scores,
                n_tokens,
                layers_run: res.layers_run as i32,
                total_layers: res.total_layers as i32,
                prefill_ms: res.prefill_ms,
                score_ms: res.score_ms,
            };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_spotlight_res_free(res: *mut ZfSpotlightRes) {
    if res.is_null() {
        return;
    }
    let r = unsafe { &mut *res };
    unsafe {
        free_raw_f32(r.span_scores, r.n_spans);
        free_raw_f32(r.span_raw_scores, r.n_spans);
        free_raw_f32(r.token_scores, r.n_tokens);
    }
    r.span_scores = ptr::null_mut();
    r.span_raw_scores = ptr::null_mut();
    r.token_scores = ptr::null_mut();
    r.n_spans = 0;
    r.n_tokens = 0;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_embed_tokens(
    eng: *mut ZfEngine,
    req: *const ZfEmbedReq,
    out: *mut ZfEmbedRes,
) -> i32 {
    if eng.is_null() || req.is_null() || out.is_null() {
        set_error("zf_embed_tokens: NULL pointer");
        return ZF_ERR_INVALID_ARG;
    }
    let r = unsafe { &*req };
    if r.struct_size != std::mem::size_of::<ZfEmbedReq>() as u32 {
        set_error("zf_embed_tokens: struct_size mismatch");
        return ZF_ERR_ABI_MISMATCH;
    }
    c_guard(|| {
        ensure!(!r.token_ids.is_null() && r.n_tokens > 0, "token_ids required");
        let e = unsafe { &mut *eng };
        let toks = unsafe { std::slice::from_raw_parts(r.token_ids, r.n_tokens) }.to_vec();
        let ereq = EmbedRequest {
            model_name: "capi".into(),
            inputs: vec![toks],
            mode: decode_embed_mode(r.mode)?,
            stop_layer: if r.explicit_stop_layer >= 0 { Some(r.explicit_stop_layer as usize) } else { None },
            loop_steps: None,
            dimensions: if r.dimensions > 0 { Some(r.dimensions as usize) } else { None },
            return_zlc1: false,
            zlc1_format: ClipboardFormat::Q4rht,
        };
        let res = e.engine.run_embed(0, &ereq)?;
        let vec = res.items.into_iter().next().map(|i| i.embedding).unwrap_or_default();
        let (ptr_v, dim) = vec_to_raw_f32(vec);
        unsafe {
            *out = ZfEmbedRes {
                vector: ptr_v,
                dimensions: dim,
                layers_run: res.layers_run as i32,
                prefill_ms: res.prefill_ms,
            };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_embed_res_free(res: *mut ZfEmbedRes) {
    if res.is_null() {
        return;
    }
    let r = unsafe { &mut *res };
    unsafe { free_raw_f32(r.vector, r.dimensions) };
    r.vector = ptr::null_mut();
    r.dimensions = 0;
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_invoke_plugin(
    eng: *mut ZfEngine,
    plugin_name: *const c_char,
    req: *const ZfPluginCall,
    out: *mut ZfPluginCallRes,
) -> i32 {
    if eng.is_null() || plugin_name.is_null() || req.is_null() || out.is_null() {
        set_error("zf_invoke_plugin: NULL pointer");
        return ZF_ERR_INVALID_ARG;
    }
    let r = unsafe { &*req };
    if r.struct_size != std::mem::size_of::<ZfPluginCall>() as u32 {
        set_error("zf_invoke_plugin: struct_size mismatch");
        return ZF_ERR_ABI_MISMATCH;
    }
    c_guard(|| {
        ensure!(!r.context_ids.is_null() && r.context_len > 0, "context_ids required");
        let e = unsafe { &mut *eng };
        let name = unsafe { opt_cstr(plugin_name)? }.ok_or_else(|| anyhow!("empty plugin_name"))?;
        let ctx_ids = unsafe { std::slice::from_raw_parts(r.context_ids, r.context_len) }.to_vec();
        let depth = decode_depth(r.depth, r.explicit_stop_layer)?;
        let spotlight = if !r.query_ids.is_null() && r.query_len > 0 {
            let q_ids = unsafe { std::slice::from_raw_parts(r.query_ids, r.query_len) }.to_vec();
            let ctx_start = r.ctx_start as usize;
            let ctx_end = if r.ctx_end == 0 { ctx_ids.len() } else { r.ctx_end as usize };
            let spans = if !r.spans.is_null() && r.n_spans > 0 {
                unsafe { std::slice::from_raw_parts(r.spans, r.n_spans) }
                    .iter()
                    .enumerate()
                    .map(|(i, s)| SpotlightSpan {
                        index: i,
                        label: None,
                        tok_start: s.tok_start as usize,
                        tok_end: s.tok_end as usize,
                        line_no: None,
                    })
                    .collect()
            } else {
                Vec::new()
            };
            Some(SpotlightRequest {
                model_name: "capi".into(),
                context_ids: ctx_ids.clone(),
                ctx_start,
                ctx_end,
                spans,
                vision_grids: Vec::new(),
                mm: None,
                queries: vec![SpotlightQuery {
                    query: String::new(),
                    token_ids: q_ids,
                    score_row_offset: (r.query_score_offset as usize).min(r.query_len.saturating_sub(1)),
                }],
                depth,
                signal: decode_signal(r.signal)?,
                pool: SpanPoolMode::MaxPlusMean,
                fold_budget_tokens: None,
                context_lines: 0,
                top_k_vision_points: 0,
                return_token_scores: true,
                return_per_head: false,
                custom_profile: None,
            })
        } else {
            None
        };
        let preq = PluginInvokeRequest {
            plugin_name: name,
            context_ids: ctx_ids,
            spotlight,
            depth,
            explicit_stop_layer: if r.explicit_stop_layer >= 0 { Some(r.explicit_stop_layer as usize) } else { None },
            include_hidden: r.include_hidden != 0,
            include_embedding: r.include_embedding != 0,
            embed_mode: decode_embed_mode(r.embed_mode)?,
            include_latent_signals: true,
            params_json: unsafe { opt_cstr(r.params_json)? },
        };
        let res = e.engine.run_plugin(0, &preq)?;
        let (values, n_values) = vec_to_raw_f32(res.values);
        let (json_ptr, json_len) = match res.output {
            Some(v) => {
                let s = v.to_string();
                let len = s.len();
                let cs = CString::new(s)?;
                (cs.into_raw(), len)
            }
            None => (ptr::null_mut(), 0),
        };
        unsafe {
            *out = ZfPluginCallRes {
                values,
                n_values,
                json: json_ptr,
                json_len,
                layers_run: res.layers_run as i32,
                prefill_ms: res.prefill_ms,
                plugin_ms: res.plugin_ms,
            };
        }
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zf_plugin_call_res_free(res: *mut ZfPluginCallRes) {
    if res.is_null() {
        return;
    }
    let r = unsafe { &mut *res };
    unsafe {
        free_raw_f32(r.values, r.n_values);
        zf_string_free(r.json);
    }
    r.values = ptr::null_mut();
    r.n_values = 0;
    r.json = ptr::null_mut();
    r.json_len = 0;
}
