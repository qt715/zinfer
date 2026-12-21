//! C ABI GPU-Stream Plugin System (`--plugin <path.so[:config_json]>`).
//!
//! Layout and constants match `include/zinfer.h` byte-for-byte. Loaded `.so` plugins execute
//! inside `Engine`'s single GPU worker thread with zero-copy access to device pointers
//! (`hidden_dev`, `spotlight_scores_dev`, `cuda_stream`) and host helpers (`d2h_sync`, `log_msg`).

use crate::cuda::ffi::cudaStream_t;
use crate::cuda::runtime::d2h_sync_stream;
use crate::model::spotlight::{EmbedMode, SpotlightDepth, SpotlightRequest};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::ptr;

pub const ZF_ABI_VERSION: u32 = 1;
pub const ZF_PLUGIN_ABI_VERSION: u32 = 1;
pub const ZF_PLUGIN_ENTRY_SYMBOL: &str = "zf_plugin_descriptor";

pub const ZF_OK: i32 = 0;
pub const ZF_ERR_INVALID_ARG: i32 = -1;
pub const ZF_ERR_ABI_MISMATCH: i32 = -2;
pub const ZF_ERR_NOT_FOUND: i32 = -3;
pub const ZF_ERR_UNSUPPORTED: i32 = -4;
pub const ZF_ERR_RUNTIME: i32 = -5;
pub const ZF_ERR_OOM: i32 = -6;

pub const ZF_PLUGIN_CAP_HIDDEN_HOOK: u32 = 1 << 0;
pub const ZF_PLUGIN_CAP_SPOTLIGHT_HOOK: u32 = 1 << 1;
pub const ZF_PLUGIN_CAP_LATENT_HOOK: u32 = 1 << 2;
pub const ZF_PLUGIN_CAP_CUSTOM_CALL: u32 = 1 << 3;

pub const ZF_PHASE_STATE_PROBE: u32 = 0;
pub const ZF_PHASE_PLUGIN_CALL: u32 = 1;

// ======================================================================================
// Exact C11 ABI Structs (mirroring include/zinfer.h)
// ======================================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ZfSpatialHotspot {
    pub x: f32,
    pub y: f32,
    pub box_xyxy: [f32; 4],
    pub row: i32,
    pub col: i32,
    pub score: f32,
    pub raw_score: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ZfLatentSignals {
    pub halt_logit: f32,
    pub halt_prob: f32,
    pub drift_energy: f32,
    pub surprise_energy: f32,
    pub ebm_energy: f32,
    pub cram_energy: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ZfSpan {
    pub tok_start: u32,
    pub tok_end: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ZfEngineMeta {
    pub struct_size: u32,
    pub hidden_size: i32,
    pub num_layers: i32,
    pub num_q_heads: i32,
    pub num_kv_heads: i32,
    pub vocab_size: i32,
    pub d_concept: i32,
    pub embed_dim: i32,
    pub has_ncm: i32,
    pub has_decision: i32,
    pub has_embed_sidecar: i32,
    pub kv_dtype: i32,
    pub cuda_stream: *mut c_void,
}

pub type ZfHostD2hFn = unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, usize) -> i32;
pub type ZfHostLogFn = unsafe extern "C" fn(*mut c_void, i32, *const c_char);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZfHostApi {
    pub abi_version: u32,
    pub struct_size: u32,
    pub meta: ZfEngineMeta,
    pub host_ctx: *mut c_void,
    pub d2h_sync: Option<ZfHostD2hFn>,
    pub log_msg: Option<ZfHostLogFn>,
}

#[repr(C)]
pub struct ZfPluginCtx {
    pub struct_size: u32,
    pub phase: u32,
    pub slot: i32,
    pub stop_layer: i32,
    pub layers_run: i32,
    pub hidden_size: i32,
    pub hidden_rows: i32,
    pub hidden_dev: *const f32,
    pub hidden_host: *const f32,
    pub ctx_len: i32,
    pub spotlight_scores_dev: *const f32,
    pub spotlight_scores_host: *const f32,
    pub n_spans: i32,
    pub span_scores: *const f32,
    pub span_raw_scores: *const f32,
    pub n_vision_hotspots: i32,
    pub vision_hotspots: *const ZfSpatialHotspot,
    pub has_latent_signals: i32,
    pub latent_signals: ZfLatentSignals,
    pub embed_dim: i32,
    pub embedding: *const f32,
    pub cuda_stream: *mut c_void,
    pub params_json: *const c_char,
}

#[repr(C)]
pub struct ZfPluginOutput {
    pub values: *mut f32,
    pub n_values: usize,
    pub json: *mut c_char,
    pub json_len: usize,
    pub user_data: *mut c_void,
}

impl Default for ZfPluginOutput {
    fn default() -> Self {
        Self {
            values: ptr::null_mut(),
            n_values: 0,
            json: ptr::null_mut(),
            json_len: 0,
            user_data: ptr::null_mut(),
        }
    }
}

pub type ZfPluginInitFn = unsafe extern "C" fn(*const ZfHostApi, *const c_char, *mut *mut c_void) -> i32;
pub type ZfPluginDestroyFn = unsafe extern "C" fn(*mut c_void);
pub type ZfPluginInvokeFn = unsafe extern "C" fn(*mut c_void, *const ZfPluginCtx, *mut ZfPluginOutput) -> i32;
pub type ZfPluginFreeOutputFn = unsafe extern "C" fn(*mut c_void, *mut ZfPluginOutput);
pub type ZfPluginEntryFn = unsafe extern "C" fn() -> *const ZfPluginDescriptor;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct ZfPluginDescriptor {
    pub abi_version: u32,
    pub struct_size: u32,
    pub name: *const c_char,
    pub version: *const c_char,
    pub caps: u32,
    pub preferred_stop_layer: i32,
    pub init: Option<ZfPluginInitFn>,
    pub destroy: Option<ZfPluginDestroyFn>,
    pub invoke: Option<ZfPluginInvokeFn>,
    pub free_output: Option<ZfPluginFreeOutputFn>,
}

// ======================================================================================
// Host Callbacks Provided to Plugins
// ======================================================================================

struct HostStreamCtx {
    stream: cudaStream_t,
}

unsafe extern "C" fn host_d2h_sync(
    host_ctx: *mut c_void,
    host_dst: *mut c_void,
    dev_src: *const c_void,
    bytes: usize,
) -> i32 {
    if host_ctx.is_null() || (bytes > 0 && (host_dst.is_null() || dev_src.is_null())) {
        return ZF_ERR_INVALID_ARG;
    }
    let ctx = unsafe { &*(host_ctx as *const HostStreamCtx) };
    match unsafe { d2h_sync_stream(ctx.stream, host_dst, dev_src, bytes) } {
        Ok(()) => ZF_OK,
        Err(_) => ZF_ERR_RUNTIME,
    }
}

unsafe extern "C" fn host_log_msg(_host_ctx: *mut c_void, level: i32, msg: *const c_char) {
    if msg.is_null() {
        return;
    }
    if let Ok(s) = unsafe { CStr::from_ptr(msg) }.to_str() {
        let tag = match level {
            0 => "DEBUG",
            1 => "INFO",
            2 => "WARN",
            _ => "ERROR",
        };
        eprintln!("[zinfer-plugin:{tag}] {s}");
    }
}

// ======================================================================================
// Dynamic Library Loader (POSIX dlopen/dlsym/dlclose)
// ======================================================================================

#[cfg(unix)]
mod dl {
    use std::ffi::{c_char, c_int, c_void};
    // Linux glibc RTLD_NOW | RTLD_LOCAL
    pub const RTLD_NOW: c_int = 2;
    unsafe extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dlerror() -> *const c_char;
    }
}

#[cfg(unix)]
fn dl_last_error() -> String {
    let p = unsafe { dl::dlerror() };
    if p.is_null() {
        "unknown dl error".to_string()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// Public metadata for one loaded plugin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginInfo {
    pub name: String,
    pub version: String,
    pub caps: u32,
    pub preferred_stop_layer: i32,
    pub path: String,
}

/// Single plugin invocation result copied into safe Rust memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PluginInvokeOutput {
    pub plugin_name: String,
    pub values: Vec<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<Value>,
    pub layers_run: usize,
    pub prefill_ms: f64,
    pub plugin_ms: f64,
}

/// Request for direct `POST /v1/plugins/{name}` or `zf_invoke_plugin`.
#[derive(Debug, Clone)]
pub struct PluginInvokeRequest {
    pub plugin_name: String,
    pub context_ids: Vec<u32>,
    pub spotlight: Option<SpotlightRequest>,
    pub depth: SpotlightDepth,
    pub explicit_stop_layer: Option<usize>,
    pub include_hidden: bool,
    pub include_embedding: bool,
    pub embed_mode: EmbedMode,
    pub include_latent_signals: bool,
    pub params_json: Option<String>,
}

struct LoadedPlugin {
    info: PluginInfo,
    lib_handle: *mut c_void,
    desc: ZfPluginDescriptor,
    state: *mut c_void,
}

// SAFETY: PluginRegistry is owned exclusively by Engine on the single GPU worker thread (never shared concurrently).
unsafe impl Send for LoadedPlugin {}

impl Drop for LoadedPlugin {
    fn drop(&mut self) {
        if let Some(destroy) = self.desc.destroy {
            unsafe { destroy(self.state) };
        }
        #[cfg(unix)]
        if !self.lib_handle.is_null() {
            unsafe {
                dl::dlclose(self.lib_handle);
            }
        }
    }
}

pub struct PluginRegistry {
    host_stream: Box<HostStreamCtx>,
    plugins: Vec<LoadedPlugin>,
    by_name: HashMap<String, usize>,
}

unsafe impl Send for PluginRegistry {}

impl PluginRegistry {
    pub fn new(stream: cudaStream_t) -> Self {
        Self {
            host_stream: Box::new(HostStreamCtx { stream }),
            plugins: Vec::new(),
            by_name: HashMap::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.plugins.is_empty()
    }

    pub fn list(&self) -> Vec<PluginInfo> {
        self.plugins.iter().map(|p| p.info.clone()).collect()
    }

    pub fn get_info(&self, name: &str) -> Option<&PluginInfo> {
        self.by_name.get(name).map(|&i| &self.plugins[i].info)
    }

    pub fn preferred_stop_layer(&self, name: &str) -> Option<usize> {
        let info = self.get_info(name)?;
        if info.preferred_stop_layer >= 0 {
            Some(info.preferred_stop_layer as usize)
        } else {
            None
        }
    }

    pub fn has_cap(&self, name: &str, cap: u32) -> bool {
        self.get_info(name).is_some_and(|i| (i.caps & cap) != 0)
    }

    #[cfg(not(unix))]
    pub fn load(&mut self, _so_path: &Path, _config_json: Option<&str>, _meta: ZfEngineMeta) -> Result<PluginInfo> {
        bail!("dynamic C ABI plugin loading is only implemented on Unix platforms")
    }

    #[cfg(unix)]
    pub fn load(&mut self, so_path: &Path, config_json: Option<&str>, meta: ZfEngineMeta) -> Result<PluginInfo> {
        ensure!(so_path.is_file(), "plugin shared library not found: {}", so_path.display());
        let path_c = CString::new(so_path.to_string_lossy().as_bytes())
            .context("plugin path contains interior NUL byte")?;
        let sym_c = CString::new(ZF_PLUGIN_ENTRY_SYMBOL).unwrap();

        let handle = unsafe { dl::dlopen(path_c.as_ptr(), dl::RTLD_NOW) };
        if handle.is_null() {
            bail!("dlopen({}) failed: {}", so_path.display(), dl_last_error());
        }

        let sym = unsafe { dl::dlsym(handle, sym_c.as_ptr()) };
        if sym.is_null() {
            let err = dl_last_error();
            unsafe { dl::dlclose(handle) };
            bail!("plugin {} missing symbol `{ZF_PLUGIN_ENTRY_SYMBOL}`: {err}", so_path.display());
        }

        let entry: ZfPluginEntryFn = unsafe { std::mem::transmute(sym) };
        let desc_ptr = unsafe { entry() };
        if desc_ptr.is_null() {
            unsafe { dl::dlclose(handle) };
            bail!("plugin {} returned NULL descriptor", so_path.display());
        }
        let desc = unsafe { *desc_ptr };
        let expected_sz = std::mem::size_of::<ZfPluginDescriptor>() as u32;
        if desc.abi_version != ZF_PLUGIN_ABI_VERSION || desc.struct_size != expected_sz {
            unsafe { dl::dlclose(handle) };
            bail!(
                "plugin {} ABI mismatch: abi_version={} (expected {ZF_PLUGIN_ABI_VERSION}), struct_size={} (expected {expected_sz})",
                so_path.display(),
                desc.abi_version,
                desc.struct_size
            );
        }
        if desc.name.is_null() || desc.invoke.is_none() {
            unsafe { dl::dlclose(handle) };
            bail!("plugin {} descriptor missing required `name` or `invoke` callback", so_path.display());
        }
        let name = unsafe { CStr::from_ptr(desc.name) }
            .to_str()
            .context("plugin name is not valid UTF-8")?
            .to_string();
        let version = if desc.version.is_null() {
            "0.0.0".to_string()
        } else {
            unsafe { CStr::from_ptr(desc.version) }.to_string_lossy().into_owned()
        };
        if name.is_empty() || self.by_name.contains_key(&name) {
            unsafe { dl::dlclose(handle) };
            bail!("invalid or duplicate plugin name {name:?}");
        }

        let host_api = ZfHostApi {
            abi_version: ZF_ABI_VERSION,
            struct_size: std::mem::size_of::<ZfHostApi>() as u32,
            meta,
            host_ctx: (&*self.host_stream as *const HostStreamCtx) as *mut c_void,
            d2h_sync: Some(host_d2h_sync),
            log_msg: Some(host_log_msg),
        };
        let cfg_c = match config_json {
            Some(s) => Some(CString::new(s).context("plugin config_json contains NUL")?),
            None => None,
        };
        let mut state: *mut c_void = ptr::null_mut();
        if let Some(init_fn) = desc.init {
            let rc = unsafe {
                init_fn(&host_api, cfg_c.as_ref().map_or(ptr::null(), |c| c.as_ptr()), &mut state)
            };
            if rc != ZF_OK {
                unsafe { dl::dlclose(handle) };
                bail!("plugin {name:?} init() failed with status {rc}");
            }
        }

        let info = PluginInfo {
            name: name.clone(),
            version,
            caps: desc.caps,
            preferred_stop_layer: desc.preferred_stop_layer,
            path: so_path.display().to_string(),
        };
        let idx = self.plugins.len();
        self.plugins.push(LoadedPlugin { info: info.clone(), lib_handle: handle, desc, state });
        self.by_name.insert(name, idx);
        Ok(info)
    }

    pub fn invoke(
        &self,
        name: &str,
        ctx: &ZfPluginCtx,
        layers_run: usize,
        prefill_ms: f64,
    ) -> Result<PluginInvokeOutput> {
        let &idx = self.by_name.get(name).ok_or_else(|| anyhow!("plugin {name:?} is not loaded"))?;
        let p = &self.plugins[idx];
        let invoke_fn = p.desc.invoke.ok_or_else(|| anyhow!("plugin {name:?} has no invoke callback"))?;
        let mut raw_out = ZfPluginOutput::default();
        let t0 = std::time::Instant::now();
        let rc = unsafe { invoke_fn(p.state, ctx, &mut raw_out) };
        let plugin_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if rc != ZF_OK {
            if let Some(free_fn) = p.desc.free_output {
                unsafe { free_fn(p.state, &mut raw_out) };
            }
            bail!("plugin {name:?} invoke() failed with status {rc}");
        }

        let values = if !raw_out.values.is_null() && raw_out.n_values > 0 {
            unsafe { std::slice::from_raw_parts(raw_out.values, raw_out.n_values) }.to_vec()
        } else {
            Vec::new()
        };
        let output = if !raw_out.json.is_null() {
            let slice = if raw_out.json_len > 0 {
                unsafe { std::slice::from_raw_parts(raw_out.json.cast::<u8>(), raw_out.json_len) }
            } else {
                unsafe { CStr::from_ptr(raw_out.json) }.to_bytes()
            };
            let s = std::str::from_utf8(slice).context("plugin output json is not valid UTF-8")?;
            Some(serde_json::from_str::<Value>(s).with_context(|| format!("parsing JSON from plugin {name:?}"))?)
        } else {
            None
        };

        if let Some(free_fn) = p.desc.free_output {
            unsafe { free_fn(p.state, &mut raw_out) };
        }

        Ok(PluginInvokeOutput {
            plugin_name: p.info.name.clone(),
            values,
            output,
            layers_run,
            prefill_ms,
            plugin_ms,
        })
    }
}

/// Parse `--plugin /path/to/plugin.so` or `--plugin /path/to/plugin.so:{"key":"val"}`.
pub fn parse_plugin_spec(spec: &str) -> (PathBuf, Option<String>) {
    if let Some(idx) = spec.find(".so:") {
        let split_at = idx + 3;
        let path = PathBuf::from(&spec[..split_at]);
        let cfg = spec[split_at + 1..].trim();
        (path, if cfg.is_empty() { None } else { Some(cfg.to_string()) })
    } else {
        (PathBuf::from(spec), None)
    }
}
