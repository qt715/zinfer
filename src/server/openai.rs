//! OpenAI compatibility: Qwen4 tool calls, reasoning deltas, request extras and timings.

use self::pyjson::{dumps, py_str, py_strip};
use crate::model::arch::{HUA35B_MAX_LOOPS, HaltMode, MAX_LOOPS_LIMIT, QWEN4_DEFAULT_MAX_POSITION_EMBEDDINGS, SpecMode};
use base64::Engine;
use rand::Rng;
use serde_json::{Map, Value, json};

pub struct ModelAlias {
    pub id: &'static str,
    pub name: &'static str,
    pub loops: usize,
    pub context_window: usize,
}

pub const MODEL_ALIASES: &[ModelAlias] = &[
    ModelAlias { id: "hua-35b", name: "Hua-35B", loops: HUA35B_MAX_LOOPS, context_window: 1_048_576 },
    ModelAlias { id: "hua-35b-fast", name: "Hua-35B Fast", loops: 1, context_window: 1_048_576 },
    ModelAlias { id: "hua-35b-deep", name: "Hua-35B Deep", loops: 3, context_window: 1_048_576 },
];

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtraBody {
    pub num_loops: Option<usize>,
    pub halt_mode: Option<HaltMode>,
    pub spec_mode: Option<SpecMode>,
    pub tau_p1: Option<f32>,
    pub tau_p2: Option<f32>,
    pub loop_cd_omega: Option<f32>,
    pub phase_latch_warmup: Option<usize>,
    pub phase_latch_hard: Option<usize>,
    pub clipboard_refs: Vec<String>,
    pub clipboard_space_id: Option<String>,
    pub clipboard_query: Option<String>,
    pub clipboard_top_k: Option<usize>,
    pub export_latent_scratchpad: Option<bool>,
    /// P2 latent scratchpad mode (`"pure"` enforces zero-`<think>` / `thinking_tokens == 0`, `"hybrid"`, or `"off"`).
    pub latent_scratchpad_mode: Option<String>,
    /// Explicit per-request latent reasoning step budget (`0..=64`; `0` forces zero latent steps for LCU ablation).
    pub latent_steps: Option<usize>,
    /// LCU (`arXiv:2612.28783`) causal ablation: zero/disable latent conditioning for this request.
    pub zero_latent_conditioning: Option<bool>,
    /// LCU causal ablation: donor latent embeddings (base64 `ZLC1`, `LatentScratchpadWire` object, or float array).
    pub inject_latent_scratchpad_embeddings: Option<Value>,
    /// Optional donor identifier logged alongside shuffled latent ablation requests.
    pub shuffled_latent_donor_id: Option<String>,
}


pub fn parse_extra_body(req: &Value) -> Result<ExtraBody, String> {
    let extra = req.get("extra_body").filter(|v| !v.is_null());
    if extra.is_some_and(|v| !v.is_object()) {
        return Err("extra_body must be an object".into());
    }
    let get = |key: &str| req.get(key).filter(|v| !v.is_null()).or_else(|| extra.and_then(|v| v.get(key)).filter(|v| !v.is_null()));
    let num_loops = get("num_loops")
        .map(|v| {
            v.as_u64()
                .filter(|&n| (1..=MAX_LOOPS_LIMIT as u64).contains(&n))
                .map(|n| n as usize)
                .ok_or_else(|| format!("num_loops must be an integer in 1..={MAX_LOOPS_LIMIT}"))
        })
        .transpose()?;
    let halt_mode = get("halt_mode")
        .map(|v| v.as_str().and_then(HaltMode::parse).ok_or_else(|| "halt_mode must be off, soft, early_exit, syndrome, auto, phase_latch or entropy_probe".to_string()))
        .transpose()?;
    let spec_mode = get("spec_mode")
        .map(|v| v.as_str().and_then(SpecMode::parse).ok_or_else(|| "spec_mode must be off, mtp, mtp_k4, mtp_k5, mtp_k6, mtp_adaptive, amtp, loopmax, dflash2, treespark or dflash2_tree".to_string()))
        .transpose()?;
    let tau = |key| get(key).map(|v| v.as_f64().map(|x| x as f32).filter(|x| x.is_finite())
        .ok_or_else(|| format!("{key} must be a finite number"))).transpose();
    let latch_int = |key| get(key).map(|v| v.as_u64().filter(|&n| n <= QWEN4_DEFAULT_MAX_POSITION_EMBEDDINGS as u64).map(|n| n as usize)
        .ok_or_else(|| format!("{key} must be an integer in 0..={QWEN4_DEFAULT_MAX_POSITION_EMBEDDINGS}"))).transpose();
    let clipboard_refs = match get("clipboard_refs") {
        Some(v) => v
            .as_array()
            .ok_or_else(|| "clipboard_refs must be an array of clipboard ids".to_string())?
            .iter()
            .map(|x| x.as_str().filter(|s| !s.is_empty()).map(String::from).ok_or_else(|| "clipboard_refs entries must be non-empty strings".to_string()))
            .collect::<Result<Vec<_>, _>>()?,
        None => Vec::new(),
    };
    let clipboard_space_id = get("clipboard_space_id")
        .map(|v| v.as_str().filter(|s| !s.is_empty()).map(String::from).ok_or_else(|| "clipboard_space_id must be a non-empty string".to_string()))
        .transpose()?;
    let clipboard_query = get("clipboard_query")
        .map(|v| v.as_str().map(str::trim).filter(|s| !s.is_empty()).map(String::from).ok_or_else(|| "clipboard_query must be a non-empty string".to_string()))
        .transpose()?;
    let clipboard_top_k = get("clipboard_top_k")
        .map(|v| v.as_u64().filter(|&n| (1..=32).contains(&n)).map(|n| n as usize).ok_or_else(|| "clipboard_top_k must be an integer in 1..=32".to_string()))
        .transpose()?;
    let export_latent_scratchpad = get("export_latent_scratchpad")
        .or_else(|| get("return_latent_scratchpad"))
        .map(|v| v.as_bool().ok_or_else(|| "export_latent_scratchpad must be a boolean".to_string()))
        .transpose()?;
    let latent_scratchpad_mode = get("latent_scratchpad_mode")
        .or_else(|| get("latent_mode"))
        .map(|v| {
            let s = v
                .as_str()
                .map(|s| s.trim().to_ascii_lowercase())
                .ok_or_else(|| "latent_scratchpad_mode must be \"pure\", \"hybrid\", \"adaptive\", or \"off\"".to_string())?;
            match s.as_str() {
                "pure" | "hybrid" | "adaptive" | "off" => Ok(s),
                _ => Err("latent_scratchpad_mode must be \"pure\", \"hybrid\", \"adaptive\", or \"off\"".to_string()),
            }
        })
        .transpose()?;
    let latent_steps = get("latent_steps")
        .map(|v| {
            v.as_u64()
                .filter(|&n| n <= 64)
                .map(|n| n as usize)
                .ok_or_else(|| "latent_steps must be an integer in 0..=64".to_string())
        })
        .transpose()?;
    let zero_latent_conditioning = get("zero_latent_conditioning")
        .map(|v| v.as_bool().ok_or_else(|| "zero_latent_conditioning must be a boolean".to_string()))
        .transpose()?;
    let inject_latent_scratchpad_embeddings = get("inject_latent_scratchpad_embeddings").cloned();
    let shuffled_latent_donor_id = get("shuffled_latent_donor_id")
        .map(|v| v.as_str().filter(|s| !s.is_empty()).map(String::from).ok_or_else(|| "shuffled_latent_donor_id must be a non-empty string".to_string()))
        .transpose()?;
    Ok(ExtraBody {
        num_loops,
        halt_mode,
        spec_mode,
        tau_p1: tau("tau_p1")?,
        tau_p2: tau("tau_p2")?,
        loop_cd_omega: tau("loop_cd_omega")?,
        phase_latch_warmup: latch_int("phase_latch_warmup")?,
        phase_latch_hard: latch_int("phase_latch_hard")?,
        clipboard_refs,
        clipboard_space_id,
        clipboard_query,
        clipboard_top_k,
        export_latent_scratchpad,
        latent_scratchpad_mode,
        latent_steps,
        zero_latent_conditioning,
        inject_latent_scratchpad_embeddings,
        shuffled_latent_donor_id,
    })
}

/// Parse LCU (`arXiv:2612.28783`) donor latent embeddings from:
/// - Base64-encoded `ZLC1` bytes (`q4rht`, `int8`, `bf16`, or raw LE `f32`),
/// - A `LatentScratchpadWire` JSON object (or object with `"latent_scratchpad_embeddings"`),
/// - A 1D `[f32, ...]` or 2D `[[f32, ...], ...]` JSON float array.
/// Returns `(dim, per_step_vectors)`.
pub fn parse_injected_latent_embeddings(
    raw: &Value,
    expected_dim: Option<usize>,
) -> Result<(usize, Vec<Vec<f32>>), String> {
    use crate::model::clipboard::{ClipboardFormat, DEFAULT_CONCEPT_DIM, LatentScratchpadWire, decode_slots};
    match raw {
        Value::String(b64) => {
            let trimmed = b64.trim();
            if trimmed.is_empty() {
                return Err("inject_latent_scratchpad_embeddings string is empty".into());
            }
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(trimmed)
                .map_err(|e| format!("invalid base64 in inject_latent_scratchpad_embeddings: {e}"))?;
            if bytes.is_empty() {
                return Err("decoded inject_latent_scratchpad_embeddings is empty".into());
            }
            let mut dims = Vec::new();
            if let Some(d) = expected_dim.filter(|&d| d > 0) {
                dims.push(d);
            }
            for d in [DEFAULT_CONCEPT_DIM, 256, 1024, 128, 64, 2048] {
                if !dims.contains(&d) {
                    dims.push(d);
                }
            }
            for &dim in &dims {
                for fmt in [ClipboardFormat::Q4rht, ClipboardFormat::Int8, ClipboardFormat::Bf16] {
                    if let Ok(stride) = fmt.slot_bytes(dim)
                        && stride > 0
                        && bytes.len().is_multiple_of(stride)
                    {
                        let n_slots = bytes.len() / stride;
                        if n_slots > 0 && let Ok(flat) = decode_slots(&bytes, dim, n_slots, fmt) {
                            let vecs = flat.chunks_exact(dim).map(|c| c.to_vec()).collect();
                            return Ok((dim, vecs));
                        }
                    }
                }
            }
            let fallback_dim = expected_dim.unwrap_or(DEFAULT_CONCEPT_DIM);
            if bytes.len() >= 4 && bytes.len().is_multiple_of(4) {
                let floats: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let dim = if fallback_dim > 0 && floats.len().is_multiple_of(fallback_dim) {
                    fallback_dim
                } else {
                    floats.len()
                };
                let vecs = floats.chunks_exact(dim).map(|c| c.to_vec()).collect();
                return Ok((dim, vecs));
            }
            Err(format!("cannot decode inject_latent_scratchpad_embeddings ({} bytes)", bytes.len()))
        }
        Value::Object(obj) => {
            if obj.contains_key("version") && obj.contains_key("dim") {
                let wire: LatentScratchpadWire = serde_json::from_value(raw.clone())
                    .map_err(|e| format!("invalid LatentScratchpadWire in inject_latent_scratchpad_embeddings: {e}"))?;
                let entry = wire
                    .decode_stateless("lcu_donor")
                    .map_err(|e| format!("invalid wire payload in inject_latent_scratchpad_embeddings: {e}"))?;
                let flat = decode_slots(&entry.data, entry.dim, entry.n_slots, entry.fmt)
                    .map_err(|e| format!("failed decoding donor scratchpad slots: {e}"))?;
                let vecs = flat.chunks_exact(entry.dim).map(|c| c.to_vec()).collect();
                return Ok((entry.dim, vecs));
            }
            if let Some(inner) = obj.get("latent_scratchpad_embeddings") {
                let dim = obj.get("dim").and_then(Value::as_u64).map(|d| d as usize).or(expected_dim);
                return parse_injected_latent_embeddings(inner, dim);
            }
            Err("inject_latent_scratchpad_embeddings object must be a LatentScratchpadWire or contain latent_scratchpad_embeddings".into())
        }
        Value::Array(arr) => {
            if arr.is_empty() {
                return Err("inject_latent_scratchpad_embeddings array is empty".into());
            }
            if arr[0].is_array() {
                let mut vecs = Vec::with_capacity(arr.len());
                let mut dim = 0usize;
                for (i, row) in arr.iter().enumerate() {
                    let r = row
                        .as_array()
                        .ok_or_else(|| format!("inject_latent_scratchpad_embeddings[{i}] must be a float array"))?;
                    if r.is_empty() {
                        return Err(format!("inject_latent_scratchpad_embeddings[{i}] is empty"));
                    }
                    if dim == 0 {
                        dim = r.len();
                    } else if r.len() != dim {
                        return Err(format!(
                            "inject_latent_scratchpad_embeddings[{i}] length {} != expected {dim}",
                            r.len()
                        ));
                    }
                    let v: Vec<f32> = r
                        .iter()
                        .map(|x| x.as_f64().map(|f| f as f32).filter(|f| f.is_finite()).ok_or_else(|| "non-finite latent value".to_string()))
                        .collect::<Result<_, _>>()?;
                    vecs.push(v);
                }
                return Ok((dim, vecs));
            }
            let flat: Vec<f32> = arr
                .iter()
                .map(|x| x.as_f64().map(|f| f as f32).filter(|f| f.is_finite()).ok_or_else(|| "non-finite latent value".to_string()))
                .collect::<Result<_, _>>()?;
            let dim = match expected_dim {
                Some(d) if d > 0 && flat.len().is_multiple_of(d) => d,
                _ => flat.len(),
            };
            let vecs = flat.chunks_exact(dim).map(|c| c.to_vec()).collect();
            Ok((dim, vecs))
        }
        _ => Err("inject_latent_scratchpad_embeddings must be a base64 string, LatentScratchpadWire object, or float array".into()),
    }
}

/// Extract and validate portable `ZLC1` `latent_scratchpad` attachments from incoming `messages[]`
/// in chronological turn order for zero-`<think>` multi-turn latent replay.
pub fn extract_message_latent_scratchpads(
    raw: &[Value],
) -> Result<Vec<(usize, crate::model::clipboard::LatentScratchpadWire)>, String> {
    let mut out = Vec::new();
    for (idx, msg) in raw.iter().enumerate() {
        let Some(sp_val) = msg.get("latent_scratchpad").filter(|v| !v.is_null()) else {
            continue;
        };
        if !sp_val.is_object() {
            return Err(format!("messages[{idx}].latent_scratchpad must be an object"));
        }
        let wire: crate::model::clipboard::LatentScratchpadWire = serde_json::from_value(sp_val.clone())
            .map_err(|e| format!("invalid messages[{idx}].latent_scratchpad: {e}"))?;
        if wire.version != crate::model::clipboard::SCRATCHPAD_WIRE_VERSION {
            return Err(format!(
                "messages[{idx}].latent_scratchpad has unsupported version {:?}",
                wire.version
            ));
        }
        if wire.slots_exported == 0 {
            return Err(format!("messages[{idx}].latent_scratchpad.slots_exported must be > 0"));
        }
        out.push((idx, wire));
    }
    Ok(out)
}

/// Explicit loops > reasoning effort > model alias > configured default.
pub fn resolve_num_loops(
    model: &str,
    reasoning_effort: Option<&str>,
    explicit: Option<usize>,
    default_loops: usize,
    max_loops: usize,
) -> usize {
    let n = explicit
        .or_else(|| match reasoning_effort.unwrap_or("").trim().to_ascii_lowercase().as_str() {
            "none" | "off" | "minimal" => Some(1),
            "low" => Some(2),
            "medium" | "high" | "xhigh" => Some(3),
            _ => None,
        })
        .unwrap_or_else(|| match model.trim().to_ascii_lowercase().as_str() {
            "hua-35b-fast" => 1,
            "hua-35b-deep" => 3,
            _ => default_loops,
        });
    n.clamp(1, max_loops.clamp(1, MAX_LOOPS_LIMIT))
}

/// Random `call_<10 hex>` id (Python: `f"call_{uuid.uuid4().hex[:10]}"`).
pub fn new_call_id() -> String {
    let mut rng = rand::rng();
    let v: u64 = rng.random();
    format!("call_{:010x}", v & 0xff_ffff_ffff)
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl ToolCall {
    pub fn to_json(&self) -> Value {
        json!({"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}})
    }
    pub fn to_json_indexed(&self, index: usize) -> Value {
        json!({"index": index, "id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}})
    }
}

const RAW_TEXT_PARAMS: &[&str] = &["content", "text", "input", "code", "body", "command", "query", "message"];

fn is_raw(k: &str) -> bool {
    RAW_TEXT_PARAMS.contains(&k)
}

/// Python `re`'s `$` (no MULTILINE): end of string, or just before a final `\n`.
#[inline]
fn at_dollar(s: &str, i: usize) -> bool {
    i == s.len() || (i + 1 == s.len() && s.as_bytes()[i] == b'\n')
}

/// Find `<tag=([^>]+)>` starting at or after `from`; returns (match_start, name, content_start).
fn find_tag_with_name<'a>(s: &'a str, tag: &str, from: usize) -> Option<(usize, &'a str, usize)> {
    let mut pos = from;
    while let Some(rel) = s[pos..].find(tag) {
        let start = pos + rel;
        let name_start = start + tag.len();
        if let Some(gt) = s[name_start..].find('>')
            && gt >= 1
        {
            return Some((start, &s[name_start..name_start + gt], name_start + gt + 1));
        }
        pos = start + 1;
        while !s.is_char_boundary(pos) {
            pos += 1;
        }
    }
    None
}

#[inline]
fn next_char(s: &str, i: usize) -> usize {
    i + s[i..].chars().next().map(|c| c.len_utf8()).unwrap_or(1)
}

/// `re.search(r"<function=([^>]+)>([\s\S]*?)(?:</function>|$)")` + parameter `finditer`.
fn parse_xml_function(raw: &str) -> Option<(String, Map<String, Value>)> {
    let (_, name, body_start) = find_tag_with_name(raw, "<function=", 0)?;
    let mut i = body_start;
    let body_end = loop {
        if raw[i..].starts_with("</function>") || at_dollar(raw, i) {
            break i;
        }
        i = next_char(raw, i);
    };
    let body = &raw[body_start..body_end];
    let mut args = Map::new();
    let mut pos = 0usize;
    while let Some((_, key, v_start)) = find_tag_with_name(body, "<parameter=", pos) {
        // Lazy value: first `</parameter>` (consumed), `(?=<parameter=)` lookahead, or `$`.
        let mut i = v_start;
        let (v_end, next) = loop {
            if body[i..].starts_with("</parameter>") {
                break (i, i + "</parameter>".len());
            }
            if body[i..].starts_with("<parameter=") || at_dollar(body, i) {
                break (i, i);
            }
            i = next_char(body, i);
        };
        pos = next;
        let k = py_strip(key).to_string();
        let mut v = &body[v_start..v_end];
        if let Some(s) = v.strip_prefix('\n') {
            v = s;
        }
        if let Some(s) = v.strip_suffix('\n') {
            v = s;
        }
        if !is_raw(&k) && matches!(py_strip(v), "None" | "null") {
            continue;
        }
        let keep_string = matches!(k.as_str(), "content" | "old_string" | "new_string");
        let val = if keep_string {
            Value::String(v.to_string())
        } else {
            serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.to_string()))
        };
        if val.is_null() && !is_raw(&k) {
            continue;
        }
        args.insert(k, val);
    }
    Some((py_strip(name).to_string(), args))
}

fn handle_tool_block(inner: &str) -> Option<ToolCall> {
    let raw = py_strip(inner);
    let mut name = String::new();
    let mut args_str = String::new();
    match serde_json::from_str::<Value>(raw) {
        Ok(obj) => {
            if let Some(o) = obj.as_object().filter(|o| o.contains_key("name")) {
                name = py_str(&o["name"]);
                let raw_args = o.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let args = match raw_args {
                    Value::Object(m) => {
                        Value::Object(m.into_iter().filter(|(k, v)| !v.is_null() && (is_raw(k) || v.as_str() != Some("None"))).collect())
                    }
                    other => other,
                };
                args_str = match args {
                    Value::String(s) => s,
                    other => dumps(&other, false),
                };
            }
        }
        Err(_) => {
            if let Some((n, a)) = parse_xml_function(raw) {
                name = n;
                args_str = dumps(&Value::Object(a), false);
            }
        }
    }
    if name.is_empty() {
        return None;
    }
    Some(ToolCall { id: new_call_id(), name, arguments: args_str })
}

/// `parse_qwen_tool_calls`: strip every `<tool_call>...</tool_call>` block that parses into a call.
pub fn parse_qwen_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    let mut out = String::with_capacity(text.len());
    let mut calls = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = text[pos..].find("<tool_call>") {
        let start = pos + rel;
        let inner_start = start + "<tool_call>".len();
        let Some(rel_end) = text[inner_start..].find("</tool_call>") else { break };
        let inner_end = inner_start + rel_end;
        let end = inner_end + "</tool_call>".len();
        out.push_str(&text[pos..start]);
        match handle_tool_block(&text[inner_start..inner_end]) {
            Some(tc) => calls.push(tc),
            None => out.push_str(&text[start..end]),
        }
        pos = end;
    }
    out.push_str(&text[pos..]);
    (py_strip(&out).to_string(), calls)
}

fn strip_special_stops(s: &str) -> String {
    s.replace("<|im_end|>", "").replace("<|endoftext|>", "")
}

/// `split_think_and_content`: returns `(reasoning_content, content)`.
pub fn split_think_and_content(text: &str) -> (String, String) {
    let text = strip_special_stops(text);
    if let Some(end_i) = text.find("</think>") {
        let body = text.strip_prefix("<think>").unwrap_or(&text);
        // When text starts with <think>, the optional group consumed it; recompute relative index.
        let (r, rest) = if text.starts_with("<think>") {
            let e = body.find("</think>").expect("closer present");
            (&body[..e], &body[e + "</think>".len()..])
        } else {
            (&text[..end_i], &text[end_i + "</think>".len()..])
        };
        return (py_strip(r).to_string(), py_strip(rest).to_string());
    }
    if text.starts_with("<think>") && text.contains("<tool_call>") {
        let idx = text.find("<tool_call>").unwrap();
        return (py_strip(&text["<think>".len()..idx]).to_string(), py_strip(&text[idx..]).to_string());
    }
    (String::new(), py_strip(&text).to_string())
}

/// Split completion text into `(reasoning_content, content)` while respecting whether
/// thinking blocks are allowed for this request.
///
/// When `allow_think_split == false` (e.g. `enable_thinking=false` or non-escalated
/// `pure_latent` mode), literal subword `</think>` occurrences are never allowed to
/// hijack visible text into `reasoning_content`.
pub fn split_response_text(text: &str, starts_in_think: bool, allow_think_split: bool) -> (String, String) {
    if !allow_think_split {
        let cleaned = strip_special_stops(text);
        return (String::new(), py_strip(&cleaned).to_string());
    }
    if starts_in_think && !text.contains("</think>") && !text.contains("<tool_call>") {
        (text.trim().to_string(), String::new())
    } else if starts_in_think && !text.starts_with("<think>") {
        split_think_and_content(&format!("<think>{text}"))
    } else {
        split_think_and_content(text)
    }
}

/// One OpenAI streaming `delta`.
#[derive(Debug, Clone, PartialEq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, call: ToolCall },
}

impl Delta {
    pub fn to_json(&self) -> Map<String, Value> {
        let mut m = Map::new();
        match self {
            Delta::Reasoning(s) => {
                m.insert("reasoning_content".into(), Value::String(s.clone()));
            }
            Delta::Content(s) => {
                m.insert("content".into(), Value::String(s.clone()));
            }
            Delta::ToolCall { index, call } => {
                m.insert("tool_calls".into(), Value::Array(vec![call.to_json_indexed(*index)]));
            }
        }
        m
    }
}

/// Incremental parser. Only a possible partial control tag is held between text chunks.
#[derive(Debug, Default)]
pub struct ThinkAndToolStreamParser {
    pub in_think: bool,
    pub in_tool: bool,
    pub suppress_think_split: bool,
    buf: String,
    tool_buf: String,
    trim_newlines: bool,
    pub emitted_tool_calls: Vec<ToolCall>,
}

impl ThinkAndToolStreamParser {
    pub fn new(starts_in_think: bool) -> Self {
        Self::new_with_think_split(starts_in_think, true)
    }

    pub fn new_with_think_split(starts_in_think: bool, allow_think_split: bool) -> Self {
        Self {
            in_think: allow_think_split && starts_in_think,
            suppress_think_split: !allow_think_split,
            ..Default::default()
        }
    }

    fn emit_tool_call(&mut self, out: &mut Vec<Delta>) {
        let inner = std::mem::take(&mut self.tool_buf);
        if let Some(call) = handle_tool_block(&inner) {
            let index = self.emitted_tool_calls.len();
            self.emitted_tool_calls.push(call.clone());
            out.push(Delta::ToolCall { index, call });
        } else {
            out.push(Delta::Content(format!("<tool_call>{inner}</tool_call>")));
        }
    }

    fn emit_text(&mut self, text: String, out: &mut Vec<Delta>) {
        if !text.is_empty() {
            if self.in_tool {
                self.tool_buf.push_str(&text);
            } else if self.in_think {
                out.push(Delta::Reasoning(text));
            } else {
                out.push(Delta::Content(text));
            }
        }
    }

    pub fn feed(&mut self, piece: &str) -> Vec<Delta> {
        self.buf.push_str(piece);
        let mut out = Vec::new();
        while !self.buf.is_empty() {
            if self.trim_newlines {
                let len = self.buf.len() - self.buf.trim_start_matches('\n').len();
                self.buf.drain(..len);
                if self.buf.is_empty() {
                    break;
                }
                self.trim_newlines = false;
            }
            let tags: &[&str] = if self.in_tool {
                &["</tool_call>", "<|im_end|>", "<|endoftext|>"]
            } else if self.in_think {
                &["<think>", "</think>", "<tool_call>", "<|im_end|>", "<|endoftext|>"]
            } else if self.suppress_think_split {
                &["<tool_call>", "<function=", "<|im_end|>", "<|endoftext|>"]
            } else {
                &["<think>", "</think>", "<tool_call>", "<function=", "<|im_end|>", "<|endoftext|>"]
            };
            let next = tags.iter().filter_map(|&tag| self.buf.find(tag).map(|i| (i, tag))).min_by_key(|&(i, _)| i);
            if let Some((i, tag)) = next {
                let text = self.buf.drain(..i).collect();
                self.emit_text(text, &mut out);
                self.buf.drain(..tag.len());
                match tag {
                    "<think>" => self.in_think = true,
                    "</think>" => {
                        self.in_think = false;
                        self.trim_newlines = true;
                    }
                    "<tool_call>" | "<function=" => {
                        self.in_think = false;
                        self.in_tool = true;
                        if tag == "<function=" {
                            self.tool_buf.push_str(tag);
                        }
                    }
                    "</tool_call>" => {
                        self.in_tool = false;
                        self.trim_newlines = true;
                        self.emit_tool_call(&mut out);
                    }
                    _ => {}
                }
                continue;
            }
            // A tag may span any number of chunks, including stop markers.
            let hold = tags
                .iter()
                .flat_map(|tag| (1..tag.len()).rev().map(move |n| &tag[..n]))
                .filter(|prefix| self.buf.ends_with(prefix))
                .map(str::len)
                .max()
                .unwrap_or(0);
            let cut = self.buf.len() - hold;
            let text = self.buf.drain(..cut).collect();
            self.emit_text(text, &mut out);
            break;
        }
        out
    }

    pub fn flush(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        let text = std::mem::take(&mut self.buf);
        self.emit_text(text, &mut out);
        if self.in_tool {
            self.in_tool = false;
            self.emit_tool_call(&mut out);
        }
        out
    }
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// llama.cpp-compatible `timings` block.
pub fn format_timings(
    prompt_tokens: usize,
    completion_tokens: usize,
    ttft_ms: f64,
    decode_tok_s: f64,
    prefill_tok_s: f64,
    cached_tokens: usize,
) -> Value {
    let pred_ms = if completion_tokens > 1 { ((completion_tokens.max(2) - 1) as f64 / decode_tok_s.max(1e-3)) * 1000.0 } else { 0.0 };
    json!({
        "prompt_n": prompt_tokens.saturating_sub(cached_tokens),
        "prompt_ms": round2(ttft_ms),
        "prompt_per_second": round2(prefill_tok_s),
        "predicted_n": completion_tokens,
        "predicted_ms": round2(pred_ms),
        "predicted_per_second": round2(decode_tok_s),
        "cache_n": cached_tokens,
    })
}

/// Result of `extract_multimodal_messages`, preserving decoded media payloads or loopback `file://`
/// paths for the multimodal encoder backend (`--mm-sidecar-url` or `--native-mm`).
pub struct ExtractedMessages {
    pub messages: Vec<Value>,
    pub media: Vec<crate::model::mm::MediaItem>,
    pub vision_frames: usize,
    pub audio_chunks: usize,
}

fn decode_data_url_with_mime(url: &str) -> Option<(String, Vec<u8>)> {
    let (meta, b64) = url.strip_prefix("data:")?.split_once(',')?;
    let mime = meta.split(';').next().unwrap_or("application/octet-stream").to_string();
    let data = base64::engine::general_purpose::STANDARD.decode(b64.trim()).ok()?;
    Some((mime, data))
}

fn extract_local_file_path(url: &str) -> Option<String> {
    let path = url.strip_prefix("file://")?;
    if path.is_empty() { None } else { Some(path.to_string()) }
}

/// Normalise tool-call `arguments` (JSON string -> dict without nulls) like `extract_multimodal_messages`.
fn normalize_tool_calls(tcs: &[Value]) -> Vec<Value> {
    tcs.iter()
        .map(|tc| {
            let mut tc = tc.clone();
            let mut func = tc.get("function").and_then(|f| f.as_object()).cloned().unwrap_or_default();
            let args = func.get("arguments").cloned().unwrap_or_else(|| json!({}));
            let new_args = match args {
                Value::String(s) => match serde_json::from_str::<Value>(&s) {
                    Ok(Value::Object(m)) => Value::Object(m.into_iter().filter(|(_, v)| !v.is_null()).collect()),
                    Ok(other) => json!({"value": other}),
                    Err(_) => {
                        if py_strip(&s).is_empty() {
                            json!({})
                        } else {
                            json!({"raw": s})
                        }
                    }
                },
                Value::Object(m) => Value::Object(m.into_iter().filter(|(_, v)| !v.is_null()).collect()),
                _ => json!({}),
            };
            func.insert("arguments".into(), new_args);
            if let Some(o) = tc.as_object_mut() {
                o.insert("function".into(), Value::Object(func));
            }
            tc
        })
        .collect()
}

const AUDIO_MARKER: &str = "<|audio_start|><|audio_pad|><|audio_end|>";

/// Extract OpenAI multimodal content parts (`image_url`, `video_url`, `input_audio`, etc.) into
/// chat-template markers plus ordered `MediaItem` payloads for multimodal encoding.
pub fn extract_multimodal_messages(raw: &[Value]) -> ExtractedMessages {
    let mut msgs = Vec::with_capacity(raw.len());
    let mut media: Vec<crate::model::mm::MediaItem> = Vec::new();
    let (mut n_vis, mut n_aud) = (0usize, 0usize);
    for msg in raw {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("user");
        let mut entry = Map::new();
        entry.insert("role".into(), Value::String(if role == "developer" { "system".into() } else { role.to_string() }));
        if let Some(Value::Array(tcs)) = msg.get("tool_calls")
            && !tcs.is_empty()
        {
            entry.insert("tool_calls".into(), Value::Array(normalize_tool_calls(tcs)));
        }
        for k in ["reasoning_content", "reasoning"] {
            if let Some(v) = msg.get(k) {
                entry.insert(k.into(), v.clone());
            }
        }
        for k in ["tool_call_id", "name"] {
            if let Some(v) = msg.get(k) {
                let truthy = match v {
                    Value::Null => false,
                    Value::String(s) => !s.is_empty(),
                    Value::Bool(b) => *b,
                    _ => true,
                };
                if truthy {
                    entry.insert(k.into(), v.clone());
                }
            }
        }
        match msg.get("content") {
            None | Some(Value::Null) => {
                entry.insert("content".into(), Value::String(String::new()));
            }
            Some(Value::String(s)) => {
                entry.insert("content".into(), Value::String(s.clone()));
            }
            Some(Value::Array(items)) => {
                let mut parts: Vec<Value> = Vec::new();
                let mut text_only: Vec<String> = Vec::new();
                let mut has_vision = false;
                let push_text = |parts: &mut Vec<Value>, text_only: &mut Vec<String>, t: String| {
                    parts.push(json!({"type": "text", "text": t.clone()}));
                    text_only.push(t);
                };
                for item in items {
                    let Some(obj) = item.as_object() else {
                        push_text(&mut parts, &mut text_only, py_str(item));
                        continue;
                    };
                    let itype = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
                    match itype {
                        "text" => push_text(&mut parts, &mut text_only, obj.get("text").map(py_str).unwrap_or_default()),
                        "image_url" | "image" => {
                            let url = match obj.get("image_url") {
                                Some(Value::Object(o)) => o.get("url").map(py_str).unwrap_or_default(),
                                Some(Value::String(s)) => s.clone(),
                                _ => obj.get("url").and_then(|u| u.as_str()).unwrap_or("").to_string(),
                            };
                            if let Some((mime, data)) = decode_data_url_with_mime(&url)
                                && !data.is_empty()
                            {
                                n_vis += 1;
                                media.push(crate::model::mm::MediaItem {
                                    kind: crate::model::mm::MediaKind::Image,
                                    source: crate::model::mm::MediaSource::Bytes { mime, data },
                                });
                                parts.push(json!({"type": "image"}));
                                has_vision = true;
                            } else if let Some(path) = extract_local_file_path(&url) {
                                n_vis += 1;
                                media.push(crate::model::mm::MediaItem {
                                    kind: crate::model::mm::MediaKind::Image,
                                    source: crate::model::mm::MediaSource::LocalPath { path },
                                });
                                parts.push(json!({"type": "image"}));
                                has_vision = true;
                            } else if url.starts_with("data:") {
                                push_text(&mut parts, &mut text_only, "[vision_image_decode_failed]".into());
                            } else {
                                push_text(&mut parts, &mut text_only, "[vision_image_attached]".into());
                            }
                        }
                        "video_url" | "video" | "input_video" => {
                            let url = match (obj.get("video_url"), obj.get("input_video")) {
                                (Some(Value::Object(o)), _) => o.get("url").map(py_str).unwrap_or_default(),
                                (Some(Value::String(s)), _) => s.clone(),
                                (_, Some(Value::Object(o))) => o
                                    .get("data")
                                    .filter(|d| d.as_str().is_some_and(|s| !s.is_empty()))
                                    .or_else(|| o.get("url"))
                                    .map(py_str)
                                    .unwrap_or_default(),
                                _ => obj.get("url").and_then(|u| u.as_str()).unwrap_or("").to_string(),
                            };
                            let source = if let Some((mime, data)) = decode_data_url_with_mime(&url)
                                && !data.is_empty()
                            {
                                Some(crate::model::mm::MediaSource::Bytes { mime, data })
                            } else if let Some(path) = extract_local_file_path(&url) {
                                Some(crate::model::mm::MediaSource::LocalPath { path })
                            } else if !url.is_empty() && !url.starts_with("http") {
                                base64::engine::general_purpose::STANDARD
                                    .decode(url.trim())
                                    .ok()
                                    .filter(|b| !b.is_empty())
                                    .map(|data| crate::model::mm::MediaSource::Bytes {
                                        mime: "video/mp4".into(),
                                        data,
                                    })
                            } else {
                                None
                            };
                            if let Some(src) = source {
                                n_vis += 1;
                                media.push(crate::model::mm::MediaItem {
                                    kind: crate::model::mm::MediaKind::Video,
                                    source: src,
                                });
                                parts.push(json!({"type": "video"}));
                                has_vision = true;
                            } else {
                                push_text(&mut parts, &mut text_only, "[video_decode_failed]".into());
                            }
                        }
                        "input_audio" | "audio" | "audio_url" => {
                            let aud = obj.get("input_audio").and_then(|a| a.as_object()).unwrap_or(obj);
                            let b64 = aud.get("data").map(py_str).unwrap_or_default();
                            let fmt = aud.get("format").map(py_str).filter(|s| !s.is_empty()).unwrap_or_else(|| "wav".into());
                            let url = aud
                                .get("url")
                                .map(py_str)
                                .filter(|s| !s.is_empty())
                                .unwrap_or_else(|| obj.get("audio_url").and_then(|a| a.get("url")).map(py_str).unwrap_or_default());
                            let source = if !b64.is_empty() {
                                base64::engine::general_purpose::STANDARD
                                    .decode(b64.trim())
                                    .ok()
                                    .filter(|b| !b.is_empty())
                                    .map(|data| crate::model::mm::MediaSource::Bytes {
                                        mime: format!("audio/{fmt}"),
                                        data,
                                    })
                            } else if let Some((mime, data)) = decode_data_url_with_mime(&url)
                                && !data.is_empty()
                            {
                                Some(crate::model::mm::MediaSource::Bytes { mime, data })
                            } else if let Some(path) = extract_local_file_path(&url) {
                                Some(crate::model::mm::MediaSource::LocalPath { path })
                            } else {
                                None
                            };
                            if let Some(src) = source {
                                n_aud += 1;
                                media.push(crate::model::mm::MediaItem {
                                    kind: crate::model::mm::MediaKind::Audio,
                                    source: src,
                                });
                            }
                            push_text(&mut parts, &mut text_only, AUDIO_MARKER.into());
                        }
                        _ => {}
                    }
                }
                entry.insert("content".into(), if has_vision { Value::Array(parts) } else { Value::String(text_only.join("\n")) });
            }
            Some(other) => {
                entry.insert("content".into(), Value::String(py_str(other)));
            }
        }
        msgs.push(Value::Object(entry));
    }
    ExtractedMessages { messages: msgs, media, vision_frames: n_vis, audio_chunks: n_aud }
}

pub(super) mod pyjson {

    use serde_json::Value;
    use std::fmt::Write;

    /// Python `repr(float)` (shortest round-trip digits, scientific when exp < -4 or exp >= 16).
    pub fn py_float_repr(x: f64) -> String {
        if x.is_nan() {
            return "nan".into();
        }
        if x.is_infinite() {
            return if x > 0.0 { "inf".into() } else { "-inf".into() };
        }
        if x == 0.0 {
            return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
        }
        let s = format!("{:e}", x.abs());
        let (mant, exp) = s.split_once('e').expect("exp format");
        let exp: i32 = exp.parse().expect("exponent");
        let digits: String = mant.chars().filter(|c| *c != '.').collect();
        let mut out = String::new();
        if x < 0.0 {
            out.push('-');
        }
        if !(-4..16).contains(&exp) {
            out.push_str(&digits[..1]);
            if digits.len() > 1 {
                out.push('.');
                out.push_str(&digits[1..]);
            }
            let _ = write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs());
        } else if exp >= 0 {
            let int_len = exp as usize + 1;
            if digits.len() <= int_len {
                out.push_str(&digits);
                out.extend(std::iter::repeat_n('0', int_len - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..int_len]);
                out.push('.');
                out.push_str(&digits[int_len..]);
            }
        } else {
            out.push_str("0.");
            out.extend(std::iter::repeat_n('0', (-exp - 1) as usize));
            out.push_str(&digits);
        }
        out
    }

    fn json_float(x: f64) -> String {
        if x.is_nan() {
            "NaN".into()
        } else if x.is_infinite() {
            if x > 0.0 { "Infinity".into() } else { "-Infinity".into() }
        } else {
            py_float_repr(x)
        }
    }

    fn number_str(n: &serde_json::Number) -> String {
        if let Some(i) = n.as_i64() {
            i.to_string()
        } else if let Some(u) = n.as_u64() {
            u.to_string()
        } else {
            json_float(n.as_f64().unwrap_or(f64::NAN))
        }
    }

    /// Python `json.dumps(s)` string literal encoding.
    pub fn write_json_str(out: &mut String, s: &str, ensure_ascii: bool) {
        out.push('"');
        for c in s.chars() {
            match c {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\u{08}' => out.push_str("\\b"),
                '\u{0c}' => out.push_str("\\f"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c if ensure_ascii && (c as u32) > 0x7e => {
                    let mut buf = [0u16; 2];
                    for u in c.encode_utf16(&mut buf) {
                        let _ = write!(out, "\\u{:04x}", u);
                    }
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn write_value(out: &mut String, v: &Value, ensure_ascii: bool, item_sep: &str, key_sep: &str) {
        match v {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => out.push_str(&number_str(n)),
            Value::String(s) => write_json_str(out, s, ensure_ascii),
            Value::Array(a) => {
                out.push('[');
                for (i, x) in a.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item_sep);
                    }
                    write_value(out, x, ensure_ascii, item_sep, key_sep);
                }
                out.push(']');
            }
            Value::Object(o) => {
                out.push('{');
                for (i, (k, x)) in o.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item_sep);
                    }
                    write_json_str(out, k, ensure_ascii);
                    out.push_str(key_sep);
                    write_value(out, x, ensure_ascii, item_sep, key_sep);
                }
                out.push('}');
            }
        }
    }

    /// `json.dumps(v, ensure_ascii=...)` with default separators (`", "`, `": "`).
    pub fn dumps(v: &Value, ensure_ascii: bool) -> String {
        let mut s = String::new();
        write_value(&mut s, v, ensure_ascii, ", ", ": ");
        s
    }

    /// Python `str(v)` for JSON-decoded scalars (`True`, `None`, float repr, raw strings).
    /// Containers fall back to Python's `repr`-style rendering.
    pub fn py_str(v: &Value) -> String {
        match v {
            Value::Null => "None".into(),
            Value::Bool(b) => {
                if *b {
                    "True".into()
                } else {
                    "False".into()
                }
            }
            Value::Number(n) => {
                if n.is_i64() || n.is_u64() {
                    number_str(n)
                } else {
                    py_float_repr(n.as_f64().unwrap_or(f64::NAN))
                }
            }
            Value::String(s) => s.clone(),
            other => py_repr(other),
        }
    }

    fn py_repr(v: &Value) -> String {
        match v {
            Value::String(s) => {
                let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
                let mut o = String::new();
                o.push(q);
                for c in s.chars() {
                    match c {
                        '\\' => o.push_str("\\\\"),
                        '\n' => o.push_str("\\n"),
                        '\r' => o.push_str("\\r"),
                        '\t' => o.push_str("\\t"),
                        c if c == q => {
                            o.push('\\');
                            o.push(c);
                        }
                        c => o.push(c),
                    }
                }
                o.push(q);
                o
            }
            Value::Array(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
            Value::Object(m) => format!(
                "{{{}}}",
                m.iter().map(|(k, x)| format!("{}: {}", py_repr(&Value::String(k.clone())), py_repr(x))).collect::<Vec<_>>().join(", ")
            ),
            other => py_str(other),
        }
    }

    /// Python `str.isspace()` character class (used by `strip()` / Jinja `trim`).
    #[inline]
    pub fn py_is_space(c: char) -> bool {
        c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
    }

    pub fn py_strip(s: &str) -> &str {
        s.trim_matches(py_is_space)
    }
}
