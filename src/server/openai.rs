//! OpenAI compatibility: Qwen4 tool calls, reasoning deltas, request extras and timings.

use self::pyjson::{dumps, py_str, py_strip};
use crate::model::arch::{HUA35B_MAX_LOOPS, HaltMode, MAX_LOOPS_LIMIT, SpecMode};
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
        .map(|v| v.as_str().and_then(HaltMode::parse).ok_or_else(|| "halt_mode must be off, soft, early_exit, syndrome or auto".to_string()))
        .transpose()?;
    let spec_mode = get("spec_mode")
        .map(|v| v.as_str().and_then(SpecMode::parse).ok_or_else(|| "spec_mode must be off, mtp or loopmax".to_string()))
        .transpose()?;
    let tau = |key| get(key).map(|v| v.as_f64().map(|x| x as f32).filter(|x| x.is_finite())
        .ok_or_else(|| format!("{key} must be a finite number"))).transpose();
    Ok(ExtraBody { num_loops, halt_mode, spec_mode, tau_p1: tau("tau_p1")?, tau_p2: tau("tau_p2")?, loop_cd_omega: tau("loop_cd_omega")? })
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
        let val = serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.to_string()));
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
    buf: String,
    tool_buf: String,
    trim_newlines: bool,
    pub emitted_tool_calls: Vec<ToolCall>,
}

impl ThinkAndToolStreamParser {
    pub fn new(starts_in_think: bool) -> Self {
        Self { in_think: starts_in_think, ..Default::default() }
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

/// Result of `extract_multimodal_messages` at the text level (no vision/audio encoders natively).
pub struct ExtractedMessages {
    pub messages: Vec<Value>,
    pub vision_frames: usize,
    pub audio_chunks: usize,
}

fn decode_data_url(url: &str) -> Option<Vec<u8>> {
    let (_, b64) = url.strip_prefix("data:")?.split_once(',')?;
    base64::engine::general_purpose::STANDARD.decode(b64.trim()).ok()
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

/// Port of `extract_multimodal_messages` (media are validated/decoded but only their prompt
/// markers survive: the native daemon has no vision/audio towers, matching the Python engine
/// when `warp_vision`/`warp_audio_omni` fail to load).
pub fn extract_multimodal_messages(raw: &[Value]) -> ExtractedMessages {
    let mut msgs = Vec::with_capacity(raw.len());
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
                            if url.starts_with("data:") {
                                if decode_data_url(&url).is_some() {
                                    n_vis += 1;
                                    parts.push(json!({"type": "image"}));
                                    has_vision = true;
                                } else {
                                    push_text(&mut parts, &mut text_only, "[vision_image_decode_failed]".into());
                                }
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
                            let ok = if url.starts_with("data:") {
                                decode_data_url(&url).is_some_and(|b| !b.is_empty())
                            } else if !url.is_empty() && !url.starts_with("http") {
                                base64::engine::general_purpose::STANDARD.decode(url.trim()).is_ok_and(|b| !b.is_empty())
                            } else {
                                false
                            };
                            if ok {
                                n_vis += 1;
                                parts.push(json!({"type": "image"}));
                                has_vision = true;
                            } else {
                                push_text(&mut parts, &mut text_only, "[video_decode_failed]".into());
                            }
                        }
                        "input_audio" | "audio" | "audio_url" => {
                            let aud = obj.get("input_audio").and_then(|a| a.as_object()).unwrap_or(obj);
                            let b64 = aud.get("data").map(py_str).unwrap_or_default();
                            let url = aud
                                .get("url")
                                .map(py_str)
                                .filter(|s| !s.is_empty())
                                .unwrap_or_else(|| obj.get("audio_url").and_then(|a| a.get("url")).map(py_str).unwrap_or_default());
                            let decoded = if !b64.is_empty() {
                                base64::engine::general_purpose::STANDARD.decode(b64.trim()).ok()
                            } else if url.starts_with("data:") {
                                decode_data_url(&url)
                            } else {
                                None
                            };
                            if decoded.is_some_and(|b| !b.is_empty()) {
                                n_aud += 1;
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
    ExtractedMessages { messages: msgs, vision_frames: n_vis, audio_chunks: n_aud }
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
