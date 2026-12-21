//! Native renderer for Qwen4's compatibility chat template.

use super::openai::pyjson::{dumps, py_str, py_strip};
use anyhow::{Result, bail};
use serde_json::{Value, json};
use std::fmt::Write;

const TOOLS_HEADER: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const TOOLS_FOOTER: &str = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

#[derive(Debug, Clone, Default)]
pub struct TemplateOptions {
    pub enable_thinking: Option<bool>,
    pub add_generation_prompt: bool,
    pub reasoning_effort: Option<String>,
    pub preserve_thinking: Option<bool>,
    pub add_vision_id: bool,
}

fn role(message: &Value) -> &str {
    message.get("role").and_then(Value::as_str).unwrap_or("")
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
    }
}

fn render_content(content: Option<&Value>, reasoning: bool) -> Result<String> {
    match content {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                if let Some(s) = part.as_str() {
                    out.push_str(s);
                    continue;
                }
                let kind = part.get("type").and_then(Value::as_str);
                match (reasoning, kind) {
                    (_, Some("text")) | (true, None) => {
                        if let Some(text) = part.get("text").filter(|v| truthy(v)) {
                            out.push_str(&py_str(text));
                        }
                    }
                    (true, _) => out.push_str(&dumps(part, false)),
                    (false, Some("image" | "image_url")) => out.push_str("<|vision_start|><|image_pad|><|vision_end|>"),
                    (false, Some("video" | "video_url")) => out.push_str("<|vision_start|><|video_pad|><|vision_end|>"),
                    (false, Some("audio" | "audio_url")) => out.push_str("<|audio_start|><|audio_pad|><|audio_end|>"),
                    _ => bail!("Unexpected content part type {}", kind.unwrap_or("None")),
                }
            }
            Ok(out)
        }
        Some(value) => Ok(dumps(value, false)),
    }
}

fn render_tools(out: &mut String, tools: &[Value]) -> Result<()> {
    out.push_str(TOOLS_HEADER);
    for tool in tools {
        if !tool.is_object() {
            bail!("Unexpected tool spec. Expected a function schema dict.");
        }
        if tool.get("type").and_then(Value::as_str) == Some("function") && tool.get("function").is_some() {
            out.push_str(&dumps(tool, false));
        } else {
            out.push_str(&dumps(&json!({"type":"function", "function":tool.get("function").unwrap_or(tool)}), false));
        }
        out.push('\n');
    }
    out.push_str(TOOLS_FOOTER);
    Ok(())
}

fn render_tool_calls(out: &mut String, calls: &[Value]) -> Result<()> {
    for call in calls {
        let func = call.get("function").filter(|v| v.is_object()).unwrap_or(call);
        let name = func.get("name").map(py_str).unwrap_or_default();
        writeln!(out, "<tool_call>\n<function={name}>")?;
        match func.get("arguments") {
            Some(Value::Object(args)) => {
                for (key, value) in args {
                    writeln!(out, "<parameter={key}>")?;
                    if let Some(s) = value.as_str() {
                        out.push_str(s);
                    } else {
                        out.push_str(&dumps(value, false));
                    }
                    out.push_str("\n</parameter>\n");
                }
            }
            Some(Value::String(s)) if py_strip(s).is_empty() => {}
            None | Some(Value::Null) => {}
            _ => bail!("Unexpected argument types. Expected dict."),
        }
        out.push_str("</function>\n</tool_call>");
    }
    Ok(())
}

fn is_text_only(message: &Value) -> bool {
    match message.get("content") {
        None | Some(Value::Null | Value::String(_)) => true,
        Some(Value::Array(parts)) => parts.iter().all(|part| part.is_string() || part.get("type").and_then(Value::as_str) == Some("text")),
        _ => false,
    }
}

fn ordered_messages(messages: &[Value]) -> Vec<&Value> {
    let mut ordered = Vec::with_capacity(messages.len());
    let mut call_ids = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let m = &messages[i];
        if role(m) == "assistant" {
            call_ids.clear();
            if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                call_ids.extend(calls.iter().filter_map(|call| call.get("id").filter(|v| !v.is_null()).map(py_str)));
            }
        }
        if role(m) != "tool" {
            ordered.push(m);
            i += 1;
            continue;
        }
        let start = i;
        while i < messages.len() && role(&messages[i]) == "tool" {
            i += 1;
        }
        let start_pos = ordered.len();
        ordered.extend(messages[start..i].iter());
        let position = |m: &Value| {
            let cid = m.get("tool_call_id").filter(|v| !v.is_null()).map(py_str)?;
            call_ids.iter().position(|id| *id == cid)
        };
        // Reorder only runs whose IDs are all known. Media order must agree with the processor.
        if ordered[start_pos..].iter().all(|m| is_text_only(m) && position(m).is_some()) {
            ordered[start_pos..].sort_by_key(|m| position(m));
        }
    }
    ordered
}

fn resolve_effort(opts: &TemplateOptions) -> Result<&str> {
    let effort = opts.reasoning_effort.as_deref();
    if let Some(e) = effort
        && !matches!(e, "xhigh" | "high" | "low" | "off")
    {
        bail!("Unexpected reasoning effort {e}. Supported efforts are xhigh, high, low and off.");
    }
    match (opts.enable_thinking, effort) {
        (Some(true), Some("off")) => bail!("Conflicting thinking settings: enable_thinking=true with reasoning_effort=off."),
        (Some(false), Some(e)) if e != "off" => bail!("Conflicting thinking settings: enable_thinking=false with reasoning_effort={e}."),
        (Some(false), _) => Ok("off"),
        (_, e) => Ok(e.unwrap_or("high")),
    }
}

/// Render the leading static system+tools prefix shared across agent turns (for radix anchor checkpointing).
pub fn render_system_prefix(messages: &[Value], tools: Option<&[Value]>, opts: &TemplateOptions) -> Result<String> {
    let effort = resolve_effort(opts)?;
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        out.push_str("\n\n");
        render_tools(&mut out, tools)?;
    }
    out.push_str("<|im_end|>\n");
    for message in ordered_messages(messages) {
        let r = role(message);
        if matches!(r, "system" | "developer") {
            let content = render_content(message.get("content"), false)?;
            writeln!(out, "<|im_start|>system\n{content}<|im_end|>")?;
        } else {
            break;
        }
    }
    Ok(out)
}

fn split_leading_think(content: &str) -> Option<(&str, &str)> {
    let after_open = content.trim_start().strip_prefix("<think>")?;
    let end = after_open.find("</think>")?;
    Some((&after_open[..end], &after_open[end + "</think>".len()..]))
}

pub fn render(messages: &[Value], tools: Option<&[Value]>, opts: &TemplateOptions) -> Result<String> {
    let effort = resolve_effort(opts)?;
    let mut out = format!("<|im_start|>system\nReasoning effort is set to {effort}.");
    if let Some(tools) = tools.filter(|t| !t.is_empty()) {
        out.push_str("\n\n");
        render_tools(&mut out, tools)?;
    }
    out.push_str("<|im_end|>\n");
    let messages = ordered_messages(messages);
    let last_user = if opts.preserve_thinking == Some(false) { messages.iter().rposition(|m| role(m) == "user") } else { None };
    for (i, message) in messages.into_iter().enumerate() {
        let r = role(message);
        let content = render_content(message.get("content"), false)?;
        match r {
            "system" | "developer" | "user" => {
                let r = if r == "developer" { "system" } else { r };
                writeln!(out, "<|im_start|>{r}\n{content}<|im_end|>")?;
            }
            "assistant" => {
                let explicit_reasoning =
                    render_content(message.get("reasoning_content").or_else(|| message.get("reasoning")), true)?;
                let strip_history_thinking = last_user.is_some_and(|last| i < last);
                // Guard against harnesses that send `<think>...</think>` inside `content` without
                // populating `reasoning_content`, avoiding `<think></think><think>...` double-wrapping.
                let (reasoning, body): (&str, &str) = if py_strip(&explicit_reasoning).is_empty() {
                    if let Some((embedded_reasoning, tail)) = split_leading_think(&content) {
                        if strip_history_thinking { ("", tail) } else { (embedded_reasoning, tail) }
                    } else {
                        ("", content.as_str())
                    }
                } else if strip_history_thinking {
                    ("", content.as_str())
                } else {
                    (explicit_reasoning.as_str(), content.as_str())
                };
                out.push_str("<|im_start|>assistant\n<think>");
                out.push_str(py_strip(reasoning));
                out.push_str("</think>");
                out.push_str(py_strip(body));
                if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
                    render_tool_calls(&mut out, calls)?;
                }
                out.push_str("<|im_end|>\n");
            }
            "tool" => writeln!(out, "<|im_start|>tool\n{content}\n<|im_end|>")?,
            _ => bail!("Unexpected message role {r}. Supported roles are system, developer, user, assistant and tool."),
        }
    }
    if opts.add_generation_prompt {
        out.push_str("<|im_start|>assistant\n<think>");
        if effort == "off" {
            out.push_str("</think>");
        }
    }
    Ok(out)
}
