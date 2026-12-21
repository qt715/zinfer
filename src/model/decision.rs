//! Clef-2 compatible Joint Schema Decision Sidecar (`JointSchemaHead` + Jev/SystemOne API).
//!
//! Shares the loaded Qwen4-35B-A3B (`Hua-35B`) backbone in `zinfer`: a single prefill pass
//! extracts `last_hidden [T, hidden_size]` (skipping `lm_head` and autoregressive decode), then
//! runs the ~109M-parameter (`209 MB` BF16) `JointSchemaHead` to emit calibrated logits for all
//! `noul`, `choice`, and `score` schema questions simultaneously (`POST /v1/systemone`).

use super::bundle::{Bundle, QuantKind};
use crate::cuda::runtime::{Cublas, DeviceBuffer, Stream};
use anyhow::{Context, Result, anyhow, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use tokenizers::Tokenizer;

pub const SYSTEM_PROMPT: &str = "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuestionType {
    Noul = 0,
    Choice = 1,
    Score = 2,
}

impl QuestionType {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "noul" => Ok(Self::Noul),
            "choice" => Ok(Self::Choice),
            "score" => Ok(Self::Score),
            other => bail!("unsupported question type {other:?}: expected noul, choice, or score"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Noul => "noul",
            Self::Choice => "choice",
            Self::Score => "score",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionHeadConfig {
    pub hidden_size: usize,
    pub width: usize,
    pub routing_layers: usize,
    pub layers: usize,
    pub heads: usize,
    pub feedforward: usize,
    #[serde(default)]
    pub dropout: f32,
}

#[derive(Debug, Clone)]
pub struct EncodedQuestion {
    pub question_id: String,
    pub question_type: QuestionType,
    pub question_span: (usize, usize),
    pub option_spans: Vec<(usize, usize)>,
    pub option_ids: Vec<String>,
    /// Original criteria order (for `choice`) or legend descriptions (for `score`).
    pub raw_criteria_keys: Vec<String>,
    pub raw_score_legend: Vec<Value>,
}

#[derive(Debug, Clone)]
pub struct EncodedRecord {
    pub input_ids: Vec<u32>,
    pub questions: Vec<EncodedQuestion>,
    pub model_name: String,
}

#[derive(Debug, Clone)]
pub struct DecisionOutput {
    pub answers: Map<String, Value>,
    pub input_tokens: usize,
    pub prefill_ms: f64,
    pub head_ms: f64,
}

/// Canonical JSON rendering matching Python `json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=True)`.
fn sort_json_keys(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, Value> = map.iter().map(|(k, val)| (k, sort_json_keys(val))).collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, val) in sorted {
                out.insert(k.clone(), val);
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_keys).collect()),
        other => other.clone(),
    }
}

pub fn render_value(v: &Value) -> String {
    if let Value::String(s) = v {
        return s.clone();
    }
    serde_json::to_string(&sort_json_keys(v)).unwrap_or_else(|_| v.to_string())
}

fn encode_piece(tok: &Tokenizer, text: &str) -> Result<Vec<u32>> {
    let enc = tok.encode(text, false).map_err(|e| anyhow!("tokenize decision piece: {e}"))?;
    Ok(enc.get_ids().to_vec())
}

/// Parse and tokenize a Jev/SystemOne `POST /v1/systemone` JSON body into exact Clef-2 spans.
pub fn encode_systemone_request(tok: &Tokenizer, body: &Value, max_length: usize) -> Result<EncodedRecord> {
    ensure!(max_length > 0, "max_length must be positive");
    let obj = body.as_object().ok_or_else(|| anyhow!("request body must be a JSON object"))?;
    let model_name = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| anyhow!("field `model` (string) is required"))?
        .to_string();
    let state_val = obj.get("state").ok_or_else(|| anyhow!("field `state` is required"))?;
    let questions_map = obj
        .get("questions")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| anyhow!("field `questions` must be a non-empty JSON object"))?;

    let mut schema_ids = encode_piece(tok, "\n\nSCHEMA FIELDS:\n")?;
    let mut questions = Vec::with_capacity(questions_map.len());

    for (q_idx, (q_id, q_val)) in questions_map.iter().enumerate() {
        let q_obj = q_val.as_object().ok_or_else(|| anyhow!("{q_id}: question must be an object"))?;
        let q_type_str = q_obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("{q_id}: missing `type`"))?;
        let q_type = QuestionType::parse(q_type_str)?;

        schema_ids.extend(encode_piece(
            tok,
            &format!("\nFIELD {}\nID: {q_id}\nTYPE: {}\nINSTRUCTION: ", q_idx + 1, q_type.as_str()),
        )?);
        let q_start = schema_ids.len();
        let instr_val = match q_obj.get("instructions") {
            Some(Value::String(s)) if !s.is_empty() => Value::String(s.clone()),
            Some(v) if !v.is_null() && v.as_str() != Some("") => v.clone(),
            _ => Value::String(q_id.clone()),
        };
        schema_ids.extend(encode_piece(tok, &render_value(&instr_val))?);
        let q_end = schema_ids.len();
        ensure!(q_end > q_start, "{q_id}: empty instruction span");
        schema_ids.extend(encode_piece(tok, "\nALLOWED OPTIONS:\n")?);

        let mut opts: Vec<(String, Value)> = Vec::new();
        let mut raw_criteria_keys: Vec<String> = Vec::new();
        let mut raw_score_legend: Vec<Value> = Vec::new();

        match q_type {
            QuestionType::Noul => {
                let mut t_desc = Value::String("The proposition is true or the answer is yes.".into());
                let mut f_desc = Value::String("The proposition is false or the answer is no.".into());
                if let Some(cmap) = q_obj.get("criteria").and_then(Value::as_object) {
                    if let Some(v) = cmap.get("true") {
                        t_desc = v.clone();
                    }
                    if let Some(v) = cmap.get("false") {
                        f_desc = v.clone();
                    }
                }
                opts.push(("true".into(), t_desc));
                opts.push(("false".into(), f_desc));
            }
            QuestionType::Choice => {
                let cmap = q_obj
                    .get("criteria")
                    .and_then(Value::as_object)
                    .filter(|m| !m.is_empty())
                    .ok_or_else(|| anyhow!("{q_id}: choice `criteria` must be a non-empty object"))?;
                raw_criteria_keys = cmap.keys().cloned().collect();
                let mut sorted: Vec<(String, Value)> = cmap.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                sorted.sort_by(|a, b| a.0.cmp(&b.0));
                opts = sorted;
            }
            QuestionType::Score => {
                let arr = q_obj
                    .get("criteria")
                    .and_then(Value::as_array)
                    .filter(|a| !a.is_empty())
                    .ok_or_else(|| anyhow!("{q_id}: score `criteria` must be a non-empty array"))?;
                raw_score_legend = arr.clone();
                for (i, v) in arr.iter().enumerate() {
                    opts.push((i.to_string(), v.clone()));
                }
            }
        }

        let mut option_spans = Vec::with_capacity(opts.len());
        let mut option_ids = Vec::with_capacity(opts.len());
        for (opt_idx, (opt_id, desc)) in opts.into_iter().enumerate() {
            schema_ids.extend(encode_piece(tok, &format!("OPTION {}: ", opt_idx + 1))?);
            let o_start = schema_ids.len();
            let mut sem = Map::new();
            sem.insert("option_id".into(), Value::String(opt_id.clone()));
            if !desc.is_null() {
                sem.insert("description".into(), desc);
            }
            schema_ids.extend(encode_piece(tok, &render_value(&Value::Object(sem)))?);
            let o_end = schema_ids.len();
            ensure!(o_end > o_start, "{q_id}/{opt_id}: empty option span");
            option_spans.push((o_start, o_end));
            option_ids.push(opt_id);
            schema_ids.extend(encode_piece(tok, "\n")?);
        }
        schema_ids.extend(encode_piece(tok, "END FIELD\n")?);

        questions.push(EncodedQuestion {
            question_id: q_id.clone(),
            question_type: q_type,
            question_span: (q_start, q_end),
            option_spans,
            option_ids,
            raw_criteria_keys,
            raw_score_legend,
        });
    }

    let prefix_ids = encode_piece(
        tok,
        &format!("<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n"),
    )?;
    let suffix_ids = encode_piece(
        tok,
        "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:",
    )?;
    let mut state_ids = encode_piece(tok, &render_value(state_val))?;

    let fixed_len = prefix_ids.len() + schema_ids.len() + suffix_ids.len();
    ensure!(
        fixed_len <= max_length,
        "schema requires {fixed_len} tokens before state; maximum is {max_length}"
    );
    let max_state = max_length - fixed_len;
    if state_ids.len() > max_state {
        state_ids.truncate(max_state);
    }

    let schema_offset = prefix_ids.len() + state_ids.len();
    for q in &mut questions {
        q.question_span = (q.question_span.0 + schema_offset, q.question_span.1 + schema_offset);
        for span in &mut q.option_spans {
            *span = (span.0 + schema_offset, span.1 + schema_offset);
        }
    }

    let mut input_ids = Vec::with_capacity(prefix_ids.len() + state_ids.len() + schema_ids.len() + suffix_ids.len());
    input_ids.extend_from_slice(&prefix_ids);
    input_ids.extend_from_slice(&state_ids);
    input_ids.extend_from_slice(&schema_ids);
    input_ids.extend_from_slice(&suffix_ids);

    Ok(EncodedRecord { input_ids, questions, model_name })
}

fn round4(x: f64) -> f64 {
    (x * 10_000.0).round() / 10_000.0
}

fn softmax_f32(logits: &[f32]) -> Vec<f64> {
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let exps: Vec<f64> = logits.iter().map(|&v| ((v as f64) - max_v).exp()).collect();
    let sum: f64 = exps.iter().sum::<f64>().max(1e-30);
    exps.into_iter().map(|e| e / sum).collect()
}

pub fn format_systemone_answers(encoded: &EncodedRecord, logits_per_q: &[Vec<f32>]) -> Map<String, Value> {
    let mut answers = Map::with_capacity(encoded.questions.len());
    for (q, logits) in encoded.questions.iter().zip(logits_per_q.iter()) {
        let probs_vec = softmax_f32(logits);
        let prob_map: HashMap<&str, f64> = q
            .option_ids
            .iter()
            .zip(probs_vec.iter())
            .map(|(id, &p)| (id.as_str(), p))
            .collect();

        let ans = match q.question_type {
            QuestionType::Noul => {
                let p_true = prob_map.get("true").copied().unwrap_or(0.0);
                json!({ "type": "noul", "noul": round4(p_true) })
            }
            QuestionType::Choice => {
                let keys = if q.raw_criteria_keys.is_empty() { &q.option_ids } else { &q.raw_criteria_keys };
                let mut best_k = keys[0].as_str();
                let mut best_p = -1.0f64;
                let mut p_obj = Map::with_capacity(keys.len());
                for k in keys {
                    let p = prob_map.get(k.as_str()).copied().unwrap_or(0.0);
                    if p > best_p {
                        best_p = p;
                        best_k = k.as_str();
                    }
                    p_obj.insert(k.clone(), json!(round4(p)));
                }
                json!({
                    "type": "choice",
                    "choice": best_k,
                    "confidence": round4(best_p.max(0.0)),
                    "probabilities": Value::Object(p_obj),
                })
            }
            QuestionType::Score => {
                let mut expected = 0.0f64;
                let mut max_p = 0.0f64;
                let mut legend = Map::with_capacity(q.raw_score_legend.len());
                let mut p_obj = Map::with_capacity(q.raw_score_legend.len());
                for (i, desc) in q.raw_score_legend.iter().enumerate() {
                    let key = i.to_string();
                    let p = prob_map.get(key.as_str()).copied().unwrap_or(0.0);
                    expected += (i as f64) * p;
                    if p > max_p {
                        max_p = p;
                    }
                    legend.insert(key.clone(), desc.clone());
                    p_obj.insert(key, json!(round4(p)));
                }
                json!({
                    "type": "score",
                    "score": round4(expected),
                    "confidence": round4(max_p),
                    "legend": Value::Object(legend),
                    "probabilities": Value::Object(p_obj),
                })
            }
        };
        answers.insert(q.question_id.clone(), ans);
    }
    answers
}

/// Translate an OpenAI Decisions (`POST /v1/decisions`) request body into a canonical
/// SystemOne request body plus the exact ordered list of question names.
///
/// Matches OMP's `openai-decisions` wire codec (`packages/ai/src/judgment/openai-decisions.ts`):
/// - `input`: string, JSON value, or OpenAI Responses message array with `input_text` parts
/// - `questions`: ordered array of `{ type: "predicate" | "choice" | "score", name, instructions, ... }`
pub fn translate_decisions_to_systemone(body: &Value, default_model: &str) -> Result<(Value, Vec<String>)> {
    let obj = body.as_object().ok_or_else(|| anyhow!("request body must be a JSON object"))?;
    let model_name = obj
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_model);

    let input_val = obj.get("input").ok_or_else(|| anyhow!("field `input` is required"))?;
    let state_val = match input_val {
        Value::Array(items) => {
            let mut parts: Vec<String> = Vec::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    parts.push(s.to_string());
                } else if let Some(m) = item.as_object() {
                    if let Some(c) = m.get("content") {
                        if let Some(s) = c.as_str() {
                            parts.push(s.to_string());
                        } else if let Some(carr) = c.as_array() {
                            for part in carr {
                                let pobj = part.as_object().ok_or_else(|| anyhow!("input content part must be an object"))?;
                                let ptype = pobj.get("type").and_then(Value::as_str).unwrap_or("");
                                match ptype {
                                    "input_text" | "text" => {
                                        if let Some(t) = pobj.get("text").and_then(Value::as_str) {
                                            parts.push(t.to_string());
                                        }
                                    }
                                    "input_image" | "image_url" => {
                                        bail!("image inputs are not yet supported on /v1/decisions text trunk");
                                    }
                                    other => bail!("unsupported input content part type {other:?}"),
                                }
                            }
                        }
                    } else if let Some(t) = m.get("text").and_then(Value::as_str) {
                        parts.push(t.to_string());
                    }
                }
            }
            ensure!(!parts.is_empty(), "field `input` array contained no text parts");
            Value::String(parts.join("\n"))
        }
        other => other.clone(),
    };

    let q_arr = obj
        .get("questions")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| anyhow!("field `questions` must be a non-empty JSON array"))?;

    let mut sys_questions = Map::with_capacity(q_arr.len());
    let mut order = Vec::with_capacity(q_arr.len());

    for (idx, q_val) in q_arr.iter().enumerate() {
        let q_obj = q_val.as_object().ok_or_else(|| anyhow!("questions[{idx}] must be an object"))?;
        let name = q_obj
            .get("name")
            .or_else(|| q_obj.get("id"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| anyhow!("questions[{idx}]: missing non-empty `name`"))?
            .to_string();
        ensure!(!sys_questions.contains_key(&name), "duplicate question name {name:?}");

        let q_type = q_obj
            .get("type")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("{name}: missing `type`"))?;
        let instructions = q_obj
            .get("instructions")
            .cloned()
            .unwrap_or_else(|| Value::String(name.clone()));

        let sys_q = match q_type {
            "predicate" | "yes_no" | "noul" => {
                let mut m = Map::new();
                m.insert("type".into(), Value::String("noul".into()));
                m.insert("instructions".into(), instructions);
                if let Some(c) = q_obj.get("criteria") {
                    m.insert("criteria".into(), c.clone());
                }
                Value::Object(m)
            }
            "choice" => {
                let choices = q_obj
                    .get("choices")
                    .and_then(Value::as_array)
                    .filter(|a| !a.is_empty())
                    .ok_or_else(|| anyhow!("{name}: choice `choices` must be a non-empty array"))?;
                let mut criteria = Map::with_capacity(choices.len());
                for (ci, c) in choices.iter().enumerate() {
                    if let Some(s) = c.as_str() {
                        criteria.insert(s.to_string(), Value::Null);
                    } else if let Some(co) = c.as_object() {
                        let val = co
                            .get("value")
                            .and_then(|v| v.as_str().map(str::to_string).or_else(|| Some(v.to_string())))
                            .filter(|s| !s.is_empty())
                            .ok_or_else(|| anyhow!("{name}: choices[{ci}] missing `value`"))?;
                        let desc = co.get("description").cloned().unwrap_or(Value::Null);
                        criteria.insert(val, desc);
                    } else {
                        bail!("{name}: choices[{ci}] must be a string or object");
                    }
                }
                json!({
                    "type": "choice",
                    "instructions": instructions,
                    "criteria": Value::Object(criteria),
                })
            }
            "score" => {
                let levels = q_obj
                    .get("levels")
                    .or_else(|| q_obj.get("criteria"))
                    .and_then(Value::as_array)
                    .filter(|a| !a.is_empty())
                    .ok_or_else(|| anyhow!("{name}: score `levels` must be a non-empty array"))?;
                let mut criteria = Vec::with_capacity(levels.len());
                for (li, lv) in levels.iter().enumerate() {
                    if let Some(s) = lv.as_str() {
                        criteria.push(Value::String(s.to_string()));
                    } else if let Some(lo) = lv.as_object() {
                        let label = lo
                            .get("label")
                            .or_else(|| lo.get("description"))
                            .cloned()
                            .ok_or_else(|| anyhow!("{name}: levels[{li}] missing `label`"))?;
                        criteria.push(label);
                    } else {
                        bail!("{name}: levels[{li}] must be a string or object");
                    }
                }
                json!({
                    "type": "score",
                    "instructions": instructions,
                    "criteria": Value::Array(criteria),
                })
            }
            other => bail!("{name}: unsupported decisions question type {other:?}: expected predicate, choice, or score"),
        };

        sys_questions.insert(name.clone(), sys_q);
        order.push(name);
    }

    Ok((
        json!({
            "model": model_name,
            "state": state_val,
            "questions": Value::Object(sys_questions),
        }),
        order,
    ))
}

/// Format canonical SystemOne answers as an OpenAI Decisions `answers` array in request order.
pub fn format_decisions_answers(question_order: &[String], sys_answers: &Map<String, Value>) -> Vec<Value> {
    let mut out = Vec::with_capacity(question_order.len());
    for name in question_order {
        let Some(ans) = sys_answers.get(name).and_then(Value::as_object) else {
            continue;
        };
        let qtype = ans.get("type").and_then(Value::as_str).unwrap_or("");
        match qtype {
            "noul" => {
                let p = ans.get("noul").and_then(Value::as_f64).unwrap_or(0.0);
                out.push(json!({
                    "type": "predicate",
                    "name": name,
                    "probability": p,
                }));
            }
            "choice" => {
                let choice = ans.get("choice").and_then(Value::as_str).unwrap_or("");
                let conf = ans.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
                let probs: Vec<Value> = ans
                    .get("probabilities")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.iter()
                            .map(|(k, v)| json!({ "value": k, "probability": v.as_f64().unwrap_or(0.0) }))
                            .collect()
                    })
                    .unwrap_or_default();
                out.push(json!({
                    "type": "choice",
                    "name": name,
                    "choice": choice,
                    "confidence": conf,
                    "probabilities": probs,
                }));
            }
            "score" => {
                let score = ans.get("score").and_then(Value::as_f64).unwrap_or(0.0);
                let conf = ans.get("confidence").and_then(Value::as_f64).unwrap_or(0.0);
                let mut entries: Vec<(usize, f64)> = ans
                    .get("probabilities")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.iter()
                            .filter_map(|(k, v)| Some((k.parse::<usize>().ok()?, v.as_f64()?)))
                            .collect()
                    })
                    .unwrap_or_default();
                entries.sort_by_key(|(idx, _)| *idx);
                let probs: Vec<Value> = entries
                    .into_iter()
                    .map(|(idx, p)| json!({ "value": idx, "probability": p }))
                    .collect();
                out.push(json!({
                    "type": "score",
                    "name": name,
                    "score": score,
                    "confidence": conf,
                    "probabilities": probs,
                }));
            }
            _ => {}
        }
    }
    out
}
// ----------------------------------------------------------------------------------------------
// Zero-VRAM mmap row lookup for lm_head (`output_embedding_weight[token_ids]`)
// ----------------------------------------------------------------------------------------------

pub struct LmHeadTable {
    bundle: Bundle,
}

impl LmHeadTable {
    pub fn open(bundle_dir: &Path) -> Result<Self> {
        let bundle = Bundle::open(bundle_dir)?;
        let _ = bundle.linear("lm_head")?;
        Ok(Self { bundle })
    }

    /// Dequantize/read a single row `tok_id` (`[hidden_size]` f32) directly from the mmap'd bundle.
    pub fn row(&self, tok_id: u32) -> Result<Vec<f32>> {
        let view = self.bundle.linear("lm_head")?;
        let r = tok_id as usize;
        ensure!(r < view.n, "lm_head row {r} out of range (vocab={})", view.n);
        let k = view.k;
        let mut out = vec![0.0f32; k];
        match view.kind {
            QuantKind::BF16 => {
                let off = r * k * 2;
                let bytes = &view.data[off..off + k * 2];
                for (i, chunk) in bytes.chunks_exact(2).enumerate() {
                    out[i] = bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32();
                }
            }
            QuantKind::F32 => {
                let off = r * k * 4;
                let bytes = &view.data[off..off + k * 4];
                for (i, chunk) in bytes.chunks_exact(4).enumerate() {
                    out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
            QuantKind::W4G128 => {
                let scales = view.scales.ok_or_else(|| anyhow!("lm_head W4G128 missing scales"))?;
                let groups = k / 128;
                let q_off = r * (k / 2);
                let s_off = r * groups * 2;
                let q_row = &view.data[q_off..q_off + k / 2];
                let s_row = &scales[s_off..s_off + groups * 2];
                for g in 0..groups {
                    let sc = f16::from_le_bytes([s_row[g * 2], s_row[g * 2 + 1]]).to_f32();
                    let q_base = g * 64;
                    let o_base = g * 128;
                    for j in 0..64 {
                        let byte = q_row[q_base + j];
                        let lo = (byte & 0x0F) as i32 - 8;
                        let hi = ((byte >> 4) & 0x0F) as i32 - 8;
                        out[o_base + 2 * j] = (lo as f32) * sc;
                        out[o_base + 2 * j + 1] = (hi as f32) * sc;
                    }
                }
            }
            QuantKind::Nvfp4G16 => {
                const E2M1: [f32; 16] = [
                    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
                ];
                let scales = view.scales.ok_or_else(|| anyhow!("lm_head NVFP4 missing scales"))?;
                let s2 = view
                    .scale2
                    .and_then(|b| b.get(0..4))
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .unwrap_or(1.0);
                let groups = k / 16;
                let q_row = &view.data[r * (k / 2)..(r + 1) * (k / 2)];
                let s_row = &scales[r * groups..(r + 1) * groups];
                for g in 0..groups {
                    let gs = super::ple::fp8_e4m3_to_f32(s_row[g]) * s2;
                    for j in 0..8 {
                        let byte = q_row[g * 8 + j];
                        out[g * 16 + 2 * j] = E2M1[(byte & 0x0F) as usize] * gs;
                        out[g * 16 + 2 * j + 1] = E2M1[((byte >> 4) & 0x0F) as usize] * gs;
                    }
                }
            }
            other => bail!("unsupported lm_head quant kind for decision lexical lookup: {other:?}"),
        }
        Ok(out)
    }
}

// ----------------------------------------------------------------------------------------------
// JointSchemaHead weights + CPU / GPU-cuBLAS forward
// ----------------------------------------------------------------------------------------------

enum MatStorage {
    Cpu(Vec<f32>),
    GpuBf16(DeviceBuffer),
}

struct Linear {
    w: MatStorage,
    bias: Option<Vec<f32>>,
    out_dim: usize,
    in_dim: usize,
}

struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

struct MultiheadAttn {
    in_proj_w: MatStorage, // [3*d, d]
    in_proj_b: Vec<f32>,   // [3*d]
    out_proj: Linear,      // [d, d]
    width: usize,
    heads: usize,
}

struct EvidenceLayer {
    query_norm: LayerNorm,
    memory_norm: LayerNorm,
    attn: MultiheadAttn,
    ff_norm: LayerNorm,
    ff0: Linear,
    ff3: Linear,
}

struct DecoderLayer {
    norm1: LayerNorm,
    self_attn: MultiheadAttn,
    norm2: LayerNorm,
    cross_attn: MultiheadAttn,
    norm3: LayerNorm,
    linear1: Linear,
    linear2: Linear,
}

struct GpuScratch {
    x_bf16: DeviceBuffer,
    y_f32: DeviceBuffer,
}

impl GpuScratch {
    fn new() -> Self {
        Self {
            x_bf16: DeviceBuffer::alloc(0).expect("zero alloc"),
            y_f32: DeviceBuffer::alloc(0).expect("zero alloc"),
        }
    }

    fn ensure_x(&mut self, elems: usize) -> Result<()> {
        let bytes = elems * 2;
        if self.x_bf16.bytes() < bytes {
            self.x_bf16 = DeviceBuffer::alloc(bytes)?;
        }
        Ok(())
    }

    fn ensure_y(&mut self, elems: usize) -> Result<()> {
        let bytes = elems * 4;
        if self.y_f32.bytes() < bytes {
            self.y_f32 = DeviceBuffer::alloc(bytes)?;
        }
        Ok(())
    }
}

pub struct DecisionHead {
    pub cfg: DecisionHeadConfig,
    pub path: PathBuf,
    hidden_norm: LayerNorm,
    memory_proj: Linear,
    question_proj: Linear,
    option_question_proj: Linear,
    global_proj: Linear,
    option_context_proj: Linear,
    option_lexical_proj: Linear,
    type_embedding: Vec<f32>, // [3, width]
    evidence_layers: Vec<EvidenceLayer>,
    option_summary_norm: LayerNorm,
    layers: Vec<DecoderLayer>,
    field_norm: LayerNorm,
    option_norm: LayerNorm,
    residual_0: Linear,
    residual_3: Linear,
    prior_logit_scale: f32,
    joint_logit_scale: f32,
    residual_gate: f32,
    scratch: GpuScratch,
}

fn resolve_head_paths(path: &Path) -> Result<(PathBuf, PathBuf)> {
    if path.is_dir() {
        let w = path.join("joint_head.safetensors");
        let c = path.join("joint_head_config.json");
        ensure!(w.is_file(), "missing {}", w.display());
        ensure!(c.is_file(), "missing {}", c.display());
        Ok((w, c))
    } else {
        ensure!(path.is_file(), "decision sidecar not found: {}", path.display());
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let c = parent.join("joint_head_config.json");
        ensure!(c.is_file(), "missing {}", c.display());
        Ok((path.to_path_buf(), c))
    }
}

fn decode_f32(st: &SafeTensors<'_>, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
    let t = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    ensure!(t.shape() == expected_shape, "{name}: shape {:?} != expected {:?}", t.shape(), expected_shape);
    let data = t.data();
    match t.dtype() {
        Dtype::BF16 => Ok(data.chunks_exact(2).map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32()).collect()),
        Dtype::F16 => Ok(data.chunks_exact(2).map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32()).collect()),
        Dtype::F32 => Ok(data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()),
        d => bail!("{name}: unsupported dtype {d:?}"),
    }
}

fn load_mat(st: &SafeTensors<'_>, name: &str, out_dim: usize, in_dim: usize, gpu: bool) -> Result<MatStorage> {
    let t = st.tensor(name).with_context(|| format!("missing tensor {name}"))?;
    ensure!(t.shape() == [out_dim, in_dim], "{name}: shape {:?} != [{out_dim}, {in_dim}]", t.shape());
    if gpu {
        match t.dtype() {
            Dtype::BF16 => Ok(MatStorage::GpuBf16(DeviceBuffer::from_slice(t.data())?)),
            Dtype::F32 => {
                let b: Vec<u16> = t
                    .data()
                    .chunks_exact(4)
                    .map(|c| bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_bits())
                    .collect();
                Ok(MatStorage::GpuBf16(DeviceBuffer::from_slice(&b)?))
            }
            Dtype::F16 => {
                let b: Vec<u16> = t
                    .data()
                    .chunks_exact(2)
                    .map(|c| bf16::from_f32(f16::from_le_bytes([c[0], c[1]]).to_f32()).to_bits())
                    .collect();
                Ok(MatStorage::GpuBf16(DeviceBuffer::from_slice(&b)?))
            }
            d => bail!("{name}: unsupported dtype {d:?}"),
        }
    } else {
        Ok(MatStorage::Cpu(decode_f32(st, name, &[out_dim, in_dim])?))
    }
}

fn load_ln(st: &SafeTensors<'_>, prefix: &str, dim: usize) -> Result<LayerNorm> {
    Ok(LayerNorm {
        w: decode_f32(st, &format!("{prefix}.weight"), &[dim])?,
        b: decode_f32(st, &format!("{prefix}.bias"), &[dim])?,
    })
}

fn load_linear(st: &SafeTensors<'_>, prefix: &str, out_dim: usize, in_dim: usize, has_bias: bool, gpu: bool) -> Result<Linear> {
    let w = load_mat(st, &format!("{prefix}.weight"), out_dim, in_dim, gpu)?;
    let bias = if has_bias { Some(decode_f32(st, &format!("{prefix}.bias"), &[out_dim])?) } else { None };
    Ok(Linear { w, bias, out_dim, in_dim })
}

fn load_mha(st: &SafeTensors<'_>, prefix: &str, width: usize, heads: usize, gpu: bool) -> Result<MultiheadAttn> {
    Ok(MultiheadAttn {
        in_proj_w: load_mat(st, &format!("{prefix}.in_proj_weight"), 3 * width, width, gpu)?,
        in_proj_b: decode_f32(st, &format!("{prefix}.in_proj_bias"), &[3 * width])?,
        out_proj: load_linear(st, &format!("{prefix}.out_proj"), width, width, true, gpu)?,
        width,
        heads,
    })
}

impl DecisionHead {
    pub fn load(path: &Path, gpu: bool) -> Result<Self> {
        let (weights_path, cfg_path) = resolve_head_paths(path)?;
        let cfg: DecisionHeadConfig = serde_json::from_str(&fs::read_to_string(&cfg_path)?)
            .with_context(|| format!("parse {}", cfg_path.display()))?;
        ensure!(cfg.width.is_multiple_of(cfg.heads), "width {} not divisible by heads {}", cfg.width, cfg.heads);

        let file = File::open(&weights_path).with_context(|| format!("open {}", weights_path.display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)?;

        let d = cfg.hidden_size;
        let w = cfg.width;
        let ff = cfg.feedforward;

        let mut evidence_layers = Vec::with_capacity(cfg.routing_layers);
        for i in 0..cfg.routing_layers {
            let p = format!("evidence_layers.{i}");
            evidence_layers.push(EvidenceLayer {
                query_norm: load_ln(&st, &format!("{p}.query_norm"), w)?,
                memory_norm: load_ln(&st, &format!("{p}.memory_norm"), w)?,
                attn: load_mha(&st, &format!("{p}.attention"), w, cfg.heads, gpu)?,
                ff_norm: load_ln(&st, &format!("{p}.feedforward_norm"), w)?,
                ff0: load_linear(&st, &format!("{p}.feedforward.0"), ff, w, true, gpu)?,
                ff3: load_linear(&st, &format!("{p}.feedforward.3"), w, ff, true, gpu)?,
            });
        }

        let mut layers = Vec::with_capacity(cfg.layers);
        for i in 0..cfg.layers {
            let p = format!("layers.{i}");
            layers.push(DecoderLayer {
                norm1: load_ln(&st, &format!("{p}.norm1"), w)?,
                self_attn: load_mha(&st, &format!("{p}.self_attn"), w, cfg.heads, gpu)?,
                norm2: load_ln(&st, &format!("{p}.norm2"), w)?,
                cross_attn: load_mha(&st, &format!("{p}.multihead_attn"), w, cfg.heads, gpu)?,
                norm3: load_ln(&st, &format!("{p}.norm3"), w)?,
                linear1: load_linear(&st, &format!("{p}.linear1"), ff, w, true, gpu)?,
                linear2: load_linear(&st, &format!("{p}.linear2"), w, ff, true, gpu)?,
            });
        }

        Ok(Self {
            hidden_norm: load_ln(&st, "hidden_norm", d)?,
            memory_proj: load_linear(&st, "memory_projection", w, d, false, gpu)?,
            question_proj: load_linear(&st, "question_projection", w, d, false, gpu)?,
            option_question_proj: load_linear(&st, "option_question_projection", w, d, false, gpu)?,
            global_proj: load_linear(&st, "global_projection", w, d, false, gpu)?,
            option_context_proj: load_linear(&st, "option_context_projection", w, d, false, gpu)?,
            option_lexical_proj: load_linear(&st, "option_lexical_projection", w, d, false, gpu)?,
            type_embedding: decode_f32(&st, "type_embedding.weight", &[3, w])?,
            evidence_layers,
            option_summary_norm: load_ln(&st, "option_summary_norm", w)?,
            layers,
            field_norm: load_ln(&st, "field_norm", w)?,
            option_norm: load_ln(&st, "option_norm", w)?,
            residual_0: load_linear(&st, "residual_scorer.0", w, w * 4, true, gpu)?,
            residual_3: load_linear(&st, "residual_scorer.3", 1, w, true, gpu)?,
            prior_logit_scale: decode_f32(&st, "prior_logit_scale", &[])?[0],
            joint_logit_scale: decode_f32(&st, "joint_logit_scale", &[])?[0],
            residual_gate: decode_f32(&st, "residual_gate", &[])?[0],
            cfg,
            path: weights_path,
            scratch: GpuScratch::new(),
        })
    }

    fn matmul_slice(
        scratch: &mut GpuScratch,
        x: &[f32],
        rows: usize,
        in_dim: usize,
        w: &MatStorage,
        row_offset: usize,
        out_dim: usize,
        bias: Option<&[f32]>,
        gpu_ctx: Option<(&Stream, &Cublas)>,
    ) -> Result<Vec<f32>> {
        ensure!(x.len() == rows * in_dim, "matmul x len {} != {}*{}", x.len(), rows, in_dim);
        let mut y = vec![0.0f32; rows * out_dim];
        match w {
            MatStorage::Cpu(wf) => {
                let w_base = row_offset * in_dim;
                for m in 0..rows {
                    let xr = &x[m * in_dim..(m + 1) * in_dim];
                    let yr = &mut y[m * out_dim..(m + 1) * out_dim];
                    for n in 0..out_dim {
                        let wr = &wf[w_base + n * in_dim..w_base + (n + 1) * in_dim];
                        let mut acc = 0.0f32;
                        for k in 0..in_dim {
                            acc += xr[k] * wr[k];
                        }
                        yr[n] = acc;
                    }
                }
            }
            MatStorage::GpuBf16(w_buf) => {
                let (stream, blas) = gpu_ctx.ok_or_else(|| anyhow!("GPU DecisionHead requires CUDA stream & cuBLAS"))?;
                scratch.ensure_x(rows * in_dim)?;
                scratch.ensure_y(rows * out_dim)?;
                let x_bf16: Vec<u16> = x.iter().map(|&v| bf16::from_f32(v).to_bits()).collect();
                scratch.x_bf16.copy_from_host_sync(0, &x_bf16)?;
                let w_ptr = unsafe { (w_buf.as_ptr() as *const u16).add(row_offset * in_dim) };
                blas.gemm_bf16_f32_nt(
                    rows,
                    out_dim,
                    in_dim,
                    scratch.x_bf16.as_ptr() as *const u16,
                    in_dim,
                    w_ptr,
                    in_dim,
                    scratch.y_f32.as_ptr() as *mut f32,
                    out_dim,
                    0.0,
                )?;
                stream.synchronize()?;
                scratch.y_f32.copy_to_host_sync(0, &mut y)?;
            }
        }
        if let Some(b) = bias {
            for m in 0..rows {
                let yr = &mut y[m * out_dim..(m + 1) * out_dim];
                for n in 0..out_dim {
                    yr[n] += b[n];
                }
            }
        }
        Ok(y)
    }

    fn linear(scratch: &mut GpuScratch, x: &[f32], rows: usize, lin: &Linear, gpu_ctx: Option<(&Stream, &Cublas)>) -> Result<Vec<f32>> {
        Self::matmul_slice(scratch, x, rows, lin.in_dim, &lin.w, 0, lin.out_dim, lin.bias.as_deref(), gpu_ctx)
    }

    fn run_mha(
        scratch: &mut GpuScratch,
        q_in: &[f32],
        nq: usize,
        kv_in: &[f32],
        nkv: usize,
        mha: &MultiheadAttn,
        gpu_ctx: Option<(&Stream, &Cublas)>,
    ) -> Result<Vec<f32>> {
        let w = mha.width;
        let h = mha.heads;
        let hd = w / h;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let (q_proj, k_proj, v_proj) = if std::ptr::eq(q_in.as_ptr(), kv_in.as_ptr()) && nq == nkv {
            let qkv = Self::matmul_slice(scratch, q_in, nq, w, &mha.in_proj_w, 0, 3 * w, Some(&mha.in_proj_b), gpu_ctx)?;
            let mut q = vec![0.0f32; nq * w];
            let mut k = vec![0.0f32; nq * w];
            let mut v = vec![0.0f32; nq * w];
            for i in 0..nq {
                let row = &qkv[i * 3 * w..(i + 1) * 3 * w];
                q[i * w..(i + 1) * w].copy_from_slice(&row[0..w]);
                k[i * w..(i + 1) * w].copy_from_slice(&row[w..2 * w]);
                v[i * w..(i + 1) * w].copy_from_slice(&row[2 * w..3 * w]);
            }
            (q, k, v)
        } else {
            let q = Self::matmul_slice(scratch, q_in, nq, w, &mha.in_proj_w, 0, w, Some(&mha.in_proj_b[0..w]), gpu_ctx)?;
            let kv = Self::matmul_slice(scratch, kv_in, nkv, w, &mha.in_proj_w, w, 2 * w, Some(&mha.in_proj_b[w..3 * w]), gpu_ctx)?;
            let mut k = vec![0.0f32; nkv * w];
            let mut v = vec![0.0f32; nkv * w];
            for i in 0..nkv {
                let row = &kv[i * 2 * w..(i + 1) * 2 * w];
                k[i * w..(i + 1) * w].copy_from_slice(&row[0..w]);
                v[i * w..(i + 1) * w].copy_from_slice(&row[w..2 * w]);
            }
            (q, k, v)
        };

        let mut ctx = vec![0.0f32; nq * w];
        let mut scores = vec![0.0f32; nkv];
        for hi in 0..h {
            let h_off = hi * hd;
            for qi in 0..nq {
                let qr = &q_proj[qi * w + h_off..qi * w + h_off + hd];
                let mut max_s = f32::NEG_INFINITY;
                for ki in 0..nkv {
                    let kr = &k_proj[ki * w + h_off..ki * w + h_off + hd];
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += qr[d] * kr[d];
                    }
                    let s = dot * scale;
                    scores[ki] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    sum += *s;
                }
                let inv_sum = 1.0f32 / sum.max(1e-30);
                let out_r = &mut ctx[qi * w + h_off..qi * w + h_off + hd];
                for ki in 0..nkv {
                    let p = scores[ki] * inv_sum;
                    let vr = &v_proj[ki * w + h_off..ki * w + h_off + hd];
                    for d in 0..hd {
                        out_r[d] += p * vr[d];
                    }
                }
            }
        }
        Self::linear(scratch, &ctx, nq, &mha.out_proj, gpu_ctx)
    }

    /// Run `JointSchemaHead` on `hidden_states [seq_len, hidden_size]` and per-option lexical rows.
    /// `lexical_lookup(tok_id)` returns `[hidden_size]` f32 from `output_embedding_weight`.
    pub fn forward<F>(
        &mut self,
        hidden_states: &[f32],
        encoded: &EncodedRecord,
        mut lexical_lookup: F,
        gpu_ctx: Option<(&Stream, &Cublas)>,
    ) -> Result<Vec<Vec<f32>>>
    where
        F: FnMut(u32) -> Result<Vec<f32>>,
    {
        let seq_len = encoded.input_ids.len();
        let d = self.cfg.hidden_size;
        let w = self.cfg.width;
        ensure!(hidden_states.len() == seq_len * d, "hidden_states len {} != {seq_len}*{d}", hidden_states.len());
        ensure!(seq_len > 0 && !encoded.questions.is_empty(), "empty decision record");

        // 1. LayerNorm(hidden_states)
        let norm_h = apply_layernorm(hidden_states, seq_len, d, &self.hidden_norm);
        // 2. memory = memory_projection(norm_h) [seq_len, width]
        let memory = Self::linear(&mut self.scratch, &norm_h, seq_len, &self.memory_proj, gpu_ctx)?;
        let global_vec = &norm_h[(seq_len - 1) * d..seq_len * d];

        // 3. Mean-pool question spans & option spans + option lexical embeddings
        let n_q = encoded.questions.len();
        let mut q_vecs = vec![0.0f32; n_q * d];
        let mut opt_ctx_all: Vec<f32> = Vec::new();
        let mut opt_lex_all: Vec<f32> = Vec::new();
        let mut opt_q_idx: Vec<usize> = Vec::new();
        let mut opt_counts: Vec<usize> = Vec::with_capacity(n_q);
        let mut lex_cache: HashMap<u32, Vec<f32>> = HashMap::new();

        for (qi, q) in encoded.questions.iter().enumerate() {
            mean_span_into(&norm_h, d, q.question_span, &mut q_vecs[qi * d..(qi + 1) * d]);
            opt_counts.push(q.option_spans.len());
            for &(s, e) in &q.option_spans {
                let mut c = vec![0.0f32; d];
                mean_span_into(&norm_h, d, (s, e), &mut c);
                opt_ctx_all.extend_from_slice(&c);

                let mut lex = vec![0.0f32; d];
                let n_tok = (e - s).max(1) as f32;
                for &tid in &encoded.input_ids[s..e] {
                    let row = if let Some(cached) = lex_cache.get(&tid) {
                        cached
                    } else {
                        let fetched = lexical_lookup(tid)?;
                        ensure!(fetched.len() == d, "lexical row len {} != {d}", fetched.len());
                        lex_cache.insert(tid, fetched);
                        &lex_cache[&tid]
                    };
                    for j in 0..d {
                        lex[j] += row[j];
                    }
                }
                for v in &mut lex {
                    *v /= n_tok;
                }
                opt_lex_all.extend_from_slice(&lex);
                opt_q_idx.push(qi);
            }
        }
        let n_opt: usize = opt_counts.iter().sum();

        // 4. Initial option queries
        let p_ctx = Self::linear(&mut self.scratch, &opt_ctx_all, n_opt, &self.option_context_proj, gpu_ctx)?;
        let p_lex = Self::linear(&mut self.scratch, &opt_lex_all, n_opt, &self.option_lexical_proj, gpu_ctx)?;
        let p_oq = Self::linear(&mut self.scratch, &q_vecs, n_q, &self.option_question_proj, gpu_ctx)?;
        let mut routed_opts = vec![0.0f32; n_opt * w];
        for oi in 0..n_opt {
            let qi = opt_q_idx[oi];
            for j in 0..w {
                routed_opts[oi * w + j] = p_ctx[oi * w + j] + p_lex[oi * w + j] + p_oq[qi * w + j];
            }
        }

        // 5. EvidenceRoutingLayers (cross-attend options -> memory)
        for layer in &self.evidence_layers {
            let qn = apply_layernorm(&routed_opts, n_opt, w, &layer.query_norm);
            let mn = apply_layernorm(&memory, seq_len, w, &layer.memory_norm);
            let attn_out = Self::run_mha(&mut self.scratch, &qn, n_opt, &mn, seq_len, &layer.attn, gpu_ctx)?;
            add_inplace(&mut routed_opts, &attn_out);
            let fn_in = apply_layernorm(&routed_opts, n_opt, w, &layer.ff_norm);
            let mut h1 = Self::linear(&mut self.scratch, &fn_in, n_opt, &layer.ff0, gpu_ctx)?;
            gelu_exact_inplace(&mut h1);
            let h2 = Self::linear(&mut self.scratch, &h1, n_opt, &layer.ff3, gpu_ctx)?;
            add_inplace(&mut routed_opts, &h2);
        }

        // 6. Field queries = base_fields + option_summary_norm(attn_pool) + global_proj + type_emb
        let base_fields = Self::linear(&mut self.scratch, &q_vecs, n_q, &self.question_proj, gpu_ctx)?;
        let mut opt_summaries = vec![0.0f32; n_q * w];
        let inv_sqrt_w = 1.0f32 / (w as f32).sqrt();
        let mut off = 0usize;
        for (qi, &cnt) in opt_counts.iter().enumerate() {
            let bf = &base_fields[qi * w..(qi + 1) * w];
            let mut dots = vec![0.0f32; cnt];
            let mut max_d = f32::NEG_INFINITY;
            for oi in 0..cnt {
                let orow = &routed_opts[(off + oi) * w..(off + oi + 1) * w];
                let mut dot = 0.0f32;
                for j in 0..w {
                    dot += orow[j] * bf[j];
                }
                let s = dot * inv_sqrt_w;
                dots[oi] = s;
                if s > max_d {
                    max_d = s;
                }
            }
            let mut sum = 0.0f32;
            for s in &mut dots {
                *s = (*s - max_d).exp();
                sum += *s;
            }
            let inv_sum = 1.0f32 / sum.max(1e-30);
            let out_s = &mut opt_summaries[qi * w..(qi + 1) * w];
            for oi in 0..cnt {
                let p = dots[oi] * inv_sum;
                let orow = &routed_opts[(off + oi) * w..(off + oi + 1) * w];
                for j in 0..w {
                    out_s[j] += p * orow[j];
                }
            }
            off += cnt;
        }
        let opt_summaries_n = apply_layernorm(&opt_summaries, n_q, w, &self.option_summary_norm);
        let global_p = Self::linear(&mut self.scratch, global_vec, 1, &self.global_proj, gpu_ctx)?;
        let mut fields = vec![0.0f32; n_q * w];
        for (qi, q) in encoded.questions.iter().enumerate() {
            let tid = q.question_type as usize;
            let te = &self.type_embedding[tid * w..(tid + 1) * w];
            for j in 0..w {
                fields[qi * w + j] = base_fields[qi * w + j] + opt_summaries_n[qi * w + j] + global_p[j] + te[j];
            }
        }

        // 7. TransformerDecoderLayers (norm_first=True, activation="gelu")
        for layer in &self.layers {
            let n1 = apply_layernorm(&fields, n_q, w, &layer.norm1);
            let sa = Self::run_mha(&mut self.scratch, &n1, n_q, &n1, n_q, &layer.self_attn, gpu_ctx)?;
            add_inplace(&mut fields, &sa);

            let n2 = apply_layernorm(&fields, n_q, w, &layer.norm2);
            let ca = Self::run_mha(&mut self.scratch, &n2, n_q, &memory, seq_len, &layer.cross_attn, gpu_ctx)?;
            add_inplace(&mut fields, &ca);

            let n3 = apply_layernorm(&fields, n_q, w, &layer.norm3);
            let mut ff1 = Self::linear(&mut self.scratch, &n3, n_q, &layer.linear1, gpu_ctx)?;
            gelu_exact_inplace(&mut ff1);
            let ff2 = Self::linear(&mut self.scratch, &ff1, n_q, &layer.linear2, gpu_ctx)?;
            add_inplace(&mut fields, &ff2);
        }
        let fields = apply_layernorm(&fields, n_q, w, &self.field_norm);

        // 8. Final per-question option logits: prior + sigmoid(residual_gate) * (joint_scale * cosine + residual)
        let prior_scale = self.prior_logit_scale.min(100.0f32.ln()).exp();
        let joint_scale = self.joint_logit_scale.min(100.0f32.ln()).exp();
        let gate = 1.0f32 / (1.0f32 + (-self.residual_gate).exp());

        let mut results = Vec::with_capacity(n_q);
        let mut off = 0usize;
        for (qi, &cnt) in opt_counts.iter().enumerate() {
            let mut anchor = vec![0.0f32; d];
            for j in 0..d {
                anchor[j] = q_vecs[qi * d + j] + global_vec[j];
            }
            l2_normalize_inplace(&mut anchor, 1e-12);

            let field = &fields[qi * w..(qi + 1) * w];
            let opts_n = apply_layernorm(&routed_opts[off * w..(off + cnt) * w], cnt, w, &self.option_norm);

            let mut features = vec![0.0f32; cnt * w * 4];
            let mut priors = vec![0.0f32; cnt];
            let mut cosines = vec![0.0f32; cnt];
            for oi in 0..cnt {
                let mut lex_a = opt_lex_all[(off + oi) * d..(off + oi + 1) * d].to_vec();
                l2_normalize_inplace(&mut lex_a, 1e-12);
                let mut p_dot = 0.0f32;
                for j in 0..d {
                    p_dot += lex_a[j] * anchor[j];
                }
                priors[oi] = prior_scale * p_dot;

                let opt_v = &opts_n[oi * w..(oi + 1) * w];
                cosines[oi] = cosine_sim(field, opt_v, 1e-8);

                let feat = &mut features[oi * 4 * w..(oi + 1) * 4 * w];
                for j in 0..w {
                    feat[j] = field[j];
                    feat[w + j] = opt_v[j];
                    feat[2 * w + j] = field[j] * opt_v[j];
                    feat[3 * w + j] = (field[j] - opt_v[j]).abs();
                }
            }
            let mut r1 = Self::linear(&mut self.scratch, &features, cnt, &self.residual_0, gpu_ctx)?;
            gelu_exact_inplace(&mut r1);
            let res = Self::linear(&mut self.scratch, &r1, cnt, &self.residual_3, gpu_ctx)?;

            let mut q_logits = Vec::with_capacity(cnt);
            for oi in 0..cnt {
                let joint = joint_scale * cosines[oi] + res[oi];
                q_logits.push(priors[oi] + gate * joint);
            }
            results.push(q_logits);
            off += cnt;
        }
        Ok(results)
    }
}

fn apply_layernorm(x: &[f32], rows: usize, dim: usize, ln: &LayerNorm) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * dim];
    let inv_d = 1.0f32 / (dim as f32);
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut mean = 0.0f32;
        for &v in src {
            mean += v;
        }
        mean *= inv_d;
        let mut var = 0.0f32;
        for &v in src {
            let diff = v - mean;
            var += diff * diff;
        }
        var *= inv_d;
        let inv_std = 1.0f32 / (var + 1e-5f32).sqrt();
        for i in 0..dim {
            dst[i] = (src[i] - mean) * inv_std * ln.w[i] + ln.b[i];
        }
    }
    out
}

fn mean_span_into(x: &[f32], dim: usize, span: (usize, usize), out: &mut [f32]) {
    let (s, e) = span;
    out.fill(0.0);
    let cnt = (e.saturating_sub(s)).max(1) as f32;
    for r in s..e {
        let row = &x[r * dim..(r + 1) * dim];
        for j in 0..dim {
            out[j] += row[j];
        }
    }
    for v in out.iter_mut() {
        *v /= cnt;
    }
}

fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

fn erf_approx(x: f32) -> f32 {
    // Abramowitz & Stegun 7.1.26 (max error <= 1.5e-7)
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0f32 / (1.0f32 + 0.3275911f32 * ax);
    let y = 1.0f32
        - (((((1.061405429f32 * t - 1.453152027f32) * t) + 1.421413741f32) * t - 0.284496736f32) * t + 0.254829592f32)
            * t
            * (-ax * ax).exp();
    sign * y
}

fn gelu_exact_inplace(x: &mut [f32]) {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    for v in x.iter_mut() {
        *v = 0.5f32 * *v * (1.0f32 + erf_approx(*v * INV_SQRT2));
    }
}

fn l2_normalize_inplace(v: &mut [f32], eps: f32) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt().max(eps);
    for x in v.iter_mut() {
        *x /= norm;
    }
}

fn cosine_sim(a: &[f32], b: &[f32], eps: f32) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt()).max(eps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_render_and_systemone_answer_formatting() {
        let v = json!({"b": 2, "a": {"z": 1, "m": "ok"}});
        assert_eq!(render_value(&v), r#"{"a":{"m":"ok","z":1},"b":2}"#);
        assert_eq!(render_value(&json!("plain text")), "plain text");

        let enc = EncodedRecord {
            input_ids: vec![1, 2, 3],
            model_name: "hua-35b".into(),
            questions: vec![
                EncodedQuestion {
                    question_id: "is_bug".into(),
                    question_type: QuestionType::Noul,
                    question_span: (0, 1),
                    option_spans: vec![(1, 2), (2, 3)],
                    option_ids: vec!["true".into(), "false".into()],
                    raw_criteria_keys: vec![],
                    raw_score_legend: vec![],
                },
                EncodedQuestion {
                    question_id: "route".into(),
                    question_type: QuestionType::Choice,
                    question_span: (0, 1),
                    option_spans: vec![(1, 2), (2, 3)],
                    option_ids: vec!["a_fast".into(), "b_deep".into()],
                    raw_criteria_keys: vec!["b_deep".into(), "a_fast".into()],
                    raw_score_legend: vec![],
                },
                EncodedQuestion {
                    question_id: "risk".into(),
                    question_type: QuestionType::Score,
                    question_span: (0, 1),
                    option_spans: vec![(0, 1), (1, 2), (2, 3)],
                    option_ids: vec!["0".into(), "1".into(), "2".into()],
                    raw_criteria_keys: vec![],
                    raw_score_legend: vec![json!("low"), json!("med"), json!("high")],
                },
            ],
        };
        let ans = format_systemone_answers(&enc, &[vec![2.0, 0.0], vec![0.0, 3.0], vec![0.0, 0.0, 4.0]]);
        assert_eq!(ans["is_bug"]["type"], "noul");
        assert!(ans["is_bug"]["noul"].as_f64().unwrap() > 0.88);
        assert_eq!(ans["route"]["choice"], "b_deep");
        assert!(ans["risk"]["score"].as_f64().unwrap() > 1.9);

        // Round-trip OpenAI /v1/decisions codec parity with OMP openai-decisions.ts
        let req = json!({
            "model": "hua-35b",
            "input": [{"role": "user", "content": [{"type": "input_text", "text": "Fix UB in parser"}]}],
            "questions": [
                {"type": "predicate", "name": "is_bug", "instructions": "Is there a bug?"},
                {"type": "choice", "name": "route", "instructions": "Route", "choices": [{"value": "a_fast", "description": "Fast"}, {"value": "b_deep", "description": "Deep"}]},
                {"type": "score", "name": "risk", "instructions": "Risk", "levels": [{"label": "low"}, {"label": "med"}, {"label": "high"}]}
            ]
        });
        let (sys_req, order) = translate_decisions_to_systemone(&req, "fallback").expect("translate decisions");
        assert_eq!(order, vec!["is_bug", "route", "risk"]);
        assert_eq!(sys_req["state"], "Fix UB in parser");
        assert_eq!(sys_req["questions"]["is_bug"]["type"], "noul");
        assert_eq!(sys_req["questions"]["route"]["criteria"]["b_deep"], "Deep");
        assert_eq!(sys_req["questions"]["risk"]["criteria"][2], "high");

        let dec_ans = format_decisions_answers(&order, &ans);
        assert_eq!(dec_ans.len(), 3);
        assert_eq!(dec_ans[0]["type"], "predicate");
        assert_eq!(dec_ans[0]["name"], "is_bug");
        assert!(dec_ans[0]["probability"].as_f64().unwrap() > 0.88);
        assert_eq!(dec_ans[1]["type"], "choice");
        assert_eq!(dec_ans[1]["choice"], "b_deep");
        assert_eq!(dec_ans[1]["probabilities"].as_array().unwrap().len(), 2);
        assert_eq!(dec_ans[2]["type"], "score");
        assert!(dec_ans[2]["score"].as_f64().unwrap() > 1.9);
        assert_eq!(dec_ans[2]["probabilities"][2]["value"], 2);
    }
    #[test]
    fn clef2_joint_head_loads_and_runs_cpu_if_present() {
        let Ok(head_dir_str) = std::env::var("ZINFER_TEST_DECISION_SIDECAR") else {
            return;
        };
        let head_dir = Path::new(&head_dir_str);
        if !head_dir.join("joint_head.safetensors").is_file() {
            return;
        }
        let mut head = DecisionHead::load(head_dir, false).expect("load Clef-2 joint_head.safetensors");
        assert_eq!(head.cfg.hidden_size, 2048);
        assert_eq!(head.cfg.width, 1024);
        let d = head.cfg.hidden_size;
        let seq_len = 8usize;
        let hidden: Vec<f32> = (0..seq_len * d).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect();
        let enc = EncodedRecord {
            input_ids: vec![10, 11, 12, 13, 14, 15, 16, 17],
            model_name: "hua-35b".into(),
            questions: vec![EncodedQuestion {
                question_id: "q1".into(),
                question_type: QuestionType::Noul,
                question_span: (1, 3),
                option_spans: vec![(3, 5), (5, 7)],
                option_ids: vec!["true".into(), "false".into()],
                raw_criteria_keys: vec![],
                raw_score_legend: vec![],
            }],
        };
        let logits = head
            .forward(
                &hidden,
                &enc,
                |tid| Ok((0..d).map(|j| (((tid as usize * 31 + j) as f32) * 0.017).cos() * 0.1).collect()),
                None,
            )
            .expect("decision forward");
        assert_eq!(logits.len(), 1);
        assert_eq!(logits[0].len(), 2);
        assert!(
            (logits[0][0] - 0.156434).abs() < 1e-4 && (logits[0][1] - 0.968322).abs() < 1e-4,
            "PyTorch parity mismatch: got {:?}, expected [0.156434, 0.968322]",
            logits[0]
        );
    }
}
