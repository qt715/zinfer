//! Native `llguidance` two-phase lazy Qwen4 XML tool-call constraints.
//!
//! Port of `build_qwen_xml_tools_ebnf` / `ToolGrammarRegistry` / `ToolCallMatcher` from
//! `warp_engine/sampling.py`: the matcher is dormant (zero cost) during `<think>` and prose,
//! activates on the `<tool_call>` token, enforces declared function names, exact parameter keys
//! and enum literals, leaves `<parameter=...>` bodies free (any HTML/Rust/GLSL except the
//! literal `</parameter>`), and closes with `</tool_call>` (the grammar's EOS token).
//! Whenever the mask allows exactly one token it is forced without sampling (jump-forward).

use anyhow::{Result, anyhow};
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory, TokenParser};
use parking_lot::Mutex;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use toktrie::{SimpleVob, TokEnv};

/// Escape a literal for a derivre / regex-syntax pattern inside a Lark `/.../` token.
fn rx_lit(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$' | '#' | '&' | '-' | '~' | '/' => {
                o.push('\\');
                o.push(c);
            }
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            _ => o.push(c),
        }
    }
    o
}

fn lark_str(s: &str) -> String {
    serde_json::to_string(s).expect("string serialization")
}

/// Free-text parameter body: any text that does not contain `</parameter>` (same language as the
/// Python EBNF `safe_text` rule).
pub const SAFE_TEXT_RX: &str = r"([^<]|<[^\/]|<\/[^p]|<\/p[^a]|<\/pa[^r]|<\/par[^a]|<\/para[^m]|<\/param[^e]|<\/parame[^t]|<\/paramet[^e]|<\/paramete[^r]|<\/parameter[^>])*";

/// Compile OpenAI tool definitions into the Qwen4 `<function=...><parameter=...>` grammar.
pub fn build_qwen_xml_tools_lark(tools: &[Value]) -> String {
    let mut rules: Vec<String> = Vec::new();
    let mut fn_alts: Vec<String> = Vec::new();
    for (ti, tool) in tools.iter().enumerate() {
        let Some(func) = tool.get("function").or(Some(tool)).filter(|f| f.is_object()) else { continue };
        let name = func.get("name").and_then(|n| n.as_str()).unwrap_or("").trim().to_string();
        if name.is_empty() {
            continue;
        }
        let fn_rule = format!("fn_{ti}");
        fn_alts.push(fn_rule.clone());
        let params = func.get("parameters").cloned().unwrap_or(Value::Null);
        let props = params.get("properties").and_then(|p| p.as_object()).filter(|p| !p.is_empty());
        let Some(props) = props else {
            rules.push(format!("{fn_rule}: {}", lark_str(&format!("<function={name}>\n</function>"))));
            continue;
        };
        let mut param_alts = Vec::new();
        for (pi, (pname, pspec)) in props.iter().enumerate() {
            let tok = format!("P_{ti}_{pi}");
            param_alts.push(tok.clone());
            let mut val = SAFE_TEXT_RX.to_string();
            if let Some(spec) = pspec.as_object() {
                let enum_vals = spec.get("enum").and_then(|e| e.as_array());
                let ptype = spec.get("type").and_then(|t| t.as_str());
                if let Some(ev) = enum_vals.filter(|ev| !ev.is_empty() && ev.iter().all(|v| v.is_string())) {
                    val = format!("({})", ev.iter().map(|v| rx_lit(v.as_str().unwrap())).collect::<Vec<_>>().join("|"));
                } else if ptype == Some("boolean") {
                    val = "(true|false)".into();
                } else if ptype == Some("integer") {
                    val = r"\-?[0-9]+".into();
                } else if ptype == Some("number") {
                    val = r"\-?[0-9]+(\.[0-9]+)?".into();
                }
            }
            // One lexeme per parameter: open tag, optional newline, value, optional newline, close tag.
            rules.push(format!("{tok}: /{}(\\n)?{val}(\\n)?{}/", rx_lit(&format!("<parameter={pname}>")), rx_lit("</parameter>\n")));
        }
        let required = params.get("required").and_then(|r| r.as_array()).map(|r| !r.is_empty()).unwrap_or(false);
        let quant = if required { "+" } else { "*" };
        rules.push(format!("{fn_rule}: {} ({}){quant} FN_CLOSE", lark_str(&format!("<function={name}>\n")), param_alts.join(" | ")));
    }
    if fn_alts.is_empty() {
        return "start: NL\nNL: \"\\n\"\n".to_string();
    }
    let mut g = String::new();
    g.push_str(&format!("start: NL? ({}) NL?\n", fn_alts.join(" | ")));
    g.push_str("NL: \"\\n\"\n");
    g.push_str("FN_CLOSE: \"</function>\"\n");
    for r in rules {
        g.push_str(&r);
        g.push('\n');
    }
    g
}

/// Canonical schema fingerprint (names + required + properties), like `_schema_key`.
pub fn schema_key(tools: &[Value]) -> String {
    let canon: Vec<Value> = tools
        .iter()
        .filter_map(|t| t.get("function").or(Some(t)).filter(|f| f.is_object()))
        .map(|f| {
            let p = f.get("parameters").cloned().unwrap_or(Value::Null);
            Value::Array(vec![
                f.get("name").cloned().unwrap_or(Value::Null),
                p.get("required").cloned().unwrap_or(Value::Null),
                p.get("properties").cloned().unwrap_or(Value::Null),
            ])
        })
        .collect();
    serde_json::to_string(&canon).unwrap_or_default()
}

/// Schema key -> compiled template parser, plus FIFO insertion order for the 64-entry bound.
type GrammarCache = (HashMap<String, Arc<TokenParser>>, VecDeque<String>);

/// Thread-safe cache of compiled tool grammars (template parsers), bounded to 64 schemas.
pub struct ToolGrammarRegistry {
    factory: ParserFactory,
    tool_call_end: u32,
    cache: Mutex<GrammarCache>,
}

impl ToolGrammarRegistry {
    /// `tok_env` must use `</tool_call>` as its EOS token (see [`build_tok_env`]).
    pub fn new(tok_env: TokEnv, tool_call_end: u32) -> Result<Self> {
        let mut factory = ParserFactory::new_simple(&tok_env)?;
        factory.quiet();
        Ok(Self { factory, tool_call_end, cache: Mutex::new((HashMap::new(), VecDeque::new())) })
    }

    pub fn tool_call_end(&self) -> u32 {
        self.tool_call_end
    }

    pub fn compile(&self, tools: &[Value]) -> Result<Arc<TokenParser>> {
        let key = schema_key(tools);
        if let Some(p) = self.cache.lock().0.get(&key) {
            return Ok(p.clone());
        }
        let lark = build_qwen_xml_tools_lark(tools);
        let parser =
            self.factory.create_parser(TopLevelGrammar::from_lark(lark)).map_err(|e| anyhow!("tool grammar compile failed: {e}"))?;
        let parser = Arc::new(parser);
        let mut guard = self.cache.lock();
        let (map, order) = &mut *guard;
        // A concurrent request may have compiled the same schema meanwhile: keep the first one.
        if let Some(existing) = map.get(&key) {
            return Ok(existing.clone());
        }
        if map.len() >= 64
            && let Some(old) = order.pop_front()
        {
            map.remove(&old);
        }
        order.push_back(key.clone());
        map.insert(key, parser.clone());
        Ok(parser)
    }

    pub fn get_matcher(&self, tools: &[Value]) -> Result<Option<ToolCallMatcher>> {
        if tools.is_empty() {
            return Ok(None);
        }
        let tpl = self.compile(tools)?;
        Ok(Some(ToolCallMatcher::new(tpl)))
    }
}

/// Build the llguidance token environment from `tokenizer.json` with `</tool_call>` as EOS
/// and the model's full logit width (`n_vocab` = embedding rows).
pub fn build_tok_env(tokenizer: tokenizers::Tokenizer, tool_call_end: u32, n_vocab: usize) -> Result<TokEnv> {
    let mut bt = toktrie_hf_tokenizers::ByteTokenizer::from_tokenizer(tokenizer)?;
    bt.set_eos_token(tool_call_end);
    bt.into_tok_env(Some(n_vocab))
}

/// Outcome of applying the tool constraint to one decode step.
pub enum MaskOutcome {
    /// Matcher dormant: logits untouched.
    Inactive,
    /// Exactly one legal token (jump-forward / forced `</tool_call>`): skip sampling.
    Forced(u32),
    /// Disallowed logits were set to -inf.
    Masked,
}

/// Outcome of computing a GPU-ready packed `u32` token bitmask for one decode step.
pub enum BitmaskOutcome {
    /// Matcher dormant: no bitmask needed.
    Inactive,
    /// Exactly one legal token (jump-forward / forced `</tool_call>`): skip sampling.
    Forced(u32),
    /// Packed `u32` allowed-token bitmask (`as_slice()` -> `&[u32]`), ready for `zf_apply_bitmask`.
    Mask(SimpleVob),
}

/// Per-request lazy matcher active strictly inside `<tool_call>...</tool_call>`.
pub struct ToolCallMatcher {
    template: Arc<TokenParser>,
    matcher: Option<Matcher>,
    pub active: bool,
    pub forced_jump_tokens: usize,
}

impl ToolCallMatcher {
    pub fn new(template: Arc<TokenParser>) -> Self {
        Self { template, matcher: None, active: false, forced_jump_tokens: 0 }
    }

    pub fn activate(&mut self) {
        self.matcher = Some(Matcher::new(Ok(self.template.deep_clone())));
        self.active = true;
    }

    pub fn deactivate(&mut self) {
        self.active = false;
        self.matcher = None;
    }

    /// Compute the allowed-token mask for the current state (active matcher only).
    fn mask(&mut self) -> Option<Result<SimpleVob>> {
        let m = self.matcher.as_mut()?;
        if m.is_stopped() {
            return None;
        }
        Some(m.compute_mask())
    }

    /// Compute the packed `u32` bitmask (or jump-forward forced token) without touching CPU logits,
    /// suitable for direct H2D upload to `zf_apply_bitmask`.
    pub fn compute_bitmask(&mut self, vocab_size: usize, tool_call_end: Option<u32>) -> BitmaskOutcome {
        if !self.active {
            return BitmaskOutcome::Inactive;
        }
        let end_ok = tool_call_end.filter(|&t| (t as usize) < vocab_size);
        match self.mask() {
            None => {
                // Grammar complete (`</function>` + optional newline consumed): close the tool call.
                match end_ok {
                    Some(t) => {
                        self.forced_jump_tokens += 1;
                        BitmaskOutcome::Forced(t)
                    }
                    None => BitmaskOutcome::Inactive,
                }
            }
            Some(Err(_)) => {
                self.deactivate();
                match end_ok {
                    Some(t) => BitmaskOutcome::Forced(t),
                    None => BitmaskOutcome::Inactive,
                }
            }
            Some(Ok(vob)) => {
                let n = vob.num_set();
                if n == 0 {
                    // Grammar dead-end: gracefully close the tool call instead of hanging.
                    self.deactivate();
                    return match end_ok {
                        Some(t) => BitmaskOutcome::Forced(t),
                        None => BitmaskOutcome::Inactive,
                    };
                }
                if n == 1
                    && let Some(t) = vob.first_bit_set()
                    && t < vocab_size
                {
                    self.forced_jump_tokens += 1;
                    return BitmaskOutcome::Forced(t as u32);
                }
                BitmaskOutcome::Mask(vob)
            }
        }
    }

    /// `apply_mask_and_check_jump`: mask `logits` in place or return a forced token.
    pub fn apply(&mut self, logits: &mut [f32], tool_call_end: Option<u32>) -> MaskOutcome {
        match self.compute_bitmask(logits.len(), tool_call_end) {
            BitmaskOutcome::Inactive => MaskOutcome::Inactive,
            BitmaskOutcome::Forced(t) => MaskOutcome::Forced(t),
            BitmaskOutcome::Mask(vob) => {
                let words = vob.as_slice();
                for (chunk, word) in logits.chunks_mut(32).zip(words.iter().copied().chain(std::iter::repeat(0))) {
                    if word == u32::MAX {
                        continue;
                    }
                    if word == 0 {
                        chunk.fill(f32::NEG_INFINITY);
                    } else {
                        let mut denied = !word;
                        while denied != 0 {
                            let bit = denied.trailing_zeros() as usize;
                            if bit >= chunk.len() {
                                break;
                            }
                            chunk[bit] = f32::NEG_INFINITY;
                            denied &= denied - 1;
                        }
                    }
                }
                MaskOutcome::Masked
            }
        }
    }

    /// `on_token_sampled`.
    pub fn on_token_sampled(&mut self, tid: u32, tool_call_start: Option<u32>, tool_call_end: Option<u32>) {
        if tool_call_start == Some(tid) {
            self.activate();
            return;
        }
        if !self.active {
            return;
        }
        if tool_call_end == Some(tid) {
            self.deactivate();
            return;
        }
        let Some(m) = self.matcher.as_mut() else { return };
        if !m.is_stopped() && m.consume_token(tid).is_err() {
            self.deactivate();
        }
    }

    /// True when the grammar has finished the function block (only `</tool_call>` may follow).
    pub fn is_complete(&self) -> bool {
        self.matcher.as_ref().map(|m| m.is_stopped()).unwrap_or(false)
    }
}
