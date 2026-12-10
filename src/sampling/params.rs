//! `SamplingParams` / `SpecialTokenIds` / `SamplingState` — exact port of `warp_engine/sampling.py`.

use super::grammar::ToolCallMatcher;
use std::collections::HashSet;

#[derive(Debug, Clone, Default)]
pub struct SpecialTokenIds {
    pub think_start: Option<u32>,
    pub think_end: Option<u32>,
    pub tool_call_start: Option<u32>,
    pub tool_call_end: Option<u32>,
    pub im_end: Option<u32>,
    pub dry_breakers: HashSet<u32>,
}

impl SpecialTokenIds {
    /// `SpecialTokenIds.from_tokenizer`: single-token lookups + DRY sequence breakers
    /// (`\n`, `:`, `"`, `*` when single tokens, plus the think/tool_call tags).
    pub fn from_tokenizer(tok: &tokenizers::Tokenizer) -> Self {
        let single = |s: &str| -> Option<u32> {
            if let Some(id) = tok.token_to_id(s) {
                return Some(id);
            }
            tok.encode(s, false).ok().and_then(|e| if e.get_ids().len() == 1 { Some(e.get_ids()[0]) } else { None })
        };
        let mut breakers = HashSet::new();
        for ch in ["\n", ":", "\"", "*"] {
            if let Ok(e) = tok.encode(ch, false)
                && e.get_ids().len() == 1
            {
                breakers.insert(e.get_ids()[0]);
            }
        }
        for s in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
            if let Some(id) = single(s) {
                breakers.insert(id);
            }
        }
        Self {
            think_start: single("<think>"),
            think_end: single("</think>"),
            tool_call_start: single("<tool_call>"),
            tool_call_end: single("</tool_call>"),
            im_end: single("<|im_end|>"),
            dry_breakers: breakers,
        }
    }

    #[inline]
    pub fn is(&self, id: Option<u32>, tid: u32) -> bool {
        id == Some(tid)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub temperature: f32,
    pub code_temperature: Option<f32>,
    pub top_p: f32,
    pub top_k: i64,
    pub min_p: f32,
    pub top_n_sigma: f32,
    pub adaptive_target: f32,
    pub adaptive_decay: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub penalty_window: usize,
    pub dry_multiplier: f32,
    pub dry_base: f32,
    pub dry_allowed_length: usize,
    pub dry_penalty_last_n: usize,
    pub thinking_budget: usize,
    pub strict_tools: bool,
    pub block_tools_when_none: bool,
    pub has_tools: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.30,
            code_temperature: Some(0.30),
            top_p: 0.95,
            top_k: 20,
            min_p: 0.0,
            top_n_sigma: -1.0,
            adaptive_target: -1.0,
            adaptive_decay: 0.9,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            penalty_window: 256,
            dry_multiplier: 0.35,
            dry_base: 1.75,
            dry_allowed_length: 6,
            dry_penalty_last_n: 1024,
            thinking_budget: 0,
            strict_tools: true,
            block_tools_when_none: true,
            has_tools: false,
        }
    }
}

/// Request-level overrides (`None` = use env/default), mirroring `SamplingParams.from_env_defaults` kwargs.
#[derive(Debug, Clone, Default)]
pub struct SamplingOverrides {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub min_p: Option<f32>,
    pub top_n_sigma: Option<f32>,
    pub adaptive_target: Option<f32>,
    pub adaptive_decay: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub dry_multiplier: Option<f32>,
    pub dry_base: Option<f32>,
    pub dry_allowed_length: Option<usize>,
    pub dry_penalty_last_n: Option<usize>,
    pub code_temperature: Option<f32>,
    pub thinking_budget: Option<usize>,
    pub strict_tools: Option<bool>,
    pub has_tools: bool,
}

/// Environment lookup abstraction so the defaults logic is testable without touching process env.
pub trait EnvSource {
    fn get(&self, key: &str) -> Option<String>;
}

pub struct ProcessEnv;

impl EnvSource for ProcessEnv {
    fn get(&self, key: &str) -> Option<String> {
        std::env::var(key).ok()
    }
}

impl<const N: usize> EnvSource for [(&str, &str); N] {
    fn get(&self, key: &str) -> Option<String> {
        self.iter().find(|(k, _)| *k == key).map(|(_, v)| v.to_string())
    }
}

fn env_get(env: &dyn EnvSource, name: &str) -> Option<String> {
    env.get(&format!("ZINFER_{name}"))
        .or_else(|| env.get(&format!("ZENFER_{name}")))
        .or_else(|| env.get(&format!("WARP_{name}")))
}

fn env_f(env: &dyn EnvSource, name: &str, default: f32) -> f32 {
    env_get(env, name).and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(default)
}

fn env_i(env: &dyn EnvSource, name: &str, default: i64) -> i64 {
    env_get(env, name).and_then(|v| v.trim().parse::<i64>().ok()).unwrap_or(default)
}

fn env_flag(env: &dyn EnvSource, name: &str) -> bool {
    let v = env_get(env, name).unwrap_or_else(|| "1".into());
    !matches!(v.trim().to_lowercase().as_str(), "0" | "false" | "no")
}

impl SamplingParams {
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    pub fn from_env_defaults(o: &SamplingOverrides, env: &dyn EnvSource) -> Self {
        let req_temp = o.temperature.unwrap_or_else(|| env_f(env, "DEFAULT_TEMPERATURE", 0.30));
        let sampled = req_temp > 0.0;
        let env_code_t_raw = env_get(env, "DEFAULT_CODE_TEMP").unwrap_or_else(|| "0.30".into());
        let code_temperature = if let Some(c) = o.code_temperature {
            Some(c)
        } else if sampled && !matches!(env_code_t_raw.trim(), "" | "none" | "off" | "-1") {
            env_code_t_raw.trim().parse::<f32>().ok().map(|c| req_temp.min(c))
        } else {
            None
        };
        Self {
            temperature: req_temp,
            code_temperature,
            top_p: o.top_p.unwrap_or_else(|| env_f(env, "DEFAULT_TOP_P", 0.95)),
            top_k: o.top_k.unwrap_or_else(|| if sampled { env_i(env, "DEFAULT_TOP_K", 20) } else { 0 }),
            min_p: o.min_p.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_MIN_P", 0.0) } else { 0.0 }),
            top_n_sigma: o.top_n_sigma.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_TOP_N_SIGMA", -1.0) } else { -1.0 }),
            adaptive_target: o.adaptive_target.unwrap_or_else(|| env_f(env, "DEFAULT_ADAPTIVE_TARGET", -1.0)),
            adaptive_decay: o.adaptive_decay.unwrap_or_else(|| env_f(env, "DEFAULT_ADAPTIVE_DECAY", 0.9)),
            repetition_penalty: o.repetition_penalty.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_REP_PENALTY", 1.0) } else { 1.0 }),
            presence_penalty: o.presence_penalty.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_PRESENCE_PENALTY", 0.0) } else { 0.0 }),
            frequency_penalty: o.frequency_penalty.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_FREQ_PENALTY", 0.0) } else { 0.0 }),
            penalty_window: 256,
            dry_multiplier: o.dry_multiplier.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_DRY_MULTIPLIER", 0.35) } else { 0.0 }),
            dry_base: o.dry_base.unwrap_or_else(|| env_f(env, "DEFAULT_DRY_BASE", 1.75)),
            dry_allowed_length: o.dry_allowed_length.unwrap_or_else(|| env_i(env, "DEFAULT_DRY_ALLOWED_LEN", 6).max(0) as usize),
            dry_penalty_last_n: o.dry_penalty_last_n.unwrap_or_else(|| env_i(env, "DEFAULT_DRY_LAST_N", 1024).max(0) as usize),
            thinking_budget: o.thinking_budget.unwrap_or_else(|| env_i(env, "DEFAULT_THINKING_BUDGET", 0).max(0) as usize),
            strict_tools: o.strict_tools.unwrap_or_else(|| env_flag(env, "STRICT_TOOLS")),
            block_tools_when_none: env_flag(env, "BLOCK_TOOLS_WHEN_NONE"),
            has_tools: o.has_tools,
        }
    }
}

/// Per-request decoding state (`SamplingState`).
#[derive(Default)]
pub struct SamplingState {
    pub in_think: bool,
    pub think_tokens: usize,
    pub in_tool_call: bool,
    pub adaptive_ema: f32,
    pub adaptive_initialized: bool,
    pub tool_matcher: Option<ToolCallMatcher>,
    pub dry_penalized_steps: usize,
    pub thinking_budget_forced: bool,
}

impl SamplingState {
    pub fn new(starts_in_think: bool, tool_matcher: Option<ToolCallMatcher>) -> Self {
        Self { in_think: starts_in_think, adaptive_ema: 0.5, tool_matcher, ..Default::default() }
    }

    /// `_advance_state`.
    pub fn advance(&mut self, tid: u32, sp: &SpecialTokenIds) {
        if sp.is(sp.think_start, tid) {
            self.in_think = true;
            self.think_tokens = 0;
        } else if sp.is(sp.think_end, tid) {
            self.in_think = false;
        } else if self.in_think {
            self.think_tokens += 1;
        }
        if sp.is(sp.tool_call_start, tid) {
            self.in_tool_call = true;
        } else if sp.is(sp.tool_call_end, tid) {
            self.in_tool_call = false;
        }
        if let Some(m) = self.tool_matcher.as_mut() {
            m.on_token_sampled(tid, sp.tool_call_start, sp.tool_call_end);
        }
    }
}
