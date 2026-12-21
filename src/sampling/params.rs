//! `SamplingParams` / `SpecialTokenIds` / `SamplingState` — exact port of `warp_engine/sampling.py`.

use super::grammar::ToolCallMatcher;
use crate::model::arch::GenerationDefaults;
use std::collections::HashSet;

#[derive(Debug, Clone, Default)]
pub struct SpecialTokenIds {
    pub think_start: Option<u32>,
    pub think_end: Option<u32>,
    pub tool_call_start: Option<u32>,
    pub tool_call_end: Option<u32>,
    pub im_end: Option<u32>,
    pub dry_breakers: HashSet<u32>,
    /// DRY breakers for `<think>`: omits `\n` so multi-line reasoning loops don't break on newlines.
    pub think_dry_breakers: HashSet<u32>,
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
        let mut think_breakers = HashSet::new();
        for ch in ["\n", ":", "\"", "*"] {
            if let Ok(e) = tok.encode(ch, false)
                && e.get_ids().len() == 1
            {
                let id = e.get_ids()[0];
                breakers.insert(id);
                if ch != "\n" {
                    think_breakers.insert(id);
                }
            }
        }
        for s in ["<think>", "</think>", "<tool_call>", "</tool_call>"] {
            if let Some(id) = single(s) {
                breakers.insert(id);
                think_breakers.insert(id);
            }
        }
        Self {
            think_start: single("<think>"),
            think_end: single("</think>"),
            tool_call_start: single("<tool_call>"),
            tool_call_end: single("</tool_call>"),
            im_end: single("<|im_end|>"),
            dry_breakers: breakers,
            think_dry_breakers: think_breakers,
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
    pub ctx_penalty_midpoint: usize,
    pub ctx_penalty_scale: f32,
    pub ctx_dry_boost: f32,
    pub ctx_rep_boost: f32,
    pub ctx_presence_boost: f32,
    pub thinking_budget: usize,
    pub soft_thinking: bool,
    pub soft_top_k: usize,
    pub soft_min_p: f32,
    pub soft_entropy_thresh: f32,
    pub soft_cold_stop: usize,
    pub soft_temp: Option<f32>,
    pub ncm_enabled: Option<bool>,
    pub pure_latent: bool,
    pub adaptive_latent: bool,
    pub latent_hybrid: bool,
    pub pure_latent_min_steps: usize,
    pub pure_latent_max_steps: usize,
    pub latent_halt_thresh: f32,
    pub latent_conv_thresh: f32,
    pub latent_self_certainty_thresh: f32,
    pub latent_escalate_thresh: f32,
    pub ncm_halt_thresh: f32,
    pub ncm_min_think_tokens: usize,
    pub ncm_drift_inject_thresh: f32,
    pub ncm_conv_var_thresh: f32,
    pub ncm_halt_surprise_thresh: f32,
    pub ncm_halt_ebm_max: f32,
    pub ncm_rollback_thresh: f32,
    pub ncm_rollback_max: usize,
    pub strict_tools: bool,
    pub block_tools_when_none: bool,
    /// Mask EOS/stop tokens inside unclosed `<think>` or `<tool_call>` blocks (Sabi-Noema-1.5 EOS guard).
    pub eos_guard: bool,
    pub has_tools: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            code_temperature: None,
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
            dry_multiplier: 0.0,
            dry_base: 1.75,
            dry_allowed_length: 24,
            dry_penalty_last_n: 4096,
            ctx_penalty_midpoint: 16384,
            ctx_penalty_scale: 4096.0,
            ctx_dry_boost: 0.0,
            ctx_rep_boost: 0.0,
            ctx_presence_boost: 0.0,
            thinking_budget: 0,
            soft_thinking: false,
            soft_top_k: 10,
            soft_min_p: 0.01,
            soft_entropy_thresh: 0.10,
            soft_cold_stop: 5,
            soft_temp: None,
            ncm_enabled: None,
            pure_latent: false,
            adaptive_latent: false,
            latent_hybrid: false,
            pure_latent_min_steps: 2,
            pure_latent_max_steps: 8,
            latent_halt_thresh: 0.65,
            latent_conv_thresh: 0.05,
            latent_self_certainty_thresh: 0.0,
            latent_escalate_thresh: 0.50,
            ncm_halt_thresh: 1.0,
            ncm_min_think_tokens: 16,
            ncm_drift_inject_thresh: 0.0,
            ncm_conv_var_thresh: 1.0,
            ncm_halt_surprise_thresh: 2.0,
            ncm_halt_ebm_max: 1.0e9,
            ncm_rollback_thresh: 2.0,
            ncm_rollback_max: 0,
            strict_tools: true,
            block_tools_when_none: true,
            eos_guard: true,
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
    pub penalty_window: Option<usize>,
    pub dry_multiplier: Option<f32>,
    pub dry_base: Option<f32>,
    pub dry_allowed_length: Option<usize>,
    pub dry_penalty_last_n: Option<usize>,
    pub ctx_penalty_midpoint: Option<usize>,
    pub ctx_penalty_scale: Option<f32>,
    pub ctx_dry_boost: Option<f32>,
    pub ctx_rep_boost: Option<f32>,
    pub ctx_presence_boost: Option<f32>,
    pub code_temperature: Option<f32>,
    pub thinking_budget: Option<usize>,
    pub soft_thinking: Option<bool>,
    pub soft_top_k: Option<usize>,
    pub soft_min_p: Option<f32>,
    pub soft_entropy_thresh: Option<f32>,
    pub soft_cold_stop: Option<usize>,
    pub soft_temp: Option<f32>,
    pub ncm_enabled: Option<bool>,
    pub pure_latent: Option<bool>,
    pub adaptive_latent: Option<bool>,
    pub latent_hybrid: Option<bool>,
    pub pure_latent_min_steps: Option<usize>,
    pub pure_latent_max_steps: Option<usize>,
    pub latent_halt_thresh: Option<f32>,
    pub latent_conv_thresh: Option<f32>,
    pub latent_self_certainty_thresh: Option<f32>,
    pub latent_escalate_thresh: Option<f32>,
    pub ncm_halt_thresh: Option<f32>,
    pub ncm_min_think_tokens: Option<usize>,
    pub ncm_drift_inject_thresh: Option<f32>,
    pub ncm_conv_var_thresh: Option<f32>,
    pub ncm_halt_surprise_thresh: Option<f32>,
    pub ncm_halt_ebm_max: Option<f32>,
    pub ncm_rollback_thresh: Option<f32>,
    pub ncm_rollback_max: Option<usize>,
    pub strict_tools: Option<bool>,
    pub eos_guard: Option<bool>,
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

    pub fn has_any_penalty(&self) -> bool {
        self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || (self.repetition_penalty != 1.0 && self.repetition_penalty > 0.0)
            || self.dry_multiplier > 0.0
            || self.ctx_dry_boost > 0.0
            || self.ctx_rep_boost > 0.0
            || self.ctx_presence_boost > 0.0
    }
    pub fn from_env_defaults(o: &SamplingOverrides, env: &dyn EnvSource) -> Self {
        Self::from_defaults_and_env(&GenerationDefaults::qwen4_base(), o, env)
    }

    /// Resolve sampling params with precedence:
    /// per-request override > `ZINFER_*` env var > layered bundle/Hua-35B/Qwen4 defaults.
    pub fn from_defaults_and_env(base: &GenerationDefaults, o: &SamplingOverrides, env: &dyn EnvSource) -> Self {
        let base_temp = base.temperature.unwrap_or(1.0);
        let req_temp = o.temperature.unwrap_or_else(|| env_f(env, "DEFAULT_TEMPERATURE", base_temp));
        let sampled = req_temp > 0.0;
        let env_code_t_raw = env_get(env, "DEFAULT_CODE_TEMP").unwrap_or_else(|| "off".into());
        let code_temperature = if let Some(c) = o.code_temperature {
            Some(c)
        } else if sampled && !matches!(env_code_t_raw.trim(), "" | "none" | "off" | "-1") {
            env_code_t_raw.trim().parse::<f32>().ok().map(|c| req_temp.min(c))
        } else {
            None
        };
        let base_top_p = base.top_p.unwrap_or(0.95);
        let base_top_k = base.top_k.unwrap_or(20);
        let base_min_p = base.min_p.unwrap_or(0.0);
        let base_rep = base.repetition_penalty.unwrap_or(1.0);
        let base_pres = base.presence_penalty.unwrap_or(0.0);
        let base_dry_mul = base.dry_multiplier.unwrap_or(0.0);
        let base_dry_base = base.dry_base.unwrap_or(1.75);
        let base_dry_len = base.dry_allowed_length.unwrap_or(24) as i64;
        let base_dry_last = base.dry_penalty_last_n.unwrap_or(4096) as i64;
        Self {
            temperature: req_temp,
            code_temperature,
            top_p: o.top_p.unwrap_or_else(|| env_f(env, "DEFAULT_TOP_P", base_top_p)),
            top_k: o.top_k.unwrap_or_else(|| if sampled { env_i(env, "DEFAULT_TOP_K", base_top_k) } else { 0 }),
            min_p: o.min_p.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_MIN_P", base_min_p) } else { 0.0 }),
            top_n_sigma: o.top_n_sigma.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_TOP_N_SIGMA", -1.0) } else { -1.0 }),
            adaptive_target: o.adaptive_target.unwrap_or_else(|| env_f(env, "DEFAULT_ADAPTIVE_TARGET", -1.0)),
            adaptive_decay: o.adaptive_decay.unwrap_or_else(|| env_f(env, "DEFAULT_ADAPTIVE_DECAY", 0.9)),
            repetition_penalty: o.repetition_penalty.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_REP_PENALTY", base_rep) } else { 1.0 }),
            presence_penalty: o.presence_penalty.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_PRESENCE_PENALTY", base_pres) } else { 0.0 }),
            frequency_penalty: o.frequency_penalty.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_FREQ_PENALTY", 0.0) } else { 0.0 }),
            penalty_window: o.penalty_window.unwrap_or_else(|| env_i(env, "DEFAULT_PENALTY_WINDOW", 256).max(0) as usize),
            dry_multiplier: o.dry_multiplier.unwrap_or_else(|| if sampled { env_f(env, "DEFAULT_DRY_MULTIPLIER", base_dry_mul) } else { 0.0 }),
            dry_base: o.dry_base.unwrap_or_else(|| env_f(env, "DEFAULT_DRY_BASE", base_dry_base)),
            dry_allowed_length: o.dry_allowed_length.unwrap_or_else(|| env_i(env, "DEFAULT_DRY_ALLOWED_LEN", base_dry_len).max(0) as usize),
            dry_penalty_last_n: o.dry_penalty_last_n.unwrap_or_else(|| env_i(env, "DEFAULT_DRY_LAST_N", base_dry_last).max(0) as usize),
            ctx_penalty_midpoint: o.ctx_penalty_midpoint.unwrap_or_else(|| env_i(env, "CTX_PENALTY_MIDPOINT", 16384).max(0) as usize),
            ctx_penalty_scale: o.ctx_penalty_scale.unwrap_or_else(|| env_f(env, "CTX_PENALTY_SCALE", 4096.0)).max(1.0),
            ctx_dry_boost: o.ctx_dry_boost.unwrap_or_else(|| if sampled { env_f(env, "CTX_DRY_BOOST", 0.0) } else { 0.0 }).max(0.0),
            ctx_rep_boost: o.ctx_rep_boost.unwrap_or_else(|| if sampled { env_f(env, "CTX_REP_BOOST", 0.0) } else { 0.0 }).max(0.0),
            ctx_presence_boost: o
                .ctx_presence_boost
                .unwrap_or_else(|| if sampled { env_f(env, "CTX_PRESENCE_BOOST", 0.0) } else { 0.0 })
                .max(0.0),
            thinking_budget: o.thinking_budget.unwrap_or_else(|| env_i(env, "DEFAULT_THINKING_BUDGET", 0).max(0) as usize),
            soft_thinking: o.soft_thinking.unwrap_or(false),
            soft_top_k: o.soft_top_k.unwrap_or(10).clamp(1, 16),
            soft_min_p: o.soft_min_p.unwrap_or(0.01).clamp(0.0, 1.0),
            soft_entropy_thresh: o.soft_entropy_thresh.unwrap_or(0.10).max(0.0),
            soft_cold_stop: o.soft_cold_stop.unwrap_or(5),
            soft_temp: o.soft_temp.map(|t| t.max(1e-5)),
            ncm_enabled: o.ncm_enabled,
            pure_latent: o.pure_latent.unwrap_or(false),
            adaptive_latent: {
                let env_adapt = env_get(env, "ADAPTIVE_LATENT")
                    .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | ""))
                    .unwrap_or(false);
                let env_hybrid = env_get(env, "LATENT_ESCALATE_THRESH").is_some();
                o.adaptive_latent.unwrap_or(env_adapt || o.latent_hybrid.unwrap_or(env_hybrid))
            },
            latent_hybrid: o
                .latent_hybrid
                .unwrap_or_else(|| env_get(env, "LATENT_ESCALATE_THRESH").is_some()),
            pure_latent_min_steps: o
                .pure_latent_min_steps
                .unwrap_or_else(|| env_i(env, "PURE_LATENT_MIN_STEPS", 2).max(1) as usize)
                .clamp(1, 64),
            pure_latent_max_steps: {
                let adapt = o.adaptive_latent.unwrap_or_else(|| {
                    env_get(env, "ADAPTIVE_LATENT")
                        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | ""))
                        .unwrap_or(false)
                        || o.latent_hybrid.unwrap_or_else(|| env_get(env, "LATENT_ESCALATE_THRESH").is_some())
                });
                let default_max = if adapt { 16 } else { 8 };
                let env_max = env_get(env, "PURE_LATENT_MAX_STEPS")
                    .and_then(|v| v.trim().parse::<i64>().ok())
                    .or_else(|| env_get(env, "PURE_LATENT_STEPS").and_then(|v| v.trim().parse::<i64>().ok()))
                    .unwrap_or(default_max);
                o.pure_latent_max_steps.unwrap_or_else(|| env_max.max(1) as usize).clamp(1, 64)
            },
            latent_halt_thresh: o
                .latent_halt_thresh
                .unwrap_or_else(|| env_f(env, "LATENT_HALT_THRESH", 0.65))
                .clamp(0.0, 2.0),
            latent_conv_thresh: o
                .latent_conv_thresh
                .unwrap_or_else(|| env_f(env, "LATENT_CONV_THRESH", 0.05))
                .clamp(0.0, 1.0),
            latent_self_certainty_thresh: o
                .latent_self_certainty_thresh
                .unwrap_or_else(|| env_f(env, "LATENT_SELF_CERTAINTY_THRESH", 0.0))
                .max(0.0),
            latent_escalate_thresh: o
                .latent_escalate_thresh
                .unwrap_or_else(|| env_f(env, "LATENT_ESCALATE_THRESH", 0.50))
                .clamp(0.0, 2.0),
            ncm_halt_thresh: o.ncm_halt_thresh.unwrap_or_else(|| env_f(env, "NCM_HALT_THRESH", 1.0)).clamp(0.0, 2.0),
            ncm_min_think_tokens: o.ncm_min_think_tokens.unwrap_or_else(|| env_i(env, "NCM_MIN_THINK_TOKENS", 16).max(0) as usize),
            ncm_drift_inject_thresh: o.ncm_drift_inject_thresh.unwrap_or_else(|| env_f(env, "NCM_DRIFT_INJECT_THRESH", 0.0)).clamp(0.0, 2.0),
            ncm_conv_var_thresh: o.ncm_conv_var_thresh.unwrap_or_else(|| env_f(env, "NCM_CONV_VAR_THRESH", 1.0)).clamp(0.0, 1.0),
            ncm_halt_surprise_thresh: o.ncm_halt_surprise_thresh.unwrap_or_else(|| env_f(env, "NCM_HALT_SURPRISE_THRESH", 2.0)).clamp(0.0, 2.0),
            ncm_halt_ebm_max: o.ncm_halt_ebm_max.unwrap_or_else(|| env_f(env, "NCM_HALT_EBM_MAX", 1.0e9)),
            ncm_rollback_thresh: o.ncm_rollback_thresh.unwrap_or_else(|| env_f(env, "NCM_ROLLBACK_THRESH", 2.0)).clamp(0.0, 2.0),
            ncm_rollback_max: o.ncm_rollback_max.unwrap_or_else(|| env_i(env, "NCM_ROLLBACK_MAX", 0).max(0) as usize),
            strict_tools: o.strict_tools.unwrap_or_else(|| env_flag(env, "STRICT_TOOLS")),
            block_tools_when_none: env_flag(env, "BLOCK_TOOLS_WHEN_NONE"),
            eos_guard: o.eos_guard.unwrap_or_else(|| env_flag(env, "EOS_GUARD")),
            has_tools: o.has_tools,
        }
    }
}

/// Per-request decoding state (`SamplingState`).
#[derive(Default)]
pub struct SamplingState {
    pub in_think: bool,
    pub pure_latent_active: bool,
    pub pure_latent_closing: bool,
    pub latent_escalated: bool,
    pub latent_halt_reason: &'static str,
    pub think_tokens: usize,
    pub in_tool_call: bool,
    pub adaptive_ema: f32,
    pub adaptive_initialized: bool,
    pub tool_matcher: Option<ToolCallMatcher>,
    pub dry_penalized_steps: usize,
    pub thinking_budget_forced: bool,
    pub think_close_requested: bool,
    pub think_close_grace: usize,
    pub soft_low_entropy_streak: usize,
    pub soft_steps: usize,
    pub soft_cold_stopped: bool,
    pub ncm_steps: usize,
    pub ncm_halted: bool,
    pub ncm_halt_streak: usize,
    pub ncm_halt_requested: bool,
    pub ncm_halt_grace: usize,
    pub ncm_last_p_halt: f32,
    pub ncm_drift_energy_sum: f64,
    pub ncm_drift_energy_count: usize,
    pub ncm_mean_drift_energy: f32,
    pub ncm_last_drift_energy: f32,
    pub ncm_last_conv_var: f32,
    pub ncm_inject_steps: usize,
    pub ncm_surprise_energy_sum: f64,
    pub ncm_surprise_energy_count: usize,
    pub ncm_mean_surprise_energy: f32,
    pub ncm_last_surprise_energy: f32,
    pub ncm_max_win16_surprise_energy: f32,
    pub ncm_tail32_surprise_energy: f32,
    pub ncm_ebm_energy_sum: f64,
    pub ncm_ebm_energy_count: usize,
    pub ncm_mean_ebm_energy: f32,
    pub ncm_last_ebm_energy: f32,
    pub ncm_tail32_ebm_energy: f32,
    pub ncm_cram_energy_sum: f64,
    pub ncm_cram_energy_count: usize,
    pub ncm_mean_cram_energy: f32,
    pub ncm_last_cram_energy: f32,
    pub ncm_rollbacks: usize,
    pub ncm_breadth_k: usize,
    pub ncm_pruned_branches: usize,
    pub ncm_early_stopped: usize,
    pub ncm_ebm_min_energy: f32,
    pub ncm_ebm_min_set: bool,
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
            self.think_close_requested = false;
            self.think_close_grace = 0;
            self.soft_low_entropy_streak = 0;
            self.ncm_halt_streak = 0;
            self.ncm_halt_requested = false;
            self.ncm_halt_grace = 0;
        } else if sp.is(sp.think_end, tid) {
            self.in_think = false;
            self.think_close_requested = false;
            self.think_close_grace = 0;
            self.soft_low_entropy_streak = 0;
            self.ncm_halt_streak = 0;
            self.ncm_halt_requested = false;
            self.ncm_halt_grace = 0;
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
