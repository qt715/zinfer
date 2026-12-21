use rand::{SeedableRng, rngs::SmallRng};
use serde_json::{Value, json};
use std::sync::LazyLock;
use zinfer::model::arch::{HUA35B_VOCAB, HaltMode, SpecMode};
use zinfer::sampling::*;
use zinfer::server::{
    chat_template::{TemplateOptions, render},
    openai::*,
};

mod common;

static TOKENIZER: LazyLock<tokenizers::Tokenizer> = LazyLock::new(|| {
    tokenizers::Tokenizer::from_file(common::tokenizer_path()).unwrap()
});

fn tools() -> Vec<Value> {
    vec![
        json!({"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"unit":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["unit"]}}}),
    ]
}

#[test]
fn code_safe_defaults_and_environment() {
    let p = SamplingParams::default();
    assert_eq!(p.temperature, 1.0);
    assert_eq!(p.code_temperature, None);
    assert_eq!(p.top_p, 0.95);
    assert_eq!(p.top_k, 20);
    assert_eq!(p.min_p, 0.0);
    assert_eq!(p.repetition_penalty, 1.0);
    assert_eq!(p.dry_allowed_length, 24);
    assert_eq!(p.dry_multiplier, 0.0);
    assert_eq!(p.dry_base, 1.75);
    assert_eq!(p.dry_penalty_last_n, 4096);
    assert_eq!(p.presence_penalty, 0.0);
    assert!(p.strict_tools && !p.is_greedy());
    let defaults = SamplingParams::from_env_defaults(&SamplingOverrides::default(), &[]);
    assert_eq!(p, defaults);
    let env = [
        ("WARP_DEFAULT_TEMPERATURE", "0.7"),
        ("ZINFER_DEFAULT_TEMPERATURE", "0"),
        ("ZENFER_DEFAULT_TEMPERATURE", "0.4"),
        ("ZENFER_DEFAULT_TOP_P", "0.8"),
        ("WARP_DEFAULT_TOP_P", "0.5"),
        ("WARP_DEFAULT_DRY_ALLOWED_LEN", "9"),
        ("WARP_STRICT_TOOLS", "0"),
    ];
    let p = SamplingParams::from_env_defaults(&SamplingOverrides::default(), &env);
    assert!(p.is_greedy());
    assert_eq!(p.top_p, 0.8);
    assert_eq!(p.dry_allowed_length, 9);
    assert!(!p.strict_tools);
}

#[test]
fn dry_penalizes_only_extension_of_six_or_more_nonbreaker_tokens() {
    let sp = SpecialTokenIds::from_tokenizer(&TOKENIZER);
    for breaker in ["\n", ":", "\"", "*", "<think>", "</think>", "<tool_call>", "</tool_call>"] {
        let ids = TOKENIZER.encode(breaker, false).unwrap();
        assert_eq!(ids.get_ids().len(), 1, "{breaker}");
        assert!(sp.dry_breakers.contains(&ids.get_ids()[0]), "{breaker}");
    }
    let cfg = DryConfig::from_params(&SamplingParams { dry_multiplier: 0.35, dry_allowed_length: 6, ..Default::default() }, &sp);
    let mut scratch = Vec::new();
    let mut out = Vec::new();
    let suffix = [1000, 1001, 1002, 1003, 1004, 1005];
    let mut tokens = suffix.to_vec();
    tokens.push(1006);
    tokens.extend(suffix);
    compute_dry_penalties(&tokens, &cfg, &cfg.breakers, &mut scratch, &mut out);
    assert_eq!(out, vec![(1006, 0.35)]);
    tokens.remove(tokens.len() - 6);
    compute_dry_penalties(&tokens, &cfg, &cfg.breakers, &mut scratch, &mut out);
    assert!(out.is_empty());
    let mut blocked = suffix;
    blocked[2] = sp.think_end.unwrap();
    let tokens: Vec<u32> = blocked.into_iter().chain([1006]).chain(blocked).collect();
    compute_dry_penalties(&tokens, &cfg, &cfg.breakers, &mut scratch, &mut out);
    assert!(out.is_empty());
}

#[test]
fn sparse_penalties_deduplicate_and_match_device_formula() {
    let params = SamplingParams {
        temperature: 0.0,
        repetition_penalty: 2.0,
        presence_penalty: 0.5,
        frequency_penalty: 0.25,
        penalty_window: 5,
        ..Default::default()
    };
    let mut state = SamplingState::new(false, None);
    let history = [8, 7, 2, 2, 3, 2];
    let generated = [2, 2, 3, 2];
    let cfg = DryConfig::default();
    let mut out = vec![PenaltyEntry { id: 99, mul: 1.0, add: 0.0 }];
    build_penalties(&params, &state, &history, &generated, &cfg, &mut out);
    assert_eq!(
        out,
        vec![
            PenaltyEntry { id: 2, mul: 2.0, add: 1.25 },
            PenaltyEntry { id: 3, mul: 2.0, add: 0.75 },
            PenaltyEntry { id: 7, mul: 2.0, add: 0.0 }
        ]
    );
    let mut logits = [0.0, 0.0, 4.0, -4.0, 1.0, 0.0, 0.0, 1.5];
    let mut rng = SmallRng::seed_from_u64(7);
    assert_eq!(sample_next_token(&mut logits, &params, &mut state, &history, &generated, &cfg, &mut rng), 4);
    assert_eq!([logits[2], logits[3], logits[7]], [0.75, -8.75, 0.75]);
    let mut params = SamplingParams::default();
    params.presence_penalty = 0.5;
    params.dry_multiplier = 0.35;
    params.dry_allowed_length = 6;
    let generated = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6];
    build_penalties(&params, &state, &generated, &generated, &cfg, &mut out);
    assert_eq!(out.iter().find(|p| p.id == 7).unwrap().add, 0.85);
    state.in_tool_call = true;
    build_penalties(&params, &state, &generated, &generated, &cfg, &mut out);
    assert_eq!(out.iter().find(|p| p.id == 7).unwrap().add, 0.5);
}

#[test]
fn ctx_logistic_penalties_ramp_past_16k_and_preserve_prompt_and_tools() {
    assert!((ctx_penalty_logistic(16_384, 16_384, 4096.0) - 0.5).abs() < 1e-6);
    assert!(ctx_penalty_logistic(4_096, 16_384, 4096.0) < 0.06);
    assert!(ctx_penalty_logistic(32_768, 16_384, 4096.0) > 0.98);

    let env = [
        ("ZINFER_DEFAULT_PENALTY_WINDOW", "1024"),
        ("ZINFER_CTX_PENALTY_MIDPOINT", "16384"),
        ("ZINFER_CTX_PENALTY_SCALE", "4096"),
        ("ZINFER_CTX_DRY_BOOST", "0.8"),
        ("ZINFER_CTX_REP_BOOST", "0.12"),
        ("ZINFER_CTX_PRESENCE_BOOST", "0.5"),
    ];
    let sampled = SamplingParams::from_env_defaults(&SamplingOverrides::default(), &env);
    assert_eq!(sampled.penalty_window, 1024);
    assert!(sampled.has_any_penalty());
    assert_eq!(sampled.ctx_dry_boost, 0.8);
    assert_eq!(sampled.ctx_rep_boost, 0.12);
    assert_eq!(sampled.ctx_presence_boost, 0.5);

    // Greedy requests keep env-default context boosts disabled.
    let greedy = SamplingParams::from_env_defaults(&SamplingOverrides { temperature: Some(0.0), ..Default::default() }, &env);
    assert!(!greedy.has_any_penalty());

    let mut params = sampled;
    params.dry_allowed_length = 4;
    let generated = [10u32, 11, 12, 13, 14, 10, 11, 12, 13];
    let cfg = DryConfig::default();
    let mut state = SamplingState::new(true, None);
    let mut out_short = Vec::new();
    let mut out_long = Vec::new();

    // Short context (4K): prompt token 5000 stays untouched; completion token 14 gets tiny boost.
    let mut hist_short = vec![5000u32; 4_096 - generated.len()];
    hist_short.extend_from_slice(&generated);
    build_penalties(&params, &state, &hist_short, &generated, &cfg, &mut out_short);
    assert!(out_short.iter().all(|e| e.id != 5000));
    let short_14 = out_short.iter().find(|e| e.id == 14).unwrap();

    // Long context (32K): prompt token 5000 STILL untouched; completion token 14 gets ~full boost.
    let mut hist_long = vec![5000u32; 32_768 - generated.len()];
    hist_long.extend_from_slice(&generated);
    build_penalties(&params, &state, &hist_long, &generated, &cfg, &mut out_long);
    assert!(out_long.iter().all(|e| e.id != 5000));
    let long_14 = out_long.iter().find(|e| e.id == 14).unwrap();
    assert!(long_14.add > short_14.add * 10.0, "expected strong DRY+presence ramp: short={short_14:?} long={long_14:?}");
    assert!(long_14.mul > 1.11 && short_14.mul < 1.01, "expected completion rep ramp: short={short_14:?} long={long_14:?}");

    // Tool calls suppress all context boosts & DRY so code/JSON edits remain intact.
    state.in_tool_call = true;
    build_penalties(&params, &state, &hist_long, &generated, &cfg, &mut out_long);
    assert!(out_long.is_empty(), "tool call should skip DRY & ctx boosts: {out_long:?}");
}

#[test]
fn think_mode_dry_catches_multiline_loops_while_non_think_breaks_on_newline() {
    let sp = SpecialTokenIds::from_tokenizer(&TOKENIZER);
    let nl = TOKENIZER.encode("\n", false).unwrap().get_ids()[0];
    assert!(sp.dry_breakers.contains(&nl));
    assert!(!sp.think_dry_breakers.contains(&nl));

    let params = SamplingParams { dry_multiplier: 0.5, dry_allowed_length: 4, ..Default::default() };
    let cfg = DryConfig::from_params(&params, &sp);
    let generated = [1000u32, 1001, nl, 1002, 1003, 1004, 1000, 1001, nl, 1002, 1003];
    let mut out = Vec::new();

    // Outside <think>, `\n` breaks the trailing suffix to length 2 (< 4), so DRY does not fire.
    let state_normal = SamplingState::new(false, None);
    build_penalties(&params, &state_normal, &generated, &generated, &cfg, &mut out);
    assert!(out.is_empty(), "expected newline break outside <think>: {out:?}");

    // Inside <think>, `\n` is omitted from think_dry_breakers, so the 5-token multi-line loop fires.
    let state_think = SamplingState::new(true, None);
    build_penalties(&params, &state_think, &generated, &generated, &cfg, &mut out);
    let hit = out.iter().find(|e| e.id == 1004).expect("expected multi-line <think> DRY hit");
    assert!((hit.add - 0.5 * 1.75).abs() < 1e-5, "unexpected DRY penalty: {hit:?}");
}

#[test]
fn layered_generation_defaults_precedence() {
    use zinfer::model::arch::GenerationDefaults;
    let base = GenerationDefaults::qwen4_base().overlay(&GenerationDefaults {
        presence_penalty: Some(0.15),
        dry_multiplier: Some(0.35),
        dry_allowed_length: Some(4),
        ..Default::default()
    });
    // Bundle Hua-35B overlay wins over Qwen4 base when env and request omit them.
    let p_bundle = SamplingParams::from_defaults_and_env(&base, &SamplingOverrides::default(), &[]);
    assert_eq!(p_bundle.temperature, 1.0);
    assert_eq!(p_bundle.top_p, 0.95);
    assert_eq!(p_bundle.top_k, 20);
    assert_eq!(p_bundle.presence_penalty, 0.15);
    assert_eq!(p_bundle.dry_multiplier, 0.35);
    assert_eq!(p_bundle.dry_allowed_length, 4);

    // Env overrides bundle; request overrides both.
    let env = [("ZINFER_DEFAULT_PRESENCE_PENALTY", "0.25"), ("ZINFER_DEFAULT_TEMPERATURE", "0.7")];
    let p_req = SamplingParams::from_defaults_and_env(
        &base,
        &SamplingOverrides { temperature: Some(0.4), ..Default::default() },
        &env,
    );
    assert_eq!(p_req.temperature, 0.4);
    assert_eq!(p_req.presence_penalty, 0.25);
    assert_eq!(p_req.dry_multiplier, 0.35);
}
#[test]
fn seeded_sampling_filters() {
    let ids = [9, 7, 3, 1, -1];
    let logits = [2.0, 1.8, 1.0, -3.0, f32::NEG_INFINITY];
    let mut p = SamplingParams { temperature: 0.0, code_temperature: None, top_k: 0, top_p: 1.0, min_p: 0.0, ..Default::default() };
    let mut state = SamplingState::new(false, None);
    let mut rng = SmallRng::seed_from_u64(42);
    assert_eq!(sample_from_topk_candidates(&ids, &logits, &p, &mut state, &mut rng), 9);
    assert_eq!(recommended_gpu_topk(&p, &state), 1);
    p.temperature = 1.0;
    p.top_p = 0.4;
    for _ in 0..32 {
        assert_eq!(sample_from_topk_candidates(&ids, &logits, &p, &mut state, &mut rng), 9);
    }
    p.top_p = 1.0;
    p.min_p = 0.7;
    let picks: Vec<u32> = (0..64).map(|_| sample_from_topk_candidates(&ids, &logits, &p, &mut state, &mut rng)).collect();
    assert!(picks.iter().all(|x| [9, 7].contains(x)) && picks.contains(&9) && picks.contains(&7));
    p.min_p = 0.0;
    p.top_k = 1;
    for _ in 0..32 {
        assert_eq!(sample_from_topk_candidates(&ids, &logits, &p, &mut state, &mut rng), 9);
    }
    p.top_k = 4096;
    assert_eq!(recommended_gpu_topk(&p, &state), MAX_GPU_TOPK);
}

#[test]
fn real_qwen4_tool_grammar_bitmask() {
    let sp = SpecialTokenIds::from_tokenizer(&TOKENIZER);
    let end = sp.tool_call_end.unwrap();
    let env = build_tok_env(TOKENIZER.clone(), end, HUA35B_VOCAB).unwrap();
    let trie = env.tok_trie().clone();
    let registry = ToolGrammarRegistry::new(env, end).unwrap();
    let simulate = |text: &str| {
        let mut m = registry.get_matcher(&tools()).unwrap().unwrap();
        assert!(matches!(m.compute_bitmask(HUA35B_VOCAB, Some(end)), BitmaskOutcome::Inactive));
        m.on_token_sampled(sp.tool_call_start.unwrap(), sp.tool_call_start, Some(end));
        let mut rest = text.as_bytes();
        while !rest.is_empty() {
            let want = TOKENIZER.encode(std::str::from_utf8(rest).unwrap(), false).unwrap().get_ids()[0];
            let tid = match m.compute_bitmask(HUA35B_VOCAB, Some(end)) {
                BitmaskOutcome::Forced(id) => id,
                BitmaskOutcome::Mask(mask) => {
                    let words = mask.as_slice();
                    if words[want as usize / 32] & (1 << (want % 32)) == 0 {
                        return false;
                    }
                    want
                }
                BitmaskOutcome::Inactive => panic!("grammar unexpectedly became dormant"),
            };
            let bytes = trie.decode(&[tid]);
            if tid == end || bytes.is_empty() || !rest.starts_with(&bytes) {
                return false;
            }
            rest = &rest[bytes.len()..];
            m.on_token_sampled(tid, sp.tool_call_start, Some(end));
        }
        assert!(match m.compute_bitmask(HUA35B_VOCAB, Some(end)) {
            BitmaskOutcome::Forced(id) => id == end,
            BitmaskOutcome::Mask(mask) => mask.as_slice()[end as usize / 32] & (1 << (end % 32)) != 0,
            BitmaskOutcome::Inactive => false,
        });
        m.on_token_sampled(end, sp.tool_call_start, Some(end));
        assert!(!m.active);
        true
    };
    assert!(simulate("\n<function=weather>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n"));
    assert!(!simulate("\n<function=other>\n</function>\n"));
    assert!(!simulate("\n<function=weather>\n<parameter=bogus>\ncelsius\n</parameter>\n</function>\n"));
    assert!(!simulate("\n<function=weather>\n<parameter=unit>\nkelvin\n</parameter>\n</function>\n"));
}

const CALLS: &str = "<tool_call>\n<function=weather>\n<parameter=query>\n{\"cities\":[\"Paris\",{\"name\":\"東京\"}]}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=other>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>";

#[test]
fn tool_calls_and_streaming_are_chunk_invariant() {
    let text = format!("<think>Réfléchir</think>\nAnswer: {CALLS}<|im_end|>");
    let (thinking, content) = split_think_and_content(&text);
    assert_eq!(thinking, "Réfléchir");
    let (plain, calls) = parse_qwen_tool_calls(&content);
    assert_eq!(plain, "Answer:");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].name, "weather");
    assert_eq!(serde_json::from_str::<Value>(&calls[0].arguments).unwrap(), json!({"query":{"cities":["Paris",{"name":"東京"}]}}));
    assert_eq!(calls[1].name, "other");
    let expected_calls: Vec<_> = calls.iter().map(|c| (&c.name, &c.arguments)).collect();
    for width in 1..=32 {
        let mut stream = ThinkAndToolStreamParser::new(false);
        let chars: Vec<_> = text.chars().collect();
        let mut deltas = Vec::new();
        for chunk in chars.chunks(width) {
            deltas.extend(stream.feed(&chunk.iter().collect::<String>()));
        }
        deltas.extend(stream.flush());
        let mut reason = String::new();
        let mut plain = String::new();
        let mut seen = Vec::new();
        for d in &deltas {
            match d {
                Delta::Reasoning(s) => reason.push_str(s),
                Delta::Content(s) => plain.push_str(s),
                Delta::ToolCall { index, call } => {
                    assert_eq!(*index, seen.len());
                    seen.push((&call.name, &call.arguments));
                }
            }
        }
        assert_eq!(reason, thinking, "width={width}");
        assert_eq!(plain, "Answer: ", "width={width}");
        assert_eq!(seen, expected_calls, "width={width}");
        assert_eq!(stream.emitted_tool_calls.len(), 2);
    }
}

#[test]
fn loop_extras_errors_and_alias_precedence() {
    let parsed = parse_extra_body(&json!({"num_loops":2,"extra_body":{"num_loops":6,"spec_mode":"mtp","halt_mode":"soft"}})).unwrap();
    assert_eq!(parsed, ExtraBody { num_loops: Some(2), spec_mode: Some(SpecMode::Mtp), halt_mode: Some(HaltMode::Soft), ..Default::default() });
    let adaptive = parse_extra_body(&json!({"tau_p1":-1, "extra_body":{"halt_mode":"auto","tau_p1":3,"tau_p2":2.5}})).unwrap();
    assert_eq!(adaptive.halt_mode, Some(HaltMode::Syndrome));
    assert_eq!(adaptive.tau_p1, Some(-1.));
    assert_eq!(adaptive.tau_p2, Some(2.5));
    let pl = parse_extra_body(&json!({"extra_body":{"halt_mode":"phase_latch","phase_latch_warmup":512,"phase_latch_hard":1536}})).unwrap();
    assert_eq!(pl.halt_mode, Some(HaltMode::PhaseLatch));
    assert_eq!(pl.phase_latch_warmup, Some(512));
    assert_eq!(pl.phase_latch_hard, Some(1536));
    assert!(parse_extra_body(&json!({"extra_body":{"tau_p1":"large"}})).is_err());
    assert_eq!(parse_extra_body(&json!({"loop_cd_omega":0.25,"extra_body":{"loop_cd_omega":0.5}})).unwrap().loop_cd_omega, Some(0.25));
    assert!(parse_extra_body(&json!({"loop_cd_omega":"large"})).is_err());
    for invalid in [json!(0), json!(7), json!(-1), json!(1.5), json!("2"), json!(true)] {
        assert!(parse_extra_body(&json!({"extra_body":{"num_loops":invalid}})).unwrap_err().contains("num_loops"));
    }
    assert!(parse_extra_body(&json!({"halt_mode":"oops"})).is_err());
    assert!(parse_extra_body(&json!({"spec_mode":1})).is_err());
    assert!(parse_extra_body(&json!({"extra_body":[] })).is_err());
    assert_eq!(resolve_num_loops("hua-35b", None, None, 2, 6), 2);
    assert_eq!(resolve_num_loops("hua-35b-fast", None, None, 3, 6), 1);
    assert_eq!(resolve_num_loops("hua-35b-deep", None, None, 1, 2), 2);
    assert_eq!(resolve_num_loops("hua-35b-fast", Some("high"), None, 1, 3), 3);
    assert_eq!(resolve_num_loops("hua-35b-fast", Some("off"), Some(6), 1, 3), 3);
}

#[test]
fn qwen4_template_assistant_tool_and_thinking() {
    let messages = vec![
        json!({"role":"system","content":"System"}),
        json!({"role":"user","content":"Where?"}),
        json!({"role":"assistant","reasoning_content":" Plan ","content":" Answer ","tool_calls":[{"id":"a","function":{"name":"weather","arguments":{"unit":"celsius"}}},{"id":"b","function":{"name":"weather","arguments":{"unit":"fahrenheit"}}}]}),
        json!({"role":"tool","tool_call_id":"b","content":"Second"}),
        json!({"role":"tool","tool_call_id":"a","content":"First"}),
    ];
    let opts = TemplateOptions { enable_thinking: Some(false), add_generation_prompt: true, ..Default::default() };
    let rendered = render(&messages, Some(&tools()), &opts).unwrap();
    assert!(rendered.starts_with("<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n"));
    assert!(rendered.contains("<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"weather\""));
    let tail = "<|im_start|>system\nSystem<|im_end|>\n<|im_start|>user\nWhere?<|im_end|>\n<|im_start|>assistant\n<think>Plan</think>Answer<tool_call>\n<function=weather>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=weather>\n<parameter=unit>\nfahrenheit\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nFirst\n<|im_end|>\n<|im_start|>tool\nSecond\n<|im_end|>\n<|im_start|>assistant\n<think></think>";
    assert!(rendered.ends_with(tail), "{rendered}");
    let opts = TemplateOptions { add_generation_prompt: true, ..Default::default() };
    assert!(render(&messages, None, &opts).unwrap().ends_with("<|im_start|>assistant\n<think>"));
    let opts = TemplateOptions { enable_thinking: Some(false), reasoning_effort: Some("high".into()), ..Default::default() };
    assert!(render(&messages, None, &opts).is_err());
}

#[test]
fn mission48_chat_template_double_think_guard() {
    // 1. Embedded `<think>...</think>` in content with no `reasoning_content`: must render ONCE.
    let msgs_basic = vec![
        json!({"role":"user","content":"Step 1"}),
        json!({"role":"assistant","content":"\n  <think>\n  Plan A \n</think>\n  Answer A  ","tool_calls":[{"id":"c1","function":{"name":"weather","arguments":{"unit":"celsius"}}}]}),
        json!({"role":"tool","tool_call_id":"c1","content":"20C"}),
    ];
    for preserve in [None, Some(true)] {
        let opts = TemplateOptions { preserve_thinking: preserve, add_generation_prompt: true, ..Default::default() };
        let rendered = render(&msgs_basic, Some(&tools()), &opts).unwrap();
        assert!(
            rendered.contains("<|im_start|>assistant\n<think>Plan A</think>Answer A<tool_call>"),
            "preserve={preserve:?} should unwrap embedded <think> once: {rendered}"
        );
        assert!(
            !rendered.contains("<think></think><think>"),
            "must never double-wrap <think>: {rendered}"
        );
    }

    // 2. `preserve_thinking=Some(false)`: strip embedded `<think>...</think>` before `last_user`,
    //    preserve embedded `<think>...</think>` after `last_user`.
    let msgs_multi = vec![
        json!({"role":"user","content":"Turn 1"}),
        json!({"role":"assistant","content":"<think>Old thought</think>\nOld answer"}),
        json!({"role":"user","content":"Turn 2"}),
        json!({"role":"assistant","content":"  <think>New thought</think>New answer"}),
    ];
    let opts_strip = TemplateOptions { preserve_thinking: Some(false), add_generation_prompt: false, ..Default::default() };
    let stripped = render(&msgs_multi, None, &opts_strip).unwrap();
    assert!(
        stripped.contains("<|im_start|>assistant\n<think></think>Old answer<|im_end|>\n"),
        "historical embedded <think> must be stripped when preserve_thinking=false: {stripped}"
    );
    assert!(
        stripped.contains("<|im_start|>assistant\n<think>New thought</think>New answer<|im_end|>\n"),
        "post-last_user embedded <think> must be preserved once: {stripped}"
    );
    assert!(!stripped.contains("Old thought"));
    assert!(!stripped.contains("<think></think><think>"));

    // 3. Empty/whitespace `reasoning_content` or `reasoning` still triggers the guard.
    let msgs_empty_rc = vec![
        json!({"role":"user","content":"Q"}),
        json!({"role":"assistant","reasoning_content":"  \n ","content":"<think>Inner</think>Body"}),
        json!({"role":"assistant","reasoning":"","content":"<think></think>EmptyThinkBody"}),
    ];
    let rendered_empty_rc = render(&msgs_empty_rc, None, &TemplateOptions::default()).unwrap();
    assert!(rendered_empty_rc.contains("<|im_start|>assistant\n<think>Inner</think>Body<|im_end|>\n"));
    assert!(rendered_empty_rc.contains("<|im_start|>assistant\n<think></think>EmptyThinkBody<|im_end|>\n"));
    assert!(!rendered_empty_rc.contains("<think></think><think>"));

    // 4. Explicit non-empty `reasoning_content` takes precedence and leaves `content` untouched.
    let msgs_explicit = vec![
        json!({"role":"user","content":"Q1"}),
        json!({"role":"assistant","reasoning_content":"Explicit","content":"<think>Literal</think>Body"}),
        json!({"role":"user","content":"Q2"}),
    ];
    let r_keep = render(&msgs_explicit, None, &TemplateOptions::default()).unwrap();
    assert!(r_keep.contains("<|im_start|>assistant\n<think>Explicit</think><think>Literal</think>Body<|im_end|>\n"));
    let r_drop = render(&msgs_explicit, None, &TemplateOptions { preserve_thinking: Some(false), ..Default::default() }).unwrap();
    assert!(r_drop.contains("<|im_start|>assistant\n<think></think><think>Literal</think>Body<|im_end|>\n"));

    // 5. Plain content without leading `<think>` and unclosed `<think>` remain unchanged.
    let msgs_plain = vec![
        json!({"role":"user","content":"Q"}),
        json!({"role":"assistant","content":"Plain text with <think>mid</think>"}),
        json!({"role":"assistant","content":"<think>unclosed"}),
    ];
    let r_plain = render(&msgs_plain, None, &TemplateOptions::default()).unwrap();
    assert!(r_plain.contains("<|im_start|>assistant\n<think></think>Plain text with <think>mid</think><|im_end|>\n"));
    assert!(r_plain.contains("<|im_start|>assistant\n<think></think><think>unclosed<|im_end|>\n"));
}

#[test]
fn stochastic_rejection_sampling_preserves_target_distribution_and_100pct_self_accept() {
    let mut rng = SmallRng::seed_from_u64(1337);
    // 1. High-entropy identical distributions (temp=1.0, uniform over 4 tokens):
    // Naive argmax exact-match accepts only 25%; Leviathan/Chen rejection sampling accepts 100%.
    let ids = [10i32, 20, 30, 40];
    let logits = [2.0f32, 2.0, 2.0, 2.0];
    let mut p = Vec::new();
    topk_candidates_to_probs(&ids, &logits, 1.0, 1.0, 0.0, 20, &mut p);
    assert_eq!(p.len(), 4);
    for &(_, prob) in &p {
        assert!((prob - 0.25).abs() < 1e-6);
    }
    let mut accepted_self = 0usize;
    for _ in 0..2000 {
        let d = sample_from_probs_with_u(&p, rand::Rng::random::<f32>(&mut rng));
        let (tok, acc) = rejection_sample_spec(&p, d, &p, &mut rng);
        assert!(acc && tok == d, "p == q must always accept");
        accepted_self += usize::from(acc);
    }
    assert_eq!(accepted_self, 2000);

    // 2. Mismatched distributions with partial support overlap (like 65K draft vocab vs 248K main vocab):
    // Target p has tokens {1:0.45, 2:0.30, 3:0.15, 4:0.10}; Draft q has {1:0.20, 2:0.50, 5:0.30} (missing 3,4; extra 5).
    let target = [(1u32, 0.45f32), (2, 0.30), (3, 0.15), (4, 0.10)];
    let draft = [(1u32, 0.20f32), (2, 0.50), (5, 0.30)];
    let n = 80_000usize;
    let mut counts = [0usize; 6];
    let mut acc_count = 0usize;
    for _ in 0..n {
        let d = sample_from_probs_with_u(&draft, rand::Rng::random::<f32>(&mut rng));
        let (tok, acc) = rejection_sample_spec(&target, d, &draft, &mut rng);
        counts[tok as usize] += 1;
        acc_count += usize::from(acc);
    }
    // Token 5 has p(5)=0 so must NEVER be emitted.
    assert_eq!(counts[5], 0, "zero-probability target token must never be emitted");
    // Expected acceptance rate = sum_x min(p(x), q(x)) = min(0.45,0.20) + min(0.30,0.50) = 0.50.
    let emp_acc = acc_count as f64 / n as f64;
    assert!((emp_acc - 0.50).abs() < 0.01, "expected ~0.50 acceptance, got {emp_acc:.4}");
    // Empirical marginal must match exact target distribution within 4 sigma.
    for &(id, exp_p) in &target {
        let emp_p = counts[id as usize] as f64 / n as f64;
        assert!(
            (emp_p - exp_p as f64).abs() < 0.01,
            "token {id}: expected {exp_p:.4}, got {emp_p:.4}"
        );
    }
}

#[test]
fn qwen4_thinking_off_defaults_and_no_silent_min_p() {
    use zinfer::model::arch::GenerationDefaults;
    use zinfer::sampling::sampler::effective_temp_and_min_p;

    let base = GenerationDefaults::qwen4_base();
    let on = SamplingParams::from_defaults_and_env(&base.for_thinking_mode(true), &SamplingOverrides::default(), &[]);
    assert_eq!(on.temperature, 1.0);
    assert_eq!(on.top_p, 0.95);
    assert_eq!(on.top_k, 20);
    assert_eq!(on.min_p, 0.0);
    assert_eq!(on.presence_penalty, 0.0);
    assert_eq!(on.repetition_penalty, 1.0);

    let off_defaults = base.for_thinking_mode(false);
    let off = SamplingParams::from_defaults_and_env(&off_defaults, &SamplingOverrides::default(), &[]);
    assert_eq!(off.temperature, 0.7);
    assert_eq!(off.top_p, 0.80);
    assert_eq!(off.top_k, 20);
    assert_eq!(off.min_p, 0.0);
    assert_eq!(off.presence_penalty, 1.5);
    assert_eq!(off.repetition_penalty, 1.0);
    assert_eq!(off_defaults.max_position_embeddings, Some(1_048_576));
    assert_eq!(off_defaults.default_max_tokens, Some(131_072));

    // Request override still wins over Thinking-OFF defaults.
    let ov = SamplingOverrides { temperature: Some(0.85), presence_penalty: Some(0.25), ..Default::default() };
    let custom = SamplingParams::from_defaults_and_env(&off_defaults, &ov, &[]);
    assert_eq!(custom.temperature, 0.85);
    assert_eq!(custom.presence_penalty, 0.25);

    // Setting `code_temperature` must NOT silently inject `min_p = 0.03` when `params.min_p == 0.0`.
    let code_p = SamplingParams { temperature: 1.0, code_temperature: Some(0.75), min_p: 0.0, ..Default::default() };
    let st = SamplingState::new(false, None);
    assert_eq!(effective_temp_and_min_p(&code_p, &st), (0.75, 0.0));
}

#[test]
fn stochastic_tree_plan_preserves_target_distribution() {
    use rand::SeedableRng;
    use zinfer::model::spec_drafter::{TreeNode, TreePlan};
    use zinfer::sampling::sampler::sample_from_probs_with_u;

    let mut rng = rand::rngs::SmallRng::seed_from_u64(0xC0FFEE_42);
    let target0 = vec![(10u32, 0.50f32), (20, 0.30), (30, 0.15), (40, 0.05)];
    let target1 = vec![(100u32, 0.60f32), (101, 0.40)];
    let target2 = vec![(200u32, 1.0f32)];
    let target3 = vec![(300u32, 1.0f32)];

    // Multi-child tree rooted at anchor=1 with children 10 (node 1), 20 (node 2), 30 (node 3).
    let plan = TreePlan {
        nodes: vec![
            TreeNode { token: 1, parent: -1, depth: 0, cum_logp: 0.0 },
            TreeNode { token: 10, parent: 0, depth: 1, cum_logp: -0.5 },
            TreeNode { token: 20, parent: 0, depth: 1, cum_logp: -1.0 },
            TreeNode { token: 30, parent: 0, depth: 1, cum_logp: -1.5 },
        ],
        ancestor_mask: vec![0b0001, 0b0011, 0b0101, 0b1001],
    };
    let target_probs = vec![target0.clone(), target1.clone(), target2, target3];
    let n = 40_000usize;
    let mut first_counts = [0usize; 50];
    let mut accept_cnt = 0usize;
    for _ in 0..n {
        let (acc, bonus) = plan.accept_stochastic_path(&target_probs, None, &mut rng);
        let first_tok = if let Some(&cid) = acc.first() {
            accept_cnt += 1;
            plan.nodes[cid].token
        } else {
            bonus
        };
        first_counts[first_tok as usize] += 1;
    }
    // Acceptance rate at depth 1 = p(10)+p(20)+p(30) = 0.95.
    let emp_acc = accept_cnt as f64 / n as f64;
    assert!((emp_acc - 0.95).abs() < 0.01, "tree expected ~0.95 accept, got {emp_acc:.4}");
    for &(id, exp_p) in &target0 {
        let emp_p = first_counts[id as usize] as f64 / n as f64;
        assert!((emp_p - exp_p as f64).abs() < 0.01, "tree token {id}: expected {exp_p:.4}, got {emp_p:.4}");
    }

    // Single-child stochastic chain with explicit draft_probs uses Leviathan/Chen rejection sampling.
    let draft_q = vec![(10u32, 0.25f32), (20, 0.55), (30, 0.20)];
    let mut chain_counts = [0usize; 50];
    for _ in 0..n {
        let d = sample_from_probs_with_u(&draft_q, rand::Rng::random::<f32>(&mut rng));
        let chain = TreePlan::from_chain(1, &[d]);
        let tprobs = vec![target0.clone(), target1.clone()];
        let dprobs = vec![Vec::new(), draft_q.clone()];
        let (acc, bonus) = chain.accept_stochastic_path(&tprobs, Some(&dprobs), &mut rng);
        let first_tok = if let Some(&cid) = acc.first() { chain.nodes[cid].token } else { bonus };
        chain_counts[first_tok as usize] += 1;
    }
    for &(id, exp_p) in &target0 {
        let emp_p = chain_counts[id as usize] as f64 / n as f64;
        assert!((emp_p - exp_p as f64).abs() < 0.01, "chain token {id}: expected {exp_p:.4}, got {emp_p:.4}");
    }
}

