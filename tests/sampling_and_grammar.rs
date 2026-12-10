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
    assert_eq!(p.dry_allowed_length, 6);
    assert_eq!(p.dry_multiplier, 0.0);
    assert_eq!(p.dry_base, 1.75);
    assert_eq!(p.dry_penalty_last_n, 1024);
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
    let cfg = DryConfig::from_params(&SamplingParams { dry_multiplier: 0.35, ..Default::default() }, &sp);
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
    let generated = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 5, 6];
    build_penalties(&params, &state, &generated, &generated, &cfg, &mut out);
    assert_eq!(out.iter().find(|p| p.id == 7).unwrap().add, 0.85);
    state.in_tool_call = true;
    build_penalties(&params, &state, &generated, &generated, &cfg, &mut out);
    assert_eq!(out.iter().find(|p| p.id == 7).unwrap().add, 0.5);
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
