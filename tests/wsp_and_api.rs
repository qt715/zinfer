// WSP state machine
mod wsp {
    use serde_json::json;
    use zinfer::model::wsp::{Steering, WspEngine, WspError, WspGuard, WspState, k_eff_from_raw};

    fn guard() -> WspGuard {
        WspGuard { max_abs: 2.0, max_rel_change: 0.5, max_rank: 2, max_alpha: 1.5, max_snapshots: 2 }
    }

    fn state() -> WspState {
        WspState { m: 2, c: 2, d: 3, k_eff: k_eff_from_raw(&[1.0; 16], 2, 2), b: vec![1.0; 4], steer: None, version: 7 }
    }

    fn engine() -> WspEngine {
        WspEngine::new(state(), guard())
    }

    #[test]
    fn symmetrisation_zeros_entire_diagonal_blocks() {
        let raw: Vec<_> = (0..16).map(|i| i as f32).collect();
        let k = k_eff_from_raw(&raw, 2, 2);
        assert_eq!(k, vec![0.0, 0.0, 5.0, 7.5, 0.0, 0.0, 7.5, 10.0, 5.0, 7.5, 0.0, 0.0, 7.5, 10.0, 0.0, 0.0]);
        let max = f32::MAX;
        assert_eq!(k_eff_from_raw(&[max; 4], 2, 1), vec![0.0, max, max, 0.0]);
    }

    #[test]
    fn patch_modes_apply_relative_changes_after_projection_and_inspect() {
        let mut e = engine();
        let mut raw = vec![1.0; 16];
        raw[2] = 1.5;
        let out = e.apply_patch(&json!({"cram": {"k_raw": raw, "b": vec![1.25; 4]}, "note": "correct bias"})).unwrap();
        assert_eq!(out.version, 8);
        assert!(!out.dry_run);
        assert!(!out.steering);
        assert_eq!(out.rel_change_k, 0.125);
        assert_eq!(out.rel_change_b, 0.25);
        assert_eq!(e.state().k_eff[2], 1.25);
        assert_eq!(e.state().k_eff[8], 1.25);
        // The diagonal blocks in a raw replacement are discarded. The remaining values are projected.
        let mut projected = vec![1.5; 16];
        projected[2] = 1.75;
        projected[8] = 1.25;
        e.apply_patch(&json!({"cram": {"k_eff": projected}})).unwrap();
        assert_eq!(e.state().k_eff, k_eff_from_raw(&[1.5; 16], 2, 2));
        let out = e.apply_patch(&json!({"cram": {"mode": "add", "k_eff": vec![0.25; 16], "b": vec![-0.25; 4]}})).unwrap();
        assert_eq!(out.version, 10);
        assert!((out.rel_change_k - 1.0 / 6.0).abs() < 1e-6);
        assert!((out.rel_change_b - 0.2).abs() < 1e-6);
        assert_eq!(e.state().b, vec![1.0; 4]);
        assert_eq!(e.state().k_eff, k_eff_from_raw(&[1.75; 16], 2, 2));
        let v = e.inspect();
        assert_eq!(v["version"], 10);
        assert_eq!(v["m"], 2);
        assert_eq!(v["c"], 2);
        assert_eq!(v["d"], 3);
        assert_eq!(v["cram"]["symmetric"], true);
        assert_eq!(v["cram"]["zero_blocks"], true);
        assert_eq!(v["cram"]["b_norm"], 2.0);
        assert!((v["cram"]["k_norm"].as_f64().unwrap() - 1.75 * 8.0_f64.sqrt()).abs() < 1e-6);
        assert_eq!(v["steering"], serde_json::Value::Null);
        assert_eq!(v["snapshots"], json!([8, 9]));
        assert_eq!(v["audit_tail"][0]["note"], "correct bias");
    }

    #[test]
    fn invalid_bodies_and_guards_leave_state_and_history_untouched() {
        let mut e = engine();
        let before = e.inspect();
        for payload in [
            json!(null),
            json!({}),
            json!({"dry_run":"yes"}),
            json!({"cram": []}),
            json!({"cram": {"mode":"mul","b":vec![1.0; 4]}}),
            json!({"cram": {"k_raw":vec![1.0; 16],"k_eff":vec![1.0; 16]}}),
            json!({"cram": {"k_eff":vec![1.0; 15]}}),
            json!({"cram": {"b":[1.0]}}),
            json!({"cram": {"b":[1.0, 1.0, "bad", 1.0]}}),
            json!({"steering": {"a":vec![1.0; 3],"b":vec![1.0; 3],"rank":0,"alpha":1.0}}),
            json!({"steering": {"a":vec![1.0; 2],"b":vec![1.0; 3],"rank":1,"alpha":1.0}}),
            json!({"steering": {"a":vec![1.0; 3],"b":vec![1.0; 2],"rank":1,"alpha":1.0}}),
        ] {
            assert!(matches!(e.apply_patch(&payload), Err(WspError::Invalid(_))), "{payload}");
        }
        for payload in [
            json!({"cram": {"b":[1e40, 1.0, 1.0, 1.0]}}),
            json!({"cram": {"b":[2.1, 1.0, 1.0, 1.0]}}),
            json!({"cram": {"k_raw":vec![2.1;16]}}),
            json!({"cram": {"mode":"add","b":[1.1, 0.0, 0.0, 0.0]}}),
            json!({"cram": {"b":vec![0.0;4]}}),
            json!({"cram": {"k_eff":vec![0.0;16]}}),
            json!({"steering": {"a":vec![0.0;9],"b":vec![0.0;9],"rank":3,"alpha":0.0}}),
            json!({"steering": {"a":vec![0.0;3],"b":vec![0.0;3],"rank":1,"alpha":-1.51}}),
            json!({"steering": {"a":vec![0.0;3],"b":vec![0.0;3],"rank":1,"alpha":1e40}}),
            json!({"steering": {"a":vec![2.1;3],"b":vec![0.0;3],"rank":1,"alpha":0.0}}),
            json!({"steering": {"a":vec![0.0;3],"b":vec![-2.1;3],"rank":1,"alpha":0.0}}),
            json!({"cram": {"b":vec![1.1;4]},"steering":{"a":vec![0.0;3],"b":vec![-2.1;3],"rank":1,"alpha":0.0}}),
            json!({"cram": {"b":vec![0.0;4]},"dry_run":true}),
        ] {
            assert!(matches!(e.apply_patch(&payload), Err(WspError::Guard(_))), "{payload}");
        }
        assert_eq!(e.state(), &state());
        assert_eq!(e.inspect(), before);
    }

    #[test]
    fn dry_run_and_steering_set_clear_rollback() {
        let mut e = engine();
        let initial = e.inspect();
        let steer = json!({"rank":2,"a":vec![2.0;6],"b":vec![-2.0;6],"alpha":-1.5});
        let preview = json!({"steering":steer,"cram":{"b":vec![1.5;4]},"dry_run":true,"note":"preview"});
        let result = e.apply_patch(&preview).unwrap();
        assert!(result.dry_run);
        assert!(result.steering);
        assert_eq!(result.rel_change_b, 0.5);
        assert_eq!(result.version, 7);
        assert_eq!(e.state(), &state());
        assert_eq!(e.inspect(), initial);
        let result = e.apply_patch(&json!({"steering":steer})).unwrap();
        assert_eq!(result.version, 8);
        assert_eq!(e.state().steer, Some(Steering { rank: 2, a: vec![2.0; 6], b: vec![-2.0; 6], alpha: -1.5 }));
        let inspect = e.inspect();
        assert_eq!(inspect["steering"]["rank"], 2);
        assert_eq!(inspect["steering"]["alpha"], -1.5);
        assert_eq!(inspect["steering"]["a_norm"].as_f64().unwrap(), 24.0_f64.sqrt());
        let result = e.apply_patch(&json!({"steering":null})).unwrap();
        assert_eq!(result.version, 9);
        assert!(!result.steering);
        assert_eq!(e.state().steer, None);
        assert_eq!(e.rollback(&json!({})).unwrap(), 10);
        assert_eq!(e.state().steer.as_ref().unwrap().rank, 2);
        assert_eq!(e.rollback(&json!({"version":7})).unwrap(), 11);
        assert_eq!(e.state().steer, None);
    }

    #[test]
    fn snapshot_ring_and_monotonic_versions() {
        let mut e = engine();
        assert!(matches!(e.rollback(&json!({})), Err(WspError::NotFound(_))));
        for i in 1..=3 {
            e.apply_patch(&json!({"cram":{"b":vec![1.0 + 0.1 * i as f32;4]}})).unwrap();
        }
        assert_eq!(e.inspect()["snapshots"], json!([8, 9]));
        assert!(matches!(e.rollback(&json!({"version":7})), Err(WspError::NotFound(_))));
        assert!(matches!(e.rollback(&json!({"version":-1})), Err(WspError::Invalid(_))));
        assert_eq!(e.version(), 10);
        assert_eq!(e.rollback(&json!({})).unwrap(), 11);
        assert_eq!(e.state().b, vec![1.2; 4]);
        assert_eq!(e.rollback(&json!({"version":8})).unwrap(), 12);
        assert_eq!(e.state().b, vec![1.1; 4]);
        assert_eq!(e.inspect()["audit_tail"][4]["restored_version"], 8);
        assert_eq!(e.apply_patch(&json!({"cram":{"b":vec![1.25;4]}})).unwrap().version, 13);
        assert_eq!(e.inspect()["snapshots"], json!([9, 12]));
        let mut no_snapshots = WspEngine::new(state(), WspGuard { max_snapshots: 0, ..guard() });
        no_snapshots.apply_patch(&json!({"cram":{"b":vec![1.25;4]}})).unwrap();
        assert_eq!(no_snapshots.inspect()["snapshots"], json!([]));
        assert!(matches!(no_snapshots.rollback(&json!({})), Err(WspError::NotFound(_))));
    }
}

// SQLite persistence
mod persistence {
    use serde_json::json;
    use zinfer::server::persistence::{Store, fnmatch};

    #[test]
    fn preferences_match_globs_and_update_counts() {
        let store = Store::in_memory().unwrap();
        let first = store.add_preference("editing", "src/*.[rt]s", "confirm", "Review before edit").unwrap();
        let second = store.add_preference("editing", "src/*.[rt]s", "allow", "Review before edit").unwrap();
        assert_eq!(first, second);
        store.add_preference("network", "unrelated", "deny", "").unwrap();
        assert!(store.add_preference("editing", "*.rs", "unknown", "").is_err());
        let matched = store.match_preferences("Open 'SRC/parser.RS'").unwrap();
        assert_eq!(matched[0].id, first);
        assert_eq!(matched[0].policy, "allow");
        assert_eq!(store.list_preferences().unwrap().iter().find(|p| p.id == first).unwrap().match_count, 1);
        assert!(store.match_preferences("astronomy").unwrap().is_empty());
        for (name, pattern, expected) in [
            ("src/parser.rs", "src/*.[rt]s", true),
            ("foo.rs", "*.?s", true),
            ("foo.ts", "*.[!t]s", false),
            ("a[", "a[", true),
            ("foo.rs", "*.RS", false),
            ("", "**", true),
            ("foo.rs", "f*[a-z].rs", true),
            ("abcabcxyz", "*abc*abc*x?z", true),
        ] {
            assert_eq!(fnmatch(name, pattern), expected, "{name} vs {pattern}");
        }
    }

    #[test]
    fn playbook_search_counts_hits_then_recency() {
        let store = Store::in_memory().unwrap();
        let high = store.add_playbook_entry("Rust parser", "Implement rust parser", &["rust".into(), "parser".into()]).unwrap();
        let low = store.add_playbook_entry("Rust", "only one result", &["other".into()]).unwrap();
        let latest = store.add_playbook_entry("Different", "text", &["parser".into()]).unwrap();
        let other = store.add_playbook_entry("Disk 100% busy", "unrelated", &[]).unwrap();
        let found = store.search_playbook("rust parser", 2).unwrap();
        assert_eq!(found.iter().map(|e| e.id).collect::<Vec<_>>(), vec![high, latest]);
        assert_eq!(found[0].tags, vec!["rust", "parser"]);
        assert_eq!(store.search_playbook("RUST parser", 10).unwrap().iter().map(|e| e.id).collect::<Vec<_>>(), vec![high, latest, low]);
        assert_eq!(store.search_playbook("%", 10).unwrap()[0].id, other);
        assert!(store.search_playbook("missing", 10).unwrap().is_empty());
        assert_eq!(store.search_playbook("rust", 0).unwrap().len(), 0);
        assert_eq!(store.search_playbook("", 2).unwrap().iter().map(|e| e.id).collect::<Vec<_>>(), vec![other, latest]);
        assert_eq!(store.list_playbook().unwrap().iter().map(|e| e.id).collect::<Vec<_>>(), vec![other, latest, low, high]);
    }

    #[test]
    fn audit_log_roundtrip() {
        let store = Store::in_memory().unwrap();
        let patch = json!({"note":"changed bias","rel_change_b":0.25});
        let rollback = json!({"restored_version":0});
        let p = store.log_wsp_event(1, "patch", &patch).unwrap();
        let r = store.log_wsp_event(2, "rollback", &rollback).unwrap();
        let audit = store.wsp_audit(10).unwrap();
        assert_eq!(audit[0].id, r);
        assert_eq!(audit[0].version, 2);
        assert_eq!(audit[0].action, "rollback");
        assert_eq!(audit[0].detail, rollback);
        assert_eq!(audit[1].id, p);
        assert_eq!(audit[1].version, 1);
        assert_eq!(audit[1].action, "patch");
        assert_eq!(audit[1].detail, patch);
        assert_eq!(store.wsp_audit(1).unwrap(), audit[..1]);
    }

    #[test]
    fn file_store_can_reopen_all_tables() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("store.sqlite");
        let store = Store::open(&path).unwrap();
        let p = store.add_preference("test", "rust", "confirm", "").unwrap();
        let e = store.add_playbook_entry("Rust", "Result", &["tag".into()]).unwrap();
        let r = store.log_wsp_event(1, "patch", &json!({"note":"test"})).unwrap();
        drop(store);
        let store = Store::open(&path).unwrap();
        assert_eq!(store.list_preferences().unwrap()[0].id, p);
        assert_eq!(store.list_playbook().unwrap()[0].id, e);
        assert_eq!(store.wsp_audit(1).unwrap()[0].id, r);
    }
}

// HTTP API route tests follow.

// ---------------------------------------------------------------------------------------------
// OpenAI-compatible HTTP contract (axum router over the batcher with the CPU mock runner)
// ---------------------------------------------------------------------------------------------
mod common;

mod http {
    use super::common::{self, MockLog, MockRunner};
    use axum::body::{Body, to_bytes};
    use axum::http::{Request, StatusCode};
    use parking_lot::Mutex;
    use serde_json::{Value, json};
    use std::sync::Arc;
    use tower::ServiceExt;
    use zinfer::model::arch::{HaltMode, SpecMode};
    use zinfer::model::wsp::{SharedWsp, WspEngine, WspGuard, WspState, k_eff_from_raw};
    use zinfer::sampling::SpecialTokenIds;
    use zinfer::scheduler::batcher::{BatcherConfig, BatcherHandle};
    use zinfer::server::persistence::Store;
    use zinfer::server::{self, AppState, ServerConfig};

    const REPLY: &str = "<tool_call>\n<function=weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";

    fn app(reply: &str, with_wsp: bool) -> (Arc<AppState>, Arc<Mutex<MockLog>>) {
        let tok = common::tokenizer();
        let im_end = tok.token_to_id("<|im_end|>").unwrap();
        let (runner, log) = MockRunner::new(&common::encode(reply), im_end, 256, 4);
        let wsp: Option<SharedWsp> = with_wsp.then(|| {
            let state = WspState { m: 2, c: 2, d: 4, k_eff: k_eff_from_raw(&[0.5; 16], 2, 2), b: vec![0.1; 4], steer: None, version: 0 };
            let guard = WspGuard { max_abs: 10.0, max_rel_change: 0.9, max_rank: 4, max_alpha: 2.0, max_snapshots: 4 };
            Arc::new(Mutex::new(WspEngine::new(state, guard)))
        });
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops = server::stop_token_ids(&tok, 248_044);
        let batcher = BatcherHandle::spawn(
            move || Ok(runner),
            BatcherConfig { prefill_chunk: 128, seed: Some(3) },
            tok.clone(),
            specials,
            stops,
            wsp.clone(),
        )
        .unwrap();
        let cfg = ServerConfig {
            model_name: "hua-35b".into(),
            max_ctx: 4096,
            default_loops: 3,
            max_loops: 3,
            default_halt: HaltMode::Off,
            default_spec: SpecMode::Off,
            tau_p1: zinfer::model::workspace::TAU_P1,
            tau_p2: zinfer::model::workspace::TAU_P2,
            ..ServerConfig::default()
        };
        let store = Arc::new(Store::in_memory().unwrap());
        (server::app_state(cfg, batcher, tok, None, Some(store), wsp, None, 248_044), log)
    }

    async fn call(st: &Arc<AppState>, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Vec<u8>) {
        let req = Request::builder().method(method).uri(uri).header("content-type", "application/json");
        let req = req.body(body.map_or_else(Body::empty, |b| Body::from(b.to_string()))).unwrap();
        let resp = server::router(st.clone()).oneshot(req).await.unwrap();
        let status = resp.status();
        (status, to_bytes(resp.into_body(), usize::MAX).await.unwrap().to_vec())
    }

    async fn call_json(st: &Arc<AppState>, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
        let (s, b) = call(st, method, uri, body).await;
        (s, serde_json::from_slice(&b).unwrap_or(Value::Null))
    }

    fn chat(extra: Value) -> Value {
        let mut b = json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false},
        });
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        b
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn health_models_and_metrics() {
        let (st, _) = app("Hello there", false);
        let (s, v) = call_json(&st, "GET", "/health", None).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(v["status"], "ok");
        assert_eq!(v["engine_info"]["mock"], true);
        assert_eq!(v["tau_p1"], json!(zinfer::model::workspace::TAU_P1));
        assert_eq!(v["tau_p2"], json!(zinfer::model::workspace::TAU_P2));
        assert_eq!(v["wsp_enabled"], false);
        let (_, v) = call_json(&st, "GET", "/v1/models", None).await;
        let ids: Vec<&str> = v["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
        assert!(ids.contains(&"hua-35b") && ids.contains(&"hua-35b-fast"));
        call_json(&st, "POST", "/v1/chat/completions", Some(chat(json!({})))).await;
        let (s, b) = call(&st, "GET", "/metrics", None).await;
        assert_eq!(s, StatusCode::OK);
        let text = String::from_utf8(b).unwrap();
        assert!(text.contains("zinfer_requests_total 1"), "{text}");
        assert!(text.contains("# TYPE zinfer_completion_tokens_total counter"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn chat_completion_parses_tool_calls_and_honours_extra_body() {
        let (st, log) = app(REPLY, false);
        let body = chat(
            json!({"tools": [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
                                 "extra_body": {"num_loops": 2, "halt_mode": "soft", "spec_mode": "loopmax"}}),
        );
        let (s, v) = call_json(&st, "POST", "/v1/chat/completions", Some(body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let choice = &v["choices"][0];
        assert_eq!(choice["finish_reason"], "tool_calls");
        let call = &choice["message"]["tool_calls"][0];
        assert_eq!(call["function"]["name"], "weather");
        assert_eq!(serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(), json!({"city": "Paris"}));
        assert_eq!(v["zinfer_metrics"]["loops_executed"], 2);
        assert_eq!(v["zinfer_metrics"]["halt_mode"], "soft");
        assert_eq!(v["zinfer_metrics"]["spec_mode"], "loopmax");
        assert_eq!(v["zinfer_metrics"]["avg_passes"], 2.0);
        assert!(v["zinfer_metrics"]["pass_counts"][1].as_u64().unwrap() > 0);
        assert!(v["usage"]["completion_tokens"].as_u64().unwrap() > 5);
        assert!(log.lock().loops_seen.contains(&2));

        for bad in [json!({"extra_body": {"num_loops": 9}}), json!({"extra_body": {"halt_mode": "maybe"}}), json!({"temperature": 7})] {
            let (s, _) = call_json(&st, "POST", "/v1/chat/completions", Some(chat(bad))).await;
            assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
        }
        let (s, _) = call_json(&st, "POST", "/v1/chat/completions", Some(json!({"messages": []}))).await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn streaming_sse_reassembles_the_reply() {
        let (st, _) = app("Streaming works fine", false);
        let (s, b) = call(&st, "POST", "/v1/chat/completions", Some(chat(json!({"stream": true})))).await;
        assert_eq!(s, StatusCode::OK);
        let text = String::from_utf8(b).unwrap();
        assert!(text.trim_end().ends_with("data: [DONE]"));
        let mut content = String::new();
        let mut finish = None;
        for line in text.lines().filter_map(|l| l.strip_prefix("data: ")).filter(|l| *l != "[DONE]") {
            let v: Value = serde_json::from_str(line).unwrap();
            let c = &v["choices"][0];
            content.push_str(c["delta"]["content"].as_str().unwrap_or(""));
            if let Some(f) = c["finish_reason"].as_str() {
                finish = Some(f.to_string());
            }
        }
        assert_eq!(content, "Streaming works fine");
        assert_eq!(finish.as_deref(), Some("stop"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn wsp_routes_patch_rollback_and_reach_the_worker() {
        let (st, log) = app("ok then", true);
        let (s, v) = call_json(&st, "GET", "/v1/wsp/inspect", None).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(v["version"], 0);
        let (s, v) = call_json(&st, "POST", "/v1/wsp/patch", Some(json!({"cram": {"b": [0.12, 0.1, 0.1, 0.1]}, "note": "nudge"}))).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let version = v["outcome"]["version"].as_u64().unwrap();
        assert!(version >= 1);
        let (s, _) = call_json(&st, "POST", "/v1/wsp/patch", Some(json!({"cram": {"b": [1e9, 0, 0, 0]}}))).await;
        assert_eq!(s, StatusCode::CONFLICT, "guards reject out-of-range values");
        let (s, _) = call_json(&st, "POST", "/v1/wsp/patch", Some(json!({"cram": {"b": [1.0]}}))).await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
        let (s, _) = call_json(&st, "POST", "/v1/wsp/rollback", Some(json!({"version": 12345}))).await;
        assert_eq!(s, StatusCode::NOT_FOUND);
        let (s, v) = call_json(&st, "POST", "/v1/wsp/rollback", Some(json!({}))).await;
        assert_eq!(s, StatusCode::OK);
        assert!(v["version"].as_u64().unwrap() > version);
        let (_, v) = call_json(&st, "GET", "/v1/wsp/inspect", None).await;
        assert!(v["persisted_audit"].as_array().unwrap().len() >= 2);
        // The worker uploads new versions between steps (also while idle).
        for _ in 0..100 {
            if log.lock().wsp_versions.iter().any(|&x| x >= version) {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
        assert!(log.lock().wsp_versions.iter().any(|&x| x >= version), "worker never applied the patched WSP state");

        let (st2, _) = app("ok then", false);
        let (s, _) = call_json(&st2, "GET", "/v1/wsp/inspect", None).await;
        assert_eq!(s, StatusCode::NOT_FOUND);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn preferences_and_playbook_routes() {
        let (st, _) = app("fine", false);
        let (s, _) = call_json(&st, "POST", "/preferences", Some(json!({"pattern": "*.rs", "note": "rustfmt first"}))).await;
        assert_eq!(s, StatusCode::OK);
        let (_, v) = call_json(&st, "GET", "/preferences", None).await;
        assert_eq!(v["preferences"].as_array().unwrap().len(), 1);
        let (s, _) =
            call_json(&st, "POST", "/v1/playbook", Some(json!({"title": "CUDA graphs", "body": "capture decode", "tags": ["perf"]}))).await;
        assert_eq!(s, StatusCode::OK);
        let (_, v) = call_json(&st, "GET", "/v1/playbook?q=capture", None).await;
        assert_eq!(v["entries"][0]["title"], "CUDA graphs");
        let (s, _) = call_json(&st, "POST", "/v1/playbook", Some(json!({"title": "x"}))).await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
    }

    #[test]
    fn parse_and_render_preserve_parameter_order_and_raw_json_content() {
        let raw = "<tool_call>\n<function=write>\n<parameter=path>\npackage.json\n</parameter>\n<parameter=content>\n{\n  \"name\": \"app\",\n  \"private\": true\n}\n</parameter>\n<parameter=i>\nWriting package.json\n</parameter>\n</function>\n</tool_call>";
        let (plain, calls) = zinfer::server::openai::parse_qwen_tool_calls(raw);
        assert!(plain.is_empty());
        assert_eq!(calls.len(), 1);
        let msg = json!({
            "role": "assistant",
            "reasoning_content": "Plan",
            "content": "",
            "tool_calls": [calls[0].to_json()],
        });
        let prep = zinfer::server::openai::extract_multimodal_messages(&[msg]);
        let opts = zinfer::server::chat_template::TemplateOptions { enable_thinking: Some(true), ..Default::default() };
        let rendered = zinfer::server::chat_template::render(&prep.messages, None, &opts).unwrap();
        let p_path = rendered.find("<parameter=path>").unwrap();
        let p_cont = rendered.find("<parameter=content>").unwrap();
        let p_i = rendered.find("<parameter=i>").unwrap();
        assert!(p_path < p_cont && p_cont < p_i, "parameter order mutated: {rendered}");
        assert!(rendered.contains("{\n  \"name\": \"app\",\n  \"private\": true\n}"), "JSON content minified: {rendered}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ncm_learned_halt_closes_think_and_reports_metrics() {
        let tok = common::tokenizer();
        let im_end = tok.token_to_id("<|im_end|>").unwrap();
        let think_reply = "Let us carefully analyze every step of the problem in detail before giving an answer.";
        let (mut runner, log) = MockRunner::new(&common::encode(think_reply), im_end, 256, 4);
        runner.ncm_p_halt = Some(0.92);
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops = server::stop_token_ids(&tok, 248_044);
        let batcher = BatcherHandle::spawn(
            move || Ok(runner),
            BatcherConfig { prefill_chunk: 128, seed: Some(7) },
            tok.clone(),
            specials,
            stops,
            None,
        )
        .unwrap();
        let cfg = ServerConfig {
            model_name: "hua-35b".into(),
            max_ctx: 4096,
            default_loops: 1,
            max_loops: 3,
            default_halt: HaltMode::Off,
            default_spec: SpecMode::Mtp,
            tau_p1: zinfer::model::workspace::TAU_P1,
            tau_p2: zinfer::model::workspace::TAU_P2,
            ..ServerConfig::default()
        };
        let st = server::app_state(cfg, batcher, tok, None, None, None, None, 248_044);
        let body = json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "Solve 2+2"}],
            "temperature": 0.0,
            "max_tokens": 32,
            "ncm_enabled": true,
            "ncm_halt_thresh": 0.75,
            "ncm_min_think_tokens": 4,
            "chat_template_kwargs": {"enable_thinking": true}
        });
        let (s, v) = call_json(&st, "POST", "/v1/chat/completions", Some(body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let m = &v["zinfer_metrics"];
        assert_eq!(m["ncm_halted"], true, "expected learned NCM halt: {m}");
        assert_eq!(m["soft_cold_stopped"], false, "soft_cold_stop should be suppressed when NCM halting is active: {m}");
        assert!(m["ncm_steps"].as_u64().unwrap() >= 4, "expected >=4 NCM steps: {m}");
        assert_eq!(m["ncm_inject_steps"], m["ncm_steps"], "default drift_thresh=0.0 should inject every NCM step: {m}");
        assert!((m["ncm_last_p_halt"].as_f64().unwrap() - 0.92).abs() < 1e-4, "unexpected ncm_last_p_halt: {m}");
        let inject_calls = log.lock().ncm_inject_calls;
        assert!(
            inject_calls >= 1 && inject_calls < m["ncm_inject_steps"].as_u64().unwrap() as usize,
            "expected MTP-batched forward_soft_ncm calls (1 <= {inject_calls} < ncm_inject_steps={})",
            m["ncm_inject_steps"]
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ncm_conv_var_gates_halt_and_drift_gates_injection_with_metrics() {
        use anyhow::Result;
        use zinfer::scheduler::batcher::{
            ConfidenceStats, ForwardOut, LogitsSource, ModelRunner, MtpSeq, NcmStepTelemetry,
            RowRequest, RowResult, StepOptions, StepSeq,
        };
        use zinfer::scheduler::pool::PoolBackend;
        use zinfer::scheduler::radix::CkptBackend;

        struct TelemetryMock {
            inner: MockRunner,
            schedule: Vec<NcmStepTelemetry>,
            step: usize,
        }
        impl CkptBackend for TelemetryMock {
            fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.save_to_gpu(gpu_slot, seq_slot) }
            fn save_prefix_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize, prefix_idx: usize) -> Result<()> { self.inner.save_prefix_to_gpu(gpu_slot, seq_slot, prefix_idx) }
            fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> Result<()> { self.inner.demote_gpu_to_cpu(gpu_slot, cpu_slot) }
            fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.restore_from_gpu(gpu_slot, seq_slot) }
            fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.restore_from_cpu(cpu_slot, seq_slot) }
            fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> Result<()> { self.inner.promote_from_seq(seq_slot, gpu_slot) }
        }
        impl PoolBackend for TelemetryMock {
            fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> { self.inner.set_block_table(slot, start, blocks) }
            fn zero_recurrent(&mut self, slot: usize) -> Result<()> { self.inner.zero_recurrent(slot) }
        }
        impl ModelRunner for TelemetryMock {
            fn max_seqs(&self) -> usize { self.inner.max_seqs() }
            fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
            fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
            fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
            fn vocab_size(&self) -> usize { self.inner.vocab_size() }
            fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
            fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
            fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
            fn max_loops(&self) -> usize { self.inner.max_loops() }
            fn default_loops(&self) -> usize { self.inner.default_loops() }
            fn has_mtp(&self) -> bool { self.inner.has_mtp() }
            fn has_ncm(&self) -> bool { true }
            fn can_snapshot(&self) -> bool { self.inner.can_snapshot() }
            fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> { self.inner.forward(seqs, opts) }
            fn forward_soft(&mut self, seqs: &[StepSeq<'_>], soft: &[Option<&[(u32, f32)]>], opts: &StepOptions) -> Result<ForwardOut> {
                self.inner.forward_soft(seqs, soft, opts)
            }
            fn forward_soft_ncm(
                &mut self,
                seqs: &[StepSeq<'_>],
                soft: &[Option<&[(u32, f32)]>],
                ncm_inject: &[bool],
                opts: &StepOptions,
            ) -> Result<ForwardOut> {
                self.inner.forward_soft_ncm(seqs, soft, ncm_inject, opts)
            }
            fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
                self.inner.process_logits(src, reqs)
            }
            fn process_logits_with_ncm_telemetry(
                &mut self,
                src: LogitsSource,
                reqs: &[RowRequest<'_>],
                ncm_slots: &[Option<usize>],
            ) -> Result<Vec<(RowResult, Option<ConfidenceStats>, Option<NcmStepTelemetry>)>> {
                let base = self.inner.process_logits_with_confidence(src, reqs)?;
                let mut out = Vec::with_capacity(base.len());
                for ((r, c), slot_opt) in base.into_iter().zip(ncm_slots.iter()) {
                    let t = if slot_opt.is_some() {
                        let idx = self.step.min(self.schedule.len() - 1);
                        self.step += 1;
                        Some(self.schedule[idx])
                    } else {
                        None
                    };
                    out.push((r, c, t));
                }
                Ok(out)
            }
            fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()> { self.inner.mtp_extend(seqs) }
            fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> { self.inner.mtp_step(slots, tokens, positions) }
            fn snapshot(&mut self, slot: usize) -> Result<()> { self.inner.snapshot(slot) }
            fn restore(&mut self, slot: usize) -> Result<()> { self.inner.restore(slot) }
            fn apply_wsp(&mut self, state: &WspState) -> Result<()> { self.inner.apply_wsp(state) }
            fn info(&self) -> Value { self.inner.info() }
        }

        let tok = common::tokenizer();
        let im_end = tok.token_to_id("<|im_end|>").unwrap();
        let think_reply = "Let us carefully analyze every step of the problem in detail before giving an answer.";
        let think_ids = common::encode(think_reply);
        let period_pos = think_ids.iter().position(|&id| tok.decode(&[id], false).is_ok_and(|s| s.contains('.'))).unwrap();
        assert!(period_pos >= 8, "expected sentence boundary after >=8 tokens, got {period_pos}");
        let (inner, log) = MockRunner::new(&think_ids, im_end, 256, 4);
        // With ncm_halt_thresh=0.75, ncm_min_think_tokens=2, ncm_conv_var_thresh=0.20, ncm_drift_inject_thresh=0.30,
        // and >=8-token streak hysteresis + clean sentence boundary:
        // - steps 0..period_pos: p_halt=0.95 builds streak >= 8, but conv_var > 0.20 BLOCKS halt;
        //   only step 0 (ncm_steps==0) and step 2 (drift=0.50 >= 0.30) inject (#1, #2).
        // - step period_pos (the `.` token): conv_var=0.15 <= 0.20 -> HALT REQUESTED and closes cleanly right after `.`!
        let mut schedule: Vec<NcmStepTelemetry> = (0..period_pos)
            .map(|i| NcmStepTelemetry {
                p_halt: 0.95,
                drift_energy: match i {
                    0 => 0.00,
                    2 => 0.50,
                    _ => 0.10,
                },
                conv_var: if i == 0 { 1.00 } else { 0.45 },
                surprise_energy: 0.10,
                ebm_energy: 0.0,
                cram_energy: 0.0,
            })
            .collect();
        schedule.push(NcmStepTelemetry {
            p_halt: 0.95,
            drift_energy: 0.05,
            conv_var: 0.15,
            surprise_energy: 0.08,
            ebm_energy: 0.0,
            cram_energy: 0.0,
        });
        let expected_mean: f64 = schedule.iter().map(|t| t.drift_energy as f64).sum::<f64>() / schedule.len() as f64;
        let expected_steps = period_pos + 1;
        let runner = TelemetryMock { inner, schedule, step: 0 };
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops = server::stop_token_ids(&tok, 248_044);
        let batcher = BatcherHandle::spawn(
            move || Ok(runner),
            BatcherConfig { prefill_chunk: 128, seed: Some(7) },
            tok.clone(),
            specials,
            stops,
            None,
        )
        .unwrap();
        let cfg = ServerConfig {
            model_name: "hua-35b".into(),
            max_ctx: 4096,
            default_loops: 1,
            max_loops: 3,
            default_halt: HaltMode::Off,
            default_spec: SpecMode::Mtp,
            tau_p1: zinfer::model::workspace::TAU_P1,
            tau_p2: zinfer::model::workspace::TAU_P2,
            ..ServerConfig::default()
        };
        let st = server::app_state(cfg, batcher, tok, None, None, None, None, 248_044);
        let body = json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "Solve 2+2"}],
            "temperature": 0.0,
            "max_tokens": 32,
            "ncm_enabled": true,
            "ncm_halt_thresh": 0.75,
            "ncm_min_think_tokens": 2,
            "ncm_conv_var_thresh": 0.20,
            "ncm_drift_inject_thresh": 0.30,
            "chat_template_kwargs": {"enable_thinking": true}
        });
        let (s, v) = call_json(&st, "POST", "/v1/chat/completions", Some(body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let m = &v["zinfer_metrics"];
        assert_eq!(m["ncm_halted"], true, "expected halt once conv_var <= thresh: {m}");
        assert_eq!(m["ncm_steps"], expected_steps, "conv_var should block premature halts until step {period_pos} and close cleanly after `.`: {m}");
        assert_eq!(m["ncm_inject_steps"], 2, "drift_thresh should inject only at step 0 and step 2: {m}");
        assert_eq!(log.lock().ncm_inject_calls, 2, "forward_soft_ncm should only inject on the 2 selected steps");
        assert!((m["ncm_last_p_halt"].as_f64().unwrap() - 0.95).abs() < 1e-4, "unexpected ncm_last_p_halt: {m}");
        assert!((m["ncm_last_drift_energy"].as_f64().unwrap() - 0.05).abs() < 1e-4, "unexpected ncm_last_drift_energy: {m}");
        assert!((m["ncm_last_conv_var"].as_f64().unwrap() - 0.15).abs() < 1e-4, "unexpected ncm_last_conv_var: {m}");
        assert!(
            (m["ncm_mean_drift_energy"].as_f64().unwrap() - expected_mean).abs() < 1e-4,
            "unexpected ncm_mean_drift_energy (expected {expected_mean}): {m}"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ncm_discrete_mode_uses_crisp_embeddings_without_soft_blending() {
        use anyhow::Result;
        use zinfer::scheduler::batcher::{
            ConfidenceStats, ForwardOut, LogitsSource, ModelRunner, MtpSeq, NcmStepTelemetry,
            RowRequest, RowResult, StepOptions, StepSeq,
        };
        use zinfer::scheduler::pool::PoolBackend;
        use zinfer::scheduler::radix::CkptBackend;

        struct SpyMock {
            inner: MockRunner,
            calls: Arc<Mutex<Vec<(bool, bool)>>>, // (had_soft_pairs, had_ncm_inject)
        }
        impl CkptBackend for SpyMock {
            fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.save_to_gpu(gpu_slot, seq_slot) }
            fn save_prefix_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize, prefix_idx: usize) -> Result<()> { self.inner.save_prefix_to_gpu(gpu_slot, seq_slot, prefix_idx) }
            fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> Result<()> { self.inner.demote_gpu_to_cpu(gpu_slot, cpu_slot) }
            fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.restore_from_gpu(gpu_slot, seq_slot) }
            fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.restore_from_cpu(cpu_slot, seq_slot) }
            fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> Result<()> { self.inner.promote_from_seq(seq_slot, gpu_slot) }
        }
        impl PoolBackend for SpyMock {
            fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> { self.inner.set_block_table(slot, start, blocks) }
            fn zero_recurrent(&mut self, slot: usize) -> Result<()> { self.inner.zero_recurrent(slot) }
        }
        impl ModelRunner for SpyMock {
            fn max_seqs(&self) -> usize { self.inner.max_seqs() }
            fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
            fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
            fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
            fn vocab_size(&self) -> usize { self.inner.vocab_size() }
            fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
            fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
            fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
            fn max_loops(&self) -> usize { self.inner.max_loops() }
            fn default_loops(&self) -> usize { self.inner.default_loops() }
            fn has_mtp(&self) -> bool { self.inner.has_mtp() }
            fn has_ncm(&self) -> bool { true }
            fn can_snapshot(&self) -> bool { self.inner.can_snapshot() }
            fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> { self.inner.forward(seqs, opts) }
            fn forward_soft(&mut self, seqs: &[StepSeq<'_>], soft: &[Option<&[(u32, f32)]>], opts: &StepOptions) -> Result<ForwardOut> {
                self.inner.forward_soft(seqs, soft, opts)
            }
            fn forward_soft_ncm(
                &mut self,
                seqs: &[StepSeq<'_>],
                soft: &[Option<&[(u32, f32)]>],
                ncm_inject: &[bool],
                opts: &StepOptions,
            ) -> Result<ForwardOut> {
                let mut log = self.calls.lock();
                for (s, &inj) in soft.iter().zip(ncm_inject.iter()) {
                    log.push((s.is_some(), inj));
                }
                self.inner.forward_soft_ncm(seqs, soft, ncm_inject, opts)
            }
            fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
                self.inner.process_logits(src, reqs)
            }
            fn process_logits_with_ncm_telemetry(
                &mut self,
                src: LogitsSource,
                reqs: &[RowRequest<'_>],
                ncm_slots: &[Option<usize>],
            ) -> Result<Vec<(RowResult, Option<ConfidenceStats>, Option<NcmStepTelemetry>)>> {
                let base = self.inner.process_logits_with_confidence(src, reqs)?;
                Ok(base
                    .into_iter()
                    .zip(ncm_slots.iter())
                    .map(|((r, c), s)| {
                        (
                            r,
                            c,
                            s.map(|_| NcmStepTelemetry { p_halt: 0.91, drift_energy: 0.25, conv_var: 0.10, surprise_energy: 0.12, ebm_energy: 0.0, cram_energy: 0.0 }),
                        )
                    })
                    .collect())
            }
            fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()> { self.inner.mtp_extend(seqs) }
            fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> { self.inner.mtp_step(slots, tokens, positions) }
            fn snapshot(&mut self, slot: usize) -> Result<()> { self.inner.snapshot(slot) }
            fn restore(&mut self, slot: usize) -> Result<()> { self.inner.restore(slot) }
            fn apply_wsp(&mut self, state: &WspState) -> Result<()> { self.inner.apply_wsp(state) }
            fn info(&self) -> Value { self.inner.info() }
        }

        let tok = common::tokenizer();
        let im_end = tok.token_to_id("<|im_end|>").unwrap();
        let think_reply = "Let us carefully analyze every step of the problem in detail before giving an answer.";
        let think_ids = common::encode(think_reply);
        let expected_steps = think_ids
            .iter()
            .position(|&id| tok.decode(&[id], false).is_ok_and(|s| s.contains('.')))
            .unwrap()
            + 1;
        assert!(expected_steps >= 8, "expected sentence boundary after >=8 tokens, got {expected_steps}");
        let (inner, _log) = MockRunner::new(&think_ids, im_end, 256, 4);
        let calls = Arc::new(Mutex::new(Vec::new()));
        let runner = SpyMock { inner, calls: calls.clone() };
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops = server::stop_token_ids(&tok, 248_044);
        let batcher = BatcherHandle::spawn(
            move || Ok(runner),
            BatcherConfig { prefill_chunk: 128, seed: Some(7) },
            tok.clone(),
            specials,
            stops,
            None,
        )
        .unwrap();
        let cfg = ServerConfig {
            model_name: "hua-35b".into(),
            max_ctx: 4096,
            default_loops: 1,
            max_loops: 3,
            default_halt: HaltMode::Off,
            default_spec: SpecMode::Mtp,
            tau_p1: zinfer::model::workspace::TAU_P1,
            tau_p2: zinfer::model::workspace::TAU_P2,
            ..ServerConfig::default()
        };
        let st = server::app_state(cfg, batcher, tok, None, None, None, None, 248_044);

        // 1. Crisp discrete-token NCM: ncm_enabled=true, soft_thinking=false
        let body_disc = json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "Solve 2+2"}],
            "temperature": 0.0,
            "max_tokens": 32,
            "ncm_enabled": true,
            "soft_thinking": false,
            "ncm_halt_thresh": 0.75,
            "ncm_min_think_tokens": 4,
            "chat_template_kwargs": {"enable_thinking": true}
        });
        let (s, v) = call_json(&st, "POST", "/v1/chat/completions", Some(body_disc)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let m = &v["zinfer_metrics"];
        assert_eq!(m["ncm_halted"], true, "discrete NCM must still run learned halt: {m}");
        assert_eq!(m["soft_thinking_steps"], 0, "discrete NCM must not count soft_thinking steps: {m}");
        assert_eq!(m["ncm_steps"], expected_steps, "expected {expected_steps} NCM steps (streak>=8 + clean `.` boundary): {m}");
        assert_eq!(m["ncm_inject_steps"], expected_steps, "expected {expected_steps} NCM inject steps: {m}");
        assert!((m["ncm_last_p_halt"].as_f64().unwrap() - 0.91).abs() < 1e-4, "unexpected p_halt: {m}");
        {
            let seen = calls.lock();
            assert_eq!(seen.len(), expected_steps, "expected {expected_steps} forward_soft_ncm calls, got {seen:?}");
            assert!(
                seen.iter().all(|&(had_soft, had_ncm)| !had_soft && had_ncm),
                "discrete NCM must pass soft=None and ncm_inject=true: {seen:?}"
            );
        }
        calls.lock().clear();

        // 2. Soft-Thinking + NCM: ncm_enabled=true, soft_thinking=true preserves blending
        let body_soft = json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "Solve 3+3"}],
            "temperature": 0.0,
            "max_tokens": 32,
            "ncm_enabled": true,
            "soft_thinking": true,
            "ncm_halt_thresh": 0.75,
            "ncm_min_think_tokens": 4,
            "chat_template_kwargs": {"enable_thinking": true}
        });
        let (s2, v2) = call_json(&st, "POST", "/v1/chat/completions", Some(body_soft)).await;
        assert_eq!(s2, StatusCode::OK, "{v2}");
        let m2 = &v2["zinfer_metrics"];
        assert_eq!(m2["ncm_halted"], true, "soft+NCM must still halt: {m2}");
        assert_eq!(m2["soft_thinking_steps"], expected_steps, "soft+NCM must preserve soft_thinking_steps: {m2}");
        {
            let seen = calls.lock();
            assert_eq!(seen.len(), expected_steps, "expected {expected_steps} forward_soft_ncm calls for soft+NCM, got {seen:?}");
            assert!(
                seen.iter().all(|&(had_soft, had_ncm)| had_soft && had_ncm),
                "soft+NCM must pass soft=Some and ncm_inject=true: {seen:?}"
            );
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn ncm_u3_surprise_halt_and_prefix_rollback_with_metrics() {
        use anyhow::Result;
        use zinfer::scheduler::batcher::{
            ConfidenceStats, ForwardOut, LogitsSource, ModelRunner, MtpSeq, NcmStepTelemetry,
            RowRequest, RowResult, StepOptions, StepSeq,
        };
        use zinfer::scheduler::pool::PoolBackend;
        use zinfer::scheduler::radix::CkptBackend;

        struct U3Mock {
            inner: MockRunner,
            step: usize,
            saves: Arc<Mutex<usize>>,
            restores: Arc<Mutex<usize>>,
            saw_extra_ban: Arc<Mutex<bool>>,
        }
        impl CkptBackend for U3Mock {
            fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.save_to_gpu(gpu_slot, seq_slot) }
            fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> Result<()> { self.inner.demote_gpu_to_cpu(gpu_slot, cpu_slot) }
            fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.restore_from_gpu(gpu_slot, seq_slot) }
            fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.restore_from_cpu(cpu_slot, seq_slot) }
            fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> Result<()> { self.inner.promote_from_seq(seq_slot, gpu_slot) }
        }
        impl PoolBackend for U3Mock {
            fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> { self.inner.set_block_table(slot, start, blocks) }
            fn zero_recurrent(&mut self, slot: usize) -> Result<()> { self.inner.zero_recurrent(slot) }
        }
        impl ModelRunner for U3Mock {
            fn max_seqs(&self) -> usize { self.inner.max_seqs() }
            fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
            fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
            fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
            fn vocab_size(&self) -> usize { self.inner.vocab_size() }
            fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
            fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
            fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
            fn max_loops(&self) -> usize { self.inner.max_loops() }
            fn default_loops(&self) -> usize { self.inner.default_loops() }
            fn has_mtp(&self) -> bool { false }
            fn has_ncm(&self) -> bool { true }
            fn can_snapshot(&self) -> bool { true }
            fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> { self.inner.forward(seqs, opts) }
            fn forward_soft(&mut self, seqs: &[StepSeq<'_>], soft: &[Option<&[(u32, f32)]>], opts: &StepOptions) -> Result<ForwardOut> {
                self.inner.forward_soft(seqs, soft, opts)
            }
            fn forward_soft_ncm(&mut self, seqs: &[StepSeq<'_>], soft: &[Option<&[(u32, f32)]>], ncm_inject: &[bool], opts: &StepOptions) -> Result<ForwardOut> {
                self.inner.forward_soft_ncm(seqs, soft, ncm_inject, opts)
            }
            fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
                self.inner.process_logits(src, reqs)
            }
            fn process_logits_with_ncm_telemetry(
                &mut self,
                src: LogitsSource,
                reqs: &[RowRequest<'_>],
                ncm_slots: &[Option<usize>],
            ) -> Result<Vec<(RowResult, Option<ConfidenceStats>, Option<NcmStepTelemetry>)>> {
                if reqs.iter().any(|r| r.penalties.iter().any(|p| p.add.is_infinite())) && *self.restores.lock() > 0 {
                    *self.saw_extra_ban.lock() = true;
                }
                let base = self.inner.process_logits_with_confidence(src, reqs)?;
                let mut out = Vec::with_capacity(base.len());
                for ((r, c), slot_opt) in base.into_iter().zip(ncm_slots.iter()) {
                    let tel = slot_opt.map(|_| {
                        let s = self.step;
                        self.step += 1;
                        // Steps 0..17: calm (surprise=0.10) -> saves calm checkpoint at think=16.
                        // Steps 17..35: high surprise (0.90) -> blocks halt (0.90 > 0.50) AND triggers rollback!
                        // Steps >=35 (after rollback): calm (0.15 <= 0.50) -> allows learned halt!
                        let (p_halt, surp) = if s < 17 {
                            (0.20, 0.10)
                        } else if s < 35 {
                            (0.95, 0.90)
                        } else {
                            (0.95, 0.15)
                        };
                        NcmStepTelemetry { p_halt, drift_energy: 0.10, conv_var: 0.10, surprise_energy: surp, ebm_energy: 0.0, cram_energy: 0.0 }
                    });
                    out.push((r, c, tel));
                }
                Ok(out)
            }
            fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()> { self.inner.mtp_extend(seqs) }
            fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> { self.inner.mtp_step(slots, tokens, positions) }
            fn snapshot(&mut self, slot: usize) -> Result<()> { self.inner.snapshot(slot) }
            fn restore(&mut self, slot: usize) -> Result<()> { self.inner.restore(slot) }
            fn save_rollback_snapshot(&mut self, slot: usize) -> Result<()> { *self.saves.lock() += 1; self.inner.snapshot(slot) }
            fn restore_rollback_snapshot(&mut self, slot: usize) -> Result<()> { *self.restores.lock() += 1; self.inner.restore(slot) }
            fn apply_wsp(&mut self, state: &WspState) -> Result<()> { self.inner.apply_wsp(state) }
            fn info(&self) -> Value { self.inner.info() }
        }

        let tok = common::tokenizer();
        let im_end = tok.token_to_id("<|im_end|>").unwrap();
        let long_think = "Let us carefully analyze every single step of this mathematical reasoning derivation and verify all intermediate algebraic identities cleanly before giving the final answer to the problem statement in full detail.";
        let (inner, _log) = MockRunner::new(&common::encode(long_think), im_end, 256, 4);
        let saves = Arc::new(Mutex::new(0usize));
        let restores = Arc::new(Mutex::new(0usize));
        let saw_extra_ban = Arc::new(Mutex::new(false));
        let runner = U3Mock { inner, step: 0, saves: saves.clone(), restores: restores.clone(), saw_extra_ban: saw_extra_ban.clone() };
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops = server::stop_token_ids(&tok, 248_044);
        let batcher = BatcherHandle::spawn(
            move || Ok(runner),
            BatcherConfig { prefill_chunk: 128, seed: Some(7) },
            tok.clone(),
            specials,
            stops,
            None,
        )
        .unwrap();
        let cfg = ServerConfig {
            model_name: "hua-35b".into(),
            max_ctx: 4096,
            default_loops: 1,
            max_loops: 3,
            default_halt: HaltMode::Off,
            default_spec: SpecMode::Off,
            tau_p1: zinfer::model::workspace::TAU_P1,
            tau_p2: zinfer::model::workspace::TAU_P2,
            ..ServerConfig::default()
        };
        let st = server::app_state(cfg, batcher, tok, None, None, None, None, 248_044);
        let body = json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "Solve 2+2"}],
            "temperature": 0.0,
            "max_tokens": 64,
            "ncm_enabled": true,
            "ncm_halt_thresh": 0.75,
            "ncm_min_think_tokens": 8,
            "ncm_halt_surprise_thresh": 0.50,
            "ncm_rollback_thresh": 0.60,
            "ncm_rollback_max": 2,
            "chat_template_kwargs": {"enable_thinking": true}
        });
        let (s, v) = call_json(&st, "POST", "/v1/chat/completions", Some(body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let m = &v["zinfer_metrics"];
        assert_eq!(m["ncm_rollbacks"], 1, "expected exactly 1 U3 surprise prefix rollback: {m}");
        assert_eq!(m["ncm_halted"], true, "expected halt once surprise dropped back <= 0.50 after rollback: {m}");
        assert!(m["ncm_max_win16_surprise_energy"].as_f64().unwrap() > 0.60, "expected win16 surprise spike > 0.60: {m}");
        assert!(*saves.lock() >= 1, "expected at least 1 calm rollback snapshot saved");
        assert_eq!(*restores.lock(), 1, "expected exactly 1 rollback snapshot restored");
        assert!(*saw_extra_ban.lock(), "expected diverged branch token ban penalty on the step after rollback");
    }

    #[test]
    fn mission10_spotlight_lines_filtering_and_budget() {
        use zinfer::model::spotlight::{
            SpanPoolMode, SpotlightDepth, SpotlightLinesOptions, SpotlightOutput, SpotlightQuery,
            SpotlightRequest, SpotlightSignal, SpotlightSpan, format_spotlight_lines_json,
        };

        let lines: Vec<String> = vec![
            "Compiling zinfer v0.1.0".into(),
            "   Checking serde v1.0".into(),
            "   Checking tokio v1.0".into(),
            "error[E0425]: cannot find value `aux_slot` in this scope".into(),
            "  --> src/model/engine.rs:145:12".into(),
            "   |".into(),
            "145 | let x = aux_slot;".into(),
            "   Checking rand v0.9".into(),
            "warning: unused import".into(),
            "error: aborting due to 1 previous error".into(),
        ];
        let spans: Vec<SpotlightSpan> = lines
            .iter()
            .enumerate()
            .map(|(i, _)| SpotlightSpan {
                index: i,
                label: None,
                tok_start: 10 + i * 4,
                tok_end: 10 + (i + 1) * 4,
                line_no: Some(i + 1),
            })
            .collect();
        let req = SpotlightRequest {
            model_name: "hua-35b-v2".into(),
            context_ids: vec![1; 50],
            ctx_start: 10,
            ctx_end: 50,
            spans,
            vision_grids: Vec::new(),
            mm: None,
            queries: vec![SpotlightQuery {
                query: "Find the compiler error and file location".into(),
                token_ids: vec![2, 3, 4],
                score_row_offset: 1,
            }],
            depth: SpotlightDepth::Low,
            signal: SpotlightSignal::Attn,
            pool: SpanPoolMode::MaxPlusMean,
            fold_budget_tokens: None,
            context_lines: 1,
            top_k_vision_points: 5,
            return_token_scores: false,
            return_per_head: false,
            custom_profile: None,
        };
        let out = SpotlightOutput {
            query_scores: vec![vec![0.05, 0.02, 0.03, 1.00, 0.85, 0.10, 0.45, 0.01, 0.12, 0.78]],
            query_raw_scores: vec![vec![0.01, 0.004, 0.006, 0.20, 0.17, 0.02, 0.09, 0.002, 0.024, 0.156]],
            vision_heatmaps: vec![Vec::new()],
            folded: None,
            token_scores: None,
            per_head_scores: None,
            layers_run: 12,
            total_layers: 40,
            input_tokens: 53,
            context_tokens: 40,
            prefill_ms: 4.2,
            score_ms: 0.4,
        };
        let opts = SpotlightLinesOptions {
            top_k: Some(2),
            min_score: 0.5,
            max_chars: Some(260),
            max_lines: Some(5),
            context_lines: 1,
            line_numbers: true,
        };
        let v = format_spotlight_lines_json(&lines, &req, &out, &opts);
        assert_eq!(v["object"], "spotlight_lines");
        assert_eq!(v["depth"], "low");
        assert_eq!(v["layers_run"], 12);
        assert_eq!(v["total_layers"], 40);
        // Top 2 ranked lines must be index 3 (line 4, score 1.0) and index 4 (line 5, score 0.85).
        let ranked = v["ranked_lines"].as_array().unwrap();
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0]["line"], 4);
        assert_eq!(ranked[1]["line"], 5);
        // With context_lines=1 around lines 4 and 5 (indices 3, 4), window covers indices 2, 3, 4, 5 (4 lines <= max_lines=5).
        let sel: Vec<u64> = v["selected_indices"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
        assert_eq!(sel, vec![2, 3, 4, 5]);
        let txt = v["filtered_text"].as_str().unwrap();
        assert!(txt.contains("... (2 lines omitted) ..."), "expected head gap marker: {txt}");
        assert!(txt.contains("4: error[E0425]: cannot find value `aux_slot` in this scope"), "expected numbered error line: {txt}");
        assert!(txt.contains("... (4 lines omitted) ..."), "expected tail gap marker: {txt}");
        assert_eq!(v["stats"]["kept_lines"], 4);
        assert_eq!(v["stats"]["omitted_lines"], 6);
        assert!(v["stats"]["compression_ratio"].as_f64().unwrap() < 1.0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mission21_ncm_v2_breadth_k_and_branch_pruning_metrics() {
        use anyhow::Result;
        use zinfer::model::ncm::NcmConfig;
        use zinfer::scheduler::batcher::{
            ConfidenceStats, ForwardOut, LogitsSource, ModelRunner, MtpSeq, NcmStepTelemetry,
            RowRequest, RowResult, StepOptions, StepSeq,
        };
        use zinfer::scheduler::pool::PoolBackend;
        use zinfer::scheduler::radix::CkptBackend;

        // 1. Verify NcmConfig parses the live P2 NCM-v2 sidecar schema (`max_breadth_k <= 4`,
        //    `ebm_prune_warmup`, `ebm_prune_delta`) and enforces the K<=4 clamp.
        let cfg_v2: NcmConfig = serde_json::from_str(
            r#"{"hidden_size":2048,"latent_dim":1024,"max_breadth_k":4,"ebm_prune_warmup":4,"ebm_prune_delta":1.25}"#,
        )
        .unwrap();
        assert_eq!(cfg_v2.effective_breadth_k(None), 4);
        assert_eq!(cfg_v2.effective_breadth_k(Some(2)), 2);
        assert_eq!(cfg_v2.ebm_prune_warmup, 4);
        assert!((cfg_v2.ebm_prune_delta - 1.25).abs() < 1e-6);

        let cfg_clamped: NcmConfig = serde_json::from_str(
            r#"{"hidden_size":2048,"breadth_k":9}"#,
        )
        .unwrap();
        assert_eq!(cfg_clamped.effective_breadth_k(None), 4, "breadth_k must clamp to K<=4");

        // 2. Verify `/v1/chat/completions` exposes `breadth_k`, `ncm_pruned_branches`, and
        //    `ncm_early_stopped` in `zinfer_metrics` when NCM-v2 (K=4) runs vs when disabled.
        struct NcmV2Mock {
            inner: MockRunner,
            step: usize,
        }
        impl CkptBackend for NcmV2Mock {
            fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.save_to_gpu(gpu_slot, seq_slot) }
            fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> Result<()> { self.inner.demote_gpu_to_cpu(gpu_slot, cpu_slot) }
            fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.restore_from_gpu(gpu_slot, seq_slot) }
            fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()> { self.inner.restore_from_cpu(cpu_slot, seq_slot) }
            fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> Result<()> { self.inner.promote_from_seq(seq_slot, gpu_slot) }
        }
        impl PoolBackend for NcmV2Mock {
            fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> { self.inner.set_block_table(slot, start, blocks) }
            fn zero_recurrent(&mut self, slot: usize) -> Result<()> { self.inner.zero_recurrent(slot) }
        }
        impl ModelRunner for NcmV2Mock {
            fn max_seqs(&self) -> usize { self.inner.max_seqs() }
            fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
            fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
            fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
            fn vocab_size(&self) -> usize { self.inner.vocab_size() }
            fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
            fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
            fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
            fn max_loops(&self) -> usize { self.inner.max_loops() }
            fn default_loops(&self) -> usize { self.inner.default_loops() }
            fn has_mtp(&self) -> bool { false }
            fn has_ncm(&self) -> bool { true }
            fn ncm_breadth_k(&self) -> usize { 4 }
            fn ncm_ebm_prune_params(&self) -> (usize, f32) { (4, 1.25) }
            fn can_snapshot(&self) -> bool { false }
            fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> { self.inner.forward(seqs, opts) }
            fn forward_soft(&mut self, seqs: &[StepSeq<'_>], soft: &[Option<&[(u32, f32)]>], opts: &StepOptions) -> Result<ForwardOut> {
                self.inner.forward_soft(seqs, soft, opts)
            }
            fn forward_soft_ncm(&mut self, seqs: &[StepSeq<'_>], soft: &[Option<&[(u32, f32)]>], ncm_inject: &[bool], opts: &StepOptions) -> Result<ForwardOut> {
                self.inner.forward_soft_ncm(seqs, soft, ncm_inject, opts)
            }
            fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
                self.inner.process_logits(src, reqs)
            }
            fn process_logits_with_ncm_telemetry(
                &mut self,
                src: LogitsSource,
                reqs: &[RowRequest<'_>],
                ncm_slots: &[Option<usize>],
            ) -> Result<Vec<(RowResult, Option<ConfidenceStats>, Option<NcmStepTelemetry>)>> {
                let base = self.inner.process_logits_with_confidence(src, reqs)?;
                let mut out = Vec::with_capacity(base.len());
                for ((r, c), slot_opt) in base.into_iter().zip(ncm_slots.iter()) {
                    let tel = slot_opt.map(|_| {
                        let s = self.step;
                        self.step += 1;
                        // Warmup steps 0..4 establish min_ebm=0.50; step 4..6 spike to 2.20
                        // (delta=1.70 >= 1.25) to prune K-1=3 sibling branches per spike step.
                        let ebm = if (4..6).contains(&s) { 2.20 } else { 0.50 };
                        NcmStepTelemetry {
                            p_halt: 0.92,
                            drift_energy: 0.20,
                            conv_var: 0.10,
                            surprise_energy: 0.10,
                            ebm_energy: ebm,
                            cram_energy: 0.0,
                        }
                    });
                    out.push((r, c, tel));
                }
                Ok(out)
            }
            fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()> { self.inner.mtp_extend(seqs) }
            fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> { self.inner.mtp_step(slots, tokens, positions) }
            fn snapshot(&mut self, slot: usize) -> Result<()> { self.inner.snapshot(slot) }
            fn restore(&mut self, slot: usize) -> Result<()> { self.inner.restore(slot) }
            fn apply_wsp(&mut self, state: &WspState) -> Result<()> { self.inner.apply_wsp(state) }
            fn info(&self) -> Value { self.inner.info() }
        }

        let tok = common::tokenizer();
        let im_end = tok.token_to_id("<|im_end|>").unwrap();
        let think_reply = "Let us carefully analyze every step of the problem in detail before giving an answer.";
        let (inner, _log) = MockRunner::new(&common::encode(think_reply), im_end, 256, 4);
        let runner = NcmV2Mock { inner, step: 0 };
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops = server::stop_token_ids(&tok, 248_044);
        let batcher = BatcherHandle::spawn(
            move || Ok(runner),
            BatcherConfig { prefill_chunk: 128, seed: Some(7) },
            tok.clone(),
            specials,
            stops,
            None,
        )
        .unwrap();
        let cfg = ServerConfig {
            model_name: "hua-35b".into(),
            max_ctx: 4096,
            default_loops: 1,
            max_loops: 3,
            default_halt: HaltMode::Off,
            default_spec: SpecMode::Off,
            tau_p1: zinfer::model::workspace::TAU_P1,
            tau_p2: zinfer::model::workspace::TAU_P2,
            ..ServerConfig::default()
        };
        let st = server::app_state(cfg, batcher, tok, None, None, None, None, 248_044);

        let body_on = json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "Solve 2+2"}],
            "temperature": 1.0,
            "max_tokens": 32,
            "ncm_enabled": true,
            "ncm_halt_thresh": 0.75,
            "ncm_min_think_tokens": 4,
            "chat_template_kwargs": {"enable_thinking": true}
        });
        let (s, v) = call_json(&st, "POST", "/v1/chat/completions", Some(body_on)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let m = &v["zinfer_metrics"];
        assert_eq!(m["breadth_k"], 4, "expected NCM-v2 breadth_k=4 in zinfer_metrics: {m}");
        assert_eq!(m["ncm_pruned_branches"], 6, "expected 2 EBM spike steps x (K-1=3) pruned branches: {m}");
        assert!(m["ncm_early_stopped"].as_u64().unwrap() >= 3, "expected 2 EBM prunes + 1 NCM halt early-stop: {m}");
        assert_eq!(m["ncm_halted"], true, "expected NCM learned halt: {m}");

        let body_off = json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "Solve 2+2"}],
            "temperature": 1.0,
            "max_tokens": 8,
            "ncm_enabled": false,
            "chat_template_kwargs": {"enable_thinking": true}
        });
        let (s2, v2) = call_json(&st, "POST", "/v1/chat/completions", Some(body_off)).await;
        assert_eq!(s2, StatusCode::OK, "{v2}");
        let m2 = &v2["zinfer_metrics"];
        assert_eq!(m2["breadth_k"], 0, "expected breadth_k=0 when NCM disabled: {m2}");
        assert_eq!(m2["ncm_pruned_branches"], 0);
        assert_eq!(m2["ncm_early_stopped"], 0);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mission31_latent_scratchpad_off_preserves_verbal_thinking_and_reasoning_effort() {
        let tok = common::tokenizer();
        let im_end = tok.token_to_id("<|im_end|>").unwrap();
        let reply = "step by step reasoning</think>\nFinal answer: 42";
        let (runner, _log) = MockRunner::new(&common::encode(reply), im_end, 256, 4);
        let specials = SpecialTokenIds::from_tokenizer(&tok);
        let stops = server::stop_token_ids(&tok, 248_044);
        let batcher = BatcherHandle::spawn(
            move || Ok(runner),
            BatcherConfig { prefill_chunk: 128, seed: Some(7) },
            tok.clone(),
            specials,
            stops,
            None,
        )
        .unwrap();
        let cfg = ServerConfig {
            model_name: "hua-35b".into(),
            max_ctx: 4096,
            default_loops: 1,
            max_loops: 3,
            default_halt: HaltMode::Off,
            default_spec: SpecMode::Off,
            tau_p1: zinfer::model::workspace::TAU_P1,
            tau_p2: zinfer::model::workspace::TAU_P2,
            ..ServerConfig::default()
        };
        let st = server::app_state(cfg, batcher, tok, None, None, None, None, 248_044);

        // 1. `latent_scratchpad_mode: "off"` + `enable_thinking: true` + `reasoning_effort: "high"`
        // MUST succeed with HTTP 200 (never HTTP 422) and preserve verbal thinking (reasoning_content).
        let body_off_think = json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "Solve 6*7"}],
            "temperature": 1.0,
            "max_tokens": 32,
            "reasoning_effort": "high",
            "latent_scratchpad_mode": "off",
            "chat_template_kwargs": {"enable_thinking": true}
        });
        let (s1, v1) = call_json(&st, "POST", "/v1/chat/completions", Some(body_off_think)).await;
        assert_eq!(s1, StatusCode::OK, "latent_scratchpad_mode=off + enable_thinking=true + reasoning_effort=high must NOT 422: {v1}");
        let msg1 = &v1["choices"][0]["message"];
        assert_eq!(msg1["content"].as_str(), Some("Final answer: 42"), "unexpected content: {v1}");
        assert!(
            msg1["reasoning_content"].as_str().is_some_and(|r| r.contains("step by step")),
            "latent_scratchpad_mode=off must preserve verbal thinking: {v1}"
        );
        assert_eq!(v1["zinfer_metrics"]["latent_steps"], 0);
        assert_eq!(v1["zinfer_metrics"]["breadth_k"], 0);

        // 2. `latent_scratchpad_mode: "off"` with default thinking (no explicit `enable_thinking`)
        // + `reasoning_effort: "high"` MUST also succeed with HTTP 200 and verbal thinking enabled.
        let body_off_default = json!({
            "model": "hua-35b",
            "messages": [{"role": "user", "content": "Solve 6*7"}],
            "temperature": 1.0,
            "max_tokens": 32,
            "reasoning_effort": "high",
            "latent_scratchpad_mode": "off"
        });
        let (s2, v2) = call_json(&st, "POST", "/v1/chat/completions", Some(body_off_default)).await;
        assert_eq!(s2, StatusCode::OK, "latent_scratchpad_mode=off + reasoning_effort=high must NOT 422: {v2}");
        assert!(
            v2["choices"][0]["message"]["reasoning_content"].as_str().is_some_and(|r| r.contains("step by step")),
            "latent_scratchpad_mode=off with default enable_thinking must preserve verbal thinking: {v2}"
        );

        // 3. Explicit LCU zero-latent ablation (`zero_latent_conditioning: true` or `latent_steps: 0`)
        // MUST still force `eff_enable_thinking = Some(false)` (no verbal reasoning_content).
        for ablation_body in [
            json!({
                "model": "hua-35b",
                "messages": [{"role": "user", "content": "Solve 6*7"}],
                "temperature": 0.7,
                "max_tokens": 32,
                "zero_latent_conditioning": true
            }),
            json!({
                "model": "hua-35b",
                "messages": [{"role": "user", "content": "Solve 6*7"}],
                "temperature": 0.7,
                "max_tokens": 32,
                "latent_steps": 0
            }),
        ] {
            let (sa, va) = call_json(&st, "POST", "/v1/chat/completions", Some(ablation_body)).await;
            assert_eq!(sa, StatusCode::OK, "{va}");
            assert!(
                va["choices"][0]["message"].get("reasoning_content").is_none()
                    || va["choices"][0]["message"]["reasoning_content"].is_null(),
                "zero_latent_ablation must keep thinking OFF: {va}"
            );
        }
    }
}
