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
        };
        let store = Arc::new(Store::in_memory().unwrap());
        (server::app_state(cfg, batcher, tok, None, Some(store), wsp, 248_044), log)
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
}
