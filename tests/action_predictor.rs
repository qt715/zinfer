//! Mission #53 pure-CPU verification suite (0% GPU):
//! 1. Startup safetensors metadata validation (schema_version, zf_abi_version, base_model_sha,
//!    <= 32 MiB size budget, tensor count 34 or 75).
//! 2. Exact numerical parity (`max_abs < 1e-4`) between Rust `ActionPredictorCpu::forward()` and
//!    Python `reference_c_abi_forward()` on real `action_predictor_v2_wam_v26_gpu0/action_predictor_v2.safetensors`.
//! 3. Hard sampling temperature floor (`temperature >= 0.6`, default `1.0`, reject `< 0.6` with HTTP 400).
//! 4. Bounded per-`session_id` ProWAM ring state tracking real multi-turn episode progress, plus
//!    `/v1/info` & `/health` `action_predictor_loaded` exposure.

mod common;

use anyhow::Result;
use axum::body::{Body, to_bytes};
use axum::http::{Request, StatusCode};
use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;
use tower::ServiceExt;
use zinfer::model::action_predictor::{
    ACTION_PREDICTOR_ABI_VERSION, ACTION_PREDICTOR_PREFERRED_STOP_LAYER, ACTION_PREDICTOR_SCHEMA_VERSION,
    ACTION_PREDICTOR_TENSOR_COUNT_WAM_V26, ActionPredictRequest, ActionPredictorCpu, ActionPredictorForwardInput,
    ActionPredictorOutput, ActionSessionRing, argmax_idx, compute_base_bundle_sha, validate_action_predictor,
    validate_sampling_temperature,
};
use zinfer::sampling::SpecialTokenIds;
use zinfer::model::wsp::WspState;
use zinfer::scheduler::batcher::{
    BatcherConfig, BatcherHandle, ForwardOut, LogitsSource, ModelRunner, MtpSeq, RowRequest, RowResult,
    StepOptions, StepSeq,
};
use zinfer::scheduler::pool::PoolBackend;
use zinfer::scheduler::radix::CkptBackend;
use zinfer::server::{self, AppState, Metrics, ServerConfig};

fn env_file_path(var: &str) -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(std::env::var(var).ok()?);
    p.is_file().then_some(p)
}

fn env_dir_path(var: &str) -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(std::env::var(var).ok()?);
    p.is_dir().then_some(p)
}

fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..len)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
            (u * 2.0 - 1.0) * scale
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn flatten_2d(v: &[Vec<f32>]) -> Vec<f32> {
    let mut out = Vec::new();
    for row in v {
        out.extend_from_slice(row);
    }
    out
}

fn python_venv_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../hua35b/.venv/bin/python")
}

fn write_dummy_st(path: &Path, n_tensors: usize, meta: HashMap<String, String>) {
    let payload = [0u8; 4];
    let mut names = Vec::with_capacity(n_tensors);
    for i in 0..n_tensors {
        names.push(format!("t_{i}"));
    }
    let views: Vec<(&str, TensorView<'_>)> = names
        .iter()
        .map(|name| (name.as_str(), TensorView::new(Dtype::F32, vec![1], &payload).unwrap()))
        .collect();
    serialize_to_file(views, Some(meta), path).unwrap();
}

#[test]
fn validate_real_wam_v26_checkpoint_and_reject_invalid_metadata() {
    let (Some(st_path), Some(bundle_dir)) = (
        env_file_path("ZINFER_TEST_WAM_SAFETENSORS"),
        env_dir_path("ZINFER_TEST_NVFP4_BUNDLE"),
    ) else {
        return;
    };
    let bundle_sha = compute_base_bundle_sha(&bundle_dir).expect("compute_base_bundle_sha");
    assert_eq!(bundle_sha, "52f8048322c4");

    // Valid load with exact base_model_sha parity
    let (meta, _) = validate_action_predictor(&st_path, Some(&bundle_sha), None).expect("valid WAM v2.6 sidecar");
    assert_eq!(meta.schema_version, ACTION_PREDICTOR_SCHEMA_VERSION);
    assert_eq!(meta.zf_abi_version, ACTION_PREDICTOR_ABI_VERSION);
    assert_eq!(meta.base_model_sha, "52f8048322c4");
    assert_eq!(meta.tensor_count, ACTION_PREDICTOR_TENSOR_COUNT_WAM_V26);
    assert_eq!(meta.cfg.preferred_stop_layer, ACTION_PREDICTOR_PREFERRED_STOP_LAYER);
    assert!(meta.size_bytes <= 32 * 1024 * 1024);

    // Directory resolution works too
    let (dir_meta, _) =
        validate_action_predictor(st_path.parent().unwrap(), Some(&bundle_sha), None).expect("dir load");
    assert_eq!(dir_meta.tensor_count, 75);

    // Reject base_model_sha mismatch
    let err = validate_action_predictor(&st_path, Some("deadbeef0000"), None).unwrap_err().to_string();
    assert!(err.contains("base_model_sha mismatch"), "unexpected err: {err}");

    // Reject wrong schema_version, wrong zf_abi_version, wrong tensor count, oversized file
    let tmp = tempfile::tempdir().unwrap();

    let bad_schema = tmp.path().join("bad_schema.safetensors");
    write_dummy_st(
        &bad_schema,
        34,
        HashMap::from([
            ("schema_version".into(), "wrong_schema".into()),
            ("zf_abi_version".into(), "1".into()),
            ("base_model_sha".into(), "52f8048322c4".into()),
        ]),
    );
    assert!(
        validate_action_predictor(&bad_schema, Some("52f8048322c4"), None)
            .unwrap_err()
            .to_string()
            .contains("schema_version")
    );

    let bad_abi = tmp.path().join("bad_abi.safetensors");
    write_dummy_st(
        &bad_abi,
        34,
        HashMap::from([
            ("schema_version".into(), ACTION_PREDICTOR_SCHEMA_VERSION.into()),
            ("zf_abi_version".into(), "2".into()),
            ("base_model_sha".into(), "52f8048322c4".into()),
        ]),
    );
    assert!(
        validate_action_predictor(&bad_abi, Some("52f8048322c4"), None)
            .unwrap_err()
            .to_string()
            .contains("zf_abi_version")
    );

    let bad_count = tmp.path().join("bad_count.safetensors");
    write_dummy_st(
        &bad_count,
        12,
        HashMap::from([
            ("schema_version".into(), ACTION_PREDICTOR_SCHEMA_VERSION.into()),
            ("zf_abi_version".into(), "1".into()),
            ("base_model_sha".into(), "52f8048322c4".into()),
        ]),
    );
    assert!(
        validate_action_predictor(&bad_count, Some("52f8048322c4"), None)
            .unwrap_err()
            .to_string()
            .contains("tensor count")
    );

    let oversized = tmp.path().join("oversized.safetensors");
    std::fs::write(&oversized, vec![0u8; 32 * 1024 * 1024 + 16]).unwrap();
    assert!(
        validate_action_predictor(&oversized, None, None)
            .unwrap_err()
            .to_string()
            .contains("32 MiB")
    );
}

#[test]
fn rust_cpu_reference_forward_matches_python_reference_c_abi_forward_on_real_wam_v26() {
    let Some(st_path) = env_file_path("ZINFER_TEST_WAM_SAFETENSORS") else {
        return;
    };

    let cpu = ActionPredictorCpu::load(&st_path, Some("52f8048322c4"), None).expect("load ActionPredictorCpu");
    let c = cpu.cfg();
    assert_eq!(c.d_model, 2048);
    assert_eq!(c.d_latent, 512);
    assert!(c.enable_wam_v25 && c.enable_wam_spatial_grid && c.enable_wam_progressive_subgoals && c.enable_wam_flow_control);

    // Deterministic full WAM v2.6 inputs
    let hidden = det_vec(c.d_model, 101, 0.75);
    let action_id = 10usize;
    let control = vec![0.25f32, -0.4, 0.1, 0.8];
    let vision_state = det_vec(c.d_vision, 202, 0.5);
    let vision_grid = det_vec(c.wam_grid_h * c.wam_grid_w * c.d_vision, 303, 0.4);
    let hotspot = det_vec(c.hotspot_dim, 404, 0.6);
    let z_prev_raw = det_vec(c.d_latent, 505, 1.0);
    let z_prev_norm = z_prev_raw.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let z_prev: Vec<f32> = z_prev_raw.into_iter().map(|v| v / z_prev_norm).collect();
    let prev_action_id = 3usize;
    let prev_control = vec![-0.1f32, 0.35, -0.2, 0.5];
    let flow_noise = det_vec(c.wam_flow_horizon * c.control_dim, 606, 1.2);
    let candidate_actions = vec![0usize, 5, 10, 18, 23];
    let candidate_controls = vec![
        vec![0.0f32, 0.0, 0.0, 0.0],
        vec![0.5, -0.5, 0.2, 0.1],
        vec![0.25, -0.4, 0.1, 0.8],
        vec![-0.3, 0.7, 0.0, -0.2],
        vec![0.1, 0.1, -0.9, 0.4],
    ];
    let z_goal_raw = det_vec(c.d_latent, 707, 1.0);
    let z_goal_norm = z_goal_raw.iter().map(|&v| v * v).sum::<f32>().sqrt();
    let z_goal: Vec<f32> = z_goal_raw.into_iter().map(|v| v / z_goal_norm).collect();

    let rust_out = cpu
        .forward(&ActionPredictorForwardInput {
            hidden: &hidden,
            action_id: Some(action_id),
            control: Some(&control),
            vision_state: Some(&vision_state),
            vision_grid: Some(&vision_grid),
            hotspot: Some(&hotspot),
            z_prev: Some(&z_prev),
            prev_action_id: Some(prev_action_id),
            prev_control: Some(&prev_control),
            candidate_actions: Some(&candidate_actions),
            candidate_controls: Some(&candidate_controls),
            z_goal: Some(&z_goal),
            flow_noise: Some(&flow_noise),
            temperature: 1.0,
            seed: None,
            generate_flow_if_no_noise: false,
        })
        .expect("Rust CPU forward");

    // Cross-check against Python `reference_c_abi_forward()` at 0% GPU
    let py = python_venv_path();
    assert!(py.is_file(), "expected Python venv at {}", py.display());
    let script_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../hua35b/scripts/v2_omni");
    let tmp = tempfile::tempdir().unwrap();
    let in_json = tmp.path().join("parity_in.json");
    let out_json = tmp.path().join("parity_out.json");
    std::fs::write(
        &in_json,
        serde_json::to_string(&json!({
            "st_path": st_path.to_string_lossy(),
            "hidden": hidden,
            "action_id": action_id,
            "control": control,
            "vision_state": vision_state,
            "vision_grid": vision_grid,
            "hotspot": hotspot,
            "z_prev": z_prev,
            "prev_action_id": prev_action_id,
            "prev_control": prev_control,
            "flow_noise": flow_noise,
            "candidate_actions": candidate_actions,
            "candidate_controls": candidate_controls,
            "z_goal": z_goal,
            "temperature": 1.0,
        }))
        .unwrap(),
    )
    .unwrap();

    let py_code = r#"
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, sys.argv[1])
from train_action_predictor_v2 import reference_c_abi_forward

inp = json.loads(Path(sys.argv[2]).read_text())
res, _ = reference_c_abi_forward(
    Path(inp["st_path"]),
    hidden=np.asarray(inp["hidden"], dtype=np.float32)[None, :],
    action_id=np.asarray([inp["action_id"]], dtype=np.int64),
    control=np.asarray(inp["control"], dtype=np.float32)[None, :],
    vision_state=np.asarray(inp["vision_state"], dtype=np.float32)[None, :],
    vision_grid=np.asarray(inp["vision_grid"], dtype=np.float32).reshape(1, 16, 1024),
    hotspot=np.asarray(inp["hotspot"], dtype=np.float32)[None, :],
    z_prev=np.asarray(inp["z_prev"], dtype=np.float32)[None, :],
    prev_action_id=np.asarray([inp["prev_action_id"]], dtype=np.int64),
    prev_control=np.asarray(inp["prev_control"], dtype=np.float32)[None, :],
    flow_noise=np.asarray(inp["flow_noise"], dtype=np.float32).reshape(1, 6, 4),
    flow_temperature=float(inp["temperature"]),
)
# Compute Fast-JEPA candidate scores via reference_c_abi_forward for each candidate
z_goal = np.asarray(inp["z_goal"], dtype=np.float32)
z_goal = z_goal / max(float(np.linalg.norm(z_goal)), 1e-12)
fj_scores = []
for cid, cctrl in zip(inp["candidate_actions"], inp["candidate_controls"]):
    cres, _ = reference_c_abi_forward(
        Path(inp["st_path"]),
        hidden=np.asarray(inp["hidden"], dtype=np.float32)[None, :],
        action_id=np.asarray([cid], dtype=np.int64),
        control=np.asarray(cctrl, dtype=np.float32)[None, :],
        vision_state=np.asarray(inp["vision_state"], dtype=np.float32)[None, :],
        vision_grid=np.asarray(inp["vision_grid"], dtype=np.float32).reshape(1, 16, 1024),
        hotspot=np.asarray(inp["hotspot"], dtype=np.float32)[None, :],
        z_prev=np.asarray(inp["z_prev"], dtype=np.float32)[None, :],
        prev_action_id=np.asarray([inp["prev_action_id"]], dtype=np.int64),
        prev_control=np.asarray(inp["prev_control"], dtype=np.float32)[None, :],
    )
    fj_scores.append(float(np.dot(cres["z_next"][0], z_goal)))

out = {
    "z_t": res["z_t"][0].tolist(),
    "z_next": res["z_next"][0].tolist(),
    "action_logits": res["action_logits"][0].tolist(),
    "control_pred": res["control_pred"][0].tolist(),
    "domain_logits": res["domain_logits"][0].tolist(),
    "value_conf": float(res["value_conf"][0]),
    "fast_jepa_scores": fj_scores,
    "z_subgoal": res["z_subgoal"][0].tolist(),
    "action_chunk_logits": res["action_chunk_logits"][0].reshape(-1).tolist(),
    "control_chunk_pred": res["control_chunk_pred"][0].reshape(-1).tolist(),
    "z_act_latent": res["z_act_latent"][0].tolist(),
    "z_next_lawm": res["z_next_lawm"][0].tolist(),
    "spatial_delta_pred": res["spatial_delta_pred"][0].reshape(-1).tolist(),
    "progressive_subgoals": res["progressive_subgoals"][0].reshape(-1).tolist(),
    "progress_p": float(res["progress_p"][0]),
    "progress_horizon_weights": res["progress_horizon_weights"][0].tolist(),
    "z_prog_subgoal": res["z_prog_subgoal"][0].tolist(),
    "flow_control_chunk": res["flow_control_chunk"][0].reshape(-1).tolist(),
    "receding_control_chunk": res["receding_control_chunk"][0].reshape(-1).tolist(),
}
Path(sys.argv[3]).write_text(json.dumps(out))
"#;

    let status = Command::new(&py)
        .env("CUDA_VISIBLE_DEVICES", "")
        .arg("-c")
        .arg(py_code)
        .arg(&script_dir)
        .arg(&in_json)
        .arg(&out_json)
        .output()
        .expect("run python reference_c_abi_forward");
    assert!(
        status.status.success(),
        "python parity helper failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&status.stdout),
        String::from_utf8_lossy(&status.stderr)
    );

    let py_out: Value = serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
    let get_f32_vec = |k: &str| -> Vec<f32> {
        py_out[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect()
    };

    let tol = 1e-4f32;
    let checks: Vec<(&str, f32)> = vec![
        ("z_t", max_abs_diff(&rust_out.z_t, &get_f32_vec("z_t"))),
        ("z_next", max_abs_diff(rust_out.z_next.as_ref().unwrap(), &get_f32_vec("z_next"))),
        ("action_logits", max_abs_diff(&rust_out.action_logits, &get_f32_vec("action_logits"))),
        ("control_pred", max_abs_diff(&rust_out.control_pred, &get_f32_vec("control_pred"))),
        ("domain_logits", max_abs_diff(&rust_out.domain_logits, &get_f32_vec("domain_logits"))),
        ("value_conf", (rust_out.value_conf - py_out["value_conf"].as_f64().unwrap() as f32).abs()),
        (
            "fast_jepa_scores",
            max_abs_diff(rust_out.fast_jepa_scores.as_ref().unwrap(), &get_f32_vec("fast_jepa_scores")),
        ),
        ("z_subgoal", max_abs_diff(rust_out.z_subgoal.as_ref().unwrap(), &get_f32_vec("z_subgoal"))),
        (
            "action_chunk_logits",
            max_abs_diff(&flatten_2d(rust_out.action_chunk_logits.as_ref().unwrap()), &get_f32_vec("action_chunk_logits")),
        ),
        (
            "control_chunk_pred",
            max_abs_diff(&flatten_2d(rust_out.control_chunk_pred.as_ref().unwrap()), &get_f32_vec("control_chunk_pred")),
        ),
        ("z_act_latent", max_abs_diff(rust_out.z_act_latent.as_ref().unwrap(), &get_f32_vec("z_act_latent"))),
        ("z_next_lawm", max_abs_diff(rust_out.z_next_lawm.as_ref().unwrap(), &get_f32_vec("z_next_lawm"))),
        (
            "spatial_delta_pred",
            max_abs_diff(&flatten_2d(rust_out.spatial_delta_pred.as_ref().unwrap()), &get_f32_vec("spatial_delta_pred")),
        ),
        (
            "progressive_subgoals",
            max_abs_diff(&flatten_2d(rust_out.progressive_subgoals.as_ref().unwrap()), &get_f32_vec("progressive_subgoals")),
        ),
        ("progress_p", (rust_out.progress_p.unwrap() - py_out["progress_p"].as_f64().unwrap() as f32).abs()),
        (
            "progress_horizon_weights",
            max_abs_diff(rust_out.progress_horizon_weights.as_ref().unwrap(), &get_f32_vec("progress_horizon_weights")),
        ),
        ("z_prog_subgoal", max_abs_diff(rust_out.z_prog_subgoal.as_ref().unwrap(), &get_f32_vec("z_prog_subgoal"))),
        (
            "flow_control_chunk",
            max_abs_diff(&flatten_2d(rust_out.flow_control_chunk.as_ref().unwrap()), &get_f32_vec("flow_control_chunk")),
        ),
        (
            "receding_control_chunk",
            max_abs_diff(&flatten_2d(rust_out.receding_control_chunk.as_ref().unwrap()), &get_f32_vec("receding_control_chunk")),
        ),
    ];

    for (name, diff) in &checks {
        eprintln!("[parity] {name:26}: max_abs = {diff:.3e}");
        assert!(
            *diff < tol,
            "parity mismatch on {name}: max_abs={diff:.3e} >= {tol:.1e}"
        );
    }
}

/// CPU-only `ModelRunner` wrapper hosting real `ActionPredictorCpu` + `ActionSessionRing` for
/// end-to-end Axum HTTP verification of `GET /v1/info`, `GET /health`, and `POST /v1/action_predict`.
struct CpuActionPredictorRunner {
    inner: common::MockRunner,
    ap: Option<(ActionPredictorCpu, ActionSessionRing)>,
}

impl PoolBackend for CpuActionPredictorRunner {
    fn set_block_table(&mut self, slot: usize, start: usize, blocks: &[u32]) -> Result<()> {
        self.inner.set_block_table(slot, start, blocks)
    }
    fn zero_recurrent(&mut self, slot: usize) -> Result<()> {
        self.inner.zero_recurrent(slot)
    }
}

impl CkptBackend for CpuActionPredictorRunner {
    fn save_to_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.inner.save_to_gpu(gpu_slot, seq_slot)
    }
    fn demote_gpu_to_cpu(&mut self, gpu_slot: usize, cpu_slot: usize) -> Result<()> {
        self.inner.demote_gpu_to_cpu(gpu_slot, cpu_slot)
    }
    fn restore_from_gpu(&mut self, gpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.inner.restore_from_gpu(gpu_slot, seq_slot)
    }
    fn restore_from_cpu(&mut self, cpu_slot: usize, seq_slot: usize) -> Result<()> {
        self.inner.restore_from_cpu(cpu_slot, seq_slot)
    }
    fn promote_from_seq(&mut self, seq_slot: usize, gpu_slot: usize) -> Result<()> {
        self.inner.promote_from_seq(seq_slot, gpu_slot)
    }
}

impl ModelRunner for CpuActionPredictorRunner {
    fn vocab_size(&self) -> usize { self.inner.vocab_size() }
    fn eos_token_id(&self) -> u32 { self.inner.eos_token_id() }
    fn max_seqs(&self) -> usize { self.inner.max_seqs() }
    fn max_seq_len(&self) -> usize { self.inner.max_seq_len() }
    fn max_tokens_per_step(&self) -> usize { self.inner.max_tokens_per_step() }
    fn max_logit_rows(&self) -> usize { self.inner.max_logit_rows() }
    fn kv_blocks(&self) -> usize { self.inner.kv_blocks() }
    fn ckpt_capacity(&self) -> (usize, usize) { self.inner.ckpt_capacity() }
    fn has_mtp(&self) -> bool { self.inner.has_mtp() }
    fn max_loops(&self) -> usize { self.inner.max_loops() }
    fn default_loops(&self) -> usize { self.inner.default_loops() }
    fn can_snapshot(&self) -> bool { self.inner.can_snapshot() }
    fn forward(&mut self, seqs: &[StepSeq<'_>], opts: &StepOptions) -> Result<ForwardOut> {
        self.inner.forward(seqs, opts)
    }
    fn process_logits(&mut self, src: LogitsSource, reqs: &[RowRequest<'_>]) -> Result<Vec<RowResult>> {
        self.inner.process_logits(src, reqs)
    }
    fn mtp_extend(&mut self, seqs: &[MtpSeq<'_>]) -> Result<()> {
        self.inner.mtp_extend(seqs)
    }
    fn mtp_step(&mut self, slots: &[usize], tokens: &[u32], positions: &[usize]) -> Result<()> {
        self.inner.mtp_step(slots, tokens, positions)
    }
    fn snapshot(&mut self, slot: usize) -> Result<()> {
        self.inner.snapshot(slot)
    }
    fn restore(&mut self, slot: usize) -> Result<()> {
        self.inner.restore(slot)
    }
    fn apply_wsp(&mut self, state: &WspState) -> Result<()> {
        self.inner.apply_wsp(state)
    }
    fn run_action_predict(&mut self, _slot: usize, req: &ActionPredictRequest) -> Result<ActionPredictorOutput> {
        let (cpu, ring) = self
            .ap
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("action predictor sidecar is not loaded (pass --action-predictor)"))?;
        // Deterministic token + multimodal-embedding dependent mock layer-27 mean-pooled hidden state [2048].
        // When `req.mm` is present (e.g. ViT embeddings from `image_url`), fold its spans, `pos_3d`,
        // and BF16 visual embeddings into the pooled hidden state just like `Engine::extract_pooled_hidden`.
        let mut tok_hash: u64 = req
            .tokens
            .iter()
            .enumerate()
            .fold(0x1234_5678u64, |acc, (i, &t)| acc.wrapping_mul(31).wrapping_add(u64::from(t) + (i as u64)));
        if let Some(mm) = req.mm.as_deref() {
            assert_eq!(mm.pos_3d.len(), req.tokens.len(), "MultimodalInputs.pos_3d len must match expanded tokens");
            assert!(!mm.spans.is_empty(), "MultimodalInputs must contain >= 1 visual/audio span");
            tok_hash = tok_hash
                .wrapping_mul(131)
                .wrapping_add(mm.vision_frames as u64)
                .wrapping_mul(131)
                .wrapping_add(mm.audio_chunks as u64);
            for &b in mm.embeds_bf16.iter().step_by(17) {
                tok_hash = tok_hash.wrapping_mul(31).wrapping_add(u64::from(b));
            }
        }
        let hidden = det_vec(cpu.cfg().d_model, tok_hash, 0.9);
        let prior = req.session_id.as_deref().and_then(|sid| ring.get(sid).cloned());
        let eff_prev_action = req.prev_action_id.or_else(|| prior.as_ref().and_then(|p| p.prev_action_id));
        let eff_prev_ctrl = req
            .prev_control
            .as_deref()
            .or_else(|| prior.as_ref().and_then(|p| p.prev_control.as_deref()));

        let mut out = cpu.forward(&ActionPredictorForwardInput {
            hidden: &hidden,
            action_id: req.action_id,
            control: req.control.as_deref(),
            vision_state: req.vision_state.as_deref(),
            vision_grid: req.vision_grid.as_deref(),
            hotspot: req.hotspot.as_deref(),
            z_prev: prior.as_ref().map(|p| p.z_prev.as_slice()),
            prev_action_id: eff_prev_action,
            prev_control: eff_prev_ctrl,
            candidate_actions: req.candidate_actions.as_deref(),
            candidate_controls: req.candidate_controls.as_deref(),
            z_goal: req.z_goal.as_deref(),
            flow_noise: req.flow_noise.as_deref(),
            temperature: req.temperature,
            seed: req.seed,
            generate_flow_if_no_noise: true,
        })?;
        let eff_act = req.action_id.unwrap_or_else(|| argmax_idx(&out.action_logits));
        let eff_ctrl = req.control.clone().unwrap_or_else(|| out.control_pred.clone());
        let turn = if let Some(sid) = req.session_id.as_deref().filter(|s| !s.is_empty()) {
            ring.update(sid, out.z_t.clone(), Some(eff_act), Some(eff_ctrl))
        } else {
            0
        };
        out.session_turn = turn;
        out.input_tokens = req.tokens.len();
        Ok(out)
    }
    fn info(&self) -> Value {
        json!({
            "action_predictor_loaded": self.ap.is_some(),
            "action_predictor_stop_layer": self.ap.as_ref().map(|(c, _)| c.cfg().preferred_stop_layer),
        })
    }
}

fn build_test_app(load_sidecar: bool) -> axum::Router {
    build_test_app_with_mm(load_sidecar, None)
}

fn build_test_app_with_mm(
    load_sidecar: bool,
    mm_encoder: Option<Arc<zinfer::model::mm::MmEncoder>>,
) -> axum::Router {
    let tok = common::tokenizer();
    let im_end = tok.token_to_id("<|im_end|>").unwrap();
    let ap = if load_sidecar {
        let st_path = env_file_path("ZINFER_TEST_WAM_SAFETENSORS")
            .expect("ZINFER_TEST_WAM_SAFETENSORS must be checked by caller before load_sidecar=true");
        let cpu = ActionPredictorCpu::load(&st_path, Some("52f8048322c4"), None)
            .expect("load real WAM v2.6");
        Some((cpu, ActionSessionRing::new(4)))
    } else {
        None
    };
    let (inner, _) = common::MockRunner::new(&common::encode("ok"), im_end, 256, 4);
    let runner = CpuActionPredictorRunner { inner, ap };
    let specials = SpecialTokenIds::from_tokenizer(&tok);
    let stop_ids: HashSet<u32> = [im_end].into_iter().collect();
    let batcher = BatcherHandle::spawn(
        move || Ok(runner),
        BatcherConfig::default(),
        tok.clone(),
        specials.clone(),
        stop_ids.clone(),
        None,
    )
    .unwrap();
    let state = Arc::new(AppState {
        cfg: ServerConfig::default(),
        batcher,
        tokenizer: tok,
        registry: None,
        specials,
        stop_ids,
        store: None,
        wsp: None,
        mm_encoder,
        clipboard_projector: None,
        metrics: Metrics::default(),
        started: Instant::now(),
    });
    server::router(state)
}

async fn send_json(app: &axum::Router, method: &str, uri: &str, body: Option<Value>) -> (StatusCode, Value) {
    let req = match body {
        Some(v) => Request::builder()
            .method(method)
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(v.to_string()))
            .unwrap(),
        None => Request::builder().method(method).uri(uri).body(Body::empty()).unwrap(),
    };
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = to_bytes(resp.into_body(), 16 * 1024 * 1024).await.unwrap();
    let json_val: Value = serde_json::from_slice(&bytes).unwrap_or_else(|_| json!({"raw": String::from_utf8_lossy(&bytes)}));
    (status, json_val)
}

#[tokio::test]
async fn temperature_floor_enforced_unit_and_http_400_plus_info_flag() {
    // Unit temperature checks
    assert_eq!(validate_sampling_temperature(None).unwrap(), 1.0);
    assert_eq!(validate_sampling_temperature(Some(0.6)).unwrap(), 0.6);
    assert_eq!(validate_sampling_temperature(Some(1.0)).unwrap(), 1.0);
    for bad in [0.0f32, 0.25, 0.59, -0.5, f32::NAN, f32::INFINITY] {
        assert!(validate_sampling_temperature(Some(bad)).is_err(), "should reject T={bad}");
    }

    // Without sidecar: /v1/info & /health expose action_predictor_loaded=false, /v1/action_predict -> 503
    let app_off = build_test_app(false);
    let (st_info, info_off) = send_json(&app_off, "GET", "/v1/info", None).await;
    assert_eq!(st_info, StatusCode::OK);
    assert_eq!(info_off["action_predictor_loaded"], json!(false));
    let (st_health, health_off) = send_json(&app_off, "GET", "/health", None).await;
    assert_eq!(st_health, StatusCode::OK);
    assert_eq!(health_off["action_predictor_loaded"], json!(false));
    let (st_503, _) = send_json(&app_off, "POST", "/v1/action_predict", Some(json!({"prompt": "state"}))).await;
    assert_eq!(st_503, StatusCode::SERVICE_UNAVAILABLE);

    // With sidecar loaded: /v1/info & /health expose action_predictor_loaded=true
    if env_file_path("ZINFER_TEST_WAM_SAFETENSORS").is_none() {
        return;
    }
    let app = build_test_app(true);
    let (st_info, info_on) = send_json(&app, "GET", "/v1/info", None).await;
    assert_eq!(st_info, StatusCode::OK);
    assert_eq!(info_on["action_predictor_loaded"], json!(true));
    let (st_health, health_on) = send_json(&app, "GET", "/health", None).await;
    assert_eq!(st_health, StatusCode::OK);
    assert_eq!(health_on["action_predictor_loaded"], json!(true));

    // Reject greedy 0.0 and sub-0.6 with HTTP 400
    for bad_t in [0.0, 0.3, 0.59, -1.0] {
        let (status, body) = send_json(
            &app,
            "POST",
            "/v1/action_predict",
            Some(json!({"prompt": "player at x=2 y=4", "temperature": bad_t})),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "expected 400 for T={bad_t}, got {body}");
    }

    // Default temperature (1.0) and floor temperature (0.6) succeed with full WAM v2.6 payload
    let (status, out) = send_json(
        &app,
        "POST",
        "/v1/action_predict",
        Some(json!({
            "prompt": "player sees locked door ahead",
            "candidate_actions": [0, 1, 9, 10],
            "candidate_controls": [[0.0,0.0,0.0,0.0], [1.0,0.0,0.0,0.5], [0.0,0.0,1.0,1.0], [0.2,-0.1,0.0,0.0]],
            "seed": 42
        })),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "unexpected error: {out}");
    assert_eq!(out["z_t"].as_array().unwrap().len(), 512);
    assert_eq!(out["action_logits"].as_array().unwrap().len(), 24);
    assert_eq!(out["control_pred"].as_array().unwrap().len(), 4);
    assert_eq!(out["domain_logits"].as_array().unwrap().len(), 3);
    assert!(out["value_conf"].as_f64().unwrap().is_finite());
    assert_eq!(out["fast_jepa_scores"].as_array().unwrap().len(), 4);
    assert_eq!(out["action_chunk_logits"].as_array().unwrap().len(), 6);
    assert_eq!(out["receding_control_chunk"].as_array().unwrap().len(), 2);
    assert!(out["progress_p"].as_f64().unwrap().is_finite());

    let (status_06, _) = send_json(
        &app,
        "POST",
        "/v1/action_predict",
        Some(json!({"prompt": "boundary temp check", "temperature": 0.6, "seed": 7})),
    )
    .await;
    assert_eq!(status_06, StatusCode::OK);
}

#[tokio::test]
async fn per_session_prowam_ring_state_tracks_multiturn_progress_and_bounds_capacity() {
    // 1. Bounded ring capacity & recency eviction unit check
    let mut ring = ActionSessionRing::new(3);
    assert_eq!(ring.capacity(), 3);
    assert_eq!(ring.update("s1", vec![1.0; 4], Some(1), Some(vec![0.1; 4])), 1);
    assert_eq!(ring.update("s2", vec![2.0; 4], Some(2), Some(vec![0.2; 4])), 1);
    assert_eq!(ring.update("s3", vec![3.0; 4], Some(3), Some(vec![0.3; 4])), 1);
    // Refresh s1 so s2 becomes oldest
    assert_eq!(ring.update("s1", vec![1.5; 4], Some(4), Some(vec![0.4; 4])), 2);
    assert_eq!(ring.update("s4", vec![4.0; 4], Some(5), Some(vec![0.5; 4])), 1);
    assert_eq!(ring.len(), 3);
    assert!(ring.get("s2").is_none(), "oldest session s2 should be evicted");
    assert_eq!(ring.get("s1").unwrap().turn_count, 2);
    assert_eq!(ring.get("s1").unwrap().prev_action_id, Some(4));
    assert!(ring.get("s3").is_some());
    assert!(ring.get("s4").is_some());

    // 2. Multi-turn HTTP ProWAM check: session carries (z_prev, prev_action_id, prev_control) across turns
    if env_file_path("ZINFER_TEST_WAM_SAFETENSORS").is_none() {
        return;
    }
    let app = build_test_app(true);

    // Turn 1 via `messages` (cold-start: z_prev = None)
    let (st1, turn1) = send_json(
        &app,
        "POST",
        "/v1/action_predict",
        Some(json!({
            "messages": [{"role": "user", "content": "Episode start: avatar at spawn (0, 0), red key east."}],
            "session_id": "ep-prowam-1",
            "temperature": 1.0,
            "seed": 11
        })),
    )
    .await;
    assert_eq!(st1, StatusCode::OK, "turn 1 failed: {turn1}");
    assert_eq!(turn1["session_turn"], json!(1));
    let p1 = turn1["progress_p"].as_f64().unwrap();

    // Turn 2 with SAME session_id vs cold-start WITHOUT session_id on the exact same Turn-2 prompt:
    // the stateful session MUST produce a different progress_p and z_prog_subgoal than cold-start!
    let turn2_prompt = "Step 2: moved east to (4, 0), picked up red key, approaching locked door.";
    let (st2_cold, turn2_cold) = send_json(
        &app,
        "POST",
        "/v1/action_predict",
        Some(json!({
            "prompt": turn2_prompt,
            "temperature": 1.0,
            "seed": 12
        })),
    )
    .await;
    assert_eq!(st2_cold, StatusCode::OK);
    assert_eq!(turn2_cold["session_turn"], json!(0));

    let (st2_sess, turn2_sess) = send_json(
        &app,
        "POST",
        "/v1/action_predict",
        Some(json!({
            "prompt": turn2_prompt,
            "session_id": "ep-prowam-1",
            "temperature": 1.0,
            "seed": 12
        })),
    )
    .await;
    assert_eq!(st2_sess, StatusCode::OK);
    assert_eq!(turn2_sess["session_turn"], json!(2));

    let p2_cold = turn2_cold["progress_p"].as_f64().unwrap();
    let p2_sess = turn2_sess["progress_p"].as_f64().unwrap();
    assert!(
        (p2_sess - p2_cold).abs() > 1e-6 || (p2_sess - p1).abs() > 1e-6,
        "expected ProWAM stateful progress_p ({p2_sess}) to diverge from cold-start ({p2_cold}, turn1={p1})"
    );
    assert_ne!(
        turn2_sess["z_prog_subgoal"], turn2_cold["z_prog_subgoal"],
        "stateful session should alter ProWAM z_prog_subgoal via stored (z_prev, prev_action_id, prev_control)"
    );
}

#[tokio::test]
async fn mission64_action_predict_multimodal_image_url_end_to_end() {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // Spin up a zero-GPU loopback ZMM1 mock multimodal encoder returning distinct BF16 embeddings
    // per image payload (simulating distinct Door-Maze frames seen by NativeCuda ViT).
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_srv = calls.clone();
    let hidden = 2048usize;

    let _srv = std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut stream = stream;
            let mut req_buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut header_end = None;
            let mut content_len = 0usize;
            while let Ok(n) = stream.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                req_buf.extend_from_slice(&tmp[..n]);
                if header_end.is_none()
                    && let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n")
                {
                    let hdr = String::from_utf8_lossy(&req_buf[..pos]);
                    for line in hdr.lines() {
                        if let Some((k, v)) = line.split_once(':')
                            && k.trim().eq_ignore_ascii_case("content-length")
                        {
                            content_len = v.trim().parse().unwrap_or(0);
                        }
                    }
                    header_end = Some(pos + 4);
                }
                if let Some(he) = header_end
                    && req_buf.len() >= he + content_len
                {
                    break;
                }
            }
            let Some(he) = header_end else { continue };
            let body_json: Value = serde_json::from_slice(&req_buf[he..he + content_len]).unwrap();
            let items = body_json["items"].as_array().unwrap();
            calls_srv.fetch_add(1, Ordering::Relaxed);

            // Build ZMM1 binary response: grid_thw=(1, 4, 4) -> 4 merged vision tokens per image.
            let n_tokens = 4u32;
            let mut zmm = Vec::new();
            zmm.extend_from_slice(b"ZMM1");
            zmm.extend_from_slice(&(hidden as u32).to_le_bytes());
            zmm.extend_from_slice(&(items.len() as u32).to_le_bytes());
            for (idx, it) in items.iter().enumerate() {
                let data_b64 = it["b64"].as_str().expect("ZMM1 sidecar request item must include `b64`");
                assert!(!data_b64.is_empty(), "ZMM1 sidecar item `b64` must be non-empty");
                let img_hash: u16 = data_b64
                    .bytes()
                    .fold((idx as u16).wrapping_add(1), |a, b| a.wrapping_mul(31).wrapping_add(u16::from(b)));
                zmm.extend_from_slice(&[0u8, 1u8, 0u8, 0u8]); // kind=Image, has_grid=1, extra_audio=0
                zmm.extend_from_slice(&1i32.to_le_bytes()); // T=1
                zmm.extend_from_slice(&4i32.to_le_bytes()); // H=4
                zmm.extend_from_slice(&4i32.to_le_bytes()); // W=4
                zmm.extend_from_slice(&n_tokens.to_le_bytes());
                for elem in 0..(n_tokens as usize * hidden) {
                    let bits = 0x3F80u16 ^ img_hash.wrapping_add((elem % 13) as u16);
                    zmm.extend_from_slice(&bits.to_le_bytes());
                }
            }
            let resp_hdr = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                zmm.len()
            );
            let _ = stream.write_all(resp_hdr.as_bytes());
            let _ = stream.write_all(&zmm);
            let _ = stream.flush();
        }
    });

    if env_file_path("ZINFER_TEST_WAM_SAFETENSORS").is_none() {
        return;
    }
    let mm_enc = Arc::new(zinfer::model::mm::MmEncoder::SidecarHttp {
        url: format!("http://{addr}"),
        hidden_size: hidden,
    });
    let app = build_test_app_with_mm(true, Some(mm_enc));

    let same_prompt = "Closed-loop Door Mazes 8x8 navigation: move agent disc to goal.";
    // 1. Text-only messages baseline (backward compatibility, 0 mm encoder calls).
    let (st_txt, out_txt) = send_json(
        &app,
        "POST",
        "/v1/action_predict",
        Some(json!({
            "messages": [{"role": "user", "content": same_prompt}],
            "temperature": 1.0,
            "seed": 5001
        })),
    )
    .await;
    assert_eq!(st_txt, StatusCode::OK, "text-only messages must succeed: {out_txt}");
    let txt_tokens = out_txt["input_tokens"].as_u64().unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 0, "text-only messages must not invoke mm_encoder");

    // 2. Two Door-Maze multimodal requests with IDENTICAL text prompt but DIFFERENT `image_url` data URIs
    //    (exact `door_mazes_closed_loop --policy wam` payload shape).
    let img_maze_a = "data:image/png;base64,TUFaRV9BX0ZSQV9QUklNQVJZ";
    let img_maze_b = "data:image/png;base64,TUFaRV9CX0ZSQV9TRUNPTkRBUlk=";
    let img_goal = "data:image/png;base64,R09BTF9GUkFNRV84WDg=";

    let (st_a, out_a) = send_json(
        &app,
        "POST",
        "/v1/action_predict",
        Some(json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_maze_a}},
                    {"type": "image_url", "image_url": {"url": img_goal}},
                    {"type": "text", "text": same_prompt}
                ]
            }],
            "candidate_actions": [0, 1, 2, 3, 4],
            "temperature": 1.0,
            "seed": 5001
        })),
    )
    .await;
    assert_eq!(st_a, StatusCode::OK, "multimodal maze A failed: {out_a}");

    let (st_b, out_b) = send_json(
        &app,
        "POST",
        "/v1/action_predict",
        Some(json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": img_maze_b}},
                    {"type": "image_url", "image_url": {"url": img_goal}},
                    {"type": "text", "text": same_prompt}
                ]
            }],
            "candidate_actions": [0, 1, 2, 3, 4],
            "temperature": 1.0,
            "seed": 5001
        })),
    )
    .await;
    assert_eq!(st_b, StatusCode::OK, "multimodal maze B failed: {out_b}");

    // Must have invoked mm_encoder twice and expanded `<|image_pad|>` tokens beyond text-only length.
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    let mm_tokens_a = out_a["input_tokens"].as_u64().unwrap();
    let mm_tokens_b = out_b["input_tokens"].as_u64().unwrap();
    assert!(
        mm_tokens_a > txt_tokens && mm_tokens_a == mm_tokens_b,
        "expected expanded vision tokens > text-only ({mm_tokens_a} vs {txt_tokens})"
    );

    // Distinct images MUST produce distinct WAM v2.6 latent states, action logits, subgoals, and
    // receding control chunks (no longer blindfolded!).
    let pa = out_a["progress_p"].as_f64().unwrap();
    let pb = out_b["progress_p"].as_f64().unwrap();
    assert!(pa.is_finite() && pb.is_finite());
    assert_ne!(out_a["z_t"], out_txt["z_t"]);
    assert_ne!(out_a["z_t"], out_b["z_t"]);
    assert_ne!(out_a["action_logits"], out_b["action_logits"]);
    assert_ne!(out_a["z_prog_subgoal"], out_b["z_prog_subgoal"]);
    assert_ne!(out_a["receding_control_chunk"], out_b["receding_control_chunk"]);

    // 3. Security guard: `file://` local media URL rejected with HTTP 400 when allow_local_media=false.
    let (st_file, body_file) = send_json(
        &app,
        "POST",
        "/v1/action_predict",
        Some(json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}},
                    {"type": "text", "text": same_prompt}
                ]
            }],
            "temperature": 1.0
        })),
    )
    .await;
    assert_eq!(
        st_file,
        StatusCode::BAD_REQUEST,
        "file:// URL must be rejected when allow_local_media=false: {body_file}"
    );
}
