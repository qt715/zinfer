//! Deterministic CUDA-vs-PyTorch parity test for the Damped Potts CRAM free-energy solver
//! (`zf_ncm_cram_step_potts` in `zinfer_ncm.cu` and `zf_cram_descent_potts` in `zinfer_loop_cram.cu`)
//! against `hua35b/scripts/hua35b_omni/proto_cram_energy_descent.py` on real weights from
//! `ncm_u45_decoupled_cram_bf16.safetensors`.

use std::path::PathBuf;
use std::process::Command;

use zinfer::cuda::ffi;
use zinfer::cuda::runtime::{DeviceBuffer, Stream, kcheck, select_device};
use zinfer::model::arch::ArchConfig;
use zinfer::model::bundle::synthetic;
use zinfer::model::ncm::{NcmCramOverrides, NcmSidecar};

fn det_unit_rows(rows: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let mut ss = 0.0f64;
        for d in 0..dim {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f64) / ((1u64 << 31) as f64) - 1.0; // [-1, 1)
            let v = u as f32;
            out[r * dim + d] = v;
            ss += (v as f64) * (v as f64);
        }
        let inv = (1.0 / ss.sqrt().max(1e-12)) as f32;
        for d in 0..dim {
            out[r * dim + d] *= inv;
        }
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[derive(serde::Deserialize)]
struct PyCramRef {
    ek_norm: Vec<f32>,
    de_norm: Vec<f32>,
    s_star: Vec<f32>,
    steps_used: Vec<i32>,
}

fn run_pytorch_cram_ref(
    ckpt_path: &PathBuf,
    c_in: &[f32],
    c_ema_prev: &[f32],
    rows: usize,
    dim: usize,
    k_steps: usize,
    eta: f32,
) -> PyCramRef {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
    let py = repo_root.join("hua35b/.venv/bin/python");
    assert!(py.is_file(), "Python venv not found at {}", py.display());

    let dir = tempfile::tempdir().unwrap();
    let in_path = dir.path().join("c_in.bin");
    let ema_path = dir.path().join("c_ema.bin");
    let c_in_bytes: Vec<u8> = c_in.iter().flat_map(|v| v.to_le_bytes()).collect();
    let c_ema_bytes: Vec<u8> = c_ema_prev.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&in_path, &c_in_bytes).unwrap();
    std::fs::write(&ema_path, &c_ema_bytes).unwrap();

    let script = r#"
import json, sys
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

repo_root = Path(sys.argv[1])
ckpt_path = Path(sys.argv[2])
in_path = Path(sys.argv[3])
ema_path = Path(sys.argv[4])
rows, dim, k_steps, eta = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), float(sys.argv[8])

sys.path.insert(0, str(repo_root / "hua35b/scripts/hua35b_omni"))
import proto_cram_energy_descent as pced

with safe_open(str(ckpt_path), framework="pt", device="cpu") as f:
    obs_w = f.get_tensor("cram.obs_w").float()
    mem_w = f.get_tensor("cram.mem_w").float()
    obs_b = f.get_tensor("cram.obs_b").float()
    k_eff = f.get_tensor("cram.K_eff").float()
    b_bias = f.get_tensor("cram.B").float()

c_in = torch.from_numpy(np.fromfile(str(in_path), dtype=np.float32).reshape(rows, dim).copy())
c_ema = torch.from_numpy(np.fromfile(str(ema_path), dtype=np.float32).reshape(rows, dim).copy())

rel = pced.cram_relax_bptt_free(
    c_in, c_ema, obs_w, mem_w, obs_b, k_eff, b_bias,
    k_steps=k_steps, eta=eta,
    hoover_early_stop=True, monotonic_accept=True, damped_potts=True,
    eps_de=1e-4, tau_s=1e-3,
)
out = {
    "ek_norm": rel["ek_norm"].cpu().tolist(),
    "de_norm": rel["de_norm"].cpu().tolist(),
    "s_star": rel["s_star"].reshape(-1).cpu().tolist(),
    "steps_used": [int(x) for x in rel["steps_used"].cpu().tolist()],
}
print(json.dumps(out))
"#;

    let out = Command::new(&py)
        .env("CUDA_VISIBLE_DEVICES", "0")
        .arg("-c")
        .arg(script)
        .arg(&repo_root)
        .arg(ckpt_path)
        .arg(&in_path)
        .arg(&ema_path)
        .arg(rows.to_string())
        .arg(dim.to_string())
        .arg(k_steps.to_string())
        .arg(format!("{eta}"))
        .output()
        .expect("failed to run python reference");
    assert!(
        out.status.success(),
        "PyTorch reference failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).expect("failed to parse PyTorch JSON output")
}

#[test]
fn damped_potts_cram_cuda_vs_pytorch_parity_and_beta0_zero_drift() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().unwrap().to_path_buf();
    let ckpt = repo_root.join("hua35b/runs/qwen4_35b/proto_cram_ebm/ncm_u45_decoupled_cram_bf16.safetensors");
    assert!(ckpt.is_file(), "Decoupled CRAM checkpoint missing: {}", ckpt.display());

    let _dev = select_device(0, None).expect("GPU 0 required");
    let stream = Stream::new().unwrap();
    let arch = ArchConfig { hidden_size: 2048, ..synthetic::tiny_arch() };

    // 1. Default load must auto-detect decoupled damped Potts (beta=0.0, K=8, eta=0.25, Hoover=true).
    let sidecar = NcmSidecar::load(&ckpt, &arch, 4, 16, &stream).unwrap();
    let cram = sidecar.weights.cram.as_ref().expect("CRAM weights must be loaded");
    assert_eq!(cram.beta, 0.0, "cram.beta must be exactly 0.0");
    assert_eq!(cram.beta_tanh, 0.0, "cram.beta_tanh must be exactly 0.0");
    assert!(cram.damped_potts, "decoupled beta=0 checkpoint must auto-enable damped_potts");
    assert_eq!(cram.k_steps, 8, "decoupled beta=0 checkpoint must auto-default to K=8");
    assert!((cram.step_size - 0.25).abs() < 1e-7);
    assert!(cram.hoover_early_stop);
    assert!(cram.monotonic_accept);

    let rows = 16usize;
    let dim = sidecar.cfg.d_concept;
    let c_in = det_unit_rows(rows, dim, 0xCAFE_BABE_1234_5678);
    let c_ema = det_unit_rows(rows, dim, 0xDEAD_BEEF_9876_5432);

    // 2. Compare zinfer CUDA vs PyTorch proto_cram_energy_descent.py (K=8, eta=0.25)
    let cu_res = sidecar.eval_cram_host(&c_in, &c_ema, &stream).unwrap();
    let pt_res = run_pytorch_cram_ref(&ckpt, &c_in, &c_ema, rows, dim, 8, 0.25);

    let diff_e = max_abs_diff(&cu_res.cram_e, &pt_res.ek_norm);
    let diff_de = max_abs_diff(&cu_res.cram_de, &pt_res.de_norm);
    let diff_s = max_abs_diff(&cu_res.s_star, &pt_res.s_star);
    let steps_exact = cu_res.steps_used == pt_res.steps_used;
    let beta0_max_diff = max_abs_diff(&cu_res.c_out, &c_in);
    let beta0_bit_exact = cu_res.c_out.iter().zip(&c_in).all(|(a, b)| a.to_bits() == b.to_bits());

    println!(
        "[Damped Potts CRAM Parity K=8 eta=0.25] diff_energy={diff_e:.3e} diff_de={diff_de:.3e} diff_s_star={diff_s:.3e} steps_match={steps_exact} cu_steps={:?} pt_steps={:?} beta0_max_diff={beta0_max_diff:.1e} beta0_bit_exact={beta0_bit_exact}",
        cu_res.steps_used, pt_res.steps_used
    );

    assert!(diff_e < 1e-4, "CRAM energy max_abs_diff={diff_e} >= 1e-4");
    assert!(diff_de < 1e-4, "CRAM dE max_abs_diff={diff_de} >= 1e-4");
    assert!(diff_s < 1e-4, "CRAM s* max_abs_diff={diff_s} >= 1e-4");
    assert_eq!(cu_res.steps_used, pt_res.steps_used, "Hoover early-stop steps mismatch");
    assert_eq!(beta0_max_diff, 0.0, "beta=0 must leave c_out bit-identical");
    assert!(beta0_bit_exact, "beta=0 must be bit-identical to c_in");

    // 3. Also test eta=0.5 override (Part A sweep config)
    let ov_eta05 = NcmCramOverrides { damped: Some(true), steps: Some(8), eta: Some(0.5), ..Default::default() };
    let sidecar_eta05 = NcmSidecar::load_with_overrides(&ckpt, &arch, 4, 16, &stream, false, ov_eta05).unwrap();
    let cu_05 = sidecar_eta05.eval_cram_host(&c_in, &c_ema, &stream).unwrap();
    let pt_05 = run_pytorch_cram_ref(&ckpt, &c_in, &c_ema, rows, dim, 8, 0.5);

    let diff_e_05 = max_abs_diff(&cu_05.cram_e, &pt_05.ek_norm);
    let diff_de_05 = max_abs_diff(&cu_05.cram_de, &pt_05.de_norm);

    // 3b. Verify Hoover early-stop actually triggers (< K) with exact step-count parity at K=32, eta=0.5
    let ov_k32 = NcmCramOverrides { damped: Some(true), steps: Some(32), eta: Some(0.5), ..Default::default() };
    let sidecar_k32 = NcmSidecar::load_with_overrides(&ckpt, &arch, 4, 16, &stream, false, ov_k32).unwrap();
    let cu_32 = sidecar_k32.eval_cram_host(&c_in, &c_ema, &stream).unwrap();
    let pt_32 = run_pytorch_cram_ref(&ckpt, &c_in, &c_ema, rows, dim, 32, 0.5);

    let diff_e_32 = max_abs_diff(&cu_32.cram_e, &pt_32.ek_norm);
    let diff_de_32 = max_abs_diff(&cu_32.cram_de, &pt_32.de_norm);
    let diff_s_32 = max_abs_diff(&cu_32.s_star, &pt_32.s_star);
    println!(
        "[Damped Potts CRAM Hoover Early-Stop K=32 eta=0.50] diff_energy={diff_e_32:.3e} diff_de={diff_de_32:.3e} diff_s_star={diff_s_32:.3e} cu_steps={:?} pt_steps={:?}",
        cu_32.steps_used, pt_32.steps_used
    );
    assert!(diff_e_32 < 1e-4, "K=32 energy max_abs_diff={diff_e_32} >= 1e-4");
    assert!(diff_de_32 < 1e-4, "K=32 dE max_abs_diff={diff_de_32} >= 1e-4");
    assert!(diff_s_32 < 1e-4, "K=32 s* max_abs_diff={diff_s_32} >= 1e-4");
    assert!(cu_32.steps_used.iter().any(|&s| s < 32), "expected Hoover early-stop to trigger before K=32");
    assert_eq!(cu_32.steps_used, pt_32.steps_used, "K=32 Hoover early-stop steps mismatch");
    let diff_s_05 = max_abs_diff(&cu_05.s_star, &pt_05.s_star);
    println!(
        "[Damped Potts CRAM Parity K=8 eta=0.50] diff_energy={diff_e_05:.3e} diff_de={diff_de_05:.3e} diff_s_star={diff_s_05:.3e} cu_steps={:?} pt_steps={:?}",
        cu_05.steps_used, pt_05.steps_used
    );
    assert!(diff_e_05 < 1e-4, "eta=0.5 energy max_abs_diff={diff_e_05} >= 1e-4");
    assert!(diff_de_05 < 1e-4, "eta=0.5 dE max_abs_diff={diff_de_05} >= 1e-4");
    assert!(diff_s_05 < 1e-4, "eta=0.5 s* max_abs_diff={diff_s_05} >= 1e-4");
    assert_eq!(cu_05.steps_used, pt_05.steps_used, "eta=0.5 Hoover early-stop steps mismatch");

    // 4. Verify legacy U4.5-AB (beta != 0.0) stays in legacy undamped mode by default.
    let ab_ckpt = repo_root.join("hua35b/runs/qwen4_35b/v12_stage3_u45_ab/ncm_zinfer_bf16.safetensors");
    if ab_ckpt.is_file() {
        let ab_sidecar = NcmSidecar::load(&ab_ckpt, &arch, 4, 16, &stream).unwrap();
        let ab_cram = ab_sidecar.weights.cram.as_ref().unwrap();
        assert_ne!(ab_cram.beta, 0.0);
        assert!(!ab_cram.damped_potts, "legacy U4.5-AB with beta!=0 must stay in legacy undamped mode");
        assert_eq!(ab_cram.k_steps, 6);
    }
}

#[test]
fn loop_cram_descent_potts_matches_reference() {
    let _dev = select_device(0, None).expect("GPU 0 required");
    let stream = Stream::new().unwrap();

    let b = 4usize;
    let m = 16usize;
    let c = 8usize;
    let d = 32usize;
    let mc = m * c;

    let slot_ctx = det_unit_rows(b * m, d, 0x1111_2222_3333_4444);
    let obs_w = det_unit_rows(c, d, 0x5555_6666_7777_8888);
    let obs_b: Vec<f32> = (0..c).map(|i| -0.15 + 0.04 * (i as f32)).collect();
    let bstat: Vec<f32> = (0..mc).map(|i| ((i as f32 * 0.37).sin()) * 0.2).collect();
    let proto = det_unit_rows(mc, d, 0x9999_AAAA_BBBB_CCCC);

    // Symmetric zero-block-diagonal K_eff [mc, mc]
    let mut k_eff = vec![0.0f32; mc * mc];
    for i in 0..mc {
        for j in (i + 1)..mc {
            if i / c == j / c {
                continue;
            }
            let v = (((i * 31 + j * 17) as f32).sin()) * 0.05;
            k_eff[i * mc + j] = v;
            k_eff[j * mc + i] = v;
        }
    }

    let d_ctx = zinfer::model::weights::DeviceVec::from_slice(&slot_ctx).unwrap();
    let d_ow = zinfer::model::weights::DeviceVec::from_slice(&obs_w).unwrap();
    let d_ob = zinfer::model::weights::DeviceVec::from_slice(&obs_b).unwrap();
    let d_bs = zinfer::model::weights::DeviceVec::from_slice(&bstat).unwrap();
    let d_k = zinfer::model::weights::DeviceVec::from_slice(&k_eff).unwrap();
    let d_proto = zinfer::model::weights::DeviceVec::from_slice(&proto).unwrap();
    let d_vecs = DeviceBuffer::alloc(b * m * d * 4).unwrap();
    let d_e = DeviceBuffer::alloc(b * 4).unwrap();
    let d_s = DeviceBuffer::alloc(b * mc * 4).unwrap();
    let d_steps = DeviceBuffer::alloc(b * 4).unwrap();

    let eta = 0.25f32;
    let steps = 8i32;
    let eps_de = 1e-4f32;
    let tau_s = 1e-3f32;

    kcheck(
        unsafe {
            ffi::zf_cram_descent_potts(
                d_ctx.ptr(), d_ow.ptr(), d_ob.ptr(), d_bs.ptr(), d_k.ptr(), d_proto.ptr(),
                b as i32, m as i32, c as i32, d as i32, steps, eta,
                1, 1, 1, eps_de, tau_s,
                d_vecs.as_ptr(), d_e.as_ptr(), d_s.as_ptr(), d_steps.as_ptr(),
                stream.raw(),
            )
        },
        "zf_cram_descent_potts",
    )
    .unwrap();
    stream.synchronize().unwrap();

    let mut cu_e = vec![0.0f32; b];
    let mut cu_s = vec![0.0f32; b * mc];
    let mut cu_steps = vec![0i32; b];
    d_e.copy_to_host_sync(0, &mut cu_e).unwrap();
    d_s.copy_to_host_sync(0, &mut cu_s).unwrap();
    d_steps.copy_to_host_sync(0, &mut cu_steps).unwrap();

    // CPU reference for exact damped Potts free energy + Hoover early-stop
    let softmax_slots = |u: &[f32]| -> Vec<f32> {
        let mut p = vec![0.0f32; mc];
        for sl in 0..m {
            let base = sl * c;
            let mx = u[base..base + c].iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sm = 0.0f32;
            for cl in 0..c {
                let e = (u[base + cl] - mx).exp();
                p[base + cl] = e;
                sm += e;
            }
            for cl in 0..c {
                p[base + cl] /= sm;
            }
        }
        p
    };
    let eval_f = |p: &[f32], bias: &[f32]| -> (f32, Vec<f32>) {
        let mut kp = vec![0.0f32; mc];
        let mut f = 0.0f32;
        for i in 0..mc {
            let mut acc = 0.0f32;
            for j in 0..mc {
                acc += k_eff[i * mc + j] * p[j];
            }
            kp[i] = acc;
            f += -0.5 * p[i] * acc - p[i] * bias[i] + p[i] * p[i].max(1e-12).ln();
        }
        (f, kp)
    };

    for bi in 0..b {
        let mut bias = vec![0.0f32; mc];
        for sl in 0..m {
            let ctx_row = &slot_ctx[(bi * m + sl) * d..(bi * m + sl + 1) * d];
            for cl in 0..c {
                let ow_row = &obs_w[cl * d..(cl + 1) * d];
                let dot: f32 = ctx_row.iter().zip(ow_row).map(|(x, y)| x * y).sum();
                bias[sl * c + cl] = dot + obs_b[cl] + bstat[sl * c + cl];
            }
        }
        let mut u = bias.clone();
        let mut p = softmax_slots(&u);
        let (mut f_curr, mut kp) = eval_f(&p, &bias);
        let mut st_used = 0i32;
        for _ in 0..steps {
            let mut u_cand: Vec<f32> = (0..mc).map(|i| (1.0 - eta) * u[i] + eta * (kp[i] + bias[i])).collect();
            let mut p_cand = softmax_slots(&u_cand);
            let (mut f_cand, mut kp_cand) = eval_f(&p_cand, &bias);
            let mut accepted = f_cand <= f_curr;
            if !accepted {
                let eta_bt = 0.5 * eta;
                u_cand = (0..mc).map(|i| (1.0 - eta_bt) * u[i] + eta_bt * (kp[i] + bias[i])).collect();
                p_cand = softmax_slots(&u_cand);
                (f_cand, kp_cand) = eval_f(&p_cand, &bias);
                accepted = f_cand <= f_curr;
            }
            let de = f_cand - f_curr;
            let linf = p_cand.iter().zip(&p).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            if accepted {
                u = u_cand;
                p = p_cand;
                kp = kp_cand;
                f_curr = f_cand;
            }
            st_used += 1;
            if !accepted || de > -(eps_de * m as f32) || linf < tau_s {
                break;
            }
        }
        let ref_e = f_curr / (m as f32);
        let e_diff = (cu_e[bi] - ref_e).abs();
        let s_diff = max_abs_diff(&cu_s[bi * mc..(bi + 1) * mc], &p);
        assert!(e_diff < 1e-5, "loop_cram batch {bi} energy diff {e_diff}");
        assert!(s_diff < 1e-5, "loop_cram batch {bi} s* diff {s_diff}");
        assert_eq!(cu_steps[bi], st_used, "loop_cram batch {bi} steps mismatch");
    }
}
