//! Compiles the `csrc/*.cu` kernel translation units with nvcc into the static library
//! `libzinfer_kernels.a`, then links `cudart`, `cublas`, and `cublasLt` dynamically.
//!
//! Environment overrides:
//! - `CUDA_HOME` (default `/opt/cuda`), `NVCC` (default `$CUDA_HOME/bin/nvcc`)
//! - `ZINFER_CUDA_ARCH` (default `120a`): single arch, comma/space list, or named preset:
//!   - `ampere`          -> `80,86` (A100, RTX 3090/3080/A6000)
//!   - `ada` | `laptop`  -> `89`    (RTX 4090 / 4090M Laptop / L40S)
//!   - `hopper`          -> `90a`   (H100 / H200)
//!   - `blackwell`       -> `120a`  (RTX 5090)
//!   - `all` | `portable` -> `80,86,89,90a,120a` (single multi-arch fatbin)
//! - `ZINFER_NO_MEMCPY_BATCH=1`: disable CUDA 13 `cudaMemcpyBatchAsync` (use `cudaMemcpyAsync` loop)
//! - `ZINFER_SKIP_CUDA_BUILD=1`: skip nvcc entirely. Only for `cargo check` / `cargo doc` on hosts
//!   without a CUDA toolchain; anything that links (binaries, tests) needs the kernels.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const KERNEL_UNITS: [&str; 11] = [
    "zinfer_w4_moe",
    "zinfer_nvfp4_moe",
    "zinfer_deltanet",
    "zinfer_attn_qsa",
    "zinfer_loop_cram",
    "zinfer_loopres",
    "zinfer_sampler",
    "zinfer_spec_draft",
    "zinfer_fp8",
    "zinfer_ncm",
    "zinfer_mm",
];

fn expand_cuda_archs(spec: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in spec.split([',', ' ', ';']).map(str::trim).filter(|s| !s.is_empty()) {
        let expanded: &[&str] = match raw.to_ascii_lowercase().as_str() {
            "ampere" => &["80", "86"],
            "ada" | "laptop" | "4090" | "4090m" => &["89"],
            "hopper" => &["90a"],
            "blackwell" | "5090" => &["120a"],
            "all" | "portable" | "multi" => &["80", "86", "89", "90a", "120a"],
            _ => &[],
        };
        if !expanded.is_empty() {
            for a in expanded {
                let s = (*a).to_string();
                if !out.contains(&s) {
                    out.push(s);
                }
            }
        } else {
            let cleaned = raw.trim_start_matches("sm_").trim_start_matches("compute_").to_string();
            if !cleaned.is_empty() && !out.contains(&cleaned) {
                out.push(cleaned);
            }
        }
    }
    if out.is_empty() {
        out.push("120a".to_string());
    }
    out
}

fn detect_cuda_version(nvcc: &Path) -> Option<(u32, u32)> {
    let out = Command::new(nvcc).arg("--version").output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines() {
        if let Some(idx) = line.find("release ") {
            let rest = &line[idx + "release ".len()..];
            let ver = rest.split([',', ' ']).next()?.trim();
            let mut parts = ver.split('.');
            let major = parts.next()?.parse::<u32>().ok()?;
            let minor = parts.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
            return Some((major, minor));
        }
    }
    None
}

fn nvcc_compile(nvcc: &Path, archs: &[String], src: &Path, include: &Path, obj: &Path) -> Result<(), String> {
    let mut cmd = Command::new(nvcc);
    cmd.arg("--expt-relaxed-constexpr");
    for arch in archs {
        cmd.arg(format!("-gencode=arch=compute_{arch},code=sm_{arch}"));
    }
    cmd.args([
        "-Xcompiler",
        "-fPIC",
        "-O3",
        "-lineinfo",
        "-std=c++20",
        "-Werror=all-warnings",
    ]);
    cmd.arg("-I").arg(include);
    cmd.arg("-c").arg(src).arg("-o").arg(obj);
    let out = cmd.output().map_err(|e| format!("failed to spawn {cmd:?}: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "nvcc failed for {} ({}):\n{}{}",
            src.display(),
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(())
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(zinfer_cuda_13)");
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let csrc = manifest.join("csrc");

    println!("cargo:rerun-if-changed={}", csrc.join("zinfer_kernels.h").display());
    println!("cargo:rerun-if-changed={}", csrc.join("zinfer_pdl.cuh").display());
    for unit in KERNEL_UNITS {
        println!("cargo:rerun-if-changed={}", csrc.join(format!("{unit}.cu")).display());
    }
    for var in ["CUDA_HOME", "NVCC", "ZINFER_CUDA_ARCH", "ZINFER_NO_MEMCPY_BATCH", "ZINFER_SKIP_CUDA_BUILD"] {
        println!("cargo:rerun-if-env-changed={var}");
    }

    let arch_spec = env::var("ZINFER_CUDA_ARCH").unwrap_or_else(|_| "120a".into());
    let archs = expand_cuda_archs(&arch_spec);
    println!("cargo:rustc-env=ZINFER_COMPILED_CUDA_ARCHS={}", archs.join(","));

    if env::var("ZINFER_SKIP_CUDA_BUILD").is_ok_and(|v| v == "1") {
        return;
    }

    let cuda_home = PathBuf::from(env::var("CUDA_HOME").unwrap_or_else(|_| "/opt/cuda".into()));
    let nvcc = env::var("NVCC").map(PathBuf::from).unwrap_or_else(|_| cuda_home.join("bin/nvcc"));

    let no_batch = env::var("ZINFER_NO_MEMCPY_BATCH").is_ok_and(|v| v == "1");
    // Graph-capturable cudaMemcpyBatchAsync requires CUDA >= 13.5 (CUDA 13.4 returns
    // cudaErrorStreamCaptureUnsupported = 900 inside cudaStreamBeginCapture).
    if !no_batch && detect_cuda_version(&nvcc).is_some_and(|v| v >= (13, 5)) {
        println!("cargo:rustc-cfg=zinfer_cuda_13");
    }
    // The translation units are independent: compile them concurrently.
    let objs: Vec<PathBuf> = KERNEL_UNITS.iter().map(|u| out.join(format!("{u}.o"))).collect();
    let errors: Vec<String> = std::thread::scope(|s| {
        let handles: Vec<_> = KERNEL_UNITS
            .iter()
            .zip(&objs)
            .map(|(unit, obj)| {
                let src = csrc.join(format!("{unit}.cu"));
                let (nvcc, archs, csrc) = (&nvcc, &archs, &csrc);
                s.spawn(move || nvcc_compile(nvcc, archs, &src, csrc, obj))
            })
            .collect();
        handles.into_iter().filter_map(|h| h.join().expect("nvcc thread panicked").err()).collect()
    });
    if !errors.is_empty() {
        panic!("{}", errors.join("\n"));
    }

    let lib = out.join("libzinfer_kernels.a");
    let _ = std::fs::remove_file(&lib);
    let status = Command::new("ar").arg("crs").arg(&lib).args(&objs).status().expect("failed to spawn ar");
    assert!(status.success(), "ar failed: {status}");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=zinfer_kernels");
    for libdir in ["lib64", "lib", "targets/x86_64-linux/lib"] {
        let p = cuda_home.join(libdir);
        if p.exists() {
            println!("cargo:rustc-link-search=native={}", p.display());
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", p.display());
        }
    }
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=cublas");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
