//! Compiles the five `csrc/*.cu` kernel translation units with nvcc into the static library
//! `libzinfer_kernels.a`, then links `cudart` and `cublas` dynamically.
//!
//! Environment overrides:
//! - `CUDA_HOME` (default `/opt/cuda`), `NVCC` (default `$CUDA_HOME/bin/nvcc`)
//! - `ZINFER_CUDA_ARCH` (default `120`, i.e. `sm_120` / RTX 5090)
//! - `ZINFER_SKIP_CUDA_BUILD=1`: skip nvcc entirely. Only for `cargo check` / `cargo doc` on hosts
//!   without a CUDA toolchain; anything that links (binaries, tests) needs the kernels.

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

const KERNEL_UNITS: [&str; 5] = ["zinfer_w4_moe", "zinfer_deltanet", "zinfer_attn_qsa", "zinfer_loop_cram", "zinfer_sampler"];

fn nvcc_compile(nvcc: &Path, arch: &str, src: &Path, include: &Path, obj: &Path) -> Result<(), String> {
    let mut cmd = Command::new(nvcc);
    cmd.args([
        "--expt-relaxed-constexpr",
        &format!("-gencode=arch=compute_{arch},code=sm_{arch}"),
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
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let csrc = manifest.join("csrc");

    println!("cargo:rerun-if-changed={}", csrc.join("zinfer_kernels.h").display());
    for unit in KERNEL_UNITS {
        println!("cargo:rerun-if-changed={}", csrc.join(format!("{unit}.cu")).display());
    }
    for var in ["CUDA_HOME", "NVCC", "ZINFER_CUDA_ARCH", "ZINFER_SKIP_CUDA_BUILD"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    if env::var("ZINFER_SKIP_CUDA_BUILD").is_ok_and(|v| v == "1") {
        return;
    }

    let cuda_home = PathBuf::from(env::var("CUDA_HOME").unwrap_or_else(|_| "/opt/cuda".into()));
    let nvcc = env::var("NVCC").map(PathBuf::from).unwrap_or_else(|_| cuda_home.join("bin/nvcc"));
    let arch = env::var("ZINFER_CUDA_ARCH").unwrap_or_else(|_| "120".into());

    // The translation units are independent: compile them concurrently.
    let objs: Vec<PathBuf> = KERNEL_UNITS.iter().map(|u| out.join(format!("{u}.o"))).collect();
    let errors: Vec<String> = std::thread::scope(|s| {
        let handles: Vec<_> = KERNEL_UNITS
            .iter()
            .zip(&objs)
            .map(|(unit, obj)| {
                let src = csrc.join(format!("{unit}.cu"));
                let (nvcc, arch, csrc) = (&nvcc, &arch, &csrc);
                s.spawn(move || nvcc_compile(nvcc, arch, &src, csrc, obj))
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
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
