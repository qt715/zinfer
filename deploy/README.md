# Multi-Architecture `zinfer` Inference Setups (Ampere / Ada / Hopper / Blackwell)

`zinfer` compiles and runs natively across four NVIDIA GPU generations from a single codebase, either as a per-architecture native binary or a single multi-arch fatbin (`ZINFER_CUDA_ARCH=all`).

## Architecture Support Matrix

| Architecture | GPUs | `ZINFER_CUDA_ARCH` | Paged Attention Kernel | PDL (`sm_90+`) | Dense FP8 (`cublasLt`) | Dense NVFP4 | Recommended Bundle | Serve Preset |
|---|---|---|---|---|---|---|---|---|
| **Ampere** | A100 80G (`sm_80`), RTX 3090 / A6000 (`sm_86`) | `ampere` (`80,86`) | Single-CTA 8-warp (`nocluster`) | Auto OFF | Auto OFF (BF16 Tensor Cores) | OFF | `duorate_24gb` (24G) / `duorate_w4_hq` (80G) | `ampere-24g`, `ampere-80g` |
| **Ada Lovelace** | **RTX 4090M Laptop 16G**, RTX 4090 24G, L40S 48G (`sm_89`) | `ada` / `laptop` (`89`) | Single-CTA 8-warp (`nocluster`) | Auto OFF | Native ON (`E4M3`) | OFF | `duorate_16gb` (16G laptop) / `duorate_24gb` (24G) / `duorate_w4_hq` (48G) | `ada-16g-laptop`, `ada-24g`, `ada-48g` |
| **Hopper** | H100 80G, H200 141G (`sm_90a`) | `hopper` (`90a`) | 8-CTA DSM Cluster | Native ON | Native ON (`E4M3` + FP8-HC) | OFF | `duorate_w4_hq` (`23 GiB`) + NCM + Clef-2 | `hopper-80g` |
| **Blackwell** | RTX 5090 32G (`sm_120a`) | `blackwell` (`120a`) | 8-CTA DSM Cluster | Native ON | Native ON (`E4M3`) | Native ON | `duorate_w4_hq` (`23 GiB`) + NCM + Clef-2 | `blackwell-32g` |
| **Portable Fatbin** | All of the above in one binary | `all` (`80,86,89,90a,120a`) | Runtime CC dispatch | Runtime CC dispatch | Runtime CC dispatch (`auto`) | Runtime CC dispatch | Per host VRAM | `auto` |

## Runtime Hardware Gating (No Manual Footguns)

- **PDL (`csrc/zinfer_pdl.cuh`)**: `zf_pdl_enabled()` checks `cudaDevAttrComputeCapabilityMajor >= 9` at runtime. Ampere and Ada never emit `cudaLaunchAttributeProgrammaticStreamSerialization`.
- **Paged Attention (`csrc/zinfer_attn_qsa.cu`)**: `zf_attn_paged()` checks `cc_major >= 9`. Hopper and Blackwell launch the 8-CTA Distributed Shared Memory cluster kernel via `cudaLaunchKernelEx`; Ampere and Ada launch `attn_paged_kernel_nocluster` (single-CTA 8-warp cooperative KV-reuse FlashDecoding). Set `ZINFER_ATTN_NOCLUSTER=1` on Hopper/Blackwell for A/B parity checks.
- **Dense FP8 / NVFP4 (`src/cuda/runtime.rs`)**: `DensePrecisionConfig::resolve_for_current_device()` gates `ZINFER_DENSE_FP8` / `ZINFER_FP8_HC` on `sm_89+` (supports `ZINFER_DENSE_FP8=auto`) and `ZINFER_DENSE_NVFP4` on `sm_100+`, automatically falling back to FP8 or BF16 with a startup notice on older GPUs.
- **CUDA 12.x vs 13.x (`build.rs` + `src/cuda/runtime.rs`)**: `build.rs` parses `nvcc --version` and enables `cudaMemcpyBatchAsync` only on CUDA 13+, falling back to `cudaMemcpyAsync` loops on CUDA 12.x hosts (or when `ZINFER_NO_MEMCPY_BATCH=1`).

## Quick Commands

```bash
# 1. Build for a specific arch or portable multi-arch fatbin
./deploy/build-arch.sh ampere     # sm_80 + sm_86
./deploy/build-arch.sh ada        # sm_89 (RTX 4090 / 4090M laptop)
./deploy/build-arch.sh hopper     # sm_90a (H100 / H200)
./deploy/build-arch.sh blackwell  # sm_120a (RTX 5090)
./deploy/build-arch.sh all        # single fatbin for all 4 generations

# 2. Launch with a hardware preset (or `auto`)
./deploy/serve-preset.sh auto --bundle /path/to/bundle --port 8089
./deploy/serve-preset.sh ada-16g-laptop --bundle ~/models/Qwen4-35B-A3B-zinfer-16gb --port 8089
./deploy/serve-preset.sh ampere-24g --bundle /path/to/bundle-24gb --port 8089
./deploy/serve-preset.sh hopper-80g --bundle /path/to/Hua-35B-v13.1-Agentic-zinfer --decision-sidecar /path/to/clef2 --port 8089

# 3. Deploy directly to RTX 4090M laptop over Tailscale
./deploy/deploy-laptop.sh laptop ~/zinfer
```
