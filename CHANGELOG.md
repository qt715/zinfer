# Changelog

All notable changes to `zinfer` are documented in this file.
Versioning follows [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-08

Initial standalone release of `zinfer` — native Rust 2024 + CUDA (`sm_120`) inference engine for `Hua-35B` (`Qwen4-35B-A3B-UpLoop`), succeeding `warpd` (WARP).

### Added
- **Core Engine & Unified C ABI (`csrc/zinfer_kernels.h`, `src/`)**:
  - Full `Qwen4-35B-A3B` architecture: 4-stream `GatedResidual` Hyper-Connections (`2·sigmoid(inject/4)`), 30 Gated DeltaNet layers, 10 Full-GQA + native QSA sparse attention layers (`16Q/2KV × 256`, `compress_ratio = 4`, `budget = 2048`), 256-expert top-8 MoE + sigmoid-gated shared expert, Layer-1 CPU-mmap PLE/Engram (`160M×128` int8 shards with `MADV_RANDOM`), and native MTP-3 head.
  - Full `Hua-35B-UpLoop` stack: layerwise channel-gated recurrence (`R=1..3`), Global CRAM 6-step Hopfield-Tank associative memory (`M=16, C=8`), zero-param ProbFormer $O(D)$ analytical variance propagation, EBR `EnergyHead` + 1-step refinement, adaptive halting (`off | soft | early_exit`), Over-Refusal orthogonal projection, and live guarded WSP runtime (`/v1/wsp/inspect|patch|rollback`).
  - RadixAttention prefix cache (`ZF_KV_BLOCK = 16`) with GPU + pinned-CPU GDN/PLE recurrent state checkpointing, Swarm continuous batcher, code-safe DRY penalty, `llguidance` strict tool-call grammar, and Axum OpenAI HTTP/SSE server + SQLite persistence.
- **Blackwell `sm_120` Kernel Performance Engineering (Pass 2)**:
  - 5-slice optimization across `zinfer_w4_moe.cu`, `zinfer_deltanet.cu`, `zinfer_attn_qsa.cu`, `zinfer_loop_cram.cu` + `engine.rs`, and `scheduler/` + `sampling/` + `ple.rs` + `zinfer_sampler.cu` with zero compiler warnings (`-Werror=all-warnings`) and zero register spills.
  - 8-CTA clustered GQA FlashDecoding, register-resident 128×128 single-token GDN decode, fused shared-memory CRAM descent, vectorized `float4` logit/top-K scans, and expanded CUDA Graph capture across `R=1..3` decode & MTP steps.
- **Zero-Rerun Speculative Verification (Pass 3)**:
  - Prefix-causal GDN + PLE recurrent state capture during speculative verification (`restore_prefix`), eliminating the full 40-layer rerun on partial/zero MTP acceptance (`154.81 tok/s` on `binary_search` code, `+149%` vs Pass 2; `184.61 tok/s` on `count60`, exact `17 × 23 = 391`).
- **`1M`-Context-in-`24 GiB` Upgrade (Pass 4)**:
  - Eliminated full-sequence `idx_raw` (`-2.75 GiB` @ 1M) and quantized `idx_pool` to Q8 (`0.322 GiB` @ 1M) via a per-sequence 4-token active tail accumulator.
  - Added native **SealKV BMS-16 (`--kv-dtype sealkv3` and `--kv-dtype sealkv2`)**: block-mean subtraction + warp-register Rademacher-FWHT + 3-bit/2-bit Lloyd-Max bitplane packing on completed 16-token Radix blocks with FP16 sink/tail preservation (`2.67×–2.94×` lower error vs naive uniform quantization).
  - Bounded MTP KV cache to a `4096`-token sliding ring (`< 2 MiB` @ 1M) and tiled QSA scoring in 64-row chunks (`64 MiB` scratch).
  - Verified byte-exact `1M` (`1,048,576`) context VRAM budget for `Hua-35B-UpLoop R=3` + `duorate_22gb`: **`22.376 GiB`** (`sealkv3`) and **`21.126 GiB`** (`sealkv2`).
  - Verified live RTX 5090 serving on `Hua-35B-P-m4-m7` (`duorate_22gb`): `21.18 GiB` VRAM @ `131K` `q8` (`187.45 / 169.05 tok/s` MTP-3, `2.50 s` warm start), `23.59 GiB` live `nvidia-smi` VRAM @ `1M` `sealkv3` (`176.36 / 124.38 tok/s`), and `22.34 GiB` live VRAM @ `1M` `sealkv2` (`179.84 / 134.85 tok/s`), all exact `17 × 23 = 391`.
- **Bundle Tooling (`tools/export_zinfer_bundle.py`, `tools/parity_test.py`)**:
  - Added `duorate_22gb`, `duorate_w3_w4`, and `w4_g128` group-128 export recipes and NumPy parity verification (`6.7e-5` max logit diff on plain stack).
- **Test Suite**: 61/61 passing tests (`50` CPU + `11` live CUDA `gpu_engine` tests).
