# Changelog

All notable changes to `zinfer` are documented in this file.
Versioning follows [Semantic Versioning](https://semver.org/).

## [0.2.0-preview] - 2026-12-21

### Added
- **5-in-1 All-in-One Shared-Weights Serving**:
  - Added `/v1/embeddings`, `/v1/rerank`, `/v1/spotlight`, and `/v1/spotlight/lines` alongside `/v1/chat/completions`, `/v1/decisions`, and `/v1/systemone` — all sharing one trunk weight footprint with zero model swapping.
- **NVFP4 MoE + Pure-Additive DoRA Sidecar (`csrc/zinfer_nvfp4_moe.cu`, `src/model/dora_delta.rs`)**:
  - Native Blackwell `sm_120a` NVFP4 (`FP4 E2M1` + `FP8 E4M3` block-16 scales) fused MoE kernels, CUDA-graph-safe runtime DoRA delta injection (`--dora-delta`), and `tools/export_nvfp4_bundle.py`.
- **Next-Gen Lossless Speculative Decoding (`src/model/spec_runtime.rs`, `src/model/hyperspec_v2.rs`, `src/model/jetflash.rs`, `csrc/zinfer_spec_draft.cu`)**:
  - Added native `DFlash-2` parallel block-diffusion drafter (`--spec-mode dflash2`), `JetSpec` / `TreeSpark` CUDA-graphed tree verification, Optimal Block Verification (OBV), `SuffixDraft` prompt-ngram drafting, and distribution-preserving stochastic verification (`T=0.6..1.0`).
- **SealKV2.5-Polar & Consumer 12/16/24/32 GB Recipes (`deploy/recipes/`, `src/model/presets.rs`)**:
  - Added 12 self-describing JSON serving recipes (`12 / 16 / 24 / 32 GB` × `max_context / max_performance / max_features`), expert host-offload / residency budgeting, and `SealKV2.5-Polar` KV compression.
- **Omni-Modal Vision, Audio & World Action Model (`csrc/zinfer_mm.cu`, `src/model/vision.rs`, `src/model/audio.rs`, `src/model/action_predictor.rs`)**:
  - Native multimodal encoder paths + `/v1/action_predict` & `/v1/state/probe` endpoints.
- **Public C ABI, Dynamic Plugins & Python SDK (`include/zinfer.h`, `src/capi.rs`, `src/plugin.rs`, `examples/`, `sdk/python/`)**:
  - Added `zinfer.h` C ABI, dynamic plugin host (`/v1/plugins`), C examples, and `zinfer_sdk` Python package.

## [0.1.1] - 2026-12-16

### Added
- **Learned Latent Clipboard (`ZLC1`) & Hybrid BM25 / Latent-Cosine Store (`--clipboard-sidecar`, `/v1/clipboard*`)**:
  - Added `src/model/clipboard.rs`: orthonormal Rademacher-FWHT `Q4+RHT` codec (`272 B/slot` @ `d=512`, `>0.994` cosine, zero-iFWHT RHT-domain cosine scoring), SHA-256 content-addressed `lc_<24 hex>` handles, synthetic Radix slot keys (`0x8000_0000 | hash31`), and zero-VRAM CPU `ClipboardProjector` (`mm_embeds` injection preserving `rope_delta=0` for full MTP-3 + CUDA graphs).
  - Added SQLite FTS5 BM25 (`tokenchars '_./:-'`) + latent cosine RRF hybrid store (`src/server/persistence.rs`), HTTP `/v1/clipboard{,/search,/{id}}`, `extra_body.clipboard_refs` / `clipboard_query` auto-injection, and PLE-safe `SlotMeta::radix_overrides` (`src/scheduler/pool.rs`, `batcher.rs`) for multi-turn Radix prefix-cache hits across clipboard slots.
- **Layer-28 Linear Entropy Probe Halting (`--halt-mode entropy_probe`)**:
  - Added `HaltMode::EntropyProbe` (`src/model/arch.rs`, `src/model/workspace.rs`, `src/model/workspace_run.rs`) and fused CUDA kernel `zf_workspace_entropy_probe` (`csrc/zinfer_loop_cram.cu`, `csrc/zinfer_kernels.h`) evaluating `expm1(clip(dot(rms_norm(mean_hc(x)), w) + b, 0, 5))` on Layer-28 hidden states using optional `8 KiB` `entropy_probe.weight` (`[2048]` F32) + `entropy_probe.bias` (`[1]` F32) tensors embedded in 48-tensor v3 `loop_sidecar.safetensors`.
  - Supports **binary `T=1/T=3` routing (`--tau-p1 0.35 --tau-p2 -1.0`)**, halting low-entropy tokens at `T=1` and sending high-entropy tokens straight to `T=3` (skipping intermediate `T=2`).
  - Added `commit_p1` 1–3× depth over layers `[12..28)`, `HaltMode::Syndrome` (`--halt-mode syndrome`) & `HaltMode::PhaseLatch`, pre-coda `loop_cd_omega` contrastive decoding, and native GPU `self_certainty_*` / `deepconf_*` / `pass_counts` / `avg_passes` reporting in `zinfer_metrics`.
- **Shared-Weights 2-in-1 Clef-2 Decision Engine (`--decision-sidecar`)**:
  - In-process `JointSchemaHead` (`src/model/decision.rs`) serving `POST /v1/decisions`, `POST /decisions`, and `POST /v1/systemone` (`0` output tokens, zero LoRA switching, `~11–41 ms` GPU head latency).
- **Next Concept Modeling (`--ncm-sidecar`) & 32K–131K Long Output**:
  - Native CUDA-graph + MTP-3 safe SPHERE NCM sidecar (`src/model/ncm.rs`, `csrc/zinfer_ncm.cu`) with streak hysteresis + clean boundary grace, default `max_tokens=32767` (up to `131072`), and `MTP_KV_WINDOW=16384` with FP16 BOS sink preservation.
- **Multi-Arch CUDA (`sm_80/86/89/90a/120a`) & GSQ+RCO Quantization**:
  - Portable multi-arch dispatch (`ada-16g-laptop-1m`, `ampere-24g`, `blackwell-32g`, `hopper-80g`), `duorate_w4_hq`, `duorate_12gb` (`15.27 GiB` live at 1M `sealkv2`), FP8 E4M3 / NVFP4 dense linear paths, and SealKV rollback parity.

### Changed
- Rebranded binary/crate from `zenfer` to **`zinfer`**; defaulted `serve` to the `1M`-context `sealkv3` + zero-rerun `mtp` recipe.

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
