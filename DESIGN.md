# `zinfer` — Native Rust + CUDA Inference Engine for `Hua-35B` (`Qwen4-35B-A3B-UpLoop`)

## 1. Mission & Design Philosophy
`zinfer` is a standalone, zero-Python-at-runtime **Rust 2024 + CUDA (`sm_120`, RTX 5090)** inference engine purpose-built for **`Hua-35B`** (`Qwen/Qwen4-35B-A3B` upcycled with UpLoop + CRAM + EBR + ProbFormer + LoopMax + WSP + Adaptive Halting) — the spiritual successor to **WARP (`warpd`)**.

It adapts and elevates every proven systems pattern from WARP (paged Q4/Q8/SealKV BMS-16 KV pool, chunked WY Gated DeltaNet prefill, CUDA-Graph batched decode, RadixAttention prefix cache with recurrent state checkpoints, Swarm continuous batcher, `llguidance` strict tool grammar, code-safe DRY sampling, Axum OpenAI SSE API) for Qwen4-35B's 4-stream Hyper-Connections, 256-expert top-8 MoE, Layer-1 PLE/Engram, native QSA sparse attention, native MTP-3 drafter, and Hua-35B's looped associative reasoning stack.

**Performance & Memory Target (Single 24 GiB–32 GiB GPU, RTX 5090 `sm_120`):**
- Standard `131K` Q8 KV (`duorate_22gb` `~16.9 GiB` weights) + PLE (CPU mmap `MADV_RANDOM`) + MTP-3 + UpLoop `R=3`: `<= 21.5 GiB` VRAM.
- Full **`1M` (`1,048,576`) context** inside `24 GiB` VRAM (`duorate_22gb` + zero-`idx_raw` Q8 `idx_pool` + windowed `4096`-token MTP KV + **SealKV BMS-16**): **`22.376 GiB`** (`sealkv3`) / **`21.126 GiB`** (`sealkv2`) including `UpLoop R=3` (`EngineConfig::estimate_vram` verified byte-exact).
- Decode throughput: `>180 tok/s` (`R=1` + zero-rerun MTP-3 + CUDA Graphs; `184.6 tok/s` on `count60`, `154.8 tok/s` on `binary_search` code already verified on heavier `20.3 GiB` BF16-attn HQ bundle).
---

## 2. Exact `Hua-35B` (`Qwen4-35B-A3B`) Architecture Constants
Verified 1:1 against `../hua35b/models/Qwen4-35B-A3B/config.json` and `../hua35b/scripts/tpu_qwen4_jax.py`:

| Parameter | Value | Notes |
|---|---:|---|
| `HIDDEN` | `2048` | Single-stream hidden width `D` |
| `HC_COUNT` | `4` | 4-stream Hyper-Connections (`GatedResidual`), `HC_DIM = 8192` |
| `HC_LOW_RANK` | `256` | `input_mix_weight_down [256, 8192]`, `up [8192, 256]`, `inject [4, 8192]` |
| `NUM_LAYERS` | `40` | 30 `linear_attention` (GDN) + 10 `full_attention` (QSA) at `i % 4 == 3` |
| `VOCAB` | `248320` | Untied `embed_tokens` & `lm_head`, `eos_token_id = 248044` |
| `RMS_EPS` | `1e-6` | Standard RMSNorm uses `(1 + w)`; GDN `RMSNormGated` uses raw `w` + `sigmoid(z)`! |
| `ROPE_THETA` | `10_000_000.0` | `partial_rotary_factor = 0.25` → `ROTARY_DIM = 64`, interleaved MRoPE `[11, 11, 10]` |
| **Full-GQA + QSA** | `16` Q / `2` KV × `256` | `q_proj` outputs `2 * 16 * 256 = 8192` (Q + sigmoid output gate); `q_norm`/`k_norm` `(1+w)`; native QSA indexer: `4` Q heads / `1` KV head × `128`, `compress_ratio = 4`, `budget = 2048` |
| **Gated DeltaNet** | `16` K / `32` V × `128` | `conv_dim = 8192` (`q:2048, k:2048, v:4096`), `conv_k = 4`, `z:4096`, `a:32`, `b:32`, `A_log:32`, `dt_bias:32`, `norm:128` |
| **Layer-1 PLE / Engram** | `layer 1` | `160,003,584 × 128` int8 mmap table (128 shards on CPU RAM, 0 GPU VRAM), `ngram_size = 3`, `heads_per_ngram = 8`, `ple_conv_k = 4`, `key_proj [8192, 2048]`, `value_proj [2048, 2048]` |
| **Sparse MoE** | `256` experts, `top-8` | `moe_intermediate_size = 512`, `shared_expert_intermediate_size = 512` + `shared_expert_gate [1, 2048]` (`sigmoid`) |
| **Native MTP-3** | `1` Full-GQA layer | Reads `[pre_fc_norm_embedding(e) ; pre_fc_norm_hidden(res_hc)]` via `fc_embedding` / `fc_hidden` |

### Critical Math Invariants (Must Match Reference Bit-for-Bit)
1. **Hyper-Connection Pre-Mix (`GatedResidual`)**:
   - Input `res_hc: [T, 4, 2048]`. Per-stream RMSNorm with weight `(1.0 + hc_norm[c, d])` → flatten `xn: [T, 8192]`.
   - `lo = silu((xn @ down^T) / 4.0)` (`[T, 256]`), `gate = sigmoid(lo @ up^T)` (`[T, 8192]`).
   - `mixed = mean_c((xn * gate).view(T, 4, 2048))` (`[T, 2048]`).
   - `inject = 2.0 * sigmoid((xn @ block_inject^T) / 4.0)` (`[T, 4]`); post-combine: `res_hc += y[:, None, :] * inject[:, :, None]` (matches JAX & `llama.cpp` bit-for-bit).
   - Final `hyper_connection_mixer` before `lm_head`: identical pre-mix with no `inject`, returning `[T, 2048]`.
2. **Gated DeltaNet**:
   - Depthwise causal `conv1d(k=4)` + `silu` on `[q, k, v]` (`8192` channels).
   - L2-normalize `q` (`16×128`) and `k` (`16×128`), repeat K 2× to 32 heads (`q *= 1/sqrt(128)`).
   - `g = -exp(A_log) * softplus(a + dt_bias)`, `beta = sigmoid(b)`.
   - State recurrence `S_t = exp(g_t) S_{t-1} + beta_t k_t (v_t - S_{t-1}^T k_t)^T`; `o_t = S_t^T q_t`.
   - `RMSNormGated(o, z)`: `rms_norm(o) * w * sigmoid(z)` (**raw `w`, NOT `1+w`!**).
3. **Full-GQA + Native QSA**:
   - `q_gate = q_proj(x)` splits into `q [T, 16, 256]` and `gate [T, 16, 256]`.
   - `q = rms_norm(q, 1 + q_norm)`, `k = rms_norm(k, 1 + k_norm)`, interleaved partial RoPE (`64` dims).
   - Exact dense attention when `seq_len <= qsa_min_ctx`; native QSA top-K block selection (`budget = 2048`, `compress_ratio = 4`) above `qsa_min_ctx`.
   - Final output: `(attn_out * sigmoid(gate)) @ o_proj^T`.

---

## 3. Hua-35B SOTA Reasoning & Runtime Modules (Native in `zinfer`)
1. **UpLoop Layerwise Gated Recurrence** (`loop_mode = "uploop"`, `core = [16..36)`, `R = 1..3`, per-request override!):
   - Round `r = 0`: unmodified layer execution.
   - Rounds `r >= 1`: channel-wise pre-sigmoided residual gates `g_attn[loc_i, r-1, D]`, `g_mlp[loc_i, r-1, D]` (`g = sigmoid(s * theta)`) multiply attn & MoE outputs before `hc_combine`.
   - Isolated GDN recurrent state per `(layer, round)`; single shared QSA KV slot per Full-GQA layer (LoopMax `0` extra KV VRAM!).
   - Also supports `loop_mode = "block"` (`HyperConnectionLoopAttnRes`) for backwards compatibility & ablations.
   - Native `loop_mode = "gated_workspace"` accepts v3 `loop_sidecar.safetensors` and matching `loop_sidecar.json` with three trained passes and pre-folded pass/remaining-pass-conditioned entry and cross-pass mixers. The projections are shared across passes.
   - **`commit_p1` cache policy:** pass 1 commits the ordinary 40-layer GDN/QSA/PLE state; additional core previews use step-local journals and scratch cache blocks instead of multiplying persistent recurrent slots. This retains the 1× trunk cache layout regardless of pass count.
   - **HC-syndrome halting (`syndrome` / `auto`):** compute one score per token from its four HC residual streams after each eligible pass. Stop when the score falls below `tau_p1` or `tau_p2` (defaults `2.536153` / `2.607781`). A fully halted batch does not launch another core pass; single-token decode therefore physically skips unnecessary reasoning work. Mixed batches preserve causal preview activations and select each token's stopped residual before the suffix. Per-token pass counts are exposed through generation telemetry.
2. **Global CRAM Hopfield-Tank Associative Memory** (`M=16, C=8`, 6-step analytical descent):
   - Runs at `cram_checkpoints` (e.g. `[21, 27, 33, 35]` in UpLoop mode, or end-of-pass in Block mode).
   - Broadcasts `residual_scale * delta_h` across all 4 HC streams.
3. **ProbFormer $O(D)$ Analytical Uncertainty Propagation** (0 extra params):
   - Tracks diagonal token variance `u_state [T, D]`, modulates CRAM slot attention + readout gate `[0.75, 1.5]`, and feeds the adaptive halting router.
4. **EBR Scalar `EnergyHead` + Optional 1-Step Latent Refinement + Adaptive Per-Layer Halting Router**:
   - Loads `energy_head.*` and `halt_router.{layer_emb, round_emb, full_w, full_b, plain_w, plain_b}`.
   - Supports `halt_mode = off | soft | early_exit`: in `soft` mode (CUDA-Graph safe!), predicts `p_cont = sigmoid(router([h_pool, le, re, E, dE, log1p(u)]))` and blends intermediate round states `(1 - p_cont) * h_prev + p_cont * h_next`.
5. **Zero-Rerun Dual Speculative Decoding (`Pass 3`)**:
   - Native **MTP-3** (layer 40 QSA head) + **LoopMax `R=1 → R=3` Self-Speculation** (draft `k` tokens at `R=1`, verify in one `R=3` forward pass!).
   - Captures per-token GDN + PLE recurrent prefix snapshots during prefix-causal speculative verification (`restore_prefix`), eliminating the double 40-layer forward rerun on partial/zero acceptance while preserving exact rollback for non-causal CRAM/Halt loops.
6. **Live WSP Runtime (`GET /v1/wsp/inspect`, `POST /v1/wsp/patch`, `POST /v1/wsp/rollback`)**:
   - Thread-safe, guarded hot-patching of CRAM `(K_eff, B)` and optional rank-$r$ forward steering adapter `(A, B)` with automatic snapshot & rollback.
7. **Over-Refusal Orthogonalization**:
   - Optional per-layer unit direction `directions[L, D]` + `strength[L]` (`overrefusal.safetensors`) projecting `h -= strength[l] * (h · v_l) * v_l`.
8. **Bundle & Quantization Format (`zinfer` directory)**:
   - `zinfer_meta.json`: geometry, quantization recipe (`duorate_22gb` / `duorate_w3_w4` / `w4_g128`), layer types, `core_start/end`, `loop_mode`, `cram_checkpoints`, `eos_token_id`.
   - `zinfer_weights-*.safetensors`: packed group-128 W4/W3/BF16 linear & MoE expert weights + FP16 scales + FP32 norms + BF16 embeddings & `lm_head`.
   - Legacy `zenfer_meta.json` and `format: "zenfer-bundle"` remain accepted when the new metadata file is absent. Shards are resolved by manifest names, including existing `zenfer_weights-*.safetensors`.
   - Optional sidecars: `hua35b_loop_modules.safetensors` + `loop_config.json`, `loop_sidecar.safetensors` + `loop_sidecar.json` (v3 gated workspace), `ple_engram/` (CPU mmap int8 shards with `MADV_RANDOM`), `overrefusal.safetensors`, `tokenizer/tokenizer.json`.
9. **Scheduler, SealKV 1M-Context KV Pool, Sampler & Server (`Pass 4`)**:
   - Paged KV pool (`ZF_KV_BLOCK = 16`) supporting `f16 | q8 | q4 | sealkv3 | sealkv2` (SealKV BMS-16: per-block channel-mean subtraction + warp-register Rademacher-FWHT + 3-bit/2-bit Lloyd-Max bitplane coding on sealed blocks with FP16 sink/tail preservation), zero-`idx_raw` Q8 QSA `idx_pool` (`0.322 GiB` @ 1M), and `4096`-token sliding-window MTP KV (`< 2 MiB` @ 1M).
   - RadixAttention Prefix Cache (`src/scheduler/radix.rs`) with GPU + pinned-CPU checkpointing of GDN + PLE + QSA tail + SealKV sink/tail states.
   - Swarm Continuous Batcher (`src/scheduler/batcher.rs`) with chunked prefill + CUDA-Graph decode (`R=1..3`, MTP, snapshots).
   - Qwen4 sampling defaults for thinking: `temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence=0.0, rep=1.0`; non-thinking: `temp=0.7, top_p=0.80, top_k=20, min_p=0.0, presence=1.5, rep=1.0`. Optional code-safe DRY repetition penalties + `llguidance` strict tool-call grammar.
   - OpenAI-compatible Axum HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, `/v1/wsp/*`) + SQLite preferences/playbook/WSP audit store (`rusqlite`) + per-request `extra_body: {"num_loops": 1..3, "halt_mode": "...", "spec_mode": "mtp|loopmax|off"}`.
---

## 4. Target Crate Layout (`zinfer/`)
```
zinfer/
├── Cargo.toml                  # Rust 2024, axum, tokio, llguidance, safetensors, half, memmap2, rusqlite, clap, ...
├── build.rs                    # Compiles csrc/*.cu with nvcc (sm_120 default, ZINFER_CUDA_ARCH override) -> libzinfer_kernels.a
├── DESIGN.md                   # This specification
├── csrc/
│   ├── zinfer_kernels.h        # Unified C ABI header for Rust FFI
│   ├── zinfer_w4_moe.cu        # W4/W3 group-128 GEMV/GEMM + fused Top-8 MoE router/SwiGLU/scatter-add + HC GatedResidual kernels
│   ├── zinfer_deltanet.cu      # Chunked WY Gated DeltaNet prefill + fused decode recurrence + causal conv1d + RMSNormGated(sigmoid)
│   ├── zinfer_attn_qsa.cu      # Paged Q4/Q8 KVarN KV append/attend + interleaved partial RoPE + native QSA indexer + FlashAttention
│   ├── zinfer_loop_cram.cu     # UpLoop channel gating, ProbFormer O(D) variance, 6-step CRAM Hopfield-Tank, EBR EnergyHead, HaltRouter, WSP steering
│   └── zinfer_sampler.cu       # GPU top-K/top-P/min-P + DRY penalty + argmax
├── src/
│   ├── lib.rs
│   ├── main.rs                 # CLI + daemon entrypoint
│   ├── cuda/
│   │   ├── mod.rs
│   │   ├── ffi.rs              # Extern "C" bindings to zinfer_kernels.h
│   │   └── runtime.rs          # RAII DeviceBuffer, Stream, Event, CudaGraph, CublasHandle, PinnedBuffer
│   ├── model/
│   │   ├── mod.rs
│   │   ├── arch.rs             # Hua-35B exact constants, ArchConfig, layer/slot maps, RoPE inv_freq
│   │   ├── bundle.rs           # Zero-copy mmap safetensors bundle + loop_config.json + PLE Engram CPU mmap table
│   │   ├── weights.rs          # GPU weight uploader (W4/W3 MoE, HC, GDN, QSA, UpLoop gates, CRAM, EBR, HaltRouter, MTP, WSP)
│   │   ├── ple.rs              # CPU mmap Engram n-gram hash lookup + async H2D gather buffer
│   │   ├── wsp.rs              # Live guarded WSP engine (CRAM K/B + rank-r steering patch/inspect/rollback)
│   │   └── engine.rs           # Chunked prefill + CUDA-Graph batched decode + UpLoop + CRAM + ProbFormer + EBR/Halting + MTP-3 + LoopMax
│   ├── sampling/
│   │   ├── mod.rs
│   │   ├── params.rs           # SamplingParams w/ code-safe DRY defaults
│   │   ├── dry.rs              # DRY repetition penalty
│   │   ├── grammar.rs          # llguidance strict tool-call / JSON grammar constraint
│   │   └── sampler.rs          # GPU+CPU hybrid sampler
│   ├── scheduler/
│   │   ├── mod.rs
│   │   ├── pool.rs             # Paged KV block allocator + GDN/PLE recurrent slot pool
│   │   ├── radix.rs            # Radix prefix cache w/ GPU+CPU GDN/PLE state checkpointing
│   │   └── batcher.rs          # Swarm continuous batcher + per-request num_loops / halt_mode / spec_mode
│   ├── server/
│   │   ├── mod.rs              # Axum OpenAI SSE server + /health + /metrics + /v1/wsp/*
│   │   ├── openai.rs           # OpenAI Chat Completions + tool-call parser (<think>, <tool_call>)
│   │   ├── chat_template.rs    # Qwen4 / Hua-35B Jinja-compatible chat template renderer
│   │   └── persistence.rs      # SQLite playbook / preference / WSP audit store
├── tools/
│   ├── export_zinfer_bundle.py # Converts HF Qwen4-35B-A3B / Hua-35B BF16 + UpLoop sidecar -> quantized zinfer bundle
│   └── parity_test.py          # Numerical parity verifier against HF/JAX reference
└── tests/
    ├── common/mod.rs           # Shared synthetic fixtures & CPU mock runners
    ├── arch_and_bundle.rs      # Unit tests for ArchConfig, 1M VRAM budget, bundle validation, PLE hashing
    ├── gpu_engine.rs           # Live CUDA parity, CUDA Graphs, UpLoop, SealKV BMS-16, MTP & prefix-restore tests
    ├── radix_and_scheduler.rs  # Radix prefix cache + Swarm batcher + GDN checkpoint & zero-rerun spec tests
    ├── sampling_and_grammar.rs # DRY + llguidance grammar + Qwen4 tool-call parsing tests
    └── wsp_and_api.rs          # WSP guarded patch/rollback + OpenAI HTTP contract tests
```

---

## 5. Engineering History (`v0.1.0`)
1. **Pass 1 (Base Architecture — Claude Opus 5.5)**: Complete Rust 2024 + CUDA (`sm_120`, `-Werror=all-warnings`) codebase (`15,762` LOC, 56/56 tests, `6.7e-5` max logit diff vs NumPy reference).
2. **Pass 2 (5-Slice Parallel Blackwell Kernel Engineering)**:
   - **Slice A (`csrc/zinfer_w4_moe.cu`)**: Adaptive multi-warp W4/W3 GEMV, `16×32×64` tiled GEMM, warp-shuffle bitonic top-8 MoE router, vectorized `float4` HC/RMSNorm.
   - **Slice B (`csrc/zinfer_deltanet.cu`)**: Register-resident 128×128 single-token GDN decode, bank-conflict-free WY prefill, vectorized GDN/PLE `conv1d` and `RMSNormGated`.
   - **Slice C (`csrc/zinfer_attn_qsa.cu`)**: 8-CTA clustered GQA FlashDecoding (8× KV load reduction), vectorized Q4/Q8/F16 KV, warp-parallel QSA radix selection.
   - **Slice D (`csrc/zinfer_loop_cram.cu` + `src/model/engine.rs`)**: Fused shared-memory 6-step CRAM, vectorized ProbFormer/EBR/WSP, expanded CUDA Graph capture (`R=1..3`, MTP, snapshots).
   - **Slice E (`src/scheduler/` + `src/sampling/` + `src/model/ple.rs` + `csrc/zinfer_sampler.cu`)**: `MADV_RANDOM` + AVX2 PLE gather, zero-alloc Radix/batcher reuse, vectorized `float4` vocab top-K/argmax.
3. **Pass 3 (Zero-Rerun Speculative Verification)**: Prefix-causal GDN + PLE state capture (`restore_prefix`) eliminating full 40-layer reruns on partial MTP acceptance (`+149%` code throughput on RTX 5090).
4. **Pass 4 (`1M`-Context-in-`24 GiB` Upgrade)**: Zero-`idx_raw` Q8 `idx_pool`, native SealKV BMS-16 (`sealkv3`/`sealkv2`), `4096`-token windowed MTP KV, and 64-row tiled QSA scoring (`61/61` tests passing; `21.13–22.38 GiB` verified at `1,048,576` tokens).
