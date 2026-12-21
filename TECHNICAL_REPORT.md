# Zinfer: A Single-Trunk Five-in-One Rust + CUDA Inference Engine for Hybrid Sparse-Recurrent MoE Models

> **Draft Technical Report (`v0.2.0-preview`, December 2026)** — This is a working draft accompanying the preemptive preview release of [`zinfer`](https://github.com/qt715/zinfer) (Apache-2.0). All numbers reported below are directly measured from live hardware runs or deterministic engine verification; sections marked **[Pending Final Publication]** will be populated alongside the `Hua-35B-Omni` weights release.

---

## Abstract

Production agentic systems typically require four to five distinct model deployments: a generative LLM for chat and tool calling, a structured classifier or judge for routing and verification, a bi-encoder for dense retrieval embeddings, a cross-encoder for candidate reranking, and a salience or grounding model for code and UI focus. Running separate models multiplies GPU memory footprint, fragments prefix caches, introduces tokenizer skew, and forces redundant prefill passes over the same context.

We present **`zinfer`**, a standalone, zero-Python **Rust 2024 + CUDA (`sm_80 / sm_86 / sm_89 / sm_90a / sm_120a`)** inference engine built for hybrid sparse-recurrent Mixture-of-Experts (MoE) architectures (`Qwen4-35B-A3B` / `Hua-35B`). A single `zinfer` server instance exposes **five core workloads on one shared set of trunk weights** with zero model swapping and zero LoRA toggling:
1. **Agentic Chat & Tool Calling** (`POST /v1/chat/completions`),
2. **Zero-Token Structured Decisions** (`POST /v1/decisions`, `POST /v1/systemone`),
3. **Dense Embeddings** (`POST /v1/embeddings`),
4. **Zero-Weight Cross-Chunk Reranking** (`POST /v1/rerank`), and
5. **Early-Exit Spotlight Span & Spatial Salience** (`POST /v1/spotlight`, `POST /v1/spotlight/lines`),

alongside a composite single-pass probe (`POST /v1/state/probe`), World Action Model prediction (`POST /v1/action_predict`), a content-addressed Learned Latent Clipboard (`ZLC1`, `/v1/clipboard*`), an in-process C ABI & dynamic plugin host (`include/zinfer.h`, `/v1/plugins*`), and a Python SDK (`sdk/python/`).

Across its core runtime, `zinfer` combines **SealKV BMS-16 / SealKV2.5-PolarQJL** KV-cache compression (fitting **`1,048,576`-token context inside `<= 23.6 GiB` live VRAM** on a single 24–32 GiB GPU), **zero-rerun distribution-preserving speculative decoding at official `T=1.0`** (`MTP-3`, `DFlash-2`, `JetSpec`/`TreeSpark`, `LoopMax`, `SuffixDraft`), native **NVFP4 (`FP4 E2M1`) + runtime DoRA**, and **12 self-describing deployment recipes** spanning `12 GB`, `16 GB` laptop, `24 GB`, and `32 GB` GPUs.

---

## 1. Motivation: The Multi-Model Tax in Agentic Serving

Modern coding, research, and computer-use agents rarely perform bare text generation in isolation. A single agent turn routinely executes:
- **Context retrieval** (embedding a query, searching a workspace, reranking candidate chunks),
- **Focus selection** (identifying the actionable lines of a diff, log, or UI screenshot),
- **Structured gating** (evaluating boolean predicates, discrete choices, or rubric scores for routing, safety, or verification), and
- **Autoregressive generation** (producing reasoning traces and grammar-constrained tool calls).

Conventional serving stacks satisfy these needs by running separate processes or containers for an LLM server, an embedding server, a reranker, and a lightweight judge model. On single-GPU workstations (`24–32 GiB`) and consumer laptops (`12–16 GiB`), this **multi-model tax** creates four compounding penalties:
1. **VRAM fragmentation:** Co-resident auxiliary models steal gigabytes directly from the primary model's KV cache and weight precision budget.
2. **Redundant prefill:** The exact same files, terminal logs, or conversation turns are tokenized and prefilled repeatedly by different models with incompatible KV caches.
3. **Tokenizer & representation mismatch:** Span indices, line boundaries, and semantic similarity computed by an auxiliary encoder do not align with what the primary reasoning model actually attends to.
4. **Output-token latency for structured decisions:** Prompting a generative model to emit JSON for binary/choice/score judgments wastes autoregressive decode steps and risks formatting failures.

`zinfer` eliminates all four penalties by treating the loaded 35B MoE backbone (`~3B` active parameters per token) and its RadixAttention paged KV + recurrent state pool as a **unified inference substrate** serving all five workloads from one weight footprint.

---

## 2. Five-in-One Shared-Weights Architecture

```mermaid
flowchart LR
    subgraph Client["OpenAI / Agentic Clients & Python SDK / C ABI"]
        C1["POST /v1/chat/completions"]
        C2["POST /v1/decisions & /v1/systemone"]
        C3["POST /v1/embeddings"]
        C4["POST /v1/rerank"]
        C5["POST /v1/spotlight & /lines"]
        C6["POST /v1/state/probe & /action_predict"]
    end

    subgraph Runtime["Single zinfer Process (Zero Python, Zero Model Swapping)"]
        RADIX["RadixAttention Paged KV Pool (SealKV / Q8) + GDN/PLE State Checkpoints"]
        TRUNK["Shared Hua-35B / Qwen4-35B-A3B Trunk (NVFP4 / W4HQ, 40L: 30 GDN + 10 QSA)"]
        H1["Autoregressive Decode + SpecDec (MTP-3 / DFlash-2 / JetSpec) + llguidance"]
        H2["Clef-2 JointSchemaHead (~209 MB BF16, 0 output tokens)"]
        H3["Embed Sidecar / NCM S^511 / ZLC1 Q4+RHT (272 B/slot)"]
        H4["Early-Exit Spotlight (L11/L19/L27/L35 GQA + QSA Indexer, 0 MB extra)"]
        H5["WAM ActionPredictor / Dynamic C ABI Plugins"]
    end

    C1 --> RADIX --> TRUNK --> H1
    C2 --> RADIX --> TRUNK --> H2
    C3 --> RADIX --> TRUNK --> H3
    C4 --> RADIX --> TRUNK --> H4
    C5 --> RADIX --> TRUNK --> H4
    C6 --> RADIX --> TRUNK --> H5
```

### 2.1 Agentic Chat & Tool Calling (`POST /v1/chat/completions`)
Full OpenAI-compatible JSON and SSE streaming backed by a continuous Swarm batcher (`src/scheduler/batcher.rs`), RadixAttention prefix caching (`src/scheduler/radix.rs`) with both GPU and pinned-CPU Gated DeltaNet (GDN) + Per-Layer Embedding (PLE) recurrent state checkpoints, `llguidance` strict tool-call/JSON grammar bitmasking (`src/sampling/grammar.rs`), code-safe DRY repetition control (`src/sampling/dry.rs`), and native per-request telemetry (`zinfer_metrics`: `self_certainty_*`, `deepconf_*`, `pass_counts`, `avg_passes`).

### 2.2 Zero-Token Structured Decisions (`POST /v1/decisions`, `POST /decisions`, `POST /v1/systemone`)
Implemented in `src/model/decision.rs`, `zinfer` attaches an optional Clef-2 compatible `JointSchemaHead` (`--decision-sidecar`, `~109M` parameters, `209 MB` BF16). A single prefill pass extracts `last_hidden [T, 2048]` directly from the shared trunk—**skipping `lm_head` and all autoregressive decoding**—and scores every `noul`/`predicate`, `choice`, and `score` question in the schema jointly in **`~11–41 ms`** with **`0` generated output tokens** and **zero LoRA switching**. Both OpenAI Decisions (`input` + ordered questions), OpenRouter Decisions (`state` + questions map), and SystemOne (`state` + `noul`/`choice`/`score`) schemas are served over the same head.

### 2.3 Shared-Backbone Dense Embeddings (`POST /v1/embeddings`)
Implemented in `src/model/spotlight.rs` and `src/model/clipboard.rs`, `/v1/embeddings` extracts normalized representations directly from the shared trunk via three selectable modes:
- **Contrastive SwiGLU Projector (`--embed-sidecar`):** Matryoshka (`128..1024`-d) embeddings over the frozen trunk.
- **NCM Concept Sphere (`--ncm-sidecar`):** `512-d` $S^{511}$ concept embeddings via the NCM `target_encoder`/`predictor`, optionally returning a content-addressed **`ZLC1` Learned Latent Clipboard** blob (`Q4+RHT` orthonormal Rademacher-FWHT quantization, `272 B/slot` at `d=512`, `>0.994` cosine similarity, zero-iFWHT RHT-domain scoring).
- **Direct Hidden Pooling:** Explicit last-token or mean hidden-state pooling (`0 MB` extra weights).

### 2.4 Zero-Weight Cross-Chunk Reranking (`POST /v1/rerank`)
Implemented on top of Spotlight (`src/model/spotlight.rs`), `/v1/rerank` provides a Cohere/Jina-compatible one-pass cross-chunk reranker with **`0 MB` extra weights**. All candidate chunks are scored jointly in a single forward pass against the query, yielding inherently calibrated relative relevance scores without loading a separate cross-encoder model.

### 2.5 Early-Exit Spotlight Span & Spatial Salience (`POST /v1/spotlight`, `POST /v1/spotlight/lines`)
Spotlight performs early-exit attention salience extraction at configurable depth (`low = L11`, `med = L19`, `high = L27`, `max = L35`, skipping `L39` and `lm_head`). Rather than truncating to QSA's top-2048 decode budget, Spotlight reads dense query-to-context attention probabilities across full-attention GQA heads and/or Qwen4's native QSA lightning indexer over the **entire** context, pooling token salience (`MaxPlusMean = 0.7·max + 0.3·top3_mean`) onto lines, arbitrary spans, conversation turns, or 2D vision patch grids for zero-decode spatial grounding.

> **Systems Lesson — Causal Separator Absorption:** Early live tests on line-level Spotlight revealed a systematic `+1` line off-by-one shift (`spans[i+1]` outscoring `spans[i]` on `15/15` runs). Root-cause analysis showed that prepending `"\n"` to span `i+1` placed the newline terminator of line `i` inside `spans[i+1].tok_start`; under causal attention, that terminator absorbed line `i`'s summary attention mass. Tokenizing span separators (`"\n"`, `"\n---\n"`) separately outside span boundaries (`src/model/spotlight.rs`) eliminates this structural bias.

### 2.6 Unified State Probe & Native Extensions
- **Unified State Probe (`POST /v1/state/probe`):** Executes a single shared prefill pass and returns any requested combination of Spotlight (text + 2D vision `(x, y)` hotspots), Embeddings/`ZLC1`, NCM actionability energies, and `DecisionHead` answers.
- **World Action Model (`POST /v1/action_predict`):** Shared-trunk multimodal action & GUI/spatial prediction (`src/model/action_predictor.rs`) with multi-turn session state rings.
- **Learned Latent Clipboard (`ZLC1`, `/v1/clipboard*`):** Hybrid SQLite FTS5 BM25 + RHT-domain latent cosine RRF store (`src/server/persistence.rs`) with PLE-safe synthetic Radix keys (`0x8000_0000 | hash31`) for prefix-cached injection across turns.
- **Public C ABI, Dynamic Plugins & Python SDK:** `include/zinfer.h`, `src/capi.rs`, `src/plugin.rs` (`/v1/plugins/{name}`), C examples (`examples/`), and `sdk/python/` (`zinfer_sdk`).

---

## 3. Core Rust + CUDA Engine for Hybrid 4-Stream Hyper-Connection MoE

`zinfer` targets the exact `Qwen4-35B-A3B` / `Hua-35B` architecture (`40` layers = `30` Gated DeltaNet linear-attention layers + `10` Full-GQA/QSA sparse-attention layers at `i % 4 == 3`, `D = 2048`, `4`-stream `GatedResidual` Hyper-Connections `HC_DIM = 8192`, `256`-expert top-`8` MoE with sigmoid-gated shared expert, `V = 248,320` untied embeddings, Layer-1 `160M × 128` CPU-mmap PLE/Engram table, and native MTP-3 head).

### 3.1 Twelve Native CUDA Kernel Suites (`csrc/`)
Compiled via `build.rs` with `nvcc -std=c++20 -Werror=all-warnings`:
- **`zinfer_nvfp4_moe.cu` & `zinfer_w4_moe.cu`:** Native Blackwell `sm_120a` NVFP4 (`FP4 E2M1` + block-16 `FP8 E4M3` scales) and MSE-clipped W4/W3 group-128 MoE GEMV/GEMM kernels, warp-shuffle bitonic top-8 routing with deterministic tie-breaking, fused SwiGLU, 4-stream `GatedResidual` Hyper-Connections, and CUDA-graph-safe runtime pure-additive DoRA injection (`--dora-delta`, `src/model/dora_delta.rs`).
- **`zinfer_deltanet.cu`:** Register-resident single-token `128×128` Gated DeltaNet decode, bank-conflict-free chunked WY prefill, vectorized causal `conv1d(k=4)+SiLU`, `RMSNormGated` (raw `w * sigmoid(z)`), and per-token recurrent prefix capture (`restore_prefix`) for zero-rerun speculative verification.
- **`zinfer_attn_qsa.cu`:** Runtime-dispatched paged FlashDecoding (`8`-CTA Distributed Shared Memory cluster kernel on Hopper/Blackwell `sm_90a/120a`; single-CTA `8`-warp `nocluster` kernel on Ampere/Ada `sm_80/86/89`), partial NeoX RoPE (`rot_dim = 64`), zero-`idx_raw` Q8 QSA pooled indexer (`compress_ratio = 4`, `budget = 2048`), and fused in-register `SealKV` bitplane + Rademacher-FWHT dequantization.
- **`zinfer_spec_draft.cu`, `zinfer_loopres.cu`, `zinfer_loop_cram.cu`, `zinfer_ncm.cu`, `zinfer_mm.cu`, `zinfer_fp8.cu`, `zinfer_sampler.cu`, `zinfer_pdl.cuh`:** Speculative drafting/tree-commit kernels, adaptive-depth LoopRes/gated-workspace & Layer-28 entropy probe, NCM concept stepping, native ViT/Audio multimodal kernels, FP8 dense dispatch, vectorized `float4` top-K/DRY/grammar sampling over `248,320` logits, and runtime-gated Programmatic Dependent Launch (`sm_90+`).

### 3.2 Portable Multi-Architecture Hardware Gating (`deploy/README.md`)
A single codebase (and optional fatbin `ZINFER_CUDA_ARCH=all`) targets four NVIDIA generations with runtime compute-capability gating:
- **Ampere (`sm_80/86`, A100 / RTX 3090 / A6000):** `nocluster` paged attention, BF16 Tensor Cores, PDL off.
- **Ada Lovelace (`sm_89`, RTX 4090 / 4090M 16 GB laptop / L40S):** `nocluster` paged attention, native `cublasLt` FP8 E4M3, PDL off.
- **Hopper (`sm_90a`, H100 / H200):** 8-CTA DSM cluster attention, native FP8 + FP8-HC, PDL on.
- **Blackwell (`sm_120a`, RTX 5090):** 8-CTA DSM cluster attention, native NVFP4 + FP8, PDL on, CUDA 13 `cudaMemcpyBatchAsync` with automatic fallback on CUDA 12.x.

---

## 4. `1M`-Context Compression in `<= 23 GiB`: SealKV BMS-16 & SealKV2.5-PolarQJL

Scaling Qwen4-35B's 10 Full-GQA + QSA layers to `1,048,576` tokens on a single 24–32 GiB card requires eliminating three memory bottlenecks simultaneously:
1. **Zero-`idx_raw` Q8 `idx_pool`:** Replaces the `2.75 GiB` unpooled QSA raw index buffer with a per-sequence 4-token active tail accumulator + Q8 pooled index (`0.322 GiB @ 1M`).
2. **Windowed MTP KV Ring:** Bounds MTP KV to a sliding ring (`4096–16384` tokens, `< 2–8 MiB @ 1M`) with FP16 BOS sink preservation.
3. **SealKV BMS-16 (`sealkv3` / `sealkv2`) & `SealKV2.5-PolarQJL` (`sealkv25_polar`):** Completed 16-token Radix blocks undergo block-mean subtraction (removing the strong DC bias of 75%-NoPE keys), warp-register Rademacher Fast Walsh-Hadamard Transform (FWHT), and Lloyd-Max bitplane packing, with FP16 sink/tail retention and exact transactional rollback on speculative rejection.

### Table 1: SealKV Reconstruction Parity (`H=16, Hkv=2, D=256, L=96`, 75%-NoPE DC-Biased Keys vs F16)

| Format | Bytes / Token (10L) | `1M` Trunk KV VRAM | L2 Rel Error vs F16 | Cosine vs F16 | Error Reduction vs Naive Uniform |
|---|---:|---:|---:|---:|---:|
| `sealkv3` (BMS-16 + FWHT + 3-bit Lloyd-Max) | `4,640 B/tok` | `4.531 GiB` | `0.1798` | `0.98370` | **2.67× lower** (`0.4802` naive) |
| `sealkv2` (BMS-16 + FWHT + 2-bit Lloyd-Max) | `3,360 B/tok` | `3.281 GiB` | `0.3177` | `0.94820` | **2.94× lower** (`0.9325` naive) |
| `sealkv25_polar` (SealKV2.5-PolarQJL, `0 B` spills) | **`3,320 B/tok`** | **`3.242 GiB`** (`-28.45%` vs `sealkv3`) | *[Pending Final Eval]* | *[Pending Final Eval]* | — |

### Table 2: Verified Byte-Exact `1,048,576`-Token (`1M`) VRAM Budget (`Hua-35B-UpLoop R=3`, `duorate_22gb`)

| Component | `--kv-dtype sealkv3` | `--kv-dtype sealkv2` |
|---|---:|---:|
| Weights (`duorate_22gb`: W4 + mid W3 `gate_up`) | `16.900 GiB` | `16.900 GiB` |
| Trunk K+V (`10` layers, `65,536` blocks, `Hkv=2, D=256`) | `4.531 GiB` | `3.281 GiB` |
| Trunk Q8 `idx_pool` (`10` layers, zero `idx_raw`) | `0.322 GiB` | `0.322 GiB` |
| Windowed MTP KV (`MTP_KV_WINDOW = 4096`) | `0.002 GiB` | `0.001 GiB` |
| Recurrent GDN/PLE states + GPU ckpt + spec prefixes (`R=3`) | `0.371 GiB` | `0.371 GiB` |
| Activation scratch (incl. `64`-row tiled QSA scores) | `0.250 GiB` | `0.250 GiB` |
| **Estimated Total VRAM (`1M` Context)** | **`22.376 GiB`** | **`21.126 GiB`** |
| **Live `nvidia-smi` VRAM (RTX 5090, `1M` MTP-3)** | **`23.59 GiB`** | **`22.34 GiB`** |

---

## 5. Lossless Speculative Decoding at Official `T = 1.0`

Post-trained Qwen4/Hua checkpoints rely on stochastic sampling (`T = 1.0, top_p = 0.95, top_k = 20` in thinking mode); clamping speculative verification to greedy argmax (`T = 0`) causes degenerate repetition loops and exposes non-deterministic sparse-attention tie-breaking. `zinfer` enforces **strict distribution-preserving stochastic rejection sampling (`TVD = 0.0`, `T >= 0.6`, default `1.0`)** across every speculative mode:

- **Zero-Rerun Prefix-Causal Verification (`restore_prefix`):** Captures per-token GDN and PLE recurrent states during speculative verification so partial or zero acceptance never triggers a second 40-layer forward pass (`+149%` code throughput vs rollback-and-rerun).
- **Native `MTP-3` & `LoopMax`:** Single-layer native MTP drafting and looped draft heads with CUDA-graphed decode (`src/model/spec_drafter.rs`).
- **`DFlash-2` Parallel Block-Diffusion Drafter (`--spec-mode dflash2`):** 5-layer sliding-window (`2048`, constant `10 MiB` BF16 KV even at `1M` context) parallel block drafter conditioned on pre-attention HC-mixed target taps (`layers [20, 24, 28, 32, 36]`), supporting Mean-Field pruning (`ZINFER_DFLASH2_MF_PRUNE=1`, `TVD = 0.0`), `HybridSpec` dynamic verify widths, Optimal Block Verification (OBV), and guarded async foresight (`ZINFER_DFLASH2_ASYNC_FORESIGHT=1`).
- **`JetSpec` / `TreeSpark` Zero-Replay Commit & `SuffixDraft`:** CUDA-graphed winning-path KV/recurrent commit (`ZINFER_TREESPARK_COMMIT_GRAPH=1`) and prompt n-gram suffix drafting (`src/scheduler/suffix_draft.rs`).

---

## 6. Adaptive-Depth & Latent Sidecars (`LoopRes`, `GatedWorkspace`, `NCM`)

`zinfer` natively loads lightweight sidecar adapters without altering the base bundle layout:
- **Gated Workspace (`--loop-sidecar`, `commit_p1`):** Runs `1–3` passes over the `[12..28)` reasoning core while preserving the canonical 40-layer, 1× KV cache layout. Supports HC-syndrome halting (`--halt-mode syndrome`), phase-latch halting (`--halt-mode phase_latch`), and an `8 KiB` Layer-28 linear entropy probe (`--halt-mode entropy_probe`, e.g., binary `T=1/T=3` routing via `--tau-p1 0.35 --tau-p2 -1.0`).
- **LoopRes v2.2 (`src/model/loopres.rs`):** Layerwise recurrent residual routing with Final Loop Mixture (FLM), memory slots, and adaptive halt gates.
- **Next Concept Modeling (`--ncm-sidecar`, `src/model/ncm.rs`):** CUDA-graph and MTP-3 compatible continuous concept-space sidecar with streak hysteresis and boundary grace.

---

## 7. Preliminary Verified Benchmarks

All numbers below were measured on real hardware with `ignore_eos=false` (Real-EOS throughput where noted) and official `T=1.0` stochastic sampling for SpecDec arms.

### Table 3: Live RTX 5090 (`sm_120a`) Throughput & VRAM Across `131K` and `1M` Context (`Hua-35B`, `duorate_22gb` / `duorate_w3_w4`)

| Bundle / KV Config | Live `nvidia-smi` VRAM | `count60` (tok/s) | `binary_search` Code (tok/s) | Tokens / Step | Warm Startup |
|---|---:|---:|---:|---:|---:|
| `duorate_w3_w4` · `131K` `q8` · Plain (`off`) | `24.87 GiB` | `123.10` | `122.04` | `1.00` | `7.51 s` |
| `duorate_w3_w4` · `131K` `q8` · MTP-3 (`mtp`) | `24.87 GiB` | `184.61` | `154.81` (`+149%` vs rerun) | `3.28–3.88` | `3.00 s` |
| `duorate_22gb` · `131K` `q8` · Plain (`off`) | **`21.18 GiB`** | `145.69` | `143.56` | `1.00` | `6.51 s` |
| `duorate_22gb` · `131K` `q8` · MTP-3 (`mtp`) | **`21.18 GiB`** | `187.45` | `169.05` | `3.22–3.85` | `2.50 s` |
| **`duorate_22gb` · `1M` `sealkv3` · MTP-3** | **`23.59 GiB`** | **`176.36`** | **`124.38`** | `2.86–3.67` | `2.50 s` |
| **`duorate_22gb` · `1M` `sealkv2` · MTP-3** | **`22.34 GiB`** | **`179.84`** | **`134.85`** | `3.01–3.71` | `2.51 s` |

### Table 4: Lossless `T = 1.0` SpecDec Benchmarks (NVFP4 / Dual-Arch RTX 5090 `sm_120a` & A100 `sm_80`, `TVD = 0.0`, `ignore_eos=false`)

| Hardware / Milestone | Arm | Decode (tok/s) | Real-EOS (tok/s) | `tau` (AL) | Lossless `T=1.0` |
|---|---|---:|---:|---:|---|
| RTX 5090 (`sm_120a`, NVFP4 M26) | `loopmax_5` | `306.45` | `296.53` | — | PASS |
| RTX 5090 (`sm_120a`, NVFP4 M26) | `loopmax_8` | `282.81` | `274.35` | `3.21` | PASS |
| RTX 5090 (`sm_120a`, NVFP4 M26) | `mtp` | — | `279.89` | — | PASS |
| RTX 5090 (`sm_120a`, NVFP4 M26) | `dflash2_ze` | — | `272.04` | — | PASS |
| RTX 5090 (`sm_120a`, M64 `zinfer_m63_cand`) | `dflash2` (`+75.1%` vs plain) | `246.37` | `239.87` | — | PASS |
| RTX 5090 (`sm_120a`, M64 `zinfer_m63_cand`) | `mtp` | — | `282.97` | — | PASS |
| A100 80G (`sm_80`, M64 `zinfer_m63_cand`) | `dflash2` (`MF+JetSpec`) | `135.57` | — | `3.31` | PASS (bit-exact) |

### Table 5: Consumer Laptop (`RTX 4090M 16 GB`, `sm_89`) Live 5-in-1 Verification (`<= 15.2 GiB` Cap)

| Recipe (`deploy/recipes/`) | Live VRAM (GiB) | Chat (tok/s) | Load (s) | 5-in-1 HTTP Status (`chat / emb / rerank / dec / spot`) |
|---|---:|---:|---:|---|
| `hua35b_v2_16gb_laptop_max_context` (`512K`, `sealkv2`) | `14.520` | `2.68` (`4.06×` M20 gain) | `11.02` | `200 / 200 / 200 / 200 / 200` |
| `hua35b_v2_16gb_laptop_max_features` (`128K`, `sealkv4`) | `13.959` | `2.34` (`1.98×` M20 gain) | `11.01` | `200 / 200 / 200 / 200 / 200` |
| `hua35b_v2_16gb_laptop_max_performance` (`64K`, `sealkv4`) | `13.674` | `1.71` | `11.01` | `200 / 200 / 200 / 200 / 200` |

*(All 12 `deploy/recipes/hua35b_v2_*.json` profiles—3 presets across `12 / 16 / 24 / 32 GB`—also pass live 5-in-1 HTTP 200 verification under simulated VRAM caps on RTX 5090; see `deploy/README.md`.)*

---

## 8. Honest Limitations & Roadmap to Final Publication

This draft documents `zinfer` at `v0.2.0-preview` with full transparency about remaining engineering gaps before the final publication:

1. **Consumer 12 GB & 16 GB Throughput:** While all 12 consumer recipes serve all 5 endpoints cleanly within VRAM caps, host-offloaded MoE decode on 16 GB laptops currently runs at `1.7–2.7 tok/s`. Integrating per-expert LFU/LRU residency caching, SpecDec-lookahead expert prefetch (`SP-MoE`), and `3.10 bpw` mixed-bit MoE packing (`Hot 20% NVFP4 + Cold 80% 2.75 bpw`) to fit 100% VRAM-resident on 16 GB is queued next, alongside live physical 12 GB GPU validation.
2. **Blackwell SpecDec Roofline (`280–306 → 500–1000+ tok/s`):** Current `DFlash-2` verify latency on RTX 5090 is gated by low-`M` MoE launch overhead and ungrouped verify dispatch; Mission #65+ kernel fusion and tree-width tuning are in active benchmarking.
3. **Spotlight Live Re-Verification & `SealKV2.5-PolarQJL` Quality Gate:** The `spotlight.rs` newline-separator causal-absorption fix and `sealkv25_polar` (`3.242 GiB @ 1M`) are CPU- and NVCC-verified (`0 B` spills) and queued for end-to-end long-context accuracy & latency re-benchmarking.
4. **End-to-End Agentic Benchmarks (`[Pending Final Publication]`):** Full comparative benchmarks (5-in-1 single-trunk latency/VRAM vs multi-model baselines, plus final `Hua-35B-Omni` coding/terminal/multimodal scores) will replace the preview tables in the final publication.

---

## References

- **Qwen4 / Hybrid Gated DeltaNet + QSA MoE Backbone:** Qwen Team, *Qwen4-35B-A3B* architecture (`GatedResidual` 4-stream Hyper-Connections, Gated DeltaNet, Qwen Sparse Attention, Per-Layer Embeddings, MTP-3).
- **RadixAttention:** Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (2024).
- **DFlash-2 Parallel Block-Diffusion Speculative Decoding:** RadixArk / Inco AI, *DFlash-2* (`Qwen4-35B-A3B-Dflash2`).
- **JetSpec:** Hao AI Lab, *JetSpec* (MIT, `github.com/hao-ai-lab/JetSpec`).
- **HybridSpec:** *HybridSpec* (`arXiv:2611.04055`).
- **Clef-2 Structured Decisions:** Cloudflare, *Clef-2 / SystemOne JointSchemaHead*.
- **DoRA:** Liu et al., *DoRA: Weight-Decomposed Low-Rank Adaptation* (`arXiv:2402.09353`, 2024).
- **Matryoshka Representation Learning:** Kusupati et al., *Matryoshka Representation Learning* (`arXiv:2205.13147`, 2022).
- **WARP (`warpd`):** `https://github.com/qt715/warpd` (predecessor Rust + CUDA inference engine).
