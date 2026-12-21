![Zinfer — Cherenkov-blue Z and white infer wordmark](assets/zinfer_banner.png)

> **Preemptive Preview (`v0.2.0-preview`)** — Early public drop of the `zinfer` inference engine ahead of the `Hua-35B-Omni` weights release and accompanying technical report. The engine, CUDA kernels, C ABI, Python SDK, and deployment recipes are actively evolving.

Native **Rust 2024 + CUDA (`sm_80 / sm_86 / sm_89 / sm_90a / sm_120a`)** all-in-one inference engine for **`Hua-35B`** (`Qwen4-35B-A3B`) — the spiritual successor to **[WARP (`warpd`)](https://github.com/qt715/warpd)**.

Zero Python runtime overhead. A single `zinfer` process serves **five distinct workloads on one shared set of trunk weights** with zero model swapping or LoRA toggling:

| Workload | Endpoint(s) | How It Shares the Trunk |
|---|---|---|
| **1. Agentic Chat & Tool Calling** | `POST /v1/chat/completions` | Full OpenAI-compatible JSON/SSE streaming, `llguidance` strict tool grammars, RadixAttention prefix caching, zero-rerun SpecDec (`MTP-3`, `DFlash-2` + `JetSpec`, `LoopMax`), and `1M`-context `SealKV` |
| **2. Structured Decisions & Routing** | `POST /v1/decisions`, `POST /decisions`, `POST /v1/systemone` | In-process Clef-2 `JointSchemaHead` (`--decision-sidecar`) — `0` output tokens, `~11 ms` head latency for `predicate` / `choice` / `score` schemas |
| **3. Dense Embeddings** | `POST /v1/embeddings` | Matryoshka (`128..1024`-d) pooled representations directly from the shared backbone (`--embed-sidecar`) |
| **4. Reranking** | `POST /v1/rerank` | Query-document relevance scoring over the same shared trunk without loading a separate cross-encoder |
| **5. Spotlight Span Salience** | `POST /v1/spotlight`, `POST /v1/spotlight/lines` | Single-pass causal span & line-level attention salience extraction for code/document focus |

Plus native extensions over the same server: **World Action Model / GUI action prediction** (`POST /v1/action_predict`, `POST /v1/state/probe`), **Learned Latent Clipboard (`ZLC1`)** (`/v1/clipboard*`), **in-process C ABI & dynamic plugins** (`include/zinfer.h`, `/v1/plugins*`), **Python SDK** (`sdk/python/`), and **guarded Weight-Space Programming** (`/v1/wsp/*`).

- **Draft Technical Report**: [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)
- **Architecture Specification**: [`DESIGN.md`](DESIGN.md)
- **Multi-GPU & Consumer Tier Recipes (`12 / 16 / 24 / 32 GB`)**: [`deploy/README.md`](deploy/README.md)
- **Release History**: [`CHANGELOG.md`](CHANGELOG.md)
- **License**: Apache-2.0 ([`LICENSE`](LICENSE))

---

## Highlights

- **Full `Hua-35B` (`Qwen4-35B-A3B-UpLoop`) Native Stack (`csrc/`)**:
  - `zinfer_w4_moe.cu`: Group-128 W4/W3/BF16 GEMV & `16×32×64` tiled GEMM, warp-shuffle bitonic top-8 MoE router (`256` experts) with deterministic tie-breaking, fused SwiGLU, and 4-stream `GatedResidual` Hyper-Connections (`2·sigmoid(inject/4)`).
  - `zinfer_deltanet.cu`: Register-resident single-token Gated DeltaNet decode (`16K/32V × 128`), bank-conflict-free chunked WY prefill, vectorized causal `conv1d(k=4)+SiLU`, PLE dilated `conv1d`, `RMSNormGated` (raw `w` + `sigmoid(z)`), and per-token recurrent prefix capture for zero-rerun speculative verification.
  - `zinfer_attn_qsa.cu`: 8-CTA clustered GQA FlashDecoding (`16Q / 2KV × 256`), partial NeoX RoPE (`rot_dim = 64`), zero-`idx_raw` Q8 QSA pooled indexer (`compress_ratio = 4`, `budget = 2048`), windowed MTP KV ring (`4096` tokens), and **SealKV BMS-16 (`sealkv3` / `sealkv2`)** fused in-register bitplane + Rademacher-FWHT dequantization.
  - `zinfer_loop_cram.cu`: Fused shared-memory 6-step Hopfield-Tank CRAM (`M=16, C=8`), zero-param ProbFormer $O(D)$ analytical variance propagation, EBR `EnergyHead` + 1-step refinement, UpLoop channel-gated recurrence (`R=1..3`), adaptive halting (`off | soft | early_exit`), Over-Refusal orthogonal projection, and live guarded WSP steering.
  - `zinfer_sampler.cu`: Vectorized `float4` scans over `V = 248,320` logits, warp-private radix top-K, multi-SM argmax, DRY repetition penalty, and `llguidance` strict tool-call grammar bitmasking.
- **Native `gated_workspace` v3 sidecar + Layer-28 Entropy Probe**: One to three passes over the `[12..28)` reasoning core, with `commit_p1` preserving the canonical 40-layer, 1× cache layout. Supports HC-syndrome halting (`--halt-mode syndrome`), phase-latch halting (`--halt-mode phase_latch`), and **Layer-28 linear entropy-probe halting (`--halt-mode entropy_probe`)** via optional `8 KiB` `entropy_probe.weight`/`entropy_probe.bias` F32 tensors (`zf_workspace_entropy_probe`), including **binary `T=1/T=3` routing (`--tau-p1 0.35 --tau-p2 -1.0`)** that skips noisy pass-2 states while preserving per-token stopping in mixed batches.
- **Zero-Rerun Speculative Decoding (`--spec-mode mtp | loopmax`)**: Captures per-token GDN + PLE recurrent prefixes during speculative verification (`restore_prefix`) so partial acceptance never re-runs a second 40-layer forward pass (`+149%` code throughput vs rollback-and-rerun).
- **RadixAttention Prefix Cache + Recurrent State Checkpoints**: Shares immutable 16-token paged KV blocks (including sealed SealKV blocks) alongside GPU/CPU GDN & PLE state checkpoints across multi-turn chats and concurrent requests.
- **`1M` (`1,048,576`) Context in `<= 23 GiB` VRAM**: Eliminates full-sequence `idx_raw`, quantizes `idx_pool` to Q8 (`0.322 GiB` @ 1M), caps MTP KV to a `4096`-token ring (`< 2 MiB`), and compresses completed 16-token Radix blocks with SealKV BMS-16 (`sealkv3` / `sealkv2`).

---

## Verified Benchmarks & Memory Budgets (1× RTX 5090, `sm_120`, CUDA 13.5)

### Live `Hua-35B` Decode Throughput & VRAM (RTX 5090, Pass 3 Zero-Rerun & Pass 4 `1M` SealKV)

| Bundle / KV Config | Live `nvidia-smi` VRAM | `count60` (tok/s) | `binary_search` Code (tok/s) | Tokens / Step | Warm Startup | `17 × 23` |
|---|---:|---:|---:|---:|---:|---|
| `duorate_w3_w4` · `131K` `q8` · Plain (`off`) | `24.87 GiB` | `123.10` | `122.04` | `1.00` | `7.51 s` | `391` |
| `duorate_w3_w4` · `131K` `q8` · MTP-3 (`mtp`) | `24.87 GiB` | `184.61` | `154.81` (`+149%` vs rerun) | `3.28–3.88` | `3.00 s` | `391` |
| `duorate_22gb` · `131K` `q8` · Plain (`off`) | **`21.18 GiB`** | `145.69` | `143.56` | `1.00` | `6.51 s` | `391` |
| **`duorate_22gb` · `131K` `q8` · MTP-3 (`mtp`)** | **`21.18 GiB`** | **`187.45`** | **`169.05`** | **`3.46–3.76`** | **`2.50 s`** | `391` |
| **`duorate_22gb` · `1M` (`1,048,576`) `sealkv3` · MTP-3** | **`23.59 GiB`** | **`176.36`** | **`124.38`** | `2.72–3.66` | **`2.51 s`** | `391` |
| **`duorate_22gb` · `1M` (`1,048,576`) `sealkv2` · MTP-3** | **`22.34 GiB`** | **`179.84`** | **`134.85`** | `3.01–3.71` | **`2.51 s`** | `391` |

### Exact `1,048,576`-Token (`1M` Context) VRAM Budget (`Hua-35B-UpLoop R=3`, `duorate_22gb`)

Verified byte-exact by `EngineConfig::estimate_vram` against `Engine::load` (`max_seqs=1`, `gpu_ckpts=1`, `spec_snapshots=true`, `max_tokens=256`):

| Component | `--kv-dtype sealkv3` | `--kv-dtype sealkv2` |
|---|---:|---:|
| Weights (`duorate_22gb`: W4 down/attn/GDN/shared/MTP + W3 mid `gate_up`) | `16.900 GiB` | `16.900 GiB` |
| Trunk K+V (`10` layers, `65,536` blocks, `Hkv=2, D=256`) | `4.531 GiB` | `3.281 GiB` |
| Trunk Q8 `idx_pool` (`10` layers, zero `idx_raw`) | `0.322 GiB` | `0.322 GiB` |
| Windowed MTP KV (`MTP_KV_WINDOW = 4096`) | `0.002 GiB` | `0.001 GiB` |
| Recurrent GDN/PLE states + GPU ckpt + spec prefixes (`R=3`) | `0.371 GiB` | `0.371 GiB` |
| Activation scratch (incl. `64`-row tiled QSA scores) | `0.250 GiB` | `0.250 GiB` |
| **Total VRAM (`1M` Context)** | **`22.376 GiB`** | **`21.126 GiB`** |

### SealKV BMS-16 Kernel Parity (`H=16, Hkv=2, D=256, L=96`, 75% NoPE DC-biased keys vs F16)

| Format | L2 Rel Error vs F16 | Cosine vs F16 | Error Reduction vs Naive Uniform |
|---|---:|---:|---:|
| `sealkv3` (BMS-16 + FWHT + 3-bit Lloyd-Max) | `0.1798` | `0.98370` | **2.67× lower** (`0.4802` naive) |
| `sealkv2` (BMS-16 + FWHT + 2-bit Lloyd-Max) | `0.3177` | `0.94820` | **2.94× lower** (`0.9325` naive) |

---

## Quickstart

### 1. Build & Test
```bash
# Compiles all 5 CUDA kernels under nvcc -std=c++20 -Werror=all-warnings (default sm_120)
# Override GPU architecture with ZINFER_CUDA_ARCH=89 (or 90, 120)
cargo build --release
cargo test --release
```

### 2. Export a `Hua-35B` / `Qwen4-35B-A3B` Bundle
```bash
python3 tools/export_zinfer_bundle.py \
  /path/to/Hua-35B-BF16 \
  /path/to/Hua-35B-zinfer \
  --recipe duorate_22gb \
  --model-name Hua-35B
```
Recipes:
- **`duorate_w4_hq` (recommended for 32 GiB RTX 5090 — highest Floor + Ceiling quality)**: `22.38 GiB` weights (`+2.00 GiB` over `duorate_hq_bf16`) — keeps `embed_tokens`, `lm_head`, attention, GDN, shared expert, HC, PLE, and MTP in BF16, and quantizes **all 40 layers** of routed MoE experts to **MSE-clipped W4** (`--clip-mse`, `-24.4%` quantization MSE, **zero 3-bit experts**). On our 100-problem 6-suite public benchmark screen (`AIME 2024/2025`, `MATH-500`, `MMLU-Pro Philosophy`, `HumanEval+`, `IFEval`), eliminating middle-layer W3 experts raised 6-suite macro `pass@1` by **`+6.67 pp`** (`63.33% → 70.00%`, including `+20 pp` on AIME 2025 and `+10 pp` on AIME 2024) while running **22% faster** (`1,336s` vs `1,713s`).
- `duorate_hq_bf16` / `duorate_w3_w4`: `~20.38 GiB` weights — BF16 attention/GDN/shared/HC/PLE/MTP with W3 middle `[4..36)` `gate_up`.
- `duorate_22gb` (default for 24 GiB cards): `~16.90 GiB` weights — fits `1M` `sealkv3` in `23.59 GiB`.
- `w4_g128`: Uniform group-128 W4 quantization.
- Optional `--reuse-engram <existing_ple_engram_dir>` symlinks existing PLE/Engram shards to skip re-exporting 20 GiB.

Existing `zenfer-bundle` exports are fully compatible: the loader reads `zinfer_meta.json` first, or falls back to `zenfer_meta.json`, using the weight shard names recorded in that manifest. No re-export or shard rename is needed.

### 3. Inspect & Serve
```bash
# Validate bundle geometry, loop schedule, and cache slot map
./target/release/zinfer inspect --bundle /path/to/Hua-35B-zinfer

# Default 24 GiB recipe: full 1M (1,048,576) context with SealKV BMS-16 + zero-rerun MTP-3
# (defaults: --kv-dtype sealkv3 --max-ctx 1048576 --kv-pool-tokens 1048576 --max-seqs 1 --gpu-ckpts 1 --spec-mode mtp)
./target/release/zinfer serve \
  --bundle /path/to/Hua-35B-zinfer \
  --host 127.0.0.1 --port 8089

# Optional multi-sequence 131K Q8 KV recipe (21.18 GiB VRAM, higher multi-slot concurrency)
./target/release/zinfer serve \
  --bundle /path/to/Hua-35B-zinfer \
  --kv-dtype q8 --max-seqs 4 --gpu-ckpts 4 \
  --max-ctx 131072 --kv-pool-tokens 131072 \
  --spec-mode mtp --host 127.0.0.1 --port 8089
```

To enable a trained v3 gated-workspace sidecar (HC-syndrome or binary `T=1/T=3` Layer-28 entropy-probe adaptive depth):
```bash
# Binary T=1 / T=3 Layer-28 entropy probe (requires 48-tensor sidecar with entropy_probe.weight/bias)
./target/release/zinfer serve \
  --bundle /path/to/Hua-35B-zinfer \
  --loop-sidecar /path/to/sidecar/loop_sidecar.safetensors \
  --default-loops 3 --halt-mode entropy_probe \
  --tau-p1 0.35 --tau-p2 -1.0 \
  --gpu 0 --host 127.0.0.1 --port 8089
```
The sidecar requires its matching `loop_sidecar.json`. Use `--halt-mode syndrome` for HC-syndrome stopping (46-tensor sidecar), `--halt-mode entropy_probe` for the `8 KiB` Layer-28 linear entropy probe (set `--tau-p2 -1.0` for binary `T=1/T=3` routing), `--halt-mode phase_latch`, or `--halt-mode off` for fixed-depth reasoning.

To run **2-in-1 shared-weights agentic chat + Clef-2 structured decisions** (with optional NCM sidecar & 1M SealKV-3 in a single 32 GiB GPU):
```bash
ZINFER_DENSE_FP8=1 ZINFER_DRAFT_VOCAB=65536 \
./target/release/zinfer serve \
  --bundle /path/to/Hua-35B-v13.1-Agentic-zinfer \
  --ncm-sidecar /path/to/ncm_zinfer_bf16.safetensors \
  --decision-sidecar /path/to/clef2_decision_head_v13_1 \
  --kv-dtype sealkv3 --max-seqs 1 --max-ctx 1048576 --kv-pool-tokens 1048576 \
  --max-tokens 512 --spec-mode mtp \
  --gpu 0 --host 127.0.0.1 --port 8089
```
Both `/v1/chat/completions` and `/v1/decisions` (`/v1/systemone`) share the exact same W4HQ trunk weights with **zero LoRA toggling** and **~11 ms** in-process GPU decision head latency (`0` output tokens). In Oh My Pi (`~/.omp/agent/models.yml`), register the same server under `api: openai-completions` (chat/agent) and `api: openai-decisions` (`POST /v1/decisions`) or `api: typesafe` (`POST /v1/systemone`) for the native `judge` role.

### 4. API Endpoints
- `POST /v1/chat/completions` — OpenAI-compatible JSON & SSE streaming (`extra_body`: `num_loops`, `halt_mode`, `tau_p1`, `tau_p2`, `loop_cd_omega`, `spec_mode`, `clipboard_refs`, `clipboard_query`; generation telemetry in `zinfer_metrics` including native GPU `self_certainty_mean`, `self_certainty_min_win64`, `deepconf_mean`, `deepconf_min_win64`, `pass_counts`, and `avg_passes`)
- `POST /v1/decisions` / `POST /decisions` — OpenAI Decisions (`input` + ordered `predicate`/`choice`/`score` array) and OpenRouter Decisions (`state` + `questions` map) via in-process Clef-2 `JointSchemaHead` (`--decision-sidecar`, `0` output tokens)
- `POST /v1/systemone` — TypeSafe / Cloudflare SystemOne (`state` + `noul`/`choice`/`score` map) via the same shared-backbone Clef-2 `JointSchemaHead`
- `POST /v1/embeddings` — Shared-backbone Matryoshka (`128..1024`-d) dense embeddings
- `POST /v1/rerank` — Shared-backbone query/document reranking
- `POST /v1/spotlight` / `POST /v1/spotlight/lines` — Single-pass causal attention span & line salience scoring
- `POST /v1/action_predict` / `POST /v1/state/probe` — Shared-trunk World Action Model (WAM) & multimodal state probing
- `GET|POST /v1/clipboard`, `POST /v1/clipboard/search`, `GET /v1/clipboard/{id}` — Learned Latent Clipboard (`ZLC1`) hybrid BM25 + RHT-cosine store
- `GET /v1/plugins`, `POST /v1/plugins/{name}` — Dynamic C ABI plugin invocation (`include/zinfer.h`)
- `GET /v1/models`, `GET /v1/info`, `GET /health`, `GET /metrics`
- `GET /v1/wsp/inspect`, `POST /v1/wsp/patch`, `POST /v1/wsp/rollback` — Guarded live Weight-Space Programming runtime

## Crate Layout
```text
zinfer/
├── Cargo.toml                  # Cargo workspace + SemVer package manifest (Apache-2.0)
├── build.rs                    # Compiles csrc/*.cu across sm_80/86/89/90a/120a -> libzinfer_kernels.a
├── DESIGN.md                   # Complete architecture & math specification
├── CHANGELOG.md                # Release changelog
├── LICENSE                     # Apache-2.0
├── csrc/                       # 12 CUDA kernel suites (NVFP4, FP8, W4 MoE, DeltaNet, QSA/SealKV, SpecDec, LoopRes, NCM, MM)
├── include/                    # Public C ABI header (zinfer.h)
├── examples/                   # C embedder & dynamic plugin examples
├── sdk/python/                 # Official Python SDK (zinfer_sdk)
├── deploy/                     # Multi-arch build scripts & 12/16/24/32 GB JSON serving recipes
├── src/
│   ├── cuda/                   # FFI bindings + RAII DeviceBuffer, Stream, Event, CudaGraph, PinnedBuffer
│   ├── model/                  # Arch, NVFP4/W4 Bundles, DoRA, PLE, LoopRes, NCM, Decision, Spotlight, WAM, SpecDec, SealKV
│   ├── sampling/               # Code-safe DRY, llguidance strict tool grammar, hybrid GPU+CPU sampler
│   ├── scheduler/              # Paged KV pool, Radix prefix cache + recurrent checkpoints, Suffix Draft, Swarm batcher
│   ├── server/                 # Axum 5-in-1 OpenAI HTTP/SSE API, Qwen4 chat template, SQLite/FTS5 persistence
│   ├── capi.rs / plugin.rs     # C ABI exports & dynamic plugin loader
├── tools/                      # NVFP4 & W4 bundle exporters, KV Surgeon, parity tests
└── tests/                      # Deterministic CPU + live GPU parity/VRAM/scheduler/API tests
```
