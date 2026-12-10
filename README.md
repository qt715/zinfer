![Zinfer — Cherenkov-blue Z and white infer wordmark](assets/zinfer_banner.png)

Native **Rust 2024 + CUDA (`sm_120`)** inference engine for **`Hua-35B`** (`Qwen4-35B-A3B-UpLoop`) — the spiritual successor to **[WARP (`warpd`)](https://github.com/qt715/warpd)**.

Zero Python runtime overhead. OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, `/v1/wsp/*`) built from the ground up for hybrid 4-stream Hyper-Connections, 256-expert top-8 MoE, Layer-1 CPU-mmap PLE/Engram (`160M×128`), Gated DeltaNet + Full-GQA/QSA sparse attention, adaptive gated-workspace reasoning, UpLoop layerwise recurrence, Global CRAM + EBR + ProbFormer, RadixAttention prefix caching, SealKV BMS-16 `1M`-context-in-`24 GiB` compression, and zero-rerun speculative decoding (`MTP-3` & `LoopMax`).

- **Architecture Specification**: [`DESIGN.md`](DESIGN.md)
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
- **Native `gated_workspace` v3 sidecar**: One to three passes over the reasoning core, with `commit_p1` preserving the canonical 40-layer, 1× cache layout. HC-syndrome early exit (`--halt-mode syndrome`) skips further core passes for single-token decode when the four residual streams agree below calibrated thresholds; mixed batches retain per-token stopping decisions and causal preview semantics.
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

To enable a trained v3 gated-workspace sidecar:
```bash
./target/release/zinfer serve \
  --bundle /path/to/Hua-35B-zinfer \
  --loop-sidecar /path/to/sidecar/loop_sidecar.safetensors \
  --default-loops 3 --halt-mode syndrome \
  --gpu 0 --host 127.0.0.1 --port 8089
```
The sidecar requires its matching `loop_sidecar.json`. Use `--tau-p1` and `--tau-p2` to adjust the HC-syndrome stopping thresholds, or `--halt-mode off` for fixed-depth reasoning.

### 4. API Endpoints
- `POST /v1/chat/completions` — OpenAI-compatible JSON & SSE streaming (`extra_body`: `num_loops`, `halt_mode`, `tau_p1`, `tau_p2`, `loop_cd_omega`, `spec_mode`; generation telemetry in `zinfer_metrics` including native GPU `self_certainty_mean`, `self_certainty_min_win64`, `deepconf_mean`, `deepconf_min_win64`, `pass_counts`, and `avg_passes`)
- `GET /v1/models`, `GET /health`, `GET /metrics`
- `GET /v1/wsp/inspect`, `POST /v1/wsp/patch`, `POST /v1/wsp/rollback` — guarded live Weight-Space Programming runtime (when loop/CRAM sidecar is loaded)

---

## Crate Layout
```text
zinfer/
├── Cargo.toml                  # Cargo workspace + SemVer 0.1.0 package manifest
├── build.rs                    # Compiles csrc/*.cu with nvcc (-Werror=all-warnings) -> libzinfer_kernels.a
├── DESIGN.md                   # Complete architecture & math specification
├── CHANGELOG.md                # Release changelog
├── LICENSE                     # Apache-2.0
├── csrc/                       # 5 Blackwell sm_120 CUDA kernel suites + unified zinfer_kernels.h ABI
├── src/
│   ├── cuda/                   # FFI bindings + RAII DeviceBuffer, Stream, Event, CudaGraph, PinnedBuffer
│   ├── model/                  # Arch, mmap Bundle, Weights, CPU-mmap PLE, WSP, Engine (UpLoop/CRAM/MTP/SealKV)
│   ├── sampling/               # Code-safe DRY, llguidance strict tool grammar, hybrid GPU+CPU sampler
│   ├── scheduler/              # Paged KV pool, Radix prefix cache + recurrent checkpoints, Swarm batcher
│   └── server/                 # Axum OpenAI HTTP/SSE API, Qwen4 chat template, SQLite persistence
├── tools/                      # export_zinfer_bundle.py, parity_test.py
└── tests/                      # Deterministic CPU + live GPU parity/VRAM/scheduler/API tests
```
