# zenfer

Native **Rust 2024 + CUDA (`sm_120`)** inference engine for **`Hua-35B`** (`Qwen4-35B-A3B-UpLoop`) — the spiritual successor to **[WARP (`warpd`)](https://github.com/qt715/warpd)**.

Zero Python runtime overhead. OpenAI-compatible HTTP/SSE server (`/v1/chat/completions`, `/v1/models`, `/health`, `/metrics`, `/v1/wsp/*`) built from the ground up for hybrid 4-stream Hyper-Connections, 256-expert top-8 MoE, Layer-1 CPU-mmap PLE/Engram (`160M×128`), Gated DeltaNet + Full-GQA/QSA sparse attention, UpLoop layerwise recurrence, Global CRAM + EBR + ProbFormer, RadixAttention prefix caching, SealKV BMS-16 `1M`-context-in-`24 GiB` compression, and zero-rerun speculative decoding (`MTP-3` & `LoopMax`).

- **Architecture Specification**: [`DESIGN.md`](DESIGN.md)
- **Release History**: [`CHANGELOG.md`](CHANGELOG.md)
- **License**: Apache-2.0 ([`LICENSE`](LICENSE))

---

## Highlights

- **Full `Hua-35B` (`Qwen4-35B-A3B-UpLoop`) Native Stack (`csrc/`)**:
  - `zenfer_w4_moe.cu`: Group-128 W4/W3/BF16 GEMV & `16×32×64` tiled GEMM, warp-shuffle bitonic top-8 MoE router (`256` experts) with deterministic tie-breaking, fused SwiGLU, and 4-stream `GatedResidual` Hyper-Connections (`2·sigmoid(inject/4)`).
  - `zenfer_deltanet.cu`: Register-resident single-token Gated DeltaNet decode (`16K/32V × 128`), bank-conflict-free chunked WY prefill, vectorized causal `conv1d(k=4)+SiLU`, PLE dilated `conv1d`, `RMSNormGated` (raw `w` + `sigmoid(z)`), and per-token recurrent prefix capture for zero-rerun speculative verification.
  - `zenfer_attn_qsa.cu`: 8-CTA clustered GQA FlashDecoding (`16Q / 2KV × 256`), partial NeoX RoPE (`rot_dim = 64`), zero-`idx_raw` Q8 QSA pooled indexer (`compress_ratio = 4`, `budget = 2048`), windowed MTP KV ring (`4096` tokens), and **SealKV BMS-16 (`sealkv3` / `sealkv2`)** fused in-register bitplane + Rademacher-FWHT dequantization.
  - `zenfer_loop_cram.cu`: Fused shared-memory 6-step Hopfield-Tank CRAM (`M=16, C=8`), zero-param ProbFormer $O(D)$ analytical variance propagation, EBR `EnergyHead` + 1-step refinement, UpLoop channel-gated recurrence (`R=1..3`), adaptive halting (`off | soft | early_exit`), Over-Refusal orthogonal projection, and live guarded WSP steering.
  - `zenfer_sampler.cu`: Vectorized `float4` scans over `V = 248,320` logits, warp-private radix top-K, multi-SM argmax, DRY repetition penalty, and `llguidance` strict tool-call grammar bitmasking.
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
# Override GPU architecture with ZENFER_CUDA_ARCH=89 (or 90, 120)
cargo build --release
cargo test --release
```

### 2. Export a `Hua-35B` / `Qwen4-35B-A3B` Bundle
```bash
python3 tools/export_zenfer_bundle.py \
  /path/to/Hua-35B-BF16 \
  /path/to/Hua-35B-zenfer \
  --recipe duorate_22gb \
  --model-name Hua-35B
```
Recipes:
- `duorate_22gb` (default): `~16.9 GiB` weights — W4 on `mlp.experts.down`, attention, GDN, shared expert, `lm_head`, MTP; BF16 on HC/PLE mixers; W3 on middle `[4..36)` `mlp.experts.gate_up`.
- `duorate_w3_w4`: `~20.3 GiB` weights — keeps attention, GDN, shared expert, HC, PLE, and MTP in BF16.
- `w4_g128`: Uniform group-128 W4 quantization.

### 3. Inspect & Serve
```bash
# Validate bundle geometry, loop schedule, and cache slot map
./target/release/zenfer inspect --bundle /path/to/Hua-35B-zenfer

# Default 24 GiB recipe: full 1M (1,048,576) context with SealKV BMS-16 + zero-rerun MTP-3
# (defaults: --kv-dtype sealkv3 --max-ctx 1048576 --kv-pool-tokens 1048576 --max-seqs 1 --gpu-ckpts 1 --spec-mode mtp)
./target/release/zenfer serve \
  --bundle /path/to/Hua-35B-zenfer \
  --host 127.0.0.1 --port 8089

# Optional multi-sequence 131K Q8 KV recipe (21.18 GiB VRAM, higher multi-slot concurrency)
./target/release/zenfer serve \
  --bundle /path/to/Hua-35B-zenfer \
  --kv-dtype q8 --max-seqs 4 --gpu-ckpts 4 \
  --max-ctx 131072 --kv-pool-tokens 131072 \
  --spec-mode mtp --host 127.0.0.1 --port 8089
```

### 4. API Endpoints
- `POST /v1/chat/completions` — OpenAI-compatible JSON & SSE streaming (`extra_body`: `num_loops`, `halt_mode`, `spec_mode`)
- `GET /v1/models`, `GET /health`, `GET /metrics`
- `GET /v1/wsp/inspect`, `POST /v1/wsp/patch`, `POST /v1/wsp/rollback` — guarded live Weight-Space Programming runtime (when loop/CRAM sidecar is loaded)

---

## Crate Layout
```text
zenfer/
├── Cargo.toml                  # Cargo workspace + SemVer 0.1.0 package manifest
├── build.rs                    # Compiles csrc/*.cu with nvcc (-Werror=all-warnings) -> libzenfer_kernels.a
├── DESIGN.md                   # Complete architecture & math specification
├── CHANGELOG.md                # Release changelog
├── LICENSE                     # Apache-2.0
├── csrc/                       # 5 Blackwell sm_120 CUDA kernel suites + unified zenfer_kernels.h ABI
├── src/
│   ├── cuda/                   # FFI bindings + RAII DeviceBuffer, Stream, Event, CudaGraph, PinnedBuffer
│   ├── model/                  # Arch, mmap Bundle, Weights, CPU-mmap PLE, WSP, Engine (UpLoop/CRAM/MTP/SealKV)
│   ├── sampling/               # Code-safe DRY, llguidance strict tool grammar, hybrid GPU+CPU sampler
│   ├── scheduler/              # Paged KV pool, Radix prefix cache + recurrent checkpoints, Swarm batcher
│   └── server/                 # Axum OpenAI HTTP/SSE API, Qwen4 chat template, SQLite persistence
├── tools/                      # export_zenfer_bundle.py, parity_test.py
└── tests/                      # 61 deterministic CPU + live GPU parity/VRAM/scheduler/API tests
```
