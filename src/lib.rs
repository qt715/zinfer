//! zinfer — native Rust 2024 + CUDA (`sm_120`) inference engine for Hua-35B
//! (`Qwen4-35B-A3B-UpLoop`): 4-stream Hyper-Connections, 256-expert top-8 MoE, Gated DeltaNet,
//! Full-GQA + native QSA, Layer-1 PLE/Engram, UpLoop + CRAM + ProbFormer + EBR halting, MTP-3 /
//! LoopMax speculation and a live guarded WSP runtime behind an OpenAI-compatible HTTP/SSE API.
//!
//! Performance slices (see `DESIGN.md` §5) map onto disjoint files:
//! A `csrc/zinfer_w4_moe.cu`, B `csrc/zinfer_deltanet.cu`, C `csrc/zinfer_attn_qsa.cu`,
//! D `csrc/zinfer_loop_cram.cu` + `src/model/engine.rs`,
//! E `src/scheduler/` + `src/sampling/` + `src/model/ple.rs` (+ `csrc/zinfer_sampler.cu`).
#![recursion_limit = "256"]

pub mod capi;
pub mod cuda;
pub mod model;
pub mod plugin;
pub mod sampling;
pub mod scheduler;
pub mod server;
