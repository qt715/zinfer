//! Architecture (`arch`), bundle loading (`bundle`), device weights (`weights`), the CPU-side
//! PLE/Engram table (`ple`), multimodal prefill/M-RoPE (`mm`), opt-in native CUDA encoders
//! (`vision`, `audio`), the live WSP runtime (`wsp`) and the GPU forward engine (`engine`).

pub mod action_predictor;

pub mod arch;
pub mod audio;
pub mod bundle;
pub mod clipboard;
pub mod coda_kv;
pub mod decision;
pub mod dora_delta;
pub mod dynamic_kv;
pub mod engine;
pub mod hyperspec;
pub mod hyperspec_v2;
pub mod jetflash;
pub mod kv_surgeon;
pub mod loopres;
pub mod mm;
pub mod ncm;
pub mod ple;
pub mod presets;
pub mod spec_drafter;
pub mod spotlight;
pub mod tree_spec;
pub mod vision;
pub mod weights;
pub mod workspace;
pub mod wsp;
