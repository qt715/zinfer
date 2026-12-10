//! Architecture (`arch`), bundle loading (`bundle`), device weights (`weights`), the CPU-side
//! PLE/Engram table (`ple`), the live WSP runtime (`wsp`) and the GPU forward engine (`engine`).

pub mod arch;
pub mod bundle;
pub mod engine;
pub mod ple;
pub mod weights;
pub mod workspace;
pub mod wsp;
