//! CUDA bridge: raw FFI (`ffi`) to cudart / cuBLAS / every `csrc/zinfer_kernels.h` launcher, plus
//! RAII runtime wrappers (`runtime`).

pub mod ffi;
pub mod runtime;
