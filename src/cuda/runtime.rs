//! Safe, zero-overhead RAII wrappers over the CUDA runtime and cuBLAS: device selection,
//! device/pinned buffers, non-blocking streams, events, CUDA Graph capture/replay and FP32 GEMMs.
//!
//! Nothing here touches the GPU until a constructor is called, so CPU-only code paths (and the
//! CPU test-suite) never initialise a CUDA context.

use super::ffi::*;
use anyhow::{Result, anyhow, bail};
use std::ffi::{CStr, c_int, c_void};
use std::ptr;

#[cfg(zinfer_cuda_13)]
static MEMCPY_BATCH_UNSUPPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Decide whether `memcpy_batch` must bypass `cudaMemcpyBatchAsync` and use the portable
/// `cudaMemcpyAsync` loop (true whenever a stream is capturing or batch copies were disabled).
#[inline]
pub fn memcpy_batch_should_use_loop(capture_status: c_int, batch_disabled: bool) -> bool {
    batch_disabled || capture_status != CUDA_STREAM_CAPTURE_STATUS_NONE
}

/// CUDA error codes from `cudaMemcpyBatchAsync` that indicate the active driver or stream state
/// does not support batched memcpy and warrant falling back to `cudaMemcpyAsync`.
#[inline]
pub fn memcpy_batch_error_requires_fallback(code: cudaError_t) -> bool {
    matches!(
        code,
        CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
            | CUDA_ERROR_NOT_SUPPORTED
            | CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER
    )
}

pub fn cuda_error_string(code: cudaError_t) -> String {
    unsafe {
        let s = cudaGetErrorString(code);
        if s.is_null() { format!("cudaError {code}") } else { CStr::from_ptr(s).to_string_lossy().into_owned() }
    }
}

/// Typed CUDA runtime error preserving the numeric `cudaError_t` code across `anyhow` chains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaError {
    pub code: cudaError_t,
    pub what: String,
    pub detail: String,
}

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CUDA error in {}: {} ({})", self.what, self.detail, self.code)
    }
}

impl std::error::Error for CudaError {}

/// Drain and return the calling thread's sticky CUDA runtime error.
#[inline]
pub fn clear_last_error() -> cudaError_t {
    unsafe { cudaGetLastError() }
}

/// Return true if `err` (or any cause in its `anyhow` chain) represents `cudaErrorMemoryAllocation`.
#[inline]
pub fn is_cuda_oom(err: &anyhow::Error) -> bool {
    if let Some(ce) = err.downcast_ref::<CudaError>() {
        return ce.code == CUDA_ERROR_MEMORY_ALLOCATION;
    }
    err.chain().any(|cause| {
        cause
            .downcast_ref::<CudaError>()
            .is_some_and(|ce| ce.code == CUDA_ERROR_MEMORY_ALLOCATION)
            || cause.to_string().to_ascii_lowercase().contains("out of memory")
    })
}

#[inline]
pub fn check(code: cudaError_t, what: &str) -> Result<()> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(anyhow::Error::new(CudaError {
            code,
            what: what.to_owned(),
            detail: cuda_error_string(code),
        }))
    }
}

#[inline]
pub fn check_blas(code: cublasStatus_t, what: &str) -> Result<()> {
    if code == CUBLAS_STATUS_SUCCESS { Ok(()) } else { Err(anyhow!("cuBLAS error in {what}: status {code}")) }
}

/// Surface asynchronous kernel-launch errors (cheap; no synchronisation).
pub fn check_last(what: &str) -> Result<()> {
    check(unsafe { cudaGetLastError() }, what)
}

/// Check the status a `zf_*` kernel launcher returned (`cudaGetLastError()` after its launches).
#[inline]
pub fn kcheck(code: std::ffi::c_int, launcher: &str) -> Result<()> {
    check(code, launcher)
}

/// Number of visible CUDA devices (0 when no driver/device is present; never errors).
pub fn device_count() -> usize {
    let mut count: c_int = 0;
    if unsafe { cudaGetDeviceCount(&mut count) } == CUDA_SUCCESS { count.max(0) as usize } else { 0 }
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub index: i32,
    pub pci_bus_id: String,
    pub sm_count: i32,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub total_mem: usize,
    pub free_mem: usize,
}

impl DeviceInfo {
    pub fn cc(&self) -> (i32, i32) {
        (self.cc_major, self.cc_minor)
    }
    pub fn arch_family(&self) -> &'static str {
        match (self.cc_major, self.cc_minor) {
            (8, 0) | (8, 6) | (8, 7) => "Ampere",
            (8, 9) => "Ada",
            (9, _) => "Hopper",
            (10, _) | (12, _) => "Blackwell",
            _ if self.cc_major > 12 => "Post-Blackwell",
            _ => "Legacy",
        }
    }
    pub fn supports_fp8(&self) -> bool {
        self.cc() >= (8, 9)
    }
    pub fn supports_pdl(&self) -> bool {
        self.cc_major >= 9
    }
    pub fn supports_nvfp4(&self) -> bool {
        self.cc_major >= 10
    }
}

/// Compute capability `(major, minor)` of the currently selected CUDA device.
pub fn current_device_cc() -> (i32, i32) {
    let mut dev: c_int = 0;
    if unsafe { cudaGetDevice(&mut dev) } != CUDA_SUCCESS {
        return (0, 0);
    }
    let mut major: c_int = 0;
    let mut minor: c_int = 0;
    if unsafe { cudaDeviceGetAttribute(&mut major, CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR, dev) } != CUDA_SUCCESS {
        return (0, 0);
    }
    if unsafe { cudaDeviceGetAttribute(&mut minor, CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR, dev) } != CUDA_SUCCESS {
        return (major, 0);
    }
    (major, minor)
}

/// Resolved dense-layer quantization flags after gating against the active GPU's compute capability.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DensePrecisionConfig {
    pub dense_fp8: bool,
    pub dense_nvfp4: bool,
    pub fp8_hc: bool,
    pub nvfp4_lm_head: bool,
    pub fp8_lm_head: bool,
    pub shared_expert_nvfp4: bool,
}

impl DensePrecisionConfig {
    pub fn resolve_for_cc_with_env(
        cc: (i32, i32),
        dense_nvfp4_env: Option<&str>,
        dense_fp8_env: Option<&str>,
        fp8_hc_env: Option<&str>,
        nvfp4_lm_env: Option<&str>,
        fp8_lm_env: Option<&str>,
        shared_expert_nvfp4_env: Option<&str>,
        warn: bool,
    ) -> Self {
        let supports_fp8 = cc >= (8, 9);
        let supports_nvfp4 = cc.0 >= 10;

        let req_nvfp4 = dense_nvfp4_env == Some("1");
        let req_fp8 = match dense_fp8_env {
            Some("1") => true,
            Some("auto") => supports_fp8,
            _ => false,
        };
        let req_fp8_hc = fp8_hc_env == Some("1");
        let req_nvfp4_lm = nvfp4_lm_env == Some("1");
        let req_shared_nvfp4 = shared_expert_nvfp4_env == Some("1");

        let mut dense_nvfp4 = req_nvfp4 && supports_nvfp4;
        let mut dense_fp8 = req_fp8 && supports_fp8;
        let fp8_hc = req_fp8_hc && supports_fp8;
        let nvfp4_lm_head = req_nvfp4_lm && supports_nvfp4;
        let shared_expert_nvfp4 = req_shared_nvfp4 && supports_nvfp4;

        if req_nvfp4 && !supports_nvfp4 {
            if supports_fp8 {
                dense_fp8 = true;
                if warn {
                    eprintln!("[zinfer] ZINFER_DENSE_NVFP4=1 requires sm_100+ (found sm_{}{}); falling back to FP8 E4M3", cc.0, cc.1);
                }
            } else if warn {
                eprintln!("[zinfer] ZINFER_DENSE_NVFP4=1 requires sm_100+ (found sm_{}{}); falling back to BF16", cc.0, cc.1);
            }
            dense_nvfp4 = false;
        }
        if req_shared_nvfp4 && !supports_nvfp4 && warn {
            eprintln!("[zinfer] ZINFER_SHARED_EXPERT_NVFP4=1 requires sm_100+ (found sm_{}{}); keeping shared experts in BF16", cc.0, cc.1);
        }
        if (dense_fp8_env == Some("1") || req_fp8_hc) && !supports_fp8 && warn {
            eprintln!("[zinfer] FP8 dense path requires sm_89+ (Ada/Hopper/Blackwell, found sm_{}{}); using native BF16 Tensor Cores", cc.0, cc.1);
        }
        let fp8_lm_head = fp8_lm_env
            .map_or(dense_fp8 || dense_nvfp4, |v| v == "1")
            && supports_fp8;
        Self { dense_fp8, dense_nvfp4, fp8_hc, nvfp4_lm_head, fp8_lm_head, shared_expert_nvfp4 }
    }

    pub fn resolve_for_current_device(warn: bool) -> Self {
        let cc = current_device_cc();
        let dense_nvfp4_env = std::env::var("ZINFER_DENSE_NVFP4").ok();
        let dense_fp8_env = std::env::var("ZINFER_DENSE_FP8").ok();
        let fp8_hc_env = std::env::var("ZINFER_FP8_HC").ok();
        let nvfp4_lm_env = std::env::var("ZINFER_NVFP4_LM_HEAD").ok();
        let fp8_lm_env = std::env::var("ZINFER_FP8_LM_HEAD").ok();
        let shared_expert_nvfp4_env = std::env::var("ZINFER_SHARED_EXPERT_NVFP4").ok();
        Self::resolve_for_cc_with_env(
            cc,
            dense_nvfp4_env.as_deref(),
            dense_fp8_env.as_deref(),
            fp8_hc_env.as_deref(),
            nvfp4_lm_env.as_deref(),
            fp8_lm_env.as_deref(),
            shared_expert_nvfp4_env.as_deref(),
            warn,
        )
    }
}

/// PCI bus id (`0000:01:00.0`) of a logical CUDA device; does not create a context on it.
pub fn device_pci_bus_id(index: i32) -> Result<String> {
    let mut buf = [0 as std::ffi::c_char; 64];
    check(unsafe { cudaDeviceGetPCIBusId(buf.as_mut_ptr(), buf.len() as c_int, index) }, "cudaDeviceGetPCIBusId")?;
    Ok(unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().to_lowercase())
}

/// Select the CUDA device for the calling thread and report its properties.
/// With `CUDA_VISIBLE_DEVICES=0` the physical GPU 0 is logical index 0. When `require_pci` is set,
/// refuse (before creating any context) unless the device sits on exactly that PCI bus id.
pub fn select_device(index: i32, require_pci: Option<&str>) -> Result<DeviceInfo> {
    let mut count: c_int = 0;
    check(unsafe { cudaGetDeviceCount(&mut count) }, "cudaGetDeviceCount")?;
    if index < 0 || index >= count {
        bail!("--gpu {index} out of range: {count} visible CUDA device(s)");
    }
    let pci_bus_id = device_pci_bus_id(index)?;
    if let Some(req) = require_pci.filter(|r| !r.is_empty())
        && pci_bus_id != req.to_lowercase()
    {
        bail!("refusing CUDA device {index}: PCI bus id {pci_bus_id} != required {req} (set CUDA_VISIBLE_DEVICES / --gpu / --require-pci)");
    }
    check(unsafe { cudaSetDevice(index) }, "cudaSetDevice")?;
    // Ensure zero-copy pinned-host mapping (`cudaHostAllocMapped`) is enabled before primary context init.
    // `CUDA_ERROR_SET_ON_ACTIVE_PROCESS` is harmless when a context is already active (64-bit Linux UVA maps by default).
    let flag_rc = unsafe { cudaSetDeviceFlags(CUDA_DEVICE_MAP_HOST) };
    if flag_rc != CUDA_SUCCESS && flag_rc != CUDA_ERROR_SET_ON_ACTIVE_PROCESS {
        check(flag_rc, "cudaSetDeviceFlags(cudaDeviceMapHost)")?;
    }
    let mut sm: c_int = 0;
    let mut cc_major: c_int = 0;
    let mut cc_minor: c_int = 0;
    check(unsafe { cudaDeviceGetAttribute(&mut sm, CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT, index) }, "cudaDeviceGetAttribute(sm)")?;
    check(unsafe { cudaDeviceGetAttribute(&mut cc_major, CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MAJOR, index) }, "cudaDeviceGetAttribute(cc_major)")?;
    check(unsafe { cudaDeviceGetAttribute(&mut cc_minor, CUDA_DEV_ATTR_COMPUTE_CAPABILITY_MINOR, index) }, "cudaDeviceGetAttribute(cc_minor)")?;
    let (mut free, mut total) = (0usize, 0usize);
    check(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
    Ok(DeviceInfo { index, pci_bus_id, sm_count: sm, cc_major, cc_minor, total_mem: total, free_mem: free })
}
pub fn mem_info() -> Result<(usize, usize)> {
    let (mut free, mut total) = (0usize, 0usize);
    check(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
    Ok((free, total))
}

/// Owned GPU-accessible allocation: either VRAM (`cudaMalloc`) or zero-copy pinned host memory
/// (`cudaHostAllocMapped` + `cudaHostGetDevicePointer`, consuming `0` bytes of GPU VRAM).
pub struct DeviceBuffer {
    ptr: *mut c_void,
    /// Non-null ONLY when backed by `cudaHostAllocMapped`; freed via `cudaFreeHost(host_ptr)`.
    host_ptr: *mut c_void,
    bytes: usize,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut p: *mut c_void = ptr::null_mut();
        if bytes > 0 {
            check(unsafe { cudaMalloc(&mut p, bytes) }, &format!("cudaMalloc({bytes} bytes)"))?;
        }
        Ok(Self { ptr: p, host_ptr: ptr::null_mut(), bytes })
    }

    /// Allocate zero-copy page-locked host RAM mapped into the GPU address space (`0` GPU VRAM).
    /// `as_ptr()` / `ptr()` return the GPU-mapped device pointer transparently accepted by all CUDA kernels.
    pub fn alloc_host_mapped(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self { ptr: ptr::null_mut(), host_ptr: ptr::null_mut(), bytes: 0 });
        }
        let mut host_p: *mut c_void = ptr::null_mut();
        check(
            unsafe { cudaHostAlloc(&mut host_p, bytes, CUDA_HOST_ALLOC_MAPPED | CUDA_HOST_ALLOC_PORTABLE) },
            &format!("cudaHostAlloc(mapped, {bytes} bytes)"),
        )?;
        let mut dev_p: *mut c_void = ptr::null_mut();
        let rc = unsafe { cudaHostGetDevicePointer(&mut dev_p, host_p, 0) };
        if rc != CUDA_SUCCESS {
            unsafe {
                cudaFreeHost(host_p);
            }
            check(rc, "cudaHostGetDevicePointer")?;
        }
        Ok(Self { ptr: dev_p, host_ptr: host_p, bytes })
    }

    pub fn zeroed(bytes: usize, stream: &Stream) -> Result<Self> {
        let b = Self::alloc(bytes)?;
        b.memset(0, stream)?;
        Ok(b)
    }

    pub fn from_slice<T: Copy>(data: &[T]) -> Result<Self> {
        let bytes = std::mem::size_of_val(data);
        let b = Self::alloc(bytes)?;
        if bytes > 0 {
            check(unsafe { cudaMemcpy(b.ptr, data.as_ptr() as *const c_void, bytes, CUDA_MEMCPY_H2D) }, "cudaMemcpy H2D")?;
            // Pageable H2D copies may return once staged while still in flight on stream 0;
            // sync stream 0 so CUDA_STREAM_NON_BLOCKING consumers cannot race the transfer.
            check(unsafe { cudaStreamSynchronize(ptr::null_mut()) }, "cudaStreamSynchronize(0)")?;
        }
        Ok(b)
    }

    /// Copy `data` into zero-copy pinned host memory mapped into the GPU address space (`0` GPU VRAM).
    pub fn from_slice_host_mapped<T: Copy>(data: &[T]) -> Result<Self> {
        let bytes = std::mem::size_of_val(data);
        let b = Self::alloc_host_mapped(bytes)?;
        if bytes > 0 {
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.host_ptr as *mut u8, bytes);
            }
        }
        Ok(b)
    }

    #[inline]
    pub fn is_host_mapped(&self) -> bool {
        !self.host_ptr.is_null()
    }
    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    /// GPU VRAM bytes consumed (`0` when backed by zero-copy pinned host memory).
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        if self.is_host_mapped() { 0 } else { self.bytes }
    }
    /// Pinned host RAM bytes consumed (`0` when backed by GPU VRAM).
    #[inline]
    pub fn host_bytes(&self) -> usize {
        if self.is_host_mapped() { self.bytes } else { 0 }
    }
    #[inline]
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }
    /// Underlying page-locked host pointer when backed by `cudaHostAllocMapped` (null if GPU-resident).
    #[inline]
    pub fn host_ptr(&self) -> *mut c_void {
        self.host_ptr
    }
    #[inline]
    pub fn as_ptr<T>(&self) -> *mut T {
        self.ptr as *mut T
    }
    /// Pointer to element `elem` of a buffer viewed as `[T]`.
    #[inline]
    pub fn at<T>(&self, elem: usize) -> *mut T {
        debug_assert!((elem * std::mem::size_of::<T>()) <= self.bytes);
        unsafe { (self.ptr as *mut T).add(elem) }
    }

    pub fn memset(&self, value: u8, stream: &Stream) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        if self.is_host_mapped() {
            // `cudaMemsetAsync` is unsupported for host-mapped pointers on some drivers; sync and fill on host.
            stream.synchronize()?;
            unsafe { ptr::write_bytes(self.host_ptr as *mut u8, value, self.bytes) };
            return Ok(());
        }
        check(unsafe { cudaMemsetAsync(self.ptr, value as c_int, self.bytes, stream.raw()) }, "cudaMemsetAsync")
    }

    pub fn copy_from_host_sync<T: Copy>(&self, elem_off: usize, data: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(data);
        if bytes == 0 {
            return Ok(());
        }
        let off = elem_off * std::mem::size_of::<T>();
        if off + bytes > self.bytes {
            bail!("copy_from_host_sync out of bounds ({off}+{bytes} > {})", self.bytes);
        }
        if self.is_host_mapped() {
            unsafe {
                ptr::copy_nonoverlapping(data.as_ptr() as *const u8, (self.host_ptr as *mut u8).add(off), bytes);
            }
            return Ok(());
        }
        check(
            unsafe { cudaMemcpy((self.ptr as *mut u8).add(off) as *mut c_void, data.as_ptr() as *const c_void, bytes, CUDA_MEMCPY_H2D) },
            "cudaMemcpy H2D",
        )?;
        check(unsafe { cudaStreamSynchronize(ptr::null_mut()) }, "cudaStreamSynchronize(0)")
    }

    pub fn copy_to_host_sync<T: Copy>(&self, elem_off: usize, out: &mut [T]) -> Result<()> {
        let bytes = std::mem::size_of_val(out);
        if bytes == 0 {
            return Ok(());
        }
        let off = elem_off * std::mem::size_of::<T>();
        if off + bytes > self.bytes {
            bail!("copy_to_host_sync out of bounds");
        }
        if self.is_host_mapped() {
            unsafe {
                ptr::copy_nonoverlapping((self.host_ptr as *const u8).add(off), out.as_mut_ptr() as *mut u8, bytes);
            }
            return Ok(());
        }
        check(
            unsafe {
                cudaMemcpy(out.as_mut_ptr() as *mut c_void, (self.ptr as *const u8).add(off) as *const c_void, bytes, CUDA_MEMCPY_D2H)
            },
            "cudaMemcpy D2H",
        )
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                cudaFreeHost(self.host_ptr);
            }
        } else if !self.ptr.is_null() {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }
}

/// Page-locked host buffer (for async H2D/D2H staging).
pub struct PinnedBuffer<T: Copy> {
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Copy + Send> Send for PinnedBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedBuffer<T> {}

impl<T: Copy> PinnedBuffer<T> {
    pub fn new(len: usize) -> Result<Self> {
        let mut p: *mut c_void = ptr::null_mut();
        let bytes = len * std::mem::size_of::<T>();
        if bytes > 0 {
            check(unsafe { cudaMallocHost(&mut p, bytes) }, &format!("cudaMallocHost({bytes} bytes)"))?;
            unsafe { ptr::write_bytes(p as *mut u8, 0, bytes) };
        }
        Ok(Self { ptr: p as *mut T, len })
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    #[inline]
    pub fn as_ptr(&self) -> *mut T {
        self.ptr
    }
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.ptr, self.len) } }
    }
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) } }
    }
}

impl<T: Copy> Drop for PinnedBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                cudaFreeHost(self.ptr as *mut c_void);
            }
        }
    }
}

/// Non-blocking CUDA stream.
pub struct Stream {
    raw: cudaStream_t,
}

unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    pub fn new() -> Result<Self> {
        let mut s: cudaStream_t = ptr::null_mut();
        check(unsafe { cudaStreamCreateWithFlags(&mut s, CUDA_STREAM_NON_BLOCKING) }, "cudaStreamCreateWithFlags")?;
        Ok(Self { raw: s })
    }
    #[inline]
    pub fn raw(&self) -> cudaStream_t {
        self.raw
    }
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { cudaStreamSynchronize(self.raw) }, "cudaStreamSynchronize")
    }
    /// Make all future work on this stream wait for `event` without blocking the host.
    #[inline]
    pub fn wait_event(&self, event: &Event) -> Result<()> {
        check(unsafe { cudaStreamWaitEvent(self.raw, event.raw, 0) }, "cudaStreamWaitEvent")
    }
    /// Async H2D copy of `bytes` from host pointer (must be pinned for true asynchrony).
    ///
    /// # Safety
    /// `dst` must be a device allocation and `src` a host buffer, both valid for `bytes` bytes until
    /// the copy has executed on this stream.
    pub unsafe fn h2d(&self, dst: *mut c_void, src: *const c_void, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        check(unsafe { cudaMemcpyAsync(dst, src, bytes, CUDA_MEMCPY_H2D, self.raw) }, "cudaMemcpyAsync H2D")
    }
    /// # Safety
    /// `src` must be device memory and `dst` host memory, both valid for `bytes` until the copy completes.
    pub unsafe fn d2h(&self, dst: *mut c_void, src: *const c_void, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        check(unsafe { cudaMemcpyAsync(dst, src, bytes, CUDA_MEMCPY_D2H, self.raw) }, "cudaMemcpyAsync D2H")
    }
    /// # Safety
    /// Both pointers must be device memory valid for `bytes` bytes.
    pub unsafe fn d2d(&self, dst: *mut c_void, src: *const c_void, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        check(unsafe { cudaMemcpyAsync(dst, src, bytes, CUDA_MEMCPY_D2D, self.raw) }, "cudaMemcpyAsync D2D")
    }
    /// Query the CUDA stream capture status (`CUDA_STREAM_CAPTURE_STATUS_*`).
    #[inline]
    pub fn capture_status(&self) -> Result<c_int> {
        let mut status: c_int = CUDA_STREAM_CAPTURE_STATUS_NONE;
        check(unsafe { cudaStreamIsCapturing(self.raw, &mut status) }, "cudaStreamIsCapturing")?;
        Ok(status)
    }

    /// True if this stream is actively capturing (or invalidated during capture) a CUDA Graph.
    #[inline]
    pub fn is_capturing(&self) -> Result<bool> {
        Ok(self.capture_status()? != CUDA_STREAM_CAPTURE_STATUS_NONE)
    }

    unsafe fn memcpy_batch_loop(
        &self,
        copies: &[(*mut c_void, *const c_void, usize)],
        fallback_kind: c_int,
        what: &str,
    ) -> Result<()> {
        for &(dst, src, bytes) in copies {
            if bytes != 0 {
                check(unsafe { cudaMemcpyAsync(dst, src, bytes, fallback_kind, self.raw) }, what)?;
            }
        }
        Ok(())
    }

    unsafe fn memcpy_batch(
        &self,
        copies: &[(*mut c_void, *const c_void, usize)],
        src_access_order: c_int,
        fallback_kind: c_int,
        what: &str,
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        #[cfg(not(zinfer_cuda_13))]
        {
            let _ = src_access_order;
            return unsafe { self.memcpy_batch_loop(copies, fallback_kind, what) };
        }
        #[cfg(zinfer_cuda_13)]
        {
            use std::sync::atomic::Ordering;

            // Never call cudaMemcpyBatchAsync while a stream is capturing: on drivers < 13.5
            // (e.g. Ada sm_89 laptops running a CUDA 13.5-compiled multi-arch binary), calling
            // it inside cudaStreamBeginCapture returns cudaErrorStreamCaptureUnsupported (900)
            // and immediately invalidates the capture sequence. Per-entry cudaMemcpyAsync is
            // 100% graph-capturable across CUDA 11/12/13 and sm_80..sm_120a.
            let batch_disabled = MEMCPY_BATCH_UNSUPPORTED.load(Ordering::Relaxed);
            if batch_disabled || memcpy_batch_should_use_loop(self.capture_status()?, false) {
                return unsafe { self.memcpy_batch_loop(copies, fallback_kind, what) };
            }

            const STACK_CAP: usize = 128;
            let mut attr = cudaMemcpyAttributes {
                src_access_order,
                src_loc_hint: cudaMemLocation { loc_type: CUDA_MEM_LOCATION_TYPE_NONE, id: 0 },
                dst_loc_hint: cudaMemLocation { loc_type: CUDA_MEM_LOCATION_TYPE_NONE, id: 0 },
                flags: CUDA_MEMCPY_FLAG_DEFAULT,
            };
            let mut idx0: usize = 0;

            let err = if copies.len() <= STACK_CAP {
                let mut dsts = [ptr::null_mut::<c_void>(); STACK_CAP];
                let mut srcs = [ptr::null::<c_void>(); STACK_CAP];
                let mut sizes = [0usize; STACK_CAP];
                let mut n = 0usize;
                for &(dst, src, bytes) in copies {
                    if bytes != 0 {
                        dsts[n] = dst;
                        srcs[n] = src;
                        sizes[n] = bytes;
                        n += 1;
                    }
                }
                match n {
                    0 => return Ok(()),
                    1 => return check(unsafe { cudaMemcpyAsync(dsts[0], srcs[0], sizes[0], fallback_kind, self.raw) }, what),
                    _ => unsafe {
                        cudaMemcpyBatchAsync(
                            dsts.as_ptr(),
                            srcs.as_ptr(),
                            sizes.as_ptr(),
                            n,
                            &mut attr,
                            &mut idx0,
                            1,
                            self.raw,
                        )
                    },
                }
            } else {
                let mut dsts = Vec::with_capacity(copies.len());
                let mut srcs = Vec::with_capacity(copies.len());
                let mut sizes = Vec::with_capacity(copies.len());
                for &(dst, src, bytes) in copies {
                    if bytes != 0 {
                        dsts.push(dst);
                        srcs.push(src);
                        sizes.push(bytes);
                    }
                }
                match sizes.len() {
                    0 => return Ok(()),
                    1 => return check(unsafe { cudaMemcpyAsync(dsts[0], srcs[0], sizes[0], fallback_kind, self.raw) }, what),
                    n => unsafe {
                        cudaMemcpyBatchAsync(
                            dsts.as_ptr(),
                            srcs.as_ptr(),
                            sizes.as_ptr(),
                            n,
                            &mut attr,
                            &mut idx0,
                            1,
                            self.raw,
                        )
                    },
                }
            };

            if err == CUDA_SUCCESS {
                Ok(())
            } else if memcpy_batch_error_requires_fallback(err) {
                if err != CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED {
                    MEMCPY_BATCH_UNSUPPORTED.store(true, Ordering::Relaxed);
                }
                // Clear sticky runtime error before replaying via portable cudaMemcpyAsync loop.
                let _ = unsafe { cudaGetLastError() };
                unsafe { self.memcpy_batch_loop(copies, fallback_kind, what) }
            } else {
                check(err, what)
            }
        }
    }

    /// Batched async D2D copies (uses CUDA 13.5 `cudaMemcpyBatchAsync` when non-capturing and
    /// supported by the active driver; automatically uses graph-capturable `cudaMemcpyAsync`
    /// loop during CUDA Graph capture or on older drivers).
    ///
    /// # Safety
    /// All entries must be valid device memory for their byte lengths and mutually non-overlapping
    /// (copies inside a batch have no ordering guarantee relative to each other).
    pub unsafe fn d2d_batch(&self, copies: &[(*mut c_void, *const c_void, usize)]) -> Result<()> {
        unsafe { self.memcpy_batch(copies, CUDA_MEMCPY_SRC_ACCESS_ORDER_STREAM, CUDA_MEMCPY_D2D, "cudaMemcpyBatchAsync D2D") }
    }

    /// Batched async H2D copies in stream order (compatible with CUDA Graph capture across all drivers).
    ///
    /// # Safety
    /// Every `dst` must be valid device memory and every `src` a host buffer (pinned for async/graph
    /// execution) that stays valid until the batch executes on this stream. Entries must not overlap.
    pub unsafe fn h2d_batch(&self, copies: &[(*mut c_void, *const c_void, usize)]) -> Result<()> {
        unsafe { self.memcpy_batch(copies, CUDA_MEMCPY_SRC_ACCESS_ORDER_STREAM, CUDA_MEMCPY_H2D, "cudaMemcpyBatchAsync H2D") }
    }

    /// Batched async D2H copies in stream order (used for direct-to-CPU checkpoints when `gpu_ckpts == 0`).
    ///
    /// # Safety
    /// Every `src` must be valid device memory and every `dst` a host buffer (pinned for async execution).
    pub unsafe fn d2h_batch(&self, copies: &[(*mut c_void, *const c_void, usize)]) -> Result<()> {
        unsafe { self.memcpy_batch(copies, CUDA_MEMCPY_SRC_ACCESS_ORDER_STREAM, CUDA_MEMCPY_D2H, "cudaMemcpyBatchAsync D2H") }
    }

    /// Batched async H2D copies whose host sources are ephemeral (e.g. local `Vec`/stack buffers).
    /// Uses `cudaMemcpySrcAccessOrderDuringApiCall` when batched (or pageable `cudaMemcpyAsync`
    /// fallback), guaranteeing all host reads finish before returning. Not valid inside CUDA Graph capture.
    ///
    /// # Safety
    /// Every `dst` must be valid device memory, every `src` readable for `bytes` during the call,
    /// and entries must be mutually non-overlapping.
    pub unsafe fn h2d_batch_ephemeral(&self, copies: &[(*mut c_void, *const c_void, usize)]) -> Result<()> {
        unsafe {
            self.memcpy_batch(
                copies,
                CUDA_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL,
                CUDA_MEMCPY_H2D,
                "cudaMemcpyBatchAsync H2D (ephemeral)",
            )
        }
    }
    /// # Safety
    /// `dst` must be device memory valid for `bytes` bytes.
    pub unsafe fn memset(&self, dst: *mut c_void, value: u8, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        check(unsafe { cudaMemsetAsync(dst, value as c_int, bytes, self.raw) }, "cudaMemsetAsync")
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                cudaStreamDestroy(self.raw);
            }
        }
    }
}

/// Synchronously copy `bytes` from device pointer `src` to host `dst` on a raw `cudaStream_t`.
///
/// # Safety
/// `src` must be valid device memory and `dst` valid host memory for at least `bytes` bytes.
pub unsafe fn d2h_sync_stream(
    stream: cudaStream_t,
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    check(unsafe { cudaMemcpyAsync(dst, src, bytes, CUDA_MEMCPY_D2H, stream) }, "cudaMemcpyAsync D2H (plugin)")?;
    check(unsafe { cudaStreamSynchronize(stream) }, "cudaStreamSynchronize (plugin)")
}

/// Timing-disabled CUDA event (cross-stream ordering and host-side completion waits).
pub struct Event {
    raw: cudaEvent_t,
}

unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    pub fn new() -> Result<Self> {
        let mut e: cudaEvent_t = ptr::null_mut();
        check(unsafe { cudaEventCreateWithFlags(&mut e, CUDA_EVENT_DISABLE_TIMING) }, "cudaEventCreateWithFlags")?;
        Ok(Self { raw: e })
    }
    pub fn new_timed() -> Result<Self> {
        let mut e: cudaEvent_t = ptr::null_mut();
        check(unsafe { cudaEventCreateWithFlags(&mut e, 0) }, "cudaEventCreateWithFlags")?;
        Ok(Self { raw: e })
    }
    /// Capture the work enqueued on `stream` so far.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        check(unsafe { cudaEventRecord(self.raw, stream.raw()) }, "cudaEventRecord")
    }
    /// Make `stream` wait (on the device) for the recorded work.
    pub fn wait_on(&self, stream: &Stream) -> Result<()> {
        check(unsafe { cudaStreamWaitEvent(stream.raw(), self.raw, 0) }, "cudaStreamWaitEvent")
    }
    /// Block the host until the recorded work completes.
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { cudaEventSynchronize(self.raw) }, "cudaEventSynchronize")
    }
    /// Elapsed GPU time in milliseconds from `self` to `end` (both must be timed and complete).
    pub fn elapsed_ms(&self, end: &Self) -> Result<f32> {
        let mut ms = 0.0f32;
        check(unsafe { cudaEventElapsedTime(&mut ms, self.raw, end.raw) }, "cudaEventElapsedTime")?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                cudaEventDestroy(self.raw);
            }
        }
    }
}

/// Instantiated CUDA graph (replayable).
pub struct CudaGraph {
    graph: cudaGraph_t,
    exec: cudaGraphExec_t,
}

unsafe impl Send for CudaGraph {}

/// Outcome of `capture_graph_with_oom_recovery`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphCaptureOutcome<G> {
    Captured(G),
    EagerFallback,
}

/// Minimum post-init free VRAM headroom (1.50 GiB) recommended for CUDA graph instantiation
/// without risking `cudaErrorMemoryAllocation`.
pub const LOW_VRAM_HEADROOM_WARN_BYTES: usize = 3 * (1usize << 29);

/// Format a startup warning if post-init free VRAM is below `LOW_VRAM_HEADROOM_WARN_BYTES`.
pub fn low_vram_headroom_warning(free_bytes: usize, total_bytes: usize) -> Option<String> {
    if total_bytes == 0 || free_bytes >= LOW_VRAM_HEADROOM_WARN_BYTES {
        return None;
    }
    let gib = (1u64 << 30) as f64;
    Some(format!(
        "[zinfer] warn: low post-init free VRAM ({:.2} GiB / {:.2} GiB < 1.50 GiB); CUDA graph capture may hit OOM and fall back to eager execution (consider lowering --kv-pool-tokens or --gpu-ckpts)",
        free_bytes as f64 / gib,
        total_bytes as f64 / gib,
    ))
}

/// Run CUDA graph capture with Mission #26 OOM recovery:
/// 1. If `is_disabled(state)` is already true, execute `eager(state)` directly.
/// 2. Attempt `capture(state)`.
/// 3. On CUDA OOM: invoke `evict_all(state)` once to release cached graphs, then retry `capture(state)` once.
/// 4. If retry also hits CUDA OOM: call `set_disabled(state)`, log a warning, and execute `eager(state)`
///    directly so the request completes cleanly with zero sticky CUDA errors.
/// 5. Non-OOM errors propagate immediately without mutating the disabled flag.
pub fn capture_graph_with_oom_recovery<S, G, FC, FE, FEager>(
    state: &mut S,
    site: &str,
    is_disabled: impl Fn(&S) -> bool,
    set_disabled: impl Fn(&mut S),
    mut capture: FC,
    mut evict_all: FE,
    mut eager: FEager,
) -> Result<GraphCaptureOutcome<G>>
where
    FC: FnMut(&S) -> Result<G>,
    FE: FnMut(&mut S) -> usize,
    FEager: FnMut(&S) -> Result<()>,
{
    if is_disabled(state) {
        eager(state)?;
        return Ok(GraphCaptureOutcome::EagerFallback);
    }
    match capture(state) {
        Ok(g) => Ok(GraphCaptureOutcome::Captured(g)),
        Err(err) if is_cuda_oom(&err) => {
            let evicted = evict_all(state);
            eprintln!(
                "[zinfer] warn: CUDA graph OOM in {site} ({err}); evicted {evicted} cached graph(s) and retrying capture once"
            );
            match capture(state) {
                Ok(g) => Ok(GraphCaptureOutcome::Captured(g)),
                Err(retry_err) if is_cuda_oom(&retry_err) => {
                    set_disabled(state);
                    eprintln!(
                        "[zinfer] warn: CUDA graph OOM in {site} persists after cache eviction ({retry_err}); falling back to eager execution"
                    );
                    eager(state)?;
                    Ok(GraphCaptureOutcome::EagerFallback)
                }
                Err(other) => Err(other),
            }
        }
        Err(other) => Err(other),
    }
}

impl CudaGraph {
    /// Capture every kernel `body` enqueues on `stream` into an executable graph.
    ///
    /// Drains `cudaGetLastError()` on every error path so a failed capture or instantiation
    /// (especially `cudaErrorMemoryAllocation = 2`) never leaves a sticky thread CUDA error
    /// that would poison subsequent kernel launches such as `zf_confidence_batch`.
    pub fn capture<F: FnOnce() -> Result<()>>(stream: &Stream, body: F) -> Result<Self> {
        let begin = unsafe { cudaStreamBeginCapture(stream.raw(), CUDA_CAPTURE_MODE_THREAD_LOCAL) };
        if begin != CUDA_SUCCESS {
            let _ = clear_last_error();
            check(begin, "cudaStreamBeginCapture")?;
        }
        let body_res = body();
        let mut graph: cudaGraph_t = ptr::null_mut();
        let end = unsafe { cudaStreamEndCapture(stream.raw(), &mut graph) };
        if let Err(err) = body_res {
            if !graph.is_null() {
                unsafe { cudaGraphDestroy(graph) };
            }
            let _ = clear_last_error();
            return Err(err);
        }
        if end != CUDA_SUCCESS {
            if !graph.is_null() {
                unsafe { cudaGraphDestroy(graph) };
            }
            let _ = clear_last_error();
            check(end, "cudaStreamEndCapture")?;
        }
        let mut exec: cudaGraphExec_t = ptr::null_mut();
        let inst = unsafe { cudaGraphInstantiate(&mut exec, graph, 0) };
        if inst != CUDA_SUCCESS {
            unsafe { cudaGraphDestroy(graph) };
            let _ = clear_last_error();
            check(inst, "cudaGraphInstantiate")?;
        }
        Ok(Self { graph, exec })
    }

    #[inline]
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        check(unsafe { cudaGraphLaunch(self.exec, stream.raw()) }, "cudaGraphLaunch")
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                cudaGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                cudaGraphDestroy(self.graph);
            }
        }
    }
}

/// cuBLAS handle bound to one stream with a fixed, pre-allocated workspace
/// (required for allocation-free CUDA Graph capture).
pub struct Cublas {
    handle: cublasHandle_t,
    _workspace: DeviceBuffer,
}

unsafe impl Send for Cublas {}

pub const CUBLAS_WORKSPACE_BYTES: usize = 32 << 20;

impl Cublas {
    pub fn new(stream: &Stream) -> Result<Self> {
        let mut h: cublasHandle_t = ptr::null_mut();
        check_blas(unsafe { cublasCreate_v2(&mut h) }, "cublasCreate")?;
        let ws = DeviceBuffer::alloc(CUBLAS_WORKSPACE_BYTES)?;
        check_blas(unsafe { cublasSetStream_v2(h, stream.raw()) }, "cublasSetStream")?;
        check_blas(unsafe { cublasSetWorkspace_v2(h, ws.ptr(), ws.bytes()) }, "cublasSetWorkspace")?;
        check_blas(unsafe { cublasSetMathMode(h, CUBLAS_DEFAULT_MATH) }, "cublasSetMathMode")?;
        Ok(Self { handle: h, _workspace: ws })
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_raw(
        &self,
        dtype: c_int,
        trans_a_cm: c_int,
        trans_b_cm: c_int,
        m_cm: usize,
        n_cm: usize,
        k: usize,
        a_cm: *const c_void,
        lda: usize,
        b_cm: *const c_void,
        ldb: usize,
        c: *mut c_void,
        ldc: usize,
        beta: f32,
    ) -> Result<()> {
        let alpha = 1.0f32;
        check_blas(
            unsafe {
                cublasGemmEx(
                    self.handle,
                    trans_a_cm,
                    trans_b_cm,
                    m_cm as c_int,
                    n_cm as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    a_cm,
                    dtype,
                    lda as c_int,
                    b_cm,
                    dtype,
                    ldb as c_int,
                    &beta as *const f32 as *const c_void,
                    c,
                    dtype,
                    ldc as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                )
            },
            "cublasGemmEx",
        )
    }

    /// Row-major FP32 `C[m, n] = beta*C + X[m, k] @ W[n, k]^T` (no TF32: CUBLAS_COMPUTE_32F + default math).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_f32_nt(
        &self,
        m: usize,
        n: usize,
        k: usize,
        x: *const f32,
        ldx: usize,
        w: *const f32,
        ldw: usize,
        c: *mut f32,
        ldc: usize,
        beta: f32,
    ) -> Result<()> {
        self.gemm_raw(CUDA_R_32F, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, w.cast(), ldw, x.cast(), ldx, c.cast(), ldc, beta)
    }

    /// Row-major mixed BF16 inputs -> FP32 output `C[m, n] = beta*C + X_bf16[m, k] @ W_bf16[n, k]^T`
    /// using Tensor Cores with FP32 accumulation (CUDA-graph capture safe).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_f32_nt(
        &self,
        m: usize,
        n: usize,
        k: usize,
        x_bf16: *const u16,
        ldx: usize,
        w_bf16: *const u16,
        ldw: usize,
        c: *mut f32,
        ldc: usize,
        beta: f32,
    ) -> Result<()> {
        self.gemm_bf16_f32_nt_scaled(m, n, k, x_bf16, ldx, w_bf16, ldw, c, ldc, 1.0, beta)
    }

    /// Row-major mixed BF16 inputs -> FP32 output `C[m, n] = beta*C + alpha * (X_bf16[m, k] @ W_bf16[n, k]^T)`
    /// using Tensor Cores with FP32 accumulation (CUDA-graph capture safe; used by fused DoRA delta epilogue).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_f32_nt_scaled(
        &self,
        m: usize,
        n: usize,
        k: usize,
        x_bf16: *const u16,
        ldx: usize,
        w_bf16: *const u16,
        ldw: usize,
        c: *mut f32,
        ldc: usize,
        alpha: f32,
        beta: f32,
    ) -> Result<()> {
        check_blas(
            unsafe {
                cublasGemmEx(
                    self.handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    w_bf16.cast(),
                    CUDA_R_16BF,
                    ldw as c_int,
                    x_bf16.cast(),
                    CUDA_R_16BF,
                    ldx as c_int,
                    &beta as *const f32 as *const c_void,
                    c.cast(),
                    CUDA_R_32F,
                    ldc as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            },
            "cublasGemmEx(BF16->F32)",
        )
    }

    /// Row-major BF16 inputs -> BF16 output `C[m, n] = beta*C + X_bf16[m, k] @ W_bf16[n, k]^T`
    /// using Tensor Cores with FP32 accumulation (CUDA-graph capture safe; eliminates intermediate
    /// F32->BF16 conversion launches on the DoRA prefill down-projection path).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_bf16_bf16_nt(
        &self,
        m: usize,
        n: usize,
        k: usize,
        x_bf16: *const u16,
        ldx: usize,
        w_bf16: *const u16,
        ldw: usize,
        c_bf16: *mut u16,
        ldc: usize,
        beta: f32,
    ) -> Result<()> {
        let alpha: f32 = 1.0;
        check_blas(
            unsafe {
                cublasGemmEx(
                    self.handle,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha as *const f32 as *const c_void,
                    w_bf16.cast(),
                    CUDA_R_16BF,
                    ldw as c_int,
                    x_bf16.cast(),
                    CUDA_R_16BF,
                    ldx as c_int,
                    &beta as *const f32 as *const c_void,
                    c_bf16.cast(),
                    CUDA_R_16BF,
                    ldc as c_int,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                )
            },
            "cublasGemmEx(BF16->BF16)",
        )
    }
}
impl Drop for Cublas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                cublasDestroy_v2(self.handle);
            }
        }
    }
}

/// RAII handle for Blackwell/Hopper cublasLt FP8 E4M3 dense GEMM context.
pub struct Fp8Blas {
    handle: *mut c_void,
}

unsafe impl Send for Fp8Blas {}
unsafe impl Sync for Fp8Blas {}

impl Fp8Blas {
    pub fn new() -> Result<Self> {
        let handle = unsafe { zf_fp8_blas_create() };
        if handle.is_null() {
            bail!("zf_fp8_blas_create failed");
        }
        Ok(Self { handle })
    }
    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.handle
    }
}

impl Drop for Fp8Blas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { zf_fp8_blas_destroy(self.handle) };
        }
    }
}
#[cfg(test)]
mod cuda135_tests {
    use super::*;

    #[test]
    fn batch_memcpy_d2d_and_h2d_direct_and_graphed() {
        select_device(0, None).unwrap();
        let stream = Stream::new().unwrap();

        // Exercise empty, single, stack-buffered (16), zero-byte filtered, and heap-overflow (150) counts.
        let n_max = 150usize;
        let elem = 256usize; // bytes per copy
        let total = n_max * elem;
        let src_dev = DeviceBuffer::alloc(total).unwrap();
        let dst_dev = DeviceBuffer::alloc(total).unwrap();
        let mut pin = PinnedBuffer::<u8>::new(total).unwrap();
        for (i, b) in pin.as_mut_slice().iter_mut().enumerate() {
            *b = ((i * 131 + 17) & 0xff) as u8;
        }
        let expected = pin.as_slice().to_vec();
        src_dev.copy_from_host_sync(0, &expected).unwrap();

        // 1. D2D batch direct across counts {0, 1, 16, 150} (with a 0-byte entry mixed into 16).
        for count in [0usize, 1, 16, n_max] {
            unsafe { stream.memset(dst_dev.ptr(), 0, total).unwrap() };
            let mut copies = Vec::with_capacity(count + 1);
            for i in 0..count {
                copies.push((
                    dst_dev.at::<u8>(i * elem).cast(),
                    src_dev.at::<u8>(i * elem).cast_const().cast(),
                    elem,
                ));
            }
            if count == 16 {
                copies.push((dst_dev.ptr(), src_dev.ptr().cast_const(), 0));
            }
            unsafe { stream.d2d_batch(&copies).unwrap() };
            stream.synchronize().unwrap();
            let mut got = vec![0u8; total];
            dst_dev.copy_to_host_sync(0, &mut got).unwrap();
            assert_eq!(&got[..count * elem], &expected[..count * elem], "d2d_batch direct count={count}");
            assert!(got[count * elem..].iter().all(|&b| b == 0));
        }

        // 2. D2D batch inside CUDA Graph capture.
        let d2d_copies: Vec<_> = (0..64)
            .map(|i| (dst_dev.at::<u8>(i * elem).cast(), src_dev.at::<u8>(i * elem).cast_const().cast(), elem))
            .collect();
        unsafe { stream.memset(dst_dev.ptr(), 0, total).unwrap() };
        stream.synchronize().unwrap();
        let g_d2d = CudaGraph::capture(&stream, || unsafe { stream.d2d_batch(&d2d_copies) }).unwrap();
        g_d2d.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        let mut got = vec![0u8; 64 * elem];
        dst_dev.copy_to_host_sync(0, &mut got).unwrap();
        assert_eq!(got, expected[..64 * elem], "d2d_batch in CUDA graph");

        // 3. H2D batch (pinned) direct AND inside CUDA Graph capture.
        let h2d_copies: Vec<_> = (0..32)
            .map(|i| (dst_dev.at::<u8>(i * elem).cast(), unsafe { pin.as_ptr().add(i * elem) }.cast_const().cast(), elem))
            .collect();
        unsafe { stream.memset(dst_dev.ptr(), 0, total).unwrap() };
        unsafe { stream.h2d_batch(&h2d_copies).unwrap() };
        stream.synchronize().unwrap();
        let mut got_h2d = vec![0u8; 32 * elem];
        dst_dev.copy_to_host_sync(0, &mut got_h2d).unwrap();
        assert_eq!(got_h2d, expected[..32 * elem], "h2d_batch pinned direct");

        unsafe { stream.memset(dst_dev.ptr(), 0, total).unwrap() };
        stream.synchronize().unwrap();
        let g_h2d = CudaGraph::capture(&stream, || unsafe { stream.h2d_batch(&h2d_copies) }).unwrap();
        g_h2d.launch(&stream).unwrap();
        stream.synchronize().unwrap();
        dst_dev.copy_to_host_sync(0, &mut got_h2d).unwrap();
        assert_eq!(got_h2d, expected[..32 * elem], "h2d_batch pinned in CUDA graph");

        // 4. H2D batch ephemeral (pageable Vec clobbered immediately after return).
        let mut eph = expected[..8 * elem].to_vec();
        let eph_copies: Vec<_> = (0..8)
            .map(|i| (dst_dev.at::<u8>(i * elem).cast(), unsafe { eph.as_ptr().add(i * elem) }.cast(), elem))
            .collect();
        unsafe { stream.memset(dst_dev.ptr(), 0, 8 * elem).unwrap() };
        unsafe { stream.h2d_batch_ephemeral(&eph_copies).unwrap() };
        eph.fill(0xAA);
        stream.synchronize().unwrap();
        let mut got_eph = vec![0u8; 8 * elem];
        dst_dev.copy_to_host_sync(0, &mut got_eph).unwrap();
        assert_eq!(got_eph, expected[..8 * elem], "h2d_batch_ephemeral");
    }

    #[test]
    fn head_rmsnorm_rope_long_context_accuracy() {
        select_device(0, None).unwrap();
        let stream = Stream::new().unwrap();

        let positions: [i32; 6] = [0, 1, 1024, 16384, 65536, 131072];
        let t = positions.len();
        let n_heads = 4usize;
        let dim = 256usize;
        let rot_dim = 64usize;
        let theta = 10_000_000.0f32;
        let eps = 1e-6f32;
        let w_off = 1.0f32;

        let h_w: Vec<f32> = (0..dim).map(|i| 0.05 * (i as f32 * 0.37).sin()).collect();
        let h_in: Vec<f32> = (0..t * n_heads * dim).map(|i| ((i as f32) * 0.13 + 0.5).sin() * 2.0).collect();

        let d_w = DeviceBuffer::alloc(dim * 4).unwrap();
        let d_x = DeviceBuffer::alloc(h_in.len() * 4).unwrap();
        let d_pos = DeviceBuffer::alloc(t * 4).unwrap();
        d_w.copy_from_host_sync(0, &h_w).unwrap();
        d_x.copy_from_host_sync(0, &h_in).unwrap();
        d_pos.copy_from_host_sync(0, &positions).unwrap();

        kcheck(
            unsafe {
                zf_head_rmsnorm_rope(
                    d_x.as_ptr(),
                    (n_heads * dim) as i32,
                    t as i32,
                    n_heads as i32,
                    dim as i32,
                    dim as i32,
                    d_w.as_ptr(),
                    w_off,
                    eps,
                    1,
                    d_pos.as_ptr(),
                    rot_dim as i32,
                    theta,
                    stream.raw(),
                )
            },
            "zf_head_rmsnorm_rope",
        )
        .unwrap();
        stream.synchronize().unwrap();

        let mut h_out = vec![0.0f32; h_in.len()];
        d_x.copy_to_host_sync(0, &mut h_out).unwrap();

        let half = rot_dim / 2;
        for (pi, &pos) in positions.iter().enumerate() {
            let mut max_err = 0.0f64;
            for h in 0..n_heads {
                let base = (pi * n_heads + h) * dim;
                let row_in = &h_in[base..base + dim];
                let row_out = &h_out[base..base + dim];
                let sq: f64 = row_in.iter().map(|&v| (v as f64) * (v as f64)).sum();
                let inv_rms = 1.0 / (sq / (dim as f64) + eps as f64).sqrt();
                let norm: Vec<f64> = (0..dim).map(|d| (row_in[d] as f64) * inv_rms * (h_w[d] as f64 + w_off as f64)).collect();
                for d in 0..half {
                    let ang = (pos as f64) * (theta as f64).powf(-(d as f64) / (half as f64));
                    let (s, c) = ang.sin_cos();
                    let g0 = norm[d] * c - norm[d + half] * s;
                    let g1 = norm[d + half] * c + norm[d] * s;
                    max_err = max_err.max((row_out[d] as f64 - g0).abs()).max((row_out[d + half] as f64 - g1).abs());
                }
                for d in rot_dim..dim {
                    max_err = max_err.max((row_out[d] as f64 - norm[d]).abs());
                }
            }
            assert!(max_err < 2e-6, "pos={pos} max_err={max_err:.3e} exceeded 2e-6");
        }
    }
}

#[cfg(test)]
mod cpu_tests {
    use super::*;

    #[test]
    fn mission19b_memcpy_batch_capture_and_driver_fallback_policy() {
        // Non-capturing active stream keeps cudaMemcpyBatchAsync enabled.
        assert!(!memcpy_batch_should_use_loop(CUDA_STREAM_CAPTURE_STATUS_NONE, false));
        // Actively capturing or invalidated streams MUST bypass cudaMemcpyBatchAsync before invoking it.
        assert!(memcpy_batch_should_use_loop(CUDA_STREAM_CAPTURE_STATUS_ACTIVE, false));
        assert!(memcpy_batch_should_use_loop(CUDA_STREAM_CAPTURE_STATUS_INVALIDATED, false));
        // Sticky driver-unsupported flag forces loop even when not capturing.
        assert!(memcpy_batch_should_use_loop(CUDA_STREAM_CAPTURE_STATUS_NONE, true));

        // Capture-unsupported (900), not-supported (801), and older-driver (36) fall back cleanly.
        assert!(memcpy_batch_error_requires_fallback(CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED));
        assert!(memcpy_batch_error_requires_fallback(CUDA_ERROR_NOT_SUPPORTED));
        assert!(memcpy_batch_error_requires_fallback(CUDA_ERROR_CALL_REQUIRES_NEWER_DRIVER));
        // Real errors (success, OOM=2, invalid value=1, illegal address=700) must NOT be swallowed.
        assert!(!memcpy_batch_error_requires_fallback(CUDA_SUCCESS));
        assert!(!memcpy_batch_error_requires_fallback(1));
        assert!(!memcpy_batch_error_requires_fallback(2));
        assert!(!memcpy_batch_error_requires_fallback(700));
    }

    #[test]
    fn mission26_cuda_graph_oom_recovery_state_machine_and_vram_warning() {
        // 1. Typed CudaError OOM detection works directly and across anyhow .context() chains.
        let oom_err = anyhow::Error::new(CudaError {
            code: CUDA_ERROR_MEMORY_ALLOCATION,
            what: "cudaGraphInstantiate".into(),
            detail: "out of memory".into(),
        });
        assert!(is_cuda_oom(&oom_err));
        assert!(is_cuda_oom(&oom_err.context("outer graph capture")));

        let invalid_err = anyhow::Error::new(CudaError {
            code: 1,
            what: "cudaGraphInstantiate".into(),
            detail: "invalid argument".into(),
        });
        assert!(!is_cuda_oom(&invalid_err));
        assert!(is_cuda_oom(&anyhow!("driver reported Out Of Memory during alloc")));

        // 2. Startup low-VRAM headroom warning triggers strictly below 1.50 GiB.
        let total = 32usize << 30;
        assert!(low_vram_headroom_warning(LOW_VRAM_HEADROOM_WARN_BYTES, total).is_none());
        assert!(low_vram_headroom_warning(2usize << 30, total).is_none());
        assert!(low_vram_headroom_warning(0, 0).is_none());
        let warn = low_vram_headroom_warning(1usize << 30, total).expect("expected warning < 1.50 GiB");
        assert!(warn.contains("low post-init free VRAM"));
        assert!(warn.contains("1.50 GiB"));

        struct MockGraphState {
            disabled: bool,
            cached: usize,
            capture_calls: usize,
            evict_calls: usize,
            eager_calls: usize,
        }

        // 3a. OOM -> evict all cached graphs -> retry capture succeeds (no eager fallback).
        let mut st = MockGraphState { disabled: false, cached: 5, capture_calls: 0, evict_calls: 0, eager_calls: 0 };
        let mut attempt = 0usize;
        let out = capture_graph_with_oom_recovery(
            &mut st,
            "forward_seqs",
            |s| s.disabled,
            |s| s.disabled = true,
            |s| {
                attempt += 1;
                if attempt == 1 {
                    assert_eq!(s.cached, 5);
                    Err(anyhow::Error::new(CudaError {
                        code: CUDA_ERROR_MEMORY_ALLOCATION,
                        what: "cudaGraphInstantiate".into(),
                        detail: "out of memory".into(),
                    }))
                } else {
                    assert_eq!(s.cached, 0, "evict_all must run before retry");
                    Ok(42usize)
                }
            },
            |s| {
                s.evict_calls += 1;
                let n = s.cached;
                s.cached = 0;
                n
            },
            |_s| {
                panic!("eager fallback must not run when retry capture succeeds");
            },
        )
        .unwrap();
        assert_eq!(out, GraphCaptureOutcome::Captured(42));
        assert_eq!(attempt, 2);
        assert_eq!(st.evict_calls, 1);
        assert!(!st.disabled);

        // 3b. OOM -> evict -> retry OOM -> disables graph capture & executes eagerly cleanly.
        let mut st = MockGraphState { disabled: false, cached: 3, capture_calls: 0, evict_calls: 0, eager_calls: 0 };
        let mut eager_ran = 0usize;
        let mut cap_ran = 0usize;
        let out = capture_graph_with_oom_recovery::<_, usize, _, _, _>(
            &mut st,
            "dflash2_verify",
            |s| s.disabled,
            |s| s.disabled = true,
            |_s| {
                cap_ran += 1;
                Err(anyhow::Error::new(CudaError {
                    code: CUDA_ERROR_MEMORY_ALLOCATION,
                    what: "cudaGraphInstantiate".into(),
                    detail: "out of memory".into(),
                }))
            },
            |s| {
                s.evict_calls += 1;
                let n = s.cached;
                s.cached = 0;
                n
            },
            |_s| {
                eager_ran += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(out, GraphCaptureOutcome::EagerFallback);
        assert_eq!(cap_ran, 2);
        assert_eq!(st.evict_calls, 1);
        assert_eq!(eager_ran, 1);
        assert!(st.disabled);

        // 3c. Once disabled, subsequent calls go straight to eager without attempting capture.
        let out2 = capture_graph_with_oom_recovery::<_, usize, _, _, _>(
            &mut st,
            "dflash2_verify",
            |s| s.disabled,
            |s| s.disabled = true,
            |_s| panic!("capture must not be attempted once disabled"),
            |_s| panic!("evict must not run once disabled"),
            |_s| {
                eager_ran += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(out2, GraphCaptureOutcome::EagerFallback);
        assert_eq!(eager_ran, 2);

        // 3d. Non-OOM CUDA errors propagate untouched and never disable graphs.
        let mut st = MockGraphState { disabled: false, cached: 2, capture_calls: 0, evict_calls: 0, eager_calls: 0 };
        let err = capture_graph_with_oom_recovery::<_, usize, _, _, _>(
            &mut st,
            "mtp_forward",
            |s| s.disabled,
            |s| s.disabled = true,
            |_s| {
                Err(anyhow::Error::new(CudaError {
                    code: 700,
                    what: "cudaGraphInstantiate".into(),
                    detail: "illegal memory access".into(),
                }))
            },
            |s| {
                s.evict_calls += 1;
                0
            },
            |_s| Ok(()),
        )
        .unwrap_err();
        assert!(!is_cuda_oom(&err));
        assert_eq!(st.evict_calls, 0);
        assert!(!st.disabled);
        assert_eq!(st.cached, 2);
        let _ = (st.capture_calls, st.eager_calls);
    }

    #[test]
    fn mission56_dense_precision_shared_expert_nvfp4_and_flags() {
        // Default off across all flags on sm_120.
        let def = DensePrecisionConfig::resolve_for_cc_with_env((12, 0), None, None, None, None, None, None, false);
        assert!(!def.dense_fp8);
        assert!(!def.dense_nvfp4);
        assert!(!def.fp8_hc);
        assert!(!def.nvfp4_lm_head);
        assert!(!def.fp8_lm_head);
        assert!(!def.shared_expert_nvfp4);

        // Opt-in ZINFER_SHARED_EXPERT_NVFP4=1 on sm_120 enables ONLY shared_expert_nvfp4.
        let se = DensePrecisionConfig::resolve_for_cc_with_env((12, 0), None, None, None, None, None, Some("1"), false);
        assert!(se.shared_expert_nvfp4);
        assert!(!se.dense_nvfp4);
        assert!(!se.dense_fp8);
        assert!(!se.fp8_hc);
        assert!(!se.nvfp4_lm_head);
        assert!(!se.fp8_lm_head);

        // sm_89 (Ada) blocks NVFP4 flags including shared_expert_nvfp4, while allowing FP8 HC.
        let ada = DensePrecisionConfig::resolve_for_cc_with_env(
            (8, 9),
            None,
            None,
            Some("1"),
            Some("1"),
            None,
            Some("1"),
            false,
        );
        assert!(ada.fp8_hc);
        assert!(!ada.nvfp4_lm_head);
        assert!(!ada.shared_expert_nvfp4);

        // sm_80 (Ampere) blocks both FP8 and NVFP4.
        let amp = DensePrecisionConfig::resolve_for_cc_with_env(
            (8, 0),
            Some("1"),
            Some("1"),
            Some("1"),
            Some("1"),
            Some("1"),
            Some("1"),
            false,
        );
        assert!(!amp.dense_fp8 && !amp.dense_nvfp4 && !amp.fp8_hc && !amp.nvfp4_lm_head && !amp.fp8_lm_head && !amp.shared_expert_nvfp4);
    }
}
