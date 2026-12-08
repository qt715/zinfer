//! Safe, zero-overhead RAII wrappers over the CUDA runtime and cuBLAS: device selection,
//! device/pinned buffers, non-blocking streams, events, CUDA Graph capture/replay and FP32 GEMMs.
//!
//! Nothing here touches the GPU until a constructor is called, so CPU-only code paths (and the
//! CPU test-suite) never initialise a CUDA context.

use super::ffi::*;
use anyhow::{Result, anyhow, bail};
use std::ffi::{CStr, c_int, c_void};
use std::ptr;

pub fn cuda_error_string(code: cudaError_t) -> String {
    unsafe {
        let s = cudaGetErrorString(code);
        if s.is_null() { format!("cudaError {code}") } else { CStr::from_ptr(s).to_string_lossy().into_owned() }
    }
}

#[inline]
pub fn check(code: cudaError_t, what: &str) -> Result<()> {
    if code == CUDA_SUCCESS { Ok(()) } else { Err(anyhow!("CUDA error in {what}: {} ({code})", cuda_error_string(code))) }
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
    pub total_mem: usize,
    pub free_mem: usize,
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
    let mut sm: c_int = 0;
    check(unsafe { cudaDeviceGetAttribute(&mut sm, CUDA_DEV_ATTR_MULTIPROCESSOR_COUNT, index) }, "cudaDeviceGetAttribute")?;
    let (mut free, mut total) = (0usize, 0usize);
    check(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
    Ok(DeviceInfo { index, pci_bus_id, sm_count: sm, total_mem: total, free_mem: free })
}

pub fn mem_info() -> Result<(usize, usize)> {
    let (mut free, mut total) = (0usize, 0usize);
    check(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
    Ok((free, total))
}

/// Owned device allocation.
pub struct DeviceBuffer {
    ptr: *mut c_void,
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
        Ok(Self { ptr: p, bytes })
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
        }
        Ok(b)
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    #[inline]
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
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
        check(
            unsafe { cudaMemcpy((self.ptr as *mut u8).add(off) as *mut c_void, data.as_ptr() as *const c_void, bytes, CUDA_MEMCPY_H2D) },
            "cudaMemcpy H2D",
        )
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
        if !self.ptr.is_null() {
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

impl CudaGraph {
    /// Capture every kernel `body` enqueues on `stream` into an executable graph.
    pub fn capture<F: FnOnce() -> Result<()>>(stream: &Stream, body: F) -> Result<Self> {
        check(unsafe { cudaStreamBeginCapture(stream.raw(), CUDA_CAPTURE_MODE_THREAD_LOCAL) }, "cudaStreamBeginCapture")?;
        let body_res = body();
        let mut graph: cudaGraph_t = ptr::null_mut();
        let end = unsafe { cudaStreamEndCapture(stream.raw(), &mut graph) };
        body_res?;
        check(end, "cudaStreamEndCapture")?;
        let mut exec: cudaGraphExec_t = ptr::null_mut();
        let inst = unsafe { cudaGraphInstantiate(&mut exec, graph, 0) };
        if inst != CUDA_SUCCESS {
            unsafe { cudaGraphDestroy(graph) };
            return Err(anyhow!("cudaGraphInstantiate failed: {}", cuda_error_string(inst)));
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
